//! `DS_NATIVE_SHADOW=1`: the native front end beside the translated one
//! (docs/NATIVE.md, the first in-game step). Every submission is also
//! walked by `native::pm4` with its own register state per queue; each draw
//! and dispatch's stages get their program (decoded and analysed once, the
//! native spec and layout of `native::compile`) and their command record
//! written by `native::record` from live guest memory, through a registry
//! that names T#s and S#s by content. Nothing is executed: the translated
//! renderer draws the frame as usual.
//!
//! Every `DS_NATIVE_SHADOW_EVERY` flips (default 120) a status line gives
//! the last frame's commands, the records' CPU a command (p50 and mean,
//! each command's stages together), the walk's, the words read and what
//! could not be read or resolved, the programs met and the image views and
//! samplers named (and how many of the frame's views the frame before named
//! too: the identities' stability across frames).
//!
//! Run it with front end 4's held pages off (`DS_C4=0`): a held page is
//! no-access and the shadow reads guest memory directly. Conditional
//! packets (COND_EXEC, the private branch) are walked whole: counts may
//! exceed what the translated command processor executes.

use ::native::pm4::{self, Command, DrawState, Regs, Space, Walk};
use ::native::record::{Memory, Outcome, Registry, View, Writer};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::Instant;

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_SHADOW").ok().as_deref() == Some("1"))
}

fn every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_SHADOW_EVERY").ok().and_then(|v| v.parse().ok()).filter(|&n| n > 0).unwrap_or(120))
}

/// Guest memory read in place (the title's addresses are this process's).
pub(super) struct Guest;
/// The readable spans the walk's reads found last (`mem::readable_span`), eight replaced in turn,
/// and the guest map's generation they hold for: a record's reads fall in a few of them (its
/// command's data, its tables, its constants). Each read's own lookup was ~13% of the walk in heavy
/// views (run -231318), and with one span kept still ~15%: the reads go from one to another (run
/// -003633).
struct Spans {
    at: [(u64, u64); 8],
    next: usize,
    generation: u64,
}

thread_local! {
    static SPANS: std::cell::RefCell<Spans> = const { std::cell::RefCell::new(Spans { at: [(0, 0); 8], next: 0, generation: u64::MAX }) };
}

/// Whether guest memory [addr, addr + n) can be read now (the readable spans this thread found
/// last first, `Spans`).
fn guest_known(addr: u64, n: u64) -> bool {
    if addr == 0 {
        return false;
    }
    let end = addr.saturating_add(n);
    let generation = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
    let known = SPANS.with(|c| {
        let mut c = c.borrow_mut();
        if c.generation != generation {
            *c = Spans { at: [(0, 0); 8], next: 0, generation };
        }
        c.at.iter().any(|&(s, e)| addr >= s && end <= e)
    });
    if !known {
        if !crate::gpu::cp::guest_readable(addr, n) {
            return false;
        }
        if let Some((s, e)) = crate::mem::readable_span(addr) {
            if end <= e {
                SPANS.with(|c| {
                    let mut c = c.borrow_mut();
                    if c.generation == generation {
                        let k = c.next;
                        c.at[k] = (s, e);
                        c.next = (k + 1) % 8;
                    }
                });
            }
        }
    }
    true
}

thread_local! {
    /// `DS_NATIVE_CLEAR_READS`: the program whose record this thread writes now.
    static CLEAR_PROG: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// This thread's kind for the census: 1 the records' thread, 2 the pre-walk, 3 the walk, 4
    /// the executor, 0 another.
    static CLEAR_THREAD: std::cell::Cell<u8> = const { std::cell::Cell::new(255) };
}

/// `DS_NATIVE_CLEAR_READS`: (site, dwords, program, thread) -> (reads, a few addresses read).
static CLEAR_READS: Mutex<Option<HashMap<(u8, u32, u64, u8), (u64, Vec<u64>)>>> = Mutex::new(None);

/// `DS_NATIVE_CLEAR_READS`: the clears' written ranges seen (start -> length) and their count.
pub(crate) static CLEAR_RANGES: Mutex<Option<std::collections::BTreeMap<u64, (u64, u64)>>> = Mutex::new(None);

/// A read of the clears' pages noted (`DS_NATIVE_CLEAR_READS`), its first page `page`.
pub(crate) fn clear_read_note(addr: u64, dwords: usize, site: u8, page: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    ::native::exec::CLEAR_READ[(page / 64) as usize].fetch_or(1 << (page % 64), Relaxed);
    ::native::exec::CLEAR_READ_EVER[(page / 64) as usize].fetch_or(1 << (page % 64), Relaxed);
    let th = CLEAR_THREAD.with(|c| {
        if c.get() == 255 {
            let k = match std::thread::current().name() {
                Some("native-records" | "native-records2") => 1,
                Some("native-prewalk") => 2,
                Some("native-walk") => 3,
                Some("native-exec") => 4,
                _ => 0,
            };
            c.set(k);
        }
        c.get()
    });
    let prog = CLEAR_PROG.with(|c| c.get());
    let mut g = CLEAR_READS.lock();
    let e = g.get_or_insert_with(HashMap::new).entry((site, dwords as u32, prog, th)).or_insert((0, Vec::new()));
    e.0 += 1;
    if e.1.len() < 6 {
        e.1.push(addr);
    }
}

/// `DS_NATIVE_CLEAR_READS`: the program whose record this thread writes next.
pub(crate) fn clear_prog(hash: u64) {
    CLEAR_PROG.with(|c| c.set(hash));
}

/// `DS_NATIVE_CLEAR_READS` at a window's mark: the reads of the clears' pages since the last
/// report, by site, size, program and thread, the pages read, and the clears' ranges.
pub(crate) fn clear_reads_report(window: &str, flips: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let f = flips.max(1) as f64;
    let mut pages = 0u64;
    for w in ::native::exec::CLEAR_READ.iter() {
        pages += w.swap(0, Relaxed).count_ones() as u64;
    }
    let held: u64 = ::native::exec::CLEAR_PAGES.iter().map(|w| w.load(Relaxed).count_ones() as u64).sum();
    // (The clears' pages in guest memory now: all zero, or their nonzero dwords; and of the pages
    // the record writer read, the same.)
    let base = ::native::exec::CLEAR_BASE.load(Relaxed);
    let (mut zero_pages, mut nz_pages, mut nz_dwords, mut unknown) = (0u64, 0u64, 0u64, 0u64);
    if base != 0 {
        for (wi, w) in ::native::exec::CLEAR_PAGES.iter().enumerate() {
            let mut bits = w.load(Relaxed);
            while bits != 0 {
                let b = bits.trailing_zeros() as u64;
                bits &= bits - 1;
                let a = base + ((wi as u64 * 64 + b) << 12);
                if !guest_known(a, 4096) {
                    unknown += 1;
                    continue;
                }
                let pg = unsafe { std::slice::from_raw_parts(a as *const u32, 1024) };
                let nz = pg.iter().filter(|&&v| v != 0).count() as u64;
                if nz == 0 {
                    zero_pages += 1;
                } else {
                    nz_pages += 1;
                    nz_dwords += nz;
                }
            }
        }
    }
    crate::info!("native exec: window \"{window}\": the clears' pages in guest memory now: {zero_pages} all zero, {nz_pages} with {nz_dwords} nonzero dwords, {unknown} not readable");
    let mut v: Vec<((u8, u32, u64, u8), (u64, Vec<u64>))> = CLEAR_READS.lock().take().unwrap_or_default().into_iter().collect();
    let total: u64 = v.iter().map(|e| e.1 .0).sum();
    v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
    crate::info!("native exec: window \"{window}\": the record writer's reads of the clears' pages (DS_NATIVE_CLEAR_READS) over {flips} flips: {:.0} a flip, {pages} distinct pages read of the {held} the clears wrote so far", total as f64 / f);
    const SITES: [&str; 7] = ["?", "a chain's pointer", "a descriptor's dword", "a descriptor's block", "a member's load", "a record's load", "an image table's entry"];
    const THREADS: [&str; 5] = ["another thread", "the records' thread", "the pre-walk", "the walk", "the executor"];
    for ((site, dw, prog, th), (n, addrs)) in v.iter().take(24) {
        let a: Vec<String> = addrs.iter().map(|a| format!("{a:#x}")).collect();
        crate::info!("native exec:   {:.1} a flip: {} of {dw} dwords, program {prog:016x}, {}; at {}", *n as f64 / f, SITES.get(*site as usize & 15).unwrap_or(&"?"), THREADS.get(*th as usize).unwrap_or(&"?"), a.join(" "));
    }
    if let Some(r) = CLEAR_RANGES.lock().as_ref() {
        // (Each range's whole pages and those of them read since the boot; the largest first.)
        let mut v: Vec<(u64, u64, u64, u64, u64)> = Vec::new();
        for (&a, &(n, k)) in r.iter() {
            let (p0, p1) = ((a + 4095) & !4095, (a + n) & !4095);
            if p1 <= p0 || base == 0 || p0 < base {
                continue;
            }
            let mut read = 0u64;
            let mut p = p0;
            while p < p1 {
                let i = (p - base) >> 12;
                if ::native::exec::CLEAR_READ_EVER[(i / 64) as usize].load(Relaxed) >> (i % 64) & 1 != 0 {
                    read += 1;
                }
                p += 4096;
            }
            v.push((a, n, k, (p1 - p0) >> 12, read));
        }
        v.sort_by(|x, y| y.3.cmp(&x.3));
        let whole: u64 = v.iter().map(|e| e.3).sum();
        let in_read: u64 = v.iter().filter(|e| e.4 > 0).map(|e| e.3).sum();
        crate::info!("native exec:   the clears' ranges so far: {}, {whole} whole pages in {} of them; the ranges with a page read since the boot hold {in_read} whole pages", r.len(), v.len());
        for (a, n, k, pages, read) in v.iter().take(24) {
            crate::info!("native exec:     {a:#x}+{n:#x}: cleared {k} times, {pages} whole pages, {read} read since the boot");
        }
    }
}

/// Whether guest memory holds `[addr, addr + n)` (diagnosis: `exec::slot_poll`).
pub(super) fn guest_mapped(addr: u64, n: u64) -> bool {
    guest_known(addr, n)
}

/// The 8 words of a T# at `addr` as guest memory holds them now, read on the executor's order
/// side (`Run::turn_tsharps`), without the walk's diagnoses.
pub(super) fn guest_tsharp(addr: u64) -> Option<[u32; 8]> {
    guest_known(addr, 32).then(|| unsafe { std::ptr::read_unaligned(addr as *const [u32; 8]) })
}

impl Memory for Guest {
    fn read_site(&mut self, addr: u64, out: &mut [u32], site: u8) -> bool {
        if ::native::exec::clear_reads_on() {
            if let Some(p) = ::native::exec::clear_hit(addr, 4 * out.len() as u64) {
                clear_read_note(addr, out.len(), site, p);
            }
        }
        self.read(addr, out)
    }

    fn read(&mut self, addr: u64, out: &mut [u32]) -> bool {
        let n = 4 * out.len() as u64;
        if !guest_known(addr, n) {
            return false;
        }
        // (`DS_NATIVE_GPU_PRIVATE`'s census: a read of MiBs whose GPU words stay in the mirror.)
        if ::native::exec::private_hit(addr, n) {
            ::native::exec::PRIVATE_READS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        super::exec::clear_watch_read(addr, n);
        if out.len() == 8 && super::exec::SLOT_TRACE_ON.load(std::sync::atomic::Ordering::Relaxed) {
            let mut w8 = [0u32; 8];
            unsafe { std::ptr::copy_nonoverlapping(addr as *const u32, w8.as_mut_ptr(), 8) };
            super::exec::slot_walk_read(addr, &w8);
        }
        // (The common sizes copied inline, a pointer's 2 dwords, a V#'s or S#'s 4, a T#'s 8: the
        // library's copy of any size, with its call, was ~9% of the records' thread's busy time at
        // the level load, run -124805.)
        unsafe {
            match out.len() {
                2 => out.copy_from_slice(&std::ptr::read_unaligned(addr as *const [u32; 2])),
                4 => out.copy_from_slice(&std::ptr::read_unaligned(addr as *const [u32; 4])),
                8 => out.copy_from_slice(&std::ptr::read_unaligned(addr as *const [u32; 8])),
                _ => std::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr() as *mut u8, n as usize),
            }
        }
        true
    }
}

/// Identities by content (a lookup a descriptor: the least a registry of
/// memoized native objects does).
#[derive(Default)]
struct IdRegistry {
    /// Each view's heap index, the walk's flip that last named it (`recycle`) and the flip it was
    /// last told the executor in use (`used_views`).
    images: crate::gpu::fx::Map<([u32; 8], View), (u32, u64, u64)>,
    /// Views named again told the executor, each at most every `USED_EVERY` flips (heap index,
    /// storage): the executor's textures' checks take the textures bound lately, and a view known
    /// here is named to the executor once, when it is made. Without, a texture in steady use
    /// left the checks ~120 flips after its view was made, and the layers the title mapped in
    /// later stayed zeros: the lights' patterns of window 5's spot, NATIVE-FINDINGS.md 2026-12-09.
    used_views: Vec<(u32, bool)>,
    /// The walk's flips so far, for the views' ages.
    flip: u64,
    /// Heap indices given back by views not named for `view_age` flips: sampled, storage, and
    /// storage mips views' runs of `MIP_VIEWS`, by class (`class_slot`: each class has its part of
    /// the heap, `gpu::heap_parts`).
    free_sampled: [Vec<u32>; 3],
    free_storage: [Vec<u32>; 3],
    free_storage_mips: [Vec<u32>; 3],
    /// No other scan for old views before this flip (the last gave too few back), the views given
    /// back so far and the scans.
    scan_after: u64,
    recycled: u64,
    scans: u64,
    /// The samplers' heap indices by S# and kind (0 as it is, 1 with depth comparison, 2 without
    /// the upscalers' texture bias, `Registry::sampler_unbiased`).
    samplers: crate::gpu::fx::Map<([u32; 4], u8), u32>,
    frame_images: crate::gpu::fx::Set<[u32; 8]>,
    /// Whether `frame_images` is kept this flip: only the two flips before its report (`every`),
    /// an insert for each image a record names was ~4% of the walk's thread, run -062400.
    census: bool,
    /// The last T# of each image base, and for new T#s of a known base the
    /// words that differ from it: (word, changed bits) -> count.
    by_base: crate::gpu::fx::Map<u64, [u32; 8]>,
    churn: crate::gpu::fx::Map<(u8, u32), u64>,
    /// The engine allocators owning the images the record being written
    /// names (`engine::owner` of each T#'s base; the verify executor's census).
    cmd_owners: Vec<u8>,
    /// The code base and hash of the program whose record is being written (the odd 3D T#s'
    /// log; no hash where a held record is written again).
    cur_code: u64,
    cur_prog: u64,
    /// Heap indices: the next free one of the sampled and storage views and
    /// of the samplers (0 is no image), and the assignments not yet handed
    /// to the verify executor (index, T#, view; index, S#, compare).
    /// (The views' next by heap, storage second, and class.)
    next_view: [[u32; 3]; 2],
    next_sampler: u32,
    new_views: Vec<(u32, [u32; 8], View)>,
    new_samplers: Vec<(u32, [u32; 4], u8)>,
}
impl IdRegistry {
    /// A heap index for a new view: one given back first, else the next never given (storage mips
    /// views take `MIP_VIEWS` in a row). None when the heap's part is full.
    fn take_index(&mut self, view: View) -> Option<u32> {
        let c = class_slot(view.class);
        let n = if view.storage && view.mips { rdna::translate::MIP_VIEWS } else { 1 };
        let free = if !view.storage {
            &mut self.free_sampled[c]
        } else if view.mips {
            &mut self.free_storage_mips[c]
        } else {
            &mut self.free_storage[c]
        };
        if let Some(i) = free.pop() {
            return Some(i);
        }
        let ((start, end), _) = ::native::gpu::heap_parts(view.storage, view.class);
        let next = &mut self.next_view[view.storage as usize][c];
        let i = (*next).max(start);
        if i + n > end {
            return None;
        }
        *next = i + n;
        Some(i)
    }

    /// The heap full: the views no record has named for `view_age` flips give their indices back,
    /// for new views (the executor makes an index's view again when it is given another,
    /// `images::Reg::register`). Indices were never given back: over the 1-1 walk the streamed
    /// textures' views filled the sampled heap's ~57,000 at the attacks of its sixth window, and
    /// from then every draw naming a new view was left out (its record not written), ~240 a
    /// flip and growing, with what their taint left out: the dark pictures after attacks and
    /// deaths, run -175656. A view's age covers how far the walk runs ahead of the executor's GPU
    /// many times over. Whether any came back.
    fn recycle(&mut self) -> bool {
        if self.flip < self.scan_after {
            return false;
        }
        let (flip, age) = (self.flip, view_age());
        let (fs, fst, fsm) = (&mut self.free_sampled, &mut self.free_storage, &mut self.free_storage_mips);
        let mut n = 0u64;
        self.images.retain(|(_, v), &mut (i, last, _)| {
            if last.saturating_add(age) > flip {
                return true;
            }
            let c = class_slot(v.class);
            if !v.storage {
                fs[c].push(i);
            } else if v.mips {
                fsm[c].push(i);
            } else {
                fst[c].push(i);
            }
            n += 1;
            false
        });
        self.scans += 1;
        self.recycled += n;
        // (Few came back: no other scan for 30 flips, each looks at every view.)
        if n < 256 {
            self.scan_after = flip + 30;
        }
        if self.scans <= 8 || self.scans % 32 == 0 {
            crate::info!("native shadow: the view heap full at walk flip {flip}: {n} views not named for {age} flips gave their indices back ({} in all over {} scans; {} views kept)", self.recycled, self.scans, self.images.len());
        }
        n > 0
    }
}

/// A class's slot in the registry's arrays by class (float, signed, unsigned).
pub(super) fn class_slot(c: rdna::translate::NumClass) -> usize {
    match c {
        rdna::translate::NumClass::Float => 0,
        rdna::translate::NumClass::Sint => 1,
        rdna::translate::NumClass::Uint => 2,
    }
}

/// How often a view in use is told the executor (`IdRegistry::used_views`), in the walk's flips:
/// well inside the executor's `RETEX_RECENT` (120).
const USED_EVERY: u64 = 32;

/// `DS_NATIVE_VIEW_AGE=<flips>`: the flips a view goes unnamed before the full heap takes its
/// index back (`IdRegistry::recycle`; 300 by default, ~10 s at 30 flips a second).
fn view_age() -> u64 {
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_VIEW_AGE").ok().and_then(|v| v.parse().ok()).unwrap_or(300).max(16))
}

/// A T#'s view as the registry keys it, worked out without the registry: its identity, the view
/// with the T#'s own class, and the image's base (its owner's, `engine::owner`).
fn image_key(raw: &[u32; 8], view: View) -> ([u32; 8], View, u64) {
    // (The view's class the T#'s own, an integer image read and written as one; the executor
    // types the modules by it (`exec::Run::image_classes`). The fixed float class made an R8_UINT
    // storage image R8_UNORM, and the tile counts stored into it zeros.)
    let mut view = view;
    if let Some(k) = crate::gpu::images::Images::key_of(&crate::gpu::desc::Tsharp::decode(raw)) {
        view.class = super::images::natural_class(k.format);
    }
    // (Keyed by identity: the streaming feedback's bits rotate every frame.)
    let t = ::native::record::image_identity(raw);
    let base = ((t[0] as u64) << 8) | (((t[1] & 0xFF) as u64) << 40);
    (t, view, base)
}

impl Registry for IdRegistry {
    fn image(&mut self, raw: &[u32; 8], view: View) -> Result<u32, String> {
        let (t, view, base) = image_key(raw, view);
        self.cmd_owners.push(crate::engine::owner(base));
        self.image_keyed(raw, &t, view)
    }
    fn sampler(&mut self, s: &[u32; 4], compare: bool) -> Result<u32, String> {
        self.sampler_of(s, compare as u8)
    }
    fn sampler_unbiased(&mut self, s: &[u32; 4]) -> Result<u32, String> {
        self.sampler_of(s, 2)
    }
    // (A view of the all-zero T#, of the handle's kind and class: the executor makes it a view of
    // zeros of that kind, `Reg::make_view`'s null T#.)
    fn none(&mut self, view: View) -> u32 {
        // (Multisampled views are none the executor makes: index 0, skipped, as before.)
        if matches!(view.dim, rdna::translate::ImageDim::D2Msaa | rdna::translate::ImageDim::D2MsaaArray) {
            return 0;
        }
        let z = [0u32; 8];
        self.image_keyed(&z, &z, view).unwrap_or(0)
    }
    fn address(&mut self, addr: u64, size: u64) -> Option<(u64, u64)> {
        reg_address(addr, size)
    }
    fn zero_page(&self) -> u64 {
        0
    }
}

/// A buffer's device address and the bytes from it the GPU's view of guest memory holds
/// (`Registry::address`).
fn reg_address(addr: u64, _size: u64) -> Option<(u64, u64)> {
    // (The executor's span, `exec::SPAN_BASE`..`SPAN_END`: placing only main's span (up to
    // 0x18_0000_0000) left out a program whose buffers lay above it at the gate, and its taint
    // spread to ~280 programs every frame drawn: the scene unlit, run -163209.)
    use super::exec::{SPAN_BASE, SPAN_END};
    // (A null buffer, address 0: none of its bytes available, so that its reads are zeros and its
    // writes go nowhere, as main runs it. Counted unplaced, its program was left out at the gate
    // (b65ee39a31c6fa92, a buffer of 0x15000 bytes at 0) and the taint spread from it to ~280
    // programs every frame drawn: the scene unlit, run -163925.)
    if addr == 0 {
        return Some((0, 0));
    }
    (SPAN_BASE..SPAN_END).contains(&addr).then(|| (addr, SPAN_END - addr))
}

impl IdRegistry {
    /// The heap index of a T#'s view by its key (`image_key`).
    fn image_keyed(&mut self, raw: &[u32; 8], t: &[u32; 8], view: View) -> Result<u32, String> {
        if self.census {
            self.frame_images.insert(*t);
        }
        // (A known view with one lookup: its key hashed twice, a test and a fetch, was ~3% of the
        // records' thread's busy time at the level load, run -124805.)
        let flip = self.flip;
        if let Some(e) = self.images.get_mut(&(*t, view)) {
            e.1 = flip;
            if flip.saturating_sub(e.2) >= USED_EVERY {
                e.2 = flip;
                self.used_views.push((e.0, view.storage));
                VIEWS_NEW.store(true, std::sync::atomic::Ordering::Release);
            }
            return Ok(e.0);
        }
        let base = t[0] as u64 | ((t[1] as u64 & 0xFF) << 32);
        let (code, prog) = (self.cur_code, self.cur_prog);
        if let Some(prev) = self.by_base.get(&base) {
            for k in 0..8 {
                let x = prev[k] ^ t[k];
                if x != 0 {
                    *self.churn.entry((k as u8, x)).or_insert(0) += 1;
                }
            }
            // (A 3D T# of a known image with another depth, both named, the first ones: each walk
            // with the rainbow fault made a 3D image of a known base, format and size with a depth
            // of 257-7,310 and up to 4 GB, NATIVE-FINDINGS.md 2026-12-06.)
            let depth = |w: &[u32; 8]| (w[4] & 0x1FFF) + 1;
            if t[3] >> 28 == 10 && depth(prev) != depth(t) {
                static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                    crate::info!("native shadow: a 3D T# of a known image with depth {} (the last one's {}) at walk flip {flip}, the program {prog:016x} at {code:#x}: {:08x?}, the last {:08x?}", depth(t), depth(prev), raw, prev);
                }
            }
        }
        self.by_base.insert(base, *t);
        let full = || format!("the {} view heap is full", if view.storage { "storage" } else { "sampled" });
        let i = match self.take_index(view) {
            Some(i) => i,
            None if self.recycle() => self.take_index(view).ok_or_else(full)?,
            None => return Err(full()),
        };
        self.images.insert((*t, view), (i, self.flip, self.flip));
        self.new_views.push((i, *raw, view));
        if !view.storage {
            super::tex::prepare_view(*raw);
        }
        VIEWS_NEW.store(true, std::sync::atomic::Ordering::Release);
        Ok(i)
    }

    fn sampler_of(&mut self, s: &[u32; 4], kind: u8) -> Result<u32, String> {
        if let Some(&i) = self.samplers.get(&(*s, kind)) {
            return Ok(i);
        }
        let i = self.next_sampler;
        if i >= ::native::gpu::HEAP_SAMPLERS_MAX {
            return Err("the sampler heap is full".into());
        }
        self.next_sampler = i + 1;
        self.samplers.insert((*s, kind), i);
        self.new_samplers.push((i, *s, kind));
        VIEWS_NEW.store(true, std::sync::atomic::Ordering::Release);
        Ok(i)
    }
}

/// A program as the native front end keeps it (for the session: leaked).
pub(super) struct Prog {
    pub(super) hash: u64,
    /// Its identity across runs (`prog_id`): the pipelines' keys, the preparation's records.
    pub(super) id: u64,
    pub(super) insts: Vec<rdna::Inst>,
    pub(super) plan: rdna::analysis::Plan,
    pub(super) spec: rdna::translate::Spec,
    /// A voted compute program whose divergent lane operations can use whole-wave lockstep.
    pub(super) voted_wave_candidate: bool,
    pub(super) layout: rdna::translate::native::Layout,
    /// The colour targets its exports name (`draws::mrt_mask`) and whether it writes buffers or
    /// storage images, found once: every draw asked them of its stages, a scan of the pixel
    /// program's instructions a draw (~2% of the walk's thread in heavy views, run -151221).
    pub(super) mrt: u32,
    pub(super) writes: bool,
    /// Its typed buffers (resources below 64) that its spec decodes at run time (`FORMAT_RT`), found
    /// once: `exec::variant_entries` asked the spec's resources for every draw's typed buffers
    /// (~0.9% of the executor's thread at the level load, run -221505).
    pub(super) fmt_rt: u64,
    /// Its images its dynamic form types by their views' indices (resources below 64,
    /// `rdna::translate::native::dynamic_images`), found once (`exec::general_of`).
    pub(super) dyn_images: u64,
    /// The parameters its exports write (bit p: parameter p), found once: a vertex program's draws
    /// join with user words of their own (`exec::Front::join_items`) only with `BATCH_VARYING` free.
    pub(super) params: u32,
    /// Its images its depth-compare instructions read (resources below 64, `cmp_images_of`),
    /// found once: a command binding one to a depth view takes the variant that compares on the
    /// GPU's sampler (`exec::Run::depth_entries`).
    pub(super) cmp_images: u64,
}

/// The images (resources below 64) program `insts` reads with depth comparisons
/// (`Prog::cmp_images`): `image_sample*` and `image_gather4*` with `c` among their modifiers, read
/// as the translator reads them (`rdna::translate::mem::sample`).
fn cmp_images_of(insts: &[rdna::Inst], plan: &rdna::analysis::Plan) -> u64 {
    insts.iter().fold(0u64, |m, i| {
        let Some(n) = i.name() else { return m };
        if !n.starts_with("image_sample") && !n.starts_with("image_gather4") {
            return m;
        }
        if !n.trim_start_matches("image_sample").trim_start_matches("image_gather4").split('_').any(|s| s == "c") {
            return m;
        }
        match plan.inst_res.get(&i.pc) {
            Some(&(r, _)) if r < 64 => m | 1 << r,
            _ => m,
        }
    })
}

#[derive(Default)]
struct Frame {
    commands: u64,
    draws: u64,
    dispatches: u64,
    packets: u64,
    calls: u64,
    /// Chained buffers followed (INDIRECT_BUFFER with the chain bit).
    chains: u64,
    record_ns: Vec<u32>,
    walk_ns: u64,
    prep_ns: u64,
    out: Outcome,
    new_progs: u64,
    failed_stages: u64,
    unread_buffers: u64,
    bad_packets: u64,
    /// CONTEXT_STATE pops with nothing pushed.
    ctx_pops_unmatched: u64,
}

/// The last record a stage kind made in the submission being walked (`record`): a stage of the same
/// program with the same user data gets the same record, sources, outcome and image owners (the
/// title writes nothing while one submission is walked).
struct LastRec {
    /// Whether it holds a record (its buffers are kept and refilled: a new one for every record
    /// written, ~14,000 a heavy flip, with the stage's user words, was ~10% of the walk's thread in
    /// the allocator and in copies, run -062400).
    valid: bool,
    addr: u64,
    user: Vec<u32>,
    rec: Vec<u32>,
    srcs: ::native::record::Sources,
    outcome: Outcome,
    owners: Vec<u8>,
}

/// Alone mode with the executor's takes only, where every load word of a record is read again as
/// its command runs (`exec::patch_from_guest`, the mirror's): a reused record's load words may be
/// a few microseconds older than a written one's, nothing else of it (run -020348: of ~7 million
/// records compared, ~3,100 differed, in load words only). `DS_NATIVE_WALK_REUSE=0`: every stage's
/// record written, as before 2026-11-30 (0). `=check`: every stage's record written, and each one
/// `LastRec` would have given compared with it (2), the differences counted (`REUSED[2..]`) and
/// the first ones outside load words logged.
fn reuse_mode() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    let m = *ON.get_or_init(|| match std::env::var("DS_NATIVE_WALK_REUSE").ok().as_deref() {
        Some("0") => 0,
        Some("check") => 2,
        _ => 1,
    });
    // (Asked each time: the takes depend on the executor's coherent memory, set once it runs.)
    if m != 0 && super::exec::alone() && super::exec::exec_takes() {
        m
    } else {
        0
    }
}
fn reuse_on() -> bool {
    reuse_mode() != 0
}

/// Records reused (`LastRec`) and written so far; with `DS_NATIVE_WALK_REUSE=check`, the records
/// compared with what reuse would have given, those that differed only in load words (read again
/// as the command runs in alone mode: `exec::patch_from_guest`, the mirror's), and those that
/// differed elsewhere.
pub(crate) static REUSED: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

#[derive(Default)]
struct State {
    /// `LastRec` by stage kind, cleared at each submission.
    last_rec: [Option<LastRec>; 4],
    queues: HashMap<u32, (Regs, DrawState)>,
    /// Each queue's context-register stack (the port's private CONTEXT_STATE
    /// packet: 0 clear, 1 push, 2 pop, 3 push and clear), as main's command
    /// processor keeps it (`Cp::ctx_stack`).
    ctx_stacks: HashMap<u32, Vec<Vec<u32>>>,
    progs: HashMap<(u64, u8, u16), Option<(&'static Prog, &'static Writer<'static>)>>,
    /// Programs dropped from `progs` because the title made a shader object at their address
    /// (`forget_registered`), by key: their hash, to tell at the remake whether the code changed.
    forgotten: HashMap<(u64, u8, u16), u64>,
    /// This submission's commands recorded so far (`pre_records`' key).
    cmd_idx: u32,
    last_images: crate::gpu::fx::Set<[u32; 8]>,
    frame: Frame,
    flips: u64,
    buf: Vec<u32>,
    failures: u64,
    /// Live checks taken per program, and dispatches left out of them.
    live: HashMap<(u64, u16), u32>,
    live_skipped: u64,
    /// `DS_NATIVE_LIVECHECK_PROGS`: the chosen programs' dispatches seen, the flip of the last
    /// check taken (or 0) and the checks taken.
    live_seen: HashMap<u64, (u32, u64, u32)>,
    /// The verify executor's title side (`DS_NATIVE_EXEC=verify`, `exec`).
    exec: Option<super::exec::Front>,
    /// `DS_NATIVE_STREAM_REUSE=1` (diagnosis): the command chunks walked this flip by their
    /// contents' hash (dwords), those of the flip before, and since the last report the chunks
    /// and dwords walked and those unchanged from the flip before.
    chunks_now: crate::gpu::fx::Map<u64, u32>,
    chunks_before: crate::gpu::fx::Set<u64>,
    chunk_counts: [u64; 4],
}

static STATE: Mutex<Option<State>> = Mutex::new(None);

/// The walk's image registry, shared with the pre-walk's records (`pre_records`): a T#'s heap slot
/// is the same whichever thread writes the first record that names it, and the slots assigned go
/// to the executor (`Front::views`) before the first op that uses them, as the walk takes them.
static REG: Mutex<Option<IdRegistry>> = Mutex::new(None);

/// Views or samplers assigned slots and not yet handed to the executor (the walk takes the
/// registry's lock for them only then: with the pre-walk writing records under it, a lock a
/// stage made the walk wait for the pre-walk's records).
static VIEWS_NEW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn reg() -> parking_lot::MappedMutexGuard<'static, IdRegistry> {
    parking_lot::MutexGuard::map(REG.lock(), |r| r.get_or_insert_with(IdRegistry::default))
}

/// The pre-walk's thread writes each command's records as soon as the title hands the submission
/// over, and the walk takes them in order instead of writing them (waiting up to 2 ms when the
/// pre-walk is on the same submission behind it, writing it itself when the pre-walk is on an
/// earlier one). The records were ~35-40% of the walk's busy time in heavy views, the walk the
/// heavy frame's path (run -062721): with them the walk ~33 -> ~24 ms a heavy flip, heavy views
/// ~15 -> ~16-17 flips a second (run -071958). Its check mode compared ~17.8 million records with
/// the walk's own over a gate run: none differed outside the load words, which the executor reads
/// again as each command runs (run -071228). `DS_NATIVE_PRE_RECORDS=0`: the walk writes them as
/// before; `check`: it writes them and compares the pre-walk's. Off with the live check, which
/// takes its inputs where the walk writes a record (`live_capture`).
fn pre_records() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| {
        if prewalk_mode() == 0 {
            return 0;
        }
        if super::livecheck::on() {
            crate::info!("native shadow: the pre-walk's records off for the live check (the walk writes them)");
            return 0;
        }
        match std::env::var("DS_NATIVE_PRE_RECORDS").ok().as_deref() {
            Some("0") => 0,
            Some("check") => 2,
            _ => 1,
        }
    })
}

/// A dispatch's group size (COMPUTE_NUM_THREAD_X/Y/Z) from the registers.
fn dispatch_local(regs: &Regs) -> [u32; 3] {
    [0x207, 0x208, 0x209].map(|r| (regs.get(Space::Sh, r) & 0xFFFF).max(1))
}

/// A dispatch's group out of the GPU's range (`exec::group_ok`): noted, the first 16, with the
/// packet that set its group registers last and the table it loaded them from as guest memory
/// holds it now (`pm4::GroupSrc`); the executor refuses the dispatch.
fn group_note(regs: &Regs, prog: Option<u64>, local: [u32; 3], site: &str) {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16 {
        return;
    }
    let g = regs.group_src;
    let code = (regs.get(Space::Sh, 0x20C) as u64) << 8 | (regs.get(Space::Sh, 0x20D) as u64 & 0xFF) << 40;
    let table_now = if g.table != 0 {
        let mut now = [0u32; 16];
        let k = (2 * g.n as usize).min(16);
        if Guest.read(g.table, &mut now[..k]) { format!("{:x?}", &now[..k]) } else { "not readable".to_string() }
    } else {
        "none".to_string()
    };
    crate::warn!(
        "native exec: a dispatch of {} (code {code:#x}) with a group of {local:?}, more than the GPU runs, met by the {site}: refused; its group registers set last by op {:#x} at dword {} ({} words or pairs, payload {:x?}; the group's pairs as read {:x?}; their table {:#x} holds now {table_now}); RSRC2 {:#x}",
        prog.map_or("a program".to_string(), |h| format!("program {h:016x}")),
        g.op,
        g.at,
        g.n,
        g.words,
        g.pairs,
        g.table,
        regs.get(Space::Sh, 0x213)
    );
}

/// A dispatch refused for a shape the title made no object in for its code
/// (`exec::shape_made`): counted, the first 24 noted with the title's objects for the code, the
/// packet that set the group registers last, the table it loaded them from and the table's
/// words now and their owner (the misread's source, open).
fn shape_note(regs: &Regs, code: u64, local: [u32; 3], rsrc2: u32) {
    let n = super::exec::SHAPES_REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n >= 24 {
        return;
    }
    let g = regs.group_src;
    let table_now = if g.table != 0 {
        let mut now = [0u32; 16];
        let k = (2 * g.n as usize).min(16);
        if Guest.read(g.table, &mut now[..k]) { format!("{:x?}", &now[..k]) } else { "not readable".to_string() }
    } else {
        "none".to_string()
    };
    crate::warn!(
        "native shadow: a dispatch of the code at {code:#x} in group {local:?}, RSRC2 {rsrc2:#x}, a shape the title made no object in for that code (its objects: {}), refused ({} so far); its group registers set last by op {:#x} at dword {} ({} words {:x?}; register pairs {:x?}), from a table at {:#x} (owner {}) whose words are now {table_now}",
        super::exec::cs_objects_of(code),
        n + 1,
        g.op,
        g.at,
        g.n,
        g.words,
        g.pairs,
        g.table,
        if g.table != 0 { crate::engine::owner(g.table) } else { 0 }
    );
}

/// `DS_NATIVE_WALK_LIST=0`: the walk decodes every submission itself, takes the records the
/// pre-walk wrote command by command and makes each draw's plan, as before 2026-11-30 night.
/// Otherwise the records' pre-walk hands the walk each submission as a list of decoded commands
/// (`PreCmd`: stages with their records, dispatches' sizes, draws' plans, effects, flips), and the
/// walk runs the executor's front over it with no registers, no second decode and no lookups
/// (`walk_list`). In steady play the walk is the frame's critical path (the title waits for each
/// frame's GPU work): ~40 ms a flip at Sec01, of which the decode, the records' hand-over and the
/// plans were ~a quarter, the pre-walk's thread ~38% busy (NATIVE-FINDINGS.md 2026-11-30 ~21:10).
fn walk_list_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_WALK_LIST").ok().as_deref() != Some("0") && walk_thread() && prewalk_mode() == 1 && prewalk_split() && pre_records() == 1)
}

/// A stage the records' pre-walk decoded for the walk's list (`walk_list`).
enum PreStage {
    /// Its record written: the program, its writer, its address and the record.
    Done { kind: u8, prog: &'static Prog, w: &'static Writer<'static>, addr: u64, rec: std::sync::Arc<PreRec> },
    /// A program the walk has not made yet, or a record the pre-walk could not write: the walk
    /// makes and writes it, `record`'s way.
    Raw { kind: u8, addr: u64, nuser: u16, user: Vec<u32> },
    /// A program made before that failed.
    Missing { kind: u8, addr: u64 },
    /// Its record to write on the records' thread (`rec_thread_on`), which makes it `Done` (or
    /// `Raw` where the writer fails) before the walk gets it.
    Todo { kind: u8, prog: &'static Prog, w: &'static Writer<'static>, addr: u64, nuser: u16, user: Vec<u32> },
}

/// A command the records' pre-walk decoded, in its submission's order (`walk_list`).
enum PreCmd {
    Dispatch { stage: PreStage, groups: ::native::exec::Groups, initiator: u32, local: [u32; 3], rsrc2: (u32, u32) },
    Draw { stages: Vec<PreStage>, planned: Result<super::draws::Plan, &'static str> },
    /// A draw with a stage the walk makes: the registers its plan needs.
    DrawRaw { stages: Vec<PreStage>, regs: Box<Regs>, ds: DrawState, cmd: Command },
    Effect { op: u32, payload: pm4::Words },
    Cond(Option<u64>),
    /// A flip, with when the pre-walk and the records' thread handed its chunk on
    /// (`hand_clock_ns`, 0 where none did: the chain's walk part by stage, `exec::chain_note`).
    Flip { args: pm4::Words, at: u64, stamps: [u64; 2] },
    Lod(pm4::Words),
    /// Alone mode: WaitUntilSafeForRendering (handle, display buffer index), `Front::safe_wait`.
    SafeWait(i32, i32),
}

/// The flip the walk walks now: when the pre-walk and the records' thread handed its chunk on
/// (`PreCmd::Flip`'s stamps), taken by `exec::Front::flip`.
pub(crate) static FLIP_STAMPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The records' pre-walk's commands for the walk, in chunks as it decodes them: (the chunk's
/// number, `CHUNK_N`, the submission, the chunk, the submission's last). Taken in the pre-walk's
/// order (`next_chunk`), so the walk reads them as they come; whole submissions made the walk
/// wait for each before it began it (-204135: the walk ~4-5 ms a flip slower though its commands
/// took less).
static PRE_CHUNKS: OnceLock<(parking_lot::Mutex<std::sync::mpsc::Sender<(u64, u64, Vec<PreCmd>, bool)>>, parking_lot::Mutex<std::sync::mpsc::Receiver<(u64, u64, Vec<PreCmd>, bool)>>)> = OnceLock::new();
/// The commands a chunk holds before it is handed over.
const PRE_CHUNK: usize = 32;
/// The pre-walk's chunks so far: each chunk's number, the order the walk takes them in
/// (`next_chunk`).
static CHUNK_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The pre-walk's chunks in its order (`CHUNK_N`) for the walk: the records' workers hand each on
/// as they finish it, out of order while two work (`rec_par_on`); a chunk come early waits here
/// for its turn.
static CHUNKS_AHEAD: Mutex<(u64, std::collections::BTreeMap<u64, (u64, Vec<PreCmd>, bool)>)> = Mutex::new((0, std::collections::BTreeMap::new()));

/// The walk's next chunk in the pre-walk's order (`CHUNKS_AHEAD`): (submission, chunk, last).
/// With `walk_helps`, a chunk the records' workers have not begun is written by the walk itself
/// while the one it needs is not done (`walk_writes`).
fn next_chunk(rx: &std::sync::mpsc::Receiver<(u64, u64, Vec<PreCmd>, bool)>) -> Option<(u64, Vec<PreCmd>, bool)> {
    let mut g = CHUNKS_AHEAD.lock();
    loop {
        let next = g.0;
        if let Some(c) = g.1.remove(&next) {
            g.0 += 1;
            return Some(c);
        }
        // (Only while the workers are behind by more than the chunks they hold: at window 2's
        // spot, where the walk sets the pace, a chunk taken at each short wait cost it more than
        // the waits, -0.5%, wh2 -075200.)
        let behind = CHUNK_N.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(next + g.1.len() as u64);
        let got = match rx.try_recv() {
            Ok(c) => Some(c),
            Err(std::sync::mpsc::TryRecvError::Disconnected) => return None,
            Err(std::sync::mpsc::TryRecvError::Empty) if behind >= WALK_HELP_BEHIND => walk_writes(),
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
        };
        let (n, s, chunk, last) = match got {
            Some(c) => c,
            None => rx.recv().ok()?,
        };
        if n == next {
            g.0 += 1;
            return Some((s, chunk, last));
        }
        g.1.insert(n, (s, chunk, last));
    }
}
/// The walk's waits for a chunk: count and nanoseconds.
pub(super) static LIST_WAITS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

fn pre_chunks() -> &'static (parking_lot::Mutex<std::sync::mpsc::Sender<(u64, u64, Vec<PreCmd>, bool)>>, parking_lot::Mutex<std::sync::mpsc::Receiver<(u64, u64, Vec<PreCmd>, bool)>>) {
    PRE_CHUNKS.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel();
        (parking_lot::Mutex::new(tx), parking_lot::Mutex::new(rx))
    })
}

/// The pre-walk's commands so far handed to the walk (`last`: the submission's end), through the
/// records' thread with `rec_thread_on`.
fn pre_send(ps: &mut PreState, last: bool) {
    // (The next chunk's list sized ahead: taken empty, it grew five times a chunk.)
    let mut chunk = std::mem::replace(&mut ps.list, Vec::with_capacity(PRE_CHUNK + 8));
    if std::mem::take(&mut ps.flip_listed) {
        stamp_flips(&mut chunk, 0);
    }
    let n = CHUNK_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if ps.rec_thread {
        let _ = rec_chunks().0.lock().send((n, ps.seq, chunk, last));
    } else {
        let _ = pre_chunks().0.lock().send((n, ps.seq, chunk, last));
    }
}

/// A chunk's flips stamped as handed on by the pre-walk (0) or the records' thread (1).
fn stamp_flips(chunk: &mut [PreCmd], k: usize) {
    let now = hand_clock_ns();
    for c in chunk.iter_mut() {
        if let PreCmd::Flip { stamps, .. } = c {
            stamps[k] = now;
        }
    }
}

/// The records' pre-walk in two threads (on, `DS_NATIVE_REC_THREAD=0` off). The pre-walk decodes,
/// plans and lists each submission's commands, their stages' records left to write
/// (`PreStage::Todo`); the records' thread (`native-records`) writes them in the same order, as
/// the pre-walk did, and hands each chunk on to the walk. At the level load the pre-walk 27-28 ->
/// 13-14 ms a flip, the records' thread 16-17, the walk's waits for its lists 4.2 -> ~1, the turn
/// +3.2% (NATIVE-FINDINGS.md 2026-12-03: it lost while the executor set the pace).
fn rec_thread_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| walk_list_on() && std::env::var("DS_NATIVE_REC_THREAD").ok().as_deref() != Some("0"))
}

/// The pre-walk's chunks for the records' thread (`rec_thread_on`), as `PRE_CHUNKS` carries them.
static REC_CHUNKS: OnceLock<(parking_lot::Mutex<std::sync::mpsc::Sender<(u64, u64, Vec<PreCmd>, bool)>>, parking_lot::Mutex<std::sync::mpsc::Receiver<(u64, u64, Vec<PreCmd>, bool)>>)> = OnceLock::new();

fn rec_chunks() -> &'static (parking_lot::Mutex<std::sync::mpsc::Sender<(u64, u64, Vec<PreCmd>, bool)>>, parking_lot::Mutex<std::sync::mpsc::Receiver<(u64, u64, Vec<PreCmd>, bool)>>) {
    REC_CHUNKS.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel();
        (parking_lot::Mutex::new(tx), parking_lot::Mutex::new(rx))
    })
}

/// The records' threads' busy time (ns, both workers') and their ids (the guest profiler's
/// `DS_PROFILE_EXEC=1`).
pub(super) static REC_THREAD_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static REC_TID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
pub static REC2_TID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The records written by two workers (`native-records`, `native-records2`), each taking the
/// pre-walk's next chunk as it is free, the walk taking them in the pre-walk's order
/// (`next_chunk`); on by default since 2026-12-09, once the lister ran on its own thread
/// (`DS_NATIVE_REC_PAR=0` one worker, `native set recpar 0|1` live). At window 2's spot uncapped
/// (rc1 -140324, ABBA): +3.2%, the chain's walk part 6.3-6.7 -> 4.1-4.5 ms, the two workers ~3 ms
/// a flip busier together than one. Not with the records' censuses (`rec_census_on`,
/// `rec_wait_on`).
fn rec_par_on() -> bool {
    static E: OnceLock<bool> = OnceLock::new();
    ::native::exec::ab(&super::exec::AB_REC_PAR, || *E.get_or_init(|| std::env::var("DS_NATIVE_REC_PAR").ok().as_deref() != Some("0")))
}

/// A records' worker (`rec_thread_on`; the second while `rec_par_on`): each chunk it takes has its
/// records written in order, each submission's last record of each kind given out again as the
/// pre-walk gives it (`pre_record_rec`). A chunk after one the other worker took begins its runs
/// and last records afresh, so a run's members always follow their first in the walk's order.
/// `native set walkhelps 0|1` (on by default, `DS_NATIVE_WALK_HELPS=0` off; section 10 step 4):
/// the walk, waiting for its next chunk's records while the workers are behind
/// (`WALK_HELP_BEHIND`), writes those of a chunk the records' workers have not begun itself
/// (`walk_writes`), on its own core. At the save's place it waited ~2.4 ms a flip for them, most
/// of it in part B, and more workers on the shared cores had cost the other stages more than
/// they gave (NATIVE-TRIED.md). +0.7% there (wh1 -074725, wh4 -080119), the same at window 2's
/// spot (wh3 -075733; NATIVE-FINDINGS.md 2026-12-10).
fn walk_helps() -> bool {
    ::native::exec::ab(&super::exec::AB_WALK_HELPS, || std::env::var("DS_NATIVE_WALK_HELPS").ok().as_deref() != Some("0"))
}

/// The chunks the pre-walk has handed on past the walk's next before the walk writes one itself
/// (`walk_helps`): the two the workers hold and two more waiting.
const WALK_HELP_BEHIND: u64 = 4;

/// The chunks the walk wrote itself (`walk_writes`): count and nanoseconds.
pub(super) static WALK_WROTE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

thread_local! {
    /// The walk's own records' state for `walk_writes`: its writer's state, the submission and
    /// the number of the last chunk it wrote.
    static WALK_PS: std::cell::RefCell<Option<(PreState, u64, u64)>> = const { std::cell::RefCell::new(None) };
    /// The time `walk_writes` took since the walk last asked (`take_walk_wrote_ns`).
    static WALK_WROTE_NS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// The nanoseconds the walk spent writing records since it last asked (not a wait for its lists).
pub(super) fn take_walk_wrote_ns() -> u64 {
    WALK_WROTE_NS.with(|c| c.replace(0))
}

/// One chunk the records' workers have not begun, its records written on the walk's thread as a
/// worker writes them (`rec_thread`, without its diagnoses), or none to take.
fn walk_writes() -> Option<(u64, u64, Vec<PreCmd>, bool)> {
    use std::sync::atomic::Ordering;
    if !walk_helps() || !rec_thread_on() || rec_census_on() || rec_wait_on() {
        return None;
    }
    let got = {
        let rx = rec_chunks().1.try_lock()?;
        rx.try_recv().ok()?
    };
    let t = super::exec::Tick::now();
    let (n, s, mut chunk, last) = got;
    WALK_PS.with(|w| {
        let mut w = w.borrow_mut();
        let (ps, seq, prev_n) = w.get_or_insert_with(|| {
            let mut ps = PreState { records: true, list_on: true, ..Default::default() };
            ps.tpl_links.reserve(4096);
            ps.member_vary.reserve(4096);
            (ps, u64::MAX, u64::MAX)
        });
        if s != *seq || n != prev_n.wrapping_add(1) {
            *seq = s;
            ps.last = Default::default();
            ps.run = Default::default();
        }
        *prev_n = n;
        let mut flip = false;
        for c in chunk.iter_mut() {
            match c {
                PreCmd::Dispatch { stage, .. } => rec_fill(ps, stage),
                PreCmd::Draw { stages, .. } | PreCmd::DrawRaw { stages, .. } => {
                    for st in stages.iter_mut() {
                        rec_fill(ps, st);
                    }
                }
                PreCmd::Flip { .. } => {
                    flip = true;
                    ps.flips += 1;
                }
                _ => {}
            }
        }
        if flip {
            stamp_flips(&mut chunk, 1);
        }
        ps.cost.clear();
    });
    let ns = t.elapsed().as_nanos() as u64;
    WALK_WROTE[0].fetch_add(1, Ordering::Relaxed);
    WALK_WROTE[1].fetch_add(ns, Ordering::Relaxed);
    WALK_WROTE_NS.with(|c| c.set(c.get() + ns));
    Some((n, s, chunk, last))
}

fn rec_thread(worker: usize) {
    use std::sync::atomic::Ordering;
    crate::thread::pin_native();
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    if worker == 0 {
        REC_TID.store(tid, Ordering::Relaxed);
    } else {
        REC2_TID.store(tid, Ordering::Relaxed);
    }
    let mut ps = PreState { records: true, list_on: true, ..Default::default() };
    if rec_census_on() {
        ps.census = Some(Box::default());
    }
    // (The worker's own lists sized here, outside the records' slabs, `rec_slab_on`.)
    ps.tpl_links.reserve(4096);
    ps.member_vary.reserve(4096);
    let mut seq = u64::MAX;
    let mut prev_n = u64::MAX;
    // (`rec_wait_on`: past a memory wait of the title's on a label no GPU command writes, not met
    // at this thread, in this submission; the labels the title's GPU commands write.)
    let census = rec_wait_on();
    let mut past_unmet = false;
    let mut gpu_labels: std::collections::HashSet<u64> = std::collections::HashSet::new();
    // (The unmet waits' labels of the other kind, by the flip that met them: written by a later GPU
    // command of the title's, or by none within 4 flips.)
    let mut pending: HashMap<u64, Pend> = HashMap::new();
    // (Each such flag's address, by the flip its flag turned met in guest memory.)
    let mut lifes: HashMap<u64, u64> = HashMap::new();
    // (The flags met at once from an earlier flip, watched in guest memory: a 0 seen since the last
    // such pass, and whether the flag is 64 bits wide.)
    let mut watched: HashMap<u64, (bool, bool)> = HashMap::new();
    let mut polled = 0u64;
    loop {
        // (The second worker takes chunks only while `rec_par_on`.)
        if worker > 0 && !rec_par_on() {
            std::thread::sleep(std::time::Duration::from_millis(2));
            continue;
        }
        let got = rec_chunks().1.lock().recv();
        let Ok((n, s, mut chunk, last)) = got else { break };
        let t = super::exec::Tick::now();
        let mut flip = false;
        if s != seq {
            seq = s;
            ps.last = Default::default();
            ps.run = Default::default();
            past_unmet = false;
        } else if n != prev_n.wrapping_add(1) {
            // (After a chunk the other worker took: its runs and last records are not this one's
            // to go on with.)
            ps.last = Default::default();
            ps.run = Default::default();
        }
        prev_n = n;
        // (The unmet others' flags polled in guest memory every ~0.2 ms: when each turned met.)
        if census && !(pending.is_empty() && watched.is_empty()) && hand_clock_ns() > polled + 200_000 {
            let now = hand_clock_ns();
            polled = now;
            for (&a, wt) in watched.iter_mut().filter(|(_, wt)| !wt.0) {
                if crate::gpu::cp::guest_readable(a, if wt.1 { 8 } else { 4 }) {
                    let v = unsafe { if wt.1 { std::ptr::read_volatile(a as *const u64) } else { std::ptr::read_volatile(a as *const u32) as u64 } };
                    if v == 0 {
                        wt.0 = true;
                        RESET_SEEN.lock().get_or_insert_with(std::collections::HashSet::new).insert(a);
                        let k = RESET_LOGS.fetch_add(1, Ordering::Relaxed);
                        if k < 80 {
                            crate::info!("native shadow: the records' thread saw flag {a:#x} 0 in guest memory after its last pass");
                        }
                    }
                }
            }
            for (&a, pd) in pending.iter_mut().filter(|(_, pd)| pd.met.is_none()) {
                if crate::gpu::cp::guest_readable(a, if pd.wide { 8 } else { 4 }) {
                    let v = unsafe { if pd.wide { std::ptr::read_volatile(a as *const u64) } else { std::ptr::read_volatile(a as *const u32) as u64 } };
                    if wait_met(pd.func, v & pd.mask, pd.reference & pd.mask) {
                        pd.met = Some(now - pd.at);
                        if lifes.len() > 1 << 17 {
                            lifes.clear();
                        }
                        lifes.insert(a, ps.flips);
                    }
                }
            }
        }
        for c in chunk.iter_mut() {
            if census && matches!(c, PreCmd::Dispatch { .. } | PreCmd::Draw { .. } | PreCmd::DrawRaw { .. }) {
                REC_WAITS[7].fetch_add(1, Ordering::Relaxed);
                if past_unmet {
                    REC_WAITS[6].fetch_add(1, Ordering::Relaxed);
                }
            }
            match c {
                PreCmd::Dispatch { stage, .. } => rec_fill(&mut ps, stage),
                PreCmd::Draw { stages, .. } | PreCmd::DrawRaw { stages, .. } => {
                    for st in stages.iter_mut() {
                        rec_fill(&mut ps, st);
                    }
                }
                PreCmd::Effect { op, payload } if census => {
                    let w = |k: usize| payload.get(k).copied().unwrap_or(0);
                    let a64 = |lo: u32, hi: u32| lo as u64 | (hi as u64) << 32;
                    let mut written: Option<(u64, u64)> = None;
                    match *op {
                        pm4::op::RELEASE_MEM | pm4::op::EVENT_WRITE_EOP if matches!((w(1) >> 29) & 7, 1 | 2) => {
                            let a = a64(w(2) & !3, w(3));
                            if gpu_labels.len() < 1 << 16 {
                                gpu_labels.insert(a);
                            }
                            written = Some((a, 8));
                        }
                        pm4::op::WRITE_DATA if matches!((w(0) >> 8) & 0xF, 1 | 2 | 5) => {
                            let a = a64(w(1), w(2));
                            if gpu_labels.len() < 1 << 16 {
                                gpu_labels.insert(a);
                            }
                            written = Some((a, 4 * payload.len().saturating_sub(3) as u64));
                        }
                        pm4::op::DMA_DATA if (w(0) >> 20) & 3 == 0 => {
                            written = Some((a64(w(3), w(4)), (w(5) & 0x03FF_FFFF) as u64));
                        }
                        pm4::op::WAIT_REG_MEM | pm4::op::WAIT_REG_MEM64 => {
                            let r = rec_wait_at(*op, payload, &gpu_labels);
                            let la = pm4::wait_addr(w(1), w(2), *op == pm4::op::WAIT_REG_MEM64);
                            if r == 1 && !gpu_labels.contains(&la) {
                                REC_WAITS[3].fetch_add(1, Ordering::Relaxed);
                                // (In the same flip: another waiter of the same flag, set already. In an
                                // earlier flip: the flag of an earlier use, never reset, or written back
                                // after the title reused its frame memory.)
                                if let Some(&f) = lifes.get(&la) {
                                    if f != ps.flips {
                                        let full = watched.len() >= 4096;
                                        match watched.get_mut(&la) {
                                            Some(wt) => {
                                                let n = REC_WAITS[if wt.0 { 16 } else { 17 }].fetch_add(1, Ordering::Relaxed);
                                                if wt.0 && n < 40 {
                                                    crate::info!("native shadow: the records' thread met a memory wait at once on flag {la:#x}, 0 in guest memory since its last pass (flip {})", ps.flips);
                                                }
                                                wt.0 = false;
                                            }
                                            None if !full => {
                                                watched.insert(la, (false, *op == pm4::op::WAIT_REG_MEM64));
                                            }
                                            None => {}
                                        }
                                    }
                                    let n = REC_WAITS[if f == ps.flips { 4 } else { 5 }].fetch_add(1, Ordering::Relaxed);
                                    if f != ps.flips && n < 30 {
                                        crate::info!("native shadow: the records' thread met a memory wait at once on flag {la:#x}, which an earlier wait's flag there had turned met by its flip {f} (now {})", ps.flips);
                                    }
                                }
                            }
                            if r == 3 {
                                past_unmet = true;
                                if pending.len() < 1 << 16 {
                                    let wide = *op == pm4::op::WAIT_REG_MEM64;
                                    let (reference, mask) = if wide { (a64(w(3), w(4)), a64(w(5), w(6))) } else { (w(3) as u64, w(4) as u64) };
                                    pending.entry(la).or_insert(Pend { flip: ps.flips, at: hand_clock_ns(), wide, func: w(0) & 7, reference, mask, met: None });
                                }
                            }
                        }
                        _ => {}
                    }
                    if let Some((a, n)) = written.filter(|_| !pending.is_empty()) {
                        for k in 0..(n.min(256) / 4).max(1) {
                            if let Some(pd) = pending.remove(&(a + 4 * k)) {
                                REC_WAITS[if pd.met.is_some() { 10 } else { 8 }].fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                }
                PreCmd::Flip { .. } => {
                    flip = true;
                    ps.flips += 1;
                    if census {
                        let f = ps.flips;
                        pending.retain(|_, pd| {
                            if pd.flip + 4 > f {
                                return true;
                            }
                            // (Met in guest memory with no GPU command of the title's writing it: by
                            // how long after the records' thread passed it, <1, <3, <10, <30, more ms.)
                            match pd.met {
                                Some(d) => {
                                    let b = [1_000_000u64, 3_000_000, 10_000_000, 30_000_000].iter().position(|&l| d < l).unwrap_or(4);
                                    REC_WAITS[11 + b].fetch_add(1, Ordering::Relaxed);
                                }
                                None => {
                                    REC_WAITS[9].fetch_add(1, Ordering::Relaxed);
                                }
                            }
                            false
                        });
                    }
                    if census && ps.flips % 100 == 0 {
                        let v = |i: usize| REC_WAITS[i].load(Ordering::Relaxed);
                        crate::info!("native shadow: the records' thread at its flip {}: the title's memory waits met {}, unmet on a label its GPU commands write {}, unmet on another {} (its label written by a later GPU command {}, met in guest memory first {}; met in guest memory with no GPU command writing it after <1 ms {}, <3 {}, <10 {}, <30 {}, more {}; never met in 4 flips {}), met at once on another label {} (of them on a flag an earlier wait's had turned met at that address in the same flip {}, in an earlier flip {}; such a flag's passes after its first with a 0 seen in guest memory since its last {}, with none {}), its commands {} of them past an unmet other in their submission {} (DS_NATIVE_REC_WAIT)", ps.flips, v(0), v(1), v(2), v(8), v(10), v(11), v(12), v(13), v(14), v(15), v(9), v(3), v(4), v(5), v(16), v(17), v(7), v(6));
                    }
                    if ps.flips % 100 == 0 {
                        if let Some(c) = ps.census.as_mut() {
                            c.report(ps.flips);
                        }
                    }
                }
                _ => {}
            }
        }
        if flip {
            stamp_flips(&mut chunk, 1);
        }
        if !ps.cost.is_empty() {
            let mut g = REC_COST.lock();
            let m = g.get_or_insert_with(HashMap::new);
            for (k, c) in ps.cost.drain() {
                for (e, x) in m.entry(k).or_default().iter_mut().zip(c) {
                    *e += x;
                }
            }
        }
        REC_THREAD_NS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let _ = pre_chunks().0.lock().send((n, s, chunk, last));
    }
}

/// `DS_NATIVE_REC_WAIT=1` (a diagnosis, off by default): the records' thread counts the title's
/// memory waits it meets with their flags not yet at the value, by whether a GPU command of the
/// title's had written the flag (RELEASE_MEM, WRITE_DATA: our executor writes it once the GPU
/// passes) or not, the commands it writes records for past an unmet one of the other kind in the
/// same submission, and when each such flag turns met in guest memory (the fog fault, NATIVE.md).
/// The flags the records' thread's census saw 0 in guest memory after a pass (`DS_NATIVE_REC_WAIT`),
/// for the write-backs' count (`DS_NATIVE_WB_TURN`), and the first such sightings logged.
static RESET_SEEN: parking_lot::Mutex<Option<std::collections::HashSet<u64>>> = parking_lot::Mutex::new(None);
static RESET_LOGS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the census saw the flag at `a` reset (0 after a pass).
pub(super) fn reset_seen(a: u64) -> bool {
    RESET_SEEN.lock().as_ref().is_some_and(|s| s.contains(&a))
}

fn rec_wait_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("DS_NATIVE_REC_WAIT").ok().is_some_and(|v| v.trim() == "1" || v.trim() == "count");
        if on {
            crate::info!("native shadow: the records' thread counts the title's memory waits unmet at it (DS_NATIVE_REC_WAIT)");
        }
        on
    })
}

/// The records' thread's census of the title's memory waits (`rec_wait_on`): met, unmet on a label
/// a GPU command writes, unmet on another, met at once on another, of them on a flag an earlier
/// wait's had turned met at that address in the same flip, in an earlier flip, commands past an
/// unmet other in their submission, commands, unmet others' labels written by a later GPU command,
/// never met within 4 flips, written by a later GPU command once met in guest memory, met in guest
/// memory with none writing it by delay (5), the passes at once from an earlier flip after a flag's
/// first with a 0 seen in guest memory since its last pass, with none.
static REC_WAITS: [std::sync::atomic::AtomicU64; 18] = [const { std::sync::atomic::AtomicU64::new(0) }; 18];

/// An unmet wait of the other kind the records' thread passed (`rec_wait_on`): its flip and time,
/// its condition, and how long after it its flag turned met in guest memory.
struct Pend {
    flip: u64,
    at: u64,
    wide: bool,
    func: u32,
    reference: u64,
    mask: u64,
    met: Option<u64>,
}

fn wait_met(func: u32, v: u64, r: u64) -> bool {
    match func & 7 {
        0 => true,
        1 => v < r,
        2 => v <= r,
        3 => v == r,
        4 => v != r,
        5 => v >= r,
        6 => v > r,
        _ => false,
    }
}

/// A memory wait of the title's at the records' thread (`rec_wait_on`): 1 met at once, 2 unmet on a
/// flag a GPU command of the title's had written, 3 unmet on another, 0 not a memory wait.
fn rec_wait_at(op: u32, p: &[u32], gpu_labels: &std::collections::HashSet<u64>) -> u8 {
    use std::sync::atomic::Ordering;
    let w = |k: usize| p.get(k).copied().unwrap_or(0);
    let c = w(0);
    if (c >> 4) & 3 != 1 {
        return 0;
    }
    let wide = op == pm4::op::WAIT_REG_MEM64;
    let a64 = |lo: u32, hi: u32| lo as u64 | (hi as u64) << 32;
    let (reference, mask) = if wide { (a64(w(3), w(4)), a64(w(5), w(6))) } else { (w(3) as u64, w(4) as u64) };
    let addr = pm4::wait_addr(w(1), w(2), wide);
    let value = || -> Option<u64> {
        if !crate::gpu::cp::guest_readable(addr, if wide { 8 } else { 4 }) {
            return None;
        }
        Some(unsafe { if wide { std::ptr::read_volatile(addr as *const u64) } else { std::ptr::read_volatile(addr as *const u32) as u64 } })
    };
    let met = |v: Option<u64>| {
        v.is_none_or(|v| {
            let (v, r) = (v & mask, reference & mask);
            match c & 7 {
                0 => true,
                1 => v < r,
                2 => v <= r,
                3 => v == r,
                4 => v != r,
                5 => v >= r,
                6 => v > r,
                _ => false,
            }
        })
    };
    let first = value();
    if met(first) {
        REC_WAITS[0].fetch_add(1, Ordering::Relaxed);
        return 1;
    }
    let gpu = gpu_labels.contains(&addr);
    let n = REC_WAITS[if gpu { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
    if n < if gpu { 8 } else { 40 } {
        crate::info!("native shadow: the records' thread met a memory wait unmet on {}: label {addr:#x} func {} reference {reference:#x} mask {mask:#x}, the label {:#x}", if gpu { "a label a GPU command writes" } else { "another label" }, c & 7, first.unwrap_or(0));
    }
    if gpu {
        2
    } else {
        3
    }
}

/// `native set recslab 0|1` (A/B; NATIVE-DESIGN.md 10 step 4, the front's allocator): each record
/// the records' workers write allocated from their slabs (`recslab`): its lists and the record
/// itself, their frees on any thread one atomic decrement each. On by default since 2026-12-10:
/// at window 2's spot +4.6% (40 pairs, standard error 0.5), the records' workers 24.1 -> 16.4 ms a
/// flip, 11 MiB in 45 slabs (NATIVE-FINDINGS.md 2026-12-10). `DS_NATIVE_REC_SLAB=0` off.
pub(super) static AB_REC_SLAB: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

fn rec_slab_on() -> bool {
    ::native::exec::ab(&AB_REC_SLAB, || std::env::var("DS_NATIVE_REC_SLAB").ok().as_deref() != Some("0"))
}

/// A listed stage's record written (`PreStage::Todo` made `Done`, or `Raw` where the writer fails).
fn rec_fill(ps: &mut PreState, s: &mut PreStage) {
    if !matches!(s, PreStage::Todo { .. }) {
        return;
    }
    let PreStage::Todo { kind, prog, w, addr, nuser, user } = std::mem::replace(s, PreStage::Missing { kind: 0, addr: 0 }) else { unreachable!() };
    super::exec::slow_spin(&super::exec::AB_SLOW_REC, 1);
    let cost = rec_cost_on();
    let t0 = super::exec::Tick::now();
    let prev = if cost { ps.last[(kind as usize).min(3)].clone() } else { None };
    let r = {
        let _slab = rec_slab_on().then(|| crate::recslab::Scope::enter_as(1));
        pre_record_rec(ps, prog, w, kind, addr, user)
    };
    if cost {
        let ns = t0.elapsed().as_nanos() as u64;
        let c = match &r {
            Ok(p) if prev.as_ref().is_some_and(|q| std::sync::Arc::ptr_eq(p, q)) => 0,
            Ok(p) if p.member.is_some() => 1,
            Ok(_) => 2,
            Err(_) => 3,
        };
        let e = ps.cost.entry((prog.hash, kind)).or_default();
        e[2 * c] += 1;
        e[2 * c + 1] += ns;
    }
    *s = match r {
        Ok(rec) => PreStage::Done { kind, prog, w, addr, rec },
        Err(user) => PreStage::Raw { kind, addr, nuser, user },
    };
}

/// `DS_NATIVE_REC_COST=1` (diagnosis): the records' workers' time by program and stage kind
/// (`rec_fill`), each record reused as the last of its kind, a run's member, whole or refused;
/// reported with the item runs (`exec::item_runs_report`'s caller).
pub(super) fn rec_cost_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_REC_COST").ok().as_deref() == Some("1"))
}

/// `rec_cost_on`'s counts by (program, stage kind): each class's records and nanoseconds; the
/// workers' chunk time at the last report.
static REC_COST: parking_lot::Mutex<Option<HashMap<(u64, u8), [u64; 8]>>> = parking_lot::Mutex::new(None);
static REC_COST_BUSY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `rec_cost_on`'s report: a flip's records and time by stage kind, then the costliest programs.
pub(super) fn rec_cost_report(fl: f64) {
    use std::sync::atomic::Ordering;
    if !rec_cost_on() {
        return;
    }
    let Some(m) = REC_COST.lock().take() else { return };
    let busy = REC_THREAD_NS.load(Ordering::Relaxed);
    let busy = busy.saturating_sub(REC_COST_BUSY.swap(busy, Ordering::Relaxed)) as f64 / 1e6 / fl.max(1.0);
    let mut v: Vec<((u64, u8), [u64; 8])> = m.into_iter().collect();
    let mut by_kind = [[0u64; 8]; 4];
    for (k, c) in &v {
        for (b, x) in by_kind[(k.1 as usize).min(3)].iter_mut().zip(c) {
            *b += x;
        }
    }
    let ns = |c: &[u64; 8]| c[1] + c[3] + c[5] + c[7];
    v.sort_by_key(|e| std::cmp::Reverse(ns(&e.1)));
    let cls = |c: &[u64; 8]| -> String {
        let f = |i: usize| if c[2 * i] == 0 { String::new() } else { format!(", {} {:.0} at {:.2} us", ["reused", "members", "whole", "refused"][i], c[2 * i] as f64 / fl, c[2 * i + 1] as f64 / 1e3 / c[2 * i] as f64) };
        format!("{:.2} ms{}{}{}{}", ns(c) as f64 / 1e6 / fl, f(0), f(1), f(2), f(3))
    };
    let all: u64 = by_kind.iter().map(ns).sum();
    let kinds = ["dispatches", "pixel stages", "vertex stages", "other stages"];
    let tot: Vec<String> = (0..4).filter(|&i| ns(&by_kind[i]) > 0).map(|i| format!("{} {}", kinds[i], cls(&by_kind[i]))).collect();
    crate::info!("native shadow: the records' workers, a flip in the last {fl:.0} flips: busy {busy:.2} ms, their records {:.2} ms: {} (DS_NATIVE_REC_COST)", all as f64 / 1e6 / fl, tot.join("; "));
    let top: Vec<String> = v.iter().take(16).map(|((h, k), c)| format!("{h:016x} {} {}", ["cs", "ps", "vs", "k3"][(*k as usize).min(3)], cls(c))).collect();
    crate::info!("native shadow: the records' workers by program, the costliest: {}", top.join("; "));
}

/// A record: its program's address, user words, words, sources, outcome and image owners. The
/// pre-walk's and the walk's own; the walk's ops carry it as it is (`exec::RecRef`), copying its
/// words only where the executor changes them.
pub(super) struct PreRec {
    pub(super) addr: u64,
    pub(super) user: Vec<u32>,
    pub(super) rec: Vec<u32>,
    pub(super) srcs: ::native::record::Sources,
    pub(super) outcome: Outcome,
    pub(super) owners: Vec<u8>,
    /// Its run (`item_runs`): the run's first record's number, its members' too; 0 outside runs.
    pub(super) run: u64,
    /// A run's member: the words, resources and loads that are its own, the rest its first's
    /// (`Writer::member`).
    pub(super) member: Option<Box<::native::record::MemberParts>>,
    /// The walk's stretch (`Front::take_gen`) whose takes listed this record's reads
    /// (`exec::lean_walk`); 0 none.
    pub(super) walk_taken: std::sync::atomic::AtomicU64,
    /// Its reads as page runs (`exec::take_runs_on`): the records' workers' as they write it, else
    /// the walk's at its first use.
    pub(super) runs: std::sync::OnceLock<super::exec::TakeRuns>,
}

impl PreRec {
    /// A record of nothing (`exec::RecRef::stand_in`).
    pub(super) fn empty() -> PreRec {
        PreRec { addr: 0, user: Vec::new(), rec: Vec::new(), srcs: Default::default(), outcome: Default::default(), owners: Vec::new(), run: 0, member: None, walk_taken: Default::default(), runs: Default::default() }
    }
}

/// The pre-walk's records by (submission, command, stage kind); its position, (submission << 24)
/// | the commands done in it; the submission the walk is on.
static PRE_RECS: Mutex<std::collections::BTreeMap<(u64, u32, u8), std::sync::Arc<PreRec>>> = Mutex::new(std::collections::BTreeMap::new());
static PRE_POS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static CUR_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Records the walk took from the pre-walk, wrote itself, waited for (and its microseconds),
/// compared (`check`), equal, differing in load words only, differing elsewhere.
static PRE_REC_STATS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// The pre-walk's record of this command's stage `kind`, when it wrote one for the same program
/// and user words.
fn take_pre(idx: u32, kind: u8, addr: u64, user: &[u32], n: usize) -> Option<std::sync::Arc<PreRec>> {
    use std::sync::atomic::Ordering;
    let seq = CUR_SEQ.load(Ordering::Acquire);
    let want = (seq << 24) | (idx as u64 + 1);
    let p = PRE_POS.load(Ordering::Acquire);
    if p < want && (p >> 24) == seq {
        let t = Instant::now();
        while PRE_POS.load(Ordering::Acquire) < want && t.elapsed() < std::time::Duration::from_micros(2000) {
            std::hint::spin_loop();
        }
        PRE_REC_STATS[2].fetch_add(1, Ordering::Relaxed);
        PRE_REC_STATS[3].fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
    let r = PRE_RECS.lock().remove(&(seq, idx, kind))?;
    (r.addr == addr && r.user == user && r.rec.len() == n).then_some(r)
}

/// `DS_NATIVE_LIST_CHECK=1` (diagnosis): each record the walk takes from the pre-walk's list
/// written again by the walk and compared (`pre_check`; the counts in the pre-walk records'
/// report).
fn list_check_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_LIST_CHECK").ok().as_deref() == Some("1"))
}

/// `DS_NATIVE_PRE_RECORDS=check`: the pre-walk's record against the one the walk just wrote.
fn pre_check(p: &PreRec, rec: &[u32], srcs: &::native::record::Sources, r: &Result<Outcome, String>, owners: &[u8], kind: u8, addr: u64) {
    use std::sync::atomic::Ordering;
    PRE_REC_STATS[4].fetch_add(1, Ordering::Relaxed);
    let in_loads = |i: usize| p.srcs.loads.iter().any(|&(at, _, c)| (at as usize) <= i && i < at as usize + c as usize);
    let diff: Vec<usize> = (0..rec.len()).filter(|&i| p.rec[i] != rec[i]).collect();
    let outside: Vec<usize> = diff.iter().copied().filter(|&i| !in_loads(i)).collect();
    let mut what: Vec<String> = Vec::new();
    if let Some(&i) = outside.first() {
        what.push(format!("record word {i} (not a load word; {} such): {:#x}, the walk's {:#x}", outside.len(), p.rec[i], rec[i]));
    }
    if p.srcs.ranges != srcs.ranges {
        what.push("buffer ranges".to_string());
    }
    if p.srcs.images != srcs.images {
        what.push("image sources".to_string());
    }
    if r.as_ref().ok() != Some(&p.outcome) {
        what.push(format!("outcome {:?}, the walk's {:?}", p.outcome, r));
    }
    if p.owners != owners {
        what.push("image owners".to_string());
    }
    if !what.is_empty() {
        let d = PRE_REC_STATS[7].fetch_add(1, Ordering::Relaxed);
        if d < 12 {
            crate::warn!("native shadow: a pre-walk record differed: kind {kind}, program {addr:#x}: {}", what.join("; "));
        }
    } else if diff.is_empty() {
        PRE_REC_STATS[5].fetch_add(1, Ordering::Relaxed);
    } else {
        PRE_REC_STATS[6].fetch_add(1, Ordering::Relaxed);
    }
}

/// Stage kinds: 0 compute, 1 pixel, 2 NGG vertex.
fn stage_regs(kind: u8) -> (u32, u32, u32, usize) {
    match kind {
        0 => (0x20C, 0x213, 0x240, 16),
        1 => (0x008, 0x00B, 0x00C, 32),
        _ => (0x0C8, 0x08B, 0x08C, 32),
    }
}

fn user_count(kind: u8, rsrc2: u32) -> u16 {
    if kind == 0 { ((rsrc2 >> 1) & 0x1F).min(16) as u16 } else { (((rsrc2 >> 1) & 0x1F) | (((rsrc2 >> 27) & 1) << 5)).min(32) as u16 }
}

/// Programs read their data-only scalar loads on the GPU, from the mirror (`make_prog`;
/// NATIVE-DESIGN.md 8.2), on by default since 2026-12-02 (the black fault it brought was the boot's
/// first commands walked before the executor's start, `exec::EXEC_READY`); `DS_NATIVE_GPU_LOADS=0`
/// off (diagnosis: each load copied into the record by the walk and read again at execution).
pub(super) fn gpu_loads_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_GPU_LOADS").ok().as_deref() != Some("0"))
}

/// Each translated block nested in its dominator's guarded region and joins unguarded
/// (`rdna::translate::Spec::dom_nest`, main's `tune block_chain` 3 default: its swamp's GPU time a
/// frame -18%) instead of a flat chain of guarded blocks (`make_prog`); `DS_NATIVE_DOM_NEST=0` the
/// flat chain. On by default since 2026-12-03 (three boots each at the level load): the GPU 29.3
/// -> 26.3 ms a flip there, the turn after it 28.7 -> 31.4 flips a second (NATIVE-FINDINGS.md
/// 2026-12-03). It had stayed off for the level load's fog fault (the fog volume of
/// 0e79003bb1da88ac computed NaN and below zero, kept by its history), 4 of 5 runs with it on
/// 2026-12-02 morning; in the A/B that made it the default the fault came in 1 of 3 boots with it
/// and 2 of 3 without, so the fault is not the nesting's. For a search (diagnosis):
/// `DS_NATIVE_DOM_NEST_KINDS` the stages nested (`c`, `p`, `v`; all by default),
/// `DS_NATIVE_DOM_NEST_SKIP=<hash>[,<hash>...]` programs left flat, and
/// `DS_NATIVE_DOM_NEST_HALF=<bit>:<0|1>` only programs whose hash has that bit so.
/// `DS_NATIVE_PORTABLE_KEEP=<hash>+...` (diagnosis, 2026-12-13: the RTX 50 path's colours at the
/// tutorial's lightning): on a device not checked for the lane modes, these compute programs (main's
/// code hash, `shaders::hash_words`) keep the modes main's lists give them instead of the portable
/// ones; `all` keeps them for every program.
fn portable_keep(mh: u64) -> bool {
    static V: OnceLock<(bool, Vec<u64>)> = OnceLock::new();
    let (all, list) = V.get_or_init(|| {
        let v = std::env::var("DS_NATIVE_PORTABLE_KEEP").unwrap_or_default();
        (v.trim() == "all", v.split(['+', ',']).filter_map(|h| u64::from_str_radix(h.trim().trim_start_matches("0x"), 16).ok()).collect())
    });
    *all || list.contains(&mh)
}

pub(super) fn dom_nest_for(kind: u8, hash: u64) -> bool {
    struct Sel {
        on: bool,
        kinds: String,
        skip: Vec<u64>,
        half: Option<(u32, u64)>,
    }
    static SEL: std::sync::OnceLock<Sel> = std::sync::OnceLock::new();
    let s = SEL.get_or_init(|| Sel {
        on: std::env::var("DS_NATIVE_DOM_NEST").ok().as_deref() != Some("0"),
        kinds: std::env::var("DS_NATIVE_DOM_NEST_KINDS").unwrap_or_else(|_| "cpv".to_string()),
        skip: std::env::var("DS_NATIVE_DOM_NEST_SKIP").unwrap_or_default().split(',').filter_map(|h| u64::from_str_radix(h.trim(), 16).ok()).collect(),
        half: std::env::var("DS_NATIVE_DOM_NEST_HALF").ok().and_then(|v| {
            let (b, x) = v.split_once(':')?;
            Some((b.trim().parse().ok()?, x.trim().parse().ok()?))
        }),
    });
    let k = match kind {
        0 => 'c',
        1 => 'p',
        _ => 'v',
    };
    s.on && s.kinds.contains(k) && !s.skip.contains(&hash) && s.half.is_none_or(|(b, x)| (hash >> (b & 63)) & 1 == x)
}

/// A program's identity across runs: its code's hash, its stage and its user SGPRs (the code's
/// address is the run's own). Two programs of one identity are made alike (`make_prog`).
pub(super) fn prog_id(hash: u64, kind: u8, user_sgprs: u16) -> u64 {
    let mut h = hash;
    for b in [kind, user_sgprs as u8, (user_sgprs >> 8) as u8, 0xA5] {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Programs made (`make_prog`): how many, the time decoding, analysing and the rest (ns), and the
/// bytes of their decoded instructions, of their code and of their plans (about).
pub(crate) static MAKE_STATS: [std::sync::atomic::AtomicU64; 7] = [const { std::sync::atomic::AtomicU64::new(0) }; 7];

/// `MAKE_STATS` for the log.
pub(crate) fn make_stats_line() -> String {
    let m = |i: usize| MAKE_STATS[i].load(std::sync::atomic::Ordering::Relaxed);
    let n = m(0).max(1) as f64;
    format!(
        "{} programs made ({} with chains to read-only buffers read on the GPU, `gpu_chains_for`): decoding {:.3} ms each, analysing {:.3} ms, the rest {:.3} ms; each {:.1} KiB of decoded instructions, {:.1} KiB of code, {:.1} KiB of plan (about)",
        m(0),
        GPU_CHAIN_PROGS.load(std::sync::atomic::Ordering::Relaxed),
        m(1) as f64 / n / 1e6,
        m(2) as f64 / n / 1e6,
        m(3) as f64 / n / 1e6,
        m(4) as f64 / n / 1024.0,
        m(5) as f64 / n / 1024.0,
        m(6) as f64 / n / 1024.0
    )
}

/// A plan's bytes, about: its vectors' and maps' entries.
fn plan_bytes(p: &rdna::analysis::Plan) -> u64 {
    use std::mem::size_of;
    let map = |n: usize, e: usize| (n * (e + 1)) as u64;
    (p.resources.capacity() * size_of::<rdna::analysis::Resource>()) as u64
        + map(p.inst_res.capacity(), size_of::<(u32, (usize, Option<usize>))>())
        + (p.loads.capacity() * size_of::<rdna::analysis::ScalarLoad>()) as u64
        + map(p.inst_load.capacity(), size_of::<(u32, usize)>())
        + map(p.table_loads.capacity(), size_of::<(u32, Vec<rdna::analysis::Prov>)>())
        + p.table_loads.values().map(|v| (v.capacity() * size_of::<rdna::analysis::Prov>()) as u64).sum::<u64>()
        + (p.blocks.capacity() + p.load_data.capacity() + 4 * p.chain_ids.capacity()) as u64
}

/// A program made from its code (`words`, the shader object's code as read): decoded, analysed,
/// its spec and layout; and the words its instructions cover. The walk's (`program`) and the
/// preparation's from the code kept on disk (`super::prep`).
/// The executable's own programs by the hash `make_prog` gives them, read once from its shaders
/// (`shaderlib::executable_bundle`, as the preparation reads them): the title copies their code
/// out of its image before using it, so an address does not tell them (the studio logo's program,
/// 2026-12-15). Empty when the executable cannot be read (a SELF container, as the preparation).
pub(super) fn exe_hashes() -> &'static std::collections::HashSet<u64> {
    static S: OnceLock<std::collections::HashSet<u64>> = OnceLock::new();
    S.get_or_init(|| {
        let mut set = std::collections::HashSet::new();
        let Some(dir) = super::CODE_DIR.get() else { return set };
        let path = crate::game::join(dir, "eboot.bin");
        let Ok(b) = crate::game::source().read(&path) else { return set };
        if !b.starts_with(b"\x7fELF") {
            return set;
        }
        let Ok(bundle) = ::native::shaderlib::executable_bundle(&path, &b) else { return set };
        for p in &bundle.programs {
            let Some(o) = ::native::shaderlib::Object::parse(&p.object) else { continue };
            let start = o.program_offset().unwrap_or(0) as usize / 4;
            let Some(words) = p.code.get(start..).filter(|w| !w.is_empty()) else { continue };
            let Ok(insts) = rdna::decode_program(words) else { continue };
            let end = insts.last().map(|l| (l.pc / 4 + l.len as u32) as usize).unwrap_or(0).min(words.len());
            set.insert(::native::shaderlib::hash_words(&words[..end]));
        }
        crate::info!("native shadow: the executable's own shaders: {} programs known", set.len());
        set
    })
}

fn voted_wave_candidate(spec: &rdna::translate::Spec, insts: &[rdna::Inst], lockstep_enabled: bool) -> bool {
    spec.stage == rdna::translate::Stage::Compute
        && spec.per_lane
        && spec.lane_votes
        && lockstep_enabled
        && !spec.lockstep_off
        && spec.code_base == 0
        && !insts.iter().any(|i| i.enc == rdna::Enc::Ds || i.base_name() == Some("s_barrier"))
        && !rdna::translate::divergent_lane_ops(insts).is_empty()
}

#[cfg(test)]
mod voted_wave_tests {
    use super::voted_wave_candidate;
    use rdna::translate::Stage;

    #[test]
    fn voted_wave_requires_divergent_lane_reads_without_workgroup_memory() {
        let mut spec = ::native::compile::native_spec_plain(Stage::Compute);
        spec.per_lane = true;
        spec.lane_votes = true;
        let divergent = [
            0x7c02_0280, // v_cmp_lt_f32 vcc, 0, v1
            0xbe8c_246a, // s_and_saveexec_b64 s[12:13], vcc
            0xbf88_0001, // s_cbranch_execz over the lane read
            0x7e10_0500, // v_readfirstlane_b32 s8, v0
        ];
        let end = 0xbf81_0000;
        let decode = |tail: &[u32]| {
            let words = [divergent.as_slice(), tail, &[end]].concat();
            rdna::decode_program(&words).unwrap()
        };
        let code = decode(&[]);
        assert!(voted_wave_candidate(&spec, &code, true));
        assert!(!voted_wave_candidate(&spec, &code, false));
        assert!(!voted_wave_candidate(&spec, &decode(&[0xbf8a_0000]), true)); // s_barrier
        assert!(!voted_wave_candidate(&spec, &decode(&[0xd8d8_0000, 0]), true)); // ds_read_b32
        let uniform = rdna::decode_program(&[divergent[3], end]).unwrap();
        assert!(!voted_wave_candidate(&spec, &uniform, true));
        spec.lockstep_off = true;
        assert!(!voted_wave_candidate(&spec, &code, true));
        spec.lockstep_off = false;
        spec.lane_votes = false;
        assert!(!voted_wave_candidate(&spec, &code, true));
    }
}

/// `exe`: the executable's own program (Some where the caller knows, the preparation by its
/// bundle; None: `exe_hashes`): its dynamic form types its sampled images by their views too
/// (`Spec::dyn_sampled`).
pub(super) fn make_prog(kind: u8, user_sgprs: u16, words: &[u32], exe: Option<bool>) -> Result<(Prog, usize), String> {
    use std::sync::atomic::Ordering::Relaxed;
    let t0 = Instant::now();
    let insts = rdna::decode_program(&words).map_err(|e| format!("decode: {}", e.0))?;
    let t1 = Instant::now();
    let end = insts.last().map(|l| (l.pc / 4 + l.len as u32) as usize).unwrap_or(0).min(words.len());
    let hash = ::native::shaderlib::hash_words(&words[..end]);
    let (stage, base) = match kind {
        0 => (rdna::translate::Stage::Compute, 0),
        1 => (rdna::translate::Stage::Fragment, 0),
        _ => (rdna::translate::Stage::Vertex, 8),
    };
    let plan = rdna::analysis::analyze(&insts, user_sgprs, base);
    let t2 = Instant::now();
    let mut spec = ::native::compile::native_spec_plain(stage);
    spec.user_sgprs = user_sgprs;
    spec.user_base = base;
    spec.dom_nest = dom_nest_for(kind, hash);
    spec.wave64 = !insts.iter().any(|i| i.name().is_some_and(|n| n.ends_with("_saveexec_b32") || n.ends_with("_wrexec_b32")));
    spec.resources = ::native::compile::resources_for(&insts, &plan);
    // (The texture-streaming statistics measured where the program samples,
    // `compile::lod_stats_on`.)
    spec.lod_stats = ::native::compile::lod_stats_on() && insts.iter().any(|i| i.name().is_some_and(|n| n.starts_with("image_sample")));
    if kind == 0 {
        // The per-program translation modes main's runtime gives compute programs
        // (subgroup waves, per-lane, no lockstep by its lists; per-subgroup appends for
        // the wave-aggregated appends the translator finds), by its own hash.
        let mh = crate::gpu::shaders::hash_words(&words);
        crate::gpu::shaders::note_program(&words, &insts, mh);
        crate::gpu::shaders::apply_modes(&mut spec, mh);
        // (Only where native's device takes them, `native::gpu::decl`: on a design they were
        // not seen right on, every compute program in the mode its code alone gives. Main's own
        // check never runs in alone mode, so its lists applied on every card until 2026-12-07.)
        if !::native::gpu::decl().checked && !portable_keep(mh) {
            spec.per_lane = false;
            spec.lane_votes = false;
            spec.lockstep_off = false;
            spec.sg_waves = false;
            spec.sg_appends = false;
        }
    }
    // (`DS_NATIVE_GPU_LOADS=1`: its data-only scalar loads read on the GPU from the mirror, where the
    // takes put the CPU's words and the GPU's own already are, instead of copied into each
    // command's record by the walk and read again by the executor, NATIVE-DESIGN.md 8.2.)
    if gpu_loads_on() {
        let m = plan.load_data.iter().take(64).enumerate().fold(0u64, |m, (i, &d)| if d { m | 1 << i } else { m });
        if m != 0 {
            spec.gpu_loads = m;
            spec.pt_linear = true;
        }
        // (`gpu_chains_for`: its read-only buffers behind pointer chains from its user words read on
        // the GPU too, their V#s and the chains' pointers loaded by the shader as it runs.)
        if gpu_chains_for(hash) {
            let (lm, rm) = gpu_chain_sets(&plan);
            if rm != 0 {
                spec.gpu_loads |= lm;
                spec.gpu_res |= rm;
                spec.pt_linear = true;
                GPU_CHAIN_PROGS.fetch_add(1, Relaxed);
            }
        }
    }
    let exe = exe.unwrap_or_else(|| exe_hashes().contains(&hash));
    spec.dyn_sampled = exe;
    let layout = rdna::translate::native::layout(&insts, &plan, &spec).map_err(|e| format!("layout: {e}"))?;
    let (mrt, writes) = (super::draws::mrt_mask(&insts), plan.resources.iter().any(|r| r.written));
    let id = prog_id(hash, kind, user_sgprs);
    let fmt_rt = spec.resources.iter().take(64).enumerate().fold(0u64, |m, (i, r)| if matches!(r, rdna::translate::ResSpec::Buffer { format, .. } if *format == rdna::translate::FORMAT_RT) { m | 1 << i } else { m });
    let dyn_images = rdna::translate::native::dynamic_images(&insts, &plan, &layout, exe);
    static LOCKSTEP: OnceLock<bool> = OnceLock::new();
    let lockstep_enabled = *LOCKSTEP.get_or_init(|| std::env::var("DS_LOCKSTEP").as_deref() != Ok("0"));
    let voted_wave_candidate = voted_wave_candidate(&spec, &insts, lockstep_enabled);
    for (i, v) in [1, (t1 - t0).as_nanos() as u64, (t2 - t1).as_nanos() as u64, t2.elapsed().as_nanos() as u64, (insts.capacity() * std::mem::size_of::<rdna::Inst>()) as u64, 4 * words.len() as u64, plan_bytes(&plan)].into_iter().enumerate() {
        MAKE_STATS[i].fetch_add(v, Relaxed);
    }
    let params = insts.iter().filter(|i| i.enc == rdna::Enc::Exp && (32..64).contains(&i.exp_target())).fold(0u32, |m, i| m | 1 << (i.exp_target() - 32));
    let cmp_images = cmp_images_of(&insts, &plan);
    Ok((Prog { hash, id, insts, plan, spec, voted_wave_candidate, layout, mrt, writes, fmt_rt, dyn_images, params, cmp_images }, end))
}

/// `DS_NATIVE_GPU_CHAINS=<hash>+<hash>` or `all` (core system 3's batches, NATIVE-DESIGN.md 10
/// step 3): those programs' read-only buffers whose V# lies behind a chain of pointers from their
/// user words read by the shader itself from the mirror as it runs (`Spec::gpu_res`, its range and
/// stride from the V#), the chain's loads too (`Spec::gpu_loads`): their records then hold no
/// words of those chains and no address of those buffers. The walk still resolves the chains to
/// take their pages.
fn gpu_chains_for(hash: u64) -> bool {
    static P: OnceLock<(bool, Vec<u64>)> = OnceLock::new();
    let (all, list) = P.get_or_init(|| {
        let v = std::env::var("DS_NATIVE_GPU_CHAINS").unwrap_or_default();
        (v.trim() == "all", v.split('+').filter_map(|h| u64::from_str_radix(h.trim(), 16).ok()).collect())
    });
    *all || list.contains(&hash)
}

/// Programs made with GPU-resolved chains (`gpu_chains_for`).
pub(super) static GPU_CHAIN_PROGS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `gpu_chains_for`'s loads and buffers: (loads, resources) as masks. A read-only buffer whose
/// four descriptor dwords lie together behind one pointer, each link of whose chain back to a
/// user pair is a pointer pair one load reads whole, and the loads that read them.
fn gpu_chain_sets(plan: &rdna::analysis::Plan) -> (u64, u64) {
    use rdna::analysis::{Prov, Ptr, ResKind};
    // (Every dword of [ptr + off, + 4n) read by a load of that pointer, below the masks' 64.)
    let cover = |p: &Ptr, off: u32, n: u32, m: &mut u64| -> bool {
        (0..n).all(|k| {
            let o = off + 4 * k;
            match plan.loads.iter().take(64).position(|l| l.ptr == *p && l.offset <= o && o < l.offset + 4 * l.dwords) {
                Some(i) => {
                    *m |= 1 << i;
                    true
                }
                None => false,
            }
        })
    };
    let (mut lm, mut rm) = (0u64, 0u64);
    for (r, res) in plan.resources.iter().enumerate().take(64) {
        if res.kind != ResKind::Buffer || res.written || res.dwords.len() != 4 {
            continue;
        }
        let Prov::Mem(p, o0) = &res.dwords[0] else { continue };
        if !res.dwords.iter().enumerate().all(|(k, d)| matches!(d, Prov::Mem(q, o) if q == p && *o == o0 + 4 * k as u32)) {
            continue;
        }
        let mut m = 0u64;
        if !cover(p, *o0, 4, &mut m) {
            continue;
        }
        let mut q = p;
        let ok = loop {
            match q {
                Ptr::User(_) => break true,
                Ptr::Mem(inner, off) => {
                    if !cover(&**inner, *off, 2, &mut m) {
                        break false;
                    }
                    q = &**inner;
                }
                Ptr::Pc(_) => break false,
            }
        };
        if ok {
            lm |= m;
            rm |= 1 << r;
        }
    }
    (lm, rm)
}

/// The program at `addr` for a stage read and made (`make_prog`), and the words its instructions
/// cover.
fn read_and_make(kind: u8, addr: u64, user_sgprs: u16) -> Result<(Prog, usize), String> {
    let size = crate::hle::libs::agc::shader_code_size(addr).ok_or("no shader object names this address")?;
    if !crate::gpu::cp::guest_readable(addr, size as u64) {
        return Err(format!("code of {size} bytes not readable"));
    }
    let words: Vec<u32> = unsafe { std::slice::from_raw_parts(addr as *const u32, size / 4) }.to_vec();
    let (p, end) = make_prog(kind, user_sgprs, &words, None)?;
    if p.spec.dyn_sampled {
        static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
            crate::info!("native shadow: program {:016x} (kind {kind}) is the executable's own (code at {addr:#x}): its dynamic form's images {:#x}", p.hash, p.dyn_images);
        }
    }
    let hash = p.hash;
    // (`DS_NATIVE_EXEC_TRACE=<hash>`: a traced program's code saved beside the run's log,
    // prog-<hash>.bin (the game's code: local-data only), and its plan's resources logged:
    // programs not in the game's shader library have no other record.)
    if super::images::traced(hash) {
        if let Some(dir) = crate::run_dir() {
            let _ = std::fs::write(dir.join(format!("prog-{hash:016x}.bin")), unsafe { std::slice::from_raw_parts(addr as *const u8, 4 * end) });
        }
        for (i, r) in p.plan.resources.iter().enumerate() {
            crate::info!("native exec: traced program {hash:016x} at {addr:#x} ({end} words, kind {kind}, {user_sgprs} user SGPRs): resource {i}: {:?}, written {}, read {}, formatted {}, atomic {}, table {:?}, extent {:?}, dwords {:?}", r.kind, r.written, r.read, r.formatted, r.atomic, r.table, r.extent, r.dwords);
        }
    }
    Ok((p, end))
}

/// Images left out by their programs' guards (`Writer::guard_images`), all records: the first
/// record of each program that left one out logged (the first 32 programs).
pub(super) static GUARDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn note_guarded(hash: u64, n: u32) {
    GUARDED.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
    static SAID: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() < 32 && !said.contains(&hash) {
        said.push(hash);
        crate::info!("native shadow: program {hash:016x}: {n} image(s) left out, the flag it reads them under off");
    }
}

/// A program kept for the run with its writer.
fn keep(p: Box<Prog>) -> (&'static Prog, &'static Writer<'static>) {
    let p: &'static Prog = Box::leak(p);
    let mut w = Writer::new(&p.plan, &p.spec, &p.layout);
    // (The images it reads only under a flag of its data, left out where the flag is off: the
    // programs with such guards logged, the first 64.)
    w.guard_images(&p.insts);
    if w.guards().iter().any(|g| !g.is_empty()) {
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 64 {
            let list: Vec<String> = w.guards().iter().enumerate().filter(|(_, g)| !g.is_empty()).map(|(r, g)| format!("resource {r} under {}", g.iter().map(|g| { let l = &p.plan.loads[g.load as usize]; format!("(word at +{:#x} & {:#x}) {} {:#x}", l.offset + 4 * g.dword, g.mask, if g.eq { "==" } else { "!=" }, g.value) }).collect::<Vec<_>>().join(" and "))).collect();
            crate::info!("native shadow: program {:016x}: images read only under a flag: {}", p.hash, list.join(", "));
        }
    }
    let w: &'static Writer<'static> = Box::leak(Box::new(w));
    (p, w)
}

/// Programs made ahead of the walk, when the title makes their shader objects
/// (`sceAgcCreateShader`, `created`), by (address, stage kind, user dwords), with the words their
/// instructions cover: the walk takes one at its first sight instead of making it there, where it
/// held the walk 1.08 s in the census's windows of a new player's walk (run -011538, the hitch
/// census's walk kind, NATIVE-DESIGN.md 9; 6 ms with them, run -012238). Kept without their
/// decoded instructions (35 KiB a program against 3.5 KiB of plan, the analysis 0.41 ms of a
/// program's 0.46, its decoding 0.035, run -013116): the walk decodes them again from the code at
/// its first sight, the code's hash checked (13 programs of 4,509 met had other code there by
/// then). The walk met 4,509 of the 20,511 the title made in its walk. In alone mode with the
/// walk on its own thread; `DS_NATIVE_DECODE_AHEAD=0` off.
static AHEAD: Mutex<Option<HashMap<(u64, u8, u16), (Box<Prog>, usize)>>> = Mutex::new(None);
/// The programs the walk has met (none is decoded ahead then).
static MET: Mutex<Option<std::collections::HashSet<(u64, u8, u16)>>> = Mutex::new(None);
static AHEAD_TX: OnceLock<Option<std::sync::mpsc::Sender<((u64, u8, u16), Instant)>>> = OnceLock::new();
/// Programs decoded ahead, those the walk took, those not decodable, those the walk took whose
/// code had changed since (decoded again), and the time decoding ahead (ns).
pub(crate) static AHEAD_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Compute programs whose objects the title made (decoded ahead, `created`) or that the walk met,
/// by identity (`prog_id`), each once, and those noted since the last `take_made_cs`: the
/// preparation in play starts the kept variants of a program the last run did not make once the
/// title makes it (`exec::Run::start_made`), and the pipelines' census tells the preparation's
/// pipelines built for programs the run never made (`made_cs`).
static MADE_CS: Mutex<Option<(std::collections::HashSet<u64>, Vec<u64>)>> = Mutex::new(None);
pub(crate) static MADE_CS_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The same for the draws' programs (vertex and pixel stages): a kept graphics variant starts
/// once the title has made both its stages' (`exec::Run::start_made`).
static MADE_GFX: Mutex<Option<(std::collections::HashSet<u64>, Vec<u64>)>> = Mutex::new(None);
pub(crate) static MADE_GFX_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn note_made_cs(id: u64) {
    let mut g = MADE_CS.lock();
    let (all, new) = g.get_or_insert_with(Default::default);
    if all.insert(id) && new.len() < 1 << 16 {
        new.push(id);
        MADE_CS_ANY.store(true, std::sync::atomic::Ordering::Release);
    }
}

fn note_made_gfx(id: u64) {
    let mut g = MADE_GFX.lock();
    let (all, new) = g.get_or_insert_with(Default::default);
    if all.insert(id) && new.len() < 1 << 16 {
        new.push(id);
        MADE_GFX_ANY.store(true, std::sync::atomic::Ordering::Release);
    }
}

/// A program the title made or the walk met noted by its kind (0 compute, the draws' stages else).
fn note_made(kind: u8, id: u64, activated: Instant) {
    super::prep::activate(id, activated);
    if kind == 0 {
        note_made_cs(id);
    } else {
        note_made_gfx(id);
    }
}

/// The draws' programs made since the last call (`MADE_GFX`).
pub(crate) fn take_made_gfx() -> Vec<u64> {
    MADE_GFX_ANY.store(false, std::sync::atomic::Ordering::Release);
    MADE_GFX.lock().as_mut().map(|(_, new)| std::mem::take(new)).unwrap_or_default()
}

/// Whether the title has made an object of the draws' program `id` (or the walk met it).
pub(crate) fn made_gfx(id: u64) -> bool {
    MADE_GFX.lock().as_ref().is_some_and(|(a, _)| a.contains(&id))
}

/// The draws' programs made so far (`MADE_GFX`).
pub(crate) fn made_gfx_ids() -> Vec<u64> {
    MADE_GFX.lock().as_ref().map(|(a, _)| a.iter().copied().collect()).unwrap_or_default()
}

/// The compute programs made since the last call (`MADE_CS`).
pub(crate) fn take_made_cs() -> Vec<u64> {
    MADE_CS_ANY.store(false, std::sync::atomic::Ordering::Release);
    MADE_CS.lock().as_mut().map(|(_, new)| std::mem::take(new)).unwrap_or_default()
}

/// Whether the title has made an object of the compute program `id` (or the walk met it).
pub(crate) fn made_cs(id: u64) -> bool {
    MADE_CS.lock().as_ref().is_some_and(|(a, _)| a.contains(&id))
}

/// The compute programs made so far (`MADE_CS`).
pub(crate) fn made_cs_ids() -> Vec<u64> {
    MADE_CS.lock().as_ref().map(|(a, _)| a.iter().copied().collect()).unwrap_or_default()
}

fn decode_ahead_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| walk_thread() && std::env::var("DS_NATIVE_DECODE_AHEAD").ok().as_deref() != Some("0"))
}

/// Code addresses the title made shader objects at since the walk last looked (`registered`).
static REREG: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static REREG_ANY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// Programs the walk made again at an address the title made a shader object at: [with the same
/// code, with other code].
pub(crate) static REMADE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Code addresses the walk made programs at (`program`): a shader object made at one of them
/// drops what the walk and the pre-walk decoded there (`registered`), one made elsewhere nothing.
static WALK_ADDRS: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);

/// The keys a program at `addr` can have in the walk's maps: every stage kind (0 compute, 1 pixel,
/// 2 the primitive shader) and user dword count.
fn keys_at(addr: u64) -> impl Iterator<Item = (u64, u8, u16)> {
    (0..=2u8).flat_map(move |k| (0..=32u16).map(move |u| (addr, k, u)))
}

/// The title made a shader object whose program is at `addr` (any stage, before `created`): the
/// pre-walk's programs at that address dropped now, the walk's before its next lookup
/// (`forget_registered`), so that both decode the code there again. Until 2026-12-11 the walk
/// kept a program by its address for the whole run: after a reload through the title a shader
/// the level put where another had been in the session before ran as that one (walls drawn
/// with a depth-only material, decals with others, run -185442's frame dumps).
pub(crate) fn registered(addr: u64) {
    if !WALK_ADDRS.lock().as_ref().is_some_and(|w| w.contains(&addr)) {
        return;
    }
    if let Some(m) = PRE_PROGS.write().as_mut() {
        for k in keys_at(addr) {
            m.remove(&k);
        }
    }
    if let Some(m) = MET.lock().as_mut() {
        for k in keys_at(addr) {
            m.remove(&k);
        }
    }
    REREG.lock().push(addr);
    REREG_ANY.store(true, std::sync::atomic::Ordering::Release);
}

/// The walk's programs at the addresses the title made shader objects at since its last look
/// dropped (`registered`), their hashes kept to tell at the remake whether the code changed.
fn forget_registered(st: &mut State) {
    REREG_ANY.store(false, std::sync::atomic::Ordering::Release);
    let addrs = std::mem::take(&mut *REREG.lock());
    for a in addrs {
        for k in keys_at(a) {
            if let Some(Some((p, _))) = st.progs.remove(&k) {
                st.forgotten.insert(k, p.hash);
            }
        }
    }
}

/// The title made a shader object for the program at `addr` (`kind` 0 compute, 1 pixel, 2 the
/// primitive shader; `rsrc2` the PGM_RSRC2 the object sets): decoded ahead on a thread of its own
/// (below normal priority) unless the walk has met it.
pub(crate) fn created(addr: u64, kind: u8, rsrc2: u32) {
    if kind > 2 || !decode_ahead_on() {
        return;
    }
    let activated = Instant::now();
    let key = (addr, kind, user_count(kind, rsrc2));
    let tx = AHEAD_TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<((u64, u8, u16), Instant)>();
        std::thread::Builder::new()
            .name("native-decode-ahead".into())
            .spawn(move || {
                unsafe { windows_sys::Win32::System::Threading::SetThreadPriority(windows_sys::Win32::System::Threading::GetCurrentThread(), windows_sys::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL) };
                use std::sync::atomic::Ordering::Relaxed;
                for (key, activated) in rx {
                    if MET.lock().as_ref().is_some_and(|m| m.contains(&key)) || AHEAD.lock().as_ref().is_some_and(|m| m.contains_key(&key)) {
                        continue;
                    }
                    let t = Instant::now();
                    match read_and_make(key.1, key.0, key.2) {
                        Ok((mut p, end)) => {
                            note_made(key.1, p.id, activated);
                            p.insts = Vec::new();
                            AHEAD.lock().get_or_insert_with(HashMap::new).insert(key, (Box::new(p), end));
                            AHEAD_STATS[0].fetch_add(1, Relaxed);
                        }
                        Err(_) => {
                            AHEAD_STATS[2].fetch_add(1, Relaxed);
                        }
                    }
                    AHEAD_STATS[4].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
                }
            })
            .ok()
            .map(|_| tx)
    });
    if let Some(tx) = tx {
        let _ = tx.send((key, activated));
    }
}

/// The program made ahead for `key`, if its code is still the code it was made from: its
/// instructions decoded again from that code.
fn take_ahead(key: (u64, u8, u16)) -> Option<(&'static Prog, &'static Writer<'static>)> {
    if !decode_ahead_on() {
        return None;
    }
    MET.lock().get_or_insert_with(Default::default).insert(key);
    let (mut p, end) = AHEAD.lock().as_mut()?.remove(&key)?;
    let words = crate::gpu::cp::guest_readable(key.0, 4 * end as u64).then(|| unsafe { std::slice::from_raw_parts(key.0 as *const u32, end) });
    let insts = words.filter(|w| ::native::shaderlib::hash_words(w) == p.hash).and_then(|w| rdna::decode_program(w).ok());
    AHEAD_STATS[if insts.is_some() { 1 } else { 3 }].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    p.insts = insts?;
    Some(keep(p))
}

/// The post chain's programs by their code's addresses in 01.007.000 (main's pass map, FINDINGS.md
/// 2026-11-26), each with its place in the chain (`upscale::POST_NAMES`): the TAA, the scene's
/// composite and the output pass. With HDR10 output the title draws the composite with the same
/// program from another address and the output pass with a program of its own (the same
/// resources and constants, one more constant for its encoding: NATIVE-FINDINGS.md 2026-12-11
/// ~17:30); without them the upscalers' stage B, the HUD-less picture and Menu & HUD Size found
/// no pass under HDR10.
const POST_PROGS: [(u64, &str, usize); super::upscale::POST_SLOTS] = [
    (0x10_0893_aa00, "TAA", 0),
    (0x10_0889_0d00, "scene's composite", 1),
    (0x10_0889_5d00, "scene's composite (HDR10)", 1),
    (0x10_0888_d100, "output pass", 2),
    (0x10_0888_d900, "output pass (HDR10)", 2),
];

/// `DS_NATIVE_PROG_ADDRS=1` (diagnosis): pixel programs' addresses logged as they are made.
fn prog_addrs() -> bool {
    static F: OnceLock<bool> = OnceLock::new();
    *F.get_or_init(|| std::env::var("DS_NATIVE_PROG_ADDRS").ok().as_deref() == Some("1"))
}

/// The program at `addr` for this stage, decoded and laid out once.
fn program(st: &mut State, kind: u8, addr: u64, user_sgprs: u16) -> Option<(&'static Prog, &'static Writer<'static>)> {
    if REREG_ANY.load(std::sync::atomic::Ordering::Acquire) {
        forget_registered(st);
    }
    if let Some(p) = st.progs.get(&(addr, kind, user_sgprs)) {
        return *p;
    }
    // (Noted before its code is read: a shader object the title makes there from now on drops
    // what is made here, `registered`.)
    WALK_ADDRS.lock().get_or_insert_with(Default::default).insert(addr);
    let t = Instant::now();
    let ahead = take_ahead((addr, kind, user_sgprs));
    let made = match ahead {
        Some(x) => Ok(x),
        None => read_and_make(kind, addr, user_sgprs).map(|(p, _)| keep(Box::new(p))),
    };
    // (Kept for the preparation's check in later runs, `super::prep`: the programs the walk met,
    // not those decoded ahead.)
    if let (Ok((p, _)), Some(size)) = (&made, crate::hle::libs::agc::shader_code_size(addr)) {
        if super::prep::on() && crate::gpu::cp::guest_readable(addr, size as u64) {
            super::prep::note_program(p.id, kind, p.spec.dyn_sampled, user_sgprs, unsafe { std::slice::from_raw_parts(addr as *const u32, size / 4) });
        }
    }
    if let Ok((p, _)) = &made {
        note_made(kind, p.id, Instant::now());
        // (`DS_NATIVE_PROG_ADDRS=1` (diagnosis): each pixel program's code address as it is made,
        // to name a pass found by its draws' hashes by its address, as `POST_PROGS` does.)
        if kind == 1 && prog_addrs() {
            crate::info!("native shadow: pixel program {:016x} at {addr:#x} ({} instructions, {user_sgprs} user dwords)", p.hash, p.insts.len());
        }
        // (The post chain's programs the upscalers take the place of or draw again, named by their
        // code's addresses in 01.007.000 (main's pass map): their hashes, NATIVE-UPSCALERS.md.)
        if let Some(i) = POST_PROGS.iter().position(|x| x.0 == addr) {
            crate::info!("native shadow: the {} is stage {kind}'s program at {addr:#x}: {:016x} ({} instructions, {} user dwords)", POST_PROGS[i].1, p.hash, p.insts.len(), user_sgprs);
            super::upscale::note_post(i, POST_PROGS[i].2, p.hash);
        }
    }
    let made = match made {
        Ok(x) => Some(x),
        Err(why) => {
            st.failures += 1;
            if st.failures <= 8 {
                crate::info!("native shadow: no program for stage {kind} at {addr:#x} ({user_sgprs} user dwords): {why}");
            }
            None
        }
    };
    // (A program made again where the title made a shader object: whether the code there
    // changed, counted, and the first changes logged.)
    if let Some(old) = st.forgotten.remove(&(addr, kind, user_sgprs)) {
        let new = made.map(|(p, _)| p.hash);
        let changed = new != Some(old);
        let n = REMADE[changed as usize].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if changed && (n < 64 || n.is_power_of_two()) {
            crate::info!("native shadow: the title made a shader object at {addr:#x} (stage {kind}, {user_sgprs} user dwords) where the walk had program {old:016x}: the code there is now {} ({} such so far, {} with the same code)", new.map_or("not decodable".to_string(), |h| format!("{h:016x}")), n + 1, REMADE[0].load(std::sync::atomic::Ordering::Relaxed));
        }
    }
    st.frame.prep_ns += t.elapsed().as_nanos() as u64;
    st.frame.new_progs += 1;
    // (The hitch census, NATIVE-DESIGN.md 9 step 1: a program's first decoding in the front.)
    crate::gpu::hitch::note_since(crate::gpu::hitch::Kind::Walk, t, || format!("stage {kind} program at {addr:#x} {} at its first sight ({})", if ahead.is_some() { "taken decoded ahead" } else { "decoded" }, made.map_or("failed".to_string(), |(p, _)| format!("{:016x}", p.hash))));
    st.progs.insert((addr, kind, user_sgprs), made);
    if prewalk_mode() != 0 {
        PRE_PROGS.write().get_or_insert_with(Default::default).insert((addr, kind, user_sgprs), made);
    }
    made
}

/// Writes the records of a command's stages; their CPU time. `cmd`: the
/// dispatch (for the verify executor).
fn record(st: &mut State, regs: &Regs, kinds: &[u8], cmd: Option<&Command>) -> u64 {
    let mut ns = 0u64;
    let idx = st.cmd_idx;
    st.cmd_idx += 1;
    for &kind in kinds {
        let (pgm, rsrc2_reg, user_reg, user_max) = stage_regs(kind);
        let lo = regs.get(Space::Sh, pgm) as u64;
        let hi = regs.get(Space::Sh, pgm + 1) as u64;
        let addr = (lo | ((hi & 0xFF) << 32)) << 8;
        let rsrc2 = regs.get(Space::Sh, rsrc2_reg);
        let nuser = user_count(kind, rsrc2) as usize;
        let Some((prog, w)) = program(st, kind, addr, nuser as u16) else {
            st.frame.failed_stages += 1;
            if kind == 0 {
                if let Some(f) = st.exec.as_mut() {
                    f.no_program(addr, || "no program at its address".to_string());
                }
            }
            continue;
        };
        let mut ubuf = [0u32; 32];
        let nu = nuser.min(user_max).min(32);
        for (k, u) in ubuf[..nu].iter_mut().enumerate() {
            *u = regs.get(Space::Sh, user_reg + k as u32);
        }
        let user: &[u32] = &ubuf[..nu];
        let n = w.dwords();
        if st.buf.len() < n {
            st.buf.resize(n, 0);
        }
        let mut buf = std::mem::take(&mut st.buf);
        let t = super::exec::Tick::now();
        let mut owners: Vec<u8> = Vec::new();
        // (The command's sources from the record's own pass, `Writer::write_ex`; or the last
        // record of this stage kind, the same program and user data, `LastRec`: the shadow draws'
        // pixel stage, ~6,000 a heavy flip, is the same each time; or the pre-walk's record of
        // this command, `pre_records`.)
        let mut srcs = ::native::record::Sources::default();
        let k = (kind as usize).min(3);
        let pre = if pre_records() != 0 { take_pre(idx, kind, addr, user, n) } else { None };
        let reuse = reuse_on() && st.last_rec[k].as_ref().is_some_and(|l| l.valid && l.addr == addr && l.user == user && l.rec.len() == n);
        let r = if let Some(p) = pre.as_ref().filter(|_| pre_records() == 1) {
            buf[..n].copy_from_slice(&p.rec);
            srcs = p.srcs.clone();
            owners.extend_from_slice(&p.owners);
            PRE_REC_STATS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(p.outcome)
        } else if reuse && reuse_mode() == 1 {
            let l = st.last_rec[k].as_ref().unwrap();
            buf[..n].copy_from_slice(&l.rec);
            srcs = l.srcs.clone();
            owners.extend_from_slice(&l.owners);
            REUSED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(l.outcome)
        } else {
            let r = {
                let mut g = reg();
                g.cmd_owners.clear();
                g.cur_code = addr;
                g.cur_prog = prog.hash;
                let r = w.write_ex(user, addr, &mut Guest, &mut *g, &mut buf[..n], Some(&mut srcs));
                owners.extend_from_slice(&g.cmd_owners);
                r
            };
            REUSED[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if pre_records() != 0 {
                PRE_REC_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            if let Some(p) = pre.as_ref() {
                pre_check(p, &buf[..n], &srcs, &r, &owners, kind, addr);
            }
            if reuse {
                // (`DS_NATIVE_WALK_REUSE=check`: what reuse would have given, against the record
                // just written.)
                let l = st.last_rec[k].as_ref().unwrap();
                let mut what: Vec<String> = Vec::new();
                REUSED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let in_loads = |i: usize| l.srcs.loads.iter().any(|&(at, _, c)| (at as usize) <= i && i < at as usize + c as usize);
                let diff: Vec<usize> = (0..n).filter(|&i| l.rec[i] != buf[i]).collect();
                let outside: Vec<usize> = diff.iter().copied().filter(|&i| !in_loads(i)).collect();
                if let Some(&i) = outside.first() {
                    what.push(format!("record word {i} (not a load word; {} such): {:#x}, written {:#x}", outside.len(), l.rec[i], buf[i]));
                }
                if l.srcs.ranges != srcs.ranges {
                    what.push(format!("buffer ranges {:x?}, written {:x?}", l.srcs.ranges, srcs.ranges));
                }
                if l.srcs.loads != srcs.loads {
                    what.push(format!("load sources {:x?}, written {:x?}", l.srcs.loads, srcs.loads));
                }
                if l.srcs.images != srcs.images {
                    what.push(format!("image sources {:x?}, written {:x?}", l.srcs.images, srcs.images));
                }
                if r.as_ref().ok() != Some(&l.outcome) {
                    what.push(format!("outcome {:?}, written {:?}", l.outcome, r));
                }
                if l.owners != owners {
                    what.push(format!("image owners {:?}, written {:?}", l.owners, owners));
                }
                if !what.is_empty() {
                    let d = REUSED[4].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if d < 12 {
                        crate::warn!("native shadow: a reused record would have differed: kind {kind}, program {addr:#x}, {} user words: {}", user.len(), what.join("; "));
                    }
                } else if !diff.is_empty() {
                    REUSED[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            match (&r, st.last_rec[k].as_mut()) {
                (Ok(o), Some(l)) if reuse_on() => {
                    l.valid = true;
                    l.addr = addr;
                    l.user.clear();
                    l.user.extend_from_slice(user);
                    l.rec.clear();
                    l.rec.extend_from_slice(&buf[..n]);
                    l.srcs.ranges.clear();
                    l.srcs.ranges.extend_from_slice(&srcs.ranges);
                    l.srcs.loads.clear();
                    l.srcs.loads.extend_from_slice(&srcs.loads);
                    l.srcs.images.clear();
                    l.srcs.images.extend_from_slice(&srcs.images);
                    l.outcome = *o;
                    l.owners.clear();
                    l.owners.extend_from_slice(&owners);
                }
                (Ok(o), None) if reuse_on() => {
                    st.last_rec[k] = Some(LastRec { valid: true, addr, user: user.to_vec(), rec: buf[..n].to_vec(), srcs: srcs.clone(), outcome: *o, owners: owners.clone() });
                }
                (_, Some(l)) => l.valid = false,
                _ => {}
            }
            r
        };
        ns += t.elapsed().as_nanos() as u64;
        if kind == 0 && r.is_ok() && super::livecheck::on() {
            live_capture(st, regs, prog, w, addr, &user, &buf[..n]);
        }
        if let Some(f) = st.exec.as_mut() {
            f.image_owners(&owners);
            if VIEWS_NEW.swap(false, std::sync::atomic::Ordering::AcqRel) {
                let (nv, nsm, used) = {
                    let mut g = reg();
                    (std::mem::take(&mut g.new_views), std::mem::take(&mut g.new_samplers), std::mem::take(&mut g.used_views))
                };
                if !nv.is_empty() || !nsm.is_empty() {
                    f.views(nv, nsm);
                }
                super::images::views_used(used);
            }
            let pre = |outcome: Outcome| std::sync::Arc::new(PreRec { addr, user: user.to_vec(), rec: buf[..n].to_vec(), srcs, outcome, owners: owners.clone(), run: 0, member: None, walk_taken: Default::default(), runs: Default::default() });
            if kind == 0 && matches!(cmd, Some(Command::Dispatch { .. } | Command::DispatchIndirect { .. })) {
                let l = dispatch_local(regs);
                if !super::exec::group_ok(l) {
                    group_note(regs, Some(prog.hash), l, "walk");
                }
            }
            match (kind, &r, cmd) {
                (0, Ok(o), Some(Command::Dispatch { groups, initiator })) => f.dispatch(dispatch_local(regs), (regs.get(Space::Sh, 0x212), regs.get(Space::Sh, 0x213)), prog, w, pre(*o), ::native::exec::Groups::Direct(*groups), *initiator),
                (0, Ok(o), Some(Command::DispatchIndirect { addr: a, initiator })) => f.dispatch(dispatch_local(regs), (regs.get(Space::Sh, 0x212), regs.get(Space::Sh, 0x213)), prog, w, pre(*o), ::native::exec::Groups::Indirect(*a), *initiator),
                (0, _, _) => f.no_program(addr, || match &r { Err(e) => format!("its record not written: {e:?}"), Ok(_) => "not a dispatch command".to_string() }),
                (_, Ok(o), _) => f.stage(kind, prog, w, pre(*o), None),
                (_, Err(e), _) => f.stage(kind, prog, w, pre(Outcome::default()), Some(e.as_str())),
            }
        }
        st.buf = buf;
        if let Ok(o) = r {
            let f = &mut st.frame.out;
            f.read += o.read;
            f.unread += o.unread;
            f.unresolved += o.unresolved;
            f.unplaced += o.unplaced;
            f.not_images += o.not_images;
            if o.guarded > 0 {
                note_guarded(prog.hash, o.guarded);
            }
            // (A table longer than its module indexes, said once per program: past entry
            // `TABLE_LEN - 1` every index reads that one.)
            if o.table_long > 0 {
                static SAID: std::sync::Mutex<Vec<u64>> = std::sync::Mutex::new(Vec::new());
                let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
                if !said.contains(&prog.hash) && said.len() < 64 {
                    said.push(prog.hash);
                    crate::warn!("native exec: program {:016x}: an image table of {} T#s where its module indexes {} (later entries read entry {})", prog.hash, o.table_long, ::native::record::TABLE_LEN, ::native::record::TABLE_LEN - 1);
                }
                drop(said);
                // (What the entries past the module's hold, every 30 s a program: set ones, the
                // images they name, and those equal to the last entry it reads.)
                static SEEN: std::sync::Mutex<Vec<(u64, std::time::Instant)>> = std::sync::Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                let due = match seen.iter().position(|(h, _)| *h == prog.hash) {
                    Some(k) if seen[k].1.elapsed().as_secs() < 30 => false,
                    Some(k) => {
                        seen[k].1 = std::time::Instant::now();
                        true
                    }
                    None if seen.len() < 64 => {
                        seen.push((prog.hash, std::time::Instant::now()));
                        true
                    }
                    None => false,
                };
                drop(seen);
                let n = o.table_long.min(1024) as u64;
                let len = ::native::record::TABLE_LEN as u64;
                if due && crate::mem::readable(o.table_long_base, 32 * n) {
                    let t = unsafe { std::slice::from_raw_parts(o.table_long_base as *const [u32; 8], n as usize) };
                    let base_of = |e: &[u32; 8]| ((e[0] as u64) | (((e[1] & 0xFF) as u64) << 32)) << 8;
                    let last = t[len as usize - 1];
                    let set: Vec<&[u32; 8]> = t[len as usize..].iter().filter(|e| e.iter().any(|&w| w != 0)).collect();
                    let mut bases: Vec<u64> = set.iter().map(|e| base_of(e)).collect();
                    bases.sort_unstable();
                    bases.dedup();
                    let as_last = set.iter().filter(|e| ***e == last).count();
                    let mut within: Vec<u64> = t[..len as usize].iter().filter(|e| e.iter().any(|&w| w != 0)).map(base_of).collect();
                    within.sort_unstable();
                    within.dedup();
                    crate::info!("native exec: program {:016x}'s image table at {:#x}: entries 0-{} name {} images; of the {} past them {} are set, naming {} images ({} of them not among the first {}'s), {} equal to entry {}", prog.hash, o.table_long_base, len - 1, within.len(), n - len, set.len(), bases.len(), bases.iter().filter(|b| !within.contains(b)).count(), len, as_last, len - 1);
                }
            }
        }
    }
    ns
}

/// `DS_NATIVE_ITEM_CENSUS=<hash>+<hash>` (diagnosis): those programs' records, each guest read by
/// its place in the writer's order (a plan's chains are read the same way every time): its size,
/// whether its address is the record before's at that place (a run's shared blocks), its first
/// page's owner, armed or not, and whether its words changed since that address was last read;
/// the programs' runs (consecutive records of one program among a stage kind's) and their user
/// pointers' strides. What
/// a run's per-item chains reach and how often it changes, for core system 3's GPU-resolved item
/// batches (NATIVE-DESIGN.md 8 (3)).
fn item_census_progs() -> &'static [u64] {
    static P: OnceLock<Vec<u64>> = OnceLock::new();
    P.get_or_init(|| std::env::var("DS_NATIVE_ITEM_CENSUS").ok().map(|v| v.split('+').filter_map(|h| u64::from_str_radix(h.trim(), 16).ok()).collect()).unwrap_or_default())
}

/// A read's place in an item census (`ItemProg::pos`).
#[derive(Default)]
struct ItemPos {
    n: u64,
    bytes: u64,
    same: u64,
    armed: u64,
    seen: u64,
    changed: u64,
    owners: HashMap<u8, u64>,
}

/// An item census's program (`item_census_progs`).
#[derive(Default)]
struct ItemProg {
    recs: u64,
    run: u64,
    runs: u64,
    run_recs: u64,
    hist: [u64; 8],
    strides: HashMap<i64, u64>,
    prev_ptr: Option<u64>,
    prev_log: Vec<(u64, u64)>,
    pos: Vec<ItemPos>,
}

#[derive(Default)]
struct ItemCensus {
    progs: HashMap<u64, ItemProg>,
    /// The program of the last record written of each stage kind (any program), the words last
    /// read at each address (a hash), the flip the counts started at.
    last: [u64; 4],
    words: HashMap<u64, u64>,
    from: u64,
}

static ITEM_CENSUS: Mutex<Option<ItemCensus>> = Mutex::new(None);

fn item_run_end(p: &mut ItemProg) {
    if p.run > 0 {
        p.runs += 1;
        p.run_recs += p.run;
        p.hist[(63 - p.run.leading_zeros() as usize).min(7)] += 1;
        p.run = 0;
    }
}

/// A record written (`pre_record_rec`): `log` its guest reads when its program is in the census.
fn item_census_note(hash: u64, kind: u8, flips: u64, user: &[u32], log: &[(u64, u64)]) {
    let mut g = ITEM_CENSUS.lock();
    let c = g.get_or_insert_with(Default::default);
    let k = (kind as usize).min(3);
    let consecutive = c.last[k] == hash;
    if !consecutive {
        if let Some(p) = c.progs.get_mut(&c.last[k]) {
            item_run_end(p);
        }
    }
    c.last[k] = hash;
    if !item_census_progs().contains(&hash) {
        return;
    }
    let ItemCensus { progs, words, .. } = c;
    let p = progs.entry(hash).or_default();
    p.recs += 1;
    p.run += 1;
    let ptr = (user.len() >= 2).then(|| user[0] as u64 | (user[1] as u64) << 32);
    if consecutive {
        if let (Some(a), Some(b)) = (ptr, p.prev_ptr) {
            *p.strides.entry(a.wrapping_sub(b) as i64).or_default() += 1;
        }
    }
    for (k, &(a, n)) in log.iter().enumerate().take(48) {
        if p.pos.len() <= k {
            p.pos.push(ItemPos::default());
        }
        let e = &mut p.pos[k];
        e.n += 1;
        e.bytes += n;
        if consecutive && p.prev_log.get(k).is_some_and(|&(b, _)| b == a) {
            e.same += 1;
        }
        if crate::hosted::armed(a) {
            e.armed += 1;
        }
        *e.owners.entry(crate::engine::owner(a)).or_default() += 1;
        if n <= 256 {
            let mut buf = [0u32; 64];
            let w = &mut buf[..(n / 4) as usize];
            if Guest.read(a, w) {
                let h = w.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01b3));
                if let Some(old) = words.insert(a ^ n << 56, h) {
                    e.seen += 1;
                    if old != h {
                        e.changed += 1;
                    }
                }
            }
        }
    }
    if words.len() > 1 << 21 {
        words.clear();
    }
    p.prev_ptr = ptr;
    p.prev_log.clear();
    p.prev_log.extend_from_slice(log);
    if flips < c.from + 300 {
        return;
    }
    let fl = (flips - c.from).max(1) as f64;
    c.from = flips;
    let names = crate::engine::names();
    let name = |o: u8| names.get(&o).cloned().unwrap_or_else(|| if o == 0 { "none".to_string() } else { format!("owner {o}") });
    let pct = |a: u64, b: u64| if b == 0 { 0.0 } else { 100.0 * a as f64 / b as f64 };
    for (h, p) in c.progs.iter_mut() {
        item_run_end(p);
        let mut st: Vec<(i64, u64)> = p.strides.iter().map(|(&k, &v)| (k, v)).collect();
        st.sort_by_key(|x| std::cmp::Reverse(x.1));
        let strides = st.iter().take(5).map(|&(k, v)| format!("{k:+#x} {:.0}%", pct(v, p.recs))).collect::<Vec<_>>().join(", ");
        let places = p.pos.iter().enumerate().map(|(k, e)| {
            let mut o: Vec<(u8, u64)> = e.owners.iter().map(|(&k, &v)| (k, v)).collect();
            o.sort_by_key(|x| std::cmp::Reverse(x.1));
            let os = o.iter().take(3).map(|&(k, v)| format!("{} {:.0}%", name(k), pct(v, e.n))).collect::<Vec<_>>().join(", ");
            format!("#{k} {}B (in {:.0}% of the records) the record before's {:.0}%, armed {:.0}%, changed {:.0}% of {} seen before, owners {os}", e.bytes / e.n.max(1), pct(e.n, p.recs), pct(e.same, e.n), pct(e.armed, e.n), pct(e.changed, e.seen), e.seen)
        }).collect::<Vec<_>>().join("; ");
        crate::info!("native shadow: the item census {h:016x} over {fl:.0} flips: {:.0} records a flip; runs {:.1} a flip, {:.1} records each (lengths 1 {}, 2-3 {}, 4-7 {}, 8-15 {}, 16-31 {}, 32-63 {}, 64-127 {}, 128+ {}); the user pointer's strides within runs {strides}; reads by place: {places}", p.recs as f64 / fl, p.runs as f64 / fl, p.run_recs as f64 / p.runs.max(1) as f64, p.hist[0], p.hist[1], p.hist[2], p.hist[3], p.hist[4], p.hist[5], p.hist[6], p.hist[7]);
        *p = ItemProg { prev_ptr: p.prev_ptr, prev_log: std::mem::take(&mut p.prev_log), ..Default::default() };
    }
}

/// A logging view of guest memory: the ranges read.
struct Logged<'a>(&'a mut Vec<(u64, u64)>);
impl Memory for Logged<'_> {
    fn read_site(&mut self, addr: u64, out: &mut [u32], site: u8) -> bool {
        let ok = Guest.read_site(addr, out, site);
        if ok {
            self.0.push((addr, 4 * out.len() as u64));
        }
        ok
    }

    fn read(&mut self, addr: u64, out: &mut [u32]) -> bool {
        let ok = Guest.read(addr, out);
        if ok {
            self.0.push((addr, 4 * out.len() as u64));
        }
        ok
    }
}

/// `DS_NATIVE_LIVECHECK_PROGS=<hash>,<hash>,...` (diagnosis): the live check takes only these
/// programs, a dispatch of each at most every `DS_NATIVE_LIVECHECK_EVERY` flips (default 1) up
/// to `DS_NATIVE_LIVECHECK_MAX` checks each (default 40), through play instead of at its first
/// dispatches (the passes that run only when the view moves checked when they run).
fn live_progs() -> &'static Option<(Vec<u64>, u32, u32)> {
    static P: OnceLock<Option<(Vec<u64>, u32, u32)>> = OnceLock::new();
    P.get_or_init(|| {
        let v = std::env::var("DS_NATIVE_LIVECHECK_PROGS").ok()?;
        let hashes: Vec<u64> = v.split(',').filter_map(|h| u64::from_str_radix(h.trim().trim_start_matches("0x"), 16).ok()).collect();
        let num = |k: &str, d: u32| std::env::var(k).ok().and_then(|x| x.parse::<u32>().ok()).unwrap_or(d).max(1);
        (!hashes.is_empty()).then(|| (hashes, num("DS_NATIVE_LIVECHECK_EVERY", 1), num("DS_NATIVE_LIVECHECK_MAX", 40)))
    })
}

/// The live check's copy of a dispatch's inputs (its program's first
/// `livecheck::PER_PROGRAM` dispatches that bind buffers only, or the chosen
/// programs' through play, `live_progs`).
/// The guest pages a record's writing reads (its tables and the words its scalar loads read), as
/// guest memory holds them now, for the interpreter (`exec`'s replay, `native replay`): a record
/// written again through a logging view into a throwaway registry (programs without images).
pub(super) fn record_pages(w: &Writer<'static>, user: &[u32], addr: u64) -> HashMap<u64, Vec<u8>> {
    let mut reads = Vec::new();
    let mut scratch = vec![0u32; w.dwords()];
    let mut ids = IdRegistry::default();
    let _ = w.write(user, addr, &mut Logged(&mut reads), &mut ids, &mut scratch);
    let mut pages = HashMap::new();
    for &(a, n) in reads.iter() {
        super::livecheck::copy_pages(&mut pages, a, n);
    }
    pages
}

fn live_capture(st: &mut State, regs: &Regs, prog: &'static Prog, w: &'static Writer<'static>, addr: u64, user: &[u32], record: &[u32]) {
    let key = (addr, user.len() as u16);
    let taken = st.live.get(&key).copied().unwrap_or(0);
    if let Some((hashes, every, max)) = live_progs() {
        if !hashes.contains(&prog.hash) {
            return;
        }
        let flips = st.flips;
        let e = st.live_seen.entry(prog.hash).or_insert((0, 0, 0));
        e.0 += 1;
        if (e.2 > 0 && flips < e.1 + *every as u64) || e.2 >= *max {
            return;
        }
    } else if taken >= super::livecheck::PER_PROGRAM {
        return;
    }
    let chosen = live_progs().is_some();
    if !prog.layout.handles.is_empty() || !prog.plan.errors.is_empty() {
        if chosen && st.live.get(&key) != Some(&u32::MAX) {
            crate::info!("native livecheck: program {:016x} left out: {} handles, {} plan errors", prog.hash, prog.layout.handles.len(), prog.plan.errors.len());
        }
        st.live.insert(key, u32::MAX);
        st.live_skipped += 1;
        return;
    }
    let rsrc2 = regs.get(Space::Sh, 0x213);
    let local = [0x207, 0x208, 0x209].map(|r| (regs.get(Space::Sh, r) & 0xFFFF).max(1));
    // (The spec the executor makes for the dispatch's general form, `exec::cs_spec`: the lean
    // loads, the scalar loads in groups and the wave as one subgroup as it runs them; without the
    // store marks and counts, which bind what the checker's harness has not. Without the loads
    // and buffers the runtime resolves on the GPU too: those read guest memory through the
    // executor's page table and mirror, which the checker has not (lc2, 2026-12-08: the typed
    // stores' formats read as zeros, the stores dropped). The check's record, ranges and pages
    // come from its own layout.)
    let mut spec = super::exec::cs_spec(prog, prog.spec.wave64, local, rsrc2, &[], false, false);
    spec.write_marks = false;
    spec.marks_held = false;
    spec.touch_test = false;
    spec.marks_part = false;
    spec.mark_twice = false;
    spec.marks_call = false;
    spec.exec_counts = false;
    spec.gpu_loads = 0;
    spec.gpu_res = 0;
    spec.pt_linear = false;
    let _ = (w, record);
    let Ok(layout) = rdna::translate::native::layout(&prog.insts, &prog.plan, &spec) else {
        st.live_skipped += 1;
        return;
    };
    let cw = Writer::new(&prog.plan, &spec, &layout);
    let ranges = cw.buffer_ranges(user, addr, &mut Guest);
    // (The chosen programs' ranges up to `RANGE_MAX_CHOSEN`.)
    let max = if chosen { super::livecheck::RANGE_MAX_CHOSEN } else { super::livecheck::RANGE_MAX };
    if ranges.iter().any(|r| r.2 > max) {
        if chosen && st.live_seen.get(&prog.hash).is_some_and(|e| e.0 == 1) {
            crate::info!("native livecheck: program {:016x} left out at its first dispatch: ranges past {} MiB: {:x?}", prog.hash, max >> 20, ranges);
        }
        st.live_skipped += 1;
        return;
    }
    // (Every buffer the program addresses bound to a copy, or no check: an address left in the
    // record would be a guest address on the checker's device.)
    {
        use rdna::analysis::ResKind;
        if prog.plan.resources.iter().enumerate().any(|(i, r)| matches!(r.kind, ResKind::Buffer | ResKind::Global) && !ranges.iter().any(|&(x, _, _)| x == i)) {
            if chosen {
                crate::info!("native livecheck: program {:016x} left out: a buffer without a range", prog.hash);
            }
            st.live_skipped += 1;
            return;
        }
    }
    // The check's record, and what it read, through a logging view into a throwaway registry.
    let mut reads = Vec::new();
    let mut rec = vec![0u32; cw.dwords()];
    let mut ids = IdRegistry::default();
    match cw.write(user, addr, &mut Logged(&mut reads), &mut ids, &mut rec) {
        Ok(o) if o.unresolved == 0 => {}
        _ => {
            st.live_skipped += 1;
            return;
        }
    }
    let mut pages = HashMap::new();
    for &(a, n) in reads.iter() {
        super::livecheck::copy_pages(&mut pages, a, n);
    }
    for &(_, a, n) in &ranges {
        super::livecheck::copy_pages(&mut pages, a, n);
    }
    let inputs = ::native::check::LiveInputs {
        user: user.to_vec(),
        record: rec,
        pages,
        ranges,
        code_base: addr,
        rsrc1: regs.get(Space::Sh, 0x212),
        rsrc2,
        local,
        lds_bytes: ((rsrc2 >> 15) & 0x1FF) * 512,
        wave64: spec.wave64,
    };
    let job = super::livecheck::Job { addr, hash: prog.hash, flip: st.flips, insts: &prog.insts, plan: &prog.plan, spec, layout, inputs };
    if super::livecheck::submit(job) {
        st.live.insert(key, taken + 1);
        if let Some(e) = st.live_seen.get_mut(&prog.hash) {
            e.1 = st.flips;
            e.2 += 1;
        }
    }
}

/// The context registers to their clear-state values: zero, and the driver's
/// non-zero defaults (main's `context_defaults`, as its `clear_context`).
fn clear_context(regs: &mut Regs) {
    regs.ctx_changed();
    regs.ctx.fill(0);
    for &(i, v) in crate::gpu::cp::context_defaults() {
        if let Some(x) = regs.ctx.get_mut(i as usize) {
            *x = v;
        }
    }
}

/// The Agc branch, the port's private op 8 (`sceAgcCbBranch`): the CP runs one of two buffers,
/// the first if `(mem[cmp] & mask) func (reference & mask)` holds (64-bit, the compare functions
/// of WAIT_REG_MEM: 0 always, 1 <, 2 <=, 3 ==, 4 !=, 5 >=, 6 >, 7 never), the second if not.
/// `DS_NATIVE_BRANCH_LOG=1` (diagnosis): each site noted once, the first 64 (`branch_note`).
fn branch_log() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_BRANCH_LOG").ok().as_deref() == Some("1"))
}

/// `DS_NATIVE_BRANCH=walk` (a test): the buffer a branch's compare picks in guest memory when the
/// walk meets it walked as a call, by the walk and the pre-walk alike (`branch_pick`). Without it
/// neither buffer is walked.
fn branch_walk() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_BRANCH").ok().as_deref() == Some("walk"))
}

fn branch_compare(func: u32, value: u64, reference: u64) -> bool {
    match func & 7 {
        0 => true,
        1 => value < reference,
        2 => value <= reference,
        3 => value == reference,
        4 => value != reference,
        5 => value >= reference,
        6 => value > reference,
        _ => false,
    }
}

/// A branch's compare in guest memory now: whether its first buffer runs (none: unreadable).
fn branch_pass(a: &[u32]) -> Option<bool> {
    if a.len() < 13 {
        return None;
    }
    let cmp = a[1] as u64 | (a[2] as u64) << 32;
    let mask = a[3] as u64 | (a[4] as u64) << 32;
    let reference = a[5] as u64 | (a[6] as u64) << 32;
    if !crate::gpu::cp::guest_readable(cmp, 8) {
        return None;
    }
    let v = unsafe { std::ptr::read_unaligned(cmp as *const u64) };
    Some(branch_compare((a[0] >> 8) & 7, v & mask, reference & mask))
}

/// A branch's buffers: (address, dwords) of the first and the second.
fn branch_targets(a: &[u32]) -> [(u64, u32); 2] {
    [(a[7] as u64 | (a[8] as u64) << 32, a[9] & 0xF_FFFF), (a[10] as u64 | (a[11] as u64) << 32, a[12] & 0xF_FFFF)]
}

/// `DS_NATIVE_BRANCH=walk`: the buffer to walk for the branch with these arguments.
fn branch_pick(a: &[u32]) -> Option<(u64, u32)> {
    if !branch_walk() || a.len() < 13 {
        return None;
    }
    let t = branch_targets(a)[if branch_pass(a)? { 0 } else { 1 }];
    (t.0 != 0 && t.1 != 0).then_some(t)
}

/// Branches met by the walk, and the first one's line said.
static BRANCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `branch_log`'s line for a site: its compare, guest memory's word now, the buffer it picks, and
/// each buffer's commands with the programs its dispatches name.
fn branch_note(st: &mut State, regs: &Regs, ds: &DrawState, at: u64, a: &[u32]) {
    static SEEN: Mutex<Option<std::collections::HashSet<u64>>> = Mutex::new(None);
    if a.len() < 13 {
        return;
    }
    {
        let mut g = SEEN.lock();
        let s = g.get_or_insert_with(Default::default);
        if s.len() >= 64 || !s.insert(at) {
            return;
        }
    }
    let cmp = a[1] as u64 | (a[2] as u64) << 32;
    let now = crate::gpu::cp::guest_readable(cmp, 8).then(|| unsafe { std::ptr::read_unaligned(cmp as *const u64) });
    let mut parts = Vec::new();
    for (i, (b, n)) in branch_targets(a).into_iter().enumerate() {
        let what = if b == 0 || n == 0 {
            "none".to_string()
        } else if !crate::gpu::cp::guest_readable(b, 4 * n as u64) {
            "unreadable".to_string()
        } else {
            let words: &[u32] = unsafe { std::slice::from_raw_parts(b as *const u32, n as usize) };
            let mut r = Regs { sh: regs.sh.clone(), ctx: regs.ctx.clone(), uconfig: regs.uconfig.clone(), id: regs.id, ctx_ver: regs.ctx_ver, group_src: regs.group_src };
            let mut d = *ds;
            let (mut disp, mut draws, mut calls, mut other) = (0u32, 0u32, 0u32, 0u32);
            let mut progs: Vec<String> = Vec::new();
            for p in Walk::new(words) {
                let Ok(p) = p else { break };
                match pm4::apply(&p, &mut r, &mut d, &mut |x, out| Guest.read(x, out)).unwrap_or(None) {
                    Some(Command::Dispatch { .. } | Command::DispatchIndirect { .. }) => {
                        disp += 1;
                        let pa = ((r.get(Space::Sh, 0x20C) as u64) | ((r.get(Space::Sh, 0x20D) as u64 & 0xFF) << 32)) << 8;
                        let nu = user_count(0, r.get(Space::Sh, 0x213));
                        if progs.len() < 32 {
                            progs.push(program(st, 0, pa, nu).map_or(format!("?{pa:#x}"), |(p, _)| format!("{:016x}", p.hash)));
                        }
                    }
                    Some(Command::Draw { .. } | Command::DrawIndirect { .. }) => draws += 1,
                    Some(Command::Call { .. }) => calls += 1,
                    Some(_) => other += 1,
                    None => {}
                }
            }
            format!("{disp} dispatches [{}], {draws} draws, {calls} calls, {other} other commands", progs.join(" "))
        };
        parts.push(format!("buffer {} {b:#x}+{n} dwords: {what}", i + 1));
    }
    let pass = branch_pass(a);
    crate::info!(
        "native shadow: Agc branch at {at:#x} (branch {} met): mode {} func {} compare {cmp:#x} mask {:#x} reference {:#x}; guest memory now {}: {}; {}",
        BRANCHES.load(std::sync::atomic::Ordering::Relaxed),
        a[0] & 3,
        (a[0] >> 8) & 7,
        a[3] as u64 | (a[4] as u64) << 32,
        a[5] as u64 | (a[6] as u64) << 32,
        now.map_or("unreadable".to_string(), |v| format!("{v:#x}")),
        match pass {
            Some(true) => "buffer 1 runs",
            Some(false) => "buffer 2 runs",
            None => "not known",
        },
        parts.join("; ")
    );
}

fn walk(st: &mut State, queue: u32, addr: u64, dwords: u32, depth: u32) {
    let (mut addr, mut dwords) = (addr, dwords);
    let (mut regs, mut ds) = st.queues.remove(&queue).unwrap_or_default();
    let t0 = Instant::now();
    let mut in_records = 0u64;
    // (Chained buffers: the CP goes on in the next one and runs nothing after the chain in
    // this one, as main's `Flow::Chain`; what follows there is old data. Walked in a loop: a
    // frame's command buffer is many chained chunks.)
    let mut chains = 0u32;
    loop {
        if depth > 4 || addr == 0 || dwords == 0 || !crate::gpu::cp::guest_readable(addr, 4 * dwords as u64) {
            st.frame.unread_buffers += 1;
            break;
        }
        let words: &[u32] = unsafe { std::slice::from_raw_parts(addr as *const u32, dwords as usize) };
        if stream_reuse() {
            let mut h = crate::gpu::fx::FxHasher::default();
            std::hash::Hash::hash_slice(words, &mut h);
            let k = std::hash::Hasher::finish(&h);
            st.chunk_counts[0] += 1;
            st.chunk_counts[2] += dwords as u64;
            if st.chunks_before.contains(&k) {
                st.chunk_counts[1] += 1;
                st.chunk_counts[3] += dwords as u64;
            }
            st.chunks_now.insert(k, dwords);
        }
        let mut next: Option<(u64, u32)> = None;
        // (The dword the packets a COND_EXEC governs end before: the executor's ops of them
        // run under its word.)
        let mut cond_end: Option<usize> = None;
        for p in Walk::new(words) {
            let Ok(p) = p else {
                st.frame.bad_packets += 1;
                break;
            };
            st.frame.packets += 1;
            if cond_end.is_some_and(|e| p.at >= e) {
                cond_end = None;
                if let Some(f) = st.exec.as_mut() {
                    f.cond(None);
                }
            }
            let cmd = match pm4::apply(&p, &mut regs, &mut ds, &mut |a, out| Guest.read(a, out)) {
                Ok(c) => c,
                Err(_) => {
                    st.frame.bad_packets += 1;
                    None
                }
            };
            match cmd {
                Some(c @ (Command::Dispatch { .. } | Command::DispatchIndirect { .. })) => {
                    st.frame.commands += 1;
                    st.frame.dispatches += 1;
                    let ns = record(st, &regs, &[0], Some(&c));
                    in_records += ns;
                    st.frame.record_ns.push(ns.min(u32::MAX as u64) as u32);
                    if let Some(f) = st.exec.as_mut() {
                        f.stream();
                    }
                }
                Some(c @ (Command::Draw { .. } | Command::DrawIndirect { .. })) => {
                    st.frame.commands += 1;
                    st.frame.draws += 1;
                    if let Some(f) = st.exec.as_mut() {
                        f.draw_begin();
                    }
                    let ns = record(st, &regs, &[2, 1], None);
                    if let Some(f) = st.exec.as_mut() {
                        f.draw_end(&regs, &ds, &c);
                        f.stream();
                    }
                    in_records += ns;
                    st.frame.record_ns.push(ns.min(u32::MAX as u64) as u32);
                }
                Some(Command::Call { addr: a, dwords: n, chain: true }) => {
                    st.frame.chains += 1;
                    next = Some((a, n));
                    break;
                }
                Some(Command::Call { addr: a, dwords: n, chain: false }) => {
                    st.frame.calls += 1;
                    st.queues.insert(queue, (std::mem::take(&mut regs), ds));
                    walk(st, queue, a, n, depth + 1);
                    let (r, d) = st.queues.remove(&queue).unwrap_or_default();
                    regs = r;
                    ds = d;
                }
                // (The context registers a pass pushed and cleared come back when it pops them:
                // the title sets a pass's viewport depth range inside a push, and without the pop
                // the scene's material pass kept it and its EQUAL depth test failed everywhere.)
                Some(Command::ClearState) => clear_context(&mut regs),
                // (Alone mode: WaitUntilSafeForRendering (handle, display buffer), the title's
                // wait before it draws into a display buffer, `Front::safe_wait`.)
                Some(Command::Private { op: 2, args }) if super::exec::alone() && args.len() >= 2 => {
                    if let Some(f) = st.exec.as_mut() {
                        f.safe_wait(args[0] as i32, args[1] as i32);
                    }
                }
                // (Alone mode: GetLodStats, the title's texture streaming feedback.)
                Some(Command::Private { op: 10, args }) if super::exec::alone() => {
                    if let Some(f) = st.exec.as_mut() {
                        f.lod_stats(&args);
                    }
                }
                Some(Command::Private { op: 12, args }) => {
                    let stack = st.ctx_stacks.entry(queue).or_default();
                    match args.first().copied() {
                        Some(0) => clear_context(&mut regs),
                        Some(1) => stack.push(regs.ctx.clone()),
                        Some(2) => match stack.pop() {
                            Some(c) => {
                                regs.ctx = c;
                                regs.ctx_changed();
                            }
                            None => st.frame.ctx_pops_unmatched += 1,
                        },
                        Some(3) => {
                            stack.push(regs.ctx.clone());
                            clear_context(&mut regs);
                        }
                        _ => {}
                    }
                }
                Some(Command::Private { op: 1, args }) => {
                    // (The flip packet: handle, display buffer index, mode, argument.)
                    let buffer = args.get(1).and_then(|&i| crate::hle::libs::videoout::display_buffer(i as i32)).map(|(b, _)| b.addr);
                    // (Its tag, for the comparison of the pictures by flip: `compare`.)
                    let tag = super::compare::walked_flip(addr + 4 * p.at as u64);
                    // (Handle, display buffer index and argument, for alone mode's flips.)
                    let fa = (args.len() >= 5).then(|| (args[0] as i32, args[1] as i32, (args[3] as u64 | (args[4] as u64) << 32) as i64));
                    if let Some(f) = st.exec.as_mut() {
                        f.flip(buffer, tag, fa);
                    }
                    flip(st)
                }
                Some(Command::Effect { op, payload }) if op == pm4::op::COND_EXEC && payload.len() >= 4 => {
                    let a = payload[0] as u64 | ((payload[1] as u64) << 32);
                    cond_end = Some(p.at + 1 + payload.len() + (payload[3] & 0x3FFF) as usize);
                    if let Some(f) = st.exec.as_mut() {
                        f.cond(Some(a));
                    }
                }
                // (The Agc branch, `branch_log`: neither buffer walked, or with
                // `DS_NATIVE_BRANCH=walk` the one guest memory's compare picks, as a call.)
                Some(Command::Private { op: 8, args }) => {
                    if BRANCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) == 0 {
                        crate::info!("native shadow: the walk's first Agc branch, at {:#x}: {}", addr + 4 * p.at as u64, if branch_walk() { "the buffer its compare picks in guest memory walked (DS_NATIVE_BRANCH=walk)" } else { "neither buffer walked (DS_NATIVE_BRANCH_LOG=1 notes the sites)" });
                    }
                    if branch_log() {
                        branch_note(st, &regs, &ds, addr + 4 * p.at as u64, &args);
                    }
                    if let Some((a, n)) = branch_pick(&args) {
                        st.frame.calls += 1;
                        st.queues.insert(queue, (std::mem::take(&mut regs), ds));
                        walk(st, queue, a, n, depth + 1);
                        let (r, d) = st.queues.remove(&queue).unwrap_or_default();
                        regs = r;
                        ds = d;
                    }
                }
                Some(Command::Effect { op, payload }) => {
                    if let Some(f) = st.exec.as_mut() {
                        f.effect(op, &payload);
                    }
                }
                _ => {}
            }
        }
        if cond_end.is_some() {
            if let Some(f) = st.exec.as_mut() {
                f.cond(None);
            }
        }
        match next {
            Some((a, n)) if chains < 65536 => {
                chains += 1;
                addr = a;
                dwords = n;
            }
            _ => break,
        }
    }
    st.frame.walk_ns += (t0.elapsed().as_nanos() as u64).saturating_sub(in_records);
    st.queues.insert(queue, (regs, ds));
}

/// `DS_NATIVE_WALK_KINDS=1` (diagnosis): the walk's time a listed command by kind, from its
/// hand-over to its stream (`WALK_KINDS`: the joined draws, the other draws, the runs' members,
/// the other dispatches; their ns and counts), in the window reports.
pub(super) fn walk_kinds_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_WALK_KINDS").ok().as_deref() == Some("1"))
}

pub(super) static WALK_KINDS: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

fn walk_kind_note(k: usize, t: super::exec::Tick) {
    WALK_KINDS[2 * k].fetch_add(t.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    WALK_KINDS[2 * k + 1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// The walk over a submission's list from the records' pre-walk (`walk_list_on`): the executor's
/// front gets each command as `walk` and `record` give it, from what the pre-walk decoded.
fn walk_list(st: &mut State, _queue: u32, list: Vec<PreCmd>) {
    let t0 = Instant::now();
    let mut in_records = 0u64;
    let kinds = walk_kinds_on();
    for cmd in list {
        match cmd {
            PreCmd::Dispatch { stage, groups, initiator, local, rsrc2 } => {
                st.frame.commands += 1;
                st.frame.dispatches += 1;
                let member = kinds && matches!(&stage, PreStage::Done { rec, .. } if rec.member.is_some());
                let t = super::exec::Tick::now();
                list_stage(st, stage, Some((groups, initiator, local, rsrc2)));
                let ns = t.elapsed().as_nanos() as u64;
                in_records += ns;
                st.frame.record_ns.push(ns.min(u32::MAX as u64) as u32);
                if let Some(f) = st.exec.as_mut() {
                    f.stream();
                }
                if kinds {
                    walk_kind_note(if member { 2 } else { 3 }, t);
                }
            }
            PreCmd::Draw { stages, planned } => {
                st.frame.commands += 1;
                st.frame.draws += 1;
                let joined0 = if kinds { st.exec.as_ref().map_or(0, |f| f.joined_draws()) } else { 0 };
                if let Some(f) = st.exec.as_mut() {
                    f.draw_begin();
                }
                let t = super::exec::Tick::now();
                for s in stages {
                    list_stage(st, s, None);
                }
                let ns = t.elapsed().as_nanos() as u64;
                in_records += ns;
                st.frame.record_ns.push(ns.min(u32::MAX as u64) as u32);
                if let Some(f) = st.exec.as_mut() {
                    f.draw_end_planned(planned);
                    f.stream();
                }
                if kinds {
                    let joined = st.exec.as_ref().map_or(0, |f| f.joined_draws()) != joined0;
                    walk_kind_note(if joined { 0 } else { 1 }, t);
                }
            }
            PreCmd::DrawRaw { stages, regs, ds, cmd } => {
                st.frame.commands += 1;
                st.frame.draws += 1;
                if let Some(f) = st.exec.as_mut() {
                    f.draw_begin();
                }
                let t = super::exec::Tick::now();
                for s in stages {
                    list_stage(st, s, None);
                }
                let ns = t.elapsed().as_nanos() as u64;
                in_records += ns;
                st.frame.record_ns.push(ns.min(u32::MAX as u64) as u32);
                if let Some(f) = st.exec.as_mut() {
                    f.draw_end(&regs, &ds, &cmd);
                    f.stream();
                }
            }
            PreCmd::Effect { op, payload } => {
                if let Some(f) = st.exec.as_mut() {
                    f.effect(op, &payload);
                }
            }
            PreCmd::Cond(a) => {
                if let Some(f) = st.exec.as_mut() {
                    f.cond(a);
                }
            }
            PreCmd::Flip { args, at, stamps } => {
                FLIP_STAMPS[0].store(stamps[0], std::sync::atomic::Ordering::Relaxed);
                FLIP_STAMPS[1].store(stamps[1], std::sync::atomic::Ordering::Relaxed);
                // (As `walk` makes it: handle, display buffer index and argument.)
                let buffer = args.get(1).and_then(|&i| crate::hle::libs::videoout::display_buffer(i as i32)).map(|(b, _)| b.addr);
                let tag = super::compare::walked_flip(at);
                let fa = (args.len() >= 5).then(|| (args[0] as i32, args[1] as i32, (args[3] as u64 | (args[4] as u64) << 32) as i64));
                if let Some(f) = st.exec.as_mut() {
                    f.flip(buffer, tag, fa);
                }
                flip(st);
            }
            PreCmd::Lod(args) => {
                if let Some(f) = st.exec.as_mut() {
                    f.lod_stats(&args);
                }
            }
            PreCmd::SafeWait(h, i) => {
                if let Some(f) = st.exec.as_mut() {
                    f.safe_wait(h, i);
                }
            }
        }
    }
    st.frame.walk_ns += (t0.elapsed().as_nanos() as u64).saturating_sub(in_records);
}

/// A stage from the walk's list to the executor's front (`record`'s hand-over); a dispatch's
/// groups, initiator, group size and RSRC2 with `disp`.
fn list_stage(st: &mut State, stage: PreStage, disp: Option<(::native::exec::Groups, u32, [u32; 3], (u32, u32))>) {
    use std::sync::atomic::Ordering;
    let views = |f: &mut super::exec::Front| {
        if VIEWS_NEW.swap(false, Ordering::AcqRel) {
            let (nv, nsm, used) = {
                let mut g = reg();
                (std::mem::take(&mut g.new_views), std::mem::take(&mut g.new_samplers), std::mem::take(&mut g.used_views))
            };
            if !nv.is_empty() || !nsm.is_empty() {
                f.views(nv, nsm);
            }
            super::images::views_used(used);
        }
    };
    let add = |st: &mut State, o: &Outcome| {
        let f = &mut st.frame.out;
        f.read += o.read;
        f.unread += o.unread;
        f.unresolved += o.unresolved;
        f.unplaced += o.unplaced;
        f.not_images += o.not_images;
    };
    match stage {
        PreStage::Done { kind, prog, w, addr, rec } => {
            PRE_REC_STATS[0].fetch_add(1, Ordering::Relaxed);
            if list_check_on() {
                let mut buf = vec![0u32; w.dwords()];
                let mut srcs = ::native::record::Sources::default();
                let (r, owners) = {
                    let mut g = reg();
                    g.cmd_owners.clear();
                    g.cur_code = addr;
                    g.cur_prog = prog.hash;
                    let r = w.write_ex(&rec.user, addr, &mut Guest, &mut *g, &mut buf, Some(&mut srcs));
                    (r, g.cmd_owners.clone())
                };
                pre_check(&rec, &buf, &srcs, &r, &owners, kind, addr);
            }
            add(st, &rec.outcome);
            if rec.outcome.guarded > 0 {
                note_guarded(prog.hash, rec.outcome.guarded);
            }
            if let Some(f) = st.exec.as_mut() {
                f.image_owners(&rec.owners);
                views(f);
                // (The pre-walk's record into the op as it is, shared with the ops naming the same
                // one, `exec::RecRef`: copied here, the walk's copies and allocations were ~35% of
                // its thread at the level load, run -155750.)
                let _ = addr;
                match disp {
                    Some((groups, initiator, local, rsrc2)) => f.dispatch(local, rsrc2, prog, w, rec, groups, initiator),
                    None => f.stage(kind, prog, w, rec, None),
                }
            }
        }
        PreStage::Raw { kind, addr, nuser, user } => {
            PRE_REC_STATS[1].fetch_add(1, Ordering::Relaxed);
            let Some((prog, w)) = program(st, kind, addr, nuser) else {
                st.frame.failed_stages += 1;
                if disp.is_some() {
                    if let Some(f) = st.exec.as_mut() {
                        f.no_program(addr, || "no program at its address".to_string());
                    }
                }
                return;
            };
            let n = w.dwords();
            let mut buf = vec![0u32; n];
            let mut srcs = ::native::record::Sources::default();
            let (r, owners) = {
                let mut g = reg();
                g.cmd_owners.clear();
                g.cur_code = addr;
                g.cur_prog = prog.hash;
                let r = w.write_ex(&user, addr, &mut Guest, &mut *g, &mut buf, Some(&mut srcs));
                (r, g.cmd_owners.clone())
            };
            if let Ok(o) = &r {
                add(st, o);
            }
            if let Some(f) = st.exec.as_mut() {
                f.image_owners(&owners);
                views(f);
                let pre = |outcome: Outcome| std::sync::Arc::new(PreRec { addr, user, rec: buf, srcs, outcome, owners, run: 0, member: None, walk_taken: Default::default(), runs: Default::default() });
                match (disp, &r) {
                    (Some((groups, initiator, local, rsrc2)), Ok(o)) => f.dispatch(local, rsrc2, prog, w, pre(*o), groups, initiator),
                    (Some(_), Err(e)) => f.no_program(addr, || format!("its record not written: {e:?}")),
                    (None, Ok(o)) => f.stage(kind, prog, w, pre(*o), None),
                    (None, Err(e)) => f.stage(kind, prog, w, pre(Outcome::default()), Some(e.as_str())),
                }
            }
        }
        PreStage::Missing { kind: _, addr } => {
            st.frame.failed_stages += 1;
            if disp.is_some() {
                if let Some(f) = st.exec.as_mut() {
                    f.no_program(addr, || "no program at its address".to_string());
                }
            }
        }
        // (The records' thread writes every listed one before the walk gets it.)
        PreStage::Todo { kind, addr, nuser, user, .. } => list_stage(st, PreStage::Raw { kind, addr, nuser, user }, disp),
    }
}

/// `DS_NATIVE_STREAM_REUSE=1` (diagnosis): how much of each flip's command stream is the flip
/// before's, chunk by chunk (`State::chunks_now`): what reusing unchanged streams could skip.
fn stream_reuse() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_STREAM_REUSE").ok().as_deref() == Some("1"))
}

fn flip(st: &mut State) {
    st.flips += 1;
    if stream_reuse() {
        st.chunks_before = st.chunks_now.keys().copied().collect();
        st.chunks_now.clear();
        if st.flips % 600 == 0 {
            let c = st.chunk_counts;
            crate::info!("native shadow: command chunks unchanged from the flip before over the last 600 flips: {} of {} chunks ({:.1}%), {} of {} dwords ({:.1}%)", c[1], c[0], 100.0 * c[1] as f64 / c[0].max(1) as f64, c[3], c[2], 100.0 * c[3] as f64 / c[2].max(1) as f64);
            st.chunk_counts = [0; 4];
        }
    }
    if prewalk_mode() != 0 && st.flips % 100 == 0 {
        let p = |i: usize| PRE_STATS[i].load(std::sync::atomic::Ordering::Relaxed);
        crate::info!("native shadow: pre-walk at walk flip {}: the title's reads of GPU results went on without the walk {} times and waited for it {} times; {} written ranges of the walk not found by the pre-walk ({} not pre-walked yet when walked); the pre-walk {:.0} ms so far; the walk waited for its lists {} times, {:.0} ms so far; the records' thread {:.0} ms so far", st.flips, p(0), p(1), p(2), p(3), p(4) as f64 / 1e6, LIST_WAITS[0].load(std::sync::atomic::Ordering::Relaxed), LIST_WAITS[1].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6, REC_THREAD_NS.load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e6);
    }
    if decode_ahead_on() && st.flips % 600 == 0 {
        let a = |i: usize| AHEAD_STATS[i].load(std::sync::atomic::Ordering::Relaxed);
        let left = AHEAD.lock().as_ref().map_or(0, |m| m.len());
        crate::info!("native shadow: programs decoded ahead at walk flip {}: {} decoded ({:.0} ms), {} taken by the walk, {} not decodable, {} whose code had changed when the walk met them, {} not met yet; {}", st.flips, a(0), a(4) as f64 / 1e6, a(1), a(2), a(3), left, make_stats_line());
    }
    if reuse_mode() == 2 && st.flips % 100 == 0 {
        let r = |i: usize| REUSED[i].load(std::sync::atomic::Ordering::Relaxed);
        crate::info!("native shadow: reuse check at walk flip {}: {} records compared with what reuse would have given, {} differed in load words only (read again as their commands run), {} elsewhere", st.flips, r(2), r(3), r(4));
    }
    if st.flips % every() == 0 {
        let f = &st.frame;
        let mut v = f.record_ns.clone();
        v.sort_unstable();
        let p50 = v.get(v.len() / 2).copied().unwrap_or(0) as f64 / 1e3;
        let sum: u64 = v.iter().map(|&x| x as u64).sum();
        let n = v.len().max(1) as f64;
        let rg = reg();
        let again = rg.frame_images.iter().filter(|t| st.last_images.contains(*t)).count();
        let mut churn: Vec<(&(u8, u32), &u64)> = rg.churn.iter().collect();
        churn.sort_by(|a, b| b.1.cmp(a.1));
        let churn: Vec<String> = churn.iter().take(6).map(|((w, x), n)| format!("w{w}^{x:#x} {n}")).collect();
        crate::info!("native shadow: new T#s of known images differ in (word^bits count): {}", churn.join(", "));
        crate::info!(
            "native shadow: flip {}: {} commands ({} draws, {} dispatches) in {} packets, {} calls, {} chains; records a command p50 {:.2} us, mean {:.2} us, {:.2} ms in all; the walk {:.2} us a command; {} words read, {} reads unread, {} unresolved, {} unplaced, {} image tables' entries no image's (null); {} programs new ({:.1} ms), {} stages without a program, {} buffers unread, {} bad packets; image views named {} this frame ({} of them the frame before too), {} in all, samplers {}; views given back {} in {} scans",
            st.flips,
            f.commands,
            f.draws,
            f.dispatches,
            f.packets,
            f.calls,
            f.chains,
            p50,
            sum as f64 / n / 1e3,
            sum as f64 / 1e6,
            f.walk_ns as f64 / n / 1e3,
            f.out.read,
            f.out.unread,
            f.out.unresolved,
            f.out.unplaced,
            f.out.not_images,
            f.new_progs,
            f.prep_ns as f64 / 1e6,
            f.failed_stages,
            f.unread_buffers,
            f.bad_packets,
            rg.frame_images.len(),
            again,
            rg.images.len(),
            rg.samplers.len(),
            rg.recycled,
            rg.scans
        );
    }
    let mut rg = reg();
    rg.flip += 1;
    st.last_images = std::mem::take(&mut rg.frame_images);
    st.frame = Frame::default();
    // (The next flip's census: when it or the one after it is reported.)
    let e = every();
    rg.census = (st.flips + 1) % e == 0 || (st.flips + 2) % e == 0;
    drop(rg);
    if pre_records() != 0 && st.flips % 100 == 0 {
        let s = |i: usize| PRE_REC_STATS[i].load(std::sync::atomic::Ordering::Relaxed);
        crate::info!("native shadow: pre-walk records at walk flip {}: {} taken, {} written by the walk (waits for the pre-walk {}, {:.0} ms); compared {}: {} equal, {} in load words only, {} elsewhere", st.flips, s(0), s(1), s(2), s(3) as f64 / 1e3, s(4), s(5), s(6), s(7));
    }
}

/// The hook's time on the title's thread (its lock's wait among it) and the submissions walked
/// (`DS_NATIVE_EXEC_FLIPLOG`'s lines).
pub static SUBMIT_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SUBMIT_LOCK_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub static SUBMIT_N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `gpu::submit`'s hook: the native front end's walk of one submission.
/// `DS_NATIVE_SUBMIT_TIMELINE=<title flip>` (diagnosis): that flip's submissions and the next
/// two's, a line each: when it came (ms since the first one logged, and since the last one ended),
/// its walk's time, its queue, dwords and thread: the title's frame told into walking and the rest.
/// The timeline's flips are being walked (`timeline_flip`): the executor and its guest thread log
/// their steps too.
pub(crate) static TIMELINE_ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn timeline_flip() -> u64 {
    let at = TIMELINE_AT.load(std::sync::atomic::Ordering::Relaxed);
    if at > 0 {
        return at;
    }
    static N: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *N.get_or_init(|| std::env::var("DS_NATIVE_SUBMIT_TIMELINE").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// `native timeline [flips]` (control): the submit timeline from the title's next flip for that
/// many flips (3 by default), so a script starts it where it wants (`request_timeline`).
static TIMELINE_AT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static TIMELINE_LEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(3);
static TIMELINE_REQ: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn request_timeline(flips: u64) {
    TIMELINE_LEN.store(flips.clamp(1, 60), std::sync::atomic::Ordering::Relaxed);
    TIMELINE_REQ.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Alone mode: submissions walked on a thread of their own, in order (`DS_NATIVE_WALK_THREAD=0`:
/// on the title's thread, as before 2026-11-30). The walk was ~85 ms of a ~112 ms heavy frame on
/// the title's own thread (run -004113); the title only waits for it where it reads GPU results
/// (`walked_up`), or when it is `WALK_QUEUE` submissions ahead.
fn walk_thread() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| super::exec::alone() && std::env::var("DS_NATIVE_WALK_THREAD").ok().as_deref() != Some("0"))
}

/// Submissions the title may be ahead of the walk's thread (~1.5 heavy frames).
const WALK_QUEUE: usize = 64;

/// `DS_NATIVE_PREWALK` (alone mode, the walk on its own thread): a second, light walk of each
/// submission as the title hands it over, working out only the ranges its commands write as the
/// walk notes them for the title's reads of GPU results (`exec::wb_filter`, the CP's writes). Such
/// a read then waits for the walk only when a submission not yet walked writes what it reads, or
/// has writes the pre-walk could not work out (`prewalk_clear`). In a heavy frame the title waited
/// ~30-40 ms for the walk of large graphics submissions it had just handed over, none of which
/// wrote what it read (run -022547). `0`: off, every such read waits for the walk (as before
/// 2026-11-30). `check`: on, and every range the walk notes looked up in the pre-walk's
/// (`prewalk_verify`), the misses counted and the first ones logged. Off from 2026-11-30 ~06:10
/// to ~08:30: by itself it gained nothing (heavy views 15.4-15.5 flips a second either way, runs
/// -045811 and -044915), and the device losses then (dropped imports freed under late work, fixed
/// since by `imports::GRAVE_FLIPS`) were laid to it at first. On again for the records it writes
/// ahead for the walk (`pre_records`).
fn prewalk_mode() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| {
        if !walk_thread() {
            return 0;
        }
        match std::env::var("DS_NATIVE_PREWALK").ok().as_deref() {
            Some("0") => 0,
            Some("check") => 2,
            _ => 1,
        }
    })
}

/// A submission as the pre-walk found it: the ranges its commands write ([start, end), sorted and
/// merged), and whether some command's writes could not be worked out (a program the walk had not
/// met yet).
struct PreSub {
    ranges: Vec<(u64, u64)>,
    unknown: bool,
}

/// The pre-walk's submissions the walk has not finished, by their number in the walk's order.
static PRE_SUBS: Mutex<std::collections::BTreeMap<u64, PreSub>> = Mutex::new(std::collections::BTreeMap::new());
/// Submissions pre-walked.
static PREWALKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PRE_TX: OnceLock<std::sync::mpsc::Sender<(u32, Vec<(u64, u32)>, u64)>> = OnceLock::new();
/// The split pre-walk's ranges thread (`prewalk_split`).
static PRE_RANGES_TX: OnceLock<std::sync::mpsc::Sender<(u32, Vec<(u64, u32)>, u64)>> = OnceLock::new();
/// A made program, as the walk's cache holds it (None: none could be made).
type Made = Option<(&'static Prog, &'static Writer<'static>)>;
/// The walk's programs by (address, stage kind, user dwords) for the pre-walk.
static PRE_PROGS: parking_lot::RwLock<Option<crate::gpu::fx::Map<(u64, u8, u16), Made>>> = parking_lot::RwLock::new(None);
/// The hand-over's order: the walk and the pre-walk number the submissions alike.
static SUBMIT_ORDER: Mutex<()> = Mutex::new(());
/// The title's reads of GPU results that went on without waiting for the walk, those that waited
/// for it, the walk's written ranges the pre-walk had not found (`check`), those of submissions not
/// yet pre-walked when walked, and the pre-walk's time (ns).
pub(crate) static PRE_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

#[derive(Default)]
struct PreState {
    queues: HashMap<u32, (Regs, DrawState)>,
    ctx_stacks: HashMap<u32, Vec<Vec<u32>>>,
    seq: u64,
    /// This submission's commands so far, and its last record of each stage kind (`pre_records`).
    cmd_idx: u32,
    last: [Option<std::sync::Arc<PreRec>>; 4],
    /// What this thread does (`prewalk_split`): the submissions' written ranges (the title's reads
    /// of GPU results wait for those, `prewalk_clear`), the records written ahead, or both.
    ranges: bool,
    records: bool,
    /// The records' thread with `walk_list_on`: this submission's decoded commands for the walk,
    /// their records written on the records' thread of their own (`rec_thread_on`).
    list_on: bool,
    list: Vec<PreCmd>,
    rec_thread: bool,
    /// The flips this thread met, and the records' census (`rec_census_on`).
    flips: u64,
    census: Option<Box<RecCensus>>,
    /// A flip listed in `list` (its chunk's hand-over stamped, `PreCmd::Flip`).
    flip_listed: bool,
    /// The run at hand by stage kind as `last` is (`item_runs`: dispatches' alone, the draws' stages
    /// as members were not kept, NATIVE-TRIED.md 2026-12-03 night), the chains' values of the record
    /// being written as a first, and `Writer::member`'s scratch list.
    run: [Option<RunTpl>; 4],
    tpl_links: Vec<u64>,
    member_vary: Vec<bool>,
    /// The dispatches' shapes met so far that the title made an object in, by code, group and
    /// RSRC2 (`exec::shape_made`): the others are refused (`shape_note`).
    shapes: crate::gpu::fx::Set<(u64, [u32; 3], u32)>,
    /// `plan_keep`: the last draw's state with what it was made from, and the draws' states kept,
    /// made, and found unlike one made again (`check`).
    plan_memo: Option<(PlanKey, Result<std::sync::Arc<super::draws::PlanState>, &'static str>)>,
    plan_stats: [u64; 3],
    /// `rec_cost_on`'s counts since this worker's last chunk.
    cost: HashMap<(u64, u8), [u64; 8]>,
}

/// What a draw's state is made from (`plan_keep`): the register file and its context's version,
/// the primitive type, the pixel stage's exports, a stage's memory writes, the draw's indices.
#[derive(Clone, Copy, PartialEq, Eq)]
struct PlanKey {
    regs: u64,
    ver: u64,
    prim: u32,
    mrt: Option<u32>,
    writes: bool,
    indexed: bool,
}

/// `DS_NATIVE_PLAN_KEEP` (on; 0 off; `check`: each kept state compared with one made again, and
/// counted): the pre-walk keeps a draw's state (`draws::PlanState`) from the draw before while the
/// context registers and the state's other inputs stay the same (`PlanKey`), instead of making it
/// again from ~150 registers each draw (with their reads ~20% of the pre-walk's busy time at the
/// level load, run -124805), and the draws share it (an `Arc`: ~1 KB less to move a draw through
/// the lists and the ops).
fn plan_keep() -> u8 {
    static ON: OnceLock<u8> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var("DS_NATIVE_PLAN_KEEP").ok().as_deref() {
        Some("0") => 0,
        Some("check") => 2,
        _ => 1,
    })
}

/// A pre-walked draw's plan, its state kept from the draw before where it can be (`plan_keep`).
fn pre_plan(ps: &mut PreState, regs: &Regs, ds: &DrawState, c: &Command, mrt: Option<u32>, writes: bool) -> Result<super::draws::Plan, &'static str> {
    let keep = plan_keep();
    if keep == 0 {
        return super::draws::plan(regs, ds, c, mrt, writes);
    }
    let indexed = super::draws::draw_indexed(c).ok_or("other commands")?;
    let key = PlanKey { regs: regs.id, ver: regs.ctx_ver, prim: regs.get(Space::Uconfig, 0x242) & 0x3F, mrt, writes, indexed };
    let st = match &ps.plan_memo {
        Some((k, st)) if *k == key => {
            ps.plan_stats[0] += 1;
            if keep == 2 {
                let again = super::draws::plan_state(regs, mrt, writes, indexed);
                let same = match (st, &again) {
                    (Ok(a), Ok(b)) => super::draws::state_same(a, b),
                    (Err(a), Err(b)) => a == b,
                    _ => false,
                };
                if !same {
                    ps.plan_stats[2] += 1;
                    if ps.plan_stats[2] <= 8 {
                        crate::warn!("native shadow: a kept draw state unlike the one made again at pre-walk flip {} (DS_NATIVE_PLAN_KEEP=check)", ps.flips);
                    }
                }
            }
            st.clone()
        }
        _ => {
            ps.plan_stats[1] += 1;
            let st = super::draws::plan_state(regs, mrt, writes, indexed).map(std::sync::Arc::new);
            ps.plan_memo = Some((key, st.clone()));
            st
        }
    };
    super::draws::plan_args(regs, ds, c, st?)
}

/// `DS_NATIVE_REC_CENSUS=1` (diagnosis): how often the records' pre-walk writes a record it wrote
/// before for the same program and user words, and whether its words came out the same, by the
/// flips since, and which parts of a record differ (NATIVE-DESIGN.md 8 point 4).
fn rec_census_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| matches!(std::env::var("DS_NATIVE_REC_CENSUS").ok().as_deref(), Some("1" | "2")))
}

/// `DS_NATIVE_REC_CENSUS=2`: the census also by the records' guest reads (`RecCensus::src`): which
/// read only pages armed against CPU writes (core system 2: such a record kept across frames is
/// known unchanged while its pages stay armed), the unarmed reads' owners, the T#s' pages.
fn rec_sources_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_REC_CENSUS").ok().as_deref() == Some("2"))
}

/// A written record's guest reads (`rec_sources_on`): whether it read any, whether all their pages
/// were armed, the owners of the unarmed ones (each once), its T#s and how many of them on armed
/// pages, and the owners of the T#s' unarmed pages.
struct SrcClass {
    any: bool,
    armed: bool,
    owners: Vec<u8>,
    tsharps: u32,
    tsharps_armed: u32,
    t_owners: Vec<u8>,
}

fn src_class(log: &[(u64, u64)], images: &[(u32, u64, u8)]) -> SrcClass {
    let mut c = SrcClass { any: !log.is_empty(), armed: true, owners: Vec::new(), tsharps: 0, tsharps_armed: 0, t_owners: Vec::new() };
    let mut seen: Vec<u64> = Vec::new();
    for &(a, n) in log {
        for p in (a >> 12)..=((a + n.max(1) - 1) >> 12) {
            if seen.contains(&p) {
                continue;
            }
            seen.push(p);
            if !crate::hosted::armed(p << 12) {
                c.armed = false;
                let o = crate::engine::owner(p << 12);
                if !c.owners.contains(&o) {
                    c.owners.push(o);
                }
            }
        }
    }
    for &(_, a, _) in images {
        c.tsharps += 1;
        if crate::hosted::armed(a) {
            c.tsharps_armed += 1;
        } else {
            c.t_owners.push(crate::engine::owner(a));
        }
    }
    c
}

/// The records' census (`rec_census_on`).
#[derive(Default)]
struct RecCensus {
    /// (program, stage kind, user words) by hash: the record words' hash and the flip they were
    /// last written in.
    seen: crate::gpu::fx::Map<u64, (u64, u64)>,
    /// Dispatches (0) and draws' stages (1): reused as the last of their kind, written, new keys,
    /// then the same words / other words written before in the same flip, 1 flip back, 2-3 back,
    /// 4 or more back.
    n: [[u64; 11]; 2],
    /// The record dwords written, and of them those of records the same as before.
    dwords: [u64; 2],
    /// Each key's last words, each program's record parts by dword (`census_parts`), and for
    /// records whose words differed from their key's last ones: by dispatches and draws' stages,
    /// the records differing in each part and the dwords; examples logged so far.
    prev: crate::gpu::fx::Map<u64, Vec<u32>>,
    parts: crate::gpu::fx::Map<u64, Vec<u8>>,
    diff: [[u64; 10]; 2],
    diff_dw: [[u64; 10]; 2],
    examples: u32,
    /// `rec_sources_on`: by dispatches and draws' stages and by the record's class (a new key, the
    /// same words as the key's last, other words): records written, those whose guest reads were
    /// all on armed pages, those that read none; the records of the same words by the owners of
    /// their unarmed reads; the T#s read and those on armed pages; the T#s' unarmed pages by owner.
    src: [[[u64; 3]; 3]; 2],
    src_owner: crate::gpu::fx::Map<(u8, u8), u64>,
    tsharps: [u64; 2],
    t_owner: crate::gpu::fx::Map<u8, u64>,
}

/// The parts of a record's words (`RecCensus::parts`).
const CENSUS_PARTS: [&str; 10] = ["user", "loads", "res info", "lod", "code", "addresses", "handles", "tables", "other", "ranges"];

/// Each dword of a program's record by part (`CENSUS_PARTS`), from its plan and layout.
fn census_parts(prog: &Prog) -> Vec<u8> {
    use rdna::translate as tl;
    let plan = &prog.plan;
    let n = prog.layout.dwords as usize;
    let mut m = vec![8u8; n];
    let mut set = |a: usize, b: usize, v: u8| {
        for x in m.iter_mut().take(b.min(n)).skip(a) {
            *x = v;
        }
    };
    set(0, tl::SGPR_DATA_USER as usize, 0);
    for (j, &o) in tl::load_offsets(plan).iter().enumerate() {
        set(o as usize, (o + plan.loads[j].dwords) as usize, 1);
    }
    let nres = plan.resources.len();
    let ri = tl::res_info_offset(plan) as usize;
    set(ri, ri + tl::RES_INFO_DWORDS as usize * nres, 2);
    let cb = tl::code_base_offset(plan) as usize;
    set(cb, cb + 2, 4);
    let li = tl::lod_info_offset(plan) as usize;
    let ai = tl::addr_info_offset(plan) as usize;
    set(li, ai, 3);
    set(ai, ai + tl::ADDR_HEADER_DWORDS as usize, 5);
    for r in 0..nres {
        let e = ai + (tl::ADDR_HEADER_DWORDS + tl::ADDR_INFO_DWORDS * r as u32) as usize;
        set(e, e + 2, 5);
        set(e + 2, e + 4, 9);
    }
    for h in &prog.layout.handles {
        let v = if matches!(h.kind, rdna::translate::native::HandleKind::Table { .. }) { 7 } else { 6 };
        set(h.at as usize, (h.at + h.dwords) as usize, v);
    }
    m
}

impl RecCensus {
    fn note(&mut self, prog: &Prog, flip: u64, addr: u64, kind: u8, user: &[u32], rec: &[u32], src: Option<&SrcClass>) {
        use std::hash::Hasher;
        let c = (kind != 0) as usize;
        let same_before = {
            // (The class for `src` before `seen` moves on: 0 a new key, 1 the same words, 2 others.)
            let mut h = crate::gpu::fx::FxHasher::default();
            h.write_u64(addr);
            h.write_u8(kind);
            h.write_usize(user.len());
            for &u in user {
                h.write_u32(u);
            }
            let key = h.finish();
            let mut h = crate::gpu::fx::FxHasher::default();
            for &w in rec {
                h.write_u32(w);
            }
            match self.seen.get(&key) {
                None => 0usize,
                Some(&(w, _)) if w == h.finish() => 1,
                Some(_) => 2,
            }
        };
        if let Some(sc) = src {
            let e = &mut self.src[c][same_before];
            e[0] += 1;
            e[1] += (sc.any && sc.armed) as u64;
            e[2] += (!sc.any) as u64;
            if same_before == 1 {
                for &o in &sc.owners {
                    *self.src_owner.entry((c as u8, o)).or_insert(0) += 1;
                }
            }
            self.tsharps[0] += sc.tsharps as u64;
            self.tsharps[1] += sc.tsharps_armed as u64;
            for &o in &sc.t_owners {
                *self.t_owner.entry(o).or_insert(0) += 1;
            }
        }
        self.n[c][1] += 1;
        self.dwords[0] += rec.len() as u64;
        let mut h = crate::gpu::fx::FxHasher::default();
        h.write_u64(addr);
        h.write_u8(kind);
        h.write_usize(user.len());
        for &u in user {
            h.write_u32(u);
        }
        let key = h.finish();
        let mut h = crate::gpu::fx::FxHasher::default();
        for &w in rec {
            h.write_u32(w);
        }
        let words = h.finish();
        match self.seen.insert(key, (words, flip)) {
            None => self.n[c][2] += 1,
            Some((w, f)) => {
                let slot = match flip.saturating_sub(f) {
                    0 => 3,
                    1 => 5,
                    2 | 3 => 7,
                    _ => 9,
                };
                self.n[c][slot + (w != words) as usize] += 1;
                if w == words {
                    self.dwords[1] += rec.len() as u64;
                }
                if w != words {
                    if let Some(old) = self.prev.get(&key).filter(|o| o.len() == rec.len()) {
                        let parts = self.parts.entry(prog.hash).or_insert_with(|| census_parts(prog));
                        let mut hit = [false; 10];
                        let mut shown = Vec::new();
                        for (i, (&a, &b)) in old.iter().zip(rec).enumerate() {
                            if a != b {
                                let part = parts.get(i).copied().unwrap_or(8) as usize;
                                hit[part] = true;
                                self.diff_dw[c][part] += 1;
                                if shown.len() < 6 {
                                    shown.push(format!("{i} ({}) {a:08x}->{b:08x}", CENSUS_PARTS[part]));
                                }
                            }
                        }
                        for (k, &h) in hit.iter().enumerate() {
                            self.diff[c][k] += h as u64;
                        }
                        if flip >= 2450 && self.examples < 40 {
                            self.examples += 1;
                            crate::info!("native shadow: record census: {} {:016x} at pre-walk flip {flip}, written {} flips before with other words: {}", if kind == 0 { "dispatch" } else { "draw stage" }, prog.hash, flip.saturating_sub(f), shown.join(", "));
                        }
                    }
                }
            }
        }
        self.prev.insert(key, rec.to_vec());
    }

    fn report(&mut self, flip: u64) {
        let f = |n: &[u64; 11]| format!("{} reused as the last, {} written: {} new, the same words / other words written before in the same flip {}/{}, 1 flip back {}/{}, 2-3 back {}/{}, 4 or more back {}/{}", n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7], n[8], n[9], n[10]);
        crate::info!("native shadow: record census at pre-walk flip {flip} (the last 100): dispatches {}; draws' stages {}; record dwords written {}, {} of them in records the same as before; {} keys kept", f(&self.n[0]), f(&self.n[1]), self.dwords[0], self.dwords[1], self.seen.len());
        let d = |c: usize| (0..10).filter(|&k| self.diff[c][k] > 0).map(|k| format!("{} {} ({} dwords)", CENSUS_PARTS[k], self.diff[c][k], self.diff_dw[c][k])).collect::<Vec<_>>().join(", ");
        crate::info!("native shadow: record census at pre-walk flip {flip}: the records unlike their key's last, by the parts that differed: dispatches [{}]; draws' stages [{}]", d(0), d(1));
        if rec_sources_on() {
            let names = crate::engine::names();
            let name = |o: u8| names.get(&o).cloned().unwrap_or_else(|| if o == 0 { "none".to_string() } else { format!("owner {o}") });
            let cls = |c: usize| {
                ["new keys", "the same words", "other words"].iter().enumerate().map(|(k, w)| format!("{w} {} ({} all on armed pages, {} reading none)", self.src[c][k][0], self.src[c][k][1], self.src[c][k][2])).collect::<Vec<_>>().join(", ")
            };
            let own = |c: u8| {
                let mut v: Vec<(u8, u64)> = self.src_owner.iter().filter(|((k, _), _)| *k == c).map(|((_, o), n)| (*o, *n)).collect();
                v.sort_by_key(|x| std::cmp::Reverse(x.1));
                v.iter().take(8).map(|(o, n)| format!("{} {n}", name(*o))).collect::<Vec<_>>().join(", ")
            };
            let mut t: Vec<(u8, u64)> = self.t_owner.iter().map(|(o, n)| (*o, *n)).collect();
            t.sort_by_key(|x| std::cmp::Reverse(x.1));
            let t = t.iter().take(8).map(|(o, n)| format!("{} {n}", name(*o))).collect::<Vec<_>>().join(", ");
            crate::info!("native shadow: record census at pre-walk flip {flip}: the records written by their guest reads' arming: dispatches [{}]; draws' stages [{}]; the same words' records with unarmed reads, by owner: dispatches [{}], draws' stages [{}]; T#s read {}, {} on armed pages, the others by owner [{t}]", cls(0), cls(1), own(0), own(1), self.tsharps[0], self.tsharps[1]);
            self.src = Default::default();
            self.src_owner.clear();
            self.tsharps = [0; 2];
            self.t_owner.clear();
        }
        self.n = Default::default();
        self.dwords = [0; 2];
        self.diff = Default::default();
        self.diff_dw = Default::default();
        // (Keys not written for 16 flips forgotten.)
        self.seen.retain(|_, v| v.1 + 16 > flip);
        let seen = &self.seen;
        self.prev.retain(|k, _| seen.contains_key(k));
    }
}

/// `DS_NATIVE_PREWALK_SPLIT=0`: one pre-walk thread finds a submission's written ranges and writes
/// its records ahead, as before 2026-11-30 ~16:45. Otherwise two: the ranges on one thread
/// (`native-preranges`), the records on the other. The title's ~6,300 reads of GPU results a heavy
/// flip each waited until every submission handed over was pre-walked, records included (~31 ms
/// of the pre-walk's thread a flip, run -152148), though they need only the ranges.
fn prewalk_split() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| pre_records() != 0 && std::env::var("DS_NATIVE_PREWALK_SPLIT").ok().as_deref() != Some("0"))
}

/// `DS_NATIVE_PRE_DELAY_US=<n>` (a diagnosis, off by default): the records' pre-walk begins each
/// submission no sooner than n microseconds after the title handed it over, so the records and
/// the walk read guest memory that much later (the fog fault's timing, NATIVE.md).
fn pre_delay_ns() -> u64 {
    static D: OnceLock<u64> = OnceLock::new();
    *D.get_or_init(|| {
        let us = std::env::var("DS_NATIVE_PRE_DELAY_US").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
        if us > 0 {
            crate::info!("native shadow: the records' pre-walk begins each submission {us} us after its hand-over at the soonest (DS_NATIVE_PRE_DELAY_US, a diagnosis)");
        }
        us * 1000
    })
}

/// `native set preslab 0|1` (A/B; NATIVE-DESIGN.md 10 step 4, the front's allocator): the
/// pre-walk's blocks (each command's stages and user words, its plan's lists, the chunks) from its
/// slabs (`recslab`), as the records' workers' records: the walk frees them, one atomic decrement
/// each. On by default since 2026-12-10 with the walk's (`exec::AB_WALK_SLAB`: together +2.3%).
/// `DS_NATIVE_PRE_SLAB=0` off.
pub(super) static AB_PRE_SLAB: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

fn pre_slab_on() -> bool {
    ::native::exec::ab(&AB_PRE_SLAB, || std::env::var("DS_NATIVE_PRE_SLAB").ok().as_deref() != Some("0"))
}

fn prewalk_thread(rx: std::sync::mpsc::Receiver<(u32, Vec<(u64, u32)>, u64)>, ranges: bool, records: bool) {
    use std::sync::atomic::Ordering;
    crate::thread::pin_native();
    if records {
        PREWALK_TID.store(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }, Ordering::Relaxed);
    }
    let mut ps = PreState { ranges, records, list_on: records && walk_list_on(), ..Default::default() };
    if records && rec_census_on() {
        ps.census = Some(Box::default());
        crate::info!("native shadow: the records' census on (DS_NATIVE_REC_CENSUS)");
    }
    if ps.list_on {
        crate::info!("native shadow: alone mode: the records' pre-walk hands the walk each submission's decoded commands (DS_NATIVE_WALK_LIST)");
        if rec_thread_on() {
            ps.rec_thread = true;
            ps.census = None;
            std::thread::Builder::new().name("native-records".into()).spawn(|| rec_thread(0)).expect("the native records' thread");
            // (The second worker, idle unless `rec_par_on`; none with the records' censuses.)
            if !rec_census_on() && !rec_wait_on() {
                std::thread::Builder::new().name("native-records2".into()).spawn(|| rec_thread(1)).expect("the native records' second thread");
                crate::info!("native shadow: the records written by {} (DS_NATIVE_REC_PAR=0: one; `native set recpar 0|1` live)", if rec_par_on() { "two workers" } else { "one worker, the second idle" });
            }
            crate::info!("native shadow: the records' pre-walk decodes and lists, its records written in order on a thread of their own (DS_NATIVE_REC_THREAD)");
        }
    }
    while let Ok((q, b, hand)) = rx.recv() {
        let _slab = pre_slab_on().then(|| crate::recslab::Scope::enter_as(2));
        let delay = if records { pre_delay_ns() } else { 0 };
        if delay > 0 {
            let (due, now) = (hand + delay, hand_clock_ns());
            if now < due {
                std::thread::sleep(std::time::Duration::from_nanos(due - now));
            }
        }
        let t = super::exec::Tick::now();
        let mut sub = PreSub { ranges: Vec::new(), unknown: false };
        if ps.records && pre_records() != 0 {
            ps.cmd_idx = 0;
            ps.last = Default::default();
            ps.run = Default::default();
            // (Records of submissions walked already, left by commands the walk did not take.)
            let walked = WALKED.load(Ordering::Acquire);
            let _p = crate::recslab::Pause::new();
            let mut g = PRE_RECS.lock();
            if g.first_key_value().is_some_and(|(k, _)| k.0 < walked) {
                let keep = g.split_off(&(walked, 0, 0));
                *g = keep;
            }
            drop(g);
            PRE_POS.store(ps.seq << 24, Ordering::Release);
        }
        for &(addr, dwords) in &b {
            pre_walk(&mut ps, q, addr, dwords, 0, &mut sub);
        }
        let v = &mut sub.ranges;
        v.sort_unstable();
        if !v.is_empty() {
            let mut j = 0;
            for i in 1..v.len() {
                if v[i].0 <= v[j].1 {
                    v[j].1 = v[j].1.max(v[i].1);
                } else {
                    j += 1;
                    v[j] = v[i];
                }
            }
            v.truncate(j + 1);
        }
        if ps.list_on {
            pre_send(&mut ps, true);
        }
        let seq = ps.seq;
        ps.seq += 1;
        if ps.records && pre_records() != 0 {
            PRE_POS.store(ps.seq << 24, Ordering::Release);
        }
        // (The records' thread of a split pre-walk: its ranges are the other thread's.)
        if !ps.ranges {
            PRE_STATS[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
            continue;
        }
        // (The blocks the title's reads watch noted for the lock-free read check, before the
        // `PREWALKED` store publishes them, `exec::Track::raise`.)
        super::exec::fast_note_prewalk(&sub.ranges, sub.unknown, seq);
        {
            let mut g = PRE_SUBS.lock();
            let walked = WALKED.load(Ordering::Acquire);
            while g.first_key_value().is_some_and(|(&k, _)| k < walked) {
                g.pop_first();
            }
            g.insert(seq, sub);
        }
        PREWALKED.store(seq + 1, Ordering::Release);
        progress_notify();
        PRE_STATS[4].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// `exec::AB_SKIP_PROGS`'s programs: `DS_NATIVE_SKIP_PROGS=<hash>+<hash>` (a draw by its vertex
/// or its pixel stage's: every draw of that program), by default the shadow pass's item draws and
/// their culls (NATIVE-DESIGN.md 10).
fn skip_prog(st: &PreStage) -> bool {
    if super::exec::AB_SKIP_PROGS.load(std::sync::atomic::Ordering::Relaxed) != 1 {
        return false;
    }
    static SET: OnceLock<Vec<u64>> = OnceLock::new();
    let set = SET.get_or_init(|| {
        let v = std::env::var("DS_NATIVE_SKIP_PROGS").unwrap_or_else(|_| "9c5f1fe2d67ef309+70a0b2657f6ae89e+6543924b2d9b7f72".into());
        v.split('+').filter_map(|h| u64::from_str_radix(h.trim(), 16).ok()).collect()
    });
    let hash = match st {
        PreStage::Done { prog, .. } | PreStage::Todo { prog, .. } => prog.hash,
        _ => return false,
    };
    let hit = set.contains(&hash);
    if hit {
        SKIPPED.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    hit
}

/// The commands `skip_prog` dropped.
pub(super) static SKIPPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `walk`'s register state and command buffers without its records and ops: each command's written
/// ranges into `sub`.
fn pre_walk(ps: &mut PreState, queue: u32, addr: u64, dwords: u32, depth: u32, sub: &mut PreSub) {
    let (mut addr, mut dwords) = (addr, dwords);
    // (A queue's state lives as long as the queue: never in a slab, `recslab`.)
    let (mut regs, mut ds) = ps.queues.remove(&queue).unwrap_or_else(|| {
        let _p = crate::recslab::Pause::new();
        Default::default()
    });
    let mut chains = 0u32;
    loop {
        if depth > 4 || addr == 0 || dwords == 0 || !crate::gpu::cp::guest_readable(addr, 4 * dwords as u64) {
            break;
        }
        let words: &[u32] = unsafe { std::slice::from_raw_parts(addr as *const u32, dwords as usize) };
        let mut next: Option<(u64, u32)> = None;
        // (The walk's list: the dword a COND_EXEC's packets end before, as `walk` keeps it.)
        let mut cond_end: Option<usize> = None;
        for p in Walk::new(words) {
            let Ok(p) = p else { break };
            if ps.list_on && cond_end.is_some_and(|e| p.at >= e) {
                cond_end = None;
                ps.list.push(PreCmd::Cond(None));
            }
            if super::cmdcheck::on() && ps.list_on && p.payload.len() == 2 && matches!(p.op, 0x69 | 0x76 | 0x79) {
                super::cmdcheck::packet(addr + 4 * p.at as u64, [words[p.at], p.payload[0], p.payload[1]], queue, p.at, words.len());
            }
            let cmd = pm4::apply(&p, &mut regs, &mut ds, &mut |a, out| Guest.read(a, out)).unwrap_or(None);
            match cmd {
                Some(c @ (Command::Dispatch { .. } | Command::DispatchIndirect { .. })) => {
                    let idx = ps.cmd_idx;
                    ps.cmd_idx += 1;
                    if ps.list_on {
                        let stage = pre_stage_list(ps, &regs, 0);
                        if skip_prog(&stage) {
                            pre_done(ps, idx);
                            continue;
                        }
                        let (groups, initiator) = match c {
                            Command::Dispatch { groups, initiator } => (::native::exec::Groups::Direct(groups), initiator),
                            Command::DispatchIndirect { addr, initiator } => {
                                // (Arguments outside guest memory: the queue's SET_BASE bases named,
                                // so the next one shows whether the base was never set (the offset
                                // alone) or the packet's address word lost its high half: W7's
                                // 0x817b000 and 0x4008ecff20 beside the guest's 0x10xxxxxxxx.)
                                if !crate::gpu::cp::guest_readable(addr, 4) {
                                    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                                    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
                                        crate::warn!("native shadow: queue {queue:#x}'s indirect dispatch reads its arguments at {addr:#x}, outside guest memory: the queue's SET_BASE bases {:x?}, its packet (op {:#x}, compute {}) words {:x?}", ds.bases, p.op, p.compute, p.payload);
                                    }
                                }
                                (::native::exec::Groups::Indirect(addr), initiator)
                            }
                            _ => unreachable!(),
                        };
                        let local = dispatch_local(&regs);
                        if !super::exec::group_ok(local) {
                            group_note(&regs, None, local, "pre-walk");
                        }
                        // (A shape the title made no object in for its code: a misread of the
                        // group registers, refused before any pipeline is made for it,
                        // `exec::shape_made`.)
                        let code = (regs.get(Space::Sh, 0x20C) as u64) << 8 | (regs.get(Space::Sh, 0x20D) as u64 & 0xFF) << 40;
                        let rsrc2 = regs.get(Space::Sh, 0x213);
                        if !ps.shapes.contains(&(code, local, rsrc2)) {
                            if super::exec::shape_made(code, local, rsrc2) {
                                let _p = crate::recslab::Pause::new();
                                ps.shapes.insert((code, local, rsrc2));
                            } else {
                                shape_note(&regs, code, local, rsrc2);
                                pre_done(ps, idx);
                                continue;
                            }
                        }
                        ps.list.push(PreCmd::Dispatch { stage, groups, initiator, local, rsrc2: (regs.get(Space::Sh, 0x212), rsrc2) });
                        if ps.list.len() >= PRE_CHUNK {
                            pre_send(ps, false);
                        }
                    } else {
                        pre_stage(ps, &regs, 0, sub, idx);
                    }
                    pre_done(ps, idx);
                }
                Some(c @ (Command::Draw { .. } | Command::DrawIndirect { .. })) => {
                    let idx = ps.cmd_idx;
                    ps.cmd_idx += 1;
                    if ps.list_on {
                        let stages = vec![pre_stage_list(ps, &regs, 2), pre_stage_list(ps, &regs, 1)];
                        if skip_prog(&stages[0]) || skip_prog(&stages[1]) {
                            pre_done(ps, idx);
                            continue;
                        }
                        if stages.iter().any(|s| matches!(s, PreStage::Raw { .. })) {
                            let copy = Box::new(Regs { sh: regs.sh.clone(), ctx: regs.ctx.clone(), uconfig: regs.uconfig.clone(), id: regs.id, ctx_ver: regs.ctx_ver, group_src: regs.group_src });
                            ps.list.push(PreCmd::DrawRaw { stages, regs: copy, ds, cmd: c });
                        } else {
                            // (The plan as `exec::Front::draw_end` makes it: the pixel stage's exports and
                            // whether a stage writes memory.)
                            let ps_mrt = stages.iter().find_map(|s| match s {
                                PreStage::Done { kind: 1, prog, .. } | PreStage::Todo { kind: 1, prog, .. } => Some(prog.mrt),
                                _ => None,
                            });
                            let writes = stages.iter().any(|s| matches!(s, PreStage::Done { prog, .. } | PreStage::Todo { prog, .. } if prog.writes));
                            let planned = if super::draws::on() { pre_plan(ps, &regs, &ds, &c, ps_mrt, writes) } else { Err("draws off") };
                            ps.list.push(PreCmd::Draw { stages, planned });
                        if ps.list.len() >= PRE_CHUNK {
                            pre_send(ps, false);
                        }
                        }
                    } else {
                        pre_stage(ps, &regs, 2, sub, idx);
                        pre_stage(ps, &regs, 1, sub, idx);
                    }
                    pre_done(ps, idx);
                }
                Some(Command::Effect { op, payload }) if ps.list_on => {
                    if op == pm4::op::COND_EXEC && payload.len() >= 4 {
                        let a = payload[0] as u64 | ((payload[1] as u64) << 32);
                        cond_end = Some(p.at + 1 + payload.len() + (payload[3] & 0x3FFF) as usize);
                        ps.list.push(PreCmd::Cond(Some(a)));
                    } else {
                        ps.list.push(PreCmd::Effect { op, payload });
                    }
                }
                Some(Command::Private { op: 1, args }) => {
                    ps.flips += 1;
                    if ps.flips % 100 == 0 {
                        if let Some(c) = ps.census.as_mut() {
                            c.report(ps.flips);
                        }
                    }
                    if ps.flips % 1000 == 0 && ps.plan_stats[0] + ps.plan_stats[1] > 0 {
                        let [kept, made, unlike] = ps.plan_stats;
                        crate::info!("native shadow: draw states at pre-walk flip {}: {kept} kept from the draw before, {made} made ({:.1}% kept){} (DS_NATIVE_PLAN_KEEP)", ps.flips, 100.0 * kept as f64 / (kept + made) as f64, if plan_keep() == 2 { format!(", {unlike} kept ones unlike one made again") } else { String::new() });
                    }
                    if ps.list_on {
                        ps.list.push(PreCmd::Flip { args, at: addr + 4 * p.at as u64, stamps: [0; 2] });
                        ps.flip_listed = true;
                    }
                }
                Some(Command::Private { op: 10, args }) if ps.list_on && super::exec::alone() => ps.list.push(PreCmd::Lod(args)),
                Some(Command::Private { op: 2, args }) if ps.list_on && super::exec::alone() && args.len() >= 2 => ps.list.push(PreCmd::SafeWait(args[0] as i32, args[1] as i32)),
                Some(Command::Call { addr: a, dwords: n, chain: true }) => {
                    next = Some((a, n));
                    break;
                }
                Some(Command::Call { addr: a, dwords: n, chain: false }) => {
                    ps.queues.insert(queue, (std::mem::take(&mut regs), ds));
                    pre_walk(ps, queue, a, n, depth + 1, sub);
                    let (r, d) = ps.queues.remove(&queue).unwrap_or_default();
                    regs = r;
                    ds = d;
                }
                // (The Agc branch as the walk takes it, `branch_pick`.)
                Some(Command::Private { op: 8, args }) => {
                    if let Some((a, n)) = branch_pick(&args) {
                        ps.queues.insert(queue, (std::mem::take(&mut regs), ds));
                        pre_walk(ps, queue, a, n, depth + 1, sub);
                        let (r, d) = ps.queues.remove(&queue).unwrap_or_default();
                        regs = r;
                        ds = d;
                    }
                }
                Some(Command::ClearState) => clear_context(&mut regs),
                Some(Command::Private { op: 12, args }) => {
                    // (The context stacks and what they hold become the queue's: on the heap.)
                    let _p = crate::recslab::Pause::new();
                    let stack = ps.ctx_stacks.entry(queue).or_default();
                    match args.first().copied() {
                        Some(0) => clear_context(&mut regs),
                        Some(1) => stack.push(regs.ctx.clone()),
                        Some(2) => {
                            if let Some(c) = stack.pop() {
                                regs.ctx = c;
                                regs.ctx_changed();
                            }
                        }
                        Some(3) => {
                            stack.push(regs.ctx.clone());
                            clear_context(&mut regs);
                        }
                        _ => {}
                    }
                }
                Some(Command::Effect { op, payload }) if ps.ranges => pre_effect(op, &payload, sub),
                _ => {}
            }
        }
        if ps.list_on && cond_end.is_some() {
            ps.list.push(PreCmd::Cond(None));
        }
        match next {
            Some((a, n)) if chains < 65536 => {
                chains += 1;
                addr = a;
                dwords = n;
            }
            _ => break,
        }
    }
    ps.queues.insert(queue, (regs, ds));
}

/// The pre-walk past command `idx` of its submission (`pre_records`).
fn pre_done(ps: &PreState, idx: u32) {
    if ps.records && pre_records() != 0 {
        PRE_POS.store((ps.seq << 24) | (idx as u64 + 1), std::sync::atomic::Ordering::Release);
    }
}

/// The record of a stage, written ahead for the walk (`pre_records`): the last one of its kind in
/// this submission again for the same program and user words (as the walk reuses them).
fn pre_record(ps: &mut PreState, prog: &'static Prog, w: &'static Writer<'static>, kind: u8, addr: u64, user: &[u32], idx: u32) {
    // (The walk already past this submission: no use.)
    if CUR_SEQ.load(std::sync::atomic::Ordering::Acquire) > ps.seq {
        return;
    }
    if let Ok(rec) = pre_record_rec(ps, prog, w, kind, addr, user.to_vec()) {
        PRE_RECS.lock().insert((ps.seq, idx, kind), rec);
    }
}

/// A stage's record written by the pre-walk (the last one of its kind again when its program and
/// user words are the same); the user words back when the writer failed (the walk writes it and
/// meets the error).
/// Item runs, on by default (`DS_NATIVE_ITEM_RUNS=0` off; `check`: each member also written whole and
/// compared, the whole record taken where they differ): consecutive dispatches of one program written as members of their
/// run's first record (`Writer::member`: its user words, and what they reach apart from the first's
/// read again), the walk and the executor taking only what is a member's own
/// (`exec::Front::dispatch_member`, `exec::Run::dispatch_member`). Core system 3's per-item work
/// (NATIVE-DESIGN.md 8 (3)): the culls' runs share their pass's and sampler's blocks and mostly
/// their meshes' (NATIVE-FINDINGS.md 2026-12-03 night, the item census). On: the level load +6.4%,
/// the turn +3.9%, the executor ~1.8 ms a flip lighter at the level load (NATIVE-FINDINGS.md
/// 2026-12-03 night, the members' A/B).
pub(super) fn item_runs() -> u8 {
    static M: OnceLock<u8> = OnceLock::new();
    *M.get_or_init(|| match std::env::var("DS_NATIVE_ITEM_RUNS").ok().as_deref() {
        Some("0") => 0,
        Some("check") => 2,
        _ => 1,
    })
}

/// Item runs' dispatch members with a written buffer of their own (on; `DS_NATIVE_ITEM_RUNS_WRITTEN=0`
/// off): the culls whose dispatches each write a buffer of their own (~900 a flip at the level load
/// were no members for it, NATIVE-FINDINGS.md 2026-12-03 night). The records' thread reads the
/// written buffer's descriptor again as a read-only one's; the walk takes its range as written and
/// notes its write-backs, clears and fills, the executor its stores, as for any dispatch. (Taken out
/// on 2026-12-03 for the fault family it brought in 3 of 6 boots; on by default since 2026-12-04,
/// once that family's cause, the write-backs' ring dropping pages, was fixed: the level load +6%,
/// the turn +1%, 10 of 10 boots right, NATIVE-FINDINGS.md 2026-12-04 early.)
pub(super) fn item_runs_written() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_ITEM_RUNS_WRITTEN").ok().as_deref() != Some("0"))
}

/// The records' thread's item runs (`item_runs`): members made, runs begun (firsts), records no
/// member by `NotMember` (shape, read, written, image, format, unplaced), checked members the same
/// as the whole writer's and unlike it.
pub(super) static ITEM_RUN_REC: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

/// The records' workers' members found pure (`MemberParts::pure`, `exec::item_batch_on`).
pub(super) static ITEM_BATCH_PURE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// `DS_NATIVE_ITEM_RUNS_CENSUS=1` (diagnosis): the item runs' members and the records no member, by
/// program and why (`NotMember`'s six, then members), for the item runs' report.
pub(super) fn item_runs_census() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_ITEM_RUNS_CENSUS").ok().as_deref() == Some("1"))
}

pub(super) static ITEM_RUNS_BY_PROG: Mutex<Option<HashMap<u64, [u64; 7]>>> = Mutex::new(None);

fn item_runs_note(hash: u64, k: usize) {
    if item_runs_census() {
        let _p = crate::recslab::Pause::new();
        ITEM_RUNS_BY_PROG.lock().get_or_insert_with(HashMap::new).entry(hash).or_default()[k] += 1;
    }
}

/// The runs' numbers (`PreRec::run`).
static RUN_IDS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// A run's first record on the records' thread (`item_runs`): its program's address and hash, the
/// record, and its chains' values (`Writer::write_tpl`).
struct RunTpl {
    addr: u64,
    hash: u64,
    first: std::sync::Arc<PreRec>,
    links: Vec<u64>,
}

/// The records' writer's registry (`pre_record_rec`): `IdRegistry`'s, locked only for an image's or
/// a sampler's lookup, so the records' workers write at once (`rec_par_on`); a buffer's place
/// needs no lock (`reg_address`). The images' owners and the program kept here, as
/// `IdRegistry::cmd_owners`, `cur_code` and `cur_prog` hold them for the walk's writes.
struct LazyReg {
    owners: Vec<u8>,
    code: u64,
    prog: u64,
}

impl Registry for LazyReg {
    fn image(&mut self, raw: &[u32; 8], view: View) -> Result<u32, String> {
        let (t, view, base) = image_key(raw, view);
        self.owners.push(crate::engine::owner(base));
        // (The registry's maps live long: not from the records' slabs, `rec_slab_on`.)
        let _p = crate::recslab::Pause::new();
        let mut g = reg();
        g.cur_code = self.code;
        g.cur_prog = self.prog;
        g.image_keyed(raw, &t, view)
    }
    fn sampler(&mut self, s: &[u32; 4], compare: bool) -> Result<u32, String> {
        let _p = crate::recslab::Pause::new();
        reg().sampler_of(s, compare as u8)
    }
    fn sampler_unbiased(&mut self, s: &[u32; 4]) -> Result<u32, String> {
        let _p = crate::recslab::Pause::new();
        reg().sampler_of(s, 2)
    }
    fn address(&mut self, addr: u64, size: u64) -> Option<(u64, u64)> {
        reg_address(addr, size)
    }
    fn zero_page(&self) -> u64 {
        0
    }
}

/// The records' thread's registry for run members (`Writer::member`): buffer addresses as
/// `IdRegistry` gives them; a member's images and samplers are its first's.
struct AddrReg;

impl Registry for AddrReg {
    fn image(&mut self, _raw: &[u32; 8], _view: View) -> Result<u32, String> {
        Err("a run member's images are its first's".to_string())
    }
    fn sampler(&mut self, _s: &[u32; 4], _compare: bool) -> Result<u32, String> {
        Err("a run member's samplers are its first's".to_string())
    }
    fn address(&mut self, addr: u64, size: u64) -> Option<(u64, u64)> {
        reg_address(addr, size)
    }
    fn zero_page(&self) -> u64 {
        0
    }
}

/// This dispatch's record as a member of the run at hand (`item_runs`), or its user words back where
/// it is none (the whole writer's then).
#[allow(clippy::too_many_arguments)]
fn member_rec(ps: &mut PreState, prog: &'static Prog, w: &'static Writer<'static>, k: usize, addr: u64, user: Vec<u32>, n: usize) -> Result<std::sync::Arc<PreRec>, Vec<u32>> {
    use std::sync::atomic::Ordering::Relaxed;
    let Some(t) = ps.run[k].as_ref().filter(|t| t.addr == addr && t.hash == prog.hash) else {
        return Err(user);
    };
    let first = t.first.clone();
    let mut buf = vec![0u32; n];
    let mut srcs = ::native::record::Sources::default();
    let mut parts = ::native::record::MemberParts::default();
    let r = w.member(&user, addr, &mut Guest, &mut AddrReg, (&first.user, &t.links, &first.rec, &first.srcs), &mut buf, &mut srcs, &mut parts, &mut ps.member_vary, k == 0 && item_runs_written());
    let read = match r {
        Ok(read) => read,
        Err(why) => {
            ITEM_RUN_REC[2 + why as usize].fetch_add(1, Relaxed);
            item_runs_note(prog.hash, why as usize);
            return Err(user);
        }
    };
    if item_runs() == 2 {
        let _p = crate::recslab::Pause::new();
        let mut whole = vec![0u32; n];
        let mut ws = ::native::record::Sources::default();
        let owned = {
            let mut g = reg();
            g.cmd_owners.clear();
            g.cur_code = addr;
            g.cur_prog = prog.hash;
            let r = w.write_ex(&user, addr, &mut Guest, &mut *g, &mut whole, Some(&mut ws));
            r.is_ok_and(|o| o.unread == 0 && o.unresolved == 0 && o.unplaced == 0) && g.cmd_owners == first.owners
        };
        let same = owned && whole == buf && ws.ranges == srcs.ranges && ws.loads == srcs.loads && ws.gpu == srcs.gpu && ws.images == srcs.images && ws.formats == srcs.formats && ws.lod_counted == srcs.lod_counted;
        if !same {
            let k = ITEM_RUN_REC[9].fetch_add(1, Relaxed);
            if k < 24 {
                let differ: Vec<String> = whole.iter().zip(&buf).enumerate().filter(|(_, (a, b))| a != b).take(6).map(|(i, (a, b))| format!("@{i} {b:#x} (whole {a:#x})")).collect();
                crate::info!("native shadow: item runs: a member of {:016x} unlike the whole writer's record (taken instead): words [{}], ranges {}, loads {}, GPU loads {}, images {}, formats {}, owners and outcome {}; its own words {:?}, resources {:?}", prog.hash, differ.join(", "), ws.ranges == srcs.ranges, ws.loads == srcs.loads, ws.gpu == srcs.gpu, ws.images == srcs.images, ws.formats == srcs.formats, owned, parts.words, parts.res);
            }
            return Err(user);
        }
        ITEM_RUN_REC[8].fetch_add(1, Relaxed);
    }
    // (`exec::item_batch_on`: a member whose record is its first's but for its user words, its own
    // resources resolved on the GPU, rides in its run's op, `exec::Front::dispatch_member`.)
    if super::exec::item_batch_on() {
        parts.pure = parts.res.iter().all(|&r| w.gpu_resolved(r as usize)) && parts.words.iter().all(|&(a, b)| a == 0 || buf.get(a as usize..b as usize) == first.rec.get(a as usize..b as usize));
        if parts.pure {
            ITEM_BATCH_PURE.fetch_add(1, Relaxed);
        }
    }
    ITEM_RUN_REC[0].fetch_add(1, Relaxed);
    item_runs_note(prog.hash, 6);
    let p = std::sync::Arc::new(PreRec { addr, user, rec: buf, srcs, outcome: Outcome { read, ..first.outcome }, owners: first.owners.clone(), run: first.run, member: Some(Box::new(parts)), walk_taken: Default::default(), runs: Default::default() });
    // (A member's own reads as page runs for the walk, `exec::TakeRuns`.)
    if super::exec::take_runs_on() {
        let _ = p.runs.set(super::exec::take_runs_of(prog, 0, &p));
    }
    Ok(p)
}

fn pre_record_rec(ps: &mut PreState, prog: &'static Prog, w: &'static Writer<'static>, kind: u8, addr: u64, user: Vec<u32>) -> Result<std::sync::Arc<PreRec>, Vec<u32>> {
    if ::native::exec::clear_reads_on() {
        clear_prog(prog.hash);
    }
    let n = w.dwords();
    let k = (kind as usize).min(3);
    if let Some(l) = ps.last[k].as_ref().filter(|l| l.addr == addr && l.user == user && l.rec.len() == n) {
        if let Some(c) = ps.census.as_mut() {
            c.n[(kind != 0) as usize][0] += 1;
        }
        return Ok(l.clone());
    }
    // (A member of the run at hand, `item_runs`; else this record begins a run.)
    let runs = item_runs() > 0 && kind == 0;
    let tm = super::exec::Tick::now();
    let user = if runs {
        match member_rec(ps, prog, w, k, addr, user, n) {
            Ok(p) => {
                ps.last[k] = Some(p.clone());
                super::exec::member_cost(0, tm);
                return Ok(p);
            }
            Err(u) => u,
        }
    } else {
        user
    };
    let mut buf = vec![0u32; n];
    let mut srcs = ::native::record::Sources::default();
    let mut log: Vec<(u64, u64)> = Vec::new();
    let items = !item_census_progs().is_empty();
    let logged = ps.census.is_some() && rec_sources_on() || items && item_census_progs().contains(&prog.hash);
    // (The registry locked only for the record's images and samplers, `LazyReg`.)
    let mut g = LazyReg { owners: Vec::new(), code: addr, prog: prog.hash };
    let r = match (logged, runs) {
        (true, true) => w.write_tpl(&user, addr, &mut Logged(&mut log), &mut g, &mut buf, &mut srcs, &mut ps.tpl_links),
        (true, false) => w.write_ex(&user, addr, &mut Logged(&mut log), &mut g, &mut buf, Some(&mut srcs)),
        (false, true) => w.write_tpl(&user, addr, &mut Guest, &mut g, &mut buf, &mut srcs, &mut ps.tpl_links),
        (false, false) => w.write_ex(&user, addr, &mut Guest, &mut g, &mut buf, Some(&mut srcs)),
    };
    let owners = g.owners;
    let Ok(outcome) = r else {
        ps.last[k] = None;
        if runs {
            ps.run[k] = None;
        }
        return Err(user);
    };
    if items {
        let _p = crate::recslab::Pause::new();
        item_census_note(prog.hash, kind, ps.flips, &user, &log);
    }
    // (A record the walk runs begins a run: one it leaves out, none.)
    let run = if runs && outcome.unread == 0 && outcome.unresolved == 0 && outcome.unplaced == 0 { RUN_IDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) } else { 0 };
    let p = std::sync::Arc::new(PreRec { addr, user, rec: buf, srcs, outcome, owners, run, member: None, walk_taken: Default::default(), runs: Default::default() });
    // (Its reads as page runs for the walk, written here where there is time, `exec::TakeRuns`.)
    if super::exec::take_runs_on() {
        let _ = p.runs.set(super::exec::take_runs_of(prog, kind, &p));
    }
    if runs {
        let old = ps.run[k].take();
        if run != 0 {
            let links = std::mem::replace(&mut ps.tpl_links, old.map(|t| t.links).unwrap_or_default());
            ps.run[k] = Some(RunTpl { addr, hash: prog.hash, first: p.clone(), links });
            ITEM_RUN_REC[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
    if let Some(c) = ps.census.as_mut() {
        let _p = crate::recslab::Pause::new();
        let sc = logged.then(|| src_class(&log, &p.srcs.images));
        c.note(prog, ps.flips, addr, kind, &p.user, &p.rec, sc.as_ref());
    }
    ps.last[k] = Some(p.clone());
    if kind == 0 {
        super::exec::member_cost(1, tm);
    }
    Ok(p)
}

/// A stage of the command at hand for the walk's list (`walk_list_on`).
fn pre_stage_list(ps: &mut PreState, regs: &Regs, kind: u8) -> PreStage {
    let (pgm, rsrc2_reg, user_reg, user_max) = stage_regs(kind);
    let lo = regs.get(Space::Sh, pgm) as u64;
    let hi = regs.get(Space::Sh, pgm + 1) as u64;
    let addr = (lo | ((hi & 0xFF) << 32)) << 8;
    let nuser = user_count(kind, regs.get(Space::Sh, rsrc2_reg));
    let user: Vec<u32> = (0..(nuser as usize).min(user_max).min(32)).map(|k| regs.get(Space::Sh, user_reg + k as u32)).collect();
    let found = PRE_PROGS.read().as_ref().and_then(|m| m.get(&(addr, kind, nuser)).copied());
    match found {
        None => PreStage::Raw { kind, addr, nuser, user },
        Some(None) => PreStage::Missing { kind, addr },
        Some(Some((prog, w))) if ps.rec_thread => PreStage::Todo { kind, prog, w, addr, nuser, user },
        Some(Some((prog, w))) => match pre_record_rec(ps, prog, w, kind, addr, user) {
            Ok(rec) => PreStage::Done { kind, prog, w, addr, rec },
            Err(user) => PreStage::Raw { kind, addr, nuser, user },
        },
    }
}

/// A stage's written buffer ranges, as the walk notes them (`record`, then the executor's front's
/// `exec::wb_filter`); and its record with `pre_records`.
fn pre_stage(ps: &mut PreState, regs: &Regs, kind: u8, sub: &mut PreSub, idx: u32) {
    let (pgm, rsrc2_reg, user_reg, user_max) = stage_regs(kind);
    let lo = regs.get(Space::Sh, pgm) as u64;
    let hi = regs.get(Space::Sh, pgm + 1) as u64;
    let addr = (lo | ((hi & 0xFF) << 32)) << 8;
    let rsrc2 = regs.get(Space::Sh, rsrc2_reg);
    let nuser = user_count(kind, rsrc2);
    let found = PRE_PROGS.read().as_ref().and_then(|m| m.get(&(addr, kind, nuser)).copied());
    let Some(made) = found else {
        sub.unknown = true;
        return;
    };
    let Some((prog, w)) = made else { return };
    // (The ranges' thread: only programs that write memory matter to it.)
    if !ps.records && !prog.writes {
        return;
    }
    let user: Vec<u32> = (0..(nuser as usize).min(user_max)).map(|k| regs.get(Space::Sh, user_reg + k as u32)).collect();
    if ps.records && pre_records() != 0 {
        pre_record(ps, prog, w, kind, addr, &user, idx);
    }
    if !ps.ranges || !prog.writes {
        return;
    }
    let wr: Vec<(u64, u64)> = w.buffer_ranges(&user, addr, &mut Guest).into_iter().filter(|&(r, _, _)| prog.plan.resources.get(r).is_some_and(|x| x.written)).map(|(_, b, n)| (b, n)).collect();
    for (a, n) in super::exec::wb_filter(&wr) {
        sub.ranges.push((a, a + n));
    }
}

/// The CP's writes the walk notes for the title's reads (`exec::Front::effect`: RELEASE_MEM's and
/// WRITE_DATA's data, DMA_DATA's destination, the last whatever its other fields).
fn pre_effect(opc: u32, p: &[u32], sub: &mut PreSub) {
    let w = |k: usize| p.get(k).copied().unwrap_or(0);
    let a64 = |lo: u32, hi: u32| lo as u64 | (hi as u64) << 32;
    match opc {
        pm4::op::RELEASE_MEM | pm4::op::EVENT_WRITE_EOP => {
            let a = a64(w(2) & !3, w(3));
            match (w(1) >> 29) & 7 {
                1 => sub.ranges.push((a, a + 4)),
                2 => sub.ranges.push((a, a + 8)),
                _ => {}
            }
        }
        pm4::op::WRITE_DATA => {
            let c = w(0);
            if matches!((c >> 8) & 0xF, 1 | 2 | 5) && p.len() > 3 {
                let a = a64(w(1), w(2));
                let n = if (c >> 16) & 1 != 0 { 1 } else { p.len() as u64 - 3 };
                sub.ranges.push((a, a + 4 * n));
            }
        }
        pm4::op::DMA_DATA => {
            let bytes = (w(5) & 0x03FF_FFFF) as u64;
            let dst = a64(w(3), w(4));
            if bytes != 0 {
                sub.ranges.push((dst, dst.saturating_add(bytes)));
            }
        }
        _ => {}
    }
}

/// Whether any of the sorted, merged ranges `v` overlaps [a, b).
fn overlaps_sorted(v: &[(u64, u64)], a: u64, b: u64) -> bool {
    let i = v.partition_point(|r| r.1 <= a);
    i < v.len() && v[i].0 < b
}

/// Whether the title's read of `ranges` ((address, bytes)) may go on without waiting for the walk:
/// every submission handed over so far pre-walked (waited for, at most `limit`), and none the walk
/// has not finished writes them or has writes the pre-walk could not work out. None when the
/// pre-walk is off.
pub fn prewalk_clear(ranges: &[(u64, u64)], limit: std::time::Duration) -> Option<bool> {
    use std::sync::atomic::Ordering;
    if prewalk_mode() == 0 {
        return None;
    }
    let target = ENQUEUED.load(Ordering::Acquire);
    if !progress_wait(limit, || PREWALKED.load(Ordering::Acquire) >= target) {
        PRE_STATS[1].fetch_add(1, Ordering::Relaxed);
        return Some(false);
    }
    // (The walk may have passed the target since: later submissions handed over meanwhile.)
    let walked = WALKED.load(Ordering::Acquire).min(target);
    let clear = {
        let g = PRE_SUBS.lock();
        g.range(walked..target).all(|(_, s)| !s.unknown && ranges.iter().all(|&(a, n)| n == 0 || !overlaps_sorted(&s.ranges, a, a.saturating_add(n))))
    };
    PRE_STATS[if clear { 0 } else { 1 }].fetch_add(1, Ordering::Relaxed);
    Some(clear)
}

/// `DS_NATIVE_PREWALK=check`: the ranges the walk notes for the submission it is walking, each
/// looked up in the pre-walk's (`exec::note_writers`).
pub fn prewalk_verify(ranges: &[(u64, u64)], queue: u32) {
    use std::sync::atomic::Ordering;
    if prewalk_mode() != 2 || ranges.is_empty() {
        return;
    }
    let seq = WALKED.load(Ordering::Acquire);
    // (The pre-walk may still be on this submission: waited for, so that every range is checked.)
    let t = Instant::now();
    while PREWALKED.load(Ordering::Acquire) <= seq && t.elapsed() < std::time::Duration::from_millis(200) {
        std::thread::sleep(std::time::Duration::from_micros(20));
    }
    let g = PRE_SUBS.lock();
    let Some(s) = g.get(&seq) else {
        PRE_STATS[3].fetch_add(1, Ordering::Relaxed);
        return;
    };
    if s.unknown {
        return;
    }
    for &(a, n) in ranges {
        if n == 0 {
            continue;
        }
        let b = a.saturating_add(n);
        let i = s.ranges.partition_point(|r| r.1 <= a);
        if i < s.ranges.len() && s.ranges[i].0 <= a && b <= s.ranges[i].1 {
            continue;
        }
        let k = PRE_STATS[2].fetch_add(1, Ordering::Relaxed);
        if k < 12 {
            let near: Vec<String> = s.ranges.iter().skip(i.saturating_sub(2)).take(4).map(|r| format!("[{:#x}, {:#x})", r.0, r.1)).collect();
            crate::warn!("native shadow: the pre-walk did not find a range the walk notes written: [{a:#x}, {b:#x}) of queue {queue:#x}, submission {seq}; its ranges near it: {}", near.join(" "));
        }
    }
}

static WALK_TX: OnceLock<std::sync::mpsc::SyncSender<(u32, Vec<(u64, u32)>, u64, u64)>> = OnceLock::new();

/// When the title handed over the submission being walked (`hand_clock_ns`): a flip's is carried
/// to its commit, which notes the flip's latency through the port (`exec::chain_note`).
pub(crate) static CUR_HAND_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Nanoseconds since the first call (the hand-overs' clock).
pub(crate) fn hand_clock_ns() -> u64 {
    // (The native crate's clock: its submission thread's stamps are on it, `exec::chain_note`.)
    ::native::exec::clock_ns()
}

/// The takes' look clock when the title handed over the submission being walked (`exec::look_clock`):
/// its records' words were all read after it (the pre-walk's as the walk's), so a page the takes
/// copied no later than it holds no CPU write those words miss (`Run::loads_changed`).
pub(crate) static CUR_H: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The queue of the submission the walk thread walks (diagnosis, `exec::slot_walk_read`).
pub(crate) static CUR_WALK_Q: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The walk's thread's id (the guest profiler's `DS_PROFILE_EXEC=1`).
pub static WALK_TID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The records' pre-walk thread's id (the guest profiler's `DS_PROFILE_EXEC=1`): ~20-30 ms a flip at
/// the level load (its "so far" times, run -224027), as much as the walk, which waits for it.
pub static PREWALK_TID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// Submissions handed to the walk's thread, and those it has walked.
static ENQUEUED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// The title's time blocked handing submissions over (the walk `WALK_QUEUE` behind), ns.
pub(crate) static SEND_BLOCKED_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static WALKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the lock-free read check can run (`exec::Track`): the walk on its own thread and the
/// pre-walk on.
pub(super) fn fast_possible() -> bool {
    walk_thread() && prewalk_mode() != 0
}

/// The submissions handed over, read `SeqCst` (`exec::Track::fresh`, after a block's watch bit).
pub(super) fn enqueued_seqcst() -> u64 {
    ENQUEUED.load(std::sync::atomic::Ordering::SeqCst)
}

/// The submissions handed over and then those pre-walked, read in that order: a pre-walked count
/// at least the handed one means every submission handed over before the call is pre-walked.
pub(super) fn handed_prewalked() -> (u64, u64) {
    let handed = ENQUEUED.load(std::sync::atomic::Ordering::SeqCst);
    (handed, PREWALKED.load(std::sync::atomic::Ordering::Acquire))
}

/// The submissions handed to the walk's thread so far (0 where the title's own threads walk
/// them), and the one it walks now (counted from 0): frame generation pairs each of the walk's
/// flips with the title's submit of its frame by them (`framegen::note_submit`).
pub fn handed() -> u64 {
    ENQUEUED.load(std::sync::atomic::Ordering::Acquire)
}

pub fn walking() -> u64 {
    if walk_thread() { CUR_SEQ.load(std::sync::atomic::Ordering::Acquire) } else { 0 }
}

/// Waits until every submission the title made before the call is walked (`walk_thread`), at most
/// `limit`: false when not in time. A read of the title's GPU results waits for the submissions
/// that write them, which the walk notes (`exec::alone_wait_writes`).
pub fn walked_up(limit: std::time::Duration) -> bool {
    use std::sync::atomic::Ordering;
    if !walk_thread() {
        return true;
    }
    let target = ENQUEUED.load(Ordering::Acquire);
    if WALKED.load(Ordering::Acquire) >= target {
        return true;
    }
    let t = Instant::now();
    let ok = progress_wait(limit, || WALKED.load(Ordering::Acquire) >= target);
    WALK_WAITS[0].fetch_add(1, Ordering::Relaxed);
    WALK_WAITS[1].fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
    ok
}

/// Every submission the title made is walked (the walk's ops handed to the executor).
pub(crate) fn all_walked() -> bool {
    use std::sync::atomic::Ordering;
    !walk_thread() || WALKED.load(Ordering::Acquire) >= ENQUEUED.load(Ordering::Acquire)
}

/// The walk's, the pre-walk's and the executor's progress, told to the title's reads of GPU results
/// that wait for it (`progress_wait`). They polled with sleeps of 20-100 us, and a sleep on Windows
/// lasts a timer period or more: ~555 such reads a heavy flip, the title's job threads ~30 ms a
/// frame in those sleeps at section 1 (run -151221).
static PROGRESS: (parking_lot::Mutex<()>, parking_lot::Condvar) = (parking_lot::Mutex::new(()), parking_lot::Condvar::new());

/// After progress (its counters stored first): every waiter looks again. The lock taken first so
/// that a waiter between its look and its wait is not missed.
pub(crate) fn progress_notify() {
    drop(PROGRESS.0.lock());
    PROGRESS.1.notify_all();
}

/// Waits until `cond` holds, at most `limit`: false when not in time (or at shutdown). `cond` may
/// take other locks; the notifiers release theirs before `progress_notify`.
pub(crate) fn progress_wait(limit: std::time::Duration, mut cond: impl FnMut() -> bool) -> bool {
    if cond() {
        return true;
    }
    let deadline = Instant::now() + limit;
    let mut g = PROGRESS.0.lock();
    loop {
        if cond() {
            return true;
        }
        let now = Instant::now();
        if now >= deadline || crate::gpu::shutting_down() {
            return false;
        }
        PROGRESS.1.wait_for(&mut g, (deadline - now).min(std::time::Duration::from_millis(20)));
    }
}

/// The title's reads of GPU results that waited for the walk (`walked_up`), and their microseconds.
pub(crate) static WALK_WAITS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// `native set walkcore 0|1` (A/B, `thread::walk_core`): the walk on a core of its own, on by
/// default where it fits (`thread::walk_core_fits`); `DS_NATIVE_WALK_CORE=0` off, `=1` on.
pub(super) static AB_WALK_CORE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

fn walk_core_on() -> bool {
    ::native::exec::ab(&AB_WALK_CORE, || match std::env::var("DS_NATIVE_WALK_CORE").ok().as_deref() {
        Some("0") => false,
        Some("1") => true,
        _ => crate::thread::walk_core_fits(),
    })
}

pub fn submit(queue: u32, buffers: &[(u64, u32)]) {
    if walk_thread() {
        let tx = WALK_TX.get_or_init(|| {
            let (tx, rx) = std::sync::mpsc::sync_channel::<(u32, Vec<(u64, u32)>, u64, u64)>(WALK_QUEUE);
            std::thread::Builder::new()
                .name("native-walk".into())
                .spawn(move || {
                    WALK_TID.store(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }, std::sync::atomic::Ordering::Relaxed);
                    crate::thread::pin_native();
                    let mut core_on = false;
                    while let Ok((q, b, h, at)) = rx.recv() {
                        // (`native set walkcore`: the walk on a core of its own, applied here.)
                        let want = walk_core_on();
                        if want != core_on {
                            crate::thread::walk_core(want);
                            core_on = want;
                        }
                        CUR_SEQ.store(WALKED.load(std::sync::atomic::Ordering::Acquire), std::sync::atomic::Ordering::Release);
                        CUR_H.store(h, std::sync::atomic::Ordering::Release);
                        CUR_HAND_NS.store(at, std::sync::atomic::Ordering::Release);
                        CUR_WALK_Q.store(q, std::sync::atomic::Ordering::Relaxed);
                        submit_now(q, &b);
                        let walked = WALKED.fetch_add(1, std::sync::atomic::Ordering::Release) + 1;
                        // (The lock-free read check's view of the walk, `exec::Track::walked_to`.)
                        super::exec::fast_note_walked(walked);
                        progress_notify();
                    }
                })
                .expect("the native walk's thread");
            crate::info!("native shadow: alone mode: submissions walked on a thread of their own (at most {WALK_QUEUE} ahead)");
            tx
        });
        // (The pre-walk gets each submission first, in the same order as the walk.)
        let order = SUBMIT_ORDER.lock();
        let h = super::exec::look_clock();
        // (`SeqCst`: a watch's read of the count after its bit, `enqueued_seqcst`, sees every
        // submission handed over before a pre-walk or walk that missed the bit.)
        let n = ENQUEUED.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1;
        if prewalk_mode() != 0 {
            let ptx = PRE_TX.get_or_init(|| {
                let (ptx, prx) = std::sync::mpsc::channel::<(u32, Vec<(u64, u32)>, u64)>();
                let split = prewalk_split();
                std::thread::Builder::new().name("native-prewalk".into()).spawn(move || prewalk_thread(prx, !split, true)).expect("the native pre-walk's thread");
                crate::info!("native shadow: alone mode: each submission pre-walked for its written ranges (DS_NATIVE_PREWALK){}", if split { ", on a thread of their own beside the records' (DS_NATIVE_PREWALK_SPLIT)" } else { "" });
                ptx
            });
            if prewalk_split() {
                let rtx = PRE_RANGES_TX.get_or_init(|| {
                    let (rtx, rrx) = std::sync::mpsc::channel::<(u32, Vec<(u64, u32)>, u64)>();
                    std::thread::Builder::new().name("native-preranges".into()).spawn(move || prewalk_thread(rrx, true, false)).expect("the native pre-walk's ranges thread");
                    rtx
                });
                let _ = rtx.send((queue, buffers.to_vec(), hand_clock_ns()));
            }
            let _ = ptx.send((queue, buffers.to_vec(), hand_clock_ns()));
        }
        let t = Instant::now();
        let hand_ns = hand_clock_ns();
        let _ = tx.send((queue, buffers.to_vec(), h, hand_ns));
        drop(order);
        let blocked = t.elapsed();
        SEND_BLOCKED_NS.fetch_add(blocked.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        // (The timeline's flips: the title's side, its hand-over and the walk's backlog then.)
        if TIMELINE_ON.load(std::sync::atomic::Ordering::Relaxed) {
            let dwords: u64 = buffers.iter().map(|b| b.1 as u64).sum();
            crate::info!("native shadow: submit timeline: the title hands over queue {queue:#x} ({dwords} dwords) at {} us, {} submissions not yet walked, blocked {:.2} ms; thread {}", hand_ns / 1000, n.saturating_sub(WALKED.load(std::sync::atomic::Ordering::Acquire)), blocked.as_secs_f64() * 1e3, crate::log::thread_name());
        }
        return;
    }
    CUR_H.store(super::exec::look_clock(), std::sync::atomic::Ordering::Release);
    CUR_HAND_NS.store(hand_clock_ns(), std::sync::atomic::Ordering::Release);
    submit_now(queue, buffers);
}

fn submit_now(queue: u32, buffers: &[(u64, u32)]) {
    let t_in = std::time::Instant::now();
    // (The timeline's lines: the walk's waits for the records' chunks within this submission.)
    let lw0 = LIST_WAITS[1].load(std::sync::atomic::Ordering::Relaxed);
    let mut g = STATE.lock();
    SUBMIT_LOCK_NS.fetch_add(t_in.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    let flip = g.as_ref().and_then(|s| s.exec.as_ref()).map_or(0, |f| f.title_flips());
    submit_locked(&mut g, queue, buffers);
    drop(g);
    SUBMIT_NS.fetch_add(t_in.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    SUBMIT_N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if TIMELINE_REQ.swap(false, std::sync::atomic::Ordering::Relaxed) {
        TIMELINE_AT.store(flip + 1, std::sync::atomic::Ordering::Relaxed);
        crate::info!("native shadow: submit timeline asked for: from the title's flip {} for {} flips", flip + 1, TIMELINE_LEN.load(std::sync::atomic::Ordering::Relaxed));
    }
    let tf = timeline_flip();
    let tl = TIMELINE_LEN.load(std::sync::atomic::Ordering::Relaxed);
    TIMELINE_ON.store(tf != 0 && flip >= tf && flip < tf + tl, std::sync::atomic::Ordering::Relaxed);
    // (The GPU's spans by submission kept three flips longer, for the last ones to retire, then
    // logged at once, so that their lines cost the stages nothing within the timeline.)
    ::native::exec::TL_GPU.store(tf != 0 && flip >= tf && flip < tf + tl + 3, std::sync::atomic::Ordering::Relaxed);
    if tf != 0 && flip == tf + tl + 3 {
        static DUMPED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if DUMPED.swap(tf, std::sync::atomic::Ordering::Relaxed) != tf {
            let spans = ::native::exec::take_gpu_spans();
            crate::info!("native shadow: submit timeline: the GPU's spans by submission, {} of them (the GPU's clock in ns), the executor's clock {} ns at the log's {:.3} ms", spans.len(), ::native::exec::clock_ns(), crate::log::elapsed_ms());
            for (v, a, b, sub) in spans {
                crate::info!("native shadow: submit timeline: the GPU ran value {v} from {a} to {b}, submitted at {sub}");
            }
            { let sw: Vec<u64> = ::native::exec::SAT_WAITS.iter().map(|a| a.load(std::sync::atomic::Ordering::Relaxed)).collect(); crate::info!("native shadow: submit timeline: the submissions' waits so far: {} left out as passed, {} taken on the host ({:.1} ms, the longest {:.2} ms), {} kept for the GPU", sw[0], sw[1], sw[3] as f64 / 1e6, sw[4] as f64 / 1e6, sw[2]); }
            let (subs, binds) = ::native::exec::take_gpu_subs();
            for (v, w) in subs.iter().filter(|e| !e.1.is_empty()) {
                crate::info!("native shadow: submit timeline: value {v} waited for {w:?}");
            }
            for (bv, a, b, n) in binds {
                crate::info!("native shadow: submit timeline: a sparse bind to value {bv} from {a} to {b}: the mirror's pages {} bound, {} unbound, the written-bit map's {}, textures' parts {}, tails {}", n[0], n[1], n[2], n[3], n[4]);
            }
        }
    }
    if tf != 0 && flip >= tf && flip < tf + tl {
        static T0: parking_lot::Mutex<Option<(std::time::Instant, std::time::Instant)>> = parking_lot::Mutex::new(None);
        let mut t = T0.lock();
        let (first, last_end) = *t.get_or_insert((t_in, t_in));
        let dwords: u64 = buffers.iter().map(|b| b.1 as u64).sum();
        crate::info!("native shadow: submit timeline: flip {flip}: at {:.2} ms ({:.2} after the last one ended), walked {:.2} ms (waiting for the records' chunks {:.2}); queue {queue:#x}, {} buffers, {dwords} dwords; thread {}", (t_in - first).as_secs_f64() * 1e3, t_in.saturating_duration_since(last_end).as_secs_f64() * 1e3, t_in.elapsed().as_secs_f64() * 1e3, LIST_WAITS[1].load(std::sync::atomic::Ordering::Relaxed).saturating_sub(lw0) as f64 / 1e6, buffers.len(), crate::log::thread_name());
        t.as_mut().unwrap().1 = std::time::Instant::now();
    }
}

fn submit_locked(g: &mut Option<State>, queue: u32, buffers: &[(u64, u32)]) {
    let st = g.get_or_insert_with(|| {
        crate::info!("native shadow: on (the native front end walks every submission beside the translated one, executes nothing; status every {} flips)", every());
        State::default()
    });
    if super::exec::on() {
        let f = st.exec.get_or_insert_with(super::exec::Front::new);
        f.begin(queue);
        f.set_load_h(CUR_H.load(std::sync::atomic::Ordering::Acquire));
    }
    for l in st.last_rec.iter_mut().flatten() {
        l.valid = false;
    }
    st.cmd_idx = 0;
    if walk_list_on() {
        let seq = CUR_SEQ.load(std::sync::atomic::Ordering::Acquire);
        let rx = pre_chunks().1.lock();
        loop {
            let t = Instant::now();
            let Some((s, chunk, last)) = next_chunk(&rx) else { break };
            let waited = t.elapsed().saturating_sub(std::time::Duration::from_nanos(take_walk_wrote_ns()));
            if waited > std::time::Duration::from_micros(20) {
                LIST_WAITS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                LIST_WAITS[1].fetch_add(waited.as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            if s != seq {
                static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
                    crate::error!("native shadow: the pre-walk's commands of submission {s} met the walk at submission {seq}");
                }
            }
            walk_list(st, queue, chunk);
            if last {
                break;
            }
        }
    } else {
        for &(addr, dwords) in buffers {
            walk(st, queue, addr, dwords, 0);
        }
    }
    if let Some(f) = st.exec.as_mut() {
        f.end();
        // (The checked frame's flip walked: its held submissions made again as memory holds
        // them now, then sent.)
        if f.release_due() {
            let mut g = reg();
            f.rewrite_held(|w, user, code, rec| {
                g.cmd_owners.clear();
                g.cur_code = code;
                g.cur_prog = 0;
                w.write(user, code, &mut Guest, &mut *g, rec).is_ok()
            });
            let views = std::mem::take(&mut g.new_views);
            let samplers = std::mem::take(&mut g.new_samplers);
            drop(g);
            // (Sent at the check, once main is idle and every wait's snapshot is taken.)
            f.keep_views(views, samplers);
        }
    }
}
