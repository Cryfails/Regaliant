//! `DS_HEAP_PROBE=<heap object address, hex>` (research only; off unless the variable is set): evidence for the title's guest
//! heap crash at eboot+0x802aff and eboot+0x80315f.
//!
//! What the title's heap code does (read from the guest instructions, `objdump` of the image's text; no source of the game is held):
//! a heap object `H` (the crash's `rbx` or `r12`) keeps a size-sorted free tree whose root pointer is at `H+0x88` and whose empty
//! marker is the address `H+0x88` itself. A node is the user pointer of a free block (block start + 0x10): `[node+0]` and `[node+8]`
//! are the two children (index 0 when the size searched is below the node's size, 1 otherwise), `[node+0x10]` and `[node+0x18]` the
//! links of equal-size blocks, `[node-8]` the block's size and flags (size is `& !7`). The function at 0x802f90 is the title's free
//! (`rdi` = heap, `rsi` = user pointer): it puts the freed block into this tree, whose links then live in the first bytes of the
//! freed block's user data. The two crash sites are the same walk (`r9 = [r9-8]` with `r9` the child link just read), one in the
//! allocator (0x802610, heap in `r12`) and one in the free path (heap in `rbx`); `rdx` holds the size searched and `rcx = r9` the
//! node whose header could not be read.
//!
//! What the probe does when the variable is set:
//!  - installs one inline hook (`patch::Patcher::hook`, the facility `DS_TEXT_HOOK` uses) at the free function's entry, which stores
//!    `{tsc, user pointer, size, thread}` into a ring of the last 1 Mi frees of heap `H` (other heaps return after one compare);
//!  - records every GPU write the live engine puts on its write table (shader write, CP copy, CP fill) and every CP word (labels,
//!    WRITE_DATA) as `{tsc, guest range, queue, kind, batch}` into a ring of the last 1 Mi;
//!  - at a fatal access violation at one of the two sites, appends to the crash report: the free tree walked from `H+0x88` by the
//!    size searched (every node visited, and the parent whose child link is bad, with 64 bytes around it, its host page and its
//!    guest mapping), whether a live window (GPU import) covers the bad parent block and the bad link value, the newest GPU writes
//!    that touched the block, and the newest frees of it, each with its age before the fault.
//!
//! Cost. Off: nothing is hooked; the GPU-write sites read one relaxed flag per recorded write (a write the engine records, never
//! per frame work of its own); the fault path reads it once. On: every call of the guest's free function pays the hook trampoline
//! (the register file and SSE state saved and restored, as for any `DS_TEXT_HOOK` site) and one compare; a free of heap `H` adds one
//! atomic add, one `rdtsc`, four stores. Each recorded GPU write adds the same. The rings are 64 MiB of memory in all, taken when
//! the switch is on. A research switch for a boot that is judged for the crash, not for speed.

use std::fmt::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// The title's free function (`rdi` heap, `rsi` user pointer), an eboot offset; a function entry whose first six bytes (`push rbp;
/// mov rbp,rsp; push r15`) the patcher can displace.
const FREE_FN: u64 = 0x802f90;
/// The two fault sites: the allocator's and the free path's tree walk.
const SITE_ALLOC: u64 = 0x802aff;
const SITE_FREE: u64 = 0x80315f;
/// The free tree: root pointer offset in the heap object.
const ROOT: u64 = 0x88;
const RING: usize = 1 << 20;
/// Most nodes the walk visits (a cycle in the tree ends it).
const WALK_MAX: usize = 256;

/// The GPU write kinds of `gpu_write`.
pub const KIND_SHADER: u8 = 0;
pub const KIND_COPY: u8 = 1;
pub const KIND_FILL: u8 = 2;
pub const KIND_CP_WORD: u8 = 3;
pub const KIND_TRANSFER: u8 = 4;

fn kind_name(k: u8) -> &'static str {
    match k {
        KIND_SHADER => "shader write",
        KIND_COPY => "cp copy",
        KIND_FILL => "cp fill",
        KIND_CP_WORD => "cp word",
        _ => "transfer",
    }
}

static ON: AtomicBool = AtomicBool::new(false);
static HEAP: AtomicU64 = AtomicU64::new(0);
static PROBE: OnceLock<Probe> = OnceLock::new();

struct Ring {
    cur: AtomicU64,
    words: Box<[AtomicU64]>,
    width: usize,
}

impl Ring {
    fn new(width: usize) -> Ring {
        let v = vec![0u64; RING * width].into_boxed_slice();
        // SAFETY: `AtomicU64` has the size and alignment of `u64`; the boxed slice is exclusively owned here.
        let words = unsafe { Box::from_raw(Box::into_raw(v) as *mut [AtomicU64]) };
        Ring { cur: AtomicU64::new(0), words, width }
    }

    #[inline]
    fn put(&self, rec: &[u64]) {
        let i = (self.cur.fetch_add(1, Ordering::Relaxed) as usize & (RING - 1)) * self.width;
        for (k, &w) in rec.iter().enumerate() {
            self.words[i + k].store(w, Ordering::Relaxed);
        }
    }

    /// Records written so far (all, not only those still held).
    fn count(&self) -> u64 {
        self.cur.load(Ordering::Relaxed)
    }

    /// The held records, newest first.
    fn newest(&self) -> impl Iterator<Item = Vec<u64>> + '_ {
        let n = self.count();
        let held = n.min(RING as u64);
        (0..held).map(move |k| {
            let i = ((n - 1 - k) as usize & (RING - 1)) * self.width;
            (0..self.width).map(|j| self.words[i + j].load(Ordering::Relaxed)).collect()
        })
    }
}

struct Probe {
    frees: Ring,
    gpu: Ring,
    tsc0: u64,
    at0: std::time::Instant,
}

#[inline]
fn tsc() -> u64 {
    // SAFETY: `rdtsc` has no preconditions.
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// Whether the probe is on.
#[inline]
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// `DS_HEAP_PROBE`'s value as the heap object address (hex, with or without 0x); None: off or not an address.
fn parse(v: &str) -> Option<u64> {
    u64::from_str_radix(v.trim().trim_start_matches("0x"), 16).ok().filter(|&a| a >= 0x1_0000)
}

/// Installs the free hook into the main module being patched, when `DS_HEAP_PROBE` is set (loader, beside `install_text_hooks`).
pub fn install_hooks(p: &mut crate::patch::Patcher, ranges: &[(u64, u64)]) {
    let Ok(v) = std::env::var("DS_HEAP_PROBE") else { return };
    let Some(heap) = parse(&v) else {
        crate::warn!("DS_HEAP_PROBE '{v}': want the heap object address in hex (for example 102097fe00); the probe stays off");
        return;
    };
    PROBE.get_or_init(|| Probe { frees: Ring::new(4), gpu: Ring::new(4), tsc0: tsc(), at0: std::time::Instant::now() });
    HEAP.store(heap, Ordering::SeqCst);
    match p.hook(FREE_FN, ranges, free_entry as *const () as usize as u64, 0) {
        Ok(t) => crate::info!("heap probe: heap {heap:#x}, free hook at eboot+{FREE_FN:#x} (trampoline {t:#x}); GPU writes recorded"),
        Err(e) => crate::warn!("heap probe: free hook at eboot+{FREE_FN:#x}: {e} (GPU writes are still recorded)"),
    }
    ON.store(true, Ordering::SeqCst);
}

/// The hook: `regs` are the 16 general registers in encoding order, as at the function's first instruction.
extern "sysv64" fn free_entry(regs: *const u64, _index: u32) {
    // SAFETY: the trampoline passes the 16 saved registers.
    let r = unsafe { std::slice::from_raw_parts(regs, 16) };
    if r[7] != HEAP.load(Ordering::Relaxed) {
        return;
    }
    let Some(p) = PROBE.get() else { return };
    let ptr = r[6];
    // The same header read the function makes first; a pointer that is not 8-aligned user memory is recorded with size 0.
    let size = if ptr >= 0x1_0000 && ptr & 7 == 0 {
        // SAFETY: the game's own free reads this word next.
        unsafe { std::ptr::read_volatile((ptr - 8) as *const u64) & !7 }
    } else {
        0
    };
    let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() } as u64;
    p.frees.put(&[tsc(), ptr, size, tid]);
}

/// A GPU write of the live engine: recorded work of queue `slot` (batch `value`) writes guest [start, end).
#[inline]
pub fn gpu_write(start: u64, end: u64, slot: usize, kind: u8, value: u64) {
    if !on() {
        return;
    }
    if let Some(p) = PROBE.get() {
        p.gpu.put(&[tsc(), start, end, slot as u64 & 0xff | (kind as u64) << 8 | value << 16]);
    }
}

// ---------------------------------------------------------------------------------------------
// The fault report
// ---------------------------------------------------------------------------------------------

fn page_ok(a: u64, n: u64) -> bool {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    if a < 0x1_0000 || a.checked_add(n).is_none() {
        return false;
    }
    // SAFETY: VirtualQuery on any address.
    unsafe {
        let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        VirtualQuery(a as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) != 0
            && mbi.State == MEM_COMMIT
            && mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0
            && mbi.Protect != 0
            && a + n <= mbi.BaseAddress as u64 + mbi.RegionSize as u64
    }
}

fn rd(a: u64) -> Option<u64> {
    // SAFETY: the page was checked readable.
    page_ok(a, 8).then(|| unsafe { std::ptr::read_volatile(a as *const u64) })
}

/// The eboot offset of a fault address, when it is inside the main module.
fn eboot_offset(rip: u64) -> Option<u64> {
    let m = crate::loader::MODULES.try_read()?;
    m.iter().find(|x| x.is_main && x.contains(rip)).map(|x| rip - x.base)
}

fn page_text(a: u64) -> String {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let mut s = String::new();
    // SAFETY: VirtualQuery on any address.
    unsafe {
        let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        if VirtualQuery(a as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) != 0 {
            let _ = write!(s, "host page {:#x}+{:#x} state {:#x} protect {:#x}", mbi.BaseAddress as u64, mbi.RegionSize as u64, mbi.State, mbi.Protect);
        } else {
            s.push_str("host page: not queryable");
        }
    }
    match crate::mem::MEM.try_lock() {
        Some(m) => match m.find(a) {
            Some(v) => {
                let _ = write!(s, "; guest mapping {:#x}+{:#x} {:?} prot {:#x} '{}'", v.start, v.size, v.kind, v.prot, v.name);
            }
            None => s.push_str("; guest mapping: none"),
        },
        None => s.push_str("; guest mapping: (map lock held)"),
    }
    s
}

fn window_text(a: u64, len: u64) -> String {
    match crate::gpu::native_frame::live::probe_window_covering(a, len) {
        Ok(Some((s, e, class))) => format!("covered by live window {s:#x}..{e:#x} ({class})"),
        Ok(None) => "no live window covers it".into(),
        Err(()) => "window list busy (not answered)".into(),
    }
}

fn dump64(out: &mut String, a: u64) {
    for row in 0..2u64 {
        let base = a + row * 32;
        let q: Vec<String> = (0..4).map(|i| rd(base + i * 8).map_or("----------------".to_string(), |v| format!("{v:016x}"))).collect();
        let _ = writeln!(out, "      {base:#x}: {}", q.join(" "));
    }
}

/// Appends the probe's evidence to a fatal report when the fault is at one of the two heap sites. `ctx` is the faulting context.
pub fn report(ctx: &windows_sys::Win32::System::Diagnostics::Debug::CONTEXT, rip: u64, out: &mut String) {
    if !on() {
        return;
    }
    let Some(off) = eboot_offset(rip) else { return };
    if off != SITE_ALLOC && off != SITE_FREE {
        return;
    }
    let Some(p) = PROBE.get() else { return };
    let heap = HEAP.load(Ordering::Relaxed);
    let (key, bad) = (ctx.Rdx, ctx.Rcx);
    let _ = writeln!(out, "  HEAP PROBE: fault at eboot+{off:#x}; heap {heap:#x} (rbx {:#x}, r12 {:#x}); size searched {key:#x}; node whose header was read {bad:#x}", ctx.Rbx, ctx.R12);
    let nil = heap + ROOT;
    match rd(nil) {
        Some(root) => {
            let _ = writeln!(out, "  tree root [{nil:#x}] = {root:#x}; [heap+0xb0] {:#x?}, [heap+0xc8] (block being inserted) {:#x?}", rd(heap + 0xb0), rd(heap + 0xc8));
            walk(out, p, nil, root, key, bad);
        }
        None => {
            let _ = writeln!(out, "  heap object {heap:#x} unreadable");
        }
    }
    let _ = writeln!(out, "  rings: {} frees of the heap recorded ({} held), {} GPU writes recorded ({} held)", p.frees.count(), p.frees.count().min(RING as u64), p.gpu.count(), p.gpu.count().min(RING as u64));
}

fn walk(out: &mut String, p: &Probe, nil: u64, root: u64, key: u64, bad: u64) {
    let mut node = root;
    let mut parent: Option<(u64, usize)> = None;
    for depth in 0..WALK_MAX {
        if node == nil {
            let _ = writeln!(out, "  walk ends at the empty marker after {depth} nodes");
            return;
        }
        let readable = page_ok(node.wrapping_sub(0x10), 0x30);
        if node == bad || !readable {
            let _ = writeln!(out, "  walk: node {node:#x} (depth {depth}) {}", if readable { "is the node whose header the fault read" } else { "is not readable" });
            match parent {
                Some((par, dir)) => bad_parent(out, p, par, dir, node),
                None => {
                    let _ = writeln!(out, "  BAD LINK: the root pointer [{nil:#x}] itself");
                }
            }
            return;
        }
        let g = |o: u64| rd(node.wrapping_add(o)).unwrap_or(0);
        let hdr = g(0u64.wrapping_sub(8));
        let size = hdr & !7;
        let _ = writeln!(out, "  walk[{depth}] node {node:#x} size {size:#x} flags {:#x} child0 {:#x} child1 {:#x} equal {:#x} {:#x} up {:#x}", hdr & 7, g(0), g(8), g(0x10), g(0x18), g(0x20));
        let dir = if key < size {
            0
        } else if key > size {
            1
        } else {
            let _ = writeln!(out, "  walk ends: equal size, the key joins this node's equal-size list");
            return;
        };
        parent = Some((node, dir));
        node = g(8 * dir as u64);
    }
    let _ = writeln!(out, "  walk stopped after {WALK_MAX} nodes (a cycle?)");
}

fn bad_parent(out: &mut String, p: &Probe, par: u64, dir: usize, link: u64) {
    let f = |v: u64| format!("{} / {}", f32::from_bits(v as u32), f32::from_bits((v >> 32) as u32));
    let _ = writeln!(out, "  BAD LINK: node {par:#x} child[{dir}] = {link:#x} (as two f32: {})", f(link));
    let _ = writeln!(out, "    64 bytes from {:#x} (header, size word, links):", par - 0x10);
    dump64(out, par - 0x10);
    let _ = writeln!(out, "    parent block: {}", page_text(par));
    let block_end = par + rd(par - 8).map_or(0x40, |h| (h & !7).clamp(0x10, 1 << 20));
    let _ = writeln!(out, "    parent block {:#x}..{block_end:#x}: {}", par - 0x10, window_text(par - 0x10, block_end - par + 0x10));
    let _ = writeln!(out, "    bad link value {link:#x} as an address: {} ; {}", page_text(link), window_text(link, 8));
    let now = tsc();
    let per_ms = ticks_per_ms(p, now);
    let ago = |t: u64| format!("{:.1} ms before the fault", now.wrapping_sub(t) as f64 / per_ms);
    let (lo, hi) = (par - 0x10, block_end);
    let mut shown = 0;
    for r in p.gpu.newest() {
        if r[1] < hi && lo < r[2] {
            let _ = writeln!(out, "    GPU write {:#x}..{:#x} {} queue {} batch {} {}", r[1], r[2], kind_name((r[3] >> 8) as u8), r[3] & 0xff, r[3] >> 16, ago(r[0]));
            shown += 1;
            if shown == 6 {
                break;
            }
        }
    }
    if shown == 0 {
        let _ = writeln!(out, "    no recorded GPU write touched the parent block ({} held)", p.gpu.count().min(RING as u64));
    }
    let mut shown = 0;
    for r in p.frees.newest() {
        let (ptr, size) = (r[1], r[2]);
        if ptr == par || (ptr.wrapping_sub(0x10) < hi && lo < ptr.wrapping_sub(0x10) + size.max(0x10)) {
            let _ = writeln!(out, "    free of user pointer {ptr:#x} size {size:#x} thread {} {}", r[3], ago(r[0]));
            shown += 1;
            if shown == 4 {
                break;
            }
        }
    }
    if shown == 0 {
        let _ = writeln!(out, "    no recorded free of the parent block ({} held)", p.frees.count().min(RING as u64));
    }
}

/// TSC ticks per millisecond, from the ticks and the clock since the probe was installed (1 GHz if too little time passed).
fn ticks_per_ms(p: &Probe, now: u64) -> f64 {
    let ns = p.at0.elapsed().as_nanos() as f64;
    if ns < 5.0e7 { 1.0e6 } else { now.wrapping_sub(p.tsc0) as f64 / (ns / 1.0e6) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_value_is_a_hex_address() {
        assert_eq!(parse("102097fe00"), Some(0x10_2097_fe00));
        assert_eq!(parse("0x102097FE00"), Some(0x10_2097_fe00));
        assert_eq!(parse(" 102097fe00 "), Some(0x10_2097_fe00));
        assert_eq!(parse("1"), None, "not an address: the probe stays off");
        assert_eq!(parse(""), None);
        assert_eq!(parse("on"), None);
    }

    #[test]
    fn a_ring_keeps_the_newest_records_first_and_wraps() {
        let r = Ring::new(2);
        for k in 0..(RING as u64 + 5) {
            r.put(&[k, k * 2]);
        }
        let v: Vec<Vec<u64>> = r.newest().take(3).collect();
        assert_eq!(v[0], vec![RING as u64 + 4, 2 * (RING as u64 + 4)]);
        assert_eq!(v[2][0], RING as u64 + 2);
        assert_eq!(r.newest().count(), RING);
        assert_eq!(r.newest().last().unwrap()[0], 5, "the oldest held record");
    }

    /// The tree walk and the bad-link report on a made-up heap in the test process's memory: three nodes, the right child of the
    /// middle one overwritten by two floats.
    #[test]
    fn the_walk_names_the_parent_whose_child_link_is_bad() {
        // A heap object of 0x100 bytes whose root pointer (+0x88) is the node A; nodes are user pointers with the size word at -8.
        let mut mem = vec![0u64; 0x400];
        let base = mem.as_mut_ptr() as u64;
        let heap = base;
        let nil = heap + ROOT;
        let (a, b) = (base + 0x200, base + 0x300);
        let put = |mem: &mut Vec<u64>, addr: u64, v: u64| mem[((addr - base) / 8) as usize] = v;
        put(&mut mem, nil, a);
        put(&mut mem, a - 8, 0x100); // A: size 0x100
        put(&mut mem, a, nil); // child0: empty
        put(&mut mem, a + 8, b); // child1: B
        put(&mut mem, b - 8, 0x200); // B: size 0x200
        put(&mut mem, b, nil);
        let bad = f32::to_bits(1.42) as u64 | (f32::to_bits(74.7) as u64) << 32;
        put(&mut mem, b + 8, bad); // child1 of B: two floats
        let p = Probe { frees: Ring::new(4), gpu: Ring::new(4), tsc0: tsc(), at0: std::time::Instant::now() };
        p.gpu.put(&[tsc(), b - 0x10, b + 0x20, 2 | (KIND_SHADER as u64) << 8 | 3 << 16]);
        p.frees.put(&[tsc(), b, 0x200, 77]);
        let mut out = String::new();
        walk(&mut out, &p, nil, a, 0x400, bad);
        assert!(out.contains(&format!("walk[0] node {a:#x} size 0x100")), "{out}");
        assert!(out.contains(&format!("walk[1] node {b:#x} size 0x200")), "{out}");
        assert!(out.contains(&format!("BAD LINK: node {b:#x} child[1] = {bad:#x}")), "{out}");
        assert!(out.contains("1.42 / 74.7"), "{out}");
        assert!(out.contains("free of user pointer") && out.contains("thread 77"), "{out}");
        assert!(out.contains("GPU write") && out.contains("queue 2") && out.contains("batch 3"), "{out}");
        // A key equal to a node's size ends the walk there; a key that reaches the empty marker ends it too.
        let mut out = String::new();
        walk(&mut out, &p, nil, a, 0x100, 0xdead);
        assert!(out.contains("equal size"), "{out}");
        let mut out = String::new();
        walk(&mut out, &p, nil, a, 0x50, 0xdead);
        assert!(out.contains("walk ends at the empty marker after 1 nodes"), "{out}");
    }
}
