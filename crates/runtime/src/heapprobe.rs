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
//! The deferred deleter (read from the same instructions): the render backend's per-frame function (eboot+0x904090, and the one at
//! eboot+0x9041d0 that does not spin) takes the lock at `[backend+0x920]` and calls `RenderDeferredMemoryDeleter::FlushPendingFree`
//! (eboot+0x901c40, `rdi = [backend+0x928]`). The spin before it (eboot+0x904100) waits for the frame-done word the host address
//! `[backend+0x8e8+idx*8]` points to (idx = `[backend+0x918]`, 0 or 1) to equal `[backend+0x8f8+idx*8]`. The flush runs the job at
//! eboot+0x901f30, whose loop at eboot+0x901f50 frees each queued pointer (`rdi = [r14]`) through the free function.
//!
//! What the probe does when the variable is set:
//!  - installs five inline hooks (`patch::Patcher::hook`, the facility `DS_TEXT_HOOK` uses): the free function's entry (eboot+0x802f90),
//!    the heaps' allocate epilogue (eboot+0x802c2a; not when `DS_HEAP_CENSUS` hooks it), the deleter's free loop (eboot+0x901f50) and
//!    the two flush call sites (eboot+0x904185, eboot+0x904235). One ring of the last 1 Mi events takes `{tsc, kind, thread, flip,
//!    block, size, three return addresses, flush number}` for an allocation or a free of heap `H` (other heaps return after one
//!    compare), `{.., frame-done word slot, value, expected}` for a deleter free (any heap's pointer: the deleter does not say), and
//!    for a flush `{word address, value, expected, slot, deleter object, flush number}`;
//!  - records every GPU write the live engine puts on its write table (shader write, CP copy, CP fill) and every CP word (labels,
//!    WRITE_DATA) as `{tsc, guest range, queue, kind, batch, flip}` into a ring of the last 1 Mi, and every wait the CP passed
//!    without its word met by a proof (`wait_word_unproven`, `wait_writer_refused`, a refused wait packet, ...) as `{tsc, queue,
//!    flip, word, name}` into a ring of the last 64 Ki;
//!  - at a fatal access violation at one of the two sites, appends to the crash report: the free tree walked from `H+0x88` by the
//!    size searched (every node visited with its guest mapping, and the parent whose child link is bad, with 64 bytes around it,
//!    its host page and its guest mapping, and whether the link points into the same mapping), whether a live window (GPU import)
//!    covers the bad parent block and the bad link value, the block's alloc, free and deleter-free records (with the flush that
//!    freed it and that flush's frame-done word), the GPU writes that touched the block (the last 4096 counted, the newest listed,
//!    each marked before or after the block's last free), the newest write of the frame-done word, and per queue how many waits
//!    passed unproven, refused or refused-by-packet since the block's last free.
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
/// The heaps' allocate epilogue (`mov rax,rbx; add rsp,28h`: rbx the user pointer or 0, r12 the heap or heap+0x20, `[rbp-0x40]` the
/// size asked for, rbp the allocate's frame).
const ALLOC_EPILOGUE: u64 = 0x802c2a;
/// The deleter job's free loop (`mov rdi,[r14]; xor esi,esi; call`: r14 the queued pointer's slot).
const DELETER_LOOP: u64 = 0x901f50;
/// The two flush call sites (`lfence; xor r15d,r15d` and `lfence; xor r14d,r14d`, rbx the render backend, after the lock at +0x920).
const FLUSH_A: u64 = 0x904185;
const FLUSH_B: u64 = 0x904235;
/// The two fault sites: the allocator's and the free path's tree walk.
const SITE_ALLOC: u64 = 0x802aff;
const SITE_FREE: u64 = 0x80315f;
/// The free tree: root pointer offset in the heap object.
const ROOT: u64 = 0x88;
const RING: usize = 1 << 20;
/// Capacity of the wait ring.
const WAIT_RING: usize = 1 << 16;
/// The last GPU writes checked against the block (the diagnosis' 4096).
const GPU_WINDOW: usize = 4096;
/// Event kinds of the event ring.
const EV_ALLOC: u64 = 1;
const EV_FREE: u64 = 2;
const EV_DELETER: u64 = 3;
const EV_FLUSH: u64 = 4;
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
    cap: usize,
}

impl Ring {
    /// A ring of `cap` records (a power of two) of `width` (at most 8) words.
    fn new(width: usize, cap: usize) -> Ring {
        assert!(width <= 8 && cap.is_power_of_two());
        let v = vec![0u64; cap * width].into_boxed_slice();
        // SAFETY: `AtomicU64` has the size and alignment of `u64`; the boxed slice is exclusively owned here.
        let words = unsafe { Box::from_raw(Box::into_raw(v) as *mut [AtomicU64]) };
        Ring { cur: AtomicU64::new(0), words, width, cap }
    }

    #[inline]
    fn put(&self, rec: &[u64]) {
        let i = (self.cur.fetch_add(1, Ordering::Relaxed) as usize & (self.cap - 1)) * self.width;
        for (k, &w) in rec.iter().enumerate() {
            self.words[i + k].store(w, Ordering::Relaxed);
        }
    }

    /// Records written so far (all, not only those still held).
    fn count(&self) -> u64 {
        self.cur.load(Ordering::Relaxed)
    }

    fn held(&self) -> u64 {
        self.count().min(self.cap as u64)
    }

    /// The held records, newest first (each padded with zeros to 8 words; no allocation per record).
    fn newest(&self) -> impl Iterator<Item = [u64; 8]> + '_ {
        let n = self.count();
        (0..self.held()).map(move |k| {
            let i = ((n - 1 - k) as usize & (self.cap - 1)) * self.width;
            let mut r = [0u64; 8];
            for (j, w) in r.iter_mut().enumerate().take(self.width) {
                *w = self.words[i + j].load(Ordering::Relaxed);
            }
            r
        })
    }
}

struct Probe {
    /// Allocs and frees of the heap, the deleter's frees and its flushes (width 8, see the module doc).
    ev: Ring,
    /// GPU writes: `[tsc, start, end, queue | kind << 8 | batch << 16, flip]`.
    gpu: Ring,
    /// Waits the CP passed unproven or refused: `[tsc, queue | flip << 8, word address, name pointer, name length]`.
    waits: Ring,
    tsc0: u64,
    at0: std::time::Instant,
}

/// The flush in progress (the flush is serialized by the backend's lock at `+0x920`): its number and its frame-done word's slot,
/// value and expected value.
static FLUSH_SEQ: AtomicU64 = AtomicU64::new(0);
static FLUSH_SLOT: AtomicU64 = AtomicU64::new(0);
static FLUSH_VALUE: AtomicU64 = AtomicU64::new(0);
static FLUSH_EXPECT: AtomicU64 = AtomicU64::new(0);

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

/// Installs the hooks into the main module being patched, when `DS_HEAP_PROBE` is set (loader, beside `install_text_hooks`).
pub fn install_hooks(p: &mut crate::patch::Patcher, ranges: &[(u64, u64)]) {
    let Ok(v) = std::env::var("DS_HEAP_PROBE") else { return };
    let Some(heap) = parse(&v) else {
        crate::warn!("DS_HEAP_PROBE '{v}': want the heap object address in hex (for example 102097fe00); the probe stays off");
        return;
    };
    PROBE.get_or_init(|| Probe { ev: Ring::new(8, RING), gpu: Ring::new(5, RING), waits: Ring::new(5, WAIT_RING), tsc0: tsc(), at0: std::time::Instant::now() });
    HEAP.store(heap, Ordering::SeqCst);
    let sites: [(&str, u64, u64); 5] = [
        ("free", FREE_FN, free_entry as *const () as usize as u64),
        ("allocate epilogue", ALLOC_EPILOGUE, alloc_epilogue as *const () as usize as u64),
        ("deleter free loop", DELETER_LOOP, deleter_free as *const () as usize as u64),
        ("flush (spinning caller)", FLUSH_A, flush_a as *const () as usize as u64),
        ("flush (direct caller)", FLUSH_B, flush_b as *const () as usize as u64),
    ];
    for (what, at, handler) in sites {
        // The heap census hooks the allocate epilogue too (one hook per site): with it on, the probe has no allocation records.
        if at == ALLOC_EPILOGUE && std::env::var("DS_HEAP_CENSUS").ok().as_deref() == Some("1") {
            crate::warn!("heap probe: {what} hook skipped (DS_HEAP_CENSUS owns eboot+{at:#x}); allocations are not recorded");
            continue;
        }
        match p.hook(at, ranges, handler, 0) {
            Ok(t) => crate::info!("heap probe: heap {heap:#x}, {what} hook at eboot+{at:#x} (trampoline {t:#x})"),
            Err(e) => crate::warn!("heap probe: {what} hook at eboot+{at:#x}: {e} (the rest of the probe goes on)"),
        }
    }
    ON.store(true, Ordering::SeqCst);
    crate::info!("heap probe: on; GPU writes and passed waits recorded");
}

fn flip() -> u64 {
    crate::gpu::frame_now()
}

fn thread_id() -> u64 {
    // SAFETY: no preconditions.
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() as u64 }
}

/// Guest memory read that never faults: None when the page is not committed readable.
fn rd32(a: u64) -> Option<u32> {
    // SAFETY: the page was checked readable.
    page_ok(a, 4).then(|| unsafe { std::ptr::read_volatile(a as *const u32) })
}

/// The size field of a block's header (`& !7`), 0 for a pointer that is not 8-aligned user memory.
fn block_size(ptr: u64) -> u64 {
    if ptr >= 0x1_0000 && ptr & 7 == 0 { rd(ptr - 8).map_or(0, |h| h & !7) } else { 0 }
}

/// The three return addresses up a frame-pointer chain: `ret0` as given, then `[fp+8]` and `[[fp]+8]` (the chain is walked only
/// while it climbs, as the heap census does).
fn callers(ret0: u64, fp: u64) -> [u64; 3] {
    let mut out = [ret0, 0, 0];
    let mut f = fp;
    for slot in out.iter_mut().skip(1) {
        let Some(r) = rd(f.wrapping_add(8)) else { break };
        *slot = r;
        match rd(f) {
            Some(n) if n > f => f = n,
            _ => break,
        }
    }
    out
}

#[inline]
fn event(kind: u64, ptr: u64, size: u64, w4: u64, w5: u64, w6: u64) {
    let Some(p) = PROBE.get() else { return };
    p.ev.put(&[tsc(), kind | thread_id() << 8 | flip() << 32, ptr, size, w4, w5, w6, FLUSH_SEQ.load(Ordering::Relaxed)]);
}

/// The hook at the free function's entry: `regs` are the 16 general registers in encoding order, as at the function's first
/// instruction (the trampoline's saved `rsp` is 0xd8 below the guest's).
extern "sysv64" fn free_entry(regs: *const u64, _index: u32) {
    // SAFETY: the trampoline passes the 16 saved registers.
    let r = unsafe { std::slice::from_raw_parts(regs, 16) };
    if r[7] != HEAP.load(Ordering::Relaxed) {
        return;
    }
    let ptr = r[6];
    let ret0 = rd(r[4].wrapping_add(0xd8)).unwrap_or(0);
    let c = callers(ret0, r[5]);
    event(EV_FREE, ptr, block_size(ptr), c[0], c[1], c[2]);
}

/// The hook at the allocate's epilogue: rbx the user pointer (0: nothing allocated), r12 the heap or the heap + 0x20, `[rbp-0x40]`
/// the size asked for, rbp the allocate's frame.
extern "sysv64" fn alloc_epilogue(regs: *const u64, _index: u32) {
    // SAFETY: the trampoline passes the 16 saved registers.
    let r = unsafe { std::slice::from_raw_parts(regs, 16) };
    let heap = HEAP.load(Ordering::Relaxed);
    if r[3] == 0 || (r[12] != heap && r[12].wrapping_sub(0x20) != heap) {
        return;
    }
    let size = rd(r[5].wrapping_sub(0x40)).unwrap_or(0);
    let c = callers(rd(r[5].wrapping_add(8)).unwrap_or(0), rd(r[5]).unwrap_or(0));
    event(EV_ALLOC, r[3], size, c[0], c[1], c[2]);
}

/// The hook at the deleter's free loop: r14 points at the queued pointer. The record holds the flush's frame-done word.
extern "sysv64" fn deleter_free(regs: *const u64, _index: u32) {
    // SAFETY: the trampoline passes the 16 saved registers.
    let r = unsafe { std::slice::from_raw_parts(regs, 16) };
    let Some(ptr) = rd(r[14]) else { return };
    event(EV_DELETER, ptr, block_size(ptr), FLUSH_SLOT.load(Ordering::Relaxed), FLUSH_VALUE.load(Ordering::Relaxed), FLUSH_EXPECT.load(Ordering::Relaxed));
}

/// The hooks at the two flush call sites: rbx the render backend, its lock at `+0x920` held.
extern "sysv64" fn flush_a(regs: *const u64, _index: u32) {
    flush(regs, 0)
}
extern "sysv64" fn flush_b(regs: *const u64, _index: u32) {
    flush(regs, 1)
}

fn flush(regs: *const u64, site: u64) {
    // SAFETY: the trampoline passes the 16 saved registers.
    let r = unsafe { std::slice::from_raw_parts(regs, 16) };
    let backend = r[3];
    let slot = rd32(backend + 0x918).unwrap_or(u32::MAX) as i32;
    let (word, value, expect) = if (0..2).contains(&slot) {
        let word = rd(backend + 0x8e8 + 8 * slot as u64).unwrap_or(0);
        (word, rd(word).unwrap_or(u64::MAX), rd(backend + 0x8f8 + 8 * slot as u64).unwrap_or(0))
    } else {
        (0, 0, 0)
    };
    let seq = FLUSH_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    FLUSH_SLOT.store(slot as u32 as u64, Ordering::Relaxed);
    FLUSH_VALUE.store(value, Ordering::Relaxed);
    FLUSH_EXPECT.store(expect, Ordering::Relaxed);
    let Some(p) = PROBE.get() else { return };
    let deleter = rd(backend + 0x928).unwrap_or(0);
    p.ev.put(&[tsc(), EV_FLUSH | thread_id() << 8 | flip() << 32, word, value, expect, slot as u32 as u64, deleter, seq | site << 32]);
}

/// A GPU write of the live engine: recorded work of queue `slot` (batch `value`) writes guest [start, end).
#[inline]
pub fn gpu_write(start: u64, end: u64, slot: usize, kind: u8, value: u64) {
    if !on() {
        return;
    }
    if let Some(p) = PROBE.get() {
        p.gpu.put(&[tsc(), start, end, slot as u64 & 0xff | (kind as u64) << 8 | value << 16, flip()]);
    }
}

/// A wait of queue `slot` on guest word `addr` that the CP passed without a proof that its word was written (`name`: the
/// engine's name for how it ended, or the packet refusal), `None` slot for a queue the engine does not number.
#[inline]
pub fn wait_passed(slot: Option<usize>, addr: u64, name: &'static str) {
    if !on() {
        return;
    }
    if let Some(p) = PROBE.get() {
        p.waits.put(&[tsc(), slot.map_or(0xff, |s| s as u64 & 0xff) | flip() << 8, addr, name.as_ptr() as u64, name.len() as u64]);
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
    let _ = writeln!(out, "  rings: {} events recorded ({} held), {} GPU writes ({} held), {} passed waits ({} held), {} flushes", p.ev.count(), p.ev.held(), p.gpu.count(), p.gpu.held(), p.waits.count(), p.waits.held(), FLUSH_SEQ.load(Ordering::Relaxed));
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
        let _ = writeln!(out, "  walk[{depth}] node {node:#x} size {size:#x} flags {:#x} child0 {:#x} child1 {:#x} equal {:#x} {:#x} up {:#x} mapping {}", hdr & 7, g(0), g(8), g(0x10), g(0x18), g(0x20), map_range(node).map_or("none".to_string(), |(s, n)| format!("{s:#x}+{n:#x}")));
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

/// The guest mapping holding `a`: (start, size).
fn map_range(a: u64) -> Option<(u64, u64)> {
    crate::mem::MEM.try_lock().and_then(|m| m.find(a).map(|v| (v.start, v.size)))
}

/// A code address as `eboot+off` (the main module) or hex; no lock beyond the module list's try-read.
fn code_at(a: u64) -> String {
    eboot_offset(a).map_or(format!("{a:#x}"), |o| format!("eboot+{o:#x}"))
}

/// One event record as a line.
fn event_text(r: &[u64; 8], ago: &dyn Fn(u64) -> String) -> String {
    let (kind, tid, fl) = (r[1] & 0xff, (r[1] >> 8) & 0xff_ffff, r[1] >> 32);
    let seq = r[7] & 0xffff_ffff;
    match kind {
        EV_ALLOC | EV_FREE => format!(
            "{} user pointer {:#x} size {:#x} thread {tid} flip {fl} callers {} <- {} <- {} (flush {seq} was the last) {}",
            if kind == EV_ALLOC { "alloc" } else { "free " },
            r[2], r[3], code_at(r[4]), code_at(r[5]), code_at(r[6]), ago(r[0])
        ),
        EV_DELETER => format!(
            "deleter free of {:#x} size {:#x} thread {tid} flip {fl} in flush {seq} (frame-done word slot {} value {:#x} expected {:#x}) {}",
            r[2], r[3], r[4] as u32 as i32, r[5], r[6], ago(r[0])
        ),
        _ => format!(
            "flush {seq} site {} thread {tid} flip {fl}: frame-done word [{:#x}] slot {} value {:#x} expected {:#x} deleter object {:#x} {}",
            r[7] >> 32, r[2], r[5] as u32 as i32, r[3], r[4], r[6], ago(r[0])
        ),
    }
}

fn gpu_text(r: &[u64; 8], ago: &dyn Fn(u64) -> String) -> String {
    format!("{:#x}..{:#x} {} queue {} batch {} flip {} {}", r[1], r[2], kind_name((r[3] >> 8) as u8), r[3] & 0xff, r[3] >> 16, r[4], ago(r[0]))
}

fn bad_parent(out: &mut String, p: &Probe, par: u64, dir: usize, link: u64) {
    let f = |v: u64| format!("{} / {}", f32::from_bits(v as u32), f32::from_bits((v >> 32) as u32));
    let _ = writeln!(out, "  BAD LINK: node {par:#x} child[{dir}] = {link:#x} (as two f32: {}; as a 64-bit word: bits 47:0 {:#x}, bits 61:48 {}, canonical address: {})", f(link), link & 0xffff_ffff_ffff, (link >> 48) & 0x3fff, (link >> 47 == 0) || (link >> 47 == 0x1_ffff));
    let _ = writeln!(out, "    64 bytes from {:#x} (header, size word, links):", par - 0x10);
    dump64(out, par - 0x10);
    let _ = writeln!(out, "    parent block: {}", page_text(par));
    let block_end = par + rd(par - 8).map_or(0x40, |h| (h & !7).clamp(0x10, 1 << 20));
    let _ = writeln!(out, "    parent block {:#x}..{block_end:#x}: {}", par - 0x10, window_text(par - 0x10, block_end - par + 0x10));
    let _ = writeln!(out, "    bad link value {link:#x} as an address: {} ; {}", page_text(link), window_text(link, 8));
    let _ = writeln!(
        out,
        "    link mapping {:?}, parent mapping {:?}: {}",
        map_range(link).map(|(s, n)| format!("{s:#x}+{n:#x}")),
        map_range(par).map(|(s, n)| format!("{s:#x}+{n:#x}")),
        match (map_range(link), map_range(par)) {
            (Some(a), Some(b)) if a == b => "the same mapping",
            (Some(_), Some(_)) => "a different mapping (outside the parent's chunk)",
            (None, _) => "the link is in no mapping",
            _ => "the parent is in no mapping",
        }
    );
    let now = tsc();
    let per_ms = ticks_per_ms(p, now);
    let ago = |t: u64| format!("{:.1} ms before the fault", now.wrapping_sub(t) as f64 / per_ms);
    let (lo, hi) = (par - 0x10, block_end);

    // The block's own records (alloc, free, deleter free), newest first, and records of blocks that overlap it.
    let mut own: Vec<[u64; 8]> = Vec::new();
    let mut near: Vec<[u64; 8]> = Vec::new();
    for r in p.ev.newest() {
        let kind = r[1] & 0xff;
        if kind == EV_FLUSH {
            continue;
        }
        let (ptr, size) = (r[2], r[3]);
        if ptr == par {
            own.push(r);
            if own.len() == 12 {
                break;
            }
        } else if near.len() < 4 && ptr.wrapping_sub(0x10) < hi && lo < ptr.wrapping_sub(0x10) + size.max(0x10) {
            near.push(r);
        }
    }
    if own.is_empty() {
        let _ = writeln!(out, "    no recorded alloc, free or deleter free of the parent block ({} events held)", p.ev.held());
    }
    for r in &own {
        let _ = writeln!(out, "    block record: {}", event_text(r, &ago));
    }
    for r in &near {
        let _ = writeln!(out, "    overlapping block record: {}", event_text(r, &ago));
    }
    let freed_at = own.iter().find(|r| matches!(r[1] & 0xff, EV_FREE | EV_DELETER)).map(|r| r[0]);

    // The flush that freed it (the deleter's newest record of the block) and that flush's frame-done word.
    if let Some(d) = own.iter().find(|r| r[1] & 0xff == EV_DELETER) {
        let seq = d[7] & 0xffff_ffff;
        match p.ev.newest().find(|r| r[1] & 0xff == EV_FLUSH && r[7] & 0xffff_ffff == seq) {
            Some(fl) => {
                let _ = writeln!(out, "    the flush that freed it: {}", event_text(&fl, &ago));
                let word = fl[2];
                let before = p.gpu.newest().find(|r| r[1] <= word && word < r[2] && r[0] <= fl[0]);
                let any = p.gpu.newest().find(|r| r[1] <= word && word < r[2]);
                let _ = writeln!(out, "    newest GPU write of the frame-done word before that flush: {}", before.map_or("none held".to_string(), |r| gpu_text(&r, &ago)));
                let _ = writeln!(out, "    newest GPU write of the frame-done word at all: {}", any.map_or("none held".to_string(), |r| gpu_text(&r, &ago)));
            }
            None => {
                let _ = writeln!(out, "    the flush {seq} that freed it is no longer held");
            }
        }
    }

    // GPU writes against the block: the last 4096 counted, the newest hits listed, each against the block's last free.
    let (mut in_window, mut in_ring, mut shown) = (0, 0, 0);
    for (k, r) in p.gpu.newest().enumerate() {
        if r[1] < hi && lo < r[2] {
            in_ring += 1;
            if k < GPU_WINDOW {
                in_window += 1;
            }
            if shown < 8 {
                shown += 1;
                let rel = match freed_at {
                    Some(t) if r[0] >= t => "AFTER the block's last free",
                    Some(_) => "before the block's last free",
                    None => "(no free recorded)",
                };
                let _ = writeln!(out, "    GPU write {} {rel}", gpu_text(&r, &ago));
            }
        }
    }
    let _ = writeln!(out, "    GPU writes touching the parent block: {in_window} of the last {} recorded, {in_ring} of the {} held", GPU_WINDOW.min(p.gpu.held() as usize), p.gpu.held());

    // Waits the CP passed without a proof, per queue and name, since the block's last free (all held when none is recorded).
    let since = freed_at.unwrap_or(0);
    let mut counts: Vec<(u64, &str, u64)> = Vec::new();
    for r in p.waits.newest() {
        if r[0] < since {
            break;
        }
        if r[3] == 0 {
            continue;
        }
        // SAFETY: the name is a `&'static str` stored as pointer and length by `wait_passed`.
        let name = unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(r[3] as *const u8, r[4] as usize)) };
        let q = r[1] & 0xff;
        match counts.iter_mut().find(|c| c.0 == q && c.1 == name) {
            Some(c) => c.2 += 1,
            None => counts.push((q, name, 1)),
        }
    }
    counts.sort();
    if counts.is_empty() {
        let _ = writeln!(out, "    no wait passed unproven or refused since {}", if freed_at.is_some() { "the block's last free" } else { "the probe started" });
    }
    for (q, name, n) in counts {
        let _ = writeln!(out, "    waits since {}: queue {} {name} x{n}", if freed_at.is_some() { "the block's last free" } else { "the probe started (no free recorded)" }, if q == 0xff { "?".to_string() } else { q.to_string() });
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
        let r = Ring::new(2, 8);
        for k in 0..13u64 {
            r.put(&[k, k * 2]);
        }
        let v: Vec<[u64; 8]> = r.newest().take(3).collect();
        assert_eq!(v[0][..2], [12, 24]);
        assert_eq!(v[2][0], 10);
        assert_eq!(r.newest().count(), 8);
        assert_eq!(r.newest().last().unwrap()[0], 5, "the oldest held record");
        assert_eq!(r.held(), 8);
        assert_eq!(r.count(), 13);
    }

    /// The three callers up a frame-pointer chain, and the chain stopping where it stops climbing.
    #[test]
    fn the_callers_follow_the_frame_chain_while_it_climbs() {
        let mut mem = vec![0u64; 64];
        let base = mem.as_mut_ptr() as u64;
        let at = |i: usize| base + 8 * i as u64;
        mem[10] = at(20);
        mem[11] = 0x1111;
        mem[20] = 0;
        mem[21] = 0x2222;
        assert_eq!(callers(0x9999, at(10)), [0x9999, 0x1111, 0x2222]);
        // A chain that does not climb: the second caller is read, the third is not.
        mem[20] = at(5);
        assert_eq!(callers(0x9999, at(10)), [0x9999, 0x1111, 0x2222]);
        mem[10] = at(5);
        assert_eq!(callers(0x9999, at(10)), [0x9999, 0x1111, 0]);
        // An unreadable frame pointer gives only the first.
        assert_eq!(callers(0x9999, 0), [0x9999, 0, 0]);
    }

    /// The tree walk and the bad-link report on a made-up heap in the test process's memory: three nodes, the right child of the
    /// middle one overwritten by two floats; the block's records, the flush that freed it, a GPU write after the free, the
    /// frame-done word's write, and the waits since the free.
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
        let p = Probe { ev: Ring::new(8, 1 << 10), gpu: Ring::new(5, 1 << 10), waits: Ring::new(5, 1 << 8), tsc0: tsc(), at0: std::time::Instant::now() };
        let word = 0x5000u64;
        p.ev.put(&[tsc(), EV_ALLOC | 5 << 8 | 40 << 32, b, 0x200, 0xa1, 0xa2, 0xa3, 6]);
        p.gpu.put(&[tsc(), word, word + 8, 1 | (KIND_CP_WORD as u64) << 8 | 7 << 16, 41]);
        p.ev.put(&[tsc(), EV_FLUSH | 9 << 8 | 42 << 32, word, 5, 5, 1, 0x7700, 7 | 1 << 32]);
        p.ev.put(&[tsc(), EV_DELETER | 9 << 8 | 42 << 32, b, 0x200, 1, 5, 5, 7]);
        p.ev.put(&[tsc(), EV_FREE | 77 << 8 | 43 << 32, b, 0x200, 0xf1, 0xf2, 0xf3, 7]);
        p.gpu.put(&[tsc(), b - 0x10, b + 0x20, 2 | (KIND_SHADER as u64) << 8 | 3 << 16, 43]);
        static N1: &str = "wait_word_unproven";
        static N2: &str = "wait_op_write_reg";
        p.waits.put(&[tsc(), 2 | 43 << 8, word, N1.as_ptr() as u64, N1.len() as u64]);
        p.waits.put(&[tsc(), 2 | 43 << 8, word, N1.as_ptr() as u64, N1.len() as u64]);
        p.waits.put(&[tsc(), 0xff | 43 << 8, word, N2.as_ptr() as u64, N2.len() as u64]);
        let mut out = String::new();
        walk(&mut out, &p, nil, a, 0x400, bad);
        assert!(out.contains(&format!("walk[0] node {a:#x} size 0x100")), "{out}");
        assert!(out.contains(&format!("walk[1] node {b:#x} size 0x200")), "{out}");
        assert!(out.contains(&format!("BAD LINK: node {b:#x} child[1] = {bad:#x}")), "{out}");
        assert!(out.contains("1.42 / 74.7") && out.contains("canonical address: false"), "{out}");
        assert!(out.contains("block record: alloc") && out.contains("callers 0xa1 <- 0xa2 <- 0xa3") && out.contains("thread 5 flip 40"), "{out}");
        assert!(out.contains("block record: free") && out.contains("thread 77 flip 43"), "{out}");
        assert!(out.contains("block record: deleter free of") && out.contains("in flush 7") && out.contains("slot 1 value 0x5 expected 0x5"), "{out}");
        assert!(out.contains("the flush that freed it: flush 7 site 1 thread 9 flip 42") && out.contains("deleter object 0x7700"), "{out}");
        assert!(out.contains("newest GPU write of the frame-done word before that flush: 0x5000..0x5008 cp word queue 1 batch 7 flip 41"), "{out}");
        assert!(out.contains("queue 2 batch 3 flip 43 ") && out.contains("AFTER the block's last free"), "{out}");
        assert!(out.contains("GPU writes touching the parent block: 1 of the last 2 recorded, 1 of the 2 held"), "{out}");
        assert!(out.contains("waits since the block's last free: queue 2 wait_word_unproven x2"), "{out}");
        assert!(out.contains("queue ? wait_op_write_reg x1"), "{out}");
        // A key equal to a node's size ends the walk there; a key that reaches the empty marker ends it too.
        let mut out = String::new();
        walk(&mut out, &p, nil, a, 0x100, 0xdead);
        assert!(out.contains("equal size"), "{out}");
        let mut out = String::new();
        walk(&mut out, &p, nil, a, 0x50, 0xdead);
        assert!(out.contains("walk ends at the empty marker after 1 nodes"), "{out}");
    }

    /// The hook handlers on made-up registers and a made-up render backend: what each one stores.
    #[test]
    fn the_hooks_store_what_the_diagnosis_names() {
        let p = PROBE.get_or_init(|| Probe { ev: Ring::new(8, RING), gpu: Ring::new(5, 1 << 10), waits: Ring::new(5, 1 << 8), tsc0: tsc(), at0: std::time::Instant::now() });
        let mut mem = vec![0u64; 0x1000];
        let base = mem.as_mut_ptr() as u64;
        let at = |i: usize| base + 8 * i as u64;
        let heap = at(0x800);
        HEAP.store(heap, Ordering::SeqCst);
        // A render backend at mem[0x100..]: slot 1, its frame-done word at mem[0x50], expected 9, the deleter object 0x7700.
        let backend = at(0x100);
        mem[0x50] = 9;
        mem[0x100 + 0x918 / 8] = 1; // [backend+0x918] as a dword: the low half of the qword
        mem[0x100 + (0x8e8 + 8) / 8] = at(0x50);
        mem[0x100 + (0x8f8 + 8) / 8] = 9;
        mem[0x100 + 0x928 / 8] = 0x7700;
        let seq0 = FLUSH_SEQ.load(Ordering::Relaxed);
        let mut regs = [0u64; 16];
        regs[3] = backend;
        flush(regs.as_ptr(), 1);
        let r = p.ev.newest().next().unwrap();
        assert_eq!(r[1] & 0xff, EV_FLUSH);
        assert_eq!((r[2], r[3], r[4], r[5], r[6]), (at(0x50), 9, 9, 1, 0x7700));
        assert_eq!(r[7], (seq0 + 1) | 1 << 32);
        // The deleter's loop: r14 points at the queued pointer; the record carries that flush's word.
        let user = at(0x400);
        mem[0x3ff] = 0x80 | 1; // size word before the block
        mem[0x20] = user;
        let mut regs = [0u64; 16];
        regs[14] = at(0x20);
        deleter_free(regs.as_ptr(), 0);
        let r = p.ev.newest().next().unwrap();
        assert_eq!((r[1] & 0xff, r[2], r[3], r[4], r[5], r[6]), (EV_DELETER, user, 0x80, 1, 9, 9));
        assert_eq!(r[7], seq0 + 1);
        // The free entry of the probed heap (rdi) records the pointer, its size and the three callers; another heap records nothing.
        mem[0x30] = 0xaaaa; // [rsp0]: the return address
        mem[0x40] = at(0x44);
        mem[0x41] = 0xbbbb;
        mem[0x44] = 0;
        mem[0x45] = 0xcccc;
        let mut regs = [0u64; 16];
        regs[4] = at(0x30) - 0xd8;
        regs[5] = at(0x40);
        regs[6] = user;
        regs[7] = heap;
        let n = p.ev.count();
        free_entry(regs.as_ptr(), 0);
        assert_eq!(p.ev.count(), n + 1);
        let r = p.ev.newest().next().unwrap();
        assert_eq!((r[1] & 0xff, r[2], r[3], r[4], r[5], r[6]), (EV_FREE, user, 0x80, 0xaaaa, 0xbbbb, 0xcccc));
        regs[7] = heap + 8;
        free_entry(regs.as_ptr(), 0);
        assert_eq!(p.ev.count(), n + 1, "another heap's free is not recorded");
        // The allocate epilogue: rbx the block, r12 the heap + 0x20, [rbp-0x40] the size, the frames above rbp the callers.
        let frame = 0x200;
        mem[frame] = at(frame + 6); // [rbp]: the caller's frame
        mem[frame + 1] = 0xd1; // [rbp+8]
        mem[frame + 6] = 0;
        mem[frame + 7] = 0xd2;
        mem[frame - 8] = 0x123; // [rbp-0x40]
        let mut regs = [0u64; 16];
        regs[3] = user;
        regs[5] = at(frame);
        regs[12] = heap + 0x20;
        alloc_epilogue(regs.as_ptr(), 0);
        let r = p.ev.newest().next().unwrap();
        assert_eq!((r[1] & 0xff, r[2], r[3], r[4], r[5], r[6]), (EV_ALLOC, user, 0x123, 0xd1, 0xd2, 0));
        let n = p.ev.count();
        regs[3] = 0;
        alloc_epilogue(regs.as_ptr(), 0);
        assert_eq!(p.ev.count(), n, "an allocation that failed is not recorded");
    }
}
