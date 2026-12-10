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
//! Round 8 additions (all behind the same switch):
//!  - Use after free, named when it happens. The probe keeps the memory freed since its last allocation (by the guest's free function
//!    of any heap of the class and by the deferred deleter's loop; an alloc or a region add takes memory out again). A GPU write
//!    record (shader write, CP copy, fill, CP word) that touches such memory logs one line per (command, range) at that moment (first
//!    64, then counted): flip, queue, batch, the command (PM4 opcode, the packet's guest address in the command buffer, the reader's
//!    queue, submission and packet number, the dispatch or CP operation number, the program), and for a dispatch's buffer the
//!    resource slot, the descriptor's guest address and raw dwords as the engine used them, and where each dword came from (a
//!    user-data SGPR with the packet that last set that SH register, a dword read now through the arena, a proven copy's source, or
//!    the device's own resolve). The live engine caches no descriptor words: its draw lane's stage memo needs arena change stamps and
//!    the live arena has none (`Arena::content_stamp` is None), so a dispatch reads each descriptor word again at its own decode;
//!    the register file `Regs` is the one persistent state, and the line names the packet that wrote each user-data register.
//!  - Every entry of the heap class that hands out or changes a block or chunk is hooked, not only the allocate epilogue and the
//!    free: the realloc, the chunk growth, the region add, the destructor and the tree reset (see the constants above), and the
//!    allocs and frees of every other heap of the class are kept in their own ring with the heap object, so that "no recorded alloc"
//!    of a block means none happened through any hooked entry.
//!  - Frame-done word writes: the two words' host addresses are read at each flush. A write of one (booked by the reader from a
//!    WRITE_DATA, COPY_DATA, DMA_DATA or RELEASE_MEM packet, then carried out by the batch's command stream or by the completion
//!    thread when the batch finished on the device) is recorded with the packet, the queue, the batch and the finished value of every
//!    queue at that moment; each flush records the same timeline.
//!  - The world lock's takes and waits per call site (`#[track_caller]`), a wait charged also to the site that held the lock when the
//!    waiter looked: the top 8 sites are printed in the `NFRAME LIVE` row.
//!
//! Round 8 part B (the Opus diagnosis of boot 7's crash: the bad node was one above the one the fault read, and the 1 MiB "block" was the
//! probe's own clamp of a float size word):
//!  - The tree walk checks every node on its path (`node_faults`: the up link `[node+0x20]` must be the parent, as it was on every node
//!    above the corrupt one in boot 7, and the size must lie within the bounds the path implies) and reports the FIRST node that fails,
//!    not its child: its 64 bytes, each of its six words as an address, its page and guest mapping, and its block's evidence (below)
//!    with an extent of the header and links only when its size word fails (no clamp; the fault's own parent keeps the size word when no
//!    node above failed). The walk then goes on (at most 16 nodes) to the fault's node, as before.
//!  - The block's evidence lists every alloc, free and deleter free of the probed heap whose memory holds or touches the block
//!    (the alloc record's size is now the larger of the header size and the size asked for), every region added over it, the guest
//!    mapping that owns its page (the engine's memory map, `mem::MEM`), up to 12 GPU writes over it each marked before or after the
//!    newest free that covers it, with the counts, and the waits passed since.
//!  - The free hook reads the header word of every freed block (all heaps of the class; the same page query as the size) and logs at
//!    once, the first 64 times, a free whose header lacks the in-use bit (0x1: set by the allocate at eboot+0x802bc6, cleared by the
//!    free at eboot+0x80307e; the diagnosis named 0x4, which is the tail-dword flag set at 0x802c0d), and a deferred-deleter free of
//!    memory the freed set already holds as freed. Both lines go to the log and to the fault report.
//!  - Not built: the optional per-flush walk of the tree (one unlocked walk of every node per flip with a page query per word; its cost
//!    is not measured and a racing walk would flag a node the guest is changing). The first-bad-node report and the free lines name the
//!    block and the free instead.
//!
//! Round 10 (boot 10 faulted at a third site, eboot+0x802cb0, in the best-fit search the allocate calls, where neither walk was wired):
//!  - The fault report's walk no longer keys on two pcs. `heapcode` names every function of the class's tree code by address range and
//!    the register that holds the heap in each stretch of it; a fatal access violation at any pc of them runs the first-bad-node walk on
//!    that heap, with the probe on or off (it only reads, and only at the fault). The sites that read a node's size word while
//!    descending (0x802aff, 0x80315f, 0x802cb0, 0x802ce0) name the size searched and the node read; at any other pc the whole tree is
//!    walked in pre-order (bounded by the node count at `heap+0xb0`, 20000 nodes and 3 s) and the first node that fails its checks, a
//!    node reached twice or an unreadable child is reported.
//!  - `DS_HEAP_PROBE=<heap>,ring` (see "Ring-only mode" below): boot 7's five hooks storing one 64-byte record each in one lock-free
//!    ring, with no freed set, no use-after-free matching, no page query per event and no log line; the fault report prints the ring's
//!    records over the first bad node's block and over the bad link's block, oldest first, and says whether an alloc followed the last
//!    free (a block handed out while still in the tree), a free had no alloc after it (the owner wrote after the free), or two frees
//!    came with no alloc between (a double free).
//!  - Round 10 part B (the Opus diagnosis after boot 10: the bad node's block header is overwritten, a write after free of an earlier
//!    larger block and an overrun from the block below both fit): the first-bad-node report also reads the node's prev link
//!    (`[node-0x10]`, the block below's header address by the game's own coalescing code at eboot+0x80332c), the size word found there,
//!    whether that block's user area ends exactly at this header, and prints the ring's (or the probe's) records over the block below
//!    with a verdict that reads a live block as normal. Only at the fault; reads only; nothing runs while the game runs.
//!
//! Round 11 (boot 11: the probe named walk[1], a false positive, and so printed no records over the real bad block):
//!  - The up-link check clears the tree's tag bits first (`UP_TAG_MASK` = 0x3, the mask of the game's own tree helper at eboot+0x8034f7,
//!    0x803544, 0x802d3d, 0x802d77), so boot 11's walk[1..5] (tags 2, 1, 2, 2, 3) pass; a node whose size word is no block size at all
//!    (`size_word_fault`: below `MIN_BLOCK`, or a block that does not lie in committed readable memory) is a bad node on that ground
//!    alone, so walk[6] (a pointer as size word) is named. The report also prints the records over the bad node's parent block.
//!  - `DS_HEAP_WATCH` (`heapwatch`): a CPU write watch on fixed addresses, merged into this report with the ring's records over them.
//!
//! Cost. Off: nothing is hooked; the GPU-write sites read one relaxed flag per recorded write (a write the engine records, never
//! per frame work of its own); the fault path reads it once. On: every call of the guest's free function pays the hook trampoline
//! (the register file and SSE state saved and restored, as for any `DS_TEXT_HOOK` site) and one compare; a free of heap `H` adds one
//! atomic add, one `rdtsc`, four stores. Each recorded GPU write adds the same. The rings are 64 MiB of memory in all, taken when
//! the switch is on. A research switch for a boot that is judged for the crash, not for speed. Round 8, on: the free hook of every heap
//! of the class pays one page query for the block's size (about a microsecond) and one lock of the freed set; the dispatch pays one
//! descriptor description per written buffer (a few guest word reads), the reader one thread-local store per dispatch and CP
//! operation and one per SH register write; each GPU write one lock of the freed set; the world lock a few relaxed atomics per take.
//! Off: one relaxed flag read per dispatch, per CP operation, per SH register packet, per world lock take, per recorded GPU write.

use parking_lot::Mutex;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashSet, VecDeque};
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
/// The other entries of the heap class that hand out, take back or change a block or the chunks the tree is made of (all found
/// from the guest instructions: the vtable at eboot+0x25ad1e0 holds the destructor at +0x08 (eboot+0x802080), `usable size` at +0x30
/// (0x802600), `owns` at +0x38 (0x8036a0), a lock round trip at +0x90 (0x8037a0), a statistics dump at +0x88 (0x803820), the
/// allocate at +0xa8 (0x802610), the free at +0xb0 (0x802f90) and the realloc at +0xb8 (0x801c40, which calls the allocate and the
/// free through the vtable); the chunk growth (0x8020d0, one direct caller at 0x7fbc30), the region add (0x802420, one direct caller at
/// 0xaa223a) and the tree reset (0x801f40, called by the constructor and the destructor) are no vtable slots). The functions that put a
/// node into the tree without the lock (0x802320, 0x802de0, 0x8033f0) have no call, jump or relocation anywhere in the image, so
/// no path reaches them: they are not hooked.
const REALLOC_FN: u64 = 0x801c40;
const GROW_FN: u64 = 0x8020d0;
const REGION_FN: u64 = 0x802420;
const DESTROY_FN: u64 = 0x802080;
const RESET_FN: u64 = 0x801f40;
/// The free tree: root pointer offset in the heap object.
const ROOT: u64 = 0x88;
const RING: usize = 1 << 20;
/// Capacity of the wait ring.
const WAIT_RING: usize = 1 << 16;
/// Capacity of the ring of the other heaps' allocs and frees.
const OTHER_RING: usize = 1 << 18;
/// The last GPU writes checked against the block (the diagnosis' 4096).
const GPU_WINDOW: usize = 4096;
/// Event kinds of the event ring.
const EV_ALLOC: u64 = 1;
const EV_FREE: u64 = 2;
const EV_DELETER: u64 = 3;
const EV_FLUSH: u64 = 4;
const EV_GROW: u64 = 5;
const EV_REGION: u64 = 6;
const EV_DESTROY: u64 = 7;
const EV_RESET: u64 = 8;
const EV_REALLOC: u64 = 9;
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
    /// Allocs and frees of the other heaps of the class: `[tsc, kind | thread << 8 | flip << 32, heap, user pointer, size, caller]`.
    other: Ring,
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

/// `DS_HEAP_PROBE`'s value: the heap object address, and whether the ring-only mode was asked for (`<address>,ring`). None: off.
fn parse_switch(v: &str) -> Option<(u64, bool)> {
    match v.split_once(',') {
        None => parse(v).map(|a| (a, false)),
        Some((a, mode)) if mode.trim() == "ring" => parse(a).map(|a| (a, true)),
        Some(_) => None,
    }
}

/// The hooks the probe installed or could not install (name, eboot offset, error), for the fault report.
static INSTALLED: Mutex<Vec<(String, u64, Option<String>)>> = Mutex::new(Vec::new());

/// Installs the hooks into the main module being patched, when `DS_HEAP_PROBE` is set (loader, beside `install_text_hooks`).
pub fn install_hooks(p: &mut crate::patch::Patcher, ranges: &[(u64, u64)]) {
    let Ok(v) = std::env::var("DS_HEAP_PROBE") else { return };
    let Some((heap, ring_only)) = parse_switch(&v) else {
        crate::warn!("DS_HEAP_PROBE '{v}': want the heap object address in hex, optionally followed by ,ring (for example 102097fe00 or 102097fe00,ring); the probe stays off");
        return;
    };
    if ring_only {
        install_ring_hooks(p, ranges, heap);
        return;
    }
    PROBE.get_or_init(|| Probe { ev: Ring::new(8, RING), gpu: Ring::new(5, RING), waits: Ring::new(5, WAIT_RING), other: Ring::new(6, OTHER_RING), tsc0: tsc(), at0: std::time::Instant::now() });
    HEAP.store(heap, Ordering::SeqCst);
    // (what, eboot offset, handler, the handler's second argument)
    let sites: [(&str, u64, u64, u32); 10] = [
        ("free", FREE_FN, free_entry as *const () as usize as u64, 0),
        ("allocate epilogue", ALLOC_EPILOGUE, alloc_epilogue as *const () as usize as u64, 0),
        ("deleter free loop", DELETER_LOOP, deleter_free as *const () as usize as u64, 0),
        ("flush (spinning caller)", FLUSH_A, flush_a as *const () as usize as u64, 0),
        ("flush (direct caller)", FLUSH_B, flush_b as *const () as usize as u64, 0),
        ("realloc (vtable +0xb8)", REALLOC_FN, entry_hook as *const () as usize as u64, EV_REALLOC as u32),
        ("chunk growth", GROW_FN, entry_hook as *const () as usize as u64, EV_GROW as u32),
        ("region add", REGION_FN, entry_hook as *const () as usize as u64, EV_REGION as u32),
        ("destructor (vtable +0x08)", DESTROY_FN, entry_hook as *const () as usize as u64, EV_DESTROY as u32),
        ("tree reset", RESET_FN, entry_hook as *const () as usize as u64, EV_RESET as u32),
    ];
    for (what, at, handler, arg) in sites {
        // The heap census hooks the allocate epilogue too (one hook per site): with it on, the probe has no allocation records.
        if at == ALLOC_EPILOGUE && std::env::var("DS_HEAP_CENSUS").ok().as_deref() == Some("1") {
            crate::warn!("heap probe: {what} hook skipped (DS_HEAP_CENSUS owns eboot+{at:#x}); allocations are not recorded");
            INSTALLED.lock().push((what.to_string(), at, Some("DS_HEAP_CENSUS owns the site".to_string())));
            continue;
        }
        match p.hook(at, ranges, handler, arg) {
            Ok(t) => {
                crate::info!("heap probe: heap {heap:#x}, {what} hook at eboot+{at:#x} (trampoline {t:#x})");
                INSTALLED.lock().push((what.to_string(), at, None));
            }
            Err(e) => {
                crate::warn!("heap probe: {what} hook at eboot+{at:#x}: {e} (the rest of the probe goes on)");
                INSTALLED.lock().push((what.to_string(), at, Some(e)));
            }
        }
    }
    ON.store(true, Ordering::SeqCst);
    crate::info!("heap probe: on; GPU writes, frees (all heaps of the class), use after free, frame-done word writes and passed waits recorded");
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

/// An event of a heap other than the probed one (`[tsc, kind | thread << 8 | flip << 32, heap, pointer, size, caller]`).
#[inline]
fn other_event(kind: u64, heap: u64, ptr: u64, size: u64, ret0: u64) {
    let Some(p) = PROBE.get() else { return };
    p.other.put(&[tsc(), kind | thread_id() << 8 | flip() << 32, heap, ptr, size, ret0]);
}

/// The return address of the hooked function: the trampoline's saved `rsp` is 0xd8 below the guest's (the stack of the thread
/// that called the hook, always mapped).
#[inline]
fn ret_of(regs: &[u64]) -> u64 {
    // SAFETY: the address is the hooked function's return slot on the calling thread's stack.
    unsafe { std::ptr::read_volatile(regs[4].wrapping_add(0xd8) as *const u64) }
}

thread_local! {
    /// The deleter job's pointer being freed on this thread right now: (pointer, flush number), so that the free it leads to is
    /// told from any other free.
    static DELETING: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// The hook at the free function's entry: `regs` are the 16 general registers in encoding order, as at the function's first
/// instruction (the trampoline's saved `rsp` is 0xd8 below the guest's). Every heap of the class is recorded, the probed one with
/// its three callers.
extern "sysv64" fn free_entry(regs: *const u64, _index: u32) {
    // SAFETY: the trampoline passes the 16 saved registers.
    let r = unsafe { std::slice::from_raw_parts(regs, 16) };
    let (heap, ptr) = (r[7], r[6]);
    if ptr == 0 {
        return;
    }
    let hdr = header(ptr);
    let size = hdr.map_or(0, |h| h & !7);
    let (dptr, dflush) = DELETING.with(|d| d.get());
    let via = if dptr == ptr { Via::Deleter(dflush) } else { Via::HeapFree };
    let ours = heap == HEAP.load(Ordering::Relaxed);
    let c = if ours { callers(rd(r[4].wrapping_add(0xd8)).unwrap_or(0), r[5]) } else { [ret_of(r), 0, 0] };
    if ours {
        event(EV_FREE, ptr, size, c[0], c[1], c[2]);
    } else {
        other_event(EV_FREE, heap, ptr, size, c[0]);
    }
    // A free of a block whose header says it is not in use: a second free of the same block, or a pointer that is no block of the class.
    if let Some(h) = hdr.filter(|h| h & IN_USE == 0) {
        not_in_use(heap, ptr, h, via, c);
    }
    if via != Via::HeapFree {
        DELETING.with(|d| d.set((0, 0)));
    }
    // The block enters the freed set only with the size the heap's own header defines (see `block_extent`): a free of a block of this
    // class by its header, in use before the free, within the layout's bounds; else a counted refusal, never a range from guessed words.
    match block_extent(ptr, hdr, &owner_span) {
        Ok((lo, hi)) => freed_note(lo, hi, heap, via),
        Err(why) => no_range(heap, NoRange::Refused(why)),
    }
}

/// The in-use bit of a block's header word `[user pointer - 8]` (read from the guest instructions: the allocate sets it at
/// eboot+0x802bc6, the free clears it at eboot+0x80307e and the neighbour merge of the free tests it at eboot+0x8032ca and 0x803337).
/// Bit 0x4 is not this bit: the allocate sets it at eboot+0x802c0d only with a tail dword, which the free reads at 0x80305b.
const IN_USE: u64 = 0x1;
/// Lines logged of frees of a block not in use (the first 64, then counted).
const NOT_IN_USE_MAX: u64 = 64;
static NOT_IN_USE_HITS: AtomicU64 = AtomicU64::new(0);
static NOT_IN_USE_TEXT: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// The header word of a block: None for a pointer that is not 8-aligned user memory or whose page is not readable.
fn header(ptr: u64) -> Option<u64> {
    if ptr >= 0x1_0000 && ptr & 7 == 0 { rd(ptr - 8) } else { None }
}

/// The smallest block size (`& !7` of the header word) the heap class's layout allows, from the game's own code: the allocate takes
/// a request `max(asked + the owner prefix, 0x28)` (eboot+0x8026ad, 0x8026df: `mov r14d,0x28; cmovae`), rounds it up to 16
/// (0x802703), splits a remainder off only when it is at least 0x38 bytes counted from the block's user area (0x80280c `cmp rax,0x38`;
/// the remainder's size word is that minus 0x10, so at least 0x28), and a free block's tree node writes its up link at
/// `[user pointer + 0x20]` (0x8028fb, 0x803197: `[block+0x30]`), the last word of a 0x28-byte user area.
const MIN_BLOCK: u64 = 0x28;

/// Why a freed block gets no range in the freed set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Refusal {
    /// Not a 16-byte-prefixed block of the class: the pointer is not 8-aligned user memory or the header word cannot be read.
    HeaderUnreadable,
    /// The header word's in-use bit (0x1, set by the allocate at eboot+0x802bc6) is clear before the free: a second free, or no block.
    NotInUse,
    /// The size (`& !7`) is below `MIN_BLOCK`.
    SizeBelowMin,
    /// The block (header 0x10 before the user pointer, then the size) does not lie within accessible guest mappings: a heap's chunk
    /// is memory the heap was given, so a block longer than the mapping it starts in is no block.
    SizePastMapping,
}

/// Why a free is counted by heap object with no range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NoRange {
    /// The deferred deleter's free record: the allocator is not named, so no layout is known.
    Deleter,
    Refused(Refusal),
}

const NO_RANGE_KINDS: usize = 5;

impl NoRange {
    fn index(self) -> usize {
        match self {
            NoRange::Deleter => 0,
            NoRange::Refused(Refusal::HeaderUnreadable) => 1,
            NoRange::Refused(Refusal::NotInUse) => 2,
            NoRange::Refused(Refusal::SizeBelowMin) => 3,
            NoRange::Refused(Refusal::SizePastMapping) => 4,
        }
    }
}

const NO_RANGE_NAMES: [&str; NO_RANGE_KINDS] = ["deleter_no_heap", "header_unreadable", "not_in_use", "size_below_min", "size_past_mapping"];

/// The block of a free of the heap class, as (header start, end of user area), from the header word `hdr` read before the free:
/// the layout is `[prev link][size|flags][user area of `size` bytes]`, the header word at user pointer - 8, and the next block's
/// prev link and size word follow the user area (the free reads `[block+size+0x18]` at eboot+0x8032c5). `owner(lo, hi)` says
/// whether guest [lo, hi) lies in accessible mappings.
fn block_extent(ptr: u64, hdr: Option<u64>, owner: &dyn Fn(u64, u64) -> bool) -> Result<(u64, u64), Refusal> {
    let hdr = hdr.ok_or(Refusal::HeaderUnreadable)?;
    if ptr < 0x1_0000 || ptr & 7 != 0 {
        return Err(Refusal::HeaderUnreadable);
    }
    if hdr & IN_USE == 0 {
        return Err(Refusal::NotInUse);
    }
    let size = hdr & !7;
    if size < MIN_BLOCK {
        return Err(Refusal::SizeBelowMin);
    }
    let (lo, hi) = (ptr - 0x10, ptr.checked_add(size).ok_or(Refusal::SizePastMapping)?);
    if !owner(lo, hi) {
        return Err(Refusal::SizePastMapping);
    }
    Ok((lo, hi))
}

/// The engine's memory map as the owner of a block's span.
fn owner_span(lo: u64, hi: u64) -> bool {
    #[cfg(test)]
    if let Some((a, b)) = *TEST_MAPPED.lock() {
        return a <= lo && hi <= b;
    }
    crate::mem::mapped(lo, hi - lo)
}

/// Tests: the one range the made-up memory counts as mapped.
#[cfg(test)]
static TEST_MAPPED: Mutex<Option<(u64, u64)>> = Mutex::new(None);

/// Frees entered into the freed set, and those counted without a range, by reason and by heap object (the first 64 heaps).
static ENTERED: AtomicU64 = AtomicU64::new(0);
static NO_RANGE_BY_KIND: [AtomicU64; NO_RANGE_KINDS] = [const { AtomicU64::new(0) }; NO_RANGE_KINDS];
static NO_RANGE_BY_HEAP: Mutex<BTreeMap<u64, [u64; NO_RANGE_KINDS]>> = Mutex::new(BTreeMap::new());
const NO_RANGE_HEAPS_MAX: usize = 64;

fn no_range(heap: u64, why: NoRange) {
    NO_RANGE_BY_KIND[why.index()].fetch_add(1, Ordering::Relaxed);
    let mut m = NO_RANGE_BY_HEAP.lock();
    if m.len() >= NO_RANGE_HEAPS_MAX && !m.contains_key(&heap) {
        return;
    }
    m.entry(heap).or_insert([0; NO_RANGE_KINDS])[why.index()] += 1;
}

/// The freed set's intake in one text: ranges entered, frees counted without a range by reason, and by heap object.
fn intake_text() -> String {
    let kinds: Vec<String> = NO_RANGE_NAMES.iter().zip(NO_RANGE_BY_KIND.iter()).map(|(n, c)| format!("{n}={}", c.load(Ordering::Relaxed))).collect();
    let heaps: Vec<String> = NO_RANGE_BY_HEAP
        .lock()
        .iter()
        .map(|(h, c)| format!("{h:#x}:[{}]", NO_RANGE_NAMES.iter().zip(c.iter()).filter(|(_, n)| **n > 0).map(|(n, c)| format!("{n}={c}")).collect::<Vec<_>>().join(" ")))
        .collect();
    format!("freed_set_entered={} no_range[{}] by_heap[{}]", ENTERED.load(Ordering::Relaxed), kinds.join(" "), heaps.join(" "))
}

fn not_in_use(heap: u64, ptr: u64, hdr: u64, via: Via, c: [u64; 3]) {
    let by = match via {
        Via::Deleter(f) => format!("by the deferred deleter in flush {f} (see its line before for the freed set)"),
        _ => format!("by a direct call, freed set says: {}", freed_overlap_text(ptr.wrapping_sub(0x10), ptr.saturating_add(hdr & !7))),
    };
    double_free_line(format!(
        "free of a block not in use: heap {heap:#x}{} user pointer {ptr:#x} header word {hdr:#x} (in-use bit 0x1 clear) {by}, thread {} flip {}, callers {} <- {} <- {}",
        if heap == HEAP.load(Ordering::Relaxed) { " (the probed heap)" } else { "" },
        thread_id(),
        flip(),
        code_at(c[0]),
        code_at(c[1]),
        code_at(c[2]),
    ));
}

/// One line about a free of memory that was already freed (the first `NOT_IN_USE_MAX`, then counted): logged at once and kept for
/// the fault report.
fn double_free_line(line: String) {
    if NOT_IN_USE_HITS.fetch_add(1, Ordering::Relaxed) >= NOT_IN_USE_MAX {
        return;
    }
    crate::warn!("heap probe: {line}");
    NOT_IN_USE_TEXT.lock().push(line);
}

/// What the freed set says about `[lo, hi)`: the newest freed block it overlaps and who freed it, or that none does.
fn freed_overlap_text(lo: u64, hi: u64) -> String {
    match overlap(&FREED.lock(), lo, hi) {
        Some((s, f)) => {
            let per_ms = PROBE.get().map_or(1.0e6, |p| ticks_per_ms(p, tsc()));
            format!("{s:#x}..{:#x} {}", f.end, via_text(&f, tsc(), per_ms))
        }
        None => "nothing freed since its last alloc overlaps it".to_string(),
    }
}

/// The hook at the allocate's epilogue: rbx the user pointer (0: nothing allocated), r12 the heap or the heap + 0x20, `[rbp-0x40]`
/// the size asked for, rbp the allocate's frame.
extern "sysv64" fn alloc_epilogue(regs: *const u64, _index: u32) {
    // SAFETY: the trampoline passes the 16 saved registers.
    let r = unsafe { std::slice::from_raw_parts(regs, 16) };
    let heap = HEAP.load(Ordering::Relaxed);
    let (ptr, h) = (r[3], r[12]);
    if ptr == 0 {
        return;
    }
    let size = rd(r[5].wrapping_sub(0x40)).unwrap_or(0);
    // The block handed out is no longer a freed one: its header's size, or the size asked for if that is larger.
    // (a block whose header fails the bounds clears only what the asked size covers within the mappings; it is a counted refusal)
    match block_extent(ptr, header(ptr), &owner_span) {
        Ok((lo, hi)) => freed_clear(lo, hi),
        Err(why) => {
            no_range(h, NoRange::Refused(why));
            if size > 0 && size < 1 << 32 && owner_span(ptr.wrapping_sub(0x10), ptr.saturating_add(size)) {
                freed_clear(ptr.wrapping_sub(0x10), ptr.saturating_add(size));
            }
        }
    }
    if h == heap || h.wrapping_sub(0x20) == heap {
        let c = callers(rd(r[5].wrapping_add(8)).unwrap_or(0), rd(r[5]).unwrap_or(0));
        // The span recorded is the larger of the block's header size and the size asked for, so that a later search for a block that
        // lies inside an allocation finds it.
        event(EV_ALLOC, ptr, size.max(block_size(ptr)), c[0], c[1], c[2]);
    } else {
        other_event(EV_ALLOC, h, ptr, size, rd(r[5].wrapping_add(8)).unwrap_or(0));
    }
}

/// The hooks at the entries of the other functions that change a heap's blocks or chunks (`index` is the event kind): the
/// realloc (rdi heap, rsi old pointer, rdx new size), the chunk growth (rdi heap), the region add (rdi heap, rsi size, rdx base),
/// the destructor and the tree reset (rdi heap).
extern "sysv64" fn entry_hook(regs: *const u64, index: u32) {
    // SAFETY: the trampoline passes the 16 saved registers.
    let r = unsafe { std::slice::from_raw_parts(regs, 16) };
    let kind = index as u64;
    let (a, b) = match kind {
        EV_REGION => (r[2], r[6]),
        EV_REALLOC => (r[6], r[2]),
        _ => (0, 0),
    };
    if kind == EV_REGION {
        // A region the heap is given: whatever was freed in it before is the heap's own free space now.
        freed_clear(a, a.saturating_add(b));
    }
    if r[7] == HEAP.load(Ordering::Relaxed) {
        let ret0 = rd(r[4].wrapping_add(0xd8)).unwrap_or(0);
        event(kind, a, b, ret0, 0, 0);
    } else {
        other_event(kind, r[7], a, b, ret_of(r));
    }
}

/// The hook at the deleter's free loop: r14 points at the queued pointer. The record holds the flush's frame-done word.
extern "sysv64" fn deleter_free(regs: *const u64, _index: u32) {
    // SAFETY: the trampoline passes the 16 saved registers.
    let r = unsafe { std::slice::from_raw_parts(regs, 16) };
    let Some(ptr) = rd(r[14]) else { return };
    let seq = FLUSH_SEQ.load(Ordering::Relaxed);
    let size = block_size(ptr);
    event(EV_DELETER, ptr, size, FLUSH_SLOT.load(Ordering::Relaxed), FLUSH_VALUE.load(Ordering::Relaxed), FLUSH_EXPECT.load(Ordering::Relaxed));
    DELETING.with(|d| d.set((ptr, seq)));
    // The deleter does not say which allocator the pointer goes back to (the free path at eboot+0x7fa5a7 picks it from a table), so
    // this record has no heap whose header layout is known and no size: it is counted under heap object 0 and enters no range. If
    // the pointer goes to a heap of the probed class, that heap's free (`free_entry`) enters the range from its own header.
    no_range(0, NoRange::Deleter);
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
    // Both frame-done words' host addresses (the writes of them are what the probe names, `word_write`).
    for k in 0..2u64 {
        if let Some(w) = rd(backend + 0x8e8 + 8 * k).filter(|&w| w >= 0x1_0000) {
            FDW_ADDR[k as usize].store(w, Ordering::Relaxed);
        }
    }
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
    // The queues' timeline at this flush: what the engine had finished when the game's deleter freed what it queued.
    let (done, last) = progress_snapshot();
    let mut s = FLUSH_SNAPS.lock();
    if s.len() >= 4096 {
        s.pop_front();
    }
    s.push_back(FlushSnap { seq, flip: flip(), done, last });
}

/// A GPU write of the live engine: recorded work of queue `slot` (batch `value`) writes guest [start, end). Besides the ring, the
/// write is checked against the memory the heap or the deferred deleter freed (`uaf_check`).
#[inline]
pub fn gpu_write(start: u64, end: u64, slot: usize, kind: u8, value: u64) {
    if !on() {
        return;
    }
    if let Some(p) = PROBE.get() {
        p.gpu.put(&[tsc(), start, end, slot as u64 & 0xff | (kind as u64) << 8 | value << 16, flip()]);
    }
    if slot < MAXQ {
        LAST_BATCH[slot].fetch_max(value, Ordering::Relaxed);
    }
    uaf_check(start, end, slot, kind, value);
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
// The command that writes, and the memory the heap freed
// ---------------------------------------------------------------------------------------------

/// The queues the engine numbers.
const MAXQ: usize = 8;

/// The command whose GPU writes are being recorded: set by the reader at each dispatch and each CP operation that writes
/// (`set_cmd`, one relaxed flag read when the probe is off), read by `gpu_write`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cmd {
    /// What the command is (`dispatch`, `cp write_data`, ...).
    pub what: &'static str,
    /// The game's queue id of the reader, the title's submission number and the queue's packet number.
    pub queue: u32,
    pub submit: u64,
    pub seq: u64,
    /// The PM4 opcode and the packet's guest address in the command buffer.
    pub opcode: u32,
    pub packet: u64,
    /// The reader's count of this kind of command so far (the dispatch number or the CP operation number).
    pub number: u64,
    /// A dispatch's program (its registered content hash), 0 for none.
    pub program: u64,
}

impl Cmd {
    pub const NONE: Cmd = Cmd { what: "(no command set: an engine-made write)", queue: 0, submit: 0, seq: 0, opcode: 0, packet: 0, number: 0, program: 0 };
}

/// The descriptor a dispatch's written buffer resource came from, as the engine used it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Desc {
    /// The guest range the engine bound (base, bytes) for the resource.
    pub range: (u64, u64),
    /// The plan's resource index and the binding it got.
    pub res: u32,
    pub binding: u32,
    /// The descriptor's raw dwords as the engine used them (a V# is the first four).
    pub words: [u32; 8],
    /// How many of `words` are the descriptor.
    pub n: usize,
    /// The guest address of the descriptor's first dword when its words were read from memory (0: not from one address).
    pub addr: u64,
    /// Where each part came from, in the engine's words (`describe_source`).
    pub how: String,
}

thread_local! {
    static CMD: Cell<Cmd> = const { Cell::new(Cmd::NONE) };
    static DESCS: RefCell<Vec<Desc>> = const { RefCell::new(Vec::new()) };
    /// Per SH register of the queue this thread reads: the packet (guest address) and the flip of the SET_SH_REG that last wrote it.
    static SH_WRITER: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
}

/// The reader sets the command whose writes follow (the descriptors of the last one are dropped).
#[inline]
pub fn set_cmd(c: Cmd) {
    if !on() {
        return;
    }
    CMD.with(|x| x.set(c));
    DESCS.with(|d| d.borrow_mut().clear());
}

/// The consumer names the program of the command being run.
#[inline]
pub fn set_program(program: u64) {
    if !on() {
        return;
    }
    CMD.with(|x| {
        let mut c = x.get();
        c.program = program;
        x.set(c)
    });
}

/// A written buffer resource of the command being run (dispatch lane), with the descriptor it was bound from.
pub fn note_desc(d: Desc) {
    if !on() {
        return;
    }
    DESCS.with(|v| v.borrow_mut().push(d));
}

/// A SET_SH_REG or LOAD_SH_REG write of `n` registers from `first` by the packet at guest address `packet` (the reader's register
/// file persists across command buffers, so the writer of a user-data register is the packet that set it, perhaps long before).
pub fn note_sh(first: u32, n: u32, packet: u64) {
    if !on() {
        return;
    }
    SH_WRITER.with(|v| {
        let mut v = v.borrow_mut();
        let end = (first as usize + n as usize).min(0x400);
        if v.len() < end {
            v.resize(end, (0, 0));
        }
        let at = (packet, flip());
        for e in v.iter_mut().take(end).skip(first as usize) {
            *e = at;
        }
    });
}

/// The packet and flip of the last write of SH register `reg` on this thread's queue (None: never written since the probe started).
pub fn sh_writer(reg: u32) -> Option<(u64, u64)> {
    SH_WRITER.with(|v| v.borrow().get(reg as usize).copied().filter(|e| e.0 != 0))
}

/// The PM4 opcode's name (the opcodes the probe sets a command for).
fn op_name(opcode: u32) -> &'static str {
    use crate::hle::libs::agc_cmd::op;
    match opcode {
        op::DISPATCH_DIRECT => "DISPATCH_DIRECT",
        op::DISPATCH_INDIRECT => "DISPATCH_INDIRECT",
        op::WRITE_DATA => "WRITE_DATA",
        op::COPY_DATA => "COPY_DATA",
        op::DMA_DATA => "DMA_DATA",
        op::RELEASE_MEM => "RELEASE_MEM",
        _ => "?",
    }
}

/// How a block came to be in the freed set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Via {
    /// The guest's free function was called for it (not by the deferred deleter's loop on this thread).
    HeapFree,
    /// The render backend's deferred deleter freed it in flush `n`.
    Deleter(u64),
}

#[derive(Clone, Copy, Debug)]
struct Freed {
    end: u64,
    flip: u64,
    tid: u64,
    heap: u64,
    via: Via,
    tsc: u64,
}

/// The memory freed since its last allocation: block start (the header, user pointer - 0x10) to block end, disjoint.
static FREED: Mutex<BTreeMap<u64, Freed>> = Mutex::new(BTreeMap::new());
/// Blocks not noted for want of room.
static FREED_DROPPED: AtomicU64 = AtomicU64::new(0);
/// The most blocks the freed set holds.
const FREED_MAX: usize = 1 << 21;

/// Removes `[lo, hi)` from the set (entries cut at its edges).
fn carve(m: &mut BTreeMap<u64, Freed>, lo: u64, hi: u64) {
    let hit: Vec<(u64, Freed)> = m.range(..hi).rev().take_while(|(_, f)| f.end > lo).map(|(&s, &f)| (s, f)).collect();
    for (s, f) in hit {
        m.remove(&s);
        if s < lo {
            m.insert(s, Freed { end: lo, ..f });
        }
        if f.end > hi {
            m.insert(hi, f);
        }
    }
}

/// The newest-starting entry that overlaps `[lo, hi)`.
fn overlap(m: &BTreeMap<u64, Freed>, lo: u64, hi: u64) -> Option<(u64, Freed)> {
    m.range(..hi).next_back().filter(|(_, f)| f.end > lo).map(|(&s, &f)| (s, f))
}

fn freed_note(lo: u64, hi: u64, heap: u64, via: Via) {
    if hi <= lo || lo < 0x1_0000 {
        return;
    }
    let f = Freed { end: hi, flip: flip(), tid: thread_id(), heap, via, tsc: tsc() };
    let mut m = FREED.lock();
    carve(&mut m, lo, hi);
    if m.len() >= FREED_MAX {
        FREED_DROPPED.fetch_add(1, Ordering::Relaxed);
        return;
    }
    m.insert(lo, f);
    ENTERED.fetch_add(1, Ordering::Relaxed);
}

fn freed_clear(lo: u64, hi: u64) {
    if hi > lo {
        carve(&mut FREED.lock(), lo, hi);
    }
}

/// One use-after-free line is logged per (command, range): the first `UAF_LINES_MAX`, then only counted.
const UAF_LINES_MAX: u64 = 64;
static UAF_HITS: AtomicU64 = AtomicU64::new(0);
static UAF_LOGGED: AtomicU64 = AtomicU64::new(0);
static UAF_TEXT: Mutex<Vec<String>> = Mutex::new(Vec::new());
static UAF_SEEN: Mutex<Option<HashSet<(u32, u64, u64, u32, u64, u64)>>> = Mutex::new(None);

fn kind_cmd_text(c: &Cmd) -> String {
    if c.packet == 0 && c.opcode == 0 {
        return c.what.to_string();
    }
    format!("{} (packet opcode {:#x} {} at guest {:#x}, queue {}, submission {}, packet number {}, {} number {}{})", c.what, c.opcode, op_name(c.opcode), c.packet, c.queue, c.submit, c.seq, c.what, c.number, if c.program != 0 { format!(", program {:#x}", c.program) } else { String::new() })
}

fn desc_text(d: &Desc) -> String {
    let words: Vec<String> = d.words.iter().take(d.n.max(1)).map(|w| format!("{w:08x}")).collect();
    format!("resource {} binding {} range {:#x}+{:#x}, descriptor {} words [{}] as used; source: {}", d.res, d.binding, d.range.0, d.range.1, if d.addr != 0 { format!("at guest {:#x}", d.addr) } else { "not at one guest address".to_string() }, words.join(" "), d.how)
}

fn via_text(f: &Freed, now_tsc: u64, per_ms: f64) -> String {
    let ago = now_tsc.wrapping_sub(f.tsc) as f64 / per_ms;
    let who = match f.via {
        Via::HeapFree => "the guest's free function".to_string(),
        Via::Deleter(n) => format!("the render backend's deferred deleter (flush {n})"),
    };
    format!("freed by {who}, heap object {:#x}, flip {}, thread {}, {ago:.0} ms before", f.heap, f.flip, f.tid)
}

fn uaf_check(start: u64, end: u64, slot: usize, kind: u8, value: u64) {
    let Some((fs, f)) = overlap(&FREED.lock(), start, end) else { return };
    UAF_HITS.fetch_add(1, Ordering::Relaxed);
    let cmd = CMD.with(|c| c.get());
    let desc = DESCS.with(|d| d.borrow().iter().find(|d| d.range.0 < end && start < d.range.0 + d.range.1).cloned());
    let key = (cmd.queue, cmd.submit, cmd.packet, cmd.opcode, start, end);
    {
        let mut seen = UAF_SEEN.lock();
        let set = seen.get_or_insert_with(HashSet::new);
        if set.len() >= 1 << 16 || !set.insert(key) {
            return;
        }
    }
    let n = UAF_LOGGED.fetch_add(1, Ordering::Relaxed);
    if n >= UAF_LINES_MAX {
        return;
    }
    let per_ms = PROBE.get().map_or(1.0e6, |p| ticks_per_ms(p, tsc()));
    let line = format!(
        "flip {} queue slot {slot} batch {value}: {} {start:#x}..{end:#x} touches memory freed since its last alloc, block {fs:#x}..{:#x} ({}); command: {}; {}",
        flip(),
        kind_name(kind),
        f.end,
        via_text(&f, tsc(), per_ms),
        kind_cmd_text(&cmd),
        desc.as_ref().map_or_else(|| "no resource descriptor (not a dispatch's buffer binding)".to_string(), desc_text)
    );
    crate::warn!("HEAP PROBE use after free #{n}: {line}");
    UAF_TEXT.lock().push(line);
}

/// The summary a fault report and the end-of-boot row carry.
pub fn uaf_summary() -> String {
    format!("uaf_hits={} uaf_lines_logged={} (cap {UAF_LINES_MAX}) freed_set_dropped={} {}", UAF_HITS.load(Ordering::Relaxed), UAF_LOGGED.load(Ordering::Relaxed).min(UAF_LINES_MAX), FREED_DROPPED.load(Ordering::Relaxed), intake_text())
}

// ---------------------------------------------------------------------------------------------
// The queues' timeline, and the writes of the deferred deleter's frame-done words
// ---------------------------------------------------------------------------------------------

/// The engine's own finished-batch value per queue (`Progress::done`), registered by the live arena.
static PROGRESS: OnceLock<Box<dyn Fn(usize) -> u64 + Send + Sync>> = OnceLock::new();
/// The newest batch value any recorded GPU write of each queue named (the work recorded ahead, as the probe sees it).
static LAST_BATCH: [AtomicU64; MAXQ] = [const { AtomicU64::new(0) }; MAXQ];
/// The two frame-done words' host addresses, as read at the deleter's flushes (0: not seen yet).
static FDW_ADDR: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

pub fn set_progress(f: Box<dyn Fn(usize) -> u64 + Send + Sync>) {
    if on() {
        let _ = PROGRESS.set(f);
    }
}

/// (finished value, newest recorded value) of every queue now.
fn progress_snapshot() -> ([u64; MAXQ], [u64; MAXQ]) {
    let done = std::array::from_fn(|s| PROGRESS.get().map_or(0, |f| f(s)));
    let last = std::array::from_fn(|s| LAST_BATCH[s].load(Ordering::Relaxed));
    (done, last)
}

#[derive(Clone, Copy)]
struct FlushSnap {
    seq: u64,
    flip: u64,
    done: [u64; MAXQ],
    last: [u64; MAXQ],
}

static FLUSH_SNAPS: Mutex<VecDeque<FlushSnap>> = Mutex::new(VecDeque::new());

/// One stage of a frame-done word's write.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WordStage {
    /// The reader decoded the packet and booked the write (queue, packet, batch).
    Booked,
    /// The engine carried the write out: the completion thread (a CPU effect, written after the batch finished on the device)
    /// or the batch's own command stream (`gpu`: the device wrote the word in the batch, so the batch had finished when this ran).
    Written { gpu: bool },
}

#[derive(Clone, Copy)]
struct FdwRec {
    stage: WordStage,
    tsc: u64,
    flip: u64,
    tid: u64,
    addr: u64,
    value: u64,
    slot: usize,
    batch: u64,
    cmd: Cmd,
    done: [u64; MAXQ],
    last: [u64; MAXQ],
}

static FDW: Mutex<VecDeque<FdwRec>> = Mutex::new(VecDeque::new());
const FDW_MAX: usize = 4096;

fn is_fdw(addr: u64) -> bool {
    FDW_ADDR.iter().any(|w| {
        let w = w.load(Ordering::Relaxed);
        w != 0 && addr & !7 == w & !7
    })
}

/// A write of one dword (`addr`, `value`) by queue `slot` that completes at batch `batch`, at `stage`. Recorded only when it is a
/// frame-done word of the deferred deleter (`FDW_ADDR`), with the timeline of every queue at that moment.
pub fn word_write(stage: WordStage, addr: u64, value: u64, slot: usize, batch: u64) {
    if !on() || !is_fdw(addr) {
        return;
    }
    word_record(stage, addr, value, slot, batch);
}

fn word_record(stage: WordStage, addr: u64, value: u64, slot: usize, batch: u64) {
    let (done, last) = progress_snapshot();
    let cmd = if stage == WordStage::Booked { CMD.with(|c| c.get()) } else { Cmd::NONE };
    let mut q = FDW.lock();
    if q.len() >= FDW_MAX {
        q.pop_front();
    }
    q.push_back(FdwRec { stage, tsc: tsc(), flip: flip(), tid: thread_id(), addr, value, slot, batch, cmd, done, last });
}

/// The words a CP operation of queue `slot` books for batch `batch` (`LiveArena::note_cp_words`): each is a recorded GPU write, and
/// a frame-done word among them is named.
pub fn cp_words(words: &[(u64, u32)], slot: usize, batch: u64) {
    if !on() {
        return;
    }
    for &(addr, v) in words {
        gpu_write(addr & !3, (addr & !3) + 4, slot, KIND_CP_WORD, batch);
        word_write(WordStage::Booked, addr, v as u64, slot, batch);
    }
}

// ---------------------------------------------------------------------------------------------
// The world lock, by call site (research: attribution of `world_wait_ms`)
// ---------------------------------------------------------------------------------------------

type Loc = &'static std::panic::Location<'static>;

/// One call site of the world lock: its takes, the takes that found the lock held, the time they waited, and the waits other
/// sites had while this site held the lock (the holder when the waiter looked).
struct SiteRow {
    loc: std::sync::atomic::AtomicUsize,
    takes: AtomicU64,
    contended: AtomicU64,
    wait_us: AtomicU64,
    caused_us: AtomicU64,
    caused_n: AtomicU64,
}

impl SiteRow {
    const NEW: SiteRow = SiteRow { loc: std::sync::atomic::AtomicUsize::new(0), takes: AtomicU64::new(0), contended: AtomicU64::new(0), wait_us: AtomicU64::new(0), caused_us: AtomicU64::new(0), caused_n: AtomicU64::new(0) };
}

const SITE_ROWS: usize = 256;
static SITES: [SiteRow; SITE_ROWS] = [SiteRow::NEW; SITE_ROWS];
/// The call site that took the world lock last (the holder, or the last holder).
static HOLDER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static SITES_FULL: AtomicU64 = AtomicU64::new(0);

/// The row of a call site (found or claimed by a compare-and-swap on the location's address; no lock).
fn site_row(loc: usize) -> Option<&'static SiteRow> {
    let mut i = (loc >> 4).wrapping_mul(0x9E37_79B9) % SITE_ROWS;
    for _ in 0..SITE_ROWS {
        let row = &SITES[i];
        match row.loc.compare_exchange(0, loc, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some(row),
            Err(cur) if cur == loc => return Some(row),
            Err(_) => i = (i + 1) % SITE_ROWS,
        }
    }
    SITES_FULL.fetch_add(1, Ordering::Relaxed);
    None
}

/// The world lock was taken at `loc` (`caller`'s `#[track_caller]` location) without waiting.
#[inline]
pub fn world_taken(loc: Loc) {
    let a = loc as *const _ as usize;
    HOLDER.store(a, Ordering::Relaxed);
    if let Some(r) = site_row(a) {
        r.takes.fetch_add(1, Ordering::Relaxed);
    }
}

/// The site that holds (or last held) the world lock, as a waiter looks before it blocks.
#[inline]
pub fn world_holder() -> usize {
    HOLDER.load(Ordering::Relaxed)
}

/// The world lock was taken at `loc` after waiting `us` microseconds while `holder` (a `world_holder` value) held it.
pub fn world_waited(loc: Loc, us: u64, holder: usize) {
    let a = loc as *const _ as usize;
    HOLDER.store(a, Ordering::Relaxed);
    if let Some(r) = site_row(a) {
        r.takes.fetch_add(1, Ordering::Relaxed);
        r.contended.fetch_add(1, Ordering::Relaxed);
        r.wait_us.fetch_add(us, Ordering::Relaxed);
    }
    if holder != 0 {
        if let Some(h) = site_row(holder) {
            h.caused_us.fetch_add(us, Ordering::Relaxed);
            h.caused_n.fetch_add(1, Ordering::Relaxed);
        }
    }
}

fn site_name(loc: usize) -> String {
    // SAFETY: only addresses of `&'static Location` values are ever stored in a row.
    let l: &'static std::panic::Location<'static> = unsafe { &*(loc as *const std::panic::Location<'static>) };
    format!("{}:{}", l.file().rsplit(['/', '\\']).next().unwrap_or(l.file()), l.line())
}

/// The top 8 call sites of the world lock by their own wait and by the wait they caused as holder, for the `NFRAME LIVE` row
/// (empty when the probe is off).
pub fn world_sites_text() -> String {
    if !on() {
        return String::new();
    }
    sites_text()
}

fn sites_text() -> String {
    let rows: Vec<(usize, u64, u64, u64, u64, u64)> = SITES
        .iter()
        .filter_map(|r| {
            let l = r.loc.load(Ordering::Relaxed);
            (l != 0).then(|| (l, r.takes.load(Ordering::Relaxed), r.contended.load(Ordering::Relaxed), r.wait_us.load(Ordering::Relaxed), r.caused_us.load(Ordering::Relaxed), r.caused_n.load(Ordering::Relaxed)))
        })
        .collect();
    let mut by_wait = rows.clone();
    by_wait.sort_by_key(|r| std::cmp::Reverse(r.3));
    let mut by_held = rows;
    by_held.sort_by_key(|r| std::cmp::Reverse(r.4));
    let w: Vec<String> = by_wait.iter().take(8).map(|r| format!("{} takes={} contended={} wait_ms={}", site_name(r.0), r.1, r.2, r.3 / 1000)).collect();
    let h: Vec<String> = by_held.iter().take(8).map(|r| format!("{} takes={} made_others_wait_ms={} waits={}", site_name(r.0), r.1, r.4 / 1000, r.5)).collect();
    format!("world_sites_by_wait=[{}] world_sites_by_holder=[{}] world_sites_full={}", w.join("; "), h.join("; "), SITES_FULL.load(Ordering::Relaxed))
}

// ---------------------------------------------------------------------------------------------
// Ring-only mode: DS_HEAP_PROBE=<heap>,ring
// ---------------------------------------------------------------------------------------------
//
// Boot 7 (five ring hooks) reached 1-1 and crashed; boot 8 (ten hooks, each free reading its block's header through a page query, a
// freed set and use-after-free matching) never reached 1-1, so only the light set counts as evidence that keeps the crash's timing.
// This mode installs exactly boot 7's five hooks and nothing else:
//  - the free function's entry (eboot+0x802f90), the allocate epilogue (0x802c2a), the deferred deleter's free loop (0x901f50) and the
//    two flush call sites (0x904185, 0x904235);
//  - each stores ONE record of 8 words (64 bytes) into one lock-free ring: `[tsc, kind | thread << 8 | flip << 32, user pointer, header
//    word (size word of the block, NOT_READ when it could not be read), three callers, flush number | size asked << 32]` (a flush
//    record: `[tsc, kind .., frame-done word address, its value, expected value, slot, deleter object, flush number | site << 32]`; a
//    deleter free: slot, value and expected value in the words of the callers);
//  - NO freed set, NO use-after-free matching, NO page query (VirtualQuery) per event, NO lock per event, NO log line. Reads of guest
//    memory the hook is not certain of (a block's header word, the frame-pointer chain above the hooked function) are checked against the
//    engine's own mapping table with a `try_lock` (`mem::mapped_try`: never waits; a busy map leaves the word NOT_READ or the caller 0);
//    the hooked function's own return slot, frame and queued-pointer slot are read directly, as the game's next instructions read them.
//    Only the frame-done word's value, read once per flush (at most twice per frame), falls back to one page query when the mapping
//    table does not hold it.
//  - `heapprobe::on()` stays false: the GPU-write, wait and word-write sites see no probe and run as without it.
//
// Cost per event: another heap's free or alloc returns after one compare; the probed heap's adds one relaxed atomic add, one rdtsc, one
// thread id, one frame number, up to 4 mapping lookups (a try-lock and a map search each) and 8 relaxed stores, about a few hundred
// nanoseconds on top of the hook trampoline (the register file and SSE state saved and restored, as for any `DS_TEXT_HOOK` site). Boot 7's
// rate was about 175 events a second. The ring holds the last 2^18 records (16 MiB), about 25 minutes at that rate. Off: nothing.

static RING_ON: AtomicBool = AtomicBool::new(false);
/// Records of the ring-only mode (a power of two): 262144 of 64 bytes.
const RING_ONLY_CAP: usize = 1 << 18;
/// The header word could not be read (not in a mapping, not aligned, or the map's lock was busy).
const NOT_READ: u64 = u64::MAX;

struct RingProbe {
    ev: Ring,
    tsc0: u64,
    at0: std::time::Instant,
}

static RING_PROBE: OnceLock<RingProbe> = OnceLock::new();

/// Whether the ring-only mode is on.
#[inline]
pub fn ring_on() -> bool {
    RING_ON.load(Ordering::Relaxed)
}

/// Whether the engine's mapping table holds [lo, hi) (never waits); tests: the one made-up range.
fn map_ok(lo: u64, hi: u64) -> bool {
    #[cfg(test)]
    if let Some((a, b)) = *TEST_MAPPED.lock() {
        return a <= lo && hi <= b;
    }
    crate::mem::mapped_try(lo, hi - lo)
}

/// A guest qword read that is checked against the mapping table and never waits and never queries pages.
fn map_rd(a: u64) -> Option<u64> {
    if a < 0x1_0000 || a & 7 != 0 || a.checked_add(8).is_none() || !map_ok(a, a + 8) {
        return None;
    }
    // SAFETY: the mapping table holds the page as accessible guest memory.
    Some(unsafe { std::ptr::read_volatile(a as *const u64) })
}

/// The three callers up a frame-pointer chain, every link checked by `map_rd` (as `callers`, without the page query).
fn ring_callers(ret0: u64, fp: u64) -> [u64; 3] {
    let mut out = [ret0, 0, 0];
    let mut f = fp;
    for slot in out.iter_mut().skip(1) {
        let Some(r) = map_rd(f.wrapping_add(8)) else { break };
        *slot = r;
        match map_rd(f) {
            Some(n) if n > f => f = n,
            _ => break,
        }
    }
    out
}

/// A block's header word `[user pointer - 8]`, NOT_READ when it cannot be read (or is a plausible block size no more: only the word is kept).
fn ring_header(ptr: u64) -> u64 {
    if ptr & 7 == 0 { map_rd(ptr.wrapping_sub(8)).unwrap_or(NOT_READ) } else { NOT_READ }
}

fn install_ring_hooks(p: &mut crate::patch::Patcher, ranges: &[(u64, u64)], heap: u64) {
    RING_PROBE.get_or_init(|| RingProbe { ev: Ring::new(8, RING_ONLY_CAP), tsc0: tsc(), at0: std::time::Instant::now() });
    HEAP.store(heap, Ordering::SeqCst);
    let sites: [(&str, u64, u64); 5] = [
        ("free", FREE_FN, ring_free as *const () as usize as u64),
        ("allocate epilogue", ALLOC_EPILOGUE, ring_alloc as *const () as usize as u64),
        ("deleter free loop", DELETER_LOOP, ring_deleter as *const () as usize as u64),
        ("flush (spinning caller)", FLUSH_A, ring_flush_a as *const () as usize as u64),
        ("flush (direct caller)", FLUSH_B, ring_flush_b as *const () as usize as u64),
    ];
    for (what, at, handler) in sites {
        if at == ALLOC_EPILOGUE && std::env::var("DS_HEAP_CENSUS").ok().as_deref() == Some("1") {
            crate::warn!("heap probe (ring): {what} hook skipped (DS_HEAP_CENSUS owns eboot+{at:#x}); allocations are not recorded");
            INSTALLED.lock().push((what.to_string(), at, Some("DS_HEAP_CENSUS owns the site".to_string())));
            continue;
        }
        match p.hook(at, ranges, handler, 0) {
            Ok(t) => {
                crate::info!("heap probe (ring): heap {heap:#x}, {what} hook at eboot+{at:#x} (trampoline {t:#x})");
                INSTALLED.lock().push((what.to_string(), at, None));
            }
            Err(e) => {
                crate::warn!("heap probe (ring): {what} hook at eboot+{at:#x}: {e} (the rest of the probe goes on)");
                INSTALLED.lock().push((what.to_string(), at, Some(e)));
            }
        }
    }
    RING_ON.store(true, Ordering::SeqCst);
    crate::info!("heap probe (ring): on; five hooks, one 64-byte record per event of heap {heap:#x} in a ring of {RING_ONLY_CAP}, no freed set, no page query, no log line per event");
}

/// The free function's entry: `rdi` heap, `rsi` the user pointer. Only the probed heap is recorded.
extern "sysv64" fn ring_free(regs: *const u64, _index: u32) {
    // SAFETY: the trampoline passes the 16 saved registers.
    let r = unsafe { std::slice::from_raw_parts(regs, 16) };
    let (heap, ptr) = (r[7], r[6]);
    if heap != HEAP.load(Ordering::Relaxed) || ptr == 0 {
        return;
    }
    let Some(rp) = RING_PROBE.get() else { return };
    let c = ring_callers(ret_of(r), r[5]);
    rp.ev.put(&[tsc(), EV_FREE | thread_id() << 8 | flip() << 32, ptr, ring_header(ptr), c[0], c[1], c[2], FLUSH_SEQ.load(Ordering::Relaxed)]);
}

/// The allocate epilogue: `rbx` the user pointer (0: nothing allocated), `r12` the heap or the heap + 0x20, `rbp` the allocate's frame
/// (its return address at `[rbp+8]`, the size asked for at `[rbp-0x40]`).
extern "sysv64" fn ring_alloc(regs: *const u64, _index: u32) {
    // SAFETY: the trampoline passes the 16 saved registers.
    let r = unsafe { std::slice::from_raw_parts(regs, 16) };
    let (ptr, h, heap) = (r[3], r[12], HEAP.load(Ordering::Relaxed));
    if ptr == 0 || !(h == heap || h.wrapping_sub(0x20) == heap) {
        return;
    }
    let Some(rp) = RING_PROBE.get() else { return };
    let rbp = r[5];
    // SAFETY: `rbp` is the allocate's own frame (live: the epilogue is still in it), `ptr` the block it just wrote the header of.
    let (ret0, caller_fp, ask, hdr) = unsafe { (std::ptr::read_volatile((rbp + 8) as *const u64), std::ptr::read_volatile(rbp as *const u64), std::ptr::read_volatile(rbp.wrapping_sub(0x40) as *const u64), std::ptr::read_volatile((ptr - 8) as *const u64)) };
    let c = ring_callers(ret0, caller_fp);
    rp.ev.put(&[tsc(), EV_ALLOC | thread_id() << 8 | flip() << 32, ptr, hdr, c[0], c[1], c[2], FLUSH_SEQ.load(Ordering::Relaxed) & 0xffff_ffff | (ask & 0xffff_ffff) << 32]);
}

/// The deleter's free loop: `r14` points at the queued pointer. The record carries that flush's frame-done word's slot, value and
/// expected value (the flush hook's last).
extern "sysv64" fn ring_deleter(regs: *const u64, _index: u32) {
    // SAFETY: the trampoline passes the 16 saved registers.
    let r = unsafe { std::slice::from_raw_parts(regs, 16) };
    let Some(rp) = RING_PROBE.get() else { return };
    // SAFETY: the instruction at the hook loads this very slot.
    let ptr = unsafe { std::ptr::read_volatile(r[14] as *const u64) };
    rp.ev.put(&[tsc(), EV_DELETER | thread_id() << 8 | flip() << 32, ptr, ring_header(ptr), FLUSH_SLOT.load(Ordering::Relaxed), FLUSH_VALUE.load(Ordering::Relaxed), FLUSH_EXPECT.load(Ordering::Relaxed), FLUSH_SEQ.load(Ordering::Relaxed)]);
}

extern "sysv64" fn ring_flush_a(regs: *const u64, _index: u32) {
    ring_flush(regs, 0)
}
extern "sysv64" fn ring_flush_b(regs: *const u64, _index: u32) {
    ring_flush(regs, 1)
}

/// The two flush call sites: `rbx` the render backend, its lock at `+0x920` held.
fn ring_flush(regs: *const u64, site: u64) {
    // SAFETY: the trampoline passes the 16 saved registers.
    let r = unsafe { std::slice::from_raw_parts(regs, 16) };
    let Some(rp) = RING_PROBE.get() else { return };
    let backend = r[3];
    let slot = map_rd(backend + 0x918).map_or(u32::MAX, |v| v as u32) as i32;
    let (word, value, expect) = if (0..2).contains(&slot) {
        let word = map_rd(backend + 0x8e8 + 8 * slot as u64).unwrap_or(0);
        // The word is a host address the mapping table may not hold: one page-checked read per flush.
        let value = map_rd(word).or_else(|| rd(word)).unwrap_or(NOT_READ);
        (word, value, map_rd(backend + 0x8f8 + 8 * slot as u64).unwrap_or(0))
    } else {
        (0, 0, 0)
    };
    let seq = FLUSH_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    FLUSH_SLOT.store(slot as u32 as u64, Ordering::Relaxed);
    FLUSH_VALUE.store(value, Ordering::Relaxed);
    FLUSH_EXPECT.store(expect, Ordering::Relaxed);
    let deleter = map_rd(backend + 0x928).unwrap_or(0);
    rp.ev.put(&[tsc(), EV_FLUSH | thread_id() << 8 | flip() << 32, word, value, expect, slot as u32 as u64, deleter, seq | site << 32]);
}

/// The memory a ring record names (a block: header 0x10 before the user pointer, then its size word's size; a size word that is not
/// readable or larger than 4 GiB is only the header and the first word), as [lo, hi). None for a flush record.
fn ring_span(r: &[u64; 8]) -> Option<(u64, u64)> {
    match r[1] & 0xff {
        EV_ALLOC | EV_FREE | EV_DELETER => {
            let size = if r[3] == NOT_READ || (r[3] & !7) >= 1 << 32 { 0 } else { r[3] & !7 };
            Some((r[2].wrapping_sub(0x10), r[2].saturating_add(size.max(0x10))))
        }
        _ => None,
    }
}

fn ring_callers_text(r: &[u64; 8]) -> String {
    format!("{} <- {} <- {}", code_at(r[4]), code_at(r[5]), code_at(r[6]))
}

fn ring_event_text(r: &[u64; 8], ago: &dyn Fn(u64) -> String) -> String {
    let (kind, tid, fl) = (r[1] & 0xff, (r[1] >> 8) & 0xff_ffff, r[1] >> 32);
    let hdr = if r[3] == NOT_READ { "header not read".to_string() } else { format!("header word {:#x} (size {:#x}, in-use bit {})", r[3], r[3] & !7, r[3] & IN_USE) };
    match kind {
        EV_ALLOC => format!("alloc  user pointer {:#x} {hdr}, asked {:#x}, thread {tid} flip {fl}, callers {} (flush {} was the last) {}", r[2], r[7] >> 32, ring_callers_text(r), r[7] & 0xffff_ffff, ago(r[0])),
        EV_FREE => format!("free   user pointer {:#x} {hdr}, thread {tid} flip {fl}, callers {} (flush {} was the last) {}", r[2], ring_callers_text(r), r[7], ago(r[0])),
        EV_DELETER => format!("deleter free of {:#x} {hdr}, thread {tid} flip {fl} in flush {} (frame-done word slot {} value {:#x} expected {:#x}) {}", r[2], r[7], r[4] as u32 as i32, r[5], r[6], ago(r[0])),
        _ => format!("flush {} site {} thread {tid} flip {fl}: frame-done word [{:#x}] slot {} value {:#x} expected {:#x} deleter object {:#x} {}", r[7] & 0xffff_ffff, r[7] >> 32, r[2], r[5] as u32 as i32, r[3], r[4], r[6], ago(r[0])),
    }
}

/// What the records of one block say, oldest first (`recs`: the alloc and free records of the block's user pointer, or, when it has
/// none, the ones that overlap it): the last alloc against the last free, and any free that follows a free with no alloc between.
fn ring_verdict(recs: &[[u64; 8]], exact: bool, in_tree: bool) -> Vec<String> {
    let of = |k: u64| recs.iter().rposition(|r| r[1] & 0xff == k);
    let (last_alloc, last_free) = (of(EV_ALLOC), of(EV_FREE));
    let what = |i: usize| {
        let r = &recs[i];
        format!("flip {}, thread {}, callers {}", r[1] >> 32, (r[1] >> 8) & 0xff_ffff, ring_callers_text(r))
    };
    let scope = if exact { "of exactly this user pointer" } else { "overlapping this range (no record has exactly its user pointer)" };
    let mut v = Vec::new();
    match (last_alloc, last_free) {
        (None, None) => v.push(format!("verdict: no alloc or free {scope} is held in the ring")),
        (Some(a), Some(f)) if a > f && in_tree => v.push(format!("verdict: an ALLOC {scope} came AFTER its last free ({}; the free: {}): the block was handed out while its node was still in the free tree (a double free, or a node the allocate did not remove)", what(a), what(f))),
        (Some(a), None) if in_tree => v.push(format!("verdict: an ALLOC {scope} and no free of it is held ({}): the block is in the free tree while handed out", what(a))),
        (Some(a), Some(f)) if a > f => v.push(format!("verdict: the last event {scope} is an ALLOC ({}; the free before it: {}): the block was in use at the fault", what(a), what(f))),
        (Some(a), None) => v.push(format!("verdict: the last event {scope} is an ALLOC ({}) and no free of it is held: the block was in use at the fault", what(a))),
        (a, Some(f)) if !in_tree => v.push(format!(
            "verdict: the last event {scope} is a FREE ({}) with no alloc after it{}: the block was free at the fault",
            what(f),
            a.map_or(String::new(), |a| format!(" (the alloc before it: {})", what(a)))
        )),
        (a, Some(f)) => v.push(format!(
            "verdict: the last event {scope} is a FREE ({}) with no alloc after it{}: the block is rightly in the free tree, so whoever owned it kept writing after the free (or another owner's data landed on it)",
            what(f),
            a.map_or(String::new(), |a| format!(" (the alloc before it: {})", what(a)))
        )),
    }
    // A free after a free with no alloc between: a double free.
    let mut state_free = false;
    let mut last_free_at = 0usize;
    for (i, r) in recs.iter().enumerate() {
        match r[1] & 0xff {
            EV_FREE => {
                if state_free {
                    v.push(format!("DOUBLE FREE: a free ({}) follows a free ({}) with no alloc between", what(i), what(last_free_at)));
                }
                state_free = true;
                last_free_at = i;
            }
            EV_ALLOC => state_free = false,
            _ => {}
        }
    }
    v
}

fn ticks_per_ms_at(tsc0: u64, at0: std::time::Instant, now: u64) -> f64 {
    let ns = at0.elapsed().as_nanos() as f64;
    if ns < 5.0e7 { 1.0e6 } else { now.wrapping_sub(tsc0) as f64 / (ns / 1.0e6) }
}

/// Records shown for one block at most.
const RING_SHOW: usize = 40;

/// The ring's records over the block `[lo, hi)` (`lo` its header), oldest first: every alloc, free and deleter free whose span meets
/// it, each with thread, flip, callers and, for the deleter's, the flush that did it (its frame-done word, value and expected value);
/// then the verdict (see `ring_verdict`). Reads only the ring.
fn ring_evidence(out: &mut String, rp: &RingProbe, lo: u64, hi: u64, what: &str) {
    ring_evidence_of(out, rp, lo, hi, what, true)
}

/// `ring_evidence`; `in_tree` says whether the block is expected in the free tree (the bad node's own block: the verdict reads its
/// last alloc and free against that), or not (the block below it: a live block is normal, the verdict only says what its last event was).
fn ring_evidence_of(out: &mut String, rp: &RingProbe, lo: u64, hi: u64, what: &str, in_tree: bool) {
    let now = tsc();
    let per_ms = ticks_per_ms_at(rp.tsc0, rp.at0, now);
    let ago = |t: u64| format!("{:.1} ms before the fault", now.wrapping_sub(t) as f64 / per_ms);
    let exact_ptr = lo.wrapping_add(0x10);
    let mut over: Vec<[u64; 8]> = Vec::new();
    for r in rp.ev.newest() {
        if ring_span(&r).is_some_and(|(s, e)| s < hi && lo < e) {
            over.push(r);
            if over.len() == RING_SHOW {
                break;
            }
        }
    }
    over.reverse();
    let _ = writeln!(out, "    ring: {} records written ({} held, oldest {:.0} ms before the fault); records over the {what} {lo:#x}..{hi:#x} (user pointer {exact_ptr:#x}), oldest first:", rp.ev.count(), rp.ev.held(), rp.ev.newest().last().map_or(0.0, |r| now.wrapping_sub(r[0]) as f64 / per_ms));
    if over.is_empty() {
        let _ = writeln!(out, "      none: no hooked alloc or free of the probed heap touched it in the {} held records", rp.ev.held());
    }
    let mut flushes: Vec<u64> = Vec::new();
    for r in &over {
        let _ = writeln!(out, "      {}{}", if r[2] == exact_ptr { "* " } else { "  " }, ring_event_text(r, &ago));
        if r[1] & 0xff == EV_DELETER && !flushes.contains(&r[7]) {
            flushes.push(r[7]);
            match rp.ev.newest().find(|f| f[1] & 0xff == EV_FLUSH && f[7] & 0xffff_ffff == r[7] & 0xffff_ffff) {
                Some(f) => {
                    let _ = writeln!(out, "          the flush that did it: {}", ring_event_text(&f, &ago));
                }
                None => {
                    let _ = writeln!(out, "          the flush {} that did it is no longer held", r[7]);
                }
            }
        }
    }
    let exact: Vec<[u64; 8]> = over.iter().filter(|r| r[2] == exact_ptr).copied().collect();
    let (recs, is_exact) = if exact.is_empty() { (&over, false) } else { (&exact, true) };
    let _ = writeln!(out, "      (* = exactly the user pointer {exact_ptr:#x}; the others overlap the range)");
    for l in ring_verdict(recs, is_exact, in_tree) {
        let _ = writeln!(out, "      {l}");
    }
}

/// The ring-only mode's records over guest [lo, hi) (an alloc, free or deleter free whose block span meets it), oldest first, each as
/// (rdtsc, text without a time), for the write watch's fault report (`heapwatch`: its hits and these records in one time order). The
/// newest `RING_SHOW` are held; None when the ring-only mode is off. Reads only the ring.
pub(crate) fn ring_records_over(lo: u64, hi: u64) -> Option<Vec<(u64, String)>> {
    let rp = RING_PROBE.get().filter(|_| ring_on())?;
    let mut over: Vec<[u64; 8]> = Vec::new();
    for r in rp.ev.newest() {
        if ring_span(&r).is_some_and(|(s, e)| s < hi && lo < e) {
            over.push(r);
            if over.len() == RING_SHOW {
                break;
            }
        }
    }
    over.reverse();
    Some(over.iter().map(|r| (r[0], ring_event_text(r, &|_| String::new()))).collect())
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
        Ok(Some((s, e, class, born))) => format!("covered by live window {s:#x}..{e:#x} ({class}, imported at flip {born})"),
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

/// The 16 general registers of a fault's context in encoding order (the order of the hook trampoline's saved file).
fn regs_of(c: &windows_sys::Win32::System::Diagnostics::Debug::CONTEXT) -> [u64; 16] {
    [c.Rax, c.Rcx, c.Rdx, c.Rbx, c.Rsp, c.Rbp, c.Rsi, c.Rdi, c.R8, c.R9, c.R10, c.R11, c.R12, c.R13, c.R14, c.R15]
}

/// Appends the heap evidence to a fatal report when the fault's guest pc is inside any function of the heap class's tree code (the
/// table in `heapcode`: the allocate, the best-fit search it calls, the free, the coalescing and tree helpers, the reset, growth and
/// region add; boot 10 faulted in the best-fit search at eboot+0x802cb0, boots 5 to 9 at 0x802aff and 0x80315f). The heap is the one
/// the registers name at that pc (`heapcode::locate`). The walk of the free tree runs whatever the switches are (it only reads, and
/// only at this fault); what it can say about each block depends on what is on: the probe's rings (`DS_HEAP_PROBE=<heap>`), the
/// hook records alone (`DS_HEAP_PROBE=<heap>,ring`), the memory-call trail (`DS_MEM_TRAIL`), or nothing but the tree itself.
pub fn report(ctx: &windows_sys::Win32::System::Diagnostics::Debug::CONTEXT, rip: u64, out: &mut String) {
    let Some(off) = eboot_offset(rip) else { return };
    report_at(off, &regs_of(ctx), out);
}

/// `report` for a fault at the eboot offset `off` with the registers `regs`.
fn report_at(off: u64, regs: &[u64; 16], out: &mut String) {
    let Some(hit) = crate::heapcode::locate(off, regs, &|h| rd(h.wrapping_add(ROOT)).is_some()) else { return };
    let (full, ring, trail) = (on(), ring_on(), crate::memtrail::on());
    let p = if full { PROBE.get() } else { None };
    if full && p.is_none() {
        return;
    }
    let heap = hit.heap;
    let mode = match (full, ring, trail) {
        (true, _, _) => "PROBE",
        (false, true, true) => "RING PROBE (hook records only) + TRAIL",
        (false, true, false) => "RING PROBE (hook records only)",
        (false, false, true) => "TRAIL (no hooks)",
        _ => "FAULT WALK (no probe, no trail)",
    };
    let (via, sub) = hit.via;
    let _ = writeln!(
        out,
        "  HEAP {mode}: fault at eboot+{off:#x} in {}; heap {heap:#x} (= {}{}); probed heap {:#x}{}",
        hit.func,
        crate::heapcode::reg_name(via),
        if sub == 0 { String::new() } else { format!(" - {sub:#x}") },
        HEAP.load(Ordering::Relaxed),
        if (full || ring) && HEAP.load(Ordering::Relaxed) != heap { " (NOT the heap the fault names: the rings say nothing about it)" } else { "" }
    );
    let site = crate::heapcode::walk_site(off);
    let (key, bad) = match site {
        Some((k, b)) => {
            let _ = writeln!(out, "  size searched ({}) {:#x}; node whose header was read ({}) {:#x}", crate::heapcode::reg_name(k), regs[k], crate::heapcode::reg_name(b), regs[b]);
            (Some(regs[k]), regs[b])
        }
        None => {
            let _ = writeln!(out, "  this pc is not one of the instructions that read a node's size word while descending: the whole tree is walked, no size is searched");
            (None, 0)
        }
    };
    let nil = heap + ROOT;
    match rd(nil) {
        Some(root) => {
            let _ = writeln!(out, "  tree root [{nil:#x}] = {root:#x}; [heap+0xb0] (node count) {:#x?}, [heap+0xc8] (block being inserted) {:#x?}", rd(heap + 0xb0), rd(heap + 0xc8));
            if p.is_none() {
                // The heap's chunk list head and the lock word: the memory calls over the head's chunk.
                let head = rd(heap + 0xc0);
                let _ = writeln!(out, "  [heap+0xc0] (chunk list head) {head:#x?}, [heap+0x78] (the heap's lock) {:#x?}", rd(heap + 0x78));
                if let (Some(h), true) = (head, trail) {
                    trail_lines(out, "chunk list head", h);
                }
            }
            let found = match key {
                Some(k) => walk(out, p, nil, root, k, bad),
                None => false,
            };
            if !found {
                if key.is_some() {
                    let _ = writeln!(out, "  the walk by the size searched found no bad node; walking the whole tree");
                }
                walk_all(out, p, nil, root, rd(heap + 0xb0).unwrap_or(0));
            }
        }
        None => {
            let _ = writeln!(out, "  heap object {heap:#x} unreadable");
        }
    }
    if let Some(p) = p {
        let _ = writeln!(out, "  rings: {} events recorded ({} held), {} GPU writes ({} held), {} passed waits ({} held), {} flushes", p.ev.count(), p.ev.held(), p.gpu.count(), p.gpu.held(), p.waits.count(), p.waits.held(), FLUSH_SEQ.load(Ordering::Relaxed));
    }
    if let Some(rp) = RING_PROBE.get().filter(|_| ring) {
        let _ = writeln!(out, "  ring: {} records written ({} held of {}), {} flushes", rp.ev.count(), rp.ev.held(), RING_ONLY_CAP, FLUSH_SEQ.load(Ordering::Relaxed));
        for (what, at, err) in INSTALLED.lock().iter() {
            let _ = writeln!(out, "    hook {what} at eboot+{at:#x}: {}", err.as_ref().map_or("installed".to_string(), |e| format!("NOT installed ({e})")));
        }
    }
}

/// The evidence about the block `[lo, hi)` (`lo` its header) in whatever mode is on: the probe's rings, the hook records alone, the
/// memory-call trail; none of them on says so.
fn block_ev(out: &mut String, p: Option<&Probe>, lo: u64, hi: u64, what: &str) {
    block_ev_of(out, p, lo, hi, what, true)
}

/// `block_ev`; `in_tree` as for `ring_evidence_of` (the ring's verdict only; the probe's and the trail's text are unchanged).
fn block_ev_of(out: &mut String, p: Option<&Probe>, lo: u64, hi: u64, what: &str, in_tree: bool) {
    if let Some(p) = p {
        block_evidence(out, p, lo, hi, what);
        return;
    }
    let ring = RING_PROBE.get().filter(|_| ring_on());
    if let Some(rp) = ring {
        ring_evidence_of(out, rp, lo, hi, what, in_tree);
    }
    if crate::memtrail::on() {
        trail_block(out, lo, hi, what);
    } else if ring.is_none() {
        let _ = writeln!(out, "    {what} {lo:#x}..{hi:#x}: neither DS_HEAP_PROBE nor DS_MEM_TRAIL is on, so nothing is known of its allocs, frees or memory calls");
    }
}

/// The memory-call trail's records over the address `a` (`what` names it), as indented lines.
fn trail_lines(out: &mut String, what: &str, a: u64) {
    let v = crate::memtrail::covering(a);
    if v.is_empty() {
        let _ = writeln!(out, "    memory calls over the {what} {a:#x}: none held in the trail");
    }
    for l in v {
        let _ = writeln!(out, "    memory call over the {what} {a:#x}: {l}");
    }
}

/// What the trail knows of the block `[lo, hi)` (`lo` its header) when there is no probe: the memory calls over its header, its
/// user pointer and its last byte (a call over any byte of a mapping that spans the block covers all three).
fn trail_block(out: &mut String, lo: u64, hi: u64, what: &str) {
    let _ = writeln!(out, "    {what}: no hook records this heap's own allocs and frees; the memory-call trail answers for {lo:#x}..{hi:#x}");
    trail_lines(out, &format!("{what}'s header"), lo);
    if hi > lo + 0x10 {
        trail_lines(out, &format!("{what}'s last byte"), hi - 1);
    }
}

/// The tag bits of a tree node's up link `[node+0x20]`, from the game's own tree code: the red-black tree helper at eboot+0x8034b0
/// (the one the free calls to take a node out, `call 0x8034b0` at 0x8032ed) keeps flag bits in the low two bits of the up link word and
/// strips them with `and rdx,0xfffffffffffffffc` at eboot+0x8034f7 and 0x803544 before it uses the word as the parent's address; the
/// best-fit search does the same, `and r11,0xfffffffffffffffc` at eboot+0x802d3d and `and r8,0xfffffffffffffffc` at 0x802d77, and tests
/// bit 1 (`test bl,0x2` at 0x802d63, `test r11b,0x2` at 0x802d7b); bit 0 is the colour, kept by `and r8d,0x1` at 0x8034fb and 0x803554.
/// So the parent is `[node+0x20] & !0x3`. (Boot 11's walk[1..5] carried tags 2, 1, 2, 2, 3 on a parent address with them cleared.)
const UP_TAG_MASK: u64 = 0x3;

/// The free tree's per-node checks: what a node reached by a path must satisfy. Seen on the boot-7 walk, not defined by any
/// source: the word at `+0x20` of each tree node held its parent's user pointer, with the tree's tag bits (`UP_TAG_MASK`, from the
/// game's own code) cleared, on every node above the corrupt one; the size
/// (`& !7`) of a node lies between the bounds the path gives (a child below a node whose size was searched under is no larger than
/// it, one above no smaller; inclusive, so that a bound the code does not define strictly is never judged against it). `parent` is
/// None for the root (its up link is not judged). Returns the reasons, empty when the node passes. The size word's own rule (a block
/// size at all) is `size_word_fault`.
fn node_faults(parent: Option<u64>, lo: u64, hi: u64, hdr: u64, up: u64) -> Vec<String> {
    let mut v = Vec::new();
    if let Some(par) = parent
        && up & !UP_TAG_MASK != par
    {
        v.push(format!("up link [node+0x20] = {up:#x} is not the parent {par:#x} (tag bits {:#x} cleared)", up & UP_TAG_MASK));
    }
    let size = hdr & !7;
    if size < lo || size > hi {
        v.push(format!("size word {hdr:#x} is outside the bounds the path implies ({lo:#x}..={hi:#x})"));
    }
    v
}

/// Whether guest [a, a+n) is committed readable memory, region after region (a block may span several regions of the same mapping;
/// every region queried must be committed and not no-access or guard).
fn span_committed(a: u64, n: u64) -> bool {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_GUARD, PAGE_NOACCESS, VirtualQuery};
    let Some(end) = a.checked_add(n) else { return false };
    let mut p = a;
    for _ in 0..4096 {
        if p >= end {
            return true;
        }
        // SAFETY: VirtualQuery on any address.
        let (ok, next) = unsafe {
            let mut mbi: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            let got = VirtualQuery(p as *const _, &mut mbi, std::mem::size_of::<MEMORY_BASIC_INFORMATION>()) != 0;
            (got && mbi.State == MEM_COMMIT && mbi.Protect & (PAGE_NOACCESS | PAGE_GUARD) == 0 && mbi.Protect != 0, mbi.BaseAddress as u64 + mbi.RegionSize as u64)
        };
        if !ok || next <= p {
            return false;
        }
        p = next;
    }
    true
}

/// The size rule of a free block: the size word `hdr` (`& !7`, the flags in bits 0-2) of the node `node` (the user pointer) must be a
/// block size at all. From the game's own layout (see `MIN_BLOCK` and `block_extent`): the size is at least `MIN_BLOCK` (0x28, the
/// smallest request the allocate takes, eboot+0x8026df), a multiple of 8 (the flags take bits 0-2, so `& !7` always is) and the block
/// (header 0x10 before the user pointer, then the size) must lie inside one run of committed readable memory, the chunk the heap was
/// given. A pointer as a size word, like boot 11's 0x1008b69380, ends far past any mapping. None: the size word is a block size.
fn size_word_fault(node: u64, hdr: u64) -> Option<String> {
    let size = hdr & !7;
    if size < MIN_BLOCK {
        return Some(format!("size word {hdr:#x} is below the smallest block {MIN_BLOCK:#x}"));
    }
    let lo = node.wrapping_sub(0x10);
    match node.checked_add(size) {
        Some(end) if span_committed(lo, end - lo) => None,
        Some(end) => Some(format!("size word {hdr:#x} is not a block size: the block {lo:#x}..{end:#x} is not inside committed readable memory (a chunk)")),
        None => Some(format!("size word {hdr:#x} is not a block size: the block runs past the end of the address space")),
    }
}

/// `node_faults` and `size_word_fault` together, for the node `node`.
fn all_node_faults(parent: Option<u64>, lo: u64, hi: u64, node: u64, hdr: u64, up: u64) -> Vec<String> {
    let mut v = node_faults(parent, lo, hi, hdr, up);
    v.extend(size_word_fault(node, hdr));
    v
}

/// How many nodes are still walked after the first bad one, to reach the fault's own node.
const WALK_AFTER_BAD: usize = 16;

/// The walk by the size searched. True when it named a bad node or a bad link (false: the tree along that path passed every check).
fn walk(out: &mut String, p: Option<&Probe>, nil: u64, root: u64, key: u64, bad: u64) -> bool {
    let mut node = root;
    let mut parent: Option<(u64, usize)> = None;
    let (mut lo, mut hi) = (0u64, u64::MAX);
    let mut first_bad: Option<u64> = None;
    let mut after_bad = 0usize;
    for depth in 0..WALK_MAX {
        if node == nil {
            let _ = writeln!(out, "  walk ends at the empty marker after {depth} nodes");
            return first_bad.is_some();
        }
        if first_bad.is_some() {
            after_bad += 1;
            if after_bad > WALK_AFTER_BAD && node != bad {
                let _ = writeln!(out, "  walk stopped {WALK_AFTER_BAD} nodes after the first bad node without reaching the fault's node {bad:#x}");
                return true;
            }
        }
        let readable = page_ok(node.wrapping_sub(0x10), 0x30);
        if node == bad || !readable {
            let _ = writeln!(out, "  walk: node {node:#x} (depth {depth}) {}", if readable { "is the node whose header the fault read" } else { "is not readable" });
            match parent {
                Some((par, dir)) => {
                    // The parent's extent: its size word when it passed the path's bounds, else only the header and links.
                    let psize = rd(par - 8).map_or(0, |h| h & !7);
                    let ext = if first_bad.is_none() && psize >= 0x10 { (psize + 0x10).max(0x40) } else { 0x40 };
                    bad_parent(out, p, par, dir, node, ext, first_bad == Some(par));
                }
                None => {
                    let _ = writeln!(out, "  BAD LINK: the root pointer [{nil:#x}] itself");
                }
            }
            return true;
        }
        let g = |o: u64| rd(node.wrapping_add(o)).unwrap_or(0);
        let hdr = g(0u64.wrapping_sub(8));
        let size = hdr & !7;
        let _ = writeln!(out, "  walk[{depth}] node {node:#x} size {size:#x} flags {:#x} child0 {:#x} child1 {:#x} equal {:#x} {:#x} up {:#x} mapping {}", hdr & 7, g(0), g(8), g(0x10), g(0x18), g(0x20), map_range(node).map_or("none".to_string(), |(s, n)| format!("{s:#x}+{n:#x}")));
        if first_bad.is_none() {
            let why = all_node_faults(parent.map(|(p, _)| p), lo, hi, node, hdr, g(0x20));
            if !why.is_empty() {
                first_bad = Some(node);
                first_bad_block(out, p, node, parent.map(|(q, _)| q), depth, &why, hdr, lo, hi);
            }
        }
        let dir = if key < size {
            hi = hi.min(size);
            0
        } else if key > size {
            lo = lo.max(size);
            1
        } else {
            let _ = writeln!(out, "  walk ends: equal size, the key joins this node's equal-size list");
            return first_bad.is_some();
        };
        parent = Some((node, dir));
        node = g(8 * dir as u64);
    }
    let _ = writeln!(out, "  walk stopped after {WALK_MAX} nodes (a cycle?)");
    first_bad.is_some()
}

/// The first node that fails a check: its 64 bytes, each of its six words as an address, its page and guest mapping, and its block's
/// evidence (an extent of the header and links only when its size word fails: no clamp; the fault's own parent keeps the size word
/// when no node above failed).
#[allow(clippy::too_many_arguments)]
fn first_bad_block(out: &mut String, p: Option<&Probe>, node: u64, parent: Option<u64>, depth: usize, why: &[String], hdr: u64, lo: u64, hi: u64) {
    let size = hdr & !7;
    let g = |o: u64| rd(node.wrapping_add(o)).unwrap_or(0);
    let _ = writeln!(out, "  FIRST BAD NODE: walk[{depth}] node {node:#x}: {} (the walk below it follows this node's own words)", why.join("; "));
    let ext = if node_faults(None, lo, hi, hdr, 0).is_empty() && size_word_fault(node, hdr).is_none() { size.saturating_add(0x10).max(0x40) } else { 0x40 };
    let _ = writeln!(out, "    64 bytes from {:#x} (header, size word, links); the six words after the size word as addresses:", node - 0x10);
    dump64(out, node - 0x10);
    for k in 0..6u64 {
        let w = g(8 * k);
        let _ = writeln!(out, "      [node+{:#x}] = {w:#x}: {}", 8 * k, if w >= 0x1_0000 { page_text(w) } else { "not an address".to_string() });
    }
    let _ = writeln!(out, "    block: {}", page_text(node));
    // The six words as addresses: the memory calls over each (a descriptor base or a pointer that came from a mapping).
    if p.is_none() && crate::memtrail::on() {
        for k in 0..6u64 {
            let w = g(8 * k);
            if w >= 0x1_0000 && map_range(w).is_some() {
                trail_lines(out, &format!("word [node+{:#x}]", 8 * k), w);
            }
        }
    }
    block_ev(out, p, node - 0x10, node - 0x10 + ext, "bad block");
    // The block above it in the tree, which passed every check (else it would be the first bad node): its size word is a block size, so
    // its records are looked up over its whole block.
    match parent.filter(|&par| par >= 0x1_0000 && page_ok(par - 0x10, 0x40)) {
        Some(par) => {
            let psize = rd(par - 8).map_or(0, |h| h & !7);
            let pext = if size_word_fault(par, psize).is_none() { (psize + 0x10).max(0x40) } else { 0x40 };
            let _ = writeln!(out, "    the bad node's parent in the tree: node {par:#x}, size word {:#x}", psize);
            block_ev(out, p, par - 0x10, par - 0x10 + pext, "bad node's parent block");
        }
        None => {
            let _ = writeln!(out, "    the bad node has no parent (the root, or its parent is not readable)");
        }
    }
    block_below(out, p, node);
}

/// The block below the node's block, found by the node's own prev link. The layout is the game's: the free's coalescing helper
/// (eboot+0x8032b0) takes the block start in `rsi`, reads the size word at `[rsi+8]`, the next block's header at
/// `rsi + 0x10 + (size & !7)` (0x8032c5, 0x8032ce) and the previous block by `mov rax,[rbx]` (0x80332c), whose size word it reads at
/// `[rax+8]` (0x803333) and whose user pointer it passes on as `rax+0x10` (0x80334c). So `[node-0x10]` is the header address of the
/// block below, whose user area must end exactly at this block's header. Prints that word, the size word it finds there, whether the
/// two blocks meet, and the records over the block below (the ring or the probe's, as for the bad block). A writer that overran the
/// block below, or one that wrote through a stale pointer of an earlier larger block, shows as a prev link or size word that is not a
/// block, or a block below whose end is not this header. Only at the fault; reads only.
fn block_below(out: &mut String, p: Option<&Probe>, node: u64) {
    let this = node - 0x10;
    let Some(prev) = rd(this) else {
        let _ = writeln!(out, "    block below: the prev link [{this:#x}] is not readable");
        return;
    };
    if prev < 0x1_0000 || prev & 7 != 0 || prev >= this || rd(prev + 8).is_none() {
        let _ = writeln!(out, "    block below: the prev link [{this:#x}] = {prev:#x} is not the header address of a block before this one (not an aligned readable address below it): the block's header itself is not intact");
        return;
    }
    let word = rd(prev + 8).unwrap_or(0);
    let end = prev.wrapping_add(0x10).wrapping_add(word & !7);
    let _ = writeln!(
        out,
        "    block below: prev link {prev:#x}; its size word [{:#x}] = {word:#x} (size {:#x}, flags {:#x}); its user area ends at {end:#x}: {}; {}",
        prev + 8,
        word & !7,
        word & 7,
        if end == this { "it ends exactly at this block's header (the two blocks meet)".to_string() } else { format!("this block's header is at {this:#x}: the two blocks do NOT meet ({:#x} apart)", this.wrapping_sub(end) as i64) },
        page_text(prev)
    );
    dump64(out, prev);
    block_ev_of(out, p, prev, prev + 0x18, "block below by its prev link", false);
}

/// Most nodes and most seconds the whole-tree walk spends.
const WALK_ALL_NODES: u64 = 20_000;
const WALK_ALL_SECS: u64 = 3;

/// The whole tree in pre-order (a fault at an instruction that does not name the size it searched): each node is checked as the
/// keyed walk checks it (`node_faults`: up link, size bounds from the path), a node reached twice or an unreadable child ends it as
/// a bad link, and the node count at `heap+0xb0` (plus slack) bounds it. True when it named a bad node or link.
fn walk_all(out: &mut String, p: Option<&Probe>, nil: u64, root: u64, count: u64) -> bool {
    struct Item {
        node: u64,
        parent: Option<(u64, usize)>,
        lo: u64,
        hi: u64,
        depth: usize,
    }
    let budget = count.clamp(64, WALK_ALL_NODES) + 64;
    let t0 = std::time::Instant::now();
    let mut seen: HashSet<u64> = HashSet::new();
    let mut stack = vec![Item { node: root, parent: None, lo: 0, hi: u64::MAX, depth: 0 }];
    let mut visited = 0u64;
    while let Some(it) = stack.pop() {
        if it.node == nil {
            continue;
        }
        visited += 1;
        if visited > budget || t0.elapsed().as_secs() >= WALK_ALL_SECS {
            let _ = writeln!(out, "  whole-tree walk stopped after {} nodes ({budget} allowed by the node count {count:#x}, {WALK_ALL_SECS} s)", visited - 1);
            return false;
        }
        let node = it.node;
        let readable = page_ok(node.wrapping_sub(0x10), 0x30);
        if !readable {
            let _ = writeln!(out, "  whole-tree walk: node {node:#x} (depth {}) is not readable", it.depth);
            match it.parent {
                Some((par, dir)) => {
                    let psize = rd(par - 8).map_or(0, |h| h & !7);
                    let ext = if psize >= 0x10 { (psize + 0x10).max(0x40) } else { 0x40 };
                    bad_parent(out, p, par, dir, node, ext, false);
                }
                None => {
                    let _ = writeln!(out, "  BAD LINK: the root pointer [{nil:#x}] itself");
                }
            }
            return true;
        }
        let g = |o: u64| rd(node.wrapping_add(o)).unwrap_or(0);
        let hdr = g(0u64.wrapping_sub(8));
        let mut why = all_node_faults(it.parent.map(|(q, _)| q), it.lo, it.hi, node, hdr, g(0x20));
        if !seen.insert(node) {
            why.push("the node is reached twice (the tree is not a tree)".to_string());
        }
        if !why.is_empty() {
            let _ = writeln!(out, "  whole-tree walk: {} nodes visited before this one", visited - 1);
            first_bad_block(out, p, node, it.parent.map(|(q, _)| q), it.depth, &why, hdr, it.lo, it.hi);
            return true;
        }
        let size = hdr & !7;
        stack.push(Item { node: g(8), parent: Some((node, 1)), lo: it.lo.max(size), hi: it.hi, depth: it.depth + 1 });
        stack.push(Item { node: g(0), parent: Some((node, 0)), lo: it.lo, hi: it.hi.min(size), depth: it.depth + 1 });
    }
    let _ = writeln!(out, "  whole-tree walk: {visited} nodes, every node passes its up link and size bounds (the count at heap+0xb0 is {count:#x})");
    false
}

/// The guest mapping holding `a`: (start, size).
fn map_range(a: u64) -> Option<(u64, u64)> {
    crate::mem::MEM.try_lock().and_then(|m| m.find(a).map(|v| (v.start, v.size)))
}

/// A code address as `eboot+off` (the main module) or hex; no lock beyond the module list's try-read.
pub(crate) fn code_at(a: u64) -> String {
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
        EV_GROW => format!("chunk growth (eboot+{:#x}) thread {tid} flip {fl} called from {} {}", GROW_FN, code_at(r[4]), ago(r[0])),
        EV_REGION => format!("region add (eboot+{:#x}) base {:#x} size {:#x} thread {tid} flip {fl} called from {} {}", REGION_FN, r[2], r[3], code_at(r[4]), ago(r[0])),
        EV_DESTROY => format!("destructor (eboot+{:#x}) thread {tid} flip {fl} called from {} {}", DESTROY_FN, code_at(r[4]), ago(r[0])),
        EV_RESET => format!("tree reset (eboot+{:#x}) thread {tid} flip {fl} called from {} {}", RESET_FN, code_at(r[4]), ago(r[0])),
        EV_REALLOC => format!("realloc (eboot+{:#x}) old pointer {:#x} new size {:#x} thread {tid} flip {fl} called from {} {}", REALLOC_FN, r[2], r[3], code_at(r[4]), ago(r[0])),
        _ => format!(
            "flush {seq} site {} thread {tid} flip {fl}: frame-done word [{:#x}] slot {} value {:#x} expected {:#x} deleter object {:#x} {}",
            r[7] >> 32, r[2], r[5] as u32 as i32, r[3], r[4], r[6], ago(r[0])
        ),
    }
}

fn gpu_text(r: &[u64; 8], ago: &dyn Fn(u64) -> String) -> String {
    format!("{:#x}..{:#x} {} queue {} batch {} flip {} {}", r[1], r[2], kind_name((r[3] >> 8) as u8), r[3] & 0xff, r[3] >> 16, r[4], ago(r[0]))
}

/// The fault's own report: node `par`'s child `dir` is `link`, which cannot be read as a node. `ext` is the parent block's extent in
/// bytes from its start (its size word when that is within the path's bounds, else the header and links only; never a clamped guess).
fn bad_parent(out: &mut String, p: Option<&Probe>, par: u64, dir: usize, link: u64, ext: u64, evidence_done: bool) {
    let f = |v: u64| format!("{} / {}", f32::from_bits(v as u32), f32::from_bits((v >> 32) as u32));
    let _ = writeln!(out, "  BAD LINK: node {par:#x} child[{dir}] = {link:#x} (as two f32: {}; as a 64-bit word: bits 47:0 {:#x}, bits 61:48 {}, canonical address: {})", f(link), link & 0xffff_ffff_ffff, (link >> 48) & 0x3fff, (link >> 47 == 0) || (link >> 47 == 0x1_ffff));
    let _ = writeln!(out, "    64 bytes from {:#x} (header, size word, links):", par - 0x10);
    dump64(out, par - 0x10);
    let _ = writeln!(out, "    parent block: {}", page_text(par));
    let block_end = par - 0x10 + ext;
    let _ = writeln!(out, "    parent block {:#x}..{block_end:#x}{}: {}", par - 0x10, if ext == 0x40 { " (header and links only: the size word is not trusted)" } else { "" }, window_text(par - 0x10, ext));
    let _ = writeln!(out, "    bad link value {link:#x} as an address: {} ; {}", page_text(link), window_text(link, 8));
    if p.is_none() && crate::memtrail::on() && map_range(link).is_some() {
        trail_lines(out, "bad link value", link);
    }
    if let Some(rp) = RING_PROBE.get().filter(|_| p.is_none() && ring_on()) {
        if link >= 0x1_0000 && map_range(link).is_some() {
            ring_evidence(out, rp, link, link.saturating_add(8), "bad link value's block");
        } else {
            let _ = writeln!(out, "    the bad link value {link:#x} is no address in any mapping: no block of it to look up in the ring");
        }
    }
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
    if evidence_done {
        let _ = writeln!(out, "    (this is the first bad node: its block's records are above)");
        return;
    }
    block_ev(out, p, par - 0x10, block_end, "parent block");
}

/// The records about the block `[lo, hi)` (`lo` its header): allocs, frees and deleter frees of the probed heap whose range holds or
/// touches it, the other heaps' records, the GPU writes over it before and after its last free, the waits passed since, the flush that
/// freed it, the freed set, the use-after-free and free-not-in-use lines, the frame-done word writes. `what` names it in the lines.
fn block_evidence(out: &mut String, p: &Probe, lo: u64, hi: u64, what: &str) {
    let par = lo + 0x10;
    let now = tsc();
    let per_ms = ticks_per_ms(p, now);
    let ago = |t: u64| format!("{:.1} ms before the fault", now.wrapping_sub(t) as f64 / per_ms);

    // The block's own records (alloc, free, deleter free), newest first, and records of blocks that overlap it.
    let mut own: Vec<[u64; 8]> = Vec::new();
    let mut near: Vec<[u64; 8]> = Vec::new();
    for r in p.ev.newest() {
        let kind = r[1] & 0xff;
        if kind == EV_FLUSH {
            continue;
        }
        let (ptr, size) = (r[2], r[3]);
        if ptr == par && kind != EV_REGION {
            own.push(r);
            if own.len() == 12 {
                break;
            }
        } else if near.len() < 12 {
            // The memory the record names: a block (user pointer - 0x10, the header size or size asked for, plus the header) or a
            // region added to the heap; the other kinds name no memory.
            let span = match kind {
                EV_ALLOC | EV_FREE | EV_DELETER => Some((ptr.wrapping_sub(0x10), ptr.wrapping_sub(0x10).saturating_add(size.max(0x10)))),
                EV_REGION => Some((ptr, ptr.saturating_add(size))),
                _ => None,
            };
            if span.is_some_and(|(s, e)| s < hi && lo < e) {
                near.push(r);
            }
        }
    }
    if own.is_empty() {
        let _ = writeln!(out, "    no recorded alloc, free or deleter free with exactly the {what}'s user pointer ({} events held)", p.ev.held());
    }
    for r in &own {
        let _ = writeln!(out, "    block record: {}", event_text(r, &ago));
    }
    for r in &near {
        let _ = writeln!(out, "    overlapping block record: {}", event_text(r, &ago));
    }
    // The block's last free: its own newest free or deleter free, or one of a block that holds it, whichever is newer.
    let freed_at = own.iter().chain(near.iter()).filter(|r| matches!(r[1] & 0xff, EV_FREE | EV_DELETER)).map(|r| r[0]).max();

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
    let (mut in_window, mut in_ring, mut shown, mut after, mut before) = (0, 0, 0, 0, 0);
    for (k, r) in p.gpu.newest().enumerate() {
        if r[1] < hi && lo < r[2] {
            in_ring += 1;
            if k < GPU_WINDOW {
                in_window += 1;
            }
            match freed_at {
                Some(t) if r[0] >= t => after += 1,
                Some(_) => before += 1,
                None => {}
            }
            if shown < 12 {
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
    let _ = writeln!(out, "    GPU writes touching the {what}: {in_window} of the last {} recorded, {in_ring} of the {} held ({after} after its last free, {before} before it)", GPU_WINDOW.min(p.gpu.held() as usize), p.gpu.held());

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
    let flush_seq = own.iter().find(|r| r[1] & 0xff == EV_DELETER).map(|d| d[7] & 0xffff_ffff);
    extras(out, p, lo, hi, &ago, flush_seq);
}

fn timeline_text(done: &[u64; MAXQ], last: &[u64; MAXQ]) -> String {
    let q: Vec<String> = (0..MAXQ).filter(|&i| done[i] != 0 || last[i] != 0).map(|i| format!("q{i} done {} recorded {}", done[i], last[i])).collect();
    if q.is_empty() { "no queue has recorded work".to_string() } else { q.join(", ") }
}

/// The probe's other evidence about the block `[lo, hi)`: the hooks, the other heaps' records over it, the freed set, the
/// use-after-free lines, the frame-done word's writes and the queues' timeline at the freeing flush.
fn extras(out: &mut String, p: &Probe, lo: u64, hi: u64, ago: &dyn Fn(u64) -> String, flush_seq: Option<u64>) {
    let hooks = INSTALLED.lock();
    for (what, at, err) in hooks.iter() {
        let _ = writeln!(out, "    hook {what} at eboot+{at:#x}: {}", err.as_ref().map_or("installed".to_string(), |e| format!("NOT installed ({e})")));
    }
    drop(hooks);
    let mut shown = 0;
    for r in p.other.newest() {
        let (kind, tid, fl) = (r[1] & 0xff, (r[1] >> 8) & 0xff_ffff, r[1] >> 32);
        let (heap, ptr, size) = (r[2], r[3], r[4]);
        let (s, e) = if kind == EV_REGION { (ptr, ptr.saturating_add(size)) } else { (ptr.wrapping_sub(0x10), ptr.saturating_add(size)) };
        if kind != EV_ALLOC && kind != EV_FREE && kind != EV_REGION || e <= s || !(s < hi && lo < e) {
            continue;
        }
        let name = match kind {
            EV_ALLOC => "alloc",
            EV_FREE => "free",
            _ => "region add",
        };
        let _ = writeln!(out, "    other heap {heap:#x} {name}: {s:#x}..{e:#x} thread {tid} flip {fl} from {} {}", code_at(r[5]), ago(r[0]));
        shown += 1;
        if shown == 8 {
            break;
        }
    }
    if shown == 0 {
        let _ = writeln!(out, "    no other heap of the class recorded an alloc, free or region over the block ({} records held)", p.other.held());
    }
    let freed = FREED.lock();
    match overlap(&freed, lo, hi) {
        Some((s, f)) => {
            let per_ms = ticks_per_ms(p, tsc());
            let _ = writeln!(out, "    freed set: {s:#x}..{:#x} {}", f.end, via_text(&f, tsc(), per_ms));
        }
        None => {
            let _ = writeln!(out, "    freed set: nothing freed since its last alloc overlaps the block");
        }
    }
    let _ = writeln!(out, "    freed set holds {} blocks; {}", freed.len(), uaf_summary());
    drop(freed);
    let _ = writeln!(out, "    frees of memory already freed: {} ({} lines kept)", NOT_IN_USE_HITS.load(Ordering::Relaxed), NOT_IN_USE_TEXT.lock().len());
    for l in NOT_IN_USE_TEXT.lock().iter().take(8) {
        let _ = writeln!(out, "    {l}");
    }
    for l in UAF_TEXT.lock().iter().take(8) {
        let _ = writeln!(out, "    use after free: {l}");
    }
    let snaps = FLUSH_SNAPS.lock();
    if let Some(sn) = flush_seq.and_then(|q| snaps.iter().find(|s| s.seq == q)) {
        let _ = writeln!(out, "    queues' timeline at the freeing flush {} (flip {}): {}", sn.seq, sn.flip, timeline_text(&sn.done, &sn.last));
    }
    drop(snaps);
    let q = FDW.lock();
    let mut n = 0;
    for r in q.iter().rev() {
        let st = match r.stage {
            WordStage::Booked => "booked by the reader".to_string(),
            WordStage::Written { gpu: true } => "written by the batch's command stream (device), seen complete when the engine ran its effect".to_string(),
            WordStage::Written { gpu: false } => "written by the completion thread after the batch finished on the device".to_string(),
        };
        let behind = if r.slot < MAXQ { r.done[r.slot] >= r.batch.saturating_sub(1) } else { false };
        let _ = writeln!(
            out,
            "    frame-done word {:#x} = {:#x} {st}: queue slot {} batch {} (queue's finished value {}, {}) flip {} thread {} {}; command {}; timeline: {}",
            r.addr, r.value, r.slot, r.batch, if r.slot < MAXQ { r.done[r.slot] } else { 0 }, if behind { "everything ahead of the batch had finished" } else { "work ahead of the batch had NOT finished" }, r.flip, r.tid, ago(r.tsc), kind_cmd_text(&r.cmd), timeline_text(&r.done, &r.last)
        );
        n += 1;
        if n == 12 {
            break;
        }
    }
    if n == 0 {
        let _ = writeln!(out, "    no write of a frame-done word recorded (words known: {:#x?})", FDW_ADDR.iter().map(|w| w.load(Ordering::Relaxed)).collect::<Vec<_>>());
    }
}

/// TSC ticks per millisecond, from the ticks and the clock since the probe was installed (1 GHz if too little time passed).
fn ticks_per_ms(p: &Probe, now: u64) -> f64 {
    ticks_per_ms_at(p.tsc0, p.at0, now)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Serialises the tests that set the process-wide switches (heap, mapped range, ring mode) the hooks and the report read.
    static MODE_LOCK: Mutex<()> = Mutex::new(());

    /// Removes the freed-set entries over `[lo, hi)` when the test ends, also when an assert fails: a later test's block
    /// can sit at the address of a Vec this test freed, and must not find it still listed as freed.
    struct FreedRange(u64, u64);
    impl Drop for FreedRange {
        fn drop(&mut self) {
            freed_clear(self.0, self.1);
        }
    }

    #[test]
    fn the_ring_switch_is_the_address_with_ring() {
        assert_eq!(parse_switch("102097fe00"), Some((0x10_2097_fe00, false)));
        assert_eq!(parse_switch("102097fe00,ring"), Some((0x10_2097_fe00, true)));
        assert_eq!(parse_switch(" 0x102097FE00 , ring "), Some((0x10_2097_fe00, true)));
        assert_eq!(parse_switch("102097fe00,full"), None, "an unknown mode keeps the probe off");
        assert_eq!(parse_switch("102097fe00,"), None);
        assert_eq!(parse_switch("ring"), None);
        assert_eq!(parse_switch(",ring"), None);
        assert_eq!(parse_switch("1,ring"), None, "not an address");
    }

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
        put(&mut mem, b + 0x20, a); // B's up link: its parent A (a node that passes every check)
        let bad = f32::to_bits(1.42) as u64 | (f32::to_bits(74.7) as u64) << 32;
        put(&mut mem, b + 8, bad); // child1 of B: two floats
        let p = Probe { ev: Ring::new(8, 1 << 10), gpu: Ring::new(5, 1 << 10), waits: Ring::new(5, 1 << 8), other: Ring::new(6, 1 << 8), tsc0: tsc(), at0: std::time::Instant::now() };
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
        walk(&mut out, Some(&p), nil, a, 0x400, bad);
        assert!(out.contains(&format!("walk[0] node {a:#x} size 0x100")), "{out}");
        assert!(out.contains(&format!("walk[1] node {b:#x} size 0x200")), "{out}");
        assert!(out.contains(&format!("BAD LINK: node {b:#x} child[1] = {bad:#x}")), "{out}");
        assert!(!out.contains("FIRST BAD NODE"), "every node passed its checks: {out}");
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
        walk(&mut out, Some(&p), nil, a, 0x100, 0xdead);
        assert!(out.contains("equal size"), "{out}");
        let mut out = String::new();
        walk(&mut out, Some(&p), nil, a, 0x50, 0xdead);
        assert!(out.contains("walk ends at the empty marker after 1 nodes"), "{out}");
    }

    /// The diagnosis' case: a node above the one the fault read is already corrupt (its up link is not its parent and its size
    /// word is the float 1.0, outside the bounds the path implies). The walk names that node and reports its block (extent: the
    /// header and links only, no clamped size), the allocation that holds it, and the GPU write over it after the holder's free.
    #[test]
    fn the_walk_names_the_first_node_that_fails_its_checks() {
        let mut mem = vec![0u64; 0x800];
        let base = mem.as_mut_ptr() as u64;
        let heap = base;
        let nil = heap + ROOT;
        let (r, a, b, c) = (base + 0x400, base + 0x500, base + 0x600, base + 0x700);
        let put = |mem: &mut Vec<u64>, addr: u64, v: u64| mem[((addr - base) / 8) as usize] = v;
        put(&mut mem, nil, r);
        // R (size 0x1000) -> child0 A (0x100) -> child1 B (0x200) -> child1 C: the key 0x400 goes left at R and right at A and B,
        // so C must lie in 0x200..=0x1000.
        put(&mut mem, r - 8, 0x1000);
        put(&mut mem, r, a);
        put(&mut mem, r + 8, nil);
        put(&mut mem, a - 8, 0x100);
        put(&mut mem, a, nil);
        put(&mut mem, a + 8, b);
        put(&mut mem, a + 0x20, r);
        put(&mut mem, b - 8, 0x200);
        put(&mut mem, b, nil);
        put(&mut mem, b + 8, c);
        put(&mut mem, b + 0x20, a);
        // C: the size word is 1.0f32 and the up link a pointer into R's own range; its child words are pointers.
        let one = f32::to_bits(1.0) as u64;
        put(&mut mem, c - 8, one);
        put(&mut mem, c, one);
        put(&mut mem, c + 8, one);
        put(&mut mem, c + 0x20, r + 0x20);
        let p = Probe { ev: Ring::new(8, 1 << 10), gpu: Ring::new(5, 1 << 10), waits: Ring::new(5, 1 << 8), other: Ring::new(6, 1 << 8), tsc0: tsc(), at0: std::time::Instant::now() };
        // An allocation of 0x800 bytes at c - 0x200 holds C's block; it was freed; then a shader wrote C's header.
        let holder = c - 0x200;
        p.ev.put(&[tsc(), EV_ALLOC | 5 << 8 | 40 << 32, holder, 0x800, 0xa1, 0xa2, 0xa3, 6]);
        p.ev.put(&[tsc(), EV_FREE | 77 << 8 | 41 << 32, holder, 0x800, 0xf1, 0xf2, 0xf3, 7]);
        p.gpu.put(&[tsc(), c - 0x10, c + 0x20, 2 | (KIND_SHADER as u64) << 8 | 3 << 16, 43]);
        p.gpu.put(&[tsc(), 0x7e7e000, 0x7e7e100, 1 | (KIND_SHADER as u64) << 8 | 3 << 16, 43]);
        let mut out = String::new();
        // The fault read C's child0, which is the word 1.0 as an address.
        walk(&mut out, Some(&p), nil, r, 0x400, one);
        assert!(out.contains(&format!("FIRST BAD NODE: walk[3] node {c:#x}")), "{out}");
        assert!(out.contains(&format!("up link [node+0x20] = {:#x} is not the parent {b:#x}", r + 0x20)), "{out}");
        assert!(out.contains("size word 0x3f800000 is outside the bounds the path implies (0x200..=0x1000)"), "{out}");
        assert!(!out.contains("FIRST BAD NODE: walk[1]") && !out.contains("FIRST BAD NODE: walk[2]"), "the nodes above passed: {out}");
        assert!(out.contains("no other heap of the class") || out.contains("other heap"), "{out}");
        assert!(out.contains("overlapping block record: alloc user pointer") && out.contains("overlapping block record: free"), "{out}");
        assert!(out.contains("AFTER the block's last free") && !out.contains("0x7e7e000"), "{out}");
        assert!(out.contains("GPU writes touching the bad block: 1 of the last 2 recorded, 1 of the 2 held (1 after its last free, 0 before it)"), "{out}");
        // The fault's own node is reported once, its evidence not repeated.
        assert!(out.contains(&format!("BAD LINK: node {c:#x} child[0] = {one:#x}")) && out.contains("this is the first bad node"), "{out}");
        assert!(out.contains("header and links only: the size word is not trusted"), "{out}");
        // The holder covers the bad node's block and its parent B's block: one record under each (the parent's is new in round 11).
        assert_eq!(out.matches("overlapping block record: alloc").count(), 2, "{out}");
        assert!(out.contains("records over") || out.contains("bad node's parent block"), "{out}");
        // The node checks alone: a root is not judged on its up link, and the bounds are inclusive.
        assert!(node_faults(None, 0, u64::MAX, 0x100 | 1, 0xdead).is_empty());
        assert!(node_faults(Some(0x10), 0x100, 0x100, 0x100, 0x10).is_empty());
        assert_eq!(node_faults(Some(0x10), 0x100, 0x200, 0x300, 0x20).len(), 2);
    }

    /// With the probe off (no hook, no ring) the same walk runs and answers each named block from the memory-call trail: the first bad
    /// node, its words as addresses, its block's header and the chunk-list head, with no allocator record claimed.
    #[test]
    fn the_hookless_walk_answers_from_the_memory_call_trail() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::the_hookless_walk_answers_from_the_memory_call_trail")) {
            return;
        }
        let _t = crate::memtrail::TEST_LOCK.lock();
        let _m = (MODE_LOCK.lock(), crate::mem::test_state::MEM_BODY.lock());
        crate::memtrail::test_set_on(true);
        let mut mem = vec![0u64; 0x800];
        let base = mem.as_mut_ptr() as u64;
        let nil = base + ROOT;
        let (r, a, c) = (base + 0x400, base + 0x500, base + 0x700);
        let put = |mem: &mut Vec<u64>, addr: u64, v: u64| mem[((addr - base) / 8) as usize] = v;
        put(&mut mem, nil, r);
        put(&mut mem, r - 8, 0x1000);
        put(&mut mem, r, a);
        put(&mut mem, r + 8, nil);
        // A: its size word is the float 1.0 and its up link is not R: the first bad node; its first word points into the test's memory.
        put(&mut mem, a - 8, f32::to_bits(1.0) as u64);
        put(&mut mem, a, c);
        put(&mut mem, a + 8, nil);
        put(&mut mem, a + 0x20, r + 0x20);
        crate::memtrail::test_record(a - 0x20, a + 0x20, "unmap 'batch' hookless-test-marker");
        let mut out = String::new();
        walk(&mut out, None, nil, r, 0x400, 1);
        assert!(out.contains(&format!("FIRST BAD NODE: walk[1] node {a:#x}")), "{out}");
        assert!(out.contains("no hook records this heap's own allocs and frees"), "{out}");
        assert!(out.contains("memory call over the bad block's header") && out.contains("hookless-test-marker"), "{out}");
        assert!(!out.contains("block record") && !out.contains("GPU writes touching"), "{out}");
        crate::memtrail::test_set_on(false);
    }

    /// The freed set: a block freed, a hole carved by an alloc inside it, the overlap queries and the edges.
    #[test]
    fn the_freed_set_keeps_disjoint_blocks_and_an_alloc_carves_them() {
        let f = |end: u64| Freed { end, flip: 7, tid: 1, heap: 0x55, via: Via::HeapFree, tsc: 0 };
        let mut m: BTreeMap<u64, Freed> = BTreeMap::new();
        carve(&mut m, 100, 200);
        m.insert(100, f(200));
        assert_eq!(overlap(&m, 150, 151).map(|e| e.0), Some(100));
        assert!(overlap(&m, 200, 300).is_none(), "the end is exclusive");
        assert!(overlap(&m, 0, 100).is_none());
        // An alloc of [150, 160): the block is cut in two.
        carve(&mut m, 150, 160);
        assert_eq!(m.iter().map(|(s, f)| (*s, f.end)).collect::<Vec<_>>(), vec![(100, 150), (160, 200)]);
        assert!(overlap(&m, 150, 160).is_none());
        assert_eq!(overlap(&m, 155, 170).map(|e| e.0), Some(160), "a range over the hole and the right part hits the right part");
        // A free that covers both and more replaces them.
        carve(&mut m, 90, 210);
        m.insert(90, f(210));
        assert_eq!(m.len(), 1);
        // An alloc across the left edge trims it.
        carve(&mut m, 50, 100);
        assert_eq!(m.iter().map(|(s, f)| (*s, f.end)).collect::<Vec<_>>(), vec![(100, 210)]);
    }

    /// One line per (command, range), the command and the descriptor named, a second identical hit silent, a new command a new line.
    #[test]
    fn a_gpu_write_to_freed_memory_logs_one_line_per_command_and_range() {
        let _m = (MODE_LOCK.lock(), crate::mem::test_state::MEM_BODY.lock());
        let (lo, hi) = (0x7a00_0000_0000u64, 0x7a00_0001_0000u64);
        let _freed = FreedRange(lo, hi);
        freed_note(lo, hi, 0x1234, Via::Deleter(9));
        let cmd = Cmd { what: "dispatch", queue: 3, submit: 11, seq: 99, opcode: 0x15, packet: 0x1_2345_6780, number: 4, program: 0xabc };
        CMD.with(|c| c.set(cmd));
        let desc = Desc { range: (lo + 0x100, 0x2d0), res: 2, binding: 5, words: [0x1111, 0x2222, 0x2d0, 0x3333, 0, 0, 0, 0], n: 4, addr: 0x1_0000_0040, how: "w0: dword at 0x100000040 [read now through the arena]".into() };
        DESCS.with(|d| d.borrow_mut().push(desc));
        let before = UAF_TEXT.lock().len();
        uaf_check(lo + 0x100, lo + 0x3d0, 0, KIND_SHADER, 77);
        uaf_check(lo + 0x100, lo + 0x3d0, 0, KIND_SHADER, 77);
        let lines: Vec<String> = UAF_TEXT.lock()[before..].to_vec();
        assert_eq!(lines.len(), 1, "{lines:?}");
        let l = &lines[0];
        assert!(l.contains("shader write 0x7a") && l.contains("batch 77") && l.contains("deferred deleter (flush 9)") && l.contains("heap object 0x1234"), "{l}");
        assert!(l.contains("opcode 0x15 DISPATCH_DIRECT at guest 0x123456780") && l.contains("program 0xabc") && l.contains("submission 11"), "{l}");
        assert!(l.contains("resource 2 binding 5") && l.contains("00001111 00002222 000002d0 00003333") && l.contains("at guest 0x100000040") && l.contains("read now through the arena"), "{l}");
        // The next flip's command (another submission): a new line. An alloc of the block ends the hits.
        CMD.with(|c| c.set(Cmd { submit: 12, ..cmd }));
        uaf_check(lo + 0x100, lo + 0x3d0, 0, KIND_SHADER, 78);
        assert_eq!(UAF_TEXT.lock().len(), before + 2);
        freed_clear(lo, hi);
        CMD.with(|c| c.set(Cmd { submit: 13, ..cmd }));
        uaf_check(lo + 0x100, lo + 0x3d0, 0, KIND_SHADER, 79);
        assert_eq!(UAF_TEXT.lock().len(), before + 2, "memory handed out again is no use after free");
        DESCS.with(|d| d.borrow_mut().clear());
        CMD.with(|c| c.set(Cmd::NONE));
    }

    /// The frame-done word's writes: the timeline of every queue at the booking and at the write, the word only.
    #[test]
    fn a_frame_done_word_write_records_the_timeline_of_every_queue() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::a_frame_done_word_write_records_the_timeline_of_every_queue")) {
            return;
        }
        let _ = PROGRESS.set(Box::new(|s| 100 + s as u64));
        FDW_ADDR[0].store(0x6b00_0000_0010, Ordering::Relaxed);
        LAST_BATCH[2].fetch_max(55, Ordering::Relaxed);
        assert!(is_fdw(0x6b00_0000_0010) && is_fdw(0x6b00_0000_0014), "either half of the 64-bit word");
        assert!(!is_fdw(0x6b00_0000_0018));
        CMD.with(|c| c.set(Cmd { what: "cp release_mem", opcode: 0x49, packet: 0x9000, ..Cmd::NONE }));
        word_record(WordStage::Booked, 0x6b00_0000_0010, 0x3be, 2, 55);
        word_record(WordStage::Written { gpu: false }, 0x6b00_0000_0010, 0x3be, 2, 55);
        let q = FDW.lock();
        let last = q.back().unwrap();
        assert_eq!((last.stage, last.addr, last.value, last.slot, last.batch), (WordStage::Written { gpu: false }, 0x6b00_0000_0010, 0x3be, 2, 55));
        assert_eq!(last.done[2], 102);
        assert_eq!(last.last[2], 55);
        let booked = q.iter().rev().nth(1).unwrap();
        assert_eq!(booked.stage, WordStage::Booked);
        assert_eq!(booked.cmd.opcode, 0x49, "the booking names the packet that wrote it");
        assert_eq!(last.cmd.opcode, 0, "the completion thread has no packet");
        drop(q);
        CMD.with(|c| c.set(Cmd::NONE));
    }

    /// The world lock's call sites: takes, waits, and the wait charged to the holder.
    #[test]
    fn the_world_lock_sites_are_ranked_by_wait_and_by_holding() {
        #[track_caller]
        fn here() -> Loc {
            std::panic::Location::caller()
        }
        let a = here();
        let b = here();
        world_taken(a);
        world_taken(a);
        let holder = world_holder();
        assert_eq!(holder, a as *const _ as usize);
        world_waited(b, 5_000, holder);
        world_waited(b, 7_000, holder);
        let t = sites_text();
        assert!(t.contains("world_sites_by_wait=[") && t.contains("wait_ms=12") && t.contains("contended=2"), "{t}");
        assert!(t.contains("made_others_wait_ms=12 waits=2"), "{t}");
    }

    /// A freed range comes only from a header the heap's layout allows: boot 8's bad words, whatever their low bits, enter nothing.
    #[test]
    fn a_freed_range_needs_a_header_the_layout_allows() {
        let mapped = |lo: u64, hi: u64| 0x1000_0000 <= lo && hi <= 0x1000_0000 + 0x10_0000;
        let ptr = 0x1000_4000u64;
        // A block in use of 0x80 bytes: header 0x10 before the user pointer to the end of the user area.
        assert_eq!(block_extent(ptr, Some(0x81), &mapped), Ok((ptr - 0x10, ptr + 0x80)));
        // The tail flag (0x4) does not change the size.
        assert_eq!(block_extent(ptr, Some(0x85), &mapped), Ok((ptr - 0x10, ptr + 0x80)));
        assert_eq!(block_extent(ptr, Some(MIN_BLOCK | 1), &mapped), Ok((ptr - 0x10, ptr + MIN_BLOCK)));
        assert_eq!(block_extent(ptr, Some(0x20 | 1), &mapped), Err(Refusal::SizeBelowMin));
        // Boot 8's bad words as they stood (in-use bit clear) and with the bit set: none enters.
        for w in [0xf_0000_0008u64, 0xff_00ff_00ff_00f8, 0x0] {
            assert!(block_extent(ptr, Some(w), &mapped).is_err(), "{w:#x}");
            assert!(block_extent(ptr, Some(w | 1), &mapped).is_err(), "{:#x}", w | 1);
        }
        assert_eq!(block_extent(ptr, Some(0xf_0000_0008), &mapped), Err(Refusal::NotInUse));
        assert_eq!(block_extent(ptr, Some(0xf_0000_0009), &mapped), Err(Refusal::SizePastMapping));
        assert_eq!(block_extent(ptr, Some(0xff_00ff_00ff_00f9), &mapped), Err(Refusal::SizePastMapping));
        assert_eq!(block_extent(ptr, Some(0x1), &mapped), Err(Refusal::SizeBelowMin));
        assert_eq!(block_extent(ptr, Some(0x0), &mapped), Err(Refusal::NotInUse));
        // A size that wraps the address space, an unreadable header, a pointer that is not 8-aligned user memory.
        assert_eq!(block_extent(u64::MAX - 7, Some(0x1000 | 1), &mapped), Err(Refusal::SizePastMapping));
        assert_eq!(block_extent(ptr, None, &mapped), Err(Refusal::HeaderUnreadable));
        assert_eq!(block_extent(ptr + 4, Some(0x81), &mapped), Err(Refusal::HeaderUnreadable));
        assert_eq!(block_extent(0x100, Some(0x81), &mapped), Err(Refusal::HeaderUnreadable));
        // A block that starts in the mapping and ends past it.
        assert_eq!(block_extent(0x1000_0000 + 0x10_0000 - 0x40, Some(0x80 | 1), &mapped), Err(Refusal::SizePastMapping));
    }

    /// The hook handlers on made-up registers and a made-up render backend: what each one stores.
    #[test]
    fn the_hooks_store_what_the_diagnosis_names() {
        let _m = (MODE_LOCK.lock(), crate::mem::test_state::MEM_BODY.lock());
        let p = PROBE.get_or_init(|| Probe { ev: Ring::new(8, RING), gpu: Ring::new(5, 1 << 10), waits: Ring::new(5, 1 << 8), other: Ring::new(6, 1 << 8), tsc0: tsc(), at0: std::time::Instant::now() });
        let mut mem = vec![0u64; 0x1000];
        let base = mem.as_mut_ptr() as u64;
        let _freed = FreedRange(base, base + 8 * 0x1000);
        let at = |i: usize| base + 8 * i as u64;
        *TEST_MAPPED.lock() = Some((base, base + 8 * 0x1000));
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
        // A free of a block whose header lacks the in-use bit (bit 0x4, the tail flag, is not it) is named at once, with the callers.
        let h0 = NOT_IN_USE_HITS.load(Ordering::Relaxed);
        let t0 = NOT_IN_USE_TEXT.lock().len();
        let loose = at(0x500);
        mem[0x4ff] = 0x80 | 4; // header: size 0x80, tail flag set, in-use bit clear
        let mut regs = [0u64; 16];
        regs[4] = at(0x30) - 0xd8;
        regs[5] = at(0x40);
        regs[6] = loose;
        regs[7] = heap;
        free_entry(regs.as_ptr(), 0);
        assert_eq!(NOT_IN_USE_HITS.load(Ordering::Relaxed), h0 + 1);
        let line = NOT_IN_USE_TEXT.lock()[t0].clone();
        assert!(line.contains("free of a block not in use") && line.contains(&format!("user pointer {loose:#x} header word 0x84")) && line.contains("(the probed heap)"), "{line}");
        assert!(line.contains("callers 0xaaaa <- 0xbbbb <- 0xcccc") || line.contains("<- 0xbbbb"), "{line}");
        // A block in use is not named; a pointer that cannot be read is not either.
        mem[0x4ff] = 0x80 | 1;
        free_entry(regs.as_ptr(), 0);
        regs[6] = 0x1234;
        free_entry(regs.as_ptr(), 0);
        assert_eq!(NOT_IN_USE_HITS.load(Ordering::Relaxed), h0 + 1);
        // The in-use free of `loose` above (header 0x81: size 0x80) entered the freed set with its header's size.
        assert_eq!(overlap(&FREED.lock(), loose, loose + 1).map(|e| (e.0, e.1.end)), Some((loose - 0x10, loose + 0x80)));
        // The deleter's record names no allocator: counted under heap object 0, enters no range, and is no double free.
        let d0 = NO_RANGE_BY_KIND[0].load(Ordering::Relaxed);
        let mut regs = [0u64; 16];
        regs[14] = at(0x20);
        deleter_free(regs.as_ptr(), 0);
        deleter_free(regs.as_ptr(), 0);
        assert_eq!(NO_RANGE_BY_KIND[0].load(Ordering::Relaxed), d0 + 2);
        assert_eq!(NOT_IN_USE_HITS.load(Ordering::Relaxed), h0 + 1, "the deleter's record is no second free");
        assert!(NO_RANGE_BY_HEAP.lock().get(&0).is_some_and(|c| c[0] >= 2));
        // A free whose header is not in use enters nothing: counted as a refusal under its heap.
        let n0 = NO_RANGE_BY_KIND[2].load(Ordering::Relaxed);
        let loose2 = at(0x600);
        mem[0x5ff] = 0x80 | 4;
        regs[6] = loose2;
        regs[7] = heap;
        regs[4] = at(0x30) - 0xd8;
        regs[5] = at(0x40);
        free_entry(regs.as_ptr(), 0);
        assert_eq!(NO_RANGE_BY_KIND[2].load(Ordering::Relaxed), n0 + 1);
        assert!(overlap(&FREED.lock(), loose2, loose2 + 1).is_none());
        *TEST_MAPPED.lock() = None;
    }
    /// The ring-only hooks on made-up registers and a made-up render backend: each stores one 8-word record, another heap's free
    /// stores nothing, a header outside the mapping table is NOT_READ, and nothing is queried or logged (the freed set stays empty).
    #[test]
    fn the_ring_hooks_store_one_record_per_event_and_nothing_else() {
        let _m = (MODE_LOCK.lock(), crate::mem::test_state::MEM_BODY.lock());
        let rp = RING_PROBE.get_or_init(|| RingProbe { ev: Ring::new(8, 1 << 10), tsc0: tsc(), at0: std::time::Instant::now() });
        let mut mem = vec![0u64; 0x1000];
        let base = mem.as_mut_ptr() as u64;
        // An earlier test's freed entries over this Vec's address (it was freed, and this Vec can be placed there) are not this test's:
        // it proves the ring hooks add none of their own, so it starts from a range with none.
        freed_clear(base, base + 8 * 0x1000);
        let at = |i: usize| base + 8 * i as u64;
        *TEST_MAPPED.lock() = Some((base, base + 8 * 0x1000));
        let heap = at(0x800);
        HEAP.store(heap, Ordering::SeqCst);
        // A render backend at mem[0x100..]: slot 1, its frame-done word at mem[0x50], expected 9, the deleter object 0x7700.
        let backend = at(0x100);
        mem[0x50] = 9;
        mem[0x100 + 0x918 / 8] = 1;
        mem[0x100 + (0x8e8 + 8) / 8] = at(0x50);
        mem[0x100 + (0x8f8 + 8) / 8] = 9;
        mem[0x100 + 0x928 / 8] = 0x7700;
        let seq0 = FLUSH_SEQ.load(Ordering::Relaxed);
        let mut regs = [0u64; 16];
        regs[3] = backend;
        ring_flush(regs.as_ptr(), 1);
        let r = rp.ev.newest().next().unwrap();
        assert_eq!(r[1] & 0xff, EV_FLUSH);
        assert_eq!((r[2], r[3], r[4], r[5], r[6]), (at(0x50), 9, 9, 1, 0x7700));
        assert_eq!(r[7], (seq0 + 1) | 1 << 32);
        // The deleter's loop: r14 points at the queued pointer; its header is read through the mapping table.
        let user = at(0x400);
        mem[0x3ff] = 0x80 | 1;
        mem[0x20] = user;
        let mut regs = [0u64; 16];
        regs[14] = at(0x20);
        ring_deleter(regs.as_ptr(), 0);
        let r = rp.ev.newest().next().unwrap();
        assert_eq!((r[1] & 0xff, r[2], r[3], r[4], r[5], r[6], r[7]), (EV_DELETER, user, 0x81, 1, 9, 9, seq0 + 1));
        // The free entry of the probed heap: the pointer, its header word and the three callers; another heap records nothing.
        mem[0x30] = 0xaaaa;
        mem[0x40] = at(0x44);
        mem[0x41] = 0xbbbb;
        mem[0x44] = 0;
        mem[0x45] = 0xcccc;
        let mut regs = [0u64; 16];
        regs[4] = at(0x30) - 0xd8;
        regs[5] = at(0x40);
        regs[6] = user;
        regs[7] = heap;
        let n = rp.ev.count();
        ring_free(regs.as_ptr(), 0);
        assert_eq!(rp.ev.count(), n + 1);
        let r = rp.ev.newest().next().unwrap();
        assert_eq!((r[1] & 0xff, r[2], r[3], r[4], r[5], r[6]), (EV_FREE, user, 0x81, 0xaaaa, 0xbbbb, 0xcccc));
        regs[7] = heap + 8;
        ring_free(regs.as_ptr(), 0);
        assert_eq!(rp.ev.count(), n + 1, "another heap's free is not recorded");
        // A pointer the mapping table does not hold: the record is made with the header NOT_READ and no caller beyond the first.
        regs[7] = heap;
        regs[6] = 0x7000_0000;
        regs[5] = 0x7000_0100;
        ring_free(regs.as_ptr(), 0);
        let r = rp.ev.newest().next().unwrap();
        assert_eq!((r[2], r[3], r[4], r[5], r[6]), (0x7000_0000, NOT_READ, 0xaaaa, 0, 0));
        // The allocate epilogue: rbx the block, r12 the heap + 0x20, the allocate's frame above rbp.
        let frame = 0x200;
        mem[frame] = at(frame + 6);
        mem[frame + 1] = 0xd1;
        mem[frame + 6] = 0;
        mem[frame + 7] = 0xd2;
        mem[frame - 8] = 0x123;
        let mut regs = [0u64; 16];
        regs[3] = user;
        regs[5] = at(frame);
        regs[12] = heap + 0x20;
        ring_alloc(regs.as_ptr(), 0);
        let r = rp.ev.newest().next().unwrap();
        assert_eq!((r[1] & 0xff, r[2], r[3], r[4], r[5], r[6], r[7] >> 32), (EV_ALLOC, user, 0x81, 0xd1, 0xd2, 0, 0x123));
        let n = rp.ev.count();
        regs[3] = 0;
        ring_alloc(regs.as_ptr(), 0);
        regs[3] = user;
        regs[12] = heap + 0x40;
        ring_alloc(regs.as_ptr(), 0);
        assert_eq!(rp.ev.count(), n, "a failed allocation and another heap's are not recorded");
        // No freed set, no use-after-free state, and the full probe's switch stays off.
        assert!(overlap(&FREED.lock(), user - 0x10, user + 0x100).is_none() && overlap(&FREED.lock(), base, base + 8 * 0x1000).is_none(), "the ring hooks keep no freed set");
        assert!(!on());
        *TEST_MAPPED.lock() = None;
    }

    /// The ring's evidence for a block: the records over it oldest first with callers, thread, flip and the deleter's flush, and the
    /// verdict: an alloc after the last free, a free with no alloc after it, a double free, and no record.
    #[test]
    fn the_ring_evidence_says_alloc_after_free_or_free_with_no_alloc() {
        let rp = RingProbe { ev: Ring::new(8, 1 << 10), tsc0: tsc(), at0: std::time::Instant::now() };
        let (b, d, e, f) = (0x1000_1000u64, 0x1000_2000u64, 0x1000_3000u64, 0x1000_8000u64);
        let alloc = |p: u64, fl: u64, th: u64, c: u64| rp.ev.put(&[tsc(), EV_ALLOC | th << 8 | fl << 32, p, 0x81, c, c + 1, c + 2, 3 | 0x40 << 32]);
        let free = |p: u64, fl: u64, th: u64, c: u64| rp.ev.put(&[tsc(), EV_FREE | th << 8 | fl << 32, p, 0x81, c, c + 1, c + 2, 4]);
        // B: alloc, freed by the deleter in flush 7, allocated again.
        alloc(b, 40, 5, 0xa00);
        rp.ev.put(&[tsc(), EV_FLUSH | 9 << 8 | 42 << 32, 0x5000, 5, 6, 1, 0x7700, 7 | 1 << 32]);
        rp.ev.put(&[tsc(), EV_DELETER | 9 << 8 | 42 << 32, b, 0x81, 1, 5, 6, 7]);
        free(b, 42, 9, 0xf00);
        alloc(b, 45, 6, 0xb00);
        // D: alloc then free, nothing after. E: alloc, free, free again. F: a big block that holds the range asked about.
        alloc(d, 40, 5, 0xc00);
        free(d, 43, 9, 0xd00);
        alloc(e, 40, 5, 0xc10);
        free(e, 43, 9, 0xd10);
        free(e, 44, 9, 0xd20);
        rp.ev.put(&[tsc(), EV_ALLOC | 5 << 8 | 30 << 32, f - 0x100 + 0x10, 0x1001, 0xe00, 0, 0, 1]);
        let ev = |lo: u64, hi: u64| {
            let mut out = String::new();
            ring_evidence(&mut out, &rp, lo, hi, "bad block");
            out
        };
        let out = ev(b - 0x10, b - 0x10 + 0x40);
        let i_alloc = out.find("alloc  user pointer 0x10001000").unwrap();
        let i_del = out.find("deleter free of 0x10001000").unwrap();
        let i_free = out.find("free   user pointer 0x10001000").unwrap();
        assert!(i_alloc < i_del && i_del < i_free, "oldest first: {out}");
        assert!(out.contains("thread 5 flip 40") && out.contains("callers 0xa00 <- 0xa01 <- 0xa02"), "{out}");
        assert!(out.contains("the flush that did it: flush 7 site 1 thread 9 flip 42: frame-done word [0x5000] slot 1 value 0x5 expected 0x6"), "{out}");
        assert!(out.contains("verdict: an ALLOC of exactly this user pointer came AFTER its last free"), "{out}");
        assert!(out.contains("; the free: flip 42, thread 9, callers 0xf00 <- 0xf01 <- 0xf02)"), "{out}");
        assert!(!out.contains("DOUBLE FREE"), "{out}");
        let out = ev(d - 0x10, d + 0x30);
        assert!(out.contains("verdict: the last event of exactly this user pointer is a FREE (flip 43, thread 9, callers 0xd00") && out.contains("with no alloc after it (the alloc before it: flip 40"), "{out}");
        assert!(out.contains("kept writing after the free"), "{out}");
        let out = ev(e - 0x10, e + 0x30);
        assert!(out.contains("DOUBLE FREE: a free (flip 44, thread 9, callers 0xd20") && out.contains("follows a free (flip 43"), "{out}");
        // A range inside the big block F holds: no record has exactly its user pointer, the overlapping alloc is named.
        let out = ev(f, f + 8);
        assert!(out.contains("verdict: an ALLOC overlapping this range (no record has exactly its user pointer)") && out.contains("and no free of it is held"), "{out}");
        // Nothing over the range.
        let out = ev(0x2000_0000, 0x2000_0040);
        assert!(out.contains("none: no hooked alloc or free of the probed heap touched it") && out.contains("verdict: no alloc or free"), "{out}");
    }

    /// The block below the first bad node, found by the node's prev link (the game's layout: the previous block's header address at
    /// `[block]`, its size word at `+8`, its user area ending at the next block's header): the link, the size word, whether the two
    /// blocks meet, and the ring's records over it with a verdict that reads a live block as normal; and a prev link that is no
    /// block says the header is not intact.
    #[test]
    fn the_block_below_is_found_by_the_prev_link_and_checked_against_the_header() {
        let _m = (MODE_LOCK.lock(), crate::mem::test_state::MEM_BODY.lock());
        let mut mem = vec![0u64; 0x800];
        let base = mem.as_mut_ptr() as u64;
        let put = |mem: &mut Vec<u64>, addr: u64, v: u64| mem[((addr - base) / 8) as usize] = v;
        let rp = RING_PROBE.get_or_init(|| RingProbe { ev: Ring::new(8, 1 << 10), tsc0: tsc(), at0: std::time::Instant::now() });
        RING_ON.store(true, Ordering::SeqCst);
        // The bad node's block: header at base+0x6f0, user pointer base+0x700. The block below: header base+0x400, user pointer
        // base+0x410, size 0x2e0 (its user area ends at base+0x6f0).
        let (node, below) = (base + 0x700, base + 0x400);
        put(&mut mem, node - 0x10, below);
        put(&mut mem, below + 8, 0x2e0 | 1);
        rp.ev.put(&[tsc(), EV_ALLOC | 5 << 8 | 40 << 32, below + 0x10, 0x2e1, 0xa1, 0xa2, 0xa3, 3]);
        let mut out = String::new();
        block_below(&mut out, None, node);
        assert!(out.contains(&format!("block below: prev link {below:#x}; its size word [{:#x}] = 0x2e1 (size 0x2e0, flags 0x1)", below + 8)), "{out}");
        assert!(out.contains("it ends exactly at this block's header (the two blocks meet)"), "{out}");
        assert!(out.contains("records over the block below by its prev link") && out.contains("alloc  user pointer") && out.contains("callers 0xa1 <- 0xa2 <- 0xa3"), "{out}");
        assert!(out.contains("verdict: the last event of exactly this user pointer is an ALLOC (flip 40, thread 5") && out.contains("the block was in use at the fault"), "{out}");
        assert!(!out.contains("free tree"), "a live block below is normal: {out}");
        // The size word is wrong (an overrun or a stale writer changed it): the blocks do not meet, said with the distance.
        put(&mut mem, below + 8, 0x2a0 | 1);
        let mut out = String::new();
        block_below(&mut out, None, node);
        assert!(out.contains("the two blocks do NOT meet (0x40 apart)"), "{out}");
        // The block below was freed last: it was free at the fault.
        rp.ev.put(&[tsc(), EV_FREE | 9 << 8 | 43 << 32, below + 0x10, 0x2e1, 0xf1, 0xf2, 0xf3, 4]);
        let mut out = String::new();
        block_below(&mut out, None, node);
        assert!(out.contains("is a FREE (flip 43, thread 9") && out.contains("the block was free at the fault"), "{out}");
        // A prev link that is no block (two floats, a pointer above the node): the header itself is not intact.
        put(&mut mem, node - 0x10, f32::to_bits(1.42) as u64 | (f32::to_bits(74.7) as u64) << 32);
        let mut out = String::new();
        block_below(&mut out, None, node);
        assert!(out.contains("is not the header address of a block before this one") && out.contains("the block's header itself is not intact"), "{out}");
        put(&mut mem, node - 0x10, node + 0x40);
        let mut out = String::new();
        block_below(&mut out, None, node);
        assert!(out.contains("is not the header address of a block before this one"), "{out}");
        RING_ON.store(false, Ordering::SeqCst);
    }

    /// The whole-tree walk (a fault at an instruction that names no size): the first node that fails its checks in pre-order, a node
    /// reached twice, an unreadable child, and a clean tree.
    #[test]
    fn the_whole_tree_walk_names_the_first_bad_node_without_a_key() {
        let mut mem = vec![0u64; 0x800];
        let base = mem.as_mut_ptr() as u64;
        let nil = base + ROOT;
        let (r, a, b, c) = (base + 0x400, base + 0x500, base + 0x600, base + 0x700);
        let put = |mem: &mut Vec<u64>, addr: u64, v: u64| mem[((addr - base) / 8) as usize] = v;
        put(&mut mem, nil, r);
        put(&mut mem, r - 8, 0x1000);
        put(&mut mem, r, a);
        put(&mut mem, r + 8, nil);
        put(&mut mem, a - 8, 0x100);
        put(&mut mem, a, nil);
        put(&mut mem, a + 8, b);
        put(&mut mem, a + 0x20, r);
        put(&mut mem, b - 8, 0x200);
        put(&mut mem, b, nil);
        put(&mut mem, b + 8, nil);
        put(&mut mem, b + 0x20, a);
        // A clean tree: every node passes.
        let mut out = String::new();
        assert!(!walk_all(&mut out, None, nil, r, 3));
        assert!(out.contains("whole-tree walk: 3 nodes, every node passes"), "{out}");
        // C under B with a float size word and a wrong up link: found in pre-order at depth 3, with its block's evidence line.
        put(&mut mem, b + 8, c);
        put(&mut mem, c - 8, f32::to_bits(1.0) as u64);
        put(&mut mem, c, nil);
        put(&mut mem, c + 8, nil);
        put(&mut mem, c + 0x20, r + 0x20);
        let mut out = String::new();
        assert!(walk_all(&mut out, None, nil, r, 4));
        assert!(out.contains(&format!("FIRST BAD NODE: walk[3] node {c:#x}")) && out.contains("size word 0x3f800000 is outside the bounds the path implies (0x200..=0x1000)"), "{out}");
        assert!(out.contains("whole-tree walk: 3 nodes visited before this one"), "{out}");
        // A cycle: A's child 0 is the root.
        put(&mut mem, b + 8, nil);
        put(&mut mem, a, r);
        let mut out = String::new();
        assert!(walk_all(&mut out, None, nil, r, 3));
        assert!(out.contains("is reached twice"), "{out}");
        // An unreadable child (a float pair): reported as the bad link of its parent.
        put(&mut mem, a, nil);
        put(&mut mem, b + 8, f32::to_bits(1.42) as u64 | (f32::to_bits(74.7) as u64) << 32);
        let mut out = String::new();
        assert!(walk_all(&mut out, None, nil, r, 3));
        assert!(out.contains("is not readable") && out.contains(&format!("BAD LINK: node {b:#x} child[1]")), "{out}");
        // The budget: a count of 0 allows 64 + 64 nodes, and a tree longer than that stops.
        assert_eq!(WALK_ALL_NODES, 20_000);
    }

    /// The fault report at a pc inside the best-fit search (boot 10's eboot+0x802cb0) in ring mode: the heap named by rdi, the size
    /// searched in rsi and the bad node in r9, the keyed walk to the parent whose link is bad, and the ring's records over that parent's
    /// block with a verdict; then at a pc that names no size (the tree-remove helper, rdi the head) the whole tree is walked.
    #[test]
    fn the_report_covers_the_best_fit_search_and_the_tree_helpers_in_ring_mode() {
        let _m = (MODE_LOCK.lock(), crate::mem::test_state::MEM_BODY.lock());
        let mut mem = vec![0u64; 0x800];
        let base = mem.as_mut_ptr() as u64;
        let heap = base;
        let nil = heap + ROOT;
        let (r, a) = (base + 0x400, base + 0x500);
        let put = |mem: &mut Vec<u64>, addr: u64, v: u64| mem[((addr - base) / 8) as usize] = v;
        put(&mut mem, nil, r);
        put(&mut mem, heap + 0xb0, 2);
        put(&mut mem, r - 8, 0x1000);
        put(&mut mem, r, a);
        put(&mut mem, r + 8, nil);
        put(&mut mem, a - 8, 0x100);
        put(&mut mem, a, nil);
        put(&mut mem, a + 0x20, r);
        let floats = 0x40e0_0000_beaa_aaabu64;
        put(&mut mem, a + 8, floats);
        let rp = RING_PROBE.get_or_init(|| RingProbe { ev: Ring::new(8, 1 << 10), tsc0: tsc(), at0: std::time::Instant::now() });
        HEAP.store(heap, Ordering::SeqCst);
        RING_ON.store(true, Ordering::SeqCst);
        rp.ev.put(&[tsc(), EV_ALLOC | 5 << 8 | 40 << 32, a, 0x101, 0xa1, 0xa2, 0xa3, 3]);
        rp.ev.put(&[tsc(), EV_FREE | 9 << 8 | 43 << 32, a, 0x101, 0xf1, 0xf2, 0xf3, 4]);
        let mut regs = [0u64; 16];
        regs[crate::heapcode::RDI] = heap;
        regs[crate::heapcode::RSI] = 0x400;
        regs[crate::heapcode::R9] = floats;
        let mut out = String::new();
        report_at(0x802cb0, &regs, &mut out);
        assert!(out.contains("HEAP RING PROBE (hook records only)") && out.contains("in best-fit search (0x802c40)") && out.contains(&format!("heap {heap:#x} (= rdi)")), "{out}");
        assert!(out.contains("size searched (rsi) 0x400; node whose header was read (r9) 0x40e00000beaaaaab"), "{out}");
        assert!(out.contains(&format!("BAD LINK: node {a:#x} child[1] = {floats:#x}")) && out.contains("canonical address: false"), "{out}");
        assert!(out.contains("records over the parent block") && out.contains("verdict: the last event of exactly this user pointer is a FREE (flip 43, thread 9, callers 0xf1"), "{out}");
        assert!(out.contains("the bad link value 0x40e00000beaaaaab is no address in any mapping"), "{out}");
        assert!(!out.contains("whole tree is walked"), "{out}");
        // A pc inside the tree-remove helper: the tree head is rdi, no size is searched, the whole tree finds the same bad link.
        let mut regs = [0u64; 16];
        regs[crate::heapcode::RDI] = nil;
        let mut out = String::new();
        report_at(0x8034b0, &regs, &mut out);
        assert!(out.contains("in tree remove (0x8034b0)") && out.contains(&format!("heap {heap:#x} (= rdi - 0x88)")) && out.contains("the whole tree is walked"), "{out}");
        assert!(out.contains("whole-tree walk: node") && out.contains(&format!("BAD LINK: node {a:#x} child[1]")), "{out}");
        // A pc outside the tree code says nothing.
        let mut out = String::new();
        report_at(0x801a10, &regs, &mut out);
        assert!(out.is_empty(), "{out}");
        RING_ON.store(false, Ordering::SeqCst);
    }

    /// Boot 11's eight walk records (crash.txt of the live host's boot 11), rebased into a test buffer with their size words, tag bits
    /// and link words kept as they were: walk[1] to walk[5] carry tag bits 2, 1, 2, 2, 3 in their up links and pass (the false first bad
    /// node of boot 11 was walk[1]); walk[6], whose size word is a pointer, is the first bad node; the report then prints the ring
    /// records over its block, its parent's block, the block below it by the prev link and the bad link's parent block.
    #[test]
    fn boot_11_walk_names_walk_6_and_prints_the_records_of_the_four_blocks() {
        let _m = (MODE_LOCK.lock(), crate::mem::test_state::MEM_BODY.lock());
        const WALK: [&str; 8] = [
            "walk[0] node 0x1009337810 size 0x7e0 flags 0x0 child0 0x1008a2fd10 child1 0x100abfe910 equal 0x100b5f0110 0x100b5f0110 up 0x102097fe88",
            "walk[1] node 0x100abfe910 size 0x16e0 flags 0x0 child0 0x100b53f310 child1 0x10099dde10 equal 0x100c9e6810 0x10096ae910 up 0x1009337812",
            "walk[2] node 0x100b53f310 size 0xce0 flags 0x0 child0 0x100880f610 child1 0x100b4d0010 equal 0x100c81f310 0x100943f310 up 0x100abfe911",
            "walk[3] node 0x100b4d0010 size 0xfe0 flags 0x0 child0 0x100952f210 child1 0x100884ed10 equal 0x1311dcc010 0x100b530010 up 0x100b53f312",
            "walk[4] node 0x100884ed10 size 0x12e0 flags 0x0 child0 0x1008ca2310 child1 0x10091aeb10 equal 0x1311b6ed10 0x100991ed10 up 0x100b4d0012",
            "walk[5] node 0x10091aeb10 size 0x14e0 flags 0x0 child0 0x1008bfec10 child1 0x100964ea10 equal 0x1009dfeb10 0x100982eb10 up 0x100884ed13",
            "walk[6] node 0x1008bfec10 size 0x1008b69380 flags 0x0 child0 0x100ed7fcb0 child1 0x13d16ab4b0 equal 0x1477404400 0x100817bd80 up 0x1008b693a0",
            "walk[7] node 0x100ed7fcb0 size 0x23f800000 flags 0x0 child0 0x40e00000beaaaaab child1 0x4285555600000007 equal 0x3f800000435d8e04 0x10000000040000 up 0x150000000500000",
        ];
        let num = |t: &[&str], key: &str, at: usize| -> u64 {
            let i = t.iter().position(|x| *x == key).unwrap() + 1 + at;
            u64::from_str_radix(t[i].trim_start_matches("0x"), 16).unwrap()
        };
        let recs: Vec<[u64; 8]> = WALK
            .iter()
            .map(|l| {
                let t: Vec<&str> = l.split_whitespace().collect();
                [num(&t, "node", 0), num(&t, "size", 0) | num(&t, "flags", 0), num(&t, "child0", 0), num(&t, "child1", 0), num(&t, "equal", 0), num(&t, "equal", 1), num(&t, "up", 0), 0]
            })
            .collect();
        let mut mem = vec![0u64; 0x4c00];
        let base = mem.as_mut_ptr() as u64;
        let heap = base;
        let nil = heap + ROOT;
        let tr = |real: u64| recs.iter().position(|r| r[0] == real).map(|k| base + 0x1000 + 0x4000 * k as u64);
        let put = |mem: &mut Vec<u64>, addr: u64, v: u64| mem[((addr - base) / 8) as usize] = v;
        put(&mut mem, nil, tr(recs[0][0]).unwrap());
        for (k, r) in recs.iter().enumerate() {
            let n = tr(r[0]).unwrap();
            put(&mut mem, n - 8, r[1]);
            // The links: a node of the walk is rebased, the bad link of the last node stays as it was, any other link is the empty marker.
            let link = |w: u64| tr(w).unwrap_or(if k == 7 { w } else { nil });
            put(&mut mem, n, link(r[2]));
            put(&mut mem, n + 8, link(r[3]));
            put(&mut mem, n + 0x10, r[4]);
            put(&mut mem, n + 0x18, r[5]);
            // The up link: the parent rebased with the tag bits kept (the root's is the empty marker).
            put(&mut mem, n + 0x20, if k == 0 { nil } else { tr(r[6] & !3).unwrap_or(r[6]) | (r[6] & 3) });
        }
        let (n5, n6, n7) = (tr(recs[5][0]).unwrap(), tr(recs[6][0]).unwrap(), tr(recs[7][0]).unwrap());
        // The block below walk[6]'s: its prev link, and a size word that ends at this header.
        let below = n6 - 0x200;
        put(&mut mem, n6 - 0x10, below);
        put(&mut mem, below + 8, 0x1e1);
        let rp = RING_PROBE.get_or_init(|| RingProbe { ev: Ring::new(8, 1 << 10), tsc0: tsc(), at0: std::time::Instant::now() });
        HEAP.store(heap, Ordering::SeqCst);
        RING_ON.store(true, Ordering::SeqCst);
        // walk[5]'s block: allocated, freed; walk[6]'s block: allocated (a live block with its tree node overwritten); the block below:
        // allocated; walk[7]'s range: inside a larger block the deleter freed.
        rp.ev.put(&[tsc(), EV_ALLOC | 5 << 8 | 700 << 32, n5, 0x14e1, 0xa51, 0xa52, 0xa53, 3]);
        rp.ev.put(&[tsc(), EV_FREE | 6 << 8 | 710 << 32, n5, 0x14e1, 0xf51, 0xf52, 0xf53, 4]);
        rp.ev.put(&[tsc(), EV_ALLOC | 7 << 8 | 720 << 32, n6, 0x14c1, 0xa61, 0xa62, 0xa63, 5]);
        rp.ev.put(&[tsc(), EV_ALLOC | 8 << 8 | 730 << 32, below + 0x10, 0x1e1, 0xb11, 0xb12, 0xb13, 6]);
        rp.ev.put(&[tsc(), EV_FLUSH | 9 << 8 | 905 << 32, 0x104175da70, 0x382, 0x382, 0, 0x7700, 900 | 1 << 32]);
        rp.ev.put(&[tsc(), EV_DELETER | 27 << 8 | 905 << 32, n7 - 0x1000, 0x800001, 0, 0x382, 0x382, 900]);
        let mut regs = [0u64; 16];
        regs[crate::heapcode::RDI] = heap;
        regs[crate::heapcode::RSI] = 0x14c0;
        regs[crate::heapcode::R9] = recs[7][2];
        let mut out = String::new();
        report_at(0x802cb0, &regs, &mut out);
        RING_ON.store(false, Ordering::SeqCst);
        assert!(!out.contains("FIRST BAD NODE: walk[1]") && !out.contains("FIRST BAD NODE: walk[2]") && !out.contains("FIRST BAD NODE: walk[5]"), "the tagged up links pass: {out}");
        for d in 1..=6 {
            assert!(out.contains(&format!("walk[{d}] node {:#x}", tr(recs[d][0]).unwrap())), "{out}");
        }
        assert!(out.contains(&format!("FIRST BAD NODE: walk[6] node {n6:#x}")), "{out}");
        assert!(out.contains("size word 0x1008b69380 is outside the bounds the path implies (0x12e0..=0x14e0)"), "{out}");
        assert!(out.contains("size word 0x1008b69380 is not a block size"), "{out}");
        // The records of the four blocks, oldest first, each with its callers, thread and flip; the deleter's flush and its frame-done word.
        let at = |needle: &str| out.find(needle).unwrap_or_else(|| panic!("no '{needle}' in {out}"));
        let bad = at("records over the bad block");
        let par = at("records over the bad node's parent block");
        let blw = at("records over the block below by its prev link");
        let lnk = at("records over the parent block");
        assert!(bad < par && par < blw && blw < lnk, "{out}");
        assert!(out[bad..par].contains("alloc  user pointer") && out[bad..par].contains("thread 7 flip 720"), "{out}");
        let (a, f) = (out[par..blw].find("alloc  user pointer").unwrap(), out[par..blw].find("free   user pointer").unwrap());
        assert!(a < f && out[par..blw].contains("callers 0xf51 <- 0xf52 <- 0xf53"), "alloc before free: {out}");
        assert!(out[blw..lnk].contains("the two blocks meet") || out[par..lnk].contains("the two blocks meet"), "{out}");
        assert!(out[lnk..].contains("deleter free of") && out[lnk..].contains("thread 27 flip 905 in flush 900 (frame-done word slot 0 value 0x382 expected 0x382)"), "{out}");
        assert!(out[lnk..].contains("the flush that did it: flush 900 site 1 thread 9 flip 905: frame-done word [0x104175da70]"), "{out}");
        // The tree's tag bits: bits 0 and 1 are cleared before the parent is compared, bit 2 is not a tag.
        assert!(node_faults(Some(0x1000), 0, u64::MAX, 0x100, 0x1003).is_empty());
        assert!(node_faults(Some(0x1000), 0, u64::MAX, 0x100, 0x1000).is_empty());
        assert_eq!(node_faults(Some(0x1000), 0, u64::MAX, 0x100, 0x1004).len(), 1);
        // The size rule: below the smallest block, a pointer, and a block that runs past committed memory are no block sizes.
        assert!(size_word_fault(base + 0x1000, 0x20).is_some());
        assert!(size_word_fault(base + 0x1000, 0x1008b69380).is_some());
        assert!(size_word_fault(base + 0x1000, 0x1e1).is_none());
        assert!(size_word_fault(u64::MAX - 8, 0x100).is_some());
    }
}
