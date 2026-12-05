//! The saved-frame tool (save side): finds the guest memory one frame touches and writes it, the frame's commands,
//! each queue's registers at the frame's start and the old core's picture as an NFSAVE2 save (`savefmt`).
//!
//! Run in an old-core boot (`DS_NATIVE_FRAME` unset; the old core draws as it does). `gpu::replay` holds the title at
//! frame boundaries, lets the old core run one frame (recording its CP writes and the command words it fetched), and
//! when the queues are idle calls `analyse`: a dry run of the native `Reader` over the frame's commands on a
//! recording host. The host never blocks and never touches the guest: CP reads are logged by 64 KiB block, writes go
//! to an overlay, waits are answered from the overlay or refused at once. A collector at every draw and dispatch adds
//! what the commands point at (descriptor chains, V#/T#/S# extents, constant buffers, index buffers, indirect
//! arguments, shader code) using the old core's own stage preparation over the native register file. What the
//! collector cannot size or does not hold is a named hole, never a guess.
//!
//! Registers: each queue's whole register state at the hold before the frame (`replay`'s `Ctl::Seed`) seeds its reader
//! in the dry walk and, from the file, in the replay.
//!
//! Frame-start content: the blocks earlier frames touched are copied at the hold before the frame (`StartCopy`). At
//! the end hold a touched block in that copy is the live bytes with the copy laid over the frame's own effects (its CP
//! writes, the GPU's declared writes, the command words the CP fetched; the replay redoes those itself), so the result
//! is the exact start. A byte that still differs from the copy outside those effects was written during the frame by
//! the CPU or by a writer nothing hooks: it keeps the live byte and the block carries the hole `cpu_write_during_frame`.
//! A touched block not in the copy is the live bytes with the CP writes undone (`replay::note_cp_write` keeps each
//! target's contents before the first write) and carries `block_not_snapshotted`. Holes of this kind:
//! `cpu_write_during_frame`, `block_not_snapshotted`, `gpu_write_not_undone`, `cp_write_not_undone` (blocks outside the
//! copy only), `gpu_home_not_written_back`, `pred_open_at_start`, `regs_walk_differs`.

use super::effects::{FlipInfo, Host, LabelBook};
use super::reader::{CommandCtx, CommandHook, Reader};
use super::regs::Regs;
use super::savefmt::{self, BLOCK, BlockStore, FrameMeta, RegSeed};
use super::trace::{SharedBuf, TraceWriter};
use super::FlipSink;
use crate::gpu::shaders::{self, Prepared, RegRead, Resolved};
use crate::hle::libs::agc_cmd::op;
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

// ---------------------------------------------------------------------------------------------
// Guest memory, and the layers over it
// ---------------------------------------------------------------------------------------------

/// The guest memory the tool reads (the live process, or a fake in tests).
pub trait GuestMem: Send + Sync {
    fn valid(&self, a: u64, len: u64) -> bool;
    fn mapped(&self, a: u64, len: u64) -> bool;
    /// Reads `out.len()` bytes at `a` (the caller checked `mapped`).
    fn read(&self, a: u64, out: &mut [u8]);
    /// The end of the run of adjacent accessible mappings holding `a`.
    fn span_end(&self, a: u64) -> Option<u64>;
    /// The end of the mapping holding `a`: the cap for pointers no descriptor sizes.
    fn vma_end(&self, a: u64) -> Option<u64>;
}

pub struct LiveMem;

impl GuestMem for LiveMem {
    fn valid(&self, a: u64, len: u64) -> bool {
        a >= crate::mem::GUEST_BASE && a.checked_add(len).is_some_and(|e| e <= crate::mem::GUEST_END)
    }
    fn mapped(&self, a: u64, len: u64) -> bool {
        self.valid(a, len) && crate::mem::readable(a, len)
    }
    fn read(&self, a: u64, out: &mut [u8]) {
        unsafe { std::ptr::copy_nonoverlapping(a as *const u8, out.as_mut_ptr(), out.len()) }
    }
    fn span_end(&self, a: u64) -> Option<u64> {
        crate::mem::readable_span(a).map(|(_, e)| e)
    }
    fn vma_end(&self, a: u64) -> Option<u64> {
        crate::mem::vma_bounds(a).map(|(_, e)| e)
    }
}

const PAGE: u64 = 4096;

struct Page {
    data: [u8; PAGE as usize],
    have: [u8; PAGE as usize / 8],
}

/// Bytes laid over guest memory (sparse, 4 KiB pages with a per-byte mask).
#[derive(Default)]
pub struct ByteOverlay {
    pages: HashMap<u64, Box<Page>>,
}

impl ByteOverlay {
    pub fn is_empty(&self) -> bool {
        self.pages.is_empty()
    }

    pub fn write(&mut self, a: u64, bytes: &[u8]) {
        let mut at = a;
        let mut rest = bytes;
        while !rest.is_empty() {
            let off = (at % PAGE) as usize;
            let n = rest.len().min(PAGE as usize - off);
            let p = self.pages.entry(at / PAGE).or_insert_with(|| Box::new(Page { data: [0; PAGE as usize], have: [0; PAGE as usize / 8] }));
            p.data[off..off + n].copy_from_slice(&rest[..n]);
            for k in off..off + n {
                p.have[k / 8] |= 1 << (k % 8);
            }
            at += n as u64;
            rest = &rest[n..];
        }
    }

    /// Copies the overlaid bytes of [a, a + out.len()) into `out`; returns how many bytes were covered.
    pub fn apply(&self, a: u64, out: &mut [u8]) -> usize {
        if self.pages.is_empty() || out.is_empty() {
            return 0;
        }
        let mut covered = 0;
        let end = a + out.len() as u64;
        let mut page = a / PAGE;
        while page * PAGE < end {
            if let Some(p) = self.pages.get(&page) {
                let lo = (page * PAGE).max(a);
                let hi = ((page + 1) * PAGE).min(end);
                for x in lo..hi {
                    let k = (x % PAGE) as usize;
                    if p.have[k / 8] & (1 << (k % 8)) != 0 {
                        out[(x - a) as usize] = p.data[k];
                        covered += 1;
                    }
                }
            }
            page += 1;
        }
        covered
    }
}

/// Blocks copied at a hold: guest memory as it was at the start of a frame.
#[derive(Default)]
pub struct StartCopy {
    /// Block address (64 KiB aligned) to its bytes.
    pub blocks: HashMap<u64, Vec<u8>>,
    /// Blocks where a home still held GPU results not yet in guest memory at the copy.
    pub home_stale: HashSet<u64>,
}

/// Copies the candidate blocks (address, length) up to `cap` raw bytes; a block past the cap, or not mapped now, is
/// left out (the analysis names it). `stale`: whether a home holds unwritten GPU results in the range.
pub fn copy_blocks(cand: &BTreeMap<u64, u32>, mem: &dyn GuestMem, cap: u64, stale: &dyn Fn(u64, u64) -> bool) -> StartCopy {
    let mut c = StartCopy::default();
    let mut total = 0u64;
    for (&addr, &len) in cand {
        if total + len as u64 > cap {
            break;
        }
        if !mem.mapped(addr, len as u64) {
            continue;
        }
        let mut v = vec![0u8; len as usize];
        mem.read(addr, &mut v);
        total += len as u64;
        if stale(addr, len as u64) {
            c.home_stale.insert(addr);
        }
        c.blocks.insert(addr, v);
    }
    c
}

/// Sorts and merges ranges [start, end).
fn merged(mut r: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    r.retain(|x| x.1 > x.0);
    r.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(r.len());
    for (s, e) in r {
        match out.last_mut() {
            Some(l) if s <= l.1 => l.1 = l.1.max(e),
            _ => out.push((s, e)),
        }
    }
    out
}

/// The first address of `live` (starting at `lo`) that differs from `snap` outside the merged `noted` ranges.
fn first_diff_outside(lo: u64, live: &[u8], snap: &[u8], noted: &[(u64, u64)]) -> Option<u64> {
    let hi = lo + live.len().min(snap.len()) as u64;
    let gap = |from: u64, to: u64| -> Option<u64> {
        let (a, b) = (&live[(from - lo) as usize..(to - lo) as usize], &snap[(from - lo) as usize..(to - lo) as usize]);
        if a == b { None } else { a.iter().zip(b).position(|(x, y)| x != y).map(|k| from + k as u64) }
    };
    let (mut x, mut i) = (lo, noted.partition_point(|r| r.1 <= lo));
    while x < hi {
        match noted.get(i) {
            Some(&(s, e)) if s <= x => {
                x = e;
                i += 1;
            }
            Some(&(s, _)) => {
                let to = s.min(hi);
                if let Some(d) = gap(x, to) {
                    return Some(d);
                }
                x = to;
            }
            None => return gap(x, hi),
        }
    }
    None
}

/// What the frame's start looked like where the live memory no longer shows it, layer by layer (bottom first): the
/// CP writes undone, the copy at the hold inside the frame's own effects, the command words as the CP fetched them.
/// Lazy: nothing is materialised over the copy.
#[derive(Default)]
pub struct StartView {
    before: ByteOverlay,
    snap: Option<Arc<StartCopy>>,
    /// Merged ranges of the frame's effects (CP writes, GPU writes).
    effects: Vec<(u64, u64)>,
    fetched: ByteOverlay,
}

impl StartView {
    pub fn apply(&self, a: u64, out: &mut [u8]) {
        self.before.apply(a, out);
        if let Some(c) = &self.snap {
            let end = a + out.len() as u64;
            let mut i = self.effects.partition_point(|e| e.1 <= a);
            while let Some(&(s, e)) = self.effects.get(i).filter(|e| e.0 < end) {
                let (lo, hi) = (s.max(a), e.min(end));
                let mut x = lo;
                while x < hi {
                    let key = x & !(BLOCK - 1);
                    let next = (key + BLOCK).min(hi);
                    if let Some(b) = c.blocks.get(&key) {
                        let off = (x - key) as usize;
                        if off < b.len() {
                            let n = ((next - x) as usize).min(b.len() - off);
                            out[(x - a) as usize..][..n].copy_from_slice(&b[off..off + n]);
                        }
                    }
                    x = next;
                }
                i += 1;
            }
        }
        self.fetched.apply(a, out);
    }
}

/// How the recording host learns what a flip names (the video-out port's display buffer).
pub type DisplayFn = Box<dyn Fn(i32) -> Option<FlipInfo> + Send + Sync>;

struct NullSink;
impl FlipSink for NullSink {
    fn flip(&self, _ordinal: u64, _address: u64, _width: u32, _height: u32, _format: u32) {}
}

#[derive(Default)]
struct Inner {
    overlay: ByteOverlay,
    /// 64 KiB block numbers the CP reads touched.
    touched: HashSet<u64>,
    last_block: u64,
    holes: Vec<(String, u64)>,
    hole_seen: HashSet<(String, u64)>,
    flips: Vec<FlipInfo>,
    clock: u64,
    eops: u64,
}

impl Inner {
    fn hole(&mut self, name: &str, a: u64) {
        if self.hole_seen.insert((name.to_string(), a)) {
            self.holes.push((name.to_string(), a));
        }
    }

    fn touch(&mut self, a: u64, len: u64) {
        let (first, last) = (a / BLOCK, (a + len.max(1) - 1) / BLOCK);
        for b in first..=last {
            if b != self.last_block || self.touched.is_empty() {
                self.touched.insert(b);
                self.last_block = b;
            }
        }
    }
}

/// The host of the dry run. Reads see, from the top: the run's own writes (overlay), the frame-start view (the
/// command words as fetched, the hold's copy inside the frame's effects, the CP writes undone), guest memory. Every read of guest memory is logged by block.
/// Nothing blocks: the wait budget is zero.
pub struct RecHost {
    mem: Arc<dyn GuestMem>,
    start: Arc<StartView>,
    inner: Mutex<Inner>,
    display: DisplayFn,
}

impl RecHost {
    pub fn new(mem: Arc<dyn GuestMem>, start: Arc<StartView>, display: DisplayFn) -> RecHost {
        RecHost { mem, start, inner: Mutex::new(Inner { last_block: u64::MAX, ..Default::default() }), display }
    }

    fn read_into(&self, a: u64, out: &mut [u8]) {
        let len = out.len() as u64;
        if !self.mem.mapped(a, len) {
            out.fill(0);
            self.inner.lock().hole("unmapped_read", a);
            return;
        }
        self.mem.read(a, out);
        self.start.apply(a, out);
        let mut g = self.inner.lock();
        let covered = g.overlay.apply(a, out);
        if covered < out.len() {
            g.touch(a, len);
        }
    }

    fn write_bytes(&self, a: u64, bytes: &[u8]) {
        self.inner.lock().overlay.write(a, bytes);
    }

    fn hole(&self, name: &str, a: u64) {
        self.inner.lock().hole(name, a);
    }
}

impl Host for RecHost {
    fn valid(&self, a: u64, len: u64) -> bool {
        self.mem.valid(a, len)
    }
    fn mapped(&self, a: u64, len: u64) -> bool {
        self.mem.mapped(a, len)
    }
    fn rd32(&self, a: u64) -> u32 {
        let mut b = [0u8; 4];
        self.read_into(a, &mut b);
        u32::from_le_bytes(b)
    }
    fn rd64(&self, a: u64) -> u64 {
        let mut b = [0u8; 8];
        self.read_into(a, &mut b);
        u64::from_le_bytes(b)
    }
    fn wr32(&self, a: u64, v: u32) {
        self.write_bytes(a, &v.to_le_bytes());
    }
    fn wr64(&self, a: u64, v: u64) {
        self.write_bytes(a, &v.to_le_bytes());
    }
    fn fill32(&self, a: u64, v: u32, dwords: u64) {
        let chunk: Vec<u8> = (0..1024).flat_map(|_| v.to_le_bytes()).collect();
        let mut left = dwords * 4;
        let mut at = a;
        while left > 0 {
            let n = left.min(chunk.len() as u64);
            self.write_bytes(at, &chunk[..n as usize]);
            at += n;
            left -= n;
        }
    }
    fn copy(&self, dst: u64, src: u64, bytes: u64) {
        if bytes > 256 << 20 {
            self.hole("copy_too_large", src);
            return;
        }
        let mut data = vec![0u8; bytes as usize];
        self.read_into(src, &mut data);
        self.write_bytes(dst, &data);
    }
    fn clock(&self) -> u64 {
        let mut g = self.inner.lock();
        g.clock += 1;
        g.clock
    }
    fn shutting_down(&self) -> bool {
        false
    }
    fn eop(&self, _ctx: u32) {
        self.inner.lock().eops += 1;
    }
    fn flip(&self, _handle: i32, index: i32, _arg: i64) -> Result<FlipInfo, i32> {
        match (self.display)(index) {
            Some(info) => {
                let mut g = self.inner.lock();
                g.flips.push(info);
                let mut out = info;
                out.display_ordinal = g.flips.len() as u64;
                Ok(out)
            }
            None => Err(-1),
        }
    }
    fn display_busy(&self, _handle: i32, _index: i32) -> bool {
        false
    }
    fn note_flip(&self) -> u64 {
        self.inner.lock().flips.len() as u64
    }
    fn pause(&self, _spins: u32) {}
    fn wait_budget(&self) -> Duration {
        Duration::ZERO
    }
}

// ---------------------------------------------------------------------------------------------
// The collector
// ---------------------------------------------------------------------------------------------

/// Why a range is in the saved set (bits; a block may have several).
pub mod origin {
    /// Read by the walk of the commands (register tables, labels, command buffers).
    pub const CP: u32 = 1;
    pub const CODE: u32 = 2;
    /// Descriptor chains: user-data tables, V#/T#/S# words, pointer chains.
    pub const DESCRIPTOR: u32 = 4;
    pub const BUFFER: u32 = 8;
    pub const TEXTURE: u32 = 16;
    pub const INDEX: u32 = 32;
    pub const INDIRECT: u32 = 64;
    pub const NAMES: [(u32, &str); 7] = [(CP, "cp"), (CODE, "code"), (DESCRIPTOR, "descriptors"), (BUFFER, "buffers"), (TEXTURE, "textures"), (INDEX, "index"), (INDIRECT, "indirect")];
}

#[derive(Default)]
pub struct Touch {
    /// [start, end) guest ranges and their origin bits.
    pub ranges: Vec<(u64, u64, u32)>,
    pub holes: Vec<(String, u64)>,
    hole_seen: HashSet<(String, u64)>,
    code_seen: HashSet<u64>,
    pub draws: u64,
    pub dispatches: u64,
}

impl Touch {
    pub fn hole(&mut self, name: &str, a: u64) {
        if self.hole_seen.insert((name.to_string(), a)) {
            self.holes.push((name.to_string(), a));
        }
    }

    /// Adds [start, start + len), clipped to the mapped memory; what is not mapped is the named hole `unmapped`.
    pub fn range(&mut self, mem: &dyn GuestMem, start: u64, len: u64, origin: u32, unmapped: &str) {
        if len == 0 || start == 0 {
            return;
        }
        let end = start.saturating_add(len);
        let mut a = start;
        while a < end {
            match mem.span_end(a) {
                Some(e) if e > a => {
                    let to = e.min(end);
                    self.ranges.push((a, to, origin));
                    a = to;
                }
                _ => {
                    self.hole(unmapped, a);
                    return;
                }
            }
        }
    }
}

/// The native register file as the stage preparation's register view.
struct RegView<'a>(&'a Regs);

impl RegRead for RegView<'_> {
    fn sh(&self, i: u32) -> u32 {
        self.0.sh.get(i as usize).copied().unwrap_or(0)
    }
    fn ctx(&self, a: u32) -> u32 {
        a.checked_sub(0x28000).and_then(|o| self.0.ctx.get((o / 4) as usize)).copied().unwrap_or(0)
    }
}

const CS_PGM_LO: u32 = 0x20C;
const MAX_MULTI: u64 = 1 << 16;

/// Seen by the readers of every queue at each draw and dispatch.
pub struct Collector {
    touch: Arc<Mutex<Touch>>,
    mem: Arc<dyn GuestMem>,
    /// Whether GPU work wrote an image at a base (its guest bytes are not its contents).
    gpu_image: Arc<dyn Fn(u64) -> bool + Send + Sync>,
}

fn addr64(lo: u32, hi: u32) -> u64 {
    lo as u64 | ((hi as u64 & 0xFFFF_FFFF) << 32)
}

impl Collector {
    pub fn new(touch: Arc<Mutex<Touch>>, mem: Arc<dyn GuestMem>, gpu_image: Arc<dyn Fn(u64) -> bool + Send + Sync>) -> Collector {
        Collector { touch, mem, gpu_image }
    }

    fn code(&self, t: &mut Touch, addr: u64) {
        if addr == 0 || !t.code_seen.insert(addr) {
            return;
        }
        match crate::hle::libs::agc::shader_code_size(addr) {
            Some(n) => t.range(&*self.mem, addr, n as u64, origin::CODE, "code_unmapped"),
            None => t.hole("shader_code_size_unknown", addr),
        }
    }

    /// One resolved resource of a prepared stage.
    pub fn resolved(&self, t: &mut Touch, r: &Resolved) {
        match r {
            Resolved::Buffer(v) => {
                if v.base != 0 {
                    t.range(&*self.mem, v.base, v.extent(), origin::BUFFER, "buffer_unmapped");
                }
            }
            Resolved::Global(base, Some(n)) => t.range(&*self.mem, *base, *n, origin::BUFFER, "buffer_unmapped"),
            Resolved::Global(base, None) => {
                if *base != 0 {
                    match self.mem.vma_end(*base) {
                        Some(e) if e > *base => t.range(&*self.mem, *base, e - *base, origin::BUFFER, "buffer_unmapped"),
                        _ => t.hole("global_unsized_unmapped", *base),
                    }
                }
            }
            Resolved::Image(tex) => self.texture(t, tex),
            Resolved::ImageTable(entries) => {
                for tex in entries.iter().flatten() {
                    self.texture(t, tex);
                }
            }
            // A sampler's words are in the descriptor chain's reads.
            Resolved::Sampler(_) => {}
        }
    }

    fn texture(&self, t: &mut Touch, tex: &crate::gpu::desc::Tsharp) {
        if tex.base == 0 {
            return;
        }
        if (self.gpu_image)(tex.base) {
            t.hole("gpu_image_contents", tex.base);
            return;
        }
        match crate::gpu::images::guest_size(tex).filter(|&n| n > 0) {
            Some(n) => t.range(&*self.mem, tex.base, n, origin::TEXTURE, "texture_unmapped"),
            None => t.hole("texture_size_unknown", tex.base),
        }
    }

    /// A prepared stage: its code, the guest ranges its resolution read, its resources.
    pub fn prepared(&self, t: &mut Touch, p: &Prepared) {
        self.code(t, p.addr);
        for &(a, n) in p.reads.iter() {
            t.range(&*self.mem, a, n, origin::DESCRIPTOR, "descriptor_unmapped");
        }
        for &(a, _) in p.unread.iter() {
            t.hole("resolver_unread", a);
        }
        for l in p.data_loads.iter() {
            t.range(&*self.mem, l.addr, 4 * l.dwords as u64, origin::BUFFER, "buffer_unmapped");
        }
        for r in p.resources.iter() {
            self.resolved(t, r);
        }
    }

    /// Render and depth targets live in GPU images, not in guest memory: their contents at the frame start are
    /// named holes (the direction leaves them out first).
    fn targets(&self, t: &mut Touch, regs: &Regs) {
        let ctx = |a: u32| regs.ctx.get(((a - 0x28000) / 4) as usize).copied().unwrap_or(0);
        let base = |lo: u32, hi: u32| ((ctx(lo) as u64) << 8) | ((ctx(hi) as u64 & 0xFF) << 40);
        let mask = ctx(0x28238);
        for i in 0..8u32 {
            let info = ctx(0x28C70 + 0x3C * i);
            if (info >> 2) & 0x1F == 0 || (mask >> (4 * i)) & 0xF == 0 {
                continue;
            }
            t.hole("target_contents", base(0x28C60 + 0x3C * i, 0x28E40 + 4 * i));
            if info & (1 << 28) != 0 {
                t.hole("target_dcc", base(0x28C94 + 0x3C * i, 0x28EA0 + 4 * i));
            }
            let cmask = base(0x28C7C + 0x3C * i, 0x28E60 + 4 * i);
            if cmask != 0 {
                t.hole("target_cmask", cmask);
            }
        }
        let zinfo = ctx(0x28040);
        if zinfo & 3 != 0 {
            t.hole("target_depth", base(0x28048, 0x28068));
            t.hole("target_stencil", base(0x2804C, 0x2806C));
            if zinfo & (1 << 29) != 0 {
                t.hole("target_htile", base(0x28014, 0x28078));
            }
        }
    }

    fn draw(&self, t: &mut Touch, c: &CommandCtx) {
        t.draws += 1;
        let p = |i: usize| c.payload.get(i).copied().unwrap_or(0);
        let index_type = c.regs.uc.get(crate::hle::libs::agc_cmd::REG_VGT_INDEX_TYPE as usize).copied().unwrap_or(0);
        let size = crate::gpu::desc::index_element_width(index_type).map(|s| s as u64);
        let index = |t: &mut Touch, base: u64, count: u64| match size {
            Some(sz) => t.range(&*self.mem, base, count * sz, origin::INDEX, "index_unmapped"),
            None => t.hole("index_type_unsupported", c.at),
        };
        match c.opcode {
            op::DRAW_INDEX_2 => index(t, addr64(p(1), p(2)), p(3) as u64),
            op::DRAW_INDEX_OFFSET_2 => index(t, c.index_base + p(1) as u64 * size.unwrap_or(0), p(2) as u64),
            op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI => index(t, c.index_base, c.index_count as u64),
            _ => {}
        }
        match c.opcode {
            op::DRAW_INDIRECT => t.range(&*self.mem, c.draw_indirect_base + p(0) as u64, 16, origin::INDIRECT, "indirect_unmapped"),
            op::DRAW_INDEX_INDIRECT => t.range(&*self.mem, c.draw_indirect_base + p(0) as u64, 20, origin::INDIRECT, "indirect_unmapped"),
            op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI => {
                if p(3) & (1 << 30) != 0 {
                    t.range(&*self.mem, addr64(p(5), p(6)), 4, origin::INDIRECT, "indirect_unmapped");
                }
                let rec = if c.opcode == op::DRAW_INDEX_INDIRECT_MULTI { 20 } else { 16 };
                let stride = if p(7) != 0 { p(7) as u64 } else { rec };
                let most = (p(4) as u64).min(MAX_MULTI);
                if most > 0 {
                    t.range(&*self.mem, c.draw_indirect_base + p(0) as u64, (most - 1) * stride + rec, origin::INDIRECT, "indirect_unmapped");
                }
            }
            _ => {}
        }
        let view = RegView(c.regs);
        let ngg = shaders::ngg_addr_of(&view);
        if ngg != 0 {
            match shaders::prepare_ngg(&view) {
                Ok(prep) => self.prepared(t, &prep),
                Err(_) => t.hole("stage_prepare_failed", ngg),
            }
        }
        let ps = shaders::ps_addr_of(&view);
        if ps != 0 {
            match shaders::prepare_ps(&view) {
                Ok(prep) => self.prepared(t, &prep),
                Err(_) => t.hole("stage_prepare_failed", ps),
            }
        }
        self.targets(t, c.regs);
    }

    fn dispatch(&self, t: &mut Touch, c: &CommandCtx) {
        t.dispatches += 1;
        let p = |i: usize| c.payload.get(i).copied().unwrap_or(0);
        let initiator = if c.opcode == op::DISPATCH_DIRECT {
            p(3)
        } else {
            let (a, initiator) = if c.payload.len() >= 3 { (addr64(p(0), p(1)), p(2)) } else { (c.dispatch_indirect_base + p(0) as u64, p(1)) };
            t.range(&*self.mem, a, 12, origin::INDIRECT, "indirect_unmapped");
            initiator
        };
        let view = RegView(c.regs);
        match shaders::prepare_compute(&view, initiator & (1 << 15) == 0) {
            Ok(prep) => self.prepared(t, &prep),
            Err(_) => {
                let cs = ((view.sh(CS_PGM_LO) as u64) | ((view.sh(CS_PGM_LO + 1) as u64 & 0xFF) << 32)) << 8;
                if cs != 0 {
                    t.hole("stage_prepare_failed", cs);
                }
            }
        }
    }
}

impl CommandHook for Collector {
    fn command(&mut self, c: &CommandCtx) {
        let touch = self.touch.clone();
        let mut t = touch.lock();
        match c.opcode {
            op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT => self.dispatch(&mut t, c),
            _ => self.draw(&mut t, c),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// One frame: analysis and files
// ---------------------------------------------------------------------------------------------

/// What the old core's run of one frame left to the tool.
#[derive(Default)]
pub struct FrameInput {
    /// The frame's submissions in the order they were queued: (queue, command buffers (address, dwords)).
    pub subs: Vec<(u32, Vec<(u64, u32)>)>,
    /// Command buffers the CP copied when it began them, as copied.
    pub fetched: Vec<(u64, Vec<u32>)>,
    /// CP write targets and their contents before the frame's first write to each, in the order first written.
    pub before: Vec<(u64, Vec<u8>)>,
    /// CP writes too large to undo: (address, bytes).
    pub unrestored: Vec<(u64, u64)>,
    /// Command buffers the CP fetched again with other words than the kept first copy: named holes.
    pub refetched_changed: Vec<u64>,
    /// Each queue's registers at the hold before the frame: (queue, state).
    pub regs: Vec<(u32, RegSeed)>,
    /// The candidate blocks as copied at that hold; None: nothing was copied (the blocks are then the live bytes with
    /// the CP writes undone and carry no snapshot holes: tests only, a save always copies).
    pub start_copy: Option<Arc<StartCopy>>,
    /// What GPU work declared it wrote into guest memory during the frame: (address, bytes).
    pub gpu_writes: Vec<(u64, u64)>,
}

pub struct Analysis {
    /// The frame's commands, NFTRACE1.
    pub trace: Vec<u8>,
    /// Blocks to save: (address, length, origin bits).
    pub blocks: Vec<(u64, u32, u32)>,
    pub holes: Vec<(String, u64)>,
    pub display: Option<FlipInfo>,
    pub draws: u64,
    pub dispatches: u64,
    pub packets: u64,
    /// The registers at the frame's start (written as `regs-<i>.bin`).
    pub start_regs: Vec<(u32, RegSeed)>,
    /// The readers' registers when the walk ended (the check against the old core's: `walk_differs`).
    pub end_regs: Vec<(u32, RegSeed)>,
    start: Arc<StartView>,
}

impl Analysis {
    pub fn bytes(&self) -> u64 {
        self.blocks.iter().map(|b| b.1 as u64).sum()
    }

    /// Blocks and bytes by origin (a block counts under every origin that reached it).
    pub fn by_origin(&self) -> Vec<(&'static str, u64, u64)> {
        origin::NAMES
            .iter()
            .map(|&(bit, name)| {
                let (n, b) = self.blocks.iter().filter(|x| x.2 & bit != 0).fold((0, 0), |(n, b), x| (n + 1, b + x.1 as u64));
                (name, n, b)
            })
            .collect()
    }
}

fn queue_name(id: u32) -> String {
    if id == crate::gpu::GFX { "gfx".to_string() } else { format!("acb{id:#x}") }
}

/// The dry run over one frame's commands (see the module documentation).
pub fn analyse(input: &FrameInput, mem: Arc<dyn GuestMem>, gpu_image: Arc<dyn Fn(u64) -> bool + Send + Sync>, display: DisplayFn) -> Analysis {
    let mut before = ByteOverlay::default();
    // The earlier first-written lands last: its contents stand where targets overlap.
    for (a, bytes) in input.before.iter().rev() {
        before.write(*a, bytes);
    }
    let mut fetched = ByteOverlay::default();
    let mut fetched_ranges = Vec::new();
    // The command words as the CP fetched them stand over everything.
    for (base, words) in &input.fetched {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        fetched.write(*base, &bytes);
        fetched_ranges.push((*base, *base + bytes.len() as u64));
    }
    // What the frame itself does to memory, and what the replay redoes: its CP writes and the GPU's declared writes.
    let gpu_ranges = merged(input.gpu_writes.iter().map(|&(a, n)| (a, a.saturating_add(n))).collect());
    let effects = merged(
        input
            .before
            .iter()
            .map(|(a, b)| (*a, *a + b.len() as u64))
            .chain(input.unrestored.iter().map(|&(a, n)| (a, a.saturating_add(n))))
            .chain(gpu_ranges.iter().copied())
            .collect(),
    );
    let noted = merged(effects.iter().copied().chain(fetched_ranges).collect());
    let start = Arc::new(StartView { before, snap: input.start_copy.clone(), effects, fetched });
    let host = Arc::new(RecHost::new(mem.clone(), start.clone(), display));
    let book = Arc::new(LabelBook::default());
    let touch = Arc::new(Mutex::new(Touch::default()));
    let sink = SharedBuf::default();
    let trace = Arc::new(TraceWriter::with_writer(Box::new(sink.clone())).expect("the in-memory trace sink takes the magic"));
    trace.set_active(true);
    let mut readers: Vec<Reader> = Vec::new();
    for (queue, bufs) in &input.subs {
        let i = match readers.iter().position(|r| r.queue == *queue) {
            Some(i) => i,
            None => {
                let mut r = Reader::new(&queue_name(*queue), *queue, *queue != crate::gpu::GFX, host.clone(), book.clone());
                r.trace = Some(trace.clone());
                r.sink = Some(Arc::new(NullSink));
                r.hook = Some(Box::new(Collector::new(touch.clone(), mem.clone(), gpu_image.clone())));
                // (A queue with no entry was created during the frame: the old core started it at zero too.)
                if let Some((_, seed)) = input.regs.iter().find(|(q, _)| q == queue) {
                    r.seed(seed);
                    if let Some(p) = seed.pred {
                        host.hole("pred_open_at_start", p.addr);
                    }
                }
                readers.push(r);
                readers.len() - 1
            }
        };
        readers[i].run_submission(bufs);
    }
    trace.set_active(false);
    let packets: u64 = readers.iter().map(|r| r.counts.packets).sum();
    let end_regs: Vec<(u32, RegSeed)> = readers.iter().map(|r| (r.queue, r.state())).collect();
    drop(readers);

    let (cp_blocks, mut holes, display) = {
        let g = host.inner.lock();
        (g.touched.clone(), g.holes.clone(), g.flips.last().copied())
    };
    let mut t = std::mem::take(&mut *touch.lock());
    holes.extend(std::mem::take(&mut t.holes));
    // Every touched block, with the reasons.
    let mut want: BTreeMap<u64, u32> = BTreeMap::new();
    for b in cp_blocks {
        *want.entry(b * BLOCK).or_default() |= origin::CP;
    }
    for &(s, e, o) in &t.ranges {
        let mut b = s / BLOCK;
        while b * BLOCK < e {
            *want.entry(b * BLOCK).or_default() |= o;
            b += 1;
        }
    }
    let snap = input.start_copy.as_deref();
    let in_copy = |b: u64| snap.is_some_and(|c| c.blocks.contains_key(&b));
    // A CP write too large to undo that lands in a touched block outside the hold's copy: that block holds the write's result.
    for &(a, n) in &input.unrestored {
        let (first, last) = (a / BLOCK, (a + n.max(1) - 1) / BLOCK);
        if want.range(first * BLOCK..=last * BLOCK).any(|(&b, _)| !in_copy(b)) {
            holes.push(("cp_write_not_undone".to_string(), a));
        }
    }
    for &a in &input.refetched_changed {
        holes.push(("cmd_refetched_changed".to_string(), a));
    }
    let mut blocks = Vec::with_capacity(want.len());
    let mut live = Vec::new();
    for (addr, o) in want {
        if !mem.mapped(addr, 1) {
            holes.push(("block_start_unmapped".to_string(), addr));
            continue;
        }
        let end = mem.span_end(addr).unwrap_or(addr + 1);
        let len = (end - addr).min(BLOCK) as u32;
        blocks.push((addr, len, o));
        let Some(snap) = snap else { continue };
        match snap.blocks.get(&addr).filter(|b| b.len() == len as usize) {
            Some(copy) => {
                if snap.home_stale.contains(&addr) {
                    holes.push(("gpu_home_not_written_back".to_string(), addr));
                }
                live.resize(len as usize, 0);
                mem.read(addr, &mut live);
                if let Some(d) = first_diff_outside(addr, &live, copy, &noted) {
                    holes.push(("cpu_write_during_frame".to_string(), d));
                }
            }
            None => {
                holes.push(("block_not_snapshotted".to_string(), addr));
                let at = gpu_ranges.partition_point(|r| r.1 <= addr);
                if gpu_ranges.get(at).is_some_and(|r| r.0 < addr + len as u64) {
                    holes.push(("gpu_write_not_undone".to_string(), addr));
                }
            }
        }
    }
    let bytes = std::mem::take(&mut *sink.0.lock());
    Analysis { trace: bytes, blocks, holes, display, draws: t.draws, dispatches: t.dispatches, packets, start_regs: input.regs.clone(), end_regs, start }
}

/// The first register of each queue where the walk's end state differs from the old core's state at the next hold:
/// the hole `regs_walk_differs` with the register's address (0 when a carried field or the context stack differs).
pub fn walk_differs(walk: &[(u32, RegSeed)], old: &[(u32, RegSeed)]) -> Vec<(String, u64)> {
    use super::regs::{CTX_BASE, SH_BASE, UC_BASE};
    let mut out = Vec::new();
    for (q, w) in walk {
        let Some((_, o)) = old.iter().find(|(oq, _)| oq == q) else { continue };
        let first = |a: &[u32], b: &[u32], base: u32| a.iter().zip(b).position(|(x, y)| x != y).map(|k| (base + 4 * k as u32) as u64);
        let at = first(&w.ctx, &o.ctx, CTX_BASE).or_else(|| first(&w.sh, &o.sh, SH_BASE)).or_else(|| first(&w.uc, &o.uc, UC_BASE)).or_else(|| {
            let carried = |s: &RegSeed| (s.index_base, s.index_count, s.num_instances, s.draw_indirect_base, s.dispatch_indirect_base, s.stack.len());
            (carried(w) != carried(o)).then_some(0)
        });
        if let Some(a) = at {
            out.push(("regs_walk_differs".to_string(), a));
        }
    }
    out
}

/// Writes frame `i`: its commands, its blocks (as at the frame start; identical ones stored once) and its block list.
pub fn write_frame(dir: &Path, i: usize, store: &mut BlockStore, a: &Analysis, mem: &dyn GuestMem) -> std::io::Result<()> {
    std::fs::write(dir.join(format!("cmd-{i}.nftrace")), &a.trace)?;
    let mut list = Vec::with_capacity(a.blocks.len());
    let mut buf = Vec::new();
    for &(addr, len, _) in &a.blocks {
        buf.resize(len as usize, 0);
        mem.read(addr, &mut buf);
        a.start.apply(addr, &mut buf);
        list.push((addr, store.add(addr, &buf)?));
    }
    savefmt::write_frame_blocks(dir, i, &list)?;
    savefmt::write_regs(dir, i, &a.start_regs)?;
    store.flush()
}

/// What `meta.txt` says about a frame.
pub fn frame_meta(a: &Analysis, flip: u64, extra_holes: &[(String, u64)]) -> FrameMeta {
    let mut holes = a.holes.clone();
    holes.extend_from_slice(extra_holes);
    FrameMeta { flip, display: a.display.map(|d| (d.width, d.height, d.pixel_format, d.address)), holes }
}

/// The counting mode's line for one frame.
pub fn count_line(i: usize, a: &Analysis, mapped: (u64, u64, u64)) -> String {
    let mib = |b: u64| format!("{:.1}", b as f64 / (1 << 20) as f64);
    let origins: Vec<String> = a.by_origin().iter().map(|(n, c, b)| format!("{n} {c} ({} MiB)", mib(*b))).collect();
    format!(
        "save-count: frame {i}: {} touched blocks, {} MiB (by origin, overlapping: {}); mapped GPU-visible {} MiB direct + {} MiB flexible in {} mappings; {} named holes; {} draws, {} dispatches, {} packets",
        a.blocks.len(),
        mib(a.bytes()),
        origins.join(", "),
        mib(mapped.0),
        mib(mapped.1),
        mapped.2,
        a.holes.len(),
        a.draws,
        a.dispatches,
        a.packets
    )
}

/// The save's `exe=` value: the running executable's file name.
pub fn exe_name() -> String {
    std::env::current_exe().ok().and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned())).unwrap_or_else(|| "unknown".to_string())
}

/// Production inputs of `analyse`: the video-out port's display buffer and the image cache.
pub fn live_display() -> DisplayFn {
    Box::new(|index| {
        crate::hle::libs::videoout::display_buffer(index).map(|(b, a)| FlipInfo { display_ordinal: 0, address: b.addr, width: a.width, height: a.height, pitch: a.pitch, pixel_format: a.pixel_format })
    })
}

pub fn live_gpu_image() -> Arc<dyn Fn(u64) -> bool + Send + Sync> {
    Arc::new(|base| crate::gpu::exec::enabled() && crate::gpu::images::with(|im| im.gpu_written_at(base)))
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::desc::Tsharp;
    use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
    use super::super::savefmt::SaveReader;

    /// A sparse fake guest: pages written by tests, a list of mapped runs.
    #[derive(Default)]
    struct FakeMem {
        pages: Mutex<HashMap<u64, Vec<u8>>>,
        runs: Vec<(u64, u64)>,
    }

    impl FakeMem {
        fn new(runs: &[(u64, u64)]) -> Arc<FakeMem> {
            Arc::new(FakeMem { pages: Mutex::new(HashMap::new()), runs: runs.to_vec() })
        }
        fn put(&self, a: u64, bytes: &[u8]) {
            let mut g = self.pages.lock();
            for (i, b) in bytes.iter().enumerate() {
                g.entry((a + i as u64) / 4096).or_insert_with(|| vec![0; 4096])[((a + i as u64) % 4096) as usize] = *b;
            }
        }
        fn put_words(&self, a: u64, words: &[u32]) {
            let b: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            self.put(a, &b);
        }
        fn run(&self, a: u64) -> Option<(u64, u64)> {
            self.runs.iter().copied().find(|r| r.0 <= a && a < r.1)
        }
    }

    impl GuestMem for FakeMem {
        fn valid(&self, _a: u64, _len: u64) -> bool {
            true
        }
        fn mapped(&self, a: u64, len: u64) -> bool {
            self.run(a).is_some_and(|r| a + len <= r.1)
        }
        fn read(&self, a: u64, out: &mut [u8]) {
            let g = self.pages.lock();
            for (i, o) in out.iter_mut().enumerate() {
                *o = g.get(&((a + i as u64) / 4096)).map_or(0, |p| p[((a + i as u64) % 4096) as usize]);
            }
        }
        fn span_end(&self, a: u64) -> Option<u64> {
            self.run(a).map(|r| r.1)
        }
        fn vma_end(&self, a: u64) -> Option<u64> {
            self.run(a).map(|r| r.1)
        }
    }

    const BASE: u64 = 0x4_0000_0000;

    fn pkt(opcode: u32, payload: &[u32]) -> Vec<u32> {
        let mut v = vec![(3 << 30) | (((payload.len() as u32) - 1) << 16) | (opcode << 8)];
        v.extend_from_slice(payload);
        v
    }

    fn cat(parts: &[Vec<u32>]) -> Vec<u32> {
        parts.iter().flatten().copied().collect()
    }

    fn no_gpu_image() -> Arc<dyn Fn(u64) -> bool + Send + Sync> {
        Arc::new(|_| false)
    }

    fn no_display() -> DisplayFn {
        Box::new(|_| Some(FlipInfo { display_ordinal: 0, address: 0x4_1000_0000, width: 1920, height: 1080, pitch: 1920, pixel_format: 0 }))
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("nfsave-frame-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    fn lo(a: u64) -> u32 {
        a as u32
    }
    fn hi(a: u64) -> u32 {
        (a >> 32) as u32
    }

    /// The frame used by the tests: a label write, an indexed draw with its index buffer, an indirect dispatch,
    /// and a flip.
    fn frame(mem: &FakeMem) -> (FrameInput, u64, u64, u64) {
        let (cmd, label, index, args) = (BASE, BASE + 0x20_0000, BASE + 0x30_0000, BASE + 0x40_0000);
        let words = cat(&[
            // WRITE_DATA to memory (dst 5): the label.
            pkt(op::WRITE_DATA, &[5 << 8, lo(label), hi(label), 0x77]),
            pkt(op::INDEX_BASE, &[lo(index), hi(index)]),
            pkt(op::INDEX_BUFFER_SIZE, &[100]),
            // INDEX_TYPE 0 = 16-bit indices.
            pkt(op::INDEX_TYPE, &[0]),
            // DRAW_INDEX_2: max size, index base lo/hi, count, initiator. 50 indices of 2 bytes at `index`.
            pkt(op::DRAW_INDEX_2, &[100, lo(index), hi(index), 50, 0]),
            // DISPATCH_INDIRECT with an address: 12 bytes of arguments at `args`.
            pkt(op::DISPATCH_INDIRECT, &[lo(args), hi(args), 0]),
            pkt(op::NOP, &[DS_MAGIC, pop::FLIP, 1, 0, 0, 0, 0]),
        ]);
        mem.put_words(cmd, &words);
        mem.put_words(label, &[0x11]);
        mem.put_words(index, &[0xABCD_EF01]);
        mem.put_words(args, &[1, 1, 1]);
        let input = FrameInput { subs: vec![(crate::gpu::GFX, vec![(cmd, words.len() as u32)])], ..Default::default() };
        (input, label, index, args)
    }

    fn mem() -> Arc<FakeMem> {
        FakeMem::new(&[(BASE, BASE + 0x50_0000)])
    }

    #[test]
    fn dry_run_finds_the_touched_blocks() {
        let m = mem();
        let (input, label, index, args) = frame(&m);
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        let at: Vec<u64> = a.blocks.iter().map(|b| b.0).collect();
        // The command buffer, the index buffer and the indirect arguments are touched; the label only written.
        assert!(at.contains(&(BASE / BLOCK * BLOCK)), "command buffer block: {at:x?}");
        assert!(at.contains(&(index / BLOCK * BLOCK)), "index block: {at:x?}");
        assert!(at.contains(&(args / BLOCK * BLOCK)), "indirect block: {at:x?}");
        assert!(!at.contains(&(label / BLOCK * BLOCK)), "a block only written is not read: {at:x?}");
        let origin_of = |addr: u64| a.blocks.iter().find(|b| b.0 == addr / BLOCK * BLOCK).unwrap().2;
        assert_ne!(origin_of(index) & origin::INDEX, 0);
        assert_ne!(origin_of(args) & origin::INDIRECT, 0);
        assert_eq!((a.draws, a.dispatches), (1, 1));
        // The flip named the display buffer.
        assert_eq!(a.display.map(|d| (d.width, d.height, d.address)), Some((1920, 1080, 0x4_1000_0000)));
        // The commands are NFTRACE1 and parse back: the submission start and the buffer.
        let recs = super::super::trace::parse(&a.trace).unwrap();
        assert!(recs.iter().any(|r| r.kind == super::super::trace::KIND_SUBMISSION_BUFFER && r.base == BASE));
        // A draw with no pixel stage bound, no shader registered and no target: the only holes are none.
        assert!(a.holes.is_empty(), "{:?}", a.holes);
    }

    #[test]
    fn counting_mode_prints_blocks_bytes_and_mapped() {
        let m = mem();
        let (input, ..) = frame(&m);
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        let line = count_line(2, &a, (3 << 20, 1 << 20, 9));
        assert!(line.starts_with(&format!("save-count: frame 2: {} touched blocks, ", a.blocks.len())), "{line}");
        assert!(line.contains("mapped GPU-visible 3.0 MiB direct + 1.0 MiB flexible in 9 mappings"), "{line}");
        assert!(line.contains("1 draws, 1 dispatches"), "{line}");
        assert!(a.bytes() > 0 && a.bytes() <= a.blocks.len() as u64 * BLOCK);
        // Counting writes no file.
        assert!(!std::env::temp_dir().join("nfsave-frame-count").exists());
    }

    #[test]
    fn a_write_during_the_frame_does_not_change_the_saved_block() {
        // The frame's CP write changed a word in a block the draw reads (the index buffer): the live memory holds the
        // value after the write, the kept before-image the value the frame started with.
        let m = mem();
        let (mut input, _label, index, _args) = frame(&m);
        m.put_words(index, &[0x2222_2222]); // after the frame's write
        input.before.push((index, 0x1111_1111u32.to_le_bytes().to_vec())); // before it
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        let dir = scratch("start");
        std::fs::create_dir_all(&dir).unwrap();
        let mut store = BlockStore::create(&dir).unwrap();
        write_frame(&dir, 0, &mut store, &a, &*m).unwrap();
        savefmt::Meta { screen: "test".into(), exe: "x.exe".into(), frames: vec![frame_meta(&a, 1, &[])] }.write(&dir).unwrap();
        let r = SaveReader::open(&dir).unwrap();
        let list = r.frame_blocks(0).unwrap();
        let (_, h) = list.iter().find(|b| b.0 == index / BLOCK * BLOCK).copied().unwrap();
        let raw = r.block(index / BLOCK * BLOCK, h).unwrap();
        let off = (index % BLOCK) as usize;
        assert_eq!(u32::from_le_bytes(raw[off..off + 4].try_into().unwrap()), 0x1111_1111, "the block holds the frame-start word");
        // The command file is there and parses.
        assert!(super::super::trace::parse(&std::fs::read(dir.join("cmd-0.nftrace")).unwrap()).is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_save_replays_on_the_file_host_block_for_block() {
        // The round trip of the contract: this writer saves a frame, the replay side's file host reads it back.
        use super::super::file_host::{FileHost, Save, HOLE_UNSAVED_READ};
        let m = mem();
        let (input, label, index, _args) = frame(&m);
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        let dir = scratch("roundtrip");
        std::fs::create_dir_all(&dir).unwrap();
        let mut store = BlockStore::create(&dir).unwrap();
        write_frame(&dir, 0, &mut store, &a, &*m).unwrap();
        // A second frame that names no display (the old core's port gave none): the save omits the display line.
        let mut b = analyse(&input, m.clone(), no_gpu_image(), no_display());
        b.display = None;
        write_frame(&dir, 1, &mut store, &b, &*m).unwrap();
        savefmt::Meta {
            screen: "round trip".into(),
            exe: "x.exe".into(),
            frames: vec![frame_meta(&a, 11, &[]), frame_meta(&b, 12, &[("target_contents".to_string(), 0x4_1000_0000)])],
        }
        .write(&dir)
        .unwrap();

        let save = Arc::new(Save::open(&dir).unwrap());
        assert_eq!((save.meta.screen.as_str(), save.meta.frames, save.meta.flip.clone()), ("round trip", 2, vec![11, 12]));
        let d = save.meta.display[0].unwrap();
        assert_eq!((d.width, d.height, d.format, d.address), (1920, 1080, 0, 0x4_1000_0000));
        assert_eq!(save.meta.display[1], None, "no display is a named hole, not a guessed one");
        assert_eq!(save.meta.holes[1], vec![("target_contents".to_string(), 0x4_1000_0000)]);

        // Block for block: every block the writer listed reads back equal through the host, with no hole.
        let host = FileHost::new(save.clone(), 0).unwrap();
        let r = SaveReader::open(&dir).unwrap();
        let list = r.frame_blocks(0).unwrap();
        assert!(!list.is_empty());
        for &(addr, hash) in &list {
            let want = r.block(addr, hash).unwrap();
            let mut live = vec![0u8; want.len()];
            m.read(addr, &mut live);
            assert_eq!(want, live, "writer's block {addr:x} is the live memory");
            for off in (0..want.len()).step_by(8) {
                let got = host.rd64(addr + off as u64);
                assert_eq!(got.to_le_bytes(), want[off..off + 8], "block {addr:x}+{off:x}");
            }
        }
        assert!(host.holes().is_empty(), "{:?}", host.holes());
        assert_eq!(host.rd32(index), 0xABCD_EF01);

        // A block the writer did not save (the label block was only written) is a named hole, never silent zero.
        assert_eq!(host.rd32(label), 0);
        let h = host.holes();
        assert_eq!(h.len(), 1);
        assert_eq!((h[0].kind, h[0].first), (HOLE_UNSAVED_READ, label));

        // The saved commands replay on the host: the same counts the dry run made, and the flip is answered.
        host.reset(0).unwrap();
        let records = super::super::trace::parse(&std::fs::read(save.trace_path(0)).unwrap()).unwrap();
        let host = Arc::new(host);
        // (An NFSAVE2 save: the registers come from the file.)
        assert_eq!(save.meta.format, "NFSAVE2");
        let seeds = save.regs(0).unwrap().expect("an NFSAVE2 frame has its registers");
        let rep = super::super::trace::replay_on(&records, host.clone(), &|a, w| host.put(a, w), &seeds);
        let q = rep.queue("gfx").unwrap().counts;
        assert_eq!((q.draws, q.dispatches, q.flips), (a.draws, a.dispatches, 1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The index block, a snapshot of the live memory as the frame's start, then the CPU writes the index word.
    fn cpu_write_setup() -> (Arc<FakeMem>, FrameInput, StartCopy, u64, u64) {
        let m = mem();
        let (input, _label, index, args) = frame(&m);
        let first = analyse(&input, m.clone(), no_gpu_image(), no_display());
        let cand: BTreeMap<u64, u32> = first.blocks.iter().map(|b| (b.0, b.1)).collect();
        let snap = copy_blocks(&cand, &*m, u64::MAX, &|_, _| false);
        assert_eq!(snap.blocks.len(), 3, "the command, index and indirect blocks");
        // The CPU changes the index word after the hold, outside anything the frame itself does.
        m.put_words(index, &[0x2222_2222]);
        (m, input, snap, index, args)
    }

    fn saved_word(a: &Analysis, m: &FakeMem, name: &str, at: u64) -> u32 {
        let dir = scratch(name);
        std::fs::create_dir_all(&dir).unwrap();
        let mut store = BlockStore::create(&dir).unwrap();
        write_frame(&dir, 0, &mut store, a, m).unwrap();
        savefmt::Meta { screen: "t".into(), exe: "x.exe".into(), frames: vec![frame_meta(a, 1, &[])] }.write(&dir).unwrap();
        let r = SaveReader::open(&dir).unwrap();
        let (_, h) = r.frame_blocks(0).unwrap().iter().find(|b| b.0 == at / BLOCK * BLOCK).copied().unwrap();
        let raw = r.block(at / BLOCK * BLOCK, h).unwrap();
        let off = (at % BLOCK) as usize;
        let _ = std::fs::remove_dir_all(&dir);
        u32::from_le_bytes(raw[off..off + 4].try_into().unwrap())
    }

    #[test]
    fn a_cpu_write_during_the_frame_is_a_named_hole_and_a_gpu_write_is_not() {
        let (m, mut input, snap, index, args) = cpu_write_setup();
        // (1) A diff outside every noted range: the block keeps the live byte and carries the hole.
        let full = Arc::new(StartCopy { blocks: snap.blocks.clone(), ..Default::default() });
        input.start_copy = Some(full.clone());
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert_eq!(a.holes, vec![("cpu_write_during_frame".to_string(), index)], "{:?}", a.holes);
        assert_eq!(saved_word(&a, &m, "cpu1", index), 0x2222_2222, "the live word the title built the later submissions with");
        // (2) The same diff inside a noted GPU range: the replay redoes the write, so the block holds the start word.
        input.gpu_writes = vec![(index, 4)];
        let b = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(b.holes.is_empty(), "{:?}", b.holes);
        assert_eq!(saved_word(&b, &m, "cpu2", index), 0xABCD_EF01, "the exact frame-start word");
        // (3) A touched block missing from the copy: the live bytes (CP writes undone) and the named hole.
        let mut part = StartCopy::default();
        for (a, v) in &snap.blocks {
            if *a != args / BLOCK * BLOCK {
                part.blocks.insert(*a, v.clone());
            }
        }
        input.gpu_writes = vec![(args, 4)];
        input.start_copy = Some(Arc::new(part));
        let c = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(c.holes.contains(&("block_not_snapshotted".to_string(), args / BLOCK * BLOCK)), "{:?}", c.holes);
        assert!(c.holes.contains(&("gpu_write_not_undone".to_string(), args / BLOCK * BLOCK)), "{:?}", c.holes);
        // (4) The copy says a home held GPU results at the hold: named.
        let mut homed = StartCopy::default();
        for (a, v) in &snap.blocks {
            homed.blocks.insert(*a, v.clone());
        }
        homed.home_stale.insert(index / BLOCK * BLOCK);
        input.gpu_writes = vec![(index, 4)];
        input.start_copy = Some(Arc::new(homed));
        let d = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert_eq!(d.holes, vec![("gpu_home_not_written_back".to_string(), index / BLOCK * BLOCK)], "{:?}", d.holes);
        // (5) A big CP write over a block in the copy is no hole (the copy holds the start); over one outside it, still is.
        let mut e = FrameInput { subs: input.subs.clone(), ..Default::default() };
        e.start_copy = Some(Arc::new(StartCopy { blocks: snap.blocks.clone(), ..Default::default() }));
        e.unrestored.push((index, 1 << 20));
        let g = analyse(&e, m.clone(), no_gpu_image(), no_display());
        assert!(!g.holes.iter().any(|h| h.0 == "cp_write_not_undone"), "{:?}", g.holes);
        assert_eq!(saved_word(&g, &m, "cpu5", index), 0xABCD_EF01, "the copy stands over the big write's range");
        e.start_copy = Some(Arc::new(StartCopy::default()));
        let h = analyse(&e, m.clone(), no_gpu_image(), no_display());
        assert!(h.holes.iter().any(|x| x.0 == "cp_write_not_undone"), "{:?}", h.holes);
    }

    #[test]
    fn a_carried_over_register_reaches_the_dry_walk_and_the_replay() {
        use super::super::file_host::Save;
        use crate::hle::libs::agc_cmd::REG_VGT_INDEX_TYPE;
        let m = mem();
        // The frame only has DRAW_INDEX_OFFSET_2: the index base and type were set by an earlier frame.
        let idx = BASE + 0x30_FF00;
        let words = cat(&[pkt(op::DRAW_INDEX_OFFSET_2, &[100, 16, 60, 0])]);
        m.put_words(BASE, &words);
        let mut uc = vec![0u32; super::super::regs::UC_DWORDS];
        uc[REG_VGT_INDEX_TYPE as usize] = 1; // 32-bit indices
        let seed = RegSeed { ctx: vec![0; super::super::regs::CTX_DWORDS], sh: vec![0; super::super::regs::SH_DWORDS], uc, index_base: idx, num_instances: 1, ..Default::default() };
        let subs = vec![(crate::gpu::GFX, vec![(BASE, words.len() as u32)])];
        let input = FrameInput { subs: subs.clone(), regs: vec![(crate::gpu::GFX, seed.clone())], ..Default::default() };
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        let at: Vec<u64> = a.blocks.iter().map(|b| b.0).collect();
        // 60 indices of 4 bytes from index 16 reach into the next block; at 2 bytes they would not.
        assert!(at.contains(&(idx / BLOCK * BLOCK)) && at.contains(&(idx / BLOCK * BLOCK + BLOCK)), "{at:x?}");
        assert!(a.holes.is_empty(), "{:?}", a.holes);
        assert_eq!(a.start_regs.len(), 1);
        // The walk ended with the register state it started with (the frame sets none).
        assert!(walk_differs(&a.end_regs, &[(crate::gpu::GFX, seed.clone())]).is_empty());
        let mut changed = seed.clone();
        changed.sh[0x10] = 1;
        assert_eq!(walk_differs(&a.end_regs, &[(crate::gpu::GFX, changed)]), vec![("regs_walk_differs".to_string(), super::super::regs::SH_BASE as u64 + 0x40)]);
        // The same frame with no registers (an empty file host start): the base is 0, the first index is not in mapped
        // memory, and that is a named read, not a silent skip.
        let bare = analyse(&FrameInput { subs, ..Default::default() }, m.clone(), no_gpu_image(), no_display());
        assert!(bare.holes.contains(&("index_unmapped".to_string(), 0x20)), "{:?}", bare.holes);

        // The save writes the registers; the replay on the file host reports no hole.
        let dir = scratch("regs-roundtrip");
        std::fs::create_dir_all(&dir).unwrap();
        let mut store = BlockStore::create(&dir).unwrap();
        write_frame(&dir, 0, &mut store, &a, &*m).unwrap();
        savefmt::Meta { screen: "regs".into(), exe: "x.exe".into(), frames: vec![frame_meta(&a, 5, &[("target_contents".to_string(), 0x4_1000_0000)])] }.write(&dir).unwrap();
        let save = Arc::new(Save::open(&dir).unwrap());
        assert_eq!(save.regs(0).unwrap(), Some(vec![(crate::gpu::GFX, seed)]));
        let host = Arc::new(super::super::file_host::FileHost::new(save.clone(), 0).unwrap());
        let run = super::super::replay_cli::run_frame(&host, 0, 1).unwrap();
        assert_eq!(run.holes, 0, "{}", run.text);
        assert!(!run.text.contains("regs_not_saved"), "{}", run.text);
        // The same save as NFSAVE1: no registers, and the replay says so once.
        let meta = std::fs::read_to_string(dir.join("meta.txt")).unwrap().replace("format=NFSAVE2", "format=NFSAVE1");
        std::fs::write(dir.join("meta.txt"), meta).unwrap();
        std::fs::remove_file(dir.join("regs-0.bin")).unwrap();
        let v1 = Arc::new(Save::open(&dir).unwrap());
        assert_eq!(v1.regs(0).unwrap(), None);
        let host = Arc::new(super::super::file_host::FileHost::new(v1, 0).unwrap());
        let run = super::super::replay_cli::run_frame(&host, 0, 1).unwrap();
        assert_eq!(run.holes, 1, "{}", run.text);
        assert_eq!(run.text.matches("regs_not_saved").count(), 1, "{}", run.text);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_copy_respects_its_cap_and_leaves_out_unmapped_blocks() {
        let m = mem();
        let cand: BTreeMap<u64, u32> = [(BASE, BLOCK as u32), (BASE + BLOCK, BLOCK as u32), (BASE + 0x100_0000, BLOCK as u32)].into_iter().collect();
        let c = copy_blocks(&cand, &*m, BLOCK, &|a, _| a == BASE);
        assert_eq!(c.blocks.keys().copied().collect::<Vec<_>>(), vec![BASE], "one block fits the cap");
        assert!(c.home_stale.contains(&BASE));
        let c = copy_blocks(&cand, &*m, u64::MAX, &|_, _| false);
        assert_eq!(c.blocks.len(), 2, "the unmapped block is left out");
    }

    #[test]
    fn a_missing_extent_is_a_named_hole() {
        let m = mem();
        let touch = Arc::new(Mutex::new(Touch::default()));
        let c = Collector::new(touch.clone(), m.clone(), no_gpu_image());
        let mut t = touch.lock();
        // A T# whose format the sizing does not know: no size, so a hole with the base, and nothing added.
        let mut w = [0u32; 8];
        w[0] = ((BASE + 0x1000) >> 8) as u32;
        w[1] = (0x1FF << 20) | ((((BASE + 0x1000) >> 40) as u32) & 0xFF);
        let tex = Tsharp::decode(&w);
        assert!(crate::gpu::images::guest_size(&tex).is_none(), "test setup: the size must be unknown");
        c.resolved(&mut t, &Resolved::Image(tex));
        assert_eq!(t.holes, vec![("texture_size_unknown".to_string(), tex.base)]);
        assert!(t.ranges.is_empty());
        // An unsized pointer into unmapped memory is a hole too, and one into mapped memory is capped by its mapping.
        c.resolved(&mut t, &Resolved::Global(0x9_0000_0000, None));
        c.resolved(&mut t, &Resolved::Global(BASE + 0x2000, None));
        assert!(t.holes.contains(&("global_unsized_unmapped".to_string(), 0x9_0000_0000)));
        assert_eq!(t.ranges.last().copied(), Some((BASE + 0x2000, BASE + 0x50_0000, origin::BUFFER)));
        // A sized range running off its mapping keeps the mapped part and names the rest.
        c.resolved(&mut t, &Resolved::Global(BASE + 0x4F_0000, Some(0x20_0000)));
        assert!(t.holes.contains(&("buffer_unmapped".to_string(), BASE + 0x50_0000)));
        // A GPU-written image is a hole whatever its size.
        let g = Collector::new(touch.clone(), m.clone(), Arc::new(|b| b == BASE + 0x5000));
        let mut w2 = w;
        w2[0] = ((BASE + 0x5000) >> 8) as u32;
        g.resolved(&mut t, &Resolved::Image(Tsharp::decode(&w2)));
        assert!(t.holes.contains(&("gpu_image_contents".to_string(), BASE + 0x5000)));
    }

    #[test]
    fn large_cp_writes_over_touched_blocks_are_named() {
        let m = mem();
        let (mut input, ..) = frame(&m);
        // A CP write too large to undo that lands in the index block.
        let index = BASE + 0x30_0000;
        input.unrestored.push((index, 1 << 20));
        // One that lands in a block nothing reads is no hole.
        input.unrestored.push((BASE + 0x4F_0000, 4096));
        let a = analyse(&input, m.clone(), no_gpu_image(), no_display());
        assert!(a.holes.iter().any(|h| h.0 == "cp_write_not_undone" && h.1 == index), "{:?}", a.holes);
        assert!(!a.holes.iter().any(|h| h.1 == BASE + 0x4F_0000), "{:?}", a.holes);
    }

    #[test]
    fn selector_off_old_path_unchanged_when_no_save_is_armed() {
        // Nothing records unless a save is armed: the old core's hooks are single flag tests.
        assert!(!crate::gpu::replay::fetch_recording());
        crate::gpu::replay::note_fetch(0x1000, &[1, 2, 3]);
        assert_eq!(crate::gpu::replay::fetched_len(), 0);
        crate::gpu::replay::note_cp_write(0x1000, 4);
        assert!(crate::hle::libs::videoout::SHOT_PATH.lock().is_none());
        // The tool's other hooks keep nothing either: the GPU's declared writes, a queue's register state (and
        // `Ctl::Seed` is queued only by a save's own hold, never otherwise).
        let mut w = crate::gpu::ranges::Ranges::default();
        w.insert(0x4_0000_0000, 0x1000);
        crate::gpu::replay::note_gpu_write(&w);
        crate::gpu::replay::note_gpu_write_range(0x4_0000_0000, 0x1000);
        crate::gpu::replay::note_seed(crate::gpu::GFX, RegSeed::default());
        assert_eq!(crate::gpu::replay::tool_state_len(), (0, 0));
        // The reader without a hook behaves as before: a draw is counted, nothing else.
        let m = mem();
        let (input, ..) = frame(&m);
        let host = Arc::new(RecHost::new(m.clone(), Arc::new(StartView::default()), no_display()));
        let mut r = Reader::new("gfx", crate::gpu::GFX, false, host, Arc::new(LabelBook::default()));
        r.sink = Some(Arc::new(NullSink));
        assert!(r.hook.is_none());
        r.run_submission(&input.subs[0].1);
        assert_eq!((r.counts.draws, r.counts.dispatches), (1, 1));
    }

    #[test]
    fn overlay_layers() {
        let mut o = ByteOverlay::default();
        o.write(4094, &[1, 2, 3, 4]);
        let mut out = [9u8; 6];
        assert_eq!(o.apply(4093, &mut out), 4);
        assert_eq!(out, [9, 1, 2, 3, 4, 9]);
        assert_eq!(ByteOverlay::default().apply(0, &mut out), 0);
    }
}
