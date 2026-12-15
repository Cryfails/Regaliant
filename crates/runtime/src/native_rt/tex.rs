//! Native textures (NATIVE-DESIGN.md 7n; the user's direction of 2026-12-04 night): in alone
//! mode the executor fills its textures from guest memory itself, where the title's GPU reads
//! them, and follows the title's writes to them through the write tracker and the write watch:
//! no texel comes from main's texture cache or main's device. Before, each texture was an image
//! over main's memory of it, which main uploaded again in place on its own device unordered with
//! the executor's reads, or a copy filled and refilled from main's cache; and every image the GPU
//! writes (render targets, storage images, a temporal pass's history among them) was filled there
//! from guest memory's stale bytes at its first use, and again whenever an eviction made it anew
//! (the rainbow fault's suspect, NATIVE-FINDINGS.md 2026-12-04 night).
//!
//! - A texture (an image made to be sampled that the GPU does not write) is filled at its first
//!   use: the executor records its copy from the staging ring before the work that samples it,
//!   and the "native-fill" thread detiles the parts guest memory maps straight into the ring's
//!   bytes (on several threads when large), the others zeroed, while the executor goes on; the
//!   submission of that copy waits for them (`first_fill`, `::native::exec::host_writes`).
//! - Its memory is watched (a region of native's own write tracking, `super::watch`; main's
//!   tracking and caches are not made, NATIVE-DESIGN.md 7o): the title's CPU writes found in the
//!   write watch's marks, file reads into it, mapping changes and the executor's own write-backs. The
//!   "native-tex" thread checks the textures bound lately in turns, the new and streamed ones at
//!   every flip (`Job`): the written parts whose bytes changed (hashed) are detiled there and
//!   copied in at the executor's next flip (`apply`).
//! - An image the executor writes (a target, a storage image, a block feed) is its own from then
//!   on and never filled from guest memory again: made anew after an eviction it starts zeroed,
//!   as do images a storage T# the title registered writes at level 0, and depth images
//!   (`images::Reg::tex_new`).
//!
//! `DS_NATIVE_MAIN_TEX=1`: the old way, from main's cache, for an A/B.

use crate::gpu::desc::Tsharp;
use crate::gpu::images::ImageKey;
use crate::gpu::tiling;
use ::native::exec::{Exec, NImage};
use ash::vk;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

mod ready;

/// A successful read has finished writing its destination and dropped its host-write guard.
pub fn read_completed(base: u64, bytes: u64) {
    ready::completed(base, bytes, false);
}

/// A newly registered sampled descriptor, with the title's exact words.
pub(super) fn prepare_view(raw: [u32; 8]) {
    ready::view(raw);
}

pub(super) fn ready_tracking() -> bool {
    ready::tracking()
}

pub(super) fn preparation_active() -> bool {
    ready::active()
}

pub(super) fn preparation_saw_hints() -> bool {
    ready::saw_hints()
}

pub(super) fn expire_prepared() {
    ready::expire();
}

/// `DS_NATIVE_MAIN_TEX=1`: alone mode's textures from main's texture cache, as before 2026-12-04 night.
pub fn main_tex() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_MAIN_TEX").ok().as_deref() == Some("1"))
}

/// Alone mode drawing every frame, its textures its own (this module).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = super::exec::alone() && super::exec::continuous() && !main_tex();
        if on {
            ready::start();
            crate::info!("native exec: native textures: the executor fills its textures from guest memory and follows the title's writes to them itself (DS_NATIVE_MAIN_TEX=1: from main's cache)");
        }
        on
    })
}

/// Counts since boot (`line`).
static STATS: [AtomicU64; 27] = [const { AtomicU64::new(0) }; 27];
const FILLS: usize = 0;
const FILL_BYTES: usize = 1;
const FILL_US: usize = 2;
const FILL_ZEROED: usize = 3;
const GPU_ZEROED: usize = 4;
const NOT_FILLED: usize = 5;
const CHECKS: usize = 6;
const READ_PARTS: usize = 7;
const CHANGED: usize = 8;
const AGAIN_BYTES: usize = 9;
const WORK_US: usize = 10;
const BUSY: usize = 11;
const APPLIED: usize = 12;
const APPLY_US: usize = 13;
const UNKNOWN: usize = 14;
const FILLER_US: usize = 15;
const LATE_UNMAPPED: usize = 16;
const FILLER_JOBS: usize = 17;
/// The bytes of the parts not mapped at a first fill (zeroed): mips the title has not streamed in.
const FILL_ZEROED_BYTES: usize = 18;
/// The bytes of such parts copied in later, once the title mapped them.
const ZEROED_IN_BYTES: usize = 19;
/// The parts not mapped at a first fill zeroed by the GPU, not staged (`gpu_zeros`).
const GPU_ZEROED_PARTS: usize = 20;
/// The first fills' takes of the write watch over their textures: time, those finding pages
/// written, and those pages.
const FILL_TAKE_US: usize = 21;
const FILL_TAKE_HIT: usize = 22;
const FILL_TAKE_PAGES: usize = 23;
/// The streamed chunks' marks taken ahead (`pre_take`): chunks, pages found written, their
/// thread's time.
const PRE_TAKES: usize = 24;
const PRE_PAGES: usize = 25;
const PRE_US: usize = 26;

/// `DS_NATIVE_PRE_TAKE=0`: a streamed chunk's write-watch marks left to the texture's first fill
/// (on the executor's thread) and its checks, as before 2026-12-07.
fn pre_take_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_PRE_TAKE").ok().as_deref() != Some("0"))
}

/// The title's streaming copied a texture chunk into guest [base, base + size)
/// (`engine::tex_chunk_hook`, on the title's thread right after the copy): the write watch's
/// marks over it taken on a thread of their own and the textures' regions over it told, so the
/// texture's first fill on the executor's thread finds them taken. Those takes reset ~550,000-
/// 600,000 pages a walk there, 141-161 ms, ~0.25 us a page (runs -191259, -191526). A write after
/// this take is marked as before, for the first fill's take or a check.
pub fn pre_take(base: u64, size: u64) {
    ready::completed(base, size, true);
    if size == 0 || !pre_take_on() || !super::own() || !super::exec::alone() {
        return;
    }
    static TX: OnceLock<std::sync::mpsc::Sender<(u64, u64)>> = OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<(u64, u64)>();
        std::thread::Builder::new()
            .name("native-pretake".into())
            .spawn(move || {
                crate::thread::pin_native();
                let mut pages = Vec::new();
                while let Ok((a, n)) = rx.recv() {
                    let t0 = std::time::Instant::now();
                    pages.clear();
                    let _ = super::watch::take(a, n, &mut pages, None, 4);
                    add(PRE_TAKES, 1);
                    add(PRE_PAGES, pages.len() as u64);
                    add(PRE_US, t0.elapsed().as_micros() as u64);
                }
            })
            .expect("the streamed chunks' takes' thread");
        tx
    });
    let _ = tx.send((base, size));
}

/// `DS_NATIVE_FILL_GPU_ZEROS=0`: a first fill's parts not mapped staged as zeros, as before
/// 2026-12-06 night (for the A/B).
fn gpu_zeros() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_FILL_GPU_ZEROS").ok().as_deref() != Some("0"))
}

/// `DS_NATIVE_FILL_ASYNC=0`: first fills detiled on the executor's thread, as before 2026-12-06
/// (for the A/B).
fn fill_async() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_FILL_ASYNC").ok().as_deref() != Some("0"))
}

fn add(i: usize, n: u64) {
    STATS[i].fetch_add(n, Ordering::Relaxed);
}

/// The bytes of texture `n`'s parts its first fill zeroed, not mapped then (mips the title had
/// not streamed in; some copied in since): the images census.
pub fn zeroed_bytes(n: &NTex) -> u64 {
    n.zeroed.iter().map(|&p| n.plan.packed(p as usize)).sum()
}

/// An image made zeroed for the GPU's writes (`images::Reg::tex_new`).
pub fn note_gpu_zeroed() {
    add(GPU_ZEROED, 1);
}

/// A texture left zeroed: no layout for it, or no T# of it (`images::Reg::tex_new`).
pub fn note_not_filled() {
    add(NOT_FILLED, 1);
}

/// First fills, changed parts applied and GPU-zeroed images so far (`DS_NATIVE_FLIP_EVENTS`).
pub fn event_counts() -> [u64; 3] {
    [STATS[FILLS].load(Ordering::Relaxed), STATS[APPLIED].load(Ordering::Relaxed), STATS[GPU_ZEROED].load(Ordering::Relaxed)]
}

/// The counts, for the windows' reports.
pub fn line() -> String {
    let s: Vec<u64> = STATS.iter().map(|a| a.load(Ordering::Relaxed)).collect();
    let (hw, hw_ns) = ::native::exec::host_writes::waited();
    format!(
        "native textures: {} first fills ({} MiB, {:.0} ms on the executor's thread, its takes of the write watch {:.0} ms, {} of them finding {} pages written; the streamed chunks' marks taken ahead {} times, {} pages found written, {:.0} ms on their thread; {} pieces detiled by the fill thread, {:.0} ms, the submissions waiting for it {} times, {:.0} ms; {} parts not mapped zeroed ({} MiB, {} of them by the GPU, the rest sparse textures' left unbound), {} more found unmapped by the fill thread, {} MiB of them copied in once mapped), {} images made zeroed for the GPU's writes, {} textures not filled (no layout or T#); {} checks ({} where the write watch could not tell), {} parts read, {} changed ({} MiB detiled again; the checking thread {:.0} ms, {} batches put off while it was busy), {} copied in ({:.0} ms on the executor's thread){}",
        s[FILLS],
        s[FILL_BYTES] >> 20,
        s[FILL_US] as f64 / 1e3,
        s[FILL_TAKE_US] as f64 / 1e3,
        s[FILL_TAKE_HIT],
        s[FILL_TAKE_PAGES],
        s[PRE_TAKES],
        s[PRE_PAGES],
        s[PRE_US] as f64 / 1e3,
        s[FILLER_JOBS],
        s[FILLER_US] as f64 / 1e3,
        hw,
        hw_ns as f64 / 1e6,
        s[FILL_ZEROED],
        s[FILL_ZEROED_BYTES] >> 20,
        s[GPU_ZEROED_PARTS],
        s[LATE_UNMAPPED],
        s[ZEROED_IN_BYTES] >> 20,
        s[GPU_ZEROED],
        s[NOT_FILLED],
        s[CHECKS],
        s[UNKNOWN],
        s[READ_PARTS],
        s[CHANGED],
        s[AGAIN_BYTES] >> 20,
        s[WORK_US] as f64 / 1e3,
        s[BUSY],
        s[APPLIED],
        s[APPLY_US] as f64 / 1e3,
        ready::line()
    )
}

/// A texture's generation (`NTex::generation`): a texture made anew gets another.
pub fn next_gen() -> u64 {
    static GEN: AtomicU64 = AtomicU64::new(1);
    GEN.fetch_add(1, Ordering::Relaxed)
}

/// A texture the executor fills from guest memory (`images::Reg::ntex`): the T# it was planned
/// by, its layout, its write tracker's region, its generation, the parts its first fill zeroed
/// (not mapped then).
pub struct NTex {
    pub raw: [u32; 8],
    pub plan: Arc<Plan>,
    pub region: u32,
    pub generation: u64,
    pub zeroed: Arc<Vec<u32>>,
}

enum Lay {
    D2(tiling::Layout),
    D3(tiling::Layout3d),
}

/// The layout of a texture's guest memory as the executor's image holds it: its parts (a level
/// of a layer, level-major; a volume is one) and where each lies there.
pub struct Plan {
    lay: Lay,
    elem: u64,
    block: bool,
    layers: u32,
    levels: u32,
    /// The first level its parts begin at (1 for a texture held without its top level,
    /// `native::exec::tex_less`).
    first: u32,
    /// The guest bytes it spans.
    pub size: u64,
}

impl Plan {
    /// The layout of the memory of `key` (the executor's image, with its layers and levels), by
    /// the swizzle mode and guest format of `t`, a T# of it.
    pub fn of(key: &ImageKey, t: &Tsharp) -> Result<Plan, String> {
        let el = crate::gpu::images::elem_log2(t.format).ok_or_else(|| format!("format {} of unknown element size", t.format))?;
        let block = (169..=182).contains(&t.format);
        if key.ty3d {
            if !tiling::is_thick_3d(t.sw_mode) || key.levels > 1 || block {
                return Err(format!("3D layout of swizzle mode {} with {} levels", t.sw_mode, key.levels));
            }
            let l = tiling::layout_3d(t.sw_mode, el, key.width, key.height, key.layers).ok_or_else(|| format!("3D swizzle mode {}", t.sw_mode))?;
            let size = l.size();
            return Ok(Plan { lay: Lay::D3(l), elem: 1 << el, block, layers: 1, levels: 1, first: 0, size });
        }
        let (layers, levels) = (key.layers.max(1), key.levels.max(1));
        let l = tiling::layout(t.sw_mode, el, key.width, key.height, levels, block).ok_or_else(|| format!("swizzle mode {}", t.sw_mode))?;
        let size = l.size(layers);
        Ok(Plan { lay: Lay::D2(l), elem: 1 << el, block, layers, levels, first: 0, size })
    }

    /// The same, its parts from level `first` on (a 2D texture's, below its last level).
    pub fn from_level(mut self, first: u32) -> Plan {
        if matches!(self.lay, Lay::D2(_)) && first < self.levels {
            self.first = first;
        }
        self
    }

    /// Part `i`'s level and layer, the image's.
    pub fn level_layer(&self, i: usize) -> (u32, u32) {
        let (m, l) = self.at(i);
        (m as u32, l)
    }

    /// Its parts.
    pub fn parts(&self) -> usize {
        (self.levels - self.first) as usize * self.layers as usize
    }

    /// Part `i`'s level and layer.
    fn at(&self, i: usize) -> (usize, u32) {
        (self.first as usize + i / self.layers as usize, (i % self.layers as usize) as u32)
    }

    /// Part `i`'s tiled bytes in guest memory: their offset from the base and length (a level in
    /// the mip tail: the tail's block, which the tail's levels share).
    pub fn range(&self, i: usize) -> (u64, u64) {
        match &self.lay {
            Lay::D3(l) => (0, l.size()),
            Lay::D2(l) => {
                let (mip, layer) = self.at(i);
                let m = &l.mips[mip];
                let start = layer as u64 * l.slice_size + if m.tail.is_some() { 0 } else { m.offset };
                (start, if m.tail.is_some() { 1u64 << l.block_log2 } else { m.pitch as u64 * m.padded_height as u64 * self.elem })
            }
        }
    }

    /// Part `i`'s detiled bytes.
    pub fn packed(&self, i: usize) -> u64 {
        match &self.lay {
            Lay::D3(l) => l.width as u64 * l.height as u64 * l.depth as u64 * self.elem,
            Lay::D2(l) => {
                let m = &l.mips[self.at(i).0];
                m.width as u64 * m.height as u64 * self.elem
            }
        }
    }

    /// Part `i`'s copy from `off` in a staging buffer.
    pub fn region(&self, i: usize, off: u64) -> vk::BufferImageCopy {
        match &self.lay {
            Lay::D3(l) => vk::BufferImageCopy::default()
                .buffer_offset(off)
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 })
                .image_extent(vk::Extent3D { width: l.width, height: l.height, depth: l.depth }),
            Lay::D2(l) => {
                let (mip, layer) = self.at(i);
                let m = &l.mips[mip];
                vk::BufferImageCopy::default()
                    .buffer_offset(off)
                    .buffer_row_length(if self.block { m.width * 4 } else { m.width })
                    .buffer_image_height(if self.block { m.height * 4 } else { m.height })
                    .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: mip as u32, base_array_layer: layer, layer_count: 1 })
                    .image_extent(vk::Extent3D { width: m.texel_w, height: m.texel_h, depth: 1 })
            }
        }
    }

    /// Part `i` detiled from `src` (guest memory from the texture's base) into `dst` (`packed`).
    fn detile(&self, src: &[u8], i: usize, dst: &mut [u8]) {
        match &self.lay {
            Lay::D3(l) => l.detile_into(src, dst),
            Lay::D2(l) => {
                let (mip, layer) = self.at(i);
                l.detile_into(src, mip, layer, dst)
            }
        }
    }

    /// Detile one private snapshot. Work in bands/slices so speculative jobs do not
    /// occupy the shared fill pool and can stop between bounded calls to the tiler.
    fn detile_snapshot(&self, src: &[u8], i: usize, dst: &mut [u8], more: impl Fn() -> bool) -> bool {
        const QUANTUM: usize = 1 << 20;
        if !more() {
            return false;
        }
        if self.range(i).0 == 0 && dst.len() < QUANTUM {
            detile_parts(self, src, &[(i, 0)], dst);
            return more();
        }
        match &self.lay {
            Lay::D3(l) => {
                let slice = l.width as usize * l.height as usize * self.elem as usize;
                if slice > 4 * QUANTUM {
                    return false;
                }
                for (z, out) in dst.chunks_mut(slice).enumerate() {
                    if !more() {
                        return false;
                    }
                    l.detile_slices(src, z as u32, z as u32 + 1, out);
                }
            }
            Lay::D2(l) => {
                let (mip, layer) = self.at(i);
                let m = &l.mips[mip];
                let mut band = l.clone();
                // Keep the original layer's XOR and the tail coordinates. Only the
                // origin in the source slice changes.
                band.slice_size = 0;
                band.mips[mip].offset = 0;
                if dst.len() < QUANTUM {
                    band.detile_into(src, mip, layer, dst);
                    return more();
                }
                let row = m.width as usize * self.elem as usize;
                let blocks = (QUANTUM - 1) / (row * l.block_h as usize);
                if blocks == 0 || m.tail.is_some() {
                    return false;
                }
                let rows = blocks * l.block_h as usize;
                for (b, out) in dst.chunks_mut(rows * row).enumerate() {
                    if !more() {
                        return false;
                    }
                    band.mips[mip].height = (out.len() / row) as u32;
                    band.mips[mip].offset = b as u64 * rows as u64 * m.pitch as u64 * self.elem;
                    band.detile_into(src, mip, layer, out);
                }
            }
        }
        more()
    }
}

#[cfg(test)]
mod preparation_tests {
    use super::*;

    fn compare(plan: &Plan) {
        let input: Vec<u8> = (0..plan.size).map(|i| ((i >> 4) ^ i.wrapping_mul(16777619) ^ (i >> 17)) as u8).collect();
        for i in 0..plan.parts() {
            let (start, len) = plan.range(i);
            let mut demand = vec![0; plan.packed(i) as usize];
            detile_parts(plan, &input, &[(i, 0)], &mut demand);
            let mut speculative = vec![0; demand.len()];
            assert!(plan.detile_snapshot(&input[start as usize..(start + len) as usize], i, &mut speculative, || true));
            assert_eq!(speculative, demand, "mip and layer {:?}", plan.level_layer(i));
        }
    }

    #[test]
    fn preparation_matches_demand_for_array_bands_xor_tails_and_a_dropped_top_mip() {
        for (width, height, levels, elem, block) in [(1024, 771, 8, 2, false), (513, 391, 8, 4, true)] {
            let l = tiling::layout(21, elem, width, height, levels, block).unwrap();
            let size = l.size(2);
            let p = Plan { lay: Lay::D2(l), elem: 1 << elem, block, layers: 2, levels, first: 0, size };
            compare(&p);
            let low = p.from_level(1);
            compare(&low);
            assert_eq!(low.level_layer(0), (1, 0));
        }
    }

    #[test]
    fn preparation_matches_demand_for_a_thick_volume_and_honors_cancellation() {
        let l = tiling::layout_3d(25, 2, 129, 79, 29).unwrap();
        let size = l.size();
        let p = Plan { lay: Lay::D3(l), elem: 4, block: false, layers: 1, levels: 1, first: 0, size };
        compare(&p);
        let mut out = vec![0x20; p.packed(0) as usize];
        assert!(!p.detile_snapshot(&[], 0, &mut out, || false));
        assert!(out.iter().all(|&b| b == 0x20));
    }
}

/// A piece of the staging ring at most (a part larger than it goes alone).
const PIECE: usize = 64 << 20;

/// Parts laid out from offset 0, each at a multiple of 16 bytes: (part, offset), and the bytes.
fn lay_out(plan: &Plan, parts: impl Iterator<Item = usize>) -> (Vec<(usize, usize)>, usize) {
    let mut v = Vec::new();
    let mut at = 0usize;
    for i in parts {
        v.push((i, at));
        at += (plan.packed(i) as usize).next_multiple_of(16);
    }
    (v, at)
}

/// Which of `parts` guest memory maps, by the mapping table, looked up before the guest-reader
/// lock (its holders must not take the table's): (the table's generation then, the whole span
/// mapped, each part mapped when not).
struct Table {
    g0: u64,
    whole: bool,
    parts: Vec<bool>,
}

fn map_table(base: u64, plan: &Plan, parts: &[usize]) -> Table {
    let g0 = crate::mem::MAP_GEN.load(Ordering::SeqCst);
    let whole = crate::gpu::cp::valid(base, plan.size) && crate::mem::host_readable(base, plan.size);
    let parts = if whole {
        Vec::new()
    } else {
        parts
            .iter()
            .map(|&i| {
                let (o, l) = plan.range(i);
                crate::gpu::cp::valid(base + o, l) && crate::mem::host_readable(base + o, l)
            })
            .collect()
    };
    Table { g0, whole, parts }
}

/// Whether guest memory maps all of a texture's span (`plan` of its memory at `base`): else some
/// of its parts are not mapped, mips the title has not streamed in (its image made sparse,
/// `images::Reg::make_new`).
pub fn whole_mapped(base: u64, plan: &Plan) -> bool {
    crate::gpu::cp::valid(base, plan.size) && crate::mem::host_readable(base, plan.size)
}

/// Under the guest-reader lock: whether each of `parts` is mapped, the table's answer while no
/// mapping changed since it was read, else the operating system's.
fn mapped_now(t: &Table, base: u64, plan: &Plan, parts: &[usize]) -> Vec<bool> {
    mapped_now_from(t, base, plan, parts, 0)
}

/// `mapped_now` for `parts`, those of the table's from its part `from` on.
fn mapped_now_from(t: &Table, base: u64, plan: &Plan, parts: &[usize], from: usize) -> Vec<bool> {
    let held = crate::mem::table_view_held(t.g0) || crate::mem::table_view_held_for(t.g0, base, base + plan.size);
    let whole = if held { t.whole } else { crate::gpu::cp::valid(base, plan.size) && crate::mem::os_readable(base, plan.size) };
    parts
        .iter()
        .enumerate()
        .map(|(k, &i)| {
            if whole {
                return true;
            }
            if held {
                return t.parts[from + k];
            }
            let (o, l) = plan.range(i);
            crate::gpu::cp::valid(base + o, l) && crate::mem::os_readable(base + o, l)
        })
        .collect()
}

/// Diagnosis (`native cmpprog`, `images::Reg::cmp_guest`): `parts` of the texture at `base`
/// detiled from guest memory now, each `None` when it is not mapped.
pub fn guest_parts(base: u64, plan: &Plan, parts: &[usize]) -> Vec<Option<Vec<u8>>> {
    let t = map_table(base, plan, parts);
    let _readers = crate::mem::GUEST_READERS.read();
    let now = mapped_now(&t, base, plan, parts);
    parts
        .iter()
        .zip(now)
        .map(|(&i, m)| {
            if !m {
                return None;
            }
            let (o, l) = plan.range(i);
            // SAFETY: a part mapped now, under the guest-reader lock (as `filler`).
            let src = unsafe { std::slice::from_raw_parts(base as *const u8, (o + l) as usize) };
            let mut dst = vec![0u8; plan.packed(i) as usize];
            plan.detile(src, i, &mut dst);
            Some(dst)
        })
        .collect()
}

/// Parts `(i, offset)` detiled from `src` into `dst` at their offsets: those under 1 MiB on several
/// threads at once when they are many (the layouts split larger ones themselves).
fn detile_parts(plan: &Plan, src: &[u8], parts: &[(usize, usize)], dst: &mut [u8]) {
    let small = |i: usize| plan.packed(i) < 1 << 20;
    let small_bytes: u64 = parts.iter().filter(|p| small(p.0)).map(|p| plan.packed(p.0)).sum();
    let together = small_bytes >= 1 << 20;
    for &(i, off) in parts {
        if !together || !small(i) {
            let n = plan.packed(i) as usize;
            plan.detile(src, i, &mut dst[off..off + n]);
        }
    }
    if !together {
        return;
    }
    let threads = crate::gpu::pool::threads().max(1);
    let mut order: Vec<(usize, usize)> = parts.iter().copied().filter(|p| small(p.0)).collect();
    order.sort_by_key(|p| p.1);
    let mut jobs: Vec<Vec<(usize, &mut [u8])>> = (0..threads).map(|_| Vec::new()).collect();
    let mut rest: &mut [u8] = dst;
    let mut at = 0usize;
    for (k, &(i, off)) in order.iter().enumerate() {
        let n = plan.packed(i) as usize;
        let (_, tail) = std::mem::take(&mut rest).split_at_mut(off - at);
        let (mine, after) = tail.split_at_mut(n);
        rest = after;
        at = off + n;
        jobs[k % threads].push((i, mine));
    }
    let jobs: Vec<parking_lot::Mutex<Vec<(usize, &mut [u8])>>> = jobs.into_iter().map(parking_lot::Mutex::new).collect();
    crate::gpu::pool::for_each(jobs.len(), &|k| {
        for (i, out) in jobs[k].lock().iter_mut() {
            plan.detile(src, *i, out);
        }
    });
}

/// A part's hash: never hashed yet, not mapped, and zeroed by the first fill (not mapped then:
/// looked at by every check until it is).
const NONE: u64 = 0;
const UNMAPPED: u64 = 0x5555_5555_5555_5555;
const ZEROED: u64 = 0x3333_3333_3333_3333;

/// A hash of `n` guest bytes at `a` (four lanes of 64-bit words), never one of the marks above.
fn hash(a: u64, n: usize) -> u64 {
    let mut h = [0x243F_6A88_85A3_08D3u64, 0x1319_8A2E_0370_7344, 0xA409_3822_299F_31D0, 0x082E_FA98_EC4E_6C89];
    let p = a as *const u64;
    let words = n / 8;
    let mut i = 0;
    while i + 4 <= words {
        for (l, hl) in h.iter_mut().enumerate() {
            // SAFETY: inside the caller's mapped part, under the guest-reader lock.
            let x = unsafe { p.add(i + l).read_unaligned() };
            *hl = (*hl ^ x).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(31);
        }
        i += 4;
    }
    let mut t = n as u64;
    for k in i * 8..n {
        // SAFETY: as above.
        t = t.rotate_left(8) ^ unsafe { *((a + k as u64) as *const u8) } as u64;
    }
    let v = h[0] ^ h[1].rotate_left(13) ^ h[2].rotate_left(29) ^ h[3].rotate_left(43) ^ t.wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    if v == NONE || v == UNMAPPED || v == ZEROED { v ^ 1 } else { v }
}

/// The hashes of `parts` (`UNMAPPED` for those not mapped), on several threads when large.
fn hash_parts(base: u64, plan: &Plan, parts: &[usize], mapped: &[bool]) -> Vec<u64> {
    let out: Vec<AtomicU64> = parts.iter().map(|_| AtomicU64::new(UNMAPPED)).collect();
    let bytes: u64 = parts.iter().zip(mapped).filter(|(_, m)| **m).map(|(&i, _)| plan.range(i).1).sum();
    let one = |k: usize| {
        if mapped[k] {
            let (o, l) = plan.range(parts[k]);
            out[k].store(hash(base + o, l as usize), Ordering::Relaxed);
        }
    };
    if bytes >= 1 << 20 && parts.len() > 1 {
        crate::gpu::pool::for_each(parts.len(), &one);
    } else {
        (0..parts.len()).for_each(one);
    }
    out.into_iter().map(AtomicU64::into_inner).collect()
}

/// A piece of a first fill for the fill thread (`filler`): its parts (part, offset in `dst`,
/// mapped when the executor looked), the mapping table then, the staging ring's bytes it writes,
/// and the write held until they are written.
struct FillJob {
    base: u64,
    plan: Arc<Plan>,
    parts: Vec<(usize, usize, bool)>,
    table: Table,
    dst: usize,
    len: usize,
    _demand: Option<Arc<ready::Demand>>,
    _write: ::native::exec::host_writes::HostWrite,
}

static FILL_TX: OnceLock<std::sync::mpsc::Sender<FillJob>> = OnceLock::new();

/// The guest-reader lock held by the fill thread for this many detiled bytes at most (a larger
/// part alone): a mapping change waits for it, and the memory manager's lock with it
/// (`mem::retry_deferred`), which the executor's looks at the mapping take.
const FILL_HOLD: u64 = 4 << 20;

/// The fill thread: each piece's mapped parts detiled into the ring's bytes, a batch of parts
/// at a time under the guest-reader lock and by its own look at the mapping (a part unmapped
/// since the executor's look zeroed instead, counted), the others zeroed; its write then done.
fn filler(rx: std::sync::mpsc::Receiver<FillJob>) {
    while let Ok(j) = rx.recv() {
        let t0 = std::time::Instant::now();
        let plan = &*j.plan;
        let idx: Vec<usize> = j.parts.iter().map(|p| p.0).collect();
        // SAFETY: `len` bytes of the staging ring the executor reserved for this piece: theirs
        // until the submission of its copy, which waits for this job's write.
        let dst = unsafe { std::slice::from_raw_parts_mut(j.dst as *mut u8, j.len) };
        let mut a = 0;
        while a < j.parts.len() {
            let (mut b, mut held) = (a, 0u64);
            while b < j.parts.len() && (b == a || held + plan.packed(j.parts[b].0) <= FILL_HOLD) {
                held += plan.packed(j.parts[b].0);
                b += 1;
            }
            let ps = &j.parts[a..b];
            let _readers = crate::mem::GUEST_READERS.read();
            let now = mapped_now_from(&j.table, j.base, plan, &idx[a..b], a);
            let todo: Vec<(usize, usize)> = ps.iter().zip(&now).filter(|(p, m)| p.2 && **m).map(|(p, _)| (p.0, p.1)).collect();
            let end = todo.iter().map(|&(p, _)| plan.range(p)).map(|(o, l)| o + l).max().unwrap_or(0);
            // SAFETY: as in `first_fill`: only the parts mapped now, under the guest-reader lock.
            let src = unsafe { std::slice::from_raw_parts(j.base as *const u8, end as usize) };
            detile_parts(plan, src, &todo, dst);
            for (p, m) in ps.iter().zip(&now) {
                if !(p.2 && *m) {
                    dst[p.1..p.1 + plan.packed(p.0) as usize].fill(0);
                    if p.2 {
                        add(LATE_UNMAPPED, 1);
                    }
                }
            }
            a = b;
        }
        add(FILLER_JOBS, 1);
        add(FILLER_US, t0.elapsed().as_micros() as u64);
    }
}

/// A new texture's first fill: the write watch's marks over it taken first (what the title writes
/// from here on is the checks' to find), then in pieces of at most `PIECE` bytes each piece's
/// copy into `img` recorded after the work recorded so far, its bytes in the staging ring: the
/// mapped parts detiled straight into them and the others zeroed, by the fill thread (its
/// submission waits for that, `fill_async`) or here. The parts zeroed.
pub fn first_fill(ex: &mut Exec, img: &NImage, key: &ImageKey, plan: &Arc<Plan>, region: u32, prepared_raw: Option<&[u32; 8]>) -> Result<Vec<u32>, String> {
    let base = key.base;
    let demand = ready::Demand::start();
    let t0 = std::time::Instant::now();
    let mut pages = Vec::new();
    let _ = super::watch::take(base, plan.size, &mut pages, Some(region), 4);
    let _ = super::watch::take_dirty(region);
    add(FILL_TAKE_US, t0.elapsed().as_micros() as u64);
    if !pages.is_empty() {
        add(FILL_TAKE_HIT, 1);
        add(FILL_TAKE_PAGES, pages.len() as u64);
    }
    let n = plan.parts();
    let (mut i, mut bytes, mut zeroed) = (0usize, 0u64, Vec::new());
    // (`DS_NATIVE_WATCH_INIT`: a watched base's bytes as filled, for their summary: here.)
    let mut seen: Option<Vec<u8>> = super::images::watch_init(base).then(Vec::new);
    let prepared = prepared_raw.filter(|_| seen.is_none()).map_or_else(Vec::new, |raw| ready::take(key, raw));
    // (The parts the mapping names unmapped, mips the title has not streamed in, zeroed by the
    // GPU, not staged: two thirds of the first fills' bytes were such zeros, written by the fill
    // thread and copied over the bus, runs -222723 to -223527. One mapped since is copied in at
    // its next check, as one the fill found unmapped.)
    let all: Vec<usize> = (0..n).collect();
    let staged: Vec<usize> = if seen.is_some() || !gpu_zeros() {
        all
    } else {
        let t = map_table(base, plan, &all);
        if t.whole {
            all
        } else {
            let (m, u): (Vec<usize>, Vec<usize>) = all.into_iter().partition(|&p| t.parts[p]);
            if !u.is_empty() {
                let lp: Vec<(u32, u32)> = u.iter().map(|&p| plan.level_layer(p)).collect();
                ex.zero_parts(img, &lp)?;
                for &p in &u {
                    zeroed.push(p as u32);
                    add(FILL_ZEROED_BYTES, plan.packed(p));
                }
                // (A sparse texture's parts not bound read as zero: not written.)
                add(GPU_ZEROED_PARTS, Exec::with_memory(img, &lp).len() as u64);
            }
            m
        }
    };
    let n = staged.len();
    let tx = (fill_async() && seen.is_none()).then(|| {
        FILL_TX.get_or_init(|| {
            let (tx, rx) = std::sync::mpsc::channel::<FillJob>();
            std::thread::Builder::new().name("native-fill".into()).spawn(move || filler(rx)).expect("the native fills' thread");
            tx
        })
    });
    while i < n {
        let mut j = i + 1;
        let mut len = (plan.packed(staged[i]) as usize).next_multiple_of(16);
        while j < n {
            let p = (plan.packed(staged[j]) as usize).next_multiple_of(16);
            if len + p > PIECE {
                break;
            }
            len += p;
            j += 1;
        }
        let idx: Vec<usize> = staged[i..j].to_vec();
        let (offs, len) = lay_out(plan, idx.iter().copied());
        // (The ring's bytes before the lock: taking them may wait for the GPU.)
        let (at, ptr) = ex.staging_block(len as u64)?;
        let mut table = map_table(base, plan, &idx);
        if let Some(tx) = tx {
            let (mapped, pending) = {
                let _readers = crate::mem::GUEST_READERS.read();
                let mapped = mapped_now(&table, base, plan, &idx);
                let pending = (!prepared.is_empty()).then(|| {
                    // SAFETY: staging_block reserves these bytes until the recorded copy.
                    let dst = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
                    ready::copy(&prepared, key, plan, &offs, &mapped, dst)
                });
                (mapped, pending)
            };
            for (&(p, _), m) in offs.iter().zip(&mapped) {
                if !*m {
                    zeroed.push(p as u32);
                    add(FILL_ZEROED_BYTES, plan.packed(p) as u64);
                }
            }
            let mut pending = pending.as_deref().map(|parts| parts.iter().peekable());
            let mut parts = Vec::new();
            let mut table_parts = Vec::new();
            for (k, (&(p, off), &m)) in offs.iter().zip(&mapped).enumerate() {
                if !m || pending.as_mut().is_none_or(|todo| todo.next_if_eq(&&(p, off)).is_some()) {
                    parts.push((p, off, m));
                    if !table.whole && !prepared.is_empty() {
                        table_parts.push(table.parts[k]);
                    }
                }
            }
            if !prepared.is_empty() {
                table.parts = table_parts;
            }
            // Only bytes still going to the demand filler need a host-write ticket.
            let write = (!parts.is_empty()).then(::native::exec::host_writes::begin);
            let regions: Vec<vk::BufferImageCopy> = offs.iter().map(|&(p, off)| plan.region(p, at + off as u64)).collect();
            ex.upload_regions(img, &regions)?;
            if let Some(write) = write {
                let job = FillJob { base, plan: plan.clone(), parts, table, dst: ptr as usize, len, _demand: demand.clone(), _write: write };
                tx.send(job).map_err(|_| "the fill thread is gone".to_string())?;
            }
            bytes += len as u64;
            i = j;
            continue;
        }
        // SAFETY: `len` bytes of the staging ring, the executor's own until the copy recorded
        // below has run.
        let dst = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
        {
            let _readers = crate::mem::GUEST_READERS.read();
            let mapped = mapped_now(&table, base, plan, &idx);
            let todo: Vec<(usize, usize)> = if prepared.is_empty() {
                offs.iter().zip(&mapped).filter(|(_, m)| **m).map(|(o, _)| *o).collect()
            } else {
                ready::copy(&prepared, key, plan, &offs, &mapped, dst)
            };
            let end = todo.iter().map(|&(p, _)| plan.range(p)).map(|(o, l)| o + l).max().unwrap_or(0);
            // SAFETY: guest memory is host memory at the same addresses; only the mapped parts'
            // ranges are read, under the guest-reader lock.
            let src = unsafe { std::slice::from_raw_parts(base as *const u8, end as usize) };
            detile_parts(plan, src, &todo, dst);
            for (&(p, off), m) in offs.iter().zip(&mapped) {
                if !*m {
                    dst[off..off + plan.packed(p) as usize].fill(0);
                    zeroed.push(p as u32);
                    add(FILL_ZEROED_BYTES, plan.packed(p) as u64);
                }
            }
            if let Some(v) = seen.as_mut() {
                for &(p, off) in &offs {
                    v.extend_from_slice(&dst[off..off + plan.packed(p) as usize]);
                }
            }
        }
        let regions: Vec<vk::BufferImageCopy> = offs.iter().map(|&(p, off)| plan.region(p, at + off as u64)).collect();
        ex.upload_regions(img, &regions)?;
        bytes += len as u64;
        i = j;
    }
    if let Some(v) = seen {
        crate::info!("native exec: watch init: {base:#x} {:?}: its first fill from guest memory ({} parts, {} of them not mapped, zeroed): {}", img.desc.format, n, zeroed.len(), super::images::watch_stats(img.desc.format, &v));
    }
    add(FILLS, 1);
    add(FILL_BYTES, bytes);
    add(FILL_US, t0.elapsed().as_micros() as u64);
    add(FILL_ZEROED, zeroed.len() as u64);
    Ok(zeroed)
}

/// A texture for the checking thread: its image's key and generation, its memory and layout, its
/// write tracker's region, the parts its first fill zeroed.
pub struct Job {
    pub key: ImageKey,
    pub generation: u64,
    pub base: u64,
    pub plan: Arc<Plan>,
    pub region: u32,
    pub zeroed: Arc<Vec<u32>>,
}

/// The parts of a texture the checking thread found changed, detiled at their offsets in
/// `bytes` (laid out by `lay_out`), for the executor's next flip.
pub struct Ready {
    pub key: ImageKey,
    pub generation: u64,
    parts: Vec<(usize, usize)>,
    bytes: Vec<u8>,
}

impl Ready {
    /// The parts it copies in.
    pub fn parts_len(&self) -> usize {
        self.parts.len()
    }
}

struct Batch {
    jobs: Vec<Job>,
    forget: Vec<(ImageKey, u64)>,
}

static TX: OnceLock<std::sync::mpsc::SyncSender<Batch>> = OnceLock::new();
static READY: parking_lot::Mutex<Vec<Ready>> = parking_lot::Mutex::new(Vec::new());
/// Detiled bytes waiting in `READY`: past `HELD_MAX` the checking thread leaves the rest of its
/// batch (their marks not taken: a later turn finds them).
static HELD: AtomicU64 = AtomicU64::new(0);
const HELD_MAX: u64 = 256 << 20;

/// Hands the checking thread a batch: the textures to check and those given up since the last
/// (`(key, generation)`, their state dropped). Err (with `forget` back) while it is still on the
/// last one: the caller tries at its next flip.
pub fn send(jobs: Vec<Job>, forget: Vec<(ImageKey, u64)>) -> Result<(), Vec<(ImageKey, u64)>> {
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Batch>(1);
        std::thread::Builder::new().name("native-tex".into()).spawn(move || worker(rx)).expect("the native textures' thread");
        tx
    });
    match tx.try_send(Batch { jobs, forget }) {
        Ok(()) => Ok(()),
        Err(std::sync::mpsc::TrySendError::Full(b) | std::sync::mpsc::TrySendError::Disconnected(b)) => {
            add(BUSY, 1);
            Err(b.forget)
        }
    }
}

/// The checking thread's changed parts so far.
pub fn take_ready() -> Vec<Ready> {
    let v = std::mem::take(&mut *READY.lock());
    HELD.fetch_sub(v.iter().map(|r| r.bytes.len() as u64).sum(), Ordering::Relaxed);
    v
}

/// The checking thread's state of a texture: its generation, its parts' hashes as last copied in
/// (or `NONE`, `UNMAPPED`, `ZEROED`), its checks so far, its memory and layout (the audit).
struct Seen {
    generation: u64,
    hashes: Vec<u64>,
    checks: u64,
    base: u64,
    plan: Arc<Plan>,
    region: u32,
    /// The checking thread's batch that last checked it (`BATCHES`): the audit tells the
    /// textures in use (checked in the last few batches) from the idle ones.
    last: u64,
}

/// The checking thread's batches so far.
static BATCHES: AtomicU64 = AtomicU64::new(0);

/// `DS_NATIVE_TEX_AUDIT=1` (diagnosis, the green floor after a reload; the user, 2026-12-11):
/// each texture's parts hashed once after its first check, so that `native texaudit` can tell
/// every part whose bytes in guest memory differ from what was copied in.
fn audit_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_TEX_AUDIT").ok().as_deref() == Some("1"))
}

/// An audit asked (`native texaudit`): 1 to log, 2 to log and copy the stale parts in.
static AUDIT: AtomicU64 = AtomicU64::new(0);

/// `native texaudit [fix]` (control): at the checking thread's next batch, every texture it
/// knows hashed whole against what was copied in (`audit`).
pub fn request_audit(fix: bool) {
    AUDIT.store(if fix { 2 } else { 1 }, Ordering::Relaxed);
    if !audit_on() {
        crate::info!("native textures: an audit asked without DS_NATIVE_TEX_AUDIT=1: only the parts hashed before are compared");
    }
}

/// The parts of `s` not hashed yet hashed now where mapped (the audit's baseline), after its
/// check: a write found by the check was copied in first.
fn hash_ahead(s: &mut Seen) {
    let n = s.plan.parts();
    let todo: Vec<usize> = (0..n).filter(|&i| s.hashes[i] == NONE).collect();
    if todo.is_empty() {
        return;
    }
    let table = map_table(s.base, &s.plan, &todo);
    let _readers = crate::mem::GUEST_READERS.read();
    let mapped = mapped_now(&table, s.base, &s.plan, &todo);
    let hs = hash_parts(s.base, &s.plan, &todo, &mapped);
    for (k, &i) in todo.iter().enumerate() {
        if hs[k] != UNMAPPED {
            s.hashes[i] = hs[k];
        }
    }
}

/// Every known texture checked as at a flip (its marks taken, what they show copied in), then
/// hashed whole against its hashes as copied in: a part that differs then changed with no mark
/// to show it (a missed update). Logged: the first 40 such textures, whether each is in use
/// (checked in the last 8 batches) and whether the write watch knows its memory, and the totals.
/// With `fix` the stale parts are copied in at the executor's next flip.
fn audit(seen: &mut crate::gpu::fx::Map<ImageKey, Seen>, fix: bool, pages: &mut Vec<u64>) {
    let t0 = std::time::Instant::now();
    let now = BATCHES.load(Ordering::Relaxed);
    let (mut textures, mut parts_n, mut compared, mut not_known, mut logged) = (0u64, 0u64, 0u64, 0u64, 0u64);
    // (Stale textures, parts and MiB: [in use, idle] x [memory known, not known].)
    let mut st = [[(0u64, 0u64, 0u64); 2]; 2];
    let mut pending = 0u64;
    for (k, s) in seen.iter_mut() {
        textures += 1;
        let n = s.plan.parts();
        parts_n += n as u64;
        let j = Job { key: *k, generation: s.generation, base: s.base, plan: s.plan.clone(), region: s.region, zeroed: Arc::new(Vec::new()) };
        if let Some(r) = check(&j, s, pages) {
            pending += r.parts.len() as u64;
            HELD.fetch_add(r.bytes.len() as u64, Ordering::Relaxed);
            READY.lock().push(r);
        }
        pages.clear();
        let known = super::watch::take(s.base, s.plan.size, pages, Some(s.region), 4).is_some();
        if !pages.is_empty() {
            // (Written between the check and this take: left to the next check.)
            super::watch::mark_region(s.region, pages);
        }
        let all: Vec<usize> = (0..n).collect();
        let table = map_table(s.base, &s.plan, &all);
        let readers = crate::mem::GUEST_READERS.read();
        let mapped = mapped_now(&table, s.base, &s.plan, &all);
        let hs = hash_parts(s.base, &s.plan, &all, &mapped);
        let mut up = Vec::new();
        let mut bytes_up = 0u64;
        for i in 0..n {
            let (h, before) = (hs[i], s.hashes[i]);
            if h == UNMAPPED {
                continue;
            }
            if before == NONE || before == UNMAPPED || before == ZEROED {
                not_known += 1;
                continue;
            }
            compared += 1;
            if h != before {
                bytes_up += s.plan.range(i).1;
                up.push(i);
            }
        }
        if up.is_empty() {
            drop(readers);
            continue;
        }
        let in_use = now.saturating_sub(s.last) <= 8;
        let e = &mut st[!in_use as usize][!known as usize];
        e.0 += 1;
        e.1 += up.len() as u64;
        e.2 += bytes_up;
        if logged < 40 && in_use {
            logged += 1;
            crate::info!("native textures: audit: {:#x} {}x{}x{} {:?} ({} levels), in use, its memory {}: {} of its {} parts changed with no mark (the first {:?}; checks {})", k.base, k.width, k.height, k.layers, k.format, k.levels, if known { "watched" } else { "not watched" }, up.len(), n, &up[..up.len().min(6)], s.checks);
        }
        if fix {
            let (parts, len) = lay_out(&s.plan, up.iter().copied());
            let mut bytes = vec![0u8; len];
            let end = up.iter().map(|&i| s.plan.range(i)).map(|(o, l)| o + l).max().unwrap_or(0);
            // SAFETY: as in `first_fill`.
            let src = unsafe { std::slice::from_raw_parts(s.base as *const u8, end as usize) };
            detile_parts(&s.plan, src, &parts, &mut bytes);
            for &i in &up {
                s.hashes[i] = hs[i];
            }
            HELD.fetch_add(bytes.len() as u64, Ordering::Relaxed);
            READY.lock().push(Ready { key: *k, generation: s.generation, parts, bytes });
        }
        drop(readers);
    }
    let f = |e: (u64, u64, u64)| format!("{} textures, {} parts, {:.1} MiB", e.0, e.1, e.2 as f64 / 1048576.0);
    crate::info!("native textures: audit{}: {textures} textures ({parts_n} parts): {compared} parts compared, {not_known} never hashed; {pending} parts written since their last check copied in first; changed with no mark: in use, memory watched: {}; in use, not watched: {}; idle, watched: {}; idle, not watched: {}; {:.0} ms", if fix { " (the stale parts copied in)" } else { "" }, f(st[0][0]), f(st[0][1]), f(st[1][0]), f(st[1][1]), t0.elapsed().as_secs_f64() * 1000.0);
}


fn worker(rx: std::sync::mpsc::Receiver<Batch>) {
    let mut seen: crate::gpu::fx::Map<ImageKey, Seen> = Default::default();
    let mut pages = Vec::new();
    while let Ok(b) = rx.recv() {
        let t0 = std::time::Instant::now();
        for (k, g) in b.forget {
            if seen.get(&k).is_some_and(|s| s.generation == g) {
                seen.remove(&k);
            }
        }
        for j in b.jobs {
            if HELD.load(Ordering::Relaxed) >= HELD_MAX {
                break;
            }
            let n = j.plan.parts();
            let fresh = || {
                let mut hashes = vec![NONE; n];
                for &z in j.zeroed.iter() {
                    if let Some(h) = hashes.get_mut(z as usize) {
                        *h = ZEROED;
                    }
                }
                Seen { generation: j.generation, hashes, checks: 0, base: j.base, plan: j.plan.clone(), region: j.region, last: 0 }
            };
            let s = seen.entry(j.key).or_insert_with(fresh);
            if s.generation != j.generation || s.hashes.len() != n {
                *s = fresh();
            }
            s.last = BATCHES.load(Ordering::Relaxed);
            if let Some(r) = check(&j, s, &mut pages) {
                HELD.fetch_add(r.bytes.len() as u64, Ordering::Relaxed);
                READY.lock().push(r);
            }
            if audit_on() && s.checks == 1 {
                hash_ahead(s);
            }
        }
        let a = AUDIT.swap(0, Ordering::Relaxed);
        if a != 0 {
            audit(&mut seen, a == 2, &mut pages);
        }
        BATCHES.fetch_add(1, Ordering::Relaxed);
        add(WORK_US, t0.elapsed().as_micros() as u64);
    }
}

/// One texture's check: what was written since the last (what others told its region: file
/// reads, mapping changes, the executor's write-backs, others' takes of the write watch; then the
/// write watch's own marks over it, taken now, later writes left to the next check), the parts
/// written hashed, and those whose bytes changed detiled. A part rewritten with the same bytes is
/// left (the title does that often: main counted 16,143 of 16,146 such re-uploads unchanged); a
/// part never hashed is copied in at its first write (its hash kept from then), not hashed ahead.
fn check(j: &Job, s: &mut Seen, pages: &mut Vec<u64>) -> Option<Ready> {
    add(CHECKS, 1);
    s.checks += 1;
    let plan = &*j.plan;
    let (base, size) = (j.base, plan.size);
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    let mut whole = false;
    if let Some(parts) = super::watch::take_dirty(j.region) {
        match parts {
            Some(p) => ranges.extend(p),
            None => whole = true,
        }
    }
    pages.clear();
    let known = super::watch::take(base, size, pages, Some(j.region), 4).is_some();
    ranges.extend(pages.iter().map(|&p| (p, 4096u64)));
    // (Where the write watch cannot tell: every part hashed at every eighth check.)
    if !known {
        add(UNKNOWN, 1);
    }
    let every = !known && s.checks % 8 == 1;
    let n = plan.parts();
    let written = |i: usize| -> bool {
        if whole {
            return true;
        }
        let (o, l) = plan.range(i);
        let (a, e) = (base + o, base + o + l);
        ranges.iter().any(|&(b, m)| b < e && a < b.saturating_add(m))
    };
    let reads: Vec<usize> = (0..n).filter(|&i| every || s.hashes[i] == ZEROED || written(i)).collect();
    if reads.is_empty() {
        return None;
    }
    add(READ_PARTS, reads.len() as u64);
    let table = map_table(base, plan, &reads);
    let readers = crate::mem::GUEST_READERS.read();
    let mapped = mapped_now(&table, base, plan, &reads);
    let hs = hash_parts(base, plan, &reads, &mapped);
    // (A part not mapped now is left as it is; one the first fill zeroed is copied in once
    // mapped; one not hashed before only when written since the first fill read it.)
    let mut up = Vec::new();
    for (k, &i) in reads.iter().enumerate() {
        let (h, before) = (hs[k], s.hashes[i]);
        let changed = h != UNMAPPED
            && match before {
                ZEROED => true,
                NONE => written(i),
                _ => h != before,
            };
        if !(h == UNMAPPED && before == ZEROED) {
            s.hashes[i] = h;
        }
        if changed {
            if before == ZEROED {
                add(ZEROED_IN_BYTES, plan.packed(i));
            }
            up.push(i);
        }
    }
    if up.is_empty() {
        return None;
    }
    let (parts, len) = lay_out(plan, up.iter().copied());
    let mut bytes = vec![0u8; len];
    let end = up.iter().map(|&i| plan.range(i)).map(|(o, l)| o + l).max().unwrap_or(0);
    // SAFETY: as in `first_fill`.
    let src = unsafe { std::slice::from_raw_parts(base as *const u8, end as usize) };
    detile_parts(plan, src, &parts, &mut bytes);
    drop(readers);
    add(CHANGED, up.len() as u64);
    add(AGAIN_BYTES, len as u64);
    Some(Ready { key: j.key, generation: j.generation, parts, bytes })
}

/// A `Ready`'s parts copied into `img` through the staging ring in pieces of at most `PIECE`
/// bytes, after the work recorded so far (the executor's flip).
pub fn apply(ex: &mut Exec, img: &NImage, plan: &Plan, r: &Ready) -> Result<(), String> {
    let t0 = std::time::Instant::now();
    let mut k = 0;
    while k < r.parts.len() {
        let from = r.parts[k].1;
        let mut j = k + 1;
        while j < r.parts.len() && r.parts[j].1 - from + plan.packed(r.parts[j].0) as usize <= PIECE {
            j += 1;
        }
        let to = if j < r.parts.len() { r.parts[j].1 } else { r.bytes.len() };
        let (at, ptr) = ex.staging_block((to - from) as u64)?;
        // SAFETY: the ring's `to - from` bytes, the executor's own until the copy below has run.
        unsafe { std::ptr::copy_nonoverlapping(r.bytes.as_ptr().add(from), ptr, to - from) };
        let regions: Vec<vk::BufferImageCopy> = r.parts[k..j].iter().map(|&(i, off)| plan.region(i, at + (off - from) as u64)).collect();
        ex.upload_regions(img, &regions)?;
        k = j;
    }
    add(APPLIED, 1);
    add(APPLY_US, t0.elapsed().as_micros() as u64);
    Ok(())
}
