//! C2W depth readback (DRAFT-C2W-ROUND2 (b), the PC driver's way): after a pass is published, a row-sampled copy of the
//! native depth image into a host ring, recorded in the recording batch after the pass's own commands (the suffix is
//! unchanged), then one barrier TRANSFER -> ALL_COMMANDS|HOST (F2: the old core's next write to the depth image waits
//! for the copy). The executor reads the ring once the copy's batch completed and keeps a hash, min, max, mean and the
//! non-clear count. A full or lost ring is a row outcome (`readback_ring_full`, `readback_lost`), never a pass refusal
//! (F3: the publish already succeeded).
//!
//! Cost. Nothing runs and nothing is allocated unless a pass was published (`Ring::default()` is empty). The ring is
//! one host buffer of `RING_SLOTS` x `SLOT_BYTES` (8 x 1 MiB = 8 MiB), made on the first readback. A pass uses
//! `rows * width * 4` bytes of its slot: 256 KiB at 1024x1024 (every 16th row), one copy, one fill, one barrier, no wait.
//! A target that would not fit a slot is read every 32nd, 64th ... row (up to 256th) before it is given up.
//! The host reads and hashes the sampled texels on the executor thread when it polls (about 64K texels at 1024x1024).
//! native: not yet checked.
use super::super::super::images::{self, ProvenTarget};
use super::super::{done_seq, Exec, DEVICE_LOST, PENDING};
use ash::vk;
use parking_lot::Mutex;
use std::sync::atomic::Ordering;

/// The row outcome when every ring slot still waits for its batch.
pub(in crate::gpu) const RING_FULL: &str = "readback_ring_full";
/// The row outcome when the copy cannot be recorded, never ran, or its pixels cannot be read.
pub(in crate::gpu) const LOST: &str = "readback_lost";

/// Ring slots (passes whose copy is in flight at once).
pub(in crate::gpu) const RING_SLOTS: usize = 8;
/// Bytes of one ring slot: the header and the sampled rows.
pub(in crate::gpu) const SLOT_BYTES: u64 = 1 << 20;
/// The whole ring: 8 MiB of host memory, made on the first readback.
pub(in crate::gpu) const RING_BYTES: u64 = RING_SLOTS as u64 * SLOT_BYTES;
/// A slot's header: the first word is `MAGIC` once the GPU ran the copy's batch to the fill after the copy.
const HEADER: u64 = 16;
const MAGIC: u32 = 0xd5c2_5a17;
const DATA_BYTES: u64 = SLOT_BYTES - HEADER;
/// The rows read: every `STEP`th, coarser (doubling to `MAX_STEP`) only when a slot could not hold them.
const STEP: u32 = 16;
const MAX_STEP: u32 = 256;
/// The rows kept for the report.
const ROWS_CAP: usize = 256;

/// Which rows of which size a target is read with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Plan {
    pub width: u32,
    pub height: u32,
    pub bytes_per_texel: u32,
    pub step: u32,
    pub rows: u32,
}

impl Plan {
    fn row_bytes(&self) -> u64 {
        self.width as u64 * self.bytes_per_texel as u64
    }

    /// The sampled bytes (the slot's data part).
    pub(in crate::gpu) fn bytes(&self) -> u64 {
        self.rows as u64 * self.row_bytes()
    }
}

/// The plan for a `width` x `height` target of `bytes_per_texel` bytes, or None when even one row at the coarsest step
/// does not fit a slot (or the target is empty). Pure.
pub(in crate::gpu) fn plan(width: u32, height: u32, bytes_per_texel: u32) -> Option<Plan> {
    if width == 0 || height == 0 || bytes_per_texel == 0 {
        return None;
    }
    let row = width as u64 * bytes_per_texel as u64;
    let mut step = STEP;
    loop {
        let rows = height.div_ceil(step);
        if rows as u64 * row <= DATA_BYTES {
            return Some(Plan { width, height, bytes_per_texel, step, rows });
        }
        if step >= MAX_STEP {
            return None;
        }
        step *= 2;
    }
}

/// The bytes of a depth aspect's texel, for the formats this reads (D32 as a float, D16 as a unit integer).
pub(in crate::gpu) fn texel_bytes(f: vk::Format) -> Option<u32> {
    match f {
        vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => Some(4),
        vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => Some(2),
        _ => None,
    }
}

/// What a readback saw of the sampled texels. Depth values: D32 as the float, D16 as v / 65535; a non-finite texel
/// counts in `texels` and the hash only. `nonclear` counts the finite texels that are neither 0.0 nor 1.0 (the two
/// usual clear values), so a draw that wrote exactly 0 or 1 does not show in it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::gpu) struct Stats {
    pub hash: u64,
    pub min: f32,
    pub max: f32,
    pub mean: f64,
    pub nonclear: u32,
    pub texels: u32,
    pub rows: u32,
    pub step: u32,
}

/// The statistics of the sampled bytes `raw` (`bytes_per_texel` 4 or 2, little endian). Pure.
pub(in crate::gpu) fn stats_of(raw: &[u8], bytes_per_texel: u32, rows: u32, step: u32) -> Stats {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in raw {
        hash = (hash ^ *b as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    let (mut min, mut max, mut sum, mut finite, mut nonclear) = (f32::INFINITY, f32::NEG_INFINITY, 0f64, 0u64, 0u32);
    let mut see = |v: f32| {
        if v.is_finite() {
            min = min.min(v);
            max = max.max(v);
            sum += v as f64;
            finite += 1;
            nonclear += (v != 0.0 && v != 1.0) as u32;
        }
    };
    match bytes_per_texel {
        4 => raw.chunks_exact(4).for_each(|c| see(f32::from_le_bytes([c[0], c[1], c[2], c[3]]))),
        _ => raw.chunks_exact(2).for_each(|c| see(u16::from_le_bytes([c[0], c[1]]) as f32 / 65535.0)),
    }
    let texels = (raw.len() / bytes_per_texel.max(1) as usize) as u32;
    let (min, max) = if finite == 0 { (0.0, 0.0) } else { (min, max) };
    Stats { hash, min, max, mean: if finite == 0 { 0.0 } else { sum / finite as f64 }, nonclear, texels, rows, step }
}

impl Stats {
    /// The row's fields: `hash= min= max= mean= nonclear= texels= step=`.
    pub(in crate::gpu) fn detail(&self) -> String {
        format!("hash={:016x} min={:.6} max={:.6} mean={:.6} nonclear={} texels={} step={}", self.hash, self.min, self.max, self.mean, self.nonclear, self.texels, self.step)
    }
}

/// How a readback ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::gpu) enum Outcome {
    Saved(Stats),
    /// `readback_ring_full` or `readback_lost`.
    Failed(&'static str),
}

/// One readback's row: which pass image (in publish order, `serial` counts every attempt) and what came of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::gpu) struct Row {
    pub serial: u64,
    /// The image's base, format (raw), width, height and layers.
    pub key: (u64, i32, u32, u32, u32),
    pub mip: u32,
    pub layer: u32,
    pub outcome: Outcome,
}

static ROWS: Mutex<Vec<Row>> = Mutex::new(Vec::new());

fn push_row(row: Row) {
    let mut rows = ROWS.lock();
    if rows.len() < ROWS_CAP {
        rows.push(row);
    }
}

/// Takes the readback rows finished so far (a window's end, with `Exec::pass_readback_poll` first).
pub(in crate::gpu) fn take_rows() -> Vec<Row> {
    std::mem::take(&mut *ROWS.lock())
}

/// The ring's slot accounting: which slots wait for their copy's batch. Pure, so the full and free cases test without
/// a device.
#[derive(Debug)]
pub(in crate::gpu) struct Accounts<T> {
    slots: [Option<T>; RING_SLOTS],
}

impl<T> Default for Accounts<T> {
    fn default() -> Self {
        Accounts { slots: Default::default() }
    }
}

impl<T> Accounts<T> {
    /// Slots in flight.
    pub(in crate::gpu) fn busy(&self) -> usize {
        self.slots.iter().flatten().count()
    }

    /// The first free slot, or `readback_ring_full`.
    pub(in crate::gpu) fn free_slot(&self) -> Result<usize, &'static str> {
        self.slots.iter().position(Option::is_none).ok_or(RING_FULL)
    }

    /// Takes the free slot `free_slot` named for `p`.
    pub(in crate::gpu) fn claim(&mut self, p: T) -> Result<usize, &'static str> {
        let i = self.free_slot()?;
        self.slots[i] = Some(p);
        Ok(i)
    }

    /// Frees slot `i`, giving back what it held.
    pub(in crate::gpu) fn release(&mut self, i: usize) -> Option<T> {
        self.slots.get_mut(i)?.take()
    }

    fn get(&self, i: usize) -> Option<&T> {
        self.slots.get(i)?.as_ref()
    }
}

/// Whether the batch of a ring entry is still to finish. `slot_seq` is the executor slot's sequence (`PENDING` while
/// its batch waits for submission, 0 while it records or after its reset), `recording_it` that this very batch still
/// records, `done` the completed sequence. A slot whose sequence is 0 and that does not record this batch was reset
/// (the batch completed) or discarded (the marker tells, `Ring::harvest`). Pure.
pub(in crate::gpu) fn batch_finished(slot_seq: u64, pending: u64, recording_it: bool, done: u64) -> bool {
    if slot_seq == pending {
        false
    } else if slot_seq != 0 {
        done >= slot_seq
    } else {
        !recording_it
    }
}

/// A copy in flight.
#[derive(Clone, Copy, Debug)]
struct Pending {
    serial: u64,
    /// The executor slot and batch the copy was recorded in.
    slot: usize,
    batch: u64,
    key: (u64, i32, u32, u32, u32),
    mip: u32,
    layer: u32,
    plan: Plan,
}

struct Buf {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
}

/// The executor's readback state: empty (no memory, no work) until a pass is published.
#[derive(Default)]
pub(in crate::gpu) struct Ring {
    acct: Accounts<Pending>,
    buf: Option<Buf>,
    serial: u64,
}

impl Ring {
    /// Copies in flight; 0 means nothing to poll.
    #[inline]
    pub(in crate::gpu) fn busy(&self) -> usize {
        self.acct.busy()
    }

    fn slot_ptr(&self, i: usize) -> Option<*mut u8> {
        let b = self.buf.as_ref()?;
        // SAFETY: `i < RING_SLOTS` (an accounts index) and the mapping spans `RING_BYTES`.
        Some(unsafe { b.mapped.add(i * SLOT_BYTES as usize) })
    }

    /// Reads slot `i` once its batch finished: the marker says the copy ran; the sampled rows give the statistics.
    fn read(&self, i: usize, p: &Pending) -> Outcome {
        let Some(base) = self.slot_ptr(i) else { return Outcome::Failed(LOST) };
        // SAFETY: the slot lies in the mapping; the batch finished, so the GPU no longer writes it.
        let marker = unsafe { (base as *const u32).read_volatile() };
        if marker != MAGIC {
            return Outcome::Failed(LOST);
        }
        let raw = unsafe { std::slice::from_raw_parts(base.add(HEADER as usize), p.plan.bytes() as usize) };
        Outcome::Saved(stats_of(raw, p.plan.bytes_per_texel, p.plan.rows, p.plan.step))
    }
}

impl Drop for Ring {
    fn drop(&mut self) {
        // A copy still in flight may be reading the buffer: left to the device's teardown.
        if self.acct.busy() != 0 {
            return;
        }
        let (Some(b), Some(c)) = (self.buf.take(), crate::gpu::vk::try_ctx()) else { return };
        unsafe {
            c.device.unmap_memory(b.memory);
            c.device.destroy_buffer(b.buffer, None);
            c.device.free_memory(b.memory, None);
        }
    }
}

impl Exec {
    /// The readback of a published pass's depth image (call after `publish` and `pass_after_publish`): a row-sampled
    /// copy into the host ring, one fill (the copy's marker) and one barrier TRANSFER -> ALL_COMMANDS|HOST, recorded in
    /// the recording batch after the pass's commands. `Err` is a row outcome already noted (`readback_ring_full`,
    /// `readback_lost`), never a pass refusal. The statistics arrive as a `Row` (`take_rows`) once the batch finished.
    pub(in crate::gpu) fn pass_readback(&mut self, target: &ProvenTarget) -> Result<(), &'static str> {
        self.readback.serial += 1;
        let serial = self.readback.serial;
        let k = target.key;
        let key = (k.base, k.format.as_raw(), k.width, k.height, k.layers);
        let r = self.readback_record(serial, key, target);
        if let Err(why) = r {
            push_row(Row { serial, key, mip: target.mip, layer: target.layer, outcome: Outcome::Failed(why) });
        }
        r
    }

    fn readback_record(&mut self, serial: u64, key: (u64, i32, u32, u32, u32), target: &ProvenTarget) -> Result<(), &'static str> {
        self.pass_readback_poll();
        let k = target.key;
        let bpt = texel_bytes(k.format).ok_or(LOST)?;
        if target.mip >= k.levels || target.layer >= k.layers.max(1) || k.ty3d && target.layer != 0 {
            return Err(LOST);
        }
        let (width, height) = (k.width.checked_shr(target.mip).unwrap_or(0).max(1), k.height.checked_shr(target.mip).unwrap_or(0).max(1));
        let plan = plan(width, height, bpt).ok_or(LOST)?;
        self.readback.acct.free_slot()?;
        // The copy goes into the batch recording now, after the pass's own commands: never in a private or deferred
        // recording, never outside a recording slot (its sequence is cleared only after completion or discard).
        let slot = self.slots.get(self.cur).ok_or(LOST)?;
        if !self.recording || self.rendering.is_some() || self.deferred || self.pass_private() || !self.w_batch_open()
            || slot.seq != 0 || slot.reset_pending || super::super::super::shutting_down() || DEVICE_LOST.load(Ordering::Acquire)
        {
            return Err(LOST);
        }
        let image = images::backing_incarnation(target).map_err(|_| LOST)?.image;
        let c = crate::gpu::vk::try_ctx().ok_or(LOST)?;
        if self.readback.buf.is_none() {
            let (buffer, memory, mapped) = c.host_buffer(RING_BYTES, vk::BufferUsageFlags::TRANSFER_DST).map_err(|_| LOST)?;
            self.readback.buf = Some(Buf { buffer, memory, mapped });
        }
        let pending = Pending { serial, slot: self.cur, batch: self.batch_count, key, mip: target.mip, layer: target.layer, plan };
        let i = self.readback.acct.claim(pending)?;
        let (buffer, base) = match (&self.readback.buf, self.readback.slot_ptr(i)) {
            (Some(b), Some(base)) => (b.buffer, base),
            _ => {
                self.readback.acct.release(i);
                return Err(LOST);
            }
        };
        // SAFETY: the slot is free (its last batch was read), so the GPU does not write it now; the header is host
        // memory in the mapping. The commands go into the recording slot's buffer after the suffix's closing barrier.
        unsafe {
            (base as *mut u32).write_volatile(0);
            let offset = i as u64 * SLOT_BYTES;
            let row_bytes = plan.row_bytes();
            let regions: Vec<vk::BufferImageCopy> = (0..plan.rows)
                .map(|r| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(offset + HEADER + r as u64 * row_bytes)
                        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::DEPTH, mip_level: target.mip, base_array_layer: target.layer, layer_count: 1 })
                        .image_offset(vk::Offset3D { x: 0, y: (r * plan.step) as i32, z: 0 })
                        .image_extent(vk::Extent3D { width, height: 1, depth: 1 })
                })
                .collect();
            let cmd = self.cmd();
            c.device.cmd_copy_image_to_buffer(cmd, image, vk::ImageLayout::GENERAL, buffer, &regions);
            // The marker: it lands once the batch ran this far (the batch's completion makes it, and the rows, readable).
            c.device.cmd_fill_buffer(cmd, buffer, offset, 4, MAGIC);
            // F2: the copy's reads finish before the old core's next write to the image (execution dependency to all
            // commands), and its writes are visible to the host.
            let to_host = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
            c.device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[to_host], &[], &[]);
        }
        Ok(())
    }

    /// Reads the copies whose batch finished into rows (`take_rows`) and frees their ring slots. A no-op, one load,
    /// with none in flight. Called by `pass_readback`, `submit_for` and a window's end.
    pub(in crate::gpu) fn pass_readback_poll(&mut self) {
        if self.readback.busy() == 0 {
            return;
        }
        let done = done_seq();
        for i in 0..RING_SLOTS {
            let Some(&p) = self.readback.acct.get(i) else { continue };
            let slot_seq = self.slots.get(p.slot).map_or(0, |s| s.seq);
            let recording_it = self.recording && self.cur == p.slot && self.batch_count == p.batch;
            if !batch_finished(slot_seq, PENDING, recording_it, done) {
                continue;
            }
            let outcome = self.readback.read(i, &p);
            self.readback.acct.release(i);
            push_row(Row { serial: p.serial, key: p.key, mip: p.mip, layer: p.layer, outcome });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_at_1024_is_256_kib() {
        let p = plan(1024, 1024, 4).unwrap();
        assert_eq!((p.step, p.rows, p.bytes()), (16, 64, 256 * 1024));
        // Rounds up: 1080 rows read at 0, 16 ... 1072.
        assert_eq!(plan(1920, 1080, 4).unwrap().rows, 68);
        assert_eq!(plan(1920, 1080, 4).unwrap().bytes(), 68 * 1920 * 4);
        assert_eq!(plan(1024, 1024, 2).unwrap().bytes(), 128 * 1024);
    }

    #[test]
    fn plan_coarsens_when_a_slot_is_short_and_gives_up_past_the_coarsest() {
        // 4096 x 4096 float: 256 rows x 16 KiB = 4 MiB > a slot; step 32 -> 128 rows = 2 MiB; step 64 -> 1 MiB, still over by the
        // header; step 128 -> 32 rows = 512 KiB fits.
        let p = plan(4096, 4096, 4).unwrap();
        assert_eq!((p.step, p.rows), (128, 32));
        assert!(p.bytes() <= DATA_BYTES);
        // One row alone over a slot: given up.
        assert_eq!(plan(300_000, 64, 4), None);
        assert_eq!(plan(0, 64, 4), None);
        assert_eq!(plan(64, 0, 4), None);
        // Fits a slot at every size the ring is meant for.
        for (w, h) in [(256, 256), (1280, 720), (2048, 2048)] {
            assert!(plan(w, h, 4).unwrap().bytes() <= DATA_BYTES, "{w}x{h}");
        }
    }

    #[test]
    fn ring_size_is_bounded_and_stated() {
        assert_eq!(RING_BYTES, 8 * 1024 * 1024);
        assert_eq!(RING_SLOTS as u64 * SLOT_BYTES, RING_BYTES);
    }

    #[test]
    fn accounts_full_free_and_reuse() {
        let mut a: Accounts<u32> = Accounts::default();
        assert_eq!(a.busy(), 0);
        for n in 0..RING_SLOTS {
            assert_eq!(a.claim(n as u32), Ok(n));
        }
        assert_eq!(a.busy(), RING_SLOTS);
        assert_eq!(a.free_slot(), Err(RING_FULL));
        assert_eq!(a.claim(99), Err("readback_ring_full"));
        // Freeing slot 3 makes it the one the next copy takes; the rest stay in flight.
        assert_eq!(a.release(3), Some(3));
        assert_eq!(a.release(3), None);
        assert_eq!(a.busy(), RING_SLOTS - 1);
        assert_eq!(a.claim(100), Ok(3));
        assert_eq!(a.get(3), Some(&100));
        assert_eq!(a.release(RING_SLOTS), None);
    }

    #[test]
    fn outcome_names_are_row_outcomes_not_pass_refusals() {
        assert_eq!(RING_FULL, "readback_ring_full");
        assert_eq!(LOST, "readback_lost");
        let src = include_str!("open_pass.rs");
        let code = src.split("#[cfg(test)]").next().unwrap();
        // The pass's refusal names do not carry them (F3).
        assert!(!code.contains("readback_ring_full") && !code.contains("readback_lost"));
    }

    #[test]
    fn batch_finished_by_slot_state() {
        let pending = u64::MAX;
        // Waiting for submission: not finished.
        assert!(!batch_finished(pending, pending, false, 100));
        // Submitted as sequence 7: finished when 7 is done.
        assert!(!batch_finished(7, pending, false, 6));
        assert!(batch_finished(7, pending, false, 7));
        // Sequence 0: still recording this batch, or reset/discarded after it.
        assert!(!batch_finished(0, pending, true, 100));
        assert!(batch_finished(0, pending, false, 0));
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    #[test]
    fn stats_of_float_texels() {
        let raw = f32_bytes(&[0.0, 1.0, 0.25, 0.75, f32::NAN]);
        let s = stats_of(&raw, 4, 1, 16);
        assert_eq!((s.min, s.max, s.nonclear, s.texels), (0.0, 1.0, 2, 5));
        assert!((s.mean - 0.5).abs() < 1e-9);
        // The hash is over the bytes: one changed texel changes it, the same bytes give the same one.
        assert_eq!(stats_of(&raw, 4, 1, 16).hash, s.hash);
        let mut other = raw.clone();
        other[8] ^= 1;
        assert_ne!(stats_of(&other, 4, 1, 16).hash, s.hash);
        // All clear: nothing non-clear.
        let clear = stats_of(&f32_bytes(&[1.0; 8]), 4, 1, 16);
        assert_eq!((clear.nonclear, clear.min, clear.max), (0, 1.0, 1.0));
        // Empty: zeros, no division.
        let none = stats_of(&[], 4, 0, 16);
        assert_eq!((none.texels, none.mean, none.min, none.max), (0, 0.0, 0.0, 0.0));
    }

    #[test]
    fn stats_of_d16_texels() {
        let raw: Vec<u8> = [0u16, 65535, 32768].iter().flat_map(|x| x.to_le_bytes()).collect();
        let s = stats_of(&raw, 2, 1, 16);
        assert_eq!((s.texels, s.nonclear), (3, 1));
        assert_eq!((s.min, s.max), (0.0, 1.0));
    }

    #[test]
    fn texel_bytes_by_format() {
        assert_eq!(texel_bytes(vk::Format::D32_SFLOAT), Some(4));
        assert_eq!(texel_bytes(vk::Format::D32_SFLOAT_S8_UINT), Some(4));
        assert_eq!(texel_bytes(vk::Format::D16_UNORM), Some(2));
        assert_eq!(texel_bytes(vk::Format::D24_UNORM_S8_UINT), None);
        assert_eq!(texel_bytes(vk::Format::R8G8B8A8_UNORM), None);
    }

    /// Off mode: a fresh ring holds nothing, polls nothing and has no buffer (so no memory, no device calls).
    #[test]
    fn off_mode_ring_is_empty() {
        let r = Ring::default();
        assert_eq!(r.busy(), 0);
        assert!(r.buf.is_none());
        assert_eq!(r.serial, 0);
        // Dropping it touches no device.
        drop(r);
    }

    #[test]
    fn detail_lists_the_row_fields() {
        let s = stats_of(&f32_bytes(&[0.5]), 4, 1, 16);
        let d = s.detail();
        for f in ["hash=", "min=0.500000", "max=0.500000", "mean=0.500000", "nonclear=1", "texels=1", "step=16"] {
            assert!(d.contains(f), "{d}");
        }
    }
}
