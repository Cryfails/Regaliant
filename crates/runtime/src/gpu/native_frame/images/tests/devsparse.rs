//! Device tests of the sparse residency path (piece prtb8late): they make real images on the real device and read them back. Each needs a device and is
//! `#[ignore]`d like the other device tests (`cargo test ... devsparse -- --ignored --test-threads=1`, small, no game boot).
//!
//! What they prove, on the device the machine has:
//! - `remap.rs` (`sparse_remap`): the units a game map made resident get the texels read again from the arena, copied into the real sparse image; the units a
//!   game unmap made non-resident read as zero (`residencyNonResidentStrict`); the other layers keep their texels (must change nothing).
//! - the late unmap: an image fully resident when made (its span lies in a PRT aperture, no byte non-resident) is followed by the feed (route B) or by the
//!   dense route's events (route C, the named fallback of a store with no binder) when the game unmaps it later.
//! - the evict gating (`sparse_unbind_pending`): a retired sparse image is held until the real bind timeline has passed the value its unbinds were queued at.
//! - the metadata aspect (piece prtb9join): a real `vkQueueBindSparse` with `VK_SPARSE_MEMORY_BIND_METADATA_BIT` for a depth image whose device reports a metadata
//!   aspect (skipped by name when it reports none), then a real use of the image.
//! - a volume (piece prtb9join): the masked upload (`upload_layers_masked`) into 3D units the game maps later, read back from the real image.
//!
//! The made-up device reports are the pure tests' (`late.rs`, `join.rs`); here the report is the machine's own.

use super::join::BASE;
use super::msaasparse::{ms_bytes, tight_planes};
use super::*;
use crate::gpu::native_frame::images::msaaimg;
use crate::gpu::native_frame::detile::SurfaceDesc;
use crate::gpu::native_frame::images::sparse::bind::BindSink;
use crate::gpu::native_frame::images::sparse::feed::{KernelLog, MapLog, SparseLane};
use crate::gpu::native_frame::images::sparse::host::{HostBinder, LaneBinder, PendingMaps, SharedBinder, StoreBinder};
use crate::gpu::native_frame::images::sparse::{MapEvent, Part, SparseId};
use crate::gpu::native_frame::issue::arena::Written;
use crate::gpu::native_frame::issue::barrier::VkRecorder;
use crate::gpu::native_frame::issue::seam::{Hole, HoleSink, Recorder};
use crate::gpu::native_frame::submit::{self, Spine};
use parking_lot::Mutex;
use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// The spine's bind queue and the newest value it handed out (a test waits for it on the real timeline).
struct Track {
    spine: Arc<Spine>,
    last: Arc<AtomicU64>,
}

impl BindSink for Track {
    fn queue_bind(&self, op: crate::gpu::native_frame::submit::binds::ImageBindOp) -> Result<u64, &'static str> {
        let v = BindSink::queue_bind(&self.spine, op)?;
        self.last.fetch_max(v, Ordering::SeqCst);
        Ok(v)
    }
    fn submit_binds(&self) -> Result<(), &'static str> {
        BindSink::submit_binds(&self.spine)
    }
    fn bind_done(&self) -> u64 {
        BindSink::bind_done(&self.spine)
    }
    fn grow(&self, t: u32, c: u32, b: u64) -> bool {
        BindSink::grow(&self.spine, t, c, b)
    }
}

/// Guest memory of one run whose unmapped spans, aperture and bytes the test moves between steps.
struct DevArena {
    base: u64,
    bytes: Mutex<Vec<u8>>,
    nonres: Mutex<Vec<(u64, u64)>>,
    aperture: (u64, u64),
}

impl Arena for DevArena {
    fn locate(&self, _r: GuestRange) -> Result<BufRef, &'static str> {
        Err("arena_gap")
    }
    fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        let b = self.bytes.lock();
        let off = r.base.checked_sub(self.base).ok_or("arena_gap")? as usize;
        out.copy_from_slice(b.get(off..off + out.len()).ok_or("arena_gap")?);
        Ok(())
    }
    // A texture's unmapped bytes read as zero (the live arena's `read_texture`).
    fn read_texture(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        self.read(r, out)?;
        for (a, b) in self.non_resident_spans(r) {
            out[(a - r.base) as usize..(b - r.base) as usize].fill(0);
        }
        Ok(())
    }
    fn save_hole(&self, _r: GuestRange) -> Option<&str> {
        None
    }
    fn non_resident(&self, r: GuestRange) -> bool {
        !self.non_resident_spans(r).is_empty()
    }
    fn non_resident_spans(&self, r: GuestRange) -> Vec<(u64, u64)> {
        sparse::feed::live_non_resident_spans(r, &[self.aperture, (0, 0), (0, 0)], &|lo, hi| {
            self.nonres.lock().iter().filter(|s| s.0 < hi && lo < s.1).map(|s| (s.0.max(lo), s.1.min(hi))).collect()
        })
    }
    fn prt_region(&self, r: GuestRange) -> bool {
        sparse::feed::in_prt_aperture(r, &[self.aperture, (0, 0), (0, 0)])
    }
}

#[derive(Default)]
struct Holes(Vec<Hole>);

impl HoleSink for Holes {
    fn hole(&mut self, h: Hole) {
        self.0.push(h);
    }
}

/// The game's map log: a generation the test moves and the ranges it changed.
struct GameLog {
    gen_now: Cell<u64>,
    events: RefCell<Vec<MapEvent>>,
}

impl MapLog for GameLog {
    fn generation(&self) -> u64 {
        self.gen_now.get()
    }
    fn changes_since(&self, generation: u64) -> Option<(u64, Vec<MapEvent>)> {
        Some((self.gen_now.get(), self.events.borrow().iter().filter(|e| e.map_gen > generation).copied().collect()))
    }
}

/// The bytes of layer `layer` of the image: the tiled slice of the layout with a pattern of (mip, layer, `salt`).
fn slice_bytes(layout: &NativeLayout, layer: u32, salt: u32) -> Vec<u8> {
    super::tiled_slice(layout, layer.wrapping_add(salt.wrapping_mul(7))).0
}

/// What the image must hold at (mip, layer): the detiled rows the upload path stages for the arena's bytes (the same path the creation uses).
fn expected(layout: &NativeLayout, layers: u32, bytes: &[u8]) -> BTreeMap<(u32, u32), Vec<u8>> {
    let run = crate::gpu::native_frame::issue::seam::fakes::OneRun { base: BASE, bytes: bytes.to_vec(), save_holes: Vec::new() };
    let (mut names, mut staging, mut regions) = (BTreeSet::new(), Vec::new(), Vec::new());
    upload_layers_from(0, BASE, layers, layout, None, &run, &mut names, &mut staging, &mut regions);
    assert!(names.is_empty(), "{names:?}");
    let elem = 1usize << layout.elem_log2;
    regions.iter().map(|r| ((r.mip, r.layer), staging[r.buffer_offset as usize..r.buffer_offset as usize + r.width as usize * r.height as usize * elem].to_vec())).collect()
}

struct Shape {
    w: u32,
    h: u32,
    levels: u32,
    layers: u32,
}

/// The made image and everything around it: the store, the arena, the lane, the pending changes, the recorder and the spine's bind timeline.
struct Rig {
    s: NativeImages,
    arena: Arc<DevArena>,
    layout: NativeLayout,
    shape: Shape,
    /// 1 for an image of array layers; a volume's depth in slices (`shape.layers` is then 1).
    depth: u32,
    lane: Arc<SparseLane>,
    pending: Arc<PendingMaps>,
    rec: VkRecorder,
    spine: Arc<Spine>,
    last: Arc<AtomicU64>,
    log: GameLog,
    salt: u32,
    /// Samples per pixel of the image (1, or a multisampled image's count: `Rig::msaa`).
    samples: u32,
}

impl Rig {
    /// A store over the machine's device with the sparse binder attached (`sparse` true) or no binder (route C); the image fully resident, in an aperture.
    fn new(shape: Shape, sparse: bool) -> Rig {
        crate::gpu::vk::init().unwrap();
        let layout = NativeLayout::for_game(&SurfaceDesc { sw_mode: 9, format: 56, width: shape.w, height: shape.h, levels: shape.levels, slices: shape.layers, linear_pitch: None }).unwrap();
        let mut bytes = Vec::new();
        for l in 0..shape.layers {
            bytes.extend_from_slice(&slice_bytes(&layout, l, 0));
        }
        Rig::assemble(shape, layout, bytes, 1, sparse)
    }

    /// A store as [`Rig::new`] over a volume of `w` x `h` x `d` RGBA8 texels (the thick 64 KiB S layout), every texel a pattern of its position.
    fn volume(w: u32, h: u32, d: u32, sparse: bool) -> Rig {
        crate::gpu::vk::init().unwrap();
        let layout = NativeLayout::for_game_3d(&SurfaceDesc { sw_mode: 9, format: 56, width: w, height: h, levels: 1, slices: d, linear_pitch: None }).unwrap();
        let bytes = volume_bytes(&layout, w, h, 0..d, 0, vec![0u8; layout.slice_size as usize]);
        Rig::assemble(Shape { w, h, levels: 1, layers: 1 }, layout, bytes, d, sparse)
    }

    fn assemble(shape: Shape, layout: NativeLayout, bytes: Vec<u8>, depth: u32, sparse: bool) -> Rig {
        Self::assemble_at(BASE, shape, layout, bytes, depth, sparse)
    }

    fn assemble_at(base: u64, shape: Shape, layout: NativeLayout, bytes: Vec<u8>, depth: u32, sparse: bool) -> Rig {
        let ss = layout.slice_size;
        let total = ss * u64::from(shape.layers);
        let arena = Arc::new(DevArena { base, bytes: Mutex::new(bytes), nonres: Mutex::new(Vec::new()), aperture: (base - 0x1_0000, base + total + 0x1_0000) });
        let spine = submit::global().unwrap();
        let last = Arc::new(AtomicU64::new(0));
        let lane = Arc::new(SparseLane::new());
        let pending = Arc::new(PendingMaps::default());
        let host: Option<SharedBinder> = sparse.then(|| Arc::new(Mutex::new(HostBinder::new(Track { spine: spine.clone(), last: last.clone() }))) as SharedBinder);
        if let Some(h) = &host {
            lane.set_binder(Box::new(LaneBinder(h.clone())));
        }
        let mut s = NativeImages::new();
        s.attach_sparse(host, lane.clone(), pending.clone());
        let rec = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
        let gen_made = KernelLog.generation();
        let log = GameLog { gen_now: Cell::new(gen_made), events: RefCell::new(Vec::new()) };
        Rig { s, arena, layout, shape, depth, lane, pending, rec, spine, last, log, salt: 0, samples: 1 }
    }

    /// A store as [`Rig::new`] over a multisampled RGBA8 image of `frags` samples (mode 27, one level, `layers` layers), every plane a pattern of its place.
    fn msaa(w: u32, h: u32, layers: u32, frags: u32, sparse: bool) -> Rig {
        crate::gpu::vk::init().unwrap();
        let layout = NativeLayout::for_game_msaa(&SurfaceDesc { sw_mode: 27, format: 56, width: w, height: h, levels: 1, slices: layers, linear_pitch: None }, frags).unwrap();
        let bytes = ms_bytes(&layout, layers, 0);
        let mut r = Rig::assemble(Shape { w, h, levels: 1, layers }, layout, bytes, 1, sparse);
        r.samples = frags;
        r
    }

    fn plan(&self) -> Plan {
        Plan {
            base: self.arena.base,
            format: vk::Format::R8G8B8A8_UNORM,
            width: self.shape.w,
            height: self.shape.h,
            levels: self.shape.levels,
            layers: self.shape.layers,
            sw_mode: self.layout.sw,
            cube: false,
            volume: self.depth > 1,
            depth: self.depth,
            made: Made::Texture,
            layout: Ok(self.layout.clone()),
            slice_extent: None,
            start_hole: None,
            stencil_hole: false,
            depth_layout: None,
            stencil_plane: None,
            view: None,
            dcc_saved: false,
            dcc_clear: None,
            skip_layers: 0,
            samples: self.samples,
            locations: false,
        }
    }

    /// Makes the image as the store's creation does, and puts it in the store.
    fn make(&mut self) {
        self.try_make().expect("the image is made");
    }

    /// [`Rig::make`], or the name the image is refused by (a sample count the device does not list).
    fn try_make(&mut self) -> Result<(), &'static str> {
        let p = self.plan();
        let mut holes = Holes::default();
        let (e, _cleared, _, _) = self.s.build(&mut Io { arena: &*self.arena, rec: &mut self.rec, holes: &mut holes }, &p, true)?;
        assert!(holes.0.is_empty(), "no hole: {:?}", holes.0.iter().map(|h| h.name.clone()).collect::<Vec<_>>());
        self.s.surf_insert(BASE, e);
        Ok(())
    }

    /// Reads back the planes of every layer of a multisampled image through the engine's own load kernel (`msaa_image_load`): the work recorded so far runs
    /// first. One tight `frags` x `w` x `h` plane set a layer, sample major.
    fn read_planes(&mut self) -> Vec<Vec<u8>> {
        let c = ctx();
        let ms = self.layout.msaa.as_deref().expect("a multisampled layout").clone();
        let (image, aspect) = self.s.active.surfaces.get(&BASE).map(|e| (e.image, e.aspect)).expect("the image is in the store");
        let view = self.s.msaa_storage_view(BASE).expect("the storage view");
        let stride = msaaimg::plane_stride(ms.width, ms.height, ms.elem_log2);
        let per = stride * u64::from(ms.frags);
        let total = per * u64::from(self.shape.layers);
        let (buf, _mem, ptr) = c.host_buffer(total + 16, vk::BufferUsageFlags::STORAGE_BUFFER).unwrap();
        unsafe { std::ptr::write_bytes(ptr, 0xA5, total as usize) };
        let addr = c.buffer_address(buf);
        self.rec.image_use(image, aspect, Use::Write);
        let jobs: Vec<msaaimg::Job> = (0..self.shape.layers).map(|l| msaaimg::Job { view, addr: addr + u64::from(l) * per, width: ms.width, height: ms.height, frags: ms.frags, elem_log2: ms.elem_log2, layer: l, stride }).collect();
        msaaimg::record(self.rec.cmd(), &jobs, true).unwrap();
        self.rec.submit_wait().unwrap();
        let plane = (ms.width * ms.height) as usize * (1usize << ms.elem_log2);
        (0..self.shape.layers as usize)
            .map(|l| (0..ms.frags as usize).flat_map(|s| unsafe { std::slice::from_raw_parts(ptr.add(l * per as usize + s * stride as usize), plane) }.to_vec()).collect())
            .collect()
    }

    /// The planes every layer must hold when the guest bytes are `bytes`: the layout's own detile; a layer in `zero` reads zero.
    fn want_planes(&self, bytes: &[u8], zero: &[u32]) -> Vec<Vec<u8>> {
        let ms = self.layout.msaa.as_deref().unwrap();
        (0..self.shape.layers).map(|l| if zero.contains(&l) { vec![0u8; ms.frags as usize * (ms.width * ms.height) as usize * (1usize << ms.elem_log2)] } else { tight_planes(ms, bytes, l, self.layout.slice_size) }).collect()
    }

    /// The game streams new texels into layer `layer` of a multisampled image before it maps it; the arena's bytes after.
    fn restream_msaa(&mut self, layer: u32) -> Vec<u8> {
        self.salt += 1;
        let new = ms_bytes(&self.layout, self.shape.layers, 40 + self.salt as u8);
        let ss = self.layout.slice_size as usize;
        self.arena.bytes.lock()[layer as usize * ss..(layer as usize + 1) * ss].copy_from_slice(&new[layer as usize * ss..(layer as usize + 1) * ss]);
        self.arena.bytes.lock().clone()
    }

    /// The bind timeline has executed every bind queued so far (the open batch is submitted first).
    fn settle(&self) {
        self.spine.submit_binds().unwrap();
        let want = self.last.load(Ordering::SeqCst);
        let t = Instant::now();
        while self.spine.bind_done() < want {
            assert!(t.elapsed() < Duration::from_secs(20), "the bind timeline stopped at {} short of {want}", self.spine.bind_done());
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    /// The game maps or unmaps `range`: the arena's unmapped spans become `nonres`, the kernel's log moves, and the engine does what a game submission and the
    /// next texture fetch do (`LiveShared::sparse_submission`, `NativeImages::<NoDiag>::map_work`).
    fn game_changes(&mut self, nonres: Vec<(u64, u64)>, range: (u64, u64)) {
        let holes = self.apply_game_change(nonres, range);
        assert!(holes.0.is_empty(), "no hole: {:?}", holes.0.iter().map(|h| h.name.clone()).collect::<Vec<_>>());
    }

    fn apply_game_change(&mut self, nonres: Vec<(u64, u64)>, range: (u64, u64)) -> Holes {
        *self.arena.nonres.lock() = nonres;
        let g = self.log.gen_now.get() + 1;
        self.log.gen_now.set(g);
        self.log.events.borrow_mut().push(MapEvent { map_gen: g, start: range.0, end: range.1 });
        let arena = self.arena.clone();
        if let Some((out, _notes)) = self.lane.submission(&self.log, true, &[], &|r| arena.non_resident_spans(r)) {
            self.pending.push(out.events, out.changes);
        }
        let mut holes = Holes::default();
        self.s.apply_map_work(&mut Io { arena: &*self.arena, rec: &mut self.rec, holes: &mut holes }).expect("the map work is recorded");
        holes
    }

    /// Reads back every (mip, layer) of the image: the work recorded so far runs first, then the copies out.
    fn read_back(&mut self) -> BTreeMap<(u32, u32), Vec<u8>> {
        let c = ctx();
        let elem = 1usize << self.layout.elem_log2;
        let (image, aspect) = self.s.active.surfaces.get(&BASE).map(|e| (e.image, e.aspect)).expect("the image is in the store");
        let mut at: Vec<((u32, u32), usize, usize)> = Vec::new();
        let mut total = 0usize;
        for layer in 0..self.shape.layers {
            for (mip, m) in self.layout.mips.iter().enumerate() {
                let len = m.texel_w as usize * m.texel_h as usize * elem;
                at.push(((mip as u32, layer), total, len));
                total += len.next_multiple_of(16);
            }
        }
        let (buf, _mem, ptr) = c.host_buffer(total as u64 + 16, vk::BufferUsageFlags::TRANSFER_DST).unwrap();
        self.rec.image_use(image, aspect, Use::TransferSrc);
        let copies: Vec<vk::BufferImageCopy> = at
            .iter()
            .map(|&((mip, layer), off, _)| {
                let m = &self.layout.mips[mip as usize];
                vk::BufferImageCopy::default()
                    .buffer_offset(off as u64)
                    .image_subresource(vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: mip, base_array_layer: layer, layer_count: 1 })
                    .image_extent(vk::Extent3D { width: m.texel_w, height: m.texel_h, depth: 1 })
            })
            .collect();
        unsafe { c.device.cmd_copy_image_to_buffer(self.rec.cmd(), image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &copies) };
        self.rec.submit_wait().unwrap();
        at.into_iter().map(|(k, off, len)| (k, unsafe { std::slice::from_raw_parts(ptr.add(off), len) }.to_vec())).collect()
    }

    /// The bytes the arena holds for layer `layer` replaced by another pattern (a game that streamed new texels in before it mapped them).
    fn restream(&mut self, layer: u32) -> Vec<u8> {
        self.salt += 1;
        let new = slice_bytes(&self.layout, layer, self.salt);
        let ss = self.layout.slice_size as usize;
        self.arena.bytes.lock()[layer as usize * ss..(layer as usize + 1) * ss].copy_from_slice(&new);
        self.arena.bytes.lock().clone()
    }

    /// Reads back the whole volume (tightly packed x, y, z): the work recorded so far runs first, then one copy out.
    fn read_back_volume(&mut self) -> Vec<u8> {
        let c = ctx();
        let (image, aspect) = self.s.active.surfaces.get(&BASE).map(|e| (e.image, e.aspect)).expect("the image is in the store");
        let len = self.shape.w as usize * self.shape.h as usize * self.depth as usize * 4;
        let (buf, _mem, ptr) = c.host_buffer(len as u64 + 16, vk::BufferUsageFlags::TRANSFER_DST).unwrap();
        self.rec.image_use(image, aspect, Use::TransferSrc);
        let copy = vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 })
            .image_extent(vk::Extent3D { width: self.shape.w, height: self.shape.h, depth: self.depth });
        unsafe { c.device.cmd_copy_image_to_buffer(self.rec.cmd(), image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &[copy]) };
        self.rec.submit_wait().unwrap();
        unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec()
    }

    /// The game streams new texels into the slices `z` of the volume before it maps them; the arena's bytes after.
    fn restream_volume(&mut self, z: std::ops::Range<u32>, salt: u32) -> Vec<u8> {
        let old = self.arena.bytes.lock().clone();
        let new = volume_bytes(&self.layout, self.shape.w, self.shape.h, z, salt, old);
        *self.arena.bytes.lock() = new.clone();
        new
    }

    fn layer_span(&self, layer: u32) -> (u64, u64) {
        let ss = self.layout.slice_size;
        (self.arena.base + u64::from(layer) * ss, self.arena.base + u64::from(layer + 1) * ss)
    }

    fn arena_bytes(&self) -> Vec<u8> {
        self.arena.bytes.lock().clone()
    }

    /// Retires the image as the store's reaper does and destroys it once the real timeline has passed its unbinds.
    fn end(mut self) {
        let c = ctx();
        if let Some(mut e) = self.s.active.surfaces.remove(&self.arena.base) {
            self.s.sparse_unfollow(&e);
            for (_, v) in e.views.drain() {
                unsafe { bindless::destroy_view(&c.device, v) };
            }
            self.s.sparse_release_of(e.image, e.sparse);
            self.settle();
            assert!(!self.s.sparse_unbind_pending(e.image));
            unsafe {
                c.wait_idle();
                bindless::destroy_owned_image(&c.device, e.image);
            }
            if e.sparse.is_none() {
                self.s.active.placer.release_on(c, e.image);
            }
        }
    }
}

/// `bytes` (a volume's thick layout, `w` x `h`) with the texels of the slices `z` set to a pattern of (x, y, z, `salt`).
fn volume_bytes(layout: &NativeLayout, w: u32, h: u32, z: std::ops::Range<u32>, salt: u32, mut bytes: Vec<u8>) -> Vec<u8> {
    for z in z {
        for y in 0..h {
            for x in 0..w {
                let o = layout.offset_3d(x, y, z) as usize;
                let v = (x * 7 + y * 13 + z * 29 + salt * 101) | 0x0100_0001;
                bytes[o..o + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
    }
    bytes
}

/// The texels (tightly packed x, y, z) a volume holds when the guest bytes are `bytes`: the detile the upload path does.
fn volume_expected(layout: &NativeLayout, w: u32, h: u32, d: u32, bytes: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; w as usize * h as usize * d as usize * 4];
    layout.detile_volume_into(bytes, &mut out);
    out
}

fn zeros(v: &[u8]) -> bool {
    v.iter().all(|b| *b == 0)
}

/// `got` equals `want` for every level of the layers `layers`; for the layers `zero` every level reads zero.
fn check(got: &BTreeMap<(u32, u32), Vec<u8>>, want: &BTreeMap<(u32, u32), Vec<u8>>, zero: &[u32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (&(mip, layer), g) in got {
        if zero.contains(&layer) {
            assert!(zeros(g), "{what}: mip {mip} layer {layer} must read zero");
        } else {
            assert!(g == &want[&(mip, layer)], "{what}: mip {mip} layer {layer} differs from the arena's texels at byte {:?}", g.iter().zip(&want[&(mip, layer)]).position(|(a, b)| a != b));
        }
    }
}

fn offered() -> bool {
    crate::gpu::vk::init().unwrap();
    let c = ctx();
    let ok = c.sparse.usable() && c.sparse.image2d;
    if !ok {
        eprintln!("this device offers no usable sparse 2D residency ({:?}): route B has no device test here; route C's runs", c.sparse);
    }
    ok
}

/// Two images with blocks and a mip tail each (an image smaller than one block is wholly in its tail: `the_device_gives_the_sparse_facts_of_the_images_the_store_makes`).
const SHAPES: [Shape; 2] = [Shape { w: 512, h: 256, levels: 4, layers: 2 }, Shape { w: 1024, h: 512, levels: 6, layers: 3 }];

#[test]
fn depthslice5_sparse_remap_uses_the_proved_depth_and_refuses_a_mismatch() {
    if crate::mem::test_state::isolated(concat!(module_path!(), "::depthslice5_sparse_remap_uses_the_proved_depth_and_refuses_a_mismatch")) {
        depth_map_copy(true);
    }
}

#[test]
fn depthslice5_dense_fallback_uses_the_proved_depth_and_refuses_a_mismatch() {
    if crate::mem::test_state::isolated(concat!(module_path!(), "::depthslice5_dense_fallback_uses_the_proved_depth_and_refuses_a_mismatch")) {
        depth_map_copy(false);
    }
}

fn depth_map_copy(sparse: bool) {
    use crate::hle::kernel::memory::depth_test_mapping as mapping;
    let _one = crate::mem::test_state::DEVICE.lock();
    if sparse && !offered() {
        return;
    }
    crate::gpu::vk::init().unwrap();
    crate::mem::reserve_guest_range().unwrap();
    let base = crate::mem::MMAP_BASE;
    let (w, h, layers) = (256, 256, 2);
    let t = TargetSpec {
        base, width: w, height: h, layers, slice: 0, slice_count: layers,
        format: vk::Format::D32_SFLOAT, sw_mode: 24, compressed: false,
        stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact,
    };
    let desc = target_desc(&t, true).unwrap();
    let layout = NativeLayout::for_game(&desc).unwrap();
    let slice = layout.slice_size;
    for layer in 0..layers {
        mapping::map(base + u64::from(layer) * slice, slice, mapping::alloc(slice, 65536));
    }
    let bytes = 0.25f32.to_le_bytes().repeat(layout.size(layers) as usize / 4);
    let mut r = Rig::assemble_at(base, Shape { w, h, layers, levels: 1 }, layout, bytes, 1, sparse);
    r.s.refills.transfer_caps = Some(TransferCaps::of_device(false));
    let mut p = r.plan();
    p.format = t.format;
    p.made = Made::Depth;
    p.depth_layout = Some(DepthLayout::for_target(&t, None, None).unwrap());
    let mut holes = Holes::default();
    let (e, _, _, _) = r.s.build(&mut Io { arena: &*r.arena, rec: &mut r.rec, holes: &mut holes }, &p, true).unwrap();
    let image = e.image;
    let aspect = e.aspect;
    let sparse_made = e.sparse.is_some();
    let dense_made = e.dense.is_some();
    r.s.surf_insert(base, e);
    r.settle();
    r.rec.submit_wait().unwrap();
    r.s.release_staging();
    assert!(holes.0.is_empty(), "{:?}", holes.0.iter().map(|h| &h.name).collect::<Vec<_>>());
    if sparse && !sparse_made {
        eprintln!("no sparse D32 route on this device");
        assert!(dense_made);
        r.end();
        return;
    }
    assert_eq!((sparse_made, dense_made), (sparse, !sparse));

    let span = r.layer_span(1);
    let byte = (span.0 - base) as usize;
    let change = |r: &mut Rig, mapped| {
        if mapped {
            mapping::map(span.0, slice, mapping::alloc(slice, 65536));
        } else {
            mapping::unmap(span.0, slice);
        }
        *r.arena.nonres.lock() = if mapped { Vec::new() } else { vec![span] };
        if let Some((out, _)) = r.lane.submission(&KernelLog, true, &[], &|rgn| r.arena.non_resident_spans(rgn)) {
            r.pending.push(out.events, out.changes);
        }
        let mut holes = Holes::default();
        r.s.apply_map_work(&mut Io { arena: &*r.arena, rec: &mut r.rec, holes: &mut holes }).unwrap();
        holes.0.into_iter().map(|h| h.name).collect::<Vec<_>>()
    };
    assert!(change(&mut r, false).is_empty());
    r.settle();
    r.rec.submit_wait().unwrap();
    r.s.release_staging();
    for texel in r.arena.bytes.lock()[byte..].chunks_exact_mut(4) {
        texel.copy_from_slice(&0.75f32.to_le_bytes());
    }
    assert!(change(&mut r, true).is_empty());
    r.settle();
    let size = u64::from(w) * u64::from(h) * 4;
    let got = r.rec.read_image_regions(image, aspect, vk::ImageAspectFlags::DEPTH, &[(0, 0, w, h, 0), (0, 1, w, h, size)], 2 * size).unwrap();
    r.s.release_staging();
    assert!(got[..size as usize].chunks_exact(4).all(|t| t == 0.25f32.to_le_bytes()));
    assert!(got[size as usize..].chunks_exact(4).all(|t| t == 0.75f32.to_le_bytes()));

    assert!(change(&mut r, false).is_empty());
    r.settle();
    r.rec.submit_wait().unwrap();
    r.s.release_staging();
    let wrong = NativeLayout::for_game(&SurfaceDesc { sw_mode: 27, ..desc }).unwrap();
    r.s.active.surfaces.get_mut(&base).unwrap().layout = Ok(wrong);
    let refused = change(&mut r, true);
    r.settle();
    assert_eq!(refused, [name::TARGET_DEPTH_LAYOUT_CHANGED]);
    assert!(r.s.transfers.staging.is_empty() && !r.s.active.surfaces.contains_key(&base));
    r.end();
}

/// Route B on the device, every shape (images with blocks and mip tails): an image fully resident in an aperture is
/// made sparse with every layer holding its texels; the game unmaps layer 1 later (the late unmap) and layer 1 reads zero while the others keep their texels;
/// the game maps it again with new texels and `sparse_remap` copies them into the units that became resident. A change that moves no unit changes nothing.
#[test]
#[ignore = "needs the device"]
fn a_fully_resident_prt_image_is_made_sparse_and_follows_a_late_unmap_and_a_remap_on_the_device() {
    let _device = crate::mem::test_state::DEVICE.lock();
    if !offered() {
        return;
    }
    for shape in SHAPES {
        let desc = format!("{}x{} lv{} x{}", shape.w, shape.h, shape.levels, shape.layers);
        let mut r = Rig::new(shape, true);
        r.make();
        let e = &r.s.active.surfaces[&BASE];
        let id = e.sparse.unwrap_or_else(|| panic!("{desc}: made sparse (route B), not dense or plain: dense {:?}, notes {:?}", e.dense.as_ref().map(|d| d.fallback), r.s.sparse.notes));
        assert!(e.dense.is_none() && e.memory == vk::DeviceMemory::null(), "{desc}: a sparse image has no memory of its own");
        let rec = r.s.sparse.record(id).unwrap();
        assert_eq!(rec.resident_count(), rec.units.len(), "{desc}: every unit resident at creation");
        r.settle();
        let layers = r.shape.layers;
        let want0 = expected(&r.layout, layers, &r.arena_bytes());
        let got = r.read_back();
        check(&got, &want0, &[], &format!("{desc}: as made"));
        // A change that moves no unit (an event over the image, the map as it was): nothing is bound, nothing is copied, the texels stay.
        let made_ops = r.last.load(Ordering::SeqCst);
        r.game_changes(Vec::new(), (BASE, BASE + 16));
        r.settle();
        assert_eq!(r.last.load(Ordering::SeqCst), made_ops, "{desc}: no bind for a change that moves no unit");
        check(&r.read_back(), &want0, &[], &format!("{desc}: after a change that moved nothing"));
        // The game unmaps layer 1.
        let span1 = r.layer_span(1);
        r.game_changes(vec![span1], span1);
        r.settle();
        let rec = r.s.sparse.record(id).unwrap();
        assert!(rec.resident_count() > 0 && rec.resident_count() < rec.units.len(), "{desc}: layer 1's units are non-resident, the others resident");
        assert!(!r.s.active.surfaces[&BASE].device_value.is_empty(), "{desc}: the layer is marked as holding the device's value");
        check(&r.read_back(), &want0, &[1], &format!("{desc}: layer 1 unmapped"));
        // The game maps it again, with new texels: the units that became resident are read again from the arena and copied in.
        let bytes = r.restream(1);
        r.game_changes(Vec::new(), span1);
        r.settle();
        let want1 = expected(&r.layout, layers, &bytes);
        assert_eq!(r.s.sparse.record(id).unwrap().resident_count(), r.s.sparse.record(id).unwrap().units.len(), "{desc}: resident again");
        assert!(r.s.active.surfaces[&BASE].device_value.is_empty(), "{desc}: no layer holds the device's value now");
        check(&r.read_back(), &want1, &[], &format!("{desc}: layer 1 mapped again"));
        assert!(want1[&(0, 1)] != want0[&(0, 1)], "{desc}: the new texels differ from the old");
        r.end();
    }
}

/// Route C on the device, the named fallback of a store with no binder (`prt_sparse_unsupported`): the same image is made dense, the lane follows it, and the
/// game's later unmap overwrites layer 1 with zero bytes (`dense_apply`); its map again reads the new texels.
#[test]
#[ignore = "needs the device"]
fn a_fully_resident_prt_image_made_dense_follows_a_late_unmap_on_the_device() {
    let _device = crate::mem::test_state::DEVICE.lock();
    crate::gpu::vk::init().unwrap();
    for shape in SHAPES {
        let desc = format!("{}x{} lv{} x{}", shape.w, shape.h, shape.levels, shape.layers);
        let mut r = Rig::new(shape, false);
        r.make();
        let e = &r.s.active.surfaces[&BASE];
        let d = e.dense.as_ref().unwrap_or_else(|| panic!("{desc}: made dense (route C), not plain: it lies in a PRT aperture"));
        assert_eq!(d.fallback, "prt_sparse_unsupported");
        assert!(d.spans.is_empty() && e.sparse.is_none());
        let layers = r.shape.layers;
        let want0 = expected(&r.layout, layers, &r.arena_bytes());
        check(&r.read_back(), &want0, &[], &format!("{desc}: as made"));
        let span1 = r.layer_span(1);
        r.game_changes(vec![span1], span1);
        check(&r.read_back(), &want0, &[1], &format!("{desc}: layer 1 unmapped"));
        assert_eq!(r.s.active.surfaces[&BASE].dense.as_ref().unwrap().spans, vec![span1]);
        let bytes = r.restream(1);
        r.game_changes(Vec::new(), span1);
        let want1 = expected(&r.layout, layers, &bytes);
        check(&r.read_back(), &want1, &[], &format!("{desc}: layer 1 mapped again"));
        // An image outside every aperture is plain: no sparse record, no dense record, the lane follows nothing.
        r.end();
    }
}

/// An image outside every aperture with no non-resident byte is made as it always was on the device (must change nothing): not sparse, not dense, not
/// followed.
#[test]
#[ignore = "needs the device"]
fn an_image_outside_every_aperture_is_made_plain_on_the_device() {
    let _device = crate::mem::test_state::DEVICE.lock();
    crate::gpu::vk::init().unwrap();
    let mut r = Rig::new(Shape { w: 40, h: 24, levels: 3, layers: 2 }, true);
    let arena = Arc::new(DevArena { base: BASE, bytes: Mutex::new(r.arena_bytes()), nonres: Mutex::new(Vec::new()), aperture: (BASE + 0x100_0000, BASE + 0x200_0000) });
    r.arena = arena;
    r.make();
    let e = &r.s.active.surfaces[&BASE];
    assert!(e.sparse.is_none() && e.dense.is_none() && e.memory != vk::DeviceMemory::null(), "plain: memory of its own, no record");
    assert_eq!(r.lane.with(|f, _| f.image_count()), 0, "the feed follows nothing");
    let want = expected(&r.layout, 2, &r.arena_bytes());
    check(&r.read_back(), &want, &[], "plain");
    r.end();
}

/// An image smaller than one block (wholly in its mip tail) takes route B on the device (piece prtb9join): this machine's device reports `SINGLE_MIPTAIL` for it in
/// the image's own requirements where its format query reports none; the image's flags are the authority (`offer::format_sparse`), so it is made sparse, bound as
/// its one tail, and holds the arena's texels as made. (A device that reports the two alike changes nothing: the large shapes above.)
#[test]
#[ignore = "needs the device"]
fn a_sub_block_image_is_made_sparse_by_its_own_flags_on_the_device() {
    let _device = crate::mem::test_state::DEVICE.lock();
    if !offered() {
        return;
    }
    let mut r = Rig::new(Shape { w: 40, h: 24, levels: 3, layers: 3 }, true);
    r.make();
    let e = &r.s.active.surfaces[&BASE];
    let id = e.sparse.unwrap_or_else(|| panic!("made sparse (route B), not dense or plain: dense {:?}, notes {:?}", e.dense.as_ref().map(|d| d.fallback), r.s.sparse.notes));
    let rec = r.s.sparse.record(id).unwrap();
    assert!(rec.units.iter().all(|u| matches!(u.0, Part::Tail(_))), "wholly in the tail: {:?}", rec.units);
    assert_eq!(rec.resident_count(), rec.units.len());
    r.settle();
    let want = expected(&r.layout, 3, &r.arena_bytes());
    check(&r.read_back(), &want, &[], "sub-block image as made");
    r.end();
}

/// The evict gating on the real bind timeline: a retired sparse image is held while the device has not executed its unbinds (`sparse_unbind_pending`), and is
/// free to be destroyed once it has; a plain image is never held.
#[test]
#[ignore = "needs the device"]
fn a_retired_sparse_image_is_held_until_the_real_bind_timeline_passes_its_unbinds() {
    let _device = crate::mem::test_state::DEVICE.lock();
    if !offered() {
        return;
    }
    let mut r = Rig::new(Shape { w: 512, h: 256, levels: 4, layers: 2 }, true);
    r.make();
    let id = r.s.active.surfaces[&BASE].sparse.unwrap_or_else(|| panic!("made sparse: notes {:?}", r.s.sparse.notes));
    r.settle();
    let c = ctx();
    // Retire it: the unbinds are queued, not yet submitted to the queue, so the timeline has not passed them.
    let e = r.s.active.surfaces.remove(&BASE).unwrap();
    r.s.sparse_unfollow(&e);
    r.s.sparse_release_of(e.image, Some(id));
    let v = *r.s.sparse.retiring.get(&e.image).expect("the unbinds were queued at a value");
    assert!(v > 0 && v > r.spine.bind_done(), "the unbinds are ahead of the timeline");
    assert!(r.s.sparse_unbind_pending(e.image), "held: the device has not executed the unbinds");
    assert!(r.s.sparse.retiring.contains_key(&e.image));
    // The bind batch is submitted and the device executes it: the hold ends and is forgotten.
    r.settle();
    assert!(r.spine.bind_done() >= v);
    assert!(!r.s.sparse_unbind_pending(e.image), "the timeline has passed the unbinds");
    assert!(r.s.sparse.retiring.is_empty(), "forgotten once passed");
    assert!(!r.s.sparse_unbind_pending(e.image), "and stays free (a plain image is never held)");
    unsafe {
        c.wait_idle();
        bindless::destroy_owned_image(&c.device, e.image);
    }
}

/// What this device says of the images the store makes: the format's sparse entries (`vkGetPhysicalDeviceSparseImageFormatProperties2`) and the image's own
/// requirements (`vkGetImageSparseMemoryRequirements`) agree and give a `FormatSparse` (the facts `sparse_try` needs), for a small and a large image.
#[test]
#[ignore = "needs the device"]
fn the_device_gives_the_sparse_facts_of_the_images_the_store_makes() {
    let _device = crate::mem::test_state::DEVICE.lock();
    if !offered() {
        return;
    }
    let c = ctx();
    for (w, h, levels, layers) in [(40u32, 24u32, 3u32, 3u32), (1024, 512, 6, 3)] {
        let format = vk::Format::R8G8B8A8_UNORM;
        let usage = NativeImages::<NoDiag>::usage_of(format, false);
        let flags = sparse::make::sparse_flags(vk::ImageCreateFlags::empty());
        let ask = sparse::make::Ask { format, usage, flags, volume: false, samples: vk::SampleCountFlags::TYPE_1, width: w, height: h, depth: 1, layers, levels };
        let mut store = NativeImages::new();
        let props = store.sparse.probe().entries(&ask);
        let ci = vk::ImageCreateInfo::default()
            .flags(flags)
            .image_type(vk::ImageType::TYPE_2D)
            .format(format)
            .extent(vk::Extent3D { width: w, height: h, depth: 1 })
            .mip_levels(levels)
            .array_layers(layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = unsafe { c.device.create_image(&ci, None) }.unwrap_or_else(|e| panic!("{w}x{h}: vkCreateImage with the sparse flags and usage {usage:?}: {e}"));
        let reqs = unsafe { c.device.get_image_sparse_memory_requirements(image) };
        eprintln!("{w}x{h} lv{levels} x{layers}: usage {usage:?}\n entries {props:?}\n reqs {reqs:?}");
        let r = sparse::make::pick_requirements(&reqs, vk::ImageAspectFlags::COLOR, props.as_ref().unwrap_or_else(|n| panic!("{w}x{h}: the format's entries: {n}")));
        eprintln!(" -> {r:?}");
        unsafe { bindless::destroy_owned_image(&c.device, image) };
        // An image smaller than one block lies wholly in its mip tail. This machine's device reports SINGLE_MIPTAIL for it in `vkGetImageSparseMemoryRequirements`
        // where its format query reports none: the flags are the image's own (`offer::format_sparse`, the per-image requirements are the authority for the image; the
        // format query is the gate), so both sizes are taken and route B is open to the small image too.
        let got = r.unwrap_or_else(|n| panic!("{w}x{h}: {n}"));
        let per_image = reqs[0].format_properties.flags.contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL);
        assert_eq!(got.single_miptail(), per_image, "{w}x{h}: the flag is the image's, whatever the format query says");
    }
}

/// The bind sink of the spine that also counts the batches that bind a metadata range.
struct MetaTrack {
    inner: Track,
    metadata_binds: Arc<AtomicU64>,
}

impl BindSink for MetaTrack {
    fn queue_bind(&self, op: crate::gpu::native_frame::submit::binds::ImageBindOp) -> Result<u64, &'static str> {
        if op.opaque.iter().any(|o| o.metadata && o.memory.is_some()) {
            self.metadata_binds.fetch_add(1, Ordering::SeqCst);
        }
        self.inner.queue_bind(op)
    }
    fn submit_binds(&self) -> Result<(), &'static str> {
        self.inner.submit_binds()
    }
    fn bind_done(&self) -> u64 {
        self.inner.bind_done()
    }
    fn grow(&self, t: u32, c: u32, b: u64) -> bool {
        self.inner.grow(t, c, b)
    }
}

/// A real `vkQueueBindSparse` with `VK_SPARSE_MEMORY_BIND_METADATA_BIT` (piece prtb9join). Vulkan, `VkSparseMemoryBind`: "When binding memory explicitly for the
/// VK_IMAGE_ASPECT_METADATA_BIT the application must use the VK_SPARSE_MEMORY_BIND_METADATA_BIT in the VkSparseMemoryBind::flags field when binding memory", and
/// "All metadata must be bound prior to device use of the sparse image". A depth image (D32, four layers) is made on the machine's device; where the device's
/// requirements for it name a metadata aspect, the units are formed as the creation forms them (`pick_aspects`, `units_of_planes`), the binder binds them on the
/// real bind queue, the metadata with its flag, and the image is then used for real: every layer is cleared and read back. The device that reports no metadata
/// aspect (or one of no bytes) for this image has nothing to bind: the test is skipped by the name `SKIPPED depth_metadata_bind` and says why.
#[test]
#[ignore = "needs the device"]
fn a_depth_images_metadata_aspect_is_bound_with_the_metadata_flag_on_the_device() {
    let _device = crate::mem::test_state::DEVICE.lock();
    if !offered() {
        return;
    }
    let c = ctx();
    let format = vk::Format::D32_SFLOAT;
    let (w, h, layers) = (512u32, 512u32, 4u32);
    let usage = NativeImages::<NoDiag>::usage_of(format, true);
    let flags = sparse::make::sparse_flags(vk::ImageCreateFlags::empty());
    let ask = sparse::make::Ask { format, usage, flags, volume: false, samples: vk::SampleCountFlags::TYPE_1, width: w, height: h, depth: 1, layers, levels: 1 };
    let mut store = NativeImages::new();
    let props = match store.sparse.probe().entries(&ask) {
        Ok(p) => p,
        Err(n) => {
            eprintln!("SKIPPED depth_metadata_bind: the device offers no sparse entries for {format:?} ({n})");
            return;
        }
    };
    let offer = sparse::dense::device_offer();
    let sharing = crate::gpu::native_frame::imagelife::sparse_sharing_families(&[c.queue_family], offer.queue_family);
    let ci = vk::ImageCreateInfo::default()
        .flags(flags)
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D { width: w, height: h, depth: 1 })
        .mip_levels(1)
        .array_layers(layers)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(usage)
        .initial_layout(vk::ImageLayout::UNDEFINED);
    let ci = match &sharing {
        Some(f) => ci.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(f),
        None => ci,
    };
    let image = unsafe { c.device.create_image(&ci, None) }.unwrap_or_else(|e| panic!("vkCreateImage {format:?} with the sparse flags: {e}"));
    let reqs = unsafe { c.device.get_image_sparse_memory_requirements(image) };
    eprintln!("{format:?} {w}x{h} x{layers}: usage {usage:?}\n entries {props:?}\n reqs {reqs:?}");
    let named = reqs.iter().any(|r| r.format_properties.aspect_mask.contains(vk::ImageAspectFlags::METADATA));
    let asp = sparse::make::pick_aspects(&reqs, vk::ImageAspectFlags::DEPTH, &props);
    let meta = match (&asp, named) {
        (Ok(a), true) if a.meta.is_some() => a.meta,
        (a, named) => {
            eprintln!("SKIPPED depth_metadata_bind: this device's requirements for {format:?} name a metadata aspect: {named}; the aspects taken: {a:?}");
            unsafe { bindless::destroy_owned_image(&c.device, image) };
            return;
        }
    };
    let asp = asp.unwrap();
    let layout = NativeLayout::for_game(&SurfaceDesc { sw_mode: 24, format: 22, width: w, height: h, levels: 1, slices: layers, linear_pitch: None }).unwrap();
    let fs = asp.primary.fs;
    let units = sparse::units::units_of_planes(&layout, BASE, layers, 1, &[], &fs, None, meta.as_ref()).expect("the depth image's units");
    let mem = unsafe { c.device.get_image_memory_requirements(image) };
    let types: Vec<vk::MemoryPropertyFlags> = c.mem_props.memory_types[..c.mem_props.memory_type_count as usize].iter().map(|t| t.property_flags).collect();
    let memory_type = sparse::pool::pick_memory_type(mem.memory_type_bits, &types).expect("a device-local memory type for the pages");
    let extra = sparse::units::Aspects { stencil: None, meta };
    let geom = sparse::bind::ImageGeom {
        levels: sparse::units::LevelGeom::of(&layout),
        mip_levels: 1,
        array_layers: layers,
        aspect: asp.primary.aspect.as_raw(),
        fs,
        block_bytes: mem.alignment,
        memory_type,
        compressed: false,
        block_mode: sparse::units::block_mode(&layout, &fs),
        extra: extra.clone(),
        vk: sparse::bindcheck::VkFacts { size: mem.size, memory_type_bits: mem.memory_type_bits, address_space: c.limits.sparse_address_space_size, ..sparse::bindcheck::VkFacts::for_levels(&sparse::units::LevelGeom::of(&layout)) },
    };
    let place = |p| sparse::units::place_of_in(p, &fs, &geom.levels, mem.alignment, false, geom.block_mode, &extra);
    let parts = sparse::make::initial_parts(&units, &place);
    assert!(parts.iter().any(|(p, _)| matches!(p, Part::Meta(_))), "the metadata part is among the resident parts: {parts:?}");
    let spine = submit::global().unwrap();
    let last = Arc::new(AtomicU64::new(0));
    let metadata_binds = Arc::new(AtomicU64::new(0));
    let mut host = HostBinder::new(MetaTrack { inner: Track { spine: spine.clone(), last: last.clone() }, metadata_binds: metadata_binds.clone() });
    let id = SparseId(1);
    host.register(id, image, geom);
    host.set_residency(image, &parts).expect("the binds are queued");
    let settle = |last: &AtomicU64| {
        spine.submit_binds().unwrap();
        let want = last.load(Ordering::SeqCst);
        let t = Instant::now();
        while spine.bind_done() < want {
            assert!(t.elapsed() < Duration::from_secs(20), "the bind timeline stopped at {} short of {want}", spine.bind_done());
            std::thread::sleep(Duration::from_millis(2));
        }
    };
    settle(&last);
    assert!(metadata_binds.load(Ordering::SeqCst) >= 1, "a batch bound the metadata range with its flag");
    // The image is used for real after the bind: every layer cleared to a depth, then read back.
    let mut rec = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
    let texels = w as usize * h as usize;
    let (buf, _mem, ptr) = c.host_buffer((texels * 4 * layers as usize) as u64 + 16, vk::BufferUsageFlags::TRANSFER_DST).unwrap();
    rec.image_use(image, vk::ImageAspectFlags::DEPTH, Use::TransferDst);
    let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::DEPTH, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: layers };
    unsafe { c.device.cmd_clear_depth_stencil_image(rec.cmd(), image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &vk::ClearDepthStencilValue { depth: 0.25, stencil: 0 }, &[range]) };
    rec.image_use(image, vk::ImageAspectFlags::DEPTH, Use::TransferSrc);
    let copies: Vec<vk::BufferImageCopy> = (0..layers)
        .map(|l| {
            vk::BufferImageCopy::default()
                .buffer_offset(l as u64 * texels as u64 * 4)
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::DEPTH, mip_level: 0, base_array_layer: l, layer_count: 1 })
                .image_extent(vk::Extent3D { width: w, height: h, depth: 1 })
        })
        .collect();
    unsafe { c.device.cmd_copy_image_to_buffer(rec.cmd(), image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, buf, &copies) };
    rec.submit_wait().unwrap();
    let got = unsafe { std::slice::from_raw_parts(ptr as *const f32, texels * layers as usize) };
    assert!(got.iter().all(|v| *v == 0.25), "every texel of every layer holds the cleared depth");
    // The release unbinds everything, the metadata with its flag too; the image is destroyed once the timeline has passed.
    let before = metadata_binds.load(Ordering::SeqCst);
    host.release(id, image).expect("the unbinds are queued");
    settle(&last);
    assert_eq!(metadata_binds.load(Ordering::SeqCst), before, "an unbind carries no memory: not counted as a bind");
    unsafe {
        c.wait_idle();
        bindless::destroy_owned_image(&c.device, image);
    }
}

/// The masked volume upload on the device (piece prtb9join): a volume (64x64x32 RGBA8, the thick 64 KiB layout) is made sparse in an aperture with its second z
/// slab unmapped (or all of it); `upload_layers_masked` writes the resident part (what the device keeps) and the non-resident texels read zero
/// (`residencyNonResidentStrict`); the game then streams new texels into the slab and maps it, and `sparse_remap` reads the volume again from the arena through
/// the same masked upload and copies it into the newly bound 3D units: the whole volume reads back as the arena's texels. A change that moves no unit binds
/// nothing and changes no texel (must change nothing). Vulkan, `vkCmdCopyBufferToImage` for a 3D image: one region of `imageExtent.depth` slices.
#[test]
#[ignore = "needs the device"]
fn a_volume_takes_the_masked_upload_into_its_newly_mapped_3d_units_on_the_device() {
    let _device = crate::mem::test_state::DEVICE.lock();
    crate::gpu::vk::init().unwrap();
    let c = ctx();
    if !(c.sparse.usable() && c.sparse.image3d) {
        eprintln!("SKIPPED volume_masked_upload: this device offers no usable sparse 3D residency ({:?})", c.sparse);
        return;
    }
    let (w, h, d) = (64u32, 64u32, 32u32);
    // Case 0: the second slab (z 16..32) is unmapped at creation; case 1: the whole volume is.
    for case in 0..2u32 {
        let mut r = Rig::volume(w, h, d, true);
        let ss = r.layout.slice_size;
        let top = (BASE + ss / 2, BASE + ss);
        let hole = if case == 0 { top } else { (BASE, BASE + ss) };
        *r.arena.nonres.lock() = vec![hole];
        r.make();
        let e = &r.s.active.surfaces[&BASE];
        let id = e.sparse.unwrap_or_else(|| panic!("case {case}: made sparse (route B): dense {:?}, notes {:?}", e.dense.as_ref().map(|d| d.fallback), r.s.sparse.notes));
        r.settle();
        let plane = w as usize * h as usize * 4;
        let (lo, hi) = (0usize, if case == 0 { 16usize } else { 0 });
        let want0 = volume_expected(&r.layout, w, h, d, &r.arena_bytes());
        let got = r.read_back_volume();
        assert!(got[lo * plane..hi * plane] == want0[lo * plane..hi * plane], "case {case}: the resident slab holds the arena's texels");
        assert!(zeros(&got[hi * plane..]), "case {case}: the non-resident slices read zero");
        let rec = r.s.sparse.record(id).unwrap();
        assert!(rec.resident_count() < rec.units.len(), "case {case}: some unit is non-resident");
        // Must change nothing: an event over the volume that moves no unit.
        let ops = r.last.load(Ordering::SeqCst);
        r.game_changes(vec![hole], (BASE, BASE + 16));
        r.settle();
        assert_eq!(r.last.load(Ordering::SeqCst), ops, "case {case}: no bind for a change that moves no unit");
        assert!(r.read_back_volume() == got, "case {case}: no texel changed");
        // The game streams new texels into the unmapped slices, then maps them: the units that became resident take the masked upload.
        let new = r.restream_volume(16..d, 1);
        r.game_changes(Vec::new(), hole);
        r.settle();
        let want1 = volume_expected(&r.layout, w, h, d, &new);
        let got1 = r.read_back_volume();
        assert!(got1 == want1, "case {case}: the volume reads the arena's texels after the map (first difference at {:?})", got1.iter().zip(&want1).position(|(a, b)| a != b));
        assert!(want1[16 * plane..] != want0[16 * plane..], "case {case}: the new texels differ from the old");
        let rec = r.s.sparse.record(id).unwrap();
        assert_eq!(rec.resident_count(), rec.units.len(), "case {case}: every unit resident");
        r.end();
    }
}

/// A multisampled PRT image on the device (piece prtb8msaa), the dense route and, where the machine's own report offers it, the sparse one: for 2, 4 and 8
/// samples the image is made by its count's route (`sparseResidencyNSamples` from the report: route B, else route C under a named fallback), its planes are
/// written by the engine's store kernel (never a buffer-image copy: Vulkan forbids it for a multisampled image) and read back by the load kernel; the game
/// unmaps layer 1 and its planes read zero while the others keep theirs; it maps layer 1 again with new texels and they are the new planes. A sample count the
/// device does not list is skipped by name; a device without multisampled storage images is skipped by name.
#[test]
#[ignore = "needs the device"]
fn a_multisampled_prt_image_follows_the_report_and_moves_its_planes_through_the_kernels_on_the_device() {
    let _device = crate::mem::test_state::DEVICE.lock();
    crate::gpu::vk::init().unwrap();
    let c = ctx();
    if !(c.storage_image_multisample && msaaimg::available()) {
        eprintln!("this device has no multisampled storage images: the kernels cannot run, nothing to test");
        return;
    }
    for sparse in [false, true] {
        for frags in [2u32, 4, 8] {
            let desc = format!("{frags} samples, binder {sparse}");
            let mut r = Rig::msaa(256, 128, 3, frags, sparse);
            if let Err(why) = r.try_make() {
                eprintln!("{desc}: not made on this device ({why}): skipped");
                continue;
            }
            let e = &r.s.active.surfaces[&BASE];
            assert_eq!(e.samples, frags, "{desc}");
            let feature = match frags {
                2 => c.sparse.samples2,
                4 => c.sparse.samples4,
                _ => c.sparse.samples8,
            };
            match (e.sparse, e.dense.as_ref()) {
                (Some(_), None) => {
                    assert!(sparse && c.sparse.usable() && feature, "{desc}: made sparse only where the report offers {frags} samples and a binder is attached");
                    eprintln!("{desc}: route B");
                }
                (None, Some(d)) => {
                    assert!(sparse::dense::FALLBACKS.contains(&d.fallback), "{desc}: {}", d.fallback);
                    assert!(!sparse || !(c.sparse.usable() && feature) || d.fallback == "prt_sparse_format_unsupported" || d.fallback == "prt_bind_granularity" || d.fallback == "prt_sparse_single_miptail", "{desc}: the report offers {frags} samples, so only the format or the units send it dense: {}", d.fallback);
                    eprintln!("{desc}: route C under {}", d.fallback);
                }
                other => panic!("{desc}: a PRT image is sparse or dense: {other:?}"),
            }
            r.settle();
            let layers = r.shape.layers;
            let want0 = r.want_planes(&r.arena_bytes(), &[]);
            assert!(r.read_planes() == want0, "{desc}: as made");
            // The game unmaps layer 1; layers 0 and 2 keep their planes.
            let span1 = r.layer_span(1);
            r.game_changes(vec![span1], span1);
            r.settle();
            let got = r.read_planes();
            assert!(got[1].iter().all(|b| *b == 0), "{desc}: layer 1 reads zero planes");
            assert!(got[0] == want0[0] && got[2] == want0[2], "{desc}: the other layers keep their planes");
            // A change that moves no unit changes nothing.
            r.game_changes(vec![span1], (BASE, BASE + 16));
            r.settle();
            let again = r.read_planes();
            assert!(again[0] == want0[0] && again[2] == want0[2] && again[1].iter().all(|b| *b == 0), "{desc}: a change that moved nothing");
            // The game maps it again with new texels.
            let bytes = r.restream_msaa(1);
            r.game_changes(Vec::new(), span1);
            r.settle();
            let want1 = r.want_planes(&bytes, &[]);
            assert!(r.read_planes() == want1, "{desc}: layer 1 mapped again");
            assert!(want1[1] != want0[1] && layers == 3, "{desc}: the new texels differ from the old");
            r.end();
        }
    }
}
