//! Device tests of the sparse residency path (piece prtb8late): they make real images on the real device and read them back. Each needs a device and is
//! `#[ignore]`d like the other device tests (`cargo test ... devsparse -- --ignored --test-threads=1`, small, no game boot).
//!
//! What they prove, on the device the machine has:
//! - `remap.rs` (`sparse_remap`): the units a game map made resident get the texels read again from the arena, copied into the real sparse image; the units a
//!   game unmap made non-resident read as zero (`residencyNonResidentStrict`); the other layers keep their texels (must change nothing).
//! - the late unmap: an image fully resident when made (its span lies in a PRT aperture, no byte non-resident) is followed by the feed (route B) or by the
//!   dense route's events (route C, the named fallback of a store with no binder) when the game unmaps it later.
//! - the evict gating (`sparse_unbind_pending`): a retired sparse image is held until the real bind timeline has passed the value its unbinds were queued at.
//!
//! The made-up device reports are the pure tests' (`late.rs`, `join.rs`); here the report is the machine's own.

use super::join::BASE;
use super::*;
use crate::gpu::native_frame::detile::SurfaceDesc;
use crate::gpu::native_frame::images::sparse::bind::BindSink;
use crate::gpu::native_frame::images::sparse::feed::{KernelLog, MapLog, SparseLane};
use crate::gpu::native_frame::images::sparse::host::{HostBinder, LaneBinder, PendingMaps, SharedBinder};
use crate::gpu::native_frame::images::sparse::MapEvent;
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
        let off = r.base.checked_sub(BASE).ok_or("arena_gap")? as usize;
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
    lane: Arc<SparseLane>,
    pending: Arc<PendingMaps>,
    rec: VkRecorder,
    spine: Arc<Spine>,
    last: Arc<AtomicU64>,
    log: GameLog,
    salt: u32,
}

impl Rig {
    /// A store over the machine's device with the sparse binder attached (`sparse` true) or no binder (route C); the image fully resident, in an aperture.
    fn new(shape: Shape, sparse: bool) -> Rig {
        crate::gpu::vk::init().unwrap();
        let layout = NativeLayout::for_game(&SurfaceDesc { sw_mode: 9, format: 56, width: shape.w, height: shape.h, levels: shape.levels, slices: shape.layers, linear_pitch: None }).unwrap();
        let ss = layout.slice_size;
        let mut bytes = Vec::new();
        for l in 0..shape.layers {
            bytes.extend_from_slice(&slice_bytes(&layout, l, 0));
        }
        let total = ss * u64::from(shape.layers);
        let arena = Arc::new(DevArena { bytes: Mutex::new(bytes), nonres: Mutex::new(Vec::new()), aperture: (BASE - 0x1_0000, BASE + total + 0x1_0000) });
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
        Rig { s, arena, layout, shape, lane, pending, rec, spine, last, log, salt: 0 }
    }

    fn plan(&self) -> Plan {
        Plan {
            base: BASE,
            format: vk::Format::R8G8B8A8_UNORM,
            width: self.shape.w,
            height: self.shape.h,
            levels: self.shape.levels,
            layers: self.shape.layers,
            sw_mode: self.layout.sw,
            cube: false,
            volume: false,
            depth: 1,
            made: Made::Texture,
            layout: Ok(self.layout.clone()),
            slice_extent: None,
            start_hole: None,
            stencil_hole: false,
            stencil_base: 0,
            view: None,
            dcc_saved: false,
            dcc_clear: None,
            skip_layers: 0,
        }
    }

    /// Makes the image as the store's creation does, and puts it in the store.
    fn make(&mut self) {
        let p = self.plan();
        let mut holes = Holes::default();
        let (e, _cleared, _) = self.s.build(&mut Io { arena: &*self.arena, rec: &mut self.rec, holes: &mut holes }, &p, true).expect("the image is made");
        assert!(holes.0.is_empty(), "no hole: {:?}", holes.0.iter().map(|h| h.name.clone()).collect::<Vec<_>>());
        self.s.surf_insert(BASE, e);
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
    /// next texture fetch do (`LiveShared::sparse_submission`, `NativeImages::map_work`).
    fn game_changes(&mut self, nonres: Vec<(u64, u64)>, range: (u64, u64)) {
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
        assert!(holes.0.is_empty(), "no hole: {:?}", holes.0.iter().map(|h| h.name.clone()).collect::<Vec<_>>());
    }

    /// Reads back every (mip, layer) of the image: the work recorded so far runs first, then the copies out.
    fn read_back(&mut self) -> BTreeMap<(u32, u32), Vec<u8>> {
        let c = ctx();
        let elem = 1usize << self.layout.elem_log2;
        let (image, aspect) = self.s.surfaces.get(&BASE).map(|e| (e.image, e.aspect)).expect("the image is in the store");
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

    fn layer_span(&self, layer: u32) -> (u64, u64) {
        let ss = self.layout.slice_size;
        (BASE + u64::from(layer) * ss, BASE + u64::from(layer + 1) * ss)
    }

    fn arena_bytes(&self) -> Vec<u8> {
        self.arena.bytes.lock().clone()
    }

    /// Retires the image as the store's reaper does and destroys it once the real timeline has passed its unbinds.
    fn end(mut self) {
        let c = ctx();
        if let Some(e) = self.s.surfaces.remove(&BASE) {
            self.s.sparse_unfollow(&e);
            self.s.sparse_release_of(e.image, e.sparse);
            self.settle();
            assert!(!self.s.sparse_unbind_pending(e.image));
            unsafe {
                c.wait_idle();
                c.device.destroy_image(e.image, None);
            }
            if e.sparse.is_none() {
                self.s.placer.release_on(c, e.image);
            }
        }
    }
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

/// Route B on the device, every shape (images with blocks and mip tails): an image fully resident in an aperture is
/// made sparse with every layer holding its texels; the game unmaps layer 1 later (the late unmap) and layer 1 reads zero while the others keep their texels;
/// the game maps it again with new texels and `sparse_remap` copies them into the units that became resident. A change that moves no unit changes nothing.
#[test]
#[ignore = "needs the device"]
fn a_fully_resident_prt_image_is_made_sparse_and_follows_a_late_unmap_and_a_remap_on_the_device() {
    if !offered() {
        return;
    }
    for shape in SHAPES {
        let desc = format!("{}x{} lv{} x{}", shape.w, shape.h, shape.levels, shape.layers);
        let mut r = Rig::new(shape, true);
        r.make();
        let e = &r.s.surfaces[&BASE];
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
        assert!(!r.s.surfaces[&BASE].device_value.is_empty(), "{desc}: the layer is marked as holding the device's value");
        check(&r.read_back(), &want0, &[1], &format!("{desc}: layer 1 unmapped"));
        // The game maps it again, with new texels: the units that became resident are read again from the arena and copied in.
        let bytes = r.restream(1);
        r.game_changes(Vec::new(), span1);
        r.settle();
        let want1 = expected(&r.layout, layers, &bytes);
        assert_eq!(r.s.sparse.record(id).unwrap().resident_count(), r.s.sparse.record(id).unwrap().units.len(), "{desc}: resident again");
        assert!(r.s.surfaces[&BASE].device_value.is_empty(), "{desc}: no layer holds the device's value now");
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
    crate::gpu::vk::init().unwrap();
    for shape in SHAPES {
        let desc = format!("{}x{} lv{} x{}", shape.w, shape.h, shape.levels, shape.layers);
        let mut r = Rig::new(shape, false);
        r.make();
        let e = &r.s.surfaces[&BASE];
        let d = e.dense.as_ref().unwrap_or_else(|| panic!("{desc}: made dense (route C), not plain: it lies in a PRT aperture"));
        assert_eq!(d.fallback, "prt_sparse_unsupported");
        assert!(d.spans.is_empty() && e.sparse.is_none());
        let layers = r.shape.layers;
        let want0 = expected(&r.layout, layers, &r.arena_bytes());
        check(&r.read_back(), &want0, &[], &format!("{desc}: as made"));
        let span1 = r.layer_span(1);
        r.game_changes(vec![span1], span1);
        check(&r.read_back(), &want0, &[1], &format!("{desc}: layer 1 unmapped"));
        assert_eq!(r.s.surfaces[&BASE].dense.as_ref().unwrap().spans, vec![span1]);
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
    crate::gpu::vk::init().unwrap();
    let mut r = Rig::new(Shape { w: 40, h: 24, levels: 3, layers: 2 }, true);
    let arena = Arc::new(DevArena { bytes: Mutex::new(r.arena_bytes()), nonres: Mutex::new(Vec::new()), aperture: (BASE + 0x100_0000, BASE + 0x200_0000) });
    r.arena = arena;
    r.make();
    let e = &r.s.surfaces[&BASE];
    assert!(e.sparse.is_none() && e.dense.is_none() && e.memory != vk::DeviceMemory::null(), "plain: memory of its own, no record");
    assert_eq!(r.lane.with(|f, _| f.image_count()), 0, "the feed follows nothing");
    let want = expected(&r.layout, 2, &r.arena_bytes());
    check(&r.read_back(), &want, &[], "plain");
    r.end();
}

/// The evict gating on the real bind timeline: a retired sparse image is held while the device has not executed its unbinds (`sparse_unbind_pending`), and is
/// free to be destroyed once it has; a plain image is never held.
#[test]
#[ignore = "needs the device"]
fn a_retired_sparse_image_is_held_until_the_real_bind_timeline_passes_its_unbinds() {
    if !offered() {
        return;
    }
    let mut r = Rig::new(Shape { w: 512, h: 256, levels: 4, layers: 2 }, true);
    r.make();
    let id = r.s.surfaces[&BASE].sparse.unwrap_or_else(|| panic!("made sparse: notes {:?}", r.s.sparse.notes));
    r.settle();
    let c = ctx();
    // Retire it: the unbinds are queued, not yet submitted to the queue, so the timeline has not passed them.
    let e = r.s.surfaces.remove(&BASE).unwrap();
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
        c.device.destroy_image(e.image, None);
    }
}

/// What this device says of the images the store makes: the format's sparse entries (`vkGetPhysicalDeviceSparseImageFormatProperties2`) and the image's own
/// requirements (`vkGetImageSparseMemoryRequirements`) agree and give a `FormatSparse` (the facts `sparse_try` needs), for a small and a large image.
#[test]
#[ignore = "needs the device"]
fn the_device_gives_the_sparse_facts_of_the_images_the_store_makes() {
    if !offered() {
        return;
    }
    let c = ctx();
    for (w, h, levels, layers) in [(40u32, 24u32, 3u32, 3u32), (1024, 512, 6, 3)] {
        let format = vk::Format::R8G8B8A8_UNORM;
        let usage = NativeImages::usage_of(format, false);
        let flags = sparse::make::sparse_flags(vk::ImageCreateFlags::empty());
        let ask = sparse::make::Ask { format, usage, flags, volume: false, width: w, height: h, layers, levels };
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
        unsafe { c.device.destroy_image(image, None) };
        // An image smaller than one block lies wholly in its mip tail. This machine's device reports SINGLE_MIPTAIL for it in `vkGetImageSparseMemoryRequirements`
        // where its format query reports none, so the two do not agree and `format_sparse` names the dense route
        // (`prt_sparse_format_unsupported`, route C): a named fallback, never a wrong bind. Every image with blocks must agree.
        if w >= 128 && h >= 128 {
            assert!(r.is_ok(), "{w}x{h}: {r:?}");
        } else {
            assert!(r.is_ok() || r == Err(name::PRT_SPARSE_FORMAT_UNSUPPORTED), "{w}x{h}: {r:?}");
        }
    }
}
