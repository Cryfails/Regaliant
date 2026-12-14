//! The image store's memory budget rule and its reaper (`images/evict.rs`) and the placer's side of it (`memplace`), against made-up
//! device reports: no device is used, every image is a null-handle entry over a made-up placer.

use super::*;
use crate::gpu::native_frame::detile::{GAME_PIPES, SurfaceDesc};
use crate::gpu::native_frame::issue::seam::RetireGate;
use crate::gpu::native_frame::lockstat::Flight;
use ash::vk::Handle;
use crate::gpu::native_frame::images::memplace::{self, Device, PlacedInfo, Req, SharedPlacer, Survey};
use parking_lot::Mutex;
use std::cell::{Cell, RefCell};
use std::time::Duration;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

// ---------------------------------------------------------------------------------------------
// A made-up device, report, gate and store
// ---------------------------------------------------------------------------------------------

struct Fake {
    limit: u32,
    heap: u64,
    next: u64,
    /// live allocations: handle -> (type, size)
    live: HashMap<u64, (u32, u64)>,
}

/// The device the placer and the reaper's thread both reach.
#[derive(Clone)]
struct Dev(Arc<Mutex<Fake>>);

impl Dev {
    fn new(limit: u32, heap: u64) -> Dev {
        Dev(Arc::new(Mutex::new(Fake { limit, heap, next: 1, live: HashMap::new() })))
    }

    fn allocations(&self) -> usize {
        self.0.lock().live.len()
    }
}

impl Device for Dev {
    fn max_allocations(&self) -> u32 {
        self.0.lock().limit
    }
    fn heap_size(&self, _ty: u32) -> u64 {
        self.0.lock().heap
    }
    fn allocate(&mut self, ty: u32, size: u64, _dedicated: Option<vk::Image>) -> Result<vk::DeviceMemory, String> {
        let mut f = self.0.lock();
        assert!(f.live.len() < f.limit as usize, "vkAllocateMemory past maxMemoryAllocationCount");
        let h = f.next;
        f.next += 1;
        f.live.insert(h, (ty, size));
        Ok(vk::DeviceMemory::from_raw(h))
    }
    fn free(&mut self, memory: vk::DeviceMemory) {
        self.0.lock().live.remove(&memory.as_raw()).expect("a live allocation is freed once");
    }
}

/// A device report: heaps (usage, budget) or none, the heap of each memory type, `maxMemoryAllocationCount`.
struct Rep {
    heaps: Option<Vec<(u64, u64)>>,
    ty_heap: Vec<u32>,
    max: Option<u32>,
}

impl Rep {
    fn one(usage: u64, budget: u64) -> Rep {
        Rep { heaps: Some(vec![(usage, budget)]), ty_heap: vec![0, 0], max: Some(4096) }
    }
}

impl Report for Rep {
    fn heaps(&self) -> Option<Vec<(u64, u64)>> {
        self.heaps.clone()
    }
    fn heap_of(&self, ty: u32) -> u32 {
        self.ty_heap.get(ty as usize).copied().unwrap_or(u32::MAX)
    }
    fn max_allocations(&self) -> Option<u32> {
        self.max
    }
}

/// The queues' completion state: every image is done unless closed.
struct Gate {
    all: Cell<bool>,
    closed: RefCell<BTreeSet<u64>>,
    forgot: RefCell<Vec<u64>>,
}

impl Gate {
    fn open() -> Gate {
        Gate { all: Cell::new(true), closed: RefCell::new(BTreeSet::new()), forgot: RefCell::new(Vec::new()) }
    }
}

impl RetireGate for Gate {
    fn passed(&self, image: vk::Image) -> bool {
        self.all.get() && !self.closed.borrow().contains(&image.as_raw())
    }
    fn forget(&self, image: vk::Image) {
        self.forgot.borrow_mut().push(image.as_raw());
    }
}

fn img(n: u64) -> vk::Image {
    vk::Image::from_raw(n)
}

fn req(size: u64) -> Req {
    Req { size, alignment: 65536, requires_dedicated: false, prefers_dedicated: false }
}

fn own(size: u64) -> Req {
    Req { size, alignment: 65536, requires_dedicated: true, prefers_dedicated: false }
}

fn layout() -> NativeLayout {
    NativeLayout::new_evidence(&SurfaceDesc { sw_mode: 27, format: 56, width: 512, height: 512, levels: 1, slices: 1, linear_pitch: None }, GAME_PIPES).expect("layout")
}

/// A clean texture at `base` over null handles except the image's raw handle `n` (and one view).
fn entry(base: u64, n: u64) -> Entry {
    let l = layout();
    let ss = l.slice_size;
    Entry {
        cube_ok: false,
        view2d_ok: false,
        device_value: Vec::new(),
        sparse: None,
        srgb_pair: None,
        dense: None,
        image: img(n),
        memory: vk::DeviceMemory::null(),
        format: vk::Format::R8G8B8A8_UNORM,
        width: 512,
        height: 512,
        levels: 1,
        layers: 1,
        sw_mode: l.sw,
        depth: 1,
        volume: false,
        aspect: vk::ImageAspectFlags::COLOR,
        made: Made::Texture,
        views: HashMap::from([(ViewKey { ty: 1, format: 1, aspect: 1, comps: [0; 4], levels: (0, 0), layers: (0, 0), min_lod: 0, slices: (0, 0), purpose: Purpose::Sampled }, vk::ImageView::from_raw(1000 + n))]),
        last: None,
        bound_writer: None,
        pending: Vec::new(),
        deferred: Vec::new(),
        filled: (0, 0),
        metadata: false,
        dcc: false,
        touched: 0,
        native_made: false,
        created_holes: false,
        prior_shape_wrote: false,
        stale: false,
        incomplete: false,
        saved_gpu: false,
        range: Some((base, ss)),
        slice: Some(ss),
        slice_extent: None,
        stencil: None,
        layout: Ok(l),
        stencil_hole: false,
        stencil_fill: None,
        stencil_absorbed: false,
        carried: Vec::new(),
        stencil_served: None,
        stencil_tiled: false,
        stencil_sw_mode: 0,
        depth_layout: None,
        depth_contents: None,
        samples: 1,
        locations: false,
        msaa_storage: false,
        msaa_attach: false,
        feedback: Feedback::No,
        alias_holes: AliasHoles::default(),
    }
}

fn base_of(n: u64) -> u64 {
    0x1000_0000 + n * 0x10_0000
}

/// A live store over its own placer on `dev`.
fn store() -> NativeImages {
    let mut s = NativeImages::new();
    s.retirement.live_retire = true;
    s.active.placer = SharedPlacer::new();
    s
}

/// Image `n` (guest base `base_of(n)`, handle `n`): placed as `r` in memory type `ty`, last handed out at flip `flip`.
fn add(s: &mut NativeImages, dev: &Dev, n: u64, ty: u32, r: Req, flip: u64) {
    let mut d = dev.clone();
    s.active.placer.place(&mut d, img(n), ty, r).expect("the made-up device has room");
    s.surf_insert(base_of(n), entry(base_of(n), n));
    s.retirement.evict.uses.insert(base_of(n), Used { flip, tick: 0 });
}

/// What the free the reaper ran was given: (thread, handles, the idle rule), and the made-up device the free ran on.
type Freed = (std::thread::ThreadId, Vec<u64>, Idle);

/// Makes the reaper's free a real one on the made-up device (`free_batch`), reporting each batch.
fn reaper_on(s: &mut NativeImages, dev: &Dev) -> mpsc::Receiver<Freed> {
    let (tx, rx) = mpsc::channel::<Freed>();
    let (placer, mut d) = (s.active.placer.clone(), dev.clone());
    s.retirement.evict.free_override = Some(Box::new(move |dead, idle| {
        let images: Vec<u64> = dead.iter().map(|x| x.image.as_raw()).collect();
        free_batch(&placer, &mut d, &dead, idle, &mut |_| {});
        let _ = tx.send((std::thread::current().id(), images, idle));
    }));
    rx
}

/// Ends the store without a device: the reaper's thread ends having freed everything it was handed, the books are emptied.
fn finish(mut s: NativeImages, dev: &Dev) {
    if let Some(Reaper::Thread { tx, join }) = s.retirement.evict.reaper.take() {
        drop(tx);
        join.join().expect("the reaper ends cleanly");
    }
    s.retirement.evict.ready.clear();
    s.active.surfaces.clear();
    s.retirement.doomed.clear();
    let mut d = dev.clone();
    s.active.placer.free_all(&mut d);
}

fn recv(rx: &mpsc::Receiver<Freed>) -> Freed {
    rx.recv_timeout(Duration::from_secs(10)).expect("the reaper frees what it was handed")
}

fn room_of(s: &NativeImages) -> u64 {
    s.active.placer.survey(&[]).room.iter().map(|r| r.1).sum()
}

// ---------------------------------------------------------------------------------------------
// The pure rules
// ---------------------------------------------------------------------------------------------

fn arr(v: &[(usize, u64)]) -> [u64; 32] {
    let mut a = [0u64; 32];
    for &(i, x) in v {
        a[i] = x;
    }
    a
}

#[test]
fn pressure_is_the_net_use_over_the_high_mark_down_to_the_low_mark_for_every_case() {
    let none = arr(&[]);
    // Budget 100 MiB: high mark 85, low mark 75.
    let heaps = [(90 * MIB, 100 * MIB)];
    let p = Pressure::of(Some(&heaps), 1, &none, &none, 0, None);
    assert_eq!(p.bytes, vec![(0, 15 * MIB)], "90 MiB used: down to 75");
    assert!(!p.unreported && p.any());
    // At the high mark exactly: not pressed. One byte over: pressed.
    assert!(Pressure::of(Some(&[(85 * MIB, 100 * MIB)]), 1, &none, &none, 0, None).bytes.is_empty());
    assert_eq!(Pressure::of(Some(&[(85 * MIB + 1, 100 * MIB)]), 1, &none, &none, 0, None).bytes, vec![(0, 10 * MIB + 1)]);
    // Free room inside the images' blocks counts as available, and so does what is on its way back.
    assert!(Pressure::of(Some(&heaps), 1, &arr(&[(0, 10 * MIB)]), &none, 0, None).bytes.is_empty(), "90 - 10 = 80, under the high mark");
    assert!(Pressure::of(Some(&heaps), 1, &none, &arr(&[(0, 6 * MIB)]), 0, None).bytes.is_empty(), "90 - 6 = 84, under");
    assert!(Pressure::of(Some(&heaps), 1, &arr(&[(0, 2 * MIB)]), &arr(&[(0, 3 * MIB)]), 0, None).bytes.is_empty(), "90 - 5 = 85 is not over the high mark");
    assert_eq!(Pressure::of(Some(&heaps), 1, &arr(&[(0, 2 * MIB)]), &arr(&[(0, 2 * MIB)]), 0, None).bytes, vec![(0, 11 * MIB)], "90 - 4 = 86 is over: down to 75");
    // The room and the coming bytes of one heap never lower another heap's use.
    let two = [(10 * MIB, 100 * MIB), (95 * MIB, 100 * MIB)];
    assert_eq!(Pressure::of(Some(&two), 0b11, &arr(&[(0, 50 * MIB)]), &none, 0, None).bytes, vec![(1, 20 * MIB)]);
    // Only the heaps the images live in are judged.
    assert!(Pressure::of(Some(&two), 0b01, &none, &none, 0, None).bytes.is_empty());
    assert_eq!(Pressure::of(Some(&two), 0b10, &none, &none, 0, None).bytes, vec![(1, 20 * MIB)]);
    // Both over: both named, in heap order.
    let both = [(90 * MIB, 100 * MIB), (95 * MIB, 100 * MIB)];
    assert_eq!(Pressure::of(Some(&both), 0b11, &none, &none, 0, None).bytes, vec![(0, 15 * MIB), (1, 20 * MIB)]);
    // A usage under the room is zero net use, never a wrap.
    assert!(Pressure::of(Some(&heaps), 1, &arr(&[(0, 200 * MIB)]), &none, 0, None).bytes.is_empty());
}

#[test]
fn a_missing_or_empty_budget_report_is_the_named_fallback_and_the_count_rule_still_runs() {
    let none = arr(&[]);
    // No VK_EXT_memory_budget: unreported, no byte rule.
    let p = Pressure::of(None, 1, &none, &none, 0, Some(4096));
    assert!(p.unreported && p.bytes.is_empty() && !p.any());
    // A report where the heaps the images live in have budget 0: unreported too.
    let p = Pressure::of(Some(&[(50 * MIB, 0), (10 * MIB, 100 * MIB)]), 0b01, &none, &none, 0, None);
    assert!(p.unreported && p.bytes.is_empty());
    // A heap with a budget among the held ones: reported (the budget-0 heap is skipped, not judged).
    let p = Pressure::of(Some(&[(50 * MIB, 0), (95 * MIB, 100 * MIB)]), 0b11, &none, &none, 0, None);
    assert!(!p.unreported);
    assert_eq!(p.bytes, vec![(1, 20 * MIB)]);
    // Nothing held: nothing to judge, so nothing unreported either.
    let p = Pressure::of(None, 0, &none, &none, 0, None);
    assert!(!p.unreported && !p.any());
    // The count rule alone, with no budget report: cap 32 (maxMemoryAllocationCount 64): high mark 28, target 24.
    let p = Pressure::of(None, 1, &none, &none, 28, Some(32));
    assert!(p.unreported);
    assert_eq!(p.count, 4);
    assert_eq!(Pressure::of(None, 1, &none, &none, 27, Some(32)).count, 0, "one under the high mark");
    assert_eq!(Pressure::of(None, 1, &none, &none, 32, Some(32)).count, 8);
    assert_eq!(Pressure::of(None, 1, &none, &none, 100, None).count, 0, "no limit reported: no count rule");
    // The images' share of the count is half the device's limit, at least 1.
    assert_eq!(memplace::image_allocation_cap(4096), 2048);
    assert_eq!(memplace::image_allocation_cap(64), 32);
    assert_eq!(memplace::image_allocation_cap(1), 1);
    assert_eq!(memplace::image_allocation_cap(u32::MAX), u32::MAX / 2);
    let c = u64::from(u32::MAX / 2);
    assert_eq!(u64::from(Pressure::of(None, 1, &none, &none, u32::MAX / 2, Some(u32::MAX / 2)).count), c - c * 3 / 4, "no overflow at the largest limit");
}

fn cand(base: u64, flip: u64, bytes: u64, heap: u32, dedicated: bool) -> Cand {
    Cand { base, flip, bytes, heap, dedicated }
}

#[test]
fn the_least_recently_used_go_first_until_the_target_is_met_and_ties_go_by_base() {
    let p = Pressure { bytes: vec![(0, 3 * MIB)], count: 0, unreported: false };
    // Stamps 1..6, 1 MiB each, handed in a shuffled order.
    let list = vec![cand(60, 6, MIB, 0, false), cand(30, 3, MIB, 0, false), cand(10, 1, MIB, 0, false), cand(50, 5, MIB, 0, false), cand(20, 2, MIB, 0, false), cand(40, 4, MIB, 0, false)];
    assert_eq!(pick_cold(list, &p), vec![10, 20, 30]);
    // Equal stamps: by base.
    let list = vec![cand(7, 2, MIB, 0, false), cand(5, 2, MIB, 0, false), cand(6, 2, MIB, 0, false), cand(1, 9, MIB, 0, false)];
    assert_eq!(pick_cold(list, &p), vec![5, 6, 7]);
    // A larger image meets the target alone.
    let list = vec![cand(1, 1, 4 * MIB, 0, false), cand(2, 2, MIB, 0, false)];
    assert_eq!(pick_cold(list, &p), vec![1]);
    // An image of another heap serves nothing; the pressed heap's images are taken in turn.
    let list = vec![cand(1, 1, 8 * MIB, 1, false), cand(2, 2, 2 * MIB, 0, false), cand(3, 3, 2 * MIB, 0, false)];
    assert_eq!(pick_cold(list, &p), vec![2, 3]);
    // Nothing pressed: nothing picked. Not enough cold images: all that serve it are picked.
    assert!(pick_cold(vec![cand(1, 1, MIB, 0, false)], &Pressure::default()).is_empty());
    assert_eq!(pick_cold(vec![cand(1, 1, MIB, 0, false), cand(2, 2, MIB, 0, false)], &p), vec![1, 2]);
    assert!(pick_cold(Vec::new(), &p).is_empty());
}

#[test]
fn two_pressed_heaps_are_each_served_by_their_own_images() {
    let p = Pressure { bytes: vec![(0, MIB), (1, 2 * MIB)], count: 0, unreported: false };
    let list = vec![cand(1, 1, MIB, 1, false), cand(2, 2, MIB, 0, false), cand(3, 3, MIB, 1, false), cand(4, 4, MIB, 0, false), cand(5, 5, MIB, 1, false)];
    assert_eq!(pick_cold(list, &p), vec![1, 2, 3]);
}

#[test]
fn the_count_rule_takes_only_images_with_an_allocation_of_their_own() {
    let p = Pressure { bytes: Vec::new(), count: 2, unreported: false };
    // A range of a block frees no allocation until its block is idle: it never serves the count.
    let list = vec![cand(1, 1, MIB, 0, false), cand(2, 2, MIB, 0, true), cand(3, 3, MIB, 0, false), cand(4, 4, MIB, 0, true), cand(5, 5, MIB, 0, true)];
    assert_eq!(pick_cold(list, &p), vec![2, 4]);
    // An image with its own allocation in a pressed heap serves both.
    let both = Pressure { bytes: vec![(0, 3 * MIB)], count: 1, unreported: false };
    let list = vec![cand(1, 1, MIB, 0, true), cand(2, 2, MIB, 0, false), cand(3, 3, MIB, 0, false), cand(4, 4, MIB, 0, false)];
    assert_eq!(pick_cold(list, &both), vec![1, 2, 3], "the first meets the count and a third of the bytes");
}

#[test]
fn one_flip_picks_at_most_512_mib_and_an_image_larger_than_that_goes_alone() {
    let p = Pressure { bytes: vec![(0, 4 * GIB)], count: 0, unreported: false };
    let list: Vec<Cand> = (1..=5).map(|n| cand(n, n, 200 * MIB, 0, false)).collect();
    assert_eq!(pick_cold(list, &p), vec![1, 2], "400 MiB; a third would pass 512");
    // 300 + 300 is over the cap: one; a later, smaller image that fits is taken.
    let list = vec![cand(1, 1, 300 * MIB, 0, false), cand(2, 2, 300 * MIB, 0, false), cand(3, 3, 100 * MIB, 0, false)];
    assert_eq!(pick_cold(list, &p), vec![1, 3]);
    // Larger than the cap: alone, first.
    let list = vec![cand(1, 1, GIB, 0, false), cand(2, 2, MIB, 0, false)];
    assert_eq!(pick_cold(list, &p), vec![1]);
    // Larger than the cap but not first: it waits for a flip where it is first.
    let list = vec![cand(1, 1, MIB, 0, false), cand(2, 2, GIB, 0, false), cand(3, 3, MIB, 0, false)];
    assert_eq!(pick_cold(list, &p), vec![1, 3]);
}

#[test]
fn a_clean_texture_may_go_and_each_thing_that_makes_its_contents_more_than_the_guest_bytes_keeps_it() {
    let stamp = Some(Used { flip: 1, tick: 0 });
    let clean = Facts { stamp, ..Facts::default() };
    assert_eq!(evictable(&entry(1, 1), &clean), Ok(()));
    let with = |f: &dyn Fn(&mut Entry)| {
        let mut e = entry(1, 1);
        f(&mut e);
        evictable(&e, &clean)
    };
    assert_eq!(with(&|e| e.made = Made::Color), Err("evict_not_texture"));
    assert_eq!(with(&|e| e.made = Made::Depth), Err("evict_not_texture"));
    assert_eq!(with(&|e| e.range = None), Err("evict_no_guest_range"));
    assert_eq!(with(&|e| e.native_made = true), Err("evict_native_made"));
    assert_eq!(with(&|e| e.prior_shape_wrote = true), Err("evict_prior_shape_wrote"));
    assert_eq!(with(&|e| e.bound_writer = Some((1, 2))), Err("evict_bound_writer"));
    assert_eq!(with(&|e| e.metadata = true), Err("evict_metadata"));
    assert_eq!(with(&|e| e.dcc = true), Err("evict_metadata"));
    assert_eq!(with(&|e| e.saved_gpu = true), Err("evict_saved_gpu"));
    assert_eq!(with(&|e| e.created_holes = true), Err("evict_created_holes"));
    assert_eq!(with(&|e| e.alias_holes = AliasHoles::of([(0, 0)])), Err("evict_alias_holes"));
    assert_eq!(with(&|e| e.pending.push("x".into())), Err("evict_pending_holes"));
    assert_eq!(with(&|e| e.deferred.push("x".into())), Err("evict_deferred_holes"));
    assert_eq!(with(&|e| e.incomplete = true), Err("evict_incomplete"));
    assert_eq!(with(&|e| e.stale = true), Err("evict_stale"));
    assert_eq!(with(&|e| e.stencil = Some((0x10, 0x10))), Err("evict_stencil_plane"));
    let by = |f: Facts| evictable(&entry(1, 1), &Facts { stamp, ..f });
    assert_eq!(by(Facts { attempted: true, ..Facts::default() }), Err("evict_fetched_for_writing"));
    assert_eq!(by(Facts { recorded: true, ..Facts::default() }), Err("evict_write_recorded"));
    assert_eq!(by(Facts { refused: true, ..Facts::default() }), Err("evict_writer_refused"));
    assert_eq!(by(Facts { stencil_linked: true, ..Facts::default() }), Err("evict_stencil_plane"));
    assert_eq!(by(Facts { parked: true, ..Facts::default() }), Err("evict_parked"));
    assert_eq!(by(Facts { overlapped: true, ..Facts::default() }), Err("evict_overlapped"));
    assert_eq!(evictable(&entry(1, 1), &Facts::default()), Err("evict_no_stamp"));
}

#[test]
fn an_image_is_cold_after_a_flip_without_a_hand_out_and_once_the_calls_that_could_hold_it_are_gone() {
    let u = |flip, tick| Used { flip, tick };
    // Handed out in flip 5: hot in flips 5 and 6 (this and the last), cold from 7.
    assert!(!cold(u(5, 0), 5, None));
    assert!(!cold(u(5, 0), 6, None));
    assert!(cold(u(5, 0), 7, None));
    assert!(cold(u(0, 0), 2, None));
    assert!(!cold(u(u64::MAX, 0), u64::MAX, None), "no overflow");
    // A call that began at or before the hand-out and still runs keeps it hot; a call that began after, or none, does not.
    let f = Flight::default();
    f.enter(0);
    let t = f.now();
    assert!(!cold(u(1, t), 9, Some(&f)), "the call that handed it out has not left");
    f.leave(0);
    assert!(cold(u(1, t), 9, Some(&f)));
    f.enter(1);
    assert!(cold(u(1, t), 9, Some(&f)), "a call that began after the hand-out cannot hold what that call took");
    f.leave(1);
}

// ---------------------------------------------------------------------------------------------
// The store's flip
// ---------------------------------------------------------------------------------------------

#[test]
fn under_budget_nothing_is_evicted_and_nothing_is_handed_to_a_reaper() {
    let dev = Dev::new(4096, 64 * MIB);
    let mut s = store();
    for n in 1..=6 {
        add(&mut s, &dev, n, 0, req(MIB), n);
    }
    s.retirement.reaps = 20;
    // 50 % of the budget in use, net of the room: three flips.
    let room = room_of(&s);
    let r = Rep::one(room + 20 * MIB, 40 * MIB);
    let gate = Gate::open();
    for _ in 0..3 {
        let p = s.reap_with(&gate, &r);
        assert_eq!(p, Pass::default());
    }
    assert_eq!(s.active.surfaces.len(), 6);
    assert!(s.retirement.doomed.is_empty() && s.retirement.evict.ready.is_empty());
    assert!(s.retirement.evict.reaper.is_none(), "no thread was made");
    assert_eq!(s.retirement.evict.uses.len(), 6);
    finish(s, &dev);
}

#[test]
fn a_replay_store_never_evicts() {
    let dev = Dev::new(4096, 64 * MIB);
    let mut s = store();
    s.retirement.live_retire = false;
    for n in 1..=6 {
        add(&mut s, &dev, n, 0, req(MIB), 0);
    }
    s.retirement.reaps = 20;
    let room = room_of(&s);
    // Far over budget: nothing is picked, nothing is made.
    let p = s.reap_with(&Gate::open(), &Rep::one(room + 400 * MIB, 40 * MIB));
    assert_eq!(p, Pass::default());
    assert_eq!(s.active.surfaces.len(), 6);
    assert!(s.retirement.doomed.is_empty() && s.retirement.evict.reaper.is_none());
    // A replay store keeps no stamps either.
    s.stamp_use(base_of(1));
    assert_eq!(s.retirement.evict.uses.len(), 6, "the stamps were those the test made");
    s.retirement.evict.uses.clear();
    s.stamp_use(base_of(1));
    assert!(s.retirement.evict.uses.is_empty());
    finish(s, &dev);
}

#[test]
fn a_live_store_stamps_the_flip_and_the_tick_of_each_hand_out() {
    let mut s = store();
    s.retirement.reaps = 7;
    s.stamp_use(0x40);
    assert_eq!(s.retirement.evict.uses[&0x40], Used { flip: 7, tick: 0 });
    let f = Arc::new(Flight::default());
    f.enter(0);
    s.retirement.flight = Some(f.clone());
    s.retirement.reaps = 9;
    s.stamp_use(0x40);
    assert_eq!(s.retirement.evict.uses[&0x40], Used { flip: 9, tick: f.now() });
    assert_eq!(s.retirement.evict.uses.len(), 1);
}

#[test]
fn over_budget_the_least_recently_used_cold_textures_are_retired_to_the_target_and_nothing_is_freed_that_flip() {
    let dev = Dev::new(4096, 64 * MIB);
    let mut s = store();
    // Flips 1..6, 1 MiB each, handed in a shuffled order; reap_retired makes the flip 21 below.
    for n in [3, 1, 6, 4, 2, 5] {
        add(&mut s, &dev, n, 0, req(MIB), n);
    }
    s.retirement.reaps = 20;
    let room = room_of(&s);
    assert_eq!(room, 10 * MIB, "a 16 MiB block holds six 1 MiB images");
    // 35 of 40 MiB net: over the high mark (34), down to the low mark (30) is 5 MiB.
    let r = Rep::one(room + 35 * MIB, 40 * MIB);
    let p = s.reap_with(&Gate::open(), &r);
    assert_eq!(p.pressure.bytes, vec![(0, 5 * MIB)]);
    assert_eq!(p.picked, (1..=5).map(base_of).collect::<Vec<_>>(), "stamps 1 to 5, the least recently used first");
    assert!(!p.nothing_cold);
    assert_eq!(s.active.surfaces.keys().copied().collect::<Vec<_>>(), vec![base_of(6)]);
    assert_eq!(s.retirement.doomed.len(), 5, "the images wait for the gate like any retired image");
    assert_eq!(s.retirement.evict.uses.keys().copied().collect::<Vec<_>>(), vec![base_of(6)], "the stamps of what went are gone");
    assert_eq!(p.sent, 0);
    assert!(s.retirement.evict.reaper.is_none(), "nothing was handed to a reaper in the flip that picked");
    assert_eq!(dev.allocations(), 1);
    finish(s, &dev);
}

#[test]
fn the_picks_already_on_their_way_back_are_not_picked_again() {
    let dev = Dev::new(4096, 64 * MIB);
    let mut s = store();
    for n in 1..=6 {
        add(&mut s, &dev, n, 0, req(MIB), n);
    }
    s.retirement.reaps = 20;
    let room = room_of(&s);
    let r = Rep::one(room + 35 * MIB, 40 * MIB);
    let gate = Gate::open();
    assert_eq!(s.reap_with(&gate, &r).picked.len(), 5);
    // The device still reports the same use (nothing has been freed yet): the five retired images count as coming back, 35 - 5 = 30.
    let p = s.reap_with(&gate, &r);
    assert!(!p.pressure.any(), "the retired images' 5 MiB is already on its way: {p:?}");
    assert!(p.picked.is_empty());
    assert_eq!(s.active.surfaces.len(), 1);
    finish(s, &dev);
}

#[test]
fn an_image_an_incomplete_epoch_uses_is_never_released_and_a_hot_one_neither() {
    let dev = Dev::new(4096, 64 * MIB);
    let mut s = store();
    for n in 1..=6 {
        add(&mut s, &dev, n, 0, req(MIB), n);
    }
    s.retirement.reaps = 20;
    let room = room_of(&s);
    let r = Rep::one(room + 35 * MIB, 40 * MIB);
    // Image 1 (the oldest) is still in a queue's batch; image 2 was handed out in the last flip; image 3 was handed out by a call that still runs.
    let gate = Gate::open();
    gate.closed.borrow_mut().insert(1);
    s.retirement.evict.uses.get_mut(&base_of(2)).unwrap().flip = 20;
    let f = Arc::new(Flight::default());
    f.enter(0);
    s.retirement.evict.uses.get_mut(&base_of(3)).unwrap().tick = f.now();
    s.retirement.flight = Some(f.clone());
    let p = s.reap_with(&gate, &r);
    assert!(!p.picked.contains(&base_of(1)), "its epoch is incomplete");
    assert!(!p.picked.contains(&base_of(2)), "handed out in the last flip");
    assert!(!p.picked.contains(&base_of(3)), "a call that began before the hand-out is still running");
    assert_eq!(p.picked, vec![base_of(4), base_of(5), base_of(6)], "everything else cold, short of the target (the rest is held)");
    assert_eq!(s.retirement.evict.kept["evict_hot"], 2);
    assert_eq!(s.retirement.evict.kept["evict_in_use_by_a_queue"], 1);
    finish(s, &dev);
}

#[test]
fn images_that_hold_more_than_the_guest_bytes_are_kept_and_named_when_the_device_is_short() {
    let dev = Dev::new(4096, 64 * MIB);
    let mut s = store();
    for n in 1..=6 {
        add(&mut s, &dev, n, 0, req(MIB), n);
    }
    s.active.surfaces.get_mut(&base_of(1)).unwrap().native_made = true;
    s.active.surfaces.get_mut(&base_of(2)).unwrap().created_holes = true;
    // A recorded write also books the fetch for writing (the ledger's attempted set).
    s.contents.ledger.record_levels(base_of(3), 0, 0, (0, 1));
    s.contents.ledger.recorded.insert((base_of(4), 0, 0));
    s.contents.ledger.refused.insert((base_of(5), 0, 0));
    s.retirement.reaps = 20;
    let room = room_of(&s);
    let p = s.reap_with(&Gate::open(), &Rep::one(room + 38 * MIB, 40 * MIB));
    assert_eq!(p.picked, vec![base_of(6)], "the only clean texture");
    assert_eq!(s.retirement.evict.kept["evict_native_made"], 1);
    assert_eq!(s.retirement.evict.kept["evict_created_holes"], 1);
    assert_eq!(s.retirement.evict.kept["evict_fetched_for_writing"], 1);
    assert_eq!(s.retirement.evict.kept["evict_write_recorded"], 1);
    assert_eq!(s.retirement.evict.kept["evict_writer_refused"], 1);
    finish(s, &dev);
}

#[test]
fn pressure_with_nothing_cold_is_counted_and_image_creation_keeps_its_own_stop() {
    let dev = Dev::new(4096, 64 * MIB);
    let mut s = store();
    for n in 1..=3 {
        add(&mut s, &dev, n, 0, req(MIB), 20);
    }
    s.retirement.reaps = 20;
    let room = room_of(&s);
    let p = s.reap_with(&Gate::open(), &Rep::one(room + 39 * MIB, 40 * MIB));
    assert!(p.pressure.any() && p.picked.is_empty() && p.nothing_cold);
    assert_eq!(s.active.surfaces.len(), 3);
    finish(s, &dev);
}

#[test]
fn the_count_rule_releases_only_images_with_their_own_allocation_down_to_three_quarters_of_the_cap() {
    // maxMemoryAllocationCount 64: the images' cap is 32, high mark 28, target 24.
    let dev = Dev::new(64, 64 * GIB);
    let mut s = store();
    // Two block images (one allocation) with the oldest stamps, 28 of their own: 29 allocations.
    add(&mut s, &dev, 100, 0, req(MIB), 0);
    add(&mut s, &dev, 101, 0, req(MIB), 0);
    for n in 1..=28 {
        add(&mut s, &dev, n, 0, own(MIB), n);
    }
    assert_eq!(dev.allocations(), 29);
    s.retirement.reaps = 50;
    let r = Rep { heaps: Some(vec![(GIB, 40 * GIB)]), ty_heap: vec![0], max: Some(64) };
    let p = s.reap_with(&Gate::open(), &r);
    assert_eq!(p.pressure.count, 5);
    assert!(p.pressure.bytes.is_empty());
    assert_eq!(p.picked, (1..=5).map(base_of).collect::<Vec<_>>());
    assert!(s.active.surfaces.contains_key(&base_of(100)) && s.active.surfaces.contains_key(&base_of(101)), "a range of a block frees no allocation");
    finish(s, &dev);
}

#[test]
fn with_no_budget_report_the_count_rule_alone_runs_and_the_fallback_is_named() {
    let dev = Dev::new(64, 64 * GIB);
    for heaps in [None, Some(vec![(30 * GIB, 0)])] {
        let mut s = store();
        for n in 1..=28 {
            add(&mut s, &dev, n, 0, own(MIB), n);
        }
        add(&mut s, &dev, 100, 0, req(MIB), 0);
        s.retirement.reaps = 50;
        let p = s.reap_with(&Gate::open(), &Rep { heaps, ty_heap: vec![0], max: Some(64) });
        assert!(p.pressure.unreported && p.pressure.bytes.is_empty());
        assert_eq!(p.pressure.count, 5);
        assert_eq!(p.picked.len(), 5);
        finish(s, &dev);
    }
    // No pressure and no report: unreported is named, nothing happens.
    let mut s = store();
    add(&mut s, &dev, 1, 0, own(MIB), 1);
    s.retirement.reaps = 50;
    let p = s.reap_with(&Gate::open(), &Rep { heaps: None, ty_heap: vec![0], max: Some(64) });
    assert!(p.pressure.unreported && p.picked.is_empty() && p.sent == 0);
    finish(s, &dev);
}

#[test]
fn an_evicted_image_is_freed_only_after_its_epoch_completes_and_on_the_reaper() {
    let dev = Dev::new(4096, 64 * MIB);
    let mut s = store();
    for n in 1..=6 {
        add(&mut s, &dev, n, 0, req(MIB), n);
    }
    let rx = reaper_on(&mut s, &dev);
    s.retirement.reaps = 20;
    let room = room_of(&s);
    let gate = Gate::open();
    let p = s.reap_with(&gate, &Rep::one(room + 35 * MIB, 40 * MIB));
    assert_eq!(p.picked.len(), 5);
    // The images are retired at flip 21. With no flight the grace is two flips: flip 22 frees nothing.
    let calm = Rep::one(0, 40 * MIB);
    s.reap_with(&gate, &calm);
    assert!(rx.try_recv().is_err());
    // Flip 23: the grace is over, but a queue still has the images in a batch: nothing is handed off, nothing freed.
    gate.all.set(false);
    let p = s.reap_with(&gate, &calm);
    assert_eq!(p.sent, 0);
    assert_eq!(s.retirement.doomed.len(), 5);
    assert!(s.retirement.evict.reaper.is_none(), "no job, no thread");
    assert_eq!(dev.allocations(), 1);
    // The epoch completes: the gate forgets them and they go to the reaper, and the free runs on its thread.
    gate.all.set(true);
    let p = s.reap_with(&gate, &calm);
    assert_eq!(p.sent, 5);
    assert_eq!(p.idle, Some(Idle::KeepOne));
    let (thread, mut images, idle) = recv(&rx);
    assert_ne!(thread, std::thread::current().id(), "the free ran off the flip's thread");
    images.sort_unstable();
    assert_eq!(images, vec![1, 2, 3, 4, 5]);
    assert_eq!(idle, Idle::KeepOne);
    let mut forgot = gate.forgot.borrow().clone();
    forgot.sort_unstable();
    assert_eq!(forgot, vec![1, 2, 3, 4, 5], "the gate forgot each image before it went");
    assert!(s.retirement.doomed.is_empty());
    finish(s, &dev);
    assert_eq!(dev.allocations(), 0, "the block went back with its last image");
}

#[test]
fn a_flip_hands_the_reaper_at_most_256_mib_and_one_larger_image_goes_alone() {
    let dev = Dev::new(4096, 64 * GIB);
    let mut s = store();
    let rx = reaper_on(&mut s, &dev);
    // Four retired 100 MiB images (their own allocations), all past their grace and done.
    for n in 1..=4 {
        let mut d = dev.clone();
        s.active.placer.place(&mut d, img(n), 0, own(100 * MIB)).unwrap();
        s.retirement.doomed.push((entry(base_of(n), n), 0, false));
    }
    s.retirement.reaps = 9;
    let gate = Gate::open();
    let calm = Rep::one(0, 40 * GIB);
    assert_eq!(s.reap_with(&gate, &calm).sent, 2, "200 MiB; a third would pass 256");
    assert_eq!(recv(&rx).1.len(), 2);
    assert_eq!(s.retirement.evict.ready.len(), 2);
    assert_eq!(s.reap_with(&gate, &calm).sent, 2, "the rest next flip");
    assert_eq!(recv(&rx).1.len(), 2);
    assert!(s.retirement.evict.ready.is_empty());
    // One image larger than the cap goes alone, with the next waiting.
    for (n, size) in [(5, 300 * MIB), (6, 10 * MIB)] {
        let mut d = dev.clone();
        s.active.placer.place(&mut d, img(n), 0, own(size)).unwrap();
        s.retirement.doomed.push((entry(base_of(n), n), 0, false));
    }
    assert_eq!(s.reap_with(&gate, &calm).sent, 1);
    assert_eq!(recv(&rx).1, vec![5]);
    assert_eq!(s.reap_with(&gate, &calm).sent, 1);
    assert_eq!(recv(&rx).1, vec![6]);
    finish(s, &dev);
    assert_eq!(dev.allocations(), 0);
}

#[test]
fn ending_the_store_drains_every_batch_the_reaper_was_handed_before_it_returns() {
    let dev = Dev::new(4096, 64 * GIB);
    let mut s = store();
    let rx = reaper_on(&mut s, &dev);
    for n in 1..=6 {
        let mut d = dev.clone();
        s.active.placer.place(&mut d, img(n), 0, own(150 * MIB)).unwrap();
        s.retirement.doomed.push((entry(base_of(n), n), 0, false));
    }
    s.retirement.reaps = 9;
    let gate = Gate::open();
    let calm = Rep::one(0, 40 * GIB);
    for _ in 0..6 {
        s.reap_with(&gate, &calm);
    }
    // Every batch is handed over; the thread has not necessarily run them. The end joins it: all six are freed by then.
    let reaper = s.retirement.evict.reaper.take();
    let Some(Reaper::Thread { tx, join }) = reaper else { panic!("a thread was made") };
    drop(tx);
    join.join().unwrap();
    let freed: usize = rx.try_iter().map(|f| f.1.len()).sum();
    assert_eq!(freed, 6);
    assert_eq!(dev.allocations(), 0);
    assert_eq!(s.retirement.evict.pending.dedicated.load(Ordering::Relaxed), 0, "what the reaper freed is no longer pending");
    assert!(s.retirement.evict.pending.bytes.iter().all(|b| b.load(Ordering::Relaxed) == 0));
    finish(s, &dev);
}

#[test]
fn the_stamps_of_images_that_left_by_other_ways_are_dropped() {
    let dev = Dev::new(4096, 64 * MIB);
    let mut s = store();
    for n in 1..=3 {
        add(&mut s, &dev, n, 0, req(MIB), n);
    }
    for n in 100..300 {
        s.retirement.evict.uses.insert(base_of(n), Used { flip: 1, tick: 0 });
    }
    s.retirement.reaps = 20;
    s.reap_with(&Gate::open(), &Rep::one(0, 40 * MIB));
    assert_eq!(s.retirement.evict.uses.len(), 3, "more stamps than surfaces and a margin: the dead ones go");
    finish(s, &dev);
}

// ---------------------------------------------------------------------------------------------
// The placer's side
// ---------------------------------------------------------------------------------------------

#[test]
fn the_placer_says_what_each_image_takes_what_it_holds_and_what_is_free() {
    let dev = Dev::new(4096, 64 * MIB);
    let p = SharedPlacer::new();
    let mut d = dev.clone();
    p.place(&mut d, img(1), 0, req(MIB)).unwrap();
    p.place(&mut d, img(2), 1, req(2 * MIB)).unwrap();
    p.place(&mut d, img(3), 1, own(3 * MIB)).unwrap();
    let sv = p.survey(&[img(1), img(2), img(3), img(9)]);
    assert_eq!(sv.allocations, 3, "a block of type 0, a block of type 1, one allocation of its own");
    assert_eq!(sv.held_types, 0b11);
    assert_eq!(sv.room, vec![(0, 15 * MIB), (1, 14 * MIB)]);
    assert_eq!(sv.idle_blocks, 0);
    assert_eq!(sv.images, vec![
        Some(PlacedInfo { ty: 0, size: MIB, dedicated: false }),
        Some(PlacedInfo { ty: 1, size: 2 * MIB, dedicated: false }),
        Some(PlacedInfo { ty: 1, size: 3 * MIB, dedicated: true }),
        None,
    ]);
    assert_eq!(p.placed_of(&[img(3), img(9)]), vec![Some(PlacedInfo { ty: 1, size: 3 * MIB, dedicated: true }), None]);
    // A dedicated allocation alone holds its type.
    let q = SharedPlacer::new();
    q.place(&mut d, img(7), 5, own(MIB)).unwrap();
    let sv = q.survey(&[]);
    assert_eq!((sv.held_types, sv.allocations, sv.room.len()), (1 << 5, 1, 0));
    q.free_all(&mut d);
    p.free_all(&mut d);
    assert_eq!(dev.allocations(), 0);
    assert_eq!(p.survey(&[]), Survey::default());
}

#[test]
fn idle_blocks_stay_one_per_type_without_pressure_and_all_go_under_pressure() {
    for (idle, left) in [(Idle::KeepOne, 2), (Idle::FreeAll, 0)] {
        let dev = Dev::new(4096, 64 * MIB);
        let p = SharedPlacer::new();
        let mut d = dev.clone();
        // Type 0: 17 images of 1 MiB fill one 16 MiB block and start a second. Type 1: one image.
        for n in 1..=17 {
            p.place(&mut d, img(n), 0, req(MIB)).unwrap();
        }
        p.place(&mut d, img(50), 1, req(MIB)).unwrap();
        assert_eq!(dev.allocations(), 3);
        // Every image is freed: three idle blocks.
        let dead: Vec<Dead> = (1..=17).chain([50]).map(|n| Dead { image: img(n), memory: vk::DeviceMemory::null(), views: Vec::new(), ty: 0, bytes: MIB, dedicated: false }).collect();
        free_batch(&p, &mut d, &dead, idle, &mut |_| {});
        assert_eq!(dev.allocations(), left, "{idle:?}");
        assert_eq!(p.allocations() as usize, left);
        p.free_all(&mut d);
    }
}

#[test]
fn blocks_that_hold_an_image_stay_whatever_the_idle_rule_is() {
    let dev = Dev::new(4096, 64 * MIB);
    let p = SharedPlacer::new();
    let mut d = dev.clone();
    for n in 1..=17 {
        p.place(&mut d, img(n), 0, req(MIB)).unwrap();
    }
    // The second block's one image stays; the first block's 16 go.
    let dead: Vec<Dead> = (1..=16).map(|n| Dead { image: img(n), memory: vk::DeviceMemory::null(), views: Vec::new(), ty: 0, bytes: MIB, dedicated: false }).collect();
    free_batch(&p, &mut d, &dead, Idle::FreeAll, &mut |_| {});
    assert_eq!(dev.allocations(), 1);
    assert_eq!(p.survey(&[img(17)]).images, vec![Some(PlacedInfo { ty: 0, size: MIB, dedicated: false })]);
    p.free_all(&mut d);
}

#[test]
fn the_destroy_runs_between_the_detach_and_the_range_coming_back_and_a_reused_handle_keeps_its_own_book() {
    let dev = Dev::new(4096, 64 * MIB);
    let p = SharedPlacer::new();
    let mut d = dev.clone();
    p.place(&mut d, img(1), 0, req(MIB)).unwrap();
    let dead = vec![Dead { image: img(1), memory: vk::DeviceMemory::null(), views: Vec::new(), ty: 0, bytes: MIB, dedicated: false }];
    let probe = p.clone();
    let mut steps = Vec::new();
    free_batch(&p, &mut d.clone(), &dead, Idle::KeepOne, &mut |x| {
        // The image is being destroyed: its book is detached, its range is not free yet, and Vulkan may give its handle to a new image.
        steps.push(probe.survey(&[x.image]));
        let mut d2 = dev.clone();
        probe.place(&mut d2, x.image, 0, req(MIB)).unwrap();
    });
    assert_eq!(steps[0].images, vec![None], "detached before the destroy");
    assert_eq!(steps[0].room[0].1, 15 * MIB, "the range is still reserved during the destroy");
    let after = p.survey(&[img(1)]);
    assert_eq!(after.images, vec![Some(PlacedInfo { ty: 0, size: MIB, dedicated: false })], "the new image's book is its own");
    assert_eq!(after.room[0].1, 15 * MIB, "the old range came back and the new image took one");
    p.free_all(&mut d);
}

#[test]
fn memory_the_placer_did_not_place_is_freed_on_the_device_by_its_handle() {
    let dev = Dev::new(4096, 64 * MIB);
    let p = SharedPlacer::new();
    let mut d = dev.clone();
    let m = d.allocate(0, MIB, None).unwrap();
    let dead = vec![Dead { image: img(77), memory: m, views: Vec::new(), ty: 0, bytes: 0, dedicated: false }];
    assert_eq!(dev.allocations(), 1);
    free_batch(&p, &mut d, &dead, Idle::FreeAll, &mut |_| {});
    assert_eq!(dev.allocations(), 0);
}

#[test]
fn a_dedicated_allocation_is_freed_when_given_back_and_the_count_falls() {
    let dev = Dev::new(4096, 64 * GIB);
    let p = SharedPlacer::new();
    let mut d = dev.clone();
    p.place(&mut d, img(1), 0, own(MIB)).unwrap();
    p.place(&mut d, img(2), 0, own(MIB)).unwrap();
    assert_eq!(p.allocations(), 2);
    let dead = vec![Dead { image: img(1), memory: vk::DeviceMemory::null(), views: Vec::new(), ty: 0, bytes: MIB, dedicated: true }];
    free_batch(&p, &mut d, &dead, Idle::KeepOne, &mut |_| {});
    assert_eq!((p.allocations(), dev.allocations()), (1, 1));
    p.free_all(&mut d);
}

use crate::gpu::native_frame::images::sparse::bind::ImageGeom;
use crate::gpu::native_frame::images::sparse::host::{HostBinder, SharedBinder, StoreBinder};
use crate::gpu::native_frame::images::sparse::units::{self, LevelGeom};
use crate::gpu::native_frame::images::sparse::{self, FormatSparse, SparseId};

const BASE: u64 = 0x10_0000;

/// 40x24 RGBA8, 3 mips, `layers` layers, and the sparse facts of a device whose block is 128x128 texels (the whole level in the tail).
fn small(layers: u32) -> (NativeLayout, FormatSparse) {
    let layout = NativeLayout::for_game(&SurfaceDesc { sw_mode: 9, format: 56, width: 40, height: 24, levels: 3, slices: layers, linear_pitch: None }).unwrap();
    let fs = FormatSparse { granularity: [128, 128, 1], flags: vk::SparseImageFormatFlags::empty(), first_tail_lod: 0, tail_size: 0x1_0000, tail_offset: 0, tail_stride: 0x1_0000 };
    (layout, fs)
}

fn geom_of(l: &NativeLayout, f: &FormatSparse, layers: u32) -> ImageGeom {
    ImageGeom { levels: LevelGeom::of(l), mip_levels: 3, array_layers: layers, aspect: 1, fs: *f, block_bytes: 0x1_0000, memory_type: 0, compressed: false, block_mode: units::block_mode(l, f), extra: units::Aspects::default(), vk: crate::gpu::native_frame::images::sparse::bindcheck::VkFacts::for_levels(&LevelGeom::of(l)) }
}

// ---------------------------------------------------------------------------------------------
// The evict gating of a retired sparse image
// ---------------------------------------------------------------------------------------------

/// A bind sink whose timeline the test moves: a bind value is handed out per queued op, and `done` is what the device has executed.
#[derive(Default)]
struct Timeline {
    queued: std::sync::atomic::AtomicU64,
    done: std::sync::atomic::AtomicU64,
}

impl sparse::bind::BindSink for Arc<Timeline> {
    fn queue_bind(&self, _op: crate::gpu::native_frame::submit::binds::ImageBindOp) -> Result<u64, &'static str> {
        Ok(self.queued.fetch_add(1, std::sync::atomic::Ordering::SeqCst) + 1)
    }
    fn submit_binds(&self) -> Result<(), &'static str> {
        Ok(())
    }
    fn bind_done(&self) -> u64 {
        self.done.load(std::sync::atomic::Ordering::SeqCst)
    }
    fn grow(&self, _t: u32, _c: u32, _b: u64) -> bool {
        true
    }
}

/// A retired sparse image is not destroyed until the bind timeline has passed the value its unbinds were queued at (a bind that names a destroyed image is
/// invalid): `sparse_unbind_pending` says so, and the reaper's hand-off sends the ready plain images first and the waiting one only once the timeline has
/// passed. A retired plain image is never held (must change nothing).
#[test]
fn a_retired_sparse_image_is_handed_to_the_reaper_only_after_its_unbinds_have_passed() {
    let (l, f) = small(2);
    let t = Arc::new(Timeline::default());
    let shared: SharedBinder = Arc::new(Mutex::new(HostBinder::new(t.clone())));
    let (sparse_img, id) = (vk::Image::from_raw(7), SparseId(1));
    let units0 = units::units_of(&l, BASE, 2, 3, &[], &f).unwrap();
    let (geom, bm) = (LevelGeom::of(&l), units::block_mode(&l, &f));
    let parts = sparse::make::initial_parts(&units0, &|p| units::place_of(p, &f, &geom, 0x1_0000, true, bm));
    {
        let mut h = shared.lock();
        h.register(id, sparse_img, geom_of(&l, &f, 2));
        h.set_residency(sparse_img, &parts).unwrap();
    }
    let dev = Dev::new(4096, 64 * GIB);
    let mut s = store();
    s.sparse.host = Some(shared);
    let rx = reaper_on(&mut s, &dev);
    // Image 7 is sparse and retired; image 8 is a plain image retired with it (both past their grace and passed by the gate).
    let mut e = entry(base_of(7), 7);
    e.sparse = Some(id);
    s.retirement.doomed.push((e, 0, false));
    let mut d = dev.clone();
    s.active.placer.place(&mut d, img(8), 0, own(MIB)).unwrap();
    s.retirement.doomed.push((entry(base_of(8), 8), 0, false));
    s.retirement.reaps = 9;
    let gate = Gate::open();
    let calm = Rep::one(0, 40 * GIB);
    assert!(!s.sparse_unbind_pending(img(8)), "a plain image is never held");
    assert_eq!(s.reap_with(&gate, &calm).sent, 1, "the plain image goes, the sparse one waits for its unbinds");
    assert_eq!(recv(&rx).1, vec![8]);
    let v = *s.sparse.retiring.get(&sparse_img).expect("the unbinds were queued at a value");
    assert!(v > 0 && s.sparse_unbind_pending(img(7)), "the timeline has not passed {v}");
    assert_eq!(s.retirement.evict.ready.len(), 1, "the sparse image waits in the ready list");
    // The timeline reaches the value one short: still waiting. A flip hands nothing.
    t.done.store(v - 1, std::sync::atomic::Ordering::SeqCst);
    assert_eq!(s.reap_with(&gate, &calm).sent, 0);
    assert!(s.sparse_unbind_pending(img(7)) && s.sparse.retiring.contains_key(&sparse_img));
    // The timeline passes it: the image goes to the reaper and the wait is forgotten.
    t.done.store(v, std::sync::atomic::Ordering::SeqCst);
    assert_eq!(s.reap_with(&gate, &calm).sent, 1);
    assert_eq!(recv(&rx).1, vec![7]);
    assert!(!s.sparse_unbind_pending(img(7)) && s.sparse.retiring.is_empty());
    finish(s, &dev);
}

/// The wait of a retired sparse image holds nothing of the others: the ready list is ordered plain images first, the waiting ones after, and the byte cap
/// of a flip counts only what is sent.
#[test]
fn a_waiting_sparse_image_does_not_hold_the_plain_images_behind_it() {
    let dev = Dev::new(4096, 64 * GIB);
    let mut s = store();
    let rx = reaper_on(&mut s, &dev);
    // The sparse image is first in the ready list, with two plain images behind it.
    let (image, id) = (vk::Image::from_raw(7), SparseId(1));
    let t = Arc::new(Timeline::default());
    t.done.store(0, std::sync::atomic::Ordering::SeqCst);
    let shared: SharedBinder = Arc::new(Mutex::new(HostBinder::new(t.clone())));
    let (l, f) = small(1);
    let units0 = units::units_of(&l, BASE, 1, 3, &[], &f).unwrap();
    let (geom, bm) = (LevelGeom::of(&l), units::block_mode(&l, &f));
    let parts = sparse::make::initial_parts(&units0, &|p| units::place_of(p, &f, &geom, 0x1_0000, true, bm));
    {
        let mut h = shared.lock();
        h.register(id, image, geom_of(&l, &f, 1));
        h.set_residency(image, &parts).unwrap();
    }
    s.sparse.host = Some(shared);
    let mut e = entry(base_of(7), 7);
    e.sparse = Some(id);
    s.retirement.doomed.push((e, 0, false));
    for n in [8u64, 9] {
        let mut d = dev.clone();
        s.active.placer.place(&mut d, img(n), 0, own(MIB)).unwrap();
        s.retirement.doomed.push((entry(base_of(n), n), 0, false));
    }
    s.retirement.reaps = 9;
    let sent = s.reap_with(&Gate::open(), &Rep::one(0, 40 * GIB)).sent;
    assert_eq!(sent, 2, "both plain images go this flip");
    let mut got = recv(&rx).1;
    got.sort_unstable();
    assert_eq!(got, vec![8, 9]);
    assert!(s.sparse_unbind_pending(img(7)));
    t.done.store(u64::MAX, std::sync::atomic::Ordering::SeqCst);
    assert_eq!(s.reap_with(&Gate::open(), &Rep::one(0, 40 * GIB)).sent, 1);
    assert_eq!(recv(&rx).1, vec![7]);
    finish(s, &dev);
}

// ---------------------------------------------------------------------------------------------
// fixm6dev: a store that made no device object never reaches the process device
// ---------------------------------------------------------------------------------------------

/// Check the lookup route without constructing a device or sending a fake handle to one.
#[test]
fn staging_fault_names_require_the_stores_device() {
    let (_, hold) = include_str!("../../images.rs").split_once("fn hold_as(").unwrap();
    let (hold, _) = hold.split_once("fn scratch_for(").unwrap();
    let lines: Vec<_> = hold.lines().map(str::trim).collect();
    assert_eq!(hold.matches("faultnames::note_held(").count(), 1);
    assert!(lines.windows(3).any(|w| w == [
        "if let Some(device) = self.owned_device() {",
        "super::faultnames::note_held(device, buffer, bytes, kind.name(), self.contents.ledger.slot);",
        "}",
    ]));

    let (_, note) = include_str!("../../faultnames.rs").split_once("fn note_held(device:").unwrap();
    let (note, _) = note.split_once("pub fn forget(").unwrap();
    assert!(note.contains("let va = device.buffer_address(buffer);"));
    assert!(!note.contains("try_ctx(") && !note.contains("= address("));
}

/// A pure store (made-up handles; the process device, if any, is another test's) hands images to the reaper, releases staging, ends and drops:
/// no Vulkan call is made for a handle no device made (Vulkan, vkDestroyImage: the image "must be a valid VkImage handle"; a parallel run
/// destroyed made-up handles on the real device and lost it). The books are updated and the images counted in `NO_DEVICE_FREED`.
#[test]
fn a_store_that_made_no_device_object_never_reaches_the_process_device() {
    // The process device is present when the machine has one: it must stay untouched by this store.
    let _hold = crate::mem::test_state::device("a_store_that_made_no_device_object_never_reaches_the_process_device").ok();
    let dev = Dev::new(4096, 64 * GIB);
    let mut s = store();
    assert!(s.owned_device().is_none(), "a new store owns no device object");
    for n in 1..=3 {
        let mut d = dev.clone();
        s.active.placer.place(&mut d, img(n), 0, own(150 * MIB)).unwrap();
        s.retirement.doomed.push((entry(base_of(n), n), 0, false));
    }
    s.retirement.reaps = 9;
    let (gate, calm) = (Gate::open(), Rep::one(0, 40 * GIB));
    let before = super::super::evict::NO_DEVICE_FREED.load(Ordering::Relaxed);
    for _ in 0..3 {
        s.reap_with(&gate, &calm);
    }
    // The flip's own entry takes the same path as `reap_with` (no device: no budget, no Vulkan call).
    s.reap_evict(&gate);
    s.stop_reaper();
    let freed = super::super::evict::NO_DEVICE_FREED.load(Ordering::Relaxed) - before;
    assert!(freed >= 3, "the three images were counted as freed without a device: {freed}");
    assert!(s.active.placer.placed_of(&[img(1), img(2), img(3)]).iter().all(Option::is_none), "the placer's books gave their ranges back");
    // Staging a pure store holds is made-up too.
    s.hold(super::super::super::memstat::Kind::Upload, vk::Buffer::from_raw(7), vk::DeviceMemory::from_raw(7), 64);
    assert_eq!((s.transfers.staging.len(), s.transfers.staging_bytes), (1, 64));
    s.release_staging();
    assert_eq!((s.transfers.staging.len(), s.transfers.staging_bytes), (0, 0));
    // And the store ends holding a surface with made-up handles: the drop makes no Vulkan call.
    s.surf_insert(base_of(9), entry(base_of(9), 9));
    assert!(s.owned_device().is_none());
    drop(s);
}

/// Must change nothing: a store that made a device object remembers the process device, its staging is destroyed on it, and its drop and
/// reaper take the same path as before.
#[test]
fn a_store_that_made_a_device_object_owns_the_process_device_and_frees_as_before() {
    let Ok(hold) = crate::mem::test_state::device("a_store_that_made_a_device_object_owns_the_process_device_and_frees_as_before") else { return };
    let mut s = store();
    let c = s.device();
    assert!(std::ptr::eq(c, hold.ctx), "one device per process");
    assert!(std::ptr::eq(s.owned_device().unwrap(), hold.ctx));
    let (buffer, memory, _) = c.host_buffer(4096, vk::BufferUsageFlags::TRANSFER_SRC).expect("a host buffer");
    let va = c.buffer_address(buffer);
    s.hold(super::super::super::memstat::Kind::Upload, buffer, memory, 4096);
    assert_eq!(s.transfers.staging.len(), 1);
    let named = || crate::gpu::native_frame::faultnames::describe(va, va, va)
        .iter().any(|line| line.contains("native staging buffer (upload,"));
    if c.device_addresses {
        assert_ne!(va, 0, "the real staging buffer is addressable");
        assert!(named(), "the real staging buffer was registered for device faults");
    }
    s.release_staging();
    assert!(s.transfers.staging.is_empty(), "the device buffer was destroyed");
    if c.device_addresses {
        assert!(!named(), "the destroyed staging buffer was forgotten");
    }
    // The reaper's free of a store with a device runs on the device (nothing to free here: the counter does not move).
    let before = super::super::evict::NO_DEVICE_FREED.load(Ordering::Relaxed);
    s.reap_evict(&Gate::open());
    s.stop_reaper();
    assert_eq!(super::super::evict::NO_DEVICE_FREED.load(Ordering::Relaxed), before, "a device store never counts a no-device free");
}

/// covcb2t2m4 R4: the store answers a draw that feeds a cell back by the entry's own life. A plain colour image asks for one remake (`Remake`, the mark moves to `Asked`);
/// once made with the usage (`Made`) it is `Ready`; one that was remade and got no usage (`Unavailable`), a second ask while `Asked`, a
/// base the store does not hold are `Unavailable` and ask for nothing (no remake per draw). A multisampled colour image, a volume and a one-sample depth/stencil image ask for the
/// remake too; a multisampled depth image does not (the copy route stays: the layout change of its image carries sample locations).
#[test]
fn covcb2t2m3_want_feedback_follows_the_entrys_life() {
    use crate::gpu::native_frame::issue::seam::{FeedbackAsk, ImageStore};
    let mut s = store();
    let mut put = |n: u64, f: &dyn Fn(&mut Entry)| {
        let mut e = entry(base_of(n), n);
        f(&mut e);
        s.surf_insert(base_of(n), e);
    };
    put(1, &|_| {});
    put(2, &|e| e.feedback = Feedback::Made);
    put(3, &|e| e.feedback = Feedback::Unavailable);
    put(4, &|e| e.samples = 4);
    put(5, &|e| e.volume = true);
    put(6, &|e| e.aspect = vk::ImageAspectFlags::DEPTH);
    put(7, &|e| { e.aspect = vk::ImageAspectFlags::DEPTH; e.samples = 4; });
    put(8, &|e| e.aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
    let ask = |s: &mut NativeImages, n: u64| s.want_feedback(base_of(n));
    assert_eq!(ask(&mut s, 1), FeedbackAsk::Remake);
    assert_eq!(s.active.surfaces.get(&base_of(1)).map(|e| e.feedback), Some(Feedback::Asked));
    assert_eq!(ask(&mut s, 1), FeedbackAsk::Unavailable, "the remake is asked once");
    assert_eq!(ask(&mut s, 2), FeedbackAsk::Ready);
    for n in [4, 5, 6, 8] {
        assert_eq!(ask(&mut s, n), FeedbackAsk::Remake, "{n}");
        assert_eq!(s.active.surfaces.get(&base_of(n)).map(|e| e.feedback), Some(Feedback::Asked), "{n}");
    }
    for n in [3, 7, 99] {
        assert_eq!(ask(&mut s, n), FeedbackAsk::Unavailable, "{n}");
    }
    for n in [3, 7] {
        assert_eq!(s.active.surfaces.get(&base_of(n)).map(|e| e.feedback), Some(if n == 3 { Feedback::Unavailable } else { Feedback::No }), "{n}: nothing was marked");
    }
    // (The entries are null-handle stand-ins: the store's teardown would free them on a device the test does not have.)
    std::mem::forget(s);
}
