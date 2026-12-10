//! The sites outside the store that take image memory from the shared placer (`vk/imgmem.rs`: the presenter's text boxes,
//! halving images and upload image, the sharpening pass's two images, the frame watch's images), against made-up device
//! reports: no device is used. The placer's own rules are in `tests/memplace.rs`; these are the sites' shapes on it.

use super::*;
use ash::vk::Handle;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// A made-up device: a limit, one heap size, and the room left.
struct Fake {
    limit: u32,
    heap: u64,
    room: u64,
    next: u64,
    live: HashMap<u64, (u64, Option<u64>)>,
}

impl Fake {
    fn new(limit: u32, heap: u64) -> Fake {
        Fake { limit, heap, room: heap, next: 1, live: HashMap::new() }
    }
}

impl Device for Fake {
    fn max_allocations(&self) -> u32 {
        self.limit
    }
    fn heap_size(&self, _ty: u32) -> u64 {
        self.heap
    }
    fn allocate(&mut self, _ty: u32, size: u64, dedicated: Option<vk::Image>) -> Result<vk::DeviceMemory, String> {
        assert!(self.live.len() < self.limit as usize, "vkAllocateMemory past maxMemoryAllocationCount");
        if size > self.room {
            return Err(format!("out of device memory ({size} asked, {} left)", self.room));
        }
        self.room -= size;
        let h = self.next;
        self.next += 1;
        self.live.insert(h, (size, dedicated.map(|i| i.as_raw())));
        Ok(vk::DeviceMemory::from_raw(h))
    }
    fn free(&mut self, memory: vk::DeviceMemory) {
        let (size, _) = self.live.remove(&memory.as_raw()).expect("a live allocation is freed once");
        self.room += size;
    }
}

fn img(n: u64) -> vk::Image {
    vk::Image::from_raw(n)
}

fn plain(size: u64) -> Req {
    Req { size, alignment: 65536, requires_dedicated: false, prefers_dedicated: false }
}

fn needs_own(size: u64) -> Req {
    Req { size, alignment: 65536, requires_dedicated: true, prefers_dedicated: false }
}

#[test]
fn every_handle_of_the_device_placer_reaches_the_one_placer() {
    // The store, the worker, the picture and the presenter's sites all call `SharedPlacer::default()`: one placer, one count.
    let (a, b) = (SharedPlacer::default(), SharedPlacer::default());
    assert!(Arc::ptr_eq(&a.0, &b.0));
    // A placer made with `new` is another one (tests and tools that must not touch the device's).
    assert!(!Arc::ptr_eq(&a.0, &SharedPlacer::new().0));
}

#[test]
fn a_present_site_and_a_store_site_share_one_budget_and_a_made_up_limit_stops_both() {
    // Limit 16: the images' share is 8 allocations. Every image needs its own allocation (the worst case for the count).
    let mut f = Fake::new(16, 24 * GIB);
    let store = SharedPlacer::new();
    let present = store.clone();
    for i in 0..5u64 {
        store.place(&mut f, img(i + 1), 0, needs_own(4 * MIB)).unwrap();
    }
    // Three more from the presenter's sites (a text box, a halving image, the upload image): the budget is spent.
    for i in 0..3u64 {
        present.place(&mut f, img(100 + i), 0, needs_own(4 * MIB)).unwrap();
    }
    assert_eq!(f.live.len(), 8);
    assert_eq!(store.place(&mut f, img(200), 0, needs_own(4 * MIB)), Err(Refusal::CountSpent), "the store is stopped by the presenter's images");
    assert_eq!(present.place(&mut f, img(201), 0, needs_own(4 * MIB)), Err(Refusal::CountSpent), "the presenter is stopped by the store's images");
    // A presenter image destroyed gives its allocation back to both.
    assert!(present.release(&mut f, img(101)));
    assert!(store.place(&mut f, img(200), 0, needs_own(4 * MIB)).is_ok());
    assert_eq!(present.place(&mut f, img(201), 0, needs_own(4 * MIB)), Err(Refusal::CountSpent));
}

#[test]
fn site_images_go_into_the_block_the_store_already_has() {
    let mut f = Fake::new(4096, 24 * GIB);
    let store = SharedPlacer::new();
    let present = store.clone();
    let s = store.place(&mut f, img(1), 0, plain(MIB)).unwrap();
    assert_eq!(f.live.len(), 1);
    // The text box (BGRA8, a few MiB), a halving image, the sharpening pair (RGBA16F at the window's size) and a watch image.
    let mut sites = Vec::new();
    for (i, size) in [2 * MIB, 8 * MIB, 16 * MIB, 16 * MIB, 64 * 1024].into_iter().enumerate() {
        let p = present.place(&mut f, img(10 + i as u64), 0, plain(size)).unwrap();
        assert_eq!(p.memory, s.memory, "no new allocation of the count for a site image");
        assert_eq!(p.offset % 65536, 0);
        sites.push((p.offset, size));
    }
    assert_eq!(f.live.len(), 1);
    sites.push((s.offset, MIB));
    sites.sort();
    for w in sites.windows(2) {
        assert!(w[0].0 + w[0].1 <= w[1].0, "{:?} and {:?} overlap", w[0], w[1]);
    }
}

#[test]
fn every_value_of_the_dedicated_requirements_for_a_site_image_on_a_small_device() {
    // A made-up small device (256 MiB heap, 64 allocations): the block is 64 MiB. Every requirement form a site's image can
    // report: required, preferred (small and large), both, neither; larger than a block; each with two alignments.
    for alignment in [256u64, 1 << 20] {
        for (requires, prefers, size, own) in [
            (false, false, 4 * MIB, false),
            (true, false, 4 * MIB, true),
            (true, true, 4 * MIB, true),
            (false, true, 4 * MIB, false),
            (false, true, 16 * MIB, true),
            (false, false, 80 * MIB, true),
        ] {
            let mut f = Fake::new(64, 256 * MIB);
            let sh = SharedPlacer::new();
            let p = sh.place(&mut f, img(1), 0, Req { size, alignment, requires_dedicated: requires, prefers_dedicated: prefers }).unwrap();
            assert_eq!(f.live[&p.memory.as_raw()].1.is_some(), own, "requires {requires} prefers {prefers} size {size} alignment {alignment}");
            assert_eq!(p.offset % alignment, 0);
            if own {
                assert_eq!(p.offset, 0);
                assert_eq!(f.live[&p.memory.as_raw()], (size, Some(1)), "named after its image and sized to it");
            }
            assert!(sh.release(&mut f, img(1)));
            sh.free_idle(&mut f);
            assert!(sh.is_empty() && f.live.is_empty(), "nothing is held after the image goes");
        }
    }
    // A device with no room: the site gets the named refusal, not a panic and not a half-held allocation.
    let mut f = Fake::new(64, 4 * MIB);
    let sh = SharedPlacer::new();
    assert!(matches!(sh.place(&mut f, img(1), 0, plain(8 * MIB)), Err(Refusal::DeviceFull(_))));
    assert!(sh.is_empty() && f.live.is_empty());
}

#[test]
fn site_images_that_come_and_go_between_the_stores_images_change_nothing_about_where_those_land() {
    // Must change nothing: the store's images land at the same blocks and offsets whether or not a site places an image and
    // gives it back between two of them (a text box redrawn, a halving image replaced at a resize; here the stores images fit the block the site image also fits).
    let run = |with_sites: bool| {
        let mut f = Fake::new(4096, 64 * GIB);
        let store = SharedPlacer::new();
        let site = store.clone();
        let mut out = Vec::new();
        for i in 0..100u64 {
            let size = [64 * 1024, 256 * 1024, MIB, 4 * MIB][(i % 4) as usize] + (i % 5) * 4096;
            let r = Req { size, alignment: 65536, requires_dedicated: i % 53 == 0, prefers_dedicated: false };
            let p = store.place(&mut f, img(i + 1), 0, r).unwrap();
            out.push((p.memory.as_raw(), p.offset));
            if with_sites {
                let s = site.place(&mut f, img(10_000 + i), 0, plain(2 * MIB)).unwrap();
                assert!(site.release(&mut f, img(10_000 + i)));
                let _ = s;
            }
        }
        (out, f.live.len())
    };
    assert_eq!(run(false), run(true));
}
