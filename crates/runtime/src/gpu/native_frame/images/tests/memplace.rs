//! The placement of images in device memory (`memplace`), against made-up device reports: no device is used.

use super::*;
use ash::vk::Handle;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// A made-up device: a limit, heaps of the given size per type, and the room left.
struct Fake {
    limit: u32,
    heap: u64,
    room: u64,
    next: u64,
    /// live allocations: handle -> (type, size, dedicated image)
    live: HashMap<u64, (u32, u64, Option<u64>)>,
    peak: usize,
    calls: usize,
    /// An allocation bigger than this fails (a device that has room for small ones only).
    biggest: u64,
}

impl Fake {
    fn new(limit: u32, heap: u64) -> Fake {
        Fake { limit, heap, room: heap, next: 1, live: HashMap::new(), peak: 0, calls: 0, biggest: u64::MAX }
    }
}

impl Device for Fake {
    fn max_allocations(&self) -> u32 {
        self.limit
    }
    fn heap_size(&self, _ty: u32) -> u64 {
        self.heap
    }
    fn allocate(&mut self, ty: u32, size: u64, dedicated: Option<vk::Image>) -> Result<vk::DeviceMemory, String> {
        self.calls += 1;
        assert!(self.live.len() < self.limit as usize, "vkAllocateMemory past maxMemoryAllocationCount");
        if size > self.room || size > self.biggest {
            return Err(format!("out of device memory ({size} asked, {} left)", self.room));
        }
        self.room -= size;
        let h = self.next;
        self.next += 1;
        self.live.insert(h, (ty, size, dedicated.map(|i| i.as_raw())));
        self.peak = self.peak.max(self.live.len());
        Ok(vk::DeviceMemory::from_raw(h))
    }
    fn free(&mut self, memory: vk::DeviceMemory) {
        let (_, size, _) = self.live.remove(&memory.as_raw()).expect("a live allocation is freed once");
        self.room += size;
    }
}

fn req(size: u64, alignment: u64) -> Req {
    Req { size, alignment, requires_dedicated: false, prefers_dedicated: false }
}

fn img(n: u64) -> vk::Image {
    vk::Image::from_raw(n)
}

/// No two placements overlap, each lies inside its allocation and at a multiple of its alignment.
fn check_placements(f: &Fake, placed: &[(Placed, u64, u64)]) {
    let mut by: HashMap<u64, Vec<(u64, u64)>> = HashMap::new();
    for (p, size, align) in placed {
        let (_, total, _) = f.live[&p.memory.as_raw()];
        assert!(p.offset + size <= total, "the image ends inside its allocation");
        assert_eq!(p.offset % align, 0, "offset {} is not a multiple of alignment {align}", p.offset);
        by.entry(p.memory.as_raw()).or_default().push((p.offset, p.offset + size));
    }
    for (_, mut v) in by {
        v.sort();
        for w in v.windows(2) {
            assert!(w[0].1 <= w[1].0, "ranges {:?} and {:?} overlap", w[0], w[1]);
        }
    }
}

#[test]
fn policy_comes_from_the_report() {
    // A large heap: the cap; the budget is half the limit.
    assert_eq!(Policy::new(4096, 24 * GIB), Policy { block: 256 * MIB, budget: 2048 });
    // A small heap: a quarter of it.
    assert_eq!(Policy::new(4096, 64 * MIB), Policy { block: 16 * MIB, budget: 2048 });
    // A small limit: the blocks are big enough to reach the whole heap with the budget.
    let p = Policy::new(16, 24 * GIB);
    assert_eq!(p.budget, 8);
    assert!(p.block * p.budget as u64 >= 24 * GIB, "{p:?}");
    // The largest limit a device can report.
    assert_eq!(Policy::new(u32::MAX, 24 * GIB).block, 256 * MIB);
    // A limit of 0 or 1 still leaves one allocation.
    assert_eq!(Policy::new(0, GIB).budget, 1);
    assert_eq!(Policy::new(1, GIB).budget, 1);
}

#[test]
fn ten_thousand_images_stay_under_a_limit_of_4096() {
    let mut f = Fake::new(4096, 24 * GIB);
    let mut pl = Placer::default();
    let mut placed = Vec::new();
    // Sizes and alignments as mixed textures have them.
    for i in 0..10_000u64 {
        let size = [64 * 1024, 256 * 1024, 1 * MIB, 4 * MIB][(i % 4) as usize] + (i % 7) * 4096;
        let align = [256, 4096, 65536][(i % 3) as usize];
        let p = pl.place(&mut f, img(i + 1), 0, req(size, align)).unwrap_or_else(|e| panic!("image {i}: {e}"));
        placed.push((p, size, align));
    }
    assert!(f.peak <= 4096, "peak {}", f.peak);
    // 10,000 images of ~1.4 MiB on average are about 14 GiB: 56 blocks, not 10,000 allocations.
    assert!(f.live.len() < 100, "{} allocations", f.live.len());
    assert_eq!(pl.allocations() as usize, f.live.len());
    check_placements(&f, &placed);
}

#[test]
fn allocation_count_never_passes_the_limit_and_refuses_by_name() {
    // Every image requires its own allocation: only the images' share of the limit is made, the rest are refused by count.
    let mut f = Fake::new(4096, 64 * GIB);
    let mut pl = Placer::default();
    let (mut ok, mut spent) = (0, 0);
    for i in 0..10_000u64 {
        match pl.place(&mut f, img(i + 1), 0, Req { size: MIB, alignment: 4096, requires_dedicated: true, prefers_dedicated: true }) {
            Ok(_) => ok += 1,
            Err(Refusal::CountSpent) => spent += 1,
            Err(e) => panic!("{e}"),
        }
    }
    assert_eq!(ok, 2048);
    assert_eq!(spent, 10_000 - 2048);
    assert!(f.peak <= 4096);
    // Giving one back makes room for exactly one.
    assert!(pl.release(&mut f, img(1)));
    assert!(pl.place(&mut f, img(20_000), 0, Req { size: MIB, alignment: 4096, requires_dedicated: true, prefers_dedicated: false }).is_ok());
    assert_eq!(pl.place(&mut f, img(20_001), 0, Req { size: MIB, alignment: 4096, requires_dedicated: true, prefers_dedicated: false }), Err(Refusal::CountSpent));
}

#[test]
fn a_full_device_refuses_only_when_nothing_fits() {
    let mut f = Fake::new(4096, GIB);
    let mut pl = Placer::default();
    let mut placed = Vec::new();
    let mut refused_at = None;
    for i in 0..20u64 {
        match pl.place(&mut f, img(i + 1), 0, req(100 * MIB, 65536)) {
            Ok(p) => placed.push((p, 100 * MIB, 65536)),
            Err(Refusal::DeviceFull(_)) => {
                refused_at = Some(i);
                break;
            }
            Err(e) => panic!("{e}"),
        }
    }
    // 1 GiB holds four 256 MiB blocks of two images each; the ninth image has no block and no room for one.
    assert_eq!(refused_at, Some(8));
    assert!(f.room < 100 * MIB, "refused with {} bytes free", f.room);
    check_placements(&f, &placed);
}

#[test]
fn a_device_that_cannot_give_a_block_gives_one_the_size_of_the_image() {
    let mut f = Fake::new(4096, 24 * GIB);
    f.biggest = 64 * MIB;
    let mut pl = Placer::default();
    let a = pl.place(&mut f, img(1), 0, req(10 * MIB, 4096)).unwrap();
    assert_eq!(f.live[&a.memory.as_raw()].1, 10 * MIB, "the block is the image's size");
    assert_eq!(a.offset, 0);
    // An image no allocation can hold is refused by the device-full name.
    assert!(matches!(pl.place(&mut f, img(2), 0, req(100 * MIB, 4096)), Err(Refusal::DeviceFull(_))));
}

#[test]
fn a_required_dedicated_allocation_names_its_image() {
    let mut f = Fake::new(4096, 24 * GIB);
    let mut pl = Placer::default();
    let d = pl.place(&mut f, img(7), 3, Req { size: 8 * MIB, alignment: 65536, requires_dedicated: true, prefers_dedicated: false }).unwrap();
    assert_eq!(d.offset, 0, "VUID-vkBindImageMemory-image-01445: the offset of a dedicated image is 0");
    assert_eq!(f.live[&d.memory.as_raw()], (3, 8 * MIB, Some(7)), "its memory is its own, of its size, with the dedicated info naming it");
    // An image with no dedicated need goes into a block: no dedicated info.
    let b = pl.place(&mut f, img(8), 3, req(8 * MIB, 65536)).unwrap();
    assert_ne!(b.memory, d.memory);
    assert_eq!(f.live[&b.memory.as_raw()].2, None);
    assert_eq!(f.live[&b.memory.as_raw()].1, 256 * MIB);
    // Releasing the dedicated image frees its memory.
    assert!(pl.release(&mut f, img(7)));
    assert!(!f.live.contains_key(&d.memory.as_raw()));
    assert_eq!(pl.allocations(), 1);
}

#[test]
fn every_value_of_the_dedicated_requirements() {
    // block 256 MiB: "large" is from 32 MiB.
    for (requires, prefers, size, dedicated) in [
        (false, false, 40 * MIB, false),
        (false, false, 1 * MIB, false),
        (false, true, 40 * MIB, true),
        (false, true, 32 * MIB, true),
        (false, true, 32 * MIB - 1, false),
        (false, true, 1 * MIB, false),
        (true, false, 1 * MIB, true),
        (true, true, 1 * MIB, true),
        (true, true, 40 * MIB, true),
        (true, false, 40 * MIB, true),
        // too big for any block: its own allocation whatever the hints
        (false, false, 256 * MIB + 1, true),
        (false, false, 256 * MIB, false),
    ] {
        let mut f = Fake::new(4096, 24 * GIB);
        let mut pl = Placer::default();
        let p = pl.place(&mut f, img(1), 0, Req { size, alignment: 256, requires_dedicated: requires, prefers_dedicated: prefers }).unwrap();
        let own = f.live[&p.memory.as_raw()].2.is_some();
        assert_eq!(own, dedicated, "requires {requires} prefers {prefers} size {size}");
        if !dedicated {
            assert_eq!(f.live[&p.memory.as_raw()].1, 256 * MIB);
        }
    }
}

#[test]
fn freeing_returns_space_and_the_next_image_reuses_it() {
    let mut f = Fake::new(4096, 24 * GIB);
    let mut pl = Placer::default();
    let a = pl.place(&mut f, img(1), 0, req(10 * MIB, 4096)).unwrap();
    let b = pl.place(&mut f, img(2), 0, req(10 * MIB, 4096)).unwrap();
    let c = pl.place(&mut f, img(3), 0, req(10 * MIB, 4096)).unwrap();
    assert_eq!((a.memory, b.memory, c.memory), (a.memory, a.memory, a.memory));
    assert_eq!((a.offset, b.offset, c.offset), (0, 10 * MIB, 20 * MIB));
    assert!(pl.release(&mut f, img(2)));
    let d = pl.place(&mut f, img(4), 0, req(10 * MIB, 4096)).unwrap();
    assert_eq!((d.memory, d.offset), (a.memory, 10 * MIB), "the freed range is the next image's");
    assert_eq!(f.live.len(), 1, "no second block");
    // Neighbours free together join: a bigger image fits where they were.
    assert!(pl.release(&mut f, img(1)));
    assert!(pl.release(&mut f, img(4)));
    let e = pl.place(&mut f, img(5), 0, req(20 * MIB, 4096)).unwrap();
    assert_eq!((e.memory, e.offset), (a.memory, 0));
    assert_eq!(f.live.len(), 1);
    // A freed image cannot be freed twice and an unknown one is not the placer's.
    assert!(!pl.release(&mut f, img(2)));
    assert!(!pl.release(&mut f, img(99)));
}

#[test]
fn a_freed_block_range_is_full_again_after_everything_is_freed() {
    let mut f = Fake::new(4096, 24 * GIB);
    let mut pl = Placer::default();
    for i in 0..10u64 {
        pl.place(&mut f, img(i + 1), 0, req(30 * MIB, 65536)).unwrap();
    }
    for i in [3u64, 1, 9, 5, 2, 8, 0, 7, 4, 6] {
        assert!(pl.release(&mut f, img(i + 1)));
    }
    // One whole block again: an image of the block's size fits at 0 of the first block.
    let p = pl.place(&mut f, img(100), 0, req(256 * MIB, 4096)).unwrap();
    assert_eq!(p.offset, 0);
    assert_eq!(f.live.len(), 2, "the 10 images took two blocks; the whole-block image took the first");
}

#[test]
fn alignment_from_the_requirements_holds() {
    let mut f = Fake::new(4096, 24 * GIB);
    let mut pl = Placer::default();
    let mut placed = Vec::new();
    let aligns = [1u64, 256, 4096, 65536, MIB, 4 * MIB];
    for i in 0..600u64 {
        let size = 4096 + (i * 7919) % (3 * MIB);
        let align = aligns[(i % aligns.len() as u64) as usize];
        let p = pl.place(&mut f, img(i + 1), 0, req(size, align)).unwrap();
        placed.push((p, size, align));
    }
    check_placements(&f, &placed);
    // Free every other one and place again: the alignment holds in the holes.
    let mut kept = Vec::new();
    for (i, x) in placed.into_iter().enumerate() {
        if i % 2 == 0 {
            assert!(pl.release(&mut f, img(i as u64 + 1)));
        } else {
            kept.push(x);
        }
    }
    for i in 0..300u64 {
        let size = 4096 + (i * 104729) % (2 * MIB);
        let align = aligns[((i + 3) % aligns.len() as u64) as usize];
        let p = pl.place(&mut f, img(10_000 + i), 0, req(size, align)).unwrap();
        kept.push((p, size, align));
    }
    check_placements(&f, &kept);
}

#[test]
fn memory_types_do_not_share_blocks() {
    let mut f = Fake::new(4096, 24 * GIB);
    let mut pl = Placer::default();
    let a = pl.place(&mut f, img(1), 0, req(MIB, 4096)).unwrap();
    let b = pl.place(&mut f, img(2), 1, req(MIB, 4096)).unwrap();
    assert_ne!(a.memory, b.memory);
    assert_eq!(f.live[&a.memory.as_raw()].0, 0);
    assert_eq!(f.live[&b.memory.as_raw()].0, 1);
    let c = pl.place(&mut f, img(3), 1, req(MIB, 4096)).unwrap();
    assert_eq!(c.memory, b.memory);
}

#[test]
fn free_all_frees_every_allocation() {
    let mut f = Fake::new(4096, 24 * GIB);
    let mut pl = Placer::default();
    for i in 0..50u64 {
        pl.place(&mut f, img(i + 1), 0, req(30 * MIB, 4096)).unwrap();
    }
    pl.place(&mut f, img(100), 0, Req { size: MIB, alignment: 4096, requires_dedicated: true, prefers_dedicated: false }).unwrap();
    assert!(!pl.is_empty());
    pl.free_all(&mut f);
    assert!(f.live.is_empty());
    assert_eq!(f.room, 24 * GIB);
    assert!(pl.is_empty());
    assert_eq!(pl.allocations(), 0);
}

#[test]
fn a_large_limit_without_dedicated_need_changes_nothing_in_the_images_made() {
    // The same 10,000 images under a limit of 4096 and under the largest limit: every image is made in both, none has its own
    // allocation, the ranges inside blocks are the same (the limit changes the count budget, not where an image goes).
    let run = |limit: u32| {
        let mut f = Fake::new(limit, 24 * GIB);
        let mut pl = Placer::default();
        let mut out = Vec::new();
        for i in 0..10_000u64 {
            let size = [64 * 1024, 256 * 1024, MIB, 4 * MIB][(i % 4) as usize] + (i % 7) * 4096;
            let p = pl.place(&mut f, img(i + 1), 0, req(size, 65536)).unwrap_or_else(|e| panic!("limit {limit} image {i}: {e}"));
            assert!(f.live[&p.memory.as_raw()].2.is_none(), "no dedicated allocation without the need");
            out.push((p.memory.as_raw(), p.offset));
        }
        (out, f.live.len())
    };
    let (a, na) = run(4096);
    let (b, nb) = run(u32::MAX);
    assert_eq!(a, b);
    assert_eq!(na, nb);
}

// ---- the shared placer: the store's images, the picture's display image and the worker's image draw on one budget ----

fn needs_own(size: u64) -> Req {
    Req { size, alignment: 4096, requires_dedicated: true, prefers_dedicated: false }
}

#[test]
fn offscreen_and_worker_images_together_stay_under_the_count() {
    // The picture's image and the worker's image are two sites on one placer: with a limit of 64 the images' share is 32, and the
    // two sites together (every image needing its own allocation, the worst case for the count) never pass it.
    let mut f = Fake::new(64, 24 * GIB);
    let offscreen = SharedPlacer::new();
    let worker = offscreen.clone();
    let mut placed = 0u32;
    let mut refused = None;
    for i in 0..200u64 {
        let site = if i % 2 == 0 { &offscreen } else { &worker };
        match site.place(&mut f, img(i + 1), 0, needs_own(8 * MIB)) {
            Ok(_) => placed += 1,
            Err(e) => {
                refused = Some(e);
                break;
            }
        }
    }
    assert_eq!(placed, 32, "the two sites share one budget of half the limit");
    assert_eq!(refused, Some(Refusal::CountSpent), "the refusal keeps its name");
    assert_eq!(f.live.len(), 32);
    assert_eq!(offscreen.allocations(), 32);
    assert_eq!(worker.allocations(), 32, "one count seen from both handles");
    // Each site gives its image back; the count is the same one.
    assert!(worker.release(&mut f, img(1)) && offscreen.release(&mut f, img(2)));
    assert_eq!(f.live.len(), 30);
    assert!(offscreen.place(&mut f, img(1000), 0, needs_own(MIB)).is_ok());
}

#[test]
fn many_offscreen_and_worker_images_share_blocks_under_a_small_limit() {
    // 3000 ordinary images from the two sites under the guaranteed minimum limit of 4096: all are made, in the same blocks.
    let mut f = Fake::new(4096, 24 * GIB);
    let a = SharedPlacer::new();
    let b = a.clone();
    let mut placed = Vec::new();
    for i in 0..3000u64 {
        let site = if i % 2 == 0 { &a } else { &b };
        let size = [MIB, 4 * MIB, 8 * MIB][(i % 3) as usize];
        placed.push((site.place(&mut f, img(i + 1), 0, req(size, 4096)).unwrap_or_else(|e| panic!("image {i}: {e}")), size, 4096));
    }
    check_placements(&f, &placed);
    assert!(f.live.len() <= 2048 && f.live.len() < 100, "blocks hold them: {} allocations", f.live.len());
    assert!(placed.windows(2).any(|w| w[0].0.memory == w[1].0.memory && w[0].0.offset != w[1].0.offset), "images of the two sites sit in one block");
    assert_eq!(a.allocations(), f.live.len() as u32);
}

#[test]
fn a_required_dedicated_offscreen_image_sits_at_zero_in_its_own_allocation() {
    let mut f = Fake::new(4096, 24 * GIB);
    let sh = SharedPlacer::new();
    // The store's images are already in a block.
    let s = sh.place(&mut f, img(1), 0, req(MIB, 4096)).unwrap();
    let o = sh.clone().place(&mut f, img(2), 0, needs_own(8 * MIB)).unwrap();
    assert_eq!(o.offset, 0);
    assert_ne!(o.memory, s.memory, "its own allocation, not the block");
    assert_eq!(f.live[&o.memory.as_raw()], (0, 8 * MIB, Some(2)), "sized to the image and naming it (VkMemoryDedicatedAllocateInfo)");
    // Gone with the image: the block of the store is untouched.
    assert!(sh.release(&mut f, img(2)));
    assert!(!f.live.contains_key(&o.memory.as_raw()));
    assert!(f.live.contains_key(&s.memory.as_raw()));
}

#[test]
fn every_value_of_the_dedicated_requirements_through_the_shared_placer() {
    // required, preferred (large and small), both, neither: the shared placer decides as the plain placer does.
    for (requires, prefers, size, own) in [
        (false, false, MIB, false),
        (true, false, MIB, true),
        (true, true, MIB, true),
        (false, true, MIB, false),
        (false, true, 40 * MIB, true),
        (false, false, 40 * MIB, false),
    ] {
        let mut f = Fake::new(4096, 24 * GIB);
        let sh = SharedPlacer::new();
        let p = sh.place(&mut f, img(1), 0, Req { size, alignment: 4096, requires_dedicated: requires, prefers_dedicated: prefers }).unwrap();
        assert_eq!(f.live[&p.memory.as_raw()].2.is_some(), own, "requires {requires} prefers {prefers} size {size}");
        if own {
            assert_eq!(p.offset, 0);
        }
    }
}

#[test]
fn the_images_of_a_store_place_exactly_as_before_through_the_shared_placer() {
    // Must change nothing: the same images through the plain placer and through the shared one land in the same blocks at the
    // same offsets (the blocks numbered by their order of allocation).
    let run = |shared: bool| {
        let mut f = Fake::new(4096, 64 * GIB);
        let mut plain = Placer::default();
        let sh = SharedPlacer::new();
        let mut out = Vec::new();
        for i in 0..2000u64 {
            let size = [64 * 1024, 256 * 1024, MIB, 4 * MIB, 40 * MIB][(i % 5) as usize] + (i % 7) * 4096;
            let r = Req { size, alignment: 65536, requires_dedicated: i % 97 == 0, prefers_dedicated: i % 13 == 0 };
            let p = if shared { sh.place(&mut f, img(i + 1), 0, r) } else { plain.place(&mut f, img(i + 1), 0, r) }.unwrap();
            out.push((p.memory.as_raw(), p.offset));
            if i % 11 == 0 {
                let j = i / 2 + 1;
                if shared { sh.release(&mut f, img(j)) } else { plain.release(&mut f, img(j)) };
            }
        }
        (out, f.live.len(), f.calls)
    };
    assert_eq!(run(false), run(true));
}

#[test]
fn free_idle_frees_blocks_no_image_is_in_and_keeps_the_others() {
    let mut f = Fake::new(4096, 24 * GIB);
    let sh = SharedPlacer::new();
    // Three blocks (one 200 MiB image fills most of a 256 MiB block), a dedicated allocation, all alive.
    let p1 = sh.place(&mut f, img(1), 0, req(200 * MIB, 4096)).unwrap();
    let p2 = sh.place(&mut f, img(2), 0, req(200 * MIB, 4096)).unwrap();
    let p3 = sh.place(&mut f, img(3), 0, req(200 * MIB, 4096)).unwrap();
    let d = sh.place(&mut f, img(4), 0, needs_own(MIB)).unwrap();
    assert!(p1.memory != p2.memory && p2.memory != p3.memory);
    assert_eq!(f.live.len(), 4);
    // Nothing idle: nothing changes.
    sh.free_idle(&mut f);
    assert_eq!(f.live.len(), 4);
    // The first block's image goes: its block is freed, the others stay and still release by their images.
    assert!(sh.release(&mut f, img(1)));
    sh.free_idle(&mut f);
    assert!(!f.live.contains_key(&p1.memory.as_raw()));
    assert_eq!(f.live.len(), 3);
    assert_eq!(sh.allocations(), 3);
    assert!(sh.release(&mut f, img(3)), "a block after the freed one is found by its memory, not by a position");
    sh.free_idle(&mut f);
    assert_eq!(f.live.len(), 2);
    assert!(f.live.contains_key(&p2.memory.as_raw()) && f.live.contains_key(&d.memory.as_raw()));
    // The next image goes into a new block and still places.
    let p5 = sh.place(&mut f, img(5), 0, req(200 * MIB, 4096)).unwrap();
    assert_ne!(p5.memory, p2.memory);
    assert!(sh.release(&mut f, img(5)) && sh.release(&mut f, img(2)) && sh.release(&mut f, img(4)));
    sh.free_idle(&mut f);
    assert!(f.live.is_empty());
    assert_eq!(f.room, 24 * GIB);
    assert!(sh.is_empty());
    assert_eq!(sh.allocations(), 0);
}

#[test]
fn a_site_that_drops_its_images_leaves_another_sites_block_alone() {
    // The store drops (releases its images, frees the idle blocks) while the worker's image is alive in the same block.
    let mut f = Fake::new(4096, 24 * GIB);
    let store = SharedPlacer::new();
    let worker = store.clone();
    let s: Vec<Placed> = (1..=5u64).map(|i| store.place(&mut f, img(i), 0, req(MIB, 4096)).unwrap()).collect();
    let w = worker.place(&mut f, img(100), 0, req(8 * MIB, 4096)).unwrap();
    assert!(s.iter().all(|p| p.memory == w.memory), "one block");
    for i in 1..=5u64 {
        assert!(store.release(&mut f, img(i)));
    }
    store.free_idle(&mut f);
    assert!(f.live.contains_key(&w.memory.as_raw()), "the worker's image still lives in it");
    assert!(!store.is_empty());
    assert!(worker.release(&mut f, img(100)));
    worker.free_idle(&mut f);
    assert!(f.live.is_empty() && store.is_empty());
    // An image the placer never placed is not its to release.
    assert!(!worker.release(&mut f, img(9999)));
}

#[test]
fn wifimg_memory_budget_and_allocation_receipts_match_device_calls() {
    use crate::gpu::native_frame::issue::allwhy::what_if::{Outcome, wifimg::wifimg_create as wi};

    let value = |outcomes: Vec<Outcome>, expected| {
        assert!(matches!(outcomes.as_slice(), [Outcome::ImageValues { actual: Some(pass), .. }] if *pass == expected));
    };
    let attempt = |outcomes: Vec<Outcome>, expected| {
        assert!(matches!(outcomes.as_slice(), [Outcome::Assumed { pass, .. }] if *pass == expected));
    };
    let place = |dev: &mut Fake, placer: &mut Placer, id, req, diag: &WithImageWhatIf<NoDiag>| {
        placer.place_with(dev, img(id), 0, req, diag)
    };
    for dedicated in [false, true] {
        for small_allowed in [false, true] {
            let mut reference = Fake::new(4096, GIB);
            let mut actual = Fake::new(4096, GIB);
            let max = if small_allowed { 2 * MIB } else { MIB / 2 };
            reference.biggest = max;
            actual.biggest = max;
            let mut plain = Placer::default();
            let mut observed = Placer::default();
            let diag = WithImageWhatIf::<NoDiag>::default();
            let request = Req { requires_dedicated: dedicated, ..req(MIB, 4096) };
            assert_eq!(place(&mut actual, &mut observed, 7, request, &diag),
                plain.place(&mut reference, img(7), 0, request));
            assert_eq!(actual.calls, reference.calls);
            assert_eq!(actual.live, reference.live);
            if dedicated {
                value(wi::outcomes(&diag, wi::DEDICATED_BUDGET), true);
                attempt(wi::outcomes(&diag, wi::DEDICATED_ALLOCATION), small_allowed);
            } else {
                value(wi::outcomes(&diag, wi::POOL_BUDGET), true);
                attempt(wi::outcomes(&diag, wi::ALLOCATE_BLOCK), false);
                attempt(wi::outcomes(&diag, wi::TRY_MINIMUM_BLOCK), small_allowed);
            }
        }
    }

    // A limit of two gives images one allocation. Exhaust it on the other
    // memory type, then prove that the driver was never tried on this type.
    for dedicated in [false, true] {
        let mut device = Fake::new(2, GIB);
        let mut placer = Placer::default();
        placer.place(&mut device, img(8), 1, Req { requires_dedicated: true, ..req(MIB, 4096) }).unwrap();
        let diag = WithImageWhatIf::<NoDiag>::default();
        let request = Req { requires_dedicated: dedicated, ..req(MIB, 4096) };
        assert_eq!(place(&mut device, &mut placer, 7, request, &diag), Err(Refusal::CountSpent));
        assert_eq!(device.calls, 1);
        let (budget, allocation, residual) = if dedicated {
            (wi::DEDICATED_BUDGET, wi::DEDICATED_ALLOCATION, "dedicated_route_and_allocation_slot")
        } else {
            (wi::POOL_BUDGET, wi::ALLOCATE_BLOCK, "no_reusable_block_and_allocation_slot")
        };
        value(wi::outcomes(&diag, budget), false);
        assert_eq!(wi::outcomes(&diag, allocation), [Outcome::Unresolved(residual)]);
    }
}

pub(super) fn wifimg_placement_witnesses(witness: &mut wi::Witnesses) {
    let heap = 8 * GIB;
    for (limit, largest, requires_dedicated, size, count) in [
        (4096, u64::MAX, false, MIB, 0), (4096, u64::MAX, true, MIB, 0),
        (4096, 0, true, MIB, 0), (4096, MIB, false, MIB, 0),
        (4096, MIB - 1, false, MIB, 0), (4096, u64::MAX, true, MIB, 2048),
        (4096, u64::MAX, false, MIB, 2048), (4098, u64::MAX, true, MIB, 2048),
        (4098, u64::MAX, false, MIB, 2048),
    ] {
        let mut dev = Fake::new(limit, heap);
        let mut real_dev = Fake::new(limit, heap);
        dev.biggest = largest;
        real_dev.biggest = largest;
        let mut placer = Placer { count, ..Default::default() };
        let mut real = Placer { count, ..Default::default() };
        let diag = WithImageWhatIf::<NoDiag>::default();
        let req = Req { requires_dedicated, ..req(size, 256) };
        let got = placer.place_with(&mut dev, img(1), 0, req, &diag);
        let strict = real.place(&mut real_dev, img(1), 0, req);
        assert_eq!(got, strict);
        assert_eq!(dev.live, real_dev.live);
        assert_eq!(dev.calls, real_dev.calls);
        if got.is_ok() && !requires_dedicated {
            assert_eq!(placer.place_with(&mut dev, img(2), 0, req, &diag), real.place(&mut real_dev, img(2), 0, req));
        }
        witness.producer(&diag);
    }
}
