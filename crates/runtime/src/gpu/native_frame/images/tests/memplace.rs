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
