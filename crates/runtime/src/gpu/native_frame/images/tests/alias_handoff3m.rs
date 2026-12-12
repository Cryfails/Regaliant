//! `images/alias/handoff.rs`, third pass (fixm6alias3m, ALIAS-12M, 12R and 12T): a multisampled colour side, a repacked 10_10_10_2 side and the
//! transfer a handoff still refuses. Every device fact is a made-up report (`TransferCaps`, `Entry::msaa_storage`), never a card. The plan is pure
//! (no device); the kernels are checked by `gpudetile`'s and `devalias3m`'s device tests.

use super::*;
use super::refill::{Arn, entry, layout_of};
use crate::gpu::native_frame::images::alias::handoff::{handoff_transfer, partner_takes_bytes, writer_gives_bytes};
use crate::gpu::native_frame::images::refill as owed;

const A: u64 = 0x40_0000;

fn caps(msaa_kernels: bool) -> TransferCaps {
    TransferCaps { msaa_kernels, ..TransferCaps::default() }
}

/// A writer of three layers at `A` and a partner of eight layers at `A` plus one slice (the writer's layers 1 and 2 lie on the partner's layers 0
/// and 1), each as `(layout of 4-byte elements, format, samples, storage use)`; `edit` changes the entries; the partner has a recorded write; the
/// device offers `caps`. Returns the partner's marked cells after the writer wrote its three layers.
fn handoff(caps: TransferCaps, writer: (u16, vk::Format, u32, bool), partner: (u16, vk::Format, u32, bool)) -> (NativeImages, u64, Vec<(u32, u32)>) {
    let (wl, pl) = (layout_of(27, writer.0, 128, 128, 1, 1), layout_of(27, partner.0, 128, 128, 1, 1));
    assert_eq!(wl.slice_size, pl.slice_size);
    let ss = wl.slice_size;
    let (w, p) = (A, A + ss);
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(caps);
    let mut we = entry(w, wl, writer.1, Made::Color, 1, 3);
    (we.samples, we.msaa_storage) = (writer.2, writer.3);
    let mut pe = entry(p, pl, partner.1, Made::Color, 1, 8);
    (pe.samples, pe.msaa_storage) = (partner.2, partner.3);
    s.surf_insert(w, we);
    s.surf_insert(p, pe);
    s.link_overlaps(w);
    s.link_overlaps(p);
    s.contents.ledger.record_levels(p, 0, 0, (0, 8));
    s.mark_written_levels(w, 0, 0, (0, 3));
    let marked = s.refills.refill.record(p).map(|r| r.cells().iter().copied().collect()).unwrap_or_default();
    (s, p, marked)
}

/// [`handoff`]'s marked cells only (the store is dropped empty: a store that holds surfaces without device images must be cleared first).
fn cells(caps: TransferCaps, writer: (u16, vk::Format, u32, bool), partner: (u16, vk::Format, u32, bool)) -> Vec<(u32, u32)> {
    let (mut s, _, marked) = handoff(caps, writer, partner);
    s.active.surfaces.clear();
    marked
}

const RGBA8: (u16, vk::Format) = (56, vk::Format::R8G8B8A8_UNORM);
const PACKED: (u16, vk::Format) = (44, vk::Format::A2B10G10R10_UNORM_PACK32);

fn owed_cells() -> Vec<(u32, u32)> {
    vec![(0, 0), (0, 1)]
}

/// A multisampled colour side (2, 4 or 8 samples) of a handoff is owed the bytes where the device reports both facts the engine's kernels need
/// (the image was made with the storage use, the kernels were made); with either missing the mark is today's (nothing owed, the cells unproven).
/// The writer is one-sample and multisampled, the partner is multisampled and one-sample; must change nothing: one-sample pairs.
#[test]
fn msaa_side_follows_the_device_report() {
    for samples in [2u32, 4, 8] {
        for (storage, kernels) in [(false, false), (true, false), (false, true), (true, true)] {
            let want = if storage && kernels { owed_cells() } else { Vec::new() };
            // The partner is multisampled.
            let (mut s, p, marked) = handoff(caps(kernels), (RGBA8.0, RGBA8.1, 1, false), (RGBA8.0, RGBA8.1, samples, storage));
            assert_eq!(marked, want, "partner {samples} samples, storage {storage}, kernels {kernels}");
            assert_eq!(s.active.surfaces[&p].alias_holes.is_empty(), storage && kernels, "partner {samples}");
            s.active.surfaces.clear();
            // The writer is multisampled.
            let marked = cells(caps(kernels), (RGBA8.0, RGBA8.1, samples, storage), (RGBA8.0, RGBA8.1, 1, false));
            assert_eq!(marked, want, "writer {samples} samples, storage {storage}, kernels {kernels}");
            // Both are.
            let marked = cells(caps(kernels), (RGBA8.0, RGBA8.1, samples, storage), (RGBA8.0, RGBA8.1, samples, storage));
            assert_eq!(marked, want, "both {samples} samples, storage {storage}, kernels {kernels}");
            // One side with the storage use, the other without: refused by the side without.
            let marked = cells(caps(kernels), (RGBA8.0, RGBA8.1, samples, true), (RGBA8.0, RGBA8.1, samples, false));
            assert!(marked.is_empty(), "a partner without the storage use keeps today's mark");
        }
    }
    // Must change nothing: one-sample pairs are owed whatever the device says about the kernels.
    for kernels in [false, true] {
        let marked = cells(caps(kernels), (RGBA8.0, RGBA8.1, 1, false), (RGBA8.0, RGBA8.1, 1, false));
        assert_eq!(marked, owed_cells(), "kernels {kernels}");
    }
}

/// A multisampled depth image has no storage format: it keeps today's mark whatever the report says (its native answer is `depth_restore`'s
/// per-sample attachment route, a separate piece).
#[test]
fn msaa_depth_partner_unchanged() {
    for (storage, kernels) in [(false, false), (true, true)] {
        let layout = layout_of(27, 56, 128, 128, 1, 1);
        let mut d = entry(A, layout, vk::Format::D32_SFLOAT, Made::Depth, 1, 2);
        d.samples = 4;
        d.msaa_storage = storage;
        let c = TransferCaps { msaa_kernels: kernels, depth_range_unrestricted: true, ..TransferCaps::default() };
        let cells = BTreeSet::from([(0u32, 0u32)]);
        assert!(!partner_takes_bytes(&d, &cells, c), "depth partner, storage {storage}, kernels {kernels}");
        assert!(!writer_gives_bytes(&d, c), "depth writer, storage {storage}, kernels {kernels}");
        assert_eq!(msaaimg::store_refusal_of(d.samples, d.format, storage && kernels), Some(name::IMAGE_MSAA_DEPTH));
    }
}

/// ALIAS-12D (fixm6alias4m): a multisampled depth image is served as the made-up device report allows (`msaaroute`): a plane copied bitwise with the colour scratch,
/// a D32 plane refilled only with the depth-range extension, no route for a stencil-carrying format; without the copy it keeps today's mark.
#[test]
fn msaa_depth_partner_follows_the_report() {
    use crate::gpu::native_frame::images::msaaroute::{Counts, MsaaCaps};
    let counts = [vk::SampleCountFlags::TYPE_2 | vk::SampleCountFlags::TYPE_4 | vk::SampleCountFlags::TYPE_8; 5] as Counts;
    let report = |copy: bool, range: bool| TransferCaps {
        depth_range_unrestricted: range,
        msaa_kernels: true,
        msaa_route: MsaaCaps { depth_color_copy: copy, attachment_kernels: false, scratch_storage: counts, scratch_attach: Counts::default() },
        ..TransferCaps::default()
    };
    let cells = BTreeSet::from([(0u32, 0u32)]);
    for (format, layout_mode) in [(vk::Format::D32_SFLOAT, 56u16), (vk::Format::D16_UNORM, 56)] {
        let mut d = entry(A, layout_of(27, layout_mode, 128, 128, 1, 1), format, Made::Depth, 1, 2);
        d.samples = 4;
        let wide = format == vk::Format::D32_SFLOAT;
        // No depth copy in the report: today's mark, writer too.
        assert!(!partner_takes_bytes(&d, &cells, report(false, true)), "{format:?} without the copy");
        assert!(!writer_gives_bytes(&d, report(false, true)), "{format:?} without the copy");
        // The copy, and the range for a D32 partner.
        assert_eq!(msaa_refusal_of(&d, report(true, true), msaaroute::Move::ToImage), None, "{format:?}");
        assert_eq!(msaa_refusal_of(&d, report(true, false), msaaroute::Move::ToImage), wide.then_some(IMAGE_REFILL_DEPTH_RANGE), "{format:?} partner without the range");
        assert_eq!(msaa_refusal_of(&d, report(true, false), msaaroute::Move::ToGuest), None, "{format:?} writer without the range is served");
    }
}

fn msaa_refusal_of(e: &Entry, caps: TransferCaps, mv: msaaroute::Move) -> Option<&'static str> {
    msaaroute::refusal(e, caps, mv)
}

/// A repacked 10_10_10_2 image is owed and gives bytes both ways (the kernels' rotate bit is the device twin of the CPU's `repack_texel`): plain to
/// repacked, repacked to plain, repacked to repacked. The transfer decision itself (`transfer_between`) still names the repack, so every
/// other caller keeps its refusal (`image_repack_transfer`).
#[test]
fn repacked_partner_and_writer_are_owed_both_ways() {
    for (writer, partner) in [(RGBA8, PACKED), (PACKED, RGBA8), (PACKED, PACKED)] {
        let (s, p, marked) = handoff(caps(false), (writer.0, writer.1, 1, false), (partner.0, partner.1, 1, false));
        assert_eq!(marked, owed_cells(), "{writer:?} -> {partner:?}");
        assert!(s.active.surfaces[&p].alias_holes.is_empty() && s.unproven_contents(p, 0, 0, (0, 1)).is_none(), "{writer:?} -> {partner:?}");
        assert_eq!(s.active.surfaces[&p].layout.as_ref().unwrap().repack, partner.0 == 44);
        let mut s = s;
        s.active.surfaces.clear();
    }
    // The decision every other caller makes is unchanged.
    let fam = |e: &Entry| crate::gpu::native_frame::images::ledger::family_of(e);
    let (plain, packed) = (entry(A, layout_of(27, 56, 64, 64, 1, 1), RGBA8.1, Made::Color, 1, 1), entry(A, layout_of(27, 44, 64, 64, 1, 1), PACKED.1, Made::Color, 1, 1));
    assert_eq!(transfer_between(&fam(&packed), &fam(&plain), TransferCaps::default()), Transfer::Refuse(name::IMAGE_REPACK_TRANSFER));
    assert!(!matches!(handoff_transfer(&packed, &plain, TransferCaps::default()), Transfer::Refuse(_)), "the repack is the kernels' business in a handoff");
    // A repacked layout whose element is not 4 bytes cannot occur: the kernels' rotate bit is for a 32-bit element (`device_words` has no words).
    for id in 44u16..=49 {
        let l = layout_of(27, id, 64, 64, 1, 1);
        assert!(l.repack && l.elem_log2 == 2 && l.device_words(0, 0, 0, l.slice_size).is_some(), "format {id}");
    }
}

/// What a handoff still refuses is what no kernel changes: a 32-bit depth partner on a device without `VK_EXT_depth_range_unrestricted`
/// (Vulkan copies: values copied into a depth aspect outside [0,1] "will be written as poison", also for `vkCmdCopyImage` with maintenance8's
/// colour/depth pairs), by the name `image_refill_depth_range`.
#[test]
fn refused_transfer_follows_the_report() {
    let layout = layout_of(27, 56, 128, 128, 1, 1);
    let colour = entry(A, layout.clone(), vk::Format::R32_SFLOAT, Made::Color, 1, 2);
    let depth = entry(A, layout.clone(), vk::Format::D32_SFLOAT, Made::Depth, 1, 2);
    for (maintenance8, range) in [(false, false), (true, false), (false, true), (true, true)] {
        let c = TransferCaps { maintenance8, depth_range_unrestricted: range, msaa_kernels: false, ..TransferCaps::default() };
        let want = match (maintenance8, range) {
            (_, false) => Transfer::Refuse(IMAGE_REFILL_DEPTH_RANGE),
            (false, true) => Transfer::ViaArena,
            (true, true) => Transfer::Direct,
        };
        assert_eq!(handoff_transfer(&colour, &depth, c), want, "maintenance8 {maintenance8}, range {range}");
        assert_eq!(transfer_between(&crate::gpu::native_frame::images::ledger::family_of(&colour), &crate::gpu::native_frame::images::ledger::family_of(&depth), c), want);
        // A depth source holds only [0,1] in a depth image of a device without the extension: depth to depth stays direct.
        assert_eq!(handoff_transfer(&depth, &depth, c), Transfer::Direct, "maintenance8 {maintenance8}, range {range}");
    }
    // Must change nothing: colour to colour, and the sample counts and repack are the kernels' business (`handoff_transfer` names none of them).
    let (plain, packed) = (entry(A, layout_of(27, 56, 64, 64, 1, 1), RGBA8.1, Made::Color, 1, 1), entry(A, layout_of(27, 44, 64, 64, 1, 1), PACKED.1, Made::Color, 1, 1));
    let mut ms = entry(A, layout_of(27, 56, 64, 64, 1, 1), RGBA8.1, Made::Color, 1, 1);
    ms.samples = 4;
    for c in [TransferCaps::default(), TransferCaps { maintenance8: true, depth_range_unrestricted: true, msaa_kernels: true, ..TransferCaps::default() }] {
        for (a, b) in [(&plain, &plain), (&ms, &plain), (&plain, &ms), (&ms, &ms), (&plain, &packed), (&packed, &plain)] {
            assert!(!matches!(handoff_transfer(a, b, c), Transfer::Refuse(_)), "{c:?}");
        }
    }
}

/// The refill plan of a multisampled partner: the sample gate of `refill_plan_with` is served where the device reports the storage use and the
/// kernels (`msaa_refill_served`) and is `image_msaa_copy_unserved` (the same name and order as before) where it is not; a one-sample partner's
/// plan does not depend on the multisample facts. (No device here: a plan that reached a layer sync of a multisampled image would ask the
/// device, so the cells are marked by a buffer write that the arena holds whole and the plan has nothing to sync.)
#[test]
fn refill_plan_msaa() {
    let layout = layout_of(27, 56, 128, 128, 1, 1);
    let ss = layout.slice_size;
    for samples in [1u32, 2, 4, 8] {
        for (storage, kernels) in [(false, false), (true, false), (false, true), (true, true)] {
            let c = caps(kernels);
            let mut s = NativeImages::new();
            s.refills.transfer_caps = Some(c);
            let mut e = entry(A, layout.clone(), RGBA8.1, Made::Color, 1, 8);
            (e.samples, e.msaa_storage) = (samples, storage);
            s.surf_insert(A, e);
            s.link_overlaps(A);
            s.contents.ledger.record_levels(A, 0, 0, (0, 8));
            let arena = Arn::new(A, 12 * ss as usize);
            arena.record_device_write(GuestRange { base: A, len: 2 * ss });
            ImageStore::memory_written(&mut s, GuestRange { base: A, len: 2 * ss });
            let served = owed::msaa_refill_served(&s.active.surfaces[&A], c);
            assert_eq!(served, samples > 1 && storage && kernels, "samples {samples}, storage {storage}, kernels {kernels}");
            let planned = s.refill_plan(&arena, A, (0, 0), (0, 8), c, &|| true);
            if samples > 1 && !served {
                assert_eq!(planned.unwrap_err(), name::IMAGE_MSAA_COPY, "samples {samples}, storage {storage}, kernels {kernels}");
            } else {
                let plan = planned.unwrap().unwrap();
                assert_eq!(plan.cells.iter().map(|x| (x.level, x.layer)).collect::<Vec<_>>(), owed_cells(), "samples {samples}, storage {storage}, kernels {kernels}");
            }
            s.active.surfaces.clear();
        }
    }
}
