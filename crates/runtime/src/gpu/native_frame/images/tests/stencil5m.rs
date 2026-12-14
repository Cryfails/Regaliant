//! The stencil plane of a multisampled depth-stencil partner of a handoff (fixm6alias5m): whole layers a write covers are owed and kept as a debt that every
//! way a debt ends (the writer changes, a recorded write of unknown extent, the image's own write) forfeits to today's mark; a layer covered in part, a plane of
//! one sample, a device report without the route and a write that meets no stencil byte are decided as before. Every device fact is a made-up report
//! (`TransferCaps`), never a card. The ledger is pure (no device); the moves are checked by `devalias4m`'s device tests.

use super::*;
use super::refill::entry;
use crate::gpu::native_frame::issue::seam::RefillUse;
use crate::gpu::native_frame::detile::{NativeLayout, SurfaceDesc};
use crate::gpu::native_frame::images::alias::stencil_msaa::{stencil_split, StencilPart};
use crate::gpu::native_frame::images::depth_layout::{DepthLayout, PlaneLayout};
use crate::gpu::native_frame::images::msaaroute::{Counts, MsaaCaps};

pub(super) const DEPTH: u64 = 0x100_0000;
pub(super) const STENCIL: u64 = 0x300_0000;
pub(super) const LAYERS: u32 = 2;

/// A made-up device report: the fused kernels, the bitwise copy and a scratch of every size at 2, 4 and 8 samples (or none of them).
pub(super) fn caps(route: bool) -> TransferCaps {
    let all = [vk::SampleCountFlags::TYPE_2 | vk::SampleCountFlags::TYPE_4 | vk::SampleCountFlags::TYPE_8; 5] as Counts;
    TransferCaps {
        msaa_kernels: route,
        depth_range_unrestricted: true,
        msaa_route: MsaaCaps { depth_color_copy: route, attachment_kernels: false, scratch_storage: if route { all } else { Counts::default() }, scratch_attach: Counts::default() },
        ..TransferCaps::default()
    }
}

pub(super) fn ms_layout(format: u16, samples: u32) -> NativeLayout {
    let desc = SurfaceDesc { sw_mode: 27, format, width: 64, height: 64, levels: 1, slices: LAYERS, linear_pitch: None };
    // A plane of one sample is an ordinary layout (the multisample form models 2, 4 and 8 fragments only).
    if samples <= 1 { NativeLayout::for_game(&desc).unwrap() } else { NativeLayout::for_game_msaa(&desc, samples).unwrap() }
}

/// A depth-stencil image at `DEPTH` (D32 plane, 4 bytes) with its stencil plane at `STENCIL` (one byte an element), `LAYERS` layers.
pub(super) fn partner(format: vk::Format, samples: u32) -> Entry {
    let (dl, sl) = (ms_layout(56, samples), ms_layout(1, samples));
    let mut e = entry(DEPTH, dl.clone(), format, Made::Depth, 1, LAYERS);
    e.samples = samples;
    let desc = |format| SurfaceDesc { sw_mode: 27, format, width: 64, height: 64, levels: 1, slices: LAYERS, linear_pitch: None };
    e.depth_layout = Some(DepthLayout { depth: Some(PlaneLayout::from_native(DEPTH, desc(56), &dl, samples)), stencil: Some(PlaneLayout::from_native(STENCIL, desc(1), &sl, samples)), conv: depth_formats::DepthConv::Exact });
    e.aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    e.stencil = Some((STENCIL, sl.slice_size * u64::from(LAYERS)));
    e
}

pub(super) fn stride() -> u64 {
    ms_layout(1, 4).slice_size
}

#[test]
fn fixdwb1_stencil_export_windows_preserve_the_buffer_word_at_every_sample_count() {
    use super::refill::Arn;
    use crate::gpu::native_frame::images::alias::stencil_home::StencilLayer;
    use crate::gpu::native_frame::images::plane_msaa::PlaneMsaaOffer;

    for samples in [1, 2, 4, 8] {
        let mut s = NativeImages::new();
        let mut offer = caps(true);
        offer.msaa_route.attachment_kernels = true;
        offer.msaa_route.scratch_attach = offer.msaa_route.scratch_storage;
        s.refills.transfer_caps = Some(offer);
        s.refills.plane_msaa = Some(PlaneMsaaOffer { push_descriptor: true, attachment: true, ..PlaneMsaaOffer::NONE });
        let e = partner(vk::Format::D32_SFLOAT_S8_UINT, samples);
        let p = e.depth_layout.unwrap().stencil.unwrap();
        let r = p.layer_range(0).unwrap();
        s.surf_insert(DEPTH, e);
        let arena = Arn::new(r.base, r.len as usize);
        s.stencil_db_written(DEPTH, (0, 1), true);
        let over = GuestRange { base: r.base + 8, len: 4 };
        arena.record_device_write(over);
        s.homes_memory_written(over);
        let newest = s.stencil_layer_state(&arena, DEPTH, &s.active.surfaces[&DEPTH], 0);
        let windows = vec![(r.base, over.base), (over.base + over.len, r.base + r.len)];
        assert_eq!(newest, StencilLayer::Image(Some(windows.clone())), "{samples} samples");
        if let Some(ms) = p.msaa_layout() {
            for (lo, hi) in windows {
                let words = ms.plane_words_all(0, lo - r.base, hi - r.base).unwrap();
                assert_eq!((words[9] as u64, words[10] as u64), (lo - r.base, hi - r.base));
            }
        }
        done(s);
    }
}

/// The memory of the stencil layers `a..z`.
fn layers(a: u32, z: u32) -> (u64, u64) {
    (STENCIL + u64::from(a) * stride(), STENCIL + u64::from(z) * stride())
}

/// `stencil_split` decides what a write's spans give the stencil plane: whole layers are owed, the rest of the write is the depth plane's, a layer covered in part,
/// a plane of one sample, a partner with HTILE and a device without the route are the names that keep today's mark, and a write that meets no stencil byte (or a
/// partner with no stencil plane) is None: nothing changes for it.
#[test]
fn the_stencil_split_gives_whole_layers_and_names_the_rest() {
    let p = partner(vk::Format::D32_SFLOAT_S8_UINT, 4);
    let on = |s: &[(u64, u64)]| stencil_split(&p, s, caps(true));
    // Both layers; one layer; the depth plane's span is the rest.
    assert_eq!(on(&[layers(0, 2)]), Ok(Some(StencilPart { layers: vec![0, 1], spans: vec![layers(0, 1), layers(1, 2)], rest: vec![] })));
    assert_eq!(on(&[layers(1, 2)]), Ok(Some(StencilPart { layers: vec![1], spans: vec![layers(1, 2)], rest: vec![] })));
    assert_eq!(on(&[(DEPTH, DEPTH + 0x1000), layers(0, 1)]), Ok(Some(StencilPart { layers: vec![0], spans: vec![layers(0, 1)], rest: vec![(DEPTH, DEPTH + 0x1000)] })));
    // Two writer cells that touch are one write of the plane (merged before the layer test).
    let mid = layers(0, 1).1 - 4096;
    assert_eq!(on(&[(layers(0, 1).0, mid), (mid, layers(0, 2).1)]).unwrap().unwrap().layers, vec![0, 1]);
    // A span that starts before the plane and ends inside it is cut: the part before is the rest.
    let cut = on(&[(STENCIL - 0x100, layers(0, 1).1)]).unwrap().unwrap();
    assert_eq!((cut.layers, cut.rest), (vec![0], vec![(STENCIL - 0x100, STENCIL)]));
    // A layer covered in part keeps today's mark, by the name of what is not proven (no write of the stencil aspect is recorded).
    assert_eq!(on(&[(layers(0, 1).0, layers(0, 1).1 - 1)]), Err(name::IMAGE_GUEST_DEPTH_UNSERVED));
    assert_eq!(on(&[(layers(0, 1).0 + 1, layers(0, 2).1)]), Err(name::IMAGE_GUEST_DEPTH_UNSERVED));
    // No stencil byte met: None, whatever the report says; so for a partner with no stencil plane.
    assert_eq!(on(&[(DEPTH, DEPTH + 0x1000)]), Ok(None));
    assert_eq!(stencil_split(&p, &[layers(0, 2)], TransferCaps::default()).map(|_| ()), Err(name::IMAGE_MSAA_DEPTH));
    assert_eq!(stencil_split(&p, &[(DEPTH, DEPTH + 1)], TransferCaps::default()), Ok(None));
    let mut no_stencil = partner(vk::Format::D32_SFLOAT_S8_UINT, 4);
    no_stencil.depth_layout = no_stencil.depth_layout.map(|d| DepthLayout { stencil: None, ..d });
    assert_eq!(stencil_split(&no_stencil, &[layers(0, 2)], caps(true)), Ok(None));
    // A plane of one sample is the buffer copy's (`upload.rs`), not this route.
    assert_eq!(stencil_split(&partner(vk::Format::D32_SFLOAT_S8_UINT, 1), &[layers(0, 2)], caps(true)), Err(name::IMAGE_GUEST_DEPTH_UNSERVED));
    // The report decides the route; a count it does not list is the same name.
    let mut few = caps(true);
    few.msaa_route.scratch_storage[0] = vk::SampleCountFlags::TYPE_2;
    assert_eq!(stencil_split(&p, &[layers(0, 2)], few).map(|_| ()), Err(name::IMAGE_MSAA_DEPTH));
    assert!(stencil_split(&partner(vk::Format::D32_SFLOAT_S8_UINT, 2), &[layers(0, 2)], few).is_ok());
}

/// A writer of the same shape as the stencil plane (one byte an element, `LAYERS` layers, every layer over the plane's) and a depth-stencil partner, made-up report.
fn handoff(samples: u32, route: bool, edit: impl FnOnce(&mut Entry)) -> (NativeImages, u64, u64) {
    let mut s = NativeImages::new();
    s.refills.transfer_caps = Some(caps(route));
    let mut p = partner(vk::Format::D32_SFLOAT_S8_UINT, samples);
    edit(&mut p);
    let wl = ms_layout(1, samples);
    let mut w = entry(STENCIL, wl, vk::Format::R8_UINT, Made::Color, 1, LAYERS);
    (w.samples, w.msaa_storage) = (samples, true);
    s.surf_insert(STENCIL, w);
    s.surf_insert(DEPTH, p);
    let wb = STENCIL;
    s.link_overlaps(wb);
    s.link_overlaps(DEPTH);
    s.contents.ledger.record_levels(DEPTH, 0, 0, (0, LAYERS));
    s.mark_written_levels(wb, 0, 0, (0, LAYERS));
    (s, DEPTH, wb)
}

fn owed(s: &NativeImages, b: u64) -> Vec<u32> {
    s.refills.refill.record(b).map(|r| r.stencil.iter().copied().collect()).unwrap_or_default()
}

fn done(mut s: NativeImages) {
    s.active.surfaces.clear();
}

/// The handoff of a write that covers the stencil plane whole: the layers are owed (and no depth cell: the write meets none), the open group that holds the partner
/// ends at its next draw, and the debt is the writer's spans. With the report offering no route, or a partner of one sample, today's mark: nothing owed, the
/// stencil layers' cells unproven.
#[test]
fn a_write_over_the_whole_stencil_plane_is_owed_to_the_stencil_aspect() {
    for samples in [2u32, 4, 8] {
        let (s, p, w) = handoff(samples, true, |_| {});
        assert_eq!(owed(&s, p), vec![0, 1], "{samples} samples");
        let rec = s.refills.refill.record(p).unwrap();
        assert!(rec.cells().is_empty() && !rec.all(), "no depth cell is owed");
        assert_eq!(rec.alias().iter().map(|a| (a.0, a.1, a.2)).collect::<Vec<_>>(), vec![(layers(0, 2).0, layers(0, 2).1, w)]);
        assert!(s.stencil_owed(p) && s.refill_owed(&[RefillUse::Target { base: p, level: 0, layers: (0, LAYERS) }]));
        assert!(s.active.surfaces[&p].alias_holes.is_empty(), "no cell is marked unproven");
        done(s);
    }
    // No route in the report: today's mark (the stencil layers' depth cells are unproven), nothing owed.
    let (s, p, _) = handoff(4, false, |_| {});
    assert!(owed(&s, p).is_empty() && !s.stencil_owed(p));
    assert!(!s.active.surfaces[&p].alias_holes.is_empty() || s.unproven_contents(p, 0, 0, (0, 1)).is_some());
    done(s);
    // A plane of one sample is not this route's.
    let (s, p, _) = handoff(1, true, |_| {});
    assert!(owed(&s, p).is_empty());
    done(s);
}

/// Every way a debt ends forfeits the layer to today's mark, and a debt the others hold stays: the writer leaves or changes, a recorded write of unknown extent over
/// one layer, the image's own write over the layers.
#[test]
fn a_stencil_debt_is_forfeited_by_every_way_it_ends() {
    // The writer leaves the store (or is replaced): both layers are given up.
    let (mut s, p, w) = handoff(4, true, |_| {});
    s.alias_source_left(w);
    assert!(owed(&s, p).is_empty() && !s.stencil_owed(p) && s.refills.refill.record(p).is_none_or(|r| r.alias().is_empty()));
    assert!(!s.active.surfaces[&p].alias_holes.is_empty() || s.unproven_contents(p, 0, 0, (0, LAYERS)).is_some(), "today's mark");
    done(s);
    // A recorded buffer write of unknown extent over layer 1: that layer is given up, layer 0 stays owed.
    let (mut s, p, _) = handoff(4, true, |_| {});
    let hit = layers(1, 2);
    ImageStore::memory_written(&mut s, GuestRange { base: hit.0 + 8, len: 16 });
    assert_eq!(owed(&s, p), vec![0]);
    assert_eq!(s.refills.refill.record(p).unwrap().alias().iter().map(|a| (a.0, a.1)).collect::<Vec<_>>(), vec![layers(0, 1)]);
    done(s);
    // A write over memory that meets no owed layer changes nothing.
    let (mut s, p, _) = handoff(4, true, |_| {});
    ImageStore::memory_written(&mut s, GuestRange { base: DEPTH + 0x40, len: 16 });
    assert_eq!(owed(&s, p), vec![0, 1]);
    done(s);
    // The image's own recorded write over a layer it is owed, that is not known to cover it whole: the debt is given up (the cells keep today's mark).
    let (mut s, p, _) = handoff(4, true, |_| {});
    s.alias_own_debt(p, &Reach::Spans(vec![layers(1, 2)]), true);
    assert_eq!(owed(&s, p), vec![0]);
    s.alias_own_debt(p, &Reach::Unknown, true);
    assert!(owed(&s, p).is_empty() && !s.stencil_owed(p));
    done(s);
    // Must change nothing: a record that owes no stencil layer is as it was, and a store with no record answers false at one lookup.
    let (mut s, p, _) = handoff(4, true, |_| {});
    s.refills.refill.stale.clear();
    assert!(!s.stencil_owed(p) && s.stencil_owed_meeting(p, &[layers(0, 2)]).is_empty());
    done(s);
}
