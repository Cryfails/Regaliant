//! Device tests of the image store's tables (lane im1imgdev): the view table of an image (`Entry.views`, `view_in`), the target table
//! (`target`) and the copy of a depth plane to a colour image and back (`depth_plane_to_colour`, `import_planes`). Each test makes
//! small images through `NativeImages` on the device, records the store's own work through the real recorder (`VkRecorder`) and checks
//! handles and bytes. A machine with no Vulkan device skips every test (each prints why), like `fmtbuf_device_tests`.
//!
//! Rules, from the primary text:
//! - Vulkan spec, VkImageViewCreateInfo and VkImageViewUsageCreateInfo valid usage: a view's `usage` must be a subset of the image's
//!   usage, so a sampled, a storage, a colour-attachment and a depth-attachment view of one image are four different views, and an
//!   image has one view for each description (type, format, aspect, swizzle, subresource range, usage).
//! - Vulkan spec, VkImageViewCreateInfo: `components` of a view used as an attachment must be the identity swizzle; the attachment
//!   view's `subresourceRange` names the bound slices (`baseArrayLayer`, `layerCount`) and must lie inside the image's layers.
//! - RDNA 2 ISA 8.2.6 Table 45 (T# fields): DST_SEL_X/Y/Z/W (word 3 bits 11:0), BASE_LEVEL (111:108) and LAST_LEVEL (115:112) make
//!   the view's swizzle and level interval; two T#s that differ in one of them are two views of one image.
//! - Vulkan spec, "Depth/Stencil Aspect Copies": `vkCmdCopyImageToBuffer` and `vkCmdCopyBufferToImage` on the depth aspect of
//!   D32_SFLOAT write and read packed 32-bit floats, of D16_UNORM packed 16-bit unorm values, so the bytes pass through a buffer
//!   between a depth image and the colour image of the same texel size unchanged.
//!
//! Cost per frame of the rules under test: none from these tests; the tables cost one hash lookup per T# or target per use under the
//! store lock, and a plane copy two transfer commands once per swap.

use super::*;
use crate::gpu::native_frame::issue::arena::Written;
use crate::gpu::native_frame::issue::barrier::VkRecorder;
use crate::gpu::native_frame::issue::seam::fakes::OneRun;
use crate::gpu::native_frame::issue::seam::HoleSink;
use crate::gpu::vk as gvk;

mod join;

struct ImageParity;

impl crate::gpu::native_frame::issue::allwhy::ParityFixture for ImageParity {
    type Outcome = (Result<vk::ImageView, &'static str>, Result<vk::ImageView, &'static str>, usize);

    fn run<D, P>(&self, run_all: bool) -> Self::Outcome
    where
        D: crate::gpu::native_frame::issue::allwhy::ReplayDiagnostics,
        P: crate::gpu::native_frame::prtpics::policy::Policy,
    {
        use ash::vk::Handle as _;
        use crate::gpu::native_frame::compute::{At, Verdict};
        let mut store = NativeImages::<WithPictures<D::Images, P>>::with_diagnostics();
        store.texture_decode.lax_unread = run_all;
        if P::ENABLED { store.log_writers(); }
        let layout = super::refill::layout_of(0, 56, 16, 16, 1, 6);
        let mut e = super::refill::entry(A, layout, vk::Format::R8G8B8A8_UNORM, Made::Texture, 1, 6);
        e.image = vk::Image::from_raw(1);
        let bad = ViewKey { ty: vk::ImageViewType::CUBE.as_raw(), format: vk::Format::D32_SFLOAT.as_raw(),
            aspect: vk::ImageAspectFlags::COLOR.as_raw(), comps: [0; 4], levels: (0, 1), layers: (0, 6), min_lod: 0, slices: (0, 0), purpose: Purpose::Sampled };
        let good = ViewKey { ty: vk::ImageViewType::TYPE_2D.as_raw(), format: e.format.as_raw(), layers: (0, 1), ..bad };
        let view = vk::ImageView::from_raw(2);
        e.views.insert(good, view);
        store.active.surfaces.insert(A, e);
        let at = At { queue: 1, submit: 2, packet: 0x2000, seq: 3 };
        store.set_command(at.cmd());
        let mut totals = D::Totals::default();
        let mut frame = D::start(&totals, 4);
        if D::ENABLED { store.observe_image_frame(4); store.observe_image_command(at); }
        let missed = store.view(A, bad);
        let hit = store.view(A, good);
        store.log_read(A, &|| "cached sampled view".into());
        let pictures = store.take_prt_reads();
        assert_eq!(pictures.bases.into_iter().collect::<Vec<_>>(), if P::ENABLED { vec![A] } else { Vec::new() });
        assert!(!pictures.resolver);
        assert_eq!(store.census_on(), <D::Census as crate::gpu::native_frame::issue::allwhy::Census>::ENABLED);
        if D::ENABLED {
            let frame = D::collecting(&mut frame);
            let opcode = crate::hle::libs::agc_cmd::op::DRAW_INDEX_AUTO;
            let evidence = frame.start(at, opcode);
            let arena = OneRun { base: A, bytes: Vec::new(), save_holes: Vec::new() };
            store.observe_refill_view(&arena, A, (0, 0), (0, 1), false, evidence);
            store.observe_image_writes(at.cmd(), false, evidence, None);
            assert!(evidence.contains(name::IMAGE_CUBE_UNSUPPORTED));
            // fixm4tgt: the cube refusal is the view's native stop; the format's usage rule after it is research only.
            assert!(!evidence.contains(name::IMAGE_FORMAT_USAGE));
            assert!(evidence.reason_lines().iter().any(|line| line.starts_with(&format!("research {}: ", name::IMAGE_FORMAT_USAGE))
                && line.ends_with(&format!("after native stop at {}", name::IMAGE_CUBE_UNSUPPORTED))));
            frame.finish(at, opcode, Verdict::Skip(name::IMAGE_CUBE_UNSUPPORTED), Some(name::IMAGE_CUBE_UNSUPPORTED.into()), false, false);
        }
        let what_if = <D::WhatIf as crate::gpu::native_frame::issue::allwhy::what_if::Policy>::ENABLED;
        if what_if {
            store.finish_image_what_if(D::what_if(&mut frame));
        }
        let views = store.active.surfaces[&A].views.len();
        store.active.surfaces.clear();
        let report = D::finish(frame, &mut totals);
        assert_eq!(missed, Err(name::IMAGE_CUBE_UNSUPPORTED));
        assert_eq!(hit, Ok(view));
        assert_eq!(report.is_some(), D::ENABLED);
        assert_eq!(report.as_deref().is_some_and(|r| r.contains("# WHATIF")), what_if);
        // This fixture has no refill debt, so it cannot claim a sealed refill decision.
        assert!(report.as_deref().is_none_or(|r| !r.contains("image_seal check=image.refill.route")));
        (missed, hit, views)
    }
}

#[test]
fn allwhy_image_view_miss_and_cache_hit_preserve_native_outcomes_across_replay_policies() {
    crate::gpu::native_frame::issue::allwhy::check_parity(ImageParity);
}

/// Where the test arena starts and how far it goes: every base below is inside it.
const ARENA: u64 = 0x1000_0000;
const ARENA_LEN: usize = 0x40_0000;
/// Three bases, 1 MiB apart (a 256x256 RGBA8 chain of six levels is 340 KiB).
const A: u64 = ARENA;
const B: u64 = ARENA + 0x10_0000;
const C: u64 = ARENA + 0x20_0000;

struct Sink;

impl HoleSink for Sink {
    fn hole(&mut self, _h: Hole) {}
}

struct Rig {
    rec: VkRecorder,
    arena: OneRun,
    _one: crate::mem::test_state::GroupGuard,
}

/// Bytes the read-back helpers returned since the rig took the device lock: what a test compared (RUN lines print it).
static COMPARED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A device test that ran to its end says so: the device's name and the bytes it read back to compare (a test that skipped prints
/// "skipped" and why; one that compared nothing fails here, so a run that did no work cannot pass).
fn ran(what: &str, detail: &str) {
    let c = gvk::ctx();
    let props = unsafe { c.instance.get_physical_device_properties(c.pdev) };
    let name = props.device_name_as_c_str().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let compared = COMPARED.swap(0, std::sync::atomic::Ordering::SeqCst);
    assert!(compared > 0, "{what}: no byte was read back from the device");
    eprintln!("DEVICE-RUN {what}: ran on device '{name}', compared {compared} bytes read back from device images ({detail})");
}

/// The device and a recorder, or why not.
fn rig(what: &str) -> Option<Rig> {
    let one = crate::mem::test_state::DEVICE.lock();
    if let Err(e) = gvk::init() {
        eprintln!("{what} skipped: no Vulkan device ({e})");
        return None;
    }
    let rec = match VkRecorder::new(Vec::new(), Arc::new(Written::default())) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("{what} skipped: no recorder ({e})");
            return None;
        }
    };
    COMPARED.store(0, std::sync::atomic::Ordering::SeqCst);
    Some(Rig { rec, arena: OneRun { base: ARENA, bytes: vec![0u8; ARENA_LEN], save_holes: Vec::new() }, _one: one })
}

impl Rig {
    fn io<'a>(&'a mut self, sink: &'a mut Sink) -> Io<'a> {
        Io { arena: &self.arena, rec: &mut self.rec, holes: sink }
    }

    /// Submits what is recorded and waits; the store's upload buffers are free after.
    fn flush<D: ImageDiagnostics>(&mut self, store: &mut NativeImages<D>) {
        self.rec.submit_wait().expect("submit");
        store.release_staging();
    }
}

/// A T# of 256x256 RGBA8 at `base` with `levels` mips viewing `first..=last`, dst_sel `dst` (identity: 4 | 5 << 3 | 6 << 6 | 7 << 9).
fn t_sharp(base: u64, levels: u32, first: u32, last: u32, dst: u32) -> [u32; 8] {
    let mut w = view_tsharp(levels, first, last, 1);
    w[0] = (base >> 8) as u32;
    w[3] = (w[3] & !0xFFF) | dst;
    w
}

const IDENTITY_DST: u32 = 4 | (5 << 3) | (6 << 6) | (7 << 9);

fn views_of(store: &NativeImages, base: u64) -> Vec<ViewKey> {
    store.active.surfaces[&base].views.keys().copied().collect()
}

fn colour_target(base: u64, layers: u32, slice: u32, slice_count: u32) -> TargetSpec {
    TargetSpec { base, format: vk::Format::R8G8B8A8_UNORM, width: 64, height: 64, layers, slice, slice_count, sw_mode: 27, compressed: false, stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact }
}

fn depth_target(base: u64, format: vk::Format) -> TargetSpec {
    TargetSpec { base, format, width: 64, height: 64, layers: 1, slice: 0, slice_count: 1, sw_mode: 24, compressed: false, stencil: false, stencil_base: 0, stencil_tiled: false, stencil_sw_mode: 0, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact }
}

/// The usage the Vulkan spec's VkImageViewUsageCreateInfo lets a view of this purpose ask for.
fn usage_of_purpose(p: Purpose) -> vk::ImageUsageFlags {
    match p {
        Purpose::Sampled => vk::ImageUsageFlags::SAMPLED,
        Purpose::Storage => vk::ImageUsageFlags::STORAGE,
        Purpose::Color => vk::ImageUsageFlags::COLOR_ATTACHMENT,
        Purpose::Depth => vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
    }
}

fn next_command<D: ImageDiagnostics>(store: &mut NativeImages<D>) {
    store.contents.ledger.cmd += 1;
}

// ---------------------------------------------------------------------------------------------
// The view table
// ---------------------------------------------------------------------------------------------

#[test]
fn one_t_sharp_gives_one_view() {
    let Some(mut rig) = rig("one_t_sharp_gives_one_view") else { return };
    let mut store = NativeImages::new();
    let mut sink = Sink;
    // A 3-level image; the creating T# views every level.
    let all = t_sharp(A, 3, 0, 2, IDENTITY_DST);
    let first = store.texture(&mut rig.io(&mut sink), &all, false).unwrap_or_else(|e| panic!("texture: {e}"));
    assert_eq!(first.base, A);
    // The same T# used again while nothing changed gives the same surface: the same image and the same view handle, and no second
    // view is in the table (one hash lookup, no Vulkan call).
    for _ in 0..4 {
        let again = store.texture(&mut rig.io(&mut sink), &all, false).unwrap();
        assert_eq!(again, first);
    }
    assert_eq!(store.active.surfaces.len(), 1);
    assert_eq!(store.active.surfaces[&A].views.len(), 1, "{:?}", views_of(&store, A));
    // A flush and a second use: the submit changes nothing about the table.
    rig.flush(&mut store);
    assert_eq!(store.texture(&mut rig.io(&mut sink), &all, false).unwrap().view, first.view);
    assert_eq!(store.active.surfaces[&A].views.len(), 1);
    // A T# of another swizzle (DST_SEL X and Y swapped, ISA Table 45 word 3 bits 11:0) is another view of the same image, made once.
    let swapped = t_sharp(A, 3, 0, 2, 5 | (4 << 3) | (6 << 6) | (7 << 9));
    let s1 = store.texture(&mut rig.io(&mut sink), &swapped, false).unwrap();
    assert_eq!(s1.image, first.image);
    assert_ne!(s1.view, first.view);
    assert_eq!(store.active.surfaces[&A].views.len(), 2);
    assert_eq!(store.texture(&mut rig.io(&mut sink), &swapped, false).unwrap(), s1);
    assert_eq!(store.active.surfaces[&A].views.len(), 2);
    // A T# of another level interval inside what the image was filled for (BASE_LEVEL 1, LAST_LEVEL 2, Table 45) is a third view.
    let upper = t_sharp(A, 3, 1, 2, IDENTITY_DST);
    let s2 = store.texture(&mut rig.io(&mut sink), &upper, false).unwrap();
    assert_eq!(s2.image, first.image);
    assert!(s2.view != first.view && s2.view != s1.view);
    assert_eq!(store.active.surfaces[&A].views.len(), 3);
    let levels: Vec<(u32, u32)> = { let mut v: Vec<_> = views_of(&store, A).iter().map(|k| k.levels).collect(); v.sort(); v };
    assert_eq!(levels, [(0, 3), (0, 3), (1, 2)], "the interval is the view's level range");
    // The first T# again still finds its own view, not the last one made.
    assert_eq!(store.texture(&mut rig.io(&mut sink), &all, false).unwrap().view, first.view);
    // Another image has its own table: one view, and none of the first image's handles.
    let other = store.texture(&mut rig.io(&mut sink), &t_sharp(B, 3, 0, 2, IDENTITY_DST), false).unwrap();
    assert_ne!(other.image, first.image);
    assert!(other.view != first.view && other.view != s1.view && other.view != s2.view);
    assert_eq!(store.active.surfaces[&B].views.len(), 1);
    assert_eq!(store.active.surfaces[&A].views.len(), 3, "a use of another image changes nothing here");
    rig.flush(&mut store);
}

#[test]
fn a_view_of_one_purpose_is_not_the_view_of_another() {
    let Some(mut rig) = rig("a_view_of_one_purpose_is_not_the_view_of_another") else { return };
    let mut store = NativeImages::new();
    let mut sink = Sink;
    // The colour image of a plain 256x256 RGBA8 T#: sampled and storage are both in its usage (Vulkan requires both of this format).
    let usage = NativeImages::<NoDiag>::usage_of(vk::Format::R8G8B8A8_UNORM, false);
    if !usage.contains(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::COLOR_ATTACHMENT) {
        eprintln!("a_view_of_one_purpose_is_not_the_view_of_another skipped: the device lacks sampled, storage or colour use of RGBA8 ({usage:?})");
        return;
    }
    let t = t_sharp(A, 1, 0, 0, IDENTITY_DST);
    let sampled = store.texture(&mut rig.io(&mut sink), &t, false).unwrap();
    let storage = store.texture(&mut rig.io(&mut sink), &t, true).unwrap();
    assert_eq!(sampled.image, storage.image, "one image");
    assert_ne!(sampled.view, storage.view, "a sampled view is not the storage view");
    assert_eq!(store.active.surfaces[&A].views.len(), 2);
    // The same description of every field but the purpose: each purpose has its own view, each made once.
    let sampled_key = *store.active.surfaces[&A].views.keys().find(|k| k.purpose == Purpose::Sampled).expect("the sampled key");
    let mut handles = vec![sampled.view, storage.view];
    for p in [Purpose::Color, Purpose::Storage, Purpose::Sampled] {
        let key = ViewKey { purpose: p, ..sampled_key };
        let v = store.view(A, key).unwrap_or_else(|e| panic!("{p:?} view: {e}"));
        assert_eq!(store.view(A, key).unwrap(), v, "{p:?}: made once");
        if p == Purpose::Sampled {
            assert_eq!(v, sampled.view, "the same key as the T#'s own is the T#'s view");
        } else {
            assert!(!handles.contains(&v), "{p:?} view is another handle");
            handles.push(v);
        }
    }
    // sampled (R,G,B,A swizzle), storage (identity swizzle, one level), colour (derived), storage (derived): four.
    assert_eq!(store.active.surfaces[&A].views.len(), 4, "{:?}", views_of(&store, A));
    // Every view's usage is a subset of its image's usage (VkImageViewUsageCreateInfo valid usage).
    for k in views_of(&store, A) {
        assert!(usage.contains(usage_of_purpose(k.purpose)), "{:?} is not in the image's usage {usage:?}", k.purpose);
    }
    // A depth image: its depth-attachment view and a sampled view of the same description are two views.
    let depth_usage = NativeImages::<NoDiag>::usage_of(vk::Format::D32_SFLOAT, true);
    let depth = store.target(&mut rig.io(&mut sink), depth_target(B, vk::Format::D32_SFLOAT), Made::Depth, None, None).unwrap();
    let attach_key = *store.active.surfaces[&B].views.keys().next().expect("the attachment key");
    assert_eq!(attach_key.purpose, Purpose::Depth);
    let sample_key = ViewKey { purpose: Purpose::Sampled, ..attach_key };
    let depth_sampled = store.view(B, sample_key).unwrap();
    assert_ne!(depth_sampled, depth.view);
    assert_eq!(store.view(B, sample_key).unwrap(), depth_sampled);
    assert_eq!(store.view(B, attach_key).unwrap(), depth.view);
    assert_eq!(store.active.surfaces[&B].views.len(), 2);
    for k in views_of(&store, B) {
        assert!(depth_usage.contains(usage_of_purpose(k.purpose)), "{:?} is not in the depth image's usage", k.purpose);
    }
    rig.flush(&mut store);
}

// ---------------------------------------------------------------------------------------------
// The target table
// ---------------------------------------------------------------------------------------------

#[test]
fn a_bound_target_is_made_once_and_found_again() {
    let Some(mut rig) = rig("a_bound_target_is_made_once_and_found_again") else { return };
    let mut store = NativeImages::new();
    let mut sink = Sink;
    // Not held: the first bind makes the image and its attachment view.
    let spec = colour_target(A, 1, 0, 1);
    assert!(store.active.surfaces.is_empty());
    let made = store.target(&mut rig.io(&mut sink), spec, Made::Color, None, None).unwrap_or_else(|e| panic!("target: {e}"));
    assert_eq!((made.base, made.format, made.extent.width, made.extent.height), (A, vk::Format::R8G8B8A8_UNORM, 64, 64));
    assert_eq!(store.active.surfaces.len(), 1);
    assert_eq!(store.active.surfaces[&A].made, Made::Color);
    assert_eq!(store.active.surfaces[&A].image, made.image);
    let (staged, graves) = (store.transfers.staging.len(), store.retirement.graveyard.len());
    assert_eq!(store.active.surfaces[&A].views.len(), 1);
    // The same spec again, many times: the stored surface, no second image, no upload, nothing buried, one view.
    for _ in 0..4 {
        let again = store.target(&mut rig.io(&mut sink), spec, Made::Color, None, None).unwrap();
        assert_eq!(again, made);
    }
    assert_eq!((store.active.surfaces.len(), store.transfers.staging.len(), store.retirement.graveyard.len(), store.active.surfaces[&A].views.len()), (1, staged, graves, 1));
    rig.flush(&mut store);
    assert_eq!(store.target(&mut rig.io(&mut sink), spec, Made::Color, None, None).unwrap(), made, "after a submit too");
    // A depth bind is made once the same way (its view is the depth attachment's).
    let dspec = depth_target(B, vk::Format::D32_SFLOAT);
    let depth = store.target(&mut rig.io(&mut sink), dspec, Made::Depth, None, None).unwrap_or_else(|e| panic!("depth target: {e}"));
    assert_eq!(store.active.surfaces[&B].aspect, vk::ImageAspectFlags::DEPTH);
    assert_eq!(store.active.surfaces[&B].views.keys().map(|k| k.purpose).collect::<Vec<_>>(), [Purpose::Depth]);
    let staged = store.transfers.staging.len();
    assert_eq!(store.target(&mut rig.io(&mut sink), dspec, Made::Depth, None, None).unwrap(), depth);
    assert_eq!((store.active.surfaces.len(), store.transfers.staging.len()), (2, staged));
    // Another base is another image and another view; the first is untouched.
    assert!(depth.image != made.image && depth.view != made.view);
    let third = store.target(&mut rig.io(&mut sink), colour_target(C, 1, 0, 1), Made::Color, None, None).unwrap();
    assert!(third.image != made.image && third.view != made.view);
    assert_eq!(store.active.surfaces.len(), 3);
    assert_eq!(store.target(&mut rig.io(&mut sink), spec, Made::Color, None, None).unwrap(), made);
    rig.flush(&mut store);
}

#[test]
fn the_attachment_view_has_the_slice_run() {
    let Some(mut rig) = rig("the_attachment_view_has_the_slice_run") else { return };
    let mut store = NativeImages::new();
    let mut sink = Sink;
    // One four-layer image; each bind names a slice run of it (CB_COLORn_VIEW SLICE_START and SLICE_MAX).
    let runs = [(1u32, 2u32), (0, 1), (2, 2), (0, 4), (3, 1)];
    let mut made = Vec::new();
    for (slice, count) in runs {
        let s = store.target(&mut rig.io(&mut sink), colour_target(A, 4, slice, count), Made::Color, None, None).unwrap_or_else(|e| panic!("run {slice}+{count}: {e}"));
        made.push(s);
    }
    assert_eq!(store.active.surfaces.len(), 1, "one image holds every run");
    assert_eq!(store.active.surfaces[&A].layers, 4);
    assert!(made.iter().all(|s| s.image == made[0].image));
    // Each run is its own attachment view: type 2D for one slice, 2D array for more, the run's first layer and count, one level,
    // the identity swizzle (an attachment's), the colour purpose; inside the image's layers.
    assert_eq!(store.active.surfaces[&A].views.len(), runs.len(), "{:?}", views_of(&store, A));
    for ((slice, count), s) in runs.iter().zip(&made) {
        let key = store.active.surfaces[&A].views.iter().find(|(k, v)| k.layers == (*slice, *count) && **v == s.view).map(|(k, _)| *k).unwrap_or_else(|| panic!("no view with layers {slice}+{count} is the surface's view"));
        let want_ty = if *count == 1 { vk::ImageViewType::TYPE_2D } else { vk::ImageViewType::TYPE_2D_ARRAY };
        assert_eq!(key.ty, want_ty.as_raw(), "run {slice}+{count}");
        assert_eq!((key.levels, key.comps, key.purpose, key.aspect, key.min_lod), ((0, 1), [0; 4], Purpose::Color, vk::ImageAspectFlags::COLOR.as_raw(), 0));
        assert!(key.layers.0 + key.layers.1 <= store.active.surfaces[&A].layers);
    }
    let distinct: BTreeSet<u64> = made.iter().map(|s| vk::Handle::as_raw(s.view)).collect();
    assert_eq!(distinct.len(), runs.len(), "a run is not another run's view");
    // The same run again is the same view; the table does not grow (must change nothing).
    for (i, (slice, count)) in runs.iter().enumerate() {
        let again = store.target(&mut rig.io(&mut sink), colour_target(A, 4, *slice, *count), Made::Color, None, None).unwrap();
        assert_eq!(again, made[i]);
    }
    assert_eq!(store.active.surfaces[&A].views.len(), runs.len());
    assert_eq!(store.active.surfaces.len(), 1);
    rig.flush(&mut store);
}

// ---------------------------------------------------------------------------------------------
// The depth plane copy
// ---------------------------------------------------------------------------------------------

/// A T# of a 64x64 texture of format code `fmt` (22: 32_FLOAT, 7: 16_UNORM) at `base`, swizzle mode 24, one level.
fn plane_words(base: u64, fmt: u32) -> [u32; 8] {
    let (w, h) = (64u32, 64u32);
    [(base >> 8) as u32, ((base >> 40) as u32 & 0xff) | (fmt << 20) | (((w - 1) & 3) << 30), ((w - 1) >> 2) | ((h - 1) << 14) | (1 << 31), IDENTITY_DST | (24 << 20) | (9 << 28), 0, 0, 0, 0]
}

/// 64x64 distinct texels of the plane: 32-bit floats `i / 4096` (all in [0, 1), the range a depth copy keeps) or 16-bit values `16 * i`.
fn pattern(texel: usize) -> Vec<u8> {
    (0..64 * 64u32).flat_map(|i| if texel == 4 { (i as f32 / 4096.0).to_le_bytes().to_vec() } else { ((i * 16) as u16).to_le_bytes().to_vec() }).collect()
}

/// Writes `bytes` (tightly packed texels of one 64x64 plane) into the `copy` aspect of `image` with `vkCmdCopyBufferToImage`.
fn put_plane<D: ImageDiagnostics>(rig: &mut Rig, store: &mut NativeImages<D>, image: vk::Image, image_aspect: vk::ImageAspectFlags, copy: vk::ImageAspectFlags, bytes: &[u8]) {
    rig.flush(store);
    let c = gvk::ctx();
    let (buf, mem, ptr) = c.host_buffer(bytes.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC).expect("host buffer");
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
    rig.rec.image_use(image, image_aspect, Use::TransferDst);
    let region = vk::BufferImageCopy::default()
        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: copy, mip_level: 0, base_array_layer: 0, layer_count: 1 })
        .image_extent(vk::Extent3D { width: 64, height: 64, depth: 1 });
    unsafe { c.device.cmd_copy_buffer_to_image(rig.rec.cmd(), buf, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]) };
    rig.flush(store);
    unsafe {
        c.device.unmap_memory(mem);
        c.device.destroy_buffer(buf, None);
        c.device.free_memory(mem, None);
    }
}

fn read_plane(rig: &mut Rig, image: vk::Image, image_aspect: vk::ImageAspectFlags, copy: vk::ImageAspectFlags, texel: u64) -> Vec<u8> {
    let bytes = rig.rec.read_image_regions(image, image_aspect, copy, &[(0, 0, 64, 64, 0)], 64 * 64 * texel).expect("read back");
    COMPARED.fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::SeqCst);
    bytes
}

fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    a.iter().zip(b).position(|(x, y)| x != y).or((a.len() != b.len()).then_some(a.len().min(b.len())))
}

/// The whole swap for one depth format: a depth target is made, a known pattern is put in its depth plane, a store through the float
/// T# at its base (`texture` with write) gives the plane to a colour image (`depth_plane_to_colour`) whose bytes are the pattern, and a
/// depth bind after a later command takes them back into the depth aspect (`import_planes`). `direct`: the plane is given by calling
/// `depth_plane_to_colour` itself (a format whose storage use the device may not offer).
fn plane_round_trip(what: &str, depth: vk::Format, colour: vk::Format, code: u32, texel: u64, direct: bool) {
    let Some(mut rig) = rig(what) else { return };
    let c = gvk::ctx();
    let need = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT | vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST | vk::FormatFeatureFlags::SAMPLED_IMAGE;
    if !unsafe { c.instance.get_physical_device_format_properties(c.pdev, depth) }.optimal_tiling_features.contains(need) {
        eprintln!("{what} skipped: the device has no depth attachment with transfers for {depth:?}");
        return;
    }
    let mut store = NativeImages::new();
    let mut sink = Sink;
    let spec = depth_target(B, depth);
    let pat = pattern(texel as usize);
    // The depth image, holding the pattern in its depth plane.
    let surface = store.target(&mut rig.io(&mut sink), spec, Made::Depth, None, None).unwrap_or_else(|e| panic!("{what}: depth target: {e}"));
    put_plane(&mut rig, &mut store, surface.image, surface.image_aspect, vk::ImageAspectFlags::DEPTH, &pat);
    assert_eq!(read_plane(&mut rig, surface.image, surface.image_aspect, vk::ImageAspectFlags::DEPTH, texel), pat, "{what}: the pattern is in the depth plane before the swap");
    // A read of the plane through the float T# is a view of the depth image: no copy, the same image (must change nothing).
    next_command(&mut store);
    let read = store.texture(&mut rig.io(&mut sink), &plane_words(B, code), false).unwrap_or_else(|e| panic!("{what}: plane read: {e}"));
    assert_eq!((read.image, read.aspect), (surface.image, vk::ImageAspectFlags::DEPTH), "{what}: a read keeps the depth image");
    assert_eq!((store.active.surfaces[&B].made, store.retirement.graveyard.len()), (Made::Depth, 0));
    // A swap that does not fit is refused by name and leaves the depth image as it was: another texel size, two layers.
    let words = plane_words(B, code);
    let s = texture_spec(&words).unwrap_or_else(|e| panic!("{what}: T# decode: {e}"));
    assert_eq!(s.format, colour);
    let wrong_texel = TextureSpec { format: if texel == 4 { vk::Format::R16_UNORM } else { vk::Format::R32_SFLOAT }, ..s.clone() };
    assert_eq!(store.depth_plane_to_colour(&mut rig.io(&mut sink), &wrong_texel), Err(crate::gpu::native_frame::images::name::SURFACE_ALIAS));
    assert_eq!(store.depth_plane_to_colour(&mut rig.io(&mut sink), &TextureSpec { layers: 2, ..s.clone() }), Err(crate::gpu::native_frame::images::name::SURFACE_ALIAS));
    assert_eq!((store.active.surfaces[&B].image, store.active.surfaces[&B].made, store.retirement.graveyard.len()), (surface.image, Made::Depth, 0), "{what}: a refused swap changes nothing");
    // The swap.
    next_command(&mut store);
    if direct {
        store.depth_plane_to_colour(&mut rig.io(&mut sink), &s).unwrap_or_else(|e| panic!("{what}: swap: {e}"));
        store.contents.ledger.record_levels(B, 0, 0, (0, 1));
    } else {
        let stored = store.texture(&mut rig.io(&mut sink), &words, true).unwrap_or_else(|e| panic!("{what}: store through the plane T#: {e}"));
        assert_eq!(stored.format, colour);
    }
    let e = &store.active.surfaces[&B];
    assert_eq!((e.made, e.format, e.aspect, e.levels, e.layers), (Made::Texture, colour, vk::ImageAspectFlags::COLOR, 1, 1), "{what}: the colour image of the T#");
    assert_ne!(e.image, surface.image);
    assert_eq!(store.retirement.graveyard.len(), 1, "{what}: the depth image is kept for the recorder");
    let colour_image = e.image;
    let got = read_plane(&mut rig, colour_image, vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::COLOR, texel);
    assert_eq!(first_difference(&got, &pat), None, "{what}: the colour image holds the depth plane's bytes");
    // The depth bind of a later command takes the bytes back into the depth aspect.
    next_command(&mut store);
    let can_import = texel != 4 || store.transfer_caps().depth_range_unrestricted;
    let back = store.target(&mut rig.io(&mut sink), spec, Made::Depth, None, None);
    if !can_import {
        // The test knows the float values are in range. The engine sees only
        // a written colour image, and needs the device's unrestricted copy offer.
        assert_eq!(back.unwrap_err(), IMAGE_REFILL_DEPTH_RANGE, "{what}: depth bind without a range proof");
        let e = &store.active.surfaces[&B];
        assert_eq!((e.image, e.made, store.retirement.graveyard.len()), (colour_image, Made::Texture, 1));
        rig.flush(&mut store);
        ran(what, "outbound copy and the named inbound range refusal");
        eprintln!("{what}: tested the outbound copy and the named inbound range refusal");
        return;
    }
    let back = back.unwrap_or_else(|e| panic!("{what}: depth bind after the swap: {e}"));
    let e = &store.active.surfaces[&B];
    assert_eq!((e.made, e.format, e.aspect), (Made::Depth, depth, vk::ImageAspectFlags::DEPTH), "{what}: a depth image again");
    assert_ne!(back.image, colour_image);
    let got = read_plane(&mut rig, back.image, back.image_aspect, vk::ImageAspectFlags::DEPTH, texel);
    assert_eq!(first_difference(&got, &pat), None, "{what}: the depth plane holds the colour image's bytes: the round trip keeps the pattern");
    rig.flush(&mut store);
    ran(what, "both copies verified");
    eprintln!("{what}: verified both copies");
}

#[test]
fn the_depth_plane_copy_round_trips_a_d32_pattern() {
    plane_round_trip("the_depth_plane_copy_round_trips_a_d32_pattern", vk::Format::D32_SFLOAT, vk::Format::R32_SFLOAT, 22, 4, false);
}

#[test]
fn compare_snapshot_preserves_color_owner_and_refreshes_d16_bytes() {
    let what = "compare_snapshot_preserves_color_owner_and_refreshes_d16_bytes";
    let Some(mut rig) = rig(what) else { return };
    let mut store = NativeImages::new();
    if !store.depth_compare_format(vk::Format::D16_UNORM) {
        eprintln!("{what} skipped: D16 comparison unavailable");
        return;
    }
    let mut sink = Sink;
    let color = vk::ImageAspectFlags::COLOR;
    let depth = vk::ImageAspectFlags::DEPTH;
    let words = plane_words(B, 7);
    let source = store.texture(&mut rig.io(&mut sink), &words, false).unwrap();
    assert_eq!((source.aspect, source.format), (color, vk::Format::R16_UNORM));
    let mut bytes = pattern(2);
    put_plane(&mut rig, &mut store, source.image, color, color, &bytes);
    // A recorded touch without a complete cover must not authorize any copy.
    store.contents.ledger.unprove_cell(&(B, 0, 0));
    store.contents.ledger.record_levels_must(B, 0, 0, (0, 1), &Must::Rect { rect: (0, 0, 63, 64), extent: (64, 64) });
    assert!(store.compare_snapshot(&mut rig.io(&mut sink), &words, source).unwrap().is_none());
    store.contents.ledger.record_levels(B, 0, 0, (0, 1));
    let wrong = Surface { image: vk::Image::null(), ..source };
    assert!(store.compare_snapshot(&mut rig.io(&mut sink), &words, wrong).unwrap().is_none());
    assert!(store.compare_snapshot(&mut rig.io(&mut sink), &plane_words(B, 22), source).unwrap().is_none());
    assert!(store.stand.side.is_empty());
    let copy = store.compare_snapshot(&mut rig.io(&mut sink), &words, source).unwrap().unwrap();
    assert_ne!(copy.image, source.image);
    assert_eq!((copy.aspect, copy.format), (depth, vk::Format::D16_UNORM));
    assert_eq!(read_plane(&mut rig, copy.image, depth, depth, 2), bytes);
    assert_eq!(store.written(B), Some(source));
    next_command(&mut store);
    for b in &mut bytes { *b = !*b; }
    put_plane(&mut rig, &mut store, source.image, color, color, &bytes);
    store.contents.ledger.record_levels(B, 0, 0, (0, 1));
    let again = store.compare_snapshot(&mut rig.io(&mut sink), &words, source).unwrap().unwrap();
    assert_eq!(again, copy);
    assert_eq!(read_plane(&mut rig, again.image, depth, depth, 2), bytes);
    assert_eq!(store.texture(&mut rig.io(&mut sink), &words, false).unwrap(), source);
    assert_eq!(read_plane(&mut rig, source.image, color, color, 2), bytes);
    rig.flush(&mut store);
    store.contents.ledger.slot += 1;
    let second_queue = store.compare_snapshot(&mut rig.io(&mut sink), &words, source).unwrap().unwrap();
    assert_ne!(second_queue.image, again.image);
    assert_eq!(read_plane(&mut rig, second_queue.image, depth, depth, 2), bytes);
    rig.flush(&mut store);
    store.retire(B);
    assert!(store.stand.side.is_empty());
    ran(what, "two D16 snapshots, another queue and the original R16 owner");
}

#[test]
fn the_depth_plane_copy_round_trips_a_d16_pattern() {
    // R16_UNORM storage is a device option (shaderStorageImageExtendedFormats): the swap is called directly.
    plane_round_trip("the_depth_plane_copy_round_trips_a_d16_pattern", vk::Format::D16_UNORM, vk::Format::R16_UNORM, 7, 2, true);
}

// ---------------------------------------------------------------------------------------------
// A lent HTILE-backed depth image (`depth_lend.rs`): restore, then read back
// ---------------------------------------------------------------------------------------------

const LENT_META: u64 = 0x1041_0000_00;
const LENT_STENCIL: u64 = 0x1040_8000_00;

/// `layers` layers of 64x64 texels, each layer its own values (32-bit floats in [0, 1) or 16-bit values), `seed` apart so two patterns differ.
fn layer_pattern(texel: usize, layers: u32, seed: u32) -> Vec<u8> {
    (0..layers).flat_map(|k| (0..64 * 64u32).flat_map(move |i| {
        let v = seed * 3 + k * 4096 + i;
        if texel == 4 { (v as f32 / 65536.0).to_le_bytes().to_vec() } else { ((v * 2) as u16).to_le_bytes().to_vec() }
    })).collect()
}

/// `put_plane` for `layers` layers (`vkCmdCopyBufferToImage` with the layer count; the buffer holds the layers one after the other).
fn put_layers<D: ImageDiagnostics>(rig: &mut Rig, store: &mut NativeImages<D>, image: vk::Image, image_aspect: vk::ImageAspectFlags, copy: vk::ImageAspectFlags, layers: u32, bytes: &[u8]) {
    rig.flush(store);
    let c = gvk::ctx();
    let (buf, mem, ptr) = c.host_buffer(bytes.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC).expect("host buffer");
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
    rig.rec.image_use(image, image_aspect, Use::TransferDst);
    let region = vk::BufferImageCopy::default()
        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: copy, mip_level: 0, base_array_layer: 0, layer_count: layers })
        .image_extent(vk::Extent3D { width: 64, height: 64, depth: 1 });
    unsafe { c.device.cmd_copy_buffer_to_image(rig.rec.cmd(), buf, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[region]) };
    rig.flush(store);
    unsafe {
        c.device.unmap_memory(mem);
        c.device.destroy_buffer(buf, None);
        c.device.free_memory(mem, None);
    }
}

fn read_layers(rig: &mut Rig, image: vk::Image, image_aspect: vk::ImageAspectFlags, copy: vk::ImageAspectFlags, layers: u32, texel: u64) -> Vec<u8> {
    let each = 64 * 64 * texel;
    let regions: Vec<(u32, u32, u32, u32, u64)> = (0..layers).map(|k| (0, k, 64, 64, u64::from(k) * each)).collect();
    let bytes = rig.rec.read_image_regions(image, image_aspect, copy, &regions, each * u64::from(layers)).expect("read back");
    COMPARED.fetch_add(bytes.len() as u64, std::sync::atomic::Ordering::SeqCst);
    bytes
}

/// The T# of the plane (float code `code`, 64x64) as a 2D or 2D-array view of `layers` layers (RDNA2 ISA Table 45: TYPE 9 is 2D, 13 is
/// 2D_ARRAY, DEPTH holds the last slice).
fn lent_words(base: u64, code: u32, layers: u32) -> [u32; 8] {
    let mut w = plane_words(base, code);
    if layers > 1 {
        w[3] = (w[3] & !(0xF << 28)) | (13 << 28);
        w[4] = layers - 1;
    }
    w
}

/// An HTILE-backed depth image of `layers` layers (with the untiled stencil plane when `stencil`) gives its plane to a colour image,
/// the store lends the depth image, the game writes the colour image (other bytes), and the depth bind takes the SAME depth image back
/// with the colour bytes in its depth aspect, every layer: restore, then read back (Vulkan, "Depth/Stencil Aspect Copies", for the
/// bytes through the buffer). The HTILE is guest memory the lend leaves as it was; the lent image costs `width x height x layers x
/// texel` bytes until the take-back.
fn lent_round_trip(what: &str, depth: vk::Format, colour: vk::Format, code: u32, texel: u64, layers: u32, stencil: bool, tiled: bool) {
    let Some(mut rig) = rig(what) else { return };
    let c = gvk::ctx();
    let need = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT | vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST | vk::FormatFeatureFlags::SAMPLED_IMAGE;
    if !unsafe { c.instance.get_physical_device_format_properties(c.pdev, depth) }.optimal_tiling_features.contains(need) {
        eprintln!("{what} skipped: the device has no depth attachment with transfers for {depth:?}");
        return;
    }
    let mut store = NativeImages::new();
    if texel == 4 && !store.transfer_caps().depth_range_unrestricted {
        // The device's report lacks `VK_EXT_depth_range_unrestricted`, which only matters for float values outside [0, 1] (Vulkan spec,
        // VK_EXT_depth_range_unrestricted: depth values outside the range are otherwise undefined). The test's patterns are all in
        // [0, 1) (`layer_pattern`), so the test runs with the offer made up as present; the refusal without the offer is the unit
        // test's (`fixm6dimp_the_device_depth_range_offer_keeps_its_refusal_for_a_lent_plane`). It is not skipped (fixm6dimp3-05).
        store.refills.transfer_caps = Some(TransferCaps::of_device(true));
        eprintln!("{what}: the device does not enable depth_range_unrestricted: the test supplies the offer, its values are all in [0, 1)");
    }
    let mut sink = Sink;
    let spec = TargetSpec {
        layers, slice_count: layers, compressed: true, stencil, stencil_base: if stencil { LENT_STENCIL } else { 0 },
        stencil_sw_mode: if stencil { 24 } else { 0 }, stencil_tiled: stencil && tiled, ..depth_target(B, depth)
    };
    let stride = crate::gpu::native_frame::images::depth_layout::htile_stride(&spec, true).expect("HTILE stride");
    let meta = MetaBind { base: LENT_META, size: Ok(stride * u64::from(layers)), pipe_aligned: true, kind: MetaKind::Htile { depth_bits: 0, stencil_clear: 0, tile_stencil_disabled: !tiled } };
    let sr = stencil.then(|| stencil_bytes(&spec, spec.stencil_sw_mode << 4, spec.stencil_base).expect("stencil bytes"));
    let surface = store.target(&mut rig.io(&mut sink), spec, Made::Depth, Some(meta), sr).unwrap_or_else(|e| panic!("{what}: HTILE depth target: {e}"));
    let first = layer_pattern(texel as usize, layers, 1);
    put_layers(&mut rig, &mut store, surface.image, surface.image_aspect, vk::ImageAspectFlags::DEPTH, layers, &first);
    // The stencil plane has one layer of its own per depth layer, each its own bytes.
    let stencil_first: Vec<u8> = (0..layers).flat_map(|k| (0..64 * 64u32).map(move |i| ((i + 7 * k) % 251) as u8)).collect();
    if stencil {
        put_layers(&mut rig, &mut store, surface.image, surface.image_aspect, vk::ImageAspectFlags::STENCIL, layers, &stencil_first);
    }
    assert_eq!(read_layers(&mut rig, surface.image, surface.image_aspect, vk::ImageAspectFlags::DEPTH, layers, texel), first, "{what}: the pattern is in the depth plane");
    // The swap: the plane goes to a colour image of the T#; the depth image is lent, not buried.
    next_command(&mut store);
    let words = lent_words(B, code, layers);
    let s = texture_spec(&words).unwrap_or_else(|e| panic!("{what}: T# decode: {e}"));
    assert_eq!((s.format, s.layers), (colour, layers), "{what}: the T# names the plane");
    store.depth_plane_to_colour(&mut rig.io(&mut sink), &s).unwrap_or_else(|e| panic!("{what}: swap: {e}"));
    store.contents.ledger.record_levels(B, 0, 0, (0, layers));
    assert_eq!(store.depth_bindings.lent.len(), 1, "{what}: the HTILE-backed depth image is lent");
    assert_eq!(store.lent_bytes(), 64 * 64 * u64::from(layers) * (texel + u64::from(stencil)), "{what}: the lend's memory");
    if stencil {
        let sc = &store.active.surfaces[&LENT_STENCIL];
        assert_eq!((sc.format, sc.layers, sc.made), (vk::Format::R8_UINT, layers, Made::Texture), "{what}: the stencil plane's 8-bit image has the depth image's layers");
        let sc_image = sc.image;
        assert_eq!(read_layers(&mut rig, sc_image, vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::COLOR, layers, 1), stencil_first, "{what}: the 8-bit image holds every layer of the stencil plane");
    }
    let e = &store.active.surfaces[&B];
    assert_eq!((e.made, e.format, e.layers), (Made::Texture, colour, layers), "{what}: the colour image of the T#");
    let colour_image = e.image;
    assert_ne!(colour_image, surface.image);
    assert_eq!(read_layers(&mut rig, colour_image, vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::COLOR, layers, texel), first, "{what}: the colour image holds the plane");
    // The game stores other values through the colour T#.
    let second = layer_pattern(texel as usize, layers, 7);
    put_layers(&mut rig, &mut store, colour_image, vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::COLOR, layers, &second);
    // The depth bind of a later command takes the lent image back with the colour bytes.
    next_command(&mut store);
    let back = store.target(&mut rig.io(&mut sink), spec, Made::Depth, Some(meta), sr).unwrap_or_else(|e| panic!("{what}: depth bind after the swap: {e}"));
    assert_eq!(back.image, surface.image, "{what}: the lent depth image is the bind's image again, no new image");
    assert!(store.depth_bindings.lent.is_empty(), "{what}: the lend is finished");
    assert_eq!(store.active.surfaces[&B].made, Made::Depth);
    assert_eq!(read_layers(&mut rig, back.image, back.image_aspect, vk::ImageAspectFlags::DEPTH, layers, texel), second, "{what}: restore then read back: the depth aspect holds the colour image's bytes in every layer");
    if stencil {
        assert_eq!(read_layers(&mut rig, back.image, back.image_aspect, vk::ImageAspectFlags::STENCIL, layers, 1), stencil_first, "{what}: the stencil aspect kept its plane, every layer");
    }
    rig.flush(&mut store);
    ran(what, "the lend and the take-back verified");
    eprintln!("{what}: verified the lend and the take-back");
}

#[test]
fn a_lent_htile_depth_image_is_taken_back_with_the_colour_bytes_d32() {
    lent_round_trip("a_lent_htile_depth_image_is_taken_back_with_the_colour_bytes_d32", vk::Format::D32_SFLOAT, vk::Format::R32_SFLOAT, 22, 4, 1, false, false);
}

#[test]
fn a_lent_htile_depth_image_is_taken_back_in_every_layer() {
    lent_round_trip("a_lent_htile_depth_image_is_taken_back_in_every_layer", vk::Format::D32_SFLOAT, vk::Format::R32_SFLOAT, 22, 4, 3, false, false);
}

#[test]
fn a_lent_htile_d32s8_image_is_taken_back_with_its_stencil_kept() {
    lent_round_trip("a_lent_htile_d32s8_image_is_taken_back_with_its_stencil_kept", vk::Format::D32_SFLOAT_S8_UINT, vk::Format::R32_SFLOAT, 22, 4, 1, true, false);
}

#[test]
fn a_lent_htile_d16_image_is_taken_back_with_the_colour_bytes() {
    lent_round_trip("a_lent_htile_d16_image_is_taken_back_with_the_colour_bytes", vk::Format::D16_UNORM, vk::Format::R16_UNORM, 7, 2, 1, false, false);
}

/// The stencil plane of an image of several layers: one 8-bit layer per depth layer, untiled or HTILE-tiled (`stencil_tiled`).
#[test]
fn a_lent_htile_d32s8_image_keeps_every_stencil_layer_untiled() {
    lent_round_trip("a_lent_htile_d32s8_image_keeps_every_stencil_layer_untiled", vk::Format::D32_SFLOAT_S8_UINT, vk::Format::R32_SFLOAT, 22, 4, 3, true, false);
}

#[test]
fn a_lent_htile_d32s8_image_keeps_its_htile_tiled_stencil_plane() {
    lent_round_trip("a_lent_htile_d32s8_image_keeps_its_htile_tiled_stencil_plane", vk::Format::D32_SFLOAT_S8_UINT, vk::Format::R32_SFLOAT, 22, 4, 1, true, true);
}

#[test]
fn a_lent_htile_d32s8_image_keeps_every_layer_of_its_tiled_stencil_plane() {
    lent_round_trip("a_lent_htile_d32s8_image_keeps_every_layer_of_its_tiled_stencil_plane", vk::Format::D32_SFLOAT_S8_UINT, vk::Format::R32_SFLOAT, 22, 4, 3, true, true);
}

/// The pre-draw copy a draw takes of the depth plane it also writes (`pre_draw_copy`, `draw::own_plane`): the reader gets an image that is
/// not the depth image, holding the plane's bytes as they were (Vulkan, "Depth/Stencil Aspect Copies": the bytes pass through a buffer
/// unchanged between a D32_SFLOAT depth aspect and a 32-bit colour image), the depth image is left as it was, and the census row
/// `texture_is_target:predraw_copy` counts one per copy, only when the census tool asked. A plain read of the plane is no copy (must change nothing).
#[test]
fn a_pre_draw_copy_of_the_depth_plane_holds_the_planes_bytes_and_is_counted() {
    use crate::gpu::native_frame::images::standin::PREDRAW_COPY;
    let what = "a_pre_draw_copy_of_the_depth_plane_holds_the_planes_bytes_and_is_counted";
    let Some(mut rig) = rig(what) else { return };
    let c = gvk::ctx();
    let need = vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT | vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST | vk::FormatFeatureFlags::SAMPLED_IMAGE;
    if !unsafe { c.instance.get_physical_device_format_properties(c.pdev, vk::Format::D32_SFLOAT) }.optimal_tiling_features.contains(need) {
        eprintln!("{what} skipped: the device has no depth attachment with transfers for D32_SFLOAT");
        return;
    }
    let row = |s: &NativeImages<ImageCensusOnly>| s.census_names().into_iter().find(|(n, _)| *n == PREDRAW_COPY).map(|(_, c)| c);
    let mut store = NativeImages::<ImageCensusOnly>::with_diagnostics();
    let mut sink = Sink;
    let pat = pattern(4);
    let depth = store.target(&mut rig.io(&mut sink), depth_target(B, vk::Format::D32_SFLOAT), Made::Depth, None, None).unwrap_or_else(|e| panic!("{what}: depth target: {e}"));
    put_plane(&mut rig, &mut store, depth.image, depth.image_aspect, vk::ImageAspectFlags::DEPTH, &pat);
    let words = plane_words(B, 22);
    // The census tool did not ask: the copy is made and nothing is kept or printed.
    store.recorders.counts.set_on(false);
    next_command(&mut store);
    let copy = store.pre_draw_copy(&mut rig.io(&mut sink), &words, ImageUses::default()).unwrap_or_else(|e| panic!("{what}: copy: {e}"));
    assert_eq!((store.stand.predraw, row(&store)), (0, None));
    // Asked: a plain read of the plane is the depth image and no copy (nothing counted).
    store.recorders.counts.set_on(true);
    next_command(&mut store);
    let plain = store.texture(&mut rig.io(&mut sink), &words, false).unwrap_or_else(|e| panic!("{what}: plain read: {e}"));
    assert_eq!((plain.image, row(&store)), (depth.image, Some(0)));
    // A copy is not the depth image, holds the plane's bytes, and is counted once.
    next_command(&mut store);
    let copy2 = store.pre_draw_copy(&mut rig.io(&mut sink), &words, ImageUses::default()).unwrap_or_else(|e| panic!("{what}: copy: {e}"));
    assert_eq!(row(&store), Some(1));
    assert_ne!(copy2.image, depth.image);
    assert_eq!(copy2.image, copy.image, "the reader's image of the one description is kept for the frame");
    rig.flush(&mut store);
    let got = read_plane(&mut rig, copy2.image, vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::COLOR, 4);
    assert_eq!(first_difference(&got, &pat), None, "{what}: the copy holds the plane's bytes");
    let still = read_plane(&mut rig, depth.image, depth.image_aspect, vk::ImageAspectFlags::DEPTH, 4);
    assert_eq!(first_difference(&still, &pat), None, "{what}: the depth plane is as it was");
    assert_eq!(PREDRAW_COPY, "texture_is_target:predraw_copy");
    rig.flush(&mut store);
}
