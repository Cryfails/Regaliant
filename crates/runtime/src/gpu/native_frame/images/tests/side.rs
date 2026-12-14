//! The map work of a depth or stencil image on a queue whose family cannot copy into it (piece fixlive8): the live title window's holes
//! `image_map_depth_stencil_copy_queue 0x10c97b0000 q48 #38`, `#50` and `q64 #198`. Every producer of that name asks the recorder
//! `graphics_for(aspect)` (no longer `graphics_queue()`), and `apply_map_work` and the fill of a new image are map-work scopes. No device.
//!
//! Source: Vulkan VUID-vkCmdCopyBufferToImage-commandBuffer-07739: without GRAPHICS on the pool's family the aspect "must not be
//! VK_IMAGE_ASPECT_DEPTH_BIT or VK_IMAGE_ASPECT_STENCIL_BIT". A recorder that offers a graphics side batch (`submit::side`) answers true for the
//! aspect inside a scope; one that does not keeps the named refusal.

use super::*;
use crate::gpu::native_frame::images::sparse::dense::check_map_copy_queue;

/// The base the live log names for the image.
const LIVE_BASE: u64 = 0x10c97b0000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Offer {
    /// A graphics queue (replay, slot 0): the recorder is the graphics family.
    Graphics,
    /// A compute queue on a device that offers graphics side batches.
    Side,
    /// A compute queue on a device that offers none (a made-up report whose main family lacks GRAPHICS, a replay fake).
    None,
}

struct SideRecorder {
    offer: Offer,
    scopes: u32,
    opened: u32,
    ended: u32,
    side_open: bool,
    image_uses: u32,
    /// How many scopes were begun (a site that refuses before it records begins none).
    begun: u32,
}

impl SideRecorder {
    fn new(offer: Offer) -> SideRecorder {
        SideRecorder { offer, scopes: 0, opened: 0, ended: 0, side_open: false, image_uses: 0, begun: 0 }
    }
}

impl Recorder for SideRecorder {
    fn cmd(&mut self) -> vk::CommandBuffer { vk::CommandBuffer::null() }
    fn buffer_use(&mut self, _: BufRef, _: Use) {}
    fn image_use(&mut self, _: vk::Image, _: vk::ImageAspectFlags, _: Use) { self.image_uses += 1; }
    fn cp_write(&mut self, _: BufRef, _: &[u32]) -> Result<(), &'static str> { unreachable!() }
    fn cp_copy(&mut self, _: BufRef, _: BufRef) -> Result<(), &'static str> { unreachable!() }
    fn cp_fill(&mut self, _: BufRef, _: u32) -> Result<(), &'static str> { unreachable!() }
    fn read_back(&mut self, _: BufRef, _: &mut [u8]) -> Result<(), &'static str> { unreachable!() }
    fn graphics_queue(&self) -> bool { self.offer == Offer::Graphics }
    fn graphics_for(&mut self, aspect: vk::ImageAspectFlags) -> bool {
        if self.graphics_queue() || self.side_open {
            return true;
        }
        if self.offer == Offer::Side && self.scopes > 0 && aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
            self.side_open = true;
            self.opened += 1;
            return true;
        }
        false
    }
    fn graphics_work_offered(&self) -> bool { self.offer != Offer::None }
    fn graphics_work(&mut self) -> bool {
        if self.graphics_queue() || self.side_open {
            return true;
        }
        if self.offer == Offer::Side && self.scopes > 0 {
            self.side_open = true;
            self.opened += 1;
            return true;
        }
        false
    }
    fn side_scope_begin(&mut self) { self.scopes += 1; self.begun += 1; }
    fn side_scope_end(&mut self) -> Result<(), &'static str> {
        self.scopes -= 1;
        if self.scopes == 0 && std::mem::take(&mut self.side_open) {
            self.ended += 1;
        }
        Ok(())
    }
}

const ASPECTS: [vk::ImageAspectFlags; 4] = [
    vk::ImageAspectFlags::COLOR,
    vk::ImageAspectFlags::DEPTH,
    vk::ImageAspectFlags::STENCIL,
    vk::ImageAspectFlags::from_raw(vk::ImageAspectFlags::DEPTH.as_raw() | vk::ImageAspectFlags::STENCIL.as_raw()),
];

fn has_depth_or_stencil(a: vk::ImageAspectFlags) -> bool {
    a.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL)
}

#[test]
fn side_every_producers_decision_follows_the_recorders_answer_for_every_aspect() {
    for offer in [Offer::Graphics, Offer::Side, Offer::None] {
        for aspect in ASPECTS {
            let mut rec = SideRecorder::new(offer);
            rec.side_scope_begin();
            // The dense route, the depth remap (three sites), the sparse remap (`RemapUpload::copies`, tested with every aspect and both answers by
            // `wifimg_fiximgk_map_queue_domains`) and the fill of a new image ask `check_map_copy_queue` with the recorder's answer.
            let decided = check_map_copy_queue(aspect, rec.graphics_for(aspect));
            let expected = if offer == Offer::None && has_depth_or_stencil(aspect) { Err("image_map_depth_stencil_copy_queue") } else { Ok(()) };
            assert_eq!(decided, expected, "{offer:?} {aspect:?}");
            rec.side_scope_end().unwrap();
            // A side batch opens exactly when the work needs it and the device offers it; it closes with the scope; a graphics recorder opens none.
            let want = u32::from(offer == Offer::Side && has_depth_or_stencil(aspect));
            assert_eq!((rec.opened, rec.ended), (want, want), "{offer:?} {aspect:?}");
            assert!(!rec.side_open);
        }
    }
}

#[test]
fn side_a_scope_that_holds_the_image_of_the_live_log_opens_one_side_batch() {
    // The title window's image: base 0x10c97b0000, a depth plane (D32) and a stencil plane (S8) on queues q48 and q64.
    let mut rec = SideRecorder::new(Offer::Side);
    let _ = LIVE_BASE;
    rec.side_scope_begin();
    assert!(!rec.graphics_for(vk::ImageAspectFlags::COLOR), "a colour aspect on a compute queue needs none");
    assert_eq!(rec.opened, 0);
    assert!(rec.graphics_for(vk::ImageAspectFlags::DEPTH));
    assert!(rec.graphics_for(vk::ImageAspectFlags::STENCIL), "the stencil plane of the same scope uses the same side batch");
    assert!(rec.graphics_for(vk::ImageAspectFlags::COLOR), "and so does a colour copy that follows inside it");
    assert_eq!(rec.opened, 1);
    rec.side_scope_end().unwrap();
    assert_eq!((rec.opened, rec.ended), (1, 1));
}

/// Every producer of the hole takes its queue answer from `graphics_for(aspect)`; none asks `graphics_queue()` any more for a map copy.
#[test]
fn side_producers_ask_graphics_for_and_the_scopes_wrap_the_map_work() {
    let remap = include_str!("../sparse/remap.rs").replace("\r\n", "\n");
    let dense = include_str!("../sparse/dense.rs");
    let depth = include_str!("../sparse/depth_remap.rs");
    let create = include_str!("../create.rs").replace("\r\n", "\n");
    assert_eq!(remap.matches("io.rec.graphics_for(aspect)").count(), 1);
    assert_eq!(dense.matches("io.rec.graphics_for(aspect)").count(), 1);
    // Check the distinct paths. Saved growth and regular HTILE transfers both need graphics.
    let growth = depth.split_once("self.saved_growth_depth(io.arena, p, e, layer)").unwrap().1;
    assert!(growth.trim_start().starts_with("&& io.rec.graphics_for(e.aspect)"));
    assert_eq!(depth.matches("check_map_copy_queue(e.aspect, io.rec.graphics_for(e.aspect))").count(), 2);
    assert!(depth.contains("check_map_copy_queue(aspects, io.rec.graphics_for(aspects))"));
    assert!(depth.contains("let graphics = io.rec.graphics_for(aspects)"));
    assert_eq!(create.matches("check_map_copy_queue(aspect, io.rec.graphics_for(aspect))").count(), 1);
    for (name, text) in [("remap", remap.as_str()), ("dense", dense), ("depth_remap", depth)] {
        assert!(!text.contains("rec.graphics_queue()"), "{name} still asks the recorder's own queue");
    }
    // The scopes: the map work as a whole, and the fill of a new image.
    assert!(remap.contains("io.rec.side_scope_begin();\n        let applied = self.apply_map_work_scoped(io);\n        let closed = io.rec.side_scope_end();"));
    assert!(create.contains("io.rec.side_scope_begin();\n                        let filled = self.fill("));
}

// ---- second pass (piece fixlive8b): the graphics-only work of a compute queue ----
//
// A clear of a depth or stencil image, a multisample depth copy, a render pass: the pool "must support VK_QUEUE_GRAPHICS_BIT operations"
// (VUID-vkCmdClearDepthStencilImage-commandBuffer-cmdpool, VUID-vkCmdCopyImage-commandBuffer-12449, VUID-vkCmdBeginRendering-commandBuffer-cmdpool,
// VUID-vkCmdClearAttachments-commandBuffer-cmdpool). Each producer asks `graphics_work_offered` (the refusal is its old name where the device offers
// none) and opens the side batch with `graphics_work` inside its own scope, right before the work.

fn tied_layout() -> NativeLayout {
    NativeLayout::for_game(&SurfaceDesc { sw_mode: 24, format: 22, width: 128, height: 128, levels: 1, slices: 1, linear_pitch: None }).unwrap()
}

#[test]
fn side2_the_msaa_plane_copy_asks_the_offer_and_opens_one_scope_only_when_it_records() {
    use crate::gpu::native_frame::images::plane_msaa::{Dir, Side as PlaneSide, record_copy};
    let side = |aspect| PlaneSide { image: vk::Image::null(), aspect, width: 8, height: 8, layers: 1 };
    for offer in [Offer::Graphics, Offer::Side, Offer::None] {
        for (dir, plane) in [(Dir::Export, DsPlane::Depth), (Dir::Export, DsPlane::Stencil), (Dir::Import, DsPlane::Depth), (Dir::Import, DsPlane::Stencil)] {
            let mut rec = SideRecorder::new(offer);
            // The recorder hands out no command buffer (a made-up device report: nothing is recorded), so the copy ends in its named refusal.
            let r = record_copy(&mut rec, dir, plane, &side(vk::ImageAspectFlags::DEPTH), &side(vk::ImageAspectFlags::COLOR));
            assert_eq!(r, Err("image_msaa_copy_unserved"), "{offer:?} {dir:?} {plane:?}");
            // Refused before it records: no scope at all. Offered: one scope, one side batch on a compute queue only, closed with the scope.
            let (begun, side_batches) = match offer {
                Offer::None => (0, 0),
                Offer::Graphics => (1, 0),
                Offer::Side => (1, 1),
            };
            assert_eq!((rec.begun, rec.opened, rec.ended), (begun, side_batches, side_batches), "{offer:?} {dir:?} {plane:?}");
            assert_eq!(rec.scopes, 0);
            assert!(!rec.side_open);
        }
    }
}

#[test]
fn side2_the_msaa_plane_pass_refuses_before_its_scope_where_the_device_offers_none() {
    use crate::gpu::native_frame::images::plane_msaa::{Dir, Pass, Side as PlaneSide, record_pass};
    let side = |aspect| PlaneSide { image: vk::Image::null(), aspect, width: 8, height: 8, layers: 1 };
    for plane in [DsPlane::Depth, DsPlane::Stencil] {
        for dir in [Dir::Export, Dir::Import] {
            let pass = Pass {
                dir, plane, depth: side(vk::ImageAspectFlags::DEPTH), colour: side(vk::ImageAspectFlags::COLOR),
                depth_format: vk::Format::D32_SFLOAT, colour_format: vk::Format::R32_SFLOAT, samples: 4, sample_rate: false, stencil_ref: false,
                float32_exact: false, src_views: &[], dst_views: &[], pattern: None,
            };
            let mut none = SideRecorder::new(Offer::None);
            assert_eq!(record_pass(&mut none, &pass), Err("image_msaa_copy_unserved"));
            assert_eq!((none.begun, none.opened), (0, 0), "no scope, no side batch");
            // Offered (or a graphics queue) but no view for any layer: the pass records nothing, so it opens no side batch.
            for offer in [Offer::Graphics, Offer::Side] {
                let mut rec = SideRecorder::new(offer);
                let r = record_pass(&mut rec, &pass);
                assert!(r.is_err(), "{offer:?} {dir:?} {plane:?}");
                assert_eq!((rec.opened, rec.ended), (0, 0), "{offer:?}: nothing recorded, nothing opened");
                assert_eq!(rec.scopes, 0);
            }
        }
    }
}

#[test]
fn side2_the_depth_restore_clear_asks_the_offer_and_a_job_it_cannot_plan_opens_nothing() {
    use crate::gpu::native_frame::images::{alias, depth_restore::{ClearRegion, record_clear_regions}, sparse::depth_remap::Rectangle};
    let rect = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 8, height: 8 } };
    // A stencil value above 255 is no stencil value: the plan refuses it before anything is recorded.
    let bad = ClearRegion { region: Rectangle { plane: DsPlane::Stencil, layer: 0, level: 0, rect }, value: 300 };
    for offer in [Offer::Graphics, Offer::Side, Offer::None] {
        let mut entry = alias::tests::entry(0x10000, tied_layout(), 1, 1, Made::Depth);
        let mut rec = SideRecorder::new(offer);
        // No such work: nothing to clear changes nothing, at every offer.
        assert_eq!(record_clear_regions(&mut rec, &mut entry, 0x10000, &[], None), Ok(()), "{offer:?}");
        assert_eq!((rec.opened, rec.ended), (0, 0), "{offer:?}");
        let r = record_clear_regions(&mut rec, &mut entry, 0x10000, &[bad], None);
        let expected = if offer == Offer::None { Err("image_depth_restore_graphics_queue") } else { Err("target_stencil") };
        assert_eq!(r, expected, "{offer:?}");
        assert_eq!((rec.opened, rec.ended), (0, 0), "{offer:?}: the plan refused first, no side batch");
        assert_eq!(rec.scopes, 0, "{offer:?}");
    }
}

/// The producers of each refusal ask `graphics_work_offered` (not the queue's own answer) and open the batch where they record.
#[test]
fn side2_every_graphics_only_site_asks_the_offer_and_opens_its_own_batch() {
    let planes = include_str!("../planes.rs").replace("\r\n", "\n");
    let create = include_str!("../create.rs").replace("\r\n", "\n");
    let msaa = include_str!("../plane_msaa.rs").replace("\r\n", "\n");
    let restore = include_str!("../depth_restore.rs").replace("\r\n", "\n");
    for (name, text) in [("planes", &planes), ("create", &create), ("plane_msaa", &msaa), ("depth_restore", &restore)] {
        assert!(!text.contains("rec.graphics_queue()"), "{name} still asks the recorder's own queue");
    }
    // image_depth_clear_queue: the HTILE clear, the stencil plane clear, the hole pattern's clear, the stand-in's clear.
    assert_eq!(planes.matches("!io.rec.graphics_work_offered()").count(), 3, "multisample regrow, HTILE clear, stencil plane clear");
    assert_eq!(create.matches("|| io.rec.graphics_work_offered()").count(), 1);
    assert_eq!(create.matches("io.rec.graphics_work()").count(), 2, "the hole pattern clear and the stand-in clear open it right before recording");
    assert!(planes.contains("io.rec.graphics_work() && Self::record_depth_clear_in("));
    // image_msaa_copy_unserved: the regrow copy, the plane copy, the plane pass.
    assert!(planes.contains("let graphics = !multisampled_depth || io.rec.graphics_work();"));
    assert_eq!(msaa.matches("!rec.graphics_work_offered()").count(), 2);
    assert_eq!(msaa.matches("graphics_scoped(rec, |rec| record_").count(), 2);
    // image_depth_restore_graphics_queue: the setup and held-sample checks, the clears and the draws.
    assert_eq!(restore.matches("rec.graphics_work_offered()").count(), 2);
    assert_eq!(restore.matches("let graphics = rec.graphics_work();").count(), 2);
    assert_eq!(restore.matches("graphics_scoped(rec, |rec|").count(), 3, "clear regions twice, the draws once");
    assert!(restore.contains("io.rec.side_scope_begin();\n        self.restore_saved_depth_in(io, p, e);"));
}

// ---- third pass (piece fixlive8c): the graphics-only commands the second pass listed (FL8B-11) ----
//
// The sample-masked attachment pass of a multisample move (vkCmdBeginRendering: VUID-vkCmdBeginRendering-commandBuffer-cmdpool), the copy between a depth
// plane's scratch and the depth aspect of a multisample image (VUID-vkCmdCopyImage-commandBuffer-12449) and the clears of a partial metadata fill
// (vkCmdClearAttachments: VUID-vkCmdClearAttachments-commandBuffer-cmdpool, inside a render pass: VUID-vkCmdBeginRendering-commandBuffer-cmdpool): the pool
// "must support VK_QUEUE_GRAPHICS_BIT operations". Each site asks `graphics_work_offered` first (a named refusal where the device offers none) and opens the
// side batch with `graphics_work` inside its own scope right before it records.

#[test]
fn side3_the_msaa_move_sites_follow_the_offer_and_open_one_scope_each() {
    use crate::gpu::native_frame::images::msaamove::{attach_pass, copy_layer, queue_gate};
    use crate::gpu::native_frame::issue::seam::graphics_scoped;
    let unapplied = crate::gpu::native_frame::images::name::IMAGE_MEMORY_WRITE_NOT_APPLIED;
    let refused = crate::gpu::native_frame::images::name::IMAGE_MSAA_MOVE_QUEUE;
    let color = vk::ImageAspectFlags::COLOR;
    let aspects = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
    for offer in [Offer::Graphics, Offer::Side, Offer::None] {
        // The gate: every device report but "none" passes; it records nothing and opens nothing.
        let rec = SideRecorder::new(offer);
        assert_eq!(queue_gate(&rec), if offer == Offer::None { Err(refused) } else { Ok(()) }, "{offer:?}");
        assert_eq!((rec.begun, rec.opened), (0, 0), "{offer:?}: the gate opens nothing");
        // The recorder hands out no command buffer (a made-up device report): an offered site ends in the old name, a refused one in the new name.
        let (want, batches) = match offer {
            Offer::Graphics => (unapplied, 0),
            Offer::Side => (unapplied, 1),
            Offer::None => (refused, 0),
        };
        let mut rec = SideRecorder::new(offer);
        let r = graphics_scoped(&mut rec, |rec| attach_pass(rec, vk::Image::null(), color, &[]));
        assert_eq!(r, Err(want), "attachment pass, {offer:?}");
        assert_eq!((rec.begun, rec.opened, rec.ended, rec.scopes), (1, batches, batches, 0), "attachment pass, {offer:?}");
        for plane in [vk::ImageAspectFlags::DEPTH, vk::ImageAspectFlags::STENCIL] {
            for to_plane in [true, false] {
                let mut rec = SideRecorder::new(offer);
                let r = graphics_scoped(&mut rec, |rec| copy_layer(rec, vk::Image::null(), vk::Image::null(), aspects, plane, 0, (8, 8), to_plane));
                assert_eq!(r, Err(want), "{plane:?} copy to plane {to_plane}, {offer:?}");
                assert_eq!((rec.begun, rec.opened, rec.ended, rec.scopes), (1, batches, batches, 0), "{plane:?} copy to plane {to_plane}, {offer:?}");
                assert!(!rec.side_open);
            }
        }
        // The scope is the caller's: the attachment pass and the copy of one layer in one scope share one side batch.
        let mut rec = SideRecorder::new(offer);
        let r = graphics_scoped(&mut rec, |rec| {
            let first = attach_pass(rec, vk::Image::null(), color, &[]);
            let second = copy_layer(rec, vk::Image::null(), vk::Image::null(), aspects, vk::ImageAspectFlags::DEPTH, 0, (8, 8), true);
            assert_eq!(first, Err(want));
            second
        });
        assert_eq!(r, Err(want));
        assert_eq!((rec.opened, rec.ended), (batches, batches), "{offer:?}: one batch for both");
    }
    // Outside a scope a compute queue cannot open one: the work refuses by its new name and nothing is opened.
    for site in 0..2 {
        let mut rec = SideRecorder::new(Offer::Side);
        let r = if site == 0 { attach_pass(&mut rec, vk::Image::null(), color, &[]) }
            else { copy_layer(&mut rec, vk::Image::null(), vk::Image::null(), aspects, vk::ImageAspectFlags::DEPTH, 0, (8, 8), true) };
        assert_eq!(r, Err(refused), "site {site}");
        assert_eq!(rec.opened, 0);
        assert_eq!(rec.image_uses, 0);
    }
}

#[test]
fn side3_the_partial_fill_clears_follow_the_offer_and_open_one_scope() {
    use crate::gpu::native_frame::images::partclear::record_partial_clears;
    use crate::gpu::native_frame::issue::seam::graphics_scoped;
    let unapplied = crate::gpu::native_frame::images::target_spec::COLOR_CLEAR_CHANGED;
    let refused = crate::gpu::native_frame::images::target_spec::COLOR_CLEAR_QUEUE;
    for offer in [Offer::Graphics, Offer::Side, Offer::None] {
        let (want, batches) = match offer {
            Offer::Graphics => (unapplied, 0),
            Offer::Side => (unapplied, 1),
            Offer::None => (refused, 0),
        };
        let mut rec = SideRecorder::new(offer);
        let r = graphics_scoped(&mut rec, |rec| record_partial_clears(rec, vk::Image::null(), vk::ImageAspectFlags::COLOR, (8, 8), &[], &[], || Ok(())));
        assert_eq!(r, Err(want), "{offer:?}");
        assert_eq!((rec.begun, rec.opened, rec.ended, rec.scopes), (1, batches, batches, 0), "{offer:?}");
        assert!(!rec.side_open);
    }
}

/// Every command of these sites is recorded through the helper that opens the batch, and every caller asks the offer first.
#[test]
fn side3_the_unguarded_sites_are_all_routed() {
    let mv = include_str!("../msaamove.rs").replace("\r\n", "\n");
    let part = include_str!("../partclear.rs").replace("\r\n", "\n");
    let attach = include_str!("../msaaattach.rs").replace("\r\n", "\n");
    // msaamove: one `graphics_utility_cmd` (the attachment pass, in `attach_pass`) and one `cmd_copy_image` (`copy_layer`), both asking `graphics_work` first.
    assert_eq!(mv.matches("graphics_utility_cmd()").count(), 1);
    assert_eq!(mv.matches("cmd_copy_image(").count(), 1);
    assert_eq!(mv.matches("if !rec.graphics_work() {").count(), 2);
    assert_eq!(mv.matches("msaaattach::record_store(").count(), 1, "only `attach_pass` records the pass");
    // The gates: the colour image's attachment arm, the depth plane's store, the depth plane's load.
    assert_eq!(mv.matches("queue_gate(&*io.rec)?;").count(), 3);
    // Every route to the pass and the copy is inside a scope: the colour store, the depth store (storage and attachment ways, the planes copy), the load.
    assert_eq!(mv.matches("graphics_scoped(&mut *io.rec, |rec|").count(), 5);
    // partclear: the clears are recorded by `record_partial_clears` only, behind the gate and a scope.
    assert_eq!(part.matches("graphics_utility_cmd()").count(), 1);
    assert_eq!(part.matches("cmd_clear_attachments(").count(), 1);
    assert_eq!(part.matches("io.rec.graphics_work_offered()").count(), 1);
    assert_eq!(part.matches("graphics_scoped(&mut *io.rec, |rec| {\n                record_partial_clears(").count(), 1);
    assert!(!part.contains("io.rec.graphics_utility_cmd()"));
    // msaaattach records into the buffer its caller gives it and opens nothing itself: its only caller is `attach_pass`.
    assert!(attach.contains("record_store(cb: vk::CommandBuffer"));
    assert!(!attach.contains("graphics_utility_cmd") && !attach.contains(".cmd()"));
}

/// A depth or stencil plane's buffer copy (VUID-vkCmdCopyBufferToImage-commandBuffer-07739, VUID-vkCmdCopyImageToBuffer-commandBuffer-10216): the plane regrow's
/// export and import, the stand-in's plane copy, the refill and the write back of a depth image. Each wraps its function in `depthcopy::scoped`, asks `gate`
/// before it records and `open` right before its first use of an image.
#[test]
fn side3_the_depth_plane_buffer_copies_follow_the_offer() {
    use crate::gpu::native_frame::images::depthcopy::{QUEUE, gate, is_plane, open, scoped};
    use crate::gpu::native_frame::issue::seam::{Hole, HoleSink, fakes::OneRun};
    struct Sink;
    impl HoleSink for Sink {
        fn hole(&mut self, _h: Hole) {}
    }
    assert!(is_plane(vk::ImageAspectFlags::DEPTH) && is_plane(vk::ImageAspectFlags::STENCIL));
    assert!(!is_plane(vk::ImageAspectFlags::COLOR), "a colour copy needs no graphics pool");
    let arena = OneRun { base: 0, bytes: Vec::new(), save_holes: Vec::new() };
    for offer in [Offer::Graphics, Offer::Side, Offer::None] {
        let rec = SideRecorder::new(offer);
        assert_eq!(gate(&rec), if offer == Offer::None { Err(QUEUE) } else { Ok(()) }, "{offer:?}");
        assert_eq!(QUEUE, "image_depth_plane_buffer_copy_graphics_queue");
        // `open` outside a scope: a graphics queue yes; a compute queue has no scope to open one in.
        let mut rec = SideRecorder::new(offer);
        assert_eq!(open(&mut rec), if offer == Offer::Graphics { Ok(()) } else { Err(QUEUE) }, "{offer:?}");
        assert_eq!(rec.opened, 0);
        // Inside a scope the copy opens one batch, on a compute queue that offers it; two copies of the scope share it; it closes with the scope.
        let mut rec = SideRecorder::new(offer);
        let mut holes = Sink;
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        let r = scoped(&mut io, |io| {
            let first = open(&mut *io.rec);
            let second = open(&mut *io.rec);
            assert_eq!(first, second);
            first
        });
        assert_eq!(r, if offer == Offer::None { Err(QUEUE) } else { Ok(()) }, "{offer:?}");
        let want = u32::from(offer == Offer::Side);
        assert_eq!((rec.begun, rec.opened, rec.ended, rec.scopes), (1, want, want, 0), "{offer:?}");
        assert!(!rec.side_open);
        // A call that copies nothing (a colour plane, a refusal before the copy) opens no batch at any report.
        let mut rec = SideRecorder::new(offer);
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        assert_eq!(scoped(&mut io, |_| Ok(7)), Ok(7));
        assert_eq!((rec.begun, rec.opened, rec.ended), (1, 0, 0), "{offer:?}");
        let mut rec = SideRecorder::new(offer);
        let mut io = Io { arena: &arena, rec: &mut rec, holes: &mut holes };
        assert_eq!(scoped(&mut io, |_| Err::<(), _>("before_the_copy")), Err("before_the_copy"));
        assert_eq!((rec.opened, rec.ended, rec.scopes), (0, 0, 0), "{offer:?}");
    }
}

/// Each site routes through the helpers, and none of the buffer copies of a depth or stencil plane is left outside them.
#[test]
fn side3_every_depth_plane_buffer_copy_site_is_routed() {
    let planes = include_str!("../planes.rs").replace("\r\n", "\n");
    let standin = include_str!("../standin.rs").replace("\r\n", "\n");
    let refill = include_str!("../refill.rs").replace("\r\n", "\n");
    let sync = include_str!("../guestsync.rs").replace("\r\n", "\n");
    // planes: the export's and the import's copies (two gates, two opens, two scopes), standin: one each, refill: one scope, a gate and an open, guestsync likewise.
    assert_eq!(planes.matches("depthcopy::gate(&*io.rec)?;").count(), 2);
    assert_eq!(planes.matches("depthcopy::open(&mut *io.rec)?;").count(), 2);
    assert_eq!(planes.matches("depthcopy::scoped(io, |io| self.").count(), 2);
    assert_eq!(standin.matches("depthcopy::gate(&*io.rec).is_err()").count(), 1);
    assert_eq!(standin.matches("depthcopy::open(&mut *io.rec).is_err()").count(), 1);
    assert_eq!(standin.matches("depthcopy::scoped(io, |io| Ok(self.copy_plane_in(").count(), 1);
    assert_eq!(refill.matches("depthcopy::scoped(io, record_copy)?;").count(), 1);
    assert_eq!(refill.matches("depthcopy::gate(&*io.rec)?;").count(), 1);
    assert_eq!(refill.matches("depthcopy::open(&mut *io.rec)?;").count(), 1);
    assert_eq!(sync.matches("depthcopy::scoped(io, |io| self.sync_to_arena_in(").count(), 1);
    assert_eq!(sync.matches("depthcopy::gate(&*io.rec)?;").count(), 1);
    assert_eq!(sync.matches("depthcopy::open(&mut *io.rec)?;").count(), 1);
    // The gate of each comes before the first command of its function, the open before its first image use.
    let before = |text: &str, first: &str, second: &str| text.find(first).unwrap() < text.find(second).unwrap();
    assert!(before(&planes, "depthcopy::gate(&*io.rec)?;", "io.rec.image_use(old.image, old.aspect, Use::TransferSrc);"));
    assert!(before(&planes, "depthcopy::open(&mut *io.rec)?;", "io.rec.image_use(old.image, old.aspect, Use::TransferSrc);"));
    assert!(before(&refill, "depthcopy::open(&mut *io.rec)?;", "io.rec.image_use(image, aspect, Use::TransferDst);"));
    assert!(before(&sync, "depthcopy::open(&mut *io.rec)?;", "io.rec.image_use(cp.image, cp.aspect, Use::TransferSrc);"));
}
