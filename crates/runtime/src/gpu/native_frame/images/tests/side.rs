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
}

impl SideRecorder {
    fn new(offer: Offer) -> SideRecorder {
        SideRecorder { offer, scopes: 0, opened: 0, ended: 0, side_open: false }
    }
}

impl Recorder for SideRecorder {
    fn cmd(&mut self) -> vk::CommandBuffer { vk::CommandBuffer::null() }
    fn buffer_use(&mut self, _: BufRef, _: Use) {}
    fn image_use(&mut self, _: vk::Image, _: vk::ImageAspectFlags, _: Use) {}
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
    fn side_scope_begin(&mut self) { self.scopes += 1; }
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
    assert_eq!(depth.matches("graphics_for(").count(), 4);
    assert_eq!(create.matches("check_map_copy_queue(aspect, io.rec.graphics_for(aspect))").count(), 1);
    for (name, text) in [("remap", remap.as_str()), ("dense", dense), ("depth_remap", depth)] {
        assert!(!text.contains("rec.graphics_queue()"), "{name} still asks the recorder's own queue");
    }
    // The scopes: the map work as a whole, and the fill of a new image.
    assert!(remap.contains("io.rec.side_scope_begin();\n        let applied = self.apply_map_work_scoped(io);\n        let closed = io.rec.side_scope_end();"));
    assert!(create.contains("io.rec.side_scope_begin();\n                        let filled = self.fill("));
}
