//! The owners of the native image views and samplers a set names. A registered handle binds only while its owner still holds it: the
//! image store notes every view it makes from `vkCreateImageView` until `destroy_view` (`native_frame::bindless::note_view`, `view_info`),
//! with the guest base of its image, and publishes a sampler home from the moment it maps S# words to a sampler until just before that
//! sampler is destroyed (`native_frame::images::samplercap::SamplerHomes`). Seal reads both once; a destroyed or recycled view, or a sampler
//! no owner holds, is refused by name rather than bound. A sampler withdrawn after seal voids the set's sampler lookups (one atomic load each).
//! The store's uploaded image homes (`UploadedImages`, `LIVE_IMAGES`) bind only in a layout the walk's queue claimed (`ImageLayouts`).

use ash::vk;

use super::{SamplerHome, refusal};
use crate::gpu::native_frame::images::stagingretire::{ImageHomeRecord, LIVE_IMAGES, Timeline};

/// Where a walk's image homes over guest uploads come from: views the image store published over images it filled whole by host copies
/// of guest bytes (`native_frame::images::stagingretire::ImageHomes`). Every withdrawal there bumps a count, read before the records.
pub trait UploadedImages: Send + Sync {
    /// The withdrawal count, then every home whose upload copies `timeline`'s counters have passed. None: no counter says (device lost).
    fn ready_on(&self, timeline: &dyn Timeline) -> Option<(u64, Vec<ImageHomeRecord>)>;
    /// The withdrawal count so far.
    fn withdrawn(&self) -> u64;
    /// The withdrawal count, then every home held now (done or not): a lookup's check that a sealed home was not withdrawn since.
    fn held(&self) -> (u64, Vec<ImageHomeRecord>);
}

/// The image store's homes of the process (`LIVE_IMAGES`).
pub struct LiveUploads;

impl UploadedImages for LiveUploads {
    fn ready_on(&self, timeline: &dyn Timeline) -> Option<(u64, Vec<ImageHomeRecord>)> {
        LIVE_IMAGES.ready_on(timeline)
    }
    fn withdrawn(&self) -> u64 {
        LIVE_IMAGES.withdrawn()
    }
    fn held(&self) -> (u64, Vec<ImageHomeRecord>) {
        // (Every counter taken as passed: a sealed home's own completion was read at seal, and counters only grow.)
        LIVE_IMAGES.ready(&|_| u64::MAX)
    }
}

/// The layout an uploaded image is in where the walk's draws sample it. The direct walk records no barrier of its own, so its descriptor
/// may only name a layout the walk's queue established: Ok only once the caller claimed the read of `image` on the walk's queue for the
/// batch the walk records into (`imagelife::ImageLife::enter_steps`: the barrier to that layout, the wait for another queue's last use, and
/// the last use that keeps the image from being freed before that batch is done). Err: why not, by name.
pub trait ImageLayouts {
    fn sampled(&self, image: vk::Image, view: vk::ImageView) -> Result<vk::ImageLayout, &'static str>;
}

/// No claim on the walk's queue: no layout is known, and every uploaded home is refused `resident_image_layout_unknown` (kept by name).
pub struct Unclaimed;

impl ImageLayouts for Unclaimed {
    fn sampled(&self, _image: vk::Image, _view: vk::ImageView) -> Result<vk::ImageLayout, &'static str> {
        Err(refusal::IMAGE_LAYOUT_UNKNOWN)
    }
}

/// Where seal reads whether the objects behind registered handles still exist.
pub trait Owners: Send + Sync {
    /// The guest base of the image `view` was made over, while its owner holds the view (None: destroyed, or no owner made it).
    fn view_base(&self, view: vk::ImageView) -> Option<u64>;
    /// The count of sampler withdrawals so far, then (read after it) every sampler home held now. None: the owner does not say.
    fn samplers(&self) -> Option<(u64, Vec<SamplerHome>)>;
    /// The count of sampler withdrawals so far (None: the owner does not say).
    fn samplers_withdrawn(&self) -> Option<u64>;
    /// The guest base of the image `view` was made over and the serial the owner noted the view under, while it holds the view (None:
    /// destroyed, never the owner's, or the owner does not number its views). A handle reused for a new view has a new serial.
    fn view_serial(&self, _view: vk::ImageView) -> Option<(u64, u64)> {
        None
    }
    /// The count of view withdrawals so far (None: the owner does not say, and views are checked at seal only).
    fn views_withdrawn(&self) -> Option<u64> {
        None
    }
}

/// The image store's own records of the process.
pub struct Live;

impl Owners for Live {
    fn view_base(&self, view: vk::ImageView) -> Option<u64> {
        crate::gpu::native_frame::bindless::view_info(view).map(|v| v.base)
    }
    /// The store's sampler homes, read after their withdrawal count (a withdrawal between the two only voids the set sooner).
    fn samplers(&self) -> Option<(u64, Vec<SamplerHome>)> {
        let live = &crate::gpu::native_frame::images::LIVE_SAMPLERS;
        let count = live.withdrawn();
        let homes = live.homes().into_iter().map(|(ssharp, compare, sampler)| SamplerHome { ssharp, compare, sampler }).collect();
        Some((count, homes))
    }
    fn samplers_withdrawn(&self) -> Option<u64> {
        Some(crate::gpu::native_frame::images::LIVE_SAMPLERS.withdrawn())
    }
    fn view_serial(&self, view: vk::ImageView) -> Option<(u64, u64)> {
        crate::gpu::native_frame::bindless::view_record(view).map(|(info, serial)| (info.base, serial))
    }
    fn views_withdrawn(&self) -> Option<u64> {
        Some(crate::gpu::native_frame::bindless::views_withdrawn())
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Content, Freshness, ImageHome, Residents, refusal};
    use super::*;
    use crate::gpu::native_frame::bindless::{note_view, ViewInfo};
    use crate::gpu::native_frame::images::LIVE_SAMPLERS;
    use super::super::super::bindings::ResourceResolver;
    use ash::vk::Handle;

    struct Clean;

    impl Freshness for Clean {
        fn unchanged(&self, _base: u64, _len: u64, _stamp: u64) -> bool {
            true
        }
        fn device_written(&self, _base: u64, _len: u64) -> bool {
            false
        }
    }

    fn info(base: u64) -> ViewInfo {
        ViewInfo { image: vk::Image::from_raw(0x0A87_1000), base, levels: (0, 1), layers: (0, 1), aspect: 1, volume: false }
    }

    fn home(tsharp: [u32; 8], view: vk::ImageView, base: u64) -> ImageHome {
        ImageHome {
            tsharp,
            guest: (base, 0x1000),
            view,
            layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            class: 2,
            content: Content::Guest { stamp: 1 },
        }
    }

    /// The store's own view records vouch for a view it holds, and refuse one it never noted. Other tests may note or forget their own
    /// views concurrently; that moves the count, which only sends a lookup to the view's own record.
    #[test]
    fn the_live_store_vouches_for_its_own_views_only() {
        let (view, never) = (vk::ImageView::from_raw(0x0A87_0001), vk::ImageView::from_raw(0x0A87_0002));
        note_view(view, info(0x7_0000));
        let (t, u) = ([0x0A87, 0, 0, 0, 0, 0, 0, 0], [0x0A88, 0, 0, 0, 0, 0, 0, 0]);
        let mut r = Residents::default();
        r.owners(std::sync::Arc::new(Live));
        r.image(home(t, view, 0x7_0000));
        r.image(home(u, never, 0x7_0000));
        let s = r.seal(&Clean, 0, 16).unwrap();
        assert_eq!(s.image(t).unwrap().descriptor.handle, view);
        assert!(s.image(u).is_none());
        assert_eq!(s.last_miss(), Some(refusal::IMAGE_UNOWNED));
        // Its handle reused for a view over the same surface: the walk's set no longer binds it.
        note_view(view, info(0x7_0000));
        assert!(s.image(t).is_none());
        assert_eq!(s.last_miss(), Some(refusal::IMAGE_WITHDRAWN));
    }

    struct Lost;

    impl Timeline for Lost {
        fn recorded_through(&self, _slot: usize) -> u64 {
            0
        }
        fn done(&self, _slot: usize) -> u64 {
            u64::MAX
        }
        fn lost(&self) -> Option<&'static str> {
            Some("device_lost")
        }
        fn wait(&self, _caller: usize, _slot: usize, _value: u64) -> Result<(), &'static str> {
            Err("device_lost")
        }
    }

    /// The store's uploads say nothing on a lost device, whatever its counters read; and without a claim no layout is named.
    #[test]
    fn live_uploads_read_nothing_on_a_lost_device_and_unclaimed_names_no_layout() {
        assert!(LiveUploads.ready_on(&Lost).is_none());
        assert!(LiveUploads.held().0 <= LiveUploads.withdrawn());
        let (image, view) = (vk::Image::from_raw(0x0A88_0001), vk::ImageView::from_raw(0x0A88_0002));
        assert_eq!(Unclaimed.sampled(image, view), Err(refusal::IMAGE_LAYOUT_UNKNOWN));
        let mut r = Residents::default();
        r.uploaded_images(std::sync::Arc::new(LiveUploads), &Lost, &Unclaimed);
        let s = r.seal(&Clean, 0, 16).unwrap();
        assert!(s.image([0x0A88, 0, 0, 0, 0, 0, 0, 0]).is_none());
        assert_eq!(s.last_miss(), Some(refusal::IMAGE_COUNTERS_LOST));
    }

    /// The store's published sampler homes are the owner's while held; a withdrawal is counted and the home is gone.
    #[test]
    fn the_live_store_holds_its_published_samplers_until_withdrawn() {
        let sampler = vk::Sampler::from_raw(0x0A87_5A01);
        let words = [0x0A87_0001, 0, 0, 0];
        let ours = SamplerHome { ssharp: words, compare: false, sampler };
        assert!(!Live.samplers().unwrap().1.contains(&ours));
        LIVE_SAMPLERS.publish_for_test(words, false, sampler);
        let (count, held) = Live.samplers().unwrap();
        assert!(held.contains(&ours));
        // The compare mode is part of the home: the same handle for compare sampling is not held.
        assert!(!held.contains(&SamplerHome { compare: true, ..ours }));
        LIVE_SAMPLERS.withdraw_for_test(sampler);
        assert!(!Live.samplers().unwrap().1.contains(&ours));
        assert!(Live.samplers_withdrawn().unwrap() > count);
    }
}
