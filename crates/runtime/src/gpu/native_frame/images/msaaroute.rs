//! How the bytes of a multisampled surface move between the guest's layer and a Vulkan image (fixm6alias4m, ALIAS-12D, 12F and 12E): the one gate every
//! user of the fused kernels asks, from the device's report alone (no card, vendor or driver is named).
//!
//! The ways, each a Vulkan rule:
//! - A colour image made with a storage use (`Entry::msaa_storage`) is written and read through the unsigned integer view of its element size by the
//!   fused kernels (`rdna::kernels::msaa_guest_store` and `msaa_guest_load`: `OpImageWrite` and `OpImageRead` with the `Sample` operand,
//!   `shaderStorageImageMultisample`, VUID-VkImageCreateInfo-usage-00968).
//! - A colour image of a device without that feature is made for the attachment route (`Entry::msaa_attach`: `MUTABLE_FORMAT` and a colour attachment use) and
//!   written by one sample-masked draw per (layer, sample) into its unsigned integer view (`msaa_guest_fragment`): Vulkan, Fragment Operations, "Sample Mask
//!   Test": the coverage of a fragment is ANDed with `pSampleMask`, so the draw writes the one sample of the mask, and an integer colour output is written as
//!   it is, unconverted. It is read by `msaa_guest_fetch` (`OpImageFetch` with the `Sample` operand on the sampled view). The device lists the count
//!   for integer attachments and integer sampled images (`framebufferIntegerColorSampleCounts`, `sampledImageIntegerSampleCounts`, limits) or the route is not offered.
//! - A depth plane is no storage format and no attachment of integer values: its bytes go through an unsigned integer colour image of the same extent and
//!   sample count (R16_UINT for D16, R32_UINT for D32) and `vkCmdCopyImage` between the colour and the depth aspect, which VK_KHR_maintenance8 allows for
//!   size-compatible formats ("bit-wise copy operations": `depth_color_copy`, the same device fact `depth_restore` reads). Vulkan, `vkCmdCopyImage`:
//!   "The sample count of srcImage and dstImage must match" (VUID-vkCmdCopyImage-srcImage-00136), so a multisampled copy is defined. The scratch is written
//!   (refill) or read (write back) by one of the two ways above. A depth image copied into without `VK_EXT_depth_range_unrestricted` would get "values copied
//!   from srcImage outside of the range [0,1] ... written as poison" for a 32-bit float depth, and the engine reads no GPU memory to prove the values: a refill of a D32 plane is
//!   `image_refill_depth_range` there (ALIAS-12E, a device fact, named). The write back of a D32 plane reads the depth and is served: the poison rule is for a
//!   depth destination.
//! - The plane of a stencil-carrying format (fixm6alias5m): the depth aspect of `D16_UNORM_S8_UINT` and `D32_SFLOAT_S8_UINT` is size-compatible with `R16_UINT` and
//!   `R32_UINT` as that of the plain depth formats is (Vulkan Formats, "Compatible Formats for Depth-Stencil to/from Color Copies": the list is per aspect, "individual
//!   aspects of depth-stencil formats are size-compatible with certain single-component color formats when performing bit-wise copy operations"), and a copy names
//!   one aspect (`VUID-vkCmdCopyImage-pRegions-12201`'s depth and stencil aspects each contain one of the bits only, `srcSubresource.aspectMask` colour and `dstSubresource.aspectMask`
//!   depth or stencil, "must not contain both" `VUID-vkCmdCopyImage-srcSubresource-10214`), so the depth plane takes the route of a depth-only format. The stencil aspect
//!   of `S8_UINT`, `D16_UNORM_S8_UINT`, `D24_UNORM_S8_UINT` and `D32_SFLOAT_S8_UINT` is size-compatible with `R8_UINT` (the same list): the stencil plane takes
//!   the same route through an `R8_UINT` scratch of the image's extent and sample count (`Route::StencilCopy`, `stencil_route_of`), the stencil aspect copied with
//!   `VK_IMAGE_ASPECT_STENCIL_BIT`; the scratch count is the device's report for `R8_UINT` as for the other sizes. A stencil value has no range rule (the depth range poison is
//!   for a depth aspect), so both directions are served on the same facts. A depth plane of a 24-bit packing and a stencil-only image have no depth plane here (`guest_plane`).
//!
//! Cost: `route_of` is a few comparisons, once per recorded write with partners (`alias_handoff`), per owed cell and per layer of a write back; the device caps are
//! built once per process.

use super::*;
use super::ledger::depth_aspect_texel;
use super::upload::{IMAGE_REFILL_DEPTH_RANGE, TransferCaps};
use std::sync::OnceLock;

/// The direction of a move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum Move {
    /// The guest's bytes into the image (the refill of a partner, the first contents).
    ToImage,
    /// The image's bytes into the guest's layer (the write back of a writer).
    ToGuest,
}

/// How an unsigned integer image is written and read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::gpu::native_frame::images) enum Way {
    /// Storage view: `msaa_guest_store` and `msaa_guest_load`.
    Storage,
    /// Sample-masked attachment pass to write, `msaa_guest_fetch` to read.
    Attachment,
}

/// What serves a surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) enum Route {
    /// A colour image: its own unsigned integer views.
    Colour(Way),
    /// A depth plane: an unsigned integer scratch image written or read the given way, and `vkCmdCopyImage` between it and the depth aspect.
    DepthCopy(Way),
    /// The stencil plane of a depth-stencil image (fixm6alias5m): an `R8_UINT` scratch image written or read the given way, and `vkCmdCopyImage` between it and the stencil aspect.
    StencilCopy(Way),
}

/// The sample counts per element size (index = log2 of the bytes, 0 to 4: R8, R16, R32, R32G32, R32G32B32A32 UINT).
pub(in crate::gpu::native_frame::images) type Counts = [vk::SampleCountFlags; 5];

/// What the device offers the multisample routes, as reported: nothing is keyed to a card.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct MsaaCaps {
    /// `VK_KHR_maintenance8` (`offer::Report::depth_color_copy`): a depth aspect and a size-compatible colour format copy bitwise.
    pub depth_color_copy: bool,
    /// The sample-masked attachment pass and the fetch kernel exist on this device (shader modules and pipelines can be made).
    pub attachment_kernels: bool,
    /// The sample counts the device lists for an unsigned integer image used as a storage image (with `shaderStorageImageMultisample` enabled; empty without it).
    pub scratch_storage: Counts,
    /// The sample counts the device lists for an unsigned integer image used as a colour attachment and a sampled image (the image's own list, the
    /// framebuffer's and the sampled image's integer lists, intersected).
    pub scratch_attach: Counts,
}

/// The facts [`route_of`] decides on, all booleans.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct Facts {
    /// A colour image was made with a storage use and the kernels exist (`Entry::msaa_storage && TransferCaps::msaa_kernels`).
    pub storage: bool,
    /// A colour image was made for the attachment route and the attachment kernels exist.
    pub attach: bool,
    /// A scratch of the plane's element size and the image's sample count can be a storage image on this device.
    pub scratch_storage: bool,
    /// ... a colour attachment and sampled image.
    pub scratch_attach: bool,
    /// A scratch of one byte an element (`R8_UINT`, the stencil aspect's size) and the image's sample count can be a storage image / a colour attachment and
    /// sampled image on this device (fixm6alias5m).
    pub stencil_storage: bool,
    pub stencil_attach: bool,
    pub depth_color_copy: bool,
    pub depth_range_unrestricted: bool,
}

impl Facts {
    /// The facts of a surface of `samples` fragments and `format` made with the storage use `storage` and the attachment use `attach`, on a device that
    /// offers `caps`. Pure.
    pub fn of(samples: u32, format: vk::Format, storage: bool, attach: bool, caps: TransferCaps) -> Facts {
        let flag = msaaimg::count_flag(samples).unwrap_or_default();
        let elog = depth_aspect_texel(format).filter(|_| vkformat::is_depth_stencil(format)).map(|b| b.trailing_zeros() as usize);
        let has = |c: &Counts| elog.is_some_and(|i| c[i].contains(flag));
        // The stencil aspect is one byte an element: the `R8_UINT` row of the report.
        let has8 = |c: &Counts| !flag.is_empty() && c[0].contains(flag);
        Facts {
            storage: storage && caps.msaa_kernels,
            attach: attach && caps.msaa_route.attachment_kernels,
            scratch_storage: caps.msaa_kernels && has(&caps.msaa_route.scratch_storage),
            scratch_attach: caps.msaa_route.attachment_kernels && has(&caps.msaa_route.scratch_attach),
            stencil_storage: caps.msaa_kernels && has8(&caps.msaa_route.scratch_storage),
            stencil_attach: caps.msaa_route.attachment_kernels && has8(&caps.msaa_route.scratch_attach),
            depth_color_copy: caps.msaa_route.depth_color_copy,
            depth_range_unrestricted: caps.depth_range_unrestricted,
        }
    }
}

/// The route for a multisampled surface of `format`, or the name of why there is none. A surface of one sample is never asked (its transfers are
/// the copies of `upload.rs`); a count the layout does not model is refused earlier (`image_msaa_samples_unsupported`).
pub(in crate::gpu::native_frame::images) fn route_of(format: vk::Format, mv: Move, f: Facts) -> Result<Route, &'static str> {
    if !vkformat::is_depth_stencil(format) {
        // A colour image: its own views, storage first (a device with the feature keeps the route it had), then the attachment pass.
        return if f.storage {
            Ok(Route::Colour(Way::Storage))
        } else if f.attach {
            Ok(Route::Colour(Way::Attachment))
        } else {
            Err(name::IMAGE_MSAA_STORAGE)
        };
    }
    // A depth image: the depth plane of 2 or 4 bytes (D16, D32, and with a stencil aspect: the copy names the depth aspect alone, see the module text) has a
    // size-compatible colour format under maintenance8 (the per-aspect list); a 24-bit packing and a stencil-only image have no depth plane here
    // (`image_msaa_depth_contents_unserved`, as before). The stencil plane is `stencil_route_of`.
    if !matches!(depth_aspect_texel(format), Some(2 | 4)) || !f.depth_color_copy {
        return Err(name::IMAGE_MSAA_DEPTH);
    }
    // The poison rule of a 32-bit float depth destination (ALIAS-12E).
    if mv == Move::ToImage && depth_aspect_texel(format) == Some(4) && !f.depth_range_unrestricted {
        return Err(IMAGE_REFILL_DEPTH_RANGE);
    }
    if f.scratch_storage {
        Ok(Route::DepthCopy(Way::Storage))
    } else if f.scratch_attach {
        Ok(Route::DepthCopy(Way::Attachment))
    } else {
        Err(name::IMAGE_MSAA_DEPTH)
    }
}

/// The route of the stencil plane of a multisampled depth-stencil image of `format` (fixm6alias5m, the module text): an `R8_UINT` scratch of the image's extent
/// and sample count, written or read by the same ways as a colour scratch, and `vkCmdCopyImage` between its colour aspect and the stencil aspect (maintenance8's
/// per-aspect list: the 8-bit stencil aspect with `R8_UINT`). Both directions take the same facts (a stencil value has no range rule). Pure, from the facts; a format
/// with no stencil aspect, a device without the copy, and a scratch the device lists no count for are the one name the depth planes have.
pub(in crate::gpu::native_frame::images) fn stencil_route_of(format: vk::Format, f: Facts) -> Result<Route, &'static str> {
    if !vkformat::has_stencil(format) || !f.depth_color_copy {
        return Err(name::IMAGE_MSAA_DEPTH);
    }
    if f.stencil_storage {
        Ok(Route::StencilCopy(Way::Storage))
    } else if f.stencil_attach {
        Ok(Route::StencilCopy(Way::Attachment))
    } else {
        Err(name::IMAGE_MSAA_DEPTH)
    }
}

/// The route of the stencil plane of `e`, or the refusal. One sample: never asked here (a one-sample image's stencil aspect has the buffer copy of `upload.rs`).
pub(in crate::gpu::native_frame::images) fn stencil_route_for(e: &Entry, caps: TransferCaps) -> Result<Route, &'static str> {
    stencil_route_of(e.format, Facts::of(e.samples, e.format, false, false, caps))
}

/// The refusal of a move of the multisampled image `e` for a device that offers `caps`, or None when a route serves it. One sample: never refused.
pub(in crate::gpu::native_frame::images) fn refusal(e: &Entry, caps: TransferCaps, mv: Move) -> Option<&'static str> {
    if e.samples <= 1 {
        return None;
    }
    route_of(e.format, mv, Facts::of(e.samples, e.format, e.msaa_storage, e.msaa_attach, caps)).err()
}

/// The route of `e`, or the refusal.
pub(in crate::gpu::native_frame::images) fn route_for(e: &Entry, caps: TransferCaps, mv: Move) -> Result<Route, &'static str> {
    route_of(e.format, mv, Facts::of(e.samples, e.format, e.msaa_storage, e.msaa_attach, caps))
}

/// The device's multisample caps, asked once: its reports of what unsigned integer images can be used for. None without a device.
pub(in crate::gpu::native_frame::images) fn device_caps() -> MsaaCaps {
    static CAPS: OnceLock<MsaaCaps> = OnceLock::new();
    let Some(c) = crate::gpu::vk::try_ctx() else { return MsaaCaps::default() };
    *CAPS.get_or_init(|| {
        let depth_color_copy = crate::gpu::offer::shader_current().is_some_and(|o| o.report.depth_color_copy());
        let uint = |i: usize| -> vk::Format {
            [vk::Format::R8_UINT, vk::Format::R16_UINT, vk::Format::R32_UINT, vk::Format::R32G32_UINT, vk::Format::R32G32B32A32_UINT][i]
        };
        let copies = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED;
        let (mut scratch_storage, mut scratch_attach) = (Counts::default(), Counts::default());
        // `framebufferIntegerColorSampleCounts` (Vulkan 1.2 properties) and `sampledImageIntegerSampleCounts` (limits): the counts an integer colour attachment
        // and a sampled integer image may have.
        let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
        {
            let mut all = vk::PhysicalDeviceProperties2::default().push_next(&mut p12);
            unsafe { c.instance.get_physical_device_properties2(c.pdev, &mut all) };
        }
        let integer = p12.framebuffer_integer_color_sample_counts;
        let sampled_integer = c.limits.sampled_image_integer_sample_counts;
        for i in 0..5 {
            if c.storage_image_multisample {
                scratch_storage[i] = msaaimg::sample_counts(uint(i), copies | vk::ImageUsageFlags::STORAGE, vk::ImageCreateFlags::empty());
            }
            scratch_attach[i] = msaaimg::sample_counts(uint(i), copies | vk::ImageUsageFlags::COLOR_ATTACHMENT, vk::ImageCreateFlags::empty()) & integer & sampled_integer;
        }
        // The attachment pass needs buffer addresses; its modules and pipelines are made where it records (`msaaattach::available`), before any command.
        MsaaCaps { depth_color_copy, attachment_kernels: c.device_addresses, scratch_storage, scratch_attach }
    })
}

/// Whether some kernel can write the contents of a multisampled image on this device: the fused and plane kernels of the storage route, or the attachment pass.
pub(in crate::gpu::native_frame::images) fn contents_kernels() -> bool {
    msaaimg::available() || msaaattach::available()
}

/// Whether the attachment route is offered for a colour image of `samples` fragments whose element is `1 << elog` bytes: the device lists the count for
/// an integer attachment and sampled image of that size and the kernels exist (made once). A device without the answer (no device) offers nothing.
pub(in crate::gpu::native_frame::images) fn attachment_offered(samples: u32, elog: u32) -> bool {
    let caps = device_caps();
    caps.attachment_kernels && msaaimg::count_flag(samples).is_some_and(|f| caps.scratch_attach.get(elog as usize).is_some_and(|c| c.contains(f)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_counts() -> Counts {
        [vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_2 | vk::SampleCountFlags::TYPE_4 | vk::SampleCountFlags::TYPE_8; 5]
    }

    /// A made-up device report (no card, no vendor, no driver): what it offers decides the route, nothing else.
    fn report(storage: bool, attach: bool, copy: bool, range: bool) -> TransferCaps {
        TransferCaps {
            depth_range_unrestricted: range,
            msaa_kernels: storage,
            msaa_route: MsaaCaps {
                depth_color_copy: copy,
                attachment_kernels: attach,
                scratch_storage: if storage { all_counts() } else { Counts::default() },
                scratch_attach: if attach { all_counts() } else { Counts::default() },
            },
            ..TransferCaps::default()
        }
    }

    fn route(format: vk::Format, mv: Move, samples: u32, storage_use: bool, attach_use: bool, caps: TransferCaps) -> Result<Route, &'static str> {
        route_of(format, mv, Facts::of(samples, format, storage_use, attach_use, caps))
    }

    #[test]
    fn msaa_route_follows_the_device_report() {
        let rgba = vk::Format::R16G16B16A16_SFLOAT;
        let (d16, d32) = (vk::Format::D16_UNORM, vk::Format::D32_SFLOAT);
        for mv in [Move::ToImage, Move::ToGuest] {
            // A device with the storage feature keeps the route it had.
            let full = report(true, true, true, true);
            assert_eq!(route(rgba, mv, 4, true, false, full), Ok(Route::Colour(Way::Storage)));
            // An image made for the attachment route on a device without the storage kernels takes it.
            let none = report(false, true, false, false);
            assert_eq!(route(rgba, mv, 4, false, true, none), Ok(Route::Colour(Way::Attachment)));
            // Neither use, or neither kernels: the old name.
            assert_eq!(route(rgba, mv, 4, false, false, full), Err(name::IMAGE_MSAA_STORAGE));
            assert_eq!(route(rgba, mv, 4, false, true, report(false, false, false, false)), Err(name::IMAGE_MSAA_STORAGE));
            assert_eq!(route(rgba, mv, 4, true, false, report(false, true, true, true)), Err(name::IMAGE_MSAA_STORAGE));
            // A depth plane needs the bitwise depth copy: without it, the old name.
            assert_eq!(route(d16, mv, 4, false, false, report(true, true, false, true)), Err(name::IMAGE_MSAA_DEPTH));
            assert_eq!(route(d16, mv, 4, false, false, report(true, true, true, true)), Ok(Route::DepthCopy(Way::Storage)));
            // A scratch the storage feature lacks is made for the attachment pass; with neither the plane has no route.
            assert_eq!(route(d16, mv, 4, false, false, report(false, true, true, true)), Ok(Route::DepthCopy(Way::Attachment)));
            assert_eq!(route(d16, mv, 4, false, false, report(false, false, true, true)), Err(name::IMAGE_MSAA_DEPTH));
            // A count the report does not list for the scratch has no route.
            let mut few = report(true, false, true, true);
            few.msaa_route.scratch_storage[1] = vk::SampleCountFlags::TYPE_2;
            assert_eq!(route(d16, mv, 4, false, false, few), Err(name::IMAGE_MSAA_DEPTH));
            assert_eq!(route(d16, mv, 2, false, false, few), Ok(Route::DepthCopy(Way::Storage)));
            // The depth plane of a stencil-carrying format is served as a depth-only format's is (fixm6alias5m, maintenance8's per-aspect list): D16_S8 and D32_S8 by
            // their depth aspect; a 24-bit packing and a stencil-only image have no depth plane, the old name whatever the device reports.
            assert_eq!(route(vk::Format::D16_UNORM_S8_UINT, mv, 4, false, false, report(true, true, true, true)), Ok(Route::DepthCopy(Way::Storage)));
            assert_eq!(route(vk::Format::D32_SFLOAT_S8_UINT, mv, 4, false, false, report(false, true, true, true)), Ok(Route::DepthCopy(Way::Attachment)));
            assert_eq!(route(vk::Format::D32_SFLOAT_S8_UINT, mv, 4, false, false, report(true, true, false, true)), Err(name::IMAGE_MSAA_DEPTH), "no bitwise copy");
            for f in [vk::Format::D24_UNORM_S8_UINT, vk::Format::S8_UINT] {
                assert_eq!(route(f, mv, 4, false, false, report(true, true, true, true)), Err(name::IMAGE_MSAA_DEPTH), "{f:?}");
            }
            // The range rule of a 32-bit float depth destination holds for the plane of a depth-stencil format too.
            if mv == Move::ToImage {
                assert_eq!(route(vk::Format::D32_SFLOAT_S8_UINT, mv, 4, false, false, report(true, true, true, false)), Err(IMAGE_REFILL_DEPTH_RANGE));
                assert_eq!(route(vk::Format::D16_UNORM_S8_UINT, mv, 4, false, false, report(true, true, true, false)), Ok(Route::DepthCopy(Way::Storage)));
            }
            let _ = d32;
        }
    }

    /// ALIAS-12E: a D32 plane is refilled only where the device reports `VK_EXT_depth_range_unrestricted` (nothing proves its values lie in [0,1]); the write back
    /// of the same plane only reads the depth, and is served.
    #[test]
    fn a_d32_partner_without_the_range_extension_is_refused_by_name_and_its_writer_is_served() {
        let d32 = vk::Format::D32_SFLOAT;
        let without = report(true, true, true, false);
        assert_eq!(route(d32, Move::ToImage, 4, false, false, without), Err(IMAGE_REFILL_DEPTH_RANGE));
        assert_eq!(route(d32, Move::ToGuest, 4, false, false, without), Ok(Route::DepthCopy(Way::Storage)));
        let with = report(true, true, true, true);
        assert_eq!(route(d32, Move::ToImage, 4, false, false, with), Ok(Route::DepthCopy(Way::Storage)));
        // A 16-bit depth plane is no float: the range rule does not touch it.
        assert_eq!(route(vk::Format::D16_UNORM, Move::ToImage, 4, false, false, without), Ok(Route::DepthCopy(Way::Storage)));
        // Without the copy the name is the depth one, not the range (the copy is the first fact).
        assert_eq!(route(d32, Move::ToImage, 4, false, false, report(true, true, false, false)), Err(name::IMAGE_MSAA_DEPTH));
    }

    fn stencil_route(format: vk::Format, samples: u32, caps: TransferCaps) -> Result<Route, &'static str> {
        stencil_route_of(format, Facts::of(samples, format, false, false, caps))
    }

    /// fixm6alias5m: the stencil plane takes an `R8_UINT` scratch and the aspect copy wherever the made-up report offers the bitwise copy and a scratch count of one byte an
    /// element (storage first, then the attachment pass); every other report keeps the one named refusal; a format with no stencil aspect has no stencil route; nothing is
    /// keyed to a card; and the depth range rule (a depth destination only) does not touch a stencil value.
    #[test]
    fn the_stencil_plane_route_follows_the_device_report() {
        let stencil_formats = [vk::Format::S8_UINT, vk::Format::D16_UNORM_S8_UINT, vk::Format::D24_UNORM_S8_UINT, vk::Format::D32_SFLOAT_S8_UINT];
        for f in stencil_formats {
            for samples in [2u32, 4, 8] {
                assert_eq!(stencil_route(f, samples, report(true, true, true, false)), Ok(Route::StencilCopy(Way::Storage)), "{f:?} x{samples}: no range rule for a stencil value");
                assert_eq!(stencil_route(f, samples, report(false, true, true, true)), Ok(Route::StencilCopy(Way::Attachment)), "{f:?} x{samples}");
                assert_eq!(stencil_route(f, samples, report(true, true, false, true)), Err(name::IMAGE_MSAA_DEPTH), "{f:?}: no bitwise copy");
                assert_eq!(stencil_route(f, samples, report(false, false, true, true)), Err(name::IMAGE_MSAA_DEPTH), "{f:?}: no scratch route at all");
            }
            // The R8 row of the report decides (not the 16 or 32 bit rows the depth planes read).
            let mut no8 = report(true, false, true, true);
            no8.msaa_route.scratch_storage[0] = vk::SampleCountFlags::TYPE_2;
            assert_eq!(stencil_route(f, 4, no8), Err(name::IMAGE_MSAA_DEPTH), "{f:?}: the report lists no 4 sample R8 scratch");
            assert_eq!(stencil_route(f, 2, no8), Ok(Route::StencilCopy(Way::Storage)));
            let mut only8 = report(true, false, true, true);
            only8.msaa_route.scratch_storage = [vk::SampleCountFlags::TYPE_4, vk::SampleCountFlags::empty(), vk::SampleCountFlags::empty(), vk::SampleCountFlags::empty(), vk::SampleCountFlags::empty()];
            assert_eq!(stencil_route(f, 4, only8), Ok(Route::StencilCopy(Way::Storage)), "{f:?}: a device that lists only the R8 count serves the stencil plane");
            if f == vk::Format::D16_UNORM_S8_UINT {
                assert_eq!(route(f, Move::ToGuest, 4, false, false, only8), Err(name::IMAGE_MSAA_DEPTH), "and not its depth plane");
            }
        }
        // A format without a stencil aspect has no stencil plane.
        for f in [vk::Format::D16_UNORM, vk::Format::D32_SFLOAT, vk::Format::R8_UINT, vk::Format::R16G16B16A16_SFLOAT] {
            assert_eq!(stencil_route(f, 4, report(true, true, true, true)), Err(name::IMAGE_MSAA_DEPTH), "{f:?}");
        }
        // A sample count the report does not name (3, 16) has no flag, so no route.
        assert_eq!(stencil_route(vk::Format::D32_SFLOAT_S8_UINT, 3, report(true, true, true, true)), Err(name::IMAGE_MSAA_DEPTH));
    }

    /// The attachment shape is tried only where the device lists no storage shape (or has no storage feature) and the route is offered; a device that lists the
    /// storage shape keeps it exactly, and a depth image is never made for the attachment route.
    #[test]
    fn shape_takes_mutable_only_for_the_attachment_fallback() {
        let four = vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_4;
        let lists = |storage: bool, attach: bool| move |u: vk::ImageUsageFlags, _f: vk::ImageCreateFlags| {
            if u.contains(vk::ImageUsageFlags::STORAGE) { if storage { four } else { vk::SampleCountFlags::empty() } }
            else if u.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) { if attach { four } else { vk::SampleCountFlags::empty() } }
            else { four }
        };
        // No storage feature, the route offered: the attachment shape, no storage use, the mutable format.
        let s = msaaimg::shape_routed(4, false, false, true, false, true, true, lists(false, true)).unwrap();
        assert!(s.attach && s.offer.contents.is_ok());
        assert!(s.usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) && !s.usage.contains(vk::ImageUsageFlags::STORAGE));
        assert!(s.flags.contains(vk::ImageCreateFlags::MUTABLE_FORMAT));
        // The storage feature and the storage shape listed: today's shape, whatever else is offered.
        let s = msaaimg::shape_routed(4, false, false, true, true, true, true, lists(true, true)).unwrap();
        assert!(!s.attach && s.usage.contains(vk::ImageUsageFlags::STORAGE) && s.offer.contents.is_ok());
        let old = msaaimg::shape(4, false, false, true, true, true, lists(true, true)).unwrap();
        assert_eq!((s.usage, s.flags, s.offer), (old.usage, old.flags, old.offer));
        // The route not offered: the plain shape, its contents the old name.
        let s = msaaimg::shape_routed(4, false, false, true, false, true, false, lists(false, true)).unwrap();
        assert!(!s.attach && s.offer.contents == Err(name::IMAGE_MSAA_STORAGE));
        // The device lists no attachment count either: the plain shape again, never a count the report lacks.
        let s = msaaimg::shape_routed(4, false, false, true, false, true, true, lists(false, false));
        assert!(s.is_err() || !s.unwrap().attach);
        // A depth image is never an attachment-route image.
        let s = msaaimg::shape_routed(4, true, false, true, false, true, true, lists(false, true)).unwrap();
        assert!(!s.attach);
    }

    /// `msaaroute::refusal` is the one gate: one sample is never asked, a colour image follows its uses, and the answers agree with `route_of`.
    #[test]
    fn the_gate_never_refuses_a_one_sample_image_and_names_what_the_report_lacks() {
        let none = report(false, false, false, false);
        use crate::gpu::native_frame::images::tests::refill::{entry, layout_of};
        let mut e = entry(0x40_0000, layout_of(27, 56, 128, 128, 1, 1), vk::Format::R16G16B16A16_SFLOAT, Made::Color, 1, 1);
        assert_eq!(refusal(&e, none, Move::ToImage), None);
        e.samples = 4;
        assert_eq!(refusal(&e, none, Move::ToImage), Some(name::IMAGE_MSAA_STORAGE));
        e.msaa_storage = true;
        assert_eq!(refusal(&e, none, Move::ToImage), Some(name::IMAGE_MSAA_STORAGE), "the kernels are what the report lacks");
        assert_eq!(refusal(&e, report(true, false, false, false), Move::ToGuest), None);
        e.msaa_storage = false;
        e.msaa_attach = true;
        assert_eq!(refusal(&e, report(false, true, false, false), Move::ToGuest), None);
    }
}
