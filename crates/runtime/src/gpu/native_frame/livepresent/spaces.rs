//! The swapchain colour spaces the present surface offers, as the device reports them.
//!
//! Source (Vulkan specification, `vkGetPhysicalDeviceSurfaceFormatsKHR`): "pSurfaceFormats ... an array of VkSurfaceFormatKHR
//! structures", each naming a `format` and a `colorSpace` the surface supports for a swapchain. With `VK_EXT_swapchain_colorspace`
//! the colour spaces beyond `SRGB_NONLINEAR_KHR` (for example `HDR10_ST2084_EXT`) are listed by the surface only where the display and
//! the platform offer them. The spec has the call fail with `VK_ERROR_OUT_OF_HOST_MEMORY`, `VK_ERROR_OUT_OF_DEVICE_MEMORY`,
//! `VK_ERROR_SURFACE_LOST_KHR` (or an incomplete list); a failed query tells nothing about the display.
//!
//! The device fact enters only as what the surface offers (`from_query`), with the named fallback `SRGB_NONLINEAR` (the colour space
//! every swapchain format of the engine's SDR path is made in) when the surface was not asked ([`Source::NoSurface`], a replay with no
//! window), the query failed ([`Source::QueryFailed`]) or it listed nothing ([`Source::Empty`]). The display word decision
//! (`offscreen::display_for`) is the one rule on what these spaces allow; this file only reports them.
//!
//! Cost: `from_query` is a few compares over the formats the present already fetched when it makes a swapchain (no extra device
//! call, no GPU work). `offered` is asked only for an HDR format word (the live present's refusal path, the range answer every 2 s):
//! a lock and a clone of a list of a handful of entries; an SDR word never asks.

use ash::vk;
use parking_lot::Mutex;

/// The colour space every surface has; the answer when the device was not or could not be asked.
pub const FALLBACK: vk::ColorSpaceKHR = vk::ColorSpaceKHR::SRGB_NONLINEAR;

/// Where a list of colour spaces came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// The surface's own list.
    Surface,
    /// The query failed: the fallback is used.
    QueryFailed,
    /// The query succeeded and listed no format: the fallback is used.
    Empty,
    /// No surface was made yet (a replay with no window): the fallback is used.
    NoSurface,
}

impl Source {
    pub fn name(self) -> &'static str {
        match self {
            Source::Surface => "surface",
            Source::QueryFailed => "colour_spaces_query_failed",
            Source::Empty => "colour_spaces_empty",
            Source::NoSurface => "colour_spaces_no_surface",
        }
    }
}

/// The colour spaces to offer the display rule, and where they came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spaces {
    pub list: Vec<vk::ColorSpaceKHR>,
    pub source: Source,
}

impl Spaces {
    fn fallback(source: Source) -> Spaces {
        Spaces { list: vec![FALLBACK], source }
    }
}

/// Whether the present builds a swapchain for this surface format: the formats it makes for each colour space beyond `SRGB_NONLINEAR`
/// are `A2B10G10R10` or `A2R10G10B10` for `HDR10_ST2084_EXT` and `R16G16B16A16_SFLOAT` for `EXTENDED_SRGB_LINEAR_EXT` (`vk::present::space_format`).
/// A colour space the surface lists only with other formats is not offered (the display word's named fallback follows). Any other space
/// is listed as the surface reports it.
fn builds(f: &vk::SurfaceFormatKHR) -> bool {
    match f.color_space {
        vk::ColorSpaceKHR::HDR10_ST2084_EXT => matches!(f.format, vk::Format::A2B10G10R10_UNORM_PACK32 | vk::Format::A2R10G10B10_UNORM_PACK32),
        vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT => f.format == vk::Format::R16G16B16A16_SFLOAT,
        _ => true,
    }
}

/// The colour spaces of a `vkGetPhysicalDeviceSurfaceFormatsKHR` answer, each once, in the order the surface lists them (those the present builds a swapchain for).
pub fn from_query(answer: Result<&[vk::SurfaceFormatKHR], vk::Result>) -> Spaces {
    match answer {
        Err(_) => Spaces::fallback(Source::QueryFailed),
        Ok([]) => Spaces::fallback(Source::Empty),
        Ok(formats) => {
            let mut list: Vec<vk::ColorSpaceKHR> = Vec::with_capacity(formats.len());
            for f in formats {
                if builds(f) && !list.contains(&f.color_space) {
                    list.push(f.color_space);
                }
            }
            Spaces { list, source: Source::Surface }
        }
    }
}

/// What a present surface was last found to offer.
pub struct Kept(Mutex<Option<Spaces>>);

impl Kept {
    pub const fn new() -> Kept {
        Kept(Mutex::new(None))
    }

    /// Keeps `spaces` with the surface (replacing an earlier answer: a swapchain made again asks again, from the formats it fetches anyway).
    pub fn keep(&self, spaces: Spaces) {
        *self.0.lock() = Some(spaces);
    }

    /// What the surface offers, or the named fallback when no surface was asked.
    pub fn get(&self) -> Spaces {
        self.0.lock().clone().unwrap_or_else(|| Spaces::fallback(Source::NoSurface))
    }
}

/// The present surface's colour spaces (one per process: there is one present surface).
static SURFACE: Kept = Kept::new();

/// Called where the present surface's formats are fetched: keeps the colour spaces they name, and logs the fallback by name once.
pub fn record(answer: Result<&[vk::SurfaceFormatKHR], vk::Result>) {
    let spaces = from_query(answer);
    if spaces.source != Source::Surface {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| crate::warn!("present: the surface's colour spaces are not known ({}): {:?} is offered", spaces.source.name(), FALLBACK));
    }
    SURFACE.keep(spaces);
}

/// The colour spaces the present surface offers (the `PresentOps::colour_spaces` of the device).
pub fn offered() -> Vec<vk::ColorSpaceKHR> {
    SURFACE.get().list
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRGB: vk::ColorSpaceKHR = vk::ColorSpaceKHR::SRGB_NONLINEAR;
    const HDR10: vk::ColorSpaceKHR = vk::ColorSpaceKHR::HDR10_ST2084_EXT;

    fn fmt(format: vk::Format, color_space: vk::ColorSpaceKHR) -> vk::SurfaceFormatKHR {
        vk::SurfaceFormatKHR { format, color_space }
    }

    #[test]
    fn a_made_up_sdr_only_surface_offers_the_srgb_space_once() {
        let r = [fmt(vk::Format::B8G8R8A8_UNORM, SRGB), fmt(vk::Format::R8G8B8A8_UNORM, SRGB), fmt(vk::Format::A2B10G10R10_UNORM_PACK32, SRGB)];
        assert_eq!(from_query(Ok(&r)), Spaces { list: vec![SRGB], source: Source::Surface });
    }

    #[test]
    fn a_made_up_hdr_surface_offers_both_spaces_in_the_order_listed() {
        let r = [fmt(vk::Format::B8G8R8A8_UNORM, SRGB), fmt(vk::Format::A2B10G10R10_UNORM_PACK32, HDR10), fmt(vk::Format::R8G8B8A8_UNORM, SRGB)];
        assert_eq!(from_query(Ok(&r)), Spaces { list: vec![SRGB, HDR10], source: Source::Surface });
        // A surface that lists only an HDR space offers only it: nothing is added to what the device reported.
        let only = [fmt(vk::Format::A2B10G10R10_UNORM_PACK32, HDR10)];
        assert_eq!(from_query(Ok(&only)).list, vec![HDR10]);
    }

    #[test]
    fn a_space_is_offered_only_with_a_format_the_present_builds_for_it() {
        const SCRGB: vk::ColorSpaceKHR = vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT;
        let r = [fmt(vk::Format::B8G8R8A8_UNORM, SRGB), fmt(vk::Format::R16G16B16A16_SFLOAT, SCRGB), fmt(vk::Format::A2R10G10B10_UNORM_PACK32, HDR10)];
        assert_eq!(from_query(Ok(&r)).list, vec![SRGB, SCRGB, HDR10]);
        // scRGB in a 10-bit format and HDR10 in 8 bits are not swapchains the present makes: not offered.
        let odd = [fmt(vk::Format::B8G8R8A8_UNORM, SRGB), fmt(vk::Format::A2B10G10R10_UNORM_PACK32, SCRGB), fmt(vk::Format::B8G8R8A8_UNORM, HDR10)];
        assert_eq!(from_query(Ok(&odd)).list, vec![SRGB]);
        // A space with two formats is listed once, by the one that builds.
        let two = [fmt(vk::Format::B8G8R8A8_UNORM, HDR10), fmt(vk::Format::A2B10G10R10_UNORM_PACK32, HDR10)];
        assert_eq!(from_query(Ok(&two)).list, vec![HDR10]);
    }

    #[test]
    fn a_failed_or_empty_query_gives_the_named_fallback_for_every_error_value() {
        for e in [vk::Result::ERROR_OUT_OF_HOST_MEMORY, vk::Result::ERROR_OUT_OF_DEVICE_MEMORY, vk::Result::ERROR_SURFACE_LOST_KHR, vk::Result::INCOMPLETE] {
            assert_eq!(from_query(Err(e)), Spaces { list: vec![FALLBACK], source: Source::QueryFailed }, "{e:?}");
        }
        assert_eq!(from_query(Ok(&[])), Spaces { list: vec![FALLBACK], source: Source::Empty });
        assert_eq!(FALLBACK, SRGB);
        let names = [Source::Surface, Source::QueryFailed, Source::Empty, Source::NoSurface].map(Source::name);
        assert!(names.iter().enumerate().all(|(i, n)| names.iter().skip(i + 1).all(|m| m != n)), "each source has its own name");
    }

    #[test]
    fn a_kept_answer_stays_with_the_surface_until_replaced_and_no_surface_is_the_fallback() {
        let k = Kept::new();
        assert_eq!(k.get(), Spaces { list: vec![FALLBACK], source: Source::NoSurface });
        let hdr = [fmt(vk::Format::A2B10G10R10_UNORM_PACK32, HDR10), fmt(vk::Format::B8G8R8A8_UNORM, SRGB)];
        k.keep(from_query(Ok(&hdr)));
        assert_eq!(k.get().list, vec![HDR10, SRGB]);
        assert_eq!(k.get().list, vec![HDR10, SRGB], "asking does not change it");
        k.keep(from_query(Err(vk::Result::ERROR_SURFACE_LOST_KHR)));
        assert_eq!(k.get(), Spaces { list: vec![FALLBACK], source: Source::QueryFailed });
    }
}
