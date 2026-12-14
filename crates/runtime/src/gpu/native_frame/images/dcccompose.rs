//! fixlive5b: the compose of a DCC texture whose keys are of different kinds (`dcckeys.rs`, `dcckeymap.rs`), the PC way: Vulkan copies and clears only.
//!
//! The image is first made from the data bytes as a plain texture (every 0xFF tile is right). Then:
//! * every tile whose key is a clear code, or 0x20 (the colour of the writer's clear registers, `dcckeys.rs::register_value`), is written as that colour.
//!   `vkCmdClearColorImage` clears whole subresources, so the colour is made in a small patch image of the texture's own format (one array layer for each
//!   clear colour, at most five: the four codes and the registers'; as large as the largest clear rectangle (one tile row high, or a whole mip tail
//!   level); the driver converts the colour to the format, the CPU does no format math) and ONE `vkCmdCopyImage` copies every clear rectangle from it
//!   (Vulkan, Copying Data Between Images: "the formats of srcImage and dstImage must be compatible", the regions of one call do not overlap in the
//!   destination: the rectangles are disjoint tiles);
//! * every tile whose key is comp to single (0x10) takes the colour of the first texel of the 256 byte block it lies in, over the whole tile (fixlive5c: any
//!   texel size). The block is addrlib's `Block256_2d` (16x16, 16x8, 8x8, 8x4, 4x4 texels for 1, 2, 4, 8, 16 byte texels, `dcckeymap::block_dims`) and the colour is
//!   in its first texel: Mesa radv's clear (`radv_meta_clear.c`, `build_clear_dcc_comp_to_single_shader` and `radv_clear_dcc_comp_to_single`, Mesa 23.0.0) stores
//!   the clear value "at the beginning of every 256B block" with a shader that writes the texel `block id * dcc block size` through an unsigned view of the
//!   texel's size (`R8_UINT` .. `R32G32B32A32_UINT`), and `dcc_block_width` and `dcc_block_height` are the library's compress block. A key's pixel group (the
//!   `tile` here: 8x8 for 1, 2 and 4 byte texels) is one block for 4, 8 and 16 byte texels and a part of one for 1 and 2 byte texels: each tile takes the
//!   colour of the block it lies in (`Compose::origins`). The copy cannot read and write one image
//!   (the recorder has no `GENERAL` use), so the origin texels are gathered into a scratch image of the size-compatible unsigned format (Vulkan, Copying
//!   Data Between Images, Size Compatibility: "formats with the same texel block size are compatible"), one cell of the tile's size for each tile, and the
//!   tile is filled by doubling: scratch to image and image to scratch alternately, x then y, `2 * (log2 w + log2 h)` copy calls in all, each one call
//!   with one region for every tile (a region is clipped to the part of the tile inside the image). Nothing is converted: bytes move. The singles are
//!   recorded before the clear copy, so a gather reads the data bytes of the plain upload.
//!   Evidence: the radv text above (downloaded to `coverage/public/fixlive5c-mesa`, Mesa 23.0.0 `radv_meta_clear.c`) and `addrlib2.cpp` `Block256_2d` and
//!   `gfx10addrlib.cpp` `HwlComputeDccInfo` (Mesa 26.3.2-2). The hardware's own read of the block is not in any text; Mesa's write is what the hardware reads
//!   back for every driver that uses comp to single (best evidence, owner G391, named).
//!
//! A multisampled image (a colour target of 2, 4 or 8 samples, one plane per sample) takes the same compose: the scratch images have the image's sample count, and a
//! `vkCmdCopyImage` between two images of one sample count copies every sample of its regions (Vulkan, Copying Data Between Images: "srcImage and dstImage must have the
//! same sample count"), so each sample plane's block first texel is spread over its block in its own plane. The device must offer the count for the scratch's unsigned format
//! with the transfer usages (`MemoryReport::msaa_transfer`); else the refusal is `image_msaa_samples_unsupported`, as for every multisampled image of the engine.
//!
//! The scratch budget is the device's, not a number: the copy scratch and the recorded copy regions of a frame may take `1 / SHARE_DIV` of the room the device
//! reports in its device local heap with the most room (`MemoryReport`, `allowance`: `VK_EXT_memory_budget` usage and budget; without it `1 / NO_BUDGET_DIV` of the
//! heap's size from the memory properties), less what the composes already recorded this frame took (`MetaWrites::compose_frame`). A scratch image must also fit the
//! device's `maxImageDimension2D`: the cells are laid in as many columns as that needs (`scratch_grid_within`). Over the budget the compose is not made and the
//! refusal `image_map_depth_stencil_scratch_budget` names it, with the measured need in the trace line (`Cost`).
//!
//! Cost per texture made from keys (once, never per draw): the clear patch (`largest rectangle * texel * colours` bytes), the scratch for singles
//! (`tiles * tile bytes`, within the depth moves' scratch budget; over it the refusal `image_map_depth_stencil_scratch_budget` names the cap and the texture stays a hole);
//! GPU: at most five clears and one copy call, and for singles `2 * (log2 w + log2 h)` copy calls; CPU: one region per rectangle or tile (recorded, not looped over texels).

use crate::gpu::native_frame::hostlife::vk_lost;
use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::images::evict::{CtxReport, Report};
use crate::gpu::native_frame::images::refill::dcckeymap::Rect;
use crate::gpu::native_frame::images::refill::dcckeys::{why, Compose};

/// One step of the tile fill by doubling (offsets in texels, relative to the tile's origin in the image or to the cell's origin in the scratch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct Step {
    /// The copy goes image to scratch (else scratch to image).
    pub to_scratch: bool,
    /// The first step: it gathers the texel of the tile's 256 byte block's corner (`Compose::origins`), not a texel of the tile.
    pub gather: bool,
    pub src: (u32, u32),
    pub dst: (u32, u32),
    pub extent: (u32, u32),
}

/// The copy calls that fill every texel of a `w` by `h` tile (powers of two) with the colour gathered from the tile's block corner, bytes only. The scratch
/// cell of a tile holds a copy of the part of the tile already filled, so the next doubling can read it (the image is never both source and destination of
/// one call). `first_apart`: some tile's colour is not at its own first texel (a tile that is a part of a bigger block), so one more call writes the tile's
/// first texel from the cell (every doubling after it writes the other texels).
pub(in crate::gpu::native_frame::images) fn single_steps(w: u32, h: u32, first_apart: bool) -> Vec<Step> {
    let mut v = vec![Step { to_scratch: true, gather: true, src: (0, 0), dst: (0, 0), extent: (1, 1) }];
    if first_apart {
        v.push(Step { to_scratch: false, gather: false, src: (0, 0), dst: (0, 0), extent: (1, 1) });
    }
    let mut k = 1;
    while k < w {
        v.push(Step { to_scratch: false, gather: false, src: (0, 0), dst: (k, 0), extent: (k, 1) });
        if 2 * k < w || h > 1 {
            v.push(Step { to_scratch: true, gather: false, src: (k, 0), dst: (k, 0), extent: (k, 1) });
        }
        k *= 2;
    }
    k = 1;
    while k < h {
        v.push(Step { to_scratch: false, gather: false, src: (0, 0), dst: (0, k), extent: (w, k) });
        if 2 * k < h {
            v.push(Step { to_scratch: true, gather: false, src: (0, k), dst: (0, k), extent: (w, k) });
        }
        k *= 2;
    }
    v
}

/// Whether some single's colour is not at its own tile's first texel (`single_steps`).
pub(in crate::gpu::native_frame::images) fn first_apart(c: &Compose) -> bool {
    c.singles.iter().zip(&c.origins).any(|(r, o)| (r.x, r.y) != *o)
}

/// The cells the scratch of `n` tiles of `tile` texels is cut in: `grid` cells a row (at most 256), and the scratch's extent.
pub(in crate::gpu::native_frame::images) fn scratch_grid(n: usize, tile: (u32, u32)) -> (u32, (u32, u32)) {
    let grid = n.clamp(1, 256) as u32;
    let rows = (n as u32).div_ceil(grid).max(1);
    (grid, (grid * tile.0, rows * tile.1))
}

/// The origin of tile `i`'s cell in the scratch.
pub(in crate::gpu::native_frame::images) fn cell_origin(i: usize, grid: u32, tile: (u32, u32)) -> (u32, u32) {
    ((i as u32 % grid) * tile.0, (i as u32 / grid) * tile.1)
}

/// One region of a copy call: the source and destination subresources (level, layer) and offsets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame::images) struct Region {
    pub src: (u32, u32),
    pub src_offset: (u32, u32),
    pub dst: (u32, u32),
    pub dst_offset: (u32, u32),
    pub extent: (u32, u32),
}

/// The regions of a step for every single tile (`tiles[i]` is in cell `i` of the scratch, its colour is at `origins[i]` of its own level and layer). The
/// gather step reads the colour's texel; every other step is clipped to the part of the tile inside the image (`Rect::w` and `h` are the clipped
/// tile of an edge: a copy region must lie in the image, Vulkan, Copying Data Between Images: "the sum of offset and extent ... must not be greater than
/// the extent of the subresource"), and a tile with nothing left in a step has no region in it.
pub(in crate::gpu::native_frame::images) fn step_regions(step: &Step, tiles: &[Rect], origins: &[(u32, u32)], grid: u32, tile: (u32, u32)) -> Vec<Region> {
    tiles.iter().enumerate().filter_map(|(i, r)| {
        let cell = cell_origin(i, grid, tile);
        let at = |origin: (u32, u32), off: (u32, u32)| (origin.0 + off.0, origin.1 + off.1);
        if step.gather {
            return Some(Region { src: (r.level, r.layer), src_offset: origins[i], dst: (0, 0), dst_offset: at(cell, step.dst), extent: step.extent });
        }
        let on_image = if step.to_scratch { step.src } else { step.dst };
        let extent = (step.extent.0.min(r.w.saturating_sub(on_image.0)), step.extent.1.min(r.h.saturating_sub(on_image.1)));
        if extent.0 == 0 || extent.1 == 0 {
            return None;
        }
        Some(if step.to_scratch {
            Region { src: (r.level, r.layer), src_offset: at((r.x, r.y), step.src), dst: (0, 0), dst_offset: at(cell, step.dst), extent }
        } else {
            Region { src: (0, 0), src_offset: at(cell, step.src), dst: (r.level, r.layer), dst_offset: at((r.x, r.y), step.dst), extent }
        })
    }).collect()
}

/// The regions of the clear copy: the rectangles of colour `i` come from layer `i` of the patch at offset 0 (every rectangle is at most the patch's size).
pub(in crate::gpu::native_frame::images) fn clear_regions(c: &Compose) -> Vec<Region> {
    c.clears.iter().enumerate().flat_map(|(i, (_, rects))| {
        rects.iter().map(move |r| Region { src: (0, i as u32), src_offset: (0, 0), dst: (r.level, r.layer), dst_offset: (r.x, r.y), extent: (r.w, r.h) })
    }).collect()
}

/// The patch's extent: wide and high enough for every clear rectangle (the tiles' rectangles are at most one tile row high; a mip tail level's is a whole level).
pub(in crate::gpu::native_frame::images) fn patch_extent(c: &Compose) -> (u32, u32) {
    c.clears.iter().flat_map(|(_, rects)| rects.iter()).fold((1, 1), |(w, h), r| (w.max(r.w), h.max(r.h)))
}

/// The images a compose needs, made before the texture is (so a failure leaves a hole and nothing made).
pub(in crate::gpu::native_frame::images) struct Scratches {
    patch: Option<depth_restore::UintScratch>,
    single: Option<(depth_restore::UintScratch, u32)>,
}

fn usage() -> vk::ImageUsageFlags {
    vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST
}

/// The copies the compose needs of a format: `TRANSFER_SRC` and `TRANSFER_DST` in the device's own report (`vkGetPhysicalDeviceFormatProperties`, Vulkan, Formats,
/// "VK_FORMAT_FEATURE_TRANSFER_SRC_BIT"): a device that does not offer them for the texture's format (or the unsigned format of its texel size) leaves the
/// texture a hole with the named reason. Nothing is keyed to a card or a driver.
pub(in crate::gpu::native_frame::images) fn offered(format: vk::Format) -> bool {
    vkformat::format_features(format).contains(vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST)
}

/// The refusal a compose over the device's budget gets (the name the depth moves' scratch already uses: one named stop for "the scratch does not fit").
pub const SCRATCH_BUDGET: &str = "image_map_depth_stencil_scratch_budget";

/// The compose may take at most this share of the room of the device local heap with the most room (`allowance`).
pub const SHARE_DIV: u64 = 8;
/// Without `VK_EXT_memory_budget` the room is this share of the device local heap's size (the memory properties' own report; named fallback).
pub const NO_BUDGET_DIV: u64 = 32;

/// One memory heap of the device's report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Heap {
    pub device_local: bool,
    /// `VkMemoryHeap::size`.
    pub size: u64,
    /// `VkPhysicalDeviceMemoryBudgetPropertiesEXT` `heapUsage` and `heapBudget`; None without the extension.
    pub budget: Option<(u64, u64)>,
}

/// What the device reports of its memory and image limits (`vkGetPhysicalDeviceMemoryProperties2` with the budget chain, `VkPhysicalDeviceLimits`): nothing is
/// keyed to a card, a vendor or a driver. Tests give a made-up one (`MetaWrites::compose_report`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MemoryReport {
    pub heaps: Vec<Heap>,
    /// `maxImageDimension2D`; 0: no device (nothing can be made).
    pub max_image_dimension_2d: u32,
    /// The sample counts the device offers for a 2D optimal image of the scratch's unsigned format with the transfer usages the copies need
    /// (`vkGetPhysicalDeviceImageFormatProperties` `sampleCounts`); empty: none (a multisampled compose is refused `image_msaa_samples_unsupported`, as every
    /// multisampled image of the engine is, `msaaimg.rs`). Asked only for a multisampled compose (`device_report`).
    pub msaa_transfer: vk::SampleCountFlags,
}

/// The device's own report, or an empty one when no device is open (then no compose is made). `ms_scratch`: the unsigned format of a multisampled compose's
/// scratch, whose transfer sample counts are asked of the device (one `vkGetPhysicalDeviceImageFormatProperties` call); None: not asked, `msaa_transfer` empty.
pub(in crate::gpu::native_frame::images) fn device_report(ms_scratch: Option<vk::Format>) -> MemoryReport {
    let Some(c) = crate::gpu::vk::try_ctx() else { return MemoryReport::default() };
    let budgets = CtxReport(c).heaps();
    let n = c.mem_props.memory_heap_count as usize;
    let heaps = (0..n.min(c.mem_props.memory_heaps.len())).map(|i| {
        let h = c.mem_props.memory_heaps[i];
        Heap { device_local: h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL), size: h.size, budget: budgets.as_ref().and_then(|b| b.get(i).copied()) }
    }).collect();
    let msaa_transfer = ms_scratch.map_or(vk::SampleCountFlags::empty(), |format| unsafe {
        c.instance.get_physical_device_image_format_properties(c.pdev, format, vk::ImageType::TYPE_2D, vk::ImageTiling::OPTIMAL, usage(), vk::ImageCreateFlags::empty())
    }.map_or(vk::SampleCountFlags::empty(), |f| f.sample_counts));
    MemoryReport { heaps, max_image_dimension_2d: c.limits.max_image_dimension_2d, msaa_transfer }
}

/// The bytes a frame's composes may take in all: the share of the room of the device local heap with the most room (see the module text), 0 when the report names
/// no device local heap. Pure.
pub(in crate::gpu::native_frame::images) fn frame_allowance(r: &MemoryReport) -> u64 {
    r.heaps.iter().filter(|h| h.device_local).map(|h| match h.budget {
        Some((usage, budget)) if budget > 0 => budget.saturating_sub(usage) / SHARE_DIV,
        _ => h.size / NO_BUDGET_DIV,
    }).max().unwrap_or(0)
}

/// The cells of the scratch of `n` tiles of `tile` texels, `grid` cells a row, laid in as few columns as `max_dim` (`maxImageDimension2D`) lets the rows fit:
/// 256 cells a row at most (`scratch_grid`'s rule), more only when the rows would pass the limit. None: not even a row as wide as the limit holds them.
pub(in crate::gpu::native_frame::images) fn scratch_grid_within(n: usize, tile: (u32, u32), max_dim: u32) -> Option<(u32, (u32, u32))> {
    if n == 0 || tile.0 == 0 || tile.1 == 0 || max_dim == 0 {
        return None;
    }
    let widest = (max_dim / tile.0).max(1) as usize;
    let mut grid = n.clamp(1, 256).min(widest);
    loop {
        let rows = n.div_ceil(grid) as u64;
        let extent = (grid as u64 * u64::from(tile.0), rows * u64::from(tile.1));
        if extent.0 <= u64::from(max_dim) && extent.1 <= u64::from(max_dim) {
            return Some((grid as u32, (extent.0 as u32, extent.1 as u32)));
        }
        if grid >= widest {
            return None;
        }
        grid = (grid * 2).min(widest);
    }
}

/// What a compose costs, measured on its tile list (`cost`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cost {
    /// Comp to single tiles, and the clear rectangles.
    pub tiles: u64,
    pub clear_rects: u64,
    /// `vkCmdCopyImage` calls (the doubling's steps with a region in them, and the clear copy) and the regions in all of them.
    pub calls: u32,
    pub regions: u64,
    /// The scratch images' bytes (the cells of the singles, the clear patch) and the bytes the regions take when recorded.
    pub scratch_bytes: u64,
    pub region_bytes: u64,
}

impl Cost {
    /// The bytes counted against the frame's allowance.
    pub fn need(&self) -> u64 {
        self.scratch_bytes.saturating_add(self.region_bytes)
    }
}

/// What a compose would cost here and what the frame may spend (`NativeImages::compose_measure`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Measure {
    pub cost: Cost,
    /// The frame's allowance in all, and what this frame's earlier composes took of it.
    pub allowance: u64,
    pub taken: u64,
    /// The scratch cells' grid (cells a row and the extent), None when no single tile needs one or no grid fits `maxImageDimension2D`.
    pub grid: Option<(u32, (u32, u32))>,
    /// A scratch grid that fits the device's image limit exists (or no scratch is needed).
    pub fits_dimension: bool,
    /// The device offers the compose's sample count for the scratch (always true for one sample).
    pub msaa_offered: bool,
}

impl Measure {
    /// Whether the compose fits: a grid inside the image limit, and its bytes inside what the frame has left.
    pub fn fits(&self) -> bool {
        self.fits_dimension && self.cost.need() <= self.allowance.saturating_sub(self.taken)
    }
}

/// The recorded size of one copy region (`VkImageCopy`: two subresource layers, two offsets, an extent).
pub const REGION_BYTES: u64 = std::mem::size_of::<vk::ImageCopy>() as u64;

/// The regions of a step, counted without making them (`step_regions`'s rule: the gather has one per tile, the others one per tile with something left inside
/// the image).
fn step_region_count(step: &Step, tiles: &[Rect]) -> u64 {
    if step.gather {
        return tiles.len() as u64;
    }
    let on_image = if step.to_scratch { step.src } else { step.dst };
    tiles.iter().filter(|r| step.extent.0.min(r.w.saturating_sub(on_image.0)) != 0 && step.extent.1.min(r.h.saturating_sub(on_image.1)) != 0).count() as u64
}

/// The cost of composing `c` over an image of `texel` bytes a texel, with the scratch cells laid in `grid_extent` (None: the cell grid of `scratch_grid`).
/// Pure; the same count the recording makes (one call per step: no call limit is reported by the device for the regions of one `vkCmdCopyImage`).
pub(in crate::gpu::native_frame::images) fn cost(c: &Compose, texel: u32, grid_extent: Option<(u32, u32)>) -> Cost {
    let mut cost = Cost { tiles: c.singles.len() as u64, clear_rects: c.clears.iter().map(|(_, r)| r.len() as u64).sum(), ..Cost::default() };
    if !c.singles.is_empty() {
        let (_, default_extent) = scratch_grid(c.singles.len(), c.tile);
        let extent = grid_extent.unwrap_or(default_extent);
        cost.scratch_bytes += u64::from(extent.0) * u64::from(extent.1) * u64::from(texel) * u64::from(c.samples.max(1));
        for step in single_steps(c.tile.0, c.tile.1, first_apart(c)) {
            let n = step_region_count(&step, &c.singles);
            if n != 0 {
                cost.calls += 1;
                cost.regions += n;
            }
        }
    }
    if !c.clears.is_empty() {
        let (w, h) = patch_extent(c);
        cost.scratch_bytes += u64::from(w) * u64::from(h) * u64::from(texel) * c.clears.len() as u64 * u64::from(c.samples.max(1));
        cost.calls += 1;
        cost.regions += cost.clear_rects;
    }
    cost.region_bytes = cost.regions.saturating_mul(REGION_BYTES);
    cost
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// What composing `c` over an image of `format` costs now and what the frame has left (module text): the scratch grid the device's image limit allows, the
    /// cost on it, the allowance of the device's report (or the made-up one), and what this frame's composes took. Pure on the store but for one device query.
    pub(in crate::gpu::native_frame::images) fn compose_measure(&self, format: vk::Format, c: &Compose) -> Measure {
        let texel = format_table::aspect_bytes(format, vk::ImageAspectFlags::COLOR).unwrap_or(0);
        let ms_scratch = (c.samples > 1).then(|| msaaimg::uint_format(texel)).flatten();
        let report = self.refills.meta_writes.compose_report.clone().unwrap_or_else(|| device_report(ms_scratch));
        let msaa_offered = c.samples <= 1 || (ms_scratch.is_some() && msaaimg::count_flag(c.samples).is_some_and(|flag| report.msaa_transfer.contains(flag)));
        let (grid, fits_dimension) = if c.singles.is_empty() {
            (None, true)
        } else {
            let grid = scratch_grid_within(c.singles.len(), c.tile, report.max_image_dimension_2d);
            (grid, grid.is_some())
        };
        let taken = match self.refills.meta_writes.compose_frame {
            (f, bytes) if f == self.contents.frame_no => bytes,
            _ => 0,
        };
        Measure { cost: cost(c, texel, grid.map(|g| g.1)), allowance: frame_allowance(&report), taken, grid, fits_dimension, msaa_offered }
    }

    /// Makes the patch and scratch images `c` needs for the texture `s` (module text), refusing by name when the device does not offer the copies or the frame's
    /// budget is full. Cost: the images, once.
    pub(in crate::gpu::native_frame::images) fn dcc_compose_prepare(&mut self, s: &TextureSpec, c: &Compose) -> Result<Scratches, &'static str> {
        self.compose_prepare_for(s.format, c).map_err(|(why, _)| why)
    }

    /// [`NativeImages::dcc_compose_prepare`] for any image of `format` (a colour target's too): the scratch images `c` needs, or the refusal and what the compose
    /// would have cost (`Cost`, for the trace line). The budget is the device's report less what this frame's composes took (module text); a made-up report is
    /// `MetaWrites::compose_report`. Nothing is made when anything fails.
    pub(in crate::gpu::native_frame::images) fn compose_prepare_for(&mut self, format: vk::Format, c: &Compose) -> Result<Scratches, (&'static str, Cost)> {
        let unoffered = |why: &'static str| (why, Cost::default());
        let texel = format_table::aspect_bytes(format, vk::ImageAspectFlags::COLOR).ok_or(unoffered(why::COMPOSE_UNOFFERED))?;
        if !c.clears.is_empty() && !offered(format) {
            return Err(unoffered(why::COMPOSE_UNOFFERED));
        }
        let uint = msaaimg::uint_format(texel).ok_or(unoffered(why::COMPOSE_UNOFFERED))?;
        if !c.singles.is_empty() && !(offered(uint) && offered(format)) {
            return Err(unoffered(why::COMPOSE_UNOFFERED));
        }
        // The clear patch is a one-sample image of the format's own: a compose with clears is never multisampled (`keys_decide`).
        if c.samples > 1 && !c.clears.is_empty() {
            return Err(unoffered(why::COMPOSE_UNOFFERED));
        }
        let measure = self.compose_measure(format, c);
        if !measure.msaa_offered {
            return Err((name::IMAGE_MSAA_SAMPLES, measure.cost));
        }
        if !measure.fits() {
            return Err((SCRATCH_BUDGET, measure.cost));
        }
        let (measured, grid) = (measure.cost, measure.grid);
        let patch = if c.clears.is_empty() {
            None
        } else {
            let (w, h) = patch_extent(c);
            Some(self.compose_scratch(format, (w, h), c.clears.len() as u32, c.samples).map_err(|why| (why, measured))?)
        };
        let single = match grid {
            None => None,
            Some((grid, extent)) => match self.compose_scratch(uint, extent, 1, c.samples) {
                Ok(made) => Some((made, grid)),
                Err(why) => {
                    if let Some(p) = patch {
                        self.depth_bindings.depth_moves.retire_uint(p);
                    }
                    return Err((why, measured));
                }
            },
        };
        self.refills.meta_writes.compose_frame = (self.contents.frame_no, measure.taken.saturating_add(measured.need()));
        Ok(Scratches { patch, single })
    }

    /// One scratch image of `format`, `extent` and `layers`, for copies, and its array view (the owner of a `UintScratch` frees the view with the image).
    fn compose_scratch(&mut self, format: vk::Format, extent: (u32, u32), layers: u32, samples: u32) -> Result<depth_restore::UintScratch, &'static str> {
        let extent = vk::Extent3D { width: extent.0, height: extent.1, depth: 1 };
        let samples = msaaimg::count_flag(samples).unwrap_or(vk::SampleCountFlags::TYPE_1);
        let spec = createinfo::CreateSpec {
            flags: vk::ImageCreateFlags::empty(), image_type: vk::ImageType::TYPE_2D, format, extent, mip_levels: 1, array_layers: layers, samples,
            tiling: vk::ImageTiling::OPTIMAL, usage: usage(), initial_layout: vk::ImageLayout::UNDEFINED, cube_ok: false,
        };
        let (image, _) = self.make_image(&spec, None, &None)?;
        let c = ctx();
        let bytes = self.active.placer.placed_of(&[image])[0].map_or(0, |p| p.size);
        let vi = vk::ImageViewCreateInfo::default().image(image).view_type(vk::ImageViewType::TYPE_2D_ARRAY).format(format)
            .subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: layers });
        match unsafe { c.device.create_image_view(&vi, None).map_err(vk_lost("vkCreateImageView")) } {
            Ok(view) => Ok(depth_restore::UintScratch::of(image, bytes, view, extent)),
            Err(_) => {
                unsafe { bindless::destroy_owned_image(&c.device, image) };
                self.active.placer.release_on(c, image);
                Err(name::IMAGE_CREATE)
            }
        }
    }

    /// Records the compose over the plain image of the texture at `base` and retires the scratch images (the frame's scratch). Cost: module text.
    pub(in crate::gpu::native_frame::images) fn dcc_compose_record(&mut self, io: &mut Io<'_>, base: u64, c: &Compose, scratches: Scratches) -> Result<(), &'static str> {
        let result = self.dcc_compose_calls(io, base, c, &scratches);
        for s in [scratches.patch, scratches.single.map(|(s, _)| s)].into_iter().flatten() {
            self.depth_bindings.depth_moves.retire_uint(s);
        }
        result
    }

    /// Retires scratch images that were prepared and not used (the texture was not made).
    pub(in crate::gpu::native_frame::images) fn dcc_compose_abandon(&mut self, scratches: Scratches) {
        for s in [scratches.patch, scratches.single.map(|(s, _)| s)].into_iter().flatten() {
            self.depth_bindings.depth_moves.retire_uint(s);
        }
    }

    fn dcc_compose_calls(&mut self, io: &mut Io<'_>, base: u64, c: &Compose, scratches: &Scratches) -> Result<(), &'static str> {
        let device = self.device();
        let e = self.active.surfaces.get(&base).ok_or(name::IMAGE_CREATE)?;
        let (image, aspect) = (e.image, e.aspect);
        let sub = |(level, layer): (u32, u32)| vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(level).base_array_layer(layer).layer_count(1);
        let off = |(x, y): (u32, u32)| vk::Offset3D { x: x as i32, y: y as i32, z: 0 };
        let copy = |r: &Region| vk::ImageCopy::default().src_subresource(sub(r.src)).src_offset(off(r.src_offset)).dst_subresource(sub(r.dst)).dst_offset(off(r.dst_offset))
            .extent(vk::Extent3D { width: r.extent.0, height: r.extent.1, depth: 1 });
        let ready = |cmd: vk::CommandBuffer, rec: &dyn Recorder| -> Result<(), &'static str> {
            match rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(name::IMAGE_MEMORY_WRITE_NOT_APPLIED)) {
                Some(why) => Err(why),
                None => Ok(()),
            }
        };
        // The tiles of comp to single first: the colour is read from the texel the data bytes hold at the block's corner (the clear copy below writes tiles
        // of other keys only, but it must not be what a gather reads).
        if let Some((scratch, grid)) = &scratches.single {
            for step in single_steps(c.tile.0, c.tile.1, first_apart(c)) {
                let regions: Vec<vk::ImageCopy> = step_regions(&step, &c.singles, &c.origins, *grid, c.tile).iter().map(&copy).collect();
                if regions.is_empty() {
                    continue;
                }
                let (src, dst) = if step.to_scratch { (image, scratch.image) } else { (scratch.image, image) };
                io.rec.image_use(src, vk::ImageAspectFlags::COLOR, Use::TransferSrc);
                io.rec.image_use(dst, vk::ImageAspectFlags::COLOR, Use::TransferDst);
                let cmd = io.rec.cmd();
                ready(cmd, io.rec)?;
                unsafe { device.device.cmd_copy_image(cmd, src, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions) };
            }
        }
        if let Some(patch) = &scratches.patch {
            // The colours: one layer of the patch each, cleared by the device (it converts the value to the format).
            io.rec.image_use(patch.image, vk::ImageAspectFlags::COLOR, Use::TransferDst);
            let cmd = io.rec.cmd();
            ready(cmd, io.rec)?;
            for (i, (value, _)) in c.clears.iter().enumerate() {
                let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: 1, base_array_layer: i as u32, layer_count: 1 };
                unsafe { device.device.cmd_clear_color_image(cmd, patch.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, value, &[range]) };
            }
            io.rec.image_use(patch.image, vk::ImageAspectFlags::COLOR, Use::TransferSrc);
            io.rec.image_use(image, aspect, Use::TransferDst);
            let cmd = io.rec.cmd();
            ready(cmd, io.rec)?;
            let regions: Vec<vk::ImageCopy> = clear_regions(c).iter().map(&copy).collect();
            unsafe { device.device.cmd_copy_image(cmd, patch.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions) };
        }
        Ok(())
    }
}
