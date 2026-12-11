//! Saved replay only: capture each PRT image on its first recorded read, after its upload
//! and before later commands can overwrite it. Source locations are resolved descriptor
//! references, not a trace of the shader's coordinates, branches or filtered results.
use super::bindless::{self, ViewInfo};
use super::compute::At;
use super::detile::NativeLayout;
use super::file_host::Save;
use super::images::{
    format_table::{self, Block},
    sparse::SparseOffer,
};
use super::issue::barrier::VkRecorder;
use super::ring::UseEntry;
use super::savefmt::level_extent3;
use ash::vk::{self, Handle};
use rdna::format::Num;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(super) mod descriptor;
#[cfg(test)]
pub(crate) use descriptor::fiximgc_witnesses as fiximgc_descriptor_witnesses;
mod gpu;

use super::fixcompc as seal;
#[cfg(test)]
use super::issue::allwhy::what_if::wifcomp::NativePredicate;
#[cfg(test)]
pub(in crate::gpu::native_frame) use gpu::{picture_fence_sealed, picture_fence_witness};
mod label;
pub(crate) mod policy;
mod region;
mod saved;

use region::{Plan, ReadbackRegion, Rect};

#[derive(Default)]
pub(crate) struct Reads {
    pub bases: BTreeSet<u64>,
    pub resolver: bool,
}

fn resolved_image_slots(at: At, uses: &[UseEntry]) -> BTreeSet<(u32, u32)> {
    uses.iter()
        .filter(|row| {
            row.code == rdna::translate::ring::USE_IMAGE
                && row.seq == at.seq as u32
                && row.queue == at.queue
        })
        .filter_map(|row| {
            let binding = u32::try_from(row.addr).ok()?;
            let index = u32::try_from(row.extra).ok()?;
            (index != 0).then_some((binding, index))
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ImageKey {
    pub base: u64,
    pub image_base: u64,
    pub image: u64,
    pub aspect: u32,
}

pub(super) struct Facts {
    pub format: vk::Format,
    pub aspects: vk::ImageAspectFlags,
    pub size: [u32; 3],
    pub volume: bool,
    pub levels: u32,
    pub layers: u32,
    pub samples: u32,
    pub filled: (u32, u32),
    pub written_levels: BTreeSet<u32>,
    pub route: &'static str,
    pub layout: Option<NativeLayout>,
    pub residency: ResidencyMap,
    pub compressed_guest: bool,
    pub backing_ranges: Vec<(u64, u64)>,
    pub image_written: bool,
    pub write_unproven: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ReferenceTiming {
    FrameStart,
    Unproven,
    BeforeWrite,
}

impl ReferenceTiming {
    fn issue(self) -> Option<&'static str> {
        match self {
            Self::FrameStart => None,
            Self::BeforeWrite => Some(saved::STALE),
            Self::Unproven => Some(saved::TIMING_UNPROVEN),
        }
    }
}

pub(super) enum ResidencyMap {
    Dense(Vec<(u64, u64)>),
    Sparse(Vec<Region>),
    Unavailable(&'static str),
}

pub(super) struct Region {
    pub mip: u32,
    pub layer: u32,
    pub offset: [u32; 3],
    pub extent: [u32; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum SampleKind {
    Float,
    Uint,
    Sint,
}

#[derive(Clone, Copy, Debug)]
struct Format {
    block: Block,
    kind: SampleKind,
    srgb: bool,
    grey: bool,
    reference: vk::Format,
    /// Exact format of a saved packed plane, independent of the decode image's format.
    packed: vk::Format,
}

impl Format {
    /// Vulkan Copies, Table 1: "the depth aspect of VK_FORMAT_D32_SFLOAT_S8_UINT is
    /// copied using VK_FORMAT_D32_SFLOAT, and the stencil aspect using VK_FORMAT_S8_UINT".
    /// The same D16/D32/S8 values are exposed by their single-channel colour twins
    /// in Vulkan Formats. D24 guest layout has no admitted transfer in the catalog.
    fn of(format: vk::Format, aspect: vk::ImageAspectFlags) -> Result<Self, String> {
        use vk::{Format as F, ImageAspectFlags as A};
        if !format_table::aspects(format).is_some_and(|a| a.contains(aspect)) {
            return Err(format!("prt_picture_format_unserved:{format:?}/{aspect:?}"));
        }
        if aspect == A::COLOR {
            let row = format_table::color(format)
                .ok_or_else(|| format!("prt_picture_format_unserved:{format:?}"))?;
            let kind = match row.kind {
                Num::Uint => SampleKind::Uint,
                Num::Sint => SampleKind::Sint,
                _ => SampleKind::Float,
            };
            return Ok(Self {
                block: row.block,
                kind,
                srgb: row.kind == Num::Srgb,
                grey: row.channels == 1,
                reference: format,
                packed: format,
            });
        }
        let (packed, reference, kind) = match (aspect, format) {
            (A::DEPTH, F::D16_UNORM | F::D16_UNORM_S8_UINT) => {
                (F::D16_UNORM, F::R16_UNORM, SampleKind::Float)
            }
            (A::DEPTH, F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT) => {
                (F::D32_SFLOAT, F::R32_SFLOAT, SampleKind::Float)
            }
            (A::STENCIL, _) => (F::S8_UINT, F::R8_UINT, SampleKind::Uint),
            _ => return Err(format!("prt_picture_format_unserved:{format:?}/{aspect:?}")),
        };
        let bytes =
            format_table::aspect_bytes(format, aspect).ok_or("prt_picture_aspect_unserved")?;
        Ok(Self {
            block: Block {
                width: 1,
                height: 1,
                bytes,
            },
            kind,
            srgb: false,
            grey: true,
            reference,
            packed,
        })
    }
}

struct Picture {
    name: String,
    summary: String,
    reads: Vec<String>,
}

pub(crate) struct FramePictures {
    out: PathBuf,
    save: Arc<Save>,
    frame: usize,
    pictures: BTreeMap<ImageKey, Picture>,
    decoder: gpu::Decoder,
    ring_cursor: usize,
    coverage: String,
}

impl FramePictures {
    pub fn new(out: &Path, save: Arc<Save>, frame: usize) -> Result<Self, String> {
        let out = out.join(format!("prtpics-f{frame}"));
        std::fs::create_dir(&out).map_err(|e| format!("{}: {e}", out.display()))?;
        Ok(Self {
            out,
            save,
            frame,
            pictures: BTreeMap::new(),
            decoder: gpu::Decoder::default(),
            ring_cursor: 0,
            coverage: String::new(),
        })
    }

    /// Returns true only for the first use of this backing image and aspect in this frame.
    pub fn note_read(
        &mut self,
        key: ImageKey,
        at: At,
        dispatch: bool,
        tainted: bool,
        resolved: bool,
    ) -> bool {
        let ordinal = self.pictures.len();
        let picture = self.pictures.entry(key).or_insert_with(|| Picture {
            name: format!("texture-{:x}-{ordinal}", key.base),
            summary: format!("{:#x} prt_picture_facts_unserved", key.base),
            reads: Vec::new(),
        });
        let first = picture.reads.is_empty();
        let kind = if dispatch { "dispatch" } else { "draw" };
        let taint = if tainted { " tainted" } else { "" };
        let source = if resolved { " device_resolved" } else { "" };
        picture.reads.push(format!(
            "{kind} q{} #{} submit={} packet={:#x}{taint}{source}",
            at.queue, at.seq, at.submit, at.packet
        ));
        first
    }

    /// A device resolver USE_IMAGE entry names the actual binding and slot,
    /// including all successfully decoded entries of a shader-indexed table.
    /// The caller has closed rendering and waited for the ring's host barrier.
    pub fn resolved_views<P: policy::Policy, F: crate::gpu::native_frame::issue::allwhy::writer_log::WriterFence>(&mut self, at: At, rec: &mut VkRecorder<P, F>) -> Vec<ViewInfo> {
        let Some(ring) = rec.picture_descriptors() else {
            self.coverage_issue(at, super::resolve::refusal::NO_RING);
            return Vec::new();
        };
        let (uses, overflow) = ring.uses_after_fence(&mut self.ring_cursor);
        if overflow {
            self.coverage_issue(at, "prt_picture_descriptor_ring_overflow");
        }
        let table = bindless::existing();
        resolved_image_slots(at, uses).into_iter().filter_map(|(binding, index)| {
            let view = table.as_ref().and_then(|t| t.slot_view(binding, index));
            if view.is_none() {
                self.coverage_issue(at, &format!("prt_picture_descriptor_slot_unavailable binding={binding} index={index}"));
            }
            view
        }).collect()
    }

    pub(super) fn setup_issue(&mut self, reason: &str) {
        let _ = writeln!(self.coverage, "descriptor output: {reason}");
    }

    pub fn coverage_issue(&mut self, at: At, reason: &str) {
        let _ = writeln!(
            self.coverage,
            "q{} #{} submit={} packet={:#x} {reason}",
            at.queue, at.seq, at.submit, at.packet
        );
    }

    pub(super) fn capture<P: policy::Policy, Q: seal::TracePolicy, F: crate::gpu::native_frame::issue::allwhy::writer_log::WriterFence>(
        &mut self,
        key: ImageKey,
        facts: Facts,
        timing: ReferenceTiming,
        rec: &mut VkRecorder<P, F>,
        trace: &mut seal::Trace<'_, Q>,
        observe_fence: impl FnMut(Result<(), &'static str>),
    ) {
        let picture = self.pictures.get_mut(&key).expect("noted PRT read");
        let folder = self.out.join(&picture.name);
        let [w, h, d] = facts.size;
        let aspect = vk::ImageAspectFlags::from_raw(key.aspect);
        let outcome = std::fs::create_dir(&folder)
            .map_err(|e| e.to_string())
            .and_then(|()| {
                render(
                    &folder,
                    &self.save,
                    self.frame,
                    key,
                    &facts,
                    timing,
                    &mut self.decoder,
                    rec,
                    trace,
                    observe_fence,
                )
            });
        let info = outcome
            .unwrap_or_else(|e| format!("prt_picture_incomplete={e}"))
            .replace(['\r', '\n', '\t'], " ");
        picture.summary = format!(
            "{:#x} {:?}/{aspect:?} {w}x{h}x{d} layers={} mips={} samples={} route={} frame={} reference_timing={} {info}",
            key.base,
            facts.format,
            facts.layers,
            facts.levels,
            facts.samples,
            facts.route,
            self.frame,
            timing.issue().unwrap_or("frame_start"),
        );
    }

    pub fn finish(self) -> Result<String, String> {
        let mut index = String::from("texture\tsummary\n");
        for picture in self.pictures.values() {
            let folder = self.out.join(&picture.name);
            if !folder.is_dir() {
                std::fs::create_dir(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
            }
            let _ = writeln!(
                index,
                "{}\t{} references={} first={}",
                picture.name,
                picture.summary,
                picture.reads.len(),
                picture.reads[0]
            );
            write(
                &folder.join("commands.txt"),
                format!("{}\n", picture.reads.join("\n")),
            )?;
        }
        write(&self.out.join("textures.tsv"), index)?;
        if !self.coverage.is_empty() {
            write(&self.out.join("descriptor-coverage.txt"), self.coverage)?;
        }
        Ok(format!(
            "{} images in {}",
            self.pictures.len(),
            self.out.display()
        ))
    }
}

fn write(path: &Path, bytes: impl AsRef<[u8]>) -> Result<(), String> {
    std::fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Mapped,
    Unmapped,
    Mixed,
    Unknown,
}

impl State {
    fn name(self) -> &'static str {
        match self {
            Self::Mapped => "resident",
            Self::Unmapped => "nonresident",
            Self::Mixed => "partly_mapped_block",
            Self::Unknown => "residency_unproven",
        }
    }
}

fn classify(spans: &[(u64, u64)], start: u64, len: u64) -> State {
    let end = start + len;
    let first = spans.partition_point(|s| s.1 <= start);
    let covered: u64 = spans[first..]
        .iter()
        .take_while(|s| s.0 < end)
        .map(|s| s.1.min(end) - s.0.max(start))
        .sum();
    if covered == 0 {
        State::Mapped
    } else if covered == len {
        State::Unmapped
    } else {
        State::Mixed
    }
}

fn address(
    layout: &NativeLayout,
    base: u64,
    mip: u32,
    slice: u32,
    sample: u32,
    x: u32,
    y: u32,
) -> u64 {
    let mip = mip as usize;
    let offset = if let Some(msaa) = &layout.msaa {
        msaa.offset(slice, x, y, sample)
    } else if layout.thick.is_some() {
        layout.offset_3d_mip(mip, x, y, slice)
    } else {
        layout.offset(mip, slice, x, y)
    };
    base + offset
}

struct SliceMask {
    whole: State,
    partial: Vec<State>,
    cols: u32,
}

impl SliceMask {
    fn at(&self, x: u32, y: u32) -> State {
        if self.partial.is_empty() {
            self.whole
        } else {
            self.partial[(y * self.cols + x) as usize]
        }
    }

    fn of(
        facts: &Facts,
        base: u64,
        block: Block,
        mip: u32,
        slice: u32,
        sample: u32,
        full: [u32; 2],
        rect: Rect,
    ) -> Self {
        let [w, h] = rect.size;
        let [left, top] = [rect.origin[0] / block.width, rect.origin[1] / block.height];
        let (cols, rows) = (w.div_ceil(block.width), h.div_ceil(block.height));
        let uniform = |whole| Self {
            whole,
            partial: Vec::new(),
            cols,
        };
        match &facts.residency {
            ResidencyMap::Dense(spans) => {
                let Some(layout) = &facts.layout else {
                    return uniform(State::Unknown);
                };
                if layout.msaa.as_ref().map_or(1, |ms| ms.frags) != facts.samples {
                    return uniform(State::Unknown);
                }
                let interval = if facts.volume {
                    Some((base, layout.slice_size))
                } else {
                    layout
                        .level_bytes(mip)
                        .map(|(at, n)| (base + u64::from(slice) * layout.slice_size + at, n))
                };
                if let Some((start, len)) = interval {
                    let whole = classify(spans, start, len);
                    if whole != State::Mixed {
                        return uniform(whole);
                    }
                }
                let mut partial = Vec::with_capacity((cols * rows) as usize);
                for y in 0..rows {
                    for x in 0..cols {
                        let at = address(layout, base, mip, slice, sample, left + x, top + y);
                        partial.push(classify(spans, at, u64::from(block.bytes)));
                    }
                }
                Self {
                    whole: State::Mixed,
                    partial,
                    cols,
                }
            }
            ResidencyMap::Sparse(regions) => {
                let (layer, z) = if facts.volume { (0, slice) } else { (slice, 0) };
                let mut partial = Vec::new();
                for r in regions.iter().filter(|r| {
                    r.mip == mip
                        && r.layer == layer
                        && (r.offset[2]..r.offset[2] + r.extent[2]).contains(&z)
                }) {
                    if r.offset[..2] == [0, 0] && r.extent[..2] == full {
                        return uniform(State::Mapped);
                    }
                    let [x, y, _] = r.offset;
                    let [rw, rh, _] = r.extent;
                    let x0 = (x / block.width).max(left);
                    let x1 = (x + rw).div_ceil(block.width).min(left + cols);
                    let y0 = (y / block.height).max(top);
                    let y1 = (y + rh).div_ceil(block.height).min(top + rows);
                    if x0 >= x1 || y0 >= y1 {
                        continue;
                    }
                    if partial.is_empty() {
                        partial.resize((cols * rows) as usize, State::Unmapped);
                    }
                    for row in y0 - top..y1 - top {
                        let lo = (row * cols + x0 - left) as usize;
                        let hi = (row * cols + x1 - left) as usize;
                        partial[lo..hi].fill(State::Mapped);
                    }
                }
                Self {
                    whole: State::Unmapped,
                    partial,
                    cols,
                }
            }
            ResidencyMap::Unavailable(_) => uniform(State::Unknown),
        }
    }
}

#[derive(Default)]
struct Counts {
    resident: u64,
    nonresident: u64,
    mixed: u64,
    unknown: u64,
    native_black: u64,
    reference_black: u64,
    reference_other: u64,
    reference_missing: u64,
    reference_stale: u64,
    reference_timing_unproven: u64,
    old_other_native_black: u64,
}

impl Counts {
    fn add(
        &mut self,
        region: State,
        native: [f32; 4],
        old: Option<[f32; 4]>,
        timing: ReferenceTiming,
    ) {
        match region {
            State::Mapped => self.resident += 1,
            State::Unknown => self.unknown += 1,
            State::Mixed => self.mixed += 1,
            State::Unmapped => {
                self.nonresident += 1;
                let black = [0.0, 0.0, 0.0, 1.0];
                let is_black = native == black;
                self.native_black += u64::from(is_black);
                match old {
                    Some(_) if timing == ReferenceTiming::BeforeWrite => self.reference_stale += 1,
                    Some(_) if timing == ReferenceTiming::Unproven => {
                        self.reference_timing_unproven += 1
                    }
                    Some(p) if p == black => self.reference_black += 1,
                    Some(_) => {
                        self.reference_other += 1;
                        self.old_other_native_black += u64::from(is_black);
                    }
                    None => self.reference_missing += 1,
                }
            }
        }
    }

    fn text(&self) -> String {
        format!(
            "resident={} nonresident={} partial={} unknown={} native_opaque_black={} old_opaque_black={} old_other={} old_missing={} old_stale={} old_timing_unproven={} native_black_old_other={}",
            self.resident,
            self.nonresident,
            self.mixed,
            self.unknown,
            self.native_black,
            self.reference_black,
            self.reference_other,
            self.reference_missing,
            self.reference_stale,
            self.reference_timing_unproven,
            self.old_other_native_black
        )
    }
}

fn preview(pixel: [f32; 4], format: Format) -> [u8; 4] {
    let [r, g, b, a] = pixel;
    let display = |f: f32| -> u8 {
        if format.kind != SampleKind::Float {
            return f.clamp(0.0, 255.0) as u8;
        }
        let f = f.clamp(0.0, 1.0);
        // Vulkan Formats, sRGB formats: "The sRGB transfer function is applied to
        // the R, G, and B components. The A component is not subject to sRGB conversion."
        let f = if !format.srgb {
            f
        } else if f <= 0.003_130_8 {
            12.92 * f
        } else {
            1.055 * f.powf(1.0 / 2.4) - 0.055
        };
        (f * 255.0).round() as u8
    };
    let [r, g, b] = if format.grey { [r; 3] } else { [r, g, b] };
    [
        display(r),
        display(g),
        display(b),
        (a.clamp(0.0, 1.0) * 255.0).round() as u8,
    ]
}

struct Sheet {
    tile: [u32; 2],
    dims: [u32; 2],
    columns: u32,
    rgba: Vec<u8>,
}

impl Sheet {
    fn new(w: u32, h: u32, slices: u32) -> Self {
        let limit = if slices == 1 {
            1024
        } else {
            // Bound a sheet to about four million preview pixels, including long arrays.
            ((4_194_304 / slices).isqrt()).clamp(1, 128)
        };
        let step = w.max(h).div_ceil(limit).max(1);
        let tile = [w.div_ceil(step), h.div_ceil(step)];
        let columns = slices.min(16);
        let dims = [columns * tile[0], slices.div_ceil(columns) * tile[1]];
        Self {
            tile,
            dims,
            columns,
            rgba: vec![0; (dims[0] * dims[1] * 4) as usize],
        }
    }

    fn fill_region(
        &mut self,
        slice: u32,
        full: [u32; 2],
        rect: Rect,
        pixel: impl Fn(u32, u32) -> [u8; 4],
    ) {
        let [w, h] = full;
        let [tw, th] = self.tile;
        let [ox, oy] = [slice % self.columns * tw, slice / self.columns * th];
        let [left, top] = rect.origin;
        let [rw, rh] = rect.size;
        // Invert the preview's nearest-texel index to find the exact PNG
        // destination for this region, even when subsampling crosses a seam.
        let preview_at = |texel: u32, extent: u32, tile: u32| {
            (u64::from(texel) * u64::from(tile)).div_ceil(u64::from(extent)) as u32
        };
        for y in preview_at(top, h, th)..preview_at(top + rh, h, th) {
            for x in preview_at(left, w, tw)..preview_at(left + rw, w, tw) {
                let dst = ((oy + y) * self.dims[0] + ox + x) as usize * 4;
                self.rgba[dst..dst + 4]
                    .copy_from_slice(&pixel(x * w / tw - left, y * h / th - top));
            }
        }
    }
}

fn missing(x: u32, y: u32) -> [u8; 4] {
    // A visibly unavailable reference, independent of the captured native pixels.
    if (x / 8 + y / 8) % 2 == 0 {
        [132, 64, 106, 255]
    } else {
        [65, 51, 62, 255]
    }
}

fn side_by_side(w: u32, h: u32, native: &[u8], old: &[u8]) -> Result<Vec<u8>, &'static str> {
    let stride = (w as usize)
        .checked_mul(4)
        .ok_or("prt_picture_preview_size")?;
    let bytes = stride
        .checked_mul(h as usize)
        .ok_or("prt_picture_preview_size")?;
    if bytes == 0 || native.len() != bytes || old.len() != bytes {
        return Err("prt_picture_preview_size");
    }
    let mut output = Vec::with_capacity(bytes.checked_mul(2).ok_or("prt_picture_preview_size")?);
    for (a, b) in native.chunks_exact(stride).zip(old.chunks_exact(stride)) {
        output.extend_from_slice(a);
        output.extend_from_slice(b);
    }
    Ok(output)
}

const NONRESIDENT_UNPROVEN: &str = "prt_picture_nonresident_value_unproven";

fn readback_route(
    residency: &ResidencyMap,
    route: &'static str,
    offer: SparseOffer,
) -> Result<&'static str, &'static str> {
    // Vulkan Sparse Resources, Accessing Unbound Regions: without
    // residencyNonResidentStrict, "reads will return poison." A dense fallback
    // has ordinary bound memory, and its engine fallback name stays visible.
    match residency {
        ResidencyMap::Sparse(_) if !offer.strict => Err(NONRESIDENT_UNPROVEN),
        _ => Ok(route),
    }
}

fn render<P: policy::Policy, Q: seal::TracePolicy, F: crate::gpu::native_frame::issue::allwhy::writer_log::WriterFence>(
    folder: &Path,
    save: &Save,
    frame: usize,
    key: ImageKey,
    facts: &Facts,
    timing: ReferenceTiming,
    decoder: &mut gpu::Decoder,
    rec: &mut VkRecorder<P, F>,
    trace: &mut seal::Trace<'_, Q>,
    mut observe_fence: impl FnMut(Result<(), &'static str>),
) -> Result<String, String> {
    let aspect = vk::ImageAspectFlags::from_raw(key.aspect);
    let format = Format::of(facts.format, aspect)?;
    if !matches!(facts.samples, 1 | 2 | 4 | 8 | 16 | 32 | 64)
        || (facts.samples > 1 && (facts.volume || facts.levels != 1))
    {
        return Err("prt_picture_sample_shape_unproven".into());
    }
    let c = crate::gpu::vk::ctx();
    let route = readback_route(&facts.residency, facts.route, c.sparse)?;
    let mut old = saved::Reference::new(save, frame, key, facts, format);
    let (limits, max_allocation, reference_issue) = gpu::limits(format.reference);
    let mut regions_file =
        String::from("# Coordinates in texels, exclusive end. Whole slices use x=0 y=0.\n");
    let mut levels_file = String::from(
        "mip\twidth\theight\tslices\tcolumns\ttile_width\ttile_height\tsamples\treference\n",
    );
    let mut totals = Counts::default();
    let mut unserved = BTreeSet::new();
    if let Some(reason) = timing.issue() {
        unserved.insert(reason.to_string());
    }
    if let ResidencyMap::Unavailable(reason) = facts.residency {
        unserved.insert(reason.to_string());
    }
    for mip in 0..facts.levels {
        let (w, h, d) = level_extent3(facts.size[0], facts.size[1], mip, facts.size[2]);
        let slices = if facts.volume { d } else { facts.layers };
        if !(facts.filled.0..=facts.filled.1).contains(&mip) && !facts.written_levels.contains(&mip)
        {
            let _ = writeln!(regions_file, "mip={mip} prt_picture_mip_not_uploaded");
            unserved.insert("prt_picture_mip_not_uploaded".to_string());
            continue;
        }
        let full = [w, h];
        let block = format.block;
        let Some(plan) = Plan::new(full, block, limits) else {
            let _ = writeln!(regions_file, "mip={mip} prt_picture_device_readback_limit");
            unserved.insert("prt_picture_device_readback_limit".to_string());
            continue;
        };
        let mut native_sheet = Sheet::new(w, h, slices * facts.samples);
        let mut old_sheet = Sheet::new(w, h, slices * facts.samples);
        let mut missing_bytes = reference_issue.is_some();
        if let Some(reason) = &reference_issue {
            unserved.insert(reason.clone());
        }
        let location = if facts.volume { "z" } else { "layer" };
        let mut planned = plan.regions().flat_map(|rect| {
            plan.plane_batches(slices, facts.samples)
                .map(move |(first_plane, planes)| ReadbackRegion {
                    rect,
                    first_plane,
                    planes,
                })
        });
        let mut pending = Vec::new();
        while let Some(region) = pending.pop().or_else(|| planned.next()) {
            let ReadbackRegion {
                rect,
                first_plane,
                planes,
            } = region;
            let [left, top] = rect.origin;
            let [rw, rh] = rect.size;
            let plane_pixels = rw as usize * rh as usize;
            let mut reference = old.read(mip, first_plane, planes, full, rect);
            if let Some(issue) = reference.issue.take() {
                unserved.insert(issue);
            }
            let source = gpu::Source {
                image: vk::Image::from_raw(key.image),
                format: facts.format,
                aspects: facts.aspects,
                aspect,
                volume: facts.volume,
                mip,
                first: first_plane / facts.samples,
                samples: facts.samples,
            };
            let raw = reference.bytes().filter(|_| reference_issue.is_none());
            let mut read = |raw| {
                decoder.read_with_fence_evaluated(
                    rec,
                    source,
                    format,
                    rect,
                    planes,
                    first_plane % facts.samples,
                    raw,
                    max_allocation,
                    trace,
                    &mut observe_fence,
                )
            };
            let decoded = match read(raw) {
                Ok(decoded) => decoded,
                Err(gpu::ReadError::AllocationLimit(role)) => {
                    if let Some([first, second]) = region.split(block) {
                        pending.extend([second, first]);
                        continue;
                    }
                    if role == gpu::Allocation::Native {
                        return Err(role.limit_reason().into());
                    }
                    let mut decoded = read(None).map_err(gpu::ReadError::reason)?;
                    decoded.reference_issue = Some(format!(
                        "prt_picture_saved_decode_unavailable:{}",
                        role.limit_reason()
                    ));
                    decoded
                }
                Err(error) => return Err(error.reason()),
            };
            missing_bytes |= reference.missing();
            if let Some(reason) = decoded.reference_issue {
                missing_bytes = true;
                unserved.insert(reason);
            }
            for slot in 0..planes {
                let plane = first_plane + slot;
                let (slice, sample) = (plane / facts.samples, plane % facts.samples);
                let lo = slot as usize * plane_pixels;
                let native = &decoded.native[lo..lo + plane_pixels];
                let old_pixels = decoded
                    .reference
                    .as_ref()
                    .map(|old| &old[lo..lo + plane_pixels]);
                let index = |x: u32, y: u32| y as usize * rw as usize + x as usize;
                let get_old = |x: u32, y: u32| {
                    old_pixels
                        .filter(|_| reference.known(slot, x, y))
                        .map(|v| v[index(x, y)])
                };
                let mask = SliceMask::of(facts, key.base, block, mip, slice, sample, full, rect);
                let uniform = mask.partial.is_empty();
                let mut region_counts = Counts::default();
                for y in 0..rh {
                    let mut x = 0;
                    while x < rw {
                        let state = mask.at(x / block.width, y / block.height);
                        let start = x;
                        let mut counts = Counts::default();
                        while x < rw && mask.at(x / block.width, y / block.height) == state {
                            let pixel = native[index(x, y)];
                            let old = if state == State::Unmapped {
                                get_old(x, y)
                            } else {
                                None
                            };
                            if uniform {
                                region_counts.add(state, pixel, old, timing);
                            } else {
                                counts.add(state, pixel, old, timing);
                            }
                            totals.add(state, pixel, old, timing);
                            x += 1;
                        }
                        if !uniform {
                            let (gx, gy) = (left + start, top + y);
                            let _ = writeln!(
                                regions_file,
                                "mip={mip} {location}={slice} sample={sample} x={gx} y={gy} width={} height=1 {} {}",
                                x - start,
                                state.name(),
                                counts.text()
                            );
                        }
                    }
                }
                if uniform {
                    let _ = writeln!(
                        regions_file,
                        "mip={mip} {location}={slice} sample={sample} x={left} y={top} width={rw} height={rh} {} {}",
                        mask.whole.name(),
                        region_counts.text()
                    );
                }
                native_sheet.fill_region(plane, full, rect, |x, y| {
                    preview(native[index(x, y)], format)
                });
                old_sheet.fill_region(plane, full, rect, |x, y| {
                    get_old(x, y).map_or_else(|| missing(left + x, top + y), |p| preview(p, format))
                });
            }
        }
        let notes = label::ReferenceNotes {
            timing,
            missing: missing_bytes,
        };
        if missing_bytes {
            unserved.insert(saved::MISSING.to_string());
        }
        label::mark(&mut native_sheet, &mut old_sheet, notes);
        let [pw, ph] = native_sheet.dims;
        let png = crate::gpu::png::encode;
        write(
            &folder.join(format!("mip-{mip}-native.png")),
            png(pw, ph, &native_sheet.rgba),
        )?;
        write(
            &folder.join(format!("mip-{mip}-old.png")),
            png(pw, ph, &old_sheet.rgba),
        )?;
        let pair = side_by_side(pw, ph, &native_sheet.rgba, &old_sheet.rgba)?;
        write(
            &folder.join(format!("mip-{mip}-side.png")),
            png(pw * 2, ph, &pair),
        )?;
        let _ = writeln!(
            levels_file,
            "{mip}\t{w}\t{h}\t{slices}\t{}\t{}\t{}\t{}\t{}",
            native_sheet.columns,
            native_sheet.tile[0],
            native_sheet.tile[1],
            facts.samples,
            notes.text()
        );
    }
    write(&folder.join("mips.tsv"), levels_file)?;
    write(&folder.join("regions.txt"), regions_file)?;
    let unserved = unserved.into_iter().collect::<Vec<_>>().join(",");
    Ok(format!(
        "readback_route={route} old_source={} {} unavailable={}",
        old.description(),
        totals.text(),
        if unserved.is_empty() {
            "none"
        } else {
            &unserved
        }
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolver_image_entries_are_deduplicated_by_array_and_slot_for_this_command() {
        let at = At {
            queue: 2,
            seq: 15,
            submit: 5,
            packet: 0x4000,
        };
        let row = |queue, seq, code, addr, extra| UseEntry {
            queue,
            seq,
            code,
            addr,
            extra,
        };
        let image = rdna::translate::ring::USE_IMAGE;
        let rows = [
            row(2, 15, image, 44, 3),
            row(2, 15, image, 44, 9),
            row(2, 15, image, 45, 3),
            row(2, 15, image, 44, 3),
            row(2, 15, image, 44, 0),
            row(2, 14, image, 44, 4),
            row(1, 15, image, 44, 5),
            row(2, 15, rdna::translate::ring::USE_BUFFER, 44, 6),
        ];
        assert_eq!(
            resolved_image_slots(at, &rows),
            [(44, 3), (44, 9), (45, 3)].into()
        );
        assert!(resolved_image_slots(At { seq: 16, ..at }, &rows).is_empty());
    }

    #[test]
    fn fabricated_sparse_offers_stop_undefined_hole_reads_and_keep_the_dense_fallback_name() {
        use super::super::images::{name, sparse::offer::ImageKind};
        let strict = SparseOffer {
            binding: true,
            queue_family: Some(3),
            strict: true,
            image2d: true,
            image3d: true,
            samples2: true,
            samples4: true,
            samples8: true,
            samples16: true,
            ..Default::default()
        };
        let loose = SparseOffer {
            strict: false,
            ..strict
        };
        let sparse = ResidencyMap::Sparse(vec![]);
        let dense = ResidencyMap::Dense(vec![(0x100, 0x200)]);
        assert_eq!(readback_route(&sparse, "sparse", strict), Ok("sparse"));
        assert_eq!(
            readback_route(&sparse, "sparse", loose),
            Err(NONRESIDENT_UNPROVEN)
        );
        for kind in [
            ImageKind::Image2D,
            ImageKind::Image3D,
            ImageKind::Msaa(2),
            ImageKind::Msaa(4),
            ImageKind::Msaa(8),
            ImageKind::Msaa(16),
        ] {
            assert_eq!(strict.fallback(kind), None);
            let route = loose.fallback(kind).unwrap();
            assert_eq!(route, name::PRT_DEVICE_NOT_STRICT);
            assert_eq!(readback_route(&dense, route, loose), Ok(route));
        }
        for (report, why) in [
            (
                SparseOffer {
                    queue_family: None,
                    ..strict
                },
                name::PRT_SPARSE_NO_QUEUE,
            ),
            (
                SparseOffer {
                    binding: false,
                    ..strict
                },
                name::PRT_SPARSE_UNSUPPORTED,
            ),
        ] {
            assert_eq!(report.fallback(ImageKind::Image2D), Some(why));
            assert_eq!(readback_route(&dense, why, report), Ok(why));
        }
    }

    #[test]
    fn multisample_batches_keep_every_sample_in_its_own_layer() {
        let limits = region::Limits {
            buffer: 64 * 1024,
            storage: 64 * 1024,
            dimension: 64,
            groups: [8, 8, 63],
            reference: None,
        };
        let block = Block {
            width: 1,
            height: 1,
            bytes: 4,
        };
        let plan = Plan::new([8, 8], block, limits).unwrap();
        assert_eq!(
            plan.plane_batches(65, 1).collect::<Vec<_>>(),
            [(0, 63), (63, 2)]
        );
        for samples in [2, 4, 8, 16, 32, 64] {
            let mut seen = Vec::new();
            for (first, count) in plan.plane_batches(3, samples) {
                assert_eq!(first / samples, (first + count - 1) / samples);
                assert!(count <= 63);
                seen.extend(first..first + count);
            }
            assert_eq!(seen, (0..3 * samples).collect::<Vec<_>>());
        }
        assert_eq!(
            plan.plane_batches(1, 64).collect::<Vec<_>>(),
            [(0, 63), (63, 1)]
        );
    }

    #[test]
    fn tiled_preview_matches_whole_preview_across_downsample_seams() {
        let full = [157, 139];
        let color = |x: u32, y: u32| [x as u8, y as u8, (x + y) as u8, 255];
        let mut whole = Sheet::new(full[0], full[1], 2);
        let mut tiled = Sheet::new(full[0], full[1], 2);
        let pixel = Block {
            width: 1,
            height: 1,
            bytes: 4,
        };
        let limits = region::Limits {
            buffer: 16 * 11 * 7,
            storage: 16 * 11 * 7,
            dimension: 11,
            groups: [8, 8, 1],
            reference: None,
        };
        let plan = Plan::new(full, pixel, limits).unwrap();
        whole.fill_region(
            1,
            full,
            Rect {
                origin: [0, 0],
                size: full,
            },
            color,
        );
        for rect in plan.regions() {
            tiled.fill_region(1, full, rect, |x, y| {
                color(rect.origin[0] + x, rect.origin[1] + y)
            });
        }
        assert_eq!(whole.rgba, tiled.rgba);
    }

    #[test]
    fn reference_status_is_visible_in_the_png_and_stale_bytes_do_not_count_as_a_match() {
        use ReferenceTiming::{BeforeWrite, FrameStart, Unproven};
        for (timing, missing, expected) in [
            (FrameStart, false, "available"),
            (BeforeWrite, false, "Saved before frame write"),
            (FrameStart, true, "Saved bytes missing"),
            (
                BeforeWrite,
                true,
                "Saved before frame write. Saved bytes missing",
            ),
            (Unproven, false, "Saved timing unproven"),
            (Unproven, true, "Saved timing unproven. Saved bytes missing"),
        ] {
            let mut native = Sheet::new(1, 1, 1);
            let mut old = Sheet::new(1, 1, 1);
            native.rgba.copy_from_slice(&[1, 2, 3, 255]);
            old.rgba.copy_from_slice(&[4, 5, 6, 255]);
            let notes = label::ReferenceNotes { timing, missing };
            assert_eq!(notes.text(), expected);
            label::mark(&mut native, &mut old, notes);
            assert_eq!(native.dims, old.dims);
            if timing != FrameStart || missing {
                assert_eq!(
                    native.dims[1],
                    5 + 15 * (u32::from(timing != FrameStart) + u32::from(missing))
                );
                assert!(old.rgba.chunks_exact(4).any(|p| p == [255; 4]));
                assert!(!native.rgba.chunks_exact(4).any(|p| p == [255; 4]));
            } else {
                assert_eq!(native.dims, [1, 1]);
            }
            let start = ((old.dims[1] - 1) * old.dims[0] * 4) as usize;
            assert_eq!(&old.rgba[start..start + 4], &[4, 5, 6, 255]);
            assert_eq!(&native.rgba[start..start + 4], &[1, 2, 3, 255]);
        }
        let mut counts = Counts::default();
        let black = [0.0, 0.0, 0.0, 1.0];
        counts.add(State::Unmapped, black, Some(black), BeforeWrite);
        counts.add(State::Unmapped, black, Some(black), FrameStart);
        counts.add(State::Unmapped, black, Some(black), Unproven);
        counts.add(State::Unmapped, black, None, BeforeWrite);
        assert_eq!(
            (
                counts.native_black,
                counts.reference_black,
                counts.reference_stale,
                counts.reference_timing_unproven,
                counts.reference_missing
            ),
            (4, 1, 1, 1, 1)
        );
    }

    #[test]
    fn catalog_decodes_color_numbers_blocks_and_known_depth_planes() {
        use vk::{Format as F, ImageAspectFlags as A};
        for raw in 0..=F::BC7_SRGB_BLOCK.as_raw() {
            let vk_format = F::from_raw(raw);
            let Some(catalog) = format_table::color(vk_format) else {
                continue;
            };
            let decoded = Format::of(vk_format, A::COLOR).unwrap();
            assert_eq!(decoded.packed, vk_format);
            assert_eq!(decoded.reference, vk_format);
            assert_eq!(decoded.block, catalog.block);
            assert_eq!(decoded.srgb, catalog.kind == Num::Srgb);
            assert_eq!(decoded.grey, catalog.channels == 1);
            match catalog.kind {
                Num::Uint => assert_eq!(decoded.kind, SampleKind::Uint),
                Num::Sint => assert_eq!(decoded.kind, SampleKind::Sint),
                _ => assert_eq!(decoded.kind, SampleKind::Float),
            }
        }
        for (home, aspect, packed, reference, bytes) in [
            (F::D16_UNORM, A::DEPTH, F::D16_UNORM, F::R16_UNORM, 2),
            (
                F::D16_UNORM_S8_UINT,
                A::DEPTH,
                F::D16_UNORM,
                F::R16_UNORM,
                2,
            ),
            (F::D32_SFLOAT, A::DEPTH, F::D32_SFLOAT, F::R32_SFLOAT, 4),
            (
                F::D32_SFLOAT_S8_UINT,
                A::DEPTH,
                F::D32_SFLOAT,
                F::R32_SFLOAT,
                4,
            ),
            (F::D24_UNORM_S8_UINT, A::STENCIL, F::S8_UINT, F::R8_UINT, 1),
            (F::D32_SFLOAT_S8_UINT, A::STENCIL, F::S8_UINT, F::R8_UINT, 1),
            (F::S8_UINT, A::STENCIL, F::S8_UINT, F::R8_UINT, 1),
        ] {
            let decoded = Format::of(home, aspect).unwrap();
            assert_eq!(
                (decoded.packed, decoded.reference, decoded.block.bytes),
                (packed, reference, bytes)
            );
        }
        assert!(Format::of(F::D24_UNORM_S8_UINT, A::DEPTH).is_err());
        assert!(Format::of(F::UNDEFINED, A::COLOR).is_err());
        assert!(Format::of(F::R8_UNORM, A::STENCIL).is_err());
    }

    #[test]
    fn side_by_side_png_preserves_both_rows_and_alpha() {
        let native = [0, 0, 0, 255, 2, 3, 4, 0];
        let old = [8, 7, 6, 5, 2, 3, 4, 0];
        let rgba = side_by_side(1, 2, &native, &old).unwrap();
        assert_eq!(rgba, [0, 0, 0, 255, 8, 7, 6, 5, 2, 3, 4, 0, 2, 3, 4, 0]);
        let png = crate::gpu::png::encode(2, 2, &rgba);
        let decoded = super::super::replay_cli::decode_png(&png).unwrap();
        assert_eq!((decoded.width, decoded.height), (2, 2));
        assert_eq!(decoded.rgba, rgba);
        assert_eq!(
            side_by_side(2, 1, &native, &native).unwrap(),
            native.repeat(2)
        );
        assert_eq!(
            side_by_side(0, 1, &[], &[]),
            Err("prt_picture_preview_size")
        );
        assert_eq!(
            side_by_side(1, 2, &native, &old[..4]),
            Err("prt_picture_preview_size")
        );
    }
}
