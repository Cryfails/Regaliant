//! Saved replay only: capture each PRT image on its first recorded read, after its upload
//! and before later commands can overwrite it. Source locations are resolved descriptor
//! references, not a trace of the shader's coordinates, branches or filtered results.
use super::compute::At;
use super::detile::NativeLayout;
use super::file_host::Save;
use super::images::format_table::{self, Block};
use super::issue::barrier::VkRecorder;
use super::savefmt::level_extent3;
use ash::vk::{self, Handle};
use rdna::format::Num;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

mod gpu;
mod saved;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct ImageKey {
    pub base: u64,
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
    pub route: &'static str,
    pub layout: Option<NativeLayout>,
    pub residency: ResidencyMap,
    pub compressed_guest: bool,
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

pub(super) struct FramePictures {
    out: PathBuf,
    save: Arc<Save>,
    frame: usize,
    pictures: BTreeMap<ImageKey, Picture>,
    decoder: gpu::Decoder,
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
        })
    }

    /// Returns true only for the first use of this backing image and aspect in this frame.
    pub fn note_read(&mut self, key: ImageKey, at: At, dispatch: bool, tainted: bool) -> bool {
        let ordinal = self.pictures.len();
        let picture = self.pictures.entry(key).or_insert_with(|| Picture {
            name: format!("texture-{:x}-{ordinal}", key.base),
            summary: format!("{:#x} prt_picture_facts_unserved", key.base),
            reads: Vec::new(),
        });
        let first = picture.reads.is_empty();
        let kind = if dispatch { "dispatch" } else { "draw" };
        let taint = if tainted { " tainted" } else { "" };
        picture.reads.push(format!(
            "{kind} q{} #{} submit={} packet={:#x}{taint}",
            at.queue, at.seq, at.submit, at.packet
        ));
        first
    }

    pub fn capture(&mut self, key: ImageKey, facts: Facts, rec: &mut VkRecorder) {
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
                    &mut self.decoder,
                    rec,
                )
            });
        let info = outcome.unwrap_or_else(|e| {
            format!(
                "prt_picture_incomplete={}",
                e.replace(['\r', '\n', '\t'], " ")
            )
        });
        picture.summary = format!(
            "{:#x} {:?}/{aspect:?} {w}x{h}x{d} layers={} mips={} samples={} route={} frame={} {info}",
            key.base,
            facts.format,
            facts.layers,
            facts.levels,
            facts.samples,
            facts.route,
            self.frame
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

fn address(layout: &NativeLayout, base: u64, mip: u32, slice: u32, x: u32, y: u32) -> u64 {
    let mip = mip as usize;
    let offset = if layout.thick.is_some() {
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

    fn of(facts: &Facts, base: u64, block: Block, mip: u32, slice: u32, size: [u32; 2]) -> Self {
        let [w, h] = size;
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
                        let at = address(layout, base, mip, slice, x, y);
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
                    if r.offset[..2] == [0, 0] && r.extent[..2] == size {
                        return uniform(State::Mapped);
                    }
                    if partial.is_empty() {
                        partial.resize((cols * rows) as usize, State::Unmapped);
                    }
                    let [x, y, _] = r.offset;
                    let [rw, rh, _] = r.extent;
                    for row in y / block.height..(y + rh).div_ceil(block.height) {
                        let lo = (row * cols + x / block.width) as usize;
                        let hi = (row * cols + (x + rw).div_ceil(block.width)) as usize;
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
    old_other_native_black: u64,
}

impl Counts {
    fn add(&mut self, region: State, native: [f32; 4], old: Option<[f32; 4]>) {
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
            "resident={} nonresident={} partial={} unknown={} native_opaque_black={} old_opaque_black={} old_other={} old_missing={} native_black_old_other={}",
            self.resident,
            self.nonresident,
            self.mixed,
            self.unknown,
            self.native_black,
            self.reference_black,
            self.reference_other,
            self.reference_missing,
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

    fn fill(&mut self, slice: u32, w: u32, h: u32, pixel: impl Fn(u32, u32) -> [u8; 4]) {
        let [tw, th] = self.tile;
        let [ox, oy] = [slice % self.columns * tw, slice / self.columns * th];
        for y in 0..th {
            for x in 0..tw {
                let dst = ((oy + y) * self.dims[0] + ox + x) as usize * 4;
                self.rgba[dst..dst + 4].copy_from_slice(&pixel(x * w / tw, y * h / th));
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

fn render(
    folder: &Path,
    save: &Save,
    frame: usize,
    key: ImageKey,
    facts: &Facts,
    decoder: &mut gpu::Decoder,
    rec: &mut VkRecorder,
) -> Result<String, String> {
    let aspect = vk::ImageAspectFlags::from_raw(key.aspect);
    let format = Format::of(facts.format, aspect)?;
    if facts.samples != 1 {
        return Err("prt_picture_multisample_unserved".into());
    }
    let c = crate::gpu::vk::ctx();
    if matches!(facts.residency, ResidencyMap::Sparse(_)) && !c.sparse.strict {
        return Err("prt_picture_nonresident_value_unproven".into());
    }
    let mut old = saved::Reference::new(save, frame, key, facts, format);
    let mut regions_file =
        String::from("# Coordinates in texels, exclusive end. Whole slices use x=0 y=0.\n");
    let mut levels_file =
        String::from("mip\twidth\theight\tslices\tcolumns\ttile_width\ttile_height\n");
    let mut totals = Counts::default();
    let mut unserved = BTreeSet::new();
    if let ResidencyMap::Unavailable(reason) = facts.residency {
        unserved.insert(reason.to_string());
    }
    for mip in 0..facts.levels {
        let (w, h, d) = level_extent3(facts.size[0], facts.size[1], mip, facts.size[2]);
        let slices = if facts.volume { d } else { facts.layers };
        if !(facts.filled.0..=facts.filled.1).contains(&mip) {
            let _ = writeln!(regions_file, "mip={mip} prt_picture_mip_not_uploaded");
            unserved.insert("prt_picture_mip_not_uploaded".to_string());
            continue;
        }
        let plane_bytes = u64::from(w) * u64::from(h) * 16;
        let limit = u64::from(c.limits.max_storage_buffer_range);
        if plane_bytes > limit
            || w > c.limits.max_compute_work_group_count[0].saturating_mul(8)
            || h > c.limits.max_compute_work_group_count[1].saturating_mul(8)
        {
            let _ = writeln!(regions_file, "mip={mip} prt_picture_device_readback_limit");
            unserved.insert("prt_picture_device_readback_limit".to_string());
            continue;
        }
        // Bound host staging to 16 MiB per side per batch, or one full slice if larger.
        let batch = (((16 << 20u64) / plane_bytes)
            .max(1)
            .min(limit / plane_bytes) as u32)
            .min(c.limits.max_compute_work_group_count[2])
            .min(c.limits.max_image_array_layers);
        let mut native_sheet = Sheet::new(w, h, slices);
        let mut old_sheet = Sheet::new(w, h, slices);
        let block = format.block;
        let slice_pixels = w as usize * h as usize;
        for first in (0..slices).step_by(batch as usize) {
            let count = (slices - first).min(batch);
            let mut reference = old.read(mip, first, count, [w, h]);
            let source = gpu::Source {
                image: vk::Image::from_raw(key.image),
                format: facts.format,
                aspects: facts.aspects,
                aspect,
                volume: facts.volume,
                mip,
                first,
            };
            let (native, old_pixels) =
                decoder.read(rec, source, format, [w, h, count], reference.bytes())?;
            for slot in 0..count {
                let slice = first + slot;
                let lo = slot as usize * slice_pixels;
                let native = &native[lo..lo + slice_pixels];
                let old_pixels = old_pixels.as_ref().map(|old| &old[lo..lo + slice_pixels]);
                let known = |x: u32, y: u32| reference.known(slot, x, y);
                let get_old = |x: u32, y: u32| {
                    old_pixels
                        .filter(|_| known(x, y))
                        .map(|v| v[(y * w + x) as usize])
                };
                let mask = SliceMask::of(facts, key.base, block, mip, slice, [w, h]);
                let location = if facts.volume { "z" } else { "layer" };
                let mut slice_counts = Counts::default();
                for y in 0..h {
                    let mut x = 0;
                    while x < w {
                        let state = mask.at(x / block.width, y / block.height);
                        let start = x;
                        let mut counts = Counts::default();
                        while x < w && mask.at(x / block.width, y / block.height) == state {
                            let pixel = native[(y * w + x) as usize];
                            let old = if state == State::Unmapped {
                                get_old(x, y)
                            } else {
                                None
                            };
                            if !mask.partial.is_empty() {
                                counts.add(state, pixel, old);
                            }
                            slice_counts.add(state, pixel, old);
                            totals.add(state, pixel, old);
                            x += 1;
                        }
                        if !mask.partial.is_empty() {
                            let _ = writeln!(
                                regions_file,
                                "mip={mip} {location}={slice} x={start} y={y} width={} height=1 {} {}",
                                x - start,
                                state.name(),
                                counts.text()
                            );
                        }
                    }
                }
                if mask.partial.is_empty() {
                    let _ = writeln!(
                        regions_file,
                        "mip={mip} {location}={slice} x=0 y=0 width={w} height={h} {} {}",
                        mask.whole.name(),
                        slice_counts.text()
                    );
                }
                native_sheet.fill(slice, w, h, |x, y| {
                    preview(native[(y * w + x) as usize], format)
                });
                old_sheet.fill(slice, w, h, |x, y| {
                    get_old(x, y).map_or_else(|| missing(x, y), |p| preview(p, format))
                });
            }
            if let Some(issue) = reference.issue.take() {
                unserved.insert(issue);
            }
        }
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
            "{mip}\t{w}\t{h}\t{slices}\t{}\t{}\t{}",
            native_sheet.columns, native_sheet.tile[0], native_sheet.tile[1]
        );
    }
    write(&folder.join("mips.tsv"), levels_file)?;
    write(&folder.join("regions.txt"), regions_file)?;
    let unserved = unserved.into_iter().collect::<Vec<_>>().join(",");
    Ok(format!(
        "old_source={} {} unavailable={}",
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
