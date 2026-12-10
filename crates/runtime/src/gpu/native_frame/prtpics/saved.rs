//! Read the old core's frame-start output from disk. Prefer its packed image record
//! and fall back to saved guest blocks only where the native layout proves their address.
use super::{Facts, Format, ImageKey, Rect, State, address, classify};
use crate::gpu::native_frame::detile::NativeLayout;
use crate::gpu::native_frame::file_host::{BLOCK_BYTES, Save};
use crate::gpu::native_frame::images::format_table::Block;
use crate::gpu::native_frame::savefmt::{GimgRec, level_extent3};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::Arc;

pub(super) struct Batch {
    raw: Option<Vec<u8>>,
    // One bit of validity per format block, never synthesized from a zero value.
    valid: Vec<bool>,
    block: Block,
    cols: u32,
    units: usize,
    pub issue: Option<String>,
}

impl Batch {
    pub fn bytes(&self) -> Option<&[u8]> {
        self.raw.as_deref()
    }

    pub fn known(&self, slice: u32, x: u32, y: u32) -> bool {
        let unit = (y / self.block.height) * self.cols + x / self.block.width;
        self.valid
            .get(slice as usize * self.units + unit as usize)
            .copied()
            .unwrap_or(false)
    }

    pub fn missing(&self) -> bool {
        self.valid.is_empty() || self.valid.iter().any(|known| !known)
    }
}

pub(super) const STALE: &str = "prt_picture_saved_before_frame_write";
pub(super) const TIMING_UNPROVEN: &str = "prt_picture_saved_timing_unproven";
pub(super) const MISSING: &str = "prt_picture_saved_bytes_missing";

enum Source<'a> {
    Packed(Packed),
    Guest(Guest<'a>),
    Missing(String),
}

pub(super) struct Reference<'a> {
    source: Source<'a>,
    block: Block,
    samples: u32,
    note: Option<String>,
}

impl<'a> Reference<'a> {
    pub fn new(
        save: &'a Save,
        frame: usize,
        key: ImageKey,
        facts: &'a Facts,
        format: Format,
    ) -> Self {
        let mut note = None;
        // savefmt::SavedTexels defines packed levels and slices, with no
        // sample axis. Only guest blocks with a proved MSAA layout carry all samples.
        let packed = if facts.samples == 1 {
            Packed::open(save, frame, key, facts, format)
        } else {
            Ok(None)
        };
        let source = match packed {
            Ok(Some(packed)) => Source::Packed(packed),
            // If a matching record is bad, keep the refusal visible. A weaker
            // source would hide the error in the capture.
            Err(reason) => Source::Missing(reason),
            Ok(None) => {
                note = Some(
                    if facts.samples == 1 {
                        "prt_picture_old_gimg_absent"
                    } else {
                        "prt_picture_old_gimg_no_samples"
                    }
                    .into(),
                );
                match Guest::new(save, frame, key.base, facts, format.block) {
                    Ok(guest) => Source::Guest(guest),
                    Err(reason) => Source::Missing(reason),
                }
            }
        };
        Self {
            source,
            block: format.block,
            samples: facts.samples,
            note,
        }
    }

    pub fn description(&self) -> &'static str {
        match &self.source {
            Source::Packed(_) => "gimg_frame_start",
            Source::Guest(_) => "saved_guest_blocks_frame_start",
            Source::Missing(_) => "unavailable",
        }
    }

    pub fn read(
        &mut self,
        mip: u32,
        first_plane: u32,
        planes: u32,
        full: [u32; 2],
        rect: Rect,
    ) -> Batch {
        let block = self.block;
        let full = [
            full[0].div_ceil(block.width),
            full[1].div_ceil(block.height),
        ];
        let rect = Rect {
            origin: [rect.origin[0] / block.width, rect.origin[1] / block.height],
            size: [
                rect.size[0].div_ceil(block.width),
                rect.size[1].div_ceil(block.height),
            ],
        };
        let [cols, rows] = rect.size;
        let units = cols as usize * rows as usize;
        let mut batch = Batch {
            raw: None,
            valid: Vec::new(),
            block,
            cols,
            units,
            issue: self.note.take(),
        };
        let source = match &mut self.source {
            Source::Missing(reason) => {
                batch.issue = Some(reason.clone());
                return batch;
            }
            source => source,
        };
        let mut raw = vec![0; units * planes as usize * block.bytes as usize];
        batch.valid.resize(units * planes as usize, false);
        let mut blocks = HashMap::new();
        for plane in 0..planes {
            let absolute = first_plane + plane;
            let slice = absolute / self.samples;
            let sample = absolute % self.samples;
            let start = plane as usize * units;
            let valid = &mut batch.valid[start..start + units];
            let at = start * block.bytes as usize;
            let output = &mut raw[at..at + units * block.bytes as usize];
            match source {
                Source::Packed(p) => match p.read(mip, slice, full, rect, block.bytes, output) {
                    Ok(available) => valid.fill(available),
                    Err(reason) => batch.issue = Some(reason),
                },
                Source::Guest(g) => {
                    g.read(mip, slice, sample, full, rect, output, valid, &mut blocks)
                }
                Source::Missing(_) => unreachable!(),
            }
        }
        if batch.valid.iter().any(|&v| v) {
            batch.raw = Some(raw);
        }
        batch
    }
}

struct Packed {
    file: File,
    record: GimgRec,
    mips: Vec<(u64, u64, u32)>,
}

fn same_storage(a: &GimgRec, b: &GimgRec) -> bool {
    a.base == b.base
        && a.vkformat == b.vkformat
        && a.width == b.width
        && a.height == b.height
        && a.depth == b.depth
        && a.layers == b.layers
        && a.levels == b.levels
        && a.offset == b.offset
        && a.bytes == b.bytes
        && a.fnv == b.fnv
}

/// Offsets of the saved levels in a packed record. Savefmt::SavedTexels specifies level
/// then array layer, or level then z for a volume. Vulkan Copies specifies texel block rows.
fn packed_mips(record: &GimgRec, block: Block) -> Result<Vec<(u64, u64, u32)>, &'static str> {
    if record.width == 0
        || record.height == 0
        || record.depth == 0
        || record.layers == 0
        || record.levels == 0
        || record.levels > 32
        || (record.depth > 1 && record.layers != 1)
    {
        return Err("prt_picture_old_gimg_shape");
    }
    let mut offset = 0u64;
    let mut mips = Vec::with_capacity(record.levels as usize);
    for mip in 0..record.levels {
        let (w, h, depth) = level_extent3(record.width, record.height, mip, record.depth);
        let count = depth
            .checked_mul(record.layers)
            .ok_or("prt_picture_old_gimg_shape")?;
        let bytes = block.area_bytes(w, h).ok_or("prt_picture_old_gimg_size")?;
        mips.push((offset, bytes, count));
        let len = bytes
            .checked_mul(u64::from(count))
            .ok_or("prt_picture_old_gimg_size")?;
        offset = offset.checked_add(len).ok_or("prt_picture_old_gimg_size")?;
    }
    if offset != record.bytes {
        return Err("prt_picture_old_gimg_size");
    }
    Ok(mips)
}

impl Packed {
    fn open(
        save: &Save,
        frame: usize,
        key: ImageKey,
        facts: &Facts,
        format: Format,
    ) -> Result<Option<Self>, String> {
        let Some(meta) = save.meta.gimg.get(frame).and_then(Option::as_ref) else {
            return Ok(None);
        };
        let [w, h, d] = facts.size;
        let matching = |r: &&GimgRec| {
            r.base == key.base
                && packed_format_matches(r.vkformat, format)
                && (r.width, r.height, r.depth) == (w, h, d)
                && r.layers <= facts.layers
                && r.levels <= facts.levels
        };
        let mut exact = meta
            .recs
            .iter()
            .filter(matching)
            .filter(|r| r.layers == facts.layers && r.levels == facts.levels);
        let record = if let Some(exact_match) = exact.next() {
            if exact.next().is_some() {
                return Err("prt_picture_old_gimg_ambiguous".into());
            }
            exact_match
        } else {
            let mut prefix = meta.recs.iter().filter(matching);
            let Some(record) = prefix.next() else {
                return Ok(None);
            };
            if prefix.next().is_some() {
                return Err("prt_picture_old_gimg_ambiguous".into());
            }
            record
        };
        let mips = packed_mips(record, format.block)?;
        let origin = record.from.map_or(frame, |f| f as usize);
        if record.from.is_some() {
            let valid = save
                .meta
                .gimg
                .get(origin)
                .and_then(Option::as_ref)
                .is_some_and(|m| {
                    m.recs
                        .iter()
                        .any(|r| r.from.is_none() && same_storage(record, r))
                });
            if !valid {
                return Err("prt_picture_old_gimg_origin".into());
            }
        }
        let path = save.dir.join(format!("gimg-{origin}.bin"));
        let mut file = File::open(path).map_err(|e| format!("prt_picture_old_gimg_open:{e}"))?;
        file.seek(SeekFrom::Start(record.offset))
            .map_err(|e| format!("prt_picture_old_gimg_seek:{e}"))?;
        // Verify exactly the bytes the hold named (savefmt::fnv1a64) without holding
        // a full texture array or loading other large records from the old capture.
        let mut left = record.bytes;
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        let mut buffer = vec![0; 64 * 1024];
        while left > 0 {
            let size = left.min(buffer.len() as u64) as usize;
            file.read_exact(&mut buffer[..size])
                .map_err(|e| format!("prt_picture_old_gimg_read:{e}"))?;
            for &b in &buffer[..size] {
                hash = (hash ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
            }
            left -= size as u64;
        }
        if hash != record.fnv {
            return Err("prt_picture_old_gimg_checksum".into());
        }
        Ok(Some(Self {
            file,
            record: record.clone(),
            mips,
        }))
    }

    fn read(
        &mut self,
        mip: u32,
        slice: u32,
        full: [u32; 2],
        rect: Rect,
        block_bytes: u32,
        output: &mut [u8],
    ) -> Result<bool, String> {
        let Some(&(at, bytes, count)) = self.mips.get(mip as usize) else {
            return Ok(false);
        };
        if slice >= count {
            return Ok(false);
        }
        let pitch = u64::from(full[0]) * u64::from(block_bytes);
        if pitch * u64::from(full[1]) != bytes {
            return Err("prt_picture_old_gimg_size".into());
        }
        let start = self
            .record
            .offset
            .checked_add(at + u64::from(slice) * bytes)
            .ok_or("prt_picture_old_gimg_size")?;
        read_packed_region(&mut self.file, start, pitch, rect, block_bytes, output)
            .map_err(|e| format!("prt_picture_old_gimg_read:{e}"))?;
        Ok(true)
    }
}

fn read_packed_region(
    file: &mut (impl Read + Seek),
    start: u64,
    pitch: u64,
    rect: Rect,
    block_bytes: u32,
    output: &mut [u8],
) -> std::io::Result<()> {
    let [left, top] = rect.origin;
    let row_bytes = rect.size[0] as usize * block_bytes as usize;
    let start = start + u64::from(top) * pitch + u64::from(left) * u64::from(block_bytes);
    if row_bytes as u64 == pitch {
        file.seek(SeekFrom::Start(start))?;
        return file.read_exact(output);
    }
    for (row, target) in output.chunks_exact_mut(row_bytes).enumerate() {
        file.seek(SeekFrom::Start(start + row as u64 * pitch))?;
        file.read_exact(target)?;
    }
    Ok(())
}

fn packed_format_matches(raw: i32, format: Format) -> bool {
    // The capture writer (gpu/images.rs, read_back_cached) names the plain
    // R16_UNORM, R32_SFLOAT and R8_UINT planes. Older files may name the
    // equivalent Vulkan depth/stencil storage itself.
    raw == format.reference.as_raw() || raw == format.packed.as_raw()
}

struct Guest<'a> {
    save: &'a Save,
    base: u64,
    layout: &'a NativeLayout,
    block: Block,
    blocks: Arc<HashMap<u64, u64>>,
    gaps: &'a [(u64, u64)],
}

impl<'a> Guest<'a> {
    fn new(
        save: &'a Save,
        frame: usize,
        base: u64,
        facts: &'a Facts,
        block: Block,
    ) -> Result<Self, String> {
        if facts.compressed_guest
            || save.meta.holes[frame]
                .iter()
                .any(|(name, a)| *a == base && name == "gpu_image_contents")
        {
            return Err("prt_picture_old_guest_contents_unproven".into());
        }
        let layout = facts
            .layout
            .as_ref()
            .filter(|l| {
                l.msaa.as_ref().map_or(1, |ms| ms.frags) == facts.samples
                    && (1u32 << l.elem_log2) == block.bytes
            })
            .ok_or("prt_picture_old_guest_layout_unproven")?;
        Ok(Self {
            save,
            base,
            layout,
            block,
            blocks: save.frame_blocks(frame)?,
            gaps: &save.meta.nonres[frame],
        })
    }

    fn read(
        &self,
        mip: u32,
        slice: u32,
        sample: u32,
        full: [u32; 2],
        rect: Rect,
        output: &mut [u8],
        known: &mut [bool],
        loaded: &mut HashMap<u64, Option<Vec<u8>>>,
    ) {
        let Some(m) = self.layout.mips.get(mip as usize) else {
            return;
        };
        if [m.width, m.height] != full {
            return;
        }
        let [cols, rows] = rect.size;
        let [left, top] = rect.origin;
        let bytes = u64::from(self.block.bytes);
        for y in 0..rows {
            for x in 0..cols {
                let at = address(
                    self.layout,
                    self.base,
                    mip,
                    slice,
                    sample,
                    left + x,
                    top + y,
                );
                if !self.gaps.is_empty() && classify(self.gaps, at, bytes) != State::Mapped {
                    continue;
                }
                let block_base = at & !(BLOCK_BYTES - 1);
                let Some(&hash) = self.blocks.get(&block_base) else {
                    continue;
                };
                let Some(raw) = loaded
                    .entry(hash)
                    .or_insert_with(|| self.save.inflate_block(hash).ok())
                else {
                    continue;
                };
                let start = (at - block_base) as usize;
                let Some(raw) = raw.get(start..start + bytes as usize) else {
                    continue;
                };
                let index = (y * cols + x) as usize;
                let target = &mut output[index * bytes as usize..(index + 1) * bytes as usize];
                if self.layout.repack {
                    let value = u32::from_le_bytes(
                        raw.try_into().expect("catalog 10:10:10:2 element width"),
                    );
                    target.copy_from_slice(&value.rotate_right(2).to_le_bytes());
                } else {
                    target.copy_from_slice(raw);
                }
                known[index] = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk;

    #[test]
    fn packed_regions_keep_their_row_pitch_and_slice_origin() {
        let mut packed = std::io::Cursor::new((0..48).collect::<Vec<u8>>());
        let mut tile = [0; 4];
        read_packed_region(
            &mut packed,
            24,
            6,
            Rect {
                origin: [2, 1],
                size: [2, 2],
            },
            1,
            &mut tile,
        )
        .unwrap();
        assert_eq!(tile, [32, 33, 38, 39]);
        let mut rows = [0; 12];
        read_packed_region(
            &mut packed,
            24,
            6,
            Rect {
                origin: [0, 1],
                size: [6, 2],
            },
            1,
            &mut rows,
        )
        .unwrap();
        assert_eq!(rows, (30..42).collect::<Vec<u8>>().as_slice());
        let mut edge_block = [0; 4];
        read_packed_region(
            &mut packed,
            24,
            12,
            Rect {
                origin: [2, 0],
                size: [1, 1],
            },
            4,
            &mut edge_block,
        )
        .unwrap();
        assert_eq!(edge_block, [32, 33, 34, 35]);
    }

    #[test]
    fn partial_saved_planes_keep_missing_bytes_distinct_from_saved_zeroes() {
        let mut batch = Batch {
            raw: Some(vec![0; 4]),
            valid: vec![true, false, true, true],
            block: Block {
                width: 1,
                height: 1,
                bytes: 1,
            },
            cols: 2,
            units: 2,
            issue: None,
        };
        assert!(batch.missing());
        assert!(batch.known(0, 0, 0));
        assert!(!batch.known(0, 1, 0));
        assert!(batch.known(1, 1, 0));
        batch.valid[1] = true;
        assert!(!batch.missing());
        batch.valid.clear();
        batch.raw = None;
        assert!(batch.missing());
        assert!(!batch.known(0, 0, 0));
    }

    #[test]
    fn saved_depth_and_stencil_plane_names_match_the_capture_writer() {
        use vk::{Format as F, ImageAspectFlags as A};
        for (image, aspect, saved, legacy, wrong) in [
            (
                F::D16_UNORM_S8_UINT,
                A::DEPTH,
                F::R16_UNORM,
                F::D16_UNORM,
                F::R16_UINT,
            ),
            (
                F::D32_SFLOAT_S8_UINT,
                A::DEPTH,
                F::R32_SFLOAT,
                F::D32_SFLOAT,
                F::R32_UINT,
            ),
            (
                F::D32_SFLOAT_S8_UINT,
                A::STENCIL,
                F::R8_UINT,
                F::S8_UINT,
                F::R8_UNORM,
            ),
            (F::R8_UNORM, A::COLOR, F::R8_UNORM, F::R8_UNORM, F::R8_UINT),
        ] {
            let format = Format::of(image, aspect).unwrap();
            assert!(packed_format_matches(saved.as_raw(), format));
            assert!(packed_format_matches(legacy.as_raw(), format));
            assert!(!packed_format_matches(wrong.as_raw(), format));
        }
    }

    #[test]
    fn saved_multisample_addresses_follow_each_proven_fragment_and_layer() {
        use crate::gpu::native_frame::detile::SurfaceDesc;
        let desc = SurfaceDesc {
            sw_mode: 27,
            format: 56,
            width: 256,
            height: 128,
            levels: 1,
            slices: 2,
            linear_pitch: None,
        };
        let base = 0x4000;
        for samples in [2, 4, 8] {
            let layout = NativeLayout::for_game_msaa(&desc, samples).unwrap();
            let oracle = layout.msaa.as_ref().unwrap();
            let mut addresses = std::collections::BTreeSet::new();
            for layer in 0..2 {
                for sample in 0..samples {
                    let address = address(&layout, base, 0, layer, sample, 12, 11);
                    assert_eq!(address, base + oracle.offset(layer, 12, 11, sample));
                    assert!(addresses.insert(address));
                }
            }
        }
    }

    #[test]
    fn saved_bc_tail_and_uncompressed_volume_use_exact_block_and_slice_sizes() {
        let bc = Format::of(vk::Format::BC1_RGBA_SRGB_BLOCK, vk::ImageAspectFlags::COLOR).unwrap();
        let rec = GimgRec {
            base: 0x10000,
            vkformat: bc.packed.as_raw(),
            width: 5,
            height: 3,
            depth: 1,
            layers: 2,
            levels: 3,
            bytes: 64,
            fnv: 0,
            offset: 0,
            from: None,
            srcs: None,
            stencil_layout: None,
        };
        assert_eq!(
            packed_mips(&rec, bc.block).unwrap(),
            [(0, 16, 2), (32, 8, 2), (48, 8, 2)]
        );
        assert_eq!(
            packed_mips(
                &GimgRec {
                    bytes: 65,
                    ..rec.clone()
                },
                bc.block
            ),
            Err("prt_picture_old_gimg_size")
        );
        let plain = Format::of(vk::Format::R8_UNORM, vk::ImageAspectFlags::COLOR).unwrap();
        let rec = GimgRec {
            width: 4,
            height: 2,
            depth: 3,
            levels: 2,
            layers: 1,
            bytes: 26,
            ..rec
        };
        assert_eq!(
            packed_mips(&rec, plain.block).unwrap(),
            [(0, 8, 3), (24, 2, 1)]
        );
        assert_eq!(
            packed_mips(&GimgRec { layers: 2, ..rec }, plain.block),
            Err("prt_picture_old_gimg_shape")
        );
    }
}
