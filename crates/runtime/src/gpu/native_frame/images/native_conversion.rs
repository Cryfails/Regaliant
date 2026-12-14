//! Native upload preparation from authoritative plain linear CPU bytes.
//! GPU-produced contents keep their native images and use C/F's copy routes.

#![allow(dead_code)] // D and F own the recording and target providers.

use std::borrow::Cow;

use ash::vk;

use super::{
    format_table::{self, Block},
    name, srgbpair,
};
use crate::gpu::native_frame::resource::{
    Access, Backing, ByteForm, Content, ConversionJob, ConversionTarget, ConversionView, DeviceProfile,
    Producer, Region, Resource, ResourceHistory, ResourceVersion, Storage, VersionId,
};

pub(crate) fn plan(
    targets: &dyn ConversionTarget,
    profile: &DeviceProfile,
    source: &ResourceVersion,
    from: ConversionView,
    destination: Region,
) -> Result<ConversionJob, &'static str> {
    // A native tiled view is a candidate for a native copy. Its byte
    // representation never belongs in a CPU asset source.
    match from.form {
        ByteForm::PlainLinear => {}
        ByteForm::CompressedGuest => return Err("resource_compressed_guest_bytes"),
        ByteForm::Tiled(_) => return Err("conversion_requires_plain_host_bytes"),
    }
    let to = targets.target(profile, destination)?;
    ConversionJob::plan(source, from, to, destination)
}

/// Re-acquire the source from A after an unlocked interval. D must do this
/// before recording and again before B publishes the upload's receipts.
pub(crate) fn revalidate(
    job: &ConversionJob,
    history: &dyn ResourceHistory,
    source: Region,
    current: Backing,
    access: Access,
) -> Result<(), &'static str> {
    let (id, event, planned) = job.source();
    let found = history.revalidate(id, source, current, access)?;
    if !matches!(found.producer, Producer::Host { event: found_event } if found_event == event)
        || found.content != Content::Plain
        || current.clip(source.bytes)? != planned
        || found.backing.clip(source.bytes)? != planned
    {
        return Err("conversion_source_changed");
    }
    let Resource::Image { id, surface, .. } = job.destination().resource else {
        return Err("conversion_requires_image");
    };
    if history.identity(surface)? != id {
        return Err("conversion_target_mismatch");
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AssetFormat {
    pub storage: vk::Format,
    requested: vk::Format,
    block: Block,
    swap_red_blue: bool,
}

/// One static subresource cache owned by the native image. A validates the
/// source before each use. Retiring the image or changing the source/layout
/// also retires the converted bytes. Tight direct uploads stay borrowed.
#[derive(Default)]
pub(crate) struct StaticUpload {
    packed: Option<(StaticSource, Vec<u8>)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct StaticSource {
    source: (VersionId, u64, Backing),
    views: (ConversionView, ConversionView),
    offset: usize,
    width: u32,
    height: u32,
    pitch: usize,
    format: AssetFormat,
}

impl StaticUpload {
    pub(crate) fn rows<'a>(
        &'a mut self,
        job: &ConversionJob,
        bytes: &'a [u8],
        offset: usize,
        width: u32,
        height: u32,
        pitch: usize,
        format: AssetFormat,
    ) -> Result<&'a [u8], &'static str> {
        let source_len = match job.source().2.storage {
            Storage::Direct(run) => run.backing.len,
            Storage::Owned { bytes, .. } => bytes.len,
        };
        if bytes.len() as u64 != source_len {
            return Err("conversion_asset_range");
        }
        let key =
            StaticSource { source: job.source(), views: job.views(), offset, width, height, pitch, format };
        if self.packed.as_ref().is_some_and(|(held, _)| *held == key) {
            return Ok(&self.packed.as_ref().unwrap().1);
        }
        let (from, to) = key.views;
        if to.format != format.storage
            || from.form != ByteForm::PlainLinear
            || from.aspect != vk::ImageAspectFlags::COLOR
            || to.aspect != vk::ImageAspectFlags::COLOR
            || asset_format(from.format, format.requested, |f| f == to.format)? != format
        {
            return Err("conversion_asset_format_incompatible");
        }
        let source = bytes.get(offset..).ok_or("conversion_asset_range")?;
        match pack_rows(source, width, height, pitch, format)? {
            Cow::Borrowed(plain) => {
                self.packed = None;
                Ok(plain)
            }
            Cow::Owned(packed) => Ok(&self.packed.insert((key, packed)).1),
        }
    }
}

/// Preserve the requested transfer function. A linear/sRGB view twin can
/// share encoded bytes because the selected view performs the conversion.
/// A device fallback can reorder RGBA/BGRA bytes within that encoding.
pub(crate) fn asset_format(
    source: vk::Format,
    requested: vk::Format,
    offered: impl Fn(vk::Format) -> bool,
) -> Result<AssetFormat, &'static str> {
    let color = format_table::color(source).ok_or("conversion_unknown_format")?;
    let linear = |format| srgbpair::unorm_couple_of(format).unwrap_or(format);
    let other_order = |format| match format {
        vk::Format::R8G8B8A8_UNORM => Some(vk::Format::B8G8R8A8_UNORM),
        vk::Format::B8G8R8A8_UNORM => Some(vk::Format::R8G8B8A8_UNORM),
        vk::Format::R8G8B8A8_SRGB => Some(vk::Format::B8G8R8A8_SRGB),
        vk::Format::B8G8R8A8_SRGB => Some(vk::Format::R8G8B8A8_SRGB),
        _ => None,
    };
    let source_linear = linear(source);
    let requested_linear = linear(requested);
    if source_linear != requested_linear && other_order(source_linear) != Some(requested_linear) {
        return Err("conversion_asset_format_incompatible");
    }
    let storage = if offered(requested) {
        requested
    } else {
        other_order(requested).filter(|&format| offered(format)).ok_or(name::TEXTURE_FORMAT_NOT_OFFERED)?
    };
    Ok(AssetFormat {
        storage,
        requested,
        block: color.block,
        swap_red_blue: source_linear != linear(storage),
    })
}

/// Pack one explicitly laid out subresource. The caller advances mips,
/// slices and depth planes using their proven offsets and strides.
pub(crate) fn pack_rows(
    bytes: &[u8],
    width: u32,
    height: u32,
    pitch: usize,
    format: AssetFormat,
) -> Result<Cow<'_, [u8]>, &'static str> {
    if width == 0 || height == 0 {
        return Err("conversion_invalid_extent");
    }
    let rows = height.div_ceil(format.block.height) as usize;
    let row_bytes = format
        .block
        .area_bytes(width, 1)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or("conversion_asset_range")?;
    if pitch < row_bytes {
        return Err("conversion_asset_pitch_short");
    }
    let source_len = (rows - 1)
        .checked_mul(pitch)
        .and_then(|n| n.checked_add(row_bytes))
        .ok_or("conversion_asset_range")?;
    let source = bytes.get(..source_len).ok_or("conversion_asset_range")?;
    if !format.swap_red_blue && (pitch == row_bytes || rows == 1) {
        return Ok(Cow::Borrowed(source));
    }
    let size = rows.checked_mul(row_bytes).ok_or("conversion_asset_range")?;
    let mut packed = Vec::new();
    packed.try_reserve_exact(size).map_err(|_| "conversion_asset_allocation")?;
    for row in source.chunks(pitch) {
        packed.extend_from_slice(&row[..row_bytes]);
    }
    if format.swap_red_blue {
        for pixel in packed.chunks_exact_mut(4) {
            pixel.swap(0, 2);
        }
    }
    Ok(Cow::Owned(packed))
}

/// Pack each provided mip without deriving missing levels from its neighbours.
/// The caller supplies the full plain linear byte span of each mip and its
/// row pitch, including any padding the asset owns.
pub(crate) fn pack_mips<'a>(
    width: u32,
    height: u32,
    mips: &[(&'a [u8], usize)],
    format: AssetFormat,
) -> Result<Vec<Cow<'a, [u8]>>, &'static str> {
    if width == 0 || height == 0 || mips.is_empty() || mips.len() > (width.max(height).ilog2() + 1) as usize {
        return Err("conversion_invalid_extent");
    }
    mips.iter()
        .enumerate()
        .map(|(level, &(bytes, pitch))| {
            pack_rows(bytes, (width >> level).max(1), (height >> level).max(1), pitch, format)
        })
        .collect()
}
