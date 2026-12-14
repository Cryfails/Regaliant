//! Q plans a conversion only from actual CPU-written asset bytes.
//! C and F handle GPU values through native copies, clears and resolves.
//! No compressed guest memory or vendor layout decoding is a job.

use super::super::{
    bindless::{Key, Purpose, Value},
    images::format_table::{self, Block},
    issue::seam::{Io, Surface},
};
use super::{
    Backing, ByteForm, Content, DeviceProfile, ImageId, Operation, Producer, RecordedWrite, Region, Resource,
    ResourceVersion, VersionId, checked_end,
};
use ash::vk;

pub(crate) use crate::gpu::native_pass::rres_sampler::SamplerSpec as SamplerState;

/// Plane format from E/F, not a caller-supplied byte width. Tiled here
/// denotes a compatible native view only, never a raw swizzle operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ConversionView {
    pub format: vk::Format,
    pub aspect: vk::ImageAspectFlags,
    pub form: ByteForm,
}

impl ConversionView {
    fn validate(self) -> Result<(), &'static str> {
        let bytes = format_table::aspect_bytes(self.format, self.aspect).ok_or("conversion_unknown_format")?;
        let block = format_table::color(self.format).map_or(
            Block {
                width: 1,
                height: 1,
                bytes,
            },
            |c| c.block,
        );
        if matches!(self.form, ByteForm::Tiled(b) if b != block) {
            return Err("conversion_block_mismatch");
        }
        Ok(())
    }
}

/// One uniform source piece. Revalidate id, host event, CPU cursor and
/// full coverage via A before recording and again before publication.
/// A job is a plan. Only B's actual recorded writes can become outputs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ConversionJob {
    source: VersionId,
    event: u64,
    backing: Backing,
    from: ConversionView,
    to: ConversionView,
    destination: Region,
}

impl ConversionJob {
    pub(crate) fn plan(
        source: &ResourceVersion,
        from: ConversionView,
        to: ConversionView,
        destination: Region,
    ) -> Result<Self, &'static str> {
        let Producer::Host { event } = source.producer else {
            return Err("conversion_requires_cpu_write");
        };
        if source.region.resource != Resource::Host
            || source.content != Content::Plain
            || source.region.rect.is_some()
            || source.region.z.is_some()
            || source.region.samples.is_some()
        {
            return Err("conversion_requires_plain_host_bytes");
        }
        let backing = source.backing.clip(source.region.bytes)?;
        checked_end(destination.bytes)?;
        let Resource::Image { surface, span, .. } = destination.resource else {
            return Err("conversion_requires_image");
        };
        if surface.format != to.format
            || surface.aspect != to.aspect
            || surface.image == vk::Image::null()
            || surface.view == vk::ImageView::null()
            || surface.base != span.base
            || span.lo != span.hi
            || span.count == 0
            || span.first.checked_add(span.count).is_none()
        {
            return Err("conversion_target_mismatch");
        }
        from.form.check_pair(to.form)?;
        from.validate()?;
        to.validate()?;
        Ok(Self {
            source: source.id,
            event,
            backing,
            from,
            to,
            destination,
        })
    }

    pub(crate) fn source(&self) -> (VersionId, u64, Backing) {
        (self.source, self.event, self.backing)
    }
    pub(crate) fn views(&self) -> (ConversionView, ConversionView) {
        (self.from, self.to)
    }
    pub(crate) fn destination(&self) -> Region {
        self.destination
    }
}

/// F owns target_spec. Q requests the proved plane, including the actual
/// mip, layer and sample choice. Unknown pitches and layouts refuse.
pub(crate) trait ConversionTarget {
    fn target(&self, profile: &DeviceProfile, region: Region) -> Result<ConversionView, &'static str>;
}

/// D owns upload. Use Q's plan and A's full layouts for exact pitches and
/// bounds. Reject insufficient bytes before issuing anything. C collects
/// all records for a single transaction. Never publish partial conversions.
pub(crate) trait ConversionUpload {
    fn upload(
        &mut self,
        io: &mut Io<'_>,
        op: Operation,
        job: &ConversionJob,
        out: &mut Vec<RecordedWrite>,
    ) -> Result<(), &'static str>;
}

/// Q supplies both forms for the same words and exact view. T publishes
/// them atomically. I resolves the pair against the same image version,
/// format, component mapping, mip limits and border evidence. The fallback
/// identifies a prepared shader variant, never an ordinary sample alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Comparison {
    Native(Value),
    Prepared { shader_key: u64, sampler: Value },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SamplerPair {
    pub key: Key,
    pub state: SamplerState,
    pub ordinary: Value,
    pub comparison: Comparison,
    pub image: ImageId,
    pub view: Surface,
    pub mapping: [vk::ComponentSwizzle; 4],
}

impl SamplerPair {
    /// The second key differs only by purpose. Both carry table colour,
    /// mapping, perf modifier and LOD floor from Key::ssharp_full.
    pub(crate) fn keys(&self) -> Result<[Key; 2], &'static str> {
        let compare = match self.comparison {
            Comparison::Native(value) => {
                if self.view.aspect != vk::ImageAspectFlags::DEPTH
                    || format_table::aspect_bytes(self.view.format, self.view.aspect).is_none()
                    || self.ordinary.index == value.index && self.ordinary.binding == value.binding
                {
                    return Err("sampler_pair_incompatible_depth");
                }
                value
            }
            Comparison::Prepared { sampler, .. } => sampler,
        };
        if self.key.purpose != Purpose::Sampler
            || self.state.compare
            || self.state.compare_func > 7
            || u32::from(self.state.compare_func) != (self.key.words[0] >> 12) & 7
            || self.ordinary.index == 0
            || compare.index == 0
            || self.view.view == vk::ImageView::null()
        {
            return Err("sampler_pair_invalid");
        }
        Ok([
            self.key,
            Key {
                purpose: Purpose::CompareSampler,
                ..self.key
            },
        ])
    }
}

pub(crate) trait NativeSamplers {
    /// Check native depth comparison support for the actual view or
    /// require a matching prepared alternative. Preserve game filtering.
    fn pair(
        &self,
        profile: &DeviceProfile,
        image: ImageId,
        view: Surface,
        mapping: [vk::ComponentSwizzle; 4],
        key: Key,
        state: SamplerState,
    ) -> Result<SamplerPair, &'static str>;
}
