//! Stable shader store id annotations for A7 records and manifests.

use crate::gpu::native_pass::direct::store_id::{
    HeaderInputs, MrtClass, StoreId, PixelInputs, RegisteredStage, Unformed, VertexInputs,
};
use std::collections::BTreeSet;
use std::fmt::{self, Write};
use std::num::NonZeroU64;

pub(super) const MAX_NATIVE_TAGS: usize = 256;
pub(super) const MAX_NATIVE_BYTES: usize = 128 * MAX_NATIVE_TAGS;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(in crate::gpu::native_pass::direct) enum NativeTag {
    Id(StoreId),
    Unformed(Unformed),
}

impl From<Result<StoreId, Unformed>> for NativeTag {
    fn from(value: Result<StoreId, Unformed>) -> Self {
        match value {
            Ok(id) => Self::Id(id),
            Err(reason) => Self::Unformed(reason),
        }
    }
}

pub(in crate::gpu::native_pass::direct) type NativeTags = BTreeSet<NativeTag>;

pub(super) fn legacy() -> NativeTags {
    BTreeSet::from([NativeTag::Unformed(Unformed::LegacyRecord)])
}

pub(super) fn encode(tags: &NativeTags) -> String {
    let mut text = String::new();
    for tag in tags {
        if !text.is_empty() {
            text.push(',');
        }
        write!(text, "{tag}").unwrap();
    }
    text
}

pub(super) fn decode(text: &str) -> Result<NativeTags, String> {
    let mut tags = BTreeSet::new();
    for item in text.split(',') {
        if tags.len() == MAX_NATIVE_TAGS
            || !tags.insert(NativeTag::parse(item).ok_or("invalid shader store id")?)
        {
            return Err("duplicate shader store id or shader store id limit reached".into());
        }
    }
    Ok(tags)
}

fn reason_name(reason: Unformed) -> &'static str {
    match reason {
        Unformed::LegacyRecord => "legacy_record",
        Unformed::RegisteredLayout => "registered_layout",
        Unformed::RegisteredBytes => "registered_bytes",
        Unformed::VertexHeader => "vertex_header",
        Unformed::PixelHeader => "pixel_header",
        Unformed::ColorCount => "color_count",
        Unformed::MrtClass => "mrt_class",
        Unformed::EarlyOk => "early_ok",
        Unformed::EarlyOkPresetWrites => "early_ok_preset_writes",
        Unformed::EarlyOkProgramExports => "early_ok_program_exports_differ",
        Unformed::EarlyOkWitnessDiffers => "early_ok_witness_differs",
        Unformed::ShaderControlWitnessDiffers => "shader_control_witness_differs",
        Unformed::CodeChanged => "code_changed",
        Unformed::CodeCapacity => "code_capacity",
    }
}

fn parse_reason(text: &str) -> Option<Unformed> {
    [
        Unformed::LegacyRecord,
        Unformed::RegisteredLayout,
        Unformed::RegisteredBytes,
        Unformed::VertexHeader,
        Unformed::PixelHeader,
        Unformed::ColorCount,
        Unformed::MrtClass,
        Unformed::EarlyOk,
        Unformed::EarlyOkPresetWrites,
        Unformed::EarlyOkProgramExports,
        Unformed::EarlyOkWitnessDiffers,
        Unformed::ShaderControlWitnessDiffers,
        Unformed::CodeChanged,
        Unformed::CodeCapacity,
    ]
    .into_iter()
    .find(|&reason| reason_name(reason) == text)
}

impl fmt::Display for NativeTag {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let id = match self {
            Self::Unformed(reason) => return write!(f, "unformed:{}", reason_name(*reason)),
            Self::Id(id) => id,
        };
        write!(
            f,
            "k1:{:016x}:{:016x}:{}:",
            id.vs,
            id.ps.map_or(0, NonZeroU64::get),
            u8::from(id.spec.vertex.wave64)
        )?;
        match id.spec.vertex.instance_location {
            Some(slot) => write!(f, "{slot}:")?,
            None => f.write_str("-:")?,
        }
        match id.spec.pixel {
            Some(ps) => write!(
                f,
                "{}.{:08x}.{:08x}.{}.{:x}.{:x}:",
                u8::from(ps.wave64),
                ps.input_addr,
                ps.export_formats,
                u8::from(ps.early_tests),
                ps.depth_export_format,
                ps.export_control
            )?,
            None => f.write_str("-:")?,
        }
        if let Some(slots) = id.spec.mrt_class {
            for slot in slots {
                f.write_char(match slot {
                    None => '-',
                    Some(MrtClass::Float) => 'f',
                    Some(MrtClass::Uint) => 'u',
                    Some(MrtClass::Sint) => 'i',
                })?;
            }
        } else {
            f.write_char('-')?;
        }
        write!(
            f,
            ":{}",
            match id.spec.early_ok {
                Some(true) => "1",
                Some(false) => "0",
                None => "-",
            }
        )
    }
}

impl NativeTag {
    fn parse(text: &str) -> Option<Self> {
        if let Some(reason) = text.strip_prefix("unformed:") {
            return parse_reason(reason).map(Self::Unformed);
        }
        let mut fields = text.split(':');
        if fields.next()? != "k1" {
            return None;
        }
        let vs_hash = NonZeroU64::new(u64::from_str_radix(fields.next()?, 16).ok()?)?;
        let ps_hash = NonZeroU64::new(u64::from_str_radix(fields.next()?, 16).ok()?);
        let wave64 = bit(fields.next()?)?;
        let instance_location = match fields.next()? {
            "-" => None,
            slot => Some(slot.parse::<u8>().ok().filter(|&slot| slot < 32)?),
        };
        let vs = RegisteredStage {
            content: vs_hash,
            ps_shader_control: None,
            inputs: HeaderInputs::Vertex(VertexInputs {
                wave64,
                instance_location,
            }),
        };
        let ps = match (ps_hash, fields.next()?) {
            (None, "-") => None,
            (Some(content), fields) => {
                let mut ps = fields.split('.');
                let wave64 = bit(ps.next()?)?;
                let input_addr = u32::from_str_radix(ps.next()?, 16).ok()?;
                let export_formats = u32::from_str_radix(ps.next()?, 16).ok()?;
                let early_tests = bit(ps.next()?)?;
                let depth_export_format = u8::from_str_radix(ps.next()?, 16)
                    .ok()
                    .filter(|&n| n <= 0xf)?;
                let export_control = u16::from_str_radix(ps.next()?, 16)
                    .ok()
                    .filter(|&n| n & !0x187 == 0)?;
                if ps.next().is_some() {
                    return None;
                }
                Some(RegisteredStage {
                    content,
                    ps_shader_control: None,
                    inputs: HeaderInputs::Pixel(PixelInputs {
                        wave64,
                        input_addr,
                        export_formats,
                        early_tests,
                        depth_export_format,
                        export_control,
                    }),
                })
            }
            _ => return None,
        };
        let (color_count, mrt) = match fields.next()? {
            "-" => (0, None),
            classes if classes.len() == 8 => {
                let mut slots = [None; 8];
                for (slot, value) in slots.iter_mut().zip(classes.bytes()) {
                    *slot = match value {
                        b'-' => None,
                        b'f' => Some(MrtClass::Float),
                        b'u' => Some(MrtClass::Uint),
                        b'i' => Some(MrtClass::Sint),
                        _ => return None,
                    };
                }
                (slots.iter().flatten().count() as u8, Some(slots))
            }
            _ => return None,
        };
        let early_ok = match fields.next()? {
            "-" => None,
            value => Some(bit(value)?),
        };
        let tag = Self::Id(StoreId::new(vs, ps, Some(color_count), mrt, early_ok.ok_or(Unformed::EarlyOk)).ok()?);
        (fields.next().is_none() && tag.to_string() == text).then_some(tag)
    }
}

fn bit(value: &str) -> Option<bool> {
    match value {
        "0" => Some(false),
        "1" => Some(true),
        _ => None,
    }
}
