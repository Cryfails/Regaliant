//! Registration data and shader store ids shared by capture and C2.

use std::num::NonZeroU64;
use std::ops::Range;
use rdna::translate::PsInput;
use crate::gpu::native_frame::stagedecode::{
    pixel_input_total, pixel_primitive_input_count, primitive_input_default, ps_input_of, PRIM_INTERP_CONTROL_UNRECORDED,
    PRIM_INTERP_PRODUCER_UNSUPPORTED, PS_IN_CONTROL_COUNT, PS_VERTEX_INPUT_COUNT_MASK,
};

#[derive(Clone, Copy)]
pub(super) struct Fnv(u64);

impl Fnv {
    pub(super) fn new() -> Self {
        Self(0xcbf29ce484222325)
    }

    pub(super) fn bytes(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0 ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
    }

    pub(super) fn u32(&mut self, value: u32) {
        self.bytes(&value.to_le_bytes());
    }

    pub(super) fn u64(&mut self, value: u64) {
        self.bytes(&value.to_le_bytes());
    }

    pub(super) fn finish(self) -> u64 {
        self.0
    }
}

/// The native binary store identity includes declarations the device can accept even when they do not
/// change translation modes (for example, SampleRateShading). Guest program ids stay device independent.
pub(super) fn device_key(modes: u64, offer: &crate::gpu::offer::Offer, enabled: &[u8]) -> u64 {
    let (capabilities, subgroup_operations, subgroup_stages, quad_all_stages) = offer.shader_capability_key();
    let mut hash = Fnv::new();
    hash.bytes(b"native shader offer v2");
    hash.u64(modes);
    hash.u64(capabilities);
    hash.u32(subgroup_operations);
    hash.u32(subgroup_stages);
    hash.u32(u32::from(quad_all_stages));
    hash.bytes(enabled);
    hash.finish()
}

/// FNV-1a64 over the two u32 little-endian lengths, then the exact header
/// and code bytes. Read the header before AGC relocates it. Code includes
/// the entire registered extent, even bytes after the last instruction.
pub(crate) fn content_hash(
    header: Range<u64>,
    code: Range<u64>,
    mut read: impl FnMut(u64, &mut [u8]) -> Option<()>,
) -> Option<NonZeroU64> {
    let mut hash = Fnv::new();
    for range in [&header, &code] {
        hash.u32(range.end.checked_sub(range.start)?.try_into().ok()?);
    }
    let mut scratch = [0; 4096];
    for range in [header, code] {
        let mut at = range.start;
        while at < range.end {
            let count = (range.end - at).min(scratch.len() as u64) as usize;
            let bytes = &mut scratch[..count];
            read(at, bytes)?;
            hash.bytes(bytes);
            at += count as u64;
        }
    }
    NonZeroU64::new(hash.finish())
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct VertexInputs {
    pub(crate) wave64: bool,
    /// Header user-data slot (0 through 31), as decoded by the title.
    pub(crate) instance_location: Option<u8>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct PixelInputs {
    pub(crate) wave64: bool,
    pub(crate) input_addr: u32,
    pub(crate) export_formats: u32,
    pub(crate) early_tests: bool,
    pub(crate) depth_export_format: u8,
    pub(crate) export_control: u16,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum HeaderInputs {
    Vertex(VertexInputs),
    Pixel(PixelInputs),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct RegisteredStage {
    pub(crate) content: NonZeroU64,
    pub(crate) inputs: HeaderInputs,
    /// The shader object's 0x203 pair, separate from the shader store id.
    pub(crate) ps_shader_control: Option<u32>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum Unformed {
    LegacyRecord,
    RegisteredLayout,
    RegisteredBytes,
    VertexHeader,
    PixelHeader,
    CodeChanged,
    CodeCapacity,
    /// A saved frame (no game): the header was relocated before the save, so the registered
    /// bytes the content hash is taken over cannot be read again (lane F1).
    SavedFrame,
    /// A record made from the game's own shader files (`store::wholeset`): no draw and no saved frame. Its render target
    /// classes are enumerated explicitly (one record per class of each export the format leaves untyped), not read from a draw.
    GameFile,
}

impl RegisteredStage {
    /// Read at the registry stamp before relocation, then publish only after
    /// successful registration. The supplied reader checks mapping and bounds.
    pub(crate) fn read(
        h: u64,
        code: u64,
        read: impl FnMut(u64, &mut [u8]) -> Option<()>,
    ) -> Result<Self, Unformed> {
        Self::read_with_code(h, code, read, None, |_, _, _| Some(()))
    }

    pub(super) fn read_with_code(
        h: u64,
        code: u64,
        mut read: impl FnMut(u64, &mut [u8]) -> Option<()>,
        mut hashed: Option<&mut u64>,
        mut witness: impl FnMut(usize, usize, &[u8]) -> Option<()>,
    ) -> Result<Self, Unformed> {
        let mut prefix = [0; 0x60];
        read(h, &mut prefix).ok_or(Unformed::RegisteredBytes)?;
        let header_size = u64::from(word(&prefix, 0x40));
        let code_size = u64::from(word(&prefix, 0x44));
        if word(&prefix, 0) != 0x34333231
            || word(&prefix, 4) != 0x18
            || prefix[0x10..0x18] != [0; 8]
            || !(0x60..=64 * 1024).contains(&header_size)
            || !(4..=256 * 1024).contains(&code_size)
            || code & 0xff != 0
            || code.checked_add((code_size + 255) & !255) != Some(h)
        {
            return Err(Unformed::RegisteredLayout);
        }
        let header_end = h
            .checked_add(header_size)
            .ok_or(Unformed::RegisteredLayout)?;
        let code_end = code
            .checked_add(code_size)
            .ok_or(Unformed::RegisteredLayout)?;
        let mut section = |field: usize, dst: &mut [u8]| {
            let offset = u64::from_le_bytes(prefix[field..field + 8].try_into().unwrap());
            if offset == 0 {
                return None;
            }
            let address = h.checked_add(field as u64)?.checked_add(offset)?;
            if address < h + 0x60 || address.checked_add(dst.len() as u64)? > header_end {
                return None;
            }
            read(address, dst)
        };
        // Stage 2 is the vertex stage's object, 6 the geometry stage's (ES+GS merged, the same header layout: its VGT_SHADER_STAGES_EN pair, wave size and
        // start-instance modifier; the geometry stage has no start-instance slot, which `wholeset` checks).
        let (inputs, ps_shader_control) = match prefix[0x5a] {
            2 | 6 => {
                let mut specials = [0; 0x30];
                if prefix[0x58..0x5a] != [0x30, 0]
                    || section(0x28, &mut specials).is_none()
                    || word(&specials, 8) != 0x2d5
                {
                    return Err(Unformed::VertexHeader);
                }
                let modifier = u64::from_le_bytes(specials[0x18..0x20].try_into().unwrap());
                (HeaderInputs::Vertex(VertexInputs {
                    wave64: word(&specials, 0xc) & (1 << 22) == 0,
                    instance_location: (modifier & 0x14 == 4)
                        .then_some(((modifier >> 19) & 31) as u8),
                }), None)
            }
            1 => {
                let mut registers = [0; 255 * 8];
                let pairs = &mut registers[..usize::from(prefix[0x5b]) * 8];
                section(0x18, pairs).ok_or(Unformed::PixelHeader)?;
                let dsc = unique_register(pairs, DB_SHADER_CONTROL_PAIR).ok_or(Unformed::PixelHeader)?;
                (HeaderInputs::Pixel(pixel_inputs(pairs, dsc).ok_or(Unformed::PixelHeader)?), Some(dsc))
            }
            _ => return Err(Unformed::RegisteredLayout),
        };
        let mut full = true;
        let content = content_hash(h..header_end, code..code_end, |at, bytes| {
            read(at, bytes)?;
            if at < h && witness(code_size as usize, (at - code) as usize, bytes).is_none() {
                full = false;
                return None;
            }
            if let Some(total) = hashed.as_deref_mut() { *total += bytes.len() as u64; }
            Some(())
        });
        let content = content.ok_or(if full {
            Unformed::RegisteredBytes
        } else {
            Unformed::CodeCapacity
        })?;
        Ok(Self { content, inputs, ps_shader_control })
    }
}

fn word(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

const DB_SHADER_CONTROL_PAIR: u32 = 0x203;
/// PA_CL_VS_OUT_CNTL (0x2881C), as a pair id: (address - 0x28000) / 4.
const PA_CL_VS_OUT_CNTL_PAIR: u32 = 0x207;
/// SPI_VS_OUT_CONFIG (0x286C4), as a pair id: (address - 0x28000) / 4.
const SPI_VS_OUT_CONFIG_PAIR: u32 = 0x1b1;
const SPI_PS_IN_CONTROL_PAIR: u32 = 0x1b6;
const SPI_BARYC_CNTL_PAIR: u32 = 0x1b8;
const SPI_PS_INPUT_CNTL_0_PAIR: u32 = 0x191;
const EXPORT_CONTROL_MASK: u32 = 0x187;

fn unique_register(pairs: &[u8], id: u32) -> Option<u32> {
    let mut values = pairs.chunks_exact(8).filter(|p| word(p, 0) == id);
    let value = word(values.next()?, 4);
    values.next().is_none().then_some(value)
}

fn pixel_inputs(pairs: &[u8], depth: u32) -> Option<PixelInputs> {
    let register = |id| unique_register(pairs, id);
    Some(PixelInputs {
        wave64: register(SPI_PS_IN_CONTROL_PAIR)? & (1 << 15) == 0,
        input_addr: register(0x1b4)?,
        export_formats: register(0x1c5)?,
        early_tests: depth & (1 << 12) != 0,
        depth_export_format: (register(0x1c4)? & 0xf) as u8,
        export_control: (depth & EXPORT_CONTROL_MASK) as u16,
    })
}

fn recorded_pairs(header: &[u8]) -> Option<&[u8]> {
    let count = usize::from(*header.get(0x1b)?);
    header.get(0x1e..0x1e + 8 * count)
}

/// Read the CX pairs saved by Header::snapshot after the 0x40..0x5e prefix.
pub(super) fn recorded_shader_control(header: &[u8]) -> Option<u32> {
    unique_register(recorded_pairs(header)?, DB_SHADER_CONTROL_PAIR)
}

/// The vertex stage's PA_CL_VS_OUT_CNTL as its header records it (the layout of its position exports, `rdna::translate::posexport`);
/// `None` when the header has no such pair or two.
pub(super) fn recorded_vs_out(header: &[u8]) -> Option<u32> {
    unique_register(recorded_pairs(header)?, PA_CL_VS_OUT_CNTL_PAIR)
}

/// SPI_VS_OUT_CONFIG of a vertex header (pair 0x1b1): VS_EXPORT_COUNT bits 5:1 and PRIM_EXPORT_COUNT bits 12:8 (Mesa gfx103.json). `None`
/// where the header has no such pair or two. Read by the whole-game census (`covscan3`) and by the store's one-form rule for the
/// producer's per-primitive parameter count (`prim_export_count_of`); no draw path reads this record.
pub(super) fn recorded_vs_out_config(header: &[u8]) -> Option<u32> {
    unique_register(recorded_pairs(header)?, SPI_VS_OUT_CONFIG_PAIR)
}

pub(super) fn recorded_pixel_inputs(header: &[u8]) -> Option<PixelInputs> {
    recorded_pixel_inputs_with_control(header).map(|(inputs, _)| inputs)
}

pub(super) fn recorded_pixel_inputs_with_control(header: &[u8]) -> Option<(PixelInputs, u32)> {
    let pairs = recorded_pairs(header)?;
    let shader = unique_register(pairs, DB_SHADER_CONTROL_PAIR)?;
    Some((pixel_inputs(pairs, shader)?, shader))
}

/// Every interpolator declared by the shader header needs its own CX pair.
pub(super) fn recorded_ps_input_controls(header: &[u8]) -> Option<Vec<PsInput>> {
    let pairs = recorded_pairs(header)?;
    let count = pixel_input_total(unique_register(pairs, SPI_PS_IN_CONTROL_PAIR)?);
    if count > 32 {
        return None;
    }
    (0..count).map(|index| {
        let control = unique_register(pairs, SPI_PS_INPUT_CNTL_0_PAIR + index)?;
        crate::gpu::native_frame::stagedecode::ps_input_of(control)
    }).collect()
}

/// The stage's semantic words saved after its register pairs (record P004, Header::read
/// in capture.rs): PS input words for a pixel header, VS output words for a vertex header.
/// `None` when the header does not carry them (a P003 header with a nonempty array).
pub(crate) fn recorded_semantics(header: &[u8]) -> Option<Vec<u32>> {
    let half = |at: usize| Some(u16::from_le_bytes(header.get(at..at + 2)?.try_into().ok()?));
    let count = match *header.get(0x1a)? {
        1 => u32::from_le_bytes(header.get(0x10..0x14)?.try_into().ok()?) as usize,
        2 => usize::from(half(0x16)?),
        _ => return None,
    };
    let pairs = usize::from(*header.get(0x1b)?) + usize::from(*header.get(0x1c)?);
    let words = header.get(0x1e + 8 * pairs..)?;
    (words.len() == 4 * count).then(|| words.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect())
}

/// The registered SPI_PS_INPUT_CNTL_<i> values as raw words, one slot per declared interpolator
/// (`None`: that pair is absent, which is allowed). The outer `Ok(None)`: the header has no
/// SPI_PS_IN_CONTROL pair at all. `Err`: that pair is duplicated, declares more than 32
/// interpolators, a SPI_PS_INPUT_CNTL_<i> pair is duplicated, or one is present with i at or
/// above the declared count.
pub(super) fn recorded_ps_input_raw_controls(header: &[u8]) -> Result<Option<Vec<Option<u32>>>, ()> {
    let pairs = recorded_pairs(header).ok_or(())?;
    let find = |id: u32| {
        let mut values = pairs.chunks_exact(8).filter(|p| word(p, 0) == id).map(|p| word(p, 4));
        (values.next(), values.next())
    };
    let control = match find(SPI_PS_IN_CONTROL_PAIR) {
        (None, _) => return Ok(None),
        (Some(_), Some(_)) => return Err(()),
        (Some(control), None) => control,
    };
    let count = pixel_input_total(control);
    if count > 32 {
        return Err(());
    }
    let mut controls = Vec::with_capacity(count as usize);
    for index in 0..32 {
        match find(SPI_PS_INPUT_CNTL_0_PAIR + index) {
            (_, Some(_)) => return Err(()),
            (Some(control), None) if index < count => controls.push(Some(control)),
            (Some(_), None) => return Err(()),
            (None, None) if index < count => controls.push(None),
            (None, None) => {}
        }
    }
    Ok(Some(controls))
}

/// SPI_PS_IN_CONTROL of a pixel header (pair 0x1b6), `None` where the header registers none or two. Read by the whole-game census
/// (`covscan3`: the NUM_PRIM_INTERP and OFFCHIP_PARAM_EN counts); no draw path reads it.
pub(super) fn recorded_ps_in_control(header: &[u8]) -> Option<u32> {
    unique_register(recorded_pairs(header)?, SPI_PS_IN_CONTROL_PAIR)
}

/// SPI_BARYC_CNTL of a pixel header (pair 0x1b8). `Ok(0)` where the shader object registers no such pair: the register is then at its
/// reset value (Mesa `ac_shadowed_regs.c` lists SPI_BARYC_CNTL as 0 in every default table), so the stage has the default input words.
/// `Err`: the pair is duplicated, which names no one value.
pub(super) fn recorded_baryc(header: &[u8]) -> Result<u32, ()> {
    let pairs = recorded_pairs(header).ok_or(())?;
    let mut values = pairs.chunks_exact(8).filter(|p| word(p, 0) == SPI_BARYC_CNTL_PAIR).map(|p| word(p, 4));
    let value = values.next().unwrap_or(0);
    if values.next().is_some() { Err(()) } else { Ok(value) }
}

/// The raw SPI_PS_INPUT_CNTL_<i> words a pixel header registers, one per declared interpolator, 0 where the pair is absent (an absent pair
/// names no CYL_WRAP, so none is carried). Empty where the header declares no SPI_PS_IN_CONTROL pair.
pub(super) fn recorded_ps_input_words(header: &[u8]) -> Vec<u32> {
    match recorded_ps_input_raw_controls(header) {
        Ok(Some(controls)) => controls.into_iter().map(|c| c.unwrap_or(0)).collect(),
        _ => Vec::new(),
    }
}

/// Validate the raw tail before it can contribute to a store recipe. An absent register
/// pair is not proof of a default, even if the shader has semantic inputs.
pub(super) fn recorded_primitive_input_defaults(header: &[u8]) -> Result<(), &'static str> {
    recorded_primitive_input_defaults_with(header, false)
}

/// `recorded_primitive_input_defaults` where the pair has a producer for the tail (`producer`: N22-PS4, `stagedecode::primitive_inputs_have_producer`): the
/// tail words are then the producer's controls, read by the pair's semantic link, and not the constants; the count and the recorded words are still checked.
pub(super) fn recorded_primitive_input_defaults_with(header: &[u8], producer: bool) -> Result<(), &'static str> {
    let Some(control) = recorded_ps_in_control(header) else { return Ok(()) };
    if pixel_primitive_input_count(control) == 0 {
        return Ok(());
    }
    if pixel_input_total(control) > 32 {
        return Err(PS_IN_CONTROL_COUNT);
    }
    let words = recorded_ps_input_raw_controls(header)
        .map_err(|()| PRIM_INTERP_CONTROL_UNRECORDED)?
        .ok_or(PRIM_INTERP_CONTROL_UNRECORDED)?;
    let vertex_count = (control & PS_VERTEX_INPUT_COUNT_MASK) as usize;
    for word in &words[vertex_count..] {
        if !primitive_input_default(word.ok_or(PRIM_INTERP_CONTROL_UNRECORDED)?) && !producer {
            return Err(PRIM_INTERP_PRODUCER_UNSUPPORTED);
        }
    }
    Ok(())
}

/// PS input controls by the game's own interpolant-mapping rule (agc::input_control)
/// over both saved arrays, with the raw 32-bit controls the rule gives. `None`: an array
/// was not saved. `Some(None)`: the arrays were saved but the count disagrees with
/// SPI_PS_IN_CONTROL or a control uses a field the translator's PsInput cannot carry
/// (FP16 halves).
pub(super) fn semantic_ps_input_controls(vs: &[u8], ps: &[u8]) -> Option<Option<(Vec<PsInput>, Vec<u32>)>> {
    let outputs = recorded_semantics(vs)?;
    let inputs = recorded_semantics(ps)?;
    Some((|| {
        let control = recorded_ps_in_control(ps)?;
        let count = pixel_input_total(control) as usize;
        let vertex_count = (control & PS_VERTEX_INPUT_COUNT_MASK) as usize;
        if count != inputs.len() || count > 32 {
            return None;
        }
        let tail = if vertex_count == count { None } else { Some(recorded_ps_input_raw_controls(ps).ok()??) };
        inputs.iter().enumerate().map(|(index, &input)| {
            // Only per-vertex inputs use the game's vertex semantic mapping. The command's raw
            // per-primitive default has no corresponding vertex location.
            if index >= vertex_count {
                let control = tail.as_ref()?.get(index).copied().flatten()?;
                return primitive_input_default(control).then(|| (ps_input_of(control).unwrap(), control));
            }
            let control = crate::hle::libs::agc::input_control(input, outputs.iter().copied());
            // The game's own interpolant-mapping rule writes parameters and constants only; the translator's input of a word is the draw's
            // rule (`stagedecode::ps_input_of`), so a passthrough word would be read as the draw reads it.
            (control & !0x73f == 0).then_some(()).and_then(|()| crate::gpu::native_frame::stagedecode::ps_input_of(control)).map(|input| (input, control))
        }).collect::<Option<Vec<_>>>().map(|both| both.into_iter().unzip())
    })())
}

/// Decoded effective write flags for the selected +911ab0 preset.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::gpu::native_pass) struct PresetWrites {
    pub z_write: bool,
    pub s_write: bool,
}

impl PresetWrites {
    /// The marks of the 32 preset bytes, by the claim's `part_writes` rule: `z_write = z_enable && z_write_bit`, `s_write = stencil_enable`.
    /// A selector with no mapping gives `None`; the stencil mask dwords are not read.
    pub(in crate::gpu::native_pass) fn from_preset(bytes: &[u8; 32]) -> Option<Self> {
        let preset = super::preset::decode_depth_stencil(bytes).ok()?;
        Some(Self { z_write: preset.z_enable && preset.z_write_bit, s_write: preset.stencil_enable })
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum MrtClass {
    Float,
    Uint,
    Sint,
}

impl MrtClass {
    pub(super) fn from_export(format: u8) -> Option<Self> {
        match format {
            4..=6 => Some(Self::Float),
            7 => Some(Self::Uint),
            8 => Some(Self::Sint),
            _ => None,
        }
    }

    /// The class of one exported slot. Formats 4 to 8 name their own type (`from_export`). The 32-bit export formats
    /// (SPI_SHADER_EX_FORMAT 1 = 32_R, 2 = 32_GR, 3 = 32_AR, 9 = 32_ABGR) pass the shader's bits with no conversion
    /// and name no type: the type is the render target's CB_COLORn_INFO.NUMBER_TYPE (4 = UINT, 5 = SINT), which a
    /// record made from a draw's own registers (`from_registers`) already holds as `mrt.class` (0 float, 1 sint,
    /// 2 uint). Without that, the class of these formats is unknown (None). A class above 2 is no class.
    pub(super) fn of_slot(mrt: rdna::translate::MrtSpec, from_registers: bool) -> Option<Self> {
        match mrt.export_format {
            1 | 2 | 3 | 9 if from_registers => match mrt.class {
                0 => Some(Self::Float),
                1 => Some(Self::Sint),
                2 => Some(Self::Uint),
                _ => None,
            },
            format => Self::from_export(format),
        }
    }

    pub(super) fn spec_value(self) -> u8 {
        match self { Self::Float => 0, Self::Uint => 2, Self::Sint => 1 }
    }

    pub(in crate::gpu) fn name(self) -> &'static str {
        match self { Self::Float => "float", Self::Uint => "uint", Self::Sint => "sint" }
    }
}

pub(crate) type MrtClasses = [Option<MrtClass>; 8];

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct NativeSpec {
    pub(crate) vertex: VertexInputs,
    pub(crate) pixel: Option<PixelInputs>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct StoreId {
    pub(crate) vs: NonZeroU64,
    pub(crate) ps: Option<NonZeroU64>,
    pub(crate) spec: NativeSpec,
}

impl StoreId {
    pub(crate) fn new(vs: RegisteredStage, ps: Option<RegisteredStage>) -> Result<Self, Unformed> {
        let HeaderInputs::Vertex(vertex) = vs.inputs else {
            return Err(Unformed::VertexHeader);
        };
        let pixel = ps.map(|ps| match ps.inputs {
            HeaderInputs::Pixel(pixel) => Ok(pixel),
            _ => Err(Unformed::PixelHeader),
        }).transpose()?;
        Ok(Self { vs: vs.content, ps: ps.map(|ps| ps.content), spec: NativeSpec { vertex, pixel } })
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn native_store_device_key_changes_with_capabilities_and_subgroup_permissions() {
        use crate::gpu::offer::{Offer, Report};
        use ash::vk;

        let report = Report::everything();
        let key = |r| super::device_key(31, &Offer::from_report(r), b"enabled");
        let original = key(report.clone());
        let changes: &[fn(&mut Report)] = &[
            |r| r.features.sample_rate_shading = false,
            |r| r.features.shader_float16 = false,
            |r| r.features.shader_resource_residency = false,
            |r| { r.extensions.remove("VK_EXT_fragment_shader_interlock"); },
            |r| r.limits.subgroup_supported_operations = vk::SubgroupFeatureFlags::BASIC,
            |r| r.limits.subgroup_supported_stages = vk::ShaderStageFlags::COMPUTE,
            |r| r.limits.subgroup_quad_operations_in_all_stages = false,
        ];
        for change in changes {
            let mut other = report.clone();
            change(&mut other);
            assert_ne!(key(other), original);
        }
        let mut same_offer = report;
        same_offer.name = "other name".into();
        same_offer.features.independent_blend = false;
        assert_eq!(key(same_offer), original);
    }
    use super::*;

    #[test]
    fn a_32_bit_export_takes_its_class_from_a_record_of_the_draws_own_registers() {
        use rdna::translate::MrtSpec;
        let slot = |export_format, class| MrtSpec { export_format, class, swz: 0 };
        assert_eq!(MrtClass::of_slot(slot(1, 2), true), Some(MrtClass::Uint));
        assert_eq!(MrtClass::of_slot(slot(1, 2), false), None);
        assert_eq!(MrtClass::of_slot(slot(7, 0), false), Some(MrtClass::Uint));
        assert_eq!(MrtClass::of_slot(slot(7, 0), true), Some(MrtClass::Uint));
        assert_eq!(MrtClass::of_slot(slot(9, 1), true), Some(MrtClass::Sint));
        assert_eq!(MrtClass::of_slot(slot(2, 0), true), Some(MrtClass::Float));
        assert_eq!(MrtClass::of_slot(slot(3, 2), true), Some(MrtClass::Uint));
        assert_eq!(MrtClass::of_slot(slot(1, 3), true), None);
        // Formats with no type and no 32-bit meaning stay unknown, with or without the registers.
        for format in [0u8, 10, 15] {
            assert_eq!(MrtClass::of_slot(slot(format, 2), true), None);
        }
    }

    #[test]
    fn registered_raw_input_controls_are_strict() {
        let header = |pairs: &[(u32, u32)]| {
            let mut bytes = vec![0; 0x1e];
            bytes[0x1b] = pairs.len() as u8;
            for (reg, value) in pairs {
                bytes.extend(reg.to_le_bytes());
                bytes.extend(value.to_le_bytes());
            }
            bytes
        };
        // No SPI_PS_IN_CONTROL pair at all: absent.
        assert_eq!(recorded_ps_input_raw_controls(&header(&[(0x203, 0)])), Ok(None));
        assert_eq!(recorded_ps_input_raw_controls(&header(&[])), Ok(None));
        // Zero interpolators: an empty set. Raw words come back whole, FP16 bits included.
        assert_eq!(recorded_ps_input_raw_controls(&header(&[(0x1b6, 1 << 15)])), Ok(Some(vec![])));
        assert_eq!(recorded_ps_input_raw_controls(&header(&[(0x1b6, 2), (0x192, 0x1800_0400), (0x191, 7)])),
            Ok(Some(vec![Some(7), Some(0x1800_0400)])));
        // A control that is absent is simply absent.
        assert_eq!(recorded_ps_input_raw_controls(&header(&[(0x1b6, 1)])), Ok(Some(vec![None])));
        assert_eq!(recorded_ps_input_raw_controls(&header(&[(0x1b6, 2), (0x191, 1)])), Ok(Some(vec![Some(1), None])));
        // Duplicated declaration, duplicated control, a control at or above the count, more than 32: refused.
        assert_eq!(recorded_ps_input_raw_controls(&header(&[(0x1b6, 0), (0x1b6, 0)])), Err(()));
        assert_eq!(recorded_ps_input_raw_controls(&header(&[(0x1b6, 1), (0x191, 1), (0x191, 1)])), Err(()));
        assert_eq!(recorded_ps_input_raw_controls(&header(&[(0x1b6, 2), (0x193, 1)])), Err(()));
        assert_eq!(recorded_ps_input_raw_controls(&header(&[(0x1b6, 1), (0x192, 1)])), Err(()));
        assert_eq!(recorded_ps_input_raw_controls(&header(&[(0x1b6, 33)])), Err(()));
    }

    #[test]
    fn registered_content_hash_test_vector() {
        let bytes = b"HDR\x01\x02\x03\x04";
        let read = |at: u64, dst: &mut [u8]| {
            let at = at as usize;
            dst.copy_from_slice(bytes.get(at..at + dst.len())?);
            Some(())
        };
        assert_eq!(
            content_hash(0..3, 3..7, read).unwrap().get(),
            0xd497abc40a578428
        );
        assert_ne!(
            content_hash(0..3, 3..6, read),
            content_hash(0..3, 3..7, read)
        );
    }

    #[test]
    fn registration_hashes_raw_header_and_complete_code() {
        const A: usize = 0x100;
        const H: usize = 0x200;
        let mut image = [0; H + 0x90];
        let put =
            |dst: &mut [u8], at, value: u32| dst[at..at + 4].copy_from_slice(&value.to_le_bytes());
        put(&mut image, H, 0x34333231);
        put(&mut image, H + 4, 0x18);
        put(&mut image, H + 0x28, 0x60 - 0x28);
        put(&mut image, H + 0x40, 0x90);
        put(&mut image, H + 0x44, 8);
        put(&mut image, H + 0x58, 0x0002_0030);
        put(&mut image, H + 0x68, 0x2d5);
        put(&mut image, H + 0x6c, 1 << 22);
        put(&mut image, H + 0x78, (17 << 19) | 4);
        put(&mut image, A, 0xbf81_0000);
        let sample = |image: &[u8]| {
            RegisteredStage::read(H as u64, A as u64, |at, dst| {
                let at = at as usize;
                dst.copy_from_slice(image.get(at..at + dst.len())?);
                Some(())
            })
            .unwrap()
        };
        let before = sample(&image);
        assert_eq!(
            before.inputs,
            HeaderInputs::Vertex(VertexInputs {
                wave64: false,
                instance_location: Some(17)
            })
        );
        image[A + 7] ^= 1;
        assert_ne!(sample(&image).content, before.content);
    }

    #[test]
    fn registers_decode_pixel_header_pairs() {
        // TRACE-5B's nine PS CX entries. Use a captured colour export format
        // and exercise all the defined depth/export bits.
        let entries = [
            (0x1c4u32, 0xf2u32),
            (0x1c5, 0x41111),
            (0x1b3, 0xffff),
            (0x1b4, 0x40021),
            (0x1b6, 0x1),
            (0x1b8, 0),
            (0x203, 0x1145),
            (0x8f, 0xffff),
            (0x310, 0),
        ];
        let mut registers: Vec<_> = entries
            .iter()
            .flat_map(|(reg, value)| reg.to_le_bytes().into_iter().chain(value.to_le_bytes()))
            .collect();
        let expected = PixelInputs {
            wave64: true,
            input_addr: 0x40021,
            export_formats: 0x41111,
            early_tests: true,
            depth_export_format: 2,
            export_control: 0x105,
        };
        let parse = |pairs: &[u8]| pixel_inputs(pairs, unique_register(pairs, DB_SHADER_CONTROL_PAIR)?);
        assert_eq!(parse(&registers), Some(expected));
        registers[4 * 8 + 5] |= 0x80;
        assert_eq!(
            parse(&registers),
            Some(PixelInputs {
                wave64: false,
                ..expected
            })
        );
        assert_eq!(parse(&registers[8..]), None);
        registers.extend_from_slice(&0x1b4u32.to_le_bytes());
        registers.extend_from_slice(&0x40021u32.to_le_bytes());
        assert_eq!(parse(&registers), None);
    }

    fn preset_bytes(depth_control: u32, stencil_control: u32) -> [u8; 32] {
        let mut bytes = [0; 32];
        bytes[4..8].copy_from_slice(&depth_control.to_le_bytes());
        bytes[0xc..0x10].copy_from_slice(&stencil_control.to_le_bytes());
        bytes
    }

    #[test]
    fn preset_writes_follow_the_claims_rule_over_a_depth_control_grid() {
        // The marks the claim holds against the live registers: packet/c2w.rs part_writes
        // (lines 803-808): [z_enable && z_write_bit, stencil_enable], that is
        // depth_control & 6 == 6 and depth_control & 1.
        for dctl in 0..0x400u32 {
            let expected = PresetWrites { z_write: dctl & 6 == 6, s_write: dctl & 1 != 0 };
            assert_eq!(PresetWrites::from_preset(&preset_bytes(dctl, 0)), Some(expected), "dctl {dctl:#x}");
        }
        // The stencil mask dwords play no part.
        let mut bytes = preset_bytes(0x7, 0);
        bytes[0x10..0x20].fill(0xff);
        assert_eq!(PresetWrites::from_preset(&bytes), Some(PresetWrites { z_write: true, s_write: true }));
    }

    #[test]
    fn preset_writes_refuse_an_unmapped_selector() {
        // Stencil op 2 (ONES) has no mapping: the front fail op always, the back one only when
        // the back face bit is set.
        assert_eq!(PresetWrites::from_preset(&preset_bytes(0x7, 2)), None);
        assert_eq!(PresetWrites::from_preset(&preset_bytes(0x7, 2 << 12)).map(|w| w.z_write), Some(true));
        assert_eq!(PresetWrites::from_preset(&preset_bytes(0x87, 2 << 12)), None);
    }

}
