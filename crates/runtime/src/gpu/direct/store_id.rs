//! Registration data and shader store ids shared by capture and C2.

use std::num::NonZeroU64;
use std::ops::Range;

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
    ColorCount,
    MrtClass,
    EarlyOk,
    EarlyOkPresetWrites,
    EarlyOkProgramExports,
    EarlyOkWitnessDiffers,
    ShaderControlWitnessDiffers,
    CodeChanged,
    CodeCapacity,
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
        let (inputs, ps_shader_control) = match prefix[0x5a] {
            2 => {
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
const EXPORT_CONTROL_MASK: u32 = 0x187;
const KILL_ENABLE: u32 = 0x40;

fn unique_register(pairs: &[u8], id: u32) -> Option<u32> {
    let mut values = pairs.chunks_exact(8).filter(|p| word(p, 0) == id);
    let value = word(values.next()?, 4);
    values.next().is_none().then_some(value)
}

fn pixel_inputs(pairs: &[u8], depth: u32) -> Option<PixelInputs> {
    let register = |id| unique_register(pairs, id);
    Some(PixelInputs {
        wave64: register(0x1b6)? & (1 << 15) == 0,
        input_addr: register(0x1b4)?,
        export_formats: register(0x1c5)?,
        early_tests: depth & (1 << 12) != 0,
        depth_export_format: (register(0x1c4)? & 0xf) as u8,
        export_control: (depth & EXPORT_CONTROL_MASK) as u16,
    })
}

/// Read the CX pairs saved by Header::snapshot after the 0x40..0x5e prefix.
pub(super) fn recorded_shader_control(header: &[u8]) -> Option<u32> {
    let count = usize::from(*header.get(0x1b)?);
    unique_register(header.get(0x1e..0x1e + 8 * count)?, DB_SHADER_CONTROL_PAIR)
}

/// The pixel object's own 0x203 pair supplies exports and KILL_ENABLE (RPERF-G220, G223).
pub(in crate::gpu::native_pass) fn native_early_ok(
    dsc: u32, a2m: bool, z_write: bool, s_write: bool, early_auto: bool,
) -> Result<bool, Unformed> {
    let may_kill = dsc & KILL_ENABLE != 0 || a2m;
    Ok(early_auto && dsc & EXPORT_CONTROL_MASK == 0 && (!may_kill || !(z_write || s_write)))
}

/// Decoded effective write flags for the selected +911ab0 preset.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(in crate::gpu::native_pass) struct PresetWrites {
    pub z_write: bool,
    pub s_write: bool,
}

impl PresetWrites {
    /// The marks of the 32 preset bytes, by the one rule capture, seal and claim share (the
    /// claim's `part_writes`): `z_write = z_enable && z_write_bit`, `s_write = stencil_enable`.
    /// A selector with no mapping gives `None`; the stencil mask dwords are not read.
    pub(in crate::gpu::native_pass) fn from_preset(bytes: &[u8; 32]) -> Option<Self> {
        let preset = super::preset::decode_depth_stencil(bytes).ok()?;
        Some(Self { z_write: preset.z_enable && preset.z_write_bit, s_write: preset.stencil_enable })
    }
}

/// Class P supplies MRTZ export presence from the retained shader instructions
/// (the same bytes are in the P003 record). The approved object word must
/// agree on export presence. KILL_ENABLE is supplied by that word.
pub(super) fn captured_early_ok(
    code: &[rdna::Inst], dsc: u32, writes: Option<PresetWrites>, early_auto: bool,
) -> Result<bool, Unformed> {
    let exports = code.iter().any(|i| i.enc == rdna::Enc::Exp && i.exp_target() == 8 && i.exp_en() != 0);
    if exports != (dsc & EXPORT_CONTROL_MASK != 0) {
        return Err(Unformed::EarlyOkProgramExports);
    }
    if !early_auto || exports { return Ok(false); }
    let may_kill = dsc & KILL_ENABLE != 0 || alpha_to_mask_reset()?;
    if !may_kill { return Ok(true); }
    let writes = writes.ok_or(Unformed::EarlyOkPresetWrites)?;
    Ok(!(writes.z_write || writes.s_write))
}

/// `captured_early_ok` for a seal: the registered 0x203 word and the preset's marks, without the
/// code-export check (the content hash binds the code capture checked; an export is in the word).
/// A word that can kill, or alpha to mask at reset, needs the marks: without them it is unformed.
pub(super) fn sealed_early_ok(dsc: u32, writes: Option<PresetWrites>, early_auto: bool) -> Result<bool, Unformed> {
    let a2m = alpha_to_mask_reset()?;
    let (z_write, s_write) = match writes {
        Some(writes) => (writes.z_write, writes.s_write),
        None if dsc & KILL_ENABLE != 0 || a2m => return Err(Unformed::EarlyOkPresetWrites),
        None => (false, false),
    };
    native_early_ok(dsc, a2m, z_write, s_write, early_auto)
}

pub(super) fn alpha_to_mask_reset() -> Result<bool, Unformed> {
    use super::record::{DEFAULTS, DefaultSource, DefaultState};
    match DEFAULTS[DefaultState::AlphaToCoverage as usize].source {
        DefaultSource::ConsoleReset { value, .. } => Ok(value & 1 != 0),
        _ => Err(Unformed::EarlyOk),
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum MrtClass {
    Float,
    Uint,
    Sint,
}

pub(crate) type MrtClasses = [Option<MrtClass>; 8];

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct NativeSpec {
    pub(crate) vertex: VertexInputs,
    pub(crate) pixel: Option<PixelInputs>,
    pub(crate) mrt_class: Option<MrtClasses>,
    pub(crate) early_ok: Option<bool>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct StoreId {
    pub(crate) vs: NonZeroU64,
    pub(crate) ps: Option<NonZeroU64>,
    pub(crate) spec: NativeSpec,
}

impl StoreId {
    /// None inputs are unreadable. R5 omits values the selected stages do
    /// not consume. The pixel hash is encoded as zero only when absent.
    pub(crate) fn new(
        vs: RegisteredStage,
        ps: Option<RegisteredStage>,
        color_count: Option<u8>,
        mrt_class: Option<MrtClasses>,
        early_ok: Result<bool, Unformed>,
    ) -> Result<Self, Unformed> {
        let HeaderInputs::Vertex(vertex) = vs.inputs else {
            return Err(Unformed::VertexHeader);
        };
        let (pixel, mrt_class, early_ok) = if let Some(ps) = ps {
            let HeaderInputs::Pixel(pixel) = ps.inputs else {
                return Err(Unformed::PixelHeader);
            };
            let early_ok = early_ok?;
            let mrt = match color_count {
                Some(0) => None,
                Some(count @ 1..=8) => Some(
                    mrt_class
                        .filter(|slots| slots.iter().flatten().count() == usize::from(count))
                        .ok_or(Unformed::MrtClass)?,
                ),
                _ => return Err(Unformed::ColorCount),
            };
            (Some(pixel), mrt, Some(early_ok))
        } else {
            (None, None, None)
        };
        Ok(Self {
            vs: vs.content,
            ps: ps.map(|stage| stage.content),
            spec: NativeSpec {
                vertex,
                pixel,
                mrt_class,
                early_ok,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    #[test]
    fn native_early_ok_matches_the_old_rule() {
        const DB_SHADER_CONTROL: u32 = 0x2880c;
        const DB_DEPTH_CONTROL: u32 = 0x28800;
        const DB_STENCILREFMASK: u32 = 0x28430;
        const DB_STENCILREFMASK_BF: u32 = 0x28434;
        const DB_STENCIL_CONTROL: u32 = 0x2842c;
        const DB_ALPHA_TO_MASK: u32 = 0x28b70;

        // The old-core formula, with the host tune supplied by the fixture.
        fn old_rule(ctx: &dyn Fn(u32) -> u32, early_auto: bool) -> bool {
            let dsc = ctx(DB_SHADER_CONTROL);
            let dctl = ctx(DB_DEPTH_CONTROL);
            let z_write = dctl & 6 == 6;
            let s_write = dctl & 1 != 0 && (ctx(DB_STENCILREFMASK) | ctx(DB_STENCILREFMASK_BF)) & 0x00FF_0000 != 0 && ctx(DB_STENCIL_CONTROL) & 0xFF_FFFF != 0;
            let exports = dsc & (0x7 | 0x3 << 7) != 0;
            let may_kill = dsc & (1 << 6) != 0 || ctx(DB_ALPHA_TO_MASK) & 1 != 0;
            early_auto && !exports && (!may_kill || !(z_write || s_write))
        }

        for flags in 0..16u32 {
            let dsc = ((flags & 1) << 6) | ((flags & 2) >> 1);
            let a2m = flags & 4 != 0;
            let writes = flags & 8 != 0;
            for (z_write, s_write) in [(writes, false), (false, writes)] {
                let ctx = |addr| match addr {
                    DB_SHADER_CONTROL => dsc,
                    DB_DEPTH_CONTROL => (if z_write { 6 } else { 0 }) | u32::from(s_write),
                    DB_STENCILREFMASK_BF if s_write => 1 << 16,
                    DB_STENCIL_CONTROL if s_write => 1,
                    DB_ALPHA_TO_MASK => u32::from(a2m),
                    _ => 0,
                };
                for early_auto in [false, true] {
                    let actual = native_early_ok(dsc, a2m, z_write, s_write, early_auto);
                    assert_eq!(actual, Ok(old_rule(&ctx, early_auto)));
                }
            }
        }
    }

    #[test]
    fn capture_forms_only_when_the_program_and_required_preset_inputs_are_available() {
        let code = rdna::decode_program(&[0xbf810000]).unwrap();
        assert_eq!(captured_early_ok(&code, 0x10, None, true), Ok(true));
        assert_eq!(captured_early_ok(&code, 0x50, None, true), Err(Unformed::EarlyOkPresetWrites));
        let no_writes = PresetWrites { z_write: false, s_write: false };
        let stencil = PresetWrites { s_write: true, ..no_writes };
        assert_eq!(captured_early_ok(&code, 0x50, Some(no_writes), true), Ok(true));
        assert_eq!(captured_early_ok(&code, 0x50, Some(stencil), true), Ok(false));
        assert_eq!(captured_early_ok(&code, 0x50, None, false), Ok(false));
        assert_eq!(captured_early_ok(&code, 0x11, None, true), Err(Unformed::EarlyOkProgramExports));
        let vertex = RegisteredStage { content: NonZeroU64::new(1).unwrap(), ps_shader_control: None,
            inputs: HeaderInputs::Vertex(VertexInputs { wave64: false, instance_location: None }) };
        let pixel = RegisteredStage { content: NonZeroU64::new(2).unwrap(), ps_shader_control: Some(0x50),
            inputs: HeaderInputs::Pixel(PixelInputs { wave64: false, input_addr: 0,
                export_formats: 0, early_tests: false, depth_export_format: 0, export_control: 0 }) };
        let form = |writes| StoreId::new(vertex, Some(pixel), Some(0), None, captured_early_ok(&code, 0x50, writes, true));
        assert_eq!(form(Some(stencil)).unwrap().spec.early_ok, Some(false));
        assert_eq!(form(None), Err(Unformed::EarlyOkPresetWrites));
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

    #[test]
    fn a_kill_pixel_stage_forms_an_id_per_preset_and_refuses_without_one() {
        let code = rdna::decode_program(&[0xbf810000]).unwrap();
        let vertex = RegisteredStage { content: NonZeroU64::new(1).unwrap(), ps_shader_control: None,
            inputs: HeaderInputs::Vertex(VertexInputs { wave64: false, instance_location: None }) };
        let pixel = RegisteredStage { content: NonZeroU64::new(2).unwrap(), ps_shader_control: Some(0x50),
            inputs: HeaderInputs::Pixel(PixelInputs { wave64: false, input_addr: 0,
                export_formats: 0, early_tests: false, depth_export_format: 0, export_control: 0 }) };
        let form = |writes| StoreId::new(vertex, Some(pixel), Some(0), None, captured_early_ok(&code, 0x50, writes, true));
        let read_only = PresetWrites::from_preset(&preset_bytes(0, 0));
        let depth_write = PresetWrites::from_preset(&preset_bytes(6, 0));
        let (a, b) = (form(read_only).unwrap(), form(depth_write).unwrap());
        assert_eq!((a.spec.early_ok, b.spec.early_ok), (Some(true), Some(false)));
        assert_ne!(a, b, "two presets for one pair are two ids");
        assert_eq!(form(None), Err(Unformed::EarlyOkPresetWrites));
    }

    #[test]
    fn r5_omits_only_unconsumed_values() {
        let vs = RegisteredStage {
            content: NonZeroU64::new(11).unwrap(),
            ps_shader_control: None,
            inputs: HeaderInputs::Vertex(VertexInputs {
                wave64: true,
                instance_location: Some(0),
            }),
        };
        let ps = RegisteredStage {
            content: NonZeroU64::new(22).unwrap(),
            ps_shader_control: Some(0),
            inputs: HeaderInputs::Pixel(PixelInputs {
                wave64: false,
                input_addr: 1,
                export_formats: 1,
                early_tests: false,
                depth_export_format: 0,
                export_control: 0,
            }),
        };
        let mut classes = [None; 8];
        classes[2] = Some(MrtClass::Float);
        let null = StoreId::new(vs, None, Some(0), None, Err(Unformed::EarlyOk)).unwrap();
        assert_eq!(null.spec.mrt_class, None);
        assert_eq!(null.spec.early_ok, None);
        assert_eq!(
            null,
            StoreId::new(vs, None, None, Some(classes), Ok(true)).unwrap()
        );
        let depth = StoreId::new(vs, Some(ps), Some(0), Some(classes), Ok(false)).unwrap();
        assert_eq!(depth.spec.mrt_class, None);
        assert_eq!(depth.spec.early_ok, Some(false));
        assert_eq!(
            StoreId::new(vs, Some(ps), Some(0), None, Err(Unformed::EarlyOk)),
            Err(Unformed::EarlyOk)
        );
        assert_eq!(
            StoreId::new(vs, Some(ps), Some(1), None, Ok(false)),
            Err(Unformed::MrtClass)
        );
        assert_eq!(
            StoreId::new(vs, Some(ps), Some(1), Some(classes), Ok(true))
                .unwrap()
                .spec
                .mrt_class,
            Some(classes)
        );
    }
}
