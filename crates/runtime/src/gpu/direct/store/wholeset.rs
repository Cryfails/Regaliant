//! The whole-game shader store, built from the game's own shader bundles (lane ss).
//!
//! Nothing here reads a draw or a saved frame. The bundles (`.csdr`) hold each program's code and its 0x130-byte
//! shader object, laid out as the game registers them (`sceAgcCreateShader` relocates the object's pointers; in the
//! file they are offsets from their own address). `BundleReader` takes the bytes exactly as the file has them, so the
//! registered content hash (`store_id::content_hash`) is a function of the file alone.
//!
//! * `read_bundle`: a bundle's programs, by stage. Every offset is bounds checked; a bundle that does not fit is
//!   named (`bundle_*`), never guessed.
//! * `ObjectView`: what a shader object says (its saved header in the form the records carry, the shader store id's
//!   inputs, the user SGPR count of its RSRC2 pair).
//! * `Facts`: what a stage's code asks of the variant enumerator (images, formatted buffers, exported slots).
//! * `enumerate`: the variants of a stage's resource facts (`VariantEnumerator`): one rule per field over the values
//!   the source defines; a value with no proven route is a named refusal.
//!
//! The pairs a draw can name are the neighbour vertex and pixel programs of the bundles (the material bundles list a
//! vertex program and its pixel program next to each other). That is the game's own data and it does not prove those
//! are the only pairs the game draws: a draw whose pair is not in the set is a named miss (`pair_not_in_set`).

use super::super::store_id::{
    HeaderInputs, MrtClass, PixelInputs, RegisteredStage, StoreId, VertexInputs, content_hash, recorded_pixel_inputs,
};
use super::normalize_header;
use crate::gpu::shaders::hash_words;
use rdna::translate::{ImageDim, NumClass, ResSpec};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Stage numbers of a bundle entry (the second word of its table row): 0 compute, 1 pixel, 2 vertex (the NGG stage).
pub(super) const BUNDLE_COMPUTE: u32 = 0;
pub(super) const BUNDLE_PIXEL: u32 = 1;
pub(super) const BUNDLE_VERTEX: u32 = 2;

/// SPI_SHADER_PGM_LO_ES (the NGG stage) and SPI_SHADER_PGM_LO_PS as the objects' SH pairs name them (the same numbers
/// `fromsave` and `agc::program_register` have).
const NGG_PGM_LO: u32 = 0xC8;
const PS_PGM_LO: u32 = 0x8;
/// The SH pair of SPI_SHADER_PGM_RSRC2_GS (0x1a2b of `gc_10_3_0_offset.h`) and of SPI_SHADER_PGM_RSRC2_PS (0x19ab), as
/// SH dword indices: `mm + 0x1260 - 0x2c00` (`stagedecode::sh_index`).
const GS_RSRC2_PAIR: u32 = 0x8b;
const PS_RSRC2_PAIR: u32 = 0x0b;
/// The SH pairs of SPI_SHADER_PGM_RSRC1_GS and SPI_SHADER_PGM_RSRC1_PS: the register before each RSRC2 (the SPI_SHADER_PGM block is
/// LO, HI, RSRC1, RSRC2: `PS_PGM_LO` 0x8, RSRC2_PS 0x0b; Mesa gfx103 byte offsets 0xB028 and 0xB02C, 0xB228 and 0xB22C).
const GS_RSRC1_PAIR: u32 = 0x8a;
const PS_RSRC1_PAIR: u32 = 0x0a;

/// One program of a bundle, as the file has it.
#[derive(Clone)]
pub(super) struct RawStage {
    pub kind: u32,
    /// The registered code bytes (`code_size` of the object), padding after the last instruction included.
    pub code: Vec<u8>,
    /// The shader object, exactly `header_size` bytes.
    pub object: Vec<u8>,
}

fn rd32(b: &[u8], at: usize) -> Option<u32> {
    b.get(at..at.checked_add(4)?).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]))
}

fn rd64(b: &[u8], at: usize) -> Option<u64> {
    b.get(at..at.checked_add(8)?).map(|x| u64::from_le_bytes(x.try_into().unwrap()))
}

/// The programs of a bundle: its header (a word, the program count), then five words a program (stage, flag, code bytes,
/// object bytes, the code's offset from that last word). Each program's code is followed by its object.
pub(super) fn read_bundle(b: &[u8]) -> Result<Vec<RawStage>, &'static str> {
    let n = rd32(b, 4).ok_or("bundle_header")?;
    if n == 0 || n > 64 {
        return Err("bundle_count");
    }
    let mut out = Vec::with_capacity(n as usize);
    for i in 0..n as usize {
        let e = 8 + 20 * i;
        let (kind, size, meta, off) = (
            rd32(b, e).ok_or("bundle_table")?, rd32(b, e + 8).ok_or("bundle_table")?,
            rd32(b, e + 12).ok_or("bundle_table")?, rd32(b, e + 16).ok_or("bundle_table")?,
        );
        let at = e.checked_add(16).and_then(|x| x.checked_add(off as usize)).ok_or("bundle_range")?;
        let mid = at.checked_add(size as usize).ok_or("bundle_range")?;
        let end = mid.checked_add(meta as usize).ok_or("bundle_range")?;
        let (code, object) = (b.get(at..mid).ok_or("bundle_range")?, b.get(mid..end).ok_or("bundle_range")?);
        out.push(RawStage { kind, code: code.to_vec(), object: object.to_vec() });
    }
    Ok(out)
}

/// What a stage's object says. Every field has a source: the registration reader (`RegisteredStage::read`, the game's own
/// layout checks) for the shader store id's inputs, the object's own pairs for the rest.
#[derive(Clone)]
pub(super) struct ObjectView {
    /// The header as the records carry it (`capture::Header::read`): the 0x1e prefix, the CX then SH pairs with the
    /// program address pair cleared, the stage's semantic words.
    pub header: Vec<u8>,
    pub registered: RegisteredStage,
    /// The stage's user data dword count (its RSRC2 pair's USER_SGPR and USER_SGPR_MSB fields, `stagedecode::user_count`).
    pub user_sgprs: u16,
    /// The RSRC2 pair's bits the stage's spec carries (`Spec::cs_rsrc2`), the rest of the word cleared: TRAP_PRESENT (`rdna::translate::RSRC2_TRAP_PRESENT`),
    /// for an NGG stage also OC_LDS_EN (`rdna::translate::RSRC2_NGG_OC_LDS_EN`), and for a pixel stage also the two POPS collision loads (`rdna::translate::RSRC2_PS_BITS`).
    pub trap_present: u32,
    /// The stage's own float mode, from the RSRC1 pair of its header (`rdna::translate::floatmode`).
    pub float_mode: rdna::translate::floatmode::FloatMode,
    /// The stage's own VGPR allocation, the VGPRS field of the same RSRC1 pair (`rdna::translate::Spec::vgprs`).
    pub vgprs: u8,
    /// The stage's RSRC2 SHARED_VGPR_CNT ([31:28], `rdna::vgprs::Allocation::shared`).
    pub shared_vgprs: u8,
    /// A vertex-kind object whose GS RSRC2 has OC_LDS_EN: the NGG passthrough form of a tessellation evaluation (domain) program. RDNA 2 ISA 3.12.2
    /// (GS: "OC_LDS_EN enables the off-chip LDS base SGPR") and Mesa `radv_postprocess_config` (RADV sets it only for tessellation evaluation): the
    /// program's one stored form is the tessellation evaluation stage (`build_program`), never the vertex stage (G254).
    pub domain: bool,
    /// A geometry stage (object stage 6, `Stage::MeshGs`): the class of primitive it emits (`VGT_GS_OUT_PRIM_TYPE` of its header). `trap_present` then holds
    /// the bits of its spec's `cs_rsrc2` (`rdna::translate::meshgs::cs_rsrc2_of`: the trap bit and the LDS size).
    pub mesh: Option<rdna::translate::MeshOut>,
}

/// The pair id of VGT_GS_OUT_PRIM_TYPE (0x28A6C) in an object's context pairs: `(address - 0x28000) / 4`.
const GS_OUT_PRIM_PAIR: u32 = 0x29B;

/// The output class of a geometry object: its VGT_GS_OUT_PRIM_TYPE pair, exactly one, in the object's context pairs or in its specials block (the 0x30 bytes at the
/// pointer of 0x28: six pairs, the game's two geometry programs hold it there as their fifth: `0x29B = 2`, TRISTRIP), or the name of why it has none.
fn mesh_out(object: &[u8]) -> Result<rdna::translate::MeshOut, &'static str> {
    let missing = rdna::translate::meshgs::OUT_PRIM_MISSING;
    let cx = usize::from(object[0x5b]);
    let mut found = Vec::new();
    for (field, len) in [(0x18, 8 * cx), (0x28, 0x30)] {
        if len == 0 {
            continue;
        }
        let at = section(object, field, len).map_err(|_| missing)?;
        found.extend(object[at].chunks_exact(8).filter(|p| rd32(p, 0) == Some(GS_OUT_PRIM_PAIR)).filter_map(|p| rd32(p, 4)));
    }
    match found[..] {
        [value] => rdna::translate::meshgs::out_of(value),
        _ => Err(missing),
    }
}

/// `SPI_SHADER_PGM_RSRC2_GS.OC_LDS_EN` (bit 18, `gfx103.json`).
pub(super) const GS_RSRC2_OC_LDS_EN: u32 = 1 << 18;

/// `SPI_SHADER_PGM_RSRC2_{GS,PS}__USER_SGPR_MASK` 0x3E (bits 5:1) and `__USER_SGPR_MSB_MASK` 0x08000000 (bit 27), as
/// `stagedecode::user_count` reads them (a sixth bit above 31 is clamped to the 32 the register file holds).
fn user_count(rsrc2: u32) -> u16 {
    (((rsrc2 >> 1) & 0x1F) | (((rsrc2 >> 27) & 1) << 5)).min(32) as u16
}

/// A pointer field of the object: the offset it holds is from the field's own address (`agc::relocate`).
fn section(object: &[u8], field: usize, len: usize) -> Result<std::ops::Range<usize>, &'static str> {
    let off = rd64(object, field).ok_or("object_pointer")?;
    if off == 0 {
        return Err("object_pointer_null");
    }
    let at = (field as u64).checked_add(off).ok_or("object_pointer")?;
    let end = at.checked_add(len as u64).ok_or("object_pointer")?;
    if at < 0x60 || end > object.len() as u64 {
        return Err("object_pointer_range");
    }
    Ok(at as usize..end as usize)
}

impl ObjectView {
    /// `kind` is the bundle's stage number (1 pixel, 2 vertex); the object's own stage byte must agree (a vertex bundle holds the vertex stage's object, 2, and
    /// the geometry stage's, 6: the merged NGG ES+GS program, whose mesh form is `Stage::MeshGs`).
    pub(super) fn parse(kind: u32, object: &[u8], code: &[u8]) -> Result<Self, &'static str> {
        let want: &[u8] = match kind {
            BUNDLE_PIXEL => &[1],
            BUNDLE_VERTEX => &[2, 6],
            _ => return Err("stage_not_graphics"),
        };
        if object.len() < 0x60 || !want.contains(&object[0x5a]) {
            return Err("object_stage_kind");
        }
        let geometry = object[0x5a] == 6;
        if rd32(object, 0x40) != Some(object.len() as u32) || rd32(object, 0x44) != Some(code.len() as u32) {
            return Err("object_sizes");
        }
        // The registration reader over the file's bytes laid out as the game's memory is: the code, padded to 256, then
        // the object (`code + round_up(code_size, 256) == header`).
        const CODE_AT: u64 = 0x100_0000;
        let padded = (code.len() + 255) & !255;
        let h = CODE_AT + padded as u64;
        let mut image = Vec::with_capacity(padded + object.len());
        image.extend_from_slice(code);
        image.resize(padded, 0);
        image.extend_from_slice(object);
        let registered = RegisteredStage::read(h, CODE_AT, |at, dst| {
            let from = usize::try_from(at.checked_sub(CODE_AT)?).ok()?;
            dst.copy_from_slice(image.get(from..from.checked_add(dst.len())?)?);
            Some(())
        }).map_err(|_| "object_registration")?;
        let header = file_header(object, if kind == BUNDLE_VERTEX { NGG_PGM_LO } else { PS_PGM_LO })?;
        let (pair, rsrc2) = if kind == BUNDLE_VERTEX { ("vs_rsrc2", GS_RSRC2_PAIR) } else { ("ps_rsrc2", PS_RSRC2_PAIR) };
        let sh = usize::from(object[0x5c]);
        let sh_at = section(object, 0x20, 8 * sh)?;
        let mut found = object[sh_at.clone()].chunks_exact(8).filter(|p| rd32(p, 0) == Some(rsrc2)).map(|p| rd32(p, 4).unwrap());
        let value = match (found.next(), found.next()) {
            (Some(v), None) => v,
            _ => return Err(if pair == "vs_rsrc2" { "vs_rsrc2_pair" } else { "ps_rsrc2_pair" }),
        };
        // The stage's RSRC1 (FLOAT_MODE, DX10_CLAMP, IEEE_MODE, FP16_OVFL): a header without it refuses by name.
        let (rsrc1_pair, stage) = if kind == BUNDLE_VERTEX { (GS_RSRC1_PAIR, rdna::translate::Stage::Vertex) } else { (PS_RSRC1_PAIR, rdna::translate::Stage::Fragment) };
        let mut found = object[sh_at].chunks_exact(8).filter(|p| rd32(p, 0) == Some(rsrc1_pair)).map(|p| rd32(p, 4).unwrap());
        // The stage's RSRC2 EXCP_EN (PS [24:16], GS [15:7]) and SHARED_VGPR_CNT ([31:28]): the registers the draw's spec reads them from (`stagedecode`).
        let excp_shift = if kind == BUNDLE_VERTEX { 7 } else { 16 };
        let (float_mode, vgprs) = match (found.next(), found.next()) {
            (Some(v), None) => (rdna::translate::floatmode::FloatMode::from_rsrc1(stage, v).with_excp(value >> excp_shift), (v & rdna::vgprs::FIELD_MASK) as u8),
            _ => return Err(rdna::translate::floatmode::refusal::HEADER_MISSING),
        };
        if geometry {
            // The mesh form's draw words follow the user words in the stage's SGPR data (the user area is `SGPR_DATA_USER` dwords), and a geometry stage has no
            // start-instance slot (the draw gives its first instance as a draw word).
            let user_sgprs = user_count(value);
            if u32::from(user_sgprs) + rdna::translate::meshgs::WORDS > rdna::translate::SGPR_DATA_USER {
                return Err(rdna::translate::meshgs::USER_WORDS_OVER_RECORD);
            }
            let out = mesh_out(object)?;
            return Ok(Self { header, registered, user_sgprs, trap_present: rdna::translate::meshgs::cs_rsrc2_of(value), float_mode, vgprs, shared_vgprs: (value >> 28 & 0xF) as u8, mesh: Some(out), domain: false });
        }
        Ok(Self { header, registered, user_sgprs: user_count(value), trap_present: if kind == BUNDLE_VERTEX { rdna::translate::ngg_rsrc2_bits(value) } else { value & rdna::translate::RSRC2_PS_BITS }, float_mode, vgprs, shared_vgprs: (value >> 28 & 0xF) as u8, mesh: None, domain: kind == BUNDLE_VERTEX && value & GS_RSRC2_OC_LDS_EN != 0 })
    }

    pub(super) fn vertex(&self) -> Option<VertexInputs> {
        match self.registered.inputs { HeaderInputs::Vertex(v) => Some(v), _ => None }
    }

    pub(super) fn pixel(&self) -> Option<PixelInputs> {
        match self.registered.inputs { HeaderInputs::Pixel(p) => Some(p), _ => None }
    }
}

/// The record header of an object (`capture::Header::read`): bytes 0x40 to 0x5e, the CX pairs, the SH pairs (the program
/// address pair cleared, `normalize_header`), then the stage's semantic words (record P004).
pub(super) fn file_header(object: &[u8], program_lo: u32) -> Result<Vec<u8>, &'static str> {
    let mut bytes = object.get(0x40..0x5e).ok_or("object_header")?.to_vec();
    let (cx, sh) = (usize::from(object[0x5b]), usize::from(object[0x5c]));
    for (field, count) in [(0x18usize, cx), (0x20, sh)] {
        if count != 0 {
            let at = section(object, field, 8 * count)?;
            bytes.extend_from_slice(&object[at]);
        }
    }
    normalize_header(&mut bytes, cx, program_lo).ok_or("object_program_pair")?;
    // Record P004: the PS input array (count u32 at 0x50, pointer 0x30) or the VS output array (count u16 at 0x56,
    // pointer 0x38), inside the header's declared extent.
    let (count, field) = match object[0x5a] {
        1 => (rd32(object, 0x50).ok_or("object_header")? as usize, 0x30),
        2 | 6 => (usize::from(u16::from_le_bytes([object[0x56], object[0x57]])), 0x38),
        _ => return Ok(bytes),
    };
    if count != 0 {
        if count > super::MAX_SEMANTICS {
            return Err("object_semantics");
        }
        let at = section(object, field, 4 * count).map_err(|_| "object_semantics")?;
        bytes.extend_from_slice(&object[at]);
    }
    Ok(bytes)
}

/// The compute capture a game file's compute program makes (stage 0): what `sceAgcCreateShader` registers and the capture reads
/// from it (`capture::read_compute_registration`): the header bytes (`file_header`, the program address pair cleared), the
/// code words, and the specials block's DISPATCH_MODIFIER (the u32 at +0x10 of the block the object's pointer at 0x28 names;
/// a null pointer is 0, as the capture reads it). Every offset is bounds checked and a failure is named.
pub(super) fn compute_capture(raw: &RawStage) -> Result<super::compute::ComputeCapture, &'static str> {
    if raw.kind != BUNDLE_COMPUTE || raw.object.len() < 0x60 || raw.object[0x5a] != 0 {
        return Err("object_stage_kind");
    }
    if rd32(&raw.object, 0x40) != Some(raw.object.len() as u32) || rd32(&raw.object, 0x44) != Some(raw.code.len() as u32) {
        return Err("object_sizes");
    }
    if raw.code.len() % 4 != 0 {
        return Err("code_size");
    }
    let header = file_header(&raw.object, super::compute::REG_PGM_LO)?;
    let modifier = match rd64(&raw.object, 0x28) {
        Some(0) => 0,
        Some(_) => {
            let at = section(&raw.object, 0x28, 0x14)?;
            rd32(&raw.object, at.start + 0x10).ok_or("object_pointer_range")?
        }
        None => return Err("object_pointer"),
    };
    let words: Vec<u32> = raw.code.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
    super::compute::ComputeCapture::new(header, &words, modifier).map_err(|r| match r.name.as_str() {
        super::compute::refusal::CODE_UNDECODABLE => "code_undecodable",
        super::compute::refusal::CODE_TOO_LARGE => "compute_code_too_large",
        super::compute::refusal::HEADER_REG_MISSING => super::compute::refusal::HEADER_REG_MISSING,
        super::compute::refusal::HEADER_REG_DUPLICATE => super::compute::refusal::HEADER_REG_DUPLICATE,
        rdna::translate::floatmode::refusal::HEADER_MISSING => rdna::translate::floatmode::refusal::HEADER_MISSING,
        _ => super::compute::refusal::HEADER_UNREADABLE,
    })
}

/// A distinct program of the game's files: the stage's code, the object and what they say.
pub(super) struct Stage {
    pub kind: u32,
    /// The registered content hash (`store_id::content_hash`): what the game's registration hashes.
    pub content: std::num::NonZeroU64,
    /// The code words up to the last instruction (what the draw hashes) and their hash.
    pub code: Vec<u32>,
    pub code_hash: u64,
    pub view: ObjectView,
}

impl Stage {
    pub(super) fn from_raw(raw: &RawStage) -> Result<Self, &'static str> {
        let view = ObjectView::parse(raw.kind, &raw.object, &raw.code)?;
        if raw.code.len() % 4 != 0 {
            return Err("code_size");
        }
        let words: Vec<u32> = raw.code.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
        let insts = rdna::decode_native_program(&words).map_err(|_| "code_undecodable")?;
        let last = insts.last().ok_or("code_empty")?;
        let end = ((last.pc / 4 + u32::from(last.len)) as usize).min(words.len());
        let code = words[..end].to_vec();
        let h = raw.object.len() as u64;
        let content = content_hash(0..h, h..h + raw.code.len() as u64, |at, dst| {
            let at = at as usize;
            let n = dst.len();
            let src = if at < raw.object.len() { raw.object.get(at..at + n) } else { raw.code.get(at - raw.object.len()..at - raw.object.len() + n) };
            dst.copy_from_slice(src?);
            Some(())
        }).ok_or("content_hash")?;
        Ok(Self { kind: raw.kind, content, code_hash: hash_words(&code), code, view })
    }
}

/// The distinct stages of the game's files and the pairs its bundles name.
#[derive(Default)]
pub(super) struct GameSet {
    pub stages: Vec<Arc<Stage>>,
    /// Content hash to index in `stages`.
    pub by_content: BTreeMap<u64, usize>,
    /// (vertex stage, pixel stage), by index. A pair is two neighbour programs of one bundle.
    pub pairs: BTreeSet<(usize, usize)>,
    /// A vertex program that has no pixel program next to it (a draw with no pixel stage).
    pub vertex_only: BTreeSet<usize>,
    /// Counts by what was found, and refusals by name with their count.
    pub bundles: u32,
    pub programs_by_kind: BTreeMap<u32, u32>,
    pub refused: BTreeMap<&'static str, u32>,
    pub file_exclusions: Vec<FileExclusion>,
    /// A pixel program with no vertex program next to it: its partner is not named by the files.
    pub pixel_unpaired: BTreeSet<usize>,
    /// Bundles by the folder under the game's root that names their kind.
    pub by_folder: BTreeMap<String, (u32, u32)>,
    /// The hash of every bundle's bytes, in the scan's (sorted) order, then the executable's built-in programs (`add_eboot`): what the
    /// set id is made from.
    pub files_hash: u64,
    /// The stages that came from the executable's built-in vertex and pixel objects (`add_eboot`) and are not a file's. They are also in
    /// `vertex_only` and `pixel_unpaired`, joined only where the translator's Location matching accepts the pair (`all_pairs`).
    pub eboot: BTreeSet<usize>,
    /// Executable stages whose content is a file stage's (the file's stands for it).
    pub eboot_in_files: u32,
    /// Pairs of header-adjacent vertex and pixel objects of the executable's table (in `pairs`).
    pub eboot_adjacent: u32,
}

pub(super) struct FileExclusion {
    pub name: &'static str,
    pub bundle: u64,
    pub stage: Option<(usize, u32)>,
}

/// Whether the translator's Location matching accepts a vertex stage's outputs joined with a pixel stage's inputs
/// (`rdna::translate::semantic`): what a pair of two stages needs of the interface. Read from the two objects' own semantic words.
pub(super) fn interface_accepts(v: &Stage, p: &Stage) -> bool {
    let Ok(vertex) = rdna::decode_native_program(&v.code) else { return false };
    let Ok(pixel) = rdna::decode_native_program(&p.code) else { return false };
    super::tool::linked_pixel_controls(&v.view.header, &p.view.header, &vertex, &pixel,
        rdna::translate::semantic::SEMANTIC_LOCATIONS).is_ok()
}

impl GameSet {
    /// Every program a draw can join from the files: the pairs the bundles name, and each vertex stage that stands alone in its
    /// bundle joined with each pixel stage that stands alone in its bundle (the game's programs take their two stages from
    /// separate bundles; a pair of the two the files do not name together is still one the game can form, and the draw
    /// side asks the store for it by the stages' code). A pair the translator cannot build is refused by name at the build.
    ///
    /// The executable's built-in stages are in the same two sets, but the game's data names no partner for them (the built-in table lists
    /// the objects only), so a pair with one of them is listed only where the Location matching accepts it (`interface_accepts`): the
    /// others are not built, and `eboot_join_refused` counts them.
    pub(super) fn all_pairs(&self) -> Vec<(usize, usize)> {
        let mut out: Vec<(usize, usize)> = self.pairs.iter().copied().collect();
        for &v in &self.vertex_only {
            for &p in &self.pixel_unpaired {
                if !self.pairs.contains(&(v, p)) && self.joinable(v, p) {
                    out.push((v, p));
                }
            }
        }
        out
    }

    /// A join pair: two stages of the files always; a pair with a stage of the executable only where the interface is accepted.
    fn joinable(&self, v: usize, p: usize) -> bool {
        (!self.eboot.contains(&v) && !self.eboot.contains(&p)) || interface_accepts(&self.stages[v], &self.stages[p])
    }

    /// The join pairs with a stage of the executable the Location matching refuses (named `eboot_join_interface_refused`, not built).
    pub(super) fn eboot_join_refused(&self) -> usize {
        let mut n = 0;
        for &v in &self.vertex_only {
            for &p in &self.pixel_unpaired {
                n += usize::from(!self.pairs.contains(&(v, p)) && !self.joinable(v, p));
            }
        }
        n
    }

    /// The vertex and pixel stages of the files (the executable's are not counted).
    pub(super) fn file_stages(&self, kind: u32) -> usize {
        self.stages.iter().enumerate().filter(|(i, s)| s.kind == kind && !self.eboot.contains(i)).count()
    }

    /// The executable's built-in vertex and pixel objects (`ebootset`), placed by the game's own data, as stages: each distinct one is a
    /// stage (one the files hold with the same content is the file's), a vertex object followed at once in memory by a pixel object is
    /// a pair as in a bundle, and every one of them is a vertex-only or an unpaired-pixel stage, joined where the interface fits
    /// (`all_pairs`). A stage that does not read is counted by name. The objects and codes go into the set id.
    pub(super) fn add_eboot(&mut self, e: &super::ebootset::EbootSet) {
        let mut hash = super::Fnv::new();
        hash.u64(self.files_hash);
        for g in e.programs.iter().chain(&e.graphics) {
            hash.u64(g.object_at);
            hash.u64(g.raw.object.len() as u64);
            hash.bytes(&g.raw.object);
            hash.u64(g.raw.code.len() as u64);
            hash.bytes(&g.raw.code);
        }
        self.files_hash = hash.finish();
        let mut made: Vec<Option<usize>> = Vec::with_capacity(e.graphics.len());
        for g in &e.graphics {
            let before = self.stages.len();
            match self.add_stage(&g.raw) {
                Ok(i) if i >= before || self.eboot.contains(&i) => {
                    self.eboot.insert(i);
                    made.push(Some(i));
                }
                Ok(_) => {
                    self.eboot_in_files += 1;
                    made.push(None);
                }
                Err(name) => {
                    self.note(name);
                    made.push(None);
                }
            }
        }
        for (k, g) in e.graphics.iter().enumerate() {
            let Some(i) = made[k] else { continue };
            if g.raw.kind == BUNDLE_VERTEX {
                self.vertex_only.insert(i);
                // The next object in memory, a pixel object: the pair a bundle's neighbours are.
                if let (Some(next), Some(Some(p))) = (e.graphics.get(k + 1), made.get(k + 1)) {
                    if next.raw.kind == BUNDLE_PIXEL && next.object_at == g.object_at + g.raw.object.len() as u64 {
                        self.pairs.insert((i, *p));
                        self.eboot_adjacent += 1;
                    }
                }
            } else {
                self.pixel_unpaired.insert(i);
            }
        }
    }

    fn add_stage(&mut self, raw: &RawStage) -> Result<usize, &'static str> {
        let stage = Stage::from_raw(raw)?;
        let key = stage.content.get();
        if let Some(&i) = self.by_content.get(&key) {
            return Ok(i);
        }
        let i = self.stages.len();
        self.stages.push(Arc::new(stage));
        self.by_content.insert(key, i);
        Ok(i)
    }

    fn note(&mut self, name: &'static str) {
        *self.refused.entry(name).or_default() += 1;
    }

    pub(super) fn add_bundle(&mut self, folder: &str, bytes: &[u8]) {
        self.bundles += 1;
        self.files_hash = {
            let mut hash = super::Fnv::new();
            hash.u64(self.files_hash);
            hash.u64(bytes.len() as u64);
            hash.bytes(bytes);
            hash.finish()
        };
        let entry = self.by_folder.entry(folder.to_owned()).or_default();
        entry.0 += 1;
        let stages = match read_bundle(bytes) {
            Ok(s) => s,
            Err(name) => {
                self.note(name);
                self.file_exclusions.push(FileExclusion { name, bundle: super::checksum(bytes), stage: None });
                return;
            }
        };
        let mut made: Vec<Option<usize>> = Vec::with_capacity(stages.len());
        for (index, raw) in stages.iter().enumerate() {
            *self.programs_by_kind.entry(raw.kind).or_default() += 1;
            if raw.kind == BUNDLE_COMPUTE {
                made.push(None);
                continue;
            }
            match self.add_stage(raw) {
                Ok(i) => made.push(Some(i)),
                Err(name) => {
                    self.note(name);
                    self.file_exclusions.push(FileExclusion { name, bundle: super::checksum(bytes), stage: Some((index, raw.kind)) });
                    made.push(None);
                }
            }
        }
        // A vertex program followed by a pixel program is a pair. A vertex program alone is a pair with no pixel stage.
        let mut taken = vec![false; made.len()];
        for k in 0..stages.len() {
            if stages[k].kind != BUNDLE_VERTEX {
                continue;
            }
            let Some(v) = made[k] else { continue };
            match (stages.get(k + 1), made.get(k + 1).copied().flatten()) {
                (Some(next), Some(p)) if next.kind == BUNDLE_PIXEL => {
                    self.pairs.insert((v, p));
                    taken[k + 1] = true;
                }
                _ => { self.vertex_only.insert(v); }
            }
        }
        for k in 0..stages.len() {
            if stages[k].kind == BUNDLE_PIXEL && !taken[k] {
                if let Some(p) = made[k] {
                    self.pixel_unpaired.insert(p);
                }
            }
        }
    }
}

/// Every `.csdr` of the game's files under `root` except the console variant's own (`_trinity`), as (folder, bytes).
/// The folder is the first two path parts under `root` that name what the bundle is for.
pub(super) fn scan(root: &Path, mut each: impl FnMut(&str, &[u8])) -> Result<u32, String> {
    let mut stack: Vec<PathBuf> = vec![root.to_owned()];
    let mut files = 0;
    while let Some(dir) = stack.pop() {
        let mut names: Vec<_> = std::fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?
            .filter_map(Result::ok).collect();
        names.sort_by_key(|e| e.file_name());
        for entry in names {
            let path = entry.path();
            let Ok(kind) = entry.file_type() else { continue };
            if kind.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|x| x == "csdr")
                && !path.file_stem().is_some_and(|s| s.to_string_lossy().ends_with("_trinity"))
            {
                let rel = path.strip_prefix(root).unwrap_or(&path);
                let parts: Vec<_> = rel.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
                let folder = parts.iter().take(2).cloned().collect::<Vec<_>>().join("/");
                let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                each(&folder, &bytes);
                files += 1;
            }
        }
    }
    Ok(files)
}

/// `scan`, over each program of each bundle (a bundle that does not read is skipped: `GameSet` names it).
pub(super) fn scan_raw(root: &Path, mut each: impl FnMut(&RawStage)) -> Result<u32, String> {
    scan(root, |_, bytes| {
        if let Ok(stages) = read_bundle(bytes) {
            stages.iter().for_each(&mut each);
        }
    })
}

// ---------------------------------------------------------------------------------------------------------------
// Variants
// ---------------------------------------------------------------------------------------------------------------

/// How an image resource is used by the code, by instruction family (RDNA 2 ISA, section 13.7 "Vector Memory Image
/// Format", and the MIMG opcode names).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct ImageUse {
    /// The dimensions the instructions name (the MIMG DIM field).
    pub dims: BTreeSet<u8>,
    /// A filtered sample (`image_sample*` without a compare): the image view's format must be a floating point or
    /// normalized one.
    pub filtered: bool,
    /// A depth-comparison sample or gather (`_c_`).
    pub compared: bool,
    /// The image is the target of atomics: the class they need (`rdna::translate::MimgFacts::atomic`).
    pub atomic: Option<NumClass>,
    /// The image is written (a storage image).
    pub written: bool,
}

impl ImageUse {
    /// The image has no filtered sample and no comparison: its class is the bound T#'s (`NumClass::Any`).
    pub(super) fn class_agnostic(&self) -> bool {
        !self.filtered && !self.compared && self.atomic.is_none()
    }
}

/// What the enumerator needs of a stage's code.
#[derive(Clone, Debug, Default)]
pub(super) struct Facts {
    /// Per plan resource, its kind: how it is specialized.
    pub kinds: Vec<rdna::analysis::ResKind>,
    /// Per plan resource that is an image: its use.
    pub images: BTreeMap<usize, ImageUse>,
    /// Buffers whose V# format and swizzle the translation reads (`desc::format_resources`).
    pub formatted: BTreeSet<usize>,
    /// The slots (bit per MRT) the code exports a colour to.
    pub exports: u8,
    /// The class of each exported colour slot from the code's own data flow (`rdna::translate::mrt_export_classes`).
    pub classes: [Option<u8>; 8],
    /// The slots the code leaves unknown (class `MRT_SPLIT`) and the opcode that made each so (the dry run's count).
    pub causes: Vec<(usize, &'static str)>,
    pub plan_error: Option<String>,
    /// Why the stage's formatted accesses have no form (`rdna::translate::fmtplan::format_plan`), by name: the stage is not built.
    pub fmt_refusal: Option<&'static str>,
    /// A vertex stage with a formatted access that is not a vertex attribute (`vertex_fetch_index_not_attribute`: its index is not
    /// the vertex or instance id as it started, or it stores): a texel buffer element, which the draw takes only for a V# whose stride
    /// is its element's.
    pub fmt_index_other: bool,
    /// The vertex input Locations of the stage's attributes (`fmtplan::AttrFetch::span`: three for a fetch of no class the code says).
    pub fmt_locations: u32,
    /// For the dry run: what leaves each vertex attribute fetch of the stage without a class (`fmtplan::unknown_why`), one name per fetch.
    pub fmt_unknown: Vec<&'static str>,
}

pub(super) fn facts_of(code: &[u32], user_sgprs: u16, user_base: u16) -> Facts {
    facts_with(code, user_sgprs, user_base, user_base == 8, &Default::default())
}

/// The stage's form controls vertex attribute detection and its own analysis seeds. Mesh and tessellation evaluation have no vertex input unit.
/// For the domain program an off-chip ring access has no resource: the engine owns the ring.
fn facts_with(code: &[u32], user_sgprs: u16, user_base: u16, vertex: bool, seeds: &rdna::analysis::Seeds) -> Facts {
    let Ok(insts) = rdna::decode_native_program(code) else {
        return Facts { plan_error: Some("code_undecodable".into()), ..Facts::default() };
    };
    let plan = rdna::analysis::analyze_native(&insts, user_sgprs, user_base, seeds);
    if !plan.errors.is_empty() {
        return Facts { plan_error: Some(plan.errors[0].clone()), ..Facts::default() };
    }
    let mut f = Facts { kinds: plan.resources.iter().map(|r| r.kind).collect(), ..Facts::default() };
    let formats = crate::gpu::desc::format_resources(&insts, &plan);
    if formats != 0 {
        match rdna::translate::fmtplan::format_plan(&insts, &plan, vertex) {
            Err(why) => f.fmt_refusal = Some(why),
            Ok(p) => {
                f.fmt_index_other = vertex && !p.texels.is_empty();
                f.fmt_locations = p.attrs.iter().map(rdna::translate::fmtplan::AttrFetch::span).sum();
            }
        }
        if vertex {
            use rdna::translate::export_class as ec;
            // (The same fetches `fmtplan` makes attributes of: a load by the unchanged vertex or instance id, no unpack of its own.)
            f.fmt_unknown = ec::fetch_accesses(&insts, true)
                .iter()
                .filter(|a| !a.store && a.idxen && !a.offen && a.soffset == 128 && matches!(a.index, ec::IX_VERTEX | ec::IX_INSTANCE))
                .filter(|a| a.own_format.is_none_or(|id| rdna::translate::fmtplan::unpack_of(id).is_none()))
                .filter(|a| !matches!(a.class, ec::F | ec::S | ec::U) && a.own_format.is_none())
                .map(rdna::translate::fmtplan::unknown_why)
                .collect();
        }
    }
    for (i, r) in plan.resources.iter().enumerate() {
        if r.kind == rdna::analysis::ResKind::Buffer && (plan.resources.len() > 64 || formats & (1 << i) != 0) {
            f.formatted.insert(i);
        }
        if matches!(r.kind, rdna::analysis::ResKind::Image | rdna::analysis::ResKind::ImageTable) {
            f.images.insert(i, ImageUse { written: r.written, ..ImageUse::default() });
        }
    }
    for (i, m) in rdna::translate::mimg_facts(&insts, &plan) {
        if let Some(use_) = f.images.get_mut(&i) {
            (use_.dims, use_.filtered, use_.compared, use_.atomic) = (m.dims, m.filtered, m.compared, m.atomic);
        }
    }
    for inst in &insts {
        // The export target field of EXP (RDNA 2 ISA, section 13.8 "Export"): 0 to 7 are the colour targets.
        if inst.enc == rdna::Enc::Exp {
            let target = inst.exp_target();
            // An export with no enabled channel writes nothing (`export_enable_empty_color_no_write`): it does not export its slot.
            if target < 8 && !rdna::translate::export_writes_nothing(inst) {
                f.exports |= 1 << target;
            }
        }
    }
    let mut causes = Vec::new();
    f.classes = rdna::translate::mrt_export_classes_why(&insts, &mut |slot, name| causes.push((slot, name)));
    f.causes = causes;
    f
}

/// One axis of a stage's variants, for the report.
#[derive(Clone, Debug, Default)]
pub(super) struct Count {
    /// Variants of the images (the product over the images of their domains), 1 when there are none.
    pub images: u64,
    pub buffers_rt: u32,
    /// The refusal, when the stage's variants cannot all be listed.
    pub refused: Option<&'static str>,
}

/// The classes an image can have, by its use. A filtered sample takes a floating point or normalized format (the
/// image view's format features must include SAMPLED_IMAGE_FILTER_LINEAR, which no integer format has). A comparison
/// sample reads a depth or colour view (`depth`), always float. Anything else (a load, a store, a point read, a gather,
/// a size query) takes any of the three classes: the T# format's number kind (`compute::num_class`).
pub(super) fn image_classes(u: &ImageUse) -> &'static [NumClass] {
    if u.filtered || u.compared {
        &[NumClass::Float]
    } else if let Some(c) = u.atomic {
        // An atomic needs a 32-bit integer image: the class its operations name.
        if c == NumClass::Sint { &[NumClass::Sint] } else { &[NumClass::Uint] }
    } else {
        &[NumClass::Float, NumClass::Sint, NumClass::Uint]
    }
}

/// The dimensions an image can have. The instruction's DIM names the resource type (RDNA 2 ISA, MIMG DIM: "Set to
/// bits [3:1] of the resource type field"); a cube descriptor with more than 6 faces is a cube array
/// (`ImageDim::from_type`), which the same CUBE dimension reads.
pub(super) fn image_dims(u: &ImageUse) -> Vec<ImageDim> {
    u.dims.iter().flat_map(|&d| rdna::translate::dims_of_mimg(d)).collect()
}

/// The `ResSpec` choices of one image resource, in a fixed order: one for a plain image, whatever its T# is (the one form,
/// `stagedecode::one_form_images`), a table too (an unfiltered one is of no one class: each entry names its own).
///
/// * the dimension is the instruction's DIM, and a cube is always a cube array (a single cube reads layer 0: Vulkan,
///   textures.adoc, the layer is `clamp(RNE(a), 0, layerCount - 1)`; the draw makes a CUBE_ARRAY view of every cube T#);
/// * an unfiltered image has the number class its T# names (`NumClass::Any`, the shader picks its variable at run time), a
///   filtered or compared one is float;
/// * a compared image is always a depth-comparison sample (`depth`): Vulkan makes a Dref invalid only on a depth or stencil
///   view without its depth aspect, and the draw refuses a colour format without the depth-comparison feature by name
///   (`compare_on_color_format`).
pub(super) fn image_choices(u: &ImageUse, table: bool) -> Vec<ResSpec> {
    let mut out: Vec<ResSpec> = Vec::new();
    for dim in image_dims(u) {
        if table {
            // One form for a table too: an unfiltered table is of no one class (`NumClass::Any`, each entry names its own,
            // `rdna::translate::TABLE_CLASS_SHIFT`), a filtered one is float, and a cube is a cube array (as for a plain image).
            let dim = if dim == ImageDim::Cube { ImageDim::CubeArray } else { dim };
            let one = ResSpec::Image { dim, class: if u.class_agnostic() { NumClass::Any } else { u.atomic.unwrap_or(NumClass::Float) }, depth: false };
            if !out.contains(&one) {
                out.push(one);
            }
            continue;
        }
        let dim = if dim == ImageDim::Cube { ImageDim::CubeArray } else { dim };
        let class = if u.class_agnostic() { NumClass::Any } else { u.atomic.unwrap_or(NumClass::Float) };
        let one = ResSpec::Image { dim, class, depth: u.compared };
        if !out.contains(&one) {
            out.push(one);
        }
    }
    out
}

/// The most variants of one stage the enumerator writes out as a list. This is not a game rule and not a budget: it is
/// what fits in memory as a list of `ResSpec` vectors; a stage over it is the named refusal `variant_product_not_listed`,
/// counted in the dry run, so a product that is too large is seen and never silently cut.
pub(super) const VARIANT_LIST_LIMIT: u64 = 1 << 20;

pub(super) fn count(f: &Facts) -> Count {
    if let Some(error) = &f.plan_error {
        let _ = error;
        return Count { images: 0, buffers_rt: 0, refused: Some("stage_plan_errors") };
    }
    let mut total = 1u64;
    for (&i, u) in &f.images {
        if u.dims.is_empty() {
            return Count { images: 0, buffers_rt: 0, refused: Some("image_dim_not_named") };
        }
        let table = f.kinds[i] == rdna::analysis::ResKind::ImageTable;
        total = total.saturating_mul(image_choices(u, table).len() as u64);
    }
    let refused = (total > VARIANT_LIST_LIMIT).then_some("variant_product_not_listed");
    Count { images: total, buffers_rt: f.formatted.len() as u32, refused }
}

/// The MRT class choices of a pixel stage: for each slot the code exports whose export format names no type (the
/// 32-bit formats 1, 2, 3, 9: `MrtClass::of_slot`), the three classes; every other slot has its one class.
pub(super) fn mrt_slots(export_formats: u32, exports: u8) -> Vec<usize> {
    (0..8usize).filter(|&slot| {
        let format = ((export_formats >> (4 * slot)) & 0xf) as u8;
        matches!(format, 1 | 2 | 3 | 9) && exports & (1 << slot) != 0
    }).collect()
}

pub(super) fn mrt_unexported(export_formats: u32, exports: u8) -> Vec<usize> {
    (0..8usize).filter(|&slot| {
        let format = ((export_formats >> (4 * slot)) & 0xf) as u8;
        matches!(format, 1 | 2 | 3 | 9) && exports & (1 << slot) == 0
    }).collect()
}

/// One class choice of a pixel stage: the render target class of each slot in the canonical spec (`tool::canonical_program`):
/// a typed export format names its own class, the 32-bit ones (1, 2, 3, 9) take the choice, every other slot is 0.
pub(super) type MrtClasses = [u8; 8];

/// The classes of a pixel stage's render targets in its one form. The slots the code exports with a 32-bit format (1, 2, 3, 9)
/// name no type: the type is the bound target's CB_COLORn_INFO.NUMBER_TYPE, a value known at draw time only. Vulkan (chapters/
/// interfaces.adoc, Fragment Output Interface): "If the type of an output does not match the type of the corresponding
/// attachment's format, the resulting values are poison for those components", and an output with no attachment is discarded.
/// The stage writes each such slot as the output types its own code gives it (`rdna::translate::mrt_export_classes`: one,
/// two or three Locations) and the draw maps the attachment to the Location of its target's class, or refuses it as
/// `mrt_class_mismatch`. A typed slot keeps its export format's class. One form per program.
pub(super) fn mrt_variants(export_formats: u32, f: &Facts) -> Vec<MrtClasses> {
    vec![mrt_fitted(export_formats, f, crate::gpu::native_frame::stagedecode::output_location_limit())]
}

/// The classes of a pixel stage's one form before its Locations are fitted to the device's (`rdna::translate::mrt_fit`): what the
/// code gives each slot (the dry run's "after typing").
pub(super) fn mrt_unfit(export_formats: u32, f: &Facts) -> MrtClasses {
    std::array::from_fn(|slot| crate::gpu::native_frame::stagedecode::one_form_mrt_class(((export_formats >> (4 * slot)) & 0xf) as u8, f.classes[slot]))
}

/// The one form's classes fitted to `limit` fragment output Locations (`rdna::translate::mrt_fit`).
pub(super) fn mrt_fitted(export_formats: u32, f: &Facts, limit: u32) -> MrtClasses {
    let class = mrt_unfit(export_formats, f);
    let mut mrt: [rdna::translate::MrtSpec; 8] = std::array::from_fn(|n| rdna::translate::MrtSpec { export_format: ((export_formats >> (4 * n)) & 0xf) as u8, class: class[n], swz: 0 });
    rdna::translate::mrt_fit(&mut mrt, u32::from(f.exports), limit);
    std::array::from_fn(|n| mrt[n].class)
}

/// How many fragment output Locations a pixel stage's one form takes (`rdna::translate::mrt_location_count`) once fitted to the
/// device's (`rdna::translate::mrt_fit`): one per typed exported slot and per float, signed or unsigned untyped one, two for a
/// signed and unsigned one, three for one the code does not type, the signed class of a slot dropped where the stage would not
/// fit otherwise. More than the device's fragment outputs after that (only a device with fewer Locations than the stage has
/// exported slots) is the named refusal `mrt_untyped_over_locations` (the pair is not built; the draw names the same).
pub(super) fn output_locations(export_formats: u32, f: &Facts) -> u32 {
    output_locations_at(export_formats, f, crate::gpu::native_frame::stagedecode::output_location_limit())
}

/// `output_locations` for a form fitted to `limit` Locations.
pub(super) fn output_locations_at(export_formats: u32, f: &Facts, limit: u32) -> u32 {
    let class = mrt_fitted(export_formats, f, limit);
    let mrt: [rdna::translate::MrtSpec; 8] = std::array::from_fn(|n| rdna::translate::MrtSpec { export_format: ((export_formats >> (4 * n)) & 0xf) as u8, class: class[n], swz: 0 });
    rdna::translate::mrt_location_count(&mrt, u32::from(f.exports))
}

/// The resource spec vectors of a stage: every combination of its images' choices; a formatted buffer is converted by the card's own
/// units (`FORMAT_NATIVE`), any other buffer has no format in its spec. None past `VARIANT_CAP`.
pub(super) fn resource_variants(f: &Facts) -> Option<Vec<Vec<ResSpec>>> {
    use rdna::analysis::ResKind;
    let mut axes: Vec<Vec<ResSpec>> = Vec::with_capacity(f.kinds.len());
    for (i, kind) in f.kinds.iter().enumerate() {
        axes.push(match kind {
            ResKind::Buffer if f.formatted.contains(&i) => vec![ResSpec::Buffer { format: rdna::translate::FORMAT_NATIVE, dst_sel: 0 }],
            ResKind::Buffer => vec![ResSpec::Buffer { format: 0, dst_sel: 0 }],
            ResKind::Global => vec![ResSpec::Global],
            ResKind::Sampler => vec![ResSpec::Sampler],
            ResKind::Image | ResKind::ImageTable => image_choices(f.images.get(&i)?, *kind == ResKind::ImageTable),
        });
    }
    let mut total = 1u64;
    for axis in &axes {
        total = total.saturating_mul(axis.len() as u64);
        if axis.is_empty() || total > VARIANT_LIST_LIMIT {
            return None;
        }
    }
    let mut out = Vec::with_capacity(total as usize);
    let mut at = vec![0usize; axes.len()];
    loop {
        out.push(axes.iter().zip(&at).map(|(axis, &k)| axis[k]).collect());
        let mut i = axes.len();
        loop {
            if i == 0 {
                return Some(out);
            }
            i -= 1;
            at[i] += 1;
            if at[i] < axes[i].len() {
                break;
            }
            at[i] = 0;
        }
    }
}

/// A stage of the set with what the enumerator found of its code.
pub(super) struct Entry {
    pub stage: Arc<Stage>,
    pub facts: Facts,
    /// The vertex stage's forms: the plain one, and the base-instance form when its object names a slot.
    pub forms: Vec<Option<u8>>,
    pub resources: Option<Vec<Vec<ResSpec>>>,
}

impl Entry {
    pub(super) fn of(stage: Arc<Stage>) -> Self {
        let (base, vertex) = match stage.kind { BUNDLE_VERTEX => (8, true), _ => (0, false) };
        let seeds = rdna::translate::stage_seeds(if stage.view.domain { rdna::translate::Stage::TessEval } else { rdna::translate::Stage::Vertex });
        let facts = facts_with(&stage.code, stage.view.user_sgprs, base, vertex && stage.view.mesh.is_none() && !stage.view.domain, &seeds);
        // One form: the base-instance one when the object names a start-instance slot (the draw passes the first instance), else the
        // plain one. A geometry stage's mesh form takes its slot as the vertex stage does (the draw's first instance word is written there).
        let forms = vec![stage.view.vertex().and_then(|v| v.instance_location).filter(|_| vertex && !stage.view.domain)];
        let resources = if facts.plan_error.is_none() { resource_variants(&facts) } else { None };
        Self { stage, facts, forms, resources }
    }

    /// Why this stage has no variants, by name.
    pub(super) fn refusal(&self) -> Option<&'static str> {
        if self.facts.plan_error.is_some() {
            return Some("stage_plan_errors");
        }
        if let Some(why) = self.facts.fmt_refusal {
            return Some(why);
        }
        if self.facts.images.values().any(|u| u.dims.is_empty()) {
            return Some("image_dim_not_named");
        }
        self.resources.is_none().then_some("variant_product_not_listed")
    }
}

/// The canonical record of one variant of a pair: the stages' specs of the game files, made canonical as a draw's are
/// (`tool::canonical_program`), then translated for the hashes, write bits and layout the record carries. `Err`: the
/// refusal's name; `Ok((record, Some(name)))` is a record the translation refuses by name (`relayout`).
/// The input words (`Spec::ps_words`) of a pixel stage of the game's own shader file: the draw's rule (`stagedecode::ps_words_of`) over the
/// registers the shader object itself carries (SPI_BARYC_CNTL, and the raw SPI_PS_INPUT_CNTL_n of its interpolants; an absent pair is the
/// register's reset value, `store_id::recorded_baryc`), so the whole-game key equals the key of a draw whose registers hold the same
/// words, the default words included (a stage with none keeps its key). A wrapped channel on a device without per-vertex values is refused
/// by name, as the draw refuses it. Cost: a few shifts per program, in the offline build; nothing per frame.
pub(crate) fn file_ps_words(
    device: &crate::gpu::native_frame::stagedecode::DeviceFacts, header: &[u8], input_addr: u32,
) -> Result<rdna::translate::PsWords, &'static str> {
    let baryc = super::super::store_id::recorded_baryc(header).map_err(|()| super::tool::PIXEL_INPUT_DIFFERS)?;
    super::super::store_id::recorded_primitive_input_defaults(header)?;
    let controls = super::super::store_id::recorded_ps_input_words(header);
    // A point sprite word reads SPI_INTERP_CONTROL_0 and the draw's primitive type, which a shader file does not carry.
    // (A point sprite channel of the high half of a 16-bit input, PT_SPRITE_TEX_ATTR1, reads them as well: `stagedecode::pixel_fp16`.)
    if controls.iter().any(|&c| c & (1 << 17) != 0 || crate::gpu::native_frame::stagedecode::pixel_fp16(c) & rdna::translate::FP16_SPRITE1 != 0) {
        return Err("ps_point_sprite_store_unrecorded");
    }
    let words = crate::gpu::native_frame::stagedecode::ps_words_of(baryc, input_addr, &controls);
    // The wrapped channels and the passthrough inputs need per-vertex values: fragmentShaderBarycentric or the geometry-stage route (as the draw).
    if !device.barycentric && !device.bary_gs {
        if !words.cyl_wrap.is_empty() {
            return Err(rdna::translate::CYL_WRAP_UNOFFERED);
        }
        if !words.passthrough.is_empty() {
            return Err(rdna::translate::PASSTHROUGH_UNOFFERED);
        }
    }
    Ok(words)
}

pub(super) fn build_program(
    device: &crate::gpu::native_frame::stagedecode::DeviceFacts, push_fits: super::fromsave::PushFits, vs: &Entry, form: Option<u8>,
    vs_resources: &[ResSpec], ps: Option<(&Entry, &MrtClasses, &[ResSpec])>,
    receipts: Option<&mut super::receipts::GraphicsBatch>,
) -> Result<(super::Program, Option<&'static str>), &'static str> {
    use crate::gpu::native_frame::stagedecode::{file_mesh_spec, file_pixel_spec, file_vertex_spec};
    use super::super::bindings::ResourceWriteBits;
    use super::super::store_id::Unformed;
    use super::{NativeTag, NativeTags, Program, StageRecord};
    let vertex = vs.stage.view.vertex().ok_or("object_stage_kind")?;
    // The stored pre-raster form is the geometry program's mesh shader, the domain program's evaluation shader, or the regular vertex shader.
    let mut vspec = match (vs.stage.view.mesh, vs.stage.view.domain) {
        (Some(out), _) => file_mesh_spec(device, out, vs.stage.view.user_sgprs, vs.stage.view.trap_present, vertex.wave64, form.map(u16::from)),
        (None, true) => crate::gpu::native_frame::stagedecode::file_tess_eval_spec(device, vs.stage.view.user_sgprs, vs.stage.view.trap_present, vertex.wave64),
        (None, false) => file_vertex_spec(device, vs.stage.view.user_sgprs, vs.stage.view.trap_present, vertex.wave64, form),
    };
    vspec.float_mode = Some(vs.stage.view.float_mode);
    vspec.vgprs = Some(rdna::vgprs::Allocation::of_field(u32::from(vs.stage.view.vgprs), vspec.wave64).with_shared(u32::from(vs.stage.view.shared_vgprs) << 28));
    vspec.clip_planes = true;
    vspec.resources = vs_resources.to_vec();
    let record = |stage: &Stage, spec: &rdna::translate::Spec| StageRecord {
        header: stage.view.header.clone(), code: stage.code.clone(), code_hash: stage.code_hash, spec: spec.to_words(),
        spirv_hash: 0, original_modules: Vec::new(), write_bits: None,
    };
    let ps_record = match ps {
        Some((entry, classes, resources)) => {
            let px = entry.stage.view.pixel().ok_or("object_stage_kind")?;
            let mut spec = file_pixel_spec(device, entry.stage.view.user_sgprs, entry.stage.view.trap_present, px.wave64, px.input_addr, px.early_tests, px.export_formats, *classes, Vec::new());
            spec.float_mode = Some(entry.stage.view.float_mode);
            spec.vgprs = Some(rdna::vgprs::Allocation::of_field(u32::from(entry.stage.view.vgprs), spec.wave64).with_shared(u32::from(entry.stage.view.shared_vgprs) << 28));
            spec.resources = resources.to_vec();
            spec.ps_words = file_ps_words(device, &entry.stage.view.header, px.input_addr)?;
            Some((record(&entry.stage, &spec), entry.stage.clone()))
        }
        None => None,
    };
    let program = Program {
        vs: record(&vs.stage, &vspec), ps: ps_record.as_ref().map(|(r, _)| r.clone()), push: false, sgpr_pc: false, flags: 0,
        bindings: Vec::new(), store_ids: NativeTags::from([NativeTag::Unformed(Unformed::GameFile)]),
    };
    let mut canon = super::tool::canonical_program(program).map_err(super::tool::canonical_refusal)?;
    let named = relayout_with(&mut canon, push_fits, receipts)?;
    Ok((canon, named))
}

/// Whether an export to the Z target (`en` the instruction's EN bits) reads only channels the pixel shader's SPI_SHADER_Z_FORMAT
/// (`SPI_SHADER_EX_FORMAT`, AMD's register description: ZERO 0, 32_R 1, 32_GR 2, 32_AR 3, FP16_ABGR 4, UNORM16_ABGR 5,
/// SNORM16_ABGR 6, UINT16_ABGR 7, SINT16_ABGR 8, 32_ABGR 9) carries: 32-bit formats are written with COMPR 0, the channels the name
/// lists (R, GR, AR, ABGR); the compressed stencil and sample mask of `translate::mem::mrtz` are the UINT16_ABGR format (Mesa
/// `ac_export_mrt_z`). Any other pairing is not one the translation defines. An export with no enabled channel (`en == 0`) reads no
/// channel and is written for no format: every Z format value, 0 to 15 (the field is 4 bits), COMPR 0 or 1, admits it, as the
/// strict translation lowers it as a no-write export before any format is read (`export_enable_empty_color_no_write`,
/// `translate::mem::export`). Cost: one compare per MRTZ export at store build time; nothing per draw.
pub(super) fn z_format_admits(format: u8, compr: bool, en: u32) -> bool {
    if en == 0 {
        return true;
    }
    match (compr, format) {
        (false, 1) => en & !0x1 == 0,
        (false, 2) => en & !0x3 == 0,
        (false, 3) => en & !0x9 == 0,
        (false, 9) => en & !0xF == 0,
        (true, 7) => true,
        _ => false,
    }
}

/// Whether the Z format of the pixel shader's header carries what one MRTZ export reads: a no-write export (`export_writes_nothing`,
/// the one test every export classifier uses) reads nothing and takes the no-write path for every format; any other export is
/// checked by its COMPR and EN against the format (`z_format_admits`).
fn z_export_admits(format: u8, ins: &rdna::Inst) -> bool {
    rdna::translate::export_writes_nothing(ins) || z_format_admits(format, ins.exp_compr(), ins.exp_en())
}

/// A canonical program's translation, layout and module made again from its own specs: the push layout, the flags and bindings the
/// translations give, each stage's module hash, write bits and original module. The whole-game set builds its programs from files and
/// has no earlier layout; a program recorded from a saved frame has the layout of the spec the capture made it under, and the one
/// form's spec (clip planes, split colour slots, cube array and depth-comparison images) is another.
///
/// `Ok(Some(name))`: the record is made, and the translation of a stage refuses it by name: a warning of the translator is an
/// instruction or a form it does not carry out as the guest does (the same rule as the compute lowering, `compute::lower_with`:
/// "translator_warning"), so the program is not run; the key still has its layout (the fixed one), and the build stores the
/// refusal under it for the draw to name. A translation that does not finish is the `Err` with the translator's own words
/// (`translate_failed:<error without its numbers>`).
#[cfg(test)]
pub(super) fn relayout(canon: &mut super::Program, push_fits: super::fromsave::PushFits) -> Result<Option<&'static str>, &'static str> {
    relayout_with(canon, push_fits, None)
}

pub(super) fn relayout_with(
    canon: &mut super::Program, push_fits: super::fromsave::PushFits, mut receipts: Option<&mut super::receipts::GraphicsBatch>,
) -> Result<Option<&'static str>, &'static str> {
    use super::super::bindings::ResourceWriteBits;
    use super::StageRecord;
    canon.vs.original_modules.clear();
    if let Some(ps) = &mut canon.ps {
        ps.original_modules.clear();
    }
    let mut translate = |stage: &StageRecord, index| -> Result<crate::gpu::shaders::Translated, &'static str> {
        let spec = stage.key_spec().map_err(|_| "spec_not_canonical")?;
        let lowered = if let Some(receipts) = receipts.as_deref_mut() {
            use crate::gpu::native_frame::issue::allwhy::what_if::translation_seal::stored;
            stored::translate(&stage.code, stage.code_hash, spec, &mut receipts[index])
        } else {
            crate::gpu::shaders::translate_native_code_unkept(&stage.code, stage.code_hash, spec)
        };
        lowered.map_err(|e| rdna::translate::pops::refusal(&e)
            .unwrap_or_else(|| super::shared::intern(&format!("translate_failed:{}", super::compute::normalized(&e)))))
    };
    let span = super::timer::begin();
    let translated = translate(&canon.vs, 0).and_then(|vt| {
        Ok((vt, canon.ps.as_ref().map(|ps| translate(ps, 1)).transpose()?))
    });
    span.end(super::timer::Phase::GfxTranslate);
    let (vt, pt) = match translated {
        Ok(both) => both,
        // The one fixed layout does not come from the translation: a stage that does not translate has its key all the same, and
        // the refusal is stored under it (a draw names it, not `store_miss`).
        Err(name) if canon.vs.key_spec().is_ok_and(|s| s.bindless) => {
            (canon.flags, canon.sgpr_pc, canon.bindings) = super::layout::native_layout();
            canon.push = true;
            return Ok(Some(name));
        }
        Err(name) => return Err(name),
    };
    // An export to the Z target reads the channels the pixel shader's SPI_SHADER_Z_FORMAT (the header's own record) enables.
    let mut z_format_differs = false;
    if let Some(ps) = canon.ps.as_ref() {
        if let (Some(inputs), Ok(insts)) = (recorded_pixel_inputs(&ps.header), rdna::decode_native_program(&ps.code)) {
            z_format_differs = insts.iter().any(|i| i.enc == rdna::Enc::Exp && i.exp_target() == 8 && !z_export_admits(inputs.depth_export_format, i));
        }
    }
    // Every distinct warning of the two stages is in the name (as many as three, each without its numbers).
    let mut said: Vec<String> = Vec::new();
    for w in vt.out.warnings.iter().chain(pt.iter().flat_map(|t| t.out.warnings.iter())) {
        let w = super::compute::normalized(w);
        if said.len() < 3 && !said.contains(&w) {
            said.push(w);
        }
    }
    let warned = (!said.is_empty()).then(|| super::shared::intern(&format!("translator_warning:{}", said.join(" | "))));
    let outs: Vec<&rdna::translate::Output> = std::iter::once(&vt.out).chain(pt.as_ref().map(|t| &t.out)).collect();
    canon.push = push_fits(&outs) || vt.spec.bindless;
    (canon.flags, canon.sgpr_pc, canon.bindings) = super::layout::layout(&vt, pt.as_ref(), canon.push);
    let finish = |stage: &mut StageRecord, t: &crate::gpu::shaders::Translated| {
        super::floatcensus::note_module(&t.out.spirv);
        stage.spirv_hash = super::words_hash(&crate::gpu::spirv_code::module_code_for_objects(&t.out.spirv));
        stage.write_bits = Some(t.plan.resources.iter().map(|resource| ResourceWriteBits {
            written: resource.written,
            global: match resource.kind {
                rdna::analysis::ResKind::Buffer => Some(false),
                rdna::analysis::ResKind::Global => Some(true),
                _ => None,
            },
        }).collect());
        stage.original_modules = vec![(stage.spec.clone(), stage.spirv_hash)];
    };
    finish(&mut canon.vs, &vt);
    if let (Some(stage), Some(t)) = (canon.ps.as_mut(), pt.as_ref()) {
        finish(stage, t);
    }
    canon.encode().map_err(|_| "program_record_invalid")?;
    // A bindless program has no set of its own (`layout::native_layout`: the table's set 0 and the push constant range): the push switch
    // (`setpool::push_switch`, a mode in the store's key) does not touch it, so it is stored the same where push descriptors are not offered.
    Ok(if z_format_differs { Some("mrtz_format_differs") } else { warned })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The Z format a pixel shader's header records against the channels its MRTZ export enables.
    #[test]
    fn z_format_admits_the_channels_it_carries() {
        assert!(z_format_admits(1, false, 0x1) && !z_format_admits(1, false, 0x2));
        assert!(z_format_admits(2, false, 0x3) && !z_format_admits(2, false, 0x4));
        assert!(z_format_admits(3, false, 0x9) && !z_format_admits(3, false, 0x2));
        assert!(z_format_admits(9, false, 0xF));
        assert!(z_format_admits(7, true, 0xF) && !z_format_admits(7, false, 0x3));
        assert!(z_format_admits(0, false, 0) && !z_format_admits(0, false, 0x1));
    }

    /// An MRTZ export (target 8) with the given COMPR and EN, as the decoder reads it.
    fn mrtz_export(compr: bool, en: u32) -> rdna::Inst {
        rdna::decode_native_program(&[0xf800_0000 | 1 << 11 | u32::from(compr) << 10 | 8 << 4 | en, 0, 0xbf81_0000]).unwrap().remove(0)
    }

    /// `export_enable_empty_color_no_write` against the Z format: an export with no enabled channel is admitted by every value of the 4-bit
    /// SPI_SHADER_Z_FORMAT field (0 to 15) with COMPR 0 and 1 (it reads no channel and takes the no-write path), the other pairings are
    /// the ones `z_format_admits_the_channels_it_carries` lists, and the admitted set of an export with channels is unchanged.
    #[test]
    fn every_z_format_admits_a_no_write_export_and_the_others_keep_their_channels() {
        for format in 0..16u8 {
            for compr in [false, true] {
                assert!(z_format_admits(format, compr, 0), "format {format} COMPR={compr}");
                assert!(z_export_admits(format, &mrtz_export(compr, 0)), "format {format} COMPR={compr}");
                assert!(rdna::translate::export_writes_nothing(&mrtz_export(compr, 0)));
                for en in 1..16u32 {
                    // What was admitted before the rule: the channels of the 32-bit formats, and any EN of the packed 16-bit unsigned format.
                    let before = match (compr, format) {
                        (false, 1) => en & !0x1 == 0,
                        (false, 2) => en & !0x3 == 0,
                        (false, 3) => en & !0x9 == 0,
                        (false, 9) => en & !0xF == 0,
                        (true, 7) => true,
                        _ => false,
                    };
                    assert_eq!(z_format_admits(format, compr, en), before, "format {format} COMPR={compr} EN={en:#x}");
                    assert_eq!(z_export_admits(format, &mrtz_export(compr, en)), before, "format {format} COMPR={compr} EN={en:#x}");
                }
            }
        }
        // Only an export with no enabled channel to a colour target or MRTZ is a no-write export: the NULL target and POS0 are not.
        let on = |target: u32| rdna::decode_native_program(&[0xf800_0000 | target << 4, 0, 0xbf81_0000]).unwrap().remove(0);
        assert!((0..=8).all(|t| rdna::translate::export_writes_nothing(&on(t))));
        assert!([9, 12, 20, 32].iter().all(|&t| !rdna::translate::export_writes_nothing(&on(t))));
    }

    fn bundle(entries: &[(u32, &[u8], &[u8])]) -> Vec<u8> {
        let mut out = vec![0u8; 8 + 20 * entries.len()];
        out[4..8].copy_from_slice(&(entries.len() as u32).to_le_bytes());
        for (i, (kind, code, object)) in entries.iter().enumerate() {
            let e = 8 + 20 * i;
            let off = (out.len() - (e + 16)) as u32;
            out[e..e + 4].copy_from_slice(&kind.to_le_bytes());
            out[e + 8..e + 12].copy_from_slice(&(code.len() as u32).to_le_bytes());
            out[e + 12..e + 16].copy_from_slice(&(object.len() as u32).to_le_bytes());
            out[e + 16..e + 20].copy_from_slice(&off.to_le_bytes());
            out.extend_from_slice(code);
            out.extend_from_slice(object);
        }
        out
    }

    #[test]
    fn a_bundle_gives_back_its_programs_byte_for_byte_and_every_bad_range_is_named() {
        let b = bundle(&[(2, &[1, 2, 3, 4], &[9; 8]), (1, &[5, 6, 7, 8], &[7; 4])]);
        let stages = read_bundle(&b).unwrap();
        assert_eq!(stages.len(), 2);
        assert_eq!((stages[0].kind, &stages[0].code[..], &stages[0].object[..]), (2, &[1u8, 2, 3, 4][..], &[9u8; 8][..]));
        assert_eq!(stages[1].kind, 1);
        // Cut short: the second program's object is past the end.
        assert_eq!(read_bundle(&b[..b.len() - 1]).err(), Some("bundle_range"));
        assert_eq!(read_bundle(&b[..6]).err(), Some("bundle_header"));
        assert_eq!(read_bundle(&[0; 12]).err(), Some("bundle_count"));
        let mut big = b.clone();
        big[4..8].copy_from_slice(&65u32.to_le_bytes());
        assert_eq!(read_bundle(&big).err(), Some("bundle_count"));
        // An offset that wraps is a range error, not a panic.
        let mut wrap = b.clone();
        wrap[8 + 16..8 + 20].copy_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(read_bundle(&wrap).err(), Some("bundle_range"));
    }

    #[test]
    fn an_object_pointer_is_from_its_own_address_and_out_of_range_is_named() {
        let mut object = vec![0u8; 0x130];
        // Field at 0x20 holds 0x100: the section starts at 0x120.
        object[0x20..0x28].copy_from_slice(&0x100u64.to_le_bytes());
        assert_eq!(section(&object, 0x20, 8), Ok(0x120..0x128));
        assert_eq!(section(&object, 0x20, 0x20), Err("object_pointer_range"));
        assert_eq!(section(&object, 0x18, 8), Err("object_pointer_null"));
        object[0x20..0x28].copy_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(section(&object, 0x20, 8), Err("object_pointer"));
    }

    /// A stage whose slots need more Locations than the device has is fitted (`rdna::translate::mrt_fit`): the decal pass's shape
    /// (two untyped slots the code does not type, two unsigned ones, two typed floats) is ten Locations and takes eight with the signed
    /// class of the two untyped slots dropped; a stage that fits is the one the code gives.
    #[test]
    fn a_stage_over_the_device_locations_is_fitted_and_one_that_fits_is_not() {
        use rdna::translate::{MRT_FLOAT_UINT, MRT_SPLIT};
        let formats = 1 | (1 << 4) | (1 << 8) | (1 << 12) | (4 << 16) | (4 << 20);
        let mut c = [None; 8];
        (c[0], c[1], c[2], c[3]) = (Some(MRT_SPLIT), Some(2), Some(MRT_SPLIT), Some(2));
        let f = Facts { exports: 0b11_1111, classes: c, ..Facts::default() };
        assert_eq!(output_locations_at(formats, &f, u32::MAX), 10);
        assert_eq!(mrt_fitted(formats, &f, 8), [MRT_FLOAT_UINT, 2, MRT_FLOAT_UINT, 2, 0, 0, 0, 0]);
        assert_eq!(mrt_fitted(formats, &f, 10), mrt_unfit(formats, &f));
    }

    #[test]
    fn a_pixel_stage_has_one_render_target_form_whatever_its_slots_and_targets_are() {
        use rdna::translate::{MRT_INTS, MRT_SPLIT};
        let facts = |exports: u8, classes: [Option<u8>; 8]| Facts { exports, classes, ..Facts::default() };
        let mut c = [None; 8];
        // Slot 0 format 9 (32_ABGR) untyped whose code does not say: all three classes. Slot 1 format 4 (16_ABGR): typed float.
        c[0] = Some(MRT_SPLIT);
        let one = mrt_variants(9 | (4 << 4), &facts(0b11, c));
        assert_eq!(one.len(), 1);
        assert_eq!((one[0][0], one[0][1]), (MRT_SPLIT, 0));
        // Untyped slots (1, 3) beside a typed uint one: still one form; the typed slot keeps its own class; the untyped ones take
        // the class their code gives them.
        c[0] = Some(2);
        c[2] = Some(MRT_INTS);
        let mixed = mrt_variants(1 | (7 << 4) | (3 << 8), &facts(0b111, c));
        assert_eq!(mixed.len(), 1);
        assert_eq!((mixed[0][0], mixed[0][1], mixed[0][2]), (2, MrtClass::Uint.spec_value(), MRT_INTS));
        // An untyped slot the code does not export is class 0 (no output is written for it).
        assert_eq!(mrt_variants(9, &facts(0, [None; 8]))[0][0], 0);
        assert_eq!(mrt_slots(9, 0b1), vec![0]);
        assert_eq!(mrt_unexported(9, 0), vec![0]);
        // Typed uint and sint export formats carry their own class.
        let classes = mrt_variants(7 | (8 << 4), &facts(0b11, [None; 8]));
        assert_eq!(classes.len(), 1);
        assert_eq!((classes[0][0], classes[0][1]), (MrtClass::Uint.spec_value(), MrtClass::Sint.spec_value()));
        // The Locations: as many as the slot's output classes, one for a typed or a float, signed or unsigned one, in slot order; a stage
        // with no multi-class slot is slot n at n.
        let mrt = |formats: u32, exported: u8, classes: [Option<u8>; 8]| {
            let class = mrt_variants(formats, &facts(exported, classes))[0];
            let spec: [rdna::translate::MrtSpec; 8] = std::array::from_fn(|n| rdna::translate::MrtSpec { export_format: ((formats >> (4 * n)) & 0xf) as u8, class: class[n], swz: 0 });
            (rdna::translate::mrt_locations(&spec, u32::from(exported)), rdna::translate::mrt_location_count(&spec, u32::from(exported)))
        };
        let mut c = [None; 8];
        c[0] = Some(MRT_SPLIT);
        c[2] = Some(MRT_INTS);
        let (at, count) = mrt(9 | (4 << 4) | (9 << 8), 0b111, c);
        assert_eq!((at[0], at[1], at[2], count), (0, 3, 4, 6));
        c[0] = Some(1);
        c[2] = Some(0);
        let (at, count) = mrt(9 | (4 << 4) | (9 << 8), 0b111, c);
        assert_eq!((at[0], at[1], at[2], count), (0, 1, 2, 3));
        let (at, count) = mrt(4 | (4 << 4), 0b11, [None; 8]);
        assert_eq!((at[0], at[1], count), (0, 1, 2));
        c[1] = Some(MRT_SPLIT);
        let (at, _) = mrt(9 | (9 << 4), 0b10, c);
        assert_eq!((at[0], at[1]), (u32::MAX, 0));
    }

    #[test]
    fn a_filtered_or_compared_image_is_float_only_and_a_compared_image_is_always_a_depth_comparison() {
        let filtered = ImageUse { dims: [1u8].into(), filtered: true, ..ImageUse::default() };
        assert_eq!(image_classes(&filtered), &[NumClass::Float]);
        let load = ImageUse { dims: [1u8].into(), ..ImageUse::default() };
        assert_eq!(image_classes(&load).len(), 3);
        // One form: a compared image is one depth-comparison form, a table of them one form per class.
        let compared = ImageUse { dims: [1u8].into(), compared: true, ..ImageUse::default() };
        assert_eq!(image_choices(&compared, false), vec![ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: true }]);
        assert_eq!(image_choices(&compared, true).len(), 1);
        // A cube dimension is one cube array form; a 3D image one.
        let cube = ImageUse { dims: [3u8].into(), filtered: true, ..ImageUse::default() };
        assert_eq!(image_dims(&cube), vec![ImageDim::Cube, ImageDim::CubeArray]);
        assert_eq!(image_choices(&cube, false), vec![ResSpec::Image { dim: ImageDim::CubeArray, class: NumClass::Float, depth: false }]);
        assert_eq!(image_dims(&ImageUse { dims: [2u8].into(), ..ImageUse::default() }), vec![ImageDim::D3]);
    }

    #[test]
    fn a_plain_image_and_a_table_are_one_class_agnostic_form() {
        // A load names no number type: one form whatever the T#'s format, and a cube is a cube array.
        let load = ImageUse { dims: [1u8].into(), ..ImageUse::default() };
        assert_eq!(image_choices(&load, false), vec![ResSpec::Image { dim: ImageDim::D2, class: NumClass::Any, depth: false }]);
        let cube_store = ImageUse { dims: [3u8].into(), written: true, ..ImageUse::default() };
        assert_eq!(image_choices(&cube_store, false), vec![ResSpec::Image { dim: ImageDim::CubeArray, class: NumClass::Any, depth: false }]);
        // A filtered or compared image stays float; a table of plain images is one form of no one class too.
        let filtered = ImageUse { dims: [1u8].into(), filtered: true, ..ImageUse::default() };
        assert_eq!(image_choices(&filtered, false), vec![ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false }]);
        assert_eq!(image_choices(&load, true), vec![ResSpec::Image { dim: ImageDim::D2, class: NumClass::Any, depth: false }]);
        assert_eq!(image_choices(&filtered, true), vec![ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false }]);
        // A table read as cubes is one form, a cube array, as a plain cube image is.
        let cubes = ImageUse { dims: [3u8].into(), ..ImageUse::default() };
        assert_eq!(image_choices(&cubes, true), vec![ResSpec::Image { dim: ImageDim::CubeArray, class: NumClass::Any, depth: false }]);
        // An image the code applies atomics to needs a 32-bit integer image: the class its operations name, never the T#'s.
        let umax = ImageUse { dims: [0u8].into(), written: true, atomic: Some(NumClass::Uint), ..ImageUse::default() };
        assert_eq!(image_choices(&umax, false), vec![ResSpec::Image { dim: ImageDim::D1, class: NumClass::Uint, depth: false }]);
        assert_eq!(image_classes(&umax), &[NumClass::Uint]);
        assert!(!umax.class_agnostic());
    }

    /// A minimal vertex (NGG) object as the files lay it out: the registration prefix (`RegisteredStage::read`), the SH pairs of the
    /// program address and RSRC2 at 0x60, and the 0x30-byte specials block at 0x80 (its third word 0x2d5). `code_bytes` is the code
    /// size the object states and `stage` its stage byte (2 vertex, 1 pixel).
    fn vertex_object(code_bytes: u32, stage: u8) -> Vec<u8> {
        let mut o = vec![0u8; 0xb0];
        o[0..4].copy_from_slice(&0x3433_3231u32.to_le_bytes());
        o[4..8].copy_from_slice(&0x18u32.to_le_bytes());
        let len = o.len() as u32;
        o[0x40..0x44].copy_from_slice(&len.to_le_bytes());
        o[0x44..0x48].copy_from_slice(&code_bytes.to_le_bytes());
        o[0x58] = 0x30;
        o[0x5a] = stage;
        o[0x5c] = 4;
        // The pointer fields hold the offset from their own address: the SH pairs at 0x60, the specials at 0x80.
        o[0x20..0x28].copy_from_slice(&0x40u64.to_le_bytes());
        o[0x28..0x30].copy_from_slice(&0x58u64.to_le_bytes());
        for (i, (reg, value)) in [(NGG_PGM_LO, 0u32), (NGG_PGM_LO + 1, 0), (GS_RSRC1_PAIR, 0x402c_0000), (GS_RSRC2_PAIR, 0x1234)].into_iter().enumerate() {
            o[0x60 + 8 * i..0x64 + 8 * i].copy_from_slice(&reg.to_le_bytes());
            o[0x64 + 8 * i..0x68 + 8 * i].copy_from_slice(&value.to_le_bytes());
        }
        o[0x88..0x8c].copy_from_slice(&0x2d5u32.to_le_bytes());
        o
    }

    /// Row proof-0194 (a program file whose stage kind is not graphics or compute) and proof-0193 (code size and empty code), by the
    /// rules `Stage::from_raw`, `ObjectView::parse` and `compute_capture` state: each refusal is raised for its own cause and a
    /// program that meets the rules is built.
    #[test]
    fn a_file_program_that_is_not_a_stage_the_store_builds_is_named_by_its_own_cause() {
        let end = 0xBF81_0000u32.to_le_bytes().repeat(2);
        let raw = |kind: u32, code: &[u8], object: Vec<u8>| RawStage { kind, code: code.to_vec(), object };
        // The rule holds for a vertex program that meets it: its code hash is the hash of its decoded words.
        let good = Stage::from_raw(&raw(BUNDLE_VERTEX, &end, vertex_object(8, 2))).ok().expect("a well formed vertex object is a stage");
        assert_eq!(good.kind, BUNDLE_VERTEX);
        assert_eq!(good.code_hash, hash_words(&good.code));
        // 0194: a stage number that is neither pixel (1) nor vertex (2) is no graphics stage (3 is the one the game's files hold; 0 is compute).
        for kind in [0, 3, 4, u32::MAX] {
            assert_eq!(Stage::from_raw(&raw(kind, &end, vertex_object(8, 2))).err(), Some("stage_not_graphics"), "stage {kind}");
        }
        // 0194: the stage number says vertex (or pixel) and the object's own stage byte does not.
        assert_eq!(Stage::from_raw(&raw(BUNDLE_VERTEX, &end, vertex_object(8, 1))).err(), Some("object_stage_kind"));
        assert_eq!(Stage::from_raw(&raw(BUNDLE_PIXEL, &end, vertex_object(8, 2))).err(), Some("object_stage_kind"));
        assert_eq!(Stage::from_raw(&raw(BUNDLE_VERTEX, &end, vertex_object(8, 0))).err(), Some("object_stage_kind"));
        assert_eq!(Stage::from_raw(&raw(BUNDLE_VERTEX, &end, vec![0; 0x5f])).err(), Some("object_stage_kind"));
        // 0194, compute side: a program that is not stage 0, or whose object's stage byte is not compute.
        let compute_object = |code_bytes: u32| {
            let mut o = vec![0u8; 0x60];
            o[0x40..0x44].copy_from_slice(&0x60u32.to_le_bytes());
            o[0x44..0x48].copy_from_slice(&code_bytes.to_le_bytes());
            o
        };
        assert_eq!(compute_capture(&raw(BUNDLE_VERTEX, &end, compute_object(8))).err(), Some("object_stage_kind"));
        let mut not_compute = compute_object(8);
        not_compute[0x5a] = 2;
        assert_eq!(compute_capture(&raw(BUNDLE_COMPUTE, &end, not_compute)).err(), Some("object_stage_kind"));
        // 0193: code that is not whole words (the graphics and the compute rule), and an empty program, which the registration
        // range (4 bytes to 256 KiB, `RegisteredStage::read`) refuses before `code_empty` could be asked.
        assert_eq!(Stage::from_raw(&raw(BUNDLE_VERTEX, &end[..6], vertex_object(6, 2))).err(), Some("code_size"));
        assert_eq!(compute_capture(&raw(BUNDLE_COMPUTE, &end[..6], compute_object(6))).err(), Some("code_size"));
        assert_eq!(Stage::from_raw(&raw(BUNDLE_VERTEX, &[], vertex_object(0, 2))).err(), Some("object_registration"));
        assert!(rdna::decode_native_program(&[]).map_or(true, |insts| insts.is_empty()), "a program with no instruction is what `code_empty` names");
    }

    /// Row COVVGT-0010 on the file side: a vertex bundle's object of stage 6 is the geometry stage (the merged ES+GS program), a stage of the set whose
    /// output class is its own VGT_GS_OUT_PRIM_TYPE pair (the specials block holds it in the game's two programs), whose spec carries the LDS size of
    /// its RSRC2_GS in the compute layout (`meshgs::cs_rsrc2_of`), whose SHARED_VGPR_CNT is the vertex stage's field, and which has no room for the draw words past 22 user SGPRs.
    /// Stage 2 is as it was (no output class).
    #[test]
    fn a_geometry_object_is_a_stage_of_the_set_with_the_output_class_its_header_names() {
        use rdna::translate::MeshOut;
        let end = 0xBF81_0000u32.to_le_bytes().repeat(2);
        let raw = |object: Vec<u8>| RawStage { kind: BUNDLE_VERTEX, code: end.clone(), object };
        let put = |o: &mut Vec<u8>, at: usize, v: u32| o[at..at + 4].copy_from_slice(&v.to_le_bytes());
        // RSRC2_GS: 2 user SGPRs (bits 5:1) and 19 units of LDS (bits 26:19); the specials' fifth pair (offset 0x20 of the block at 0x80) is the class.
        let object = |class: Option<u32>| {
            let mut o = vertex_object(8, 6);
            put(&mut o, 0x7c, 4 | 19 << 19);
            if let Some(v) = class {
                put(&mut o, 0xa0, 0x29B);
                put(&mut o, 0xa4, v);
            }
            o
        };
        let view = |o: Vec<u8>| ObjectView::parse(BUNDLE_VERTEX, &o, &end);
        // No class in the header: named, as the object of the stage 2 has none to name.
        assert_eq!(view(object(None)).err(), Some(rdna::translate::meshgs::OUT_PRIM_MISSING));
        let triangles = view(object(Some(2))).ok().expect("a geometry object with its class");
        assert_eq!(triangles.mesh, Some(MeshOut::Triangles));
        assert_eq!((triangles.user_sgprs, triangles.trap_present), (2, rdna::translate::meshgs::cs_rsrc2_of(4 | 19 << 19)));
        assert_eq!(rdna::translate::meshgs::lds_dwords(triangles.trap_present), 19 * 128);
        let mut shared = object(Some(2));
        put(&mut shared, 0x7c, 4 | 19 << 19 | 3 << 28);
        assert_eq!(view(shared).ok().map(|v| v.shared_vgprs), Some(3), "SHARED_VGPR_CNT is RSRC2 [31:28], as the vertex stage's");
        assert_eq!(view(object(Some(0))).ok().map(|v| v.mesh), Some(Some(MeshOut::Points)));
        assert_eq!(view(object(Some(1))).ok().map(|v| v.mesh), Some(Some(MeshOut::Lines)));
        assert_eq!(view(object(Some(3))).err(), Some(rdna::translate::meshgs::OUT_PRIM_RECT));
        assert_eq!(view(object(Some(7))).err(), Some(rdna::translate::meshgs::OUT_PRIM_RESERVED));
        // Two pairs for the class are no answer.
        let mut twice = object(Some(2));
        put(&mut twice, 0xa8, 0x29B);
        put(&mut twice, 0xac, 2);
        assert_eq!(view(twice).err(), Some(rdna::translate::meshgs::OUT_PRIM_MISSING));
        // The draw words go after the stage's user words in its 32-dword user area: 23 user SGPRs leave 9 dwords.
        let mut full = object(Some(2));
        put(&mut full, 0x7c, 23 << 1);
        assert_eq!(view(full).err(), Some(rdna::translate::meshgs::USER_WORDS_OVER_RECORD));
        let mut fits = object(Some(2));
        put(&mut fits, 0x7c, 22 << 1);
        assert!(view(fits).is_ok());
        // The stage 2 object has no class, whatever its specials hold, and is read as before.
        let mut vertex = vertex_object(8, 2);
        put(&mut vertex, 0xa0, 0x29B);
        put(&mut vertex, 0xa4, 2);
        assert_eq!(view(vertex).ok().map(|v| v.mesh), Some(None));
        assert!(Stage::from_raw(&raw(object(Some(2)))).is_ok());
    }

    /// Row miss-0002 (a vertex program of the executable's own code): the executable's vertex objects, placed by the game's own data
    /// (`ebootset`), are stages of the set under their code hash, one that a file holds with the same content is the file's, and each
    /// is a vertex stage with no pixel partner of its own (`all_pairs` joins it where the interface fits).
    #[test]
    fn an_executable_vertex_object_is_a_stage_of_the_set_under_its_code_hash_and_a_files_equal_one_is_the_files() {
        use super::super::ebootset::{EbootProgram, EbootSet, Proof};
        let code = |first: u32| [first, 0xBF81_0000u32].iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let raw = |first: u32| RawStage { kind: BUNDLE_VERTEX, code: code(first), object: vertex_object(8, 2) };
        let program = |at: u64, first: u32| EbootProgram { object_at: at, code_at: 0x9000 + at, raw: raw(first), proof: Proof::Slot };
        let mut set = GameSet::default();
        let in_files = set.add_stage(&raw(0xBF80_0001)).unwrap();
        let e = EbootSet { graphics: vec![program(0x1000, 0xBF80_0002), program(0x2000, 0xBF80_0001)], ..Default::default() };
        set.add_eboot(&e);
        // The first is a new stage of the executable's, under the hash of its decoded words; the second is the file's.
        assert_eq!((set.stages.len(), set.eboot.len(), set.eboot_in_files), (2, 1, 1));
        let made = *set.eboot.iter().next().unwrap();
        assert_ne!(made, in_files);
        assert_eq!((set.stages[made].kind, set.stages[made].code_hash), (BUNDLE_VERTEX, hash_words(&[0xBF80_0002, 0xBF81_0000])));
        assert!(set.vertex_only.contains(&made) && !set.vertex_only.contains(&in_files));
        assert_eq!(set.file_stages(BUNDLE_VERTEX), 1);
        // An object that does not read is counted by its name and makes no stage.
        let mut bad = program(0x3000, 0xBF80_0003);
        bad.raw.object[0x5a] = 1;
        set.add_eboot(&EbootSet { graphics: vec![bad], ..Default::default() });
        assert_eq!((set.stages.len(), set.refused.get("object_stage_kind").copied()), (2, Some(1)));
    }

    /// Research probe (ignored; `DS_R4_GAME` names the game's folder): the executable's built-in programs and the three game files
    /// the whole set refuses, as lines `R4 ...` for the coverage round that reads them.
    #[test]
    #[ignore = "reads the game's files, named by DS_R4_GAME"]
    fn r4_probe() {
        let game = std::path::PathBuf::from(std::env::var("DS_R4_GAME").expect("DS_R4_GAME"));
        let eboot = super::super::ebootset::read(&game);
        println!("R4 EBOOT compute={} graphics={} unresolved={} layout_only={} unread={:?}", eboot.programs.len(), eboot.graphics.len(), eboot.unresolved, eboot.layout_only, eboot.unread);
        for g in &eboot.graphics {
            match Stage::from_raw(&g.raw) {
                Ok(s) => println!("R4 EBOOT_GFX object_at={:#x} code_at={:#x} kind={} code_hash={:016x} words={} code_bytes={}", g.object_at, g.code_at, s.kind, s.code_hash, s.code.len(), g.raw.code.len()),
                Err(name) => println!("R4 EBOOT_GFX object_at={:#x} code_at={:#x} refused={name}", g.object_at, g.code_at),
            }
        }
        let mut seen = BTreeMap::<(String, u16), u32>::new();
        for p in &eboot.programs {
            match compute_capture(&p.raw) {
                Ok(cap) => {
                    let regs = super::super::compute::ComputeRegs::read(&cap.header).unwrap();
                    let insts = rdna::decode_native_program(&cap.code).unwrap();
                    for i in &insts {
                        *seen.entry((format!("{:?}", i.enc), i.op)).or_default() += 1;
                    }
                    println!("R4 EBOOT_CS code_hash={:016x} words={} insts={} threads={:?} user_sgprs={} lds_dwords={} rsrc2={:#x}", cap.code_hash, cap.code.len(), insts.len(), regs.num_thread, regs.user_sgprs(), regs.lds_dwords(), regs.rsrc2);
                }
                Err(name) => println!("R4 EBOOT_CS refused={name} object_at={:#x}", p.object_at),
            }
        }
        for ((enc, op), n) in &seen {
            println!("R4 EBOOT_OP {enc} {op} {n}");
        }
        let (mut files, mut refused) = (0u32, 0u32);
        wholeset_scan_for_probe(&game, &mut files, &mut refused);
        println!("R4 FILES scanned={files} refused_programs={refused}");
    }

    /// Research probe (ignored; `DS_R4_GAME` names the game's folder), covcomp2 census: how many distinct compute programs of the game (its
    /// files and the executable's own, counted once by code hash) have each kind the second pass of the compute dispatch registers makes a rule
    /// for. Lines `COVCOMP2 <key> programs=<n>`; the rules (`compute.rs` program_use_refusal, the partial-group lane layout, the ordered-count
    /// refusal) quote these counts.
    #[test]
    #[ignore = "reads the game's files, named by DS_R4_GAME"]
    fn covcomp2_census_of_compute_program_kinds() {
        use super::super::compute::ComputeRegs;
        let game = std::path::PathBuf::from(std::env::var("DS_R4_GAME").expect("DS_R4_GAME"));
        let mut kinds: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
        let mut note = |key: &str, hash: u64| {
            kinds.entry(key.to_string()).or_default().insert(hash);
        };
        let add = |raw: &RawStage, note: &mut dyn FnMut(&str, u64)| {
            let Ok(cap) = compute_capture(raw) else { return };
            let Ok(regs) = ComputeRegs::read(&cap.header) else { return };
            let h = cap.code_hash;
            note("compute_programs", h);
            if regs.rsrc1 & (1 << 20) != 0 { note("header_PRIV=1", h); }
            if regs.rsrc1 & (1 << 31) != 0 { note("header_FWD_PROGRESS=1", h); }
            if regs.rsrc2 & 1 != 0 { note("header_SCRATCH_EN=1", h); }
            if regs.rsrc2 & (1 << 10) != 0 { note("header_TG_SIZE_EN=1", h); }
            if ComputeRegs::sh_pairs(&cap.header).is_ok_and(|p| p.iter().any(|&(r, v)| r == 0x228 && v & 0xF != 0)) { note("header_SHARED_VGPR_CNT!=0", h); }
            for (k, axis) in ["x", "y", "z"].into_iter().enumerate() {
                if regs.num_thread[k] >> 16 != 0 { note(&format!("header_NUM_THREAD_PARTIAL_{axis}!=0"), h); }
            }
            if regs.num_thread.iter().map(|&w| (w & 0xFFFF).max(1)).product::<u32>() > 1 { note("local_size_product>1", h); }
            let Ok(insts) = rdna::decode_native_program(&cap.code) else { note("undecodable", h); return };
            let uses = crate::gpu::native_frame::compute::reguse::uses_of(&insts, regs.rsrc2);
            if uses.names_ttmp { note("code_names_ttmp", h); }
            if uses.ttmp_read { note("code_ttmp_source_operand", h); }
            if uses.ttmp_write { note("code_ttmp_destination_operand", h); }
            if insts.iter().any(|i| i.base_name().is_some_and(|n| n.starts_with("s_movrel") || n.starts_with("s_set_gpr_idx") || n.starts_with("s_subvector"))) { note("code_movrel_or_gpr_idx", h); }
            if uses.reads_hw_state { note("code_reads_hw_state", h); }
            if uses.memory_read_loop { note("code_memory_read_loop", h); }
            if uses.lane_layout { note("code_lane_layout", h); }
            if uses.scratch_touched { note("code_scratch_touched", h); }
            if regs.rsrc1 & (1 << 31) != 0 && uses.memory_read_loop { note("FWD_PROGRESS=1_with_memory_read_loop", h); }
            if regs.rsrc1 & (1 << 20) != 0 && (uses.names_ttmp || uses.reads_hw_state) { note("PRIV=1_with_ttmp_or_hw_state", h); }
            for i in &insts {
                let name = i.base_name().unwrap_or("");
                if name == "ds_ordered_count" { note("ds_ordered_count", h); }
                if name.starts_with("ds_gws_") { note("ds_gws", h); }
                if name == "s_trap" { note("s_trap", h); }
                if matches!(i.enc, rdna::Enc::Ds) && i.ds_gds() { note("ds_with_gds_bit", h); }
            }
        };
        let eboot = super::super::ebootset::read(&game);
        for p in &eboot.programs {
            add(&p.raw, &mut |k, h| note(k, h));
        }
        let files = scan_raw(&game, |raw| {
            if raw.kind == BUNDLE_COMPUTE {
                add(raw, &mut |k, h| note(k, h));
            }
        }).unwrap();
        println!("COVCOMP2 files_scanned={files}");
        for (key, set) in &kinds {
            println!("COVCOMP2 {key} programs={}", set.len());
        }
    }

    /// Research probe (ignored; `DS_R4_GAME` names the game's folder), covcomp3 cost of the partial-group word. Every distinct compute program of
    /// the game with more than one thread per group is translated in the store's own form (bindless, wave64) three ways: without the word, with it, and
    /// without the word and without the entry shortcut (`Spec::known_active` false: what a module that cannot keep `known_active` has to guard). Lines
    /// `COVCOMP3 <key> <n>`: the modules, their modes, the modules whose translation without the word has `known_active` pcs (A), of them the ones
    /// that keep them with the word (E: early-exit form) and those that lose them (D), the pcs, and the guards (selects and selection merges)
    /// the lost shortcut costs in A (what the covcomp2 rule added to every whole launch of these modules) and in D (what is left after covcomp3).
    #[test]
    #[ignore = "reads the game's files, named by DS_R4_GAME"]
    fn covcomp3_cost_of_the_partial_group_word() {
        use super::super::compute::{lower_offered_with, translate_specialization};
        let game = std::path::PathBuf::from(std::env::var("DS_R4_GAME").expect("DS_R4_GAME"));
        let mut seen = BTreeSet::<u64>::new();
        let mut stats = BTreeMap::<String, u64>::new();
        let started = std::time::Instant::now();
        let cap_secs = std::env::var("DS_COVCOMP3_SECS").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1100);
        let stride = std::env::var("DS_COVCOMP3_STRIDE").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1).max(1);
        // covcomp4c: `DS_COVCOMP3_OFFSET` = j picks the programs whose position in the census is j modulo the stride, and `DS_COVCOMP3_THREADS` = n
        // translates the chosen programs on n threads (the translator keeps no state between modules; the lines are summed over the threads).
        let offset = std::env::var("DS_COVCOMP3_OFFSET").ok().and_then(|v| v.parse::<u64>().ok()).unwrap_or(0);
        let threads = std::env::var("DS_COVCOMP3_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).max(1);
        let mut seen_multi = 0u64;
        let mut chosen: Vec<super::super::compute::ComputeCapture> = Vec::new();
        let mut collect = |raw: &RawStage| {
            let Ok(cap) = compute_capture(raw) else { return };
            if !seen.insert(cap.code_hash) {
                return;
            }
            let Ok(regs) = super::super::compute::ComputeRegs::read(&cap.header) else { return };
            if regs.num_thread.iter().map(|&w| (w & 0xFFFF).max(1)).product::<u32>() <= 1 {
                *stats.entry("programs_of_one_thread".into()).or_default() += 1;
                return;
            }
            // A stride sample (named in the output, never silent): `DS_COVCOMP3_STRIDE` = k translates every k-th program of the census; the others
            // are only counted.
            seen_multi += 1;
            if (seen_multi - 1) % stride != offset % stride {
                *stats.entry("not_translated_by_the_stride_sample".into()).or_default() += 1;
                return;
            }
            chosen.push(cap);
        };
        let eboot = super::super::ebootset::read(&game);
        for p in &eboot.programs {
            collect(&p.raw);
        }
        let files = scan_raw(&game, |raw| {
            if raw.kind == BUNDLE_COMPUTE {
                collect(raw);
            }
        }).unwrap();
        println!("COVCOMP3 files_scanned={files} bindless_records={} programs_to_translate={} threads={threads}", super::super::tool::bindless_records(), chosen.len());
        let offer = crate::gpu::offer_modes::current().lod_offer();
        let ops = |spirv: &[u32], wanted: &[u32]| {
            let (mut i, mut n) = (5, 0u64);
            while i < spirv.len() {
                n += u64::from(wanted.contains(&(spirv[i] & 0xFFFF)));
                i += ((spirv[i] >> 16) as usize).max(1);
            }
            n
        };
        let guards = |spirv: &[u32]| ops(spirv, &[169, 247]);
        let process = |cap: &super::super::compute::ComputeCapture, stats: &mut BTreeMap<String, u64>| {
            let mut bump = |k: &str, n: u64| *stats.entry(k.to_string()).or_default() += n;
            // A time cap (named in the output, never silent): past it a program is only counted.
            if started.elapsed().as_secs() > cap_secs {
                bump("not_translated_after_the_time_cap", 1);
                return;
            }
            let result = lower_offered_with(cap, true, None, true, false, true, &offer, |words, hash, spec| {
                let mut off = spec.clone();
                off.partial_tail = false;
                let off_t = translate_specialization(words, hash, off.clone())?;
                let on_t = translate_specialization(words, hash, spec.clone());
                bump("modules", 1);
                for (key, yes) in [("mode_wave_masks", off_t.1.out.wave_masks), ("mode_sg_waves", off_t.1.out.sg_waves), ("mode_lockstep", off_t.1.out.lockstep)] {
                    if yes { bump(key, 1); }
                }
                let on_t = match on_t {
                    Ok(t) => t,
                    Err(e) => {
                        bump("with_word_translation_refused", 1);
                        bump(&format!("with_word_refused_by:{}:{}", e.name, e.detail.chars().take(80).collect::<String>()), 1);
                        return Ok(off_t);
                    }
                };
                if !on_t.1.out.partial_tail { bump("word_declined", 1); }
                if ops(&on_t.1.out.spirv, &[253]) > ops(&off_t.1.out.spirv, &[253]) { bump("early_exit_form_modules", 1); }
                // covcomp4c: the two-body form (the word's branch ends in one OpUnreachable, 255) and what the word adds to every module: guards and SPIR-V words.
                let two_body = ops(&on_t.1.out.spirv, &[255]) > ops(&off_t.1.out.spirv, &[255]);
                if two_body {
                    bump("two_body_modules", 1);
                    bump("two_body_spirv_words_with_word", on_t.1.out.spirv.len() as u64);
                    bump("two_body_spirv_words_without_word", off_t.1.out.spirv.len() as u64);
                }
                bump("guards_added_by_the_word", guards(&on_t.1.out.spirv).saturating_sub(guards(&off_t.1.out.spirv)));
                let a = off_t.1.out.known_active;
                if a > 0 {
                    bump("A_modules_with_known_active", 1);
                    bump("A_known_active_pcs", u64::from(a));
                    let mut no_shortcut = off.clone();
                    no_shortcut.known_active = false;
                    let nk_t = translate_specialization(words, hash, no_shortcut)?;
                    let lost = guards(&nk_t.1.out.spirv).saturating_sub(guards(&off_t.1.out.spirv));
                    bump("A_guards_the_lost_shortcut_costs", lost);
                    if on_t.1.out.known_active == a {
                        bump("E_modules_keep_known_active", 1);
                        if two_body { bump("E2_of_them_two_body_modules", 1); }
                    } else {
                        bump("D_modules_lose_known_active", 1);
                        bump("D_known_active_pcs", u64::from(a));
                        bump("D_guards_left", lost);
                    }
                }
                bump("spirv_words_without_word", off_t.1.out.spirv.len() as u64);
                bump("spirv_words_with_word", on_t.1.out.spirv.len() as u64);
                Ok(on_t)
            });
            if let Err(e) = result {
                bump(&format!("refused:{}", e.name), 1);
            }
        };
        let next = std::sync::atomic::AtomicUsize::new(0);
        let merged = std::sync::Mutex::new(BTreeMap::<String, u64>::new());
        std::thread::scope(|scope| {
            for _ in 0..threads {
                std::thread::Builder::new().stack_size(256 << 20).spawn_scoped(scope, || {
                    let mut local = BTreeMap::<String, u64>::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(cap) = chosen.get(i) else { break };
                        process(cap, &mut local);
                    }
                    let mut all = merged.lock().unwrap();
                    for (k, n) in local {
                        *all.entry(k).or_default() += n;
                    }
                }).unwrap();
            }
        });
        for (k, n) in merged.into_inner().unwrap() {
            *stats.entry(k).or_default() += n;
        }
        for (key, n) in &stats {
            println!("COVCOMP3 {key} {n}");
        }
    }

    fn wholeset_scan_for_probe(game: &Path, files: &mut u32, refused: &mut u32) {
        let mut shown = BTreeSet::new();
        *files = scan(game, |folder, bytes| {
            let Ok(stages) = read_bundle(bytes) else { return };
            for raw in &stages {
                if raw.kind == BUNDLE_COMPUTE {
                    continue;
                }
                if let Err(name) = ObjectView::parse(raw.kind, &raw.object, &raw.code) {
                    if matches!(name, "stage_not_graphics" | "object_stage_kind") && shown.insert((raw.kind, raw.code.len(), raw.object.len())) {
                        *refused += 1;
                        println!("R4 FILE_REFUSED {name} folder={folder} stage_number={} object_stage_byte={:?} object_bytes={} code_bytes={} code_hash={:016x}",
                            raw.kind, raw.object.get(0x5a), raw.object.len(), raw.code.len(), hash_words(&raw.code.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect::<Vec<_>>()));
                    }
                }
            }
        }).unwrap_or(0);
    }

    /// The census of the shader program register values the game's own programs set (the `covspish2` piece, step 1): every graphics stage of the whole-game set
    /// (the bundles and the executable's built-in programs, `DS_R4_GAME` names the folder), counted by the value of each field whose value has no rule yet or a
    /// refusal: `COVSPISH2 <stage> <field>=<value> programs=<n>`. Programs are counted once by their registered content hash.
    #[test]
    #[ignore = "reads the game's files, named by DS_R4_GAME"]
    fn covspish2_census_of_program_register_values() {
        let game = std::path::PathBuf::from(std::env::var("DS_R4_GAME").expect("DS_R4_GAME"));
        let mut seen = BTreeSet::new();
        let mut table = BTreeMap::<String, u32>::new();
        let mut total = [0u32; 3];
        let mut one = |raw: &RawStage| {
            if !matches!(raw.kind, BUNDLE_PIXEL | BUNDLE_VERTEX) || raw.object.len() < 0x60 {
                return;
            }
            let kind = raw.kind;
            if !seen.insert((kind, hash_words(&raw.code.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect::<Vec<_>>()), hash_words(&raw.object.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect::<Vec<_>>()))) {
                return;
            }
            let (cx, sh) = (usize::from(raw.object[0x5b]), usize::from(raw.object[0x5c]));
            let pairs = |field: usize, n: usize| section(&raw.object, field, 8 * n).map(|r| raw.object[r].chunks_exact(8).map(|p| (rd32(p, 0).unwrap(), rd32(p, 4).unwrap())).collect::<Vec<_>>()).unwrap_or_default();
            let (cxp, shp) = (pairs(0x18, cx), pairs(0x20, sh));
            let get = |v: &[(u32, u32)], reg: u32| v.iter().find(|p| p.0 == reg).map(|p| p.1);
            let ngg = kind == BUNDLE_VERTEX;
            total[kind as usize] += 1;
            let mut put = |name: &str, v: u32| *table.entry(format!("{} {name}={v}", if ngg { "ngg" } else { "ps" })).or_default() += 1;
            let (r1p, r2p) = if ngg { (GS_RSRC1_PAIR, GS_RSRC2_PAIR) } else { (PS_RSRC1_PAIR, PS_RSRC2_PAIR) };
            let (Some(r1), Some(r2)) = (get(&shp, r1p), get(&shp, r2p)) else { put("rsrc_missing", 1); return };
            let bit = |w: u32, b: u32| w >> b & 1;
            let fm = r1 >> 12 & 0xFF;
            put("FP_ROUND32", fm & 3);
            put("FP_ROUND16_64", fm >> 2 & 3);
            put("FP_DENORM32", fm >> 4 & 3);
            put("FP_DENORM16_64", fm >> 6 & 3);
            put("DX10_CLAMP", bit(r1, 21));
            put("IEEE_MODE", bit(r1, 23));
            put("PRIV", bit(r1, 20));
            put("FP16_OVFL", bit(r1, if ngg { 31 } else { 29 }));
            put("EXCP_EN_nonzero", u32::from((r2 >> if ngg { 7 } else { 16 } & 0x1FF) != 0));
            put("TRAP_PRESENT", bit(r2, 6));
            put("SCRATCH_EN", bit(r2, 0));
            put("EXCP_EN_nonzero_with_TRAP_PRESENT", u32::from((r2 >> if ngg { 7 } else { 16 } & 0x1FF) != 0 && bit(r2, 6) == 1));
            if ngg {
                put("ES_VGPR_COMP_CNT", r2 >> 16 & 3);
                put("OC_LDS_EN", bit(r2, 18));
                if let Some(idx) = get(&cxp, 0x1C2) {
                    put("IDX0_EXPORT_FORMAT", idx & 0xF);
                } else {
                    put("IDX0_EXPORT_FORMAT_absent", 1);
                }
            } else {
                put("LOAD_PROVOKING_VTX", bit(r1, 27));
                put("WAVE_CNT_EN", bit(r2, 7));
            }
            let words: Vec<u32> = raw.code.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
            match rdna::decode_native_program(&words) {
                Ok(insts) => {
                    let trap = insts.iter().any(|i| i.enc == rdna::Enc::Sopp && i.op == 0x12);
                    put("S_TRAP_in_code", u32::from(trap));
                    let scratch = insts.iter().any(|i| i.enc == rdna::Enc::Scratch);
                    put("scratch_instruction_in_code", u32::from(scratch));
                    let flat_scratch = insts.iter().any(|i| i.enc == rdna::Enc::Flat);
                    put("flat_instruction_in_code", u32::from(flat_scratch));
                }
                Err(_) => put("code_undecodable", 1),
            }
        };
        let files = scan_raw(&game, &mut one).unwrap_or(0);
        let eboot = super::super::ebootset::read(&game);
        for g in &eboot.graphics {
            one(&g.raw);
        }
        println!("COVSPISH2 files={files} distinct_pixel_stages={} distinct_ngg_stages={}", total[BUNDLE_PIXEL as usize], total[BUNDLE_VERTEX as usize]);
        for (k, n) in &table {
            println!("COVSPISH2 {k} programs={n}");
        }
    }

    #[test]
    fn the_user_data_count_reads_its_two_fields_and_clamps_at_the_register_file() {
        assert_eq!(user_count(0), 0);
        assert_eq!(user_count(0x3E), 31);
        assert_eq!(user_count(0x3E | 0x0800_0000), 32);
        assert_eq!(user_count(0x08000000 | (4 << 1)), 32.min(4 + 32));
    }
}

#[cfg(test)]
#[path = "wholeset_push_tests.rs"]
mod wholeset_push_tests;

#[cfg(test)]
#[path = "wholeset_pa_census.rs"]
mod pa_census;
#[path = "wholeset_sampler_census.rs"]
mod wholeset_sampler_census;
#[path = "wholeset_vgt2a_census.rs"]
mod wholeset_vgt2a_census;
#[path = "wholeset_msaa_census.rs"]
mod msaa_census;
#[path = "wholeset_vgt_census.rs"]
mod vgt_census;

#[cfg(test)]
#[path = "wholeset_tess_real.rs"]
mod tess_real;
