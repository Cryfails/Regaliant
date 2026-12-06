//! The proven envelope of a T# with the resource level bit (word 2 bit 31) clear.
//!
//! AMD's RDNA2 ISA (Table 45) says "set to 1" for that bit and gives 0 no meaning, so a 0 is refused unless the use sits
//! inside a row of [`ROWS`]. A row is a combination the AMD hardware was measured on: results with the bit 0 were
//! bit-identical to the bit 1 (probe commit `51789593`, branch `rperf-m1-rlprobe`, test `rl_probe.rs`, raw output
//! `m1-out/H-rlprobe2/` runs 1 and 2; the independent check narrowed the claim to exactly these rows). On AMD 1002:164e
//! (Raphael, GC 10.3.6, gfx10.3).
//!
//! A use inside a row is translated as the bit 1 T#: the decode reads nothing from the bit. Anything else refuses as
//! `texture_resource_level_zero:<what is outside>`, the first clause that fails, in this order:
//! `msaa` (types 14 and 15, which also covers FMASK images), `type`, `format`, `dcc`, `levels`, `size` (only a row made on one image size),
//! `op`.
//!
//! Not covered, so refused: MSAA and FMASK, cube, 3D gather, every other format, store, atomic and resource-info ops,
//! compare samples and gathers, levels beyond 0 for the render-target images (the title's two 3840x2160 RGBA16F T#).

use super::name;
use crate::gpu::desc::Tsharp;
use crate::gpu::native_frame::issue::seam::ImageUses;

/// T# type codes (word 3 bits 31:28).
const T_2D: u32 = 9;
const T_3D: u32 = 10;
const T_2D_ARRAY: u32 = 13;
const T_MSAA: [u32; 2] = [14, 15];

/// T# format codes (word 1 bits 28:20, data format and number format together), as the probe's driver T#s wrote them.
const F_16_16_16_16_FLOAT: u16 = 71;
const F_8_8_8_8_UNORM: u16 = 56;
const F_32_UINT: u16 = 20;
const F_32_FLOAT: u16 = 22;
const F_BC1_UNORM: u16 = 169;
const F_BC7_UNORM: u16 = 181;

/// The op kinds a row proves.
const SAMPLE: u8 = 1;
const GATHER: u8 = 2;
const FETCH: u8 = 4;
const STORE: u8 = 8;
const ALL: u8 = SAMPLE | GATHER | FETCH;

/// The levels a row proves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Levels {
    /// Views inside a resource of at most this many mip levels (the probe's chain: the whole chain and a view from
    /// level 1 were read).
    Upto(u32),
    /// Level 0 only: base level 0, last level 0, one mip in the resource.
    ZeroOnly,
}

#[derive(Clone, Copy, Debug)]
pub struct Row {
    /// T# type (9 2D, 13 2D array, 10 3D).
    pub ty: u32,
    pub format: u16,
    /// The format's AMD name, for the reader.
    pub format_name: &'static str,
    /// Op kinds: bits of `SAMPLE`, `GATHER`, `FETCH`, `STORE`.
    pub ops: u8,
    /// Whether the T# has DCC compression enabled (word 6 bit 21).
    pub dcc_off: bool,
    pub dcc_on: bool,
    pub levels: Levels,
    /// The image size the check was made on, when the row is only for it.
    pub size: Option<(u32, u32)>,
    /// The check that proves the row.
    pub proof: &'static str,
}

/// One row per proven combination (image type, data format, number format, op kind, DCC, level range).
pub const ROWS: [Row; 11] = [
    Row {
        ty: T_2D,
        format: F_16_16_16_16_FLOAT,
        format_name: "16_16_16_16_FLOAT",
        ops: ALL,
        dcc_off: false,
        dcc_on: true,
        levels: Levels::Upto(4),
        size: None,
        proof: "51789593 rl_probe rgba16f_1920x1080 (driver T#, w6 bit 21 = 1, 4 mips, view from level 1): V0 = V1 in sample, gather, fetch; gather and nearest sample against the CPU",
    },
    Row {
        ty: T_2D,
        format: F_16_16_16_16_FLOAT,
        format_name: "16_16_16_16_FLOAT",
        ops: ALL,
        dcc_off: true,
        dcc_on: true,
        levels: Levels::ZeroOnly,
        size: Some((3840, 2160)),
        proof: "51789593 rl_probe rt A_ro, A_att, A_gen, A_clr (title T# 0x10c1250000, DCC on, drawn and cleared data) and N2_mutable (title T# 0x1102c70000, w6 = w7 = 0, DCC off): bit 31 = 0 equals 1, TA0/TA1 and TB0/TB1",
    },
    Row {
        ty: T_2D,
        format: F_8_8_8_8_UNORM,
        format_name: "8_8_8_8_UNORM",
        ops: ALL,
        dcc_off: true,
        dcc_on: false,
        levels: Levels::Upto(9),
        size: None,
        proof: "51789593 rl_probe rgba8_256 (9 mips): V0 = V1 in sample, gather, fetch; gather and nearest sample against the CPU",
    },
    Row {
        ty: T_2D,
        format: F_32_UINT,
        format_name: "32_UINT",
        ops: ALL,
        dcc_off: true,
        dcc_on: false,
        levels: Levels::Upto(9),
        size: None,
        proof: "51789593 rl_probe r32u_256 (9 mips): V0 = V1 in sample, gather, fetch; gather and nearest sample against the CPU",
    },
    Row {
        ty: T_2D,
        format: F_32_FLOAT,
        format_name: "32_FLOAT (D32 depth)",
        ops: ALL,
        dcc_off: true,
        dcc_on: false,
        levels: Levels::Upto(6),
        size: None,
        proof: "51789593 rl_probe d32_512 (D32_SFLOAT depth image, 6 mips): V0 = V1 in sample, gather, fetch; gather and nearest sample against the CPU",
    },
    Row {
        ty: T_2D,
        format: F_BC1_UNORM,
        format_name: "BC1_UNORM",
        ops: ALL,
        dcc_off: true,
        dcc_on: false,
        levels: Levels::Upto(9),
        size: None,
        proof: "51789593 rl_probe bc1_256 (9 mips): V0 = V1 bit-equal in sample, gather, fetch (not decoded on the CPU)",
    },
    Row {
        ty: T_2D,
        format: F_BC7_UNORM,
        format_name: "BC7_UNORM",
        ops: ALL,
        dcc_off: true,
        dcc_on: false,
        levels: Levels::Upto(9),
        size: None,
        proof: "51789593 rl_probe bc7_256 (9 mips): V0 = V1 bit-equal in sample, gather, fetch (not decoded on the CPU)",
    },
    Row {
        ty: T_2D_ARRAY,
        format: F_8_8_8_8_UNORM,
        format_name: "8_8_8_8_UNORM",
        ops: ALL,
        dcc_off: true,
        dcc_on: false,
        levels: Levels::Upto(8),
        size: None,
        proof: "51789593 rl_probe arr_128x6 (6 layers, 8 mips): V0 = V1 in sample, gather, fetch; gather and nearest sample against the CPU",
    },
    Row {
        ty: T_2D,
        format: F_32_FLOAT,
        format_name: "32_FLOAT (R32_SFLOAT colour pyramid)",
        ops: SAMPLE | FETCH | STORE,
        dcc_off: true,
        dcc_on: false,
        levels: Levels::Upto(9),
        size: Some((512, 256)),
        proof: "d7ac2bb4 rl_probe round4 (m1-out/H-rlprobe4/) r32f_512x256 (R32_SFLOAT, 9 mips; full chain and every single-level view; sample_l, load, and stores through single-level views): V0 = V1, other levels untouched",
    },
    Row {
        ty: T_2D,
        format: F_32_FLOAT,
        format_name: "32_FLOAT (D32 depth view, one level)",
        ops: SAMPLE | FETCH,
        dcc_off: true,
        dcc_on: false,
        levels: Levels::ZeroOnly,
        size: Some((1024, 512)),
        proof: "d7ac2bb4 rl_probe round4 (m1-out/H-rlprobe4/) d32_1024x512 (D32_SFLOAT depth image, 1 mip; sample_l and load against the CPU): V0 = V1",
    },
    Row {
        ty: T_3D,
        format: F_8_8_8_8_UNORM,
        format_name: "8_8_8_8_UNORM",
        ops: SAMPLE | FETCH,
        dcc_off: true,
        dcc_on: false,
        levels: Levels::Upto(4),
        size: None,
        proof: "51789593 rl_probe vol_64x8 (4 mips): V0 = V1 in sample and fetch (3D gather not covered, so not a row)",
    },
];

fn ops_of(u: ImageUses) -> u8 {
    u8::from(u.sample) * SAMPLE | u8::from(u.gather) * GATHER | u8::from(u.fetch) * FETCH | u8::from(u.store) * STORE
}

/// The T# resource level 0 check: Ok when the use is inside a row, else the refusal name with its clause.
pub fn check(words: &[u32; 8], uses: ImageUses) -> Result<(), &'static str> {
    let t = Tsharp::decode(words);
    if T_MSAA.contains(&t.ty) {
        return Err(name::TEXTURE_LEVEL_ZERO_MSAA);
    }
    let dcc = words[6] & super::DCC_ENABLE != 0;
    // The resource's mip count as the decode takes it (`texture_spec_with`).
    let levels = if t.max_mip > 0 { t.max_mip + 1 } else { t.last_level + 1 };
    let mut rows: Vec<&Row> = ROWS.iter().filter(|r| r.ty == t.ty).collect();
    if rows.is_empty() {
        return Err(name::TEXTURE_LEVEL_ZERO_TYPE);
    }
    rows.retain(|r| r.format == t.format);
    if rows.is_empty() {
        return Err(name::TEXTURE_LEVEL_ZERO_FORMAT);
    }
    rows.retain(|r| if dcc { r.dcc_on } else { r.dcc_off });
    if rows.is_empty() {
        return Err(name::TEXTURE_LEVEL_ZERO_DCC);
    }
    rows.retain(|r| match r.levels {
        Levels::Upto(n) => levels <= n && t.last_level < n,
        Levels::ZeroOnly => t.base_level == 0 && t.last_level == 0 && t.max_mip == 0,
    });
    if rows.is_empty() {
        return Err(name::TEXTURE_LEVEL_ZERO_LEVELS);
    }
    // A row for one image size only is outside for any other size.
    rows.retain(|r| r.size.is_none_or(|s| s == (t.width, t.height)));
    if rows.is_empty() {
        return Err(name::TEXTURE_LEVEL_ZERO_SIZE);
    }
    let want = ops_of(uses);
    if uses.other || want == 0 || !rows.iter().any(|r| want & !r.ops == 0) {
        return Err(name::TEXTURE_LEVEL_ZERO_OP);
    }
    Ok(())
}

/// The op kind of one image instruction. Sample = a plain `image_sample*` (not a compare), gather = a non-compare
/// `image_gather4*`, fetch = `image_load` or `image_load_mip`, store = `image_store` or `image_store_mip`; anything
/// else (an atomic, a packed load, resource info, an unnamed opcode) is `other`.
pub fn kind_of(name: Option<&str>) -> ImageUses {
    match name {
        Some(n) if crate::gpu::native_frame::draw::is_plain_sample(n) => ImageUses { sample: true, ..Default::default() },
        Some(n) if n.starts_with("image_gather4") && n != "image_gather4_c" && !n.starts_with("image_gather4_c_") => ImageUses { gather: true, ..Default::default() },
        Some("image_load" | "image_load_mip") => ImageUses { fetch: true, ..Default::default() },
        Some("image_store" | "image_store_mip") => ImageUses { store: true, ..Default::default() },
        _ => ImageUses { other: true, ..Default::default() },
    }
}

/// The op kinds of every image resource of a program, by resource index: from its instructions (`plan.inst_res` names the
/// image resource each image instruction uses), merged per resource by [`kind_of`].
pub fn image_uses(insts: &[rdna::Inst], plan: &rdna::analysis::Plan) -> Vec<ImageUses> {
    let mut out = vec![ImageUses::default(); plan.resources.len()];
    for i in insts {
        let Some(&(res, _)) = plan.inst_res.get(&i.pc) else { continue };
        let Some(slot) = out.get_mut(res) else { continue };
        let kind = kind_of(i.name());
        *slot = slot.merge(kind);
    }
    out
}
