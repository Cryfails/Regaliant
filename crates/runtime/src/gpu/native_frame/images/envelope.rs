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
//! Not covered by [`ROWS`], so refused unless a [`ROWS3`] row covers it: MSAA and FMASK, cube, 3D gather, every other
//! format, store, atomic and resource-info ops, compare samples and gathers, levels beyond 0 for the render-target
//! images (the title's two 3840x2160 RGBA16F T#).
//!
//! [`ROWS3`] is the second table, from probe round 3 (commit `a595e071`, branch `rperf-m1-rlprobe`, test `rl_probe3.rs`,
//! raw output `m1-out/H-rlprobe3/run-1796536176` and `out-final2.txt`). Its independent check came back NARROWED, and
//! the rows take only the narrowed claim: on this AMD iGPU and driver, for the combinations of type, format, DCC,
//! level range and op that the census of the three saves lists, a T# with word 2 bit 31 = 0 gave bit-identical
//! results to bit 31 = 1. That holds for reads (sample, gather, fetch, implicit-LOD sample) with the game's T# words
//! except base address, DCC meta address, `sw_mode` (swizzle layout) and capped array depth. DCC decode is shown only
//! for reads of the drawn 2D DCC T# (the diagnostic reading with the DCC bit cleared changed the cells), and the
//! combinations where the game's DCC enable bit was cleared in the probe's words are not rows. A row is exact: the
//! type, format, DCC state, base level, last level and mip count must be the probed ones, a DCC row also the image size
//! of the drawn T#, an array, cube or volume row also its layer count or depth, and every instruction form the program
//! uses on the T# must be one the row lists. Not in the table: stores (checked only on plain uploaded memory, with the
//! driver and game sets), resource info, compare, MSAA, every combination the probes did not run, the views whose
//! array depth was capped, and the DCC combinations without a drawn decode proof (one 8_8_8_8_UNORM level 4 view).
//! Only the fields the row names are matched: the remaining words (swizzle, min LOD, base layer, perf modulation) are
//! the game's, as in the probe's, and the check does not constrain them.
//!
//! [`ROWS4`] is the third table, from probe round 4 (commit `d7ac2bb4`, branch `rperf-m1-rlprobe`, test
//! `rl_probe/round4.rs`, raw output `m1-out/H-rlprobe4/`): the Hi-Z pyramid chain of the title's 4-2 frame and its depth
//! source. Exact rows like [`ROWS3`], and the only rows that take a store (`image_store`, through a single-level view).

//!
//! [`ROWS5`] is the fourth table, from probe round 5 (commit `871a998b`, branch `rperf-m2-lzsweep`, test `rl_probe/round5.rs`):
//! the stores and loads of the three screens that round 4 did not cover, one exact row per measured case with 0 differing
//! cells. Cases the driver gave no DCC for are not rows.
//!
//! [`ROWS5Q`] is the fifth table: the seven round 5 cases that also ran `image_get_resinfo`, `image_sample_c_lz` or
//! `image_gather4_c_lz_o`, every output compared, 0 differing cells. Those instructions have form bits and are `other`
//! for the first four tables; a use is checked against [`ROWS5Q`] only when it has one of them and no instruction
//! without a form (`F_OTHER`).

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
    /// Op kinds: bits of `SAMPLE`, `GATHER`, `FETCH`. No row of [`ROWS`] has `STORE`: a store is only ever inside a [`ROWS4`] row.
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
pub const ROWS: [Row; 9] = [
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

/// The instruction forms round 3 ran, one bit each (`ImageUses::forms`). The probe's "sample_l/lz" is `image_sample_l` and
/// `image_sample_lz`, "sample(implicit)" is `image_sample`, "gather4_lz" is `image_gather4_lz`.
pub const F_SAMPLE: u16 = 1;
pub const F_SAMPLE_L: u16 = 2;
/// `image_sample_l` and `image_sample_lz` together (round 3 ran both on every row that lists this).
pub const F_SAMPLE_L_LZ: u16 = F_SAMPLE_L | F_SAMPLE_LZ;
pub const F_SAMPLE_LZ_O: u16 = 4;
pub const F_SAMPLE_D: u16 = 8;
pub const F_GATHER4_LZ: u16 = 16;
pub const F_LOAD: u16 = 32;
pub const F_LOAD_MIP: u16 = 64;
/// `image_sample_lz` alone.
pub const F_SAMPLE_LZ: u16 = 128;
/// A plain `image_store` (round 4). `image_store_mip` is `F_UNLISTED`: the probe stored with `image_store` only.
pub const F_STORE: u16 = 256;
/// A plain sample, non-compare gather or fetch form the probes did not run: no row has this bit.
pub const F_UNLISTED: u16 = 0x8000;
/// `image_get_resinfo` (round 5: size and level outputs compared, at view level 0 in cases 2, 8, 15 and 17).
pub const F_RESINFO: u16 = 0x200;
/// `image_sample_c_lz` (round 5, a LESS_OR_EQUAL sampler).
pub const F_SAMPLE_C_LZ: u16 = 0x400;
/// `image_gather4_c_lz_o` (round 5, a LESS_OR_EQUAL sampler).
pub const F_GATHER4_C_LZ_O: u16 = 0x800;
/// The three instructions of [`ROWS5Q`]; each is `other` for every other table.
pub const F_QC: u16 = F_RESINFO | F_SAMPLE_C_LZ | F_GATHER4_C_LZ_O;
/// An instruction with no form bit (any other compare form, `image_get_lod`, a packed load, an atomic, an unnamed
/// opcode): it blocks every exact table.
pub const F_OTHER: u16 = 0x1000;

/// One combination proven by round 3. Everything but `forms` must match exactly.
#[derive(Clone, Copy, Debug)]
pub struct Row3 {
    pub ty: u32,
    pub format: u16,
    /// Whether the T# has DCC enabled (word 6 bit 21).
    pub dcc: bool,
    pub base: u32,
    pub last: u32,
    /// Resource mip count - 1 (word 5 bits 7:4).
    pub max_mip: u32,
    /// Image size, for the DCC rows (the sizes of the drawn T# whose decode was shown).
    pub size: Option<(u32, u32)>,
    /// Layers, cube faces or volume depth, for the array, cube and volume rows (the probed uncapped values).
    pub depth: Option<u32>,
    /// The instruction forms that were run on the combination.
    pub forms: u16,
    /// The probe's T# of the combination (`W<nnn>` in `out-final2.txt`).
    pub witnesses: &'static str,
}

/// The round 3 table: one row per probed combination of reads, from the census of the three saves.
pub const ROWS3: [Row3; 75] = [
    Row3 { ty: 9, format: 1, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: None, forms: F_LOAD, witnesses: "W005" }, // 8_UNORM
    Row3 { ty: 9, format: 1, dcc: true, base: 0, last: 0, max_mip: 0, size: Some((512, 512)), depth: None, forms: F_SAMPLE_L_LZ, witnesses: "W004" }, // 8_UNORM
    Row3 { ty: 9, format: 5, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: None, forms: F_LOAD, witnesses: "W006 W007" }, // 8_UINT
    Row3 { ty: 9, format: 13, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: None, forms: F_LOAD | F_SAMPLE_L_LZ, witnesses: "W010 W011" }, // 16_FLOAT
    Row3 { ty: 9, format: 13, dcc: true, base: 0, last: 0, max_mip: 0, size: Some((256, 256)), depth: None, forms: F_SAMPLE_L_LZ, witnesses: "W012" }, // 16_FLOAT
    Row3 { ty: 9, format: 14, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: None, forms: F_LOAD, witnesses: "W013 W014 W015" }, // 8_8_UNORM
    Row3 { ty: 9, format: 14, dcc: true, base: 0, last: 0, max_mip: 0, size: Some((3840, 2160)), depth: None, forms: F_GATHER4_LZ | F_SAMPLE_L_LZ, witnesses: "W016" }, // 8_8_UNORM
    Row3 { ty: 9, format: 20, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: None, forms: F_LOAD, witnesses: "W022 W023 W024" }, // 32_UINT
    Row3 { ty: 9, format: 22, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: None, forms: F_GATHER4_LZ | F_LOAD | F_SAMPLE_L_LZ, witnesses: "W037 W041 W052 W053" }, // 32_FLOAT
    Row3 { ty: 9, format: 22, dcc: false, base: 0, last: 0, max_mip: 8, size: None, depth: None, forms: F_LOAD | F_SAMPLE_L_LZ, witnesses: "W027 W042" }, // 32_FLOAT
    Row3 { ty: 9, format: 22, dcc: false, base: 0, last: 8, max_mip: 8, size: None, depth: None, forms: F_LOAD | F_SAMPLE_L_LZ, witnesses: "W035 W050" }, // 32_FLOAT
    Row3 { ty: 9, format: 22, dcc: false, base: 1, last: 1, max_mip: 8, size: None, depth: None, forms: F_LOAD, witnesses: "W028 W043" }, // 32_FLOAT
    Row3 { ty: 9, format: 22, dcc: false, base: 2, last: 2, max_mip: 8, size: None, depth: None, forms: F_LOAD, witnesses: "W029 W044" }, // 32_FLOAT
    Row3 { ty: 9, format: 22, dcc: false, base: 3, last: 3, max_mip: 8, size: None, depth: None, forms: F_LOAD, witnesses: "W030 W045" }, // 32_FLOAT
    Row3 { ty: 9, format: 22, dcc: false, base: 4, last: 4, max_mip: 8, size: None, depth: None, forms: F_LOAD, witnesses: "W031 W046" }, // 32_FLOAT
    Row3 { ty: 9, format: 22, dcc: false, base: 5, last: 5, max_mip: 8, size: None, depth: None, forms: F_LOAD, witnesses: "W032 W047" }, // 32_FLOAT
    Row3 { ty: 9, format: 22, dcc: false, base: 6, last: 6, max_mip: 8, size: None, depth: None, forms: F_LOAD, witnesses: "W033 W048" }, // 32_FLOAT
    Row3 { ty: 9, format: 22, dcc: false, base: 7, last: 7, max_mip: 8, size: None, depth: None, forms: F_LOAD, witnesses: "W034 W049" }, // 32_FLOAT
    Row3 { ty: 9, format: 29, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: None, forms: F_LOAD | F_SAMPLE_L_LZ, witnesses: "W055" }, // 16_16_FLOAT
    Row3 { ty: 9, format: 29, dcc: true, base: 0, last: 0, max_mip: 0, size: Some((256, 256)), depth: None, forms: F_SAMPLE_L_LZ, witnesses: "W054" }, // 16_16_FLOAT
    Row3 { ty: 9, format: 36, dcc: true, base: 0, last: 0, max_mip: 0, size: Some((480, 270)), depth: None, forms: F_LOAD | F_SAMPLE_LZ_O | F_SAMPLE_L_LZ, witnesses: "W059" }, // 10_11_11_FLOAT
    Row3 { ty: 9, format: 36, dcc: true, base: 0, last: 0, max_mip: 0, size: Some((960, 540)), depth: None, forms: F_LOAD | F_SAMPLE_LZ_O | F_SAMPLE_L_LZ, witnesses: "W060" }, // 10_11_11_FLOAT
    Row3 { ty: 9, format: 36, dcc: true, base: 0, last: 0, max_mip: 0, size: Some((1920, 1080)), depth: None, forms: F_LOAD | F_SAMPLE | F_SAMPLE_LZ_O | F_SAMPLE_L_LZ, witnesses: "W061" }, // 10_11_11_FLOAT
    Row3 { ty: 9, format: 56, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: None, forms: F_SAMPLE | F_SAMPLE_L_LZ, witnesses: "W062" }, // 8_8_8_8_UNORM
    Row3 { ty: 9, format: 56, dcc: true, base: 0, last: 0, max_mip: 0, size: Some((256, 256)), depth: None, forms: F_SAMPLE, witnesses: "W078" }, // 8_8_8_8_UNORM
    Row3 { ty: 9, format: 56, dcc: true, base: 0, last: 0, max_mip: 0, size: Some((1920, 1080)), depth: None, forms: F_LOAD | F_SAMPLE_L_LZ, witnesses: "W085" }, // 8_8_8_8_UNORM
    Row3 { ty: 9, format: 56, dcc: true, base: 0, last: 0, max_mip: 0, size: Some((3840, 2160)), depth: None, forms: F_GATHER4_LZ | F_LOAD, witnesses: "W086" }, // 8_8_8_8_UNORM
    Row3 { ty: 9, format: 56, dcc: true, base: 0, last: 0, max_mip: 8, size: Some((512, 512)), depth: None, forms: F_SAMPLE_L_LZ, witnesses: "W079" }, // 8_8_8_8_UNORM
    Row3 { ty: 9, format: 56, dcc: true, base: 0, last: 8, max_mip: 8, size: Some((512, 512)), depth: None, forms: F_SAMPLE | F_SAMPLE_L_LZ, witnesses: "W082" }, // 8_8_8_8_UNORM
    Row3 { ty: 9, format: 56, dcc: true, base: 1, last: 8, max_mip: 8, size: Some((512, 512)), depth: None, forms: F_SAMPLE_L_LZ, witnesses: "W083" }, // 8_8_8_8_UNORM
    Row3 { ty: 9, format: 62, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: None, forms: F_LOAD, witnesses: "W087 W088 W089 W090" }, // 32_32_UINT
    Row3 { ty: 9, format: 62, dcc: true, base: 0, last: 0, max_mip: 0, size: Some((1920, 1080)), depth: None, forms: F_LOAD, witnesses: "W091" }, // 32_32_UINT
    Row3 { ty: 9, format: 64, dcc: false, base: 0, last: 0, max_mip: 8, size: None, depth: None, forms: F_LOAD, witnesses: "W092" }, // 32_32_FLOAT
    Row3 { ty: 9, format: 64, dcc: false, base: 0, last: 8, max_mip: 8, size: None, depth: None, forms: F_LOAD_MIP, witnesses: "W100" }, // 32_32_FLOAT
    Row3 { ty: 9, format: 64, dcc: false, base: 1, last: 1, max_mip: 8, size: None, depth: None, forms: F_LOAD, witnesses: "W093" }, // 32_32_FLOAT
    Row3 { ty: 9, format: 64, dcc: false, base: 2, last: 2, max_mip: 8, size: None, depth: None, forms: F_LOAD, witnesses: "W094" }, // 32_32_FLOAT
    Row3 { ty: 9, format: 64, dcc: false, base: 3, last: 3, max_mip: 8, size: None, depth: None, forms: F_LOAD, witnesses: "W095" }, // 32_32_FLOAT
    Row3 { ty: 9, format: 64, dcc: false, base: 4, last: 4, max_mip: 8, size: None, depth: None, forms: F_LOAD, witnesses: "W096" }, // 32_32_FLOAT
    Row3 { ty: 9, format: 64, dcc: false, base: 5, last: 5, max_mip: 8, size: None, depth: None, forms: F_LOAD, witnesses: "W097" }, // 32_32_FLOAT
    Row3 { ty: 9, format: 64, dcc: false, base: 6, last: 6, max_mip: 8, size: None, depth: None, forms: F_LOAD, witnesses: "W098" }, // 32_32_FLOAT
    Row3 { ty: 9, format: 64, dcc: false, base: 7, last: 7, max_mip: 8, size: None, depth: None, forms: F_LOAD, witnesses: "W099" }, // 32_32_FLOAT
    Row3 { ty: 9, format: 71, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: None, forms: F_LOAD | F_SAMPLE | F_SAMPLE_L_LZ, witnesses: "W102 W104 W115 W116 W123 W128 W129" }, // 16_16_16_16_FLOAT
    Row3 { ty: 9, format: 71, dcc: false, base: 0, last: 0, max_mip: 5, size: None, depth: None, forms: F_SAMPLE_L_LZ, witnesses: "W117" }, // 16_16_16_16_FLOAT
    Row3 { ty: 9, format: 71, dcc: false, base: 0, last: 3, max_mip: 3, size: None, depth: None, forms: F_SAMPLE_L_LZ, witnesses: "W105" }, // 16_16_16_16_FLOAT
    Row3 { ty: 9, format: 71, dcc: false, base: 0, last: 5, max_mip: 5, size: None, depth: None, forms: F_SAMPLE_L_LZ, witnesses: "W121" }, // 16_16_16_16_FLOAT
    Row3 { ty: 9, format: 71, dcc: false, base: 3, last: 3, max_mip: 5, size: None, depth: None, forms: F_SAMPLE_L_LZ, witnesses: "W119" }, // 16_16_16_16_FLOAT
    Row3 { ty: 9, format: 71, dcc: false, base: 4, last: 4, max_mip: 5, size: None, depth: None, forms: F_SAMPLE_L_LZ, witnesses: "W120" }, // 16_16_16_16_FLOAT
    Row3 { ty: 9, format: 71, dcc: true, base: 0, last: 0, max_mip: 0, size: Some((256, 256)), depth: None, forms: F_LOAD, witnesses: "W111" }, // 16_16_16_16_FLOAT
    Row3 { ty: 9, format: 71, dcc: true, base: 0, last: 0, max_mip: 0, size: Some((960, 540)), depth: None, forms: F_SAMPLE_L_LZ, witnesses: "W114" }, // 16_16_16_16_FLOAT
    Row3 { ty: 9, format: 71, dcc: true, base: 0, last: 0, max_mip: 0, size: Some((1920, 1080)), depth: None, forms: F_SAMPLE_L_LZ, witnesses: "W124" }, // 16_16_16_16_FLOAT
    Row3 { ty: 9, format: 71, dcc: true, base: 0, last: 0, max_mip: 0, size: Some((3840, 2160)), depth: None, forms: F_GATHER4_LZ | F_LOAD | F_SAMPLE | F_SAMPLE_L_LZ, witnesses: "W130" }, // 16_16_16_16_FLOAT
    Row3 { ty: 9, format: 71, dcc: true, base: 0, last: 0, max_mip: 3, size: Some((1920, 1080)), depth: None, forms: F_SAMPLE_L_LZ, witnesses: "W125" }, // 16_16_16_16_FLOAT
    Row3 { ty: 9, format: 71, dcc: true, base: 0, last: 3, max_mip: 3, size: Some((1920, 1080)), depth: None, forms: F_LOAD | F_SAMPLE_L_LZ, witnesses: "W126" }, // 16_16_16_16_FLOAT
    Row3 { ty: 9, format: 174, dcc: false, base: 0, last: 11, max_mip: 11, size: None, depth: None, forms: F_SAMPLE, witnesses: "W137" }, // BC3_SRGB
    Row3 { ty: 9, format: 181, dcc: false, base: 0, last: 11, max_mip: 11, size: None, depth: None, forms: F_SAMPLE, witnesses: "W142" }, // BC7_UNORM
    Row3 { ty: 10, format: 20, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: Some(8), forms: F_LOAD, witnesses: "W017" }, // 32_UINT
    Row3 { ty: 10, format: 20, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: Some(9), forms: F_LOAD, witnesses: "W019" }, // 32_UINT
    Row3 { ty: 10, format: 20, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: Some(32), forms: F_LOAD, witnesses: "W020" }, // 32_UINT
    Row3 { ty: 10, format: 20, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: Some(40), forms: F_LOAD, witnesses: "W018" }, // 32_UINT
    Row3 { ty: 10, format: 20, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: Some(64), forms: F_LOAD, witnesses: "W021" }, // 32_UINT
    Row3 { ty: 10, format: 22, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: Some(4), forms: F_LOAD, witnesses: "W026" }, // 32_FLOAT
    Row3 { ty: 10, format: 71, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: Some(4), forms: F_LOAD | F_SAMPLE_L_LZ, witnesses: "W112" }, // 16_16_16_16_FLOAT
    Row3 { ty: 10, format: 71, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: Some(32), forms: F_LOAD | F_SAMPLE_L_LZ, witnesses: "W103" }, // 16_16_16_16_FLOAT
    Row3 { ty: 10, format: 71, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: Some(72), forms: F_LOAD | F_SAMPLE_L_LZ, witnesses: "W109" }, // 16_16_16_16_FLOAT
    Row3 { ty: 11, format: 170, dcc: false, base: 0, last: 7, max_mip: 7, size: None, depth: Some(192), forms: F_SAMPLE_L_LZ, witnesses: "W131" }, // BC1_SRGB
    Row3 { ty: 13, format: 20, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: Some(4), forms: F_LOAD, witnesses: "W025" }, // 32_UINT
    Row3 { ty: 13, format: 71, dcc: false, base: 0, last: 0, max_mip: 0, size: None, depth: Some(72), forms: F_LOAD, witnesses: "W110" }, // 16_16_16_16_FLOAT
    Row3 { ty: 13, format: 170, dcc: false, base: 0, last: 10, max_mip: 10, size: None, depth: Some(64), forms: F_SAMPLE | F_SAMPLE_D | F_SAMPLE_L_LZ, witnesses: "W132" }, // BC1_SRGB
    Row3 { ty: 13, format: 174, dcc: false, base: 0, last: 7, max_mip: 7, size: None, depth: Some(256), forms: F_SAMPLE, witnesses: "W133" }, // BC3_SRGB
    Row3 { ty: 13, format: 174, dcc: false, base: 0, last: 8, max_mip: 8, size: None, depth: Some(256), forms: F_SAMPLE, witnesses: "W134" }, // BC3_SRGB
    Row3 { ty: 13, format: 174, dcc: false, base: 0, last: 9, max_mip: 9, size: None, depth: Some(256), forms: F_SAMPLE, witnesses: "W135" }, // BC3_SRGB
    Row3 { ty: 13, format: 181, dcc: false, base: 0, last: 7, max_mip: 7, size: None, depth: Some(64), forms: F_SAMPLE, witnesses: "W138" }, // BC7_UNORM
    Row3 { ty: 13, format: 181, dcc: false, base: 0, last: 8, max_mip: 8, size: None, depth: Some(64), forms: F_SAMPLE, witnesses: "W139" }, // BC7_UNORM
    Row3 { ty: 13, format: 181, dcc: false, base: 0, last: 9, max_mip: 9, size: None, depth: Some(64), forms: F_SAMPLE, witnesses: "W140" }, // BC7_UNORM
    Row3 { ty: 13, format: 181, dcc: false, base: 0, last: 10, max_mip: 10, size: None, depth: Some(64), forms: F_SAMPLE, witnesses: "W141" }, // BC7_UNORM
];

/// The round 4 table: the Hi-Z pyramid chain and its depth source of the title's 4-2 frame (R32_SFLOAT 512x256 with nine
/// mip levels, and the D32 1024x512 depth image). Test `rl_probe/round4.rs` ran, on the AMD iGPU, with the driver's own T#
/// patched to word 2 bit 31 = 1 (V1) and 0 (V0) and nothing else changed:
/// (a) the full chain and every single-level view (base = last = k) read through both with sample at explicit LODs
/// (`image_sample_l`), gather and fetch (`image_load`): V0 = V1 on every lookup;
/// (b) one dispatch per level k storing (`image_store`) a hash pattern through a single-level view with the bit 0 and with
/// the bit 1: A = B byte for byte over every level of both images, the levels so far held the pattern and the others
/// what the clear left;
/// (c) the D32 image through its depth view (one level): V0 = V1, and the CPU.
/// A row is exact like those of [`ROWS3`]. A store is a row only through a single-level view (`F_STORE`); the chain view
/// stores nothing, and `image_store_mip` is not a row. Rows are `Row3` with the proof text in `witnesses`.
pub const ROWS4: [Row3; 11] = [
    Row3 { ty: 9, format: 22, dcc: false, base: 0, last: 8, max_mip: 8, size: Some((512, 256)), depth: None, forms: F_SAMPLE_L | F_LOAD, witnesses: "d7ac2bb4 H-rlprobe4 (a) r32f_512x256 chain" }, // R32_SFLOAT colour pyramid, full chain
    Row3 { ty: 9, format: 22, dcc: false, base: 0, last: 0, max_mip: 8, size: Some((512, 256)), depth: None, forms: F_SAMPLE_L | F_LOAD | F_STORE, witnesses: "d7ac2bb4 H-rlprobe4 (a) read, (b) store: level 0" }, // R32_SFLOAT colour pyramid, one level
    Row3 { ty: 9, format: 22, dcc: false, base: 1, last: 1, max_mip: 8, size: Some((512, 256)), depth: None, forms: F_SAMPLE_L | F_LOAD | F_STORE, witnesses: "d7ac2bb4 H-rlprobe4 (a) read, (b) store: level 1" }, // R32_SFLOAT colour pyramid, one level
    Row3 { ty: 9, format: 22, dcc: false, base: 2, last: 2, max_mip: 8, size: Some((512, 256)), depth: None, forms: F_SAMPLE_L | F_LOAD | F_STORE, witnesses: "d7ac2bb4 H-rlprobe4 (a) read, (b) store: level 2" }, // R32_SFLOAT colour pyramid, one level
    Row3 { ty: 9, format: 22, dcc: false, base: 3, last: 3, max_mip: 8, size: Some((512, 256)), depth: None, forms: F_SAMPLE_L | F_LOAD | F_STORE, witnesses: "d7ac2bb4 H-rlprobe4 (a) read, (b) store: level 3" }, // R32_SFLOAT colour pyramid, one level
    Row3 { ty: 9, format: 22, dcc: false, base: 4, last: 4, max_mip: 8, size: Some((512, 256)), depth: None, forms: F_SAMPLE_L | F_LOAD | F_STORE, witnesses: "d7ac2bb4 H-rlprobe4 (a) read, (b) store: level 4" }, // R32_SFLOAT colour pyramid, one level
    Row3 { ty: 9, format: 22, dcc: false, base: 5, last: 5, max_mip: 8, size: Some((512, 256)), depth: None, forms: F_SAMPLE_L | F_LOAD | F_STORE, witnesses: "d7ac2bb4 H-rlprobe4 (a) read, (b) store: level 5" }, // R32_SFLOAT colour pyramid, one level
    Row3 { ty: 9, format: 22, dcc: false, base: 6, last: 6, max_mip: 8, size: Some((512, 256)), depth: None, forms: F_SAMPLE_L | F_LOAD | F_STORE, witnesses: "d7ac2bb4 H-rlprobe4 (a) read, (b) store: level 6" }, // R32_SFLOAT colour pyramid, one level
    Row3 { ty: 9, format: 22, dcc: false, base: 7, last: 7, max_mip: 8, size: Some((512, 256)), depth: None, forms: F_SAMPLE_L | F_LOAD | F_STORE, witnesses: "d7ac2bb4 H-rlprobe4 (a) read, (b) store: level 7" }, // R32_SFLOAT colour pyramid, one level
    Row3 { ty: 9, format: 22, dcc: false, base: 8, last: 8, max_mip: 8, size: Some((512, 256)), depth: None, forms: F_SAMPLE_L | F_LOAD | F_STORE, witnesses: "d7ac2bb4 H-rlprobe4 (a) read, (b) store: level 8" }, // R32_SFLOAT colour pyramid, one level
    Row3 { ty: 9, format: 22, dcc: false, base: 0, last: 0, max_mip: 0, size: Some((1024, 512)), depth: None, forms: F_SAMPLE_L | F_LOAD, witnesses: "d7ac2bb4 H-rlprobe4 (c) d32_1024x512" }, // D32 depth view, one level
];

/// The round 5 table: the uses the title, 4-2 and 1-1 screens still refused after round 4, measured on the AMD iGPU by
/// test `rl_probe/round5.rs` (probe commit `871a998b`, branch `rperf-m2-lzsweep`): the driver's own descriptor for an image of
/// the case's type, format, size, level range (and DCC enable where the case has it), the same program run through it with
/// word 2 bit 31 kept and cleared, every output byte or cell compared: 0 differing in every row below. A row is exact like
/// those of [`ROWS3`] (type, format, DCC enable, base and last level, mip count, size, layers or depth and each instruction
/// form), is one case of the probe and only that case (a case with `image_get_resinfo` or a compare instruction is in
/// [`ROWS5Q`], and a case the driver gave no DCC for was not measured, so is not a row). The layout (swizzle mode) in the probe is
/// the driver's, not the game's, as in the earlier rounds. Rows 11 and 12 were measured with the driver's DCC enable bit set
/// on a cleared image; whether its metadata was real was not checked. The row's witnesses are the probe commit and the case.
pub const ROWS5: [Row3; 18] = [
    Row3 { ty: 9, format: 22, dcc: false, base: 0, last: 0, max_mip: 8, size: Some((512, 256)), depth: None, forms: F_STORE, witnesses: "871a998b rl_probe5 case 0" }, // R32_SFLOAT 512x256 store
    Row3 { ty: 9, format: 22, dcc: false, base: 1, last: 1, max_mip: 8, size: Some((512, 256)), depth: None, forms: F_STORE, witnesses: "871a998b rl_probe5 case 1" }, // R32_SFLOAT 512x256 store, level 1
    Row3 { ty: 9, format: 71, dcc: false, base: 0, last: 0, max_mip: 0, size: Some((32, 16)), depth: None, forms: F_STORE, witnesses: "871a998b rl_probe5 case 3" }, // R16G16B16A16_SFLOAT 32x16 store
    Row3 { ty: 10, format: 20, dcc: false, base: 0, last: 0, max_mip: 0, size: Some((40, 23)), depth: Some(9), forms: F_STORE, witnesses: "871a998b rl_probe5 case 4" }, // R32_UINT volume 40x23x9 store
    Row3 { ty: 9, format: 22, dcc: false, base: 0, last: 0, max_mip: 0, size: Some((1920, 1080)), depth: None, forms: F_STORE, witnesses: "871a998b rl_probe5 case 5" }, // R32_SFLOAT 1920x1080 store
    Row3 { ty: 9, format: 22, dcc: false, base: 1, last: 1, max_mip: 8, size: Some((1920, 1080)), depth: None, forms: F_STORE, witnesses: "871a998b rl_probe5 case 6" }, // R32_SFLOAT 1920x1080 store, level 1 of 9
    Row3 { ty: 9, format: 64, dcc: false, base: 1, last: 1, max_mip: 8, size: Some((1920, 1080)), depth: None, forms: F_STORE, witnesses: "871a998b rl_probe5 case 7" }, // R32G32_SFLOAT 1920x1080 store, level 1 of 9
    Row3 { ty: 9, format: 13, dcc: false, base: 0, last: 0, max_mip: 0, size: Some((320, 180)), depth: None, forms: F_STORE, witnesses: "871a998b rl_probe5 case 9" }, // R16_SFLOAT 320x180 store
    Row3 { ty: 9, format: 13, dcc: false, base: 0, last: 0, max_mip: 0, size: Some((320, 180)), depth: None, forms: F_LOAD | F_STORE, witnesses: "871a998b rl_probe5 case 10" }, // R16_SFLOAT 320x180 load and store
    Row3 { ty: 9, format: 62, dcc: true, base: 0, last: 0, max_mip: 0, size: Some((1920, 1080)), depth: None, forms: F_STORE, witnesses: "871a998b rl_probe5 case 11" }, // R32G32_UINT 1920x1080 store, DCC enable set
    Row3 { ty: 9, format: 56, dcc: true, base: 0, last: 0, max_mip: 0, size: Some((1920, 1080)), depth: None, forms: F_STORE, witnesses: "871a998b rl_probe5 case 12" }, // R8G8B8A8_UNORM 1920x1080 store, DCC enable set
    Row3 { ty: 9, format: 71, dcc: false, base: 0, last: 0, max_mip: 0, size: Some((1920, 1080)), depth: None, forms: F_STORE, witnesses: "871a998b rl_probe5 case 16" }, // R16G16B16A16_SFLOAT 1920x1080 store
    Row3 { ty: 9, format: 14, dcc: false, base: 0, last: 0, max_mip: 0, size: Some((240, 135)), depth: None, forms: F_STORE, witnesses: "871a998b rl_probe5 case 18" }, // R8G8_UNORM 240x135 store
    Row3 { ty: 9, format: 20, dcc: false, base: 0, last: 0, max_mip: 0, size: Some((240, 1080)), depth: None, forms: F_STORE, witnesses: "871a998b rl_probe5 case 19" }, // R32_UINT 240x1080 store
    Row3 { ty: 9, format: 20, dcc: false, base: 0, last: 0, max_mip: 0, size: Some((240, 135)), depth: None, forms: F_STORE, witnesses: "871a998b rl_probe5 case 20" }, // R32_UINT 240x135 store
    Row3 { ty: 9, format: 20, dcc: false, base: 0, last: 0, max_mip: 0, size: Some((240, 135)), depth: None, forms: F_LOAD | F_STORE, witnesses: "871a998b rl_probe5 case 21" }, // R32_UINT 240x135 load and store
    Row3 { ty: 13, format: 71, dcc: false, base: 0, last: 0, max_mip: 0, size: Some((256, 256)), depth: Some(360), forms: F_STORE, witnesses: "871a998b rl_probe5 case 30" }, // R16G16B16A16_SFLOAT array of 360, 256x256 store
    Row3 { ty: 13, format: 20, dcc: false, base: 0, last: 0, max_mip: 0, size: Some((3840, 2160)), depth: Some(4), forms: F_LOAD | F_STORE, witnesses: "871a998b rl_probe5 case 32" }, // R32_UINT array of 4, 3840x2160 load and store (pixel stage storage)
];

/// The round 5 cases with a resource-info or compare instruction (probe commit `871a998b`, test `rl_probe/round5.rs`): the
/// same measurement as [`ROWS5`], and the ops compared are the size and level outputs of `image_get_resinfo` (view level 0
/// in cases 2, 8, 15 and 17, levels 0, 1, 2 and 8 in case 29) and the results of `image_sample_c_lz` and `image_gather4_c_lz_o`
/// with LESS_OR_EQUAL samplers, beside the fetch and sample forms the row lists: 0 differing cells in each. Exact like the
/// other tables; the layout is the driver's, as before. Case 17 was drawn with real DCC.
pub const ROWS5Q: [Row3; 7] = [
    Row3 { ty: 10, format: 71, dcc: false, base: 0, last: 0, max_mip: 0, size: Some((256, 256)), depth: Some(4), forms: F_LOAD | F_RESINFO, witnesses: "871a998b rl_probe5 case 2" }, // R16G16B16A16_SFLOAT volume 256x256x4 fetch and resinfo
    Row3 { ty: 9, format: 22, dcc: false, base: 1, last: 1, max_mip: 8, size: Some((1920, 1080)), depth: None, forms: F_LOAD | F_RESINFO, witnesses: "871a998b rl_probe5 case 8" }, // R32_SFLOAT 1920x1080 level 1 of 9 fetch and resinfo
    Row3 { ty: 13, format: 22, dcc: false, base: 0, last: 0, max_mip: 0, size: Some((1024, 1024)), depth: Some(4), forms: F_GATHER4_C_LZ_O, witnesses: "871a998b rl_probe5 case 13" }, // R32_SFLOAT array of 4, 1024x1024 compare gather
    Row3 { ty: 13, format: 22, dcc: false, base: 0, last: 0, max_mip: 0, size: Some((1024, 1024)), depth: Some(4), forms: F_GATHER4_C_LZ_O | F_SAMPLE_C_LZ, witnesses: "871a998b rl_probe5 case 14" }, // same, compare gather and compare sample
    Row3 { ty: 9, format: 22, dcc: false, base: 0, last: 0, max_mip: 0, size: Some((1920, 1080)), depth: None, forms: F_LOAD | F_RESINFO, witnesses: "871a998b rl_probe5 case 15" }, // R32_SFLOAT 1920x1080 fetch and resinfo
    Row3 { ty: 9, format: 71, dcc: true, base: 0, last: 0, max_mip: 0, size: Some((3840, 2160)), depth: None, forms: F_SAMPLE_LZ | F_RESINFO, witnesses: "871a998b rl_probe5 case 17" }, // R16G16B16A16_SFLOAT 3840x2160 drawn, sample_lz and resinfo
    Row3 { ty: 9, format: 22, dcc: false, base: 0, last: 8, max_mip: 8, size: Some((512, 256)), depth: None, forms: F_SAMPLE_L | F_RESINFO, witnesses: "871a998b rl_probe5 case 29" }, // R32_SFLOAT 512x256 chain, sample_l and resinfo
];

/// The clause that failed, in the order `check` tries them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Clause {
    Msaa,
    Type,
    Format,
    Dcc,
    Levels,
    Size,
    Op,
}

impl Clause {
    fn name(self) -> &'static str {
        match self {
            Clause::Msaa => name::TEXTURE_LEVEL_ZERO_MSAA,
            Clause::Type => name::TEXTURE_LEVEL_ZERO_TYPE,
            Clause::Format => name::TEXTURE_LEVEL_ZERO_FORMAT,
            Clause::Dcc => name::TEXTURE_LEVEL_ZERO_DCC,
            Clause::Levels => name::TEXTURE_LEVEL_ZERO_LEVELS,
            Clause::Size => name::TEXTURE_LEVEL_ZERO_SIZE,
            Clause::Op => name::TEXTURE_LEVEL_ZERO_OP,
        }
    }
}

fn ops_of(u: ImageUses) -> u8 {
    u8::from(u.sample) * SAMPLE | u8::from(u.gather) * GATHER | u8::from(u.fetch) * FETCH | u8::from(u.store) * STORE
}

/// The T# resource level 0 check: Ok when the use is inside a row of [`ROWS`] or [`ROWS3`], else the refusal name with
/// its clause: the furthest clause any row reached.
pub fn check(words: &[u32; 8], uses: ImageUses) -> Result<(), &'static str> {
    let t = Tsharp::decode(words);
    if T_MSAA.contains(&t.ty) {
        return Err(Clause::Msaa.name());
    }
    let dcc = words[6] & super::DCC_ENABLE != 0;
    let first = check_rows(&t, dcc, uses);
    let Err(mut worst) = first else { return Ok(()) };
    // Round 3 speaks only for a use whose every instruction is a listed read.
    if uses.forms != 0 && !uses.other {
        match check_rows3(&t, dcc, uses) {
            Ok(()) => return Ok(()),
            Err(c) => worst = worst.max(c),
        }
    }
    // Round 4 likewise, and it is the only table with a store.
    if uses.forms != 0 && !uses.other {
        match check_rows4(&t, dcc, uses) {
            Ok(()) => return Ok(()),
            Err(c) => worst = worst.max(c),
        }
    }
    // Round 5 likewise: exact rows, stores among them.
    if uses.forms != 0 && !uses.other {
        match check_rows5(&t, dcc, uses) {
            Ok(()) => return Ok(()),
            Err(c) => worst = worst.max(c),
        }
    }
    // The resource-info and compare forms: exact rows of their own, and only for a use that names nothing else unlisted.
    if uses.forms & F_QC != 0 && uses.forms & F_OTHER == 0 {
        match check_exact(&ROWS5Q, &t, dcc, uses) {
            Ok(()) => return Ok(()),
            Err(c) => worst = worst.max(c),
        }
    }
    Err(worst.name())
}

/// The first table: category rows. Err is the clause where the furthest row failed.
fn check_rows(t: &Tsharp, dcc: bool, uses: ImageUses) -> Result<(), Clause> {
    // The resource's mip count as the decode takes it (`texture_spec_with`).
    let levels = if t.max_mip > 0 { t.max_mip + 1 } else { t.last_level + 1 };
    let mut rows: Vec<&Row> = ROWS.iter().filter(|r| r.ty == t.ty).collect();
    if rows.is_empty() {
        return Err(Clause::Type);
    }
    rows.retain(|r| r.format == t.format);
    if rows.is_empty() {
        return Err(Clause::Format);
    }
    rows.retain(|r| if dcc { r.dcc_on } else { r.dcc_off });
    if rows.is_empty() {
        return Err(Clause::Dcc);
    }
    rows.retain(|r| match r.levels {
        Levels::Upto(n) => levels <= n && t.last_level < n,
        Levels::ZeroOnly => t.base_level == 0 && t.last_level == 0 && t.max_mip == 0,
    });
    if rows.is_empty() {
        return Err(Clause::Levels);
    }
    // A row for one image size only is outside for any other size.
    rows.retain(|r| r.size.is_none_or(|s| s == (t.width, t.height)));
    if rows.is_empty() {
        return Err(Clause::Size);
    }
    let want = ops_of(uses);
    if uses.other || want == 0 || !rows.iter().any(|r| want & !r.ops == 0) {
        return Err(Clause::Op);
    }
    Ok(())
}

/// The round 4 table: exact rows (the same match as [`check_rows3`]). Err is the clause where the furthest row failed.
fn check_rows4(t: &Tsharp, dcc: bool, uses: ImageUses) -> Result<(), Clause> {
    check_exact(&ROWS4, t, dcc, uses)
}

/// The round 5 table: exact rows (the same match as [`check_rows3`]).
fn check_rows5(t: &Tsharp, dcc: bool, uses: ImageUses) -> Result<(), Clause> {
    check_exact(&ROWS5, t, dcc, uses)
}

/// The round 3 table: exact rows. Err is the clause where the furthest row failed.
fn check_rows3(t: &Tsharp, dcc: bool, uses: ImageUses) -> Result<(), Clause> {
    check_exact(&ROWS3, t, dcc, uses)
}

/// The exact-row match: type, format, DCC, levels, size and depth, then every form in a row's forms.
fn check_exact(table: &[Row3], t: &Tsharp, dcc: bool, uses: ImageUses) -> Result<(), Clause> {
    let mut rows: Vec<&Row3> = table.iter().filter(|r| r.ty == t.ty).collect();
    if rows.is_empty() {
        return Err(Clause::Type);
    }
    rows.retain(|r| r.format == t.format);
    if rows.is_empty() {
        return Err(Clause::Format);
    }
    rows.retain(|r| r.dcc == dcc);
    if rows.is_empty() {
        return Err(Clause::Dcc);
    }
    rows.retain(|r| r.base == t.base_level && r.last == t.last_level && r.max_mip == t.max_mip);
    if rows.is_empty() {
        return Err(Clause::Levels);
    }
    // The image size of a DCC row, and the layers or depth of an array, cube or volume row (`Tsharp::depth` is word 4
    // bits 12:0 plus one).
    rows.retain(|r| r.size.is_none_or(|s| s == (t.width, t.height)) && r.depth.is_none_or(|d| d == t.depth));
    if rows.is_empty() {
        return Err(Clause::Size);
    }
    if !rows.iter().any(|r| uses.forms & !r.forms == 0) {
        return Err(Clause::Op);
    }
    Ok(())
}

/// The op kind of one image instruction. Sample = a plain `image_sample*` (not a compare), gather = a non-compare
/// `image_gather4*`, fetch = `image_load` or `image_load_mip`; anything else (or an unnamed opcode) is `other`.
pub fn kind_of(name: Option<&str>) -> ImageUses {
    let form = |listed: u16| if listed != 0 { listed } else { F_UNLISTED };
    match name {
        Some(n) if crate::gpu::native_frame::draw::is_plain_sample(n) => {
            let f = match n {
                "image_sample" => F_SAMPLE,
                "image_sample_l" => F_SAMPLE_L,
                "image_sample_lz" => F_SAMPLE_LZ,
                "image_sample_lz_o" => F_SAMPLE_LZ_O,
                "image_sample_d" => F_SAMPLE_D,
                _ => 0,
            };
            ImageUses { sample: true, forms: form(f), ..Default::default() }
        }
        Some(n) if n.starts_with("image_gather4") && n != "image_gather4_c" && !n.starts_with("image_gather4_c_") => {
            ImageUses { gather: true, forms: form(if n == "image_gather4_lz" { F_GATHER4_LZ } else { 0 }), ..Default::default() }
        }
        Some(n @ ("image_load" | "image_load_mip")) => ImageUses { fetch: true, forms: if n == "image_load" { F_LOAD } else { F_LOAD_MIP }, ..Default::default() },
        Some(n @ ("image_store" | "image_store_mip")) => ImageUses { store: true, forms: form(if n == "image_store" { F_STORE } else { 0 }), ..Default::default() },
        Some("image_get_resinfo") => ImageUses { other: true, forms: F_RESINFO, ..Default::default() },
        Some("image_sample_c_lz") => ImageUses { other: true, forms: F_SAMPLE_C_LZ, ..Default::default() },
        Some("image_gather4_c_lz_o") => ImageUses { other: true, forms: F_GATHER4_C_LZ_O, ..Default::default() },
        _ => ImageUses { other: true, forms: F_OTHER, ..Default::default() },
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
