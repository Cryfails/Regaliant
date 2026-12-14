//! Format table proof (piece im1fmttab): every T# FORMAT id, every CB_COLORn_INFO (FORMAT, NUMBER_TYPE, COMP_SWAP) triple and the
//! image predicates give the Vulkan format or answer their primary source names, and every id or triple the source does not define
//! stays a named refusal. Expectations come from the source names.
//! Offline comparisons pin the previously admitted formats.
//!
//! Sources (quoted in the comments where each is used):
//! - Mesa `src/amd/registers/gfx10-rsrc.json`, enum `GFX10_FORMAT` (ids and names: `MESA_GFX10_FORMAT`).
//! - Mesa `src/amd/registers/gfx10.json` (the gfx10 family file) and `gfx103.json` (the RDNA2 file the PS5's registers are), enums `ColorFormat`,
//!   `SurfaceNumber` (the CB NUMBER_TYPE field) and `SurfaceSwap` (the COMP_SWAP field): `MESA_COLOR_FORMAT`, `MESA_NUMBER_TYPE`,
//!   `MESA_SURFACE_SWAP`. The one difference of the two files in the ColorFormat enum is value 24: `COLOR_RESERVED_24` in gfx10.json,
//!   `COLOR_5_9_9_9` in gfx103.json; the RDNA2 file is the table's source for 24.
//! - RDNA2 ISA Table 45 / Table 47 (the T# FORMAT field, 9 bits: ids 0..=511) and Linux `gc_10_3_0_sh_mask.h`
//!   `CB_COLOR0_INFO__FORMAT` (bits 6:2), `__NUMBER_TYPE` (bits 10:8), `__COMP_SWAP` (bits 12:11).
//! - Vulkan spec, chapter Formats: a packed format names its components from the most significant bit down
//!   (`VK_FORMAT_B5G6R5_UNORM_PACK16`: "a 5-bit B component in bits 11..15, a 6-bit G component in bits 5..10, and a 5-bit R
//!   component in bits 0..4"; `A2B10G10R10_UNORM_PACK32`, `B10G11R11_UFLOAT_PACK32`, `E5B9G9R9_UFLOAT_PACK32` the same way), and the
//!   spec's mandatory format support tables for sampled images.
//!
//! Cost per frame: none. These tests run no device and add no code to the frame path.

use super::*;
use std::collections::HashMap;
use crate::gpu::images as oracle;

fn cb_format(layout: u32, kind: u32, swap: u32) -> Option<vk::Format> {
    format_table::color_target(layout, kind, swap).ok()
}

/// The format the register decode gives a (FORMAT, NUMBER_TYPE, COMP_SWAP) with no ENDIAN: the table's, or where no Vulkan format has the bytes
/// the unsigned format of the element's size with the CB's packing (covcb2t2r2b, `format_table::color_plan_endian`).
fn bind_format(layout: u32, kind: u32, swap: u32) -> Option<vk::Format> {
    format_table::color_plan_endian(layout, kind, swap, 0).map(|p| p.format).ok()
}

const MESA_GFX10_FORMAT: [(u16, &str); 160] = [
    (0, "INVALID"), (1, "8_UNORM"), (2, "8_SNORM"), (3, "8_USCALED"), (4, "8_SSCALED"),
    (5, "8_UINT"), (6, "8_SINT"), (7, "16_UNORM"), (8, "16_SNORM"), (9, "16_USCALED"),
    (10, "16_SSCALED"), (11, "16_UINT"), (12, "16_SINT"), (13, "16_FLOAT"), (14, "8_8_UNORM"),
    (15, "8_8_SNORM"), (16, "8_8_USCALED"), (17, "8_8_SSCALED"), (18, "8_8_UINT"), (19, "8_8_SINT"),
    (20, "32_UINT"), (21, "32_SINT"), (22, "32_FLOAT"), (23, "16_16_UNORM"), (24, "16_16_SNORM"),
    (25, "16_16_USCALED"), (26, "16_16_SSCALED"), (27, "16_16_UINT"), (28, "16_16_SINT"), (29, "16_16_FLOAT"),
    (30, "10_11_11_UNORM"), (31, "10_11_11_SNORM"), (32, "10_11_11_USCALED"), (33, "10_11_11_SSCALED"), (34, "10_11_11_UINT"),
    (35, "10_11_11_SINT"), (36, "10_11_11_FLOAT"), (37, "11_11_10_UNORM"), (38, "11_11_10_SNORM"), (39, "11_11_10_USCALED"),
    (40, "11_11_10_SSCALED"), (41, "11_11_10_UINT"), (42, "11_11_10_SINT"), (43, "11_11_10_FLOAT"), (44, "10_10_10_2_UNORM"),
    (45, "10_10_10_2_SNORM"), (46, "10_10_10_2_USCALED"), (47, "10_10_10_2_SSCALED"), (48, "10_10_10_2_UINT"), (49, "10_10_10_2_SINT"),
    (50, "2_10_10_10_UNORM"), (51, "2_10_10_10_SNORM"), (52, "2_10_10_10_USCALED"), (53, "2_10_10_10_SSCALED"), (54, "2_10_10_10_UINT"),
    (55, "2_10_10_10_SINT"), (56, "8_8_8_8_UNORM"), (57, "8_8_8_8_SNORM"), (58, "8_8_8_8_USCALED"), (59, "8_8_8_8_SSCALED"),
    (60, "8_8_8_8_UINT"), (61, "8_8_8_8_SINT"), (62, "32_32_UINT"), (63, "32_32_SINT"), (64, "32_32_FLOAT"),
    (65, "16_16_16_16_UNORM"), (66, "16_16_16_16_SNORM"), (67, "16_16_16_16_USCALED"), (68, "16_16_16_16_SSCALED"), (69, "16_16_16_16_UINT"),
    (70, "16_16_16_16_SINT"), (71, "16_16_16_16_FLOAT"), (72, "32_32_32_UINT"), (73, "32_32_32_SINT"), (74, "32_32_32_FLOAT"),
    (75, "32_32_32_32_UINT"), (76, "32_32_32_32_SINT"), (77, "32_32_32_32_FLOAT"), (128, "8_SRGB"), (129, "8_8_SRGB"),
    (130, "8_8_8_8_SRGB"), (131, "6E4_FLOAT"), (132, "5_9_9_9_FLOAT"), (133, "5_6_5_UNORM"), (134, "1_5_5_5_UNORM"),
    (135, "5_5_5_1_UNORM"), (136, "4_4_4_4_UNORM"), (137, "4_4_UNORM"), (138, "1_UNORM"), (139, "1_REVERSED_UNORM"),
    (140, "32_FLOAT_CLAMP"), (141, "8_24_UNORM"), (142, "8_24_UINT"), (143, "24_8_UNORM"), (144, "24_8_UINT"),
    (145, "X24_8_32_UINT"), (146, "X24_8_32_FLOAT"), (147, "GB_GR_UNORM"), (148, "GB_GR_SNORM"), (149, "GB_GR_UINT"),
    (150, "GB_GR_SRGB"), (151, "BG_RG_UNORM"), (152, "BG_RG_SNORM"), (153, "BG_RG_UINT"), (154, "BG_RG_SRGB"),
    (156, "FMASK8_S2_F1"), (157, "FMASK8_S4_F1"), (158, "FMASK8_S8_F1"), (159, "FMASK8_S2_F2"), (160, "FMASK8_S4_F2"),
    (161, "FMASK8_S4_F4"), (162, "FMASK16_S16_F1"), (163, "FMASK16_S8_F2"), (164, "FMASK32_S16_F2"), (165, "FMASK32_S8_F4"),
    (166, "FMASK32_S8_F8"), (167, "FMASK64_S16_F4"), (168, "FMASK64_S16_F8"), (169, "BC1_UNORM"), (170, "BC1_SRGB"),
    (171, "BC2_UNORM"), (172, "BC2_SRGB"), (173, "BC3_UNORM"), (174, "BC3_SRGB"), (175, "BC4_UNORM"),
    (176, "BC4_SNORM"), (177, "BC5_UNORM"), (178, "BC5_SNORM"), (179, "BC6_UFLOAT"), (180, "BC6_SFLOAT"),
    (181, "BC7_UNORM"), (182, "BC7_SRGB"), (265, "MM_8_UNORM"), (266, "MM_8_UINT"), (267, "MM_8_8_UNORM"),
    (268, "MM_8_8_UINT"), (269, "MM_8_8_8_8_UNORM"), (270, "MM_8_8_8_8_UINT"), (271, "MM_VYUY8_UNORM"), (272, "MM_VYUY8_UINT"),
    (273, "MM_10_11_11_UNORM"), (274, "MM_10_11_11_UINT"), (275, "MM_2_10_10_10_UNORM"), (276, "MM_2_10_10_10_UINT"), (277, "MM_16_16_16_16_UNORM"),
    (278, "MM_16_16_16_16_UINT"), (279, "MM_10_IN_16_UNORM"), (280, "MM_10_IN_16_UINT"), (281, "MM_10_IN_16_16_UNORM"), (282, "MM_10_IN_16_16_UINT"),
    (283, "MM_10_IN_16_16_16_16_UNORM"), (284, "MM_10_IN_16_16_16_16_UINT"), (285, "7E3_FLOAT"), (286, "YCBCR_UNORM"), (287, "YCBCR_SNORM"),
    (288, "YCBCR_USCALED"), (289, "YCBCR_SSCALED"), (290, "YCBCR_UINT"), (291, "YCBCR_SINT"), (292, "YCBCR_SRGB"),
];

const MESA_COLOR_FORMAT: [(u32, &str); 32] = [
    (0, "INVALID"), (1, "8"), (2, "16"), (3, "8_8"),
    (4, "32"), (5, "16_16"), (6, "10_11_11"), (7, "11_11_10"),
    (8, "10_10_10_2"), (9, "2_10_10_10"), (10, "8_8_8_8"), (11, "32_32"),
    (12, "16_16_16_16"), (13, "RESERVED_13"), (14, "32_32_32_32"), (15, "RESERVED_15"),
    (16, "5_6_5"), (17, "1_5_5_5"), (18, "5_5_5_1"), (19, "4_4_4_4"),
    (20, "8_24"), (21, "24_8"), (22, "X24_8_32_FLOAT"), (23, "RESERVED_23"),
    (24, "5_9_9_9"), (25, "RESERVED_25"), (26, "RESERVED_26"), (27, "RESERVED_27"),
    (28, "RESERVED_28"), (29, "RESERVED_29"), (30, "RESERVED_30"), (31, "2_10_10_10_6E4"),
];

const MESA_NUMBER_TYPE: [(u32, &str); 8] = [
    (0, "UNORM"), (1, "SNORM"), (2, "USCALED"), (3, "SSCALED"),
    (4, "UINT"), (5, "SINT"), (6, "SRGB"), (7, "FLOAT"),
];

const MESA_SURFACE_SWAP: [(u32, &str); 4] = [
    (0, "SWAP_STD"), (1, "SWAP_ALT"), (2, "SWAP_STD_REV"), (3, "SWAP_ALT_REV"),
];

/// Every core Vulkan 1.0 format by its spec name (`R8G8B8A8_UNORM`), from the raw values 0..=184 (`VK_FORMAT_UNDEFINED` to
/// `VK_FORMAT_ASTC_12x12_SRGB_BLOCK`). The expected formats are looked up here by a name composed from the source's components,
/// never taken from the table under test.
fn vulkan_formats() -> &'static HashMap<String, vk::Format> {
    static M: std::sync::OnceLock<HashMap<String, vk::Format>> = std::sync::OnceLock::new();
    M.get_or_init(|| (1..=184).map(|raw| (format!("{:?}", vk::Format::from_raw(raw)), vk::Format::from_raw(raw))).collect())
}

fn vulkan(name: &str) -> Option<vk::Format> {
    vulkan_formats().get(name).copied()
}

/// The Vulkan format a component layout and number type name, by one rule (None: the source defines it, no Vulkan sampled and
/// colour attachment format of this engine's table is its equal; the table must refuse it by name).
///
/// `layout` is the Mesa name without its number type (`8_8_8_8`, `2_10_10_10`, `BC1`): component widths from the most significant
/// bit down, so the first component of Mesa's list is the Vulkan packed format's first component too (Vulkan Formats: "packed
/// formats list components from the most significant bit"). `num` is the Mesa number type token.
///   1. Block formats BCn: the Vulkan BCn block format of the same number type (BC1 has the 1-bit alpha mode: `BC1_RGBA`; BC6 is
///      `BC6H`).
///   2. One width for all components (8, 16 or 32) and 1, 2 or 4 components: Vulkan `R<w>`, `R<w>G<w>`, `R<w>G<w>B<w>A<w>` with the
///      number type, only for the pairs of width and type Vulkan requires of a sampled image (the spec's mandatory format tables:
///      8-bit UNORM SNORM UINT SINT SRGB, 16-bit UNORM SNORM UINT SINT SFLOAT, 32-bit UINT SINT SFLOAT). A scaled number type
///      (USCALED, SSCALED) is a vertex attribute type, not a texel type; three components of 32 bits is optional in Vulkan.
///   3. The four packed layouts the spec names with their component order: 2_10_10_10 (UNORM, UINT: `A2B10G10R10_*_PACK32`),
///      10_11_11 FLOAT (`B10G11R11_UFLOAT_PACK32`), 5_9_9_9 FLOAT (`E5B9G9R9_UFLOAT_PACK32`), 5_6_5 UNORM
///      (`B5G6R5_UNORM_PACK16`). The spec's other packed names (`A2B10G10R10_SNORM` and `SINT`, `A1B5G5R5`, `R5G5B5A1`, ...) are
///      not required of a sampled image, and every other Mesa layout (10_10_10_2, 11_11_10, 8_24, 4_4_4_4, 1_5_5_5, 5_5_5_1, ...)
///      has no Vulkan format with that component order.
fn expected_vulkan(layout: &str, num: &str) -> Option<vk::Format> {
    if let Some(block) = layout.strip_prefix("BC") {
        let n: u32 = block.parse().ok()?;
        let base = match n {
            1 => "BC1_RGBA".to_string(),
            6 => "BC6H".to_string(),
            n => format!("BC{n}"),
        };
        return vulkan(&format!("{base}_{num}_BLOCK"));
    }
    let widths: Vec<u32> = layout.split('_').map(|w| w.parse().ok()).collect::<Option<_>>()?;
    let suffix = match num {
        "UNORM" | "SNORM" | "UINT" | "SINT" | "SRGB" => num,
        "FLOAT" => "SFLOAT",
        _ => return None,
    };
    let packed = match (widths.as_slice(), num) {
        ([2, 10, 10, 10], "UNORM" | "UINT") => Some(format!("A2B10G10R10_{num}_PACK32")),
        ([10, 11, 11], "FLOAT") => Some("B10G11R11_UFLOAT_PACK32".to_string()),
        ([5, 9, 9, 9], "FLOAT") => Some("E5B9G9R9_UFLOAT_PACK32".to_string()),
        ([5, 6, 5], "UNORM") => Some("B5G6R5_UNORM_PACK16".to_string()),
        _ => None,
    };
    if let Some(p) = packed {
        return vulkan(&p);
    }
    let w = widths[0];
    if widths.iter().any(|&x| x != w) || ![1, 2, 4].contains(&widths.len()) {
        return None;
    }
    let required = match w {
        8 => ["UNORM", "SNORM", "UINT", "SINT", "SRGB"].contains(&suffix),
        16 => ["UNORM", "SNORM", "UINT", "SINT", "SFLOAT"].contains(&suffix),
        32 => ["UINT", "SINT", "SFLOAT"].contains(&suffix),
        _ => false,
    };
    if !required {
        return None;
    }
    let comps: String = "RGBA".chars().take(widths.len()).map(|c| format!("{c}{w}")).collect();
    vulkan(&format!("{comps}_{suffix}"))
}

/// The expected format of a Mesa GFX10_FORMAT name (`8_8_8_8_UNORM`): the layout and the number type are split at the last `_`; a
/// name whose layout is not a list of widths (`6E4_FLOAT`, `GB_GR_UNORM`, `FMASK8_S2_F1`, `32_FLOAT_CLAMP`, `YCBCR_SNORM`, ...) is no
/// colour layout of a Vulkan format.
fn expected_of_gfx10_name(name: &str) -> Option<vk::Format> {
    let (layout, num) = name.rsplit_once('_')?;
    expected_vulkan(layout, num)
}

fn with_format(id: u32) -> [u32; 8] {
    with(1, (good()[1] & !(0x1ff << 20)) | (id << 20))
}

/// The T# FORMAT ids the old table leaves out and the native path's map (`vkformat`) takes where the device offers the format:
/// 10_10_10_2 UNORM SNORM UINT SINT (repacked), 2_10_10_10 SNORM and SINT, 1_5_5_5, 5_5_5_1, 4_4_4_4 and 4_4 (R4G4).
const NATIVE_ONLY: [u16; 10] = [44, 45, 48, 49, 51, 55, 134, 135, 136, 137];

/// Every id the table maps (the answer must be non-None for exactly these).
fn mapped_t_ids() -> Vec<u16> {
    (0..=511u16).filter(|&id| format_table::base_format(id).is_some()).collect()
}

/// RDNA2 ISA Table 47 / Mesa `GFX10_FORMAT` through the engine's own name table (`rdna::format::gfx10`): the engine's element sizes
/// come from it, so it must say what Mesa says for every id it defines.
#[test]
fn the_rdna_format_names_are_mesas_gfx10_format_names() {
    let mesa: HashMap<u16, &str> = MESA_GFX10_FORMAT.iter().copied().collect();
    assert_eq!(mesa.len(), MESA_GFX10_FORMAT.len(), "an id twice in the Mesa table");
    for id in 0..=511u16 {
        match (rdna::format::gfx10(id), mesa.get(&id)) {
            (Some(f), Some(&n)) => assert_eq!(f.name, n, "id {id}"),
            (Some(f), None) => panic!("id {id} ({}) is named by the engine but not by Mesa", f.name),
            // Mesa defines it, the engine has no name for it (INVALID, FMASK, MM_, YCBCR, 7E3_FLOAT): no format, no element size.
            (None, Some(_)) | (None, None) => {}
        }
    }
    // Must change nothing: the names the game's T#s carry.
    assert_eq!(rdna::format::gfx10(56).unwrap().name, "8_8_8_8_UNORM");
    assert_eq!(rdna::format::gfx10(169).unwrap().name, "BC1_UNORM");
}

/// RDNA2 ISA Table 47 (T# FORMAT, 9 bits) with Mesa `GFX10_FORMAT`: every id 0..=511 gives the Vulkan format its name says, or
/// is a refusal (`texture_format_unmapped`) when the name has no Vulkan format of this engine's table, or when Mesa does not define
/// the id at all (78..=127, 155, 183..=264, 293..=511).
#[test]
fn every_t_format_id_maps_to_the_format_its_name_says() {
    let mesa: HashMap<u16, &str> = MESA_GFX10_FORMAT.iter().copied().collect();
    let (mut mapped, mut refused, mut undefined) = (0, 0, 0);
    for id in 0..=511u16 {
        let got = format_table::base_format(id);
        // covdesc2t2: the ids an AMD table defines are exactly Mesa's; an id outside them (or INVALID) is an unbound resource.
        assert_eq!(super::super::tsharp::format_defined(id), mesa.contains_key(&id), "defined T# FORMAT {id}");
        let want = mesa.get(&id).and_then(|n| expected_of_gfx10_name(n));
        assert_eq!(got, want, "T# FORMAT {id} ({:?})", mesa.get(&id));
        assert_eq!(got, oracle::vk_format(id), "old T# encoding {id}");
        match (mesa.contains_key(&id), got) {
            (_, Some(f)) => {
                mapped += 1;
                // The element size the layout code uses (`rdna::format::gfx10(id).bytes()`) is the Vulkan format's texel (block) size.
                let native = vkformat::resolve(id).unwrap();
                assert_eq!(native, vkformat::NativeFormat { format: f, chan: vkformat::IDENTITY_CHAN });
                let bytes = format_table::aspect_bytes(f, vk::ImageAspectFlags::COLOR).unwrap();
                assert_eq!(bytes, rdna::format::gfx10(id).expect("mapped ID has an AMD name").bytes());
                assert_eq!(bytes, oracle::texel_bytes(f), "T# FORMAT {id}");
            }
            (true, None) => refused += 1,
            (false, None) => undefined += 1,
        }
        // The store's entry point: a mapped id decodes to its Vulkan format for a sampled view, and an unmapped one is named.
        let spec = texture_spec(&with_format(id as u32)).map(|s| s.format);
        match got {
            Some(f) => assert_eq!(spec, Ok(f), "texture_spec of T# FORMAT {id}"),
            // The native path's own map (`vkformat`) takes the ten colour layouts the old table leaves out (here on a device that offers
            // them all); every other id the table refuses stays the named refusal.
            None if NATIVE_ONLY.contains(&id) => assert_eq!(spec, crate::gpu::native_frame::images::tsharp::vkformat::resolve(id).map(|n| n.format), "texture_spec of T# FORMAT {id}"),
            None => assert_eq!(spec, Err(name::TEXTURE_FORMAT), "texture_spec of T# FORMAT {id}"),
        }
    }
    // Pin the counts (must change nothing): 58 mapped ids, 102 ids Mesa names and the table refuses, 352 ids no source defines.
    assert_eq!((mapped, refused, undefined), (58, 102, 352));
    // The ids the games' saves reach (COVERAGE seen counts), each by its Vulkan name.
    for (id, f) in [
        (71, vk::Format::R16G16B16A16_SFLOAT),
        (169, vk::Format::BC1_RGBA_UNORM_BLOCK),
        (181, vk::Format::BC7_UNORM_BLOCK),
        (170, vk::Format::BC1_RGBA_SRGB_BLOCK),
        (175, vk::Format::BC4_UNORM_BLOCK),
        (56, vk::Format::R8G8B8A8_UNORM),
        (36, vk::Format::B10G11R11_UFLOAT_PACK32),
        (50, vk::Format::A2B10G10R10_UNORM_PACK32),
        (133, vk::Format::B5G6R5_UNORM_PACK16),
        (132, vk::Format::E5B9G9R9_UFLOAT_PACK32),
    ] {
        assert_eq!(format_table::base_format(id), Some(f), "T# FORMAT {id}");
    }
    // A value outside the 9-bit field is no id.
    for id in [512u16, 1000, 0x7fff, 0xffff] {
        assert_eq!(format_table::base_format(id), oracle::vk_format(id), "T# FORMAT {id}");
        assert_eq!(vkformat::resolve(id), Err(name::TEXTURE_FORMAT));
    }
    // Every admitted format has a known block size.
    for id in mapped_t_ids() {
        assert!(format_table::color(format_table::base_format(id).unwrap()).is_some(), "T# FORMAT {id}");
    }
}

/// ISA Table 45 (T# FORMAT bits 25:20 and the bit above them, 9 bits in all) and a view of the image the same T# made: the view of
/// a T# has the format of the image (`ViewKey.format = TextureSpec.format`, the image's `ImageKey.format` from the same id), for
/// every mapped id, in a sampled and in a storage form; storage keeps the T# format as it is (no UNORM stand-in for an sRGB or a
/// block format; the device names what it cannot store), and the sampler decode names the sRGB ones.
#[test]
fn storage_format_keeps_every_format_but_is_named_for_srgb() {
    let mesa: HashMap<u16, &str> = MESA_GFX10_FORMAT.iter().copied().collect();
    let store = ImageUses { store: true, forms: envelope::F_STORE, ..Default::default() };
    for id in 0..=511u16 {
        let words = with_format(id as u32);
        let srgb_name = mesa.get(&id).is_some_and(|n| n.ends_with("_SRGB")) && format_table::base_format(id).is_some();
        assert_eq!(view_format_is_srgb(&words), srgb_name, "sRGB naming of T# FORMAT {id}");
        let Some(f) = format_table::base_format(id) else {
            if NATIVE_ONLY.contains(&id) {
                // Taken from the native map: the sampled and the storage view are of the one format it gives.
                let nf = crate::gpu::native_frame::images::tsharp::vkformat::resolve(id).expect("a device that offers every format").format;
                let sampled = texture_spec(&words).unwrap();
                let stored = texture_spec_view(&words, false, store, true).unwrap();
                assert_eq!((sampled.format, stored.format), (nf, nf), "native view format of T# FORMAT {id}");
                let expected = matches!(id, 44 | 45 | 48 | 49 | 135 | 137).then_some(name::TEXTURE_STORAGE_CHANNEL_ORDER);
                assert_eq!(storage_view_refusal(&stored, true), expected, "T# FORMAT {id}");
                continue;
            }
            assert_eq!(texture_spec_view(&words, false, store, true).unwrap_err(), name::TEXTURE_FORMAT, "storage, T# FORMAT {id}");
            continue;
        };
        let (sampled, stored) = (texture_spec(&words).unwrap(), texture_spec_view(&words, false, store, true).unwrap());
        assert_eq!((sampled.format, stored.format), (f, f), "view format of T# FORMAT {id}");
        assert_eq!((sampled.chan, stored.chan), (vkformat::IDENTITY_CHAN, vkformat::IDENTITY_CHAN));
    }
    // The formats named sRGB are exactly the seven sRGB ids (Mesa 8_SRGB, 8_8_SRGB, 8_8_8_8_SRGB, BC1, BC2, BC3, BC7 _SRGB).
    let named: Vec<u16> = (0..=511u16).filter(|&id| view_format_is_srgb(&with_format(id as u32))).collect();
    assert_eq!(named, vec![128, 129, 130, 170, 172, 174, 182]);
    // Must change nothing: the title's colour formats are not sRGB-named and keep their format in a storage view.
    assert!(!view_format_is_srgb(&with_format(56)));
    assert_eq!(texture_spec_view(&with_format(56), false, store, true).unwrap().format, vk::Format::R8G8B8A8_UNORM);
}

/// T# 4_4 UNORM (137, Mesa `GFX10_FORMAT`): two 4-bit fields in one byte, x in bits 0..3 (`rdna::format` lists the widths from the least significant bit
/// up). Vulkan `R4G4_UNORM_PACK8` has R in bits 4..7 and G in bits 0..3 (Vulkan Formats), so stored x is G and y is R: `chan` [1, 0, 2, 3]. The old
/// table has no entry (still refused by it), the element sizes agree (one byte), and the native map takes it only where the device offers the format.
#[test]
fn the_4_4_texture_format_is_r4g4_in_the_other_channel_order_and_only_where_the_device_offers_it() {
    use vkformat::made_up_device;
    let g = rdna::format::gfx10(137).unwrap();
    assert_eq!((g.name, g.bits, g.bytes(), g.num), ("4_4_UNORM", [4, 4, 0, 0], 1, rdna::format::Num::Unorm));
    assert_eq!(format_table::base_format(137), None);
    assert_eq!(oracle::vk_format(137), None);
    let r4g4 = vk::Format::R4G4_UNORM_PACK8;
    assert_eq!(format_table::aspect_bytes(r4g4, vk::ImageAspectFlags::COLOR), Some(1));
    assert_eq!(oracle::texel_bytes(r4g4), 1);
    assert_eq!(format_table::color(r4g4).map(|c| (c.kind, c.channels)), Some((rdna::format::Num::Unorm, 2)));
    assert_eq!(format_table::snapshot_plane(r4g4), None);
    // Offered: a sampled and a storage view of the one format, in the other channel order (a storage view refuses that order by name).
    made_up_device(None);
    let store = ImageUses { store: true, forms: envelope::F_STORE, ..Default::default() };
    let words = with_format(137);
    let (sampled, stored) = (texture_spec(&words).unwrap(), texture_spec_view(&words, false, store, true).unwrap());
    assert_eq!((sampled.format, sampled.chan), (r4g4, [1, 0, 2, 3]));
    assert_eq!(storage_view_refusal(&stored, true), Some(name::TEXTURE_STORAGE_CHANNEL_ORDER));
    assert_eq!(storage_view_refusal(&sampled, false), None);
    // Not offered (the device reports no R4G4, only its neighbours): the named refusal, never R8G8 or R4G4B4A4.
    let full = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR | vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST;
    made_up_device(Some((true, [vk::Format::R8G8_UNORM, vk::Format::R8_UNORM, vk::Format::R4G4B4A4_UNORM_PACK16].into_iter().map(|f| (f, full)).collect())));
    assert_eq!(texture_spec(&words).unwrap_err(), name::TEXTURE_FORMAT_NOT_OFFERED);
    assert_eq!(texture_spec_view(&words, false, store, true).unwrap_err(), name::TEXTURE_FORMAT_NOT_OFFERED);
    made_up_device(None);
    // Must change nothing: 8_8 (the neighbouring two channel id) is the old table's R8G8 with the identity order.
    assert_eq!(texture_spec(&with_format(14)).map(|s| (s.format, s.chan)), Ok((vk::Format::R8G8_UNORM, vkformat::IDENTITY_CHAN)));
}

/// covcb2t: the swap 0 (STD) pairs whose Vulkan format has no T# id of the same bits (`format_table::swapped_color_pair`): 2_10_10_10 SNORM and
/// SINT (A2B10G10R10), 1_5_5_5 UNORM (A1B5G5R5) and 4_4_4_4 UNORM (A4B4G4R4). Everything else at swap 0 is `expected_vulkan`.
fn swap0_added(fmt: u32, ntype: u32) -> Option<vk::Format> {
    match (fmt, ntype) {
        (9, 1) => Some(vk::Format::A2B10G10R10_SNORM_PACK32),
        (9, 5) => Some(vk::Format::A2B10G10R10_SINT_PACK32),
        (17, 0) => Some(vk::Format::A1B5G5R5_UNORM_PACK16_KHR),
        (19, 0) => Some(vk::Format::A4B4G4R4_UNORM_PACK16),
        _ => None,
    }
}

/// The Mesa `ColorFormat` name of a CB FORMAT value and the `SurfaceNumber` name of a NUMBER_TYPE value, as the source writes them.
fn color_layout(fmt: u32) -> Option<&'static str> {
    MESA_COLOR_FORMAT.iter().find(|e| e.0 == fmt).map(|e| e.1)
}

fn number_name(ntype: u32) -> Option<&'static str> {
    MESA_NUMBER_TYPE.iter().find(|e| e.0 == ntype).map(|e| e.1)
}

/// Linux `gc_10_3_0_sh_mask.h` `CB_COLOR0_INFO__FORMAT` (bits 6:2, 0..=31) and `__NUMBER_TYPE` (bits 10:8, 0..=7) with Mesa
/// `ColorFormat` and `SurfaceNumber`: every pair of the two fields (COMP_SWAP standard) gives the Vulkan format its two names say,
/// or is `target_format_unmapped`.
#[test]
fn every_cb_format_number_type_pair_maps_or_is_refused() {
    assert_eq!(MESA_COLOR_FORMAT.len(), 32, "ColorFormat covers the 5-bit field");
    assert_eq!(MESA_NUMBER_TYPE.len(), 8, "SurfaceNumber covers the 3-bit field");
    let (mut mapped, mut refused) = (0, 0);
    for fmt in 0..32u32 {
        for ntype in 0..8u32 {
            let layout = color_layout(fmt).unwrap();
            let num = number_name(ntype).unwrap();
            // COLOR_INVALID, COLOR_RESERVED_n and the layouts that are no width lists give no expectation.
            let want = expected_vulkan(layout, num).or(swap0_added(fmt, ntype));
            let got = cb_format(fmt, ntype, 0);
            assert_eq!(got, want, "CB FORMAT {fmt} ({layout}) NUMBER_TYPE {ntype} ({num})");
            if got.is_some() {
                mapped += 1;
            } else {
                refused += 1;
            }
        }
    }
    // 48 pairs map (8: 5, 16: 5, 8_8: 5, 32: 3, 16_16: 5, 10_11_11: 1, 2_10_10_10: 4, 8_8_8_8: 5, 32_32: 3, 16_16_16_16: 5,
    // 32_32_32_32: 3, 5_6_5: 1, 1_5_5_5: 1, 4_4_4_4: 1, 5_9_9_9: 1); the other 208 are refused.
    assert_eq!((mapped, refused), (48, 208));
    // Values the fields cannot hold are no pair either.
    for (fmt, ntype) in [(32u32, 0u32), (255, 7), (10, 8), (10, 0xff), (u32::MAX, 0)] {
        assert_eq!(cb_format(fmt, ntype, 0), None, "FORMAT {fmt} NUMBER_TYPE {ntype}");
    }
    // Must change nothing: the pairs the saves reach.
    assert_eq!(cb_format(5, 7, 0), Some(vk::Format::R16G16_SFLOAT));
    assert_eq!(cb_format(10, 0, 0), Some(vk::Format::R8G8B8A8_UNORM));
    assert_eq!(cb_format(9, 0, 0), Some(vk::Format::A2B10G10R10_UNORM_PACK32));
    assert_eq!(cb_format(1, 0, 0), Some(vk::Format::R8_UNORM));
}

/// `CB_COLOR0_INFO__COMP_SWAP` (bits 12:11) with Mesa `SurfaceSwap` (SWAP_STD 0, SWAP_ALT 1, SWAP_STD_REV 2, SWAP_ALT_REV 3):
/// swap 0 is the format as it is; swap 1 (ALT) exchanges the red and blue channels of the three formats named below and is a
/// refusal on every other pair; swap 2 and 3 are refusals on every pair. The rule is the table's: the sources named above give
/// the swap values' names; the meaning of ALT as a red-blue exchange is the table's own and is pinned here, not proven by them.
#[test]
fn comp_swap_1_is_bgra_only_on_the_three_formats_and_other_swaps_are_refused() {
    assert_eq!(MESA_SURFACE_SWAP.iter().map(|e| e.1).collect::<Vec<_>>(), ["SWAP_STD", "SWAP_ALT", "SWAP_STD_REV", "SWAP_ALT_REV"]);
    use vk::Format as F;
    // covcb2t: every (FORMAT, NUMBER_TYPE, COMP_SWAP) the table maps beyond the swap 0 pairs, with Mesa `ac_translate_colorswap`'s order
    // (`format_table::swapped_color_pair`).
    let swapped: [(u32, u32, u32, vk::Format); 19] = [
        (10, 0, 1, F::B8G8R8A8_UNORM), (10, 1, 1, F::B8G8R8A8_SNORM), (10, 4, 1, F::B8G8R8A8_UINT), (10, 5, 1, F::B8G8R8A8_SINT), (10, 6, 1, F::B8G8R8A8_SRGB),
        (9, 0, 1, F::A2R10G10B10_UNORM_PACK32), (9, 1, 1, F::A2R10G10B10_SNORM_PACK32), (9, 4, 1, F::A2R10G10B10_UINT_PACK32), (9, 5, 1, F::A2R10G10B10_SINT_PACK32),
        (16, 0, 2, F::R5G6B5_UNORM_PACK16),
        (17, 0, 1, F::A1R5G5B5_UNORM_PACK16),
        (18, 0, 2, F::R5G5B5A1_UNORM_PACK16), (18, 0, 3, F::B5G5R5A1_UNORM_PACK16),
        (19, 0, 1, F::A4R4G4B4_UNORM_PACK16), (19, 0, 2, F::R4G4B4A4_UNORM_PACK16), (19, 0, 3, F::B4G4R4A4_UNORM_PACK16),
        // Must change nothing: the swap 0 forms are the same table.
        (10, 0, 0, F::R8G8B8A8_UNORM), (9, 0, 0, F::A2B10G10R10_UNORM_PACK32), (16, 0, 0, F::B5G6R5_UNORM_PACK16),
    ];
    let (mut alt_mapped, mut alt_refused) = (0, 0);
    for fmt in 0..32u32 {
        for ntype in 0..8u32 {
            let base = cb_format(fmt, ntype, 0);
            for swap in 0..4u32 {
                let got = cb_format(fmt, ntype, swap);
                // The old core's table (a hint only) has no 5_9_9_9 pair; every other pair is the same where the old core maps it.
                if fmt != 24 && swap == 0 && swap0_added(fmt, ntype).is_none() {
                    assert_eq!(got, oracle::cb_format(fmt, ntype, swap), "CB {fmt}/{ntype}/{swap}");
                }
                let want = match swap {
                    0 => base,
                    _ => swapped.iter().find(|e| (e.0, e.1, e.2) == (fmt, ntype, swap)).map(|e| e.3),
                };
                if want.is_none() && got.is_some() {
                    // covcb2t2r: an order no Vulkan format has is the plain format of the same bits with the pixel stage's channels permuted
                    // (`ColorPlan::swz`); the format is the swap 0 one.
                    assert_eq!(got, base, "CB FORMAT {fmt} NUMBER_TYPE {ntype} COMP_SWAP {swap}");
                    assert_ne!(format_table::color_plan(fmt, ntype, swap).unwrap().swz, 0, "CB FORMAT {fmt} NUMBER_TYPE {ntype} COMP_SWAP {swap}");
                } else {
                    assert_eq!(got, want, "CB FORMAT {fmt} NUMBER_TYPE {ntype} COMP_SWAP {swap}");
                }
                if swap == 1 && base.is_some() {
                    if want.is_some() {
                        alt_mapped += 1;
                    } else {
                        alt_refused += 1;
                    }
                }
            }
        }
    }
    // ALT maps 11 of the 48 swap 0 pairs (8_8_8_8 UNORM SNORM UINT SINT SRGB, 2_10_10_10 UNORM SNORM UINT SINT, 1_5_5_5 and 4_4_4_4 UNORM); 37 are refused.
    assert_eq!((alt_mapped, alt_refused), (11, 37));
    assert_eq!(cb_format(10, 0, 1), Some(vk::Format::B8G8R8A8_UNORM));
    assert_eq!(cb_format(10, 6, 1), Some(vk::Format::B8G8R8A8_SRGB));
    assert_eq!(cb_format(9, 0, 1), Some(vk::Format::A2R10G10B10_UNORM_PACK32));
    // The swap field is two bits: a value of the field above 3 is no swap.
    assert_eq!(cb_format(10, 0, 4), None);
    assert_eq!(cb_format(10, 0, u32::MAX), None);

    // Through the store's entry point (`color_target_spec`): every (FORMAT, NUMBER_TYPE, COMP_SWAP) the 12 bits of CB_COLOR0_INFO
    // hold gives the table's format, or `target_format_unmapped`; FORMAT 0 is no target (`target_not_bound`); the sRGB number type
    // on the 8 and 8_8 formats is the table's R8_SRGB and R8G8_SRGB (the same AMD image formats the T# path decodes).
    let mut r = Regs::new();
    let slot = 1u32;
    set(&mut r, 0x28C60 + 0x3C * slot, 0x10bf_9000);
    set(&mut r, 0x28EC0 + 4 * slot, (63 << 14) | 31);
    set(&mut r, 0x28EE0 + 4 * slot, 27 << 14);
    let info = 0x28C70 + 0x3C * slot;
    for fmt in 0..32u32 {
        for ntype in 0..8u32 {
            for swap in 0..4u32 {
                set(&mut r, info, (fmt << 2) | (ntype << 8) | (swap << 11));
                let got = color_target_spec(&r, slot).map(|t| t.format);
                let table = bind_format(fmt, ntype, swap);
                let want = if fmt == 0 {
                    Err(name::TARGET_UNBOUND)
                } else {
                    table.ok_or(name::TARGET_FORMAT)
                };
                assert_eq!(got, want, "color_target_spec FORMAT {fmt} NUMBER_TYPE {ntype} COMP_SWAP {swap}");
            }
        }
    }
}

/// The depth formats Vulkan defines (Vulkan spec, Formats, "Depth/stencil formats": D16_UNORM, X8_D24_UNORM_PACK32, D32_SFLOAT,
/// S8_UINT, D16_UNORM_S8_UINT, D24_UNORM_S8_UINT, D32_SFLOAT_S8_UINT) are the depth or stencil formats; the aspects are the
/// components the name holds (D: depth, S: stencil, others: colour); the BC range is the compressed range. Over every core format
/// raw value 1..=184 by name, and over every format the three tables return.
///
/// `X8_D24_UNORM_PACK32` is a Vulkan depth format that `is_depth` does not list: no path of this store makes it (`vk_format` and
/// `cb_format` return colour formats, `depth_target_spec` returns D16, D32 or D32S8 and refuses the other Z formats), so it is left
/// out of the loop; the engine would name it nowhere.
#[test]
fn the_depth_stencil_and_compressed_predicates_cover_every_vulkan_format_the_table_returns() {
    let depth_only = |n: &str| n.starts_with("D16_UNORM") || n.starts_with("D32_SFLOAT") || n.starts_with("D24_UNORM");
    let stencil = |n: &str| n == "S8_UINT" || n.ends_with("_S8_UINT");
    let mut counted = (0, 0, 0, 0);
    for raw in 1..=184 {
        let f = vk::Format::from_raw(raw);
        let n = format!("{f:?}");
        let (d, s) = (depth_only(&n) || f == vk::Format::X8_D24_UNORM_PACK32, stencil(&n));
        assert_eq!(vkformat::is_depth_stencil(f), d || s, "is_depth {n}");
        assert_eq!(vkformat::has_stencil(f), s, "has_stencil {n}");
        let aspects = match (d, s) {
            (true, true) => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
            (true, false) => vk::ImageAspectFlags::DEPTH,
            (false, true) => vk::ImageAspectFlags::STENCIL,
            (false, false) if format_table::color(f).is_some() => vk::ImageAspectFlags::COLOR,
            (false, false) => vk::ImageAspectFlags::empty(),
        };
        assert_eq!(vkformat::image_aspects(f), aspects, "aspects {n}");
        // The store's own compressed predicate is the BC range (`BC1_RGB_UNORM_BLOCK` 131 to `BC7_SRGB_BLOCK` 146).
        assert_eq!(is_compressed(f), n.starts_with("BC"), "is_compressed {n}");
        counted.0 += (d || s) as u32;
        counted.1 += s as u32;
        counted.2 += (d && !s) as u32;
        counted.3 += is_compressed(f) as u32;
    }
    // Vulkan Formats includes X8_D24 as depth only even though DB Z_24 stays unserved.
    assert_eq!(counted, (7, 4, 3, 16));

    // Every format the T# table and the CB table return is a colour format of one colour aspect and none is compressed except the
    // block formats (T# ids 169..=182).
    let mut seen = 0;
    for id in mapped_t_ids() {
        let f = format_table::base_format(id).unwrap();
        assert!(!vkformat::is_depth_stencil(f) && !vkformat::has_stencil(f), "T# FORMAT {id}");
        assert_eq!(vkformat::image_aspects(f), vk::ImageAspectFlags::COLOR, "T# FORMAT {id}");
        assert_eq!(is_compressed(f), (169..=182).contains(&id), "T# FORMAT {id}");
        seen += 1;
    }
    assert_eq!(seen, 58);
    for fmt in 0..32u32 {
        for ntype in 0..8u32 {
            for swap in 0..4u32 {
                let Some(f) = cb_format(fmt, ntype, swap) else { continue };
                assert!(!vkformat::is_depth_stencil(f) && !vkformat::has_stencil(f) && !is_compressed(f), "CB {fmt}/{ntype}/{swap}");
                assert_eq!(vkformat::image_aspects(f), vk::ImageAspectFlags::COLOR, "CB {fmt}/{ntype}/{swap}");
            }
        }
    }

    // The depth target: DB_Z_INFO FORMAT (bits 1:0, Mesa ZFormat Z_INVALID 0, Z_16 1, Z_24 2, Z_32_FLOAT 3) with DB_STENCIL_INFO
    // FORMAT (bit 0): the format, the stencil flag and the aspects the image is made with agree for the four values of the Z field and
    // both of the stencil field; the combinations the proof does not reach are named refusals.
    for (z, s, want) in [
        (0u32, 0u32, Err(name::TARGET_UNBOUND)),
        (1, 0, Ok((vk::Format::D16_UNORM, false))),
        (2, 0, Ok((vk::Format::X8_D24_UNORM_PACK32, false))),
        (3, 0, Ok((vk::Format::D32_SFLOAT, false))),
        (0, 1, Ok((vk::Format::S8_UINT, true))),
        (1, 1, Ok((vk::Format::D16_UNORM_S8_UINT, true))),
        (2, 1, Ok((vk::Format::D24_UNORM_S8_UINT, true))),
        (3, 1, Ok((vk::Format::D32_SFLOAT_S8_UINT, true))),
    ] {
        let mut r = Regs::new();
        set(&mut r, 0x28040, z);
        set(&mut r, 0x28044, s);
        set(&mut r, 0x28048, 0x10d2_9600);
        set(&mut r, 0x2804C, 0x10d2_9700);
        set(&mut r, 0x2801C, 63 | (31 << 16));
        let got = depth_target_spec(&r).map(|t| (t.format, t.stencil));
        assert_eq!(got, want, "DB_Z_INFO FORMAT {z} DB_STENCIL_INFO FORMAT {s}");
        if let Ok((f, st)) = got {
            assert!(vkformat::is_depth_stencil(f));
            assert_eq!(vkformat::has_stencil(f), st);
            let a = vkformat::image_aspects(f);
            assert_eq!(a.contains(vk::ImageAspectFlags::STENCIL), st);
            assert!(a.contains(vk::ImageAspectFlags::DEPTH) || !st || f == vk::Format::S8_UINT);
        }
    }
}

#[test]
fn reverse_format_facts_keep_every_old_size_and_distinguish_copy_planes() {
    use vk::{Format as F, ImageAspectFlags as A};
    // The old switch has core values plus these two promoted formats. Its
    // D32S8 value is preserved only as a historical retirement estimate.
    for f in (0..=184).map(F::from_raw).chain([F::A4B4G4R4_UNORM_PACK16, F::A1B5G5R5_UNORM_PACK16_KHR]) {
        let old = oracle::texel_bytes(f);
        if old != 0 {
            assert_eq!(format_table::retirement_block(f).unwrap().bytes, old, "{f:?}");
        }
    }
    for (f, depth, stencil) in [
        (F::D16_UNORM, Some(2), None),
        (F::D32_SFLOAT, Some(4), None),
        (F::S8_UINT, None, Some(1)),
        (F::D16_UNORM_S8_UINT, Some(2), Some(1)),
        (F::D32_SFLOAT_S8_UINT, Some(4), Some(1)),
        (F::X8_D24_UNORM_PACK32, Some(4), None),
        (F::D24_UNORM_S8_UINT, Some(4), Some(1)),
    ] {
        assert_eq!(format_table::aspect_bytes(f, A::DEPTH), depth);
        assert_eq!(format_table::aspect_bytes(f, A::STENCIL), stencil);
        assert_eq!(format_table::aspect_bytes(f, A::DEPTH | A::STENCIL), None);
    }
    assert_eq!(format_table::guest_depth_bytes(F::X8_D24_UNORM_PACK32), None);
    let odd = |f| format_table::color(f).unwrap().block.area_bytes(5, 9);
    assert_eq!(odd(F::BC1_RGB_UNORM_BLOCK), Some(48));
    assert_eq!(odd(F::BC7_UNORM_BLOCK), Some(96));
    assert_eq!(odd(F::R8G8B8A8_UNORM), Some(180));
    assert!(format_table::view_compatible(F::BC1_RGB_SRGB_BLOCK, F::BC1_RGB_UNORM_BLOCK));
    assert!(!format_table::view_compatible(F::BC1_RGBA_UNORM_BLOCK, F::BC4_UNORM_BLOCK));
    assert_eq!(format_table::aspects(F::from_raw(i32::MAX)), None);
    assert_eq!(format_table::aspect_bytes(F::UNDEFINED, A::COLOR), None);
    assert_eq!(layout_format(12), None);
    assert_eq!(format_table::buffer_format(72), Some(F::R32G32B32_UINT));
    assert_eq!(format_table::color(F::R32G32B32_UINT).unwrap().block.bytes, 12);
    assert_eq!(texture_spec(&with_format(72)).unwrap_err(), name::TEXTURE_FORMAT);
}

// ---- covcb: CB_COLORn_INFO FORMAT, NUMBER_TYPE and COMP_SWAP, and CB_COLORn_VIEW SLICE_MAX ----

/// Every triple the 12 bits of CB_COLORn_INFO hold (FORMAT 0..31 x NUMBER_TYPE 0..7 x COMP_SWAP 0..3 = 1024), against the rule written from
/// the sources: swap 0 is the Vulkan format the component widths and number type name (`expected_vulkan`, from Mesa `gfx103.json` ColorFormat and
/// SurfaceNumber, with COLOR_5_9_9_9 = 24 of the RDNA2 file), swap 1 (SWAP_ALT) is the red-blue exchange of the three formats the table names, swaps
/// 2 and 3 (the reversed forms) and every format the sources do not define are refused. The SRGB number type of the 8 and 8_8 formats is the
/// R8_SRGB and R8G8_SRGB of the gfx10 image formats 8_SRGB and 8_8_SRGB (128 and 129), and 5_9_9_9 FLOAT is E5B9G9R9_UFLOAT_PACK32 (132).
#[test]
fn covcb_color_triple_every_value() {
    use vk::Format as F;
    // The table beyond the first pass, as a triple list (FORMAT, NUMBER_TYPE, COMP_SWAP) with the Mesa `ac_translate_colorswap` order that
    // makes the Vulkan format's bits the CB's (`format_table::swapped_color_pair`).
    let added: [(u32, u32, u32, vk::Format); 29] = [
        (9, 1, 0, F::A2B10G10R10_SNORM_PACK32), (9, 5, 0, F::A2B10G10R10_SINT_PACK32),
        (17, 0, 0, F::A1B5G5R5_UNORM_PACK16_KHR), (19, 0, 0, F::A4B4G4R4_UNORM_PACK16),
        (10, 0, 1, F::B8G8R8A8_UNORM), (10, 1, 1, F::B8G8R8A8_SNORM), (10, 4, 1, F::B8G8R8A8_UINT), (10, 5, 1, F::B8G8R8A8_SINT), (10, 6, 1, F::B8G8R8A8_SRGB),
        (9, 0, 1, F::A2R10G10B10_UNORM_PACK32), (9, 1, 1, F::A2R10G10B10_SNORM_PACK32), (9, 4, 1, F::A2R10G10B10_UINT_PACK32), (9, 5, 1, F::A2R10G10B10_SINT_PACK32),
        (16, 0, 2, F::R5G6B5_UNORM_PACK16),
        (17, 0, 1, F::A1R5G5B5_UNORM_PACK16),
        (18, 0, 2, F::R5G5B5A1_UNORM_PACK16), (18, 0, 3, F::B5G5R5A1_UNORM_PACK16),
        (19, 0, 1, F::A4R4G4B4_UNORM_PACK16), (19, 0, 2, F::R4G4B4A4_UNORM_PACK16), (19, 0, 3, F::B4G4R4A4_UNORM_PACK16),
        // Must change nothing: swap 0 of the title's formats.
        (10, 0, 0, F::R8G8B8A8_UNORM), (10, 6, 0, F::R8G8B8A8_SRGB), (9, 0, 0, F::A2B10G10R10_UNORM_PACK32),
        (16, 0, 0, F::B5G6R5_UNORM_PACK16), (6, 7, 0, F::B10G11R11_UFLOAT_PACK32), (24, 7, 0, F::E5B9G9R9_UFLOAT_PACK32),
        (1, 0, 0, F::R8_UNORM), (12, 7, 0, F::R16G16B16A16_SFLOAT), (4, 4, 0, F::R32_UINT),
    ];
    let mut mapped = 0;
    for fmt in 0..32u32 {
        for ntype in 0..8u32 {
            let layout = color_layout(fmt).unwrap();
            let base = expected_vulkan(layout, number_name(ntype).unwrap());
            for swap in 0..4u32 {
                let listed = added.iter().find(|a| (a.0, a.1, a.2) == (fmt, ntype, swap)).map(|a| a.3);
                let want = if swap == 0 { base.or(listed) } else { listed };
                // The list agrees with the plain table wherever both name the pair.
                if let (Some(b), Some(l)) = (base, listed.filter(|_| swap == 0)) {
                    assert_eq!(b, l);
                }
                let got = cb_format(fmt, ntype, swap);
                if want.is_none() && got.is_some() {
                    // covcb2t2r: the plain format of the same bits with a channel permutation (`ColorPlan::swz`).
                    assert_eq!(got, base, "FORMAT {fmt} ({layout}) NUMBER_TYPE {ntype} COMP_SWAP {swap}");
                    assert_ne!(format_table::color_plan(fmt, ntype, swap).unwrap().swz, 0, "FORMAT {fmt} NUMBER_TYPE {ntype} COMP_SWAP {swap}");
                } else {
                    assert_eq!(got, want, "FORMAT {fmt} ({layout}) NUMBER_TYPE {ntype} COMP_SWAP {swap}");
                }
                mapped += want.is_some() as u32;
            }
        }
    }
    // 48 pairs at swap 0 (the 44 of the first pass and four with no T# id) and 16 swapped forms (counted by the list).
    assert_eq!(mapped, 48 + added.iter().filter(|a| a.2 != 0).count() as u32);
    // The forms the work added, and the neighbours that stay refused by name.
    assert_eq!(cb_format(1, 6, 0), Some(vk::Format::R8_SRGB));
    assert_eq!(cb_format(3, 6, 0), Some(vk::Format::R8G8_SRGB));
    assert_eq!(cb_format(24, 7, 0), Some(vk::Format::E5B9G9R9_UFLOAT_PACK32));
    for (fmt, ntype, swap) in [(24u32, 0u32, 0u32), (24, 1, 0), (24, 4, 0), (24, 5, 0), (24, 6, 0), (23, 7, 0), (25, 7, 0), (7, 7, 0), (8, 0, 0), (20, 0, 0), (21, 0, 0), (22, 7, 0), (1, 2, 0), (1, 3, 0), (3, 2, 0), (3, 3, 0),
        // The orders no Vulkan format has (named): 10_10_10_2 (the 2 bit field low) in every order, the other orders of 1_5_5_5, 5_5_5_1 and 5_6_5,
        // 8_8_8_8 STD_REV and ALT_REV, the 1 and 2 channel ALT forms, and the 16 bit packed formats other than UNORM.
        (17, 0, 2), (17, 0, 3), (18, 0, 0), (18, 0, 1), (16, 0, 1), (16, 0, 3), (1, 0, 1), (1, 0, 2),
        (8, 0, 0), (8, 0, 1), (8, 0, 2), (8, 0, 3), (19, 1, 0), (19, 4, 0), (17, 4, 0), (16, 4, 2), (9, 0, 2), (9, 0, 3)] {
        assert_eq!(cb_format(fmt, ntype, swap), None, "FORMAT {fmt} NUMBER_TYPE {ntype} COMP_SWAP {swap}");
    }
    // A made-up device report: the Vulkan 1.3 and maintenance5 formats are taken only where the device reports them (the same code everywhere).
    for (m5, f4444) in [(false, false), (true, false), (false, true), (true, true)] {
        format_table::made_up_color_device(m5, f4444);
        for (fmt, ntype, swap, format) in added {
            let needs_m5 = matches!(format, F::A1B5G5R5_UNORM_PACK16_KHR);
            let needs_4444 = matches!(format, F::A4B4G4R4_UNORM_PACK16 | F::A4R4G4B4_UNORM_PACK16);
            let want = ((!needs_m5 || m5) && (!needs_4444 || f4444)).then_some(format);
            assert_eq!(cb_format(fmt, ntype, swap), want, "FORMAT {fmt} NUMBER_TYPE {ntype} COMP_SWAP {swap} maintenance5 {m5} 4444 {f4444}");
        }
    }
    format_table::made_up_color_device(true, true);
    // Through the store's entry point (the register word), every triple is the table's format or `target_format_unmapped`; FORMAT 0 is no target.
    let mut r = Regs::new();
    set(&mut r, 0x28C60, 0x10bf_9000);
    set(&mut r, 0x28EC0, (63 << 14) | 31);
    set(&mut r, 0x28EE0, 27 << 14);
    for fmt in 0..32u32 {
        for ntype in 0..8u32 {
            for swap in 0..4u32 {
                set(&mut r, 0x28C70, (fmt << 2) | (ntype << 8) | (swap << 11));
                let want = if fmt == 0 { Err(name::TARGET_UNBOUND) } else { bind_format(fmt, ntype, swap).ok_or(name::TARGET_FORMAT) };
                assert_eq!(color_target_spec(&r, 0).map(|t| t.format), want, "FORMAT {fmt} NUMBER_TYPE {ntype} COMP_SWAP {swap}");
            }
        }
    }
    // Must change nothing: the pairs the saves reach.
    for (fmt, ntype, want) in [(1, 0, vk::Format::R8_UNORM), (2, 0, vk::Format::R16_UNORM), (3, 0, vk::Format::R8G8_UNORM), (5, 7, vk::Format::R16G16_SFLOAT),
        (9, 0, vk::Format::A2B10G10R10_UNORM_PACK32), (10, 0, vk::Format::R8G8B8A8_UNORM), (10, 6, vk::Format::R8G8B8A8_SRGB), (12, 7, vk::Format::R16G16B16A16_SFLOAT),
        (6, 7, vk::Format::B10G11R11_UFLOAT_PACK32), (4, 4, vk::Format::R32_UINT)] {
        assert_eq!(cb_format(fmt, ntype, 0), Some(want));
    }
}

/// A colour target of a format the device does not list as COLOR_ATTACHMENT stops by name: the usage the spec was made with (`usage_by_features`)
/// leaves the bit out and `color_target_usage_offered` refuses it, for the formats the work admitted (R8_SRGB, R8G8_SRGB, E5B9G9R9_UFLOAT_PACK32)
/// and for the ones always there, with made-up device reports (the same code on every device); a texture or depth image never needs the bit, and a
/// device that offers it admits the target.
#[test]
fn covcb_a_colour_target_needs_the_formats_attachment_feature() {
    use vk::FormatFeatureFlags as Ft;
    let sampled = Ft::SAMPLED_IMAGE | Ft::TRANSFER_SRC | Ft::TRANSFER_DST;
    for format in [vk::Format::R8_SRGB, vk::Format::R8G8_SRGB, vk::Format::E5B9G9R9_UFLOAT_PACK32, vk::Format::R8G8B8A8_UNORM, vk::Format::R16G16B16A16_SFLOAT] {
        for (features, offered) in [(sampled, false), (sampled | Ft::COLOR_ATTACHMENT, true), (sampled | Ft::COLOR_ATTACHMENT | Ft::COLOR_ATTACHMENT_BLEND | Ft::STORAGE_IMAGE, true)] {
            let usage = crate::gpu::native_frame::images::createinfo::usage_by_features(features, format, false);
            assert_eq!(usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT), offered, "{format:?} {features:?}");
            assert_eq!(create::color_target_usage_offered(Made::Color, false, usage), offered, "{format:?} {features:?}");
            // A texture is made with or without the bit. A volume made as a colour target is asked for it like any colour target since covcb2t2r2a
            // (19ccee6f6: a volume colour target is a TYPE_3D image rendered through 2D array views, `Request::target`): the volume flag changes nothing.
            assert!(create::color_target_usage_offered(Made::Texture, false, usage));
            assert!(create::color_target_usage_offered(Made::Texture, true, usage));
            assert_eq!(create::color_target_usage_offered(Made::Color, true, usage), offered, "{format:?} {features:?} volume");
        }
    }
    // A depth image is made for DEPTH_STENCIL_ATTACHMENT, not this usage.
    let depth = crate::gpu::native_frame::images::createinfo::usage_by_features(sampled, vk::Format::D32_SFLOAT, false);
    assert!(create::color_target_usage_offered(Made::Depth, false, depth));
}

/// CB_COLORn_VIEW.SLICE_MAX (bits 25:13) is 13 bits wide, 0 to 8191. The decode takes every value as the slot's layers (`color_view_slices`);
/// the layer count a device cannot hold is the device's limit (`VkPhysicalDeviceLimits::maxImageArrayLayers`), decided where the image is asked
/// for, here with made-up device reports of 2048 and of 8192 layers.
#[test]
fn covcb_slice_max_every_width() {
    use crate::gpu::offer::{Offer, Report};
    for (slice_max, start) in [(0u32, 0u32), (1, 0), (24, 3), (2046, 0), (2047, 0), (2048, 0), (2049, 1), (4095, 0), (8190, 0), (8191, 0), (8191, 8191)] {
        let view = (slice_max << 13) | start;
        assert_eq!(color_view_slices(view), (start, slice_max), "SLICE_MAX {slice_max}");
        // The bits above the field (31:30) are no slice, and the mip bits (29:26) sit above it.
        assert_eq!(color_view_slices(view | (3 << 30)), (start, slice_max));
        assert_eq!(color_view_slices(view | (0xF << 26)), (start, slice_max));
    }
    for limit in [2048u32, 8192] {
        let mut report = Report::everything();
        report.limits.max_image_array_layers = limit;
        let offer = Offer::from_report(report);
        for slice_max in [0u32, 1, 2046, 2047, 2048, 4095, 8190, 8191] {
            let layers = slice_max + 1;
            let req = crate::gpu::native_frame::images::createinfo::Request { format: vk::Format::R8G8B8A8_UNORM, volume: false, cube: false, width: 64, height: 64, depth: 1, levels: 1, layers, target: false };
            assert_eq!(req.extent_fits(&offer, false), layers <= limit, "SLICE_MAX {slice_max} against {limit} layers");
        }
    }
    // The decode of a written slot with each width: the slices the slot names, no refusal of its own (a slot whose SLICE_MAX is below SLICE_START is
    // the one named refusal of the view).
    let mut r = Regs::new();
    set(&mut r, 0x28C60, 0x10bf_9000);
    set(&mut r, 0x28C70, (10 << 2) | (0 << 8));
    set(&mut r, 0x28EC0, (63 << 14) | 31);
    set(&mut r, 0x28EE0, 27 << 14);
    for (slice_max, start, ok) in [(0u32, 0u32, true), (2047, 0, true), (2048, 0, true), (8191, 0, true), (8191, 8191, true), (2048, 2049, false), (5, 6, false)] {
        set(&mut r, 0x28C6C, (slice_max << 13) | start);
        let spec = color_target_spec(&r, 0);
        assert_eq!(spec.is_ok(), ok, "SLICE_MAX {slice_max} SLICE_START {start}: {spec:?}");
        if let Ok(t) = spec {
            assert_eq!((t.slice, t.slice_count), (start, slice_max - start + 1));
        }
    }
}
