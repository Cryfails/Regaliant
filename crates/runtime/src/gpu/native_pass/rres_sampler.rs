//! The native sampler store of the owned pass close (R-RES): a pure S# decode, a frozen map of the engine's own
//! `VkSampler`s, and the refusal names. Nothing here calls the old core (`Images::sampler`, `sampler_try`).
//!
//! native: not yet checked (every item of this file).
//!
//! What the game does comes from the game's own words: the 4 S# dwords and the compare flag of the recipe row. How is
//! the engine's own Vulkan objects. The sampler is built from those words alone. It takes none of the three inputs the
//! old core adds (`sampler_key_extra`: PC anisotropy and upscale bias; `DS_CMP_ALWAYS`). Every S# bit the decode does
//! not read must be zero, and every value it cannot map exactly refuses by name. No silent fallback, no clamp, no
//! loosen switch.
//!
//! Compile once. `SamplerStore::build` makes every sampler it will ever hand out, from a key list, and the map is then
//! frozen: `get` takes no lock, allocates nothing and creates nothing. A key that is not in the map refuses
//! `rres_sampler_unlisted` and is counted, so the pass falls back to the old core and the draw is still drawn.
//!
//! CREATION TIMING SEAM (owner's choice, not decided here). The draft names two ways to fill the key list for words
//! that are not `Src::Const` in the recipe: (a) a sampler list file built offline from boots, or (b) creation on a
//! worker off the frame path, used from the next pass. This file has only the seam: `const_keys` lists what the
//! recipes' own constants give, `SamplerStore::build` builds a frozen map from any key list (so a file or a worker
//! batch both feed it), `install`/`installed` hold the one process-wide map. Nothing calls them yet: no startup call,
//! no worker, no list file, no device teardown (`handles` lists what to destroy). Off is zero work.

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use ash::vk;

use super::direct::plan::{Kind, LoweredResource, Src};

/// Address mode with no exact Vulkan sampler mode: half-border modes 4 and 5, mirror-once with border (7), or
/// mirror-once without the device feature.
pub(in crate::gpu::native_pass) const ADDR_MODE: &str = "rres_sampler_addr_mode";
/// Border colour type 3 (the border colour table): no table is read.
pub(in crate::gpu::native_pass) const BORDER_TABLE: &str = "rres_sampler_border_table";
/// A nonzero S# bit that the decode does not map, or a value it cannot map exactly. The row names the field.
pub(in crate::gpu::native_pass) const BITS_UNMAPPED: &str = "rres_sampler_bits_unmapped";
/// The words are valid, and the frozen map holds no sampler for them.
pub(in crate::gpu::native_pass) const UNLISTED: &str = "rres_sampler_unlisted";
/// The startup list holds more distinct samplers than the cap.
pub(in crate::gpu::native_pass) const CAP: &str = "rres_sampler_cap";

/// One named refusal, with the field the row prints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct SamplerRefusal {
    pub name: &'static str,
    pub field: &'static str,
}

fn refuse<T>(name: &'static str, field: &'static str) -> Result<T, SamplerRefusal> {
    Err(SamplerRefusal { name, field })
}

/// What the device decides about a sampler. The decode takes them so it stays pure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::gpu::native_pass) struct SamplerCaps {
    /// `samplerMirrorClampToEdge` is enabled (`vk::mirror_clamp`).
    pub mirror_once: bool,
    /// `maxSamplerLodBias`.
    pub max_lod_bias: f32,
    /// `maxSamplerAnisotropy`.
    pub max_anisotropy: f32,
}

/// Address mode, from the S# clamp field. 0 wrap, 1 mirror, 2 clamp to the last texel, 3 mirror once to the last
/// texel, 6 clamp to border. Modes 4, 5 and 7 have no exact Vulkan mode and refuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::gpu::native_pass) enum Addr {
    Repeat,
    Mirror,
    ClampEdge,
    MirrorOnce,
    ClampBorder,
}

/// Mip filter, from s2[26:28): 0 none, 1 point, 2 linear. 3 refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::gpu::native_pass) enum Mip {
    None,
    Point,
    Linear,
}

/// Border colour type, from s3[30:32): 0 transparent black, 1 opaque black, 2 opaque white. 3 refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::gpu::native_pass) enum Border {
    TransparentBlack,
    OpaqueBlack,
    OpaqueWhite,
}

/// The decoded S#: only the game's words, in whole units (lod values in 1/256).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(in crate::gpu::native_pass) struct SamplerSpec {
    pub addr: [Addr; 3],
    pub mag_linear: bool,
    pub min_linear: bool,
    pub mip: Mip,
    /// log2 of the anisotropy ratio from the words (0: off). Set only when the min filter is an aniso filter.
    pub aniso_log2: u8,
    pub lod_bias: i32,
    pub min_lod: u32,
    pub max_lod: u32,
    pub border: Border,
    /// The recipe row's flag: a depth-compare sample.
    pub compare: bool,
    /// The S# compare function (0 never .. 7 always). Applies only when `compare`.
    pub compare_func: u8,
}

/// Fields the decode does not read. Any nonzero bit refuses `rres_sampler_bits_unmapped` with the field's name. The
/// names are the register's field names from the gfx10 docs (INFERRED); the masks are what matters.
const UNMAPPED: [&[(u32, &str)]; 4] = [
    &[
        (1 << 15, "force_unnormalized"),
        (0x7 << 16, "aniso_threshold"),
        (1 << 19, "mc_coord_trunc"),
        (1 << 20, "force_degamma"),
        (0x3f << 21, "aniso_bias"),
        (1 << 27, "trunc_coord"),
        (1 << 28, "disable_cube_wrap"),
        (0x3 << 29, "filter_mode"),
        (1 << 31, "s0_bit31"),
    ],
    &[(0xff << 24, "perf_mip_z")],
    &[
        (0x3f << 14, "lod_bias_sec"),
        (0x3 << 24, "z_filter"),
        (1 << 28, "mip_point_preclamp"),
        (1 << 29, "blend_zero_prt"),
        (1 << 30, "filter_prec_fix"),
        (1 << 31, "aniso_override"),
    ],
    &[(0xfff, "border_color_ptr"), (0x3_ffff << 12, "s3_reserved")],
];

/// One nonzero field the decode does not read: the word it is in, the register field name, and the field's own bits
/// (the word masked to the field, not shifted).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct UnreadField {
    pub word: usize,
    pub name: &'static str,
    pub bits: u32,
}

/// Names every nonzero field of a 4-word S# that the decode does not read, in word order then field order. Pure: it
/// reads only the game's words. `decode` refuses on the first of these; this lists all of them, so a capture of real
/// S# words says which fields to decode next.
///
/// native: not yet checked.
pub(in crate::gpu::native_pass) fn unread_fields(s: [u32; 4]) -> Vec<UnreadField> {
    let mut out = Vec::new();
    for (word, (value, table)) in s.iter().zip(UNMAPPED.iter()).enumerate() {
        for &(mask, name) in *table {
            if value & mask != 0 {
                out.push(UnreadField { word, name, bits: value & mask });
            }
        }
    }
    out
}

fn field(v: u32, lo: u32, n: u32) -> u32 {
    (v >> lo) & ((1 << n) - 1)
}

/// The pure S# decode: the 4 words, the recipe's compare flag and the device's three limits in; a spec or a named
/// refusal out. Checks run in this order: unmapped bits (word order), address modes (u, v, w), border type, mip filter,
/// anisotropy, lod bias, lod range.
///
/// native: not yet checked.
pub(in crate::gpu::native_pass) fn decode(s: [u32; 4], compare: bool, caps: SamplerCaps) -> Result<SamplerSpec, SamplerRefusal> {
    for (word, table) in s.iter().zip(UNMAPPED.iter()) {
        for &(mask, name) in *table {
            if word & mask != 0 {
                return refuse(BITS_UNMAPPED, name);
            }
        }
    }
    let addr = |lo: u32, axis: &'static str| -> Result<Addr, SamplerRefusal> {
        match field(s[0], lo, 3) {
            0 => Ok(Addr::Repeat),
            1 => Ok(Addr::Mirror),
            2 => Ok(Addr::ClampEdge),
            3 if caps.mirror_once => Ok(Addr::MirrorOnce),
            6 => Ok(Addr::ClampBorder),
            _ => refuse(ADDR_MODE, axis),
        }
    };
    let addr = [addr(0, "clamp_x")?, addr(3, "clamp_y")?, addr(6, "clamp_z")?];
    let border = match field(s[3], 30, 2) {
        0 => Border::TransparentBlack,
        1 => Border::OpaqueBlack,
        2 => Border::OpaqueWhite,
        _ => return refuse(BORDER_TABLE, "border_color_type"),
    };
    let mip = match field(s[2], 26, 2) {
        0 => Mip::None,
        1 => Mip::Point,
        2 => Mip::Linear,
        _ => return refuse(BITS_UNMAPPED, "mip_filter"),
    };
    let (mag, min) = (field(s[2], 20, 2), field(s[2], 22, 2));
    let ratio = field(s[0], 9, 3);
    if ratio > 4 {
        return refuse(BITS_UNMAPPED, "max_aniso_ratio");
    }
    // The ratio applies only with an aniso min filter (2 aniso point, 3 aniso bilinear), as the hardware field says.
    let aniso_log2 = if ratio > 0 && min >= 2 { ratio as u8 } else { 0 };
    if aniso_log2 > 0 && (1u32 << aniso_log2) as f32 > caps.max_anisotropy {
        return refuse(BITS_UNMAPPED, "max_aniso_ratio");
    }
    let lod_bias = ((field(s[2], 0, 14) << 18) as i32) >> 18;
    if (lod_bias as f32 / 256.0).abs() > caps.max_lod_bias {
        return refuse(BITS_UNMAPPED, "lod_bias");
    }
    let (min_lod, max_lod) = (field(s[1], 0, 12), field(s[1], 12, 12));
    if mip != Mip::None && max_lod < min_lod {
        return refuse(BITS_UNMAPPED, "max_lod_below_min");
    }
    Ok(SamplerSpec {
        addr, mag_linear: mag & 1 != 0, min_linear: min & 1 != 0, mip, aniso_log2, lod_bias, min_lod, max_lod, border,
        compare, compare_func: field(s[0], 12, 3) as u8,
    })
}

/// The Vulkan create info of a spec. A function of the spec alone: no PC anisotropy, no upscale bias, no compare
/// override. Mip filter none keeps the Vulkan `max_lod = min_lod + 0.25` recipe (the PC way, INFERRED).
///
/// native: not yet checked.
pub(in crate::gpu::native_pass) fn create_info(spec: &SamplerSpec) -> vk::SamplerCreateInfo<'static> {
    let mode = |a: Addr| match a {
        Addr::Repeat => vk::SamplerAddressMode::REPEAT,
        Addr::Mirror => vk::SamplerAddressMode::MIRRORED_REPEAT,
        Addr::ClampEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
        Addr::MirrorOnce => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
        Addr::ClampBorder => vk::SamplerAddressMode::CLAMP_TO_BORDER,
    };
    let filter = |linear: bool| if linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
    let min_lod = spec.min_lod as f32 / 256.0;
    let max_lod = if spec.mip == Mip::None { min_lod + 0.25 } else { spec.max_lod as f32 / 256.0 };
    vk::SamplerCreateInfo::default()
        .mag_filter(filter(spec.mag_linear))
        .min_filter(filter(spec.min_linear))
        .mipmap_mode(if spec.mip == Mip::Linear { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST })
        .address_mode_u(mode(spec.addr[0]))
        .address_mode_v(mode(spec.addr[1]))
        .address_mode_w(mode(spec.addr[2]))
        .mip_lod_bias(spec.lod_bias as f32 / 256.0)
        .anisotropy_enable(spec.aniso_log2 > 0)
        .max_anisotropy(f32::from(1u16 << spec.aniso_log2))
        .compare_enable(spec.compare)
        .compare_op(match spec.compare_func {
            1 => vk::CompareOp::LESS,
            2 => vk::CompareOp::EQUAL,
            3 => vk::CompareOp::LESS_OR_EQUAL,
            4 => vk::CompareOp::GREATER,
            5 => vk::CompareOp::NOT_EQUAL,
            6 => vk::CompareOp::GREATER_OR_EQUAL,
            7 => vk::CompareOp::ALWAYS,
            _ => vk::CompareOp::NEVER,
        })
        .min_lod(min_lod)
        .max_lod(max_lod)
        .border_color(match spec.border {
            Border::TransparentBlack => vk::BorderColor::FLOAT_TRANSPARENT_BLACK,
            Border::OpaqueBlack => vk::BorderColor::FLOAT_OPAQUE_BLACK,
            Border::OpaqueWhite => vk::BorderColor::FLOAT_OPAQUE_WHITE,
        })
        .unnormalized_coordinates(false)
}

/// The exact key of one engine sampler: the game's 4 words and the recipe's compare flag. Nothing else.
pub(in crate::gpu::native_pass) type SamplerKey = ([u32; 4], bool);

/// The keys the recipes' own constants give: a Sampler resource whose 4 words are all `Src::Const`. `load_sourced`
/// counts the sampler resources that have any other source (`User`, `Load`, ...): those are the owner's choice (list
/// file or worker), and the row prints their count.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct ConstKeys {
    pub keys: Vec<SamplerKey>,
    pub load_sourced: usize,
}

/// Collects the constant sampler keys of some resources, sorted and without repeats.
///
/// native: not yet checked.
pub(in crate::gpu::native_pass) fn const_keys<'a>(resources: impl IntoIterator<Item = &'a LoweredResource>) -> ConstKeys {
    let mut set = BTreeSet::new();
    let mut load_sourced = 0;
    for resource in resources {
        let Kind::Sampler { compare } = resource.kind else { continue };
        let words = match &*resource.words {
            [Src::Const(a), Src::Const(b), Src::Const(c), Src::Const(d)] => Some([*a, *b, *c, *d]),
            _ => None,
        };
        match words {
            Some(words) => { set.insert((words, compare)); }
            None => load_sourced += 1,
        }
    }
    ConstKeys { keys: set.into_iter().collect(), load_sourced }
}

/// What `build` did: the keys it made, and each key it did not make with the name and the field.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct BuildReport {
    pub created: usize,
    pub refused: Vec<(SamplerKey, SamplerRefusal)>,
    /// A key the decode accepted and the device refused to create. It stays out of the map, so it later counts as
    /// `rres_sampler_unlisted`.
    pub create_failed: Vec<(SamplerKey, String)>,
}

/// The frozen map. Built once; `get` never changes it, and takes no lock.
///
/// native: not yet checked.
pub(in crate::gpu::native_pass) struct SamplerStore {
    map: HashMap<SamplerKey, vk::Sampler>,
    caps: SamplerCaps,
    /// Refusals counted by `get`: addr mode, border table, bits unmapped, unlisted.
    counts: [AtomicU64; 4],
}

impl SamplerStore {
    /// Builds the frozen map. The keys are the game's own words (`const_keys`, a list file, or a worker's batch).
    /// Decode refusals leave a key out and are listed in the report. When the distinct keys the decode accepts are
    /// more than `cap`, nothing is created and the build refuses `rres_sampler_cap`. `create` makes one sampler: the
    /// device in production (`device_create`), a recorder in a test.
    pub(in crate::gpu::native_pass) fn build(
        keys: impl IntoIterator<Item = SamplerKey>, caps: SamplerCaps, cap: usize,
        create: &mut dyn FnMut(&vk::SamplerCreateInfo<'_>) -> Result<vk::Sampler, String>,
    ) -> Result<(Self, BuildReport), SamplerRefusal> {
        let mut report = BuildReport::default();
        let mut accepted = BTreeMap::new();
        for key in keys {
            match decode(key.0, key.1, caps) {
                Ok(spec) => { accepted.insert(key, spec); }
                Err(refusal) => if !report.refused.iter().any(|(k, _)| *k == key) { report.refused.push((key, refusal)); },
            }
        }
        if accepted.len() > cap {
            return refuse(CAP, "startup_list");
        }
        let mut map = HashMap::with_capacity(accepted.len());
        for (key, spec) in accepted {
            match create(&create_info(&spec)) {
                Ok(sampler) => { map.insert(key, sampler); report.created += 1; }
                Err(error) => report.create_failed.push((key, error)),
            }
        }
        Ok((Self { map, caps, counts: Default::default() }, report))
    }

    /// The sampler for the game's words. Decode refusals keep their own names; a valid key that is not in the map
    /// refuses `rres_sampler_unlisted`. Every refusal is counted. Nothing is created, locked or allocated.
    pub(in crate::gpu::native_pass) fn get(&self, words: [u32; 4], compare: bool) -> Result<vk::Sampler, SamplerRefusal> {
        let refusal = match decode(words, compare, self.caps) {
            Err(refusal) => refusal,
            Ok(_) => match self.map.get(&(words, compare)) {
                Some(&sampler) => return Ok(sampler),
                None => SamplerRefusal { name: UNLISTED, field: "words" },
            },
        };
        self.counts[Self::slot(refusal.name)].fetch_add(1, Relaxed);
        Err(refusal)
    }

    fn slot(name: &str) -> usize {
        match name {
            ADDR_MODE => 0,
            BORDER_TABLE => 1,
            BITS_UNMAPPED => 2,
            _ => 3,
        }
    }

    /// The count of refusals `get` gave, by name.
    pub(in crate::gpu::native_pass) fn refused(&self) -> [(&'static str, u64); 4] {
        [ADDR_MODE, BORDER_TABLE, BITS_UNMAPPED, UNLISTED].map(|name| (name, self.counts[Self::slot(name)].load(Relaxed)))
    }

    pub(in crate::gpu::native_pass) fn len(&self) -> usize { self.map.len() }

    /// Every sampler the map holds, for the device teardown to destroy (the seam leaves the call to its caller).
    pub(in crate::gpu::native_pass) fn handles(&self) -> impl Iterator<Item = vk::Sampler> + '_ { self.map.values().copied() }
}

/// The device's three limits, for `decode` (None: no device yet).
///
/// native: not yet checked.
pub(in crate::gpu::native_pass) fn device_caps() -> Option<SamplerCaps> {
    let ctx = crate::gpu::vk::try_ctx()?;
    Some(SamplerCaps {
        mirror_once: crate::gpu::vk::mirror_clamp(),
        max_lod_bias: ctx.limits.max_sampler_lod_bias,
        max_anisotropy: ctx.limits.max_sampler_anisotropy,
    })
}

/// The device's `maxSamplerAllocationCount`, the bound a startup cap stays below (the caller picks the cap).
pub(in crate::gpu::native_pass) fn device_allocation_limit() -> Option<u32> {
    Some(crate::gpu::vk::try_ctx()?.limits.max_sampler_allocation_count)
}

/// Creates one sampler on the engine's device. The production `create` of `SamplerStore::build`.
///
/// native: not yet checked.
pub(in crate::gpu::native_pass) fn device_create(ci: &vk::SamplerCreateInfo<'_>) -> Result<vk::Sampler, String> {
    let ctx = crate::gpu::vk::try_ctx().ok_or_else(|| "no device".to_string())?;
    unsafe { ctx.device.create_sampler(ci, None) }.map_err(|e| format!("sampler: {e}"))
}

static INSTALLED: OnceLock<SamplerStore> = OnceLock::new();

/// Installs the process-wide frozen map, once. A second call gives the store back. The seam: no caller yet.
pub(in crate::gpu::native_pass) fn install(store: SamplerStore) -> Result<(), SamplerStore> {
    INSTALLED.set(store)
}

/// The installed map, if any.
pub(in crate::gpu::native_pass) fn installed() -> Option<&'static SamplerStore> {
    INSTALLED.get()
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk::Handle;

    const CAPS: SamplerCaps = SamplerCaps { mirror_once: true, max_lod_bias: 15.0, max_anisotropy: 16.0 };

    /// A plain trilinear wrap sampler: bilinear mag and min, linear mips, lod 0..16.
    fn plain() -> [u32; 4] { [0, 2048 << 12, (2 << 26) | (1 << 22) | (1 << 20), 0] }

    fn refusal<T: std::fmt::Debug>(r: Result<T, SamplerRefusal>) -> (&'static str, &'static str) {
        match r { Err(e) => (e.name, e.field), Ok(v) => panic!("accepted {v:?}") }
    }

    fn with(s: [u32; 4], word: usize, value: u32) -> [u32; 4] {
        let mut s = s;
        s[word] = value;
        s
    }

    #[test]
    fn rres_sampler_decode_reads_the_games_words_only() {
        // Clamp u, mirror v, wrap w; aniso 8 (3), compare func 3; max lod 5.0, min lod 0.5; bias -1.5; border opaque white.
        let s0 = 2 | (1 << 3) | (3 << 9) | (3 << 12);
        let s1 = 128 | ((5 * 256) << 12);
        let s2 = ((-384i32 as u32) & 0x3fff) | (3 << 20) | (3 << 22) | (2 << 26);
        let s3 = 2 << 30;
        let spec = decode([s0, s1, s2, s3], true, CAPS).unwrap();
        assert_eq!(spec.addr, [Addr::ClampEdge, Addr::Mirror, Addr::Repeat]);
        assert_eq!((spec.mag_linear, spec.min_linear, spec.mip), (true, true, Mip::Linear));
        assert_eq!((spec.aniso_log2, spec.lod_bias, spec.min_lod, spec.max_lod), (3, -384, 128, 1280));
        assert_eq!((spec.border, spec.compare, spec.compare_func), (Border::OpaqueWhite, true, 3));
        let ci = create_info(&spec);
        assert_eq!(ci.address_mode_u, vk::SamplerAddressMode::CLAMP_TO_EDGE);
        assert_eq!(ci.address_mode_v, vk::SamplerAddressMode::MIRRORED_REPEAT);
        assert_eq!(ci.mip_lod_bias, -1.5);
        assert_eq!((ci.min_lod, ci.max_lod), (0.5, 5.0));
        assert_eq!(ci.border_color, vk::BorderColor::FLOAT_OPAQUE_WHITE);
        assert_eq!((ci.compare_enable, ci.compare_op), (vk::TRUE, vk::CompareOp::LESS_OR_EQUAL));
        assert_eq!((ci.anisotropy_enable, ci.max_anisotropy), (vk::TRUE, 8.0));
    }

    /// The old core adds PC anisotropy, an upscale bias and a compare override. The native sampler never does: a
    /// trilinear non-aniso sampler stays that, whatever those switches would say.
    #[test]
    fn rres_sampler_takes_no_pc_anisotropy_bias_or_compare_override() {
        let spec = decode(plain(), false, CAPS).unwrap();
        let ci = create_info(&spec);
        assert_eq!((ci.anisotropy_enable, ci.max_anisotropy), (vk::FALSE, 1.0));
        assert_eq!(ci.mip_lod_bias, 0.0);
        assert_eq!(ci.compare_enable, vk::FALSE);
        // A compare sampler with func 0 stays NEVER: no DS_CMP_ALWAYS.
        let compared = create_info(&decode(plain(), true, CAPS).unwrap());
        assert_eq!((compared.compare_enable, compared.compare_op), (vk::TRUE, vk::CompareOp::NEVER));
        // The set of keys has no extra field: the same words and flag are the same key.
        let mut seen = 0;
        let (store, _) = SamplerStore::build([(plain(), false)], CAPS, 8, &mut |_| { seen += 1; Ok(vk::Sampler::from_raw(seen)) }).unwrap();
        assert_eq!(store.get(plain(), false).unwrap(), vk::Sampler::from_raw(1));
    }

    #[test]
    fn rres_sampler_aniso_ratio_applies_only_with_an_aniso_min_filter() {
        let words = [3 << 9, 0, (1 << 22) | (1 << 20), 0];
        assert_eq!(decode(words, false, CAPS).unwrap().aniso_log2, 0);
        assert_eq!(decode(with(words, 2, (3 << 22) | (1 << 20)), false, CAPS).unwrap().aniso_log2, 3);
    }

    #[test]
    fn rres_sampler_mip_none_keeps_the_vulkan_quarter_lod_recipe() {
        let spec = decode([0, 256 | (9 << 12), 0, 0], false, CAPS).unwrap();
        let ci = create_info(&spec);
        assert_eq!((ci.min_lod, ci.max_lod), (1.0, 1.25));
        assert_eq!(ci.mipmap_mode, vk::SamplerMipmapMode::NEAREST);
    }

    #[test]
    fn rres_sampler_addr_mode_refuses_by_name() {
        for mode in [4u32, 5, 7] {
            for lo in [0, 3, 6] {
                assert_eq!(refusal(decode(with(plain(), 0, mode << lo), false, CAPS)).0, ADDR_MODE, "mode {mode} at {lo}");
            }
        }
        // Mirror once without the device feature: refused, not turned into mirrored repeat.
        let no_feature = SamplerCaps { mirror_once: false, ..CAPS };
        assert_eq!(refusal(decode(with(plain(), 0, 3), false, no_feature)), (ADDR_MODE, "clamp_x"));
        assert_eq!(decode(with(plain(), 0, 3 << 6), false, CAPS).unwrap().addr[2], Addr::MirrorOnce);
        assert_eq!(decode(with(plain(), 0, 6 | (6 << 3) | (6 << 6)), false, CAPS).unwrap().addr, [Addr::ClampBorder; 3]);
    }

    #[test]
    fn rres_sampler_border_table_refuses_by_name() {
        assert_eq!(refusal(decode(with(plain(), 3, 3 << 30), false, CAPS)), (BORDER_TABLE, "border_color_type"));
        for kind in 0..3u32 {
            assert!(decode(with(plain(), 3, kind << 30), false, CAPS).is_ok());
        }
    }

    #[test]
    fn rres_sampler_bits_unmapped_names_every_unread_field() {
        let cases: [(usize, u32, &str); 20] = [
            (0, 1 << 15, "force_unnormalized"), (0, 1 << 16, "aniso_threshold"), (0, 1 << 19, "mc_coord_trunc"),
            (0, 1 << 20, "force_degamma"), (0, 1 << 21, "aniso_bias"), (0, 1 << 27, "trunc_coord"),
            (0, 1 << 28, "disable_cube_wrap"), (0, 1 << 29, "filter_mode"), (0, 1 << 31, "s0_bit31"),
            (1, 1 << 24, "perf_mip_z"), (1, 1 << 31, "perf_mip_z"), (2, 1 << 14, "lod_bias_sec"), (2, 1 << 24, "z_filter"),
            (2, 1 << 28, "mip_point_preclamp"), (2, 1 << 29, "blend_zero_prt"), (2, 1 << 30, "filter_prec_fix"),
            (2, 1 << 31, "aniso_override"), (3, 1, "border_color_ptr"), (3, 1 << 12, "s3_reserved"), (3, 1 << 29, "s3_reserved"),
        ];
        for (word, bit, name) in cases {
            let words = with(plain(), word, plain()[word] | bit);
            assert_eq!(refusal(decode(words, false, CAPS)), (BITS_UNMAPPED, name), "word {word} bit {bit:#x}");
        }
    }

    #[test]
    fn rres_sampler_unread_fields_names_every_nonzero_unread_field() {
        // A sampler with only read fields names nothing.
        assert!(unread_fields(plain()).is_empty());
        assert!(unread_fields([0, 0, 0, 0]).is_empty());
        // Several unread fields at once, across words: all named, in word then field order, with their own bits.
        let words = [(1 << 15) | (5 << 16) | (1 << 31), 0xab << 24, (1 << 14) | (3 << 24) | (1 << 31), 0x123 | (1 << 20)];
        let got = unread_fields(words);
        let want = [
            (0, "force_unnormalized", 1 << 15), (0, "aniso_threshold", 5 << 16), (0, "s0_bit31", 1 << 31),
            (1, "perf_mip_z", 0xab << 24), (2, "lod_bias_sec", 1 << 14), (2, "z_filter", 3 << 24),
            (2, "aniso_override", 1 << 31), (3, "border_color_ptr", 0x123), (3, "s3_reserved", 1 << 20),
        ];
        assert_eq!(got.iter().map(|f| (f.word, f.name, f.bits)).collect::<Vec<_>>(), want);
        // `decode` refuses with the first name of the list.
        assert_eq!(refusal(decode(words, false, CAPS)), (BITS_UNMAPPED, got[0].name));
        // Fields the decode reads are never named, whatever their value.
        let read = [0x7fff, 0x00ff_ffff, 0x3fff | 0xf << 20 | 0x3 << 26, 0xc000_0000];
        assert!(unread_fields(read).is_empty());
        // Every mask in the table is named by itself, so no unread bit is missed.
        for (word, table) in UNMAPPED.iter().enumerate() {
            for &(mask, name) in *table {
                let mut s = [0; 4];
                s[word] = mask;
                assert_eq!(unread_fields(s), vec![UnreadField { word, name, bits: mask }]);
            }
        }
    }

    /// The real S# words of the Spot passes (SPOT_SMPWORDS, c2wsc spotcap build 193ffaa2, views 4-2/6 and 1-1/1): the
    /// 4 words, the binds that used them and the view they were seen in. Every one is unmapped by the current decode.
    const REAL_SPOT_WORDS: [([u32; 4], u32, &str); 3] = [
        ([0x0806_0000, 0x00ff_f000, 0x0650_0000, 0x4000_0000], 63 + 2944, "4-2 and 1-1"),
        ([0x0806_0400, 0x00ff_f000, 0x0af0_0000, 0x4000_0000], 2365 + 13941, "4-2 and 1-1"),
        ([0x0800_7492, 0x00ff_f000, 0x0af0_0000, 0x4000_0000], 128, "1-1"),
    ];

    #[test]
    fn rres_sampler_real_spot_words_report_their_unread_fields() {
        // Report only: no mapping is added and `decode` keeps refusing by the first field's name.
        let want: [&[(usize, &str, u32)]; 3] = [
            &[(0, "aniso_threshold", 3 << 17), (0, "trunc_coord", 1 << 27), (2, "z_filter", 1 << 25)],
            &[(0, "aniso_threshold", 3 << 17), (0, "trunc_coord", 1 << 27), (2, "z_filter", 1 << 25)],
            &[(0, "trunc_coord", 1 << 27), (2, "z_filter", 1 << 25)],
        ];
        for (i, (words, binds, views)) in REAL_SPOT_WORDS.iter().enumerate() {
            let got = unread_fields(*words);
            println!("REAL_S# {:08x},{:08x},{:08x},{:08x} binds={binds} views={views}", words[0], words[1], words[2], words[3]);
            for f in &got {
                println!("    unread word {} field {} bits {:#010x} (value {})", f.word, f.name, f.bits, f.bits >> f.bits.trailing_zeros());
            }
            assert_eq!(got.iter().map(|f| (f.word, f.name, f.bits)).collect::<Vec<_>>(), want[i], "{words:08x?}");
            // Strict stays: the sampler still refuses by the first unread field's name.
            assert_eq!(refusal(decode(*words, false, CAPS)), (BITS_UNMAPPED, got[0].name));
        }
    }

    #[test]
    fn rres_sampler_values_it_cannot_map_refuse_as_bits_unmapped() {
        assert_eq!(refusal(decode(with(plain(), 2, (3 << 26) | (1 << 22)), false, CAPS)), (BITS_UNMAPPED, "mip_filter"));
        assert_eq!(refusal(decode(with(plain(), 0, 5 << 9), false, CAPS)), (BITS_UNMAPPED, "max_aniso_ratio"));
        // Ratio 16 over a device that takes 8.
        let small = SamplerCaps { max_anisotropy: 8.0, ..CAPS };
        assert_eq!(refusal(decode([4 << 9, 0, 3 << 22, 0], false, small)), (BITS_UNMAPPED, "max_aniso_ratio"));
        // A bias of -20 (the old core clamped it to -15).
        let words = with(plain(), 2, plain()[2] | ((-20i32 * 256) as u32 & 0x3fff));
        assert_eq!(refusal(decode(words, false, CAPS)), (BITS_UNMAPPED, "lod_bias"));
        // Max lod under min lod (the old core raised it to min lod).
        assert_eq!(refusal(decode([0, 512 | (256 << 12), 2 << 26, 0], false, CAPS)), (BITS_UNMAPPED, "max_lod_below_min"));
        // With mip filter none the max lod word is not used.
        assert!(decode([0, 512 | (256 << 12), 0, 0], false, CAPS).is_ok());
    }

    #[test]
    fn rres_sampler_store_is_frozen_and_lists_only_what_was_built() {
        let (a, b) = (plain(), with(plain(), 0, 2));
        let mut made = 0u64;
        let (store, report) = SamplerStore::build([(a, false), (b, false), (a, false), (a, true)], CAPS, 16, &mut |_| { made += 1; Ok(vk::Sampler::from_raw(made)) }).unwrap();
        assert_eq!((report.created, store.len(), made), (3, 3, 3));
        assert!(report.refused.is_empty() && report.create_failed.is_empty());
        assert_ne!(store.get(a, false).unwrap(), store.get(a, true).unwrap());
        assert_eq!(store.get(b, false).unwrap(), store.get(b, false).unwrap());
        // Valid words that were not listed: refused and counted. Nothing is created.
        let c = with(plain(), 0, 1);
        assert_eq!(refusal(store.get(c, false)), (UNLISTED, "words"));
        assert_eq!(refusal(store.get(a, true).and_then(|_| store.get(b, true))), (UNLISTED, "words"));
        assert_eq!((store.len(), made), (3, 3));
        assert_eq!(store.refused()[3], (UNLISTED, 2));
        assert_eq!(store.handles().count(), 3);
    }

    #[test]
    fn rres_sampler_unlisted_refusal_is_the_name_for_a_miss_and_decode_names_win_first() {
        let (store, _) = SamplerStore::build([(plain(), false)], CAPS, 4, &mut |_| Ok(vk::Sampler::from_raw(9))).unwrap();
        assert_eq!(refusal(store.get(with(plain(), 0, 4), false)).0, ADDR_MODE);
        assert_eq!(refusal(store.get(with(plain(), 3, 3 << 30), false)).0, BORDER_TABLE);
        assert_eq!(refusal(store.get(with(plain(), 0, 1 << 15), false)).0, BITS_UNMAPPED);
        assert_eq!(refusal(store.get(with(plain(), 1, 1024 << 12), false)).0, UNLISTED);
        let counts = store.refused();
        assert_eq!(counts.map(|(_, n)| n), [1, 1, 1, 1]);
    }

    #[test]
    fn rres_sampler_cap_refuses_before_creating_anything() {
        let keys = [(plain(), false), (plain(), true), (with(plain(), 0, 2), false)];
        let mut made = 0;
        let result = SamplerStore::build(keys, CAPS, 2, &mut |_| { made += 1; Ok(vk::Sampler::null()) });
        assert_eq!(refusal(result.map(|(_, r)| r.created)), (CAP, "startup_list"));
        assert_eq!(made, 0);
        // At the cap exactly it builds; keys the decode refuses do not count against it.
        let keys = [(plain(), false), (plain(), true), (with(plain(), 0, 4), false)];
        assert_eq!(SamplerStore::build(keys, CAPS, 2, &mut |_| Ok(vk::Sampler::from_raw(1))).unwrap().1.created, 2);
    }

    #[test]
    fn rres_sampler_build_lists_refused_and_failed_keys() {
        let (bad, ok) = (with(plain(), 0, 5), plain());
        let mut n = 0;
        let (store, report) = SamplerStore::build([(bad, false), (ok, false), (bad, false), (ok, true)], CAPS, 8, &mut |_| {
            n += 1;
            if n == 2 { Err("lost".into()) } else { Ok(vk::Sampler::from_raw(n)) }
        }).unwrap();
        assert_eq!(report.refused, vec![((bad, false), SamplerRefusal { name: ADDR_MODE, field: "clamp_x" })]);
        assert_eq!(report.create_failed.len(), 1);
        assert_eq!((report.created, store.len()), (1, 1));
        // The one that failed to create is a miss later, not a guess.
        let missing = if report.create_failed[0].0 == (ok, true) { (ok, true) } else { (ok, false) };
        assert_eq!(refusal(store.get(missing.0, missing.1)).0, UNLISTED);
    }

    fn resource(kind: Kind, words: &[Src]) -> LoweredResource {
        LoweredResource {
            kind, resource: 0, binding: 0, info_dst: 0, written: false, global: None,
            words: words.into(), descriptor: Default::default(),
        }
    }

    #[test]
    fn rres_sampler_const_keys_take_only_all_const_sampler_words() {
        let k = |a, b, c, d| [Src::Const(a), Src::Const(b), Src::Const(c), Src::Const(d)];
        let list = [
            resource(Kind::Sampler { compare: false }, &k(1, 2, 3, 4)),
            resource(Kind::Sampler { compare: false }, &k(1, 2, 3, 4)),
            resource(Kind::Sampler { compare: true }, &k(1, 2, 3, 4)),
            resource(Kind::Sampler { compare: false }, &[Src::Const(1), Src::User(2), Src::Const(3), Src::Const(4)]),
            resource(Kind::Sampler { compare: true }, &[Src::Const(1)]),
            resource(Kind::Buffer, &k(9, 9, 9, 9)),
            resource(Kind::Image, &k(8, 8, 8, 8)),
        ];
        let got = const_keys(&list);
        assert_eq!(got.keys, vec![([1, 2, 3, 4], false), ([1, 2, 3, 4], true)]);
        assert_eq!(got.load_sourced, 2);
    }
}
