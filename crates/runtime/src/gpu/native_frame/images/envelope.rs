//! The image operations a program applies to each image resource (`image_uses`), as the form bits of `ImageUses`.
//!
//! This file once held the measured envelope of a T# with the resource level bit (word 2 bit 31) clear. That gate is
//! gone: the bit has no Vulkan meaning (see `UNMAPPED` in `images.rs`), so no T# is refused for it.

use crate::gpu::native_frame::issue::seam::{ImageUses, LevelReach};

/// One bit per instruction form (`ImageUses::forms`); `F_UNLISTED` and `F_OTHER` mark a form with no bit of its own.
pub const F_SAMPLE: u16 = 1;
pub const F_SAMPLE_L: u16 = 2;
pub const F_SAMPLE_LZ_O: u16 = 4;
pub const F_SAMPLE_D: u16 = 8;
pub const F_GATHER4_LZ: u16 = 16;
pub const F_LOAD: u16 = 32;
pub const F_LOAD_MIP: u16 = 64;
/// `image_sample_lz` alone.
pub const F_SAMPLE_LZ: u16 = 128;
/// A plain `image_store` (round 4). `image_store_mip` is `F_UNLISTED`: the probe stored with `image_store` only.
pub const F_STORE: u16 = 256;
/// A plain sample, non-compare gather or fetch form with no bit of its own.
pub const F_UNLISTED: u16 = 0x8000;
/// `image_get_resinfo` (round 5: size and level outputs compared, at view level 0 in cases 2, 8, 15 and 17).
pub const F_RESINFO: u16 = 0x200;
/// `image_sample_c_lz` (round 5, a LESS_OR_EQUAL sampler).
pub const F_SAMPLE_C_LZ: u16 = 0x400;
/// `image_gather4_c_lz_o` (round 5, a LESS_OR_EQUAL sampler).
pub const F_GATHER4_C_LZ_O: u16 = 0x800;
/// An instruction with no form bit (any other compare form, a packed load, an atomic, an unnamed opcode): it has no form of its own.
pub const F_OTHER: u16 = 0x1000;
/// `image_get_lod` (MIMG opcode 0x60, "Return calculated LOD"): the LOD the sampler would use. It returns a number made from the coordinates and
/// the sampler, and reads no texel (RDNA2 ISA 8.2 MIMG; Vulkan `OpImageQueryLod`). It stays an `other` use for every rule about LOD and views.
pub const F_GET_LOD: u16 = 0x2000;
/// `image_store_pck` and `image_store_mip_pck` (MIMG opcodes 0xa and 0xb, "Store element ... packed"): a store, so it reads no texel. It stays an
/// `other` use (not `store`) so the MIN_LOD and twin-view rules that read `other` see it as they did.
pub const F_STORE_PCK: u16 = 0x4000;
/// The forms of an `other` use that read no texel: a size query, a LOD query, a packed store.
const F_NO_TEXEL: u16 = F_RESINFO | F_GET_LOD | F_STORE_PCK;
/// The forms of an `other` use that read texels (compare forms, and an instruction with no form bit of its own: atomics, packed loads, unnamed opcodes).
const F_TEXEL: u16 = F_SAMPLE_C_LZ | F_GATHER4_C_LZ_O | F_OTHER;

impl ImageUses {
    /// Whether the program's instructions on this resource name a texel read: a sample, a gather or a fetch, or an `other` use that reads (a compare
    /// form, an atomic, a packed load, an unnamed opcode, or an `other` built with no form bit, which stays a read so the rule fails safe). A size
    /// query (`image_get_resinfo`), a LOD query (`image_get_lod`) and a packed store return no texel (RDNA2 ISA 8.2: the address of a resinfo is the
    /// mip id; a store returns nothing). A mix of those reads nothing. The default (no use named) is NOT counted here: see [`ImageUses::reads_texels`].
    /// Pure; one mask test more than the flag tests it replaces.
    pub fn names_texel_read(&self) -> bool {
        self.sample || self.gather || self.fetch
            || (self.other && (self.forms & F_TEXEL != 0 || self.forms & F_NO_TEXEL == 0))
    }

    /// Whether the use asks for the image's shape (a size query or a LOD query): it reads no texel, but it does read the descriptor's shape.
    pub fn queries_shape(&self) -> bool {
        self.other && self.forms & (F_RESINFO | F_GET_LOD) != 0
    }

    /// The one rule for "this bind reads texels" (`texture_surface_of`, `survey_texture_impl`, the scratch stand-ins, the trace): a named texel read
    /// ([`ImageUses::names_texel_read`]), or no declared use at all (a bind that names no operation is taken as a read, as it always was).
    pub fn reads_texels(&self) -> bool {
        self.names_texel_read() || self.without_forms() == ImageUses::default()
    }
}

/// The op kind of one image instruction. Sample = a plain `image_sample*` (not a compare), gather = a non-compare
/// `image_gather4*`, fetch = `image_load` or `image_load_mip`; anything else (or an unnamed opcode) is `other`.
pub fn kind_of(name: Option<&str>) -> ImageUses {
    ImageUses { compared: name.is_some_and(is_compare_sample), ..kind_of_op(name) }
}

fn kind_of_op(name: Option<&str>) -> ImageUses {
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
        Some("image_get_lod") => ImageUses { other: true, forms: F_GET_LOD, ..Default::default() },
        Some("image_store_pck" | "image_store_mip_pck") => ImageUses { other: true, forms: F_STORE_PCK, ..Default::default() },
        Some("image_sample_c_lz") => ImageUses { other: true, forms: F_SAMPLE_C_LZ, ..Default::default() },
        Some("image_gather4_c_lz_o") => ImageUses { other: true, forms: F_GATHER4_C_LZ_O, ..Default::default() },
        _ => ImageUses { other: true, forms: F_OTHER, ..Default::default() },
    }
}

/// Whether an image instruction fetches a texel with TFE (MIMG dword 0 bit 16) or LWE (bit 17) set (ISA 13.7.1): the census suffix `:tfe` of a read of a
/// non-resident layer (`prt_nonresident_device_value`). `image_get_resinfo` and `image_get_lod` fetch none.
pub fn texel_fetch_tfe(name: Option<&str>, w0: u32) -> bool {
    (w0 >> 16) & 3 != 0 && !matches!(name, Some("image_get_resinfo" | "image_get_lod"))
}

/// The op kinds of every image resource of a program, by resource index: from its instructions (`plan.inst_res` names the
/// image resource each image instruction uses), merged per resource by [`kind_of`].
pub fn image_uses(insts: &[rdna::Inst], plan: &rdna::analysis::Plan) -> Vec<ImageUses> {
    let mut out = vec![ImageUses::default(); plan.resources.len()];
    for i in insts {
        let Some(&(res, _)) = plan.inst_res.get(&i.pc) else { continue };
        let Some(slot) = out.get_mut(res) else { continue };
        let kind = ImageUses { prt_tfe: texel_fetch_tfe(i.name(), i.w0), ..kind_of(i.name()) };
        *slot = slot.merge(kind);
    }
    out
}

/// One texel fetch of an image resource, by what decides the levels it can reach (`LevelReach`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fetch {
    /// A sampling instruction (`image_sample*`, compare or not) through the sampler resource, its LOD from the derivatives, a bias, or an
    /// explicit operand: any LOD the sampler's clamp allows.
    Sample(usize),
    /// A `_lz` sampling instruction ("level zero": the explicit LOD operand is 0) through the sampler resource.
    SampleLz(usize),
    /// A gather (`image_gather4*`): the view's base level.
    Gather,
    /// A plain load (`image_load`, `image_load_pck`, `image_load_pck_sgn`): the view's base level (RDNA2 ISA, MIMG opcode table: "Load
    /// element from largest miplevel in resource view"; only the `_mip` forms take a user-specified level). Vulkan `OpImageFetch`/`OpImageRead` with
    /// no Lod operand read level 0 of the view, `level_base` (Image Level(s) Selection).
    Base,
    /// Anything else (a load, a store, an atomic, a sampling instruction with no sampler, an unnamed opcode): the whole view.
    Whole,
}

/// The fetch one image instruction makes, by its name and the sampler resource it names (None: it fetches no texel, `image_get_resinfo` and
/// `image_get_lod`). Pure.
pub fn fetch_of(name: &str, sampler: Option<usize>) -> Option<Fetch> {
    Some(match name {
        "image_get_resinfo" | "image_get_lod" => return None,
        n if n.starts_with("image_gather4") => Fetch::Gather,
        // A plain load reads the view's base level (RDNA2 ISA MIMG opcode table: "Load element from largest miplevel in resource view"; the
        // `_mip` forms take a user-specified level and stay the whole view).
        "image_load" | "image_load_pck" | "image_load_pck_sgn" => Fetch::Base,
        n if n.starts_with("image_sample") => sampler.map_or(Fetch::Whole, if n.split('_').skip(2).any(|m| m == "lz") { Fetch::SampleLz } else { Fetch::Sample }),
        _ => Fetch::Whole,
    })
}

/// The texel fetches of every image resource of a program, by resource index (`image_get_resinfo` and `image_get_lod` fetch no texel).
pub fn fetches(insts: &[rdna::Inst], plan: &rdna::analysis::Plan) -> Vec<Vec<Fetch>> {
    let mut out: Vec<Vec<Fetch>> = vec![Vec::new(); plan.resources.len()];
    for i in insts {
        let Some(&(img, smp)) = plan.inst_res.get(&i.pc) else { continue };
        let Some(slot) = out.get_mut(img) else { continue };
        let Some(f) = i.name().and_then(|n| fetch_of(n, smp)).or_else(|| i.name().is_none().then_some(Fetch::Whole)) else { continue };
        if !slot.contains(&f) {
            slot.push(f);
        }
    }
    out
}

/// The levels the fetches of one image resource can reach (`LevelReach`); `sampler` gives the S# words of a sampler resource when the
/// stage resolved them. A sampling fetch whose S# decodes (`rres_sampler::decode`, the engine's own sampler object) reaches
/// `LevelReach::of_sampler` over `rres_sampler::lod_interval`, linear when the mip filter is; a sampler that is unresolved or does not
/// decode keeps the whole view. No fetch at all: not known (the whole view). Pure.
pub fn reach_of_fetches(fetches: &[Fetch], sampler: impl Fn(usize) -> Option<[u32; 4]>) -> LevelReach {
    use crate::gpu::native_pass::rres_sampler as rs;
    // (The caps only bound what a sampler may ask of the device; the decode's own refusals are the sampler's, a draw that makes it
    // is refused there.)
    let caps = rs::SamplerCaps { mirror_once: true, max_lod_bias: f32::MAX, max_anisotropy: 16.0, anisotropy: true, non_seamless: true };
    fetches.iter().fold(LevelReach::default(), |acc, f| {
        acc.merge_use(match *f {
            Fetch::Gather => LevelReach::GATHER,
            Fetch::Base => LevelReach::BASE,
            Fetch::Whole => LevelReach::WHOLE,
            // (The reach of a force-degamma S# is the reach of its words: the sRGB view it asks for reads the same levels. A draw or a dispatch
            // whose images are not all viewed that way refuses the sampler by name where it makes it, `StageIo::uses_of`.)
            Fetch::Sample(s) | Fetch::SampleLz(s) => match sampler(s).and_then(|w| rs::decode_for(w, false, caps, rs::SampleUses { degamma_view: true, unorm_view: true, ..Default::default() }).ok()) {
                Some(spec) => {
                    let (lo, hi) = rs::lod_interval(&spec);
                    let linear = spec.mip == rs::Mip::Linear;
                    if matches!(*f, Fetch::SampleLz(_)) {
                        // An explicit Lod of 0: `lambda' = 0 + clamp(sampler.bias + 0, -maxSamplerLodBias, maxSamplerLodBias)`; a sampler the
                        // engine makes has `|bias| <= maxSamplerLodBias` (its decode refuses a larger one), so `lambda'` is the bias itself and
                        // `lambda` is that clamped to the sampler's LOD range (Vulkan, "LOD Operation").
                        let v = spec.lod_bias.clamp(lo as i32, hi as i32) as u32;
                        LevelReach::of_sampler(v, v, linear)
                    } else {
                        LevelReach::of_sampler(lo, hi, linear)
                    }
                }
                None => LevelReach::WHOLE,
            },
        })
    })
}

/// The two flags of `ImageUses` about `force_degamma` (S# word 0 bit 20, RDNA2 ISA Table 46: "force format to srgb if data_format allows")
/// for one image resource, from its fetches (`fetches`) and the S# words the stage or dispatch resolved: `(degamma, no_degamma)`. A sampling
/// fetch (`image_sample*`, not a gather) through a sampler whose S# has the bit is a degamma use; any other fetch (a sampler without the
/// bit, a sampler whose words are not known, a gather, a load, a store, an atomic, an unnamed opcode) is not. `no_degamma` is set only when
/// there is a degamma use too, so an image no force-degamma sampler reads keeps `ImageUses` as it was. Pure; cost: one pass over the
/// resource's distinct fetches, once per stage build or dispatch.
pub fn degamma_of_fetches(fetches: &[Fetch], sampler: impl Fn(usize) -> Option<[u32; 4]>) -> (bool, bool) {
    let (mut degamma, mut other) = (false, false);
    for f in fetches {
        match *f {
            // (A sampler with skip_degamma beside force_degamma reads the stored bytes: it is a skip use, `skip_of_fetches`.)
            Fetch::Sample(s) | Fetch::SampleLz(s) if sampler(s).is_some_and(|w| crate::gpu::native_pass::rres_sampler::force_degamma(w) && !crate::gpu::native_pass::rres_sampler::skip_degamma(w)) => degamma = true,
            _ => other = true,
        }
    }
    (degamma, degamma && other)
}

/// The two flags of `ImageUses` about `skip_degamma` (S# word 0 bit 31, RDNA2 ISA Table 46: "disabled degamma (sRGBLinear) conversion") for one image
/// resource: `(skip, no_skip)`, as `degamma_of_fetches` is for `force_degamma`: a sampling fetch through a sampler whose S# has the bit is a skip use; any
/// other fetch (a sampler without the bit, an unknown sampler, a gather, a load, a store, an atomic) is not. `no_skip` is set only with a skip use. Pure.
pub fn skip_of_fetches(fetches: &[Fetch], sampler: impl Fn(usize) -> Option<[u32; 4]>) -> (bool, bool) {
    let (mut skip, mut other) = (false, false);
    for f in fetches {
        match *f {
            Fetch::Sample(s) | Fetch::SampleLz(s) if sampler(s).is_some_and(crate::gpu::native_pass::rres_sampler::skip_degamma) => skip = true,
            _ => other = true,
        }
    }
    (skip, skip && other)
}

/// Replay test tool (`--dump-image`): the S# fields that decide the levels a fetch reaches, read straight from the words (RDNA2 / Mesa
/// `gfx10-rsrc.json` `SQ_IMG_SAMP_WORD1` MIN_LOD [0, 11] and MAX_LOD [12, 23], `SQ_IMG_SAMP_WORD2` LOD_BIAS [0, 13] and MIP_FILTER [26, 27];
/// the LODs 4.8 unsigned and the bias 6.8 signed fixed point).
pub fn describe_sampler(w: [u32; 4]) -> String {
    let bias = (((w[2] & 0x3fff) << 18) as i32) >> 18;
    format!("S# {:08x} {:08x} {:08x} {:08x}: min_lod {} ({}/256) max_lod {} ({}/256) mip_filter {} lod_bias {} ({}/256)", w[0], w[1], w[2], w[3], f64::from(w[1] & 0xfff) / 256.0, w[1] & 0xfff, f64::from((w[1] >> 12) & 0xfff) / 256.0, (w[1] >> 12) & 0xfff, (w[2] >> 26) & 3, f64::from(bias) / 256.0, bias)
}

/// Replay test tool (`--dump-image`): a read's T# fields that decide its levels, with the reach the stage's fetches gave.
pub fn describe_read(t: &crate::gpu::desc::Tsharp, uses: ImageUses, levels: (u32, u32), samplers: &[[u32; 4]]) -> String {
    let reach = uses.reach;
    let mut s = format!("T# base_level {} last_level {} min_lod {}/256; instruction forms {:#06x} (1 sample, 2 sample_l, 4 sample_lz_o, 8 sample_d, 0x10 gather4_lz, 0x20 load, 0x40 load_mip, 0x80 sample_lz, 0x100 store, 0x200 resinfo, 0x400 sample_c_lz, 0x800 gather4_c_lz_o, 0x1000 other, 0x2000 get_lod, 0x4000 packed store, 0x8000 unlisted); reach {reach:?} -> levels {}..{}", t.base_level, t.last_level, t.min_lod, uses.forms, levels.0, levels.1);
    for w in samplers {
        s.push_str("; ");
        s.push_str(&describe_sampler(*w));
    }
    s
}

/// Whether an image instruction samples with depth comparison, as the translation reads it (`rdna` `translate/mem.rs`
/// `sample`): a sample or gather whose modifier list (the name after `image_sample` or `image_gather4`, split at `_`)
/// has the modifier `c`. `image_get_lod` has none; `cl` (clamp) and `cd` (derivatives) are other modifiers.
pub fn is_compare_sample(name: &str) -> bool {
    name.strip_prefix("image_sample_").or_else(|| name.strip_prefix("image_gather4_"))
        .is_some_and(|mods| mods.split('_').any(|m| m == "c"))
}
