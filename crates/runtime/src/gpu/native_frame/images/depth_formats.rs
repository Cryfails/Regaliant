//! The depth and stencil formats a target is made as, on the device that is there (covdbz2, rows COVDBZ-0002).
//!
//! The game's DB_Z_INFO.FORMAT and DB_STENCIL_INFO.FORMAT name a guest element (`format_table::depth_target_pc`: Z_16, Z_24, Z_32_FLOAT, each
//! with or without the 8-bit stencil plane). The Vulkan format that holds it is the one whose depth aspect copies as that element (Vulkan,
//! Copies, Table 1, "Depth/Stencil Aspect Copy": the depth aspect of D16_UNORM and D16_UNORM_S8_UINT is D16_UNORM, of X8_D24_UNORM_PACK32 and
//! D24_UNORM_S8_UINT it is X8_D24_UNORM_PACK32, of D32_SFLOAT and D32_SFLOAT_S8_UINT it is D32_SFLOAT; the stencil aspect of every one is
//! S8_UINT), so the guest planes copy byte for byte and the held format is the guest format itself.
//!
//! A device fact enters as what the device offers (owner G372): Vulkan, Formats, "Mandatory Format Support" lists D16_UNORM, and one of
//! X8_D24_UNORM_PACK32 or D32_SFLOAT, and one of D24_UNORM_S8_UINT or D32_SFLOAT_S8_UINT, as depth-stencil attachments; D16_UNORM_S8_UINT,
//! X8_D24_UNORM_PACK32 and D24_UNORM_S8_UINT are optional. The formats the engine has always made (D16_UNORM, D32_SFLOAT,
//! D32_SFLOAT_S8_UINT) keep the image creation's own feature check (`image_format_usage`). The optional ones are asked here, once per
//! process, with the features a target needs (attachment, sampled, both transfers). A format the device does not offer is the named stop
//! `depth_format_unoffered`, before any image is made: an image is never made of a format the device does not offer.
//!
//! Held in another format (covdbz4, rows COVDBZ-0002): a guest depth the device does not offer is held in a format it does. The image
//! is made, cleared, drawn to and read as a depth texture in the held format (`TargetSpec::format`, with `TargetSpec::conv`); its guest
//! bytes are not its texels, so a guest transfer of its depth plane needs the conversion (the reference functions at the end, `convert`).
//! The unorm guest held as another (`DepthConv::word_mapped`) is served: the arena's words are converted in the staging on the host
//! (`convert_regions`, a creation's or refill's host route) or on the device (the word-map kernel, `gpuword`, over the detiled staging of memory
//! the GPU wrote, `word_jobs`), and a guest sync copies the held texels to the staging and converts them to the guest's words there before the tile
//! kernel scatters them. The 24-bit guest held as a float has a guest word and a held texel of 4 bytes each: the words convert in place. The 16-bit
//! guest (covdbz5: 2 bytes in the guest, 4 held, as a float or as a 24-bit unorm) moves: a region's held texels and the guest's detiled texels are two
//! parts of the staging (`held_bytes`, `guest_offset`, `extra_bytes`: the held part at the region's offset, the guest part after it), the kernel reads
//! the one and writes the other. It is reached only by a device report that lacks D16_UNORM_S8_UINT (an optional format: Vulkan, Formats,
//! "Mandatory Format Support" lists D16_UNORM, and one of D24_UNORM_S8_UINT or D32_SFLOAT_S8_UINT, so a device with neither D16_UNORM_S8_UINT nor
//! D32_SFLOAT_S8_UINT has D24_UNORM_S8_UINT). The word-map kernel has no hardware test here (the lane never boots); its CPU model is the reference
//! conversion. The table (`held_with`), each row a fallback named in its `DepthConv`:
//!
//! - `X8_D24_UNORM_PACK32` (Z_24): offered, `Exact`; else `D32_SFLOAT` (`Unorm24InF32`).
//! - `D24_UNORM_S8_UINT` (Z_24 with stencil): offered, `Exact`; else `D32_SFLOAT_S8_UINT` (`Unorm24InF32`).
//! - `D16_UNORM_S8_UINT` (Z_16 with stencil): offered, `Exact`; else `D32_SFLOAT_S8_UINT` (`Unorm16InF32`: c / (2^16 - 1) as a float); else
//!   `D24_UNORM_S8_UINT` (`Unorm16InUnorm24`: the 24-bit unorm nearest to c / (2^16 - 1), `rescale`; it reads back as c, `rescale` the other way).
//! - `S8_UINT` (stencil alone, DB_Z_INFO.FORMAT 0): offered as a depth-stencil attachment, `Exact`; else the first offered of
//!   `D16_UNORM_S8_UINT`, `D24_UNORM_S8_UINT`, `D32_SFLOAT_S8_UINT` with its depth aspect unused (`StencilInCombined`, named
//!   `stencil_only_in_combined`): the stencil aspect of every combined format copies as `S8_UINT` (Vulkan, Copies, Table 1).
//!
//! Vulkan, Fundamentals, "Fixed-Point Data Conversions": a unorm c of b bits is the float c / (2^b - 1); the float to unorm direction
//! "should round to nearest". A `D32_SFLOAT` value c / (2^24 - 1) rounds back to c for every 24-bit c (a float in [0.5, 1) has 24
//! significant bits, so the float nearest c / (2^24 - 1) is within half a unit of c after the scale back;
//! `covdbz4_unorm24_in_f32_round_trip_every_value` runs all 2^24 values), so a depth that went through the held format and back is the
//! guest's word. NAMED PRICE `depth_held_wider`: a fragment depth is stored as a float and not quantized to the guest's 24 or 16 bits,
//! so a depth test may separate two depths the console's unorm compare calls equal (NOT NATIVE, not built: quantizing FragDepth in the
//! translated shader to imitate the unorm store).
//!
//! Cost: one match per depth target bind; format-property queries once per process; the conversions run per texel on a guest transfer of
//! an image that is held as another conversion only (never on an `Exact` image): one pass over the staged words of a transfer.

use super::*;

/// The named stop of a depth format the device does not offer for an attachment.
pub const DEPTH_FORMAT_UNOFFERED: &str = "depth_format_unoffered";

/// What the device offers of the depth formats a guest depth can be held in, each with the features of a target (attachment, sampled,
/// transfers). `d16`, `d32` and `d32_s8` are what the engine always made (D16 is mandatory, Vulkan Formats, "Mandatory Format Support";
/// one of X8_D24 or D32_SFLOAT and one of D24S8 or D32S8 are), and a made-up report can still say otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct DepthOffer {
    pub d16_s8: bool,
    pub x8_d24: bool,
    pub d24_s8: bool,
    pub s8: bool,
    pub d32: bool,
    pub d32_s8: bool,
}

impl DepthOffer {
    /// No format (before any device exists, and a made-up report of a device with none).
    pub const NONE: DepthOffer = DepthOffer { d16_s8: false, x8_d24: false, d24_s8: false, s8: false, d32: false, d32_s8: false };
    /// Every format.
    pub const ALL: DepthOffer = DepthOffer { d16_s8: true, x8_d24: true, d24_s8: true, s8: true, d32: true, d32_s8: true };
}

/// How the guest's depth or stencil is held in the held format (the rows of the module doc).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum DepthConv {
    /// The held format is the guest format: its aspects copy as the guest planes, byte for byte.
    #[default]
    Exact,
    /// A stencil-only guest held in a combined format whose depth aspect is never attached, copied, synced or sampled.
    StencilInCombined,
    /// A 24-bit unorm guest word held as a D32_SFLOAT depth (c / (2^24 - 1)).
    Unorm24InF32,
    /// A 16-bit unorm guest word held as a D32_SFLOAT depth (c / (2^16 - 1)).
    Unorm16InF32,
    /// A 16-bit unorm guest word held as the 24-bit unorm of D24_UNORM_S8_UINT: the nearest 24-bit value (`rescale`), and back.
    Unorm16InUnorm24,
}

impl DepthConv {
    /// The width in bits of the guest unorm word a conversion works on, or None when the guest bits are the held texel's.
    pub fn unorm_bits(self) -> Option<u32> {
        match self {
            DepthConv::Unorm24InF32 => Some(24),
            DepthConv::Unorm16InF32 | DepthConv::Unorm16InUnorm24 => Some(16),
            DepthConv::Exact | DepthConv::StencilInCombined => None,
        }
    }

    /// Whether the held texel is a float (else a 24-bit unorm in the low bits of a word).
    pub fn held_is_float(self) -> bool {
        matches!(self, DepthConv::Unorm24InF32 | DepthConv::Unorm16InF32)
    }

    /// Whether the guest's texel is narrower than the held one (the 16-bit guest: 2 bytes in the guest, 4 held), so a transfer moves its regions.
    pub fn moves(self) -> bool {
        matches!(self, DepthConv::Unorm16InF32 | DepthConv::Unorm16InUnorm24)
    }

    /// The bytes of a guest texel of the depth plane where the conversion works on the guest's words (2 or 4); None for the others.
    pub fn guest_texel_bytes(self) -> Option<u32> {
        match self {
            DepthConv::Unorm16InF32 | DepthConv::Unorm16InUnorm24 => Some(2),
            DepthConv::Unorm24InF32 => Some(4),
            DepthConv::Exact | DepthConv::StencilInCombined => None,
        }
    }
}

/// The Vulkan format a guest format is held as, and how.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Held {
    pub format: vk::Format,
    pub conv: DepthConv,
}

/// The census name of the stencil-only fallback.
pub const STENCIL_ONLY_IN_COMBINED: &str = "stencil_only_in_combined";
/// The census name of the price of a unorm guest depth held as a float (the module doc).
pub const DEPTH_HELD_WIDER: &str = "depth_held_wider";

/// The features a depth target needs of its format (Vulkan, `VkFormatFeatureFlagBits`).
pub fn required() -> vk::FormatFeatureFlags {
    vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT | vk::FormatFeatureFlags::SAMPLED_IMAGE
        | vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST
}

/// The offer of a device report: `features` is `optimalTilingFeatures` of a format. Made-up reports build tests from this.
pub fn offer_of(features: impl Fn(vk::Format) -> vk::FormatFeatureFlags) -> DepthOffer {
    let has = |f| features(f).contains(required());
    DepthOffer {
        d16_s8: has(vk::Format::D16_UNORM_S8_UINT),
        x8_d24: has(vk::Format::X8_D24_UNORM_PACK32),
        d24_s8: has(vk::Format::D24_UNORM_S8_UINT),
        s8: has(vk::Format::S8_UINT),
        d32: has(vk::Format::D32_SFLOAT),
        d32_s8: has(vk::Format::D32_SFLOAT_S8_UINT),
    }
}

#[cfg(test)]
thread_local! {
    static MADE_UP: std::cell::Cell<Option<DepthOffer>> = const { std::cell::Cell::new(None) };
}

/// Runs `f` with the process's device taken to report `offer` (a made-up device report of a unit test, on this thread only).
#[cfg(test)]
pub(crate) fn with_made_up_offer<R>(offer: DepthOffer, f: impl FnOnce() -> R) -> R {
    // The report is put back when `f` panics too (a failing test must not leave its device report to the next one on the thread).
    struct Back(Option<DepthOffer>);
    impl Drop for Back {
        fn drop(&mut self) {
            MADE_UP.with(|m| m.set(self.0));
        }
    }
    let _back = Back(MADE_UP.with(|m| m.replace(Some(offer))));
    f()
}

#[cfg(test)]
fn made_up() -> Option<DepthOffer> {
    MADE_UP.with(|m| m.get())
}

#[cfg(not(test))]
#[inline(always)]
fn made_up() -> Option<DepthOffer> {
    None
}

/// The offer of this process's device (asked once); `NONE` where no device exists (a unit test that builds none).
pub fn current() -> DepthOffer {
    if let Some(offer) = made_up() {
        return offer;
    }
    static OFFER: std::sync::OnceLock<DepthOffer> = std::sync::OnceLock::new();
    if !crate::gpu::offer_modes::known() {
        return DepthOffer::NONE;
    }
    // (No context yet, a unit test whose modes are known but which made no device: no format is offered.)
    let Some(c) = crate::gpu::vk::try_ctx() else { return DepthOffer::NONE };
    *OFFER.get_or_init(|| offer_of(|f| unsafe { c.instance.get_physical_device_format_properties(c.pdev, f) }.optimal_tiling_features))
}

/// The Vulkan format a target of guest format `guest` is held as under `offer`, and the conversion it needs: the guest format itself where
/// the device offers it (the three formats the engine always made, D16, D32 and D32 with stencil, are the guest format whatever the offer: the
/// image creation's own feature check decides, `image_format_usage`), else the fallback of the module doc, else the named stop
/// `depth_format_unoffered` (a device that offers no holder of the guest).
pub fn held_with(guest: vk::Format, offer: &DepthOffer) -> Result<Held, &'static str> {
    use vk::Format as F;
    let exact = |format| Ok(Held { format, conv: DepthConv::Exact });
    let wider = |format, conv| Ok(Held { format, conv });
    match guest {
        F::D16_UNORM | F::D32_SFLOAT | F::D32_SFLOAT_S8_UINT => exact(guest),
        F::D16_UNORM_S8_UINT if offer.d16_s8 => exact(guest),
        F::D16_UNORM_S8_UINT if offer.d32_s8 => wider(F::D32_SFLOAT_S8_UINT, DepthConv::Unorm16InF32),
        F::D16_UNORM_S8_UINT if offer.d24_s8 => wider(F::D24_UNORM_S8_UINT, DepthConv::Unorm16InUnorm24),
        F::X8_D24_UNORM_PACK32 if offer.x8_d24 => exact(guest),
        F::X8_D24_UNORM_PACK32 if offer.d32 => wider(F::D32_SFLOAT, DepthConv::Unorm24InF32),
        F::D24_UNORM_S8_UINT if offer.d24_s8 => exact(guest),
        F::D24_UNORM_S8_UINT if offer.d32_s8 => wider(F::D32_SFLOAT_S8_UINT, DepthConv::Unorm24InF32),
        F::S8_UINT if offer.s8 => exact(guest),
        F::S8_UINT if offer.d16_s8 => wider(F::D16_UNORM_S8_UINT, DepthConv::StencilInCombined),
        F::S8_UINT if offer.d24_s8 => wider(F::D24_UNORM_S8_UINT, DepthConv::StencilInCombined),
        F::S8_UINT if offer.d32_s8 => wider(F::D32_SFLOAT_S8_UINT, DepthConv::StencilInCombined),
        _ => Err(DEPTH_FORMAT_UNOFFERED),
    }
}

/// `held_with` the process's device.
pub fn held(guest: vk::Format) -> Result<Held, &'static str> {
    match guest {
        vk::Format::D16_UNORM | vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => Ok(Held { format: guest, conv: DepthConv::Exact }),
        _ => held_with(guest, &current()),
    }
}

/// The guest depth format a held format and its conversion stand for (the inverse of `held_with`'s rows; an `Exact` image is its own guest
/// format).
pub fn guest_of(held: vk::Format, conv: DepthConv) -> vk::Format {
    use vk::Format as F;
    match (conv, held) {
        (DepthConv::Exact, f) => f,
        (DepthConv::StencilInCombined, _) => F::S8_UINT,
        (DepthConv::Unorm24InF32, F::D32_SFLOAT) => F::X8_D24_UNORM_PACK32,
        (DepthConv::Unorm24InF32, _) => F::D24_UNORM_S8_UINT,
        (DepthConv::Unorm16InF32 | DepthConv::Unorm16InUnorm24, _) => F::D16_UNORM_S8_UINT,
    }
}

/// The float a guest unorm word of `bits` bits (16 or 24) is held as: c / (2^bits - 1), correctly rounded (Vulkan, Fundamentals,
/// "Fixed-Point Data Conversions"). Integer arithmetic only (no 2.5 ULP division), so the CPU and the kernel agree to the bit.
pub fn unorm_to_f32(word: u32, bits: u32) -> f32 {
    debug_assert!(bits == 16 || bits == 24);
    let n = (1u64 << bits) - 1;
    let c = u64::from(word) & n;
    if c == 0 {
        return 0.0;
    }
    // c / n in 2^-k units, with c shifted to bit 63: q has at least 39 significant bits, r is the remainder (the sticky part).
    let k = c.leading_zeros();
    let num = c << k;
    let (q, r) = (num / n, num % n);
    let len = 64 - q.leading_zeros();
    let mut shift = len - 24;
    let mut m = q >> shift;
    let rem = q & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    if rem > half || (rem == half && (r != 0 || m & 1 == 1)) {
        m += 1;
    }
    if m == 1 << 24 {
        m >>= 1;
        shift += 1;
    }
    let exp2 = 23 + shift as i32 - k as i32;
    f32::from_bits((((exp2 + 127) as u32) << 23) | (m as u32 & 0x7F_FFFF))
}

/// The guest unorm word of `bits` bits (16 or 24) of a held float depth: the nearest of the 2^bits values (Vulkan, Fundamentals: the
/// conversion "should round to nearest"; a half rounds up), clamped to [0, 1]; NaN is 0.
pub fn f32_to_unorm(f: f32, bits: u32) -> u32 {
    debug_assert!(bits == 16 || bits == 24);
    let n = (1u64 << bits) - 1;
    if f.is_nan() || f <= 0.0 {
        return 0;
    }
    if f >= 1.0 {
        return n as u32;
    }
    let raw = f.to_bits();
    let e = (raw >> 23) & 0xFF;
    if e == 0 {
        return 0;
    }
    let m = u64::from((raw & 0x7F_FFFF) | 0x80_0000);
    let s = 150 - e;
    let p = m * n;
    if s > 62 {
        return 0;
    }
    ((p + (1u64 << (s - 1))) >> s) as u32
}

/// The unorm word of `from` bits (16 or 24) as the nearest unorm word of `to` bits, a half rounding up: `c / (2^from - 1)` kept as a fraction, not through
/// a float (so the 16-bit guest held as a 24-bit unorm, `DepthConv::Unorm16InUnorm24`, converts the same on the host and in the kernel). Going from
/// 16 to 24 bits and back gives the word it started from (a 24-bit step is under a 256th of a 16-bit one).
pub fn rescale(c: u32, from: u32, to: u32) -> u32 {
    debug_assert!(matches!(from, 16 | 24) && matches!(to, 16 | 24));
    let (nf, nt) = ((1u64 << from) - 1, (1u64 << to) - 1);
    let c = u64::from(c) & nf;
    ((2 * c * nt + nf) / (2 * nf)) as u32
}

impl DepthConv {
    /// Whether a guest transfer of the depth plane is served by the word conversions (`convert_regions` on host bytes, the word-map kernel on
    /// the device): the 24-bit unorm held as a float (guest word and held texel both 4 bytes, converted in place) and the 16-bit unorm held as a
    /// float or a 24-bit unorm (2 bytes in the guest, 4 held: the held part and the guest part are two parts of a region's staging, `guest_offset`).
    pub fn word_mapped(self) -> bool {
        self.guest_texel_bytes().is_some()
    }
}

/// The texels of a region.
fn texels(r: &super::Region) -> u64 {
    u64::from(r.width) * u64::from(r.height) * u64::from(r.depth)
}

/// The bytes the held texels of a region of a depth image take in a staging buffer (4 a texel, a multiple of 16 so the guest part after it keeps the
/// detile slots' alignment).
pub(super) fn held_bytes(r: &super::Region) -> u64 {
    (4 * texels(r)).next_multiple_of(16)
}

/// The bytes a region has in front of its guest part in a device staging buffer: the held texels' (`held_bytes`) for a conversion that moves the
/// regions, else none. The region's own `buffer_offset` is where the buffer-to-image copy reads and the image-to-buffer copy writes.
pub(super) fn extra_bytes(conv: DepthConv, r: &super::Region) -> u64 {
    if conv.moves() { held_bytes(r) } else { 0 }
}

/// Where the guest's texels of a region are in a device staging buffer: the detile kernel writes them here, the tile kernel reads them from here.
pub(super) fn guest_offset(conv: DepthConv, r: &super::Region) -> u64 {
    r.buffer_offset + extra_bytes(conv, r)
}

/// Converts the words of each of `regions` of `staging` for `conv`, host bytes, `ToHeld` only (a guest sync is on the device). A conversion that
/// keeps the texel size converts in place (`width x height x depth` words of 4 bytes from the region's offset); one that moves the regions (the
/// 16-bit guest) rebuilds `staging` with the held texels (4 a texel, `held_bytes` apart) and gives the regions their new offsets. A conversion
/// that is not word mapped leaves everything alone and returns true; false: the bytes are short, or the way is not served. Cost: one pass over the
/// staged depth words, only for an image held as another conversion.
pub(super) fn convert_regions(conv: DepthConv, way: Way, staging: &mut Vec<u8>, regions: &mut [super::Region]) -> bool {
    if !conv.word_mapped() {
        return true;
    }
    if conv.moves() {
        if way != Way::ToHeld {
            return false;
        }
        let mut out: Vec<u8> = Vec::with_capacity(regions.iter().map(held_bytes).sum::<u64>() as usize);
        let mut at_out = Vec::with_capacity(regions.len());
        for r in regions.iter() {
            let (at, n) = (r.buffer_offset as usize, texels(r) as usize);
            let Some(guest) = staging.get(at..at + 2 * n) else { return false };
            let held = convert(conv, way, guest);
            at_out.push(out.len() as u64);
            out.extend_from_slice(&held);
            out.resize(at_out[at_out.len() - 1] as usize + held_bytes(r) as usize, 0);
        }
        for (r, at) in regions.iter_mut().zip(at_out) {
            r.buffer_offset = at;
        }
        *staging = out;
        return true;
    }
    for r in regions {
        let at = r.buffer_offset as usize;
        let end = at + 4 * texels(r) as usize;
        let Some(words) = staging.get_mut(at..end) else { return false };
        let converted = convert(conv, way, words);
        words.copy_from_slice(&converted);
    }
    true
}

/// The device jobs that convert the words of each of `regions` of a staging buffer at device address `base` (the word-map kernel): the 24-bit
/// guest in place, the 16-bit guest from the guest part (`guest_offset`) to the held texels (`ToHeld`: one output dword a texel) or from the held
/// texels to the guest part (`ToGuest`: one output dword for two texels, `aux` the texels). Empty for an image whose conversion is not word mapped.
pub(super) fn word_jobs(conv: DepthConv, way: Way, base: u64, regions: &[super::Region]) -> Vec<super::super::gpuword::Job> {
    use super::super::gpuword::Mode;
    if !conv.word_mapped() {
        return Vec::new();
    }
    let mode = match (conv, way) {
        (DepthConv::Unorm24InF32, Way::ToHeld) => Mode::D24ToF32,
        (DepthConv::Unorm24InF32, Way::ToGuest) => Mode::F32ToD24,
        (DepthConv::Unorm16InF32, Way::ToHeld) => Mode::U16ToF32,
        (DepthConv::Unorm16InF32, Way::ToGuest) => Mode::F32ToU16,
        (DepthConv::Unorm16InUnorm24, Way::ToHeld) => Mode::U16ToD24,
        (DepthConv::Unorm16InUnorm24, Way::ToGuest) => Mode::D24ToU16,
        (DepthConv::Exact | DepthConv::StencilInCombined, _) => return Vec::new(),
    };
    regions
        .iter()
        .map(|r| {
            let n = texels(r) as u32;
            let (held, guest) = (base + r.buffer_offset, base + guest_offset(conv, r));
            match (conv.moves(), way) {
                (false, _) => super::super::gpuword::Job { src: held, dst: held, count: n, mode, aux: 0 },
                (true, Way::ToHeld) => super::super::gpuword::Job { src: guest, dst: held, count: n, mode, aux: n },
                (true, Way::ToGuest) => super::super::gpuword::Job { src: held, dst: guest, count: n.div_ceil(2), mode, aux: n },
            }
        })
        .collect()
}

/// The named stop of a device that cannot run the word conversion kernel when the words are on the device (`on_device`). None: the transfer can
/// run (an `Exact` image, or a word mapped one; the kernel available where the words are on the device).
pub(super) fn transfer_refusal(conv: DepthConv, on_device: bool) -> Option<&'static str> {
    if on_device && conv.word_mapped() && !super::super::gpuword::available() {
        return Some(super::IMAGE_REFILL_DEPTH_PACKING);
    }
    None
}

/// The format a depth image is planned against for its transfers: the guest's own where the conversion moves the regions (the guest's plane has
/// the guest's texel, 2 bytes; the staged held texels are 4 bytes in [0, 1] and need no range check), else the image's own.
pub(super) fn plan_format(format: vk::Format, conv: DepthConv) -> vk::Format {
    if conv.moves() { guest_of(format, conv) } else { format }
}

/// Which way a guest transfer converts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    /// Guest word to held texel (upload, refill).
    ToHeld,
    /// Held texel to guest word (guest sync).
    ToGuest,
}

/// Converts the depth words of `bytes` (little endian) in place for `conv` in direction `way`; an `Exact` or `StencilInCombined` image is left alone.
/// A guest word of a 24-bit depth has its top byte written as 0 on the way to the guest (`d24_top_byte_zero`, best evidence G391: Vulkan Formats
/// names those 8 bits "unused" and Mesa `u_format` Z24X8_UNORM keeps them 0). For the 16-bit guest the words are 2 bytes in the guest and 4 held:
/// `bytes` is the held side for `ToGuest` (4 a texel in, 2 out) and the guest side for `ToHeld` (2 in, 4 out); `convert` returns the converted
/// bytes. A held 24-bit unorm (`Unorm16InUnorm24`) is the low 24 bits of the word, its top byte 0.
pub fn convert(conv: DepthConv, way: Way, bytes: &[u8]) -> Vec<u8> {
    let Some(bits) = conv.unorm_bits() else { return bytes.to_vec() };
    let guest_bytes = if bits == 16 { 2 } else { 4 };
    match way {
        Way::ToHeld => bytes
            .chunks_exact(guest_bytes)
            .flat_map(|w| {
                let word = if bits == 16 { u32::from(u16::from_le_bytes([w[0], w[1]])) } else { u32::from_le_bytes([w[0], w[1], w[2], w[3]]) };
                if conv.held_is_float() { unorm_to_f32(word, bits).to_le_bytes() } else { rescale(word, 16, 24).to_le_bytes() }
            })
            .collect(),
        Way::ToGuest => bytes
            .chunks_exact(4)
            .flat_map(|w| {
                let c = if conv.held_is_float() {
                    f32_to_unorm(f32::from_le_bytes([w[0], w[1], w[2], w[3]]), bits)
                } else {
                    rescale(u32::from_le_bytes([w[0], w[1], w[2], w[3]]) & 0xFF_FFFF, 24, 16)
                };
                c.to_le_bytes().into_iter().take(guest_bytes).collect::<Vec<u8>>()
            })
            .collect(),
    }
}
