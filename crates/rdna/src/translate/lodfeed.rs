//! LOD statistics feedback of the fixed layout (`Spec::bindless`): what the private LOD_STATS packet (`sceAgcDcbGetLodStats`)
//! answers, the way a PC engine does virtual-texture feedback.
//!
//! The game counts what its textures need through hardware counters: a T# with LOD_HDW_CNT_EN (word 5 bit 25) and a counter bank
//! (word 6 bits 7:0) adds each sample's level to its bank (Mesa `gfx10-rsrc.json` SQ_IMG_RSRC_WORD5.LOD_HDW_CNT_EN and
//! SQ_IMG_RSRC_WORD6.COUNTER_BANK_ID; PAL `gfx10_sq_ko_reg.h` `lod_hdw_cnt_en`, `counter_bank_id`; the game's own reader tests the same
//! bits, eboot 0xac91d5 and 0xac91e9), and the packet GET_LOD_STATS (PAL `gfx9_plus_merged_f32_me_pm4_packets.h`
//! `PM4_ME_GET_LOD_STATS`, IT 0x8E) hands the banks to memory, where the game reads one 8-byte entry per bank at `0x40 + 8 * bank`
//! (eboot 0xac91ff): the finest level sampled in bits 56..59 (15: none) and a count in bits 32..55 (eboot 0xac9209 to 0xac9217).
//!
//! Here a translated sample on a counted T# (`Spec::lod_stats`, set by the engine only where the device offers what this needs,
//! `LodOffer`) adds to one device buffer, the frame's feedback buffer ([`FEED_DWORDS`] dwords, its address in the stage's SGPR data,
//! [`super::lod_feed_offset`]): per bank the finest level (an atomic minimum, 15 at rest), and per bank eight count slots (an atomic add
//! by the subgroup's lanes together). One kernel ([`lod_resolve_kernel`]) at the packet turns the buffer into the game's entries and
//! resets it.
//!
//! What native does and does not do (owner standard G268): the level is the card's own level selection, never a copy of AMD's LOD
//! hardware. An implicit-LOD sample without bias asks the card (`OpImageQueryLod`, Vulkan "LOD Query"); a biased or explicit-LOD sample
//! follows the Vulkan "LOD Operation" and "Image Level(s) Selection" chain with the values the engine itself gave the sampler and the
//! view; a gradient sample is shader math that would copy the hardware's footprint formula and is a named refusal
//! ([`name::GRADIENT`]). What no source defines stays a named refusal, never a zero.

use super::mem::{lod_coord, lod_count_slot};
use super::{e, ImageDim, Stage, R, T};
use crate::Inst;
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Instruction, Operand};
use rspirv::spirv::{self, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, FunctionControl, GlslStd450Op as GLOp, SelectionControl, StorageClass, Word};

/// Counter banks (T# word 6 bits 7:0).
pub const FEED_BANKS: u32 = 256;
/// Count slots of a bank (`LOD_COUNT_SLOTS`: a subgroup adds to the slot its position selects, the kernel sums them).
pub const FEED_SLOTS: u32 = super::LOD_COUNT_SLOTS;
/// Dword of the first bank's finest level (15 at rest).
pub const FEED_MIPS_AT: u32 = 0;
/// Dword of slot 0 of bank 0 (slot `s` of bank `b` is `FEED_COUNTS_AT + 256 * s + b`).
pub const FEED_COUNTS_AT: u32 = FEED_BANKS;
/// Dword of the first overflow word: bit `b % 32` of word `b / 32` is set when a count slot of bank `b` wrapped past 2^32.
pub const FEED_OVERFLOW_AT: u32 = FEED_COUNTS_AT + FEED_BANKS * FEED_SLOTS;
/// Dword of the taint word (bits: [`TAINT_NEAREST_TIE`]).
pub const FEED_TAINT_AT: u32 = FEED_OVERFLOW_AT + FEED_BANKS / 32;
/// Dwords and bytes of the feedback buffer.
pub const FEED_DWORDS: u32 = FEED_TAINT_AT + 1;
pub const FEED_BYTES: u64 = 4 * FEED_DWORDS as u64;
/// The finest-level value of a bank nobody sampled (the game's own reading: 15 is "not sampled", eboot 0xac5baf).
pub const NO_MIP: u32 = 15;
/// The largest count the game tells apart: it clamps at 0xFFFFFF itself (eboot 0xac5c53), so a larger value is one value.
pub const COUNT_MAX: u32 = 0xFF_FFFF;
/// The game's buffer: a 0x40 byte header (never read by the game, never written here), then one 8-byte entry per bank.
pub const GAME_HEADER_BYTES: u64 = 0x40;
pub const GAME_ENTRY_BYTES: u64 = 8;
pub const GAME_BYTES: u64 = GAME_HEADER_BYTES + GAME_ENTRY_BYTES * FEED_BANKS as u64;
/// The taint bit a lane sets when its sample's level is a tie the sampler's nearest rule leaves to the device
/// ([`name::NEAREST_TIE`]).
pub const TAINT_NEAREST_TIE: u32 = 1;
/// The refusal ring entry the resolve kernel appends when the interval is tainted on the device (`extra`: the taint bits).
pub const CODE_LOD_STATS_TAINT: u32 = 43;

/// Info word of an image resource (dword 0 of its info block; one dword of each entry of an image table from
/// [`super::lod_info_offset`]): bit 31 counting enabled ([`super::LOD_INFO_ENABLED`]), bits 0..7 the bank, bits 8..11 the view's level
/// count minus one, bits 12..23 the view's minimum LOD in 1/256 (T# MIN_LOD, 4.8 fixed point).
pub const INFO_BANK_MASK: u32 = 0xFF;
pub const INFO_LEVELS_SHIFT: u32 = 8;
pub const INFO_MIN_LOD_SHIFT: u32 = 12;

/// The info word of a counted image (see [`INFO_BANK_MASK`]): `levels` is the view's level count (1 to 15), `min_lod` its T# MIN_LOD.
pub fn info_word(bank: u32, levels: u32, min_lod: u32) -> u32 {
    super::LOD_INFO_ENABLED | ((min_lod & 0xFFF) << INFO_MIN_LOD_SHIFT) | (((levels.max(1) - 1) & 0xF) << INFO_LEVELS_SHIFT) | (bank & INFO_BANK_MASK)
}

/// The info block of a sampler resource (dwords 0..3 of its info block): the sampler's LOD bias, minimum and maximum LOD and the
/// device's largest sampler LOD bias magnitude `M` as the engine gave them to the `VkSampler` (`mipLodBias`, `minLod`, `maxLod`,
/// `maxSamplerLodBias`), and in bit 31 of the last word whether the sampler's mipmap mode is NEAREST.
pub fn sampler_info(bias: f32, min_lod: f32, max_lod: f32, max_bias: f32, nearest: bool) -> [u32; 4] {
    [bias.to_bits(), min_lod.to_bits(), max_lod.to_bits(), (max_bias.abs().to_bits() & 0x7FFF_FFFF) | (u32::from(nearest) << 31)]
}

/// Named refusals of this rule. A CPU name is noted by the draw or dispatch that binds the counted T# (the packet then writes
/// nothing for the interval); a GPU name comes through the refusal ring.
pub mod name {
    /// The gradient sample forms (`image_sample_d`, `_cd`): the level is the hardware's own footprint math; a shader copy is not native
    /// and Vulkan leaves the footprint scale factor to the device (Vulkan "Scale Factor": between the larger axis and sqrt(2) times
    /// the sum), so no shader can know the card's.
    pub const GRADIENT: &str = "lod_stats_gradient_unproven";
    /// A gather (`image_gather4*`).
    pub const GATHER: &str = "lod_stats_gather_unproven";
    /// A depth comparison sample (`image_sample_c*`, also the emulated comparison on a colour image).
    pub const COMPARE: &str = "lod_stats_compare_unproven";
    /// A sample of a multisampled image.
    pub const MSAA: &str = "lod_stats_msaa_unproven";
    /// `image_get_lod`.
    pub const GET_LOD: &str = "lod_stats_get_lod_unproven";
    /// `image_load*`, `image_store*` and `image_atomic*` on a counted T#.
    pub const LOAD: &str = "lod_stats_load_unproven";
    pub const STORE: &str = "lod_stats_store_unproven";
    pub const ATOMIC: &str = "lod_stats_atomic_unproven";
    /// A sample with a minimum-LOD clamp operand (`image_sample_cl*`): the translator does not apply it, so the level read is not the guest's.
    pub const LOD_CLAMP: &str = "lod_stats_lod_clamp_unproven";
    /// An implicit-LOD sample outside a pixel stage: the translation reads level 0 there, the hardware's quad derivatives are not
    /// the engine's.
    pub const IMPLICIT_OUTSIDE_PIXEL: &str = "lod_stats_implicit_outside_pixel_unproven";
    /// A nearest mipmap mode whose chosen level is a tie (fraction exactly one half): Vulkan leaves `nearest()` to the device there.
    pub const NEAREST_TIE: &str = "lod_stats_nearest_tie_unproven";
    /// A counted T# whose BASE_LEVEL is not 0: whether the counter is absolute or relative to the base is in no source.
    pub const BASE_LEVEL: &str = "lod_stats_base_level_unproven";
    /// A counted view of 16 or more levels: the game's field holds 0 to 14 and reads 15 as none.
    pub const LEVEL_15: &str = "lod_stats_level_15_unrepresentable";
    /// A counted T# whose MIN_LOD has a fraction, read through a biased or explicit-LOD sample: Vulkan lets the device take the view's
    /// minimum LOD as the float or as its integer.
    pub const VIEW_MIN_LOD_FRACTION: &str = "lod_stats_view_min_lod_fraction_unproven";
    /// A counted T# of an image table entry past the table's first 64 (no info word of its own).
    pub const TABLE_OVERFLOW: &str = "lod_stats_table_overflow_unproven";
    /// A T# or S# the CPU cannot see (a shader wrote it): whether it counts, and with what sampler, is not known.
    pub const TSHARP_GPU_RESOLVED: &str = "lod_stats_tsharp_gpu_resolved";
    pub const SSHARP_GPU_RESOLVED: &str = "lod_stats_ssharp_gpu_resolved";
    /// A stage that binds a counted T# was translated without the fixed layout's feedback (a stage of another form).
    pub const FORM_NOT_FIXED: &str = "lod_stats_form_not_fixed";
    /// A counted T# read by a handled form of a dispatch on a queue that is not the graphics queue: PAL defines GET_LOD_STATS only for the
    /// graphics engine (`gfx9_plus_merged_f32_me_pm4_packets.h`; the compute engine's header has no such packet), and no source orders the
    /// counting of an asynchronous queue's dispatch against it, so the interval is named, never counted as exact.
    pub const OTHER_QUEUE: &str = "lod_stats_other_queue_unordered";
    /// The device does not offer what the feedback needs (`LodOffer`).
    pub const SUBGROUP_NOT_OFFERED: &str = "lod_stats_subgroup_not_offered";
    /// The packet's interval, reset count, force bit or report bit is not one the source gives a meaning.
    pub const FLAGS: &str = "lod_stats_flags_unproven";
    pub const BUFFER_UNALIGNED: &str = "lod_stats_buffer_unaligned";
    pub const BUFFER_TOO_SMALL: &str = "lod_stats_buffer_too_small";
    pub const BUFFER_UNPLACED: &str = "lod_stats_buffer_unplaced";
    /// The engine made no feedback buffer or resolve kernel, or has no refusal ring to name a device taint.
    pub const UNAVAILABLE: &str = "lod_stats_unavailable";
}

/// What a sampling or image instruction is to the LOD feedback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LodForm {
    /// Not an image instruction the counter has a rule for (or no image).
    NotImage,
    /// Implicit LOD, no bias, in a pixel stage: the card's own `OpImageQueryLod`.
    Implicit,
    /// Implicit LOD with the bias operand (pixel stage).
    ImplicitBias,
    /// An explicit LOD operand (`image_sample_l`).
    Explicit,
    /// LOD zero (`image_sample_lz`).
    ExplicitZero,
    /// A named refusal (see [`name`]).
    Refused(&'static str),
}

impl LodForm {
    /// Whether the translation emits the feedback after this instruction.
    pub fn handled(self) -> bool {
        matches!(self, LodForm::Implicit | LodForm::ImplicitBias | LodForm::Explicit | LodForm::ExplicitZero)
    }
}

/// The form of instruction `name` in a stage of kind `stage` on an image of the dimension `msaa` says. One table for the translator and
/// the runtime (which names a counted T# a refused form reads). Cost: a few string tests, once per instruction when a stage is prepared.
pub fn lod_form(name: &str, stage: Stage, msaa: bool) -> LodForm {
    if let Some(rest) = name.strip_prefix("image_sample") {
        let mods: Vec<&str> = rest.split('_').filter(|s| !s.is_empty()).collect();
        let has = |m: &str| mods.contains(&m);
        return if msaa {
            LodForm::Refused(self::name::MSAA)
        } else if has("c") {
            LodForm::Refused(self::name::COMPARE)
        } else if has("d") || has("cd") {
            LodForm::Refused(self::name::GRADIENT)
        } else if has("cl") {
            LodForm::Refused(self::name::LOD_CLAMP)
        } else if has("l") {
            LodForm::Explicit
        } else if has("lz") {
            LodForm::ExplicitZero
        } else if stage != Stage::Fragment {
            LodForm::Refused(self::name::IMPLICIT_OUTSIDE_PIXEL)
        } else if has("b") {
            LodForm::ImplicitBias
        } else {
            LodForm::Implicit
        };
    }
    if name.starts_with("image_gather4") {
        return LodForm::Refused(self::name::GATHER);
    }
    if name == "image_get_lod" {
        return LodForm::Refused(self::name::GET_LOD);
    }
    if name.starts_with("image_load") {
        return LodForm::Refused(self::name::LOAD);
    }
    if name.starts_with("image_store") {
        return LodForm::Refused(self::name::STORE);
    }
    if name.starts_with("image_atomic") {
        return LodForm::Refused(self::name::ATOMIC);
    }
    LodForm::NotImage
}

/// Whether the translation of this code carries the feedback: some instruction is a handled form.
pub fn has_handled_form(code: &[Inst], stage: Stage) -> bool {
    code.iter().any(|i| i.name().is_some_and(|n| lod_form(n, stage, false).handled()))
}

/// What the device offers the feedback (Vulkan features and properties: `VkPhysicalDeviceFeatures::fragmentStoresAndAtomics` and
/// `vertexPipelineStoresAndAtomics`, `VkPhysicalDeviceSubgroupProperties::supportedStages` and `supportedOperations`). No decision
/// is keyed to a card, a vendor or a driver: a device that does not offer a stage's needs gets no feedback in that stage kind and
/// the named stop [`name::SUBGROUP_NOT_OFFERED`], never a silent zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LodOffer {
    /// `VkSubgroupFeatureFlags` BASIC, BALLOT and ARITHMETIC are all in `supportedOperations`.
    pub subgroup_ops: bool,
    /// The stage kinds (vertex, fragment, compute) in `supportedStages`.
    pub subgroup_stages: [bool; 3],
    /// Stores and atomics in the stage kind's shaders: `vertexPipelineStoresAndAtomics`, `fragmentStoresAndAtomics`, compute always.
    pub stores: [bool; 3],
    /// 64-bit integers and buffer device addresses (the fixed layout's own needs).
    pub addresses: bool,
}

impl LodOffer {
    /// The offer of a stage kind (`Stage::Vertex`, `Fragment`, `Compute`).
    pub fn of(&self, stage: Stage) -> bool {
        let k = stage_kind(stage);
        self.addresses && self.subgroup_ops && self.subgroup_stages[k] && self.stores[k]
    }

    /// The offer of each stage kind (vertex, fragment, compute): what [`LodOffer::of`] answers, as the engine's modes hold it.
    pub fn stages(&self) -> [bool; 3] {
        [Stage::Vertex, Stage::Fragment, Stage::Compute].map(|s| self.of(s))
    }

    /// The offer that answers `of` as `stages` says for each stage kind and nothing else (the device's raw facts are not kept: only what
    /// they offer to each stage kind decides the translation, so only that is in the engine's modes and in the store key).
    pub fn of_stages(stages: [bool; 3]) -> LodOffer {
        LodOffer { subgroup_ops: true, subgroup_stages: stages, stores: [true; 3], addresses: true }
    }
}

/// Index of a stage kind in [`LodOffer`]'s arrays.
pub fn stage_kind(stage: Stage) -> usize {
    match stage {
        Stage::Vertex => 0,
        Stage::Fragment => 1,
        Stage::Compute => 2,
    }
}

/// The finest level a sample reads from a level of detail the engine's sampler and view give it (Vulkan, "LOD Operation" and "Image
/// Level(s) Selection"): the sampler's minimum and maximum LOD clamp `lambda`, the view's `levels - 1` (`q`) and its minimum LOD clamp
/// the level `d`; with a LINEAR mipmap mode the finest level read is `floor(d)`, with NEAREST `floor(d + 0.5)`, and a `d` whose fraction
/// is exactly one half is left to the device (`Err`, [`name::NEAREST_TIE`]). The shader emits the same arithmetic ([`after_sample`]).
pub fn finest_level(lambda: f32, min_lod: f32, max_lod: f32, q: u32, view_min_lod: f32, nearest: bool) -> Result<u32, &'static str> {
    let l = lambda.clamp(min_lod, max_lod);
    let d = l.clamp(0.0, q as f32).max(view_min_lod);
    if nearest {
        if d.fract() == 0.5 {
            return Err(name::NEAREST_TIE);
        }
        Ok((d + 0.5).floor() as u32)
    } else {
        Ok(d.floor() as u32)
    }
}

/// The high dword of a bank's entry in the game's buffer (bits 56..59 the level, bits 32..55 the count; bits 60..63 are kept as they
/// were, the low dword is never written): the kernel's own arithmetic. `sum` is the bank's count over its slots, `overflow` that a slot
/// wrapped (the true count is over 2^32: the game's clamp makes it 0xFFFFFF), `mip` the bank's level (15: none).
pub fn entry_high_word(old: u32, mip: u32, sum: u64, overflow: bool) -> u32 {
    let count = if overflow { COUNT_MAX } else { sum.min(u64::from(COUNT_MAX)) as u32 };
    let (mip, count) = if count == 0 || mip >= NO_MIP { (NO_MIP, 0) } else { (mip, count) };
    (old & 0xF000_0000) | (mip << 24) | count
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The shader side
// ---------------------------------------------------------------------------------------------------------------------------------

/// The feedback after a sample of a counted T#: the finest level read and one count, into the frame's feedback buffer. `form` is a
/// handled form (`LodForm::handled`); `bias` and `lod` are the instruction's raw operand dwords. Emitted in the block of the sample
/// (the implicit-LOD query needs the sample's quad), then guarded: only an active, non-helper invocation whose T# counts does anything.
/// Cost per sample when the T# does not count: one info-word load, one test. Counted: one `OpImageQueryLod` (implicit) or about 12 ALU
/// operations (chain), a subgroup reduction, and at most one atomic minimum and one atomic add per subgroup and bank.
#[allow(clippy::too_many_arguments)]
pub(super) fn after_sample(tr: &mut T, ins: &Inst, simg: Word, coord: Word, rdim: ImageDim, form: LodForm, bias: Option<Word>, lod: Option<Word>) -> R<()> {
    let Some(&(r, smp)) = tr.plan.inst_res.get(&ins.pc) else { return Ok(()) };
    let (u, f, bt) = (tr.t.u32, tr.t.f32, tr.t.bool_);
    // The image's info word: its own block, or the entry of its table the lane selects.
    let (info, in_table) = match tr.image_tables.get(&r).copied() {
        Some(pc) => {
            let ov = *tr.table_offsets.get(&pc).ok_or_else(|| format!("{:#x}: image table load {pc:#x} not translated", ins.pc))?;
            let off = e(tr.b.load(u, None, ov, None, []))?;
            let k5 = tr.u(5);
            let raw = e(tr.b.shift_right_logical(u, None, off, k5))?;
            let len = tr.u(super::IMAGE_TABLE_LEN);
            let inr = e(tr.b.u_less_than(bt, None, raw, len))?;
            let zero = tr.u(0);
            let at = e(tr.b.select(u, None, inr, raw, zero))?;
            let base = tr.u(super::lod_info_offset(tr.plan) + super::IMAGE_TABLE_LEN * super::table_slot(tr.plan, r));
            let i = e(tr.b.i_add(u, None, base, at))?;
            let i = tr.sgpr_index(i)?;
            (tr.sgpr_raw(i)?, Some(inr))
        }
        None => (tr.res_info(r, 0)?, None),
    };
    let ken = tr.u(super::LOD_INFO_ENABLED);
    let enabled = e(tr.b.u_greater_than_equal(bt, None, info, ken))?;
    // The finest level read, view-relative (the view starts at the T#'s level 0: a counted T# with another BASE_LEVEL is refused on the
    // CPU, `name::BASE_LEVEL`), as a float already floored, and whether the level is a nearest tie.
    let zero_f = tr.f(0.0);
    let (level, tie) = match form {
        LodForm::Implicit => {
            // Vulkan "LOD Query": OpImageQueryLod returns the level the card would read in x (d_l - level_base). The finest level read is its floor
            // in both mipmap modes: LINEAR reads floor(d_l) and the next, NEAREST reads d_l itself.
            let c = lod_coord(tr, coord, rdim)?;
            let q = e(tr.b.image_query_lod(tr.t.v2f, None, simg, c))?;
            let x = e(tr.b.composite_extract(f, None, q, [0]))?;
            let x = tr.glsl2(f, GLOp::FMax, x, zero_f)?;
            (tr.glsl1(f, GLOp::Floor, x)?, None)
        }
        LodForm::ImplicitBias | LodForm::Explicit | LodForm::ExplicitZero => {
            let Some(smp) = smp else { return Ok(()) };
            // The engine's own sampler and view values (not the S#'s or T#'s bits through any hardware formula).
            let mut sw = [0; 4];
            for (k, w) in sw.iter_mut().enumerate() {
                *w = tr.res_info(smp, k as u32)?;
            }
            let sb = e(tr.b.bitcast(f, None, sw[0]))?;
            let min_lod = e(tr.b.bitcast(f, None, sw[1]))?;
            let max_lod = e(tr.b.bitcast(f, None, sw[2]))?;
            let k7f = tr.u(0x7FFF_FFFF);
            let mw = e(tr.b.bitwise_and(u, None, sw[3], k7f))?;
            let max_bias = e(tr.b.bitcast(f, None, mw))?;
            let k31 = tr.u(31);
            let nearest_bit = e(tr.b.shift_right_logical(u, None, sw[3], k31))?;
            let zero_u = tr.u(0);
            let nearest = e(tr.b.i_not_equal(bt, None, nearest_bit, zero_u))?;
            let neg_max = e(tr.b.f_negate(f, None, max_bias))?;
            // clamp(x, -M, M): the device's sampler LOD bias limit (`maxSamplerLodBias`) of Vulkan "LOD Operation".
            let clamp_bias = |tr: &mut T, x: Word| tr.glsl3(f, GLOp::FClamp, x, neg_max, max_bias);
            let lambda = match form {
                LodForm::ImplicitBias => {
                    // Vulkan "LOD Query" y: lambda' with the sampler's bias; the shader's bias replaces it by clamp(sb + b) (LOD Operation:
                    // lambda' = lambda_base + clamp(sampler bias + shader bias, -M, M)).
                    let c = lod_coord(tr, coord, rdim)?;
                    let q = e(tr.b.image_query_lod(tr.t.v2f, None, simg, c))?;
                    let y = e(tr.b.composite_extract(f, None, q, [1]))?;
                    let b = match bias {
                        Some(b) => tr.to_f(b)?,
                        None => zero_f,
                    };
                    let with_sampler = clamp_bias(tr, sb)?;
                    let sum = e(tr.b.f_add(f, None, sb, b))?;
                    let with_both = clamp_bias(tr, sum)?;
                    let base = e(tr.b.f_sub(f, None, y, with_sampler))?;
                    e(tr.b.f_add(f, None, base, with_both))?
                }
                _ => {
                    // Explicit LOD: lambda' = lod + clamp(sampler bias, -M, M).
                    let l = match (form, lod) {
                        (LodForm::Explicit, Some(l)) => tr.to_f(l)?,
                        _ => zero_f,
                    };
                    let cs = clamp_bias(tr, sb)?;
                    e(tr.b.f_add(f, None, l, cs))?
                }
            };
            // lambda = clamp(lambda', minLod, maxLod); d = max(clamp(lambda, 0, q), view minLod).
            let lam = tr.glsl3(f, GLOp::FClamp, lambda, min_lod, max_lod)?;
            let k8 = tr.u(INFO_LEVELS_SHIFT);
            let k15 = tr.u(0xF);
            let qs = e(tr.b.shift_right_logical(u, None, info, k8))?;
            let qm = e(tr.b.bitwise_and(u, None, qs, k15))?;
            let qf = e(tr.b.convert_u_to_f(f, None, qm))?;
            let dq = tr.glsl3(f, GLOp::FClamp, lam, zero_f, qf)?;
            let k12 = tr.u(INFO_MIN_LOD_SHIFT);
            let kfff = tr.u(0xFFF);
            let vs = e(tr.b.shift_right_logical(u, None, info, k12))?;
            let vm = e(tr.b.bitwise_and(u, None, vs, kfff))?;
            let vmf = e(tr.b.convert_u_to_f(f, None, vm))?;
            let inv = tr.f(1.0 / 256.0);
            let vmin = e(tr.b.f_mul(f, None, vmf, inv))?;
            let d = tr.glsl2(f, GLOp::FMax, dq, vmin)?;
            let half = tr.f(0.5);
            let rounded = e(tr.b.f_add(f, None, d, half))?;
            let near = tr.glsl1(f, GLOp::Floor, rounded)?;
            let lin = tr.glsl1(f, GLOp::Floor, d)?;
            let level = e(tr.b.select(f, None, nearest, near, lin))?;
            let fr = tr.glsl1(f, GLOp::Fract, d)?;
            let at_half = e(tr.b.f_ord_equal(bt, None, fr, half))?;
            let tie = e(tr.b.logical_and(bt, None, nearest, at_half))?;
            (level, Some(tie))
        }
        LodForm::NotImage | LodForm::Refused(_) => return Ok(()),
    };
    let mip = e(tr.b.convert_f_to_u(u, None, level))?;
    let kff = tr.u(INFO_BANK_MASK);
    let bank = e(tr.b.bitwise_and(u, None, info, kff))?;
    let act = tr.active()?;
    let mut cond = e(tr.b.logical_and(bt, None, enabled, act))?;
    if let Some(inr) = in_table {
        cond = e(tr.b.logical_and(bt, None, cond, inr))?;
    }
    if tr.spec.stage == Stage::Fragment {
        // Vulkan "Helper Invocations": a helper invocation's stores and atomics have no effect, so it counts nothing either way; the lane is
        // skipped here too so that its subgroup reduction holds only the lanes that count.
        let hv = match tr.helper_var {
            Some(v) => v,
            None => {
                let v = tr.input(bt, Some(BuiltIn::HelperInvocation), None);
                tr.helper_var = Some(v);
                v
            }
        };
        let h = e(tr.b.load(bt, None, hv, None, []))?;
        let nh = e(tr.b.logical_not(bt, None, h))?;
        cond = e(tr.b.logical_and(bt, None, cond, nh))?;
    }
    let slot = lod_count_slot(tr)?;
    let off = super::lod_feed_offset(tr.plan);
    tr.guarded(cond, &mut |tr| {
        let (u64t, p32) = (tr.t.u64, tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, tr.t.u32));
        let lo = tr.sgpr_data(off)?;
        let hi = tr.sgpr_data(off + 1)?;
        let lo64 = e(tr.b.u_convert(u64t, None, lo))?;
        let hi64 = e(tr.b.u_convert(u64t, None, hi))?;
        let k32 = tr.u64c(32);
        let hi64 = e(tr.b.shift_left_logical(u64t, None, hi64, k32))?;
        let feed = e(tr.b.bitwise_or(u64t, None, lo64, hi64))?;
        let z64 = tr.u64c(0);
        let present = e(tr.b.i_not_equal(bt, None, feed, z64))?;
        tr.guarded(present, &mut |tr| {
            tr.b.capability(Capability::GroupNonUniform);
            tr.b.capability(Capability::GroupNonUniformBallot);
            tr.b.capability(Capability::GroupNonUniformArithmetic);
            let sg = tr.u(spirv::Scope::Subgroup as u32);
            let scope = tr.u(spirv::Scope::Device as u32);
            let sem = tr.u(0);
            let k256 = tr.u(FEED_BANKS);
            // The pointer of dword `d` of the feedback buffer.
            let at = |tr: &mut T, d: Word| -> R<Word> {
                let d64 = e(tr.b.u_convert(u64t, None, d))?;
                let k2 = tr.u64c(2);
                let by = e(tr.b.shift_left_logical(u64t, None, d64, k2))?;
                let a = e(tr.b.i_add(u64t, None, feed, by))?;
                e(tr.b.convert_u_to_ptr(p32, None, a))
            };
            let first = e(tr.b.group_non_uniform_broadcast_first(u, None, sg, bank))?;
            let same = e(tr.b.i_equal(bt, None, bank, first))?;
            let count_at = e(tr.b.i_add(u, None, bank, k256))?;
            let off_slot = e(tr.b.i_mul(u, None, slot, k256))?;
            let count_at = e(tr.b.i_add(u, None, count_at, off_slot))?;
            // The bank's finest level, only when finer than the one held (banks only get finer between resets, so a stale read costs an
            // atomic at most).
            let store_min = |tr: &mut T, d: Word, m: Word| -> R<()> {
                let p = at(tr, d)?;
                let (ma, ops) = (Some(spirv::MemoryAccess::ALIGNED), [Operand::LiteralBit32(4)]);
                let held = e(tr.b.load(u, None, p, ma, ops))?;
                let finer = e(tr.b.u_greater_than(bt, None, held, m))?;
                tr.guarded(finer, &mut |tr| {
                    e(tr.b.atomic_u_min(u, None, p, scope, sem, m))?;
                    Ok(())
                })
            };
            // The count: the atomic add, and a wrap past 2^32 sets the bank's overflow bit.
            let add_count = |tr: &mut T, n: Word| -> R<()> {
                let p = at(tr, count_at)?;
                let old = e(tr.b.atomic_i_add(u, None, p, scope, sem, n))?;
                let sum = e(tr.b.i_add(u, None, old, n))?;
                let wrapped = e(tr.b.u_less_than(bt, None, sum, old))?;
                tr.guarded(wrapped, &mut |tr| {
                    let k5 = tr.u(5);
                    let k31 = tr.u(31);
                    let one = tr.u(1);
                    let w = e(tr.b.shift_right_logical(u, None, bank, k5))?;
                    let o = tr.u(FEED_OVERFLOW_AT);
                    let wd = e(tr.b.i_add(u, None, o, w))?;
                    let p = at(tr, wd)?;
                    let bi = e(tr.b.bitwise_and(u, None, bank, k31))?;
                    let bit = e(tr.b.shift_left_logical(u, None, one, bi))?;
                    e(tr.b.atomic_or(u, None, p, scope, sem, bit))?;
                    Ok(())
                })
            };
            // Lanes of the subgroup on its first bank (usually all): one lane adds for them.
            tr.guarded(same, &mut |tr| {
                let one = tr.u(1);
                let mm = e(tr.b.group_non_uniform_u_min(u, None, sg, spirv::GroupOperation::Reduce, mip, None))?;
                let n = e(tr.b.group_non_uniform_i_add(u, None, sg, spirv::GroupOperation::Reduce, one, None))?;
                let el = e(tr.b.group_non_uniform_elect(bt, None, sg))?;
                tr.guarded(el, &mut |tr| {
                    store_min(tr, bank, mm)?;
                    add_count(tr, n)
                })
            })?;
            let other = e(tr.b.logical_not(bt, None, same))?;
            tr.guarded(other, &mut |tr| {
                let one = tr.u(1);
                store_min(tr, bank, mip)?;
                add_count(tr, one)
            })?;
            // A tie of the nearest rule (device-defined): the interval is named tainted on the device.
            if let Some(tie) = tie {
                tr.guarded(tie, &mut |tr| {
                    let t = tr.u(FEED_TAINT_AT);
                    let p = at(tr, t)?;
                    let bit = tr.u(TAINT_NEAREST_TIE);
                    e(tr.b.atomic_or(u, None, p, scope, sem, bit))?;
                    Ok(())
                })?;
            }
            Ok(())
        })
    })
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The resolve kernel
// ---------------------------------------------------------------------------------------------------------------------------------

/// Invocations of the resolve kernel: one workgroup, one invocation for each bank.
pub const KERNEL_LOCAL_SIZE: u32 = FEED_BANKS;
/// Push constant dwords of the resolve kernel: `{game address lo, hi, feed address lo, hi, write, ring address lo, hi, ring detail}`.
pub const KERNEL_PC_DWORDS: u32 = 8;

/// The kernel run at each LOD_STATS packet that is untainted on the CPU (`write` 1) or tainted (`write` 0: reset only): for each bank
/// it writes the high dword of the game's entry ([`entry_high_word`]) from the feedback buffer, then resets the buffer (levels to 15,
/// counts, overflow bits and the taint word to 0). When the device set the taint word and the packet would write, nothing is written and
/// invocation 0 appends one entry to the refusal ring at `ring` (code [`CODE_LOD_STATS_TAINT`], `extra` the taint bits, `detail` the push
/// constant), unless `ring` is 0. One workgroup: the reads of the shared words (taint, overflow) are ordered before the resets by one
/// control barrier. Cost: 256 invocations, about 10 loads and 11 stores each, once per packet.
pub fn lod_resolve_kernel() -> Vec<u32> {
    build_kernel().expect("lod resolve kernel")
}

fn build_kernel() -> Result<Vec<u32>, rspirv::dr::Error> {
    let lit = Operand::LiteralBit32;
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.capability(Capability::Int64);
    b.capability(Capability::PhysicalStorageBufferAddresses);
    b.extension("SPV_KHR_physical_storage_buffer");
    b.memory_model(spirv::AddressingModel::PhysicalStorageBuffer64, spirv::MemoryModel::GLSL450);
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let u64t = b.type_int(64, 0);
    let v3 = b.type_vector(u32t, 3);
    let p_dev = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u32t);
    let pc = b.type_struct(vec![u32t; KERNEL_PC_DWORDS as usize]);
    b.decorate(pc, Decoration::Block, []);
    for k in 0..KERNEL_PC_DWORDS {
        b.member_decorate(pc, k, Decoration::Offset, [lit(4 * k)]);
    }
    let p_pc = b.type_pointer(None, StorageClass::PushConstant, pc);
    let p_pcu = b.type_pointer(None, StorageClass::PushConstant, u32t);
    let p_in = b.type_pointer(None, StorageClass::Input, v3);
    let lid_v = {
        let id = b.id();
        b.module_mut().types_global_values.push(Instruction::new(spirv::Op::Variable, Some(p_in), Some(id), vec![Operand::StorageClass(StorageClass::Input)]));
        id
    };
    b.decorate(lid_v, Decoration::BuiltIn, [Operand::BuiltIn(BuiltIn::LocalInvocationId)]);
    let pcv = {
        let id = b.id();
        b.module_mut().types_global_values.push(Instruction::new(spirv::Op::Variable, Some(p_pc), Some(id), vec![Operand::StorageClass(StorageClass::PushConstant)]));
        id
    };
    let c = |b: &mut Builder, v: u32| b.constant_bit32(u32t, v);
    let (c0, c1, c2, c3, c5, c31) = (c(&mut b, 0), c(&mut b, 1), c(&mut b, 2), c(&mut b, 3), c(&mut b, 5), c(&mut b, 31));
    let c15 = c(&mut b, NO_MIP);
    let c24 = c(&mut b, 24);
    let ckeep = c(&mut b, 0xF000_0000);
    let cmax = c(&mut b, COUNT_MAX);
    let c43 = c(&mut b, CODE_LOD_STATS_TAINT);
    let ctaint = c(&mut b, FEED_TAINT_AT);
    let covf = c(&mut b, FEED_OVERFLOW_AT);
    let cgame = c(&mut b, (GAME_HEADER_BYTES + 4) as u32);
    let (c32_64, c4_64) = (b.constant_bit64(u64t, 32), b.constant_bit64(u64t, 4));
    let cmax64 = b.constant_bit64(u64t, u64::from(COUNT_MAX));
    let scope_dev = c1;
    let scope_wg = c2;
    let sem_none = c0;
    // AcquireRelease | UniformMemory | WorkgroupMemory: the reads before the barrier are done before the resets after it.
    let sem_bar = c(&mut b, 0x8 | 0x40 | 0x100);
    let fty = b.type_function(void, []);
    let f = b.begin_function(void, None, FunctionControl::NONE, fty)?;
    b.begin_block(None)?;
    let l = b.load(v3, None, lid_v, None, [])?;
    let bank = b.composite_extract(u32t, None, l, [0])?;
    let pc_at = |b: &mut Builder, k: u32| -> Result<Word, rspirv::dr::Error> {
        let kc = b.constant_bit32(u32t, k);
        let p = b.access_chain(p_pcu, None, pcv, [kc])?;
        b.load(u32t, None, p, None, [])
    };
    let addr64 = |b: &mut Builder, lo: Word, hi: Word| -> Result<Word, rspirv::dr::Error> {
        let lo64 = b.u_convert(u64t, None, lo)?;
        let hi64 = b.u_convert(u64t, None, hi)?;
        let hi64 = b.shift_left_logical(u64t, None, hi64, c32_64)?;
        b.bitwise_or(u64t, None, lo64, hi64)
    };
    let (glo, ghi) = (pc_at(&mut b, 0)?, pc_at(&mut b, 1)?);
    let game = addr64(&mut b, glo, ghi)?;
    let (flo, fhi) = (pc_at(&mut b, 2)?, pc_at(&mut b, 3)?);
    let feed = addr64(&mut b, flo, fhi)?;
    let write = pc_at(&mut b, 4)?;
    let (rlo, rhi) = (pc_at(&mut b, 5)?, pc_at(&mut b, 6)?);
    let ring = addr64(&mut b, rlo, rhi)?;
    let detail = pc_at(&mut b, 7)?;
    let c2_64 = b.constant_bit64(u64t, 2);
    // The pointer of dword `d` (a 32-bit index) of the feedback buffer.
    let feed_ptr = |b: &mut Builder, d: Word| -> Result<Word, rspirv::dr::Error> {
        let d64 = b.u_convert(u64t, None, d)?;
        let by = b.shift_left_logical(u64t, None, d64, c2_64)?;
        let a = b.i_add(u64t, None, feed, by)?;
        b.convert_u_to_ptr(p_dev, None, a)
    };
    let aligned = || (Some(spirv::MemoryAccess::ALIGNED), [lit(4)]);
    // Reads, before the barrier: the taint word, the bank's level, its overflow bit and the sum of its count slots.
    let (ma, mo) = aligned();
    let taint_p = feed_ptr(&mut b, ctaint)?;
    let taint = b.load(u32t, None, taint_p, ma, mo)?;
    let (ma, mo) = aligned();
    let mip_p = feed_ptr(&mut b, bank)?;
    let mip = b.load(u32t, None, mip_p, ma, mo)?;
    let word_i = b.shift_right_logical(u32t, None, bank, c5)?;
    let ovf_i = b.i_add(u32t, None, covf, word_i)?;
    let ovf_p = feed_ptr(&mut b, ovf_i)?;
    let (ma, mo) = aligned();
    let ovf_w = b.load(u32t, None, ovf_p, ma, mo)?;
    let bit_i = b.bitwise_and(u32t, None, bank, c31)?;
    let ovf_s = b.shift_right_logical(u32t, None, ovf_w, bit_i)?;
    let ovf_b = b.bitwise_and(u32t, None, ovf_s, c1)?;
    let overflow = b.i_not_equal(bool_, None, ovf_b, c0)?;
    let mut sum = b.constant_bit64(u64t, 0);
    let mut slots = Vec::new();
    for s in 0..FEED_SLOTS {
        let at = b.constant_bit32(u32t, FEED_COUNTS_AT + FEED_BANKS * s);
        let d = b.i_add(u32t, None, at, bank)?;
        let p = feed_ptr(&mut b, d)?;
        slots.push(p);
        let (ma, mo) = aligned();
        let v = b.load(u32t, None, p, ma, mo)?;
        let v64 = b.u_convert(u64t, None, v)?;
        sum = b.i_add(u64t, None, sum, v64)?;
    }
    b.control_barrier(scope_wg, scope_wg, sem_bar)?;
    // The entry: the high dword of the game's bank entry, when the packet writes and the interval is clean.
    let want = b.i_not_equal(bool_, None, write, c0)?;
    let clean = b.i_equal(bool_, None, taint, c0)?;
    let do_write = b.logical_and(bool_, None, want, clean)?;
    let (l_w, l_wd) = (b.id(), b.id());
    b.selection_merge(l_wd, SelectionControl::NONE)?;
    b.branch_conditional(do_write, l_w, l_wd, [])?;
    b.begin_block(Some(l_w))?;
    {
        let over = b.u_greater_than(bool_, None, sum, cmax64)?;
        let capped = b.select(u64t, None, over, cmax64, sum)?;
        let c32v = b.u_convert(u32t, None, capped)?;
        let count = b.select(u32t, None, overflow, cmax, c32v)?;
        let none_a = b.i_equal(bool_, None, count, c0)?;
        let none_b = b.u_greater_than_equal(bool_, None, mip, c15)?;
        let none = b.logical_or(bool_, None, none_a, none_b)?;
        let m = b.select(u32t, None, none, c15, mip)?;
        let n = b.select(u32t, None, none, c0, count)?;
        let b8 = b.shift_left_logical(u32t, None, bank, c3)?;
        let b8_64 = b.u_convert(u64t, None, b8)?;
        let off = b.u_convert(u64t, None, cgame)?;
        let at = b.i_add(u64t, None, b8_64, off)?;
        let a = b.i_add(u64t, None, game, at)?;
        let gp = b.convert_u_to_ptr(p_dev, None, a)?;
        let (ma, mo) = aligned();
        let old = b.load(u32t, None, gp, ma, mo)?;
        let keep = b.bitwise_and(u32t, None, old, ckeep)?;
        let ms = b.shift_left_logical(u32t, None, m, c24)?;
        let hi = b.bitwise_or(u32t, None, keep, ms)?;
        let hi = b.bitwise_or(u32t, None, hi, n)?;
        let (ma, mo) = aligned();
        b.store(gp, hi, ma, mo)?;
        b.branch(l_wd)?;
    }
    b.begin_block(Some(l_wd))?;
    // The reset: this bank's level and count slots; the overflow words by the first eight invocations; the taint word by invocation 0.
    let (ma, mo) = aligned();
    b.store(mip_p, c15, ma, mo)?;
    for p in &slots {
        let (ma, mo) = aligned();
        b.store(*p, c0, ma, mo)?;
    }
    let c8 = c(&mut b, FEED_BANKS / 32);
    let low = b.u_less_than(bool_, None, bank, c8)?;
    let (l_o, l_od) = (b.id(), b.id());
    b.selection_merge(l_od, SelectionControl::NONE)?;
    b.branch_conditional(low, l_o, l_od, [])?;
    b.begin_block(Some(l_o))?;
    {
        let wi = b.i_add(u32t, None, covf, bank)?;
        let wp = feed_ptr(&mut b, wi)?;
        let (ma, mo) = aligned();
        b.store(wp, c0, ma, mo)?;
        b.branch(l_od)?;
    }
    b.begin_block(Some(l_od))?;
    let first = b.i_equal(bool_, None, bank, c0)?;
    let (l_f, l_fd) = (b.id(), b.id());
    b.selection_merge(l_fd, SelectionControl::NONE)?;
    b.branch_conditional(first, l_f, l_fd, [])?;
    b.begin_block(Some(l_f))?;
    {
        let (ma, mo) = aligned();
        b.store(taint_p, c0, ma, mo)?;
        // A tainted interval that would have been written: one entry in the refusal ring (when the push constants hold one).
        let tainted = b.i_not_equal(bool_, None, taint, c0)?;
        let z64 = b.constant_bit64(u64t, 0);
        let has_ring = b.i_not_equal(bool_, None, ring, z64)?;
        let t1 = b.logical_and(bool_, None, tainted, want)?;
        let name_it = b.logical_and(bool_, None, t1, has_ring)?;
        let (l_r, l_rd) = (b.id(), b.id());
        b.selection_merge(l_rd, SelectionControl::NONE)?;
        b.branch_conditional(name_it, l_r, l_rd, [])?;
        b.begin_block(Some(l_r))?;
        {
            let count_p = b.convert_u_to_ptr(p_dev, None, ring)?;
            let slot = b.atomic_i_add(u32t, None, count_p, scope_dev, sem_none, c1)?;
            let cap_a = b.i_add(u64t, None, ring, c4_64)?;
            let cap_p = b.convert_u_to_ptr(p_dev, None, cap_a)?;
            let (ma, mo) = aligned();
            let cap = b.load(u32t, None, cap_p, ma, mo)?;
            let room = b.u_less_than(bool_, None, slot, cap)?;
            let (l_e, l_ed) = (b.id(), b.id());
            b.selection_merge(l_ed, SelectionControl::NONE)?;
            b.branch_conditional(room, l_e, l_ed, [])?;
            b.begin_block(Some(l_e))?;
            {
                // The entry `{seq u32, code u32, addr u64, detail u32, kind u32, extra u64}` at 16 + 32 * slot (`translate::ring`).
                let slot64 = b.u_convert(u64t, None, slot)?;
                let k32 = b.constant_bit64(u64t, u64::from(super::ring::ENTRY_BYTES));
                let by = b.i_mul(u64t, None, slot64, k32)?;
                let head = b.constant_bit64(u64t, u64::from(super::ring::HEADER_BYTES));
                let by = b.i_add(u64t, None, by, head)?;
                let entry = b.i_add(u64t, None, ring, by)?;
                let p64 = b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u64t);
                let put32 = |b: &mut Builder, at: u64, v: Word| -> Result<(), rspirv::dr::Error> {
                    let k = b.constant_bit64(u64t, at);
                    let a = b.i_add(u64t, None, entry, k)?;
                    let p = b.convert_u_to_ptr(p_dev, None, a)?;
                    b.store(p, v, Some(spirv::MemoryAccess::ALIGNED), [lit(4)])
                };
                put32(&mut b, 0, c0)?;
                put32(&mut b, 4, c43)?;
                put32(&mut b, 16, detail)?;
                put32(&mut b, 20, c0)?;
                put32(&mut b, 8, c0)?;
                put32(&mut b, 12, c0)?;
                let t64 = b.u_convert(u64t, None, taint)?;
                let k = b.constant_bit64(u64t, 24);
                let a = b.i_add(u64t, None, entry, k)?;
                let p = b.convert_u_to_ptr(p64, None, a)?;
                b.store(p, t64, Some(spirv::MemoryAccess::ALIGNED), [lit(8)])?;
                b.branch(l_ed)?;
            }
            b.begin_block(Some(l_ed))?;
            b.branch(l_rd)?;
        }
        b.begin_block(Some(l_rd))?;
        b.branch(l_fd)?;
    }
    b.begin_block(Some(l_fd))?;
    b.ret()?;
    b.end_function()?;
    b.entry_point(ExecutionModel::GLCompute, f, "main", [lid_v]);
    b.execution_mode(f, ExecutionMode::LocalSize, [KERNEL_LOCAL_SIZE, 1, 1]);
    Ok(b.module().assemble())
}

#[cfg(test)]
mod tests {
    use super::super::tests::cs_spec;
    use super::super::*;
    use super::*;
    use rspirv::dr::Module;
    use rspirv::spirv::Op;

    fn load(spirv: &[u32]) -> Module {
        let mut loader = rspirv::dr::Loader::new();
        rspirv::binary::parse_words(spirv, &mut loader).unwrap();
        loader.module()
    }

    fn count(m: &Module, op: Op) -> usize {
        m.functions.iter().flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter())).filter(|i| i.class.opcode == op).count()
    }

    /// `image_sample_<form>` v[4:7], v[0:1], s[<srsrc>], s[8:11] dmask 0xf dim 2D; s_endpgm.
    fn program(form: &str) -> Vec<u32> {
        use crate::tables::*;
        let op = MIMG.iter().find(|(_, x)| x.split('/').next() == Some(form)).unwrap_or_else(|| panic!("{form} is no MIMG op")).0 as u32;
        vec![(0x3C << 26) | (op << 18) | (0xF << 8) | (1 << 3), 4 << 8 | 2 << 21, 0xBF81_0000]
    }

    fn bindless_translation(form: &str, stage: Stage, lod: bool) -> Result<Output, String> {
        let words = program(form);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 24, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let mut spec = cs_spec([64, 1, 1]);
        spec.stage = stage;
        spec.user_sgprs = 24;
        spec.bindless = true;
        spec.addresses = true;
        spec.lod_stats = lod;
        spec.lod_lean = lod;
        spec.resources = plan
            .resources
            .iter()
            .map(|r| match r.kind {
                ResKind::Image => ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false },
                ResKind::Sampler => ResSpec::Sampler,
                _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
            })
            .collect();
        translate(&code, &plan, &spec)
    }

    fn ops_of(o: &Output) -> Module {
        load(&o.spirv)
    }

    fn atomics(m: &Module) -> usize {
        count(m, Op::AtomicUMin) + count(m, Op::AtomicIAdd) + count(m, Op::AtomicOr)
    }

    #[test]
    fn the_form_table_names_every_instruction_kind_once() {
        use LodForm::*;
        let t = |n: &str, st: Stage| lod_form(n, st, false);
        assert_eq!(t("image_sample", Stage::Fragment), Implicit);
        assert_eq!(t("image_sample_b", Stage::Fragment), ImplicitBias);
        assert_eq!(t("image_sample_o", Stage::Fragment), Implicit, "an offset does not change the level");
        assert_eq!(t("image_sample_b_o", Stage::Fragment), ImplicitBias);
        assert_eq!(t("image_sample_l", Stage::Fragment), Explicit);
        assert_eq!(t("image_sample_l", Stage::Compute), Explicit);
        assert_eq!(t("image_sample_lz", Stage::Compute), ExplicitZero);
        assert_eq!(t("image_sample_lz_o", Stage::Fragment), ExplicitZero);
        assert_eq!(t("image_sample", Stage::Compute), Refused(name::IMPLICIT_OUTSIDE_PIXEL));
        assert_eq!(t("image_sample", Stage::Vertex), Refused(name::IMPLICIT_OUTSIDE_PIXEL));
        assert_eq!(t("image_sample_b", Stage::Compute), Refused(name::IMPLICIT_OUTSIDE_PIXEL));
        assert_eq!(t("image_sample_d", Stage::Fragment), Refused(name::GRADIENT));
        assert_eq!(t("image_sample_cd", Stage::Fragment), Refused(name::GRADIENT));
        assert_eq!(t("image_sample_d_o", Stage::Compute), Refused(name::GRADIENT));
        assert_eq!(t("image_sample_c", Stage::Fragment), Refused(name::COMPARE));
        assert_eq!(t("image_sample_c_l", Stage::Compute), Refused(name::COMPARE));
        assert_eq!(t("image_sample_cl", Stage::Fragment), Refused(name::LOD_CLAMP));
        assert_eq!(t("image_gather4", Stage::Fragment), Refused(name::GATHER));
        assert_eq!(t("image_gather4_c_lz", Stage::Compute), Refused(name::GATHER));
        assert_eq!(t("image_get_lod", Stage::Fragment), Refused(name::GET_LOD));
        assert_eq!(t("image_load", Stage::Compute), Refused(name::LOAD));
        assert_eq!(t("image_load_mip", Stage::Compute), Refused(name::LOAD));
        assert_eq!(t("image_store", Stage::Compute), Refused(name::STORE));
        assert_eq!(t("image_store_mip_pck", Stage::Compute), Refused(name::STORE));
        assert_eq!(t("image_atomic_add", Stage::Compute), Refused(name::ATOMIC));
        assert_eq!(t("v_add_f32", Stage::Compute), NotImage);
        assert_eq!(t("s_load_dwordx4", Stage::Fragment), NotImage);
        assert_eq!(lod_form("image_sample", Stage::Fragment, true), Refused(name::MSAA));
        assert_eq!(lod_form("image_sample_lz", Stage::Compute, true), Refused(name::MSAA));
        assert!(!Refused(name::GRADIENT).handled() && !NotImage.handled() && Implicit.handled() && ExplicitZero.handled());
    }

    #[test]
    fn a_pixel_sample_on_a_counted_image_emits_the_card_s_own_level_query_and_the_guarded_feedback() {
        let on = bindless_translation("image_sample", Stage::Fragment, true).expect("translates with the feedback");
        let off = bindless_translation("image_sample", Stage::Fragment, false).expect("translates without");
        let (m_on, m_off) = (ops_of(&on), ops_of(&off));
        assert_eq!(count(&m_on, Op::ImageQueryLod), 1, "Vulkan 'LOD Query': one OpImageQueryLod");
        assert_eq!(count(&m_off, Op::ImageQueryLod), 0);
        assert!(atomics(&m_on) >= 3, "the level minimum, the count and the wrap flag: {}", atomics(&m_on));
        assert_eq!(atomics(&m_off), 0, "a translation without the feedback has no atomic");
        assert!(count(&m_on, Op::GroupNonUniformUMin) >= 1 && count(&m_on, Op::GroupNonUniformIAdd) >= 1 && count(&m_on, Op::GroupNonUniformElect) >= 1);
        assert!(m_on.capabilities.iter().any(|c| c.operands.iter().any(|o| matches!(o, Operand::Capability(Capability::GroupNonUniformArithmetic)))));
        assert!(!m_off.capabilities.iter().any(|c| c.operands.iter().any(|o| matches!(o, Operand::Capability(Capability::GroupNonUniformArithmetic)))));
        // A fixed-layout translation carries no binding for the feedback: the buffer is reached by the address in the stage's data.
        assert!(!on.bindings.iter().any(|b| b.kind == BindingKind::LodStats));
        assert_eq!(on.bindings.len(), off.bindings.len());
        // Helper invocations count nothing.
        assert!(m_on.annotations.iter().any(|i| i.operands.iter().any(|o| matches!(o, Operand::BuiltIn(BuiltIn::HelperInvocation)))));
    }

    #[test]
    fn biased_and_explicit_forms_follow_the_vulkan_chain_with_the_engine_s_sampler_values() {
        for (form, queries) in [("image_sample_b", 1), ("image_sample_l", 0), ("image_sample_lz", 0)] {
            let stage = if form == "image_sample_b" { Stage::Fragment } else { Stage::Compute };
            let on = bindless_translation(form, stage, true).unwrap_or_else(|e| panic!("{form}: {e}"));
            let off = bindless_translation(form, stage, false).unwrap();
            let (m_on, m_off) = (ops_of(&on), ops_of(&off));
            assert_eq!(count(&m_on, Op::ImageQueryLod) - count(&m_off, Op::ImageQueryLod), queries, "{form}");
            assert!(count(&m_on, Op::FOrdEqual) > count(&m_off, Op::FOrdEqual), "{form}: the nearest tie test");
            assert!(atomics(&m_on) >= 4, "{form}: the tie flag besides the bank's: {}", atomics(&m_on));
        }
    }

    #[test]
    fn a_translation_without_a_handled_form_is_the_one_without_the_feedback() {
        // Change nothing: gather, comparison, gradient forms and a program without a sample are byte for byte the translation of a spec
        // with lod_stats off (the refusals are the runtime's, at the packet).
        for (form, stage) in [("image_gather4", Stage::Fragment), ("image_sample_c", Stage::Fragment), ("image_sample_d", Stage::Fragment), ("image_sample", Stage::Compute)] {
            let on = bindless_translation(form, stage, true).unwrap_or_else(|e| panic!("{form}: {e}"));
            let off = bindless_translation(form, stage, false).unwrap();
            assert_eq!(on.spirv, off.spirv, "{form}");
        }
    }

    /// A compute stage: every explicit-LOD form a dispatch of a counted T# can name records its bank (an atomic minimum) and its lane count (a subgroup
    /// reduction and an atomic add), through the same feedback buffer and the same arithmetic a pixel stage has (Vulkan "LOD Operation" and "Image
    /// Level(s) Selection" do not depend on the stage for an explicit level), with no helper invocation test (a compute invocation has none).
    #[test]
    fn a_compute_stage_records_the_bank_and_the_lane_count_of_every_explicit_lod_form() {
        for form in ["image_sample_l", "image_sample_lz", "image_sample_l_o", "image_sample_lz_o"] {
            let off = match bindless_translation(form, Stage::Compute, false) {
                Ok(o) => o,
                Err(e) => {
                    // (A form the translation itself refuses has no feedback to add: the offset forms are asked, the plain ones must translate.)
                    assert!(form.ends_with("_o"), "{form}: {e}");
                    continue;
                }
            };
            let on = bindless_translation(form, Stage::Compute, true).unwrap_or_else(|e| panic!("{form}: {e}"));
            let (m_on, m_off) = (ops_of(&on), ops_of(&off));
            assert_eq!(count(&m_on, Op::ImageQueryLod), 0, "{form}: the level is the instruction's own, not a query");
            assert!(count(&m_on, Op::AtomicUMin) >= 1 && count(&m_on, Op::AtomicIAdd) >= 1, "{form}: the bank's finest level and its count");
            assert!(count(&m_on, Op::GroupNonUniformUMin) >= 1 && count(&m_on, Op::GroupNonUniformIAdd) >= 1, "{form}: the lanes of a subgroup add once");
            assert!(count(&m_on, Op::FOrdEqual) > count(&m_off, Op::FOrdEqual), "{form}: the nearest tie test");
            assert_eq!(atomics(&m_off), 0, "{form}: a translation without the feedback has no atomic");
            assert!(!m_on.annotations.iter().any(|i| i.operands.iter().any(|o| matches!(o, Operand::BuiltIn(BuiltIn::HelperInvocation)))), "{form}: no helper invocation in a compute stage");
            // The fixed layout carries no binding for the feedback and no other binding: the buffer is reached by the address in the stage's data.
            assert!(!on.bindings.iter().any(|b| b.kind == BindingKind::LodStats));
            assert_eq!(on.bindings.len(), off.bindings.len(), "{form}");
        }
    }

    /// The forms of a compute stage no rule counts (an implicit level without derivatives, a bias, a gradient, a depth comparison, a gather, a plain or
    /// mip load) are the translation of a spec with the feedback off, byte for byte: the dispatch names a counted T# they read (`lod_form`).
    #[test]
    fn the_compute_forms_no_rule_counts_are_the_translation_without_the_feedback() {
        for form in ["image_sample", "image_sample_b", "image_sample_d", "image_sample_c", "image_sample_c_l", "image_sample_cl", "image_gather4", "image_load", "image_load_mip"] {
            match (bindless_translation(form, Stage::Compute, true), bindless_translation(form, Stage::Compute, false)) {
                (Ok(on), Ok(off)) => assert_eq!(on.spirv, off.spirv, "{form}"),
                // (A form the translation refuses refuses the same with the feedback on.)
                (Err(on), Err(off)) => assert_eq!(on, off, "{form}"),
                (on, off) => panic!("{form}: {:?} / {:?}", on.err(), off.err()),
            }
            assert!(matches!(lod_form(form, Stage::Compute, false), LodForm::Refused(_)), "{form}");
        }
    }

    #[test]
    fn a_compute_stage_has_its_feed_address_after_the_unused_clip_dword() {
        let words = program("image_sample_l");
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 24, 0);
        // A compute stage has no clip control or presence word: the dword is unused and the address follows it, as in a pixel or vertex stage.
        assert_eq!(lod_feed_offset(&plan), sgpr_data_dwords_bindless(&plan) + 1);
    }

    #[test]
    fn the_old_front_end_s_translation_is_unchanged() {
        // The plain layout keeps its own binding and its own code (the old core's modes do not change).
        let words = program("image_sample");
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 24, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.stage = Stage::Fragment;
        spec.user_sgprs = 24;
        spec.lod_stats = true;
        spec.resources = plan
            .resources
            .iter()
            .map(|r| match r.kind {
                ResKind::Image => ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false },
                _ => ResSpec::Sampler,
            })
            .collect();
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.bindings.iter().any(|b| b.kind == BindingKind::LodStats));
    }

    #[test]
    fn the_feed_address_follows_the_stage_s_clip_and_presence_dword() {
        let words = program("image_sample");
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 24, 0);
        assert_eq!(lod_feed_offset(&plan), sgpr_data_dwords_bindless(&plan) + 1);
        assert_eq!(clip_info_offset(&plan, true) + 1, lod_feed_offset(&plan), "clip control or presence word first, then the address");
    }

    #[test]
    fn the_info_and_sampler_words_round_trip() {
        let w = info_word(77, 5, 0x180);
        assert_eq!(w & INFO_BANK_MASK, 77);
        assert_eq!((w >> INFO_LEVELS_SHIFT) & 0xF, 4);
        assert_eq!((w >> INFO_MIN_LOD_SHIFT) & 0xFFF, 0x180);
        assert!(w >= LOD_INFO_ENABLED);
        assert_eq!(info_word(255, 1, 0) & 0xFFFF, 255);
        let s = sampler_info(-0.5, 0.25, 12.0, 15.0, true);
        assert_eq!(f32::from_bits(s[0]), -0.5);
        assert_eq!((f32::from_bits(s[1]), f32::from_bits(s[2])), (0.25, 12.0));
        assert_eq!(f32::from_bits(s[3] & 0x7FFF_FFFF), 15.0);
        assert_eq!(s[3] >> 31, 1);
        assert_eq!(sampler_info(0.0, 0.0, 1.0, 2.0, false)[3] >> 31, 0);
    }

    #[test]
    fn the_level_a_sample_reads_follows_the_vulkan_selection_for_every_mode() {
        // LINEAR: floor of the clamped level; NEAREST: rounded, a half is the device's.
        assert_eq!(finest_level(2.7, 0.0, 15.0, 9, 0.0, false), Ok(2));
        assert_eq!(finest_level(2.7, 0.0, 15.0, 9, 0.0, true), Ok(3));
        assert_eq!(finest_level(-3.0, 0.0, 15.0, 9, 0.0, false), Ok(0), "magnification reads level 0");
        assert_eq!(finest_level(20.0, 0.0, 15.0, 9, 0.0, false), Ok(9), "the view's last level");
        assert_eq!(finest_level(20.0, 0.0, 4.5, 9, 0.0, false), Ok(4), "the sampler's maximum LOD");
        assert_eq!(finest_level(0.0, 2.0, 15.0, 9, 0.0, false), Ok(2), "the sampler's minimum LOD");
        assert_eq!(finest_level(0.0, 0.0, 15.0, 9, 3.0, false), Ok(3), "the view's minimum LOD");
        assert_eq!(finest_level(4.5, 0.0, 15.0, 9, 0.0, true), Err(name::NEAREST_TIE));
        assert_eq!(finest_level(4.5, 0.0, 15.0, 9, 0.0, false), Ok(4), "no tie in LINEAR");
        assert_eq!(finest_level(4.0, 0.0, 15.0, 9, 0.0, true), Ok(4));
    }

    #[test]
    fn the_entry_word_is_the_game_s_layout() {
        // bits 56..59 the level, bits 32..55 the count; 15 and 0 where nothing was sampled; bits 60..63 as they were.
        assert_eq!(entry_high_word(0, 3, 100, false), (3 << 24) | 100);
        assert_eq!(entry_high_word(0xA000_0000, 3, 100, false), 0xA000_0000 | (3 << 24) | 100);
        assert_eq!(entry_high_word(0x5000_0000, NO_MIP, 0, false), 0x5000_0000 | (15 << 24));
        assert_eq!(entry_high_word(0, 7, 0, false), 15 << 24, "a level with no count is none");
        assert_eq!(entry_high_word(0, 0, 1 << 40, false), COUNT_MAX, "clamped where the game clamps");
        assert_eq!(entry_high_word(0, 2, 5, true), (2 << 24) | COUNT_MAX, "a wrapped slot is over 2^32");
        assert_eq!(entry_high_word(0, 14, 1, false), (14 << 24) | 1);
    }

    #[test]
    fn the_device_offer_names_what_it_lacks() {
        let full = LodOffer { subgroup_ops: true, subgroup_stages: [true; 3], stores: [true; 3], addresses: true };
        for s in [Stage::Vertex, Stage::Fragment, Stage::Compute] {
            assert!(full.of(s));
        }
        assert!(!LodOffer { subgroup_ops: false, ..full }.of(Stage::Fragment), "no ballot or arithmetic");
        assert!(!LodOffer { subgroup_stages: [true, false, true], ..full }.of(Stage::Fragment), "the stage is not in supportedStages");
        assert!(LodOffer { subgroup_stages: [true, false, true], ..full }.of(Stage::Compute), "another stage kind is unaffected");
        assert!(!LodOffer { stores: [true, false, true], ..full }.of(Stage::Fragment), "no fragmentStoresAndAtomics");
        assert!(!LodOffer { addresses: false, ..full }.of(Stage::Compute));
        assert!(!LodOffer::default().of(Stage::Compute));
    }

    /// The offer as each stage kind sees it (`stages`) and its rebuilt form (`of_stages`) answer `of` the same, for every value of the three
    /// stage kinds and for each raw fact that takes a stage's offer away.
    #[test]
    fn the_stage_offers_round_trip_and_follow_each_raw_fact() {
        let kinds = [Stage::Vertex, Stage::Fragment, Stage::Compute];
        for bits in 0..8u32 {
            let s = [bits & 1 != 0, bits & 2 != 0, bits & 4 != 0];
            let o = LodOffer::of_stages(s);
            assert_eq!(o.stages(), s, "{s:?}");
            for (k, st) in kinds.iter().enumerate() {
                assert_eq!(o.of(*st), s[k], "{s:?}");
            }
        }
        let full = LodOffer { subgroup_ops: true, subgroup_stages: [true; 3], stores: [true; 3], addresses: true };
        assert_eq!(full.stages(), [true; 3]);
        assert_eq!(LodOffer { addresses: false, ..full }.stages(), [false; 3], "no addresses: no stage");
        assert_eq!(LodOffer { subgroup_ops: false, ..full }.stages(), [false; 3], "no subgroup operations: no stage");
        assert_eq!(LodOffer { stores: [false, true, true], ..full }.stages(), [false, true, true]);
        assert_eq!(LodOffer { subgroup_stages: [true, true, false], ..full }.stages(), [true, true, false]);
        assert_eq!(LodOffer::default().stages(), [false; 3], "nothing offered");
        // A rebuilt offer carries the same translation decision as the raw one (the must-change-nothing case): every stage kind agrees.
        let raw = LodOffer { subgroup_ops: true, subgroup_stages: [true, false, true], stores: [true, true, true], addresses: true };
        assert_eq!(LodOffer::of_stages(raw.stages()).stages(), raw.stages());
    }

    #[test]
    fn the_resolve_kernel_assembles_and_reads_back() {
        let w = lod_resolve_kernel();
        assert_eq!(w[0], 0x0723_0203);
        let m = load(&w);
        assert_eq!(m.entry_points.len(), 1);
        assert_eq!(count(&m, Op::ControlBarrier), 1);
        assert_eq!(count(&m, Op::AtomicIAdd), 1, "the ring's slot");
        // 8 count slots + the level + the overflow word + the taint word are reset; the entry and the ring entry are stores too.
        assert!(count(&m, Op::Store) >= 1 + FEED_SLOTS as usize + 3);
        if let Ok(dir) = std::env::var("RDNA_KERNEL_DUMP") {
            let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("lod_resolve.spv"), bytes).unwrap();
        }
    }

    #[test]
    fn the_buffer_layout_has_no_overlap() {
        assert_eq!(FEED_COUNTS_AT, 256);
        assert_eq!(FEED_OVERFLOW_AT, 256 + 256 * 8);
        assert_eq!(FEED_TAINT_AT, FEED_OVERFLOW_AT + 8);
        assert_eq!(FEED_DWORDS, 2313);
        assert_eq!(GAME_BYTES, 0x40 + 8 * 256);
    }
}
