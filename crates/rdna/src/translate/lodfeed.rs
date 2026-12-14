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
//! `LodOffer`) updates the feedback buffer ([`FEED_DWORDS`] dwords, at [`super::lod_feed_offset`] in the stage's SGPR data).
//! AtomicUMin supplies the finest mip, AtomicIAdd supplies the count, and AtomicOr marks slot wrap for the game's 24-bit
//! clamp (eboot 0xac5c53). The image operation's own atomic still runs for an image atomic. A get_lod query adds nothing.
//! The packet kernel ([`lod_resolve_kernel`]) writes the entries and resets as requested. Its separate AtomicIAdd reserves
//! a refusal-ring slot only for a tainted report with a ring.
//!
//! The counters steer streaming. The level counted is the absolute level Vulkan
//! selects for the read the engine emits, `levelBase` of the view included (RDNA2 ISA Table 45: BASE_LEVEL is "largest mip level in the
//! resource view", an index of the resource's own levels, and the game reads the entry's level as such, eboot 0xac5c23).
//!
//! * implicit LOD in a pixel stage, no bias: the card's own `OpImageQueryLod` (Vulkan "LOD Query"), its floor, plus `levelBase`;
//! * bias, explicit LOD, level zero: the Vulkan "LOD Operation" and "Image Level(s) Selection" chain with the values the engine gave the
//!   sampler and the view, plus `levelBase`;
//! * explicit gradients (`_d`, `_cd`): the same chain from the Vulkan "Scale Factor" lower bound, `rho = max(rho_x, rho_y)`, the larger
//!   axis length, never the hardware's footprint (an estimate: Vulkan lets the device pick any scale factor between that and
//!   `sqrt(2)` times the sum of the two); it only feeds a streaming hint;
//! * `_cl` (RDNA2 ISA Table 44: "Clamp the computed LOD to be no larger than this value"): the computed LOD is clamped by the operand;
//! * a compare sample counts as the plain sample (`OpImageQueryLod` with the view);
//! * gather, a multisampled image and an implicit LOD outside the pixel stage: `levelBase` (Vulkan: a gather reads the base level; an
//!   implicit LOD has no derivatives outside a fragment shader);
//! * load, store, atomic: their level operand (`image_load_mip`, `image_store_mip`: view relative, clamped to the view's last level), the
//!   view's base level for the forms without one;
//! * `image_get_lod` fetches no texel and counts nothing;
//! * a nearest-mipmap tie (fraction exactly one half) is the device's choice in Vulkan: the estimate takes `floor(d + 0.5)`, one of the two;
//! * the view's minimum LOD fraction is taken as the float (Vulkan: "minLodFloat preferred, minLodInteger alternative").
//!
//! What no source defines stays a named refusal, never a zero ([`name::FLAGS`] for the packet's reserved bits, [`name::LEVEL_15`], ...).

use super::EmissionHook;
use super::what_if::{Visit, pops_checks::{LOD_OFFSET, LOD_TABLE_WRITES, Observer}};
use crate::seal::{Evaluation, EvaluationPolicy, Input, Off, On, WitnessBatch};
use super::mem::{lod_coord, lod_count_slot};
use super::{e, ok, ImageDim, Stage, R, T};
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
/// Dword of the device taint word (bits: [`TAINT_DEVICE`]; the kernel keeps the word for a device-side fact no CPU
/// rule can name).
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
/// The taint bit a lane would set for a device-side fact that makes the interval's counts unusable ([`name::DEVICE_TAINT`]).
pub const TAINT_DEVICE: u32 = 1;
/// The refusal ring entry the resolve kernel appends when the interval is tainted on the device (`extra`: the taint bits).
pub const CODE_LOD_STATS_TAINT: u32 = 43;

/// Info word of an image resource (dword 0 of its info block; one dword of each entry of an image table from
/// [`super::lod_info_offset`]): bit 31 counting enabled ([`super::LOD_INFO_ENABLED`]), bits 0..7 the bank, bits 8..11 the view's level
/// count minus one, bits 12..23 the view's minimum LOD in 1/256 (T# MIN_LOD, 4.8 fixed point), bits 24..27 the view's base level (T# BASE_LEVEL,
/// the absolute level the view's level 0 is: the counted level is `base + the view's own`).
pub const INFO_BANK_MASK: u32 = 0xFF;
pub const INFO_LEVELS_SHIFT: u32 = 8;
pub const INFO_MIN_LOD_SHIFT: u32 = 12;
pub const INFO_BASE_SHIFT: u32 = 24;
/// The largest level the game's entry holds (15 is "none", eboot 0xac5baf).
pub const MAX_LEVEL: u32 = 14;

/// The info word of a counted image (see [`INFO_BANK_MASK`]): `base` is the view's base level (0 to 15), `levels` the view's level count (1 to
/// 15), `min_lod` its T# MIN_LOD.
pub fn info_word(bank: u32, base: u32, levels: u32, min_lod: u32) -> u32 {
    super::LOD_INFO_ENABLED | ((base & 0xF) << INFO_BASE_SHIFT) | ((min_lod & 0xFFF) << INFO_MIN_LOD_SHIFT) | (((levels.max(1) - 1) & 0xF) << INFO_LEVELS_SHIFT) | (bank & INFO_BANK_MASK)
}

/// The info block of a sampler resource (dwords 0..3 of its info block): the sampler's LOD bias, minimum and maximum LOD and the
/// device's largest sampler LOD bias magnitude `M` as the engine gave them to the `VkSampler` (`mipLodBias`, `minLod`, `maxLod`,
/// `maxSamplerLodBias`), and in bit 31 of the last word whether the sampler's mipmap mode is NEAREST.
pub fn sampler_info(bias: f32, min_lod: f32, max_lod: f32, max_bias: f32, nearest: bool) -> [u32; 4] {
    [bias.to_bits(), min_lod.to_bits(), max_lod.to_bits(), (max_bias.abs().to_bits() & 0x7FFF_FFFF) | (u32::from(nearest) << 31)]
}

/// Address (two words) and record count (one word) following the ordinary
/// feed address. Only the selected-feedback variant reads these words.
pub fn selected_feed_offset(plan: &crate::analysis::Plan) -> u32 {
    super::lod_feed_offset(plan) + 2
}

pub const SELECTED_FEED_DWORDS: u32 = 3;
pub const SELECTED_ROW_DWORDS: u32 = 2;
pub const SELECTED_RECORD_DWORDS: u32 = 7;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct SelectedPair {
    pub image: usize,
    pub sampler: usize,
    /// A comparison instruction. The prepared view determines whether it
    /// uses the comparison sampler slot or the ordinary one.
    pub comparison: bool,
}

/// The side buffer starts with one [first record, count] header per row.
/// A plain binding uses entry zero. An image table uses the same entry as
/// its texture instruction. Both slots and the metadata must be published
/// together from the exact same versions as the actual descriptor binding.
#[derive(Debug)]
pub struct SelectedLayout {
    pub rows: Vec<SelectedPair>,
    sites: crate::HashMap<u32, u32>,
}

impl SelectedLayout {
    pub fn new(
        code: &[Inst],
        plan: &crate::analysis::Plan,
        spec: &super::Spec,
        pairs: &[(usize, usize)],
    ) -> Result<Self, &'static str> {
        if !spec.bindless || !spec.addresses || !spec.lod_stats {
            return Err(name::FORM_NOT_FIXED);
        }
        let mut sites = Vec::new();
        for inst in code {
            let Some(&(image, sampler)) = plan.inst_res.get(&inst.pc) else { continue };
            let form = lod_form(inst.base_name().unwrap_or(""), spec.stage, false);
            if form == LodForm::Operand && pairs.iter().any(|&(r, _)| r == image) {
                // Sampling records do not describe storage or fetch operands.
                return Err(name::TSHARP_GPU_RESOLVED);
            }
            let Some(sampler) = sampler else { continue };
            if form.handled() && pairs.contains(&(image, sampler)) {
                let comparison = super::mem::sample_operands(inst.base_name().unwrap_or("")).compare;
                sites.push((inst.pc, SelectedPair { image, sampler, comparison }));
            }
        }
        let mut rows: Vec<_> = sites.iter().map(|&(_, pair)| pair).collect();
        rows.sort_unstable();
        rows.dedup();
        if pairs.iter().any(|&(image, sampler)| !rows.iter().any(|row| {
            row.image == image && row.sampler == sampler
        })) {
            return Err(name::TSHARP_GPU_RESOLVED);
        }
        let sites = sites.into_iter().map(|(pc, pair)| {
            let row = rows.binary_search(&pair).expect("collected selected LOD pair");
            (pc, row as u32)
        }).collect();
        Ok(Self { rows, sites })
    }

    pub(super) fn row(&self, pc: u32) -> Option<u32> {
        self.sites.get(&pc).copied()
    }
}

/// Both descriptor indexes are the actual bound slots, without class tags.
/// Zero indexes encode a missing record. Zero image_info is valid for a
/// proven, uncounted image. Sampler words use [`sampler_info`].
pub fn selected_record(image: u32, sampler: u32, image_info: u32, words: [u32; 4]) -> [u32; 7] {
    [image, sampler, image_info, words[0], words[1], words[2], words[3]]
}

/// Estimate labels for the test harness. A label is a bit in a `u16` mask.
pub mod estimate {
    pub const GRADIENT: u16 = 1 << 0;
    pub const GATHER: u16 = 1 << 1;
    pub const COMPARE: u16 = 1 << 2;
    pub const MSAA: u16 = 1 << 3;
    pub const GET_LOD: u16 = 1 << 4;
    pub const LOAD: u16 = 1 << 5;
    pub const STORE: u16 = 1 << 6;
    pub const ATOMIC: u16 = 1 << 7;
    pub const LOD_CLAMP: u16 = 1 << 8;
    pub const IMPLICIT_OUTSIDE_PIXEL: u16 = 1 << 9;
    pub const NEAREST_TIE: u16 = 1 << 10;
    pub const BASE_LEVEL: u16 = 1 << 11;
    pub const VIEW_MIN_LOD_FRACTION: u16 = 1 << 12;
    pub const FLAGS: u16 = 1 << 13;
    /// Every label, in bit order, with its census name.
    pub const ALL: [(u16, &str); 14] = [
        (GRADIENT, "lod_stats_estimate:gradient"),
        (GATHER, "lod_stats_estimate:gather"),
        (COMPARE, "lod_stats_estimate:compare"),
        (MSAA, "lod_stats_estimate:msaa"),
        (GET_LOD, "lod_stats_estimate:get_lod"),
        (LOAD, "lod_stats_estimate:load"),
        (STORE, "lod_stats_estimate:store"),
        (ATOMIC, "lod_stats_estimate:atomic"),
        (LOD_CLAMP, "lod_stats_estimate:lod_clamp"),
        (IMPLICIT_OUTSIDE_PIXEL, "lod_stats_estimate:implicit_outside_pixel"),
        (NEAREST_TIE, "lod_stats_estimate:nearest_tie"),
        (BASE_LEVEL, "lod_stats_estimate:base_level"),
        (VIEW_MIN_LOD_FRACTION, "lod_stats_estimate:view_min_lod_fraction"),
        (FLAGS, "lod_stats_estimate:flags"),
    ];

    /// The census names of the labels in `mask`, in bit order.
    pub fn names(mask: u16) -> impl Iterator<Item = &'static str> {
        ALL.iter().filter(move |(b, _)| mask & b != 0).map(|(_, n)| *n)
    }
}

/// Named refusals of this rule. A CPU name is noted by the draw or dispatch that binds the counted T# (the packet then writes
/// nothing for the interval); a GPU name comes through the refusal ring. What the sample forms are is not here: they are estimates
/// ([`estimate`]).
pub mod name {
    /// A counted view whose last level is 15 or more: the game's field holds 0 to 14 and reads 15 as none, so the level cannot be written.
    pub const LEVEL_15: &str = "lod_stats_level_15_unrepresentable";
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
    /// A reserved bit of the packet's flags dword is set (PAL `PM4_ME_GET_LOD_STATS` ordinal 5 names the interval, reset_cnt, reset_force,
    /// report_and_reset and cache_policy fields; every other bit is reserved and no source gives it a meaning).
    pub const FLAGS: &str = "lod_stats_flags_unproven";
    pub const BUFFER_UNALIGNED: &str = "lod_stats_buffer_unaligned";
    pub const BUFFER_TOO_SMALL: &str = "lod_stats_buffer_too_small";
    pub const BUFFER_UNPLACED: &str = "lod_stats_buffer_unplaced";
    /// The engine made no feedback buffer or resolve kernel, or has no refusal ring to name a device taint.
    pub const UNAVAILABLE: &str = "lod_stats_unavailable";
    /// The device-side taint word was set: the interval's counts are not usable (no sample form sets it now).
    pub const DEVICE_TAINT: &str = "lod_stats_device_taint";
}

/// How a form's level is found.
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
    /// Explicit gradients (`image_sample_d`, `_cd`): the Vulkan scale factor's larger axis.
    Gradient,
    /// The view's base level: a gather, a multisampled image, an implicit LOD outside the pixel stage.
    BaseLevel,
    /// The instruction's level operand (`image_load_mip`, `image_store_mip`) or the base level where it has none (load, store, atomic).
    Operand,
    /// Reads no texel (`image_get_lod`): counts nothing.
    Nothing,
}

impl LodForm {
    /// Whether the translation emits the feedback after this instruction.
    pub fn handled(self) -> bool {
        !matches!(self, LodForm::NotImage | LodForm::Nothing)
    }

    /// Whether the level comes from the Vulkan chain with the sampler's values (bias, explicit LOD, level zero, gradient): the sampler's words are
    /// then part of the data.
    pub fn chain(self) -> bool {
        matches!(self, LodForm::ImplicitBias | LodForm::Explicit | LodForm::ExplicitZero | LodForm::Gradient)
    }
}

/// How the instruction finds its level and whether it has a `_cl` operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LodUse {
    pub form: LodForm,
    /// A `_cl` form (RDNA2 ISA Table 44): the operand clamps the computed LOD from above.
    pub clamp: bool,
}

/// The semantic rule shared by translation and runtime binding.
pub fn lod_use(name: &str, stage: Stage, msaa: bool) -> LodUse {
    classify::<false>(name, stage, msaa).0
}

/// The same rule with estimates for test observers. Runtime tests call this across the crate boundary.
pub fn labelled_lod_use(name: &str, stage: Stage, msaa: bool) -> (LodUse, u16) {
    classify::<true>(name, stage, msaa)
}

/// The order of the forms is the order in which `mem::sample` chooses its read. Compile out label-only
/// branches, including comparison-operand parsing, for both production consumers.
fn classify<const LABELLED: bool>(name: &str, stage: Stage, msaa: bool) -> (LodUse, u16) {
    let mk = |form, clamp, label| (LodUse { form, clamp }, label);
    if let Some(rest) = name.strip_prefix("image_sample") {
        let mods: Vec<_> = rest.split('_').filter(|s| !s.is_empty()).collect();
        let has = |m: &str| mods.contains(&m);
        let clamp = has("cl");
        let (form, kind_label) = if msaa {
            (LodForm::BaseLevel, estimate::MSAA)
        } else if has("d") || has("cd") {
            (LodForm::Gradient, estimate::GRADIENT)
        } else if has("l") {
            (LodForm::Explicit, 0)
        } else if has("lz") {
            (LodForm::ExplicitZero, 0)
        } else if stage != Stage::Fragment {
            (LodForm::BaseLevel, estimate::IMPLICIT_OUTSIDE_PIXEL)
        } else if has("b") {
            (LodForm::ImplicitBias, 0)
        } else {
            (LodForm::Implicit, 0)
        };
        let mut labels = 0;
        if LABELLED {
            labels = kind_label;
            if has("c") {
                labels |= estimate::COMPARE;
            }
            if clamp {
                labels |= estimate::LOD_CLAMP;
            }
        }
        return mk(form, clamp, labels);
    }
    if name.starts_with("image_gather4") {
        let mut labels = 0;
        if LABELLED {
            labels = estimate::GATHER;
            if name.split('_').any(|m| m == "c") {
                labels |= estimate::COMPARE;
            }
        }
        return mk(LodForm::BaseLevel, false, labels);
    }
    let (form, label) = if name == "image_get_lod" {
        (LodForm::Nothing, estimate::GET_LOD)
    } else if name.starts_with("image_load") {
        (LodForm::Operand, estimate::LOAD)
    } else if name.starts_with("image_store") {
        (LodForm::Operand, estimate::STORE)
    } else if name.starts_with("image_atomic") {
        (LodForm::Operand, estimate::ATOMIC)
    } else {
        (LodForm::NotImage, 0)
    };
    mk(form, false, if LABELLED { label } else { 0 })
}

/// The form of instruction `name` (see [`lod_use`]).
pub fn lod_form(name: &str, stage: Stage, msaa: bool) -> LodForm {
    lod_use(name, stage, msaa).form
}

/// Whether the translation of this code carries the feedback: some instruction is a form that counts.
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
        // A tessellation evaluation stage has the vertex stage's offers: its subgroup operations are refused by name (`tess::TESS_EVAL_SUBGROUP`).
        Stage::Vertex | Stage::TessEval => 0,
        Stage::Fragment => 1,
        Stage::Compute | Stage::MeshGs(_) => 2,
    }
}

/// The finest level a sample reads from a level of detail the engine's sampler and view give it (Vulkan, "LOD Operation" and "Image
/// Level(s) Selection"), absolute (`base`, the view's level 0, included): the sampler's minimum and maximum LOD clamp `lambda`, the view's
/// `levels - 1` (`q`) and its minimum LOD (taken as the float) clamp the level `d`; with a LINEAR mipmap mode the finest level read is
/// `floor(d)`, with NEAREST `floor(d + 0.5)`: a `d` whose fraction is exactly one half is the device's choice (Vulkan "Image Level(s)
/// Selection": `nearest()` is implementation chosen there), and the estimate takes this one of the two ([`estimate::NEAREST_TIE`]). The
/// shader emits the same arithmetic ([`after_sample`]). A `_cl` operand (`clamp`, RDNA2 ISA Table 44: "no larger than this value") clamps the
/// computed LOD `lambda` before the sampler's. The game's field holds [`MAX_LEVEL`] at most.
#[allow(clippy::too_many_arguments)]
pub fn finest_level(lambda: f32, clamp: Option<f32>, min_lod: f32, max_lod: f32, q: u32, view_min_lod: f32, nearest: bool, base: u32) -> u32 {
    let lambda = clamp.map_or(lambda, |c| lambda.min(c));
    let l = lambda.max(min_lod).min(max_lod);
    let d = l.max(0.0).min(q as f32).max(view_min_lod);
    let rel = if nearest { (d + 0.5).floor() } else { d.floor() };
    (base + rel as u32).min(MAX_LEVEL)
}

/// The level of detail of explicit gradients, view relative (Vulkan "Scale Factor" with the larger axis, the specification's lower bound:
/// `rho_x = sqrt(sum_j (dx_j * size_j)^2)`, `rho_y` likewise from `dy`, `rho = max(rho_x, rho_y)`, `lambda_base = log2(rho)`; `size` is the
/// size of the view's level 0). Vulkan lets the device take any scale factor between this and `sqrt(2)` times `rho_x + rho_y`, so this is an
/// estimate ([`estimate::GRADIENT`]), never the hardware's footprint. The shader emits the same arithmetic.
pub fn gradient_lambda(dx: &[f32], dy: &[f32], size: &[f32]) -> f32 {
    let rho2 = |g: &[f32]| g.iter().zip(size).map(|(g, s)| (g * s) * (g * s)).sum::<f32>();
    0.5 * rho2(dx).max(rho2(dy)).log2()
}

/// The absolute level of an implicit-LOD sample from the card's own query (`x`, Vulkan "LOD Query": the level relative to the view's base,
/// already clamped by the sampler and the view) and a `_cl` operand (RDNA2 ISA Table 44: "no larger than this value"): `base + floor`.
pub fn implicit_level(x: f32, clamp: Option<f32>, base: u32) -> u32 {
    let x = clamp.map_or(x, |c| x.min(c)).max(0.0);
    (base + x.floor() as u32).min(MAX_LEVEL)
}

/// The absolute level a load, store or atomic counts: its level operand clamped to the view's last level (`q`), the view's base level where
/// the form has none (`None`).
pub fn operand_level(level: Option<u32>, q: u32, base: u32) -> u32 {
    (base + level.map_or(0, |l| l.min(q))).min(MAX_LEVEL)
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

/// What a sampling instruction gives the feedback (`mem::sample`): the sampled image and its image (for a size query), the coordinate, and the
/// instruction's raw operand dwords (bias, LOD, `_cl` operand, gradients).
pub(super) struct SampleIn<'a> {
    pub image: Word,
    pub simg: Word,
    pub slots: Option<(Word, Word)>,
    pub coord: Word,
    pub rdim: ImageDim,
    pub bias: Option<Word>,
    pub lod: Option<Word>,
    pub clamp: Option<Word>,
    /// The gradient operands (per axis, as floats).
    pub grad: Option<(&'a [Word], &'a [Word])>,
}

/// Image tables are sampled descriptors. A write or atomic to a T# from
/// either SMEM origin fails here before any offset variable is allocated.
#[inline]
pub(super) fn table_admitted<const REPLAY: bool>(
    resource: &crate::analysis::Resource, index: usize, lod_stats: bool,
    observer: &mut Observer<REPLAY, impl FnMut(Visit)>,
    emission: &mut impl EmissionHook,
) -> bool {
    let admitted = emission.lod_table_admission(resource, index);
    if REPLAY && lod_stats {
        observer.survey(LOD_TABLE_WRITES, index as u64, admitted);
    }
    admitted
}

#[inline]
pub fn table_admission_evaluated<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, resource: &crate::analysis::Resource,
) -> bool {
    let result = table_write_decision(evaluation, resource);
    crate::consume_decision!(P, evaluation, "lod.table_write.consume", result)
}

#[inline]
fn table_write_decision<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, resource: &crate::analysis::Resource,
) -> bool {
    if super::preflight::table_written(resource) {
        crate::decide!(P, evaluation, "lod.table_write.fail", false)
    } else {
        crate::decide!(P, evaluation, "lod.table_write.pass", true)
    }
}

/// `translate_with_checks` allocates a SPIR-V variable for every distinct value
/// in `image_tables` before emitting any instruction. Neither map changes after
/// allocation. `image_info` requests an offset only for a PC from `image_tables`.
/// Thus every reaching MIMG operand has an allocated variable, for either SMEM
/// origin, regardless of the PC value or whether several operands share it.
/// Plain images have no offset lookup. A written table is refused separately by
/// `table_admitted`. The runtime index into the table has its own bounds check.
#[inline]
pub(super) fn table_offset_evaluated<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, offsets: &crate::HashMap<u32, Word>, instruction_pc: u32, pc: u32,
) -> R<Word> {
    let result = table_offset(evaluation, offsets, instruction_pc, pc);
    crate::consume_decision!(P, evaluation, "lod.table_offset.consume", result)
}

#[inline]
fn table_offset<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, offsets: &crate::HashMap<u32, Word>, instruction_pc: u32, pc: u32,
) -> R<Word> {
    match offsets.get(&pc) {
        Some(&offset) => crate::decide!(P, evaluation, "lod.table_offset.pass", Ok(offset)),
        None => Err(format!("{instruction_pc:#x}: image table load {pc:#x} not translated")),
    }
}

struct TraceOffsets<'a, F> {
    batch: &'a mut WitnessBatch,
    input: F,
}

impl<F: FnMut(u32, u32) -> Input> EmissionHook for TraceOffsets<'_, F> {
    type Seal = Off;
    const ACTIVE: bool = false;

    fn visit(&mut self, _: Visit) {}

    fn lod_offset(&mut self, offsets: &crate::HashMap<u32, Word>, instruction_pc: u32, load_pc: u32) -> R<Word> {
        let mut evaluation = Evaluation::<On>::begin(self.batch, || (self.input)(instruction_pc, load_pc));
        table_offset_evaluated(&mut evaluation, offsets, instruction_pc, load_pc)
    }
}

/// Lower the established specialization through the native emitter. The input
/// provider supplies the command and actual SMEM/MIMG pair before each lookup.
pub fn translate_lod_offsets(
    code: &[Inst], plan: &crate::analysis::Plan, spec: &super::Spec, frame: super::SgFrame,
    subgroup_lanes: u32, pops_memory_model: bool, batch: &mut WitnessBatch,
    input: impl FnMut(u32, u32) -> Input,
) -> R<super::Output> {
    super::translate_with_checks(
        code, plan, spec, frame, subgroup_lanes, true, pops_memory_model,
        TraceOffsets { batch, input }, &mut Observer::<false, _>(|_| {}),
    )
}

/// The info word of the image resource `r` of `ins` (its own block, or the entry of its table the lane selects) and, for a table, whether the
/// entry is inside it.
fn image_info<const REPLAY: bool, H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, r: usize, observer: &mut Observer<REPLAY, impl FnMut(Visit)>) -> R<(Word, Option<Word>)> {
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    Ok(match tr.image_tables.get(&r).copied() {
        Some(pc) => {
            let offset = tr.emission.lod_offset(&tr.table_offsets, ins.pc, pc);
            if REPLAY {
                observer.survey(LOD_OFFSET, (u64::from(ins.pc) << 32) | u64::from(pc), offset.is_ok());
            }
            let ov = offset?;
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
    })
}

fn data_address<H: EmissionHook>(tr: &mut T<'_, H>, off: u32) -> R<Word> {
    let u64t = tr.t.u64;
    let lo = tr.sgpr_data(off)?;
    let hi = tr.sgpr_data(off + 1)?;
    let lo = e(tr.b.u_convert(u64t, None, lo))?;
    let hi = e(tr.b.u_convert(u64t, None, hi))?;
    let shift = tr.u64c(32);
    let hi = e(tr.b.shift_left_logical(u64t, None, hi, shift))?;
    e(tr.b.bitwise_or(u64t, None, hi, lo))
}

fn physical_word<H: EmissionHook>(tr: &mut T<'_, H>, base: Word, word: Word) -> R<Word> {
    let byte = tr.u64c(2);
    let byte = e(tr.b.shift_left_logical(tr.t.u64, None, word, byte))?;
    let address = e(tr.b.i_add(tr.t.u64, None, base, byte))?;
    let ty = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, tr.t.u32);
    e(tr.b.convert_u_to_ptr(ty, None, address))
}

fn read_word<H: EmissionHook>(tr: &mut T<'_, H>, base: Word, word: Word) -> R<Word> {
    let ptr = physical_word(tr, base, word)?;
    e(tr.b.load(tr.t.u32, None, ptr, Some(spirv::MemoryAccess::ALIGNED), [Operand::LiteralBit32(4)]))
}

fn selected_info<H: EmissionHook>(
    tr: &mut T<'_, H>, ins: &Inst, image: usize, row: u32, slots: (Word, Word), sampler_words: bool,
) -> R<(Word, Word, [Word; 4])> {
    let (u, bt, u64t) = (tr.t.u32, tr.t.bool_, tr.t.u64);
    let zero = tr.u(0);
    let no = tr.bool_c(false);
    let entry = match tr.image_tables.get(&image).copied() {
        Some(pc) => {
            let offset = tr.emission.lod_offset(&tr.table_offsets, ins.pc, pc)?;
            let offset = e(tr.b.load(u, None, offset, None, []))?;
            let shift = tr.u(5);
            e(tr.b.shift_right_logical(u, None, offset, shift))?
        }
        None => zero,
    };
    let at = selected_feed_offset(tr.plan);
    let base = data_address(tr, at)?;
    let total = tr.sgpr_data(at + 2)?;
    let empty = tr.u64c(0);
    let present = e(tr.b.i_not_equal(bt, None, base, empty))?;
    let (header, header_end) = (tr.b.id(), tr.b.id());
    let start = tr.current_label()?;
    ok(tr.b.selection_merge(header_end, SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(present, header, header_end, []))?;
    e(tr.b.begin_block(Some(header)))?;
    let first_at = tr.u64c(u64::from(row) * u64::from(SELECTED_ROW_DWORDS));
    let count_at = tr.u64c(u64::from(row) * u64::from(SELECTED_ROW_DWORDS) + 1);
    let first = read_word(tr, base, first_at)?;
    let count = read_word(tr, base, count_at)?;
    let within_row = e(tr.b.u_less_than(bt, None, entry, count))?;
    let first_valid = e(tr.b.u_less_than(bt, None, first, total))?;
    let room = e(tr.b.i_sub(u, None, total, first))?;
    let within_buffer = e(tr.b.u_less_than(bt, None, entry, room))?;
    let access = e(tr.b.logical_and(bt, None, within_row, within_buffer))?;
    let access = e(tr.b.logical_and(bt, None, access, first_valid))?;
    let (record, record_end) = (tr.b.id(), tr.b.id());
    ok(tr.b.selection_merge(record_end, SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(access, record, record_end, []))?;
    e(tr.b.begin_block(Some(record)))?;
    let index = e(tr.b.i_add(u, None, first, entry))?;
    let index = e(tr.b.u_convert(u64t, None, index))?;
    let stride = tr.u64c(u64::from(SELECTED_RECORD_DWORDS));
    let head = tr.u64c(tr.selected_lod.unwrap().rows.len() as u64 * u64::from(SELECTED_ROW_DWORDS));
    let index = e(tr.b.i_mul(u64t, None, index, stride))?;
    let record_at = e(tr.b.i_add(u64t, None, head, index))?;
    let mut words = [zero; SELECTED_RECORD_DWORDS as usize];
    let read_count = if sampler_words { words.len() } else { 3 };
    for (field, word) in words.iter_mut().take(read_count).enumerate() {
        let field = tr.u64c(field as u64);
        let at = e(tr.b.i_add(u64t, None, record_at, field))?;
        *word = read_word(tr, base, at)?;
    }
    let image_matches = e(tr.b.i_equal(bt, None, slots.0, words[0]))?;
    let sampler_matches = e(tr.b.i_equal(bt, None, slots.1, words[1]))?;
    let image_present = e(tr.b.i_not_equal(bt, None, slots.0, zero))?;
    let sampler_present = e(tr.b.i_not_equal(bt, None, slots.1, zero))?;
    let matches = e(tr.b.logical_and(bt, None, image_matches, sampler_matches))?;
    let slots_present = e(tr.b.logical_and(bt, None, image_present, sampler_present))?;
    let valid = e(tr.b.logical_and(bt, None, matches, slots_present))?;
    ok(tr.b.branch(record_end))?;
    e(tr.b.begin_block(Some(record_end)))?;
    let valid = e(tr.b.phi(bt, None, [(valid, record), (no, header)]))?;
    for word in &mut words[2..] {
        *word = e(tr.b.phi(u, None, [(*word, record), (zero, header)]))?;
    }
    ok(tr.b.branch(header_end))?;
    e(tr.b.begin_block(Some(header_end)))?;
    let valid = e(tr.b.phi(bt, None, [(valid, record_end), (no, start)]))?;
    for word in &mut words[2..] {
        *word = e(tr.b.phi(u, None, [(*word, record_end), (zero, start)]))?;
    }
    // A lookup miss is neither an uncounted texture nor a successful
    // report. Retain the feedback kernel's existing device refusal.
    let missing = e(tr.b.logical_not(bt, None, valid))?;
    let active = tr.active()?;
    let missing = e(tr.b.logical_and(bt, None, missing, active))?;
    tr.guarded(missing, &mut |tr| {
        let feed = data_address(tr, super::lod_feed_offset(tr.plan))?;
        let has_feed = e(tr.b.i_not_equal(bt, None, feed, empty))?;
        tr.guarded(has_feed, &mut |tr| {
            let at = tr.u64c(u64::from(FEED_TAINT_AT));
            let ptr = physical_word(tr, feed, at)?;
            let scope = tr.u(spirv::Scope::Device as u32);
            let bit = tr.u(TAINT_DEVICE);
            e(tr.b.atomic_or(u, None, ptr, scope, zero, bit))?;
            Ok(())
        })
    })?;
    Ok((words[2], valid, [words[3], words[4], words[5], words[6]]))
}

/// The feedback after a sample of a counted T#: the finest level read and one count, into the frame's feedback buffer. `form` is one that counts
/// (`LodForm::handled`, not [`LodForm::Operand`]), `s` the instruction's operands. Emitted in the block of the sample (the implicit-LOD query needs
/// the sample's quad), then guarded: only an active, non-helper invocation whose T# counts does anything. The level is absolute: the view's base
/// level (the info word) is added.
/// Cost per sample when the T# does not count: one info-word load, one test. Counted: [`LodForm::BaseLevel`] one add; [`LodForm::Implicit`] one
/// `OpImageQueryLod`; the chain forms about 12 ALU operations (a gradient about 12 more and one size query), then a subgroup reduction and at
/// most one atomic minimum and one atomic add per subgroup and bank.
pub(super) fn after_sample<const REPLAY: bool, H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, s: &SampleIn, form: LodForm, observer: &mut Observer<REPLAY, impl FnMut(Visit)>) -> R<()> {
    let Some(&(r, smp)) = tr.plan.inst_res.get(&ins.pc) else { return Ok(()) };
    let (u, f, bt) = (tr.t.u32, tr.t.f32, tr.t.bool_);
    let selected_row = tr.selected_lod.and_then(|layout| layout.row(ins.pc));
    let (info, in_table, selected_sampler) = if let Some(row) = selected_row {
        let slots = s.slots.ok_or(name::SSHARP_GPU_RESOLVED)?;
        let (info, valid, sampler) = selected_info(tr, ins, r, row, slots, form.chain())?;
        (info, Some(valid), Some(sampler))
    } else {
        let (info, in_table) = image_info(tr, ins, r, observer)?;
        (info, in_table, None)
    };
    let zero_f = tr.f(0.0);
    // The finest level read, relative to the view, as a float already floored.
    let level = match form {
        LodForm::BaseLevel => zero_f,
        LodForm::Implicit => {
            // Vulkan "LOD Query": OpImageQueryLod returns the level the card would read in x (d_l - level_base). The finest level read is its floor
            // in both mipmap modes: LINEAR reads floor(d_l) and the next, NEAREST reads d_l itself.
            let c = lod_coord(tr, s.coord, s.rdim)?;
            let q = e(tr.b.image_query_lod(tr.t.v2f, None, s.simg, c))?;
            let x = e(tr.b.composite_extract(f, None, q, [0]))?;
            let x = match s.clamp {
                Some(cl) => {
                    let cf = tr.to_f(cl)?;
                    tr.glsl2(f, GLOp::FMin, x, cf)?
                }
                None => x,
            };
            let x = tr.glsl2(f, GLOp::FMax, x, zero_f)?;
            tr.glsl1(f, GLOp::Floor, x)?
        }
        LodForm::ImplicitBias | LodForm::Explicit | LodForm::ExplicitZero | LodForm::Gradient => {
            let Some(smp) = smp else { return Ok(()) };
            // The engine's own sampler and view values (not the S#'s or T#'s bits through any hardware formula).
            let sw = if let Some(sampler) = selected_sampler {
                sampler
            } else {
                [tr.res_info(smp, 0)?, tr.res_info(smp, 1)?,
                    tr.res_info(smp, 2)?, tr.res_info(smp, 3)?]
            };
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
            let clamp_bias = |tr: &mut T<'_, H>, x: Word| tr.glsl3(f, GLOp::FClamp, x, neg_max, max_bias);
            let lambda = match form {
                LodForm::ImplicitBias => {
                    // Vulkan "LOD Query" y: lambda' with the sampler's bias; the shader's bias replaces it by clamp(sb + b) (LOD Operation:
                    // lambda' = lambda_base + clamp(sampler bias + shader bias, -M, M)).
                    let c = lod_coord(tr, s.coord, s.rdim)?;
                    let q = e(tr.b.image_query_lod(tr.t.v2f, None, s.simg, c))?;
                    let y = e(tr.b.composite_extract(f, None, q, [1]))?;
                    let b = match s.bias {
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
                    // Explicit LOD (or the level zero, or the gradients' lambda_base): lambda' = lambda_base + clamp(sampler bias, -M, M).
                    let l = match (form, s.lod, s.grad) {
                        (LodForm::Explicit, Some(l), _) => tr.to_f(l)?,
                        (LodForm::Gradient, _, Some((dx, dy))) => gradient_lod(tr, s.image, s.rdim, dx, dy)?,
                        _ => zero_f,
                    };
                    let cs = clamp_bias(tr, sb)?;
                    e(tr.b.f_add(f, None, l, cs))?
                }
            };
            // `_cl` (RDNA2 ISA Table 44): the computed LOD is no larger than the operand.
            let lambda = match s.clamp {
                Some(cl) => {
                    let cf = tr.to_f(cl)?;
                    tr.glsl2(f, GLOp::FMin, lambda, cf)?
                }
                None => lambda,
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
            // NEAREST: floor(d + 0.5), also at a tie (the device's choice, `estimate::NEAREST_TIE`: this is one of its two).
            e(tr.b.select(f, None, nearest, near, lin))?
        }
        LodForm::NotImage | LodForm::Nothing | LodForm::Operand => return Ok(()),
    };
    let rel = e(tr.b.convert_f_to_u(u, None, level))?;
    count_level(tr, info, in_table, rel)
}

/// The feedback after a load, store or atomic of a counted T#: the level its operand selects (`level`, the raw dword of `image_load_mip` or
/// `image_store_mip`, view relative, clamped to the view's last level), the view's base level where the instruction has none. Cost as a
/// [`LodForm::BaseLevel`] sample plus one minimum.
pub(super) fn after_operand<const REPLAY: bool, H: EmissionHook>(
    tr: &mut T<'_, H>, ins: &Inst, level: Option<Word>,
    observer: &mut Observer<REPLAY, impl FnMut(Visit)>,
) -> R<()> {
    let Some(&(r, _)) = tr.plan.inst_res.get(&ins.pc) else { return Ok(()) };
    let u = tr.t.u32;
    let (info, in_table) = image_info(tr, ins, r, observer)?;
    let rel = match level {
        Some(l) => {
            let k8 = tr.u(INFO_LEVELS_SHIFT);
            let k15 = tr.u(0xF);
            let qs = e(tr.b.shift_right_logical(u, None, info, k8))?;
            let q = e(tr.b.bitwise_and(u, None, qs, k15))?;
            tr.glsl2(u, GLOp::UMin, l, q)?
        }
        None => tr.u(0),
    };
    count_level(tr, info, in_table, rel)
}

/// The log2 of the larger gradient axis length in the view's level-0 texels (`gradient_lambda`): `0.5 * log2(max(sum (dx_j * w_j)^2, sum (dy_j * w_j)^2))`.
fn gradient_lod<H: EmissionHook>(tr: &mut T<'_, H>, image: Word, rdim: ImageDim, dx: &[Word], dy: &[Word]) -> R<Word> {
    let f = tr.t.f32;
    let sty = match rdim {
        ImageDim::D1Array | ImageDim::D2Array | ImageDim::D3 | ImageDim::CubeArray => tr.t.v3i,
        _ => tr.t.v2i,
    };
    let z = tr.i(0);
    let size = e(tr.b.image_query_size_lod(sty, None, image, z))?;
    let mut sx = tr.f(0.0);
    let mut sy = tr.f(0.0);
    for (j, (&gx, &gy)) in dx.iter().zip(dy.iter()).enumerate() {
        let w = e(tr.b.composite_extract(tr.t.i32, None, size, [j as u32]))?;
        let w = e(tr.b.convert_s_to_f(f, None, w))?;
        let a = e(tr.b.f_mul(f, None, gx, w))?;
        let a2 = e(tr.b.f_mul(f, None, a, a))?;
        sx = e(tr.b.f_add(f, None, sx, a2))?;
        let b = e(tr.b.f_mul(f, None, gy, w))?;
        let b2 = e(tr.b.f_mul(f, None, b, b))?;
        sy = e(tr.b.f_add(f, None, sy, b2))?;
    }
    let m = tr.glsl2(f, GLOp::FMax, sx, sy)?;
    let l = tr.glsl1(f, GLOp::Log2, m)?;
    let half = tr.f(0.5);
    e(tr.b.f_mul(f, None, l, half))
}

/// Adds one count of the view-relative level `rel` (a `u32` word) of the counted image whose info word is `info`: the absolute level is
/// `base + rel` (the info word's base level, at most [`MAX_LEVEL`]), counted for the bank in the info word by the active, non-helper
/// invocations whose T# enables counting.
fn count_level<H: EmissionHook>(tr: &mut T<'_, H>, info: Word, in_table: Option<Word>, rel: Word) -> R<()> {
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let ken = tr.u(super::LOD_INFO_ENABLED);
    let enabled = e(tr.b.u_greater_than_equal(bt, None, info, ken))?;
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
        // The absolute level: the view's base level (info bits 24..27) and the view-relative one, at most what the game's field holds.
        let kb = tr.u(INFO_BASE_SHIFT);
        let k15 = tr.u(0xF);
        let bs = e(tr.b.shift_right_logical(u, None, info, kb))?;
        let base = e(tr.b.bitwise_and(u, None, bs, k15))?;
        let sum = e(tr.b.i_add(u, None, base, rel))?;
        let top = tr.u(MAX_LEVEL);
        let mip = tr.glsl2(u, GLOp::UMin, sum, top)?;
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
            let subgroup = if tr.subgroup_aggregation {
                tr.b.capability(Capability::GroupNonUniform);
                tr.b.capability(Capability::GroupNonUniformBallot);
                tr.b.capability(Capability::GroupNonUniformArithmetic);
                Some(tr.u(spirv::Scope::Subgroup as u32))
            } else {
                None
            };
            let scope = tr.u(spirv::Scope::Device as u32);
            let sem = tr.u(0);
            let k256 = tr.u(FEED_BANKS);
            // The pointer of dword `d` of the feedback buffer.
            let at = |tr: &mut T<'_, H>, d: Word| -> R<Word> {
                let d64 = e(tr.b.u_convert(u64t, None, d))?;
                let k2 = tr.u64c(2);
                let by = e(tr.b.shift_left_logical(u64t, None, d64, k2))?;
                let a = e(tr.b.i_add(u64t, None, feed, by))?;
                e(tr.b.convert_u_to_ptr(p32, None, a))
            };
            let grouping = if let Some(sg) = subgroup {
                let first = e(tr.b.group_non_uniform_broadcast_first(u, None, sg, bank))?;
                let same = e(tr.b.i_equal(bt, None, bank, first))?;
                Some((sg, same))
            } else {
                None
            };
            let count_at = e(tr.b.i_add(u, None, bank, k256))?;
            let off_slot = e(tr.b.i_mul(u, None, slot, k256))?;
            let count_at = e(tr.b.i_add(u, None, count_at, off_slot))?;
            // The bank's finest level, only when finer than the one held (banks only get finer between resets, so a stale read costs an
            // atomic at most).
            let store_min = |tr: &mut T<'_, H>, d: Word, m: Word| -> R<()> {
                let p = at(tr, d)?;
                if tr.prepared {
                    e(tr.b.atomic_u_min(u, None, p, scope, sem, m))?;
                    return Ok(());
                }
                let (ma, ops) = (Some(spirv::MemoryAccess::ALIGNED), [Operand::LiteralBit32(4)]);
                let held = e(tr.b.load(u, None, p, ma, ops))?;
                let finer = e(tr.b.u_greater_than(bt, None, held, m))?;
                tr.guarded(finer, &mut |tr| {
                    e(tr.b.atomic_u_min(u, None, p, scope, sem, m))?;
                    Ok(())
                })
            };
            // The count: the atomic add, and a wrap past 2^32 sets the bank's overflow bit.
            let add_count = |tr: &mut T<'_, H>, n: Word| -> R<()> {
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
            let Some((sg, same)) = grouping else {
                let one = tr.u(1);
                store_min(tr, bank, mip)?;
                return add_count(tr, one);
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
            })
        })
    })
}

// ---------------------------------------------------------------------------------------------------------------------------------
// The resolve kernel
// ---------------------------------------------------------------------------------------------------------------------------------

/// Invocations of the resolve kernel: one workgroup, one invocation for each bank.
pub const KERNEL_LOCAL_SIZE: u32 = FEED_BANKS;
/// Push constant dwords of the resolve kernel: `{game address lo, hi, feed address lo, hi, mode, ring address lo, hi, ring detail}`.
pub const KERNEL_PC_DWORDS: u32 = 8;
/// The kernel's mode word: bit 0 the packet writes the game's entries ([`MODE_WRITE`]), bit 1 it keeps the counters ([`MODE_KEEP`]: a report without a
/// reset; with neither bit nothing is written and the buffer is reset: a reset alone).
pub const MODE_WRITE: u32 = 1;
pub const MODE_KEEP: u32 = 2;

/// The kernel run at each LOD_STATS packet, as its mode says (`MODE_WRITE`, `MODE_KEEP`; a packet tainted on the CPU runs it without
/// `MODE_WRITE`): for each bank it writes the high dword of the game's entry ([`entry_high_word`]) from the feedback buffer, then (unless
/// `MODE_KEEP`) resets the buffer (levels to 15, counts, overflow bits and the taint word to 0). When the device set the taint word and the packet would write, nothing is written and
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
    // The mode word: bit 0 the packet writes the entries, bit 1 it keeps the counters (a report without a reset).
    let w_bit = b.bitwise_and(u32t, None, write, c1)?;
    let want = b.i_not_equal(bool_, None, w_bit, c0)?;
    let k_bit = b.bitwise_and(u32t, None, write, c2)?;
    let keep_counters = b.i_not_equal(bool_, None, k_bit, c0)?;
    let do_reset = b.logical_not(bool_, None, keep_counters)?;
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
    // The reset (not for a report that keeps the counters): this bank's level and count slots; the overflow words by the first eight
    // invocations; the taint word by invocation 0.
    let (l_s, l_sd) = (b.id(), b.id());
    b.selection_merge(l_sd, SelectionControl::NONE)?;
    b.branch_conditional(do_reset, l_s, l_sd, [])?;
    b.begin_block(Some(l_s))?;
    {
        let (ma, mo) = aligned();
        b.store(mip_p, c15, ma, mo)?;
        for p in &slots {
            let (ma, mo) = aligned();
            b.store(*p, c0, ma, mo)?;
        }
        b.branch(l_sd)?;
    }
    b.begin_block(Some(l_sd))?;
    let c8 = c(&mut b, FEED_BANKS / 32);
    let below = b.u_less_than(bool_, None, bank, c8)?;
    let low = b.logical_and(bool_, None, below, do_reset)?;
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
        let (l_t, l_td) = (b.id(), b.id());
        b.selection_merge(l_td, SelectionControl::NONE)?;
        b.branch_conditional(do_reset, l_t, l_td, [])?;
        b.begin_block(Some(l_t))?;
        {
            let (ma, mo) = aligned();
            b.store(taint_p, c0, ma, mo)?;
            b.branch(l_td)?;
        }
        b.begin_block(Some(l_td))?;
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
        bindless_translation_of(form, stage, lod, NumClass::Float)
    }

    fn bindless_translation_of(form: &str, stage: Stage, lod: bool, class: NumClass) -> Result<Output, String> {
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
                ResKind::Image => ResSpec::Image { dim: ImageDim::D2, class, depth: false },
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

    fn lod_input(check: &super::super::what_if::Site, class: &'static str, provenance: crate::seal::Provenance, pc: u32, load: u32) -> Input {
        use crate::seal::{Occurrence, RowKey, Run};
        Input {
            row: RowKey { family: "wiftrans", owner: "native LOD fixture", check: check.id, part: "0", prerequisite: "admitted image table" },
            scenario: "lod",
            class,
            occurrence: Occurrence { command: u64::from(pc), version: u64::from(load), generation: 0 },
            run: Run::Fixture,
            provenance,
            device_offer: 0,
            specialization: "bindless with LOD feedback",
        }
    }


    #[test]
    fn lod_table_offset_is_preallocated_for_each_native_table_pc() {
        use crate::seal::{Outcome, Provenance};

        let input = |pc, load| lod_input(LOD_OFFSET, "admitted-table-pc", Provenance::Premise {
            missing: "sampled image table was admitted",
            preserved: "decoded SMEM load origin, MIMG use, and stage specialization",
        }, pc, load);

        // A global S_LOAD and a V# S_BUFFER_LOAD both establish a table PC.
        // Sample the first PC twice, and independently sample a second PC.
        // These cover shared and distinct allocations; no instruction removes one.
        for scalar_buffer in [false, true] {
            for stage in [Stage::Vertex, Stage::Fragment, Stage::Compute] {
                for form in [
                    "image_sample", "image_sample_b", "image_sample_l", "image_sample_lz",
                    "image_sample_d", "image_gather4", "image_load", "image_load_mip",
                ] {
                    let mut sample = program(form);
                    if form == "image_gather4" {
                        // One selected component is the MIMG gather's DMASK.
                        sample[0] = (sample[0] & !(0xf << 8)) | (1 << 8);
                    }
                    let sample_of = |base: u32| [sample[0], 4u32 << 8 | base << 16 | 6u32 << 21];
                    // s_and_b32 s28, s28, 3; s_lshl_b32 s28, s28, 5. SOFFSET=s28
                    // is a dynamic 32-byte-aligned offset for both loads.
                    let alu = |name: &str, imm: u32| {
                        let op = crate::tables::SOP2.iter().find(|(_, n)| *n == name).unwrap().0;
                        0x8000_0000 | u32::from(op) << 23 | 28 << 16 | (128 + imm) << 8 | 28
                    };
                    let mut words = vec![alu("s_and_b32", 3), alu("s_lshl_b32", 5)];
                    let op = if scalar_buffer { 11 } else { 3 };
                    words.extend([0xf400_0000 | op << 18 | 8 << 6, 28 << 25]);
                    words.extend([0xf400_0000 | op << 18 | 16 << 6, 28 << 25]);
                    words.extend(sample_of(2));
                    words.extend(sample_of(2));
                    words.extend(sample_of(4));
                    words.extend(sample_of(0));
                    words.push(0xbf81_0000);
                    let code = crate::decode_native_program(&words).unwrap();
                    let plan = crate::analysis::analyze_native(&code, 32, 0, &Default::default());
                    assert!(plan.errors.is_empty(), "{stage:?} {form} {:?}", plan.errors);
                    assert_eq!(plan.resources.iter().filter(|r| r.kind == ResKind::ImageTable).count(), 2);
                    let mut spec = cs_spec([64, 1, 1]);
                    spec.stage = stage;
                    spec.user_sgprs = 32;
                    spec.bindless = true;
                    spec.addresses = true;
                    spec.lod_stats = true;
                    spec.resources = plan.resources.iter().map(|res| match res.kind {
                        ResKind::Buffer => ResSpec::Buffer { format: 0, dst_sel: 0 },
                        ResKind::Global => ResSpec::Global,
                        ResKind::ImageTable | ResKind::Image => ResSpec::Image {
                            dim: ImageDim::D2, class: NumClass::Float, depth: false,
                        },
                        ResKind::Sampler => ResSpec::Sampler,
                    }).collect();
                    let mut batch = WitnessBatch::default();
                    let out = translate_lod_offsets(&code, &plan, &spec, SgFrame::Exact32, 32, false, &mut batch, input).unwrap();
                    let native = translate_for_stage(&code, &plan, &spec, SgFrame::Exact32, 32, false).unwrap();
                    assert_eq!(out.spirv, native.spirv);
                    assert_eq!(out.warnings, native.warnings);
                    let visits = batch.events().map(|(witness, _, input)| {
                        assert_eq!(witness.branch(), "lod.table_offset.pass");
                        assert_eq!(witness.outcome(), Outcome::Pass);
                        (input.occurrence.command, input.occurrence.version)
                    }).collect::<Vec<_>>();
                    assert_eq!(visits, [(24, 8), (32, 8), (40, 16)], "{stage:?} {form}");
                    spec.lod_stats = false;
                    let mut batch = WitnessBatch::default();
                    let plain = translate_lod_offsets(&code, &plan, &spec, SgFrame::Exact32, 32, false, &mut batch, input).unwrap();
                    assert_eq!(batch.events().count(), 0);
                    assert_eq!(plain.spirv, translate_for_stage(&code, &plan, &spec, SgFrame::Exact32, 32, false).unwrap().spirv);
                }
            }
        }

        let code = crate::decode_native_program(&program("image_load")).unwrap();
        let plan = crate::analysis::analyze_native(&code, 32, 0, &Default::default());
        assert!(plan.errors.is_empty() && plan.resources.iter().all(|r| r.kind != ResKind::ImageTable));
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 32;
        spec.bindless = true;
        spec.addresses = true;
        spec.lod_stats = true;
        spec.resources = vec![ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false }];
        let mut batch = WitnessBatch::default();
        let observed = translate_lod_offsets(&code, &plan, &spec, SgFrame::Exact32, 32, false, &mut batch, input).unwrap();
        assert_eq!(batch.events().count(), 0);
        assert_eq!(observed.spirv, translate_for_stage(&code, &plan, &spec, SgFrame::Exact32, 32, false).unwrap().spirv);
    }

    #[test]
    fn image_table_admission_distinguishes_table_writes_and_other_writes() {
        use super::super::what_if::{Verdict, pops_checks};
        use crate::seal::{Outcome, Provenance};
        use crate::tables::MUBUF;

        let buffer_op = |name| {
            let op = MUBUF.iter().find(|(_, n)| *n == name).unwrap().0;
            [0xe000_2000 | u32::from(op) << 18, 0x8005_0400] // v4, v0, s[20:23], 0, idxen
        };
        // The LOD offset is keyed by the descriptor-producing SMEM load,
        // independent of writes to a separate V# or plain T#. Written tables
        // reach the preceding admission check but cannot reach image_info.
        for scalar_buffer in [false, true] {
            for name in ["buffer_store_dword", "buffer_atomic_add", "image_store",
                "image_store_mip", "image_atomic_add"]
            {
                let buffer = name.starts_with("buffer");
                let class = if name.starts_with("image_atomic") { NumClass::Uint } else { NumClass::Float };
                for aliases_table in [false, true] {
                    if buffer && aliases_table {
                        continue; // MUBUF has no T# operand.
                    }
                    // 0 <= s28 <= 96 and 32-byte aligned: SMEM SOFFSET
                    // is an entry selector for s[8:15], from s0 or s[0:3].
                    let alu = |name, imm: u32| {
                        let op = crate::tables::SOP2.iter().find(|(_, n)| *n == name).unwrap().0;
                        0x8000_0000 | u32::from(op) << 23 | 28 << 16 | (128 + imm) << 8 | 28
                    };
                    let smem = if scalar_buffer { 11 } else { 3 };
                    let mut words = vec![alu("s_and_b32", 3), alu("s_lshl_b32", 5),
                        0xf400_0200 | smem << 18, 28 << 25];
                    let read = program("image_load");
                    let get = [read[0], read[1] | 2 << 16];
                    words.extend(get);
                    if buffer {
                        words.extend(buffer_op(name));
                    } else {
                        let op = program(name);
                        let mask = if class == NumClass::Uint { 1 } else { 15 };
                        let base = if aliases_table { 2 } else { 4 };
                        words.extend([(op[0] & !(15 << 8)) | mask << 8, op[1] | base << 16]);
                    }
                    words.push(0xbf81_0000);
                    let code = crate::decode_native_program(&words).unwrap();
                    let plan = crate::analysis::analyze_native(&code, 32, 0, &Default::default());
                    assert!(plan.errors.is_empty(), "{name}: {:?}", plan.errors);
                    let resource = plan.resources.iter().find(|resource| resource.kind == ResKind::ImageTable).unwrap();
                    let mut batch = WitnessBatch::default();
                    let class_name = if aliases_table { "written-table" } else { "sampled-table" };
                    {
                        let mut evaluation = Evaluation::<On>::begin(&mut batch, || lod_input(LOD_TABLE_WRITES, class_name, Provenance::Varied {
                            domain: "read versus write or atomic use of the image table's descriptor",
                            representative: name,
                            preserved: "native SMEM origin from the decoded program",
                        }, 0, 8));
                        assert_eq!(table_admission_evaluated(&mut evaluation, resource), !aliases_table);
                    }
                    let expected = if aliases_table { ("lod.table_write.fail", Outcome::Fail) } else { ("lod.table_write.pass", Outcome::Pass) };
                    assert_eq!(batch.events().map(|(witness, _, _)| (witness.branch(), witness.outcome())).collect::<Vec<_>>(), [expected]);
                    let mut spec = cs_spec([64, 1, 1]);
                    spec.user_sgprs = 32;
                    spec.bindless = true;
                    spec.addresses = true;
                    spec.lod_stats = true;
                    spec.resources = plan.resources.iter().map(|r| match r.kind {
                        ResKind::Image | ResKind::ImageTable => ResSpec::Image {
                            dim: ImageDim::D2, class: if r.kind == ResKind::Image { class } else { NumClass::Float }, depth: false,
                        },
                        ResKind::Buffer => ResSpec::Buffer { format: 0, dst_sel: 0 },
                        ResKind::Global => ResSpec::Global,
                        ResKind::Sampler => ResSpec::Sampler,
                    }).collect();
                    let mut offset_visits = 0;
                    let out = pops_checks::translate(&code, &plan, &spec, SgFrame::Exact32, 32, false, |row| {
                        if row.site == LOD_OFFSET {
                            assert!(!aliases_table, "{name}: refused before offset allocation");
                            assert_eq!(row.operand, Some((16u64 << 32) | 8));
                            assert_eq!(row.verdict, Verdict::Exact(true));
                            offset_visits += 1;
                        }
                    });
                    assert_eq!(offset_visits, usize::from(!aliases_table), "{name}");
                    let native = translate_for_stage(&code, &plan, &spec, SgFrame::Exact32, 32, false);
                    if aliases_table {
                        let error = out.err().expect("written table refused");
                        assert!(error.contains("storage tables unsupported"), "{name}: {error}");
                        assert_eq!(native.err(), Some(error));
                    } else {
                        let out = out.unwrap_or_else(|error| panic!("{name}: {error}"));
                        assert!(out.warnings.is_empty(), "{name}: {:?}", out.warnings);
                        assert_eq!(out.spirv, native.unwrap().spirv);
                        let module = ops_of(&out);
                        if !buffer && class == NumClass::Float {
                            assert_eq!(count(&module, Op::ImageWrite), 1);
                        }
                    }
                    spec.lod_stats = false;
                    let plain = pops_checks::translate(&code, &plan, &spec, SgFrame::Exact32, 32, false, |row| {
                        assert!(![LOD_OFFSET, LOD_TABLE_WRITES].contains(&row.site));
                    });
                    assert_eq!(plain.is_err(), aliases_table);
                }
            }
        }
    }

    #[test]
    fn the_form_table_names_every_instruction_kind_once() {
        use LodForm::*;
        let t = |n: &str, st: Stage| {
            let labelled = labelled_lod_use(n, st, false);
            assert_eq!(lod_use(n, st, false), labelled.0);
            assert_eq!(classify::<false>(n, st, false).1, 0);
            labelled
        };
        let u = |form, labels, clamp| (LodUse { form, clamp }, labels);
        assert_eq!(t("image_sample", Stage::Fragment), u(Implicit, 0, false));
        assert_eq!(t("image_sample_b", Stage::Fragment), u(ImplicitBias, 0, false));
        assert_eq!(t("image_sample_o", Stage::Fragment), u(Implicit, 0, false), "an offset does not change the level");
        assert_eq!(t("image_sample_b_o", Stage::Fragment), u(ImplicitBias, 0, false));
        assert_eq!(t("image_sample_l", Stage::Fragment), u(Explicit, 0, false));
        assert_eq!(t("image_sample_l", Stage::Compute), u(Explicit, 0, false));
        assert_eq!(t("image_sample_lz", Stage::Compute), u(ExplicitZero, 0, false));
        assert_eq!(t("image_sample_lz_o", Stage::Fragment), u(ExplicitZero, 0, false));
        // Outside the pixel stage the implicit forms count the base level (`estimate::IMPLICIT_OUTSIDE_PIXEL`).
        for n in ["image_sample", "image_sample_b"] {
            for st in [Stage::Compute, Stage::Vertex] {
                assert_eq!(t(n, st), u(BaseLevel, estimate::IMPLICIT_OUTSIDE_PIXEL, false), "{n} {st:?}");
            }
        }
        // Gradients: the Vulkan scale factor, in every stage; a depth comparison and a `_cl` operand add their own label.
        assert_eq!(t("image_sample_d", Stage::Fragment), u(Gradient, estimate::GRADIENT, false));
        assert_eq!(t("image_sample_cd", Stage::Fragment), u(Gradient, estimate::GRADIENT, false));
        assert_eq!(t("image_sample_d_o", Stage::Compute), u(Gradient, estimate::GRADIENT, false));
        assert_eq!(t("image_sample_d_cl", Stage::Fragment), u(Gradient, estimate::GRADIENT | estimate::LOD_CLAMP, true));
        // A compare sample counts as the plain sample of its own LOD form.
        assert_eq!(t("image_sample_c", Stage::Fragment), u(Implicit, estimate::COMPARE, false));
        assert_eq!(t("image_sample_c_b", Stage::Fragment), u(ImplicitBias, estimate::COMPARE, false));
        assert_eq!(t("image_sample_c_l", Stage::Compute), u(Explicit, estimate::COMPARE, false));
        assert_eq!(t("image_sample_c_lz", Stage::Compute), u(ExplicitZero, estimate::COMPARE, false));
        assert_eq!(t("image_sample_c", Stage::Compute), u(BaseLevel, estimate::COMPARE | estimate::IMPLICIT_OUTSIDE_PIXEL, false));
        assert_eq!(t("image_sample_cl", Stage::Fragment), u(Implicit, estimate::LOD_CLAMP, true));
        assert_eq!(t("image_sample_b_cl", Stage::Fragment), u(ImplicitBias, estimate::LOD_CLAMP, true));
        assert_eq!(t("image_gather4", Stage::Fragment), u(BaseLevel, estimate::GATHER, false));
        assert_eq!(t("image_gather4_c_lz", Stage::Compute), u(BaseLevel, estimate::GATHER | estimate::COMPARE, false));
        assert_eq!(t("image_get_lod", Stage::Fragment), u(Nothing, estimate::GET_LOD, false));
        assert_eq!(t("image_load", Stage::Compute), u(Operand, estimate::LOAD, false));
        assert_eq!(t("image_load_mip", Stage::Compute), u(Operand, estimate::LOAD, false));
        assert_eq!(t("image_store", Stage::Compute), u(Operand, estimate::STORE, false));
        assert_eq!(t("image_store_mip_pck", Stage::Compute), u(Operand, estimate::STORE, false));
        assert_eq!(t("image_atomic_add", Stage::Compute), u(Operand, estimate::ATOMIC, false));
        assert_eq!(t("v_add_f32", Stage::Compute), u(NotImage, 0, false));
        assert_eq!(t("s_load_dwordx4", Stage::Fragment), u(NotImage, 0, false));
        // A multisampled image: the base level, every sampling form.
        assert_eq!(labelled_lod_use("image_sample", Stage::Fragment, true), u(BaseLevel, estimate::MSAA, false));
        assert_eq!(labelled_lod_use("image_sample_lz", Stage::Compute, true), u(BaseLevel, estimate::MSAA, false));
        assert_eq!(labelled_lod_use("image_sample_c_d", Stage::Compute, true), u(BaseLevel, estimate::MSAA | estimate::COMPARE, false));
        // Which forms the translation counts, and which read the sampler's values.
        assert!(Implicit.handled() && ExplicitZero.handled() && Gradient.handled() && BaseLevel.handled() && Operand.handled());
        assert!(!NotImage.handled() && !Nothing.handled(), "image_get_lod fetches no texel and counts nothing");
        assert!(ImplicitBias.chain() && Explicit.chain() && ExplicitZero.chain() && Gradient.chain());
        assert!(!Implicit.chain() && !BaseLevel.chain() && !Operand.chain());
    }

    #[test]
    fn every_estimate_label_has_its_census_name_once() {
        assert_eq!(estimate::ALL.len(), 14);
        let mut seen = 0u16;
        for (bit, name) in estimate::ALL {
            assert_eq!(bit.count_ones(), 1, "{name}");
            assert_eq!(seen & bit, 0, "{name}: a bit used twice");
            seen |= bit;
            assert!(name.starts_with("lod_stats_estimate:"), "{name}");
        }
        assert_eq!(seen, 0x3FFF);
        assert_eq!(estimate::names(estimate::GRADIENT | estimate::FLAGS).collect::<Vec<_>>(), ["lod_stats_estimate:gradient", "lod_stats_estimate:flags"]);
        assert_eq!(estimate::names(0).count(), 0);
        // Every form the rows name has a label.
        for form in ["gradient", "gather", "compare", "msaa", "get_lod", "load", "store", "atomic", "lod_clamp", "implicit_outside_pixel", "nearest_tie", "base_level", "view_min_lod_fraction", "flags"] {
            assert!(estimate::ALL.iter().any(|(_, n)| *n == format!("lod_stats_estimate:{form}")), "{form}");
        }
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
            assert!(atomics(&m_on) >= 3, "{form}: the bank's level, its count and the wrap flag: {}", atomics(&m_on));
            // A nearest tie is the device's choice, an estimate: no flag, no extra comparison (the sampler's NEAREST rounding is one select).
            assert_eq!(count(&m_on, Op::AtomicOr), 2, "{form}: only the wrap flag (once for each branch that adds) is an atomic or");
        }
    }

    #[test]
    fn a_translation_without_a_counting_form_is_the_one_without_the_feedback() {
        // Change nothing: image_get_lod fetches no texel and counts nothing; its translation is byte for byte that of a spec with lod_stats off.
        let on = bindless_translation("image_get_lod", Stage::Fragment, true).expect("translates with the feedback on");
        let off = bindless_translation("image_get_lod", Stage::Fragment, false).unwrap();
        assert_eq!(on.spirv, off.spirv);
        assert!(!lod_form("image_get_lod", Stage::Fragment, false).handled());
        assert!(!has_handled_form(&crate::decode_program(&program("image_get_lod")).unwrap(), Stage::Fragment));
        assert!(has_handled_form(&crate::decode_program(&program("image_gather4")).unwrap(), Stage::Fragment));
    }

    /// Every form that counts adds the feedback to its translation, in the stage kinds the engine runs it (a pixel stage and a compute stage), and the
    /// translation without it is untouched: the atomics (the bank's level, its count) are the feedback's alone.
    #[test]
    fn every_form_that_counts_adds_the_feedback_and_nothing_else_does() {
        let forms: &[(&str, Stage)] = &[
            ("image_sample", Stage::Fragment), ("image_sample_b", Stage::Fragment), ("image_sample_l", Stage::Compute), ("image_sample_lz", Stage::Compute),
            ("image_sample_d", Stage::Fragment), ("image_sample_d", Stage::Compute), ("image_sample_cd", Stage::Fragment), ("image_sample_c", Stage::Fragment),
            ("image_sample_c_l", Stage::Compute), ("image_sample_cl", Stage::Fragment), ("image_sample_d_cl", Stage::Fragment), ("image_sample_b_cl", Stage::Fragment),
            ("image_gather4", Stage::Fragment), ("image_gather4_c", Stage::Fragment), ("image_sample", Stage::Compute), ("image_sample_b", Stage::Compute),
            ("image_load", Stage::Compute), ("image_load_mip", Stage::Compute), ("image_store", Stage::Compute), ("image_store_mip", Stage::Compute),
            ("image_atomic_add", Stage::Compute),
        ];
        for (form, stage) in forms {
            let class = if form.starts_with("image_atomic") { NumClass::Uint } else { NumClass::Float };
            let (on, off) = match (bindless_translation_of(form, *stage, true, class), bindless_translation_of(form, *stage, false, class)) {
                (Ok(on), Ok(off)) => (on, off),
                // A form the translation refuses refuses the same with the feedback on (the image op is not made at all).
                (Err(on), Err(off)) => {
                    assert_eq!(on, off, "{form}");
                    continue;
                }
                (on, off) => panic!("{form}: {:?} / {:?}", on.err(), off.err()),
            };
            let (m_on, m_off) = (ops_of(&on), ops_of(&off));
            // (The image atomic's own operation is the one atomic a translation without the feedback has.)
            assert_eq!(atomics(&m_off), usize::from(form.starts_with("image_atomic")), "{form}: a translation without the feedback has no atomic of its own");
            assert!(atomics(&m_on) >= atomics(&m_off) + 3, "{form}: the bank's finest level, its count and the wrap flag: {}", atomics(&m_on));
            assert!(count(&m_on, Op::GroupNonUniformUMin) >= 1 && count(&m_on, Op::GroupNonUniformIAdd) >= 1, "{form}: the lanes of a subgroup add once");
            assert_eq!(on.bindings.len(), off.bindings.len(), "{form}: the buffer is reached by address");
            assert!(lod_form(form, *stage, false).handled(), "{form}");
        }
    }

    /// Per form, what the level is made of (Vulkan "LOD Query", "LOD Operation", "Scale Factor", "Image Level(s) Selection"; RDNA2 ISA Table 44 `_CL`):
    /// the query, the gradient's size query and logarithm, the clamp's minimum, the operand's minimum, and the view's base level (the info word's
    /// bits 24..27) in every one.
    #[test]
    fn each_form_s_level_is_made_of_the_documented_operations() {
        let ext = |m: &Module, op: GLOp| {
            m.functions
                .iter()
                .flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter()))
                .filter(|i| i.class.opcode == Op::ExtInst && i.operands.iter().any(|o| matches!(o, Operand::LiteralExtInstInteger(x) if *x == op as u32)))
                .count()
        };
        let constants = |m: &Module| -> Vec<u32> {
            m.types_global_values.iter().filter(|i| i.class.opcode == Op::Constant).filter_map(|i| i.operands.iter().find_map(|o| if let Operand::LiteralBit32(x) = o { Some(*x) } else { None })).collect()
        };
        let make = |form: &str, stage: Stage| {
            let on = ops_of(&bindless_translation(form, stage, true).unwrap_or_else(|e| panic!("{form}: {e}")));
            let off = ops_of(&bindless_translation(form, stage, false).unwrap());
            (on, off)
        };
        for (form, stage, query, size, log2, fmin, umin) in [
            // (form, stage, OpImageQueryLod, OpImageQuerySizeLod, Log2, FMin, UMin) added by the feedback
            ("image_sample", Stage::Fragment, 1, 0, 0, 0, 1),
            ("image_sample_cl", Stage::Fragment, 1, 0, 0, 1, 1),
            ("image_sample_b", Stage::Fragment, 1, 0, 0, 0, 1),
            ("image_sample_b_cl", Stage::Fragment, 1, 0, 0, 1, 1),
            ("image_sample_l", Stage::Compute, 0, 0, 0, 0, 1),
            ("image_sample_lz", Stage::Compute, 0, 0, 0, 0, 1),
            ("image_sample_d", Stage::Fragment, 0, 1, 1, 0, 1),
            ("image_sample_d_cl", Stage::Fragment, 0, 1, 1, 1, 1),
            ("image_sample_cd", Stage::Compute, 0, 1, 1, 0, 1),
            // Compare counts as the plain sample of its LOD form.
            ("image_sample_c", Stage::Fragment, 1, 0, 0, 0, 1),
            ("image_sample_c_l", Stage::Compute, 0, 0, 0, 0, 1),
            // The base level: no query, no logarithm.
            ("image_gather4", Stage::Fragment, 0, 0, 0, 0, 1),
            ("image_sample", Stage::Compute, 0, 0, 0, 0, 1),
            ("image_sample_b", Stage::Compute, 0, 0, 0, 0, 1),
        ] {
            let (on, off) = make(form, stage);
            let d = |a: usize, b: usize| a as i64 - b as i64;
            assert_eq!(d(count(&on, Op::ImageQueryLod), count(&off, Op::ImageQueryLod)), query, "{form}: OpImageQueryLod");
            assert_eq!(d(count(&on, Op::ImageQuerySizeLod), count(&off, Op::ImageQuerySizeLod)), size, "{form}: OpImageQuerySizeLod");
            assert_eq!(d(ext(&on, GLOp::Log2), ext(&off, GLOp::Log2)), log2, "{form}: log2 of rho");
            assert!(ext(&on, GLOp::FMin) as i64 - ext(&off, GLOp::FMin) as i64 >= fmin, "{form}: the _cl operand's minimum");
            assert!(ext(&on, GLOp::UMin) > ext(&off, GLOp::UMin) || umin == 0, "{form}: the level is capped at the game's largest");
            assert!(constants(&on).contains(&INFO_BASE_SHIFT) && constants(&on).contains(&MAX_LEVEL), "{form}: the base level is added from the info word");
            assert!(!constants(&off).contains(&INFO_BASE_SHIFT), "{form}: nothing of the feedback without it");
        }
        // Without `_cl` no clamp minimum is added beyond the chain's own.
        let (a, _) = make("image_sample_d", Stage::Fragment);
        let (b, _) = make("image_sample_d_cl", Stage::Fragment);
        assert_eq!(ext(&b, GLOp::FMin), ext(&a, GLOp::FMin) + 1);
    }

    /// A load, a store and an atomic count their level operand (view relative, clamped to the view's last level: one UMin of the operand with the
    /// info word's level count), the forms without an operand the base level (no clamp, no operand read); the mip forms read one more address dword.
    #[test]
    fn load_store_and_atomic_count_their_level_operand() {
        let umin = |m: &Module| {
            m.functions
                .iter()
                .flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter()))
                .filter(|i| i.class.opcode == Op::ExtInst && i.operands.iter().any(|o| matches!(o, Operand::LiteralExtInstInteger(x) if *x == GLOp::UMin as u32)))
                .count()
        };
        for (form, operand) in [("image_load", false), ("image_load_mip", true), ("image_store", false), ("image_store_mip", true), ("image_atomic_add", false)] {
            let class = if form.starts_with("image_atomic") { NumClass::Uint } else { NumClass::Float };
            let on = ops_of(&bindless_translation_of(form, Stage::Compute, true, class).unwrap_or_else(|e| panic!("{form}: {e}")));
            let off = ops_of(&bindless_translation_of(form, Stage::Compute, false, class).unwrap());
            // The cap at the game's largest level is one UMin in every form; the operand's clamp to the view's last level is a second one.
            assert!(umin(&on) - umin(&off) >= if operand { 2 } else { 1 }, "{form}: {} {}", umin(&on), umin(&off));
            assert_eq!(count(&on, Op::ImageQueryLod), 0, "{form}: no query");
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
            assert_eq!(atomics(&m_off), 0, "{form}: a translation without the feedback has no atomic");
            assert!(!m_on.annotations.iter().any(|i| i.operands.iter().any(|o| matches!(o, Operand::BuiltIn(BuiltIn::HelperInvocation)))), "{form}: no helper invocation in a compute stage");
            // The fixed layout carries no binding for the feedback and no other binding: the buffer is reached by the address in the stage's data.
            assert!(!on.bindings.iter().any(|b| b.kind == BindingKind::LodStats));
            assert_eq!(on.bindings.len(), off.bindings.len(), "{form}");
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
        let w = info_word(77, 0, 5, 0x180);
        assert_eq!(w & INFO_BANK_MASK, 77);
        assert_eq!((w >> INFO_LEVELS_SHIFT) & 0xF, 4);
        assert_eq!((w >> INFO_MIN_LOD_SHIFT) & 0xFFF, 0x180);
        assert_eq!((w >> INFO_BASE_SHIFT) & 0xF, 0);
        assert!(w >= LOD_INFO_ENABLED);
        // The base level has its own four bits, whatever the other fields hold.
        for base in 0..16 {
            let w = info_word(255, base, 15, 0xFFF);
            assert_eq!((w >> INFO_BASE_SHIFT) & 0xF, base);
            assert_eq!((w >> INFO_LEVELS_SHIFT) & 0xF, 14);
            assert_eq!((w >> INFO_MIN_LOD_SHIFT) & 0xFFF, 0xFFF);
            assert_eq!(w & INFO_BANK_MASK, 255);
            assert_eq!(w >> 28, 8, "only the enable above the base level");
        }
        assert_eq!(info_word(255, 0, 1, 0) & 0xFFFF, 255);
        let s = sampler_info(-0.5, 0.25, 12.0, 15.0, true);
        assert_eq!(f32::from_bits(s[0]), -0.5);
        assert_eq!((f32::from_bits(s[1]), f32::from_bits(s[2])), (0.25, 12.0));
        assert_eq!(f32::from_bits(s[3] & 0x7FFF_FFFF), 15.0);
        assert_eq!(s[3] >> 31, 1);
        assert_eq!(sampler_info(0.0, 0.0, 1.0, 2.0, false)[3] >> 31, 0);
    }

    #[test]
    fn the_level_a_sample_reads_follows_the_vulkan_selection_for_every_mode() {
        let lvl = |lambda: f32, min: f32, max: f32, q: u32, vmin: f32, nearest: bool, base: u32| finest_level(lambda, None, min, max, q, vmin, nearest, base);
        // LINEAR: floor of the clamped level; NEAREST: rounded, a half is the device's (the estimate rounds it up).
        assert_eq!(lvl(2.7, 0.0, 15.0, 9, 0.0, false, 0), 2);
        assert_eq!(lvl(2.7, 0.0, 15.0, 9, 0.0, true, 0), 3);
        assert_eq!(lvl(-3.0, 0.0, 15.0, 9, 0.0, false, 0), 0, "magnification reads level 0");
        assert_eq!(lvl(20.0, 0.0, 15.0, 9, 0.0, false, 0), 9, "the view's last level");
        assert_eq!(lvl(20.0, 0.0, 4.5, 9, 0.0, false, 0), 4, "the sampler's maximum LOD");
        assert_eq!(lvl(0.0, 2.0, 15.0, 9, 0.0, false, 0), 2, "the sampler's minimum LOD");
        assert_eq!(lvl(0.0, 0.0, 15.0, 9, 3.0, false, 0), 3, "the view's minimum LOD");
        assert_eq!(lvl(0.0, 0.0, 15.0, 9, 2.75, false, 0), 2, "the view's minimum LOD fraction is the float: floor(2.75)");
        assert_eq!(lvl(0.0, 0.0, 15.0, 9, 2.75, true, 0), 3, "and rounds as the float in NEAREST mode");
        assert_eq!(lvl(4.5, 0.0, 15.0, 9, 0.0, true, 0), 5, "a nearest tie is the device's choice: the estimate takes floor(d + 0.5)");
        assert_eq!(lvl(4.5, 0.0, 15.0, 9, 0.0, false, 0), 4, "no tie in LINEAR");
        assert_eq!(lvl(4.0, 0.0, 15.0, 9, 0.0, true, 0), 4);
        // A view's base level is added (RDNA2 ISA Table 45: base level, the largest mip level in the view): the level is absolute.
        assert_eq!(lvl(0.0, 0.0, 15.0, 5, 0.0, false, 2), 2, "a level-0 sample of a view based at 2 counts 2");
        assert_eq!(lvl(1.2, 0.0, 15.0, 5, 0.0, false, 2), 3);
        assert_eq!(lvl(9.0, 0.0, 15.0, 5, 0.0, false, 2), 7, "the view's last level, absolute");
        assert_eq!(lvl(13.0, 0.0, 15.0, 12, 0.0, false, 5), MAX_LEVEL, "the game's field holds 14 at most");
        // `_cl` (RDNA2 ISA Table 44: "no larger than this value") clamps the computed LOD from above, before the sampler's own clamps.
        assert_eq!(finest_level(6.0, Some(2.5), 0.0, 15.0, 9, 0.0, false, 0), 2);
        assert_eq!(finest_level(1.0, Some(2.5), 0.0, 15.0, 9, 0.0, false, 0), 1, "a clamp above the LOD changes nothing");
        assert_eq!(finest_level(6.0, Some(0.5), 3.0, 15.0, 9, 0.0, false, 0), 3, "the sampler's minimum LOD still applies after the clamp");
    }

    #[test]
    fn the_estimates_of_the_other_forms_follow_their_rules() {
        // Gradients (Vulkan "Scale Factor" lower bound, the larger axis): a 256x256 level 0, 1/128 texel-space step on x, a quarter of it on y.
        let size = [256.0, 256.0];
        assert!((gradient_lambda(&[1.0 / 128.0, 0.0], &[0.0, 1.0 / 512.0], &size) - 1.0).abs() < 1e-6, "rho_x = 2 texels: log2 = 1");
        assert!((gradient_lambda(&[0.0, 0.0], &[0.0, 1.0 / 32.0], &size) - 3.0).abs() < 1e-6, "the larger axis is the y one: 8 texels");
        assert!((gradient_lambda(&[3.0 / 256.0, 4.0 / 256.0], &[0.0, 0.0], &size) - 5f32.log2()).abs() < 1e-6, "a length, not a component: sqrt(9 + 16)");
        assert_eq!(gradient_lambda(&[0.0, 0.0], &[0.0, 0.0], &size), f32::NEG_INFINITY, "no footprint: the lowest level after the clamps");
        assert_eq!(finest_level(gradient_lambda(&[0.0, 0.0], &[0.0, 0.0], &size), None, 0.0, 15.0, 8, 0.0, false, 0), 0);
        assert_eq!(finest_level(gradient_lambda(&[1.0 / 16.0, 0.0], &[0.0, 0.0], &size), None, 0.0, 15.0, 8, 0.0, false, 3), 3 + 4);
        // Implicit: the card's own query x, the clamp operand above, the base added.
        assert_eq!(implicit_level(2.7, None, 0), 2);
        assert_eq!(implicit_level(2.7, None, 2), 4);
        assert_eq!(implicit_level(-1.0, None, 0), 0);
        assert_eq!(implicit_level(2.7, Some(1.5), 0), 1);
        assert_eq!(implicit_level(2.7, Some(-4.0), 1), 1, "a clamp below zero is the first level");
        assert_eq!(implicit_level(20.0, None, 0), MAX_LEVEL);
        // Load, store, atomic: the operand, view relative, clamped to the view's last level; the base level where there is none.
        assert_eq!(operand_level(Some(3), 5, 0), 3);
        assert_eq!(operand_level(Some(9), 5, 0), 5, "past the view's last level");
        assert_eq!(operand_level(Some(3), 5, 2), 5, "the view starts at 2");
        assert_eq!(operand_level(None, 5, 2), 2, "a load without a level operand reads the view's level 0, absolute 2");
        assert_eq!(operand_level(None, 0, 0), 0);
        assert_eq!(operand_level(Some(u32::MAX), 14, 0), MAX_LEVEL);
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
