//! Compute programs in the native shader-object store (lane F, DRAFT-S2-COMPUTE-STORE).
//!
//! The compute form of the store: a captured compute registration (`ComputeCapture`: the shader
//! object's header, its code, its dispatch modifier), the lowering of it to SPIR-V through the
//! existing translator path with the uniform SGPR block (`lower`), the built record
//! (`ComputeProgram`, own magic, own files), and the lookup lane G's dispatch consumer calls
//! (`ComputeIndex`, the contract types in `contract`).
//!
//! Strict: anything the capture, the translator or the recipe cannot express refuses by name
//! (`Refusal`) and is counted (`Census`). The old core's pipelines, pcache files, learned lines and
//! tune lists are never read to decide anything here: the native spec is one frozen set
//! (`native_spec`). The existing shader store and the old pipeline cache are never written.

use super::{
    Binding, Bytes, MAX_BINDINGS, MAX_CODE_WORDS, MAX_HEADER_BYTES, StageRecord, atomic_write, child,
    put_bytes, put_u32, put_u64, read_limited, seal,
};
use super::recipe::{self, RecipeRow};
use crate::gpu::native_frame::issue::allwhy::what_if::translation_seal::{Adopted, stored};
use crate::gpu::native_pass::direct::bindings::ResourceWriteBits;
use crate::gpu::native_pass::direct::store_id::Fnv;
use crate::gpu::desc::{Tsharp, Vsharp};
use crate::gpu::native_frame::compute::{WhatIfComputeResources, buffer_spec, common_table_spec, image_spec, spec_fits};
use crate::gpu::shaders::{self, Resolved, hash_words};
use crate::gpu::spirv_code;
use rdna::analysis::{Plan, ResKind};
use rdna::translate::{self as tr, BindingKind, ResSpec, Spec, Stage};
use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const CAPTURE_MAGIC: &[u8; 8] = b"DSA7CC02";
const PROGRAM_MAGIC: &[u8; 8] = b"DSA7CP02";
const SHAPE_MAGIC: &[u8; 8] = b"DSA7CD01";
/// The most compute programs one capture or one store keeps (the old store's 3,901 codes and 12,951
/// exact specs are below it; DRAFT-S2-COMPUTE-STORE section 5).
pub(crate) const MAX_COMPUTE_PROGRAMS: usize = 16_384;
const MAX_PROGRAM_BYTES: usize = 8 * (MAX_CODE_WORDS + MAX_HEADER_BYTES) + 16 * MAX_BINDINGS + 4096;

// SH registers of a compute header (dword index from 0xB000, as `agc::program_register` and
// `precompile::created` name them).
pub(crate) const REG_PGM_LO: u32 = 0x20C;
pub(crate) const REG_NUM_THREAD_X: u32 = 0x207;
pub(crate) const REG_RSRC2: u32 = 0x213;
/// COMPUTE_PGM_RSRC1 (Mesa gfx103 byte offset 0xB848, the register before COMPUTE_PGM_RSRC2 0xB84C): the program's float mode.
pub(crate) const REG_RSRC1: u32 = 0x212;
/// RSRC2 bits: USER_SGPR count 1..5, TGID_X/Y/Z_EN 7..9, TG_SIZE_EN 10, TIDIG_COMP_CNT 11..12, LDS_SIZE 15..23.
const RSRC2_USER_SGPRS: (u32, u32) = (1, 0x1F);
const RSRC2_TG_SIZE_EN: u32 = 1 << 10;
const RSRC2_LDS: (u32, u32) = (15, 0x1FF);
/// The most user SGPRs the old core takes (`shaders.rs` `cs_spec` clamps at 16); native refuses above.
pub(crate) const MAX_USER_SGPRS: u32 = 16;
/// The most workgroup invocations the build admits (the old rule, `precompile::local_ok`); the load
/// checks the device's own limit.
pub(crate) const MAX_WORKGROUP: u64 = 1024;
/// The most workgroup memory an RDNA 2 workgroup has: 16384 dwords, 64 kB (RDNA2 ISA 2.3.1), 128 LDS_SIZE units. The translator clamps above
/// this with a warning (`translate/mem.rs` `LDS_MAX_DWORDS`); native refuses by name instead (`lds_size_over_isa_limit`). What the device
/// holds is its own figure (`device_workgroup_fits`: `lds_over_limit`).
pub(crate) const MAX_LDS_DWORDS: u32 = 16_384;

/// The refusal of a workgroup of `local` invocations and `lds_dwords` of workgroup memory the device's limits do not hold
/// (`offer::Offer::workgroup_fits`, under the engine's own ceilings `MAX_WORKGROUP` and `MAX_LDS_DWORDS`). Without a device offer
/// (a unit test that builds no device) the engine's ceilings are all there is.
pub(crate) fn device_workgroup_fits(local: [u32; 3], lds_dwords: u32) -> Result<(), Refusal> {
    let Some(offer) = crate::gpu::offer::current() else { return Ok(()) };
    match offer.workgroup_fits(local, MAX_WORKGROUP, u64::from(lds_dwords) * 4, u64::from(MAX_LDS_DWORDS) * 4) {
        Ok(()) => Ok(()),
        Err(name) if name == refusal::LDS_OVER_LIMIT => Err(Refusal::with(name, format!("{lds_dwords} dwords, the device's limit"))),
        Err(name) => Err(Refusal::with(name, format!("{}x{}x{}, the device's limit", local[0], local[1], local[2]))),
    }
}

/// A refusal: a short stable name (counted), and the detail that is not part of the count.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct Refusal {
    pub name: String,
    pub detail: String,
}

impl Refusal {
    pub(super) fn new(name: impl Into<String>) -> Self {
        Self { name: name.into(), detail: String::new() }
    }

    pub(super) fn with(name: impl Into<String>, detail: impl Into<String>) -> Self {
        Self { name: name.into(), detail: detail.into() }
    }
}

impl fmt::Display for Refusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.detail.is_empty() { f.write_str(&self.name) } else { write!(f, "{} ({})", self.name, self.detail) }
    }
}

impl From<Refusal> for String {
    fn from(refusal: Refusal) -> String {
        refusal.to_string()
    }
}

/// The names of this module's own refusals (DRAFT-S2-COMPUTE-STORE section 7, plus the ones the
/// census found it needs). The recipe's and the translator's own words pass through as
/// `recipe_*` / `translate_refused`.
pub(crate) mod refusal {
    pub const HEADER_UNREADABLE: &str = "compute_header_unreadable";
    pub const HEADER_REG_MISSING: &str = "compute_header_reg_missing";
    pub const HEADER_REG_DUPLICATE: &str = "compute_header_reg_duplicate";
    pub const CODE_UNDECODABLE: &str = "compute_code_undecodable";
    pub const CODE_TOO_LARGE: &str = "compute_code_too_large";
    pub const PARTIAL_GROUP: &str = "partial_group";
    pub const WORKGROUP_OVER_LIMIT: &str = "workgroup_over_limit";
    pub const USER_SGPR_OVER_16: &str = "user_sgpr_over_16";
    /// COMPUTE_PGM_RSRC2.TG_SIZE_EN with a program that reads the thread group size word in a way that exposes its `ordered_append_term`
    /// bits [17:6] (RDNA2 ISA 3.12.2 names the field, no source gives a value: `reguse::tg_size_term_read`).
    pub const TG_SIZE_TERM_READ: &str = "tg_size_append_term_read";
    pub const LDS_OVER_LIMIT: &str = "lds_over_limit";
    /// COMPUTE_PGM_RSRC2.LDS_SIZE above 128 units (16384 dwords): no wave of the console has more workgroup memory (RDNA2 ISA 2.3.1, "up to 64kB").
    pub const LDS_SIZE_OVER_ISA_LIMIT: &str = "lds_size_over_isa_limit";
    pub const RESOURCE_SPEC_UNKNOWN: &str = "resource_spec_unknown";
    pub const RESOURCE_SPEC_COUNT: &str = "resource_spec_count";
    pub const TRANSLATE_REFUSED: &str = "translate_refused";
    pub const TRANSLATOR_WARNING: &str = "translator_warning";
    pub const BINDING_UNSUPPORTED: &str = "compute_binding_unsupported";
    /// An image table in a program that is not in the bindless form (its entries are elements of the bindless table's array).
    pub const IMAGE_TABLE: &str = "compute_image_table";
    pub const SGPR_BLOCK_NOT_UNIFORM: &str = "sgpr_block_not_uniform";
    /// A cross-lane form (DPP, permlane, lane read, LDS lane exchange) no measurement has proven where it stands (`lanes`).
    pub const CROSS_LANE_UNPROVEN: &str = "cross_lane_unproven";
    /// The dispatch's resources are not the ones the program's own analysis lists (their kinds or count differ).
    pub const RESOURCE_PLAN_DIFFERS: &str = "resource_plan_differs";
    /// A subgroup operation after a divergence in a program, on a device that does not offer maximal reconvergence
    /// (`offer_modes::reconvergence_refusal`).
    pub const RECONVERGENCE_NOT_OFFERED: &str = crate::gpu::offer_modes::REFUSAL_RECONVERGENCE;
}

// ---------------------------------------------------------------------------------------------
// Capture: the registered header and code
// ---------------------------------------------------------------------------------------------

/// A compute shader object as the game registered it (stage 0): what the store needs to lower it
/// and what a dispatch cannot say. The header is the 0x1e bytes at H+0x40 and the CX and SH register
/// pairs, with the program address pair zeroed (`normalize_header`); the code is the program up to
/// its last decoded instruction, so `code_hash` is the registered content hash lane G's dispatch
/// consumer computes (`hash_words` over the same words).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ComputeCapture {
    pub header: Vec<u8>,
    pub code: Vec<u32>,
    pub code_hash: u64,
    /// The specials block's DISPATCH_MODIFIER (`agc::specials`), which the header's register pairs do
    /// not carry. 0 and not known when `from_registers`.
    pub modifier: u32,
    /// There is no shader object next to the code (an eboot-resident program): the header is the
    /// registers every dispatch of the program ran with (`from_dispatch_registers`), and the modifier is absent.
    pub from_registers: bool,
}

impl ComputeCapture {
    /// The capture of `header`, the words from the program's address (at least its extent), and the
    /// modifier. Refuses a header that is not a compute header and code that does not decode.
    pub(crate) fn new(header: Vec<u8>, code: &[u32], modifier: u32) -> Result<Self, Refusal> {
        ComputeRegs::read(&header)?;
        let insts = rdna::decode_native_program(code).map_err(|e| Refusal::with(e.native_refusal().unwrap_or(refusal::CODE_UNDECODABLE), e.0))?;
        let last = insts.last().ok_or_else(|| Refusal::new(refusal::CODE_UNDECODABLE))?;
        let words = ((last.pc / 4 + u32::from(last.len)) as usize).min(code.len());
        if words > MAX_CODE_WORDS {
            return Err(Refusal::new(refusal::CODE_TOO_LARGE));
        }
        let code = code[..words].to_vec();
        Ok(Self { code_hash: hash_words(&code), header, code, modifier, from_registers: false })
    }

    /// The capture of a program with no shader object, from the registers its dispatches ran with: the
    /// 0x1e fixed bytes all zero (no stage facts), then the SH pairs the lowering reads (the program
    /// address pair zeroed as `normalize_header` leaves it, the thread counts, RSRC1, RSRC2). The caller proves
    /// the dispatches agree; the modifier is absent.
    pub(crate) fn from_dispatch_registers(code: &[u32], rsrc1: u32, rsrc2: u32, num_thread: [u32; 3]) -> Result<Self, Refusal> {
        let mut header = vec![0u8; 0x1e];
        let pairs = [(REG_PGM_LO, 0), (REG_PGM_LO + 1, 0), (REG_NUM_THREAD_X, num_thread[0]), (REG_NUM_THREAD_X + 1, num_thread[1]),
            (REG_NUM_THREAD_X + 2, num_thread[2]), (REG_RSRC1, rsrc1), (REG_RSRC2, rsrc2)];
        header[0x1c] = pairs.len() as u8;
        for (reg, value) in pairs {
            header.extend_from_slice(&reg.to_le_bytes());
            header.extend_from_slice(&value.to_le_bytes());
        }
        Ok(Self { from_registers: true, ..Self::new(header, code, 0)? })
    }

    /// Names the record: the header, the code and the modifier.
    pub(crate) fn id(&self) -> u64 {
        let mut hash = Fnv::new();
        hash.u32(self.header.len() as u32);
        hash.bytes(&self.header);
        hash.u32(self.code.len() as u32);
        for &word in &self.code {
            hash.u32(word);
        }
        hash.u32(self.modifier);
        hash.bytes(&[u8::from(self.from_registers)]);
        hash.finish()
    }

    pub(crate) fn encode(&self) -> Vec<u8> {
        let mut out = CAPTURE_MAGIC.to_vec();
        put_bytes(&mut out, &self.header);
        put_u32(&mut out, self.code.len() as u32);
        for &word in &self.code {
            put_u32(&mut out, word);
        }
        put_u64(&mut out, self.code_hash);
        put_u32(&mut out, self.modifier);
        out.push(u8::from(self.from_registers));
        seal(&mut out);
        out
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, String> {
        let mut input = Bytes::checked(bytes, CAPTURE_MAGIC)?;
        let header: Vec<u8> = input.bytes(MAX_HEADER_BYTES)?.into();
        let words = input.len(MAX_CODE_WORDS)?;
        let code: Vec<u32> = input.take(words * 4)?.chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect();
        let code_hash = input.u64()?;
        let modifier = input.u32()?;
        let from_registers = input.boolean()?;
        input.end()?;
        if code.is_empty() || hash_words(&code) != code_hash {
            return Err("stored code does not match its hash".into());
        }
        if from_registers && modifier != 0 {
            return Err("a header made from registers has no modifier".into());
        }
        ComputeRegs::read(&header).map_err(|e| e.to_string())?;
        Ok(Self { header, code, code_hash, modifier, from_registers })
    }

    pub(crate) fn write(&self, dir: &Path) -> Result<(), String> {
        let dir = child(dir, "compute")?;
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let path = child(&dir, format!("{:016x}.a7cc", self.id()))?;
        atomic_write(&path, &self.encode()).map_err(|e| e.to_string())
    }

    pub(crate) fn read(path: &Path) -> Result<Self, String> {
        Self::decode(&read_limited(path, MAX_PROGRAM_BYTES).map_err(|e| e.to_string())?)
    }
}

/// The registers the lowering reads from a compute header, each from its own SH pair. A register
/// that is missing or listed twice refuses by name (the old core's `unwrap_or(0)` and
/// `unwrap_or(1)` read them leniently: `hle/libs/agc.rs`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ComputeRegs {
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub num_thread: [u32; 3],
}

impl ComputeRegs {
    /// The SH register pairs of a header, (register, value), after validating its layout: 0x1e
    /// fixed bytes, then the CX pairs, then the SH pairs, nothing else (a compute header carries no
    /// semantic words).
    pub(crate) fn sh_pairs(header: &[u8]) -> Result<Vec<(u32, u32)>, Refusal> {
        let bad = |why: &str| Refusal::with(refusal::HEADER_UNREADABLE, why);
        let cx = usize::from(*header.get(0x1b).ok_or_else(|| bad("short"))?);
        let sh = usize::from(*header.get(0x1c).ok_or_else(|| bad("short"))?);
        if header.get(0x1a) != Some(&0) {
            return Err(bad("not a compute stage"));
        }
        let pairs = header.get(0x1e + 8 * cx..).ok_or_else(|| bad("short"))?;
        if pairs.len() != 8 * sh {
            return Err(bad("length differs from the pair counts"));
        }
        Ok(pairs.chunks_exact(8).map(|p| {
            (u32::from_le_bytes(p[..4].try_into().unwrap()), u32::from_le_bytes(p[4..].try_into().unwrap()))
        }).collect())
    }

    pub(crate) fn read(header: &[u8]) -> Result<Self, Refusal> {
        let pairs = Self::sh_pairs(header)?;
        let one = |reg: u32| -> Result<u32, Refusal> {
            let mut values = pairs.iter().filter(|p| p.0 == reg).map(|p| p.1);
            let value = values.next().ok_or_else(|| Refusal::with(refusal::HEADER_REG_MISSING, format!("{reg:#x}")))?;
            if values.next().is_some() {
                return Err(Refusal::with(refusal::HEADER_REG_DUPLICATE, format!("{reg:#x}")));
            }
            Ok(value)
        };
        let num_thread = [one(REG_NUM_THREAD_X)?, one(REG_NUM_THREAD_X + 1)?, one(REG_NUM_THREAD_X + 2)?];
        // COMPUTE_PGM_RSRC1 holds the program's float mode: a header without it refuses by name (`float_mode_header_missing`).
        let rsrc1 = match one(REG_RSRC1) {
            Err(r) if r.name == refusal::HEADER_REG_MISSING => return Err(Refusal::with(rdna::translate::floatmode::refusal::HEADER_MISSING, format!("{REG_RSRC1:#x}"))),
            other => other?,
        };
        Ok(Self { rsrc1, rsrc2: one(REG_RSRC2)?, num_thread })
    }

    /// The program's float mode (RSRC1's FLOAT_MODE, DX10_CLAMP, IEEE_MODE, FP16_OVFL).
    pub(crate) fn float_mode(&self) -> rdna::translate::floatmode::FloatMode {
        rdna::translate::floatmode::FloatMode::from_rsrc1(Stage::Compute, self.rsrc1)
    }

    /// The program's own VGPR allocation, RSRC1's VGPRS field (`Spec::vgprs`): what the translation checks an M0-relative VGPR index against.
    pub(crate) fn vgprs(&self, wave64: bool) -> rdna::vgprs::Allocation {
        rdna::vgprs::Allocation::of_field(self.rsrc1, wave64)
    }

    pub(crate) fn user_sgprs(&self) -> u32 {
        Self::user_sgpr_count(self.rsrc2)
    }

    pub(crate) fn user_sgpr_count(rsrc2: u32) -> u32 {
        (rsrc2 >> RSRC2_USER_SGPRS.0) & RSRC2_USER_SGPRS.1
    }

    /// The thread ids the launch initialises, for the analysis (`rdna::analysis::Seeds::of_launch`): the same seeds the dispatch
    /// takes from its own registers (`native_frame::compute::tid_seeds`), so the translation and the run agree on which global
    /// pointers have a proven extent (`rdna::translate::unproven_global`).
    pub(crate) fn seeds(&self) -> rdna::analysis::Seeds {
        rdna::analysis::Seeds::of_launch(self.num_thread, self.rsrc2)
    }

    pub(crate) fn lds_dwords(&self) -> u32 {
        ((self.rsrc2 >> RSRC2_LDS.0) & RSRC2_LDS.1) * 128
    }
}

// ---------------------------------------------------------------------------------------------
// The native spec: one frozen set
// ---------------------------------------------------------------------------------------------

/// The specialization every native compute program is translated with. One frozen set, not the old
/// core's tune switches: the canonical store form (`code_base` 0), the wave size and thread-group size
/// from the object's own header and the dispatch's wave bit, structured control flow with dominator
/// nesting, one variable per register, lane guards, per-mip storage views, known-active lanes, hardware
/// bounds for scalar loads, the portable lane model (no per-lane, lockstep-off, subgroup-wave or
/// subgroup-append mode: `shaders::apply_modes` takes none of them on any device, they rely on how a
/// driver treats lanes that are off), no LOD statistics here (`lower_with` adds the fixed layout's feedback where the code and the device have it), no mirror marks, no batching,
/// no device addresses, and the uniform SGPR block (`sgpr_ubo` 1, no push constant). The set is the
/// default the old store's compute specs carry (`K` lines), minus the diagnosis modes and the mirror.
pub(crate) fn native_spec(regs: &ComputeRegs, wave64: bool, resources: Vec<ResSpec>) -> Spec {
    use rdna::translate::MrtSpec;
    Spec {
        stage: Stage::Compute,
        user_sgprs: regs.user_sgprs().min(MAX_USER_SGPRS) as u16,
        user_base: 0,
        code_base: 0,
        wave64,
        ps_input_addr: 0,
        ps_inputs: Vec::new(),
        sample_mode: Default::default(),
        barycentric: false,
        bary_gs: false,
        mrt: [MrtSpec::default(); 8],
        cs_local_size: [regs.num_thread[0] & 0xFFFF, regs.num_thread[1] & 0xFFFF, regs.num_thread[2] & 0xFFFF],
        cs_rsrc2: regs.rsrc2,
        resources,
        binding_base: 0,
        probe: None,
        dump: None,
        force_dispatcher: false,
        dispatcher_for_loops: false,
        dom_nest: true,
        reg_vars: true,
        lane_guards: true,
        mip_views: true,
        lod_stats: false,
        lod_lean: false,
        early_tests: false,
        early_ok: false,
        per_lane: false,
        lane_votes: false,
        lockstep_off: false,
        sg_waves: false,
        sg_appends: false,
        known_active: true,
        hw_bounds: true,
        base_instance_sgpr: None,
        sgpr_pc: None,
        addresses: false,
        batched: false,
        write_marks: false,
        marks_untouched: false,
        touch_test: false,
        pkrtz_rtz: true,
        bindless: false,
        clip_planes: false,
        out_semantics: Vec::new(),
        lane_identity: true,
        stencil_dropped: false,
        lane_pad: false,
        partial_tail: false,
        vertex_input_limit: None,
        float_mode: Some(regs.float_mode()),
        vgprs: Some(regs.vgprs(wave64)),
        tests_declare: rdna::translate::TestsDeclare::Nothing,
        pops_interlock: false,
        smask_dropped: false,
        mrtz_alpha_color0: false,
        post_depth_coverage: false,
        ps_words: rdna::translate::PsWords::default(),
        vs_out: None,
        ps_out: rdna::translate::psout::PsOut::default(),
        pa_form: Default::default(),
        alpha_fold: None,
        mark_twice: false,
        touch_twice: false,
        part_twice: false,
        dep_loads: false,
        marks_part: false,
        marks_held: false,
        sgpr_ubo: 1,
        gpu_loads: 0,
        gpu_res: 0,
        pt_linear: false,
        outlier: None,
    }
}

// ---------------------------------------------------------------------------------------------
// Lowering
// ---------------------------------------------------------------------------------------------

/// What a dispatch needs to know of one resource of a stored program (lane G's `CsBinding`).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Resource {
    /// The program's resource index (the translator's plan order).
    pub res: u32,
    pub kind: contract::BindKind,
    pub writes: bool,
}

/// The resource list of a stored program, read from its recipe's Resource rows (`recipe::resource_rows`), as `lower_with` lists it
/// from the translation's plan: the same indices, kinds and write flags. None when the rows are not in plan order (index 0, 1, ...).
pub(crate) fn resources_of_recipe(rows: &[RecipeRow]) -> Option<Vec<Resource>> {
    recipe::resource_rows(rows).into_iter().enumerate().map(|(i, (index, kind, writes))| {
        (index as usize == i).then_some(Resource {
            res: index,
            kind: match kind {
                recipe::RowKind::Buffer => contract::BindKind::Buffer,
                recipe::RowKind::Image => contract::BindKind::Image,
                recipe::RowKind::ImageTable => contract::BindKind::ImageTable,
                recipe::RowKind::Sampler => contract::BindKind::Sampler,
            },
            writes,
        })
    }).collect()
}

/// The result of lowering one compute registration for one wave size and resource spec.
pub(crate) struct Lowered {
    pub program: ComputeProgram,
    /// The module words as the object store hashes and builds them.
    pub spirv: Vec<u32>,
    pub recipe: Vec<RecipeRow>,
    pub resources: Vec<Resource>,
    pub warnings: Vec<String>,
    /// The invocations the program's group has past its threads (`Spec::lane_pad`): 0 for a group that is not padded.
    pub group_padded_lanes: u32,
}

fn binding_refusal(kind: BindingKind, bindless: bool, addresses: bool) -> Option<&'static str> {
    Some(match kind {
        // The loop watchdog (`Output::bindings`, a scratch buffer the translation writes when an invocation
        // leaves a loop that ran too long) is a PC safety binding, not the game's: the layout carries it, the
        // recipe does not (`ComputeProgram::watchdog`), and whoever records the dispatch binds a buffer there.
        BindingKind::SgprData | BindingKind::SgprUniform | BindingKind::Buffer(_) | BindingKind::Image(_)
            | BindingKind::ImageAlt(_) | BindingKind::StorageImage(_) | BindingKind::StorageImageMips(_)
            | BindingKind::Sampler(_) | BindingKind::CompareSampler(_) | BindingKind::Watchdog => return None,
        // An image table of a bindless program: its entries are elements of the bindless set's array (`Spec::bindless`).
        BindingKind::ImageArray(_) if bindless => return None,
        BindingKind::ImageArray(_) => "image_array",
        BindingKind::Gds => "gds",
        BindingKind::Debug => "debug",
        BindingKind::LodStats => "lod_stats",
        // A buffer read by its device address: the dyn_buffers variant (`Spec::addresses`, bindless only).
        BindingKind::Address(_) if bindless && addresses => return None,
        BindingKind::Address(_) => "address",
        BindingKind::Marks => "marks",
        // A texel buffer view of a bindless program: an element of the bindless set's texel buffer array.
        BindingKind::TexelBuffer(_) if bindless => return None,
        BindingKind::TexelBuffer(_) => "texel_buffer",
    })
}

/// A short stable form of a translator error: its text with numbers and hex words dropped, cut at 60 bytes.
pub(super) fn normalized(text: &str) -> String {
    let mut out = String::new();
    let mut word = String::new();
    let mut flush = |word: &mut String, out: &mut String| {
        let numeric = word.chars().all(|c| c.is_ascii_hexdigit() || matches!(c, 'x' | 'X' | '#' | '_' | '-'));
        if !word.is_empty() && !(numeric && word.chars().any(|c| c.is_ascii_digit())) {
            if !out.is_empty() { out.push(' '); }
            out.push_str(word);
        }
        word.clear();
    };
    for c in text.chars() {
        if c.is_whitespace() || matches!(c, ',' | ':' | ';' | '(' | ')') {
            flush(&mut word, &mut out);
        } else {
            word.push(c);
        }
    }
    flush(&mut word, &mut out);
    out.chars().take(60).collect()
}

/// Whether the translation's first binding is the program's SGPR block in a form the store reads: the uniform buffer, or (the fixed
/// layout of the bindless form) the data read by its device address as push constants, no uniform buffer. Anything else, or no
/// binding, is `sgpr_block_not_uniform`.
fn sgpr_block_is_read_as_the_store_reads_it(first: Option<BindingKind>, bindless: bool) -> bool {
    match first {
        Some(BindingKind::SgprUniform) => true,
        Some(BindingKind::SgprData) => bindless,
        _ => false,
    }
}

/// The default specs of the resources a program needs no descriptor facts for: plain buffers (no
/// format conversion) and global bases. None (by index) for any other, which needs the dispatch's
/// own T#, V# or S# decode (`ComputeSpec` resources, DRAFT-S2-COMPUTE-STORE section 3).
pub(crate) fn default_resource(res: &rdna::analysis::Resource) -> Option<ResSpec> {
    match res.kind {
        ResKind::Global => Some(ResSpec::Global),
        ResKind::Buffer if !res.formatted => Some(ResSpec::Buffer { format: 0, dst_sel: 0 }),
        _ => None,
    }
}

/// The `maxPushDescriptors` every device that offers VK_KHR_push_descriptor has at least (the extension's table of
/// limits gives 32 as the minimum): a program whose descriptors are no more than this is pushed.
pub(crate) const PUSH_DESCRIPTORS_GUARANTEED: u32 = 32;

/// The resource specs of a dispatch's resolved descriptors, in the plan's order (the plan the lowering makes of the
/// capture), by the rules the dispatch consumer checks them with (`buffer_spec`, `image_spec`). A resource the dispatch resolved as another kind than the plan names, or an image table, refuses.
pub(crate) fn resource_specs(capture: &ComputeCapture, resolved: &[Resolved]) -> Result<Vec<ResSpec>, Refusal> {
    let regs = ComputeRegs::read(&capture.header)?;
    let insts = rdna::decode_native_program(&capture.code).map_err(|e| Refusal::with(e.native_refusal().unwrap_or(refusal::CODE_UNDECODABLE), e.0))?;
    let plan = rdna::analysis::analyze_native(&insts, regs.user_sgprs() as u16, 0, &regs.seeds());
    if !plan.errors.is_empty() {
        return Err(Refusal::with(refusal::TRANSLATE_REFUSED, format!("analysis: {}", normalized(&plan.errors.join("; ")))));
    }
    if plan.resources.len() != resolved.len() {
        return Err(Refusal::with(refusal::RESOURCE_PLAN_DIFFERS, format!("{} for {}", resolved.len(), plan.resources.len())));
    }
    let mut mimg = None;
    plan.resources.iter().zip(resolved).enumerate().map(|(i, (res, got))| match (res.kind, got) {
        // The native capture can lower a program independently of its unavailable table.
        // The frame still proves the extent before binding it (or takes an empty table in run-all).
        (ResKind::ImageTable, Resolved::ImageTable(entries)) if entries.is_empty() => {
            mimg.get_or_insert_with(|| rdna::translate::mimg_facts(&insts, &plan)).get(&i)
                .ok_or("image_dim_unknown")
                .and_then(crate::gpu::native_frame::stagedecode::table_form)
                .map_err(|n| Refusal::with(n, i.to_string()))
        }
        (ResKind::ImageTable, Resolved::ImageTable(entries)) => common_table_spec(entries).map_err(|n| Refusal::with(n, i.to_string())),
        (ResKind::Buffer, Resolved::Buffer(v)) => Ok(buffer_spec(res.formatted, v)),
        (ResKind::Global, Resolved::Global(..)) => Ok(ResSpec::Global),
        (ResKind::Sampler, Resolved::Sampler(_)) => Ok(ResSpec::Sampler),
        (ResKind::Image, Resolved::Image(t)) => image_spec(t).map_err(|n| Refusal::with(n, i.to_string())),
        _ => Err(Refusal::with(refusal::RESOURCE_PLAN_DIFFERS, format!("resource {i}"))),
    }).collect()
}

/// Lowers `capture` for the wave size and the resource specs of one dispatch shape. `resources` is
/// None where no dispatch has been seen: plain buffers and global bases take their defaults and any
/// other resource refuses `resource_spec_unknown`.
pub(crate) fn lower(capture: &ComputeCapture, wave64: bool, resources: Option<&[ResSpec]>) -> Result<Lowered, Refusal> {
    lower_in(capture, wave64, resources, super::tool::bindless_records())
}

/// `lower` without the cross-lane check: the lane probe (`gpu::lane_probe`, test only) builds the forms the check has not
/// proven yet, to measure them.
#[cfg(test)]
pub(crate) fn lower_unchecked_lanes(capture: &ComputeCapture, wave64: bool, resources: Option<&[ResSpec]>) -> Result<Lowered, Refusal> {
    lower_with(capture, wave64, resources, super::tool::bindless_records(), false, false)
}

/// `lower`, in the bindless form (`Spec::bindless`: images and samplers are elements of the bindless set, the program's own
/// set holds the rest, and an image table has a table block) or the plain one (which refuses an image table by name).
pub(crate) fn lower_in(capture: &ComputeCapture, wave64: bool, resources: Option<&[ResSpec]>, bindless: bool) -> Result<Lowered, Refusal> {
    lower_with(capture, wave64, resources, bindless, false, true)
}

/// `lower_in`, optionally the dyn_buffers form (`Spec::addresses`, the bindless form only): the program's buffers are read
/// through device addresses the dispatch writes into its SGPR block (or a resolver kernel does, for a V# a shader wrote), so
/// no descriptor of the program's own set is a buffer. `check_lanes`: the cross-lane check (`lanes::scan`) runs.
pub(crate) fn lower_with(capture: &ComputeCapture, wave64: bool, resources: Option<&[ResSpec]>, bindless: bool, addresses: bool, check_lanes: bool) -> Result<Lowered, Refusal> {
    lower_offered(capture, wave64, resources, bindless, addresses, check_lanes, &crate::gpu::offer_modes::current().lod_offer())
}

/// `lower_with` for a device that offers the LOD feedback as `offer` says (`lodfeed::stage_wants`: reported features only, never a card or a driver;
/// `lower_with` takes it from the engine's modes, `offer_modes::Modes::lod_offer`, which are in the store's key, and never asks the process's device
/// itself: a store tool run without Vulkan lowers with the modes it was given, a made-up report's). A program with an explicit-LOD sample is translated with the feedback only where the device offers it
/// to a compute stage.
pub(crate) fn lower_offered(capture: &ComputeCapture, wave64: bool, resources: Option<&[ResSpec]>, bindless: bool, addresses: bool, check_lanes: bool, offer: &rdna::translate::lodfeed::LodOffer) -> Result<Lowered, Refusal> {
    lower_offered_with(capture, wave64, resources, bindless, addresses, check_lanes, offer, translate_specialization)
}

/// Store builds keep the original final specialization, including a padded
/// result if it replaced an earlier candidate.
pub(super) fn lower_for_store(
    capture: &ComputeCapture, wave64: bool, resources: Option<&[ResSpec]>, addresses: bool,
) -> (Result<Lowered, Refusal>, Option<Adopted>) {
    let mut receipt = None;
    let result = lower_offered_with(capture, wave64, resources, super::tool::bindless_records(),
        addresses, true, &crate::gpu::offer_modes::current().lod_offer(), |words, hash, spec| {
            specialize(spec, |spec| stored::translate(words, hash, spec, &mut receipt))
        });
    (result, receipt)
}

pub(super) fn lower_offered_with(
    capture: &ComputeCapture, wave64: bool, resources: Option<&[ResSpec]>, bindless: bool,
    addresses: bool, check_lanes: bool, offer: &tr::lodfeed::LodOffer,
    translate: impl FnOnce(&[u32], u64, Spec) -> Result<(Spec, shaders::Translated), Refusal>,
) -> Result<Lowered, Refusal> {
    if addresses && !bindless {
        return Err(Refusal::new(refusal::BINDING_UNSUPPORTED));
    }
    let regs = ComputeRegs::read(&capture.header)?;
    let threads = lowering_threads(&regs)?;
    let insts = rdna::decode_native_program(&capture.code).map_err(|e| Refusal::with(e.native_refusal().unwrap_or(refusal::CODE_UNDECODABLE), e.0))?;
    let lanes = lowering_lanes(&insts, &regs, wave64, threads, check_lanes)?;
    // The resource list: the plan's order, each from the dispatch's spec or its default.
    let user_sgprs = regs.user_sgprs() as u16;
    let plan = rdna::analysis::analyze_native(&insts, user_sgprs, 0, &regs.seeds());
    if !plan.errors.is_empty() {
        return Err(Refusal::with(refusal::TRANSLATE_REFUSED, format!("analysis: {}", normalized(&plan.errors.join("; ")))));
    }
    if !bindless && plan.resources.iter().any(|r| r.kind == ResKind::ImageTable) {
        return Err(Refusal::new(refusal::IMAGE_TABLE));
    }
    let specs: Vec<ResSpec> = match resources {
        Some(given) => {
            if given.len() != plan.resources.len() {
                return Err(Refusal::with(refusal::RESOURCE_SPEC_COUNT, format!("{} for {}", given.len(), plan.resources.len())));
            }
            given.to_vec()
        }
        None => plan.resources.iter().enumerate().map(|(i, res)| {
            default_resource(res).ok_or_else(|| Refusal::with(refusal::RESOURCE_SPEC_UNKNOWN, i.to_string()))
        }).collect::<Result<_, _>>()?,
    };
    let spec = specialization_spec(&regs, wave64, specs, bindless, addresses, &insts, &plan, offer);
    let (spec, translated) = translate(&capture.code, capture.code_hash, spec)?;
    let spec_words = spec.to_words();
    // The first-lane reads the scan left to the translation: each must have been translated by the path that is proven.
    if let Some(form) = super::lanes::first_lane_unproven(&lanes.first_lane, &lanes.first_lane_uniform, &translated.out.first_lane) {
        return Err(Refusal::with(refusal::CROSS_LANE_UNPROVEN, form));
    }
    if let Some(warning) = translated.out.warnings.first() {
        return Err(Refusal::with(refusal::TRANSLATOR_WARNING, normalized(warning)));
    }
    for binding in &translated.out.bindings {
        if let Some(name) = binding_refusal(binding.kind, spec.bindless, spec.addresses) {
            return Err(Refusal::with(refusal::BINDING_UNSUPPORTED, name));
        }
    }
    if !sgpr_block_is_read_as_the_store_reads_it(translated.out.bindings.first().map(|b| b.kind), spec.bindless) {
        return Err(Refusal::new(refusal::SGPR_BLOCK_NOT_UNIFORM));
    }
    // Push descriptors while every descriptor of the set (array elements counted) fits the least `maxPushDescriptors` a
    // device may report (VK_KHR_push_descriptor: the limit's minimum is 32), so one stored program serves every device;
    // a program with more (an image table is 64 sampled images, a per-mip storage image 16 views) takes an ordinary
    // descriptor set, which the dispatch allocates and writes (`VkGpu::dispatch`).
    // The switch is the device's offer (`setpool::push_switch`: VK_KHR_push_descriptor with its 32 descriptors); a device that does not offer it
    // takes the ordinary set layout for every program. A bindless program has no descriptor of its own (`layout::descriptor_total` is 0, its
    // layout is the table's set and the push constant range), so it is the same program on every device; where the device lacks the descriptor
    // indexing the table needs, the dispatch is refused by the table's name (`bindless::UNAVAILABLE`).
    let switch = crate::gpu::native_frame::setpool::push_switch();
    let push = crate::gpu::native_frame::setpool::push_program(switch, spec.bindless, super::layout::descriptor_total(&translated.out, spec.bindless));
    let (flags, sgpr_pc, bindings) = super::layout::compute_layout(&translated, push);
    let watchdog = translated.out.bindings.iter().find(|b| b.kind == BindingKind::Watchdog).map(|b| b.binding);
    // The recipe describes the game's inputs: the watchdog's slot is left out of the layout it is checked against.
    let recipe_layout: Vec<Binding> = bindings.iter().filter(|b| Some(b.slot) != watchdog).copied().collect();
    let write_bits: Vec<ResourceWriteBits> = translated.plan.resources.iter().map(|resource| ResourceWriteBits {
        written: resource.written,
        global: match resource.kind {
            ResKind::Buffer => Some(false),
            ResKind::Global => Some(true),
            _ => None,
        },
    }).collect();
    // A subgroup operation after a divergence needs maximal reconvergence: a device that does not offer it refuses the program by name
    // (no device, as in a unit test: nothing is refused).
    if let Some(name) = crate::gpu::offer_modes::reconvergence_refusal(&translated.out.spirv) {
        return Err(Refusal::new(name));
    }
    let spirv = spirv_code::module_code_for_objects(&translated.out.spirv).into_owned();
    super::floatcensus::note_module(&translated.out.spirv);
    // A module that declares what the device does not offer (`Offer::module_missing`: capabilities against features, subgroup
    // operations and stages against the device's subgroup properties) is refused by name here, before any shader object.
    if let Some(missing) = crate::gpu::offer::shader_current().and_then(|o| o.module_missing(&spirv)) {
        return Err(Refusal::with(missing.name, missing.what));
    }
    let record = StageRecord {
        header: capture.header.clone(),
        code: capture.code.clone(),
        code_hash: capture.code_hash,
        spec: spec_words,
        spirv_hash: super::words_hash(&spirv),
        original_modules: Vec::new(),
        write_bits: Some(write_bits),
    };
    let rows = recipe::project(&translated, &record, &recipe_layout)
        .map_err(|name| Refusal::new(name))?;
    let mut kinds = Vec::new();
    for (index, res) in translated.plan.resources.iter().enumerate() {
        let kind = match res.kind {
            ResKind::Buffer | ResKind::Global => contract::BindKind::Buffer,
            ResKind::Image => contract::BindKind::Image,
            ResKind::Sampler => contract::BindKind::Sampler,
            ResKind::ImageTable if spec.bindless => contract::BindKind::ImageTable,
            ResKind::ImageTable => return Err(Refusal::new(refusal::IMAGE_TABLE)),
        };
        kinds.push(Resource { res: index as u32, kind, writes: res.written });
    }
    let program = ComputeProgram { cs: record, modifier: capture.modifier, from_registers: capture.from_registers, push, sgpr_pc, flags, bindings, watchdog };
    Ok(Lowered { program, spirv, recipe: rows, resources: kinds, warnings: translated.out.warnings.clone(), group_padded_lanes: translated.out.group_padded_lanes })
}

pub(crate) fn lowering_threads(regs: &ComputeRegs) -> Result<u64, Refusal> {
    if regs.num_thread.iter().any(|&w| w >> 16 != 0) {
        return Err(Refusal::new(refusal::PARTIAL_GROUP));
    }
    let [x, y, z] = regs.num_thread;
    let threads = u64::from(x) * u64::from(y) * u64::from(z);
    if threads == 0 || threads > MAX_WORKGROUP {
        return Err(Refusal::with(refusal::WORKGROUP_OVER_LIMIT, format!("{x}x{y}x{z}")));
    }
    if regs.user_sgprs() > MAX_USER_SGPRS {
        return Err(Refusal::with(refusal::USER_SGPR_OVER_16, regs.user_sgprs().to_string()));
    }
    if regs.lds_dwords() > MAX_LDS_DWORDS {
        return Err(Refusal::with(refusal::LDS_SIZE_OVER_ISA_LIMIT, regs.lds_dwords().to_string()));
    }
    // The device's maxComputeWorkGroupInvocations, maxComputeWorkGroupSize and maxComputeSharedMemorySize.
    device_workgroup_fits(regs.num_thread, regs.lds_dwords())?;
    Ok(threads)
}

pub(crate) fn lowering_lanes(insts: &[rdna::Inst], regs: &ComputeRegs, wave64: bool, threads: u64, check: bool) -> Result<super::lanes::Scan, Refusal> {
    // TG_SIZE_EN: the translation builds the word (`translate/mem.rs` `tg_size_sgpr`: wave count, wave id, first wave) with the append term 0;
    // a program that can see the term's bits is refused by name.
    if regs.rsrc2 & RSRC2_TG_SIZE_EN != 0 {
        if let Some(pc) = crate::gpu::native_frame::compute::reguse::tg_size_term_read(insts, regs.rsrc2) {
            return Err(Refusal::with(refusal::TG_SIZE_TERM_READ, format!("pc {pc:#x}")));
        }
    }
    let lanes = if check { super::lanes::scan(insts, wave64, threads, u64::from(regs.lds_dwords()) * 4) } else { Default::default() };
    if let Some(form) = lanes.refused {
        return Err(Refusal::with(refusal::CROSS_LANE_UNPROVEN, form));
    }
    Ok(lanes)
}

pub(crate) fn specialization_spec(regs: &ComputeRegs, wave64: bool, specs: Vec<ResSpec>, bindless: bool, addresses: bool, insts: &[rdna::Inst], plan: &Plan, offer: &tr::lodfeed::LodOffer) -> Spec {
    let mut spec = native_spec(regs, wave64, specs);
    spec.bindless = bindless;
    // The fixed layout reads buffer and global bases by address. The LOD
    // feedback is selected from the Vulkan offer and the program's samples.
    spec.addresses = addresses || (bindless && plan.resources.iter().any(|r| matches!(r.kind, ResKind::Buffer | ResKind::Global)));
    spec.lod_stats = crate::gpu::native_frame::lodfeed::stage_wants(offer, bindless, insts, Stage::Compute);
    // The partial last thread group (covcomp2): the module reads the per-dispatch partial-group push word of the fixed layout, which only the bindless
    // form has, and masks the invocations past it. A group of one thread has no partial group. `specialize` clears it where the translation declines.
    spec.partial_tail = bindless && spec.cs_local_size.iter().map(|&x| x.max(1)).product::<u32>() > 1;
    spec
}

/// The store and the replay survey use the same final translation, before
/// store acceptance checks and without loading or writing any stored shader.
pub(crate) fn translate_specialization(words: &[u32], hash: u64, spec: Spec) -> Result<(Spec, shaders::Translated), Refusal> {
    specialize(spec, |spec| shaders::translate_native_code_unkept(words, hash, spec))
}

pub(crate) fn translate_specialization_observed(
    words: &[u32], hash: u64, spec: Spec, visits: &mut Vec<tr::what_if::Visit>,
) -> Result<(Spec, shaders::Translated), Refusal> {
    specialize(spec, |spec| {
        // A padded translation replaces the preliminary module and its visits.
        visits.clear();
        shaders::translate_native_code_observed(words, hash, spec, visits)
    })
}

pub(crate) fn specialize(
    mut spec: Spec,
    mut translate: impl FnMut(Spec) -> Result<shaders::Translated, String>,
) -> Result<(Spec, shaders::Translated), Refusal> {
    let mut translate = |spec: &Spec| translate(spec.clone())
        .map_err(|e| Refusal::with(refusal::TRANSLATE_REFUSED, normalized(&e)));
    let mut translated = translate(&spec)?;
    // Vulkan Shader Execution, Full Subgroups: "subgroups must be launched
    // with all invocations active". RDNA2 ISA §3.12.1 Table 6 makes EXEC
    // the work-item valid mask, so the padding lanes start with EXEC clear.
    if translated.out.pad_needed {
        spec.lane_pad = true;
        translated = translate(&spec)?;
    }
    // A translation that declined the partial-group word (`Output::partial_tail` false: a spec that is not bindless compute of more than one thread)
    // made the module it makes without the flag, so the spec says so: the store never records a module as masking that does not.
    spec.partial_tail &= translated.out.partial_tail;
    Ok((spec, translated))
}

// ---------------------------------------------------------------------------------------------
// The built record
// ---------------------------------------------------------------------------------------------

/// What `ComputeProgram::peek` names of a stored program.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct Peek {
    pub code_hash: u64,
    /// None when the record's spec text is not one this translator reads.
    pub wave64: Option<bool>,
    pub rsrc2: u32,
    pub local: [u32; 3],
    pub modifier: u32,
}

/// A built compute program: the stage record (header, code, canonical spec, SPIR-V hash, write bits)
/// and the layout the translation needs. Its own magic and files; never the graphics `.a7p`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ComputeProgram {
    pub cs: StageRecord,
    pub modifier: u32,
    /// The capture had no shader object (`ComputeCapture::from_registers`).
    pub from_registers: bool,
    /// Push descriptors for the descriptor set.
    pub push: bool,
    pub sgpr_pc: bool,
    pub flags: u32,
    /// Every descriptor binding of the translation, the loop watchdog's included.
    pub bindings: Vec<Binding>,
    /// The slot of the loop watchdog's scratch buffer, if the program has loops (`BindingKind::Watchdog`).
    pub watchdog: Option<u32>,
}

impl ComputeProgram {
    /// The bindings the recipe describes: all but the watchdog's.
    pub(crate) fn recipe_bindings(&self) -> Vec<Binding> {
        self.bindings.iter().filter(|b| Some(b.slot) != self.watchdog).copied().collect()
    }

    pub(crate) fn id(&self) -> u64 {
        let mut hash = Fnv::new();
        hash.u64(self.cs.id());
        hash.u32(self.modifier);
        hash.bytes(&[u8::from(self.push), u8::from(self.sgpr_pc), u8::from(self.from_registers)]);
        hash.u32(self.bindings.len() as u32);
        for b in &self.bindings {
            for word in [b.slot, b.kind, b.count, b.stages] {
                hash.u32(word);
            }
        }
        hash.u32(self.watchdog.unwrap_or(u32::MAX));
        hash.finish()
    }

    pub(crate) fn regs(&self) -> Result<ComputeRegs, Refusal> {
        ComputeRegs::read(&self.cs.header)
    }

    /// The normalized header starts at the object's size field and includes SHADER_SIZE.
    /// The object may have padding. A saved registration covers only the decoded instructions.
    fn module_bytes(&self, wave64: bool) -> u32 {
        let Some(header) = self.cs.header.get(..8) else { return 0 };
        let size = u32::from_le_bytes(header[..4].try_into().unwrap());
        let code = u32::from_le_bytes(header[4..8].try_into().unwrap());
        let bytes = (self.cs.code.len() * 4) as u32;
        if !self.from_registers && (0x60..=64 * 1024).contains(&size) && (bytes..=256 * 1024).contains(&code)
            && wave64 == (self.modifier & (1 << 15) == 0) && self.cs.code.last().is_some_and(|&w| rdna::native_end_word(w))
        {
            bytes
        } else {
            0
        }
    }

    pub(crate) fn wave64(&self) -> Result<bool, String> {
        Ok(self.cs.key_spec()?.wave64)
    }

    fn validate(&self) -> Result<(), String> {
        let push = ash::vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR.as_raw();
        if self.cs.header.len() < 0x1e || self.cs.header.len() > MAX_HEADER_BYTES || self.cs.code.is_empty()
            || self.cs.code.len() > MAX_CODE_WORDS || self.bindings.len() > MAX_BINDINGS
            || self.cs.write_bits.is_none()
        {
            return Err("compute record lengths are out of bounds".into());
        }
        if hash_words(&self.cs.code) != self.cs.code_hash {
            return Err("stored code does not match its hash".into());
        }
        let spec = self.cs.key_spec()?;
        if spec.stage != Stage::Compute || spec.sgpr_pc.is_some() || spec.batched || (spec.addresses && !spec.bindless) {
            return Err("not a native compute spec".into());
        }
        if self.flags != if self.push { push } else { 0 } {
            return Err("invalid layout flags".into());
        }
        let compute = ash::vk::ShaderStageFlags::COMPUTE.as_raw();
        if self.bindings.iter().any(|b| b.stages != compute || b.count == 0) {
            return Err("a binding is not a compute binding".into());
        }
        if let Some(slot) = self.watchdog {
            let storage = ash::vk::DescriptorType::STORAGE_BUFFER.as_raw() as u32;
            if !self.bindings.iter().any(|b| b.slot == slot && b.kind == storage && b.count == 1) {
                return Err("the watchdog slot is not a storage buffer binding".into());
            }
        }
        let regs = ComputeRegs::read(&self.cs.header).map_err(|e| e.to_string())?;
        if spec.cs_rsrc2 != regs.rsrc2 || spec.cs_local_size != [regs.num_thread[0] & 0xFFFF, regs.num_thread[1] & 0xFFFF, regs.num_thread[2] & 0xFFFF] {
            return Err("spec differs from the header registers".into());
        }
        Ok(())
    }

    pub(crate) fn encode(&self) -> Result<Vec<u8>, String> {
        self.validate()?;
        let mut out = PROGRAM_MAGIC.to_vec();
        put_bytes(&mut out, rdna::SOURCE_HASH.as_bytes());
        put_u64(&mut out, self.id());
        out.extend_from_slice(&[u8::from(self.push), u8::from(self.sgpr_pc), u8::from(self.from_registers)]);
        put_u32(&mut out, self.flags);
        put_u32(&mut out, self.modifier);
        put_u32(&mut out, self.bindings.len() as u32);
        for b in &self.bindings {
            for word in [b.slot, b.kind, b.count, b.stages] {
                put_u32(&mut out, word);
            }
        }
        put_u32(&mut out, self.watchdog.unwrap_or(u32::MAX));
        put_bytes(&mut out, &self.cs.header);
        put_u32(&mut out, self.cs.code.len() as u32);
        for &word in &self.cs.code {
            put_u32(&mut out, word);
        }
        put_u64(&mut out, self.cs.code_hash);
        put_bytes(&mut out, self.cs.spec.as_bytes());
        put_u64(&mut out, self.cs.spirv_hash);
        let bits = self.cs.write_bits.as_deref().unwrap_or(&[]);
        put_u32(&mut out, bits.len() as u32);
        out.extend(bits.iter().map(|bit| u8::from(bit.written) | match bit.global {
            None => 0,
            Some(false) => 2,
            Some(true) => 4,
        }));
        seal(&mut out);
        Ok(out)
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, String> {
        let mut input = Bytes::checked(bytes, PROGRAM_MAGIC)?;
        if input.bytes(128)? != rdna::SOURCE_HASH.as_bytes() {
            return Err("translator source hash differs".into());
        }
        let id = input.u64()?;
        let push = input.boolean()?;
        let sgpr_pc = input.boolean()?;
        let from_registers = input.boolean()?;
        let flags = input.u32()?;
        let modifier = input.u32()?;
        let count = input.len(MAX_BINDINGS)?;
        let mut bindings = Vec::with_capacity(count);
        for _ in 0..count {
            bindings.push(Binding { slot: input.u32()?, kind: input.u32()?, count: input.u32()?, stages: input.u32()? });
        }
        let watchdog = Some(input.u32()?).filter(|&slot| slot != u32::MAX);
        let header = input.bytes(MAX_HEADER_BYTES)?.into();
        let words = input.len(MAX_CODE_WORDS)?;
        let code = input.take(words * 4)?.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        let code_hash = input.u64()?;
        let spec = std::str::from_utf8(input.bytes(256 * 1024)?).map_err(|_| "invalid spec text")?.into();
        let spirv_hash = input.u64()?;
        let n = input.len(2 * words)?;
        let write_bits = input.take(n)?.iter().map(|&byte| {
            let global = match byte & !1 {
                0 => None,
                2 => Some(false),
                4 => Some(true),
                _ => return Err("invalid resource write bits"),
            };
            Ok(ResourceWriteBits { written: byte & 1 != 0, global })
        }).collect::<Result<Vec<_>, _>>()?;
        input.end()?;
        let program = Self {
            cs: StageRecord { header, code, code_hash, spec, spirv_hash, original_modules: Vec::new(), write_bits: Some(write_bits) },
            modifier, from_registers, push, sgpr_pc, flags, bindings, watchdog,
        };
        program.validate()?;
        if program.id() != id {
            return Err("program ID differs".into());
        }
        Ok(program)
    }

    /// What a record names of its program, read for a report and nothing else (the cover verb): the sealed file, its registered
    /// content hash, header registers and wave size, with no check of the translator that made it (a record of an earlier
    /// translator still says which program it is). Never a store lookup: the loader reads `decode`.
    pub(crate) fn peek(bytes: &[u8]) -> Result<Peek, String> {
        let mut input = Bytes::checked(bytes, PROGRAM_MAGIC)?;
        input.bytes(128)?;
        input.u64()?;
        for _ in 0..3 {
            input.boolean()?;
        }
        input.u32()?;
        let modifier = input.u32()?;
        let count = input.len(MAX_BINDINGS)?;
        input.take(count * 16)?;
        input.u32()?;
        let header: Vec<u8> = input.bytes(MAX_HEADER_BYTES)?.into();
        let words = input.len(MAX_CODE_WORDS)?;
        input.take(words * 4)?;
        let code_hash = input.u64()?;
        let spec = std::str::from_utf8(input.bytes(256 * 1024)?).map_err(|_| "invalid spec text")?.to_owned();
        let regs = ComputeRegs::read(&header).map_err(|e| e.to_string())?;
        let record = StageRecord { header, code: Vec::new(), code_hash, spec, spirv_hash: 0, original_modules: Vec::new(), write_bits: None };
        Ok(Peek { code_hash, wave64: record.key_spec().ok().map(|s| s.wave64), rsrc2: regs.rsrc2, local: regs.num_thread, modifier })
    }

    pub(crate) fn write(&self, store: &Path) -> Result<(), String> {
        let dir = child(store, "compute")?;
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let path = child(&dir, format!("{:016x}.a7cp", self.id()))?;
        atomic_write(&path, &self.encode()?).map_err(|e| e.to_string())
    }

    pub(crate) fn read(path: &Path) -> Result<Self, String> {
        Self::decode(&Self::read_bytes(path)?)
    }

    pub(super) fn read_bytes(path: &Path) -> Result<Vec<u8>, String> {
        read_limited(path, MAX_PROGRAM_BYTES).map_err(|e| e.to_string())
    }
}

// ---------------------------------------------------------------------------------------------
// Census
// ---------------------------------------------------------------------------------------------

/// Counts of lowering outcomes by refusal name: the offline test's report.
#[derive(Debug, Default)]
pub(crate) struct Census {
    /// Items offered.
    pub items: u64,
    /// SPIR-V, layout and recipe all made.
    pub lowered: u64,
    pub refused: BTreeMap<String, u64>,
    /// One example of each refusal's detail.
    pub examples: BTreeMap<String, String>,
    /// Detail counts for the names that carry a reason (`translate_refused`, `translator_warning`,
    /// `compute_binding_unsupported`).
    pub details: BTreeMap<(String, String), u64>,
    /// Programs that run padded (`Spec::lane_pad`) and the invocations they add per group, summed: the count row
    /// `group_padded_lanes`.
    pub group_padded_programs: u64,
    pub group_padded_lanes: u64,
}

impl Census {
    /// Counts a padded program (`Lowered::group_padded_lanes` not 0).
    pub(crate) fn note_padded(&mut self, lowered: &Lowered) {
        if lowered.group_padded_lanes != 0 {
            self.group_padded_programs += 1;
            self.group_padded_lanes += u64::from(lowered.group_padded_lanes);
        }
    }

    pub(crate) fn note(&mut self, outcome: &Result<Lowered, Refusal>) {
        self.items += 1;
        match outcome {
            Ok(lowered) => {
                self.lowered += 1;
                self.note_padded(lowered);
            }
            Err(refusal) => {
                *self.refused.entry(refusal.name.clone()).or_default() += 1;
                if !refusal.detail.is_empty() {
                    self.examples.entry(refusal.name.clone()).or_insert_with(|| refusal.detail.clone());
                    if matches!(refusal.name.as_str(), refusal::TRANSLATE_REFUSED | refusal::TRANSLATOR_WARNING | refusal::BINDING_UNSUPPORTED) {
                        *self.details.entry((refusal.name.clone(), refusal.detail.clone())).or_default() += 1;
                    }
                }
            }
        }
    }

    pub(crate) fn rows(&self, label: &str) -> Vec<String> {
        let mut rows = vec![format!(
            "COMPUTE CENSUS {label} items={} lowered={} refused={}",
            self.items, self.lowered, self.items - self.lowered
        )];
        for (name, count) in &self.refused {
            rows.push(format!("COMPUTE CENSUS {label} refused name={name} count={count} example=[{}]",
                self.examples.get(name).map_or("", String::as_str)));
        }
        let mut details: Vec<_> = self.details.iter().collect();
        details.sort_by(|a, b| b.1.cmp(a.1));
        for ((name, detail), count) in details.into_iter().take(40) {
            rows.push(format!("COMPUTE CENSUS {label} detail name={name} count={count} reason=[{detail}]"));
        }
        rows.push(format!("COMPUTE CENSUS {label} count name=group_padded_lanes programs={} lanes={}", self.group_padded_programs, self.group_padded_lanes));
        rows
    }
}

// ---------------------------------------------------------------------------------------------
// The seam: lane G's `ComputeStore` (STAGE2-CONTRACTS section 5, `ShaderStore::compute`)
// ---------------------------------------------------------------------------------------------

/// The contract types, the ones the dispatch consumer declares (`native_frame::compute`, merged from
/// rperf-s2-dispatch f05d908f): this module implements that trait, it does not copy it.
pub(crate) mod contract {
    pub use crate::gpu::native_frame::compute::{BindKind, ComputeId, ComputeObject, ComputeSlotSource, ComputeSlots, ComputeSpec, ComputeStore, CsBinding, CsProgram, DispatchHeader, DispatchSpecs, ResSlot};
}

use crate::gpu::native_frame::compute::{ComputeLookup, ReplayKey, reguse};
use contract::{BindKind, ComputeId, ComputeObject, ComputeSlotSource, ComputeSlots, ComputeStore, CsBinding, CsProgram, DispatchHeader, DispatchSpecs, ResSlot};

/// What the store knows of one stored compute program, without a device.
#[derive(Clone, Debug)]
pub(crate) struct Facts {
    pub program_id: u64,
    /// Decoded code size of a full object eligible for a saved module lookup, zero otherwise.
    module_bytes: u32,
    /// A replay uses the content hash to find candidates, then compares all instruction words.
    replay_words: Option<Arc<[u32]>>,
    /// COMPUTE_PGM_RSRC1 of the header: the float mode the program was translated for (`CsProgram::rsrc1`).
    pub rsrc1: u32,
    /// The program's highest named VGPR plus one, made once from the stored code when the program is added (`CsProgram::vgprs`).
    pub vgprs: Result<rdna::vgprs::Extent, &'static str>,
    /// What the program's code does with PRIV, FWD_PROGRESS, SCRATCH_EN and SHARED_VGPR_CNT (`CsProgram::uses`), scanned once at insert.
    pub uses: Result<reguse::Uses, &'static str>,
    pub rsrc2: u32,
    pub local_size: [u32; 3],
    pub bindings: Vec<CsBinding>,
    pub modifier: u32,
    pub from_registers: bool,
    pub push: bool,
    pub sgpr_pc: bool,
    /// Every descriptor binding of the program (slot, type, count): what a recorder pushes.
    pub layout: Vec<Binding>,
    /// The slot of the loop watchdog's scratch buffer: a recorder binds a buffer there.
    pub watchdog: Option<u32>,
    /// The resource facts the translation was made for (`Spec::resources`).
    pub resources: Vec<rdna::translate::ResSpec>,
    /// What the shader object was made from: the native spec text and the hash of the SPIR-V (`StageRecord`).
    /// Two programs equal in these and in every field above but `program_id` are one program (`same_program`).
    pub spec: String,
    pub spirv_hash: u64,
    /// The dyn_buffers form (`Spec::addresses`): the program reads its buffers by device address.
    pub addresses: bool,
    /// The module's f32 denormals are the device's (`spirv_code::denorm32_left` of the program's own float mode against what the device
    /// reports it offers; the store's key holds those offers).
    pub denorm32_left: bool,
    /// The module masks a partial last thread group (`Spec::partial_tail`, honoured: the stored spec carries the flag only then).
    pub partial_tail: bool,
}

impl Facts {
    /// Whether `other` is this program under another record id: the same translation (spec text, SPIR-V), header
    /// fields the dispatch checks, layout and resource facts. The raw header bytes are in the record id and
    /// nowhere else a lookup reads: a saved header holds relocated words (the shared store's `K` hashes them), so
    /// one program recorded by two captures has two ids. A difference in any field read here stays ambiguous.
    /// The record's DISPATCH_MODIFIER is not one of them: the lowering copies it into the record and reads nothing else of it
    /// (the wave size it holds, CS_W32_EN, is already in `ComputeId::spec` and in the compared spec text), and a dispatch
    /// reads its own DISPATCH_INITIATOR from its packet (PAL `gfx9_plus_merged_f32_mec_pm4_packets.h` DISPATCH_DIRECT
    /// dispatch_initiator; USE_THREAD_DIMENSIONS is bit 5, CS_W32_EN bit 15). Two records that differ only there hold byte-equal
    /// SPIR-V, so they are one program and one stored form (`Facts::modifier` stays as the record's own field).
    fn same_program(&self, other: &Facts) -> bool {
        self.rsrc1 == other.rsrc1 && self.same_translation(other)
    }

    // WhatIf candidates have already been filtered on the RSRC1 fields read by the translator.
    fn same_translation(&self, other: &Facts) -> bool {
        self.vgprs == other.vgprs && self.rsrc2 == other.rsrc2 && self.local_size == other.local_size
            && self.bindings == other.bindings
            && self.from_registers == other.from_registers && self.push == other.push && self.sgpr_pc == other.sgpr_pc
            && self.layout == other.layout && self.watchdog == other.watchdog
            && self.resources == other.resources && self.spec == other.spec && self.spirv_hash == other.spirv_hash && self.addresses == other.addresses
    }
}

// Mesa gfx103 COMPUTE_PGM_RSRC1: VGPRS [5:0], FLOAT_MODE [19:12], DX10_CLAMP [21],
// IEEE_MODE [23], FP16_OVFL [26]. These are the fields `native_spec` reads through
// `ComputeRegs::vgprs` and `ComputeRegs::float_mode`. Wave size is already in ComputeId.
const TRANSLATION_RSRC1_MASK: u32 = 0x3f | (0xff << 12) | (1 << 21) | (1 << 23) | (1 << 26);

/// Translation-relevant registers established at a recorded dispatch.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) struct ReplayDispatch {
    pub wave64: bool,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub local: [u32; 3],
    pub needs_partial_tail: bool,
}

/// Installed candidates for a saved registration. A hash only indexes the bucket.
#[derive(Default)]
pub(crate) struct ReplayForms {
    prepared: HashMap<ComputeId, Vec<Facts>>,
    /// The content hash of every stored program (either wave) that has its device object and its descriptor slots installed,
    /// whether or not its form carries the replay words: the store's own key, nothing about where the code sits (`installed`).
    installed: std::collections::HashSet<u64>,
}

/// Require the terminal word to be an instruction, even at the exact boundary
/// of the saved bytes. A literal with the same bits cannot end the program.
pub(crate) fn replay_program_extent(words: &[u32]) -> Option<usize> {
    let insts = rdna::decode_native_program(words).ok()?;
    let last = insts.last().filter(|inst| inst.is_endpgm())?;
    if insts.iter().filter_map(rdna::Inst::branch_target).any(|target| insts.binary_search_by_key(&target, |i| i.pc).is_err()) {
        return None;
    }
    Some(last.pc as usize / 4 + last.len as usize)
}

impl ReplayForms {
    /// Whether the store holds a program of content hash `hash` that can be run: some stored id with `cs == hash` (either wave) has its
    /// device object and its descriptor slots installed. The id is the content hash of the words in memory, which is the store's own key
    /// (the game's registration of an executable program is identified the same way). No module evidence, no register form and no
    /// address is read: a command is not skipped for a missing proof of where the code came from (owner G487), only for a program the
    /// store does not hold at all. A hash of 0 is never held. Cost: one hash-set probe.
    pub(crate) fn installed(&self, hash: u64) -> bool {
        hash != 0 && self.installed.contains(&hash)
    }

    /// Test fixtures: forms that hold exactly these content hashes as installed (no prepared forms).
    #[cfg(test)]
    pub(crate) fn installed_for_test(hashes: &[u64]) -> Self {
        Self { prepared: HashMap::new(), installed: hashes.iter().copied().collect() }
    }

    pub(crate) fn holds(&self, hash: u64, words: &[u32], module: bool, config: ReplayDispatch) -> bool {
        let Some(cs) = std::num::NonZeroU64::new(hash) else { return false };
        let id = ComputeId { cs, spec: contract::ComputeSpec { wave64: config.wave64 } };
        let Some(forms) = self.prepared.get(&id) else { return false };
        let compatible = forms.iter().filter(|f| {
            (f.from_registers || module && f.module_bytes as usize == std::mem::size_of_val(words))
                && f.replay_words.as_deref() == Some(words)
                && f.local_size == config.local
                && (f.rsrc1 ^ config.rsrc1) & TRANSLATION_RSRC1_MASK == 0
                && (!config.needs_partial_tail || f.partial_tail)
        });
        // Use the same ordering as a dispatch lookup. The exception-enable fallback
        // is allowed only when the ordinary header lookup also permits it.
        let exact = compatible.clone().any(|f| f.rsrc2 == config.rsrc2);
        let mut hits = compatible.filter(|f| {
            if exact {
                f.rsrc2 == config.rsrc2
            } else {
                crate::gpu::native_frame::compute::rsrc2_matches_header(config.rsrc2, f.rsrc2)
            }
        });
        hits.next().is_some_and(|first| hits.all(|other| first.same_translation(other)))
    }
}

/// Built-in compute objects placed by the original executable's own references.
/// Only the decoded instruction extent is used. Object padding carries no evidence.
pub(crate) struct ReplayExecutable(BTreeMap<u64, Option<Box<[u32]>>>);

impl ReplayExecutable {
    pub(crate) fn read(game: &Path) -> Result<Self, &'static str> {
        let eboot = super::ebootset::read(game);
        if let Some(reason) = eboot.unread {
            return Err(reason);
        }
        let mut programs = Self(BTreeMap::new());
        for program in &eboot.programs {
            let Some(address) = crate::mem::MODULE_BASE.checked_add(program.code_at) else { continue };
            let mut words: Vec<_> = program.raw.code.chunks_exact(4)
                .map(|word| u32::from_le_bytes(word.try_into().unwrap()))
                .collect();
            let Some(extent) = replay_program_extent(&words) else { continue };
            words.truncate(extent);
            programs.add(address, words.into_boxed_slice());
        }
        Ok(programs)
    }

    fn add(&mut self, address: u64, words: Box<[u32]>) {
        use std::collections::btree_map::Entry;
        match self.0.entry(address) {
            Entry::Vacant(entry) => { entry.insert(Some(words)); }
            Entry::Occupied(mut entry) => {
                if entry.get().as_deref() != Some(&words[..]) {
                    entry.insert(None);
                }
            }
        }
    }

    pub(crate) fn matches(&self, address: u64, words: &[u32]) -> bool {
        self.0.get(&address).and_then(Option::as_deref) == Some(words)
    }

    #[cfg(test)]
    pub(crate) fn for_test(address: u64, words: &[u32]) -> Self {
        Self(BTreeMap::from([(address, Some(words.into()))]))
    }
}

/// The lookup names (STAGE2-CONTRACTS section 5, plus one the contract does not have).
pub(crate) mod lookup {
    pub const STORE_MISS: &str = "store_miss";
    /// More than one stored header (RSRC2 or thread-group size) for one (content hash, wave size): the
    /// contract's `ComputeId` carries no header, so the lookup cannot tell which the game's dispatch
    /// means. The dispatch consumer's header check (`cs_regs_differ_header`) cannot help: it runs after.
    pub const STORE_HEADER_AMBIGUOUS: &str = "store_header_ambiguous";
    /// The id has stored programs, none with the dispatch's own RSRC2 and thread counts (`ComputeIndex::facts_by_header`).
    pub const STORE_HEADER_UNMATCHED: &str = "store_header_unmatched";
    /// More than one stored program of one header for one (content hash, wave size), differing in the
    /// resource facts their translations were made for: `ComputeId` carries no resource facts.
    pub const STORE_SPEC_AMBIGUOUS: &str = "store_resource_spec_ambiguous";
    /// A dispatch's own resource specs match none of the stored programs of its id (`ComputeIndex::facts_for`).
    pub const STORE_SPEC_UNMATCHED: &str = "store_resource_spec_unmatched";
    /// The candidates still differ in a resource specialization the replay does not have.
    pub const STORE_RESOURCE_INPUTS_UNPROVED: &str = "compute_store_resource_inputs_unproved";
    pub const STORE_NOT_READY: &str = "store_not_ready";
}

/// The stored compute programs of a store folder, indexed by the registered content hash and the wave
/// size, and the device objects made for them. `compute` is lane G's lookup; `facts` is the same
/// without a device.
pub(crate) struct ComputeIndex {
    by_id: HashMap<ComputeId, Vec<Facts>>,
    objects: HashMap<u64, ComputeObject>,
    /// Where each program's resources sit in its descriptor set, by program id (`set_recipe`).
    slots: HashMap<u64, DispatchSlots>,
}

/// The SGPR block's descriptor slot, and (slot, resource index, why a dispatch cannot fill it) of each binding.
type DispatchSlots = (u32, Vec<(u32, u32, Option<&'static str>, bool, bool)>);

impl ComputeIndex {
    pub(crate) fn loaded_facts(&self, id: &ComputeId, program_id: u64) -> Option<&Facts> {
        self.by_id.get(id)?.iter().find(|facts| facts.program_id == program_id)
    }

    pub(crate) fn new() -> Self {
        Self { by_id: HashMap::new(), objects: HashMap::new(), slots: HashMap::new() }
    }

    /// Adds a stored program. A program the lowering would refuse is not added by the caller.
    pub(crate) fn insert(&mut self, program: &ComputeProgram, resources: &[Resource]) -> Result<(), String> {
        self.insert_prepared(Self::prepare(program, resources, program.id())?);
        Ok(())
    }

    /// Independent per record. The trusted loader already checked the program id before loading the object.
    pub(super) fn prepare(program: &ComputeProgram, resources: &[Resource], program_id: u64) -> Result<(ComputeId, Facts), String> {
        let regs = program.regs().map_err(|e| e.to_string())?;
        let spec = program.cs.key_spec()?;
        let cs = std::num::NonZeroU64::new(program.cs.code_hash).ok_or("zero content hash")?;
        let (vgprs, uses) = match rdna::decode_program(&program.cs.code) {
            Ok(insts) => (
                rdna::vgprs::vgpr_extent_bounded(&insts).map_err(|r| r.name),
                Ok(reguse::uses_of(&insts, regs.rsrc2)),
            ),
            // Keep the distinct refusal names of the two word scans.
            Err(_) => (Err("vgpr_decode_failed"), Err("program_use_decode_failed")),
        };
        let module_bytes = program.module_bytes(spec.wave64);
        let facts = Facts {
            program_id,
            module_bytes,
            replay_words: (module_bytes != 0 || program.from_registers).then(|| Arc::from(&program.cs.code[..])),
            rsrc1: regs.rsrc1,
            vgprs,
            uses,
            rsrc2: regs.rsrc2,
            local_size: spec.cs_local_size,
            bindings: resources.iter().map(|r| CsBinding { res: r.res, kind: r.kind, writes: r.writes }).collect(),
            modifier: program.modifier,
            from_registers: program.from_registers,
            push: program.push,
            sgpr_pc: program.sgpr_pc,
            layout: program.bindings.clone(),
            watchdog: program.watchdog,
            resources: spec.resources.clone(),
            spec: program.cs.spec.clone(),
            spirv_hash: program.cs.spirv_hash,
            addresses: spec.addresses,
            denorm32_left: spec.float_mode.is_some_and(|fm| crate::gpu::spirv_code::denorm32_left(fm, &crate::gpu::vk::float_facts())),
            partial_tail: spec.partial_tail,
        };
        let id = ComputeId { cs, spec: contract::ComputeSpec { wave64: spec.wave64 } };
        Ok((id, facts))
    }

    pub(super) fn insert_prepared(&mut self, (id, facts): (ComputeId, Facts)) {
        let entry = self.by_id.entry(id).or_default();
        if !entry.iter().any(|f| f.program_id == facts.program_id) {
            entry.push(facts);
        }
    }

    /// The stored program of `id` and its facts: the program that reads its buffers through descriptors (a dyn_buffers variant
    /// is only asked for by `facts_for`, with `addresses`).
    pub(crate) fn facts(&self, id: &ComputeId) -> Result<&Facts, &'static str> {
        // One program per id: the buffers of every program are read by address (`Spec::addresses`), so no form is left out.
        let many: Vec<&Facts> = self.by_id.get(id).into_iter().flatten().collect();
        Self::one_of(&many)
    }

    fn one_of<'a>(many: &[&'a Facts]) -> Result<&'a Facts, &'static str> {
        match many {
            [] => Err(lookup::STORE_MISS),
            [one] => Ok(one),
            many if many.iter().any(|f| (f.rsrc2, f.local_size) != (many[0].rsrc2, many[0].local_size)) => Err(lookup::STORE_HEADER_AMBIGUOUS),
            // One program under several record ids (only the raw header words differ): any of them, the first.
            many if many[1..].iter().all(|f| many[0].same_program(f)) => Ok(many[0]),
            // The same header, other programs: the resource facts (formats, image shapes) differ, and the
            // contract's `ComputeId` carries none. Never the first of them by chance.
            _ => Err(lookup::STORE_SPEC_AMBIGUOUS),
        }
    }

    /// The stored program of `id` whose header is the dispatch's own: the stored programs of the id are compared by (RSRC2, thread
    /// counts) with the dispatch's registers, and the ones that agree must be one program (`one_of`: the same translation under
    /// several record ids is one). None that agree is `STORE_HEADER_UNMATCHED`, which is never a guess of the nearest. The cost is one
    /// compare per stored program of the id (two for the two ids of the game's files that have more than one); the lookup by id alone
    /// (`facts`) is unchanged and is what a dispatch asks first.
    pub(crate) fn facts_by_header(&self, id: &ComputeId, header: &DispatchHeader) -> Result<&Facts, &'static str> {
        let many: Vec<&Facts> = self.by_id.get(id).into_iter().flatten().collect();
        if many.is_empty() {
            return Err(lookup::STORE_MISS);
        }
        // The stored header that is the dispatch's own word comes first; failing one, a header that differs only in the exception enables
        // of a program with no trap handler (`rsrc2_matches_header`: the translation reads none of those bits).
        let mut same: Vec<&Facts> = many.iter().copied().filter(|f| f.rsrc2 == header.rsrc2 && f.local_size == header.local).collect();
        if same.is_empty() {
            same = many.into_iter().filter(|f| crate::gpu::native_frame::compute::rsrc2_matches_header(header.rsrc2, f.rsrc2) && f.local_size == header.local).collect();
        }
        if same.is_empty() {
            return Err(lookup::STORE_HEADER_UNMATCHED);
        }
        Self::one_of(&same)
    }

    /// `facts`, and when the id is ambiguous in resource specs (`STORE_SPEC_AMBIGUOUS`), the one stored program whose
    /// resource facts equal the dispatch's own `specs` (the equality the dispatch checks after the lookup, by the rule
    /// the store builds them by). `specs` is indexed by the plan's resource index: `Some` is compared, `None` is not
    /// (a global and a sampler, or a resource whose descriptor a shader of the frame wrote: the CPU has no spec of it, and the
    /// device checks it against the stored one). Programs that are one program under several record ids count once. No
    /// survivor is `STORE_SPEC_UNMATCHED`, several stay `STORE_SPEC_AMBIGUOUS`: never the first of them by chance.
    /// `addresses`: only the dyn_buffers variants (a V# a shader wrote cannot be read by the CPU, so the program reads every
    /// buffer by address); otherwise only the descriptor forms.
    pub(crate) fn facts_for(&self, id: &ComputeId, specs: &DispatchSpecs, addresses: bool) -> Result<&Facts, &'static str> {
        let _ = addresses;
        let forms: Vec<&Facts> = self.by_id.get(id).into_iter().flatten().collect();
        match Self::one_of(&forms) {
            Err(lookup::STORE_SPEC_AMBIGUOUS) => {}
            // One program that has no spec matching the dispatch's own (formats the stored program was not made for) is not
            // the dispatch's program: the check that follows the lookup names it.
            other => return other,
        }
        let mut hits = forms.iter().copied().filter(|f| {
            f.resources.len() == specs.len() && specs.iter().zip(&f.resources).all(|(want, have)| want.as_ref().is_none_or(|w| w == have))
        });
        let Some(first) = hits.next() else { return Err(lookup::STORE_SPEC_UNMATCHED) };
        if hits.all(|f| first.same_program(f)) { Ok(first) } else { Err(lookup::STORE_SPEC_AMBIGUOUS) }
    }

    /// WhatIf needs the specialization of this dispatch, even if the ordinary
    /// consumer would stop at an ambiguous store lookup. Match the translation's
    /// RSRC1 fields, RSRC2 and local size before considering resource facts.
    /// A GPU-written V# requires addresses. A CPU-known V# can also use them.
    /// The whole-game store may have a compatible one-form image specialization
    /// (for example, Any class). Prefer an exact capture key when it is known.
    pub(crate) fn facts_for_dispatch(
        &self, id: &ComputeId, header: &DispatchHeader, rsrc1: u32, resources: Option<&WhatIfComputeResources>,
    ) -> Result<&Facts, &'static str> {
        let forms = self.by_id.get(id).ok_or(lookup::STORE_MISS)?;
        let key = rsrc1 & TRANSLATION_RSRC1_MASK;
        // The stored word equal to the dispatch's own first; else one that differs only in the exception enables of a program with no
        // trap handler (`rsrc2_matches_header`).
        let select = |relaxed: bool| forms.iter().filter(move |f| {
            let header_matches = if relaxed { crate::gpu::native_frame::compute::rsrc2_matches_header(header.rsrc2, f.rsrc2) } else { f.rsrc2 == header.rsrc2 };
            header_matches && f.local_size == header.local && f.rsrc1 & TRANSLATION_RSRC1_MASK == key
        });
        let mut candidates = select(select(false).next().is_none()).peekable();
        let Some(first) = candidates.peek().copied() else {
            return Err(lookup::STORE_HEADER_UNMATCHED);
        };
        let Some(resources) = resources else {
            return if candidates.skip(1).all(|other| first.same_translation(other)) { Ok(first) } else { Err(lookup::STORE_SPEC_AMBIGUOUS) };
        };
        let matches = |compatible: bool| candidates.clone().filter(move |f| {
            (!resources.needs_addresses || f.addresses)
                && resources.specs.len() == f.resources.len()
                && resources.specs.iter().zip(&f.resources).enumerate().all(|(i, (&actual, &stored))| {
                    actual.is_none_or(|actual| {
                        stored == actual || compatible && (spec_fits(stored, actual)
                            || resources.arrayed_2d.binary_search(&i).is_ok()
                                && matches!(actual, ResSpec::Image { dim: tr::ImageDim::D2, class, depth }
                                    if spec_fits(stored, ResSpec::Image { dim: tr::ImageDim::D2Array, class, depth })))
                    })
                })
        }).peekable();
        if resources.specs.iter().any(Option::is_none) {
            let mut possible = matches(true);
            let first = possible.next().ok_or(lookup::STORE_SPEC_UNMATCHED)?;
            // If every compatible form agrees at all unknown slots, those
            // slots cannot break a tie between exact and generic known facts.
            if possible.any(|other| resources.specs.iter().zip(first.resources.iter().zip(&other.resources))
                .any(|(actual, (a, b))| actual.is_none() && a != b))
            {
                return Err(lookup::STORE_RESOURCE_INPUTS_UNPROVED);
            }
        }
        let mut hits = matches(false);
        if hits.peek().is_none() {
            hits = matches(true);
        }
        let first = hits.next().ok_or(lookup::STORE_SPEC_UNMATCHED)?;
        if hits.all(|other| first.same_translation(other)) { Ok(first) } else { Err(lookup::STORE_SPEC_AMBIGUOUS) }
    }

    /// Gives the index the recipe of a stored program: where each of its resources sits in the descriptor set.
    pub(crate) fn set_recipe(&mut self, program_id: u64, recipe: &[RecipeRow]) -> Result<(), &'static str> {
        let slots = recipe::dispatch_slots(recipe).ok_or("compute_recipe_without_sgpr_row")?;
        self.slots.insert(program_id, slots);
        Ok(())
    }

    /// Hands the device objects made for a program to the index (the loader's, `programs_loaded`).
    pub(crate) fn set_object(&mut self, program_id: u64, object: ComputeObject) {
        self.objects.insert(program_id, object);
    }

    pub(crate) fn len(&self) -> usize {
        self.by_id.values().map(Vec::len).sum()
    }

    /// A save can lack an executable's detached shader object. Admit its code only where
    /// one wave and one complete installed translation are possible. Identical translations
    /// with different packet modifiers count once, as in the ordinary lookup.
    pub(crate) fn replay_keys(&self) -> Vec<ReplayKey> {
        let mut keys: Vec<_> = self.from_registers().into_iter().map(ReplayKey::Registers).collect();
        for (id, forms) in &self.by_id {
            let other_wave = ComputeId { cs: id.cs, spec: contract::ComputeSpec { wave64: !id.spec.wave64 } };
            let Some(first) = forms.first() else { continue };
            if first.module_bytes == 0 || self.by_id.contains_key(&other_wave)
                || !self.objects.contains_key(&first.program_id) || !self.slots.contains_key(&first.program_id)
                || !forms[1..].iter().all(|f| f.module_bytes == first.module_bytes && first.same_program(f))
            {
                continue;
            }
            keys.push(ReplayKey::ReadOnlyModule { hash: id.cs.get(), bytes: first.module_bytes as usize });
        }
        keys
    }

    /// Checked companion to the address-only reader's legacy keys. Keep every
    /// installed form until the recorded dispatch can separate the candidates.
    pub(crate) fn replay_forms(&self) -> ReplayForms {
        let runnable = |form: &&Facts| self.objects.contains_key(&form.program_id) && self.slots.contains_key(&form.program_id);
        ReplayForms {
            prepared: self.by_id.iter().filter_map(|(&id, forms)| {
                let forms: Vec<_> = forms.iter().filter(runnable).filter(|form| form.replay_words.is_some()).cloned().collect();
                (!forms.is_empty()).then_some((id, forms))
            }).collect(),
            installed: self.by_id.iter().filter(|(_, forms)| forms.iter().any(|form| runnable(&form))).map(|(id, _)| id.cs.get()).collect(),
        }
    }

    /// The registered content hashes of the stored programs built from dispatch registers (no shader object).
    pub(crate) fn from_registers(&self) -> Vec<u64> {
        let mut out: Vec<u64> = self.by_id.iter().filter(|(_, f)| f.iter().any(|f| f.from_registers)).map(|(id, _)| id.cs.get()).collect();
        out.sort_unstable();
        out.dedup();
        out
    }
}

impl ComputeIndex {
    pub(crate) fn bound_facts(
        &self, id: &ComputeId, lookup: ComputeLookup<'_>, shader: ash::vk::ShaderEXT,
    ) -> Option<&Facts> {
        let facts = match lookup {
            ComputeLookup::Id => self.facts(id),
            ComputeLookup::Header(header) => self.facts_by_header(id, header),
            ComputeLookup::Specs(specs, addresses) => self.facts_for(id, specs, addresses),
        }.ok()?;
        (self.objects.get(&facts.program_id)?.shader == shader).then_some(facts)
    }

    fn program_of(&self, facts: &Facts) -> Result<CsProgram, &'static str> {
        let object = *self.objects.get(&facts.program_id).ok_or(lookup::STORE_NOT_READY)?;
        Ok(CsProgram { object, bindings: facts.bindings.clone(), rsrc2: facts.rsrc2, rsrc1: facts.rsrc1, vgprs: facts.vgprs, uses: facts.uses, denorm32_left: facts.denorm32_left, partial_tail: facts.partial_tail })
    }

    fn slots_of(&self, facts: &Facts) -> Result<ComputeSlots, &'static str> {
        let (sgpr, rows) = self.slots.get(&facts.program_id).ok_or(lookup::STORE_NOT_READY)?;
        let res = rows.iter().map(|&(binding, res, unsupported, mips, address)| {
            let spec = facts.resources.get(res as usize).copied().ok_or("compute_slot_without_spec")?;
            Ok(ResSlot { res, binding, spec, unsupported, mips, address })
        }).collect::<Result<Vec<_>, &'static str>>()?;
        Ok(ComputeSlots { sgpr: *sgpr, res, watchdog: facts.watchdog, bindings: facts.layout.len() as u32 })
    }
}

impl ComputeIndex {
    /// The stored program of `id` (by `specs` when the dispatch's own resource specs are given and the id is ambiguous), its
    /// slots and its id: what the lax store answers a dispatch the strict store has no program for.
    pub(crate) fn lax_lookup(&self, id: &ComputeId, specs: Option<&DispatchSpecs>) -> Result<(CsProgram, ComputeSlots, u64), &'static str> {
        let facts = match specs {
            Some(s) => self.facts_for(id, s, false)?,
            None => self.facts(id)?,
        };
        Ok((self.program_of(facts)?, self.slots_of(facts)?, facts.program_id))
    }
}

impl ComputeStore for ComputeIndex {
    fn compute(&self, id: &ComputeId) -> Result<CsProgram, &'static str> {
        self.program_of(self.facts(id)?)
    }

    fn what_if_table_shader(&self, id: &ComputeId, shader: ash::vk::ShaderEXT, code: &[rdna::Inst]) -> Result<crate::gpu::native_frame::compute::ReplayTableShader, &'static str> {
        let facts = self.by_id.get(id).into_iter().flatten()
            .find(|facts| self.objects.get(&facts.program_id).is_some_and(|object| object.shader == shader))
            .ok_or("table_probe_stored_spec_unavailable")?;
        let spec = Spec::from_words(&facts.spec).ok_or("table_probe_stored_spec_unavailable")?;
        super::computevk::replay_table_shader(code, &spec)
    }

    fn compute_by_header(&self, id: &ComputeId, header: &DispatchHeader) -> Result<CsProgram, &'static str> {
        self.program_of(self.facts_by_header(id, header)?)
    }

    fn compute_for(&self, id: &ComputeId, specs: &DispatchSpecs, addresses: bool) -> Result<CsProgram, &'static str> {
        self.program_of(self.facts_for(id, specs, addresses)?)
    }
}

impl ComputeSlotSource for ComputeIndex {
    fn slots(&self, id: &ComputeId) -> Result<ComputeSlots, &'static str> {
        self.slots_of(self.facts(id)?)
    }

    fn slots_by_header(&self, id: &ComputeId, header: &DispatchHeader) -> Result<ComputeSlots, &'static str> {
        self.slots_of(self.facts_by_header(id, header)?)
    }

    fn slots_for(&self, id: &ComputeId, specs: &DispatchSpecs, addresses: bool) -> Result<ComputeSlots, &'static str> {
        self.slots_of(self.facts_for(id, specs, addresses)?)
    }
}

/// The program records of a store folder's `compute` directory, each lowered again as a load check
/// (no device): its SPIR-V hash must be the stored one. Programs that do not read or whose SPIR-V
/// differs are counted by name and left out.
pub(crate) fn load_programs(store: &Path) -> Result<(Vec<Lowered>, Census), String> {
    let dir = child(store, "compute")?;
    let entries = match std::fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok((Vec::new(), Census::default())),
        Err(e) => return Err(e.to_string()),
    };
    let mut paths: Vec<_> = entries.filter_map(Result::ok).map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "a7cp")).collect();
    paths.sort();
    load_programs_at(paths)
}

/// Where `load_programs_at` spent its time: microseconds summed over its threads, and the pass's own wall clock.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RecordPhases {
    /// `ComputeProgram::read`: the record file read and decoded.
    pub read_us: u128,
    /// The record's key spec, the capture and the lowering again (decode, lane scan, analysis, translation: `lower_with`).
    pub lower_us: u128,
    /// The check that the lowering equals the record.
    pub compare_us: u128,
    /// The wall clock of the threaded pass, and the threads it ran on.
    pub wall_us: u128,
    pub threads: usize,
}

/// `load_programs` over the record files named (the shared store's entries).
pub(crate) fn load_programs_at(paths: Vec<PathBuf>) -> Result<(Vec<Lowered>, Census), String> {
    load_programs_timed(paths, super::startup::load_threads()).map(|(loaded, census, _)| (loaded, census))
}

/// `load_programs_at` on `threads` threads, with where the time went (the live store line prints it).
pub(crate) fn load_programs_timed(paths: Vec<PathBuf>, threads: usize) -> Result<(Vec<Lowered>, Census, RecordPhases), String> {
    let mut loaded = Vec::new();
    let mut census = Census::default();
    let paths: Vec<PathBuf> = paths.into_iter().take(MAX_COMPUTE_PROGRAMS + 1).collect();
    let mut phases = RecordPhases { threads: threads.max(1), ..Default::default() };
    let wall = std::time::Instant::now();
    // Each record is read and lowered again on the load threads (the live boot's 769 programs took 53 s one after the other,
    // before the first flip); the outcomes are merged here in path order, so the result is what a single thread would make.
    let outcomes = super::wholetool::parallel(&paths, threads, |path| {
        let mut us = [0u128; 3];
        let t = std::time::Instant::now();
        let outcome = (|| -> Result<Lowered, Refusal> {
            let program = ComputeProgram::read(path).map_err(|e| Refusal::with("compute_record_unreadable", e))?;
            us[0] = t.elapsed().as_micros();
            let t = std::time::Instant::now();
            let capture = ComputeCapture {
                header: program.cs.header.clone(), code: program.cs.code.clone(), code_hash: program.cs.code_hash,
                modifier: program.modifier, from_registers: program.from_registers,
            };
            let spec = program.cs.key_spec().map_err(Refusal::new)?;
            let again = lower_with(&capture, spec.wave64, Some(&spec.resources), spec.bindless, spec.addresses, true)?;
            us[1] = t.elapsed().as_micros();
            let t = std::time::Instant::now();
            let same = again.program == program;
            us[2] = t.elapsed().as_micros();
            if !same {
                return Err(Refusal::new("compute_record_differs"));
            }
            Ok(again)
        })();
        (outcome, us)
    });
    phases.wall_us = wall.elapsed().as_micros();
    for (outcome, us) in outcomes {
        phases.read_us += us[0];
        phases.lower_us += us[1];
        phases.compare_us += us[2];
        if loaded.len() == MAX_COMPUTE_PROGRAMS {
            census.note(&Err(Refusal::new("compute_bound")));
            break;
        }
        match outcome {
            Ok(again) => {
                census.items += 1;
                census.lowered += 1;
                census.note_padded(&again);
                loaded.push(again);
            }
            Err(refusal) => census.note(&Err(refusal)),
        }
    }
    Ok((loaded, census, phases))
}

/// `load_programs`, indexed by the registered content hash and the wave size (no device objects yet).
pub(crate) fn load_index(store: &Path) -> Result<(ComputeIndex, Census), String> {
    let (loaded, mut census) = load_programs(store)?;
    let mut index = ComputeIndex::new();
    for lowered in &loaded {
        let made = index.insert(&lowered.program, &lowered.resources)
            .and_then(|()| index.set_recipe(lowered.program.id(), &lowered.recipe).map_err(String::from));
        if let Err(e) = made {
            census.lowered -= 1;
            census.note(&Err(Refusal::with("compute_index_refused", e)));
        }
    }
    Ok((index, census))
}

// ---------------------------------------------------------------------------------------------
// Shapes: what a dispatch adds to a registered program
// ---------------------------------------------------------------------------------------------

/// One thing to build: a registered compute program, the wave size a dispatch ran it with, and the
/// resource facts (buffer formats, image shapes) the dispatch's descriptors give. `ComputeId` carries
/// the wave size only, so two shapes of one program that differ in their resources are two stored programs
/// the lookup cannot tell apart (`lookup::STORE_SPEC_AMBIGUOUS`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct ComputeShape {
    pub capture: ComputeCapture,
    pub wave64: bool,
    pub resources: Vec<ResSpec>,
    /// The dyn_buffers form (`Spec::addresses`, bindless only): the program reads its buffers by device address.
    pub addresses: bool,
}

impl ComputeShape {
    /// The native spec text of the shape: the frozen set with these resources (`native_spec`).
    fn spec_text(&self) -> Result<String, Refusal> {
        let regs = ComputeRegs::read(&self.capture.header)?;
        Ok(shape_spec_words(&regs, self.wave64, self.resources.clone(), self.addresses))
    }

    pub(crate) fn id(&self) -> u64 {
        let mut hash = Fnv::new();
        hash.u64(self.capture.id());
        hash.bytes(self.spec_text().unwrap_or_default().as_bytes());
        hash.finish()
    }

    pub(crate) fn encode(&self) -> Result<Vec<u8>, String> {
        let mut out = SHAPE_MAGIC.to_vec();
        put_bytes(&mut out, &self.capture.encode());
        put_bytes(&mut out, self.spec_text().map_err(|e| e.to_string())?.as_bytes());
        seal(&mut out);
        Ok(out)
    }

    pub(crate) fn decode(bytes: &[u8]) -> Result<Self, String> {
        let mut input = Bytes::checked(bytes, SHAPE_MAGIC)?;
        let capture = ComputeCapture::decode(input.bytes(MAX_PROGRAM_BYTES)?)?;
        let text = std::str::from_utf8(input.bytes(256 * 1024)?).map_err(|_| "invalid spec text")?;
        input.end()?;
        let spec = Spec::from_words(text).ok_or_else(|| super::undecodable_words(text, "the shape's spec does not parse"))?;
        let shape = Self { capture, wave64: spec.wave64, resources: spec.resources, addresses: spec.addresses };
        if shape.spec_text().map_err(|e| e.to_string())? != text {
            return Err("the shape's spec is not the native one".into());
        }
        Ok(shape)
    }

    pub(crate) fn write(&self, dir: &Path) -> Result<(), String> {
        let dir = child(dir, "compute")?;
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let path = child(&dir, format!("{:016x}.a7cd", self.id()))?;
        atomic_write(&path, &self.encode()?).map_err(|e| e.to_string())
    }

    pub(crate) fn read(path: &Path) -> Result<Self, String> {
        Self::decode(&read_limited(path, 2 * MAX_PROGRAM_BYTES + 256 * 1024).map_err(|e| e.to_string())?)
    }

    pub(super) fn lower_for_store(&self) -> (Result<Lowered, Refusal>, Option<Adopted>) {
        lower_for_store(&self.capture, self.wave64, Some(&self.resources), self.addresses)
    }

    /// The lowering of the shape.
    pub(crate) fn lower(&self) -> Result<Lowered, Refusal> {
        lower_with(&self.capture, self.wave64, Some(&self.resources), super::tool::bindless_records(), self.addresses, true)
    }
}

fn shape_spec_words(regs: &ComputeRegs, wave64: bool, resources: Vec<ResSpec>, addresses: bool) -> String {
    let mut spec = native_spec(regs, wave64, resources);
    spec.addresses = addresses;
    spec.to_words()
}

/// Shared by the offline builder and the replay stop consumer. Identifies
/// the actual selection inputs before device lowering or padding retries.
pub(in crate::gpu) fn receipt_selector(
    regs: &ComputeRegs, wave64: bool, resources: Vec<ResSpec>, addresses: bool,
) -> u64 {
    super::checksum(shape_spec_words(regs, wave64, resources, addresses).as_bytes())
}

/// The shapes of an input folder's `compute` directory, in file order, and how many shape files were skipped. A file that does not read is
/// an error, never skipped, except one whose spec words are of another version token (`spec_words_old_token`, `undecodable_words`: a shape
/// a build before the current words grammar wrote, which no folder name guards): that is counted, never read with this grammar, and the
/// shape is made again under the current one when the input is made again. Per-frame cost: none (a build's input read, one text compare of a
/// shape's first word per file).
pub(crate) fn read_shapes_counted(input: &Path) -> Result<(Vec<ComputeShape>, usize), String> {
    let dir = child(input, "compute")?;
    let entries = match std::fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok((Vec::new(), 0)),
        Err(e) => return Err(e.to_string()),
    };
    let mut paths: Vec<_> = entries.filter_map(Result::ok).map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "a7cd")).collect();
    paths.sort();
    let mut shapes = Vec::with_capacity(paths.len());
    let mut old = 0;
    for path in &paths {
        match ComputeShape::read(path) {
            Ok(shape) => shapes.push(shape),
            Err(e) if super::is_old_token(&e) => old += 1,
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
    }
    Ok((shapes, old))
}

/// `read_shapes_counted`, the skipped count printed once as a named line when it is not zero.
pub(crate) fn read_shapes(input: &Path) -> Result<Vec<ComputeShape>, String> {
    let (shapes, old) = read_shapes_counted(input)?;
    if old > 0 {
        eprintln!("A7 {} kind=compute_shape skipped={old} read={}", tr::OLD_TOKEN_NAME, shapes.len());
    }
    Ok(shapes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::compute::{num_class, refusal as consumer};
    use rdna::translate::{ImageDim, NumClass};

    /// Check the very same per-save records the replay opens, including retranslation
    /// failures otherwise counted only in the census. Read-only and opt-in.
    #[test]
    #[ignore = "requires DS_CHECK_ENTRIES and DS_CHECK_MANIFEST from a prepared native store"]
    fn prepared_compute_records_match_the_replay_translation() {
        let _device = crate::mem::test_state::DEVICE.lock();
        crate::gpu::native_pass::direct::device::enable_tool();
        crate::gpu::vk::init().expect("Vulkan tool device");
        let entries = PathBuf::from(std::env::var_os("DS_CHECK_ENTRIES").expect("entries"));
        let manifest = PathBuf::from(std::env::var_os("DS_CHECK_MANIFEST").expect("manifest"));
        let text = std::fs::read_to_string(manifest).unwrap();
        let mut ids = std::collections::BTreeSet::new();
        for key in text.lines().filter_map(|s| s.strip_prefix("c ")) {
            assert!(ids.insert(u64::from_str_radix(key, 16).unwrap()));
        }
        assert!(!ids.is_empty());
        let paths = ids.iter().map(|id| entries.join(format!("{id:016x}")).join(format!("{id:016x}.a7cp"))).collect();
        let (loaded, census, _) = load_programs_timed(paths, 8).unwrap();
        let present: std::collections::BTreeSet<_> = loaded.iter().map(|l| l.program.id()).collect();
        eprintln!("PREPARED listed={} loaded={} refusals={:?} examples={:?}", ids.len(), present.len(), census.refused, census.examples);
        for id in ids.difference(&present).take(16) {
            let path = entries.join(format!("{id:016x}")).join(format!("{id:016x}.a7cp"));
            let program = match ComputeProgram::read(&path) {
                Ok(p) => p,
                Err(e) => { eprintln!("RELOAD {id:016x} read={e}"); continue; }
            };
            let cap = ComputeCapture {
                header: program.cs.header.clone(), code: program.cs.code.clone(), code_hash: program.cs.code_hash,
                modifier: program.modifier, from_registers: program.from_registers,
            };
            let spec = program.cs.key_spec().unwrap();
            match lower_with(&cap, spec.wave64, Some(&spec.resources), spec.bindless, spec.addresses, true) {
                Err(r) => eprintln!("RELOAD {id:016x} lowering={r}"),
                Ok(l) => {
                    let p = &l.program;
                    eprintln!("RELOAD {id:016x} new={:016x} code={:016x} spec_diff={} spv_diff={} write_diff={} layout_diff={} cs_equal={} old_spv={:016x} new_spv={:016x}",
                        p.id(), cap.code_hash, program.cs.spec != p.cs.spec, program.cs.spirv_hash != p.cs.spirv_hash,
                        program.cs.write_bits != p.cs.write_bits, program.bindings != p.bindings, program.cs == p.cs,
                        program.cs.spirv_hash, p.cs.spirv_hash);
                    if program.cs.spec != p.cs.spec {
                        let a = program.cs.spec.split_whitespace();
                        let b = p.cs.spec.split_whitespace();
                        eprintln!("SPEC_DIFF {:?}", a.zip(b).enumerate().filter(|(_, (a,b))| a != b).take(5).collect::<Vec<_>>());
                    }
                }
            }
        }
        assert!(ids == present && census.refused.is_empty(), "prepared compute records lost on reload");
    }

    /// A compute header: 0x1e fixed bytes (stage 0, no CX pairs, `pairs` SH pairs), then the SH pairs.
    pub(super) fn header(pairs: &[(u32, u32)]) -> Vec<u8> {
        let mut bytes = vec![0u8; 0x1e];
        bytes[0x1c] = pairs.len() as u8;
        for &(reg, value) in pairs {
            bytes.extend_from_slice(&reg.to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    pub(super) fn regs(rsrc2: u32, local: [u32; 3]) -> Vec<(u32, u32)> {
        vec![(REG_PGM_LO, 0), (REG_PGM_LO + 1, 0), (REG_NUM_THREAD_X, local[0]), (REG_NUM_THREAD_X + 1, local[1]),
            (REG_NUM_THREAD_X + 2, local[2]), (REG_RSRC1, 0x402c_0000), (REG_RSRC2, rsrc2)]
    }

    /// RSRC2 for `users` user SGPRs, TGID x enabled, `lds` 128-dword units.
    fn rsrc2(users: u32, lds: u32) -> u32 {
        (users << 1) | (1 << 7) | (lds << 15)
    }

    const END: u32 = 0xbf81_0000;

    fn capture(rsrc2: u32, local: [u32; 3]) -> ComputeCapture {
        ComputeCapture::new(header(&regs(rsrc2, local)), &[END], 0x12).unwrap()
    }

    fn name(outcome: Result<Lowered, Refusal>) -> String {
        outcome.err().map(|r| r.name).unwrap_or_default()
    }

    #[test]
    fn a_header_names_its_missing_and_repeated_registers() {
        let full = regs(rsrc2(2, 0), [64, 1, 1]);
        for (i, (reg, _)) in full.iter().enumerate().skip(2) {
            let mut pairs = full.clone();
            pairs.remove(i);
            let err = ComputeCapture::new(header(&pairs), &[END], 0).err().unwrap();
            // (RSRC1 is the program's float mode: its absence has its own name.)
            let name = if *reg == REG_RSRC1 { rdna::translate::floatmode::refusal::HEADER_MISSING } else { refusal::HEADER_REG_MISSING };
            assert_eq!((err.name.as_str(), err.detail.as_str()), (name, format!("{reg:#x}").as_str()));
        }
        let mut twice = full.clone();
        twice.push((REG_RSRC2, 0));
        assert_eq!(ComputeCapture::new(header(&twice), &[END], 0).err().unwrap().name, refusal::HEADER_REG_DUPLICATE);
        // Not a compute header, or a length that disagrees with its counts.
        let mut vertex = header(&full);
        vertex[0x1a] = 2;
        assert_eq!(ComputeCapture::new(vertex, &[END], 0).err().unwrap().name, refusal::HEADER_UNREADABLE);
        let mut long = header(&full);
        long.push(0);
        assert_eq!(ComputeCapture::new(long, &[END], 0).err().unwrap().name, refusal::HEADER_UNREADABLE);
        assert_eq!(ComputeCapture::new(header(&full), &[0xffff_ffff], 0).err().unwrap().name, refusal::CODE_UNDECODABLE);
    }

    #[test]
    fn the_capture_keeps_the_program_up_to_its_last_instruction_under_the_registered_hash() {
        // Words after the last instruction are not the program: the hash is the old core's `program_hash`.
        let cap = ComputeCapture::new(header(&regs(rsrc2(2, 0), [64, 1, 1])), &[END, 0, 0], 7).unwrap();
        assert_eq!(cap.code, vec![END]);
        assert_eq!(cap.code_hash, hash_words(&[END]));
        assert_eq!(ComputeCapture::decode(&cap.encode()).unwrap(), cap);
        let mut bytes = cap.encode();
        bytes[20] ^= 1;
        assert!(ComputeCapture::decode(&bytes).is_err());
        // The id covers the modifier.
        let other = ComputeCapture { modifier: 8, ..cap.clone() };
        assert_ne!(cap.id(), other.id());
    }

    #[test]
    fn the_build_refuses_what_it_cannot_prove_by_name() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let ok = |rsrc2, local| name(lower(&capture(rsrc2, local), true, None));
        assert_eq!(ok(rsrc2(2, 0), [64, 1, 1]), "");
        assert_eq!(ok(rsrc2(2, 0), [64, 16, 2]), refusal::WORKGROUP_OVER_LIMIT);
        assert_eq!(ok(rsrc2(2, 0), [0, 1, 1]), refusal::WORKGROUP_OVER_LIMIT);
        assert_eq!(ok(rsrc2(2, 0), [64 | 1 << 16, 1, 1]), refusal::PARTIAL_GROUP);
        assert_eq!(ok(rsrc2(17, 0), [64, 1, 1]), refusal::USER_SGPR_OVER_16);
        assert_eq!(ok(rsrc2(16, 0), [64, 1, 1]), "");
        // TG_SIZE_EN is taken: the one-wave group builds the word, and a program that reads it whole is the named refusal.
        assert_eq!(ok(rsrc2(2, 0) | RSRC2_TG_SIZE_EN, [64, 1, 1]), "");
        // Row sh-0233 (LDS_SIZE): every unit count up to the ISA's 64 kB is taken (the device's own limit is `lds_over_limit`: no device here),
        // above it no workgroup of the console exists.
        for units in [0, 1, 17, 96, 97, 100, 127, 128] {
            assert_eq!(ok(rsrc2(2, units), [64, 1, 1]), "", "units {units}");
        }
        for units in [129, 130, 255, 511] {
            assert_eq!(ok(rsrc2(2, units), [64, 1, 1]), refusal::LDS_SIZE_OVER_ISA_LIMIT, "units {units}");
        }
    }

    #[test]
    fn what_if_preserves_compute_store_spirv_and_ids() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let offer = crate::gpu::offer_modes::current().lod_offer();
        // RDNA2 ISA §12.5: S_NOP and S_ENDPGM. §12.12:
        // V_READLANE_B32 reads v1 at lane 1 into s2; wave32 admits it.
        let read = [0xd760_0002, 257 | 129 << 9, END];
        let control = [0xbf80_0000, END];
        for (words, wave64) in [(&control[..], false), (&read[..], false), (&control[..], true)] {
            let captured = ComputeCapture::new(header(&regs(rsrc2(2, 0), [64, 1, 1])), words, 0x12).unwrap();
            let baseline = lower_offered(&captured, wave64, None, false, false, true, &offer).unwrap();
            let modes = crate::gpu::offer_modes::current();
            let mut batch = rdna::seal::WitnessBatch::default();
            let mut capture = crate::seal_audit::translation_replay::Capture::default();
            let operands = capture.operands(1, 2, modes.digest_bits(), "compute-store parity");
            let observed = lower_offered_with(&captured, wave64, None, false, false, true, &offer,
                |words, hash, spec| specialize(spec, |spec| {
                    batch = rdna::seal::WitnessBatch::default();
                    shaders::translate_native_code_unkept_with(words, hash, spec, |code, plan, spec| {
                        modes.translate_sealed::<true>(code, plan, spec, &mut batch, operands, |_| {})
                    })
                }),
            ).unwrap();

            assert_eq!(observed.spirv, baseline.spirv);
            assert_eq!(observed.warnings, baseline.warnings);
            assert_eq!(observed.program, baseline.program);
            assert_eq!(observed.program.id(), baseline.program.id());
            assert_eq!(observed.program.cs.id(), baseline.program.cs.id());
            let frame_decisions: Vec<_> = batch.events().filter(|(event, _, _)| event.predicate() == "wave.frame")
                .map(|(event, _, input)| (event.branch(), input.occurrence.version)).collect();
            assert_eq!(frame_decisions, if words == read { vec![("wave.frame.pass", 0)] } else { Vec::new() });
        }
    }

    /// Row proof-0132, the code bound: a program of `MAX_CODE_WORDS` words is captured and one word more is `compute_code_too_large`
    /// (s_nop is one word, so the program's extent is its length).
    #[test]
    fn code_past_the_word_limit_is_refused_by_name_and_code_at_it_is_not() {
        const NOP: u32 = 0xbf80_0000;
        let capture = |words: usize| ComputeCapture::new(header(&regs(rsrc2(2, 0), [64, 1, 1])), &vec![NOP; words], 0);
        assert_eq!(capture(MAX_CODE_WORDS).ok().map(|c| c.code.len()), Some(MAX_CODE_WORDS));
        assert_eq!(capture(MAX_CODE_WORDS + 1).err().map(|r| r.name), Some(refusal::CODE_TOO_LARGE.to_string()));
    }

    #[test]
    fn a_lowered_program_has_the_uniform_sgpr_block_and_a_compute_layout() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let lowered = lower(&capture(rsrc2(2, 0), [64, 1, 1]), true, None).ok().unwrap();
        let program = &lowered.program;
        // One binding: the uniform SGPR block, a compute-stage uniform buffer, no push constant.
        let uniform = ash::vk::DescriptorType::UNIFORM_BUFFER.as_raw() as u32;
        assert_eq!(program.bindings.len(), 1);
        assert_eq!((program.bindings[0].kind, program.bindings[0].count, program.bindings[0].stages),
            (uniform, 1, ash::vk::ShaderStageFlags::COMPUTE.as_raw()));
        assert!(!program.sgpr_pc && program.push);
        assert_eq!(program.flags, ash::vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR.as_raw());
        // The recipe head says compute and a uniform block; the spec is the canonical native one.
        let head = lowered.recipe[0];
        assert_eq!(head.flags, ash::vk::ShaderStageFlags::COMPUTE.as_raw() as u16 | 1 << 8);
        let spec = program.cs.key_spec().unwrap();
        assert_eq!((spec.stage, spec.sgpr_ubo, spec.sgpr_pc, spec.code_base, spec.cs_local_size), (Stage::Compute, 1, None, 0, [64, 1, 1]));
        assert!(spec.wave64 && !spec.batched && !spec.addresses && !spec.per_lane && !spec.sg_waves);
        // The recipe validates against the saved layout and write bits.
        recipe::validate(&lowered.recipe, &spec, &program.cs, &program.recipe_bindings()).unwrap();
        assert!(lowered.resources.is_empty());
        // The module is what the store hashes.
        assert_eq!(program.cs.spirv_hash, super::super::words_hash(&lowered.spirv));
        assert_eq!(lowered.spirv[0], 0x0723_0203);
    }

    #[test]
    fn the_wave_size_is_part_of_the_translation() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let cap = capture(rsrc2(2, 0), [64, 1, 1]);
        let (w64, w32) = (lower(&cap, true, None).ok().unwrap(), lower(&cap, false, None).ok().unwrap());
        assert!(w64.program.wave64().unwrap() && !w32.program.wave64().unwrap());
        assert_ne!(w64.program.id(), w32.program.id());
    }

    #[test]
    fn a_resource_list_of_the_wrong_length_refuses_and_an_empty_one_fits_a_program_without_resources() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let cap = capture(rsrc2(2, 0), [64, 1, 1]);
        let image = ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false };
        assert_eq!(name(lower(&cap, true, Some(&[image]))), refusal::RESOURCE_SPEC_COUNT);
        assert_eq!(name(lower(&cap, true, Some(&[]))), "");
    }

    #[test]
    fn the_program_record_round_trips_and_refuses_a_flipped_byte() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let lowered = lower(&capture(rsrc2(2, 0), [64, 1, 1]), true, None).ok().unwrap();
        let bytes = lowered.program.encode().unwrap();
        assert_eq!(ComputeProgram::decode(&bytes).unwrap(), lowered.program);
        for at in [9, bytes.len() / 2, bytes.len() - 9] {
            let mut bad = bytes.clone();
            bad[at] ^= 0x40;
            assert!(ComputeProgram::decode(&bad).is_err(), "byte {at}");
        }
        // A graphics record's magic is not a compute record's.
        let mut graphics = bytes.clone();
        graphics[..8].copy_from_slice(b"DSA7P004");
        assert!(ComputeProgram::decode(&graphics).is_err());
    }

    #[test]
    fn what_if_rsrc1_mask_preserves_exactly_the_compute_translator_fields() {
        for wave64 in [false, true] {
            for (shift, width) in [(0, 6), (12, 8), (21, 1), (23, 1), (26, 1)] {
                for value in 0..1u32 << width {
                    let field = value << shift;
                    assert_eq!(field & TRANSLATION_RSRC1_MASK, field);
                    let raw = field | !TRANSLATION_RSRC1_MASK;
                    let registers = |rsrc1| ComputeRegs { rsrc1, rsrc2: 0, num_thread: [64, 1, 1] };
                    let decoded = |rsrc1| (registers(rsrc1).float_mode(), registers(rsrc1).vgprs(wave64));
                    assert_eq!(decoded(raw), decoded(raw & TRANSLATION_RSRC1_MASK));
                }
            }
            for bit in 0..32 {
                let base = ComputeRegs { rsrc1: 0, rsrc2: 0, num_thread: [64, 1, 1] };
                let changed = ComputeRegs { rsrc1: 1 << bit, ..base };
                let translated = changed.float_mode() != base.float_mode() || changed.vgprs(wave64) != base.vgprs(wave64);
                assert_eq!(changed.rsrc1 & TRANSLATION_RSRC1_MASK != 0, translated, "bit {bit}");
            }
        }
    }

    #[test]
    fn the_store_folder_round_trips_and_loads_into_the_index_by_content_hash() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let dir = std::env::temp_dir().join(format!("ds-compute-store-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let cap = capture(rsrc2(2, 0), [64, 1, 1]);
        cap.write(&dir).unwrap();
        let written = ComputeCapture::read(&dir.join("compute").join(format!("{:016x}.a7cc", cap.id()))).unwrap();
        assert_eq!(written, cap);
        let store = dir.join("store");
        for wave64 in [true, false] {
            lower(&cap, wave64, None).ok().unwrap().program.write(&store).unwrap();
        }
        let (index, census) = load_index(&store).unwrap();
        assert_eq!((index.len(), census.lowered), (2, 2), "{census:?}");
        let cs = std::num::NonZeroU64::new(cap.code_hash).unwrap();
        let id = |wave64| ComputeId { cs, spec: contract::ComputeSpec { wave64 } };
        let facts = index.facts(&id(true)).unwrap();
        assert_eq!((facts.rsrc2, facts.local_size, facts.modifier), (rsrc2(2, 0), [64, 1, 1], 0x12));
        assert!(facts.bindings.is_empty());
        // Another content hash misses; a program with no device object is not ready.
        let miss = ComputeId { cs: std::num::NonZeroU64::new(1).unwrap(), spec: contract::ComputeSpec { wave64: true } };
        assert_eq!(index.facts(&miss).err(), Some(lookup::STORE_MISS));
        assert_eq!(index.compute(&id(true)).err(), Some(lookup::STORE_NOT_READY));
        assert_eq!(index.compute(&miss).err(), Some(lookup::STORE_MISS));
        // A damaged file is counted by name and left out.
        let file = std::fs::read_dir(store.join("compute")).unwrap().next().unwrap().unwrap().path();
        let mut bytes = std::fs::read(&file).unwrap();
        let at = bytes.len() / 2;
        bytes[at] ^= 1;
        std::fs::write(&file, bytes).unwrap();
        let (index, census) = load_index(&store).unwrap();
        assert_eq!((index.len(), census.refused.get("compute_record_unreadable")), (1, Some(&1)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The stored program's facts carry what a dispatch is checked against (`CsProgram::rsrc1`, `CsProgram::vgprs`): the header's own
    /// COMPUTE_PGM_RSRC1 and the highest VGPR its stored code names, made when the program is added.
    #[test]
    fn a_stored_programs_facts_hold_its_header_rsrc1_and_the_highest_vgpr_its_code_names() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        const END: u32 = 0xBF81_0000;
        // v_mov_b32 v9, v2 (VOP1 op 1) and v_movrels_b32 v5, v7 (VOP1 op 67: the relative form names its bases).
        let mov = 0x7E00_0000 | 9 << 17 | 1 << 9 | (256 + 2);
        let movrels = 0x7E00_0000 | 5 << 17 | 67 << 9 | (256 + 7);
        let facts_of = |rsrc1: u32, code: &[u32]| {
            let mut pairs = regs(rsrc2(2, 0), [64, 1, 1]);
            pairs.iter_mut().find(|(r, _)| *r == REG_RSRC1).unwrap().1 = rsrc1;
            let cap = ComputeCapture::new(header(&pairs), code, 0x12).unwrap();
            let lowered = lower(&cap, true, None).ok().unwrap_or_else(|| panic!("lowers"));
            let mut index = ComputeIndex::new();
            index.insert(&lowered.program, &lowered.resources).unwrap();
            let id = ComputeId { cs: std::num::NonZeroU64::new(cap.code_hash).unwrap(), spec: contract::ComputeSpec { wave64: true } };
            index.facts(&id).unwrap().clone()
        };
        let plain = facts_of(0x402c_0145, &[mov, END]);
        assert_eq!((plain.rsrc1, plain.vgprs), (0x402c_0145, Ok(rdna::vgprs::Extent { fixed: 10, relative: false })));
        // The header's own value, not a constant: another RSRC1 is another record of the same code.
        let other = facts_of(0x402c_0000, &[mov, END]);
        assert_eq!(other.rsrc1, 0x402c_0000);
        assert!(!plain.same_program(&other), "the float mode and allocation are part of the program");
        // The control: no instruction names a VGPR.
        assert_eq!(facts_of(0x402c_0000, &[END]).vgprs, Ok(rdna::vgprs::Extent { fixed: 0, relative: false }));
        // An M0-relative access is bounded by the allocation, its bases are named (`Spec::vgprs`).
        let relative = facts_of(0x402c_017f, &[movrels, END]);
        assert_eq!(relative.vgprs, Ok(rdna::vgprs::Extent { fixed: 8, relative: true }));
    }

    #[test]
    fn compute_index_instruction_facts_match_the_independent_word_scans() {
        use rdna::vgprs::Extent;

        const MOV: u32 = 0x7e00_0000 | 9 << 17 | 1 << 9 | (256 + 2); // v_mov_b32 v9, v2
        const MOVRELS: u32 = 0x7e00_0000 | 5 << 17 | 67 << 9 | (256 + 7); // v_movrels_b32 v5, v7
        const MOV_TTMP: u32 = 0xbefb_0303; // s_mov_b32 ttmp15, s3 (the scratch offset with this header)
        const UNKNOWN_VOP1: u32 = 0x7e00_0000 | 0xff << 9;

        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let header_rsrc2 = rsrc2(2, 0);
        let mut program = lower(&capture(header_rsrc2, [64, 1, 1]), true, None).unwrap().program;
        let cases = [
            ("fixed", &[MOV, MOV_TTMP, END][..], Ok(Extent { fixed: 10, relative: false }), Ok(true)),
            ("relative", &[MOVRELS, MOV_TTMP, END][..], Ok(Extent { fixed: 8, relative: true }), Ok(true)),
            ("decode refusal", &[MOV_TTMP, 0xffff_ffff][..], Err("vgpr_decode_failed"), Err("program_use_decode_failed")),
            ("extent refusal", &[UNKNOWN_VOP1, MOV_TTMP, END][..], Err("vgpr_unknown_opcode"), Ok(true)),
        ];
        for (case, words, extent, names_ttmp_and_scratch) in cases {
            // Supply the test words after lowering so refusal cases reach the index's scans.
            program.cs.code = words.to_vec();
            program.cs.code_hash = hash_words(words);
            let mut index = ComputeIndex::new();
            index.insert(&program, &[]).unwrap();
            let id = ComputeId {
                cs: std::num::NonZeroU64::new(program.cs.code_hash).unwrap(),
                spec: contract::ComputeSpec { wave64: true },
            };
            let facts = index.facts(&id).unwrap();
            assert_eq!(facts.vgprs, rdna::vgprs::vgpr_extent_bounded_words(words).map_err(|r| r.name), "{case}");
            assert_eq!(facts.uses, reguse::uses_of_words(words, header_rsrc2), "{case}");
            assert_eq!(facts.vgprs, extent, "{case}");
            assert_eq!(
                facts.uses.map(|uses| uses.ttmp_write && uses.scratch_touched),
                names_ttmp_and_scratch,
                "{case}",
            );
        }
    }

    /// The program's spec carries the allocation its own header's VGPRS gives (the encoded count rounded up to the gfx10.3 allocation
    /// granule) and the dispatch's wave size (`Spec::vgprs`); a program with an M0-relative access lowers for every value of the field.
    #[test]
    fn a_stored_programs_spec_holds_its_headers_vgpr_allocation_and_a_relative_program_lowers_for_every_value() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        const END: u32 = 0xBF81_0000;
        let mov = 0x7E00_0000 | 9 << 17 | 1 << 9 | (256 + 2);
        let movrels = 0x7E00_0000 | 5 << 17 | 67 << 9 | (256 + 7);
        let lowered = |rsrc1: u32, code: &[u32], wave64: bool| {
            let mut pairs = regs(rsrc2(2, 0), [64, 1, 1]);
            pairs.iter_mut().find(|(r, _)| *r == REG_RSRC1).unwrap().1 = rsrc1;
            let cap = ComputeCapture::new(header(&pairs), code, 0x12).unwrap();
            lower(&cap, wave64, None)
        };
        let words = |l: Result<Lowered, Refusal>| l.ok().expect("lowers").program.cs.spec;
        // A plain program: the allocation is in its spec, per wave size (VGPRS 5: 6 encoding granules of 4 or 8, rounded up to 8 or 16).
        assert!(words(lowered(0x402c_0005, &[mov, END], true)).split(' ').any(|w| w == "g24.24"));
        assert!(words(lowered(0x402c_0005, &[mov, END], false)).split(' ').any(|w| w == "g48.48"));
        // An odd count of encoding granules gains one: VGPRS 4 is 5 granules, 20 dwords encoded and 24 allocated (wave64), 40 and 48 (wave32).
        assert!(words(lowered(0x402c_0004, &[mov, END], true)).split(' ').any(|w| w == "g20.24"));
        assert!(words(lowered(0x402c_0004, &[mov, END], false)).split(' ').any(|w| w == "g40.48"));
        // Only the VGPRS field [5:0], not the float bits above it.
        assert!(words(lowered(0x402c_0045, &[mov, END], true)).split(' ').any(|w| w == "g24.24"));
        // A relative program lowers for every VGPRS value and both wave sizes, the spec holding `of_field`'s allocation.
        for wave64 in [true, false] {
            for field in 0..64u32 {
                let a = rdna::vgprs::Allocation::of_field(field, wave64);
                let want = format!("g{}.{}", a.encoded, a.allocated);
                let spec = words(lowered(0x402c_0000 | field, &[movrels, END], wave64));
                assert!(spec.split(' ').any(|w| w == want), "VGPRS {field} wave64 {wave64}: {spec}");
            }
        }
    }

    #[test]
    fn two_headers_for_one_content_hash_are_ambiguous_by_name() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut index = ComputeIndex::new();
        let a = lower(&capture(rsrc2(2, 0), [64, 1, 1]), true, None).ok().unwrap();
        let b = lower(&capture(rsrc2(3, 0), [64, 1, 1]), true, None).ok().unwrap();
        assert_eq!(a.program.cs.code_hash, b.program.cs.code_hash);
        index.insert(&a.program, &a.resources).unwrap();
        index.insert(&a.program, &a.resources).unwrap();
        let id = ComputeId { cs: std::num::NonZeroU64::new(a.program.cs.code_hash).unwrap(), spec: contract::ComputeSpec { wave64: true } };
        assert!(index.facts(&id).is_ok());
        index.insert(&b.program, &b.resources).unwrap();
        assert_eq!(index.facts(&id).err(), Some(lookup::STORE_HEADER_AMBIGUOUS));
    }

    #[test]
    fn a_stored_programs_resource_list_is_read_from_its_recipe_rows_as_the_lowering_made_it() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // S4: the load does not lower again, so the list the index takes must be the one the lowering made.
        for specs in [Some(vec![buffer(20, 4), buffer(20, 4)]), None] {
            let Ok(lowered) = lower(&loop_capture(), true, specs.as_deref()) else { continue };
            let read = resources_of_recipe(&lowered.recipe).expect("rows in plan order");
            assert_eq!(read.iter().map(|r| (r.res, r.kind, r.writes)).collect::<Vec<_>>(),
                lowered.resources.iter().map(|r| (r.res, r.kind, r.writes)).collect::<Vec<_>>());
            assert!(!read.is_empty());
        }
        let empty = lower(&capture(rsrc2(2, 0), [64, 1, 1]), true, None).ok().unwrap();
        assert_eq!(resources_of_recipe(&empty.recipe).unwrap().len(), empty.resources.len());
        // Rows out of plan order are not a resource list.
        let mut rows = lower(&loop_capture(), true, Some(&[buffer(20, 4), buffer(20, 4)])).ok().unwrap().recipe;
        let at: Vec<usize> = rows.iter().enumerate().filter(|(_, r)| r.op == recipe::RecipeOp::Resource).map(|(i, _)| i).collect();
        rows.swap(at[0], at[1]);
        assert!(resources_of_recipe(&rows).is_none());
    }

    #[test]
    fn the_dispatchs_own_header_picks_among_two_stored_headers_and_no_equal_header_is_named() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use crate::gpu::native_frame::regs::{Regs, Space};
        let mut index = ComputeIndex::new();
        let a = lower(&capture(rsrc2(2, 0), [64, 1, 1]), true, None).ok().unwrap();
        let b = lower(&capture(rsrc2(3, 0), [64, 1, 1]), true, None).ok().unwrap();
        let c = lower(&capture(rsrc2(2, 0), [32, 2, 1]), true, None).ok().unwrap();
        // A program stored WITH a trap handler (TRAP_PRESENT and an exception enable in its word): its whole word is its header.
        let trap = rdna::translate::RSRC2_TRAP_PRESENT;
        let d = lower(&capture(rsrc2(2, 0) | trap | (1 << 24), [16, 1, 1]), true, None).ok().unwrap();
        for l in [&a, &b, &c, &d] {
            index.insert(&l.program, &l.resources).unwrap();
        }
        let id = ComputeId { cs: std::num::NonZeroU64::new(a.program.cs.code_hash).unwrap(), spec: contract::ComputeSpec { wave64: true } };
        // The lookup by id alone is ambiguous by name, as it was.
        assert_eq!(index.facts(&id).err(), Some(lookup::STORE_HEADER_AMBIGUOUS));
        let by = |rsrc, local| index.facts_by_header(&id, &DispatchHeader { rsrc2: rsrc, local }).map(|f| f.program_id);
        assert_eq!(by(rsrc2(2, 0), [64, 1, 1]), Ok(a.program.id()));
        assert_eq!(by(rsrc2(3, 0), [64, 1, 1]), Ok(b.program.id()));
        assert_eq!(by(rsrc2(2, 0), [32, 2, 1]), Ok(c.program.id()));
        // Rows sh-0231, sh-0232: the exception enables (EXCP_EN [30:24], EXCP_EN_MSB [14:13]) are no part of the header of a program with no
        // trap handler (the translation reads none of them), so a dispatch that differs only in them finds the stored program, and the
        // stored word equal to the dispatch's own still comes first.
        for excp in [1u32 << 24, 0x7F << 24, 3 << 13, (0x7F << 24) | (3 << 13)] {
            assert_eq!(by(rsrc2(2, 0) | excp, [64, 1, 1]), Ok(a.program.id()), "{excp:#x}");
            assert_eq!(by(rsrc2(3, 0) | excp, [64, 1, 1]), Ok(b.program.id()), "{excp:#x}");
        }
        // With a trap handler in either word the whole word is compared: a differing exception enable, or the trap bit alone, is unmatched.
        assert_eq!(by(rsrc2(2, 0) | trap, [64, 1, 1]).err(), Some(lookup::STORE_HEADER_UNMATCHED));
        assert_eq!(by(rsrc2(2, 0) | trap | (1 << 24), [16, 1, 1]), Ok(d.program.id()));
        assert_eq!(by(rsrc2(2, 0) | trap | (2 << 24), [16, 1, 1]).err(), Some(lookup::STORE_HEADER_UNMATCHED));
        assert_eq!(by(rsrc2(2, 0) | (1 << 24), [16, 1, 1]).err(), Some(lookup::STORE_HEADER_UNMATCHED));
        // A header no stored program has is named, never the nearest; an id that is not stored is a miss.
        assert_eq!(by(rsrc2(4, 0), [64, 1, 1]).err(), Some(lookup::STORE_HEADER_UNMATCHED));
        let miss = ComputeId { cs: std::num::NonZeroU64::new(1).unwrap(), spec: contract::ComputeSpec { wave64: true } };
        assert_eq!(index.facts_by_header(&miss, &DispatchHeader { rsrc2: 0, local: [1, 1, 1] }).err(), Some(lookup::STORE_MISS));
        // The header is read from the dispatch's own registers; a partial group is named.
        let mut regs = Regs::new();
        regs.set(Space::Sh, crate::gpu::native_frame::compute::REG_NUM_THREAD_X, 64);
        regs.set(Space::Sh, crate::gpu::native_frame::compute::REG_NUM_THREAD_X + 1, 1);
        regs.set(Space::Sh, crate::gpu::native_frame::compute::REG_NUM_THREAD_X + 2, 1);
        regs.set(Space::Sh, crate::gpu::native_frame::compute::REG_RSRC2, rsrc2(3, 0));
        assert_eq!(DispatchHeader::read(&regs), Ok(DispatchHeader { rsrc2: rsrc2(3, 0), local: [64, 1, 1] }));
        regs.set(Space::Sh, crate::gpu::native_frame::compute::REG_NUM_THREAD_X, 0x1_0040);
        assert_eq!(DispatchHeader::read(&regs), Err(crate::gpu::native_frame::compute::refusal::PARTIAL_GROUP));
    }

    #[test]
    fn the_census_counts_by_name() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut census = Census::default();
        census.note(&lower(&capture(rsrc2(2, 0), [64, 1, 1]), true, None));
        census.note(&lower(&capture(rsrc2(17, 0), [64, 1, 1]), true, None));
        census.note(&lower(&capture(rsrc2(17, 0), [64, 1, 1]), true, None));
        assert_eq!((census.items, census.lowered, census.refused.get(refusal::USER_SGPR_OVER_16)), (3, 1, Some(&2)));
        assert!(census.rows("t")[0].contains("items=3 lowered=1"));
        // The count row of the padded groups is there, 0 where none is padded.
        assert!(census.rows("t").last().unwrap().ends_with("count name=group_padded_lanes programs=0 lanes=0"), "{:?}", census.rows("t"));
    }

    /// `v_readfirstlane_b32 s8, v1; s_endpgm` (a ballot in every wave size), or `v_mov_b32 v2, 1.0; s_endpgm` (no subgroup operation).
    fn group_capture(local: [u32; 3], subgroup_op: bool) -> ComputeCapture {
        use crate::gpu::lane_probe::asm;
        let code = if subgroup_op { [asm::vop1("v_readfirstlane_b32", 8, asm::v(1)), vec![END]].concat() } else { [asm::vop1("v_mov_b32", 2, asm::k(0)), vec![END]].concat() };
        ComputeCapture::new(header(&regs(rsrc2(2, 0), local)), &code, 0x12).unwrap()
    }

    /// The local size the module declares (OpExecutionMode LocalSize).
    fn module_local_size(spirv: &[u32]) -> Vec<u32> {
        let mut i = 5;
        while i < spirv.len() {
            let (wc, opcode) = ((spirv[i] >> 16) as usize, spirv[i] & 0xFFFF);
            if opcode == 16 && spirv[i + 2] == 17 {
                return spirv[i + 3..i + wc].to_vec();
            }
            i += wc.max(1);
        }
        panic!("no LocalSize")
    }

    /// A group that is not a whole number of 32-lane subgroups, whose program uses a subgroup operation, is lowered padded: the spec says so
    /// (`Spec::lane_pad`, so a stored program is lowered the same way), the module's local size is the thread count rounded up to 32, the
    /// pipeline is made with full subgroups, the census counts the lanes. A whole group, and a partial one with no subgroup operation, are as
    /// they were (no flag, no padded lane).
    #[test]
    fn a_partial_group_with_a_subgroup_operation_is_lowered_padded_and_the_others_are_not() {
        let mut census = Census::default();
        for (local, wave64, padded) in [([20u32, 1, 1], false, 12u32), ([48, 1, 1], true, 16), ([5, 3, 2], false, 2), ([100, 1, 1], true, 28), ([1, 2, 1], false, 30)] {
            let lowered = lower(&group_capture(local, true), wave64, None).ok().unwrap_or_else(|| panic!("{local:?} wave64 {wave64}"));
            let threads: u32 = local.iter().product();
            assert_eq!(lowered.group_padded_lanes, padded, "{local:?}");
            assert_eq!(module_local_size(&lowered.spirv), vec![threads + padded, 1, 1], "{local:?}");
            assert!(lowered.warnings.is_empty(), "{local:?}: {:?}", lowered.warnings);
            let spec = lowered.program.cs.key_spec().unwrap();
            assert!(spec.lane_pad && spec.lane_identity, "{local:?}");
            assert!(super::super::computevk::whole_subgroups(&lowered.program), "{local:?}");
            // The stored record read back is lowered the same way (`load_programs`): the flag is in its spec words.
            let again = lower_with(&group_capture(local, true), spec.wave64, Some(&spec.resources), spec.bindless, spec.addresses, true).ok().unwrap();
            assert_eq!(again.program, lowered.program, "{local:?}");
            census.note(&Ok(lowered));
        }
        assert_eq!((census.group_padded_programs, census.group_padded_lanes), (5, 12 + 16 + 2 + 28 + 30));
        assert!(census.rows("t").last().unwrap().ends_with("count name=group_padded_lanes programs=5 lanes=88"));
        // Must change nothing: whole groups (3D too), and partial groups with no subgroup operation.
        for (local, wave64) in [([32u32, 1, 1], false), ([64, 1, 1], true), ([96, 1, 1], false), ([96, 1, 1], true), ([8, 4, 3], false)] {
            let lowered = lower(&group_capture(local, true), wave64, None).ok().unwrap();
            let spec = lowered.program.cs.key_spec().unwrap();
            assert!(!spec.lane_pad && lowered.group_padded_lanes == 0, "{local:?}");
            assert_eq!(module_local_size(&lowered.spirv), vec![local.iter().product::<u32>(), 1, 1]);
            assert!(super::super::computevk::whole_subgroups(&lowered.program));
        }
        for (local, wave64) in [([20u32, 1, 1], false), ([48, 1, 1], true), ([1, 1, 1], false)] {
            let lowered = lower(&group_capture(local, false), wave64, None).ok().unwrap();
            let spec = lowered.program.cs.key_spec().unwrap();
            assert!(!spec.lane_pad && lowered.group_padded_lanes == 0, "{local:?}");
            assert_eq!(module_local_size(&lowered.spirv), vec![local[0], local[1], local[2]]);
            assert!(!super::super::computevk::whole_subgroups(&lowered.program), "{local:?}");
        }
    }

    /// A made-up device report: 32-lane full subgroups offered or not (`Ctx::compute_full32`). A padded program needs them, as a whole-subgroup
    /// program does; a device without them refuses it by the one name (`lane_identity_device`); a partial program with no subgroup operation
    /// does not need them and runs on either.
    #[test]
    fn a_padded_program_needs_the_devices_full_subgroups_and_a_device_without_them_refuses_it_by_name() {
        use super::super::computevk::full_subgroups;
        let padded = lower(&group_capture([20, 1, 1], true), false, None).ok().unwrap().program;
        let whole = lower(&group_capture([64, 1, 1], true), true, None).ok().unwrap().program;
        let plain = lower(&group_capture([20, 1, 1], false), false, None).ok().unwrap().program;
        for program in [&padded, &whole] {
            assert_eq!(full_subgroups(program, true), Ok(true));
            assert_eq!(full_subgroups(program, false).err().map(|r| r.name), Some(super::super::computevk::refusal::LANE_IDENTITY_DEVICE.to_string()));
        }
        assert_eq!(full_subgroups(&plain, true), Ok(false));
        assert_eq!(full_subgroups(&plain, false), Ok(false));
    }

    #[test]
    fn the_store_names_no_old_core_function() {
        // The lowering uses the translator path and the store's own recipe and layout; none of the old
        // core's pipeline, pcache, precompile or tune machinery.
        let code: String = include_str!("compute.rs").split("#[cfg(test)]").next().unwrap()
            .lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n");
        for needle in ["exec::", "precompile", "pcache", "gfx_key", "apply_modes", "tune::", "cs_spec(", "cp::"] {
            assert!(!code.contains(needle), "compute.rs uses {needle}");
        }
    }

    // ---------------------------------------------------------------------------------------
    // Real programs of the title frame (saved frame 3, lane F2): the words the game's shader objects hold
    // ---------------------------------------------------------------------------------------

    /// A 4-word kernel: a buffer store. Header registers as the save's object has them (RSRC2 0x8, 1x1x1).
    const STORE_CODE: [u32; 4] = [0x7e000280, 0xe0700000, 0x80000000, 0xbf810000];
    /// A 27-word kernel with a backward branch (a loop), two buffers. RSRC2 0x4, 1x1x1.
    const LOOP_CODE: [u32; 27] = [0xbfa00001, 0xf4041a80, 0xfa000008, 0xbe880381, 0xbf8cc07f, 0xf4080035, 0xfa000070, 0xf4080135,
        0xfa000090, 0x7e000208, 0x816bc108, 0x81088108, 0x936a836b, 0x7e04026b, 0x7e02026a, 0xbf0bc008, 0xbf8cc07f, 0xe0002000,
        0x80010202, 0xe0002000, 0x80000101, 0xbf8c3f70, 0x4a020302, 0xe0102000, 0x80010100, 0xbf85ffef, 0xbf810000];
    /// A 9-word kernel of the eboot (no shader object next to it). RSRC2 0x90, 64x1x1.
    const EBOOT_CODE: [u32; 9] = [0xd7460004, 0x04010c08, 0x7e000204, 0x7e020205, 0x7e040206, 0x7e060207, 0xe01c2000, 0x80000004, 0xbf810000];

    fn buffer(format: u8, dst_sel: u16) -> ResSpec {
        ResSpec::Buffer { format, dst_sel }
    }

    /// The header of a program of the save: the registers its object holds, as the old store's compute header has them.
    fn object_header(rsrc2: u32, local: [u32; 3]) -> Vec<u8> {
        header(&[(REG_PGM_LO, 0), (REG_PGM_LO + 1, 0), (0x22a, 0x2800_00a0), (0x212, 0x402c_0000), (REG_RSRC2, rsrc2), (0x228, 0),
            (REG_NUM_THREAD_X, local[0]), (REG_NUM_THREAD_X + 1, local[1]), (REG_NUM_THREAD_X + 2, local[2])])
    }

    fn loop_capture() -> ComputeCapture {
        ComputeCapture::new(object_header(0x4, [1, 1, 1]), &LOOP_CODE, 0x1).unwrap()
    }

    #[test]
    fn a_loop_free_program_has_no_watchdog_and_one_written_buffer() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let cap = ComputeCapture::new(object_header(0x8, [1, 1, 1]), &STORE_CODE, 0x1).unwrap();
        let lowered = lower(&cap, true, Some(&[buffer(0, 0)])).ok().unwrap();
        assert_eq!(lowered.program.watchdog, None);
        assert_eq!(lowered.resources.len(), 1);
        assert_eq!((lowered.resources[0].kind, lowered.resources[0].writes), (contract::BindKind::Buffer, true));
        // The uniform SGPR block and the one buffer, both compute-stage bindings.
        assert_eq!(lowered.program.bindings.len(), 2);
        assert_eq!(lowered.program.recipe_bindings(), lowered.program.bindings);
        // No resource facts given: a formatted-or-not buffer cannot be told from registration alone.
        assert_eq!(name(lower(&cap, true, None)), "");
    }

    /// A default build translates the loop as the game wrote it: no watchdog slot anywhere in the record.
    #[test]
    #[cfg(not(feature = "loop-watchdog"))]
    fn a_program_with_a_loop_has_no_watchdog_in_a_default_build() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let lowered = lower(&loop_capture(), true, Some(&[buffer(20, 4), buffer(20, 4)])).ok().unwrap();
        let program = &lowered.program;
        assert_eq!(program.watchdog, None);
        // The SGPR block and the two buffers, all of them the recipe's.
        assert_eq!(program.bindings.len(), 3);
        assert_eq!(program.recipe_bindings(), program.bindings);
        let spec = program.cs.key_spec().unwrap();
        recipe::validate(&lowered.recipe, &spec, &program.cs, &program.bindings).unwrap();
        assert_eq!(ComputeProgram::decode(&program.encode().unwrap()).unwrap().watchdog, None);
    }

    #[test]
    #[cfg(feature = "loop-watchdog")]
    fn a_program_with_a_loop_carries_the_watchdog_slot_in_its_layout_and_not_in_its_recipe() {
        let lowered = lower(&loop_capture(), true, Some(&[buffer(20, 4), buffer(20, 4)])).ok().unwrap();
        let program = &lowered.program;
        let slot = program.watchdog.expect("a backward branch gives the translation its watchdog");
        let storage = ash::vk::DescriptorType::STORAGE_BUFFER.as_raw() as u32;
        assert!(program.bindings.iter().any(|b| b.slot == slot && b.kind == storage && b.count == 1));
        let recipe_bindings = program.recipe_bindings();
        assert_eq!(recipe_bindings.len() + 1, program.bindings.len());
        assert!(recipe_bindings.iter().all(|b| b.slot != slot));
        let spec = program.cs.key_spec().unwrap();
        recipe::validate(&lowered.recipe, &spec, &program.cs, &recipe_bindings).unwrap();
        // Checked against the whole layout, the recipe is not the program's recipe: the layout names a slot it does not use.
        assert!(recipe::validate(&lowered.recipe, &spec, &program.cs, &program.bindings).is_err());
        // The record keeps the slot through its file form, and a slot that is no storage buffer is refused.
        let bytes = program.encode().unwrap();
        assert_eq!(ComputeProgram::decode(&bytes).unwrap().watchdog, Some(slot));
        let mut wrong = program.clone();
        wrong.watchdog = Some(slot + 100);
        assert!(wrong.encode().is_err());
        assert_ne!(wrong.id(), program.id());
        // The same record is made twice (the loader lowers it again as its check).
        let again = lower(&loop_capture(), true, Some(&[buffer(20, 4), buffer(20, 4)])).ok().unwrap();
        assert_eq!(again.program, lowered.program);
        assert_eq!(again.spirv, lowered.spirv);
    }

    #[test]
    fn the_resource_facts_are_part_of_the_program_and_two_of_them_make_the_lookup_ambiguous() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let a = lower(&loop_capture(), true, Some(&[buffer(20, 4), buffer(20, 4)])).ok().unwrap();
        let b = lower(&loop_capture(), true, Some(&[buffer(20, 4), buffer(21, 4)])).ok().unwrap();
        assert_eq!(a.program.cs.code_hash, b.program.cs.code_hash);
        assert_ne!(a.program.id(), b.program.id());
        let mut index = ComputeIndex::new();
        index.insert(&a.program, &a.resources).unwrap();
        let id = ComputeId { cs: std::num::NonZeroU64::new(a.program.cs.code_hash).unwrap(), spec: contract::ComputeSpec { wave64: true } };
        assert_eq!(index.facts(&id).unwrap().resources, vec![buffer(20, 4), buffer(20, 4)]);
        index.insert(&b.program, &b.resources).unwrap();
        // The same header, other resource facts: never the first of them by chance.
        assert_eq!(index.facts(&id).err(), Some(lookup::STORE_SPEC_AMBIGUOUS));
    }

    #[test]
    fn the_dispatchs_own_resource_specs_choose_among_the_programs_of_one_id() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let a = lower(&loop_capture(), true, Some(&[buffer(20, 4), buffer(20, 4)])).ok().unwrap();
        let b = lower(&loop_capture(), true, Some(&[buffer(21, 4), buffer(20, 4)])).ok().unwrap();
        let mut index = ComputeIndex::new();
        index.insert(&a.program, &a.resources).unwrap();
        index.insert(&b.program, &b.resources).unwrap();
        let id = ComputeId { cs: std::num::NonZeroU64::new(a.program.cs.code_hash).unwrap(), spec: contract::ComputeSpec { wave64: true } };
        let spec = |r: &Lowered, i: usize| r.program.cs.key_spec().unwrap().resources[i];
        // `facts` alone still cannot choose.
        assert_eq!(index.facts(&id).err(), Some(lookup::STORE_SPEC_AMBIGUOUS));
        assert_eq!(lookup::STORE_SPEC_AMBIGUOUS, consumer::STORE_SPEC_AMBIGUOUS);
        assert_eq!(lookup::STORE_SPEC_UNMATCHED, consumer::STORE_SPEC_UNMATCHED);
        let (sa, sb) = (spec(&a, 0), spec(&b, 0));
        assert_ne!(sa, sb);
        assert_eq!(index.facts_for(&id, &[Some(sa), Some(spec(&a, 1))], false).unwrap().program_id, a.program.id());
        assert_eq!(index.facts_for(&id, &[Some(sb), None], false).unwrap().program_id, b.program.id());
        // A spec that is no candidate's: unmatched. No spec given for the differing resource: still ambiguous.
        assert_eq!(index.facts_for(&id, &[Some(buffer(11, 4)), None], false).err(), Some(lookup::STORE_SPEC_UNMATCHED));
        assert_eq!(index.facts_for(&id, &[None, None], false).err(), Some(lookup::STORE_SPEC_AMBIGUOUS));
        // A dispatch of another resource count matches none.
        assert_eq!(index.facts_for(&id, &[Some(sa)], false).err(), Some(lookup::STORE_SPEC_UNMATCHED));
        // Without an object the program is not ready; the choice is the same through both traits.
        assert_eq!(index.compute_for(&id, &[Some(sa), None], false).err(), Some(lookup::STORE_NOT_READY));
        assert_eq!(index.compute_for(&id, &[Some(buffer(11, 4)), None], false).err(), Some(lookup::STORE_SPEC_UNMATCHED));
        assert_eq!(index.slots_for(&id, &[Some(buffer(11, 4)), None], false).err(), Some(lookup::STORE_SPEC_UNMATCHED));
    }

    #[test]
    fn one_program_under_two_record_ids_is_one_answer_and_other_resource_facts_are_not() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // The same code and facts recorded under two raw headers (the pointer-like header word differs): two ids.
        let with_word = |word: u32| header(&[(REG_PGM_LO, 0), (REG_PGM_LO + 1, 0), (0x22a, word), (0x212, 0x402c_0000), (REG_RSRC2, 0x4), (0x228, 0),
            (REG_NUM_THREAD_X, 1), (REG_NUM_THREAD_X + 1, 1), (REG_NUM_THREAD_X + 2, 1)]);
        let a = ComputeCapture::new(with_word(0x2800_00a0), &LOOP_CODE, 0x1).unwrap();
        let b = ComputeCapture::new(with_word(0xfc17_f7ff), &LOOP_CODE, 0x1).unwrap();
        let facts = [buffer(20, 4), buffer(20, 4)];
        let (a, b) = (lower(&a, true, Some(&facts)).ok().unwrap(), lower(&b, true, Some(&facts)).ok().unwrap());
        assert_ne!(a.program.id(), b.program.id());
        let mut index = ComputeIndex::new();
        index.insert(&a.program, &a.resources).unwrap();
        index.insert(&b.program, &b.resources).unwrap();
        let id = ComputeId { cs: std::num::NonZeroU64::new(a.program.cs.code_hash).unwrap(), spec: contract::ComputeSpec { wave64: true } };
        assert_eq!(index.facts(&id).unwrap().program_id, a.program.id());
        // A third record of other resource facts makes the lookup ambiguous again, whatever the order.
        let other = lower(&loop_capture(), true, Some(&[buffer(20, 4), buffer(21, 4)])).ok().unwrap();
        index.insert(&other.program, &other.resources).unwrap();
        assert_eq!(index.facts(&id).err(), Some(lookup::STORE_SPEC_AMBIGUOUS));
    }

    /// The header of the store's program 2776764af68d6ac0 as its two records hold it (both records have the same header).
    const MODIFIER_PAIR_HEADER: &str = "30010000f0000000000000000e0000000000000000000000300000000a000c020000000000000d020000000000002a020000c00000282a0200005b2e3894\
        1202000041002c4013020000900000002802000000000000070200004000000008020000010000000902000001000000";

    fn modifier_pair_header() -> Vec<u8> {
        (0..MODIFIER_PAIR_HEADER.len()).step_by(2).map(|i| u8::from_str_radix(&MODIFIER_PAIR_HEADER[i..i + 2], 16).unwrap()).collect()
    }

    fn install_replay_object(index: &mut ComputeIndex, lowered: &Lowered) {
        let id = lowered.program.id();
        index.set_recipe(id, &lowered.recipe).unwrap();
        index.set_object(id, ComputeObject {
            shader: ash::vk::ShaderEXT::null(), set_layout: ash::vk::DescriptorSetLayout::null(),
            pipeline_layout: ash::vk::PipelineLayout::null(), push: true, sgpr_pc: false,
            bindless: false, addresses: false, lod_stats: false, local_size: lowered.program.regs().unwrap().num_thread,
        });
    }

    #[test]
    fn one_program_under_two_dispatch_modifiers_is_one_program() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // The game's object of this program was recorded with DISPATCH_MODIFIER 0x1 and with 0x21 (USE_THREAD_DIMENSIONS, bit 5): two
        // record ids, the same header, code and SPIR-V. The wave size (CS_W32_EN, bit 15) is the same in both.
        let (a, b) = (ComputeCapture::new(modifier_pair_header(), &EBOOT_CODE, 0x1).unwrap(), ComputeCapture::new(modifier_pair_header(), &EBOOT_CODE, 0x21).unwrap());
        assert_eq!(a.code_hash, 0x2776764af68d6ac0);
        assert_ne!(a.id(), b.id());
        let facts = [buffer(75, 4012)];
        let (a, b) = (lower(&a, true, Some(&facts)).ok().unwrap(), lower(&b, true, Some(&facts)).ok().unwrap());
        assert_ne!(a.program.id(), b.program.id());
        assert_eq!(a.program.cs.spirv_hash, b.program.cs.spirv_hash);
        let mut index = ComputeIndex::new();
        index.insert(&a.program, &a.resources).unwrap();
        index.insert(&b.program, &b.resources).unwrap();
        let id = ComputeId { cs: std::num::NonZeroU64::new(a.program.cs.code_hash).unwrap(), spec: contract::ComputeSpec { wave64: true } };
        assert_eq!(index.by_id.get(&id).map(|v| v.len()), Some(2));
        // The lookup by id, the lookup by the dispatch's resource specs and the lookup by the dispatch's header each answer one program
        // (the first record in insertion order, as for every program under several record ids).
        assert_eq!(index.facts(&id).unwrap().program_id, a.program.id());
        let spec = a.program.cs.key_spec().unwrap().resources[0];
        assert_eq!(index.facts_for(&id, &[Some(spec)], false).unwrap().program_id, a.program.id());
        assert_eq!(index.facts_for(&id, &[None], false).unwrap().program_id, a.program.id());
        let header = DispatchHeader { rsrc2: a.program.regs().unwrap().rsrc2, local: [64, 1, 1] };
        assert_eq!(index.facts_by_header(&id, &header).unwrap().program_id, a.program.id());
        let rsrc1 = a.program.regs().unwrap().rsrc1;
        assert_eq!(index.facts_for_dispatch(&id, &header, rsrc1, None).unwrap().program_id, a.program.id());
        // Both records keep their own modifier as a field.
        let mods: Vec<u32> = index.by_id[&id].iter().map(|f| f.modifier).collect();
        assert_eq!(mods, vec![0x1, 0x21]);
        assert!(index.replay_keys().is_empty(), "no installed object");
        install_replay_object(&mut index, &a);
        install_replay_object(&mut index, &b);
        assert_eq!(index.replay_keys(), [ReplayKey::ReadOnlyModule { hash: id.cs.get(), bytes: 4 * EBOOT_CODE.len() }]);
        let mut wrong = b.program.clone();
        wrong.modifier |= 1 << 15;
        assert_eq!(wrong.module_bytes(true), 0);
        wrong.modifier = b.program.modifier;
        wrong.cs.header[4..8].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(wrong.module_bytes(true), 0);
        let other = ComputeId { cs: id.cs, spec: contract::ComputeSpec { wave64: false } };
        index.by_id.insert(other, index.by_id[&id].clone());
        assert!(index.replay_keys().is_empty(), "two waves");
    }

    #[test]
    fn two_dispatch_modifiers_with_another_resource_fact_stay_ambiguous() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // Must change nothing: the modifier is not the only difference, so the lookup still refuses by name.
        let facts = [buffer(75, 4012)];
        let a = lower(&ComputeCapture::new(modifier_pair_header(), &EBOOT_CODE, 0x1).unwrap(), true, Some(&facts)).ok().unwrap();
        let b = lower(&ComputeCapture::new(modifier_pair_header(), &EBOOT_CODE, 0x21).unwrap(), true, Some(&facts)).ok().unwrap();
        let id = ComputeId { cs: std::num::NonZeroU64::new(a.program.cs.code_hash).unwrap(), spec: contract::ComputeSpec { wave64: true } };
        let mut other = a.resources.clone();
        other[0].writes = !other[0].writes;
        let mut index = ComputeIndex::new();
        index.insert(&a.program, &a.resources).unwrap();
        index.insert(&b.program, &other).unwrap();
        assert_eq!(index.facts(&id).err(), Some(lookup::STORE_SPEC_AMBIGUOUS));
        install_replay_object(&mut index, &a);
        install_replay_object(&mut index, &b);
        assert!(index.replay_keys().is_empty(), "conflicting resource facts");
        // The same pair with equal resource facts is one program.
        let mut index = ComputeIndex::new();
        index.insert(&a.program, &a.resources).unwrap();
        index.insert(&b.program, &b.resources).unwrap();
        assert!(index.facts(&id).is_ok());
    }

    #[test]
    fn j1_prepared_forms_require_exact_code_and_resolve_only_a_unique_configuration() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let capture = ComputeCapture::new(modifier_pair_header(), &EBOOT_CODE, 1).unwrap();
        let a = lower(&capture, true, Some(&[buffer(75, 4012)])).unwrap();
        let config = ReplayDispatch { wave64: true, rsrc1: 0x402c_0041, rsrc2: 0x90, local: [64, 1, 1], needs_partial_tail: false };
        let hash = capture.code_hash;
        let mut index = ComputeIndex::new();
        index.insert(&a.program, &a.resources).unwrap();
        assert!(!index.replay_forms().holds(hash, &EBOOT_CODE, true, config));
        install_replay_object(&mut index, &a);
        let forms = index.replay_forms();
        assert!(forms.holds(hash, &EBOOT_CODE, true, config));
        assert!(!forms.holds(hash, &EBOOT_CODE, false, config));
        assert!(!forms.holds(hash, &EBOOT_CODE[..8], true, config));
        let mut different_words = EBOOT_CODE;
        different_words[2] ^= 1;
        assert!(!forms.holds(hash, &different_words, true, config), "even under the same bucket hash");
        assert!(!forms.holds(hash, &EBOOT_CODE, true, ReplayDispatch { rsrc1: config.rsrc1 ^ (1 << 12), ..config }));
        assert!(!forms.holds(hash, &EBOOT_CODE, true, ReplayDispatch { rsrc2: 0, ..config }));
        assert!(!forms.holds(hash, &EBOOT_CODE, true, ReplayDispatch { local: [32, 1, 1], ..config }));
        assert!(!forms.holds(hash, &EBOOT_CODE, true, ReplayDispatch { wave64: false, ..config }));

        let wave32 = lower(&capture, false, Some(&[buffer(75, 4012)])).unwrap();
        let mut wave32 = wave32;
        wave32.program.modifier |= 1 << 15;
        index.insert(&wave32.program, &wave32.resources).unwrap();
        install_replay_object(&mut index, &wave32);
        let forms = index.replay_forms();
        assert!(forms.holds(hash, &EBOOT_CODE, true, config));
        assert!(forms.holds(hash, &EBOOT_CODE, true, ReplayDispatch { wave64: false, ..config }));

        let mut conflict = lower(&ComputeCapture::new(modifier_pair_header(), &EBOOT_CODE, 0x21).unwrap(),
            true, Some(&[buffer(75, 4012)])).unwrap();
        conflict.resources[0].writes = !conflict.resources[0].writes;
        index.insert(&conflict.program, &conflict.resources).unwrap();
        install_replay_object(&mut index, &conflict);
        assert!(!index.replay_forms().holds(hash, &EBOOT_CODE, true, config), "packet modifier alone cannot distinguish translations");
    }

    #[test]
    fn csx_installed_is_the_store_hash_with_object_and_slots() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let capture = ComputeCapture::new(modifier_pair_header(), &EBOOT_CODE, 1).unwrap();
        let a = lower(&capture, true, Some(&[buffer(75, 4012)])).unwrap();
        let hash = capture.code_hash;
        assert_eq!(hash, 0x2776764af68d6ac0);
        let mut index = ComputeIndex::new();
        index.insert(&a.program, &a.resources).unwrap();
        assert!(!index.replay_forms().installed(hash), "a stored program with no installed object is not runnable");
        install_replay_object(&mut index, &a);
        let forms = index.replay_forms();
        assert!(forms.installed(hash));
        assert!(!forms.installed(hash ^ 1), "another hash is not held");
        assert!(!forms.installed(0));
        assert!(!ReplayForms::default().installed(hash), "no store, nothing held");
        // The other wave is the same content hash: held under either wave.
        let wave32 = {
            let mut w = lower(&capture, false, Some(&[buffer(75, 4012)])).unwrap();
            w.program.modifier |= 1 << 15;
            w
        };
        let mut only32 = ComputeIndex::new();
        only32.insert(&wave32.program, &wave32.resources).unwrap();
        install_replay_object(&mut only32, &wave32);
        assert!(only32.replay_forms().installed(hash), "either wave holds the hash");
    }

    #[test]
    fn csx_installed_does_not_need_the_replay_words() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // A form whose header gives no module extent carries no replay words, so the checked `holds` does not offer it; the store still
        // holds the program by its content hash, and the dispatch lookup (by id) finds it.
        let capture = ComputeCapture::new(modifier_pair_header(), &EBOOT_CODE, 1).unwrap();
        let mut lowered = lower(&capture, true, Some(&[buffer(75, 4012)])).unwrap();
        lowered.program.cs.header[4..8].copy_from_slice(&4u32.to_le_bytes());
        assert_eq!(lowered.program.module_bytes(true), 0);
        let mut index = ComputeIndex::new();
        index.insert(&lowered.program, &lowered.resources).unwrap();
        install_replay_object(&mut index, &lowered);
        let forms = index.replay_forms();
        let config = ReplayDispatch { wave64: true, rsrc1: 0x402c_0041, rsrc2: 0x90, local: [64, 1, 1], needs_partial_tail: false };
        assert!(!forms.holds(capture.code_hash, &EBOOT_CODE, true, config), "no replay words: the checked form is not offered");
        assert!(forms.installed(capture.code_hash), "the hash is still the store's key");
    }

    #[test]
    fn j1_recorded_metadata_dispatch_registers_and_proves_the_full_fill_extent() {
        use crate::gpu::native_frame::{compute, fillproof, savefmt, trace};
        use crate::gpu::native_frame::compute::{AgcRegistry, GuestRange, Lookup, ProgramRegistry};
        use crate::gpu::native_frame::file_host::{Save, testsave::{Deflate, TestFrame, display, temp_dir, write}};
        use crate::gpu::native_frame::lr::hdrless::{self, Feed, refusal};
        use crate::hle::libs::agc_cmd::op;

        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let code = 0x8_0271_be00;
        let base = code & !0xffff;
        let user = [0xea76_8000, 0x10_0010, 0x1400, 0x4_bfac, 0, 0, 0, 0];
        let initiator = 0x61;
        let dims = [0x1400, 1, 1];
        let pkt = |opcode: u32, payload: &[u32]| {
            let mut words = vec![0xc000_0000 | ((payload.len() as u32 - 1) << 16) | (opcode << 8)];
            words.extend_from_slice(payload);
            words
        };
        let commands = [
            pkt(op::SET_SH_REG, &[REG_PGM_LO, (code >> 8) as u32, (code >> 40) as u32]),
            pkt(op::SET_SH_REG, &[REG_RSRC1, 0x402c_0041, 0x90]),
            pkt(op::SET_SH_REG, &[REG_NUM_THREAD_X, 64, 1, 1]),
            pkt(op::SET_SH_REG, &[&[compute::REG_USER_DATA], user.as_slice()].concat()),
            pkt(op::DISPATCH_DIRECT, &[dims[0], dims[1], dims[2], initiator]),
        ].concat();
        let mut block = vec![0; (code - base) as usize];
        block.extend(EBOOT_CODE.iter().flat_map(|word| word.to_le_bytes()));
        let trace = trace::SharedBuf::default();
        let writer = trace::TraceWriter::with_writer(Box::new(trace.clone())).unwrap();
        writer.set_active(true);
        writer.record(crate::gpu::GFX, trace::KIND_SUBMISSION_START, 1, &[]);
        writer.record(crate::gpu::GFX, trace::KIND_SUBMISSION_BUFFER, base + 0x1_0000, &commands);
        writer.set_active(false);
        let dir = temp_dir("j1-fill");
        write(&dir, "j1-fill", &[TestFrame { flip: 1, display: display(), trace: trace.0.lock().clone(), blocks: vec![(base, block)] }], Deflate::Zlib);
        let meta = dir.join("meta.txt");
        let original = std::fs::read_to_string(&meta).unwrap();
        // An unrelated CPU write can coexist with the executable's original code.
        std::fs::write(&meta, format!("{original}frame.0.cpuw=cpuw-0.pages pages=1 failed_takes=0\n")).unwrap();
        savefmt::write_cpuw_pages(&dir, 0, &[base]).unwrap();
        let save = Arc::new(Save::open(&dir).unwrap());
        let executable = Arc::new(ReplayExecutable::for_test(code, &EBOOT_CODE));
        let mut index = ComputeIndex::new();
        for modifier in [1, 0x21] {
            let capture = ComputeCapture::new(modifier_pair_header(), &EBOOT_CODE, modifier).unwrap();
            let prepared = lower(&capture, true, Some(&[buffer(75, 4012)])).unwrap();
            index.insert(&prepared.program, &prepared.resources).unwrap();
            install_replay_object(&mut index, &prepared);
        }
        let mut feed = Feed::with_prepared(index.replay_forms());
        let read = |exe| hdrless::pre_pass_with_executable(&save, 0, exe).unwrap();
        let wrong = Arc::new(ReplayExecutable::for_test(code + 0x100, &EBOOT_CODE));
        for no_evidence in [read(None), read(Some(wrong))] {
            assert_eq!(feed.feed(&no_evidence).unwrap().refused[refusal::NOT_IN_STORE], [(code, 1)]);
            assert_eq!(AgcRegistry.lookup(code), Lookup::Absent);
        }
        let frame = read(Some(executable.clone()));
        assert_eq!(feed.feed(&frame).unwrap().registered, 1);
        assert_eq!(feed.feed(&frame).unwrap().kept, 1);
        assert!(matches!(AgcRegistry.lookup(code), Lookup::Registered { size: 36, .. }));

        let shape = fillproof::prove(&rdna::decode_native_program(&EBOOT_CODE).unwrap(), 8).unwrap();
        let local = [64, 1, 1];
        let launch = compute::direct_launch(dims, [0; 3], initiator, local, [65535; 3]).unwrap();
        let fill = fillproof::dispatch_fill(&shape, &user, 0x90, launch.count, local, launch.whole_threads).unwrap();
        assert_eq!(fill.range, GuestRange { base: 0x10ea_768000, len: 0x14000 });
        assert_eq!(fill.word, 0);

        savefmt::write_cpuw_pages(&dir, 0, &[code & !4095]).unwrap();
        let lost = read(Some(executable));
        assert_eq!(feed.feed(&lost).unwrap_err().code, code);
    }

    #[test]
    fn records_that_differ_only_in_a_header_register_the_translation_never_reads_are_one_program_to_the_lookup() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let a = lower(&loop_capture(), true, Some(&[buffer(20, 4), buffer(20, 4)])).ok().unwrap();
        // The game's own header held another value of a user-data register: another record id, the same program.
        let mut other = a.program.clone();
        other.cs.header[0x1c] += 1;
        other.cs.header.extend_from_slice(&0x22a_u32.to_le_bytes());
        other.cs.header.extend_from_slice(&0xfe37_42e4_u32.to_le_bytes());
        assert_ne!(other.id(), a.program.id());
        let mut index = ComputeIndex::new();
        index.insert(&a.program, &a.resources).unwrap();
        index.insert(&other, &a.resources).unwrap();
        let id = ComputeId { cs: std::num::NonZeroU64::new(a.program.cs.code_hash).unwrap(), spec: contract::ComputeSpec { wave64: true } };
        assert_eq!(index.facts(&id).unwrap().program_id, a.program.id());
        // A third record whose resource facts differ makes the lookup ambiguous again: nothing is loosened.
        let b = lower(&loop_capture(), true, Some(&[buffer(20, 4), buffer(21, 4)])).ok().unwrap();
        index.insert(&b.program, &b.resources).unwrap();
        assert_eq!(index.facts(&id).err(), Some(lookup::STORE_SPEC_AMBIGUOUS));
    }

    #[test]
    fn a_program_without_a_shader_object_is_built_from_its_dispatch_registers_and_says_so() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let cap = ComputeCapture::from_dispatch_registers(&EBOOT_CODE, 0x402c_0000, 0x90, [64, 1, 1]).unwrap();
        assert!(cap.from_registers);
        assert_eq!(cap.modifier, 0);
        assert_eq!(cap.code_hash, hash_words(&EBOOT_CODE));
        let regs = ComputeRegs::read(&cap.header).unwrap();
        assert_eq!((regs.rsrc2, regs.num_thread), (0x90, [64, 1, 1]));
        // The same words under a header the game registered are another record.
        let with_header = ComputeCapture::new(object_header(0x90, [64, 1, 1]), &EBOOT_CODE, 0).unwrap();
        assert_ne!(cap.id(), with_header.id());
        assert_eq!(ComputeCapture::decode(&cap.encode()).unwrap(), cap);
        // A modifier cannot be had from registers: such a record does not read.
        assert!(ComputeCapture::decode(&ComputeCapture { modifier: 5, ..cap.clone() }.encode()).is_err());
        let lowered = lower(&cap, true, Some(&[buffer(75, 4012)])).ok().unwrap();
        assert!(lowered.program.from_registers);
        let program = ComputeProgram::decode(&lowered.program.encode().unwrap()).unwrap();
        assert_eq!(program, lowered.program);
        let mut index = ComputeIndex::new();
        index.insert(&program, &lowered.resources).unwrap();
        let id = ComputeId { cs: std::num::NonZeroU64::new(cap.code_hash).unwrap(), spec: contract::ComputeSpec { wave64: true } };
        assert!(index.facts(&id).unwrap().from_registers);
        // The walk accepts a program no header names only if its hash is listed here.
        assert_eq!(index.from_registers(), vec![cap.code_hash]);
        assert_eq!(index.replay_keys(), [ReplayKey::Registers(cap.code_hash)]);
        let mut with_header = ComputeIndex::new();
        let headed = lower(&with_header_capture(), true, Some(&[buffer(75, 4012)])).ok().unwrap();
        with_header.insert(&headed.program, &headed.resources).unwrap();
        assert!(with_header.from_registers().is_empty());
    }

    fn with_header_capture() -> ComputeCapture {
        ComputeCapture::new(object_header(0x90, [64, 1, 1]), &EBOOT_CODE, 0).unwrap()
    }

    #[test]
    fn a_shape_round_trips_through_its_file_and_names_its_resources() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let shape = ComputeShape { capture: loop_capture(), wave64: true, resources: vec![buffer(20, 4), buffer(20, 4)], addresses: false };
        assert_eq!(ComputeShape::decode(&shape.encode().unwrap()).unwrap(), shape);
        let other = ComputeShape { resources: vec![buffer(20, 4), buffer(21, 4)], ..shape.clone() };
        let wave32 = ComputeShape { wave64: false, ..shape.clone() };
        assert!(shape.id() != other.id() && shape.id() != wave32.id());
        let mut bytes = shape.encode().unwrap();
        let at = bytes.len() / 2;
        bytes[at] ^= 1;
        assert!(ComputeShape::decode(&bytes).is_err());
        let dir = std::env::temp_dir().join(format!("ds-compute-shapes-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        shape.write(&dir).unwrap();
        other.write(&dir).unwrap();
        shape.write(&dir).unwrap();
        let mut read = read_shapes(&dir).unwrap();
        read.sort_by_key(ComputeShape::id);
        let mut want = vec![shape.clone(), other];
        want.sort_by_key(ComputeShape::id);
        assert_eq!(read, want);
        assert_eq!(read_shapes(&dir.join("none")).unwrap(), Vec::new());
        // A lowered shape is the program the loader makes again from its record.
        let store = dir.join("store");
        let lowered = shape.lower().ok().unwrap();
        lowered.program.write(&store).unwrap();
        let (loaded, census) = load_programs(&store).unwrap();
        assert_eq!((loaded.len(), census.lowered), (1, 1));
        assert_eq!(loaded[0].program, lowered.program);
        assert_eq!(loaded[0].spirv, lowered.spirv);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A shape file written with the words of another version token (`s1`, a build before the current grammar): its spec words are never read
    /// with this grammar, the error is the named skip `spec_words_old_token`, and an input folder read with `read_shapes_counted` skips it
    /// by count and still reads the current shapes beside it; a torn file, a file whose words have no token and a file of a token-form
    /// spec that does not parse stay errors. Must change nothing: a folder of current shapes reads in full with no skip.
    #[test]
    fn a_shape_file_of_an_old_words_token_is_skipped_by_name_and_the_current_shapes_beside_it_read() {
        let shape = ComputeShape { capture: loop_capture(), wave64: true, resources: vec![buffer(20, 4), buffer(20, 4)], addresses: false };
        let current = shape.spec_text().unwrap();
        assert!(current.starts_with(&format!("{} ", tr::WORDS_TOKEN)));
        // The file of a shape whose words carry `token`, sealed as the writer seals it.
        let file_with = |words: &str| {
            let mut out = SHAPE_MAGIC.to_vec();
            put_bytes(&mut out, &shape.capture.encode());
            put_bytes(&mut out, words.as_bytes());
            seal(&mut out);
            out
        };
        assert_eq!(file_with(&current), shape.encode().unwrap());
        for token in ["s1", "s0", "s3", "s12"] {
            let error = ComputeShape::decode(&file_with(&current.replacen(tr::WORDS_TOKEN, token, 1))).unwrap_err();
            assert!(super::super::is_old_token(&error), "{token}: {error}");
            assert!(error.contains(token), "{error}");
        }
        // Not named old: no token at all, a token form with words that do not parse, a spec of this token that is not the native one.
        for words in [current.split_once(' ').unwrap().1.to_string(), "s1x c 2".to_string(), "s2 c 2".to_string(), String::new()] {
            let error = ComputeShape::decode(&file_with(&words)).unwrap_err();
            assert!(!super::super::is_old_token(&error), "{words:?}: {error}");
        }
        let dir = std::env::temp_dir().join(format!("ds-compute-shapes-old-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let other = ComputeShape { resources: vec![buffer(20, 4), buffer(21, 4)], ..shape.clone() };
        shape.write(&dir).unwrap();
        other.write(&dir).unwrap();
        // Current shapes only: read in full, nothing skipped.
        let (read, old) = read_shapes_counted(&dir).unwrap();
        assert_eq!((read.len(), old), (2, 0));
        // Two old-token files beside them: skipped by count, the current shapes still read, in file order.
        let old_dir = dir.join("compute");
        std::fs::write(old_dir.join("0000000000000001.a7cd"), file_with(&current.replacen(tr::WORDS_TOKEN, "s1", 1))).unwrap();
        std::fs::write(old_dir.join("ffffffffffffffff.a7cd"), file_with(&current.replacen(tr::WORDS_TOKEN, "s0", 1))).unwrap();
        let (read2, old2) = read_shapes_counted(&dir).unwrap();
        assert_eq!((read2.len(), old2), (2, 2));
        assert_eq!(read2, read);
        assert_eq!(read_shapes(&dir).unwrap(), read);
        // Only old shapes: an empty set and a count, not an error.
        std::fs::remove_file(old_dir.join(format!("{:016x}.a7cd", shape.id()))).unwrap();
        std::fs::remove_file(old_dir.join(format!("{:016x}.a7cd", other.id()))).unwrap();
        assert_eq!(read_shapes_counted(&dir).unwrap().1, 2);
        assert!(read_shapes_counted(&dir).unwrap().0.is_empty());
        // A torn file is still an error, never skipped.
        let mut torn = file_with(&current);
        torn.truncate(torn.len() / 2);
        std::fs::write(old_dir.join("7777777777777777.a7cd"), torn).unwrap();
        assert!(read_shapes_counted(&dir).unwrap_err().contains("7777777777777777"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn translation_seal_compute_object_lookup_keeps_the_exact_header_and_resources() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use ash::vk::Handle;
        let r0 = buffer(20, 4);
        let r1 = buffer(21, 4);
        let a = lower(&loop_capture(), true, Some(&[r0, r0])).ok().unwrap();
        let b = lower(&loop_capture(), true, Some(&[r1, r0])).ok().unwrap();
        let c = lower(&capture(rsrc2(2, 0), [32, 2, 1]), true, None).ok().unwrap();
        let d = lower(&capture(rsrc2(2, 0), [64, 1, 1]), true, None).ok().unwrap();
        let header = DispatchHeader { rsrc2: c.program.regs().unwrap().rsrc2, local: [32, 2, 1] };
        let specs = [Some(r1), Some(r0)];
        for (other, expected, form) in [
            (&a, &b, ComputeLookup::Specs(&specs, false)),
            (&d, &c, ComputeLookup::Header(&header)),
        ] {
            let shader = ash::vk::ShaderEXT::from_raw(7);
            let wrong = ash::vk::ShaderEXT::from_raw(8);
            let mut index = ComputeIndex::new();
            let code = std::num::NonZeroU64::new(expected.program.cs.code_hash).unwrap();
            let id = ComputeId { cs: code, spec: contract::ComputeSpec { wave64: true } };
            assert_eq!(other.program.cs.code_hash, code.get());
            for (program, object) in [(other, wrong), (expected, shader)] {
                index.insert(&program.program, &program.resources).unwrap();
                index.set_object(program.program.id(), ComputeObject {
                    shader: object, set_layout: ash::vk::DescriptorSetLayout::null(),
                    pipeline_layout: ash::vk::PipelineLayout::null(), push: true,
                    sgpr_pc: false, bindless: false, addresses: false, lod_stats: false,
                    local_size: program.program.regs().unwrap().num_thread,
                });
            }
            assert!(index.bound_facts(&id, ComputeLookup::Id, shader).is_none());
            assert!(index.bound_facts(&id, form, wrong).is_none());
            let selected = index.bound_facts(&id, form, shader).unwrap();
            assert_eq!(selected.program_id, expected.program.id());
            assert_eq!(selected.spec, expected.program.cs.spec);
            assert_eq!(selected.spirv_hash, expected.program.cs.spirv_hash);
        }
    }

    #[test]
    fn the_index_answers_the_dispatch_consumers_lookup_with_the_programs_object_and_bindings() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use crate::gpu::native_frame::compute::ComputeStore as Seam;
        let lowered = lower(&loop_capture(), true, Some(&[buffer(20, 4), buffer(20, 4)])).ok().unwrap();
        let mut index = ComputeIndex::new();
        index.insert(&lowered.program, &lowered.resources).unwrap();
        let id = ComputeId { cs: std::num::NonZeroU64::new(lowered.program.cs.code_hash).unwrap(), spec: contract::ComputeSpec { wave64: true } };
        let store: &dyn Seam = &index;
        assert_eq!(store.compute(&id).err(), Some(lookup::STORE_NOT_READY));
        let object = ComputeObject {
            shader: ash::vk::ShaderEXT::null(), set_layout: ash::vk::DescriptorSetLayout::null(),
            pipeline_layout: ash::vk::PipelineLayout::null(), push: true, sgpr_pc: false, bindless: false, addresses: false, lod_stats: false, local_size: [1, 1, 1],
        };
        index.set_object(lowered.program.id(), object);
        let store: &dyn Seam = &index;
        let found = store.compute(&id).unwrap();
        assert_eq!((found.rsrc2, found.object.local_size, found.object.push), (0x4, [1, 1, 1], true));
        assert_eq!(found.bindings.iter().map(|b| (b.res, b.kind, b.writes)).collect::<Vec<_>>(),
            vec![(0, contract::BindKind::Buffer, true), (1, contract::BindKind::Buffer, false)]);
        // The wave size is part of the key.
        let wave32 = ComputeId { spec: contract::ComputeSpec { wave64: false }, ..id };
        assert_eq!(store.compute(&wave32).err(), Some(lookup::STORE_MISS));
        // What a recorder needs beyond the contract is in the facts: the whole layout and the watchdog's slot.
        let facts = index.facts(&id).unwrap();
        assert_eq!(facts.layout, lowered.program.bindings);
        let selected = index.bound_facts(&id, ComputeLookup::Id, found.object.shader).unwrap();
        assert_eq!(selected.spirv_hash, lowered.program.cs.spirv_hash);
        assert_eq!(selected.spec, lowered.program.cs.spec);
        assert!(index.bound_facts(&wave32, ComputeLookup::Id, found.object.shader).is_none());
        assert_eq!(facts.watchdog, lowered.program.watchdog);
        // Where each resource sits in the descriptor set (what a dispatch binds): not before the recipe is given.
        let seam: &dyn ComputeSlotSource = &index;
        assert_eq!(seam.slots(&id).err(), Some(lookup::STORE_NOT_READY));
        index.set_recipe(lowered.program.id(), &lowered.recipe).unwrap();
        let seam: &dyn ComputeSlotSource = &index;
        let slots = seam.slots(&id).unwrap();
        assert_eq!(slots.watchdog, lowered.program.watchdog);
        assert_eq!(slots.bindings as usize, lowered.program.bindings.len(), "the whole layout, the watchdog's included");
        assert_eq!(slots.watchdog.is_some(), cfg!(feature = "loop-watchdog"), "only a build with the watchdog gives the loop program its binding");
        assert_eq!(slots.res.iter().map(|r| (r.res, r.spec, r.unsupported)).collect::<Vec<_>>(),
            vec![(0, buffer(20, 4), None), (1, buffer(20, 4), None)]);
        // The block, the two buffers and (a watchdog build) the watchdog are distinct slots of the stored layout.
        let mut used: Vec<u32> = slots.res.iter().map(|r| r.binding).chain([slots.sgpr]).chain(slots.watchdog).collect();
        used.sort_unstable();
        used.dedup();
        assert_eq!(used, { let mut l: Vec<u32> = lowered.program.bindings.iter().map(|b| b.slot).collect(); l.sort_unstable(); l });
    }

    // ---------------------------------------------------------------------------------------
    // The offline census against the old store's files (read-only)
    // ---------------------------------------------------------------------------------------

    /// The old store's code file: records of [hash u64, words u32, words...].
    fn code_file(path: &std::path::Path) -> HashMap<u64, Vec<u32>> {
        let b = std::fs::read(path).expect("the code file");
        let mut out = HashMap::new();
        let mut at = 0;
        while at + 12 <= b.len() {
            let h = u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
            let n = u32::from_le_bytes(b[at + 8..at + 12].try_into().unwrap()) as usize;
            let end = at + 12 + 4 * n;
            if end > b.len() {
                at += 4;
                continue;
            }
            let words = b[at + 12..end].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            out.insert(h, words);
            at = end;
        }
        out
    }

    const DIMS: [ImageDim; 10] = [ImageDim::D1, ImageDim::D2, ImageDim::D3, ImageDim::Cube, ImageDim::D1Array, ImageDim::D2Array,
        ImageDim::D2Msaa, ImageDim::D2MsaaArray, ImageDim::CubeArray, ImageDim::D3OrD2];
    const CLASSES: [NumClass; 3] = [NumClass::Float, NumClass::Sint, NumClass::Uint];

    /// One learned line of the old store (code hash, RSRC2, thread-group size, wave64, resources): the
    /// dispatch shapes the old runtime saw, used here only as a checklist of what to lower.
    #[derive(Clone, Debug, Eq, PartialEq, Hash)]
    struct Learned {
        hash: u64,
        rsrc2: u32,
        local: [u32; 3],
        wave64: bool,
        resources: Vec<ResSpec>,
    }

    fn learned(line: &str) -> Option<Learned> {
        let mut it = line.split_ascii_whitespace();
        let hash = u64::from_str_radix(it.next().filter(|t| t.len() == 16)?, 16).ok()?;
        let rsrc2 = u32::from_str_radix(it.next()?, 16).ok()?;
        let local = [it.next()?.parse().ok()?, it.next()?.parse().ok()?, it.next()?.parse().ok()?];
        let wave64 = match it.next()? { "1" => true, "0" => false, _ => return None };
        let mut resources = Vec::new();
        for t in it {
            if t == "B" {
                continue;
            }
            let (k, rest) = t.split_at(1);
            let nums = rest.split('/').filter(|x| !x.is_empty()).map(|x| x.parse::<u32>().ok()).collect::<Option<Vec<u32>>>()?;
            resources.push(match (k, nums.as_slice()) {
                ("b", [f, d]) => ResSpec::Buffer { format: u8::try_from(*f).ok()?, dst_sel: u16::try_from(*d).ok()? },
                ("g", []) => ResSpec::Global,
                ("s", []) => ResSpec::Sampler,
                ("i", [d, c, z]) => ResSpec::Image { dim: *DIMS.get(*d as usize)?, class: *CLASSES.get(*c as usize)?, depth: *z != 0 },
                _ => return None,
            });
        }
        Some(Learned { hash, rsrc2, local, wave64, resources })
    }

    const READBACK: [(&str, u64); 7] = [
        ("P1", 0x6825_ea61_efbc_0222), ("P2", 0x4c2d_4165_2859_5ddd), ("P3", 0x2081_01c0_dbff_7558),
        ("P4", 0x7770_c704_a05d_223d), ("P5", 0xb6fd_993a_465b_22d9), ("P6", 0xd07c_c984_c342_6d63),
        ("P7", 0x2e65_fac8_abdc_055b),
    ];

    /// `DS_CS_CODE_FILE` and `DS_CS_SPEC_FILE`: the old store's code file and spec file, read only
    /// (copies in a scratch folder). Unset: skipped. Lowers every learned compute line from its code
    /// and prints the census; P1 to P7 by name.
    #[test]
    fn census_of_the_old_stores_compute_programs() {
        let (Some(code_path), Some(spec_path)) = (std::env::var_os("DS_CS_CODE_FILE"), std::env::var_os("DS_CS_SPEC_FILE")) else { return };
        let codes = code_file(std::path::Path::new(&code_path));
        let text = std::fs::read(&spec_path).expect("the spec file");
        let lines: std::collections::HashSet<_> = String::from_utf8_lossy(&text).lines().filter_map(learned).collect();
        let mut with = Census::default();
        let mut without = Census::default();
        let mut per_program: BTreeMap<u64, (u64, u64, BTreeMap<String, u64>)> = BTreeMap::new();
        let mut missing = 0;
        let mut seen_codes = std::collections::BTreeSet::new();
        let mut lines: Vec<_> = lines.into_iter().collect();
        lines.sort_by_key(|l| (l.hash, l.rsrc2, l.local, l.wave64));
        for line in &lines {
            let Some(words) = codes.get(&line.hash) else { missing += 1; continue };
            seen_codes.insert(line.hash);
            let mut pairs = regs(line.rsrc2, line.local);
            pairs.truncate(6);
            let outcome = ComputeCapture::new(header(&pairs), words, 0).and_then(|cap| {
                assert_eq!(cap.code_hash, line.hash, "the kept words hash back to their name");
                lower(&cap, line.wave64, Some(&line.resources)).and_then(|with| {
                    // The same program lowered with no resource facts: what registration alone proves.
                    let blind = lower(&cap, line.wave64, None);
                    without.note(&blind);
                    Ok(with)
                })
            });
            with.note(&outcome);
            let slot = per_program.entry(line.hash).or_default();
            match &outcome {
                Ok(_) => slot.0 += 1,
                Err(r) => {
                    slot.1 += 1;
                    *slot.2.entry(r.name.clone()).or_default() += 1;
                }
            }
        }
        println!("COMPUTE CENSUS inputs learned_lines={} codes_in_file={} codes_with_lines={} lines_without_code={missing}",
            lines.len(), codes.len(), seen_codes.len());
        for row in with.rows("with_dispatch_resources") {
            println!("{row}");
        }
        for row in without.rows("registration_only") {
            println!("{row}");
        }
        let programs_lowered = per_program.values().filter(|p| p.1 == 0).count();
        let programs_partly = per_program.values().filter(|p| p.0 > 0 && p.1 > 0).count();
        let programs_refused = per_program.values().filter(|p| p.0 == 0).count();
        println!("COMPUTE CENSUS programs={} all_lines_lowered={programs_lowered} some_lines_lowered={programs_partly} none_lowered={programs_refused}",
            per_program.len());
        for (mark, hash) in READBACK {
            match per_program.get(&hash) {
                None => println!("COMPUTE P {mark} {hash:016x} no learned line or no code in the file"),
                Some((lowered, refused, names)) => println!("COMPUTE P {mark} {hash:016x} lines_lowered={lowered} lines_refused={refused} names={names:?}"),
            }
        }
        for mark in READBACK.iter().map(|r| r.1) {
            assert!(codes.contains_key(&mark), "the code file holds {mark:016x}");
        }
    }

    /// `DS_CS_CAPTURE_DIRS`: capture folders (`;`-separated, read-only copies): the compute records
    /// beside their manifests, lowered with no resource facts. The graphics `.a7p` records cannot hold
    /// a compute stage (`Program::validate` wants a vertex stage first), so the scan counts them only.
    #[test]
    fn census_of_the_capture_folders_compute_records() {
        let Some(dirs) = std::env::var_os("DS_CS_CAPTURE_DIRS") else { return };
        let dirs = dirs.to_string_lossy().into_owned();
        let mut census = Census::default();
        let (mut folders, mut a7p, mut a7p_compute_spec, mut a7cc) = (0, 0, 0, 0);
        for dir in dirs.split(';').filter(|d| !d.is_empty()) {
            let dir = std::path::Path::new(dir);
            folders += 1;
            for entry in std::fs::read_dir(dir.join("programs")).into_iter().flatten().flatten() {
                a7p += 1;
                let bytes = std::fs::read(entry.path()).unwrap();
                // A canonical compute spec starts "s2 c ".
                a7p_compute_spec += u64::from(bytes.windows(5).any(|w| w == b"s2 c "));
            }
            for entry in std::fs::read_dir(dir.join("compute")).into_iter().flatten().flatten() {
                a7cc += 1;
                let outcome = ComputeCapture::read(&entry.path()).map_err(|e| Refusal::with("compute_record_unreadable", e))
                    .and_then(|cap| lower(&cap, true, None));
                census.note(&outcome);
            }
        }
        println!("COMPUTE CENSUS capture_folders={folders} a7p_records={a7p} a7p_with_a_compute_spec={a7p_compute_spec} a7cc_records={a7cc}");
        for row in census.rows("capture_folders") {
            println!("{row}");
        }
    }

    // ---------------------------------------------------------------------------------------
    // The resource-spec rule of the build and of the dispatch check (lane H)
    // ---------------------------------------------------------------------------------------

    /// A T# with TYPE `ty`, `layers` layers and RGBA8 UNORM.
    fn tsharp(ty: u32, layers: u32) -> Tsharp {
        Tsharp::decode(&[0x1000, 56 << 20, 0, ty << 28, layers - 1, 0, 0, 0])
    }

    fn image(dim: ImageDim) -> ResSpec {
        ResSpec::Image { dim, class: NumClass::Float, depth: false }
    }

    #[test]
    fn an_image_spec_is_the_dimension_of_the_t_sharp_type_and_never_the_runtime_pair() {
        assert_eq!(image_spec(&tsharp(9, 1)), Ok(image(ImageDim::D2)));
        assert_eq!(image_spec(&tsharp(10, 1)), Ok(image(ImageDim::D3)));
        assert_eq!(image_spec(&tsharp(13, 4)), Ok(image(ImageDim::D2Array)));
        assert_eq!(image_spec(&tsharp(11, 7)), Ok(image(ImageDim::CubeArray)));
        assert_eq!(image_spec(&tsharp(11, 6)), Ok(image(ImageDim::Cube)));
        // A TYPE that names no dimension refuses by name.
        assert_eq!(image_spec(&tsharp(0, 1)), Err(consumer::IMAGE_TYPE_UNKNOWN));
        for ty in 0..16 {
            assert_ne!(image_spec(&tsharp(ty, 1)), Ok(image(ImageDim::D3OrD2)), "type {ty}");
        }
        // The class is the format's number kind, and the view is not a depth view.
        let t = Tsharp::decode(&[0x1000, 5 << 20, 0, 9 << 28, 0, 0, 0, 0]);
        assert_eq!(image_spec(&t), Ok(ResSpec::Image { dim: ImageDim::D2, class: num_class(t.format), depth: false }));
    }

    #[test]
    fn a_buffer_spec_is_zero_for_a_raw_buffer_and_the_v_sharps_format_for_a_formatted_one() {
        // A V# of 32_32_32_32_UINT with the identity swizzle (the saved frame's fill kernel).
        let v = Vsharp::decode(&[0xf667_0000, 0x0010_0010, 0x0000_0800, 0x0004_bfac]);
        assert_eq!((v.format, v.dst_sel), (75, 0xFAC));
        assert_eq!(buffer_spec(false, &v), buffer(0, 0));
        // One spec for every V# of the program: the format and swizzle are read from the V# at run time.
        assert_eq!(buffer_spec(true, &v), buffer(rdna::translate::FORMAT_NATIVE, 0));
        assert_eq!(default_resource(&rdna::analysis::Resource { kind: ResKind::Buffer, dwords: Vec::new(), written: false, read: true, formatted: false, atomic: false, table: None, extent: None, proven_extent: None, proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false }), Some(buffer(0, 0)));
    }

    #[test]
    fn the_resources_a_dispatch_resolved_become_specs_by_the_plan_of_the_program() {
        let cap = ComputeCapture::new(object_header(0x8, [1, 1, 1]), &STORE_CODE, 0x1).unwrap();
        let v = Vsharp::decode(&[0xf667_0000, 0x0010_0010, 0x0000_0800, 0x0004_bfac]);
        // One buffer the program stores to raw: (0, 0), whatever the V# says.
        assert_eq!(resource_specs(&cap, &[Resolved::Buffer(v)]), Ok(vec![buffer(0, 0)]));
        // Another count, or another kind than the plan's: refused by name.
        assert_eq!(resource_specs(&cap, &[]).err().map(|r| r.name), Some(refusal::RESOURCE_PLAN_DIFFERS.to_string()));
        assert_eq!(resource_specs(&cap, &[Resolved::Sampler([0; 4])]).err().map(|r| r.name), Some(refusal::RESOURCE_PLAN_DIFFERS.to_string()));
    }

    /// The header of the title's 127-word program (shader object 0x...; RSRC2 0xb84, 8x8x1).
    fn title_header() -> Vec<u8> {
        let mut bytes = vec![0x30, 0x01, 0, 0, 0x50, 0x03, 0, 0, 0, 0, 0, 0, 0x0e, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0x30, 0, 0, 0, 0x0a, 0];
        for (reg, value) in [(0x20c, 0), (0x20d, 0), (0x22a, 0x2800_0320), (0x22a, 0xd2fe_41ca), (0x212, 0x402c_0145), (0x213, 0xb84), (0x228, 0),
            (0x207, 8), (0x208, 8), (0x209, 1)] {
            bytes.extend_from_slice(&u32::to_le_bytes(reg));
            bytes.extend_from_slice(&u32::to_le_bytes(value));
        }
        bytes
    }

    /// The title program 85a29fc888af97de (code hash 645f9da569b6ccbe), the words of the game's shader object.
    const TITLE_CODE: [u32; 127] = [
        0xbfa00003, 0xd746000c, 0x04010602, 0xd746000d, 0x04050603, 0xf4040080, 0xfa000008, 0xbf8cc07f,
        0xf4100201, 0xfa0000c0, 0xf40c0601, 0xfa000070, 0x7e000204, 0xbf8cc07f, 0xf0000108, 0x0004080c,
        0xf4040181, 0xfa0000b0, 0xbf8cc07f, 0x101c0cf9, 0x868606f0, 0x7e1e4ef9, 0x00a60618, 0xf0000f12,
        0x0002000c, 0x0000000d, 0x062034f9, 0x86860619, 0x7e080280, 0x7e0a0280, 0x7e0c0280, 0x7e0e02f2,
        0xbea0047e, 0xf4001a81, 0xfa0000b8, 0xf40c0901, 0xfa000100, 0xbf8c3f71, 0xd5410008, 0x0076101c,
        0x7e104f08, 0x1010101e, 0xd5410008, 0x007e10ff, 0x3f317218, 0x7e104508, 0xd5570008, 0x020210ff,
        0x428e0000, 0x7e220f08, 0x7e100204, 0x7da62204, 0xbf880037, 0x7e240204, 0x81048104, 0xbf8cc07f,
        0xd5418013, 0x81aa2007, 0x7e280c04, 0xf0000f12, 0x0002080c, 0x0000120d, 0x10281ef9, 0x06160614,
        0x7e284b14, 0xd5410015, 0x006a2819, 0x08282115, 0x7e200315, 0xbf8c3f70, 0xd5410015, 0x04022708,
        0xd5410017, 0x040a270a, 0xd5410016, 0x04062709, 0x10002708, 0x10022709, 0x1004270a, 0xd541000a,
        0x040e270b, 0x10102f0e, 0x10122d0e, 0x1006270b, 0x1016150e, 0x4226150e, 0x3727c5ac, 0x10142b0e,
        0x1016290b, 0x7e265513, 0x102816ff, 0xbfb8aa3b, 0x10162707, 0x7e264b14, 0xd51f000a, 0x2002270a,
        0xd51f0008, 0x20022708, 0xd51f0009, 0x20022709, 0x100e0f13, 0x3e08170a, 0x3e0c1708, 0x3e0a1709,
        0xf0200f12, 0x0009040c, 0x0000120d, 0xbf82ffc6, 0xbf8cc07f, 0xf4041a80, 0xfa000000, 0xbf8cc07f,
        0xf4001ab5, 0xfa000310, 0xbf8cc07f, 0xbf0d886a, 0xbefe0420, 0xbf840008, 0x7da810ff, 0x00000048,
        0xbf880005, 0xf0200f12, 0x0009040c, 0x0000080d, 0x4a101081, 0xbf82fff8, 0xbf810000,
    ];

    #[test]
    fn the_title_program_lowered_by_the_t_sharp_types_has_one_binding_per_resource() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let cap = ComputeCapture::new(title_header(), &TITLE_CODE, 1).unwrap();
        assert_eq!(cap.code_hash, 0x645f_9da5_69b6_ccbe);
        // As built before: the second resource a 2D-or-3D pair, which the translator gives two bindings.
        let old = lower(&cap, true, Some(&[image(ImageDim::D2), image(ImageDim::D3OrD2), image(ImageDim::D3)])).ok().unwrap();
        assert_eq!(recipe::binding_rows(&old.recipe).len(), 4, "one more binding than resources");
        // By the T# types (a 2D, a 3D and a written 3D): one binding for each of the three resources.
        let new = lower(&cap, true, Some(&[image(ImageDim::D2), image(ImageDim::D3), image(ImageDim::D3)])).ok().unwrap();
        assert_eq!(new.resources.len(), 3);
        assert_eq!(recipe::binding_rows(&new.recipe).len(), 3);
        // The layout: the SGPR block, the three resources and (a watchdog build) the loop watchdog.
        assert_eq!(new.program.bindings.len(), 4 + usize::from(cfg!(feature = "loop-watchdog")));
        assert_eq!(new.program.watchdog.is_some(), cfg!(feature = "loop-watchdog"));
        assert_eq!(new.program.recipe_bindings().len(), 4);
        assert_ne!(old.program.id(), new.program.id());
    }

    /// s_load_dwordx8 s[8:15], s[0:1], s2 (an entry of a table at a run-time offset); s_waitcnt; image_load v[4:7], v[0:2],
    /// s[8:15] (2D, dmask 0xf); buffer_store_dwordx4 v[4:7], v0, s[4:7]; s_endpgm. Eight user SGPRs.
    pub(crate) fn table_code() -> Vec<u32> {
        use rdna::tables::{MIMG, MUBUF};
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        vec![
            0xf40c_0200, 0x0400_0000, 0xbf8c_c07f,
            (0x3C << 26) | (op(MIMG, "image_load") << 18) | (0xF << 8) | (1 << 3),
            4 << 8 | 2 << 16,
            (0x38 << 26) | (op(MUBUF, "buffer_store_dwordx4") << 18) | (1 << 13),
            4 << 8 | 1 << 16 | 0x80 << 24,
            0xBF81_0000,
        ]
    }

    #[test]
    fn the_native_compute_recipe_carries_the_source_v_sharp_of_a_table_pointer() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let mut code = table_code();
        code[0] |= 8; // The raw SMEM's base is s[16:17].
        let pointer_load = [(0x3d << 26) | (9 << 18) | (16 << 6), (u32::from(rdna::OP_NULL) << 25) | 8, 0xbf8c_c07f];
        code.splice(..0, pointer_load);
        let cap = ComputeCapture::new(header(&regs(rsrc2(8, 0), [64, 1, 1])), &code, 0x12).unwrap();
        let specs = [buffer(0, 0), ResSpec::Global, ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false }, buffer(0, 0)];
        let lowered = lower_in(&cap, true, Some(&specs), true).expect("the native pointer provenance lowers");
        let ptr = lowered.recipe.iter().find(|r| r.op == recipe::RecipeOp::BufferPointer).unwrap();
        assert_eq!(ptr.b, 8);
        let sources = &lowered.recipe[ptr.a as usize..ptr.a as usize + 4];
        assert_eq!(sources.iter().map(|r| (r.op, r.flags, r.a)).collect::<Vec<_>>(),
            (0..4).map(|i| (recipe::RecipeOp::UserWord, 1, i)).collect::<Vec<_>>());
        let spec = lowered.program.cs.key_spec().unwrap();
        recipe::validate(&lowered.recipe, &spec, &lowered.program.cs, &lowered.program.recipe_bindings()).unwrap();
        // This load is still an opaque value to the old analysis, never a native resource rule there.
        let code = rdna::decode_program(&code).unwrap();
        assert!(!rdna::analysis::analyze(&code, 8, 0).errors.is_empty());
    }

    /// An image table lowers in the bindless form only: its entries are elements of the bindless set's array (one binding
    /// row names it), its index block is in the SGPR block, the shader appends a HOLE to the refusal ring (an atomic add on the
    /// ring's device address), and the plain form refuses the program by the name it always had.
    #[test]
    fn a_bindless_program_with_an_image_table_lowers_and_the_plain_form_refuses_it_by_name() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let cap = ComputeCapture::new(header(&regs(rsrc2(8, 0), [64, 1, 1])), &table_code(), 0x12).unwrap();
        let specs = [ResSpec::Global, ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false }, buffer(0, 0)];
        assert_eq!(name(lower_in(&cap, true, Some(&specs), false)), refusal::IMAGE_TABLE);
        let l = lower_in(&cap, true, Some(&specs), true).ok().expect("the bindless form lowers");
        assert_eq!(l.resources.iter().map(|r| (r.kind, r.writes)).collect::<Vec<_>>(),
            vec![(contract::BindKind::Buffer, false), (contract::BindKind::ImageTable, false), (contract::BindKind::Buffer, true)]);
        // One row names the table's array of the bindless set; the program's own set has the SGPR block and the two buffers.
        let rows = recipe::binding_rows(&l.recipe);
        let array = tr::bindless_sampled_binding(0, tr::NumClass::Float);
        assert!(rows.contains(&(array, 1, recipe::BindingClass::ImageTable)), "{rows:?}");
        // The fixed layout: the buffers are read by address, the SGPR block by a push constant: no binding of the program's own.
        assert_eq!(l.program.bindings.len(), 0);
        let spec = l.program.cs.key_spec().unwrap();
        assert!(spec.bindless);
        recipe::validate(&l.recipe, &spec, &l.program.cs, &l.program.recipe_bindings()).unwrap();
        // The module appends to the ring (OpAtomicIAdd, once, in the module's one refusal function), each refusal's site calls that function
        // (OpFunctionCall), and it holds the push constants of the ring (OpTypePointer PushConstant).
        let (mut atomic, mut calls, mut push) = (0, 0, 0);
        let mut at = 5;
        while at < l.spirv.len() {
            let (op, len) = (l.spirv[at] & 0xFFFF, (l.spirv[at] >> 16) as usize);
            atomic += usize::from(op == 234);
            calls += usize::from(op == 57);
            push += usize::from(op == 32 && l.spirv[at + 2] == 9);
            at += len.max(1);
        }
        assert!(atomic >= 1, "the refusal function appends");
        assert!(calls >= 2, "the table's two refusals each call it");
        assert!(push >= 1);
        // Lowered again from its record, it is the same program.
        let again = lower_in(&cap, true, Some(&spec.resources), true).ok().unwrap();
        assert_eq!(again.program, l.program);
    }

    /// image_sample_<form> v[4:7], v[0:1], s[0:7], s[8:11] dmask 0xf dim 2D; buffer_store_dwordx4 v[4:7], v0, s[12:15] idxen; s_endpgm. Sixteen user SGPRs.
    fn sample_code(form: &str) -> Vec<u32> {
        use rdna::tables::{MIMG, MUBUF};
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        vec![
            (0x3C << 26) | (op(MIMG, form) << 18) | (0xF << 8) | (1 << 3),
            4 << 8 | 2 << 21,
            (0x38 << 26) | (op(MUBUF, "buffer_store_dwordx4") << 18) | (1 << 13),
            4 << 8 | 3 << 16 | 0x80 << 24,
            0xBF81_0000,
        ]
    }

    /// A made-up device report decides whether a program is stored with the LOD feedback: the explicit-LOD forms (`l`, `lz`), in the fixed layout,
    /// where the device offers it to a compute stage, and every other form that has an estimate rule; a program with no such form, another layout or a
    /// device without the offer is the translation it always was.
    #[test]
    fn a_compute_program_is_stored_with_the_lod_feedback_only_where_the_form_the_layout_and_the_device_agree() {
        use rdna::translate::lodfeed::LodOffer;
        let all = LodOffer { subgroup_ops: true, subgroup_stages: [true; 3], stores: [true; 3], addresses: true };
        let specs = [ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false }, ResSpec::Sampler, buffer(0, 0)];
        let lowered = |form: &str, bindless: bool, offer: &LodOffer| {
            let cap = ComputeCapture::new(header(&regs(rsrc2(16, 0), [64, 1, 1])), &sample_code(form), 0x12).unwrap();
            lower_offered(&cap, true, Some(&specs), bindless, false, true, offer).ok().unwrap_or_else(|| panic!("{form} lowers"))
        };
        let counted = |l: &Lowered| l.program.cs.key_spec().unwrap().lod_stats;
        for form in ["image_sample_l", "image_sample_lz"] {
            let on = lowered(form, true, &all);
            let off = lowered(form, true, &LodOffer::default());
            assert!(counted(&on) && !counted(&off), "{form}");
            assert_ne!(on.spirv, off.spirv, "{form}: the feedback is in the module");
            assert_ne!(on.program.id(), off.program.id(), "{form}: another translation is another program");
            // The record round trips with the flag, and lowered again from it is the same program (the store's own check).
            let spec = on.program.cs.key_spec().unwrap();
            recipe::validate(&on.recipe, &spec, &on.program.cs, &on.program.recipe_bindings()).unwrap();
            assert_eq!(ComputeProgram::decode(&on.program.encode().unwrap()).unwrap(), on.program);
            let again = lower_offered(&ComputeCapture::new(header(&regs(rsrc2(16, 0), [64, 1, 1])), &sample_code(form), 0x12).unwrap(), true, Some(&spec.resources), true, spec.addresses, true, &all).ok().unwrap();
            assert_eq!(again.program, on.program, "{form}");
            // The plain layout (a descriptor set of its own) has the old core's binding, never the feedback.
            if let Ok(plain) = lower_offered(&ComputeCapture::new(header(&regs(rsrc2(16, 0), [64, 1, 1])), &sample_code(form), 0x12).unwrap(), true, Some(&specs), false, false, true, &all) {
                assert!(!plain.program.cs.key_spec().unwrap().lod_stats, "{form}");
            }
            // A device that does not offer it to a compute stage (made-up reports): the same program as with no offer at all.
            let mut no_stage = all;
            no_stage.subgroup_stages[2] = false;
            let mut no_ops = all;
            no_ops.subgroup_ops = false;
            let mut no_addresses = all;
            no_addresses.addresses = false;
            for lacking in [no_stage, no_ops, no_addresses] {
                let l = lowered(form, true, &lacking);
                assert!(!counted(&l), "{form}: {lacking:?}");
                assert_eq!(l.program, off.program, "{form}: {lacking:?}");
            }
        }
        // The other forms with a rule (an estimate, labelled in the census) are stored with the feedback where the device offers it and are the
        // translation they always were where it does not.
        for form in ["image_sample", "image_sample_b", "image_sample_c_l", "image_gather4", "image_load"] {
            let cap = ComputeCapture::new(header(&regs(rsrc2(16, 0), [64, 1, 1])), &sample_code(form), 0x12).unwrap();
            let (a, b) = (lower_offered(&cap, true, Some(&specs), true, false, true, &all), lower_offered(&cap, true, Some(&specs), true, false, true, &LodOffer::default()));
            match (a, b) {
                (Ok(a), Ok(b)) => {
                    assert!(counted(&a) && !counted(&b), "{form}");
                    assert_ne!(a.program.id(), b.program.id(), "{form}");
                }
                (Err(a), Err(b)) => assert_eq!((a.name, a.detail), (b.name, b.detail), "{form}"),
                _ => panic!("{form}: the offer changed whether it lowers"),
            }
        }
        // image_get_lod fetches no texel: nothing to count, the same program on every device.
        {
            let cap = ComputeCapture::new(header(&regs(rsrc2(16, 0), [64, 1, 1])), &sample_code("image_get_lod"), 0x12).unwrap();
            if let (Ok(a), Ok(b)) = (lower_offered(&cap, true, Some(&specs), true, false, true, &all), lower_offered(&cap, true, Some(&specs), true, false, true, &LodOffer::default())) {
                assert!(!counted(&a));
                assert_eq!(a.program, b.program);
            }
        }
    }

    /// Row fl3lodcs2: two made-up device reports (one offers the feedback to a compute stage, one does not) give two modes digests and the matching
    /// code, through the offer the modes hold; a default report (nothing offered) keeps the translation and the digest it always had.
    #[test]
    fn the_lod_offer_of_the_modes_decides_the_stored_code_and_the_key_follows_it() {
        use crate::gpu::offer::{Offer, Report};
        use crate::gpu::offer_modes::modes;
        use crate::gpu::spirv_code::FloatFacts;
        let specs = [ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false }, ResSpec::Sampler, buffer(0, 0)];
        let on = modes(&Offer::from_report(Report::everything()), &FloatFacts::NONE);
        let off = modes(&Offer::from_report(Report::nothing()), &FloatFacts::NONE);
        assert_ne!(on.digest(), off.digest(), "another offer is another store key");
        for form in ["image_sample_l", "image_sample_lz"] {
            let cap = ComputeCapture::new(header(&regs(rsrc2(16, 0), [64, 1, 1])), &sample_code(form), 0x12).unwrap();
            let a = lower_offered(&cap, true, Some(&specs), true, false, true, &on.lod_offer()).ok().unwrap();
            let b = lower_offered(&cap, true, Some(&specs), true, false, true, &off.lod_offer()).ok().unwrap();
            assert!(a.program.cs.key_spec().unwrap().lod_stats, "{form}: the device offers it");
            assert!(!b.program.cs.key_spec().unwrap().lod_stats, "{form}: the device does not");
            assert_ne!(a.spirv, b.spirv, "{form}");
            // The default (no offer): the program the lowering made before the offer was a mode.
            let plain = lower_offered(&cap, true, Some(&specs), true, false, true, &rdna::translate::lodfeed::LodOffer::default()).ok().unwrap();
            assert_eq!(b.program, plain.program, "{form}: must change nothing");
            assert_eq!(b.spirv, plain.spirv, "{form}");
        }
        // Every stage kind other than compute is no offer to a compute stage.
        for lod in [[true, true, false], [true, false, false], [false, true, false]] {
            let cap = ComputeCapture::new(header(&regs(rsrc2(16, 0), [64, 1, 1])), &sample_code("image_sample_l"), 0x12).unwrap();
            let m = crate::gpu::offer_modes::Modes { lod, ..on };
            let l = lower_offered(&cap, true, Some(&specs), true, false, true, &m.lod_offer()).ok().unwrap();
            assert!(!l.program.cs.key_spec().unwrap().lod_stats, "{lod:?}");
        }
        // Without a device, `lower_with` takes the modes of no device (nothing offered): the translation of a device without the offer.
        let cap = ComputeCapture::new(header(&regs(rsrc2(16, 0), [64, 1, 1])), &sample_code("image_sample_l"), 0x12).unwrap();
        if !crate::gpu::offer_modes::known() {
            let w = lower_with(&cap, true, Some(&specs), true, false, true).ok().unwrap();
            assert!(!w.program.cs.key_spec().unwrap().lod_stats);
        }
    }

    /// Row fl3lodcs2: no call of the lowering asks the process's device (Vulkan context, device report) for the offer: it comes from the modes.
    #[test]
    fn the_compute_lowering_reads_the_lod_offer_from_the_modes_and_never_the_process_device() {
        let code: String = include_str!("compute.rs").split("
mod tests {").next().unwrap()
            .lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("
");
        for needle in [["of_", "device"], ["device_", "offer"], ["try_", "ctx"], ["device_", "report"], ["Device", "Facts"]] {
            let n = needle.concat();
            assert!(!code.contains(&n), "the store's compute lowering uses {n}");
        }
        assert!(code.contains("offer_modes::current().lod_offer()"), "lower_with takes the offer from the modes");
    }

    /// Rows proof-0133, proof-0135 and proof-0136: each refusal is raised for its own cause.
    #[test]
    fn a_translator_warning_a_missing_spec_and_a_block_that_is_not_the_sgpr_block_each_refuse_by_their_own_name() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        use crate::gpu::lane_probe::asm;
        // proof-0136: s_getreg_b32 reads a hardware register the translation does not model and warns ("returns 0"); a compute
        // translation with a warning is refused by name, and the same program without that instruction lowers. The register is
        // STATUS (hwRegId 2, RDNA 2 ISA 5.8 Table 16; SIMM16 = {size-1, offset, id} = 2 for the whole register), which the
        // translation does not model: MODE (id 1) is modelled when the dispatch has a float mode (mode_getreg) and so no longer warns.
        let with = |code: &[u32]| ComputeCapture::new(header(&regs(rsrc2(2, 0), [64, 1, 1])), code, 0).unwrap();
        let mut warns = asm::sopk("s_getreg_b32", 0, 2);
        warns.push(END);
        let refused = lower(&with(&warns), true, None).err().expect("a warning refuses");
        assert_eq!(refused.name, refusal::TRANSLATOR_WARNING);
        assert!(refused.detail.contains("s_getreg_b32"), "{}", refused.detail);
        assert_eq!(name(lower(&with(&[END]), true, None)), "");
        // proof-0133: a resource the plan needs descriptor facts for (an image) has no default spec: without the dispatch's own
        // specs it is refused by name and the index of the resource.
        let cap = ComputeCapture::new(title_header(), &TITLE_CODE, 1).unwrap();
        let unknown = lower(&cap, true, None).err().expect("images have no default spec");
        assert_eq!(unknown.name, refusal::RESOURCE_SPEC_UNKNOWN);
        // proof-0135: the first binding is the SGPR block as a uniform buffer in either form, as push-constant data only in the
        // bindless form (the fixed layout), and anything else, or none, is not the block.
        assert!(sgpr_block_is_read_as_the_store_reads_it(Some(BindingKind::SgprUniform), false));
        assert!(sgpr_block_is_read_as_the_store_reads_it(Some(BindingKind::SgprUniform), true));
        assert!(!sgpr_block_is_read_as_the_store_reads_it(Some(BindingKind::SgprData), false));
        assert!(sgpr_block_is_read_as_the_store_reads_it(Some(BindingKind::SgprData), true));
        for other in [BindingKind::Buffer(0), BindingKind::Image(0), BindingKind::Sampler(0), BindingKind::ImageArray(0)] {
            assert!(!sgpr_block_is_read_as_the_store_reads_it(Some(other), true) && !sgpr_block_is_read_as_the_store_reads_it(Some(other), false));
        }
        assert!(!sgpr_block_is_read_as_the_store_reads_it(None, true));
    }
}
