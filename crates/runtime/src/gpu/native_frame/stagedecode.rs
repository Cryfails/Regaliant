//! The native draw lane's stage decode: what a draw's two stages are, from the registers, the shader objects' headers
//! and the descriptors in the arena. No old-core state is in this path: the program is read through the arena and hashed
//! as `compute::content_hash` does, the plan is `rdna::analysis`'s, the descriptors and scalar loads are read through
//! [`Guest`] (the compute lane's reader), and the translation is `rdna::translate::translate` over a spec this file
//! builds from the registers and the engine's own options ([`Options`]).
//!
//! Where each register is, and what each field of it means, is cited at its constant below (AMD's Linux amdgpu
//! headers, AMD's RDNA 2 instruction set manual, AMD-authored Mesa code). A field with no citation is refused by
//! name (`stage_prepare_failed`, detail `ps_input_offset`), never read as a guess.

use super::compute::{self, AgcRegistry, GuestRange, Lookup, ProgramRegistry, content_hash, program_extent, refusal as cs_refusal};
use super::draw::{Instance, StageIo, StageMem, StagePair, Stages, code_changed, instance_of_header, refusal};
use super::guest::{Guest, Why};
use super::issue::seam::{Arena, Unrun};
use super::regs::Regs;
use super::targets;
use crate::gpu::desc::{Resolved, Tsharp, Vsharp};
use crate::gpu::native_pass::direct::store::fromsave::{self, PushFits, Stage, StageView};
use crate::gpu::native_pass::direct::store::layout;
use crate::gpu::shaders::Translated;
use rdna::analysis::{Plan, ResKind};
use rdna::translate::{self, ImageDim, MrtSpec, NumClass, Output, PsInput, ResSpec, Spec, Stage as StageKind};
use std::cell::RefCell;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

// ---------------------------------------------------------------------------------------------
// Registers (every offset cited)
// ---------------------------------------------------------------------------------------------

/// SH register dword index of an `mm` offset of Linux `gc_10_3_0_offset.h` (segment 0, `BASE_IDX` 0): the GC block's
/// segment 0 base (`GC_BASE__INST0_SEG0` 0x1260, `sienna_cichlid_ip_offset.h`) added, the SH window's start
/// (`PACKET3_SET_SH_REG_START` 0x2c00, `nvd.h`) taken off.
const fn sh_index(mm: u32) -> u32 {
    mm + 0x1260 - 0x2c00
}

/// Byte address of a context register `mm` offset of `gc_10_3_0_offset.h` (`BASE_IDX` 1: segment 1, 0xA000, which is
/// `PACKET3_SET_CONTEXT_REG_START` of `nvd.h`; the walk's context file is addressed by byte, from 0x28000).
const fn ctx_addr(mm: u32) -> u32 {
    0x28000 + 4 * mm
}

/// `mmSPI_SHADER_PGM_LO_ES` 0x1a68, `mmSPI_SHADER_PGM_HI_ES` 0x1a69: the NGG stage's program address (gfx10 NGG runs
/// the merged ES and GS in the ES registers' program; the GS registers hold its resources and user data).
const ES_PGM_LO: u32 = sh_index(0x1a68);
const ES_PGM_HI: u32 = ES_PGM_LO + 1;
/// `mmSPI_SHADER_PGM_RSRC2_GS` 0x1a2b and `mmSPI_SHADER_USER_DATA_GS_0` 0x1a2c.
const GS_RSRC2: u32 = sh_index(0x1a2b);
const GS_USER_DATA: u32 = sh_index(0x1a2c);
/// `mmSPI_SHADER_PGM_LO_PS` 0x19a8, `mmSPI_SHADER_PGM_HI_PS` 0x19a9, `mmSPI_SHADER_PGM_RSRC2_PS` 0x19ab,
/// `mmSPI_SHADER_USER_DATA_PS_0` 0x19ac.
const PS_PGM_LO: u32 = sh_index(0x19a8);
const PS_PGM_HI: u32 = PS_PGM_LO + 1;
const PS_RSRC2: u32 = sh_index(0x19ab);
const PS_USER_DATA: u32 = sh_index(0x19ac);

/// The program address is `MEM_BASE` (`SPI_SHADER_PGM_HI_*__MEM_BASE_MASK` 0xFF, `gc_10_3_0_sh_mask.h`) over the low
/// dword, in units of 256 bytes (the registers hold the address shifted right by 8; Mesa `radv_cmd_buffer.c` writes
/// `va >> 8` to `PGM_LO` and the high bits to `PGM_HI`).
fn program_addr(lo: u32, hi: u32) -> u64 {
    (u64::from(lo) | (u64::from(hi) & 0xFF) << 32) << 8
}

/// `SPI_SHADER_PGM_RSRC2_{GS,PS}__USER_SGPR_MASK` 0x3E (bits 5:1) and `__USER_SGPR_MSB_MASK` 0x08000000 (bit 27): the
/// user-data dword count (a sixth bit above 31 is clamped to the 32 the register file holds).
fn user_count(rsrc2: u32) -> u16 {
    (((rsrc2 >> 1) & 0x1F) | (((rsrc2 >> 27) & 1) << 5)).min(32) as u16
}

/// The user SGPRs of an NGG (merged ES+GS) wave start after the eight system SGPRs: AMD's RDNA 2 instruction set manual,
/// section 3.12.2 "SGPR Initialization", Geometry Shader (ES+GS): SGPR 0 to 7 are fixed, then the user data registers.
/// The pixel stage's user data starts at s0 (same section, Pixel Shader).
const NGG_USER_BASE: u16 = 8;

/// `mmVGT_SHADER_STAGES_EN` 0x02d5; `VGT_SHADER_STAGES_EN__GS_W32_EN_MASK` 0x00400000 (bit 22): the NGG stage runs
/// as wave32; clear means wave64.
const VGT_SHADER_STAGES_EN: u32 = ctx_addr(0x02d5);
/// `mmSPI_PS_IN_CONTROL` 0x01b6: `NUM_INTERP_MASK` 0x3F (bits 5:0), `PS_W32_EN_MASK` 0x8000 (bit 15).
const SPI_PS_IN_CONTROL: u32 = ctx_addr(0x01b6);
/// `mmSPI_PS_INPUT_CNTL_0` 0x0191 (the following dwords are `_1` to `_31`): `OFFSET_MASK` 0x3F, `DEFAULT_VAL_MASK`
/// 0x300 (bits 9:8), `FLAT_SHADE_MASK` 0x400 (bit 10). OFFSET 0x20 with a `DEFAULT_VAL` is a constant input and
/// OFFSET 0 to 0x1F a parameter (Mesa `radv_cmd_buffer.c` `offset_to_ps_input`); an OFFSET above 0x20 is RADV's
/// passthrough ("explicit") form of a parameter, which the translator has no form for: refused.
const SPI_PS_INPUT_CNTL_0: u32 = ctx_addr(0x0191);
/// `mmSPI_PS_INPUT_ADDR` 0x01b4.
const SPI_PS_INPUT_ADDR: u32 = ctx_addr(0x01b4);
/// `mmSPI_SHADER_COL_FORMAT` 0x01c5: four bits an MRT (the export format).
const SPI_SHADER_COL_FORMAT: u32 = ctx_addr(0x01c5);
/// `mmCB_COLOR0_INFO` 0x031c, `mmCB_COLOR1_INFO` 0x032b: 0xF dwords (0x3C bytes) between slots. `NUMBER_TYPE_MASK`
/// 0x700 (bits 10:8); the values are Mesa's `SurfaceNumber` (`gfx10.json`): 4 NUMBER_UINT, 5 NUMBER_SINT.
const CB_COLOR0_INFO: u32 = ctx_addr(0x031c);
const CB_COLOR_STRIDE: u32 = 0x3C;
/// `mmDB_SHADER_CONTROL` 0x0203: `DEPTH_BEFORE_SHADER` bit 12, `KILL_ENABLE` bit 6, `Z_EXPORT_ENABLE` bit 0,
/// `STENCIL_TEST_VAL_EXPORT_ENABLE` bit 1, `STENCIL_OP_VAL_EXPORT_ENABLE` bit 2, `COVERAGE_TO_MASK_ENABLE` bit 7,
/// `MASK_EXPORT_ENABLE` bit 8.
const DB_SHADER_CONTROL: u32 = ctx_addr(0x0203);
/// `mmDB_DEPTH_CONTROL` 0x0200: `STENCIL_ENABLE` bit 0, `Z_ENABLE` bit 1, `Z_WRITE_ENABLE` bit 2.
const DB_DEPTH_CONTROL: u32 = ctx_addr(0x0200);
/// `mmDB_STENCIL_CONTROL` 0x010b (`STENCILFAIL_MASK` 0xF and the operations above it), `mmDB_STENCILREFMASK` 0x010c and
/// `mmDB_STENCILREFMASK_BF` 0x010d (`STENCILWRITEMASK` 0x00FF0000).
const DB_STENCIL_CONTROL: u32 = ctx_addr(0x010b);
const DB_STENCILREFMASK: u32 = ctx_addr(0x010c);
const DB_STENCILREFMASK_BF: u32 = ctx_addr(0x010d);
/// `mmDB_ALPHA_TO_MASK` 0x02dc: `ALPHA_TO_MASK_ENABLE` bit 0.
const DB_ALPHA_TO_MASK: u32 = ctx_addr(0x02dc);
/// `mmVGT_PRIMITIVE_TYPE` 0x2242 (UCONFIG, segment 1 = 0xA000... `BASE_IDX` 1 with `PACKET3_SET_UCONFIG_REG_START`
/// 0xC000 in `nvd.h`): dword index 0x242 of the UCONFIG file; the rect-list value is 0x11 (as `fromsave` has it).
const VGT_PRIMITIVE_TYPE: usize = 0x242;

/// `s_endpgm`: SOPP opcode 1 with simm16 0 (RDNA 2 instruction set, SOPP encoding).
const END_PGM: u32 = 0xBF81_0000;

/// No instruction of the program leaves it: every branch lands on an instruction start inside it, and none jumps or
/// calls through a register.
fn closed_prefix(insts: &[rdna::Inst]) -> bool {
    let end = insts.last().map_or(0, |l| l.pc + l.len as u32 * 4);
    insts.iter().all(|i| {
        let indirect = i.name().is_some_and(|n| n.starts_with("s_setpc") || n.starts_with("s_swappc") || n.starts_with("s_call"));
        let lands = i.branch_target().is_none_or(|t| t < end && insts.iter().any(|j| j.pc == t));
        !indirect && lands
    })
}

/// The binding number the pixel stage's bindings start at (the translator's contract: the stages share one set).
const PS_BINDING_BASE: u32 = 32;

// ---------------------------------------------------------------------------------------------
// The engine's translator options
// ---------------------------------------------------------------------------------------------

/// The translator's options for a draw stage that are the engine's own choices, not hardware meanings. The values are
/// the ones the shared store's pairs were built with (the stage spec's words are in the store key), so they are
/// constants: `stage-compare` proves them equal to the old core's switches on the saved frames.
struct Options {
    /// `Spec::force_dispatcher`, `dispatcher_for_loops`, `dom_nest`: structured control flow with dominator nesting.
    dom_nest: bool,
    reg_vars: bool,
    lane_guards: bool,
    mip_views: bool,
    known_active: bool,
    pkrtz_rtz: bool,
    sgpr_ubo: u8,
    /// The depth and stencil tests may run before a program that writes no memory (`early_ok`).
    early_auto: bool,
    /// Depth-comparison sampling of colour images is emulated in the translation.
    cmp_emulate: bool,
    /// Descriptors may be pushed (`VK_KHR_push_descriptor`).
    push_descriptors: bool,
}

const OPTIONS: Options = Options {
    dom_nest: true,
    reg_vars: true,
    lane_guards: true,
    mip_views: true,
    known_active: true,
    pkrtz_rtz: true,
    sgpr_ubo: 1,
    early_auto: true,
    cmp_emulate: true,
    push_descriptors: true,
};

/// What the device gives the options (its features and limits, as the process's Vulkan context holds them).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceFacts {
    pub barycentric: bool,
    pub bary_gs: bool,
    pub robust2_null: bool,
    pub subgroup_partitioned: bool,
    pub max_push: u32,
    /// The engine's write-back switches (`DS_RESIDENT=2` or front end 2, `tune write_marks`, `mark_touch`, `DS_C5`,
    /// `DS_MARKS_PART`): the process's own configuration, the same the game's translations follow.
    pub marks: bool,
    pub marks_untouched: bool,
    pub touch_test: bool,
    pub marks_part: bool,
    pub marks_held: bool,
}

impl DeviceFacts {
    /// From the process's Vulkan context (all off before it exists).
    pub fn of_device() -> DeviceFacts {
        let marks = (crate::gpu::resident::mirror_wanted() || crate::gpu::fe2::wanted()) && crate::gpu::tune::write_marks();
        let part_off = std::env::var("DS_MARKS_PART").ok().as_deref() == Some("0");
        let partitioned = crate::gpu::vk::subgroup_partitioned();
        let marks_part = marks && partitioned && !part_off;
        let engine = DeviceFacts {
            marks,
            marks_untouched: !crate::gpu::tune::mark_touch(),
            touch_test: marks && crate::gpu::fe2::wanted(),
            marks_part,
            marks_held: marks && crate::gpu::fe2::c5_wanted(),
            ..DeviceFacts::default()
        };
        match crate::gpu::vk::try_ctx() {
            Some(c) => DeviceFacts {
                barycentric: c.barycentric,
                bary_gs: c.bary_gs,
                robust2_null: c.robust2_null,
                subgroup_partitioned: partitioned,
                max_push: c.max_push,
                ..engine
            },
            None => engine,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Programs, plans, translations
// ---------------------------------------------------------------------------------------------

/// A stage's program as read through the arena: its words up to the last instruction (`program_extent`), their
/// content hash (the store key's half) and the decoded instructions.
pub struct Code {
    pub hash: u64,
    pub words: Vec<u32>,
    pub insts: Vec<rdna::Inst>,
}

/// What the plan of a program is asked for besides the plan.
struct Planned {
    plan: Arc<Plan>,
    /// `format_resources`: the buffers whose V# format and swizzle the translation reads.
    formats: u64,
    /// The image resources depth-comparison sampling instructions use.
    compared: u64,
}

/// Why a stage did not prepare: the draw's refusal name and the detail (the old core's text is gone: the detail names
/// the branch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refuse {
    pub name: &'static str,
    pub detail: &'static str,
}

fn failed(detail: &'static str) -> Refuse {
    Refuse { name: refusal::STAGE_PREPARE_FAILED, detail }
}

/// A read the arena refused: a word the save does not prove is refused (`stage_prepare_failed`, detail
/// `desc_not_proven`: the old preparation read the process's memory whatever the save proved of it), any other cause is a stage that did not
/// prepare.
fn refused(w: Why) -> Refuse {
    if w.verdict == cs_refusal::DESC_NOT_PROVEN {
        failed(cs_refusal::DESC_NOT_PROVEN)
    } else if w.verdict == cs_refusal::DESC_UNRESOLVED {
        failed("resource_dword_unresolvable")
    } else {
        failed(w.verdict)
    }
}

/// One prepared stage.
pub struct NativeStage {
    pub code: Arc<Code>,
    pub tr: Arc<Translated>,
    pub resources: Vec<Resolved>,
    pub reads: Vec<(u64, u64)>,
    pub sgpr_data: Vec<u32>,
}

impl StageView for NativeStage {
    fn insts(&self) -> &[rdna::Inst] {
        &self.code.insts
    }
    fn code_hash(&self) -> u64 {
        self.code.hash
    }
    fn spec(&self) -> &Spec {
        &self.tr.spec
    }
    fn output(&self) -> &Output {
        &self.tr.out
    }
    fn plan(&self) -> &Plan {
        &self.tr.plan
    }
    fn translation_key(&self) -> u64 {
        self.tr.key
    }
}

impl NativeStage {
    pub fn io(&self) -> StageIo {
        StageIo::build(&self.code.insts, &self.tr, self.code.hash, self.resources.clone(), self.reads.clone(), self.sgpr_data.clone())
    }
}

/// Whether the descriptors of these stages fit a push layout: the engine's switch and the device's limit
/// (`maxPushDescriptors`, VkPhysicalDevicePushDescriptorPropertiesKHR).
pub fn push_fits(outs: &[&Output]) -> bool {
    OPTIONS.push_descriptors && outs.iter().map(|o| layout::descriptor_total(o, false)).sum::<u32>() <= DeviceFacts::of_device().max_push
}

/// The image resources (a bit each) that depth-comparison sampling instructions use: only for them does the
/// translation depend on whether the image is a depth view. (`image_sample_c*` and `image_gather4_c*`, not
/// `image_get_lod`.)
fn compared_images(insts: &[rdna::Inst], plan: &Plan) -> u64 {
    let mut mask = 0u64;
    for i in insts {
        let Some(name) = i.name() else { continue };
        if name == "image_get_lod" || !(name.starts_with("image_sample") || name.starts_with("image_gather4")) {
            continue;
        }
        let has_c = name.trim_start_matches("image_sample").trim_start_matches("image_gather4").split('_').any(|m| m == "c");
        if let (true, Some(&(ri, _))) = (has_c, plan.inst_res.get(&i.pc)) {
            if ri < 64 {
                mask |= 1 << ri;
            }
        }
    }
    mask
}

/// The translation's record (output, plan, key, the resources its atomics use, the spec it was made for).
fn translated(insts: &[rdna::Inst], out: Output, plan: &Arc<Plan>, plan_key: u64, spec_hash: u64, spec: Spec) -> Translated {
    let mut atomic_res: Vec<usize> = insts
        .iter()
        .filter(|i| i.name().is_some_and(|n| n.starts_with("buffer_atomic_") || n.starts_with("global_atomic_")))
        .filter_map(|i| plan.inst_res.get(&i.pc).map(|r| r.0))
        .collect();
    atomic_res.sort_unstable();
    atomic_res.dedup();
    Translated { out, plan: Arc::clone(plan), key: plan_key ^ spec_hash.rotate_left(1), atomic_res, spec, derived: std::sync::OnceLock::new() }
}

// ---------------------------------------------------------------------------------------------
// The book of what the lane learned across draws
// ---------------------------------------------------------------------------------------------

/// What a draw's shared key is made from besides the stages' code and headers: the translations, the shader objects,
/// the rect-list bit, the vertex form, and the registers `fromsave` reads for the pixel inputs (SPI_PS_IN_CONTROL and
/// the controls it counts).
#[derive(PartialEq, Eq, Hash)]
struct KeyInputs {
    rect_list: bool,
    instance_slot: Option<u8>,
    vertex: (u64, u64, Option<u64>),
    pixel: Option<(u64, u64, Option<u64>)>,
    in_control: u32,
    controls: Vec<u32>,
}

/// The shader objects found beside stage code, the keys made, and the code hashes seen (shared by the native stages
/// and the test-only comparison's old preparation).
#[derive(Default)]
pub struct Book {
    /// Stage addresses whose shader object was registered, with the start-instance slot of the shader object found
    /// next to the code and its address and stage kind.
    registered: HashMap<u64, (Instance, Option<(u64, u8)>)>,
    /// The keys made so far, by everything the key is made from.
    keys: HashMap<KeyInputs, Result<u64, &'static str>>,
    /// The code hash each stage address had when first prepared, and the frame of the session it was.
    seen: HashMap<u64, (u64, u64)>,
    /// The frame of the session (0 for the first).
    pub frame: u64,
}

impl Book {
    /// Registers the shader object laid out after a stage's code, as the game's own registration did and as the store
    /// input's walk did (`census::locate_header`): the program's size is then the registered one, which is what the
    /// stage's code hash covers (and so what the store's `GraphicsKey` holds). A stage without a header next to its
    /// code (the eboot's) stays unregistered.
    pub fn register(&mut self, addr: u64) -> (Instance, Option<(u64, u8)>) {
        if addr == 0 {
            return (Instance::Unread, None);
        }
        *self.registered.entry(addr).or_insert_with(|| match super::census::locate_header(addr) {
            Some((h, kind, _)) => {
                let rd = |a: u64| -> Option<u32> { crate::mem::readable(a, 4).then(|| unsafe { std::ptr::read_unaligned(a as *const u32) }) };
                (instance_of_header(h, kind, &rd), Some((h, kind)))
            }
            None => (Instance::Unread, None),
        })
    }

    pub fn note_code(&mut self, addr: u64, hash: u64) -> Result<(), &'static str> {
        let seen = self.seen.get(&addr).copied();
        if code_changed(seen, hash, self.frame) {
            return Err(refusal::STAGE_CODE_CHANGED);
        }
        self.seen.entry(addr).or_insert((hash, self.frame));
        Ok(())
    }

    /// The draw's shared key, from the stages it prepared and the shader objects found beside their code.
    #[allow(clippy::too_many_arguments)]
    pub fn shared_key(
        &mut self, push_fits: PushFits, regs: &Regs, vs: &dyn StageView, ps: Option<&dyn StageView>, vs_header: Option<(u64, u8)>,
        ps_header: Option<(u64, u8)>, instance_slot: Option<u8>,
    ) -> Result<u64, &'static str> {
        // A shader object of another stage kind beside the code would be a different program: it has no record.
        if vs_header.is_some_and(|(_, kind)| kind != 2) || ps_header.is_some_and(|(_, kind)| kind != 1) {
            return Err("store_miss");
        }
        let unset = |v: u32| if v == super::census::UNSET { 0 } else { v };
        let ctx = |index: u32| unset(regs.ctx.get(index as usize).copied().unwrap_or(0));
        let prim = regs.uc.get(VGT_PRIMITIVE_TYPE).copied().unwrap_or(0);
        let in_control = ctx(0x1b6);
        let inputs = KeyInputs {
            rect_list: prim & 0x3F == 0x11,
            instance_slot,
            vertex: (vs.code_hash(), vs.translation_key(), vs_header.map(|h| h.0)),
            pixel: ps.map(|p| (p.code_hash(), p.translation_key(), ps_header.map(|h| h.0))),
            in_control,
            controls: (0..(in_control & 0x3f).min(32)).map(|i| ctx(0x191 + i)).collect(),
        };
        if let Some(found) = self.keys.get(&inputs) {
            return *found;
        }
        let made = fromsave::shared_key_with(
            push_fits, prim, &Stage { prepared: vs, header: vs_header.map(|h| h.0) },
            ps.map(|prepared| Stage { prepared, header: ps_header.map(|h| h.0) }).as_ref(), &ctx, instance_slot,
        );
        self.keys.insert(inputs, made);
        made
    }

    pub fn begin_frame(&mut self) {
        self.frame += 1;
    }
}

// ---------------------------------------------------------------------------------------------
// The decode
// ---------------------------------------------------------------------------------------------

/// The native stage preparation over the walk's registers and the arena.
pub struct NativeStages {
    /// The replay uses the shared store: each draw gets its keys (`StagePair::key`, `StagePair::key_indirect`).
    pub shared_keys: bool,
    book: Book,
    device: DeviceFacts,
    /// The game's own shader-object registrations: a program's size is what its `sceAgcCreateShader` call gave.
    registry: Arc<dyn ProgramRegistry>,
    /// Programs by address, read this frame (the arena holds the frame's words; the next frame reads again).
    code: HashMap<u64, Result<Arc<Code>, &'static str>>,
    /// Programs by content hash (decoding is kept across frames: the hash proves the words).
    decoded: HashMap<u64, Arc<Code>>,
    plans: HashMap<(u64, u16, u16), Result<Arc<Planned>, &'static str>>,
    translations: HashMap<(u64, u64), Vec<Arc<Translated>>>,
    /// Words the decode reads, in order (address, bytes): one stage's.
    log: RefCell<Vec<(u64, u64)>>,
    /// The unrun book a draw's reads are not asked (`Guest::log`); the lane checks the logged ranges itself.
    none: Unrun,
    /// The detail of the last refusal.
    pub last_error: Option<&'static str>,
}

impl Default for NativeStages {
    fn default() -> Self {
        NativeStages::new(false)
    }
}

impl NativeStages {
    pub fn new(shared_keys: bool) -> NativeStages {
        NativeStages::with_device(shared_keys, DeviceFacts::of_device())
    }

    pub fn with_device(shared_keys: bool, device: DeviceFacts) -> NativeStages {
        NativeStages::with_registry(shared_keys, device, Arc::new(AgcRegistry))
    }

    pub fn with_registry(shared_keys: bool, device: DeviceFacts, registry: Arc<dyn ProgramRegistry>) -> NativeStages {
        NativeStages {
            shared_keys,
            book: Book::default(),
            device,
            registry,
            code: HashMap::new(),
            decoded: HashMap::new(),
            plans: HashMap::new(),
            translations: HashMap::new(),
            log: RefCell::new(Vec::new()),
            none: Unrun::default(),
            last_error: None,
        }
    }

    /// The program at `addr`, read through the arena: the registered size's words, cut at the last decoded
    /// instruction (`program_extent`).
    fn program(&mut self, mem: &StageMem<'_>, addr: u64) -> Result<Arc<Code>, Refuse> {
        if let Some(found) = self.code.get(&addr) {
            return found.clone().map_err(failed);
        }
        let made = self.read_program(mem, addr);
        self.code.insert(addr, made.clone());
        made.map_err(failed)
    }

    fn read_program(&mut self, mem: &StageMem<'_>, addr: u64) -> Result<Arc<Code>, &'static str> {
        // A registered program has the size its `sceAgcCreateShader` call gave (the compute lane's `hash_program`
        // takes it the same way). An address no registration names is read to its first s_endpgm, which is proven to
        // be the program's end only where no branch leaves that prefix (`closed_prefix`).
        let words = match self.registry.lookup(addr) {
            Lookup::Registered { size, .. } => {
                if size < 4 {
                    return Err(cs_refusal::PGM_UNREADABLE);
                }
                let mut bytes = vec![0u8; size];
                if mem.arena.read(GuestRange { base: addr, len: size as u64 }, &mut bytes).is_err() {
                    return Err(cs_refusal::PGM_UNREADABLE);
                }
                let words: Vec<u32> = bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
                let n = program_extent(&words)?;
                words[..n].to_vec()
            }
            Lookup::Moving => return Err(cs_refusal::PGM_REGISTRATION_MOVED),
            Lookup::Absent => Self::unregistered_words(mem.arena, addr)?,
        };
        let hash = content_hash(&words);
        if let Some(known) = self.decoded.get(&hash) {
            return Ok(known.clone());
        }
        let insts = rdna::decode_program(&words).map_err(|_| cs_refusal::PGM_UNDECODABLE)?;
        let code = Arc::new(Code { hash, words, insts });
        self.decoded.insert(hash, code.clone());
        Ok(code)
    }

    /// The words of an unregistered program: up to and including its first s_endpgm instruction, when no branch
    /// leaves them (nothing after it can run) and none is indirect.
    fn unregistered_words(arena: &dyn Arena, addr: u64) -> Result<Vec<u32>, &'static str> {
        let mut tried = 0u64;
        for len in compute::CODE_READS {
            let mut bytes = vec![0u8; len as usize];
            if arena.read(GuestRange { base: addr, len }, &mut bytes).is_err() {
                match compute::read_prefix(arena, addr, len) {
                    Some(b) if b.len() as u64 > tried => bytes = b,
                    _ => continue,
                }
            }
            tried = bytes.len() as u64;
            let words: Vec<u32> = bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
            for (i, _) in words.iter().enumerate().filter(|(_, w)| **w == END_PGM) {
                // Decoded from the start, the word must be an instruction of its own (not a literal) and the last one.
                let Ok(insts) = rdna::decode_program(&words[..=i]) else { continue };
                if !insts.last().is_some_and(|l| l.is_endpgm() && l.pc as usize == 4 * i) {
                    continue;
                }
                return if closed_prefix(&insts) { Ok(words[..=i].to_vec()) } else { Err(cs_refusal::PGM_UNREGISTERED) };
            }
        }
        Err(cs_refusal::PGM_UNREGISTERED)
    }

    fn plan(&mut self, code: &Code, user_sgprs: u16, user_base: u16) -> Result<Arc<Planned>, Refuse> {
        let key = (code.hash, user_sgprs, user_base);
        if let Some(found) = self.plans.get(&key) {
            return found.clone().map_err(failed);
        }
        let plan = rdna::analysis::analyze_opts(&code.insts, user_sgprs, user_base, false);
        let made = if plan.errors.is_empty() {
            let formats = if plan.resources.iter().any(|r| r.kind == ResKind::Buffer) { crate::gpu::desc::format_resources(&code.insts, &plan) } else { 0 };
            let compared = compared_images(&code.insts, &plan);
            Ok(Arc::new(Planned { plan: Arc::new(plan), formats, compared }))
        } else {
            Err("plan_errors")
        };
        self.plans.insert(key, made.clone());
        made.map_err(failed)
    }

    /// The translator's spec of the vertex (NGG) stage from the registers (the part before its resources).
    fn vertex_spec(&self, regs: &Regs, base_instance: Option<u16>) -> Spec {
        let stages = targets::ctx(regs, VGT_SHADER_STAGES_EN);
        let rsrc2 = sh(regs, GS_RSRC2);
        let mut spec = self.common_spec(StageKind::Vertex);
        spec.user_sgprs = user_count(rsrc2);
        spec.user_base = NGG_USER_BASE;
        spec.wave64 = (stages >> 22) & 1 == 0;
        spec.base_instance_sgpr = base_instance.map(|k| NGG_USER_BASE + k);
        spec
    }

    /// The pixel stage's spec from the registers. A pixel input or an MRT the registers give in a form the cited
    /// sources do not define is refused.
    fn pixel_spec(&self, regs: &Regs) -> Result<Spec, Refuse> {
        let ctx = |a: u32| targets::ctx(regs, a);
        let rsrc2 = sh(regs, PS_RSRC2);
        let in_control = ctx(SPI_PS_IN_CONTROL);
        let mut spec = self.common_spec(StageKind::Fragment);
        spec.user_sgprs = user_count(rsrc2);
        spec.user_base = 0;
        spec.wave64 = (in_control >> 15) & 1 == 0;
        spec.ps_input_addr = ctx(SPI_PS_INPUT_ADDR);
        spec.barycentric = self.device.barycentric;
        spec.bary_gs = self.device.bary_gs;
        spec.binding_base = PS_BINDING_BASE;
        for n in 0..(in_control & 0x3F).min(32) {
            let c = ctx(SPI_PS_INPUT_CNTL_0 + 4 * n);
            let off = c & 0x3F;
            if off > 0x20 {
                return Err(failed("ps_input_offset"));
            }
            spec.ps_inputs.push(PsInput { param: (off & 0x1F) as u8, flat: (c >> 10) & 1 != 0, default: (off == 0x20).then_some(((c >> 8) & 3) as u8) });
        }
        let col = ctx(SPI_SHADER_COL_FORMAT);
        for (m, slot) in spec.mrt.iter_mut().enumerate() {
            let info = ctx(CB_COLOR0_INFO + CB_COLOR_STRIDE * m as u32);
            let class = match (info >> 8) & 7 {
                4 => 2,
                5 => 1,
                _ => 0,
            };
            *slot = MrtSpec { export_format: ((col >> (4 * m)) & 0xF) as u8, class };
        }
        spec.early_tests = ctx(DB_SHADER_CONTROL) & (1 << 12) != 0;
        spec.early_ok = early_ok(&ctx);
        Ok(spec)
    }

    /// The fields every graphics stage's spec has from the engine's options and the device alone.
    fn common_spec(&self, stage: StageKind) -> Spec {
        let o = &OPTIONS;
        let marks = self.device.marks;
        Spec {
            stage,
            user_sgprs: 0,
            user_base: 0,
            code_base: 0,
            wave64: false,
            ps_input_addr: 0,
            ps_inputs: Vec::new(),
            barycentric: false,
            bary_gs: false,
            mrt: [MrtSpec::default(); 8],
            cs_local_size: [1, 1, 1],
            cs_rsrc2: 0,
            resources: Vec::new(),
            binding_base: 0,
            probe: None,
            dump: None,
            force_dispatcher: false,
            dispatcher_for_loops: false,
            dom_nest: o.dom_nest,
            reg_vars: o.reg_vars,
            lane_guards: o.lane_guards,
            mip_views: o.mip_views,
            lod_stats: false,
            lod_lean: false,
            early_tests: false,
            early_ok: false,
            per_lane: false,
            lane_votes: false,
            lockstep_off: false,
            sg_waves: false,
            sg_appends: false,
            known_active: o.known_active,
            hw_bounds: self.device.robust2_null,
            base_instance_sgpr: None,
            sgpr_pc: None,
            addresses: false,
            batched: false,
            write_marks: marks,
            marks_untouched: self.device.marks_untouched,
            touch_test: self.device.touch_test,
            pkrtz_rtz: o.pkrtz_rtz,
            bindless: false,
            mark_twice: false,
            touch_twice: false,
            part_twice: false,
            dep_loads: false,
            marks_part: self.device.marks_part,
            marks_held: self.device.marks_held,
            sgpr_ubo: o.sgpr_ubo,
            gpu_loads: 0,
            gpu_res: 0,
            pt_linear: false,
            outlier: None,
        }
    }

    /// One stage: its program, plan, resources, translation and SGPR data block.
    fn stage(&mut self, kind: StageKind, regs: &Regs, mem: &StageMem<'_>, addr: u64, base_instance: Option<u16>) -> Result<NativeStage, Refuse> {
        let (mut spec, user_data) = match kind {
            StageKind::Vertex => (self.vertex_spec(regs, base_instance), GS_USER_DATA),
            _ => (self.pixel_spec(regs)?, PS_USER_DATA),
        };
        let user: [u32; 32] = std::array::from_fn(|i| sh(regs, user_data + i as u32));
        let code = self.program(mem, addr)?;
        let planned = self.plan(&code, spec.user_sgprs, spec.user_base)?;
        let plan = &planned.plan;
        self.log.borrow_mut().clear();
        let resources = {
            let guest = Guest { arena: mem.arena, written: &[], stale: &Default::default(), unrun: Some(&self.none), blanket: false, log: Some(&self.log), sub: None };
            self.resolve(&guest, mem, &code, &planned, &user, addr, &mut spec)?
        };
        let tr = self.translation(&code, plan, spec)?;
        let sgpr_data = {
            let guest = Guest { arena: mem.arena, written: &[], stale: &Default::default(), unrun: Some(&self.none), blanket: false, log: Some(&self.log), sub: None };
            Self::sgpr_block(&guest, &tr, &resources, &user, addr)?
        };
        let reads = std::mem::take(&mut *self.log.borrow_mut());
        Ok(NativeStage { code, tr, resources, reads, sgpr_data })
    }

    /// The descriptors of the plan's resources, read through the arena, and their specs.
    #[allow(clippy::too_many_arguments)]
    fn resolve(&self, guest: &Guest<'_>, mem: &StageMem<'_>, code: &Code, planned: &Planned, user: &[u32; 32], addr: u64, spec: &mut Spec) -> Result<Vec<Resolved>, Refuse> {
        let plan = &planned.plan;
        let mut resources = Vec::with_capacity(plan.resources.len());
        spec.resources.clear();
        spec.resources.reserve(plan.resources.len());
        for (i, res) in plan.resources.iter().enumerate() {
            let mut w = [0u32; 8];
            for (k, p) in res.dwords.iter().take(8).enumerate() {
                w[k] = guest.prov(p, user, addr).map_err(refused)?;
            }
            match res.kind {
                ResKind::Buffer => {
                    let v = Vsharp::decode(&w);
                    spec.resources.push(compute::buffer_spec(planned.formats & (1 << i.min(63)) != 0, &v));
                    resources.push(Resolved::Buffer(v));
                }
                ResKind::Global => {
                    spec.resources.push(ResSpec::Global);
                    resources.push(Resolved::Global(u64::from(w[0]) | (u64::from(w[1]) << 32), res.extent.map(u64::from)));
                }
                ResKind::Image => {
                    let t = Tsharp::decode(&w);
                    let dim = ImageDim::from_type(t.ty, t.depth).ok_or(failed("image_type_unknown"))?;
                    // `depth` is decided below for the images comparisons sample.
                    spec.resources.push(ResSpec::Image { dim, class: compute::num_class(t.format), depth: !OPTIONS.cmp_emulate });
                    resources.push(Resolved::Image(t));
                }
                ResKind::Sampler => {
                    spec.resources.push(ResSpec::Sampler);
                    resources.push(Resolved::Sampler([w[0], w[1], w[2], w[3]]));
                }
                ResKind::ImageTable => {
                    // Entries of 32 bytes (T#s) from the table's base: a V#'s range, or from a pointer (a T#-sized
                    // s_load at a run-time offset) as many as the analysis saw loaded at constant offsets, else up
                    // to the first entry that is no usable T# (at most 32: the title's waterfall loops select
                    // entries by a 32-bit mask).
                    let len = u64::from(translate::IMAGE_TABLE_LEN);
                    let (tbase, n, stop) = if res.dwords.len() == 2 {
                        let b = u64::from(w[0]) | (u64::from(w[1]) << 32);
                        match res.extent {
                            Some(e) => (b, (u64::from(e) / 32).min(len), false),
                            None => (b, 32.min(len), true),
                        }
                    } else {
                        let v = Vsharp::decode(&w);
                        (v.base, (v.extent() / 32).min(len), false)
                    };
                    let mut entries = Vec::with_capacity(n as usize);
                    let mut first: Option<(ImageDim, u16)> = None;
                    for k in 0..n {
                        let a = tbase + 32 * k;
                        let mut d = [0u32; 8];
                        let mut ok = true;
                        for (j, dw) in d.iter_mut().enumerate() {
                            match guest.word(a + 4 * j as u64) {
                                Ok(v) => *dw = v,
                                Err(why) if why.verdict == cs_refusal::DESC_NOT_PROVEN => return Err(refused(why)),
                                Err(_) => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        let t = Tsharp::decode(&d);
                        let dim = ImageDim::from_type(t.ty, t.depth);
                        let usable = ok && t.base != 0 && crate::gpu::images::vk_format(t.format).is_some() && dim.is_some() && first.is_none_or(|(fd, _)| Some(fd) == dim);
                        if !usable && stop {
                            break;
                        }
                        if usable && first.is_none() {
                            first = Some((dim.unwrap(), t.format));
                        }
                        entries.push(usable.then_some(t));
                    }
                    let (dim, format) = first.ok_or(failed("image_table_unusable"))?;
                    spec.resources.push(ResSpec::Image { dim, class: compute::num_class(format), depth: false });
                    resources.push(Resolved::ImageTable(entries));
                }
            }
        }
        // Depth views keep the hardware comparison, colour views emulate it: for the images comparison instructions
        // sample (the others' translation does not depend on it). A view is a depth view when a command of the frame
        // wrote or an earlier frame left a depth surface at its base.
        if OPTIONS.cmp_emulate && planned.compared != 0 {
            for (i, (r, s)) in resources.iter().zip(spec.resources.iter_mut()).enumerate() {
                if let (Resolved::Image(t), ResSpec::Image { depth, .. }) = (r, s) {
                    if i < 64 && planned.compared & (1 << i) != 0 {
                        // (No surface held at the base: the store makes the texture a colour image from its T#.)
                        *depth = mem.images.held(t.base).is_some_and(|surface| crate::gpu::images::is_depth(surface.format));
                    }
                }
            }
        }
        let _ = code;
        Ok(resources)
    }

    /// The translation of `code` under `spec`, made once per (program, spec): found by the spec's hash, then by full
    /// comparison.
    fn translation(&mut self, code: &Code, plan: &Arc<Plan>, spec: Spec) -> Result<Arc<Translated>, Refuse> {
        let spec_hash = {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            spec.hash(&mut h);
            h.finish()
        };
        if let Some(found) = self.translations.get(&(code.hash, spec_hash)).and_then(|v| v.iter().find(|t| t.spec == spec)) {
            return Ok(found.clone());
        }
        let out = translate::translate(&code.insts, plan, &spec).map_err(|_| failed("translate_failed"))?;
        let plan_key = code.hash ^ u64::from(spec.user_sgprs) << 48 ^ u64::from(spec.user_base) << 56;
        let made = Arc::new(translated(&code.insts, out, plan, plan_key, spec_hash, spec));
        self.translations.entry((code.hash, spec_hash)).or_default().push(made.clone());
        Ok(made)
    }

    /// The stage's SGPR data block: the user data, the scalar loads as read, the resource info blocks (their index
    /// range unchecked until the draw places them), the program's address.
    fn sgpr_block(guest: &Guest<'_>, tr: &Translated, resources: &[Resolved], user: &[u32; 32], addr: u64) -> Result<Vec<u32>, Refuse> {
        let plan = &tr.plan;
        let mut data = Vec::with_capacity((translate::sgpr_data_dwords(plan) as usize).max(translate::SGPR_DATA_USER as usize));
        data.extend_from_slice(user);
        data.resize(translate::SGPR_DATA_USER as usize, 0);
        for l in &plan.loads {
            let start = data.len();
            data.resize(start + l.dwords as usize, 0);
            // A load whose pointer chain does not resolve stays zero (the shader never reads what its own pointer
            // did not name); a word the save does not prove is refused.
            let Ok(base) = guest.ptr(&l.ptr, user, addr) else { continue };
            for k in 0..l.dwords as usize {
                match guest.word(base + u64::from(l.offset) + 4 * k as u64) {
                    Ok(v) => data[start + k] = v,
                    Err(why) if why.verdict == cs_refusal::DESC_NOT_PROVEN => return Err(refused(why)),
                    Err(_) => {}
                }
            }
        }
        data.resize(translate::sgpr_data_dwords(plan) as usize, 0);
        let cb = translate::code_base_offset(plan) as usize;
        data[cb] = addr as u32;
        data[cb + 1] = (addr >> 32) as u32;
        let ri = translate::res_info_offset(plan) as usize;
        for k in 0..plan.resources.len() {
            data[ri + translate::RES_INFO_DWORDS as usize * k + 3] = u32::MAX;
        }
        let _ = resources;
        Ok(data)
    }

    /// The start-instance form of the vertex stage (an indirect draw's): the same stage with user SGPR `slot` taking
    /// the start instance.
    fn indirect_vertex(&mut self, regs: &Regs, mem: &StageMem<'_>, addr: u64, slot: u8) -> Result<NativeStage, Refuse> {
        self.stage(StageKind::Vertex, regs, mem, addr, Some(u16::from(slot)))
    }

    /// Prepares the draw's stages (`Stages::prepare`), with the cause of a refusal in `last_error`.
    pub fn prepare_stages(&mut self, regs: &Regs, mem: &StageMem<'_>) -> Result<(StagePair, Option<NativeStage>, Option<NativeStage>), &'static str> {
        let vs_addr = program_addr(sh(regs, ES_PGM_LO), sh(regs, ES_PGM_HI));
        let ps_addr = program_addr(sh(regs, PS_PGM_LO), sh(regs, PS_PGM_HI));
        let (instance, vs_header) = self.book.register(vs_addr);
        let (_, ps_header) = self.book.register(ps_addr);
        let fail = |this: &mut Self, r: Refuse| {
            this.last_error = Some(r.detail);
            r.name
        };
        let vs = self.stage(StageKind::Vertex, regs, mem, vs_addr, None).map_err(|r| fail(self, r))?;
        let ps = if ps_addr != 0 { Some(self.stage(StageKind::Fragment, regs, mem, ps_addr, None).map_err(|r| fail(self, r))?) } else { None };
        self.book.note_code(vs_addr, vs.code.hash)?;
        if let Some(p) = &ps {
            self.book.note_code(ps_addr, p.code.hash)?;
        }
        let (key, key_indirect) = if self.shared_keys {
            let ps_view = ps.as_ref().map(|p| p as &dyn StageView);
            let plain = self.book.shared_key(push_fits, regs, &vs, ps_view, vs_header, ps_header, None);
            // An indirect draw asks for the base-instance form of the vertex stage (the slot its header names).
            let indirect = match instance {
                Instance::Slot(slot) => Some(match self.indirect_vertex(regs, mem, vs_addr, slot) {
                    Ok(based) => self.book.shared_key(push_fits, regs, &based, ps_view, vs_header, ps_header, Some(slot)),
                    Err(r) => {
                        self.last_error = Some(r.detail);
                        Err(refusal::STAGE_PREPARE_FAILED)
                    }
                }),
                Instance::NoSlot | Instance::Unread => None,
            };
            (Some(plain), indirect)
        } else {
            (None, None)
        };
        let pair = StagePair { vertex: vs.io(), pixel: ps.as_ref().map(NativeStage::io), instance, header: vs_header.map(|h| h.0), key, key_indirect };
        Ok((pair, Some(vs), ps))
    }
}

impl Stages for NativeStages {
    fn prepare(&mut self, regs: &Regs, mem: &StageMem<'_>) -> Result<StagePair, &'static str> {
        self.prepare_stages(regs, mem).map(|(pair, ..)| pair)
    }

    fn begin_frame(&mut self) {
        self.book.begin_frame();
        self.code.clear();
        // A plan that failed was judged on the memory of its frame: the next frame judges its own.
        self.plans.retain(|_, p| p.is_ok());
    }
}

fn sh(regs: &Regs, i: u32) -> u32 {
    regs.sh.get(i as usize).copied().unwrap_or(0)
}

/// Whether the draw's state lets the depth and stencil tests run before a pixel program that writes no memory
/// (`Spec::early_ok`): it exports no depth, stencil or coverage (`DB_SHADER_CONTROL` bits 0 to 2 and 7 to 8), and it
/// cannot kill (`KILL_ENABLE` clear, no `ALPHA_TO_MASK_ENABLE`) or the draw writes neither depth nor stencil.
fn early_ok(ctx: &dyn Fn(u32) -> u32) -> bool {
    let dsc = ctx(DB_SHADER_CONTROL);
    let dctl = ctx(DB_DEPTH_CONTROL);
    let z_write = dctl & 6 == 6;
    let s_write = dctl & 1 != 0 && (ctx(DB_STENCILREFMASK) | ctx(DB_STENCILREFMASK_BF)) & 0x00FF_0000 != 0 && ctx(DB_STENCIL_CONTROL) & 0xFF_FFFF != 0;
    let exports = dsc & (0x7 | 0x3 << 7) != 0;
    let may_kill = dsc & (1 << 6) != 0 || ctx(DB_ALPHA_TO_MASK) & 1 != 0;
    OPTIONS.early_auto && !exports && (!may_kill || !(z_write || s_write))
}

#[allow(dead_code)]
const _: NumClass = NumClass::Float;

#[cfg(test)]
mod tests {
    use super::*;

    struct Words(Vec<u32>);

    impl Arena for Words {
        fn locate(&self, _: GuestRange) -> Result<crate::gpu::native_frame::issue::seam::BufRef, &'static str> {
            Err("arena_gap")
        }
        fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
            let end = r.base + r.len;
            if end > 4 * self.0.len() as u64 {
                return Err("arena_gap");
            }
            for (k, b) in out.iter_mut().enumerate() {
                let at = r.base as usize + k;
                *b = self.0[at / 4].to_le_bytes()[at % 4];
            }
            Ok(())
        }
        fn save_hole(&self, _: GuestRange) -> Option<&str> {
            None
        }
    }

    const NOP: u32 = 0xBF80_0000;
    const BRANCH_PLUS_1: u32 = 0xBF82_0001;

    /// Where it must change nothing: a program that ends at its first s_endpgm with nothing branching out of it keeps
    /// exactly those words, whatever follows.
    #[test]
    fn unregistered_program_ends_at_its_first_endpgm() {
        let arena = Words(vec![NOP, END_PGM, NOP, END_PGM]);
        // (The arena holds less than the smallest read: the longest prefix that reads is used.)
        assert_eq!(NativeStages::unregistered_words(&arena, 0), Ok(vec![NOP, END_PGM]));
    }

    /// Where the change matters: a branch that lands beyond the first s_endpgm means the program goes on, so its end is
    /// not proven and the program is refused.
    #[test]
    fn unregistered_program_with_a_branch_past_its_first_endpgm_is_refused() {
        let arena = Words(vec![BRANCH_PLUS_1, END_PGM, NOP, END_PGM]);
        assert_eq!(NativeStages::unregistered_words(&arena, 0), Err(cs_refusal::PGM_UNREGISTERED));
    }

    /// The draw lane's stage decode reads no process memory and calls none of the old core's preparation.
    #[test]
    fn the_draw_lane_has_no_old_core_calls() {
        let production = |src: &'static str| src.split("#[cfg(test)]").next().unwrap().to_string();
        for (name, src) in [("stagedecode", include_str!("stagedecode.rs")), ("draw", include_str!("draw.rs")), ("guest", include_str!("guest.rs"))] {
            let src = production(src);
            for banned in ["shaders::prepare_ngg", "shaders::prepare_ps", "OldStages", "guest_readable", "read_volatile"] {
                assert!(!src.contains(banned), "{name} names {banned}");
            }
        }
    }
}
