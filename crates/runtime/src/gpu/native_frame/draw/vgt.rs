//! The vertex-grouper, geometry-engine and input-assembly state a draw is made under (round R9 of the coverage list).
//!
//! The game's draws run the vertex stage as the one merged NGG stage (`stagedecode`: the ES program register) with the hardware
//! generating the primitives (`PRIMGEN_PASSTHRU_EN`), then the pixel stage. Vulkan has no counterpart of the registers that
//! choose and size the hardware stages in front of the rasterizer: AMD's own Vulkan driver (PAL, `gfx9GraphicsPipeline.cpp`,
//! `gfx9Device.cpp`) takes `VGT_SHADER_STAGES_EN`, `VGT_GS_MODE`, `VGT_GS_ONCHIP_CNTL`, `VGT_TF_PARAM`, `VGT_LS_HS_CONFIG`,
//! `VGT_GS_*ITEMSIZE`, `VGT_REUSE_OFF`, `VGT_DRAW_PAYLOAD_CNTL`, `VGT_STRMOUT_BUFFER_CONFIG`, `IA_MULTI_VGT_PARAM` from the
//! compiled pipeline's own register list (`registers.HasEntry(...)`, `AbiRegisters::...`), sets `GE_STEREO_CNTL` to 0 (mono) and
//! computes `GE_PC_ALLOC` from its own settings and the shader-engine count, and never takes any of them from the API's draw state.
//! A native engine therefore decides what each field means, and this file is that decision for every row
//! of round R9:
//!
//! * **Acts**: the field changes what is drawn and the engine has the form for exactly the values listed (the stage fields of
//!   `VGT_SHADER_STAGES_EN`, the primitive class of `VGT_GS_OUT_PRIM_TYPE`): any other value refuses by name.
//! * **Identity**: the vertex index clamp and offset admit the full unsigned range and add zero (`INDEX_IDENTITY`).
//! * **Zero**: the field is a feature switch, a stream-out or other index state, a register the command processor itself writes while
//!   it runs a draw packet, or a stage's configuration that no source defines: the saves never write it (it is 0 in every draw of
//!   every save), no cited source gives a nonzero value a meaning the engine can draw, so a nonzero value refuses by name
//!   (`vgt_state_unproven:<register>`). Zero is not "proved harmless" here: it is the value every saved draw carries.
//! * **Any, counted** (`ANY_COUNTED`): the legacy grouper and enhancement registers and the registers the command processor writes itself
//!   (cgshdwavefields, owner G391): every value is accepted and nothing is read; the replay census names the nonzero ones.
//! * **Any**: the field sizes or paces the hardware stage (an item size, a group size, a wave-launch limit, a parameter-cache
//!   allocation, the deallocation distance, the tessellation distribution of a stage the gate keeps off): it has no Vulkan
//!   counterpart and cannot change the pixels, so every value is accepted and nothing is read.
//!
//! Cost per draw: the stage and primitive compares, and 34 context and 4 uconfig loads in the table loops, each with a mask or
//! identity comparison folded into one accumulator. No allocation or GPU work. The failing register is looked up only on refusal.

use super::super::regs::{Regs, Space};
use super::super::targets::ctx;

/// `VGT_SHADER_STAGES_EN` (context 0x28B54), the fields the engine has no form for. The values the saved draws carry are
/// 0x02002000: `PRIMGEN_EN` (bit 13) and `PRIMGEN_PASSTHRU_EN` (bit 25), the other fields 0. Mesa `gfx103.json` names
/// LS_EN {0 LS_STAGE_OFF, 1 LS_STAGE_ON, 2 CS_STAGE_ON}, HS_EN {0 HS_STAGE_OFF, 1 HS_STAGE_ON}, ES_EN {0 ES_STAGE_OFF, 1
/// ES_STAGE_DS, 2 ES_STAGE_REAL}, GS_EN {0 GS_STAGE_OFF, 1 GS_STAGE_ON} and VS_EN {0 VS_STAGE_REAL, 1 VS_STAGE_DS, 2
/// VS_STAGE_COPY_SHADER}; the engine's vertex stage is the merged NGG stage whose program is the ES program register, so a
/// draw with a tessellation, geometry, export or copy-shader stage on, or with the hardware primitive generator off or not in
/// passthrough, would run only the ES program and is refused.
///
/// The whole-game count of the stage sets the game builds (read from the game's own shader bundles with the reader of
/// `direct/store/wholeset.rs`, test `covvgt2g_census_of_pre_raster_stages`): tessellation (LS+HS merged, then the domain program) 1 hull program and
/// its 1 domain program, both in the game's `tesselationshadertest` folder; geometry (ES+GS under NGG) 2 programs, `geometryshadertest/gs_main` and
/// the cube-render program `giprobediscard/gsmainscenetocuberender` of the tool shader list; GS instancing 0 programs (`VGT_GS_INSTANCE_CNT` is 0
/// in both GS programs and in all 1273 NGG programs that carry it); mesh launch 0 programs (no program has an object stage other than vertex, pixel,
/// compute, GS and HS); a separate LS program 0. No saved draw (113592 draws in 7 saves) turns on LS, HS, GS, DYNAMIC_HS or GS_FAST_LAUNCH.
/// Geometry runs as a Vulkan mesh-shader workgroup (`rdna::translate::meshgs`, `draw::vgt_gs`). Tessellation runs the engine's hull pass followed by
/// the generated vertex and control shaders and the domain program (`draw::tess`). Draws combining tessellation and geometry retain their named refusal.
const STAGE_RULES: &[(u32, u32, &str)] = &[
    // LS_EN (bits 1:0): 1 LS_STAGE_ON is the first half of a tessellation set (radv `radv_emit_vgt_shader_config_gfx` programs LS_STAGE_ON with HS_STAGE_ON,
    // DYNAMIC_HS and ES_STAGE_DS for NGG tessellation); 2 CS_STAGE_ON and 3 RESERVED have no draw meaning on gfx10.3 in any source here.
    (0x0000_0003, 0, "vgt_stage_unsupported:ls_en"),
    // HS_EN (bit 2): the hull stage of the tessellation set (1 hull program in the game).
    (0x0000_0004, 0, "vgt_stage_unsupported:hs_en"),
    // ES_EN (bits 4:3): 0 ES_STAGE_OFF and 2 ES_STAGE_REAL are the NGG stage itself (radv `radv_emit_vgt_shader_config_gfx` programs REAL for a plain NGG
    // vertex draw and radeonsi `si_state_shaders.cpp` does too; `stagedecode::VGT_STAGES_LEGACY`); 1 ES_STAGE_DS (a tessellation evaluation shader in
    // the ES slot) and the reserved 3 both have bit 3 set.
    (0x0000_0008, 0, "vgt_stage_unsupported:es_en"),
    // GS_EN (bit 5): the geometry set (radv: ES_STAGE_REAL, GS_STAGE_ON, PRIMGEN_EN, no passthrough), 2 programs in the game, none in a saved draw.
    (0x0000_0020, 0, "vgt_stage_unsupported:gs_en"),
    // VS_EN (bits 7:6), census (`covvgt2a`, `wholeset_vgt2a_census.rs`, the whole game: 1277 distinct vertex objects of 6430 game files and the
    // executable): 0 in all 1277, so no game program or draw path uses a nonzero value. radv sets VS_EN only on the non-NGG path (VS_STAGE_DS,
    // COPY_SHADER; Mesa `radv_cmd_buffer.c` `radv_emit_vgt_shader_config`), which PRIMGEN_EN 1 already refuses; under PRIMGEN_EN 1 no driver text writes it.
    (0x0000_00C0, 0, "vgt_stage_unsupported:vs_en"),
    // DYNAMIC_HS (bit 8): set with HS_EN for the tessellation set (radv); alone it names no stage, so it refuses on its own too.
    (0x0000_0100, 0, "vgt_stage_unsupported:dynamic_hs"),
    // DISPATCH_DRAW_EN (bit 9): census 0 of 1277 game vertex objects; it is set by no driver text here (PAL's ABI mapping `gfx9AbiToPipelineRegisters.h`
    // lists the stage fields it takes from the compiler and has none for it; neither radv nor radeonsi writes it).
    (0x0000_0200, 0, "vgt_stage_unsupported:dispatch_draw_en"),
    // VS_WAVE_ID_EN (bit 12): census 0 of 1277 game vertex objects (the library writes only the program's own value, `sceAgcCreatePrimState`). Neither radv
    // nor radeonsi sets it on gfx10.3. A program that read the wave id would need the hardware's launch order, which Vulkan does not give between
    // invocations (a counter in launch order is no PC form); the PC way for such a program is its stream-out (VK_EXT_transform_feedback, not built here).
    (0x0000_1000, 0, "vgt_stage_unsupported:vs_wave_id_en"),
    (0x0000_2000, 0x0000_2000, "vgt_stage_unsupported:primgen_off"),
    // ORDERED_ID_MODE (bit 14): census 0 of 1277 game vertex objects. PAL takes it from the compiler's metadata (`gfx9AbiToPipelineRegisters.h`); same
    // reasoning as VS_WAVE_ID_EN.
    (0x0000_4000, 0, "vgt_stage_unsupported:ordered_id_mode"),
    // GS_FAST_LAUNCH (bits 20:19): 1 is radv's gfx10.3 mesh launch (`radv_emit_vgt_shader_config_gfx6`) and 2 its gfx11 value; 3 has no source. The game has
    // 0 mesh-launch programs (no program carries a mesh object stage), so the field refuses at every nonzero value with that count.
    (0x0018_0000, 0, "vgt_stage_unsupported:gs_fast_launch"),
    // NGG_WAVE_ID_EN (bit 24): census 0 of 1277 game vertex objects. radeonsi sets it only for stream-out or the mesh scratch ring (`si_state_shaders.cpp`),
    // PAL from the compiler's metadata; same reasoning as VS_WAVE_ID_EN.
    (0x0100_0000, 0, "vgt_stage_unsupported:ngg_wave_id_en"),
    // PRIMGEN_PASSTHRU_NO_MSG (bit 26) has no rule of its own: it is set only with PRIMGEN_PASSTHRU_EN (Mesa `radv_emit_vgt_shader_config_gfx`:
    // `PRIMGEN_PASSTHRU_NO_MSG(key->ngg_passthrough && has_ngg_passthru_no_msg)`; radeonsi `si_state_shaders.cpp`: `gfx10_is_ngg_passthrough(shader) &&
    // has_ngg_passthru_no_msg`) and only drops the GS_ALLOC_REQ message the passthrough shader would send, which the translator emits as nothing
    // (`rdna::translate`, the vertex stage), so with PRIMGEN_PASSTHRU_EN set both of its values are the same draw. With PRIMGEN_PASSTHRU_EN clear
    // the draw is refused by the rule below, whatever bit 26 holds.
    (0x0200_0000, 0x0200_0000, "vgt_stage_unsupported:primgen_passthru_off"),
    // Bits 27 to 31 have no field in Mesa `gfx103.json` (VGT_SHADER_STAGES_EN ends at PRIMGEN_PASSTHRU_NO_MSG, bit 26): no source gives them a meaning.
    (0xF800_0000, 0, "vgt_stage_unsupported:reserved_bits"),
];

/// The bits of `STAGE_RULES` as one mask and the value they must have (for the one compare a draw makes).
const STAGE_MASK: u32 = fold(0);
const STAGE_OK: u32 = fold(1);

const fn fold(which: usize) -> u32 {
    let (mut i, mut v) = (0, 0);
    while i < STAGE_RULES.len() {
        v |= if which == 0 { STAGE_RULES[i].0 } else { STAGE_RULES[i].1 };
        i += 1;
    }
    v
}

/// VGT_GS_OUT_PRIM_TYPE.OUTPRIM_TYPE (context 0x28A6C, bits 5:0): Mesa `gfx103.json` {0 POINTLIST, 1 LINESTRIP, 2 TRISTRIP, 3
/// RECTLIST}. For a passthrough NGG draw the class of the primitive the hardware emits must be the class of the draw's
/// primitive type (VGT_PRIMITIVE_TYPE, enum VGT_DI_PRIM_TYPE: 1 POINTLIST; 2 LINELIST and 3 LINESTRIP; 4 TRILIST, 5 TRIFAN, 6
/// TRISTRIP): the saved draws carry 2 with 4 and 6, 3 with the rectangle list. A draw whose primitive type is another one
/// (adjacency, patch, quad, polygon, line loop, rectangle) is refused by the primitive rule of `drawstate` and not asked here.
pub const OUT_PRIM_DIFFERS: &str = "vgt_gs_out_prim_class_differs";

/// What `VGT_GS_OUT_PRIM_TYPE.OUTPRIM_TYPE` must be for a primitive type with an output class. The two rectangle types have one each in PAL's
/// enum `VGT_GS_OUTPRIM_TYPE` (`gfx9_plus_merged_enum.h`: POINTLIST 0, LINESTRIP 1, TRISTRIP 2, RECT_2D 3, RECTLIST 4; PAL's
/// `VgtGsOutPrimType` asserts its ABI names RectList and Rect2d equal the hardware's): DI_PT_2D_RECTANGLE (7) is RECT_2D and DI_PT_RECTLIST (17)
/// is RECTLIST (Mesa `gfx103.json` names value 3 RECTLIST; its value is the same). The saved draws carry 3 with primitive type 7. A rectangle
/// draw is refused later for its topology (`rect_list_unsupported`: no Vulkan topology and no source for the corner the hardware adds); the class
/// is checked so that the register is not read as agreeing with a primitive it does not describe.
fn out_prim_class(prim: u32) -> Option<u32> {
    match prim {
        1 => Some(0),
        2 | 3 => Some(1),
        4..=6 => Some(2),
        7 => Some(3),
        17 => Some(4),
        _ => None,
    }
}

mod predicate {
    use rdna::seal::{Evaluation, EvaluationPolicy};

    #[inline]
    pub(super) fn changed(word: u32, mask: u32, expected: u32) -> u32 {
        read_field(&mut Evaluation::off(), word, mask, expected)
    }

    #[inline]
    fn changed_bits<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, word: u32, mask: u32, expected: u32) -> u32 {
        let bits = (word ^ expected) & mask;
        if bits == 0 {
            rdna::decide!(P, evaluation, "draw.vgt.field.unchanged", 0)
        } else {
            rdna::decide!(P, evaluation, "draw.vgt.field.changed", bits)
        }
    }

    #[inline]
    pub(super) fn read_field<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, word: u32, mask: u32, expected: u32) -> u32 {
        let bits = changed_bits(evaluation, word, mask, expected);
        rdna::consume_decision!(P, evaluation, "draw.vgt.field.read", bits)
    }

    #[inline]
    pub(super) fn output_primitive(output: u32, class: u32) -> bool {
        require_output(&mut Evaluation::off(), output, class)
    }

    fn output_primitive_check<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, output: u32, class: u32) -> bool {
        if changed(output, 0x3f, class) == 0 {
            rdna::decide!(P, evaluation, "draw.vgt.output_primitive.matches", true)
        } else {
            rdna::decide!(P, evaluation, "draw.vgt.output_primitive.differs", false)
        }
    }

    #[inline]
    pub(super) fn require_output<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, output: u32, class: u32) -> bool {
        let matches = output_primitive_check(evaluation, output, class);
        rdna::consume_decision!(P, evaluation, "draw.vgt.output_primitive.require", matches)
    }
}

/// Whether the draw's registers describe what the engine draws (its refusal name when not). Pure, allocation-free.
///
/// Returns the stage set the draw runs: `Vertex` on the fast path (one compare of the stage word, as before), `Geometry` for the word of an NGG geometry
/// shader (`StageSet::Geometry`, round covvgt3g). Every other set keeps the refusal name it had.
pub(super) fn gate(regs: &Regs, indexed: bool) -> Result<StageSet, &'static str> {
    let word = ctx(regs, 0x28B54);
    let mut set = StageSet::Vertex;
    if predicate::changed(word, STAGE_MASK, STAGE_OK) != 0 {
        match stage_set(word) {
            Ok(StageSet::Geometry) => set = StageSet::Geometry,
            _ => return Err(refused_stage(word)),
        }
    }
    if set == StageSet::Geometry {
        // The geometry shader sets its own output class (stream 0; the other streams are zero by VGT_STRMOUT_CONFIG): the class of the draw's
        // input primitive is not asked (`vgt_gs::out_prim`).
        super::vgt_gs::out_prim(ctx(regs, 0x28A6C))?;
    } else if let Some(class) = out_prim_class(regs.get(Space::Uc, 0x242) & 0x3F) {
        if !predicate::output_primitive(ctx(regs, 0x28A6C), class) {
            return Err(OUT_PRIM_DIFFERS);
        }
    }
    // AMD gc_10_3_0_sh_mask.h defines only RESET_EN and MATCH_ALL_BITS in the context word.
    // An indexed draw supports both (`drawstate::restart_mode`); every undefined bit refuses. A draw that is not indexed compares no index.
    let unsupported_restart = restart_bits(regs, indexed);
    let mut left = unsupported_restart;
    for &(a, want, _) in INDEX_IDENTITY {
        left |= predicate::changed(ctx(regs, a), u32::MAX, want);
    }
    for &(a, m, _) in ZERO_CTX {
        left |= predicate::changed(ctx(regs, a), m, 0);
    }
    for &(a, m, _) in ZERO_UC {
        left |= predicate::changed(regs.get(Space::Uc, (a - 0x30000) / 4), m, 0);
    }
    if left != 0 {
        return Err(state_name(regs, unsupported_restart != 0));
    }
    Ok(set)
}

/// The pre-raster stage set a `VGT_SHADER_STAGES_EN` word describes, by the words AMD's own Vulkan driver programs for each set on gfx10.3 with
/// NGG (Mesa radv `radv_emit_vgt_shader_config_gfx6`: tessellation = LS_STAGE_ON, HS_EN, DYNAMIC_HS, and ES_STAGE_DS; geometry = ES_STAGE_REAL and
/// GS_EN; tessellation with geometry = both; every NGG set also PRIMGEN_EN, and PRIMGEN_PASSTHRU_EN only for a draw whose primitives the hardware
/// passes through, so never with a geometry stage). The game builds these sets in the counts of `STAGE_RULES`; the pre-raster routes of the
/// tessellation and geometry sets are selected by the native draw route.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(in crate::gpu::native_frame) enum StageSet {
    /// The merged NGG vertex stage in passthrough: the form every saved draw has.
    Vertex,
    /// ES_STAGE_REAL with GS_EN (radv, NGG geometry shader).
    Geometry,
    /// LS_STAGE_ON, HS_EN, DYNAMIC_HS and ES_STAGE_DS (radv, NGG tessellation), with or without passthrough.
    Tess,
    /// Tessellation followed by a geometry stage.
    TessGeometry,
}

/// The `VGT_SHADER_STAGES_EN` bits that choose the set: LS_EN, HS_EN, ES_EN, GS_EN, DYNAMIC_HS and PRIMGEN_PASSTHRU_EN. Every other bit must satisfy
/// `STAGE_RULES` in every set (so the fields of the other rules, the wave and ordering fields and the reserved bits keep their refusals).
const SET_FIELDS: u32 = 0x0000_0003 | 0x0000_0004 | 0x0000_0018 | 0x0000_0020 | 0x0000_0100 | 0x0200_0000;

/// The set `word` names, or the refusal name of its first failing rule. Fast path: the one compare of `gate` gives `Vertex`; the rest runs for a
/// draw that is refused anyway.
pub(in crate::gpu::native_frame) fn stage_set(word: u32) -> Result<StageSet, &'static str> {
    if predicate::changed(word, STAGE_MASK, STAGE_OK) == 0 {
        return Ok(StageSet::Vertex);
    }
    let field = |mask: u32| (word & mask) >> mask.trailing_zeros();
    // Everything outside the set fields as the rules want it; PRIMGEN_PASSTHRU_NO_MSG (bit 26) only with PRIMGEN_PASSTHRU_EN (the same rule as above).
    let others_ok = predicate::changed(word & !SET_FIELDS | STAGE_OK & SET_FIELDS, STAGE_MASK, STAGE_OK) == 0;
    let no_msg_without_passthru = word & 1 << 26 != 0 && word & 1 << 25 == 0;
    if !others_ok || no_msg_without_passthru {
        return Err(stage_name(word));
    }
    match (field(0x3), field(0x4), field(0x18), field(0x20), field(0x100), field(1 << 25)) {
        (0, 0, 2, 1, 0, 0) => Ok(StageSet::Geometry),
        (1, 1, 1, 0, 1, _) => Ok(StageSet::Tess),
        (1, 1, 1, 1, 1, 0) => Ok(StageSet::TessGeometry),
        _ => Err(stage_name(word)),
    }
}

/// Keep the first failing stage rule's name when a draw route refuses the stage combination.
#[cold]
fn refused_stage(word: u32) -> &'static str {
    match stage_set(word) {
        Ok(StageSet::Vertex | StageSet::Geometry | StageSet::Tess | StageSet::TessGeometry) => stage_name(word),
        Err(name) => name,
    }
}

/// `VGT_PRIMITIVE_TYPE` 9 `DI_PT_PATCH` (`gfx103.json` `VGT_DI_PRIM_TYPE`): the only primitive type of a tessellation draw (Mesa radv programs the
/// patch size in `VGT_LS_HS_CONFIG.HS_NUM_INPUT_CP` with it, `radv_emit_ls_hs_config`).
pub const TESS_NOT_PATCH: &str = "tess_primitive_not_patch";
/// A tessellation draw with primitive restart on: no text gives a restart index a meaning in a patch list (Vulkan makes primitive restart for
/// a patch list a feature of its own, `primitiveTopologyPatchListRestart` of VK_EXT_primitive_topology_list_restart, which the engine does not enable).
pub const TESS_PATCH_RESTART: &str = "tess_patch_restart";

/// The registers a tessellation set takes as the fields of its form (`tess_form::TessForm`), so they leave `ZERO_CTX` in that set only:
/// `VGT_HOS_MAX_TESS_LEVEL`, `VGT_HOS_MIN_TESS_LEVEL`, `VGT_LS_HS_CONFIG`, `VGT_TF_PARAM` (the same names and bits `ZERO_CTX` holds).
const TESS_TAKEN: [u32; 4] = [0x28A18, 0x28A1C, 0x28B58, 0x28B6C];

/// The gate of a draw whose stage word names the tessellation set: the form its registers describe (`tess_form::TessForm`), or the refusal of the first
/// register that is not what the route draws. It is the vertex gate's rules with the four registers of `TESS_TAKEN` taken instead of zero, the stage set
/// required to be `Tess` with the hardware primitive generator in passthrough (the domain program is the NGG passthrough form), the primitive type
/// `DI_PT_PATCH`, no primitive restart, `VGT_GS_OUT_PRIM_TYPE.OUTPRIM_TYPE` what the tessellator generates (Mesa `radv_shader_graphics.c`: POINTLIST in point
/// mode, LINESTRIP for isolines, else TRISTRIP) and the device able to run the form (`TessDevice::check`). Pure and allocation-free; about thirty register
/// loads, once per tessellation draw. The vertex path never calls it.
pub(super) fn tess_gate(regs: &Regs, indexed: bool, device: &super::tess_form::TessDevice) -> Result<super::tess_form::TessForm, &'static str> {
    use rdna::translate::tess::Output;
    let word = ctx(regs, 0x28B54);
    match stage_set(word)? {
        StageSet::Tess => {}
        _ => return Err(stage_name(word)),
    }
    if word & 1 << 25 == 0 {
        return Err("vgt_stage_unsupported:primgen_passthru_off");
    }
    if regs.get(Space::Uc, 0x242) & 0x3F != 9 {
        return Err(TESS_NOT_PATCH);
    }
    if indexed && restart_bits(regs, indexed) != 0 {
        return Err("vgt_state_unproven:VGT_MULTI_PRIM_IB_RESET_EN");
    }
    if indexed && ctx(regs, 0x28A94) & 1 != 0 {
        return Err(TESS_PATCH_RESTART);
    }
    let mut left = 0;
    for &(a, want, _) in INDEX_IDENTITY {
        left |= predicate::changed(ctx(regs, a), u32::MAX, want);
    }
    for &(a, m, _) in ZERO_CTX.iter().filter(|r| !TESS_TAKEN.contains(&r.0)) {
        left |= predicate::changed(ctx(regs, a), m, 0);
    }
    for &(a, m, _) in ZERO_UC {
        left |= predicate::changed(regs.get(Space::Uc, (a - 0x30000) / 4), m, 0);
    }
    if left != 0 {
        let name = INDEX_IDENTITY.iter().find(|&&(a, want, _)| predicate::changed(ctx(regs, a), u32::MAX, want) != 0).map(|r| r.2)
            .or_else(|| ZERO_CTX.iter().filter(|r| !TESS_TAKEN.contains(&r.0)).find(|&&(a, m, _)| predicate::changed(ctx(regs, a), m, 0) != 0).map(|r| r.2))
            .or_else(|| ZERO_UC.iter().find(|&&(a, m, _)| predicate::changed(regs.get(Space::Uc, (a - 0x30000) / 4), m, 0) != 0).map(|r| r.2));
        return Err(name.unwrap_or("vgt_state_unproven"));
    }
    let form = super::tess_form::TessForm::of(regs)?;
    let want = match form.modes.output {
        Output::Points => 0,
        Output::Lines => 1,
        Output::TrianglesCw | Output::TrianglesCcw => 2,
    };
    if predicate::changed(ctx(regs, 0x28A6C), 0x3F, want) != 0 {
        return Err(OUT_PRIM_DIFFERS);
    }
    device.check(&form)?;
    Ok(form)
}

#[inline]
fn restart_bits(regs: &Regs, indexed: bool) -> u32 {
    if indexed {
        predicate::changed(ctx(regs, 0x28A94), !3, 0)
    } else {
        0
    }
}

pub(super) fn observe(regs: &Regs, indexed: bool, evidence: &mut super::allwhy::Evidence) {
    let mut check = |addr, name, fails: &dyn Fn(u32) -> bool| {
        if !regs.proven_addr(addr) {
            evidence.unevaluated(name);
        } else if fails(absolute_word(regs, addr)) {
            evidence.failure(name);
        }
    };
    // A geometry word (`StageSet::Geometry`) is drawn: the two rules it differs in (GS_EN on, PRIMGEN_PASSTHRU_EN off) are not failures of it, and
    // its output class is its own (`vgt_gs::out_prim`), not the input primitive's.
    let geometry = regs.proven_addr(0x28b54) && matches!(stage_set(ctx(regs, 0x28b54)), Ok(StageSet::Geometry));
    for &(mask, want, name) in STAGE_RULES {
        if geometry && (name == "vgt_stage_unsupported:gs_en" || name == "vgt_stage_unsupported:primgen_passthru_off") {
            continue;
        }
        check(0x28b54, name, &|word| word & mask != want);
    }
    if geometry {
        if !regs.proven_addr(0x28a6c) {
            evidence.unevaluated(super::vgt_gs::OUT_PRIM_RECT);
        } else if let Err(name) = super::vgt_gs::out_prim(ctx(regs, 0x28a6c)) {
            evidence.failure(name);
        }
    } else if regs.proven_addr(0x30908) {
        if let Some(class) = out_prim_class(regs.get(Space::Uc, 0x242) & 0x3f) {
            check(0x28a6c, OUT_PRIM_DIFFERS, &|word| !predicate::output_primitive(word, class));
        }
    } else {
        evidence.unevaluated(OUT_PRIM_DIFFERS);
    }
    if indexed && !regs.proven_addr(0x28a94) {
        evidence.unevaluated("vgt_state_unproven:VGT_MULTI_PRIM_IB_RESET_EN");
    } else if restart_bits(regs, indexed) != 0 {
        evidence.failure("vgt_state_unproven:VGT_MULTI_PRIM_IB_RESET_EN");
    }
    let mut check = |addr, name, fails: &dyn Fn(u32) -> bool| {
        if !regs.proven_addr(addr) {
            evidence.unevaluated(name);
        } else if fails(absolute_word(regs, addr)) {
            evidence.failure(name);
        }
    };
    for &(addr, want, name) in INDEX_IDENTITY {
        check(addr, name, &|word| word != want);
    }
    for &(addr, mask, name) in ZERO_CTX.iter().chain(ZERO_UC) {
        check(addr, name, &|word| word & mask != 0);
    }
}

fn absolute_word(regs: &Regs, addr: u32) -> u32 {
    if addr >= 0x30000 {
        regs.get(Space::Uc, (addr - 0x30000) / 4)
    } else {
        ctx(regs, addr)
    }
}

/// The first stage field of `VGT_SHADER_STAGES_EN` that is not what the engine draws.
#[cold]
fn stage_name(v: u32) -> &'static str {
    STAGE_RULES.iter().find(|&&(m, ok, _)| predicate::changed(v, m, ok) != 0).map_or("vgt_stage_unsupported", |r| r.2)
}

/// The first register that differs from the supported identity or zero values.
#[cold]
fn state_name(regs: &Regs, unsupported_restart: bool) -> &'static str {
    if let Some(&(_, _, name)) = INDEX_IDENTITY.iter().find(|&&(a, want, _)| predicate::changed(ctx(regs, a), u32::MAX, want) != 0) {
        return name;
    }
    ZERO_CTX
        .iter()
        .find(|&&(a, m, _)| predicate::changed(ctx(regs, a), m, 0) != 0)
        .filter(|r| !unsupported_restart || r.0 < 0x28A94)
        .map(|r| r.2)
        .or(unsupported_restart.then_some("vgt_state_unproven:VGT_MULTI_PRIM_IB_RESET_EN"))
        .or_else(|| ZERO_UC.iter().find(|&&(a, m, _)| predicate::changed(regs.get(Space::Uc, (a - 0x30000) / 4), m, 0) != 0).map(|r| r.2))
        .unwrap_or("vgt_state_unproven")
}

/// The `ANY_COUNTED` registers of the draw's registers that hold a nonzero value the draw takes without reading it, by name (the replay
/// census's rows `reg_field_no_effect:<name>`). Census only: a draw never calls it, so it costs the frame nothing.
pub(in crate::gpu::native_frame) fn no_effect_nonzero(regs: &Regs) -> Vec<&'static str> {
    ANY_COUNTED.iter().filter_map(|&(addr, mask, name)| {
        (ctx(regs, addr) & mask != 0).then_some(name)
    }).collect()
}

pub(super) fn census_row(name: &'static str) -> rdna::seal::RowKey<'static> {
    rdna::seal::RowKey { family: "wifdraw", owner: "draw/vgt.rs::no_effect_nonzero",
        check: name, part: "-", prerequisite: "replay census only" }
}

pub(super) fn replay_census(regs: &Regs, visit: &mut super::DrawVisit<'_>) {
    use super::allwhy::what_if::{Outcome, wifdraw::{DrawRule, REGISTERS}};

    for &(addr, mask, name) in ANY_COUNTED {
        if !regs.proven_addr(addr) {
            continue;
        }
        let word = ctx(regs, addr);
        if word & mask != 0 {
            visit.record_survey_visit(census_row(name), "proved nonzero register field");
            visit.check(DrawRule::new(name, "-", REGISTERS), 0,
                Outcome::NotApplicable("nonzero_register_counted_as_no_draw_effect"), Some(u64::from(word)));
        }
    }
}

/// VGT_DRAW_INITIATOR as a draw packet carries it (Mesa `gfx103.json`: SOURCE_SELECT bits 1:0 {0 DI_SRC_SEL_DMA, 1
/// DI_SRC_SEL_IMMEDIATE, 2 DI_SRC_SEL_AUTO_INDEX, 3 DI_SRC_SEL_RESERVED}, MAJOR_MODE bits 3:2 {0 DI_MAJOR_MODE_0, 1
/// DI_MAJOR_MODE_1}, SPRITE_EN_R6XX bit 4, NOT_EOP bit 5, USE_OPAQUE bit 6, REG_RT_INDEX bits 31:29; PAL
/// `PM4_PFP_DRAW_INDEX_AUTO.draw_initiator`, `_OFFSET_2`, `_2`, `_INDIRECT`, `_MULTI`). The forms the engine issues are the
/// plain ones the saved draws carry: `source` (2 AUTO_INDEX for DRAW_INDEX_AUTO and DRAW_INDIRECT*, 0 DMA for the indexed forms)
/// with every other bit 0. The refusal names the first field that differs, in the order of the register: no source gives a
/// meaning to a major mode other than 0, a sprite, an opaque (stream-out sized) draw or a render-target index in the initiator,
/// or to its bits 7 to 28; NOT_EOP is taken (`NOT_EOP`). Cost: five bit tests per draw.
pub(super) fn initiator(v: u32, source: u32) -> Result<(), &'static str> {
    if predicate::changed(v, !NOT_EOP, source) == 0 {
        return Ok(());
    }
    Err(initiator_name(v, source))
}

/// VGT_DRAW_INITIATOR.NOT_EOP (bit 5). Mesa `radv_cs_emit_draw_indexed_packet`: "NOT_EOP allows merging multiple draws into 1 wave, but only user
/// VGPRs can be changed between draws and GS fast launch must be disabled." The merge decides which draws share a wave, not what a draw
/// draws: the engine draws every draw on its own, and the user VGPRs (`GE_USER_VGPR_EN`) and GS fast launch (`STAGE_RULES`) are zero only, so
/// both values are the same draw.
const NOT_EOP: u32 = 0x20;

const INITIATOR_FIELDS: &[(u32, &'static str)] = &[
    (3, "draw_initiator_unsupported:source_select"),
    (0xc, "draw_initiator_unsupported:major_mode"),
    (0x10, "draw_initiator_unsupported:sprite_en"),
    // Part 3 of the sealed catalogue (`catalogue/retired.tsv`, retired by covvgt): NOT_EOP is taken, so the field names nothing and the what-if has
    // no row for it. The entry keeps the parts after it where the catalogue holds them.
    (NOT_EOP, "draw_initiator_unsupported:not_eop"),
    (0x40, "draw_initiator_unsupported:use_opaque"),
    (0xe000_0000, "draw_initiator_unsupported:reg_rt_index"),
    (0x1fff_ff80, "draw_initiator_unsupported:reserved_bits"),
];

fn bad_initiator_fields(v: u32, source: u32) -> impl Iterator<Item = &'static str> {
    INITIATOR_FIELDS.iter().filter(|field| field.0 != NOT_EOP).filter_map(move |&(mask, name)| (predicate::changed(v, mask, source) != 0).then_some(name))
}

#[cold]
fn initiator_name(v: u32, source: u32) -> &'static str {
    bad_initiator_fields(v, source).next().unwrap_or("draw_initiator_unsupported:reserved_bits")
}

pub(super) fn observe_initiator(v: u32, source: u32, evidence: &mut super::allwhy::Evidence) {
    for name in bad_initiator_fields(v, source) {
        evidence.failure(name);
    }
}

pub(super) fn what_if(at: super::At, regs: &Regs, indexed: bool, initiator: Option<u32>, shadow: &mut super::allwhy::what_if::Scope) {
    use super::allwhy::what_if::{Outcome, Rule, wifdraw::{DrawRule, REGISTERS, Visit, field}};
    let mut check = |rule, part, word: Option<u32>, mask: u32, expected, name| {
        let mut visit = Visit { at, scope: shadow };
        if let Some(word) = word {
            visit.vgt_field_report(rule, part, name, u64::from(word), predicate::changed(word, mask, expected) == 0);
        } else {
            // XOR and mask partition every u32 into equality on listed bits
            // and at least one differing listed bit. Other bits are immaterial.
            let differing_bit = 1 << mask.trailing_zeros();
            let mut read = |class, word| {
                if let Some(mut evaluation) = visit.vgt_evaluation(rule, part, "varied_field", class) {
                    predicate::read_field(&mut evaluation, word, mask, expected)
                } else {
                    predicate::changed(word, mask, expected)
                }
            };
            let good = read("matches", expected);
            let bad = read("differs", expected ^ differing_bit);
            let outcome = if good == 0 && bad != 0 { Outcome::MaskEqual { mask, expected } }
                else { Outcome::Unresolved("vgt_mask_partition_disagrees_with_native_predicate") };
            visit.vgt_field_partition(rule, part, name, outcome);
        }
    };
    let source = if indexed { 0 } else { 2 };
    for (part, &(mask, name)) in INITIATOR_FIELDS.iter().enumerate() {
        if mask == NOT_EOP {
            continue;
        }
        check(Rule::DrawInitiator, part as u8, initiator, mask, source & mask, name);
    }
    let word = |addr| regs.proven_addr(addr).then(|| absolute_word(regs, addr));
    let mut part = 0;
    for &(mask, expected, name) in STAGE_RULES {
        check(Rule::DrawVgtState, part, word(0x28b54), mask, expected, name);
        part += 1;
    }
    for &(addr, expected, name) in INDEX_IDENTITY {
        check(Rule::DrawVgtState, part, word(addr), u32::MAX, expected, name);
        part += 1;
    }
    for &(addr, mask, name) in ZERO_CTX {
        check(Rule::DrawVgtState, part, word(addr), mask, 0, name);
        part += 1;
    }
    // Part 48 of `draw.vgt.field` was GE_INDX_OFFSET's zero-only rule (`catalogue/retired.tsv`, retired by covvgt2a): the draw
    // takes every value of it (`draw.rs` `index_offset_of`), so the part is skipped and the parts after it keep their numbers.
    part += 1;
    for &(addr, mask, name) in ZERO_UC {
        check(Rule::DrawVgtState, part, word(addr), mask, 0, name);
        part += 1;
    }
    let known = word(0x28a94);
    if indexed {
        check(Rule::DrawVgtState, part, known, !3, 0, "vgt_state_unproven:VGT_MULTI_PRIM_IB_RESET_EN");
    } else {
        shadow.named(at, Rule::DrawVgtState, part, Outcome::NotApplicable("nonindexed_draw_compares_no_index"), None,
            Some("vgt_state_unproven:VGT_MULTI_PRIM_IB_RESET_EN"));
    }
    let rule = DrawRule::new("draw.vgt.output_primitive", OUT_PRIM_DIFFERS, REGISTERS);
    let output = word(0x28a6c).map(|word| word & 0x3f);
    let record = |shadow: &mut super::allwhy::what_if::Scope, class: u32| {
        let mut visit = Visit { at, scope: shadow };
        if let Some(output) = output {
            let matches = predicate::output_primitive(output, class);
            visit.check(rule, 0, Outcome::Exact(matches), Some(u64::from(output)));
        } else {
            // One matching encoding and every other six-bit encoding share
            // their respective native outcomes within an active primitive class.
            // (The rectangle classes have no sealed row: they are evaluated plainly.)
            let scenario = ["point", "line", "triangle"].get(class as usize).copied();
            let mut probe = |output, case| {
                if let Some(mut evaluation) = scenario.and_then(|scenario| visit.vgt_output_evaluation(scenario, case)) {
                    predicate::require_output(&mut evaluation, output, class)
                } else {
                    predicate::output_primitive(output, class)
                }
            };
            let matches = probe(class, "matches");
            let differs = probe((class + 1) % 64, "differs");
            visit.check(rule, 0, field(None, 64, |n| if n == class { matches } else { differs }), None);
        }
    };
    match word(0x30908).map(|word| word & 0x3f) {
        Some(primitive) => match out_prim_class(primitive) {
            Some(class) => record(shadow, class),
            None => Visit { at, scope: shadow }.check(rule, 0, Outcome::NotApplicable("primitive_has_no_vgt_output_class"), None),
        },
        None => {
            for (guard, class) in [("PRIM_TYPE=1", 0), ("PRIM_TYPE=2..=3", 1), ("PRIM_TYPE=4..=6", 2), ("PRIM_TYPE=7", 3), ("PRIM_TYPE=17", 4)] {
                shadow.guarded(at, guard, |shadow| record(shadow, class));
            }
            shadow.guarded(at, "PRIM_TYPE=0, 8..=16 or 18..=63", |shadow| {
                Visit { at, scope: shadow }.check(rule, 0, Outcome::NotApplicable("primitive_has_no_vgt_output_class"), None);
            });
        }
    }
}

#[cfg(test)]
pub(in crate::gpu::native_frame) fn seal_fixtures() -> rdna::seal::WitnessBatch {
    use super::{At, allwhy::what_if::Scope};
    let at = At { queue: 0, submit: 1, packet: 0x20, seq: 1 };
    let mut scope = Scope::seal_fixture();
    what_if(at, &Regs::unwritten(), true, None, &mut scope);

    for (primitive, want) in [(1, 0), (2, 1), (3, 1), (4, 2), (5, 2), (6, 2), (7, 3), (17, 4)] {
        assert_eq!(out_prim_class(primitive), Some(want));
        for word in 0..64 {
            assert_eq!(predicate::output_primitive(word, want), word == want);
        }
    }
    for primitive in [0, 8, 16, 18, 63] {
        assert_eq!(out_prim_class(primitive), None);
    }
    scope.take_sealed()
}

#[cfg(test)]
pub(in crate::gpu::native_frame) fn what_if_vgt_witnesses(record: &mut dyn FnMut(&super::allwhy::what_if::Scope)) {
    use super::{At, allwhy::what_if::Scope};
    let at = At { queue: 0, submit: 0, seq: 0, packet: 0 };
    let mut regs = Regs::new();
    let set = |regs: &mut Regs, addr, word| {
        if addr >= 0x30000 { regs.set(Space::Uc, (addr - 0x30000) / 4, word); }
        else { regs.set(Space::Ctx, (addr - 0x28000) / 4, word); }
    };
    set(&mut regs, 0x28b54, STAGE_OK);
    set(&mut regs, 0x30908, 4);
    set(&mut regs, 0x28a6c, 2);
    for &(addr, value, _) in INDEX_IDENTITY {
        set(&mut regs, addr, value);
    }
    let evaluate = |regs: &Regs, word, record: &mut dyn FnMut(&Scope)| {
        let mut scope = Scope::default();
        what_if(at, regs, true, Some(word), &mut scope);
        record(&scope);
    };
    assert_eq!(gate(&regs, true), Ok(StageSet::Vertex));
    assert_eq!(initiator(0, 0), Ok(()));
    evaluate(&regs, 0, record);
    for &(mask, reason) in INITIATOR_FIELDS.iter().filter(|field| field.0 != NOT_EOP) {
        let wrong = 1 << mask.trailing_zeros();
        assert_eq!(initiator(wrong, 0), Err(reason));
        evaluate(&regs, wrong, record);
    }
    for (addr, mask, reason) in STAGE_RULES.iter().map(|&(mask, _, reason)| (0x28b54, mask, reason))
        .chain(INDEX_IDENTITY.iter().map(|&(addr, _, reason)| (addr, u32::MAX, reason)))
        .chain(ZERO_CTX.iter().chain(ZERO_UC).copied())
        .chain([(0x28a94, 4, "vgt_state_unproven:VGT_MULTI_PRIM_IB_RESET_EN")])
    {
        let mut unsupported = regs.clone();
        set(&mut unsupported, addr, regs.by_addr(addr) ^ (1 << mask.trailing_zeros()));
        assert_eq!(gate(&unsupported, true), Err(reason));
        evaluate(&unsupported, 0, record);
    }
}

/// AMD's CIK 3D Registers, pp. 28–29, describes the 32-bit index adder and the min/max clamp applied after it. The AGC context
/// clear image programs the unsigned identity (MAX all ones, MIN and OFFSET zero). Mesa radeonsi's
/// `si_init_cs_preamble_state` sets the same triplet for GFX9. Mesa `gfx103.json` defines the full-width GFX10.3 context fields.
/// Vulkan `vkCmdDrawIndexed`: "have `vertexOffset` added to them, before being supplied as the `vertexIndex` value."
/// PAL `UniversalCmdBuffer::ValidateUserData` carries the API base vertex separately in user data. Keep the engine's
/// existing draw arguments and require the register operation to be identity for both fetched and auto-generated indices.
const INDEX_IDENTITY: &[(u32, u32, &str)] = &[
    (0x28400, u32::MAX, "vgt_state_unproven:VGT_MAX_VTX_INDX"),
    (0x28404, 0, "vgt_state_unproven:VGT_MIN_VTX_INDX"),
    (0x28408, 0, super::refusal::INDEX_OFFSET_UNSUPPORTED),
];

/// The context registers (byte address, the bits of the Zero fields, refusal name) a draw must carry as 0. Mesa `gfx103.json` gives each
/// its fields; the coverage list (round R9, rows ctx-235 to ctx-994) names every field.
const ZERO_CTX: &[(u32, u32, &str)] = &[
    // AMD gc_10_3_0_sh_mask.h defines TESS_MODE at bits 1:0; any nonzero reserved bit also refuses.
    (0x28A14, 0xFFFFFFFF, "vgt_state_unproven:VGT_HOS_CNTL"),
    (0x28A18, 0xFFFFFFFF, "vgt_state_unproven:VGT_HOS_MAX_TESS_LEVEL"),
    (0x28A1C, 0xFFFFFFFF, "vgt_state_unproven:VGT_HOS_MIN_TESS_LEVEL"),
    (0x28A40, 0x007FFFFF, "vgt_state_unproven:VGT_GS_MODE"),
    // OUTPRIM_TYPE (bits 5:0, clear value TRISTRIP) is handled by out_prim_class. OUTPRIM_TYPE_1 to _3 (bits 13:8, 21:16, 27:22) and UNIQUE_TYPE_PER_STREAM
    // (bit 31) are the output types of streams 1 to 3 (PAL `pal-gfx9AbiToPipelineRegisters.h` fills them from the per-stream metadata; AMD
    // `gc_10_3_0_sh_mask.h` names the fields). A stream's type is read only when that stream is rasterized or written out, and every draw the engine
    // makes needs `VGT_STRMOUT_CONFIG` = 0 (`drawstate::assembly`, refusal `streamout_unsupported`): STREAMOUT_0..3_EN, RAST_STREAM and
    // USE_RAST_STREAM_MASK are then all 0, so only stream 0 (OUTPRIM_TYPE) reaches the rasterizer and the other four fields take every value
    // and change nothing. Best evidence (owner G391): radv, a conformant gfx10.3 driver with geometry streams, programs only OUTPRIM_TYPE
    // (`radv_cmd_buffer.c`) and never the per-stream fields. Bits 6, 7, 14, 15 and 28 to 30 have no field in any source: zero only.
    (0x28A6C, 0x7000_C0C0, "vgt_state_unproven:VGT_GS_OUT_PRIM_TYPE"),
    (0x28A84, 0x00000007, "vgt_state_unproven:VGT_PRIMITIVEID_EN"),
    (0x28A8C, 0xFFFFFFFF, "vgt_state_unproven:VGT_PRIMITIVEID_RESET"),
    // Bit 6 (EN_VRS_RATE) is not a Zero field since covdbz4: it enables `GE_VRS_RATE`, the draw's own shading rate (`shading_rate.rs`), and every
    // value of it is drawn (1x1 with the enable clear, the register's rate with it set).
    (0x28A98, 0x0000001A, "vgt_state_unproven:VGT_DRAW_PAYLOAD_CNTL"),
    (0x28AA0, 0xFFFFFFFF, "vgt_state_unproven:VGT_INSTANCE_STEP_RATE"),
    (0x28AA4, 0xFFFFFFFF, "vgt_state_unproven:VGT_INSTANCE_STEP_RATE"),
    (0x28AB8, 0x00000001, "vgt_state_unproven:VGT_VTX_CNT_EN"),
    (0x28AD0, 0xFFFFFFFF, "vgt_state_unproven:VGT_STRMOUT_BUFFER_SIZE"),
    (0x28AD4, 0x000003FF, "vgt_state_unproven:VGT_STRMOUT_VTX_STRIDE"),
    (0x28ADC, 0xFFFFFFFF, "vgt_state_unproven:VGT_STRMOUT_BUFFER_OFFSET"),
    (0x28AE0, 0xFFFFFFFF, "vgt_state_unproven:VGT_STRMOUT_BUFFER_SIZE"),
    (0x28AE4, 0x000003FF, "vgt_state_unproven:VGT_STRMOUT_VTX_STRIDE"),
    (0x28AEC, 0xFFFFFFFF, "vgt_state_unproven:VGT_STRMOUT_BUFFER_OFFSET"),
    (0x28AF0, 0xFFFFFFFF, "vgt_state_unproven:VGT_STRMOUT_BUFFER_SIZE"),
    (0x28AF4, 0x000003FF, "vgt_state_unproven:VGT_STRMOUT_VTX_STRIDE"),
    (0x28AFC, 0xFFFFFFFF, "vgt_state_unproven:VGT_STRMOUT_BUFFER_OFFSET"),
    (0x28B00, 0xFFFFFFFF, "vgt_state_unproven:VGT_STRMOUT_BUFFER_SIZE"),
    (0x28B04, 0x000003FF, "vgt_state_unproven:VGT_STRMOUT_VTX_STRIDE"),
    (0x28B0C, 0xFFFFFFFF, "vgt_state_unproven:VGT_STRMOUT_BUFFER_OFFSET"),
    (0x28B28, 0xFFFFFFFF, "vgt_state_unproven:VGT_STRMOUT_DRAW_OPAQUE_OFFSET"),
    (0x28B2C, 0xFFFFFFFF, "vgt_state_unproven:VGT_STRMOUT_DRAW_OPAQUE_BUFFER_FILLED_SIZE"),
    (0x28B30, 0x000001FF, "vgt_state_unproven:VGT_STRMOUT_DRAW_OPAQUE_VERTEX_STRIDE"),
    (0x28B58, 0x000FFFFF, "vgt_state_unproven:VGT_LS_HS_CONFIG"),
    (0x28B6C, 0x039FFFFF, "vgt_state_unproven:VGT_TF_PARAM"),
    (0x28B74, 0xFFFFFFFF, "vgt_state_unproven:VGT_DISPATCH_DRAW_INDEX"),
    // VGT_GS_INSTANCE_CNT (ENABLE, CNT, EN_MAX_VERT_OUT_PER_GS_INSTANCE: GS instancing, which needs the geometry stage): every bit, the undefined ones too.
    // GS instancing is used by 0 of the game's 2 GS programs and 0 of its 1273 NGG programs that carry the register (the value is the program's own
    // context pair; radv takes it from the shader, `shader->regs.vgt_gs_instance_cnt`), so the instancing route has nothing to draw and the field stays zero only.
    (0x28B90, 0xFFFF_FFFF, "vgt_state_unproven:VGT_GS_INSTANCE_CNT"),
    (0x28B98, 0x0000FFFF, "vgt_state_unproven:VGT_STRMOUT_BUFFER_CONFIG"),
];
/// The registers a draw takes without reading them, counted by the replay census (`no_effect_nonzero`, rows `reg_field_no_effect:<name>`): the
/// legacy grouper and enhancement registers (`VGT_GROUP_*`, `VGT_ENHANCE`, `IA_ENHANCE`, `VGT_OUTPUT_PATH_CNTL`), which Vulkan has no state for
/// and PAL never takes from the API's draw state (module doc; RDNA2 ISA 3.12 lists no wave state they set), and the registers the command
/// processor itself writes while it runs a draw packet (`VGT_DRAW_INITIATOR`, `VGT_DMA_*`, `VGT_EVENT_*`, `VGT_DMA_EVENT_INITIATOR`,
/// `VGT_IMMED_DATA`: the packet carries the same values, `initiator` checks the packet's own dword and `draw.rs` reads every count and index
/// from the packet), so a value in the register file is not an input of the draw. (byte address, the field bits, census name.)
pub(super) const ANY_COUNTED: &[(u32, u32, &str)] = &[
    (0x287E4, 0x0000FFFF, "VGT_DMA_BASE_HI"),
    (0x287E8, 0xFFFFFFFF, "VGT_DMA_BASE"),
    (0x287F0, 0xE000007F, "VGT_DRAW_INITIATOR"),
    (0x287F4, 0xFFFFFFFF, "VGT_IMMED_DATA"),
    (0x287F8, 0x0FFFFFFF, "VGT_EVENT_ADDRESS_REG"),
    (0x28A10, 0x00000007, "VGT_OUTPUT_PATH_CNTL"),
    (0x28A24, 0x0007C01F, "VGT_GROUP_PRIM_TYPE"),
    (0x28A28, 0x0000000F, "VGT_GROUP_FIRST_DECR"),
    (0x28A2C, 0x0000000F, "VGT_GROUP_DECR"),
    (0x28A30, 0x00FFFF0F, "VGT_GROUP_VECT_0_CNTL"),
    (0x28A34, 0x00FFFF0F, "VGT_GROUP_VECT_1_CNTL"),
    (0x28A38, 0xFFFFFFFF, "VGT_GROUP_VECT_0_FMT_CNTL"),
    (0x28A3C, 0xFFFFFFFF, "VGT_GROUP_VECT_1_FMT_CNTL"),
    (0x28A50, 0xFFFFFFFF, "VGT_ENHANCE"),
    (0x28A70, 0xFFFFFFFF, "IA_ENHANCE"),
    (0x28A74, 0xFFFFFFFF, "VGT_DMA_SIZE"),
    (0x28A78, 0xFFFFFFFF, "VGT_DMA_MAX_SIZE"),
    (0x28A7C, 0x00007FFF, "VGT_DMA_INDEX_TYPE"),
    (0x28A88, 0xFFFFFFFF, "VGT_DMA_NUM_INSTANCES"),
    (0x28A90, 0x0FFFFC3F, "VGT_EVENT_INITIATOR"),
    (0x28B9C, 0x0FFFFC3F, "VGT_DMA_EVENT_INITIATOR"),
];
/// The uconfig registers of the same kind (`GE_INDX_OFFSET`, `GE_MULTI_PRIM_IB_RESET_EN`, `GE_STEREO_CNTL`, `GE_USER_VGPR_EN`).
/// `GE_INDX_OFFSET` (0x30928, row L1-agc-0491) is not in this table: its 32-bit value is the draw's index offset, taken by the draw recorder
/// (`draw.rs` `index_offset_of`) as Vulkan's `vertexOffset` (indexed) or `firstVertex` (not indexed): AMD's `gc_10_3_0_sh_mask.h` gives the
/// register one field, `INDX_OFFSET` 31:0, and its older twin `VGT_INDX_OFFSET` the same; Vulkan: "vertexOffset is the value added to the vertex index
/// before indexing into the vertex buffer" (`vkCmdDrawIndexed`). Every value is taken (the sum is the same 32-bit wrap), so the gate reads nothing of it.
const ZERO_UC: &[(u32, u32, &str)] = &[
    (0x3092C, 0x00000003, "vgt_state_unproven:GE_MULTI_PRIM_IB_RESET_EN"),
    // GE_STEREO_CNTL: EN_STEREO (bit 8) and the undefined bits 7 and 9 to 31 are zero only (hardware stereo needs multiview and PA_STEREO_CNTL).
    // The PC way of EN_STEREO is VK_KHR_multiview (core 1.1): viewMask 1 | 1 << RT_SLICE_OFFSET over attachments based at RT_SLICE, and the second view's
    // ViewportIndex = VIEWPORT + VP_ID_OFFSET (PAL `GraphicsPipeline::SetupStereoRegisters`, two view instances); PA_STEREO_CNTL's modes belong to `covpa2r`.
    // The library writes GE_STEREO_CNTL only through its default table (value 0, `agc_defaults.rs`) and the saved draws carry 0, so no draw uses it today.
    // RT_SLICE (bits 2:0) and VIEWPORT (bits 6:3) are not in the mask: they name the render target slice and the viewport of the first view
    // instance and reach a draw only through VGT_DRAW_PAYLOAD_CNTL EN_REG_RT_INDEX (bit 1) and EN_DRAW_VP (bit 4) (PAL `GraphicsPipeline::
    // SetupStereoRegisters` sets EN_REG_RT_INDEX when RT_SLICE is nonzero and EN_DRAW_VP when VIEWPORT is nonzero, and takes both values from the
    // view instancing description), and both payload bits are zero only (`VGT_DRAW_PAYLOAD_CNTL` above), so with the payload off neither value
    // is read by the draw.
    (0x3097C, 0xFFFF_FF80, "vgt_state_unproven:GE_STEREO_CNTL"),
    // GE_USER_VGPR_EN (EN_USER_VGPR1 to 3, bits 2:0, and the undefined bits above): GE_USER_VGPR1..3 are 32-bit DATA registers (Linux `gc_10_3_0_offset.h`
    // `mmGE_USER_VGPR1`, `sh_mask.h` `DATA` 31:0), so EN_USER_VGPRn loads that per-draw word into a vertex-stage VGPR, but which VGPR slot the stage
    // reads it from is in no local source. Census (`covvgt2a`, the whole game: 1277 distinct vertex objects): GE_USER_VGPR_EN is 0 in all 1277, so no game
    // program reads a user VGPR and no draw path sets one; the value stays refused with that count.
    (0x30988, 0xFFFF_FFFF, "vgt_state_unproven:GE_USER_VGPR_EN"),
];

/// What the draw does with a field (see the module doc).
#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Debug)]
enum Class {
    /// A rule of another file decides it (`drawstate`, `draw`): this file does not read it.
    Acts,
    /// Any value is accepted; nothing is read.
    Any,
    /// A nonzero value refuses by name.
    Zero,
    /// A full-width vertex index register with exactly one identity value.
    Identity,
    /// A `VGT_SHADER_STAGES_EN` field (`STAGE_RULES`).
    Stage,
    /// `VGT_GS_OUT_PRIM_TYPE.OUTPRIM_TYPE` against the primitive class.
    OutPrim,
    /// `VGT_SHADER_STAGES_EN.PRIMGEN_PASSTHRU_NO_MSG`: both values are the same draw while `PRIMGEN_PASSTHRU_EN` is set.
    NoMsg,
    /// `VGT_SHADER_STAGES_EN.ES_EN`: 0 and 2 (`ES_STAGE_REAL`) are the NGG stage; 1 and 3 are not.
    EsEn,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(r: &mut Regs, a: u32, v: u32) {
        r.set(Space::Ctx, (a - 0x28000) / 4, v);
    }

    /// The registers every saved draw carries (m1-out cmdscan-pair regvals: the in-force values of the four 0e11cdec saves)
    /// for the registers of this file, with the triangle-list primitive type.
    fn saved() -> Regs {
        let mut r = Regs::new();
        set(&mut r, 0x28400, u32::MAX);
        r.set(Space::Uc, 0x242, 4);
        for (a, v) in [(0x287FC, 0x40), (0x28A44, 0x1002_0040), (0x28A6C, 2), (0x28AAC, 4), (0x28B38, 0), (0x28B4C, 1), (0x28B50, 0x8810_1000), (0x28B54, 0x0200_2000)] {
            set(&mut r, a, v);
        }
        for (a, v) in [(0x3090C, 1), (0x3096C, 0x8040), (0x3097C, 0), (0x30988, 0)] {
            r.set(Space::Uc, (a - 0x30000) / 4, v);
        }
        r
    }

    fn put(r: &mut Regs, space: Space, a: u32, v: u32) {
        match space {
            Space::Ctx => set(r, a, v),
            _ => {
                r.set(Space::Uc, (a - 0x30000) / 4, v);
            }
        }
    }

    fn get(r: &Regs, space: Space, a: u32) -> u32 {
        match space {
            Space::Ctx => ctx(r, a),
            _ => r.get(Space::Uc, (a - 0x30000) / 4),
        }
    }

    fn mask(lo: u32, hi: u32) -> u32 {
        (u32::MAX >> (31 - (hi - lo))) << lo
    }

    /// The vertex-set gate (every test but the geometry ones draws the vertex set): a draw that passes passes as `Vertex`.
    fn gate(r: &Regs) -> Result<(), &'static str> {
        super::gate(r, false).map(|set| assert_eq!(set, StageSet::Vertex))
    }

    fn zero_name_of(space: Space, a: u32) -> &'static str {
        if space == Space::Ctx && a == 0x28A94 {
            return "vgt_state_unproven:VGT_MULTI_PRIM_IB_RESET_EN";
        }
        let table = if space == Space::Ctx { ZERO_CTX } else { ZERO_UC };
        table.iter().find(|e| e.0 == a).expect("a Zero row's register is in the table").2
    }

    #[test]
    fn the_saved_registers_pass_and_the_gate_reads_nothing_else() {
        // Must change nothing: the in-force values of every saved draw (triangle list, triangle strip, the rectangle list with
        // its own out-primitive class) are accepted, with the index type register at either value the saves carry.
        let mut r = saved();
        assert_eq!(gate(&r), Ok(()));
        r.set(Space::Uc, 0x242, 6);
        assert_eq!(gate(&r), Ok(()));
        r.set(Space::Uc, 0x242, 7);
        set(&mut r, 0x28A6C, 3);
        assert_eq!(gate(&r), Ok(()));
        // The sizing fields of the saves at other values change nothing.
        let mut other = saved();
        for (a, v) in [(0x287FC, 0x3FF), (0x28A44, !0), (0x28AAC, 0x7FFF), (0x28B38, 0x7FF), (0x28B4C, 0x3_FFFF), (0x28B50, !0)] {
            set(&mut other, a, v);
        }
        assert_eq!(gate(&other), Ok(()));
    }

    #[test]
    fn ge_indx_offset_takes_every_value_and_the_other_uconfig_rows_keep_their_names() {
        // The saved value 0 and every other value pass the gate (the draw recorder takes the offset as vertexOffset / firstVertex);
        // the other zero-only uconfig registers keep their own names.
        for v in [0, 1, 0x7FFF_FFFF, 0x8000_0000, u32::MAX] {
            let mut r = saved();
            r.set(Space::Uc, 0x24A, v);
            assert_eq!(gate(&r), Ok(()), "offset {v:#x}");
        }
        for bit in 0..32u32 {
            let mut r = saved();
            r.set(Space::Uc, 0x24A, 1 << bit);
            assert_eq!(gate(&r), Ok(()), "bit {bit}");
        }
        let mut other = saved();
        other.set(Space::Uc, (0x30988 - 0x30000) / 4, 1);
        assert_eq!(gate(&other), Err("vgt_state_unproven:GE_USER_VGPR_EN"));
    }

    #[test]
    fn every_row_of_the_round_is_exercised_by_its_value() {
        let mut done = 0;
        for &(row, space, addr, n, stride, lo, hi, class) in ROWS {
            for k in 0..n {
                let a = addr + k * stride;
                let m = mask(lo, hi);
                match class {
                    Class::Acts => {}
                    Class::Any => {
                        // Every value of the field, the all-ones one included, and nothing else changes.
                        for v in [0, 1 << lo, m, m & 0x5555_5555, m & 0xAAAA_AAAA] {
                            let mut r = saved();
                            let keep = get(&r, space, a) & !m;
                            put(&mut r, space, a, keep | v);
                            assert_eq!(gate(&r), Ok(()), "{row} at {a:#x} value {v:#x}");
                        }
                    }
                    Class::Zero => {
                        let name = zero_name_of(space, a);
                        // 0 is the saved value; any other value, the lowest bit alone included, refuses by the register's name.
                        let mut r = saved();
                        let kept = get(&r, space, a) & !m;
                        put(&mut r, space, a, kept);
                        assert_eq!(gate(&r), Ok(()), "{row} at {a:#x} zero");
                        for v in [1 << lo, m, 1 << hi] {
                            let mut r = saved();
                            let with = get(&r, space, a) | v;
                            put(&mut r, space, a, with);
                            assert_eq!(gate(&r), Err(name), "{row} at {a:#x} value {v:#x}");
                        }
                    }
                    Class::Identity => {
                        let &(_, want, name) = INDEX_IDENTITY.iter().find(|r| r.0 == a).unwrap();
                        assert_eq!(m, u32::MAX, "{row}");
                        let mut r = saved();
                        for indexed in [false, true] {
                            put(&mut r, space, a, want);
                            assert_eq!(super::gate(&r, indexed).map(|_| ()), Ok(()), "{row}");
                            for v in (0..32).map(|bit| want ^ (1 << bit)).chain([!want, 0x10]) {
                                put(&mut r, space, a, v);
                                assert_eq!(super::gate(&r, indexed), Err(name), "{row} value {v:#x}");
                            }
                        }
                    }
                    Class::Stage => {
                        // The fields the engine has no form for refuse at each of their values but 0; the two the engine needs
                        // (primgen, passthrough) refuse at 0 and pass at 1: `STAGE_RULES` carries the field's bits.
                        let rule = STAGE_RULES.iter().find(|r| r.0 == m).unwrap_or_else(|| panic!("{row}: no stage rule for mask {m:#x}"));
                        let base = saved();
                        let at = |v: u32| {
                            let mut r = base.clone();
                            let kept = get(&base, space, a) & !m;
                            put(&mut r, space, a, kept | v);
                            r
                        };
                        if rule.1 == 0 {
                            assert_eq!(gate(&at(0)), Ok(()), "{row}");
                            for v in (1..=m >> lo).map(|x| x << lo) {
                                assert_eq!(gate(&at(v)), Err(rule.2), "{row} value {v:#x}");
                            }
                        } else {
                            assert_eq!(gate(&at(m)), Ok(()), "{row}");
                            assert_eq!(gate(&at(0)), Err(rule.2), "{row}");
                        }
                    }
                    Class::EsEn => {
                        let at = |v: u32| {
                            let mut r = saved();
                            let kept = get(&r, space, a) & !m;
                            put(&mut r, space, a, kept | v << lo);
                            r
                        };
                        assert_eq!(gate(&at(0)), Ok(()), "{row} ES_STAGE_OFF");
                        assert_eq!(gate(&at(2)), Ok(()), "{row} ES_STAGE_REAL");
                        assert_eq!(gate(&at(1)), Err("vgt_stage_unsupported:es_en"), "{row} ES_STAGE_DS");
                        assert_eq!(gate(&at(3)), Err("vgt_stage_unsupported:es_en"), "{row} reserved");
                    }
                    Class::NoMsg => {
                        for v in [0, m] {
                            let mut r = saved();
                            let kept = get(&r, space, a) & !m;
                            put(&mut r, space, a, kept | v);
                            assert_eq!(gate(&r), Ok(()), "{row} value {v:#x}");
                            // With PRIMGEN_PASSTHRU_EN clear the draw is the passthrough rule's refusal, whatever bit 26 holds.
                            let cleared = (get(&r, space, a) & !(1 << 25)) | v;
                            put(&mut r, space, a, cleared);
                            assert_eq!(gate(&r), Err("vgt_stage_unsupported:primgen_passthru_off"), "{row} value {v:#x}");
                        }
                    }
                    Class::OutPrim => {
                        // The class of the draw's primitive: points 0, lines 1, triangles 2, rectangles 3 and 4; every other value refuses.
                        for (prim, class) in [(1u32, 0u32), (2, 1), (3, 1), (4, 2), (5, 2), (6, 2), (7, 3), (17, 4)] {
                            for out in 0..=m {
                                let mut r = saved();
                                r.set(Space::Uc, 0x242, prim);
                                set(&mut r, a, out);
                                assert_eq!(gate(&r), if out == class { Ok(()) } else { Err(OUT_PRIM_DIFFERS) }, "{row} prim {prim} out {out}");
                            }
                        }
                    }
                }
                done += 1;
            }
        }
        assert!(done >= 204, "the round's rows: {done}");
    }

    #[test]
    fn the_counted_any_registers_take_every_value_are_named_when_nonzero_and_count_nothing_in_the_saves() {
        // Rows ctx-458 to 467, 655, 660 to 679, 728, 738 to 749, 754, 756 to 758, 874.. 880 (cgshdwavefields): the legacy grouper and enhancement
        // registers and the registers the command processor writes itself take every value, so a draw is not refused for them, and each is
        // named by the census when it holds a nonzero value. Where it must change nothing: the registers of the saves count nothing.
        assert_eq!(no_effect_nonzero(&saved()), Vec::<&str>::new());
        assert_eq!(ANY_COUNTED.len(), 21);
        for &(a, m, name) in ANY_COUNTED {
            assert!(!ZERO_CTX.iter().any(|e| e.0 == a), "{name}: no longer a Zero register");
            assert_ne!(m, 0);
            for v in [1u32 << m.trailing_zeros(), m, m & 0x5555_5555, m & 0xAAAA_AAAA, 1 << (31 - m.leading_zeros())] {
                let mut r = saved();
                set(&mut r, a, v);
                assert_eq!(gate(&r), Ok(()), "{name} = {v:#x}");
                assert_eq!(no_effect_nonzero(&r), vec![name], "{name} = {v:#x}");
            }
        }
        // All of them at once, all bits (reserved bits outside the fields too): still drawn, every name counted once.
        let mut all = saved();
        for &(a, _, _) in ANY_COUNTED {
            set(&mut all, a, u32::MAX);
        }
        assert_eq!(gate(&all), Ok(()));
        assert_eq!(no_effect_nonzero(&all).len(), ANY_COUNTED.len());
    }

    #[test]
    fn the_registers_the_round_leaves_refused_still_refuse_by_their_names_beside_the_counted_ones() {
        // Stream-out, tessellation, GS, stereo, user VGPRs, primitive id and the index clamp keep their names, with the counted registers all set.
        let mut base = saved();
        for &(a, _, _) in ANY_COUNTED {
            set(&mut base, a, u32::MAX);
        }
        assert_eq!(gate(&base), Ok(()));
        for (a, name) in [
            (0x28AD0, "vgt_state_unproven:VGT_STRMOUT_BUFFER_SIZE"),
            (0x28B98, "vgt_state_unproven:VGT_STRMOUT_BUFFER_CONFIG"),
            (0x28A14, "vgt_state_unproven:VGT_HOS_CNTL"),
            (0x28B6C, "vgt_state_unproven:VGT_TF_PARAM"),
            (0x28A40, "vgt_state_unproven:VGT_GS_MODE"),
            (0x28A84, "vgt_state_unproven:VGT_PRIMITIVEID_EN"),
            (0x28400, "vgt_state_unproven:VGT_MAX_VTX_INDX"),
            (0x28404, "vgt_state_unproven:VGT_MIN_VTX_INDX"),
            (0x28AA0, "vgt_state_unproven:VGT_INSTANCE_STEP_RATE"),
        ] {
            let mut r = base.clone();
            set(&mut r, a, 1);
            assert_eq!(gate(&r), Err(name), "{a:#x}");
        }
        // EN_STEREO is bit 8 of GE_STEREO_CNTL (bits 2:0 RT_SLICE and 6:3 VIEWPORT change nothing while the payload is off).
        for (a, bit, name) in [(0x3097C, 0x100, "vgt_state_unproven:GE_STEREO_CNTL"), (0x30988, 1, "vgt_state_unproven:GE_USER_VGPR_EN")] {
            let mut r = base.clone();
            r.set(Space::Uc, (a - 0x30000) / 4, bit);
            assert_eq!(gate(&r), Err(name), "{a:#x}");
        }
    }

    #[test]
    fn cp3resid_vgt_acceptance_tables_are_proof_inputs() {
        use super::super::super::regs::regvalid::{DRAW_CTX, DRAW_UC, Gate};
        for (rules, entries) in [(ZERO_CTX, DRAW_CTX), (ZERO_UC, DRAW_UC), (INDEX_IDENTITY, DRAW_CTX)] {
            for &(addr, _, _) in rules {
                assert!(entries.iter().any(|e| e.addr == addr && e.gate == Gate::Always), "proof for VGT input {addr:#x}");
            }
        }
        // VGT_ENHANCE already had an unconditional proof rule before the residual repair.
        let counted_and_already_gated: Vec<_> = ANY_COUNTED.iter().filter(|&&(addr, _, _)| {
            DRAW_CTX.iter().any(|e| e.addr == addr)
        }).map(|&(addr, _, _)| addr).collect();
        assert_eq!(counted_and_already_gated, [0x28A50]);
    }

    #[test]
    fn vgt_zero_fields_and_index_identity_agree_with_context_clear() {
        let before = Regs::fresh();
        let mut cleared = before.clone();
        cleared.clear_context();
        let mut seen = std::collections::BTreeSet::new();
        for (space, rules) in [(Space::Ctx, ZERO_CTX), (Space::Uc, ZERO_UC)] {
            for &(addr, mask, name) in rules {
                assert!(seen.insert(addr), "{addr:#x} twice");
                assert_ne!(mask, 0);
                assert_eq!(cleared.by_addr(addr) & mask, 0, "{name} mask {mask:#x}");
                if space == Space::Uc {
                    assert_eq!(cleared.by_addr(addr), before.by_addr(addr), "{name}");
                }
            }
        }
        for &(addr, want, name) in INDEX_IDENTITY {
            assert!(seen.insert(addr), "{addr:#x} twice");
            assert!(cleared.proven_addr(addr), "{name}");
            assert_eq!(cleared.by_addr(addr), want, "{name}");
        }
        assert_eq!(cleared.by_addr(0x28A94) & !1, 0);
        assert_eq!(cleared.by_addr(0x28A6C) & 0x3F, 2);
        assert_eq!(gate(&cleared), Err("vgt_stage_unsupported:primgen_passthru_off"));
        // The clear image leaves passthrough off. Binding the supported NGG stage supplies this bit.
        let stages = cleared.by_addr(0x28B54);
        set(&mut cleared, 0x28B54, stages | 1 << 25);
        cleared.set(Space::Uc, 0x242, 4);
        assert_eq!(gate(&cleared), Ok(()));
        assert_eq!(super::gate(&cleared, true).map(|_| ()), Ok(()));
    }

    #[test]
    fn raster_zero_fields_agree_with_context_clear() {
        use super::super::super::drawstate::{FIELDS, Kind};
        let mut cleared = Regs::fresh();
        cleared.clear_context();
        for field in FIELDS.iter().filter(|f| f.kind == Kind::Is(0)) {
            let mask = (u32::MAX >> (32 - field.bits)) << field.lo;
            for i in 0..field.count {
                let addr = field.addr + i * field.stride;
                assert_eq!(cleared.by_addr(addr) & mask, 0, "{} at {addr:#x}", field.name);
            }
        }
    }

    #[test]
    fn a_draw_initiator_is_the_one_plain_value_and_a_refusal_names_the_field() {
        assert_eq!(initiator(2, 2), Ok(()));
        assert_eq!(initiator(0, 0), Ok(()));
        // SOURCE_SELECT: each value other than the form's own (IMMEDIATE, RESERVED, and the other of DMA / AUTO_INDEX).
        for (v, src) in [(1, 0), (3, 0), (2, 0), (0, 2), (1, 2), (3, 2)] {
            assert_eq!(initiator(v, src), Err("draw_initiator_unsupported:source_select"), "{v} {src}");
        }
        assert_eq!(initiator(2 | 4, 2), Err("draw_initiator_unsupported:major_mode"));
        assert_eq!(initiator(2 | 8, 2), Err("draw_initiator_unsupported:major_mode"));
        assert_eq!(initiator(2 | 0x10, 2), Err("draw_initiator_unsupported:sprite_en"));
        // NOT_EOP is taken (`NOT_EOP`): the same draw, whatever else is plain.
        assert_eq!(initiator(0x20, 0), Ok(()));
        assert_eq!(initiator(2 | 0x20, 2), Ok(()));
        assert_eq!(initiator(0x20 | 0x40, 0), Err("draw_initiator_unsupported:use_opaque"));
        assert_eq!(initiator(2 | 0x20, 0), Err("draw_initiator_unsupported:source_select"));
        assert_eq!(initiator(2 | 0x40, 2), Err("draw_initiator_unsupported:use_opaque"));
        for rt in 1..8u32 {
            assert_eq!(initiator(2 | rt << 29, 2), Err("draw_initiator_unsupported:reg_rt_index"));
        }
        assert_eq!(initiator(2 | 0x80, 2), Err("draw_initiator_unsupported:reserved_bits"));
        assert_eq!(initiator(2 | 1 << 28, 2), Err("draw_initiator_unsupported:reserved_bits"));
    }

    #[test]
    fn stages_reserved_bits_refuse_and_passthru_no_msg_is_the_same_draw() {
        // Rows ctx-831 and the undefined bits 27 to 31 of VGT_SHADER_STAGES_EN (Mesa gfx103.json ends the register at bit 26).
        let at = |v: u32| {
            let mut r = saved();
            set(&mut r, 0x28B54, v);
            r
        };
        let game = 0x0200_2000;
        assert_eq!(gate(&at(game)), Ok(()));
        // PRIMGEN_PASSTHRU_NO_MSG with PRIMGEN_PASSTHRU_EN: the same draw as without it (the gate and the stage names do not move).
        assert_eq!(gate(&at(game | 1 << 26)), Ok(()));
        assert_eq!(gate(&at(game & !(1 << 25) | 1 << 26)), Err("vgt_stage_unsupported:primgen_passthru_off"));
        for bit in 27..32 {
            assert_eq!(gate(&at(game | 1 << bit)), Err("vgt_stage_unsupported:reserved_bits"), "bit {bit}");
            assert_eq!(gate(&at(game | 1 << 26 | 1 << bit)), Err("vgt_stage_unsupported:reserved_bits"), "bit {bit} with no_msg");
        }
        assert_eq!(gate(&at(game | 0xF800_0000)), Err("vgt_stage_unsupported:reserved_bits"));
        // Another field first keeps its own name (the order of the rules).
        assert_eq!(gate(&at(game | 1 << 27 | 1 << 5)), Err("vgt_stage_unsupported:gs_en"));
        // The fields the saves leave at other values (fast launch refused, wave size, primgroup size) keep their names and acceptance.
        assert_eq!(gate(&at(game | 1 << 22 | 1 << 21 | 1 << 23)), Ok(()));
        assert_eq!(gate(&at(game | 0x0007_8000)), Ok(()));
    }

    #[test]
    fn gs_out_prim_reserved_bits_refuse_and_rect_needs_the_rect_class() {
        // Rows ctx-733 to 737: OUTPRIM_TYPE is the class of the draw's primitive; the bits no source defines (6, 7, 14, 15, 28 to 30) are zero only.
        for bit in (6..8).chain(14..16).chain(28..31) {
            let mut r = saved();
            set(&mut r, 0x28A6C, 2 | 1 << bit);
            assert_eq!(gate(&r), Err("vgt_state_unproven:VGT_GS_OUT_PRIM_TYPE"), "bit {bit}");
        }
        // The per-stream fields (8 to 13, 16 to 27, 31) pass beside the saved class (their own test: `per_stream_output_types_...`).
        for bit in (8..14).chain(16..28).chain([31]) {
            let mut r = saved();
            set(&mut r, 0x28A6C, 2 | 1 << bit);
            assert_eq!(gate(&r), Ok(()), "bit {bit}");
        }
        // The rectangle types have a class of their own (PAL VGT_GS_OUTPRIM_TYPE: RECT_2D 3 for type 7, RECTLIST 4 for type 17).
        for (prim, class) in [(7u32, 3u32), (17, 4)] {
            for out in 0..64 {
                let mut r = saved();
                r.set(Space::Uc, 0x242, prim);
                set(&mut r, 0x28A6C, out);
                assert_eq!(gate(&r), if out == class { Ok(()) } else { Err(OUT_PRIM_DIFFERS) }, "prim {prim} out {out}");
            }
        }
        // A type with no class (adjacency, patch, quad, ...) reads no class: the primitive rule of the draw refuses it, not this register.
        for prim in [0u32, 8, 9, 10, 16, 18, 19, 21, 63] {
            let mut r = saved();
            r.set(Space::Uc, 0x242, prim);
            for out in [0u32, 2, 3, 4, 63] {
                set(&mut r, 0x28A6C, out);
                assert_eq!(gate(&r), Ok(()), "prim {prim} out {out}");
            }
        }
    }

    #[test]
    fn per_stream_output_types_are_taken_while_no_stream_is_written_or_rasterized_from_them() {
        // Rows COVVGT-0003 to 0006 (ctx-734 to 737): OUTPRIM_TYPE_1 [13:8], _2 [21:16], _3 [27:22] and UNIQUE_TYPE_PER_STREAM [31] take every value
        // (the 6-bit fields at 0, 1, 2, 3 and 63) while only stream 0 can reach the rasterizer: every draw is made under VGT_STRMOUT_CONFIG = 0.
        use super::super::super::drawstate::{assembly, refusal};
        for (lo, bits) in [(8u32, 6u32), (16, 6), (22, 6), (31, 1)] {
            let top = (1u32 << bits) - 1;
            for v in [0, 1, 2, 3, top].into_iter().filter(|&v| v <= top) {
                for class in [2u32, 3] {
                    let mut r = saved();
                    r.set(Space::Uc, 0x242, if class == 2 { 4 } else { 7 });
                    set(&mut r, 0x28A6C, class | v << lo);
                    assert_eq!(gate(&r), Ok(()), "field at {lo} = {v} class {class}");
                    // A wrong stream-0 class still gives its own name.
                    set(&mut r, 0x28A6C, (class ^ 1) | v << lo);
                    assert_eq!(gate(&r), Err(OUT_PRIM_DIFFERS), "field at {lo} = {v} wrong class");
                }
            }
        }
        // All four per-stream fields at their all-ones value together, and the saved word (2) alone.
        let mut all = saved();
        set(&mut all, 0x28A6C, 2 | 0x3F << 8 | 0x3F << 16 | 0x3F << 22 | 1 << 31);
        assert_eq!(gate(&all), Ok(()));
        assert_eq!(gate(&saved()), Ok(()));
        // The registers that would make a stream matter stay refused by the draw state, whatever the types hold: STREAMOUT_1_EN (bit 1), RAST_STREAM = 1
        // (bits 6:4), RAST_STREAM_MASK (bits 11:8) and USE_RAST_STREAM_MASK (bit 31).
        for strmout in [1u32 << 1, 1 << 4, 1 << 8, 1 << 31, 0xF] {
            assert_eq!(assembly(0, 0, 0, strmout, 0xFFFF, false), Err(refusal::STREAMOUT), "VGT_STRMOUT_CONFIG {strmout:#x}");
        }
        assert_eq!(assembly(0, 0, 0, 0, 0xFFFF, false), Ok(()));
    }

    #[test]
    fn stage_sets_are_named_and_refused_until_their_route_lands() {
        // Rows COVVGT-0007, 0008, 0010, 0012 and 0017: the sets of radv `radv_emit_vgt_shader_config_gfx6`, built from the field values.
        let (ls_on, hs_on, dyn_hs, es_ds, es_real, gs_on, primgen, passthru) = (1u32, 1u32 << 2, 1u32 << 8, 1u32 << 3, 2u32 << 3, 1u32 << 5, 1u32 << 13, 1u32 << 25);
        let tess = ls_on | hs_on | dyn_hs | es_ds | primgen;
        let sets = [
            (0x0200_2000u32, StageSet::Vertex),
            (primgen | es_real | passthru, StageSet::Vertex),
            (primgen | es_real | gs_on, StageSet::Geometry),
            (tess, StageSet::Tess),
            (tess | passthru, StageSet::Tess),
            (tess | gs_on, StageSet::TessGeometry),
        ];
        for (word, want) in sets {
            assert_eq!(stage_set(word), Ok(want), "{word:#x}");
            let mut r = saved();
            set(&mut r, 0x28B54, word);
            match want {
                StageSet::Vertex | StageSet::Geometry => assert_eq!(super::gate(&r, false), Ok(want), "{word:#x}"),
                _ => {
                    // Same refusal as before the sets were named (the first failing rule of the word).
                    assert_eq!(gate(&r), Err(stage_name(word)), "{word:#x}");
                    assert!(gate(&r).unwrap_err().starts_with("vgt_stage_unsupported:"), "{word:#x}");
                }
            }
        }
        assert_eq!(stage_name(primgen | es_real | gs_on), "vgt_stage_unsupported:gs_en");
        assert_eq!(stage_name(tess), "vgt_stage_unsupported:ls_en");
        // Sets with a field the engine owns elsewhere or a bit no source defines are not sets: they keep the name of the first failing rule.
        for (word, name) in [
            (tess | 1 << 6, "vgt_stage_unsupported:ls_en"),
            (primgen | es_real | gs_on | 1 << 14, "vgt_stage_unsupported:gs_en"),
            (primgen | es_real | gs_on | 1 << 27, "vgt_stage_unsupported:gs_en"),
            (primgen | es_real | gs_on | 1 << 26, "vgt_stage_unsupported:gs_en"),
            (tess | gs_on | passthru, "vgt_stage_unsupported:ls_en"),
            (primgen | es_ds | ls_on | hs_on, "vgt_stage_unsupported:ls_en"),
        ] {
            assert!(matches!(stage_set(word), Err(n) if n == name), "{word:#x}");
            let mut r = saved();
            set(&mut r, 0x28B54, word);
            assert_eq!(gate(&r), Err(name), "{word:#x}");
        }
        // Every LS_EN, GS_FAST_LAUNCH value, and DYNAMIC_HS or HS_EN alone, keeps its name beside the saved word.
        for v in 1..4u32 {
            let mut r = saved();
            set(&mut r, 0x28B54, 0x0200_2000 | v);
            assert_eq!(gate(&r), Err("vgt_stage_unsupported:ls_en"), "LS_EN {v}");
            assert!(stage_set(0x0200_2000 | v).is_err());
            let mut r = saved();
            set(&mut r, 0x28B54, 0x0200_2000 | v << 19);
            assert_eq!(gate(&r), Err("vgt_stage_unsupported:gs_fast_launch"), "GS_FAST_LAUNCH {v}");
        }
        for (bit, name) in [(2u32, "hs_en"), (8, "dynamic_hs")] {
            let mut r = saved();
            set(&mut r, 0x28B54, 0x0200_2000 | 1 << bit);
            assert_eq!(gate(&r), Err(match name { "hs_en" => "vgt_stage_unsupported:hs_en", _ => "vgt_stage_unsupported:dynamic_hs" }));
            assert!(stage_set(0x0200_2000 | 1 << bit).is_err());
        }
    }

    /// The registers of a tessellation draw: the saved ones with the game's hull program's values (`hs_main`: TF_PARAM 0x40069, LS_HS_CONFIG 0xC355, tess
    /// levels 1 to 64; no ring register: the rings are the engine's), the stage word of the set with passthrough, a patch list and OUTPRIM_TYPE TRISTRIP.
    fn tess_draw() -> Regs {
        let mut r = saved();
        for (a, v) in [(0x28B54, 0x0200_2000 | 1 | 1 << 2 | 1 << 3 | 1 << 8), (0x28B6C, 0x40069), (0x28B58, 0xC355), (0x28A18, 64f32.to_bits()), (0x28A1C, 1f32.to_bits()), (0x28A6C, 2)] {
            set(&mut r, a, v);
        }
        r.set(Space::Uc, 0x242, 9);
        r
    }

    fn device() -> super::super::tess_form::TessDevice {
        super::super::tess_form::TessDevice { tessellation_shader: true, max_tessellation_generation_level: 64, max_tessellation_patch_size: 32 }
    }

    /// A vertex-only draw changes nothing: its route is the vertex form with or without a tessellation device, and records no chunk, no barrier, no
    /// upload and no hull pass (`tess::Recorded::default()`); every other refusal keeps its name; the tessellation set is the route only when the caller
    /// turned the route on.
    #[test]
    fn vertex_only_draw_records_what_it_did() {
        use super::super::tess::{route, Recorded, Route};
        let dev = device();
        assert_eq!(route(&saved(), false, None), Ok(Route::Vertex));
        assert_eq!(route(&saved(), false, Some(&dev)), Ok(Route::Vertex));
        assert_eq!(Recorded::default(), Recorded { chunks: 0, barriers: 0, uploads: 0 });
        // The tessellation set: the vertex gate's name with no device; the form with one.
        assert_eq!(route(&tess_draw(), false, None), Err("vgt_stage_unsupported:ls_en"));
        assert!(matches!(route(&tess_draw(), false, Some(&dev)), Ok(Route::Tess(_))));
        // A refusal that is not the tessellation set keeps its name with a device too (a changed stage word of the vertex form, an indexed restart).
        let mut other = saved();
        set(&mut other, 0x28B54, 0x0200_2000 | 1 << 5);
        assert_eq!(route(&other, false, Some(&dev)), route(&other, false, None));
        assert!(route(&other, false, None).is_err());
    }

    /// Rows COVVGT-0007 (LS_EN), 0008 (HS_EN), 0012 (DYNAMIC_HS) and the registers the set takes (VGT_HOS_MAX_TESS_LEVEL, VGT_HOS_MIN_TESS_LEVEL,
    /// VGT_LS_HS_CONFIG, VGT_TF_PARAM): the tessellation set's own gate gives its form, and every other word keeps its name.
    #[test]
    fn tess_set_gates_to_its_form_and_every_other_word_keeps_its_name() {
        let form = tess_gate(&tess_draw(), false, &device()).expect("the game's hull program's registers are a tessellation draw");
        assert_eq!((form.config.patches, form.config.input_cp, form.config.output_cp), (85, 3, 3));
        // The vertex gate refuses the same registers under the name it always gave (the first failing rule of the stage word).
        assert_eq!(gate(&tess_draw()), Err("vgt_stage_unsupported:ls_en"));
        // The vertex form is no tessellation draw, and the saved word still gates as the vertex form.
        assert_eq!(tess_gate(&saved(), false, &device()), Err(stage_name(0x0200_2000)));
        assert_eq!(gate(&saved()), Ok(()));
        // Every LS_EN, HS_EN, ES_EN, GS_EN, DYNAMIC_HS and PRIMGEN_PASSTHRU_EN value: exactly one combination is the tessellation set with passthrough.
        for ls in 0..4u32 {
            for hs in 0..2u32 {
                for es in 0..4u32 {
                    for gs in 0..2u32 {
                        for dyn_hs in 0..2u32 {
                            for passthru in 0..2u32 {
                                let word = 0x0000_2000 | ls | hs << 2 | es << 3 | gs << 5 | dyn_hs << 8 | passthru << 25;
                                let mut r = tess_draw();
                                set(&mut r, 0x28B54, word);
                                let got = tess_gate(&r, false, &device());
                                let is_set = (ls, hs, es, gs, dyn_hs, passthru) == (1, 1, 1, 0, 1, 1);
                                assert_eq!(got.is_ok(), is_set, "{word:#x}: {got:?}");
                                if !is_set {
                                    let name = got.unwrap_err();
                                    // Names the stage rules give, the passthrough rule of this set, or the vertex set's (a vertex word is not a tessellation draw).
                                    assert!(name.starts_with("vgt_stage_unsupported"), "{word:#x}: {name}");
                                }
                            }
                        }
                    }
                }
            }
        }
        // The other wave sizes and bits of the word: HS_W32_EN is read (a form field), GS_W32_EN and VS_W32_EN are not rules.
        let mut r = tess_draw();
        let with_w32 = ctx(&r, 0x28B54) | 1 << 21;
        set(&mut r, 0x28B54, with_w32);
        assert!(tess_gate(&r, false, &device()).unwrap().hull_wave32);
        // The registers the set takes are no longer zero-only there, and every other register of the zero list still is.
        for (a, name) in [(0x28A14, "vgt_state_unproven:VGT_HOS_CNTL"), (0x28A40, "vgt_state_unproven:VGT_GS_MODE"), (0x28B90, "vgt_state_unproven:VGT_GS_INSTANCE_CNT"), (0x28B98, "vgt_state_unproven:VGT_STRMOUT_BUFFER_CONFIG")] {
            let mut r = tess_draw();
            set(&mut r, a, 1);
            assert_eq!(tess_gate(&r, false, &device()), Err(name));
        }
        for (a, name) in [(0x28400u32, "vgt_state_unproven:VGT_MAX_VTX_INDX")] {
            let mut r = tess_draw();
            set(&mut r, a, 7);
            assert_eq!(tess_gate(&r, false, &device()), Err(name));
        }
        // A tessellation draw with another primitive type, or restart on an indexed draw, or an output class that is not what the tessellator makes.
        let mut r = tess_draw();
        r.set(Space::Uc, 0x242, 4);
        assert_eq!(tess_gate(&r, false, &device()), Err(TESS_NOT_PATCH));
        let mut r = tess_draw();
        set(&mut r, 0x28A94, 1);
        assert_eq!(tess_gate(&r, true, &device()), Err(TESS_PATCH_RESTART));
        assert!(tess_gate(&r, false, &device()).is_ok(), "a draw that is not indexed compares no index");
        set(&mut r, 0x28A94, 4);
        assert_eq!(tess_gate(&r, true, &device()), Err("vgt_state_unproven:VGT_MULTI_PRIM_IB_RESET_EN"));
        for (out, name) in [(0u32, Err(OUT_PRIM_DIFFERS)), (1, Err(OUT_PRIM_DIFFERS)), (3, Err(OUT_PRIM_DIFFERS)), (2, Ok(()))] {
            let mut r = tess_draw();
            set(&mut r, 0x28A6C, out);
            assert_eq!(tess_gate(&r, false, &device()).map(|_| ()), name, "OUTPRIM_TYPE {out}");
        }
        // Point mode wants POINTLIST, isolines LINESTRIP (TF_PARAM: TYPE 0 with TOPOLOGY 1, or TOPOLOGY 0 with any type).
        let mut r = tess_draw();
        set(&mut r, 0x28B6C, 0x40069 & !(7 << 5));
        assert_eq!(tess_gate(&r, false, &device()), Err(OUT_PRIM_DIFFERS));
        set(&mut r, 0x28A6C, 0);
        assert!(tess_gate(&r, false, &device()).is_ok());
        let mut r = tess_draw();
        set(&mut r, 0x28B6C, 0x40069 & !(3 | 7 << 5) | 1 << 5);
        set(&mut r, 0x28A6C, 1);
        assert!(tess_gate(&r, false, &device()).is_ok());
        // The device: no tessellation shader, a level over its maximum, a patch size over it.
        for (dev, name) in [
            (super::super::tess_form::TessDevice { tessellation_shader: false, ..device() }, super::super::tess_form::STAGE_NOT_OFFERED),
            (super::super::tess_form::TessDevice { max_tessellation_generation_level: 32, ..device() }, super::super::tess_form::LEVEL_OVER_DEVICE),
            (super::super::tess_form::TessDevice { max_tessellation_patch_size: 2, ..device() }, super::super::tess_form::PATCH_OVER_DEVICE),
        ] {
            assert_eq!(tess_gate(&tess_draw(), false, &dev), Err(name));
        }
    }

    #[test]
    fn stereo_viewport_and_slice_change_nothing_while_the_payload_is_off() {
        // Rows sh-652 to 654: RT_SLICE (2:0) and VIEWPORT (6:3) take every value with EN_STEREO clear and the draw payload enables off.
        for v in 0..8u32 {
            for vp in 0..16u32 {
                let mut r = saved();
                r.set(Space::Uc, (0x3097C - 0x30000) / 4, v | vp << 3);
                assert_eq!(gate(&r), Ok(()), "slice {v} viewport {vp}");
            }
        }
        // EN_STEREO (bit 8) and every undefined bit (7, 9..31) refuse by name.
        for bit in [7, 8, 9, 15, 31] {
            let mut r = saved();
            r.set(Space::Uc, (0x3097C - 0x30000) / 4, 1 << bit);
            assert_eq!(gate(&r), Err("vgt_state_unproven:GE_STEREO_CNTL"), "bit {bit}");
        }
        // The payload enables that would bring the two values to a draw stay refused (VGT_DRAW_PAYLOAD_CNTL EN_REG_RT_INDEX and EN_DRAW_VP).
        for bit in [1, 3, 4] {
            let mut r = saved();
            r.set(Space::Uc, (0x3097C - 0x30000) / 4, 5 | 3 << 3);
            set(&mut r, 0x28A98, 1 << bit);
            assert_eq!(gate(&r), Err("vgt_state_unproven:VGT_DRAW_PAYLOAD_CNTL"), "payload bit {bit}");
        }
        // Bit 6 (EN_VRS_RATE) is not a payload value of the two: it enables the draw's own GE_VRS_RATE (`shading_rate.rs`, ctx-764 Acts), so this gate
        // takes it, with or without the stereo values set, and the refused bits above still refuse beside it.
        let mut r = saved();
        r.set(Space::Uc, (0x3097C - 0x30000) / 4, 5 | 3 << 3);
        set(&mut r, 0x28A98, 1 << 6);
        assert_eq!(gate(&r), Ok(()), "EN_VRS_RATE alone is another rule's field");
        set(&mut r, 0x28A98, 1 << 6 | 1 << 4);
        assert_eq!(gate(&r), Err("vgt_state_unproven:VGT_DRAW_PAYLOAD_CNTL"), "EN_VRS_RATE does not admit EN_DRAW_VP");
    }

    #[test]
    fn gs_instance_count_and_user_vgprs_refuse_every_bit_the_register_could_hold() {
        // Rows ctx-863 to 865 and sh-658 to 660: zero only, the undefined bits too; the saved zero passes.
        for bit in 0..32 {
            let mut r = saved();
            set(&mut r, 0x28B90, 1 << bit);
            assert_eq!(gate(&r), Err("vgt_state_unproven:VGT_GS_INSTANCE_CNT"), "bit {bit}");
            let mut r = saved();
            r.set(Space::Uc, (0x30988 - 0x30000) / 4, 1 << bit);
            assert_eq!(gate(&r), Err("vgt_state_unproven:GE_USER_VGPR_EN"), "bit {bit}");
        }
        assert_eq!(gate(&saved()), Ok(()));
    }

    #[test]
    fn match_all_bits_is_taken_for_an_indexed_draw_and_every_other_bit_of_the_word_refuses() {
        // Row ctx-760 and the restart word: bit 0 RESET_EN and bit 1 MATCH_ALL_BITS (gc_10_3_0_sh_mask.h) are the only defined bits.
        let at = |v: u32| {
            let mut r = saved();
            set(&mut r, 0x28A94, v);
            r
        };
        for v in 0..4 {
            assert_eq!(super::gate(&at(v), true).map(|_| ()), Ok(()), "word {v}");
            assert_eq!(super::gate(&at(v), false).map(|_| ()), Ok(()), "word {v} without an index to compare");
        }
        for bit in 2..32 {
            assert_eq!(super::gate(&at(1 | 1 << bit), true), Err("vgt_state_unproven:VGT_MULTI_PRIM_IB_RESET_EN"), "bit {bit}");
        }
    }

    #[test]
    fn not_eop_draws_the_same() {
        // Row COVVGT-0048 NOT_EOP (bit 5): taken for both draw forms, with every other field plain; nothing else of the word moves.
        for (source, v) in [(2, 2 | 0x20), (0, 0x20)] {
            assert_eq!(initiator(v, source), Ok(()));
            assert_eq!(initiator(source, source), Ok(()));
            for (bit, name) in [(2, "major_mode"), (4, "sprite_en"), (6, "use_opaque"), (7, "reserved_bits"), (28, "reserved_bits"), (29, "reg_rt_index")] {
                assert_eq!(initiator(v | 1 << bit, source), Err(match name {
                    "major_mode" => "draw_initiator_unsupported:major_mode",
                    "sprite_en" => "draw_initiator_unsupported:sprite_en",
                    "use_opaque" => "draw_initiator_unsupported:use_opaque",
                    "reserved_bits" => "draw_initiator_unsupported:reserved_bits",
                    _ => "draw_initiator_unsupported:reg_rt_index",
                }), "bit {bit}");
            }
        }
    }

    #[test]
    fn a_geometry_word_takes_its_own_output_class_and_keeps_instancing_refused() {
        // Rows COVVGT-0010 (GS_EN), 0021 to 0023 (VGT_GS_INSTANCE_CNT) and the geometry stage set: the word of an NGG geometry shader is a drawn set;
        // its output class is OUTPRIM_TYPE itself (points, lines, triangles), the rectangle classes and the reserved values keep a name each, and
        // GS instancing (every bit of VGT_GS_INSTANCE_CNT) is refused by its own name whatever the stage set.
        use super::super::vgt_gs::{OUT_PRIM_RECT, OUT_PRIM_RESERVED};
        let (es_real, gs_on, primgen) = (2u32 << 3, 1u32 << 5, 1u32 << 13);
        let word = primgen | es_real | gs_on;
        let mut geometry = saved();
        set(&mut geometry, 0x28B54, word);
        for outprim in 0u32..64 {
            let mut r = geometry.clone();
            set(&mut r, 0x28A6C, outprim);
            let want = match outprim {
                0..=2 => Ok(StageSet::Geometry),
                3 | 4 => Err(OUT_PRIM_RECT),
                _ => Err(OUT_PRIM_RESERVED),
            };
            assert_eq!(super::gate(&r, false), want, "OUTPRIM_TYPE {outprim}");
            assert_eq!(super::gate(&r, true), want, "OUTPRIM_TYPE {outprim} indexed");
        }
        for bit in 0..32 {
            let mut r = geometry.clone();
            set(&mut r, 0x28B90, 1 << bit);
            assert_eq!(super::gate(&r, false), Err("vgt_state_unproven:VGT_GS_INSTANCE_CNT"), "instance bit {bit}");
            let mut v = saved();
            set(&mut v, 0x28B90, 1 << bit);
            assert_eq!(gate(&v), Err("vgt_state_unproven:VGT_GS_INSTANCE_CNT"), "vertex set, instance bit {bit}");
        }
        // The zero fields of the vertex set stay zero fields of the geometry set (a tessellation register, a stream-out register).
        for (addr, name) in [(0x28A14u32, "vgt_state_unproven:VGT_HOS_CNTL"), (0x28B58, "vgt_state_unproven:VGT_LS_HS_CONFIG")] {
            let mut r = geometry.clone();
            set(&mut r, addr, 1);
            assert_eq!(super::gate(&r, false), Err(name));
        }
        // The vertex set is unchanged: a vertex word with a rectangle class is not a geometry output and keeps its own rule (class of the input primitive).
        assert_eq!(super::gate(&saved(), false), Ok(StageSet::Vertex));
        // The mesh route's own refusals are distinct from every vgt name.
        assert!(!super::super::vgt_gs::INSTANCE_IDS.starts_with("vgt_"));
    }
}

/// Every ctx and sh row of round R9 (the row id of the coverage list, the register, instances, the field's bits, what the draw does with it).
#[cfg(test)]
const ROWS: &[(&str, Space, u32, u32, u32, u32, u32, Class)] = &[
    ("ctx-238", Space::Ctx, 0x2840C, 1, 0x0, 0, 31, Class::Acts),
    ("ctx-443", Space::Ctx, 0x28780, 8, 0x4, 0, 4, Class::Acts),
    ("ctx-444", Space::Ctx, 0x28780, 8, 0x4, 5, 7, Class::Acts),
    ("ctx-445", Space::Ctx, 0x28780, 8, 0x4, 8, 12, Class::Acts),
    ("ctx-446", Space::Ctx, 0x28780, 8, 0x4, 16, 20, Class::Acts),
    ("ctx-447", Space::Ctx, 0x28780, 8, 0x4, 21, 23, Class::Acts),
    ("ctx-448", Space::Ctx, 0x28780, 8, 0x4, 24, 28, Class::Acts),
    ("ctx-468", Space::Ctx, 0x287FC, 1, 0x0, 0, 9, Class::Any),
    ("ctx-695", Space::Ctx, 0x28A44, 1, 0x0, 0, 10, Class::Any),
    ("ctx-696", Space::Ctx, 0x28A44, 1, 0x0, 11, 21, Class::Any),
    ("ctx-697", Space::Ctx, 0x28A44, 1, 0x0, 22, 31, Class::Any),
    ("ctx-733", Space::Ctx, 0x28A6C, 1, 0x0, 0, 5, Class::OutPrim),
    ("ctx-734", Space::Ctx, 0x28A6C, 1, 0x0, 8, 13, Class::Any),
    ("ctx-735", Space::Ctx, 0x28A6C, 1, 0x0, 16, 21, Class::Any),
    ("ctx-736", Space::Ctx, 0x28A6C, 1, 0x0, 22, 27, Class::Any),
    ("ctx-737", Space::Ctx, 0x28A6C, 1, 0x0, 31, 31, Class::Any),
    ("ctx-772", Space::Ctx, 0x28AAC, 1, 0x0, 0, 14, Class::Any),
    ("ctx-804", Space::Ctx, 0x28B38, 1, 0x0, 0, 10, Class::Any),
    ("ctx-805", Space::Ctx, 0x28B4C, 1, 0x0, 0, 8, Class::Any),
    ("ctx-806", Space::Ctx, 0x28B4C, 1, 0x0, 9, 17, Class::Any),
    ("ctx-807", Space::Ctx, 0x28B50, 1, 0x0, 0, 7, Class::Any),
    ("ctx-808", Space::Ctx, 0x28B50, 1, 0x0, 8, 15, Class::Any),
    ("ctx-809", Space::Ctx, 0x28B50, 1, 0x0, 16, 23, Class::Any),
    ("ctx-810", Space::Ctx, 0x28B50, 1, 0x0, 24, 28, Class::Any),
    ("ctx-811", Space::Ctx, 0x28B50, 1, 0x0, 29, 31, Class::Any),
    ("ctx-812", Space::Ctx, 0x28B54, 1, 0x0, 0, 1, Class::Stage),
    ("ctx-813", Space::Ctx, 0x28B54, 1, 0x0, 2, 2, Class::Stage),
    ("ctx-814", Space::Ctx, 0x28B54, 1, 0x0, 3, 4, Class::EsEn),
    ("ctx-815", Space::Ctx, 0x28B54, 1, 0x0, 5, 5, Class::Stage),
    ("ctx-816", Space::Ctx, 0x28B54, 1, 0x0, 6, 7, Class::Stage),
    ("ctx-817", Space::Ctx, 0x28B54, 1, 0x0, 8, 8, Class::Stage),
    ("ctx-818", Space::Ctx, 0x28B54, 1, 0x0, 9, 9, Class::Stage),
    ("ctx-819", Space::Ctx, 0x28B54, 1, 0x0, 10, 10, Class::Any),
    ("ctx-820", Space::Ctx, 0x28B54, 1, 0x0, 11, 11, Class::Any),
    ("ctx-821", Space::Ctx, 0x28B54, 1, 0x0, 12, 12, Class::Stage),
    ("ctx-822", Space::Ctx, 0x28B54, 1, 0x0, 13, 13, Class::Stage),
    ("ctx-823", Space::Ctx, 0x28B54, 1, 0x0, 14, 14, Class::Stage),
    ("ctx-824", Space::Ctx, 0x28B54, 1, 0x0, 15, 18, Class::Any),
    ("ctx-825", Space::Ctx, 0x28B54, 1, 0x0, 19, 20, Class::Stage),
    ("ctx-826", Space::Ctx, 0x28B54, 1, 0x0, 21, 21, Class::Any),
    ("ctx-828", Space::Ctx, 0x28B54, 1, 0x0, 23, 23, Class::Any),
    ("ctx-829", Space::Ctx, 0x28B54, 1, 0x0, 24, 24, Class::Stage),
    ("ctx-830", Space::Ctx, 0x28B54, 1, 0x0, 25, 25, Class::Stage),
    ("ctx-831", Space::Ctx, 0x28B54, 1, 0x0, 26, 26, Class::NoMsg),
    ("ctx-863", Space::Ctx, 0x28B90, 1, 0x0, 0, 0, Class::Zero),
    ("ctx-864", Space::Ctx, 0x28B90, 1, 0x0, 2, 8, Class::Zero),
    ("ctx-865", Space::Ctx, 0x28B90, 1, 0x0, 31, 31, Class::Zero),
    ("sh-613", Space::Uc, 0x30908, 1, 0x0, 0, 5, Class::Acts),
    ("sh-614", Space::Uc, 0x3090C, 1, 0x0, 14, 14, Class::Any),
    ("sh-615", Space::Uc, 0x3090C, 1, 0x0, 0, 1, Class::Acts),
    ("sh-645", Space::Uc, 0x3096C, 1, 0x0, 18, 18, Class::Any),
    ("sh-646", Space::Uc, 0x3096C, 1, 0x0, 19, 19, Class::Any),
    ("sh-647", Space::Uc, 0x3096C, 1, 0x0, 0, 8, Class::Any),
    ("sh-648", Space::Uc, 0x3096C, 1, 0x0, 9, 17, Class::Any),
    ("sh-652", Space::Uc, 0x3097C, 1, 0x0, 8, 8, Class::Zero),
    ("sh-653", Space::Uc, 0x3097C, 1, 0x0, 0, 2, Class::Any),
    ("sh-654", Space::Uc, 0x3097C, 1, 0x0, 3, 6, Class::Any),
    ("sh-658", Space::Uc, 0x30988, 1, 0x0, 0, 0, Class::Zero),
    ("sh-659", Space::Uc, 0x30988, 1, 0x0, 1, 1, Class::Zero),
    ("sh-660", Space::Uc, 0x30988, 1, 0x0, 2, 2, Class::Zero),
    ("ctx-235", Space::Ctx, 0x28400, 1, 0x0, 0, 31, Class::Identity),
    ("ctx-236", Space::Ctx, 0x28404, 1, 0x0, 0, 31, Class::Identity),
    ("ctx-237", Space::Ctx, 0x28408, 1, 0x0, 0, 31, Class::Identity),
    ("ctx-458", Space::Ctx, 0x287E4, 1, 0x0, 0, 15, Class::Any),
    ("ctx-459", Space::Ctx, 0x287E8, 1, 0x0, 0, 31, Class::Any),
    ("ctx-460", Space::Ctx, 0x287F0, 1, 0x0, 0, 1, Class::Any),
    ("ctx-461", Space::Ctx, 0x287F0, 1, 0x0, 2, 3, Class::Any),
    ("ctx-462", Space::Ctx, 0x287F0, 1, 0x0, 4, 4, Class::Any),
    ("ctx-463", Space::Ctx, 0x287F0, 1, 0x0, 5, 5, Class::Any),
    ("ctx-464", Space::Ctx, 0x287F0, 1, 0x0, 6, 6, Class::Any),
    ("ctx-465", Space::Ctx, 0x287F0, 1, 0x0, 29, 31, Class::Any),
    ("ctx-466", Space::Ctx, 0x287F4, 1, 0x0, 0, 31, Class::Any),
    ("ctx-467", Space::Ctx, 0x287F8, 1, 0x0, 0, 27, Class::Any),
    ("ctx-655", Space::Ctx, 0x28A10, 1, 0x0, 0, 2, Class::Any),
    ("ctx-656", Space::Ctx, 0x28A14, 1, 0x0, 0, 1, Class::Zero),
    ("ctx-657", Space::Ctx, 0x28A18, 1, 0x0, 0, 31, Class::Zero),
    ("ctx-658", Space::Ctx, 0x28A1C, 1, 0x0, 0, 31, Class::Zero),
    ("ctx-659", Space::Ctx, 0x28A20, 1, 0x0, 0, 7, Class::Any),
    ("ctx-660", Space::Ctx, 0x28A24, 1, 0x0, 0, 4, Class::Any),
    ("ctx-661", Space::Ctx, 0x28A24, 1, 0x0, 14, 14, Class::Any),
    ("ctx-662", Space::Ctx, 0x28A24, 1, 0x0, 15, 15, Class::Any),
    ("ctx-663", Space::Ctx, 0x28A24, 1, 0x0, 16, 18, Class::Any),
    ("ctx-664", Space::Ctx, 0x28A28, 1, 0x0, 0, 3, Class::Any),
    ("ctx-665", Space::Ctx, 0x28A2C, 1, 0x0, 0, 3, Class::Any),
    ("ctx-666", Space::Ctx, 0x28A30, 2, 0x4, 0, 0, Class::Any),
    ("ctx-667", Space::Ctx, 0x28A30, 2, 0x4, 1, 1, Class::Any),
    ("ctx-668", Space::Ctx, 0x28A30, 2, 0x4, 2, 2, Class::Any),
    ("ctx-669", Space::Ctx, 0x28A30, 2, 0x4, 3, 3, Class::Any),
    ("ctx-670", Space::Ctx, 0x28A30, 2, 0x4, 8, 15, Class::Any),
    ("ctx-671", Space::Ctx, 0x28A30, 2, 0x4, 16, 23, Class::Any),
    ("ctx-672", Space::Ctx, 0x28A38, 2, 0x4, 0, 3, Class::Any),
    ("ctx-673", Space::Ctx, 0x28A38, 2, 0x4, 4, 7, Class::Any),
    ("ctx-674", Space::Ctx, 0x28A38, 2, 0x4, 8, 11, Class::Any),
    ("ctx-675", Space::Ctx, 0x28A38, 2, 0x4, 12, 15, Class::Any),
    ("ctx-676", Space::Ctx, 0x28A38, 2, 0x4, 16, 19, Class::Any),
    ("ctx-677", Space::Ctx, 0x28A38, 2, 0x4, 20, 23, Class::Any),
    ("ctx-678", Space::Ctx, 0x28A38, 2, 0x4, 24, 27, Class::Any),
    ("ctx-679", Space::Ctx, 0x28A38, 2, 0x4, 28, 31, Class::Any),
    ("ctx-680", Space::Ctx, 0x28A40, 1, 0x0, 0, 2, Class::Zero),
    ("ctx-681", Space::Ctx, 0x28A40, 1, 0x0, 3, 3, Class::Zero),
    ("ctx-682", Space::Ctx, 0x28A40, 1, 0x0, 4, 5, Class::Zero),
    ("ctx-683", Space::Ctx, 0x28A40, 1, 0x0, 6, 10, Class::Zero),
    ("ctx-684", Space::Ctx, 0x28A40, 1, 0x0, 11, 11, Class::Zero),
    ("ctx-685", Space::Ctx, 0x28A40, 1, 0x0, 12, 12, Class::Zero),
    ("ctx-686", Space::Ctx, 0x28A40, 1, 0x0, 13, 13, Class::Zero),
    ("ctx-687", Space::Ctx, 0x28A40, 1, 0x0, 14, 14, Class::Zero),
    ("ctx-688", Space::Ctx, 0x28A40, 1, 0x0, 15, 15, Class::Zero),
    ("ctx-689", Space::Ctx, 0x28A40, 1, 0x0, 16, 16, Class::Zero),
    ("ctx-690", Space::Ctx, 0x28A40, 1, 0x0, 17, 17, Class::Zero),
    ("ctx-691", Space::Ctx, 0x28A40, 1, 0x0, 18, 18, Class::Zero),
    ("ctx-692", Space::Ctx, 0x28A40, 1, 0x0, 19, 19, Class::Zero),
    ("ctx-693", Space::Ctx, 0x28A40, 1, 0x0, 20, 20, Class::Zero),
    ("ctx-694", Space::Ctx, 0x28A40, 1, 0x0, 21, 22, Class::Zero),
    ("ctx-728", Space::Ctx, 0x28A50, 1, 0x0, 0, 31, Class::Any),
    ("ctx-729", Space::Ctx, 0x28A54, 1, 0x0, 0, 10, Class::Any),
    ("ctx-730", Space::Ctx, 0x28A58, 1, 0x0, 0, 10, Class::Any),
    ("ctx-731", Space::Ctx, 0x28A5C, 1, 0x0, 0, 3, Class::Any),
    ("ctx-732", Space::Ctx, 0x28A60, 3, 0x4, 0, 14, Class::Any),
    ("ctx-738", Space::Ctx, 0x28A70, 1, 0x0, 0, 31, Class::Any),
    ("ctx-739", Space::Ctx, 0x28A74, 1, 0x0, 0, 31, Class::Any),
    ("ctx-740", Space::Ctx, 0x28A78, 1, 0x0, 0, 31, Class::Any),
    ("ctx-741", Space::Ctx, 0x28A7C, 1, 0x0, 0, 1, Class::Any),
    ("ctx-742", Space::Ctx, 0x28A7C, 1, 0x0, 2, 3, Class::Any),
    ("ctx-743", Space::Ctx, 0x28A7C, 1, 0x0, 4, 5, Class::Any),
    ("ctx-744", Space::Ctx, 0x28A7C, 1, 0x0, 6, 7, Class::Any),
    ("ctx-745", Space::Ctx, 0x28A7C, 1, 0x0, 8, 8, Class::Any),
    ("ctx-746", Space::Ctx, 0x28A7C, 1, 0x0, 9, 9, Class::Any),
    ("ctx-747", Space::Ctx, 0x28A7C, 1, 0x0, 10, 10, Class::Any),
    ("ctx-748", Space::Ctx, 0x28A7C, 1, 0x0, 11, 13, Class::Any),
    ("ctx-749", Space::Ctx, 0x28A7C, 1, 0x0, 14, 14, Class::Any),
    ("ctx-751", Space::Ctx, 0x28A84, 1, 0x0, 0, 0, Class::Zero),
    ("ctx-752", Space::Ctx, 0x28A84, 1, 0x0, 1, 1, Class::Zero),
    ("ctx-753", Space::Ctx, 0x28A84, 1, 0x0, 2, 2, Class::Zero),
    ("ctx-754", Space::Ctx, 0x28A88, 1, 0x0, 0, 31, Class::Any),
    ("ctx-755", Space::Ctx, 0x28A8C, 1, 0x0, 0, 31, Class::Zero),
    ("ctx-756", Space::Ctx, 0x28A90, 1, 0x0, 0, 5, Class::Any),
    ("ctx-757", Space::Ctx, 0x28A90, 1, 0x0, 10, 26, Class::Any),
    ("ctx-758", Space::Ctx, 0x28A90, 1, 0x0, 27, 27, Class::Any),
    ("ctx-760", Space::Ctx, 0x28A94, 1, 0x0, 1, 1, Class::Acts),
    ("ctx-761", Space::Ctx, 0x28A98, 1, 0x0, 1, 1, Class::Zero),
    ("ctx-762", Space::Ctx, 0x28A98, 1, 0x0, 3, 3, Class::Zero),
    ("ctx-763", Space::Ctx, 0x28A98, 1, 0x0, 4, 4, Class::Zero),
    ("ctx-764", Space::Ctx, 0x28A98, 1, 0x0, 6, 6, Class::Acts),
    ("ctx-765", Space::Ctx, 0x28AA0, 2, 0x4, 0, 31, Class::Zero),
    ("ctx-766", Space::Ctx, 0x28AA8, 1, 0x0, 0, 15, Class::Any),
    ("ctx-767", Space::Ctx, 0x28AA8, 1, 0x0, 16, 16, Class::Any),
    ("ctx-768", Space::Ctx, 0x28AA8, 1, 0x0, 17, 17, Class::Any),
    ("ctx-769", Space::Ctx, 0x28AA8, 1, 0x0, 18, 18, Class::Any),
    ("ctx-770", Space::Ctx, 0x28AA8, 1, 0x0, 19, 19, Class::Any),
    ("ctx-771", Space::Ctx, 0x28AA8, 1, 0x0, 20, 20, Class::Any),
    ("ctx-773", Space::Ctx, 0x28AB0, 1, 0x0, 0, 14, Class::Any),
    ("ctx-774", Space::Ctx, 0x28AB4, 1, 0x0, 0, 0, Class::Any),
    ("ctx-775", Space::Ctx, 0x28AB8, 1, 0x0, 0, 0, Class::Zero),
    ("ctx-798", Space::Ctx, 0x28AD0, 4, 0x10, 0, 31, Class::Zero),
    ("ctx-799", Space::Ctx, 0x28AD4, 4, 0x10, 0, 9, Class::Zero),
    ("ctx-800", Space::Ctx, 0x28ADC, 4, 0x10, 0, 31, Class::Zero),
    ("ctx-801", Space::Ctx, 0x28B28, 1, 0x0, 0, 31, Class::Zero),
    ("ctx-802", Space::Ctx, 0x28B2C, 1, 0x0, 0, 31, Class::Zero),
    ("ctx-803", Space::Ctx, 0x28B30, 1, 0x0, 0, 8, Class::Zero),
    ("ctx-832", Space::Ctx, 0x28B58, 1, 0x0, 0, 7, Class::Zero),
    ("ctx-833", Space::Ctx, 0x28B58, 1, 0x0, 8, 13, Class::Zero),
    ("ctx-834", Space::Ctx, 0x28B58, 1, 0x0, 14, 19, Class::Zero),
    ("ctx-835", Space::Ctx, 0x28B5C, 1, 0x0, 0, 14, Class::Any),
    ("ctx-836", Space::Ctx, 0x28B60, 3, 0x4, 0, 14, Class::Any),
    ("ctx-837", Space::Ctx, 0x28B6C, 1, 0x0, 0, 1, Class::Zero),
    ("ctx-838", Space::Ctx, 0x28B6C, 1, 0x0, 2, 4, Class::Zero),
    ("ctx-839", Space::Ctx, 0x28B6C, 1, 0x0, 5, 7, Class::Zero),
    ("ctx-840", Space::Ctx, 0x28B6C, 1, 0x0, 8, 8, Class::Zero),
    ("ctx-841", Space::Ctx, 0x28B6C, 1, 0x0, 9, 9, Class::Zero),
    ("ctx-842", Space::Ctx, 0x28B6C, 1, 0x0, 10, 13, Class::Zero),
    ("ctx-843", Space::Ctx, 0x28B6C, 1, 0x0, 14, 14, Class::Zero),
    ("ctx-844", Space::Ctx, 0x28B6C, 1, 0x0, 15, 16, Class::Zero),
    ("ctx-845", Space::Ctx, 0x28B6C, 1, 0x0, 17, 18, Class::Zero),
    ("ctx-846", Space::Ctx, 0x28B6C, 1, 0x0, 19, 19, Class::Zero),
    ("ctx-847", Space::Ctx, 0x28B6C, 1, 0x0, 20, 20, Class::Zero),
    ("ctx-848", Space::Ctx, 0x28B6C, 1, 0x0, 23, 25, Class::Zero),
    ("ctx-855", Space::Ctx, 0x28B74, 1, 0x0, 0, 31, Class::Zero),
    ("ctx-874", Space::Ctx, 0x28B98, 1, 0x0, 0, 3, Class::Zero),
    ("ctx-875", Space::Ctx, 0x28B98, 1, 0x0, 4, 7, Class::Zero),
    ("ctx-876", Space::Ctx, 0x28B98, 1, 0x0, 8, 11, Class::Zero),
    ("ctx-877", Space::Ctx, 0x28B98, 1, 0x0, 12, 15, Class::Zero),
    ("ctx-878", Space::Ctx, 0x28B9C, 1, 0x0, 0, 5, Class::Any),
    ("ctx-879", Space::Ctx, 0x28B9C, 1, 0x0, 10, 26, Class::Any),
    ("ctx-880", Space::Ctx, 0x28B9C, 1, 0x0, 27, 27, Class::Any),
    ("ctx-993", Space::Ctx, 0x28C58, 1, 0x0, 0, 7, Class::Any),
    ("ctx-994", Space::Ctx, 0x28C5C, 1, 0x0, 0, 6, Class::Any),
    ("L1-agc-0491", Space::Uc, 0x30928, 1, 0x0, 0, 31, Class::Acts),
    ("sh-619", Space::Uc, 0x3092C, 1, 0x0, 1, 1, Class::Zero),
    ("sh-620", Space::Uc, 0x3092C, 1, 0x0, 0, 0, Class::Zero),
    ("sh-623", Space::Uc, 0x30938, 1, 0x0, 0, 15, Class::Any),
    ("sh-624", Space::Uc, 0x3093C, 1, 0x0, 0, 9, Class::Any),
    ("sh-625", Space::Uc, 0x3093C, 1, 0x0, 10, 11, Class::Any),
    ("sh-634", Space::Uc, 0x30960, 1, 0x0, 22, 22, Class::Any),
    ("sh-635", Space::Uc, 0x30960, 1, 0x0, 21, 21, Class::Any),
    ("sh-636", Space::Uc, 0x30960, 1, 0x0, 23, 23, Class::Any),
    ("sh-637", Space::Uc, 0x30960, 1, 0x0, 18, 18, Class::Any),
    ("sh-638", Space::Uc, 0x30960, 1, 0x0, 16, 16, Class::Any),
    ("sh-639", Space::Uc, 0x30960, 1, 0x0, 0, 15, Class::Any),
    ("sh-640", Space::Uc, 0x30960, 1, 0x0, 19, 19, Class::Any),
    ("sh-641", Space::Uc, 0x30960, 1, 0x0, 17, 17, Class::Any),
    ("sh-642", Space::Uc, 0x30960, 1, 0x0, 20, 20, Class::Any),
    ("sh-655", Space::Uc, 0x30980, 1, 0x0, 1, 10, Class::Any),
    ("sh-656", Space::Uc, 0x30980, 1, 0x0, 0, 0, Class::Any),
    ("sh-657", Space::Uc, 0x30984, 1, 0x0, 0, 7, Class::Any),
];

#[cfg(test)]
#[test]
fn allwhy_reports_every_bad_initiator_field_and_keeps_the_existing_priority() {
    let clean = 2;
    let bad = 1 | 4 | 16 | 32 | 64 | (1 << 28) | (1 << 29);
    assert_eq!(initiator(clean, 2), Ok(()));
    assert_eq!(initiator(bad, 2), Err(INITIATOR_FIELDS[0].1));
    let mut evidence = super::allwhy::Evidence::default();
    observe_initiator(bad, 2, &mut evidence);
    for &(_, name) in INITIATOR_FIELDS.iter().filter(|field| field.0 != NOT_EOP) {
        assert!(evidence.contains(name), "{name}");
    }
    let mut clear = super::allwhy::Evidence::default();
    observe_initiator(clean, 2, &mut clear);
    assert!(!clear.contains(INITIATOR_FIELDS[0].1));
}
