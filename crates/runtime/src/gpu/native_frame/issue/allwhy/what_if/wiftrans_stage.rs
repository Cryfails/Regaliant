//! Source-site identities owned by the stage decode and reader continuation.

use super::wiftrans::Check;

pub(crate) fn reader_rule(site: Site) -> Option<Check> {
    Some(match site {
        LOAD_SIZE => Check::ReaderLoadLayout,
        LOAD_FLAGS => Check::ReaderLoadIndex,
        LOAD_PAIRS => Check::ReaderLoadCount,
        _ => return None,
    })
}

pub(super) fn missing_reader_proof(
    site: Site,
    outcome: super::Outcome,
) -> Option<(&'static str, bool)> {
    use super::Outcome;
    if site == PACKET_SHORT_OTHER && matches!(outcome, Outcome::Selector { taken: false, .. }) {
        return Some(("replay_queue_installs_reader_hook", false));
    }
    let exit = match outcome {
        Outcome::Exact(false) => false,
        Outcome::Selector { taken: true, .. } => true,
        _ => return None,
    };
    let proof = match (site, exit) {
        (WALK_HEADER_PROOF, false) | (WALK_HEADER_PROOF_BREAK, true) => {
            "stream_header_cpu_read_proved"
        }
        (WALK_PAYLOAD_PROOF, false) => "packet_payload_cpu_read_proved",
        (COND_VISIBLE, false) | (COND_PROOF_STOP, true) => "cond_exec_word_cpu_read_proved",
        (LOAD_VISIBLE, false) | (LOAD_PROOF_RETURN, true) => "register_pair_table_cpu_read_proved",
        (BRANCH_VISIBLE, false) | (PRIVATE_BRANCH_PROOF_STOP, true) => {
            "branch_word_cpu_read_proved"
        }
        _ => return None,
    };
    Some((proof, exit))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Site {
    pub(crate) id: &'static str,
    pub(super) source: &'static str,
}

impl Site {
    const fn new(id: &'static str, source: &'static str) -> Self {
        Self { id, source }
    }
}

pub(crate) const PACKET_SIZE: Site = Site::new(
    "site.37f2980403e5.1",
    "AMD PAL PM4_PFP_TYPE_3_HEADER and the opcode's SIZEDW__CORE; AGC packet emitters",
);
pub(crate) const PRIVATE_SIZE: Site = Site::new(
    "site.60488cb72cb5.1",
    "AGC private packet writers and their argument lists",
);
pub(crate) const LOAD_SIZE: Site = Site::new(
    "site.2cc3b04fb07b.1",
    "AGC sceAgcDcbSet{Cx,Sh,Uc}RegistersIndirect; AMD PAL LOAD_*_REG_INDEX",
);
pub(crate) const LOAD_FLAGS: Site = Site::new(
    "site.0cdeb791a85c.1",
    "AGC sceAgcDcbSet{Cx,Sh,Uc}RegistersIndirect; AMD PAL LOAD_*_REG_INDEX",
);
pub(crate) const LOAD_PAIRS: Site = Site::new(
    "site.0493c9891025.1",
    "AGC sceAgcDcbSet{Cx,Sh,Uc}RegistersIndirect; AMD PAL LOAD_*_REG_INDEX",
);
pub(crate) const LOAD_MAPPED: Site = Site::new(
    "site.ebaf688bb66b.1",
    "AGC sceAgcDcbSet{Cx,Sh,Uc}RegistersIndirect; AMD PAL LOAD_*_REG_INDEX",
);
pub(crate) const LOAD_VISIBLE: Site = Site::new(
    "site.0c697116a620.1",
    "AGC sceAgcDcbSet{Cx,Sh,Uc}RegistersIndirect; AMD PAL LOAD_*_REG_INDEX",
);
pub(crate) const LOAD_REG_RANGE: Site = Site::new(
    "site.1e7d4dac0af4.1",
    "AGC sceAgcDcbSet{Cx,Sh,Uc}RegistersIndirect; AMD PAL LOAD_*_REG_INDEX; reader register file",
);
pub(crate) const CONTEXT_RESERVED: Site = Site::new(
    "site.768d8244708f.1",
    "AMD PAL PM4_PFP_SET_{CONTEXT,UCONFIG}_REG and PM4_ME_SET_SH_REG ordinal2",
);
pub(crate) const SH_RESERVED: Site = Site::new(
    "site.5aea2a55dc1b.1",
    "AMD PAL PM4_PFP_SET_{CONTEXT,UCONFIG}_REG and PM4_ME_SET_SH_REG ordinal2",
);
pub(crate) const UCONFIG_RESERVED: Site = Site::new(
    "site.768d8244708f.2",
    "AMD PAL PM4_PFP_SET_{CONTEXT,UCONFIG}_REG and PM4_ME_SET_SH_REG ordinal2",
);
pub(crate) const UCONFIG_INDEX_RESERVED: Site = Site::new(
    "site.2e970eb4f922.1",
    "AMD PAL PM4_PFP_SET_UCONFIG_REG_INDEX ordinal2",
);
pub(crate) const EVENT_ADDRESS_SIZE: Site = Site::new(
    "site.03713a4b7086.1",
    "AMD PAL PM4_ME_EVENT_WRITE ordinal2 through ordinal4",
);
pub(crate) const EVENT_ADDRESS_HIGH: Site = Site::new(
    "site.1dc4e0756ec2.1",
    "AMD PAL PM4_ME_EVENT_WRITE ordinal2 through ordinal4",
);
pub(crate) const EVENT_ADDRESS_LOW: Site = Site::new(
    "site.49311fa38c24.1",
    "AMD PAL PM4_ME_EVENT_WRITE ordinal2 through ordinal4",
);
pub(crate) const COND_MAPPED: Site = Site::new(
    "site.8b85e8a3176d.1",
    "AMD PAL PM4_PFP_COND_EXEC: addr_lo, addr_hi and exec_count",
);
pub(crate) const COND_VISIBLE: Site = Site::new(
    "site.9e0703000fcb.1",
    "AMD PAL PM4_PFP_COND_EXEC: addr_lo, addr_hi and exec_count",
);
pub(crate) const COND_WORD: Site = Site::new(
    "site.5e1b69cf6803.1",
    "AMD PAL PM4_PFP_COND_EXEC: addr_lo, addr_hi and exec_count",
);
pub(crate) const IB_VMID: Site = Site::new(
    "site.5938ad9272bc.1",
    "AMD PAL PM4_PFP_INDIRECT_BUFFER ordinal4",
);
pub(crate) const IB_RESUME: Site = Site::new(
    "site.1f46b885fa3a.1",
    "AMD PAL PM4_PFP_INDIRECT_BUFFER ordinal4",
);
pub(crate) const IB_CHAIN: Site = Site::new(
    "site.607e848fd2e0.1",
    "AMD PAL PM4_PFP_INDIRECT_BUFFER ordinal4",
);
pub(crate) const NESTED_SIZE: Site = Site::new(
    "site.770c64b79703.1",
    "AMD PAL PM4_PFP_INDIRECT_BUFFER ordinal4",
);
pub(crate) const NESTED_DEPTH: Site = Site::new(
    "site.00287ba29ae7.1",
    "AMD PAL PM4_PFP_INDIRECT_BUFFER ordinal4; reader nesting limit",
);
pub(crate) const BRANCH_FIELDS: Site = Site::new(
    "site.f04ab06be580.1",
    "AGC sceAgcCbBranch; AMD PAL ME_WAIT_REG_MEM_function_enum and PM4_PFP_INDIRECT_BUFFER",
);
pub(crate) const BRANCH_RESERVED: Site = Site::new(
    "site.ac8ce3db5643.1",
    "AGC sceAgcCbBranch; AMD PAL ME_WAIT_REG_MEM_function_enum and PM4_PFP_INDIRECT_BUFFER",
);
pub(crate) const BRANCH_MAPPED: Site = Site::new(
    "site.bf4db7b8f49b.1",
    "AGC sceAgcCbBranch; AMD PAL ME_WAIT_REG_MEM_function_enum and PM4_PFP_INDIRECT_BUFFER",
);
pub(crate) const BRANCH_VISIBLE: Site = Site::new(
    "site.ad1253766e72.1",
    "AGC sceAgcCbBranch; AMD PAL ME_WAIT_REG_MEM_function_enum and PM4_PFP_INDIRECT_BUFFER",
);
pub(crate) const BRANCH_COMPARE: Site = Site::new(
    "site.49ea92f407aa.1",
    "AGC sceAgcCbBranch; AMD PAL ME_WAIT_REG_MEM_function_enum and PM4_PFP_INDIRECT_BUFFER",
);
pub(crate) const BRANCH_CHAIN: Site = Site::new(
    "site.929e7cd85859.1",
    "AGC sceAgcCbBranch; AMD PAL ME_WAIT_REG_MEM_function_enum and PM4_PFP_INDIRECT_BUFFER",
);
pub(crate) const BRANCH_CHAIN_TARGET: Site = Site::new(
    "site.5859fb9f9bfb.1",
    "AGC sceAgcCbBranch; AMD PAL ME_WAIT_REG_MEM_function_enum and PM4_PFP_INDIRECT_BUFFER",
);
pub(crate) const BRANCH_CALL_TARGET: Site = Site::new(
    "site.5859fb9f9bfb.2",
    "AGC sceAgcCbBranch; AMD PAL ME_WAIT_REG_MEM_function_enum and PM4_PFP_INDIRECT_BUFFER",
);

/// The masked operand can attain 0, the masked reference, and the mask.
/// PAL's relational compares are monotone and its equality compares can
/// change at the reference itself. These three values prove both sides.
pub(crate) fn branch_domain(
    func: u32,
    mask: u64,
    reference: u64,
    compare: impl Fn(u32, u64, u64) -> bool,
) -> super::Outcome {
    let reference = reference & mask;
    // The admitted PAL compare forms are ALWAYS, equality/inequality,
    // and order comparisons. The masked reference itself is attainable.
    // Every attainable value below it has the same ordering as zero, and
    // every attainable value above it the same ordering as the mask.
    let mut can_take = false;
    let mut can_skip = false;
    for word in [0, reference, mask] {
        let pass = compare(func, word, reference);
        can_take |= pass;
        can_skip |= !pass;
    }
    super::Outcome::MaskedBranch {
        func,
        mask,
        reference,
        can_take,
        can_skip,
    }
}

pub(crate) fn branch_targets(
    predicate: super::Outcome,
    false_target: bool,
    true_target: bool,
) -> super::Outcome {
    let super::Outcome::MaskedBranch {
        func,
        mask,
        reference,
        can_take,
        can_skip,
    } = predicate
    else {
        unreachable!()
    };
    let feasible = u8::from(can_skip) | u8::from(can_take) << 1;
    let pass = feasible & (u8::from(false_target) | u8::from(true_target) << 1);
    super::Outcome::BranchTargets {
        func,
        mask,
        reference,
        feasible,
        pass,
    }
}

pub(crate) const WALK_SIZE: Site = Site::new(
    "site.0a5c72b8d3d3.1",
    "Recorded submission length; AMD PAL PM4_PFP_INDIRECT_BUFFER ib_size",
);
pub(crate) const WALK_MAPPED: Site = Site::new(
    "site.99a204a6e4dc.1",
    "Saved command buffer range and reader Host::mapped",
);
pub(crate) const WALK_HEADER_VALID: Site = Site::new(
    "site.b66a07b5fa21.1",
    "AMD PAL PM4_PFP_TYPE_3_HEADER and saved address space",
);
pub(crate) const WALK_HEADER_TYPE: Site = Site::new(
    "site.f76c1609a363.1",
    "AMD PAL PM4_PFP_TYPE_3_HEADER; the captured PM4 stream for type 0 and type 2",
);
pub(crate) const WALK_NOP: Site = Site::new(
    "site.8fc0c6de0c76.1",
    "AMD PAL PM4_PFP_TYPE_3_HEADER; AMD PAL CmdUtil::BuildNop",
);
pub(crate) const WALK_IN_RANGE: Site = Site::new(
    "site.7a3a3b84a51a.1",
    "AMD PAL PM4_PFP_TYPE_3_HEADER count; recorded command buffer extent",
);
pub(crate) const WALK_OVERRUN_VALID: Site = Site::new(
    "site.a7e99be4b37e.1",
    "AMD PAL PM4_PFP_TYPE_3_HEADER count; saved address space",
);
pub(crate) const WALK_PACKET_VALID: Site = Site::new(
    "site.9ca433cf86bc.1",
    "AMD PAL PM4_PFP_TYPE_3_HEADER count; saved address space",
);
pub(crate) const WALK_CHAIN_MAPPED: Site = Site::new(
    "site.23e8383160ad.1",
    "AMD PAL PM4_PFP_INDIRECT_BUFFER chain and ib_size; saved address space",
);

pub(crate) const VERTEX_LEGACY: Site = Site::new(
    "site.4a41153498a7.1",
    "Mesa gfx103 VGT_SHADER_STAGES_EN.{LS,HS,ES,GS,VS,PRIMGEN_EN}",
);
pub(crate) const PIXEL_POS: Site = Site::new(
    "site.7002fa6227ce.1",
    "RADV radv_emit_rasterization_samples; Mesa gfx103 SPI_BARYC_CNTL.POS_FLOAT_LOCATION",
);
pub(crate) const PIXEL_COVERAGE: Site = Site::new(
    "site.8398f5eb52ac.1",
    "AMD RDNA2 ISA 3.12.2 SAMPLE_COVERAGE; LLPC pixel inputs",
);
pub(crate) const PIXEL_ENABLE: Site = Site::new(
    "site.4d092eec2244.1",
    "Mesa gfx103 SPI_PS_INPUT_ENA and SPI_PS_INPUT_ADDR",
);
pub(crate) const PIXEL_COUNT: Site = Site::new(
    "site.ca53407c26c5.1",
    "Mesa gfx103 SPI_PS_IN_CONTROL.NUM_INTERP and SPI_PS_INPUT_CNTL_0..31",
);
pub(crate) const PIXEL_EXPORT: Site =
    Site::new("site.4dd2b2ad3ade.1", "Mesa gfx103 SPI_SHADER_COL_FORMAT");
pub(crate) const PIXEL_CONTROL: Site = Site::new(
    "site.b18165fec6c5.1",
    "Mesa gfx103 SPI_PS_INPUT_CNTL and stagedecode::FIELDS",
);
pub(crate) const PIXEL_OFFSET: Site = Site::new(
    "site.0a65e2fa520a.1",
    "RADV offset_to_ps_input; Mesa gfx103 SPI_PS_INPUT_CNTL.{OFFSET,FLAT_SHADE}",
);
pub(crate) const PIXEL_WRAP: Site = Site::new(
    "site.36a0bdc41c29.1",
    "Mesa gfx103 SPI_PS_INPUT_CNTL.CYL_WRAP; VK_KHR_fragment_shader_barycentric",
);

pub(crate) const PRIVATE_MARKER: Site = Site::new(
    "site.61be1094fbdf.1",
    "AGC private packet wrapper DS_MAGIC and NOP payload",
);
pub(crate) const SH_RUN: Site = Site::new(
    "site.a52e9cd4fe94.1",
    "AMD PAL CmdUtil::BuildSetSeqShRegs and the native SH register file",
);
pub(crate) const UCONFIG_INDEX: Site = Site::new(
    "site.e8a93c1abea0.1",
    "AMD PAL PFP_SET_UCONFIG_REG_INDEX_index_enum",
);
pub(crate) const UCONFIG_INDEX_RUN: Site = Site::new(
    "site.25d3ef227cc7.1",
    "AMD PAL PM4_PFP_SET_UCONFIG_REG_INDEX and native UCONFIG register file",
);
pub(crate) const CONTEXT_SHADOW: Site = Site::new(
    "site.9abc4e081579.1",
    "AMD PAL PM4_ME_CONTEXT_CONTROL ordinal2 and ordinal3",
);
pub(crate) const CONTEXT_LOAD_CTX: Site = Site::new(
    "site.716dc03221aa.1",
    "AMD PAL PM4_ME_CONTEXT_CONTROL load_per_context_state",
);
pub(crate) const CONTEXT_LOAD_SH: Site = Site::new(
    "site.79c84746d138.1",
    "AMD PAL PM4_ME_CONTEXT_CONTROL load_gfx_sh_regs and load_cs_sh_regs",
);
pub(crate) const CONTEXT_LOAD_UC: Site = Site::new(
    "site.069ea42d91b4.1",
    "AMD PAL PM4_ME_CONTEXT_CONTROL load_global_uconfig",
);
pub(crate) const EVENT_OCCLUSION: Site = Site::new(
    "site.acbd118cb736.1",
    "AMD PAL VGT_EVENT_TYPE: ZPASS_DONE and PIXEL_PIPE_STAT_*",
);
pub(crate) const EVENT_PIPELINE: Site = Site::new(
    "site.ecd0294337d6.1",
    "AMD PAL VGT_EVENT_TYPE SAMPLE_PIPELINESTAT",
);
pub(crate) const EVENT_STREAMOUT: Site = Site::new(
    "site.ef7dcf8b67dc.1",
    "AMD PAL VGT_EVENT_TYPE SAMPLE_STREAMOUTSTATS*",
);
pub(crate) const EVENT_INDEX: Site = Site::new(
    "site.6612a5252324.1",
    "AMD PAL ME_EVENT_WRITE_event_index_enum",
);
pub(crate) const EVENT_ADDRESS_FORM: Site = Site::new(
    "site.ba5090a6c0d5.1",
    "AMD PAL PM4_ME_EVENT_WRITE ordinal2 through ordinal4",
);
pub(crate) const BASE_DATA: Site = Site::new(
    "site.26bd4dc21842.1",
    "AMD PAL PM4_PFP_SET_BASE ordinal2 and ordinal3",
);
pub(crate) const BASE_ARGS: Site = Site::new(
    "site.726abdcce954.1",
    "AMD PAL PM4_PFP_SET_BASE; AGC sceAgcDcbSetBaseIndirectArgs",
);
pub(crate) const BASE_COMPUTE: Site = Site::new(
    "site.185bf001d06a.1",
    "AMD PAL type 3 header shaderType and CmdDispatchIndirect",
);
pub(crate) const DMA_SOURCE: Site = Site::new(
    "site.dc39121351cd.1",
    "AMD PAL PM4_ME_DMA_DATA src_sel and sas; AGC sceAgcDcbDmaData",
);
pub(crate) const REWIND_VALID: Site =
    Site::new("site.eddbbd8d50ed.1", "AMD PAL PM4_PFP_REWIND valid");
pub(crate) const LOD_SIZE: Site = Site::new(
    "site.634af2c8dc9d.1",
    "AGC sceAgcDcbGetLodStats emits four arguments",
);
pub(crate) const LOD_BUFFER: Site = Site::new(
    "site.4ec83ea5d232.1",
    "AGC sceAgcDcbGetLodStats buffer pointer",
);
pub(crate) const LOD_ROUTE: Site =
    Site::new("site.70ee72f235b5.1", "Native reader LOD feedback offer");
pub(crate) const PUSH_MARKER: Site = Site::new(
    "site.4e1424fd9951.1",
    "AGC color-marker private packet writers",
);

pub(crate) const MAKE_PLAN_ERRORS: Site = Site::new(
    "site.a328b60732e3.1",
    "AMD RDNA2 ISA instruction operands; native analysis prerequisites",
);
pub(crate) const MAKE_PLAN_BUFFER: Site = Site::new(
    "site.cc16e4cd942b.1",
    "AMD RDNA2 ISA 8 buffer operations and 9 image operations; native analysis resource provenance",
);
pub(crate) const MAKE_PLAN_IMAGE: Site = Site::new(
    "site.f6a96e4e43ce.1",
    "AMD RDNA2 ISA 8 buffer operations and 9 image operations; native analysis resource provenance",
);
pub(crate) const MAKE_PLAN_NO_IMAGE: Site = Site::new(
    "site.1dc1b6550a45.1",
    "AMD RDNA2 ISA 8 buffer operations and 9 image operations; native analysis resource provenance",
);
pub(crate) const MAKE_PLAN_NO_TABLE: Site = Site::new(
    "site.dfe0db6c2345.1",
    "AMD RDNA2 ISA 8 buffer operations and 9 image operations; native analysis resource provenance",
);
pub(crate) const MAKE_PLAN_LAYOUTS: Site = Site::new(
    "site.1dc1b6550a45.2",
    "AMD RDNA2 ISA 8 buffer operations and 9 image operations; native analysis resource provenance",
);
pub(crate) const MAKE_PLAN_TABLE: Site = Site::new(
    "site.2c6dcbcf3097.1",
    "AMD RDNA2 ISA 8 buffer operations and 9 image operations; native analysis resource provenance",
);
pub(crate) const MAKE_PLAN_FORMATS: Site = Site::new(
    "site.62daf0982e2b.1",
    "AMD RDNA2 ISA 8 buffer operations and 9 image operations; native analysis resource provenance",
);
pub(crate) const MAKE_PLAN_ERROR_EXIT: Site = Site::new(
    "site.1dc1b6550a45.3",
    "AMD RDNA2 ISA instruction operands; native analysis prerequisites",
);
pub(crate) const PROGRAM_ADDRESS_PROOF: Site = Site::new(
    "site.e0b6c2d747d7.1",
    "AMD gc_10_3_0_sh_mask SPI_SHADER_PGM_HI_*.MEM_BASE; replay register proof",
);
pub(crate) const PROGRAM_ADDRESS_EXIT: Site = Site::new(
    "site.107b9798a078.1",
    "AMD gc_10_3_0_sh_mask SPI_SHADER_PGM_HI_*.MEM_BASE; replay register proof",
);
pub(crate) const PROGRAM_PIXEL_DISABLED: Site = Site::new(
    "site.33a0b824ce44.1",
    "AMD gc_10_3_0_sh_mask SPI_SHADER_PGM_HI_PS.MEM_BASE",
);
pub(crate) const PROGRAM_PIXEL_EXIT: Site = Site::new(
    "site.107b9798a078.2",
    "AMD gc_10_3_0_sh_mask SPI_SHADER_PGM_HI_PS.MEM_BASE",
);
pub(crate) const PROGRAM_OBJECT: Site = Site::new(
    "site.db38f6822cc3.1",
    "AGC sceAgcCreateShader and registered shader header",
);
pub(crate) const PROGRAM_OBJECT_EXIT: Site = Site::new(
    "site.107b9798a078.3",
    "AGC sceAgcCreateShader and registered shader header",
);
pub(crate) const PROGRAM_OBJECT_HOLE: Site = Site::new(
    "site.7b82e1ea889f.1",
    "AGC sceAgcCreateShader and stored shader-object hole",
);
pub(crate) const PROGRAM_DECODE: Site = Site::new(
    "site.aab03c0340d9.1",
    "AGC registered shader extent; AMD RDNA2 ISA instruction boundaries",
);
pub(crate) const PROGRAM_DECODE_REUSE: Site = Site::new(
    "site.2b49ed1e7fe5.1",
    "AMD RDNA2 ISA instruction boundaries; command-time program word identity",
);
pub(crate) const PROGRAM_DECODE_EXIT: Site = Site::new(
    "site.107b9798a078.4",
    "AGC registered shader extent; AMD RDNA2 ISA instruction boundaries",
);
pub(crate) const PROGRAM_CHANGED: Site = Site::new(
    "site.1d55d6b1bb0e.1",
    "Saved AGC program bytes and NativeStages frame-version book",
);
pub(crate) const PROGRAM_VS_OUT_PROOF: Site = Site::new(
    "site.57c7242be640.1",
    "Mesa gfx103 PA_CL_VS_OUT_CNTL; command-time register proof",
);
pub(crate) const PROGRAM_VS_OUT: Site = Site::new(
    "site.2eb979c4be29.1",
    "Mesa gfx103 PA_CL_VS_OUT_CNTL; Vulkan device offer",
);
pub(crate) const PROGRAM_USER_COUNT_PROOF: Site = Site::new(
    "site.da28c560f34c.1",
    "AMD RDNA2 ISA 3.12.2 User SGPRs; command-time register proof",
);
pub(crate) const PROGRAM_USER_COUNT_EXIT: Site = Site::new(
    "site.107b9798a078.5",
    "AMD RDNA2 ISA 3.12.2 User SGPRs; command-time register proof",
);
pub(crate) const PROGRAM_PLAN: Site = Site::new(
    "site.41ae13868221.1",
    "AMD RDNA2 ISA program operands and native analysis output",
);
pub(crate) const PROGRAM_PLAN_EXIT: Site = Site::new(
    "site.107b9798a078.6",
    "AMD RDNA2 ISA program operands and native analysis output",
);
pub(crate) const PROGRAM_FORMAT: Site = Site::new(
    "site.8fb6a63f63b4.1",
    "AMD RDNA2 ISA buffer format forms; existing translator format plan",
);
pub(crate) const PROGRAM_USER_WORDS_PROOF: Site = Site::new(
    "site.8c015950d919.1",
    "AMD RDNA2 ISA 3.12.2 User SGPRs; command-time register proof",
);
pub(crate) const PROGRAM_USER_WORDS_EXIT: Site = Site::new(
    "site.107b9798a078.7",
    "AMD RDNA2 ISA 3.12.2 User SGPRs; command-time register proof",
);

pub(crate) const SURVEY_REG_PROOF: Site = Site::new(
    "site.c049fb21eae8.1",
    "Mesa gfx103 stage and interface registers; Vulkan device offer",
);
pub(crate) const SURVEY_PS_ADDR: Site = Site::new(
    "site.46c0302eea49.1",
    "AMD RDNA2 ISA 3.12.2 and Mesa gfx103 stage registers",
);
pub(crate) const SURVEY_PS_ADDR_EXIT: Site = Site::new(
    "site.6ef8caf1382c.1",
    "AMD RDNA2 ISA 3.12.2 and Mesa gfx103 stage registers",
);
pub(crate) const SURVEY_PS_DISABLE: Site = Site::new(
    "site.1bf537ab6850.1",
    "AMD RDNA2 ISA 3.12.2 and Mesa gfx103 stage registers",
);
pub(crate) const SURVEY_PS_DISABLE_EXIT: Site = Site::new(
    "site.6ef8caf1382c.2",
    "AMD RDNA2 ISA 3.12.2 and Mesa gfx103 stage registers",
);
pub(crate) const SURVEY_SAMPLE: Site = Site::new(
    "site.75aa0ca0eaba.1",
    "Mesa gfx103 PA_SC_AA_CONFIG and DB_EQAA",
);
pub(crate) const SURVEY_SAMPLE_APPLIES: Site = Site::new(
    "site.1ca5613b7342.1",
    "Mesa gfx103 PA_SC_AA_CONFIG and DB_EQAA",
);
pub(crate) const SURVEY_INPUT_COUNT: Site = Site::new(
    "site.302200e8c317.1",
    "Mesa gfx103 SPI_PS_IN_CONTROL.NUM_INTERP",
);
pub(crate) const SURVEY_COUNT_EXIT: Site = Site::new(
    "site.6ef8caf1382c.3",
    "Mesa gfx103 SPI_PS_IN_CONTROL.NUM_INTERP",
);
pub(crate) const SURVEY_BARYCENTRIC: Site = Site::new(
    "site.ce30bf9c8bab.1",
    "Vulkan VK_KHR_fragment_shader_barycentric device offer",
);
pub(crate) const SURVEY_WRAP_INPUT: Site = Site::new(
    "site.5e6155cb608f.1",
    "Mesa gfx103 SPI_PS_INPUT_CNTL and RADV offset_to_ps_input",
);
pub(crate) const TRANSLATED_ATOMIC: Site = Site::new(
    "site.5a348f3303c8.1",
    "AMD RDNA2 ISA MUBUF and GLOBAL opcode tables",
);
pub(crate) const LEGACY_EXIT: Site = Site::new(
    "site.66ec0bdb564b.1",
    "Mesa gfx103 stage and interface registers; Vulkan device offer",
);
pub(crate) const VS_IFACE: Site = Site::new(
    "site.4c6266e028f1.1",
    "Mesa gfx103 stage and interface registers; Vulkan device offer",
);
pub(crate) const VS_IFACE_EXIT: Site = Site::new(
    "site.c95f8de7e236.1",
    "Mesa gfx103 stage and interface registers; Vulkan device offer",
);
pub(crate) const PS_IFACE: Site = Site::new(
    "site.37346a6d50c8.1",
    "Mesa gfx103 stage and interface registers; Vulkan device offer",
);
pub(crate) const PS_IFACE_EXIT: Site = Site::new(
    "site.cfad549d555e.1",
    "Mesa gfx103 stage and interface registers; Vulkan device offer",
);
pub(crate) const PS_SAMPLE: Site = Site::new(
    "site.d661de2999b5.1",
    "Mesa gfx103 PA_SC_AA_CONFIG and DB_EQAA",
);
pub(crate) const PS_POS_EXIT: Site = Site::new(
    "site.292cb97c3e04.1",
    "RADV radv_emit_rasterization_samples and SPI_BARYC_CNTL.POS_FLOAT_LOCATION",
);
pub(crate) const PS_COVERAGE_EXIT: Site = Site::new(
    "site.c419b43ebd47.1",
    "AMD RDNA2 ISA 3.12.2 SAMPLE_COVERAGE; LLPC pixel inputs",
);
pub(crate) const PS_ENABLE_EXIT: Site = Site::new(
    "site.0cd1bb63ccc3.1",
    "Mesa gfx103 SPI_PS_INPUT_ENA and SPI_PS_INPUT_ADDR",
);
pub(crate) const PS_COUNT_EXIT: Site = Site::new(
    "site.e892b4b39b54.1",
    "Mesa gfx103 SPI_PS_IN_CONTROL.NUM_INTERP",
);
pub(crate) const PS_EXPORT_EXIT: Site =
    Site::new("site.675ad07e1f12.1", "Mesa gfx103 SPI_SHADER_COL_FORMAT");
pub(crate) const PS_CONTROL_EXIT: Site = Site::new(
    "site.f30ea49aa576.1",
    "Mesa gfx103 SPI_PS_INPUT_CNTL; native control bits",
);
pub(crate) const PS_OFFSET_EXIT: Site = Site::new(
    "site.e33ec101c200.1",
    "RADV offset_to_ps_input; Mesa gfx103 SPI_PS_INPUT_CNTL",
);
pub(crate) const PS_WRAP_EXIT: Site = Site::new(
    "site.3e7c7c092487.1",
    "Mesa gfx103 SPI_PS_INPUT_CNTL.CYL_WRAP; Vulkan fragment barycentrics",
);
pub(crate) const PS_CENSUS: Site = Site::new(
    "site.41880da2d790.1",
    "Replay stage policy and native census specialization",
);
pub(crate) const PS_MRT_CLASS: Site = Site::new(
    "site.7f9e0e3a691a.1",
    "Mesa gfx103 CB_COLOR0_INFO.NUMBER_TYPE",
);
pub(crate) const PS_POPS: Site = Site::new(
    "site.c94506ca2482.1",
    "Mesa gfx103 DB_SHADER_CONTROL; Vulkan fragment shader pixel interlock offer",
);
pub(crate) const PRE_KIND: Site = Site::new(
    "site.67fafe0f3920.1",
    "AMD RDNA2 ISA 3.12.2 and Mesa gfx103 stage registers",
);
pub(crate) const PRE_VERTEX_SPEC: Site = Site::new(
    "site.76344439782b.1",
    "Mesa gfx103 stage and interface registers; Vulkan device offer",
);
pub(crate) const PRE_PIXEL_SPEC: Site = Site::new(
    "site.60755f488d84.1",
    "Mesa gfx103 stage and interface registers; Vulkan device offer",
);
pub(crate) const PRE_PROGRAM: Site = Site::new(
    "site.0ad7a1c40140.1",
    "Saved AGC program extent; AMD RDNA2 ISA instruction boundaries",
);
pub(crate) const PRE_FRAGMENT: Site = Site::new(
    "site.aec204626de5.1",
    "Mesa gfx103 stage and interface registers; Vulkan device offer",
);
pub(crate) const PRE_POPS: Site = Site::new(
    "site.ba3a5a28ad92.1",
    "AMD RDNA2 ISA 11 POPS; native translate::pops::declaration_refusal",
);
pub(crate) const PRE_PLAN: Site = Site::new(
    "site.0888d137f07f.1",
    "AMD RDNA2 ISA 8 and 9; native buffer/image analysis and lowering",
);
pub(crate) const PRE_FACTS: Site = Site::new(
    "site.8a05363d59c6.1",
    "AMD RDNA2 ISA 8 and 9; native buffer/image analysis and lowering",
);
pub(crate) const PRE_TABLE_EXTENT: Site = Site::new(
    "site.b4d263650b42.1",
    "AMD RDNA2 ISA 8 and 9; native buffer/image analysis and lowering",
);
pub(crate) const PRE_NATIVE_SPECS: Site = Site::new(
    "site.d5f72c6890f1.1",
    "AMD RDNA2 ISA 8 and 9; native buffer/image analysis and lowering",
);
pub(crate) const PRE_FINISH_KIND: Site = Site::new(
    "site.a3fd7853eda3.1",
    "Mesa gfx103 stage and interface registers; Vulkan device offer",
);
pub(crate) const PRE_VS_OUTPUT: Site = Site::new(
    "site.a5aeb80fe119.1",
    "Mesa gfx103 PA_CL_VS_OUT_CNTL; Vulkan device offer",
);
pub(crate) const PRE_ONE_FORM_IMAGES: Site = Site::new(
    "site.d7bfeb832f9f.1",
    "AMD RDNA2 ISA 8 and 9; native buffer/image analysis and lowering",
);
pub(crate) const POST_TRANSLATION: Site = Site::new(
    "site.497449ba4551.1",
    "Existing native translation and Vulkan capability checks",
);
pub(crate) const POST_PAYLOAD: Site = Site::new(
    "site.011f09ed1c94.1",
    "AMD RDNA2 ISA 3.12.2 User SGPRs and native scalar data loads",
);

pub(crate) const NESTED_EMPTY_RETURN: Site = Site::new(
    "site.3175aa268d35.1",
    "AMD PAL PM4 packet fields and captured command extent",
);
pub(crate) const NESTED_DEPTH_RETURN: Site = Site::new(
    "site.3175aa268d35.2",
    "Saved command range; allwhy6-plan.md unreadable suffix",
);
pub(crate) const WALK_EMPTY_RETURN: Site = Site::new(
    "site.295595ccd686.1",
    "AMD PAL PM4 packet fields and captured command extent",
);
pub(crate) const WALK_UNMAPPED_STOP: Site = Site::new(
    "site.eaff0556ffc8.1",
    "Saved command range; allwhy6-plan.md unreadable suffix",
);
pub(crate) const WALK_UNMAPPED_RETURN: Site = Site::new(
    "site.295595ccd686.2",
    "Saved command range; allwhy6-plan.md unreadable suffix",
);
pub(crate) const WALK_TRACING: Site = Site::new(
    "site.802309428f19.1",
    "Saved command prefetch extent and reader Host CPU view",
);
pub(crate) const WALK_PREFETCH: Site = Site::new(
    "site.52161127636f.1",
    "Saved command prefetch extent and reader Host CPU view",
);
pub(crate) const WALK_PREFETCH_RETURN: Site = Site::new(
    "site.295595ccd686.3",
    "Saved command range; allwhy6-plan.md unreadable suffix",
);
pub(crate) const WALK_TRACE_COPY: Site = Site::new(
    "site.cd9272d958b6.1",
    "Saved command prefetch extent and reader Host CPU view",
);
pub(crate) const WALK_DONE: Site = Site::new(
    "site.9418cd837bd6.1",
    "Saved command range; allwhy6-plan.md unreadable suffix",
);
pub(crate) const WALK_DONE_BREAK: Site = Site::new(
    "site.8281ea86ed55.1",
    "Saved command range; allwhy6-plan.md unreadable suffix",
);
pub(crate) const WALK_SPINE: Site = Site::new(
    "site.13f3f62bcea3.1",
    "Native queue submission coordination",
);
pub(crate) const WALK_SPINE_POLL: Site = Site::new(
    "site.ecd73d46cce7.1",
    "Native queue submission coordination",
);
pub(crate) const WALK_SPINE_BREAK: Site = Site::new(
    "site.8281ea86ed55.2",
    "Saved command range; allwhy6-plan.md unreadable suffix",
);
pub(crate) const WALK_HEADER_BREAK: Site = Site::new(
    "site.8281ea86ed55.3",
    "Saved command range; allwhy6-plan.md unreadable suffix",
);
pub(crate) const WALK_HEADER_PROOF: Site = Site::new(
    "site.22c5eb92e424.1",
    "Saved command prefetch extent and reader Host CPU view",
);
pub(crate) const WALK_HEADER_PROOF_BREAK: Site = Site::new(
    "site.8281ea86ed55.4",
    "Saved command range; allwhy6-plan.md unreadable suffix",
);
pub(crate) const WALK_TYPE2_CONTINUE: Site = Site::new(
    "site.6c3b73ffe761.1",
    "AMD PAL PM4 packet fields and captured command extent",
);
pub(crate) const WALK_TYPE0_POLICY: Site = Site::new(
    "site.0f4aaf934536.1",
    "Replay diagnostics policy and identified packet",
);
pub(crate) const WALK_TYPE0_CONTINUE: Site = Site::new(
    "site.6c3b73ffe761.2",
    "AMD PAL PM4 packet fields and captured command extent",
);
pub(crate) const WALK_TYPE1_BREAK: Site = Site::new(
    "site.8281ea86ed55.5",
    "Saved command range; allwhy6-plan.md unreadable suffix",
);
pub(crate) const WALK_NOP_CONTINUE: Site = Site::new(
    "site.6c3b73ffe761.3",
    "AMD PAL PM4 packet fields and captured command extent",
);
pub(crate) const WALK_OVERRUN_POLICY: Site = Site::new(
    "site.0f4aaf934536.2",
    "Replay diagnostics policy and identified packet",
);
pub(crate) const WALK_TAIL_POLICY: Site = Site::new(
    "site.3254e6d4602d.1",
    "Replay diagnostics policy and identified packet",
);
pub(crate) const WALK_OVERRUN_STOP: Site = Site::new(
    "site.4acc39b78b49.1",
    "Saved command range; allwhy6-plan.md unreadable suffix",
);
pub(crate) const WALK_OVERRUN_BREAK: Site = Site::new(
    "site.8281ea86ed55.6",
    "Saved command range; allwhy6-plan.md unreadable suffix",
);
pub(crate) const WALK_PACKET_BREAK: Site = Site::new(
    "site.8281ea86ed55.7",
    "Saved command range; allwhy6-plan.md unreadable suffix",
);
pub(crate) const WALK_PAYLOAD_PROOF: Site = Site::new(
    "site.c0fe50f81252.1",
    "Saved command prefetch extent and reader Host CPU view",
);
pub(crate) const WALK_PAYLOAD_BREAK: Site = Site::new(
    "site.8281ea86ed55.8",
    "Saved command range; allwhy6-plan.md unreadable suffix",
);
pub(crate) const WALK_VIEW_OFFER: Site = Site::new(
    "site.76e29ee7f99b.1",
    "Saved command prefetch extent and reader Host CPU view",
);
pub(crate) const WALK_VIEW_ROUTE: Site = Site::new(
    "site.167ac8c8bdb0.1",
    "Saved command prefetch extent and reader Host CPU view",
);
pub(crate) const WALK_VIEW_INDEX: Site = Site::new(
    "site.e36ca4c99627.1",
    "Saved command prefetch extent and reader Host CPU view",
);
pub(crate) const WALK_FETCH_ROUTE: Site = Site::new(
    "site.4acc39b78b49.2",
    "Saved command prefetch extent and reader Host CPU view",
);
pub(crate) const WALK_FETCH_COUNT: Site = Site::new(
    "site.c5868caeac66.1",
    "Saved command prefetch extent and reader Host CPU view",
);
pub(crate) const WALK_FETCH_INDEX: Site = Site::new(
    "site.e9512b98292a.1",
    "Saved command prefetch extent and reader Host CPU view",
);
pub(crate) const WALK_REWIND: Site = Site::new(
    "site.9af12de249a3.1",
    "AMD PAL PM4_PFP_REWIND and native reader state",
);
pub(crate) const WALK_FLOW: Site = Site::new(
    "site.57b23c0fdda4.1",
    "AMD PAL PM4 packet fields and captured command extent",
);
pub(crate) const WALK_CHAIN_BREAK: Site = Site::new(
    "site.8281ea86ed55.9",
    "Saved command range; allwhy6-plan.md unreadable suffix",
);
pub(crate) const WALK_CHAIN_TRACE_OUT: Site = Site::new(
    "site.bbdea3be1e30.1",
    "Saved command prefetch extent and reader Host CPU view",
);
pub(crate) const WALK_CHAIN_PREFETCH: Site = Site::new(
    "site.fb5ac9799d85.1",
    "Saved command prefetch extent and reader Host CPU view",
);
pub(crate) const WALK_CHAIN_PREFETCH_BREAK: Site = Site::new(
    "site.8281ea86ed55.10",
    "Saved command range; allwhy6-plan.md unreadable suffix",
);
pub(crate) const WALK_CHAIN_TRACE_IN: Site = Site::new(
    "site.4add3531b08a.1",
    "Saved command prefetch extent and reader Host CPU view",
);
pub(crate) const WALK_STOP_BREAK: Site = Site::new(
    "site.19be50c7c9bb.1",
    "Saved command range; allwhy6-plan.md unreadable suffix",
);
pub(crate) const WALK_TRACE_OUT: Site = Site::new(
    "site.bbdea3be1e30.2",
    "Saved command prefetch extent and reader Host CPU view",
);
pub(crate) const PACKET_UNPROVE: Site = Site::new(
    "site.e822df87fad8.1",
    "AMD PAL PM4 type 3 predicate bit and SET_PREDICATION",
);
pub(crate) const PACKET_WHAT_IF: Site = Site::new(
    "site.06d87241bf88.1",
    "Replay diagnostics policy and identified packet",
);
pub(crate) const PACKET_LEDGER: Site = Site::new(
    "site.c4019ad8f857.1",
    "Replay diagnostics policy and identified packet",
);
pub(crate) const PACKET_SAVE_CONTEXT: Site = Site::new(
    "site.a5c71dd9f9ea.1",
    "Replay diagnostics policy and identified packet",
);
pub(crate) const PACKET_NO_CONTEXT: Site = Site::new(
    "site.37b5041d72ef.1",
    "Replay diagnostics policy and identified packet",
);
pub(crate) const PACKET_FINISH_POLICY: Site = Site::new(
    "site.6944bd7d2689.1",
    "Replay diagnostics policy and identified packet",
);
pub(crate) const PACKET_FINISH_HOOK: Site = Site::new(
    "site.6fa7259966bd.1",
    "Replay diagnostics policy and identified packet",
);
pub(crate) const PACKET_RESTORE_CONTEXT: Site = Site::new(
    "site.c7203d9b2106.1",
    "Replay diagnostics policy and identified packet",
);
pub(crate) const PACKET_SHORT_POLICY: Site = Site::new(
    "site.0e33f035cf90.1",
    "Replay diagnostics policy and identified packet",
);
pub(crate) const PACKET_SHORT_DRAW: Site = Site::new(
    "site.dcc480a36634.1",
    "Replay diagnostics policy and identified packet",
);
pub(crate) const PACKET_SHORT_OTHER: Site = Site::new(
    "site.ef902f56511f.1",
    "Replay diagnostics policy and identified packet",
);
pub(crate) const PACKET_SHORT_RETURN: Site = Site::new(
    "site.5d610b9fd337.1",
    "AMD PAL PM4 packet fields and captured command extent",
);
pub(crate) const PACKET_PRED_UNMODELLED: Site = Site::new(
    "site.cdab0e8e5b9b.1",
    "AMD PAL PM4 type 3 predicate bit and SET_PREDICATION; AGC private draws",
);
pub(crate) const PACKET_OPCODE: Site = Site::new(
    "site.70c365d6728e.1",
    "AMD PAL IT_OPCODE_TYPE and AGC command emitters",
);
pub(crate) const PACKET_PRIVATE_CONTEXT: Site = Site::new(
    "site.f56876dd0d6d.1",
    "Replay diagnostics policy and identified packet",
);
pub(crate) const PACKET_PRIVATE_RETURN: Site = Site::new(
    "site.4a68d262f9e8.1",
    "AGC private packet layout and the native reader return value",
);
pub(crate) const PACKET_CTX_WRITE: Site = Site::new(
    "site.ded360017975.1",
    "AMD PAL PM4 packet fields and captured command extent",
);
pub(crate) const PACKET_SH_WRITE: Site = Site::new(
    "site.ded360017975.2",
    "AMD PAL PM4 packet fields and captured command extent",
);
pub(crate) const PACKET_UC_WRITE: Site = Site::new(
    "site.ded360017975.3",
    "AMD PAL PM4 packet fields and captured command extent",
);
pub(crate) const PACKET_UC_INSTANCES: Site = Site::new(
    "site.aeaa07d80e73.1",
    "AMD PAL PFP_SET_UCONFIG_REG_INDEX_index_enum num_instances",
);
pub(crate) const EVENT_UNNAMED: Site = Site::new(
    "site.ded360017975.4",
    "AMD PAL PM4_ME_EVENT_WRITE event_type",
);
pub(crate) const BASE_GRAPHICS: Site = Site::new(
    "site.ded360017975.5",
    "AMD PAL PM4_PFP_SET_BASE shader type",
);
pub(crate) const BASE_REFUSE: Site = Site::new(
    "site.ded360017975.6",
    "AMD PAL PM4_PFP_SET_BASE and AGC sceAgcDcbSetBaseIndirectArgs",
);
pub(crate) const PACKET_WAIT32: Site =
    Site::new("site.b7c76f876af5.1", "AMD PAL PM4_ME_WAIT_REG_MEM");
pub(crate) const PACKET_WAIT64: Site =
    Site::new("site.12a361a299e5.1", "AMD PAL PM4_ME_WAIT_REG_MEM64");
pub(crate) const COND_READ: Site = Site::new("site.ded360017975.7", "AMD PAL PM4_PFP_COND_EXEC");
pub(crate) const COND_PROOF_STOP: Site =
    Site::new("site.7dc54e1c2b6b.1", "AMD PAL PM4_PFP_COND_EXEC");
pub(crate) const COND_SKIP: Site = Site::new(
    "site.9a5184a6180d.1",
    "AMD PAL PM4_PFP_COND_EXEC exec_count",
);
pub(crate) const IB_VMID_RETURN: Site = Site::new(
    "site.5d610b9fd337.2",
    "AMD PAL PM4_PFP_INDIRECT_BUFFER ordinal4 vmid",
);
pub(crate) const IB_RESUME_RETURN: Site = Site::new(
    "site.5d610b9fd337.3",
    "AMD PAL PM4_PFP_INDIRECT_BUFFER ordinal4 pre_resume",
);
pub(crate) const IB_CHAIN_RETURN: Site = Site::new(
    "site.9d32976bb68a.1",
    "AMD PAL PM4_PFP_INDIRECT_BUFFER ordinal4 chain",
);
pub(crate) const REWIND_WAIT: Site =
    Site::new("site.bfda43e2761e.1", "AMD PAL PM4_PFP_REWIND valid");
pub(crate) const REWIND_TIMEOUT: Site =
    Site::new("site.7dc54e1c2b6b.2", "AMD PAL PM4_PFP_REWIND valid");
pub(crate) const REWIND_STOP: Site =
    Site::new("site.8f61b3a5d2ab.1", "AMD PAL PM4_PFP_REWIND valid");
pub(crate) const READER_SKIP_HOOK: Site = Site::new(
    "site.1c894d250d5a.1",
    "Replay diagnostics policy and identified packet",
);
pub(crate) const LOAD_DIRECT: Site = Site::new(
    "site.9b5600c50ccd.1",
    "AGC sceAgcDcbSetRegistersIndirect; AMD PAL LOAD_*_REG_INDEX",
);
pub(crate) const LOAD_EMPTY_RETURN: Site =
    Site::new("site.4491e01ff59a.1", "AGC register pair count");
pub(crate) const LOAD_UNMAPPED_RETURN: Site =
    Site::new("site.4491e01ff59a.2", "AGC register pair table extent");
pub(crate) const LOAD_PROOF_RETURN: Site = Site::new(
    "site.4491e01ff59a.3",
    "AGC register pair table and saved CPU read proof",
);
pub(crate) const LOAD_VERSION: Site = Site::new(
    "site.e54c329a7c26.1",
    "Saved command-time CPU page versions",
);
pub(crate) const LOAD_RESERVE: Site = Site::new(
    "site.173aabbbd824.1",
    "AGC register pair count; actual scratch reservation result",
);
pub(crate) const LOAD_RESERVE_RETURN: Site = Site::new(
    "site.4491e01ff59a.4",
    "AGC register pair count; actual scratch reservation result",
);
pub(crate) const LOAD_VIEW: Site = Site::new(
    "site.c7462ec1c7c0.1",
    "AGC register pair table and command-time CPU page versions",
);
pub(crate) const LOAD_WORDS: Site = Site::new(
    "site.fa8c81009230.1",
    "AGC register pair table and command-time CPU page versions",
);
pub(crate) const LOAD_HEAP_PROBE: Site =
    Site::new("site.b0dc05cb93d6.1", "Native host diagnostic policy");
pub(crate) const PRIVATE_SHORT_RETURN: Site = Site::new(
    "site.d489c1d68286.1",
    "AGC private packet layout and the native reader return value",
);
pub(crate) const PRIVATE_OPCODE: Site = Site::new(
    "site.f5ac00129a44.1",
    "AGC private packet layout and the native reader return value",
);
pub(crate) const PRIVATE_RENDER_WAIT: Site = Site::new(
    "site.fd78aac4b571.1",
    "AGC sceAgcDcbWaitUntilSafeForRendering arguments",
);
pub(crate) const PRIVATE_LOD_REFUSED_SINK: Site = Site::new(
    "site.ca416b50f30f.1",
    "AGC sceAgcDcbGetLodStats and native LOD feedback offer",
);
pub(crate) const PRIVATE_LOD_RETURN: Site = Site::new(
    "site.d489c1d68286.2",
    "AGC sceAgcDcbGetLodStats exact length",
);
pub(crate) const PRIVATE_LOD_OBSERVED: Site = Site::new(
    "site.c5ed6594f086.1",
    "Native LOD feedback recording disposition",
);
pub(crate) const PRIVATE_BRANCH_FIELDS_RETURN: Site = Site::new(
    "site.d489c1d68286.3",
    "AGC sceAgcCbBranch fields and AMD PAL compare function",
);
pub(crate) const PRIVATE_BRANCH_RESERVED_RETURN: Site =
    Site::new("site.d489c1d68286.4", "AGC sceAgcCbBranch fields");
pub(crate) const PRIVATE_BRANCH_PROOF_STOP: Site = Site::new(
    "site.aa5a99fba932.1",
    "AGC sceAgcCbBranch predicate and command-time CPU read proof",
);
pub(crate) const PRIVATE_BRANCH_TARGET_ROUTE: Site = Site::new(
    "site.70b2374d3990.1",
    "AGC sceAgcCbBranch true and false operands",
);
pub(crate) const PRIVATE_BRANCH_CHAIN_RETURN: Site = Site::new(
    "site.c3050a3f9d62.1",
    "AGC sceAgcCbBranch and AMD PAL INDIRECT_BUFFER chain",
);
pub(crate) const PRIVATE_BRANCH_NO_TARGET: Site = Site::new(
    "site.aa5a99fba932.2",
    "AGC sceAgcCbBranch target address and extent",
);

/// Project structural exits from the predicate actually evaluated by the
/// reader. A site reached under a missing predicate never fabricates its exit.
pub(crate) fn exit_for(site: Site, decision: bool) -> Option<(Site, bool, &'static str)> {
    Some(match site {
        NESTED_SIZE => (NESTED_EMPTY_RETURN, decision, "return_empty_indirect_call"),
        NESTED_DEPTH => (NESTED_DEPTH_RETURN, !decision, "return_indirect_depth_stop"),
        WALK_SIZE => (WALK_EMPTY_RETURN, decision, "return_empty_buffer"),
        WALK_MAPPED => (WALK_UNMAPPED_RETURN, !decision, "return_unmapped_buffer"),
        WALK_PREFETCH => (
            WALK_PREFETCH_RETURN,
            !decision,
            "return_prefetch_unavailable",
        ),
        WALK_DONE => (WALK_DONE_BREAK, decision, "leave_buffer_walk"),
        WALK_SPINE_POLL => (WALK_SPINE_BREAK, !decision, "leave_submission_stop"),
        WALK_HEADER_VALID => (WALK_HEADER_BREAK, !decision, "leave_invalid_header"),
        WALK_HEADER_PROOF => (
            WALK_HEADER_PROOF_BREAK,
            !decision,
            "leave_header_unavailable",
        ),
        WALK_HEADER_TYPE => (WALK_TYPE1_BREAK, !decision, "leave_unknown_header"),
        WALK_NOP => (
            WALK_NOP_CONTINUE,
            decision,
            "continue_after_header_only_nop",
        ),
        WALK_IN_RANGE => (WALK_OVERRUN_BREAK, !decision, "leave_truncated_packet"),
        WALK_OVERRUN_VALID => (WALK_OVERRUN_STOP, !decision, "stop_outside_address_space"),
        WALK_PACKET_VALID => (WALK_PACKET_BREAK, !decision, "leave_invalid_packet"),
        WALK_PAYLOAD_PROOF => (WALK_PAYLOAD_BREAK, !decision, "leave_payload_unavailable"),
        WALK_VIEW_ROUTE => (WALK_FETCH_ROUTE, !decision, "fetch_words_without_host_view"),
        WALK_CHAIN_MAPPED => (WALK_CHAIN_BREAK, !decision, "leave_unreadable_chain"),
        WALK_CHAIN_PREFETCH => (
            WALK_CHAIN_PREFETCH_BREAK,
            !decision,
            "leave_chain_prefetch_unavailable",
        ),
        PRIVATE_MARKER => (
            PACKET_PRIVATE_RETURN,
            decision,
            "delegate_to_private_packet",
        ),
        PACKET_SIZE => (PACKET_SHORT_RETURN, !decision, "skip_short_packet"),
        CONTEXT_RESERVED => (PACKET_CTX_WRITE, decision, "write_context_run"),
        SH_RESERVED => (PACKET_SH_WRITE, decision, "write_sh_run"),
        UCONFIG_RESERVED => (PACKET_UC_WRITE, decision, "write_uconfig_run"),
        BASE_COMPUTE => (BASE_GRAPHICS, !decision, "set_base_graphics"),
        BASE_ARGS => (BASE_REFUSE, !decision, "reject_set_base_form"),
        COND_MAPPED => (COND_READ, decision, "try_cond_exec_read"),
        COND_VISIBLE => (COND_PROOF_STOP, !decision, "stop_cond_exec_read"),
        COND_WORD => (COND_SKIP, decision, "skip_cond_exec_dwords"),
        IB_VMID => (IB_VMID_RETURN, !decision, "skip_indirect_vmid"),
        IB_RESUME => (IB_RESUME_RETURN, !decision, "skip_indirect_pre_resume"),
        IB_CHAIN => (IB_CHAIN_RETURN, decision, "continue_in_indirect_buffer"),
        LOAD_FLAGS => (LOAD_DIRECT, decision, "load_direct_pairs"),
        LOAD_PAIRS => (LOAD_EMPTY_RETURN, decision, "return_empty_pair_table"),
        LOAD_MAPPED => (
            LOAD_UNMAPPED_RETURN,
            !decision,
            "return_unmapped_pair_table",
        ),
        LOAD_VISIBLE => (LOAD_PROOF_RETURN, !decision, "return_unproved_pair_table"),
        LOAD_RESERVE => (
            LOAD_RESERVE_RETURN,
            !decision,
            "return_pair_reservation_failure",
        ),
        LOAD_VIEW => (LOAD_WORDS, !decision, "read_pair_words"),
        PRIVATE_SIZE => (PRIVATE_SHORT_RETURN, !decision, "skip_short_private_packet"),
        LOD_SIZE => (PRIVATE_LOD_RETURN, !decision, "skip_wrong_lod_stats_size"),
        BRANCH_FIELDS => (
            PRIVATE_BRANCH_FIELDS_RETURN,
            !decision,
            "skip_undefined_branch_fields",
        ),
        BRANCH_RESERVED => (
            PRIVATE_BRANCH_RESERVED_RETURN,
            !decision,
            "skip_reserved_branch_fields",
        ),
        BRANCH_VISIBLE => (
            PRIVATE_BRANCH_PROOF_STOP,
            !decision,
            "stop_unproved_branch_read",
        ),
        BRANCH_COMPARE => (
            PRIVATE_BRANCH_TARGET_ROUTE,
            decision,
            "select_branch_true_target",
        ),
        BRANCH_CHAIN_TARGET => (
            PRIVATE_BRANCH_CHAIN_RETURN,
            decision,
            "continue_in_branch_buffer",
        ),
        _ => return None,
    })
}

#[cfg(test)]
pub(super) fn reader_dispositions(site: &str) -> &'static [&'static str] {
    match site {
        id if id == WALK_FLOW.id => &["next_packet", "skip_dwords", "chain_buffer", "stop_buffer"],
        id if id == PACKET_OPCODE.id => &[
            "nop",
            "set_context_reg",
            "set_context_reg_index",
            "set_sh_registers",
            "set_uconfig_reg",
            "set_uconfig_reg_index_reserved",
            "set_uconfig_reg_index",
            "set_config_reg",
            "set_sh_reg_offset",
            "load_context_reg_index",
            "load_sh_reg_index",
            "load_uconfig_reg",
            "clear_state",
            "pfp_sync_me",
            "context_control",
            "acquire_mem",
            "event_write",
            "index_type",
            "index_base",
            "index_buffer_size",
            "num_instances",
            "set_base",
            "set_predication",
            "draw",
            "dispatch",
            "write_data",
            "copy_data",
            "dma_data",
            "release_mem",
            "wait_reg_mem",
            "wait_reg_mem64",
            "cond_exec",
            "indirect_buffer",
            "rewind",
            "unmodelled",
        ],
        id if id == PS_MRT_CLASS.id => &["float", "uint", "sint"],
        id if id == PRIVATE_OPCODE.id => &[
            "flip",
            "wait_safe_for_rendering",
            "workload_marker",
            "lod_stats",
            "context_state",
            "acb_reset",
            "write_marker",
            "pop_marker",
            "branch",
            "draw_index_multi_instanced",
            "unmodelled",
        ],
        _ => &[],
    }
}

#[cfg(test)]
pub(super) fn reader_live_boundary(scope: &str) -> &'static [Site] {
    match scope {
        "live_spine_outside_replay" => &[WALK_SPINE],
        "live_heap_probe_outside_replay" => &[LOAD_HEAP_PROBE],
        "live_lod_recorder_outside_replay" => &[LOD_ROUTE, PRIVATE_LOD_REFUSED_SINK],
        _ => &[],
    }
}
