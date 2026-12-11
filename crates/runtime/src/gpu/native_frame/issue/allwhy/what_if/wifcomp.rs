//! Additional dispatch and CP producer rules. Sources follow AllWhy6 plan's
//! "Field domains and their authorities" and "Implicit skips and coverage closure".
use super::{At, Outcome, Rule, Scope};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Check {
    PacketDecode,
    PartialEnable,
    UserSgprs,
    DirectPastEnd,
    DirectWhole,
    IndirectExtent,
    RecordCmd,
    RecordSgpr,
    RecordLaunch,
    FillShape,
    FillLaunch,
    CopyShape,
    CopyLaunch,
    CopyWhole,
    CopyProgEnd,
    CopyProgDecode,
    CopyProgBranch,
    CopyProgScalar,
    CopyProgGuard,
    CopyProgMod,
    CopyProgVector,
    CopyProgScalarLoad,
    CopyProgMemory,
    CopyProgFlow,
    CopyProgStores,
    FillProgEnd,
    FillProgOpcode,
    FillProgModifiers,
    FillProgLinear,
    FillProgStores,
    FillProgForm,
    FillProgIndex,
    FillProgData,
    FillProgDesc,
    CopyAddressInput,
    CopyAddressLane,
    CopyAddressDivisor,
    CopyAddressArithmetic,
    CopyAddressFlags,
    CopyAddressExtent,
    CopyAddressStride,
    CopyAddressRead,
    CopyIntervalWrap,
    CopyIntervalShift,
    CopyStoreNonempty,
    CopyStoreCoeff,
    CopyStoreHoles,
    CopyGuardForm,
    CopyGuardLane,
    CopyGuardRank,
    CopyGuardBound,
    CopyGuardBoundEnd,
    CopyStoreDesc,
    CopyStoreDescFlags,
    CopyStoreBase,
    CopyStoreExtent,
    CopyStoreStride,
    CopySourceSlot,
    CopySourceLoad,
    CopySourceAddress,
    CopySourceDesc,
    CopySourceDescFlags,
    CopySourceBufferSize,
    CopySourceBufferOffset,
    CopySourceExtent,
    CopySourceStride,
    CopySourceEnd,
    CopySourceNonempty,
    CopyLanes,
    CopyStoreAddress,
    CopyStoreSpan,
    CopyStoreAffine,
    CopyStoreAgree,
    CopyStoreStep,
    CopyStoreTile,
    CopyElements,
    CopyLimit,
    CopySourceSpan,
    CopyOverlap,
    FillByte,
    FillUserDesc,
    FillUserData,
    FillFormat,
    FillSwizzle,
    FillAddressing,
    FillOob,
    FillStride,
    FillTopology,
    FillGroupSize,
    FillGroupId,
    FillComponents,
    FillFloat,
    FillEmpty,
    StoreId,
    StoreHeaderDecode,
    StoreHeader,
    StoreSpecs,
    StoreSpecLookup,
    StorePlan,
    StoreSlots,
    StoreHeaderMatch,
    GfxOrder,
    AppendOrder,
    BindingCount,
    SgprBlock,
    RegisterField,
    RegisterVgpr,
    CpuRead,
    FillWord,
    CopyCpuStale,
    CpPlacement,
    HeldCopyPresent,
    HeldCopyGap,
    HeldCopySources,
    HeldCopyHistory,
    HeldCopyChanged,
    HeldCopyProtection,
    StorageNull,
    StorageExtent,
    StorageWindow,
    TexelFeature,
    TexelAlignment,
    TexelExtent,
    SgprWindow,

    CpHeap,
    CpQueue,
    WriteAlignment,
    DmaEncoding,
    DmaEmpty,
    DmaNowhere,
    DmaDstSpace,
    DmaSrcMap,
    DmaDstMap,
    DmaStreamPlan,
    DmaStreamCopy,
    DmaStreamFill,
    DmaSpace,
    DmaGds,
    DmaDwords,
    DmaRegIncrement,
    DmaRangeInsert,
    DmaRangeOverflow,
    DmaRangeEnd,
    DmaRangeNonempty,
    DmaRangeCovers,
    DmaWaitRead,
    DmaWaitStale,
    DmaWaitCompare,
    DmaWaitStop,
    DmaWaitLabel,
    CpNewRun,
    CpWritten,
    CpCompletion,
    PictureFence,
    WatchdogFence,
    OverwriteEligible,
    OverwriteWriteOnly,
    OverwriteShape,
    OverwriteWhole,
    OverwriteRequest,
    OverwriteRects,
    OverwriteArm,
    OverwriteDone,
    ScalarPointer,
    ScalarWord,
    ResourceSlot,
    ResourceBacking,
    DescriptorWord,
    DescriptorBind,
    BufferSpec,
    BufferRange,
    BufferSize,
    BufferPlace,
    BufferWriter,
    StorageMipRead,
    StorageMipSpan,
    SamplerView,
    SamplerBinding,
    TableExtent,
    TableAddress,
    TableWords,
    TableWord,
    TableSelection,
}

impl Check {
    pub(super) fn metadata(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::ScalarPointer => ("dispatch.resource.scalar_pointer", "-", "AMD RDNA2 ISA scalar memory instructions"),
            Self::ScalarWord => ("dispatch.resource.scalar_word", "-", "Replay GuestReader and AMD RDNA2 ISA scalar memory instructions"),
            Self::ResourceSlot => ("dispatch.resource.slot", "-", "ComputeSlots manifest"),
            Self::ResourceBacking => ("dispatch.resource.backing", "-", "Native ranges::TableBackings"),
            Self::DescriptorWord => ("dispatch.resource.descriptor_word", "-", "AMD RDNA2 ISA tables 33 45 46"),
            Self::DescriptorBind => ("dispatch.resource.descriptor_bind", "-", "AMD RDNA2 ISA tables 33 45 46"),
            Self::BufferSpec => ("dispatch.resource.buffer_spec", "-", "AMD RDNA2 ISA sections 8.1.5 and 8.1.8"),
            Self::BufferRange => ("dispatch.resource.buffer_range", "-", "AMD RDNA2 ISA sections 8.1.5 and 8.1.8"),
            Self::BufferSize => ("dispatch.resource.buffer_size", "-", "Native ranges::require_bytes"),
            Self::BufferPlace => ("dispatch.resource.buffer_place", "-", "Replay Arena::locate and SeamCompute::place"),
            Self::BufferWriter => ("dispatch.resource.buffer_writer", "-", "Replay Unrun writer ledger"),
            Self::StorageMipRead => ("dispatch.resource.storage_mip_read", "-", "Native store mips rule and Vulkan storage image view"),
            Self::StorageMipSpan => ("dispatch.resource.storage_mip_span", "-", "AMD RDNA2 ISA T# table 45 and native MIP_VIEWS"),
            Self::SamplerView => ("dispatch.resource.sampler_view", "-", "AMD RDNA2 ISA sampler table 46 and Vulkan sampler compare"),
            Self::SamplerBinding => ("dispatch.resource.sampler_binding", "-", "AMD RDNA2 ISA sampler table 46 and store comparison binding"),
            Self::TableExtent => ("dispatch.resource.table_extent", "-", "AMD RDNA2 ISA T# table 45 and native table_gate"),
            Self::TableAddress => ("dispatch.resource.table_address", "-", "Native guest pointer and resolver dereference"),
            Self::TableWords => ("dispatch.resource.table_words", "-", "AMD RDNA2 ISA T# table 45 and native resolver"),
            Self::TableWord => ("dispatch.resource.table_word", "-", "AMD RDNA2 ISA T# table 45"),
            Self::TableSelection => ("dispatch.resource.table_selection", "-", "Native shader table lookup and Vulkan VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT"),
            Self::PacketDecode => ("dispatch.packet_decode", "-", "AMD PAL PM4 DISPATCH_DIRECT/DISPATCH_INDIRECT"),
            Self::PartialEnable => ("dispatch.partial_enable", "-", "Mesa gfx103 COMPUTE_DISPATCH_INITIATOR.PARTIAL_TG_EN and RADV dispatch parameters"),
            Self::UserSgprs => ("dispatch.user_sgpr_count", "-", "Mesa gfx103 COMPUTE_PGM_RSRC2.USER_SGPR"),
            Self::DirectPastEnd => ("dispatch.direct.past_end", "-", "RADV radv_get_dispatch_params"),
            Self::DirectWhole => ("dispatch.direct.whole_threads", "-", "RADV radv_get_dispatch_params"),
            Self::IndirectExtent => ("dispatch.indirect.extent", "-", "Vulkan VkDispatchIndirectCommand"),
            Self::RecordCmd => ("dispatch.record.command_buffer", "-", "Vulkan command buffer owner and Recorder::cmd"),
            Self::RecordSgpr => ("dispatch.record.sgpr_upload", "-", "Compute CsGpu::upload"),
            Self::RecordLaunch => ("dispatch.record.launch", "-", "Compute CsGpu::dispatch"),
            Self::FillShape => ("dispatch.proof.fill_shape", "-", "AMD RDNA2 ISA typed buffer stores and fillproof::prove"),
            Self::FillLaunch => ("dispatch.proof.fill_launch", "-", "AMD RDNA2 ISA section 8.1.5 and fillproof::dispatch_fill"),
            Self::CopyShape => ("dispatch.proof.copy_shape", "-", "AMD RDNA2 ISA section 8.1.5 and copyproof::prove"),
            Self::CopyAddressInput => ("dispatch.proof.copy.address.input", "-", "AMD RDNA2 ISA 3.12.2 and 8.1.5"),
            Self::CopyAddressLane => ("dispatch.proof.copy.address.lane", "-", "AMD RDNA2 ISA 3.12.2"),
            Self::CopyAddressDivisor => ("dispatch.proof.copy.address.divisor", "-", "LLVM AMDGPUCodeGenPrepare expandDivRem32 and copyproof"),
            Self::CopyAddressArithmetic => ("dispatch.proof.copy.address.arithmetic", "-", "AMD RDNA2 ISA 8.1.5 and native checked address expression"),
            Self::CopyAddressFlags => ("dispatch.proof.copy.address.read_flags", "-", "AMD RDNA2 ISA 8.1.5 and 8.1.8"),
            Self::CopyAddressExtent => ("dispatch.proof.copy.address.read_extent", "-", "AMD RDNA2 ISA Table 35"),
            Self::CopyAddressStride => ("dispatch.proof.copy.address.read_stride", "-", "AMD RDNA2 ISA Table 35"),
            Self::CopyAddressRead => ("dispatch.proof.copy.address.read_word", "-", "Replay versioned word source and AMD RDNA2 ISA scalar loads"),
            Self::CopyIntervalWrap => ("dispatch.proof.copy.interval.wrap", "-", "AMD RDNA2 ISA VOP arithmetic and native exact interval proof"),
            Self::CopyIntervalShift => ("dispatch.proof.copy.interval.shift", "-", "AMD RDNA2 ISA V_LSHLREV_B32 and V_LSHRREV_B32"),
            Self::CopyStoreNonempty => ("dispatch.proof.copy.store_nonempty", "-", "Native CopyShape stores"),
            Self::CopyStoreCoeff => ("dispatch.proof.copy.store_coefficient", "-", "Native dense mixed-radix dword layout"),
            Self::CopyStoreHoles => ("dispatch.proof.copy.store_tile_complete", "-", "Native exact dword tiling"),
            Self::CopyGuardForm => ("dispatch.proof.copy.guard_form", "-", "AMD RDNA2 ISA V_CMP and V_CMPX"),
            Self::CopyGuardLane => ("dispatch.proof.copy.guard_lane", "-", "AMD RDNA2 ISA initial wave state and native rank expression"),
            Self::CopyGuardRank => ("dispatch.proof.copy.guard_rank", "-", "Native rank must be affine without wrap"),
            Self::CopyGuardBound => ("dispatch.proof.copy.guard_bound", "-", "AMD RDNA2 ISA unsigned V_CMP and V_CMPX"),
            Self::CopyGuardBoundEnd => ("dispatch.proof.copy.guard_bound_end", "-", "Native checked inclusive range endpoint"),
            Self::CopyStoreDesc => ("dispatch.proof.copy.store_descriptor", "-", "AMD RDNA2 ISA Table 33"),
            Self::CopyStoreDescFlags => ("dispatch.proof.copy.store_descriptor_flags", "-", "AMD RDNA2 ISA sections 8.1.5 and 8.1.8"),
            Self::CopyStoreBase => ("dispatch.proof.copy.store_descriptor_base", "-", "AMD RDNA2 ISA section 8.1.5"),
            Self::CopyStoreExtent => ("dispatch.proof.copy.store_descriptor_extent", "-", "AMD RDNA2 ISA Table 35 out-of-bounds stores"),
            Self::CopyStoreStride => ("dispatch.proof.copy.store_record_stride", "-", "AMD RDNA2 ISA Table 35"),
            Self::CopySourceSlot => ("dispatch.proof.copy.source_slot", "-", "Native exact dword tiling"),
            Self::CopySourceLoad => ("dispatch.proof.copy.source_load", "-", "Native CopyShape and AMD RDNA2 ISA load/store dataflow"),
            Self::CopySourceAddress => ("dispatch.proof.copy.source_address", "-", "AMD RDNA2 ISA section 8.1.5"),
            Self::CopySourceDesc => ("dispatch.proof.copy.source_descriptor", "-", "AMD RDNA2 ISA Table 33"),
            Self::CopySourceDescFlags => ("dispatch.proof.copy.source_descriptor_flags", "-", "AMD RDNA2 ISA sections 8.1.5 and 8.1.8"),
            Self::CopySourceBufferSize => ("dispatch.proof.copy.source_buffer_size", "-", "AMD RDNA2 ISA Table 35 and native Vsharp::isa_bytes"),
            Self::CopySourceBufferOffset => ("dispatch.proof.copy.source_buffer_offset", "-", "AMD RDNA2 ISA section 8.1.5 byte and record offsets"),
            Self::CopySourceExtent => ("dispatch.proof.copy.source_descriptor_extent", "-", "AMD RDNA2 ISA Table 35 out-of-bounds loads"),
            Self::CopySourceStride => ("dispatch.proof.copy.source_record_stride", "-", "AMD RDNA2 ISA Table 35"),
            Self::CopySourceEnd => ("dispatch.proof.copy.source_endpoint", "-", "Native representable source address interval"),
            Self::CopySourceNonempty => ("dispatch.proof.copy.source_nonempty", "-", "Native nonempty half-open byte interval"),
            Self::CopyProgEnd => ("dispatch.proof.copy.program.end", "-", "AMD RDNA2 ISA S_ENDPGM"),
            Self::CopyProgDecode => ("dispatch.proof.copy.program.opcode", "-", "AMD RDNA2 ISA opcode formats"),
            Self::CopyProgBranch => ("dispatch.proof.copy.program.branch", "-", "AMD RDNA2 ISA S_CBRANCH_EXECZ and S_OR_B32/B64"),
            Self::CopyProgScalar => ("dispatch.proof.copy.program.scalar", "-", "AMD RDNA2 ISA SOP instructions and initial wave state"),
            Self::CopyProgGuard => ("dispatch.proof.copy.program.guard", "-", "AMD RDNA2 ISA V_CMP/V_CMPX and S_AND_SAVEEXEC"),
            Self::CopyProgMod => ("dispatch.proof.copy.program.modifiers", "-", "AMD RDNA2 ISA VOP modifiers and encodings"),
            Self::CopyProgVector => ("dispatch.proof.copy.program.vector", "-", "AMD RDNA2 ISA VOP instructions"),
            Self::CopyProgScalarLoad => ("dispatch.proof.copy.program.scalar_load", "-", "AMD RDNA2 ISA scalar memory instructions"),
            Self::CopyProgMemory => ("dispatch.proof.copy.program.memory", "-", "AMD RDNA2 ISA MUBUF and GLOBAL instructions"),
            Self::CopyProgFlow => ("dispatch.proof.copy.program.memory_flow", "-", "AMD RDNA2 ISA MUBUF and GLOBAL operand registers"),
            Self::CopyProgStores => ("dispatch.proof.copy.program.stores", "-", "Native copy proof requires at least one store"),
            Self::FillProgEnd => ("dispatch.proof.fill.program.end", "-", "AMD RDNA2 ISA S_ENDPGM"),
            Self::FillProgOpcode => ("dispatch.proof.fill.program.opcode", "-", "AMD RDNA2 ISA opcode formats"),
            Self::FillProgModifiers => ("dispatch.proof.fill.program.modifiers", "-", "AMD RDNA2 ISA VOP modifiers and encodings"),
            Self::FillProgLinear => ("dispatch.proof.fill.program.linear", "-", "AMD RDNA2 ISA V_LSHL_ADD_U32"),
            Self::FillProgStores => ("dispatch.proof.fill.program.stores", "-", "Native fill proof requires exactly one store"),
            Self::FillProgForm => ("dispatch.proof.fill.program.form", "-", "AMD RDNA2 ISA typed MUBUF operands"),
            Self::FillProgIndex => ("dispatch.proof.fill.program.index", "-", "AMD RDNA2 ISA MUBUF index and initial wave state"),
            Self::FillProgData => ("dispatch.proof.fill.program.data", "-", "AMD RDNA2 ISA typed MUBUF and initial SGPR state"),
            Self::FillProgDesc => ("dispatch.proof.fill.program.descriptor", "-", "AMD RDNA2 ISA Table 33 and initial SGPR state"),
            Self::CopyWhole => ("dispatch.proof.copy.whole_groups", "-", "AMD RDNA2 ISA 3.12.2 initial wave state"),
            Self::CopyLanes => ("dispatch.proof.copy.lanes", "-", "Vulkan VkDispatchIndirectCommand and native launch shape"),
            Self::CopyStoreAddress => ("dispatch.proof.copy.store_address", "-", "AMD RDNA2 ISA 8.1.5 address expressions"),
            Self::CopyStoreSpan => ("dispatch.proof.copy.store_span", "-", "AMD RDNA2 ISA 8.1.5 address expressions"),
            Self::CopyStoreAffine => ("dispatch.proof.copy.store_affine", "-", "Native dense mixed-radix copy proof"),
            Self::CopyStoreAgree => ("dispatch.proof.copy.store_agree", "-", "Native dense mixed-radix copy proof"),
            Self::CopyStoreStep => ("dispatch.proof.copy.store_step", "-", "Native dense mixed-radix copy proof"),
            Self::CopyStoreTile => ("dispatch.proof.copy.store_tile", "-", "Native dense mixed-radix copy proof"),
            Self::CopyElements => ("dispatch.proof.copy.elements", "-", "AMD RDNA2 ISA 8.1.5 descriptor bounds"),
            Self::CopyLimit => ("dispatch.proof.copy.limit", "-", "Native copyproof::FORWARD_BYTES_MAX"),
            Self::CopySourceSpan => ("dispatch.proof.copy.source_span", "-", "AMD RDNA2 ISA 8.1.5 address expressions"),
            Self::CopyOverlap => ("dispatch.proof.copy.overlap", "-", "AMD RDNA2 ISA 8.1.5; native forwarding cannot alias"),
            Self::CopyLaunch => ("dispatch.proof.copy_launch", "-", "AMD RDNA2 ISA section 8.1.5 and copyproof::dispatch_copy"),
            Self::FillUserDesc => ("dispatch.proof.fill.user_descriptor", "-", "AMD RDNA2 ISA Table 33"),
            Self::FillUserData => ("dispatch.proof.fill.user_values", "-", "AMD RDNA2 ISA 3.12.2 compute shader SGPR order"),
            Self::FillFormat => ("dispatch.proof.fill.format", "-", "AMD RDNA2 ISA 8.1.8 typed stores"),
            Self::FillSwizzle => ("dispatch.proof.fill.swizzle", "-", "AMD RDNA2 ISA 8.1.8 destination selects"),
            Self::FillAddressing => ("dispatch.proof.fill.addressing", "-", "AMD RDNA2 ISA 8.1.5 buffer addressing"),
            Self::FillOob => ("dispatch.proof.fill.oob", "-", "AMD RDNA2 ISA 8.1.5 Tables 33 and 35"),
            Self::FillStride => ("dispatch.proof.fill.stride", "-", "AMD RDNA2 ISA 8.1.5 V# stride"),
            Self::FillTopology => ("dispatch.proof.fill.topology", "-", "AMD RDNA2 ISA 3.12.2 initial wave state"),
            Self::FillGroupSize => ("dispatch.proof.fill.group_size", "-", "AMD RDNA2 ISA 3.12.2 initial wave state"),
            Self::FillGroupId => ("dispatch.proof.fill.group_id", "-", "Mesa gfx103 COMPUTE_PGM_RSRC2.TGID_X_EN and USER_SGPR"),
            Self::FillComponents => ("dispatch.proof.fill.components", "-", "AMD RDNA2 ISA 8.1.8 typed stores"),
            Self::FillFloat => ("dispatch.proof.fill.float", "-", "AMD RDNA2 ISA 8.1.8 typed stores"),
            Self::FillEmpty => ("dispatch.proof.fill.empty", "-", "AMD RDNA2 ISA 8.1.5 V# NUM_RECORDS"),
            Self::FillByte => ("dispatch.proof.fill_byte", "-", "Native ImageStore memory_filled uniform-byte proof"),
            Self::StoreId => ("dispatch.store.id", "-", "Strict shader store ComputeId"),
            Self::StoreHeaderDecode => ("dispatch.store.header_decode", "-", "Mesa gfx103 COMPUTE_PGM_RSRC2 and COMPUTE_NUM_THREAD_X/Y/Z"),
            Self::StoreHeader => ("dispatch.store.header", "-", "Strict shader store DispatchHeader"),
            Self::StoreSpecs => ("dispatch.store.specs", "-", "Strict shader store ComputeLookup::Specs"),
            Self::StoreSpecLookup => ("dispatch.store.spec_lookup", "-", "Strict shader store ComputeLookup::Specs"),
            Self::StorePlan => ("dispatch.store.plan", "-", "AMD RDNA2 ISA and runtime observed_plan"),
            Self::StoreSlots => ("dispatch.store.slots", "-", "ComputeSlotSource and shader store manifest"),
            Self::StoreHeaderMatch => ("dispatch.store.header_match", "-", "Mesa gfx103 COMPUTE_PGM_RSRC2 and COMPUTE_NUM_THREAD_X/Y/Z"),
            Self::GfxOrder => ("dispatch.store.gfx_order", "-", "AMD RDNA2 ISA section 2.1 and compute wave_order"),
            Self::AppendOrder => ("dispatch.store.append_order", "-", "AMD RDNA2 ISA ordered-count instructions and compute wave_order"),
            Self::BindingCount => ("dispatch.store.binding_count", "-", "RDNA translation Plan and compute shader store bindings"),
            Self::SgprBlock => ("dispatch.store.sgpr_block", "-", "Native compute SGPR_BLOCK_MAX"),
            Self::RegisterField => ("dispatch.register.field", "-", "Mesa gfx103 register field table and compute FIELDS"),
            Self::RegisterVgpr => ("dispatch.register.vgpr", "-", "AMD RDNA2 ISA 3.6.1 and 3.6.4 and LLVM gfx1030 granules"),
            Self::CpuRead => ("cp.cpu_read.current", "-", "Replay Written ledger"),
            Self::FillWord => ("cp.fill.word", "-", "Vulkan vkCmdFillBuffer data parameter"),
            Self::CopyCpuStale => ("cp.copy.cpu_stale", "-", "Replay Written ledger"),
            Self::StorageNull => ("dispatch.device.storage_null", "-", "Vulkan nullDescriptor and VkDescriptorBufferInfo buffer"),
            Self::StorageExtent => ("dispatch.device.storage_extent", "-", "Vulkan VkPhysicalDeviceLimits.maxStorageBufferRange"),
            Self::StorageWindow => ("dispatch.device.storage_window", "-", "Vulkan minStorageBufferOffsetAlignment and VUID-VkWriteDescriptorSet-descriptorType-00333"),
            Self::TexelFeature => ("dispatch.device.texel_feature", "-", "VkFormatProperties bufferFeatures"),
            Self::TexelAlignment => ("dispatch.device.texel_alignment", "-", "Vulkan VUID-VkBufferViewCreateInfo-buffer-02750/02751 and texelBufferAlignment"),
            Self::TexelExtent => ("dispatch.device.texel_extent", "-", "Vulkan VUID-VkBufferViewCreateInfo-range-00930"),
            Self::SgprWindow => ("dispatch.device.sgpr_window", "-", "Vulkan VUID-VkWriteDescriptorSet-descriptorType-00332 and Offer::sgpr_window_refusal"),
            Self::CpHeap => ("cp.device.heap", "-", "Vulkan VkPhysicalDeviceMemoryProperties heap size and device-local memory type"),
            Self::CpQueue => ("cp.device.queue", "-", "Vulkan VUID-vkCmdCopyBuffer-commandBuffer-cmdpool"),
            Self::HeldCopyPresent => ("cp.held_copy.present", "-", "Native Freshness copy registration"),
            Self::HeldCopyGap => ("cp.held_copy.label_gap", "-", "Native Freshness::hold_copy skipped label intervals"),
            Self::HeldCopySources => ("cp.held_copy.sources", "-", "Freshness::sources_of and wired event mask"),
            Self::HeldCopyHistory => ("cp.held_copy.history", "-", "Freshness floor and prune boundary"),
            Self::HeldCopyChanged => ("cp.held_copy.changed", "-", "Freshness overlapping ordered event intervals"),
            Self::HeldCopyProtection => ("cp.held_copy.protection", "-", "Freshness read-only page contract"),
            Self::CpPlacement => ("cp.record.placement", "-", "Replay FrameSpace::place_write and cp_target"),
            Self::WriteAlignment => ("cp.write.alignment", "-", "Vulkan VUID-vkCmdUpdateBuffer-dstOffset-00036"),
            Self::DmaEmpty => ("cp.dma.form.empty", "-", "AMD PAL PM4_ME_DMA_DATA ORDINAL7 byte_count"),
            Self::DmaNowhere => ("cp.dma.form.nowhere", "-", "AMD PAL PM4_ME_DMA_DATA DST_SEL dst_nowhere"),
            Self::DmaDstSpace => ("cp.dma.form.destination_space", "-", "AMD PAL PM4_ME_DMA_DATA DST_SEL and DAS"),
            Self::DmaSrcMap => ("cp.dma.source_mapped", "-", "Native Host::mapped and PAL DMA_DATA SAIC"),
            Self::DmaDstMap => ("cp.dma.destination_mapped", "-", "Native Host::mapped and PAL DMA_DATA DAIC"),
            Self::DmaStreamPlan => ("cp.dma.stream.plan", "-", "AMD PAL PM4_ME_DMA_DATA byte_count/SAIC/DAIC and Vulkan VUID-vkCmdCopyBuffer-pRegions-00117"),
            Self::DmaStreamCopy => ("cp.dma.stream.copy_record", "-", "Actual LiveCp::copy result"),
            Self::DmaStreamFill => ("cp.dma.stream.fill_record", "-", "Actual LiveCp::fill result"),
            Self::DmaEncoding => ("cp.dma.form.encoding", "-", "AMD PAL PM4_ME_DMA_DATA ordinal2 and ordinal7"),
            Self::DmaSpace => ("cp.dma.form.source_space", "-", "AMD PAL PM4_ME_DMA_DATA src_sel/SAS"),
            Self::DmaGds => ("cp.dma.form.gds", "-", "AMD PAL PM4_ME_DMA_DATA src_sel"),
            Self::DmaDwords => ("cp.dma.form.dwords", "-", "AMD PAL PM4_ME_DMA_DATA byte_count/SAIC/DAIC"),
            Self::OverwriteWriteOnly => ("dispatch.overwrite.write_only", "-", "AMD RDNA2 ISA MIMG and translated storage resource flags"),
            Self::OverwriteShape => ("dispatch.overwrite.shape", "-", "Native StoreShape analysis and lookup"),
            Self::OverwriteWhole => ("dispatch.overwrite.whole", "-", "Native StoreShape whole-group dispatch contract"),
            Self::OverwriteRequest => ("dispatch.overwrite.request", "-", "Native ImageStore lazy rectangle request"),
            Self::OverwriteEligible => ("dispatch.overwrite.eligible", "-", "AMD RDNA2 ISA MIMG and translated store/read/atomic flags"),
            Self::OverwriteRects => ("dispatch.overwrite.rectangles", "-", "Native StoreShape::dispatch_rects and requested relative mip"),
            Self::OverwriteArm => ("dispatch.overwrite.arm", "-", "Native ImageStore::refill_overwrite"),
            Self::OverwriteDone => ("dispatch.overwrite.done", "-", "Native ImageStore::refill_overwritten"),
            Self::DmaRangeOverflow => ("cp.dma.range.overflow", "-", "Native bounded half-open interval ledger and overflow fallback"),
            Self::DmaRangeEnd => ("cp.dma.range.end", "-", "Native checked half-open byte interval endpoint"),
            Self::DmaRangeNonempty => ("cp.dma.range.nonempty", "-", "Native half-open byte interval has no bytes when empty"),
            Self::DmaRangeCovers => ("cp.dma.range.covers", "-", "Native half-open overlap and overflow fallback"),
            Self::DmaWaitRead => ("cp.dma.wait.read", "-", "Replay Host::check_read and ordered CPU view"),
            Self::DmaWaitStale => ("cp.dma.wait.stale", "-", "Replay frame-start CPU-writer ledger"),
            Self::DmaWaitCompare => ("cp.dma.wait.compare", "-", "AMD PAL ME_WAIT_REG_MEM function and mask"),
            Self::DmaWaitStop => ("cp.dma.wait.stop", "-", "Replay QueueHost baton shutdown and host budget"),
            Self::DmaWaitLabel => ("cp.dma.wait.label", "-", "Native LabelBook written-word history"),
            Self::CpNewRun => ("cp.record.new_run", "-", "Replay GpuArena::cp_target frame-space placement"),
            Self::CpWritten => ("cp.record.written", "-", "Replay GpuArena::note_cp_written follows cp_op success"),
            Self::CpCompletion => ("cp.record.completion", "-", "Vulkan vkQueueSubmit2 and vkWaitForFences"),
            Self::PictureFence => ("cp.record.picture_fence", "-", "prtpics::gpu::Decoder::read_with_fence and Vulkan vkWaitForFences"),
            Self::WatchdogFence => ("cp.record.watchdog_fence", "-", "compute::read_watchdog and Vulkan vkWaitForFences"),
            Self::DmaRangeInsert => ("cp.dma.range.insert", "-", "Native bounded half-open byte interval ledger"),
            Self::DmaRegIncrement => ("cp.dma.form.register_increment", "-", "AMD PAL PM4_ME_DMA_DATA SAS/SAIC"),
        }
    }

    pub(crate) const fn rule(self) -> Rule {
        Rule::WifComp(self)
    }
}

pub(crate) fn note(scope: &mut Scope, at: At, check: Check, part: u8, outcome: Outcome, value: Option<u64>) {
    scope.check(at, check.rule(), part, outcome, value);
}

/// Receipt from a shared predicate, separate from the shadow verdict.
#[derive(Clone, Copy, Debug)]
pub(crate) struct NativePredicate(());

impl NativePredicate {
    #[inline(always)]
    pub(crate) fn evaluate<T>(predicate: impl FnOnce() -> T) -> (T, Self) {
        (predicate(), Self(()))
    }
}

/// The decisions made while analysing an identified program. Replay shares
/// these immutable visits across occurrences of the same program and SGPR layout.
#[derive(Clone, Copy)]
pub(crate) struct ProofVisit {
    native: Option<NativePredicate>,
    rule: Check,
    pc: u64,
    part: u8,
    outcome: Outcome,
    reason: Option<&'static str>,
    native_copy_predicate: bool,
}

#[cfg(test)]
impl ProofVisit {
    pub(crate) fn matches(&self, rule: Check, outcome: Outcome) -> bool {
        self.rule == rule && self.outcome == outcome
    }
}

pub(crate) struct ProofTrace<'a, const ENABLED: bool>(pub(crate) Option<&'a mut Vec<ProofVisit>>);

impl<const ENABLED: bool> ProofTrace<'_, ENABLED> {
    #[inline(always)]
    pub(crate) fn check(&mut self, rule: Check, pc: u32, part: u8, pass: bool, reason: &'static str) -> bool {
        self.check_origin::<false>(rule, pc, part, pass, reason)
    }

    #[inline(always)]
    pub(crate) fn check_origin<const COPY: bool>(&mut self, rule: Check, pc: u32, part: u8, pass: bool, reason: &'static str) -> bool {
        if ENABLED && let Some(visits) = &mut self.0 {
            let native = (!COPY).then(|| NativePredicate::evaluate(|| ()).1);
            visits.push(ProofVisit { native, rule, pc: u64::from(pc), part, outcome: Outcome::Exact(pass), reason: (!pass).then_some(reason), native_copy_predicate: cfg!(test) && COPY });
        }
        pass
    }

    #[inline(always)]
    pub(crate) fn capture<T>(&mut self, rule: Check, pc: u32, part: u8, result: Result<T, &'static str>) -> Result<T, &'static str> {
        self.capture_origin::<false, T>(rule, pc, part, result)
    }

    #[inline(always)]
    pub(crate) fn capture_origin<const COPY: bool, T>(&mut self, rule: Check, pc: u32, part: u8, result: Result<T, &'static str>) -> Result<T, &'static str> {
        if ENABLED && let Some(visits) = &mut self.0 {
            let native = (!COPY).then(|| NativePredicate::evaluate(|| ()).1);
            visits.push(ProofVisit { native, rule, pc: u64::from(pc), part, outcome: Outcome::Exact(result.is_ok()), reason: result.as_ref().err().copied(), native_copy_predicate: cfg!(test) && COPY });
        }
        result
    }

    #[inline(always)]
    pub(crate) fn selector(&mut self, rule: Check, pc: u32, taken: bool, route: &'static str) {
        let (taken, native) = NativePredicate::evaluate(|| taken);
        self.proof_selector(rule, pc, taken, route, Some(native));
    }

    #[inline(always)]
    pub(in crate::gpu::native_frame) fn copy_selector(&mut self, rule: Check, pc: u32, taken: bool, route: &'static str) {
        self.proof_selector(rule, pc, taken, route, None);
    }

    #[inline(always)]
    fn proof_selector(&mut self, rule: Check, pc: u32, taken: bool, route: &'static str, native: Option<NativePredicate>) {
        if ENABLED && let Some(visits) = &mut self.0 {
            visits.push(ProofVisit { native, rule, pc: u64::from(pc), part: 0, outcome: Outcome::Selector { taken, route }, reason: None, native_copy_predicate: false });
        }
    }
}

#[cfg(test)]
struct CopyFixture<'a> {
    batch: &'a mut rdna::seal::WitnessBatch,
    input: &'a mut dyn FnMut(rdna::seal::RowKey<'static>, &'static str, u64) -> Option<rdna::seal::Input>,
}

/// Input bound before a copy predicate starts. The seal batch can be borrowed
/// later because recursive address and interval operations use it too.
pub(in crate::gpu::native_frame) struct CopyEvaluationInput(rdna::seal::Input);

/// A replay-only observer. Callers select the path before running a command.
pub(crate) struct Trace<'a, const ENABLED: bool, const COPY_SEAL: bool = false> {
    scope: Option<&'a mut Scope>,
    at: At,
    reached: u8,
    taint_source: Option<&'static str>,
    assumption: Option<&'static str>,
    #[cfg(test)]
    copy_fixture: Option<CopyFixture<'a>>,
}

impl<'a, const ENABLED: bool, const COPY_SEAL: bool> Trace<'a, ENABLED, COPY_SEAL> {
    pub(crate) fn new(scope: Option<&'a mut Scope>, at: At) -> Self {
        Self { scope, at, reached: 0, taint_source: None, assumption: None,
            #[cfg(test)]
            copy_fixture: None,
        }
    }

    #[cfg(test)]
    pub(in crate::gpu::native_frame) fn with_copy_fixture(
        batch: &'a mut rdna::seal::WitnessBatch,
        input: &'a mut dyn FnMut(rdna::seal::RowKey<'static>, &'static str, u64) -> Option<rdna::seal::Input>,
    ) -> Self {
        let mut trace = Self::new(None, At { queue: 0, submit: 0, seq: 0, packet: 0 });
        trace.copy_fixture = Some(CopyFixture { batch, input });
        trace
    }

    pub(crate) fn program_shapes(
        &mut self, program: u64, address: u64, user_sgprs: u16,
        decode: impl FnOnce() -> Result<Vec<rdna::Inst>, &'static str>,
    ) {
        if !ENABLED {
            return;
        }
        let Some(scope) = &mut self.scope else { return };
        let key = (program, address, user_sgprs);
        let visits = match scope.proof_shapes.entry(key) {
            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::btree_map::Entry::Vacant(entry) => {
                let insts = match decode() {
                    Ok(insts) => insts,
                    Err(reason) => {
                        scope.check(self.at, Check::CopyShape.rule(), 1, Outcome::Unresolved(reason), None);
                        scope.check(self.at, Check::FillShape.rule(), 1, Outcome::Unresolved(reason), None);
                        return;
                    }
                };
                let mut visits = Vec::new();
                let mut trace = ProofTrace::<true>(Some(&mut visits));
                use crate::gpu::native_frame::{copyproof, fillproof};
                let copy = copyproof::prove_with(&insts, user_sgprs, &mut trace);
                let fill = fillproof::prove_with(&insts, user_sgprs, &mut trace);
                let _ = trace.capture(Check::CopyShape, 0, 0, copy);
                let _ = trace.capture(Check::FillShape, 0, 0, fill);
                entry.insert(visits)
            }
        };
        let checks = scope.checks.entry(self.at).or_default();
        checks.extend(visits.iter().map(|v| super::Check {
            image_native: None, range_guard: None, assumption: None, site: None, range_native: None, predicate: None, translation_native: None, compute_native: v.native, rule: v.rule.rule(), part: v.part, outcome: v.outcome, value: Some(v.pc), reason: v.reason,
            guard: Default::default(), blockers: Vec::new(), records: None, native: None, native_copy_predicate: cfg!(test) && v.native_copy_predicate,
            #[cfg(test)]
            native_predicate: false,
        }));
    }

    #[cfg(test)]
    pub(crate) fn has_outcome(&self, rule: Check, outcome: Outcome) -> bool {
        self.scope.as_ref().and_then(|scope| scope.checks.get(&self.at))
            .is_some_and(|checks| checks.iter().any(|check| check.rule == rule.rule() && check.outcome == outcome))
    }

    #[cfg(test)]
    pub(crate) fn has_native_branch(&self, rule: Check, part: u8, taken: bool, route: &'static str) -> bool {
        self.scope.as_ref().and_then(|scope| scope.checks.get(&self.at)).is_some_and(|visits| {
            visits.iter().any(|visit| visit.native_predicate && visit.rule == rule.rule()
                && visit.part == part && visit.outcome == (Outcome::Selector { taken, route }))
        })
    }

    pub(crate) fn scope(&mut self) -> Option<&mut Scope> {
        if ENABLED { self.scope.as_deref_mut() } else { None }
    }

    /// Use sealed evidence with the forwarding path's ordinary copy
    /// semantics. The survey's more permissive traversal remains separate.
    #[inline(always)]
    pub(in crate::gpu::native_frame) fn native_decision_trace(&mut self) -> Option<Trace<'_, false, true>> {
        if !ENABLED || self.taint_source.is_some() || self.assumption.is_some() {
            return None;
        }
        let at = self.at;
        Some(Trace::new(Some(self.scope()?), at))
    }

    #[inline(always)]
    pub(in crate::gpu::native_frame) fn native_evaluation(
        &mut self, row: rdna::seal::RowKey<'static>, specialization: &'static str,
    ) -> Option<rdna::seal::Evaluation<'_, rdna::seal::On>> {
        if !COPY_SEAL || self.taint_source.is_some() || self.assumption.is_some() {
            return None;
        }
        Self::open_copy_evaluation(self.scope.as_deref_mut()?, self.at, row, specialization)
    }

    #[inline(always)]
    fn open_copy_evaluation<'s>(
        scope: &'s mut Scope, at: At, row: rdna::seal::RowKey<'static>, specialization: &'static str,
    ) -> Option<rdna::seal::Evaluation<'s, rdna::seal::On>> {
        let capture = scope.native_seal_capture?;
        Some(rdna::seal::Evaluation::begin(&mut scope.sealed, || {
            Self::copy_replay_input(capture, at, row, specialization)
        }))
    }

    fn copy_replay_input(
        capture: u64, at: At, row: rdna::seal::RowKey<'static>, specialization: &'static str,
    ) -> rdna::seal::Input {
        rdna::seal::Input {
            row,
            // The speculative copy survey cannot contribute exact evidence.
            scenario: "native-replay",
            class: "command_operands",
            occurrence: rdna::seal::Occurrence { command: at.cmd(), version: at.submit, generation: 0 },
            run: rdna::seal::Run::Replay { capture },
            provenance: rdna::seal::Provenance::Exact { facts: row.prerequisite },
            device_offer: 0,
            specialization,
        }
    }

    /// Each copy predicate gets its own evaluation, even when several
    /// instructions in a program use the same admitted form.
    #[inline(always)]
    pub(in crate::gpu::native_frame) fn copy_evaluation(
        &mut self, row: rdna::seal::RowKey<'static>, predicate: &'static str, operand: u64,
    ) -> Option<rdna::seal::Evaluation<'_, rdna::seal::On>> {
        let input = self.prepare_copy_input(row, predicate, operand)?;
        Some(self.begin_copy_evaluation(input))
    }

    #[inline(always)]
    pub(in crate::gpu::native_frame) fn prepare_copy_input(
        &mut self, row: rdna::seal::RowKey<'static>, predicate: &'static str, _operand: u64,
    ) -> Option<CopyEvaluationInput> {
        if !COPY_SEAL || self.taint_source.is_some() || self.assumption.is_some() {
            return None;
        }
        #[cfg(test)]
        if let Some(fixture) = &mut self.copy_fixture {
            return (fixture.input)(row, predicate, _operand).map(CopyEvaluationInput);
        }
        let capture = self.scope.as_ref()?.native_seal_capture?;
        Some(CopyEvaluationInput(Self::copy_replay_input(capture, self.at, row, predicate)))
    }

    #[inline(always)]
    pub(in crate::gpu::native_frame) fn begin_copy_evaluation(
        &mut self, input: CopyEvaluationInput,
    ) -> rdna::seal::Evaluation<'_, rdna::seal::On> {
        #[cfg(test)]
        if let Some(fixture) = &mut self.copy_fixture {
            return rdna::seal::Evaluation::begin(fixture.batch, || input.0);
        }
        let scope = self.scope.as_deref_mut().expect("prepared copy input has a replay scope");
        rdna::seal::Evaluation::begin(&mut scope.sealed, || input.0)
    }

    /// Mark exactly the private checks that read a tainted specimen.
    pub(crate) fn with_taint(&mut self, source: Option<&'static str>, observe: impl FnOnce(&mut Self)) {
        if ENABLED {
            let previous = self.taint_source;
            self.taint_source = source.or(previous);
            observe(self);
            self.taint_source = previous;
        }
    }

    pub(crate) fn assuming(&mut self, proof: &'static str, observe: impl FnOnce(&mut Self)) {
        if ENABLED {
            let previous = self.assumption.replace(proof);
            observe(self);
            self.assumption = previous;
        }
    }

    fn classify(&self, outcome: Outcome) -> Outcome {
        match (outcome, self.taint_source, self.assumption) {
            (Outcome::Exact(pass) | Outcome::Selector { taken: pass, .. }, Some(source), _) =>
                Outcome::Tainted { pass, source },
            (Outcome::Exact(pass) | Outcome::Selector { taken: pass, .. }, None, Some(proof)) =>
                Outcome::Assumed { pass, proof },
            _ => outcome,
        }
    }

    pub(crate) fn note(&mut self, check: Check, outcome: Outcome) {
        let outcome = self.classify(outcome);
        if ENABLED && let Some(scope) = &mut self.scope {
            note(scope, self.at, check, 0, outcome, None);
        }
    }

    pub(crate) fn result<T>(&mut self, check: Check, result: &Result<T, &'static str>) {
        let outcome = self.classify(Outcome::Exact(result.is_ok()));
        if ENABLED && let Some(scope) = &mut self.scope {
            scope.named(self.at, check.rule(), 0, outcome, None, result.as_ref().err().copied());
        }
    }

    pub(crate) fn indexed(&mut self, check: Check, index: u64, part: u8, outcome: Outcome, reason: Option<&'static str>) {
        let outcome = self.classify(outcome);
        if ENABLED && let Some(scope) = &mut self.scope {
            scope.named(self.at, check.rule(), part, outcome, Some(index), reason);
        }
    }

    /// Record the decision of a shared native producer at its call site.
    #[inline(always)]
    pub(crate) fn native(
        &mut self, check: Check, index: u64, part: u8, outcome: Outcome, reason: Option<&'static str>,
    ) {
        if ENABLED {
            let outcome = self.classify(outcome);
            if let Some(scope) = &mut self.scope {
                scope.native(self.at, check.rule(), part, outcome, Some(index), reason);
            }
        }
    }

    #[inline(always)]
    pub(crate) fn native_result<T>(&mut self, check: Check, index: u64, part: u8, result: &Result<T, &'static str>) {
        if ENABLED {
            self.native(check, index, part, Outcome::Exact(result.is_ok()), result.as_ref().err().copied());
        }
    }

    pub(crate) fn native_receipt(
        &mut self, check: Check, outcome: Outcome, reason: &'static str, predicate: NativePredicate,
    ) {
        let outcome = self.classify(outcome);
        let at = self.at;
        if let Some(scope) = self.scope() {
            scope.native_receipt(at, check.rule(), 0, outcome, None, Some(reason), predicate);
        }
    }

    pub(crate) fn indexed_result<T>(&mut self, check: Check, index: u64, part: u8, result: &Result<T, &'static str>) {
        let reason = result.as_ref().err().copied();
        let outcome = match reason {
            Some(missing @ ("copy_observation_budget" | crate::gpu::native_frame::copyproof::why::CONSTANT_UNREAD
                | crate::gpu::native_frame::copyproof::why::USER_ABSENT)) if ENABLED => Outcome::Unresolved(missing),
            _ => Outcome::Exact(result.is_ok()),
        };
        self.indexed(check, index, part, outcome, reason);
    }

    #[inline(always)]
    pub(crate) fn capture<T>(&mut self, check: Check, index: u64, part: u8, result: Result<T, &'static str>) -> Result<T, &'static str> {
        if ENABLED {
            self.indexed_result(check, index, part, &result);
        }
        result
    }

    /// Only copyproof and the DMA range ledger call this with native predicate results.
    /// The ordinary note/indexed paths deliberately leave the origin unstamped.
    #[inline(always)]
    pub(in crate::gpu::native_frame) fn copy_predicate(
        &mut self, check: Check, index: u64, part: u8, outcome: Outcome, reason: Option<&'static str>,
    ) {
        if ENABLED {
            let outcome = self.classify(outcome);
            if let Some(scope) = &mut self.scope {
                scope.checks.entry(self.at).or_default().push(super::Check {
                    rule: check.rule(), part, outcome, value: Some(index), reason,
                    guard: Default::default(), blockers: Vec::new(), records: None, native: None, native_copy_predicate: cfg!(test), range_guard: None, assumption: None, site: None, range_native: None, predicate: None, translation_native: None, compute_native: None, image_native: None,
                    #[cfg(test)]
                    native_predicate: false,
                });
            }
        }
    }

    #[inline(always)]
    pub(in crate::gpu::native_frame) fn copy_capture<T>(
        &mut self, check: Check, index: u64, part: u8, result: Result<T, &'static str>,
    ) -> Result<T, &'static str> {
        if ENABLED {
            let reason = result.as_ref().err().copied();
            let outcome = match reason {
                Some(missing @ ("copy_observation_budget" | crate::gpu::native_frame::copyproof::why::CONSTANT_UNREAD
                    | crate::gpu::native_frame::copyproof::why::USER_ABSENT)) => Outcome::Unresolved(missing),
                _ => Outcome::Exact(result.is_ok()),
            };
            self.copy_predicate(check, index, part, outcome, reason);
        }
        result
    }

    pub(in crate::gpu::native_frame) fn copy_proof(
        &mut self, shape: &crate::gpu::native_frame::copyproof::CopyShape, user: &[Option<u32>], rsrc2: u32,
        groups: [u32; 3], local: [u32; 3], whole: bool, word: &dyn Fn(u64) -> Result<u32, &'static str>,
    ) {
        if ENABLED {
            use crate::gpu::native_frame::copyproof;
            self.assuming("recorded_launch_with_command_entry_words", |trace| {
                let result = copyproof::dispatch_copy_known(shape, user, rsrc2, groups, local, whole, word, trace);
                match &result {
                    Err(reason @ ("copy_observation_budget" | copyproof::why::CONSTANT_UNREAD | copyproof::why::USER_ABSENT)) =>
                        trace.note(Check::CopyLaunch, Outcome::Unresolved(reason)),
                    _ => trace.result(Check::CopyLaunch, &result),
                }
            });
        }
    }

    pub(in crate::gpu::native_frame) fn partial_fill_proof(
        &mut self, shape: &crate::gpu::native_frame::fillproof::FillShape, user: &[Option<u32>], rsrc2: u32,
        groups: [u32; 3], local: [u32; 3], whole: bool,
    ) {
        if ENABLED {
            self.assuming("recorded_launch_with_clean_fill_inputs", |trace| {
                crate::gpu::native_frame::fillproof::observe_partial_fill(
                    shape, user, rsrc2, groups, local, whole, |rule, outcome, name, predicate| {
                        trace.native_receipt(rule, outcome, name, predicate);
                    });
                for (rule, domain, name, predicate) in crate::gpu::native_frame::fillproof::fill_group_domains(shape) {
                    trace.native_receipt(rule, Outcome::WifComp(domain), name, predicate);
                }
                trace.note(Check::FillLaunch, Outcome::Unresolved("fill_register_values_unproved"));
            });
        }
    }

    pub(in crate::gpu::native_frame) fn fill_proof(
        &mut self, shape: &crate::gpu::native_frame::fillproof::FillShape, user: &[u32], rsrc2: u32,
        groups: [u32; 3], local: [u32; 3], whole: bool,
    ) {
        if ENABLED {
            self.assuming("recorded_launch_with_clean_fill_inputs", |trace| {
                let result = crate::gpu::native_frame::fillproof::dispatch_fill_native(
                    shape, user, rsrc2, groups, local, whole, |rule, outcome, name, predicate| {
                        trace.native_receipt(rule, outcome, name, predicate);
                    });
                trace.result(Check::FillLaunch, &result);
            });
        }
    }

    pub(crate) fn texel_view(
        &mut self, resource: u64, checks: crate::gpu::native_frame::fmtbuf::TexelViewChecks, tainted: bool,
    ) {
        use crate::gpu::native_frame::fmtbuf::refusal;
        self.with_taint(tainted.then_some("run_all_texel_binding"), |trace| {
            trace.indexed(Check::TexelFeature, resource, 0, Outcome::Exact(checks.has_format_feature),
                Some(refusal::FORMAT_UNSUPPORTED));
            trace.indexed(Check::TexelAlignment, resource, 0, Outcome::Exact(checks.aligned),
                Some(refusal::TEXEL_OFFSET_ALIGNMENT));
            let extent = checks.fits.map_or(Outcome::NotApplicable("aligned_view_offset_absent"), Outcome::Exact);
            trace.indexed(Check::TexelExtent, resource, 0, extent, Some(refusal::TEXEL_RANGE_OVER_LIMIT));
        });
    }

    pub(crate) fn sgpr_window(&mut self, offer: Option<&crate::gpu::offer::Offer>) {
        if !ENABLED {
            return;
        }
        // VUID-VkWriteDescriptorSet-descriptorType-00332: a uniform descriptor range
        // is "less than or equal to VkPhysicalDeviceLimits::maxUniformBufferRange".
        use crate::gpu::offer::UNIFORM_RANGE_BELOW_SGPR_WINDOW;
        let Some(offer) = offer else {
            self.note(Check::SgprWindow, Outcome::Unresolved("sgpr_device_offer_unavailable"));
            return;
        };
        self.indexed(Check::SgprWindow, u64::from(offer.report.limits.max_uniform_buffer_range), 0,
            Outcome::Exact(offer.sgpr_window_refusal().is_none()), Some(UNIFORM_RANGE_BELOW_SGPR_WINDOW));
    }

    const RECORD_STAGES: [Check; 3] = [Check::RecordCmd, Check::RecordSgpr, Check::RecordLaunch];

    pub(crate) fn record<T>(&mut self, stage: u8, result: &Result<T, &'static str>) {
        self.reached |= 1 << stage;
        self.native_result(Self::RECORD_STAGES[stage as usize], 0, 0, result);
    }

    pub(crate) fn close_recording(&mut self, inapplicable: Option<&'static str>) {
        for (part, check) in Self::RECORD_STAGES.into_iter().enumerate() {
            if self.reached & (1 << part) == 0 {
                self.note(check, match inapplicable {
                    Some(route) => Outcome::NotApplicable(route),
                    None => Outcome::Unresolved("recording_prerequisite_not_reached"),
                });
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum FillEquality {
    Never,
    Always,
    Words { missing: u32, fixed: Option<u32> },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Domain {
    CopyProof(crate::gpu::native_frame::copyproof::CopyPartition),
    /// Alignment of an unknown u32 START with a known nonzero local size.
    StartMultiple(u32),
    /// Which explicit u32 START does not exceed DIM for a known DIM.
    StartAtMost(u32),
    /// The thread DIM is known but local size is an encoded unsigned 16-bit field.
    LocalDivides(u32),
    StartAndLocal,
    StorageMipSpan,
    BufferSpec(bool),
    BufferRecords { zero: bool, first: Option<u32> },
    BufferJointRange { known: u8, sources: [u8; 4], pass: bool, fail: bool },
    DirectEmpty { missing: u8, dim: [u32; 3], can_be_empty: bool },
    IndirectCountAndLocal { known_mask: u32, known_value: u32, limit: u32 },
    DirectBaseLocals { dim: u32, limit: u32, start: Option<u32>, needs_positive_start: bool },
    DwordOffset,
    DwordOffsetAndLength(u64),
    TrapOrZero { trap: u32, field: u32 },
    UniformByte,
    FillFormats(u128),
    NonzeroFillCount,
    EqualFillWords { missing: u32, fixed: Option<u32> },
    FillStride(u8),
    FillGroupSize(u32),
    FillGroupId(u64),
    FillComponents { components: u8, partition: [FillEquality; 4] },
    FillFloatWord,
    DmaRegisterCount,
    AllFillWords,
    /// Equal-length CP copy with an unknown physical placement. The guard
    /// fixes valid dword-aligned placements and representable endpoints.
    CopyPlacement { len: u64, held: Option<u64> },
}

fn fill_component_masks(components: u8) -> [u128; 4] {
    crate::gpu::native_frame::fillproof::fill_formats_for_shape(components)
}

impl Domain {
    /// Project the aligned, nonempty, nonzero-base guard onto one axis.
    /// Encoded local sizes 0 and 1 both use divisor 1. For a fixed START
    /// only its divisors are feasible. A missing START can be zero unless
    /// this axis alone must supply a base, in which case it can be local.
    fn direct_base_partition(self) -> (bool, bool) {
        let Self::DirectBaseLocals { dim, limit, start, needs_positive_start } = self else { unreachable!() };
        if dim == 0 || start.is_some_and(|start| start >= dim || needs_positive_start && start == 0)
            || (needs_positive_start && start.is_none() && dim <= 1) {
            return (false, false);
        }
        let max_local = u32::from(u16::MAX);
        let largest = match start {
            Some(start) if start != 0 => {
                let mut largest = 1;
                let mut divisor = 1;
                while divisor <= start / divisor {
                    if start % divisor == 0 {
                        let paired = start / divisor;
                        largest = largest.max(divisor);
                        if paired <= max_local {
                            largest = largest.max(paired);
                        }
                    }
                    divisor += 1;
                }
                largest
            }
            None if needs_positive_start => max_local.min(dim - 1),
            _ => max_local,
        };
        let fits = crate::gpu::native_frame::compute::dispatch_base_fits;
        (fits(0, dim.div_ceil(largest), limit), !fits(0, dim, limit))
    }

    /// Both word extremums are feasible with the held mask. The limit is
    /// monotone in both the unsigned count and max(FULL, 1).
    fn indirect_count_partition(self) -> (bool, bool) {
        let Self::IndirectCountAndLocal { known_mask, known_value, limit } = self else { unreachable!() };
        (u64::from(known_value) <= u64::from(limit) * u64::from(u16::MAX),
            (known_value | !known_mask) > limit)
    }

    fn varies(self) -> bool {
        match self {
            Self::CopyProof(partition) => partition.varies(),
            Self::FillFormats(allowed) => allowed != 0 && allowed != u128::MAX,
            Self::NonzeroFillCount | Self::EqualFillWords { .. } | Self::FillFloatWord => true,
            Self::FillStride(components) => fill_component_masks(components).into_iter().any(|mask| mask != 0),
            Self::FillComponents { components, partition } => {
                let applicable = fill_component_masks(components);
                let has = |value| applicable.into_iter().zip(partition).any(|(mask, eq)| mask != 0 && eq == value);
                partition.into_iter().any(|eq| matches!(eq, FillEquality::Words { .. }))
                    || (has(FillEquality::Always) && has(FillEquality::Never))
            }
            Self::FillGroupSize(shift) => shift < 16,
            Self::FillGroupId(bits) => bits != 0,
            Self::DmaRegisterCount => true,
            Self::AllFillWords => false,
            Self::StartMultiple(local) => local > 1,
            Self::StartAtMost(dim) => dim != u32::MAX,
            Self::LocalDivides(value) => value != 0,
            Self::StartAndLocal | Self::StorageMipSpan => true,
            Self::BufferSpec(_) => false,
            Self::BufferRecords { zero, first } => (zero || first.is_some()) && !(zero && first == Some(1)),
            Self::BufferJointRange { pass, fail, .. } => pass && fail,
            Self::DirectBaseLocals { .. } => self.direct_base_partition() == (true, true),
            Self::DirectEmpty { can_be_empty, .. } => can_be_empty,
            Self::IndirectCountAndLocal { .. } => self.indirect_count_partition() == (true, true),
            Self::DwordOffset | Self::TrapOrZero { .. } | Self::UniformByte | Self::CopyPlacement { .. } => true,
            Self::DwordOffsetAndLength(len) => len % 4 == 0,
        }
    }

    pub(super) fn category(self, conditional: bool) -> Option<u8> {
        match self {
            Self::FillFormats(0) | Self::BufferSpec(false) | Self::BufferRecords { zero: false, first: None }
                | Self::BufferJointRange { pass: false, fail: true, .. } =>
                Some(if conditional { 2 } else { 1 }),
            Self::CopyProof(partition) => partition.category(conditional),
            Self::FillGroupId(0) | Self::FillGroupSize(16..) => Some(if conditional { 2 } else { 1 }),
            Self::FillStride(n) if fill_component_masks(n) == [0; 4] =>
                Some(if conditional { 2 } else { 1 }),
            Self::FillComponents { components, partition } if fill_component_masks(components).into_iter()
                .zip(partition).all(|(mask, eq)| mask == 0 || eq == FillEquality::Never) =>
                Some(if conditional { 2 } else { 1 }),
            Self::DwordOffsetAndLength(len) if len % 4 != 0 => Some(if conditional { 2 } else { 1 }),
            Self::DirectBaseLocals { .. } => match self.direct_base_partition() {
                (true, true) => Some(4),
                (false, true) => Some(if conditional { 2 } else { 1 }),
                _ => None,
            },
            Self::DwordOffsetAndLength(len) if len % 4 != 0 => Some(if conditional { 2 } else { 1 }),
            Self::IndirectCountAndLocal { .. } => match self.indirect_count_partition() {
                (true, true) => Some(4),
                (false, true) => Some(if conditional { 2 } else { 1 }),
                _ => None,
            },
            _ if self.varies() => Some(4),
            _ => None,
        }
    }

    pub(super) fn template(self, reason: &str) -> String {
        let (domain, pass, fail) = match self {
            Self::CopyProof(partition) => return partition.template(reason),
            Self::TrapOrZero { trap, field } => ("COMPUTE_PGM_RSRC2:u32", format!("word&{trap:#x}==0||word&{field:#x}==0"), format!("word&{trap:#x}!=0&&word&{field:#x}!=0")),
            Self::FillFormats(allowed) => return format!(
                "mode=OVER-VALUES outcome={} domain=Vsharp_FORMAT:0..127 pass_bits={allowed:#034x} fail_bits={:#034x} coverage=exhaustive reason={reason}",
                if allowed == 0 { "FAILS-FOR-ALL" } else if allowed == u128::MAX { "PASSES-FOR-ALL" } else { "DEPENDS" }, !allowed),
            Self::NonzeroFillCount => ("Vsharp_NUM_RECORDS:u32", "1..=4294967295".to_owned(), "0".to_owned()),
            Self::EqualFillWords { missing, fixed } => {
                let equal = fixed.map_or_else(|| "all_missing_user_words_equal".to_owned(), |word| format!("all_missing_user_words_equal_{word:#x}"));
                return format!("mode=OVER-VALUES outcome=DEPENDS domain=user_sgpr:u32(mask={missing:#x}) pass_if={equal} fail_if=!({equal}) coverage=exact_partition reason={reason}");
            }
            Self::FillStride(components) => {
                let formats = fill_component_masks(components);
                let kind = if self.varies() { "DEPENDS" } else { "FAILS-FOR-ALL" };
                return format!("mode=OVER-VALUES outcome={kind} domain=FORMAT:u7,STRIDE:u14 pass_if=(FORMAT_in_mask_and_STRIDE_equals_4_times_count) masks_for_counts_1_to_4={formats:#x?} fail_if=all_other_pairs coverage=exact_partition reason={reason}");
            }
            Self::FillGroupSize(shift) => ("NUM_THREAD_FULL:u16", format!("trailing_zeros(max(value,1))=={shift}"),
                format!("trailing_zeros(max(value,1))!={shift}")),
            Self::FillGroupId(bits) => {
                let kind = if bits == 0 { "FAILS-FOR-ALL" } else { "DEPENDS" };
                return format!("mode=OVER-VALUES outcome={kind} domain=(TGID_X_EN<<5)|USER_SGPR pass_bits={bits:#018x} fail_bits={:#018x} coverage=exhaustive reason={reason}", !bits);
            }
            Self::FillComponents { components, partition } => {
                let masks = fill_component_masks(components);
                let parts: [(u128, FillEquality); 4] = std::array::from_fn(|n| (masks[n], partition[n]));
                let kind = if self.varies() { "DEPENDS" }
                    else if parts.iter().any(|&(mask, eq)| mask != 0 && eq == FillEquality::Always) { "PASSES-FOR-ALL" }
                    else { "FAILS-FOR-ALL" };
                return format!("mode=OVER-VALUES outcome={kind} domain=applicable_FORMAT_and_user_sgpr_words partitions={parts:#x?} pass_if=Always_or_Words_equal_to_fixed_or_each_other fail_if=Never_or_Words_unequal coverage=exact_partition reason={reason}");
            }
            Self::FillFloatWord => {
                let (integer, float) = crate::gpu::native_frame::fillproof::fill_float_formats();
                return format!("mode=OVER-VALUES outcome=DEPENDS domain=applicable_FORMAT_and_first_user_word:u32 pass_if=FORMAT_in_{integer:#034x}||word==0 fail_if=FORMAT_in_{float:#034x}&&word!=0 coverage=exact_partition reason={reason}");
            }
            Self::DmaRegisterCount => ("SAIC:bool,BYTE_COUNT:u26", "SAIC==1||BYTE_COUNT<=4".to_owned(),
                "SAIC==0&&BYTE_COUNT>4".to_owned()),
            Self::AllFillWords => ("vkCmdFillBuffer.data:u32", "all".to_owned(), "empty_set".to_owned()),
            Self::DirectBaseLocals { dim, limit, start, needs_positive_start } => {
                let category = match self.direct_base_partition() {
                    (true, true) => "DEPENDS",
                    (false, true) => "FAILS-FOR-ALL",
                    (true, false) => "PASSES-FOR-ALL",
                    (false, false) => return format!("mode=NOT-APPLICABLE outcome=aligned_nonempty_base_impossible reason={reason}"),
                };
                let feasible = match start {
                    Some(start) => format!("{start}<={dim}-1&&{start}%local==0&&(!{needs_positive_start}||{start}!=0)"),
                    None if needs_positive_start => format!("local<{dim}"),
                    None => "true".to_owned(),
                };
                return format!("mode=OVER-VALUES outcome={category} domain=FULL:u16 local=max(FULL,1) feasible_if={feasible} pass_if=ceil({dim}/local)<={limit} fail_if=ceil({dim}/local)>{limit} coverage=exact_partition reason={reason}");
            }
            Self::CopyPlacement { len, held } => {
                let allocation_limit = u64::MAX - len;
                let fixed = held.map_or_else(|| "src_and_dst_offsets".to_owned(), |offset| format!("one_offset={offset}"));
                let domain = format!("valid_dword_placements({fixed},max_offset={allocation_limit},same_buffer:bool)");
                let intersects = if let Some(offset) = held {
                    // Equal-length half-open overlap is symmetric. Saturate
                    // the lower bound before rounding to the valid offsets.
                    let lo = offset.saturating_sub(len - 1).next_multiple_of(4);
                    let hi = ((offset + len - 1).min(allocation_limit) / 4) * 4;
                    format!("missing_offset_in_{lo}..={hi}")
                } else {
                    format!("abs_diff(src,dst)<{len}")
                };
                return format!("mode=OVER-VALUES outcome=DEPENDS domain={domain} pass_if=!same_buffer||!({intersects}) fail_if=same_buffer&&({intersects}) coverage=exact_partition reason={reason}");
            }
            Self::UniformByte => ("fill_word:u32", "word==(word&255)*0x01010101".to_owned(), "word!=(word&255)*0x01010101".to_owned()),
            Self::DwordOffset => ("device_offset:u64", "offset%4==0".to_owned(), "offset%4!=0".to_owned()),
            Self::DwordOffsetAndLength(len) => ("device_offset:u64", format!("{len}%4==0&&offset%4==0"), format!("{len}%4!=0||offset%4!=0")),
            Self::BufferSpec(pass) => {
                let kind = if pass { "PASSES-FOR-ALL" } else { "FAILS-FOR-ALL" };
                let (yes, no) = if pass { ("all", "none") } else { ("none", "all") };
                return format!("mode=OVER-VALUES outcome={kind} domain=Vsharp:all_encodings pass_if={yes} fail_if={no} coverage=exact_partition reason={reason}");
            }
            Self::BufferRecords { zero, first } => {
                let pass = first.map_or_else(|| format!("{zero}&&NUM_RECORDS==0"),
                    |first| format!("({zero}&&NUM_RECORDS==0)||NUM_RECORDS>={first}"));
                let kind = if self.varies() { "DEPENDS" } else if zero { "PASSES-FOR-ALL" } else { "FAILS-FOR-ALL" };
                return format!("mode=OVER-VALUES outcome={kind} domain=Vsharp_NUM_RECORDS:u32 pass_if={pass} fail_if=!({pass}) coverage=exact_partition reason={reason}");
            }
            Self::BufferJointRange { known, sources, pass, fail } => {
                let kind = if pass && fail { "DEPENDS" } else if pass { "PASSES-FOR-ALL" } else { "FAILS-FOR-ALL" };
                return format!("mode=OVER-VALUES outcome={kind} domain=Vsharp(held_mask={known:#x},equal_word_sources={sources:?}) pass_if=native_buffer_range_accepts fail_if=native_buffer_range_refuses coverage=exact_partition reason={reason}");
            }
            Self::StorageMipSpan => ("Tsharp_BASE_LEVEL:u4,LAST_LEVEL:u4", format!("base<=last&&last-base<{}", rdna::translate::MIP_VIEWS),
                format!("last<base||last-base>={}", rdna::translate::MIP_VIEWS)),
            Self::StartAndLocal => ("START:u32,FULL:u16", "START%max(FULL,1)==0".to_owned(), "START%max(FULL,1)!=0".to_owned()),
            Self::DirectEmpty { missing, dim, .. } => ("START:u32_per_missing_axis", format!("any_axis_in_mask({missing:#x},START>=DIM{dim:?})"),
                format!("all_axes_in_mask({missing:#x},START<DIM{dim:?})")),
            Self::IndirectCountAndLocal { known_mask, known_value, limit } => {
                let kind = match self.indirect_count_partition() {
                    (true, true) => "DEPENDS",
                    (true, false) => "PASSES-FOR-ALL",
                    (false, _) => "FAILS-FOR-ALL",
                };
                return format!("mode=OVER-VALUES outcome={kind} domain=argument:u32(mask={known_mask:#x},value={known_value:#x}),FULL:u16 pass_if=argument<={limit}*max(FULL,1) fail_if=argument>{limit}*max(FULL,1) coverage=exact_partition reason={reason}");
            }
            Self::StartMultiple(local) => ("START:u32", format!("START%{local}==0"), format!("START%{local}!=0")),
            Self::StartAtMost(dim) => ("START:u32", format!("START<={dim}"), format!("START>{dim}")),
            Self::LocalDivides(value) => ("NUM_THREAD_FULL:u16", format!("{value}%max(local,1)==0"), format!("{value}%max(local,1)!=0")),
        };
        let kind = match self {
            Self::DirectEmpty { can_be_empty: false, .. } | Self::FillGroupSize(16..) => "FAILS-FOR-ALL",
            Self::DwordOffsetAndLength(len) if len % 4 != 0 => "FAILS-FOR-ALL",
            _ if self.varies() => "DEPENDS",
            _ => "PASSES-FOR-ALL",
        };
        format!("mode=OVER-VALUES outcome={kind} domain={domain} pass_if={pass} fail_if={fail} coverage=exact_partition reason={reason}")
    }
}


/// Report visit coverage independently of the command verdict and domain closure.
const CATALOGUE: &str = include_str!("../catalogue/wifcomp.tsv");

struct CatalogueRow<'a> {
    owner: &'a str,
    id: &'a str,
    prerequisite: &'a str,
    mode: &'a str,
    source: &'a str,
    status: &'a str,
    detail: &'a str,
}

impl<'a> CatalogueRow<'a> {
    fn parse(line: &'a str) -> Option<Self> {
        let mut columns = line.split('\t');
        let row = Self {
            owner: columns.next()?,
            id: columns.next()?,
            prerequisite: columns.next()?,
            mode: columns.next()?,
            source: columns.next()?,
            status: columns.next()?,
            detail: columns.next()?,
        };
        columns.next().is_none().then_some(row)
    }
}

pub(super) fn catalogue_coverage(scope: &Scope, text: &mut String) {
    use std::{collections::BTreeMap, fmt::Write};
    let mut observed = BTreeMap::new();
    for visit in scope.checks.values().flatten() {
        let id = visit.rule.metadata_with_draw(&scope.draw_rules).0;
        let (applicable, unresolved) = observed.entry(id).or_insert((false, None));
        *applicable |= !matches!(visit.outcome, Outcome::NotApplicable(_));
        if let Outcome::Unresolved(reason) = visit.outcome {
            *unresolved = Some(reason);
        }
    }

    let (mut rows, mut visits, mut open, mut excluded) = (0, 0, 0, 0);
    for row in CATALOGUE.lines().skip(1).filter_map(CatalogueRow::parse) {
        rows += 1;
        let sealed_owner = ["copyproof.rs::", "dma_ranges.rs::", "effects.rs::", "effects_dma.rs::", "fmtbuf.rs::"]
            .iter().any(|prefix| row.owner.starts_with(prefix));
        let state = if sealed_owner { None } else { observed.get(row.id) };
        visits += usize::from(state.is_some());
        if row.status == "live-only" && state.is_none_or(|(applicable, _)| !applicable) {
            excluded += 1;
            let _ = writeln!(text, "wifcomp_rule={} coverage=inapplicable reason={:?}", row.id, row.detail);
            continue;
        }
        if row.status == "live-only" {
            open += 1;
            let _ = writeln!(text, "wifcomp_rule={} coverage=open reason=live_only_route_visited", row.id);
            continue;
        }
        if row.status == "residual" {
            open += 1;
            let _ = writeln!(text, "wifcomp_rule={} coverage=open mode={} reason={:?}", row.id, row.mode, row.detail);
            continue;
        }
        if sealed_owner {
            open += 1;
            let _ = writeln!(text, "wifcomp_rule={} coverage=open reason=seal_replay_match_pending", row.id);
            continue;
        }
        let reason = match state {
            Some((_, None)) => continue,
            Some((_, Some(reason))) => *reason,
            None => "check_not_reached",
        };
        open += 1;
        let _ = writeln!(text, "wifcomp_rule={} coverage=open reason={reason}", row.id);
    }
    let _ = writeln!(text, "wifcomp_coverage catalogue={rows} visited={visits} open={open} inapplicable={excluded}");
}

#[derive(Clone, Copy)]
pub(crate) struct StorageReport {
    pub(crate) max_range: u64,
    pub(crate) alignment: u64,
    pub(crate) null_descriptor: bool,
}

impl StorageReport {
    pub(crate) fn observe<const ENABLED: bool>(
        self, trace: &mut Trace<'_, ENABLED>, resource: u64, len: u64, offset: Option<u64>,
    ) {
        if !ENABLED {
            return;
        }
        let (empty, range_applies) = ("empty_storage_binding", "storage_binding_has_bytes");
        trace.indexed(Check::StorageNull, resource, 0, if len == 0 {
            Outcome::Exact(self.null_descriptor)
        } else {
            Outcome::NotApplicable(range_applies)
        }, Some("buffer_null_descriptor_unavailable"));
        trace.indexed(Check::StorageExtent, resource, 0, if len == 0 {
            Outcome::NotApplicable(empty)
        } else {
            Outcome::Exact(len <= self.max_range)
        }, Some("buffer_over_device_range"));
        let window = match offset {
            _ if len == 0 => Outcome::NotApplicable(empty),
            Some(offset) => Outcome::Exact(crate::gpu::native_frame::ranges::storage_window_with(
                offset, len, self.alignment.max(4), self.max_range, (),
            ).is_ok()),
            None => Outcome::Unresolved("storage_buffer_offset_unproved"),
        };
        trace.indexed(Check::StorageWindow, resource, 0, window, Some("buffer_over_device_range"));
    }
}

/// These are necessary device-report predicates. The buffer's memoryTypeBits
/// and the driver's allocation result remain the authority for actual placement.
#[derive(Clone, Copy)]
pub(crate) struct CpDeviceReport {
    pub(crate) transfer: bool,
    pub(crate) heap_fits: bool,
}

impl CpDeviceReport {
    pub(in crate::gpu::native_frame::issue) fn observe(
        self, scope: &mut Scope, at: At, queue_used: bool, allocation: Option<u64>,
    ) {
        if queue_used {
            scope.check(at, Check::CpQueue.rule(), 0, Outcome::Exact(self.transfer), None);
        }
        if let Some(bytes) = allocation {
            scope.check(at, Check::CpHeap.rule(), 0, Outcome::Exact(self.heap_fits), Some(bytes));
        }
    }

    pub(crate) fn from_properties(
        queues: &[ash::vk::QueueFamilyProperties], family: u32,
        memory: &ash::vk::PhysicalDeviceMemoryProperties, bytes: u64,
    ) -> Self {
        use ash::vk::{MemoryPropertyFlags, QueueFlags};
        // VUID-vkCmdCopyBuffer-commandBuffer-cmdpool: the command pool must
        // support "VK_QUEUE_COMPUTE_BIT, VK_QUEUE_GRAPHICS_BIT, or VK_QUEUE_TRANSFER_BIT".
        let transfer = queues.get(family as usize).is_some_and(|queue| queue.queue_count > 0
            && queue.queue_flags.intersects(QueueFlags::COMPUTE | QueueFlags::GRAPHICS | QueueFlags::TRANSFER));
        let heap_fits = memory.memory_types[..memory.memory_type_count as usize].iter().any(|ty|
            ty.property_flags.contains(MemoryPropertyFlags::DEVICE_LOCAL)
                && memory.memory_heaps[..memory.memory_heap_count as usize]
                    .get(ty.heap_index as usize).is_some_and(|heap| bytes <= heap.size));
        Self { transfer, heap_fits }
    }
}

#[cfg(test)]
#[path = "wifcomp_witnesses.rs"]
mod witnesses;

#[cfg(test)]
#[path = "wifcomp_cp_witnesses.rs"]
mod cp_witnesses;

pub(crate) fn live_only_proofs<'a>(rows: &[crate::seal_audit::Row<'a>]) -> Vec<crate::seal_audit::LiveOnlyProof<'a>> {
    use crate::seal_audit::LiveOnlyProof;
    use rdna::seal::registry::SiteOwner;

    // QueueHost has neither a LiveCp recorder nor the live held-copy
    // registration table. These boundaries are reachable in the game.
    rows.iter().filter_map(|row| {
        let (file, function, reason) = match (row.key.owner, row.key.check) {
            ("effects_dma.rs::plan_copy", "cp.dma.stream.plan") =>
                ("effects_dma", "plan_copy", "the live command stream plans increment-controlled copies"),
            ("effects_dma.rs::dma_copy_in_stream", "cp.dma.stream.copy_record") =>
                ("effects_dma", "dma_copy_in_stream", "the live recorder owns the ordered copy commands"),
            ("effects_dma.rs::dma_fill_in_stream", "cp.dma.stream.fill_record") =>
                ("effects_dma", "dma_fill_in_stream", "the live recorder owns the ordered fill command"),
            ("copyfresh.rs::Freshness::reuse", "cp.held_copy.present") =>
                ("copyfresh", "Freshness::reuse", "only the live host looks up a held-copy registration"),
            ("copyfresh.rs::Freshness::reuse", "cp.held_copy.label_gap") =>
                ("copyfresh", "Freshness::reuse", "only the live registration has skipped-label intervals"),
            ("copyfresh.rs::Inner::verdict", "cp.held_copy.sources") =>
                ("copyfresh", "Inner::verdict", "only the live registration tracks the wired event masks"),
            ("copyfresh.rs::Inner::verdict", "cp.held_copy.history") =>
                ("copyfresh", "Inner::verdict", "only the live registration has a live history floor"),
            ("copyfresh.rs::Inner::verdict", "cp.held_copy.changed") =>
                ("copyfresh", "Inner::verdict", "only the live registration tracks later live writes"),
            ("copyfresh.rs::Inner::verdict", "cp.held_copy.protection") =>
                ("copyfresh", "Inner::verdict", "only the live registration holds the live read-only page contract"),
            _ => return None,
        };
        let file = match file {
            "effects_dma" => "crates/runtime/src/gpu/native_frame/effects_dma.rs",
            "copyfresh" => "crates/runtime/src/gpu/native_frame/copyfresh.rs",
            _ => unreachable!(),
        };
        Some(LiveOnlyProof { row: row.key, boundary: SiteOwner { file, function }, reason,
            reference: "issue/sched.rs::QueueHost and effects.rs::Reader::live_recording" })
    }).collect()
}

#[cfg(test)]
pub(crate) fn seal_fixture_batches() -> (Vec<rdna::seal::WitnessBatch>, Vec<rdna::seal::Input>) {
    let (copy, mut expected) = crate::gpu::native_frame::copyproof::copy_witnesses::copy_layout_seal_fixtures();
    let (fill, fill_inputs) = cp_witnesses::fill_operand_seal_fixtures();
    let (ranges, range_inputs) = crate::gpu::native_frame::compute_tests::seam_consumer::
        dispatch_witnesses::vsharp_range_seal_fixtures();
    let (dma, dma_inputs) = crate::gpu::native_frame::effects::dma_source_seal_fixtures();
    expected.extend(fill_inputs);
    expected.extend(range_inputs);
    expected.extend(dma_inputs);
    (vec![copy, fill, ranges, dma], expected)
}

#[cfg(test)]
pub(crate) fn fixcompa_seal_fixtures() -> (Vec<rdna::seal::WitnessBatch>, Vec<rdna::seal::Input>) {
    use crate::gpu::native_frame::{
        copyproof::fixcompa_witnesses,
        effects::{dma_ranges::fixcompa_dma_ranges_witnesses, fixcompa_effects_witnesses},
        fmtbuf::fixcompa_fmtbuf_witnesses,
    };
    let mut batches = Vec::new();
    let mut inputs = Vec::new();
    for (batch, specimens) in [
        fixcompa_witnesses::copy_operands(),
        fixcompa_dma_ranges_witnesses::fixtures(),
        fixcompa_effects_witnesses::fixtures(),
        fixcompa_fmtbuf_witnesses::fixtures(),
    ] {
        batches.push(batch);
        inputs.extend(specimens);
    }
    (batches, inputs)
}

#[cfg(test)]
pub(crate) fn fixcompa_domain_proofs() -> Vec<crate::seal_audit::DomainProof<'static>> {
    use crate::gpu::native_frame::effects;
    let mut proofs = vec![effects::dma_source_encoding_proof()];
    proofs.extend(effects::dma_ranges::fixcompa_dma_ranges_witnesses::domain_proofs());
    proofs
}

#[cfg(test)]
#[test]
fn wifcomp_seal_audit() {
    use crate::seal_audit::{AuditMode, Proofs, catalogues, verify};

    let catalogue = catalogues::Catalogue::in_tree(catalogues::runtime_path(), "wifcomp").unwrap();
    let rows = catalogue.catalogue_rows().unwrap();
    let entries = catalogue.entries().unwrap();
    let live_only = live_only_proofs(&rows);
    use crate::gpu::native_frame::copyproof::fixcompa2_witnesses;
    let mut domains = fixcompa_domain_proofs();
    domains.extend(fixcompa2_witnesses::domain_proofs());
    let (mut batches, mut expected) = seal_fixture_batches();
    let (copy_batch, copy_inputs) = fixcompa2_witnesses::fixtures();
    batches.push(copy_batch);
    expected.extend(copy_inputs);
    let (lane_batches, lane_inputs) = fixcompa_seal_fixtures();
    batches.extend(lane_batches);
    expected.extend(lane_inputs);
    let audit = verify(rows.iter().copied(), &entries, &batches, AuditMode::Unit { expected: &expected },
        &Proofs { domains: &domains, live_only: &live_only, ..Proofs::default() }).unwrap();
    let covered: std::collections::BTreeSet<_> = entries.iter().map(|entry| entry.row)
        .chain(live_only.iter().map(|proof| proof.row)).collect();
    println!("{}", audit.report());
    assert_eq!(audit.gap_rows(), rows.len() - covered.len());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::{compute, regs::{Regs, Space}};

    const AT: At = At { queue: 1, submit: 2, seq: 3, packet: 0x1000 };

    #[test]
    fn direct_missing_start_keeps_an_interior_alignment_failure() {
        let mut regs = Regs::new();
        let start_x = compute::REG_START_X;
        regs.unprove_addr(0xb000 + 4 * start_x);
        let local_x = compute::REG_NUM_THREAD_X;
        for axis in 0..3 {
            regs.set(Space::Sh, local_x + axis, if axis == 0 { 3 } else { 1 });
            if axis != 0 {
                regs.set(Space::Sh, start_x + axis, 0);
            }
        }
        let init = compute::INITIATOR_COMPUTE_SHADER_EN | compute::INITIATOR_USE_THREAD_DIMENSIONS;
        let packet = compute::DispatchPacket { groups: Some([24, 1, 1]), indirect: None, initiator: init, predicated: false };
        let mut shadow = Scope::default();
        let limits = [16; 3];
        compute::what_if_packet(AT, &regs, &Ok(packet), Some(limits), &mut shadow);
        let row = shadow.checks[&AT].iter().find(|c| c.rule == Rule::DirectAlignment && c.part == 0).unwrap();
        assert_eq!(row.outcome, Outcome::WifComp(Domain::StartMultiple(3)));
        for value in [0, 3, 4, 24, 0x5555_5555, 0xAAAA_AAAA, u32::MAX] {
            regs.set(Space::Sh, start_x, value);
            let mut verified = Scope::default();
            compute::what_if_packet(AT, &regs, &Ok(packet), Some(limits), &mut verified);
            let visit = verified.checks[&AT].iter().find(|c| c.rule == Rule::DirectAlignment && c.part == 0).unwrap();
            let real = compute::direct_launch([24, 1, 1], [value, 0, 0], init, [3, 1, 1], limits);
            assert_eq!(visit.outcome, Outcome::Exact(real.is_ok()));
            assert_eq!(real.is_ok(), value % 3 == 0);
        }
    }

    #[test]
    fn direct_domain_does_not_infer_empty_past_the_largest_aligned_start() {
        let max_aligned = u32::MAX - u32::MAX % 65534;
        let before = Domain::DirectEmpty { missing: 1, dim: [max_aligned, 1, 1], can_be_empty: true };
        let after = Domain::DirectEmpty { missing: 1, dim: [max_aligned + 1, 1, 1], can_be_empty: false };
        assert!(before.template("-").contains("outcome=DEPENDS"));
        assert!(after.template("-").contains("outcome=FAILS-FOR-ALL"));
    }

    #[test]
    fn dma_source_variants_keep_the_checks_after_the_first_refusal() {
        dma_source_variants_keep_the_checks_after_the_first_refusal_fixture(|_| {});
    }

    pub(super) fn dma_source_variants_keep_the_checks_after_the_first_refusal_fixture(mut record: impl FnMut(&Scope)) {
        use crate::gpu::native_frame::{effects::{Host, SparseHost, what_if_dma_form}, issue::allwhy::CollectWithWhatIf, reader::Reader};
        use crate::hle::libs::agc_cmd::op;
        use std::sync::Arc;

        let host = Arc::new(SparseHost::new());
        let source = 0x10_0000;
        let target = 0x20_0000;
        let stream = 0x30_0000;
        host.put(source, &[0x7f; 8]);
        for src in 0..4u32 {
            for flags in 0..8u32 {
                let sas = flags & 1 != 0;
                let saic = flags & 2 != 0;
                let daic = flags & 4 != 0;
                let control = src << 29;
                for bytes in 0..=8u32 {
                    host.put(target, &[0x24; 8]);
                    let command = bytes | u32::from(sas) << 26 | u32::from(saic) << 28 | u32::from(daic) << 29;
                    host.put(stream, &[(3 << 30) | (5 << 16) | (op::DMA_DATA << 8), control, source as u32, 0, target as u32, 0, command]);
                    let mut reader = Reader::<CollectWithWhatIf>::with_diagnostics("what-if-dma", 1, true, host.clone(), Default::default());
                    reader.run(stream, 7);
                    let mut scope = Scope::default();
                    what_if_dma_form(&mut scope, AT, control, command);
                    let visits = &scope.checks[&AT];
                    assert_eq!(visits.iter().filter(|visit| visit.part == 0).count(), 5);
                    let check = |rule: Check| visits.iter().find(|visit| visit.rule == rule.rule() && visit.part == 0).unwrap();
                    let dwords = check(Check::DmaDwords);
                    let register = src == 0 && sas;
                    let needs_dword_count = src == 2 || register || ((src == 0 || src == 3) && (saic || daic));
                    let expected = if bytes == 0 {
                        Outcome::NotApplicable("empty_dma")
                    } else if needs_dword_count {
                        Outcome::Exact(bytes % 4 == 0)
                    } else {
                        Outcome::NotApplicable("dma_source_form")
                    };
                    assert_eq!(dwords.outcome, expected);
                    if src == 2 && sas && bytes == 5 {
                        assert_eq!(check(Check::DmaSpace).outcome, Outcome::Exact(false));
                        assert_eq!(dwords.outcome, Outcome::Exact(false));
                        assert_eq!(host.rd32(target), 0x24);
                    }
                    if src == 2 && !sas && bytes == 4 {
                        assert_eq!(dwords.outcome, Outcome::Exact(true));
                        assert_eq!(host.rd32(target), source as u32);
                    }
                    record(&scope);
                }
            }
        }
    }

    #[test]
    fn device_group_limits_follow_fabricated_reports_and_the_real_dispatch_gate() {
        let mut regs = Regs::new();
        for axis in 0..3 {
            regs.set(Space::Sh, compute::REG_START_X + axis, if axis == 0 { 2 } else { 0 });
            regs.set(Space::Sh, compute::REG_NUM_THREAD_X + axis, 1);
        }
        let init = compute::INITIATOR_COMPUTE_SHADER_EN;
        let packet = compute::DispatchPacket { groups: Some([19, 1, 1]), indirect: None, initiator: init, predicated: false };
        for limit in [18, 19, 20] {
            let report = [limit, 1, 1];
            let mut scope = Scope::default();
            compute::what_if_packet(AT, &regs, &Ok(packet.clone()), Some(report), &mut scope);
            let row = scope.checks[&AT].iter().find(|v| v.rule == Rule::DirectBase && v.part == 0).unwrap();
            assert_eq!(row.outcome, Outcome::Exact(limit >= 19));
            assert_eq!(row.outcome, Outcome::Exact(
                compute::direct_launch([19, 1, 1], [2, 0, 0], init, [1; 3], report).is_ok(),
            ));
            let indirect = super::super::indirect_group_outcome(Some(19), (0, 0), false, None, limit);
            assert_eq!(indirect, Outcome::Exact(limit >= 19));
            assert_eq!(super::super::indirect_group_outcome(None, (0, 0), false, None, limit), Outcome::Interval { pass_through: limit });
        }
    }

    #[test]
    fn storage_limits_alignments_and_null_offer_follow_fabricated_reports() {
        storage_limits_alignments_and_null_offer_follow_fabricated_reports_fixture(|_| {});
    }

    pub(super) fn storage_limits_alignments_and_null_offer_follow_fabricated_reports_fixture(mut record: impl FnMut(&Scope)) {
        for (max_range, alignment, null_descriptor) in [(64, 4, false), (63, 4, true), (64, 16, true), (70, 16, false)] {
            let report = StorageReport { max_range, alignment, null_descriptor };
            let mut scope = Scope::default();
            let mut trace = Trace::<true>::new(Some(&mut scope), AT);
            report.observe(&mut trace, 1, 64, Some(6));
            let check = |rule: Check| scope.checks[&AT].iter().find(|v| v.rule == rule.rule()).unwrap().outcome;
            assert_eq!(check(Check::StorageExtent), Outcome::Exact(max_range >= 64));
            let needed = 64 + 6 % alignment;
            assert_eq!(check(Check::StorageWindow), Outcome::Exact(needed <= max_range));
            assert_eq!(check(Check::StorageNull), Outcome::NotApplicable("storage_binding_has_bytes"));
            record(&scope);

            let mut scope = Scope::default();
            report.observe(&mut Trace::<true>::new(Some(&mut scope), AT), 2, 0, None);
            let null = scope.checks[&AT].iter().find(|v| v.rule == Check::StorageNull.rule()).unwrap();
            assert_eq!(null.outcome, Outcome::Exact(null_descriptor));
            record(&scope);
        }
    }

    #[test]
    fn cp_queue_and_heap_each_require_their_reported_support() {
        cp_queue_and_heap_each_require_their_reported_support_fixture(|_| {});
    }

    pub(super) fn cp_queue_and_heap_each_require_their_reported_support_fixture(mut record: impl FnMut(&Scope)) {
        use ash::vk;
        let mut properties = vk::PhysicalDeviceMemoryProperties::default();
        properties.memory_type_count = 1;
        properties.memory_heap_count = 1;
        for size in [4095, 4096, 4097] {
            properties.memory_heaps[0].size = size;
            for device_local in [false, true] {
                properties.memory_types[0].property_flags = if device_local {
                    vk::MemoryPropertyFlags::DEVICE_LOCAL
                } else {
                    vk::MemoryPropertyFlags::HOST_VISIBLE
                };
                for flags in [vk::QueueFlags::empty(), vk::QueueFlags::GRAPHICS, vk::QueueFlags::COMPUTE, vk::QueueFlags::TRANSFER, vk::QueueFlags::SPARSE_BINDING] {
                    for count in [0, 1] {
                        let queues = [vk::QueueFamilyProperties { queue_flags: flags, queue_count: count, ..Default::default() }];
                        let report = CpDeviceReport::from_properties(&queues, 0, &properties, 4096);
                        assert_eq!(report.heap_fits, device_local && size >= 4096);
                        assert_eq!(report.transfer, count != 0 && !flags.is_empty() && flags != vk::QueueFlags::SPARSE_BINDING);
                        assert!(!CpDeviceReport::from_properties(&queues, 1, &properties, 4096).transfer);
                        let mut scope = Scope::default();
                        report.observe(&mut scope, AT, true, Some(4096));
                        record(&scope);
                    }
                }
            }
        }
    }

    #[test]
    fn cp_completion_uses_the_matching_fence_and_leaves_failed_attempts_unresolved() {
        let mut scope = Scope::default();
        let (a, b, c, d) = (AT, At { seq: 4, ..AT }, At { queue: 2, ..AT }, At { seq: 5, ..AT });
        let pending = Outcome::Unresolved("cp_completion_pending");
        scope.cp_completion(a, pending);
        scope.cp_completion(b, pending);
        scope.cp_completion(c, Outcome::NotApplicable("empty_cp_operation"));
        assert_eq!(scope.checks[&a][0].outcome, pending);
        scope.cp_fence(Err("vk_wait_failed"));
        scope.cp_completion(d, pending);
        scope.cp_fence(Ok(()));
        for at in [a, b] {
            assert_eq!(scope.checks[&at][0].outcome, Outcome::Unresolved("vk_wait_failed"));
        }
        assert_eq!(scope.checks[&c][0].outcome, Outcome::NotApplicable("empty_cp_operation"));
        assert_eq!(scope.checks[&d][0].outcome, Outcome::Exact(true));
    }

    #[test]
    fn picture_and_watchdog_receipts_close_only_their_pending_batch() {
        let mut scope = Scope::default();
        let first = AT;
        let second = At { seq: AT.seq + 1, ..AT };
        let pending = Outcome::Unresolved("cp_completion_pending");
        scope.cp_completion(first, pending);
        scope.cp_readback_fence(first, Check::PictureFence, Err("vk_wait_failed"));
        scope.cp_completion(second, pending);
        scope.cp_readback_fence(second, Check::WatchdogFence, Ok(()));
        assert_eq!(scope.checks[&first][0].outcome, Outcome::Unresolved("vk_wait_failed"));
        assert_eq!(scope.checks[&first][1].rule, Check::PictureFence.rule());
        assert_eq!(scope.checks[&second][0].outcome, Outcome::Exact(true));
        assert_eq!(scope.checks[&second][1].rule, Check::WatchdogFence.rule());
    }

    #[test]
    fn wait_timeout_reports_dma_range_coverage_without_proving_completion() {
        wait_timeout_reports_dma_range_coverage_without_proving_completion_fixture(|_| {});
    }

    pub(super) fn wait_timeout_reports_dma_range_coverage_without_proving_completion_fixture(mut record: impl FnMut(&Scope)) {
        use crate::gpu::native_frame::{effects::{LabelBook, SparseHost}, issue::allwhy::CollectWithWhatIf,
            name, reader::{CommandCtx, CommandHook, Reader}};
        use crate::hle::libs::agc_cmd::op;
        use std::sync::{Arc, Mutex};
        use std::time::Duration;

        struct Hook(Arc<Mutex<Scope>>);
        impl CommandHook for Hook {
            fn command(&mut self, _: &CommandCtx) {}
            fn what_if_dma_check(&mut self, at: At, check: Check, part: u8, value: Outcome, operand: Option<u64>) {
                note(&mut self.0.lock().unwrap(), at, check, part, value, operand);
            }
        }
        let addr = 0x20_0000;
        let stream = 0x30_0000;
        for (which, reason, expected) in [
            (0, name::WAIT_WORD_NO_WRITER, Some(Outcome::Exact(false))),
            (1, name::DMA_LABEL_BOOK_NOT_REACHED, Some(Outcome::Exact(true))),
            (2, name::DMA_LABEL_BOOK_NOT_REACHED, Some(Outcome::Unresolved("dma_history_overflowed"))),
            (3, name::WAIT_TIMEOUT, Some(Outcome::NotApplicable("wait_label_has_writer"))),
            (4, name::WAIT_WORD_CPU_REWRITTEN, None),
            (5, "", None),
        ] {
            let host = Arc::new(SparseHost::new());
            host.set_wait_budget(Duration::ZERO);
            host.put(addr, &[u32::from(which == 5), 0]);
            host.put(stream, &[(3 << 30) | (5 << 16) | (op::WAIT_REG_MEM << 8), 0x13, addr as u32, 0, 1, !0, 0]);
            let book = Arc::new(LabelBook::default());
            match which {
                1 => { book.note_block_write(addr + 3, 1); }
                2 => { book.note_block_write(u64::MAX, 4); }
                3 => book.note(addr),
                4 => host.mark_stale(addr),
                _ => {}
            }
            let scope = Arc::new(Mutex::new(Scope::default()));
            let mut reader = Reader::<CollectWithWhatIf>::with_diagnostics("what-if-dma-wait", 1, false, host.clone(), book);
            reader.hook = Some(Box::new(Hook(scope.clone())));
            reader.run(stream, 7);
            if !reason.is_empty() {
                assert_eq!(reader.skips.count(reason), 1, "{which}");
            }
            let scope = scope.lock().unwrap();
            let visits = scope.checks.values().flatten().collect::<Vec<_>>();
            let coverage = visits.iter().find(|visit| visit.rule == Check::DmaRangeCovers.rule()).map(|visit| visit.outcome);
            assert_eq!(coverage, expected, "{which}");
            let cmp = visits.iter().find(|visit| visit.rule == Check::DmaWaitCompare.rule()).unwrap();
            let expected_cmp = if which == 4 { Outcome::Unresolved("wait_current_word_unproved") } else { Outcome::Exact(which == 5) };
            assert_eq!(cmp.outcome, expected_cmp);
            assert_eq!(host.get(addr), u32::from(which == 5));
            record(&scope);
        }
    }

    #[test]
    fn a_nested_conditional_visit_keeps_both_applicability_requirements() {
        let mut scope = Scope::default();
        scope.guarded(AT, "packet_predicate", |scope| {
            scope.guarded(AT, "start_aligned", |scope| {
                scope.check(AT, Rule::DirectBase, 0, Outcome::Exact(false), None);
            });
        });
        assert_eq!(scope.guards.terms(scope.checks[&AT][0].guard).collect::<Vec<_>>(), ["packet_predicate", "start_aligned"]);
    }
}
