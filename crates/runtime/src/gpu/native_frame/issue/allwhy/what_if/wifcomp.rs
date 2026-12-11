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
    WriteAlignment,
    DmaEncoding,
    DmaSpace,
    DmaGds,
    DmaDwords,
    DmaRegIncrement,
    DmaRangeInsert,
    OverwriteEligible,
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
            Self::TableAddress => ("dispatch.resource.table_address", "-", "Native Addr and GuestReader"),
            Self::TableWords => ("dispatch.resource.table_words", "-", "Replay GuestReader ordered version"),
            Self::TableWord => ("dispatch.resource.table_word", "-", "AMD RDNA2 ISA T# table 45"),
            Self::TableSelection => ("dispatch.resource.table_selection", "-", "Vulkan VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT"),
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
            Self::CpPlacement => ("cp.record.placement", "-", "Replay FrameSpace::place_write and cp_target"),
            Self::WriteAlignment => ("cp.write.alignment", "-", "Vulkan VUID-vkCmdUpdateBuffer-dstOffset-00036"),
            Self::DmaEncoding => ("cp.dma.form.encoding", "-", "AMD PAL PM4_ME_DMA_DATA ordinal2 and ordinal7"),
            Self::DmaSpace => ("cp.dma.form.source_space", "-", "AMD PAL PM4_ME_DMA_DATA src_sel/SAS"),
            Self::DmaGds => ("cp.dma.form.gds", "-", "AMD PAL PM4_ME_DMA_DATA src_sel"),
            Self::DmaDwords => ("cp.dma.form.dwords", "-", "AMD PAL PM4_ME_DMA_DATA byte_count/SAIC/DAIC"),
            Self::OverwriteEligible => ("dispatch.overwrite.eligible", "-", "AMD RDNA2 ISA MIMG and translated store/read/atomic flags"),
            Self::OverwriteRects => ("dispatch.overwrite.rectangles", "-", "Native StoreShape::dispatch_rects and requested relative mip"),
            Self::OverwriteArm => ("dispatch.overwrite.arm", "-", "Native ImageStore::refill_overwrite"),
            Self::OverwriteDone => ("dispatch.overwrite.done", "-", "Native ImageStore::refill_overwritten"),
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

/// A replay-only observer. Callers select the path before running a command.
pub(crate) struct Trace<'a, const ENABLED: bool> {
    scope: Option<&'a mut Scope>,
    at: At,
    reached: u8,
}

impl<'a, const ENABLED: bool> Trace<'a, ENABLED> {
    pub(crate) fn new(scope: Option<&'a mut Scope>, at: At) -> Self {
        Self { scope, at, reached: 0 }
    }

    pub(crate) fn scope(&mut self) -> Option<&mut Scope> {
        if ENABLED { self.scope.as_deref_mut() } else { None }
    }

    pub(crate) fn note(&mut self, check: Check, outcome: Outcome) {
        if ENABLED && let Some(scope) = &mut self.scope {
            note(scope, self.at, check, 0, outcome, None);
        }
    }

    pub(crate) fn result<T>(&mut self, check: Check, result: &Result<T, &'static str>) {
        if ENABLED && let Some(scope) = &mut self.scope {
            scope.result(self.at, check.rule(), 0, result.as_ref().map(|_| ()).map_err(|&name| name));
        }
    }

    pub(crate) fn indexed(&mut self, check: Check, index: u64, part: u8, outcome: Outcome, reason: Option<&'static str>) {
        if ENABLED && let Some(scope) = &mut self.scope {
            scope.named(self.at, check.rule(), part, outcome, Some(index), reason);
        }
    }

    pub(crate) fn indexed_result<T>(&mut self, check: Check, index: u64, part: u8, result: &Result<T, &'static str>) {
        self.indexed(check, index, part, Outcome::Exact(result.is_ok()), result.as_ref().err().copied());
    }

    const RECORD_STAGES: [Check; 3] = [Check::RecordCmd, Check::RecordSgpr, Check::RecordLaunch];

    pub(crate) fn record<T>(&mut self, stage: u8, result: &Result<T, &'static str>) {
        self.reached |= 1 << stage;
        self.result(Self::RECORD_STAGES[stage as usize], result);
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
pub(crate) enum Domain {
    /// Alignment of an unknown u32 START with a known nonzero local size.
    StartMultiple(u32),
    /// Which explicit u32 START does not exceed DIM for a known DIM.
    StartAtMost(u32),
    /// The thread DIM is known but local size is an encoded unsigned 16-bit field.
    LocalDivides(u32),
    StartAndLocal,
    DirectEmpty { missing: u8, dim: [u32; 3], can_be_empty: bool },
    EndFits { dim: u32, limit: u32 },
    DwordOffset,
    DwordOffsetAndLength(u64),
    TrapOrZero { trap: u32, field: u32 },
}

impl Domain {
    fn varies(self) -> bool {
        match self {
            Self::StartMultiple(local) => local > 1,
            Self::StartAtMost(dim) => dim != u32::MAX,
            Self::LocalDivides(value) => value != 0,
            Self::StartAndLocal => true,
            Self::DirectEmpty { can_be_empty, .. } => can_be_empty,
            Self::EndFits { dim, limit } => limit != 0 && dim > limit && dim.div_ceil(limit) <= u16::MAX as u32,
            Self::DwordOffset | Self::TrapOrZero { .. } => true,
            Self::DwordOffsetAndLength(len) => len % 4 == 0,
        }
    }

    pub(super) fn category(self, conditional: bool) -> Option<u8> {
        match self {
            Self::DwordOffsetAndLength(len) if len % 4 != 0 => Some(if conditional { 2 } else { 1 }),
            Self::EndFits { dim, limit } if u64::from(dim) > u64::from(limit) * u64::from(u16::MAX) =>
                Some(if conditional { 2 } else { 1 }),
            _ if self.varies() => Some(4),
            _ => None,
        }
    }

    pub(super) fn template(self, reason: &str) -> String {
        let (domain, pass, fail) = match self {
            Self::TrapOrZero { trap, field } => ("COMPUTE_PGM_RSRC2:u32", format!("word&{trap:#x}==0||word&{field:#x}==0"), format!("word&{trap:#x}!=0&&word&{field:#x}!=0")),
            Self::DwordOffset => ("device_offset:u64", "offset%4==0".to_owned(), "offset%4!=0".to_owned()),
            Self::DwordOffsetAndLength(len) => ("device_offset:u64", format!("{len}%4==0&&offset%4==0"), format!("{len}%4!=0||offset%4!=0")),
            Self::StartAndLocal => ("START:u32,FULL:u16", "START%max(FULL,1)==0".to_owned(), "START%max(FULL,1)!=0".to_owned()),
            Self::DirectEmpty { missing, dim, .. } => ("START:u32_per_missing_axis", format!("any_axis_in_mask({missing:#x},START>=DIM{dim:?})"),
                format!("all_axes_in_mask({missing:#x},START<DIM{dim:?})")),
            Self::EndFits { dim, limit } => ("FULL:u16", format!("ceil({dim}/max(FULL,1))<={limit}"), format!("ceil({dim}/max(FULL,1))>{limit}")),
            Self::StartMultiple(local) => ("START:u32", format!("START%{local}==0"), format!("START%{local}!=0")),
            Self::StartAtMost(dim) => ("START:u32", format!("START<={dim}"), format!("START>{dim}")),
            Self::LocalDivides(value) => ("NUM_THREAD_FULL:u16", format!("{value}%max(local,1)==0"), format!("{value}%max(local,1)!=0")),
        };
        let kind = match self {
            Self::DirectEmpty { can_be_empty: false, .. } => "FAILS-FOR-ALL",
            Self::EndFits { dim, limit } if u64::from(dim) > u64::from(limit) * u64::from(u16::MAX) => "FAILS-FOR-ALL",
            Self::DwordOffsetAndLength(len) if len % 4 != 0 => "FAILS-FOR-ALL",
            _ if self.varies() => "DEPENDS",
            _ => "PASSES-FOR-ALL",
        };
        format!("mode=OVER-VALUES outcome={kind} domain={domain} pass_if={pass} fail_if={fail} coverage=exact_partition reason={reason}")
    }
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
                    assert_eq!(visits.len(), 5);
                    let check = |rule: Check| visits.iter().find(|visit| visit.rule == rule.rule()).unwrap();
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
                }
            }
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
        assert_eq!(scope.checks[&AT][0].guard, ["start_aligned", "packet_predicate"]);
    }
}
