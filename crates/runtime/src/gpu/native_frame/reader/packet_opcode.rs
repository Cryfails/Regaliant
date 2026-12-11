//! Results produced by the selected arms of the native type-3 opcode match.
//! The tag is a type parameter. It carries no bytes and the packet handler
//! consumes the original native argument.

use super::{Flow, Space, packet_seal::Decision};
use rdna::seal::{Evaluation, EvaluationPolicy, RowKey};
use std::marker::PhantomData;

const ROW: RowKey<'static> = RowKey {
    family: "wiftrans",
    owner: "crates/runtime/src/gpu/native_frame/reader.rs::packet_body",
    check: "site.70c365d6728e.1",
    part: "0",
    prerequisite: "reached reader or stage decision under the named prerequisites",
};

pub(super) struct Selected<T, Arm>(pub(super) T, PhantomData<Arm>);

pub(super) struct Nop;
impl Decision for Nop {
    type Operand = u64;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.nop",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct SetContextReg;
impl Decision for SetContextReg {
    type Operand = u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.set_context_reg",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct SetContextRegIndex;
impl Decision for SetContextRegIndex {
    type Operand = u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.set_context_reg_index",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct SetShRegisters;
impl Decision for SetShRegisters {
    type Operand = u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.set_sh_registers",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct SetUconfigReg;
impl Decision for SetUconfigReg {
    type Operand = u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.set_uconfig_reg",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct SetUconfigRegIndexReserved;
impl Decision for SetUconfigRegIndexReserved {
    type Operand = u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.set_uconfig_reg_index_reserved",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct SetUconfigRegIndex;
impl Decision for SetUconfigRegIndex {
    type Operand = u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.set_uconfig_reg_index",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct SetConfigReg;
impl Decision for SetConfigReg {
    type Operand = &'static str;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.set_config_reg",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct SetShRegOffset;
impl Decision for SetShRegOffset {
    type Operand = &'static str;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.set_sh_reg_offset",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct LoadContextRegIndex;
impl Decision for LoadContextRegIndex {
    type Operand = Space;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.load_context_reg_index",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct LoadShRegIndex;
impl Decision for LoadShRegIndex {
    type Operand = Space;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.load_sh_reg_index",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct LoadUconfigReg;
impl Decision for LoadUconfigReg {
    type Operand = Space;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.load_uconfig_reg",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct ClearState;
impl Decision for ClearState {
    type Operand = u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.clear_state",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct PfpSyncMe;
impl Decision for PfpSyncMe {
    type Operand = Flow;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.pfp_sync_me",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct ContextControl;
impl Decision for ContextControl {
    type Operand = u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.context_control",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct AcquireMem;
impl Decision for AcquireMem {
    type Operand = u64;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.acquire_mem",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct EventWrite;
impl Decision for EventWrite {
    type Operand = u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.event_write",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct IndexType;
impl Decision for IndexType {
    type Operand = u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.index_type",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct IndexBase;
impl Decision for IndexBase {
    type Operand = u64;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.index_base",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct IndexBufferSize;
impl Decision for IndexBufferSize {
    type Operand = u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.index_buffer_size",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct NumInstances;
impl Decision for NumInstances {
    type Operand = u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.num_instances",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct SetBase;
impl Decision for SetBase {
    type Operand = bool;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.set_base",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct SetPredication;
impl Decision for SetPredication {
    type Operand = u64;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.set_predication",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct Draw;
impl Decision for Draw {
    type Operand = u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.draw",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct Dispatch;
impl Decision for Dispatch {
    type Operand = u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.dispatch",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct WriteData;
impl Decision for WriteData {
    type Operand = u64;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.write_data",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct CopyData<'a>(PhantomData<&'a dyn Fn(u64) -> u32>);
impl<'a> Decision for CopyData<'a> {
    type Operand = &'a dyn Fn(u64) -> u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.copy_data",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct DmaData;
impl Decision for DmaData {
    type Operand = u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.dma_data",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct ReleaseMem<'a>(PhantomData<&'a dyn Fn(u64) -> u32>);
impl<'a> Decision for ReleaseMem<'a> {
    type Operand = &'a dyn Fn(u64) -> u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.release_mem",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct WaitRegMem;
impl Decision for WaitRegMem {
    type Operand = u32;
    type Output = Selected<(u32, bool), Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.wait_reg_mem",
            Selected((operand, false), PhantomData)
        )
    }
}

pub(super) struct WaitRegMem64;
impl Decision for WaitRegMem64 {
    type Operand = u32;
    type Output = Selected<(u32, bool), Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.wait_reg_mem64",
            Selected((operand, true), PhantomData)
        )
    }
}

pub(super) struct CondExec;
impl Decision for CondExec {
    type Operand = u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.cond_exec",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct IndirectBuffer;
impl Decision for IndirectBuffer {
    type Operand = u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.indirect_buffer",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct Rewind;
impl Decision for Rewind {
    type Operand = u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.rewind",
            Selected(operand, PhantomData)
        )
    }
}

pub(super) struct Unmodelled;
impl Decision for Unmodelled {
    type Operand = u32;
    type Output = Selected<Self::Operand, Self>;
    const ROW: RowKey<'static> = ROW;
    const FACTS: &'static str = "native type-3 opcode match and selected handler";

    #[inline(always)]
    fn decide<P: EvaluationPolicy>(
        evaluation: &mut Evaluation<'_, P>,
        operand: Self::Operand,
    ) -> Self::Output {
        rdna::decide!(
            P,
            evaluation,
            "translation.reader.packet.opcode.unmodelled",
            Selected(operand, PhantomData)
        )
    }
}
