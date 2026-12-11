//! Replay-only operand provider for consumed memory decisions.

use crate::Inst;
use crate::analysis::Plan;
use crate::seal::{Evaluation, Input, On, WitnessBatch};
use crate::translate::what_if::{Visit, pops_checks::Observer};
use crate::translate::{self, EmissionHook, NumClass, Output, R, SgFrame, Spec};

/// A stage-wide decision, a decoded instruction, or one component of it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoryPoint {
    pub pc: Option<u32>,
    pub component: Option<u8>,
    pub variant: Option<NumClass>,
}

impl From<Option<u32>> for MemoryPoint {
    #[inline]
    fn from(pc: Option<u32>) -> Self {
        Self {
            pc,
            component: None,
            variant: None,
        }
    }
}

struct ObserveMemory<'a, F> {
    batch: &'a mut WitnessBatch,
    input: F,
}

impl<F> EmissionHook for ObserveMemory<'_, F>
where
    F: FnMut(&'static str, MemoryPoint) -> Option<Input>,
{
    type Seal = crate::seal::Off;
    const ACTIVE: bool = false;
    const MEMORY_DECISIONS: bool = true;

    fn visit(&mut self, _: Visit) {}

    fn memory_evaluation(
        &mut self,
        predicate: &'static str,
        point: MemoryPoint,
    ) -> Option<Evaluation<'_, On>> {
        let input = (self.input)(predicate, point)?;
        Some(Evaluation::begin(self.batch, || input))
    }
}

/// Lower with the production emitter and the supplied replay specialization.
/// The provider supplies an input identity before the addressed predicate
/// evaluates. An unknown or inapplicable identity leaves the gate unobserved.
pub fn translate_memory_observed(
    code: &[Inst],
    plan: &Plan,
    spec: &Spec,
    frame: SgFrame,
    subgroup_lanes: u32,
    pops_memory_model: bool,
    batch: &mut WitnessBatch,
    input: impl FnMut(&'static str, MemoryPoint) -> Option<Input>,
) -> R<Output> {
    translate::translate_with_checks::<true, _>(
        code,
        plan,
        spec,
        frame,
        subgroup_lanes,
        true,
        pops_memory_model,
        ObserveMemory { batch, input },
        &mut Observer(|_| {}),
    )
}
