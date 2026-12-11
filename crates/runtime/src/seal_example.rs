// A registered runtime producer for the shared audit control.
#![allow(dead_code)]
use rdna::seal::{Evaluation, EvaluationPolicy};
use rdna::seal_example::TooLarge;

fn other<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: u32,
) -> Result<u32, TooLarge> {
    if value > 7 {
        return rdna::decide!(P, evaluation, "example.other.fail", Err(TooLarge));
    }
    rdna::decide!(P, evaluation, "example.other.pass", Ok(value + 2))
}

pub fn other_entry<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: u32,
) -> Result<u32, TooLarge> {
    let result = other::<P>(evaluation, value);
    rdna::consume_decision!(P, evaluation, "example.other.consume", result)
}
