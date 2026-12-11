//! A registered producer used by the unit audit and the release erasure control.

use crate::seal::{Evaluation, EvaluationPolicy};

#[derive(Debug, Eq, PartialEq)]
pub struct TooLarge;

fn checked<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: u32,
) -> Result<u32, TooLarge> {
    if value > 7 {
        return crate::decide!(P, evaluation, "example.checked.fail", Err(TooLarge));
    }
    crate::decide!(P, evaluation, "example.checked.pass", Ok(value + 1))
}

pub fn checked_entry<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: u32,
) -> Result<u32, TooLarge> {
    let result = checked::<P>(evaluation, value);
    crate::consume_decision!(P, evaluation, "example.checked.consume", result)
}

/// A speculative call uses the same branch, with no adoption at the outer entry.
pub fn candidate<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>,
    value: u32,
) -> Result<u32, TooLarge> {
    checked::<P>(evaluation, value)
}
