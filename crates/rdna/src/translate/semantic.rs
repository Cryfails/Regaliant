//! Link vertex outputs and pixel inputs from the game's stage declarations.
//!
//! A shader object lists, for the vertex stage, one output word for each exported parameter, and for the pixel stage one input
//! word for each interpolant (the game's registration, `agc::input_control`). In both the low byte (bits 7:0) is the
//! semantic; in a vertex output word bits 12:8 are the parameter the stage exports it as (the game copies them into
//! SPI_PS_INPUT_CNTL.OFFSET); in a pixel input word bit 22 is flat and bit 24 custom (the game makes both flat), bits
//! 21:20 are the FP16 halves (not carried) and bits 29:28 are DEFAULT_VAL, the constant the input takes when no vertex output
//! word has its semantic (`agc::ps_input_cntl` puts it in SPI_PS_INPUT_CNTL with OFFSET bit 5). The game's rule is that the
//! first vertex output word with a pixel input's semantic feeds it.
//!
//! Prepared pairs use `linked_inputs` to assign native locations only for consumed parameters and lower declared defaults as constants.
//! The reference interface uses a location by semantic. `L(s) = s` while `s` is below
//! [`SEMANTIC_LOCATIONS`] (a Vulkan stage interface has `maxVertexOutputComponents` and `maxFragmentInputComponents` of
//! components, 4 to a Location, shared with the built-in variables the stage declares; the limit the batched varying already
//! keeps, `BATCH_VARYING`); a pixel input above it is the named refusal `semantic_over_locations`.
//!
//! A pixel input whose semantic the draw's vertex stage does not write takes its DEFAULT_VAL, as the game's own mapping gives
//! it. Vulkan (interfaces.adoc, Interface Matching): "All input variables and blocks must have an interface match in the
//! preceding shader stage, except for built-in variables in fragment shaders", and "The value of an input variable is poison
//! if the preceding stage does not write to a matching output variable". So the pixel stage may not declare an input no
//! output matches, and the vertex stage, which does not know its pixel stage, declares and writes every Location a pixel input
//! can be absent at: those its own words export, and zero (`ZERO_PARAM`) at the others of [`PAD_SEMANTICS`]. The pixel stage reads
//! each input at its Location and picks the input or its DEFAULT_VAL by one bit of a word the draw passes
//! (`PsInput::by_presence`, the pixel stage's presence dword, `presence_info_offset`): bit `i` is set when the vertex stage's
//! words have input `i`'s semantic (`presence`).
//!
//! The reference interface's [`PAD_SEMANTICS`] came from a census: the semantics some pixel stage of the game reads that some vertex stage lacks
//! (whole-game dry run, `A7 WHOLE_AXIS semantic_absent_inputs`: 15 to 21, DEFAULT_VAL 0 in every case, 1480 of 15221 pairs, 38 of
//! 1273 vertex stages). An absent input outside it is the named refusal `ps_input_semantic_absent`, not a draw. Cost: per draw a
//! lookup of the pair's presence word, cached with the pair; on the device up to 7 zero vec4 exports in a vertex stage (an
//! average of 2.3 semantics exported by the game's own vertex stages; padding every semantic Location up to
//! [`SEMANTIC_LOCATIONS`] would be 25 more on average) and in a pixel stage one uniform dword load, one bit test and one select
//! for each interpolation.

use super::{EmissionHook, PsInput};
use super::what_if::emit_checks::NoEmissionVisits;
use crate::seal::{Evaluation, EvaluationPolicy, Input, WitnessBatch};
use super::what_if::NativePredicate;

/// The Locations a semantic can name: the semantics `0..SEMANTIC_LOCATIONS` are their own Locations.
pub const SEMANTIC_LOCATIONS: u32 = 28;

/// The semantics (bit each) a vertex stage writes as zero when its own words do not export them: every one a pixel input of the
/// game is absent at (15 to 21).
pub const PAD_SEMANTICS: u32 = 0b111_1111 << 15;

/// The parameter of an `out_semantics` entry that is not exported: the vertex stage writes zero at the semantic's Location.
pub const ZERO_PARAM: u8 = 32;

pub const OVER_LOCATIONS: &str = "semantic_over_locations";
pub const ABSENT: &str = "ps_input_semantic_absent";
pub const INPUT_CONTROL: &str = "pixel_input_control";

/// Pair-specialized interface for the declared vertex and fragment stages. The
/// fragment controls have already been resolved from the game's declarations.
/// Unread attributes do not take a location, and a constant never needs an
/// output from the vertex stage. Assign locations by parameter order so aliases
/// share a location and equivalent interfaces produce identical specs.
pub fn linked_inputs(
    controls: &mut [PsInput], read: Option<&std::collections::BTreeSet<u32>>,
    exported: u32, locations: u32,
) -> Result<Vec<(u8, u8)>, &'static str> {
    if read.is_some_and(|attrs| attrs.last().is_some_and(|&i| i as usize >= controls.len())) {
        return Err(INPUT_CONTROL);
    }
    let consumed = |i: usize| read.is_none_or(|attrs| attrs.contains(&(i as u32)));
    let mut used = 0u32;
    for (_, input) in controls.iter().enumerate().filter(|(i, _)| consumed(*i)) {
        if input.constant().is_none() {
            let Some(bit) = 1u32.checked_shl(u32::from(input.param)) else { return Err(INPUT_CONTROL) };
            if exported & bit == 0 {
                return Err(ABSENT);
            }
            used |= bit;
        }
    }
    // An empty out_semantics currently means a raw parameter interface. Keep
    // one real export when the pixel stage needs none, so other exports can be
    // omitted without changing that convention.
    if used == 0 && exported != 0 {
        used = 1 << exported.trailing_zeros();
    }
    if used.count_ones() > locations.min(SEMANTIC_LOCATIONS) {
        return Err(OVER_LOCATIONS);
    }
    let mut remap = [0; 32];
    let output = (0..32u8).filter(|&param| used >> param & 1 != 0).enumerate().map(|(location, param)| {
        remap[param as usize] = location as u8;
        (param, location as u8)
    }).collect();
    for (i, input) in controls.iter_mut().enumerate() {
        if consumed(i) && input.constant().is_none() {
            input.param = remap[input.param as usize];
        }
    }
    Ok(output)
}

/// The Location of a semantic, `None` above the limit.
pub fn semantic_location(s: u8) -> Option<u32> {
    location_check(s).passed().then_some(u32::from(s))
}

pub(super) fn location_check(s: u8) -> NativePredicate {
    NativePredicate::evaluated(u32::from(s) < SEMANTIC_LOCATIONS)
}

/// A vertex stage's parameters by semantic: `(parameter, semantic)` of the first output word of each semantic that has a
/// Location (the game's rule takes the first word of a semantic), then `(ZERO_PARAM, semantic)` for each semantic of
/// [`PAD_SEMANTICS`] that no output word has.
pub fn out_semantics(outputs: &[u32]) -> Vec<(u8, u8)> {
    let mut seen = [false; 256];
    let mut out = Vec::new();
    for &w in outputs {
        let s = (w & 0xFF) as u8;
        if !seen[s as usize] {
            seen[s as usize] = true;
            if semantic_location(s).is_some() {
                out.push((((w >> 8) & 0x1F) as u8, s));
            }
        }
    }
    out.extend((0..SEMANTIC_LOCATIONS as u8).filter(|&s| !seen[s as usize] && PAD_SEMANTICS >> s & 1 != 0).map(|s| (ZERO_PARAM, s)));
    out
}

/// The Location the vertex stage writes parameter `param` at: `None` when no semantic of the stage's list is exported as it.
pub fn out_location(list: &[(u8, u8)], param: u32) -> Option<u32> {
    list.iter().find(|&&(p, _)| p != ZERO_PARAM && u32::from(p) == param).and_then(|&(_, s)| semantic_location(s))
}

/// A pixel stage's inputs from its own semantic words: the Location of each (`PsInput::param`), whether it is flat, and
/// DEFAULT_VAL taken when the vertex stage lacks the semantic.
pub fn ps_inputs(inputs: &[u32]) -> Result<Vec<PsInput>, &'static str> {
    ps_inputs_native(inputs, &mut NoEmissionVisits)
}

pub fn ps_inputs_sealed(
    inputs: &[u32], batch: &mut WitnessBatch, input: impl FnMut(&'static str, u64) -> Option<Input>,
) -> Result<Vec<PsInput>, &'static str> {
    ps_inputs_native(inputs, &mut super::emission_seal::input_trace(batch, input))
}

fn ps_inputs_native(inputs: &[u32], emission: &mut impl EmissionHook) -> Result<Vec<PsInput>, &'static str> {
    inputs.iter().map(|&w| {
        emission.evaluate("site.b1c693ad404f.1", u64::from(w), |evaluation| check_control(evaluation, w))?;
        let location = emission.evaluate("site.2c71667dc1a5.1", u64::from(w),
            |evaluation| checked_location(evaluation, (w & 0xff) as u8))?;
        Ok(PsInput::selected(location as u8, (w >> 22) & 1 != 0 || (w >> 24) & 1 != 0, ((w >> 28) & 3) as u8))
    }).collect()
}

#[inline(always)]
fn check_control<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, word: u32) -> Result<(), &'static str> {
    if input_control(word).passed() {
        crate::decide!(P, evaluation, "semantic.control.pass", Ok(()))
    } else {
        crate::decide!(P, evaluation, "semantic.control.fail", Err(INPUT_CONTROL))
    }
}

#[inline(always)]
fn checked_location<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, semantic: u8) -> Result<u32, &'static str> {
    match semantic_location(semantic) {
        Some(location) => crate::decide!(P, evaluation, "semantic.location.pass", Ok(location)),
        None => crate::decide!(P, evaluation, "semantic.location.fail", Err(OVER_LOCATIONS)),
    }
}

/// Every pixel input has a vertex output word of its semantic, or its semantic is one the vertex stage writes as zero.
pub fn check(outputs: &[u32], inputs: &[u32]) -> Result<(), &'static str> {
    check_evaluated(&mut Evaluation::off(), outputs, inputs)
}

pub fn check_evaluated<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, outputs: &[u32], inputs: &[u32],
) -> Result<(), &'static str> {
    let result = check_outputs(evaluation, outputs, inputs);
    crate::consume_decision!(P, evaluation, "semantic.outputs.consume", result)
}

#[inline(always)]
fn check_outputs<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, outputs: &[u32], inputs: &[u32],
) -> Result<(), &'static str> {
    let have = output_semantics(outputs);
    if inputs.iter().all(|&word| input_has_output(&have, word).passed()) {
        crate::decide!(P, evaluation, "semantic.outputs.pass", Ok(()))
    } else {
        crate::decide!(P, evaluation, "semantic.outputs.fail", Err(ABSENT))
    }
}

pub(super) fn input_control(word: u32) -> NativePredicate {
    NativePredicate::evaluated((word >> 20) & 3 == 0)
}

pub(super) fn output_semantics(outputs: &[u32]) -> [bool; 256] {
    let mut have = [false; 256];
    for &w in outputs {
        have[(w & 0xFF) as usize] = true;
    }
    have
}

pub(super) fn input_has_output(have: &[bool; 256], word: u32) -> NativePredicate {
    let s = (word & 0xFF) as usize;
    NativePredicate::with_proof(
        have[s] || (s < 32 && PAD_SEMANTICS >> s & 1 != 0),
        "vertex_output_semantic_list_and_pixel_input_word",
    )
}

/// The presence word of a draw (`presence_info_offset`): bit `i` is set when a vertex output word has the semantic of pixel
/// input `i`. A pixel stage has at most 32 inputs.
pub fn presence(outputs: &[u32], inputs: &[u32]) -> u32 {
    let mut have = [false; 256];
    for &w in outputs {
        have[(w & 0xFF) as usize] = true;
    }
    inputs.iter().take(32).enumerate().fold(0, |m, (i, &w)| m | u32::from(have[(w & 0xFF) as usize]) << i)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_semantic_is_its_own_location_below_the_limit() {
        assert_eq!(semantic_location(0), Some(0));
        assert_eq!(semantic_location(27), Some(27));
        assert_eq!(semantic_location(28), None);
        assert_eq!(semantic_location(200), None);
    }

    #[test]
    fn the_vertex_stage_writes_each_semantic_once_by_its_first_word_and_zero_at_the_padded_locations() {
        // Parameters 0, 1, 2 for semantics 5, 9, 5 (the second 5 is not the one the game feeds), 17 and 90 (over the limit).
        let words = [0x005, 0x109, 0x205, 0x311, 0x45A];
        let list = out_semantics(&words);
        assert_eq!(&list[..3], &[(0, 5), (1, 9), (3, 17)]);
        let zeros: Vec<u8> = list[3..].iter().map(|&(p, s)| { assert_eq!(p, ZERO_PARAM); s }).collect();
        assert_eq!(zeros, (15..22u8).filter(|s| *s != 17).collect::<Vec<_>>());
        assert_eq!(out_location(&list, 1), Some(9));
        assert_eq!(out_location(&list, 2), None);
        // A zero entry is never a parameter.
        assert_eq!(out_location(&list, u32::from(ZERO_PARAM)), None);
    }

    #[test]
    fn a_pixel_input_is_its_semantics_location_flat_by_its_own_bits_and_takes_its_own_default() {
        let flat = 1 << 22;
        let custom = 1 << 24;
        assert_eq!(ps_inputs(&[3, 9 | flat | 2 << 28, 4 | custom]).unwrap(), vec![
            PsInput::selected(3, false, 0),
            PsInput::selected(9, true, 2),
            PsInput::selected(4, true, 0),
        ]);
        assert_eq!(PsInput::selected(9, true, 2).by_presence(), Some(2));
        assert_eq!(PsInput::selected(9, true, 2).constant(), None);
        assert_eq!(PsInput { param: 9, flat: true, default: Some(2) }.constant(), Some(2));
        assert_eq!(PsInput { param: 9, flat: true, default: Some(2) }.by_presence(), None);
        assert_eq!(ps_inputs(&[3 | 1 << 20]), Err(INPUT_CONTROL));
        assert_eq!(ps_inputs(&[40]), Err(OVER_LOCATIONS));
    }

    #[test]
    fn the_presence_word_has_a_bit_for_each_pixel_input_the_vertex_stage_has() {
        assert_eq!(presence(&[0x005, 0x109], &[9, 5]), 0b11);
        assert_eq!(presence(&[0x005], &[9, 5]), 0b10);
        assert_eq!(presence(&[], &[]), 0);
    }

    #[test]
    fn an_absent_input_is_refused_unless_the_vertex_stage_writes_its_semantic_as_zero() {
        assert_eq!(check(&[0x005, 0x109], &[9, 5]), Ok(()));
        assert_eq!(check(&[0x005], &[16, 5]), Ok(()));
        assert_eq!(check(&[0x005], &[9, 5]), Err(ABSENT));
        assert_eq!(check(&[], &[]), Ok(()));
    }
}
