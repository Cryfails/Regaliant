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
//! A consumed input whose parameter the vertex stage does not export takes the game's DEFAULT_VAL for it, whatever its semantic
//! (the game's own control word carries it, bits 9:8; `linked_inputs`), and so does an input the game's mapping gives no producer.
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

/// Bit 7 of the parameter of an `out_semantics` entry: the vertex stage exports the parameter once for each primitive (a per-primitive attribute the
/// primitive thread of the stage's NGG program exports, SPI_VS_OUT_CONFIG.PRIM_EXPORT_COUNT), not once for each vertex. In the mesh form it is a `PerPrimitiveEXT`
/// output array indexed by the primitive lane (`meshgs::output_primitive`). The entry's other byte is the Location as ever. Every entry of the other form
/// (a plain parameter below 32, `ZERO_PARAM`) is as it was, so the words and the hash of a stage with no such parameter are unchanged.
pub const PRIMITIVE_PARAM: u8 = 0x80;

pub const OVER_LOCATIONS: &str = "semantic_over_locations";
/// A parameter (Location) the pixel stage reads both per vertex and per primitive: a Location of a stage interface is one or the other (Vulkan,
/// interfaces: `PerPrimitiveEXT` must match on both sides of the interface).
pub const PRIMITIVE_MIXED: &str = "ps_input_primitive_mixed";
/// A per-primitive parameter (`PRIMITIVE_PARAM`) exported by a stage that is not the mesh form: no Vulkan form of the vertex stage has a per-primitive output.
pub const PRIMITIVE_PARAM_STAGE: &str = "primitive_param_needs_mesh_form";
pub const ABSENT: &str = "ps_input_semantic_absent";
pub const INPUT_CONTROL: &str = "pixel_input_control";

/// Pair-specialized interface for the declared vertex and fragment stages. The
/// fragment controls have already been resolved from the game's declarations.
/// Unread attributes do not take a location, and a constant never needs an
/// output from the vertex stage. Assign locations by parameter order so aliases
/// share a location and equivalent interfaces produce identical specs.
///
/// A consumed input that reads a parameter the vertex stage does not export (`exported` has no bit for it: the stage's own
/// words do not declare it, or its code never writes it) has no value the game's vertex stage gave. Vulkan leaves such an input
/// poison (interfaces.adoc, Interface Matching), so the pair gives it the one constant the game declared for the input,
/// `absent[i]`: DEFAULT_VAL (0 to 3: 0,0,0,0 / 0,0,0,1 / 1,1,1,0 / 1,1,1,1) of the input's own control word. It becomes the same
/// constant input as one the game's mapping gives no producer (`PsInput::constant`), for every semantic and every parameter, and the
/// pair's spec and key carry it, so two pairs that differ in it are two store entries. Without a declared constant for it
/// (`absent[i]` is `None`) the input is the named refusal `ps_input_semantic_absent`.
pub fn linked_inputs(
    controls: &mut [PsInput], read: Option<&std::collections::BTreeSet<u32>>,
    absent: &[Option<u8>], exported: u32, locations: u32,
) -> Result<Vec<(u8, u8)>, &'static str> {
    if read.is_some_and(|attrs| attrs.last().is_some_and(|&i| i as usize >= controls.len())) {
        return Err(INPUT_CONTROL);
    }
    let consumed = |i: usize| read.is_none_or(|attrs| attrs.contains(&(i as u32)));
    let mut used = 0u32;
    for (i, input) in controls.iter_mut().enumerate().filter(|(i, _)| consumed(*i)) {
        if input.constant().is_none() {
            let Some(bit) = 1u32.checked_shl(u32::from(input.param)) else { return Err(INPUT_CONTROL) };
            if exported & bit == 0 {
                let Some(&Some(default)) = absent.get(i) else { return Err(ABSENT) };
                *input = PsInput { param: 0, flat: input.flat, default: Some(default & 3) };
                continue;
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

/// Whether a draw's SPI_PS_INPUT_CNTL word `live` reads, as a plain parameter (OFFSET 0 to 31), a parameter no word of the vertex
/// stage declares (`declared`: bit `p` for each output word's parameter `p`). The parameter cache holds nothing the game's vertex
/// stage wrote there, so the input is the constant of the game's mapping for an input with no producer (its DEFAULT_VAL), and
/// the control's OFFSET is the one field that differs from that mapping's control (`ps_input_cntl`: OFFSET 0x20).
pub fn reads_undeclared_parameter(live: u32, declared: u32) -> bool {
    let offset = live & 0x3f;
    offset < 32 && declared >> offset & 1 == 0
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

/// The Location the vertex stage writes parameter `param` at once for each primitive (`PRIMITIVE_PARAM`): `None` when the stage's list has no such entry.
pub fn out_primitive_location(list: &[(u8, u8)], param: u32) -> Option<u32> {
    list.iter().find(|&&(p, _)| p & PRIMITIVE_PARAM != 0 && u32::from(p & !PRIMITIVE_PARAM) == param).and_then(|&(_, s)| semantic_location(s))
}

/// Marks the per-primitive part of a pair after `linked_inputs`: each consumed, non-constant input from `tail` on (the inputs past
/// SPI_PS_IN_CONTROL.NUM_INTERP, the per-primitive tail) is a per-primitive attribute (`PsInput::PRIMITIVE`, flat), and the `out` entry at its Location is
/// exported once for each primitive (`PRIMITIVE_PARAM`). A Location the head also reads (per vertex) is the named refusal `PRIMITIVE_MIXED`. `consumed` is the
/// pair's own test of an input the pixel code reads (an input it does not read keeps the word it had and takes no Location). Nothing changes where no input is
/// marked. One walk over the inputs.
pub fn mark_primitive_inputs(out: &mut [(u8, u8)], inputs: &mut [PsInput], tail: usize, consumed: &dyn Fn(usize) -> bool) -> Result<(), &'static str> {
    let (mut vertex, mut primitive) = (0u32, 0u32);
    for (i, input) in inputs.iter().enumerate().filter(|&(i, input)| consumed(i) && input.constant().is_none()) {
        let Some(bit) = 1u32.checked_shl(input.location()) else { return Err(INPUT_CONTROL) };
        if i >= tail { primitive |= bit } else { vertex |= bit }
    }
    if vertex & primitive != 0 {
        return Err(PRIMITIVE_MIXED);
    }
    for (i, input) in inputs.iter_mut().enumerate() {
        if i >= tail && consumed(i) && input.constant().is_none() {
            input.param |= PsInput::PRIMITIVE;
            input.flat = true;
        }
    }
    for entry in out.iter_mut().filter(|entry| entry.0 != ZERO_PARAM && entry.0 & PRIMITIVE_PARAM == 0) {
        if primitive >> entry.1 & 1 != 0 {
            entry.0 |= PRIMITIVE_PARAM;
        }
    }
    Ok(())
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

    /// An input the vertex stage does not export takes the DEFAULT_VAL of its own control word as a constant, for each of the four
    /// field values and for any parameter or semantic (the old padded list was 15 to 21), and an exported one keeps its Location.
    #[test]
    fn an_input_the_vertex_stage_does_not_export_takes_its_own_default_val_as_a_constant() {
        let vectors = [(0u8, [0.0f32, 0.0, 0.0, 0.0]), (1, [0.0, 0.0, 0.0, 1.0]), (2, [1.0, 1.0, 1.0, 0.0]), (3, [1.0, 1.0, 1.0, 1.0])];
        for (default, _) in vectors {
            // Parameters 3 (flat), 9 and 30 are read; only parameter 9 is exported.
            let mut controls = [
                PsInput { param: 3, flat: true, default: None },
                PsInput { param: 9, flat: false, default: None },
                PsInput { param: 30, flat: false, default: None },
            ];
            let absent = [Some(default), Some(0), Some(3 - default)];
            let out = linked_inputs(&mut controls, None, &absent, 1 << 9, SEMANTIC_LOCATIONS).unwrap();
            assert_eq!(out, vec![(9, 0)], "{default}");
            assert_eq!(controls[0], PsInput { param: 0, flat: true, default: Some(default) });
            assert_eq!(controls[0].constant(), Some(default));
            assert_eq!(controls[1], PsInput { param: 0, flat: false, default: None }, "the exported input keeps its Location");
            assert_eq!(controls[2], PsInput { param: 0, flat: false, default: Some(3 - default) });
        }
        // An input with no declared constant is still the named refusal, and a constant input never needs an export.
        let mut controls = [PsInput { param: 4, flat: false, default: None }];
        assert_eq!(linked_inputs(&mut controls, None, &[None], 1 << 9, 1), Err(ABSENT));
        assert_eq!(linked_inputs(&mut controls, None, &[], 1 << 9, 1), Err(ABSENT));
        let mut constant = [PsInput { param: 0, flat: false, default: Some(1) }];
        assert_eq!(linked_inputs(&mut constant, None, &[Some(2)], 0, 1), Ok(Vec::new()));
        assert_eq!(constant[0].constant(), Some(1));
        // An input the code never reads takes no constant and needs no export.
        let mut unread = [PsInput { param: 4, flat: false, default: None }, PsInput { param: 5, flat: false, default: None }];
        let read = [1u32].into_iter().collect();
        assert_eq!(linked_inputs(&mut unread, Some(&read), &[Some(1), Some(1)], 1 << 5, 1), Ok(vec![(5, 0)]));
        assert_eq!(unread[0], PsInput { param: 4, flat: false, default: None });
        // Two pairs that differ only in the declared default are two different pixel interfaces (the store key's words).
        let mut a = [PsInput { param: 4, flat: false, default: None }];
        let mut b = a;
        linked_inputs(&mut a, None, &[Some(0)], 0, 1).unwrap();
        linked_inputs(&mut b, None, &[Some(3)], 0, 1).unwrap();
        assert_ne!(a, b);
    }

    #[test]
    fn a_control_reads_an_undeclared_parameter_only_as_a_plain_parameter_no_vertex_word_declares() {
        assert!(reads_undeclared_parameter(0, 0));
        assert!(reads_undeclared_parameter(0x31f | 0x400, 0b10)); // OFFSET 0x1f
        assert!(!reads_undeclared_parameter(1, 0b10));
        assert!(!reads_undeclared_parameter(0x20, 0), "OFFSET 0x20 is the constant form");
        assert!(!reads_undeclared_parameter(0x21, 0), "the passthrough form is not a plain parameter");
    }
    /// N22-PS4: a per-primitive entry of the list is its own form: `out_location` never finds it as a plain parameter, `out_primitive_location` finds it by the
    /// parameter without the mark, and a plain entry, a zero entry and an entry of another parameter are never found by it.
    #[test]
    fn n22ps4_a_per_primitive_entry_is_found_by_its_own_lookup_only() {
        let list = [(2, 5), (4 | PRIMITIVE_PARAM, 9), (ZERO_PARAM, 17)];
        assert_eq!(out_location(&list, 2), Some(5));
        assert_eq!(out_location(&list, 4), None);
        assert_eq!(out_location(&list, u32::from(4 | PRIMITIVE_PARAM)), None);
        assert_eq!(out_primitive_location(&list, 4), Some(9));
        assert_eq!(out_primitive_location(&list, 2), None);
        assert_eq!(out_primitive_location(&list, u32::from(ZERO_PARAM)), None);
        assert_eq!(out_primitive_location(&[], 4), None);
    }

    /// N22-PS4: the tail inputs a pair reads become per-primitive and flat, their Locations' entries are marked, the head and the constants are untouched; a Location
    /// read per vertex and per primitive is refused by name; an unread tail input is left as it was.
    #[test]
    fn n22ps4_mark_primitive_inputs_marks_the_tail_and_its_locations_only() {
        let mut inputs = [
            PsInput { param: 0, flat: false, default: None },
            PsInput { param: 1, flat: false, default: None },
            PsInput { param: 2, flat: false, default: None },
            PsInput { param: 0, flat: false, default: Some(1) },
        ];
        let mut out = vec![(0, 0), (4, 1), (7, 2)];
        let all = |_: usize| true;
        mark_primitive_inputs(&mut out, &mut inputs, 2, &all).unwrap();
        assert_eq!(out, vec![(0, 0), (4, 1), (7 | PRIMITIVE_PARAM, 2)]);
        assert_eq!(inputs[2], PsInput { param: 2 | PsInput::PRIMITIVE, flat: true, default: None });
        assert!(inputs[2].primitive() && inputs[2].location() == 2);
        assert_eq!((inputs[0], inputs[1]), (PsInput { param: 0, flat: false, default: None }, PsInput { param: 1, flat: false, default: None }));
        assert_eq!(inputs[3], PsInput { param: 0, flat: false, default: Some(1) }, "a constant is never marked");
        // A tail input of a Location the head reads.
        let mut mixed = [PsInput { param: 3, flat: false, default: None }, PsInput { param: 3, flat: false, default: None }];
        let mut out = vec![(5, 3)];
        assert_eq!(mark_primitive_inputs(&mut out, &mut mixed, 1, &all), Err(PRIMITIVE_MIXED));
        // An unread tail input.
        let mut unread = [PsInput { param: 0, flat: false, default: None }, PsInput { param: 9, flat: false, default: None }];
        let mut out = vec![(0, 0)];
        mark_primitive_inputs(&mut out, &mut unread, 1, &|i| i == 0).unwrap();
        assert_eq!((out, unread[1]), (vec![(0, 0)], PsInput { param: 9, flat: false, default: None }));
        // No tail: nothing changes.
        let mut head = [PsInput { param: 0, flat: false, default: None }];
        let mut out = vec![(1, 0)];
        mark_primitive_inputs(&mut out, &mut head, 1, &all).unwrap();
        assert_eq!((out, head[0]), (vec![(1, 0)], PsInput { param: 0, flat: false, default: None }));
    }
}
