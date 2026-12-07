//! The interface between a vertex and a pixel stage by semantic: the game's own data, one Location for each semantic.
//!
//! A shader object lists, for the vertex stage, one output word for each exported parameter, and for the pixel stage one input
//! word for each interpolant (the game's registration, `agc::input_control`). In both the low byte (bits 7:0) is the
//! semantic; in a vertex output word bits 12:8 are the parameter the stage exports it as (the game copies them into
//! SPI_PS_INPUT_CNTL.OFFSET); in a pixel input word bit 22 is flat and bit 24 custom (the game makes both flat), and bits
//! 21:20 are the FP16 halves (not carried). The game's rule is that the first vertex output word with a pixel input's
//! semantic feeds it.
//!
//! The one form: the vertex stage writes each semantic at Location `L(semantic)` and the pixel stage reads it there, so neither
//! depends on the other stage it is paired with, and a pair needs no key of its own. `L(s) = s` while `s` is below
//! [`SEMANTIC_LOCATIONS`] (a Vulkan stage interface has `maxVertexOutputComponents` and `maxFragmentInputComponents` of
//! components, 4 to a Location, shared with the built-in variables the stage declares; the limit the batched varying already
//! keeps, `BATCH_VARYING`); a pixel input above it is the named refusal `semantic_over_locations`. A pixel input whose
//! semantic no vertex output word has is the named refusal `ps_input_semantic_absent` (the console's register default,
//! DEFAULT_VAL, is a value the pair would bake into the pixel stage). Cost: none at run time (the Locations are in the
//! SPIR-V); the draw's check is a set test, once per pair, when the stage or the targets change.

use super::PsInput;

/// The Locations a semantic can name: the semantics `0..SEMANTIC_LOCATIONS` are their own Locations.
pub const SEMANTIC_LOCATIONS: u32 = 28;

pub const OVER_LOCATIONS: &str = "semantic_over_locations";
pub const ABSENT: &str = "ps_input_semantic_absent";
pub const INPUT_CONTROL: &str = "pixel_input_control";

/// The Location of a semantic, `None` above the limit.
pub fn semantic_location(s: u8) -> Option<u32> {
    (u32::from(s) < SEMANTIC_LOCATIONS).then_some(u32::from(s))
}

/// A vertex stage's exported parameters by semantic: `(parameter, semantic)` of the first output word of each semantic that has a
/// Location (the game's rule takes the first word of a semantic).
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
    out
}

/// The Location the vertex stage writes parameter `param` at: `None` when no semantic of the stage's list is exported as it.
pub fn out_location(list: &[(u8, u8)], param: u32) -> Option<u32> {
    list.iter().find(|&&(p, _)| u32::from(p) == param).and_then(|&(_, s)| semantic_location(s))
}

/// A pixel stage's inputs from its own semantic words: the Location of each (`PsInput::param`) and whether it is flat.
pub fn ps_inputs(inputs: &[u32]) -> Result<Vec<PsInput>, &'static str> {
    inputs
        .iter()
        .map(|&w| {
            if (w >> 20) & 3 != 0 {
                return Err(INPUT_CONTROL);
            }
            let location = semantic_location((w & 0xFF) as u8).ok_or(OVER_LOCATIONS)?;
            Ok(PsInput { param: location as u8, flat: (w >> 22) & 1 != 0 || (w >> 24) & 1 != 0, default: None })
        })
        .collect()
}

/// Every pixel input has a vertex output word of its semantic.
pub fn check(outputs: &[u32], inputs: &[u32]) -> Result<(), &'static str> {
    let mut have = [false; 256];
    for &w in outputs {
        have[(w & 0xFF) as usize] = true;
    }
    if inputs.iter().all(|&w| have[(w & 0xFF) as usize]) { Ok(()) } else { Err(ABSENT) }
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
    fn the_vertex_stage_writes_each_semantic_once_by_its_first_word() {
        // Parameters 0, 1, 2 for semantics 5, 9, 5 (the second 5 is not the one the game feeds), and 90 (over the limit).
        let words = [0x005, 0x109, 0x205, 0x35A];
        assert_eq!(out_semantics(&words), vec![(0, 5), (1, 9)]);
        assert_eq!(out_location(&out_semantics(&words), 1), Some(9));
        assert_eq!(out_location(&out_semantics(&words), 2), None);
    }

    #[test]
    fn a_pixel_input_is_its_semantics_location_flat_by_its_own_bits() {
        let flat = 1 << 22;
        let custom = 1 << 24;
        assert_eq!(ps_inputs(&[3, 9 | flat, 4 | custom]).unwrap(), vec![
            PsInput { param: 3, flat: false, default: None },
            PsInput { param: 9, flat: true, default: None },
            PsInput { param: 4, flat: true, default: None },
        ]);
        assert_eq!(ps_inputs(&[3 | 1 << 20]), Err(INPUT_CONTROL));
        assert_eq!(ps_inputs(&[40]), Err(OVER_LOCATIONS));
    }

    #[test]
    fn a_pixel_input_the_vertex_stage_does_not_write_is_refused() {
        assert_eq!(check(&[0x005, 0x109], &[9, 5]), Ok(()));
        assert_eq!(check(&[0x005], &[9, 5]), Err(ABSENT));
        assert_eq!(check(&[], &[]), Ok(()));
    }
}
