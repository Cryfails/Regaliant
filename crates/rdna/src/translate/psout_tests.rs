//! Tests of the pixel stage's output forms (`psout`, `Spec::ps_out`): every value of each form, with the default as the case that must change nothing.

use super::psout::{AaMasks, LineBias, PsOut};
use super::tests::ps_spec;
use super::*;
use std::hash::{Hash, Hasher};

/// The SPIR-V words of a module after the header, as (opcode, operands).
fn instructions(spirv: &[u32]) -> Vec<(u32, Vec<u32>)> {
    let mut out = Vec::new();
    let mut i = 5;
    while i < spirv.len() {
        let (op, n) = (spirv[i] & 0xFFFF, (spirv[i] >> 16) as usize);
        out.push((op, spirv[i + 1..i + n].to_vec()));
        i += n.max(1);
    }
    out
}

/// The built-ins the module declares (OpDecorate ... BuiltIn).
fn builtins(spirv: &[u32]) -> Vec<u32> {
    instructions(spirv).into_iter().filter(|(op, a)| *op == 71 && a[1] == 11).map(|(_, a)| a[2]).collect()
}

fn count(spirv: &[u32], opcode: u32) -> usize {
    instructions(spirv).iter().filter(|(op, _)| *op == opcode).count()
}

fn modes(spirv: &[u32]) -> Vec<u32> {
    instructions(spirv).into_iter().filter(|(op, _)| *op == 16).map(|(_, a)| a[1]).collect()
}

fn hash(s: &Spec) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}

const SAMPLE_MASK: u32 = 20;
const FRAG_DEPTH: u32 = 22;
const DEPTH_REPLACING: u32 = 12;
const EARLY_FRAGMENT_TESTS: u32 = 9;

fn program() -> (Vec<crate::Inst>, crate::analysis::Plan) {
    // The pixel shader of `early_fragment_tests` (an mrt0 export).
    let words = [0xc8160702, 0xc8220700, 0xc82e0701, 0xc85a0802, 0xc8280200, 0xc8290201, 0xc8260c02, 0xc8320c00, 0xf800180f, 0x160b0805, 0xbf810000];
    let code = crate::decode_program(&words).unwrap();
    let plan = crate::analysis::analyze(&code, 0, 0);
    (code, plan)
}

fn spec() -> Spec {
    ps_spec(&[(0, false), (1, true), (1, true), (2, true)])
}

/// The default form is the translation it always was: the same module, words and hash, no built-in the forms add.
#[test]
fn the_default_form_changes_nothing() {
    let (code, plan) = program();
    let base = spec();
    assert!(base.ps_out.is_default());
    let plain = translate(&code, &plan, &base).unwrap();
    assert!(!builtins(&plain.spirv).contains(&SAMPLE_MASK) && !builtins(&plain.spirv).contains(&FRAG_DEPTH));
    assert!(!base.to_words().split_whitespace().any(|w| w.starts_with('q')));
    let mut explicit = base.clone();
    explicit.ps_out = PsOut { aa: None, bias: None };
    assert_eq!(hash(&base), hash(&explicit));
    assert_eq!(translate(&code, &plan, &explicit).unwrap().spirv, plain.spirv);
}

/// Per-pixel AA masks (`AaMasks::out`): the module declares the `SampleMask` output and the quad-position table (integer operations, one select for
/// the row); the words and hash carry every mask; each value of the flags reads back.
#[test]
fn per_pixel_aa_masks_write_the_sample_mask_output() {
    let (code, plan) = program();
    let base = spec();
    let plain = translate(&code, &plan, &base).unwrap();
    let mut seen = vec![(hash(&base), base.to_words())];
    for masks in [[0xFFFFu16, 0x5555, 0xAAAA, 0xFFFF], [1, 2, 4, 8], [0, 0, 0, 1], [0xF, 0xF, 0xF, 0]] {
        let mut s = base.clone();
        s.ps_out = PsOut { aa: Some(AaMasks { masks, out: true, cover: false }), bias: None };
        let t = translate(&code, &plan, &s).unwrap();
        assert!(builtins(&t.spirv).contains(&SAMPLE_MASK), "{masks:?}");
        assert!(count(&t.spirv, 199) > count(&plain.spirv, 199), "the mask is made from the position with bit operations");
        assert!(count(&t.spirv, 169) > count(&plain.spirv, 169), "the table row is a select");
        // The table constants are the masks packed two to a word (X0Y0 low and X1Y0 high; X0Y1 low and X1Y1 high).
        let lo = u32::from(masks[0]) | u32::from(masks[1]) << 16;
        let hi = u32::from(masks[2]) | u32::from(masks[3]) << 16;
        let constants: Vec<u32> = instructions(&t.spirv).into_iter().filter(|(op, _)| *op == 43).map(|(_, a)| a[2]).collect();
        assert!(constants.contains(&lo) && constants.contains(&hi), "{masks:?}");
        let w = s.to_words();
        assert_eq!(Spec::from_words(&w).unwrap(), s, "{w}");
        assert!(seen.iter().all(|(h, ws)| *h != hash(&s) && *ws != w), "{masks:?}");
        seen.push((hash(&s), w));
    }
}

/// COVERAGE_AA_MASK_ENABLE (`AaMasks::cover`): the covered-samples input is ANDed with the mask where the program reads it (a multisampled stage that has
/// SAMPLE_COVERAGE, or the one sample of a single-sampled one); the output is not made unless `out`.
#[test]
fn coverage_is_narrowed_by_the_aa_mask() {
    let (code, plan) = program();
    for (mode, mark) in [(SampleMode::Multi, true), (SampleMode::Single, false)] {
        let mut base = spec();
        base.ps_input_addr = 0x2 | 1 << 14;
        base.sample_mode = mode;
        let plain = translate(&code, &plan, &base).unwrap();
        let mut s = base.clone();
        s.ps_out = PsOut { aa: Some(AaMasks { masks: [3, 3, 3, 3], out: false, cover: true }), bias: None };
        let t = translate(&code, &plan, &s).unwrap();
        assert!(count(&t.spirv, 199) > count(&plain.spirv, 199), "{mode:?}: the input is ANDed");
        // Only the input: the module has a SampleMask built-in when the stage reads coverage multisampled (input), never an output the stage did not write.
        assert_eq!(builtins(&t.spirv).contains(&SAMPLE_MASK), mark, "{mode:?}");
        let both = PsOut { aa: Some(AaMasks { masks: [3, 3, 1, 3], out: true, cover: true }), bias: None };
        s.ps_out = both;
        let t2 = translate(&code, &plan, &s).unwrap();
        assert!(builtins(&t2.spirv).contains(&SAMPLE_MASK));
        assert_eq!(Spec::from_words(&s.to_words()).unwrap(), s);
    }
}

/// The depth offset of a line or point primitive (`LineBias`): `FragDepth` is written (DepthReplacing, no early tests), for each unit (fixed point and
/// float), clamp sign and a zero clamp; a spec that declares early tests with it is refused by name.
#[test]
fn the_line_depth_offset_writes_frag_depth() {
    let (code, plan) = program();
    let base = spec();
    let plain = translate(&code, &plan, &base).unwrap();
    assert!(!modes(&plain.spirv).contains(&DEPTH_REPLACING));
    let mut seen = vec![hash(&base)];
    for float_fmt in [false, true] {
        for clamp in [0f32, 0.25, -0.25] {
            let mut s = base.clone();
            s.ps_out = PsOut { aa: None, bias: Some(LineBias { offset: 2f32.to_bits(), scale: 0.5f32.to_bits(), clamp: clamp.to_bits(), neg: if float_fmt { -23 } else { -24 }, float_fmt }) };
            let t = translate(&code, &plan, &s).unwrap();
            assert!(builtins(&t.spirv).contains(&FRAG_DEPTH));
            assert!(modes(&t.spirv).contains(&DEPTH_REPLACING) && !modes(&t.spirv).contains(&EARLY_FRAGMENT_TESTS));
            // dFdx and dFdy of the depth (OpDPdx 207, OpDPdy 208): the slope.
            assert!(count(&t.spirv, 207) >= 1 && count(&t.spirv, 208) >= 1);
            assert_eq!(Spec::from_words(&s.to_words()).unwrap(), s);
            assert!(!seen.contains(&hash(&s)));
            seen.push(hash(&s));
            // A declared order of the tests is refused with the depth export.
            let mut declared = s.clone();
            declared.tests_declare = TestsDeclare::EarlyFragmentTests;
            assert_eq!(translate(&code, &plan, &declared).err().as_deref(), Some(TESTS_DECLARE_WITH_DEPTH_EXPORT));
        }
    }
    // Both forms together.
    let mut s = base;
    s.ps_out = PsOut { aa: Some(AaMasks { masks: [1, 2, 3, 4], out: true, cover: false }), bias: Some(LineBias { offset: 1f32.to_bits(), scale: 0, clamp: 0, neg: -16, float_fmt: false }) };
    let t = translate(&code, &plan, &s).unwrap();
    assert!(builtins(&t.spirv).contains(&SAMPLE_MASK) && builtins(&t.spirv).contains(&FRAG_DEPTH));
    assert_eq!(Spec::from_words(&s.to_words()).unwrap(), s);
}

/// A malformed form word does not read.
#[test]
fn malformed_form_words_do_not_read() {
    let s = spec();
    let w = s.to_words();
    for bad in ["qa1234.0", "qazzzz0000000000.0", "qa0001000200030004.9", "qb1.2.3.4", "qb1.2.3.4.5.6", "qa0001000200030004.0 qa0001000200030004.0", "qq"] {
        assert!(Spec::from_words(&format!("{w} {bad}")).is_none(), "{bad}");
    }
}
