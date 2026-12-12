//! The rectangle-list geometry stage (`rdna::translate::gs::rect_list_gs`) lives in the translator's source, whose hash keys the stored
//! translations, so its test is an integration test (outside `src/`).

use rspirv::spirv;

/// The fourth corner of every output is v1 + v2 - v0 (the parallelogram a rectangle list's hardware completes): per output one add of the
/// second and third vertex and one subtract of the first, the four vertices are emitted in one strip, and a clip distance (two elements)
/// takes the same combination per element.
#[test]
fn rect_fourth_corner_is_v1_plus_v2_minus_v0() {
    let count = |m: &rspirv::dr::Module, op: spirv::Op| m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).filter(|i| i.class.opcode == op).count();
    for (param_mask, clip) in [(0b1011u32, false), (0b0001, false), (0, false), (0b1011, true)] {
        let words = rdna::translate::gs::rect_list_gs(param_mask, param_mask | 0b1_0000, clip);
        let m = rspirv::dr::load_words(&words).expect("parses");
        // Position and each parameter: one FAdd and one FSub of vectors; a clip distance adds one pair for each of its two elements.
        let outputs = 1 + param_mask.count_ones() as usize;
        let elements = if clip { 2 } else { 0 };
        assert_eq!(count(&m, spirv::Op::FAdd), outputs + elements, "mask {param_mask:#b} clip {clip}");
        assert_eq!(count(&m, spirv::Op::FSub), outputs + elements, "mask {param_mask:#b} clip {clip}");
        assert_eq!(count(&m, spirv::Op::EmitVertex), 4);
        assert_eq!(count(&m, spirv::Op::EndPrimitive), 1);
    }
}
