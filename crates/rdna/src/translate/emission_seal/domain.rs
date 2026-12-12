//! Classes of the inputs offered to the native guards. The receipt comes
//! from the actual guard with its original return value.
use crate::translate::{Spec, Stage, TestsDeclare};

// RDNA2 ISA §§6.2 and 13: the normalized source selector admitted by
// decoding and operand_form. Selector 239 has a separate POPS decision.
pub(in crate::translate) fn scalar_selector_class(op: u16) -> &'static str {
    match op {
        0..=127 => "scalar-register",
        128..=192 => "unsigned-inline",
        193..=208 => "signed-inline",
        209..=238 | 249..=250 | 254 => "unsupported-selector",
        240..=248 => "floating-inline",
        251..=252 => "mask-zero",
        253 => "scalar-condition",
        255 => "literal",
        256..=511 => "vector-register",
        _ => "unclassified-selector",
    }
}

// gfx103 SPI_PS_INPUT_CNTL.CYL_WRAP and VK_KHR_fragment_shader_barycentric.
pub(in crate::translate) fn wrap_class(spec: &Spec) -> &'static str {
    match (spec.stage, spec.ps_words.cyl_wrap.iter().any(|&mask| mask != 0), spec.barycentric || spec.bary_gs) {
        (Stage::Fragment, true, false) => "wrapped-without-offer",
        (Stage::Fragment, true, true) => "wrapped-with-offer",
        (Stage::Fragment, false, _) => "pixel-without-wrap",
        _ => "non-pixel",
    }
}

// Vulkan Pipeline Layouts and Push Constants. Fixed layout and batch
// command selection are independently supplied to this guard.
pub fn fixed_batch_class(fixed: bool, batched: bool) -> &'static str {
    match (fixed, batched) {
        (false, false) => "push-single",
        (false, true) => "push-batched",
        (true, false) => "fixed-single",
        (true, true) => "fixed-batched",
    }
}

// Vulkan Fragment Operations and SPV_AMD_shader_early_and_late_fragment_tests.
// The native emitter admits one of three declaration modes. Independently,
// a program may write depth/stencil (including a device-dropped export).
pub fn depth_declaration_class(mode: TestsDeclare, exports: bool) -> &'static str {
    match (mode, exports) {
        (TestsDeclare::Nothing, false) => "ordinary-no-export",
        (TestsDeclare::Nothing, true) => "ordinary-export",
        (TestsDeclare::EarlyFragmentTests, false) => "early-no-export",
        (TestsDeclare::EarlyFragmentTests, true) => "early-export",
        (TestsDeclare::EarlyAndLateFragmentTests, false) => "early-late-no-export",
        (TestsDeclare::EarlyAndLateFragmentTests, true) => "early-late-export",
    }
}

// VK_KHR_vulkan_memory_model / SPV_KHR_vulkan_memory_model. The effect
// analysis and the device capability bit are independent operands.
pub fn pops_memory_class(needs_memory: bool, offered: bool) -> &'static str {
    match (needs_memory, offered) {
        (false, false) => "no-ordering-unoffered",
        (false, true) => "no-ordering-offered",
        (true, true) => "ordered-memory-offered",
        (true, false) => "ordered-memory-unoffered",
    }
}


// RDNA2 ISA §3.3 and §13.1.5: SOPP branch targets are instruction PCs
// relative to the next dword, and S_ENDPGM (also the ordered-PS form) ends
// the current program block. decode_program_with_end advances by each
// instruction's positive decoded length, so every legal PC has one index.
//
// Restricted to decoded PCs, both partitions start at the first instruction,
// at an in-program direct branch target, and after any direct branch or end.
// A target into a literal or outside the program is not an instruction in
// either partition. Taking the union of these boundaries works for arbitrary
// branch graphs. Hence "no start between ballot and EXEC copy" implies they
// have the same block index, regardless of reachability or divergence.
// Uniformity::is_uniform reads one bit per block: the earlier successful
// EXEC-copy check proves that bit for both PCs. Trace uses the native
// short-circuit route, so an unproved EXEC copy cannot reach the ballot check.
pub fn append_uniformity_partition_proof() -> bool {
    use crate::uniform;
    let matching = |words: &[u32]| {
        let mut code = Vec::new();
        let mut word = 0;
        while word < words.len() {
            let Ok(inst) = crate::decode(words, word) else { return false };
            word += usize::from(inst.len);
            code.push(inst);
        }
        let starts = super::super::block_starts(&code);
        let cfg = uniform::Cfg::new(&code);
        let classification = uniform::analyze(&code);
        let decoded_starts = code.iter().enumerate()
            .filter(|(_, inst)| starts.contains(&inst.pc))
            .map(|(index, _)| index);
        if !decoded_starts.eq(cfg.starts.iter().copied()) {
            return false;
        }
        for (index, ballot) in code.iter().enumerate() {
            for (exec_index, exec) in code.iter().enumerate().skip(index + 1) {
                // The uniformity implication depends only on the
                // native block guard. An EXEC write between the endpoints
                // can only exclude another case.
                let in_one_block = |from, to| {
                    code[from + 1..=to].iter().all(|inst| !starts.contains(&inst.pc))
                };
                let mut evaluation = crate::seal::Evaluation::<crate::seal::Off>::off();
                if super::append_ballot_block(&mut evaluation, &code, index, &[exec_index], in_one_block, |_| false)
                    && (classification.block_of[&ballot.pc] != classification.block_of[&exec.pc]
                        || classification.is_uniform(ballot.pc) != classification.is_uniform(exec.pc))
                {
                    return false;
                }
            }
        }
        true
    };

    const NOP: u32 = 0xbf80_0000;
    const END: u32 = 0xbf81_0000;
    // SOP1 s_mov_b32 with a literal. A relative branch can land on the
    // second word, which has no decoded PC. Different instruction lengths
    // only change which target category applies.
    const MOV_LITERAL: u32 = 0xbe80_03ff;
    let offsets = [i16::MIN, -4, -3, -2, -1, 0, 1, 2, 3, 4, i16::MAX];
    for op in 0..128u32 {
        let word = NOP | op << 16;
        let Ok(inst) = crate::decode(&[word], 0) else { continue };
        if inst.branch_target().is_none() && !inst.is_endpgm() {
            continue;
        }
        for offset in offsets {
            let transfer = word | u32::from(offset as u16);
            // Exercise both the final-instruction and followed-by-instruction
            // cases. A native program can branch around an earlier end.
            if !matching(&[NOP, MOV_LITERAL, NOP, transfer, MOV_LITERAL, END, NOP, END])
                || !matching(&[NOP, MOV_LITERAL, NOP, transfer])
            {
                return false;
            }
        }
    }
    true
}


#[cfg(test)]
#[test]
fn append_uniformity_partition_matches_the_native_block_guard() {
    assert!(append_uniformity_partition_proof());
}
