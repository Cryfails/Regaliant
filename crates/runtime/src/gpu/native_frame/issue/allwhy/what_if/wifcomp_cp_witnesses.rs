//! Fill operand and CP placement evidence for the shared catalogue audit.

use crate::gpu::native_frame::fillproof::{self, FillShape};

pub(super) fn fill_operand_seal_fixtures() -> (rdna::seal::WitnessBatch, Vec<rdna::seal::Input>) {
    use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, RowKey, Run, WitnessBatch};

    let mut batch = WitnessBatch::default();
    let mut expected = Vec::new();
    let mut input = |owner, check, prerequisite, class, domain, representative| {
        let input = Input {
            row: RowKey { family: "wifcomp", owner, check, part: "0", prerequisite },
            scenario: "fill-operands",
            class,
            occurrence: Occurrence { command: expected.len() as u64 + 1, version: 0, generation: 0 },
            run: Run::Fixture,
            provenance: Provenance::Varied { domain, representative, preserved: "all earlier fill prerequisites" },
            device_offer: 0,
            specialization: "native formatted buffer fill proof",
        };
        expected.push(input.clone());
        input
    };

    for code in 0..128 {
        let class = match rdna::format::gfx10(code) {
            None => "unlisted",
            Some(f) if f.components() != 0 && f.bits[..f.components()].iter().all(|&bits| bits == 32) => "dwords",
            Some(_) => "wrong_width",
        };
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(
            "fillproof.rs::dispatch_fill", "dispatch.proof.fill.format", "known operands of fill shape",
            class, "V# FORMAT[6:0]", "one encoding from the gfx10 format table",
        ));
        assert_eq!(fillproof::fill_format_with(code as u8, &mut evaluation).is_some(), class == "dwords");
    }

    let mut shape = FillShape { vsharp: 0, comps: 4, data: [4; 4], shift: 6, sys: 8 };
    for supplied in 1..=4 {
        shape.comps = supplied;
        for components in 1..=4 {
            for stride in [0, 4 * components - 1, 4 * components, 4 * components + 1, (1 << 14) - 1] {
                let full = stride == 4 * components && u32::from(supplied) >= components;
                let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(
                    "fillproof.rs::dispatch_fill", "dispatch.proof.fill.stride", "known operands of fill shape",
                    if full { "full" } else { "partial" }, "V# STRIDE[13:0], FORMAT and store component counts",
                    "both sides of the component-count product and every typed store width",
                ));
                assert_eq!(fillproof::fill_stride_with(&shape, stride, components, &mut evaluation), full);
            }
        }
    }
    for shift in 0..32 {
        shape.shift = shift;
        // The earlier topology guard leaves powers of two and maps a
        // zero FULL field to one. No other group size reaches this check.
        for power in 0..16 {
            let matching = power == shift;
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(
                "fillproof.rs::dispatch_fill", "dispatch.proof.fill.group_size", "known operands of fill shape",
                if matching { "matching_shift" } else { "different_shift" },
                "NUM_THREAD_X.FULL[15:0] after the topology guard, and the program's five-bit left shift",
                "one legal power of two and one decoded shift",
            ));
            assert_eq!(fillproof::fill_group_size_with(&shape, 1 << power, &mut evaluation), matching);
        }
    }
    for sys in [8, 31, 32, 105] {
        shape.sys = sys;
        for enabled in [false, true] {
            for count in 0u32..32 {
                let matching = enabled && count == u32::from(sys);
                let class = if !enabled { "disabled" } else if matching { "enabled_match" } else { "wrong_sgpr" };
                let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(
                    "fillproof.rs::dispatch_fill", "dispatch.proof.fill.group_id", "known operands of fill shape",
                    class, "TGID_X_EN and USER_SGPR[4:0] with the system SGPR from the program",
                    "one of the 64 launch control encodings",
                ));
                let controls = (u32::from(enabled) << 7) | (count << 1);
                assert_eq!(fillproof::fill_group_id_with(&shape, controls, &mut evaluation), matching);
            }
        }
    }
    for float in [false, true] {
        for word in [0, 1, 0x8000_0000, 0x3f80_0000, 0x7fc0_0000, u32::MAX] {
            let class = if !float { "integer" } else if word == 0 { "positive_zero" } else { "float_other_bits" };
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(
                "fillproof.rs::dispatch_fill", "dispatch.proof.fill.float", "known operands of fill shape",
                class, "decoded 32-bit component kind and the word supplied by a user SGPR",
                "integer words, positive float zero, and the complement of its exact bits",
            ));
            assert_eq!(fillproof::fill_float_word_with(float, word, &mut evaluation), !float || word == 0);
        }
    }
    for byte in 0..=255u8 {
        let repeated = u32::from_le_bytes([byte; 4]);
        for (word, result) in [(repeated, Some(byte)), (repeated ^ (1 << 8), None),
            (repeated ^ (1 << 16), None), (repeated ^ (1 << 24), None)]
        {
            let mut evaluation = Evaluation::<On>::begin(&mut batch, || input(
                "fillproof.rs::uniform_byte", "dispatch.proof.fill_byte",
                "identified clean fill proof or fixed word under fill premises",
                if result.is_some() { "repeated" } else { "mixed" },
                "u32 fill word, partitioned by equality of each upper byte to the low byte",
                "all 256 uniform words and a difference at each upper-byte position",
            ));
            assert_eq!(fillproof::uniform_byte_with(word, &mut evaluation), result);
        }
    }
    (batch, expected)
}

#[test]
fn cp_native_witnesses_cover_catalogue() {
    use crate::gpu::native_frame::issue::sched::fixcompc_fixtures;
    use rdna::seal::Outcome;

    let batches = fixcompc_fixtures::fixcompc_seal_fixtures();
    let branches = batches.iter().flat_map(rdna::seal::WitnessBatch::events)
        .filter(|(_, _, input)| input.row.check == "cp.record.placement")
        .map(|(witness, _, _)| (witness.branch(), witness.outcome()))
        .collect::<std::collections::BTreeSet<_>>();
    for expected in [
        ("wifcomp.fixcompc.cp_placement.saved", Outcome::Pass),
        ("wifcomp.fixcompc.cp_placement.frame_space", Outcome::Pass),
        ("wifcomp.fixcompc.cp_placement.unavailable", Outcome::Fail),
        ("wifcomp.fixcompc.cp_placement.allocation_refused", Outcome::Fail),
    ] {
        assert!(branches.contains(&expected), "{expected:?}");
    }
}
