//! Analysis executable for the example predicate. Build with the matching release
//! options twice (baseline adds --cfg=seal_erasure_reference) and export linker maps.
use rdna::seal::{Evaluation, Input, Occurrence, Off, On, Provenance, RowKey, Run, WitnessBatch};

#[unsafe(no_mangle)]
#[inline(never)]
pub fn seal_example_off(value: u32) -> Option<u32> {
    rdna::seal_example::checked_entry(&mut Evaluation::<Off>::off(), value).ok()
}

#[unsafe(no_mangle)]
#[inline(never)]
pub fn seal_example_on(value: u32) -> (Option<u32>, usize) {
    let mut batch = WitnessBatch::default();
    let result = {
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || Input {
            row: RowKey {
                family: "example",
                owner: "seal_example.rs::checked",
                check: "example.checked",
                part: "0",
                prerequisite: "example input supplied",
            },
            scenario: "observed",
            class: if value <= 7 { "small" } else { "large" },
            occurrence: Occurrence {
                command: 0,
                version: 0,
                generation: 0,
            },
            run: Run::Fixture,
            provenance: Provenance::Exact {
                facts: "caller integer",
            },
            device_offer: 0,
            specialization: "example unsigned operand",
        });
        rdna::seal_example::checked_entry(&mut evaluation, value).ok()
    };
    (result, batch.events().count())
}

fn main() {
    for value in [7, 8] {
        let value = std::hint::black_box(value);
        let off = seal_example_off(value);
        let (on, witnesses) = seal_example_on(value);
        assert_eq!(off, on);
        assert_eq!(witnesses, usize::from(!cfg!(seal_erasure_reference)));
    }
    println!("seal example: identical native success/refusal, enabled witnesses as expected");
}
