//! Input binding for the native draw register check. The visit functions in regvalid
//! remain surveys. Only entries reached by the ordered draw proof get an evaluation.

use super::{DrawProof, Ent, NativeChecks, Proof, RegisterChecks, Regs, Space, delivery, draw, draw_with};
use crate::gpu::native_frame::{
    compute::At,
    issue::allwhy::what_if::{Policy, Scope},
};
use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, RowKey, Run, WitnessBatch};
use std::{collections::HashMap, sync::OnceLock};

const GEOMETRY: &str = "regvalid.rs::observe_entry/visit_geometry_entries";
const RESOLVE: &str = "regvalid.rs::visit_resolve_entries";

const CATALOGUE: &str = include_str!("issue/allwhy/catalogue/wifdraw.tsv");

#[derive(Clone, Copy)]
struct RegisterRow {
    key: RowKey<'static>,
    #[cfg(test)]
    kinds: &'static str,
    #[cfg(test)]
    source: &'static str,
}

fn rows() -> &'static HashMap<(bool, &'static str), RegisterRow> {
    static ROWS: OnceLock<HashMap<(bool, &'static str), RegisterRow>> = OnceLock::new();
    ROWS.get_or_init(|| {
        let mut rows = HashMap::new();
        for line in CATALOGUE.lines().skip(1) {
            let mut columns = line.split('\t');
            let owner = columns.next().unwrap();
            let resolve = match owner {
                GEOMETRY => false,
                RESOLVE => true,
                _ => continue,
            };
            let check = columns.next().unwrap();
            let prerequisite = columns.next().unwrap();
            let _kinds = columns.next().unwrap();
            let _source = columns.next().unwrap();
            let part = columns.next().unwrap();
            assert_eq!(part, if resolve { "1" } else { "0" });
            // A retired row (`catalogue/retired.tsv`) names a register the draw gate no longer asks for: it has no entry to seal.
            if columns.next() == Some("RETIRED") {
                continue;
            }
            let row = RegisterRow {
                key: RowKey { family: "wifdraw", owner, check, part, prerequisite },
                #[cfg(test)]
                kinds: _kinds,
                #[cfg(test)]
                source: _source,
            };
            assert!(rows.insert((resolve, check), row).is_none(), "{line}");
        }
        rows
    })
}

struct RegisterTrace<'a> {
    batch: &'a mut WitnessBatch,
    rows: &'static HashMap<(bool, &'static str), RegisterRow>,
    only: Option<RowKey<'static>>,
    run: Run,
    occurrence: Occurrence,
    scenario: &'static str,
    provenance: Provenance,
}

impl RegisterChecks for RegisterTrace<'_> {
    const PER_ENTRY: bool = true;

    fn required(&mut self, bits: &Proof, space: Space, e: &Ent, resolve: bool) -> Result<(), &'static str> {
        if self.only.is_some_and(|row| row.check != e.name || row.owner != if resolve { RESOLVE } else { GEOMETRY }) {
            return NativeChecks.required(bits, space, e, resolve);
        }
        let row = self.rows[&(resolve, e.name)].key;
        let mut evaluation = Evaluation::<On>::begin(self.batch, || Input {
            row,
            scenario: self.scenario,
            class: "applied",
            occurrence: self.occurrence,
            run: self.run,
            provenance: self.provenance.clone(),
            device_offer: 0, // This CPU proof reads no device offer.
            specialization: "draw register proof",
        });
        delivery::required::<On>(&mut evaluation, bits, space, e)
    }
}

/// Called where draw issue adopts the register proof, after opcode and predication admission.
pub(in crate::gpu::native_frame) fn draw_observed(
    regs: &Regs, opcode: u32, at: At, scope: &mut Scope,
) -> Result<DrawProof, &'static str> {
    let Some((capture, frame)) = scope.seal_replay else {
        return draw(regs, opcode);
    };
    let mut trace = RegisterTrace {
        batch: On::seal_batch(scope),
        rows: rows(),
        only: None,
        run: Run::Replay { capture },
        // One immutable register snapshot at this command in this replay frame.
        occurrence: Occurrence { command: at.cmd(), version: at.submit, generation: frame },
        scenario: "observed",
        provenance: Provenance::Exact { facts: "command register snapshot and native apply conditions" },
    };
    draw_with(regs, opcode, &mut trace)
}

#[cfg(test)]
#[path = "regvalid_seal_tests.rs"]
mod tests;
#[cfg(test)]
pub(crate) use tests::fixtures;
