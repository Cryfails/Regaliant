use super::*;
use rdna::seal::registry::BranchBinding;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

const CROSSWALK: &str = include_str!("../gpu/native_frame/issue/allwhy/catalogue/wiftrans.seal.tsv");
const OBSERVED: &str = "captured-native-translation";

struct Rows {
    by_branch: BTreeMap<(RowKey<'static>, &'static str), BranchBinding<'static>>,
    checks: BTreeMap<&'static str, RowKey<'static>>,
    wave: BTreeMap<&'static str, RowKey<'static>>,
}

fn rows() -> &'static Rows {
    static ROWS: OnceLock<Rows> = OnceLock::new();
    ROWS.get_or_init(|| {
        let entries: Vec<_> = rdna::seal::registry::parse("wiftrans", CROSSWALK).expect("checked seal registry")
            .into_iter().filter(|entry| matches!(entry.proof,
                "seal_audit::tests::wave_reduction_domains" | "seal_audit::tests::translation_seal_domains"))
            .collect();
        let checks = entries.iter().map(|entry| (entry.row.check, entry.row)).collect();
        let wave = entries.iter().filter(|entry| entry.proof == "seal_audit::tests::wave_reduction_domains")
            .map(|entry| (entry.binding.predicate, entry.row)).collect();
        let by_branch = entries.iter().map(|entry| ((entry.row, entry.binding.branch), entry.binding)).collect();
        Rows { by_branch, checks, wave }
    })
}

#[derive(Default)]
pub(crate) struct Capture {
    id: Option<u64>,
    scopes: Vec<Operands>,
    adopted: Vec<WitnessBatch>,
}

#[derive(Clone, Copy)]
pub(crate) struct Operands {
    capture: u64,
    command: u64,
    sequence: u64,
    offer: u64,
    part: u8,
    path: &'static str,
}

impl Capture {
    pub(crate) fn operands(&mut self, command: u64, part: u8, offer: u64, path: &'static str) -> Operands {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let capture = *self.id.get_or_insert_with(|| NEXT.fetch_add(1, Ordering::Relaxed));
        let sequence = self.scopes.len() as u64;
        let operands = Operands { capture, command, sequence, offer, part, path };
        self.scopes.push(operands);
        operands
    }

    pub(crate) fn adopt(&mut self, batch: WitnessBatch) {
        if batch.events().next().is_some() {
            self.adopted.push(batch);
        }
    }

    pub(crate) fn report(&self, batch: &WitnessBatch, text: &mut String) {
        let Some(capture) = self.id else {
            return;
        };
        let batches = std::iter::once(batch).chain(&self.adopted);
        let found = matches(capture, &self.scopes, batches);
        let _ = writeln!(text, "seal_translation exact_rows={} accepted={} rejected={}",
            found.rows.len(), found.accepted, found.rejected);
        for ((row, branch, outcome), count) in found.branches {
            let _ = writeln!(text, "seal_translation_check={} branch={branch} outcome={outcome:?} occurrences={count}", row.check);
        }
    }
}

impl Operands {
    fn input(self, row: RowKey<'static>, operand: u64) -> Input {
        assert!(operand < 1 << 56, "translation operand exceeds its occurrence field");
        Input {
            row,
            scenario: OBSERVED,
            class: self.path,
            occurrence: Occurrence {
                command: self.command,
                version: self.sequence,
                // Keep the packet's stage and the operand together in the occurrence.
                generation: u64::from(self.part) << 56 | operand,
            },
            run: Run::Replay { capture: self.capture },
            provenance: Provenance::Exact { facts: self.path },
            device_offer: self.offer,
            specialization: self.path,
        }
    }

    pub(crate) fn check(self, check: &'static str, operand: u64) -> Option<Input> {
        rows().checks.get(check).map(|&row| self.input(row, operand))
    }

    pub(crate) fn wave(self, pc: u32) -> Vec<(&'static str, Input)> {
        rows().wave.iter().map(|(&predicate, &row)| (predicate, self.input(row, u64::from(pc)))).collect()
    }
}

struct Matches {
    accepted: usize,
    rejected: usize,
    rows: BTreeSet<RowKey<'static>>,
    branches: BTreeMap<(RowKey<'static>, &'static str, Outcome), usize>,
}

/// Exact captured events retain their native binding and declared outcome.
/// These observations do not discharge counterfactual P/V obligations.
fn matches<'a>(capture: u64, scopes: &[Operands], batches: impl IntoIterator<Item = &'a WitnessBatch>) -> Matches {
    let mut result = Matches { accepted: 0, rejected: 0, rows: BTreeSet::new(), branches: BTreeMap::new() };
    let rows = rows();
    for (witness, sequence, input) in batches.into_iter().flat_map(WitnessBatch::events) {
        if input.scenario != OBSERVED {
            continue;
        }
        let evidence = Evidence { witness, sequence, input };
        let scope = scopes.get(input.occurrence.version as usize);
        let binding = rows.by_branch.get(&(input.row, witness.branch()));
        let matched = scope.zip(binding).is_some_and(|(scope, &binding)| {
            let exact = Entry {
                row: input.row, scenario: OBSERVED, kind: InputKind::Exact, class: scope.path,
                source: scope.path, proof: scope.path, binding,
            };
            let operand = input.occurrence.generation & ((1 << 56) - 1);
            let expected = scope.input(input.row, operand);
            admit(&evidence, &exact, AuditMode::Replay { capture, expected: &[] }, Some(&expected)).is_ok()
        });
        if matched {
            result.accepted += 1;
            result.rows.insert(input.row);
            *result.branches.entry((input.row, witness.branch(), witness.outcome())).or_default() += 1;
        } else {
            result.rejected += 1;
        }
    }
    result
}

pub(crate) fn is_sealed_check(check: &str) -> bool {
    rows().checks.contains_key(check)
}
