use super::*;
use rdna::seal::registry::BranchBinding;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

const CROSSWALK: &str = include_str!("../gpu/native_frame/issue/allwhy/catalogue/wiftrans.seal.tsv");
const OBSERVED: &str = "captured-native-translation";

const INPUT_SEALS: &str = "seal_audit::tests::translator_input_seals";

fn input_alias(check: &str) -> Option<&'static str> {
    Some(match check {
        "site.28840bfa027b.1" => "shader.translation.inputs:translation_empty_program",
        "site.934480649bdc.1" => "shader.translation.inputs:translation_gpu_resolved_addresses",
        "site.552e444f6206.1" => "shader.translation.inputs:translation_gpu_resolved_resource",
        "site.dd1d8de148e6.1" => "shader.translation.inputs:pops_wait_sequence_unmatched",
        "site.1433541d80c2.1" => "shader.translation.inputs:pops_memory_visibility_unoffered",
        "site.634f1f72f5be.1" => "shader.translation.inputs:translation_ring_batched",
        "site.23647b584865.1" => "shader.translation.inputs:layout_fixed_unsupported:batched",
        "site.546915d43042.1" => "shader.translation.inputs:cyl_wrap_unoffered",
        "site.97a4e4c01101.1" => "shader.translation.inputs:texel_offset_not_element",
        "site.25ffe33735fe.1" => "shader.translation.inputs:vertex_input_over_limit",
        "site.d554ee53d352.1" => "shader.translation.inputs:buffer_format_lds_tfe_unsupported",
        "site.8ed4ffe3f79b.1" => "shader.translation.inputs:buffer_format_d16_unsupported",
        "site.b96d22d31596.1" => "shader.translation.instruction:translation_flat_scratch_unsupported",
        "site.18f14f4b193c.1" => "shader.translation.instruction:translation_global_lds_unsupported",
        "site.9619b36131ae.1" => "site.c8087e113c04.1",
        _ => return None,
    })
}

/// Bind the legacy name for this same predicate before the native branch runs.
pub(crate) fn related_input(input: &Input) -> Vec<Input> {
    input_alias(input.row.check).and_then(|check| rows().checks.get(check)).map(|&row| {
        let mut alias = input.clone();
        alias.row = row;
        alias
    }).into_iter().collect()
}

struct Rows {
    by_branch: BTreeMap<(RowKey<'static>, &'static str), BranchBinding<'static>>,
    checks: BTreeMap<&'static str, RowKey<'static>>,
    sizing: BTreeMap<&'static str, RowKey<'static>>,
    wave: BTreeMap<&'static str, RowKey<'static>>,
}

fn rows() -> &'static Rows {
    static ROWS: OnceLock<Rows> = OnceLock::new();
    ROWS.get_or_init(|| {
        let entries: Vec<_> = rdna::seal::registry::parse("wiftrans", CROSSWALK).expect("checked seal registry")
            .into_iter().filter(|entry| input_alias(entry.row.check).is_some() || matches!(entry.proof,
                "seal_audit::tests::wave_reduction_domains" | "seal_audit::tests::translation_seal_domains" | INPUT_SEALS))
            .collect();
        let checks = entries.iter().map(|entry| (entry.row.check, entry.row)).collect();
        let wave = entries.iter().filter(|entry| entry.proof == "seal_audit::tests::wave_reduction_domains")
            .map(|entry| (entry.binding.predicate, entry.row)).collect();
        let by_branch = entries.iter().map(|entry| ((entry.row, entry.binding.branch), entry.binding)).collect();
        let sizing = entries.iter().filter(|entry| entry.binding.consumption == "vgpr.sizing.consume")
            .map(|entry| (entry.binding.predicate, entry.row)).collect();
        Rows { by_branch, checks, sizing, wave }
    })
}

/// Inputs from successfully indexed objects, retained only by WhatIf On.
#[derive(Default)]
pub(crate) struct StoreVgprInputs {
    records: std::collections::HashMap<ash::vk::ShaderEXT, Option<StoreVgprRecord>>,
}

pub(crate) struct StoreVgprRecord {
    pub(crate) id: u64,
    pub(crate) words: Box<[u32]>,
}

impl StoreVgprInputs {
    pub(crate) fn insert(&mut self, id: u64, shader: ash::vk::ShaderEXT, words: &[u32]) {
        use std::collections::hash_map::Entry;
        match self.records.entry(shader) {
            Entry::Vacant(slot) => {
                slot.insert(Some(StoreVgprRecord { id, words: words.into() }));
            }
            Entry::Occupied(mut slot) => {
                // Ambiguous identities cannot supply an exact store origin.
                if slot.get().as_ref().is_some_and(|prior| prior.id != id || *prior.words != *words) {
                    slot.insert(None);
                }
            }
        }
    }

    pub(crate) fn get(&self, shader: ash::vk::ShaderEXT) -> Option<&StoreVgprRecord> {
        self.records.get(&shader).and_then(Option::as_ref)
    }
}

#[derive(Default)]
pub(crate) struct Capture {
    id: Option<u64>,
    scopes: Vec<Operands>,
    adopted: Vec<WitnessBatch>,
    sized_records: std::collections::HashSet<u64>,
}

#[derive(Clone, Copy)]
pub(crate) struct Operands {
    capture: u64,
    command: u64,
    sequence: u64,
    offer: u64,
    identity: OperandIdentity,
    path: &'static str,
    translation: Option<super::replay::TranslationUse>,
}

#[derive(Clone, Copy)]
enum OperandIdentity {
    Stage(u8),
    StoreRecord(u64),
}

impl Capture {
    pub(crate) fn operands(&mut self, command: u64, part: u8, offer: u64, path: &'static str) -> Operands {
        self.allocate(command, offer, path, OperandIdentity::Stage(part), None)
    }

    pub(crate) fn lowering_operands(
        &mut self, command: u64, part: u8, offer: u64, path: &'static str,
        program: u64, spec: &rdna::translate::Spec,
    ) -> Operands {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (spec, offer).hash(&mut hasher);
        let translation = super::replay::TranslationUse {
            command: Some(command), stage: spec.stage, program, specialization: hasher.finish(), result: None,
        };
        self.allocate(command, offer, path, OperandIdentity::Stage(part), Some(translation))
    }

    pub(crate) fn store_vgpr_operands(
        &mut self, command: u64, record: u64, offer: impl FnOnce() -> u64,
    ) -> Option<Vec<(&'static str, Input)>> {
        // Report the first adoption of each immutable record in this frame.
        // Later dispatches use its stored sizing value without issuing receipts.
        if !self.sized_records.insert(record) {
            return None;
        }
        let operands = self.allocate(command, offer(), "selected compute store sizing record", OperandIdentity::StoreRecord(record), None);
        Some(rows().sizing.iter().map(|(&predicate, &row)| (predicate, operands.input(row, 0))).collect())
    }

    fn allocate(
        &mut self, command: u64, offer: u64, path: &'static str,
        identity: OperandIdentity, translation: Option<super::replay::TranslationUse>,
    ) -> Operands {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let capture = *self.id.get_or_insert_with(|| NEXT.fetch_add(1, Ordering::Relaxed));
        let sequence = self.scopes.len() as u64;
        let operands = Operands { capture, command, sequence, offer, identity, path, translation };
        self.scopes.push(operands);
        operands
    }

    pub(crate) fn adopt(&mut self, batch: WitnessBatch) {
        if batch.events().next().is_some() {
            self.adopted.push(batch);
        }
    }

    pub(crate) fn adopted_batches(&self) -> impl Iterator<Item = &WitnessBatch> {
        self.adopted.iter()
    }

    pub(crate) fn specialization(&self, input: &Input) -> Option<super::replay::TranslationUse> {
        let capture = self.id?;
        if input.scenario != OBSERVED || input.run != (Run::Replay { capture }) {
            return None;
        }
        let scope = self.scopes.get(usize::try_from(input.occurrence.version).ok()?)?;
        let operand = input.occurrence.generation & ((1 << 56) - 1);
        (scope.input(input.row, operand) == *input).then_some(scope.translation).flatten()
    }

    pub(crate) fn report(&self, batch: &WitnessBatch, text: &mut String) {
        let mut found = Matches::default();
        for batch in std::iter::once(batch).chain(&self.adopted) {
            self.fold_matches(&mut found, batch);
        }
        self.report_matches(&found, text);
    }

    /// The adopted batches, moved out for a per-command fold (fixm4mem3).
    pub(crate) fn take_adopted(&mut self) -> Vec<WitnessBatch> {
        std::mem::take(&mut self.adopted)
    }

    /// Held size of the adopted batches: (events, bytes).
    pub(crate) fn held(&self) -> (usize, usize) {
        self.adopted.iter().map(WitnessBatch::held).fold((0, 0), |(e, b), (e2, b2)| (e + e2, b + b2))
    }

    /// One batch into the running exact-match counts. Events before the capture has an identity have no
    /// operand scope and cannot be observed translation evidence (`specialization` needs the identity too).
    pub(crate) fn fold_matches(&self, found: &mut Matches, batch: &WitnessBatch) {
        if let Some(capture) = self.id {
            matches_into(found, capture, &self.scopes, batch);
        }
    }

    pub(crate) fn report_matches(&self, found: &Matches, text: &mut String) {
        if self.id.is_none() {
            return;
        }
        let _ = writeln!(text, "seal_translation exact_rows={} accepted={} rejected={}",
            found.rows.len(), found.accepted, found.rejected);
        for ((row, branch, outcome), count) in &found.branches {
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
                generation: match self.identity {
                    OperandIdentity::Stage(part) => u64::from(part) << 56 | operand,
                    OperandIdentity::StoreRecord(record) => record,
                },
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

/// Running exact-match counts, bounded by rows and branches.
#[derive(Default)]
pub(crate) struct Matches {
    accepted: usize,
    rejected: usize,
    rows: BTreeSet<RowKey<'static>>,
    branches: BTreeMap<(RowKey<'static>, &'static str, Outcome), usize>,
}

/// Exact captured events retain their native binding and declared outcome.
/// These observations do not discharge counterfactual P/V obligations.
fn matches_into(result: &mut Matches, capture: u64, scopes: &[Operands], batch: &WitnessBatch) {
    let rows = rows();
    for (witness, sequence, input) in batch.events() {
        if input.scenario != OBSERVED {
            continue;
        }
        let evidence = Evidence { witness, sequence, input };
        let scope = scopes.get(input.occurrence.version as usize);
        let binding = rows.by_branch.get(&(input.row, witness.branch()));
        let matched = scope.zip(binding).is_some_and(|(scope, &binding)| {
            if (binding.consumption == "vgpr.sizing.consume") != matches!(scope.identity, OperandIdentity::StoreRecord(_)) {
                return false;
            }
            let exact = Entry {
                row: input.row, scenario: OBSERVED, kind: InputKind::Exact, class: scope.path,
                source: scope.path, proof: scope.path, binding,
            };
            let operand = match scope.identity {
                OperandIdentity::Stage(_) => input.occurrence.generation & ((1 << 56) - 1),
                OperandIdentity::StoreRecord(_) => 0,
            };
            let expected = scope.input(input.row, operand);
            admit(&evidence, &exact, AuditMode::Replay { capture, expected: &[] }, Some(&expected), &[]).is_ok()
        });
        if matched {
            result.accepted += 1;
            result.rows.insert(input.row);
            *result.branches.entry((input.row, witness.branch(), witness.outcome())).or_default() += 1;
        } else {
            result.rejected += 1;
        }
    }
}

pub(crate) fn is_sealed_check(check: &str) -> bool {
    rows().checks.contains_key(check)
}
