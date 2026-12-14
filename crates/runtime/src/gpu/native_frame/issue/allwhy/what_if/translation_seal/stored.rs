//! A store receipt is a projection of a consumed native batch. Reading it
//! validates the original record without minting a DecisiveWitness.

use super::*;

pub(crate) const ABSENT: &str = "lowering_receipts_absent";
pub(crate) const INVALID: &str = "lowering_receipts_invalid";
pub(crate) const DIFFERENT: &str = "lowering_receipts_identity_differs";
pub(crate) const SPECIALIZATION_UNPROVED: &str = "lowering_receipt_specialization_unproved";
pub(crate) const LIMIT: usize = 16 * 1024 * 1024;
const MAGIC: u64 = u64::from_le_bytes(*b"A7LOWR01");
const HEADER: usize = 9 * 8;
const EVENT: usize = 24;
const CHECKSUM: usize = 8;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) struct Identity {
    pub id: u64,
    pub program: u64,
    pub stage: translate::Stage,
    pub spec: u64,
    pub module: u64,
    pub offer: u64,
    pub(super) stop: u64,
}

impl Identity {
    pub(crate) fn new(id: u64, program: u64, stage: translate::Stage, spec: &str, module: u64) -> Self {
        Self { id, program, stage, spec: checksum(spec.as_bytes()), module,
            offer: crate::gpu::offer_modes::current().digest_bits(), stop: 0 }
    }

    fn stopping(id: u64, program: u64, stage: translate::Stage, name: &str) -> Self {
        Self { id, program, stage, spec: 0, module: 0,
            offer: crate::gpu::offer_modes::current().digest_bits(), stop: checksum(name.as_bytes()) }
    }
}

#[derive(Debug)]
struct Event {
    entry: &'static registry::Entry<'static>,
    version: u64,
    sequence: u64,
}

pub(super) struct Receipt {
    identity: Identity,
    events: Vec<Event>,
    unregistered: u64,
}

fn checksum(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    })
}

fn stage_number(stage: translate::Stage) -> u64 {
    match stage {
        translate::Stage::Vertex => 0,
        translate::Stage::Fragment => 1,
        translate::Stage::Compute => 2,
        translate::Stage::TessEval => 3,
        stage @ translate::Stage::MeshGs(_) => 3 + u64::from(stage.index()),
    }
}

fn fingerprint(entry: &registry::Entry<'_>) -> u64 {
    let row = entry.row;
    let binding = entry.binding;
    let outcome = match binding.outcome {
        registry::ExpectedOutcome::Pass => "+",
        registry::ExpectedOutcome::Fail => "-",
        registry::ExpectedOutcome::Route(route) => route,
    };
    checksum([
        row.owner, row.check, row.part, row.prerequisite, entry.class,
        binding.predicate, binding.branch, binding.consumption, outcome,
    ].join("\t").as_bytes())
}

fn bindings() -> &'static HashMap<u64, &'static registry::Entry<'static>> {
    static BINDINGS: OnceLock<HashMap<u64, &'static registry::Entry<'static>>> = OnceLock::new();
    BINDINGS.get_or_init(|| {
        let mut bindings = HashMap::new();
        for entry in entries().values().flatten() {
            if owned_entry(entry.row.check).is_none() {
                continue;
            }
            if let Some(previous) = bindings.insert(fingerprint(entry), entry) {
                assert_eq!((previous.row, previous.class, previous.binding),
                    (entry.row, entry.class, entry.binding), "duplicate receipt fingerprint");
            }
        }
        bindings
    })
}

/// The result returned to the store builder is made by this call. The batch
/// is retained only for the returned module or the original lowering error.
pub(crate) fn translate(
    words: &[u32], program: u64, spec: translate::Spec, emitted: &mut Option<Adopted>,
) -> translate::R<crate::gpu::shaders::Translated> {
    let mut made = None;
    let result = crate::gpu::shaders::translate_native_code_unkept_with(words, program, spec, |code, plan, spec| {
        let (pending, result) = capture_lowering(program, code, plan, spec, |decision, offer| {
            let (check, version, class) = operand(decision, code, plan);
            canonical_input(class, check, version, offer, "canonical shader store lowering")
        });
        let identity = result.as_ref().map(|output| module_identity(&output.spirv))
            .unwrap_or_else(|error| checksum(error.as_bytes()));
        made = Some(pending.evidence(identity));
        result
    });
    *emitted = made;
    result
}

pub(crate) fn encode(id: Identity, adopted: &Adopted) -> Result<Vec<u8>, &'static str> {
    if (id.program, id.stage, id.module) != (adopted.program, adopted.stage, adopted.result) {
        return Err(DIFFERENT);
    }
    let mut bytes = Vec::new();
    for value in [MAGIC, id.id, id.program, stage_number(id.stage), id.spec, id.module, id.offer, id.stop, 0] {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let mut unregistered = 0u64;
    for (witness, sequence, input) in adopted.batch.events() {
        let registered = entries().get(input.row.check).into_iter().flatten().find(|entry| {
            crate::seal_audit::admits_captured(witness, input, std::slice::from_ref(*entry))
        });
        if let Some(entry) = registered {
            for value in [fingerprint(entry), input.occurrence.version, sequence] {
                bytes.extend_from_slice(&value.to_le_bytes());
            }
        } else {
            unregistered += 1;
        }
    }
    bytes[HEADER - 8..HEADER].copy_from_slice(&unregistered.to_le_bytes());
    bytes.extend_from_slice(&checksum(&bytes).to_le_bytes());
    if bytes.len() > LIMIT { return Err(INVALID); }
    Ok(bytes)
}

/// A build refusal is keyed by its selected refusal entry and name. It has
/// no admitted SPIR-V object, so the original specialization and output or
/// failure digest are retained for reporting, never matched to a new module.
pub(crate) fn encode_stop(
    key: u64, name: &str, adopted: &Adopted,
) -> Result<Vec<u8>, &'static str> {
    let mut id = Identity::stopping(key, adopted.program, adopted.stage, name);
    id.spec = adopted.specialization;
    id.module = adopted.result;
    encode(id, adopted)
}

/// A stopped graphics pair has no selected spec. Its first slot can carry
/// any pre-raster stage. Read only that discriminator here, then authenticate
/// the entire record against the selected key, program and stop below.
pub(crate) fn pre_raster_stop_stage(bytes: &[u8]) -> Result<translate::Stage, &'static str> {
    use translate::{MeshOut, Stage};
    let value = bytes.get(24..32).ok_or(INVALID)?;
    [Stage::Vertex, Stage::TessEval, Stage::MeshGs(MeshOut::Points),
        Stage::MeshGs(MeshOut::Lines), Stage::MeshGs(MeshOut::Triangles)]
        .into_iter().find(|&s| stage_number(s).to_le_bytes() == value).ok_or(DIFFERENT)
}

pub(crate) fn decode_stop(
    bytes: &[u8], key: u64, program: u64, stage: translate::Stage, name: Option<&'static str>,
) -> Result<Adopted, &'static str> {
    let word = |index: usize| {
        bytes.get(index * 8..(index + 1) * 8)
            .map(|bytes| u64::from_le_bytes(bytes.try_into().unwrap())).ok_or(INVALID)
    };
    let mut id = Identity::stopping(key, program, stage, name.unwrap_or_default());
    id.spec = word(4)?;
    id.module = word(5)?;
    if name.is_none() {
        // A flat or ambiguous lookup can only say that the program is
        // unavailable. The original build's named stop still belongs to
        // the matched artifact/selector and must have a stop envelope.
        id.stop = word(7)?;
        if id.stop == 0 {
            return Err(DIFFERENT);
        }
    }
    let mut adopted = decode(bytes, id)?;
    adopted.refusal = name;
    Ok(adopted)
}

pub(crate) fn decode(bytes: &[u8], id: Identity) -> Result<Adopted, &'static str> {
    if bytes.len() < HEADER + CHECKSUM || bytes.len() > LIMIT || (bytes.len() - HEADER - CHECKSUM) % EVENT != 0 {
        return Err(INVALID);
    }
    let (record, trailer) = bytes.split_at(bytes.len() - CHECKSUM);
    if trailer != checksum(record).to_le_bytes() {
        return Err(INVALID);
    }
    let mut fields = record[..HEADER].chunks_exact(8)
        .map(|word| u64::from_le_bytes(word.try_into().unwrap()));
    if fields.next() != Some(MAGIC) {
        return Err(INVALID);
    }
    if !fields.by_ref().take(7).eq([id.id, id.program, stage_number(id.stage), id.spec, id.module, id.offer, id.stop]) {
        return Err(DIFFERENT);
    }
    let unregistered = fields.next().unwrap();
    let events = record[HEADER..].chunks_exact(EVENT).map(|entry| {
        let mut event = entry.chunks_exact(8).map(|word| u64::from_le_bytes(word.try_into().unwrap()));
        let entry = bindings().get(&event.next().unwrap()).copied().ok_or(INVALID)?;
        let version = event.next().unwrap();
        let sequence = event.next().unwrap();
        Ok(Event { entry, version, sequence })
    }).collect::<Result<Vec<_>, _>>()?;
    Ok(Adopted {
        program: id.program,
        stage: id.stage,
        specialization: id.spec,
        result: id.module,
        refusal: None,
        batch: WitnessBatch::default(),
        stored: Some(Receipt { identity: id, events, unregistered }),
    })
}

impl Receipt {
    pub(super) fn report(&self, at: At, text: &mut String) {
        let id = self.identity;
        let kind = if id.stop == 0 { "E" } else { "stored_refusal" };
        for Event { entry, version, sequence } in &self.events {
            let _ = writeln!(text,
                "sealed_check={} part={} class={} command={} operand_version={version} evaluation={sequence} kind={kind} branch={} outcome={:?} stage={:?} program={:016x} specialization={:016x} result={:016x} origin=store:{:016x}",
                entry.row.check, entry.row.part, entry.class, at.cmd(), entry.binding.branch,
                entry.binding.outcome, id.stage, id.program, id.spec, id.module, id.id);
        }
        if self.unregistered != 0 {
            let _ = writeln!(text, "shader_seal_gap command={} stage={:?} reason=unregistered_operand_or_branch count={}",
                at.cmd(), id.stage, self.unregistered);
        }
    }
}
