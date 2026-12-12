//! Check the catalogue against observations from the owning predicates.
//! Reading a name from the catalogue never registers an observation.

use super::{At, Capture, Outcome, PredicateEdge, PredicateVisit, RangeRule as R, Rule, Scope, Watch};
use crate::gpu::native_frame::{
    bindless, compute, fmtbuf,
    guest::GuestReader,
    images::{self, vkformat},
    issue::{
        arena::RangeSet,
        seam::{Arena, BufRef, ImageUses, hole},
    },
};
use crate::gpu::native_pass::rres_sampler;
use ash::vk;
use rdna::analysis::{Prov, Ptr};
use std::{cell::RefCell, collections::BTreeMap};

#[path = "witness_descriptors.rs"] mod witness_descriptors;

const AT: At = At {
    queue: 3,
    submit: 5,
    packet: 0x100,
    seq: 7,
};
pub(in crate::gpu::native_frame) const WORDS: u64 = 0x8000;

pub(in crate::gpu::native_frame) struct Memory {
    pub words: BTreeMap<u64, u32>,
    pub holes: BTreeMap<u64, &'static str>,
    pub forwarded: BTreeMap<u64, u64>,
    pub resident: bool,
}

impl Memory {
    pub fn new() -> Self {
        Self {
            words: BTreeMap::new(),
            holes: BTreeMap::new(),
            forwarded: BTreeMap::new(),
            resident: true,
        }
    }

    pub fn put(&mut self, base: u64, words: &[u32]) {
        self.words.extend(
            words
                .iter()
                .enumerate()
                .map(|(i, &word)| (base + 4 * i as u64, word)),
        );
    }
}

impl Arena for Memory {
    fn locate(&self, range: compute::GuestRange) -> Result<BufRef, &'static str> {
        self.resident
            .then_some(BufRef {
                buffer: vk::Buffer::null(),
                offset: range.base,
                len: range.len,
            })
            .ok_or(hole::ARENA_GAP)
    }

    fn read(&self, range: compute::GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        for (i, dst) in out.chunks_exact_mut(4).enumerate() {
            let word = self
                .words
                .get(&(range.base + 4 * i as u64))
                .ok_or(hole::ARENA_GAP)?;
            dst.copy_from_slice(&word.to_le_bytes());
        }
        Ok(())
    }

    fn save_hole(&self, range: compute::GuestRange) -> Option<&str> {
        self.holes
            .range(range.base..range.base + range.len)
            .next()
            .map(|(_, &reason)| reason)
    }
    fn save_hole_besides(&self, range: compute::GuestRange, excluded: &str) -> Option<&str> {
        self.holes
            .range(range.base..range.base + range.len)
            .map(|(_, &reason)| reason)
            .find(|&reason| reason != excluded)
    }

    fn cpu_word(&self, submit: u32, addr: u64) -> Option<u32> {
        (submit == 5)
            .then(|| self.words.get(&addr).copied())
            .flatten()
    }

    fn gpu_written(&self, range: compute::GuestRange) -> bool {
        self.forwarded
            .range(range.base..range.base + range.len)
            .next()
            .is_some()
    }

    fn forwarded(&self, range: compute::GuestRange) -> bool {
        (range.base..range.base + range.len).step_by(4).all(|addr| self.forwarded.contains_key(&addr))
    }

    fn forward_source(&self, addr: u64) -> Option<u64> {
        self.forwarded.get(&addr).copied()
    }
}

fn guest_checks(watch: impl Watch) {
    let mut arena = Memory::new();
    let mut stale = RangeSet::default();
    arena.put(WORDS, &[0x1234, 0, 0, 0]);
    arena.put(WORDS + 16, &[42, 77, 49, 1]);
    arena.holes.insert(WORDS + 16, "cpu_rewrote_between_reads");
    arena.holes.insert(WORDS + 20, "fixture_unproved");
    for i in 1..=5 {
        let at = WORDS + 0x100 + 4 * i;
        arena.forwarded.insert(at, at - 4);
    }
    arena.forwarded.insert(WORDS + 0x100, WORDS);
    stale.add(WORDS + 24, WORDS + 28);
    let lax = RefCell::default();
    let guest = GuestReader::<true, _> {
        arena: &arena,
        stale: &stale,
        unrun: None,
        blanket: false,
        log: None,
        sub: Some(5),
        lax: None,
        watch,
    };
    assert_eq!(guest.word(WORDS).unwrap(), 0x1234);
    assert_eq!(guest.word(WORDS + 16).unwrap(), 42);
    assert!(guest.word(WORDS + 20).is_err());
    assert!(guest.word(WORDS + 0x200).is_err());
    assert_eq!(guest.word(WORDS + 0x104).unwrap(), 0x1234);
    assert!(guest.word(WORDS + 0x114).is_err());
    assert!(guest.word(WORDS + 24).is_err());
    let lax_guest = GuestReader {
        lax: Some(&lax),
        ..guest
    };
    assert_eq!(lax_guest.word(WORDS + 20).unwrap(), 77);
    assert!(!lax.borrow().is_empty());
    assert!(guest.ptr_addr(&Ptr::User(0), &[0x100, 0], 0).is_ok());
    assert!(
        guest
            .ptr_addr(&Ptr::User(0), &[0x100, 0x1234_5678], 0)
            .is_err()
    );
    assert!(guest.ptr_addr(&Ptr::User(0), &[0x100], 0).is_err());
    let span = compute::GuestRange {
        base: WORDS,
        len: 32,
    };
    for (offset, valid) in [(0, true), (2, false), (24, true), (28, false)] {
        assert_eq!(guest.pointer_in_binding(span, offset).is_ok(), valid);
    }
    assert!(guest.word_src(WORDS).is_ok());
    assert!(guest.word_src(WORDS + 24).is_ok());
    assert!(
        guest
            .pair_addr(&[Prov::User(0), Prov::User(1)], &[0x100, 0], 0)
            .is_ok()
    );
    assert!(guest.pair_addr(&[Prov::User(0)], &[0x100], 0).is_err());
    assert!(
        guest
            .chain_prov(&Prov::Mem(Ptr::Pc(WORDS), 0), &[], 0)
            .is_ok()
    );
    assert!(
        guest
            .chain_prov(&Prov::Mem(Ptr::Pc(WORDS), 0x400), &[], 0)
            .is_err()
    );
    let words = [Prov::User(0), Prov::User(1), Prov::User(2), Prov::User(3)];
    for (user, valid) in [
        ([0x100, 0, 32, 3 << 28], true),
        ([0xffff_fff0, 0xffff, 32, 3 << 28], false),
        ([0x100, 1 << 31, 32, 3 << 28], false),
    ] {
        assert_eq!(guest.scalar_binding(&words, &user, 0).is_ok(), valid);
    }
    assert!(guest.scalar_binding(&words, &[0], 0).is_err());
}

fn descriptor_checks(watch: impl Watch) {
    for w3 in [0, 1 << 31, 1 << 25, 3 << 28, 127 << 12] {
        fmtbuf::observe_vsharp_fields(Some(w3), watch);
        fmtbuf::observe_vsharp_format(Some(w3), watch);
        fmtbuf::observe_vsharp_oob(Some(13), Some(w3), watch);
    }
    fmtbuf::observe_vsharp_oob(Some(13), None, watch);
    let format = vk::Format::A1B5G5R5_UNORM_PACK16_KHR;
    for features in [
        vk::FormatFeatureFlags::empty(),
        vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::TRANSFER_SRC
            | vk::FormatFeatureFlags::TRANSFER_DST
            | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
    ] {
        vkformat::made_up_device(Some((
            true,
            std::collections::HashMap::from([(format, features)]),
        )));
        for (word, ty, fmt, width, extra, last, mip, storage, both_forms) in [
            (1, 9, 134, 1, 0, 0, 0, false, false),
            (0, 9, 511, 8, 1, 5, 0, false, true),
            (1, 14, 56, 8, 0, 2, 2, true, false),
            (1, 14, 56, 8, 0, 2, 0, false, false),
            (1, 10, 169, 8, 0, 0, 0, false, false),
            (1, 10, 56, 8, 0, 0, 0, false, false),
            (1, 10, 56, 8, 0, 0, 0, false, false),
            (1, 7, 56, 8, 0, 0, 0, false, false),
        ] {
            let w1 = (fmt << 20) | (((width - 1) & 3) << 30);
            let w2 = (width - 1) >> 2;
            let w3 = (ty << 28) | (last << 16) | if ty == 10 && fmt == 56 { 5 << 20 } else { 0 };
            let uses = ImageUses {
                plain_form: true,
                array_form: both_forms,
                ..Default::default()
            };
            images::observe_texture_fields(
                [word, w1, w2, w3, extra, mip << 4, 0, 0].map(Some),
                Some(uses),
                storage,
                watch,
            );
        }
        images::observe_texture_fields([None; 8], None, false, watch);
    }
    vkformat::made_up_device(None);
    for offer in [false, true] {
        let caps = rres_sampler::SamplerCaps {
            mirror_once: offer,
            anisotropy: offer,
            non_seamless: offer,
            max_lod_bias: if offer { 16.0 } else { 0.0 },
            max_anisotropy: if offer { 16.0 } else { 1.0 },
        };
        let uses = rres_sampler::SampleUses {
            perf_mod: Some(2),
            ..Default::default()
        };
        for raw in [
            [3 | (2 << 9), 0, 32 | (2 << 22) | (1 << 26), 0],
            [7 << 9, 4095, (1 << 28) | (2 << 26), 3 << 30],
            [0, 0, 3 << 26, u32::MAX],
        ] {
            rres_sampler::observe_native_fields_with_caps(
                raw.map(Some),
                Some(uses),
                Some(caps),
                watch,
            );
        }
        rres_sampler::observe_native_fields_with_caps([None; 4], None, Some(caps), watch);
    }
}

fn table_checks(watch: impl Watch) {
    for limit in [2, 3] {
        let offer = bindless::TableFacts {
            nonuniform_sampled: limit == 3,
            update_after_bind_sampled: limit == 3,
            max_sampled: limit,
            max_samplers: limit,
        };
        assert_eq!(
            bindless::record_table_gate(3, 3, Some(offer), watch),
            Some(bindless::table_gate_of(&offer, 3, 3))
        );
    }
    for storage in [false, true] {
        let binding = if storage {
            rdna::translate::bindless_storage_binding(
                rdna::translate::BINDLESS_DIM_TEXEL,
                rdna::translate::NumClass::Float,
            )
        } else {
            rdna::translate::bindless_sampled_binding(
                rdna::translate::BINDLESS_DIM_TEXEL,
                rdna::translate::NumClass::Float,
            )
        };
        let placed = Some(BufRef {
            buffer: vk::Buffer::null(),
            offset: 16,
            len: 16,
        });
        for (binding, range) in [(Some(binding), 16), (Some(0), 17), (None, 0)] {
            bindless::observe_texel_registration(binding, storage, range, 0, placed, watch);
        }
    }
}

#[derive(Default)]
struct Edges {
    pass: bool,
    fail: bool,
    conditional: bool,
    partition: bool,
}

#[derive(Default)]
struct Witness {
    predicates: BTreeMap<&'static str, Edges>,
    storage_positive_domain: bool,
    probe: bool,
    residual: bool,
    invalid: bool,
}

fn outcome_edge(outcome: Outcome) -> Option<PredicateEdge> {
    match outcome {
        Outcome::Exact(pass) | Outcome::Assumed { pass, .. }
        | Outcome::Selector { taken: pass, .. } | Outcome::Tainted { pass, .. } => Some(PredicateEdge::of(pass)),
        Outcome::TaintedWord(_) => Some(PredicateEdge::Pass),
        _ => None,
    }
}

impl Witness {
    fn mark(&mut self, evidence: PredicateVisit, outcome: Outcome, conditional: bool) {
        match evidence {
            PredicateVisit::Branch { id, edge } | PredicateVisit::StorageBinding { id, edge }
            if !id.is_empty() && outcome_edge(outcome) == Some(edge) => {
                let reached = self.predicates.entry(id).or_default();
                reached.conditional |= conditional || matches!(outcome, Outcome::Assumed { .. });
                match edge {
                    PredicateEdge::Pass => reached.pass = true,
                    PredicateEdge::Fail => reached.fail = true,
                }
            }
            PredicateVisit::Probe { id, edge } if !id.is_empty() && outcome_edge(outcome) == Some(edge) => {
                self.probe = true;
            }
            PredicateVisit::Partition { id, proof } if !id.is_empty() && !proof.is_empty() => {
                // A covering partition can be uniform. Even an Exact result
                // from the partition never counts as a decisive branch.
                self.predicates.entry(id).or_default().partition |= matches!(outcome,
                    Outcome::Exact(_) | Outcome::Interval { .. } | Outcome::MaskedInterval { .. }
                    | Outcome::UnsignedWindow { .. } | Outcome::U32EdgeWindows { .. }
                    | Outcome::PrefixOrMultiple { .. } | Outcome::Relation { .. } | Outcome::Finite { .. }
                    | Outcome::MaskEqual { .. } | Outcome::ZeroDepends);
                self.invalid |= matches!(outcome, Outcome::Unresolved(_));
            }
            _ => self.invalid = true,
        }
    }
}

fn coverage() -> BTreeMap<&'static str, Witness> {
    let mut scope = Scope::default();
    let capture = Capture::new(AT, &mut scope, 11);
    guest_checks(&capture);
    descriptor_checks(&capture);
    table_checks(&capture);
    super::witness_ranges::run(&capture);
    compute::witness_checks(&capture);
    registered(&scope)
}

fn storage_predicate(rule: Rule) -> Option<&'static str> {
    use crate::gpu::native_frame::ranges::{STORAGE_BIAS, STORAGE_END, STORAGE_LIMIT, STORAGE_POSITIVE, STORAGE_SUM};

    match rule {
        Rule::Range(R::StorageSum) => Some(STORAGE_SUM),
        Rule::Range(R::StorageBias) => Some(STORAGE_BIAS),
        Rule::Range(R::StoragePositive) => Some(STORAGE_POSITIVE),
        Rule::Range(R::StorageLimit) => Some(STORAGE_LIMIT),
        Rule::Range(R::StorageEnd) => Some(STORAGE_END),
        _ => None,
    }
}

fn registered(scope: &Scope) -> BTreeMap<&'static str, Witness> {
    use crate::gpu::native_frame::ranges::{
        BACKING_REACH, GLOBAL_POINTER, STORAGE_POSITIVE, STORAGE_POSITIVE_DOMAIN, TARGET_LINEAR,
    };

    let mut registered = BTreeMap::<_, Witness>::new();
    for check in scope.checks.values().flatten() {
        let id = check.rule.metadata().0;
        let storage = storage_predicate(check.rule);
        if storage.is_some() && matches!(check.predicate, None | Some(PredicateVisit::Branch { .. })) {
            registered.entry(id).or_default().invalid = true;
            continue;
        }
        if let Some(predicate) = check.predicate {
            let witness = registered.entry(id).or_default();
            let required_id = match check.rule {
                Rule::Range(R::GlobalPointer) => Some(GLOBAL_POINTER),
                Rule::Range(R::TargetLinear) => Some(TARGET_LINEAR),
                Rule::Range(R::BackingReach) => Some(BACKING_REACH),
                _ => storage,
            };
            let (id, part) = match predicate {
                PredicateVisit::Branch { id, .. } | PredicateVisit::Probe { id, .. } | PredicateVisit::StorageBinding { id, .. } => (id, 0),
                PredicateVisit::Partition { id, .. } => (id, 1),
            };
            if check.part != part || required_id.is_some_and(|required| required != id)
                || (storage.is_none() && matches!(predicate, PredicateVisit::StorageBinding { .. })) {
                witness.invalid = true;
            } else if !(check.rule == Rule::Range(R::GlobalPointer)
                && matches!(predicate, PredicateVisit::Branch { .. }) && matches!(check.outcome, Outcome::Tainted { .. })) {
                // A stand-in can drive later checks but cannot prove pointer resolution.
                witness.mark(predicate, check.outcome, check.assumption.is_some());
                if check.rule == Rule::Range(R::StoragePositive)
                    && let PredicateVisit::Partition { id: STORAGE_POSITIVE, proof: STORAGE_POSITIVE_DOMAIN } = predicate
                {
                    witness.storage_positive_domain |= check.outcome == (Outcome::Finite { encodings: 1, pass_bits: 1 });
                }
            }
        }
        // Keep the two named driver allocation results in their own sites.
        // A generic unresolved or arbitrary residual cannot close a row.
        if matches!((check.rule, check.part, check.outcome),
            (Rule::Range(R::RegisterAllocation), 1, Outcome::Residual("texel_view_allocation_requires_vkCreateBufferView_and_slot_result"))
            | (Rule::Range(R::ImageSpec), 8, Outcome::Residual("image_view_allocation_requires_vkCreateImageView_result"))) {
            registered.entry(id).or_default().residual = true;
        }
    }
    registered
}

#[derive(Default)]
struct DescriptorWitness {
    pass: bool,
    fail: bool,
    residual: Option<&'static str>,
    exact: bool,
    assumed: bool,
    tainted: bool,
    quantified: bool,
}

impl DescriptorWitness {
    fn mark(&mut self, outcome: Outcome, conditional: bool) {
        self.assumed |= conditional;
        match outcome {
            Outcome::Exact(_) | Outcome::Selector { .. } => self.exact = true,
            Outcome::Assumed { .. } => self.assumed = true,
            Outcome::TaintedWord(_) | Outcome::Tainted { .. } | Outcome::TaintedPredicate { .. } => self.tainted = true,
            Outcome::Interval { .. }
            | Outcome::MaskedInterval { .. }
            | Outcome::UnsignedWindow { .. }
            | Outcome::U32EdgeWindows { .. }
            | Outcome::PrefixOrMultiple { .. }
            | Outcome::Relation { .. }
            | Outcome::DescriptorDomain(_)
            | Outcome::Finite { .. }
            | Outcome::MaskEqual { .. }
            | Outcome::ZeroDepends => self.quantified = true,
            _ => {}
        }
        match outcome {
            Outcome::Assumed { pass: true, .. }
            | Outcome::Exact(true)
            | Outcome::Selector { taken: true, .. }
            | Outcome::TaintedWord(_)
            | Outcome::Tainted { pass: true, .. }
            | Outcome::TaintedPredicate { pass: true, .. } => self.pass = true,
            Outcome::Assumed { pass: false, .. }
            | Outcome::Exact(false)
            | Outcome::Selector { taken: false, .. }
            | Outcome::Tainted { pass: false, .. }
            | Outcome::TaintedPredicate { pass: false, .. } => self.fail = true,
            Outcome::Residual(reason) => self.residual = Some(reason),
            // Symbolic coverage and absent/N/A evidence alone are not
            // fixtures for either deterministic outcome.
            _ => {}
        }
    }
}

const CATALOGUE: &str = include_str!("../../catalogue/wifrange.tsv");

fn missing_descriptor(catalogue: &str, registered: &BTreeMap<&str, DescriptorWitness>) -> Vec<String> {
    let mut missing = Vec::new();
    for (line, row) in catalogue.lines().enumerate().skip(1) {
        let fields: Vec<_> = row.split('\t').collect();
        let [owner, id, _, mode, source] = fields.as_slice() else {
            missing.push(format!("{} malformed catalogue row", line + 1));
            continue;
        };
        if !matches!(*mode, "P" | "T" | "V" | "G" | "E") || source.is_empty() {
            missing.push(format!("{} {id} {owner}: evaluation mode/source", line + 1));
        }
        let unavailable = DescriptorWitness::default();
        let witness = registered.get(id).unwrap_or(&unavailable);
        // A residual names an input no replay producer gave the check. A
        // missing fixture for a decidable branch never counts as a residual.
        if matches!((*id, witness.residual),
            ("binding.register.allocation", Some("hypothetical_texel_registration_has_no_vkCreateBufferView_status_or_bindless_slot_assignment"))
            if witness.assumed && witness.pass && witness.fail)
            || matches!((*id, witness.residual),
                ("table.select.null_selected", Some("successful_invocation_table_slot_from_translated_shader_is_not_read_back"))
                if witness.exact && witness.fail)
        {
            continue;
        }
        let evaluated = match *mode {
            "E" | "G" => witness.exact,
            "P" => witness.assumed,
            "T" => witness.tainted || witness.quantified,
            "V" => witness.quantified,
            _ => false,
        };
        if !(evaluated && witness.pass && witness.fail) {
            let proof = if evaluated {
                ""
            } else {
                "evaluation mode unexercised; "
            };
            missing.push(format!(
                "{} {id} {owner}: {proof}{}",
                line + 1,
                match (witness.pass, witness.fail) {
                    (true, false) => "missing fail witness",
                    (false, true) => "missing pass witness",
                    (false, false) => "missing pass and fail witnesses",
                    (true, true) => "pass and fail present",
                }
            ));
        }
    }
    missing
}

pub(super) fn audit_row(scope: &Scope, rule: R) -> Vec<String> {
    let id = rule.metadata().0;
    let row = CATALOGUE.lines().skip(1).find(|row| row.split('\t').nth(1) == Some(id)).unwrap();
    let catalogue = format!("{}\n{row}", CATALOGUE.lines().next().unwrap());
    missing(&catalogue, &registered(scope), None)
}

fn missing(catalogue: &str, registered: &BTreeMap<&str, Witness>, owner_prefix: Option<&str>) -> Vec<String> {
    let mut missing = Vec::new();
    for (line, row) in catalogue.lines().enumerate().skip(1) {
        let fields: Vec<_> = row.split('\t').collect();
        let [owner, id, _, mode, source] = fields.as_slice() else {
            missing.push(format!("{} malformed catalogue row", line + 1));
            continue;
        };
        if owner_prefix.is_some_and(|prefix| !owner.starts_with(prefix)) {
            continue;
        }
        if !matches!(*mode, "P" | "T" | "V" | "G" | "E") || source.is_empty() {
            missing.push(format!("{} {id} {owner}: evaluation mode/source", line + 1));
        }
        let unavailable = Witness::default();
        let witness = registered.get(id).unwrap_or(&unavailable);
        // The only allowed bypass is the actual attempted driver/slot
        // result, explicitly registered as a named residual by preflight.
        if *mode == "G" && witness.residual {
            continue;
        }
        // The catalogue's stand-in kind identifies the input source. V
        // varies missing operands and T reads ordered writer output, which
        // can itself be absent. P assumes a proof with known operands.
        let needs_partition = matches!(*mode, "T" | "V");
        let has_required_edges = |(predicate, edges): (&&str, &Edges)| {
            if let ("range.storage.positive", crate::gpu::native_frame::ranges::STORAGE_POSITIVE) = (*id, *predicate) {
                // See draw and compute's wifrange_*_empty_binding_bypasses_storage_window tests.
                edges.pass && !edges.fail && witness.storage_positive_domain
            } else {
                edges.pass && edges.fail
            }
        };
        let complete = witness.predicates.iter().any(|entry @ (_, edges)| {
            has_required_edges(entry)
                && (*mode != "P" || edges.conditional)
                && (!needs_partition || edges.partition)
        });
        if witness.invalid || !complete {
            let reason = if witness.invalid {
                "invalid predicate evidence"
            } else if !witness.predicates.iter().any(has_required_edges) {
                if *id == "range.storage.positive" { "missing consumed pass or proof that empty bindings bypass the predicate" }
                else if witness.probe { "diagnostic probes cannot supply the missing consuming branches" }
                else { "missing pass and fail branches from the same predicate" }
            } else if needs_partition {
                "missing proved shadow partition from the deciding predicate"
            } else {
                "conditional predicate unexercised"
            };
            missing.push(format!("{} {id} {owner}: {reason}", line + 1));
        }
    }
    missing
}

pub(in crate::gpu::native_frame) fn assert_no_stage_span_branches(scope: &Scope) {
    let marked = scope.checks.values().flatten().filter_map(|check| match check.predicate {
        Some(PredicateVisit::Branch { id, edge }) if matches!(check.rule,
            Rule::Range(R::GuestAddress | R::GuestLength | R::ScalarSpan | R::VectorReach | R::LinearReach | R::RequiredBytes))
        => Some((check.rule.metadata().0, id, edge)),
        _ => None,
    }).collect::<Vec<_>>();
    assert!(marked.is_empty(), "the stage did not consume these decisions: {marked:?}");
}

#[test]
fn wifrange_witness_audit_rejects_observed_only_and_one_sided_rows() {
    const ROW: &str = "owner\tid\tprerequisite\tmode\tsource\nplace\trange.address\tp\tV\tISA";
    let rule = R::GuestAddress;
    let id = "guest_base_fits";
    let mark = |capture: &Capture<'_>, predicate, outcome| {
        let part = u8::from(matches!(predicate, PredicateVisit::Partition { .. }));
        capture.record_predicate(rule, part, outcome, None, None, predicate);
    };
    let pass = PredicateVisit::Branch { id, edge: PredicateEdge::Pass };
    let fail = PredicateVisit::Branch { id, edge: PredicateEdge::Fail };
    let window = PredicateVisit::Partition { id, proof: "one unsigned bound on base" };

    let fixture = |evidence: &[(PredicateVisit, Outcome)]| {
        let mut scope = Scope::default();
        let capture = Capture::new(AT, &mut scope, 11);
        capture.exact(rule, true, None);
        capture.exact(rule, false, None);
        for &(predicate, outcome) in evidence {
            mark(&capture, predicate, outcome);
        }
        missing(ROW, &registered(&scope), None)
    };
    let encoding = PredicateVisit::Branch { id: "pointer_encoding", edge: PredicateEdge::Fail };
    let unrelated_window = PredicateVisit::Partition { id: "pointer_encoding", proof: "encoding width" };
    let a = Outcome::Exact(true);
    let b = Outcome::Exact(false);
    let p = Outcome::Finite { encodings: 2, pass_bits: 1 };
    for evidence in [
        vec![],
        vec![(window, p)],
        vec![(window, a), (window, b)],
        vec![(pass, a), (window, b)],
        vec![(pass, a), (fail, a), (window, p)],
        vec![(pass, a), (encoding, b), (window, p)],
        vec![(pass, a), (fail, b), (unrelated_window, p)],
    ] {
        assert_eq!(fixture(&evidence).len(), 1, "{evidence:?}");
    }
    assert_eq!(fixture(&[(pass, a), (fail, b), (window, p)]).len(), 1);
    let mut scope = Scope::default();
    let capture = Capture::new(AT, &mut scope, 0);
    for (edge, outcome) in [(PredicateEdge::Pass, a), (PredicateEdge::Fail, b)] {
        capture.record_predicate(R::GlobalPointer, 0, outcome, None, None,
            PredicateVisit::Branch { id: "pointer_encoding", edge });
    }
    let pointer = "owner\tid\tprerequisite\tmode\tsource\nplace\trange.global.pointer\tp\tT\tISA";
    assert_eq!(missing(pointer, &registered(&scope), None).len(), 1);
    let registered = coverage();
    let test = "owner\tid\tprerequisite\tmode\tsource\nplace\trange.address\tp\tV\tISA\nplace\tunknown\tp\tobserved\tISA";
    let issues = missing(test, &registered, None);
    assert_eq!(issues.len(), 2, "{issues:?}");
    assert!(issues.iter().all(|issue| issue.contains("unknown")));
    assert_eq!(CATALOGUE.lines().count(), 152);
}

#[path = "witness_tables.rs"] mod witness_tables;

#[test]
fn wifrange_range_and_table_diagnostics_exercise_their_domains() {
    const OWNER: &str = "ranges.rs::";
    assert_eq!(CATALOGUE.lines().filter(|row| row.starts_with(OWNER)).count(), 42);
    let missing = missing(CATALOGUE, &coverage(), Some(OWNER));
    assert!(
        missing.is_empty(),
        "missing {} catalogue obligations:\n{}",
        missing.len(),
        missing.join("\n")
    );
    witness_tables::audit();
}

#[test]
fn wifrange_remaining_descriptor_diagnostics_exercise_their_inputs() {
    let registered = witness_descriptors::coverage();
    let mut lines = CATALOGUE.lines();
    let catalogue = std::iter::once(lines.next().unwrap())
        .chain(lines.filter(|line| {
            let mut fields = line.split('\t');
            let owner = fields.next().unwrap();
            let id = fields.next().unwrap();
            witness_descriptors::owns(owner) && !matches!(id,
                "binding.register.allocation" | "descriptor.tsharp.srgb_pair" | "table.offer.sampled_limit"
                | "table.offer.sampled_nonuniform" | "table.offer.sampled_update_after_bind" | "table.offer.sampler_limit"
                // One-sided since covdesc2t2: every mip range has a view and every DST_SEL selector a component (domain proofs in `fixrangea_fixtures::domains`).
                | "descriptor.tsharp.mips" | "texture.component_select")
        }))
        .collect::<Vec<_>>().join("\n");
    let missing = missing_descriptor(&catalogue, &registered);
    assert!(missing.is_empty(), "missing {} descriptor obligations:\n{}", missing.len(), missing.join("\n"));
}

#[test]
fn wifrange_every_value_or_writer_row_requires_its_own_partition() {
    const OWNER: &str = "ranges.rs::";
    let mut coverage = coverage();
    let required = CATALOGUE.lines().filter(|row| row.starts_with(OWNER)).filter_map(|row| {
        let mut columns = row.split('\t');
        let id = columns.nth(1).unwrap();
        matches!(columns.nth(1), Some("V" | "T")).then_some(id)
    }).collect::<Vec<_>>();
    for id in &required {
        let witness = coverage.get_mut(id).unwrap();
        assert!(witness.predicates.values().any(|edges| edges.partition), "{id}");
        for edges in witness.predicates.values_mut() {
            edges.partition = false;
        }
    }
    let failures = missing(CATALOGUE, &coverage, Some(OWNER));
    assert_eq!(failures.len(), required.len(), "{failures:?}");
    for (id, failure) in required.iter().zip(failures) {
        assert!(failure.contains(&format!(" {id} ")), "{failure}");
        assert!(failure.ends_with("missing proved shadow partition from the deciding predicate"), "{failure}");
    }
}
