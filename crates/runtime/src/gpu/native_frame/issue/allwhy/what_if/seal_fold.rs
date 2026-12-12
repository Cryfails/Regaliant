//! fixm4mem3: the what-if seal audit folded per command. At each command end every batch the frame
//! holds (the command's own, the range calls, the image and target seals, the fill, overwrite and
//! device seals, the CP queue's, the adopted translations and the receipt selections) goes once, in
//! order, through the same audit code each frame-end reader used: the catalogue audit, the
//! translation and shader-seal reports, the exact translation matches, the sealed-draw report, the
//! seal owner counts, the compute seal replay and the range seal audit. Their state is bounded by
//! distinct keys and by the frame's ledger; their report lines are capped per key and each drop is
//! a named line. The batches and their inputs are then dropped. The frame's report writes each
//! reader's lines in the place the reader wrote them before.
//!
//! Replay-only diagnostics: WhatIf Off has no `Scope`, and nothing here decides a native command.

use super::{Scope, translation_seal, wifdraw, wifrange, wiftrans};
use crate::seal_audit::{self, replay, translation_replay, verify_fold::VerifyFold};
use rdna::seal::{Outcome, WitnessBatch};
use std::collections::BTreeMap;
use std::fmt::Write;

/// Commands between two whatif_held lines on stderr in a run-all replay.
pub(super) const HELD_LINE_EVERY: usize = 1_000;

pub(super) struct Fold {
    /// The catalogue audit, once the frame has a sealed capture; the registry's error otherwise.
    audit: Option<Result<replay::Frame<'static>, &'static str>>,
    audit_text: String,
    sealed_checks: translation_seal::SealedCheckCap,
    sealed_checks_text: String,
    adopted_text: String,
    selections: translation_seal::SelectionReport,
    matches: translation_replay::Matches,
    sealed_draw: wifdraw::SealedDrawCap,
    sealed_draw_text: String,
    owners: BTreeMap<(&'static str, &'static str, &'static str, Outcome), usize>,
    compute: seal_audit::ComputeFold<'static>,
    /// The range seal audit, once the frame has a range capture.
    range: Option<Result<VerifyFold<'static>, String>>,
    shader_seal: wiftrans::ShaderSealCap,
    shader_seal_text: String,
    image_seal: ImageSealCap,
    image_seal_text: String,
    folds: usize,
    events: usize,
}

fn compute_entries() -> &'static [rdna::seal::registry::Entry<'static>] {
    use std::sync::OnceLock;
    static ENTRIES: OnceLock<Vec<rdna::seal::registry::Entry<'static>>> = OnceLock::new();
    ENTRIES.get_or_init(|| rdna::seal::registry::parse("wifcomp", include_str!("../catalogue/wifcomp.seal.tsv"))
        .expect("build-validated compute crosswalk"))
}

impl Fold {
    fn new(scope: &Scope) -> Self {
        let audit = scope.sealed_capture.map(|_| replay::registry().map(|registry| replay::Frame::new(registry, &[])));
        let range = scope.range_replay_identity().map(|(capture, _)| wifrange::replay_fold(capture));
        Self {
            audit,
            audit_text: String::new(),
            sealed_checks: translation_seal::sealed_check_cap(),
            sealed_checks_text: String::new(),
            adopted_text: String::new(),
            selections: translation_seal::SelectionReport::default(),
            matches: translation_replay::Matches::default(),
            sealed_draw: wifdraw::sealed_draw_cap(),
            sealed_draw_text: String::new(),
            owners: BTreeMap::new(),
            compute: seal_audit::ComputeFold::new(compute_entries()),
            range,
            shader_seal: wiftrans::shader_seal_cap(),
            shader_seal_text: String::new(),
            image_seal: replay::LineCap::new("image_seal"),
            image_seal_text: String::new(),
            folds: 0,
            events: 0,
        }
    }

    /// Bytes this fold holds: its report text (capped per key) and its ledger.
    fn held_bytes(&self) -> usize {
        let text = self.audit_text.capacity() + self.sealed_checks_text.capacity() + self.adopted_text.capacity()
            + self.selections.held_text() + self.sealed_draw_text.capacity() + self.compute.held_text()
            + self.shader_seal_text.capacity() + self.image_seal_text.capacity();
        let ledger = self.audit.as_ref().and_then(|audit| audit.as_ref().ok())
            .map_or(0, |audit| audit.expected_len() * std::mem::size_of::<rdna::seal::Input>());
        text + ledger + self.owners.len() * std::mem::size_of::<((&str, &str, &str, Outcome), usize)>()
    }
}

/// image_seal lines per (check, part, branch, outcome, kind, specialization).
type ImageSealCap = replay::LineCap<(&'static str, &'static str, &'static str, Outcome, &'static str, &'static str)>;

/// What the frame still holds before a fold.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Held {
    pub(crate) events: usize,
    pub(crate) bytes: usize,
    /// The check records still held (fixm4mem4: the commands since the last fence and pinned ones).
    pub(crate) checks: usize,
    /// Their bytes with the check fold's in-memory summary.
    pub(crate) check_bytes: usize,
}

impl Held {
    fn add(&mut self, (events, bytes): (usize, usize)) {
        self.events += events;
        self.bytes += bytes;
    }
}

impl Scope {
    /// Everything the frame holds for its seal audit and its check lines: the unfolded batches, the
    /// ledger, the check records and the fold's capped report text.
    pub(crate) fn held(&self) -> Held {
        use std::mem::size_of;
        let mut held = Held::default();
        held.add(self.sealed.held());
        held.add(self.translation_seal.held());
        for adopted in &self.sealed_translations {
            held.add(adopted.held());
        }
        held.add(self.translation_selections.held());
        for batch in self.image_sealed.iter().chain(self.target_sealed.iter().filter_map(|(_, batch)| batch.as_ref()))
            .chain(&self.range_call_batches).chain(&self.cp_seal_batches)
            .chain([&self.fill_program_sealed, &self.overwrite_requests, &self.device_seal])
        {
            held.add(batch.held());
        }
        held.bytes += self.range_expected.capacity() * size_of::<rdna::seal::Input>()
            + self.replay_findings.capacity() * size_of::<super::ReplayFinding>();
        (held.checks, held.check_bytes) = self.held_checks();
        held.bytes += held.check_bytes;
        held.bytes += self.fold.as_ref().map_or(0, |fold| fold.held_bytes());
        held
    }

    /// One command has ended: its seal evidence goes through every frame-end reader's fold and is
    /// dropped. Cheap when the command left nothing (one emptiness check per batch).
    pub(crate) fn fold_command(&mut self) {
        let mut fold = match self.fold.take() {
            Some(fold) => fold,
            None => Box::new(Fold::new(self)),
        };
        fold.folds += 1;
        let ledger = std::mem::take(&mut self.range_expected);
        if !ledger.is_empty() {
            // The ledger arrives before the events that answer it (table_readback: push, then begin).
            if let Some(Ok(audit)) = &mut fold.audit {
                audit.expect(ledger.iter().cloned());
            }
            if let Some(Ok(range)) = &mut fold.range {
                range.expect(ledger);
            }
        }
        let sealed = self.sealed.take_committed();
        let adopted = self.translation_seal.take_adopted();
        let translations = std::mem::take(&mut self.sealed_translations);
        let images = std::mem::take(&mut self.image_sealed);
        let targets: Vec<WitnessBatch> = self.target_sealed.iter_mut()
            .filter_map(|(_, batch)| batch.as_mut().map(WitnessBatch::take_committed)).collect();
        let ranges = std::mem::take(&mut self.range_call_batches);
        let fill = self.fill_program_sealed.take_committed();
        let overwrite = self.overwrite_requests.take_committed();
        let device = self.device_seal.take_committed();
        let mut cp = std::mem::take(&mut self.cp_seal_batches);
        if let Some(source) = &self.cp_seal_source {
            cp.extend(source.take());
        }
        let findings = std::mem::take(&mut self.replay_findings);
        let frame_run = self.compute_run();
        let device_run = rdna::seal::Run::Replay { capture: 0 };
        let fold_ref = &mut *fold;

        // The catalogue audit, in the order report_replay_seals fed it.
        let audit_text = &mut fold_ref.audit_text;
        let mut audit = match &mut fold_ref.audit {
            Some(Ok(audit)) => Some(audit),
            _ => None,
        };
        if let Some(audit) = audit.as_deref_mut() {
            audit.batch("native_command", &sealed, |input| self.translation_seal.specialization(input), audit_text);
            for batch in &adopted {
                audit.batch("native_shader_translation", batch, |input| self.translation_seal.specialization(input), audit_text);
            }
            for translation in &translations {
                translation.feed_replay(audit, None, audit_text);
            }
        }
        self.translation_selections.fold_into(audit.as_deref_mut(), &mut fold_ref.selections, audit_text);
        self.translation_selections.drain();
        if let Some(audit) = audit {
            for batch in images.iter().chain(&targets) {
                audit.batch("native_image_or_fence", batch, |_| None, audit_text);
            }
            for batch in &ranges {
                audit.batch("native_range_operand", batch, |_| None, audit_text);
            }
            for (provider, batch) in [
                ("native_fill_program", &fill),
                ("native_compute_overwrite", &overwrite),
                ("device_initialization", &device),
            ] {
                audit.batch(provider, batch, |_| None, audit_text);
            }
            for batch in &cp {
                audit.batch("native_cp_queue", batch, |_| None, audit_text);
            }
            for finding in &findings {
                audit.finding(finding.provider, finding.row, finding.at.cmd(), finding.reason,
                    format_args!("queue={} seq={} submit={} {}", finding.at.queue, finding.at.seq, finding.at.submit, finding.detail), audit_text);
            }
        }

        // translation_seal::report over the frame batch, then each adopted translation's own lines.
        translation_seal::report_capped(&mut fold_ref.sealed_checks, &sealed, &mut fold_ref.sealed_checks_text);
        for translation in &translations {
            translation_seal::report_adopted(translation, &mut fold_ref.adopted_text);
        }
        // Capture::report: the frame batch and the adopted batches.
        for batch in std::iter::once(&sealed).chain(&adopted) {
            self.translation_seal.fold_matches(&mut fold_ref.matches, batch);
        }
        // report_sealed_draw over image_witness_batches: the frame batch, the image seals, the target seals.
        for batch in std::iter::once(&sealed).chain(&images).chain(&targets) {
            wifdraw::report_sealed_draw_capped(&mut fold_ref.sealed_draw, batch, &mut fold_ref.sealed_draw_text);
        }
        // report_image_visits' image_seal lines over image_witness_batches.
        for (witness, _, input) in std::iter::once(&sealed).chain(&images).chain(&targets).flat_map(WitnessBatch::events)
            .filter(|(_, _, input)| input.row.family == "wifimg")
        {
            if !fold_ref.image_seal.admit((input.row.check, input.row.part, witness.branch(), witness.outcome(),
                input.provenance.kind().code(), input.specialization), input.occurrence.command, input.run)
            {
                continue;
            }
            let occurrence = input.occurrence;
            let _ = writeln!(fold_ref.image_seal_text, "image_seal check={} branch={} command={:#x} version={} generation={} outcome={:?} kind={:?} part={} specialization={:?}",
                input.row.check, witness.branch(), occurrence.command, occurrence.version, occurrence.generation,
                witness.outcome(), input.provenance.kind(), input.row.part, input.specialization);
        }
        // The seal owner counts: the frame batch and the range calls.
        for (witness, _, input) in std::iter::once(&sealed).chain(&ranges).flat_map(|batch| batch.events()) {
            if wifrange::registered_event(witness, input) {
                *fold_ref.owners.entry((input.row.owner, input.row.check, witness.branch(), witness.outcome())).or_insert(0) += 1;
            }
        }
        // The compute seal replay: the frame batch, fill, overwrite, device and the CP queue.
        for batch in std::iter::once(&sealed).chain([&fill, &overwrite, &device]).chain(&cp) {
            fold_ref.compute.batch(batch, frame_run, device_run, crate::gpu::vk::CP_QUEUE);
        }
        // The range seal audit: the frame batch and the range calls.
        if let Some(Ok(range)) = &mut fold_ref.range {
            for batch in std::iter::once(&sealed).chain(&ranges) {
                range.batch(batch);
            }
        }
        // wiftrans::report_sealed over the frame batch.
        wiftrans::report_sealed_capped(&mut fold_ref.shader_seal, &sealed, &mut fold_ref.shader_seal_text);

        fold_ref.events += sealed.held().0 + adopted.iter().chain(&images).chain(&targets).chain(&ranges).chain(&cp)
            .chain([&fill, &overwrite, &device]).map(|batch| batch.held().0).sum::<usize>();
        self.fold = Some(fold);
    }

    /// The catalogue audit's report (report_replay_seals' place in the frame report).
    pub(super) fn report_folded_seals(&mut self, frame: usize, text: &mut String) {
        if self.sealed_capture.is_none() {
            return;
        }
        let _ = writeln!(text, "# SEALED REPLAY frame={frame} fenced={}", self.fenced);
        let (folds, events) = self.fold_counts();
        let _ = writeln!(text, "whatif_fold command_ends={folds} events={events}");
        let Some(fold) = self.fold.as_mut() else { return };
        let audit = match fold.audit.take() {
            Some(Ok(audit)) => audit,
            Some(Err(reason)) => {
                let _ = writeln!(text, "seal_replay_failed={reason:?}");
                return;
            }
            None => return,
        };
        text.push_str(&std::mem::take(&mut fold.audit_text));
        let registry = replay::registry().expect("the audit above was built from the registry");
        let rows: Vec<_> = registry.rows().collect();
        let mut live_only = super::wifcomp::live_only_proofs(&rows);
        live_only.extend(crate::gpu::native_frame::reader::replay_live_only_proofs());
        let domains = [crate::gpu::native_frame::stagedecode::census_domain_proof(), crate::gpu::native_frame::drawstate::logic_operation_domain_proof()];
        let live_only_branches = [crate::gpu::native_frame::images::DEVICE_VIEW_LIVE_ONLY];
        let proofs = seal_audit::Proofs { live_only: &live_only, domains: &domains, live_only_branches: &live_only_branches,
            ..seal_audit::Proofs::default() };
        audit.finish(&proofs, text);
    }

    /// The translation reports' places: sealed_check of the frame batch, then each adopted translation.
    pub(super) fn report_folded_translations(&self, text: &mut String) {
        let Some(fold) = self.fold.as_ref() else { return };
        text.push_str(&fold.sealed_checks_text);
        translation_seal::report_sealed_check_cap(&fold.sealed_checks, text);
        text.push_str(&fold.adopted_text);
    }

    pub(super) fn report_folded_selections(&self, text: &mut String) {
        if let Some(fold) = self.fold.as_ref() {
            fold.selections.report(text);
        }
    }

    pub(super) fn report_folded_matches(&self, text: &mut String) {
        if let Some(fold) = self.fold.as_ref() {
            self.translation_seal.report_matches(&fold.matches, text);
        }
    }

    pub(super) fn report_folded_draws_and_owners(&self, text: &mut String) {
        let Some(fold) = self.fold.as_ref() else { return };
        text.push_str(&fold.sealed_draw_text);
        wifdraw::report_sealed_draw_cap(&fold.sealed_draw, text);
        for ((owner, check, branch, outcome), occurrences) in &fold.owners {
            let _ = writeln!(text, "seal owner={owner} check={check} branch={branch} outcome={outcome:?} occurrences={occurrences}");
        }
    }

    pub(super) fn report_folded_compute(&self, text: &mut String) {
        if let Some(fold) = self.fold.as_ref() {
            fold.compute.report(text);
        }
    }

    pub(super) fn report_folded_range(&mut self, text: &mut String) {
        if self.range_replay_identity().is_none() {
            return;
        }
        text.push_str("# Range seal replay audit\n");
        let gaps = self.shader_probe.seal_gaps();
        match self.fold.as_mut().and_then(|fold| fold.range.take()) {
            Some(Ok(range)) => match range.finish(gaps) {
                Ok(audit) => text.push_str(&audit.report()),
                Err(name) => { let _ = writeln!(text, "range seal audit failed: {name}"); }
            },
            Some(Err(name)) => { let _ = writeln!(text, "range seal audit failed: {name}"); }
            None => {}
        }
    }

    pub(super) fn report_folded_shader_seals(&self, text: &mut String) {
        if let Some(fold) = self.fold.as_ref() {
            text.push_str(&fold.shader_seal_text);
            wiftrans::report_shader_seal_cap(&fold.shader_seal, text);
        }
    }

    /// report_image_visits runs inside the frame report, after the fold of the last command end.
    pub(super) fn report_folded_image_seals(&self, text: &mut String) {
        if let Some(fold) = self.fold.as_ref() {
            text.push_str(&fold.image_seal_text);
            fold.image_seal.report(text, |(check, part, branch, outcome, kind, specialization)|
                format!("{check}/{part}/{branch}/{outcome:?}/{kind}/{specialization}"));
        }
    }

    /// The fold's own counts: commands folded and events taken (the report's whatif_fold line).
    pub(super) fn fold_counts(&self) -> (usize, usize) {
        self.fold.as_ref().map_or((0, 0), |fold| (fold.folds, fold.events))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{On, Policy};
    use super::*;
    use rdna::seal::{Evaluation, Input, Occurrence, Provenance, Run};

    fn example_row() -> rdna::seal::RowKey<'static> {
        rdna::seal::registry::parse("example", include_str!("../catalogue/example.seal.tsv")).unwrap()[0].row
    }

    fn example_input(row: rdna::seal::RowKey<'static>, capture: u64, command: u64, index: usize) -> Input {
        Input {
            row,
            scenario: "observed",
            class: if index % 2 == 0 { "small" } else { "large" },
            occurrence: Occurrence { command, version: index as u64, generation: 0 },
            run: Run::Replay { capture },
            device_offer: 0,
            specialization: "checked integer",
            provenance: Provenance::Exact { facts: "ordered synthetic command operand" },
        }
    }

    /// One command's evidence: `events` sealed evaluations in the frame batch.
    fn command(scope: &mut Scope, row: rdna::seal::RowKey<'static>, capture: u64, at: u64, events: usize) {
        for index in 0..events {
            let mut evaluation = Evaluation::<On>::begin(&mut scope.sealed, || example_input(row, capture, at, index));
            let _ = rdna::seal_example::checked_entry(&mut evaluation, (index % 3) as u32);
        }
    }

    /// STEP 0 and the fix: without a fold the frame's held total grows with every command (the
    /// cause: every seal event and its input stays until frame end); with the fold at each command end
    /// nothing of a command's evidence stays and the held total is the same at command 1,000 and
    /// command 20,000 (4,000 events per command, 80 M events). A smaller command folds to the same bound.
    #[test]
    fn fixm4mem3_held_total_grows_without_the_fold_and_stays_flat_with_it() {
        let row = example_row();
        let mut unfolded = On::start(7);
        command(&mut unfolded, row, 7, 1, 4_000);
        let one = unfolded.held();
        for at in 2..=20 {
            command(&mut unfolded, row, 7, at, 4_000);
        }
        let twenty = unfolded.held();
        assert_eq!(one.events, 4_000);
        assert_eq!(twenty.events, 20 * 4_000, "every event stays until frame end");
        assert!(twenty.bytes >= 19 * one.bytes, "held bytes grow with commands: {one:?} {twenty:?}");
        eprintln!("fixm4mem3 sizes: held_bytes_per_event={} check={} blocker={} input={}", one.bytes / one.events,
            std::mem::size_of::<super::super::Check>(), std::mem::size_of::<super::super::Blocker>(), std::mem::size_of::<Input>());

        let mut folded = On::start(8);
        let mut bound = None;
        for at in 1..=20_000u64 {
            command(&mut folded, row, 8, at, 4_000);
            folded.command_end();
            let held = folded.held();
            assert_eq!(held.events, 0, "command {at} left events behind");
            if at == 1_000 {
                bound = Some(held);
            } else if at % 1_000 == 0 {
                assert_eq!(Some(held), bound, "held total changed at command {at}");
            }
        }
        assert_eq!(folded.fold_counts(), (20_000, 20_000 * 4_000));
        for at in 20_001..=20_050u64 {
            command(&mut folded, row, 8, at, 40);
            folded.command_end();
        }
        assert_eq!(Some(folded.held()), bound, "a 40-event command folds to the same bound");
        let mut text = String::new();
        folded.report_folded_seals(3, &mut text);
        assert!(text.contains(&format!("whatif_fold command_ends=20050 events={}", 20_000 * 4_000 + 50 * 40)), "{text}");
        assert!(text.contains(&format!("rejected={}", 20_000 * 4_000 + 50 * 40)), "{text}");
        assert!(text.contains("seal_event_samples_capped "), "{text}");
    }

    /// The verdict lines of the seal readers: family tables, row verdicts, obligations, the ledger,
    /// gaps, absent proofs and every reader's counts (the event sample lines and batch numbers are
    /// how the lines were reached, not verdicts).
    fn verdicts(report: &str) -> Vec<String> {
        report.lines().filter(|line| {
            (line.contains(" | ") && !line.starts_with("seal_event") && !line.starts_with("compute_seal"))
                || ["seal_row=", "seal_replay_obligations", "seal_replay_instances", "seal_runtime_instance=", "seal_gap",
                    "seal_absent", "compute_seal_replay", "seal owner=", "classes expected=", "prescriptions awaiting",
                    "seal_translation", "range seal audit failed", "seal_replay_failed"]
                    .iter().any(|prefix| line.starts_with(prefix))
        }).map(str::to_owned).collect()
    }

    /// The batches of one small frame, built the same way for both paths.
    fn small_frame(capture: u64) -> (Vec<WitnessBatch>, Vec<Input>) {
        let (mut batches, expected) = super::super::wifcomp::seal_fixture_batches();
        let row = example_row();
        let mut example = WitnessBatch::default();
        for at in 0..3 {
            for index in 0..5 {
                let mut evaluation = Evaluation::<On>::begin(&mut example, || example_input(row, capture, at, index));
                let _ = rdna::seal_example::checked_entry(&mut evaluation, index as u32);
            }
        }
        batches.push(example);
        (batches, expected)
    }

    /// Must change nothing: a small frame gives the same family table, row verdicts, obligations,
    /// ledger, absent proofs and reader counts through the per-command fold as through the frame-end
    /// path it replaced (the readers called on every held batch at once).
    #[test]
    fn fixm4mem3_fold_gives_the_held_path_verdicts() {
        let capture = 11;
        // The held path, as report_replay_seals and report_spilled ran it.
        let (batches, expected) = small_frame(capture);
        let mut held = String::new();
        let registry = replay::registry().unwrap();
        let mut audit = replay::Frame::new(registry, &expected);
        for batch in &batches {
            audit.batch("native_command", batch, |_| None, &mut held);
        }
        let rows: Vec<_> = registry.rows().collect();
        let mut live_only = super::super::wifcomp::live_only_proofs(&rows);
        live_only.extend(crate::gpu::native_frame::reader::replay_live_only_proofs());
        let domains = [crate::gpu::native_frame::stagedecode::census_domain_proof(), crate::gpu::native_frame::drawstate::logic_operation_domain_proof()];
        let live_only_branches = [crate::gpu::native_frame::images::DEVICE_VIEW_LIVE_ONLY];
        let proofs = seal_audit::Proofs { live_only: &live_only, domains: &domains, live_only_branches: &live_only_branches,
            ..seal_audit::Proofs::default() };
        audit.finish(&proofs, &mut held);
        let mut owners = BTreeMap::new();
        for (witness, _, input) in batches.iter().flat_map(WitnessBatch::events) {
            if wifrange::registered_event(witness, input) {
                *owners.entry((input.row.owner, input.row.check, witness.branch(), witness.outcome())).or_insert(0usize) += 1;
            }
        }
        for ((owner, check, branch, outcome), occurrences) in owners {
            let _ = writeln!(held, "seal owner={owner} check={check} branch={branch} outcome={outcome:?} occurrences={occurrences}");
        }
        let compute_run = Run::Replay { capture: 3 };
        super::super::wifcomp::report_replay(&batches, compute_run, &mut held);
        held.push_str("# Range seal replay audit\n");
        match wifrange::audit_replay(capture, &expected, &batches, Default::default()) {
            Ok(audit) => held.push_str(&audit.report()),
            Err(name) => { let _ = writeln!(held, "range seal audit failed: {name}"); }
        }

        // The fold: the same batches, one per command end, the ledger with the first.
        let (batches, expected) = small_frame(capture);
        let mut scope = On::start(capture as usize);
        scope.range_seal_capture = Some((capture, 0));
        scope.native_seal_capture = Some(3);
        scope.range_expected = expected;
        for batch in batches {
            scope.sealed = batch;
            scope.command_end();
        }
        assert_eq!(scope.held().events, 0);
        let mut folded = String::new();
        scope.report_folded_seals(0, &mut folded);
        scope.report_folded_draws_and_owners(&mut folded);
        scope.report_folded_compute(&mut folded);
        scope.report_folded_range(&mut folded);

        let (held, folded) = (verdicts(&held), verdicts(&folded));
        assert!(held.iter().any(|line| line.starts_with("TOTAL |")), "{held:#?}");
        assert!(held.iter().any(|line| line.starts_with("compute_seal_replay matched=")), "{held:#?}");
        assert_eq!(held, folded);
    }

    /// The catalogue audit held by the fold names a runtime gap per key once past the cap, never silently.
    #[test]
    fn fixm4mem3_runtime_gap_lines_are_capped_and_named() {
        let registry = replay::registry().unwrap();
        let mut audit = replay::Frame::new(registry, &[]);
        let mut text = String::new();
        for command in 0..20 {
            audit.finding("ordered_replay_writer", None, command, "writer_ambiguous", "detail", &mut text);
        }
        assert_eq!(text.lines().filter(|line| line.starts_with("seal_runtime_gap=")).count(), replay::SEAL_EVENT_SAMPLES);
        audit.finish(&seal_audit::Proofs::default(), &mut text);
        assert!(text.contains("seal_runtime_gap_summary key=writer_ambiguous/ordered_replay_writer/- count=20 first_command=0\n"), "{text}");
        assert!(text.contains(&format!("seal_runtime_gap_samples_capped writer_ambiguous/ordered_replay_writer/- {}", 20 - replay::SEAL_EVENT_SAMPLES)), "{text}");
        assert!(text.contains("writer_ambiguous=20"), "{text}");
    }
}
