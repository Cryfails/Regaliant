//! Bridge between the replay report and the RDNA translator's visitors.

use super::{Outcome, Scope, wiftrans};
use crate::gpu::native_frame::compute::{At, content_hash};
use rdna::translate::{
    SgFrame, Spec, Stage,
    floatmode::FloatMode,
    posexport::Offer,
    what_if::{self, Bounded, Masked, Projection, Verdict, Visit},
};
use std::{collections::HashMap, sync::Arc};

fn record(scope: &mut Scope, at: At, part: u8, check: Visit) {
    let outcome = match check.verdict {
        Verdict::Exact(pass) => Outcome::Exact(pass),
        Verdict::Assumed { pass, proof } => Outcome::Assumed { pass, proof },
        Verdict::NotApplicable(selector) => Outcome::NotApplicable(selector),
        Verdict::Projected(domain) => Outcome::RdnaProjection(domain),
        Verdict::Masked(domain) => Outcome::RdnaMasked(domain),
        Verdict::Bounded(domain) => Outcome::RdnaBounded(domain),
        Verdict::Residual(reason) => Outcome::Unresolved(reason),
    };
    wiftrans::record(
        scope,
        at,
        wiftrans::Check::Rdna(check.site),
        part,
        outcome,
        check.operand,
        check.site.refusal,
    );
}

#[derive(Default)]
pub(super) struct Programs {
    entries: HashMap<u64, Vec<Program>>,
}

struct Program {
    words: Box<[u32]>,
    decoder: Arc<[Visit]>,
    vgprs: Option<Arc<[Visit]>>,
    wave_or: Vec<(Spec, SgFrame, Arc<[Visit]>)>,
    pops_instructions: [Option<Arc<[Visit]>>; 2],
    pops: Vec<(Spec, Arc<[Visit]>)>,
}

impl Programs {
    fn program(&mut self, words: &[u32]) -> &mut Program {
        let entries = self.entries.entry(content_hash(words)).or_default();
        let index = entries
            .iter()
            .position(|entry| entry.words.as_ref() == words);
        if let Some(index) = index {
            return &mut entries[index];
        }
        let mut rows = Vec::new();
        let _ = what_if::program_words(words, |row| rows.push(row));
        entries.push(Program {
            words: words.into(),
            decoder: rows.into(),
            vgprs: None,
            wave_or: Vec::new(),
            pops_instructions: [None, None],
            pops: Vec::new(),
        });
        entries.last_mut().unwrap()
    }
}

pub(crate) fn program_words(scope: &mut Scope, at: At, part: u8, words: &[u32]) {
    let rows = Arc::clone(&scope.rdna_programs.program(words).decoder);
    for &row in rows.iter() {
        record(scope, at, part, row);
    }
}

pub(crate) fn vgprs(scope: &mut Scope, at: At, part: u8, words: &[u32], insts: &[rdna::Inst]) {
    let program = scope.rdna_programs.program(words);
    let rows = Arc::clone(program.vgprs.get_or_insert_with(|| {
        let mut rows = Vec::new();
        rdna::vgprs::what_if_bounded(insts, |row| rows.push(row));
        rows.into()
    }));
    for &row in rows.iter() {
        record(scope, at, part, row);
    }
}

pub(crate) fn pops_instructions(
    scope: &mut Scope,
    at: At,
    part: u8,
    words: &[u32],
    insts: &[rdna::Inst],
    stage: Stage,
) {
    let program = scope.rdna_programs.program(words);
    let family = usize::from(stage == Stage::Fragment);
    let rows = Arc::clone(program.pops_instructions[family].get_or_insert_with(|| {
        let mut rows = Vec::new();
        what_if::pops_instructions(insts, stage, |row| rows.push(row));
        rows.into()
    }));
    for &row in rows.iter() {
        record(scope, at, part, row);
    }
}

pub(crate) fn pops_protocol(
    scope: &mut Scope,
    at: At,
    part: u8,
    words: &[u32],
    insts: &[rdna::Inst],
    spec: &Spec,
) {
    let program = scope.rdna_programs.program(words);
    let rows = if let Some((_, rows)) = program.pops.iter().find(|(key, _)| key == spec) {
        Arc::clone(rows)
    } else {
        let mut rows = Vec::new();
        what_if::pops_protocol(insts, spec, |row| rows.push(row));
        let rows: Arc<[Visit]> = rows.into();
        program.pops.push((spec.clone(), Arc::clone(&rows)));
        rows
    };
    for &row in rows.iter() {
        record(scope, at, part, row);
    }
}

pub(crate) fn wave_or(
    scope: &mut Scope,
    at: At,
    part: u8,
    words: &[u32],
    insts: &[rdna::Inst],
    spec: &Spec,
    frame: SgFrame,
) {
    if spec.stage != Stage::Fragment || !spec.wave64 || frame != SgFrame::Exact32 {
        return;
    }
    let program = scope.rdna_programs.program(words);
    let rows = if let Some((_, _, rows)) = program
        .wave_or
        .iter()
        .find(|(key, mode, _)| key == spec && *mode == frame)
    {
        Arc::clone(rows)
    } else {
        let mut rows = Vec::new();
        what_if::wave_or(insts, spec, frame, |row| rows.push(row));
        let rows: Arc<[Visit]> = rows.into();
        program
            .wave_or
            .push((spec.clone(), frame, Arc::clone(&rows)));
        rows
    };
    for &row in rows.iter() {
        // An insufficient optional optimization proof does not refuse the
        // stage when the translator can lower the original instruction.
        let outcome = if let Verdict::Exact(pass) = row.verdict {
            Outcome::Selector {
                taken: pass,
                route: "wave_or_proof",
            }
        } else if let Verdict::Residual(reason) = row.verdict {
            Outcome::Unresolved(reason)
        } else {
            unreachable!("wave-OR emits exact proof results or a named residual");
        };
        wiftrans::record(
            scope,
            at,
            wiftrans::Check::Rdna(row.site),
            part,
            outcome,
            row.operand,
            row.site.refusal,
        );
    }
}

pub(crate) fn position_layout(
    scope: &mut Scope,
    at: At,
    part: u8,
    insts: &[rdna::Inst],
    layout: Option<u32>,
    offer: &Offer,
) {
    what_if::position_layout(insts, layout, offer, |check| record(scope, at, part, check));
    what_if::position_exports(insts, layout, |check| record(scope, at, part, check));
}

pub(crate) fn float_mode(
    scope: &mut Scope,
    at: At,
    part: u8,
    insts: &[rdna::Inst],
    stage: Stage,
    rsrc1: Option<u32>,
) {
    let mode = rsrc1.map(|word| FloatMode::from_rsrc1(stage, word));
    what_if::float_mode(insts, mode, |check| record(scope, at, part, check));
}

pub(crate) fn dpp(scope: &mut Scope, at: At, part: u8, code: &[rdna::Inst]) {
    what_if::dpp(code, |row| record(scope, at, part, row));
}

pub(crate) fn lds_size(scope: &mut Scope, at: At, part: u8, rsrc2: Option<u32>) {
    what_if::lds_size(rsrc2, |row| record(scope, at, part, row));
}

pub(crate) fn memory_exports(
    scope: &mut Scope,
    at: At,
    part: u8,
    code: &[rdna::Inst],
    stage: Stage,
    color_format: Option<u32>,
) {
    what_if::memory_exports(code, stage, color_format, |row| {
        record(scope, at, part, row)
    });
}

pub(crate) fn memory_and_sampler_checks(
    scope: &mut Scope,
    at: At,
    part: u8,
    code: &[rdna::Inst],
    stage: Stage,
    plan: Option<&rdna::analysis::Plan>,
    spec: Option<&Spec>,
) {
    what_if::sampler_checks(code, stage, plan, spec, |row| record(scope, at, part, row));
    what_if::memory_lowering(code, stage, plan, spec, |marked| {
        let row = marked.visit();
        debug_assert_eq!(marked.native_check_id(), row.site.id);
        if marked.selector {
            let outcome = match row.verdict {
                Verdict::Exact(passed) | Verdict::Assumed { pass: passed, .. } => Outcome::Selector {
                    taken: !passed, route: "geometry_shader_per_vertex_inputs",
                },
                Verdict::Projected(domain) => Outcome::Selector {
                    taken: domain.applicable_bits & !domain.pass_bits != 0,
                    route: "geometry_shader_per_vertex_inputs_possible",
                },
                _ => unreachable!("memory selectors carry proof or field-domain facts"),
            };
            wiftrans::record(scope, at, wiftrans::Check::Rdna(row.site), part, outcome, row.operand, row.site.refusal);
        } else if matches!(row.verdict, Verdict::Projected(_)) {
            scope.guarded(at, "memory_lowering_operand_domain", |scope| record(scope, at, part, row));
        } else {
            record(scope, at, part, row);
        }
    });
}

pub(crate) fn resource_layout(
    scope: &mut Scope,
    at: At,
    part: u8,
    code: &[rdna::Inst],
    plan: &rdna::analysis::Plan,
    spec: Option<&Spec>,
) {
    what_if::resource_layout(code, plan, spec, |row| record(scope, at, part, row));
    let formats = |scope: &mut Scope| {
        what_if::buffer_formats(code, plan, spec, |row| record(scope, at, part, row));
    };
    if spec.is_some() {
        formats(scope);
    } else {
        scope.guarded(at, "formatted_buffer_uses_storage_buffer_view", formats);
    }
}

pub(crate) fn preflight(
    scope: &mut Scope,
    at: At,
    part: u8,
    guard: rdna::translate::preflight::Guard,
    program: bool,
) {
    let visit = if program {
        what_if::program_input(guard)
    } else {
        what_if::instruction(guard)
    };
    if let Some(visit) = visit {
        record(scope, at, part, visit);
    }
}

pub(crate) fn formatted_accesses(
    scope: &mut Scope,
    at: At,
    part: u8,
    code: &[rdna::Inst],
    plan: Option<&rdna::analysis::Plan>,
) {
    what_if::formatted_accesses(code, plan, |row| record(scope, at, part, row));
}

pub(super) fn describe_bounded(domain: Bounded, reason: &str) -> String {
    if domain.pass_through >= domain.max {
        format!(
            "mode=OVER-VALUES outcome=PASSES-FOR-ALL domain={:?}:0..={} coverage=exact_partition reason={reason}",
            domain.fields, domain.max
        )
    } else {
        format!(
            "mode=OVER-VALUES outcome=DEPENDS domain={:?}:0..={} pass=0..={} fail={}..={} coverage=exact_partition reason={reason}",
            domain.fields,
            domain.max,
            domain.pass_through,
            domain.pass_through + 1,
            domain.max
        )
    }
}

pub(super) fn describe_masked(domain: Masked, reason: &str) -> String {
    let label = if domain.always_fails() {
        "FAILS-FOR-ALL"
    } else if domain.always_passes() {
        "PASSES-FOR-ALL"
    } else {
        "DEPENDS"
    };
    format!(
        "mode=OVER-VALUES outcome={label} domain={:?} variable_bits={:#x} pass_if=(word&{:#x})=={:#x} coverage=exact_partition reason={reason}",
        domain.fields, domain.variable, domain.mask, domain.expected,
    )
}

pub(super) fn masked_category(domain: Masked, conditional: bool) -> Option<u8> {
    if domain.always_passes() {
        None
    } else if domain.always_fails() {
        Some(if conditional { 2 } else { 1 })
    } else {
        Some(4)
    }
}

pub(super) fn describe_projection(domain: Projection, reason: &str) -> String {
    let failed = domain.applicable_bits & !domain.pass_bits;
    let label = if domain.applicable_bits == 0 {
        "N/A"
    } else if failed == 0 {
        "PASSES-FOR-ALL"
    } else if domain.pass_bits == 0 {
        "FAILS-FOR-ALL"
    } else {
        "DEPENDS"
    };
    format!(
        "mode=OVER-VALUES outcome={label} domain={:?} classes={} applicable_bits={:#x} pass_bits={:#x} fail_bits={failed:#x} coverage=exact_partition reason={reason}",
        domain.fields, domain.encodings, domain.applicable_bits, domain.pass_bits,
    )
}

pub(super) fn category(domain: Projection, conditional: bool) -> Option<u8> {
    let failing = domain.applicable_bits & !domain.pass_bits;
    if failing == 0 {
        return None;
    }
    let universe = u64::MAX >> (64 - domain.encodings);
    Some(if failing == universe {
        if conditional { 2 } else { 1 }
    } else {
        4
    })
}

#[cfg(test)]
mod tests {
    use super::super::{Frame, Summary};
    use super::*;

    #[test]
    fn memory_lowering_report_keeps_the_exact_warning_and_opcode_domain() {
        let at = At { queue: 0, submit: 2, seq: 3, packet: 0x1000 };
        let words = [0xe200_0000, 0x8000_0000, 0xbf81_0000];
        let code = rdna::decode_native_program(&words).unwrap();
        let plan = rdna::analysis::analyze(&code, 4, 0);
        let mut scope = Scope::default();
        memory_and_sampler_checks(&mut scope, at, 0, &code, Stage::Compute, Some(&plan), None);
        let mut report = String::new();
        scope.canonical(&Frame::new(0));
        scope.report(0, &mut report, &mut Summary::default());
        assert!(report.contains("check=site.2eb0448bf6a7.1 "), "{report}");
        assert!(report.contains("mode=EXACT outcome=FAIL reason=buffer_formatted_load_d16_unsupported"), "{report}");
        assert!(report.contains("domain=\"MUBUF.OP 128..191\""), "{report}");
        assert!(report.contains("visited_unregistered=0"), "{report}");
    }

    #[test]
    fn rdna_replay_report_keeps_exact_and_projected_occurrences() {
        let at = At {
            queue: 0,
            submit: 2,
            seq: 3,
            packet: 0x1000,
        };
        let next = At {
            seq: 4,
            packet: 0x1004,
            ..at
        };
        let code = [0xf800_00df, 0, 0xbf81_0000];
        let instructions = rdna::decode_native_program(&code).unwrap();
        let mut scope = Scope::default();
        for at in [at, next] {
            program_words(&mut scope, at, 0, &code);
        }
        assert_eq!(
            scope
                .rdna_programs
                .entries
                .values()
                .map(Vec::len)
                .sum::<usize>(),
            1
        );
        position_layout(&mut scope, at, 0, &instructions, None, &Offer::default());
        position_layout(
            &mut scope,
            next,
            0,
            &instructions,
            Some(1 << 21 | 1 << 18),
            &Offer::default(),
        );
        let mut text = String::new();
        scope.canonical(&Frame::new(0));
        scope.report(0, &mut text, &mut Summary::default());
        assert_eq!(text.matches("check=site.9e36f12e0ee0.1 ").count(), 4);
        assert_eq!(text.matches("check=site.7c0715457389.1 ").count(), 2);
        assert!(
            text.contains("mode=EXACT outcome=FAIL reason=vs_out_device:shaderOutputLayer"),
            "{text}"
        );
        assert!(
            text.contains("mode=OVER-VALUES outcome=FAILS-FOR-ALL domain=\"PA_CL_VS_OUT_CNTL"),
            "{text}"
        );
        assert!(
            text.contains("rule=site.7c0715457389.1 stand_in=V source="),
            "{text}"
        );
        assert!(text.contains("visited_unregistered=0"), "{text}");
    }
}
