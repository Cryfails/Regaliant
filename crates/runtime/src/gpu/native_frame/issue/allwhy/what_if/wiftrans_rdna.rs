//! Bridge between the replay report and the RDNA translator's visitors.

use super::{Outcome, Scope, wiftrans};
use crate::gpu::native_frame::compute::{At, content_hash};
use rdna::analysis::{Plan, Seeds};
use rdna::translate::{
    SgFrame, Spec, Stage,
    floatmode::FloatMode,
    posexport::Offer,
    what_if::{self, Bounded, Masked, NativePredicate, OpcodeDomain, OpcodeSet, Projection, Verdict, Visit},
};
use std::{collections::HashMap, sync::Arc};

pub(crate) fn record(scope: &mut Scope, at: At, part: u8, check: Visit) {
    let outcome = match check.verdict {
        Verdict::Exact(pass) => Outcome::Exact(pass),
        Verdict::Native(check) => Outcome::RdnaNative(check),
        Verdict::Opcodes(domain) => Outcome::RdnaOpcodes(domain),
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
    analysis: HashMap<(u16, u16, Seeds), (Arc<Plan>, Arc<[Visit]>)>,
    vgprs: Option<Arc<[Visit]>>,
    wave_or: Vec<(Spec, SgFrame, Arc<[Visit]>)>,
    pops_instructions: [Option<Arc<[Visit]>>; 3],
    pops: Vec<(Spec, Arc<[Visit]>, Option<u32>)>,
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
            analysis: HashMap::new(),
            vgprs: None,
            wave_or: Vec::new(),
            pops_instructions: [None, None, None],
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

pub(crate) fn analysis(
    scope: &mut Scope, at: At, part: u8, words: &[u32], code: &[rdna::Inst],
    user_sgprs: u16, user_base: u16, seeds: Seeds,
) -> Arc<Plan> {
    let program = scope.rdna_programs.program(words);
    let (plan, rows) = program.analysis.entry((user_sgprs, user_base, seeds)).or_insert_with(|| {
        let mut rows = Vec::new();
        let plan = what_if::pops_checks::analyze(code, user_sgprs, user_base, &seeds, |row| rows.push(row));
        (Arc::new(plan), rows.into())
    });
    let (plan, rows) = (Arc::clone(plan), Arc::clone(rows));
    for &row in rows.iter() {
        record(scope, at, part, row);
    }
    plan
}

pub(crate) fn vgprs(scope: &mut Scope, at: At, part: u8, words: &[u32], insts: &[rdna::Inst]) {
    let program = scope.rdna_programs.program(words);
    let rows = Arc::clone(program.vgprs.get_or_insert_with(|| {
        let mut rows = Vec::new();
        rdna::vgprs::what_if_bounded(insts, |row| rows.push(row));
        rdna::vgprs::what_if_opcodes(insts, |row| rows.push(row));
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
    let family = match stage {
        Stage::Vertex => 0,
        Stage::Fragment => 1,
        Stage::Compute => 2,
    };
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
    control: Option<u32>,
) {
    let program = scope.rdna_programs.program(words);
    let (rows, required) = if let Some((_, rows, required)) = program.pops.iter().find(|(key, _, _)| key == spec) {
        (Arc::clone(rows), *required)
    } else {
        let mut rows = Vec::new();
        let required = what_if::pops_protocol(insts, spec, |row| rows.push(row));
        let rows: Arc<[Visit]> = rows.into();
        program.pops.push((spec.clone(), Arc::clone(&rows), required));
        (rows, required)
    };
    for &row in rows.iter() {
        record(scope, at, part, row);
    }
    if let Some(required) = required {
        what_if::pops_delivery(required, control, |row| record(scope, at, part, row));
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
        let outcome = match row.verdict {
            Verdict::Exact(pass) => Outcome::Selector {
                taken: pass,
                route: "wave_or_proof",
            },
            Verdict::Native(check) => Outcome::RdnaWaveProof(check),
            Verdict::Projected(domain) => Outcome::RdnaWaveProjection(domain),
            Verdict::Masked(domain) => Outcome::RdnaWaveMasked(domain),
            Verdict::Residual(reason) => Outcome::Unresolved(reason),
            _ => unreachable!("wave-OR visit has no other outcomes"),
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

pub(crate) fn semantics(scope: &mut Scope, at: At, part: u8, outputs: Option<&[u32]>, inputs: Option<&[u32]>) {
    what_if::semantic_inputs(outputs, inputs, |row| record(scope, at, part, row));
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

pub(crate) fn sampler_checks(
    scope: &mut Scope,
    at: At,
    part: u8,
    code: &[rdna::Inst],
    stage: Stage,
    plan: Option<&rdna::analysis::Plan>,
    spec: Option<&Spec>,
) {
    what_if::sampler_checks(code, stage, plan, spec, |row| record(scope, at, part, row));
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

pub(super) fn describe_native(check: NativePredicate, reason: &str) -> String {
    use std::fmt::Write;
    let label = if check.passed() { "PASS" } else { "FAIL" };
    let mut text = if check.uniform_domain() {
        format!(
            "mode=OVER-VALUES outcome=PASSES-FOR-ALL native_predicate=true coverage=proved_program_structure assumption={:?} domain={:?} reason={reason}",
            check.assumption().unwrap_or("-"), check.program_structure().unwrap_or("-"),
        )
    } else {
        match check.assumption() {
            Some(proof) => format!("mode=ASSUMED({proof}) outcome={label} native_predicate=true reason={reason}"),
            None => format!("mode=EXACT outcome={label} native_predicate=true reason={reason}"),
        }
    };
    if let Some(id) = check.branch_id() {
        let _ = write!(text, " branch_id={id} branch_outcome={label}");
    }
    if !check.uniform_domain() && let Some(structure) = check.program_structure() {
        let _ = write!(text, " structure={structure}");
    }
    text
}

pub(super) fn describe_opcodes(domain: &OpcodeDomain, reason: &str) -> String {
    let ranges = |set: &OpcodeSet| {
        use std::fmt::Write;
        let has = |n: u16| set[usize::from(n / 64)] & (1 << (n % 64)) != 0;
        let mut text = String::new();
        let mut n = 0;
        while n < domain.encodings {
            if !has(n) {
                n += 1;
                continue;
            }
            let first = n;
            n += 1;
            while n < domain.encodings && has(n) {
                n += 1;
            }
            if !text.is_empty() {
                text.push(',');
            }
            let _ = write!(text, "{first:#x}");
            if n - 1 != first {
                let _ = write!(text, "..={:#x}", n - 1);
            }
        }
        if text.is_empty() { "-".into() } else { text }
    };
    let pass = ranges(&domain.pass);
    let fail = ranges(&domain.fail);
    let label = match (pass.as_str(), fail.as_str()) {
        ("-", "-") => "N/A",
        ("-", _) => "FAILS-FOR-ALL",
        (_, "-") => "PASSES-FOR-ALL",
        _ => "DEPENDS",
    };
    format!(
        "mode=OVER-VALUES outcome={label} domain={}:0..={:#x} path={} held={:?} coverage=applicable_opcodes pass={pass} fail={fail} reason={reason}",
        domain.format, domain.encodings - 1, domain.path, domain.held,
    )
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

    #[test]
    fn native_predicate_report_keeps_reused_analysis_and_the_proved_pops_domain() {
        use crate::gpu::native_frame::stagedecode::{DeviceFacts, common_spec_of};
        let at = At { queue: 0, submit: 1, seq: 1, packet: 0x1000 };
        let next = At { seq: 2, packet: 0x1004, ..at };
        let third = At { seq: 3, packet: 0x1008, ..at };
        let mut scope = Scope::default();
        // s_load_dword s8, s[0:1], 0. Only the proved user-data pair changes.
        let words = [0xf400_0200, u32::from(rdna::OP_NULL) << 25, 0xbf81_0000];
        let code = rdna::decode_native_program(&words).unwrap();
        let analyze = |scope: &mut Scope, site, users| {
            analysis(scope, site, 0, &words, &code, users, 0, Seeds::default())
        };
        let good = analyze(&mut scope, at, 2);
        let bad = analyze(&mut scope, next, 0);
        let reused = analyze(&mut scope, third, 2);
        assert!(good.errors.is_empty());
        assert_eq!(bad.errors.len(), 1);
        assert!(Arc::ptr_eq(&good, &reused));

        let words = [0xbf9e_0000];
        let code = rdna::decode_native_program(&words).unwrap();
        let spec = common_spec_of(&DeviceFacts::default(), Stage::Fragment);
        pops_protocol(&mut scope, at, 1, &words, &code, &spec, None);

        let mut report = String::new();
        scope.canonical(&Frame::new(0));
        scope.report(0, &mut report, &mut Summary::default());
        let templates = |id: &'static str| {
            report.lines().filter(move |row| row.starts_with(id)).map(|row| {
                let id = row.split_ascii_whitespace().find(|word| word.starts_with("template=")).unwrap();
                report.lines().find(|line| line.strip_prefix(id).is_some_and(|rest| rest.starts_with(' '))).unwrap()
            })
        };
        assert_eq!(templates("check=site.2f1b0ac324d6.1 ").filter(|l| l.contains("outcome=PASS")).count(), 2);
        assert_eq!(templates("check=site.2f1b0ac324d6.1 ").filter(|l| l.contains("outcome=FAIL")).count(), 1);
        assert!(templates("check=site.c46f020341c4.1 ").any(|line| {
            line.contains("outcome=PASSES-FOR-ALL native_predicate=true")
                && line.contains("USER_SGPR_and_USER_SGPR_MSB_cover_0..63")
        }), "{report}");
        assert!(report.contains("visited_unregistered=0"), "{report}");
    }

}
