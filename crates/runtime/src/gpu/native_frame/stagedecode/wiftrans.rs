//! Replay-only stage checks. Read at command entry, before any canonical writes.

use super::*;
use super::field_seal::{Field, replay_field};
use std::cell::Cell;

mod spec_domain;
#[cfg(test)]
pub(crate) use spec_domain::mrt_seal_fixtures;
mod writer_domain;
use crate::gpu::native_pass::direct::{capture, store_id};
use crate::gpu::native_frame::{
    compute::At,
    issue::{
        allwhy::what_if::{
            On, Outcome, Policy, Scope, wiftrans_rdna,
            wiftrans::{Check, Translation, TranslationRoute, finite, graphics_header, graphics_plan_domain, graphics_translation, record, record_stage},
            wiftrans_stage as sites,
        },
        seam::BookRef,
    },
    regs::Space,
};

#[allow(clippy::too_many_arguments)]
fn record_site(
    scope: &mut Scope,
    at: At,
    check: Check,
    site: sites::Site,
    part: u8,
    outcome: Outcome,
    value: Option<u64>,
    reason: &'static str,
) {
    record(scope, at, check, part, outcome, value, reason);
    record(scope, at, Check::Site(site), part, outcome, value, reason);
    let exit = match site {
        sites::PIXEL_POS => sites::PS_POS_EXIT,
        sites::PIXEL_COVERAGE => sites::PS_COVERAGE_EXIT,
        sites::PIXEL_ENABLE => sites::PS_ENABLE_EXIT,
        sites::PIXEL_COUNT => sites::PS_COUNT_EXIT,
        sites::PIXEL_CONTROL => sites::PS_CONTROL_EXIT,
        sites::PIXEL_OFFSET => sites::PS_OFFSET_EXIT,
        sites::PIXEL_WRAP => sites::PS_WRAP_EXIT,
        sites::VERTEX_LEGACY => sites::LEGACY_EXIT,
        _ => return,
    };
    record(scope, at, Check::Site(exit), part, outcome, value, reason);
}

fn visit_source(
    scope: &mut Scope,
    at: At,
    site: sites::Site,
    part: u8,
    outcome: Outcome,
    value: Option<u64>,
    reason: &'static str,
) {
    record(scope, at, Check::Site(site), part, outcome, value, reason);
}

fn context(regs: &Regs, addr: u32) -> Option<u32> {
    regs.proven_addr(addr).then(|| targets::ctx(regs, addr))
}

pub(super) fn seal_pixel_partitions<C: Census>(
    stages: &NativeStages<C>, regs: &Regs, at: At, run: rdna::seal::Run, batch: &mut rdna::seal::WitnessBatch,
) {
    let mut record = |trial: &Regs, inputs| {
        // Each partition is a hypothetical register-plan consumption. It
        // can stop at an earlier native guard and never enters translation.
        let _ = stages.adopt_pixel_registers::<false, false, _, _>(
            trial, crate::gpu::offer_modes::current(),
            &mut rdna::seal::Evaluation::off(), &mut rdna::seal::Evaluation::off(),
            pixel_seal::RecordPixel {
                batch: |record: &mut dyn FnMut(&mut rdna::seal::WitnessBatch)| record(batch),
                run: Some(run), at, inputs,
                barycentric: stages.device.barycentric, next_control: 0,
            },
            native_pixel_interface, |_, info| native_mrt_class(info), pixel_pops, |_, _, _| {}, || false,
        );
    };
    let exact = spec_domain::exact_pixel_prefix(regs);
    if matches!(exact, pixel_seal::Inputs::ExactPrefix { mode: true, .. }) {
        record(regs, exact);
    }
    spec_domain::pixel_partitions(regs, |trial, guard, representative| {
        record(trial, pixel_seal::Inputs::Partition { guard, representative });
    });
}

fn masked(word: Option<u32>, mask: u32, expected: u32) -> Outcome {
    if mask == 0 {
        Outcome::Exact(true)
    } else {
        word.map_or(Outcome::MaskEqual { mask, expected }, |word| {
            Outcome::Exact(word & mask == expected)
        })
    }
}

fn field_values(encodings: u8, mut passes: impl FnMut(u32) -> bool) -> Outcome {
    let mut pass_bits = 0;
    for value in 0..encodings {
        if passes(u32::from(value)) {
            pass_bits |= 1u64 << value;
        }
    }
    Outcome::Finite { encodings, pass_bits }
}

fn interface(
    regs: &Regs,
    pins: &[Pin],
    choices: &[Choice],
    per_sample: bool,
    part: u8,
    at: At,
    scope: &mut Scope,
) {
    let free = pixel_free_fields(per_sample);
    let proved = pins.iter().all(|pin| regs.proven_addr(pin.addr))
        && choices.iter().all(|choice| regs.proven_addr(choice.addr));
    let (site, exit) = if part == 0 {
        (sites::VS_IFACE, sites::VS_IFACE_EXIT)
    } else {
        (sites::PS_IFACE, sites::PS_IFACE_EXIT)
    };
    if proved {
        // Survey only. The native register guard credits the adopted interface.
        let refusal = iface_refusal_free(regs, pins, choices, free);
        let decision = predicate::interface_visit(refusal, part == 0);
        record_stage(scope, at, part, decision, None, refusal.unwrap_or("-"));
    } else {
        let outcome = interface_domain(regs, pins, choices, free);
        for site in [site, exit] {
            visit_source(scope, at, site, part, outcome, None, "-");
        }
    }
    for pin in pins {
        let known = regs
            .proven_addr(pin.addr)
            .then(|| iface_read(regs, pin.sp, pin.addr));
        let mask = pin_mask(pin, free);
        let field = |word| Field::Pin { word, mask, want: pin.want };
        let outcome = if let Some(word) = known {
            Outcome::Exact(replay_field(scope, at, field(word), false))
        } else {
            let pass = replay_field(scope, at, field(pin.want), true);
            let other = replay_field(scope, at, field(pin.want ^ mask), true);
            if pass == other { Outcome::Exact(pass) } else { masked(None, mask, pin.want & mask) }
        };
        record(
            scope,
            at,
            Check::Pin,
            part,
            outcome,
            Some(u64::from(pin.addr)),
            pin.refusal,
        );
    }
    for choice in choices {
        let known = regs
            .proven_addr(choice.addr)
            .then(|| (iface_read(regs, choice.sp, choice.addr) >> choice.lo) & choice.mask);
        let field = |value| Field::Choice { accepted: choice.values, value };
        let outcome = match (known, u8::try_from(choice.mask + 1)) {
            (Some(value), _) => Outcome::Exact(replay_field(scope, at, field(value), false)),
            (None, Ok(size @ 1..=64)) => field_values(size, |value| replay_field(scope, at, field(value), true)),
            _ => Outcome::Unresolved("interface_choice_domain"),
        };
        record(
            scope,
            at,
            Check::Choice,
            part,
            outcome,
            Some(u64::from(choice.addr)),
            choice.refusal,
        );
    }
}

fn interface_domain(regs: &Regs, pins: &[Pin], choices: &[Choice], free: &[(u32, u32)]) -> Outcome {
    use std::collections::BTreeMap;
    // FIELDS supplies the masks. Prove the projections are independent
    // before multiplying the per-field domains, including shared words.
    let mut inputs = BTreeMap::new();
    let mut disjoint = true;
    let mut fixed_failure = false;
    let mut variable = false;
    let mut note = |address, mask, known: Option<bool>| {
        if let Some(pass) = known {
            fixed_failure |= !pass;
        } else if mask != 0 {
            let read = inputs.entry(address).or_insert(0);
            disjoint &= *read & mask == 0;
            *read |= mask;
            variable = true;
        }
    };
    for pin in pins {
        let mask = pin_mask(pin, free);
        let known = regs
            .proven_addr(pin.addr)
            .then(|| predicate::pin(pin, mask, iface_read(regs, pin.sp, pin.addr)).passes());
        note(pin.addr, mask, known);
    }
    for choice in choices {
        let known = regs
            .proven_addr(choice.addr)
            .then(|| !choice_refused(regs, choice));
        note(choice.addr, choice.mask << choice.lo, known);
    }
    if fixed_failure || disjoint {
        Outcome::InterfaceDomain {
            success_possible: !fixed_failure,
            failure_possible: fixed_failure || variable,
        }
    } else {
        Outcome::Unresolved("interface_constraints_overlap_unpartitioned")
    }
}

fn samples(regs: &Regs, at: At, scope: &mut Scope) -> Option<bool> {
    let aa = surveyed_context(regs, 0x28be0, at, scope).map(|word| word & 7);
    let iter = surveyed_context(regs, 0x28804, at, scope).map(|word| word >> 4 & 7);
    let field = |raster, shader| Field::SampleMode(super::super::msaa::pixel_mode_fields(raster, || shader, 0));
    if let Some((aa, iter)) = aa.zip(iter) {
        let pass = field_seal::native_field(field(aa, iter));
        let outcome = Outcome::Exact(pass);
        let value = Some(u64::from(aa * 8 + iter));
        record(scope, at, Check::SampleMode, 1, outcome, value, "-");
        for site in [sites::SURVEY_SAMPLE, sites::PS_SAMPLE] {
            visit_source(scope, at, site, 1, outcome, value, "-");
        }
        return Some(pass);
    }
    // Mesa gfx103 PA_SC_AA_CONFIG.MSAA_NUM_SAMPLES and DB_EQAA.PS_ITER_SAMPLES
    // are independent three-bit fields. The same production decode evaluates
    // each feasible pair, including encodings the native mode cannot use.
    // The held answer and the per-pair survey are used to describe the
    // partition. The native stage plan selects its own mode when it is built.
    let held_mode = survey_sample_mode(regs);
    let mut candidate = regs.clone();
    let write_field = |regs: &mut Regs, addr: u32, mask: u32, value: u32| {
        let (space, index) = Regs::resolve(addr).unwrap();
        let other = targets::ctx(regs, addr) & !mask;
        regs.set(space, index, other | value);
    };
    let mut feasible = 0;
    let mut pass_bits = 0;
    for raster in 0..8 {
        for shader in 0..8 {
            if aa.is_none_or(|aa| aa == raster) && iter.is_none_or(|iter| iter == shader) {
                let bit = 1u64 << (raster * 8 + shader);
                feasible |= bit;
                let native = field_seal::native_field(field(raster, shader));
                let mode = if let Some(held) = held_mode {
                    held
                } else {
                    if aa.is_none() { write_field(&mut candidate, 0x28be0, 7, raster); }
                    if iter.is_none() { write_field(&mut candidate, 0x28804, 7 << 4, shader << 4); }
                    survey_sample_mode(&candidate).expect("both sample mode fields now supplied")
                };
                debug_assert_eq!(native, mode);
                if mode {
                    pass_bits |= bit;
                }
            }
        }
    }
    let outcome = Outcome::SampleModes {
        feasible,
        pass_bits,
    };
    record(scope, at, Check::SampleMode, 1, outcome, None, "-");
    for site in [
        sites::SURVEY_SAMPLE,
        sites::SURVEY_SAMPLE_APPLIES,
        sites::PS_SAMPLE,
    ] {
        visit_source(scope, at, site, 1, outcome, None, "-");
    }
    if pass_bits == 0 {
        Some(false)
    } else if pass_bits == feasible {
        Some(true)
    } else {
        None
    }
}

fn pixel_interface(regs: &Regs, at: At, scope: &mut Scope, per_sample: bool) {
    let f = folded();
    interface(regs, &f.pixel, &f.pixel_choices, per_sample, 1, at, scope);
    let pos = context(regs, SPI_BARYC_CNTL);
    let coverage = context(regs, SPI_PS_INPUT_ADDR);
    let position = match (per_sample, pos) {
        (true, Some(word)) => Outcome::Exact(replay_field(scope, at, Field::SamplePosition(word), false)),
        (true, None) => field_values(4, |field| replay_field(scope, at, Field::SamplePosition(field << 16), true)),
        _ => Outcome::NotApplicable("not_per_sample"),
    };
    let cover = match (per_sample, coverage) {
        (true, Some(word)) => Outcome::Exact(replay_field(scope, at, Field::SampleCoverage(word), false)),
        (true, None) => field_values(2, |field| replay_field(scope, at, Field::SampleCoverage(field << 14), true)),
        _ => Outcome::NotApplicable("not_per_sample"),
    };
    record_site(scope, at, Check::SamplePosition, sites::PIXEL_POS, 0, position,
        pos.map(u64::from), "ps_per_sample_pos_float_location");
    record_site(scope, at, Check::SampleCoverage, sites::PIXEL_COVERAGE, 0, cover,
        coverage.map(u64::from), "ps_per_sample_coverage");
}

fn surveyed_context(regs: &Regs, addr: u32, at: At, scope: &mut Scope) -> Option<u32> {
    let word = close_seal::replay_context(scope, at, close_seal::CONTEXT, regs, addr);
    let decision = predicate::context_proof_visit(word.is_some(), addr);
    record_stage(
        scope,
        at,
        1,
        decision,
        Some(addr.into()),
        "stage_context_register_unproved",
    );
    if !decision.passes() {
        record(
            scope,
            at,
            Check::Site(sites::SURVEY_REG_PROOF),
            1,
            Outcome::Assumed {
                pass: true,
                proof: "stage_context_register_proven",
            },
            Some(addr.into()),
            "-",
        );
    }
    word
}

fn pixel_registers(regs: &Regs, barycentric: bool, at: At, scope: &mut Scope) {
    let mode = samples(regs, at, scope);
    let sample_applies = predicate::survey_sample_applies(mode).passes();
    visit_source(scope, at, sites::SURVEY_SAMPLE_APPLIES, 1, Outcome::Exact(sample_applies), None, "-");
    match if sample_applies { mode } else { Some(false) } {
        Some(per_sample) => pixel_interface(regs, at, scope, per_sample),
        None => {
            scope.guarded(at, "pixel_mode!=PerSample", |scope| {
                pixel_interface(regs, at, scope, false)
            });
            scope.guarded(at, "pixel_mode==PerSample", |scope| {
                pixel_interface(regs, at, scope, true)
            });
        }
    }
    let enabled = context(regs, SPI_PS_INPUT_ENA);
    let layout = context(regs, SPI_PS_INPUT_ADDR);
    if let Some((a, b)) = enabled.zip(layout) {
        let pass = replay_field(scope, at, Field::InputEnable(a, b), false);
        record_site(
            scope, at, Check::InputEnable, sites::PIXEL_ENABLE, 0, Outcome::Exact(pass),
            Some(u64::from(a) << 32 | u64::from(b)),
            "ps_input_ena",
        );
    } else {
        // Preserve a proved word. Equality and any differing bit exhaust
        // the unread word's two outcomes under the native comparison.
        let fixed = enabled.or(layout).unwrap_or(0);
        let equal = replay_field(scope, at, Field::InputEnable(fixed, fixed), true);
        let (a, b) = if enabled.is_some() { (fixed, fixed ^ 1) } else { (fixed ^ 1, fixed) };
        let unequal = replay_field(scope, at, Field::InputEnable(a, b), true);
        let enable = enabled
            .or(layout)
            .map_or(Outcome::WordEquality, |expected| Outcome::MaskEqual {
                mask: u32::MAX,
                expected,
            });
        let enable = if equal == unequal { Outcome::Exact(equal) } else { enable };
        record_site(
            scope,
            at,
            Check::InputEnable,
            sites::PIXEL_ENABLE,
            0,
            enable,
            None,
            "ps_input_ena",
        );
    }
    let col = context(regs, SPI_SHADER_COL_FORMAT);
    for slot in 0..8 {
        if let Some(word) = col {
            record_stage(
                scope,
                at,
                slot,
                predicate::export_format(word, u32::from(slot)),
                Some(u64::from(word >> (4 * slot) & 15)),
                "spi_col_format",
            );
            continue;
        }
        let outcome = finite(None, 16, |field| !pixel_export_bad(field, 0));
        record_site(
            scope,
            at,
            Check::ExportFormat,
            sites::PIXEL_EXPORT,
            slot,
            outcome,
            None,
            "spi_col_format",
        );
    }
    if col.is_none() {
        // The eight independent nibbles each use the same sourced 16-value
        // domain above. Their conjunction has two outcome classes: all
        // accepted, or at least one refused. Run a complete word from each
        // class through the production gate, including a refusal in slot 7.
        let (mut passes, mut fails) = (false, false);
        for (word, guard) in [(0, "all_mrt_formats_accepted"), (10 << 28, "any_mrt_format_refused")] {
            scope.guarded(at, guard, |scope| {
                let refused = predicate::export_formats_refused::<true>(word, |part, visit, value| {
                    record_stage(scope, at, part, visit, value, "spi_col_format");
                });
                passes |= !refused;
                fails |= refused;
            });
        }
        visit_source(scope, at, sites::PS_EXPORT_EXIT, 0, Outcome::StageSpecDomain { passes, fails }, None,
            "spi_col_format_word_partition");
    }
    let count = surveyed_context(regs, SPI_PS_IN_CONTROL, at, scope).map(|word| word & 63);
    if let Some(count) = count {
        let pass = field_seal::native_field(Field::InputCount(count));
        record_site(
            scope, at, Check::InputCount, sites::PIXEL_COUNT, 0, Outcome::Exact(pass),
            Some(count.into()),
            "ps_in_control_count",
        );
    } else {
        let outcome = field_values(64, |field| field_seal::native_field(Field::InputCount(field)));
        for site in [sites::SURVEY_INPUT_COUNT, sites::SURVEY_COUNT_EXIT] {
            visit_source(scope, at, site, 1, outcome, None, "ps_in_control_count");
        }
        record_site(
            scope,
            at,
            Check::InputCount,
            sites::PIXEL_COUNT,
            0,
            outcome,
            None,
            "ps_in_control_count",
        );
    }
    let survey_wrap = predicate::survey_barycentric(barycentric).passes();
    visit_source(
        scope,
        at,
        sites::SURVEY_BARYCENTRIC,
        1,
        Outcome::Selector {
            taken: survey_wrap,
            route: "survey_wrap_checks",
        },
        None,
        "-",
    );
    match count {
        Some(n) => {
            for slot in 0..32 {
                if n > 32 || u32::from(slot) >= n {
                    record_site(
                        scope,
                        at,
                        Check::InputBits,
                        sites::PIXEL_CONTROL,
                        slot,
                        Outcome::NotApplicable("not_declared_interpolant"),
                        None,
                        "ps_input_control_bits",
                    );
                } else {
                    interpolant(regs, !survey_wrap, at, slot, scope);
                }
            }
        }
        None => scope.guarded(at, "slot < NUM_INTERP && NUM_INTERP <= 32", |scope| {
            for slot in 0..32 {
                interpolant(regs, !survey_wrap, at, slot, scope);
            }
        }),
    }
}

fn interpolant(regs: &Regs, barycentric: bool, at: At, slot: u8, scope: &mut Scope) {
    let word = context(regs, SPI_PS_INPUT_CNTL_0 + 4 * u32::from(slot));
    let mask = folded().cntl_mask;
    if !barycentric {
        if let Some(word) = word {
            // Eligibility here describes the survey. The native stage
            // consumes the control-bit, offset and wrap guards separately.
            if let Some(pass) = predicate::survey_wrap(word, mask) {
                visit_source(scope, at, sites::SURVEY_WRAP_INPUT, slot, Outcome::Exact(pass), Some(word.into()), translate::CYL_WRAP_UNOFFERED);
            } else {
                visit_source(scope, at, sites::SURVEY_WRAP_INPUT, slot, Outcome::NotApplicable("invalid_interpolant"),
                    Some(word.into()), translate::CYL_WRAP_UNOFFERED);
            }
        } else {
            // gfx103 SPI_PS_INPUT_CNTL has six OFFSET bits, one FLAT_SHADE
            // bit and four CYL_WRAP bits. After the native validity checks,
            // constants and flat inputs cannot wrap. For every other valid
            // input only zero versus nonzero CYL_WRAP affects this decision.
            for (representative, guard) in [
                (0x20, "valid_control && OFFSET==32"),
                (1 << 10, "valid_control && OFFSET<32 && FLAT_SHADE==1"),
                (0, "valid_control && OFFSET<32 && FLAT_SHADE==0 && CYL_WRAP==0"),
                (1 << 13, "valid_control && OFFSET<32 && FLAT_SHADE==0 && CYL_WRAP!=0"),
            ] {
                scope.guarded(at, guard, |scope| {
                    if let Some(pass) = predicate::survey_wrap(representative, mask) {
                        visit_source(scope, at, sites::SURVEY_WRAP_INPUT, slot, Outcome::Exact(pass), Some(representative.into()), translate::CYL_WRAP_UNOFFERED);
                    }
                });
            }
        }
    }
    if let Some(word) = word {
        let bits = field_seal::native_field(Field::InputBits(word, mask));
        let offset = field_seal::native_field(Field::InputOffset(word));
        record_site(scope, at, Check::InputBits, sites::PIXEL_CONTROL, slot, Outcome::Exact(bits),
            Some(word.into()), "ps_input_control_bits");
        record_site(scope, at, Check::InputOffset, sites::PIXEL_OFFSET, slot, Outcome::Exact(offset),
            Some(word.into()), "ps_input_offset");
        if bits && offset {
            let wrap = field_seal::native_field(Field::InputWrap { barycentric, needed: pixel_input_wrap(word) != 0 });
            record_site(scope, at, Check::InputWrap, sites::PIXEL_WRAP, slot, Outcome::Exact(wrap),
                Some(word.into()), translate::CYL_WRAP_UNOFFERED);
            return;
        }
    } else {
        let clear = field_seal::native_field(Field::InputBits(0, mask));
        let set = field_seal::native_field(Field::InputBits(mask, mask));
        record_site(
            scope,
            at,
            Check::InputBits,
            sites::PIXEL_CONTROL,
            slot,
            if clear == set { Outcome::Exact(clear) } else { masked(None, mask, 0) },
            None,
            "ps_input_control_bits",
        );
        for (flat, guard) in [(0, "FLAT_SHADE==0"), (1, "FLAT_SHADE==1")] {
            scope.guarded(at, guard, |scope| {
                let outcome = field_values(64, |offset| {
                    field_seal::native_field(Field::InputOffset(offset | flat << 10))
                });
                record_site(
                    scope,
                    at,
                    Check::InputOffset,
                    sites::PIXEL_OFFSET,
                    slot,
                    outcome,
                    None,
                    "ps_input_offset",
                );
            });
        }
    }
    let wrap = match (barycentric, word) {
        (true, _) => Outcome::NotApplicable("barycentrics_offered"),
        (false, Some(word)) if !pixel_control_valid(word, mask) || pixel_input_offset_bad(word) => {
            Outcome::NotApplicable("invalid_interpolant")
        }
        (false, Some(word)) => Outcome::Exact(pixel_wrap_supported(
            barycentric,
            pixel_input_wrap(word) != 0,
        )),
        (false, None) => {
            scope.guarded(at, "valid_control && OFFSET<32 && FLAT_SHADE==0", |scope| {
                let outcome = field_values(16, |wrap| {
                    field_seal::native_field(Field::InputWrap { barycentric, needed: pixel_input_wrap(wrap << 13) != 0 })
                });
                record_site(
                    scope,
                    at,
                    Check::InputWrap,
                    sites::PIXEL_WRAP,
                    slot,
                    outcome,
                    None,
                    translate::CYL_WRAP_UNOFFERED,
                );
            });
            scope.guarded(
                at,
                "valid_control && (OFFSET==32 || FLAT_SHADE==1)",
                |scope| {
                    record_site(
                        scope,
                        at,
                        Check::InputWrap,
                        sites::PIXEL_WRAP,
                        slot,
                        Outcome::Exact(true),
                        None,
                        translate::CYL_WRAP_UNOFFERED,
                    );
                },
            );
            return;
        }
    };
    record_site(
        scope,
        at,
        Check::InputWrap,
        sites::PIXEL_WRAP,
        slot,
        wrap,
        word.map(u64::from),
        translate::CYL_WRAP_UNOFFERED,
    );
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use super::super::object_fixture::{Header, ShaderFixture};
    use crate::gpu::native_frame::{
        compute::Verdict,
        images::NoDiag,
        issue::{
            allwhy::{ParityFixture, ReplayDiagnostics, check_parity, what_if::Policy},
            seam::fakes::{NoImages, OneRun},
        },
        prtpics::policy::Policy as Pictures,
    };
    use crate::hle::libs::agc_cmd::op;

    const AT: At = At {
        queue: 0,
        submit: 1,
        seq: 1,
        packet: 0x2000,
    };
    const ADDR: u64 = 0x1000;

    #[test]
    fn stage_register_domain_retains_fixed_words_and_witnesses_conditional_lowering() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let words = [0xbf81_0000u32]; // RDNA2 SOPP S_ENDPGM.
        let arena = OneRun { base: ADDR, bytes: words[0].to_le_bytes().to_vec(), save_holes: Vec::new() };
        let mem = StageMem { arena: &arena, images: &NoImages, sub: None, shaders: None };
        let stages: ShaderFixture<NoDiag> = ShaderFixture::new(ADDR, &[END_PGM], Header::Registered, DeviceFacts::default());
        let mut regs = iface_baseline();
        regs.set(Space::Sh, ES_PGM_LO, (ADDR >> 8) as u32);
        regs.set(Space::Sh, PS_PGM_LO, (ADDR >> 8) as u32);

        let mut exact = Scope::default();
        stages.what_if_stages(AT, &regs, &mem, false, None, &mut exact);
        assert!(exact.shader_test_rows(AT, Check::Translation).any(|(part, result, _)| {
            part == 1 && result == Outcome::Exact(true)
        }));

        // Missing colour-format nibbles include the admitted set and the
        // reserved set. The low-numbered unknown field must not hide an
        // exact refusal in a different, higher-numbered interpolant slot.
        regs.unprove_addr(SPI_SHADER_COL_FORMAT);
        let mut conditional = Scope::default();
        stages.what_if_stages(AT, &regs, &mem, false, None, &mut conditional);
        assert!(conditional.shader_test_rows(AT, Check::StageSpec).any(|(part, result, _)| {
            part == 1 && result == (Outcome::InterfaceDomain { success_possible: true, failure_possible: true })
        }));
        assert!(conditional.shader_test_rows(AT, Check::Translation).any(|(part, result, _)| {
            part == 1 && result == (Outcome::Assumed { pass: true, proof: TYPED_SPEC_PROOF })
        }));
        assert!(!regs.proven_addr(SPI_SHADER_COL_FORMAT));
        regs.write_by_addr(SPI_PS_IN_CONTROL, 32);
        regs.write_by_addr(SPI_PS_INPUT_CNTL_0 + 31 * 4, 0x21);
        let (domain, candidate) = spec_domain::domain(&stages, &regs, false, None);
        assert_eq!(domain, Outcome::InterfaceDomain { success_possible: false, failure_possible: true });
        assert!(candidate.is_none());
    }

    #[test]
    pub(crate) fn program_byte_sample_uses_command_version_or_actual_run_all_view() {
        struct Versions { raw: OneRun, version: Option<u32> }
        impl Arena for Versions {
            fn locate(&self, range: GuestRange) -> Result<BufRef, &'static str> { self.raw.locate(range) }
            fn read(&self, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> { self.raw.read(range, out) }
            fn save_hole(&self, range: GuestRange) -> Option<&str> { (range.base == ADDR).then_some("cpu_rewrote_between_reads") }
            fn save_hole_besides(&self, _: GuestRange, _: &str) -> Option<&str> { None }
            fn cpu_word(&self, sub: u32, addr: u64) -> Option<u32> { (sub == 2 && addr == ADDR).then_some(self.version).flatten() }
        }
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let end = 0xbf81_0000u32;
        let mut arena = Versions {
            raw: OneRun { base: ADDR, bytes: end.to_le_bytes().to_vec(), save_holes: Vec::new() },
            version: Some(end),
        };
        let stages: ShaderFixture<NoDiag> = ShaderFixture::new(ADDR, &[END_PGM], Header::Registered, DeviceFacts::default());
        let mut regs = iface_baseline();
        regs.set(Space::Sh, ES_PGM_LO, (ADDR >> 8) as u32);
        let book = Unrun { run_all: true, ..Default::default() };
        let read = |arena: &Versions, ordinal| {
            let mut scope = Scope::default();
            let mem = StageMem { arena, images: &NoImages, sub: Some(ordinal), shaders: None };
            stages.what_if_stages(AT, &regs, &mem, false, Some(BookRef::Plain(&book)), &mut scope);
            scope.shader_test_rows(AT, Check::ProgramBytes).map(|(_, outcome, _)| outcome).collect::<Vec<_>>()
        };
        assert!(read(&arena, 2).contains(&Outcome::Exact(true)));
        assert!(read(&arena, 3).contains(&Outcome::StageTainted { pass: true, source: "run_all_program_words" }));
        arena.raw.bytes.copy_from_slice(&0xd400_0000u32.to_le_bytes()); // Truncated two-word instruction.
        assert!(read(&arena, 2).contains(&Outcome::Exact(true)));
        assert!(read(&arena, 3).contains(&Outcome::StageTainted { pass: false, source: "run_all_program_words" }));
        arena.raw.bytes.clear();
        assert!(read(&arena, 3).contains(&Outcome::InterfaceDomain { success_possible: true, failure_possible: true }));
    }

    pub(crate) fn audit_stage_register_domain() {
        let stages = NativeStages::<NoDiag>::with_device(false, DeviceFacts::default());
        for (vertex, unknown) in [(true, VGT_SHADER_STAGES_EN), (false, SPI_SHADER_COL_FORMAT)] {
            let mut regs = iface_baseline();
            regs.unprove_addr(unknown);
            let (outcome, witness) = spec_domain::domain(&stages, &regs, vertex, None);
            assert_eq!(outcome, Outcome::InterfaceDomain { success_possible: true, failure_possible: true });
            assert!(witness.is_some());
            assert!(!regs.proven_addr(unknown));
        }
    }

    #[test]
    pub(crate) fn resource_and_scalar_samples_use_retained_words_and_refuse_a_real_gap() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        // s_load_dwordx4 s[4:7], s[0:1], 0; s_load_dword s8, s[0:1], 16;
        // s_waitcnt; buffer_load_dword v1, v0, s[4:7]; v_mov_b32 v2, s8; s_endpgm.
        let words = [0xf408_0100u32, 0xfa00_0000, 0xf400_0200, 0xfa00_0010,
            0xbf8c_c07f, 0xe030_1000, 0x8001_0100, 0x7e04_0208, 0xbf81_0000];
        const DATA: u64 = ADDR + 0x100;
        let mut arena = OneRun { base: ADDR, bytes: vec![0; 0x220], save_holes: Vec::new() };
        let write = |arena: &mut OneRun, base: u64, words: &[u32]| {
            for (i, word) in words.iter().enumerate() {
                let start = (base - ADDR) as usize + i * 4;
                arena.bytes[start..start + 4].copy_from_slice(&word.to_le_bytes());
            }
        };
        write(&mut arena, ADDR, &words);
        write(&mut arena, DATA, &[ADDR as u32 + 0x200, 0, 16, 3 << 28, 47]);
        let stages: ShaderFixture<NoDiag> = ShaderFixture::new(ADDR, &words, Header::Registered, DeviceFacts::default());
        let mut regs = iface_baseline();
        regs.set(Space::Sh, PS_PGM_LO, (ADDR >> 8) as u32);
        regs.set(Space::Sh, PS_RSRC2, 2 << 1);
        regs.set(Space::Sh, PS_USER_DATA, DATA as u32);
        let book = Unrun { run_all: true, ..Default::default() };
        let read = |arena: &dyn Arena| {
            let mut scope = Scope::default();
            let mem = StageMem { arena, images: &NoImages, sub: None, shaders: None };
            stages.what_if_stages(AT, &regs, &mem, false, Some(BookRef::Plain(&book)), &mut scope);
            scope
        };
        let has = |scope: &Scope, check, outcome| scope.shader_test_rows(AT, check)
            .any(|(part, seen, _)| part == 1 && seen == outcome);
        let exact = read(&arena);
        assert!(has(&exact, Check::Resources, Outcome::Exact(true)));
        assert!(has(&exact, Check::StagePayload, Outcome::Exact(true)));

        struct PlacedGap<'a> { memory: &'a OneRun, first: u64, len: u64 }
        impl Arena for PlacedGap<'_> {
            fn locate(&self, range: GuestRange) -> Result<BufRef, &'static str> { self.memory.locate(range) }
            fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
            fn read(&self, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
                if range.base < self.first + self.len && self.first < range.base + range.len {
                    return Err(crate::gpu::native_frame::issue::seam::hole::ARENA_GAP);
                }
                self.memory.read(range, out)
            }
            fn what_if_byte(&self, addr: u64) -> Option<u8> {
                let mut byte = [0];
                self.read(GuestRange { base: addr, len: 1 }, &mut byte).ok()?;
                Some(byte[0])
            }
        }
        for (first, len, check, success_possible, failure_possible) in [
            (DATA + 12, 4, Check::Resources, true, true),
            (DATA + 12, 1, Check::Resources, true, false),
            (DATA + 16, 4, Check::StagePayload, true, false),
        ] {
            let scope = read(&PlacedGap { memory: &arena, first, len });
            assert!(has(&scope, check, Outcome::InterfaceDomain { success_possible, failure_possible }));
        }
        write(&mut arena, DATA + 12, &[3 << 30]);
        let known_bad = read(&PlacedGap { memory: &arena, first: DATA + 12, len: 1 });
        assert!(has(&known_bad, Check::Resources, Outcome::InterfaceDomain { success_possible: false, failure_possible: true }));
        write(&mut arena, DATA + 12, &[3 << 28]);

        arena.save_holes.push((GuestRange { base: DATA, len: 20 }, "cpu_rewrote_between_reads".into()));
        let tainted = read(&arena);
        assert!(has(&tainted, Check::Resources, Outcome::StageTainted { pass: true, source: "run_all_descriptor_words" }));
        assert!(has(&tainted, Check::StagePayload, Outcome::StageTainted { pass: true, source: "run_all_scalar_words" }));
        write(&mut arena, DATA + 12, &[3 << 30]);
        assert!(has(&read(&arena), Check::Resources, Outcome::StageTainted { pass: false, source: "run_all_descriptor_words" }));

        arena.bytes.truncate((DATA - ADDR) as usize);
        let absent = read(&arena);
        assert!(has(&absent, Check::Resources, Outcome::Unresolved("no_command_version_descriptor_words")));
        assert!(has(&absent, Check::StagePayload, Outcome::Unresolved("no_command_version_scalar_words")));
    }

    pub(crate) fn graphics_descriptor_domain_fixtures() {
        use rdna::analysis::{Prov, Ptr};
        // RDNA2 ISA MIMG SAMPLE_LZ; a T# and S# are independent bindings.
        let words = vec![(0x3c << 26) | (0x27 << 18) | (1 << 8) | (1 << 3), 2 << 21, 0xbf81_0000];
        let code = NativeStages::<NoDiag>::decode_words(words.clone(), content_hash(&words)).unwrap();
        let mut planned = NativeStages::<NoDiag>::make_plan(&code, 12, 0).unwrap();
        let planned = Arc::get_mut(&mut planned).expect("fresh plan");
        let plan = Arc::make_mut(&mut planned.plan);
        assert_eq!(plan.resources.len(), 2);
        for resource in &mut plan.resources {
            let offset = match resource.kind { ResKind::Image => 0, ResKind::Sampler => 32, _ => unreachable!() };
            for (i, word) in resource.dwords.iter_mut().enumerate() { *word = Prov::Mem(Ptr::User(0), offset + 4 * i as u32); }
        }
        let stages = NativeStages::<NoDiag>::with_device(false, DeviceFacts::default());
        let mut data = [0u32; 12];
        data[1] = 22 << 20; // RDNA2 ISA Table 47 R32_FLOAT.
        data[3] = 9 << 28; // RDNA2 ISA Table 45 TYPE 2D.
        for (offset, len, failure_possible) in [(32, 16, false), (4, 4, true), (12, 4, true)] {
            let arena = OneRun {
                base: ADDR, bytes: data.into_iter().flat_map(u32::to_le_bytes).collect(),
                save_holes: vec![(GuestRange { base: ADDR + offset, len }, "cpu_write_during_frame".to_string())],
            };
            let mem = StageMem { arena: &arena, images: &NoImages, sub: None, shaders: None };
            let guest = Guest { arena: &arena, stale: &Default::default(), unrun: None, blanket: false, log: None, sub: None, lax: None, watch: () };
            assert_eq!(writer_domain::descriptor_resources(&stages, &guest, &mem, &planned, &[ADDR as u32, 0], ADDR),
                Some(Outcome::InterfaceDomain { success_possible: true, failure_possible }));
        }
    }

    #[test]
    fn stage_source_sites_share_pixel_register_domains_and_last_slot_witness() {
        let lane = NativeStages::with_device(false, DeviceFacts::default());
        let outcome = |regs: &Regs, site: sites::Site, part| {
            let mut scope = Scope::default();
            pixel_registers(regs, false, AT, &mut scope);
            scope
                .shader_test_rows(AT, Check::Site(site))
                .find(|row| row.0 == part)
                .map(|row| row.1)
                .expect("site outcome")
        };
        let ctx = |addr| (addr - 0x28000) / 4;
        let mode = &crate::gpu::offer_modes::Modes::NONE;
        for field in 0..64 {
            let mut regs = iface_baseline();
            regs.set(Space::Ctx, ctx(SPI_PS_IN_CONTROL), field);
            assert_eq!(
                outcome(&regs, sites::PIXEL_COUNT, 0),
                Outcome::Exact(field <= 32)
            );
            assert_eq!(
                lane.pixel_spec_impl::<false>(&regs, mode).is_ok(),
                field <= 32
            );
        }
        for field in 0..16 {
            let mut regs = iface_baseline();
            regs.set(Space::Ctx, ctx(SPI_SHADER_COL_FORMAT), field << 28);
            assert_eq!(
                outcome(&regs, sites::PIXEL_EXPORT, 7),
                Outcome::Exact(field <= 9)
            );
            assert_eq!(outcome(&regs, sites::PIXEL_EXPORT, 6), Outcome::Exact(true));
            assert_eq!(
                lane.pixel_spec_impl::<false>(&regs, mode).is_ok(),
                field <= 9
            );
            regs.unprove_addr(SPI_SHADER_COL_FORMAT);
            assert_eq!(
                outcome(&regs, sites::PIXEL_EXPORT, 7),
                Outcome::Finite {
                    encodings: 16,
                    pass_bits: 0x3ff
                }
            );
        }
        let mut regs = iface_baseline();
        let matching = targets::ctx(&regs, SPI_PS_INPUT_ADDR);
        regs.set(Space::Ctx, ctx(SPI_PS_INPUT_ENA), matching);
        assert_eq!(outcome(&regs, sites::PIXEL_ENABLE, 0), Outcome::Exact(true));
        regs.set(Space::Ctx, ctx(SPI_PS_INPUT_ENA), matching ^ 0x8000);
        assert_eq!(
            outcome(&regs, sites::PIXEL_ENABLE, 0),
            Outcome::Exact(false)
        );
        assert_eq!(
            lane.pixel_spec_impl::<false>(&regs, mode)
                .unwrap_err()
                .detail,
            "ps_input_ena"
        );
        regs.unprove_addr(SPI_PS_INPUT_ENA);
        assert_eq!(
            outcome(&regs, sites::PIXEL_ENABLE, 0),
            Outcome::MaskEqual {
                mask: u32::MAX,
                expected: matching
            }
        );
    }

    #[test]
    fn stage_source_sites_project_sample_control_and_wrap_with_native_checks() {
        let lane = NativeStages::with_device(false, DeviceFacts::default());
        let mode = &crate::gpu::offer_modes::Modes::NONE;
        let ctx = |addr| (addr - 0x28000) / 4;
        let probe = |regs: &Regs, site: sites::Site| {
            let mut scope = Scope::default();
            pixel_registers(regs, false, AT, &mut scope);
            scope
                .shader_test_rows(AT, Check::Site(site))
                .next()
                .unwrap()
                .1
        };
        for pos in 0..4 {
            for cover in 0..2 {
                let mut regs = iface_baseline();
                crate::gpu::native_frame::msaa::radv_words(&mut regs, 1);
                let eqaa = targets::ctx(&regs, 0x28804);
                regs.set(Space::Ctx, ctx(0x28804), eqaa & !(7 << 4) | 1 << 4);
                let mode1 = targets::ctx(&regs, 0x28A4C);
                regs.set(Space::Ctx, ctx(0x28A4C), mode1 | 1 << 16);
                let baryc = targets::ctx(&regs, SPI_BARYC_CNTL);
                regs.set(
                    Space::Ctx,
                    ctx(SPI_BARYC_CNTL),
                    baryc & !(3 << 16) | pos << 16,
                );
                let input = targets::ctx(&regs, SPI_PS_INPUT_ADDR) | cover << 14;
                regs.set(Space::Ctx, ctx(SPI_PS_INPUT_ADDR), input);
                regs.set(Space::Ctx, ctx(SPI_PS_INPUT_ENA), input);
                assert_eq!(probe(&regs, sites::PIXEL_POS), Outcome::Exact(pos == 2));
                assert_eq!(
                    probe(&regs, sites::PIXEL_COVERAGE),
                    Outcome::Exact(cover == 0)
                );
                assert_eq!(
                    lane.pixel_spec_impl::<false>(&regs, mode).is_ok(),
                    pos == 2 && cover == 0
                );
            }
        }
        for wrap in 0..16 {
            let mut regs = iface_baseline();
            regs.set(Space::Ctx, ctx(SPI_PS_IN_CONTROL), 1);
            regs.set(Space::Ctx, ctx(SPI_PS_INPUT_CNTL_0), wrap << 13);
            assert_eq!(probe(&regs, sites::PIXEL_CONTROL), Outcome::Exact(true));
            assert_eq!(probe(&regs, sites::PIXEL_WRAP), Outcome::Exact(wrap == 0));
            assert_eq!(
                lane.pixel_spec_impl::<false>(&regs, mode).is_ok(),
                wrap == 0
            );
            let reserved = folded().cntl_mask & folded().cntl_mask.wrapping_neg();
            regs.set(Space::Ctx, ctx(SPI_PS_INPUT_CNTL_0), wrap << 13 | reserved);
            assert_eq!(probe(&regs, sites::PIXEL_CONTROL), Outcome::Exact(false));
            assert_eq!(
                lane.pixel_spec_impl::<false>(&regs, mode)
                    .unwrap_err()
                    .detail,
                "ps_input_control_bits"
            );
        }
    }

    #[test]
    fn missing_interpolant_count_keeps_a_rare_last_slot_failure_and_its_control() {
        let lane = NativeStages::with_device(false, DeviceFacts::default());
        for invalid in [false, true] {
            let mut regs = iface_baseline();
            regs.set(Space::Ctx, (SPI_PS_IN_CONTROL - 0x28000) / 4, 32);
            regs.set(
                Space::Ctx,
                (SPI_PS_INPUT_CNTL_0 - 0x28000) / 4 + 31,
                if invalid { 0x20 | 1 << 10 } else { 0x1f },
            );
            let base = lane.pixel_spec_impl::<false>(&regs, &crate::gpu::offer_modes::Modes::NONE);
            assert_eq!(
                base.as_ref().err().map(|error| error.detail),
                invalid.then_some("ps_input_offset")
            );
            for proved in [false, true] {
                if !proved {
                    regs.unprove_addr(SPI_PS_IN_CONTROL);
                } else {
                    regs.prove_all();
                }
                let mut scope = Scope::default();
                pixel_registers(&regs, false, AT, &mut scope);
                let count = scope
                    .shader_test_rows(AT, Check::InputCount)
                    .next()
                    .unwrap()
                    .1;
                assert_eq!(
                    count,
                    if proved {
                        Outcome::Exact(true)
                    } else {
                        Outcome::Finite {
                            encodings: 64,
                            pass_bits: (1 << 33) - 1,
                        }
                    }
                );
                let rows = scope
                    .shader_test_rows(AT, Check::InputOffset)
                    .collect::<Vec<_>>();
                assert_eq!(rows.len(), 32);
                assert_eq!(rows[30], (30, Outcome::Exact(true), !proved));
                assert_eq!(rows[31], (31, Outcome::Exact(!invalid), !proved));
                assert_eq!(
                    scope
                        .shader_test_rows(AT, Check::Site(sites::PIXEL_OFFSET))
                        .last(),
                    Some(rows[31])
                );
            }
        }
    }

    #[test]
    fn missing_interpolant_projects_both_correlated_offset_and_flat_words() {
        let mut regs = iface_baseline();
        regs.set(Space::Ctx, (SPI_PS_IN_CONTROL - 0x28000) / 4, 1);
        regs.unprove_addr(SPI_PS_INPUT_CNTL_0);
        let mut scope = Scope::default();
        pixel_registers(&regs, false, AT, &mut scope);
        let domains = scope
            .shader_test_rows(AT, Check::InputOffset)
            .collect::<Vec<_>>();
        assert_eq!(domains.len(), 2);
        for (flat, (_, outcome, conditional)) in domains.into_iter().enumerate() {
            assert!(conditional);
            let Outcome::Finite {
                encodings: 64,
                pass_bits,
            } = outcome
            else {
                panic!("{outcome:?}")
            };
            for offset in 0..64 {
                assert_eq!(
                    pass_bits & (1 << offset) != 0,
                    offset < 32 || (offset == 32 && flat == 0)
                );
            }
        }
    }

    #[test]
    fn surveyed_wrap_reports_without_sealing_any_branch() {
        let mask = folded().cntl_mask;
        let reserved_bit = mask & mask.wrapping_neg();
        for offset in 0..64 {
            for flat in 0..2 {
                for wrap in 0..16 {
                    let word = offset | flat << 10 | wrap << 13;
                    let expected = (offset < 32 || offset == 32 && flat == 0)
                        .then_some(wrap == 0 || offset == 32 || flat == 1);
                    assert_eq!(predicate::survey_wrap(word, mask), expected);
                    assert!(predicate::survey_wrap(word | reserved_bit, mask).is_none());
                }
            }
        }

        let mut regs = iface_baseline();
        regs.set(Space::Ctx, (SPI_PS_INPUT_CNTL_0 - 0x28000) / 4, 1 << 13);
        let check = Check::Site(sites::SURVEY_WRAP_INPUT);
        let mut offered = Scope::default();
        interpolant(&regs, true, AT, 0, &mut offered);
        assert_eq!(offered.shader_test_rows(AT, check).count(), 0);

        regs.unprove_addr(SPI_PS_INPUT_CNTL_0);
        let mut unknown = Scope::default();
        unknown.shader_checks.start_sealed_replay();
        interpolant(&regs, false, AT, 0, &mut unknown);
        let outcomes: Vec<_> = unknown.shader_test_rows(AT, check).collect();
        assert_eq!(outcomes.len(), 4);
        assert_eq!(outcomes.iter().filter(|(_, result, guarded)| *guarded && *result == Outcome::Exact(true)).count(), 3);
        assert!(outcomes.contains(&(0, Outcome::Exact(false), true)));
        assert!(<rdna::seal::On as Policy>::seal_batch(&mut unknown).events().next().is_none());
    }

    #[test]
    fn replay_seals_the_resolved_object_and_adopted_pixel_plan() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let arena = OneRun { base: ADDR, bytes: END_PGM.to_le_bytes().to_vec(), save_holes: Vec::new() };
        let mem = StageMem { arena: &arena, images: &NoImages, sub: None, shaders: None };
        let mut regs = iface_baseline().proven_for_test();
        regs.set(Space::Sh, ES_PGM_LO, (ADDR >> 8) as u32);
        regs.set(Space::Sh, PS_PGM_LO, (ADDR >> 8) as u32);
        assert!(regs.write_by_addr(SPI_PS_IN_CONTROL, 1));
        for (header, control, object_branch, pixel_branch) in [
            (Header::Registered, 0, "translation.stage.object.registered", "translation.pixel.control.accept"),
            (Header::Registered, 63, "translation.stage.object.registered", "translation.pixel.control.offset"),
            (Header::Headerless, 0, "translation.stage.object.headerless", "translation.pixel.control.accept"),
        ] {
            assert!(regs.write_by_addr(SPI_PS_INPUT_CNTL_0, control));
            let stages: ShaderFixture<NoDiag> = ShaderFixture::new(ADDR, &[END_PGM], header, DeviceFacts::default());
            let mut scope = Scope::default();
            scope.shader_checks.start_sealed_replay();
            stages.what_if_stages(AT, &regs, &mem, false, None, &mut scope);
            let batch = <rdna::seal::On as Policy>::seal_batch(&mut scope);
            let reached = |row, branch| batch.events().any(|(event, _, input)| {
                matches!(input.run, rdna::seal::Run::Replay { .. }) && input.row.check == row && event.branch() == branch
            });
            assert!(reached("site.db38f6822cc3.1", object_branch));
            assert!(reached("site.1ca5613b7342.1", "translation.pixel.mode.single"));
            assert!(reached("site.5e6155cb608f.1", pixel_branch));
        }
    }

    #[test]
    fn replay_adopts_the_native_object_stop_before_either_program() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let arena = OneRun { base: ADDR, bytes: END_PGM.to_le_bytes().to_vec(), save_holes: Vec::new() };
        let mem = StageMem { arena: &arena, images: &NoImages, sub: None, shaders: None };
        let mut regs = iface_baseline().proven_for_test();
        for (header, reason) in [
            (Header::Unread, refusal::SHADER_HEADER_UNREAD),
            (Header::DifferentProgram, refusal::SHADER_HEADER_PROGRAM_DIFFERS),
            (Header::NoProgramRegister, refusal::SHADER_STAGE_WITHOUT_PROGRAM_REGISTER),
        ] {
            for site in [ES_PGM_LO, PS_PGM_LO] {
                regs.set(Space::Sh, ES_PGM_LO, 0);
                regs.set(Space::Sh, PS_PGM_LO, 0);
                regs.set(Space::Sh, site, (ADDR >> 8) as u32);
                let mut stages: ShaderFixture<NoDiag> = ShaderFixture::new(ADDR, &[END_PGM], header, DeviceFacts::default());
                if matches!(header, Header::DifferentProgram) {
                    let (_, lookup) = stages.inspect_replay_object(ADDR, &arena).unwrap();
                    assert_eq!(lookup, Lookup::Absent);
                    assert_eq!(NativeStages::<NoDiag>::program_words(&arena, ADDR, lookup), Ok(vec![END_PGM]));
                }
                assert_eq!(stages.prepare_stages(&regs, &mem).err(), Some(reason));

                let mut scope = Scope::default();
                scope.shader_checks.start_sealed_replay();
                let mut visit = Visit { at: AT, regs: &regs, mem: &mem, instance_table: false, unrun: None, scope: &mut scope };
                let stage = if site == ES_PGM_LO { VERTEX } else { PIXEL };
                assert_eq!(visit.stage_object(&stages, stage).err(), Some(reason));

                let mut scope = Scope::default();
                scope.shader_checks.start_sealed_replay();
                stages.what_if_stages(AT, &regs, &mem, false, None, &mut scope);
                let batch = On::seal_batch(&mut scope);
                assert_eq!(batch.events().filter(|(event, _, _)| event.branch() == "translation.stage.object.refused").count(), outcome_seal::OBJECT_E.len());
                assert!(!batch.events().any(|(event, _, _)| event.predicate() == "translation.stage.program" || event.predicate().starts_with("translation.pixel.")));
            }
        }
    }

    #[test]
    fn replay_seals_only_pixel_partitions_from_unproved_inputs() {
        use rdna::seal::{Provenance, Run};
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let arena = OneRun { base: ADDR, bytes: END_PGM.to_le_bytes().to_vec(), save_holes: Vec::new() };
        let mem = StageMem { arena: &arena, images: &NoImages, sub: None, shaders: None };
        let mut baseline = iface_baseline().proven_for_test();
        baseline.set(Space::Sh, ES_PGM_LO, (ADDR >> 8) as u32);
        baseline.set(Space::Sh, PS_PGM_LO, (ADDR >> 8) as u32);
        assert!(baseline.write_by_addr(SPI_PS_IN_CONTROL, 32));
        let last = SPI_PS_INPUT_CNTL_0 + 4 * 31;
        let run = |regs: &Regs, barycentric| {
            let stages: ShaderFixture<NoDiag> = ShaderFixture::new(ADDR, &[END_PGM], Header::Registered, DeviceFacts { barycentric, ..DeviceFacts::default() });
            let mut scope = Scope::default();
            scope.shader_checks.start_sealed_replay();
            stages.what_if_stages(AT, regs, &mem, false, None, &mut scope);
            let mut varied = std::collections::BTreeSet::new();
            let mut exact = std::collections::BTreeSet::new();
            for (event, _, input) in On::seal_batch(&mut scope).events() {
                assert!(matches!(input.run, Run::Replay { .. }));
                match input.provenance {
                    Provenance::Varied { .. } => { varied.insert(event.branch()); }
                    Provenance::Exact { .. } => { exact.insert(event.branch()); }
                    _ => {}
                }
            }
            (varied, exact)
        };
        let (varied, exact) = run(&baseline, false);
        assert!(!varied.iter().any(|branch| branch.starts_with("translation.pixel.")));
        assert!(exact.contains("translation.pixel.mode.single"));
        let mut lazy = baseline.clone();
        lazy.unprove_addr(0x28804);
        let (varied, exact) = run(&lazy, false);
        assert!(!varied.iter().any(|branch| branch.starts_with("translation.pixel.mode.")));
        assert!(exact.contains("translation.pixel.mode.single"));
        let mut sample = baseline.clone();
        for addr in [0x28be0, 0x28804, SPI_PS_INPUT_ADDR] {
            sample.unprove_addr(addr);
        }
        let (modes, _) = run(&sample, false);
        for route in ["translation.pixel.mode.single", "translation.pixel.mode.multi", "translation.pixel.mode.per_sample"] {
            assert!(modes.contains(route));
        }
        let mut held_iter = baseline.clone();
        assert!(held_iter.write_by_addr(0x28804, 2 << 4));
        held_iter.unprove_addr(0x28be0);
        let (modes, _) = run(&held_iter, false);
        assert!(modes.contains("translation.pixel.mode.single"));
        assert!(modes.contains("translation.pixel.mode.per_sample"));
        assert!(!modes.contains("translation.pixel.mode.multi"));
        let mut count = baseline.clone();
        count.unprove_addr(SPI_PS_IN_CONTROL);
        let (counts, _) = run(&count, false);
        assert!(counts.contains("translation.field.input_count.pass"));
        assert!(counts.contains("translation.field.input_count.fail"));
        let mut control = baseline.clone();
        control.unprove_addr(last);
        let (branches, _) = run(&control, false);
        for branch in ["translation.pixel.control.accept", "translation.pixel.control.bits", "translation.pixel.control.offset",
            "translation.field.input_wrap.pass", "translation.field.input_wrap.fail"] {
            assert!(branches.contains(branch), "{branch}");
        }
        assert!(!run(&control, true).0.contains("translation.field.input_wrap.fail"));
        assert!(control.write_by_addr(SPI_PS_INPUT_CNTL_0, 63));
        let (blocked, _) = run(&control, false);
        assert!(!blocked.iter().any(|branch| branch.starts_with("translation.pixel.control.") || branch.starts_with("translation.field.input_wrap.")));
        assert!(control.write_by_addr(SPI_PS_IN_CONTROL, 0));
        let (inactive, _) = run(&control, false);
        assert!(!inactive.iter().any(|branch| branch.starts_with("translation.pixel.control.") || branch.starts_with("translation.field.input_wrap.")));
    }

    pub(crate) fn audit_stage_fixtures() {
        use crate::gpu::native_frame::issue::allwhy::what_if::witness_audit::collect;

        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let ctx = |addr| (addr - 0x28000) / 4;
        let run = |regs: &Regs, words: &[u32], hole: bool, changed: bool| {
            let arena = OneRun {
                base: ADDR,
                bytes: words.iter().flat_map(|word| word.to_le_bytes()).collect(),
                save_holes: Vec::new(),
            };
            let mem = StageMem {
                arena: &arena,
                images: &NoImages,
                sub: None,
                shaders: None,
            };
            let header = if hole { Header::Unread } else { Header::Registered };
            let mut stages: ShaderFixture<NoDiag> = ShaderFixture::new(ADDR, words, header, DeviceFacts::default());
            if changed {
                stages
                    .book
                    .note_code(ADDR, content_hash(words) ^ 1)
                    .unwrap();
                stages.book.frame += 1;
            }
            let mut scope = Scope::default();
            stages.what_if_stages(AT, regs, &mem, false, None, &mut scope);
            let _ = stages.prepare(regs, &mem);
            collect(&scope);
        };

        const END: &[u32] = &[0xbf81_0000];
        // RDNA2 EXP target 13 (POS1), with the four vector channels enabled.
        const POS1: &[u32] = &[0xf800_08df, 0x0302_0100, 0xbf81_0000];
        // RDNA2 MUBUF, source V# s[0:3], no address VGPR, offset 12.
        const LOAD: &[u32] = &[0xe030_000c, 0x8000_0000, 0xbf81_0000];
        let mut baseline = iface_baseline().proven_for_test();
        baseline.set(Space::Sh, ES_PGM_LO, (ADDR >> 8) as u32);
        run(&baseline, END, false, false);
        run(&baseline, END, true, false);
        run(&baseline, END, false, true);
        run(&baseline, &[0xdc00_a000, 0, 0xd400_0000], false, false);
        let mut output = baseline.clone();
        for control in [0, 1] {
            output.set(Space::Ctx, ctx(PA_CL_VS_OUT_CNTL), control);
            run(&output, POS1, false, false);
        }
        output.unprove_addr(PA_CL_VS_OUT_CNTL);
        run(&output, POS1, false, false);
        baseline.set(Space::Sh, PS_PGM_LO, (ADDR >> 8) as u32);
        baseline.set(Space::Sh, PS_RSRC2, 4 << 1);
        run(&baseline, END, false, false);
        run(&baseline, LOAD, false, false);
        let mut users = baseline.clone();
        users.unprove_addr(0xB000 + (PS_USER_DATA + 3) * 4);
        run(&users, LOAD, false, false);
        let opcode = |table: &[(u16, &str)], name| {
            u32::from(
                table
                    .iter()
                    .find(|(_, n)| n.split('/').next() == Some(name))
                    .unwrap()
                    .0,
            )
        };
        let mimg_load =
            (0x3c << 26) | (opcode(rdna::tables::MIMG, "image_load") << 18) | (0xf << 8) | (1 << 3);
        let mut image = baseline.clone();
        image.set(Space::Sh, PS_RSRC2, 8 << 1);
        run(&image, &[mimg_load, 4 << 8, END[0]], false, false);
        let formatted =
            (0xe000_0000 | (opcode(rdna::tables::MUBUF, "buffer_load_format_x") << 18)) | 12;
        run(&baseline, &[formatted, 0x8000_0000, END[0]], false, false);
        let atomic = 0xe000_0000 | (opcode(rdna::tables::MUBUF, "buffer_atomic_add") << 18);
        run(&baseline, &[atomic, 0x8000_0000, END[0]], false, false);
        let mut absent = baseline.clone();
        absent.unprove_addr(0xB000 + PS_PGM_LO * 4);
        absent.unprove_addr(0xB000 + GS_RSRC2 * 4);
        absent.unprove_addr(VGT_SHADER_STAGES_EN);
        absent.unprove_addr(SPI_PS_INPUT_ENA);
        absent.unprove_addr(SPI_PS_INPUT_CNTL_0);
        absent.unprove_addr(SPI_SHADER_COL_FORMAT);
        absent.set(Space::Ctx, ctx(SPI_PS_IN_CONTROL), 1);
        run(&absent, LOAD, false, false);
        let mut legacy = baseline.clone();
        legacy.set(Space::Ctx, ctx(VGT_SHADER_STAGES_EN), 0);
        run(&legacy, END, false, false);

        let decoder = NativeStages::with_device(false, DeviceFacts::default());
        let pixel = |regs: &Regs| {
            let mut scope = Scope::default();
            pixel_registers(regs, false, AT, &mut scope);
            let _ = decoder.pixel_spec_impl::<false>(regs, &crate::gpu::offer_modes::Modes::NONE);
            collect(&scope);
        };
        let f = folded();
        for pin in &f.pixel {
            let mut regs = baseline.clone();
            let bit = pin.mask & pin.mask.wrapping_neg();
            let word = iface_read(&regs, pin.sp, pin.addr) ^ bit;
            match pin.sp {
                Sp::Ctx => regs.set(Space::Ctx, ctx(pin.addr), word),
                Sp::Sh => regs.set(Space::Sh, (pin.addr - 0xB000) / 4, word),
            };
            pixel(&regs);
            regs.unprove_addr(pin.addr);
            pixel(&regs);
        }
        for choice in f.vertex_choices.iter().chain(&f.pixel_choices) {
            for encoded in 0..=choice.mask {
                let mut regs = baseline.clone();
                let word = (iface_read(&regs, choice.sp, choice.addr)
                    & !(choice.mask << choice.lo))
                    | encoded << choice.lo;
                match choice.sp {
                    Sp::Ctx => regs.set(Space::Ctx, ctx(choice.addr), word),
                    Sp::Sh => regs.set(Space::Sh, (choice.addr - 0xB000) / 4, word),
                };
                run(&regs, END, false, false);
            }
            let mut regs = baseline.clone();
            regs.unprove_addr(choice.addr);
            run(&regs, END, false, false);
        }
        for aa in 0..8 {
            for iter in 0..8 {
                let mut regs = baseline.clone();
                regs.set(Space::Ctx, ctx(0x28be0), aa);
                regs.set(Space::Ctx, ctx(0x28804), iter << 4);
                pixel(&regs);
                if aa == 1 && iter == 1 {
                    for pos in 0..4 {
                        for covered in 0..2 {
                            regs.set(Space::Ctx, ctx(SPI_BARYC_CNTL), pos << 16);
                            regs.set(Space::Ctx, ctx(SPI_PS_INPUT_ADDR), covered << 14);
                            pixel(&regs);
                        }
                    }
                    regs.unprove_addr(SPI_BARYC_CNTL);
                    regs.unprove_addr(SPI_PS_INPUT_ADDR);
                    pixel(&regs);
                }
            }
        }
        let mut regs = baseline.clone();
        regs.unprove_addr(0x28be0);
        pixel(&regs);
        regs.set(Space::Ctx, ctx(SPI_PS_IN_CONTROL), 33);
        pixel(&regs);
        regs.unprove_addr(SPI_PS_IN_CONTROL);
        pixel(&regs);
        for control in [0, folded().cntl_mask, 0x20 | 1 << 10, 1 << 13] {
            let mut regs = baseline.clone();
            regs.set(Space::Ctx, ctx(SPI_PS_IN_CONTROL), 32);
            regs.set(Space::Ctx, ctx(SPI_PS_INPUT_CNTL_0) + 31, control);
            regs.set(Space::Ctx, ctx(SPI_SHADER_COL_FORMAT), 10 << 28);
            regs.set(
                Space::Ctx,
                ctx(SPI_PS_INPUT_ENA),
                targets::ctx(&regs, SPI_PS_INPUT_ADDR) ^ 0x8000,
            );
            pixel(&regs);
        }
        let mut regs = baseline;
        regs.set(Space::Ctx, ctx(SPI_PS_IN_CONTROL), 1);
        regs.unprove_addr(SPI_PS_INPUT_CNTL_0);
        pixel(&regs);
    }

    #[test]
    fn held_stage_bytes_drive_native_resource_and_payload_checks() {
        use crate::gpu::native_frame::issue::allwhy::what_if::witness_audit::collect;

        // RDNA2 SMEM dwordx4 descriptor, separate scalar dword, MUBUF,
        // and the ALU use which keeps the scalar load live.
        const CODE: [u32; 9] = [0xf4080104, 0xfa000000, 0xf4000204, 0xfa000010, 0xbf8cc07f, 0xe0301000, 0x80010100, 0x7e040208, 0xbf810000];
        const TABLE: u64 = ADDR + 0x80;
        struct Versioned(OneRun);
        impl Arena for Versioned {
            fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> { self.0.locate(r) }
            fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> { self.0.read(r, out) }
            fn save_hole(&self, r: GuestRange) -> Option<&str> { self.0.save_hole(r) }
            fn save_hole_besides(&self, r: GuestRange, except: &str) -> Option<&str> {
                self.0.save_hole(r).filter(|kind| *kind != except)
            }
            fn cpu_word(&self, sub: u32, addr: u64) -> Option<u32> {
                let mut out = [0; 4];
                if sub != 7 { return None; }
                self.0.read(GuestRange { base: addr, len: 4 }, &mut out).ok()?;
                Some(u32::from_le_bytes(out))
            }
        }
        let mut regs = iface_baseline().proven_for_test();
        regs.set(Space::Sh, ES_PGM_LO, (ADDR >> 8) as u32);
        regs.set(Space::Sh, GS_RSRC2, 2 << 1);
        regs.set(Space::Sh, GS_USER_DATA, TABLE as u32);
        let stages: ShaderFixture<NoDiag> = ShaderFixture::new(ADDR, &CODE, Header::Registered, DeviceFacts::default());
        for (sub, words, expected) in [
            (7, 5, [Outcome::Exact(true), Outcome::Exact(true)]),
            (8, 5, [Outcome::StageTainted { pass: true, source: "held_stage_input_words" }, Outcome::StageTainted { pass: true, source: "held_stage_input_words" }]),
            (8, 4, [Outcome::StageTainted { pass: true, source: "held_stage_input_words" }, Outcome::Unresolved("arena_gap")]),
            (8, 0, [Outcome::Unresolved("arena_gap"), Outcome::Unresolved("arena_gap")]),
        ] {
            let mut bytes: Vec<_> = CODE.iter().flat_map(|word| word.to_le_bytes()).collect();
            bytes.resize((TABLE - ADDR) as usize, 0);
            let data = [ADDR as u32, 0, 4, 0, 0x1234];
            bytes.extend(data[..words].iter().flat_map(|word| word.to_le_bytes()));
            let arena = Versioned(OneRun {
                base: ADDR, bytes,
                save_holes: vec![(GuestRange { base: TABLE, len: 20 }, "cpu_rewrote_between_reads".into())],
            });
            let mem = StageMem { arena: &arena, images: &NoImages, sub: Some(sub), shaders: None };
            let mut scope = Scope::default();
            stages.what_if_stages(AT, &regs, &mem, false, None, &mut scope);
            for (check, outcome) in [Check::Resources, Check::StagePayload].into_iter().zip(expected) {
                let rows: Vec<_> = scope.shader_test_rows(AT, check).collect();
                assert!(rows.iter().any(|row| row.1 == outcome), "{check:?} sub={sub} words={words}: {rows:?}");
                if sub == 7 {
                    assert_eq!(rows, [(0, Outcome::Exact(true), false)]);
                }
            }
            collect(&scope);
        }
    }

    struct StageParity;

    impl ParityFixture for StageParity {
        type Outcome = Vec<(
            Result<(), &'static str>,
            Option<&'static str>,
            Option<(bool, u64, usize, Vec<u32>)>,
        )>;

        fn run<D: ReplayDiagnostics, P: Pictures>(&self, run_all: bool) -> Self::Outcome {
            let _modes = crate::gpu::offer_modes::test_scope::without_device();
            let mut picture_reads = P::Reads::default();
            P::note(&picture_reads, || ADDR);
            if P::ENABLED {
                assert!(P::take(&mut picture_reads).bases.contains(&ADDR));
            }
            let mut totals = D::Totals::default();
            let mut frame = D::start(&totals, 0);
            let mut output = Vec::new();
            for (seq, words) in [vec![0xbf81_0000u32], vec![0xdc00_a000, 0, 0xd400_0000]]
                .into_iter()
                .enumerate()
            {
                let at = At {
                    seq: seq as u64,
                    packet: AT.packet + 16 * seq as u64,
                    ..AT
                };
                let arena = OneRun {
                    base: ADDR,
                    bytes: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
                    save_holes: Vec::new(),
                };
                let mem = StageMem {
                    arena: &arena,
                    images: &NoImages,
                    sub: None,
                    shaders: None,
                };
                let mut regs = iface_baseline();
                regs.set(Space::Sh, ES_PGM_LO, (ADDR >> 8) as u32);
                let mut stages = ShaderFixture::<D::Census>::new(ADDR, &words, Header::Registered, DeviceFacts::default());
                stages.run_all = run_all;
                if <D::WhatIf as Policy>::ENABLED {
                    stages.what_if_stages(at, &regs, &mem, false, None, D::what_if(&mut frame));
                }
                let native = stages.prepare(&regs, &mem);
                let payload = native.as_ref().ok().map(|pair| {
                    (
                        pair.pixel.is_some(),
                        pair.vertex.code_hash,
                        pair.vertex.bindings.len(),
                        pair.vertex.sgpr_data.clone(),
                    )
                });
                let result = native.map(|_| ());
                if D::ENABLED {
                    let observed = D::collecting(&mut frame);
                    stages.observe_registers(&regs, observed.start(at, op::DRAW_INDEX_AUTO));
                    observed.finish(
                        at,
                        op::DRAW_INDEX_AUTO,
                        result.map_or_else(Verdict::Skip, |()| Verdict::Done),
                        result.err().map(str::to_owned),
                        false,
                        false,
                    );
                }
                output.push((result, stages.last_error, payload));
            }
            let report = D::finish(frame, &mut totals);
            if <D::WhatIf as Policy>::ENABLED {
                let report = report.unwrap();
                assert!(
                    report.contains("shader.translation.instruction"),
                    "{report}"
                );
                assert!(
                    report.contains("translation_global_lds_unsupported"),
                    "{report}"
                );
                assert!(
                    report.contains("program_suffix bytes=[0x1008,0x100c)"),
                    "{report}"
                );
                for site in [
                    sites::PROGRAM_ADDRESS_PROOF,
                    sites::PROGRAM_PIXEL_DISABLED,
                    sites::PROGRAM_OBJECT,
                    sites::PROGRAM_DECODE,
                    sites::PROGRAM_DECODE_EXIT,
                    sites::PROGRAM_CHANGED,
                    sites::PROGRAM_PLAN,
                    sites::MAKE_PLAN_ERROR_EXIT,
                    sites::MAKE_PLAN_NO_IMAGE,
                    sites::POST_TRANSLATION,
                    sites::POST_PAYLOAD,
                ] {
                    assert!(
                        report.contains(&format!("check={} ", site.id)),
                        "missing {}",
                        site.id
                    );
                }
            }
            output
        }
    }

    #[test]
    fn stage_prepare_and_undecodable_prefix_preserve_native_outcomes_in_four_whatif_cells() {
        check_parity(StageParity);
    }
}

#[derive(Clone, Copy)]
struct Stage {
    part: u8,
    program: u32,
    rsrc2: u32,
    user: u32,
    base: u16,
}

const VERTEX: Stage = Stage {
    part: 0,
    program: ES_PGM_LO,
    rsrc2: GS_RSRC2,
    user: GS_USER_DATA,
    base: NGG_USER_BASE,
};
const PIXEL: Stage = Stage {
    part: 1,
    program: PS_PGM_LO,
    rsrc2: PS_RSRC2,
    user: PS_USER_DATA,
    base: 0,
};

impl Stage {
    fn address(self, regs: &Regs) -> Option<u64> {
        predicate::program_proof(regs, self.program)
            .passes()
            .then(|| program_addr(sh(regs, self.program), sh(regs, self.program + 1)))
    }
}

pub(super) fn stages<C: Census>(
    stages: &NativeStages<C>,
    at: At,
    regs: &Regs,
    mem: &StageMem<'_>,
    instance_table: bool,
    unrun: Option<BookRef<'_>>,
    scope: &mut Scope,
) {
    let mut visit = Visit { at, regs, mem, instance_table, unrun, scope };
    // prepare_stages resolves both objects before it prepares either stage.
    let Ok(vertex_object) = visit.stage_object(stages, VERTEX) else { return };
    let Ok(pixel_object) = visit.stage_object(stages, PIXEL) else { return };
    let scope = &mut *visit.scope;
    let vertex = context(regs, VGT_SHADER_STAGES_EN);
    if let Some(word) = vertex {
        let pass = replay_field(scope, at, Field::VertexLegacy(word), false);
        record_site(scope, at, Check::LegacyStage, sites::VERTEX_LEGACY, 0, Outcome::Exact(pass),
            Some(word.into()), LEGACY_STAGE_ENABLED);
    } else {
        let pass = replay_field(scope, at, Field::VertexLegacy(VGT_STAGES_PRIMGEN_EN), true);
        let fail = replay_field(scope, at, Field::VertexLegacy(0), true);
        let legacy = if pass == fail { Outcome::Exact(pass) } else { Outcome::MaskEqual {
            mask: VGT_STAGES_LEGACY | VGT_STAGES_PRIMGEN_EN,
            expected: VGT_STAGES_PRIMGEN_EN,
        } };
        record_site(
            scope,
            at,
            Check::LegacyStage,
            sites::VERTEX_LEGACY,
            0,
            legacy,
            None,
            LEGACY_STAGE_ENABLED,
        );
    }
    let f = folded();
    interface(
        regs,
        &f.vertex,
        &f.vertex_choices,
        false,
        VERTEX.part,
        at,
        scope,
    );
    visit.stage(stages, VERTEX, vertex_object);
    let pixel = PIXEL.address(regs);
    if let Some(addr) = pixel {
        let enabled = replay_field(visit.scope, at, Field::PixelEnable(addr), false);
        record(visit.scope, at, Check::StageEnable, 1, Outcome::Exact(enabled), Some(addr), "-");
        for site in [sites::PROGRAM_PIXEL_DISABLED, sites::PROGRAM_PIXEL_EXIT, sites::SURVEY_PS_DISABLE, sites::SURVEY_PS_DISABLE_EXIT] {
            visit.source(PIXEL, site, Outcome::Exact(enabled), Some(addr), "-");
        }
        if enabled {
            pixel_registers(regs, stages.device.barycentric, at, visit.scope);
            visit.semantics(stages, addr);
            visit.stage(stages, PIXEL, pixel_object);
        }
    } else {
        // The two MEM_BASE halves are independent. PGM_HI bits above bit 7
        // do not enter the production address. Never dereference a variant.
        let lo = regs
            .proven(Space::Sh, PS_PGM_LO)
            .then(|| sh(regs, PS_PGM_LO));
        let hi = regs
            .proven(Space::Sh, PS_PGM_HI)
            .then(|| sh(regs, PS_PGM_HI) & 0xff);
        let known_mask =
            u64::from(lo.map_or(0, |_| u32::MAX)) | u64::from(hi.map_or(0u8, |_| 0xff)) << 32;
        let known_bits = program_addr(lo.unwrap_or(0), hi.unwrap_or(0)) >> 8;
        // Zero is feasible only when every held address bit is zero.
        let can_disable = known_bits == 0
            && !replay_field(visit.scope, at, Field::PixelEnable(0), true);
        let missing_bits = !known_mask & 0xff_ffff_ffff;
        let active = (known_bits | (missing_bits & missing_bits.wrapping_neg())) << 8;
        let can_enable = replay_field(visit.scope, at, Field::PixelEnable(active), true);
        let volume = Outcome::ProgramEnable {
            known_mask,
            known_bits,
        };
        record(
            visit.scope,
            at,
            Check::StageEnable,
            1,
            volume,
            None,
            "pixel_program_address_unproved",
        );
        for site in [
            sites::PROGRAM_PIXEL_DISABLED,
            sites::PROGRAM_PIXEL_EXIT,
            sites::SURVEY_PS_DISABLE,
            sites::SURVEY_PS_DISABLE_EXIT,
        ] {
            visit.source(PIXEL, site, volume, None, "pixel_program_address_unproved");
        }
        if can_enable {
            visit.scope.guarded(at, "pixel_program_address!=0", |scope| {
                pixel_registers(regs, stages.device.barycentric, at, scope)
            });
        }
        if can_enable || can_disable {
            visit.stage(stages, PIXEL, pixel_object);
        }
    }
}

/// The command-time program reader, used only when the quick arena range
/// read crosses a save hole or an uncertain writer. It uses the same CPU
/// page versions and copy-forwarding rules as the draw's scalar loads.
struct ProgramView<'a, 'm> {
    mem: &'a StageMem<'m>,
    unrun: Option<BookRef<'a>>,
    tainted: Cell<bool>,
    missing: Cell<Option<&'static str>>,
}

impl Arena for ProgramView<'_, '_> {
    fn locate(&self, range: GuestRange) -> Result<BufRef, &'static str> {
        self.mem.arena.locate(range)
    }

    fn save_hole(&self, range: GuestRange) -> Option<&str> {
        self.mem.arena.save_hole(range)
    }

    fn read(&self, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        if self.mem.arena.gpu_image_dirty(range)
            || self.mem.images.guest_sync_owed(self.mem.arena, range)
        {
            // The CPU image is older than the command's image write.
            self.missing.set(Some("program_image_version_not_in_cpu_view"));
            return Err("program_image_version_not_in_cpu_view");
        }
        let lax = RefCell::new(Vec::new());
        let guest = super::super::guest::GuestReader::<true> {
            arena: self.mem.arena,
            stale: &Default::default(),
            unrun: self.unrun,
            blanket: true,
            log: None,
            sub: self.mem.sub,
            lax: self.unrun.is_some_and(|book| book.run_all()).then_some(&lax), watch: (),
        };
        let mut tainted = false;
        for (index, dest) in out.chunks_mut(4).enumerate() {
            let address = range.base + 4 * index as u64;
            let word = guest.word(address).map_err(|error| {
                self.missing.set(Some(error.verdict));
                error.verdict
            })?;
            let notes = lax.borrow();
            // The run-all arena-gap substitute names missing bytes. Never
            // treat those synthesized zeros as a captured version.
            if notes.iter().any(|&(_, reason)| reason == super::super::issue::seam::hole::ARENA_GAP) {
                self.missing.set(Some(super::super::issue::seam::hole::ARENA_GAP));
                return Err(super::super::issue::seam::hole::ARENA_GAP);
            }
            tainted |= !notes.is_empty();
            drop(notes);
            lax.borrow_mut().clear();
            dest.copy_from_slice(&word.to_le_bytes()[..dest.len()]);
        }
        self.tainted.set(self.tainted.get() || tainted);
        Ok(())
    }
}

/// Supplement saved registration reads with the submission's proved CPU
/// word versions and forwarding. Header fields include individual bytes.
fn read_held_cpu(mem: &StageMem<'_>, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
    let arena = mem.arena;
    if arena.save_hole(range).is_none() {
        return arena.read_for_what_if(range, out);
    }
    let mut filled = 0;
    while filled < out.len() {
        let base = range.base + filled as u64;
        let offset = (base & 3) as usize;
        let len = (4 - offset).min(out.len() - filled);
        let bytes = &mut out[filled..filled + len];
        let word = GuestRange { base: base & !3, len: 4 };
        let version = arena.save_hole(word).and_then(|kind| {
            super::super::guest::rewrote_version(arena, mem.sub, word, kind)
        });
        if let Some(word) = version {
            bytes.copy_from_slice(&word.to_le_bytes()[offset..offset + len]);
        } else {
            arena.read_for_what_if(GuestRange { base, len: len as u64 }, bytes)?;
        }
        filled += len;
    }
    Ok(())
}

struct HeldStageArena<'a, 'm> {
    mem: &'a StageMem<'m>,
    observed: RefCell<Vec<u32>>,
    missing: std::cell::Cell<Option<(GuestRange, &'static str)>>,
}

impl Arena for HeldStageArena<'_, '_> {
    fn locate(&self, range: GuestRange) -> Result<BufRef, &'static str> {
        self.mem.arena.locate(range)
    }

    fn gpu_written(&self, range: GuestRange) -> bool {
        self.mem.arena.gpu_written(range)
    }

    fn forwarded(&self, range: GuestRange) -> bool {
        self.mem.arena.forwarded(range)
    }

    fn forward_source(&self, addr: u64) -> Option<u64> {
        self.mem.arena.forward_source(addr)
    }

    fn save_hole(&self, range: GuestRange) -> Option<&str> {
        // CPU holes are handled by the exact-byte read below. Device
        // reads still use the resolver's native saved-memory guard.
        if self.gpu_written(range) { self.mem.arena.save_hole(range) } else { None }
    }

    fn read(&self, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        if let Err(why) = read_held_cpu(self.mem, range, out) {
            self.missing.set(Some((range, why)));
            // Keep the table reader's production gap semantics, but no
            // fabricated aggregate witness is emitted after a failed read.
            return Err(why);
        }
        let mut observed = self.observed.borrow_mut();
        observed.extend([range.base as u32, (range.base >> 32) as u32, range.len as u32]);
        observed.extend(out.chunks(4).map(|chunk| {
            let mut bytes = [0; 4];
            bytes[..chunk.len()].copy_from_slice(chunk);
            u32::from_le_bytes(bytes)
        }));
        Ok(())
    }
}

struct HeaderAux<'a, 'm> {
    mem: &'a StageMem<'m>,
    unrun: Option<BookRef<'a>>,
}

impl Arena for HeaderAux<'_, '_> {
    fn locate(&self, range: GuestRange) -> Result<BufRef, &'static str> {
        self.mem.arena.locate(range)
    }

    fn save_hole(&self, range: GuestRange) -> Option<&str> {
        self.mem.arena.save_hole(range)
    }

    fn read(&self, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        if range.len != out.len() as u64 || range.base.checked_add(range.len).is_none() {
            return Err(refusal::SHADER_HEADER_UNREAD);
        }
        let guest = super::super::guest::GuestReader::<true> {
            arena: self.mem.arena,
            stale: &Default::default(),
            unrun: self.unrun,
            blanket: true,
            log: None,
            sub: self.mem.sub,
            lax: None, watch: (),
        };
        let mut addr = range.base;
        let mut remaining = out;
        while !remaining.is_empty() {
            let word = GuestRange { base: addr & !3, len: 4 };
            if self.mem.arena.gpu_image_dirty(word) || self.mem.images.guest_sync_owed(self.mem.arena, word) {
                return Err(refusal::SHADER_HEADER_UNREAD);
            }
            let bytes = guest.word(word.base).map_err(|why| why.verdict)?.to_le_bytes();
            let offset = (addr & 3) as usize;
            let len = remaining.len().min(4 - offset);
            remaining[..len].copy_from_slice(&bytes[offset..offset + len]);
            remaining = &mut remaining[len..];
            addr += len as u64;
        }
        Ok(())
    }
}

fn sample(pass: bool, source: Option<&'static str>) -> Outcome {
    source.map_or(Outcome::Exact(pass), |source| Outcome::StageTainted { pass, source })
}

fn reported_spec_result(pass: bool, origin: Option<&'static str>, assumed: bool) -> Outcome {
    if assumed && origin.is_none() {
        Outcome::Assumed { pass, proof: TYPED_SPEC_PROOF }
    } else {
        sample(pass, origin)
    }
}

fn captured_inputs(lax: &RefCell<Vec<(u64, &'static str)>>) -> bool {
    let reads = lax.borrow();
    !reads.is_empty() && reads.iter().all(|&(_, reason)| reason != super::super::issue::seam::hole::ARENA_GAP)
}

fn stage_data_unproved(error: Option<&Refuse>) -> bool {
    error.is_some_and(|error| {
        error.detail == cs_refusal::UNRUN_WRITER_READ
            || error.detail == cs_refusal::DESC_GPU_WRITTEN_LOAD
            || error.detail == super::super::issue::seam::hole::ARENA_GAP
            || error.detail.starts_with("desc_not_proven:")
    })
}

#[derive(Clone)]
struct StageVariant {
    spec: Spec,
    // A feasible encoding produced by the V partition, for CPU-only P
    // checks. Exact specializations borrow the command's register file.
    stand_in: Option<Regs>,
}

const TYPED_SPEC_PROOF: &str = "stage_registers_equal_the_reported_native_spec_witness";

struct PreparedStage {
    spec: Spec,
    origin: Option<&'static str>,
    post_payload: Option<Result<SgprBlock, Refuse>>,
}

struct ProgramSample {
    address: u64,
    code: Arc<Code>,
    instance: Option<u16>,
    tainted: bool,
}

struct StageRegistration {
    addr: u64,
    lookup: Option<Lookup>,
    slot: Option<u16>,
}

struct Visit<'a, 'm> {
    at: At,
    regs: &'a Regs,
    mem: &'a StageMem<'m>,
    instance_table: bool,
    unrun: Option<BookRef<'a>>,
    scope: &'a mut Scope,
}

impl capture::MemRead for Visit<'_, '_> {
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Option<()> {
        let range = GuestRange { base: addr, len: out.len() as u64 };
        if self.unrun.as_ref().is_some_and(|book| book.covers(range))
            || self.mem.arena.save_hole(range).is_some()
            || self.mem.arena.gpu_image_dirty(range)
            || self.mem.images.guest_sync_owed(self.mem.arena, range)
        {
            return None;
        }
        self.mem.arena.read(range, out).ok()
    }
}

impl Visit<'_, '_> {
    fn semantics<C: Census>(&mut self, stages: &NativeStages<C>, ps: u64) {
        let vs = VERTEX.address(self.regs).filter(|&addr| addr != 0);
        let mut words = |addr, kind, program_lo| {
            let (StageObject::Found { header, kind: actual, .. }, _) = stages.objects.inspect(addr)? else {
                return None;
            };
            if actual != kind {
                return None;
            }
            let header = capture::saved_header_with(header, program_lo, self)?;
            store_id::recorded_semantics(&header)
        };
        let inputs = words(ps, 1, PS_PROGRAM_LO);
        let outputs = vs.and_then(|addr| words(addr, 2, NGG_PROGRAM_LO));
        wiftrans_rdna::semantics(self.scope, self.at, PIXEL.part, outputs.as_deref(), inputs.as_deref());
    }

    fn check(
        &mut self,
        stage: Stage,
        check: Check,
        outcome: Outcome,
        value: Option<u64>,
        reason: &'static str,
    ) {
        record(
            self.scope, self.at, check, stage.part, outcome, value, reason,
        );
    }

    fn source(
        &mut self,
        stage: Stage,
        site: sites::Site,
        outcome: Outcome,
        value: Option<u64>,
        reason: &'static str,
    ) {
        self.check(stage, Check::Site(site), outcome, value, reason);
    }

    fn route(
        &mut self,
        stage: Stage,
        site: sites::Site,
        taken: bool,
        value: Option<u64>,
        route: &'static str,
    ) {
        self.source(stage, site, Outcome::Selector { taken, route }, value, "-");
    }

    fn program_address(&mut self, stage: Stage) -> Option<u64> {
        let field = |regs| Field::ProgramHalves { regs, lo: stage.program };
        let proven = close_seal::replay_proof(self.scope, self.at, close_seal::PROGRAM_HALVES, field(self.regs));
        let exact = replay_field(self.scope, self.at, field(self.regs), false);
        debug_assert_eq!(proven, exact);
        let decision = predicate::program_proof_visit(proven, stage.program);
        let addr = proven.then(|| program_addr(sh(self.regs, stage.program), sh(self.regs, stage.program + 1)));
        record_stage(
            self.scope,
            self.at,
            stage.part,
            decision,
            addr,
            "program_registers_unproved",
        );
        if addr.is_none() {
            self.source(
                stage,
                sites::PROGRAM_ADDRESS_PROOF,
                Outcome::Assumed {
                    pass: true,
                    proof: "program_address_halves_proven",
                },
                None,
                "-",
            );
            let regs = self.regs;
            self.scope
                .guarded(self.at, "repair_program_address_proof", |scope| {
                    let mut feasible = 0;
                    let mut pass_bits = 0;
                    for fields in 0..4 {
                        // Only the proof bits affect this guard. Retain the
                        // captured halves and do not dereference the candidate.
                        let mut candidate = regs.clone();
                        let mut compatible = true;
                        for offset in 0..2 {
                            let index = stage.program + offset;
                            if fields & (1 << offset) != 0 {
                                candidate.set(Space::Sh, index, regs.get(Space::Sh, index));
                            } else if regs.proven(Space::Sh, index) {
                                compatible = false;
                            }
                        }
                        if compatible {
                            feasible |= 1 << fields;
                            if replay_field(scope, self.at, Field::ProgramHalves { regs: &candidate, lo: stage.program }, true) {
                                pass_bits |= 1 << fields;
                            }
                        }
                    }
                    let domain = if feasible == 15 {
                        Outcome::Finite { encodings: 4, pass_bits }
                    } else {
                        Outcome::StageSpecDomain { passes: pass_bits != 0, fails: pass_bits != feasible }
                    };
                    record(
                        scope,
                        self.at,
                        Check::ProgramAddress,
                        stage.part,
                        domain,
                        None,
                        "program_registers_unproved",
                    );
                });
        }
        addr
    }

    fn plan_routes(&mut self, stage: Stage, planned: &Planned) {
        let plan = &planned.plan;
        for decision in [
            predicate::buffers(plan),
            predicate::images(plan),
            predicate::table_layouts(&planned.table_images),
            predicate::formats(planned.formats),
        ] {
            record_stage(self.scope, self.at, stage.part, decision, None, "-");
        }
        if !planned.table_images.is_empty() {
            for (i, resource) in plan.resources.iter().enumerate() {
                record_stage(
                    self.scope,
                    self.at,
                    stage.part,
                    predicate::image_table(resource.kind),
                    Some(i as u64),
                    "-",
                );
            }
        }
        // The value is consumed by native resource specialization. Here it
        // is only reported, including when no resource spec can be adopted.
        let format_refusal = observed_format_refusal(planned);
        self.source(
            stage,
            sites::PROGRAM_FORMAT,
            Outcome::Exact(format_refusal.is_none()),
            None,
            format_refusal.unwrap_or("-"),
        );
    }

    fn residual(&mut self, stage: Stage, check: Check, why: &'static str) {
        self.check(stage, check, Outcome::Unresolved(why), None, "-");
    }

    fn stage<C: Census>(&mut self, stages: &NativeStages<C>, stage: Stage, registration: Option<StageRegistration>) {
        let vertex = stage.part == VERTEX.part;
        let kind = if vertex {
            StageKind::Vertex
        } else {
            StageKind::Fragment
        };
        record_stage(
            self.scope,
            self.at,
            stage.part,
            predicate::vertex(kind),
            None,
            "-",
        );
        let Some(program) = registration.and_then(|object| self.program(stages, stage, object)) else {
            self.stage_spec(stages, stage, None);
            self.residual(stage, Check::Plan, "program_subtree_unavailable");
            self.residual(
                stage,
                Check::Instruction,
                "instruction_boundaries_unavailable",
            );
            return;
        };
        if program.tainted {
            self.scope.guarded(self.at, "stage_uses_run_all_program_words", |scope| {
                Visit { at: self.at, regs: self.regs, mem: self.mem, unrun: self.unrun, instance_table: self.instance_table, scope }
                    .decoded_stage(stages, stage, kind, program);
            });
        } else {
            self.decoded_stage(stages, stage, kind, program);
        }
    }

    fn decoded_stage<C: Census>(
        &mut self,
        stages: &NativeStages<C>,
        stage: Stage,
        kind: StageKind,
        program: ProgramSample,
    ) {
        let ProgramSample { address: addr, code, instance: slot, tainted } = program;
        let vertex = kind == StageKind::Vertex;
        let src = tainted.then_some("run_all_program_words");
        wiftrans_rdna::program_words(self.scope, self.at, stage.part, &code.words);
        wiftrans_rdna::dpp(self.scope, self.at, stage.part, &code.insts);
        let (stage_kind, rsrc1) = if vertex { (StageKind::Vertex, GS_RSRC1) } else { (StageKind::Fragment, PS_RSRC1) };
        let rsrc1 = self.regs.proven(Space::Sh, rsrc1).then(|| sh(self.regs, rsrc1));
        wiftrans_rdna::float_mode(self.scope, self.at, stage.part, &code.insts, stage_kind, rsrc1);
        wiftrans_rdna::pops_instructions(self.scope, self.at, stage.part, &code.words, &code.insts, stage_kind);
        let color_format = (!vertex).then(|| context(self.regs, SPI_SHADER_COL_FORMAT)).flatten();
        wiftrans_rdna::memory_exports(self.scope, self.at, stage.part, &code.insts, stage_kind, color_format);
        record_stage(
            self.scope,
            self.at,
            stage.part,
            predicate::fragment(kind),
            None,
            "-",
        );
        if vertex {
            let out_control = close_seal::replay_context(self.scope, self.at, close_seal::VS_OUTPUT, self.regs, PA_CL_VS_OUT_CNTL);
            let decision = predicate::context_proof_visit(out_control.is_some(), PA_CL_VS_OUT_CNTL);
            record_stage(
                self.scope,
                self.at,
                stage.part,
                decision,
                out_control.map(u64::from),
                "vertex_output_control_unproved",
            );
            if !decision.passes() {
                self.source(
                    stage,
                    sites::PROGRAM_VS_OUT_PROOF,
                    Outcome::Assumed {
                        pass: true,
                        proof: "vertex_output_control_proven",
                    },
                    None,
                    "-",
                );
            }
            if self.instance_table {
                wiftrans_rdna::vgprs(self.scope, self.at, stage.part, &code.words, &code.insts);
            }
            wiftrans_rdna::position_layout(
                self.scope, self.at, stage.part, &code.insts, out_control, &stages.device.vs_out,
            );
            if out_control.is_none() {
                // These two words are report estimates. Only the output layout used by
                // stage preparation can issue a receipt.
                let reads_layout = matches!(vs_out_spec(&code.insts, 0, &stages.device), Ok(Some(_)));
                debug_assert_eq!(reads_layout, vs_out_spec(&code.insts, 1, &stages.device).is_err());
                let outcome = Outcome::VertexOutputDomain { reads_layout };
                for site in [sites::PROGRAM_VS_OUT, sites::PRE_VS_OUTPUT] {
                    self.source(stage, site, outcome, None, "-");
                }
                self.check(stage, Check::VertexOutput, outcome, None, "-");
                if reads_layout {
                    self.scope.shader_checks.detail(self.at, stage.part, &[
                        format!("vertex_output_layout_constraints=distance_vector_for_each_active_slot,device_clip_cull_and_combined_limits(counts_with_two_base_clip_planes),layer_viewport_feature_and_limit_requirements offer={:?}", stages.device.vs_out).into(),
                    ]);
                }
            }
        }

        let field = Field::UserCount { regs: self.regs, rsrc: stage.rsrc2 };
        let exact = replay_field(self.scope, self.at, field, false);
        let count_proved = close_seal::replay_proof(self.scope, self.at, close_seal::USER_COUNT, field);
        debug_assert_eq!(count_proved, exact);
        let decision = predicate::user_count_visit(count_proved);
        let count = decision
            .passes()
            .then(|| user_count(sh(self.regs, stage.rsrc2)));
        record_stage(
            self.scope,
            self.at,
            stage.part,
            decision,
            count.map(u64::from),
            "USER_SGPR_unproved",
        );
        if !decision.passes() {
            self.source(
                stage,
                sites::PROGRAM_USER_COUNT_PROOF,
                Outcome::Assumed {
                    pass: true,
                    proof: "stage_user_sgpr_count_proven",
                },
                None,
                "-",
            );
        }
        let planned = if let Some(count) = count {
            let plan = wiftrans_rdna::analysis(
                self.scope, self.at, stage.part, &code.words, &code.insts, count, stage.base,
                Default::default(),
            );
            let key = (code.hash, count, stage.base);
            // A hash match does not establish identity for shadow reuse.
            let cached = stages
                .decoded
                .get(&code.hash)
                .filter(|cached| cached.words == code.words)
                .and_then(|_| stages.plans.get(&key).cloned());
            let (result, evidence) = match cached {
                Some(Ok(plan)) => {
                    let evidence = predicate::analysis(&plan.plan);
                    (Ok(plan), evidence)
                }
                // Re-evaluate a negative cached result to recover the predicate
                // evidence under this exact code and count.
                _ => NativeStages::<C>::finish_plan_with(&code, stage.base, plan, |field| {
                    replay_field(self.scope, self.at, field, false)
                }, native_format_plan),
            };
            let reason = result.as_ref().err().copied().unwrap_or("-");
            record_stage(
                self.scope,
                self.at,
                stage.part,
                evidence,
                Some(u64::from(count)),
                reason,
            );
            if let Ok(planned) = &result {
                self.plan_routes(stage, planned);
                self.check(
                    stage,
                    Check::FormatPlan,
                    Outcome::Exact(planned.fmt.is_ok()),
                    None,
                    planned.fmt.as_ref().err().copied().unwrap_or("-"),
                );
            }
            result.ok()
        } else {
            let run = self.scope.shader_checks.seal_run();
            let (plan_bits, format_bits) =
                graphics_plan_domain(self.scope, code.hash, &code.words, stage.base, |batch| {
                        let mut can_plan = 0;
                        let mut can_format = 0;
                        for effective in 0..=32 {
                            // USER_SGPR's 32 through 63 share the production clamp.
                            let encodings = if effective == 32 {
                                u64::MAX << 32
                            } else {
                                1 << effective
                            };
                            let plan = Arc::new(rdna::analysis::analyze_native(&code.insts, effective, stage.base, &Default::default()));
                            let (planned, _) = NativeStages::<C>::finish_plan_with(&code, stage.base, plan, |field| {
                                run.map_or_else(|| field_seal::native_field(field), |run| {
                                    field_seal::trial_field(batch, run, self.at, field, true)
                                })
                            }, native_format_plan);
                            if let Ok(plan) = planned {
                                can_plan |= encodings;
                                // Candidate plans here describe the count partition.
                                // Stage-plan format credit is issued on construction of an adopted plan.
                                if plan.fmt.is_ok() {
                                    can_format |= encodings;
                                }
                            }
                        }
                        (can_plan, can_format)
                    });
            let outcome = Outcome::UserSgprCounts {
                feasible: u64::MAX,
                pass_bits: plan_bits,
            };
            self.check(stage, Check::Plan, outcome, None, "plan_errors");
            for site in [
                sites::PROGRAM_PLAN,
                sites::MAKE_PLAN_ERRORS,
                sites::PRE_PLAN,
            ] {
                self.source(stage, site, outcome, None, "plan_errors");
            }
            if plan_bits != 0 {
                self.check(
                    stage,
                    Check::FormatPlan,
                    Outcome::UserSgprCounts {
                        feasible: plan_bits,
                        pass_bits: format_bits,
                    },
                    None,
                    "-",
                );
            } else {
                self.check(
                    stage,
                    Check::FormatPlan,
                    Outcome::NotApplicable("no_feasible_shader_plan"),
                    None,
                    "-",
                );
            }
            None
        };
        let plan = planned.as_ref().map(|p| p.plan.as_ref());
        wiftrans_rdna::formatted_accesses(self.scope, self.at, stage.part, &code.insts, plan);
        for instruction in &code.insts {
            // Only the native translated-resource list consumes this filter.
            let selected = stage_atomic(instruction);
            record_stage(
                self.scope,
                self.at,
                stage.part,
                predicate::atomic_visit(selected),
                Some(u64::from(instruction.pc)),
                "-",
            );
            translate::preflight::instruction(instruction, plan, |guard| {
                wiftrans_rdna::preflight(self.scope, self.at, stage.part, guard, false);
                self.check(
                    stage,
                    Check::Instruction,
                    guard.pass.map_or(
                        Outcome::Unresolved("instruction_resource_plan_unproved"),
                        |pass| sample(pass, src),
                    ),
                    guard.operand.map(u64::from),
                    guard.name,
                );
            });
        }

        let spec = self.stage_spec(stages, stage, slot);
        if !vertex {
            if let Some(variant) = &spec {
                let mut pop_spec = variant.spec.clone();
                stages.declare_stage(variant.stand_in.as_ref().unwrap_or(self.regs), &code, &mut pop_spec);
                // stage_pre invokes this precedence guard after a plan or
                // descriptor refusal. The shadow retains that prerequisite.
                let why = pops_precedence(&code.insts, &pop_spec);
                self.source(
                    stage,
                    sites::PRE_POPS,
                    Outcome::Assumed {
                        pass: why.is_none(),
                        proof: "earlier_plan_or_resource_error_triggers_pops_precedence",
                    },
                    None,
                    why.map_or("-", |r| r.detail),
                );
            } else {
                self.source(
                    stage,
                    sites::PRE_POPS,
                    Outcome::Unresolved("stage_spec_registers_unproved"),
                    None,
                    "-",
                );
            }
        }
        let assumed_plan = if planned.is_none() && count.is_none() {
            spec.as_ref().and_then(|variant| NativeStages::<C>::make_plan(
                &code, variant.spec.user_sgprs, stage.base
            ).ok())
        } else {
            None
        };
        let resource_plan = planned.as_ref().or(assumed_plan.as_ref());
        let planned_as_captured = planned.is_some();
        let sample_count = count.or_else(|| spec.as_ref().map(|variant| variant.spec.user_sgprs));
        let typed_assumption = spec.as_ref().is_some_and(|variant| variant.stand_in.is_some());
        let partial_spec = spec.as_ref().map(|variant| plain_spec(&variant.spec));
        let full = match (spec, resource_plan, sample_count) {
            (spec, Some(planned), Some(count)) => {
                self.resources(stages, stage, addr, &code, planned, count, spec, !tainted && planned_as_captured)
            }
            _ => {
                self.residual(stage, Check::Resources, "shader_plan_or_user_data_unproved");
                None
            }
        };
        let (plain, origin, post_payload) = full.map_or((None, None, None), |stage| {
            (Some(plain_spec(&stage.spec)), stage.origin, stage.post_payload)
        });
        let src = origin.or(src);
        let plan = resource_plan.map(|planned| planned.plan.as_ref());
        wiftrans_rdna::memory_and_sampler_checks(self.scope, self.at, stage.part, &code.insts, kind, plan, plain.as_ref());
        if let Some(plan) = plan {
            wiftrans_rdna::resource_layout(self.scope, self.at, stage.part, &code.insts, plan, plain.as_ref());
        }
        translate::preflight::program(
            &code.insts,
            plan,
            plain.as_ref(),
            crate::gpu::offer_modes::current().pops_memory_model,
            |guard| {
                wiftrans_rdna::preflight(self.scope, self.at, stage.part, guard, true);
                self.check(
                    stage,
                    Check::TranslationInputs,
                    guard.pass.map_or(
                        Outcome::Unresolved("translation_inputs_unproved"),
                        |pass| reported_spec_result(pass, src, typed_assumption),
                    ),
                    guard.operand.map(u64::from),
                    guard.name,
                );
            },
        );
        if let (Some(spec), Some(plan)) = (plain, plan) {
            let control = context(self.regs, targets::PA_SC_SHADER_CONTROL);
            wiftrans_rdna::pops_protocol(self.scope, self.at, stage.part, &code.words, &code.insts, &spec, control);
            if !vertex {
                let frame = crate::gpu::offer_modes::current().frame(ash::vk::ShaderStageFlags::FRAGMENT);
                wiftrans_rdna::wave_or(self.scope, self.at, stage.part, &code.words, &code.insts, &spec, frame);
            }
            if self.translation(stage, &code, plan, spec, src, typed_assumption)
                && let Some(payload) = post_payload
                && let Some(run) = self.scope.shader_checks.seal_run()
            {
                // Stage post adopts scalar data after lowering and the offer
                // have accepted. An earlier scalar read is only a survey.
                let payload = outcome_seal::scenario(
                    On::seal_batch(self.scope), run, self.at, outcome_seal::PAYLOAD_E[0],
                    rdna::seal::Provenance::Exact { facts: "scalar payload selected after accepting native stage translation" },
                    |evaluation| outcome_seal::adopt_payload(evaluation, payload, |_| (None, true)).0,
                );
                if let Err(refusal) = payload {
                    self.source(stage, sites::POST_PAYLOAD, Outcome::Exact(false), refusal.addr, refusal.detail);
                }
            }
        } else {
            let modes = crate::gpu::offer_modes::current();
            let plan_key = plan.and(count).map(|count| (count, stage.base));
            wiftrans_rdna::graphics_emission(self.scope, self.at, stage.part, &code.words, &code.insts, plan_key, translate::what_if::EmissionInputs {
                stage: stage_kind,
                plan,
                spec: partial_spec.as_ref(),
                wave64: partial_spec.as_ref().map(|spec| spec.wave64),
                local: None,
                pops_memory_model: modes.pops_memory_model,
                prefix_only: false,
                spec_assumption: partial_spec.as_ref().map(|_| "captured graphics stage layout before resource specialization"),
            });
            translate::what_if::lowering_unavailable(&code.insts, "graphics_lowering_inputs_unproved", |row| {
                wiftrans_rdna::record(self.scope, self.at, stage.part, row)
            });
            self.residual(stage, Check::Translation, "SPIRV_lowering_inputs_unproved");
        }
        if plan.is_none_or(|plan| !plan.resources.is_empty()) {
            self.residual(
                stage,
                Check::Probe,
                "private_shader_access_envelope_unproved",
            );
        }
    }

    fn stage_object<C: Census>(
        &mut self,
        stages: &NativeStages<C>,
        stage: Stage,
    ) -> Result<Option<StageRegistration>, &'static str> {
        let address = self.program_address(stage);
        let Some(addr) = address else {
            self.residual(stage, Check::ProgramAddress, "program_registers_unproved");
            return Ok(None);
        };
        // The native registration entry does not consult the registry at zero.
        if addr == 0 {
            return Ok((stage.part == VERTEX.part).then_some(StageRegistration { addr, lookup: None, slot: None }));
        }
        let extra = HeaderAux { mem: self.mem, unrun: self.unrun };
        let version = self.mem.arena.content_stamp().map(|stamp| {
            (stamp, self.unrun.map_or(0, |book| book.log_len()), self.unrun.map_or(0, |book| book.unknown()))
        });
        let registration = graphics_header(self.scope, addr, self.mem.sub, version, |_| {
            stages.inspect_replay_object(addr, &extra)
        });
        self.source(
            stage,
            sites::PROGRAM_OBJECT,
            Outcome::Exact(registration.is_some()),
            Some(addr),
            "shader_registration_unavailable",
        );
        self.route(
            stage,
            sites::PROGRAM_OBJECT_EXIT,
            registration.is_none(),
            Some(addr),
            "stage_skipped_after_registration",
        );
        let (registration, visit, exit) = predicate::object_lookup(registration);
        record_stage(self.scope, self.at, stage.part, visit, Some(addr), "shader_registration_unavailable");
        record_stage(self.scope, self.at, stage.part, exit, Some(addr), "stage_skipped_after_registration");
        let Some((object, lookup)) = registration else {
            self.residual(
                stage,
                Check::Registration,
                "shader_registration_unavailable",
            );
            return Ok(None);
        };
        let registered = outcome_seal::replay(self.scope, self.at, false, outcome_seal::OBJECT_E,
            |evaluation| outcome_seal::adopt_object(evaluation, object),
            || outcome_seal::adopt_object(&mut rdna::seal::Evaluation::off(), object),
        );
        let has_header = registered.as_ref().is_ok_and(|registered| registered.header.is_some());
        let hole = registered.as_ref().err().copied();
        let registration = predicate::registration_visit(hole);
        record_stage(
            self.scope,
            self.at,
            stage.part,
            registration,
            Some(addr),
            hole.unwrap_or("-"),
        );
        // Use the native object's result before looking at its program lookup.
        // A mismatched header can carry Lookup::Absent and still stop the draw.
        let registered = registered?;
        if !has_header {
            self.held_registration(stages, stage, addr);
        }
        let slot = match registered.instance {
            Instance::Slot(slot) => Some(u16::from(slot)),
            Instance::NoSlot | Instance::Unread => None,
        };
        Ok(Some(StageRegistration { addr, lookup: Some(lookup), slot }))
    }

    fn program<C: Census>(
        &mut self,
        stages: &NativeStages<C>,
        stage: Stage,
        StageRegistration { addr, lookup, slot }: StageRegistration,
    ) -> Option<ProgramSample> {
        let lookup = lookup.or_else(|| stages.inspect_object(addr).map(|(_, lookup)| lookup));
        let Some(lookup) = lookup else {
            self.residual(stage, Check::Registration, "shader_program_lookup_unavailable");
            return None;
        };
        let observed = Tried::new(self.mem.arena);
        let mut raw = if let Lookup::Registered { size, .. } = lookup {
            Some(NativeStages::<C>::registered_words(&observed, addr, size))
        } else {
            None
        };
        let (mut words, mut extent_evidence) = match raw.as_ref() {
            Some(Ok(words)) => {
                let (extent, decision) = predicate::program_extent(words);
                (extent.map(|len| words[..len].to_vec()), Some(decision))
            }
            Some(Err(error)) => (Err(*error), None),
            None => (
                NativeStages::<C>::program_words(&observed, addr, lookup),
                None,
            ),
        };
        let byte_ranges = observed.ranges.borrow();
        let missing_ranges: Vec<_> = byte_ranges
            .iter()
            .copied()
            .filter(|&(base, len)| {
                let range = GuestRange { base, len };
                self.unrun.as_ref().is_some_and(|book| book.covers(range))
                    || self.mem.arena.save_hole(range).is_some()
                    || self.mem.arena.gpu_image_dirty(range)
                    || self.mem.images.guest_sync_owed(self.mem.arena, range)
            })
            .collect();
        if !missing_ranges.is_empty() {
            let ranges: Vec<_> = missing_ranges.iter().map(|&(base, len)| GuestRange { base, len }).collect();
            self.stage_writer_refusal(stage, Check::ProgramBytes, &ranges);
        }
        let mut tainted = false;
        if !missing_ranges.is_empty() || words.is_err() && self.mem.sub.is_some() {
            let view = ProgramView { mem: self.mem, unrun: self.unrun, tainted: Cell::new(false), missing: Cell::new(None) };
            if let Lookup::Registered { size, .. } = lookup {
                raw = Some(NativeStages::<C>::registered_words(&view, addr, size));
                words = raw.as_ref().expect("registered read").as_ref().map_err(|&name| name)
                    .and_then(|raw| predicate::program_extent(raw).0.map(|len| raw[..len].to_vec()));
            } else {
                words = NativeStages::<C>::program_words(&view, addr, lookup);
            }
            extent_evidence = None;
            tainted = view.tainted.get();
            if let Some(missing) = view.missing.get().filter(|_| words.is_err()) {
                self.scope.shader_checks.detail(self.at, stage.part, &missing_ranges.iter().map(|&(base, len)| {
                    format!("program_bytes_unavailable bytes=[{base:#x},{:#x}) reason={missing}", u128::from(base) + u128::from(len)).into()
                }).collect::<Vec<_>>());
                let all_unavailable = (0..4).all(|byte| {
                    let at = addr + byte;
                    self.unrun.is_some_and(|book| book.covers(GuestRange { base: at, len: 1 }))
                        || missing == super::super::issue::seam::hole::ARENA_GAP && self.mem.arena.what_if_byte(at).is_none()
                });
                if let Some(domain) = all_unavailable.then(|| writer_domain::single_program_word(stages, self.mem.arena, addr, lookup)).flatten() {
                    self.check(stage, Check::ProgramBytes, domain, Some(addr), "single_program_word_native_decode_domain");
                } else {
                    self.residual(stage, Check::ProgramBytes, "command_version_program_words_unavailable");
                }
                self.source(stage, sites::PROGRAM_DECODE,
                    Outcome::Unresolved("command_version_program_words_unavailable"), Some(addr), "-");
                self.source(stage, sites::PRE_PROGRAM, Outcome::Exact(false), Some(addr), missing);
                return None;
            }
        }
        let origin = tainted.then_some("run_all_program_words");
        let code = words.and_then(|words| {
            let hash = content_hash(&words);
            let cached = outcome_seal::replay_one(self.scope, self.at, outcome_seal::DECODE_CACHE_E[0],
                |evaluation| outcome_seal::adopt_decode_cache(evaluation, &stages.decoded, hash, &words),
            ).unwrap_or_else(|| stages.cached_observed_code(hash, &words));
            let (cached, marker) = predicate::optional(cached, sites::PROGRAM_DECODE_REUSE);
            record_stage(self.scope, self.at, stage.part, marker, Some(addr), "matching_program_decode");
            self.route(
                stage,
                sites::PROGRAM_DECODE_REUSE,
                cached.is_some(),
                Some(addr),
                "matching_program_decode",
            );
            if let Some(code) = cached {
                Ok(code.clone())
            } else {
                NativeStages::<C>::decode_words(words, hash)
            }
        });
        let code = code.map_err(failed);
        let code = if tainted {
            code
        } else {
            outcome_seal::replay(self.scope, self.at, false, outcome_seal::PROGRAM_E,
                |evaluation| outcome_seal::adopt_program(evaluation, code.clone()),
                || stage_program_sealed(code.clone()),
            )
        }.map_err(|error| error.detail);
        let (code, marker) = predicate::program_bytes(code);
        let reason = code.as_ref().err().copied().unwrap_or("-");
        if !tainted {
            record_stage(self.scope, self.at, stage.part, marker, Some(addr), reason);
        }
        self.source(stage, sites::PRE_PROGRAM, sample(code.is_ok(), origin), Some(addr), reason);
        if let Some(decision) = extent_evidence.filter(|evidence| evidence.passes() == code.is_ok())
        {
            record_stage(
                self.scope,
                self.at,
                stage.part,
                decision,
                Some(addr),
                reason,
            );
        } else {
            self.source(
                stage,
                sites::PROGRAM_DECODE,
                sample(code.is_ok(), origin),
                Some(addr),
                reason,
            );
            self.route(
                stage,
                sites::PROGRAM_DECODE_EXIT,
                code.is_err(),
                Some(addr),
                "stage_skipped_after_program_decode",
            );
        }
        match code {
            Ok(code) => {
                self.check(
                    stage,
                    Check::ProgramBytes,
                    sample(true, origin),
                    Some(addr),
                    "-",
                );
                let seen = stages.book.seen.get(&addr).copied();
                let frame = stages.book.frame;
                let stable = predicate::program_stable_visit(replay_field(
                    self.scope, self.at, Field::ProgramStable { seen, hash: code.hash, frame }, false,
                ));
                record_stage(
                    self.scope,
                    self.at,
                    stage.part,
                    stable,
                    Some(addr),
                    refusal::STAGE_CODE_CHANGED,
                );
                if let Some((previous, first)) = seen.filter(|_| !stable.passes()) {
                    // Placing the same observed digests at the first-seen
                    // boundary is only a conditional replay evaluation.
                    debug_assert!(first < frame);
                    let pass = predicate::program_stable(Some((previous, frame)), code.hash, frame).passes();
                    let estimate = rdna::seal::Estimate {
                        row: field_seal::FIRST_FRAME_ROW,
                        outcome: if pass { rdna::seal::Outcome::Pass } else { rdna::seal::Outcome::Fail },
                        premises: field_seal::FIRST_FRAME_PREMISE,
                    };
                    self.check(
                        stage,
                        Check::CodeChanged,
                        Outcome::Assumed {
                            pass: estimate.outcome == rdna::seal::Outcome::Pass,
                            proof: estimate.premises,
                        },
                        Some(addr),
                        refusal::STAGE_CODE_CHANGED,
                    );
                }
                Some(ProgramSample { address: addr, code, instance: slot, tainted })
            }
            Err(why) => {
                self.check(
                    stage,
                    Check::ProgramBytes,
                    sample(false, origin),
                    Some(addr),
                    why,
                );
                if let Some(Ok(words)) = raw {
                    wiftrans_rdna::program_words(self.scope, self.at, stage.part, &words);
                    let mut end = 0;
                    let mut prefix = Vec::new();
                    let result = rdna::visit_native_program(&words, |inst| {
                        end = inst.pc + 4 * u32::from(inst.len);
                        prefix.push(inst);
                        translate::preflight::instruction(&inst, None, |guard| {
                            wiftrans_rdna::preflight(self.scope, self.at, stage.part, guard, false);
                            self.check(
                                stage,
                                Check::Instruction,
                                guard.pass.map_or(
                                    Outcome::Unresolved("instruction_resource_plan_unproved"),
                                    Outcome::Exact,
                                ),
                                guard.operand.map(u64::from),
                                guard.name,
                            );
                        });
                    });
                    let kind = if stage.part == VERTEX.part { StageKind::Vertex } else { StageKind::Fragment };
                    wiftrans_rdna::graphics_emission(self.scope, self.at, stage.part, &words, &prefix, None, translate::what_if::EmissionInputs {
                        stage: kind,
                        plan: None,
                        spec: None,
                        wave64: None,
                        local: None,
                        pops_memory_model: crate::gpu::offer_modes::current().pops_memory_model,
                        prefix_only: true,
                        spec_assumption: None,
                    });
                    if result.is_err() {
                        self.scope.shader_checks.detail(
                            self.at,
                            stage.part,
                            &[format!(
                                "program_suffix bytes=[{:#x},{:#x})",
                                u128::from(addr) + u128::from(end),
                                u128::from(addr) + 4 * words.len() as u128
                            )
                            .into()],
                        );
                    }
                } else if let Lookup::Registered { size, .. } = lookup {
                    self.scope.shader_checks.detail(
                        self.at,
                        stage.part,
                        &[format!(
                            "program_bytes_unavailable bytes=[{addr:#x},{:#x}) reason={why}",
                            u128::from(addr) + size as u128
                        )
                        .into()],
                    );
                } else {
                    self.scope.shader_checks.detail(
                        self.at,
                        stage.part,
                        &[format!("program_suffix bytes=[{addr:#x},unknown) reason={why}").into()],
                    );
                }
                None
            }
        }
    }

    fn stage_spec<C: Census>(
        &mut self,
        stages: &NativeStages<C>,
        stage: Stage,
        slot: Option<u16>,
    ) -> Option<StageVariant> {
        let f = folded();
        let kind = if stage.part == VERTEX.part { StageKind::Vertex } else { StageKind::Fragment };
        let vertex = replay_field(self.scope, self.at, Field::StageVertex(kind), false);
        let site = if vertex {
            sites::PRE_VERTEX_SPEC
        } else {
            sites::PRE_PIXEL_SPEC
        };
        if !vertex {
            // The replay shadow always instantiates COUNT=false. Both
            // native census policies therefore take the disabled class.
            self.source(
                stage,
                sites::PS_CENSUS,
                Outcome::StaticPolicy {
                    taken: false,
                    proof: "pixel_shadow_uses_COUNT_false_for_both_census_classes",
                },
                None,
                "pixel_shadow_never_records_census",
            );
            for slot in 0..8 {
                let info = context(self.regs, CB_COLOR0_INFO + CB_COLOR_STRIDE * slot);
                // The actual MRT slot is assigned inside pixel specialization.
                let exact_class = info.map(pixel_mrt_class);
                // Mesa gfx103 CB_COLOR0_INFO.NUMBER_TYPE bits 10:8.
                // The native match has three dispositions over all eight
                // encodings. Unknown words retain the set for each route.
                for (class, route) in [(0, "float"), (1, "sint"), (2, "uint")] {
                    if exact_class.is_some_and(|actual| actual != class) {
                        continue;
                    }
                    let encodings = info.is_none().then(|| (0..8).filter(|&n| pixel_mrt_class(n << 8) == class)
                        .fold(0u64, |mask, n| mask | 1 << n));
                    let outcome = Outcome::Disposition { route, encodings };
                    record(
                        self.scope,
                        self.at,
                        Check::Site(sites::PS_MRT_CLASS),
                        slot as u8,
                        outcome,
                        info.map(|word| u64::from((word >> 8) & 7)),
                        route,
                    );
                }
            }
            let word = context(self.regs, DB_SHADER_CONTROL);
            let result = word.map(|word| pixel_pops(word, stages.device.pixel_interlock));
            // gfx103 DB_SHADER_CONTROL: the request reads ordered/overlap
            // enable at 16:17 and overlap-sample count at 22:20. Enumerating
            // the five bits leaves every other register field unconstrained.
            let outcome = result.as_ref().map_or_else(
                || field_values(32, |value| {
                    let word = ((value & 3) << 16) | ((value >> 2) << 20);
                    pixel_pops(word, stages.device.pixel_interlock).is_ok()
                }),
                |result| Outcome::Exact(result.is_ok()),
            );
            self.source(
                stage,
                sites::PS_POPS,
                outcome,
                word.map(u64::from),
                result
                    .as_ref()
                    .and_then(|value| value.as_ref().err())
                    .copied()
                    .unwrap_or("-"),
            );
        }
        let (pins, choices, required) = if vertex {
            (
                &f.vertex,
                &f.vertex_choices,
                &[VGT_SHADER_STAGES_EN, PA_CL_VS_OUT_CNTL][..],
            )
        } else {
            (
                &f.pixel,
                &f.pixel_choices,
                &[
                    SPI_PS_IN_CONTROL,
                    SPI_PS_INPUT_ADDR,
                    SPI_PS_INPUT_ENA,
                    SPI_SHADER_COL_FORMAT,
                    SPI_BARYC_CNTL,
                    DB_SHADER_CONTROL,
                    DB_DEPTH_CONTROL,
                    DB_STENCILREFMASK,
                    DB_STENCILREFMASK_BF,
                    DB_STENCIL_CONTROL,
                    DB_ALPHA_TO_MASK,
                    0x28be0,
                    0x28804,
                ][..],
            )
        };
        let regs = self.regs;
        let proved_except_color = required.iter().all(|&r| r == SPI_SHADER_COL_FORMAT || regs.proven_addr(r))
            && pins.iter().all(|p| regs.proven_addr(p.addr))
            && choices.iter().all(|c| regs.proven_addr(c.addr))
            && regs.proven(Space::Sh, stage.rsrc2)
            && regs.proven(Space::Sh, stage.rsrc2 - 1);
        let pixel_slots_proved = || {
            pixel_input_count(targets::ctx(regs, SPI_PS_IN_CONTROL)).is_none_or(|count| {
                (0..count).all(|slot| regs.proven_addr(SPI_PS_INPUT_CNTL_0 + 4 * slot))
            }) && (0..8).all(|slot| regs.proven_addr(CB_COLOR0_INFO + CB_COLOR_STRIDE * slot))
        };
        let exact = proved_except_color && (vertex || regs.proven_addr(SPI_SHADER_COL_FORMAT) && pixel_slots_proved());
        if !vertex && !exact && let Some(run) = self.scope.shader_checks.seal_run() {
            seal_pixel_partitions(stages, regs, self.at, run, On::seal_batch(self.scope));
        }
        let stand_in = if exact {
            None
        } else {
            let (domain, candidate) = spec_domain::domain(stages, regs, vertex, slot);
            self.source(stage, site, domain, None, "stage_register_predicates");
            self.check(stage, Check::StageSpec, domain, None, "stage_register_predicates");
            Some(candidate?)
        };
        let inputs = stand_in.as_ref().unwrap_or(regs);
        let result = if let Some(run) = self.scope.shader_checks.seal_run().filter(|_| stand_in.is_some()) {
            use crate::gpu::native_frame::issue::allwhy::what_if::Policy;
            register_seal::RegisterAdoption {
                batch: <rdna::seal::On as Policy>::seal_batch(self.scope), run, at: self.at,
            }.adopt(stages, inputs, vertex, slot)
        } else {
            let scope = RefCell::new(&mut *self.scope);
            let interface = |regs: &Regs, pins: &[Pin], choices: &[Choice], free: &[(u32, u32)]| {
                let row = outcome_seal::INTERFACE_E[if vertex { 0 } else { 2 }];
                outcome_seal::replay_one(&mut scope.borrow_mut(), self.at, row,
                    |evaluation| outcome_seal::adopt_interface(evaluation, regs, pins, choices, free),
                ).unwrap_or_else(|| native_pixel_interface(regs, pins, choices, free))
            };
            if vertex {
                stages.adopt_vertex_registers(inputs, slot, &mut rdna::seal::Evaluation::off(), interface)
            } else {
                let pixel_run = scope.borrow().shader_checks.seal_run();
                stages.adopt_pixel_registers::<false, true, _, _>(
                    inputs, crate::gpu::offer_modes::current(),
                    &mut rdna::seal::Evaluation::off(), &mut rdna::seal::Evaluation::off(),
                    pixel_seal::RecordPixel {
                        batch: |record: &mut dyn FnMut(&mut rdna::seal::WitnessBatch)| {
                            use crate::gpu::native_frame::issue::allwhy::what_if::Policy;
                            let mut scope = scope.borrow_mut();
                            record(<rdna::seal::On as Policy>::seal_batch(&mut scope));
                        },
                        run: pixel_run,
                        at: self.at, inputs: pixel_seal::Inputs::Exact,
                        barycentric: stages.device.barycentric, next_control: 0,
                    },
                    interface,
                    |slot, word| outcome_seal::replay_mrt_class(&mut scope.borrow_mut(), self.at, slot, word),
                    pixel_pops,
                    |slot, visit, value| {
                        record_stage(&mut scope.borrow_mut(), self.at, slot, visit, value, "what_if_stage_census_disabled");
                    },
                    || close_seal::replay(&mut scope.borrow_mut(), self.at, close_seal::CENSUS,
                        close_seal::census_class::<C>(), close_seal::CENSUS_INPUT,
                        close_seal::adopt_census::<false, C, _>,
                    ).unwrap_or_else(|| close_seal::adopt_census::<false, C, _>(&mut rdna::seal::Evaluation::off())),
                )
            }
        };
        let (result, visit) = predicate::initial_spec(result, vertex);
        if stand_in.is_none() {
            record_stage(self.scope, self.at, stage.part, visit, None, result.as_ref().err().map_or("-", |error| error.detail));
        }
        if stand_in.is_some() {
            if let Ok(spec) = &result {
                self.scope.shader_checks.detail(self.at, stage.part, &[
                    format!("conditional_stage_register_spec={spec:?}").into(),
                ]);
            }
            return result.ok().map(|spec| StageVariant { spec, stand_in });
        }
        self.source(
            stage,
            site,
            Outcome::Exact(result.is_ok()),
            None,
            result.as_ref().err().map_or("-", |error| error.detail),
        );
        self.check(
            stage,
            Check::StageSpec,
            Outcome::Exact(result.is_ok()),
            None,
            result.as_ref().err().map_or("-", |error| error.detail),
        );
        result.ok().map(|spec| StageVariant { spec, stand_in: None })
    }

    #[allow(clippy::too_many_arguments)]
    fn resources<C: Census>(
        &mut self,
        stages: &NativeStages<C>,
        stage: Stage,
        addr: u64,
        code: &Code,
        planned: &Planned,
        count: u16,
        spec: Option<StageVariant>,
        exact_plan: bool,
    ) -> Option<PreparedStage> {
        let exact_stage = exact_plan && spec.as_ref().is_some_and(|variant| variant.stand_in.is_none());
        let field = Field::UserBlock { regs: self.regs, base: stage.user, count };
        let exact = replay_field(self.scope, self.at, field, false);
        let proved = close_seal::replay_proof(self.scope, self.at, close_seal::USER_BLOCK, field);
        debug_assert_eq!(proved, exact);
        let proven_words = predicate::user_words_visit(proved);
        let all_proved = proven_words.passes();
        let mut stand_in = [0; translate::SGPR_DATA_USER as usize];
        let mut missing_users = 0u32;
        for slot in 0..count {
            let reg = stage.user + u32::from(slot);
            let proved = close_seal::replay_proof(self.scope, self.at, close_seal::USER_WORD, Field::UserWord { regs: self.regs, reg });
            let decision = predicate::user_word_visit(proved);
            if let Some(word) = stand_in.get_mut(usize::from(slot)) {
                if proved {
                    *word = sh(self.regs, reg);
                } else {
                    missing_users |= 1 << slot;
                }
            }
            record_stage(
                self.scope,
                self.at,
                stage.part,
                decision,
                Some(reg.into()),
                "user_sgpr_register_proof",
            );
            if !proved {
                self.check(
                    stage,
                    Check::UserSgpr,
                    Outcome::Assumed {
                        pass: true,
                        proof: "declared_user_register_proven",
                    },
                    Some(reg.into()),
                    "-",
                );
            }
        }
        record_stage(
            self.scope,
            self.at,
            stage.part,
            proven_words,
            Some(count.into()),
            "user_sgpr_words_unproved",
        );
        if !all_proved {
            self.source(
                stage,
                sites::PROGRAM_USER_WORDS_PROOF,
                Outcome::Assumed {
                    pass: true,
                    proof: "declared_user_registers_proven",
                },
                Some(count.into()),
                "-",
            );
            self.residual(stage, Check::Resources, "user_sgpr_words_unproved");
            self.residual(stage, Check::StagePayload, "scalar_load_inputs_unproved");
            let variant = spec?;
            self.graphics_probe(stages, stage, code, planned, &variant, stand_in, missing_users);
            // With no resource operands the translator consumes the typed
            // register spec and plan, never the missing user SGPR values.
            if planned.plan.resources.is_empty() && planned.plan.loads.is_empty() {
                let StageVariant { mut spec, stand_in } = variant;
                let inputs = stand_in.as_ref().unwrap_or(self.regs);
                stages.declare_stage(inputs, code, &mut spec);
                stages.finish_stage_spec(inputs, code, planned, &mut spec).ok()?;
                return Some(PreparedStage { spec, origin: None, post_payload: None });
            }
            return None;
        }
        let user = stage_user(self.regs, stage.user, count);
        let guest = Guest {
            arena: self.mem.arena,
            stale: &Default::default(),
            unrun: self.unrun,
            blanket: false,
            log: None,
            sub: self.mem.sub,
            lax: None, watch: (),
        };
        let use_run_all = self.unrun.is_some_and(|book| book.run_all());
        let lax = RefCell::new(Vec::new());
        let run_all = Guest { lax: Some(&lax), ..guest };
        let sgpr = NativeStages::<C>::sgpr_block(&guest, &planned.plan, user, addr, None);
        let payload_error = sgpr.as_ref().err().and_then(|error| error.addr);
        let choose_payload = |exact: &Result<SgprBlock, Refuse>| {
            let unproved = stage_data_unproved(exact.as_ref().err());
            let replacement = if use_run_all && unproved {
                let sampled = NativeStages::<C>::sgpr_block(&run_all, &planned.plan, user, addr, None);
                captured_inputs(&lax).then_some(sampled)
            } else {
                None
            };
            (replacement, !unproved)
        };
        let (sgpr, replaced_payload) =
            outcome_seal::adopt_payload(&mut rdna::seal::Evaluation::off(), sgpr, choose_payload);
        if let Some(base) = payload_error {
            self.stage_writer_refusal(stage, Check::StagePayload, &[GuestRange { base, len: 4 }]);
        }
        if replaced_payload {
            let ranges: Vec<_> = lax.borrow().iter().map(|&(base, _)| GuestRange { base, len: 4 }).collect();
            self.stage_writer_refusal(stage, Check::StagePayload, &ranges);
        }
        let payload_origin = replaced_payload.then_some("run_all_scalar_words");
        // The post-stage gate accepts both immediate and deferred blocks.
        // Deferred bytes are not consumed by this gate.
        let block = sample(sgpr.is_ok(), payload_origin);
        let block_reason = match &sgpr {
            Ok(block) if block.loads.is_empty() => "host_scalar_payload",
            Ok(_) => "deferred_device_scalar_payload",
            Err(error) => error.detail,
        };
        self.source(
            stage,
            sites::POST_PAYLOAD,
            block,
            None,
            block_reason,
        );
        self.check(
            stage,
            Check::StagePayload,
            block,
            None,
            block_reason,
        );
        if payload_origin.is_none() && stage_data_unproved(sgpr.as_ref().err()) {
            if let Some(domain) = writer_domain::scalar_payload::<C>(&guest, self.mem, &planned.plan, user, addr) {
                self.check(stage, Check::StagePayload, domain, None, "scalar_payload_value_independent_at_proved_locations");
            } else {
                self.residual(stage, Check::StagePayload, "no_command_version_scalar_words");
            }
        }
        // Reuse the run-all CPU view only when its bytes actually exist. The
        // empty-table route is separately labelled as a proof assumption.
        lax.borrow_mut().clear();
        let mut stood = Vec::new();
        let mut resource_error = None;
        let mut choose_resources = |exact: &Result<_, Refuse>, stood: &mut Vec<StandIn>| {
            resource_error = exact.as_ref().err().and_then(|error| error.addr);
            let unproved = stage_data_unproved(exact.as_ref().err());
            if use_run_all && unproved {
                let mut substitutions = Vec::new();
                let sampled = stages.resolve(&run_all, planned, user, addr, &mut (), &mut substitutions, None, None);
                if captured_inputs(&lax) {
                    *stood = substitutions;
                    return (Some(sampled), false);
                }
            }
            (None, exact_stage && !unproved && stood.is_empty())
        };
        let (resolved, replaced_resources) = translation_decision!(Resources,
            close_seal::replay(self.scope, self.at, close_seal::RESOURCES, "bound_descriptors", close_seal::RESOURCE_INPUT,
                |evaluation| close_seal::adopt_resources(evaluation, stages, &guest, planned, user, addr, &mut (), &mut stood, &mut choose_resources),
            ).unwrap_or_else(|| close_seal::adopt_resources(&mut rdna::seal::Evaluation::off(),
                stages, &guest, planned, user, addr, &mut (), &mut stood, &mut choose_resources)), |result: &(Result<close_seal::ResolvedResources, Refuse>, bool)| result.0.is_ok());
        if let Some(base) = resource_error {
            self.stage_writer_refusal(stage, Check::Resources, &[GuestRange { base, len: 4 }]);
        }
        if replaced_resources {
            let ranges: Vec<_> = lax.borrow().iter().map(|&(base, _)| GuestRange { base, len: 4 }).collect();
            self.stage_writer_refusal(stage, Check::Resources, &ranges);
        }
        let origin = replaced_resources.then_some("run_all_descriptor_words");
        let empty_table = replay_field(self.scope, self.at, Field::EmptyTable(&stood), false);
        let outcome = if empty_table {
            Outcome::Assumed { pass: resolved.is_ok(), proof: "run_all_empty_image_table" }
        } else {
            sample(resolved.is_ok(), origin)
        };
        self.source(
            stage,
            sites::PRE_FACTS,
            outcome,
            None,
            resolved.as_ref().err().map_or("-", |error| error.detail),
        );
        self.route(
            stage,
            sites::PRE_TABLE_EXTENT,
            empty_table,
            None,
            "stood_in_table_extent",
        );
        self.check(
            stage,
            Check::Resources,
            outcome,
            None,
            resolved.as_ref().err().map_or("-", |error| error.detail),
        );
        if origin.is_none() && stage_data_unproved(resolved.as_ref().err()) {
            if let Some(domain) = writer_domain::descriptor_resources(stages, &guest, self.mem, planned, user, addr) {
                self.check(stage, Check::Resources, domain, None, "graphics_descriptor_checked_fields_domain");
            } else {
                self.residual(stage, Check::Resources, "no_command_version_descriptor_words");
            }
            if let Some(variant) = &spec {
                if planned.plan.resources.is_empty() {
                    self.graphics_probe(stages, stage, code, planned, variant, stand_in, 0);
                } else {
                    self.probe_descriptor_bytes(stage, &guest, code, planned, user, addr);
                }
            }
        }
        if origin.is_none() && resolved.is_err() || payload_origin.is_none() && sgpr.is_err() {
            self.held_stage_inputs(stages, stage, addr, planned, user, origin.is_none() && resolved.is_err(), payload_origin.is_none() && sgpr.is_err());
        }
        let (spec_resources, resources, gpu) = resolved.ok()?;
        let StageVariant { mut spec, stand_in } = spec?;
        let inputs = stand_in.as_ref().unwrap_or(self.regs);
        stages.declare_stage_with(inputs, code, &mut spec, |field| replay_field(self.scope, self.at, field, false));
        spec.resources = spec_resources;
        if empty_table {
            // Same layout the native run-all substitution selected.
            spec.bindless = true;
        }
        NativeStages::<C>::depth_views(self.mem, planned, &resources, &mut spec);
        let facts = Facts {
            spec_resources: Vec::new(),
            resources,
            gpu,
            sgpr,
            reads: Vec::new(),
            stood,
        };
        let specialized = outcome_seal::replay_one(self.scope, self.at, outcome_seal::RESOURCE_SPEC_E[0],
            |evaluation| outcome_seal::adopt_resource_spec(evaluation, planned, &facts, &mut spec).map_err(failed),
        ).unwrap_or_else(|| stage_resource_spec(planned, &facts, &mut spec));
        self.source(
            stage,
            sites::PRE_NATIVE_SPECS,
            sample(specialized.is_ok(), origin),
            None,
            specialized.as_ref().err().map_or("-", |error| error.detail),
        );

        let result = specialized.and_then(|()| {
            record_stage(
                self.scope,
                self.at,
                stage.part,
                predicate::finish_kind(spec.stage),
                None,
                "-",
            );
            let mut marker = None;
            let scope = RefCell::new(&mut *self.scope);
            let result = stages.finish_stage_spec_with::<true>(code, planned, &mut spec,
                |field| replay_field(&mut scope.borrow_mut(), self.at, field, false),
                |spec| {
                    let output = if inputs.proven_addr(PA_CL_VS_OUT_CNTL) && stand_in.is_none() {
                        outcome_seal::replay_one(&mut scope.borrow_mut(), self.at, outcome_seal::VERTEX_OUTPUT_E[0],
                            |evaluation| stages.finish_vertex_output(inputs, &code.insts, spec, evaluation),
                        )
                    } else {
                        None
                    }.unwrap_or_else(|| stages.finish_vertex_output(inputs, &code.insts, spec, &mut rdna::seal::Evaluation::off()));
                    let mut scope = scope.borrow_mut();
                    record_stage(&mut scope, self.at, stage.part, predicate::vertex_output_visit(output.is_ok()),
                        context(inputs, PA_CL_VS_OUT_CNTL).map(u64::from),
                        output.as_ref().err().map_or("-", |error| error.detail));
                    output
                },
                |resources, images, compared| outcome_seal::replay_one(
                    &mut scope.borrow_mut(), self.at, outcome_seal::IMAGE_FORM_E[0],
                    |evaluation| outcome_seal::adopt_image_form(evaluation, resources, images, compared),
                ).unwrap_or_else(|| outcome_seal::adopt_image_form(
                    &mut rdna::seal::Evaluation::off(), resources, images, compared,
                )),
                |visit, reason| marker = Some((visit, reason)),
            );
            if let Some((visit, reason)) = marker {
                record_stage(self.scope, self.at, stage.part, visit, None, reason);
            }
            result
        });
        self.source(
            stage,
            sites::PRE_ONE_FORM_IMAGES,
            result
                .as_ref()
                .map_or_else(
                    |error| if error.detail == "image_type_not_dim" {
                        Outcome::Exact(false)
                    } else {
                        Outcome::NotApplicable("stage_finish_refused_before_image_form")
                    },
                    |()| Outcome::Exact(true),
                ),
            None,
            result.as_ref().err().map_or("-", |error| error.detail),
        );
        self.check(
            stage,
            Check::StageSpec,
            sample(result.is_ok(), origin),
            None,
            result.as_ref().err().map_or("-", |error| error.detail),
        );
        if result.is_ok() && !planned.plan.resources.is_empty() && stand_in.is_none() {
            use crate::gpu::native_frame::issue::allwhy::what_if::shader_probe::{self, GraphicsInputs};
            if origin.is_some() || empty_table || !facts.gpu.is_empty() {
                self.probe_descriptor_bytes(stage, &guest, code, planned, user, addr);
            } else if !self.scope.shader_probes.has_room() {
                self.residual(stage, Check::Probe, "probe_frame_budget");
            } else if !shader_probe::resource_candidate(&code.words, &code.insts, &planned.plan) {
                self.residual(stage, Check::Probe, "probe_graphics_program_outside_execution_envelope");
            } else if !self.scope.shader_probes.admit_graphics_inputs() {
                self.residual(stage, Check::Probe, "probe_graphics_input_check_budget");
            } else {
                let mut private = plain_spec(&spec);
                // These descriptors have already resolved. The private set
                // uses the translator's plain descriptor form and its own
                // resource info block, without the canonical address block.
                private.addresses = false;
                let mut user_words = [0; translate::SGPR_DATA_USER as usize];
                user_words[..user.len()].copy_from_slice(user);
                match GraphicsInputs::inputs(&code.insts, &planned.plan, &private, &facts.resources, self.mem, self.unrun) {
                    Ok(inputs) => shader_probe::graphics(self.scope, self.at, &code.words, &code.insts, &planned.plan, private,
                        user_words, 0, Some(inputs)),
                    Err(missing) => {
                        if let Some(range) = missing.bytes {
                            self.probe_bytes(stage, missing.reason, range);
                        } else {
                            self.residual(stage, Check::Probe, missing.reason);
                        }
                    }
                }
            }
        }
        result.ok().map(|()| {
            let origin = origin.or(empty_table.then_some("run_all_empty_image_table"));
            let payload_exact = exact_stage && origin.is_none() && payload_origin.is_none()
                && !stage_data_unproved(facts.sgpr.as_ref().err());
            PreparedStage { spec, origin, post_payload: payload_exact.then_some(facts.sgpr) }
        })
    }

    fn probe_bytes(&mut self, stage: Stage, reason: &'static str, range: GuestRange) {
        self.scope.shader_checks.detail(self.at, stage.part, &[format!("{reason}={:#x}+{:#x}", range.base, range.len).into()]);
        self.residual(stage, Check::Probe, reason);
    }

    fn probe_descriptor_bytes(&mut self, stage: Stage, guest: &Guest<'_>, code: &Code, planned: &Planned, user: &[u32], addr: u64) {
        use super::super::resolve::Src;
        let image_uses = super::super::images::image_uses(&code.insts, &planned.plan);
        for (index, resource) in planned.plan.resources.iter().enumerate() {
            let reason = match resource.kind {
                ResKind::Buffer => "probe_command_version_vsharp_dword_absent",
                ResKind::Image => "probe_command_version_tsharp_dword_absent",
                ResKind::Sampler => "probe_command_version_ssharp_dword_absent",
                ResKind::ImageTable => "probe_command_version_tsharp_table_absent",
                ResKind::Global => "probe_command_version_global_pointer_absent",
            };
            let mut unlocated = resource.dwords.is_empty();
            let mut words: compute::ReplayImageSources = std::array::from_fn(|_| Err(reason));
            let mut gpu = false;
            for (i, word) in resource.dwords.iter().take(words.len()).enumerate() {
                match guest.chain_prov(word, user, addr) {
                    Ok(Val::Known(value)) => words[i] = Ok(Src::Known(value)),
                    Ok(Val::Gpu(chain)) => {
                        gpu = true;
                        self.scope.shader_checks.detail(self.at, stage.part, &[format!(
                            "graphics_descriptor_device_source resource={index} word={i} first={:#x}+0x4 chain={:?}", chain.base, chain.ops,
                        ).into()]);
                        words[i] = Ok(Src::Chain(chain));
                    }
                    Err(error) => match error.addr {
                        Some(base) => self.probe_bytes(stage, reason, GuestRange { base, len: 4 }),
                        None => unlocated = true,
                    },
                }
            }
            if gpu && !self.scope.shader_probes.request_graphics_descriptor(
                self.at, stage.part, index, resource.kind, image_uses[index], words,
            ) {
                self.residual(stage, Check::Probe, "probe_graphics_descriptor_snapshot_budget");
            }
            if unlocated { self.residual(stage, Check::Probe, reason); }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn graphics_probe<C: Census>(
        &mut self,
        stages: &NativeStages<C>,
        stage: Stage,
        code: &Code,
        planned: &Planned,
        variant: &StageVariant,
        user: [u32; translate::SGPR_DATA_USER as usize],
        missing_users: u32,
    ) {
        if !planned.plan.resources.is_empty() {
            self.residual(stage, Check::Probe, "probe_graphics_descriptor_user_words_absent");
            return;
        }
        let mut spec = variant.spec.clone();
        if variant.stand_in.is_some() || usize::from(spec.user_sgprs) > user.len() {
            self.residual(stage, Check::Probe, "probe_graphics_spec_unproved");
            return;
        }
        stages.declare_stage(self.regs, code, &mut spec);
        if stages.finish_stage_spec(self.regs, code, planned, &mut spec).is_err() {
            self.residual(stage, Check::Probe, "probe_graphics_spec_unproved");
            return;
        }
        crate::gpu::native_frame::issue::allwhy::what_if::shader_probe::graphics(
            self.scope, self.at, &code.words, &code.insts, &planned.plan, plain_spec(&spec), user, missing_users, None,
        );
    }

    fn held_stage_inputs<C: Census>(
        &mut self, stages: &NativeStages<C>, stage: Stage, addr: u64,
        planned: &Planned, user: &[u32], resolve: bool, payload: bool,
    ) {
        let arena = HeldStageArena { mem: self.mem, observed: Default::default(), missing: Default::default() };
        let guest = Guest {
            arena: &arena, stale: &Default::default(), unrun: None,
            blanket: false, log: None, sub: self.mem.sub, lax: None, watch: (),
        };
        let record = |this: &mut Self, check, pass: Option<bool>| {
            let observed = arena.observed.take();
            if let Some((range, why)) = arena.missing.take() {
                this.missing_stage_bytes(stage, check, range, why);
            } else if let Some(pass) = pass.filter(|_| !observed.is_empty()) {
                this.check(stage, check, Outcome::StageTainted { pass, source: "held_stage_input_words" }, Some(content_hash(&observed)), "held_stage_input_words");
            }
        };
        if resolve {
            let mut stood = Vec::new();
            let result = stages.resolve(&guest, planned, user, addr, &mut (), &mut stood, None, None);
            record(self, Check::Resources, stood.is_empty().then_some(result.is_ok()));
        }
        if payload {
            let result = NativeStages::<C>::sgpr_block(&guest, &planned.plan, user, addr, None);
            let pass = match result {
                Ok(block) if !block.loads.is_empty() => None,
                result => Some(result.is_ok()),
            };
            record(self, Check::StagePayload, pass);
        }
    }

    /// Under an explicit equality assumption, lower a fully typed sample
    /// from the accepting register partition. Every descriptor still comes
    /// from the replay's real resolver and proved user data. This sample
    /// neither classifies other specs nor changes the ordinary translation.
    fn stage_writer_refusal(&mut self, stage: Stage, check: Check, ranges: &[GuestRange]) {
        if ranges.is_empty() { return; }
        let Some(detail) = writer_seal::report(self.scope, self.at, check, ranges) else { return; };
        self.scope.shader_checks.detail(self.at, stage.part, &[format!(
            "{} {detail} requested={ranges:?}", check.metadata().0,
        ).into()]);
    }

    fn missing_stage_bytes(&mut self, stage: Stage, check: Check, range: GuestRange, why: &'static str) {
        self.stage_writer_refusal(stage, check, &[range]);
        let pending_gpu = self.mem.arena.gpu_written(range) || self.mem.arena.gpu_image_dirty(range)
            || self.mem.images.guest_sync_owed(self.mem.arena, range);
        let outcome = if pending_gpu { "held_gpu_bytes_unobserved" } else { "held_source_read_failed" };
        self.scope.shader_checks.detail(self.at, stage.part, &[format!(
            "{} {outcome} bytes=[{:#x},{:#x}) submission={:?} checked=saved_program,saved_command_writes_and_submission_pages,saved_descriptor_memory reason={why}",
            check.metadata().0, range.base, u128::from(range.base) + u128::from(range.len), self.mem.sub,
        ).into()]);
        self.check(stage, check, Outcome::Unresolved(why), Some(range.base), outcome);
    }

    fn held_registration<C: Census>(&mut self, stages: &NativeStages<C>, stage: Stage, addr: u64) {
        let unavailable = std::cell::Cell::new(None);
        let read = |base, out: &mut [u8]| {
            let range = GuestRange { base, len: out.len() as u64 };
            read_held_cpu(self.mem, range, out).map_err(|why| unavailable.set(Some((range, why)))).ok()
        };
        match stages.objects.inspect_held_header(addr, &read) {
            Some(StageObject::Hole(refusal::SHADER_HEADER_UNREAD)) => {
                if let Some((range, why)) = unavailable.get() {
                    self.missing_stage_bytes(stage, Check::Registration, range, why);
                }
            }
            Some(StageObject::Absent) => self.residual(stage, Check::Registration, "shader_header_not_found_in_held_scan"),
            Some(object) => self.check(
                stage, Check::Registration, Outcome::StageTainted { pass: predicate::registration(object).0.is_none(), source: "held_shader_header" },
                Some(addr), "held_shader_registration_bytes",
            ),
            None => self.check(stage, Check::Registration,
                Outcome::Unresolved("located_header_address_unavailable"), Some(addr), "no_header_location"),
        }
    }

    fn translation(&mut self, stage: Stage, code: &Code, plan: &Plan, mut spec: Spec, origin: Option<&'static str>, assumed: bool) -> bool {
        spec.code_base = 0;
        let observed = |pass| reported_spec_result(pass, origin, assumed);
        let stage_run = self.scope.shader_checks.seal_run().filter(|_| origin.is_none());
        let run = stage_run.filter(|_| !assumed);
        let route = if run.is_some() { TranslationRoute::GraphicsExactOffer } else { TranslationRoute::Graphics };
        let at = self.at;
        let result = graphics_translation(self.scope, route, code.hash, &code.words, spec, |spec, batch| {
                let modes = crate::gpu::offer_modes::current();
                let lower = |spec: &Spec, visits: &mut Vec<_>| {
                    modes.translate_replay_observed(&code.insts, plan, spec, |row| visits.push(row))
                };
                let mut emission = Vec::new();
                let plain = plain_spec(spec);
                let inputs = lowering_seal::Inputs { modes, code: &code.insts, plan, spec: &plain };
                let translated = if let Some((run, shader, physical)) = run.and_then(|run|
                    Some((run, crate::gpu::offer::shader_current()?, crate::gpu::offer::current()?)))
                {
                    match close_seal::trial(batch, run, at, close_seal::POST, "native_stage_translation", close_seal::POST_INPUT,
                        |evaluation| close_seal::adopt_post(evaluation, inputs, Some(|row| emission.push(row)),
                            || (Some(shader), Some(physical))),
                    ) {
                        Ok(out) | Err(close_seal::PostRefusal::Offer { output: out, .. }) => Ok(out),
                        Err(close_seal::PostRefusal::Lowering(reason)) => Err(reason),
                    }
                } else { match stage_run.filter(|_| assumed) {
                    Some(run) => lowering_seal::observed_lowering(batch, run, at, inputs, |row| emission.push(row)),
                    None => lowering_seal::adopt_lowering(&mut rdna::seal::Evaluation::off(), inputs,
                        Some(|row| emission.push(row)), |_| {}),
                } };
                let (translated, output) = predicate::output(translated);
                // The plain draw translation strips LOD feedback. Observe
                // its stored form separately, using the same fixed-layout
                // selector and the already resolved table and sampler spec.
                // The cache runs this once per established code/spec pair.
                if spec.lod_stats && store_form_bindless(spec)
                    && plan.resources.iter().any(|r| r.kind == ResKind::ImageTable)
                {
                    let lod_spec = Spec { bindless: true, lod_lean: false, ..spec.clone() };
                    let mut stored_visits = Vec::new();
                    let stored = lower(&lod_spec, &mut stored_visits);
                    let offset = translate::what_if::pops_checks::LOD_OFFSET;
                    emission.extend(stored_visits.into_iter().filter(|row| row.site == offset));
                    if stored.is_err() && emission.iter().all(|row| row.site != offset) {
                        emission.push(translate::what_if::Visit {
                            site: offset,
                            operand: None,
                            verdict: translate::what_if::Verdict::Residual("stored_lod_lowering_predecessor_refused"),
                        });
                    }
                }
                match translated {
                    Err(error) => {
                        translate::what_if::lowering_unavailable(
                            &code.insts, "native_translation_incomplete", |row| emission.push(row),
                        );
                        let (_, post) = predicate::result(Err::<(), _>(&error), sites::POST_TRANSLATION);
                        Translation {
                            translated: false,
                            offer: None,
                            detail: vec![error.into()],
                            visits: [Some(output), None, Some(post)],
                            emission,
                        }
                    }
                    Ok(out) => {
                        let offer = crate::gpu::offer::shader_current()
                            .zip(crate::gpu::offer::current())
                            .map(|(shader, physical)| {
                                let result = if let Some(run) = run {
                                    offer_seal::observed(&out.spirv, spec.stage, plan, shader, physical, batch, run, at)
                                } else {
                                    offer_seal::off(&out.spirv, spec.stage, plan, Some(shader), || Some(physical))
                                };
                                result.map_err(|refusal| refusal.detail)
                            });
                        let offer_visit = offer.map(|result| predicate::offer(result).1);
                        let post_visit = offer.map(|result| predicate::result(result, sites::POST_TRANSLATION).1);
                        Translation {
                            translated: true,
                            offer,
                            detail: out.warnings.into_iter().map(Into::into).collect(),
                            visits: [Some(output), offer_visit, post_visit],
                            emission,
                        }
                    }
                }
            });
        wiftrans_rdna::emission(self.scope, self.at, stage.part, &result.emission);
        self.scope
            .shader_checks
            .detail(self.at, stage.part, &result.detail);
        let stage_post = if !result.translated {
            observed(false)
        } else {
            result
                .offer
                .map_or(Outcome::Unresolved("device_offer_unavailable"), |offer| {
                    observed(offer.is_ok())
                })
        };
        if let Some(post) = result.visits[2].filter(|visit| visit.outcome() == stage_post) {
            record_stage(self.scope, self.at, stage.part, post, None, "translate_or_offer_failed");
        } else {
            self.source(stage, sites::POST_TRANSLATION, stage_post, None, "translate_or_offer_failed");
        }
        let translation = observed(result.translated);
        if let Some(output) = result.visits[0].filter(|visit| visit.outcome() == translation) {
            record_stage(self.scope, self.at, stage.part, output, None, "translate_failed");
        } else {
            self.check(stage, Check::Translation, translation, None, "translate_failed");
        }
        if result.translated {
            let (outcome, reason) = result.offer.map_or(
                (Outcome::Unresolved("device_offer_unavailable"), "-"),
                |offer| (observed(offer.is_ok()), offer.err().unwrap_or("-")),
            );
            if let Some(offer) = result.visits[1].filter(|visit| visit.outcome() == outcome) {
                record_stage(self.scope, self.at, stage.part, offer, None, reason);
            } else {
                self.check(stage, Check::Offer, outcome, None, reason);
            }
        } else {
            self.residual(stage, Check::Offer, "translated_module_unavailable");
        }
        result.translated && result.offer.is_some_and(|offer| offer.is_ok())
    }
}
