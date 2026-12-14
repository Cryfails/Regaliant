//! Replay-only stage checks. Read at command entry, before any canonical writes.

use super::*;
use super::field_seal::{Field, replay_field};

mod spec_domain;
#[cfg(test)]
pub(crate) use spec_domain::mrt_seal_fixtures;
mod writer_domain;
#[cfg(test)]
mod native_order_tests;
use crate::gpu::native_pass::direct::{capture, store_id};
use crate::gpu::native_frame::{
    compute::At,
    issue::{
        allwhy::what_if::{
            On, Outcome, Policy, Scope, wiftrans_rdna,
            wiftrans::{Check, Translation, TranslationRoute, finite, graphics_translation, record, record_stage},
            wiftrans_stage as sites,
        },
        seam::BookRef,
    },
    regs::Space,
};

#[allow(clippy::too_many_arguments)]
fn captured_vertex_output<C: Census>(
    scope: &mut Scope, at: At, part: u8, stages: &NativeStages<C>, regs: &Regs, insts: &[rdna::Inst], spec: &mut Spec,
) -> Option<Result<Option<u32>, Refuse>> {
    use std::hash::{DefaultHasher, Hash, Hasher};
    scope.shader_checks.seal_run()?;
    let mut identity = DefaultHasher::new();
    stages.device.vs_out.hash(&mut identity);
    let source = scope.translation_seal.operands(at.cmd(), part, identity.finish(), "selected native vertex output offer");
    let mut position = scope.sealed.take_scratch();
    let result = outcome_seal::replay_one(scope, at, outcome_seal::VERTEX_OUTPUT_E[0], |evaluation| {
        stages.finish_vertex_output(regs, insts, spec, evaluation, |insts, word, device| {
            vs_out_spec_with(insts, word, |layout| {
                {
                    let input = source.check("site.301fe9b4930c.1", u64::from(word))
                        .expect("position layout registered with the translation audit");
                    let mut evaluation = rdna::seal::Evaluation::<rdna::seal::On>::begin(&mut position, || input);
                    layout.check_evaluated(&mut evaluation)?;
                }
                layout.check_offer_sealed(&device.vs_out, 2, &mut position, |check, operand| source.check(check, operand))
            })
        })
    });
    scope.sealed.return_scratch(position);
    result
}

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

#[cfg(test)]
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
) -> Outcome {
    let mut record = |trial: &Regs, inputs| {
        // Each partition is a hypothetical register-plan consumption. It
        // can stop at an earlier native guard and never enters translation.
        stages.adopt_pixel_registers::<false, false, _, _>(
            trial, crate::gpu::offer_modes::current(),
            &mut rdna::seal::Evaluation::off(), &mut rdna::seal::Evaluation::off(),
            pixel_seal::RecordPixel {
                batch: |record: &mut dyn FnMut(&mut rdna::seal::WitnessBatch)| record(batch),
                run: Some(run), at, inputs,
                barycentric: stages.device.barycentric, next_control: 0,
            },
            native_pixel_interface, |_, info| native_mrt_class(info), pixel_pops, |_, _, _| {}, || false,
        )
    };
    let exact = spec_domain::exact_pixel_prefix(regs);
    if matches!(exact, pixel_seal::Inputs::ExactPrefix { mode: true, .. }) {
        let _ = record(regs, exact);
    }
    let mut pass = false;
    let mut fail = false;
    spec_domain::pixel_partitions(regs, &stages.device, |trial, guard, representative| {
        if record(trial, pixel_seal::Inputs::Partition { guard, representative }).is_ok() {
            pass = true;
        } else {
            fail = true;
        }
    });
    spec_domain::outcome(pass, fail)
}

#[cfg(test)]
fn masked(word: Option<u32>, mask: u32, expected: u32) -> Outcome {
    if mask == 0 {
        Outcome::Exact(true)
    } else {
        word.map_or(Outcome::MaskEqual { mask, expected }, |word| {
            Outcome::Exact(word & mask == expected)
        })
    }
}

#[cfg(test)]
fn field_values(encodings: u8, mut passes: impl FnMut(u32) -> bool) -> Outcome {
    let mut pass_bits = 0;
    for value in 0..encodings {
        if passes(u32::from(value)) {
            pass_bits |= 1u64 << value;
        }
    }
    Outcome::Finite { encodings, pass_bits }
}

#[cfg(test)]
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
            Outcome::Exact(field_seal::native_field(field(word)))
        } else {
            let pass = field_seal::native_field(field(pin.want));
            let other = field_seal::native_field(field(pin.want ^ mask));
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
            (Some(value), _) => Outcome::Exact(field_seal::native_field(field(value))),
            (None, Ok(size @ 1..=64)) => field_values(size, |value| field_seal::native_field(field(value))),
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

#[cfg(test)]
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

#[cfg(test)]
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

#[cfg(test)]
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

#[cfg(test)]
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

#[cfg(test)]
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
        // Preserve a proved word. The enabled word is a subset of the address word: with one word proved, the other's extreme
        // values (every bit set, no bit set) bound both outcomes, and they differ unless the proved word decides alone.
        let (all, none) = match (enabled, layout) {
            (Some(a), _) => (
                replay_field(scope, at, Field::InputEnable(a, u32::MAX), true),
                replay_field(scope, at, Field::InputEnable(a, 0), true),
            ),
            (None, b) => (
                replay_field(scope, at, Field::InputEnable(0, b.unwrap_or(0)), true),
                replay_field(scope, at, Field::InputEnable(u32::MAX, b.unwrap_or(0)), true),
            ),
        };
        let enable = if all == none {
            Outcome::Exact(all)
        } else {
            match (enabled, layout) {
                // The address word is proved: the enabled word passes when it has no bit outside it.
                (None, Some(address)) => Outcome::MaskEqual { mask: !address, expected: 0 },
                // The enabled word is proved: the address word passes when it holds every enabled bit.
                (Some(enable), None) => Outcome::MaskEqual { mask: enable, expected: enable },
                _ => Outcome::Relation { domain: "u32xu32", passes_if: "enable & !address == 0" },
            }
        };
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
    let count = surveyed_context(regs, SPI_PS_IN_CONTROL, at, scope).map(pixel_input_total);
    if let Some(count) = count {
        let pass = field_seal::native_field(Field::InputCount(count));
        record_site(
            scope, at, Check::InputCount, sites::PIXEL_COUNT, 0, Outcome::Exact(pass),
            Some(count.into()),
            "ps_in_control_count",
        );
    } else {
        // The combined count has 95 possible totals, more than a Finite bit mask can hold.
        let mut passes = false;
        let mut fails = false;
        for total in 0..=pixel_input_total(u32::MAX) {
            let pass = field_seal::native_field(Field::InputCount(total));
            passes |= pass;
            fails |= !pass;
        }
        let outcome = Outcome::StageSpecDomain { passes, fails };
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
        None => scope.guarded(at, "slot < NUM_INTERP + NUM_PRIM_INTERP && count <= 32", |scope| {
            for slot in 0..32 {
                interpolant(regs, !survey_wrap, at, slot, scope);
            }
        }),
    }
}

#[cfg(test)]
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
                (0x20, "valid_control && OFFSET==32 && FLAT_SHADE==0"),
                (0x21, "valid_control && OFFSET>32 (passthrough input)"),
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
        let bits = field_seal::native_field(Field::InputBits(word & !pixel_input_dup_inert(word), mask));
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
    fn stage_register_domain_retains_fixed_words_without_conditional_lowering() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let words = [0xbf81_0000u32]; // RDNA2 SOPP S_ENDPGM.
        let arena = OneRun { base: ADDR, bytes: words[0].to_le_bytes().to_vec(), save_holes: Vec::new() };
        let mem = StageMem { arena: &arena, images: &NoImages, sub: None, shaders: None };
        let stages: ShaderFixture<NoDiag> = ShaderFixture::new(ADDR, &[END_PGM], Header::Registered, DeviceFacts::default());
        let mut regs = iface_baseline().proven_for_test();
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
        assert_eq!(conditional.shader_test_rows(AT, Check::Translation).count(), 0);
        assert!(!regs.proven_addr(SPI_SHADER_COL_FORMAT));
        regs.write_by_addr(SPI_PS_IN_CONTROL, 32);
        regs.write_by_addr(SPI_PS_INPUT_CNTL_0 + 31 * 4, 0x21);
        let (domain, candidate) = spec_domain::domain(&stages, &regs, false, None);
        assert_eq!(domain, Outcome::InterfaceDomain { success_possible: false, failure_possible: true });
        assert!(candidate.is_none());
    }

    #[test]
    pub(crate) fn program_byte_sample_uses_command_version_or_actual_run_all_view() {
        super::native_order_tests::replay_does_not_retry_an_unread_native_program_with_held_bytes();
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
        super::native_order_tests::descriptor_refusal_blocks_the_scalar_read();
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
                mask: !matching,
                expected: 0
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
                // POS_FLOAT_LOCATION 0 (the pixel centre, `PsWords::pos_center`) and 2 (the sample's position) are taken at a per-sample stage
                // (covspips3, `fixtrreadc` the same); 1 and 3 name no Vulkan state.
                assert_eq!(probe(&regs, sites::PIXEL_POS), Outcome::Exact(pos == 0 || pos == 2));
                assert_eq!(
                    probe(&regs, sites::PIXEL_COVERAGE),
                    Outcome::Exact(cover == 0)
                );
                assert_eq!(
                    lane.pixel_spec_impl::<false>(&regs, mode).is_ok(),
                    (pos == 0 || pos == 2) && cover == 0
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
            let reserved = RESERVED_CONTROL_PROBE;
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
                if invalid { 0x20 | 1 << 10 | 1 << 8 } else { 0x1f },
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
                        Outcome::StageSpecDomain { passes: true, fails: true }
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
                // Every OFFSET is a form (parameter, constant, passthrough) with DEFAULT_VAL 0; the pair no source defines
                // (OFFSET 0x20, FLAT_SHADE, DEFAULT_VAL 1 to 3) is a DEFAULT_VAL value and not in this domain.
                let _ = flat;
                assert!(pass_bits & (1 << offset) != 0, "{offset}");
            }
        }
    }

    #[test]
    fn surveyed_wrap_reports_without_sealing_any_branch() {
        let mask = folded().cntl_mask;
        let reserved_bit = RESERVED_CONTROL_PROBE;
        for offset in 0..64 {
            for flat in 0..2 {
                for wrap in 0..16 {
                    let word = offset | flat << 10 | wrap << 13;
                    // Every OFFSET is a valid form; it needs the per-vertex values when it is a passthrough input (OFFSET above 32, or 32
                    // with FLAT_SHADE) or an interpolated parameter with a wrapped channel.
                    let passthrough = offset > 32 || offset == 32 && flat == 1;
                    let wrapped = offset < 32 && flat == 0 && wrap != 0;
                    let expected = Some(!(passthrough || wrapped));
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
        // The constant, the flat parameter and the plain parameter need nothing of the device; the wrapped parameter and the passthrough input
        // need its per-vertex values.
        assert_eq!(outcomes.len(), 5);
        assert_eq!(outcomes.iter().filter(|(_, result, guarded)| *guarded && *result == Outcome::Exact(true)).count(), 3);
        assert_eq!(outcomes.iter().filter(|(_, result, guarded)| *guarded && *result == Outcome::Exact(false)).count(), 2);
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
            (Header::Registered, RESERVED_CONTROL_PROBE, "translation.stage.object.registered", "translation.pixel.control.bits"),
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
                    let (_, lookup) = stages.inspect_object(ADDR).unwrap();
                    assert_eq!(lookup, Lookup::Absent);
                    assert_eq!(NativeStages::<NoDiag>::program_words(&arena, ADDR, lookup), Ok(vec![END_PGM]));
                }
                assert_eq!(stages.prepare_stages(&regs, &mem).err(), Some(reason));

                let mut scope = Scope::default();
                scope.shader_checks.start_sealed_replay();
                let mut visit = Visit { at: AT, regs: &regs, mem: &mem, unrun: None, scope: &mut scope };
                let stage = if site == ES_PGM_LO { VERTEX } else { PIXEL };
                assert_eq!(visit.stage_object(&stages, stage, ADDR).err(), Some(reason));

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
        // (`translation.pixel.control.offset` is no longer reached: every OFFSET and FLAT_SHADE word has a form, `pixel_input_form`.)
        for branch in ["translation.pixel.control.accept", "translation.pixel.control.bits",
            "translation.field.input_wrap.pass", "translation.field.input_wrap.fail"] {
            assert!(branches.contains(branch), "{branch}");
        }
        assert!(!run(&control, true).0.contains("translation.field.input_wrap.fail"));
        assert!(control.write_by_addr(SPI_PS_INPUT_CNTL_0, RESERVED_CONTROL_PROBE));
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
        for control in [0, RESERVED_CONTROL_PROBE, 0x20 | 1 << 10, 1 << 13] {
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
    fn stage_uses_native_versioned_resource_and_payload_reads() {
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
        for (sub, words, readable) in [(7, 5, true), (8, 5, false), (8, 4, false), (8, 0, false)] {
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
            let resources: Vec<_> = scope.shader_test_rows(AT, Check::Resources).collect();
            assert_eq!(resources, [(0, Outcome::Exact(readable), false)], "sub={sub} words={words}");
            let payload: Vec<_> = scope.shader_test_rows(AT, Check::StagePayload).collect();
            if readable {
                assert_eq!(payload, [(0, Outcome::Exact(true), false)]);
            } else {
                assert!(payload.is_empty(), "{payload:?}");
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
                let mut regs = iface_baseline().proven_for_test();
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
                assert!(report.contains(&format!("reason={}", cs_refusal::PGM_UNDECODABLE)), "{report}");
                assert!(!report.contains("reason=translation_global_lds_unsupported"), "{report}");
                assert!(!report.contains("program_suffix bytes="), "{report}");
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
    fn stage_prepare_and_decode_refusal_preserve_native_outcomes_in_four_whatif_cells() {
        check_parity(StageParity);
    }
}

#[derive(Clone, Copy)]
struct Stage {
    part: u8,
    program: u32,
    rsrc2: u32,
    user: u32,
}

const VERTEX: Stage = Stage {
    part: 0,
    program: ES_PGM_LO,
    rsrc2: GS_RSRC2,
    user: GS_USER_DATA,
};
const PIXEL: Stage = Stage {
    part: 1,
    program: PS_PGM_LO,
    rsrc2: PS_RSRC2,
    user: PS_USER_DATA,
};

impl Stage {
    fn of(kind: StageKind) -> Self {
        if kind == StageKind::Vertex { VERTEX } else { PIXEL }
    }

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
    _instance_table: bool,
    unrun: Option<BookRef<'_>>,
    scope: &mut Scope,
) {
    let mut visit = Visit { at, regs, mem, unrun, scope };
    let (vs, ps) = stage_prepare::addresses(regs);
    let Ok((Some(vertex), pixel)) = stage_prepare::register_pair(vs, ps, |kind, addr| {
        visit.stage_object(stages, Stage::of(kind), addr)
    }) else { return };
    let mut replay = StageOperands { stages, visit: &mut visit, vertex, pixel };
    let Ok((vertex_code, pixel_code)) = stage_prepare::pair(&mut replay, regs, mem, vs, ps, vertex.slot) else { return };
    let pixel_version = pixel_code.map(|code| (ps, code.hash));
    let checked = stage_prepare::note_pair((vs, vertex_code.hash), pixel_version, |kind, (addr, hash), prior| {
        visit.note_code(stages, Stage::of(kind), addr, hash, prior)
    });
    if checked.is_ok() && pixel_version.is_some() {
        visit.semantics(stages, ps);
    }
}

fn sample(pass: bool, source: Option<&'static str>) -> Outcome {
    source.map_or(Outcome::Exact(pass), |source| Outcome::StageTainted { pass, source })
}


struct ReplayFacts {
    native: Facts,
    stage: Stage,
    resource_origin: Option<&'static str>,
    payload_origin: Option<&'static str>,
    payload_unproved: bool,
    payload_writers: Vec<GuestRange>,
}

impl AsRef<Facts> for ReplayFacts {
    fn as_ref(&self) -> &Facts { &self.native }
}

#[derive(Clone, Copy)]
struct StageRegistration {
    lookup: Option<Lookup>,
    slot: Option<u16>,
}

struct StageOperands<'a, 'r, 'm, C: Census> {
    stages: &'a NativeStages<C>,
    visit: &'a mut Visit<'r, 'm>,
    vertex: StageRegistration,
    pixel: Option<StageRegistration>,
}

struct Visit<'a, 'm> {
    at: At,
    regs: &'a Regs,
    mem: &'a StageMem<'m>,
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
                .guarded(self.at, "conditional_research:program_address_proof", |scope| {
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
                            if field_seal::native_field(Field::ProgramHalves { regs: &candidate, lo: stage.program }) {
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

    fn note_code<C: Census>(&mut self, stages: &NativeStages<C>, stage: Stage, addr: u64, hash: u64, vertex: Option<(u64, u64)>) -> Result<(), &'static str> {
        let frame = stages.book.frame;
        let seen = stages.book.seen.get(&addr).copied().or_else(|| {
            vertex.filter(|(vs, _)| *vs == addr).map(|(_, hash)| (hash, frame))
        });
        let result = stages.book.check_code(seen, hash, |field| replay_field(self.scope, self.at, field, false));
        record_stage(self.scope, self.at, stage.part, predicate::program_stable_visit(result.is_ok()),
            Some(addr), refusal::STAGE_CODE_CHANGED);
        result
    }

    fn stage_object<C: Census>(
        &mut self,
        stages: &NativeStages<C>,
        stage: Stage,
        addr: u64,
    ) -> Result<Option<StageRegistration>, &'static str> {
        if self.program_address(stage).is_none() {
            self.residual(stage, Check::ProgramAddress, "program_registers_unproved");
            return Err("program_registers_unproved");
        }
        if stage.part == PIXEL.part {
            let enabled = replay_field(self.scope, self.at, Field::PixelEnable(addr), false);
            record(self.scope, self.at, Check::StageEnable, stage.part, Outcome::Exact(enabled), Some(addr), "-");
            for site in [sites::PROGRAM_PIXEL_DISABLED, sites::PROGRAM_PIXEL_EXIT, sites::SURVEY_PS_DISABLE, sites::SURVEY_PS_DISABLE_EXIT] {
                self.source(stage, site, Outcome::Exact(enabled), Some(addr), "-");
            }
            if !enabled {
                return Ok(None);
            }
        }
        let mut lookup = None;
        let registered = register_with(addr, |addr| {
            let registration = stages.inspect_object(addr);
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
            let Some((object, program_lookup)) = registration else {
                self.residual(stage, Check::Registration, "shader_registration_unavailable");
                return Err("shader_registration_unavailable");
            };
            let registered = outcome_seal::replay(self.scope, self.at, false, outcome_seal::OBJECT_E,
                |evaluation| outcome_seal::adopt_object(evaluation, object),
                || outcome_seal::adopt_object(&mut rdna::seal::Evaluation::off(), object),
            );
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
            lookup = Some(program_lookup);
            registered
        })?;
        let slot = match registered.instance {
            Instance::Slot(slot) => Some(u16::from(slot)),
            Instance::NoSlot | Instance::Unread => None,
        };
        Ok(Some(StageRegistration { lookup, slot }))
    }

    fn program<C: Census>(
        &mut self,
        stages: &NativeStages<C>,
        stage: Stage,
        addr: u64,
        lookup: Option<Lookup>,
    ) -> Result<Arc<Code>, Refuse> {
        let input = stages.program_source(self.mem, addr, || lookup.unwrap_or_else(|| stages.registry.lookup(addr)));
        let unproved: Vec<_> = input.ranges().iter().filter_map(|&(base, len)| {
            let range = GuestRange { base, len };
            (self.unrun.is_some_and(|book| book.covers(range))
                || self.mem.arena.save_hole(range).is_some()
                || self.mem.arena.gpu_image_dirty(range)
                || self.mem.images.guest_sync_owed(self.mem.arena, range)).then_some(range)
        }).collect();
        if !unproved.is_empty() {
            self.stage_writer_refusal(stage, Check::ProgramBytes, &unproved);
            if input.has_input() {
                let reason = "command_version_program_words_unavailable";
                self.residual(stage, Check::ProgramBytes, reason);
                return Err(failed(reason));
            }
        }
        let code = match input {
            ProgramSource::Cached(found) => found.result.clone().map_err(failed),
            ProgramSource::Read { words, .. } => words.and_then(|words| {
                let hash = content_hash(&words);
                let cached = outcome_seal::replay_one(self.scope, self.at, outcome_seal::DECODE_CACHE_E[0],
                    |evaluation| outcome_seal::adopt_decode_cache(evaluation, &stages.decoded, hash, &words),
                ).unwrap_or_else(|| stages.cached_observed_code(hash, &words));
                let (cached, marker) = predicate::optional(cached, sites::PROGRAM_DECODE_REUSE);
                record_stage(self.scope, self.at, stage.part, marker, Some(addr), "matching_program_decode");
                match cached {
                    Some(code) => Ok(code.clone()),
                    None => NativeStages::<C>::decode_words_with(words, hash, |words| {
                        wiftrans_rdna::decode_captured_program(self.scope, self.at, stage.part, words, unproved.is_empty())
                    }),
                }
            }).map_err(failed),
        };
        let code = if unproved.is_empty() {
            outcome_seal::replay(self.scope, self.at, false, outcome_seal::PROGRAM_E,
                |evaluation| outcome_seal::adopt_program(evaluation, code.clone()),
                || stage_program_sealed(code.clone()),
            )
        } else {
            stage_program_sealed(code)
        };
        let (code, marker) = predicate::program_bytes(code);
        let reason = code.as_ref().err().map_or("-", |error| error.detail);
        record_stage(self.scope, self.at, stage.part, marker, Some(addr), reason);
        self.source(stage, sites::PROGRAM_DECODE, Outcome::Exact(code.is_ok()), Some(addr), reason);
        self.route(stage, sites::PROGRAM_DECODE_EXIT, code.is_err(), Some(addr), "stage_skipped_after_program_decode");
        // Decoder shadow visits are meaningful only for a fully decoded program.
        let code = code?;
        wiftrans_rdna::program_words(self.scope, self.at, stage.part, &code.words);
        Ok(code)
    }

    fn stage_spec<C: Census>(
        &mut self,
        stages: &NativeStages<C>,
        stage: Stage,
        slot: Option<u16>,
    ) -> Result<Spec, Refuse> {
        let f = folded();
        let kind = if stage.part == VERTEX.part { StageKind::Vertex } else { StageKind::Fragment };
        let vertex = replay_field(self.scope, self.at, Field::StageVertex(kind), false);
        let site = if vertex {
            sites::PRE_VERTEX_SPEC
        } else {
            sites::PRE_PIXEL_SPEC
        };
        let (pins, choices, required) = if vertex {
            (
                &f.vertex,
                &f.vertex_choices,
                &[VGT_SHADER_STAGES_EN][..],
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
            let control = targets::ctx(regs, SPI_PS_IN_CONTROL);
            pixel_input_count(control).is_none_or(|count| {
                (pixel_primitive_input_count(control) == 0 || regs.proven_addr(SPI_VS_OUT_CONFIG))
                    && (0..count).all(|slot| regs.proven_addr(SPI_PS_INPUT_CNTL_0 + 4 * slot))
            }) && (0..8).all(|slot| regs.proven_addr(CB_COLOR0_INFO + CB_COLOR_STRIDE * slot))
        };
        let exact = proved_except_color && (vertex || regs.proven_addr(SPI_SHADER_COL_FORMAT) && pixel_slots_proved());
        if !exact {
            let domain = if !vertex && let Some(run) = self.scope.shader_checks.seal_run() {
                seal_pixel_partitions(stages, regs, self.at, run, On::seal_batch(self.scope))
            } else {
                spec_domain::domain(stages, regs, vertex, slot).0
            };
            self.source(stage, site, domain, None, "stage_register_predicates");
            self.check(stage, Check::StageSpec, domain, None, "stage_register_predicates");
            // Legal V representatives can close the register guards. They
            // cannot authorize program reads, resource binding or lowering.
            return Err(failed("stage_register_predicates"));
        }
        let result = {
            let scope = RefCell::new(&mut *self.scope);
            let interface = |regs: &Regs, pins: &[Pin], choices: &[Choice], free: &[(u32, u32)]| {
                let row = outcome_seal::INTERFACE_E[if vertex { 0 } else { 2 }];
                let result = outcome_seal::replay_one(&mut scope.borrow_mut(), self.at, row,
                    |evaluation| outcome_seal::adopt_interface(evaluation, regs, pins, choices, free),
                ).unwrap_or_else(|| native_pixel_interface(regs, pins, choices, free));
                record_stage(&mut scope.borrow_mut(), self.at, stage.part, predicate::interface_visit(result, vertex),
                    None, result.unwrap_or("-"));
                result
            };
            if vertex {
                let legacy = |word| {
                    let pass = replay_field(&mut scope.borrow_mut(), self.at, Field::VertexLegacy(word), false);
                    record_site(&mut scope.borrow_mut(), self.at, Check::LegacyStage, sites::VERTEX_LEGACY, 0,
                        Outcome::Exact(pass), Some(u64::from(word)), LEGACY_STAGE_ENABLED);
                    !pass
                };
                stages.adopt_vertex_registers(regs, slot, &mut rdna::seal::Evaluation::off(), legacy, interface)
            } else {
                let pixel_run = scope.borrow().shader_checks.seal_run();
                stages.adopt_pixel_registers::<false, true, _, _>(
                    regs, crate::gpu::offer_modes::current(),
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
                    |word, offered| {
                        let result = pixel_pops(word, offered);
                        record(&mut scope.borrow_mut(), self.at, Check::Site(sites::PS_POPS), stage.part,
                            Outcome::Exact(result.is_ok()), Some(word.into()), result.as_ref().err().copied().unwrap_or("-"));
                        result
                    },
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
        record_stage(self.scope, self.at, stage.part, visit, None,
            result.as_ref().err().map_or("-", |error| error.detail));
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
        result
    }

    fn resources<C: Census>(
        &mut self,
        stages: &NativeStages<C>,
        stage: Stage,
        addr: u64,
        planned: &Planned,
        user: &[u32],
        spec: &Spec,
    ) -> Result<ReplayFacts, Refuse> {
        let count = spec.user_sgprs;
        let proved = close_seal::replay_proof(self.scope, self.at, close_seal::USER_BLOCK,
            Field::UserBlock { regs: self.regs, base: stage.user, count });
        for slot in 0..count {
            let reg = stage.user + u32::from(slot);
            let proved = close_seal::replay_proof(self.scope, self.at, close_seal::USER_WORD,
                Field::UserWord { regs: self.regs, reg });
            record_stage(self.scope, self.at, stage.part, predicate::user_word_visit(proved),
                Some(reg.into()), "user_sgpr_register_proof");
        }
        record_stage(self.scope, self.at, stage.part, predicate::user_words_visit(proved),
            Some(count.into()), "user_sgpr_words_unproved");
        if !proved {
            self.residual(stage, Check::Resources, "user_sgpr_words_unproved");
            return Err(failed("user_sgpr_words_unproved"));
        }

        let lax = RefCell::new(Vec::new());
        let reads = RefCell::new(Vec::new());
        let guest = Guest {
            arena: self.mem.arena, stale: &Default::default(),
            unrun: Some(BookRef::Plain(&stages.none)), blanket: false,
            log: Some(&reads), sub: self.mem.sub,
            lax: stages.run_all.then_some(&lax), watch: (),
        };
        let unrun = self.unrun;
        let read_from_unrun = |reads: &[(u64, u64)]| reads.iter().any(|&(base, len)| {
            unrun.is_some_and(|book| book.covers(GuestRange { base, len }))
        });
        let missing = || lax.borrow().iter().any(|&(_, reason)| reason == super::super::issue::seam::hole::ARENA_GAP)
            || read_from_unrun(&reads.borrow());
        let mut stood = Vec::new();
        let mut resource_origin = None;
        let mut facts = stage_prepare::read_facts(|| {
            let choose = |_: &Result<close_seal::ResolvedResources, Refuse>, stood: &mut Vec<StandIn>| {
                (None, lax.borrow().is_empty() && stood.is_empty() && !read_from_unrun(&reads.borrow()))
            };
            let (resolved, _) = close_seal::replay(self.scope, self.at, close_seal::RESOURCES,
                "bound_descriptors", close_seal::RESOURCE_INPUT,
                |evaluation| close_seal::adopt_resources(evaluation, stages, &guest, planned, user, addr, &mut (), &mut stood, choose),
            ).unwrap_or_else(|| close_seal::adopt_resources(&mut rdna::seal::Evaluation::off(),
                stages, &guest, planned, user, addr, &mut (), &mut stood, choose));
            resource_origin = if !lax.borrow().is_empty() {
                Some("run_all_descriptor_words")
            } else {
                uses_empty_table(&stood).then_some("run_all_empty_image_table")
            };
            let unproved = missing();
            let reason = resolved.as_ref().err().map_or("-", |error| error.detail);
            let result = if unproved && resolved.is_ok() {
                Outcome::Unresolved("command_version_descriptor_words_unavailable")
            } else {
                sample(resolved.is_ok(), resource_origin)
            };
            self.source(stage, sites::PRE_FACTS, result, None, reason);
            self.check(stage, Check::Resources, result, None, reason);
            if let Err(error) = resolved {
                if let Some(base) = error.addr {
                    self.stage_writer_refusal(stage, Check::Resources, &[GuestRange { base, len: 4 }]);
                }
                return Err(error);
            }
            if unproved {
                return Err(failed("command_version_descriptor_words_unavailable"));
            }
            if resource_origin.is_some() {
                let ranges: Vec<_> = lax.borrow().iter().map(|&(base, _)| GuestRange { base, len: 4 }).collect();
                self.stage_writer_refusal(stage, Check::Resources, &ranges);
            }
            lax.borrow_mut().clear();
            reads.borrow_mut().clear();
            resolved
        }, || NativeStages::<C>::sgpr_block(&guest, &planned.plan, user, addr, None))?;

        let payload_origin = (!lax.borrow().is_empty()).then_some("run_all_scalar_words");
        let payload_unproved = missing();
        let mut payload_writers: Vec<_> = lax.borrow().iter().map(|&(base, _)| GuestRange { base, len: 4 }).collect();
        if let Some(base) = facts.sgpr.as_ref().err().and_then(|error| error.addr) {
            payload_writers.push(GuestRange { base, len: 4 });
        }
        facts.stood = stood;
        Ok(ReplayFacts { native: facts, stage, resource_origin, payload_origin, payload_unproved, payload_writers })
    }

    fn specialized(&mut self, facts: &ReplayFacts, result: &Result<(), Refuse>) {
        let stage = facts.stage;
        self.source(
            stage,
            sites::PRE_ONE_FORM_IMAGES,
            result.as_ref().map_or_else(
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
        self.check(stage, Check::StageSpec, sample(result.is_ok(), facts.resource_origin),
            None, result.as_ref().err().map_or("-", |error| error.detail));
    }

    fn stage_writer_refusal(&mut self, stage: Stage, check: Check, ranges: &[GuestRange]) {
        writer_seal::capture(self.scope, self.at, stage.part, check, ranges);
    }

    fn translation(&mut self, stage: Stage, code: &Code, plan: &Plan, spec: &Spec, origin: Option<&'static str>) -> Result<(), Refuse> {
        let observed = |pass| sample(pass, origin);
        let offers = || (crate::gpu::offer::shader_current(), crate::gpu::offer::current());
        let (shader, physical) = offers();
        let recorded_offer = shader.zip(physical);
        let run = self.scope.shader_checks.seal_run().filter(|_| origin.is_none() && recorded_offer.is_some());
        let route = if run.is_some() { TranslationRoute::GraphicsExactOffer } else { TranslationRoute::Graphics };
        let at = self.at;
        let result = graphics_translation(self.scope, route, code.hash, &code.words, spec.clone(), |spec, batch, capture| {
            let mut emission = Vec::new();
            let modes = crate::gpu::offer_modes::current();
            let plain = plain_spec(spec);
            let inputs = lowering_seal::Inputs { modes, code: &code.insts, plan, spec: &plain };
            let adoption = if let Some(run) = run {
                let operands = capture.lowering_operands(at.cmd(), stage.part, modes.digest_bits(),
                    "captured graphics specialization", code.hash, &plain);
                let native = modes.translate_sealed::<true>(&code.insts, plan, &plain, batch, operands, |row| emission.push(row));
                let lower = || lowering_seal::adopt_lowering_with(&mut rdna::seal::Evaluation::off(), || native, |_| {});
                close_seal::trial(batch, run, at, close_seal::POST, "native_stage_translation", close_seal::POST_INPUT,
                    |evaluation| close_seal::adopt_post_with(evaluation, inputs, lower, offers))
            } else {
                close_seal::adopt_post(&mut rdna::seal::Evaluation::off(), inputs, Some(|row| emission.push(row)), offers)
            };
            let (output, offer) = match adoption {
                Ok(output) => (output, recorded_offer.map(|_| Ok(()))),
                Err(close_seal::PostRefusal::Offer { output, reason }) => (output, Some(Err(reason.detail))),
                Err(close_seal::PostRefusal::Lowering(reason)) => {
                    let (_, output) = predicate::output(Err::<Output, _>(reason.clone()));
                    let (_, post) = predicate::result(Err::<(), _>(&reason), sites::POST_TRANSLATION);
                    return Translation {
                        translated: false, offer: None, detail: vec![reason.into()],
                        visits: [Some(output), None, Some(post)], emission,
                    };
                }
            };
            // The plain draw translation strips LOD feedback. Once it lowered, observe its
            // stored form separately, using the same fixed-layout selector and the already
            // resolved table and sampler spec. A refused plain lowering never reaches here.
            // The cache runs this once per established code/spec pair.
            if spec.lod_stats && store_form_bindless(spec)
                && plan.resources.iter().any(|r| r.kind == ResKind::ImageTable)
            {
                let lod_spec = Spec { bindless: true, lod_lean: false, ..spec.clone() };
                let mut stored_visits = Vec::new();
                let stored = modes.translate_replay_observed(&code.insts, plan, &lod_spec, |row| stored_visits.push(row));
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
            if let Some(run) = run && let Some((shader, physical)) = recorded_offer {
                // This is the same native offer predicate reached by adopt_post.
                let sealed = offer_seal::observed(&output.spirv, spec.stage, plan, shader, physical, batch, run, at);
                debug_assert_eq!(Some(sealed.map_err(|error| error.detail)), offer);
            }
            let (_, translated) = predicate::output(Ok::<_, String>(()));
            let offer_visit = offer.map(|result| predicate::offer(result).1);
            let post = predicate::result(offer.unwrap_or(Ok(())), sites::POST_TRANSLATION).1;
            Translation {
                translated: true, offer,
                detail: output.warnings.into_iter().map(Into::into).collect(),
                visits: [Some(translated), offer_visit, Some(post)], emission,
            }
        });
        wiftrans_rdna::emission(self.scope, self.at, stage.part, &result.emission);
        self.scope.shader_checks.detail(self.at, stage.part, &result.detail);
        let accepted = result.translated && result.offer.is_none_or(|offer| offer.is_ok());
        if let Some(post) = result.visits[2].filter(|visit| visit.outcome() == observed(accepted)) {
            record_stage(self.scope, self.at, stage.part, post, None, "translate_or_offer_failed");
        } else {
            self.source(stage, sites::POST_TRANSLATION, observed(accepted), None, "translate_or_offer_failed");
        }
        if let Some(output) = result.visits[0].filter(|visit| visit.outcome() == observed(result.translated)) {
            record_stage(self.scope, self.at, stage.part, output, None, "translate_failed");
        } else {
            self.check(stage, Check::Translation, observed(result.translated), None, "translate_failed");
        }
        if let Some(offer) = result.offer {
            let reason = offer.err().unwrap_or("-");
            if let Some(visit) = result.visits[1].filter(|visit| visit.outcome() == observed(offer.is_ok())) {
                record_stage(self.scope, self.at, stage.part, visit, None, reason);
            } else {
                self.check(stage, Check::Offer, observed(offer.is_ok()), None, reason);
            }
        }
        if !result.translated {
            let reason = result.detail.first().expect("native lowering gave a refusal");
            return Err(named_lowering_refusal(reason).unwrap_or_else(|| failed("translate_failed")));
        }
        result.offer.unwrap_or(Ok(())).map_err(failed)
    }
}

impl<C: Census> stage_prepare::Operands for StageOperands<'_, '_, '_, C> {
    type Facts = ReplayFacts;
    type Lowered = ();
    type Stage = Arc<Code>;

    fn spec(&mut self, kind: StageKind, _: &Regs, slot: Option<u16>) -> Result<Spec, Refuse> {
        let stage = Stage::of(kind);
        record_stage(self.visit.scope, self.visit.at, stage.part, predicate::vertex(kind), None, "-");
        self.visit.stage_spec(self.stages, stage, slot)
    }

    fn program(&mut self, kind: StageKind, _: &StageMem<'_>, addr: u64) -> Result<Arc<Code>, Refuse> {
        let stage = Stage::of(kind);
        let registration = if kind == StageKind::Vertex { self.vertex } else {
            self.pixel.expect("nonzero pixel address has a registration")
        };
        self.visit.program(self.stages, stage, addr, registration.lookup)
    }

    fn declaration(&mut self, regs: &Regs, code: &Code, spec: &mut Spec) {
        let Visit { scope, at, .. } = &mut *self.visit;
        self.stages.declare_stage_with(regs, code, spec, |field| replay_field(scope, *at, field, false));
    }

    fn plan(&mut self, code: &Code, spec: &Spec) -> Result<Arc<Planned>, Refuse> {
        let visit = &mut *self.visit;
        let stage = Stage::of(spec.stage);
        let count = spec.user_sgprs;
        let field = Field::UserCount { regs: visit.regs, rsrc: stage.rsrc2 };
        let count_proved = close_seal::replay_proof(visit.scope, visit.at, close_seal::USER_COUNT, field);
        record_stage(visit.scope, visit.at, stage.part, predicate::user_count_visit(count_proved),
            Some(u64::from(count)), "USER_SGPR_unproved");

        let key = (code.hash, count, spec.user_base);
        let cached = self.stages.decoded.get(&code.hash).filter(|cached| cached.words == code.words)
            .and_then(|_| self.stages.cached_plan(key));
        let (result, evidence) = match cached {
            Some(Ok(plan)) => (Ok(plan.clone()), predicate::analysis(&plan.plan)),
            Some(Err(reason)) => (Err(*reason), predicate::analysis_visit(false)),
            None => {
                let plan = wiftrans_rdna::analysis(
                    visit.scope, visit.at, stage.part, &code.words, &code.insts, count, spec.user_base,
                    Default::default(),
                );
                NativeStages::<C>::finish_plan_with(code, spec.user_base, plan, |field| {
                    replay_field(visit.scope, visit.at, field, false)
                }, native_format_plan)
            }
        };
        record_stage(visit.scope, visit.at, stage.part, evidence, Some(u64::from(count)),
            result.as_ref().err().copied().unwrap_or("-"));
        let planned = result.map_err(failed)?;
        visit.plan_routes(stage, &planned);
        visit.check(stage, Check::FormatPlan, Outcome::Exact(planned.fmt.is_ok()), None,
            planned.fmt.as_ref().err().copied().unwrap_or("-"));
        Ok(planned)
    }

    fn facts(&mut self, _: &Regs, _: &StageMem<'_>, _: &Code, planned: &Planned, user: &[u32], addr: u64, spec: &Spec) -> Result<ReplayFacts, Refuse> {
        self.visit.resources(self.stages, Stage::of(spec.stage), addr, planned, user, spec)
    }

    fn pops_precedence(&mut self, code: &Code, spec: &Spec, original: Refuse) -> Refuse {
        // A missing replay operand cannot supply an adopted native refusal.
        if matches!(original.detail, "user_sgpr_words_unproved" | "command_version_descriptor_words_unavailable") {
            return original;
        }
        let visit = &mut *self.visit;
        let reason = close_seal::replay(visit.scope, visit.at, close_seal::POPS, "native_pre_refusal",
            close_seal::POPS_INPUT, |evaluation| {
                close_seal::preserve_pops(evaluation, &code.insts, spec, original)
            }).unwrap_or_else(|| close_seal::preserve_pops(
                &mut rdna::seal::Evaluation::off(), &code.insts, spec, original,
            ));
        visit.source(Stage::of(spec.stage), sites::PRE_POPS, Outcome::Exact(false), reason.addr, reason.detail);
        reason
    }

    fn resource_spec(&mut self, planned: &Planned, facts: &ReplayFacts, spec: &mut Spec) -> Result<(), Refuse> {
        let visit = &mut *self.visit;
        let result = if facts.resource_origin.is_none() {
            outcome_seal::replay_one(visit.scope, visit.at, outcome_seal::RESOURCE_SPEC_E[0],
                |evaluation| outcome_seal::adopt_resource_spec(evaluation, planned, &facts.native, spec).map_err(failed),
            )
        } else {
            None
        }.unwrap_or_else(|| stage_resource_spec(planned, &facts.native, spec));
        visit.source(facts.stage, sites::PRE_NATIVE_SPECS, sample(result.is_ok(), facts.resource_origin),
            None, result.as_ref().err().map_or("-", |error| error.detail));
        if result.is_err() {
            visit.specialized(facts, &result);
        }
        result
    }

    fn finish_spec(&mut self, regs: &Regs, code: &Code, planned: &Planned, facts: &ReplayFacts, spec: &mut Spec) -> Result<(), Refuse> {
        let visit = &mut *self.visit;
        let stage = facts.stage;
        let at = visit.at;
        let origin = facts.resource_origin;
        record_stage(visit.scope, at, stage.part, predicate::finish_kind(spec.stage), None, "-");
        let mut marker = None;
        let scope = RefCell::new(&mut *visit.scope);
        let result = self.stages.finish_stage_spec_with::<true>(code, planned, spec,
            |field| replay_field(&mut scope.borrow_mut(), at, field, false),
            |spec| {
                let output = if close_seal::replay_context(
                    &mut scope.borrow_mut(), at, close_seal::VS_OUTPUT, regs, PA_CL_VS_OUT_CNTL,
                ).is_some() && origin.is_none() {
                    captured_vertex_output(&mut scope.borrow_mut(), at, stage.part, self.stages, regs, &code.insts, spec)
                } else {
                    None
                }.unwrap_or_else(|| self.stages.finish_vertex_output(regs, &code.insts, spec, &mut rdna::seal::Evaluation::off(), vs_out_spec));
                record_stage(&mut scope.borrow_mut(), at, stage.part, predicate::vertex_output_visit(output.is_ok()),
                    context(regs, PA_CL_VS_OUT_CNTL).map(u64::from),
                    output.as_ref().err().map_or("-", |error| error.detail));
                output
            },
            |resources, images, compared| {
                let observed = origin.is_none().then(|| outcome_seal::replay_one(
                    &mut scope.borrow_mut(), at, outcome_seal::IMAGE_FORM_E[0],
                    |evaluation| outcome_seal::adopt_image_form(evaluation, resources, images, compared),
                )).flatten();
                observed.unwrap_or_else(|| outcome_seal::adopt_image_form(
                    &mut rdna::seal::Evaluation::off(), resources, images, compared,
                ))
            },
            |visit, reason| marker = Some((visit, reason)),
        );
        if let Some((marker, reason)) = marker {
            record_stage(visit.scope, at, stage.part, marker, None, reason);
        }
        visit.specialized(facts, &result);
        result
    }

    fn lower(&mut self, code: &Code, plan: &Arc<Plan>, spec: Spec, facts: &ReplayFacts) -> Result<(), Refuse> {
        self.visit.translation(facts.stage, code, plan, &spec, facts.resource_origin)
    }

    fn payload(&mut self, facts: &ReplayFacts) -> Result<SgprBlock, Refuse> {
        let visit = &mut *self.visit;
        let stage = facts.stage;
        visit.stage_writer_refusal(stage, Check::StagePayload, &facts.payload_writers);
        if facts.payload_unproved {
            let reason = "no_command_version_scalar_words";
            visit.residual(stage, Check::StagePayload, reason);
            return Err(failed(reason));
        }
        let result = if facts.payload_origin.is_none() {
            outcome_seal::replay_one(visit.scope, visit.at, outcome_seal::PAYLOAD_E[0], |evaluation| {
                outcome_seal::adopt_payload(evaluation, facts.native.sgpr.clone(), |_| (None, true)).0
            }).unwrap_or_else(|| stage_payload(facts.native.sgpr.clone()))
        } else {
            stage_payload(facts.native.sgpr.clone())
        };
        let block = sample(result.is_ok(), facts.payload_origin);
        let reason = match &result {
            Ok(block) if block.loads.is_empty() => "host_scalar_payload",
            Ok(_) => "deferred_device_scalar_payload",
            Err(error) => error.detail,
        };
        visit.source(stage, sites::POST_PAYLOAD, block, None, reason);
        visit.check(stage, Check::StagePayload, block, None, reason);
        result
    }

    fn stage(code: Arc<Code>, _: Arc<Planned>, _: (), _: ReplayFacts, _: SgprBlock) -> Arc<Code> {
        code
    }
}
