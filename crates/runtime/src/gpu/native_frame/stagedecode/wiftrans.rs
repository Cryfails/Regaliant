//! Replay-only stage checks. Read at command entry, before any canonical writes.

use super::*;

mod spec_domain;

use crate::gpu::native_frame::{
    compute::At,
    issue::{
        allwhy::what_if::{
            Outcome, Scope,
            wiftrans::{Check, Translation, finite, record, record_stage},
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

fn masked(word: Option<u32>, mask: u32, expected: u32) -> Outcome {
    if mask == 0 {
        Outcome::Exact(true)
    } else {
        word.map_or(Outcome::MaskEqual { mask, expected }, |word| {
            Outcome::Exact(word & mask == expected)
        })
    }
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
        let (refusal, decision) = predicate::interface(regs, pins, choices, free, part == 0);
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
        if let Some(word) = known {
            record_stage(
                scope,
                at,
                part,
                predicate::pin(pin, mask, word),
                Some(pin.addr.into()),
                pin.refusal,
            );
            continue;
        }
        record(
            scope,
            at,
            Check::Pin,
            part,
            masked(known, mask, pin.want & mask),
            Some(u64::from(pin.addr)),
            pin.refusal,
        );
    }
    for choice in choices {
        let known = regs
            .proven_addr(choice.addr)
            .then(|| (iface_read(regs, choice.sp, choice.addr) >> choice.lo) & choice.mask);
        if let Some(value) = known {
            record_stage(
                scope,
                at,
                part,
                predicate::choice(choice, value),
                Some(choice.addr.into()),
                choice.refusal,
            );
            continue;
        }
        let outcome = match u8::try_from(choice.mask + 1) {
            Ok(size @ 1..=64) => finite(known, size, |value| choice_accepts(choice, value)),
            _ => known.map_or(Outcome::Unresolved("interface_choice_domain"), |value| {
                Outcome::Exact(choice_accepts(choice, value))
            }),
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
    if let Some((aa, iter)) = aa.zip(iter) {
        let decision = predicate::sample_mode_fields(aa, iter);
        record_stage(scope, at, 1, decision, Some(u64::from(aa * 8 + iter)), "-");
        return Some(decision.passes());
    }
    // Mesa gfx103 PA_SC_AA_CONFIG.MSAA_NUM_SAMPLES and DB_EQAA.PS_ITER_SAMPLES
    // are independent three-bit fields. The same production decode evaluates
    // each feasible pair, including encodings the native mode cannot use.
    let mut feasible = 0;
    let mut pass_bits = 0;
    for raster in 0..8 {
        for shader in 0..8 {
            if aa.is_none_or(|aa| aa == raster) && iter.is_none_or(|iter| iter == shader) {
                let bit = 1u64 << (raster * 8 + shader);
                feasible |= bit;
                if predicate::sample_mode_fields(raster, shader).passes() {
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
    let position = if per_sample {
        finite(pos.map(|word| word >> 16 & 3), 4, |field| {
            !sample_position_bad(field << 16)
        })
    } else {
        Outcome::NotApplicable("not_per_sample")
    };
    let cover = if per_sample {
        finite(coverage.map(|word| word >> 14 & 1), 2, |field| {
            !sample_coverage_bad(field << 14)
        })
    } else {
        Outcome::NotApplicable("not_per_sample")
    };
    if let Some(word) = pos.filter(|_| per_sample) {
        record_stage(
            scope,
            at,
            0,
            predicate::sample_position(word),
            Some(word.into()),
            "ps_per_sample_pos_float_location",
        );
    } else {
        record_site(
            scope,
            at,
            Check::SamplePosition,
            sites::PIXEL_POS,
            0,
            position,
            pos.map(u64::from),
            "ps_per_sample_pos_float_location",
        );
    }
    if let Some(word) = coverage.filter(|_| per_sample) {
        record_stage(
            scope,
            at,
            0,
            predicate::sample_coverage(word),
            Some(word.into()),
            "ps_per_sample_coverage",
        );
    } else {
        record_site(
            scope,
            at,
            Check::SampleCoverage,
            sites::PIXEL_COVERAGE,
            0,
            cover,
            coverage.map(u64::from),
            "ps_per_sample_coverage",
        );
    }
}

fn surveyed_context(regs: &Regs, addr: u32, at: At, scope: &mut Scope) -> Option<u32> {
    let decision = predicate::context_proof(regs, addr);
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
    decision.passes().then(|| targets::ctx(regs, addr))
}

fn pixel_registers(regs: &Regs, barycentric: bool, at: At, scope: &mut Scope) {
    let applies = predicate::survey_sample_applies(survey_sample_mode(regs));
    record_stage(scope, at, 1, applies, None, "-");
    match samples(regs, at, scope) {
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
        record_stage(
            scope,
            at,
            0,
            predicate::input_enable(a, b),
            Some(u64::from(a) << 32 | u64::from(b)),
            "ps_input_ena",
        );
    } else {
        let enable = enabled
            .or(layout)
            .map_or(Outcome::WordEquality, |expected| Outcome::MaskEqual {
                mask: u32::MAX,
                expected,
            });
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
        record_stage(
            scope,
            at,
            0,
            predicate::input_count(count),
            Some(count.into()),
            "ps_in_control_count",
        );
    } else {
        let outcome = finite(None, 64, |field| pixel_input_count(field).is_some());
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
    record_stage(scope, at, 1, predicate::survey_barycentric(barycentric), None, "-");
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
                    interpolant(regs, barycentric, at, slot, scope);
                }
            }
        }
        None => scope.guarded(at, "slot < NUM_INTERP && NUM_INTERP <= 32", |scope| {
            for slot in 0..32 {
                interpolant(regs, barycentric, at, slot, scope);
            }
        }),
    }
}

fn interpolant(regs: &Regs, barycentric: bool, at: At, slot: u8, scope: &mut Scope) {
    let word = context(regs, SPI_PS_INPUT_CNTL_0 + 4 * u32::from(slot));
    let mask = folded().cntl_mask;
    if !barycentric {
        if let Some(word) = word {
            if let Some(visit) = predicate::survey_wrap::<true>(word, mask) {
                record_stage(scope, at, slot, visit, Some(word.into()), translate::CYL_WRAP_UNOFFERED);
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
                    if let Some(visit) = predicate::survey_wrap::<true>(representative, mask) {
                        record_stage(scope, at, slot, visit, Some(representative.into()), translate::CYL_WRAP_UNOFFERED);
                    }
                });
            }
        }
    }
    if let Some(word) = word {
        record_stage(
            scope,
            at,
            slot,
            predicate::input_bits(word, mask),
            Some(word.into()),
            "ps_input_control_bits",
        );
        record_stage(
            scope,
            at,
            slot,
            predicate::input_offset(word),
            Some(word.into()),
            "ps_input_offset",
        );
        if pixel_control_valid(word, mask) && !pixel_input_offset_bad(word) {
            record_stage(
                scope,
                at,
                slot,
                predicate::input_wrap(barycentric, pixel_input_wrap(word) != 0),
                Some(word.into()),
                translate::CYL_WRAP_UNOFFERED,
            );
            return;
        }
    } else {
        record_site(
            scope,
            at,
            Check::InputBits,
            sites::PIXEL_CONTROL,
            slot,
            masked(None, mask, 0),
            None,
            "ps_input_control_bits",
        );
        for (flat, guard) in [(0, "FLAT_SHADE==0"), (1, "FLAT_SHADE==1")] {
            scope.guarded(at, guard, |scope| {
                let outcome = finite(None, 64, |offset| {
                    !pixel_input_offset_bad(offset | flat << 10)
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
                let outcome = finite(None, 16, |wrap| {
                    pixel_wrap_supported(barycentric, pixel_input_wrap(wrap << 13) != 0)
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
    use crate::gpu::native_frame::{
        compute::Verdict,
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
    fn mrt_witness_marks_only_the_first_refusal_or_the_final_pass() {
        let check = |word: u32, expected_slot: Option<u8>| {
            let mut decisions = Vec::new();
            let refused = predicate::export_formats_refused::<true>(word, |slot, visit, value| {
                assert!(visit.rules().any(|check| check == Check::Site(sites::PS_EXPORT_EXIT)));
                assert_eq!(value, Some(u64::from(word)));
                decisions.push((slot, visit.decisive_branch().unwrap()));
            });
            assert_eq!(refused, expected_slot.is_some());
            let expected_branch = if refused { "format_refused" } else { "format_accepted" };
            assert_eq!(decisions, [(expected_slot.unwrap_or(0), ("pixel_export_format", expected_branch, !refused))]);
            assert_eq!(predicate::export_formats_refused::<false>(word, |_, _, _| panic!("strict observation")), refused);
        };
        for slot in 0..8 {
            for format in 0..16 {
                check(format << (slot * 4), (format > 9).then_some(slot));
            }
        }
        check(0x9999_9999, None);
        check(0xf00a_0000, Some(4));
    }

    #[test]
    fn surveyed_wrap_marks_only_valid_controls_on_devices_without_barycentrics() {
        let mask = folded().cntl_mask;
        let reserved_bit = mask & mask.wrapping_neg();
        for offset in 0..64 {
            for flat in 0..2 {
                for wrap in 0..16 {
                    let word = offset | flat << 10 | wrap << 13;
                    let expected = (offset < 32 || offset == 32 && flat == 0)
                        .then_some(wrap == 0 || offset == 32 || flat == 1);
                    let survey = predicate::survey_wrap::<true>(word, mask);
                    assert_eq!(survey.map(StagePredicateVisit::passes), expected);
                    assert_eq!(predicate::survey_wrap::<false>(word, mask).and_then(StagePredicateVisit::decisive_branch), None);
                    if let (Some(visit), Some(pass)) = (survey, expected) {
                        let branch = if pass { "wrap_supported" } else { "wrap_unoffered" };
                        assert_eq!(visit.decisive_branch(), Some(("survey_pixel_wrap", branch, pass)));
                    }
                    assert!(predicate::survey_wrap::<true>(word | reserved_bit, mask).is_none());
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
        interpolant(&regs, false, AT, 0, &mut unknown);
        let outcomes: Vec<_> = unknown.shader_test_rows(AT, check).collect();
        assert_eq!(outcomes.len(), 4);
        assert_eq!(outcomes.iter().filter(|(_, result, guarded)| *guarded && *result == Outcome::Exact(true)).count(), 3);
        assert!(outcomes.contains(&(0, Outcome::Exact(false), true)));
    }

    struct Objects(usize, bool);

    impl ProgramRegistry for Objects {
        fn epoch(&self) -> u64 {
            0
        }
        fn lookup(&self, _: u64) -> Lookup {
            Lookup::Registered {
                number: 1,
                size: self.0,
            }
        }
    }

    impl StageObjects for Objects {
        fn object(&self, _: u64) -> StageObject {
            if self.1 {
                StageObject::Hole(refusal::SHADER_HEADER_UNREAD)
            } else {
                StageObject::Absent
            }
        }
        fn inspect(&self, addr: u64) -> Option<(StageObject, Lookup)> {
            (self.0 != 0).then(|| (self.object(addr), self.lookup(addr)))
        }
        fn record(&self, _: u64, _: u32) -> Result<Vec<u8>, &'static str> {
            Err("fixture_no_header")
        }
    }

    pub(crate) fn audit_stage_fixtures() {
        use crate::gpu::native_frame::issue::allwhy::what_if::witness_audit::collect;

        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        held_stage_bytes_drive_native_resource_and_payload_checks();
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
            let objects = Arc::new(Objects(words.len() * 4, hole));
            let mut stages: NativeStages =
                NativeStages::with_objects(false, DeviceFacts::default(), objects.clone(), objects);
            if changed {
                stages
                    .book
                    .note_code(ADDR, content_hash(words) ^ 1)
                    .unwrap();
                stages.book.frame += 1;
            }
            let mut scope = Scope::default();
            stages.what_if_stages(AT, regs, &mem, None, &mut scope);
            if stages.program(&mem, ADDR).is_ok() {
                stages.what_if_stages(AT, regs, &mem, None, &mut scope);
            }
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
        let mut projected = baseline.clone();
        projected.unprove_addr(VGT_SHADER_STAGES_EN);
        run(&projected, END, false, false);
        run(&baseline, END, true, false);
        let held = OneRun {
            base: ADDR,
            bytes: END.iter().flat_map(|word| word.to_le_bytes()).collect(),
            save_holes: vec![(GuestRange { base: ADDR, len: 4 }, "cpu_rewrote_between_reads".into())],
        };
        let stage_mem = StageMem { arena: &held, images: &NoImages, sub: None, shaders: None };
        let objects = Arc::new(Objects(4, false));
        let stages: NativeStages = NativeStages::with_objects(false, DeviceFacts::default(), objects.clone(), objects);
        let mut scope = Scope::default();
        stages.what_if_stages(AT, &baseline, &stage_mem, None, &mut scope);
        collect(&scope);
        run(&baseline, &[], false, false);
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
        let mut invalid_export = baseline.clone();
        invalid_export.set(Space::Ctx, ctx(SPI_SHADER_COL_FORMAT), 10 << 28);
        run(&invalid_export, END, false, false);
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
        // RDNA2 MUBUF word 0 bit 16 redirects the formatted result to LDS.
        run(&baseline, &[formatted | 1 << 16, 0x8000_0000, END[0]], false, false);
        // RDNA2 SMEM Table 128. An in-range load and a pointer outside
        // the recorded arena exercise the SGPR payload Result branch.
        let scalar = [0xf400_0200, 0xfa00_0000, 0xbf8c_c07f, 0x7e04_0208, END[0]];
        let mut scalar_regs = baseline.clone();
        scalar_regs.set(Space::Sh, PS_RSRC2, 2 << 1);
        for address in [ADDR, ADDR + 0x80] {
            scalar_regs.set(Space::Sh, PS_USER_DATA, address as u32);
            scalar_regs.set(Space::Sh, PS_USER_DATA + 1, (address >> 32) as u32);
            run(&scalar_regs, &scalar, false, false);
        }
        // RDNA2 SMEM + MIMG: a bounded variable index into an image
        // table. Analysis also keeps its ordinary buffer backing.
        let min_u32 = (2 << 30) | (opcode(rdna::tables::SOP2, "s_min_u32") << 23) | (2 << 16) | (255 << 8) | 2;
        let shift = (2 << 30) | (opcode(rdna::tables::SOP2, "s_lshl_b32") << 23) | (2 << 16) | (133 << 8) | 2;
        let table = [min_u32, 64, shift, 0xf40c_0200, 0x0400_0000, 0xbf8c_c07f, mimg_load, 4 << 8 | 2 << 16, END[0]];
        let mut table_regs = baseline.clone();
        table_regs.set(Space::Sh, PS_RSRC2, 3 << 1);
        run(&table_regs, &table, false, false);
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
        for barycentric in [false, true] {
            let mut scope = Scope::default();
            pixel_registers(&baseline, barycentric, AT, &mut scope);
            collect(&scope);
        }
        for offered in [false, true] {
            let device = DeviceFacts { pixel_interlock: offered, ..Default::default() };
            let decoder = NativeStages::<super::super::super::images::NoDiag>::with_device(false, device);
            for fields in 0..32 {
                let word = (fields & 3) << 16 | (fields >> 2) << 20;
                let (result, visit) = predicate::pops(word, decoder.device.pixel_interlock);
                let mut scope = Scope::default();
                record_stage(&mut scope, AT, 1, visit, Some(word.into()), result.err().unwrap_or("-"));
                collect(&scope);
            }
        }
        for vertex in [false, true] {
            let mut partial = baseline.clone();
            partial.unprove_addr(if vertex { VGT_SHADER_STAGES_EN } else { SPI_PS_IN_CONTROL });
            assert_eq!(
                spec_domain::evaluate(&decoder, &partial, vertex, None).outcome,
                Outcome::StageSpecDomain { passes: true, fails: true },
            );
        }
        let mut wrong_pixel = baseline.clone();
        wrong_pixel.set(Space::Ctx, ctx(SPI_PS_INPUT_ENA), targets::ctx(&baseline, SPI_PS_INPUT_ADDR) ^ 1);
        run(&wrong_pixel, END, false, false);

        super::super::tests::audit_stage_resource_and_device_branches();
        for class in 0..8 {
            let mut regs = baseline.clone();
            regs.set(Space::Ctx, ctx(CB_COLOR0_INFO), class << 8);
            run(&regs, END, false, false);
        }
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
        let objects = Arc::new(Objects(4 * CODE.len(), false));
        let stages: NativeStages =
            NativeStages::with_objects(false, DeviceFacts::default(), objects.clone(), objects);
        for (sub, words, expected) in [
            (7, 5, [Outcome::Exact(true), Outcome::Exact(true)]),
            (8, 5, [Outcome::Tainted { pass: true }, Outcome::Tainted { pass: true }]),
            (8, 4, [Outcome::Tainted { pass: true }, Outcome::Unresolved("arena_gap")]),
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
            stages.what_if_stages(AT, &regs, &mem, None, &mut scope);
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
                let reg = Arc::new(Objects(words.len() * 4, false));
                let mut stages = NativeStages::<D::Census>::with_objects(
                    false,
                    DeviceFacts::default(),
                    reg.clone(),
                    reg,
                );
                stages.run_all = run_all;
                if <D::WhatIf as Policy>::ENABLED {
                    stages.what_if_stages(at, &regs, &mem, None, D::what_if(&mut frame));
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
    unrun: Option<BookRef<'_>>,
    scope: &mut Scope,
) {
    let vertex = context(regs, VGT_SHADER_STAGES_EN);
    if let Some(word) = vertex {
        record_stage(
            scope,
            at,
            0,
            predicate::legacy(word),
            Some(word.into()),
            LEGACY_STAGE_ENABLED,
        );
    } else {
        let legacy = Outcome::MaskEqual {
            mask: VGT_STAGES_LEGACY | VGT_STAGES_PRIMGEN_EN,
            expected: VGT_STAGES_PRIMGEN_EN,
        };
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
    let mut visit = Visit {
        at,
        regs,
        mem,
        unrun,
        scope,
    };
    visit.stage(stages, VERTEX);
    let pixel = PIXEL.address(regs);
    if let Some(addr) = pixel {
        record_stage(
            visit.scope,
            at,
            1,
            predicate::pixel_enable(addr),
            Some(addr),
            "-",
        );
        if addr == 0 {
            visit.program_address(PIXEL, pixel);
        } else {
            pixel_registers(regs, stages.device.barycentric, at, visit.scope);
            visit.stage(stages, PIXEL);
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
        visit
            .scope
            .guarded(at, "pixel_program_address!=0", |scope| {
                pixel_registers(regs, stages.device.barycentric, at, scope)
            });
        visit.stage(stages, PIXEL);
    }
}

/// Replay's CPU-held program bytes, without the normal arena's zero fill
/// or a canonical hole. Keep the owning submission's CPU rewrite version
/// ahead of the frame-start value. A device-owned range must not be
/// substituted with an older CPU copy.
struct ReplayProgram<'a, 'm> {
    mem: &'a StageMem<'m>,
    unrun: Option<BookRef<'a>>,
    failure: std::cell::Cell<Option<(GuestRange, &'static str)>>,
}

/// Submitted CP writes and saved program/descriptor ranges share guest
/// addresses. The arena's held read checks those CPU writes and saved
/// blocks, including blocks outside the mapped native arena.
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

impl ReplayProgram<'_, '_> {
    fn tainted(&self, range: GuestRange) -> bool {
        self.unrun.as_ref().is_some_and(|book| book.covers(range))
            || super::super::guest::unversioned_save_hole(self.mem.arena, self.mem.sub, range).is_some()
    }

    fn read_bytes(&self, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        let arena = self.mem.arena;
        if arena.gpu_written(range) || arena.gpu_image_dirty(range)
            || self.mem.images.guest_sync_owed(arena, range)
        {
            return Err("current_device_program_bytes_unavailable");
        }
        read_held_cpu(self.mem, range, out)
    }
}

impl Arena for ReplayProgram<'_, '_> {
    fn locate(&self, range: GuestRange) -> Result<BufRef, &'static str> {
        self.mem.arena.locate(range)
    }

    fn save_hole(&self, range: GuestRange) -> Option<&str> {
        self.mem.arena.save_hole(range)
    }

    fn read(&self, range: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        let result = self.read_bytes(range, out);
        if let Err(why) = result {
            self.failure.set(Some((range, why)));
        }
        result
    }
}

/// The native resource and payload resolvers also run over a CPU
/// specimen. This view retains device ownership and forwarding. Its
/// CPU reads can use held bytes, but a missing byte is never filled.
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

struct Visit<'a, 'm> {
    at: At,
    regs: &'a Regs,
    mem: &'a StageMem<'m>,
    unrun: Option<BookRef<'a>>,
    scope: &'a mut Scope,
}

impl Visit<'_, '_> {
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

    fn program_address(&mut self, stage: Stage, addr: Option<u64>) {
        let decision = predicate::program_proof(self.regs, stage.program);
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
            self.scope
                .guarded(self.at, "repair_program_address_proof", |scope| {
                    let domain = finite(None, 4, |fields| fields == 3);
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
        let (format, visit) = predicate::format(planned);
        record_stage(self.scope, self.at, stage.part, visit, None, format.err().unwrap_or("-"));
    }

    fn residual(&mut self, stage: Stage, check: Check, why: &'static str) {
        self.check(stage, check, Outcome::Unresolved(why), None, "-");
    }

    fn missing_stage_bytes(&mut self, stage: Stage, check: Check, range: GuestRange, why: &'static str) {
        let absent = matches!(why, super::super::file_host::HOLE_UNSAVED_READ | super::super::issue::seam::hole::ARENA_GAP);
        let outcome = if absent { "residual" } else { "source_read_failed" };
        self.scope.shader_checks.detail(self.at, stage.part, &[format!(
            "{} {outcome} bytes=[{:#x},{:#x}) submission={:?} checked=saved_program,saved_command_writes_and_submission_pages,saved_descriptor_memory reason={why}",
            check.metadata().0, range.base, u128::from(range.base) + u128::from(range.len), self.mem.sub,
        ).into()]);
        self.check(stage, check, Outcome::Unresolved(why), Some(range.base), outcome);
    }

    fn stage<C: Census>(&mut self, stages: &NativeStages<C>, stage: Stage) {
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
        let (addr, code, slot) = self.program(stages, stage);
        let (Some(addr), Some(code), slot) = (addr, code, slot) else {
            self.residual(stage, Check::Plan, "program_subtree_unavailable");
            self.residual(
                stage,
                Check::Instruction,
                "instruction_boundaries_unavailable",
            );
            return;
        };
        record_stage(
            self.scope,
            self.at,
            stage.part,
            predicate::fragment(kind),
            None,
            "-",
        );
        let out_control = context(self.regs, PA_CL_VS_OUT_CNTL);
        if vertex {
            let decision = predicate::context_proof(self.regs, PA_CL_VS_OUT_CNTL);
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
            match out_control {
                Some(word) => {
                    let (result, decision) =
                        predicate::vertex_output(&code.insts, word, &stages.device);
                    record_stage(
                        self.scope,
                        self.at,
                        stage.part,
                        decision,
                        Some(word.into()),
                        result.err().map_or("-", |error| error.detail),
                    );
                }
                None => {
                    // Layout::check and check_offer partition all masked
                    // words by vector consistency and the exact device offer.
                    // Without an extra position export the word is unused.
                    // Otherwise zero has no requirements and bit 0 without
                    // CCDIST0 is always refused, independent of the offer.
                    let (lo, _) = predicate::vertex_output(&code.insts, 0, &stages.device);
                    let (_, hi) = predicate::vertex_output(&code.insts, 1, &stages.device);
                    let reads_layout = matches!(lo, Ok(Some(_)));
                    debug_assert_eq!(reads_layout, !hi.passes());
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
        }

        let decision = predicate::user_count_proof(self.regs, stage.rsrc2);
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
        let mut plan_error = None;
        let planned = if let Some(count) = count {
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
                _ => NativeStages::<C>::make_plan_checked(&code, count, stage.base),
            };
            plan_error = result.as_ref().err().copied();
            let reason = plan_error.unwrap_or("-");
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

            }
            result.ok()
        } else {
            let (plan_bits, format_bits) =
                self.scope
                    .shader_checks
                    .plan_domain(code.hash, &code.words, stage.base, || {
                        let mut can_plan = 0;
                        let mut can_format = 0;
                        for effective in 0..=32 {
                            // USER_SGPR's 32 through 63 share the production clamp.
                            let encodings = if effective == 32 {
                                u64::MAX << 32
                            } else {
                                1 << effective
                            };
                            if let Ok(plan) =
                                NativeStages::<C>::make_plan(&code, effective, stage.base)
                            {
                                can_plan |= encodings;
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
        for instruction in &code.insts {
            record_stage(
                self.scope,
                self.at,
                stage.part,
                predicate::atomic(instruction),
                Some(u64::from(instruction.pc)),
                "-",
            );
            translate::preflight::instruction(instruction, plan, |guard| {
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
        }

        let mut representative = None;
        let spec = self.stage_spec(stages, stage, slot, &mut representative);
        if let (Some(mut spec), Some(error)) = (spec.clone(), plan_error) {
            stages.declare_stage(self.regs, &code, &mut spec);
            let (error, visit) = predicate::pops_precedence(&code.insts, &spec, failed(error));
            record_stage(self.scope, self.at, stage.part, visit, None, error.detail);
        }
        let full = match (spec, planned.as_deref(), count) {
            (spec, Some(planned), Some(count)) => {
                self.resources(stages, stage, addr, &code, planned, count, spec)
            }
            _ => {
                self.check(stage, Check::Resources, Outcome::NotApplicable("shader_plan_or_user_count_unproved"), None, "-");
                None
            }
        };
        let plain = full.as_ref().map(plain_spec);
        translate::preflight::program(
            &code.insts,
            plan,
            plain.as_ref(),
            crate::gpu::offer_modes::current().pops_memory_model,
            |guard| {
                self.check(
                    stage,
                    Check::TranslationInputs,
                    guard.pass.map_or(
                        Outcome::Unresolved("translation_inputs_unproved"),
                        Outcome::Exact,
                    ),
                    guard.operand.map(u64::from),
                    guard.name,
                );
            },
        );
        if let (Some(spec), Some(plan)) = (plain, plan) {
            self.translation(stage, &code, plan, spec);
        } else if let (Some((regs, spec)), Some(planned), Some(count)) = (representative, planned.as_deref(), count) {
            self.translate_representative(stages, stage, addr, &code, planned, count, (&regs, spec));
        } else {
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

    fn program<C: Census>(
        &mut self,
        stages: &NativeStages<C>,
        stage: Stage,
    ) -> (Option<u64>, Option<Arc<Code>>, Option<u16>) {
        let address = stage.address(self.regs);
        self.program_address(stage, address);
        let Some(addr) = address else {
            self.residual(stage, Check::ProgramAddress, "program_registers_unproved");
            return (None, None, None);
        };
        let (registration, visit, exit) = predicate::object_lookup(stages.objects.inspect(addr));
        record_stage(self.scope, self.at, stage.part, visit, Some(addr), "shader_registration_unavailable");
        record_stage(self.scope, self.at, stage.part, exit, Some(addr), "stage_skipped_after_registration");
        let Some((object, lookup)) = registration else {
            self.residual(
                stage,
                Check::Registration,
                "shader_registration_unavailable",
            );
            return (Some(addr), None, None);
        };
        let slot = match object {
            StageObject::Found {
                instance: Instance::Slot(slot),
                ..
            } => Some(u16::from(slot)),
            _ => None,
        };
        let (hole, registration) = predicate::registration(object);
        record_stage(
            self.scope,
            self.at,
            stage.part,
            registration,
            Some(addr),
            hole.unwrap_or("-"),
        );
        if !matches!(object, StageObject::Found { .. }) {
            self.held_registration(stages, stage, addr);
        }
        let observed = ReplayProgram { mem: self.mem, unrun: self.unrun, failure: Default::default() };
        let raw = if let Lookup::Registered { size, .. } = lookup {
            Some(NativeStages::<C>::registered_words(&observed, addr, size))
        } else {
            None
        };
        let (words, extent_evidence) = match raw.as_ref() {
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
        if words.is_err()
            && let Some((range, why)) = observed.failure.get()
        {
            self.scope.shader_checks.detail(self.at, stage.part, &[format!(
                "program_bytes_unavailable bytes=[{:#x},{:#x}) reason={why}",
                range.base, u128::from(range.base) + u128::from(range.len),
            ).into()]);
            self.residual(stage, Check::ProgramBytes, why);
            return (Some(addr), None, slot);
        }
        let decoded_extent = match &words {
            Ok(words) => 4 * words.len() as u64,
            Err(_) => raw.as_ref().and_then(|r| r.as_ref().ok()).map_or(0, |words| 4 * words.len() as u64),
        };
        if decoded_extent != 0 && observed.tainted(GuestRange { base: addr, len: decoded_extent }) {
            let digest = words.as_ref().ok().or_else(|| raw.as_ref().and_then(|r| r.as_ref().ok()))
                .map(|words| content_hash(words));
            let tested = words.and_then(|words| {
                let hash = content_hash(&words);
                NativeStages::<C>::decode_words(words, hash)
            });
            self.check(stage, Check::ProgramBytes, Outcome::Tainted { pass: tested.is_ok() }, digest,
                "held_program_bytes_with_unproved_producer");
            return (Some(addr), None, slot);
        }
        let code = words.and_then(|words| {
            let hash = content_hash(&words);
            let (cached, visit) = stages.observed_program_cache(hash, &words);
            record_stage(self.scope, self.at, stage.part, visit, Some(addr), "matching_program_decode");
            if let Some(code) = cached {
                Ok(code.clone())
            } else {
                NativeStages::<C>::decode_words(words, hash)
            }
        });
        let (code, retrieved) = predicate::program_bytes(code);
        let reason = code.as_ref().err().copied().unwrap_or("-");
        record_stage(self.scope, self.at, stage.part, retrieved, Some(addr), reason);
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
                Outcome::Exact(code.is_ok()),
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
                let seen = stages.book.seen.get(&addr).copied();
                let frame = stages.book.frame;
                let stable = predicate::program_stable(seen, code.hash, frame);
                record_stage(
                    self.scope,
                    self.at,
                    stage.part,
                    stable,
                    Some(addr),
                    refusal::STAGE_CODE_CHANGED,
                );
                if let Some((previous, _)) = seen.filter(|_| !stable.passes()) {
                    // The boundary proof says that the known previous hash
                    // and the current bytes belong to the same frame publicized by Book.
                    let shadow =
                        predicate::program_stable(Some((previous, frame)), code.hash, frame);
                    self.check(
                        stage,
                        Check::CodeChanged,
                        Outcome::Assumed {
                            pass: shadow.passes(),
                            proof: "code_change_within_first_frame",
                        },
                        Some(addr),
                        refusal::STAGE_CODE_CHANGED,
                    );
                }
                (Some(addr), Some(code), slot)
            }
            Err(why) => {
                if let Some(Ok(words)) = raw {
                    let mut end = 0;
                    let result = rdna::visit_native_program(&words, |inst| {
                        end = inst.pc + 4 * u32::from(inst.len);
                        translate::preflight::instruction(&inst, None, |guard| {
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
                (Some(addr), None, slot)
            }
        }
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
            Some(StageObject::Absent) => self.residual(stage, Check::Registration, "shader_header_absent_in_held_bytes"),
            Some(object) => self.check(
                stage, Check::Registration, Outcome::Tainted { pass: predicate::registration(object).0.is_none() },
                Some(addr), "held_shader_registration_bytes",
            ),
            None => {}
        }
    }

    fn stage_spec<C: Census>(
        &mut self,
        stages: &NativeStages<C>,
        stage: Stage,
        slot: Option<u16>,
        representative: &mut Option<(Regs, Spec)>,
    ) -> Option<Spec> {
        let f = folded();
        let vertex = stage.part == VERTEX.part;
        let site = if vertex {
            sites::PRE_VERTEX_SPEC
        } else {
            sites::PRE_PIXEL_SPEC
        };
        if !vertex {
            for slot in 0..8 {
                if context(self.regs, CB_COLOR0_INFO + CB_COLOR_STRIDE * slot).is_none() {
                    // All eight NUMBER_TYPE encodings feed the same native
                    // decision. Group its equal dispositions by encoding.
                    let mut classes = [("", 0_u64); 3];
                    for field in 0..8 {
                        let (class, visit) = predicate::mrt_class(field << 8);
                        if let Outcome::Disposition { route, .. } = visit.outcome() {
                            classes[class as usize].0 = route;
                            classes[class as usize].1 |= 1 << field;
                        }
                    }
                    for (route, bits) in classes {
                        record(self.scope, self.at, Check::Site(sites::PS_MRT_CLASS), slot as u8,
                            Outcome::Disposition { route, encodings: Some(bits) }, None, "CB_COLOR_INFO.NUMBER_TYPE");
                    }
                }
            }
            let word = context(self.regs, DB_SHADER_CONTROL);
            if let Some(word) = word {
                let (result, visit) = predicate::pops(word, stages.device.pixel_interlock);
                record_stage(self.scope, self.at, stage.part, visit, Some(word.into()), result.err().unwrap_or("-"));
            } else {
                // AMD gc_10_3_0_sh_mask.h gives exactly bits 16, 17,
                // and 22:20 to the production POPS request predicate.
                let outcome = finite(None, 32, |bits| {
                    let word = (bits & 3) << 16 | (bits >> 2) << 20;
                    predicate::pops(word, stages.device.pixel_interlock).1.passes()
                });
                self.source(stage, sites::PS_POPS, outcome, None, "db_shader_control_pops_fields");
            }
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
        let proved = required.iter().all(|&r| regs.proven_addr(r))
            && pins.iter().all(|p| regs.proven_addr(p.addr))
            && choices.iter().all(|c| regs.proven_addr(c.addr))
            && regs.proven(Space::Sh, stage.rsrc2)
            && regs.proven(Space::Sh, stage.rsrc2 - 1);
        let pixel_slots_proved = || {
            pixel_input_count(targets::ctx(regs, SPI_PS_IN_CONTROL)).is_none_or(|count| {
                (0..count).all(|slot| regs.proven_addr(SPI_PS_INPUT_CNTL_0 + 4 * slot))
            }) && (0..8).all(|slot| regs.proven_addr(CB_COLOR0_INFO + CB_COLOR_STRIDE * slot))
        };
        if !proved || (!vertex && !pixel_slots_proved()) {
            let domain = spec_domain::evaluate(stages, regs, vertex, slot);
            self.source(stage, site, domain.outcome, None, "stage_register_gate_partition");
            self.scope.guarded(self.at, "remaining_stage_specialization_passes", |scope| {
                record(scope, self.at, Check::StageSpec, stage.part, domain.outcome, None, "stage_register_gate_partition");
            });
            *representative = domain.witness;
            return None;
        }
        let result = if vertex {
            stages.vertex_spec(regs, slot)
        } else {
            stages.pixel_spec_observed::<false, true>(regs, crate::gpu::offer_modes::current(), |slot, visit, value| {
                record_stage(self.scope, self.at, slot, visit, value, "what_if_stage_census_disabled");
            })
        };
        let (result, visit) = predicate::initial_spec(result, vertex);
        record_stage(self.scope, self.at, stage.part, visit, None, result.as_ref().err().map_or("-", |error| error.detail));
        result.ok()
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
        spec: Option<Spec>,
    ) -> Option<Spec> {
        let proven_words = predicate::user_words(self.regs, stage.user, count);
        let all_proved = proven_words.passes();
        let mut stand_in = [0; translate::SGPR_DATA_USER as usize];
        let mut missing_users = 0u32;
        for slot in 0..count {
            let reg = stage.user + u32::from(slot);
            let decision = predicate::user_word(self.regs, reg);
            let proved = decision.passes();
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
            for check in [Check::Resources, Check::StagePayload] {
                self.check(stage, check, Outcome::NotApplicable("user_sgpr_words_unproved"), None, "-");
            }
            if let Some(mut probe_spec) = spec {
                stages.declare_stage(self.regs, code, &mut probe_spec);
                if usize::from(count) <= stand_in.len()
                    && stages
                        .finish_stage_spec(self.regs, code, planned, &mut probe_spec)
                        .is_ok()
                {
                    crate::gpu::native_frame::issue::allwhy::what_if::shader_probe::graphics(
                        self.scope,
                        self.at,
                        &code.words,
                        &code.insts,
                        &planned.plan,
                        plain_spec(&probe_spec),
                        stand_in,
                        missing_users,
                    );
                } else {
                    self.residual(stage, Check::Probe, "probe_graphics_spec_unproved");
                }
            } else {
                self.residual(stage, Check::Probe, "probe_graphics_spec_unproved");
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
            lax: None,
        };
        let (sgpr, payload) = predicate::result(NativeStages::<C>::sgpr_block(&guest, &planned.plan, user, addr, None), sites::POST_PAYLOAD);
        record_stage(self.scope, self.at, stage.part, payload, None, sgpr.as_ref().err().map_or("-", |error| error.detail));
        if sgpr.as_ref().is_ok_and(|block| !block.loads.is_empty()) {
            self.check(stage, Check::StagePayload, Outcome::NotApplicable("scalar_load_deferred_to_device"), None, "-");
        }
        // The strict resolver does not use run-all's empty-table substitute.
        // A shadow call into a run-all decoder can still offer it, so retain
        // that fact explicitly and stop exact specialization at that point.
        let mut stood = Vec::new();
        let (resolved, visit) = predicate::result(stages.resolve(&guest, planned, user, addr, &mut (), &mut stood, None), sites::PRE_FACTS);
        if stood.is_empty() {
            record_stage(self.scope, self.at, stage.part, visit, None, resolved.as_ref().err().map_or("-", |error| error.detail));
        } else {
            self.check(stage, Check::Resources, Outcome::Unresolved("run_all_resource_substitution"), None, "-");
        }
        if resolved.is_ok() {
            record_stage(self.scope, self.at, stage.part, predicate::empty_table(&stood), None, "stood_in_table_extent");
        }
        if let (Err(error), Some(spec)) = (&resolved, &spec) {
            let mut declared = spec.clone();
            stages.declare_stage(self.regs, code, &mut declared);
            let (error, visit) = predicate::pops_precedence(&code.insts, &declared, *error);
            record_stage(self.scope, self.at, stage.part, visit, None, error.detail);
        }
        let resolve_shadow = resolved.is_err() || !stood.is_empty();
        if resolve_shadow || sgpr.is_err() {
            self.held_stage_inputs(stages, stage, addr, planned, user, resolve_shadow, sgpr.is_err());
        }
        let (spec_resources, resources, gpu) = resolved.ok()?;
        if !stood.is_empty() {
            return None;
        }
        let mut spec = spec?;
        stages.declare_stage(self.regs, code, &mut spec);
        spec.resources = spec_resources;
        NativeStages::<C>::depth_views(self.mem, planned, &resources, &mut spec);
        let facts = Facts {
            spec_resources: Vec::new(),
            resources,
            gpu,
            sgpr,
            reads: Vec::new(),
            stood,
        };
        let (specialized, visit) = predicate::result(native_specs(planned, &facts, &mut spec), sites::PRE_NATIVE_SPECS);
        record_stage(self.scope, self.at, stage.part, visit, None, specialized.as_ref().err().copied().unwrap_or("-"));

        let result = specialized.map_err(failed).and_then(|()| {
            record_stage(
                self.scope,
                self.at,
                stage.part,
                predicate::finish_kind(spec.stage),
                None,
                "-",
            );
            stages.finish_stage_spec_observed::<true>(self.regs, code, planned, &mut spec, |visit, reason| {
                record_stage(self.scope, self.at, stage.part, visit, None, reason)
            })
        });
        self.check(
            stage,
            Check::StageSpec,
            Outcome::Exact(result.is_ok()),
            None,
            result.as_ref().err().map_or("-", |error| error.detail),
        );
        result.ok().map(|()| spec)
    }

    /// Repeat a blocked input decision over held bytes. The private view
    /// refuses absent bytes before the native resolver can consume zeros.
    #[allow(clippy::too_many_arguments)]
    fn held_stage_inputs<C: Census>(
        &mut self, stages: &NativeStages<C>, stage: Stage, addr: u64,
        planned: &Planned, user: &[u32], resolve: bool, payload: bool,
    ) {
        let arena = HeldStageArena { mem: self.mem, observed: Default::default(), missing: Default::default() };
        let guest = Guest {
            arena: &arena, stale: &Default::default(), unrun: None,
            blanket: false, log: None, sub: self.mem.sub, lax: None,
        };
        let record = |this: &mut Self, check, pass: Option<bool>| {
            let observed = arena.observed.take();
            if let Some((range, why)) = arena.missing.take() {
                this.missing_stage_bytes(stage, check, range, why);
            } else if let Some(pass) = pass.filter(|_| !observed.is_empty()) {
                this.check(stage, check, Outcome::Tainted { pass }, Some(content_hash(&observed)), "held_stage_input_words");
            }
        };
        if resolve {
            let mut stood = Vec::new();
            let result = stages.resolve(&guest, planned, user, addr, &mut (), &mut stood, None);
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
    #[allow(clippy::too_many_arguments)]
    fn translate_representative<C: Census>(
        &mut self, stages: &NativeStages<C>, stage: Stage, addr: u64, code: &Code,
        planned: &Planned, count: u16, (regs, mut spec): (&Regs, Spec),
    ) {
        if !predicate::user_words(self.regs, stage.user, count).passes() {
            self.residual(stage, Check::Translation, "representative_user_words_unproved");
            return;
        }
        let guest = Guest {
            arena: self.mem.arena, stale: &Default::default(), unrun: self.unrun,
            blanket: false, log: None, sub: self.mem.sub, lax: None,
        };
        let mut stood = Vec::new();
        let user = stage_user(self.regs, stage.user, count);
        let Ok((spec_resources, resources, gpu)) = stages.resolve(&guest, planned, user, addr, &mut (), &mut stood, None) else {
            self.residual(stage, Check::Translation, "representative_resource_words_unproved");
            return;
        };
        if !stood.is_empty() {
            self.residual(stage, Check::Translation, "representative_resource_words_unproved");
            return;
        }
        stages.declare_stage(regs, code, &mut spec);
        spec.resources = spec_resources;
        NativeStages::<C>::depth_views(self.mem, planned, &resources, &mut spec);
        let facts = Facts { resources, gpu, spec_resources: Vec::new(), sgpr: Err(failed("payload_not_used_for_translation")), reads: Vec::new(), stood };
        if native_specs(planned, &facts, &mut spec).is_err()
            || stages.finish_stage_spec(regs, code, planned, &mut spec).is_err()
        {
            self.residual(stage, Check::Translation, "representative_specialization_refused");
            return;
        }
        use std::hash::{Hash, Hasher};
        let spec = plain_spec(&spec);
        let mut digest = std::collections::hash_map::DefaultHasher::new();
        spec.hash(&mut digest);
        let digest = digest.finish();
        let output = self.translation_result(code, &planned.plan, spec);
        self.check(stage, Check::Translation, Outcome::Assumed {
            pass: output.translated, proof: "missing_inputs_produce_sample_spec",
        }, Some(digest), "typed_representative");
    }

    fn translation_result(&mut self, code: &Code, plan: &Plan, spec: Spec) -> Arc<Translation> {
        self.scope.shader_checks.translation(code.hash, &code.words, spec, |spec| {
                let (output, lowering) = predicate::output(crate::gpu::offer_modes::translate_stage(&code.insts, plan, spec));
                match output {
                    Err(error) => {
                        let (error, post) = predicate::result(Err::<(), _>(error), sites::POST_TRANSLATION);
                        Translation {
                            translated: false,
                            offer: None,
                            detail: vec![error.unwrap_err().into()],
                            visits: [Some(lowering), None, Some(post)],
                        }
                    }
                    Ok(out) => {
                        let report = crate::gpu::offer::shader_current();
                        let (offer, visit) = translation_offer(
                            report, crate::gpu::offer::current, &out.spirv, spec.stage, plan,
                        );
                        let (offer, post) = predicate::result(offer, sites::POST_TRANSLATION);
                        Translation {
                            translated: true,
                            offer: report.map(|_| offer.map_err(|error| error.detail)),
                            detail: out.warnings.into_iter().map(Into::into).collect(),
                            visits: [Some(lowering), report.map(|_| visit), report.map(|_| post)],
                        }
                    }
                }
            })
    }

    fn translation(&mut self, stage: Stage, code: &Code, plan: &Plan, spec: Spec) {
        let result = self.translation_result(code, plan, spec);
        self.scope
            .shader_checks
            .detail(self.at, stage.part, &result.detail);
        for visit in result.visits.into_iter().flatten() {
            record_stage(self.scope, self.at, stage.part, visit, None, result.offer.and_then(Result::err).unwrap_or("-"));
        }
        if result.translated && result.offer.is_none() {
            self.residual(stage, Check::Offer, "device_report_unavailable");
            self.source(stage, sites::POST_TRANSLATION, Outcome::Unresolved("device_offer_unavailable"), None, "-");
        } else if !result.translated {
            self.residual(stage, Check::Offer, "translated_module_unavailable");
        }
    }
}
