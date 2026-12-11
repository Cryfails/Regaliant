//! Replay-only stage checks. Read at command entry, before any canonical writes.

use super::*;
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
        sites::PIXEL_EXPORT => sites::PS_EXPORT_EXIT,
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
    visit_source(
        scope,
        at,
        sites::SURVEY_BARYCENTRIC,
        1,
        Outcome::Selector {
            taken: !barycentric,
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
        let outcome = word.map_or(Outcome::Unresolved("interpolant_word_unproved"), |word| {
            if pixel_control_valid(word, mask) && !pixel_input_offset_bad(word) {
                Outcome::Exact(pixel_wrap_supported(false, pixel_input_wrap(word) != 0))
            } else {
                Outcome::NotApplicable("invalid_interpolant")
            }
        });
        visit_source(
            scope,
            at,
            sites::SURVEY_WRAP_INPUT,
            slot,
            outcome,
            word.map(u64::from),
            translate::CYL_WRAP_UNOFFERED,
        );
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
            Some((self.object(addr), self.lookup(addr)))
        }
        fn record(&self, _: u64, _: u32) -> Result<Vec<u8>, &'static str> {
            Err("fixture_no_header")
        }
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
        self.source(
            stage,
            sites::PROGRAM_FORMAT,
            Outcome::Exact(planned.fmt.is_ok()),
            None,
            planned.fmt.as_ref().err().copied().unwrap_or("-"),
        );
    }

    fn residual(&mut self, stage: Stage, check: Check, why: &'static str) {
        self.check(stage, check, Outcome::Unresolved(why), None, "-");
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
        let program = if code.is_some() {
            Outcome::Exact(true)
        } else {
            Outcome::Unresolved("stage_program_subtree_unavailable")
        };
        self.source(stage, sites::PRE_PROGRAM, program, addr, "-");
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

        let spec = self.stage_spec(stages, stage, slot);
        if !vertex {
            if let Some(mut pop_spec) = spec.clone() {
                stages.declare_stage(self.regs, &code, &mut pop_spec);
                let proposed = translate::pops::delivery_mask(&code.insts, &pop_spec);
                let why = proposed
                    .as_ref()
                    .err()
                    .and_then(|e| pops_translation_refusal(e));
                self.source(
                    stage,
                    sites::PRE_POPS,
                    Outcome::Exact(why.is_none()),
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
        let full = match (spec, planned.as_deref(), count) {
            (spec, Some(planned), Some(count)) => {
                self.resources(stages, stage, addr, &code, planned, count, spec)
            }
            _ => {
                self.residual(stage, Check::Resources, "shader_plan_or_user_data_unproved");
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
        let registration = stages.objects.inspect(addr);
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
        let observed = Tried::new(self.mem.arena);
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
            self.scope.shader_checks.detail(self.at, stage.part, &missing_ranges.iter().map(|&(base, len)| {
                format!("program_bytes_unavailable bytes=[{base:#x},{:#x}) reason=program_bytes_missing_writer_or_save_proof", u128::from(base) + u128::from(len)).into()
            }).collect::<Vec<_>>());
            self.source(
                stage,
                sites::PROGRAM_DECODE,
                Outcome::Unresolved("program_bytes_missing_writer_or_save_proof"),
                Some(addr),
                "-",
            );
            self.residual(
                stage,
                Check::ProgramBytes,
                "program_bytes_missing_writer_or_save_proof",
            );
            return (Some(addr), None, slot);
        }
        let code = words.and_then(|words| {
            let hash = content_hash(&words);
            let cached = stages.decoded.get(&hash).filter(|code| code.words == words);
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
        let reason = code.as_ref().err().copied().unwrap_or("-");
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
                self.check(
                    stage,
                    Check::ProgramBytes,
                    Outcome::Exact(true),
                    Some(addr),
                    "-",
                );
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
                self.check(
                    stage,
                    Check::ProgramBytes,
                    Outcome::Exact(false),
                    Some(addr),
                    why,
                );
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

    fn stage_spec<C: Census>(
        &mut self,
        stages: &NativeStages<C>,
        stage: Stage,
        slot: Option<u16>,
    ) -> Option<Spec> {
        let f = folded();
        let vertex = stage.part == VERTEX.part;
        let site = if vertex {
            sites::PRE_VERTEX_SPEC
        } else {
            sites::PRE_PIXEL_SPEC
        };
        if !vertex {
            self.source(
                stage,
                sites::PS_CENSUS,
                Outcome::NotApplicable("shadow_stage_census_disabled"),
                None,
                "-",
            );
            for slot in 0..8 {
                let info = context(self.regs, CB_COLOR0_INFO + CB_COLOR_STRIDE * slot);
                let known = info.map(|info| u64::from(pixel_mrt_class(info)));
                record(
                    self.scope,
                    self.at,
                    Check::Site(sites::PS_MRT_CLASS),
                    slot as u8,
                    if known.is_some() {
                        Outcome::Exact(true)
                    } else {
                        Outcome::Unresolved("cb_color_number_type_unproved")
                    },
                    known,
                    "-",
                );
            }
            let word = context(self.regs, DB_SHADER_CONTROL);
            let result = word.map(|word| targets::pops_form(word, stages.device.pixel_interlock));
            let outcome = result.as_ref().map_or(
                Outcome::Unresolved("DB_SHADER_CONTROL_unproved"),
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
            self.source(
                stage,
                site,
                Outcome::Unresolved("stage_spec_registers_unproved"),
                None,
                "-",
            );
            self.residual(stage, Check::StageSpec, "stage_spec_registers_unproved");
            return None;
        }
        let result = if vertex {
            stages.vertex_spec(regs, slot)
        } else {
            stages.pixel_spec_impl::<false>(regs, crate::gpu::offer_modes::current())
        };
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
            self.residual(stage, Check::Resources, "user_sgpr_words_unproved");
            self.residual(stage, Check::StagePayload, "scalar_load_inputs_unproved");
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
        let sgpr = NativeStages::<C>::sgpr_block(&guest, &planned.plan, user, addr, None);
        let block = match &sgpr {
            Ok(block) if block.loads.is_empty() => Outcome::Exact(true),
            Ok(_) => Outcome::Unresolved("scalar_load_deferred_to_device"),
            Err(_) => Outcome::Exact(false),
        };
        self.source(
            stage,
            sites::POST_PAYLOAD,
            block,
            None,
            sgpr.as_ref().err().map_or("-", |error| error.detail),
        );
        self.check(
            stage,
            Check::StagePayload,
            block,
            None,
            sgpr.as_ref().err().map_or("-", |error| error.detail),
        );
        // The strict resolver does not use run-all's empty-table substitute.
        // A shadow call into a run-all decoder can still offer it, so retain
        // that fact explicitly and stop exact specialization at that point.
        let mut stood = Vec::new();
        let resolved = stages.resolve(&guest, planned, user, addr, &mut (), &mut stood, None);
        self.source(
            stage,
            sites::PRE_FACTS,
            Outcome::Exact(resolved.is_ok()),
            None,
            resolved.as_ref().err().map_or("-", |error| error.detail),
        );
        self.route(
            stage,
            sites::PRE_TABLE_EXTENT,
            stood
                .iter()
                .any(|entry| entry.hole == cs_refusal::IMAGE_TABLE_EXTENT),
            None,
            "stood_in_table_extent",
        );
        self.check(
            stage,
            Check::Resources,
            if stood.is_empty() {
                Outcome::Exact(resolved.is_ok())
            } else {
                Outcome::Unresolved("run_all_resource_substitution")
            },
            None,
            resolved.as_ref().err().map_or("-", |error| error.detail),
        );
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
        let specialized = native_specs(planned, &facts, &mut spec).map_err(failed);
        self.source(
            stage,
            sites::PRE_NATIVE_SPECS,
            Outcome::Exact(specialized.is_ok()),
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
            stages.finish_stage_spec(self.regs, code, planned, &mut spec)
        });
        self.source(
            stage,
            sites::PRE_ONE_FORM_IMAGES,
            result
                .as_ref()
                .map_or(Outcome::Unresolved("stage_finish_prerequisites"), |()| {
                    Outcome::Exact(true)
                }),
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
        result.ok().map(|()| spec)
    }

    fn translation(&mut self, stage: Stage, code: &Code, plan: &Plan, spec: Spec) {
        let result = self
            .scope
            .shader_checks
            .translation(code.hash, &code.words, spec, |spec| {
                match crate::gpu::offer_modes::translate_stage(&code.insts, plan, spec) {
                    Err(error) => Translation {
                        translated: false,
                        offer: None,
                        detail: vec![error.into()],
                    },
                    Ok(out) => {
                        let offer = crate::gpu::offer::shader_current()
                            .map(|offer| {
                                offer_refusal(offer, &out.spirv)
                                    .map_or(Ok(()), |refusal| Err(refusal.detail))
                            })
                            .map(|module_result| {
                                module_result.and_then(|()| {
                                    crate::gpu::offer::current()
                                        .and_then(|offer| {
                                            offer.stage_stores_refusal(
                                                spec.stage == StageKind::Vertex,
                                                spec.stage == StageKind::Fragment,
                                                plan.resources.iter().any(|r| r.written),
                                            )
                                        })
                                        .map_or(Ok(()), Err)
                                })
                            });
                        Translation {
                            translated: true,
                            offer,
                            detail: out.warnings.into_iter().map(Into::into).collect(),
                        }
                    }
                }
            });
        self.scope
            .shader_checks
            .detail(self.at, stage.part, &result.detail);
        let stage_post = if !result.translated {
            Outcome::Exact(false)
        } else {
            result
                .offer
                .map_or(Outcome::Unresolved("device_offer_unavailable"), |offer| {
                    Outcome::Exact(offer.is_ok())
                })
        };
        self.source(
            stage,
            sites::POST_TRANSLATION,
            stage_post,
            None,
            "translate_or_offer_failed",
        );
        self.check(
            stage,
            Check::Translation,
            Outcome::Exact(result.translated),
            None,
            "translate_failed",
        );
        if result.translated {
            let (outcome, reason) = result.offer.map_or(
                (Outcome::Unresolved("device_offer_unavailable"), "-"),
                |offer| (Outcome::Exact(offer.is_ok()), offer.err().unwrap_or("-")),
            );
            self.check(stage, Check::Offer, outcome, None, reason);
        } else {
            self.residual(stage, Check::Offer, "translated_module_unavailable");
        }
    }
}
