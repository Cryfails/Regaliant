//! Replay-only stage checks. Read at command entry, before any canonical writes.

use super::*;
use crate::gpu::native_frame::{
    compute::At,
    issue::{
        allwhy::what_if::{
            Outcome, Scope,
            wiftrans::{Check, Translation, finite, record},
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
    let refusal = proved
        .then(|| iface_refusal_free(regs, pins, choices, free))
        .flatten();
    let outcome = if proved {
        Outcome::Exact(refusal.is_none())
    } else {
        Outcome::Unresolved("stage_interface_aggregate_proof_missing")
    };
    for site in [site, exit] {
        visit_source(scope, at, site, part, outcome, None, refusal.unwrap_or("-"));
    }
    for pin in pins {
        let known = regs
            .proven_addr(pin.addr)
            .then(|| iface_read(regs, pin.sp, pin.addr));
        let mask = pin_mask(pin, free);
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

fn samples(regs: &Regs, at: At, scope: &mut Scope) -> Option<bool> {
    let aa = surveyed_context(regs, 0x28be0, at, scope).map(|word| word & 7);
    let iter = surveyed_context(regs, 0x28804, at, scope).map(|word| word >> 4 & 7);
    // msaa::pixel_mode: invalid and one-sample AA modes take the same branch.
    let multisampled = aa.map(|aa| (1..=4).contains(&aa));
    let per_sample = match (multisampled, iter) {
        (Some(false), _) | (_, Some(0)) => Some(false),
        (Some(true), Some(_)) => Some(true),
        _ => None,
    };
    for (site, route) in [
        (sites::SURVEY_SAMPLE, "per_sample_mode"),
        (sites::SURVEY_SAMPLE_APPLIES, "per_sample_checks_possible"),
        (sites::PS_SAMPLE, "pixel_per_sample_path"),
    ] {
        let outcome = per_sample.map_or(
            Outcome::Unresolved("sample_mode_domain_in_sibling_rows"),
            |taken| Outcome::Selector { taken, route },
        );
        visit_source(scope, at, site, 1, outcome, None, "-");
    }
    let outcome = match (per_sample, multisampled, iter) {
        (Some(taken), _, _) => Outcome::Selector {
            taken,
            route: "per_sample",
        },
        (None, Some(true), None) => finite(None, 8, |n| n != 0),
        (None, None, Some(_)) => finite(None, 8, |n| (1..=4).contains(&n)),
        _ => {
            record(
                scope,
                at,
                Check::SampleMode,
                0,
                finite(None, 8, |n| (1..=4).contains(&n)),
                None,
                "-",
            );
            scope.guarded(at, "MSAA_NUM_SAMPLES in 1..=4", |scope| {
                record(
                    scope,
                    at,
                    Check::SampleMode,
                    1,
                    finite(None, 8, |n| n != 0),
                    None,
                    "-",
                );
            });
            return None;
        }
    };
    record(
        scope,
        at,
        Check::SampleMode,
        u8::from(aa.is_some()),
        outcome,
        None,
        "-",
    );
    per_sample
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

fn surveyed_context(regs: &Regs, addr: u32, at: At, scope: &mut Scope) -> Option<u32> {
    let word = context(regs, addr);
    visit_source(
        scope,
        at,
        sites::SURVEY_REG_PROOF,
        1,
        Outcome::Exact(word.is_some()),
        Some(u64::from(addr)),
        "stage_context_register_unproved",
    );
    word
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
    let enable = match (enabled, layout) {
        (Some(a), Some(b)) => Outcome::Exact(pixel_input_layout_matches(a, b)),
        (Some(expected), None) | (None, Some(expected)) => Outcome::MaskEqual {
            mask: u32::MAX,
            expected,
        },
        (None, None) => Outcome::WordEquality,
    };
    let operands = enabled
        .zip(layout)
        .map(|(a, b)| u64::from(a) << 32 | u64::from(b));
    record_site(
        scope,
        at,
        Check::InputEnable,
        sites::PIXEL_ENABLE,
        0,
        enable,
        operands,
        "ps_input_ena",
    );
    let col = context(regs, SPI_SHADER_COL_FORMAT);
    for slot in 0..8 {
        let nibble = col.map(|word| word >> (4 * slot) & 15);
        let outcome = finite(nibble, 16, |field| !pixel_export_bad(field, 0));
        record_site(
            scope,
            at,
            Check::ExportFormat,
            sites::PIXEL_EXPORT,
            slot,
            outcome,
            nibble.map(u64::from),
            "spi_col_format",
        );
    }
    let count = surveyed_context(regs, SPI_PS_IN_CONTROL, at, scope).map(|word| word & 63);
    let outcome = finite(count, 64, |field| pixel_input_count(field).is_some());
    for site in [sites::SURVEY_INPUT_COUNT, sites::SURVEY_COUNT_EXIT] {
        visit_source(
            scope,
            at,
            site,
            1,
            outcome,
            count.map(u64::from),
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
    record_site(
        scope,
        at,
        Check::InputCount,
        sites::PIXEL_COUNT,
        0,
        outcome,
        count.map(u64::from),
        "ps_in_control_count",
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
    record_site(
        scope,
        at,
        Check::InputBits,
        sites::PIXEL_CONTROL,
        slot,
        word.map_or_else(
            || masked(None, mask, 0),
            |word| Outcome::Exact(pixel_control_valid(word, mask)),
        ),
        word.map(u64::from),
        "ps_input_control_bits",
    );
    if let Some(word) = word {
        record_site(
            scope,
            at,
            Check::InputOffset,
            sites::PIXEL_OFFSET,
            slot,
            Outcome::Exact(!pixel_input_offset_bad(word)),
            Some(u64::from(word)),
            "ps_input_offset",
        );
    } else {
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
mod tests {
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

    struct Objects(usize);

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
            StageObject::Absent
        }
        fn inspect(&self, addr: u64) -> Option<(StageObject, Lookup)> {
            Some((self.object(addr), self.lookup(addr)))
        }
        fn record(&self, _: u64, _: u32) -> Result<Vec<u8>, &'static str> {
            Err("fixture_no_header")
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
                let reg = Arc::new(Objects(words.len() * 4));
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
        (regs.proven(Space::Sh, self.program) && regs.proven(Space::Sh, self.program + 1))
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
    let legacy = vertex.map_or(
        Outcome::MaskEqual {
            mask: VGT_STAGES_LEGACY | VGT_STAGES_PRIMGEN_EN,
            expected: VGT_STAGES_PRIMGEN_EN,
        },
        |stages| Outcome::Exact(!vertex_legacy_stages(stages)),
    );
    record_site(
        scope,
        at,
        Check::LegacyStage,
        sites::VERTEX_LEGACY,
        0,
        legacy,
        vertex.map(u64::from),
        LEGACY_STAGE_ENABLED,
    );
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
    if pixel == Some(0) {
        visit.program_address(PIXEL, pixel);
    }
    visit.source(
        PIXEL,
        sites::SURVEY_PS_ADDR,
        Outcome::Exact(pixel.is_some()),
        pixel,
        "program_registers_unproved",
    );
    visit.route(
        PIXEL,
        sites::SURVEY_PS_ADDR_EXIT,
        pixel.is_none(),
        pixel,
        "skip_unproved_pixel_interface",
    );
    if let Some(addr) = pixel {
        for site in [sites::SURVEY_PS_DISABLE, sites::SURVEY_PS_DISABLE_EXIT] {
            visit.route(
                PIXEL,
                site,
                addr == 0,
                Some(addr),
                "skip_disabled_pixel_interface",
            );
        }
    }
    let enabled = pixel.map_or(
        Outcome::Unresolved("pixel_program_address_unproved"),
        |addr| Outcome::Selector {
            taken: addr == 0,
            route: "pixel_program_disabled",
        },
    );
    for site in [sites::PROGRAM_PIXEL_DISABLED, sites::PROGRAM_PIXEL_EXIT] {
        visit.source(PIXEL, site, enabled, pixel, "-");
    }
    match pixel {
        Some(0) => record(
            visit.scope,
            at,
            Check::StageEnable,
            1,
            Outcome::NotApplicable("zero_pixel_program"),
            Some(0),
            "-",
        ),
        Some(addr) => {
            record(
                visit.scope,
                at,
                Check::StageEnable,
                1,
                Outcome::Selector {
                    taken: true,
                    route: "pixel_program",
                },
                Some(addr),
                "-",
            );
            pixel_registers(regs, stages.device.barycentric, at, visit.scope);
            visit.stage(stages, PIXEL);
        }
        None => {
            record(
                visit.scope,
                at,
                Check::StageEnable,
                1,
                Outcome::Unresolved("pixel_program_enable"),
                None,
                "-",
            );
            visit
                .scope
                .guarded(at, "pixel_program_address!=0", |scope| {
                    pixel_registers(regs, stages.device.barycentric, at, scope)
                });
            visit.stage(stages, PIXEL);
        }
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
        self.source(
            stage,
            sites::PROGRAM_ADDRESS_PROOF,
            Outcome::Exact(addr.is_some()),
            addr,
            "program_registers_unproved",
        );
        self.route(
            stage,
            sites::PROGRAM_ADDRESS_EXIT,
            addr.is_none(),
            addr,
            "stage_skipped_after_address_proof",
        );
    }

    fn plan_routes(&mut self, stage: Stage, planned: &Planned) {
        let plan = &planned.plan;
        let images = has_image_resources(plan);
        let empty_table = planned.table_images.is_empty();
        self.route(
            stage,
            sites::MAKE_PLAN_BUFFER,
            has_buffer_resources(plan),
            None,
            "buffer_resources",
        );
        self.route(
            stage,
            sites::MAKE_PLAN_IMAGE,
            images,
            None,
            "image_resources",
        );
        self.route(
            stage,
            sites::MAKE_PLAN_NO_IMAGE,
            !images,
            None,
            "empty_image_sets",
        );
        self.route(
            stage,
            sites::MAKE_PLAN_NO_TABLE,
            empty_table,
            None,
            "empty_table_images",
        );
        self.route(
            stage,
            sites::MAKE_PLAN_LAYOUTS,
            !empty_table,
            None,
            "derive_table_layouts",
        );
        if !empty_table {
            for (i, r) in plan.resources.iter().enumerate() {
                self.route(
                    stage,
                    sites::MAKE_PLAN_TABLE,
                    image_table(r.kind),
                    Some(i as u64),
                    "image_table_layout",
                );
            }
        }
        self.route(
            stage,
            sites::MAKE_PLAN_FORMATS,
            planned.formats != 0,
            Some(planned.formats),
            "formatted_buffers",
        );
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
        self.route(stage, sites::PRE_KIND, vertex, None, "vertex_stage_spec");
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
        self.route(
            stage,
            sites::PRE_FRAGMENT,
            !vertex,
            None,
            "declare_pixel_test_order",
        );
        let out_control = context(self.regs, PA_CL_VS_OUT_CNTL);
        self.route(
            stage,
            sites::PROGRAM_VS_OUT_PROOF,
            vertex && out_control.is_some(),
            out_control.map(u64::from),
            "vertex_output_control_proved",
        );
        if vertex {
            match out_control {
                Some(word) => {
                    let result = vs_out_spec(&code.insts, word, &stages.device);
                    for site in [sites::PROGRAM_VS_OUT, sites::PRE_VS_OUTPUT] {
                        self.source(
                            stage,
                            site,
                            Outcome::Exact(result.is_ok()),
                            Some(u64::from(word)),
                            result.as_ref().err().map_or("-", |r| r.detail),
                        );
                    }
                    self.check(
                        stage,
                        Check::VertexOutput,
                        Outcome::Exact(result.is_ok()),
                        Some(u64::from(word)),
                        result.err().map_or("-", |error| error.detail),
                    );
                }
                None => {
                    self.source(
                        stage,
                        sites::PROGRAM_VS_OUT,
                        Outcome::Unresolved("PA_CL_VS_OUT_CNTL_unproved"),
                        None,
                        "-",
                    );
                    self.residual(stage, Check::VertexOutput, "PA_CL_VS_OUT_CNTL_unproved");
                }
            }
        }

        let count = self
            .regs
            .proven(Space::Sh, stage.rsrc2)
            .then(|| user_count(sh(self.regs, stage.rsrc2)));
        self.source(
            stage,
            sites::PROGRAM_USER_COUNT_PROOF,
            Outcome::Exact(count.is_some()),
            count.map(u64::from),
            "USER_SGPR_unproved",
        );
        self.route(
            stage,
            sites::PROGRAM_USER_COUNT_EXIT,
            count.is_none(),
            count.map(u64::from),
            "stage_skipped_after_sgpr_count_proof",
        );
        let planned = count.map(|count| {
            let key = (code.hash, count, stage.base);
            // A hash match does not establish identity for shadow reuse.
            stages
                .decoded
                .get(&code.hash)
                .filter(|cached| cached.words == code.words)
                .and_then(|_| stages.plans.get(&key).cloned())
                .unwrap_or_else(|| NativeStages::<C>::make_plan(&code, count, stage.base))
        });
        let plan_outcome = planned
            .as_ref()
            .map_or(Outcome::Unresolved("USER_SGPR_unproved"), |p| {
                Outcome::Exact(p.is_ok())
            });
        let plan_reason = planned
            .as_ref()
            .and_then(|p| p.as_ref().err())
            .copied()
            .unwrap_or("-");
        for site in [
            sites::PROGRAM_PLAN,
            sites::MAKE_PLAN_ERRORS,
            sites::PRE_PLAN,
        ] {
            self.source(stage, site, plan_outcome, count.map(u64::from), plan_reason);
        }
        if let Some(plan) = &planned {
            self.route(
                stage,
                sites::PROGRAM_PLAN_EXIT,
                plan.is_err(),
                None,
                "stage_skipped_after_plan_failure",
            );
            self.route(
                stage,
                sites::MAKE_PLAN_ERROR_EXIT,
                plan.is_err(),
                None,
                "return_analysis_error",
            );
        }
        let planned = match planned {
            Some(Ok(planned)) => {
                self.plan_routes(stage, &planned);
                self.check(
                    stage,
                    Check::Plan,
                    Outcome::Exact(true),
                    count.map(u64::from),
                    "plan_errors",
                );
                self.check(
                    stage,
                    Check::FormatPlan,
                    Outcome::Exact(planned.fmt.is_ok()),
                    None,
                    planned.fmt.as_ref().err().copied().unwrap_or("-"),
                );
                Some(planned)
            }
            Some(Err(why)) => {
                self.check(
                    stage,
                    Check::Plan,
                    Outcome::Exact(false),
                    count.map(u64::from),
                    why,
                );
                None
            }
            None => {
                self.residual(stage, Check::Plan, "USER_SGPR_unproved");
                None
            }
        };
        let plan = planned.as_ref().map(|p| p.plan.as_ref());
        for instruction in &code.insts {
            self.route(
                stage,
                sites::TRANSLATED_ATOMIC,
                stage_atomic(instruction),
                Some(u64::from(instruction.pc)),
                "native_buffer_or_global_atomic",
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
        self.check(
            stage,
            Check::ProgramAddress,
            Outcome::Exact(true),
            Some(addr),
            "-",
        );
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
        let hole = if let StageObject::Hole(name) = object {
            Some(name)
        } else {
            None
        };
        self.source(
            stage,
            sites::PROGRAM_OBJECT_HOLE,
            Outcome::Exact(hole.is_none()),
            Some(addr),
            hole.unwrap_or("-"),
        );
        self.check(
            stage,
            Check::Registration,
            Outcome::Exact(hole.is_none()),
            Some(addr),
            hole.unwrap_or("-"),
        );
        let observed = Tried::new(self.mem.arena);
        let raw = if let Lookup::Registered { size, .. } = lookup {
            Some(NativeStages::<C>::registered_words(&observed, addr, size))
        } else {
            None
        };
        let words = match raw.as_ref() {
            Some(Ok(words)) => program_extent(words).map(|len| words[..len].to_vec()),
            Some(Err(error)) => Err(*error),
            None => NativeStages::<C>::program_words(&observed, addr, lookup),
        };
        if observed.ranges.borrow().iter().any(|&(base, len)| {
            let range = GuestRange { base, len };
            self.unrun.as_ref().is_some_and(|book| book.covers(range))
                || self.mem.arena.save_hole(range).is_some()
                || self.mem.arena.gpu_image_dirty(range)
                || self.mem.images.guest_sync_owed(self.mem.arena, range)
        }) {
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
        self.source(
            stage,
            sites::PROGRAM_DECODE,
            Outcome::Exact(code.is_ok()),
            Some(addr),
            code.as_ref().err().copied().unwrap_or("-"),
        );
        self.route(
            stage,
            sites::PROGRAM_DECODE_EXIT,
            code.is_err(),
            Some(addr),
            "stage_skipped_after_program_decode",
        );
        match code {
            Ok(code) => {
                self.check(
                    stage,
                    Check::ProgramBytes,
                    Outcome::Exact(true),
                    Some(addr),
                    "-",
                );
                let changed = code_changed(
                    stages.book.seen.get(&addr).copied(),
                    code.hash,
                    stages.book.frame,
                );
                self.source(
                    stage,
                    sites::PROGRAM_CHANGED,
                    Outcome::Exact(!changed),
                    Some(addr),
                    refusal::STAGE_CODE_CHANGED,
                );
                self.check(
                    stage,
                    Check::CodeChanged,
                    Outcome::Exact(!changed),
                    Some(addr),
                    refusal::STAGE_CODE_CHANGED,
                );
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
        let mut all_proved = true;
        let mut stand_in = [0; translate::SGPR_DATA_USER as usize];
        let mut missing_users = 0u32;
        for slot in 0..count {
            let reg = stage.user + u32::from(slot);
            let proved = self.regs.proven(Space::Sh, reg);
            all_proved &= proved;
            if let Some(word) = stand_in.get_mut(usize::from(slot)) {
                if proved {
                    *word = sh(self.regs, reg);
                } else {
                    missing_users |= 1 << slot;
                }
            }
            self.check(
                stage,
                Check::UserSgpr,
                Outcome::Exact(proved),
                Some(u64::from(reg)),
                "user_sgpr_register_proof",
            );
        }
        self.source(
            stage,
            sites::PROGRAM_USER_WORDS_PROOF,
            Outcome::Exact(all_proved),
            Some(u64::from(count)),
            "user_sgpr_words_unproved",
        );
        self.route(
            stage,
            sites::PROGRAM_USER_WORDS_EXIT,
            !all_proved,
            Some(u64::from(count)),
            "stage_skipped_after_user_sgpr_proof",
        );
        if !all_proved {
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
        self.route(
            stage,
            sites::PRE_FINISH_KIND,
            spec.stage == StageKind::Vertex,
            None,
            "vertex_output_layout",
        );
        let result = specialized
            .and_then(|()| stages.finish_stage_spec(self.regs, code, planned, &mut spec));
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
