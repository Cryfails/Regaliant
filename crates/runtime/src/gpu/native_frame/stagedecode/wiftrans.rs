//! Replay-only stage checks. Read at command entry, before any canonical writes.

use super::*;
use crate::gpu::native_pass::direct::{capture, store_id};
use crate::gpu::native_frame::{
    compute::At,
    issue::{
        allwhy::what_if::{
            Outcome, Scope, wiftrans_rdna,
            wiftrans::{Check, Translation, finite, record},
        },
        seam::BookRef,
    },
    regs::Space,
};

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
    let aa = context(regs, 0x28be0).map(|word| word & 7);
    let iter = context(regs, 0x28804).map(|word| word >> 4 & 7);
    // msaa::pixel_mode: invalid and one-sample AA modes take the same branch.
    let multisampled = aa.map(|aa| (1..=4).contains(&aa));
    let per_sample = match (multisampled, iter) {
        (Some(false), _) | (_, Some(0)) => Some(false),
        (Some(true), Some(_)) => Some(true),
        _ => None,
    };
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
    record(
        scope,
        at,
        Check::SamplePosition,
        0,
        position,
        pos.map(u64::from),
        "ps_per_sample_pos_float_location",
    );
    record(
        scope,
        at,
        Check::SampleCoverage,
        0,
        cover,
        coverage.map(u64::from),
        "ps_per_sample_coverage",
    );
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
        (Some(a), Some(b)) => Outcome::Exact(a == b),
        (Some(expected), None) | (None, Some(expected)) => Outcome::MaskEqual {
            mask: u32::MAX,
            expected,
        },
        (None, None) => Outcome::WordEquality,
    };
    let operands = enabled
        .zip(layout)
        .map(|(a, b)| u64::from(a) << 32 | u64::from(b));
    record(
        scope,
        at,
        Check::InputEnable,
        0,
        enable,
        operands,
        "ps_input_ena",
    );
    let col = context(regs, SPI_SHADER_COL_FORMAT);
    for slot in 0..8 {
        let nibble = col.map(|word| word >> (4 * slot) & 15);
        let outcome = finite(nibble, 16, |field| !pixel_export_bad(field, 0));
        record(
            scope,
            at,
            Check::ExportFormat,
            slot,
            outcome,
            nibble.map(u64::from),
            "spi_col_format",
        );
    }
    let count = context(regs, SPI_PS_IN_CONTROL).map(|word| word & 63);
    let outcome = finite(count, 64, |field| pixel_input_count(field).is_some());
    record(
        scope,
        at,
        Check::InputCount,
        0,
        outcome,
        count.map(u64::from),
        "ps_in_control_count",
    );
    match count {
        Some(n) => {
            for slot in 0..32 {
                if n > 32 || u32::from(slot) >= n {
                    record(
                        scope,
                        at,
                        Check::InputBits,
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
    record(
        scope,
        at,
        Check::InputBits,
        slot,
        masked(word, mask, 0),
        word.map(u64::from),
        "ps_input_control_bits",
    );
    if let Some(word) = word {
        record(
            scope,
            at,
            Check::InputOffset,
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
                record(
                    scope,
                    at,
                    Check::InputOffset,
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
        (false, Some(word)) if word & mask != 0 || pixel_input_offset_bad(word) => {
            Outcome::NotApplicable("invalid_interpolant")
        }
        (false, Some(word)) => Outcome::Exact(pixel_input_wrap(word) == 0),
        (false, None) => {
            scope.guarded(at, "valid_control && OFFSET<32 && FLAT_SHADE==0", |scope| {
                let outcome = finite(None, 16, |wrap| pixel_input_wrap(wrap << 13) == 0);
                record(
                    scope,
                    at,
                    Check::InputWrap,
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
                    record(
                        scope,
                        at,
                        Check::InputWrap,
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
    record(
        scope,
        at,
        Check::InputWrap,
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
    instance_table: bool,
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
    record(
        scope,
        at,
        Check::LegacyStage,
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
        instance_table,
        unrun,
        scope,
    };
    visit.stage(stages, VERTEX);
    match PIXEL.address(regs) {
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
            visit.semantics(stages, addr);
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

    fn residual(&mut self, stage: Stage, check: Check, why: &'static str) {
        self.check(stage, check, Outcome::Unresolved(why), None, "-");
    }

    fn stage<C: Census>(&mut self, stages: &NativeStages<C>, stage: Stage) {
        let (Some(addr), Some(code), slot) = self.program(stages, stage) else {
            self.residual(stage, Check::Plan, "program_subtree_unavailable");
            self.residual(
                stage,
                Check::Instruction,
                "instruction_boundaries_unavailable",
            );
            return;
        };
        wiftrans_rdna::program_words(self.scope, self.at, stage.part, &code.words);
        wiftrans_rdna::dpp(self.scope, self.at, stage.part, &code.insts);
        let vertex = stage.part == VERTEX.part;
        let (stage_kind, rsrc1) = if vertex { (StageKind::Vertex, GS_RSRC1) } else { (StageKind::Fragment, PS_RSRC1) };
        let rsrc1 = self.regs.proven(Space::Sh, rsrc1).then(|| sh(self.regs, rsrc1));
        wiftrans_rdna::float_mode(self.scope, self.at, stage.part, &code.insts, stage_kind, rsrc1);
        wiftrans_rdna::pops_instructions(self.scope, self.at, stage.part, &code.words, &code.insts, stage_kind);
        let color_format = (!vertex).then(|| context(self.regs, SPI_SHADER_COL_FORMAT)).flatten();
        wiftrans_rdna::memory_exports(self.scope, self.at, stage.part, &code.insts, stage_kind, color_format);
        if vertex {
            if self.instance_table {
                wiftrans_rdna::vgprs(self.scope, self.at, stage.part, &code.words, &code.insts);
            }
            let layout = context(self.regs, PA_CL_VS_OUT_CNTL);
            wiftrans_rdna::position_layout(
                self.scope, self.at, stage.part, &code.insts, layout, &stages.device.vs_out,
            );
            match layout {
                Some(word) => {
                    let result = vs_out_spec(&code.insts, word, &stages.device);
                    self.check(
                        stage,
                        Check::VertexOutput,
                        Outcome::Exact(result.is_ok()),
                        Some(u64::from(word)),
                        result.err().map_or("-", |error| error.detail),
                    );
                }
                None => self.residual(stage, Check::VertexOutput, "PA_CL_VS_OUT_CNTL_unproved"),
            }
        }

        let count = self
            .regs
            .proven(Space::Sh, stage.rsrc2)
            .then(|| user_count(sh(self.regs, stage.rsrc2)));
        let planned = count.map(|count| {
            let plan = wiftrans_rdna::analysis(
                self.scope, self.at, stage.part, &code.words, &code.insts, count, stage.base,
                Default::default(),
            );
            let key = (code.hash, count, stage.base);
            // A hash match does not establish identity for shadow reuse.
            stages
                .decoded
                .get(&code.hash)
                .filter(|cached| cached.words == code.words)
                .and_then(|_| stages.plans.get(&key).cloned())
                .unwrap_or_else(|| NativeStages::<C>::finish_plan(&code, stage.base, plan))
        });
        let planned = match planned {
            Some(Ok(planned)) => {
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
        wiftrans_rdna::formatted_accesses(self.scope, self.at, stage.part, &code.insts, plan);
        for instruction in &code.insts {
            translate::preflight::instruction(instruction, plan, |guard| {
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
        }

        let spec = self.stage_spec(stages, stage, slot);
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
        wiftrans_rdna::sampler_checks(self.scope, self.at, stage.part, &code.insts, stage_kind, plan, plain.as_ref());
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
                        Outcome::Exact,
                    ),
                    guard.operand.map(u64::from),
                    guard.name,
                );
            },
        );
        if let (Some(spec), Some(plan)) = (full, plan) {
            let control = context(self.regs, targets::PA_SC_SHADER_CONTROL);
            wiftrans_rdna::pops_protocol(self.scope, self.at, stage.part, &code.words, &code.insts, &spec, control);
            if !vertex {
                let frame = crate::gpu::offer_modes::current().frame(ash::vk::ShaderStageFlags::FRAGMENT);
                wiftrans_rdna::wave_or(self.scope, self.at, stage.part, &code.words, &code.insts, &spec, frame);
            }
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
        let Some(addr) = stage.address(self.regs) else {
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
        let Some((object, lookup)) = stages.objects.inspect(addr) else {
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
            self.residual(
                stage,
                Check::ProgramBytes,
                "program_bytes_missing_writer_or_save_proof",
            );
            return (Some(addr), None, slot);
        }
        let code = words.and_then(|words| {
            let hash = content_hash(&words);
            if let Some(code) = stages.decoded.get(&hash).filter(|code| code.words == words) {
                Ok(code.clone())
            } else {
                NativeStages::<C>::decode_words(words, hash)
            }
        });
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
                    wiftrans_rdna::program_words(self.scope, self.at, stage.part, &words);
                    let mut end = 0;
                    let result = rdna::visit_native_program(&words, |inst| {
                        end = inst.pc + 4 * u32::from(inst.len);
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
            self.residual(stage, Check::StageSpec, "stage_spec_registers_unproved");
            return None;
        }
        let result = if vertex {
            stages.vertex_spec(regs, slot)
        } else {
            stages.pixel_spec_impl::<false>(regs, crate::gpu::offer_modes::current())
        };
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
        for slot in 0..count {
            let reg = stage.user + u32::from(slot);
            let proved = self.regs.proven(Space::Sh, reg);
            all_proved &= proved;
            self.check(
                stage,
                Check::UserSgpr,
                Outcome::Exact(proved),
                Some(u64::from(reg)),
                "user_sgpr_register_proof",
            );
        }
        if !all_proved {
            self.residual(stage, Check::Resources, "user_sgpr_words_unproved");
            self.residual(stage, Check::StagePayload, "scalar_load_inputs_unproved");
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
        let result = native_specs(planned, &facts, &mut spec)
            .map_err(failed)
            .and_then(|()| stages.finish_stage_spec(self.regs, code, planned, &mut spec));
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
                let modes = crate::gpu::offer_modes::current();
                let flags = if spec.stage == StageKind::Vertex {
                    ash::vk::ShaderStageFlags::VERTEX
                } else {
                    ash::vk::ShaderStageFlags::FRAGMENT
                };
                let lower = |spec: &Spec, visits: &mut Vec<_>| {
                    translate::what_if::pops_checks::translate(
                        &code.insts, plan, spec, modes.frame(flags), modes.stage_lanes(flags),
                        modes.pops_memory_model, |row| visits.push(row),
                    )
                };
                let mut visits = Vec::new();
                let translated = lower(&plain_spec(spec), &mut visits);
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
                    visits.extend(stored_visits.into_iter().filter(|row| row.site == offset));
                    if stored.is_err() && visits.iter().all(|row| row.site != offset) {
                        visits.push(translate::what_if::Visit {
                            site: offset,
                            operand: None,
                            verdict: translate::what_if::Verdict::Residual("stored_lod_lowering_predecessor_refused"),
                        });
                    }
                }
                match translated {
                    Err(error) => Translation {
                        translated: false,
                        offer: None,
                        detail: vec![error.into()],
                        visits,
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
                            visits,
                        }
                    }
                }
            });
        self.scope
            .shader_checks
            .detail(self.at, stage.part, &result.detail);
        for &row in &result.visits {
            wiftrans_rdna::record(self.scope, self.at, stage.part, row);
        }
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
