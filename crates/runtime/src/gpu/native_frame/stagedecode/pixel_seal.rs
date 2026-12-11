//! Pixel-register decisions consumed by the native stage specification.

use super::{PsInput, Regs, field_seal::{Field, adopt_field}};
use crate::gpu::native_frame::{compute::At, msaa};
use rdna::{seal::{Evaluation, EvaluationPolicy, Input, Occurrence, On, Provenance, RowKey, Run, WitnessBatch}, translate::SampleMode};

#[derive(Clone, Copy)]
pub(super) enum ControlRefusal { Bits, Offset }

type Control = Result<PsInput, ControlRefusal>;

pub(super) trait PixelPlan {
    fn sample_mode(&mut self, regs: &Regs, input: u32) -> SampleMode;
    fn count(&mut self, count: u32) -> bool;
    fn control(&mut self, word: u32, mask: u32) -> Control;
    fn wrap(&mut self, barycentric: bool, needed: bool) -> bool;
}

pub(super) struct NativePixel;

impl PixelPlan for NativePixel {
    #[inline(always)]
    fn sample_mode(&mut self, regs: &Regs, input: u32) -> SampleMode {
        adopt_sample_mode(&mut Evaluation::off(), regs, input)
    }

    #[inline(always)]
    fn count(&mut self, count: u32) -> bool {
        adopt_field(&mut Evaluation::off(), Field::InputCount(count))
    }

    #[inline(always)]
    fn control(&mut self, word: u32, mask: u32) -> Control {
        adopt_control(&mut Evaluation::off(), word, mask)
    }

    #[inline(always)]
    fn wrap(&mut self, barycentric: bool, needed: bool) -> bool {
        adopt_field(&mut Evaluation::off(), Field::InputWrap { barycentric, needed })
    }
}

#[inline(always)]
fn adopt_sample_mode<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, regs: &Regs, input: u32) -> SampleMode {
    let mode = msaa::pixel_mode_with(evaluation, regs, input);
    rdna::consume_decision!(P, evaluation, "translation.pixel.mode.consume", mode)
}

#[inline(always)]
fn check_control<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, word: u32, mask: u32) -> Control {
    if !super::pixel_control_valid(word, mask) {
        return rdna::decide!(P, evaluation, "translation.pixel.control.bits", Err(ControlRefusal::Bits));
    }
    if super::pixel_input_offset_bad(word) {
        return rdna::decide!(P, evaluation, "translation.pixel.control.offset", Err(ControlRefusal::Offset));
    }
    let offset = word & 63;
    rdna::decide!(P, evaluation, "translation.pixel.control.accept", Ok(PsInput {
        param: (offset & 31) as u8,
        flat: word & (1 << 10) != 0,
        default: (offset == 32).then_some(((word >> 8) & 3) as u8),
    }))
}

#[inline(always)]
fn adopt_control<P: EvaluationPolicy>(evaluation: &mut Evaluation<'_, P>, word: u32, mask: u32) -> Control {
    let control = check_control(evaluation, word, mask);
    rdna::consume_decision!(P, evaluation, "translation.pixel.control.consume", control)
}

const OWNER: &str = "crates/runtime/src/gpu/native_frame/stagedecode.rs::pixel_spec_with";
const SURVEY_OWNER: &str = "crates/runtime/src/gpu/native_frame/stagedecode.rs::observe_stage_registers";
const REACHED: &str = "reached reader or stage decision under the named prerequisites";
const FIELD: &str = "applicable stage or decoded packet";
const VALUE: &str = "reader or stage operands available, or the named proof/value domain";

const fn row(owner: &'static str, check: &'static str, prerequisite: &'static str) -> RowKey<'static> {
    RowKey { family: "wiftrans", owner, check, part: "0", prerequisite }
}

const MODE: &[(RowKey<'static>, bool)] = &[
    (row(OWNER, "stage.pixel.sample_mode", FIELD), true),
    (row(OWNER, "site.d661de2999b5.1", REACHED), true),
    (row(SURVEY_OWNER, "site.75aa0ca0eaba.1", REACHED), true),
    (row(SURVEY_OWNER, "site.1ca5613b7342.1", REACHED), false),
];
const COUNT: &[(RowKey<'static>, bool)] = &[
    (row(OWNER, "stage.pixel.input_count", FIELD), true),
    (row(OWNER, "site.ca53407c26c5.1", VALUE), true),
    (row(OWNER, "site.e892b4b39b54.1", REACHED), true),
    (row(SURVEY_OWNER, "site.302200e8c317.1", REACHED), true),
    (row(SURVEY_OWNER, "site.6ef8caf1382c.3", REACHED), true),
];
const CONTROLS: &[(RowKey<'static>, bool)] = &[
    (row(OWNER, "stage.pixel.input_bits", FIELD), true),
    (row(OWNER, "site.b18165fec6c5.1", VALUE), true),
    (row(OWNER, "site.f30ea49aa576.1", REACHED), true),
    (row(OWNER, "stage.pixel.input_offset", FIELD), true),
    (row(OWNER, "site.0a65e2fa520a.1", VALUE), true),
    (row(OWNER, "site.e33ec101c200.1", REACHED), true),
    (row(SURVEY_OWNER, "site.5e6155cb608f.1", REACHED), false),
];
const WRAP: &[(RowKey<'static>, bool)] = &[
    (row(OWNER, "stage.pixel.input_wrap", FIELD), true),
    (row(OWNER, "site.36a0bdc41c29.1", VALUE), true),
    (row(OWNER, "site.3e7c7c092487.1", REACHED), true),
    (row(SURVEY_OWNER, "site.ce30bf9c8bab.1", REACHED), false),
];

pub(super) struct RecordPixel<F> {
    pub batch: F,
    pub run: Option<Run>,
    pub at: At,
    pub inputs: Inputs,
    pub barycentric: bool,
    pub next_control: u32,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Guard {
    Mode,
    Interface,
    SamplePosition,
    SampleCoverage,
    Layout,
    Count,
    Export(u32),
    Control(u32),
    HeldControl(u32),
    Wrap,
    Pops,
    Accept,
}

#[derive(Clone, Copy)]
pub(super) enum Inputs {
    Exact,
    ExactPrefix { mode: bool, controls: u32, wrap: bool },
    Partition { guard: Guard, representative: &'static str },
}

impl<F: FnMut(&mut dyn FnMut(&mut WitnessBatch))> RecordPixel<F> {
    fn record<R>(
        &mut self, guard: Guard, rows: &[(RowKey<'static>, bool)], domain: &'static str,
        reached: impl Fn(RowKey<'static>) -> bool,
        mut evaluate: impl FnMut(&mut Evaluation<'_, On>) -> R,
    ) -> Option<R> {
        let mut result = None;
        let run = self.run?;
        let representative = match self.inputs {
            Inputs::Exact => None,
            Inputs::ExactPrefix { mode, controls, wrap } => match guard {
                Guard::Mode if mode => None,
                Guard::Control(slot) if slot < controls => None,
                Guard::Wrap if wrap => None,
                _ => return None,
            },
            Inputs::Partition { guard: selected, representative } if guard == selected => Some(representative),
            Inputs::Partition { .. } => return None,
        };
        let (at, barycentric) = (self.at, self.barycentric);
        (self.batch)(&mut |batch| {
            for &(row, row_varied) in rows {
                if row_varied != representative.is_some() || !reached(row) { continue; }
                let mut evaluation = Evaluation::<On>::begin(batch, || Input {
                    row, scenario: "adopted_pixel_plan", class: "native_pixel_input", run,
                    occurrence: Occurrence { command: at.cmd(), version: at.submit, generation: at.packet },
                    provenance: if let Some(representative) = representative {
                        Provenance::Varied {
                            domain, representative,
                            preserved: "proved command-time registers and the device offer",
                        }
                    } else {
                        Provenance::Exact { facts: "proved operands and prerequisites of the reached pixel guard" }
                    },
                    device_offer: u64::from(barycentric), specialization: "pixel_register_plan",
                });
                result = Some(evaluate(&mut evaluation));
            }
        });
        result
    }
}

impl<F: FnMut(&mut dyn FnMut(&mut WitnessBatch))> PixelPlan for RecordPixel<F> {
    fn sample_mode(&mut self, regs: &Regs, input: u32) -> SampleMode {
        self.record(Guard::Mode, MODE, "all raster and iteration encodings and both coverage-bit values", |_| true,
            |evaluation| adopt_sample_mode(evaluation, regs, input))
            .unwrap_or_else(|| NativePixel.sample_mode(regs, input))
    }

    fn count(&mut self, count: u32) -> bool {
        self.record(Guard::Count, COUNT, "NUM_INTERP 0 through 32 or 33 through 63", |_| true,
            |evaluation| adopt_field(evaluation, Field::InputCount(count)))
            .unwrap_or_else(|| NativePixel.count(count))
    }

    fn control(&mut self, word: u32, mask: u32) -> Control {
        let barycentric = self.barycentric;
        let slot = self.next_control;
        self.next_control += 1;
        self.record(Guard::Control(slot), CONTROLS, "declared slot; reserved bits and correlated OFFSET and FLAT_SHADE",
            |row| row.check != "site.5e6155cb608f.1" || !barycentric,
            |evaluation| adopt_control(evaluation, word, mask))
            .unwrap_or_else(|| NativePixel.control(word, mask))
    }

    fn wrap(&mut self, barycentric: bool, needed: bool) -> bool {
        self.record(Guard::Wrap, WRAP, "declared valid inputs; zero or nonzero aggregate native wrap at the captured device offer",
            |row| row.check != "site.ce30bf9c8bab.1" || needed,
            |evaluation| adopt_field(evaluation, Field::InputWrap { barycentric, needed }))
            .unwrap_or_else(|| NativePixel.wrap(barycentric, needed))
    }
}

#[cfg(test)]
pub(super) mod tests;
