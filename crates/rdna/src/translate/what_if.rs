//! Replay-only observations of RDNA translator predicates.
//! The strict and live entry points do not call these visitors.

pub(super) mod mem_checks;
pub use super::mem::diagnostics::{MemoryPoint, translate_memory_observed};
pub use mem_checks::{
    ComputeMemoryInputs, LastGroupSubgroup, MemoryVisit, SubgroupBranch, compute_memory_lowering,
    memory_lowering, subgroup_wave_structure,
};

/// Replay uses the same emitter with deterministic wave analysis. Legacy
/// environment selectors tied to a guest program location are bypassed.
pub fn translate_for_replay(
    code: &[crate::Inst], plan: &crate::analysis::Plan, spec: &super::Spec,
    frame: super::SgFrame, subgroup_lanes: u32, pops_memory_model: bool,
) -> super::R<super::Output> {
    super::translate_with::<true>(code, plan, spec, frame, subgroup_lanes, true, pops_memory_model)
}

mod float_checks;
pub use float_checks::float_mode;
mod export_checks;
mod position_checks;
pub use export_checks::memory_exports;
mod resource_checks;
mod sample_checks;
pub use sample_checks::sampler_checks;
mod buffer_checks;
mod operand_checks;
pub use buffer_checks::buffer_formats;
pub use operand_checks::{dpp, lds_size};
pub use position_checks::position_exports;
pub use resource_checks::resource_layout;
mod preflight_checks;
pub use preflight_checks::{formatted_accesses, instruction, program_input};
pub(super) mod emit_checks;
pub use emit_checks::{EmissionInputs, NativeDecision, NativeEmission, NativeEmissionMode, append_proofs, emission, emission_candidate, emission_inputs, emission_inputs_with_builder, memory_segment};
pub mod pops_checks;
pub(crate) mod wave_checks;
pub use wave_checks::{NativePredicate, OpcodeDomain, OpcodeSet, semantic_inputs};
pub use wave_checks::{lowering_skipped, lowering_unavailable};

use super::posexport::{self, Layout, Offer, OfferCheck};

/// Run the native stage translator and collect only branches reached during
/// that translation. The caller owns these visits separately from the module.
pub fn translate_observed(
    code: &[crate::Inst],
    plan: &crate::analysis::Plan,
    spec: &super::Spec,
    frame: super::SgFrame,
    subgroup_lanes: u32,
    pops_memory_model: bool,
    visits: &mut Vec<Visit>,
) -> Result<super::Output, String> {
    super::translate_emission(code, plan, spec, frame, subgroup_lanes, true, pops_memory_model,
        emit_checks::ReportLowering(|row| visits.push(row)))
}

/// Stable identity of one independently visited catalogue row.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Site {
    pub id: &'static str,
    pub refusal: &'static str,
    pub source: &'static str,
    pub stand_in: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Projection {
    pub fields: &'static str,
    pub encodings: u8,
    pub applicable_bits: u64,
    pub pass_bits: u64,
}

impl Projection {
    pub(super) fn observe(&mut self, index: u8, pass: Option<bool>) {
        if let Some(pass) = pass {
            self.applicable_bits |= 1u64 << index;
            if pass {
                self.pass_bits |= 1u64 << index;
            }
        }
    }
}

/// A predicate of the form value & mask == expected on a word whose variable
/// bits are the given subset. The other bits are fixed to zero by the domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Masked {
    pub fields: &'static str,
    pub variable: u32,
    pub mask: u32,
    pub expected: u32,
}

impl Masked {
    pub fn always_fails(self) -> bool {
        self.expected & !self.variable != 0
    }

    pub fn always_passes(self) -> bool {
        !self.always_fails() && self.mask & self.variable == 0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Bounded {
    pub fields: &'static str,
    pub max: u32,
    pub pass_through: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Exact(bool),
    Native(NativePredicate),
    Opcodes(&'static OpcodeDomain),
    Assumed { pass: bool, proof: &'static str },
    NotApplicable(&'static str),
    Projected(Projection),
    Masked(Masked),
    Bounded(Bounded),
    Residual(&'static str),
    NativeEmission(NativeEmission),
}

impl Verdict {
    pub fn exact_result(self) -> Option<bool> {
        match self {
            Self::Exact(pass) => Some(pass),
            Self::Native(check) => Some(check.passed()),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Visit {
    pub site: &'static Site,
    pub operand: Option<u64>,
    pub verdict: Verdict,
}

impl Visit {
    pub(super) fn exact(
        site: &'static Site,
        operand: u32,
        pass: Option<bool>,
        inactive: &'static str,
    ) -> Self {
        Self {
            site,
            operand: Some(u64::from(operand)),
            verdict: pass.map_or(Verdict::NotApplicable(inactive), Verdict::Exact),
        }
    }
}

const LAYOUT: &str = "Mesa gfx103 PA_CL_VS_OUT_CNTL; AMD RDNA2 ISA Table 106 EXP TARGET";
const POSITION: &Site = &Site {
    id: "site.301fe9b4930c.1",
    refusal: posexport::refusal::DISTANCE_VECTOR_OFF,
    source: LAYOUT,
    stand_in: "V",
};

use posexport::refusal::*;

const OFFER_SITES: [Site; 10] = [
    Site {
        id: "site.906e5da653c8.1",
        refusal: DEVICE_CLIP,
        source: "Mesa gfx103 PA_CL_VS_OUT_CNTL; Vulkan VkPhysicalDeviceFeatures::shaderClipDistance",
        stand_in: "V",
    },
    Site {
        id: "site.3533311820a4.1",
        refusal: DEVICE_MAX_CLIP,
        source: "Mesa gfx103 PA_CL_VS_OUT_CNTL; Vulkan VkPhysicalDeviceLimits::maxClipDistances",
        stand_in: "V",
    },
    Site {
        id: "site.0d27375d91a3.1",
        refusal: DEVICE_CULL,
        source: "Mesa gfx103 PA_CL_VS_OUT_CNTL; Vulkan VkPhysicalDeviceFeatures::shaderCullDistance",
        stand_in: "V",
    },
    Site {
        id: "site.e78b15ea2b5f.1",
        refusal: DEVICE_MAX_CULL,
        source: "Mesa gfx103 PA_CL_VS_OUT_CNTL; Vulkan VkPhysicalDeviceLimits::maxCullDistances",
        stand_in: "V",
    },
    Site {
        id: "site.0e6c92a6630c.1",
        refusal: DEVICE_MAX_COMBINED,
        source: "Mesa gfx103 PA_CL_VS_OUT_CNTL; Vulkan VkPhysicalDeviceLimits::maxCombinedClipAndCullDistances",
        stand_in: "V",
    },
    Site {
        id: "site.7c0715457389.1",
        refusal: DEVICE_LAYER,
        source: "Mesa gfx103 PA_CL_VS_OUT_CNTL; Vulkan VkPhysicalDeviceVulkan12Features::shaderOutputLayer",
        stand_in: "V",
    },
    Site {
        id: "site.5adf44166e64.1",
        refusal: DEVICE_VIEWPORT,
        source: "Mesa gfx103 PA_CL_VS_OUT_CNTL; Vulkan VkPhysicalDeviceVulkan12Features::shaderOutputViewportIndex",
        stand_in: "V",
    },
    Site {
        id: "site.1ada4d437ceb.1",
        refusal: DEVICE_VIEWPORT_LAYER_EXT,
        source: "Mesa gfx103 PA_CL_VS_OUT_CNTL; Vulkan SPIR-V environment ShaderViewportIndexLayerEXT",
        stand_in: "V",
    },
    Site {
        id: "site.25a1c0c1f4a6.1",
        refusal: DEVICE_MULTI_VIEWPORT,
        source: "Mesa gfx103 PA_CL_VS_OUT_CNTL; SPIR-V ShaderViewportIndexLayerEXT implies MultiViewport",
        stand_in: "V",
    },
    Site {
        id: "site.6f9a5ba6fa86.1",
        refusal: DEVICE_MAX_VIEWPORTS,
        source: "Mesa gfx103 PA_CL_VS_OUT_CNTL; Vulkan VkPhysicalDeviceLimits::maxViewports",
        stand_in: "V",
    },
];

fn offer_site(check: OfferCheck) -> &'static Site {
    &OFFER_SITES[check as usize]
}

const OFFER_CHECKS: [OfferCheck; 10] = [
    OfferCheck::Clip,
    OfferCheck::MaxClip,
    OfferCheck::Cull,
    OfferCheck::MaxCull,
    OfferCheck::Combined,
    OfferCheck::Layer,
    OfferCheck::Viewport,
    OfferCheck::ViewportLayerExt,
    OfferCheck::MultiViewport,
    OfferCheck::MaxViewports,
];

const LOWER_VECTOR: u32 = 1 << 22;
const UPPER_VECTOR: u32 = 1 << 23;
const MISC_ENABLE: u32 = 1 << 21;
const LAYER_ENABLE: u32 = 1 << 18;
const VIEWPORT_ENABLE: u32 = 1 << 19;

const DISTANCE_FIELDS: &str = "PA_CL_VS_OUT_CNTL classes, index=any_dist0_3+2*any_dist4_7+4*CCDIST0_VEC_ENA+8*CCDIST1_VEC_ENA";
const COUNT_FIELDS: &str = "PA_CL_VS_OUT_CNTL classes, clip=popcount(CLIP_DIST_ENA), cull=popcount(CULL_DIST_ENA&~CLIP_DIST_ENA), index=(clip+cull)*(clip+cull+1)/2+clip";
const MISC_FIELDS: &str = "PA_CL_VS_OUT_CNTL classes, index=USE_VTX_RENDER_TARGET_INDX+2*USE_VTX_VIEWPORT_INDX+4*VS_OUT_MISC_VEC_ENA";

fn distance_domain() -> Projection {
    let mut result = Projection {
        fields: DISTANCE_FIELDS,
        encodings: 16,
        applicable_bits: 0,
        pass_bits: 0,
    };
    for index in 0..16 {
        // Each presence bit represents any nonempty subset of four slots.
        let word = u32::from(index & 1) | u32::from(index & 2) << 3 | u32::from(index & 12) << 20;
        result.observe(index, Some(Layout::of(word).distance_vectors_present()));
    }
    result
}

fn count_word(clips: u8, culls: u8) -> u32 {
    let clip_bits = (1u32 << clips) - 1;
    let cull_bits = ((1u32 << culls) - 1) << clips;
    clip_bits | (cull_bits << 8) | LOWER_VECTOR | UPPER_VECTOR
}

fn misc_word(index: u8) -> u32 {
    u32::from(index & 1) * LAYER_ENABLE
        | u32::from((index >> 1) & 1) * VIEWPORT_ENABLE
        | u32::from(index >> 2) * MISC_ENABLE
}

fn offer_domains(offer: &Offer, planes: u32) -> [Projection; 10] {
    let empty = |fields, encodings| Projection {
        fields,
        encodings,
        applicable_bits: 0,
        pass_bits: 0,
    };
    let mut result: [Projection; 10] = std::array::from_fn(|index| {
        if index < 5 {
            empty(COUNT_FIELDS, 45)
        } else {
            empty(MISC_FIELDS, 8)
        }
    });
    // Every pair with sum <= 8 is feasible. Identities and ordering of slots
    // do not enter the five count predicates once those counts are fixed.
    for total in 0..=8 {
        for clips in 0..=total {
            let index = total * (total + 1) / 2 + clips;
            Layout::of(count_word(clips, total - clips)).visit_offer(
                offer,
                planes,
                |check, pass| {
                    let slot = check as usize;
                    if slot < 5 {
                        result[slot].observe(index, pass);
                    }
                },
            );
        }
    }
    for index in 0..8 {
        Layout::of(misc_word(index)).visit_offer(offer, planes, |check, pass| {
            let slot = check as usize;
            if slot >= 5 {
                result[slot].observe(index, pass);
            }
        });
    }
    result
}

/// Collect the layout/offer checks for a vertex program that exports POS1 or
/// later. A missing register has its source-defined PA_CL_VS_OUT_CNTL domain.
/// Vulkan properties always come from the caller's actual device facts.
///
/// Replay charges one record per rule and, for a missing register, a fixed
/// number of CPU evaluations of the projected guest fields. This issues no GPU work.
pub fn position_layout(
    insts: &[crate::Inst],
    word: Option<u32>,
    offer: &Offer,
    mut visit: impl FnMut(Visit),
) {
    if !posexport::exports_pos1(insts) {
        let verdict = Verdict::NotApplicable("no_export_after_pos0");
        visit(Visit {
            site: POSITION,
            operand: None,
            verdict,
        });
        for check in OFFER_CHECKS {
            visit(Visit {
                site: offer_site(check),
                operand: None,
                verdict,
            });
        }
        return;
    }
    // The native vertex spec includes two Z clip planes.
    const PLANES: u32 = 2;
    if let Some(word) = word {
        let layout = Layout::of(word);
        visit(Visit::exact(
            POSITION,
            word,
            Some(layout.distance_vectors_present()),
            "-",
        ));
        layout.visit_offer(offer, PLANES, |check, pass| {
            visit(Visit::exact(
                offer_site(check),
                word,
                pass,
                "position_output_unused",
            ));
        });
    } else {
        visit(Visit {
            site: POSITION,
            operand: None,
            verdict: Verdict::Projected(distance_domain()),
        });
        for (check, domain) in OFFER_CHECKS.into_iter().zip(offer_domains(offer, PLANES)) {
            visit(Visit {
                site: offer_site(check),
                operand: None,
                verdict: Verdict::Projected(domain),
            });
        }
    }
}

/// Standalone POPS terms which read only an established instruction and its
/// command's stage. The remaining protocol proof requires the real Spec.
pub fn pops_instructions(code: &[crate::Inst], stage: super::Stage, mut visit: impl FnMut(Visit)) {
    super::pops::instruction_checks(code, stage == super::Stage::Fragment, &mut visit);
    wave_checks::send_messages(code, stage, visit);
}

pub fn pops_protocol(code: &[crate::Inst], spec: &super::Spec, visit: impl FnMut(Visit)) -> Option<u32> {
    super::pops::observe_prepare(code, spec, visit)
}

pub fn pops_delivery(required: u32, control: Option<u32>, visit: impl FnMut(Visit)) {
    super::pops::observe_delivery(required, control, visit);
}

/// The wave reduction recognizer only runs for an exact 32-lane subgroup
/// frame and a wave64 pixel stage. Compute wave-mask modes do not apply.
pub fn wave_or(
    code: &[crate::Inst],
    spec: &super::Spec,
    frame: super::SgFrame,
    mut visit: impl FnMut(Visit),
) {
    if spec.stage != super::Stage::Fragment || !spec.wave64 || frame != super::SgFrame::Exact32 {
        return;
    }
    let prepared = super::pops::prepare(code, spec);
    match prepared {
        Ok(Some(region)) => super::waveor::observe_or_reads(&region.body(code), visit),
        Ok(None) => super::waveor::observe_or_reads(code, visit),
        Err(_) => {
            // The lowering instruction sequence is unproved.
            // Its chain rules do not have a domain over an unknown region.
            super::waveor::unprepared_or_reads(code, &mut visit);
        }
    }
}

const DECODE_ENCODING: &Site = &Site {
    id: "site.814f55aa562a.1",
    refusal: "rdna_instruction_encoding_unknown",
    source: "AMD RDNA2 ISA §§13.1–13.9, instruction ENCODING tags",
    stand_in: "V",
};
const DECODE_WORD: &Site = &Site {
    id: "site.9e36f12e0ee0.1",
    refusal: "rdna_instruction_word_unreadable",
    source: "Saved AGC shader extent; AMD RDNA2 ISA §11.1, microcode encoding",
    stand_in: "P",
};
const DECODE_EXTRA: &Site = &Site {
    id: "site.eb22d84f459b.1",
    refusal: "rdna_instruction_extension_unreadable",
    source: "Saved AGC shader extent; AMD RDNA2 ISA §§13.1–13.9, instruction formats and extension dwords",
    stand_in: "P",
};

fn decode_site(check: crate::DecodeCheck) -> &'static Site {
    use crate::DecodeCheck::*;
    match check {
        FirstWord => DECODE_WORD,
        NextWord => DECODE_EXTRA,
        Encoding => DECODE_ENCODING,
    }
}

/// A diagnostic walk over established instruction boundaries. The offset in
/// each operand identifies the precise dword checked within the given program.
pub fn program_words(
    words: &[u32],
    mut visit: impl FnMut(Visit),
) -> Result<(), crate::DecodeError> {
    let mut check = |kind, word: usize, pass| {
        visit(Visit {
            site: decode_site(kind),
            operand: Some(4 * word as u64),
            verdict: Verdict::Exact(pass),
        });
    };
    if words.is_empty() {
        // The caller asked about a program entry even though its extent
        // cannot supply the very first word. Ask the real read predicate.
        return crate::decode_with(words, 0, &mut check).map(drop);
    }
    crate::walk_program(
        words,
        true,
        |words, i| crate::decode_with(words, i, &mut check),
        |_| {},
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn position_program(target: u32) -> Vec<crate::Inst> {
        crate::decode_native_program(&[0xf800_000f | target << 4, 0, 0xbf81_0000]).unwrap()
    }

    fn full_offer() -> Offer {
        Offer {
            clip_distance: true,
            cull_distance: true,
            output_layer: true,
            output_viewport_index: true,
            viewport_index_layer_ext: true,
            multi_viewport: true,
            max_clip: 10,
            max_cull: 8,
            max_combined: 10,
            max_viewports: 16,
            ..Offer::default()
        }
    }

    #[test]
    fn position_projection_matches_every_clip_and_cull_mask() {
        let offer = Offer {
            max_combined: 6,
            max_clip: 6,
            max_cull: 4,
            ..full_offer()
        };
        let domains = offer_domains(&offer, 2);
        let distance = distance_domain();
        for raw in 0..=0xffffu32 {
            let clips = (raw & 0xff).count_ones();
            let culls = ((raw >> 8) & !raw & 0xff).count_ones();
            let total = clips + culls;
            let index = total * (total + 1) / 2 + clips;
            let flag = 1u64 << index;
            assert_eq!(domains[1].pass_bits & flag != 0, clips != 0 && clips <= 4);
            assert_eq!(domains[3].pass_bits & flag != 0, culls != 0 && culls <= 4);
            assert_eq!(domains[4].pass_bits & flag != 0, total != 0 && total <= 4);
            for vector in 0..4 {
                let word = raw | vector << 22;
                let present = (raw | (raw >> 8)) & 0xff;
                let index = u32::from(present & 0xf != 0)
                    | u32::from(present & 0xf0 != 0) << 1
                    | vector << 2;
                let projected_pass = distance.pass_bits >> index & 1 != 0;
                assert_eq!(
                    projected_pass,
                    Layout::of(word).check().is_ok(),
                    "{word:#x}"
                );
            }
        }
        // A single active interior count can exceed maxCombined even though each local limit passes.
        let interior = 5 * 6 / 2 + 2;
        assert_ne!(domains[1].pass_bits >> interior & 1, 0);
        assert_ne!(domains[3].pass_bits >> interior & 1, 0);
        assert_eq!(domains[4].pass_bits >> interior & 1, 0);
    }

    #[test]
    fn position_visits_match_each_native_first_error_with_unchanged_siblings() {
        use posexport::refusal as r;
        let stage = position_program(13);
        let offer = full_offer();
        let word = count_word(2, 2) | misc_word(7);
        let control = |layout: Option<u32>, device: &Offer| {
            let mut rows = Vec::new();
            position_layout(&stage, layout, device, |row| rows.push(row));
            rows
        };
        let clean = control(Some(word), &offer);
        assert_eq!(clean.len(), 11);
        assert!(clean.iter().all(|row| row.verdict == Verdict::Exact(true)));
        let cases = [
            (
                r::DEVICE_CLIP,
                Offer {
                    clip_distance: false,
                    ..offer
                },
            ),
            (
                r::DEVICE_MAX_CLIP,
                Offer {
                    max_clip: 3,
                    ..offer
                },
            ),
            (
                r::DEVICE_CULL,
                Offer {
                    cull_distance: false,
                    ..offer
                },
            ),
            (
                r::DEVICE_MAX_CULL,
                Offer {
                    max_cull: 1,
                    ..offer
                },
            ),
            (
                r::DEVICE_MAX_COMBINED,
                Offer {
                    max_combined: 5,
                    ..offer
                },
            ),
            (
                r::DEVICE_LAYER,
                Offer {
                    output_layer: false,
                    ..offer
                },
            ),
            (
                r::DEVICE_VIEWPORT,
                Offer {
                    output_viewport_index: false,
                    ..offer
                },
            ),
            (
                r::DEVICE_VIEWPORT_LAYER_EXT,
                Offer {
                    viewport_index_layer_ext: false,
                    ..offer
                },
            ),
            (
                r::DEVICE_MULTI_VIEWPORT,
                Offer {
                    multi_viewport: false,
                    ..offer
                },
            ),
            (
                r::DEVICE_MAX_VIEWPORTS,
                Offer {
                    max_viewports: 15,
                    ..offer
                },
            ),
        ];
        for (refusal, device) in cases {
            let layout = Layout::of(word);
            assert_eq!(layout.check_offer(&device, 2), Err(refusal));
            let real = control(Some(word), &device);
            let stand_in = control(None, &device);
            for ((row, control), shadow) in real.iter().zip(&clean).zip(stand_in) {
                assert_eq!(row.site, control.site);
                assert_eq!(row.site, shadow.site);
                let pass = row.site.refusal != refusal;
                assert_eq!(row.verdict, Verdict::Exact(pass));
                let Verdict::Projected(domain) = shadow.verdict else {
                    panic!("{shadow:?}")
                };
                let index = if domain.fields == DISTANCE_FIELDS {
                    13
                } else if domain.fields == COUNT_FIELDS {
                    12
                } else {
                    7
                };
                assert_eq!(domain.pass_bits >> index & 1 != 0, pass, "{shadow:?}");
            }
        }

        let no_device = Offer::default();
        let refusal = |row: &Visit| row.verdict == Verdict::Exact(false);
        let real = control(Some(word), &no_device);
        assert_eq!(real.iter().filter(|row| refusal(row)).count(), 9);
        assert_eq!(
            Layout::of(word).check_offer(&no_device, 2),
            Err(r::DEVICE_CLIP)
        );

        let broken = word & !UPPER_VECTOR | 1 << 4;
        assert_eq!(Layout::of(broken).check(), Err(r::DISTANCE_VECTOR_OFF));
        assert_eq!(
            control(Some(broken), &offer)[0].verdict,
            Verdict::Exact(false)
        );

        let mut outside = Vec::new();
        position_layout(&position_program(12), None, &no_device, |row| {
            outside.push(row)
        });
        assert_eq!(outside.len(), clean.len());
        assert!(
            outside
                .iter()
                .all(|row| row.verdict == Verdict::NotApplicable("no_export_after_pos0"))
        );
    }
    #[test]
    fn decoder_visits_each_prefix_tag_and_extension_word() {
        for raw in 0..512u32 {
            let words = [raw << 23, 0, 0, 0, 0];
            let native = crate::decode(&words, 0).is_ok();
            let mut facts = Vec::new();
            let _ = program_words(&words, |row| facts.push(row));
            assert_eq!(facts[0], Visit::exact(DECODE_WORD, 0, Some(true), "-"));
            assert_eq!(
                facts[1],
                Visit::exact(DECODE_ENCODING, 0, Some(native), "-")
            );
        }
        let mut empty = Vec::new();
        assert!(program_words(&[], |row| empty.push(row)).is_err());
        assert_eq!(empty, [Visit::exact(DECODE_WORD, 0, Some(false), "-")]);
        for nsa in 0..4u32 {
            let mut complete = vec![0xf000_0000 | nsa << 1];
            complete.resize(2 + nsa as usize, 0);
            let mut full = Vec::new();
            assert!(program_words(&complete, |row| full.push(row)).is_ok());
            for at in 1..complete.len() {
                let mut truncated = Vec::new();
                let actual = crate::decode(&complete[..at], 0).unwrap_err();
                let observed =
                    program_words(&complete[..at], |row| truncated.push(row)).unwrap_err();
                assert_eq!(actual.0, observed.0);
                assert_eq!(
                    truncated.last(),
                    Some(&Visit::exact(DECODE_EXTRA, at as u32 * 4, Some(false), "-"))
                );
                assert_eq!(
                    full[truncated.len() - 1],
                    Visit::exact(DECODE_EXTRA, at as u32 * 4, Some(true), "-")
                );
            }
        }
    }
}
