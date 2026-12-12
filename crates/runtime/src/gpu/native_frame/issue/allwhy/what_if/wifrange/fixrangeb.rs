//! Inputs to the fixrangeb native range decisions.

use super::{RangeRule, Watch, witnesses::Memory};
use crate::gpu::{
    native_frame::{
        compute::GuestRange,
        guest::{Addr, GuestReader},
        issue::{
            allwhy::what_if::Outcome,
            arena::{PageVersions, RangeSet},
            seam::{BookRef, Unrun},
        },
        ranges::{self, RecordedBindings},
        stagedecode::NativeStages,
    },
    native_pass::rres_sampler::{self as sampler, SampleUses, SamplerCaps},
};
use crate::seal_audit::{self, AuditMode, Direction, DomainProof, Proofs};
use rdna::analysis::{Plan, Prov, Ptr, ResKind, Resource, ScalarLoad};
use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, Run, WitnessBatch, WriterInput};
use std::cell::{Cell, RefCell};
use std::sync::OnceLock;

const CROSSWALK: &str = include_str!("../../catalogue/wifrange.seal.tsv");
const CATALOGUE: &str = include_str!("../../catalogue/wifrange.tsv");
const BASE: u64 = 0x8000;

fn entries() -> &'static [rdna::seal::registry::Entry<'static>] {
    static ENTRIES: OnceLock<Vec<rdna::seal::registry::Entry<'static>>> = OnceLock::new();
    ENTRIES.get_or_init(|| rdna::seal::registry::parse("wifrange", CROSSWALK).unwrap())
}

#[derive(Clone, Copy)]
struct FixtureWatch<'a> {
    selected: &'static str,
    part: usize,
    input: &'a Cell<Option<Input>>,
    batch: &'a RefCell<WitnessBatch>,
}

impl Watch for FixtureWatch<'_> {
    const ENABLED: bool = false;

    fn seals_ranges(self) -> bool {
        true
    }

    fn record(self, _: RangeRule, _: u8, _: Outcome, _: Option<u64>, _: Option<&'static str>) {}

    fn seal_range<A, T>(
        self,
        predicate: &'static str,
        part: usize,
        operand: A,
        decide: impl FnOnce(A, &mut Evaluation<'_, On>) -> T,
    ) -> Result<T, A> {
        if predicate != self.selected || part != self.part {
            return Err(operand);
        }
        let Some(input) = self.input.take() else {
            return Err(operand);
        };
        let mut batch = self.batch.borrow_mut();
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || input);
        Ok(decide(operand, &mut evaluation))
    }
}

#[derive(Default)]
struct Driver {
    batch: RefCell<WitnessBatch>,
    expected: Vec<Input>,
    next: u64,
}

impl Driver {
    fn exercise<T>(
        &mut self,
        predicate: &'static str,
        class: &'static str,
        part: usize,
        provenance: Provenance,
        run: impl FnOnce(FixtureWatch<'_>) -> T,
    ) -> T {
        let entry = entries()
            .iter()
            .find(|entry| entry.binding.predicate == predicate && entry.class == class)
            .expect(predicate);
        let occurrence = match &provenance {
            Provenance::Tainted(writer) => Occurrence {
                command: writer.writer.command + 1,
                version: writer.writer.version,
                generation: writer.writer.generation,
            },
            _ => Occurrence {
                command: self.next,
                version: 0,
                generation: 0,
            },
        };
        self.next += 1;
        let supplied = Input {
            row: entry.row,
            scenario: "native",
            class,
            occurrence,
            run: Run::Fixture,
            provenance,
            device_offer: 0,
            specialization: "fixrangeb native fixture",
        };
        if matches!(supplied.provenance, Provenance::Tainted(_)) {
            // The unit audit requires independent expected instances for T. One
            // per class is enough here. Additional positions still run below.
            if !self
                .expected
                .iter()
                .any(|input| input.row == supplied.row && input.class == class)
            {
                self.expected.push(supplied.clone());
            }
        }
        let input = Cell::new(Some(supplied));
        let old_count = self.batch.borrow().events().count();
        let result = run(FixtureWatch {
            selected: predicate,
            part,
            input: &input,
            batch: &self.batch,
        });
        assert_eq!(
            self.batch.borrow().events().count(),
            old_count + 1,
            "{predicate} {class} part={part}"
        );
        result
    }
}

fn varied(class: &'static str, domain: &'static str) -> Provenance {
    Provenance::Varied {
        domain,
        representative: class,
        preserved: "remaining native operands and refusal order",
    }
}

fn premise(missing: &'static str) -> Provenance {
    Provenance::Premise {
        missing,
        preserved: "same native command operands and ordered arena",
    }
}

fn reader<'a, W: Watch>(
    memory: &'a Memory,
    stale: &'a RangeSet,
    watch: W,
) -> GuestReader<'a, false, W> {
    GuestReader {
        arena: memory,
        stale,
        unrun: None,
        blanket: true,
        log: None,
        sub: None,
        lax: None,
        watch,
    }
}

fn buffer(kind: ResKind, scalar: bool, dwords: Vec<Prov>) -> Resource {
    Resource {
        kind,
        dwords,
        scalar,
        written: false,
        read: true,
        formatted: false,
        atomic: false,
        table: None,
        extent: None,
        proven_extent: None,
        proven_index: 0,
        proven_voffset: 0,
        proven_soffset: 0,
    }
}

fn descriptor(base: u64, layout: u32, size: u32, control: u32) -> Vec<Prov> {
    [base as u32, ((base >> 32) as u32) | layout, size, control]
        .map(Prov::Const)
        .into()
}

fn targets(driver: &mut Driver) {
    let memory = Memory::new();
    let stale = RangeSet::default();
    let strict = reader(&memory, &stale, ());
    let check = |driver: &mut Driver,
                 predicate,
                 class,
                 part,
                 provenance,
                 resources,
                 query,
                 pointer: &[Prov]| {
        let plan = Plan {
            resources,
            ..Default::default()
        };
        let baseline = RecordedBindings::new(&plan).target(&strict, pointer, &[], 0, query);
        let on = driver.exercise(predicate, class, part, provenance, |watch| {
            let guest = reader(&memory, &stale, watch);
            RecordedBindings::new(&plan).target(&guest, pointer, &[], 0, query)
        });
        assert_eq!(
            on.and_then(|v| v.remaining(query)),
            baseline.and_then(|v| v.remaining(query))
        );
        on
    };

    for kind in [
        ResKind::Buffer,
        ResKind::Image,
        ResKind::Sampler,
        ResKind::Global,
        ResKind::ImageTable,
    ] {
        let eligible = matches!(kind, ResKind::Buffer | ResKind::ImageTable);
        let class = if eligible {
            "candidate-kind"
        } else {
            "other-kind"
        };
        assert_eq!(
            check(
                driver,
                "range.target.resource_kind",
                class,
                0,
                premise("the resource is being considered as a target declaration"),
                vec![buffer(kind, true, descriptor(BASE, 0, 16, 0))],
                BASE,
                &[]
            )
            .is_some(),
            eligible
        );
    }
    for count in 0..=9 {
        let class = if count == 4 {
            "four-words"
        } else {
            "other-count"
        };
        assert_eq!(
            check(
                driver,
                "range.target.word_count",
                class,
                0,
                varied(class, "four-dword V# or any other length"),
                vec![buffer(
                    ResKind::Buffer,
                    true,
                    descriptor(BASE, 0, 16, 0)
                        .into_iter()
                        .chain(std::iter::repeat(Prov::Const(0)))
                        .take(count)
                        .collect()
                )],
                BASE,
                &[]
            )
            .is_some(),
            count == 4
        );
    }
    for scalar in [false, true] {
        for swizzle in [0, 1 << 31] {
            for tid in [0, 1 << 23] {
                let linear = swizzle == 0 && tid == 0;
                let class = if linear { "linear" } else { "vector-layout" };
                assert_eq!(
                    check(
                        driver,
                        "range.target.linear",
                        class,
                        0,
                        varied(
                            class,
                            "Table 37 SWIZZLE_ENABLE and ADD_TID_ENABLE bit pairs"
                        ),
                        vec![buffer(
                            ResKind::Buffer,
                            scalar,
                            descriptor(BASE, swizzle, 16, tid)
                        )],
                        BASE,
                        &[]
                    )
                    .is_some(),
                    // (A scalar target ignores the layout bits, ISA 7.2.1.)
                    linear || scalar
                );
            }
        }
    }
    for (count, control, valid) in [
        (0, 0, false),
        (1, 0, true),
        (u32::MAX, 0, true),
        (1, 2 << 28, false),
    ] {
        let class = if valid {
            "positive-span"
        } else {
            "empty-or-unproved"
        };
        assert_eq!(
            check(
                driver,
                "range.target.nonempty",
                class,
                0,
                varied(class, "no contiguous span, zero bytes, or a positive span"),
                vec![buffer(
                    ResKind::Buffer,
                    false,
                    descriptor(BASE, 0, count, control)
                )],
                BASE,
                &[]
            )
            .is_some(),
            valid
        );
    }

    let declaration = |base, len| buffer(ResKind::Buffer, true, descriptor(base, 0, len, 0));
    for (base, keep) in [
        (BASE, true),
        (BASE + 15, true),
        (BASE + 16, false),
        (u64::MAX, false),
    ] {
        let class = if keep {
            "below-prefix-end"
        } else {
            "at-or-above-prefix-end"
        };
        assert_eq!(
            check(
                driver,
                "range.target.prefix",
                class,
                0,
                varied(
                    class,
                    "candidate starts at or below query, split at maximum prefix end"
                ),
                vec![declaration(BASE, 16)],
                base,
                &[]
            )
            .is_some(),
            keep
        );
    }
    for (query, intersects) in [(BASE + 11, true), (BASE + 12, false), (BASE + 15, false)] {
        let class = if intersects {
            "below-candidate-end"
        } else {
            "at-or-above-candidate-end"
        };
        let declarations = if intersects {
            vec![declaration(BASE + 8, 4)]
        } else {
            vec![declaration(BASE, 32), declaration(BASE + 8, 4)]
        };
        let selected = declarations.len() - 1;
        check(
            driver,
            "range.target.membership",
            class,
            selected,
            varied(
                class,
                "candidate below query and prefix covers query, split at candidate end",
            ),
            declarations,
            query,
            &[],
        );
    }
    let words: [Prov; 4] = descriptor(BASE, 0, 16, 0).try_into().unwrap();
    for (pointer, independent) in [
        (Vec::new(), true),
        (vec![Prov::PtrLo(Ptr::Buffer(Box::new(words), 0), 0)], false),
    ] {
        let class = if independent {
            "independent"
        } else {
            "own-source"
        };
        assert_eq!(
            check(
                driver,
                "range.target.independent",
                class,
                0,
                premise("the address has a candidate declaration covering it"),
                vec![declaration(BASE, 16)],
                BASE,
                &pointer
            )
            .is_some(),
            independent
        );
    }
    for (second, same) in [(16, true), (32, false)] {
        let class = if same {
            "same-identity"
        } else {
            "different-identity"
        };
        // With equal bases the two-element sorted slice visits slot 1, then slot 0.
        let declarations = if same {
            vec![declaration(BASE, 16), declaration(BASE, second)]
        } else {
            vec![declaration(BASE, 16), declaration(BASE + 4, second)]
        };
        let part = 0;
        assert_eq!(
            check(
                driver,
                "range.target.identity",
                class,
                part,
                premise("both independent declarations cover the query"),
                declarations,
                BASE + 4,
                &[]
            )
            .is_some(),
            same
        );
    }

    for (slot, prior, selected) in [
        (1, None, true),
        (1, Some(2), true),
        (1, Some(1), false),
        (2, Some(1), false),
    ] {
        let class = if selected {
            "first-or-earlier"
        } else {
            "later"
        };
        let actual = driver.exercise(
            "range.target.earliest_slot",
            class,
            slot,
            premise("the candidate has the same provenance and span as the prior declaration"),
            |watch| ranges::earliest_slot_with(slot, prior, watch),
        );
        assert_eq!(actual, ranges::earliest_slot_with(slot, prior, ()));
        assert_eq!(actual, selected);
    }

    for select in 0..4 {
        for count in [0, 1, u32::MAX] {
            let finite = count == 0 || matches!(select, 0 | 3);
            let class = if finite {
                "zero-or-bounded-mode"
            } else {
                "nonzero-unbounded-mode"
            };
            assert_eq!(
                check(
                    driver,
                    "descriptor.vsharp.oob_extent",
                    class,
                    0,
                    varied(
                        class,
                        "all Table 35 OOB_SELECT values by zero or nonzero record count"
                    ),
                    vec![buffer(
                        ResKind::Buffer,
                        false,
                        descriptor(BASE, 0, count, select << 28)
                    )],
                    BASE,
                    &[]
                )
                .is_some(),
                finite && count != 0
            );
        }
    }
}

fn samplers(driver: &mut Driver) {
    const CAPS: SamplerCaps = SamplerCaps {
        mirror_once: false,
        max_lod_bias: 2.0,
        max_anisotropy: 16.0,
        anisotropy: true,
        non_seamless: false,
    };
    let run = |driver: &mut Driver, predicate, class, part, words, caps, uses, domain| {
        let expected = sampler::decode_for(words, false, caps, uses);
        let actual = driver.exercise(predicate, class, part, varied(class, domain), |watch| {
            sampler::decode_for_with(words, false, caps, uses, watch)
        });
        assert_eq!(actual, expected);
    };
    let uses = SampleUses::default();
    for axis in 0..3 {
        for value in 0..8u32 {
            for offer in [false, true] {
                let accept = matches!(value, 0..=2 | 6) || (value == 3 && offer);
                run(
                    driver,
                    "descriptor.ssharp.clamp",
                    if accept {
                        "mapped-clamp"
                    } else {
                        "unavailable-clamp"
                    },
                    axis,
                    [value << (3 * axis), 0, 0, 0],
                    SamplerCaps {
                        mirror_once: offer,
                        ..CAPS
                    },
                    uses,
                    "Table 46 three-bit clamp code for each axis and Vulkan mirror-clamp feature",
                );
            }
        }
    }
    for field in 0..4 {
        run(
            driver,
            "descriptor.ssharp.border",
            if field == 3 {
                "table-border"
            } else {
                "fixed-border"
            },
            0,
            [0, 0, 0, field << 30],
            CAPS,
            uses,
            "Table 46 all border color types",
        );
        run(
            driver,
            "descriptor.ssharp.mip",
            if field == 3 {
                "reserved-mip"
            } else {
                "defined-mip"
            },
            0,
            [0, 0, field << 26, 0],
            CAPS,
            uses,
            "Table 46 all mip filter modes",
        );
    }
    for ratio in 0..8 {
        run(
            driver,
            "descriptor.ssharp.anisotropy",
            if ratio <= 4 {
                "defined-ratio"
            } else {
                "reserved-ratio"
            },
            0,
            [ratio << 9, 0, 0, 0],
            CAPS,
            uses,
            "Table 46 all anisotropy ratio encodings",
        );
    }
    for ratio in 0..=4 {
        for mag in 0..4 {
            for min in 0..4 {
                for enabled in [false, true] {
                    for limit in [1.0, 2.0, 4.0, 16.0] {
                        let hardware = enabled && ratio > 0 && min >= 2 && limit >= 2.0;
                        run(
                            driver,
                            "descriptor.ssharp.anisotropy_offer",
                            if hardware {
                                "anisotropy-enabled"
                            } else {
                                "plain-filter"
                            },
                            0,
                            [ratio << 9, 0, (mag << 20) | (min << 22), 0],
                            SamplerCaps {
                                anisotropy: enabled,
                                max_anisotropy: limit,
                                ..CAPS
                            },
                            uses,
                            "all defined ratios and min/mag filter encodings, with unavailable, clamped and sufficient offers",
                        );
                    }
                }
            }
        }
    }
    for (flag, accepted, caps, use_offer) in [
        (0, true, CAPS, uses),
        (1u32 << 15, false, CAPS, uses),
        (1 << 20, false, CAPS, uses),
        (
            1 << 20,
            true,
            CAPS,
            SampleUses {
                degamma_view: true,
                ..uses
            },
        ),
        (1 << 28, false, CAPS, uses),
        (
            1 << 28,
            true,
            SamplerCaps {
                non_seamless: true,
                ..CAPS
            },
            uses,
        ),
    ] {
        run(
            driver,
            "descriptor.ssharp.unmapped_bits",
            if accepted {
                "admitted-flag"
            } else {
                "unmapped-flag"
            },
            if flag == 0 {
                15
            } else {
                flag.trailing_zeros() as usize
            },
            [flag, 0, 0, 0],
            caps,
            use_offer,
            "Table 46 flag absent or set, with actual paired image and device offers",
        );
    }

    // FILTER_MODE (RDNA2 ISA Table 46: 0 blend, 1 min, 2 max; 3 not defined, taken as the blend): over point filters every value is one texel
    // and admitted; over a linear footprint 1 and 2 are a reduction no caller proved (unmapped), 0 and 3 are the blend (admitted).
    for reduction in 0..4u32 {
        for (filters, mip) in [(0u32, 0u32), ((1 << 22) | (1 << 20), 2)] {
            run(
                driver,
                "descriptor.ssharp.unmapped_bits",
                if filters == 0 || matches!(reduction, 0 | 3) {
                    "admitted-flag"
                } else {
                    "unmapped-flag"
                },
                29,
                [reduction << 29, 0, filters | (mip << 26), 0],
                CAPS,
                uses,
                "all filter reduction encodings over a one-texel and a linear footprint",
            );
        }
    }
    // (Word 3 bits 12 to 29 are read as inert census names now: no seal site, so nothing to exercise here.)
    for (accepted, use_offer) in [(false, uses), (true, SampleUses { no_srgb_views: true, ..uses })] {
        run(
            driver,
            "descriptor.ssharp.unmapped_bits",
            if accepted {
                "admitted-flag"
            } else {
                "unmapped-flag"
            },
            31,
            [1 << 31, 0, 0, 0],
            CAPS,
            use_offer,
            "Table 46 skip-degamma flag, with and without the proof of non-sRGB views",
        );
    }

    for modulation in 0..8u32 {
        for (secondary, paired) in [(0u32, false), (1, true), (1, false), (32, true), (63, true)] {
            let mut memory = Memory::new();
            let (book, provenance) =
                published(&mut memory, &[0, 0, 0, 0, 0, modulation << 20, 0, 0]);
            if !paired {
                memory.holes.insert(BASE + 20, "independent_save_hole");
            }
            let log = RefCell::default();
            let stale = RangeSet::default();
            let guest = GuestReader {
                unrun: Some(BookRef::Plain(&book)),
                log: Some(&log),
                ..reader(&memory, &stale, ())
            };
            let mut image = [0; 8];
            let valid = image
                .iter_mut()
                .enumerate()
                .try_for_each(|(i, word)| {
                    guest.word(BASE + 4 * i as u64).map(|value| *word = value)
                })
                .is_ok();
            let words = [0, 0, secondary << 14, 0];
            let uses = SampleUses {
                perf_mod: sampler::perf_mod_of_use(words, valid.then_some(&image)),
                ..uses
            };
            let class = if paired || secondary == 0 {
                "paired-or-unused"
            } else {
                "missing-pair"
            };
            let caps = SamplerCaps {
                max_lod_bias: 16.0,
                ..CAPS
            };
            let result = driver.exercise("descriptor.ssharp.pair", class, 0, provenance, |watch| {
                sampler::decode_for_with(words, false, caps, uses, watch)
            });
            assert_eq!(result, sampler::decode_for(words, false, caps, uses));
            // (A secondary bias with no known perf_mod is scaled by `DEFAULT_PERF_MOD` now, counted: the pair never refuses.)
            assert!(result.is_ok());
        }
    }
    for bias in [-8192i32, -513, -512, -1, 0, 1, 512, 513, 8191] {
        run(
            driver,
            "descriptor.ssharp.lod_bias",
            if bias.abs() <= 512 {
                "within-device-bias"
            } else {
                "exceeds-device-bias"
            },
            0,
            [0, 0, bias as u32 & 0x3fff, 0],
            CAPS,
            uses,
            "signed primary bias and inclusive device symmetric bounds",
        );
    }
    for mip in 0..3 {
        for (min, max) in [(0, 0), (1, 0), (0, 1), (4095, 4095), (4095, 4094)] {
            run(
                driver,
                "descriptor.ssharp.lod_range",
                if mip == 0 || min <= max {
                    "ordered-or-unused-lod"
                } else {
                    "reversed-mip-lod"
                },
                0,
                [0, min | (max << 12), mip << 26, 0],
                CAPS,
                uses,
                "Table 46 endpoint ordering across all defined mip selectors",
            );
        }
    }
}

const ADDRESS_PREMISES: &str =
    "A decoded unsigned 48-bit base and two unsigned 32-bit load fields.";
const ADDRESS_CLASSES: &[(&str, &str)] = &[("native", "bounded-known-address")];

fn sgpr_address_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    classes == ADDRESS_CLASSES
        && premises == ADDRESS_PREMISES
        && (ranges::GUEST_END - 1)
            .checked_add(u64::from(u32::MAX))
            .and_then(|start| start.checked_add(4 * u64::from(u32::MAX)))
            .is_some()
}

pub(crate) fn domains() -> Vec<DomainProof<'static>> {
    let entry = entries()
        .iter()
        .find(|entry| entry.binding.predicate == "binding.sgpr.address")
        .unwrap();
    vec![DomainProof {
        row: entry.row,
        direction: Direction::PassesForAll,
        predicate: entry.binding.predicate,
        branch: entry.binding.branch,
        source: entry.source,
        premises: ADDRESS_PREMISES,
        classes: ADDRESS_CLASSES,
        exclusion: "The largest legal sum is 2^48 - 1 + 5 * (2^32 - 1), strictly below 2^64.",
        test: "wifrange_fixrangeb_sgpr_address_domain",
        executable: sgpr_address_domain,
        earlier_stop: None,
        stop_inputs: &[],
    }]
}

#[test]
fn wifrange_fixrangeb_sgpr_address_domain() {
    assert!(sgpr_address_domain(ADDRESS_CLASSES, ADDRESS_PREMISES));
    assert!(!sgpr_address_domain(&[], ADDRESS_PREMISES));
    assert!(!sgpr_address_domain(
        ADDRESS_CLASSES,
        "Any unsigned 64-bit base."
    ));
}

pub(crate) fn collect() -> (WitnessBatch, Vec<Input>) {
    let mut driver = Driver::default();
    targets(&mut driver);
    samplers(&mut driver);
    stages(&mut driver);
    guest_words(&mut driver);
    (driver.batch.into_inner(), driver.expected)
}

const ROWS: &[(&str, &str)] = &[
    ("", "descriptor.vsharp.oob_extent"),
    ("", "descriptor.ssharp.anisotropy"),
    ("", "descriptor.ssharp.border"),
    ("", "descriptor.ssharp.clamp"),
    ("", "descriptor.ssharp.lod_bias"),
    ("", "descriptor.ssharp.lod_range"),
    ("", "descriptor.ssharp.mip"),
    ("", "descriptor.ssharp.pair"),
    ("", "descriptor.ssharp.unmapped_bits"),
    ("", "descriptor.ssharp.anisotropy_offer"),
    ("", "guest.vsharp.no_substitution"),
    ("guest.rs::GuestReader::binding_vsharp", "guest.vsharp.word"),
    ("", "guest.provenance.address"),
    ("guest.rs::GuestReader::chain_ptr", "guest.pointer.device"),
    ("", "guest.pointer.pair_form"),
    (
        "guest.rs::GuestReader::pointer_in_binding",
        "guest.pointer.device",
    ),
    ("", "guest.provenance.word"),
    ("guest.rs::GuestReader::ptr", "guest.pointer.high_word"),
    ("", "guest.pointer.low_word"),
    ("guest.rs::GuestReader::ptr_addr", "guest.pointer.high_word"),
    ("guest.rs::GuestReader::scalar_binding", "guest.vsharp.word"),
    ("", "guest.word.writer"),
    ("", "guest.word.value"),
    ("guest.rs::GuestReader::word_src", "guest.word.device"),
    ("", "guest.word.arena_read"),
    ("", "guest.word.contents_proved"),
    ("guest.rs::GuestReader::word_via", "guest.word.device"),
    ("", "guest.word.forward_depth"),
    ("", "guest.word.forward_source"),
    ("", "guest.word.save_contents"),
    ("", "guest.word.save_version"),
    ("", "range.target.decoded"),
    ("", "range.target.linear"),
    ("", "range.target.nonempty"),
    ("", "range.target.resource_kind"),
    ("", "range.target.word_count"),
    ("", "range.target.earliest_slot"),
    ("", "range.target.identity"),
    ("", "range.target.independent"),
    ("", "range.target.membership"),
    ("", "range.target.prefix"),
    ("", "binding.sgpr.address"),
    ("", "binding.sgpr.device_contents"),
    ("", "binding.sgpr.device_placement"),
    ("", "binding.sgpr.source"),
    ("", "binding.sgpr.word"),
];

#[test]
fn wifrange_fixrangeb_native_decisions() {
    let (batch, expected) = collect();
    let owned = |key: rdna::seal::RowKey<'_>| {
        ROWS.iter()
            .any(|&(owner, check)| key.check == check && (owner.is_empty() || owner == key.owner))
    };
    let obligations: Vec<_> = rdna::seal::registry::parse("wifrange", CROSSWALK)
        .unwrap()
        .into_iter()
        .filter(|entry| owned(entry.row))
        .collect();
    let rows: Vec<_> = seal_audit::catalogues::parse("wifrange", CATALOGUE)
        .unwrap()
        .into_iter()
        .filter(|row| owned(row.key))
        .collect();
    assert_eq!(rows.len(), ROWS.len());
    let audit = seal_audit::verify(
        rows,
        &obligations,
        [&batch],
        AuditMode::Unit {
            expected: &expected,
        },
        &Proofs {
            domains: &domains(),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
}

// Use the same page-version and tainted-writer book as an ordered replay.
// The fixture writer owns these bytes before the native guest read starts.
fn published(memory: &mut Memory, bytes: &[u32]) -> (Unrun, Provenance) {
    let range = GuestRange {
        base: BASE,
        len: (bytes.len() * 4) as u64,
    };
    let pages = PageVersions::default();
    let mut writer = Unrun {
        cmd: 4,
        run_all: true,
        ..Default::default()
    };
    writer.taint.note("fixture_writer_input_tainted", BASE, &[]);
    memory.put(BASE, bytes);
    pages.changed(BASE, BASE + range.len);
    assert!(writer.taint.finish(writer.cmd));
    writer.note(range);
    let version = pages.stamp();
    assert!(pages.unchanged(&[(BASE, range.len)], version));
    let provenance = Provenance::Tainted(WriterInput {
        writer: Occurrence {
            command: writer.writer(range).unwrap(),
            version,
            generation: 1,
        },
        bytes: BASE..BASE + range.len,
        fence_epoch: 0,
        run: Run::Fixture,
    });
    (writer, provenance)
}

fn guest_words(driver: &mut Driver) {
    let mut memory = Memory::new();
    let mut stale = RangeSet::default();
    let (book, provenance) = published(&mut memory, &[0x9000, 0, 32, 0]);
    stale.add(BASE + 16, BASE + 20);
    let log = RefCell::default();
    let lax = RefCell::new(Vec::<(u64, &'static str)>::new());

    for count in 0..=4 {
        let words = vec![Prov::Const(0); count];
        let result = driver.exercise(
            "guest.pointer.pair_form",
            if count == 2 {
                "two-words"
            } else {
                "other-size"
            },
            0,
            premise("the command requires an address from this resource's provenance"),
            |watch| reader(&memory, &stale, watch).pair_addr(&words, &[], 0),
        );
        assert_eq!(result.is_ok(), count == 2);
        assert_eq!(
            result.is_ok(),
            reader(&memory, &stale, ())
                .pair_addr(&words, &[], 0)
                .is_ok()
        );
    }
    for use_writer in [false, true] {
        let class = if use_writer {
            "overlapping-writer"
        } else {
            "no-overlapping-writer"
        };
        let result = driver.exercise(
            "guest.word.writer",
            class,
            0,
            premise("the read is not deferred to the draw writer check"),
            |watch| {
                let guest = GuestReader {
                    unrun: use_writer.then_some(BookRef::Plain(&book)),
                    ..reader(&memory, &stale, watch)
                };
                guest.word(BASE).map_err(|why| why.verdict)
            },
        );
        assert_eq!(result.is_err(), use_writer);
    }
    for depth in 0..=5 {
        let mut memory = Memory::new();
        memory.put(BASE, &[0x1234]);
        for i in 1..=depth {
            memory.forwarded.insert(BASE + 4 * i, BASE + 4 * (i - 1));
        }
        let address = BASE + 4 * depth;
        if depth > 0 {
            let class = if depth >= 5 {
                "at-depth-limit"
            } else {
                "below-depth-limit"
            };
            let result = driver.exercise(
                "guest.word.forward_depth",
                class,
                if depth >= 5 { 4 } else { 0 },
                premise("the device owns the word and its legal copy edges are available"),
                |watch| reader(&memory, &stale, watch).word(address),
            );
            assert_eq!(result.is_ok(), depth < 5);
        }
    }

    for hole in [
        None,
        Some("cpu_rewrote_between_reads"),
        Some("fixture_unproved"),
    ] {
        for submission in [None, Some(4), Some(5)] {
            let mut memory = Memory::new();
            let (book, provenance) = published(&mut memory, &[0x9000, 0]);
            if let Some(hole) = hole {
                memory.holes.insert(BASE, hole);
            }
            let proved = hole == Some("cpu_rewrote_between_reads") && submission == Some(5);
            let actual = driver.exercise(
                "guest.word.save_contents",
                if hole.is_some() {
                    "save-hole"
                } else {
                    "no-save-hole"
                },
                0,
                premise("ordered writers leave the saved dword unchanged at this command"),
                |watch| {
                    GuestReader {
                        sub: submission,
                        ..reader(&memory, &stale, watch)
                    }
                    .word(BASE)
                },
            );
            assert_eq!(actual.is_ok(), hole.is_none() || proved);
            if hole.is_some() {
                let actual = driver.exercise(
                    "guest.word.contents_proved",
                    if proved {
                        "version-proves-contents"
                    } else {
                        "contents-unproved"
                    },
                    0,
                    premise("the supplied version and saved hole have no intervening writer"),
                    |watch| {
                        GuestReader {
                            sub: submission,
                            ..reader(&memory, &stale, watch)
                        }
                        .word(BASE)
                    },
                );
                assert_eq!(actual.is_ok(), proved);
                let actual = driver.exercise(
                    "guest.word.save_version",
                    if proved {
                        "matching-version"
                    } else {
                        "missing-version"
                    },
                    0,
                    provenance,
                    |watch| {
                        GuestReader {
                            unrun: Some(BookRef::Plain(&book)),
                            log: Some(&log),
                            sub: submission,
                            ..reader(&memory, &stale, watch)
                        }
                        .word(BASE)
                    },
                );
                assert_eq!(actual.is_ok(), proved);
            }
        }
    }

    for (address, reject) in [(BASE, false), (BASE + 16, true)] {
        let mut memory = Memory::new();
        let (book, provenance) = published(&mut memory, &[0x9000, 0, 32, 0, 17]);
        let class = if reject { "device-owned" } else { "host-owned" };
        for check in ["guest.word.device", "guest.word.device_source"] {
            driver.exercise(check, class, 0, provenance.clone(), |watch| {
                let guest = GuestReader {
                    unrun: Some(BookRef::Plain(&book)),
                    log: Some(&log),
                    ..reader(&memory, &stale, watch)
                };
                if check.ends_with("device_source") {
                    assert!(guest.word_src(address).is_ok());
                } else {
                    assert_eq!(guest.word(address).is_err(), reject);
                }
            });
        }
        let result = driver.exercise(
            "guest.word.value",
            if reject { "read-refused" } else { "word" },
            0,
            provenance,
            |watch| {
                GuestReader {
                    unrun: Some(BookRef::Plain(&book)),
                    log: Some(&log),
                    ..reader(&memory, &stale, watch)
                }
                .word(address)
            },
        );
        assert_eq!(result.is_err(), reject);
    }

    let raw = Ptr::Mem(Box::new(Ptr::Pc(BASE)), 0);
    let desc = [
        Prov::Mem(Ptr::Pc(BASE), 0),
        Prov::Mem(Ptr::Pc(BASE), 4),
        Prov::Mem(Ptr::Pc(BASE), 8),
        Prov::Mem(Ptr::Pc(BASE), 12),
    ];
    let good = |driver: &mut Driver, predicate, class, part| {
        driver.exercise(predicate, class, part, provenance.clone(), |watch| {
            let guest = GuestReader {
                unrun: Some(BookRef::Plain(&book)),
                log: Some(&log),
                ..reader(&memory, &stale, watch)
            };
            match predicate {
                "guest.word.arena_read" => {
                    assert_eq!(guest.word(BASE).unwrap(), 0x9000);
                }
                "guest.pointer.low_word" | "guest.pointer.raw_high_word" => {
                    assert_eq!(guest.ptr(&raw, &[], 0).unwrap(), 0x9000);
                }
                "guest.pointer.address_high_word" => {
                    assert_eq!(guest.ptr_addr(&raw, &[], 0).unwrap(), 0x9000);
                }
                "guest.provenance.word" => {
                    assert_eq!(guest.prov(&desc[0], &[], 0).unwrap(), 0x9000);
                }
                "guest.provenance.address" => {
                    assert!(guest.chain_prov(&desc[0], &[], 0).is_ok());
                }
                "guest.vsharp.binding_word" => {
                    assert!(guest.binding_vsharp(&desc, &[], 0).is_ok());
                }
                "guest.vsharp.scalar_word" => {
                    assert!(guest.scalar_binding(&desc, &[], 0).is_ok());
                }
                _ => unreachable!(),
            }
        })
    };
    good(driver, "guest.word.arena_read", "arena-read", 0);
    good(driver, "guest.pointer.low_word", "word", 0);
    good(driver, "guest.pointer.raw_high_word", "word", 1);
    good(driver, "guest.pointer.address_high_word", "word", 1);
    good(driver, "guest.provenance.word", "word", 0);
    good(driver, "guest.provenance.address", "resolved-address", 0);
    for part in 0..4 {
        good(driver, "guest.vsharp.binding_word", "word", part);
        good(driver, "guest.vsharp.scalar_word", "word", part);
    }

    for position in [0, 1, 2, 3] {
        let mut memory = Memory::new();
        let (book, provenance) = published(&mut memory, &[0x9000, 0, 32, 0]);
        memory
            .holes
            .insert(BASE + 4 * position as u64, "independent_save_hole");
        for predicate in ["guest.vsharp.binding_word", "guest.vsharp.scalar_word"] {
            driver.exercise(
                predicate,
                "read-refused",
                position,
                provenance.clone(),
                |watch| {
                    let guest = GuestReader {
                        unrun: Some(BookRef::Plain(&book)),
                        log: Some(&log),
                        ..reader(&memory, &stale, watch)
                    };
                    if predicate.ends_with("scalar_word") {
                        assert!(guest.scalar_binding(&desc, &[], 0).is_err());
                    } else {
                        assert!(guest.binding_vsharp(&desc, &[], 0).is_err());
                    }
                },
            );
        }
        if position <= 1 {
            let predicates = if position == 0 {
                &["guest.pointer.low_word"][..]
            } else {
                &[
                    "guest.pointer.raw_high_word",
                    "guest.pointer.address_high_word",
                ][..]
            };
            for &predicate in predicates {
                driver.exercise(
                    predicate,
                    "unavailable-word",
                    position,
                    provenance.clone(),
                    |watch| {
                        let guest = GuestReader {
                            unrun: Some(BookRef::Plain(&book)),
                            log: Some(&log),
                            ..reader(&memory, &stale, watch)
                        };
                        let result = if predicate.ends_with("address_high_word") {
                            guest.ptr_addr(&raw, &[], 0)
                        } else {
                            guest.ptr(&raw, &[], 0)
                        };
                        assert!(result.is_err());
                    },
                );
            }
        }
        if position == 0 {
            for (predicate, class) in [
                ("guest.provenance.word", "unavailable-provenance"),
                ("guest.provenance.address", "unavailable-address"),
            ] {
                driver.exercise(predicate, class, 0, provenance.clone(), |watch| {
                    let guest = GuestReader {
                        unrun: Some(BookRef::Plain(&book)),
                        log: Some(&log),
                        ..reader(&memory, &stale, watch)
                    };
                    if predicate.ends_with(".word") {
                        assert!(guest.prov(&desc[0], &[], 0).is_err());
                    } else {
                        assert!(guest.chain_prov(&desc[0], &[], 0).is_err());
                    }
                });
            }
        }
    }

    for use_writer in [false, true] {
        driver.exercise(
            "guest.vsharp.no_substitution",
            if use_writer {
                "substituted-descriptor"
            } else {
                "exact-descriptor"
            },
            0,
            premise("the four source reads can complete before checking substitution"),
            |watch| {
                lax.borrow_mut().clear();
                let guest = GuestReader {
                    unrun: use_writer.then_some(BookRef::Plain(&book)),
                    lax: Some(&lax),
                    ..reader(&memory, &stale, watch)
                };
                assert_eq!(guest.binding_vsharp(&desc, &[], 0).is_err(), use_writer);
            },
        );
    }

    for device in [false, true] {
        let mut stale = RangeSet::default();
        if device {
            stale.add(BASE, BASE + 8);
        }
        for predicate in ["guest.pointer.device_chain", "guest.pointer.device_slot"] {
            driver.exercise(
                predicate,
                if device { "device-owned" } else { "host-owned" },
                0,
                provenance.clone(),
                |watch| {
                    let guest = GuestReader {
                        unrun: Some(BookRef::Plain(&book)),
                        log: Some(&log),
                        ..reader(&memory, &stale, watch)
                    };
                    let address = if predicate.ends_with("slot") {
                        guest.pointer_in_binding(GuestRange { base: BASE, len: 8 }, 0)
                    } else {
                        guest.chain_ptr(&raw, &[], 0)
                    }
                    .unwrap();
                    assert_eq!(matches!(address, Addr::Gpu(_)), device);
                },
            );
        }
    }

    // The writer recorded a real version. A missing host mapping for that
    // version must fail the actual Arena read, even without a save-hole label.
    let mut unavailable = Memory::new();
    let (writer, input) = published(&mut unavailable, &[0x9000]);
    assert_eq!(unavailable.words.remove(&BASE), Some(0x9000));
    driver.exercise(
        "guest.word.arena_read",
        "arena-read-refused",
        0,
        input,
        |watch| {
            let guest = GuestReader {
                unrun: Some(BookRef::Plain(&writer)),
                log: Some(&log),
                ..reader(&unavailable, &stale, watch)
            };
            assert!(guest.word(BASE).is_err());
        },
    );

    for complete in [true, false] {
        let mut memory = Memory::new();
        let (book, provenance) = published(&mut memory, &[0x9000, 0, 32, 0]);
        if !complete {
            memory.holes.insert(BASE, "independent_save_hole");
        }
        let plan = Plan {
            resources: vec![buffer(ResKind::Buffer, true, desc.to_vec())],
            ..Default::default()
        };
        let recognized = driver.exercise(
            "range.target.decoded",
            if complete {
                "proven-descriptor"
            } else {
                "unproved-descriptor"
            },
            0,
            provenance,
            |watch| {
                let guest = GuestReader {
                    unrun: Some(BookRef::Plain(&book)),
                    log: Some(&log),
                    ..reader(&memory, &stale, watch)
                };
                RecordedBindings::new(&plan)
                    .target(&guest, &[], &[], 0, 0x9000)
                    .is_some()
            },
        );
        assert_eq!(recognized, complete);
    }
    for forwarded in [true, false] {
        let mut memory = Memory::new();
        let (book, provenance) = published(&mut memory, &[0x9000, 0]);
        if forwarded {
            memory.forwarded.insert(BASE, BASE + 4);
        }
        let mut stale = RangeSet::default();
        stale.add(BASE, BASE + 4);
        driver.exercise(
            "guest.word.forward_source",
            if forwarded {
                "forwarded-source"
            } else {
                "no-forward-edge"
            },
            0,
            provenance,
            |watch| {
                let guest = GuestReader {
                    unrun: Some(BookRef::Plain(&book)),
                    log: Some(&log),
                    ..reader(&memory, &stale, watch)
                };
                assert_eq!(guest.word(BASE).is_ok(), forwarded);
            },
        );
    }
}

fn stages(driver: &mut Driver) {
    use crate::gpu::native_frame::images::NoDiag;
    let plan = |ptr, offset, dwords| Plan {
        loads: vec![ScalarLoad {
            ptr,
            offset,
            dwords,
        }],
        ..Default::default()
    };
    let mut memory = Memory::new();
    let stale = RangeSet::default();
    memory.put(BASE, &[7, 9]);
    let log = RefCell::default();

    for (user, known) in [(&[BASE as u32, 0][..], true), (&[BASE as u32][..], false)] {
        let load = plan(Ptr::User(0), 0, 1);
        let actual = driver.exercise(
            "binding.sgpr.source",
            if known {
                "address-or-resolver"
            } else {
                "unresolved-source"
            },
            0,
            premise("the program requests this scalar load"),
            |watch| {
                NativeStages::<NoDiag>::sgpr_block(
                    &reader(&memory, &stale, watch),
                    &load,
                    user,
                    0,
                    None,
                )
            },
        );
        assert_eq!(actual.is_ok(), known);
        assert_eq!(
            actual.is_ok(),
            NativeStages::<NoDiag>::sgpr_block(&reader(&memory, &stale, ()), &load, user, 0, None)
                .is_ok()
        );
    }

    for base in [0, 1, 1 << 47, ranges::GUEST_END - 1] {
        for offset in [0, 1, u32::MAX] {
            let load = plan(Ptr::User(0), offset, 0);
            let user = [base as u32, (base >> 32) as u32];
            let actual = driver.exercise(
                "binding.sgpr.address",
                "bounded-known-address",
                0,
                varied("bounded-known-address", ADDRESS_PREMISES),
                |watch| {
                    NativeStages::<NoDiag>::sgpr_block(
                        &reader(&memory, &stale, watch),
                        &load,
                        &user,
                        0,
                        None,
                    )
                },
            );
            assert!(actual.is_ok());
        }
    }

    for fail in [false, true] {
        let mut memory = Memory::new();
        let (book, provenance) = published(&mut memory, &[7, 9]);
        if fail {
            memory.holes.insert(BASE + 4, "independent_save_hole");
        }
        let load = plan(Ptr::Pc(BASE), 0, 2);
        let actual = driver.exercise(
            "binding.sgpr.word",
            if fail { "read-refused" } else { "cpu-word" },
            1,
            provenance,
            |watch| {
                let guest = GuestReader {
                    unrun: Some(BookRef::Plain(&book)),
                    log: Some(&log),
                    ..reader(&memory, &stale, watch)
                };
                NativeStages::<NoDiag>::sgpr_block(&guest, &load, &[], 0, None)
            },
        );
        assert_eq!(actual.is_err(), fail);
    }

    let mut stale = RangeSet::default();
    stale.add(BASE, BASE + 4);
    for fail in [false, true] {
        let load = plan(Ptr::Pc(BASE), 0, 1);
        let mut memory = Memory::new();
        memory.resident = !fail;
        let actual = driver.exercise(
            "binding.sgpr.device_placement",
            if fail { "placement-refused" } else { "placed" },
            0,
            premise("the load selects an ordered device copy"),
            |watch| {
                NativeStages::<NoDiag>::sgpr_block(
                    &reader(&memory, &stale, watch),
                    &load,
                    &[],
                    0,
                    None,
                )
            },
        );
        assert_eq!(actual.is_err(), fail);
        memory.resident = true;
        if fail {
            memory.holes.insert(BASE, "independent_save_hole");
        }
        let actual = driver.exercise(
            "binding.sgpr.device_contents",
            if fail { "inside-hole" } else { "outside-hole" },
            0,
            premise("the device copy has a valid arena placement"),
            |watch| {
                NativeStages::<NoDiag>::sgpr_block(
                    &reader(&memory, &stale, watch),
                    &load,
                    &[],
                    0,
                    None,
                )
            },
        );
        assert_eq!(actual.is_err(), fail);
    }
}

#[test]
fn wifrange_fixrangeb_observed_draw_extent() {
    use super::Capture;
    use crate::gpu::desc::Vsharp;
    use crate::gpu::native_frame::{compute::At, issue::allwhy::what_if::Scope};

    let at = At { queue: 1, submit: 0, packet: 0, seq: 7 };
    let mut scope = Scope::default();
    let replay_id = 1;
    scope.range_seal_capture = Some((replay_id, 2));
    let mut draw = scope.range_call_scope();
    let bounded = Vsharp::decode(&[BASE as u32, 0, 32, 0]);
    let unbounded = Vsharp::decode(&[BASE as u32, 0, 32, 2 << 28]);
    for (exact, from_draw) in [(false, true), (true, false), (true, true)] {
        let capture = if from_draw {
            Capture::native(at, &mut draw, 8)
        } else {
            Capture::new(at, &mut draw, 8)
        };
        (&capture).stage("vertex");
        (&capture).resource(3);
        (&capture).under_exact_vsharp(exact, || {
            assert_eq!(ranges::linear_bytes_with(&bounded, || None, &capture), Some(32));
            assert_eq!(
                ranges::linear_bytes_with(&unbounded, || Some((64, 0)), &capture),
                Some(64),
            );
        });
    }
    scope.append_range_checks(at, draw);
    let events: Vec<_> = scope.range_call_batches.iter().flat_map(|batch| batch.events())
        .filter(|(witness, _, _)| witness.predicate() == "descriptor.vsharp.oob_extent").collect();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].0.branch(), "descriptor.vsharp.oob_extent.bounded");
    assert_eq!(events[1].0.branch(), "descriptor.vsharp.oob_extent.unbounded");
    for (_, _, input) in events {
        assert_eq!(input.run, Run::Replay { capture: replay_id });
        assert_eq!(input.occurrence.command, at.cmd());
        assert!(matches!(input.provenance, Provenance::CommandOperand { resource: Some(3), operand: Some(0), .. }));
    }
}
