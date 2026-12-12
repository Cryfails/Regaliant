//! Command-time observations of guest ranges and resource descriptors.

use super::{At, Blocker, GuestRange, NativePredicate, Outcome, Rule, Scope, Unrun};
use crate::gpu::native_frame::{issue::seam::BookRef, ranges::NativeRangeVisit};
use std::cell::{Cell, RefCell};

pub(in crate::gpu::native_frame) mod selection;
pub(in crate::gpu::native_frame) mod table_probe;

#[cfg(test)]
pub(in crate::gpu::native_frame) mod witnesses;
#[cfg(test)]
#[path = "wifrange/witness_ranges.rs"]
mod witness_ranges;
#[cfg(test)]
pub(crate) mod seal_fixtures;
#[cfg(test)]
pub(crate) mod fixrangeb;
#[cfg(test)]
pub(crate) mod fixrangea_fixtures;

const VSHARP: &str = "AMD RDNA2 ISA §7.2.1, §8.1.5 and Table 37";
const TSHARP: &str = "AMD RDNA2 ISA §8.2.6 Tables 45 and 47; Mesa gfx10-rsrc";
const SRGB_PAIR: &str = "AMD RDNA2 ISA Tables 45-47; Vulkan Format Compatibility Classes and VkImageCreateInfo-pNext-06722";
const SSHARP: &str = "AMD RDNA2 ISA §8.2 Table 46";
const SAMPLER_OFFER: &str = "AMD RDNA2 ISA Table 46; Vulkan VkSamplerCreateInfo and VkPhysicalDeviceLimits";
const PLAN: &str = "Command-local shader analysis (rdna::analysis::Plan); allwhy6-plan, Implicit skips and coverage closure";
const MEMORY: &str = "Command/submission-local Arena, saved page versions and ordered writer book; allwhy6-plan, P/T/V";
const POINTER: &str = "AMD RDNA2 ISA §7.2.1 and Table 37; amdgpu 48-bit VA; rdna::kernels::pointer_decode";
const STORAGE: &str = "VUID-VkDescriptorBufferInfo-offset-00340/range-00341/00342; VUID-VkWriteDescriptorSet-descriptorType-00333";
const TABLE: &str = "AMD RDNA2 ISA Table 45; 32-byte T#; table grid derived from command shader; Vulkan descriptor offer";
const INDEXING: &str = "Vulkan PhysicalDeviceVulkan12Features and PhysicalDeviceVulkan12Properties; Descriptor Indexing";
const TABLE_SELECT: &str = "rdna::translate::mem::table_entry; Vulkan Descriptor Set Binding and robustness2 nullDescriptor";
const TEXEL: &str = "Vulkan Buffer Views; VUID-VkBufferViewCreateInfo-format-08779, range-00928, range-00930; AMD RDNA2 ISA Table 37";

macro_rules! rules {
    ($($name:ident => ($id:literal, $why:literal, $source:ident)),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
        pub(crate) enum RangeRule { $($name),+ }
        impl RangeRule {
            pub(super) const ALL: &'static [Self] = &[$(Self::$name),+];
            pub(super) fn metadata(self) -> (&'static str, &'static str, &'static str) {
                match self { $(Self::$name => ($id, $why, $source)),+ }
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::{
        compute::refusal,
        guest::{GuestReader, pointer_form, pointer_upper_outcome},
        issue::{arena::RangeSet, seam::{Arena, BufRef, hole}},
        ranges,
    };

    fn at() -> At { At { queue: 1, submit: 3, packet: 0x8000, seq: 2 } }

    fn observed(scope: &Scope, rule: RangeRule) -> Outcome {
        scope.checks[&at()].iter().find(|check| check.rule == Rule::Range(rule)).unwrap().outcome
    }

    #[test]
    fn wifrange_catalogue_names_every_registered_check_with_a_source() {
        let catalogue = include_str!("../catalogue/wifrange.tsv");
        let entries: std::collections::BTreeSet<_> = catalogue.lines().skip(1).map(|row| {
            let fields = row.split('\t').collect::<Vec<_>>();
            assert_eq!(fields.len(), 5, "{row}");
            assert!(fields.iter().all(|field| !field.is_empty()), "{row}");
            fields[1]
        }).collect();
        for rule in RangeRule::ALL {
            let (id, _, source) = rule.metadata();
            assert!(entries.contains(id), "missing {id}");
            assert!(!source.is_empty());
        }
        let implemented = RangeRule::ALL.iter().map(|rule| rule.metadata().0).chain([Rule::TextureSelect.metadata().0]).collect();
        assert_eq!(entries, implemented);
    }

    struct Word { missing_proof: bool, reads: Cell<u32> }

    impl Arena for Word {
        fn locate(&self, _: GuestRange) -> Result<BufRef, &'static str> { Err(hole::ARENA_GAP) }
        fn read(&self, _: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
            self.reads.set(self.reads.get() + 1);
            out.copy_from_slice(&0x1234_5678u32.to_le_bytes());
            Ok(())
        }
        fn save_hole(&self, _: GuestRange) -> Option<&str> {
            self.missing_proof.then_some("fixture_contents_missing")
        }
    }

    #[test]
    fn wifrange_proof_only_pass_and_fail_match_the_same_read_with_writer_proof() {
        let stale = RangeSet::default();
        let range = GuestRange { base: 0x8000, len: 4 };
        let writer = At { queue: 2, seq: 1, ..at() };
        let mut unrun = Unrun { cmd: writer.cmd(), ..Default::default() };
        unrun.note(range);
        for missing_proof in [false, true] {
            let arena = Word { missing_proof, reads: Cell::new(0) };
            let mut scope = Scope::default();
            {
                let capture = Capture::new(at(), &mut scope, 9);
                let guest = GuestReader::<true, _> {
                    arena: &arena, stale: &stale, unrun: Some(BookRef::Plain(&unrun)),
                    blanket: true, log: None, sub: Some(3), lax: None, watch: &capture,
                };
                assert_eq!(guest.word(range.base).unwrap_err().verdict, refusal::UNRUN_WRITER_READ);
                assert_eq!(arena.reads.get(), 0);
            }
            let canonical = GuestReader::<false> {
                arena: &arena, stale: &stale, unrun: None, blanket: true, log: None, sub: Some(3), lax: None, watch: (),
            }.word(range.base);
            assert_eq!(observed(&scope, RangeRule::GuestContents), Outcome::Assumed {
                pass: canonical.is_ok(), proof: "skipped_writers_leave_this_dword_unchanged",
            });
            let check = scope.checks[&at()].iter().find(|check| check.rule == Rule::Range(RangeRule::GuestContents)).unwrap();
            assert_eq!(check.blockers.len(), 1);
            assert_eq!((check.blockers[0].writer, check.blockers[0].base, check.blockers[0].len, check.blockers[0].epoch),
                (Some(writer.cmd()), range.base, 4, 9));
            if missing_proof {
                assert_eq!(canonical.unwrap_err().verdict, refusal::DESC_NOT_PROVEN);
            } else {
                assert_eq!(canonical.unwrap(), 0x1234_5678);
            }
        }
    }

    #[test]
    fn wifrange_pointer_windows_include_the_disjoint_high_interval_and_an_interior_failure() {
        let Outcome::U32EdgeWindows { low_end, high_start } = pointer_upper_outcome(None) else { panic!("missing exact partition") };
        assert_eq!((low_end, high_start), (0xffff, 0xffff8000));
        for upper in 0..=0xffff {
            for lower in [0, 1, 0x5555, 0x7fff, 0x8000, 0xaaaa, 0xffff] {
                let high = (upper << 16) | lower;
                for low in [0, u32::MAX] {
                    let valid = pointer_form((u64::from(high) << 32) | u64::from(low)).is_ok();
                    assert_eq!(valid, high <= low_end || high >= high_start, "{high:#x}");
                    assert_eq!(pointer_upper_outcome(Some(high)), Outcome::Exact(valid));
                }
            }
        }
    }

    #[test]
    fn wifrange_length_and_storage_checks_match_native_at_edges_and_short_circuit() {
        use ranges::GUEST_END;
        let mut scope = Scope::default();
        ranges::observe_guest_range(Some(GUEST_END - 47), None, &Capture::new(at(), &mut scope, 0));
        let Outcome::UnsignedWindow { lo, hi, max } = observed(&scope, RangeRule::GuestLength) else { panic!("loss of length has a closed domain") };
        assert_eq!((lo, hi, max), (0, 47, u64::MAX));
        for len in [0, 1, 46, 47, 48, u64::MAX] {
            assert_eq!(ranges::guest_range(GUEST_END - 47, len).is_ok(), len <= hi);
        }
        for len in [0, 1, 15, 16, 17, u64::MAX] {
            let mut scope = Scope::default();
            let watched = ranges::storage_window_with(17, len, 16, 16, &Capture::new(at(), &mut scope, 0));
            assert_eq!(watched, ranges::storage_window(17, len, 16, 16));
            assert_eq!(watched.is_ok(), len <= 15);
            let end = scope.checks[&at()].iter().find(|check| check.rule == Rule::Range(RangeRule::StorageEnd));
            assert_eq!(end.map(|check| check.outcome), (len <= 15).then_some(Outcome::Exact(true)));
        }
    }

    #[test]
    fn wifrange_table_offer_matches_the_real_gate_on_either_side_of_each_offer() {
        use crate::gpu::native_frame::bindless::{TableFacts, record_table_gate, table_gate_of};
        for nonuniform_sampled in [false, true] {
            for update_after_bind_sampled in [false, true] {
                let offer = TableFacts { nonuniform_sampled, update_after_bind_sampled, max_sampled: 33, max_samplers: 61 };
                for images in [32, 33, 34] {
                    for samplers in [60, 61, 62] {
                        let mut scope = Scope::default();
                        let result = record_table_gate(images, samplers, Some(offer), &Capture::new(at(), &mut scope, 0));
                        assert_eq!(result, Some(table_gate_of(&offer, images, samplers)));
                        for (rule, pass) in [(RangeRule::TableNonuniform, nonuniform_sampled), (RangeRule::TableUpdate, update_after_bind_sampled),
                            (RangeRule::TableImageLimit, images <= 33), (RangeRule::TableSamplerLimit, samplers <= 61)] {
                            assert_eq!(observed(&scope, rule), Outcome::Exact(pass));
                        }
                    }
                }
            }
        }
        let mut scope = Scope::default();
        assert_eq!(record_table_gate(0, 0, None, &Capture::new(at(), &mut scope, 0)), None);
        assert_eq!(observed(&scope, RangeRule::TableImageLimit), Outcome::Unresolved("table_device_offer_unobserved"));
    }

    #[test]
    fn wifrange_sampler_offer_matches_native_mirror_bias_anisotropy_and_cube_flags() {
        use crate::gpu::native_pass::rres_sampler::{SamplerCaps, SampleUses, decode_for, observe_native_fields_with_caps};
        for offer in [false, true] {
            let caps = SamplerCaps { mirror_once: offer, non_seamless: offer,
                max_lod_bias: if offer { 17.0 / 256.0 } else { 16.0 / 256.0 },
                anisotropy: offer, max_anisotropy: 3.0 };
            for raw in [[3, 0, 0, 0], [1 << 28, 0, 0, 0], [0, 0, 17, 0], [0, 0, (1 << 14) - 17, 0]] {
                let mut scope = Scope::default();
                observe_native_fields_with_caps(raw.map(Some), Some(SampleUses::default()), Some(caps), &Capture::new(at(), &mut scope, 0));
                // The address and the flag decode only where the device offers them; a bias past the limit is the limit (decoded either way).
                let decoded = decode_for(raw, false, caps, SampleUses::default());
                if raw[0] != 0 { assert_eq!(decoded.is_ok(), offer); } else { assert!(decoded.is_ok()); }
                let test = if raw[0] == 3 { RangeRule::SamplerAddress } else if raw[0] != 0 { RangeRule::SamplerBits } else { RangeRule::SamplerBias };
                if matches!(test, RangeRule::SamplerBits) {
                    let found = scope.checks[&at()].iter().find(|c| c.rule == Rule::Range(test) && c.value == Some(1 << 28)).unwrap();
                    assert_eq!(found.outcome, if offer { Outcome::NotApplicable("sampler_flag_has_native_equivalent") } else { Outcome::Exact(false) });
                } else {
                    assert_eq!(observed(&scope, test), Outcome::Exact(offer));
                }
            }
            for limit in [1.0, 2.0, 3.0, 4.0, 5.0] {
                let caps = SamplerCaps { max_anisotropy: limit, ..caps };
                let raw = [2 << 9, 0, 2 << 22, 0];
                let actual = decode_for(raw, false, caps, SampleUses::default()).unwrap();
                let mut scope = Scope::default();
                observe_native_fields_with_caps(raw.map(Some), Some(SampleUses::default()), Some(caps), &Capture::new(at(), &mut scope, 0));
                let check = scope.checks[&at()].iter().find(|c| c.rule == Rule::Range(RangeRule::SamplerAnisoOffer)).unwrap();
                assert_eq!(check.value, Some(u64::from(actual.aniso)));
            }
        }
    }

    #[test]
    fn wifrange_table_selections_are_scoped_to_queue_and_never_invent_a_table_resource() {
        use crate::gpu::native_frame::ring::TableRefusal;
        let mut scope = Scope::default();
        let a = at();
        let b = At { queue: a.queue + 1, ..a };
        for at in [a, b] {
            scope.packet(at, crate::hle::libs::agc_cmd::op::DISPATCH_DIRECT, 0, 4, false);
        }
        scope.table_refusal(a.queue, a.seq as u32, TableRefusal::Index(17));
        scope.table_refusal(b.queue, b.seq as u32, TableRefusal::Null(5));
        scope.table_refusal(b.queue + 1, 99, TableRefusal::Null(7));
        scope.fence();
        for (a, expected, index) in [(a, RangeRule::TableIndexRejected, 17), (b, RangeRule::TableNullSelected, 5)] {
            let check = scope.checks[&a].iter().find(|c| c.rule == Rule::Range(expected)).unwrap();
            assert_eq!((check.outcome, check.value), (Outcome::Exact(false), Some(index)));
            assert!(check.site.is_none());
        }
        assert!(scope.events.iter().any(|e| e.starts_with("table_selection_packet_unattributed")));
        assert_eq!(scope.checks.len(), 2);
    }

    #[test]
    fn wifrange_texture_format_offer_and_partial_msaa_are_independent() {
        use crate::gpu::native_frame::images::{observe_texture_fields, vkformat};
        use ash::vk::{Format, FormatFeatureFlags as F};
        let format = Format::A1B5G5R5_UNORM_PACK16_KHR;
        let full = F::SAMPLED_IMAGE | F::SAMPLED_IMAGE_FILTER_LINEAR | F::TRANSFER_SRC | F::TRANSFER_DST;
        for (extension, flags, pass) in [(false, full, false), (true, full & !F::TRANSFER_DST, false), (true, full, true)] {
            vkformat::made_up_device(Some((extension, std::collections::HashMap::from([(format, flags)]))));
            let mut scope = Scope::default();
            let words = [None, Some(134 << 20), None, Some((14 << 28) | (2 << 16)), None, None, None, None];
            observe_texture_fields(words, None, true, &Capture::new(at(), &mut scope, 0));
            assert_eq!(vkformat::resolve(134).is_ok(), pass);
            assert_eq!(observed(&scope, RangeRule::ImageFormat), Outcome::Exact(pass));
            assert_eq!(observed(&scope, RangeRule::ImageSamples), Outcome::Finite { encodings: 16, pass_bits: 4 });
            // A stored-through multisampled T# of a 16-bit plain format has a storage form: the rule is the format's, whatever the device offers.
            assert_eq!(observed(&scope, RangeRule::ImageMsaaStorage), Outcome::Exact(true));
        }
        vkformat::made_up_device(None);
    }

    #[test]
    fn wifrange_linear_pitch_finds_a_rare_interior_refusal_without_unrelated_words() {
        use crate::gpu::native_frame::images::observe_texture_fields;
        let width = 16_375u32;
        for pitch in [1, 256, width - 1, width, width + 1, 16_383, 16_384] {
            let w1 = (22 << 20) | (((width - 1) & 3) << 30);
            let w2 = (width - 1) >> 2;
            let words = [None, Some(w1), Some(w2), Some(9 << 28), Some(pitch - 1), None, None, None];
            let mut scope = Scope::default();
            observe_texture_fields(words, None, false, &Capture::new(at(), &mut scope, 0));
            // AMD addrlib ApplyCustomizedPitchHeight aligns byte rows to
            // 256. The short-pitch refusal is a distinct, later layout gate.
            let pass = pitch < width || (pitch * 4) % 256 == 0;
            assert_eq!(observed(&scope, RangeRule::ImagePitch), Outcome::Exact(pass), "pitch={pitch}");
        }
    }

    #[test]
    fn wifrange_texel_limits_and_features_match_the_native_fallback() {
        use ash::vk::FormatFeatureFlags as F;
        use crate::gpu::{desc::Vsharp, native_frame::{bindless, fmtbuf}};
        use rdna::translate::{NumClass, fmtplan::TexelAccess};
        let v = Vsharp::decode(&[0, 4 << 16, 32, (60 << 12) | 0xfac]);
        let access = TexelAccess {
            pc: 0, res: 0, store: false, class: NumClass::Any, comps: 4, idxen: true, offset: 0, dynamic: false, own_format: None,
        };
        for maintenance5 in [false, true] {
            for offered in [F::UNIFORM_TEXEL_BUFFER, F::UNIFORM_TEXEL_BUFFER | F::STORAGE_TEXEL_BUFFER] {
                let supports = |_, feature| offered.contains(bindless::texel_features_for(maintenance5, feature));
                for n in [31, 32, 33] {
                    let limits = fmtbuf::Limits { max_texel_elements: n, ..fmtbuf::Limits::GUARANTEED };
                    let mut scope = Scope::default();
                    let result = fmtbuf::texel_view_with_watch(&limits, &supports, &v, &[&access], NumClass::Any, false, 4, 128, 0,
                        &Capture::new(at(), &mut scope, 0));
                    let real = fmtbuf::texel_view(&limits, &supports, &v, &[&access], NumClass::Any, false, 4, 128, 0);
                    assert_eq!(format!("{result:?}"), format!("{real:?}"));
                    let can_view = (maintenance5 || offered.contains(F::STORAGE_TEXEL_BUFFER)) && n >= 32;
                    assert_eq!(matches!(result, Ok((fmtbuf::TexelBind::View { .. }, _, _))), can_view);
                    assert_eq!(observed(&scope, RangeRule::TexelLimit),
                        Outcome::Selector { taken: n >= 32, route: "device_accepts_texel_view_length" });
                }
            }
        }
    }

    #[test]
    fn wifrange_descriptor_domains_keep_missing_fields_and_known_siblings_separate() {
        use crate::gpu::{desc::{Vsharp, V_UNMAPPED_WORD3}, native_frame::{fmtbuf, images}, native_pass::rres_sampler};
        let mut scope = Scope::default();
        {
            let capture = Capture::new(at(), &mut scope, 0);
            fmtbuf::observe_vsharp_fields(None, &capture);
            fmtbuf::observe_vsharp_oob(Some(41), None, &capture);
            // The absent T# word holds the type and four selectors. A complete
            // word 4 independently proves six cube layers. The address is zero.
            images::observe_texture_fields([Some(0), Some(0), None, None, Some(5), None, None, None], None, false, &capture);
            rres_sampler::observe_native_fields([None, None, None, None], None, &capture);
        }
        assert_eq!(observed(&scope, RangeRule::BufferType), Outcome::Finite { encodings: 4, pass_bits: 1 });
        assert_eq!(observed(&scope, RangeRule::BufferBits), Outcome::MaskEqual { mask: V_UNMAPPED_WORD3, expected: 0 });
        assert_eq!(observed(&scope, RangeRule::BufferOob), Outcome::Finite { encodings: 4, pass_bits: 9 });
        for records in [0, 1, 41, u32::MAX] {
            for select in 0..4 {
                let v = Vsharp::decode(&[0, 0, records, select << 28]);
                assert_eq!(v.isa_bytes().is_some(), records == 0 || select == 0 || select == 3);
            }
        }
        for ty in 0..4 {
            for reserved in [0, 1 << 19, 1 << 20, 1 << 25, V_UNMAPPED_WORD3] {
                let v = Vsharp::decode(&[0, 0, 1, (ty << 30) | reserved]);
                assert_eq!(fmtbuf::v_sharp_fields(&v).is_ok(), ty == 0 && reserved == 0);
            }
        }
        assert_eq!(observed(&scope, RangeRule::ImageBase), Outcome::Exact(false));
        assert_eq!(observed(&scope, RangeRule::ImageType), Outcome::Finite { encodings: 16, pass_bits: 0xff00 });
        assert_eq!(scope.checks[&at()].iter().filter(|check| check.rule == Rule::TextureSelect && check.outcome == (Outcome::Finite { encodings: 8, pass_bits: 0xff })).count(), 4);
        assert_eq!(observed(&scope, RangeRule::SamplerRatio), Outcome::Finite { encodings: 8, pass_bits: 0x1f });
        assert_eq!(observed(&scope, RangeRule::SamplerMip), Outcome::Finite { encodings: 4, pass_bits: 7 });
        assert_eq!(observed(&scope, RangeRule::SamplerBorder), Outcome::Finite { encodings: 4, pass_bits: 7 });
    }
}

rules! {
    GuestAddress => ("range.address", "buffer_range_out_of_address_space", POINTER),
    GuestLength => ("range.length", "buffer_range_out_of_address_space", POINTER),
    ScalarSpan => ("range.scalar_span", "-", VSHARP),
    VectorReach => ("range.vector_reach", "buffer_vector_reach_unproved", PLAN),
    LinearReach => ("range.linear_reach", "buffer_unbounded", VSHARP),
    SourcePair => ("range.pointer.source_pair", "-", PLAN),
    SourceProof => ("range.pointer.source_proof", "image_table_extent_unknown", MEMORY),
    TargetKind => ("range.target.resource_kind", "-", PLAN),
    TargetWords => ("range.target.word_count", "-", VSHARP),
    TargetDecoded => ("range.target.decoded", "-", VSHARP),
    TargetLinear => ("range.target.linear", "-", VSHARP),
    TargetNonempty => ("range.target.nonempty", "-", VSHARP),
    TargetPrefix => ("range.target.prefix", "-", PLAN),
    TargetMembership => ("range.target.membership", "-", PLAN),
    TargetIndependent => ("range.target.independent", "-", PLAN),
    TargetIdentity => ("range.target.identity", "buffer_binding_ambiguous", PLAN),
    TargetSelected => ("range.target.earliest_slot", "-", PLAN),
    TargetRemaining => ("range.target.remaining", "-", PLAN),
    GlobalEmptyTable => ("range.global.empty_table", "-", TABLE),
    GlobalPointer => ("range.global.pointer", "desc_gpu_global_pointer", POINTER),
    GlobalBias => ("range.global.bias", "buffer_range_out_of_address_space", POINTER),
    GlobalAligned => ("range.global.scalar_alignment", "-", VSHARP),
    GlobalTable => ("range.global.table", "-", TABLE),
    GlobalProof => ("range.global.no_substitution", "-", MEMORY),
    GlobalExtent => ("range.global.extent", "buffer_access_outside_binding", PLAN),
    BackingEmpty => ("range.backing.empty", "-", TABLE),
    BackingByteWidth => ("range.backing.byte_width", "-", PLAN),
    BackingReach => ("range.backing.reach", "-", PLAN),
    BackingExtent => ("range.backing.extent_route", "-", PLAN),
    BackingOrigin => ("range.backing.origin", "-", TABLE),
    BackingMembership => ("range.backing.membership", "-", PLAN),
    BackingDeclare => ("range.backing.declarations_agree", "buffer_binding_ambiguous", PLAN),
    BackingPresent => ("range.backing.present", "-", PLAN),
    BackingConflict => ("range.backing.no_conflict", "buffer_binding_ambiguous", PLAN),
    BackingTableFits => ("range.backing.table_fits", "buffer_access_outside_binding", TABLE),
    BackingReachFits => ("range.backing.reach_fits", "buffer_access_outside_binding", PLAN),
    RequiredBytes => ("range.require_bytes", "buffer_unbounded", PLAN),
    StorageSum => ("range.storage.prefix_sum", "buffer_over_device_range", STORAGE),
    StorageBias => ("range.storage.prefix_width", "buffer_over_device_range", STORAGE),
    StoragePositive => ("range.storage.positive", "buffer_over_device_range", STORAGE),
    StorageLimit => ("range.storage.limit", "buffer_over_device_range", STORAGE),
    StorageEnd => ("range.storage.end", "buffer_over_device_range", STORAGE),
    GuestWriter => ("guest.word.writer", "unrun_writer_read", MEMORY),
    GuestDevice => ("guest.word.device", "-", MEMORY),
    GuestCopyDepth => ("guest.word.forward_depth", "-", MEMORY),
    GuestCopySource => ("guest.word.forward_source", "desc_gpu_written_load", MEMORY),
    GuestSave => ("guest.word.save_contents", "desc_not_proven", MEMORY),
    GuestContents => ("guest.word.contents_proved", "desc_not_proven", MEMORY),
    GuestVersion => ("guest.word.save_version", "desc_not_proven", MEMORY),
    GuestRead => ("guest.word.arena_read", "-", MEMORY),
    GuestWord => ("guest.word.value", "-", MEMORY),
    PointerLo => ("guest.pointer.low_word", "descriptor_unresolved", POINTER),
    PointerHi => ("guest.pointer.high_word", "descriptor_unresolved", POINTER),
    PointerForm => ("guest.pointer.address_form", "pointer_bits_63_48_undefined", POINTER),
    PointerAligned => ("guest.pointer.slot_aligned", "image_table_extent_unknown", VSHARP),
    PointerFits => ("guest.pointer.slot_fits", "image_table_extent_unknown", VSHARP),
    PointerPair => ("guest.pointer.pair_form", "descriptor_unresolved", PLAN),
    PointerDevice => ("guest.pointer.device", "-", MEMORY),
    ProvWord => ("guest.provenance.word", "descriptor_unresolved", PLAN),
    ProvAddress => ("guest.provenance.address", "-", PLAN),
    VsharpWord => ("guest.vsharp.word", "image_table_extent_unknown", MEMORY),
    VsharpUntainted => ("guest.vsharp.no_substitution", "image_table_extent_unknown", MEMORY),
    BufferType => ("descriptor.vsharp.type", "buffer_type_not_buffer", VSHARP),
    BufferBits => ("descriptor.vsharp.unmapped_bits", "buffer_words_unmapped", VSHARP),
    BufferScalar => ("descriptor.vsharp.scalar_linear", "-", VSHARP),
    BufferAddressed => ("descriptor.vsharp.swizzled_addressed", "buffer_swizzled_addressing", VSHARP),
    BufferRange => ("descriptor.vsharp.byte_extent", "buffer_unbounded", VSHARP),
    BufferFormat => ("descriptor.vsharp.format", "buffer_format_unsupported", VSHARP),
    BufferOob => ("descriptor.vsharp.oob_extent", "-", VSHARP),
    TableForm => ("table.source.form", "image_table_extent_unknown", TABLE),
    TablePointer => ("table.source.pointer", "image_table_extent_unknown", POINTER),
    TableWritten => ("table.source.written", "image_table_written", PLAN),
    TableUntainted => ("table.source.no_substitution", "image_table_extent_unknown", MEMORY),
    TableExtent => ("table.source.extent", "image_table_extent_unknown", PLAN),
    TableNonempty => ("table.source.nonempty", "image_table_entries_out_of_range:none", TABLE),
    TableGrid => ("table.source.grid", "image_table_index_unrepresentable", PLAN),
    TableFits => ("table.source.inside_binding", "image_table_access_outside_binding", TABLE),
    TableCapacity => ("table.source.capacity", "image_table_entries_out_of_range:over_limit", TABLE),
    TableProof => ("table.source.proof", "image_table_extent_unknown", PLAN),
    TableGate => ("table.read.offer", "-", TABLE),
    TableNonuniform => ("table.offer.sampled_nonuniform", "nonuniform_indexing_missing", INDEXING),
    TableUpdate => ("table.offer.sampled_update_after_bind", "nonuniform_indexing_missing", INDEXING),
    TableImageLimit => ("table.offer.sampled_limit", "table_over_update_after_bind_limit", INDEXING),
    TableSamplerLimit => ("table.offer.sampler_limit", "table_over_update_after_bind_limit", INDEXING),
    TableDevice => ("table.read.device", "-", MEMORY),
    TableChain => ("table.read.chain_depth", "desc_gpu_refused", MEMORY),
    TableOffset => ("table.read.chain_offset", "desc_gpu_refused", POINTER),
    TableWord => ("table.read.word", "-", MEMORY),
    TableRow => ("table.read.row", "-", TABLE),
    TableRowDim => ("table.read.row_dimension", "-", TABLE),
    TableSelection => ("table.read.selected_slot", "-", TABLE_SELECT),
    TableRowFormat => ("table.read.row_format", "-", TABLE),
    TableRowUsable => ("table.read.row_usable", "-", TABLE),
    TableRowSpec => ("table.read.row_spec", "resource_spec_differs", PLAN),
    TableRowIndex => ("table.select.index_domain", "image_table_index_out_of_range", TABLE_SELECT),
    TableIndexRejected => ("table.select.index_rejected", "image_table_index_out_of_range", TABLE_SELECT),
    TableNullSelected => ("table.select.null_selected", "image_table_entry", TABLE_SELECT),
    TableBackingBias => ("table.backing.residue_bias", "-", PLAN),
    TableBackingView => ("table.backing.declared_view", "-", PLAN),
    ResourcePlan => ("binding.plan", "-", PLAN),
    ResourceSlot => ("binding.resource.slot", "-", PLAN),
    ResourceWord => ("binding.resource.word", "-", PLAN),
    ResourcePlace => ("binding.resource.placement", "-", MEMORY),
    ResourceStorageLength => ("binding.resource.storage_length", "buffer_over_device_range", STORAGE),
    ResourceShaderLength => ("binding.resource.shader_length", "buffer_over_shader_range", PLAN),
    ResourceNull => ("binding.resource.null", "buffer_null_descriptor_unavailable", STORAGE),
    ResourceSpec => ("binding.resource.spec", "-", PLAN),
    TexelOffer => ("binding.texel.format_offer", "bindless_texel_format_unsupported", TEXEL),
    TexelLimit => ("binding.texel.element_limit", "texel_range_over_limit", TEXEL),
    TexelAlign => ("binding.texel.offset_alignment", "texel_offset_alignment", TEXEL),
    TexelRoute => ("binding.texel.route", "-", TEXEL),
    RegisterKind => ("binding.register.kind", "bindless_kind_unsupported", INDEXING),
    RegisterAllocation => ("binding.register.allocation", "-", INDEXING),
    SgprSource => ("binding.sgpr.source", "-", PLAN),
    SgprWord => ("binding.sgpr.word", "-", MEMORY),
    SgprAddress => ("binding.sgpr.address", "desc_gpu_load_address_unproven", POINTER),
    SgprDevice => ("binding.sgpr.device", "-", MEMORY),
    SgprPlacement => ("binding.sgpr.device_placement", "-", MEMORY),
    SgprContents => ("binding.sgpr.device_contents", "desc_not_proven", MEMORY),
    ImageBits => ("descriptor.tsharp.unmapped_bits", "texture_words_unmapped", TSHARP),
    ImageBase => ("descriptor.tsharp.base", "texture_base_null", TSHARP),
    ImageType => ("descriptor.tsharp.type", "texture_type_unmapped", TSHARP),
    ImageFormat => ("descriptor.tsharp.format", "texture_format_unmapped", TSHARP),
    ImageFormatEncoding => ("descriptor.tsharp.format_encoding", "texture_format_unmapped", TSHARP),
    ImagePitch => ("descriptor.tsharp.pitch", "-", TSHARP),
    ImageSamples => ("descriptor.tsharp.samples", "-", TSHARP),
    ImageMsaaStorage => ("descriptor.tsharp.msaa_storage", "image_msaa_storage_unsupported", TSHARP),
    ImageMips => ("descriptor.tsharp.mips", "texture_mip_range_unmapped", TSHARP),
    ImageForms => ("descriptor.tsharp.forms", "image_view_forms_differ", TSHARP),
    ImageVolumeMode => ("descriptor.tsharp.volume_mode", "texture_3d_mode_unmodeled", TSHARP),
    ImageVolumeFormat => ("descriptor.tsharp.volume_format", "texture_3d_mips_unmodeled", TSHARP),
    ImageSpec => ("descriptor.tsharp.spec", "-", TSHARP),
    ImageSrgbPair => ("descriptor.tsharp.srgb_pair", "texture_force_degamma_no_view_format", SRGB_PAIR),
    SamplerPair => ("descriptor.ssharp.pair", "-", SSHARP),
    SamplerAddress => ("descriptor.ssharp.clamp", "rres_sampler_addr_mode", SAMPLER_OFFER),
    SamplerBorder => ("descriptor.ssharp.border", "rres_sampler_border_table", SSHARP),
    SamplerMip => ("descriptor.ssharp.mip", "rres_sampler_bits_unmapped", SSHARP),
    SamplerRatio => ("descriptor.ssharp.anisotropy", "rres_sampler_bits_unmapped", SSHARP),
    SamplerAnisoOffer => ("descriptor.ssharp.anisotropy_offer", "-", SAMPLER_OFFER),
    SamplerBits => ("descriptor.ssharp.unmapped_bits", "rres_sampler_bits_unmapped", SSHARP),
    SamplerBias => ("descriptor.ssharp.lod_bias", "rres_sampler_bits_unmapped", SAMPLER_OFFER),
    SamplerLod => ("descriptor.ssharp.lod_range", "rres_sampler_bits_unmapped", SSHARP),
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum PredicateEdge {
    Pass,
    Fail,
}

impl PredicateEdge {
    pub(crate) fn of(pass: bool) -> Self {
        if pass { Self::Pass } else { Self::Fail }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Fail => "fail",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PredicateVisit {
    Branch { id: &'static str, edge: PredicateEdge },
    /// The storage descriptor preparation took the window or its refusal.
    StorageBinding { id: &'static str, edge: PredicateEdge },
    /// A check evaluated for diagnostics with no effect on the native decision.
    Probe { id: &'static str, edge: PredicateEdge },
    Partition { id: &'static str, proof: &'static str },
}

// A diagnostic input provider can opt a specific native check into the seal.
macro_rules! seal_range {
    ($watch:expr, $predicate:literal, $part:expr, $operand:expr, $check:path) => {{
        let operand = $operand;
        let watch = $watch;
        if watch.seals_ranges() {
            match watch.seal_range($predicate, $part, operand, |operand, evaluation| $check(operand, evaluation)) {
                Ok(result) => result,
                Err(operand) => $check(operand, &mut rdna::seal::Evaluation::off()),
            }
        } else {
            $check(operand, &mut rdna::seal::Evaluation::off())
        }
    }};
}
pub(crate) use seal_range;

pub(crate) trait Watch: Copy {
    const ENABLED: bool;

    #[inline(always)]
    fn seals_ranges(self) -> bool { false }

    #[inline(always)]
    fn with_native_capture<T>(self, run: impl FnOnce(Option<&Capture<'_>>) -> T) -> T {
        run(None)
    }

    #[inline(always)]
    fn texture_operand(self, _: &[u32; 8], _: bool) -> Option<rdna::seal::Input> { None }

    #[inline(always)]
    fn surveys_operands(self) -> bool { Self::ENABLED && !self.seals_ranges() }

    #[inline(always)]
    fn under_exact_vsharp<T>(self, _: bool, f: impl FnOnce() -> T) -> T { f() }

    #[inline(always)]
    fn seal_range<A, T>(
        self,
        _: &'static str,
        _: usize,
        operand: A,
        _: impl FnOnce(A, &mut rdna::seal::Evaluation<'_, rdna::seal::On>) -> T,
    ) -> Result<T, A> {
        Err(operand)
    }

    #[inline(always)]
    fn defer_window<T>(self, run: impl FnOnce(Option<&mut rdna::seal::Evaluation<'_, rdna::seal::On>>) -> T) -> T {
        run(None)
    }

    fn record(self, rule: RangeRule, part: u8, result: Outcome, value: Option<u64>, reason: Option<&'static str>);

    /// Run one native operation with evidence when the command has a replay
    /// occurrence. The disabled path never asks for the replay operands.
    #[inline(always)]
    fn seal_range_call<T>(
        self, _: &'static str, _: &'static str, _: &'static str,
        run: impl FnOnce(Option<(&mut rdna::seal::WitnessBatch, rdna::seal::Input)>) -> T,
    ) -> T {
        run(None)
    }

    #[inline(always)]
    #[track_caller]
    fn predicate(self, name: &'static str) -> PredicateWatch<Self> {
        PredicateWatch(self, NativePredicate::here(name))
    }

    #[inline(always)]
    fn record_location(self, _: NativePredicate, rule: RangeRule, part: u8, result: Outcome,
        value: Option<u64>, reason: Option<&'static str>,
    ) {
        self.record(rule, part, result, value, reason);
    }

    #[inline(always)]
    fn range_predicate(self, visit: NativeRangeVisit) {
        let (rule, part, result, value, reason, predicate) = visit.into_parts();
        self.record_predicate(rule, part, result, value, reason, predicate);
    }

    #[inline(always)]
    fn record_predicate(self, rule: RangeRule, part: u8, result: Outcome, value: Option<u64>,
        reason: Option<&'static str>, _: PredicateVisit,
    ) {
        self.record(rule, part, result, value, reason);
    }

    #[inline(always)]
    fn enabled(self) -> bool { Self::ENABLED }

    #[inline(always)]
    fn substituted_operand(self) {}

    fn texture_components(self, _: Option<u16>) {}

    #[inline(always)]
    fn user_proven(self, _: usize) -> bool { true }

    fn user_mask(self, _: u32) {}
    fn stage(self, _: &'static str) {}
    fn resource(self, _: usize) {}
    fn row(self, _: u64) {}
    fn writer(self, _: bool, _: GuestRange, _: Option<BookRef<'_>>, _: bool) {}
    fn assumed_contents(self, _: bool, _: u64) {}
    fn under_proof<T>(self, _: &'static str, f: impl FnOnce() -> T) -> T { f() }
    fn under_taint<T>(self, _: &'static str, f: impl FnOnce() -> T) -> T { f() }

    /// Associate visits with the producer that evaluates the native predicate.
    #[inline(always)]
    fn under_predicate<T>(self, _: &'static str, f: impl FnOnce() -> T) -> T { f() }

    #[inline(always)]
    fn exact(self, rule: RangeRule, pass: bool, value: Option<u64>) {
        self.record(rule, 0, Outcome::Exact(pass), value, None);
    }

    #[inline(always)]
    fn result<T>(self, rule: RangeRule, result: &Result<T, &'static str>) {
        self.record(rule, 0, Outcome::Exact(result.is_ok()), None, result.as_ref().err().copied());
    }

    #[inline(always)]
    fn unknown(self, rule: RangeRule, cause: &'static str) {
        self.record(rule, 0, Outcome::Unresolved(cause), None, None);
    }

    /// The read/placement proof is evaluated independently. Its result does
    /// not restrict the payload. AMD RDNA2 ISA Tables 37 and 45–47 constrain
    /// individual fields at the typed use sites, not at a dword transfer.
    #[inline(always)]
    fn unknown_payload(self, rule: RangeRule, part: u8, address: Option<u64>) {
        self.record(rule, part, Outcome::UnsignedWindow {
            lo: 0, hi: u32::MAX.into(), max: u32::MAX.into(),
        }, address, Some("dword_payload_after_ordered_read"));
    }

    #[inline(always)]
    fn assumed(self, rule: RangeRule, part: u8, pass: bool, proof: &'static str, value: Option<u64>, reason: Option<&'static str>) {
        self.record(rule, part, Outcome::Assumed { pass, proof }, value, reason);
    }

    #[inline(always)]
    fn route(self, rule: RangeRule, taken: bool, route: &'static str) {
        self.record(rule, 0, Outcome::Selector { taken, route }, None, None);
    }
}

// Both arms call the same producer. Its return arms alone can submit a
// witness. The operands of the Off call are evaluated only once.
macro_rules! evaluate_range {
    ($watch:expr, $owner:expr, $check:expr, $facts:expr, $producer:expr $(, $operand:expr)* $(,)?) => {
        $watch.seal_range_call($owner, $check, $facts, |context| match context {
            Some((batch, input)) => {
                let mut evaluation = $crate::gpu::native_frame::issue::allwhy::what_if::wifrange::command_evaluation(batch, input);
                ($producer)($($operand,)* &mut evaluation)
            }
            None => ($producer)($($operand,)* &mut rdna::seal::Evaluation::off()),
        })
    };
}
pub(crate) use evaluate_range;

// The catalogue gate takes its branch evidence from production decisions.
// Replay reports are useful for checking evaluation modes, but their labels
// cannot attest that a producer took a branch.
#[cfg(test)]
pub(crate) mod descriptor_decisions {
    use super::Rule;
    use std::{cell::RefCell, panic::Location};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Branch {
        Accept,
        Refuse,
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct Decision {
        pub(crate) rule: Rule,
        pub(crate) predicate: &'static Location<'static>,
        pub(crate) branch: Branch,
        pub(crate) passed: bool,
    }

    thread_local! {
        static DECISIONS: RefCell<Option<Vec<Decision>>> = const { RefCell::new(None) };
    }

    #[track_caller]
    pub(crate) fn branch(rule: Rule, branch: Branch, passed: bool) {
        record(rule, branch, passed, Location::caller());
    }

    fn record(rule: Rule, branch: Branch, passed: bool, predicate: &'static Location<'static>) {
        DECISIONS.with_borrow_mut(|slot| {
            if let Some(decisions) = slot {
                decisions.push(Decision { rule, predicate, passed, branch });
            }
        });
    }

    pub(crate) fn capture<T>(run: impl FnOnce() -> T) -> (T, Vec<Decision>) {
        use crate::gpu::desc::witness::{self, Check};
        use super::RangeRule as R;
        let _restore = Restore(DECISIONS.with_borrow_mut(|slot| slot.replace(Vec::new())));
        let value = witness::with_listener(|check, passed, predicate| {
            let branch = if passed { Branch::Accept } else { Branch::Refuse };
            let rule = match check {
                Check::Type => R::BufferType,
                Check::Bits => R::BufferBits,
                Check::Extent => R::BufferOob,
            };
            record(Rule::Range(rule), branch, passed, predicate);
        }, run);
        (value, DECISIONS.with_borrow_mut(|slot| slot.take().unwrap()))
    }

    pub(crate) fn outside<T>(run: impl FnOnce() -> T) -> T {
        let _restore = Restore(DECISIONS.with_borrow_mut(Option::take));
        run()
    }

    struct Restore(Option<Vec<Decision>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            DECISIONS.with_borrow_mut(|slot| *slot = self.0.take());
        }
    }
}

// This expression returns the native predicate unchanged. Outside unit tests
// it expands to the original expression, with no instrumentation in the binary.
macro_rules! descriptor_branch {
    (root $rule:ident, $accept:expr) => {
        $crate::gpu::native_frame::issue::allwhy::what_if::wifrange::descriptor_branch!(@decision
            $crate::gpu::native_frame::issue::allwhy::what_if::Rule::$rule, $accept)
    };
    ($rule:ident, $accept:expr) => {
        $crate::gpu::native_frame::issue::allwhy::what_if::wifrange::descriptor_branch!(@decision
            $crate::gpu::native_frame::issue::allwhy::what_if::Rule::Range(
                $crate::gpu::native_frame::issue::allwhy::what_if::wifrange::RangeRule::$rule), $accept)
    };
    (@decision $rule:expr, $accept:expr) => {{
        let accept = $accept;
        #[cfg(test)]
        {
            use $crate::gpu::native_frame::issue::allwhy::what_if::wifrange::descriptor_decisions::{self, Branch};
            let branch = if accept { Branch::Accept } else { Branch::Refuse };
            descriptor_decisions::branch($rule, branch, accept);
        }
        accept
    }};
}
pub(crate) use descriptor_branch;

/// A producer opts in at the point that it evaluates the native predicate.
/// Ordinary Watch records have no predicate marker.
#[derive(Clone, Copy)]
pub(crate) struct PredicateWatch<W>(W, NativePredicate);

impl<W: Watch> Watch for PredicateWatch<W> {
    const ENABLED: bool = W::ENABLED;

    #[inline(always)]
    #[inline(always)]
    fn seals_ranges(self) -> bool { self.0.seals_ranges() }

    #[inline(always)]
    fn seal_range<A, T>(
        self, predicate: &'static str, part: usize, operand: A,
        decide: impl FnOnce(A, &mut rdna::seal::Evaluation<'_, rdna::seal::On>) -> T,
    ) -> Result<T, A> {
        self.0.seal_range(predicate, part, operand, decide)
    }

    #[inline(always)]
    fn substituted_operand(self) { self.0.substituted_operand(); }

    fn record(self, rule: RangeRule, part: u8, result: Outcome, value: Option<u64>, reason: Option<&'static str>) {
        self.0.record_location(self.1, rule, part, result, value, reason);
    }

    fn texture_components(self, words: Option<u16>) { self.0.texture_components(words); }
    fn under_proof<T>(self, proof: &'static str, f: impl FnOnce() -> T) -> T { self.0.under_proof(proof, f) }

    #[inline(always)]
    fn seal_range_call<T>(
        self, owner: &'static str, check: &'static str, facts: &'static str,
        run: impl FnOnce(Option<(&mut rdna::seal::WitnessBatch, rdna::seal::Input)>) -> T,
    ) -> T {
        self.0.seal_range_call(owner, check, facts, run)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Site {
    pub stage: &'static str,
    pub resource: Option<usize>,
    pub row: Option<u64>,
    pub predicate: Option<&'static str>,
}

impl Watch for () {
    const ENABLED: bool = false;
    #[inline(always)]
    fn record(self, _: RangeRule, _: u8, _: Outcome, _: Option<u64>, _: Option<&'static str>) {}
}

/// Only the selected S# and its paired view facts reach the sampler cache miss.
pub(in crate::gpu::native_frame) struct SamplerCapture<'a> {
    batch: RefCell<&'a mut rdna::seal::WitnessBatch>,
    capture: u64,
    device_offer: u64,
    command: u64,
}

impl<'a> SamplerCapture<'a> {
    pub(in crate::gpu::native_frame) fn new(
        batch: &'a mut rdna::seal::WitnessBatch, capture: u64, device_offer: u64, command: u64,
    ) -> Self {
        Self { batch: RefCell::new(batch), capture, device_offer, command }
    }
}

impl Watch for &SamplerCapture<'_> {
    const ENABLED: bool = true;

    fn seals_ranges(self) -> bool { true }

    fn record(self, _: RangeRule, _: u8, _: Outcome, _: Option<u64>, _: Option<&'static str>) {}

    fn seal_range<A, T>(
        self, predicate: &'static str, part: usize, operand: A,
        decide: impl FnOnce(A, &mut rdna::seal::Evaluation<'_, rdna::seal::On>) -> T,
    ) -> Result<T, A> {
        use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, Run};
        let Some(row) = replay_predicate_row(predicate) else { return Err(operand) };
        let mut batch = self.batch.borrow_mut();
        let mut evaluation = Evaluation::<On>::begin(&mut batch, || Input {
            row,
            scenario: "observed",
            class: "command-input",
            occurrence: Occurrence { command: self.command, version: 0, generation: 0 },
            run: Run::Replay { capture: self.capture },
            provenance: Provenance::CommandOperand {
                facts: "resolved S# and the sampled view's uses under the device sampler offer",
                resource: None, element: None, operand: Some(part),
            },
            device_offer: self.device_offer,
            specialization: "sampler",
        });
        Ok(decide(operand, &mut evaluation))
    }
}

pub(crate) struct Capture<'a> {
    scope: RefCell<&'a mut Scope>,
    at: At,
    context: Cell<Option<&'static str>>,
    assumption: Cell<Option<&'static str>>,
    taint: Cell<Option<&'static str>>,
    predicate: Cell<Option<&'static str>>,
    user: Cell<u32>,
    site: Cell<Site>,
    epoch: u64,
    native: bool,
    exact_range: Cell<bool>,
    seal_in_progress: Cell<bool>,
    substituted: Cell<bool>,
}

impl<'a> Capture<'a> {
    pub(crate) fn new(at: At, scope: &'a mut Scope, epoch: u64) -> Self {
        Self { scope: RefCell::new(scope), at, context: Cell::new(None), assumption: Cell::new(None), taint: Cell::new(None), predicate: Cell::new(None),
            user: Cell::new(u32::MAX), site: Cell::new(Site::default()), epoch, native: false, exact_range: Cell::new(false), seal_in_progress: Cell::new(false), substituted: Cell::new(false) }
    }

    pub(in crate::gpu::native_frame) fn native(at: At, scope: &'a mut Scope, epoch: u64) -> Self {
        Self { native: scope.range_replay_identity().is_some(), ..Self::new(at, scope, epoch) }
    }

    fn with_operand<T>(
        &self,
        row: rdna::seal::RowKey<'static>,
        facts: &'static str,
        operand: Option<usize>,
        run: impl FnOnce(&mut rdna::seal::WitnessBatch, rdna::seal::Input) -> T,
    ) -> T {
        use rdna::seal::{Input, Occurrence, Provenance, Run};
        let (capture, device_offer) = self.scope.borrow().range_replay_identity()
            .expect("native range capture has a replay identity");
        let site = self.site.get();
        let input = Input {
            row,
            scenario: "observed",
            class: "command-input",
            occurrence: Occurrence { command: self.at.cmd(), version: self.epoch, generation: 0 },
            run: Run::Replay { capture },
            provenance: Provenance::CommandOperand { facts, resource: site.resource, element: site.row, operand },
            device_offer,
            specialization: site.stage,
        };
        // A pointer decision can call into another watched guest read. Each
        // one gets its own candidate and may report through this same Scope.
        let nested = self.seal_in_progress.replace(true);
        let mut batch = if nested {
            rdna::seal::WitnessBatch::default()
        } else {
            std::mem::take(&mut self.scope.borrow_mut().sealed)
        };
        let result = batch.while_proved(|batch| run(batch, input), || !self.substituted.get());
        if nested {
            self.scope.borrow_mut().append_range_batch(batch);
        } else {
            self.scope.borrow_mut().sealed = batch;
            self.seal_in_progress.set(false);
        }
        result
    }

    pub(crate) fn set_context(&self, context: &'static str) {
        self.context.set(Some(context));
    }

    pub(crate) fn set_user_proof(&self, count: u32, proved: impl Fn(u32) -> bool) {
        self.user.set((0..count.min(32)).filter(|&i| proved(i)).fold(0, |mask, i| mask | (1 << i)));
    }

    pub(crate) fn components(&self, words: Option<u16>) {
        let mut scope = self.scope.borrow_mut();
        let before = scope.checks.get(&self.at).map_or(0, Vec::len);
        super::super::super::super::images::what_if_components(&mut scope, self.at,
            std::array::from_fn(|channel| words.map(|bits| (bits >> (3 * channel)) & 7)));
        if let Some(checks) = scope.checks.get_mut(&self.at) {
            for check in &mut checks[before..] {
                check.site = Some(self.visit_site());
                check.range_guard = self.context.get();
                if let (Some(source), Outcome::Exact(pass)) = (self.taint.get(), check.outcome) {
                    check.outcome = Outcome::TaintedPredicate { pass, source };
                }
            }
        }
    }

    fn visit_site(&self) -> Site {
        Site { predicate: self.predicate.get(), ..self.site.get() }
    }

}

impl Watch for &Capture<'_> {
    const ENABLED: bool = true;

    fn substituted_operand(self) {
        if self.native { self.substituted.set(true); }
    }

    fn seals_ranges(self) -> bool { self.native }

    fn with_native_capture<T>(self, run: impl FnOnce(Option<&Capture<'_>>) -> T) -> T {
        run(self.native.then_some(self))
    }

    fn texture_operand(self, words: &[u32; 8], storage: bool) -> Option<rdna::seal::Input> {
        use rdna::seal::{Input, Occurrence, Provenance, Run};
        if !self.native || self.substituted.get() || self.assumption.get().is_some() || self.taint.get().is_some() {
            return None;
        }
        let site = self.site.get();
        let resource = site.resource?;
        let (capture, device_offer) = self.scope.borrow().range_replay_identity()?;
        Some(Input {
            row: replay_row("images/tsharp.rs::texture_spec_mapped", "descriptor.tsharp.unmapped_bits"),
            scenario: "observed", class: "command-input",
            occurrence: Occurrence { command: self.at.cmd(), version: self.epoch, generation: 0 },
            run: Run::Replay { capture },
            provenance: Provenance::TextureDescriptor { resource, element: site.row, words: *words, storage },
            device_offer, specialization: site.stage,
        })
    }

    fn under_exact_vsharp<T>(self, exact: bool, f: impl FnOnce() -> T) -> T {
        let outer = self.exact_range.replace(exact);
        let value = f();
        self.exact_range.set(outer);
        value
    }

    fn seal_range<A, T>(
        self,
        predicate: &'static str,
        part: usize,
        operand: A,
        decide: impl FnOnce(A, &mut rdna::seal::Evaluation<'_, rdna::seal::On>) -> T,
    ) -> Result<T, A> {
        if !self.native || self.substituted.get() || self.assumption.get().is_some() || self.taint.get().is_some() {
            return Err(operand);
        }
        if predicate == "descriptor.vsharp.oob_extent" &&
            (!self.exact_range.get() || self.site.get().resource.is_none()) {
            return Err(operand);
        }
        let Some(row) = replay_predicate_row(predicate) else {
            return Err(operand);
        };
        Ok(self.with_operand(row, "native check operand", Some(part), |batch, input| {
            let mut evaluation = rdna::seal::Evaluation::<rdna::seal::On>::begin(batch, || input);
            decide(operand, &mut evaluation)
        }))
    }

    fn seal_range_call<T>(
        self, owner: &'static str, check: &'static str, facts: &'static str,
        run: impl FnOnce(Option<(&mut rdna::seal::WitnessBatch, rdna::seal::Input)>) -> T,
    ) -> T {
        if !self.native || self.substituted.get() || self.assumption.get().is_some() || self.taint.get().is_some() {
            return run(None);
        }
        self.with_operand(replay_row(owner, check), facts, None, |batch, input| run(Some((batch, input))))
    }

    fn texture_components(self, words: Option<u16>) { self.components(words); }
    fn user_proven(self, index: usize) -> bool { index < 32 && self.user.get() & (1 << index) != 0 }
    fn user_mask(self, mask: u32) { self.user.set(mask); }
    fn stage(self, stage: &'static str) {
        self.site.set(Site { stage, ..Site::default() });
        if stage == "pixel" {
            self.context.set(Some("draw_reaches_geometry_stage_binding_and_invokes_pixels"));
        }
    }
    fn resource(self, resource: usize) { self.site.set(Site { resource: Some(resource), row: None, ..self.site.get() }); }
    fn row(self, row: u64) { self.site.set(Site { row: Some(row), ..self.site.get() }); }
    fn under_proof<T>(self, proof: &'static str, f: impl FnOnce() -> T) -> T {
        let outer = self.assumption.replace(Some(proof));
        let value = f();
        self.assumption.set(outer);
        value
    }

    fn under_taint<T>(self, source: &'static str, f: impl FnOnce() -> T) -> T {
        let outer = self.taint.replace(Some(source));
        let value = f();
        self.taint.set(outer);
        value
    }

    fn under_predicate<T>(self, producer: &'static str, f: impl FnOnce() -> T) -> T {
        let outer = self.predicate.replace(Some(producer));
        let value = f();
        self.predicate.set(outer);
        value
    }

    fn record(self, rule: RangeRule, part: u8, result: Outcome, value: Option<u64>, reason: Option<&'static str>) {
        self.push_check(rule, part, result, value, reason, None, None);
    }

    fn range_predicate(self, visit: NativeRangeVisit) {
        let (rule, part, result, value, reason, predicate) = visit.into_parts();
        self.push_check(rule, part, result, value, reason, None, Some(predicate));
    }

    fn record_predicate(self, rule: RangeRule, part: u8, result: Outcome, value: Option<u64>,
        reason: Option<&'static str>, predicate: PredicateVisit,
    ) {
        // A replay observer may describe a branch it measured, but only
        // the native range producer can supply a deciding branch visit.
        let predicate = match predicate {
            PredicateVisit::Branch { id, edge } | PredicateVisit::StorageBinding { id, edge } => PredicateVisit::Probe { id, edge },
            other => other,
        };
        self.push_check(rule, part, result, value, reason, None, Some(predicate));
    }

    fn record_location(self, predicate: NativePredicate, rule: RangeRule, part: u8, result: Outcome,
        value: Option<u64>, reason: Option<&'static str>,
    ) {
        self.push_check(rule, part, result, value, reason, Some(predicate), None);
    }

    fn writer(self, blocked: bool, range: GuestRange, book: Option<BookRef<'_>>, blanket: bool) {
        self.exact(RangeRule::GuestWriter, !blocked, Some(range.base));
        if !blocked { return; }
        let mut sources = std::collections::BTreeSet::new();
        if let Some(BookRef::Plain(book)) = book {
            let end = range.base.saturating_add(range.len);
            for &(base, limit, writer, _) in &book.log {
                if base < end && range.base < limit {
                    let overlap = range.base.max(base);
                    sources.insert(Blocker { source: "unrun_writer", writer: (writer != Unrun::NO_CMD).then_some(writer),
                        base: overlap, len: end.min(limit) - overlap, epoch: self.epoch });
                }
            }
            if blanket && book.unknown != 0 {
                for &writer in &book.unknown_cmds {
                    sources.insert(Blocker { source: "writer_extent_unknown", writer: Some(writer), base: range.base, len: range.len, epoch: self.epoch });
                }
                if book.unknown > book.unknown_cmds.len() as u64 {
                    sources.insert(Blocker { source: "writer_log_incomplete", writer: None, base: range.base, len: range.len, epoch: self.epoch });
                }
            }
        }
        if sources.is_empty() {
            sources.insert(Blocker { source: "writer_occurrence_unavailable", writer: None, base: range.base, len: range.len, epoch: self.epoch });
        }
        let mut scope = self.scope.borrow_mut();
        if let Some(check) = scope.checks.get_mut(&self.at).and_then(|checks| checks.last_mut()) {
            check.blockers = sources.into_iter().collect();
        }
    }

    fn assumed_contents(self, pass: bool, address: u64) {
        let mut scope = self.scope.borrow_mut();
        let checks = scope.checks.entry(self.at).or_default();
        let blockers = checks.last().filter(|c| c.rule == Rule::Range(RangeRule::GuestWriter)).map(|c| c.blockers.clone()).unwrap_or_default();
        checks.push(super::Check {
            rule: Rule::Range(RangeRule::GuestContents), predicate: None, part: 0, value: Some(address), reason: None,
            outcome: Outcome::Assumed { pass, proof: "skipped_writers_leave_this_dword_unchanged" },
            guard: Default::default(), range_guard: self.context.get(), assumption: self.assumption.get(), site: Some(self.visit_site()), range_native: None, blockers,
            translation_native: None, compute_native: None, image_native: None, native: None, records: None, native_copy_predicate: false,
            #[cfg(test)]
            native_predicate: false,
        });
    }
}

#[cfg(test)]
pub(super) fn audit_replay<'a>(
    capture: u64, expected: &'a [rdna::seal::Input], batches: impl IntoIterator<Item = &'a rdna::seal::WitnessBatch>,
    recording_gaps: std::collections::BTreeMap<rdna::seal::RowKey<'a>, Vec<String>>,
) -> Result<crate::seal_audit::Audit, String> {
    use crate::seal_audit::{self, AuditMode, Proofs};
    use rdna::seal::registry::{self, Entry};
    use std::sync::OnceLock;
    static ENTRIES: OnceLock<Result<Vec<Entry<'static>>, String>> = OnceLock::new();
    let rows = seal_audit::catalogues::parse("wifrange", include_str!("../catalogue/wifrange.tsv"))?;
    let entries = ENTRIES.get_or_init(|| registry::parse("wifrange", include_str!("../catalogue/wifrange.seal.tsv")))
        .as_ref().map_err(Clone::clone)?;
    seal_audit::verify_with_recording_gaps(rows, entries, batches, AuditMode::Replay { capture, expected },
        &Proofs::default(), recording_gaps)
}

/// The range seal audit as a running fold (fixm4mem3): the same catalogue audit as `audit_replay`, fed
/// each command's batches at its end.
pub(super) fn replay_fold(capture: u64) -> Result<crate::seal_audit::verify_fold::VerifyFold<'static>, String> {
    use crate::seal_audit::{self, AuditMode, Proofs};
    use rdna::seal::registry::{self, Entry};
    use std::sync::OnceLock;
    static ENTRIES: OnceLock<Result<Vec<Entry<'static>>, String>> = OnceLock::new();
    let rows = seal_audit::catalogues::parse("wifrange", include_str!("../catalogue/wifrange.tsv"))?;
    let entries = ENTRIES.get_or_init(|| registry::parse("wifrange", include_str!("../catalogue/wifrange.seal.tsv")))
        .as_ref().map_err(Clone::clone)?;
    seal_audit::verify_fold::VerifyFold::new(rows, entries, AuditMode::Replay { capture, expected: &[] }, &Proofs::default())
}

pub(in crate::gpu::native_frame) fn replay_row(owner: &'static str, check: &'static str) -> rdna::seal::RowKey<'static> {
    use std::{collections::BTreeMap, sync::OnceLock};
    type Key = (&'static str, &'static str);
    static ROWS: OnceLock<BTreeMap<Key, rdna::seal::RowKey<'static>>> = OnceLock::new();
    ROWS.get_or_init(|| {
        crate::seal_audit::catalogues::parse("wifrange", include_str!("../catalogue/wifrange.tsv"))
            .expect("range catalogue")
            .into_iter().map(|row| ((row.key.owner, row.key.check), row.key)).collect()
    })[&(owner, check)]
}

pub(in crate::gpu) fn command_evaluation(
    batch: &mut rdna::seal::WitnessBatch, input: rdna::seal::Input,
) -> rdna::seal::Evaluation<'_, rdna::seal::On> {
    use std::{collections::BTreeMap, sync::OnceLock};
    use rdna::seal::{CommandRows, Evaluation, RowKey};
    static COHORTS: OnceLock<BTreeMap<RowKey<'static>, CommandRows>> = OnceLock::new();
    let cohorts = COHORTS.get_or_init(|| {
        let entries = rdna::seal::registry::parse("wifrange", include_str!("../catalogue/wifrange.seal.tsv"))
            .expect("range seal crosswalk");
        let mut consumers = BTreeMap::<_, Vec<_>>::new();
        for entry in &entries {
            consumers.entry(entry.binding.consumption).or_default().push(entry);
        }
        let mut cohorts = BTreeMap::<_, CommandRows>::new();
        for group in consumers.values() {
            for root in group {
                let rows = cohorts.entry(root.row).or_default();
                for entry in group {
                    if entry.row == root.row || !group.iter().any(|other|
                        other.row != entry.row && other.binding.branch == entry.binding.branch)
                    {
                        rows.insert(entry.binding.branch, entry.row);
                    }
                }
            }
        }
        cohorts
    });
    match cohorts.get(&input.row) {
        Some(rows) => Evaluation::begin_command(batch, input, rows),
        None => Evaluation::begin(batch, || input),
    }
}

pub(super) fn registered_event(witness: &rdna::seal::DecisiveWitness, input: &rdna::seal::Input) -> bool {
    use std::{collections::BTreeSet, sync::OnceLock};
    type Key = (rdna::seal::RowKey<'static>, &'static str, &'static str);
    static ROWS: OnceLock<BTreeSet<Key>> = OnceLock::new();
    ROWS.get_or_init(|| {
        rdna::seal::registry::parse("wifrange", include_str!("../catalogue/wifrange.seal.tsv"))
            .expect("range seal crosswalk").into_iter()
            .map(|entry| (entry.row, entry.binding.predicate, entry.binding.branch)).collect()
    }).contains(&(input.row, witness.predicate(), witness.branch()))
}

fn replay_predicate_row(predicate: &'static str) -> Option<rdna::seal::RowKey<'static>> {
    use std::{collections::BTreeMap, sync::OnceLock};
    use rdna::seal::RowKey;
    static ROWS: OnceLock<BTreeMap<&'static str, Option<RowKey<'static>>>> = OnceLock::new();
    let rows = ROWS.get_or_init(|| {
        let mut rows = BTreeMap::new();
        for entry in rdna::seal::registry::parse("wifrange", include_str!("../catalogue/wifrange.seal.tsv"))
            .expect("range seal crosswalk") {
            rows.entry(entry.binding.predicate)
                .and_modify(|row| {
                    if *row != Some(entry.row) {
                        *row = None;
                    }
                })
                .or_insert(Some(entry.row));
        }
        rows
    });
    rows.get(predicate).copied().flatten()
}

impl Capture<'_> {
    fn push_check(&self, rule: RangeRule, part: u8, outcome: Outcome, value: Option<u64>,
        reason: Option<&'static str>, native_predicate: Option<NativePredicate>, predicate: Option<PredicateVisit>,
    ) {
        let outcome = match (self.taint.get(), outcome) {
            (Some(source), Outcome::Exact(pass)) => Outcome::TaintedPredicate { pass, source },
            (_, outcome) => outcome,
        };
        self.scope.borrow_mut().checks.entry(self.at).or_default().push(super::Check {
            rule: Rule::Range(rule), part, outcome, value, reason, range_native: native_predicate, predicate,
            translation_native: None, compute_native: None, image_native: None, native: None, records: None, native_copy_predicate: false,
            #[cfg(test)]
            native_predicate: false,
            guard: Default::default(), range_guard: self.context.get(), assumption: self.assumption.get(), site: Some(self.visit_site()),
            blockers: Vec::new(),
        });
    }
}
