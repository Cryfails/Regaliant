//! Native operand fixtures for the fixrangea owner rows.

use crate::gpu::{
    desc::{Tsharp, Vsharp},
    native_frame::{
        bindless, compute::{self, GuestRange}, compute_tests::seam_consumer::with_table_witness_dispatch,
        fmtbuf, guest::GuestReader, images::{self, vkformat},
        issue::{arena::{PageVersions, RangeSet}, seam::{BookRef, ImageUses, Unrun}},
        ranges::{self, RecordedBindings, TableBackings}, resolve::{Chain, Op}, regs::Space,
    },
};
use crate::seal_audit::{self, Row};
use rdna::{
    analysis::{BackingReach, Plan, Prov, Ptr, ResKind, Resource},
    seal::{Evaluation, Input, Occurrence, On, Provenance, Run, WitnessBatch, WriterInput},
    translate::{self, ImageDim, NumClass, ResSpec, fmtplan::TexelAccess},
};
use std::{cell::RefCell, sync::OnceLock};
use super::witnesses::{Memory, WORDS};

fn roster() -> &'static [Row<'static>] {
    static ROSTER: OnceLock<Vec<Row<'static>>> = OnceLock::new();
    ROSTER.get_or_init(|| seal_audit::catalogues::parse(
        "wifrange", include_str!("../../catalogue/wifrange.tsv"),
    ).unwrap())
}

fn exercise<'a>(
    batch: &'a mut WitnessBatch, owner: &str, check: &str, class: &'static str,
    domain: &'static str, preserved: &'static str, command: u64,
) -> Evaluation<'a, On> {
    let row = roster().iter().find(|row| row.key.owner == owner && row.key.check == check)
        .unwrap_or_else(|| panic!("unregistered fixture {owner} {check}"));
    let provenance = match row.kinds {
        "V" => Provenance::Varied { domain, representative: class, preserved },
        "P" => Provenance::Premise { missing: domain, preserved },
        "E" => Provenance::Exact { facts: preserved },
        kind => panic!("fixture needs a real writer or device provider for {kind}"),
    };
    Evaluation::<On>::begin(batch, || Input {
        row: row.key,
        scenario: "native",
        class,
        occurrence: Occurrence { command, version: 0, generation: 0 },
        run: Run::Fixture,
        provenance,
        device_offer: 0,
        specialization: "range fixture",
    })
}

const MIPS_PREMISES: &str = "Any BASE_LEVEL, LAST_LEVEL and MAX_MIP (four bits each) of a non-multisampled T# of any width, height and depth.";
const SELECT_PREMISES: &str = "Any four three-bit DST_SEL selectors of a T#.";
const DOMAIN_CLASSES: &[(&str, &str)] = &[("native", "accepted")];

/// The two rules covdesc2t2 made total: every mip range has a view (`images::effective_mips`) and every DST_SEL selector has a component (`images::swizzle_of`).
fn mips_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    classes == DOMAIN_CLASSES && premises == MIPS_PREMISES
        && (0..16u32).all(|base| (0..16u32).all(|last| (0..16u32).all(|max| {
            [1u32, 2, 3, 5, 64, 1000, 16384].into_iter().all(|longest| images::mips_have_a_view(base, last, max, longest))
        })))
}

fn select_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    classes == DOMAIN_CLASSES && premises == SELECT_PREMISES && (0..=0xfffu16).all(|selector| images::swizzle_of(selector).is_some())
}

pub(crate) fn domains() -> Vec<seal_audit::DomainProof<'static>> {
    let proof = |check: &str, predicate, branch, source, premises, exclusion, test, executable| {
        let row = roster().iter().find(|row| row.key.check == check).unwrap_or_else(|| panic!("unregistered domain row {check}")).key;
        seal_audit::DomainProof {
            row, direction: seal_audit::Direction::PassesForAll, predicate, branch, source, premises, classes: DOMAIN_CLASSES, exclusion, test,
            executable, earlier_stop: None, stop_inputs: &[],
        }
    };
    vec![
        proof("descriptor.tsharp.mips", "descriptor.tsharp.mips", "range.tsharp.mips.accept", "AMD RDNA2 ISA §8.2.6 Tables 45 and 47; Mesa gfx10-rsrc", MIPS_PREMISES,
            "every level range is clamped into the chain the size allows (`effective_mips`): no field value has no view", "wifrange_covdesc2t2_mips_domain", mips_domain as fn(&[(&str, &str)], &str) -> bool),
        proof("texture.component_select", "texture.component_select", "range.tsharp.components.mapped", "AMD RDNA2 ISA §8.2.6 Table 45; native component mapping", SELECT_PREMISES,
            "DST_SEL 3 (SQ_SEL_RESERVED_1) is read as ONE, so all eight values of each selector have a component", "wifrange_covdesc2t2_select_domain", select_domain as fn(&[(&str, &str)], &str) -> bool),
    ]
}

#[test]
fn wifrange_covdesc2t2_mips_domain() {
    assert!(mips_domain(DOMAIN_CLASSES, MIPS_PREMISES));
    assert!(!mips_domain(&[], MIPS_PREMISES));
    assert!(!mips_domain(DOMAIN_CLASSES, "Any width."));
}

#[test]
fn wifrange_covdesc2t2_select_domain() {
    assert!(select_domain(DOMAIN_CLASSES, SELECT_PREMISES));
    assert!(!select_domain(&[], SELECT_PREMISES));
    assert!(!select_domain(DOMAIN_CLASSES, "Any selector."));
}

fn class(accepts: bool) -> &'static str {
    if accepts { "accepted" } else { "refused" }
}

fn words_of_texture(ty: u32, format: u32, width: u32, height: u32) -> [u32; 8] {
    [1, (format << 20) | (((width - 1) & 3) << 30),
        ((width - 1) >> 2) | ((height - 1) << 14), (ty << 28) | 0xfac, 0, 0, 0, 0]
}

fn texture_guards(batch: &mut WitnessBatch) {
    use ash::vk::{Format as F, FormatFeatureFlags as Features};
    let mut sequence = 0;
    let mut texture = |field: &str, accepts, words: [u32; 8], uses: ImageUses, storage,
                       domain, resolve: &dyn Fn(u16) -> Result<vkformat::NativeFormat, &'static str>| {
        let check = format!("descriptor.tsharp.{field}");
        let mut evaluation = exercise(batch, "images/tsharp.rs::texture_spec_mapped", &check,
            class(accepts), domain, "other descriptor words and effective use", sequence);
        sequence += 1;
        let summary = |spec: images::TextureSpec| (spec.format, spec.dim, spec.levels, spec.layers, spec.samples);
        let observed = images::texture_spec_evaluated(&words, false, false, storage, uses, resolve, &mut evaluation);
        let unchanged = images::texture_spec_evaluated(&words, false, false, storage, uses, resolve, &mut Evaluation::off());
        assert_eq!(observed.map(summary), unchanged.map(summary), "{field}: {words:08x?}");
    };
    let basic = words_of_texture(9, 56, 64, 64);
    let uses = ImageUses::default();
    let resolve = vkformat::resolve;

    // Each field is a mask. Each single set bit and the all-clear mask cover
    // their OR, under the linear-pitch and DCC guard combinations.
    for (dw, bits) in [
        (1, 1 << 29), (2, 0x7000_3000), (3, 0x0e00_0000), (4, 0xe000_c000),
        (5, 0xf), (6, 0xffff_fc00 & !images::DCC_ENABLE), (7, u32::MAX),
    ] {
        for enabled in [false, true] {
            for mask in std::iter::once(0).chain((0..32).map(|i| 1 << i).filter(|bit| bits & bit != 0)) {
                let mut words = basic;
                words[6] |= if enabled { images::DCC_ENABLE } else { 0 };
                words[dw] |= mask;
                let hidden_by_dcc = enabled && (dw == 7 || dw == 6 && mask & !0x7fff != 0);
                texture("unmapped_bits", mask == 0 || hidden_by_dcc, words, uses, false,
                    "Table 45 unread masks crossed with DCC", &resolve);
            }
        }
    }
    for base in [0, 1, u64::from(u32::MAX), 1 << 32, (1 << 40) - 1] {
        let mut words = basic;
        words[0] = base as u32;
        words[1] |= (base >> 32) as u32;
        texture("base", base != 0, words, uses, false, "40-bit base split at zero", &resolve);
    }
    for ty in 0..16 {
        for (depth, base) in [(1, 0), (5, 0), (6, 0), (7, 0), (12, 0), (8191, 8185), (8192, 8191), (1, 8191)] {
            let mut words = words_of_texture(ty, 56, 64, 64);
            words[4] = (depth - 1) | (base << 16);
            let legal = matches!(ty, 9 | 10 | 13..=15) ||
                ty == 11 && depth > base && (depth - base) % 6 == 0;
            texture("type", legal, words, uses, false, "all 4-bit types and remaining cube slices modulo six", &resolve);
        }
    }
    let all_features = |_: F| Features::from_raw(!0);
    let no_features = |_: F| Features::empty();
    for features in [&all_features as &dyn Fn(F) -> Features, &no_features] {
        for maintenance5 in [false, true] {
            for core_4444 in [false, true] {
                let report = vkformat::DeviceOffer { maintenance5, core_4444, features };
                let resolve = |id| vkformat::resolve_with(id, &report);
                for format in 0..512 {
                    texture("format", resolve(format as u16).is_ok(), words_of_texture(9, format, 64, 64),
                        uses, false, "all 512 format encodings under fixed complete and withheld device reports", &resolve);
                }
            }
        }
    }
    for (format, block) in [(56, false), (169, true)] {
        for mode in [0, 5] {
            for code in [0, 1, 62, 63, 64, 65, 126, 127, 128, 255, 511, 8191, 8192, 16383] {
                let mut words = words_of_texture(9, format, 64, 64);
                words[3] |= mode << 20;
                words[4] = if mode == 0 { code } else { code & 8191 };
                let pitch = code + 1;
                // RGBA8 rows have four bytes per texel. BC1 rows have
                // eight bytes per block of four texels. Both require 256 bytes.
                let aligned = if block { pitch % 128 == 0 } else { pitch % 64 == 0 };
                let legal = mode != 0 || code == 0 || pitch < 64 || aligned;
                texture("pitch", legal, words, uses, false, "linear pitch vs width and row-byte residue, block and element routes", &resolve);
            }
        }
    }
    for ty in [14, 15] {
        for base in 0..16 {
            for last in 0..16 {
                for max in 0..16 {
                    let mut words = words_of_texture(ty, 56, 64, 64);
                    words[3] |= base << 12 | last << 16;
                    words[5] = max << 4;
                    texture("samples", base == 0 && (1..=3).contains(&last) && max == last, words, uses, false,
                        "BASE_LEVEL, LAST_LEVEL and MAX_MIP of both MSAA types, every 4-bit tuple", &resolve);
                }
            }
        }
        // A storage binding of a format with a multisampled storage form (a plain texel of 1, 2, 4, 8 or 16 bytes: 56 is 8_8_8_8) and of two
        // without (74 is a 12-byte texel, 181 a block-compressed format); a sampled binding of any format.
        for (storage, code, form) in [(false, 56, true), (true, 56, true), (true, 74, false), (true, 181, false)] {
            let mut words = words_of_texture(ty, code, 64, 64);
            words[3] |= 2 << 16;
            words[5] = 2 << 4;
            texture("msaa_storage", !storage || form, words, uses, storage,
                "MSAA descriptor used as a storage binding", &resolve);
        }
    }
    for storage in [false, true] {
        for base in 0..16 {
            for last in 0..16 {
                for max in 0..16 {
                    let mut words = basic;
                    words[3] |= base << 12 | last << 16;
                    words[5] = max << 4;
                    // Every tuple has a view inside the chain the size allows (`images::effective_mips`, covdesc2t2 R8b): the rule accepts all of them.
                    texture("mips", true, words, uses, storage,
                        "every 4-bit level tuple crossed with sampled and single-level storage views at a fixed size", &resolve);
                }
            }
        }
    }
    for array_form in [false, true] {
        for plain_form in [false, true] {
            let uses = ImageUses { array_form, plain_form, ..uses };
            texture("forms", !(array_form && plain_form), basic, uses, false,
                "one 2D image is required for both shader use forms", &resolve);
        }
    }
    for mode in 0..32 {
        let mut words = words_of_texture(10, 56, 16, 16);
        words[3] |= mode << 20;
        texture("volume_mode", matches!(mode, 5 | 9 | 17 | 21 | 24 | 25 | 26 | 27), words, uses, false,
            "every five-bit surface mode of a 3D descriptor", &resolve);
    }
    for (format, legal) in [(56, true), (169, false)] {
        let mut words = words_of_texture(10, format, 16, 16);
        words[3] |= 5 << 20;
        texture("volume_format", legal, words, uses, false,
            "block-compressed and ordinary mapped 3D formats", &resolve);
    }

    for encoding in 0..512u16 {
        let native = vkformat::preferred(encoding);
        let class = match (native.is_ok(), encoding) {
            (false, _) => "unmapped",
            (true, 44 | 45 | 48 | 49 | 51 | 55 | 134..=137) => "optional",
            (true, _) => "base",
        };
        let mut evaluation = exercise(batch, "images/tsharp.rs::texture_spec_mapped", "descriptor.tsharp.format_encoding",
            class, "all nine-bit format encodings", "the candidate family before consulting the device offer", encoding.into());
        assert_eq!(vkformat::preferred_evaluated(encoding, &mut evaluation), native);
    }
    for selector in 0..=0xfff {
        // Every 3-bit selector has a component (covdesc2t2 R5b: 3 is read as ONE, `images::swizzle_of`).
        let accepts = true;
        let mut evaluation = exercise(batch, "images/tsharp.rs::swizzle_of", "texture.component_select",
            class(accepts), "all four 3-bit DST_SEL fields", "the mapping applies to the whole sampled view", selector.into());
        assert_eq!(images::swizzle_of_evaluated(selector, &mut evaluation).is_some(), accepts);
        assert_eq!(images::swizzle_of(selector).is_some(), accepts);
    }
}

fn buffer_formats(batch: &mut WitnessBatch) {
    use crate::gpu::desc::{V_TYPE_NOT_BUFFER, V_WORDS_UNMAPPED};
    for ty in 0..4 {
        for bits in 0..8 {
            let reserved = ((bits & 3) << 19) | (((bits >> 2) & 1) << 25);
            let v = Vsharp::decode(&[0, 0, 0, ty << 30 | reserved]);
            let want = if ty != 0 { Err(V_TYPE_NOT_BUFFER) } else if reserved != 0 { Err(V_WORDS_UNMAPPED) } else { Ok(()) };
            for (row, accepts) in [("descriptor.vsharp.type", ty == 0), ("descriptor.vsharp.unmapped_bits", reserved == 0)] {
                if ty != 0 && row == "descriptor.vsharp.unmapped_bits" { continue; }
                let mut evaluation = exercise(batch, "fmtbuf.rs::v_sharp_fields", row, class(accepts),
                    "all TYPE encodings and all combinations of three unlisted bits, in native order",
                    "the remaining Table 37 fields", u64::from(v.raw[3]));
                assert_eq!(fmtbuf::v_sharp_fields_evaluated(&v, &mut evaluation), want);
                assert_eq!(fmtbuf::v_sharp_fields(&v), want);
            }
        }
    }
    for format in 0..128 {
        let expected = fmtbuf::map_used(format, fmtbuf::IDENTITY, 4);
        let mut evaluation = exercise(batch, "fmtbuf.rs::map_used", "descriptor.vsharp.format", class(expected.is_ok()),
            "all 128 V# format encodings", "identity select and all four components", format.into());
        assert_eq!(fmtbuf::map_used_evaluated(format, fmtbuf::IDENTITY, 4, &mut evaluation), expected);
    }

    let v = Vsharp::decode(&[0, 4 << 16, 32, (60 << 12) | 0xfac]);
    let access = TexelAccess {
        pc: 0, res: 0, store: false, class: NumClass::Any, comps: 4, idxen: true,
        offset: 0, dynamic: false, own_format: None,
    };
    for (i, (rule, accepts, offered, offset, len)) in [
        ("format_offer", true, true, 0, 128),
        ("format_offer", false, false, 0, 128),
        ("offset_alignment", true, true, 4, 124),
        ("offset_alignment", false, true, 1, 128),
        ("element_limit", true, true, 4, 124),
        ("element_limit", false, true, 4, 128),
    ].into_iter().enumerate() {
        let l = fmtbuf::Limits { max_texel_elements: 32, ..fmtbuf::Limits::GUARANTEED };
        let check = format!("binding.texel.{rule}");
        let mut evaluation = exercise(batch, "fmtbuf.rs::texel_view_with_watch", &check, class(accepts),
            "alignment residues and element count at and above the device cut", "effective uniform texel usage under the given device report", i as u64);
        let have = fmtbuf::texel_view_evaluated(&l, &|_, _| offered, &v, &[&access], NumClass::Any, false, 4, len, offset,
            |_| {}, (), &mut evaluation);
        let unchanged = fmtbuf::texel_view(&l, &|_, _| offered, &v, &[&access], NumClass::Any, false, 4, len, offset);
        assert_eq!(format!("{have:?}"), format!("{unchanged:?}"));
    }
    for binding in 0..=translate::BINDLESS_BINDINGS {
        for storage in [None, Some(false), Some(true)] {
            let kinds = [NumClass::Float, NumClass::Uint, NumClass::Sint];
            let sampled = kinds.iter().any(|&k| binding == translate::bindless_sampled_binding(translate::BINDLESS_DIM_TEXEL, k));
            let writable = kinds.iter().any(|&k| binding == translate::bindless_storage_binding(translate::BINDLESS_DIM_TEXEL, k));
            let accepts = (sampled && storage != Some(true)) || (writable && storage != Some(false));
            let mut evaluation = exercise(batch, "bindless.rs::observe_texel_registration", "binding.register.kind", class(accepts),
                "", "exact binding number and sampled or storage descriptor kind", binding.into());
            assert_eq!(bindless::texel_kind_evaluated(binding, storage, &mut evaluation), accepts);
        }
    }
}

fn resource(kind: ResKind, dwords: Vec<Prov>) -> Resource {
    Resource {
        kind, dwords, written: false, read: true, formatted: false, atomic: false,
        table: (kind == ResKind::ImageTable).then_some(4), extent: None, proven_extent: None,
        proven_index: 0, proven_voffset: 4, proven_soffset: 0, scalar: true,
    }
}

fn encoded_span(base: u64, bytes: u32) -> Vec<Prov> {
    vec![Prov::Const(base as u32), Prov::Const((base >> 32) as u32), Prov::Const(bytes), Prov::Const(3 << 28)]
}

fn table_source_and_backing(batch: &mut WitnessBatch) {
    let mut memory = Memory::new();
    memory.put(WORDS + 128, &[WORDS as u32, 0]);
    memory.holes.insert(WORDS + 128, "fixture_table_pointer_unproved");
    let stale = RangeSet::default();
    let lax = RefCell::default();

    let mut drive = |owner, row, cl, domain, mut table: Resource, base, grid, backing, expect| {
        let uncopied = row == "table.source.no_substitution" && cl == "refused";
        let guest = GuestReader::<true, _> { arena: &memory, stale: &stale, unrun: None, blanket: false,
            log: None, sub: None, lax: uncopied.then_some(&lax), watch: () };
        table.table = Some(4);
        let mut plan = Plan { resources: vec![table], ..Default::default() };
        if let Some(residue) = grid {
            plan.table_grids.insert(4, residue);
        }
        if let Some(bytes) = backing {
            plan.resources.push(resource(ResKind::Buffer, encoded_span(WORDS, bytes)));
            plan.table_siblings.push((1, BackingReach::End(0)));
            plan.table_backings.push((0, 1, 0));
        }
        let bindings = RecordedBindings::new(&plan);
        let mut evaluation = exercise(batch, owner, row, cl, domain,
            "resolved table pointer and independently established inputs", 0);
        let actual = compute::table_source_evaluated(&guest, &plan, 0, &bindings, &[], base, &mut (), &mut evaluation);
        assert_eq!(actual.as_ref().map(|s| s.entries).map_err(|e| e.verdict), expect, "{row} {cl}");
        drop(evaluation);
        lax.borrow_mut().clear();
        let unchanged = compute::table_source(&guest, &plan, 0, &bindings, &[], base, &mut ());
        assert_eq!(unchanged.as_ref().map(|s| s.entries).map_err(|e| e.verdict), expect);
        lax.borrow_mut().clear();
    };

    use compute::refusal as R;
    let owner = "compute.rs::prove_table_source";
    let ptr = || resource(ResKind::ImageTable, vec![Prov::Const(WORDS as u32), Prov::Const(0)]);
    let shader = |bytes| Resource { proven_extent: Some(bytes), ..ptr() };
    let view = |bytes| resource(ResKind::ImageTable, encoded_span(WORDS, bytes));
    for (dwords, cl) in [(0,"unsupported"), (1,"unsupported"), (2,"pointer"), (3,"unsupported"), (4,"descriptor"), (5,"unsupported"), (8,"unsupported")] {
        let table = match dwords {
            2 => shader(32),
            4 => view(32),
            _ => resource(ResKind::ImageTable, vec![Prov::Const(0); dwords]),
        };
        drive(owner, "table.source.form", cl, "missing or supported table source provenance form", table,
            0, Some(0), None, if matches!(dwords, 2 | 4) { Ok(1) } else { Err(R::IMAGE_TABLE_EXTENT) });
    }
    for bias in [0, 1, 2, u32::MAX] {
        let base = ranges::GUEST_END - 1;
        let ptr = Ptr::Pc(0);
        let table = Resource { dwords: vec![Prov::PtrLo(ptr.clone(), bias), Prov::PtrHi(ptr, bias)], ..shader(32) };
        // The biased-address guard precedes the independent guest span check.
        drive(owner, "table.source.pointer", class(bias == 0), "48-bit resolved base plus a u32 bias, split below the guest end",
            table, base, Some(0), None, Err(R::IMAGE_TABLE_EXTENT));
    }
    for written in [false, true] {
        drive(owner, "table.source.written", class(!written), "whether the resource is proven read-only",
            Resource { written, ..view(32) }, 0, Some(0), None, if written { Err(R::IMAGE_TABLE_WRITTEN) } else { Ok(1) });
    }
    for substituted in [false, true] {
        let table = if substituted {
            Resource { dwords: vec![Prov::Mem(Ptr::Pc(WORDS + 128), 0), Prov::Const(0)], ..shader(32) }
        } else { shader(32) };
        drive(owner, "table.source.no_substitution", class(!substituted), "whether resolving source words required substitution",
            table, 0, Some(0), None, if substituted { Err(R::IMAGE_TABLE_EXTENT) } else { Ok(1) });
    }
    for row in ["table.source.extent", "table.source.proof"] {
        for (table, backing, result) in [
            (ptr(), None, Err(R::IMAGE_TABLE_EXTENT)), (shader(32), None, Ok(1)),
            (view(32), None, Ok(1)), (ptr(), Some(32), Ok(1)),
        ] {
            drive(owner, row, class(result.is_ok()), "finite descriptor, backing resource or shader extent, or no proof",
                table.clone(), 0, Some(0), backing, result);
            if row == "table.source.proof" {
                drive("compute/survey.rs::observe_table_rows", row, class(result.is_ok()),
                    "an established source span before any row is read", table, 0, Some(0), backing, result);
            }
        }
    }

    let over = 32 * (translate::IMAGE_TABLE_MAX + 1);
    for grid in 0..32 {
        for bytes in [0, 31, 32, 31 + u32::from(grid), 32 + u32::from(grid), over + u32::from(grid) - 1, over + u32::from(grid), u32::MAX] {
            let remaining = bytes.saturating_sub(u32::from(grid));
            let result = match remaining / 32 {
                0 => Err(R::IMAGE_TABLE_EMPTY),
                n if n > translate::IMAGE_TABLE_MAX => Err(R::IMAGE_TABLE_OVER),
                n => Ok(u64::from(n)),
            };
            drive(owner, "table.source.nonempty", class(remaining >= 32),
                "declared and remaining byte counts below, at and above a 32-byte row under every residue",
                view(bytes), 0, Some(grid), None, result);
            if remaining >= 32 {
                drive(owner, "table.source.capacity", class(result.is_ok()),
                    "complete row count at the translator capacity and the first full excess row",
                    view(bytes), 0, Some(grid), None, result);
            }
        }
        for offered in [None, Some(grid)] {
            drive(owner, "table.source.grid", class(offered.is_some()), "whether the shader analysis proved a residue",
                view(64), 0, offered, None, if offered.is_none() { Err(R::IMAGE_TABLE_GRID) } else { Ok(u64::from((64 - u32::from(grid)) / 32)) });
        }
        let remaining = 64 - u32::from(grid);
        for reach in [0, 31, 32, remaining, remaining + 1, u32::MAX] {
            let expected = if reach > remaining { Err(R::IMAGE_TABLE_OUTSIDE_BINDING) }
                else if reach < 32 { Err(R::IMAGE_TABLE_EMPTY) }
                else { Ok(u64::from(reach / 32)) };
            drive(owner, "table.source.inside_binding", class(reach <= remaining),
                "unsigned shader reach cut by the remaining view, for each table residue",
                shader(reach), 0, Some(grid), Some(64), expected);
        }
    }

    let guest = GuestReader::<false> { arena: &memory, stale: &stale, unrun: None, blanket: false, log: None, sub: None, lax: None, watch: () };
    for residue in 0..32u8 {
        for declared in [false, true] {
            let fit = u32::MAX - u32::from(residue);
            for bias in [0, fit, fit.saturating_add(1)] {
                let mut plan = Plan {
                    resources: vec![shader(32), resource(ResKind::Buffer, if declared { encoded_span(WORDS, 96) } else { Vec::new() })],
                    ..Default::default()
                };
                plan.table_grids.insert(4, residue);
                plan.table_siblings.push((1, BackingReach::End(0)));
                plan.table_backings.push((0, 1, bias));
                let bindings = RecordedBindings::new(&plan);
                let source = compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ()).unwrap();
                let owner = "compute.rs::TableSource::include_backing";
                let mut evaluation = exercise(batch, owner, "table.backing.residue_bias", class(bias <= fit),
                    "all five-bit residues with u32 bias below, at and above the checked sum cut", "the sibling identity and source proof",
                    bias.into());
                source.include_backing_evaluated(&mut TableBackings::new(&plan), &plan, 0, (), &mut evaluation);
                drop(evaluation);
                if bias == 0 {
                    let mut evaluation = exercise(batch, owner, "table.backing.declared_view", class(declared),
                        "independent scalar backing declaration may be absent", "the analysed table extent from shader reach", residue.into());
                    source.include_backing_evaluated(&mut TableBackings::new(&plan), &plan, 0, (), &mut evaluation);
                }
            }
        }
    }
}

fn compute_ranges(batch: &mut WitnessBatch) {
    let r = Resource { scalar: false, ..resource(ResKind::Buffer, Vec::new()) };
    let v = Vsharp::decode(&[0, (1 << 31) | (4 << 16), 0, 3 << 28]);
    for addressed in [false, true] {
        for wave64 in [false, true] {
            let mut evaluation = exercise(batch, "compute.rs::buffer_range", "descriptor.vsharp.swizzled_addressed",
                class(addressed), "selected translation has a device-address path", "swizzled vector descriptor and wave mode", 0);
            assert_eq!(compute::buffer_range_ranges(&v, &r, addressed, wave64, (), &mut evaluation),
                if addressed { Ok(Some(0)) } else { Err(fmtbuf::refusal::SWIZZLED_ADDRESSING) });
        }
    }
    for depth in 0..=rdna::kernels::RESOLVE_MAX_OPS + 1 {
        for offset in [0, u64::from(u32::MAX), 1 << 32, u64::MAX] {
            let chain = Chain { base: WORDS, ops: vec![Op::Deref32(0); depth] };
            let room = depth < rdna::kernels::RESOLVE_MAX_OPS;
            for (row, accepts, domain) in [
                ("table.read.chain_depth", room, "resolver budget has room for one additional operation"),
                ("table.read.chain_offset", offset < 1 << 32, "offset conversion from a u64 to a u32"),
            ] {
                if !room && row == "table.read.chain_offset" { continue; }
                let mut evaluation = exercise(batch, "compute.rs::read_table", row, class(accepts), domain,
                    "same command pointer chain up to its current prefix", offset);
                assert_eq!(compute::table_chain_word_evaluated(&chain, offset, (), &mut evaluation).is_ok(),
                    room && offset < 1 << 32);
            }
        }
    }
    with_table_witness_dispatch(|compute, _, _, _, _| {
        let mut memory = Memory::new();
        for (rule, accepts, storage, len, mapped) in [
            ("null", true, false, 0, false), ("null", false, true, 0, false),
            ("storage_length", true, true, 1 << 28, true), ("storage_length", false, true, (1 << 28) + 1, true),
            ("shader_length", true, false, u64::from(u32::MAX), true), ("shader_length", false, false, 1 << 32, true),
            ("placement", true, false, 64, true), ("placement", false, false, 64, false),
        ] {
            memory.resident = mapped;
            let check = format!("binding.resource.{rule}");
            let range = GuestRange { base: WORDS, len };
            let mut evaluation = exercise(batch, "compute.rs::SeamCompute::place", &check, class(accepts),
                "length and binding kind, or the arena and null descriptor premise", "valid guest address and earlier native guards", len);
            let have = compute.place_evaluated::<false, _>(&memory, range, storage, None, (), (), &mut evaluation);
            let unchanged = compute.place(&memory, range, storage);
            assert_eq!(have.map(|p| (p.range, p.bias, p.vk_range)).map_err(|w| w.verdict),
                unchanged.map(|p| (p.range, p.bias, p.vk_range)).map_err(|w| w.verdict));
        }
    });
}

fn table_rows(batch: &mut WitnessBatch, expected: &mut Vec<Input>) {
    let mut plan = Plan {
        resources: vec![resource(ResKind::ImageTable, encoded_span(WORDS, 64))],
        ..Default::default()
    };
    plan.table_grids.insert(4, 0);
    let bindings = RecordedBindings::new(&plan);
    let offer = || Some(bindless::TableFacts {
        nonuniform_sampled: true, update_after_bind_sampled: true, max_sampled: 2, max_samplers: 0,
    });
    let first = words_of_texture(9, 56, 1, 1);
    let read_varied = |evaluation: &mut Evaluation<'_, On>, candidate: [u32; 8]| {
        let mut memory = Memory::new();
        memory.put(WORDS, &first);
        memory.put(WORDS + 32, &candidate);
        let stale = RangeSet::default();
        let guest = GuestReader::<true, _> {
            arena: &memory, stale: &stale, unrun: None, blanket: false, log: None, sub: None, lax: None, watch: (),
        };
        let source = compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ()).unwrap();
        let read = compute::read_table_evaluated(&guest, source, false, None, offer, evaluation).unwrap();
        let compute::TableRead::Cpu(rows, unread) = read else { panic!("CPU table") };
        assert!(unread.is_empty());
        rows[1].is_some()
    };
    for format in 0..512u32 {
        let mapped = vkformat::resolve(format as u16).is_ok();
        let mut evaluation = exercise(batch, "compute.rs::read_table", "table.read.row_format", class(mapped),
            "each nine-bit T# format under a held device offer", "prior row dimension, device report and row provenance", format.into());
        assert_eq!(read_varied(&mut evaluation, words_of_texture(9, format, 1, 1)), mapped);
    }
    for ty in 0..16 {
        let matches = ty == 9;
        let words = words_of_texture(ty, 56, 1, 1);
        let mut evaluation = exercise(batch, "compute.rs::read_table", "table.read.row_dimension", class(matches),
            "all T# types compared with the first usable 2D row", "same proven format, existing first row and store", ty.into());
        assert_eq!(read_varied(&mut evaluation, words), matches);
    }
    for dim in [ImageDim::D2, ImageDim::D3] {
        for numeric in [NumClass::Any, NumClass::Float, NumClass::Uint, NumClass::Sint] {
            let wanted = ResSpec::Image { dim, class: numeric, depth: false };
            let t = Tsharp::decode(&first);
            let expected = compute::table_entry_spec(&t, wanted, ());
            let mut evaluation = exercise(batch, "compute.rs::read_table", "table.read.row_spec", class(expected.is_ok()),
                "matching and differing stored dimensions and numeric classes", "the decoded row under the same device offer", 0);
            assert_eq!(compute::table_entry_spec_evaluated(&t, wanted, (), &mut evaluation), expected);
        }
    }

    // The writer travels through the same taint-finish and guest version book
    // as a replay command. A forwarded span may hide a word behind more
    // ordered copies than the CPU reader can resolve.
    for (i, (device, complete, usable)) in [
        (true, true, true), (false, true, true), (false, true, false), (false, false, false),
    ].into_iter().enumerate() {
        let generation = i as u64 + 1;
        let mut writer = Unrun { cmd: generation * 2, run_all: true, ..Default::default() };
        let row_base = WORDS + 32;
        let row_span = GuestRange { base: row_base, len: 32 };
        let clock = PageVersions::default();
        let mut memory = Memory::new();
        let mut stale = RangeSet::default();
        let mut candidate = first;
        if !usable { candidate[0] = 0; }
        memory.put(WORDS, &first);
        memory.put(row_base, &candidate);
        writer.taint.note("fixture_table_writer_tainted", row_base, &[]);
        assert!(writer.taint.finish(writer.cmd));
        writer.note(row_span);
        clock.changed(row_base, row_base + 32);
        if device {
            stale.add(row_base, row_base + 32);
        }
        if !complete {
            // The whole table must have a forwarding source for every word
            // to take the CPU route. Only the final word exceeds its budget.
            for k in 0..8u64 {
                let first_dst = WORDS + 4 * k;
                let first_src = WORDS + 128 + 4 * k;
                memory.put(first_src, &[first[k as usize]]);
                memory.forwarded.insert(first_dst, first_src);
                let dst = row_base + 4 * k;
                let src = row_base + 64 + 4 * k;
                memory.put(src, &[candidate[k as usize]]);
                memory.forwarded.insert(dst, src);
            }
            let mut src = row_base + 64 + 28;
            for _ in 0..4 {
                memory.put(src + 64, &[candidate[7]]);
                memory.forwarded.insert(src, src + 64);
                src += 64;
            }
        }
        let writer_occurrence = Occurrence {
            command: writer.writer(row_span).unwrap(), version: clock.stamp(), generation,
        };
        assert!(clock.unchanged(&[(row_base, 32)], writer_occurrence.version));
        let lax = RefCell::default();
        let guest = GuestReader::<true, _> {
            arena: &memory, stale: &stale, unrun: Some(BookRef::Plain(&writer)),
            blanket: true, log: None, sub: None, lax: Some(&lax), watch: (),
        };
        let mut run = |check: &str, observed: bool, bytes: std::ops::Range<u64>| {
            let row = roster().iter().find(|row| row.key.owner == "compute.rs::read_table" && row.key.check == check).unwrap();
            let input = Input {
                row: row.key, scenario: "native", class: class(observed),
                occurrence: Occurrence { command: writer_occurrence.command + 1, ..writer_occurrence },
                run: Run::Fixture, provenance: Provenance::Tainted(WriterInput {
                    writer: writer_occurrence, bytes, fence_epoch: 0, run: Run::Fixture,
                }), device_offer: 0, specialization: "two-row table bound to its producing writer",
            };
            expected.push(input.clone());
            let source = compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ()).unwrap();
            let mut evaluation = Evaluation::<On>::begin(batch, || input);
            let result = compute::read_table_evaluated(&guest, source, false, None, offer, &mut evaluation).unwrap();
            match result {
                compute::TableRead::Device(rows) => {
                    assert!(device);
                    assert_eq!(rows.len(), 2);
                }
                compute::TableRead::Cpu(rows, unread) => {
                    assert!(!device);
                    assert_eq!(unread.is_empty(), complete);
                    assert_eq!(rows[1].is_some(), usable);
                }
            }
            lax.borrow_mut().clear();
        };
        run("table.read.device", device, row_base..row_base + 32);
        if !device {
            run("table.read.word", complete, row_base + 28..row_base + 32);
            run("table.read.row", complete, row_base..row_base + 32);
            run("table.read.row_usable", usable, row_base..row_base + 32);
        }

        let mut begin = |owner: &str, check: &str, class, bytes| {
            let row = roster().iter().find(|row| row.key.owner == owner && row.key.check == check).unwrap();
            let input = Input {
                row: row.key, scenario: "native", class,
                occurrence: Occurrence { command: writer_occurrence.command + 1, ..writer_occurrence },
                run: Run::Fixture, provenance: Provenance::Tainted(WriterInput {
                    writer: writer_occurrence, bytes, fence_epoch: 0, run: Run::Fixture,
                }), device_offer: 0, specialization: "dispatch reads a word written by the versioned table writer",
            };
            expected.push(input.clone());
            input
        };
        if !device {
            for owner in ["compute/survey.rs::survey_resources", "stagedecode.rs::NativeStages::resolve"] {
                let supplied = begin(owner, "binding.resource.word", class(complete), row_base + 28..row_base + 32);
                let mut evaluation = Evaluation::<On>::begin(batch, || supplied);
                let source = Prov::Mem(Ptr::Pc(row_base), 28);
                let word = compute::resource_word_evaluated(|| guest.chain_prov(&source, &[], 0), &mut evaluation);
                assert_eq!(word.is_ok(), complete);
            }
        }
        let mut modes = vec![(Ptr::Pc(row_base), if device { "device" } else { "cpu" })];
        if device {
            modes.push((Ptr::Mem(Box::new(Ptr::Pc(row_base)), 0), "chain"));
        }
        for (pointer, class) in modes {
            let supplied = begin("compute/survey.rs::observe_dispatch_sgpr", "binding.sgpr.device", class,
                row_base..row_base + 8);
            let resolved = guest.chain_ptr(&pointer, &[], 0).unwrap();
            let mut evaluation = Evaluation::<On>::begin(batch, || supplied);
            let chain = compute::sgpr_source_evaluated(&resolved, |base| guest.gpu_written(base, 8), &mut evaluation);
            assert_eq!(chain.is_some(), device);
        }
    }
}

fn dispatch_bindings(batch: &mut WitnessBatch) {
    with_table_witness_dispatch(|compute, cx, _, regs, program| {
        let rsrc2 = regs.get(Space::Sh, compute::REG_RSRC2);
        let base = compute::program_address(regs);
        let seeds = compute::tid_seeds(regs);
        for selected in [program, program ^ 1] {
            let mut evaluation = exercise(batch, "compute/survey.rs::binding_ranges_for_dispatch", "binding.plan",
                class(selected == program), "launched code has the required bytes and matches its selected program",
                "the same dispatch registers and arena code", selected);
            assert_eq!(compute.plan_evaluated(cx.io.arena, selected, base, rsrc2, seeds, &mut evaluation).is_ok(),
                selected == program);
        }
    });

    let v = Vsharp::decode(&[0, 4 << 16, 32, (60 << 12) | 0xfac]);
    let raw_spec = compute::buffer_spec(false, &v);
    let formatted_spec = compute::buffer_spec(true, &v);
    let slot = compute::ResSlot { res: 2, binding: 1, spec: raw_spec, unsupported: None, mips: false, address: false };
    let slots = compute::ComputeSlots { sgpr: 0, res: vec![slot], watchdog: None, bindings: 2 };
    for index in [0usize, 1, 2, 3, usize::MAX] {
        let mut evaluation = exercise(batch, "compute/survey.rs::survey_resources", "binding.resource.slot", class(index == 2),
            "the store offers a row for the analysed resource index", "the same stored variant and layout", index as u64);
        assert_eq!(compute::resource_slot_evaluated(&slots, index, &mut evaluation).is_some(), index == 2);
    }
    for formatted in [false, true] {
        for reported in [raw_spec, formatted_spec, ResSpec::Global] {
            let expected = reported == compute::buffer_spec(formatted, &v);
            let mut evaluation = exercise(batch, "compute/survey.rs::survey_resources", "binding.resource.spec", class(expected),
                "the two shader buffer forms against their stored layout and a different resource kind",
                "the same selected buffer bytes and report", u64::from(formatted));
            assert_eq!(compute::buffer_spec_evaluated(formatted, &v, reported, &mut evaluation), expected);
        }
    }

    let access = TexelAccess {
        pc: 0, res: 0, store: false, class: NumClass::Any, comps: 4, idxen: true,
        offset: 0, dynamic: false, own_format: None,
    };
    for (offer, addressed, route) in [(true, false, "view"), (true, true, "view"), (false, true, "raw"), (false, false, "refused")] {
        let (chosen, _, _) = fmtbuf::texel_view(&fmtbuf::Limits::GUARANTEED, &|_, _| offer, &v, &[&access],
            NumClass::Any, false, 4, 128, 0).unwrap();
        let mut evaluation = exercise(batch, "compute/survey.rs::observe_texel_binding", "binding.texel.route", route, "",
            "actual texel mapping under the given device report and addressing mode", 0);
        let result = compute::texel_route_evaluated(chosen, addressed, &mut evaluation);
        assert_eq!(result.is_ok(), route != "refused");
    }
}

fn graphics_bindings(batch: &mut WitnessBatch) {
    use crate::gpu::native_frame::stagedecode::{NativeStages, form_agrees_evaluated};

    let mut stages = NativeStages::new(false);
    // A stage whose code ends immediately has an empty applicable plan.
    // The AMD RDNA2 SMEM address needs user SGPRs this stage was not given.
    let code = [(vec![0xbf81_0000], true), (vec![0xf40c_0200, 0x0400_0000, 0xbf81_0000], false)];
    for (command, (words, accepted)) in code.into_iter().enumerate() {
        let mut evaluation = exercise(batch, "stagedecode/stage_prepare.rs::Native::plan",
            "binding.plan", class(accepted), "whether the selected program can analyse under its SGPR allocation",
            "native stage program and user SGPR allocation", command as u64);
        assert_eq!(stages.range_plan_fixture(words, 0, &mut evaluation), accepted);
    }

    // ISA MIMG DIM 0..7 and T# TYPE 8..15. TYPE 11 changes class
    // only when the face count passes six; other types ignore that cut.
    let types = [
        (ImageDim::D1, 0), (ImageDim::D2, 1), (ImageDim::D3, 2), (ImageDim::Cube, 3),
        (ImageDim::CubeArray, 3), (ImageDim::D1Array, 4), (ImageDim::D2Array, 5),
        (ImageDim::D2Msaa, 6), (ImageDim::D2MsaaArray, 7),
    ];
    for (dim, compatible) in types {
        for domain in 0u16..=255 {
            let facts = translate::MimgFacts {
                dims: (0..8).filter(|&dim| domain & (1 << dim) != 0).collect(),
                ..Default::default()
            };
            let agreed = domain & (1 << compatible) != 0;
            // The view the stage declares in place of the T#'s own (`translate::declared_view_offered`), under the offer the decision itself asks
            // (`images::view_offer`: what the device reports, here whatever a test has installed) and the views the engine builds (`images::view_form_built`).
            let offer = images::view_offer();
            let to = if agreed { None } else {
                translate::declared_view_offered(dim, &facts, &offer).ok().filter(|&to| images::view_form_built(dim, to))
            };
            let promoted = to.is_some();
            let class = if agreed { "exact" } else if promoted { "promoted" } else { "refuse" };
            let mut evaluation = exercise(batch, "stagedecode.rs::NativeStages::resolve",
                "binding.resource.spec", class, "full set of MIMG DIM uses and a legal T# dimension",
                "shader instruction dimensions and the T# face count", u64::from(domain));
            let mut actual = dim;
            let result = form_agrees_evaluated(&mut actual, &facts, &mut evaluation);
            assert_eq!(result.is_ok(), agreed || promoted);
            assert_eq!(actual, to.unwrap_or(dim));
            // The decisions this fixture must not lose, stated apart from the function it asks: a single DIM that names the T#'s one-layer array form
            // (or its first-layer non-array form) is promoted whatever the device offers, a cube array view of a 2D array T# only with `imageCubeArray`, a 3D
            // T# is never read as a 2D array, and a 1D or multisampled T# is never viewed as another sample or image type.
            match (dim, domain) {
                (ImageDim::D2, 0b10_0000) | (ImageDim::D1, 0b1_0000) | (ImageDim::D2Msaa, 0b1000_0000)
                | (ImageDim::D2Array, 0b10) | (ImageDim::D1Array, 0b1) | (ImageDim::D2MsaaArray, 0b100_0000) => {
                    assert!(promoted, "{dim:?} named by DIM {domain:#b} is a one-layer or first-layer view")
                }
                (ImageDim::D2Array, 0b1000) => assert_eq!(promoted, offer.cube_array, "a cube array view needs imageCubeArray"),
                (ImageDim::D3, 0b10_0000) | (ImageDim::D1, 0b10) | (ImageDim::D2Msaa, 0b10) | (ImageDim::D2, 0b100_0000) => {
                    assert!(!promoted, "{dim:?} named by DIM {domain:#b} has no view")
                }
                _ => {}
            }
        }
    }
}

pub(crate) fn collect(expected: &mut Vec<Input>) -> WitnessBatch {
    let mut batch = WitnessBatch::default();
    texture_guards(&mut batch);
    buffer_formats(&mut batch);
    table_source_and_backing(&mut batch);
    let device = bindless::TableFacts {
        nonuniform_sampled: true, update_after_bind_sampled: true, max_sampled: 2, max_samplers: 0,
    };
    bindless::with_test_table_facts(device, || table_rows(&mut batch, expected));
    compute_ranges(&mut batch);
    dispatch_bindings(&mut batch);
    graphics_bindings(&mut batch);
    batch
}

/// Unit N20-DC2 (GE lead line, fixlist L13e): a table read through a scalar V# whose declared span (NUM_RECORDS x max(1, STRIDE)) passes the end of the 48-bit guest
/// space has no extent of its own, so the shader's analysed reach sizes it; the reach itself must stay inside the space. Must change nothing: a V# whose span fits is
/// sized by its own declared bytes, as before, whatever the shader's reach says.
#[test]
fn n20dc2_a_table_whose_v_sharp_passes_the_guest_space_is_sized_by_the_shaders_reach() {
    use compute::refusal as R;
    let memory = Memory::new();
    let stale = RangeSet::default();
    let guest = GuestReader::<true, _> { arena: &memory, stale: &stale, unrun: None, blanket: false, log: None, sub: None, lax: None, watch: () };
    let base = ranges::GUEST_END - 0x1000;
    let words = |stride: u32, records: u32| vec![Prov::Const(base as u32), Prov::Const(((base >> 32) as u32) | (stride << 16)), Prov::Const(records), Prov::Const(3 << 28)];
    let entries = |dwords: Vec<Prov>, extent: Option<u32>| {
        let mut table = resource(ResKind::ImageTable, dwords);
        table.proven_extent = extent;
        let mut plan = Plan { resources: vec![table], ..Default::default() };
        plan.table_grids.insert(4, 0);
        let bindings = RecordedBindings::new(&plan);
        let result = compute::table_source(&guest, &plan, 0, &bindings, &[], 0, &mut ()).map(|s| s.entries).map_err(|e| e.verdict);
        result
    };
    // The span passes the end of the space (all ones records, the largest stride): unbounded. The shader's reach sizes it; no reach, or one that passes the end, is refused.
    let unbounded = || words(0x3fff, u32::MAX);
    assert_eq!(entries(unbounded(), Some(64)), Ok(2));
    assert_eq!(entries(unbounded(), Some(128)), Ok(4), "the reach decides, not the descriptor");
    assert_eq!(entries(unbounded(), None), Err(R::IMAGE_TABLE_EXTENT), "no reach, no extent");
    assert_eq!(entries(unbounded(), Some(0x2000)), Err(R::IMAGE_TABLE_EXTENT), "a reach past the end of the space has no memory");
    // Must change nothing: a V# whose span fits is its own extent (64 bytes), and the shader's reach does not widen it (a pointer form checks the reach; a descriptor form
    // takes the declared bytes).
    assert_eq!(entries(words(1, 64), None), Ok(2));
    assert_eq!(entries(words(1, 64), Some(0x400)), Ok(2));
}
