//! The R2 coverage rows of `mem.rs`: workgroup memory size, the thread-group info SGPR, the export forms and the image forms
//! that carry 16-bit data. Each test names the rows it exercises.

use super::super::tests::{cs_spec, ps_spec};
use super::super::*;
use rspirv::dr::{Instruction, Module, Operand};
use std::collections::HashMap;

fn load(spirv: &[u32]) -> Module {
    let mut loader = rspirv::dr::Loader::new();
    rspirv::binary::parse_words(spirv, &mut loader).unwrap();
    loader.module()
}

fn translated(words: &[u32], spec: &Spec) -> Output {
    let code = crate::decode_program(words).unwrap();
    let plan = crate::analysis::analyze(&code, spec.user_sgprs, 0);
    translate(&code, &plan, spec).unwrap()
}

/// Every instruction of the module by result id.
fn by_id(m: &Module) -> HashMap<u32, &Instruction> {
    let mut map = HashMap::new();
    for i in m.types_global_values.iter().chain(m.functions.iter().flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter()))) {
        if let Some(r) = i.result_id {
            map.insert(r, i);
        }
    }
    map
}

fn id_of(i: &Instruction, k: usize) -> u32 {
    match i.operands.get(k) {
        Some(Operand::IdRef(x)) => *x,
        o => panic!("operand {k} of {:?} is {o:?}", i.class.opcode),
    }
}

/// The value of a 32-bit integer expression of constants, shifts, ors, ands, compares and selects over the load of one variable
/// (the invocation's group index), or `None` where the expression is anything else.
fn eval(map: &HashMap<u32, &Instruction>, id: u32, index_var: u32, index: u32) -> Option<u32> {
    let i = map.get(&id)?;
    let sub = |k: usize| eval(map, id_of(i, k), index_var, index);
    Some(match i.class.opcode {
        spirv::Op::Constant => match i.operands.first() {
            Some(Operand::LiteralBit32(v)) => *v,
            _ => return None,
        },
        spirv::Op::Load => {
            if id_of(i, 0) == index_var {
                index
            } else {
                return None;
            }
        }
        spirv::Op::ShiftRightLogical => sub(0)?.checked_shr(sub(1)?)?,
        spirv::Op::ShiftLeftLogical => sub(0)?.checked_shl(sub(1)?)?,
        spirv::Op::BitwiseOr => sub(0)? | sub(1)?,
        spirv::Op::BitwiseAnd => sub(0)? & sub(1)?,
        spirv::Op::IEqual => u32::from(sub(0)? == sub(1)?),
        spirv::Op::Select => {
            if sub(0)? != 0 {
                sub(1)?
            } else {
                sub(2)?
            }
        }
        _ => return None,
    })
}

/// The values the module stores that are an expression of the group index (see [`eval`]), for each index in `0..n`.
fn index_stores(spirv: &[u32], n: u32) -> Vec<Vec<u32>> {
    let m = load(spirv);
    let map = by_id(&m);
    let index_var = m
        .annotations
        .iter()
        .find(|i| i.class.opcode == spirv::Op::Decorate && i.operands.iter().any(|o| matches!(o, Operand::BuiltIn(spirv::BuiltIn::LocalInvocationIndex))))
        .map(|i| id_of(i, 0))
        .unwrap_or(u32::MAX);
    let mut out = Vec::new();
    for f in &m.functions {
        for b in &f.blocks {
            for i in b.instructions.iter().filter(|i| i.class.opcode == spirv::Op::Store) {
                let v = id_of(i, 1);
                let all: Option<Vec<u32>> = (0..n).map(|x| eval(&map, v, index_var, x)).collect();
                if let Some(all) = all {
                    out.push(all);
                }
            }
        }
    }
    out
}

/// The Workgroup variables' array lengths.
fn workgroup_arrays(spirv: &[u32]) -> Vec<u32> {
    let m = load(spirv);
    let map = by_id(&m);
    let mut out = Vec::new();
    for v in m.types_global_values.iter().filter(|i| i.class.opcode == spirv::Op::Variable) {
        if !matches!(v.operands.first(), Some(Operand::StorageClass(spirv::StorageClass::Workgroup))) {
            continue;
        }
        let ptr = map[&v.result_type.unwrap()];
        let arr = map[&id_of(ptr, 1)];
        if arr.class.opcode != spirv::Op::TypeArray {
            continue;
        }
        if let Some(n) = eval(&map, id_of(arr, 1), u32::MAX, 0) {
            out.push(n);
        }
    }
    out
}

const S_ENDPGM: u32 = 0xBF81_0000;

/// sh-0233, COMPUTE_PGM_RSRC2.LDS_SIZE (bits 23:15): units of 128 dwords (PAL `Gfx9LdsDwGranularity`); 0 declares no workgroup
/// memory, 1 to 128 declare units * 128 dwords (up to 16384 dwords, 64 kB: RDNA 2 ISA 2.3.1 "up to 64kB") and say nothing, 129 to 511 are the named
/// refusal `lds_size_over_limit` (the module keeps the clamp to 16384 dwords). A field of 0 changes nothing: no workgroup memory, no warning.
#[test]
fn lds_size_units_and_the_over_limit_refusal() {
    let run = |units: u32| {
        let mut spec = cs_spec([64, 1, 1]);
        spec.cs_rsrc2 = units << 15;
        let out = translated(&[S_ENDPGM], &spec);
        (workgroup_arrays(&out.spirv), out.warnings)
    };
    let (a, w) = run(0);
    assert!(a.is_empty() && w.is_empty(), "{a:?} {w:?}");
    for units in [1u32, 2, 17, 95, 96, 97, 100, 127, 128] {
        let (a, w) = run(units);
        assert_eq!(a, vec![units * 128], "units {units}");
        assert!(w.is_empty(), "units {units}: {w:?}");
    }
    for units in [129u32, 130, 255, 511] {
        let (a, w) = run(units);
        assert_eq!(a, vec![16384], "units {units}");
        assert!(w.iter().any(|x| x.contains("lds_size_over_limit")), "units {units}: {w:?}");
    }
}

/// sh-0238, COMPUTE_PGM_RSRC2.TG_SIZE_EN: the SGPR after the group ids is `{first_wave, 6'h00, wave_id_in_group[4:0], 2'h0,
/// ordered_append_term[11:0], threadgroup_size_in_waves[5:0]}` (RDNA 2 ISA guide, 3.12). The value is checked for every group index of
/// the group, for wave64 and wave32 and for groups of one, two, four and 32 waves; a group of more than 32 waves and subgroup waves
/// are named refusals. The bit clear changes nothing: no such store.
#[test]
fn tg_size_sgpr_is_the_isa_layout_for_every_wave_of_the_group() {
    let expect = |idx: u32, wave_size: u32, waves: u32| {
        let wid = idx / wave_size;
        (if wid == 0 { 1u32 << 31 } else { 0 }) | (wid << 20) | waves
    };
    let run = |local: [u32; 3], wave64: bool, rsrc2: u32| {
        let mut spec = cs_spec(local);
        spec.wave64 = wave64;
        spec.cs_rsrc2 = rsrc2;
        translated(&[S_ENDPGM], &spec)
    };
    let tg = 1u32 << 10;
    for (local, wave64) in [([64u32, 1, 1], true), ([64, 1, 1], false), ([8, 8, 4], true), ([48, 1, 1], false), ([32, 32, 1], false), ([1024, 1, 1], true)] {
        let ws = if wave64 { 64 } else { 32 };
        let threads: u32 = local.iter().product();
        let waves = threads.div_ceil(ws);
        let out = run(local, wave64, tg);
        assert!(out.warnings.is_empty(), "{local:?} wave64 {wave64}: {:?}", out.warnings);
        let want: Vec<u32> = (0..threads).map(|i| expect(i, ws, waves)).collect();
        assert!(index_stores(&out.spirv, threads).contains(&want), "{local:?} wave64 {wave64}: no store of the layout");
    }
    // More than 32 waves do not fit the 5-bit wave id.
    let out = run([2048, 1, 1], false, tg);
    assert!(out.warnings.iter().any(|w| w.contains("tg_size_waves_over_field")), "{:?}", out.warnings);
    // The bit clear: no store of a first-wave value for any index.
    let out = run([256, 1, 1], true, 0);
    assert!(out.warnings.is_empty());
    let stores = index_stores(&out.spirv, 256);
    assert!(stores.iter().all(|v| v.iter().all(|&x| x & (1 << 31) == 0)), "{stores:?}");
    // Subgroup waves: the host's subgroup is the wave.
    // (A program that reads a compare's lane mask as a value runs in wave-mask mode, where subgroup waves apply:
    // v_cmp_eq_u32 vcc, v0, v1; s_bcnt1_i32_b64 s2, vcc.)
    let mut spec = cs_spec([8, 8, 1]);
    spec.cs_rsrc2 = tg;
    spec.sg_waves = true;
    let out = translated(&[0x7D84_0300, 0xBE82_106A, S_ENDPGM], &spec);
    assert!(out.sg_waves, "{:?}", out.warnings);
    assert!(out.warnings.iter().any(|w| w.contains("tg_size_subgroup_waves")), "{:?}", out.warnings);
    spec.cs_rsrc2 = 0;
    let out = translated(&[0x7D84_0300, 0xBE82_106A, S_ENDPGM], &spec);
    assert!(out.sg_waves && out.warnings.is_empty(), "{:?}", out.warnings);
}

fn exp_word(target: u32, en: u32, compr: bool, done: bool) -> u32 {
    0xF800_0000 | (target << 4) | en | (u32::from(compr) << 10) | (u32::from(done) << 11)
}

/// isa-1133, the EXP DONE flag: it marks the last position or pixel export for the hardware and carries no data, so the module of an
/// export with it set is the module with it clear, for a colour export, a compressed one, a position and a parameter.
#[test]
fn the_export_done_flag_changes_nothing() {
    let run = |target: u32, en: u32, compr: bool, done: bool, vertex: bool| {
        let words = [exp_word(target, en, compr, done), 0x0302_0100, S_ENDPGM];
        let mut spec = if vertex { cs_spec([1, 1, 1]) } else { ps_spec(&[]) };
        if vertex {
            spec.stage = Stage::Vertex;
        } else {
            spec.mrt[0] = MrtSpec { export_format: 4, class: 0, swz: 0 };
        }
        translated(&words, &spec)
    };
    for (target, en, compr, vertex) in [(0u32, 0xF, false, false), (0, 0x3, true, false), (12, 0xF, false, true), (32, 0xF, false, true)] {
        let (a, b) = (run(target, en, compr, false, vertex), run(target, en, compr, true, vertex));
        assert_eq!(a.spirv, b.spirv, "target {target}");
        assert_eq!(a.warnings, b.warnings, "target {target}");
        assert!(a.warnings.is_empty(), "target {target}: {:?}", a.warnings);
    }
}

/// The channels of the vec4 a vertex program's parameter export stores at Location 0, as `Some(source VGPR load)` for a channel made from a
/// VGPR (a bitcast of a load) and `None` for a constant (a disabled channel).
fn param_channels(out: &Output) -> Vec<bool> {
    let m = load(&out.spirv);
    let map = by_id(&m);
    let var = m
        .annotations
        .iter()
        .find(|i| i.class.opcode == spirv::Op::Decorate && i.operands.iter().any(|o| matches!(o, Operand::Decoration(spirv::Decoration::Location))))
        .map(|i| id_of(i, 0))
        .expect("an output at a Location");
    let store = m
        .functions
        .iter()
        .flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter()))
        .find(|i| i.class.opcode == spirv::Op::Store && id_of(i, 0) == var)
        .expect("a store to the parameter");
    let value = map[&id_of(store, 1)];
    assert_eq!(value.class.opcode, spirv::Op::CompositeConstruct);
    (0..4).map(|k| map[&id_of(value, k)].class.opcode == spirv::Op::Bitcast).collect()
}

/// covspips4, RDNA 2 ISA 11.1 (Table 56 EXP COMPR and EN, Table 106): a parameter export with COMPR 1 carries two packed dwords, VSRC0 (R in the
/// low half, G in the high half) and VSRC1 (B, A), enabled by EN 0x3 and 0xC. They are the parameter's first two channels, bit for bit
/// (`compressed_param_en`): the module of a COMPR export is the module of the 32-bit export whose enable names those channels, for every valid
/// EN (0x3, 0xC, 0xF; the others are refused before the translation, `EXP_COMPRESSED_EN`), and it is not the module of the old reading (EN as a
/// mask over four 32-bit VGPRs). Must change nothing: a non-compressed export stores a VGPR channel for each EN bit and a constant for each
/// clear one, for every EN, as before.
#[test]
fn a_compressed_parameter_export_is_the_vsrc0_and_vsrc1_dwords_in_the_first_two_channels() {
    let run = |en: u32, compr: bool| {
        let words = [exp_word(32, en, compr, false), 0x0302_0100, S_ENDPGM];
        let mut spec = cs_spec([1, 1, 1]);
        spec.stage = Stage::Vertex;
        translated(&words, &spec)
    };
    for (compr_en, plain_en) in [(0x3u32, 0x1u32), (0xC, 0x2), (0xF, 0x3)] {
        let (c, p) = (run(compr_en, true), run(plain_en, false));
        assert_eq!(c.spirv, p.spirv, "COMPR EN {compr_en:#x} is the 32-bit export EN {plain_en:#x}");
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        assert_eq!(param_channels(&c), (0..4).map(|k| plain_en >> k & 1 != 0).collect::<Vec<_>>());
        assert_ne!(c.spirv, run(compr_en, false).spirv, "COMPR EN {compr_en:#x} is no longer read as four 32-bit channels");
        assert_eq!(c.params, 1);
        assert_eq!(c.param_mask, 1);
    }
    // The two dwords come from VSRC0 and VSRC1, whichever VGPRs they are.
    let (a, b) = (run(0xF, true), {
        let words = [exp_word(32, 0xF, true, false), 0x0302_0504, S_ENDPGM];
        let mut spec = cs_spec([1, 1, 1]);
        spec.stage = Stage::Vertex;
        translated(&words, &spec)
    });
    assert_ne!(a.spirv, b.spirv);
    // Every non-compressed EN, and the pure helper over all sixteen values.
    for en in 1u32..=15 {
        let w = run(en, false);
        assert_eq!(param_channels(&w), (0..4).map(|k| en >> k & 1 != 0).collect::<Vec<_>>(), "EN {en:#x}");
    }
    for en in 0u32..=15 {
        // (A VSRC dword is enabled by both its halves; the three EN values with one half of a dword set are refused before the translation.)
        let want = [0u32, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 2, 2, 2, 3][en as usize];
        assert_eq!(super::compressed_param_en(en), want, "EN {en:#x}");
    }
}

/// isa-1126 and proof-0108, export targets POS1 to POS4 (13 to 16, guide Table 56) are the named refusal
/// `export_pos_channels_undefined`; the targets the list does not name (10, 11, 17..19, 21..31) are `export_target_undefined`; POS0
/// (12), the MRT, Z, null, primitive and parameter targets say nothing.
#[test]
fn export_targets_past_pos0_and_outside_the_list_are_named_refusals() {
    let run = |target: u32, vertex: bool| {
        let words = [exp_word(target, 0xF, false, true), 0x0302_0100, S_ENDPGM];
        let mut spec = if vertex { cs_spec([1, 1, 1]) } else { ps_spec(&[]) };
        if vertex {
            spec.stage = Stage::Vertex;
        } else {
            spec.mrt[0] = MrtSpec { export_format: 4, class: 0, swz: 0 };
        }
        translated(&words, &spec).warnings
    };
    for target in 13u32..=16 {
        let w = run(target, true);
        assert!(w.iter().any(|x| x.contains("export_pos_channels_undefined") && x.contains(&format!("export to pos{} ignored", target - 12))), "{target}: {w:?}");
    }
    for target in [10u32, 11, 17, 18, 19, 21, 25, 31] {
        let w = run(target, true);
        assert!(w.iter().any(|x| x.contains("export_target_undefined")), "{target}: {w:?}");
    }
    for (target, vertex) in [(12u32, true), (32, true), (63, true), (0, false), (9, false), (20, true)] {
        let w = run(target, vertex);
        assert!(w.is_empty(), "{target}: {w:?}");
    }
}

/// fmt-0612, SPI_SHADER_COL_FORMAT slot value: 0 to 9 are the enum (Mesa `gfx103.json`, SPI_SHADER_EX_FORMAT) and translate as before;
/// 10 to 15 name nothing: the named refusal `export_format_undefined`, for a compressed export (which used to be taken as FP16) and a
/// full one.
#[test]
fn an_export_format_the_enum_does_not_name_is_a_refusal() {
    let run = |format: u8, compr: bool| {
        let words = [exp_word(0, if compr { 0x3 } else { 0xF }, compr, true), 0x0302_0100, S_ENDPGM];
        let mut spec = ps_spec(&[]);
        spec.mrt[0] = MrtSpec { export_format: format, class: 0, swz: 0 };
        translated(&words, &spec).warnings
    };
    for format in 0u8..=15 {
        for compr in [false, true] {
            let w = run(format, compr);
            let refused = w.iter().any(|x| x.contains("export_format_undefined"));
            assert_eq!(refused, format > 9, "format {format} compr {compr}: {w:?}");
            if format <= 9 {
                assert!(w.is_empty(), "format {format} compr {compr}: {w:?}");
            }
        }
    }
}

/// An image instruction `name` of dimension `dim` (0 1D, 1 2D) with data VGPRs at v4, addresses at v8.
fn mimg(name: &str, dim: u32, dmask: u32, a16: bool, d16: bool) -> Vec<u32> {
    use crate::tables::*;
    let op = MIMG.iter().find(|(_, x)| x.split('/').next() == Some(name)).unwrap().0 as u32;
    // vaddr v8, vdata v4, srsrc s[0:7], ssamp s[8:11] (for the sampling forms)
    let w1 = 8 | (4 << 8) | (2 << 21) | (u32::from(a16) << 30) | (u32::from(d16) << 31);
    vec![(0x3C << 26) | (op << 18) | (dmask << 8) | (dim << 3), w1, S_ENDPGM]
}

fn image_spec(class: NumClass, plan: &crate::analysis::Plan) -> Spec {
    let mut spec = cs_spec([64, 1, 1]);
    spec.user_sgprs = 16;
    spec.resources = plan
        .resources
        .iter()
        .map(|r| match r.kind {
            ResKind::Image => ResSpec::Image { dim: ImageDim::D2, class, depth: false },
            ResKind::Sampler => ResSpec::Sampler,
            _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
        })
        .collect();
    spec
}

fn image_warnings(words: &[u32], class: NumClass) -> (Vec<String>, Vec<u32>) {
    let code = crate::decode_program(words).unwrap();
    let plan = crate::analysis::analyze(&code, 16, 0);
    let out = translate(&code, &plan, &image_spec(class, &plan)).unwrap();
    (out.warnings, out.spirv)
}

/// isa-1161, MIMG A16 and D16 (word 1 bits 30 and 31): translated for image_load, image_load_mip, image_store and image_store_mip
/// (the modules differ from the 32-bit forms and say nothing); every other opcode is the named refusal `image_a16_d16_unsupported`.
/// The 32-bit form of the same opcodes is untouched.
#[test]
fn mimg_a16_and_d16_are_translated_for_load_and_store_and_refused_elsewhere() {
    for name in ["image_load", "image_store"] {
        let (plain_w, plain) = image_warnings(&mimg(name, 1, 0xF, false, false), NumClass::Float);
        assert!(plain_w.is_empty(), "{name}: {plain_w:?}");
        for (a16, d16) in [(true, false), (false, true), (true, true)] {
            let (w, spirv) = image_warnings(&mimg(name, 1, 0xF, a16, d16), NumClass::Float);
            assert!(w.is_empty(), "{name} a16 {a16} d16 {d16}: {w:?}");
            assert_ne!(spirv, plain, "{name} a16 {a16} d16 {d16}");
        }
    }
    // The mip forms take the level as one more address component (16-bit with A16): the warnings of the 16-bit forms are those of
    // the 32-bit form of the same opcode, none of them the refusal.
    for name in ["image_load_mip", "image_store_mip"] {
        let (plain_w, plain) = image_warnings(&mimg(name, 1, 0xF, false, false), NumClass::Float);
        for (a16, d16) in [(true, false), (false, true), (true, true)] {
            let (w, spirv) = image_warnings(&mimg(name, 1, 0xF, a16, d16), NumClass::Float);
            assert_eq!(w, plain_w, "{name} a16 {a16} d16 {d16}");
            assert!(!w.iter().any(|x| x.contains("image_a16_d16_unsupported")), "{name}: {w:?}");
            assert_ne!(spirv, plain, "{name} a16 {a16} d16 {d16}");
        }
    }
    // D16 of integer images and of a partial dmask (components packed two to a VGPR).
    for class in [NumClass::Uint, NumClass::Sint] {
        let (w, _) = image_warnings(&mimg("image_load", 1, 0x7, true, true), class);
        assert!(w.is_empty(), "{class:?}: {w:?}");
    }
    let (w, _) = image_warnings(&mimg("image_sample", 1, 0xF, true, false), NumClass::Float);
    assert!(w.iter().any(|x| x.contains("image_a16_d16_unsupported")), "{w:?}");
    let (w, _) = image_warnings(&mimg("image_sample", 1, 0xF, false, true), NumClass::Float);
    assert!(w.iter().any(|x| x.contains("image_a16_d16_unsupported")), "{w:?}");
    let (w, _) = image_warnings(&mimg("image_sample", 1, 0xF, false, false), NumClass::Float);
    assert!(w.is_empty(), "{w:?}");
}

/// proof-0070, image atomics: the forms the translation lists (swap, cmpswap, add, sub, smin, umin, smax, umax, and, or, xor), among
/// them the image_atomic_umax the 12-07 whole-game dry run found, translate without a warning; the others (inc, dec, fcmpswap, fmin,
/// fmax) are the named refusal `image_atomic_form_unsupported`.
#[test]
fn image_atomic_forms_translate_or_are_named_refusals() {
    for name in ["image_atomic_swap", "image_atomic_cmpswap", "image_atomic_add", "image_atomic_sub", "image_atomic_smin", "image_atomic_umin", "image_atomic_smax", "image_atomic_umax", "image_atomic_and", "image_atomic_or", "image_atomic_xor"] {
        let (w, _) = image_warnings(&mimg(name, 1, 0x1, false, false), NumClass::Uint);
        assert!(w.is_empty(), "{name}: {w:?}");
    }
    for name in ["image_atomic_inc", "image_atomic_dec", "image_atomic_fcmpswap", "image_atomic_fmin", "image_atomic_fmax"] {
        let (w, _) = image_warnings(&mimg(name, 1, 0x1, false, false), NumClass::Uint);
        assert!(w.iter().any(|x| x.contains("image_atomic_form_unsupported")), "{name}: {w:?}");
    }
}

/// Check every possible selector word at each channel count, including selectors
/// that name a channel beyond the end of the element.
#[test]
fn static_formatted_store_selector_table_and_identity() {
    use super::{StoreSel::*, store_sel, store_swizzle};
    let table = [Zero, One, One, One, Data(0), Data(1), Data(2), Data(3)];
    for dst in 0..4096u16 {
        for comps in 1..=4usize {
            let mut identity = true;
            for k in 0..comps {
                let wanted = table[usize::from((dst >> (3 * k)) & 7)];
                assert_eq!(store_sel(dst, k), wanted, "dst_sel {dst:#05x} channel {k}");
                identity &= wanted == Data(k);
            }
            assert_eq!(store_swizzle(dst, comps), (!identity).then_some(dst), "dst_sel {dst:#05x} with {comps} channels");
        }
    }
}

/// The module of one program: `buffer_load_dwordx4 v[4:7]` from s[0:3], then `name` using `v[4:..]` and the V# in s[4:7] (resource format
/// `fmt` and DST_SEL `dst_sel` in the spec; an MTBUF instruction names `mtbuf_fmt` itself).
fn formatted_buffer_module(name: &str, fmt: u8, dst_sel: u16, mtbuf_fmt: u32) -> Output {
    use crate::tables::*;
    let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
    let mubuf = |opc: u32, vaddr: u32, vdata: u32, srsrc: u32| [(0x38 << 26) | (opc << 18) | (1 << 13), vaddr | vdata << 8 | (srsrc / 4) << 16 | 0x80 << 24];
    let mut words = Vec::new();
    words.extend(mubuf(op(MUBUF, "buffer_load_dwordx4"), 0, 4, 0));
    if name.starts_with("tbuffer") {
        let o = op(MTBUF, name);
        words.extend([(0x3A << 26) | (mtbuf_fmt << 19) | ((o & 7) << 16) | (1 << 13), 4 << 8 | 1 << 16 | ((o >> 3) << 21) | 0x80 << 24]);
    } else {
        words.extend(mubuf(op(MUBUF, name), 0, 4, 4));
    }
    words.push(S_ENDPGM);
    let mut spec = cs_spec([64, 1, 1]);
    spec.user_sgprs = 8;
    // Express register reads as indexed loads so the fixture can check their operands.
    spec.reg_vars = false;
    spec.lane_guards = false;
    let code = crate::decode_program(&words).unwrap();
    assert_eq!(code[1].base_name(), Some(name));
    let plan = crate::analysis::analyze(&code, 8, 0);
    assert_eq!(plan.resources.iter().filter(|r| r.formatted).count(), 1, "{name}: one formatted resource");
    spec.resources = plan
        .resources
        .iter()
        .map(|r| match r.kind {
            ResKind::Global => ResSpec::Global,
            _ if r.formatted => ResSpec::Buffer { format: fmt, dst_sel },
            _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
        })
        .collect();
    let out = translate(&code, &plan, &spec).unwrap();
    assert!(out.warnings.is_empty(), "{name} format {fmt} dst_sel {dst_sel:#05x}: {:?}", out.warnings);
    out
}

#[derive(Debug, PartialEq, Eq)]
enum DwordSource {
    Register(u32),
    Literal(u32),
}

/// Follow each scalar storage-buffer store of this 32-bit-per-channel fixture
/// back through the packing operators. The scalar path also exists for an
/// element that uses a vector store when aligned.
fn formatted_store_dword_sources(out: &Output) -> Vec<DwordSource> {
    use spirv::Op;

    let module = load(&out.spirv);
    let ids = by_id(&module);
    let literal = |id| {
        let inst = ids[&id];
        assert_eq!(inst.class.opcode, Op::Constant);
        let Operand::LiteralBit32(bits) = inst.operands[0] else { panic!("expected a dword literal") };
        bits
    };
    let operand = |id, op, index| {
        let inst = ids[&id];
        assert_eq!(inst.class.opcode, op);
        id_of(inst, index)
    };
    let mut sources = Vec::new();
    for inst in module.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.instructions) {
        if inst.class.opcode != Op::Store {
            continue;
        }
        let ptr = ids[&id_of(inst, 0)];
        let ptr_ty = ids[&ptr.result_type.unwrap()];
        if ptr_ty.operands[0] != Operand::StorageClass(spirv::StorageClass::StorageBuffer)
            || ids[&id_of(ptr_ty, 1)].class.opcode != Op::TypeInt
        {
            continue;
        }
        let value = id_of(inst, 1);
        if ids[&value].class.opcode == Op::Constant {
            sources.push(DwordSource::Literal(literal(value)));
            continue;
        }
        let placed = operand(value, Op::BitwiseOr, 1);
        let masked = operand(placed, Op::ShiftLeftLogical, 0);
        let value_id = operand(masked, Op::BitwiseAnd, 0);
        sources.push(if ids[&value_id].class.opcode == Op::Load {
            let reg_ptr = operand(value_id, Op::Load, 0);
            DwordSource::Register(literal(operand(reg_ptr, Op::AccessChain, 1)))
        } else {
            DwordSource::Literal(literal(value_id))
        });
    }
    sources
}

#[test]
fn a_static_formatted_store_gathers_by_the_v_sharps_dst_sel() {
    use DwordSource::{Literal, Register};

    let store = "buffer_store_format_xyzw";
    let base = formatted_buffer_module(store, 75, 0xFAC, 0);
    assert_eq!(formatted_store_dword_sources(&base), [Register(4), Register(5), Register(6), Register(7)]);
    // A four-channel cycle exposes an inverse permutation and adds no shader words.
    let reordered = formatted_buffer_module(store, 75, 6 | 4 << 3 | 7 << 6 | 5 << 9, 0);
    assert_eq!(formatted_store_dword_sources(&reordered), [Register(6), Register(4), Register(7), Register(5)]);
    assert_eq!(base.spirv.len(), reordered.spirv.len());

    // One selected source lives beyond the element's channels. Another is
    // outside the instruction's supplied registers and supplies a zero.
    let past_element = formatted_buffer_module(store, 62, 7 | 4 << 3, 0);
    assert_eq!(formatted_store_dword_sources(&past_element), [Register(7), Register(4)]);
    let past_instruction = formatted_buffer_module("buffer_store_format_x", 62, 1 | 7 << 3, 0);
    assert_eq!(formatted_store_dword_sources(&past_instruction), [Literal(1), Literal(0)]);
    let float = formatted_buffer_module("buffer_store_format_xy", 64, 2 | 3 << 3, 0);
    assert_eq!(formatted_store_dword_sources(&float), [Literal(1.0f32.to_bits()), Literal(1.0f32.to_bits())]);

    for fmt in [14, 62, 64] {
        // X, Y are the whole element. Selectors Z and W are immaterial.
        let base = formatted_buffer_module("buffer_store_format_xy", fmt, 0xFAC, 0);
        let identity = formatted_buffer_module("buffer_store_format_xy", fmt, 4 | 5 << 3 | 1 << 6, 0);
        assert_eq!(base.spirv, identity.spirv, "format {fmt}");
    }
}

#[test]
fn a_static_formatted_load_mtbuf_ignores_descriptor_selectors() {
    // Both opcodes have bit 16 set. It is part of OP, not LDS.
    for (name, fmt) in [("tbuffer_load_format_xy", 62), ("tbuffer_load_format_xyzw", 75)] {
        let own = formatted_buffer_module(name, 75, 0xFAC, fmt);
        let swapped = formatted_buffer_module(name, 75, 5 | 4 << 3, fmt);
        assert_eq!(own.spirv, swapped.spirv, "{name}");
    }
}

#[test]
fn a_static_formatted_store_mtbuf_takes_the_instruction_format_and_identity() {
    use DwordSource::Register;

    // The instruction says 32_32_UINT even though the V# says 32_32_32_32_UINT.
    let own = formatted_buffer_module("tbuffer_store_format_xy", 75, 0xFAC, 62);
    assert_eq!(formatted_store_dword_sources(&own), [Register(4), Register(5)]);
    for dst in [5u16 | 4 << 3, 4 | 0 << 3, 7 | 1 << 3, 0] {
        assert_eq!(formatted_buffer_module("tbuffer_store_format_xy", 75, dst, 62).spirv, own.spirv, "MTBUF with V# dst_sel {dst:#05x}");
    }
}
