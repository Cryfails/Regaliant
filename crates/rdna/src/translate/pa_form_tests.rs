//! The rasterizer-state forms of a stage (`Spec::pa_form`, `covpa2v2`): the default form is the stored one byte for byte, the words round trip,
//! the vertex form declares the clip and cull distances its fields name, the position transform and the programmable near plane read the block,
//! and the pixel form decorates its inputs `NoPerspective`.

use super::tests::{cs_spec, ps_spec};
use super::*;
use rspirv::dr::{Loader, Module, Operand};
use std::hash::{Hash, Hasher};

fn module(spirv: &[u32]) -> Module {
    let mut loader = Loader::new();
    rspirv::binary::parse_words(spirv, &mut loader).unwrap();
    loader.module()
}

/// The length of the array a built-in output variable has (None: the module has no such variable).
fn builtin_len(m: &Module, builtin: spirv::BuiltIn) -> Option<u32> {
    let id = m.annotations.iter().find(|i| i.class.opcode == spirv::Op::Decorate && i.operands.iter().any(|o| matches!(o, Operand::BuiltIn(b) if *b == builtin)))?.operands[0].unwrap_id_ref();
    let var = m.types_global_values.iter().find(|i| i.class.opcode == spirv::Op::Variable && i.result_id == Some(id))?;
    let ptr = var.result_type?;
    let pointer = m.types_global_values.iter().find(|i| i.result_id == Some(ptr))?;
    let array = m.types_global_values.iter().find(|i| i.result_id == Some(pointer.operands[1].unwrap_id_ref()))?;
    let len = m.types_global_values.iter().find(|i| i.result_id == Some(array.operands[1].unwrap_id_ref()))?;
    match len.operands[0] {
        Operand::LiteralBit32(n) => Some(n),
        _ => None,
    }
}

fn vertex_spec() -> Spec {
    let mut spec = cs_spec([1, 1, 1]);
    spec.stage = Stage::Vertex;
    spec.clip_planes = true;
    spec
}

fn vertex_code() -> (Vec<crate::Inst>, crate::analysis::Plan) {
    // exp pos0 v0, v1, v2, v3 done; s_endpgm
    let words = [0xF800_0000 | (12 << 4) | 0xF | (1 << 11), 0x0302_0100, 0xBF81_0000];
    let code = crate::decode_program(&words).unwrap();
    let plan = crate::analysis::analyze(&code, 2, 0);
    (code, plan)
}

fn hash_of(spec: &Spec) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    spec.hash(&mut h);
    h.finish()
}

/// The default form is the stored form: no token in the words, the same hash, the same module; every other form has a word of its own that
/// reads back, and a word that is the default or names a bit nothing has is no form.
#[test]
fn covpa2v2_pa_form_default_is_byte_identical() {
    let (code, plan) = vertex_code();
    let stored = vertex_spec();
    let mut explicit = stored.clone();
    explicit.pa_form = PaForm::default();
    assert_eq!(stored.to_words(), explicit.to_words());
    assert!(!stored.to_words().split_whitespace().any(|t| t.starts_with('j')));
    assert_eq!(hash_of(&stored), hash_of(&explicit));
    assert_eq!(translate(&code, &plan, &stored).unwrap().spirv, translate(&code, &plan, &explicit).unwrap().spirv);
    let forms = [
        PaForm { ucp: 0x3F, ..PaForm::default() },
        PaForm { ucp: 0xBF, ..PaForm::default() },
        PaForm { ucp: 0b101, prog_near: true, ..PaForm::default() },
        PaForm { xform: true, xy_clip: true, ..PaForm::default() },
        PaForm { persp_off: true, ..PaForm::default() },
        PaForm { stencil_bit: Some(7), ..PaForm::default() },
        PaForm { stencil_class: Some((0x05, 0x0F)), ..PaForm::default() },
        PaForm { persp_off: true, stencil_class: Some((0xFF, 0xFF)), ..PaForm::default() },
    ];
    for form in forms {
        let mut spec = stored.clone();
        spec.pa_form = form;
        let words = spec.to_words();
        assert!(words.split_whitespace().any(|t| t.starts_with('j')), "{form:?}");
        assert_eq!(Spec::from_words(&words), Some(spec.clone()), "{form:?}");
        assert_ne!(hash_of(&spec), hash_of(&stored), "{form:?}");
        assert_eq!(PaForm::from_bits(form.bits()), Some(form));
    }
    assert_eq!(PaForm::from_bits(0x40), None);
    // A class value without a mask, a value outside its mask, a mask of 0, and a class beside a stencil bit are words `bits` never writes.
    assert_eq!(PaForm::from_bits(1 << 16), None);
    assert_eq!(PaForm::from_bits(1 << 24 | 2 << 16), None);
    assert_eq!(PaForm::from_bits(1 << 24 | 1 << 12), None);
    assert_eq!(PaForm::from_bits(1 << 24 | 1 << 16), Some(PaForm { stencil_class: Some((1, 1)), ..PaForm::default() }));
    assert_eq!(PaForm::from_bits(0xFF << 24 | 0xFF << 16 | 0xFBF), Some(PaForm { ucp: 0xBF, prog_near: true, xform: true, xy_clip: true, persp_off: true, stencil_bit: None, stencil_class: Some((0xFF, 0xFF)) }));
    assert_eq!(PaForm::from_bits(9 << 12), None);
    assert_eq!(PaForm::from_bits(1 << 12), Some(PaForm { stencil_bit: Some(0), ..PaForm::default() }));
    // (A word that names the default form is not one a stored spec writes.)
    let words = format!("{} j0", stored.to_words());
    assert_eq!(Spec::from_words(&words), None);
}

/// The user planes follow the Z planes and the stage's own clip distances: every declared plane is one element of `ClipDistance`, or of
/// `CullDistance` for the cull form; a module of every combination parses, and the form with no user plane has the stored length.
#[test]
fn covpa2v2_ucp_form_declares_the_lengths() {
    let (code, plan) = vertex_code();
    let build = |form: PaForm| {
        let mut spec = vertex_spec();
        spec.pa_form = form;
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.warnings.is_empty(), "{form:?}: {:?}", out.warnings);
        let m = module(&out.spirv);
        (builtin_len(&m, spirv::BuiltIn::ClipDistance), builtin_len(&m, spirv::BuiltIn::CullDistance))
    };
    assert_eq!(build(PaForm::default()), (Some(2), None));
    assert_eq!(build(PaForm { ucp: 0x3F, ..PaForm::default() }), (Some(8), None));
    assert_eq!(build(PaForm { ucp: 0b100101, ..PaForm::default() }), (Some(5), None));
    assert_eq!(build(PaForm { ucp: 0x80 | 0x3F, ..PaForm::default() }), (Some(2), Some(6)));
    assert_eq!(build(PaForm { ucp: 0x80 | 0b11, ..PaForm::default() }), (Some(2), Some(2)));
    assert_eq!(build(PaForm { prog_near: true, ..PaForm::default() }), (Some(2), None));
    assert_eq!(build(PaForm { xform: true, xy_clip: true, ..PaForm::default() }), (Some(6), None));
    assert_eq!(build(PaForm { ucp: 0x3F, xform: true, xy_clip: true, ..PaForm::default() }), (Some(12), None));
    // With the stage's own distances (clip 0 and 1, cull 2 and 3 of the layout) the form's follow them.
    let mut spec = vertex_spec();
    spec.vs_out = Some(0b11 | 0b1100 << 8 | 1 << 22);
    spec.pa_form = PaForm { ucp: 0x3F, ..PaForm::default() };
    let words = [0xF800_0000 | (12 << 4) | 0xF | (1 << 11), 0x0302_0100, 0xF800_0000 | (13 << 4) | 0xF | (1 << 11), 0x0302_0100, 0xBF81_0000];
    let code = crate::decode_program(&words).unwrap();
    let plan = crate::analysis::analyze(&code, 2, 0);
    let m = module(&translate(&code, &plan, &spec).unwrap().spirv);
    assert_eq!((builtin_len(&m, spirv::BuiltIn::ClipDistance), builtin_len(&m, spirv::BuiltIn::CullDistance)), (Some(10), Some(2)));
    spec.pa_form.ucp |= 0x80;
    let m = module(&translate(&code, &plan, &spec).unwrap().spirv);
    assert_eq!((builtin_len(&m, spirv::BuiltIn::ClipDistance), builtin_len(&m, spirv::BuiltIn::CullDistance)), (Some(4), Some(8)));
}

/// The vertex form's data is the block after the clip control: a stage with a vertex part sizes its SGPR data to hold it (a uniform buffer
/// of the stored form stays one), and the offsets are the ones the draw writes at.
#[test]
fn covpa2v2_block_layout_is_the_translators() {
    let (code, plan) = vertex_code();
    for bindless in [false, true] {
        assert_eq!(vertex_form_info_offset(&plan, bindless), clip_info_offset(&plan, bindless) + 3);
    }
    assert!(VF_TARGET + 6 == VERTEX_FORM_DWORDS && VF_VIEWPORT + 6 == VF_TARGET && VF_VTE + 1 == VF_VIEWPORT && VF_NEAR_B + 1 == VF_VTE);
    assert!(VF_CONTROL == VF_PLANES + 24 && VF_NEAR_A == VF_CONTROL + 1);
    // The stored form's uniform buffer has the clip control's dword and no more; the form's is longer and is the same kind of binding.
    let stored = vertex_spec();
    let mut form = stored.clone();
    form.pa_form = PaForm { xform: true, ..PaForm::default() };
    let (a, b) = (translate(&code, &plan, &stored).unwrap(), translate(&code, &plan, &form).unwrap());
    assert_eq!(format!("{:?}", a.bindings), format!("{:?}", b.bindings));
    assert_eq!(a.sgpr_pc, b.sgpr_pc);
}

/// The position transform and the programmable near plane are in the module only for the form that has them: the form that changes nothing in
/// the position (user planes only) stores the position as the stored form does.
#[test]
fn covpa2v2_transform_form_reads_the_block() {
    let (code, plan) = vertex_code();
    let count = |form: PaForm| {
        let mut spec = vertex_spec();
        spec.pa_form = form;
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.warnings.is_empty(), "{form:?}: {:?}", out.warnings);
        // OpFDiv (136): the stored form has none; the transform divides by w, and by 1 / w.
        let mut n = 0;
        let mut i = 5;
        while i < out.spirv.len() {
            n += usize::from(out.spirv[i] & 0xFFFF == 136);
            i += ((out.spirv[i] >> 16) as usize).max(1);
        }
        n
    };
    let none = count(PaForm::default());
    assert_eq!(count(PaForm { ucp: 0x3F, ..PaForm::default() }), none);
    assert_eq!(count(PaForm { prog_near: true, ..PaForm::default() }), none);
    assert!(count(PaForm { xform: true, ..PaForm::default() }) >= none + 4);
}

/// PERSP_CORR_DIS: every non-flat input of the pixel form is `NoPerspective` and the perspective barycentric inputs read the linear weights; a
/// flat input and the stored form have neither.
#[test]
fn covpa2v2_persp_off_reads_noperspective() {
    // v_interp_p1_f32 v10, v0, attr0.z; v_interp_p2_f32 v10, v1, attr0.z; exp mrt0 v10 done vm; s_endpgm
    let words = [0xc8280200, 0xc8290201, 0xf800180f, 0x0b0b0b0a, 0xbf810000];
    let code = crate::decode_program(&words).unwrap();
    let plan = crate::analysis::analyze(&code, 0, 0);
    let count = |flat: bool, off: bool, decoration: u32| {
        let mut spec = ps_spec(&[(3, flat)]);
        spec.pa_form.persp_off = off;
        let out = translate(&code, &plan, &spec).unwrap();
        let mut n = 0;
        let mut i = 5;
        while i < out.spirv.len() {
            n += usize::from(out.spirv[i] & 0xFFFF == 71 && out.spirv[i + 2] == decoration);
            i += ((out.spirv[i] >> 16) as usize).max(1);
        }
        n
    };
    // Decoration 13 is NoPerspective, 14 is Flat.
    assert_eq!(count(false, true, 13), count(false, false, 13) + 1);
    assert_eq!(count(true, true, 13), count(true, false, 13));
    assert_eq!(count(true, true, 14), count(true, false, 14));
}
