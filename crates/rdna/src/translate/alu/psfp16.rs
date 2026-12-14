//! The three 16-bit parameter interpolation instructions of VOP3 (RDNA 2 ISA 10.4.3 "Parameter Interpolation on 16-bit data" and 12.12):
//!
//! * `v_interp_p1ll_f16 D, S1 (I), attr`: `D.f32 = P10.f16 * S1.f32 + P0.f16`, both from the parameter cache ("LL: two LDS arguments");
//! * `v_interp_p1lv_f16 D, S1 (I), attr, S2`: `D.f32 = P10.f16 * S1.f32 + (S2.u32 >> (attr_word * 16)).f16` ("LV: one LDS and one VGPR argument":
//!   P0 is the half of the VGPR S2 that attr_word selects);
//! * `v_interp_p2_f16 D, S1 (J), attr, S2`: `D.f16 = P20.f16 * S1.f32 + S2.f32`, "Result is written to the 16 LSBs of the destination VGPR and
//!   hi 16 bits are preserved" with op_sel[3] clear, the 16 MSBs with it set and the low bits preserved.
//!
//! The encoding overloads SRC0 as `{attr_word[1], attr_chan[2], attr[6]}` and SRC1 holds the I or J VGPR (bit 8 of SRC0 is attr_word, 1 the high
//! half); LLVM's MC tests (llvm-gfx1030/gfx10_vop3.txt 7534-7600) encode the VGPR as a 9-bit SRC1 and the third source as a VGPR, with the
//! `neg` and `abs` modifiers on them, CLAMP and the output modifier. P0, P10 and P20 are `mem::fp16_params` (the halves of the vertex stage's
//! 32-bit varyings, read per vertex). Modifiers: `neg`/`abs` of SRC1 and, for p2, SRC2 are applied to the float values; SRC2 of p1lv is two packed
//! halves, so a modifier on it, and any op_sel the ISA gives no meaning (`vgprs`: p1ll and p1lv none, p2 only bit 3) are refused by name.
//! CLAMP and the output modifier apply to the f32 result before it is converted to the f16 half (the float mode's rules when the program has one).
//!
//! Cost per instruction (shader): `mem::fp16_params`, one fused multiply-add, the conversion of p2's half and its merge with the other half.

use super::*;

pub(super) fn interp16<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, v: &V, name: &str) -> R<()> {
    let s0 = u32::from(v.src[0]);
    let (attr, chan, word) = (s0 & 63, (s0 >> 6) & 3, (s0 >> 8) & 1);
    let p2 = name.starts_with("v_interp_p2_f16");
    let two_packed = name == "v_interp_p1lv_f16";
    if v.src[1] < crate::OP_VGPR0 || (p2 || two_packed) && v.src[2] < crate::OP_VGPR0 {
        return Err(format!("ps_interp16_operand_unsized: {name} with an operand that is not a VGPR at {:#x}", ins.pc));
    }
    if v.opsel & if p2 { 7 } else { 15 } != 0 {
        return Err(format!("interp16_operand_unsized: op_sel {:#x} of {name} at {:#x}", v.opsel, ins.pc));
    }
    if two_packed && (v.abs >> 2 & 1 != 0 || v.neg >> 2 & 1 != 0) {
        return Err(format!("ps_interp16_modifier: neg or abs on the packed halves of {name} at {:#x}", ins.pc));
    }
    let [p0, p10, p20] = super::super::mem::fp16_params(tr, ins.pc, attr, chan, word)?;
    let s = fsrc(tr, ins, v, 1)?;
    let f = tr.t.f32;
    if p2 {
        let s2 = fsrc(tr, ins, v, 2)?;
        let r = tr.glsl3(f, GLOp::Fma, p20, s, s2)?;
        let r = result_modifiers(tr, v, r)?;
        let h = f_to_half(tr, r)?;
        return out16(tr, v, h);
    }
    let base = if two_packed {
        let raw = usrc(tr, ins, v, 2)?;
        half_to_f(tr, raw, word == 1)?
    } else {
        p0
    };
    let r = tr.glsl3(f, GLOp::Fma, p10, s, base)?;
    fout(tr, v, r)
}

/// CLAMP and the output modifier of the f32 result (`fout` without the write), the float mode's rules when the program has one.
fn result_modifiers<H: EmissionHook>(tr: &mut T<'_, H>, v: &V, x: Word) -> R<Word> {
    if let Some(fm) = tr.spec.float_mode {
        return super::super::floatmode::f32_result(tr, fm, v.omod, v.clamp, x);
    }
    let mut x = x;
    let k = match v.omod {
        1 => Some(2.0),
        2 => Some(4.0),
        3 => Some(0.5),
        _ => None,
    };
    if let Some(k) = k {
        let kk = tr.f(k);
        x = e(tr.b.f_mul(tr.t.f32, None, x, kk))?;
    }
    if v.clamp {
        let z = tr.f(0.0);
        let o = tr.f(1.0);
        x = tr.glsl3(tr.t.f32, GLOp::NClamp, x, z, o)?;
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::super::super::{translate, Output, PsInput, Spec, FP16_ATTR0, FP16_ATTR1, FP16_DEFAULT1, FP16_ON, FP16_SPRITE0, FP16_SPRITE1, FP16_UNOFFERED};
    use super::super::super::{SPRITE_ON, SPRITE_SEL_NONE};

    const END: u32 = 0xbf81_0000;

    /// A VOP3 16-bit interpolation: `op` the VOP3 opcode (p1ll 0x342, p1lv 0x343, p2 0x35a), the attribute, channel and half in SRC0, `vsrc` the I or J
    /// VGPR in SRC1 and `s2` the VGPR of SRC2; `op_sel` the four op_sel bits.
    fn interp16(op: u32, vdst: u32, vsrc: u32, attr: u32, chan: u32, word: u32, s2: u32, op_sel: u32) -> Vec<u32> {
        vec![0x35 << 26 | op << 16 | op_sel << 11 | vdst, (attr | chan << 6 | word << 8) | (256 + vsrc) << 9 | (256 + s2) << 18]
    }
    const P1LL: u32 = 0x342;
    const P1LV: u32 = 0x343;
    const P2: u32 = 0x35a;

    fn spec(fp16: u8) -> Spec {
        let mut s = super::super::super::tests::ps_spec(&[(0, false)]);
        s.ps_words.fp16 = vec![fp16];
        s
    }

    fn run(words: &[u32], s: &Spec) -> Result<Output, String> {
        let code = crate::decode_program(words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        translate(&code, &plan, s)
    }

    fn glsl(spirv: &[u32]) -> Vec<u32> {
        let (mut out, mut i) = (Vec::new(), 5);
        while i < spirv.len() {
            let (o, n) = (spirv[i] & 0xFFFF, (spirv[i] >> 16) as usize);
            if o == 12 {
                out.push(spirv[i + 4]);
            }
            i += n;
        }
        out
    }
    fn decorated(spirv: &[u32], decoration: u32) -> usize {
        let (mut n, mut i) = (0, 5);
        while i < spirv.len() {
            let (o, w) = (spirv[i] & 0xFFFF, (spirv[i] >> 16) as usize);
            if o == 71 && spirv[i + 2] == decoration {
                n += 1;
            }
            i += w;
        }
        n
    }
    const UNPACK: u32 = 62;
    const PACK: u32 = 58;
    const FMA: u32 = 50;
    const PER_VERTEX: u32 = 5285;
    const FLAT: u32 = 14;
    const BOTH: u8 = FP16_ON | FP16_ATTR0 | FP16_ATTR1;

    fn program(parts: &[Vec<u32>]) -> Vec<u32> {
        let mut w: Vec<u32> = parts.iter().flatten().copied().collect();
        w.push(END);
        w
    }

    /// The two steps of an interpolation of the low half of attribute 0 x: p1ll (I in v0) and p2 (J in v1) with the first step's result in v10.
    #[test]
    fn covspips3_fp16_p1ll_and_p2_read_the_halves_of_each_vertex_and_write_the_chosen_half() {
        let steps = program(&[interp16(P1LL, 10, 0, 0, 0, 0, 0, 0), interp16(P2, 10, 1, 0, 0, 0, 10, 0)]);
        let m = run(&steps, &spec(FP16_ON | FP16_ATTR0)).unwrap();
        let g = glsl(&m.spirv);
        // Three vertices' halves for each instruction, two fused multiply-adds, one conversion to the f16 of p2's result.
        assert_eq!((g.iter().filter(|&&x| x == UNPACK).count(), g.iter().filter(|&&x| x == FMA).count(), g.iter().filter(|&&x| x == PACK).count()), (6, 2, 1));
        assert_eq!(decorated(&m.spirv, PER_VERTEX), 1, "read per vertex, nothing interpolated as a float");
        // op_sel[3] picks the high half of the destination: the same operations, one more shift of the result.
        let hi = program(&[interp16(P1LL, 10, 0, 0, 0, 0, 0, 0), interp16(P2, 10, 1, 0, 0, 0, 10, 8)]);
        let mh = run(&hi, &spec(FP16_ON | FP16_ATTR0)).unwrap();
        assert_ne!(mh.spirv, m.spirv);
        assert_eq!(glsl(&mh.spirv), g);
        // The high half needs ATTR1_VALID.
        let high = program(&[interp16(P1LL, 10, 0, 0, 0, 1, 0, 0)]);
        assert!(run(&high, &spec(BOTH)).is_ok());
        assert!(run(&high, &spec(FP16_ON | FP16_ATTR0)).err().unwrap().starts_with("ps_input_fp16_half_invalid"));
        // P1LV: P0 is the half of the VGPR in SRC2: no per-vertex P0 is needed but P10 still is.
        let lv = program(&[interp16(P1LV, 10, 0, 0, 0, 1, 5, 0)]);
        let ml = run(&lv, &spec(BOTH)).unwrap();
        assert_eq!(glsl(&ml.spirv).iter().filter(|&&x| x == FMA).count(), 1);
    }

    #[test]
    fn covspips3_fp16_flat_constant_and_sprite_inputs() {
        let low = program(&[interp16(P1LL, 10, 0, 0, 0, 0, 0, 0)]);
        // A flat input: one half of the provoking vertex's dword, no per-vertex array.
        let mut s = spec(FP16_ON | FP16_ATTR0);
        s.ps_inputs = vec![PsInput { param: 0, flat: true, default: None }];
        let m = run(&low, &s).unwrap();
        assert_eq!((decorated(&m.spirv, PER_VERTEX), decorated(&m.spirv, FLAT)), (0, 1));
        assert_eq!(glsl(&m.spirv).iter().filter(|&&x| x == UNPACK).count(), 1);
        // A constant input (OFFSET 0x20): the DEFAULT_VAL channel, no input variable at all; its high half is USE_DEFAULT_ATTR1's only.
        let mut c = spec(BOTH);
        c.ps_inputs = vec![PsInput { param: 0, flat: false, default: Some(1) }];
        let m = run(&low, &c).unwrap();
        assert!(glsl(&m.spirv).iter().all(|&x| x != UNPACK));
        let high = program(&[interp16(P1LL, 10, 0, 0, 0, 1, 0, 0)]);
        assert!(run(&high, &c).err().unwrap().starts_with("ps_input_fp16_half_invalid"));
        // USE_DEFAULT_ATTR1 with ATTR1_VALID: the high half is DEFAULT_VAL_ATTR1's constant, whatever the parameter holds.
        let mut d = spec(BOTH | FP16_DEFAULT1 | 3 << 4);
        d.ps_inputs = vec![PsInput { param: 0, flat: false, default: None }];
        let m = run(&high, &d).unwrap();
        assert_eq!(glsl(&m.spirv).iter().filter(|&&x| x == UNPACK).count(), 0);
        // A point sprite channel in either half: the sprite override (here SEL_1 for every channel), rounded to f16; with SEL_NONE the input's own half.
        let mut sp = spec(BOTH | FP16_SPRITE0 | FP16_SPRITE1);
        sp.ps_words.sprite = vec![SPRITE_ON | (1 | 1 << 3 | 1 << 6 | 1 << 9)];
        let m = run(&low, &sp).unwrap();
        assert_eq!(glsl(&m.spirv).iter().filter(|&&x| x == UNPACK).count(), 1, "the override rounds through one f16 conversion, no vertex is read");
        sp.ps_words.sprite = vec![SPRITE_ON | (SPRITE_SEL_NONE | SPRITE_SEL_NONE << 3 | SPRITE_SEL_NONE << 6 | SPRITE_SEL_NONE << 9)];
        let m = run(&low, &sp).unwrap();
        assert_eq!(glsl(&m.spirv).iter().filter(|&&x| x == UNPACK).count(), 3, "SEL_NONE keeps the input's own value");
    }

    #[test]
    fn covspips3_fp16_forms_refuse_by_name() {
        let low = program(&[interp16(P1LL, 10, 0, 0, 0, 0, 0, 0)]);
        // A 16-bit interpolation of an input that is not FP16_INTERP_MODE, and a 32-bit one of an input that is.
        assert!(run(&low, &spec(0)).err().unwrap().starts_with("ps_input_fp16_unset"));
        let p1 = crate::decode_program(&[0xc800_0000 | 10 << 18, END]).unwrap();
        let plan = crate::analysis::analyze(&p1, 0, 0);
        assert!(translate(&p1, &plan, &spec(FP16_ON | FP16_ATTR0)).err().unwrap().starts_with("ps_input_fp16_f32_read"));
        // op_sel the ISA gives no meaning, and neg on the packed halves of p1lv.
        let sel = program(&[interp16(P1LL, 10, 0, 0, 0, 0, 0, 1)]);
        let why = run(&sel, &spec(FP16_ON | FP16_ATTR0)).err().unwrap();
        assert!(why.starts_with("interp16_operand_unsized") || why == "vgpr_vop3_interp_unsized", "{why}");
        // No per-vertex values: a smooth 16-bit input is refused by name, a flat one is not; the geometry-stage route gives them.
        let mut s = spec(FP16_ON | FP16_ATTR0);
        s.barycentric = false;
        assert_eq!(run(&low, &s).err().as_deref(), Some(FP16_UNOFFERED));
        s.bary_gs = true;
        assert!(run(&low, &s).unwrap().bary_gs.is_some());
        s.bary_gs = false;
        s.ps_inputs = vec![PsInput { param: 0, flat: true, default: None }];
        assert!(run(&low, &s).is_ok());
    }

    /// The number of instructions of SPIR-V opcode `op`.
    fn count_op(spirv: &[u32], op: u32) -> usize {
        let (mut n, mut i) = (0, 5);
        while i < spirv.len() {
            let (o, w) = (spirv[i] & 0xFFFF, (spirv[i] >> 16) as usize);
            if o == op {
                n += 1;
            }
            i += w.max(1);
        }
        n
    }
    const F_SUB: u32 = 131;

    /// N22-PS3: a 16-bit input beside the passthrough form reads the raw halves of vertices 0, 1 and 2 (no differences), a flat word notwithstanding; beside a
    /// CYL_WRAP channel the exact halves of vertices 1 and 2 are wrapped before they are differenced; without per-vertex values each is refused by its own
    /// name. Must change nothing: the plain smooth input keeps its two differences and its one fused multiply-add.
    #[test]
    fn n22ps3_fp16_passthrough_and_wrapped_channels_compose_with_the_halves() {
        use super::super::super::{CYL_WRAP_UNOFFERED, PASSTHROUGH_UNOFFERED};
        let low = program(&[interp16(P1LL, 10, 0, 0, 0, 0, 0, 0)]);
        let plain = run(&low, &spec(FP16_ON | FP16_ATTR0)).unwrap();
        let base = count_op(&plain.spirv, F_SUB);
        assert!(base >= 2, "the two differences of the smooth input");
        assert_eq!((glsl(&plain.spirv).iter().filter(|&&x| x == FMA).count(), glsl(&plain.spirv).iter().filter(|&&x| x == UNPACK).count()), (1, 3));
        // The passthrough form (the word is flat by FLAT_SHADE): three raw halves, no subtraction, read per vertex.
        let mut pt = spec(FP16_ON | FP16_ATTR0);
        pt.ps_inputs = vec![PsInput { param: 0, flat: true, default: None }];
        pt.ps_words.passthrough = vec![1];
        let m = run(&low, &pt).unwrap();
        assert_eq!((count_op(&m.spirv, F_SUB), glsl(&m.spirv).iter().filter(|&&x| x == FMA).count(), glsl(&m.spirv).iter().filter(|&&x| x == UNPACK).count()), (base - 2, 1, 3));
        assert_eq!((decorated(&m.spirv, PER_VERTEX), decorated(&m.spirv, FLAT)), (1, 0), "read per vertex, not the provoking vertex's");
        // The strict-order form reads the same values.
        pt.ps_words.passthrough = vec![2];
        assert_eq!(run(&low, &pt).unwrap().spirv, m.spirv);
        // p2 of the passthrough input: P20 is vertex 2's raw half.
        let both = program(&[interp16(P1LL, 10, 0, 0, 0, 0, 0, 0), interp16(P2, 10, 1, 0, 0, 0, 10, 0)]);
        pt.ps_words.passthrough = vec![1];
        let two_steps = run(&both, &pt).unwrap();
        let smooth_two = run(&both, &spec(FP16_ON | FP16_ATTR0)).unwrap();
        assert!(count_op(&two_steps.spirv, F_SUB) < count_op(&smooth_two.spirv, F_SUB), "no differences for the raw values");
        // Without per-vertex values the passthrough form is refused by its own name.
        pt.barycentric = false;
        assert_eq!(run(&low, &pt).err().as_deref(), Some(PASSTHROUGH_UNOFFERED));
        // A wrapped channel (bit 0 of channel 0): the module differs from the plain one, with more subtractions (the wrap's own); channel 1 is not wrapped.
        let mut wr = spec(FP16_ON | FP16_ATTR0);
        wr.ps_words.cyl_wrap = vec![1];
        let w = run(&low, &wr).unwrap();
        assert!(count_op(&w.spirv, F_SUB) > base);
        assert_ne!(w.spirv, plain.spirv);
        let other = program(&[interp16(P1LL, 10, 0, 0, 1, 0, 0, 0)]);
        assert_eq!(count_op(&run(&other, &wr).unwrap().spirv, F_SUB), base, "a channel whose bit is clear is not wrapped");
        wr.barycentric = false;
        assert_eq!(run(&low, &wr).err().as_deref(), Some(CYL_WRAP_UNOFFERED));
        // The high half of a wrapped channel wraps too, from its own exact halves.
        let mut hi = spec(BOTH);
        hi.ps_words.cyl_wrap = vec![1];
        let high = program(&[interp16(P1LL, 10, 0, 0, 0, 1, 0, 0)]);
        assert!(count_op(&run(&high, &hi).unwrap().spirv, F_SUB) > base);
    }

    /// N22-PS3: FP16_INTERP_MODE without ATTR0_VALID is the input whose valid half is the high one (or none): a program that reads the high half works, one that
    /// reads the low half is refused by the half's name, as before. Must change nothing: the word with ATTR0_VALID reads both as before.
    #[test]
    fn n22ps3_fp16_without_attr0_valid_reads_only_the_halves_it_marks() {
        let low = program(&[interp16(P1LL, 10, 0, 0, 0, 0, 0, 0)]);
        let high = program(&[interp16(P1LL, 10, 0, 0, 0, 1, 0, 0)]);
        let only_high = spec(FP16_ON | FP16_ATTR1);
        assert!(run(&high, &only_high).is_ok());
        assert!(run(&low, &only_high).err().unwrap().starts_with("ps_input_fp16_half_invalid"));
        let none = spec(FP16_ON);
        assert!(run(&low, &none).err().unwrap().starts_with("ps_input_fp16_half_invalid"));
        assert!(run(&high, &none).err().unwrap().starts_with("ps_input_fp16_half_invalid"));
        assert!(run(&low, &spec(BOTH)).is_ok() && run(&high, &spec(BOTH)).is_ok());
    }

    /// The words: a 16-bit interpolant is a word of its own and reads back equal; a word of an earlier form reads back as it was.
    #[test]
    fn covspips3_fp16_words_round_trip_and_leave_earlier_words_alone() {
        let plain = spec(0);
        assert!(plain.ps_words.is_default());
        let mut a = spec(FP16_ON | FP16_ATTR0 | FP16_ATTR1 | FP16_DEFAULT1 | 2 << 4);
        a.ps_words.sprite = vec![SPRITE_ON | 2];
        for fp16 in [vec![0x07], vec![0x00, 0xff], vec![0x0b]] {
            a.ps_words.fp16 = fp16;
            let line = a.to_words();
            assert_eq!(Spec::from_words(&line).unwrap().ps_words, a.ps_words, "{line}");
            assert_ne!(line, plain.to_words());
        }
        a.ps_words.sprite = Vec::new();
        a.ps_words.pos_center = true;
        assert_eq!(Spec::from_words(&a.to_words()).unwrap().ps_words, a.ps_words);
        assert_eq!(Spec::from_words(&a.to_words()).unwrap().ps_words.fp16_of(0), 0xff.min(a.ps_words.fp16_of(0)));
        // The earlier forms' words are what they were: no fifth field.
        let mut old = spec(0);
        old.ps_words.passthrough = vec![2];
        assert!(old.to_words().contains(" p0.-.2"), "{}", old.to_words());
    }
}
