//! One test per width class, each with a positive control (the same program shape with a narrower operand gives the smaller
//! number). Sources are in the pass's doc comments.
use super::*;
use crate::{decode_program, Enc, Ext, Inst};

fn op_of(enc: Enc, name: &str) -> u32 {
    let n = if enc == Enc::Vop3 { 1024 } else { 256 };
    (0..n).find(|&op| Inst { enc, op, pc: 0, len: 1, w0: 0, w1: 0, lit: None, ext: Ext::None, nsa: [0; 12] }.base_name() == Some(name)).unwrap_or_else(|| panic!("no {name}")) as u32
}
const END: u32 = 0xBF81_0000;
const fn v(n: u32) -> u32 {
    256 + n
}
fn ext(words: &[u32]) -> Result<u32, &'static str> {
    let mut w = words.to_vec();
    w.push(END);
    vgpr_extent_words(&w).map_err(|r| r.name)
}
fn vop1(name: &str, vdst: u32, src0: u32) -> Vec<u32> {
    vec![0x3F << 25 | vdst << 17 | op_of(Enc::Vop1, name) << 9 | src0]
}
fn vop2(name: &str, vdst: u32, src0: u32, vsrc1: u32) -> Vec<u32> {
    vec![op_of(Enc::Vop2, name) << 25 | vdst << 17 | vsrc1 << 9 | src0]
}
fn vopc(name: &str, src0: u32, vsrc1: u32) -> Vec<u32> {
    vec![0x3E << 25 | op_of(Enc::Vopc, name) << 17 | vsrc1 << 9 | src0]
}
/// A native VOP3 op by name.
fn vop3(name: &str, vdst: u32, s: [u32; 3]) -> Vec<u32> {
    vec![0x35 << 26 | op_of(Enc::Vop3, name) << 16 | vdst, s[0] | s[1] << 9 | s[2] << 18]
}
fn ds(name: &str, vdst: u32, addr: u32, d0: u32, d1: u32) -> Vec<u32> {
    vec![0x36 << 26 | op_of(Enc::Ds, name) << 18, addr | d0 << 8 | d1 << 16 | vdst << 24]
}
fn mubuf(name: &str, vdst: u32, vaddr: u32, offen: bool, idxen: bool, tfe: bool) -> Vec<u32> {
    vec![0x38 << 26 | op_of(Enc::Mubuf, name) << 18 | u32::from(offen) << 12 | u32::from(idxen) << 13, vaddr | vdst << 8 | u32::from(tfe) << 23]
}
fn global(name: &str, vdst: u32, addr: u32, data: u32, saddr: u32, glc: bool) -> Vec<u32> {
    vec![0x37 << 26 | 2 << 14 | op_of(Enc::Global, name) << 18 | u32::from(glc) << 16, addr | data << 8 | saddr << 16 | vdst << 24]
}
struct Img {
    name: &'static str,
    dmask: u32,
    dim: u32,
    vdata: u32,
    vaddr: u32,
    nsa: Vec<u32>,
    tfe: bool,
    lwe: bool,
    a16: bool,
    d16: bool,
}
fn img(name: &'static str, dim: u32, dmask: u32, vdata: u32, vaddr: u32) -> Img {
    Img { name, dmask, dim, vdata, vaddr, nsa: vec![], tfe: false, lwe: false, a16: false, d16: false }
}
impl Img {
    fn words(&self) -> Vec<u32> {
        let op = op_of(Enc::Mimg, self.name);
        let nsa_dw = self.nsa.len().div_ceil(4) as u32;
        let w0 = 0x3C << 26 | (op & 0x7F) << 18 | (op >> 7) | nsa_dw << 1 | self.dim << 3 | self.dmask << 8 | u32::from(self.tfe) << 16 | u32::from(self.lwe) << 17;
        let w1 = self.vaddr | self.vdata << 8 | u32::from(self.a16) << 30 | u32::from(self.d16) << 31;
        let mut out = vec![w0, w1];
        for k in 0..nsa_dw as usize {
            let mut w = 0;
            for b in 0..4 {
                w |= self.nsa.get(4 * k + b).copied().unwrap_or(0) << (8 * b);
            }
            out.push(w);
        }
        out
    }
}
fn exp(en: u32, compr: bool, s: [u32; 4]) -> Vec<u32> {
    vec![0x3E << 26 | en | 0 << 4 | u32::from(compr) << 10, s[0] | s[1] << 8 | s[2] << 16 | s[3] << 24]
}

/// Plain 32-bit forms: `v_mov_b32 v7, v3` names v7 (RDNA2 ISA 12.8); the extent is the highest index plus one.
#[test]
fn a_32_bit_operand_is_one_vgpr() {
    assert_eq!(ext(&vop1("v_mov_b32", 7, v(3))), Ok(8));
    assert_eq!(ext(&vop1("v_mov_b32", 2, v(9))), Ok(10)); // a source counts too
    assert_eq!(ext(&vop1("v_mov_b32", 2, 128 + 5)), Ok(3)); // an inline constant is no VGPR
    assert_eq!(ext(&vop2("v_add_u32", 1, v(4), 6)), Ok(7)); // VSRC1 [16:9] is always a VGPR
    assert_eq!(ext(&[END]), Ok(0));
    // A 32-bit compare names its two sources; v_cmp_lt_f64 names pairs (control below).
    assert_eq!(ext(&vopc("v_cmp_lt_f32", v(2), 5)), Ok(6));
}

/// 64-bit operands are VGPR pairs (RDNA2 ISA 12.12, `D.d = S0.d + S1.d`); the 32-bit twin of the same shape names one.
#[test]
fn a_64_bit_operand_is_a_pair() {
    let f64 = ext(&vop3("v_add_f64", 2, [v(4), v(6), 0]));
    assert_eq!(f64, Ok(8)); // v[6:7]
    let f32 = ext(&vop3("v_add_f32", 2, [v(4), v(6), 0]));
    assert_eq!(f32, Ok(7));
    // The destination is a pair too.
    assert_eq!(ext(&vop3("v_add_f64", 10, [v(0), v(2), 0])), Ok(12));
    // V_LDEXP_F64: S1 is a 32-bit integer, so v9 is one dword.
    assert_eq!(ext(&vop3("v_ldexp_f64", 0, [v(2), v(9), 0])), Ok(10));
    // V_MAD_U64_U32: S0, S1 32-bit, S2 and D 64-bit.
    assert_eq!(ext(&vop3("v_mad_u64_u32", 0, [v(1), v(2), v(4)])), Ok(6));
    // Conversions: v_cvt_f64_f32 writes a pair and reads one dword; v_cvt_f32_f64 the other way.
    assert_eq!(ext(&vop1("v_cvt_f64_f32", 4, v(1))), Ok(6));
    assert_eq!(ext(&vop1("v_cvt_f32_f64", 1, v(4))), Ok(6));
    // Compares: v_cmp_lt_f64 pairs both; V_CMP_CLASS_F64 pairs S0 only.
    assert_eq!(ext(&vopc("v_cmp_lt_f64", v(2), 5)), Ok(7));
    assert_eq!(ext(&vopc("v_cmp_class_f64", v(2), 8)), Ok(9));
    // A 64-bit shift: the count (S0) is 32-bit, the value (S1) 64-bit.
    assert_eq!(ext(&vop3("v_lshlrev_b64", 0, [v(7), v(2), 0])), Ok(8));
}

/// V_MQSAD_U32_U8 has a 128-bit D and S2 and a 64-bit S0 (RDNA2 ISA 12.12, 373).
#[test]
fn a_128_bit_alu_operand_is_four() {
    assert_eq!(ext(&vop3("v_mqsad_u32_u8", 4, [v(0), v(2), v(8)])), Ok(12)); // S2 v[8:11]
    assert_eq!(ext(&vop3("v_mqsad_u32_u8", 4, [v(0), v(2), v(0)])), Ok(8)); // D v[4:7]
    // V_QSAD_PK_U16_U8: S2 and D are 64-bit.
    assert_eq!(ext(&vop3("v_qsad_pk_u16_u8", 0, [v(0), v(2), v(8)])), Ok(10));
}

/// VOP3 reads the source slots the op has; a slot it does not read can hold anything. Scalar slots refuse a VGPR code.
#[test]
fn vop3_slots_and_scalar_slots() {
    // v_mul_lo_u32 reads two sources: the third field is not named.
    assert_eq!(ext(&vop3("v_mul_lo_u32", 1, [v(2), v(3), v(30)])), Ok(4));
    // v_mad_u32_u24 reads three.
    assert_eq!(ext(&vop3("v_mad_u32_u24", 1, [v(2), v(3), v(30)])), Ok(31));
    // v_readlane_b32: SRC0 is the VGPR, SRC1 the lane select (scalar); the destination is an SGPR.
    assert_eq!(ext(&vop3("v_readlane_b32", 100, [v(9), 128 + 3, 0])), Ok(10));
    assert_eq!(ext(&vop3("v_readlane_b32", 100, [v(9), v(3), 0])), Err("vgpr_scalar_slot_names_vgpr"));
    // v_writelane_b32 writes a VGPR from scalars.
    assert_eq!(ext(&vop3("v_writelane_b32", 5, [3, 128 + 7, 0])), Ok(6));
    // v_cndmask_b32 in VOP3: the condition (S2) is a mask in SGPRs.
    assert_eq!(ext(&vop3("v_cndmask_b32", 1, [v(2), v(3), 106])), Ok(4));
    assert_eq!(ext(&vop3("v_cndmask_b32", 1, [v(2), v(3), v(8)])), Err("vgpr_scalar_slot_names_vgpr"));
}

/// M0-relative indexing has no static bound (RDNA2 ISA 12.8, VGPR Indexing table).
#[test]
fn m0_relative_indexing_is_refused_by_name() {
    for n in ["v_movrels_b32", "v_movreld_b32", "v_movrelsd_b32", "v_movrelsd_2_b32", "v_swaprel_b32"] {
        assert_eq!(ext(&vop1(n, 5, v(7))), Err("vgpr_index_dynamic"), "{n}");
    }
    // The control: v_swap_b32 names its two registers.
    assert_eq!(ext(&vop1("v_swap_b32", 5, v(7))), Ok(8));
}

/// `vgpr_extent_bounded`: the relative forms are walked with their explicit D and S0 registers named and `relative` set; a program
/// with none is as `vgpr_extent` gives it (the control), and `vgpr_extent` itself still refuses.
#[test]
fn bounded_extent_names_the_relative_forms_bases_and_flags_them() {
    let bounded = |words: &[u32]| {
        let mut w = words.to_vec();
        w.push(END);
        vgpr_extent_bounded_words(&w).map_err(|r| r.name)
    };
    for n in ["v_movrels_b32", "v_movreld_b32", "v_movrelsd_b32", "v_movrelsd_2_b32", "v_swaprel_b32"] {
        // v5 (D) and v7 (S0): the bases name v7, so 8; the reach past them is the allocation's.
        assert_eq!(bounded(&vop1(n, 5, v(7))), Ok(Extent { fixed: 8, relative: true }), "{n}");
        assert_eq!(bounded(&vop1(n, 11, v(2))), Ok(Extent { fixed: 12, relative: true }), "{n} D highest");
        assert_eq!(ext(&vop1(n, 5, v(7))), Err("vgpr_index_dynamic"), "{n}");
    }
    // The control: no relative form, the same number as `vgpr_extent` and `relative` clear.
    assert_eq!(bounded(&vop1("v_swap_b32", 5, v(7))), Ok(Extent { fixed: 8, relative: false }));
    assert_eq!(ext(&vop1("v_swap_b32", 5, v(7))), Ok(8));
    // A relative form among other instructions: the largest of all of them.
    let mut w = vop1("v_movrels_b32", 5, v(7));
    w.extend(vop2("v_add_f32", 20, v(1), 3));
    assert_eq!(bounded(&w), Ok(Extent { fixed: 21, relative: true }));
}

/// DPP and SDWA take SRC0 from the extension dword; a 64-bit operand with one is refused.
#[test]
fn extension_dwords_name_their_source() {
    // v_mov_b32_dpp v1, v12 (DPP16: SRC0 field 250, the VGPR in the dword's [7:0]).
    let w = [0x3F << 25 | 1 << 17 | op_of(Enc::Vop1, "v_mov_b32") << 9 | 250, 12];
    assert_eq!(ext(&w), Ok(13));
    // SDWA with S0 [23] = 1: SRC0 is an SGPR, not v12.
    let w = [0x3F << 25 | 1 << 17 | op_of(Enc::Vop1, "v_mov_b32") << 9 | 249, 12 | 1 << 23];
    assert_eq!(ext(&w), Ok(2));
    let w = [0x3F << 25 | 4 << 17 | op_of(Enc::Vop1, "v_trunc_f64") << 9 | 250, 12];
    assert_eq!(ext(&w), Err("vgpr_ext_on_wide_operand"));
}

/// VINTRP (RDNA2 ISA 10.4, Table 53): VSRC is a VGPR for p1 and p2; for v_interp_mov_f32 it selects P10/P20/P0.
#[test]
fn interpolation_sources() {
    let vi = |name: &str, vdst: u32, vsrc: u32| vec![0xC800_0000 | vdst << 18 | op_of(Enc::Vintrp, name) << 16 | vsrc];
    assert_eq!(ext(&vi("v_interp_p1_f32", 2, 6)), Ok(7));
    assert_eq!(ext(&vi("v_interp_p2_f32", 2, 6)), Ok(7));
    assert_eq!(ext(&vi("v_interp_mov_f32", 2, 1)), Ok(3));
}

/// Buffer data widths and VADDR (RDNA2 ISA 8.1, 13.6): x4 is four VGPRs; the one-dword load is the control.
#[test]
fn buffer_widths() {
    assert_eq!(ext(&mubuf("buffer_load_dwordx4", 4, 0, false, false, false)), Ok(8));
    assert_eq!(ext(&mubuf("buffer_load_dword", 4, 0, false, false, false)), Ok(5));
    assert_eq!(ext(&mubuf("buffer_load_dwordx3", 4, 0, false, false, false)), Ok(7));
    // VADDR counts when OFFEN or IDXEN is set, two VGPRs when both.
    assert_eq!(ext(&mubuf("buffer_load_dword", 1, 9, true, false, false)), Ok(10));
    assert_eq!(ext(&mubuf("buffer_load_dword", 1, 9, true, true, false)), Ok(11));
    assert_eq!(ext(&mubuf("buffer_load_dword", 1, 9, false, false, false)), Ok(2));
    // TFE adds the status dword after the data.
    assert_eq!(ext(&mubuf("buffer_load_dwordx4", 4, 0, false, false, true)), Ok(9));
    // Stores read the data VGPRs; TFE on a store is not sized.
    assert_eq!(ext(&mubuf("buffer_store_dwordx2", 6, 0, false, false, false)), Ok(8));
    assert_eq!(ext(&mubuf("buffer_store_dword", 6, 0, false, false, true)), Err("vgpr_tfe_on_store_unsized"));
    // Format loads: xyz is three; the D16 form packs two per VGPR, so xyz is two.
    assert_eq!(ext(&mubuf("buffer_load_format_xyz", 4, 0, false, false, false)), Ok(7));
    assert_eq!(ext(&mubuf("buffer_load_format_d16_xyz", 4, 0, false, false, false)), Ok(6));
    assert_eq!(ext(&mubuf("buffer_load_format_d16_xyzw", 4, 0, false, false, false)), Ok(6));
    // A compare-swap sends data and compare; the x2 form four dwords.
    assert_eq!(ext(&mubuf("buffer_atomic_cmpswap", 4, 0, false, false, false)), Ok(6));
    assert_eq!(ext(&mubuf("buffer_atomic_cmpswap_x2", 4, 0, false, false, false)), Ok(8));
    assert_eq!(ext(&mubuf("buffer_atomic_add", 4, 0, false, false, false)), Ok(5));
}

/// Image data: DMASK components, D16 halves the VGPRs, TFE adds one (RDNA2 ISA 8.2.1, 8.2.5, 13.7).
#[test]
fn image_data_widths() {
    // 2D sample: two address dwords at v0, data v[4:7] for DMASK 0xF.
    assert_eq!(ext(&img("image_sample", 1, 0xF, 4, 0).words()), Ok(8));
    // DMASK 0x5 is two components.
    assert_eq!(ext(&img("image_sample", 1, 0x5, 4, 0).words()), Ok(6));
    // D16 packs two per VGPR: four components take two.
    let mut i = img("image_sample", 1, 0xF, 4, 0);
    i.d16 = true;
    assert_eq!(ext(&i.words()), Ok(6));
    // Three components under D16 take two; DMASK 0x1 one.
    let mut i = img("image_sample", 1, 0x7, 4, 0);
    i.d16 = true;
    assert_eq!(ext(&i.words()), Ok(6));
    let mut i = img("image_sample", 1, 0x1, 4, 0);
    i.d16 = true;
    assert_eq!(ext(&i.words()), Ok(5));
    // TFE adds the status dword.
    let mut i = img("image_sample", 1, 0xF, 4, 0);
    i.tfe = true;
    assert_eq!(ext(&i.words()), Ok(9));
    // LWE has no status location in the ISA: refused. A16 not sized.
    let mut i = img("image_sample", 1, 0xF, 4, 0);
    i.lwe = true;
    assert_eq!(ext(&i.words()), Err("vgpr_mimg_lwe_unsized"));
    let mut i = img("image_sample", 1, 0xF, 4, 0);
    i.a16 = true;
    assert_eq!(ext(&i.words()), Err("vgpr_mimg_a16_unsized"));
    // A gather returns four elements whatever DMASK says; get_lod two values.
    assert_eq!(ext(&img("image_gather4", 1, 0x1, 4, 0).words()), Ok(8));
    assert_eq!(ext(&img("image_get_lod", 1, 0x3, 4, 0).words()), Ok(6));
    // Stores send DMASK-many dwords; D16 on a pck form is not allowed.
    assert_eq!(ext(&img("image_store", 1, 0xF, 8, 0).words()), Ok(12));
    let mut i = img("image_load_pck", 1, 0xF, 8, 0);
    i.d16 = true;
    assert_eq!(ext(&i.words()), Err("vgpr_mimg_d16_op_not_allowed"));
    // Atomics: DMASK is the dword count (0x3 for a 32-bit compare-swap).
    assert_eq!(ext(&img("image_atomic_cmpswap", 1, 0x3, 6, 0).words()), Ok(8));
}

/// Image addresses: contiguous from VADDR with the counts of RDNA2 ISA 8.2.3 to 8.2.5; the NSA form names each.
#[test]
fn image_address_lists() {
    // image_sample_c_b_o on a 2D image: offset + bias + z-compare + x, y = 5 dwords from v10, data v0.
    assert_eq!(ext(&img("image_sample_c_b_o", 1, 0x1, 0, 10).words()), Ok(15));
    // The plain sample with the same VADDR names two.
    assert_eq!(ext(&img("image_sample", 1, 0x1, 0, 10).words()), Ok(12));
    // sample_l adds the lod; sample_lz does not.
    assert_eq!(ext(&img("image_sample_l", 1, 0x1, 0, 10).words()), Ok(13));
    assert_eq!(ext(&img("image_sample_lz", 1, 0x1, 0, 10).words()), Ok(12));
    // sample_d 2D: four derivative dwords + x, y; 3D: six + three; 1D: two + one.
    assert_eq!(ext(&img("image_sample_d", 1, 0x1, 0, 10).words()), Ok(16));
    assert_eq!(ext(&img("image_sample_d", 2, 0x1, 0, 10).words()), Ok(19));
    assert_eq!(ext(&img("image_sample_d", 0, 0x1, 0, 10).words()), Ok(13));
    // Cube derivatives are not in the ISA table.
    assert_eq!(ext(&img("image_sample_d", 3, 0x1, 0, 10).words()), Err("vgpr_mimg_cube_derivative_unsized"));
    // image_load on a 2D MSAA array takes four (x, y, slice, fragid); load_mip on 2D adds the mip level.
    assert_eq!(ext(&img("image_load", 7, 0x1, 0, 10).words()), Ok(14));
    assert_eq!(ext(&img("image_load_mip", 1, 0x1, 0, 10).words()), Ok(13));
    // NSA: each address VGPR is named, the fields not needed are not.
    let mut i = img("image_sample", 1, 0x1, 0, 20);
    i.nsa = vec![30, 5, 5, 5];
    assert_eq!(ext(&i.words()), Ok(31)); // v20, v30
    // The same instruction in the contiguous form names v20, v21 only.
    assert_eq!(ext(&img("image_sample", 1, 0x1, 0, 20).words()), Ok(22));
    // An address list longer than the NSA dwords hold is refused (3 dwords hold 5; sample_d on 3D wants 9).
    let mut i = img("image_sample_d", 2, 0x1, 0, 20);
    i.nsa = vec![30, 31, 32, 33];
    assert_eq!(ext(&i.words()), Err("vgpr_mimg_nsa_short"));
    // image_sample_cd and the 16-bit gradient forms are not in the table.
    assert_eq!(ext(&img("image_sample_cd", 1, 0x1, 0, 10).words()), Err("vgpr_mimg_cd_unsized"));
}

/// DS: data and result widths by type; the two-result forms double (RDNA2 ISA 10.4.3, 12.13).
#[test]
fn ds_widths() {
    assert_eq!(ext(&ds("ds_read_b32", 3, 1, 0, 0)), Ok(4));
    assert_eq!(ext(&ds("ds_read_b64", 4, 1, 0, 0)), Ok(6));
    assert_eq!(ext(&ds("ds_read_b128", 4, 1, 0, 0)), Ok(8));
    // read2_b32 returns two dwords (RETURN_DATA[0], [1]); read2_b64 four.
    assert_eq!(ext(&ds("ds_read2_b32", 4, 1, 0, 0)), Ok(6));
    assert_eq!(ext(&ds("ds_read2_b64", 4, 1, 0, 0)), Ok(8));
    // write2_b64: DATA0 and DATA1 pairs.
    assert_eq!(ext(&ds("ds_write2_b64", 0, 1, 4, 8)), Ok(10));
    assert_eq!(ext(&ds("ds_write2_b32", 0, 1, 4, 8)), Ok(9));
    // A 64-bit atomic with return: data pair and result pair.
    assert_eq!(ext(&ds("ds_add_rtn_u64", 6, 1, 2, 0)), Ok(8));
    assert_eq!(ext(&ds("ds_add_u64", 6, 1, 2, 0)), Ok(4)); // no return: VDST not named
    // cmpst names both data operands; wrxchg2 returns two.
    assert_eq!(ext(&ds("ds_cmpst_rtn_b32", 0, 1, 2, 7)), Ok(8));
    assert_eq!(ext(&ds("ds_wrxchg2_rtn_b32", 5, 1, 2, 3)), Ok(7));
    // ADD_TID forms take no VGPR address (10.4.3): the write names DATA0, the read VDST.
    assert_eq!(ext(&ds("ds_write_addtid_b32", 20, 30, 4, 25)), Ok(5));
    assert_eq!(ext(&ds("ds_read_addtid_b32", 20, 30, 4, 25)), Ok(21));
    // The forms the ISA text does not size are refused.
    assert_eq!(ext(&ds("ds_gws_init", 0, 1, 2, 3)), Err("vgpr_ds_gds_op_unsized"));
    assert_eq!(ext(&ds("ds_add_src2_u32", 0, 1, 2, 3)), Err("vgpr_ds_src2_unsized"));
}

/// GLOBAL (RDNA2 ISA 13.8): ADDR is a pair without SADDR and one offset VGPR with it; atomics return one operand's width.
#[test]
fn global_widths() {
    assert_eq!(ext(&global("global_load_dwordx2", 4, 10, 0, 0x7F, false)), Ok(12)); // addr v[10:11], dst v[4:5]
    assert_eq!(ext(&global("global_load_dwordx2", 4, 10, 0, 125, false)), Ok(12)); // SADDR NULL
    assert_eq!(ext(&global("global_load_dwordx2", 4, 10, 0, 6, false)), Ok(11)); // SADDR s6: one offset VGPR
    assert_eq!(ext(&global("global_load_dwordx4", 20, 10, 0, 6, false)), Ok(24));
    assert_eq!(ext(&global("global_store_dwordx3", 0, 2, 8, 6, false)), Ok(11));
    // cmpswap: data pair; the return is one dword, named only with GLC.
    assert_eq!(ext(&global("global_atomic_cmpswap", 30, 2, 8, 6, false)), Ok(10));
    assert_eq!(ext(&global("global_atomic_cmpswap", 30, 2, 8, 6, true)), Ok(31));
    // ADDTID: no VGPR address (13.8.2); the load names VDST, the store DATA, one dword.
    assert_eq!(ext(&global("global_load_dword_addtid", 30, 2, 8, 6, false)), Ok(31));
    assert_eq!(ext(&global("global_store_dword_addtid", 30, 2, 8, 6, false)), Ok(9));
}

/// Export sources (RDNA2 ISA 11.1): COMPR=0 EN bit per source; COMPR=1 EN[0] and EN[2] enable the two packed sources.
#[test]
fn export_sources() {
    assert_eq!(ext(&exp(0xF, false, [4, 5, 6, 7])), Ok(8));
    assert_eq!(ext(&exp(0x1, false, [4, 40, 40, 40])), Ok(5));
    assert_eq!(ext(&exp(0x3, true, [9, 40, 40, 40])), Ok(10)); // one packed VGPR
    assert_eq!(ext(&exp(0xF, true, [9, 12, 40, 40])), Ok(13));
    assert_eq!(ext(&exp(0x1, true, [9, 12, 40, 40])), Err("vgpr_export_en_invalid"));
}

/// A name the pass has no width for is refused (here: the opcode has no name).
#[test]
fn an_unnamed_opcode_is_refused() {
    let code = decode_program(&[0x7E00_0000 | 0xFF << 9, END]).unwrap();
    // VOP1 opcode 0xFF has no name in the gfx10 table.
    assert_eq!(vgpr_extent(&code), Err(VgprRefusal { name: "vgpr_unknown_opcode", pc: 0 }));
}

// ---- the probe ----

fn rd32(b: &[u8], at: usize) -> Option<u32> {
    b.get(at..at.checked_add(4)?).map(|x| u32::from_le_bytes([x[0], x[1], x[2], x[3]]))
}

/// The SH pairs of a game object: the count at 0x5c, the pointer at 0x20 (an offset from the field's own address), as
/// `store::wholeset::file_header` reads them.
fn object_sh_pairs(object: &[u8]) -> Option<Vec<(u32, u32)>> {
    let count = usize::from(*object.get(0x5c)?);
    let off = u64::from_le_bytes(object.get(0x20..0x28)?.try_into().ok()?);
    let at = 0x20u64.checked_add(off)? as usize;
    let end = at.checked_add(8 * count)?;
    if at < 0x60 || end > object.len() {
        return None;
    }
    Some(object[at..end].chunks_exact(8).map(|p| (rd32(p, 0).unwrap(), rd32(p, 4).unwrap())).collect())
}

fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut names: Vec<_> = rd.filter_map(Result::ok).collect();
    names.sort_by_key(|e| e.file_name());
    for e in names {
        let p = e.path();
        if e.file_type().is_ok_and(|t| t.is_dir()) {
            walk(&p, out);
        } else if p.extension().is_some_and(|x| x == "csdr") && !p.file_stem().is_some_and(|s| s.to_string_lossy().ends_with("_trinity")) {
            out.push(p);
        }
    }
}

fn fnv(words: &[u32]) -> u64 {
    words.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, w| (h ^ u64::from(*w)).wrapping_mul(0x100_0000_01b3))
}

/// Research probe (ignored; `DS_VGPR_GAME` names the game's folder, `DS_VGPR_OUT` the output folder): runs `vgpr_extent` over every
/// program of the game's `.csdr` bundles (the console variants' `_trinity` files left out, as the whole set does) and writes
/// `vgpr-extent.tsv` and `vgpr-extent.md`. Columns: file, index in the bundle, stage, code words, code hash, extent or the
/// refusal, the refusal's pc, the stage's RSRC1 (compute SH pair 0x212, pixel 0x0a, NGG 0x8a: the pairs next to the RSRC2 pairs
/// the store reads), its VGPRS field [5:0], (VGPRS+1) * granule for each generation's text and wave size, and whether the
/// extent fits under both readings, only the RDNA2 one, or neither, for each wave size. The wave size is not in the SH pairs
/// (compute: the dispatch sets it), so both are given. Reads game data only.
#[test]
#[ignore = "reads the game's files, named by DS_VGPR_GAME"]
fn r_probe() {
    use std::collections::BTreeMap;
    use std::fmt::Write as _;
    let game = std::path::PathBuf::from(std::env::var("DS_VGPR_GAME").expect("DS_VGPR_GAME"));
    let out = std::path::PathBuf::from(std::env::var("DS_VGPR_OUT").expect("DS_VGPR_OUT"));
    let mut files = vec![];
    walk(&game, &mut files);
    let mut tsv = String::from("file\tidx\tstage\twords\tcode_hash\textent_or_refusal\trefusal_pc\trsrc1\tvgprs\tw64_rdna1\tw64_rdna2\tw32_rdna1\tw32_rdna2\tfit_w64\tfit_w32\n");
    // Distinct programs: (stage, code hash, rsrc1).
    let mut seen = std::collections::HashSet::new();
    // (stage, category) -> count over distinct programs.
    let mut cats: BTreeMap<(&'static str, String), u32> = BTreeMap::new();
    let mut refusals: BTreeMap<(&'static str, String), (u32, String)> = BTreeMap::new();
    let (mut entries, mut bad_bundles) = (0u32, 0u32);
    let mut max_extent: BTreeMap<&'static str, u32> = BTreeMap::new();
    let fit = |n: u32, v: u32, g1: u32, g2: u32| if n <= (v + 1) * g1 { "both" } else if n <= (v + 1) * g2 { "rdna2_only" } else { "neither" };
    for f in &files {
        let rel = f.strip_prefix(&game).unwrap_or(f).to_string_lossy().replace('\\', "/");
        let Ok(b) = std::fs::read(f) else { continue };
        // The bundle: a word, the program count, then five words a program (stage, flag, code bytes, object bytes, the code's
        // offset from that last word); each program's code is followed by its object (`store::wholeset::read_bundle`).
        let Some(n) = rd32(&b, 4).filter(|n| (1..=64).contains(n)) else {
            bad_bundles += 1;
            continue;
        };
        for k in 0..n as usize {
            let e = 8 + 20 * k;
            let (Some(kind), Some(size), Some(meta), Some(off)) = (rd32(&b, e), rd32(&b, e + 8), rd32(&b, e + 12), rd32(&b, e + 16)) else { continue };
            let at = e + 16 + off as usize;
            let mid = at + size as usize;
            let end = mid + meta as usize;
            let (Some(code), Some(object)) = (b.get(at..mid), b.get(mid..end)) else { continue };
            let stage = match kind {
                0 => "cs",
                1 => "ps",
                2 => "ngg",
                _ => "other",
            };
            entries += 1;
            let words: Vec<u32> = code.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect();
            let hash = fnv(&words);
            let rsrc1_reg = match kind {
                0 => 0x212,
                1 => 0x0a,
                _ => 0x8a,
            };
            let rsrc1 = object_sh_pairs(object).and_then(|p| {
                let mut it = p.iter().filter(|q| q.0 == rsrc1_reg).map(|q| q.1);
                match (it.next(), it.next()) {
                    (Some(v), None) => Some(v),
                    _ => None,
                }
            });
            let (res, rpc) = match crate::decode_program(&words) {
                Err(_) => (Err("vgpr_decode_failed"), 0),
                Ok(insts) => match vgpr_extent(&insts) {
                    Ok(x) => (Ok(x), 0),
                    Err(r) => (Err(r.name), r.pc),
                },
            };
            let mut line = format!("{rel}\t{k}\t{stage}\t{}\t{hash:016x}\t", words.len());
            match res {
                Ok(x) => write!(line, "{x}\t-\t").unwrap(),
                Err(name) => write!(line, "{name}\t{rpc:#x}\t").unwrap(),
            }
            let distinct = seen.insert((kind, hash, rsrc1));
            let mut cat = match res {
                Ok(_) => "extent".to_string(),
                Err(name) => format!("refused:{name}"),
            };
            match rsrc1 {
                None => {
                    line.push_str("-\t-\t-\t-\t-\t-\t-\t-\n");
                    if res.is_ok() {
                        cat = "extent_no_rsrc1".into();
                    }
                }
                Some(r1) => {
                    let v = r1 & 0x3F;
                    let (a, bb, c, d) = ((v + 1) * 4, (v + 1) * 8, (v + 1) * 8, (v + 1) * 16);
                    match res {
                        Ok(x) => {
                            let (f64_, f32_) = (fit(x, v, 4, 8), fit(x, v, 8, 16));
                            write!(line, "{r1:#x}\t{v}\t{a}\t{bb}\t{c}\t{d}\t{f64_}\t{f32_}\n").unwrap();
                            if distinct {
                                *cats.entry((stage, format!("fit_w64:{f64_}"))).or_default() += 1;
                                *cats.entry((stage, format!("fit_w32:{f32_}"))).or_default() += 1;
                                *cats.entry((stage, format!("fit_w64:{f64_}/w32:{f32_}"))).or_default() += 1;
                            }
                        }
                        Err(_) => write!(line, "{r1:#x}\t{v}\t{a}\t{bb}\t{c}\t{d}\t-\t-\n").unwrap(),
                    }
                }
            }
            if distinct {
                *cats.entry((stage, cat.clone())).or_default() += 1;
                *cats.entry((stage, "distinct_total".into())).or_default() += 1;
                if let Err(name) = res {
                    let slot = refusals.entry((stage, name.to_string())).or_insert((0, String::new()));
                    slot.0 += 1;
                    if slot.1.is_empty() {
                        slot.1 = format!("{rel}#{k} pc {rpc:#x}");
                    }
                }
                if let Ok(x) = res {
                    let m = max_extent.entry(stage).or_default();
                    *m = (*m).max(x);
                }
            }
            tsv.push_str(&line);
        }
    }
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("vgpr-extent.tsv"), &tsv).unwrap();
    let mut md = String::new();
    writeln!(md, "files={} bundles_unreadable={bad_bundles} entries={entries} distinct={}", files.len(), seen.len()).unwrap();
    for ((stage, cat), n) in &cats {
        writeln!(md, "{stage}\t{cat}\t{n}").unwrap();
    }
    for ((stage, name), (n, first)) in &refusals {
        writeln!(md, "REFUSED\t{stage}\t{name}\t{n}\tfirst: {first}").unwrap();
    }
    for (stage, m) in &max_extent {
        writeln!(md, "MAX_EXTENT\t{stage}\t{m}").unwrap();
    }
    std::fs::write(out.join("vgpr-extent-summary.txt"), &md).unwrap();
    println!("{md}");
}

/// `Allocation::of_field`, every VGPRS value, both wave sizes: the encoded count is `(VGPRS + 1)` encoding granules (4 and 8: LLVM
/// `getVGPREncodingGranule`) and the allocation is that rounded up to the gfx10.3 allocation granule (8 and 16: LLVM `getVGPRAllocGranule`).
#[test]
fn the_allocation_is_the_encoded_count_rounded_up_to_the_allocation_granule() {
    for wave64 in [true, false] {
        let (enc, alloc) = if wave64 { (4, 8) } else { (8, 16) };
        for field in 0..64u32 {
            let a = Allocation::of_field(field, wave64);
            let encoded = (field + 1) * enc;
            // The formula written another way: the next multiple of the allocation granule at or above the encoded count.
            let allocated = (encoded + alloc - 1) / alloc * alloc;
            assert_eq!((a.encoded, a.allocated), (encoded, allocated), "wave64 {wave64} field {field}");
            // An even number of encoding granules is already a whole allocation granule; an odd one gains one.
            assert_eq!(a.allocated - a.encoded, if (field + 1) % 2 == 0 { 0 } else { enc }, "wave64 {wave64} field {field}");
            assert_eq!(a.range(), allocated.min(FILE));
            assert_eq!(a.has_gap(), a.range() > encoded.min(FILE), "wave64 {wave64} field {field}");
            // Only the field's six bits count: bits above (float mode and the rest of RSRC1) change nothing.
            assert_eq!(Allocation::of_field(field | 0x4000_0040, wave64), a);
        }
    }
    // Spot values: VGPRS 0 allocates 8 in wave64 (4 encoded) and 16 in wave32 (8 encoded); VGPRS 1 is already whole.
    assert_eq!(Allocation::of_field(0, true), Allocation { encoded: 4, allocated: 8, shared: 0 });
    assert_eq!(Allocation::of_field(0, false), Allocation { encoded: 8, allocated: 16, shared: 0 });
    assert_eq!(Allocation::of_field(1, true), Allocation { encoded: 8, allocated: 8, shared: 0 });
    assert_eq!(Allocation::of_field(1, false), Allocation { encoded: 16, allocated: 16, shared: 0 });
    // The file caps the range: wave32 VGPRS 63 encodes and allocates 512, the range is 256 and there is no gap inside the file.
    assert_eq!(Allocation::of_field(63, false), Allocation { encoded: 512, allocated: 512, shared: 0 });
    assert_eq!(Allocation::of_field(63, false).range(), FILE);
    assert!(!Allocation::of_field(63, false).has_gap());
    assert!(!Allocation::of_field(63, true).has_gap());
    // VGPRS 62 in wave64 encodes 252 and allocates 256 (a gap inside the file); in wave32 both are past the file.
    assert!(Allocation::of_field(62, true).has_gap());
    assert!(!Allocation::of_field(62, false).has_gap());
    assert!(Allocation::of_field(2, true).has_gap());
}

/// The census row `vgpr_gap_access`: a program counts when it has an M0-relative VGPR access and its allocation has a gap; a program with
/// no relative access never does (the must-change-nothing case), and neither does a relative one whose allocation has no gap.
#[test]
fn a_program_counts_for_gap_access_only_with_a_relative_access_and_a_gap() {
    let decode = |words: &[u32]| {
        let mut w = words.to_vec();
        w.push(END);
        decode_program(&w).unwrap()
    };
    let relative = decode(&vop1("v_movrels_b32", 3, v(5)));
    let plain = decode(&vop1("v_mov_b32", 3, v(5)));
    let swap = decode(&vop1("v_swaprel_b32", 3, v(5)));
    for wave64 in [true, false] {
        for field in 0..64u32 {
            let a = Allocation::of_field(field, wave64);
            assert_eq!(gap_access(&relative, a), a.has_gap(), "wave64 {wave64} field {field}");
            assert_eq!(gap_access(&swap, a), a.has_gap(), "wave64 {wave64} field {field}");
            assert!(!gap_access(&plain, a), "wave64 {wave64} field {field}");
        }
    }
}

/// `names_vgpr`: a register is named by a source, a destination or either half of a pair; one the program never names is not (the
/// control: the same shape one register over). An M0-relative access names every register.
#[test]
fn names_vgpr_finds_each_operand_form_and_nothing_else() {
    let names = |words: &[u32], reg: u32| {
        let mut w = words.to_vec();
        w.push(END);
        let code = decode_program(&w).map_err(|_| "decode")?;
        names_vgpr(&code, reg).map_err(|r| r.name)
    };
    // A source: `v_mov_b32 v1, v8` names v8, not v7 or v9.
    let src = vop1("v_mov_b32", 1, v(8));
    assert_eq!((names(&src, 8), names(&src, 7), names(&src, 9)), (Ok(true), Ok(false), Ok(false)));
    // A destination.
    let dst = vop1("v_mov_b32", 8, 128 + 5);
    assert_eq!((names(&dst, 8), names(&dst, 1)), (Ok(true), Ok(false)));
    // VSRC1 of a VOP2.
    let vsrc1 = vop2("v_add_u32", 1, v(4), 8);
    assert_eq!((names(&vsrc1, 8), names(&vsrc1, 4), names(&vsrc1, 1), names(&vsrc1, 5)), (Ok(true), Ok(true), Ok(true), Ok(false)));
    // A 64-bit operand names both registers of its pair (v7 and v8), the 32-bit twin only its own.
    let pair = vop3("v_add_f64", 2, [v(7), v(10), 0]);
    assert_eq!((names(&pair, 7), names(&pair, 8), names(&pair, 9)), (Ok(true), Ok(true), Ok(false)));
    // No instruction, and a program with only scalar encodings, names none.
    assert_eq!(names(&[], 8), Ok(false));
    // An M0-relative access reaches any register.
    let rel = vop1("v_movrels_b32", 5, v(7));
    assert_eq!((names(&rel, 8), names(&rel, 200)), (Ok(true), Ok(true)));
    // A register past the file is never named.
    assert_eq!(names(&src, 256), Ok(false));
    // The 16-bit interpolation forms are sized (covspips3): VDST, the I/J VGPR in SRC1 and, for p1lv and p2, a VGPR in SRC2; SRC0 (the
    // attribute bit-fields) names none. A form whose op_sel the ISA gives no meaning is the named refusal.
    let p1ll = vop3("v_interp_p1ll_f16", 1, [0x100 | 5, v(2), 0]);
    assert_eq!((names(&p1ll, 1), names(&p1ll, 2), names(&p1ll, 5), names(&p1ll, 3)), (Ok(true), Ok(true), Ok(false), Ok(false)));
    let p2 = vop3("v_interp_p2_f16", 1, [3, v(4), v(6)]);
    assert_eq!((names(&p2, 1), names(&p2, 4), names(&p2, 6), names(&p2, 3)), (Ok(true), Ok(true), Ok(true), Ok(false)));
    let mut unsized_form = vop3("v_interp_p1ll_f16", 1, [0, v(2), 0]);
    unsized_form[0] |= 1 << 11;
    assert!(names(&unsized_form, 8).is_err());
}

fn replay_vgpr(words: &[u32]) -> Vec<Visit> {
    let code = decode_program(words).unwrap();
    let mut visits = Vec::new();
    what_if_bounded(&code, |visit| visits.push(visit));
    visits
}

fn vgpr_case(words: &[u32], site: &'static Site, passes: bool) {
    let code = decode_program(words).unwrap();
    let strict = vgpr_extent_bounded(&code);
    if passes {
        assert!(strict.is_ok(), "{site:?}, {strict:?}, {words:x?}");
    } else {
        assert_eq!(strict.unwrap_err().name, site.refusal, "{site:?}, {words:x?}");
    }
    let rows = replay_vgpr(words);
    assert!(rows.iter().any(|row| row.site == site && row.verdict == Verdict::Exact(passes)), "{site:?}, {rows:?}, {words:x?}");
}

#[test]
fn replay_vgpr_register_span_and_export_encoding_match_native() {
    // RDNA2 ISA §12.12: V_MQSAD_U32_U8 uses four contiguous VGPRs for VDST.
    for reg in 0..256 {
        let words = vop3("v_mqsad_u32_u8", reg, [v(4), v(8), v(16)]);
        vgpr_case(&words, VGPR_SPAN, reg <= 252);
        let rows = replay_vgpr(&words);
        assert!(rows.iter().filter(|row| row.site == VGPR_SPAN).count() >= 4);
    }

    // GFX10 EXP compressed data enables use two paired channels, Table 106.
    for en in 0..16 {
        vgpr_case(&exp(en, true, [4, 5, 6, 7]), EXPORT_EN, matches!(en, 0 | 3 | 12 | 15));
        let raw = exp(en, false, [4, 5, 6, 7]);
        assert!(ext(&raw).is_ok());
        assert!(!replay_vgpr(&raw).iter().any(|row| row.site == EXPORT_EN));
    }

    // VOP3 scalar source selectors below 256 are interpreted by this check
    // independently of immediate and reserved operand meanings.
    for lane in 0..512 {
        let w = vop3("v_readlane_b32", 1, [v(8), lane, 0]);
        if lane == u32::from(crate::OP_LITERAL) {
            let mut w = w;
            w.push(0);
            vgpr_case(&w, SCALAR_SLOT, true);
        } else {
            vgpr_case(&w, SCALAR_SLOT, lane < 256);
        }
    }
}

#[test]
fn replay_vgpr_buffer_scratch_and_extensions_match_native() {
    for op in ["buffer_load_dword", "buffer_store_dword", "buffer_atomic_add"] {
        for lds in [false, true] {
            for tfe in [false, true] {
                let mut words = mubuf(op, 4, 8, true, false, tfe);
                words[0] |= u32::from(lds) << 16;
                let site = if lds { BUFFER_LDS_TFE } else { BUFFER_STORE_TFE };
                vgpr_case(&words, site, !tfe || (!lds && op == "buffer_load_dword"));
            }
        }
    }

    let op = op_of(Enc::Scratch, "scratch_load_dword");
    for saddr in 0..128 {
        let words = [0xdc00_4000 | op << 18, 1 | saddr << 16 | 8 << 24];
        // 125 is an interior refusal in this seven-bit field.
        vgpr_case(&words, SCRATCH_SADDR, !matches!(saddr, 125 | 127));
    }

    for src0 in [v(12), 233, 234, 249, 250, 255] {
        for (op, wide) in [("v_mov_b32", false), ("v_trunc_f64", true)] {
            let mut words = vop1(op, 4, src0);
            // The second word supplies the selected extension/literal when present.
            if matches!(src0, 233 | 234 | 249 | 250 | 255) {
                words.push(12);
            }
            vgpr_case(&words, EXT_WIDE, !wide || !matches!(src0, 233 | 234 | 249 | 250));
        }
    }
}

#[test]
fn replay_vgpr_image_fields_match_native() {
    for (op, site) in [
        ("image_sample", SAMPLE_DMASK),
        ("image_load", LOAD_STORE_DMASK),
        ("image_store", LOAD_STORE_DMASK),
        ("image_atomic_cmpswap", ATOMIC_DMASK),
        ("image_get_resinfo", RESINFO_DMASK),
    ] {
        for mask in 0..16 {
            vgpr_case(&img(op, 1, mask, 8, 0).words(), site, mask != 0);
        }
    }
    for dim in 0..8 {
        vgpr_case(&img("image_sample", dim, 1, 8, 0).words(), IMAGE_MSAA, dim < 6);
        vgpr_case(&img("image_load", dim, 1, 8, 0).words(), IMAGE_MSAA, true);
        if dim < 6 {
            vgpr_case(&img("image_sample_d", dim, 1, 8, 0).words(), IMAGE_DERIVATIVE, dim != 3);
        }
    }
    for dwords in 1..=3 {
        let mut i = img("image_sample_d", 2, 1, 0, 20);
        i.nsa = vec![30; dwords * 4];
        vgpr_case(&i.words(), IMAGE_NSA, dwords >= 2);
    }
    for enabled in [false, true] {
        let mut i = img("image_load", 1, 1, 8, 0);
        i.lwe = enabled;
        vgpr_case(&i.words(), IMAGE_LWE, !enabled);
        i.lwe = false;
        i.a16 = enabled;
        vgpr_case(&i.words(), IMAGE_A16, !enabled);
        let mut i = img("image_store", 1, 1, 8, 0);
        i.tfe = enabled;
        vgpr_case(&i.words(), IMAGE_STORE_TFE, !enabled);
        let mut i = img("image_load_pck", 1, 1, 8, 0);
        i.d16 = enabled;
        vgpr_case(&i.words(), IMAGE_D16, !enabled);
    }
}

#[test]
fn replay_vgpr_opcode_fields_reach_native_named_candidates() {
    for (op, site) in [
        ("ds_gws_init", DS_GDS),
        ("ds_add_src2_u32", DS_SRC2),
        ("ds_condxchg32_rtn_b64", DS_CMPXCHG),
    ] {
        vgpr_case(&ds(op, 0, 1, 2, 3), site, false);
        vgpr_case(&ds("ds_add_u32", 0, 1, 2, 3), site, true);
    }
    for (op, site) in [
        ("image_sample_cd", IMAGE_CD),
        ("image_sample_d_g16", IMAGE_G16),
        ("image_bvh_intersect_ray", IMAGE_BVH),
        ("image_msaa_load", IMAGE_OPCODE),
    ] {
        vgpr_case(&img(op, 1, 1, 8, 0).words(), site, false);
        vgpr_case(&img("image_sample_d", 1, 1, 8, 0).words(), site, true);
    }

    // Each DSP and MIMG opcode encoding, including gaps in the decoder's
    // name tables, gives the same first exact failure in native and replay.
    for op in 0..256 {
        for words in [[0xd800_0000 | op << 18, 0], [0xf000_0108 | (op & 0x7f) << 18 | (op >> 7), 0]] {
            let code = decode_program(&words).unwrap();
            let native = vgpr_extent_bounded(&code).err().map(|r| r.name);
            let rows = replay_vgpr(&words);
            let first = rows.iter().find(|row| row.verdict.exact_result() == Some(false)).map(|row| row.site.refusal);
            assert_eq!(first, native, "{words:x?}, {rows:?}");
        }
    }
}

#[test]
fn replay_vgpr_width_witnesses_use_native_sizing() {
    let mut audit = wave_checks::witnesses::Audit::default();
    let regular = vop1("v_mov_b32", 4, v(8));
    let relative = vop1("v_movrels_b32", 4, v(8));
    let mut interp = vop3("v_interp_p1ll_f16", 4, [0, v(8), 0]);
    interp[0] |= 1 << 12;
    let regular = decode_program(&regular).unwrap();
    let relative = decode_program(&relative).unwrap();
    let interp = decode_program(&interp).unwrap();
    assert!(valu_source_widths(&regular[0]).is_some());
    assert!(valu_source_widths(&relative[0]).is_none());
    assert_eq!(vgpr_extent(&relative).unwrap_err().name, DYNAMIC);
    assert!(vgpr_extent_bounded(&relative).unwrap().relative);
    assert_eq!(vgpr_extent_bounded(&regular).unwrap().fixed, 9);
    assert_eq!(vgpr_extent_bounded(&interp).unwrap_err().name, INTERP_SIG.refusal);
    for i in [&regular[0], &relative[0], &interp[0]] {
        observe_opcode(i, |site, _, check| audit.predicate(site, check));
    }
    audit.require_both(&[RELATIVE_SIG, RELATIVE_EXTENT, INTERP_SIG]);
}
