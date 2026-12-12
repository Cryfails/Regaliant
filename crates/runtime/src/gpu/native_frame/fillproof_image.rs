//! ALIAS-07c-image: a proof, once per program, that a dispatch stores one constant word in every texel of a 2D image its user data names, and
//! the check of one dispatch against it. The image's bytes may be the HTILE words of a depth image (a compute program that initialises
//! the metadata through an image view of it); `images/alias/psword.rs` then reads the word like the word of a colour draw's constant export.
//!
//! The proof is `fillproof.rs`'s dataflow over a straight-line program whose only memory effect is one `image_store` (AMD RDNA2 ISA
//! section 8.2 "Image Instructions", IMAGE_STORE: "Store data to an image object"), through a T# held in unmodified user SGPRs (eight of them),
//! at the coordinates `x = (workgroup id X << sx) + thread id X` and `y = (workgroup id Y << sy) + thread id Y` (`v_lshl_add_u32` of the
//! workgroup id, a constant and the thread id), of data that are user SGPRs or constants (`v_mov_b32`). The initial wave state is the ISA's
//! (section 3.12): the user data SGPRs come first, then threadgroup_id0 when COMPUTE_PGM_RSRC2.tgid_x_en, then threadgroup_id1 when tgid_y_en;
//! VGPR0 is the thread id in the group, X dimension, VGPR1 the Y dimension (COMPUTE_PGM_RSRC2.TIDIG_COMP_CNT 1 or more). Any instruction without
//! a rule means there is no proof; a branch is refused.
//!
//! `dispatch_image_fill` checks one dispatch: the launch is whole groups of the T#'s width and height (no lane outside the image, none
//! missing), the T# is a plain 2D level 0 view with the identity swizzle, and its format is one whose components are 32 bits wide and stored
//! bit for bit (UINT, SINT and, for the word +0.0, FLOAT: the same rule as the buffer fill). Every component the format has is stored, with one
//! word, so every dword of the image's bytes is that word.
//!
//! Cost: once per program (a walk over its instructions); per dispatch that writes an image over HTILE words, a few comparisons. Nothing on the GPU.

use rdna::{Enc, Ext, Inst};

/// A stored component: a user SGPR's word or a constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Datum {
    User(u16),
    Const(u32),
}

/// What the program does, in terms of user data.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageFillShape {
    /// The first of the eight user SGPRs holding the T#.
    pub tsharp: u16,
    /// Components the store writes (the dmask's popcount, 1 to 4) and what each one is.
    pub comps: u8,
    pub data: [Datum; 4],
    /// The coordinates are `(workgroup id << shift) + thread id` per axis; the workgroup ids are SGPRs `sys`.
    pub shift: [u32; 2],
    pub sys: [u16; 2],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Sym {
    Unknown,
    Const(u32),
    User(u16),
    /// A system SGPR after the user data.
    Sys(u16),
    /// The thread id in the group on axis 0 (X) or 1 (Y).
    Tid(u8),
    /// `(Sys(sys) << shift) + Tid(axis)`.
    Lin { shift: u32, sys: u16, axis: u8 },
}

/// The refusals, one name each (`image_fill_*`).
pub mod why {
    pub const BRANCH: &str = "image_fill_branch_or_unlisted_scalar_op";
    pub const UNLISTED: &str = "image_fill_instruction_without_rule";
    pub const MODIFIERS: &str = "image_fill_instruction_modifiers";
    pub const NO_STORE: &str = "image_fill_no_store";
    pub const ONE_STORE: &str = "image_fill_more_than_one_store";
    pub const STORE_FORM: &str = "image_fill_store_form";
    pub const STORE_INDEX: &str = "image_fill_coordinates_not_linear_thread_ids";
    pub const STORE_DATA: &str = "image_fill_data_not_user_data_or_constant";
    pub const STORE_DESC: &str = "image_fill_descriptor_not_user_data";
    pub const USER_SHORT: &str = "image_fill_user_data_short";
    pub const LAUNCH: &str = "image_fill_launch_not_whole_2d_groups";
    pub const GROUP_SIZE: &str = "image_fill_group_size_not_the_coordinate_shift";
    pub const WORKGROUP_ID: &str = "image_fill_workgroup_id_register_differs";
    pub const THREAD_ID: &str = "image_fill_thread_id_y_not_enabled";
    pub const DESCRIPTOR: &str = "image_fill_descriptor_not_a_plain_2d_level_0_view";
    pub const SWIZZLE: &str = "image_fill_descriptor_swizzled_components";
    pub const EXTENT: &str = "image_fill_launch_not_the_image_extent";
    pub const FORMAT: &str = "image_fill_format_not_32_bit_components";
    pub const COMPONENTS: &str = "image_fill_stored_components_differ";
    pub const FLOAT_WORD: &str = "image_fill_float_word_unproven";
    /// The store reads the memory it writes (a read-modify-write of HTILE words, `clear_htile_mask`): not a constant fill. Its native form is a
    /// clear of one aspect, which the plane's own HTILE route makes.
    pub const READ_MODIFY_WRITE: &str = "fill_proof_read_modify_write";
}

const TID_X: Sym = Sym::Tid(0);

fn value(code: u16, i: &Inst, sgpr: &[Sym], vgpr: &[Sym]) -> Sym {
    match code {
        0..=105 => sgpr[code as usize],
        128..=192 => Sym::Const(u32::from(code - 128)),
        193..=208 => Sym::Const((-(i32::from(code) - 192)) as u32),
        rdna::OP_LITERAL => i.lit.map_or(Sym::Unknown, Sym::Const),
        c if c >= rdna::OP_VGPR0 => vgpr[usize::from(c - rdna::OP_VGPR0)],
        _ => Sym::Unknown,
    }
}

/// The proof for a decoded program run with `user_sgprs` words of user data.
pub fn prove_image(insts: &[Inst], user_sgprs: u16) -> Result<ImageFillShape, &'static str> {
    let mut sgpr = vec![Sym::Unknown; 128];
    for (n, s) in sgpr.iter_mut().enumerate().take(106) {
        *s = if (n as u16) < user_sgprs { Sym::User(n as u16) } else { Sym::Sys(n as u16) };
    }
    let mut vgpr = vec![Sym::Unknown; 256];
    vgpr[0] = TID_X;
    vgpr[1] = Sym::Tid(1);
    let mut shape: Option<ImageFillShape> = None;
    let mut ended = false;
    for i in insts {
        if ended {
            return Err(why::BRANCH);
        }
        match (i.enc, i.name()) {
            (Enc::Sopp, Some("s_endpgm")) => ended = true,
            (Enc::Sopp, Some("s_nop" | "s_waitcnt")) | (Enc::Sopk, Some("s_waitcnt_vscnt" | "s_waitcnt_vmcnt")) => {}
            (Enc::Sopp, Some(_)) => return Err(why::BRANCH),
            (Enc::Vop1, Some("v_mov_b32")) => {
                if i.ext != Ext::None {
                    return Err(why::MODIFIERS);
                }
                vgpr[usize::from(i.vdst())] = value(i.src(0), i, &sgpr, &vgpr);
            }
            (Enc::Vop3, Some("v_lshl_add_u32")) => {
                if i.vop3_abs() != 0 || i.vop3_neg() != 0 || i.vop3_clamp() || i.vop3_omod() != 0 || i.vop3_opsel() != 0 {
                    return Err(why::MODIFIERS);
                }
                let (a, b, c) = (value(i.src(0), i, &sgpr, &vgpr), value(i.src(1), i, &sgpr, &vgpr), value(i.src(2), i, &sgpr, &vgpr));
                vgpr[usize::from(i.vdst())] = match (a, b, c) {
                    (Sym::Sys(sys), Sym::Const(shift), Sym::Tid(axis)) if shift < 32 => Sym::Lin { shift, sys, axis },
                    _ => Sym::Unknown,
                };
            }
            (Enc::Mimg, Some("image_store")) => {
                if shape.is_some() {
                    return Err(why::ONE_STORE);
                }
                // RDNA2 ISA 13.7.1 (MIMG): DIM 1 is 2D; TFE bit 16 and LWE bit 17 of the first dword; A16 and D16 of the second.
                let dmask = i.mimg_dmask();
                if i.mimg_dim() != 1 || i.mimg_a16() || i.mimg_d16() || (i.w0 >> 16) & 3 != 0 || dmask == 0 || i.ext != Ext::None {
                    return Err(why::STORE_FORM);
                }
                let comps = dmask.count_ones();
                let (x, y) = (vgpr[i.mimg_addr_vgpr(0) as usize], vgpr[i.mimg_addr_vgpr(1) as usize]);
                let (Sym::Lin { shift: sx, sys: gx, axis: 0 }, Sym::Lin { shift: sy, sys: gy, axis: 1 }) = (x, y) else { return Err(why::STORE_INDEX) };
                let mut data = [Datum::Const(0); 4];
                for (k, d) in data.iter_mut().enumerate().take(comps as usize) {
                    *d = match vgpr[(usize::from(i.vdst()) + k).min(255)] {
                        Sym::User(n) => Datum::User(n),
                        Sym::Const(c) => Datum::Const(c),
                        _ => return Err(why::STORE_DATA),
                    };
                }
                let t = i.mimg_srsrc();
                if t + 8 > user_sgprs || !(t..t + 8).all(|n| sgpr[usize::from(n)] == Sym::User(n)) {
                    return Err(why::STORE_DESC);
                }
                shape = Some(ImageFillShape { tsharp: t, comps: comps as u8, data, shift: [sx, sy], sys: [gx, gy] });
            }
            (Enc::Mimg, Some(name)) if name.starts_with("image_load") => return Err(why::READ_MODIFY_WRITE),
            (Enc::Mubuf | Enc::Mtbuf | Enc::Flat | Enc::Global, Some(name)) if name.contains("load") => return Err(why::READ_MODIFY_WRITE),
            _ => return Err(why::UNLISTED),
        }
    }
    if !ended {
        return Err(why::BRANCH);
    }
    shape.ok_or(why::NO_STORE)
}

/// The words an image fill dispatch stores, from one dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageFilled {
    /// The base of the image the T# names.
    pub base: u64,
    /// Every dword of the image's bytes holds this word.
    pub word: u32,
    pub width: u32,
    pub height: u32,
    /// The bytes of one texel (4 times the format's components).
    pub texel_bytes: u32,
}

/// The image one dispatch of a proved program fills. `user`: the dispatch's user data; `rsrc2`: its COMPUTE_PGM_RSRC2; `groups` and `local`: the
/// launch; `whole_groups`: no partial group and no start offset. Cost: a few comparisons.
pub fn dispatch_image_fill(shape: &ImageFillShape, user: &[u32], rsrc2: u32, groups: [u32; 3], local: [u32; 3], whole_groups: bool) -> Result<ImageFilled, &'static str> {
    use crate::gpu::desc::Tsharp;
    let at = usize::from(shape.tsharp);
    let Some(words) = user.get(at..at + 8) else { return Err(why::USER_SHORT) };
    let mut word: Option<u32> = None;
    let mut datum = |d: Datum| -> Result<u32, &'static str> {
        match d {
            Datum::Const(c) => Ok(c),
            Datum::User(n) => user.get(usize::from(n)).copied().ok_or(why::USER_SHORT),
        }
    };
    let (lx, ly) = (local[0], local[1]);
    if !whole_groups || local[2] != 1 || groups[2] != 1 || groups[0] == 0 || groups[1] == 0 || !lx.is_power_of_two() || !ly.is_power_of_two() {
        return Err(why::LAUNCH);
    }
    if shape.shift != [lx.trailing_zeros(), ly.trailing_zeros()] {
        return Err(why::GROUP_SIZE);
    }
    // Mesa gfx103 COMPUTE_PGM_RSRC2: USER_SGPR bits 5:1, TGID_X_EN bit 7, TGID_Y_EN bit 8, TIDIG_COMP_CNT bits 12:11 (RDNA2 ISA 3.12: the
    // threadgroup ids follow the user data in order, VGPR1 holds the Y thread id when the count is 1 or more).
    let user_count = ((rsrc2 >> 1) & 0x1F) as u16;
    if rsrc2 & (1 << 7) == 0 || rsrc2 & (1 << 8) == 0 || shape.sys != [user_count, user_count + 1] {
        return Err(why::WORKGROUP_ID);
    }
    if (rsrc2 >> 11) & 3 == 0 {
        return Err(why::THREAD_ID);
    }
    let t = Tsharp::decode(words);
    // T# type 9 is 2D (not an array, not multisampled, not a volume); level 0, array 0; the identity swizzle 0xFAC (X Y Z W).
    if t.ty != 9 || t.base_level != 0 || t.last_level != 0 || t.base_array != 0 {
        return Err(why::DESCRIPTOR);
    }
    if t.dst_sel != 0xFAC {
        return Err(why::SWIZZLE);
    }
    let (w, h) = (u64::from(groups[0]) * u64::from(lx), u64::from(groups[1]) * u64::from(ly));
    if w != u64::from(t.width) || h != u64::from(t.height) {
        return Err(why::EXTENT);
    }
    let f = rdna::format::gfx10(t.format).filter(|f| !f.block).ok_or(why::FORMAT)?;
    let n = f.components();
    use rdna::format::Num;
    if n == 0 || !f.bits[..n].iter().all(|&b| b == 32) || !matches!(f.num, Num::Uint | Num::Sint | Num::Float) {
        return Err(why::FORMAT);
    }
    if n > usize::from(shape.comps) {
        return Err(why::COMPONENTS);
    }
    for d in &shape.data[..n] {
        let v = datum(*d)?;
        match word {
            None => word = Some(v),
            Some(first) if first == v => {}
            Some(_) => return Err(why::COMPONENTS),
        }
    }
    let word = word.ok_or(why::COMPONENTS)?;
    // A float component is proved to preserve its bits for the word +0.0 only (the same rule as the buffer fill).
    if matches!(f.num, Num::Float) && word != 0 {
        return Err(why::FLOAT_WORD);
    }
    Ok(ImageFilled { base: t.base, word, width: t.width, height: t.height, texel_bytes: 4 * n as u32 })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A T# of a 2D `w` x `h` level 0 view at `base`, format `format` (the gfx10 table id), identity swizzle.
    fn tsharp(base: u64, w: u32, h: u32, format: u32) -> [u32; 8] {
        let mut t = [0u32; 8];
        t[0] = (base >> 8) as u32;
        t[1] = (((base >> 40) & 0xFF) as u32) | (format << 20) | (((w - 1) & 3) << 30);
        t[2] = ((w - 1) >> 2) | ((h - 1) << 14);
        t[3] = 0xFAC | (9 << 28);
        t
    }

    fn shape() -> ImageFillShape {
        ImageFillShape { tsharp: 0, comps: 1, data: [Datum::User(8), Datum::Const(0), Datum::Const(0), Datum::Const(0)], shift: [3, 3], sys: [9, 10] }
    }

    fn user(w: u32, h: u32, format: u32, word: u32) -> Vec<u32> {
        let mut u = tsharp(0x1000_0000, w, h, format).to_vec();
        u.push(word);
        u
    }

    // RSRC2: 9 user SGPRs (bits 5:1), tgid_x_en, tgid_y_en, TIDIG_COMP_CNT 1.
    const RSRC2: u32 = (9 << 1) | (1 << 7) | (1 << 8) | (1 << 11);

    /// The gfx10 format id whose components are `n` of 32 bits, number format UINT (found structurally, so the test follows the table).
    fn uint32_format(n: usize) -> u32 {
        use rdna::format::Num;
        (0u16..512).find(|&id| rdna::format::gfx10(id).is_some_and(|f| !f.block && f.num == Num::Uint && f.components() == n && f.bits[..n].iter().all(|&b| b == 32))).map(u32::from).expect("a 32 bit UINT format")
    }

    #[test]
    fn dispatch_image_fill_launch_and_format_rules() {
        let f = uint32_format(1);
        let u = user(64, 32, f, 0xFFFC_000F);
        let ok = dispatch_image_fill(&shape(), &u, RSRC2, [8, 4, 1], [8, 8, 1], true);
        assert_eq!(ok.map(|r| (r.base, r.word, r.width, r.height, r.texel_bytes)), Ok((0x1000_0000, 0xFFFC_000F, 64, 32, 4)));
        // Each rule, by name.
        assert_eq!(dispatch_image_fill(&shape(), &u, RSRC2, [8, 4, 1], [8, 8, 1], false), Err(why::LAUNCH));
        assert_eq!(dispatch_image_fill(&shape(), &u, RSRC2, [8, 4, 2], [8, 8, 1], true), Err(why::LAUNCH));
        assert_eq!(dispatch_image_fill(&shape(), &u, RSRC2, [8, 4, 1], [8, 6, 1], true), Err(why::LAUNCH));
        assert_eq!(dispatch_image_fill(&shape(), &u, RSRC2, [16, 4, 1], [4, 8, 1], true), Err(why::GROUP_SIZE));
        assert_eq!(dispatch_image_fill(&shape(), &u, RSRC2, [7, 4, 1], [8, 8, 1], true), Err(why::EXTENT), "a lane short of the image");
        assert_eq!(dispatch_image_fill(&shape(), &u, RSRC2, [9, 4, 1], [8, 8, 1], true), Err(why::EXTENT), "a lane outside the image");
        assert_eq!(dispatch_image_fill(&shape(), &u, RSRC2 & !(1 << 8), [8, 4, 1], [8, 8, 1], true), Err(why::WORKGROUP_ID));
        assert_eq!(dispatch_image_fill(&shape(), &u, (RSRC2 & !(3 << 11)) | 0, [8, 4, 1], [8, 8, 1], true), Err(why::THREAD_ID));
        assert_eq!(dispatch_image_fill(&shape(), &u[..8], RSRC2, [8, 4, 1], [8, 8, 1], true), Err(why::USER_SHORT), "the data SGPR is missing");
        let mut sw = u.clone();
        sw[3] = (sw[3] & !0xFFF) | 0xFA4;
        assert_eq!(dispatch_image_fill(&shape(), &sw, RSRC2, [8, 4, 1], [8, 8, 1], true), Err(why::SWIZZLE));
        let mut mip = u.clone();
        mip[3] |= 1 << 16;
        assert_eq!(dispatch_image_fill(&shape(), &mip, RSRC2, [8, 4, 1], [8, 8, 1], true), Err(why::DESCRIPTOR));
        // A format of 8-bit components is not a bit copy of the data words.
        let narrow = (0u16..512).find(|&id| rdna::format::gfx10(id).is_some_and(|f| !f.block && f.num == rdna::format::Num::Uint && f.components() == 1 && f.bits[0] == 8)).map(u32::from).unwrap();
        assert_eq!(dispatch_image_fill(&shape(), &user(64, 32, narrow, 1), RSRC2, [8, 4, 1], [8, 8, 1], true), Err(why::FORMAT));
        // Two components that differ are not one word.
        let rg = uint32_format(2);
        let mut two = shape();
        two.comps = 2;
        two.data[1] = Datum::Const(7);
        assert_eq!(dispatch_image_fill(&two, &user(64, 32, rg, 5), RSRC2, [8, 4, 1], [8, 8, 1], true), Err(why::COMPONENTS));
        two.data[1] = Datum::User(8);
        assert_eq!(dispatch_image_fill(&two, &user(64, 32, rg, 5), RSRC2, [8, 4, 1], [8, 8, 1], true).map(|r| (r.word, r.texel_bytes)), Ok((5, 8)));
        // A store of fewer components than the format has leaves the others unwritten.
        assert_eq!(dispatch_image_fill(&shape(), &user(64, 32, rg, 5), RSRC2, [8, 4, 1], [8, 8, 1], true), Err(why::COMPONENTS));
    }

    /// image_* `name` of dimension `dim` with data VGPR v4, addresses v8 and v9, T# in s[0:7].
    fn mimg(name: &str, dim: u32, dmask: u32) -> Vec<u32> {
        use rdna::tables::MIMG;
        let op = MIMG.iter().find(|(_, x)| x.split('/').next() == Some(name)).unwrap().0 as u32;
        vec![(0x3C << 26) | (op << 18) | (dmask << 8) | (dim << 3), 8 | (4 << 8)]
    }

    /// The kernel: v8 = (s9 << 3) + v0, v9 = (s10 << 3) + v1, v4 = s8, store v4 at (v8, v9) into the T# in s[0:7], end.
    fn kernel(store: Vec<u32>) -> Vec<u32> {
        use super::super::fillproof::{ENDPGM, lshl_add, vop1_mov};
        let mut w = lshl_add(8, 9, 128 + 3, 256);
        w.extend(lshl_add(9, 10, 128 + 3, 257));
        w.extend(vop1_mov(4, 8));
        w.extend(store);
        w.push(ENDPGM);
        w
    }

    #[test]
    fn prove_image_accepts_the_constant_store_of_every_texel_and_names_what_it_refuses() {
        use super::super::fillproof::{ENDPGM, insts};
        let proved = prove_image(&insts(&kernel(mimg("image_store", 1, 1))), 9);
        assert_eq!(proved, Ok(shape()));
        // A second store, a load, a 3D store, no store, no end: each refused by name.
        let mut two = kernel(mimg("image_store", 1, 1));
        two.pop();
        two.extend(mimg("image_store", 1, 1));
        two.push(ENDPGM);
        assert_eq!(prove_image(&insts(&two), 9), Err(why::ONE_STORE));
        let mut load = kernel(mimg("image_store", 1, 1));
        let at = load.len() - 3;
        load.splice(at..at, mimg("image_load", 1, 1));
        assert_eq!(prove_image(&insts(&load), 9), Err(why::READ_MODIFY_WRITE));
        assert_eq!(prove_image(&insts(&kernel(mimg("image_store", 2, 1))), 9), Err(why::STORE_FORM));
        assert_eq!(prove_image(&insts(&kernel(Vec::new())), 9), Err(why::NO_STORE));
        let mut open = kernel(mimg("image_store", 1, 1));
        open.pop();
        assert_eq!(prove_image(&insts(&open), 9), Err(why::BRANCH));
        // With 4 user SGPRs the data SGPR s8 is a system register, not user data.
        assert_eq!(prove_image(&insts(&kernel(mimg("image_store", 1, 1))), 4), Err(why::STORE_DATA));
    }
}
