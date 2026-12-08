//! The image operations a program applies to each image resource (`image_uses`), as the form bits of `ImageUses`.
//!
//! This file once held the measured envelope of a T# with the resource level bit (word 2 bit 31) clear. That gate is
//! gone: the bit has no Vulkan meaning (see `UNMAPPED` in `images.rs`), so no T# is refused for it.

use crate::gpu::native_frame::issue::seam::ImageUses;

/// One bit per instruction form (`ImageUses::forms`); `F_UNLISTED` and `F_OTHER` mark a form with no bit of its own.
pub const F_SAMPLE: u16 = 1;
pub const F_SAMPLE_L: u16 = 2;
pub const F_SAMPLE_LZ_O: u16 = 4;
pub const F_SAMPLE_D: u16 = 8;
pub const F_GATHER4_LZ: u16 = 16;
pub const F_LOAD: u16 = 32;
pub const F_LOAD_MIP: u16 = 64;
/// `image_sample_lz` alone.
pub const F_SAMPLE_LZ: u16 = 128;
/// A plain `image_store` (round 4). `image_store_mip` is `F_UNLISTED`: the probe stored with `image_store` only.
pub const F_STORE: u16 = 256;
/// A plain sample, non-compare gather or fetch form with no bit of its own.
pub const F_UNLISTED: u16 = 0x8000;
/// `image_get_resinfo` (round 5: size and level outputs compared, at view level 0 in cases 2, 8, 15 and 17).
pub const F_RESINFO: u16 = 0x200;
/// `image_sample_c_lz` (round 5, a LESS_OR_EQUAL sampler).
pub const F_SAMPLE_C_LZ: u16 = 0x400;
/// `image_gather4_c_lz_o` (round 5, a LESS_OR_EQUAL sampler).
pub const F_GATHER4_C_LZ_O: u16 = 0x800;
/// An instruction with no form bit (any other compare form, `image_get_lod`, a packed load, an atomic, an unnamed
/// opcode): it has no form of its own.
pub const F_OTHER: u16 = 0x1000;

/// The op kind of one image instruction. Sample = a plain `image_sample*` (not a compare), gather = a non-compare
/// `image_gather4*`, fetch = `image_load` or `image_load_mip`; anything else (or an unnamed opcode) is `other`.
pub fn kind_of(name: Option<&str>) -> ImageUses {
    ImageUses { compared: name.is_some_and(is_compare_sample), ..kind_of_op(name) }
}

fn kind_of_op(name: Option<&str>) -> ImageUses {
    let form = |listed: u16| if listed != 0 { listed } else { F_UNLISTED };
    match name {
        Some(n) if crate::gpu::native_frame::draw::is_plain_sample(n) => {
            let f = match n {
                "image_sample" => F_SAMPLE,
                "image_sample_l" => F_SAMPLE_L,
                "image_sample_lz" => F_SAMPLE_LZ,
                "image_sample_lz_o" => F_SAMPLE_LZ_O,
                "image_sample_d" => F_SAMPLE_D,
                _ => 0,
            };
            ImageUses { sample: true, forms: form(f), ..Default::default() }
        }
        Some(n) if n.starts_with("image_gather4") && n != "image_gather4_c" && !n.starts_with("image_gather4_c_") => {
            ImageUses { gather: true, forms: form(if n == "image_gather4_lz" { F_GATHER4_LZ } else { 0 }), ..Default::default() }
        }
        Some(n @ ("image_load" | "image_load_mip")) => ImageUses { fetch: true, forms: if n == "image_load" { F_LOAD } else { F_LOAD_MIP }, ..Default::default() },
        Some(n @ ("image_store" | "image_store_mip")) => ImageUses { store: true, forms: form(if n == "image_store" { F_STORE } else { 0 }), ..Default::default() },
        Some("image_get_resinfo") => ImageUses { other: true, forms: F_RESINFO, ..Default::default() },
        Some("image_sample_c_lz") => ImageUses { other: true, forms: F_SAMPLE_C_LZ, ..Default::default() },
        Some("image_gather4_c_lz_o") => ImageUses { other: true, forms: F_GATHER4_C_LZ_O, ..Default::default() },
        _ => ImageUses { other: true, forms: F_OTHER, ..Default::default() },
    }
}

/// The op kinds of every image resource of a program, by resource index: from its instructions (`plan.inst_res` names the
/// image resource each image instruction uses), merged per resource by [`kind_of`].
pub fn image_uses(insts: &[rdna::Inst], plan: &rdna::analysis::Plan) -> Vec<ImageUses> {
    let mut out = vec![ImageUses::default(); plan.resources.len()];
    for i in insts {
        let Some(&(res, _)) = plan.inst_res.get(&i.pc) else { continue };
        let Some(slot) = out.get_mut(res) else { continue };
        let kind = kind_of(i.name());
        *slot = slot.merge(kind);
    }
    out
}

/// Whether an image instruction samples with depth comparison, as the translation reads it (`rdna` `translate/mem.rs`
/// `sample`): a sample or gather whose modifier list (the name after `image_sample` or `image_gather4`, split at `_`)
/// has the modifier `c`. `image_get_lod` has none; `cl` (clamp) and `cd` (derivatives) are other modifiers.
pub fn is_compare_sample(name: &str) -> bool {
    name.strip_prefix("image_sample_").or_else(|| name.strip_prefix("image_gather4_"))
        .is_some_and(|mods| mods.split('_').any(|m| m == "c"))
}

/// Per image resource of a program: the bits of a value fetched through it (`image_load`) that the program's behaviour depends on, or the
/// name of why that is not proved. The draw reads this for a plane of its own depth target that it also writes: such a read may take a copy
/// of the plane made before the draw only when no bit the program depends on is a bit the draw writes (`draw::own_plane`).
///
/// What a proof needs: for every `image_load` of the resource, a forward walk of the program that follows which bits of the loaded register
/// each later value depends on (a mask or a bit-field extract with a constant keeps only the bits it names; any other use depends on all
/// of the source's bits), through the branches and the lanes the program narrows its execution mask to (a lane that skips a region keeps the
/// values it held before it, so a register written in a region still holds the loaded bits for those lanes after it), to every store, export,
/// branch and address that uses them. The real stage this was written for (the 1-1 frame's colourless pass: it reads only bit 2 of the
/// stencil byte its back faces write bit 7 of) has eight `s_cbranch_execz`, five `s_and_saveexec_b64` and an `s_andn2_b64` else region, so it needs the
/// region-aware walk, which is a new mechanism and is not built here: every resource is unproven.
pub fn fetch_bits(_insts: &[rdna::Inst], plan: &rdna::analysis::Plan) -> Vec<Result<u32, &'static str>> {
    vec![Err(crate::gpu::native_frame::draw::refusal::DEPTH_WRITTEN_PIXEL_READS_UNPROVEN); plan.resources.len()]
}
