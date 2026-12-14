//! `covscan3`: scan 3 of the coverage list, a test-side, CPU-only pass over every program of the game's files for the counts
//! the command-stream scan and `covscan` do not give: the instruction forms that name a refusal (buffer LDS/TFE bits, the
//! 64-bit VGPR address of a `global_*` instruction, the unlisted atomics, the cache-policy and MIMG bits), the translator's
//! warnings and errors per graphics stage (every pair and variant, as the whole-game store build makes them), and the code
//! half of the fill proof, the copy proof and the dispatch-order rule per compute program. Nothing here is in the shipping path:
//! the module is `#[cfg(test)]`, runs no game, no replay and no Vulkan (the translation takes a plain `DeviceFacts`), and
//! writes only into a new output folder.
//!
//! Run (ignored by default): `DS_COVSCAN_GAME=<game folder> DS_COVSCAN_OUT=<new folder> cargo test -p dsport covscan3 -- --ignored --nocapture`.
//! `DS_WHOLE_THREADS` sets the threads. Output: `tags.tsv` (device, stage kind, tag, programs, three example ids) and `summary.md`.
//!
//! Cost: one decode per program, one translation per stage of each pair variant of the whole-game set (the store build's own work,
//! twice: the device with every optional feature off and with every one on); no per-frame work.

use super::compute::ComputeRegs;
use super::covscan::{self, Unit};
use super::wholeset::{self, Entry, MrtClasses};
use super::wholetool;
use crate::gpu::native_frame::stagedecode::DeviceFacts;
use rdna::{Enc, Ext, Inst};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

/// The instruction forms of one decoded program, as tags. Every condition is the one named in its comment; the sources are the
/// RDNA 2 ISA guide (field positions: Table 73 SMEM, 96 MTBUF, 98 MUBUF, 100 MIMG; Table 51 Flat/Global: "To disable use [of SADDR],
/// set this field to NULL or 0x7f (exec_hi)") and the code lines the coverage rows cite.
pub(super) fn form_tags(insts: &[Inst]) -> BTreeSet<String> {
    let mut t: BTreeSet<String> = BTreeSet::new();
    let bit = |w: u32, n: u32| rdna::bits(w, n, 1) != 0;
    for ins in insts {
        modifier_tags(ins, &mut t);
        let Some(name) = ins.base_name() else {
            t.insert("unnamed_opcode".into());
            continue;
        };
        if name.starts_with("v_readlane") || name.starts_with("v_readfirstlane") {
            t.insert("lane_read_op".into());
        }
        match ins.enc {
            Enc::Mubuf | Enc::Mtbuf => {
                let mubuf = ins.enc == Enc::Mubuf;
                // MUBUF LDS bit 16 (analysis.rs buffer_access_extent, translate/mem.rs:1930); TFE bit 55 = word 1 bit 23 (MUBUF, MTBUF).
                let lds = mubuf && bit(ins.w0, 16);
                let tfe = bit(ins.w1, 23);
                if lds {
                    t.insert("buf:lds".into());
                }
                if tfe {
                    t.insert("buf:tfe".into());
                }
                if lds || tfe {
                    t.insert("buf:lds_or_tfe".into());
                    if !mubuf || name.contains("format") {
                        t.insert("buf:formatted_lds_or_tfe".into());
                    }
                }
                if name.contains("format_d16") {
                    t.insert("buf:format_d16".into());
                }
                // Cache-policy bits: GLC [14], DLC [15], SLC [54] (Tables 96 and 98).
                let atomic = name.contains("atomic");
                let pre = if mubuf { "mubuf" } else { "mtbuf" };
                if bit(ins.w0, 14) {
                    t.insert(format!("{pre}:glc"));
                    if !atomic {
                        t.insert(format!("{pre}:glc_not_atomic"));
                    }
                }
                if bit(ins.w0, 15) {
                    t.insert(format!("{pre}:dlc"));
                }
                if bit(ins.w1, 22) {
                    t.insert(format!("{pre}:slc"));
                }
                if bit(ins.w0, 14) || bit(ins.w0, 15) || bit(ins.w1, 22) {
                    t.insert("buf:cache_policy_bit".into());
                }
                // translate/mem.rs:4142: the atomic forms the translator names unsupported.
                if let Some(op) = name.strip_prefix("buffer_atomic_") {
                    if op.ends_with("_x2") || op.starts_with('f') || op == "csub" || op == "inc" || op == "dec" {
                        t.insert("buf:atomic_unlisted".into());
                    }
                }
                if !mubuf {
                    match rdna::format::gfx10(ins.mtbuf_format() as u16) {
                        None => {
                            t.insert("mtbuf:format_not_in_gfx10_table".into());
                        }
                        Some(f) if f.block => {
                            t.insert("mtbuf:format_block_compressed".into());
                        }
                        Some(_) => {}
                    }
                }
            }
            Enc::Smem => {
                // Table 73: DLC [14], GLC [16].
                if bit(ins.w0, 14) {
                    t.insert("smem:dlc".into());
                }
                if bit(ins.w0, 16) {
                    t.insert("smem:glc".into());
                }
                if bit(ins.w0, 14) || bit(ins.w0, 16) {
                    t.insert("smem:glc_or_dlc".into());
                }
            }
            Enc::Mimg => {
                // Table 100: DLC [7], UNRM [12], GLC [13], R128 [15], TFE [16], LWE [17], SLC [25]; A16 [62] and D16 [63] (lib.rs).
                for (n, what) in [(7, "dlc"), (12, "unorm"), (13, "glc"), (15, "r128"), (16, "tfe"), (17, "lwe"), (25, "slc")] {
                    if bit(ins.w0, n) {
                        t.insert(format!("mimg:{what}"));
                    }
                }
                let atomic = name.starts_with("image_atomic");
                if bit(ins.w0, 13) && !atomic {
                    t.insert("mimg:glc_not_atomic".into());
                }
                if bit(ins.w0, 7) || bit(ins.w0, 15) || bit(ins.w0, 25) || (bit(ins.w0, 13) && !atomic) {
                    t.insert("mimg:r128_dlc_slc_or_glc_not_atomic".into());
                }
                if bit(ins.w0, 16) || bit(ins.w0, 17) {
                    t.insert("mimg:tfe_or_lwe".into());
                }
                if ins.mimg_a16() || ins.mimg_d16() {
                    t.insert("mimg:a16_or_d16".into());
                }
                if [7, 12, 13, 15, 25].iter().any(|&n| bit(ins.w0, n)) {
                    t.insert("mimg:unorm_glc_slc_dlc_r128".into());
                }
                if (ins.mimg_a16() || ins.mimg_d16()) && !matches!(name, "image_load" | "image_load_mip" | "image_store" | "image_store_mip") {
                    t.insert("mimg:a16_or_d16_other_form".into());
                }
                if let Some(op) = name.strip_prefix("image_atomic_") {
                    if !matches!(op, "swap" | "cmpswap" | "add" | "sub" | "smin" | "umin" | "smax" | "umax" | "and" | "or" | "xor") {
                        t.insert("mimg:atomic_unlisted".into());
                    }
                }
            }
            Enc::Global => {
                // Table 51: SADDR NULL or 0x7f (exec_hi) turns the SGPR base off; the VGPR pair is then the 64-bit address.
                let off = matches!(ins.flat_saddr(), rdna::OP_NULL | rdna::OP_EXEC_HI);
                let class = if name.starts_with("global_load") {
                    "load"
                } else if name.starts_with("global_store") {
                    "store"
                } else if name.starts_with("global_atomic") {
                    "atomic"
                } else {
                    "other"
                };
                if off {
                    t.insert("global_vgpr64_address".into());
                    t.insert(format!("global_vgpr64_address:{class}"));
                    t.insert(format!("global_vgpr64_address:saddr_{}", if ins.flat_saddr() == rdna::OP_NULL { "null" } else { "exec_hi" }));
                } else {
                    t.insert("global_sgpr_base".into());
                }
                t.insert("flat_global_scratch_any".into());
            }
            Enc::Flat => {
                t.insert("flat_instruction".into());
                t.insert("flat_global_scratch_any".into());
            }
            Enc::Scratch => {
                t.insert("scratch_instruction".into());
                t.insert("flat_global_scratch_any".into());
            }
            Enc::Ds => {
                if ins.ds_gds() {
                    t.insert("ds:gds_bit".into());
                }
                if name.starts_with("ds_gws_") {
                    t.insert("ds:gws".into());
                }
                if name == "ds_ordered_count" {
                    t.insert("ds:ordered_count".into());
                }
                if matches!(name, "ds_permute_b32" | "ds_bpermute_b32") && ins.ds_offset1() != 0 {
                    t.insert("ds:permute_offset1_not_zero".into());
                }
            }
            Enc::Exp => {
                // translate/mem.rs:6267 (targets 13..15 are ignored) and :5966 (a compressed MRTZ export's EN).
                let tgt = ins.exp_target();
                // The export targets, flags and the channel enables (RDNA 2 ISA export table: 0-7 MRT, 8 Z, 9 null, 12-15 position,
                // 20 primitive data, 32-63 parameters; the others are undefined).
                let class = match tgt {
                    0..=7 => "mrt",
                    8 => "z",
                    9 => "null",
                    12 => "pos0",
                    13 => "pos1",
                    14 => "pos2",
                    15 => "pos3",
                    20 => "prim",
                    32..=63 => "param",
                    _ => "undefined",
                };
                t.insert(format!("exp:target_{class}"));
                t.insert("exp:any".into());
                if ins.exp_vm() {
                    t.insert("exp:vm".into());
                }
                if ins.exp_done() {
                    t.insert("exp:done".into());
                }
                if ins.exp_compr() {
                    t.insert("exp:compr".into());
                    // The parameter targets with COMPR (covspips4: the packed 16-bit halves rule, `translate::mem::export`).
                    if (32..=63).contains(&tgt) {
                        t.insert("exp:param_compr".into());
                    }
                }
                if ins.exp_en() != 0 {
                    t.insert("exp:en_nonzero".into());
                }
                // The programs that use the rule `export_enable_empty_color_no_write` (the one test: `rdna::translate::export_writes_nothing`).
                if rdna::translate::export_writes_nothing(ins) {
                    t.insert("exp:en_zero_no_write".into());
                }
                if (13..=15).contains(&tgt) {
                    t.insert("exp:target_pos1_to_pos3".into());
                }
                if tgt == 8 {
                    let en = ins.exp_en();
                    if ins.exp_compr() {
                        if en & !0xF != 0 || (en & 3 != 0 && en & 3 != 3) || (en & 0xC != 0 && en & 0xC != 0xC) {
                            t.insert("exp:mrtz_compressed_en_invalid".into());
                        }
                    } else if en & 8 != 0 {
                        t.insert("exp:mrtz_alpha".into());
                    }
                }
            }
            _ => {}
        }
    }
    t
}

/// The pixel-input register words a pixel stage's own header carries (covspips4 census): the registers the pixel input rows name and the
/// translation refuses or counts by value. SPI_PS_IN_CONTROL (NUM_PRIM_INTERP bits 13:9, OFFCHIP_PARAM_EN bit 7), SPI_BARYC_CNTL (the four
/// *_CNTL bits 0, 4, 8, 12), SPI_PS_INPUT_CNTL_n (DUP bit 18, and the other bits the decode reads) and SPI_PS_INPUT_ADDR (LINE_STIPPLE_TEX bit 7).
/// Test-side and CPU-only: one pass over the header's register pairs per program; nothing runs in a frame.
pub(super) fn pixel_register_tags(s: &wholeset::Stage) -> BTreeSet<String> {
    let mut t = BTreeSet::new();
    let Some(px) = s.view.pixel() else { return t };
    t.insert("ps_reg:pixel_stage".into());
    let header = &s.view.header;
    if let Some(c) = super::super::store_id::recorded_ps_in_control(header) {
        t.extend(ps_in_control_tags(c));
    } else {
        t.insert("ps_reg:ps_in_control_not_one_pair".into());
    }
    match super::super::store_id::recorded_baryc(header) {
        Ok(b) => {
            for (bit, name) in [(0u32, "persp_center_cntl"), (4, "persp_centroid_cntl"), (8, "linear_center_cntl"), (12, "linear_centroid_cntl")] {
                if b >> bit & 1 != 0 {
                    t.insert(format!("ps_reg:baryc_{name}"));
                }
            }
            t.insert(format!("ps_reg:baryc_pos_float_location_{}", b >> 16 & 3));
        }
        Err(()) => {
            t.insert("ps_reg:baryc_duplicated".into());
        }
    }
    for c in super::super::store_id::recorded_ps_input_words(header) {
        if c >> 18 & 1 != 0 {
            t.insert("ps_reg:input_cntl_dup".into());
        }
    }
    if px.input_addr >> 7 & 1 != 0 {
        t.insert("ps_reg:addr_line_stipple_tex".into());
    }
    t
}

/// The tags of one SPI_PS_IN_CONTROL value (covspips4, covspips6): NUM_PRIM_INTERP (bits 13:9, Mesa gfx103.json) as `ps_reg:num_prim_interp_<n>` for
/// every program (the count per value) and `ps_reg:num_prim_interp_nonzero`, and OFFCHIP_PARAM_EN (bit 7). Test-side.
pub(super) fn ps_in_control_tags(c: u32) -> BTreeSet<String> {
    let mut t = BTreeSet::new();
    let n = c >> 9 & 0x1f;
    t.insert(format!("ps_reg:num_prim_interp_{n}"));
    if n != 0 {
        t.insert("ps_reg:num_prim_interp_nonzero".into());
    }
    if c >> 7 & 1 != 0 {
        t.insert("ps_reg:offchip_param_en".into());
    }
    t
}

/// The tags of one SPI_VS_OUT_CONFIG value (covspips6): PRIM_EXPORT_COUNT (bits 12:8, Mesa gfx103.json) as `vs_reg:prim_export_count_<n>` and
/// `vs_reg:prim_export_count_nonzero`: the per-primitive parameter exports the producer's primitive threads make (RADV `radv_precompute_registers_hw_vs`).
pub(super) fn vs_out_config_tags(c: u32) -> BTreeSet<String> {
    let mut t = BTreeSet::new();
    let m = c >> 8 & 0x1f;
    t.insert(format!("vs_reg:prim_export_count_{m}"));
    if m != 0 {
        t.insert("vs_reg:prim_export_count_nonzero".into());
    }
    t
}

/// The register words a vertex (NGG) stage's own header carries (covspips6 census): `vs_reg:ngg_stage` for every vertex stage, SPI_VS_OUT_CONFIG's
/// PRIM_EXPORT_COUNT per value, and `vs_reg:vs_out_config_absent` where the header records no such pair (or two). Test-side and CPU-only: one
/// header read per program; nothing runs in a frame.
pub(super) fn vertex_register_tags(s: &wholeset::Stage) -> BTreeSet<String> {
    let mut t = BTreeSet::new();
    if s.view.vertex().is_none() {
        return t;
    }
    t.insert("vs_reg:ngg_stage".into());
    match super::super::store_id::recorded_vs_out_config(&s.view.header) {
        Some(c) => t.extend(vs_out_config_tags(c)),
        None => {
            t.insert("vs_reg:vs_out_config_absent".into());
        }
    }
    t
}

/// The ALU modifier forms of one instruction (the rows of area isa/MOD-VALU and isa/MOD-SALU). Field positions are `rdna`'s own accessors
/// (lib.rs: `vop3_abs` ... `vop3_opsel`, `Ext` for SDWA and DPP) and the control classes are the arms of `translate/alu.rs` `dpp16`
/// (quad_perm 0x000..0x0FF, row_shl 0x101..0x10F, row_shr 0x111..0x11F, row_ror 0x121..0x12F, 0x140, 0x141, 0x150..0x15F, 0x160..0x16F).
fn modifier_tags(ins: &Inst, t: &mut BTreeSet<String>) {
    let bit = |w: u32, n: u32| rdna::bits(w, n, 1) != 0;
    match ins.enc {
        Enc::Vop3 | Enc::Vop3p => {
            if ins.lit.is_some() {
                t.insert("mod:vop3_literal".into());
            }
        }
        Enc::Sop2 | Enc::Sop1 | Enc::Sopc | Enc::Sopk => {
            if ins.lit.is_some() {
                t.insert("mod:salu_literal".into());
            }
        }
        _ => {}
    }
    if ins.enc == Enc::Vop3 {
        // The VOP3 opcode space (RDNA 2 ISA): 0-255 the VOPC opcodes, 256-319 VOP2, 384-511 VOP1.
        match ins.op {
            0..=255 => t.insert("mod:vop3_of_vopc".into()),
            256..=319 => t.insert("mod:vop3_of_vop2".into()),
            384..=511 => t.insert("mod:vop3_of_vop1".into()),
            _ => false,
        };
        if !ins.is_vop3b() {
            if ins.vop3_abs() != 0 || ins.vop3_neg() != 0 {
                t.insert("mod:vop3_abs_neg".into());
            }
            if ins.vop3_omod() != 0 {
                t.insert("mod:vop3_omod".into());
            }
            if ins.vop3_opsel() != 0 {
                t.insert("mod:vop3_opsel".into());
            }
        }
        if ins.vop3_clamp() {
            t.insert("mod:vop3_clamp".into());
        }
    }
    if matches!(ins.enc, Enc::Sop2 | Enc::Sop1 | Enc::Sopc) {
        let hit = |c: u16| (235..=239).contains(&c);
        let two = matches!(ins.enc, Enc::Sop2 | Enc::Sopc);
        if hit(ins.ssrc0()) || (two && hit(ins.ssrc1())) {
            t.insert("mod:salu_src_235_239".into());
        }
    }
    match ins.ext {
        Ext::None => {}
        Ext::Sdwa(_) => {
            t.insert("mod:sdwa".into());
            if ins.sdwa_sdst().is_some() {
                t.insert("mod:sdwa_vopc_sd".into());
            }
        }
        Ext::Dpp8(_, fi) => {
            t.insert("mod:dpp8".into());
            if fi {
                t.insert("mod:dpp8_fetch_inactive".into());
            }
        }
        Ext::Dpp16(d) => {
            t.insert("mod:dpp16".into());
            let ctrl = rdna::bits(d, 8, 9);
            let class = match ctrl {
                0x000..=0x0FF => "quad_perm",
                0x101..=0x10F => "row_shl",
                0x111..=0x11F => "row_shr",
                0x121..=0x12F => "row_ror",
                0x140 | 0x141 => "row_mirror",
                0x150..=0x16F => "row_share_xmask",
                _ => "other",
            };
            t.insert(format!("mod:dpp16_{class}"));
            if matches!(class, "row_shl" | "row_shr" | "row_ror") {
                t.insert("mod:dpp16_row_shl_shr_ror".into());
            }
            if bit(d, 18) || bit(d, 19) || rdna::bits(d, 24, 4) != 0xF || rdna::bits(d, 28, 4) != 0xF {
                t.insert("mod:dpp16_bound_fetch_or_masks_not_full".into());
            }
        }
    }
}

/// What the translation of a pair variant says about its stages: tags per stage index of the set (vertex, then pixel).
fn pair_tags(
    device: &DeviceFacts, vs_idx: usize, vs: &Entry, ps: Option<(usize, &Entry)>, mrt: &[MrtClasses],
) -> Vec<(usize, String)> {
    use super::{Program, StageRecord};
    use crate::gpu::native_frame::stagedecode::{file_mesh_spec, file_pixel_spec, file_vertex_spec};
    let mut out: Vec<(usize, String)> = Vec::new();
    let none: Vec<Vec<rdna::translate::ResSpec>> = vec![Vec::new()];
    let zero: Vec<MrtClasses> = vec![[0u8; 8]];
    let (mrt, pres) = match ps {
        Some((_, p)) => (mrt, p.resources.as_ref().unwrap_or(&none)),
        None => (&zero[..], &none),
    };
    let vres = vs.resources.as_ref().unwrap_or(&none);
    let Some(vertex) = vs.stage.view.vertex() else { return out };
    for &form in &vs.forms {
        for vr in vres {
            for classes in mrt {
                for pr in pres {
                    let mut vspec = match (vs.stage.view.mesh, form) {
                        (Some(out), _) => file_mesh_spec(device, out, vs.stage.view.user_sgprs, vs.stage.view.trap_present, vertex.wave64, form.map(u16::from)),
                        (None, _) => file_vertex_spec(device, vs.stage.view.user_sgprs, vs.stage.view.trap_present, vertex.wave64, form),
                    };
                    vspec.clip_planes = true;
                    vspec.resources = vr.to_vec();
                    let record = |stage: &wholeset::Stage, spec: &rdna::translate::Spec| StageRecord {
                        header: stage.view.header.clone(), code: stage.code.clone(), code_hash: stage.code_hash, spec: spec.to_words(),
                        spirv_hash: 0, original_modules: Vec::new(), write_bits: None,
                    };
                    let ps_record = match ps {
                        Some((_, entry)) => {
                            let Some(px) = entry.stage.view.pixel() else { continue };
                            let mut spec = file_pixel_spec(device, entry.stage.view.user_sgprs, entry.stage.view.trap_present, px.wave64, px.input_addr, px.early_tests, px.export_formats, *classes, Vec::new());
                            spec.resources = pr.to_vec();
                            match super::wholeset::file_ps_words(device, &entry.stage.view.header, px.input_addr) {
                                Ok(words) => spec.ps_words = words,
                                Err(reason) => {
                                    out.push((vs_idx, format!("ps_words_refused:{reason}")));
                                    out.push((ps.map_or(vs_idx, |(p, _)| p), format!("ps_words_refused:{reason}")));
                                    continue;
                                }
                            }
                            Some(record(&entry.stage, &spec))
                        }
                        None => None,
                    };
                    let program = Program {
                        vs: record(&vs.stage, &vspec), ps: ps_record, push: false, sgpr_pc: false, flags: 0,
                        bindings: Vec::new(), store_ids: super::NativeTags::from([super::NativeTag::Unformed(super::super::store_id::Unformed::GameFile)]),
                    };
                    let both = |tag: String, out: &mut Vec<(usize, String)>| {
                        out.push((vs_idx, tag.clone()));
                        if let Some((p, _)) = ps {
                            out.push((p, tag));
                        }
                    };
                    let canon = match super::tool::canonical_program(program) {
                        Ok(c) => c,
                        Err(reason) => {
                            both(format!("canonical_program_refused:{}", super::compute::normalized(&reason)), &mut out);
                            continue;
                        }
                    };
                    let stages: Vec<(usize, &StageRecord)> = std::iter::once((vs_idx, &canon.vs)).chain(ps.zip(canon.ps.as_ref()).map(|((p, _), r)| (p, r))).collect();
                    for (idx, rec) in stages {
                        let spec = match rec.key_spec() {
                            Ok(s) => s,
                            Err(_) => {
                                out.push((idx, "spec_not_canonical".into()));
                                continue;
                            }
                        };
                        match crate::gpu::shaders::translate_code_unkept(&rec.code, rec.code_hash, spec) {
                            Ok(t) => {
                                out.push((idx, "translated".into()));
                                for w in &t.out.warnings {
                                    out.push((idx, format!("warn:{}", super::compute::normalized(w))));
                                }
                            }
                            Err(e) => out.push((idx, format!("translate_failed:{}", super::compute::normalized(&e)))),
                        }
                    }
                }
            }
        }
    }
    out
}

fn device_variants() -> [(&'static str, DeviceFacts); 2] {
    [
        ("dev_off", DeviceFacts::default()),
        ("dev_on", DeviceFacts { barycentric: true, bary_gs: true, robust2_null: true, subgroup_partitioned: true, early_and_late: false, pixel_interlock: false, vs_out: rdna::translate::posexport::Offer { clip_distance: true, cull_distance: true, output_layer: true, output_viewport_index: true, viewport_index_layer_ext: true, multi_viewport: true, max_clip: 8, max_cull: 8, max_combined: 8, max_viewports: 16, max_framebuffer_layers: 256 } }),
    ]
}

#[derive(Default)]
struct Tally {
    /// (device, stage kind, tag) -> distinct program ids (first three kept as examples) and the count.
    n: BTreeMap<(String, String, String), (u64, Vec<String>)>,
}

impl Tally {
    fn add(&mut self, dev: &str, kind: &str, tag: &str, id: &str) {
        let e = self.n.entry((dev.into(), kind.into(), tag.into())).or_default();
        e.0 += 1;
        if e.1.len() < 3 {
            e.1.push(id.into());
        }
    }
}

fn run(game: &Path, out_dir: &Path) -> Result<String, String> {
    if out_dir.exists() {
        return Err(format!("{} exists: covscan3 writes into a new folder only", out_dir.display()));
    }
    let t0 = Instant::now();
    super::tool::set_bindless_records(true);
    let e = covscan::enumerate(game)?;
    let mut tally = Tally::default();
    // 1. Instruction forms and the compute proofs, per distinct program (every stage kind the files hold).
    let forms: Vec<(String, String, BTreeSet<String>)> = wholetool::parallel(&e.progs, wholetool::threads(), |p| {
        let kind = p.stage.tag();
        let (code, extra): (Vec<u32>, BTreeSet<String>) = match &p.unit {
            Unit::Gfx(s) => {
                // The header's wave size of the stage (the spec the store build gives it): a lane read in a wave64 stage is the
                // translator's own "wave64 lane read within the 32-lane subgroup" case (translate/mod.rs:2838).
                let wave64 = s.view.vertex().map(|v| v.wave64).or_else(|| s.view.pixel().map(|p| p.wave64)).unwrap_or(false);
                let mut x = BTreeSet::new();
                if wave64 {
                    x.insert("stage_wave64".to_string());
                }
                x.extend(pixel_register_tags(s));
                x.extend(vertex_register_tags(s));
                (s.code.clone(), x)
            }
            Unit::Compute(cap) => (cap.code.clone(), BTreeSet::new()),
            Unit::Refused { code, .. } | Unit::Other { code } => (code.clone(), BTreeSet::new()),
        };
        let mut tags = extra;
        match rdna::decode_program(&code) {
            Err(_) => {
                tags.insert("decode:code_undecodable".into());
            }
            Ok(insts) => {
                tags.extend(form_tags(&insts));
                if let Unit::Compute(cap) = &p.unit {
                    let user = ComputeRegs::read(&cap.header).map(|r| r.user_sgprs() as u16);
                    match user {
                        Err(_) => {
                            tags.insert("compute_header:unreadable".into());
                        }
                        Ok(user) => {
                            match crate::gpu::native_frame::fillproof::prove(&insts, user) {
                                Ok(_) => tags.insert("fill_proof:ok".into()),
                                Err(why) => tags.insert(format!("fill_proof:{why}")),
                            };
                            match crate::gpu::native_frame::copyproof::prove(&insts, user) {
                                Ok(_) => tags.insert("copy_proof:ok".into()),
                                Err(why) => tags.insert(format!("copy_proof:{}", why.split(':').next().unwrap_or(why))),
                            };
                            if crate::gpu::native_frame::compute::wave_order_can_matter(&insts) {
                                tags.insert("gfx_dispatch_order_can_matter".into());
                            }
                        }
                    }
                }
            }
        }
        (p.id.clone(), kind, tags)
    });
    for (id, kind, tags) in &forms {
        tally.add("-", kind, "program", id);
        for t in tags {
            tally.add("-", kind, t, id);
        }
    }
    let t_forms = t0.elapsed().as_secs_f64();

    // 2. The translation of every pair variant of the whole-game set, per device (`DS_COVSCAN3_TRANSLATE=0` writes the forms only).
    if std::env::var("DS_COVSCAN3_TRANSLATE").is_ok_and(|v| v == "0") {
        return finish(out_dir, &tally, &e, &forms, &[], 0, &BTreeMap::new(), t0, t_forms);
    }
    let set = wholetool::load_set(game)?;
    let all = wholetool::entries(&set);
    let mut pairs: Vec<(usize, Option<usize>)> = Vec::new();
    for (v, p) in set.all_pairs() {
        if all[v].refusal().is_none() && all[p].refusal().is_none() {
            pairs.push((v, Some(p)));
        }
    }
    for &v in &set.vertex_only {
        if all[v].refusal().is_none() {
            pairs.push((v, None));
        }
    }
    // The colour Locations a pixel stage needs after typing (`wholeset::output_locations`): the count against a few device limits.
    let mut locs: BTreeMap<u32, u64> = BTreeMap::new();
    for (i, en) in all.iter().enumerate() {
        if let Some(px) = en.stage.view.pixel() {
            if en.refusal().is_none() {
                let n = wholeset::output_locations(px.export_formats, &en.facts);
                for limit in [4u32, 8, 16] {
                    if n > limit {
                        *locs.entry(limit).or_default() += 1;
                        tally.add("-", "ps", &format!("output_locations_over_{limit}"), &format!("ps:{:016x}", all[i].stage.content.get()));
                    }
                }
            }
        }
    }
    let mut translate_secs = Vec::new();
    for (dev_name, device) in device_variants() {
        let start = Instant::now();
        let results = wholetool::parallel(&pairs, wholetool::threads(), |&(v, p)| {
            let mrt = match p {
                Some(p) => {
                    let px = all[p].stage.view.pixel().unwrap();
                    wholeset::mrt_variants(px.export_formats, &all[p].facts)
                }
                None => Vec::new(),
            };
            pair_tags(&device, v, &all[v], p.map(|p| (p, &all[p])), &mrt)
        });
        let mut per_stage: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
        for r in results {
            for (idx, tag) in r {
                per_stage.entry(idx).or_default().insert(tag);
            }
        }
        for (idx, tags) in &per_stage {
            let st = &all[*idx].stage;
            let kind = if st.view.vertex().is_some() { "vs" } else { "ps" };
            let id = format!("{kind}:{:016x}", st.content.get());
            for t in tags {
                tally.add(dev_name, kind, t, &id);
            }
        }
        translate_secs.push((dev_name, start.elapsed().as_secs_f64(), per_stage.len()));
    }

    finish(out_dir, &tally, &e, &forms, &translate_secs, pairs.len(), &locs, t0, t_forms)
}

#[allow(clippy::too_many_arguments)]
fn finish(
    out_dir: &Path, tally: &Tally, e: &covscan::Enumerated, forms: &[(String, String, BTreeSet<String>)], translate_secs: &[(&str, f64, usize)],
    pairs: usize, locs: &BTreeMap<u32, u64>, t0: Instant, t_forms: f64,
) -> Result<String, String> {
    std::fs::create_dir_all(out_dir).map_err(|x| x.to_string())?;
    let mut text = String::from("device\tstage\ttag\tprograms\texample_program_ids\n");
    for ((dev, kind, tag), (n, ex)) in &tally.n {
        let _ = writeln!(text, "{dev}\t{kind}\t{tag}\t{n}\t{}", ex.join(","));
    }
    std::fs::write(out_dir.join("tags.tsv"), text).map_err(|x| x.to_string())?;
    let mut s = String::from("# covscan3 summary\n\n");
    let _ = writeln!(s, "- programs scanned for instruction forms (distinct, with refused): {}; stage kinds: {}", e.progs.len(), {
        let mut c: BTreeMap<String, u64> = BTreeMap::new();
        for (_, k, _) in forms {
            *c.entry(k.clone()).or_default() += 1;
        }
        c.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(",")
    });
    let _ = writeln!(s, "- pair translations: {} pairs and vertex-only stages; stages that got a translation: {}", pairs, translate_secs.iter().map(|(d, t, n)| format!("{d}: {n} stages in {t:.1} s")).collect::<Vec<_>>().join("; "));
    let _ = writeln!(s, "- pixel stages needing more colour Locations than a limit after typing: {}", locs.iter().map(|(l, n)| format!("over {l}={n}")).collect::<Vec<_>>().join(", "));
    let _ = writeln!(s, "- time: forms {t_forms:.1} s, total {:.1} s ({} threads)", t0.elapsed().as_secs_f64(), wholetool::threads());
    std::fs::write(out_dir.join("summary.md"), &s).map_err(|x| x.to_string())?;
    Ok(s)
}

/// The scan 3 run. Ignored: it reads the game folder (`DS_COVSCAN_GAME`) and writes a new folder (`DS_COVSCAN_OUT`).
#[test]
#[ignore = "reads the game's files named by DS_COVSCAN_GAME and writes the new folder DS_COVSCAN_OUT"]
fn covscan3() {
    let game = std::env::var("DS_COVSCAN_GAME").expect("DS_COVSCAN_GAME names the game folder");
    let out = std::env::var("DS_COVSCAN_OUT").expect("DS_COVSCAN_OUT names a new output folder");
    let summary = run(Path::new(&game), Path::new(&out)).unwrap();
    println!("{summary}");
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An instruction of encoding `enc` whose name is `name`, with the given words.
    fn inst(enc: Enc, name: &str, w0: u32, w1: u32) -> Inst {
        for op in 0..1024u16 {
            let i = Inst { enc, op, pc: 0, len: 2, w0, w1, lit: None, ext: Ext::None, nsa: [0; 12] };
            if i.base_name() == Some(name) {
                return i;
            }
        }
        panic!("no opcode named {name}");
    }

    #[test]
    fn a_global_load_with_a_null_or_exec_hi_base_is_the_64_bit_vgpr_form_and_one_with_an_sgpr_base_is_not() {
        let null = inst(Enc::Global, "global_load_dword", 0, u32::from(rdna::OP_NULL) << 16);
        let hi = inst(Enc::Global, "global_store_dword", 0, u32::from(rdna::OP_EXEC_HI) << 16);
        let base = inst(Enc::Global, "global_load_dword", 0, 4 << 16);
        let t = form_tags(&[null, hi]);
        assert!(t.contains("global_vgpr64_address:load") && t.contains("global_vgpr64_address:store"));
        assert!(t.contains("global_vgpr64_address:saddr_null") && t.contains("global_vgpr64_address:saddr_exec_hi"));
        let t = form_tags(&[base]);
        assert!(!t.contains("global_vgpr64_address") && t.contains("global_sgpr_base"));
    }

    /// `export_enable_empty_color_no_write`: a program with an export of no enabled channel to MRT0-7 or MRTZ carries the tag
    /// `exp:en_zero_no_write` (the programs that use the rule); a real export, NULL and POS0 with EN=0 do not.
    #[test]
    fn a_no_write_export_is_tagged_and_the_other_exports_are_not() {
        let tags = |target: u32, en: u32| form_tags(&rdna::decode_native_program(&[0xf800_0000 | 1 << 11 | target << 4 | en, 0, 0xbf81_0000]).unwrap());
        for target in 0..=8 {
            assert!(tags(target, 0).contains("exp:en_zero_no_write"), "target {target}");
            assert!(!tags(target, 0xf).contains("exp:en_zero_no_write"), "target {target}");
        }
        for target in [9, 12, 20, 32] {
            assert!(!tags(target, 0).contains("exp:en_zero_no_write"), "target {target}");
        }
    }

    /// covspips4: a COMPR export to a parameter target carries `exp:param_compr`; a COMPR export to another target, and a full-width
    /// parameter export, do not.
    #[test]
    fn a_compressed_parameter_export_is_tagged_and_the_other_exports_are_not() {
        let tags = |target: u32, compr: bool| form_tags(&rdna::decode_native_program(&[0xf800_0000 | u32::from(compr) << 10 | target << 4 | 0x3, 0, 0xbf81_0000]).unwrap());
        for target in [32u32, 40, 63] {
            let t = tags(target, true);
            assert!(t.contains("exp:param_compr") && t.contains("exp:compr") && t.contains("exp:target_param"), "target {target}");
            let t = tags(target, false);
            assert!(!t.contains("exp:param_compr") && !t.contains("exp:compr") && t.contains("exp:target_param"), "target {target}");
        }
        for target in [0u32, 8, 12, 20] {
            let t = tags(target, true);
            assert!(t.contains("exp:compr") && !t.contains("exp:param_compr"), "target {target}");
        }
    }

    #[test]
    fn the_buffer_lds_and_tfe_bits_and_the_unlisted_atomics_are_found() {
        let lds = inst(Enc::Mubuf, "buffer_load_dword", 1 << 16, 0);
        let tfe = inst(Enc::Mubuf, "buffer_store_dword", 0, 1 << 23);
        let plain = inst(Enc::Mubuf, "buffer_load_dword", 0, 0);
        assert!(form_tags(&[lds]).contains("buf:lds"));
        assert!(form_tags(&[tfe]).contains("buf:tfe"));
        assert!(!form_tags(&[plain]).contains("buf:lds_or_tfe"));
        let inc = inst(Enc::Mubuf, "buffer_atomic_inc", 0, 0);
        let add = inst(Enc::Mubuf, "buffer_atomic_add", 0, 0);
        assert!(form_tags(&[inc]).contains("buf:atomic_unlisted"));
        assert!(!form_tags(&[add]).contains("buf:atomic_unlisted"));
    }

    #[test]
    fn the_mimg_bits_are_read_at_the_guide_positions() {
        let i = inst(Enc::Mimg, "image_load", (1 << 12) | (1 << 16) | (1 << 25), 0);
        let t = form_tags(&[i]);
        assert!(t.contains("mimg:unorm") && t.contains("mimg:tfe") && t.contains("mimg:slc") && !t.contains("mimg:lwe"));
        assert!(t.contains("mimg:tfe_or_lwe"));
        let a16 = inst(Enc::Mimg, "image_sample", 0, 1 << 30);
        assert!(form_tags(&[a16]).contains("mimg:a16_or_d16_other_form"));
        let ok = inst(Enc::Mimg, "image_load", 0, 1 << 30);
        assert!(!form_tags(&[ok]).contains("mimg:a16_or_d16_other_form"));
    }

    #[test]
    fn the_alu_modifier_forms_and_the_dpp_control_classes_are_tagged() {
        let mut v = inst(Enc::Vop2, "v_add_f32", 0, 0);
        v.ext = Ext::Dpp16((0x141 << 8) | (1 << 19) | (0xF << 24) | (0xF << 28));
        let t = form_tags(&[v]);
        assert!(t.contains("mod:dpp16") && t.contains("mod:dpp16_row_mirror") && t.contains("mod:dpp16_bound_fetch_or_masks_not_full"));
        v.ext = Ext::Dpp16(0x130 << 8);
        assert!(form_tags(&[v]).contains("mod:dpp16_other"));
        let mut c = inst(Enc::Vop3, "v_add_f32", 1 << 15, 0);
        let t = form_tags(&[c]);
        assert!(t.contains("mod:vop3_clamp") && !t.contains("mod:vop3_abs_neg"));
        c.w1 = 1 << 29;
        assert!(form_tags(&[c]).contains("mod:vop3_abs_neg"));
        let mut s = inst(Enc::Sop2, "s_add_u32", 235, 0);
        assert!(form_tags(&[s]).contains("mod:salu_src_235_239"));
        s.w0 = 4;
        assert!(!form_tags(&[s]).contains("mod:salu_src_235_239"));
    }
}
