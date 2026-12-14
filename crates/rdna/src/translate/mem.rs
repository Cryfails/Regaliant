//! Memory, image, interpolation, export and stage-interface semantics.

use super::EmissionHook;
use super::what_if::mem_checks as checks;
use super::what_if::{Visit, pops_checks::Observer};
use super::{e, ok, ImageDim, NumClass, ResSpec, Stage, R, T};
use crate::format::{self, Num};
use crate::{bits, Enc, Inst};
use rspirv::dr::Operand;
use rspirv::spirv::{self, BuiltIn, Capability, Decoration, GlslStd450Op as GLOp, ImageOperands, StorageClass, Word};

pub(super) mod decisions;
pub(super) mod diagnostics;
use diagnostics::MemoryPoint;

// ---------------------------------------------------------------------------
// Stage inputs

/// PS input VGPR counts per SPI_PS_INPUT_ADDR bit.
const PS_INPUT_VGPRS: [u32; 16] = [2, 2, 2, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1];

/// COMPUTE_PGM_RSRC2.LDS_SIZE counts 128 dwords: AMD's PAL (`GPUOpen-Drivers/pal`, `src/core/hw/gfxip/gfx9/gfx9Chip.h`, shared by the
/// GFX10 parts), under the comment "Gfx9 interpretation of the LDS_SIZE register field: the granularity of the value in DWORDs and the
/// amount of bits to shift": `Gfx9LdsDwGranularity = 128`, `Gfx9LdsDwGranularityShift = 7`. The field is bits 23:15 (Mesa
/// `gfx103.json`, COMPUTE_PGM_RSRC2.LDS_SIZE).
pub const LDS_UNIT_DWORDS: u32 = 128;
/// The most workgroup memory a translation declares: 16384 dwords (64 KiB), 128 field units. The RDNA 2 ISA guide (section 2.3.1) lets "a
/// single workgroup ... allocate up to 64kB of LDS space", so no workgroup of the console has a larger LDS_SIZE and a field above it
/// names an LDS no wave can have. Vulkan's `maxComputeSharedMemorySize` is a device limit (the least it may report is 16 KiB), so what a
/// device takes is checked where the pipeline is made (`store/compute.rs` `device_workgroup_fits`, with the device's own figure); this bound is
/// the one the store's compute path refuses above too (`store/compute.rs` `MAX_LDS_DWORDS`). A larger LDS_SIZE is the named refusal
/// `lds_size_over_limit` (the warning refuses the program; the module clamps).
pub const LDS_MAX_DWORDS: u32 = 16_384;

pub(super) fn lds_dwords(rsrc2: u32) -> u32 {
    bits(rsrc2, 15, 9) * LDS_UNIT_DWORDS
}

pub(super) fn lds_over_limit(dwords: u32) -> bool {
    dwords > LDS_MAX_DWORDS
}

/// COMPUTE_PGM_RSRC2.TG_SIZE_EN (Mesa `gfx103.json`: bit 10).
const RSRC2_TG_SIZE_EN: u32 = 1 << 10;

/// The merged wave info (s3) the vertex stage starts with: ES threads in [7:0], GS threads in [15:8], wave id in the group 0 (a
/// stage is one wave). `export_class` proves scalar constants from it.
pub const NGG_WAVE_INFO: u32 = 0x4040;

pub fn stage_inputs<H: EmissionHook>(tr: &mut T<'_, H>) -> R<()> {
    match tr.spec.stage {
        Stage::Vertex => {
            // NGG (merged ES/GS) wave: s3 = merged wave info (ES threads in
            // [7:0], GS threads in [15:8]); v0 = primitive export data,
            // v5 = vertex id, v8 = instance id.
            let k = tr.u(NGG_WAVE_INFO);
            tr.set_sreg(3, k)?;
            let vid = tr.input(tr.t.i32, Some(BuiltIn::VertexIndex), None);
            let iid = tr.input(tr.t.i32, Some(BuiltIn::InstanceIndex), None);
            let v = e(tr.b.load(tr.t.i32, None, vid, None, []))?;
            let v = tr.to_u(v)?;
            tr.set_vreg_raw(5, v)?;
            let i = e(tr.b.load(tr.t.i32, None, iid, None, []))?;
            let mut i = tr.to_u(i)?;
            if tr.spec.base_instance_sgpr.is_some() || tr.spec.clip_planes {
                // A draw whose arguments the GPU reads: the start instance
                // reaches the shader as the command processor hands it over
                // (in a user SGPR, when the stage's header names one), the
                // instance id counts from 0 (DrawParameters is core in
                // SPIR-V 1.3). Vulkan (interfaces.adoc, InstanceIndex and
                // BaseInstance): the built-in counts from the first instance, so every vertex stage
                // of the one form (`Spec::clip_planes`) subtracts it, whether
                // or not it reads the start instance itself: the draw always
                // passes its first instance.
                tr.b.capability(rspirv::spirv::Capability::DrawParameters);
                let bid = tr.input(tr.t.i32, Some(BuiltIn::BaseInstance), None);
                let b = e(tr.b.load(tr.t.i32, None, bid, None, []))?;
                let b = tr.to_u(b)?;
                if let Some(k) = tr.spec.base_instance_sgpr {
                    tr.set_sreg(k as u32, b)?;
                }
                i = e(tr.b.i_sub(tr.t.u32, None, i, b))?;
            }
            tr.set_vreg_raw(8, i)?;
            tr.vertex_ids = Some((v, i));
            // The interface by semantic: a Location no exported semantic names is written zero, so every Location a pixel
            // stage's semantic can name has an output to match (Vulkan, interfaces.adoc, Interface Matching).
            let zero_locations: Vec<u32> = tr.spec.out_semantics.iter().filter(|&&(p, _)| p == super::semantic::ZERO_PARAM).filter_map(|&(_, s)| super::semantic::semantic_location(s)).collect();
            if !zero_locations.is_empty() {
                let z = tr.f(0.0);
                let zv = e(tr.b.composite_construct(tr.t.v4f, None, [z, z, z, z]))?;
                for location in zero_locations {
                    let var = tr.output(tr.t.v4f, None, Some(location));
                    ok(tr.b.store(var, zv, None, []))?;
                }
            }
        }
        Stage::TessEval => {
            // The domain program of a tessellation draw, as the game's NGG form runs it (AMD RDNA 2 ISA 3.12.2, the ES+GS table, with the
            // ES stage a domain shader; Mesa `ac_shader_args` for the VGPRs after the five NGG ones): s3 the merged wave info (the same
            // word as the vertex stage), s4 the off-chip base of the patch's thread group, v5 and v6 the domain point (u, v as floats),
            // v7 the patch's index in its thread group, v8 the patch id. The domain point is `TessCoord` x and y: the control stage
            // declares the upper-left domain origin (`tess::tess_tcs`), where radv's own mapping is the identity
            // (`radv_emit_tess_domain_origin_state`: the winding flips only for another origin). The patch id is `PrimitiveId`,
            // which the generated control stage and the words it forwards make the patch's id in its instance.
            let words = tr.tess_words.expect("a tessellation evaluation stage has its patch words");
            let k = tr.u(NGG_WAVE_INFO);
            tr.set_sreg(3, k)?;
            tr.set_sreg(4, words[super::tess::W_OC_BASE])?;
            let coord = tr.input(tr.t.v3f, Some(BuiltIn::TessCoord), None);
            let c = e(tr.b.load(tr.t.v3f, None, coord, None, []))?;
            for (reg, lane) in [(5u32, 0u32), (6, 1)] {
                let f = e(tr.b.composite_extract(tr.t.f32, None, c, [lane]))?;
                let bits = tr.to_u(f)?;
                tr.set_vreg_raw(reg, bits)?;
            }
            tr.set_vreg_raw(super::tess::DOMAIN_REL_PATCH_VGPR as u32, words[super::tess::W_REL_PATCH])?;
            tr.set_vreg_raw(8, words[super::tess::W_PATCH_ID])?;
            tr.vertex_ids = Some((words[super::tess::W_REL_PATCH], words[super::tess::W_PATCH_ID]));
            let zero_locations: Vec<u32> = tr.spec.out_semantics.iter().filter(|&&(p, _)| p == super::semantic::ZERO_PARAM).filter_map(|&(_, s)| super::semantic::semantic_location(s)).collect();
            if !zero_locations.is_empty() {
                let z = tr.f(0.0);
                let zv = e(tr.b.composite_construct(tr.t.v4f, None, [z, z, z, z]))?;
                for location in zero_locations {
                    let var = tr.output(tr.t.v4f, None, Some(location));
                    ok(tr.b.store(var, zv, None, []))?;
                }
            }
        }
        Stage::Fragment => {
            let fc = tr.input(tr.t.v4f, Some(BuiltIn::FragCoord), None);
            tr.frag_coord = Some(fc);
            // A point sprite input (`PsWords::sprite`) reads the point coordinate (Vulkan: PointCoord, normalized to the size of the point with its
            // origin in the upper left corner of the point; defined for point primitives, which the draw's decode checks).
            if tr.spec.ps_words.sprite.iter().any(|&w| w & super::SPRITE_ON != 0 && (0..4).any(|c| matches!((w >> (3 * c)) & 7, 2 | 3))) {
                tr.point_coord = Some(tr.input(tr.t.v2f, Some(BuiltIn::PointCoord), None));
            }
            let ff = tr.input(tr.t.bool_, Some(BuiltIn::FrontFacing), None);
            let fcv = e(tr.b.load(tr.t.v4f, None, fc, None, []))?;
            // The AA mask of the pixel's quad position (`Spec::ps_out`, `psout`): made once here, in the entry block.
            if let Some(a) = tr.spec.ps_out.aa {
                tr.aa_val = Some(super::psout::aa_value(tr, &a, fcv)?);
            }
            // Barycentrics (perspective-correct and linear): vertex 0's
            // weight is 1 - i - j, as in the hardware's (i, j) VGPRs.
            let bary = if tr.spec.barycentric {
                tr.b.capability(rspirv::spirv::Capability::FragmentBarycentricKHR);
                tr.b.extension("SPV_KHR_fragment_shader_barycentric");
                let p = tr.input(tr.t.v3f, Some(BuiltIn::BaryCoordKHR), None);
                let l = tr.input(tr.t.v3f, Some(BuiltIn::BaryCoordNoPerspKHR), None);
                let pv = e(tr.b.load(tr.t.v3f, None, p, None, []))?;
                let lv = e(tr.b.load(tr.t.v3f, None, l, None, []))?;
                tr.bary = Some((pv, lv));
                tr.bary_vars = Some((p, l));
                Some((pv, lv))
            } else if let Some(io) = tr.bary_io.clone() {
                // From the geometry shader (`gs::bary_gs`): (1, 0, 0),
                // (0, 1, 0), (0, 0, 1) at the vertices, interpolated
                // perspective-correct and linear.
                let p = tr.input(tr.t.v4f, None, Some(io.bary[0]));
                let l = tr.input(tr.t.v4f, None, Some(io.bary[1]));
                tr.b.decorate(l, Decoration::NoPerspective, []);
                let p4 = e(tr.b.load(tr.t.v4f, None, p, None, []))?;
                let l4 = e(tr.b.load(tr.t.v4f, None, l, None, []))?;
                let pv = e(tr.b.vector_shuffle(tr.t.v3f, None, p4, p4, [0, 1, 2]))?;
                let lv = e(tr.b.vector_shuffle(tr.t.v3f, None, l4, l4, [0, 1, 2]))?;
                tr.bary = Some((pv, lv));
                tr.bary_vars = Some((p, l));
                Some((pv, lv))
            } else {
                None
            };
            // The samples of the pixel (`SampleMode`). A stage that runs for every sample reads `SampleId`, which is what makes a shader-object
            // fragment shader run that way ("If a fragment shader entry point's interface includes an input variable decorated with SampleId, Sample
            // Shading is considered enabled with a minSampleShading value of 1.0", Vulkan, interfaces; the capability is SampleRateShading), and the
            // ANCILLARY VGPR carries the id in bits 11:8 (AMD's LLPC `BuiltInSampleId`: "gl_SampleID = Ancillary[11:8]"; the other fields of the VGPR
            // are zero here, and a draw whose program may read them is refused by the draw's decode, `stagedecode`). A multisampled stage that reads
            // SAMPLE_COVERAGE takes the SPIR-V `SampleMask` input, "a bitmask of the set of samples covered by the primitive" (Vulkan, interfaces,
            // SampleMask). Neither is made for a `Single` stage, so its translation is what it always was.
            let sample_id = if tr.spec.sample_mode == super::SampleMode::PerSample {
                tr.b.capability(rspirv::spirv::Capability::SampleRateShading);
                let v = tr.input(tr.t.i32, Some(BuiltIn::SampleId), None);
                tr.b.decorate(v, Decoration::Flat, []);
                let id = e(tr.b.load(tr.t.i32, None, v, None, []))?;
                Some(tr.to_u(id)?)
            } else {
                None
            };
            let coverage_in = if tr.spec.sample_mode == super::SampleMode::Multi && tr.spec.ps_input_addr & (1 << 14) != 0 {
                let one = tr.u(1);
                let arr = tr.b.type_array(tr.t.u32, one);
                let v = tr.input(arr, Some(BuiltIn::SampleMask), None);
                tr.b.decorate(v, Decoration::Flat, []);
                let p = tr.b.type_pointer(None, StorageClass::Input, tr.t.u32);
                let z = tr.u(0);
                let elem = e(tr.b.access_chain(p, None, v, [z]))?;
                let cov = e(tr.b.load(tr.t.u32, None, elem, None, []))?;
                // COVERAGE_AA_MASK_ENABLE (`psout::AaMasks::cover`): the coverage the program reads is the AA mask's.
                match (tr.spec.ps_out.aa, tr.aa_val) {
                    (Some(a), Some(m)) if a.cover => Some(e(tr.b.bitwise_and(tr.t.u32, None, cov, m))?),
                    _ => Some(cov),
                }
            } else {
                None
            };
            let mut vg = 0u32;
            let addr = if tr.spec.ps_input_addr == 0 { 0x2 } else { tr.spec.ps_input_addr };
            for bit in 0..16 {
                if addr & (1 << bit) == 0 {
                    continue;
                }
                let n = PS_INPUT_VGPRS[bit];
                // A CENTROID or SAMPLE pair the program reads (`psinput`): Vulkan's barycentrics interpolated at the pixel's centroid or at the
                // shaded sample (GLSL_EXT_fragment_shader_barycentric, Issue 2: `interpolateAtCentroid(gl_BaryCoordEXT)`,
                // `interpolateAtSample(gl_BaryCoordNoPerspEXT, sample)`). The other pairs, and a SAMPLE pair of a one-sample stage, are the
                // pixel centre's.
                let pair_at = if tr.pair_values >> bit & 1 != 0 && bary.is_some() && tr.bary_vars.is_some() {
                    let (pvar, lvar) = tr.bary_vars.unwrap();
                    let var = if bit < 3 && !tr.spec.pa_form.persp_off { pvar } else { lvar };
                    let ty = if tr.spec.barycentric { tr.t.v3f } else { tr.t.v4f };
                    match (bit & 3, sample_id) {
                        (2, _) => {
                            tr.b.capability(rspirv::spirv::Capability::InterpolationFunction);
                            Some(tr.glsl1(ty, GLOp::InterpolateAtCentroid, var)?)
                        }
                        (0, Some(id)) => {
                            tr.b.capability(rspirv::spirv::Capability::InterpolationFunction);
                            let id = tr.to_i(id)?;
                            Some(tr.glsl2(ty, GLOp::InterpolateAtSample, var, id)?)
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                for k in 0..n {
                    let val = match bit {
                        // PERSP_SAMPLE/CENTER/CENTROID and LINEAR_* (i, j): the centre, unless `pair_at`.
                        0..=2 | 4..=6 if bary.is_some() => {
                            let (pv, lv) = bary.unwrap();
                            // PA_SU_SC_MODE_CNTL.PERSP_CORR_DIS (`PaForm::persp_off`): the perspective inputs are the linear weights.
                            let src = pair_at.unwrap_or(if bit < 3 && !tr.spec.pa_form.persp_off { pv } else { lv });
                            let c = e(tr.b.composite_extract(tr.t.f32, None, src, [k + 1]))?;
                            tr.to_u(c)?
                        }
                        // PERSP_PULL_MODEL (`psinput`): {1/W, I/W, J/W}, 1/W Vulkan's FragCoord.w and I/W, J/W the CENTER pair's perspective
                        // weights times it (exact: FragCoord.w = sum l_k / w_k, p_k = (l_k / w_k) / sum). Only for a program that names it.
                        3 if bary.is_some() && tr.ps_layout.vgpr_named >> 3 & 1 != 0 => {
                            let w = e(tr.b.composite_extract(tr.t.f32, None, fcv, [3]))?;
                            if k == 0 {
                                tr.to_u(w)?
                            } else {
                                let (pv, _) = bary.unwrap();
                                let c = e(tr.b.composite_extract(tr.t.f32, None, pv, [k]))?;
                                let m = e(tr.b.f_mul(tr.t.f32, None, c, w))?;
                                tr.to_u(m)?
                            }
                        }
                        // POS_FIXED_PT (`psinput`): the integer pixel position, x in the low and y in the high 16 bits.
                        15 if tr.ps_layout.vgpr_named >> 15 & 1 != 0 => {
                            let mut parts = [0; 2];
                            for (c, part) in parts.iter_mut().enumerate() {
                                let x = e(tr.b.composite_extract(tr.t.f32, None, fcv, [c as u32]))?;
                                let fl = tr.glsl1(tr.t.f32, GLOp::Floor, x)?;
                                *part = e(tr.b.convert_f_to_u(tr.t.u32, None, fl))?;
                            }
                            let k16 = tr.u(16);
                            let hi = e(tr.b.shift_left_logical(tr.t.u32, None, parts[1], k16))?;
                            e(tr.b.bitwise_or(tr.t.u32, None, parts[0], hi))?
                        }
                        8..=10 => {
                            let c = e(tr.b.composite_extract(tr.t.f32, None, fcv, [(bit - 8) as u32]))?;
                            // SPI_BARYC_CNTL.POS_FLOAT_ULC 1 (`Spec::ps_words`): the upper-left corner of the pixel, a half pixel
                            // before Vulkan's FragCoord, which is the pixel's center (x and y; z is the depth either way).
                            if tr.spec.ps_words.pos_center && bit < 10 {
                                // POS_FLOAT_LOCATION 0 at a per-sample stage: the pixel's centre (RADV `radv_emit_rasterization_samples`: 2 only
                                // when the shader runs per sample, else 0), while Vulkan's FragCoord is the shaded sample's position under sample
                                // shading: the pixel's own coordinate plus a half (its upper-left corner with POS_FLOAT_ULC 1).
                                let fl = tr.glsl1(tr.t.f32, GLOp::Floor, c)?;
                                if tr.spec.ps_words.pos_ulc {
                                    tr.to_u(fl)?
                                } else {
                                    let half = tr.f(0.5);
                                    let c = e(tr.b.f_add(tr.t.f32, None, fl, half))?;
                                    tr.to_u(c)?
                                }
                            } else if tr.spec.ps_words.pos_ulc && bit < 10 {
                                let half = tr.f(0.5);
                                let c = e(tr.b.f_sub(tr.t.f32, None, c, half))?;
                                tr.to_u(c)?
                            } else {
                                tr.to_u(c)?
                            }
                        }
                        // POS_W_FLOAT holds the clip-space W (the view depth
                        // the title's soft particles and fog lookups read; AMD's
                        // own drivers take its reciprocal for gl_FragCoord.w),
                        // while FragCoord.w is 1/W: with 1/W the particles'
                        // depth fade never hid them behind walls (2026-11-11).
                        11 => {
                            let c = e(tr.b.composite_extract(tr.t.f32, None, fcv, [3]))?;
                            let one = tr.f(1.0);
                            let w = e(tr.b.f_div(tr.t.f32, None, one, c))?;
                            tr.to_u(w)?
                        }
                        12 => {
                            let f = e(tr.b.load(tr.t.bool_, None, ff, None, []))?;
                            if tr.spec.ps_words.front_all_bits {
                                // SPI_BARYC_CNTL.FRONT_FACE_ALL_BITS 1 (`PsWords::front_all_bits`): every bit of the VGPR is the facing,
                                // read by the game's programs as an integer nonzero test. One select, as the float form.
                                let all = tr.u(u32::MAX);
                                let none = tr.u(0);
                                e(tr.b.select(tr.t.u32, None, f, all, none))?
                            } else {
                                let one = tr.f(1.0);
                                let m1 = tr.f(-1.0);
                                let s = e(tr.b.select(tr.t.f32, None, f, one, m1))?;
                                tr.to_u(s)?
                            }
                        }
                        // ANCILLARY: the sample id in bits 11:8 under per-sample shading, else the zero it has always been given.
                        13 if sample_id.is_some() => {
                            let id = sample_id.unwrap();
                            let k8 = tr.u(8);
                            e(tr.b.shift_left_logical(tr.t.u32, None, id, k8))?
                        }
                        // SAMPLE_COVERAGE: the covered samples of a multisampled draw, the one sample of every other (a per-sample stage's
                        // coverage is the decode's refusal: no source gives its value, so it is a warning here).
                        14 if coverage_in.is_some() => coverage_in.unwrap(),
                        14 => {
                            if decisions::coverage(&mut tr.emission, None, sample_id.is_some()) {
                                let one = tr.u(1);
                                match (tr.spec.ps_out.aa, tr.aa_val) {
                                    (Some(a), Some(m)) if a.cover => e(tr.b.bitwise_and(tr.t.u32, None, one, m))?,
                                    _ => one,
                                }
                            } else {
                                tr.warn("sample coverage VGPR of a per-sample pixel stage (no source for its value)".to_string());
                                tr.u(0)
                            }
                        }
                        _ => tr.u(0),
                    };
                    tr.set_vreg_raw(vg + k, val)?;
                }
                vg += n;
            }
            super::psout::entry(tr, fcv)?;
            if !tr.strict_pops {
                // The reference route retains its existing synthetic wave inputs.
                let (collision, intrawave) = super::ps_collision_sgprs(tr.spec);
                if let Some(at) = collision {
                    let k = tr.u(super::POPS_COLLISION_SGPR);
                    tr.set_sreg(at, k)?;
                }
                if let Some(at) = intrawave {
                    let k = tr.u(0);
                    tr.set_sreg(at, k)?;
                }
            }
        }
        Stage::MeshGs(_) => super::meshgs::inputs(tr)?,
        Stage::Compute => {
            let identity = tr.identity;
            let lid = if identity { None } else { Some(tr.input(tr.t.v3u, Some(BuiltIn::LocalInvocationId), None)) };
            // Batched dispatches loaded WorkgroupId in the entry block (one
            // variable per built-in).
            let wid = if tr.batch_wg.is_none() { Some(tr.input(tr.t.v3u, Some(BuiltIn::WorkgroupId), None)) } else { None };
            let tid_cnt = (tr.spec.cs_rsrc2 >> 11) & 3;
            // The guest's thread index in its group and its lane in its wave. With `Spec::lane_identity` (a group of a
            // whole number of 32-lane subgroups) they are made from the subgroup built-ins alone (see `T::identity`):
            // the thread index is SubgroupId * 32 + SubgroupLocalInvocationId, the thread ids are cut from it, and
            // LocalInvocationId and LocalInvocationIndex are not read, so no claim about how Vulkan numbers invocations
            // inside a workgroup is made. Otherwise the thread ids are LocalInvocationId and the index is
            // LocalInvocationIndex (cross-lane operations are then refused, `T::identity_unproven`).
            let idx = if identity {
                let sgid = tr.input(tr.t.u32, Some(BuiltIn::SubgroupId), None);
                tr.b.capability(Capability::GroupNonUniform);
                let sg = e(tr.b.load(tr.t.u32, None, sgid, None, []))?;
                let in_sg = tr.subgroup_lane()?;
                // The required subgroup size (`T::frame`): 32 lanes, or the wide size the pipeline requires (`sgframe`).
                let r = tr.frame.lanes();
                let k32 = tr.u(r);
                let base = e(tr.b.i_mul(tr.t.u32, None, sg, k32))?;
                let idx = e(tr.b.i_add(tr.t.u32, None, base, in_sg))?;
                let [sx, sy, sz] = tr.spec.cs_local_size.map(|x| x.max(1));
                for k in 0..=tid_cnt.min(2) {
                    // x-fastest, as the hardware packs a group's threads into waves (the translation's numbering since
                    // `LocalInvocationIndex` was used for it).
                    let c = match k {
                        0 if sy * sz == 1 => idx,
                        0 => {
                            let kx = tr.u(sx);
                            e(tr.b.u_mod(tr.t.u32, None, idx, kx))?
                        }
                        1 if sy == 1 => tr.u(0),
                        1 => {
                            let kx = tr.u(sx);
                            let q = if sx == 1 { idx } else { e(tr.b.u_div(tr.t.u32, None, idx, kx))? };
                            if sz == 1 {
                                q
                            } else {
                                let ky = tr.u(sy);
                                e(tr.b.u_mod(tr.t.u32, None, q, ky))?
                            }
                        }
                        _ if sz == 1 => tr.u(0),
                        _ => {
                            let kxy = tr.u(sx * sy);
                            e(tr.b.u_div(tr.t.u32, None, idx, kxy))?
                        }
                    };
                    tr.set_vreg_raw(k, c)?;
                }
                idx
            } else {
                let lidx = tr.input(tr.t.u32, Some(BuiltIn::LocalInvocationIndex), None);
                let l = e(tr.b.load(tr.t.v3u, None, lid.unwrap(), None, []))?;
                for k in 0..=tid_cnt.min(2) {
                    let c = e(tr.b.composite_extract(tr.t.u32, None, l, [k]))?;
                    tr.set_vreg_raw(k, c)?;
                }
                e(tr.b.load(tr.t.u32, None, lidx, None, []))?
            };
            // Batched dispatches: x within the workgroup's own command.
            let w = match decisions::workgroup(&mut tr.emission, None, tr.batch_wg, wid) {
                Some(Ok((local, w0))) => e(tr.b.composite_insert(tr.t.v3u, None, local, w0, [0]))?,
                Some(Err(wid)) => e(tr.b.load(tr.t.v3u, None, wid, None, []))?,
                None => return Err("no workgroup id".into()),
            };
            tr.wg_id = Some(w);
            let mut s = tr.spec.user_base as u32 + tr.spec.user_sgprs as u32;
            for k in 0..3 {
                if tr.spec.cs_rsrc2 & (1 << (7 + k)) != 0 {
                    let c = e(tr.b.composite_extract(tr.t.u32, None, w, [k]))?;
                    tr.set_sreg(s, c)?;
                    s += 1;
                }
            }
            let mut tg_sreg = None;
            if tr.spec.cs_rsrc2 & RSRC2_TG_SIZE_EN != 0 {
                let v = tg_size_sgpr(tr, idx)?;
                tr.set_sreg(s, v)?;
                tg_sreg = Some(s);
            }
            tr.local_index = Some(idx);
            // A hull pass's wave inputs are the front end's (`tess::hull_inputs`), over the compute ones above.
            if tr.spec.cs_rsrc2 & super::tess::RSRC2_HULL != 0 {
                super::tess::hull_inputs(tr, idx, w)?;
            }
            // A padded group (`Spec::lane_pad`): an invocation past the group's threads is a lane with no work-item, which starts with its
            // EXEC bit 0 (RDNA 2 ISA, section 3.12.1, Table 6: EXEC is "workitem valid mask") and so writes nothing until the program turns
            // its bit on. In wave-mask mode the entry masks are the valid masks already (`translate`), the lane's own bit in them is 0.
            if tr.pad_threads != 0 && !tr.wave_masks {
                let threads: u32 = tr.spec.cs_local_size.iter().map(|&x| x.max(1)).product();
                let kt = tr.u(threads);
                let valid = e(tr.b.u_less_than(tr.t.bool_, None, idx, kt))?;
                let (one, zero) = (tr.u(1), tr.u(0));
                let lo = e(tr.b.select(tr.t.u32, None, valid, one, zero))?;
                tr.set_sreg(crate::OP_EXEC_LO as u32, lo)?;
            }
            // (Subgroup waves: lanes numbered within the subgroup, `T::lane`.)
            if !tr.sg_waves {
                let km = tr.u(if tr.spec.wave64 { 63 } else { 31 });
                tr.lane_id = Some(e(tr.b.bitwise_and(tr.t.u32, None, idx, km))?);
            }
            // The partial last group (`Spec::partial_tail`): a launch whose push word is not 0 gives the thread ids, the thread-group word and EXEC
            // of the packed tail group (`partial_tail`, source and rules there); a whole launch (word 0) keeps the values stored above.
            if let Some(word) = tr.cs_partial {
                super::partial_tail::entry(tr, word, idx, tid_cnt.min(2), tg_sreg)?;
            }
            let lds_dwords = lds_dwords(tr.spec.cs_rsrc2);
            if lds_dwords > 0 {
                let n = lds_dwords.min(LDS_MAX_DWORDS);
                if !decisions::lds_limit(&mut tr.emission, None, lds_dwords) {
                    tr.warn(format!("lds_size_over_limit: LDS of {lds_dwords} dwords clamped to {n}"));
                }
                let len = tr.u(n);
                let arr = tr.b.type_array(tr.t.u32, len);
                let pt = tr.b.type_pointer(None, StorageClass::Workgroup, arr);
                let v = tr.global_var(pt, StorageClass::Workgroup);
                tr.lds = Some(v);
            }
        }
    }
    Ok(())
}

/// The thread-group info SGPR of a compute stage with COMPUTE_PGM_RSRC2.TG_SIZE_EN set, as the RDNA 2 ISA guide (section 3.12,
/// "Initial Wave State", Compute Shader table) lays it out: `{first_wave, 6'h00, wave_id_in_group[4:0], 2'h0, ordered_append_term[11:0],
/// threadgroup_size_in_waves[5:0]}`, that is `[5:0]` the waves of the group, `[24:20]` this wave's id in it, `[31]` set on the first
/// wave (id 0). Each invocation is a wave of its own scalars, so the value is made per invocation from its group index: the guest's
/// wave is `wave_size` consecutive indices (x fastest, as the translation numbers lanes: `lane_id = index & (wave_size - 1)`), so
/// the wave id is `index / wave_size` and the count is `ceil(threads / wave_size)` of the dispatch's local size. `ordered_append_term`
/// is 0: the guide names it and uses it nowhere but the ordered-append unit (`ds_ordered_count`, section 11.2 table of DS opcodes),
/// and `gds` refuses that opcode by warning. Subgroup waves (`Spec::sg_waves`) make the host's subgroup the wave, whose size and
/// numbering the device chooses, so the guest's wave count is not known: the named refusal `tg_size_subgroup_waves`. More than 32
/// waves do not fit the 5-bit wave id: `tg_size_waves_over_field`. Cost: none per frame; per invocation one shift, one compare, one
/// select and two ors at the start of the shader, or a constant when the group is one wave.
fn tg_size_sgpr<H: EmissionHook>(tr: &mut T<'_, H>, idx: Word) -> R<Word> {
    let u = tr.t.u32;
    let threads: u32 = tr.spec.cs_local_size.iter().map(|&x| x.max(1)).product();
    let (wave_size, shift) = if tr.spec.wave64 { (64u32, 6u32) } else { (32, 5) };
    let waves = threads.div_ceil(wave_size);
    if !decisions::subgroup_waves(&mut tr.emission, None, tr.sg_waves) {
        tr.warn("tg_size_subgroup_waves: TG_SIZE_EN with subgroup waves (the guest wave is the host subgroup, its count unknown)".to_string());
    }
    if !decisions::wave_count(&mut tr.emission, None, u64::from(waves)) {
        tr.warn(format!("tg_size_waves_over_field: TG_SIZE_EN with {waves} waves (wave id is 5 bits)"));
    }
    let first = 1u32 << 31;
    if waves <= 1 {
        return Ok(tr.u(first | waves));
    }
    let k_shift = tr.u(shift);
    let wid = e(tr.b.shift_right_logical(u, None, idx, k_shift))?;
    let k20 = tr.u(20);
    let at = e(tr.b.shift_left_logical(u, None, wid, k20))?;
    let zero = tr.u(0);
    let is_first = e(tr.b.i_equal(tr.t.bool_, None, wid, zero))?;
    let kf = tr.u(first);
    let top = e(tr.b.select(u, None, is_first, kf, zero))?;
    let kw = tr.u(waves);
    let low = e(tr.b.bitwise_or(u, None, at, kw))?;
    e(tr.b.bitwise_or(u, None, top, low))
}

// ---------------------------------------------------------------------------
// Raw buffer access

fn dword_ptr<H: EmissionHook>(tr: &mut T<'_, H>, var: Word, idx: Word) -> R<Word> {
    let z = tr.u(0);
    e(tr.b.access_chain(tr.t.sb_u32, None, var, [z, idx]))
}

/// `Spec::addresses`: the resource a buffer placeholder stands for.
fn addressed<H: EmissionHook>(tr: &T<'_, H>, var: Word) -> Option<usize> {
    tr.buffer_res.get(&var).copied()
}

/// The u64 of two dwords (low, high).
fn u64_of<H: EmissionHook>(tr: &mut T<'_, H>, lo: Word, hi: Word) -> R<Word> {
    let v = e(tr.b.composite_construct(tr.t.v2u, None, [lo, hi]))?;
    e(tr.b.bitcast(tr.t.u64, None, v))
}

/// A device pointer to `ty` (`bytes` wide) at byte `off` of the bound range
/// of address-mode resource `r`, and whether the access lies inside the
/// range; outside it the pointer is the zero page's (loads read 0; stores
/// and atomics are skipped by their callers).
fn addr_ref<H: EmissionHook>(tr: &mut T<'_, H>, r: usize, off: Word, ty: Word, bytes: u32) -> R<(Word, Word)> {
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    if let Some(v) = tr.rt_vsharp.filter(|v| v.r == r) {
        return rt_ref(tr, v, off, ty, bytes);
    }
    let (base, range) = match tr.addr_vals.get(&r) {
        Some(&v) => v,
        None => {
            let lo = tr.addr_info(r, 0)?;
            let hi = tr.addr_info(r, 1)?;
            let range = tr.addr_info(r, 2)?;
            (u64_of(tr, lo, hi)?, range)
        }
    };
    // A swizzled instruction's offset is virtual (`Swz`): the byte it names is `p0 + dword * mult` of the range, 64-bit so no sum wraps, and it is
    // inside when its whole access is below the range's end and the lane's own checks held. `off` below is then that byte's low 32 bits.
    let mut quiet = None;
    let mut end_ok = None;
    let (o, inr, off) = if let Some(sw) = tr.swz.filter(|x| x.r == r) {
        // (`SwzUni`: the one body of a buffer access; the shift and the step are the lane's own, 2 and the dword step, or 0 and 1 for a lane
        // whose offset is the byte itself, so a plain lane's pointer is the byte `off` as it was.)
        let (vdw, mult64, range64) = match sw.uni {
            Some(un) => {
                if tr.vec_probe {
                    quiet = Some(un.plain);
                }
                (e(tr.b.shift_right_logical(u, None, off, un.vsh))?, un.mult64, un.range64)
            }
            None => {
                let two = tr.u(2);
                let vdw = e(tr.b.shift_right_logical(u, None, off, two))?;
                (vdw, e(tr.b.u_convert(u64t, None, sw.mult))?, e(tr.b.u_convert(u64t, None, range))?)
            }
        };
        let vdw64 = e(tr.b.u_convert(u64t, None, vdw))?;
        let step = e(tr.b.i_mul(u64t, None, vdw64, mult64))?;
        let ph = e(tr.b.i_add(u64t, None, sw.p0, step))?;
        let nb64 = tr.u64c(u64::from(bytes));
        let end = e(tr.b.i_add(u64t, None, ph, nb64))?;
        let fit = e(tr.b.u_less_than_equal(b, None, end, range64))?;
        let inr = e(tr.b.logical_and(b, None, fit, sw.ok))?;
        // OOB_SELECT 3's check at the end of the access (`ADDR_OFFSET_END_CHECKED`, ISA Table 35: `offset + payload` against the stride or
        // NumRecords): a lane that fails it is out of range by the V#'s own rule, so it is no hole (`end_ok` below).
        let inr = match sw.uni {
            Some(un) => {
                let rel = e(tr.b.i_sub(u, None, off, un.end_adj))?;
                let rel64 = e(tr.b.u_convert(u64t, None, rel))?;
                let reach = e(tr.b.i_add(u64t, None, rel64, nb64))?;
                let ok = e(tr.b.u_less_than_equal(b, None, reach, un.end_lim))?;
                end_ok = Some(ok);
                e(tr.b.logical_and(b, None, inr, ok))?
            }
            None => inr,
        };
        let off32 = e(tr.b.u_convert(u, None, ph))?;
        (ph, inr, off32)
    } else {
        // off + bytes <= range without wrapping: range >= bytes, off <= range - bytes.
        let nb = tr.u(bytes);
        let fits = e(tr.b.u_greater_than_equal(b, None, range, nb))?;
        let lim = e(tr.b.i_sub(u, None, range, nb))?;
        let le = e(tr.b.u_less_than_equal(b, None, off, lim))?;
        let inr = e(tr.b.logical_and(b, None, fits, le))?;
        let o = e(tr.b.u_convert(u64t, None, off))?;
        (o, inr, off)
    };
    let a = e(tr.b.i_add(u64t, None, base, o))?;
    let z = match tr.zero_addr {
        Some(z) => z,
        None => {
            let zlo = tr.addr_header(0)?;
            let zhi = tr.addr_header(1)?;
            u64_of(tr, zlo, zhi)?
        }
    };
    let a = e(tr.b.select(u64t, None, inr, a, z))?;
    let pt = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, ty);
    let p = e(tr.b.convert_u_to_ptr(pt, None, a))?;
    // A global pointer with no proven extent is bound as far as the arena holds memory behind it: an access past that is no access the
    // engine can make, so the lane says so in the refusal ring (the zero page above is what it reads, not an answer).
    if tr.ring_push.is_some() && tr.plan.resources.get(r).is_some_and(crate::translate::unproven_global) {
        let act = tr.active()?;
        let out = e(tr.b.logical_not(b, None, inr))?;
        let out = e(tr.b.logical_and(b, None, out, act))?;
        let out = match quiet {
            Some(q) => e(tr.b.logical_and(b, None, out, q))?,
            None => out,
        };
        tr.guarded(out, &mut |tr| ring_hole_res(tr, super::ring::CODE_GLOBAL_OUT_OF_EXTENT, off, r))?;
    }
    // A buffer whose V# does not check the byte offset (`ADDR_RANGE_UNCHECKED`, known when the command runs; RDNA2 ISA 8.1, Table 35,
    // OOB_SELECT 1 and 2): the engine binds the arena run behind its base, where the hardware reads memory past the bytes the V# states, so
    // only a lane past what was bound is no access the engine can make, and it names itself (`CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT`: its
    // byte offset from the base and the resource). A structured access past the V#'s index limit is out of range by the V#'s own check
    // (it reads 0 and writes nothing, as the hardware does): `buf_index_ok`, no hole. The range-kind word is read only by a lane that is
    // out of range: an access inside the bound range costs nothing more. A scalar load (SMEM) takes the same rule: it uses only the V#'s
    // base, stride and record count and ignores the other fields, OOB_SELECT included (ISA 7.2.1, "Reads using Buffer Constant"), and the
    // ISA states no byte bound for it (m_size is a count the load hands to the cache read), so a dword past what was bound is a byte nothing
    // proves: the lane names itself and reads 0.
    if tr.ring_push.is_some() && tr.plan.resources.get(r).is_some_and(|x| x.kind == crate::analysis::ResKind::Buffer) {
        let act = tr.active()?;
        let out = e(tr.b.logical_not(b, None, inr))?;
        let out = e(tr.b.logical_and(b, None, out, act))?;
        let out = match quiet {
            Some(q) => e(tr.b.logical_and(b, None, out, q))?,
            None => out,
        };
        let out = match tr.buf_index_ok {
            Some(ok) => e(tr.b.logical_and(b, None, out, ok))?,
            None => out,
        };
        // (A lane that fails OOB_SELECT 3's end check is out of range by the V#'s own rule, not a byte the engine cannot give.)
        let out = match end_ok {
            Some(ok) => e(tr.b.logical_and(b, None, out, ok))?,
            None => out,
        };
        tr.guarded(out, &mut |tr| {
            let kind = tr.addr_info(r, 4)?;
            let unchecked = tr.u(super::ADDR_RANGE_UNCHECKED);
            let bits = e(tr.b.bitwise_and(tr.t.u32, None, kind, unchecked))?;
            let set = e(tr.b.i_equal(tr.t.bool_, None, bits, unchecked))?;
            tr.guarded(set, &mut |tr| ring_hole_res(tr, super::ring::CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT, off, r))?;
            // An access of a V# the CPU left undecided (TYPE or an unlisted word 3 bit; FORMAT is read by a formatted access only): a lane that
            // runs it is the refusal the V# was kept from until now (`name_undecided`).
            name_undecided(tr, kind, off, r, super::ADDR_NOT_DECIDED_TYPE | super::ADDR_NOT_DECIDED_WORDS)
        })?;
    }
    Ok((p, inr))
}

// Preserve this order even when several bits are set. With no gate each bit appends.
// With a gate the original refusal function decides which calls name a new resource.
const UNDECIDED_FIELDS: [(u32, u32); 3] = [
    (super::ADDR_NOT_DECIDED_TYPE, super::ring::CODE_BUFFER_TYPE_NOT_BUFFER_EXECUTED),
    (super::ADDR_NOT_DECIDED_WORDS, super::ring::CODE_BUFFER_WORDS_UNMAPPED_EXECUTED),
    (super::ADDR_NOT_DECIDED_FORMAT, super::ring::CODE_BUFFER_FORMAT_UNSUPPORTED_EXECUTED),
];

/// A lane that runs an access through a V# whose kind word (`kind`, the address entry's dword 4) says the CPU left it undecided
/// (`ADDR_NOT_DECIDED_TYPE`, `_WORDS` and `_FORMAT` of the `which` mask) names the refusal of that field (`ring::CODE_BUFFER_*_EXECUTED`: `at`
/// the lane's byte offset, `r` the plan's resource). Called only for a lane out of the range the engine bound (an undecided V# binds none), inside
/// the guard of an access the lane runs. Repeated sites share a function, at the cost of one extra call outside the range.
/// The unchecked-extent test remains separate as its index predicate can differ from these fields' predicate.
fn name_undecided<H: EmissionHook>(tr: &mut T<'_, H>, kind: Word, at: Word, r: usize, which: u32) -> R<()> {
    let mut shared = None;
    for (bit, code) in UNDECIDED_FIELDS {
        if which & bit == 0 {
            continue;
        }
        if tr.undecided_fn.is_some() {
            // Each original field consumes its own ring decisions, including during a witnessed translation.
            // Only identical push operands and the same gate function may share a call.
            let target = ring_hole(tr)?;
            if shared.is_some_and(|prior| prior != target) {
                return Err("inconsistent refusal ring operands for a buffer access".into());
            }
            shared = Some(target);
            continue;
        }
        let k = tr.u(bit);
        let x = e(tr.b.bitwise_and(tr.t.u32, None, kind, k))?;
        let set = e(tr.b.i_equal(tr.t.bool_, None, x, k))?;
        tr.guarded(set, &mut |tr| ring_hole_res(tr, code, at, r))?;
    }
    if let (Some(f), Some((_, [seq, queue, ring, gate]))) = (tr.undecided_fn, shared) {
        // A raw access must never name a format refusal, even if the descriptor carries that bit.
        let mask = tr.u(which);
        let fields = e(tr.b.bitwise_and(tr.t.u32, None, kind, mask))?;
        let extra = tr.u(r as u32);
        e(tr.b.function_call(tr.t.void, None, f, [seq, queue, ring, gate, fields, at, extra]))?;
    }
    Ok(())
}

/// The same signature as the gate function, with the selected field bits in place of the refusal code.
/// Keep the original lane predicates outside. Inside, every set bit calls the original gate with its own code.
pub(super) fn undecided_function<H: EmissionHook>(tr: &mut T<'_, H>, target: Word) -> R<Word> {
    let (u, q, void) = (tr.t.u32, tr.t.u64, tr.t.void);
    let ty = tr.b.type_function(void, [u, u, q, q, u, u, u]);
    let f = e(tr.b.begin_function(void, None, spirv::FunctionControl::DONT_INLINE, ty))?;
    let seq = e(tr.b.function_parameter(u))?;
    let queue = e(tr.b.function_parameter(u))?;
    let ring = e(tr.b.function_parameter(q))?;
    let gate = e(tr.b.function_parameter(q))?;
    let fields = e(tr.b.function_parameter(u))?;
    let at = e(tr.b.function_parameter(u))?;
    let extra = e(tr.b.function_parameter(u))?;
    let entry = e(tr.b.begin_block(None))?;
    // Limit the extra loop work on out-of-range accesses to compute programs with many buffer sites.
    const LOOP_MIN_BUFFER_PCS: usize = 32;
    if tr.spec.stage == Stage::Compute && tr.plan.inst_res.values()
        .filter(|&&(r, _)| tr.plan.resources.get(r).is_some_and(|res| res.kind == crate::analysis::ResKind::Buffer))
        .nth(LOOP_MIN_BUFFER_PCS - 1).is_some()
    {
        // The known entry label needs neither of counted_loop's predecessor lookups or witness decisions.
        // All lanes take all three iterations in order. Only a set bit enters the gate, as below.
        const _: () = {
            assert!(UNDECIDED_FIELDS[1].0 == UNDECIDED_FIELDS[0].0 << 1 && UNDECIDED_FIELDS[2].0 == UNDECIDED_FIELDS[0].0 << 2);
            assert!(UNDECIDED_FIELDS[1].1 == UNDECIDED_FIELDS[0].1 + 1 && UNDECIDED_FIELDS[2].1 == UNDECIDED_FIELDS[0].1 + 2);
        };
        let (head, body, cont, merge) = (tr.b.id(), tr.b.id(), tr.b.id(), tr.b.id());
        let (i, next) = (tr.b.id(), tr.b.id());
        let (zero, one, count) = (tr.u(0), tr.u(1), tr.u(UNDECIDED_FIELDS.len() as u32));
        ok(tr.b.branch(head))?;
        e(tr.b.begin_block(Some(head)))?;
        e(tr.b.phi(u, Some(i), [(zero, entry), (next, cont)]))?;
        let more = e(tr.b.u_less_than(tr.t.bool_, None, i, count))?;
        ok(tr.b.loop_merge(merge, cont, spirv::LoopControl::DONT_UNROLL, []))?;
        ok(tr.b.branch_conditional(more, body, merge, []))?;
        e(tr.b.begin_block(Some(body)))?;
        let first = tr.u(UNDECIDED_FIELDS[0].0);
        let k = e(tr.b.shift_left_logical(u, None, first, i))?;
        let x = e(tr.b.bitwise_and(u, None, fields, k))?;
        let set = e(tr.b.i_equal(tr.t.bool_, None, x, k))?;
        tr.guarded(set, &mut |tr| {
            let base = tr.u(UNDECIDED_FIELDS[0].1);
            let code = e(tr.b.i_add(u, None, base, i))?;
            e(tr.b.function_call(void, None, target, [seq, queue, ring, gate, code, at, extra]))?;
            Ok(())
        })?;
        ok(tr.b.branch(cont))?;
        e(tr.b.begin_block(Some(cont)))?;
        e(tr.b.i_add(u, Some(next), i, one))?;
        ok(tr.b.branch(head))?;
        e(tr.b.begin_block(Some(merge)))?;
    } else {
        for (bit, code) in UNDECIDED_FIELDS {
            let k = tr.u(bit);
            let x = e(tr.b.bitwise_and(u, None, fields, k))?;
            let set = e(tr.b.i_equal(tr.t.bool_, None, x, k))?;
            tr.guarded(set, &mut |tr| {
                let code = tr.u(code);
                e(tr.b.function_call(void, None, target, [seq, queue, ring, gate, code, at, extra]))?;
                Ok(())
            })?;
        }
    }
    ok(tr.b.ret())?;
    ok(tr.b.end_function())?;
    Ok(f)
}

#[test]
fn busy_compute_buffer_refusal_loop_preserves_gate_calls_and_decisions() {
    use super::{tests::cs_spec, translate_for_stage, SgFrame};
    use spirv::Op;
    for n in [31, 32] {
        // Reuse the raw buffer instruction from shared_buffer_refusals_preserve_each_field_and_ring_decision.
        let mut words = vec![0xBE87_03FF, 0x1000_5004, 0xBE86_0390, 0xBE84_0380, 0xBE85_0380];
        for _ in 0..n {
            words.extend([(0x38 << 26) | (12 << 18) | (1 << 12), 1 | 1 << 16 | 0x80 << 24]);
        }
        words.extend([0xBF8C_0F70, 0xBF81_0000]);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        assert!(plan.errors.is_empty());
        assert_eq!(plan.inst_res.len(), n);
        let mut spec = cs_spec([64, 1, 1]);
        spec.bindless = true;
        spec.addresses = true;
        spec.resources = vec![ResSpec::Buffer { format: 0, dst_sel: 0xFAC }];
        let out = translate_for_stage(&code, &plan, &spec, SgFrame::Exact32, 32, false).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        let mut checks = Vec::new();
        let observed = diagnostics::translate_memory_observed(
            &code, &plan, &spec, SgFrame::Exact32, 32, false, &mut crate::seal::WitnessBatch::default(),
            |name, _| {
                if matches!(name, "translate.memory.ring_values" | "translate.memory.ring_function") {
                    checks.push(name);
                }
                None
            },
        ).unwrap();
        assert_eq!(out.spirv, observed.spirv);
        let module = rspirv::dr::load_words(&out.spirv).unwrap();
        let [.., gate, helper, main] = module.functions.as_slice() else { panic!("missing buffer helper") };
        let sites = |id| main.blocks.iter().flat_map(|b| &b.instructions)
            .filter(|x| x.class.opcode == Op::FunctionCall && x.operands[0] == Operand::IdRef(id)).count();
        let direct = sites(gate.def.as_ref().unwrap().result_id.unwrap());
        let grouped = sites(helper.def.as_ref().unwrap().result_id.unwrap());
        assert!(grouped >= n);
        assert_eq!(direct, grouped);
        assert_eq!(checks, ["translate.memory.ring_values", "translate.memory.ring_function"].repeat(direct + 2 * grouped));
        let ops = |op| helper.blocks.iter().flat_map(|b| &b.instructions).filter(move |x| x.class.opcode == op).collect::<Vec<_>>();
        let calls = ops(Op::FunctionCall);
        let loops = ops(Op::LoopMerge);
        assert_eq!(calls.len(), if n == 31 { 3 } else { 1 });
        for call in &calls {
            assert_eq!(call.operands[0].unwrap_id_ref(), gate.def.as_ref().unwrap().result_id.unwrap());
            for j in [0, 1, 2, 3, 5, 6] {
                assert_eq!(call.operands[j + 1].unwrap_id_ref(), helper.parameters[j].result_id.unwrap());
            }
        }
        if n == 31 {
            assert!(loops.is_empty());
            continue;
        }
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].operands[2], Operand::LoopControl(spirv::LoopControl::DONT_UNROLL));
        let literal = |id| module.types_global_values.iter().find(|x| x.result_id == Some(id)).unwrap().operands[0].unwrap_literal_bit32();
        let phi = ops(Op::Phi)[0];
        let i = phi.result_id.unwrap();
        let limit = ops(Op::ULessThan)[0];
        let shift = ops(Op::ShiftLeftLogical)[0];
        assert_eq!(literal(phi.operands[0].unwrap_id_ref()), 0);
        assert_eq!(limit.operands[0], Operand::IdRef(i));
        assert_eq!(literal(limit.operands[1].unwrap_id_ref()), 3);
        assert_eq!(literal(shift.operands[0].unwrap_id_ref()), 128);
        assert_eq!(shift.operands[1], Operand::IdRef(i));
        let and = ops(Op::BitwiseAnd)[0];
        let eq = ops(Op::IEqual)[0];
        assert_eq!(and.operands[0].unwrap_id_ref(), helper.parameters[4].result_id.unwrap());
        assert_eq!(and.operands[1].unwrap_id_ref(), shift.result_id.unwrap());
        assert_eq!(eq.operands[0].unwrap_id_ref(), and.result_id.unwrap());
        assert_eq!(eq.operands[1], and.operands[1]);
        assert_eq!(ops(Op::BranchConditional)[1].operands[0].unwrap_id_ref(), eq.result_id.unwrap());
        let adds = ops(Op::IAdd);
        assert_eq!(adds.len(), 2);
        assert_eq!(calls[0].operands[5], Operand::IdRef(adds[0].result_id.unwrap()));
        assert_eq!(literal(adds[0].operands[0].unwrap_id_ref()), 30);
        assert_eq!(adds[0].operands[1], Operand::IdRef(i));
        assert_eq!(phi.operands[2], Operand::IdRef(adds[1].result_id.unwrap()));
        assert_eq!(adds[1].operands[0], Operand::IdRef(i));
        assert_eq!(literal(adds[1].operands[1].unwrap_id_ref()), 1);
    }
}

/// `name_undecided` for a formatted access (the texel view and the raw texel route): a lane the access runs (`act`) that is outside the range the
/// engine bound (`inr` false: an undecided V# binds the null slot or no records, so every lane is) reads the V#'s kind word and names the refusal.
/// A formatted access reads the V#'s FORMAT unless it has its own (`ADDR_NOT_DECIDED_FORMAT`). Nothing without the refusal ring or the address block.
fn name_undecided_lane<H: EmissionHook>(tr: &mut T<'_, H>, inr: Word, bytes: Word, r: usize) -> R<()> {
    if tr.ring_push.is_none() || !tr.spec.addresses || tr.plan.resources.get(r).is_none_or(|x| x.kind != crate::analysis::ResKind::Buffer) {
        return Ok(());
    }
    let b = tr.t.bool_;
    let act = tr.active()?;
    let out = e(tr.b.logical_not(b, None, inr))?;
    let out = e(tr.b.logical_and(b, None, out, act))?;
    tr.guarded(out, &mut |tr| {
        let kind = tr.addr_info(r, 4)?;
        name_undecided(tr, kind, bytes, r, super::ADDR_NOT_DECIDED_TYPE | super::ADDR_NOT_DECIDED_WORDS | super::ADDR_NOT_DECIDED_FORMAT)
    })
}

/// The zero page's device address (loaded once in the entry block).
fn zero_page<H: EmissionHook>(tr: &mut T<'_, H>) -> R<Word> {
    match tr.zero_addr {
        Some(z) => Ok(z),
        None => {
            let zlo = tr.addr_header(0)?;
            let zhi = tr.addr_header(1)?;
            u64_of(tr, zlo, zhi)
        }
    }
}

/// GPU-resolved chains: the device address of guest address `a` (u64)
/// through the guest page table, and whether the table maps it (else the
/// address is meaningless: callers use the zero page). `linear`: the
/// GPU-resolved buffer it is read for; with `Spec::pt_linear` every such
/// read goes to one buffer at guest offsets instead (front end 2's mirror),
/// inside the span only: a buffer's through the device address in its
/// address entry, a scalar load's (`linear` None) through the address
/// block header's dwords 2-3, which then hold the mirror's device address
/// in place of the page table's (since 2026-11-18: before, loads read
/// through the page table of host import windows, across PCIe).
fn pt_translate<H: EmissionHook>(tr: &mut T<'_, H>, a: Word, linear: Option<usize>) -> R<(Word, Word)> {
    let (u64t, b) = (tr.t.u64, tr.t.bool_);
    let pt = match tr.pt_addr {
        Some(p) => p,
        None => {
            let lo = tr.addr_header(2)?;
            let hi = tr.addr_header(3)?;
            u64_of(tr, lo, hi)?
        }
    };
    let lo_c = tr.u64c(super::PT_BASE);
    let hi_c = tr.u64c(super::PT_END);
    let ge = e(tr.b.u_greater_than_equal(b, None, a, lo_c))?;
    let lt = e(tr.b.u_less_than(b, None, a, hi_c))?;
    let inside = e(tr.b.logical_and(b, None, ge, lt))?;
    let rel = e(tr.b.i_sub(u64t, None, a, lo_c))?;
    let z64 = tr.u64c(0);
    let rel = e(tr.b.select(u64t, None, inside, rel, z64))?;
    if tr.spec.pt_linear {
        let base = match linear {
            Some(r) => {
                let lo = tr.addr_info(r, 0)?;
                let hi = tr.addr_info(r, 1)?;
                u64_of(tr, lo, hi)?
            }
            None => pt,
        };
        let dev = e(tr.b.i_add(u64t, None, base, rel))?;
        return Ok((dev, inside));
    }
    let sh = tr.u64c(super::PT_PAGE_SHIFT as u64);
    let page = e(tr.b.shift_right_logical(u64t, None, rel, sh))?;
    let three = tr.u64c(3);
    let eoff = e(tr.b.shift_left_logical(u64t, None, page, three))?;
    let ea = e(tr.b.i_add(u64t, None, pt, eoff))?;
    let pty = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u64t);
    let ep = e(tr.b.convert_u_to_ptr(pty, None, ea))?;
    let (ma, ops) = aligned(8);
    let entry = e(tr.b.load(u64t, None, ep, ma, ops))?;
    let mapped = e(tr.b.i_not_equal(b, None, entry, z64))?;
    let ok_ = e(tr.b.logical_and(b, None, inside, mapped))?;
    let m = tr.u64c((1u64 << super::PT_PAGE_SHIFT) - 1);
    let low = e(tr.b.bitwise_and(u64t, None, a, m))?;
    let dev = e(tr.b.i_add(u64t, None, entry, low))?;
    Ok((dev, ok_))
}

/// `addr_ref` for a GPU-resolved resource (`Spec::gpu_res`): byte `off` of
/// the V#'s range at guest address base + off, through the page table.
fn rt_ref<H: EmissionHook>(tr: &mut T<'_, H>, v: super::RtVsharp, off: Word, ty: Word, bytes: u32) -> R<(Word, Word)> {
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let nb = tr.u(bytes);
    let fits = e(tr.b.u_greater_than_equal(b, None, v.range, nb))?;
    let lim = e(tr.b.i_sub(u, None, v.range, nb))?;
    let le = e(tr.b.u_less_than_equal(b, None, off, lim))?;
    let inr = e(tr.b.logical_and(b, None, fits, le))?;
    let o = e(tr.b.u_convert(u64t, None, off))?;
    let ga = e(tr.b.i_add(u64t, None, v.base, o))?;
    let (dev, mapped) = pt_translate(tr, ga, Some(v.r))?;
    let inr = e(tr.b.logical_and(b, None, inr, mapped))?;
    let z = zero_page(tr)?;
    let a = e(tr.b.select(u64t, None, inr, dev, z))?;
    let pt = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, ty);
    let p = e(tr.b.convert_u_to_ptr(pt, None, a))?;
    Ok((p, inr))
}

/// A GPU-resolved resource's V# from the four SGPRs at `sr` (`Spec::gpu_res`).
fn rt_vsharp<H: EmissionHook>(tr: &mut T<'_, H>, r: usize, sr: u32) -> R<super::RtVsharp> {
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let w0 = tr.sreg(sr)?;
    let w1 = tr.sreg(sr + 1)?;
    let w2 = tr.sreg(sr + 2)?;
    let w3 = tr.sreg(sr + 3)?;
    let m16 = tr.u(0xFFFF);
    let hi = e(tr.b.bitwise_and(u, None, w1, m16))?;
    // Aligned down to 16 bytes (vector accesses check their alignment
    // against the offset, as for the CPU path's placements).
    let k15 = tr.u(15);
    let bias = e(tr.b.bitwise_and(u, None, w0, k15))?;
    let nk15 = tr.u(!15);
    let lo_al = e(tr.b.bitwise_and(u, None, w0, nk15))?;
    let base = u64_of(tr, lo_al, hi)?;
    let sixteen = tr.u(16);
    let st = e(tr.b.shift_right_logical(u, None, w1, sixteen))?;
    let m14 = tr.u(0x3FFF);
    let stride = e(tr.b.bitwise_and(u, None, st, m14))?;
    // OOB_SELECT (word 3 bits 28-29), RDNA2 ISA 8.1.5 table 35: 0 and 1 check the index against NumRecords (0 also the offset
    // against the stride); 2 checks only NumRecords == 0; 3 (raw) checks the byte offset against NumRecords, unless the
    // surface is swizzled (word 1 bit 31, SWIZZLE_ENABLE) and strided, which checks the index against NumRecords and the
    // offset against the stride. NumRecords is bytes when the stride is 0 or the surface is not swizzled (table 33) and
    // records otherwise; an index-checked buffer counts records (Mesa: GFX10 structured buffers hold NUM_RECORDS in units of
    // STRIDE).
    let k28 = tr.u(28);
    let os = e(tr.b.shift_right_logical(u, None, w3, k28))?;
    let three = tr.u(3);
    let os = e(tr.b.bitwise_and(u, None, os, three))?;
    let two = tr.u(2);
    let one = tr.u(1);
    let k31 = tr.u(31);
    let sw = e(tr.b.shift_right_logical(u, None, w1, k31))?;
    let swizzled = e(tr.b.i_equal(b, None, sw, one))?;
    let unchecked = e(tr.b.i_equal(b, None, os, two))?;
    let z = tr.u(0);
    let strided = e(tr.b.i_not_equal(b, None, stride, z))?;
    let idx_mode = e(tr.b.u_less_than_equal(b, None, os, one))?;
    let raw_mode = e(tr.b.i_equal(b, None, os, three))?;
    let raw_swizzled = e(tr.b.logical_and(b, None, raw_mode, swizzled))?;
    let idx_mode = e(tr.b.logical_or(b, None, idx_mode, raw_swizzled))?;
    let idx_checked = e(tr.b.logical_and(b, None, idx_mode, strided))?;
    let all = tr.u(u32::MAX);
    let limit = e(tr.b.select(u, None, idx_checked, w2, all))?;
    let bytes = e(tr.b.i_mul(u, None, w2, stride))?;
    let extent = e(tr.b.select(u, None, idx_checked, bytes, w2))?;
    let extent = e(tr.b.i_add(u, None, extent, bias))?;
    // OOB_SELECT 2 is out of bounds only for NumRecords == 0.
    let none = e(tr.b.i_equal(b, None, w2, z))?;
    let free = e(tr.b.select(u, None, none, z, all))?;
    let range = e(tr.b.select(u, None, unchecked, free, extent))?;
    Ok(super::RtVsharp { r, base, bias, stride, limit, range })
}

/// GPU-resolved chains: counts a read through a page the table does not
/// map when `miss` holds (the table's feedback words: count, the guest
/// address). Call at an instruction's top level (it opens a block).
/// Nothing under `Spec::pt_linear`: the header's address is the mirror's
/// there, and the u64 at its feedback offset is guest data (a command
/// chunk's first words, used as an atomic's address, lost the device on
/// 2026-11-18); reads outside the span read zeros, uncounted.
fn report_miss<H: EmissionHook>(tr: &mut T<'_, H>, miss: Word, guest: Word) -> R<()> {
    if tr.spec.pt_linear {
        return Ok(());
    }
    let (u, u64t) = (tr.t.u32, tr.t.u64);
    let pt = match tr.pt_addr {
        Some(p) => p,
        None => {
            let lo = tr.addr_header(2)?;
            let hi = tr.addr_header(3)?;
            u64_of(tr, lo, hi)?
        }
    };
    tr.guarded(miss, &mut |tr| {
        let off = tr.u64c(super::PT_FEEDBACK);
        let fa = e(tr.b.i_add(u64t, None, pt, off))?;
        let p64 = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u64t);
        let fp = e(tr.b.convert_u_to_ptr(p64, None, fa))?;
        let (ma, ops) = aligned(8);
        let fb = e(tr.b.load(u64t, None, fp, ma, ops))?;
        let p32 = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u);
        let cp = e(tr.b.convert_u_to_ptr(p32, None, fb))?;
        let scope = tr.u(spirv::Scope::Device as u32);
        let sem = tr.u(0);
        let one = tr.u(1);
        e(tr.b.atomic_i_add(u, None, cp, scope, sem, one))?;
        let eight = tr.u64c(8);
        let la = e(tr.b.i_add(u64t, None, fb, eight))?;
        let lp = e(tr.b.convert_u_to_ptr(p64, None, la))?;
        let (ma, ops) = aligned(8);
        ok(tr.b.store(lp, guest, ma, ops))
    })
}

/// A GPU-resolved resource's first byte through the page table: a read of
/// its range would miss when the table does not map the page (counted).
fn check_rt_base<H: EmissionHook>(tr: &mut T<'_, H>, v: super::RtVsharp) -> R<()> {
    // (Read from the mirror: no table entry to miss, `Spec::pt_linear`.)
    if tr.spec.pt_linear {
        return Ok(());
    }
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let (_, mapped) = pt_translate(tr, v.base, None)?;
    let z = tr.u(0);
    let some = e(tr.b.u_greater_than(b, None, v.range, z))?;
    let not_mapped = e(tr.b.logical_not(b, None, mapped))?;
    let miss = e(tr.b.logical_and(b, None, some, not_mapped))?;
    let _ = u;
    report_miss(tr, miss, v.base)
}

/// Whether resource `r` is GPU-resolved (`Spec::gpu_res`).
fn gpu_resolved<H: EmissionHook>(tr: &T<'_, H>, r: usize) -> bool {
    r < 64 && tr.spec.gpu_res & (1u64 << r) != 0
}

/// A GPU-resolved s_load (`Spec::gpu_loads`): `n` dwords from the address
/// its base SGPRs hold (plus its offsets) through the guest page table;
/// dwords on pages the table does not map read 0. A load spans at most two
/// pages.
fn gpu_smem<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, d: u32, n: u32) -> R<()> {
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let sb = ins.smem_sbase() as u32;
    let lo = tr.sreg(sb)?;
    let hi = tr.sreg(sb + 1)?;
    let m16 = tr.u(0xFFFF);
    let hi = e(tr.b.bitwise_and(u, None, hi, m16))?;
    let base = u64_of(tr, lo, hi)?;
    let off = tr.u64c(ins.smem_offset() as i64 as u64);
    let mut a = e(tr.b.i_add(u64t, None, base, off))?;
    if ins.smem_soffset() != crate::OP_NULL {
        let so = tr.operand(ins, ins.smem_soffset())?;
        let so = e(tr.b.u_convert(u64t, None, so))?;
        a = e(tr.b.i_add(u64t, None, a, so))?;
    }
    let am = tr.u64c(!3u64);
    let a = e(tr.b.bitwise_and(u64t, None, a, am))?;
    let (dev0, ok0) = pt_translate(tr, a, None)?;
    let (dev1, ok1) = if n > 1 {
        let last = tr.u64c(4 * (n as u64 - 1));
        let al = e(tr.b.i_add(u64t, None, a, last))?;
        pt_translate(tr, al, None)?
    } else {
        (dev0, ok0)
    };
    let both = e(tr.b.logical_and(b, None, ok0, ok1))?;
    let miss = e(tr.b.logical_not(b, None, both))?;
    report_miss(tr, miss, a)?;
    let pm = tr.u64c((1u64 << super::PT_PAGE_SHIFT) - 1);
    let low = e(tr.b.bitwise_and(u64t, None, a, pm))?;
    let low = e(tr.b.u_convert(u, None, low))?;
    let z = zero_page(tr)?;
    let zero = tr.u(0);
    for j in 0..n {
        // Dword j: on the first page unless low + 4j reaches the next.
        let (dev, ok_) = if n > 1 {
            let k = tr.u(4 * j);
            let at = e(tr.b.i_add(u, None, low, k))?;
            let page = tr.u(1 << super::PT_PAGE_SHIFT);
            let first = e(tr.b.u_less_than(b, None, at, page))?;
            let o0 = tr.u64c(4 * j as u64);
            let d0 = e(tr.b.i_add(u64t, None, dev0, o0))?;
            let o1 = tr.u64c(4 * (n - 1 - j) as u64);
            let d1 = e(tr.b.i_sub(u64t, None, dev1, o1))?;
            let dev = e(tr.b.select(u64t, None, first, d0, d1))?;
            let ok_ = e(tr.b.select(b, None, first, ok0, ok1))?;
            (dev, ok_)
        } else {
            (dev0, ok0)
        };
        let dev = e(tr.b.select(u64t, None, ok_, dev, z))?;
        let pty = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u);
        let p = e(tr.b.convert_u_to_ptr(pty, None, dev))?;
        let (ma, ops) = aligned(4);
        let v = e(tr.b.load(u, None, p, ma, ops))?;
        let v = e(tr.b.select(u, None, ok_, v, zero))?;
        tr.set_sreg(d + j, v)?;
    }
    Ok(())
}

/// Loads the address-mode resources' addresses and ranges and the zero
/// page's address (`T::addr_vals`); call in the entry block, after the SGPR
/// data's base is known.
pub fn preload_addresses<H: EmissionHook>(tr: &mut T<'_, H>) -> R<()> {
    let mut rs: Vec<usize> = tr.buffer_res.values().copied().collect();
    rs.sort_unstable();
    for r in rs {
        let lo = tr.addr_info(r, 0)?;
        let hi = tr.addr_info(r, 1)?;
        let range = tr.addr_info(r, 2)?;
        let base = u64_of(tr, lo, hi)?;
        tr.addr_vals.insert(r, (base, range));
        let kind = tr.addr_info(r, 4)?;
        tr.addr_kinds.insert(r, kind);
    }
    let zlo = tr.addr_header(0)?;
    let zhi = tr.addr_header(1)?;
    tr.zero_addr = Some(u64_of(tr, zlo, zhi)?);
    if tr.spec.gpu_loads != 0 || tr.spec.gpu_res != 0 {
        let lo = tr.addr_header(2)?;
        let hi = tr.addr_header(3)?;
        tr.pt_addr = Some(u64_of(tr, lo, hi)?);
    }
    Ok(())
}

/// A pointer to dword `idx` of buffer `var`, and for an address-mode
/// resource whether the dword lies inside its range (writes must check).
fn dword_ref<H: EmissionHook>(tr: &mut T<'_, H>, var: Word, idx: Word) -> R<(Word, Option<Word>)> {
    if let Some(r) = addressed(tr, var) {
        let two = tr.u(2);
        let off = e(tr.b.shift_left_logical(tr.t.u32, None, idx, two))?;
        let u = tr.t.u32;
        let (p, inr) = addr_ref(tr, r, off, u, 4)?;
        return Ok((p, Some(inr)));
    }
    Ok((dword_ptr(tr, var, idx)?, None))
}

/// The Aligned memory operand of a device-pointer access of `n` bytes.
fn aligned(n: u32) -> (Option<spirv::MemoryAccess>, [Operand; 1]) {
    (Some(spirv::MemoryAccess::ALIGNED), [Operand::LiteralBit32(n)])
}

fn load_dword<H: EmissionHook>(tr: &mut T<'_, H>, var: Word, idx: Word) -> R<Word> {
    let (p, inr) = dword_ref(tr, var, idx)?;
    if inr.is_some() {
        let (ma, ops) = aligned(4);
        return e(tr.b.load(tr.t.u32, None, p, ma, ops));
    }
    e(tr.b.load(tr.t.u32, None, p, None, []))
}

fn store_dword<H: EmissionHook>(tr: &mut T<'_, H>, var: Word, idx: Word, v: Word) -> R<()> {
    let (p, inr) = dword_ref(tr, var, idx)?;
    match inr {
        Some(c) => tr.guarded(c, &mut |tr| {
            let (ma, ops) = aligned(4);
            ok(tr.b.store(p, v, ma, ops))
        }),
        None => ok(tr.b.store(p, v, None, [])),
    }
}

/// How an aligned 8/16-byte access of a buffer is made: through a vector
/// view of its binding, or (address mode) a device pointer and its range
/// check.
#[derive(Clone, Copy)]
enum VecAccess {
    View(Word),
    Addr(Word, Word),
}

fn vec_access<H: EmissionHook>(tr: &mut T<'_, H>, var: Word, addr: Word, n: u32) -> R<Option<VecAccess>> {
    if n != 2 && n != 4 {
        return Ok(None);
    }
    if let Some(r) = addressed(tr, var) {
        let vt = if n == 2 { tr.t.v2u } else { tr.t.v4u };
        // (The dwords of a swizzled instruction, or of one that adds the thread id, are not adjacent: only a plain lane makes the vector
        // access, and a lane that does not names no hole for its pointer.)
        let plain = tr.swz.filter(|x| x.r == r).and_then(|x| x.uni).map(|un| un.plain);
        tr.vec_probe = plain.is_some();
        let got = addr_ref(tr, r, addr, vt, 4 * n);
        tr.vec_probe = false;
        let (p, inr) = got?;
        let inr = match plain {
            Some(pl) => e(tr.b.logical_and(tr.t.bool_, None, inr, pl))?,
            None => inr,
        };
        return Ok(Some(VecAccess::Addr(p, inr)));
    }
    Ok(tr.vec_view(var, n).map(VecAccess::View))
}

/// Loads `n` dwords at byte address `addr`: one 8/16-byte access when the
/// address is aligned to it (n = 2 or 4), else dword by dword (`bytes`:
/// unaligned-safe byte loads instead of dword-truncated addresses).
fn load_dwords<H: EmissionHook>(tr: &mut T<'_, H>, var: Word, addr: Word, n: u32, bytes: bool) -> R<Vec<Word>> {
    let u = tr.t.u32;
    let scalar = |tr: &mut T<'_, H>| -> R<Vec<Word>> {
        let mut v = Vec::new();
        if bytes {
            for k in 0..n {
                let o = tr.u(4 * k);
                let a = e(tr.b.i_add(u, None, addr, o))?;
                v.push(load_bytes(tr, var, a, 4)?);
            }
        } else {
            let two = tr.u(2);
            let idx = e(tr.b.shift_right_logical(u, None, addr, two))?;
            for k in 0..n {
                let kk = tr.u(k);
                let i = e(tr.b.i_add(u, None, idx, kk))?;
                v.push(load_dword(tr, var, i)?);
            }
        }
        Ok(v)
    };
    let Some(how) = vec_access(tr, var, addr, n)? else { return scalar(tr) };
    let mask = tr.u(4 * n - 1);
    let low = e(tr.b.bitwise_and(u, None, addr, mask))?;
    let z = tr.u(0);
    let mut aligned_ = e(tr.b.i_equal(tr.t.bool_, None, low, z))?;
    if let VecAccess::Addr(_, inr) = how {
        aligned_ = e(tr.b.logical_and(tr.t.bool_, None, aligned_, inr))?;
    }
    let (merge, then_b, else_b) = (tr.b.id(), tr.b.id(), tr.b.id());
    ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(aligned_, then_b, else_b, []))?;
    e(tr.b.begin_block(Some(then_b)))?;
    let vt = if n == 2 { tr.t.v2u } else { tr.t.v4u };
    let vv = match how {
        VecAccess::View(view) => {
            let sh = tr.u(if n == 2 { 3 } else { 4 });
            let idx = e(tr.b.shift_right_logical(u, None, addr, sh))?;
            let pt = tr.b.type_pointer(None, StorageClass::StorageBuffer, vt);
            let p = e(tr.b.access_chain(pt, None, view, [z, idx]))?;
            e(tr.b.load(vt, None, p, None, []))?
        }
        VecAccess::Addr(p, _) => {
            let (ma, ops) = aligned(4 * n);
            e(tr.b.load(vt, None, p, ma, ops))?
        }
    };
    let mut va = Vec::new();
    for k in 0..n {
        va.push(e(tr.b.composite_extract(u, None, vv, [k]))?);
    }
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(else_b)))?;
    let vs = scalar(tr)?;
    // (The scalar path may open blocks: it ends in the block being emitted
    // now, which the phi names; an invalid phi crashed the driver's
    // compiler, 2026-11-10.)
    let else_end = tr.current_label()?;
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(merge)))?;
    let mut out = Vec::new();
    for k in 0..n as usize {
        out.push(e(tr.b.phi(u, None, [(va[k], then_b), (vs[k], else_end)]))?);
    }
    Ok(out)
}

/// Stores dwords at byte address `addr` (one 8/16-byte store when aligned).
fn store_dwords<H: EmissionHook>(tr: &mut T<'_, H>, var: Word, addr: Word, vals: &[Word]) -> R<()> {
    let u = tr.t.u32;
    let n = vals.len() as u32;
    let scalar = |tr: &mut T<'_, H>| -> R<()> {
        let two = tr.u(2);
        let idx = e(tr.b.shift_right_logical(u, None, addr, two))?;
        for (k, v) in vals.iter().enumerate() {
            let kk = tr.u(k as u32);
            let i = e(tr.b.i_add(u, None, idx, kk))?;
            store_dword(tr, var, i, *v)?;
        }
        Ok(())
    };
    let Some(how) = vec_access(tr, var, addr, n)? else { return scalar(tr) };
    let mask = tr.u(4 * n - 1);
    let low = e(tr.b.bitwise_and(u, None, addr, mask))?;
    let z = tr.u(0);
    let mut aligned_ = e(tr.b.i_equal(tr.t.bool_, None, low, z))?;
    if let VecAccess::Addr(_, inr) = how {
        aligned_ = e(tr.b.logical_and(tr.t.bool_, None, aligned_, inr))?;
    }
    let (merge, then_b, else_b) = (tr.b.id(), tr.b.id(), tr.b.id());
    ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(aligned_, then_b, else_b, []))?;
    e(tr.b.begin_block(Some(then_b)))?;
    let vt = if n == 2 { tr.t.v2u } else { tr.t.v4u };
    let vv = e(tr.b.composite_construct(vt, None, vals.to_vec()))?;
    match how {
        VecAccess::View(view) => {
            let sh = tr.u(if n == 2 { 3 } else { 4 });
            let idx = e(tr.b.shift_right_logical(u, None, addr, sh))?;
            let pt = tr.b.type_pointer(None, StorageClass::StorageBuffer, vt);
            let p = e(tr.b.access_chain(pt, None, view, [z, idx]))?;
            ok(tr.b.store(p, vv, None, []))?;
        }
        VecAccess::Addr(p, _) => {
            let (ma, ops) = aligned(4 * n);
            ok(tr.b.store(p, vv, ma, ops))?;
        }
    }
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(else_b)))?;
    scalar(tr)?;
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(merge)))?;
    Ok(())
}

/// Loads `nbytes` (1..=4) little-endian bytes at an arbitrary byte address.
fn load_bytes<H: EmissionHook>(tr: &mut T<'_, H>, var: Word, addr: Word, nbytes: u32) -> R<Word> {
    let u = tr.t.u32;
    let two = tr.u(2);
    let idx = e(tr.b.shift_right_logical(u, None, addr, two))?;
    let lo = load_dword(tr, var, idx)?;
    let one = tr.u(1);
    let idx1 = e(tr.b.i_add(u, None, idx, one))?;
    let hi = load_dword(tr, var, idx1)?;
    let wide = {
        let v = e(tr.b.composite_construct(tr.t.v2u, None, [lo, hi]))?;
        e(tr.b.bitcast(tr.t.u64, None, v))?
    };
    let k3 = tr.u(3);
    let sub = e(tr.b.bitwise_and(u, None, addr, k3))?;
    let sh = e(tr.b.shift_left_logical(u, None, sub, k3))?;
    let shifted = e(tr.b.shift_right_logical(tr.t.u64, None, wide, sh))?;
    let r = e(tr.b.u_convert(u, None, shifted))?;
    if nbytes >= 4 {
        return Ok(r);
    }
    let m = tr.u((1u32 << (nbytes * 8)) - 1);
    e(tr.b.bitwise_and(u, None, r, m))
}

/// Stores the low `nbytes` (1 or 2) bytes of `v` at a byte address
/// (atomic read-modify-write of the containing dword).
fn store_bytes<H: EmissionHook>(tr: &mut T<'_, H>, var: Word, addr: Word, v: Word, nbytes: u32) -> R<()> {
    let u = tr.t.u32;
    let two = tr.u(2);
    let idx = e(tr.b.shift_right_logical(u, None, addr, two))?;
    let k3 = tr.u(3);
    let sub = e(tr.b.bitwise_and(u, None, addr, k3))?;
    let sh = e(tr.b.shift_left_logical(u, None, sub, k3))?;
    let m = tr.u((1u32 << (nbytes * 8)) - 1);
    let mask = e(tr.b.shift_left_logical(u, None, m, sh))?;
    let vm = e(tr.b.bitwise_and(u, None, v, m))?;
    let vs = e(tr.b.shift_left_logical(u, None, vm, sh))?;
    store_masked(tr, var, idx, vs, mask)
}

/// Replaces the bits of `mask` of dword `idx` of `var` with those of `vs` (`vs` has no bit outside `mask`) without touching any other
/// bit of the dword: an atomic AND that clears the bits of `mask` and an atomic OR that sets those of `vs`, each atomic at device scope
/// (a plain read-modify-write of the dword is not atomic across invocations and would tear the bytes a neighbouring invocation
/// writes). Another invocation's bits are never changed; the bits of `mask` are in between cleared, which only an invocation writing
/// those same bits could see.
fn store_masked<H: EmissionHook>(tr: &mut T<'_, H>, var: Word, idx: Word, vs: Word, mask: Word) -> R<()> {
    let u = tr.t.u32;
    let (p, inr) = dword_ref(tr, var, idx)?;
    let scope = tr.u(spirv::Scope::Device as u32);
    let sem = tr.u(0);
    let nm = e(tr.b.not(u, None, mask))?;
    let mut rmw = |tr: &mut T<'_, H>| -> R<()> {
        e(tr.b.atomic_and(u, None, p, scope, sem, nm))?;
        e(tr.b.atomic_or(u, None, p, scope, sem, vs))?;
        Ok(())
    };
    match inr {
        Some(c) => tr.guarded(c, &mut rmw),
        None => rmw(tr),
    }
}

// ---------------------------------------------------------------------------
// Scalar memory

fn smem_dwords(name: &str) -> u32 {
    for (suf, n) in [("x16", 16), ("x8", 8), ("x4", 4), ("x2", 2)] {
        if name.ends_with(suf) {
            return n;
        }
    }
    1
}

pub fn smem<const TABLE_PROBE: bool, H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst) -> R<()> {
    let name = ins.name().unwrap_or("");
    let u = tr.t.u32;
    let d = ins.sdst() as u32;
    // Dynamic-offset s_load from a known base: read through its binding
    // (same path as s_buffer_load).
    let dynamic_load = name.starts_with("s_load_dword") && !tr.plan.inst_load.contains_key(&ins.pc) && tr.plan.inst_res.contains_key(&ins.pc);
    if name.starts_with("s_load_dword") && !dynamic_load {
        let n = smem_dwords(name);
        let Some(&k) = decisions::smem_address(&mut tr.emission, Some(ins.pc), tr.plan.inst_load.get(&ins.pc)) else {
            tr.warn(format!("{:#x}: s_load without resolved address (zero)", ins.pc));
            for j in 0..n {
                let z = tr.u(0);
                tr.set_sreg(d + j, z)?;
            }
            return Ok(());
        };
        if k < 64 && tr.spec.gpu_loads & (1u64 << k) != 0 {
            return gpu_smem(tr, ins, d, n);
        }
        let base = tr.load_offsets[k];
        for j in 0..n {
            let v = tr.sgpr_data(base + j)?;
            tr.set_sreg(d + j, v)?;
        }
        return Ok(());
    }
    if name.starts_with("s_buffer_load_dword") || dynamic_load {
        let n = smem_dwords(name);
        let Some((r, _)) = decisions::smem_resource(&mut tr.emission, Some(ins.pc), tr.plan, ins) else { return Err(format!("{:#x}: s_buffer_load without resource", ins.pc)) };
        let var = tr.buffers[&r];
        let mut off = tr.u(ins.smem_offset() as u32);
        let mut dynamic = None;
        if ins.smem_soffset() != crate::OP_NULL {
            let so = tr.operand(ins, ins.smem_soffset())?;
            dynamic = Some(so);
            off = e(tr.b.i_add(u, None, off, so))?;
        }
        // For native plain SMEM the byte base and both offsets independently
        // ignore their two low bits (RDNA2 ISA §7.2.1).
        if tr.plan.native_table_offsets && dynamic_load {
            let mask = tr.u(!3);
            let imm = tr.u((ins.smem_offset() & !3) as u32);
            if let Some(so) = dynamic {
                let aligned = e(tr.b.bitwise_and(u, None, so, mask))?;
                dynamic = Some(aligned);
                off = e(tr.b.i_add(u, None, imm, aligned))?;
            } else {
                off = imm;
            }
        }
        if let Some(&v) = tr.table_offsets.get(&ins.pc) {
            // The table entry this load reads (an image table's index): the
            // offset into a V#'s range, or for a T#-sized s_load the offset
            // register alone (its table starts at the immediate offset).
            let pointer_table = tr.plan.table_loads.get(&ins.pc).is_some_and(|d| d.len() == 2);
            let x = match (pointer_table, dynamic) {
                (true, Some(so)) if !tr.plan.native_table_offsets || ins.smem_offset() >= 0 => so,
                _ => off,
            };
            let x = if let Some(&residue) = tr.plan.table_grids.get(&ins.pc) {
                let mask = tr.u(!3);
                let aligned = e(tr.b.bitwise_and(u, None, x, mask))?;
                let bias = tr.u(u32::from(residue));
                e(tr.b.i_sub(u, None, aligned, bias))?
            } else {
                x
            };
            ok(tr.b.store(v, x, None, []))?;
            if TABLE_PROBE && tr.table_probe.is_some_and(|(pc, _)| pc == ins.pc) {
                // Admission proves this T# is used only by the terminal
                // selection. Keep its exact offset, without any guest read.
                return Ok(());
            }
        }
        let km = tr.u(!3);
        let off = e(tr.b.bitwise_and(u, None, off, km))?;
        if gpu_resolved(tr, r) {
            // The V# in the base SGPRs, as the instruction reads it.
            let v = rt_vsharp(tr, r, ins.smem_sbase() as u32)?;
            check_rt_base(tr, v)?;
            let ut = tr.t.u32;
            for j in 0..n {
                let kb = tr.u(4 * j);
                let o = e(tr.b.i_add(u, None, off, kb))?;
                let o = e(tr.b.i_add(u, None, o, v.bias))?;
                let (p, inr) = rt_ref(tr, v, o, ut, 4)?;
                let (ma, ops) = aligned(4);
                let x = e(tr.b.load(u, None, p, ma, ops))?;
                let z = tr.u(0);
                let x = e(tr.b.select(u, None, inr, x, z))?;
                tr.set_sreg(d + j, x)?;
            }
            return Ok(());
        }
        let bias = tr.res_info(r, 0)?;
        // Out-of-range dwords read 0: checked here, or by the device past the
        // binding's range (`Spec::hw_bounds`, a buffer only scalar loads
        // read: the runtime binds it to end where these checks would,
        // `Output::unchecked_res`).
        let unchecked = tr.spec.hw_bounds && r < 64 && tr.scalar_only & (1u64 << r) != 0;
        if unchecked {
            tr.unchecked_res |= 1u64 << r;
        }
        let size = if unchecked { None } else { Some(tr.res_info(r, 2)?) };
        let addr = e(tr.b.i_add(u, None, off, bias))?;
        let two = tr.u(2);
        let idx0 = e(tr.b.shift_right_logical(u, None, addr, two))?;
        for j in 0..n {
            let kj = tr.u(j);
            let idx = e(tr.b.i_add(u, None, idx0, kj))?;
            let v = load_dword(tr, var, idx)?;
            let v = match size {
                Some(size) => {
                    let kb = tr.u(4 * j);
                    let o = e(tr.b.i_add(u, None, off, kb))?;
                    let inr = e(tr.b.u_less_than(tr.t.bool_, None, o, size))?;
                    let z = tr.u(0);
                    e(tr.b.select(u, None, inr, v, z))?
                }
                None => v,
            };
            tr.set_sreg(d + j, v)?;
        }
        return Ok(());
    }
    use checks::ScalarForm::*;
    match decisions::smem_form(&mut tr.emission, Some(ins.pc), name) {
        CacheOrProbe => {}
        TimerOrWave => {
            let z = tr.u(0);
            tr.set_sreg(d, z)?;
            if name != "s_get_waveid_in_workgroup" {
                tr.set_sreg(d + 1, z)?;
            }
        }
        _ => tr.warn(format!("{:#x}: unsupported {name}", ins.pc)),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Attribute interpolation

fn attr_input<H: EmissionHook>(tr: &mut T<'_, H>, attr: u32) -> R<Option<Word>> {
    let Some((loc, flat)) = super::attr_location(tr.spec, attr) else { return Ok(None) };
    tr.params = tr.params.max(attr + 1);
    if let Some(&v) = tr.in_attrs.get(&loc) {
        return Ok(Some(v));
    }
    let v = tr.input(tr.t.v4f, None, Some(loc));
    if tr.spec.ps_inputs.get(attr as usize).is_some_and(|p| p.primitive()) {
        // A per-primitive attribute (`PsInput::PRIMITIVE`): the mesh form's `PerPrimitiveEXT` output of the parameter, flat (Vulkan: a per-primitive fragment
        // input is not interpolated). SPV_EXT_mesh_shader names the decoration; the module is SPIR-V 1.4 with every global in its interface (`uses_primitive_inputs`).
        let declared = tr.b.module_ref().capabilities.iter()
            .any(|i| matches!(i.operands.first(), Some(rspirv::dr::Operand::Capability(rspirv::spirv::Capability::MeshShadingEXT))));
        if !declared {
            tr.b.capability(rspirv::spirv::Capability::MeshShadingEXT);
            tr.b.extension("SPV_EXT_mesh_shader");
        }
        tr.b.decorate(v, Decoration::PerPrimitiveEXT, []);
        tr.b.decorate(v, Decoration::Flat, []);
    } else if flat {
        tr.b.decorate(v, Decoration::Flat, []);
    } else if let Some(&bit) = tr.loc_pair.get(&loc) {
        // Route A (`psinput`): every smooth interpolation of the Location reads one pair; the card interpolates it the way that pair says.
        let (linear, centroid, sample) = super::psinput::decorations(bit, tr.spec.sample_mode);
        // PERSP_CORR_DIS (`PaForm::persp_off`): every interpolant is linear in screen space (Vulkan, interpolation decorations: NoPerspective).
        if linear || tr.spec.pa_form.persp_off {
            tr.b.decorate(v, Decoration::NoPerspective, []);
        }
        if centroid {
            tr.b.decorate(v, Decoration::Centroid, []);
        }
        if sample {
            tr.b.decorate(v, Decoration::Sample, []);
        }
    } else if tr.spec.pa_form.persp_off {
        tr.b.decorate(v, Decoration::NoPerspective, []);
    }
    tr.in_attrs.insert(loc, v);
    Ok(Some(v))
}

/// v_interp_p1/p2/mov: the interpolated (or flat) attribute value is
/// written by each step; the barycentric arithmetic is done by the host.
pub fn interp<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst) -> R<()> {
    if tr.strict_pops {
        super::emit::vintrp_fields(ins, &mut tr.emission).map_err(|why| format!("{why} at {:#x}", ins.pc))?;
    }
    let attr = ins.intrp_attr();
    let chan = ins.intrp_chan();
    if tr.spec.ps_words.fp16_of(attr) != 0 {
        // A 16-bit input (`PsWords::fp16`) is read with the three 16-bit interpolation instructions (`psfp16`); a 32-bit one reads the parameter
        // dwords as floats, and no source says what the hardware's interpolator holds there.
        return Err(format!("ps_input_fp16_f32_read: a 32-bit interpolation of a 16-bit input at {:#x}", ins.pc));
    }
    // SPI_PS_INPUT_CNTL.PT_SPRITE_TEX with SPI_INTERP_CONTROL_0 (`PsWords::sprite`): the channel is overridden by 0.0, 1.0, the point
    // coordinate's s or t (t from the bottom with PNT_SPRITE_TOP_1: 1 - t), or, for SEL_NONE, is the input's own value (read below).
    let sprite = tr.spec.ps_words.sprite_of(attr);
    if sprite & super::SPRITE_ON != 0 {
        let sel = (sprite >> (3 * chan)) & 7;
        if sel != super::SPRITE_SEL_NONE {
            let val = sprite_channel(tr, sprite, sel, ins.pc)?;
            let u = tr.to_u(val)?;
            return tr.set_vreg(ins.vdst() as u32, u);
        }
    }
    if super::attr_location(tr.spec, attr).is_some_and(|(loc, _)| tr.per_vertex_locs.contains(&loc)) {
        return interp_per_vertex(tr, ins, attr, chan);
    }
    let val = match attr_input(tr, attr)? {
        Some(var) => {
            let v = e(tr.b.load(tr.t.v4f, None, var, None, []))?;
            e(tr.b.composite_extract(tr.t.f32, None, v, [chan]))?
        }
        None => {
            let d = tr.spec.ps_inputs[attr as usize].constant().unwrap_or(0);
            let c = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]][d as usize & 3][chan as usize];
            tr.f(c)
        }
    };
    let val = by_presence(tr, attr, chan, val)?;
    let u = tr.to_u(val)?;
    tr.set_vreg(ins.vdst() as u32, u)
}

/// The value of a point sprite channel overridden by `sel` (`PsWords::sprite`, `SPRITE_SEL_*`): 0.0, 1.0, the point coordinate's s or t (t from the
/// bottom with PNT_SPRITE_TOP_1: 1 - t). Not for SEL_NONE, the input's own value.
fn sprite_channel<H: EmissionHook>(tr: &mut T<'_, H>, sprite: u16, sel: u16, pc: u32) -> R<Word> {
    let f = tr.t.f32;
    Ok(match sel {
        0 => tr.f(0.0),
        1 => tr.f(1.0),
        2 | 3 => {
            let var = tr.point_coord.ok_or("point sprite input without the point coordinate")?;
            let pcv = e(tr.b.load(tr.t.v2f, None, var, None, []))?;
            let c = e(tr.b.composite_extract(f, None, pcv, [(sel - 2) as u32]))?;
            if sel == 3 && sprite & super::SPRITE_TOP_1 != 0 {
                let one = tr.f(1.0);
                e(tr.b.f_sub(f, None, one, c))?
            } else {
                c
            }
        }
        _ => return Err(format!("point sprite override {sel} at {pc:#x}")),
    })
}

/// P0, P10 and P20 (f16 values widened to f32) of the `word` half (0 the low 16 bits, 1 the high) of channel `chan` of interpolant `attr`,
/// an input of the 16-bit form (`PsWords::fp16`): what the three 16-bit interpolation instructions read from the parameter cache (RDNA 2 ISA
/// 10.4.3 and 12.12: "attr_word selects the high or low half 16 bits of each LDS dword accessed"; V_INTERP_P1LL_F16
/// D.f32 = P10.f16 * S0.f32 + P0.f16, V_INTERP_P2_F16 D.f16 = P20.f16 * S0.f32 + S2.f32).
/// * a smooth parameter: the vertex stage's 32-bit varying travels bit-exact (Vulkan SPIR-V OpLoad keeps the bits, "no denormal flush"), read
///   per vertex; each vertex's half is widened exactly, P0 is vertex 0's and P10, P20 the differences from it (the same differences the
///   32-bit form reads, computed here in f32 over the exact halves: no f16 subtract of the SPI is imitated);
/// * a flat parameter: the half of the provoking vertex's dword, P10 = P20 = 0;
/// * a smooth parameter with CYL_WRAP on the channel: vertices 1 and 2 of the exact halves are taken the shorter way round from vertex 0 first
///   (`cyl_wrap_vertex`), then differenced; a passthrough parameter (`PsWords::passthrough`): P0, P10, P20 are the raw halves of vertices 0, 1, 2;
/// * a constant input (OFFSET 0x20): the DEFAULT_VAL vector's channel (the low half only; the high half is USE_DEFAULT_ATTR1's);
/// * the high half with USE_DEFAULT_ATTR1: the DEFAULT_VAL_ATTR1 vector's channel, with PT_SPRITE_TEX_ATTR1 the point sprite channel (best
///   evidence, named `attr1_by_name`: the fields' own names, which PAL and RADV never set), the low half with PT_SPRITE_TEX likewise (radeonsi:
///   "FP16 sprite = PT_SPRITE_TEX + FP16 + ATTR0").
/// A half the word does not mark valid, an input that is not 16-bit and an input chosen by presence for P10 and P20 give a named refusal. Cost per
/// instruction (shader): smooth three loads, three unpacks, two subtracts; flat one load and one unpack; constants none.
pub(super) fn fp16_params<H: EmissionHook>(tr: &mut T<'_, H>, pc: u32, attr: u32, chan: u32, word: u32) -> R<[Word; 3]> {
    use super::{FP16_ATTR0, FP16_ATTR1, FP16_DEFAULT1, FP16_DEFAULT_VAL_SHIFT, FP16_ON, FP16_SPRITE0, FP16_SPRITE1};
    let w = tr.spec.ps_words.fp16_of(attr);
    if w & FP16_ON == 0 {
        return Err(format!("ps_input_fp16_unset: a 16-bit interpolation of an input that is not FP16_INTERP_MODE at {pc:#x}"));
    }
    if (word == 0 && w & FP16_ATTR0 == 0) || (word == 1 && w & FP16_ATTR1 == 0) {
        return Err(format!("ps_input_fp16_half_invalid: the half {word} of an input whose word does not mark it valid at {pc:#x}"));
    }
    tr.params = tr.params.max(attr + 1);
    let zero = tr.f(0.0);
    const CONSTANTS: [[f32; 4]; 4] = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]];
    if word == 1 && w & FP16_DEFAULT1 != 0 {
        let d = (w >> FP16_DEFAULT_VAL_SHIFT) & 3;
        return Ok([tr.f(CONSTANTS[d as usize][chan as usize]), zero, zero]);
    }
    let sprite = tr.spec.ps_words.sprite_of(attr);
    let sprite_half = if word == 0 { w & FP16_SPRITE0 != 0 } else { w & FP16_SPRITE1 != 0 };
    if sprite_half && sprite & super::SPRITE_ON != 0 {
        let sel = (sprite >> (3 * chan)) & 7;
        if sel != super::SPRITE_SEL_NONE {
            let val = sprite_channel(tr, sprite, sel, pc)?;
            let h = super::alu::f_to_half(tr, val)?;
            return Ok([super::alu::half_to_f(tr, h, false)?, zero, zero]);
        }
    }
    let pi = tr.spec.ps_inputs.get(attr as usize).copied();
    if let Some(d) = pi.and_then(|p| p.constant()) {
        if word == 1 {
            return Err(format!("ps_input_fp16_half_invalid: the high half of a constant input without USE_DEFAULT_ATTR1 at {pc:#x}"));
        }
        return Ok([tr.f(CONSTANTS[d as usize & 3][chan as usize]), zero, zero]);
    }
    if pi.is_some_and(|p| p.primitive()) {
        return Err(format!("ps_input_primitive_fp16: a 16-bit read of a per-primitive input at {pc:#x}"));
    }
    let flat = pi.is_some_and(|p| p.flat);
    let loc = pi.map(|p| p.location()).unwrap_or(attr);
    // The passthrough form (`PsWords::passthrough`): the parameter cache holds each vertex's raw dword, so P0, P10 and P20 are the raw halves of vertices 0, 1 and 2
    // (the 32-bit passthrough input's values, `interp_per_vertex`, are the ISA's own Table 53 definition; the 16-bit instructions read the halves of the same
    // dwords, RDNA 2 ISA 10.4.3), not differences. The word is flat by its FLAT_SHADE bit, and the passthrough form overrides it as it does for 32 bits.
    let passthrough = tr.spec.ps_words.passthrough_of(attr) != 0;
    // CYL_WRAP bit `chan` of a smooth input (`PsWords::cyl_wrap`): vertices 1 and 2 of the channel are taken the shorter way round [0, 1] from vertex 0, over the exact
    // halves (a 16-bit value is a number in [0, 1] as a 32-bit one is; the same `cyl_wrap_vertex`).
    let wrap = !flat && tr.spec.ps_words.wrap_of(attr) >> chan & 1 != 0;
    let half = |tr: &mut T<'_, H>, raw: Word| -> R<Word> {
        let u = tr.to_u(raw)?;
        super::alu::half_to_f(tr, u, word == 1)
    };
    let params = if flat && !passthrough {
        let var = attr_input(tr, attr)?.ok_or_else(|| format!("ps_input_fp16_unset: no input at {pc:#x}"))?;
        let v = e(tr.b.load(tr.t.v4f, None, var, None, []))?;
        let raw = e(tr.b.composite_extract(tr.t.f32, None, v, [chan]))?;
        [half(tr, raw)?, zero, zero]
    } else {
        let vars = per_vertex_vars(tr, pc, loc);
        let pf = tr.b.type_pointer(None, StorageClass::Input, tr.t.f32);
        let mut hs = [0; 3];
        for k in 0..3 {
            let raw = per_vertex_raw(tr, pc, vars, pf, chan, k)?;
            hs[k as usize] = half(tr, raw)?;
        }
        if wrap {
            for k in 1..3 {
                hs[k] = cyl_wrap_vertex(tr, hs[k], hs[0])?;
            }
        }
        if passthrough {
            hs
        } else {
            let (p10, p20) = (e(tr.b.f_sub(tr.t.f32, None, hs[1], hs[0]))?, e(tr.b.f_sub(tr.t.f32, None, hs[2], hs[0]))?);
            [hs[0], p10, p20]
        }
    };
    // An input chosen by presence: the constant when the vertex stage lacks its semantic (P0), no difference then (P10, P20).
    let p0 = by_presence(tr, attr, chan, params[0])?;
    let (p10, p20) = (presence_or_zero(tr, attr, params[1])?, presence_or_zero(tr, attr, params[2])?);
    Ok([p0, p10, p20])
}

/// `val` when the vertex stage writes the semantic of an input chosen by presence (or for any other input), else 0.0.
fn presence_or_zero<H: EmissionHook>(tr: &mut T<'_, H>, attr: u32, val: Word) -> R<Word> {
    if tr.spec.ps_inputs.get(attr as usize).and_then(|p| p.by_presence()).is_none() {
        return Ok(val);
    }
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let word = tr.sgpr_data(super::presence_info_offset(&tr.plan, tr.spec.bindless))?;
    let bit = tr.u(1 << attr);
    let zero = tr.u(0);
    let on = e(tr.b.bitwise_and(u, None, word, bit))?;
    let present = e(tr.b.i_not_equal(bt, None, on, zero))?;
    let z = tr.f(0.0);
    e(tr.b.select(tr.t.f32, None, present, val, z))
}

/// The channel of an input chosen by presence (`PsInput::by_presence`): `val`, the vertex output, when the draw's vertex stage
/// writes the input's semantic (bit `attr` of the presence word, `presence_info_offset`), else the constant DEFAULT_VAL of the
/// input's own word (one of the four constant vectors of `interp`). Other inputs are `val`. Cost: one uniform dword load, a bit
/// test and a select for each interpolation of such an input.
fn by_presence<H: EmissionHook>(tr: &mut T<'_, H>, attr: u32, chan: u32, val: Word) -> R<Word> {
    let Some(d) = tr.spec.ps_inputs.get(attr as usize).and_then(|p| p.by_presence()) else { return Ok(val) };
    let (u, f, bt) = (tr.t.u32, tr.t.f32, tr.t.bool_);
    let word = tr.sgpr_data(super::presence_info_offset(&tr.plan, tr.spec.bindless))?;
    let bit = tr.u(1 << attr);
    let zero = tr.u(0);
    let on = e(tr.b.bitwise_and(u, None, word, bit))?;
    let present = e(tr.b.i_not_equal(bt, None, on, zero))?;
    let c = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]][d as usize & 3][chan as usize];
    let c = tr.f(c);
    e(tr.b.select(f, None, present, val, c))
}

/// One vertex's value `x` of a cylindrically wrapped channel (SPI_PS_INPUT_CNTL.CYL_WRAP, PAL "Cylindrical wrap control"), taken the
/// shorter way round the [0, 1] circle from vertex 0's value `p0`: `x - 1` when it lies more than half a turn above `p0`, `x + 1`
/// when more than half a turn below, else `x`. The interpolated value may leave [0, 1] (a wrapped texture coordinate repeats).
/// Cost per use: one more vertex load, one subtract, two compares and two selects, only in a stage that has a wrapped channel.
fn cyl_wrap_vertex<H: EmissionHook>(tr: &mut T<'_, H>, x: Word, p0: Word) -> R<Word> {
    let (f, bt) = (tr.t.f32, tr.t.bool_);
    let d = e(tr.b.f_sub(f, None, x, p0))?;
    let (half, mhalf, one) = (tr.f(0.5), tr.f(-0.5), tr.f(1.0));
    let above = e(tr.b.f_ord_greater_than(bt, None, d, half))?;
    let below = e(tr.b.f_ord_less_than(bt, None, d, mhalf))?;
    let down = e(tr.b.f_sub(f, None, x, one))?;
    let up = e(tr.b.f_add(f, None, x, one))?;
    let y = e(tr.b.select(f, None, below, up, x))?;
    e(tr.b.select(f, None, above, down, y))
}

/// The input variables of a per-vertex Location: a per-vertex input array, or without fragment barycentrics three flat inputs the geometry
/// shader writes (`gs::bary_gs`: vertex 0's at the location itself). One set per Location, shared by every interpolation of it.
fn per_vertex_vars<H: EmissionHook>(tr: &mut T<'_, H>, pc: u32, loc: u32) -> Result<Word, [Word; 3]> {
    let gs_at = tr.bary_io.as_ref().and_then(|io| io.per_vertex.iter().find(|(l, _)| *l == loc).map(|(_, m)| *m));
    match decisions::interp_layout(&mut tr.emission, Some(pc), gs_at) {
        Some(more) => Err(match tr.per_vertex_gs.get(&loc) {
            Some(&v) => v,
            None => {
                let mut v = [0; 3];
                for (k, at) in [loc, more[0], more[1]].into_iter().enumerate() {
                    v[k] = tr.input(tr.t.v4f, None, Some(at));
                    tr.b.decorate(v[k], Decoration::Flat, []);
                }
                tr.per_vertex_gs.insert(loc, v);
                v
            }
        }),
        None => Ok(match tr.per_vertex_in.get(&loc) {
            Some(&v) => v,
            None => {
                let k3 = tr.u(3);
                let arr = tr.b.type_array(tr.t.v4f, k3);
                let v = tr.input(arr, None, Some(loc));
                tr.b.decorate(v, Decoration::PerVertexKHR, []);
                tr.per_vertex_in.insert(loc, v);
                v
            }
        }),
    }
}

/// Vertex `k`'s raw value of channel `chan` (f32 bits as the vertex stage wrote them) from the variables of `per_vertex_vars`.
fn per_vertex_raw<H: EmissionHook>(tr: &mut T<'_, H>, pc: u32, vars: Result<Word, [Word; 3]>, pf: Word, chan: u32, k: u32) -> R<Word> {
    let f = tr.t.f32;
    let p = match decisions::interp_load(&mut tr.emission, Some(pc), vars) {
        Ok(arr) => {
            let kk = tr.u(k);
            let kc = tr.u(chan);
            e(tr.b.access_chain(pf, None, arr, [kk, kc]))?
        }
        Err(v) => {
            let kc = tr.u(chan);
            e(tr.b.access_chain(pf, None, v[k as usize], [kc]))?
        }
    };
    e(tr.b.load(f, None, p, None, []))
}

/// Interpolation of an attribute whose location is read per vertex (see
/// `per_vertex_locations`): v_interp_mov returns P0 = vertex 0's value and
/// P10/P20 = vertex 1's / 2's (flat-shaded inputs keep raw values) or their
/// differences from P0 (interpolated inputs); v_interp_p1/p2 give the
/// interpolated value (the provoking vertex's of a flat-shaded input).
fn interp_per_vertex<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, attr: u32, chan: u32) -> R<()> {
    let f = tr.t.f32;
    let pi = tr.spec.ps_inputs.get(attr as usize).copied();
    if let Some(d) = pi.and_then(|p| p.constant()) {
        let c = [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]][d as usize & 3][chan as usize];
        let v = tr.f(c);
        let u = tr.to_u(v)?;
        return tr.set_vreg(ins.vdst() as u32, u);
    }
    if pi.is_some_and(|p| p.primitive()) {
        return Err(format!("ps_input_primitive_per_vertex: a per-vertex read of a per-primitive input at {:#x}", ins.pc));
    }
    let flat = pi.is_some_and(|p| p.flat);
    let loc = pi.map(|p| p.location()).unwrap_or(attr);
    tr.params = tr.params.max(attr + 1);
    let vars = per_vertex_vars(tr, ins.pc, loc);
    let pf = tr.b.type_pointer(None, StorageClass::Input, f);
    // (The per-vertex array's constants in their old order: translations
    // with fragment barycentrics keep their SPIR-V, and their stored
    // pipelines their fingerprints.)
    let pc = ins.pc;
    let raw = |tr: &mut T<'_, H>, k: u32| -> R<Word> { per_vertex_raw(tr, pc, vars, pf, chan, k) };
    // SPI_PS_INPUT_CNTL.CYL_WRAP bit `chan` (`Spec::ps_words`, `cyl_wrap_vertex`): vertices 1 and 2 of a smooth channel are
    // taken the shorter way round [0, 1] from vertex 0.
    let wrap = !flat && tr.spec.ps_words.wrap_of(attr) >> chan & 1 != 0;
    let vert = |tr: &mut T<'_, H>, k: u32| -> R<Word> {
        let x = raw(tr, k)?;
        if !wrap || k == 0 {
            return Ok(x);
        }
        let p0 = raw(tr, 0)?;
        cyl_wrap_vertex(tr, x, p0)
    };
    // SPI_PS_INPUT_CNTL OFFSET bit 5 (`PsWords::passthrough`): the parameter cache holds each vertex's raw value, so P0, P10 and P20 are the
    // raw values of vertices 0, 1 and 2 (RADV `radv_ps_input_type_bits`; vertex order: the order of `PerVertexKHR`, the one the per-vertex
    // inputs of every other form here are read in) and the instructions are the ISA's own (RDNA 2 ISA 10.4.2, Table 53): p1 is
    // P10 * S + P0 and p2 is P20 * S + D with S the instruction's own VSRC VGPR, whatever it holds.
    let passthrough = tr.spec.ps_words.passthrough_of(attr) != 0;
    let name = ins.base_name();
    // A smooth Location with an interpolation whose VSRC is not the perspective CENTER pair's (a different pair, or one
    // `psinput::interp_pairs` could not prove) is the ISA's formula with the VGPR's own value in every step, over the vertex differences
    // P10 = v1 - v0 and P20 = v2 - v0 (`T::isa_locs`). A Location whose steps are all proven to read PERSP_CENTER (ADDR bit 1) keeps the
    // barycentric weights of the built-in below.
    let isa = passthrough || (!flat && tr.isa_locs.contains(&loc));
    let val = if isa && name == Some("v_interp_p1_f32") {
        let (p0, v1) = (vert(tr, 0)?, vert(tr, 1)?);
        let p10 = if passthrough { v1 } else { e(tr.b.f_sub(f, None, v1, p0))? };
        let s = tr.vreg(ins.intrp_vsrc() as u32)?;
        let s = tr.to_f(s)?;
        tr.glsl3(f, GLOp::Fma, p10, s, p0)?
    } else if isa && name == Some("v_interp_p2_f32") {
        let v2 = vert(tr, 2)?;
        let p20 = if passthrough { v2 } else { let p0 = vert(tr, 0)?; e(tr.b.f_sub(f, None, v2, p0))? };
        let s = tr.vreg(ins.intrp_vsrc() as u32)?;
        let s = tr.to_f(s)?;
        let d = tr.vreg(ins.vdst() as u32)?;
        let d = tr.to_f(d)?;
        tr.glsl3(f, GLOp::Fma, p20, s, d)?
    } else if name == Some("v_interp_mov_f32") {
        match ins.intrp_vsrc() & 3 {
            2 => vert(tr, 0)?,
            sel => {
                let x = vert(tr, sel as u32 + 1)?;
                if flat || passthrough {
                    x
                } else {
                    let p0 = vert(tr, 0)?;
                    e(tr.b.f_sub(f, None, x, p0))?
                }
            }
        }
    } else if flat {
        vert(tr, 0)?
    } else {
        let (pv, lv) = decisions::barycentric(&mut tr.emission, Some(ins.pc), tr.bary).ok_or("per-vertex attribute without barycentrics")?;
        let pv = if tr.spec.pa_form.persp_off { lv } else { pv };
        let mut acc = tr.f(0.0);
        for k in 0..3 {
            let w = e(tr.b.composite_extract(f, None, pv, [k]))?;
            let x = vert(tr, k)?;
            acc = tr.glsl3(f, GLOp::Fma, w, x, acc)?;
        }
        acc
    };
    let val = by_presence(tr, attr, chan, val)?;
    let u = tr.to_u(val)?;
    tr.set_vreg(ins.vdst() as u32, u)
}

// ---------------------------------------------------------------------------
// Buffer formats

/// Converts a raw component (`bits` wide) to a 32-bit register value.
fn convert_component<H: EmissionHook>(tr: &mut T<'_, H>, raw: Word, bits_: u32, num: Num, point: MemoryPoint) -> R<Word> {
    let u = tr.t.u32;
    let f = tr.t.f32;
    let z = tr.u(0);
    let w = tr.u(bits_);
    let sext = |tr: &mut T<'_, H>| -> R<Word> { if bits_ == 32 { Ok(raw) } else { e(tr.b.bit_field_s_extract(u, None, raw, z, w)) } };
    Ok(match num {
        Num::Unorm | Num::Srgb => {
            let x = e(tr.b.convert_u_to_f(f, None, raw))?;
            let k = tr.f(((1u64 << bits_) - 1) as f32);
            let r = e(tr.b.f_div(f, None, x, k))?;
            let r = if num == Num::Srgb && bits_ == 8 { srgb_to_linear(tr, r)? } else { r };
            tr.to_u(r)?
        }
        Num::Snorm => {
            let s = sext(tr)?;
            let si = tr.to_i(s)?;
            let x = e(tr.b.convert_s_to_f(f, None, si))?;
            let k = tr.f(((1u64 << (bits_ - 1)) - 1) as f32);
            let r = e(tr.b.f_div(f, None, x, k))?;
            let m1 = tr.f(-1.0);
            let r = tr.glsl2(f, GLOp::FMax, r, m1)?;
            tr.to_u(r)?
        }
        Num::Uscaled => {
            let x = e(tr.b.convert_u_to_f(f, None, raw))?;
            tr.to_u(x)?
        }
        Num::Sscaled => {
            let s = sext(tr)?;
            let si = tr.to_i(s)?;
            let x = e(tr.b.convert_s_to_f(f, None, si))?;
            tr.to_u(x)?
        }
        Num::Uint => raw,
        Num::Sint => sext(tr)?,
        Num::Float => match decisions::float_load(&mut tr.emission, point, bits_) {
            32 => raw,
            16 => {
                let v = tr.glsl1(tr.t.v2f, GLOp::UnpackHalf2x16, raw)?;
                let x = e(tr.b.composite_extract(f, None, v, [0]))?;
                tr.to_u(x)?
            }
            11 | 10 => {
                // Unsigned small float (5-bit exponent, 6/5-bit mantissa):
                // rebias into an f16 (same exponent bias) and convert.
                let mbits = bits_ - 5;
                let mmask = tr.u((1 << mbits) - 1);
                let man = e(tr.b.bitwise_and(u, None, raw, mmask))?;
                let ms = tr.u(mbits);
                let ex = e(tr.b.shift_right_logical(u, None, raw, ms))?;
                let sh = tr.u(10 - mbits);
                let man16 = e(tr.b.shift_left_logical(u, None, man, sh))?;
                let k10 = tr.u(10);
                let ex16 = e(tr.b.shift_left_logical(u, None, ex, k10))?;
                let h = e(tr.b.bitwise_or(u, None, ex16, man16))?;
                let v = tr.glsl1(tr.t.v2f, GLOp::UnpackHalf2x16, h)?;
                let x = e(tr.b.composite_extract(f, None, v, [0]))?;
                tr.to_u(x)?
            }
            _ => {
                tr.warn(format!("float buffer component of {bits_} bits unsupported"));
                raw
            }
        },
    })
}

fn srgb_to_linear<H: EmissionHook>(tr: &mut T<'_, H>, c: Word) -> R<Word> {
    let f = tr.t.f32;
    let bt = tr.t.bool_;
    let k = tr.f(0.04045);
    let lin = {
        let d = tr.f(12.92);
        e(tr.b.f_div(f, None, c, d))?
    };
    let pw = {
        let a = tr.f(0.055);
        let s = e(tr.b.f_add(f, None, c, a))?;
        let d = tr.f(1.055);
        let q = e(tr.b.f_div(f, None, s, d))?;
        let g = tr.f(2.4);
        tr.glsl2(f, GLOp::Pow, q, g)?
    };
    let small = e(tr.b.f_ord_less_than_equal(bt, None, c, k))?;
    e(tr.b.select(f, None, small, lin, pw))
}

/// Loads and converts a formatted element: returns 4 register values.
pub(super) fn storage_buffer_format(fmt: u16) -> Option<format::Format> {
    format::gfx10(fmt).filter(|f| !f.block && f.components() > 0)
}

pub(super) fn warn_invalid_load_format(fmt: u16) -> bool {
    fmt != 0
}

fn load_formatted<H: EmissionHook>(tr: &mut T<'_, H>, var: Word, addr: Word, fmt: u16, pc: u32) -> R<[Word; 4]> {
    let fm = match decisions::load_format(&mut tr.emission, None, fmt) {
        decisions::BufferLoadFormat::Defined(format) => format,
        invalid => {
            if matches!(invalid, decisions::BufferLoadFormat::Unsupported) {
                tr.warn(format!("buffer format {fmt} unsupported"));
            }
            // FORMAT_INVALID reads return zero.
            let z = tr.u(0);
            return Ok([z, z, z, z]);
        }
    };
    let u = tr.t.u32;
    let size = fm.bytes();
    let ndw = size.div_ceil(4);
    let dws = if size == 8 || size == 16 {
        load_dwords(tr, var, addr, ndw, true)?
    } else {
        let mut dws = Vec::new();
        for k in 0..ndw {
            let off = tr.u(k * 4);
            let a = e(tr.b.i_add(u, None, addr, off))?;
            dws.push(load_bytes(tr, var, a, size.min(4))?);
        }
        dws
    };
    let one_f = tr.u(1.0f32.to_bits());
    let one_i = tr.u(1);
    let z = tr.u(0);
    let mut out = [z, z, z, if fm.num.is_float() { one_f } else { one_i }];
    let mut bo = 0u32;
    for (c, &bw) in fm.bits.iter().enumerate() {
        let bw = bw as u32;
        if bw == 0 {
            break;
        }
        let dw = dws[(bo / 32) as usize];
        let raw = if bw == 32 {
            dw
        } else {
            let o = tr.u(bo % 32);
            let w = tr.u(bw);
            e(tr.b.bit_field_u_extract(u, None, dw, o, w))?
        };
        out[c] = convert_component(tr, raw, bw, fm.num, MemoryPoint { pc: Some(pc), component: Some(c as u8), variant: None })?;
        bo += bw;
    }
    Ok(out)
}

/// Converts a register value to a raw component (`bits` wide).
fn pack_component<H: EmissionHook>(tr: &mut T<'_, H>, v: Word, bits_: u32, num: Num, point: MemoryPoint) -> R<Word> {
    let u = tr.t.u32;
    let f = tr.t.f32;
    let mask = tr.u(if bits_ >= 32 { u32::MAX } else { (1u32 << bits_) - 1 });
    let r = match num {
        Num::Unorm | Num::Srgb | Num::Snorm => {
            let x = tr.to_f(v)?;
            let (lo, k) = if num == Num::Snorm { (-1.0, ((1u64 << (bits_ - 1)) - 1) as f32) } else { (0.0, ((1u64 << bits_) - 1) as f32) };
            let lo = tr.f(lo);
            let one = tr.f(1.0);
            let c = tr.glsl3(f, GLOp::NClamp, x, lo, one)?;
            // A NaN converts to 0 on the hardware (the D3D rule); NClamp gives the lower
            // bound, which is that 0 for UNORM but -1 for SNORM.
            let c = if num == Num::Snorm {
                let n = super::alu::nan_bits(tr, x)?;
                let z = tr.f(0.0);
                e(tr.b.select(f, None, n, z, c))?
            } else {
                c
            };
            let kk = tr.f(k);
            let s = e(tr.b.f_mul(f, None, c, kk))?;
            let rn = tr.glsl1(f, GLOp::RoundEven, s)?;
            let i = e(tr.b.convert_f_to_s(tr.t.i32, None, rn))?;
            tr.to_u(i)?
        }
        Num::Uscaled => {
            let x = tr.to_f(v)?;
            e(tr.b.convert_f_to_u(u, None, x))?
        }
        Num::Sscaled => {
            let x = tr.to_f(v)?;
            let i = e(tr.b.convert_f_to_s(tr.t.i32, None, x))?;
            tr.to_u(i)?
        }
        Num::Uint | Num::Sint => v,
        Num::Float => match decisions::float_store(&mut tr.emission, point, bits_) {
            32 => v,
            16 => {
                let x = tr.to_f(v)?;
                let z = tr.f(0.0);
                let vv = e(tr.b.composite_construct(tr.t.v2f, None, [x, z]))?;
                tr.glsl1(u, GLOp::PackHalf2x16, vv)?
            }
            _ => {
                tr.warn(format!("float buffer store component of {bits_} bits unsupported"));
                v
            }
        },
    };
    e(tr.b.bitwise_and(u, None, r, mask))
}

/// Source of one element channel. RDNA 2 ISA Tables 31 and 37 define the selector's source and encoding.
/// Follow `store_sources` for gather direction and the native host's normalization of selectors 2 and 3 to 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StoreSel {
    Zero,
    One,
    Data(usize),
}

fn store_sel(dst_sel: u16, k: usize) -> StoreSel {
    match (dst_sel >> (3 * k)) & 7 {
        0 => StoreSel::Zero,
        1..=3 => StoreSel::One,
        s => StoreSel::Data(usize::from(s - 4)),
    }
}

/// Only the element's channels matter when deciding whether the store is an identity.
fn store_swizzle(dst_sel: u16, comps: usize) -> Option<u16> {
    let mask = (1u16 << (3 * comps)) - 1;
    ((dst_sel ^ super::FMT_IDENTITY_SEL as u16) & mask != 0).then_some(dst_sel)
}

/// Packs `n` register values per format and stores the element. `dst_sel`: the V#'s DST_SEL, None for an access that names its own format
/// (MTBUF: the identity, RDNA 2 ISA Table 31, "TBUFFER_STORE_FORMAT_*  instruction  identity").
fn store_formatted<H: EmissionHook>(tr: &mut T<'_, H>, var: Word, addr: Word, vals: &[Word], fmt: u16, dst_sel: Option<u16>, pc: u32) -> R<()> {
    let Some(fm) = decisions::store_format(&mut tr.emission, None, fmt) else {
        tr.warn(format!("formatted store of format {fmt} unsupported"));
        return Ok(());
    };
    let swizzle = dst_sel.and_then(|sel| store_swizzle(sel, fm.components()));
    let u = tr.t.u32;
    let size = fm.bytes();
    let ndw = size.div_ceil(4) as usize;
    let mut dws: Vec<Word> = (0..ndw).map(|_| tr.u(0)).collect();
    let mut bo = 0u32;
    for (c, &bw) in fm.bits.iter().enumerate() {
        let bw = bw as u32;
        if bw == 0 {
            break;
        }
        let val = match swizzle {
            Some(sel) => match store_sel(sel, c) {
                StoreSel::Zero => tr.u(0),
                StoreSel::One => tr.u(if fm.num.is_float() { 1.0f32.to_bits() } else { 1 }),
                StoreSel::Data(k) => vals.get(k).copied().unwrap_or_else(|| tr.u(0)),
            },
            None => {
                let Some(&val) = vals.get(c) else { break };
                val
            }
        };
        let raw = pack_component(tr, val, bw, fm.num, MemoryPoint { pc: Some(pc), component: Some(c as u8), variant: None })?;
        let sh = tr.u(bo % 32);
        let placed = e(tr.b.shift_left_logical(u, None, raw, sh))?;
        let k = (bo / 32) as usize;
        dws[k] = e(tr.b.bitwise_or(u, None, dws[k], placed))?;
        bo += bw;
    }
    if size >= 4 {
        store_dwords(tr, var, addr, &dws)
    } else {
        store_bytes(tr, var, addr, dws[0], size)
    }
}

/// `FORMAT_RT`: packs `vals` per the format the V# names when the program
/// runs (`rt_format_entry`'s table, as `load_formatted_rt` reads it: each
/// component converted by the format's class to its width, placed at its
/// offset) and stores the element in the size the table gives (1, 2, 4, 8,
/// 12 or 16 bytes), marking those bytes for resource `r`. A format outside
/// the table stores nothing, as FORMAT_INVALID does. Call inside the
/// store's active-lanes block.
fn store_formatted_rt<H: EmissionHook>(tr: &mut T<'_, H>, var: Word, addr: Word, vals: &[Word], r: usize) -> R<()> {
    let Some((w3, table)) = decisions::rt_store(&mut tr.emission, None, tr.rt_word3.zip(tr.fmt_table)) else { return Err("a run-time format store without its V# or table".into()) };
    let (u, f, bt, i32t) = (tr.t.u32, tr.t.f32, tr.t.bool_, tr.t.i32);
    let c = |tr: &mut T<'_, H>, v: u32| tr.u(v);
    let (k12, k7f) = (c(tr, 12), c(tr, 0x7F));
    let id = e(tr.b.shift_right_logical(u, None, w3, k12))?;
    let id = e(tr.b.bitwise_and(u, None, id, k7f))?;
    let pt = tr.b.type_pointer(None, StorageClass::Private, u);
    let p = e(tr.b.access_chain(pt, None, table, [id]))?;
    let ent = e(tr.b.load(u, None, p, None, []))?;
    let (k63, k7, k24, k31, k1, k3, z) = (c(tr, 63), c(tr, 7), c(tr, 24), c(tr, 31), c(tr, 1), c(tr, 3), c(tr, 0));
    let class = e(tr.b.shift_right_logical(u, None, ent, k24))?;
    let class = e(tr.b.bitwise_and(u, None, class, k7))?;
    let valid = e(tr.b.shift_right_logical(u, None, ent, k31))?;
    let valid = e(tr.b.i_not_equal(bt, None, valid, z))?;
    let is = |tr: &mut T<'_, H>, k: u32| -> R<Word> {
        let kk = tr.u(k);
        e(tr.b.i_equal(bt, None, class, kk))
    };
    let cl: Vec<Word> = (0..7).map(|k| is(tr, k)).collect::<R<_>>()?;
    // Widths and offsets (bits), the element's bytes.
    let mut w = [z; 4];
    let mut o = [z; 4];
    for k in 0..4 {
        let sh = c(tr, 6 * k as u32);
        let x = e(tr.b.shift_right_logical(u, None, ent, sh))?;
        w[k] = e(tr.b.bitwise_and(u, None, x, k63))?;
        if k > 0 {
            o[k] = e(tr.b.i_add(u, None, o[k - 1], w[k - 1]))?;
        }
    }
    let bits_ = e(tr.b.i_add(u, None, o[3], w[3]))?;
    let bytes = e(tr.b.shift_right_logical(u, None, bits_, k3))?;
    let (f0, fm1, f1) = (tr.f(0.0), tr.f(-1.0), tr.f(1.0));
    let (k32, all, k16, k5) = (c(tr, 32), c(tr, u32::MAX), c(tr, 16), c(tr, 5));
    let kj: Vec<Word> = (0..4).map(|j| c(tr, j)).collect();
    let mut dws = [z; 4];
    for (k, &v) in vals.iter().enumerate().take(4) {
        let wk = w[k];
        // The component's mask: (1 << w) - 1, all bits at 32 (no shift by
        // 32), none at 0.
        let wide = e(tr.b.u_greater_than_equal(bt, None, wk, k32))?;
        let ws = e(tr.b.bitwise_and(u, None, wk, k31))?;
        let one_sh = e(tr.b.shift_left_logical(u, None, k1, ws))?;
        let m = e(tr.b.i_sub(u, None, one_sh, k1))?;
        let mask = e(tr.b.select(u, None, wide, all, m))?;
        // UNORM: clamp(x, 0, 1) * (2^w - 1); SNORM: clamp(x, -1, 1) *
        // (2^(w-1) - 1); rounded to even, as `pack_component`.
        let x = tr.to_f(v)?;
        let umax = e(tr.b.convert_u_to_f(f, None, mask))?;
        let wm1 = e(tr.b.i_sub(u, None, wk, k1))?;
        let wm1 = e(tr.b.bitwise_and(u, None, wm1, k31))?;
        let half = e(tr.b.shift_left_logical(u, None, k1, wm1))?;
        let half = e(tr.b.i_sub(u, None, half, k1))?;
        let smax = e(tr.b.convert_u_to_f(f, None, half))?;
        let un = tr.glsl3(f, GLOp::NClamp, x, f0, f1)?;
        let un = e(tr.b.f_mul(f, None, un, umax))?;
        let un = tr.glsl1(f, GLOp::RoundEven, un)?;
        let un = e(tr.b.convert_f_to_s(i32t, None, un))?;
        let un = tr.to_u(un)?;
        let sn = tr.glsl3(f, GLOp::NClamp, x, fm1, f1)?;
        // (A NaN to 0, not NClamp's -1: the hardware's rule, as `pack_component`.)
        let nx = super::alu::nan_bits(tr, x)?;
        let sn = e(tr.b.select(f, None, nx, f0, sn))?;
        let sn = e(tr.b.f_mul(f, None, sn, smax))?;
        let sn = tr.glsl1(f, GLOp::RoundEven, sn)?;
        let sn = e(tr.b.convert_f_to_s(i32t, None, sn))?;
        let sn = tr.to_u(sn)?;
        let us = e(tr.b.convert_f_to_u(u, None, x))?;
        let ss = e(tr.b.convert_f_to_s(i32t, None, x))?;
        let ss = tr.to_u(ss)?;
        let hv = e(tr.b.composite_construct(tr.t.v2f, None, [x, f0]))?;
        let h = tr.glsl1(u, GLOp::PackHalf2x16, hv)?;
        let is16 = e(tr.b.i_equal(bt, None, wk, k16))?;
        let fl = e(tr.b.select(u, None, is16, h, v))?;
        // By the class (0 UNORM, 1 SNORM, 2 USCALED, 3 SSCALED, 4 UINT, 5
        // SINT, 6 FLOAT).
        let mut raw = v;
        for (kc, val) in [(0usize, un), (1, sn), (2, us), (3, ss), (6, fl)] {
            raw = e(tr.b.select(u, None, cl[kc], val, raw))?;
        }
        let raw = e(tr.b.bitwise_and(u, None, raw, mask))?;
        // Placed at its offset in its dword (the table keeps components
        // inside one dword).
        let bit = e(tr.b.bitwise_and(u, None, o[k], k31))?;
        let di = e(tr.b.shift_right_logical(u, None, o[k], k5))?;
        let placed = e(tr.b.shift_left_logical(u, None, raw, bit))?;
        for (j, dw) in dws.iter_mut().enumerate() {
            let at = e(tr.b.i_equal(bt, None, di, kj[j]))?;
            let add = e(tr.b.select(u, None, at, placed, z))?;
            *dw = e(tr.b.bitwise_or(u, None, *dw, add))?;
        }
    }
    let two = tr.u(2);
    let d0 = e(tr.b.shift_right_logical(u, None, addr, two))?;
    for size in [1u32, 2, 4, 8, 12, 16] {
        let ks = tr.u(size);
        let at = e(tr.b.i_equal(bt, None, bytes, ks))?;
        let at = e(tr.b.logical_and(bt, None, valid, at))?;
        let dw = dws;
        tr.guarded(at, &mut |tr| {
            if size >= 4 {
                store_dwords(tr, var, addr, &dw[..(size / 4) as usize])?;
                mark_dwords(tr, r, d0, size / 4)
            } else {
                store_bytes(tr, var, addr, dw[0], size)?;
                mark_bytes(tr, r, addr, size)
            }
        })?;
    }
    Ok(())
}

/// Applies V# DST_SEL to formatted-load results.
/// `FORMAT_RT`: the `n` outputs of a formatted load of the format the V#
/// names when the program runs, decoded through `rt_format_entry`'s table:
/// each output takes the component its DST_SEL names (word 3 bits 0-11: 0
/// zero, 1 one, 4-7 component X-W, else its own), loads the dword holding
/// it and converts it by the format's class. A format outside the table
/// reads zero, as FORMAT_INVALID does.
fn load_formatted_rt<H: EmissionHook>(tr: &mut T<'_, H>, var: Word, addr: Word, n: usize) -> R<[Word; 4]> {
    let Some((w3, table)) = decisions::rt_load(&mut tr.emission, None, tr.rt_word3.zip(tr.fmt_table)) else { return Err("a run-time format access without its V# or table".into()) };
    let (u, f32t, bt) = (tr.t.u32, tr.t.f32, tr.t.bool_);
    let c = |tr: &mut T<'_, H>, v: u32| tr.u(v);
    let (k12, k7f) = (c(tr, 12), c(tr, 0x7F));
    let id = e(tr.b.shift_right_logical(u, None, w3, k12))?;
    let id = e(tr.b.bitwise_and(u, None, id, k7f))?;
    let pt = tr.b.type_pointer(None, StorageClass::Private, u);
    let p = e(tr.b.access_chain(pt, None, table, [id]))?;
    let ent = e(tr.b.load(u, None, p, None, []))?;
    let (k63, k7, k24, k31, k5, k3, k4, z) = (c(tr, 63), c(tr, 7), c(tr, 24), c(tr, 31), c(tr, 5), c(tr, 3), c(tr, 4), c(tr, 0));
    let class = e(tr.b.shift_right_logical(u, None, ent, k24))?;
    let class = e(tr.b.bitwise_and(u, None, class, k7))?;
    let valid = e(tr.b.shift_right_logical(u, None, ent, k31))?;
    let valid = e(tr.b.i_not_equal(bt, None, valid, z))?;
    let is = |tr: &mut T<'_, H>, k: u32| -> R<Word> {
        let kk = tr.u(k);
        e(tr.b.i_equal(bt, None, class, kk))
    };
    let (one_f, one_i) = (c(tr, 1.0f32.to_bits()), c(tr, 1));
    // The class's traits: signed (SNORM, SSCALED, SINT), normalized (UNORM,
    // SNORM), integer (UINT, SINT), float.
    let cl: Vec<Word> = (0..7).map(|k| is(tr, k)).collect::<R<_>>()?;
    let any = |tr: &mut T<'_, H>, ks: &[usize]| -> R<Word> {
        let mut x = cl[ks[0]];
        for &k in &ks[1..] {
            x = e(tr.b.logical_or(bt, None, x, cl[k]))?;
        }
        Ok(x)
    };
    let signed = any(tr, &[1, 3, 5])?;
    let norm = any(tr, &[0, 1])?;
    let int_class = any(tr, &[4, 5])?;
    let float_class = cl[6];
    let one = e(tr.b.select(u, None, int_class, one_i, one_f))?;
    // Widths and their offsets.
    let mut w = [z; 4];
    let mut o = [z; 4];
    for k in 0..4 {
        let sh = c(tr, 6 * k as u32);
        let x = e(tr.b.shift_right_logical(u, None, ent, sh))?;
        w[k] = e(tr.b.bitwise_and(u, None, x, k63))?;
        if k > 0 {
            o[k] = e(tr.b.i_add(u, None, o[k - 1], w[k - 1]))?;
        }
    }
    let mut out = [z; 4];
    for (k, slot) in out.iter_mut().enumerate().take(n) {
        let sh = c(tr, 3 * k as u32);
        let sel = e(tr.b.shift_right_logical(u, None, w3, sh))?;
        let sel = e(tr.b.bitwise_and(u, None, sel, k7))?;
        // The source component: sel 4-7 names X-W, other values this one.
        let named = e(tr.b.u_greater_than_equal(bt, None, sel, k4))?;
        let m4 = e(tr.b.i_sub(u, None, sel, k4))?;
        let kk = c(tr, k as u32);
        let comp = e(tr.b.select(u, None, named, m4, kk))?;
        let (mut wc, mut oc) = (w[0], o[0]);
        for j in 1..4 {
            let kj = c(tr, j as u32);
            let at = e(tr.b.i_equal(bt, None, comp, kj))?;
            wc = e(tr.b.select(u, None, at, w[j], wc))?;
            oc = e(tr.b.select(u, None, at, o[j], oc))?;
        }
        // Its dword (the table keeps components inside one; the first
        // from the element's byte address, a 1- or 2-byte element in its
        // low bits) and bits.
        let di = e(tr.b.shift_right_logical(u, None, oc, k5))?;
        let four = c(tr, 4);
        let dbytes = e(tr.b.i_mul(u, None, di, four))?;
        let a = e(tr.b.i_add(u, None, addr, dbytes))?;
        let dw = load_bytes(tr, var, a, 4)?;
        let bit = e(tr.b.bitwise_and(u, None, oc, k31))?;
        let raw = e(tr.b.bit_field_u_extract(u, None, dw, bit, wc))?;
        // (Sign-extended in a u32: the base's type; ConvertSToF reads it
        // as signed.)
        let sxu = e(tr.b.bit_field_s_extract(u, None, dw, bit, wc))?;
        let xi = e(tr.b.select(u, None, signed, sxu, raw))?;
        let fu = e(tr.b.convert_u_to_f(f32t, None, raw))?;
        let fs = e(tr.b.convert_s_to_f(f32t, None, sxu))?;
        let xf = e(tr.b.select(f32t, None, signed, fs, fu))?;
        // Normalized: over 2^w - 1 (2^(w-1) - 1 signed; w 32 kept in
        // range), SNORM's -2^(w-1) clamped to -1.
        let k32 = c(tr, 32);
        let full = e(tr.b.u_greater_than_equal(bt, None, wc, k32))?;
        let one_u = c(tr, 1);
        let p2 = e(tr.b.shift_left_logical(u, None, one_u, wc))?;
        let maxu = e(tr.b.i_sub(u, None, p2, one_u))?;
        let all = c(tr, u32::MAX);
        let maxu = e(tr.b.select(u, None, full, all, maxu))?;
        let maxs = e(tr.b.shift_right_logical(u, None, maxu, one_u))?;
        let scale = e(tr.b.select(u, None, signed, maxs, maxu))?;
        let scale = e(tr.b.convert_u_to_f(f32t, None, scale))?;
        let nf = e(tr.b.f_div(f32t, None, xf, scale))?;
        let m1 = tr.f(-1.0);
        let nf = tr.glsl2(f32t, GLOp::FMax, nf, m1)?;
        // FLOAT: 16 or 32 bits (the table has no other width).
        let k16 = c(tr, 16);
        let half = e(tr.b.i_equal(bt, None, wc, k16))?;
        let h = tr.glsl1(tr.t.v2f, GLOp::UnpackHalf2x16, raw)?;
        let h = e(tr.b.composite_extract(f32t, None, h, [0]))?;
        let hu = tr.to_u(h)?;
        let flt = e(tr.b.select(u, None, half, hu, raw))?;
        let nf = tr.to_u(nf)?;
        let xf = tr.to_u(xf)?;
        let v = e(tr.b.select(u, None, norm, nf, xf))?;
        let v = e(tr.b.select(u, None, int_class, xi, v))?;
        let v = e(tr.b.select(u, None, float_class, flt, v))?;
        // An absent component: 0, the fourth one.
        let absent = e(tr.b.i_equal(bt, None, wc, z))?;
        let w_comp = e(tr.b.i_equal(bt, None, comp, k3))?;
        let dflt = e(tr.b.select(u, None, w_comp, one, z))?;
        let v = e(tr.b.select(u, None, absent, dflt, v))?;
        let v = e(tr.b.select(u, None, valid, v, z))?;
        // DST_SEL 0 and 1.
        let is1 = e(tr.b.i_equal(bt, None, sel, one_u))?;
        let v = e(tr.b.select(u, None, is1, one, v))?;
        let is0 = e(tr.b.i_equal(bt, None, sel, z))?;
        *slot = e(tr.b.select(u, None, is0, z, v))?;
    }
    Ok(out)
}

fn apply_dst_sel<H: EmissionHook>(tr: &mut T<'_, H>, v: [Word; 4], dst_sel: u16, float: bool) -> [Word; 4] {
    let one = if float { tr.u(1.0f32.to_bits()) } else { tr.u(1) };
    let z = tr.u(0);
    let mut out = v;
    for (c, o) in out.iter_mut().enumerate() {
        let sel = (dst_sel >> (c * 3)) & 7;
        *o = match sel {
            0 => z,
            1 => one,
            4..=7 => v[(sel - 4) as usize],
            _ => v[c],
        };
    }
    out
}

fn atomic_op<H: EmissionHook>(tr: &mut T<'_, H>, op: &str, p: Word, scope: spirv::Scope, v: Word, cmp: Option<Word>) -> R<Option<Word>> {
    let u = tr.t.u32;
    atomic_op_in(tr, u, op, p, scope, v, cmp)
}

/// [`atomic_op`] on a pointer to `u` (a 32-bit integer type, signed or not).
fn atomic_op_in<H: EmissionHook>(tr: &mut T<'_, H>, u: Word, op: &str, p: Word, scope: spirv::Scope, v: Word, cmp: Option<Word>) -> R<Option<Word>> {
    atomic_op_kind(tr, u, checks::atomic(op), p, scope, v, cmp)
}

fn atomic_op_kind<H: EmissionHook>(tr: &mut T<'_, H>, u: Word, op: Option<checks::Atomic>, p: Word, scope: spirv::Scope, v: Word, cmp: Option<Word>) -> R<Option<Word>> {
    use checks::Atomic::*;
    let scope = tr.u(scope as u32);
    let sem = tr.u(0);
    let Some(op) = op else { return Ok(None); };
    Ok(Some(match op {
        Swap => e(tr.b.atomic_exchange(u, None, p, scope, sem, v))?,
        CompareSwap => {
            let c = cmp.unwrap_or(v);
            e(tr.b.atomic_compare_exchange(u, None, p, scope, sem, sem, v, c))?
        }
        Add => e(tr.b.atomic_i_add(u, None, p, scope, sem, v))?,
        Sub => e(tr.b.atomic_i_sub(u, None, p, scope, sem, v))?,
        SMin => e(tr.b.atomic_s_min(u, None, p, scope, sem, v))?,
        UMin => e(tr.b.atomic_u_min(u, None, p, scope, sem, v))?,
        SMax => e(tr.b.atomic_s_max(u, None, p, scope, sem, v))?,
        UMax => e(tr.b.atomic_u_max(u, None, p, scope, sem, v))?,
        And => e(tr.b.atomic_and(u, None, p, scope, sem, v))?,
        Or => e(tr.b.atomic_or(u, None, p, scope, sem, v))?,
        Xor => e(tr.b.atomic_xor(u, None, p, scope, sem, v))?,
    }))
}

/// Byte address (relative to the binding) of a MUBUF/MTBUF access.
fn buffer_addr<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, r: usize) -> R<Word> {
    if tr.swz_side {
        return buffer_addr_swz(tr, ins, r);
    }
    let u = tr.t.u32;
    let mut addr = tr.u(ins.buf_offset());
    let mut vreg = ins.buf_vaddr() as u32;
    let mut in_range = None;
    let rt = tr.rt_vsharp.filter(|v| v.r == r);
    if ins.buf_idxen() {
        let idx = tr.vreg(vreg)?;
        vreg += 1;
        let st = match rt {
            Some(v) => v.stride,
            None => tr.res_info(r, 1)?,
        };
        let m = e(tr.b.i_mul(u, None, idx, st))?;
        addr = e(tr.b.i_add(u, None, addr, m))?;
        // Structured buffers check the index before scaling it (an index at
        // or beyond NUM_RECORDS reads 0): titles store flags in the high
        // bits of indices, and the 32-bit product could wrap back into the
        // bound range.
        let limit = match rt {
            Some(v) => v.limit,
            None => tr.res_info(r, 3)?,
        };
        let ok = e(tr.b.u_less_than(tr.t.bool_, None, idx, limit))?;
        tr.buf_index_ok = Some(ok);
        in_range = Some(ok);
    }
    if ins.buf_offen() {
        let off = tr.vreg(vreg)?;
        addr = e(tr.b.i_add(u, None, addr, off))?;
    }
    let so = tr.operand(ins, ins.buf_soffset())?;
    addr = e(tr.b.i_add(u, None, addr, so))?;
    // A GPU-resolved resource's offsets are from its V#'s base.
    let bias = match rt {
        Some(v) => v.bias,
        None => tr.res_info(r, 0)?,
    };
    let addr = e(tr.b.i_add(u, None, addr, bias))?;
    match in_range {
        // Beyond every bound range: robust access reads 0, drops writes.
        Some(ok) => {
            let out = tr.u(0xFFFF_FFF0);
            e(tr.b.select(u, None, ok, addr, out))
        }
        None => Ok(addr),
    }
}

/// The address of a MUBUF/MTBUF access for the lanes whose V# is swizzled or adds the thread id (the kind word's `ADDR_SWIZZLED`,
/// `ADDR_ADD_TID`; `swz_branch`): the virtual offset, and in `tr.swz` where the dwords of the offset space lie in the bound range.
///
/// RDNA 2 ISA 8.1.5, "Swizzled Buffer Addressing": `Index = (inst_idxen ? vgpr_index : 0) + (const_add_tid_enable ? thread_id[5:0] : 0)`,
/// `Offset = (inst_offen ? vgpr_offset : 0) + inst_offset`, `index_msb = index / const_index_stride`, `index_lsb = index % const_index_stride`,
/// `offset_msb = offset / element_size`, `offset_lsb = offset % element_size`, `buffer_offset = (index_msb * const_stride + offset_msb *
/// element_size) * const_index_stride + index_lsb * element_size + offset_lsb`, `Final Address = const_base + sgpr_offset + buffer_offset`
/// ("Remember that the "sgpr_offset" is not a part of the "offset" term"), with `element_size` "fixed at 4 bytes" (8.1.5) and the index stride
/// 8, 16, 32 or 64 (Table 37). So the byte of dword `j = offset / 4` of the access is at `sgpr_offset + (index_msb * stride) * IS + 4 * index_lsb +
/// 4 * IS * j`: `p0` and `mult = 4 * IS` of the `Swz`, the virtual offset being `Offset`. A lane whose start is not dword aligned is out of
/// range ("Swizzled addressing also requires Dword-aligned accesses", 8.1.5): it reads 0 and drops its write.
///
/// A V# with ADD_TID and no SWIZZLE_ENABLE is "else linear (stride * index + offset)" (Table 37) with the thread id in the index ("Add thread ID to
/// the index ... when true", Table 33): the virtual offset is the whole linear address and the layout is `p0` 0, `mult` 4. The index is checked
/// against the V#'s index limit (Table 35: `index >= NumRecords` is out of range, OOB_SELECT 0 and 1) and, for OOB_SELECT 0 (`ADDR_OFFSET_CHECKED`),
/// the offset against the stride (`offset >= stride`); the bytes past what the draw or dispatch bound are the funnel's (`addr_ref`).
///
/// Cost per access: about 25 integer instructions (two selects between the layouts, a 64-bit multiply, the index and offset checks) and the
/// funnel's 64-bit address of each dword (a multiply-add and a compare); nothing for a lane that is not swizzled (`swz_branch`).
fn buffer_addr_swz<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, r: usize) -> R<Word> {
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let kind = *decisions::swz_kind(&mut tr.emission, Some(ins.pc), tr.addr_kinds.get(&r)).ok_or("a swizzled access of a resource without its address entry")?;
    let z = tr.u(0);
    let test = |tr: &mut T<'_, H>, m: u32| -> R<Word> {
        let k = tr.u(m);
        let x = e(tr.b.bitwise_and(u, None, kind, k))?;
        e(tr.b.i_not_equal(b, None, x, z))
    };
    let sw = test(tr, super::ADDR_SWIZZLED)?;
    let tid = test(tr, super::ADDR_ADD_TID)?;
    let oc = test(tr, super::ADDR_OFFSET_CHECKED)?;
    let ek = test(tr, super::ADDR_OFFSET_END_CHECKED)?;
    // The lane's layout is one of the kind word's: swizzled or ADD_TID (the layouts below), or neither (the plain linear address as it was).
    let any = test(tr, super::ADDR_SWIZZLED | super::ADDR_ADD_TID)?;
    let plain = e(tr.b.logical_not(b, None, any))?;
    let mut vreg = ins.buf_vaddr() as u32;
    let idx_v = if ins.buf_idxen() {
        let i = tr.vreg(vreg)?;
        vreg += 1;
        i
    } else {
        z
    };
    let lane = tr.lane()?;
    let tid_v = e(tr.b.select(u, None, tid, lane, z))?;
    let idx = e(tr.b.i_add(u, None, idx_v, tid_v))?;
    let mut off = tr.u(ins.buf_offset());
    if ins.buf_offen() {
        let o = tr.vreg(vreg)?;
        off = e(tr.b.i_add(u, None, off, o))?;
    }
    let stride = tr.res_info(r, 1)?;
    let limit = tr.res_info(r, 3)?;
    let bias = tr.res_info(r, 0)?;
    let soff = tr.operand(ins, ins.buf_soffset())?;
    // OOB_SELECT 3 (`ADDR_OFFSET_END_CHECKED`): a swizzled, strided V# checks its index and `offset + payload > stride` (rule A); any other
    // checks `offset + payload > NumRecords` only (rule B: no index check; `limit` holds NumRecords). The end check is made per dword below
    // (`addr_ref`, ISA Table 35 note 4), with `end_lim` and `end_adj`.
    let stride_nz = e(tr.b.i_not_equal(b, None, stride, z))?;
    let rule_a = e(tr.b.logical_and(b, None, sw, stride_nz))?;
    let not_a = e(tr.b.logical_not(b, None, rule_a))?;
    let rule_b = e(tr.b.logical_and(b, None, ek, not_a))?;
    let idx_lt = e(tr.b.u_less_than(b, None, idx, limit))?;
    let idx_ok = e(tr.b.logical_or(b, None, idx_lt, rule_b))?;
    let off_in = e(tr.b.u_less_than(b, None, off, stride))?;
    let not_oc = e(tr.b.logical_not(b, None, oc))?;
    let off_ok = e(tr.b.logical_or(b, None, not_oc, off_in))?;
    let checks = e(tr.b.logical_and(b, None, idx_ok, off_ok))?;
    // A plain lane's only check is the structured access's index (`buffer_addr`), none for an access without an index.
    let ord_ok = if ins.buf_idxen() { Some(idx_ok) } else { None };
    let tru = tr.bool_c(true);
    let lane_ok = match ord_ok {
        Some(ok) => e(tr.b.select(b, None, any, checks, ok))?,
        None => e(tr.b.select(b, None, any, checks, tru))?,
    };
    tr.buf_index_ok = Some(lane_ok);
    // The swizzled layout (64-bit: the sum is not wrapped).
    let k2 = tr.u(2);
    let k3 = tr.u(3);
    let code = e(tr.b.shift_right_logical(u, None, kind, k2))?;
    let code = e(tr.b.bitwise_and(u, None, code, k3))?;
    let sh = e(tr.b.i_add(u, None, code, k3))?;
    let one = tr.u(1);
    let is = e(tr.b.shift_left_logical(u, None, one, sh))?;
    let is_m1 = e(tr.b.i_sub(u, None, is, one))?;
    let (idx64, stride64) = (e(tr.b.u_convert(u64t, None, idx))?, e(tr.b.u_convert(u64t, None, stride))?);
    let sh64 = e(tr.b.u_convert(u64t, None, sh))?;
    let msb = e(tr.b.shift_right_logical(u64t, None, idx64, sh64))?;
    let rec = e(tr.b.i_mul(u64t, None, msb, stride64))?;
    let rec = e(tr.b.shift_left_logical(u64t, None, rec, sh64))?;
    let lsb = e(tr.b.bitwise_and(u, None, idx, is_m1))?;
    let lsb = e(tr.b.shift_left_logical(u, None, lsb, k2))?;
    let lsb64 = e(tr.b.u_convert(u64t, None, lsb))?;
    let (soff64, bias64) = (e(tr.b.u_convert(u64t, None, soff))?, e(tr.b.u_convert(u64t, None, bias))?);
    let p_sw = e(tr.b.i_add(u64t, None, rec, lsb64))?;
    let p_sw = e(tr.b.i_add(u64t, None, p_sw, soff64))?;
    let p_sw = e(tr.b.i_add(u64t, None, p_sw, bias64))?;
    // The linear layout (the existing address, 32 bits: `buffer_addr`).
    let m = e(tr.b.i_mul(u, None, idx, stride))?;
    let lin = e(tr.b.i_add(u, None, off, m))?;
    let lin = e(tr.b.i_add(u, None, lin, soff))?;
    let lin = e(tr.b.i_add(u, None, lin, bias))?;
    // A plain lane's structured access past the index limit is beyond every bound range (`buffer_addr`).
    let lin = match ord_ok {
        Some(ok) => {
            let bad = e(tr.b.logical_not(b, None, ok))?;
            let past = e(tr.b.logical_and(b, None, plain, bad))?;
            let out = tr.u(0xFFFF_FFF0);
            e(tr.b.select(u, None, past, out, lin))?
        }
        None => lin,
    };
    let virt = e(tr.b.select(u, None, sw, off, lin))?;
    let z64 = tr.u64c(0);
    let p0 = e(tr.b.select(u64t, None, sw, p_sw, z64))?;
    let k4 = tr.u(4);
    let mult_sw = e(tr.b.shift_left_logical(u, None, k4, sh))?;
    let mult = e(tr.b.select(u, None, sw, mult_sw, k4))?;
    let low = e(tr.b.u_convert(u, None, p_sw))?;
    let low = e(tr.b.bitwise_and(u, None, low, k3))?;
    let aligned_ = e(tr.b.i_equal(b, None, low, z))?;
    let not_sw = e(tr.b.logical_not(b, None, sw))?;
    let aligned_ = e(tr.b.logical_or(b, None, not_sw, aligned_))?;
    let ok_ = e(tr.b.logical_and(b, None, checks, aligned_))?;
    let ok_ = e(tr.b.select(b, None, any, ok_, tru))?;
    // The step of one virtual dword in bytes and its shift: the lane's own, or the byte as given for a plain lane.
    let one64 = tr.u64c(1);
    let mult64 = e(tr.b.u_convert(u64t, None, mult))?;
    let mult64 = e(tr.b.select(u64t, None, any, mult64, one64))?;
    let vsh = e(tr.b.select(u, None, any, k2, z))?;
    let (_, range) = *decisions::swz_range(&mut tr.emission, Some(ins.pc), tr.addr_vals.get(&r)).ok_or("a swizzled access of a resource without its address")?;
    let range64 = e(tr.b.u_convert(u64t, None, range))?;
    // The end check's limit on the `Offset` term: the stride (rule A) or NumRecords less the SGPR offset (rule B, saturating); none (the
    // largest value) for a lane without `ADDR_OFFSET_END_CHECKED`. An ADD_TID linear lane's virtual offset is its whole address, whose part
    // besides `Offset` is `lin - off`.
    let (stride64, limit64) = (e(tr.b.u_convert(u64t, None, stride))?, e(tr.b.u_convert(u64t, None, limit))?);
    let have = e(tr.b.u_greater_than_equal(b, None, limit64, soff64))?;
    let left = e(tr.b.i_sub(u64t, None, limit64, soff64))?;
    let z64b = tr.u64c(0);
    let left = e(tr.b.select(u64t, None, have, left, z64b))?;
    let lim_b = e(tr.b.select(u64t, None, rule_a, stride64, left))?;
    let top = tr.u64c(u64::MAX);
    let end_lim = e(tr.b.select(u64t, None, ek, lim_b, top))?;
    let not_sw_b = e(tr.b.logical_not(b, None, sw))?;
    let adj_lane = e(tr.b.logical_and(b, None, ek, not_sw_b))?;
    let adj = e(tr.b.i_sub(u, None, lin, off))?;
    let end_adj = e(tr.b.select(u, None, adj_lane, adj, z))?;
    tr.swz = Some(super::Swz { r, p0, mult, ok: ok_, uni: Some(super::SwzUni { vsh, mult64, range64, plain, end_lim, end_adj }) });
    Ok(virt)
}

/// Emits `body` once for the instruction of address-mode resource `r`, with the address of whatever layout the resource's V# has when
/// the command runs (the address entry's kind word: `ADDR_SWIZZLED`, `ADDR_ADD_TID`, or neither): `buffer_addr_swz` selects the layout
/// by the word, as the raw formatted route does (`raw_texel_position`), so there is no second copy of the access body for the swizzled
/// lanes (round 9 had one: about 47,000 sites of 149 words in the vertex stages). A resource not read by address has no word and is
/// translated as it was. A vector access is made only by the lanes that are plain (`SwzUni::plain`).
///
/// Cost per access, for every lane: the kind word's tests and about 40 integer instructions of the two layouts' addresses (one word,
/// uniform across the command) and, per dword, a shift by the lane's own amount and a 64-bit multiply-add; the plain lane reads where it
/// read before.
fn swz_branch<H: EmissionHook>(tr: &mut T<'_, H>, r: usize, body: &mut dyn FnMut(&mut T<'_, H>) -> R<()>) -> R<()> {
    if !tr.addr_kinds.contains_key(&r) {
        return body(tr);
    }
    tr.swz_side = true;
    let res = body(tr);
    tr.swz_side = false;
    tr.swz = None;
    tr.buf_index_ok = None;
    res
}

pub fn buffer<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst) -> R<()> {
    // A tessellation program's access of the engine's ring (`Plan::rings`): no V#, the ring's base and the access's offsets.
    if let Some(acc) = tr.plan.rings.get(&ins.pc).cloned() {
        return super::tess::ring_access(tr, ins, &acc);
    }
    let name = ins.name().unwrap_or("");
    let Some((r, _)) = decisions::buffer_resource(&mut tr.emission, Some(ins.pc), tr.plan, ins) else { return Err(format!("{:#x}: buffer op without resource", ins.pc)) };
    if !decisions::buffer_flags(&mut tr.emission, Some(ins.pc), ins) {
        tr.warn(format!("{:#x}: buffer lds/tfe unsupported", ins.pc));
    }
    if name.starts_with("buffer_gl") {
        return Ok(()); // cache invalidations
    }
    let var = tr.buffers[&r];
    if matches!(tr.spec.resources.get(r), Some(ResSpec::Buffer { format: super::FORMAT_NATIVE, .. })) && name.contains("_format_") {
        let unpacked = tr.fmt_plan.as_ref().and_then(|p| p.unpacked.iter().find(|u| u.pc == ins.pc)).copied();
        if let Some(u) = unpacked {
            return swz_branch(tr, r, &mut |tr| native_unpacked(tr, ins, r, var, u));
        }
        return native_formatted(tr, ins, r);
    }
    if gpu_resolved(tr, r) {
        let v = rt_vsharp(tr, r, ins.buf_srsrc() as u32)?;
        check_rt_base(tr, v)?;
        tr.rt_vsharp = Some(v);
        return buffer_tail(tr, ins, name, r, var);
    }
    swz_branch(tr, r, &mut |tr| buffer_tail(tr, ins, name, r, var))
}

/// The rest of `buffer`: the address and the access, for the layout `tr.swz_side` names.
fn buffer_tail<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, name: &str, r: usize, var: Word) -> R<()> {
    let addr = buffer_addr(tr, ins, r)?;
    let (vfmt, dst_sel) = match tr.spec.resources.get(r) {
        Some(ResSpec::Buffer { format, dst_sel }) => (*format as u16, *dst_sel),
        _ => (0, 0xFAC), // identity swizzle
    };
    let fmt = if ins.enc == Enc::Mtbuf { ins.mtbuf_format() as u16 } else { vfmt };
    // (`FORMAT_RT`: the V#'s word 3 names the format when the program runs.)
    if fmt == super::FORMAT_RT as u16 {
        tr.rt_word3 = Some(tr.sreg(ins.buf_srsrc() as u32 + 3)?);
    }
    let res = mem_access(tr, ins, name.trim_start_matches('t'), r, var, addr, fmt, dst_sel);
    tr.rt_vsharp = None;
    tr.rt_word3 = None;
    tr.buf_index_ok = None;
    res
}

/// An MTBUF load whose own format has a standard unpack (`fmtplan::unpack_of`): the element's dwords are loaded by device address with
/// the translator's own bounds rule (`buffer_addr`, `load_dwords`), then the one SPIR-V unpack instruction of that format makes the
/// components (GLSL.std.450 `UnpackUnorm4x8`, `UnpackSnorm4x8`, `UnpackUnorm2x16`, `UnpackSnorm2x16`, `UnpackHalf2x16`; 32-bit
/// components are the dwords). A component the format lacks is 0, 0, 0 and 1 (1.0 for a float-valued format), as a buffer format load
/// gives. The V#'s DST_SEL is not applied (the draw refuses a swizzle that is not the identity for the components taken).
fn native_unpacked<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, r: usize, var: Word, u: super::fmtplan::UnpackFetch) -> R<()> {
    use super::fmtplan::Unpack;
    let addr = buffer_addr(tr, ins, r)?;
    let dws = load_dwords(tr, var, addr, u.unpack.dwords(), true)?;
    let (f, v2f, v4f) = (tr.t.f32, tr.t.v2f, tr.t.v4f);
    let mut comps: Vec<Word> = Vec::with_capacity(4);
    let mut push_vec = |tr: &mut T<'_, H>, v: Word, ty: Word, n: u32| -> R<()> {
        let _ = ty;
        for k in 0..n {
            let c = e(tr.b.composite_extract(f, None, v, [k]))?;
            comps.push(tr.to_u(c)?);
        }
        Ok(())
    };
    match u.unpack {
        Unpack::Unorm8x4 => {
            let v = tr.glsl1(v4f, GLOp::UnpackUnorm4x8, dws[0])?;
            push_vec(tr, v, v4f, 4)?;
        }
        Unpack::Snorm8x4 => {
            let v = tr.glsl1(v4f, GLOp::UnpackSnorm4x8, dws[0])?;
            push_vec(tr, v, v4f, 4)?;
        }
        Unpack::Unorm16 { .. } | Unpack::Snorm16 { .. } | Unpack::Half16 { .. } => {
            let op = match u.unpack {
                Unpack::Unorm16 { .. } => GLOp::UnpackUnorm2x16,
                Unpack::Snorm16 { .. } => GLOp::UnpackSnorm2x16,
                _ => GLOp::UnpackHalf2x16,
            };
            for &dw in &dws {
                let v = tr.glsl1(v2f, op, dw)?;
                push_vec(tr, v, v2f, 2)?;
            }
        }
        Unpack::Raw32 { .. } => comps.extend(dws.iter().copied()),
    }
    let one = if u.unpack.float() { tr.u(1.0f32.to_bits()) } else { tr.u(1) };
    let zero = tr.u(0);
    let vd = ins.vdst() as u32;
    for k in 0..u.comps as usize {
        let x = comps.get(k).copied().unwrap_or(if k == 3 { one } else { zero });
        tr.set_vreg(vd + k as u32, x)?;
    }
    Ok(())
}

/// A formatted access of a `FORMAT_NATIVE` resource (`fmtplan`): the card's own unit converts, the shader only moves the
/// converted components between the unit and the registers.
///
/// * A vertex attribute load: the components of the input variable the draw's vertex input state feeds (Vulkan: "Fetching Vertex
///   Input Attribute": a format with fewer components than the variable gives 0, 0, 0 and 1 for the missing ones, as a buffer
///   format load does for the components its format lacks).
fn native_formatted<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, r: usize) -> R<()> {
    // (A V# can have vertex attribute loads and texel buffer accesses: each access is one or the other, by its own plan row.)
    // An attribute past the device's vertex input Locations has no input variable (`Spec::vertex_input_limit`): only the raw side reads it.
    let past_limit = tr.spec.vertex_input_limit.is_some_and(|limit| tr.fmt_plan.as_ref().is_some_and(|p| p.attrs.iter().any(|a| a.pc == ins.pc && a.past(limit))));
    if let Some(ir) = tr.texel.get(&r).copied().filter(|_| !tr.attr_vars.contains_key(&ins.pc) && !past_limit) {
        // A format the card offers no texel buffer for, for the use (the draw or dispatch found it: `fmtbuf::texel_view`), is read and
        // written as a raw buffer by device address, with the format's own unpack and pack (`raw_texel_access`): the bind block's
        // `FMT_RAW` bit says so. One uniform branch per access; the other side is the access as it was (a view of the table).
        if tr.spec.addresses && tr.spec.bindless && ir.bind.is_some() {
            let bind = ir.bind.unwrap();
            let word = tr.sgpr_data(bind + 1)?;
            let flag = tr.u(super::FMT_RAW);
            let raw = e(tr.b.bitwise_and(tr.t.u32, None, word, flag))?;
            let z = tr.u(0);
            let is_raw = e(tr.b.i_not_equal(tr.t.bool_, None, raw, z))?;
            let (merge, b_raw, b_view) = (tr.b.id(), tr.b.id(), tr.b.id());
            ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
            ok(tr.b.branch_conditional(is_raw, b_raw, b_view, []))?;
            e(tr.b.begin_block(Some(b_raw)))?;
            raw_texel_access(tr, ins, r, word)?;
            ok(tr.b.branch(merge))?;
            e(tr.b.begin_block(Some(b_view)))?;
            native_texel(tr, ins, r, ir)?;
            ok(tr.b.branch(merge))?;
            e(tr.b.begin_block(Some(merge)))?;
            return Ok(());
        }
        return native_texel(tr, ins, r, ir);
    }
    if !decisions::attr_var(&mut tr.emission, Some(ins.pc), tr.attr_vars.contains_key(&ins.pc), past_limit) {
        return Err(format!("{:#x}: formatted access of resource {r} has no vertex attribute", ins.pc));
    }
    let acc = decisions::attr_plan(&mut tr.emission, Some(ins.pc), tr.fmt_plan.as_ref().and_then(|p| p.attrs.iter().find(|a| a.pc == ins.pc)).copied()).ok_or("an attribute without its plan")?;
    if past_limit {
        // No input variable: the element is read by device address, the one side (the draw gives the resource `FMT_RAW`: `vtxin::of_stage`
        // takes every resource with such an attribute raw, or refuses the draw by name). No branch on the bind word.
        let at = super::bind_info_offset(tr.plan) + super::BIND_INFO_DWORDS * r as u32 + 1;
        let word = tr.sgpr_data(at)?;
        return raw_access(tr, ins, r, word, &RawAcc { store: false, comps: acc.comps, idxen: true, offset: acc.offset, dynamic: false, own_format: acc.own_format });
    }
    // A vertex fetch the card's vertex input unit cannot serve (a limit of Vulkan's vertex input, a format with no vertex buffer feature, a
    // class the code does not use the value as, an id that reaches before the V#'s range: `vtxin`) is pulled by device address, as a native
    // engine pulls vertices: the bind block's `FMT_RAW` bit says so, chosen per resource by the draw, as a texel buffer's is. The element is
    // the one the instruction's own index register names at the instruction's byte offset (the register holds the game's own id plus its
    // user word), read by the raw route's byte position (`raw_access`). One uniform branch per attribute load; the other side is the load as
    // it was (the input variable the vertex input state feeds).
    if tr.spec.addresses && tr.spec.bindless {
        let at = super::bind_info_offset(tr.plan) + super::BIND_INFO_DWORDS * r as u32 + 1;
        let word = tr.sgpr_data(at)?;
        let flag = tr.u(super::FMT_RAW);
        let raw = e(tr.b.bitwise_and(tr.t.u32, None, word, flag))?;
        let z = tr.u(0);
        let is_raw = e(tr.b.i_not_equal(tr.t.bool_, None, raw, z))?;
        let (merge, b_raw, b_unit) = (tr.b.id(), tr.b.id(), tr.b.id());
        ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
        ok(tr.b.branch_conditional(is_raw, b_raw, b_unit, []))?;
        e(tr.b.begin_block(Some(b_raw)))?;
        raw_access(tr, ins, r, word, &RawAcc { store: false, comps: acc.comps, idxen: true, offset: acc.offset, dynamic: false, own_format: acc.own_format })?;
        ok(tr.b.branch(merge))?;
        e(tr.b.begin_block(Some(b_unit)))?;
        unit_attribute(tr, ins, r, &acc)?;
        ok(tr.b.branch(merge))?;
        e(tr.b.begin_block(Some(merge)))?;
        return Ok(());
    }
    unit_attribute(tr, ins, r, &acc)
}

/// A vertex attribute load through the input variable the draw's vertex input state feeds (the card's vertex input unit converts).
fn unit_attribute<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, r: usize, acc: &super::fmtplan::AttrFetch) -> R<()> {
    let (var, vty) = tr.attr_vars[&ins.pc];
    let acc = *acc;
    // A class the code does not say: the float, sint or uint input by the class word of the resource's bind block (0, 1, 2; another
    // value takes the float one), as a texel buffer's variable is. One uniform switch; each path is the load of that class's input.
    if let Some([sint, uint]) = tr.attr_alts.get(&ins.pc).copied() {
        let at = super::bind_info_offset(tr.plan) + super::BIND_INFO_DWORDS * r as u32 + 1;
        let class = tr.sgpr_data(at)?;
        let mask = tr.u(0x7);
        let class = e(tr.b.bitwise_and(tr.t.u32, None, class, mask))?;
        let (merge, b_float, b_sint, b_uint) = (tr.b.id(), tr.b.id(), tr.b.id(), tr.b.id());
        ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
        ok(tr.b.switch(class, b_float, [(Operand::LiteralBit32(1), b_sint), (Operand::LiteralBit32(2), b_uint)]))?;
        for (block, (var, vty)) in [(b_float, (var, vty)), (b_sint, sint), (b_uint, uint)] {
            e(tr.b.begin_block(Some(block)))?;
            attribute_load(tr, ins, r, &acc, var, vty)?;
            ok(tr.b.branch(merge))?;
        }
        e(tr.b.begin_block(Some(merge)))?;
        return Ok(());
    }
    attribute_load(tr, ins, r, &acc, var, vty)
}

/// A formatted access of a texel buffer resource through a view of the bindless table (`texel_access`), in the variable of the
/// class the resource's bind block names when the code gave none.
fn native_texel<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, r: usize, ir: super::ImageRes) -> R<()> {
    let row = tr.fmt_plan.as_ref().and_then(|p| p.texels.iter().find(|a| a.pc == ins.pc)).copied();
    // A class the code does not say: the float, sint or uint variable by the class dword the draw wrote in the resource's bind
    // block (0, 1, 2; another value takes the float one). One uniform switch per instruction, the path that runs is the instruction
    // translated for that class, as a resource of that class would have it.
    if let Some([sint, uint]) = tr.texel_alts.get(&r).copied() {
        // (The plain form has no bind block; its class word is the resource's own info block's, never run.)
        let at = ir.bind.map_or(tr.res_info + super::RES_INFO_DWORDS * r as u32 + super::IMAGE_CLASS_INFO, |b| b + 1);
        let word = tr.sgpr_data(at)?;
        // (Bits 0 to 2: the class code, bit 3 `FMT_RAW`; the word's upper bits are the V#'s swizzle, `FMT_SWIZZLE_SHIFT`.)
        let mask = tr.u(0x7);
        let class = e(tr.b.bitwise_and(tr.t.u32, None, word, mask))?;
        // Only share work within one compute load. The three arrays of one V# use
        // the same descriptor index and bind word. The raw path is outside this code.
        let first = texel_info(tr, ins, ir, row)?;
        let shared = match ir.bind {
            Some(bind) if tr.spec.stage == Stage::Compute && !first.acc.store && sint.bind == ir.bind && uint.bind == ir.bind => {
                let (coord, inr) = texel_coord(tr, ins, r, &first.acc, Some(word))?;
                Some((coord, inr, tr.sgpr_data(bind)?))
            }
            _ => None,
        };
        let (merge, b_float, b_sint, b_uint) = (tr.b.id(), tr.b.id(), tr.b.id(), tr.b.id());
        ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
        ok(tr.b.switch(class, b_float, [(Operand::LiteralBit32(1), b_sint), (Operand::LiteralBit32(2), b_uint)]))?;
        let mut incoming = [(0, 0); 3];
        for (slot, (block, variant)) in incoming.iter_mut().zip([(b_float, ir), (b_sint, sint), (b_uint, uint)]) {
            e(tr.b.begin_block(Some(block)))?;
            let info = if block == b_float { first } else { texel_info(tr, ins, variant, row)? };
            if let Some((coord, _, idx)) = shared {
                let image = texel_image(tr, variant, Some(idx))?;
                let texel = texel_read(tr, variant, info.res_ty, image, coord)?;
                let bits = if info.res_ty == tr.t.v4u { texel } else { e(tr.b.bitcast(tr.t.v4u, None, texel))? };
                *slot = (bits, block);
            } else {
                texel_access(tr, ins, r, variant, info)?;
            }
            ok(tr.b.branch(merge))?;
        }
        e(tr.b.begin_block(Some(merge)))?;
        if let Some((_, inr, _)) = shared {
            // No floating point conversions. The default arm, including unknown class
            // codes, supplies float bits for SEL_1 even for an out-of-range read.
            let texel = e(tr.b.phi(tr.t.v4u, None, incoming))?;
            let (u, zero) = (tr.t.u32, tr.u(0));
            let (swz, one) = if first.acc.own_format.is_none() {
                let (f, i) = (tr.u(1.0f32.to_bits()), tr.u(1));
                let one = e(tr.b.phi(u, None, [(f, b_float), (i, b_sint), (i, b_uint)]))?;
                (Some(swizzle_of_word(tr, word)?), one)
            } else {
                (None, zero)
            };
            let mut bits = [zero; 4];
            for (k, slot) in bits.iter_mut().enumerate() {
                let c = e(tr.b.composite_extract(u, None, texel, [k as u32]))?;
                *slot = e(tr.b.select(u, None, inr, c, zero))?;
            }
            return set_components(tr, ins.vdst() as u32, &bits, first.acc.comps as usize, swz, one, Some(inr), None);
        }
        return Ok(());
    }
    let info = texel_info(tr, ins, ir, row)?;
    texel_access(tr, ins, r, ir, info)
}

/// The load of one vertex attribute from its input variable `var` of type `vty`.
fn attribute_load<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, r: usize, acc: &super::fmtplan::AttrFetch, var: Word, vty: Word) -> R<()> {
    let past_index = name_unchecked_attribute(tr, ins, r, acc)?;
    let n = acc.comps as usize;
    let val = e(tr.b.load(vty, None, var, None, []))?;
    let scalar = if vty == tr.t.v4f { tr.t.f32 } else if vty == tr.t.v4i { tr.t.i32 } else { tr.t.u32 };
    let mut bits = [tr.u(0); 4];
    for (k, slot) in bits.iter_mut().enumerate() {
        let c = e(tr.b.composite_extract(scalar, None, val, [k as u32]))?;
        *slot = tr.to_u(c)?;
        // (A lane of a V# that does not check the byte offset whose index the V#'s own check puts out of range reads 0 there as on the
        // console, whatever the binding holds behind it; the DST_SEL's constants below still stand, RDNA2 ISA 8.1, Table 35, note 1.)
        if let Some(past) = past_index {
            let z = tr.u(0);
            *slot = e(tr.b.select(tr.t.u32, None, past, z, *slot))?;
        }
    }
    let one = if vty == tr.t.v4f { tr.u(1.0f32.to_bits()) } else { tr.u(1) };
    // The V#'s DST_SEL, where the draw gave one (MTBUF: the identity, RDNA 2 ISA Table 31). An sRGB V#'s value is the UNORM unit's, decoded
    // with the swizzle (`FMT_SRGB_BIT`, the same one branch: the plain path is the load as it was); an access with a format of its own
    // is never one.
    let swz = if acc.own_format.is_some() { None } else { fmt_swizzle_word(tr, r)? };
    let srgb = if acc.own_format.is_none() && vty == tr.t.v4f && tr.spec.bindless {
        let at = super::bind_info_offset(tr.plan) + super::BIND_INFO_DWORDS * r as u32 + 1;
        let w = tr.sgpr_data(at)?;
        let sh = tr.u(super::FMT_SRGB_BIT);
        Some(e(tr.b.shift_right_logical(tr.t.u32, None, w, sh))?)
    } else {
        None
    };
    set_components(tr, ins.vdst() as u32, &bits, n, swz, one, None, srgb)
}

/// The V# swizzle word of formatted resource `r` (`FMT_SWIZZLE_SHIFT`, the bind block's dword 1), when the program has a bind block.
fn fmt_swizzle_word<H: EmissionHook>(tr: &mut T<'_, H>, r: usize) -> R<Option<Word>> {
    if !tr.spec.bindless {
        return Ok(None);
    }
    let at = super::bind_info_offset(tr.plan) + super::BIND_INFO_DWORDS * r as u32 + 1;
    let w = tr.sgpr_data(at)?;
    Ok(Some(swizzle_of_word(tr, w)?))
}

/// The swizzle field (`FMT_SWIZZLE_SHIFT`, `FMT_SWIZZLE_MASK`) of a bind block word.
fn swizzle_of_word<H: EmissionHook>(tr: &mut T<'_, H>, w: Word) -> R<Word> {
    let (sh, mask) = (tr.u(super::FMT_SWIZZLE_SHIFT), tr.u(super::FMT_SWIZZLE_MASK));
    let x = e(tr.b.shift_right_logical(tr.t.u32, None, w, sh))?;
    e(tr.b.bitwise_and(tr.t.u32, None, x, mask))
}

/// The `n` components a formatted load takes, from the unit's four (`bits`: raw 32-bit words), into the registers from `vd`: as they
/// are, or (`swz`: the V#'s DST_SEL xor the identity, not 0) selected by DST_SEL (RDNA 2 ISA, Table 37: 0 the constant 0, 1 the constant
/// `one`, 4 to 7 the unit's R, G, B, A; `valid`: false reads 0 in every component). One uniform branch on the word; the plain side is the load as it was.
fn set_components<H: EmissionHook>(tr: &mut T<'_, H>, vd: u32, bits: &[Word; 4], n: usize, swz: Option<Word>, one: Word, valid: Option<Word>, srgb: Option<Word>) -> R<()> {
    // (`srgb`: 1 where the first three components are an sRGB V#'s UNORM values to decode, else 0; it is in the one test of the plain path.)
    if swz.is_none() && srgb.is_none() {
        for k in 0..n {
            tr.set_vreg(vd + k as u32, bits[k])?;
        }
        return Ok(());
    }
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let zero = tr.u(0);
    let swz = swz.unwrap_or(zero);
    let plain = match srgb {
        Some(flag) => {
            let any = e(tr.b.bitwise_or(u, None, swz, flag))?;
            e(tr.b.i_equal(b, None, any, zero))?
        }
        None => e(tr.b.i_equal(b, None, swz, zero))?,
    };
    let (merge, b_plain, b_swz) = (tr.b.id(), tr.b.id(), tr.b.id());
    ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(plain, b_plain, b_swz, []))?;
    e(tr.b.begin_block(Some(b_plain)))?;
    for k in 0..n {
        tr.set_vreg(vd + k as u32, bits[k])?;
    }
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(b_swz)))?;
    // The sRGB transfer function of R, G and B (Khronos Data Format Specification, "sRGB transfer functions"; alpha is linear).
    let mut dec = *bits;
    if let Some(flag) = srgb {
        let on = e(tr.b.i_not_equal(b, None, flag, zero))?;
        for k in 0..3 {
            let c = tr.to_f(bits[k])?;
            let l = srgb_to_linear(tr, c)?;
            let d = tr.to_u(l)?;
            dec[k] = e(tr.b.select(u, None, on, d, bits[k]))?;
        }
    }
    let bits = &dec;
    let ident = tr.u(super::FMT_IDENTITY_SEL);
    let sel = e(tr.b.bitwise_xor(u, None, swz, ident))?;
    let v4 = e(tr.b.composite_construct(tr.t.v4u, None, *bits))?;
    let (one_i, four, three, seven) = (tr.u(1), tr.u(4), tr.u(3), tr.u(7));
    for k in 0..n {
        let sh = tr.u(3 * k as u32);
        let s = e(tr.b.shift_right_logical(u, None, sel, sh))?;
        let s = e(tr.b.bitwise_and(u, None, s, seven))?;
        let constant = e(tr.b.u_less_than(b, None, s, four))?;
        let is_one = e(tr.b.i_equal(b, None, s, one_i))?;
        let cv = e(tr.b.select(u, None, is_one, one, zero))?;
        let at = e(tr.b.bitwise_and(u, None, s, three))?;
        let dynv = e(tr.b.vector_extract_dynamic(u, None, v4, at))?;
        // (An access past the range reads 0, "except for components with V#.dst_sel = SEL_1 that return 1": RDNA 2 ISA, Table 35, note 1.)
        let dynv = match valid {
            Some(v) => e(tr.b.select(u, None, v, dynv, zero))?,
            None => dynv,
        };
        let c = e(tr.b.select(u, None, constant, cv, dynv))?;
        tr.set_vreg(vd + k as u32, c)?;
    }
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(merge)))?;
    Ok(())
}

// --- the raw texel buffer's pack and unpack: small helpers over 32-bit words ---

fn r_add<H: EmissionHook>(tr: &mut T<'_, H>, a: Word, b: Word) -> R<Word> {
    e(tr.b.i_add(tr.t.u32, None, a, b))
}
fn r_sub<H: EmissionHook>(tr: &mut T<'_, H>, a: Word, b: Word) -> R<Word> {
    e(tr.b.i_sub(tr.t.u32, None, a, b))
}
fn r_mul<H: EmissionHook>(tr: &mut T<'_, H>, a: Word, b: Word) -> R<Word> {
    e(tr.b.i_mul(tr.t.u32, None, a, b))
}
fn r_shl<H: EmissionHook>(tr: &mut T<'_, H>, a: Word, b: Word) -> R<Word> {
    e(tr.b.shift_left_logical(tr.t.u32, None, a, b))
}
fn r_shr<H: EmissionHook>(tr: &mut T<'_, H>, a: Word, b: Word) -> R<Word> {
    e(tr.b.shift_right_logical(tr.t.u32, None, a, b))
}
fn r_and<H: EmissionHook>(tr: &mut T<'_, H>, a: Word, b: Word) -> R<Word> {
    e(tr.b.bitwise_and(tr.t.u32, None, a, b))
}
fn r_or<H: EmissionHook>(tr: &mut T<'_, H>, a: Word, b: Word) -> R<Word> {
    e(tr.b.bitwise_or(tr.t.u32, None, a, b))
}
fn r_eq<H: EmissionHook>(tr: &mut T<'_, H>, a: Word, b: Word) -> R<Word> {
    e(tr.b.i_equal(tr.t.bool_, None, a, b))
}
fn r_lt<H: EmissionHook>(tr: &mut T<'_, H>, a: Word, b: Word) -> R<Word> {
    e(tr.b.u_less_than(tr.t.bool_, None, a, b))
}
fn r_gt<H: EmissionHook>(tr: &mut T<'_, H>, a: Word, b: Word) -> R<Word> {
    e(tr.b.u_greater_than(tr.t.bool_, None, a, b))
}
fn r_sel<H: EmissionHook>(tr: &mut T<'_, H>, c: Word, a: Word, b: Word) -> R<Word> {
    e(tr.b.select(tr.t.u32, None, c, a, b))
}
fn r_self<H: EmissionHook>(tr: &mut T<'_, H>, c: Word, a: Word, b: Word) -> R<Word> {
    e(tr.b.select(tr.t.f32, None, c, a, b))
}
/// `1 << n` less one (the low `n` bits), for `n` of 0 to 31.
fn r_low_bits<H: EmissionHook>(tr: &mut T<'_, H>, n: Word) -> R<Word> {
    let one = tr.u(1);
    let x = r_shl(tr, one, n)?;
    r_sub(tr, x, one)
}

/// The 32-bit operations of the raw texel buffer's conversions (`small_float_decode` to `raw_encode`), so that the one body of each
/// conversion is both what the shader runs (`T`) and what the unit tests evaluate (`eval::Ev`, values in Rust). A bool is a `W` too.
pub(super) trait Alu {
    type W: Copy;
    fn a_u(&mut self, v: u32) -> Self::W;
    fn a_f(&mut self, v: f32) -> Self::W;
    fn a_add(&mut self, x: Self::W, y: Self::W) -> R<Self::W>;
    fn a_sub(&mut self, x: Self::W, y: Self::W) -> R<Self::W>;
    fn a_shl(&mut self, x: Self::W, y: Self::W) -> R<Self::W>;
    fn a_shr(&mut self, x: Self::W, y: Self::W) -> R<Self::W>;
    fn a_sar(&mut self, x: Self::W, y: Self::W) -> R<Self::W>;
    fn a_and(&mut self, x: Self::W, y: Self::W) -> R<Self::W>;
    fn a_or(&mut self, x: Self::W, y: Self::W) -> R<Self::W>;
    fn a_eq(&mut self, x: Self::W, y: Self::W) -> R<Self::W>;
    fn a_ne(&mut self, x: Self::W, y: Self::W) -> R<Self::W>;
    fn a_lt(&mut self, x: Self::W, y: Self::W) -> R<Self::W>;
    fn a_gt(&mut self, x: Self::W, y: Self::W) -> R<Self::W>;
    fn a_ge(&mut self, x: Self::W, y: Self::W) -> R<Self::W>;
    fn a_lor(&mut self, x: Self::W, y: Self::W) -> R<Self::W>;
    fn a_land(&mut self, x: Self::W, y: Self::W) -> R<Self::W>;
    /// `c ? x : y` of two 32-bit integers / of two floats.
    fn a_sel(&mut self, c: Self::W, x: Self::W, y: Self::W) -> R<Self::W>;
    fn a_self(&mut self, c: Self::W, x: Self::W, y: Self::W) -> R<Self::W>;
    /// `then(self)` when `c` holds, else `other`: a structured branch (the shader's `OpSelectionMerge` and `OpBranchConditional`, the result an
    /// `OpPhi`), so the work of `then` is not run by an invocation whose `c` is false. `then` is straight arithmetic of its captured values.
    fn a_when(&mut self, c: Self::W, then: &mut dyn FnMut(&mut Self) -> R<Self::W>, other: Self::W) -> R<Self::W>;
    /// The float of the integer's bits / the integer of the float's bits.
    fn a_bitf(&mut self, x: Self::W) -> R<Self::W>;
    fn a_bitu(&mut self, x: Self::W) -> R<Self::W>;
    /// The float of an unsigned integer / of the integer's bits as a signed one; the unsigned integer of a float / the bits of the signed
    /// one (OpConvertFToU, OpConvertFToS).
    fn a_u2f(&mut self, x: Self::W) -> R<Self::W>;
    fn a_s2f(&mut self, x: Self::W) -> R<Self::W>;
    fn a_f2u(&mut self, x: Self::W) -> R<Self::W>;
    fn a_f2s(&mut self, x: Self::W) -> R<Self::W>;
    /// `x >= y` of two floats (ordered: false for a NaN).
    fn a_fge(&mut self, x: Self::W, y: Self::W) -> R<Self::W>;
    /// Whether the float `x` is a NaN, from its bits (`alu::nan_bits`: a driver free to assume no NaNs may fold `OpIsNan`).
    fn a_isnan(&mut self, x: Self::W) -> R<Self::W>;
    fn a_fmul(&mut self, x: Self::W, y: Self::W) -> R<Self::W>;
    fn a_fdiv(&mut self, x: Self::W, y: Self::W) -> R<Self::W>;
    fn a_fmax(&mut self, x: Self::W, y: Self::W) -> R<Self::W>;
    /// GLSL.std.450 `NClamp`.
    fn a_nclamp(&mut self, x: Self::W, lo: Self::W, hi: Self::W) -> R<Self::W>;
    fn a_round_even(&mut self, x: Self::W) -> R<Self::W>;
    /// The low half of `UnpackHalf2x16` as a float; the low 16 bits of `PackHalf2x16(vec2(x, 0))`.
    fn a_unpack_half(&mut self, x: Self::W) -> R<Self::W>;
    fn a_pack_half(&mut self, x: Self::W) -> R<Self::W>;
    fn a_umin(&mut self, x: Self::W, y: Self::W) -> R<Self::W>;
}

impl<H: EmissionHook> Alu for T<'_, H> {
    type W = Word;
    fn a_u(&mut self, v: u32) -> Word {
        self.u(v)
    }
    fn a_f(&mut self, v: f32) -> Word {
        self.f(v)
    }
    fn a_add(&mut self, x: Word, y: Word) -> R<Word> {
        e(self.b.i_add(self.t.u32, None, x, y))
    }
    fn a_sub(&mut self, x: Word, y: Word) -> R<Word> {
        e(self.b.i_sub(self.t.u32, None, x, y))
    }
    fn a_shl(&mut self, x: Word, y: Word) -> R<Word> {
        e(self.b.shift_left_logical(self.t.u32, None, x, y))
    }
    fn a_shr(&mut self, x: Word, y: Word) -> R<Word> {
        e(self.b.shift_right_logical(self.t.u32, None, x, y))
    }
    fn a_sar(&mut self, x: Word, y: Word) -> R<Word> {
        e(self.b.shift_right_arithmetic(self.t.u32, None, x, y))
    }
    fn a_and(&mut self, x: Word, y: Word) -> R<Word> {
        e(self.b.bitwise_and(self.t.u32, None, x, y))
    }
    fn a_or(&mut self, x: Word, y: Word) -> R<Word> {
        e(self.b.bitwise_or(self.t.u32, None, x, y))
    }
    fn a_eq(&mut self, x: Word, y: Word) -> R<Word> {
        e(self.b.i_equal(self.t.bool_, None, x, y))
    }
    fn a_ne(&mut self, x: Word, y: Word) -> R<Word> {
        e(self.b.i_not_equal(self.t.bool_, None, x, y))
    }
    fn a_lt(&mut self, x: Word, y: Word) -> R<Word> {
        e(self.b.u_less_than(self.t.bool_, None, x, y))
    }
    fn a_gt(&mut self, x: Word, y: Word) -> R<Word> {
        e(self.b.u_greater_than(self.t.bool_, None, x, y))
    }
    fn a_ge(&mut self, x: Word, y: Word) -> R<Word> {
        e(self.b.u_greater_than_equal(self.t.bool_, None, x, y))
    }
    fn a_lor(&mut self, x: Word, y: Word) -> R<Word> {
        e(self.b.logical_or(self.t.bool_, None, x, y))
    }
    fn a_land(&mut self, x: Word, y: Word) -> R<Word> {
        e(self.b.logical_and(self.t.bool_, None, x, y))
    }
    fn a_sel(&mut self, c: Word, x: Word, y: Word) -> R<Word> {
        e(self.b.select(self.t.u32, None, c, x, y))
    }
    fn a_self(&mut self, c: Word, x: Word, y: Word) -> R<Word> {
        e(self.b.select(self.t.f32, None, c, x, y))
    }
    fn a_when(&mut self, c: Word, then: &mut dyn FnMut(&mut Self) -> R<Word>, other: Word) -> R<Word> {
        let head = self.current_label()?;
        let (merge, body) = (self.b.id(), self.b.id());
        ok(self.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
        ok(self.b.branch_conditional(c, body, merge, []))?;
        e(self.b.begin_block(Some(body)))?;
        let v = then(self)?;
        // (The phi names the block `then` ends in, as the branch above it names the one it began in.)
        let end = self.current_label()?;
        ok(self.b.branch(merge))?;
        e(self.b.begin_block(Some(merge)))?;
        e(self.b.phi(self.t.u32, None, [(v, end), (other, head)]))
    }
    fn a_bitf(&mut self, x: Word) -> R<Word> {
        e(self.b.bitcast(self.t.f32, None, x))
    }
    fn a_bitu(&mut self, x: Word) -> R<Word> {
        e(self.b.bitcast(self.t.u32, None, x))
    }
    fn a_u2f(&mut self, x: Word) -> R<Word> {
        e(self.b.convert_u_to_f(self.t.f32, None, x))
    }
    fn a_s2f(&mut self, x: Word) -> R<Word> {
        let i = e(self.b.bitcast(self.t.i32, None, x))?;
        e(self.b.convert_s_to_f(self.t.f32, None, i))
    }
    fn a_f2u(&mut self, x: Word) -> R<Word> {
        e(self.b.convert_f_to_u(self.t.u32, None, x))
    }
    fn a_f2s(&mut self, x: Word) -> R<Word> {
        let i = e(self.b.convert_f_to_s(self.t.i32, None, x))?;
        e(self.b.bitcast(self.t.u32, None, i))
    }
    fn a_fge(&mut self, x: Word, y: Word) -> R<Word> {
        e(self.b.f_ord_greater_than_equal(self.t.bool_, None, x, y))
    }
    fn a_isnan(&mut self, x: Word) -> R<Word> {
        super::alu::nan_bits(self, x)
    }
    fn a_fmul(&mut self, x: Word, y: Word) -> R<Word> {
        e(self.b.f_mul(self.t.f32, None, x, y))
    }
    fn a_fdiv(&mut self, x: Word, y: Word) -> R<Word> {
        e(self.b.f_div(self.t.f32, None, x, y))
    }
    fn a_fmax(&mut self, x: Word, y: Word) -> R<Word> {
        self.glsl2(self.t.f32, GLOp::FMax, x, y)
    }
    fn a_nclamp(&mut self, x: Word, lo: Word, hi: Word) -> R<Word> {
        self.glsl3(self.t.f32, GLOp::NClamp, x, lo, hi)
    }
    fn a_round_even(&mut self, x: Word) -> R<Word> {
        self.glsl1(self.t.f32, GLOp::RoundEven, x)
    }
    fn a_unpack_half(&mut self, x: Word) -> R<Word> {
        let v = self.glsl1(self.t.v2f, GLOp::UnpackHalf2x16, x)?;
        e(self.b.composite_extract(self.t.f32, None, v, [0]))
    }
    fn a_pack_half(&mut self, x: Word) -> R<Word> {
        let z = self.f(0.0);
        let v = e(self.b.composite_construct(self.t.v2f, None, [x, z]))?;
        let p = self.glsl1(self.t.u32, GLOp::PackHalf2x16, v)?;
        let m = self.u(0xFFFF);
        e(self.b.bitwise_and(self.t.u32, None, p, m))
    }
    fn a_umin(&mut self, x: Word, y: Word) -> R<Word> {
        self.glsl2(self.t.u32, GLOp::UMin, x, y)
    }
}

/// `1 << n` less one (the low `n` bits), for `n` of 0 to 31.
fn a_low_bits<A: Alu>(a: &mut A, n: A::W) -> R<A::W> {
    let one = a.a_u(1);
    let x = a.a_shl(one, n)?;
    a.a_sub(x, one)
}

/// The value of an unsigned 11 or 10-bit floating-point number of `mb + 5` bits (`mb` the mantissa bits, 6 or 5; any other value of `mb`
/// gives a value nobody reads), as a 32-bit float. Khronos Data Format Specification, 10.2 and 10.3: a 5-bit exponent E and a mantissa M of
/// `mb` bits; V = 0 for E = 0 and M = 0, `2^-14 * M / 2^mb` for E = 0 and M not 0, `2^(E-15) * (1 + M / 2^mb)` for 0 < E < 31, infinity
/// for E = 31 and M = 0, NaN for E = 31 and M not 0. (A normal value is the binary32 with exponent E + 112 and the mantissa M left
/// aligned; E = 31 is the binary32 infinity or NaN with the same M.)
pub(super) fn small_float_decode<A: Alu>(a: &mut A, raw: A::W, mb: A::W) -> R<A::W> {
    let ex = a.a_shr(raw, mb)?;
    let low = a_low_bits(a, mb)?;
    let m = a.a_and(raw, low)?;
    let k23 = a.a_u(23);
    let ms = a.a_sub(k23, mb)?;
    let mant = a.a_shl(m, ms)?;
    let (k112, k255, k31, zero) = (a.a_u(112), a.a_u(255), a.a_u(31), a.a_u(0));
    let e112 = a.a_add(ex, k112)?;
    let is31 = a.a_eq(ex, k31)?;
    let e32 = a.a_sel(is31, k255, e112)?;
    let eb = a.a_shl(e32, k23)?;
    let nb = a.a_or(eb, mant)?;
    let normal = a.a_bitf(nb)?;
    // The denormal range: M * 2^(-14 - mb).
    let k113 = a.a_u(113);
    let sb = a.a_sub(k113, mb)?;
    let sbits = a.a_shl(sb, k23)?;
    let scale = a.a_bitf(sbits)?;
    let mf = a.a_u2f(m)?;
    let dn = a.a_fmul(mf, scale)?;
    let is0 = a.a_eq(ex, zero)?;
    a.a_self(is0, dn, normal)
}

/// The unsigned 11 or 10-bit floating-point number (`small_float_decode`) of the float bits `vbits`, in `mb + 5` bits. Vulkan,
/// "Floating-Point Format Conversions": "For unsigned destination formats any negative values are converted to zero. Positive infinity
/// is converted to positive infinity; negative infinity is converted to negative infinity in signed formats and to zero in unsigned
/// formats; and any NaN is converted to a NaN", finite values between two representable ones are rounded to one of them (here to
/// nearest, ties to even) and one larger than any representable finite value "may be rounded either to the closest representable
/// finite value or to the appropriately signed infinity" (here the largest finite value).
pub(super) fn small_float_encode<A: Alu>(a: &mut A, vbits: A::W, mb: A::W) -> R<A::W> {
    let (k23, k31, zero, one) = (a.a_u(23), a.a_u(31), a.a_u(0), a.a_u(1));
    let absm = a.a_u(0x7FFF_FFFF);
    let abs = a.a_and(vbits, absm)?;
    let sign = a.a_shr(vbits, k31)?;
    let neg = a.a_ne(sign, zero)?;
    let inf_bits = a.a_u(0x7F80_0000);
    let isnan = a.a_gt(abs, inf_bits)?;
    let isinf = a.a_eq(abs, inf_bits)?;
    let exp32 = a.a_shr(abs, k23)?;
    let m23 = a.a_u(0x7F_FFFF);
    let mant23 = a.a_and(abs, m23)?;
    // A value of 2^-14 or more: E = exp32 - 112, the mantissa rounded to `mb` bits.
    let shift = a.a_sub(k23, mb)?;
    let m = a.a_shr(mant23, shift)?;
    let rmask = a_low_bits(a, shift)?;
    let rem = a.a_and(mant23, rmask)?;
    let sm1 = a.a_sub(shift, one)?;
    let half = a.a_shl(one, sm1)?;
    let above = a.a_gt(rem, half)?;
    let tie = a.a_eq(rem, half)?;
    let odd = a.a_and(m, one)?;
    let odd = a.a_ne(odd, zero)?;
    let tie_up = a.a_land(tie, odd)?;
    let up = a.a_lor(above, tie_up)?;
    let upn = a.a_sel(up, one, zero)?;
    let k112 = a.a_u(112);
    let e5 = a.a_sub(exp32, k112)?;
    let eshift = a.a_shl(e5, mb)?;
    let n = a.a_add(eshift, m)?;
    let n = a.a_add(n, upn)?;
    let k30 = a.a_u(30);
    let e30 = a.a_shl(k30, mb)?;
    let mlow = a_low_bits(a, mb)?;
    let maxfin = a.a_or(e30, mlow)?;
    let k143 = a.a_u(143);
    let too_big = a.a_ge(exp32, k143)?;
    let n_norm = a.a_umin(n, maxfin)?;
    let n_norm = a.a_sel(too_big, maxfin, n_norm)?;
    // A value below 2^-14: M = value * 2^(14 + mb), to nearest even (M = 2^mb is the smallest normal number).
    let k113 = a.a_u(113);
    let small = a.a_lt(exp32, k113)?;
    let k141 = a.a_u(141);
    let sb = a.a_add(k141, mb)?;
    let sbits = a.a_shl(sb, k23)?;
    let scale = a.a_bitf(sbits)?;
    let absf = a.a_bitf(abs)?;
    let fz = a.a_f(0.0);
    let absf = a.a_self(small, absf, fz)?;
    let scaled = a.a_fmul(absf, scale)?;
    let scaled = a.a_round_even(scaled)?;
    let n_small = a.a_f2u(scaled)?;
    let n = a.a_sel(small, n_small, n_norm)?;
    let infv = a.a_shl(k31, mb)?;
    let nanm = a.a_sub(mb, one)?;
    let nanm = a.a_shl(one, nanm)?;
    let nanv = a.a_or(infv, nanm)?;
    let r = a.a_sel(isinf, infv, n)?;
    let r = a.a_sel(neg, zero, r)?;
    a.a_sel(isnan, nanv, r)
}

/// `V_CVT_U32_F32` (RDNA 2 ISA, VOP1 opcode 7): "Convert from a single-precision float to an unsigned integer. 1ULP accuracy, out-of-range
/// floating point values (including infinity) saturate. NaN is converted to 0", `D.u = (unsigned)S0.f` (truncation toward zero). The one
/// body of the instruction (`alu.rs`) and of the store of a USCALED component (`raw_encode`). A value below 0 gives 0; 2^32 and above
/// (infinity too) give 0xffffffff (NClamp's bound alone gives 0xffffff00); a NaN gives 0, tested on the source's bits.
pub(super) fn cvt_u32_f32<A: Alu>(a: &mut A, x: A::W) -> R<A::W> {
    let z = a.a_f(0.0);
    let mx = a.a_f(4294967040.0);
    let c = a.a_nclamp(x, z, mx)?;
    let cv = a.a_f2u(c)?;
    let top = a.a_f(4294967296.0);
    let over = a.a_fge(x, top)?;
    let all = a.a_u(u32::MAX);
    let cv = a.a_sel(over, all, cv)?;
    let n = a.a_isnan(x)?;
    let zu = a.a_u(0);
    a.a_sel(n, zu, cv)
}

/// `V_CVT_I32_F32` (RDNA 2 ISA, VOP1 opcode 8): "Convert from a single-precision float to a signed integer. 1ULP accuracy, out-of-range
/// floating point values (including infinity) saturate. NaN is converted to 0". `x` is the value converted (the source itself, or the
/// source rounded by the `v_cvt_rpi_i32_f32` and `v_cvt_flr_i32_f32` forms) and `src` the source whose bits are tested for a NaN. -2^31
/// and below give 0x80000000, 2^31 and above (infinity too) 0x7fffffff (NClamp's bound alone gives 0x7fffff80), a NaN 0 (the D3D rule).
/// The one body of the instructions (`alu.rs`) and of the store of an SSCALED component (`raw_encode`).
pub(super) fn cvt_i32_f32<A: Alu>(a: &mut A, x: A::W, src: A::W) -> R<A::W> {
    let lo = a.a_f(-2147483648.0);
    let hi = a.a_f(2147483520.0);
    let c = a.a_nclamp(x, lo, hi)?;
    let cv = a.a_f2s(c)?;
    let top = a.a_f(2147483648.0);
    let over = a.a_fge(x, top)?;
    let imax = a.a_u(0x7fff_ffff);
    let cv = a.a_sel(over, imax, cv)?;
    let n = a.a_isnan(src)?;
    let z = a.a_u(0);
    a.a_sel(n, z, cv)
}

/// The register value of one component of a raw texel buffer element (`raw`: its `width` bits, zero extended) of number format `kind`
/// (`fmtplan::RawKind`): the 32-bit float or integer bits a buffer format load returns. Vulkan, "Conversion from Normalized
/// Fixed-Point to Floating-Point": unorm `c / (2^b - 1)`, snorm `max(c / (2^(b-1) - 1), -1)`; the scaled formats are the integer converted to
/// a float; the integer ones are the integer, signed ones sign extended; a float one is a half (16 bits), a single (32 bits) or an
/// unsigned 11 or 10-bit float (`small_float_decode`).
pub(super) fn raw_decode<A: Alu>(a: &mut A, raw: A::W, width: A::W, kind: A::W) -> R<A::W> {
    let k32 = a.a_u(32);
    let un = a.a_sub(k32, width)?;
    let all = a.a_u(u32::MAX);
    let mask = a.a_shr(all, un)?;
    let one_u = a.a_u(1);
    let smax = a.a_shr(mask, one_u)?;
    let (maskf, smaxf) = (a.a_u2f(mask)?, a.a_u2f(smax)?);
    let minus_one = a.a_f(-1.0);
    // Sign extended (shift left then arithmetic right by 32 - w).
    let sl = a.a_shl(raw, un)?;
    let sx = a.a_sar(sl, un)?;
    let (rawf, sxf) = (a.a_u2f(raw)?, a.a_s2f(sx)?);
    let unorm = a.a_fdiv(rawf, maskf)?;
    let snorm = a.a_fdiv(sxf, smaxf)?;
    let snorm = a.a_fmax(snorm, minus_one)?;
    let half = a.a_unpack_half(raw)?;
    let single = a.a_bitf(raw)?;
    let k5 = a.a_u(5);
    let mb = a.a_sub(width, k5)?;
    let six = a.a_u(6);
    let mb = a.a_umin(mb, six)?;
    let small = small_float_decode(a, raw, mb)?;
    let is32 = a.a_eq(width, k32)?;
    let k16 = a.a_u(16);
    let is16 = a.a_eq(width, k16)?;
    let float = a.a_self(is16, half, small)?;
    let float = a.a_self(is32, single, float)?;
    let cands = [a.a_bitu(unorm)?, a.a_bitu(snorm)?, a.a_bitu(rawf)?, a.a_bitu(sxf)?, raw, sx, a.a_bitu(float)?];
    let mut v = cands[6];
    for c in (0..6u32).rev() {
        let cc = a.a_u(c);
        let is = a.a_eq(kind, cc)?;
        v = a.a_sel(is, cands[c as usize], v)?;
    }
    Ok(v)
}

/// The `width` low bits of the stored form of one component value `vbits` (the register's 32 bits) of number format `kind`: the
/// inverse of `raw_decode`. Vulkan, "Conversion from Floating-Point to Normalized Fixed-Point": unorm clamps to [0, 1] and takes
/// `f * (2^b - 1)` to the closest integer, snorm clamps to [-1, 1] and takes `f * (2^(b-1) - 1)` to the closest (round to nearest, ties
/// to even; a NaN is taken as 0); a float one is the half (`PackHalf2x16`), the single or the unsigned 11 or 10-bit float
/// (`small_float_encode`); an integer one keeps the low `b` bits of the integer (a value outside the format's range is not defined by
/// Vulkan or the RDNA 2 ISA; every value inside it is exact). A scaled one (USCALED, SSCALED) takes the conversion of the instruction that
/// makes an integer of a float, `cvt_u32_f32` or `cvt_i32_f32` (RDNA 2 ISA, V_CVT_U32_F32 and V_CVT_I32_F32: truncation toward zero, a
/// value out of the 32-bit range saturates, a NaN is 0), then saturates to the component's width (USCALED: `0..2^b - 1`, SSCALED:
/// `-2^(b-1)..2^(b-1) - 1`) and packs as the UINT or SINT twin. Vulkan defines a scaled format only as an integer converted to a float
/// (its vertex input: "Fetching Vertex Input Attribute"), so the store's float to integer rule is the translator's own, best evidence.
pub(super) fn raw_encode<A: Alu>(a: &mut A, vbits: A::W, width: A::W, kind: A::W) -> R<A::W> {
    let k32 = a.a_u(32);
    let un = a.a_sub(k32, width)?;
    let all = a.a_u(u32::MAX);
    let mask = a.a_shr(all, un)?;
    let one_u = a.a_u(1);
    let smax = a.a_shr(mask, one_u)?;
    let (maskf, smaxf) = (a.a_u2f(mask)?, a.a_u2f(smax)?);
    let vf = a.a_bitf(vbits)?;
    let (zf, onef, mone) = (a.a_f(0.0), a.a_f(1.0), a.a_f(-1.0));
    let cu = a.a_nclamp(vf, zf, onef)?;
    let cu = a.a_fmul(cu, maskf)?;
    let cu = a.a_round_even(cu)?;
    let unorm = a.a_f2u(cu)?;
    let cs = a.a_nclamp(vf, mone, onef)?;
    let cs = a.a_fmul(cs, smaxf)?;
    let cs = a.a_round_even(cs)?;
    let snorm = a.a_f2s(cs)?;
    let snorm = a.a_and(snorm, mask)?;
    let int = a.a_and(vbits, mask)?;
    let half = a.a_pack_half(vf)?;
    let k5 = a.a_u(5);
    let mb = a.a_sub(width, k5)?;
    let six = a.a_u(6);
    let mb = a.a_umin(mb, six)?;
    let small = small_float_encode(a, vbits, mb)?;
    let is32 = a.a_eq(width, k32)?;
    let k16 = a.a_u(16);
    let is16 = a.a_eq(width, k16)?;
    let float = a.a_sel(is16, half, small)?;
    let float = a.a_sel(is32, vbits, float)?;
    // The scaled ones (kinds 2 and 3): the float to integer instruction's conversion, then the component's range. About 40 instructions a
    // component, so they are in a branch that a store of any other kind skips: the kind is the bind word's field (read from the command's
    // SGPR data at a constant index, `raw_texel_access`), the same for every invocation of a draw or of a workgroup, so the branch is uniform
    // and costs a store of a kind that is not scaled the shift and compare of the test and the branch itself. (The branch is also right
    // where the word differs between invocations: each takes the value its own word names.) The result is the same in every case.
    let one_k = a.a_u(1);
    let high = a.a_shr(kind, one_k)?;
    let is_scaled = a.a_eq(high, one_k)?;
    let zero_u = a.a_u(0);
    let scaled = a.a_when(
        is_scaled,
        &mut |a| {
            let uscaled = cvt_u32_f32(a, vf)?;
            let uscaled = a.a_umin(uscaled, mask)?;
            let sconv = cvt_i32_f32(a, vf, vf)?;
            let (hi, bias) = (smax, a.a_u(0x8000_0000));
            let zero_u = a.a_u(0);
            let lo = a.a_add(smax, one_u)?;
            let lo = a.a_sub(zero_u, lo)?;
            let (sb, hib, lob) = (a.a_add(sconv, bias)?, a.a_add(hi, bias)?, a.a_add(lo, bias)?);
            let over = a.a_gt(sb, hib)?;
            let under = a.a_lt(sb, lob)?;
            let sscaled = a.a_sel(over, hi, sconv)?;
            let sscaled = a.a_sel(under, lo, sscaled)?;
            let sscaled = a.a_and(sscaled, mask)?;
            let two = a.a_u(2);
            let is_u = a.a_eq(kind, two)?;
            a.a_sel(is_u, uscaled, sscaled)
        },
        zero_u,
    )?;
    let cands = [unorm, snorm, scaled, scaled, int, int, float];
    let mut v = cands[6];
    for c in (0..6u32).rev() {
        let cc = a.a_u(c);
        let is = a.a_eq(kind, cc)?;
        v = a.a_sel(is, cands[c as usize], v)?;
    }
    Ok(v)
}

/// The conversions evaluated on Rust values (the unit tests of the raw texel buffer): the same bodies the shader is built from.
#[cfg(test)]
pub(super) mod eval {
    use super::{Alu, R};

    #[derive(Clone, Copy, Debug)]
    pub enum V {
        U(u32),
        F(f32),
        B(bool),
    }

    pub struct Ev;

    thread_local! {
        static OPS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    }

    /// Counts `n` shader instructions of the conversion being evaluated (one for each operation of the `Alu` trait but the constants; a
    /// structured branch is four: the merge, the conditional branch, the branch to the merge and the phi).
    fn tick(n: u64) {
        OPS.with(|c| c.set(c.get() + n));
    }

    /// The instructions the conversions evaluated on this thread so far have run.
    pub fn ops() -> u64 {
        OPS.with(|c| c.get())
    }

    impl V {
        fn u(self) -> u32 {
            match self {
                V::U(x) => x,
                other => panic!("an integer was expected, not {other:?}"),
            }
        }
        fn f(self) -> f32 {
            match self {
                V::F(x) => x,
                other => panic!("a float was expected, not {other:?}"),
            }
        }
        fn b(self) -> bool {
            match self {
                V::B(x) => x,
                other => panic!("a bool was expected, not {other:?}"),
            }
        }
    }

    /// The half of SPIR-V's `UnpackHalf2x16` the Data Format Specification defines (10.1), and the round to nearest even `PackHalf2x16`
    /// is allowed to be (Vulkan leaves the rounding mode undefined).
    fn half_decode(raw: u32) -> f32 {
        let (s, ex, m) = (raw >> 15 & 1, raw >> 10 & 31, raw & 1023);
        let v = match ex {
            0 => m as f32 * 2f32.powi(-24),
            31 if m == 0 => f32::INFINITY,
            31 => f32::NAN,
            _ => (1.0 + m as f32 / 1024.0) * 2f32.powi(ex as i32 - 15),
        };
        if s == 1 { -v } else { v }
    }

    fn half_encode(v: f32) -> u32 {
        let b = v.to_bits();
        let s = b >> 16 & 0x8000;
        let a = f32::from_bits(b & 0x7FFF_FFFF);
        if a.is_nan() {
            return s | 0x7E00;
        }
        if a >= 65520.0 {
            return s | 0x7C00;
        }
        let ex = if a < 2f32.powi(-14) { -14 } else { a.log2().floor() as i32 };
        let q = 2f32.powi(ex - 10);
        let n = (a / q).round_ties_even() as u32;
        let bits = if a < 2f32.powi(-14) { n } else { (((ex + 15) as u32) << 10) + (n - 1024) };
        s | bits
    }

    impl Alu for Ev {
        type W = V;
        fn a_u(&mut self, v: u32) -> V {
            V::U(v)
        }
        fn a_f(&mut self, v: f32) -> V {
            V::F(v)
        }
        fn a_add(&mut self, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::U(x.u().wrapping_add(y.u())))
        }
        fn a_sub(&mut self, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::U(x.u().wrapping_sub(y.u())))
        }
        fn a_shl(&mut self, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::U(x.u().checked_shl(y.u()).unwrap_or(0)))
        }
        fn a_shr(&mut self, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::U(x.u().checked_shr(y.u()).unwrap_or(0)))
        }
        fn a_sar(&mut self, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::U(((x.u() as i32) >> y.u().min(31)) as u32))
        }
        fn a_and(&mut self, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::U(x.u() & y.u()))
        }
        fn a_or(&mut self, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::U(x.u() | y.u()))
        }
        fn a_eq(&mut self, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::B(x.u() == y.u()))
        }
        fn a_ne(&mut self, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::B(x.u() != y.u()))
        }
        fn a_lt(&mut self, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::B(x.u() < y.u()))
        }
        fn a_gt(&mut self, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::B(x.u() > y.u()))
        }
        fn a_ge(&mut self, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::B(x.u() >= y.u()))
        }
        fn a_lor(&mut self, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::B(x.b() || y.b()))
        }
        fn a_land(&mut self, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::B(x.b() && y.b()))
        }
        fn a_sel(&mut self, c: V, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::U(if c.b() { x.u() } else { y.u() }))
        }
        fn a_self(&mut self, c: V, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::F(if c.b() { x.f() } else { y.f() }))
        }
        fn a_when(&mut self, c: V, then: &mut dyn FnMut(&mut Self) -> R<V>, other: V) -> R<V> {
            // (The branch's own instructions: the selection merge, the conditional branch, the branch to the merge and the phi.)
            tick(4);
            if c.b() {
                then(self)
            } else {
                Ok(other)
            }
        }
        fn a_bitf(&mut self, x: V) -> R<V> {
            tick(1);
            Ok(V::F(f32::from_bits(x.u())))
        }
        fn a_bitu(&mut self, x: V) -> R<V> {
            tick(1);
            Ok(V::U(x.f().to_bits()))
        }
        fn a_u2f(&mut self, x: V) -> R<V> {
            tick(1);
            Ok(V::F(x.u() as f32))
        }
        fn a_s2f(&mut self, x: V) -> R<V> {
            tick(1);
            Ok(V::F(x.u() as i32 as f32))
        }
        fn a_f2u(&mut self, x: V) -> R<V> {
            tick(1);
            Ok(V::U(x.f() as u32))
        }
        fn a_f2s(&mut self, x: V) -> R<V> {
            tick(1);
            Ok(V::U(x.f() as i32 as u32))
        }
        fn a_fge(&mut self, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::B(x.f() >= y.f()))
        }
        fn a_isnan(&mut self, x: V) -> R<V> {
            tick(1);
            Ok(V::B(x.f().is_nan()))
        }
        fn a_fmul(&mut self, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::F(x.f() * y.f()))
        }
        fn a_fdiv(&mut self, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::F(x.f() / y.f()))
        }
        fn a_fmax(&mut self, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::F(x.f().max(y.f())))
        }
        fn a_nclamp(&mut self, x: V, lo: V, hi: V) -> R<V> {
            tick(1);
            let (x, lo, hi) = (x.f(), lo.f(), hi.f());
            let m = if x.is_nan() { lo } else { x.max(lo) };
            Ok(V::F(m.min(hi)))
        }
        fn a_round_even(&mut self, x: V) -> R<V> {
            tick(1);
            Ok(V::F(x.f().round_ties_even()))
        }
        fn a_unpack_half(&mut self, x: V) -> R<V> {
            tick(1);
            Ok(V::F(half_decode(x.u() & 0xFFFF)))
        }
        fn a_pack_half(&mut self, x: V) -> R<V> {
            tick(1);
            Ok(V::U(half_encode(x.f()) & 0xFFFF))
        }
        fn a_umin(&mut self, x: V, y: V) -> R<V> {
            tick(1);
            Ok(V::U(x.u().min(y.u())))
        }
    }

    pub fn decode(raw: u32, width: u32, kind: u32) -> u32 {
        super::raw_decode(&mut Ev, V::U(raw), V::U(width), V::U(kind)).unwrap().u()
    }
    pub fn encode(v: u32, width: u32, kind: u32) -> u32 {
        super::raw_encode(&mut Ev, V::U(v), V::U(width), V::U(kind)).unwrap().u()
    }
    pub fn small_decode(raw: u32, mb: u32) -> f32 {
        super::small_float_decode(&mut Ev, V::U(raw), V::U(mb)).unwrap().f()
    }
    pub fn small_encode(v: u32, mb: u32) -> u32 {
        super::small_float_encode(&mut Ev, V::U(v), V::U(mb)).unwrap().u()
    }
    pub fn half_decode_ref(raw: u32) -> f32 {
        half_decode(raw)
    }
    pub fn half_encode_ref(v: f32) -> u32 {
        half_encode(v)
    }
}

/// Where component `k` of a raw texel buffer element lies in the element, as `(bit offset, width in bits)`: a plain layout (`plain_bits`,
/// the component's size) has them one after the other, a packed one (`fmtplan::RawPacked`) at its own fields (`packed`: the layout is a
/// packed one, `code`: which of the four, `RawPacked`'s code, from `raw_layout`). A component a packed layout lacks gets a field of the
/// last table (its value is the default, the caller selects by the component count).
fn raw_field<H: EmissionHook>(tr: &mut T<'_, H>, k: u32, plain_bits: Word, packed: Word, code: Word) -> R<(Word, Word)> {
    use super::fmtplan::RawPacked;
    let kk = tr.u(k);
    let plain_off = r_mul(tr, kk, plain_bits)?;
    // The field of each table (a component the table lacks reads as the first table's, which the component count masks).
    let field_of = |p: RawPacked| p.field(k as usize).or_else(|| RawPacked::A2_10_10_10.field(k as usize)).unwrap_or((0, 1));
    let (mut po, mut pw) = {
        let (o, w) = field_of(RawPacked::P10_10_10_2);
        (tr.u(o), tr.u(w))
    };
    // (Codes 3, 2, 1 select over the code-4 table that is the start: the code is 1 to 4, `RawPacked::from_code`.)
    for p in [RawPacked::P11_11_10, RawPacked::A2_10_10_10, RawPacked::F10_11_11] {
        let (o, w) = field_of(p);
        let (o, w) = (tr.u(o), tr.u(w));
        let c = tr.u(p as u32);
        let is = r_eq(tr, code, c)?;
        po = r_sel(tr, is, o, po)?;
        pw = r_sel(tr, is, w, pw)?;
    }
    let off = r_sel(tr, packed, po, plain_off)?;
    let width = r_sel(tr, packed, pw, plain_bits)?;
    Ok((off, width))
}

/// A formatted access of a texel buffer resource the card has no texel buffer for (the bind block's `FMT_RAW` bit, `fmtbuf::texel_view`):
/// the element is read or written as a raw buffer by device address, with the format's own unpack or pack, as a native engine does
/// for a typed element the card's texel units do not offer. The element's position and range rule are the ISA's own, by byte
/// (`raw_texel_position`): it lies at `stride * index + offset` bytes of the V#'s range, at any byte. The layout of the format is the bind word's field
/// (`fmtplan::raw_word`, `raw_word_packed`): components (1 to 4), their size (8, 16 or 32 bits) and number format, or a packed layout
/// (10_11_11 unsigned floats, 2_10_10_10 of any integer number format: one dword, the components bit fields of it).
///
/// * A load takes the five dwords from the dword the element starts in (an element of up to 16 bytes at any byte lies in them), takes
///   component `k` from its bit field, which may cross a dword boundary (a 64-bit shift of the two dwords it lies in), and converts it
///   (`raw_decode`). A component the format lacks is 0, 0, 0 and 1 (1.0
///   for a float-valued format), as a texel buffer gives. An element past the range reads 0 in every component.
/// * A store packs the components (`raw_encode`) into the element's bits and writes them, nothing for an element past the range.
///   The element's bits and their mask are placed at its byte (up to five dwords). A dword the element fills (mask all ones) has no other
///   element's bit: a plain dword store (`fmtbuf::texel_view` makes the range's start a multiple of 4). A dword it shares (an element of 8 or
///   16 bits: R8, R8G8, R16, or any element a stride or offset puts off a dword boundary) is written with the atomic AND and OR of
///   `store_masked`, which change only its own bits, so no neighbour another invocation writes is torn.
///
/// Cost: the branch on the word per access; on the raw side five dword loads and about 70 arithmetic instructions per
/// component for a load (the float, normalized and integer conversions are all evaluated and selected: no branch), about 80 and one dword
/// store (or two atomics) per element for a store; nothing on the view side.
fn raw_texel_access<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, r: usize, word: Word) -> R<()> {
    let acc = decisions::raw_plan(&mut tr.emission, Some(ins.pc), tr.fmt_plan.as_ref().and_then(|p| p.texels.iter().find(|a| a.pc == ins.pc)).copied()).ok_or("a texel access without its plan")?;
    raw_access(tr, ins, r, word, &RawAcc { store: acc.store, comps: acc.comps, idxen: acc.idxen, offset: acc.offset, dynamic: acc.dynamic, own_format: acc.own_format })
}

/// The access a raw route serves, from the plan row of a texel buffer access (`fmtplan::TexelAccess`) or of a vertex attribute load
/// (`fmtplan::AttrFetch`: a load, indexed by the id register the code made, with the instruction's constant offset and no register
/// part). The route reads the V#'s own layout, so what the code uses the value as does not matter to it.
#[derive(Clone, Copy)]
struct RawAcc {
    store: bool,
    comps: u8,
    idxen: bool,
    offset: u32,
    dynamic: bool,
    own_format: Option<u16>,
}

fn raw_access<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, r: usize, word: Word, acc: &RawAcc) -> R<()> {
    let res = raw_access_in(tr, ins, r, word, acc);
    // (`raw_texel_position` leaves the swizzled layout of its lanes for the dword accesses of the element.)
    tr.swz = None;
    res
}

fn raw_access_in<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, r: usize, word: Word, acc: &RawAcc) -> R<()> {
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let var = tr.buffers[&r];
    let (ea, inr, below) = raw_texel_position(tr, ins, r, acc)?;
    let two = tr.u(2);
    let k3 = tr.u(3);
    // A V# that does not check the byte offset (the word's `FMT_UNCHECKED`, bit 30; the layout field ends below it): a lane outside what
    // is held names itself, as on the view side.
    name_unchecked_lane(tr, word, inr, below, ea, r)?;
    name_undecided_lane(tr, inr, ea, r)?;
    let dw = r_shr(tr, ea, two)?;
    let vd = ins.vdst() as u32;
    let zero = tr.u(0);
    if acc.store {
        let lay = raw_layout(tr, word)?;
        let RawLayout { comps, packed, plain_bits, kind, .. } = lay;
        let act = tr.active()?;
        let go = e(tr.b.logical_and(b, None, act, inr))?;
        // The element's bits as up to four dwords: component `k` is the field at its bit offset. The V#'s DST_SEL (an access that names its own
        // format has the identity, RDNA 2 ISA Table 31) is the loads' word of the bind block, applied as the loads apply it (`store_sources`): one
        // uniform branch on the word; the plain side is the store as it was (the components the instruction supplies), the other side encodes
        // the four channels the selection gives.
        let mut src = [zero; 4];
        for (k, s) in src.iter_mut().enumerate().take(acc.comps.min(4) as usize) {
            *s = tr.store_vreg(vd + k as u32)?;
        }
        let d = if acc.own_format.is_some() {
            raw_store_fields(tr, &lay, &src, acc.comps as usize)?
        } else {
            let swz = swizzle_of_word(tr, word)?;
            let any = e(tr.b.i_not_equal(b, None, swz, zero))?;
            let (merge, b_swz, b_plain) = (tr.b.id(), tr.b.id(), tr.b.id());
            ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
            ok(tr.b.branch_conditional(any, b_swz, b_plain, []))?;
            e(tr.b.begin_block(Some(b_plain)))?;
            let plain = raw_store_fields(tr, &lay, &src, acc.comps as usize)?;
            let plain_end = tr.current_label()?;
            ok(tr.b.branch(merge))?;
            e(tr.b.begin_block(Some(b_swz)))?;
            let one_bits = raw_one_bits(tr, kind)?;
            let got = store_sources(tr, swz, src, one_bits)?;
            let swizzled = raw_store_fields(tr, &lay, &got, 4)?;
            let swz_end = tr.current_label()?;
            ok(tr.b.branch(merge))?;
            e(tr.b.begin_block(Some(merge)))?;
            let mut d = [zero; 4];
            for (j, o) in d.iter_mut().enumerate() {
                *o = e(tr.b.phi(u, None, [(plain[j], plain_end), (swizzled[j], swz_end)]))?;
            }
            d
        };
        // The element's size in bits (a packed one is one dword).
        let k32 = tr.u(32);
        let k31 = tr.u(31);
        let plain_total = r_mul(tr, comps, plain_bits)?;
        let elem_bits = r_sel(tr, packed, k32, plain_total)?;
        // The element lies at byte position `ea`, so it starts `low` bytes into its first dword and its bits, and the mask of them, move up by
        // `low * 8` and spill into the next dword (the byte-position address of the ISA: `stride * index + offset`, any byte). `placed_d[j]`
        // is the value and `placed_m[j]` the mask of the bits of the element in dword `dw + j` (up to five dwords: 16 bytes at byte 3).
        let low = r_and(tr, ea, k3)?;
        let sh = r_shl(tr, low, k3)?;
        let all = tr.u(u32::MAX);
        let u64t = tr.t.u64;
        let mut placed_d = [zero; 5];
        let mut placed_m = [zero; 5];
        let (mut carry_d, mut carry_m) = (zero, zero);
        for j in 0..4u32 {
            // The bits of the element in its own dword `j`: all 32, the low `elem_bits - 32 * j`, or none.
            let base = tr.u(32 * j);
            let some = r_gt(tr, elem_bits, base)?;
            let rem = r_sub(tr, elem_bits, base)?;
            let rem = r_sel(tr, some, rem, zero)?;
            let n = tr.glsl2(u, GLOp::UMin, rem, k32)?;
            let n31 = tr.glsl2(u, GLOp::UMin, n, k31)?;
            let low_mask = r_low_bits(tr, n31)?;
            let whole = r_eq(tr, n, k32)?;
            let mj = r_sel(tr, whole, all, low_mask)?;
            for (v, placed, carry) in [(d[j as usize], &mut placed_d, &mut carry_d), (mj, &mut placed_m, &mut carry_m)] {
                let wide = e(tr.b.u_convert(u64t, None, v))?;
                let moved = e(tr.b.shift_left_logical(u64t, None, wide, sh))?;
                let lo = e(tr.b.u_convert(u, None, moved))?;
                let up = e(tr.b.shift_right_logical(u64t, None, moved, k32))?;
                let hi = e(tr.b.u_convert(u, None, up))?;
                placed[j as usize] = r_or(tr, lo, *carry)?;
                *carry = hi;
            }
        }
        placed_d[4] = carry_d;
        placed_m[4] = carry_m;
        // A dword the element fills is written by one store (no other element has a bit of it); a dword it shares with a neighbour (a part of
        // an element, or an element a stride puts off a dword boundary) is written with the atomic AND and OR of `store_masked`, which change
        // only the element's own bits, so no neighbour another invocation writes is torn.
        for j in 0..5u32 {
            let jj = tr.u(j);
            let m = placed_m[j as usize];
            let t = placed_d[j as usize];
            let whole = r_eq(tr, m, all)?;
            let any = e(tr.b.i_not_equal(b, None, m, zero))?;
            let not_whole = e(tr.b.logical_not(b, None, whole))?;
            let part = e(tr.b.logical_and(b, None, any, not_whole))?;
            let g_whole = e(tr.b.logical_and(b, None, go, whole))?;
            let g_part = e(tr.b.logical_and(b, None, go, part))?;
            let idx = r_add(tr, dw, jj)?;
            tr.guarded(g_whole, &mut |tr| store_dword(tr, var, idx, t))?;
            let vs = r_and(tr, t, m)?;
            tr.guarded(g_part, &mut |tr| store_masked(tr, var, idx, vs, m))?;
        }
        return Ok(());
    }
    // The five dwords from the element's first (an element of up to 16 bytes at any byte lies in them), one dword access each (an access of
    // `Aligned 4`: the range's base is a multiple of 4 here (`fmtbuf::texel_view`), not necessarily of 16, so no 16-byte vector access, whose
    // alignment the range's own address may not have). The element is in the range when it is entirely, and reads 0 past it.
    // (The dwords name no hole of their own: the element is what the access is, named once above (`name_unchecked_lane`); the dwords past
    // the element's end are read only to fill the five and are not the program's bytes.)
    let ring = tr.ring_push.take();
    let mut dws = Vec::with_capacity(5);
    for j in 0..5u32 {
        let jj = tr.u(j);
        let at = r_add(tr, dw, jj)?;
        let d = load_dword(tr, var, at);
        if d.is_err() {
            tr.ring_push = ring;
        }
        dws.push(d?);
    }
    tr.ring_push = ring;
    // The conversion is the one function of the module (`raw_load_function`): its body is large and every load site calls it.
    let low = r_and(tr, ea, k3)?;
    let f = decisions::raw_load_fn(&mut tr.emission, Some(ins.pc), tr.raw_fn).ok_or("a raw access without the module's raw load function")?;
    let v4u = tr.t.v4u;
    let args = [dws[0], dws[1], dws[2], dws[3], dws[4], low, word];
    let got = e(tr.b.function_call(v4u, None, f, args))?;
    let mut out = [zero; 4];
    for (k, o) in out.iter_mut().enumerate() {
        let c = e(tr.b.composite_extract(u, None, got, [k as u32]))?;
        *o = r_sel(tr, inr, c, zero)?;
    }
    // The constant 1 of DST_SEL: 1.0 for a float-valued format, 1 for an integer one.
    let RawLayout { kind, .. } = raw_layout(tr, word)?;
    let one_bits = raw_one_bits(tr, kind)?;
    let swz = if acc.own_format.is_none() { Some(swizzle_of_word(tr, word)?) } else { None };
    set_components(tr, vd, &out, acc.comps as usize, swz, one_bits, Some(inr), None)
}

/// Share only the arithmetic of frequent raw store widths. Count distinct sites per width:
/// a four-channel instruction uses the same body on both sides of its DST_SEL branch.
pub(super) fn raw_pack_functions<H: EmissionHook>(tr: &mut T<'_, H>, code: &[Inst]) -> R<()> {
    const MIN_SITES: usize = 8;
    // The full format plan is built inside main. Its encoded access decoder already
    // gives the width and own-format flag here, before any function calls are emitted.
    let mut sites = [0usize; 5];
    for a in code.iter().filter_map(super::export_class::encoded_fetch).filter(|a| a.store) {
        let Some(&(r, _)) = tr.plan.inst_res.get(&a.pc) else { continue };
        if matches!(tr.spec.resources.get(r), Some(ResSpec::Buffer { format: super::FORMAT_NATIVE, .. })) {
            let n = a.comps.min(4) as usize;
            sites[n] += 1;
            if n != 4 && a.own_format.is_none() {
                sites[4] += 1;
            }
        }
    }
    for (n, count) in sites.into_iter().enumerate().skip(1) {
        if count < MIN_SITES {
            continue;
        }
        // Pass the caller's decoded layout, including its packed flag. No second decode,
        // address computation, memory access or lane predicate belongs in this function.
        let (u, v) = (tr.t.u32, tr.t.v4u);
        let types = [u, u, u, u, u, tr.t.bool_, u, u, u];
        let ty = tr.b.type_function(v, types);
        let f = e(tr.b.begin_function(v, None, spirv::FunctionControl::DONT_INLINE, ty))?;
        let mut p = [0; 9];
        for (param, ty) in p.iter_mut().zip(types) {
            *param = e(tr.b.function_parameter(ty))?;
        }
        e(tr.b.begin_block(None))?;
        let lay = RawLayout { comps: p[4], packed: p[5], plain_bits: p[6], kind: p[7], code: p[8] };
        let out = raw_store_body(tr, &lay, &[p[0], p[1], p[2], p[3]], n)?;
        let value = e(tr.b.composite_construct(v, None, out))?;
        ok(tr.b.ret_value(value))?;
        ok(tr.b.end_function())?;
        tr.raw_pack[n] = Some(f);
    }
    Ok(())
}

fn raw_store_fields<H: EmissionHook>(tr: &mut T<'_, H>, lay: &RawLayout, src: &[Word; 4], n: usize) -> R<[Word; 4]> {
    let Some(f) = tr.raw_pack[n.min(4)] else { return raw_store_body(tr, lay, src, n) };
    let RawLayout { comps, packed, plain_bits, kind, code } = *lay;
    let args = [src[0], src[1], src[2], src[3], comps, packed, plain_bits, kind, code];
    let got = e(tr.b.function_call(tr.t.v4u, None, f, args))?;
    let mut out = [0; 4];
    for (k, x) in out.iter_mut().enumerate() {
        *x = e(tr.b.composite_extract(tr.t.u32, None, got, [k as u32]))?;
    }
    Ok(out)
}

#[test]
fn repeated_raw_stores_share_only_the_pack_arithmetic() {
    use super::{tests::cs_spec, translate, FORMAT_NATIVE};
    use spirv::Op;
    for n in [7usize, 8] {
        // buffer_store_format_x v4, v0, s[0:3] idxen. One plain component or four selected ones.
        let mut words = [(0x38u32 << 26) | (4 << 18) | (1 << 13), (4 << 8) | (0x80 << 24)].repeat(n);
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 8;
        spec.bindless = true;
        spec.addresses = true;
        spec.resources = plan.resources.iter().map(|r| match r.kind {
            crate::analysis::ResKind::Global => ResSpec::Global,
            _ if r.formatted => ResSpec::Buffer { format: FORMAT_NATIVE, dst_sel: 0xFAC },
            _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
        }).collect();
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        let module = rspirv::dr::load_words(&out.spirv).unwrap();
        let main = module.functions.last().unwrap();
        let ops = || main.blocks.iter().flat_map(|b| &b.instructions);
        for op in [Op::AtomicAnd, Op::AtomicOr] {
            assert_eq!(ops().filter(|i| i.class.opcode == op).count(), 5 * n);
        }
        let helpers: Vec<_> = module.functions.iter().filter(|f| f.parameters.len() == 9).collect();
        let inline = ops().filter(|i| i.class.opcode == Op::FOrdGreaterThanEqual).count();
        if n == 7 {
            assert!(helpers.is_empty());
            assert_eq!(inline, 2 * (1 + 4) * n);
            continue;
        }
        assert_eq!(inline, 0);
        assert_eq!(helpers.len(), 2);
        for (f, width) in helpers.iter().zip([1, 4]) {
            let id = f.def.as_ref().unwrap().result_id.unwrap();
            assert_eq!(ops().filter(|i| i.class.opcode == Op::FunctionCall && i.operands[0] == Operand::IdRef(id)).count(), n);
            let body = || f.blocks.iter().flat_map(|b| &b.instructions);
            assert_eq!(body().filter(|i| i.class.opcode == Op::FOrdGreaterThanEqual).count(), 2 * width);
            assert!(!body().any(|i| matches!(i.class.opcode, Op::Load | Op::Store | Op::AtomicAnd | Op::AtomicOr | Op::FunctionCall)));
        }
    }
}

/// The element's bits of a raw store as up to four dwords, from the `n` first of the components `src` (register bits): component `k` is the
/// field of the format at its bit offset in its dword, converted by the format's number kind (`raw_encode`); a component the format lacks has
/// no field.
fn raw_store_body<H: EmissionHook>(tr: &mut T<'_, H>, lay: &RawLayout, src: &[Word; 4], n: usize) -> R<[Word; 4]> {
    let RawLayout { comps, packed, plain_bits, kind, code } = *lay;
    let b = tr.t.bool_;
    let zero = tr.u(0);
    let mut d = [zero; 4];
    for k in 0..n.min(4) as u32 {
        let kk = tr.u(k);
        let has = r_lt(tr, kk, comps)?;
        let (off, width) = raw_field(tr, k, plain_bits, packed, code)?;
        let field = raw_encode(tr, src[k as usize], width, kind)?;
        let k5 = tr.u(5);
        let j = r_shr(tr, off, k5)?;
        let k31 = tr.u(31);
        let s = r_and(tr, off, k31)?;
        let placed = r_shl(tr, field, s)?;
        for jj in 0..=k {
            let jc = tr.u(jj);
            let at_j = r_eq(tr, j, jc)?;
            let hit = e(tr.b.logical_and(b, None, at_j, has))?;
            let part = r_sel(tr, hit, placed, zero)?;
            d[jj as usize] = r_or(tr, d[jj as usize], part)?;
        }
    }
    Ok(d)
}

/// The fields of a raw layout word (`fmtplan::raw_word`, from `FMT_RAW_SHIFT` up in the bind word).
#[derive(Clone, Copy)]
struct RawLayout {
    comps: Word,
    packed: Word,
    plain_bits: Word,
    kind: Word,
    /// The `RawPacked` code (bits 7 to 9 of the layout word; 0 for a plain layout).
    code: Word,
}

fn raw_layout<H: EmissionHook>(tr: &mut T<'_, H>, word: Word) -> R<RawLayout> {
    let (two, k3) = (tr.u(2), tr.u(3));
    let lsh = tr.u(super::FMT_RAW_SHIFT);
    let lw = r_shr(tr, word, lsh)?;
    let one_u = tr.u(1);
    let comps_m1 = r_and(tr, lw, k3)?;
    let comps = r_add(tr, comps_m1, one_u)?;
    let l2 = r_shr(tr, lw, two)?;
    let l2 = r_and(tr, l2, k3)?;
    let packed = r_eq(tr, l2, k3)?;
    let cb = r_shl(tr, one_u, l2)?;
    let k8 = tr.u(8);
    let plain_bits = r_mul(tr, cb, k8)?;
    let four = tr.u(4);
    let kind = r_shr(tr, lw, four)?;
    let seven = tr.u(7);
    let kind = r_and(tr, kind, seven)?;
    let pk = tr.u(super::fmtplan::RAW_PACKED_SHIFT);
    let pk = r_shr(tr, lw, pk)?;
    let pm = tr.u(super::fmtplan::RAW_PACKED_MASK);
    let code = r_and(tr, pk, pm)?;
    Ok(RawLayout { comps, packed, plain_bits, kind, code })
}

/// The default of a component the format lacks, W: 1.0 for a float-valued format (not UINT or SINT), else 1.
fn raw_one_bits<H: EmissionHook>(tr: &mut T<'_, H>, kind: Word) -> R<Word> {
    let (k4, k5k, one_u, one_f) = (tr.u(4), tr.u(5), tr.u(1), tr.f(1.0));
    let is_uint = r_eq(tr, kind, k4)?;
    let is_sint = r_eq(tr, kind, k5k)?;
    let integer = e(tr.b.logical_or(tr.t.bool_, None, is_uint, is_sint))?;
    let fb = tr.to_u(one_f)?;
    r_sel(tr, integer, one_u, fb)
}

/// The module's one function that converts a raw element: the five dwords from the element's first, the element's byte position in its first
/// dword (0 to 3) and the bind word, to the four components' register bits (the format's own conversion, `raw_decode`, with the
/// default of a component the format lacks; not yet zeroed for an element out of range, which the caller does). Defined once before the
/// program's own function and called by every raw load site, so a program with many attribute or texel loads does not carry the conversion's
/// body once for each (`DontInline` asks the driver to keep it so; the body is a function of its arguments alone).
pub fn raw_load_function<H: EmissionHook>(tr: &mut T<'_, H>) -> R<Word> {
    let (u, v4u) = (tr.t.u32, tr.t.v4u);
    let fn_ty = tr.b.type_function(v4u, [u; 7]);
    let f = e(tr.b.begin_function(v4u, None, spirv::FunctionControl::DONT_INLINE, fn_ty))?;
    let mut p = [0; 7];
    for x in p.iter_mut() {
        *x = e(tr.b.function_parameter(u))?;
    }
    e(tr.b.begin_block(None))?;
    let out = raw_decode_body(tr, [p[0], p[1], p[2], p[3]], p[4], p[5], p[6])?;
    let v = e(tr.b.composite_construct(v4u, None, out))?;
    ok(tr.b.ret_value(v))?;
    ok(tr.b.end_function())?;
    Ok(f)
}

/// The conversion of `raw_load_function`: the component fields of the element read from the dwords `d` and `fifth` (the dword after the
/// four), `low` the element's first byte in its dword, `word` the bind word.
fn raw_decode_body<H: EmissionHook>(tr: &mut T<'_, H>, d: [Word; 4], fifth: Word, low: Word, word: Word) -> R<[Word; 4]> {
    let u = tr.t.u32;
    let (k3, k4, one_u) = (tr.u(3), tr.u(4), tr.u(1));
    let RawLayout { comps, packed, plain_bits, kind, code } = raw_layout(tr, word)?;
    let one_bits = raw_one_bits(tr, kind)?;
    let v4 = e(tr.b.composite_construct(tr.t.v4u, None, d))?;
    let low_bits = r_shl(tr, low, k3)?;
    let zero = tr.u(0);
    let mut out = [zero; 4];
    for k in 0..4u32 {
        let kk = tr.u(k);
        let has = r_lt(tr, kk, comps)?;
        let (off, width) = raw_field(tr, k, plain_bits, packed, code)?;
        // The bit of the four dwords where the component starts: (address & 3) * 8 + its offset in the element.
        let pos = r_add(tr, low_bits, off)?;
        let k5 = tr.u(5);
        let j = r_shr(tr, pos, k5)?;
        // The component's bits start at bit `pos` of the five dwords and may cross into the next one (a byte position that is not a multiple
        // of the component's size): the two dwords it can lie in are taken as one 64-bit word and shifted.
        let lo_i = tr.glsl2(u, GLOp::UMin, j, k3)?;
        let lo = e(tr.b.vector_extract_dynamic(u, None, v4, lo_i))?;
        let j1 = r_add(tr, j, one_u)?;
        let hi_i = tr.glsl2(u, GLOp::UMin, j1, k3)?;
        let hi_in = e(tr.b.vector_extract_dynamic(u, None, v4, hi_i))?;
        let at_fifth = r_eq(tr, j1, k4)?;
        let hi = r_sel(tr, at_fifth, fifth, hi_in)?;
        let pair = e(tr.b.composite_construct(tr.t.v2u, None, [lo, hi]))?;
        let wide = e(tr.b.bitcast(tr.t.u64, None, pair))?;
        let k31 = tr.u(31);
        let sh = r_and(tr, pos, k31)?;
        let moved = e(tr.b.shift_right_logical(tr.t.u64, None, wide, sh))?;
        let raw = e(tr.b.u_convert(u, None, moved))?;
        let k32 = tr.u(32);
        let un = r_sub(tr, k32, width)?;
        let all = tr.u(u32::MAX);
        let mask = r_shr(tr, all, un)?;
        let raw = r_and(tr, raw, mask)?;
        let v = raw_decode(tr, raw, width, kind)?;
        let dflt = if k == 3 { one_bits } else { zero };
        let v = r_sel(tr, has, v, dflt)?;
        out[k as usize] = v;
    }
    Ok(out)
}

/// The element of a raw texel buffer access (`raw_texel_access`) by byte position: the ISA's own linear address, `stride * index + offset`
/// in bytes (RDNA 2 ISA 8.1, Table 37: the V# "stride" and, with the swizzle off, "else linear (stride * index + offset)"; the offset is the
/// instruction's constant, plus a VGPR offset and an SGPR offset when it has them: Table 34), whatever the stride and the offset are to the
/// element's size. Returns the byte position of the element's first
/// byte in the V#'s range (32 bits: only meaningful where the access is in), whether it is in range, and whether its index passes the V#'s
/// own index check. The element is in range when it is entirely inside the bytes the engine bound ("Load/store-format-* instruction and
/// atomics are range-checked "all or nothing" - either entirely in or out": Table 35, note 3), so an element that straddles the end of the
/// range is out as a whole; an element whose start passes the V#'s index check (`index >= NumRecords` is out: Table 35, OOB_SELECT 0 and 1)
/// is checked against the range alone. The bind block is `fmtbuf::raw_texel_info`: dword 0 the bytes the range holds, 1 the V# stride, 2 the
/// records the index check allows (`u32::MAX` for a stride of 0, which has no index term), 3 the element's bytes. 64-bit arithmetic: an index
/// times a stride of 18 bits does not fit in 32.
/// Cost: about 20 integer instructions per access (two 64-bit multiply-adds and compares); the view side of the access has its own.
fn raw_texel_position<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, r: usize, acc: &RawAcc) -> R<(Word, Word, Word)> {
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let held = tr.res_info(r, 0)?;
    let stride = tr.res_info(r, 1)?;
    let records = tr.res_info(r, 2)?;
    let element = tr.res_info(r, 3)?;
    let zero = tr.u(0);
    let mut idx = if acc.idxen { tr.vreg(ins.buf_vaddr() as u32)? } else { zero };
    // The V#'s layout (the address entry's kind word, known when the command runs): with ADD_TID the thread id is in the index, and with
    // SWIZZLE_ENABLE the address is the swizzled one (below; `buffer_addr_swz` states the formula). Both are selected by the word, as the
    // view-or-raw choice is: no second copy of the access.
    let kind = tr.addr_kinds.get(&r).copied();
    let flags = match kind {
        Some(kind) => {
            let test = |tr: &mut T<'_, H>, m: u32| -> R<Word> {
                let k = tr.u(m);
                let x = e(tr.b.bitwise_and(u, None, kind, k))?;
                e(tr.b.i_not_equal(b, None, x, zero))
            };
            let (sw, tid, oc, ek) = (test(tr, super::ADDR_SWIZZLED)?, test(tr, super::ADDR_ADD_TID)?, test(tr, super::ADDR_OFFSET_CHECKED)?, test(tr, super::ADDR_OFFSET_END_CHECKED)?);
            let lane = tr.lane()?;
            let t = e(tr.b.select(u, None, tid, lane, zero))?;
            idx = e(tr.b.i_add(u, None, idx, t))?;
            Some((kind, sw, oc, ek))
        }
        None => None,
    };
    let no_index = e(tr.b.i_equal(b, None, stride, zero))?;
    // OOB_SELECT 3 (`ADDR_OFFSET_END_CHECKED`, `buffer_addr_swz`): rule A (swizzled, strided: index and `offset + payload > stride`) or rule B
    // (any other: `offset + payload > NumRecords`, no index check; the word of `records` is NumRecords, `Vsharp::index_limit`).
    let (rule_a, rule_b) = match flags {
        Some((_, sw, _, ek)) => {
            let stride_nz = e(tr.b.logical_not(b, None, no_index))?;
            let a = e(tr.b.logical_and(b, None, sw, stride_nz))?;
            let not_a = e(tr.b.logical_not(b, None, a))?;
            (a, e(tr.b.logical_and(b, None, ek, not_a))?)
        }
        None => {
            let f = tr.bool_c(false);
            (f, f)
        }
    };
    let idx_lt = e(tr.b.u_less_than(b, None, idx, records))?;
    let idx_ok = e(tr.b.logical_or(b, None, idx_lt, rule_b))?;
    let below_lin = e(tr.b.logical_or(b, None, no_index, idx_ok))?;
    let (idx64, stride64) = (e(tr.b.u_convert(u64t, None, idx))?, e(tr.b.u_convert(u64t, None, stride))?);
    let start = e(tr.b.i_mul(u64t, None, idx64, stride64))?;
    let k = tr.u64c(u64::from(acc.offset));
    let mut start = e(tr.b.i_add(u64t, None, start, k))?;
    // The offset term (the instruction's constant and the VGPR offset) apart from the SGPR offset, which the swizzled address adds unscaled.
    let mut off_v = tr.u(acc.offset);
    let mut soff64 = tr.u64c(0);
    // The register parts of the offset (RDNA 2 ISA 8.1, Table 34: the SGPR offset, and the VGPR offset after the index's register).
    if acc.dynamic {
        if ins.buf_offen() {
            let at = ins.buf_vaddr() as u32 + u32::from(acc.idxen);
            let v = tr.vreg(at)?;
            off_v = e(tr.b.i_add(u, None, off_v, v))?;
            let v = e(tr.b.u_convert(u64t, None, v))?;
            start = e(tr.b.i_add(u64t, None, start, v))?;
        }
        if ins.buf_soffset() != 128 {
            let so = tr.operand(ins, ins.buf_soffset())?;
            let so = e(tr.b.u_convert(u64t, None, so))?;
            soff64 = so;
            start = e(tr.b.i_add(u64t, None, start, so))?;
        }
    }
    let element64 = e(tr.b.u_convert(u64t, None, element))?;
    let end = e(tr.b.i_add(u64t, None, start, element64))?;
    let held64 = e(tr.b.u_convert(u64t, None, held))?;
    let fits = e(tr.b.u_less_than_equal(b, None, end, held64))?;
    // The end check of OOB_SELECT 3 on the element's bytes (all or nothing, Table 35 note 3): `Offset + element <= stride` (rule A) or
    // `<= NumRecords - sgpr_offset` (rule B); a lane without `ADDR_OFFSET_END_CHECKED` has none.
    let end_ok = match flags {
        Some((_, _, _, ek)) => {
            let records64 = e(tr.b.u_convert(u64t, None, records))?;
            let have = e(tr.b.u_greater_than_equal(b, None, records64, soff64))?;
            let left = e(tr.b.i_sub(u64t, None, records64, soff64))?;
            let z64 = tr.u64c(0);
            let left = e(tr.b.select(u64t, None, have, left, z64))?;
            let lim = e(tr.b.select(u64t, None, rule_a, stride64, left))?;
            let off64 = e(tr.b.u_convert(u64t, None, off_v))?;
            let reach = e(tr.b.i_add(u64t, None, off64, element64))?;
            let within = e(tr.b.u_less_than_equal(b, None, reach, lim))?;
            let no_check = e(tr.b.logical_not(b, None, ek))?;
            e(tr.b.logical_or(b, None, no_check, within))?
        }
        None => tr.bool_c(true),
    };
    let inr = e(tr.b.logical_and(b, None, below_lin, fits))?;
    let inr = e(tr.b.logical_and(b, None, inr, end_ok))?;
    let at = e(tr.b.u_convert(u, None, start))?;
    let Some((kind, sw, oc, _)) = flags else { return Ok((at, inr, below_lin)) };
    // The swizzled address of dword `j` of the offset space: `p0 + j * mult` (`Swz`), the element's dwords from `off_v / 4` to its last byte's.
    let (k2, k3, one) = (tr.u(2), tr.u(3), tr.u(1));
    let code = e(tr.b.shift_right_logical(u, None, kind, k2))?;
    let code = e(tr.b.bitwise_and(u, None, code, k3))?;
    let sh = e(tr.b.i_add(u, None, code, k3))?;
    let is = e(tr.b.shift_left_logical(u, None, one, sh))?;
    let is_m1 = e(tr.b.i_sub(u, None, is, one))?;
    let sh64 = e(tr.b.u_convert(u64t, None, sh))?;
    let msb = e(tr.b.shift_right_logical(u64t, None, idx64, sh64))?;
    let rec = e(tr.b.i_mul(u64t, None, msb, stride64))?;
    let rec = e(tr.b.shift_left_logical(u64t, None, rec, sh64))?;
    let lsb = e(tr.b.bitwise_and(u, None, idx, is_m1))?;
    let lsb = e(tr.b.shift_left_logical(u, None, lsb, k2))?;
    let lsb64 = e(tr.b.u_convert(u64t, None, lsb))?;
    let p_sw = e(tr.b.i_add(u64t, None, rec, lsb64))?;
    let p_sw = e(tr.b.i_add(u64t, None, p_sw, soff64))?;
    let k4 = tr.u(4);
    let mult_sw = e(tr.b.shift_left_logical(u, None, k4, sh))?;
    let mult64 = e(tr.b.u_convert(u64t, None, mult_sw))?;
    let one_e = e(tr.b.i_sub(u, None, element, one))?;
    let last = e(tr.b.i_add(u, None, off_v, one_e))?;
    let jl = e(tr.b.shift_right_logical(u, None, last, k2))?;
    let jl64 = e(tr.b.u_convert(u64t, None, jl))?;
    let step = e(tr.b.i_mul(u64t, None, jl64, mult64))?;
    let top = e(tr.b.i_add(u64t, None, p_sw, step))?;
    let four64 = tr.u64c(4);
    let top = e(tr.b.i_add(u64t, None, top, four64))?;
    let range = tr.addr_info(r, 2)?;
    let range64 = e(tr.b.u_convert(u64t, None, range))?;
    let fits_sw = e(tr.b.u_less_than_equal(b, None, top, range64))?;
    let low = e(tr.b.u_convert(u, None, p_sw))?;
    let low = e(tr.b.bitwise_and(u, None, low, k3))?;
    let aligned_ = e(tr.b.i_equal(b, None, low, zero))?;
    let off_in = e(tr.b.u_less_than(b, None, off_v, stride))?;
    let not_oc = e(tr.b.logical_not(b, None, oc))?;
    let off_ok = e(tr.b.logical_or(b, None, not_oc, off_in))?;
    let below_sw = e(tr.b.logical_and(b, None, idx_ok, off_ok))?;
    let below_sw = e(tr.b.logical_and(b, None, below_sw, end_ok))?;
    let inr_sw = e(tr.b.logical_and(b, None, below_sw, fits_sw))?;
    let inr_sw = e(tr.b.logical_and(b, None, inr_sw, aligned_))?;
    let z64 = tr.u64c(0);
    let p0 = e(tr.b.select(u64t, None, sw, p_sw, z64))?;
    let four = tr.u(4);
    let mult = e(tr.b.select(u, None, sw, mult_sw, four))?;
    let tru = tr.bool_c(true);
    let ok_ = e(tr.b.select(b, None, sw, aligned_, tru))?;
    tr.swz = Some(super::Swz { r, p0, mult, ok: ok_, uni: None });
    let inr = e(tr.b.select(b, None, sw, inr_sw, inr))?;
    let below = e(tr.b.select(b, None, sw, below_sw, below_lin))?;
    let at = e(tr.b.select(u, None, sw, off_v, at))?;
    Ok((at, inr, below))
}

/// The element a texel buffer access reads or writes (the view route and the raw route alike): its index (`idx * index scale + offset /
/// element size`), whether it lies in what the engine bound for the access, whether its index passes the V#'s own index check, and the
/// element's size in bytes. The info block is `fmtbuf::TexelInfo`: dword 2 the elements the V#'s own check lets an access reach (an index
/// at or past it is no element, as an access past NUM_RECORDS is none, RDNA 2 ISA, Table 35).
///
/// A V# that does not check the byte offset (`bind_word` has `FMT_UNCHECKED`; RDNA2 ISA 8.1, Table 35, OOB_SELECT 1 and 2): what the
/// hardware reads is the memory at the base plus the offsets the program forms, so the engine binds the bytes the program's own address
/// math reaches (the proven reach, or the arena run behind the base where the reach is not proven: `fmtbuf::unchecked_binding`), `held`
/// elements, the info block's dword 0. `count` stays the elements the V#'s own index check lets an access reach (select 1: `index >=
/// NumRecords` is out of range, reads 0 and is no hole; select 2: no index check, `count` is the run). The access is inside when its
/// index passes the V#'s check and the element is inside what is held; any other V# holds `count`.
/// Cost: one flag test and the compares, per access, on both routes.
fn texel_position<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, r: usize, acc: &super::fmtplan::TexelAccess, bind_word: Option<Word>) -> R<(Word, Word, Word, Word)> {
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let one = tr.u(1);
    let stride = tr.res_info(r, 1)?;
    let stride = tr.glsl2(u, GLOp::UMax, stride, one)?;
    let count = tr.res_info(r, 2)?;
    // The index scale (the info block's fourth word: 1, or 0 for a V# of stride 0, whose address has no index term).
    let idx = if acc.idxen {
        let idx = tr.vreg(ins.buf_vaddr() as u32)?;
        let scale = tr.res_info(r, 3)?;
        e(tr.b.i_mul(u, None, idx, scale))?
    } else {
        tr.u(0)
    };
    let off = if acc.offset != 0 {
        let k = tr.u(acc.offset);
        e(tr.b.u_div(u, None, k, stride))?
    } else {
        tr.u(0)
    };
    let bound = match bind_word {
        Some(w) => {
            let flag = tr.u(super::FMT_UNCHECKED);
            let bits = e(tr.b.bitwise_and(u, None, w, flag))?;
            let flagged = e(tr.b.i_equal(b, None, bits, flag))?;
            let held = tr.res_info(r, 0)?;
            e(tr.b.select(u, None, flagged, held, count))?
        }
        None => count,
    };
    // idx + off < bound without wrapping (the index below `count`, the V#'s own check; then the element inside what is held).
    let below = e(tr.b.u_less_than(b, None, idx, count))?;
    let held_idx = e(tr.b.u_less_than(b, None, idx, bound))?;
    let room = e(tr.b.i_sub(u, None, bound, idx))?;
    let room_ok = e(tr.b.u_greater_than(b, None, room, off))?;
    let fits = e(tr.b.logical_and(b, None, held_idx, room_ok))?;
    let inr = e(tr.b.logical_and(b, None, below, fits))?;
    let at = e(tr.b.i_add(u, None, idx, off))?;
    Ok((at, inr, below, stride))
}

/// A lane of a formatted access (`inr`: it is inside the range the engine bound) of a V# whose bind word has `FMT_UNCHECKED` that is outside
/// it appends `buffer_unchecked_out_of_extent` to the refusal ring (`bytes`: its byte offset from the V#'s base, `r` the plan's resource).
/// RDNA2 ISA 8.1, Table 35: OOB_SELECT 1 and 2 do not check the byte offset, so the console reads memory the engine did not bind (the
/// arena run behind the base is what it binds). A lane the V#'s own index check puts out of range (`index_ok` false: select 1,
/// `index >= NumRecords`) reads 0 on the console as here, and is no hole.
/// Cost: one compare per access, and for a lane outside the range one flag test.
fn name_unchecked_lane<H: EmissionHook>(tr: &mut T<'_, H>, bind_word: Word, inr: Word, index_ok: Word, bytes: Word, r: usize) -> R<()> {
    if tr.ring_push.is_none() {
        return Ok(());
    }
    let b = tr.t.bool_;
    let act = tr.active()?;
    let out = e(tr.b.logical_not(b, None, inr))?;
    let out = e(tr.b.logical_and(b, None, out, act))?;
    let out = e(tr.b.logical_and(b, None, out, index_ok))?;
    tr.guarded(out, &mut |tr| {
        let flag = tr.u(super::FMT_UNCHECKED);
        let bits = e(tr.b.bitwise_and(tr.t.u32, None, bind_word, flag))?;
        let set = e(tr.b.i_equal(tr.t.bool_, None, bits, flag))?;
        tr.guarded(set, &mut |tr| ring_hole_res(tr, super::ring::CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT, bytes, r))
    })
}

/// A vertex attribute of a V# whose bind word has `FMT_UNCHECKED` (RDNA2 ISA 8.1, Table 35, OOB_SELECT 1 and 2): the engine binds the arena run
/// behind the V#'s base as the vertex binding, the card's vertex input unit reads zero past it (Vulkan robust buffer access), where the console
/// reads memory, so a lane whose element ends past the run names itself. The element is the instruction's index register (the hardware id,
/// plus the user word the game adds: `fmtplan::AttrFetch::base`), the stride, the bound bytes and the element's bytes come from the info block
/// (dwords 1, 2 and 3, written by the draw for such a V#; an MTBUF load's element is its own format's). A lane whose index the V#'s own check
/// puts out of range (select 1, `index >= NumRecords`: the info block's dword 0) reads 0 on the console and is no hole: it returns the
/// bool the load zeroes the lane by (None: no ring, nothing to name). Cost: per attribute load one flag test, and for a flagged V# the
/// index compare and the byte arithmetic of the element.
fn name_unchecked_attribute<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, r: usize, acc: &super::fmtplan::AttrFetch) -> R<Option<Word>> {
    if tr.ring_push.is_none() || !tr.spec.bindless {
        return Ok(None);
    }
    let (u, u64t, b) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let at = super::bind_info_offset(tr.plan) + super::BIND_INFO_DWORDS * r as u32 + 1;
    let w = tr.sgpr_data(at)?;
    let flag = tr.u(super::FMT_UNCHECKED);
    let bits = e(tr.b.bitwise_and(u, None, w, flag))?;
    let flagged = e(tr.b.i_equal(b, None, bits, flag))?;
    let own = acc.own_format.and_then(|f| crate::format::gfx10(f)).map(|f| f.bytes());
    let (offset, vaddr) = (acc.offset, ins.buf_vaddr() as u32);
    // The index and the V#'s own index limit (the info block's dword 0 for a flagged V#: records, `u32::MAX` where it checks none).
    let idx32 = tr.vreg(vaddr)?;
    let limit = tr.res_info(r, 0)?;
    let at_or_past = e(tr.b.u_greater_than_equal(b, None, idx32, limit))?;
    let past = e(tr.b.logical_and(b, None, flagged, at_or_past))?;
    let not_past = e(tr.b.logical_not(b, None, past))?;
    tr.guarded(flagged, &mut |tr| {
        let idx = e(tr.b.u_convert(u64t, None, idx32))?;
        let stride = tr.res_info(r, 1)?;
        let stride = e(tr.b.u_convert(u64t, None, stride))?;
        let extent = tr.res_info(r, 2)?;
        let extent = e(tr.b.u_convert(u64t, None, extent))?;
        let start = e(tr.b.i_mul(u64t, None, idx, stride))?;
        let bytes = match own {
            Some(n) => tr.u64c(u64::from(n)),
            None => {
                let n = tr.res_info(r, 3)?;
                e(tr.b.u_convert(u64t, None, n))?
            }
        };
        let k = tr.u64c(u64::from(offset));
        let end = e(tr.b.i_add(u64t, None, start, k))?;
        let end = e(tr.b.i_add(u64t, None, end, bytes))?;
        let inr = e(tr.b.u_less_than_equal(b, None, end, extent))?;
        let act = tr.active()?;
        let out = e(tr.b.logical_not(b, None, inr))?;
        let out = e(tr.b.logical_and(b, None, out, act))?;
        let out = e(tr.b.logical_and(b, None, out, not_past))?;
        let at_byte = e(tr.b.u_convert(u, None, start))?;
        tr.guarded(out, &mut |tr| ring_hole_res(tr, super::ring::CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT, at_byte, r))
    })?;
    Ok(Some(past))
}

#[derive(Clone, Copy)]
struct TexelInfo {
    acc: super::fmtplan::TexelAccess,
    res_ty: Word,
    comp_ty: Word,
}

/// Keep both translation decisions for each class, even when their GPU code shares a coordinate.
fn texel_info<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, ir: super::ImageRes, row: Option<super::fmtplan::TexelAccess>) -> R<TexelInfo> {
    let acc = decisions::texel_plan(&mut tr.emission, Some(ins.pc), row).ok_or("a texel access without its plan")?;
    let (res_ty, comp_ty) = match decisions::texel_class(
        &mut tr.emission, MemoryPoint { pc: Some(ins.pc), component: None, variant: Some(ir.class) }, ir.class,
    ) {
        NumClass::Float => (tr.t.v4f, tr.t.f32),
        NumClass::Sint => (tr.t.v4i, tr.t.i32),
        NumClass::Uint => (tr.t.v4u, tr.t.u32),
        NumClass::Any => return Err("a texel buffer with no class".into()),
    };
    Ok(TexelInfo { acc, res_ty, comp_ty })
}

/// The view is the V#'s range with the V#'s format and the V#'s
/// stride is the element size (the draw checks both and refuses by name otherwise), so the texel index is the instruction's
/// index plus its constant byte offset over the stride, and an index at or past the range's texel count reads zero in every
/// component and writes nothing, as a buffer access past NUM_RECORDS does (RDNA 2 ISA, Table 35).
fn texel_coord<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, r: usize, acc: &super::fmtplan::TexelAccess, bind_word: Option<Word>) -> R<(Word, Word)> {
    let u = tr.t.u32;
    let (at, inr, below, stride) = texel_position(tr, ins, r, acc, bind_word)?;
    // A V# that does not check the byte offset (`FMT_UNCHECKED`): a lane the V#'s index check passes that is outside what the view holds names itself.
    if let Some(w) = bind_word {
        let bytes = e(tr.b.i_mul(u, None, at, stride))?;
        name_unchecked_lane(tr, w, inr, below, bytes, r)?;
    }
    let bytes = e(tr.b.i_mul(u, None, at, stride))?;
    name_undecided_lane(tr, inr, bytes, r)?;
    let at = match bind_word {
        Some(w) => {
            let sh = tr.u(super::FMT_LEAD_SHIFT);
            let lead = e(tr.b.shift_right_logical(u, None, w, sh))?;
            let mask = tr.u(super::FMT_LEAD_MASK);
            let lead = e(tr.b.bitwise_and(u, None, lead, mask))?;
            e(tr.b.i_add(u, None, at, lead))?
        }
        None => at,
    };
    let z = tr.u(0);
    let coord = e(tr.b.select(u, None, inr, at, z))?;
    Ok((coord, inr))
}

fn texel_image<H: EmissionHook>(tr: &mut T<'_, H>, ir: super::ImageRes, index: Option<Word>) -> R<Word> {
    let p = match index {
        Some(idx) => tr.bindless_element_at_index(ir.var, ir.img_ty, idx)?,
        None => ir.var,
    };
    if ir.bind.is_some() && tr.spec.batched {
        tr.b.capability(if ir.storage { Capability::StorageTexelBufferArrayNonUniformIndexing } else { Capability::UniformTexelBufferArrayNonUniformIndexing });
    }
    e(tr.b.load(ir.img_ty, None, p, None, []))
}

fn texel_read<H: EmissionHook>(tr: &mut T<'_, H>, ir: super::ImageRes, res_ty: Word, image: Word, coord: Word) -> R<Word> {
    if ir.storage {
        tr.b.capability(Capability::StorageImageReadWithoutFormat);
        e(tr.b.image_read(res_ty, None, image, coord, None, []))
    } else {
        e(tr.b.image_fetch(res_ty, None, image, coord, None, []))
    }
}

/// Single-class access or a complete switch arm for a store or an unfactored load.
fn texel_access<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, r: usize, ir: super::ImageRes, info: TexelInfo) -> R<()> {
    let TexelInfo { acc, res_ty, comp_ty } = info;
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let bind_word = ir.bind.map(|bind| tr.sgpr_data(bind + 1)).transpose()?;
    let (coord, inr) = texel_coord(tr, ins, r, &acc, bind_word)?;
    let index = ir.bind.map(|bind| tr.sgpr_data(bind)).transpose()?;
    let image = texel_image(tr, ir, index)?;
    let vd = ins.vdst() as u32;
    if !acc.store {
        let texel = texel_read(tr, ir, res_ty, image, coord)?;
        let zero = match ir.class {
            NumClass::Float => tr.f(0.0),
            NumClass::Sint => tr.i(0),
            _ => tr.u(0),
        };
        // (Every component of the texel, out of range 0; the load takes the first `comps`, selected by the V#'s DST_SEL when it has one.)
        let zero_u = tr.u(0);
        let mut bits = [zero_u; 4];
        for (k, slot) in bits.iter_mut().enumerate() {
            let c = e(tr.b.composite_extract(comp_ty, None, texel, [k as u32]))?;
            let c = e(tr.b.select(comp_ty, None, inr, c, zero))?;
            *slot = tr.to_u(c)?;
        }
        let one = if ir.class == NumClass::Float { tr.u(1.0f32.to_bits()) } else { tr.u(1) };
        let swz = match (ir.bind, acc.own_format) {
            (Some(_), None) => Some(swizzle_of_word(tr, bind_word.unwrap())?),
            _ => None,
        };
        return set_components(tr, vd, &bits, acc.comps as usize, swz, one, Some(inr), None);
    }
    if !decisions::texel_write(&mut tr.emission, Some(ins.pc), ir.storage) {
        return Err("a texel store through a sampled view".into());
    }
    tr.b.capability(Capability::StorageImageWriteWithoutFormat);
    let zero_bits = tr.u(0);
    let mut data = [zero_bits; 4];
    let mut comps = Vec::new();
    for k in 0..4u32 {
        comps.push(if k < acc.comps as u32 {
            let v = tr.store_vreg(vd + k)?;
            data[k as usize] = v;
            e(tr.b.bitcast(comp_ty, None, v))?
        } else {
            match ir.class {
                NumClass::Float => tr.f(0.0),
                NumClass::Sint => tr.i(0),
                _ => tr.u(0),
            }
        });
    }
    let texel = e(tr.b.composite_construct(res_ty, None, comps))?;
    let act = tr.active()?;
    let go = e(tr.b.logical_and(b, None, act, inr))?;
    // The V#'s DST_SEL (an access that names its own format has the identity, RDNA 2 ISA Table 31): the store takes the same word as the
    // loads, from the bind block, and applies it as the loads do (`store_sources`). One uniform branch on the word; the plain side is the store as it was.
    let swz = match (ir.bind, acc.own_format) {
        (Some(_), None) => Some(swizzle_of_word(tr, bind_word.unwrap())?),
        _ => None,
    };
    let Some(swz) = swz else {
        return tr.guarded(go, &mut |tr| ok(tr.b.image_write(image, coord, texel, None, [])));
    };
    let one = if ir.class == NumClass::Float { tr.u(1.0f32.to_bits()) } else { tr.u(1) };
    tr.guarded(go, &mut |tr| {
        let zero = tr.u(0);
        let any = e(tr.b.i_not_equal(b, None, swz, zero))?;
        let (merge, b_swz, b_plain) = (tr.b.id(), tr.b.id(), tr.b.id());
        ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
        ok(tr.b.branch_conditional(any, b_swz, b_plain, []))?;
        e(tr.b.begin_block(Some(b_plain)))?;
        ok(tr.b.image_write(image, coord, texel, None, []))?;
        ok(tr.b.branch(merge))?;
        e(tr.b.begin_block(Some(b_swz)))?;
        let got = store_sources(tr, swz, data, one)?;
        let mut cs = Vec::new();
        for g in got {
            cs.push(e(tr.b.bitcast(comp_ty, None, g))?);
        }
        let selected = e(tr.b.composite_construct(res_ty, None, cs))?;
        ok(tr.b.image_write(image, coord, selected, None, []))?;
        ok(tr.b.branch(merge))?;
        e(tr.b.begin_block(Some(merge)))?;
        Ok(())
    })
}

/// The four components a formatted store writes to the element, from the `data` it takes (register bits; a component the instruction does not
/// supply is 0) through the V#'s DST_SEL (`swz`, the word of the bind block: DST_SEL xor the identity, not 0). BUFFER_STORE_FORMAT_* takes
/// the DST_SEL from the resource (RDNA 2 ISA 8.1.4, Table 31: "BUFFER_STORE_FORMAT_*  resource  resource"), and the field is a selector
/// of what each component of the element takes (Table 37: 0 the constant 0, 1 the constant 1, 4 to 7 the data's R, G, B, A; a constant
/// has meaning only as a value an output position takes), so the store takes the one gather the load does, by the element's position:
/// channel `k` of the element is the source DST_SEL `k` names (best evidence, G391: no text says the direction of a store's DST_SEL; the
/// radv code stores a BGRA texel buffer's logical RGBA through the format's swizzle in the descriptor with no swap of its own, which this
/// reproduces). `one` is the constant 1 of the value's class. A channel past the format has nowhere to go: the unit writes only the
/// format's own channels.
fn store_sources<H: EmissionHook>(tr: &mut T<'_, H>, swz: Word, data: [Word; 4], one: Word) -> R<[Word; 4]> {
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let zero = tr.u(0);
    let ident = tr.u(super::FMT_IDENTITY_SEL);
    let sel = e(tr.b.bitwise_xor(u, None, swz, ident))?;
    let v4 = e(tr.b.composite_construct(tr.t.v4u, None, data))?;
    let (one_i, four, three, seven) = (tr.u(1), tr.u(4), tr.u(3), tr.u(7));
    let mut out = [zero; 4];
    for (k, o) in out.iter_mut().enumerate() {
        let sh = tr.u(3 * k as u32);
        let s = e(tr.b.shift_right_logical(u, None, sel, sh))?;
        let s = e(tr.b.bitwise_and(u, None, s, seven))?;
        let constant = e(tr.b.u_less_than(b, None, s, four))?;
        let is_one = e(tr.b.i_equal(b, None, s, one_i))?;
        let cv = e(tr.b.select(u, None, is_one, one, zero))?;
        let at = e(tr.b.bitwise_and(u, None, s, three))?;
        let dynv = e(tr.b.vector_extract_dynamic(u, None, v4, at))?;
        *o = e(tr.b.select(u, None, constant, cv, dynv))?;
    }
    Ok(out)
}

/// GLOBAL instructions with an SGPR base: the base is a bound resource.
pub fn global<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst) -> R<()> {
    let name = ins.name().unwrap_or("");
    let Some((r, _)) = decisions::global_resource(&mut tr.emission, Some(ins.pc), tr.plan, ins) else {
        tr.warn(format!("{:#x}: {name} with a 64-bit VGPR address unsupported", ins.pc));
        return Ok(());
    };
    let u = tr.t.u32;
    let var = tr.buffers[&r];
    let off = tr.vreg(ins.flat_addr() as u32)?;
    let k = tr.u(ins.flat_offset() as u32);
    let a = e(tr.b.i_add(u, None, off, k))?;
    let bias = tr.res_info(r, 0)?;
    let addr = e(tr.b.i_add(u, None, a, bias))?;
    let name = name.replacen("global_", "buffer_", 1);
    mem_access(tr, ins, &name, r, var, addr, 0, 0xFAC)
}

/// `Spec::write_marks`: sets the bits of `n` dwords (1..=4, a constant)
/// from dword `d0` of resource `r`'s binding in the written-bit map, when
/// the resource is marked and the dwords lie inside its bound bytes. Run it
/// where the store happens (active lanes). (`Spec::mark_twice`: twice.)
fn mark_dwords<H: EmissionHook>(tr: &mut T<'_, H>, r: usize, d0: Word, n: u32) -> R<()> {
    // A swizzled instruction's dwords are not adjacent in the range: each is marked at its own physical dword (a lane whose access was out of
    // range wrote nothing and marks nothing).
    if let Some(sw) = tr.swz.filter(|x| x.r == r) {
        let (u, u64t) = (tr.t.u32, tr.t.u64);
        // (One body for every layout, `SwzUni`: a plain lane marks as the linear access does, the others each at their own dword.)
        let mut ok_lane = sw.ok;
        if let Some(un) = sw.uni {
            tr.guarded(un.plain, &mut |tr| {
                mark_dwords_once(tr, r, d0, n)?;
                if tr.spec.mark_twice {
                    mark_dwords_once(tr, r, d0, n)?;
                }
                Ok(())
            })?;
            let other = e(tr.b.logical_not(tr.t.bool_, None, un.plain))?;
            ok_lane = e(tr.b.logical_and(tr.t.bool_, None, sw.ok, other))?;
        }
        let d064 = e(tr.b.u_convert(u64t, None, d0))?;
        let mult64 = e(tr.b.u_convert(u64t, None, sw.mult))?;
        let two = tr.u(2);
        // Dword `k` of the store, at its own physical dword (the lane's `ok_lane` guards its own mark).
        let mut one = |tr: &mut T<'_, H>, kk: Word| -> R<()> {
            let d = e(tr.b.i_add(u64t, None, d064, kk))?;
            let step = e(tr.b.i_mul(u64t, None, d, mult64))?;
            let ph = e(tr.b.i_add(u64t, None, sw.p0, step))?;
            let ph32 = e(tr.b.u_convert(u, None, ph))?;
            let dw = e(tr.b.shift_right_logical(u, None, ph32, two))?;
            tr.guarded(ok_lane, &mut |tr| {
                mark_dwords_once(tr, r, dw, 1)?;
                if tr.spec.mark_twice {
                    mark_dwords_once(tr, r, dw, 1)?;
                }
                Ok(())
            })
        };
        // One body in one counted loop (`n` is a constant: every lane runs the same trips in step), not a copy of the body (about 400 words
        // with the marks' options) for each of the `n` dwords. (With no map bound the bodies are empty: the guards stay as they were, unchanged;
        // a test build can ask for the copies: `swz_marks_unrolled`.)
        if n == 1 || tr.marks.is_none() || swz_marks_unrolled() {
            for k in 0..n {
                let kk = tr.u64c(u64::from(k));
                one(tr, kk)?;
            }
        } else {
            tr.counted_loop(n, &mut |tr, k| {
                let kk = e(tr.b.u_convert(u64t, None, k))?;
                one(tr, kk)
            })?;
        }
        return Ok(());
    }
    mark_dwords_once(tr, r, d0, n)?;
    if tr.spec.mark_twice {
        mark_dwords_once(tr, r, d0, n)?;
    }
    Ok(())
}

/// Test builds only (`cfg(test)`, or feature `swz-marks-unrolled`): the swizzled marks as one body per dword, the form before the counted
/// loop, for the tests that compare the two (`set_swz_marks_unrolled`, per thread: tests run side by side). A default build has no switch.
#[cfg(any(test, feature = "swz-marks-unrolled"))]
thread_local! {
    static SWZ_MARKS_UNROLLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(any(test, feature = "swz-marks-unrolled"))]
pub fn set_swz_marks_unrolled(on: bool) {
    SWZ_MARKS_UNROLLED.with(|x| x.set(on));
}

#[cfg(any(test, feature = "swz-marks-unrolled"))]
fn swz_marks_unrolled() -> bool {
    SWZ_MARKS_UNROLLED.with(|x| x.get())
}

#[cfg(not(any(test, feature = "swz-marks-unrolled")))]
fn swz_marks_unrolled() -> bool {
    false
}

fn mark_dwords_once<H: EmissionHook>(tr: &mut T<'_, H>, r: usize, d0: Word, n: u32) -> R<()> {
    let Some(marks) = tr.marks else { return Ok(()) };
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let base = tr.addr_info(r, 3)?;
    let none = tr.u(u32::MAX);
    let marked = e(tr.b.i_not_equal(b, None, base, none))?;
    // The binding's dwords end at bias + bound bytes (rounded up: robust
    // access takes the last dword whole): d0 + n <= that, without wrapping.
    let bias = tr.res_info(r, 0)?;
    let bound = tr.res_info(r, 2)?;
    let k3 = tr.u(3);
    let end = e(tr.b.i_add(u, None, bound, bias))?;
    let end = e(tr.b.i_add(u, None, end, k3))?;
    let two = tr.u(2);
    let bdw = e(tr.b.shift_right_logical(u, None, end, two))?;
    let nn = tr.u(n);
    let fits = e(tr.b.u_greater_than_equal(b, None, bdw, nn))?;
    let lim = e(tr.b.i_sub(u, None, bdw, nn))?;
    let le = e(tr.b.u_less_than_equal(b, None, d0, lim))?;
    let inr = e(tr.b.logical_and(b, None, fits, le))?;
    let cond = e(tr.b.logical_and(b, None, marked, inr))?;
    tr.guarded(cond, &mut |tr| {
        let (five, k31, k32) = (tr.u(5), tr.u(31), tr.u(32));
        let w = e(tr.b.shift_right_logical(u, None, d0, five))?;
        let w = e(tr.b.i_add(u, None, base, w))?;
        let lo = e(tr.b.bitwise_and(u, None, d0, k31))?;
        let bits = tr.u((1u32 << n) - 1);
        let z = tr.u(0);
        // The bits in its word, and those past the word's end in the next.
        let m0 = e(tr.b.shift_left_logical(u, None, bits, lo))?;
        let m1 = if n > 1 {
            let end = e(tr.b.i_add(u, None, lo, nn))?;
            let spill = e(tr.b.u_greater_than(b, None, end, k32))?;
            let sh = e(tr.b.i_sub(u, None, k32, lo))?;
            let hi = e(tr.b.shift_right_logical(u, None, bits, sh))?;
            e(tr.b.select(u, None, spill, hi, z))?
        } else {
            z
        };
        // C5 (`Spec::marks_held`): no bits for words in held pages (the
        // spill's word is in the next page when `w` is its page's last).
        let (m0, m1) = if tr.spec.marks_held {
            let m0 = held_cleared(tr, marks, w, m0)?;
            let m1 = if n > 1 {
                let one = tr.u(1);
                let w1 = e(tr.b.i_add(u, None, w, one))?;
                held_cleared(tr, marks, w1, m1)?
            } else {
                m1
            };
            (m0, m1)
        } else {
            (m0, m1)
        };
        if tr.spec.marks_part {
            return mark_partitioned(tr, marks, w, m0, m1, n);
        }
        // Lanes whose words lie within four of the first active lane's
        // (consecutive stores: usually all) combine their bits: one lane
        // stores at most five words for them. The others store their own.
        tr.b.capability(spirv::Capability::GroupNonUniform);
        tr.b.capability(spirv::Capability::GroupNonUniformBallot);
        tr.b.capability(spirv::Capability::GroupNonUniformArithmetic);
        let sg = tr.u(spirv::Scope::Subgroup as u32);
        let first = e(tr.b.group_non_uniform_broadcast_first(u, None, sg, w))?;
        let dl = e(tr.b.i_sub(u, None, w, first))?;
        let k4 = tr.u(4);
        let near = e(tr.b.u_less_than(b, None, dl, k4))?;
        let (merge, near_b, far_b) = (tr.b.id(), tr.b.id(), tr.b.id());
        ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
        ok(tr.b.branch_conditional(near, near_b, far_b, []))?;
        e(tr.b.begin_block(Some(near_b)))?;
        let words = if n > 1 { 5 } else { 4 };
        let mut ors = Vec::with_capacity(words);
        for k in 0..words as u32 {
            let kk = tr.u(k);
            let at0 = e(tr.b.i_equal(b, None, dl, kk))?;
            let mut c = e(tr.b.select(u, None, at0, m0, z))?;
            if n > 1 && k > 0 {
                let km = tr.u(k - 1);
                let at1 = e(tr.b.i_equal(b, None, dl, km))?;
                let c1 = e(tr.b.select(u, None, at1, m1, z))?;
                c = e(tr.b.bitwise_or(u, None, c, c1))?;
            }
            ors.push(e(tr.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::Reduce, c, None))?);
        }
        let el = e(tr.b.group_non_uniform_elect(b, None, sg))?;
        let once = tr.spec.touch_test;
        tr.guarded(el, &mut |tr| {
            let scope = tr.u(spirv::Scope::Device as u32);
            let sem = tr.u(0);
            for (k, &o) in ors.iter().enumerate() {
                let z = tr.u(0);
                let any = e(tr.b.i_not_equal(tr.t.bool_, None, o, z))?;
                tr.guarded(any, &mut |tr| {
                    let kk = tr.u(k as u32);
                    let wk = e(tr.b.i_add(u, None, first, kk))?;
                    let z = tr.u(0);
                    let p = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, wk]))?;
                    let scope = tr.u(spirv::Scope::Device as u32);
                    let sem = tr.u(0);
                    e(tr.b.atomic_or(u, None, p, scope, sem, o))?;
                    if once {
                        return Ok(());
                    }
                    touch_page(tr, marks, wk)
                })?;
            }
            if once {
                // (`Spec::touch_test`: the words lie in the first word's page
                // or the next; each page with a set word touched once.)
                let (z, k31, k32) = (tr.u(0), tr.u(31), tr.u(32));
                let lo = e(tr.b.bitwise_and(u, None, first, k31))?;
                let (mut in_lo, mut in_hi) = (z, z);
                for (k, &o) in ors.iter().enumerate() {
                    let kk = tr.u(k as u32);
                    let at = e(tr.b.i_add(u, None, lo, kk))?;
                    let same = e(tr.b.u_less_than(tr.t.bool_, None, at, k32))?;
                    let a = e(tr.b.select(u, None, same, o, z))?;
                    let c = e(tr.b.select(u, None, same, z, o))?;
                    in_lo = e(tr.b.bitwise_or(u, None, in_lo, a))?;
                    in_hi = e(tr.b.bitwise_or(u, None, in_hi, c))?;
                }
                let any_lo = e(tr.b.i_not_equal(tr.t.bool_, None, in_lo, z))?;
                tr.guarded(any_lo, &mut |tr| touch_page(tr, marks, first))?;
                let any_hi = e(tr.b.i_not_equal(tr.t.bool_, None, in_hi, z))?;
                tr.guarded(any_hi, &mut |tr| {
                    let last = tr.u(ors.len() as u32 - 1);
                    let wl = e(tr.b.i_add(tr.t.u32, None, first, last))?;
                    touch_page(tr, marks, wl)
                })?;
            }
            let _ = (scope, sem);
            Ok(())
        })?;
        ok(tr.b.branch(merge))?;
        e(tr.b.begin_block(Some(far_b)))?;
        if tr.spec.marks_held {
            let any0 = e(tr.b.i_not_equal(b, None, m0, z))?;
            tr.guarded(any0, &mut |tr| {
                let (u, z) = (tr.t.u32, tr.u(0));
                let scope = tr.u(spirv::Scope::Device as u32);
                let sem = tr.u(0);
                let p0 = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, w]))?;
                e(tr.b.atomic_or(u, None, p0, scope, sem, m0))?;
                touch_page(tr, marks, w)
            })?;
        } else {
            let scope = tr.u(spirv::Scope::Device as u32);
            let sem = tr.u(0);
            let p0 = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, w]))?;
            e(tr.b.atomic_or(u, None, p0, scope, sem, m0))?;
            touch_page(tr, marks, w)?;
        }
        if n > 1 {
            let any = e(tr.b.i_not_equal(b, None, m1, z))?;
            tr.guarded(any, &mut |tr| {
                let one = tr.u(1);
                let w1 = e(tr.b.i_add(u, None, w, one))?;
                let z = tr.u(0);
                let p1 = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, w1]))?;
                let scope = tr.u(spirv::Scope::Device as u32);
                let sem = tr.u(0);
                e(tr.b.atomic_or(u, None, p1, scope, sem, m1))?;
                if !tr.spec.touch_test {
                    return touch_page(tr, marks, w1);
                }
                // (`Spec::touch_test`: its page only when it is the next.)
                let k31 = tr.u(31);
                let lo = e(tr.b.bitwise_and(u, None, w, k31))?;
                let next = e(tr.b.i_equal(tr.t.bool_, None, lo, k31))?;
                tr.guarded(next, &mut |tr| touch_page(tr, marks, w1))
            })?;
        }
        ok(tr.b.branch(merge))?;
        e(tr.b.begin_block(Some(merge)))?;
        Ok(())
    })
}

/// C5 (`Spec::marks_held`): `bits` for map word `w`, or 0 when the word's
/// page is held (bit `w / 32` of the map's held region, MARK_HELD_AT). The
/// region changes only between batches (the runtime's copies), so a plain
/// load.
fn held_cleared<H: EmissionHook>(tr: &mut T<'_, H>, marks: Word, w: Word, bits: Word) -> R<Word> {
    use crate::kernels::MARK_HELD_AT;
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let (five, k10, k31, one, z) = (tr.u(5), tr.u(10), tr.u(31), tr.u(1), tr.u(0));
    let hw = e(tr.b.shift_right_logical(u, None, w, k10))?;
    let at = tr.u(MARK_HELD_AT);
    let hw = e(tr.b.i_add(u, None, at, hw))?;
    let hp = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, hw]))?;
    let hv = e(tr.b.load(u, None, hp, None, []))?;
    let page = e(tr.b.shift_right_logical(u, None, w, five))?;
    let pbit = e(tr.b.bitwise_and(u, None, page, k31))?;
    let hb = e(tr.b.shift_right_logical(u, None, hv, pbit))?;
    let hb = e(tr.b.bitwise_and(u, None, hb, one))?;
    let held = e(tr.b.i_not_equal(b, None, hb, z))?;
    e(tr.b.select(u, None, held, z, bits))
}

/// `Spec::marks_part`: the active lanes marking map word `w` (bits `m0`,
/// and `m1` in the next word for a store spilling past it; `n` dwords) form
/// a partition by `w`; its lowest lane ORs the partition's bits into the
/// word (and the next) and touches their pages as the other paths do.
fn mark_partitioned<H: EmissionHook>(tr: &mut T<'_, H>, marks: Word, w: Word, m0: Word, m1: Word, n: u32) -> R<()> {
    tr.b.capability(spirv::Capability::GroupNonUniform);
    tr.b.capability(spirv::Capability::GroupNonUniformBallot);
    tr.b.capability(spirv::Capability::GroupNonUniformArithmetic);
    tr.b.capability(spirv::Capability::GroupNonUniformPartitionedEXT);
    tr.b.extension("SPV_NV_shader_subgroup_partitioned");
    if tr.spec.part_twice {
        // (Ballast: the same reduction and OR once more, the page left
        // alone; the bits are set already, the map ends the same.)
        mark_partitioned_or(tr, marks, w, m0, m1, n)?;
    }
    mark_part_lanes(tr, marks, w, m0, m1, n)
}

/// `mark_partitioned` without the page touch (`Spec::part_twice`).
fn mark_partitioned_or<H: EmissionHook>(tr: &mut T<'_, H>, marks: Word, w: Word, m0: Word, m1: Word, n: u32) -> R<()> {
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let sg = tr.u(spirv::Scope::Subgroup as u32);
    let part = e(tr.b.group_non_uniform_partition_ext(tr.t.v4u, None, w))?;
    let or0 = e(tr.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::PartitionedReduceEXT, m0, Some(part)))?;
    let or1 = if n > 1 { Some(e(tr.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::PartitionedReduceEXT, m1, Some(part)))?) } else { None };
    let lead = e(tr.b.group_non_uniform_ballot_find_lsb(u, None, sg, part))?;
    let me = tr.subgroup_lane()?;
    let is_lead = e(tr.b.i_equal(b, None, me, lead))?;
    tr.guarded(is_lead, &mut |tr| {
        let u = tr.t.u32;
        let z = tr.u(0);
        let scope = tr.u(spirv::Scope::Device as u32);
        let sem = tr.u(0);
        let p0 = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, w]))?;
        e(tr.b.atomic_or(u, None, p0, scope, sem, or0))?;
        if let Some(o1) = or1 {
            let one = tr.u(1);
            let w1 = e(tr.b.i_add(u, None, w, one))?;
            let p1 = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, w1]))?;
            e(tr.b.atomic_or(u, None, p1, scope, sem, o1))?;
        }
        Ok(())
    })
}

/// The partitioned reduction over the active lanes by map word `w`, its
/// lowest lane the leader (`mark_lead`).
fn mark_part_lanes<H: EmissionHook>(tr: &mut T<'_, H>, marks: Word, w: Word, m0: Word, m1: Word, n: u32) -> R<()> {
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let sg = tr.u(spirv::Scope::Subgroup as u32);
    let part = e(tr.b.group_non_uniform_partition_ext(tr.t.v4u, None, w))?;
    let or0 = e(tr.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::PartitionedReduceEXT, m0, Some(part)))?;
    let or1 = if n > 1 { Some(e(tr.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::PartitionedReduceEXT, m1, Some(part)))?) } else { None };
    let lead = e(tr.b.group_non_uniform_ballot_find_lsb(u, None, sg, part))?;
    let me = tr.subgroup_lane()?;
    let is_lead = e(tr.b.i_equal(b, None, me, lead))?;
    tr.guarded(is_lead, &mut |tr| mark_lead(tr, marks, w, or0, or1))
}

/// The leader's part of a mark: the OR of the lanes' bits into map word
/// `w` (and the next for `or1`), and the pages touched.
fn mark_lead<H: EmissionHook>(tr: &mut T<'_, H>, marks: Word, w: Word, or0: Word, or1: Option<Word>) -> R<()> {
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let z = tr.u(0);
    if tr.spec.marks_held {
        // (C5: a held page's word has no bits; nothing stored or touched.)
        let any0 = e(tr.b.i_not_equal(b, None, or0, z))?;
        tr.guarded(any0, &mut |tr| {
            let (u, z) = (tr.t.u32, tr.u(0));
            let scope = tr.u(spirv::Scope::Device as u32);
            let sem = tr.u(0);
            let p0 = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, w]))?;
            e(tr.b.atomic_or(u, None, p0, scope, sem, or0))?;
            touch_page(tr, marks, w)
        })?;
    } else {
        let scope = tr.u(spirv::Scope::Device as u32);
        let sem = tr.u(0);
        let p0 = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, w]))?;
        e(tr.b.atomic_or(u, None, p0, scope, sem, or0))?;
        touch_page(tr, marks, w)?;
    }
    if let Some(o1) = or1 {
        let any = e(tr.b.i_not_equal(b, None, o1, z))?;
        tr.guarded(any, &mut |tr| {
            let u = tr.t.u32;
            let one = tr.u(1);
            let w1 = e(tr.b.i_add(u, None, w, one))?;
            let z = tr.u(0);
            let p1 = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, w1]))?;
            let scope = tr.u(spirv::Scope::Device as u32);
            let sem = tr.u(0);
            e(tr.b.atomic_or(u, None, p1, scope, sem, o1))?;
            if !tr.spec.touch_test {
                return touch_page(tr, marks, w1);
            }
            // (`Spec::touch_test`: its page only when it is the next.)
            let k31 = tr.u(31);
            let lo = e(tr.b.bitwise_and(u, None, w, k31))?;
            let next = e(tr.b.i_equal(tr.t.bool_, None, lo, k31))?;
            tr.guarded(next, &mut |tr| touch_page(tr, marks, w1))
        })?;
    }
    Ok(())
}

/// After marking map word `w`: its page's touched bit, and on the page's
/// first touch in the batch its index appended to the touched-page list
/// (`kernels::MARK_LIST_AT`; past MARK_LIST_CAP entries only counted: a
/// range gather takes the rest).
fn touch_page<H: EmissionHook>(tr: &mut T<'_, H>, marks: Word, w: Word) -> R<()> {
    use crate::kernels::MARK_PAGE_BITS_AT;
    if tr.spec.marks_untouched {
        return Ok(());
    }
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let (five, k31, one, z) = (tr.u(5), tr.u(31), tr.u(1), tr.u(0));
    let page = e(tr.b.shift_right_logical(u, None, w, five))?;
    let pw = e(tr.b.shift_right_logical(u, None, page, five))?;
    let at = tr.u(MARK_PAGE_BITS_AT);
    let pw = e(tr.b.i_add(u, None, at, pw))?;
    let pbit = e(tr.b.bitwise_and(u, None, page, k31))?;
    let pb = e(tr.b.shift_left_logical(u, None, one, pbit))?;
    let pp = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, pw]))?;
    if tr.spec.touch_test {
        // (`Spec::touch_test`: a bit found set was set in this batch, its
        // page listed by the store whose atomic found it clear; bits are
        // cleared only by the write-back, between barriers. A stale clear
        // read only costs the atomic. `Spec::touch_twice`, ballast: the
        // test twice, its loads volatile so neither is merged away.)
        let access = tr.spec.touch_twice.then_some(spirv::MemoryAccess::VOLATILE);
        for _ in 0..(1 + tr.spec.touch_twice as u32) {
            let cur = e(tr.b.load(u, None, pp, access, []))?;
            let set = e(tr.b.bitwise_and(u, None, cur, pb))?;
            let clear = e(tr.b.i_equal(b, None, set, z))?;
            tr.guarded(clear, &mut |tr| touch_set(tr, marks, pp, page, pb))?;
        }
        return Ok(());
    }
    touch_set(tr, marks, pp, page, pb)
}

/// `touch_page`'s atomic on the page-bits word `pp` setting bit `pb` of page
/// `page`, and the list append when it found the bit clear.
fn touch_set<H: EmissionHook>(tr: &mut T<'_, H>, marks: Word, pp: Word, page: Word, pb: Word) -> R<()> {
    use crate::kernels::{MARK_LIST_AT, MARK_LIST_CAP};
    let (u, b) = (tr.t.u32, tr.t.bool_);
    let z = tr.u(0);
    let scope = tr.u(spirv::Scope::Device as u32);
    let sem = tr.u(0);
    let old = e(tr.b.atomic_or(u, None, pp, scope, sem, pb))?;
    let had = e(tr.b.bitwise_and(u, None, old, pb))?;
    let first = e(tr.b.i_equal(b, None, had, z))?;
    tr.guarded(first, &mut |tr| {
        let (u, b) = (tr.t.u32, tr.t.bool_);
        let z = tr.u(0);
        let one = tr.u(1);
        let la = tr.u(MARK_LIST_AT);
        let pc = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, la]))?;
        let scope = tr.u(spirv::Scope::Device as u32);
        let sem = tr.u(0);
        let idx = e(tr.b.atomic_i_add(u, None, pc, scope, sem, one))?;
        let capc = tr.u(MARK_LIST_CAP);
        let room = e(tr.b.u_less_than(b, None, idx, capc))?;
        tr.guarded(room, &mut |tr| {
            let u = tr.t.u32;
            let z = tr.u(0);
            let l0 = tr.u(MARK_LIST_AT + 4);
            let li = e(tr.b.i_add(u, None, l0, idx))?;
            let pl = e(tr.b.access_chain(tr.t.sb_u32, None, marks, [z, li]))?;
            ok(tr.b.store(pl, page, None, []))
        })
    })
}

/// `mark_dwords` for a store of `nbytes` (1 or 2) at byte `addr`: the one or
/// two dwords holding them.
fn mark_bytes<H: EmissionHook>(tr: &mut T<'_, H>, r: usize, addr: Word, nbytes: u32) -> R<()> {
    if tr.marks.is_none() {
        return Ok(());
    }
    let u = tr.t.u32;
    let two = tr.u(2);
    let d0 = e(tr.b.shift_right_logical(u, None, addr, two))?;
    if nbytes == 1 {
        return mark_dwords(tr, r, d0, 1);
    }
    // A short at byte 3 of a dword spans two.
    let k3 = tr.u(3);
    let sub = e(tr.b.bitwise_and(u, None, addr, k3))?;
    let spans = e(tr.b.i_equal(tr.t.bool_, None, sub, k3))?;
    let (merge, two_b, one_b) = (tr.b.id(), tr.b.id(), tr.b.id());
    ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(spans, two_b, one_b, []))?;
    e(tr.b.begin_block(Some(two_b)))?;
    mark_dwords(tr, r, d0, 2)?;
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(one_b)))?;
    mark_dwords(tr, r, d0, 1)?;
    ok(tr.b.branch(merge))?;
    e(tr.b.begin_block(Some(merge)))?;
    Ok(())
}

/// Shared MUBUF/GLOBAL semantics on a raw storage buffer at byte `addr`
/// (resource `r`).
#[allow(clippy::too_many_arguments)]
fn mem_access<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, name: &str, r: usize, var: Word, addr: Word, fmt: u16, dst_sel: u16) -> R<()> {
    let u = tr.t.u32;
    let vd = match ins.enc {
        Enc::Global | Enc::Flat | Enc::Scratch => {
            if name.contains("_store") || name.contains("_atomic") {
                ins.flat_data() as u32
            } else {
                ins.vdst() as u32
            }
        }
        _ => ins.vdst() as u32,
    };
    let rdst = ins.vdst() as u32;
    let two = tr.u(2);
    use checks::MemForm::*;
    match decisions::buffer_form(&mut tr.emission, Some(ins.pc), name) {
        FormatLoad(comps) => {
            if !decisions::buffer_load_d16(&mut tr.emission, Some(ins.pc), comps) {
                tr.warn(format!("{:#x}: {name} unsupported", ins.pc));
                return Ok(());
            }
            let n = comps.len();
            let v = if fmt == super::FORMAT_RT as u16 {
                load_formatted_rt(tr, var, addr, n)?
            } else {
                let v = load_formatted(tr, var, addr, fmt, ins.pc)?;
                let fm = format::gfx10(fmt);
                // MTBUF loads also ignore the V# selectors. Table 31 gives X000, XY00, XYZ0 or XYZW.
                let dst_sel = if ins.enc == Enc::Mtbuf {
                    let channels = fm.map_or(0, |f| f.components());
                    super::FMT_IDENTITY_SEL as u16 & ((1u16 << (3 * channels)) - 1)
                } else {
                    dst_sel
                };
                apply_dst_sel(tr, v, dst_sel, fm.is_none_or(|f| f.num.is_float()))
            };
            for (k, x) in v.iter().enumerate().take(n) {
                tr.set_vreg(vd + k as u32, *x)?;
            }
            return Ok(());
        }
        FormatStore(comps) => {
            if !decisions::buffer_store_d16(&mut tr.emission, Some(ins.pc), comps) {
                tr.warn(format!("{:#x}: {name} unsupported", ins.pc));
                return Ok(());
            }
            let n = comps.len() as u32;
            let mut vals = Vec::new();
            for k in 0..n {
                vals.push(tr.store_vreg(vd + k)?);
            }
            let act = tr.active()?;
            // (`FORMAT_RT`: packed per the format the V# names when the program
            // runs, since 2026-11-18; before, the runtime kept stored buffers'
            // formats in the spec and every format a dispatch bound took a
            // translation of its own.)
            if fmt == super::FORMAT_RT as u16 {
                return tr.guarded(act, &mut |tr| store_formatted_rt(tr, var, addr, &vals, r));
            }
            let size = storage_buffer_format(fmt).map(|f| f.bytes());
            let dst_sel = (ins.enc == Enc::Mubuf).then_some(dst_sel);
            return tr.guarded(act, &mut |tr| {
                store_formatted(tr, var, addr, &vals, fmt, dst_sel, ins.pc)?;
                match size {
                    Some(sz) if sz >= 4 => {
                        let two = tr.u(2);
                        let d0 = e(tr.b.shift_right_logical(tr.t.u32, None, addr, two))?;
                        mark_dwords(tr, r, d0, sz.div_ceil(4))
                    }
                    Some(sz) => mark_bytes(tr, r, addr, sz),
                    None => Ok(()),
                }
            });
        }
        Load(kind) => {
            use checks::LoadForm::*;
            match decisions::buffer_load(&mut tr.emission, Some(ins.pc), kind) {
                Narrow => {
                    let nb = if kind.ends_with("byte") { 1 } else { 2 };
                    let raw = load_bytes(tr, var, addr, nb)?;
                    let r = if kind.starts_with('s') {
                        let z = tr.u(0);
                        let w = tr.u(nb * 8);
                        e(tr.b.bit_field_s_extract(u, None, raw, z, w))?
                    } else {
                        raw
                    };
                    tr.set_vreg(rdst, r)?;
                }
                Dwords(n) => {
                    let vals = load_dwords(tr, var, addr, n, false)?;
                    for (k, v) in vals.into_iter().enumerate() {
                        tr.set_vreg(rdst + k as u32, v)?;
                    }
                }
                Half => {
                    let nb = if kind.contains("byte") { 1 } else { 2 };
                    let raw = load_bytes(tr, var, addr, nb)?;
                    let val = if kind.starts_with('s') && nb == 1 {
                        let z = tr.u(0);
                        let w = tr.u(8);
                        let s = e(tr.b.bit_field_s_extract(u, None, raw, z, w))?;
                        let m = tr.u(0xFFFF);
                        e(tr.b.bitwise_and(u, None, s, m))?
                    } else {
                        raw
                    };
                    let old = tr.vreg(rdst)?;
                    let r = if kind.ends_with("_hi") {
                        let k16 = tr.u(16);
                        let hs = e(tr.b.shift_left_logical(u, None, val, k16))?;
                        let m = tr.u(0xFFFF);
                        let lo = e(tr.b.bitwise_and(u, None, old, m))?;
                        e(tr.b.bitwise_or(u, None, lo, hs))?
                    } else {
                        let m = tr.u(0xFFFF_0000);
                        let hi = e(tr.b.bitwise_and(u, None, old, m))?;
                        e(tr.b.bitwise_or(u, None, hi, val))?
                    };
                    tr.set_vreg(rdst, r)?;
                }
                _ => tr.warn(format!("{:#x}: unsupported {name}", ins.pc)),
            }
            return Ok(());
        }
        Store(kind) => {
            use checks::StoreForm::*;
            let act = tr.active()?;
            let mut unsupported = false;
            tr.guarded(act, &mut |tr| {
                match decisions::buffer_store(&mut tr.emission, Some(ins.pc), kind) {
                    Dwords(n) => {
                        let mut vals = Vec::new();
                        for k in 0..n {
                            vals.push(tr.store_vreg(vd + k)?);
                        }
                        // (The dword index before the store: the order of the
                        // modules the pipeline store holds since 2026-11-04.)
                        let two = tr.u(2);
                        let d0 = e(tr.b.shift_right_logical(u, None, addr, two))?;
                        store_dwords(tr, var, addr, &vals)?;
                        mark_dwords(tr, r, d0, n)?;
                    }
                    Narrow => {
                        let nb = if kind.starts_with("byte") { 1 } else { 2 };
                        let mut v = tr.vreg(vd)?;
                        if kind.ends_with("_hi") {
                            let k16 = tr.u(16);
                            v = e(tr.b.shift_right_logical(u, None, v, k16))?;
                        }
                        store_bytes(tr, var, addr, v, nb)?;
                        mark_bytes(tr, r, addr, nb)?;
                    }
                    _ => unsupported = true,
                }
                Ok(())
            })?;
            if unsupported {
                tr.warn(format!("{:#x}: unsupported {name}", ins.pc));
            }
            return Ok(());
        }
        Atomic(op) => {
            if !decisions::buffer_atomic(&mut tr.emission, Some(ins.pc), op) {
                tr.warn(format!("{:#x}: unsupported {name}", ins.pc));
                return Ok(());
            }
            let idx = e(tr.b.shift_right_logical(u, None, addr, two))?;
            let (p, inr) = dword_ref(tr, var, idx)?;
            let v = tr.vreg(vd)?;
            let cmp = if op == "cmpswap" { Some(tr.vreg(vd + 1)?) } else { None };
            let glc = match ins.enc {
                Enc::Global => bits(ins.w0, 16, 1) != 0,
                _ => bits(ins.w0, 14, 1) != 0,
            };
            let act = tr.active()?;
            // Address mode: an atomic outside the bound range does nothing.
            let act = match inr {
                Some(c) => e(tr.b.logical_and(tr.t.bool_, None, act, c))?,
                None => act,
            };
            let ret = if ins.enc == Enc::Global { rdst } else { vd };
            tr.guarded(act, &mut |tr| {
                if let Some(old) = atomic_op(tr, op, p, spirv::Scope::Device, v, cmp)? {
                    if glc {
                        tr.set_vreg_raw(ret, old)?;
                    }
                }
                mark_dwords(tr, r, idx, 1)
            })?;
            return Ok(());
        }
        Unsupported => {
            tr.warn(format!("{:#x}: unsupported {name}", ins.pc));
            Ok(())
        }
    }
}

// ---------------------------------------------------------------------------
// Images

/// Coordinate count of an instruction DIM (MIMG dim field).
pub(super) fn inst_dim(d: u32) -> ImageDim {
    match d {
        0 => ImageDim::D1,
        1 => ImageDim::D2,
        2 => ImageDim::D3,
        3 => ImageDim::Cube,
        4 => ImageDim::D1Array,
        5 => ImageDim::D2Array,
        6 => ImageDim::D2Msaa,
        _ => ImageDim::D2MsaaArray,
    }
}

fn coord_count(dim: ImageDim) -> u32 {
    match dim {
        ImageDim::D1 => 1,
        ImageDim::D2 | ImageDim::D1Array => 2,
        ImageDim::D3 | ImageDim::D3OrD2 | ImageDim::Cube | ImageDim::D2Array | ImageDim::D2Msaa | ImageDim::CubeArray => 3,
        ImageDim::D2MsaaArray => 4,
    }
}

fn is_array(dim: ImageDim) -> bool {
    matches!(dim, ImageDim::D1Array | ImageDim::D2Array | ImageDim::D2MsaaArray | ImageDim::CubeArray)
}

fn is_msaa(dim: ImageDim) -> bool {
    matches!(dim, ImageDim::D2Msaa | ImageDim::D2MsaaArray)
}

/// The refusal of a `_mip` image form on a multisampled MIMG DIM (6 = 2D_MSAA, 7 = 2D_MSAA_ARRAY). RDNA2 ISA 8.2.3, Table 42 "Image Opcodes with
/// No Sampler": `load / store / atomics` have the rows "2D MSAA: x, y, fragid" and "2D Array MSAA: x, y, slice, fragid"; `load_mip / store_mip`
/// have rows for 1D, 1D array, 2D, 2D array, 3D and cube only, each ending in `mipid`. The text defines no address for a mip form of a multisampled
/// image, so none is invented: a named refusal of the instruction.
pub const MSAA_MIP_FORM: &str = "image_msaa_mip_form_undefined";

/// The sample index of an image access to a multisampled resource: the `Sample` image operand of SPIR-V `OpImageFetch`, `OpImageRead`,
/// `OpImageWrite` and the `Sample` operand of `OpImageTexelPointer` ("Sample ... selects the sample of a multisampled image"; Vulkan, shader
/// image access: a multisampled image is read and written one sample at a time).
///
/// Where the instruction's DIM is multisampled too the index is the instruction's own address: RDNA2 ISA 8.2.3 Table 42, `load / store / atomics`,
/// 2D MSAA (x, y, fragid) and 2D Array MSAA (x, y, slice, fragid): the fragment id is the LAST address component (`coord_count`; a 16-bit address
/// (A16) holds it unpacked like the others, `Addr::take_int`). A multisampled resource addressed by a DIM that has no fragment id (a learned spec of a
/// resource the code reads with another DIM) keeps the one sample it always had, sample 0. A DIM with a fragment id on a resource that is not
/// multisampled has no sample to select: `None` (the id is dropped by `int_coord`, as before).
///
/// A fragment id at or past the resource's sample count: the text defines no result. It is an address component like x and y, and Vulkan's
/// "Texel Coordinate Validation" counts a sample index outside the image's range as an out of bounds access, which `robustImageAccess2` (enabled where
/// the device offers it) makes read as zero and drop on write; no run-time check is added here (best evidence, named).
fn ms_sample<H: EmissionHook>(tr: &mut T<'_, H>, idim: ImageDim, rdim: ImageDim, cs: &[Word]) -> Option<Word> {
    if !is_msaa(rdim) {
        return None;
    }
    Some(if is_msaa(idim) { cs[coord_count(idim) as usize - 1] } else { tr.i(0) })
}

/// The image operands that carry `sample`.
fn ms_operands(sample: Option<Word>) -> (Option<ImageOperands>, Vec<Operand>) {
    match sample {
        Some(s) => (Some(ImageOperands::SAMPLE), vec![Operand::IdRef(s)]),
        None => (None, Vec::new()),
    }
}

/// Address VGPR `k` of an image instruction (NSA or contiguous).
fn addr_vgpr(ins: &Inst, k: u32) -> u32 {
    let nsa = bits(ins.w0, 1, 2);
    if nsa == 0 || k == 0 { bits(ins.w1, 0, 8) + if nsa == 0 { k } else { 0 } } else { ins.nsa[(k - 1) as usize] as u32 }
}

struct Addr<'i> {
    ins: &'i Inst,
    next: u32,
}

impl Addr<'_> {
    fn take<H: EmissionHook>(&mut self, tr: &mut T<'_, H>) -> R<Word> {
        let r = addr_vgpr(self.ins, self.next);
        self.next += 1;
        tr.vreg(r)
    }

    /// The next integer address component of an A16 instruction: 16-bit
    /// values packed two per address VGPR (low half first), zero-extended.
    fn take_u16<H: EmissionHook>(&mut self, tr: &mut T<'_, H>) -> R<Word> {
        let u = tr.t.u32;
        let r = addr_vgpr(self.ins, self.next / 2);
        let hi = self.next % 2 == 1;
        self.next += 1;
        let v = tr.vreg(r)?;
        if hi {
            let k16 = tr.u(16);
            e(tr.b.shift_right_logical(u, None, v, k16))
        } else {
            let m = tr.u(0xFFFF);
            e(tr.b.bitwise_and(u, None, v, m))
        }
    }

    /// The next integer address component (A16 or 32-bit).
    fn take_int<H: EmissionHook>(&mut self, tr: &mut T<'_, H>, a16: bool) -> R<Word> {
        if a16 { self.take_u16(tr) } else { self.take(tr) }
    }
}

/// D16 store data: component `k` (of the enabled ones) is the 16-bit half
/// `k % 2` of data VGPR `vd + k / 2`, converted for the image class (f16 to
/// f32, zero- or sign-extended integers).
fn d16_component<H: EmissionHook>(tr: &mut T<'_, H>, vd: u32, k: u32, class: NumClass) -> R<Word> {
    let u = tr.t.u32;
    let raw = tr.store_vreg(vd + k / 2)?;
    let hi = k % 2 == 1;
    Ok(match class {
        NumClass::Float => super::alu::half_to_f(tr, raw, hi)?,
        NumClass::Any => unreachable!("an image variable has a concrete class"),
        NumClass::Uint => {
            if hi {
                let k16 = tr.u(16);
                e(tr.b.shift_right_logical(u, None, raw, k16))?
            } else {
                let m = tr.u(0xFFFF);
                e(tr.b.bitwise_and(u, None, raw, m))?
            }
        }
        NumClass::Sint => {
            let i = tr.to_i(raw)?;
            let off = tr.u(if hi { 16 } else { 0 });
            let w16 = tr.u(16);
            e(tr.b.bit_field_s_extract(tr.t.i32, None, i, off, w16))?
        }
    })
}

/// Integer coordinates (instruction layout) adapted to the host image type:
/// 1D images are 2D on the host (y = 0); array layers are dropped or added.
fn int_coord<H: EmissionHook>(tr: &mut T<'_, H>, idim: ImageDim, rdim: ImageDim, cs: Vec<Word>) -> R<Word> {
    let mut xy: Vec<Word> = Vec::new();
    let n_space = match idim {
        ImageDim::D1 | ImageDim::D1Array => 1,
        ImageDim::D3 | ImageDim::Cube => 3,
        _ => 2,
    };
    for c in cs.iter().take(n_space) {
        xy.push(*c);
    }
    let layer = if is_array(idim) { cs.get(n_space).copied() } else { None };
    if matches!(rdim, ImageDim::D1 | ImageDim::D1Array | ImageDim::D2 | ImageDim::D2Array | ImageDim::D2Msaa | ImageDim::D2MsaaArray) {
        while xy.len() < 2 {
            xy.push(tr.i(0));
        }
        xy.truncate(2);
    }
    // A 3D resource addressed by a 1D or 2D instruction (a 2D-array one in a
    // learned spec of cs 0xe890e8e2b31bf06f): its slice is the depth, else 0.
    if rdim == ImageDim::D3 && xy.len() < 3 {
        if let Some(l) = layer.filter(|_| xy.len() == 2) {
            xy.push(l);
        }
        while xy.len() < 3 {
            xy.push(tr.i(0));
        }
    }
    if is_array(rdim) {
        let l = match layer {
            Some(l) => l,
            None => tr.i(0),
        };
        xy.push(l);
    }
    let cty = match xy.len() {
        1 => tr.t.i32,
        2 => tr.t.v2i,
        3 => tr.t.v3i,
        _ => tr.t.v4i,
    };
    if xy.len() == 1 { Ok(xy[0]) } else { e(tr.b.composite_construct(cty, None, xy)) }
}

/// Sample 0 of a multisampled image at the texel normalized coordinates
/// (u, v[, layer]) fall in (clamped to the image), for sampling
/// instructions on multisampled resources.
fn ms_fetch<H: EmissionHook>(tr: &mut T<'_, H>, image: Word, coord: Word, arrayed: bool, res_ty: Word) -> R<Word> {
    let (f, i) = (tr.t.f32, tr.t.i32);
    let sty = if arrayed { tr.t.v3i } else { tr.t.v2i };
    let size = e(tr.b.image_query_size(sty, None, image))?;
    let (zero, one) = (tr.i(0), tr.i(1));
    let mut parts = Vec::new();
    for k in 0..2 {
        let n = e(tr.b.composite_extract(i, None, size, [k]))?;
        let nf = e(tr.b.convert_s_to_f(f, None, n))?;
        let c = e(tr.b.composite_extract(f, None, coord, [k]))?;
        let s = e(tr.b.f_mul(f, None, c, nf))?;
        let fl = tr.glsl1(f, GLOp::Floor, s)?;
        let v = e(tr.b.convert_f_to_s(i, None, fl))?;
        let hi = e(tr.b.i_sub(i, None, n, one))?;
        parts.push(tr.glsl3(i, GLOp::SClamp, v, zero, hi)?);
    }
    if arrayed {
        let c = e(tr.b.composite_extract(f, None, coord, [2]))?;
        let r = tr.glsl1(f, GLOp::RoundEven, c)?;
        parts.push(e(tr.b.convert_f_to_s(i, None, r))?);
    }
    let ic = e(tr.b.composite_construct(sty, None, parts))?;
    e(tr.b.image_fetch(res_ty, None, image, ic, Some(ImageOperands::SAMPLE), [Operand::IdRef(zero)]))
}

/// Cube coordinates (s+1.5, t+1.5, face) -> direction vector.
fn cube_dir<H: EmissionHook>(tr: &mut T<'_, H>, s: Word, t: Word, face: Word) -> R<Word> {
    let f = tr.t.f32;
    let bt = tr.t.bool_;
    let k15 = tr.f(1.5);
    let two = tr.f(2.0);
    let sc0 = e(tr.b.f_sub(f, None, s, k15))?;
    let tc0 = e(tr.b.f_sub(f, None, t, k15))?;
    let sc = e(tr.b.f_mul(f, None, sc0, two))?;
    let tc = e(tr.b.f_mul(f, None, tc0, two))?;
    let one = tr.f(1.0);
    let m1 = tr.f(-1.0);
    let nsc = e(tr.b.f_negate(f, None, sc))?;
    let ntc = e(tr.b.f_negate(f, None, tc))?;
    let fr = tr.glsl1(f, GLOp::RoundEven, face)?;
    // face: 0 +X, 1 -X, 2 +Y, 3 -Y, 4 +Z, 5 -Z
    let faces = [[one, ntc, nsc], [m1, ntc, sc], [sc, one, tc], [sc, m1, ntc], [sc, ntc, one], [nsc, ntc, m1]];
    let mut out = Vec::new();
    for c in 0..3 {
        let mut v = faces[5][c];
        for k in (0..5).rev() {
            let kf = tr.f(k as f32);
            let is = e(tr.b.f_ord_equal(bt, None, fr, kf))?;
            v = e(tr.b.select(f, None, is, faces[k][c], v))?;
        }
        out.push(v);
    }
    e(tr.b.composite_construct(tr.t.v3f, None, out))
}

pub fn image<const REPLAY: bool, H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, observer: &mut Observer<REPLAY, impl FnMut(Visit)>) -> R<()> {
    let name = ins.name().unwrap_or("");
    if tr.strict_pops {
        super::emit::image_dmask(ins, name, &mut tr.emission).map_err(|why| format!("{why} at {:#x}", ins.pc))?;
    }
    // A `NumClass::Any` resource: the float, sint or uint variable by the class dword the draw wrote into the resource's
    // info block (0, 1, 2; any other value takes the float one). One uniform switch per instruction; the path that runs is
    // the instruction translated for that class, as a resource of that class would have it.
    if let Some(&(ri, _)) = tr.plan.inst_res.get(&ins.pc) {
        if let Some([sint, uint]) = tr.image_class_alts.get(&ri).copied() {
            let main = tr.images[&ri];
            // A table: the class is the entry's own (the bits of the table block entry the lane selects, `TABLE_CLASS_SHIFT`), so the
            // switch is per lane; the slot is read once for the three variants. A plain image: the class dword of its bind block.
            let class = match tr.image_tables.get(&ri).copied() {
                Some(pc) => {
                    let (slot, class) = table_slot_class(tr, ins, pc, ri)?;
                    tr.table_slot_pending = Some(slot);
                    class
                }
                None => tr.res_info(ri, super::IMAGE_CLASS_INFO)?,
            };
            let (merge, b_float, b_sint, b_uint) = (tr.b.id(), tr.b.id(), tr.b.id(), tr.b.id());
            ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
            ok(tr.b.switch(class, b_float, [(Operand::LiteralBit32(1), b_sint), (Operand::LiteralBit32(2), b_uint)]))?;
            for (block, variant) in [(b_float, main), (b_sint, sint), (b_uint, uint)] {
                e(tr.b.begin_block(Some(block)))?;
                tr.images.insert(ri, variant);
                let r = image_with(tr, ins, name, observer);
                tr.images.insert(ri, main);
                r?;
                ok(tr.b.branch(merge))?;
            }
            e(tr.b.begin_block(Some(merge)))?;
            tr.table_slot_pending = None;
            return Ok(());
        }
    }
    // An `ImageDim::D3OrD2` resource: the 3D variable when the T#'s TYPE
    // (word 3 bits 28-31) is 3D (10), else its 2D one.
    if let Some(&(ri, _)) = tr.plan.inst_res.get(&ins.pc) {
        if let Some(alt) = tr.image_alts.get(&ri).copied() {
            let main = tr.images[&ri];
            let (u, bt) = (tr.t.u32, tr.t.bool_);
            let w3 = tr.sreg(ins.mimg_srsrc() as u32 + 3)?;
            let k28 = tr.u(28);
            let ty = e(tr.b.shift_right_logical(u, None, w3, k28))?;
            let k10 = tr.u(10);
            let is3d = e(tr.b.i_equal(bt, None, ty, k10))?;
            let (merge, then_b, else_b) = (tr.b.id(), tr.b.id(), tr.b.id());
            ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
            ok(tr.b.branch_conditional(is3d, then_b, else_b, []))?;
            e(tr.b.begin_block(Some(then_b)))?;
            image_with(tr, ins, name, observer)?;
            ok(tr.b.branch(merge))?;
            e(tr.b.begin_block(Some(else_b)))?;
            tr.images.insert(ri, alt);
                let r = image_with(tr, ins, name, observer);
            tr.images.insert(ri, main);
            r?;
            ok(tr.b.branch(merge))?;
            e(tr.b.begin_block(Some(merge)))?;
            return Ok(());
        }
    }
    image_with(tr, ins, name, observer)
}

/// An image instruction on the variable `tr.images` holds for its resource.
fn image_with<const REPLAY: bool, H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, name: &str, observer: &mut Observer<REPLAY, impl FnMut(Visit)>) -> R<()> {
    let u = tr.t.u32;
    let f = tr.t.f32;
    let Some((ri, si)) = decisions::image_resource(&mut tr.emission, Some(ins.pc), tr.plan, ins) else { return Err(format!("{:#x}: image op without resource", ins.pc)) };
    let (var, img_ty, rdim, class, storage, depth, mips, bind) = {
        let ir = &tr.images[&ri];
        (ir.var, ir.img_ty, ir.dim, ir.class, ir.storage, ir.depth, ir.mips, ir.bind)
    };
    // 16-bit addresses (A16) and data (D16): image_load / image_store only.
    let (a16, d16) = (ins.mimg_a16(), ins.mimg_d16());
    if !decisions::image_packed(&mut tr.emission, Some(ins.pc), name, a16, d16) {
        tr.warn(format!("{:#x}: {name} with a16/d16 unsupported: image_a16_d16_unsupported (translated for image_load, image_load_mip, image_store, image_store_mip only)", ins.pc));
        return Ok(());
    }
    let idim = inst_dim(ins.mimg_dim());
    let vd = ins.vdst() as u32;
    let dmask = ins.mimg_dmask();
    let res_ty = match class {
        NumClass::Float => tr.t.v4f,
        NumClass::Sint => tr.t.v4i,
        NumClass::Uint => tr.t.v4u,
        NumClass::Any => unreachable!("an image variable has a concrete class"),
    };
    let comp_ty = match class {
        NumClass::Float => f,
        NumClass::Sint => tr.t.i32,
        NumClass::Uint => u,
        NumClass::Any => unreachable!("an image variable has a concrete class"),
    };
    let table = tr.image_tables.get(&ri).copied();
    // The pointer to the image variable's element (an atomic's texel pointer is made from it), where the instruction has one.
    let mut element: Option<Word> = None;
    let mut image_slot = None;
    let image = match table {
        Some(pc) => {
            // The T# came from a table at a run-time offset: index the array
            // of its entries (32 bytes each), per invocation.
            let idx = match tr.table_slot_pending {
                Some(slot) => slot,
                None if tr.spec.bindless => table_slot(tr, ins, pc, ri)?,
                None => table_index(tr, ins, pc)?,
            };
            image_slot = Some(idx);
            let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, img_ty);
            let p = e(tr.b.access_chain(pt, None, var, [idx]))?;
            tr.b.decorate(p, Decoration::NonUniform, []);
            element = Some(p);
            let img = e(tr.b.load(img_ty, None, p, None, []))?;
            tr.b.decorate(img, Decoration::NonUniform, []);
            img
        }
        // A storage image bound per mip level: the first view (the T#'s
        // base level); image_store_mip and image_load_mip select their own.
        None if mips => {
            if bind.is_some() {
                let z = tr.u(0);
                mip_view(tr, var, img_ty, z, bind)?
            } else {
                let z = tr.u(0);
                let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, img_ty);
                let p = e(tr.b.access_chain(pt, None, var, [z]))?;
                e(tr.b.load(img_ty, None, p, None, []))?
            }
        }
        None if bind.is_some() => {
            // An element of the bindless table, at the index the SGPR data's bind block holds.
            let idx = tr.sgpr_data(bind.unwrap_or_default())?;
            image_slot = Some(idx);
            let p = tr.bindless_element_at_index(var, img_ty, idx)?;
            element = Some(p);
            e(tr.b.load(img_ty, None, p, None, []))?
        }
        None => {
            element = Some(var);
            e(tr.b.load(img_ty, None, var, None, []))?
        }
    };
    // Writes dmask-selected components of a vec4 result to consecutive VGPRs.
    // Gathers return four texels (four VGPRs) of the component dmask selects.
    let out_mask = if name.starts_with("image_gather4") { 0xF } else { dmask };
    let write_result = |tr: &mut T<'_, H>, res: Word| -> R<()> {
        let mut k = 0;
        for c in 0..4 {
            if out_mask & (1 << c) != 0 {
                let x = e(tr.b.composite_extract(comp_ty, None, res, [c]))?;
                let xu = tr.to_u(x)?;
                tr.set_vreg(vd + k, xu)?;
                k += 1;
            }
        }
        Ok(())
    };
    let mut ad = Addr { ins, next: 0 };
    use checks::ImageForm::*;
    match decisions::image_form(&mut tr.emission, Some(ins.pc), name) {
        Load => {
            if name == "image_load_mip" && is_msaa(idim) {
                return Err(format!("{:#x}: {name} on a multisampled dimension: {MSAA_MIP_FORM}", ins.pc));
            }
            let mut cs = Vec::new();
            for _ in 0..coord_count(idim) {
                let v = ad.take_int(tr, a16)?;
                cs.push(tr.to_i(v)?);
            }
            if let Some(at) = clamped_slice(idim, rdim) && let Some(&l) = cs.get(at) {
                cs[at] = slice_clamp(tr, ins, image, l, Layers::of(storage, rdim))?;
            }
            let sample = ms_sample(tr, idim, rdim, &cs);
            let coord = int_coord(tr, idim, rdim, cs)?;
            // The level operand's raw dword (`lodfeed::after_operand` counts it).
            let mut level_raw = None;
            let res = if storage {
                // image_load_mip reads the level its operand selects.
                let img = if mips && name == "image_load_mip" {
                    let lod = ad.take_int(tr, a16)?;
                    level_raw = Some(lod);
                    mip_view(tr, var, img_ty, lod, bind)?
                } else {
                    image
                };
                let (ops, extra) = ms_operands(sample);
                e(tr.b.image_read(res_ty, None, img, coord, ops, extra))?
            } else if is_msaa(rdim) {
                let (ops, extra) = ms_operands(sample);
                e(tr.b.image_fetch(res_ty, None, image, coord, ops, extra))?
            } else {
                let lod = if name == "image_load_mip" {
                    let v = ad.take_int(tr, a16)?;
                    level_raw = Some(v);
                    tr.to_i(v)?
                } else {
                    tr.i(0)
                };
                e(tr.b.image_fetch(res_ty, None, image, coord, Some(ImageOperands::LOD), [Operand::IdRef(lod)]))?
            };
            if tr.spec.bindless && tr.spec.lod_stats {
                super::lodfeed::after_operand(tr, ins, level_raw, observer)?;
            }
            if d16 {
                // Enabled components packed as 16-bit halves, two per VGPR.
                let mut halves = Vec::new();
                for c in 0..4 {
                    if dmask & (1 << c) == 0 {
                        continue;
                    }
                    let x = e(tr.b.composite_extract(comp_ty, None, res, [c]))?;
                    let h = match class {
                        NumClass::Float => super::alu::f_to_half(tr, x)?,
                        _ => {
                            let xu = tr.to_u(x)?;
                            let m = tr.u(0xFFFF);
                            e(tr.b.bitwise_and(u, None, xu, m))?
                        }
                    };
                    halves.push(h);
                }
                for (k, pair) in halves.chunks(2).enumerate() {
                    let v = if pair.len() == 2 {
                        let k16 = tr.u(16);
                        let hi = e(tr.b.shift_left_logical(u, None, pair[1], k16))?;
                        e(tr.b.bitwise_or(u, None, pair[0], hi))?
                    } else {
                        pair[0]
                    };
                    tr.set_vreg(vd + k as u32, v)?;
                }
                return Ok(());
            }
            write_result(tr, res)
        }
        Store => {
            if !decisions::image_write(&mut tr.emission, Some(ins.pc), storage) {
                return Err(format!("{:#x}: image_store to a non-storage image", ins.pc));
            }
            if name == "image_store_mip" && is_msaa(idim) {
                return Err(format!("{:#x}: {name} on a multisampled dimension: {MSAA_MIP_FORM}", ins.pc));
            }
            let mut cs = Vec::new();
            for _ in 0..coord_count(idim) {
                let v = ad.take_int(tr, a16)?;
                cs.push(tr.to_i(v)?);
            }
            // image_store_mip writes the level its operand selects, counted
            // from the T#'s base level; past its last level nothing is
            // written.
            let mut target = image;
            let mut in_range = None;
            let mut level_raw = None;
            if name == "image_store_mip" {
                let lod = ad.take_int(tr, a16)?;
                level_raw = Some(lod);
                if decisions::image_mip(&mut tr.emission, Some(ins.pc), mips) {
                    target = mip_view(tr, var, img_ty, lod, bind)?;
                    in_range = Some(mip_in_range(tr, ins, lod)?);
                } else {
                    tr.warn(format!("{:#x}: image_store_mip writes the bound mip level", ins.pc));
                }
            }
            if let Some(at) = clamped_slice(idim, rdim) && let Some(&l) = cs.get(at) {
                cs[at] = slice_clamp(tr, ins, image, l, Layers::of(storage, rdim))?;
            }
            let sample = ms_sample(tr, idim, rdim, &cs);
            let coord = int_coord(tr, idim, rdim, cs)?;
            let mut comps = Vec::new();
            let mut k = 0;
            for c in 0..4 {
                if d16 {
                    let v = if dmask & (1 << c) != 0 {
                        let x = d16_component(tr, vd, k, class)?;
                        k += 1;
                        x
                    } else {
                        match class {
                            NumClass::Float => tr.f(0.0),
                            NumClass::Sint => tr.i(0),
                            NumClass::Uint => tr.u(0),
                            NumClass::Any => unreachable!("an image variable has a concrete class"),
                        }
                    };
                    comps.push(v);
                    continue;
                }
                let v = if dmask & (1 << c) != 0 {
                    let x = tr.store_vreg(vd + k)?;
                    k += 1;
                    x
                } else {
                    tr.u(0)
                };
                comps.push(match class {
                    NumClass::Float => tr.to_f(v)?,
                    NumClass::Sint => tr.to_i(v)?,
                    NumClass::Uint => v,
                    NumClass::Any => unreachable!("an image variable has a concrete class"),
                });
            }
            let texel = e(tr.b.composite_construct(res_ty, None, comps))?;
            let mut act = tr.active()?;
            if let Some(k) = in_range {
                act = e(tr.b.logical_and(tr.t.bool_, None, act, k))?;
            }
            // A multisampled storage image is written one sample at a time: `OpImageWrite` with the `Sample` image operand (SPIR-V; the form the
            // engine's own `kernels::msaa_image_store` uses on a device that enables `shaderStorageImageMultisample`, Vulkan
            // VUID-VkImageCreateInfo-usage-00968).
            let (ops, extra) = ms_operands(sample);
            tr.guarded(act, &mut |tr| ok(tr.b.image_write(target, coord, texel, ops, extra.clone())))?;
            if tr.spec.bindless && tr.spec.lod_stats {
                super::lodfeed::after_operand(tr, ins, level_raw, observer)?;
            }
            Ok(())
        }
        Atomic(op) => {
            // RDNA2 ISA, MIMG atomics: "tmp = MEM[ADDR]; MEM[ADDR] = op(tmp, DATA); RETURN_DATA = tmp" on 32 bits, the
            // pre-op value returned into VDATA where GLC is set; image_atomic_cmpswap takes DATA[0] = src, DATA[1] = cmp.
            // SPIR-V `OpAtomic*` on `OpImageTexelPointer`: the image is 2D/3D/... of format R32ui or R32i (declared so where
            // `Resource::atomic`), the texel at the coordinate, sample 0 (the fragment id on a multisampled one).
            let Some(el) = decisions::image_atomic_view(&mut tr.emission, Some(ins.pc), element, storage, mips, class) else {
                return Err(format!("{:#x}: {name} needs a 32-bit integer storage image (class {class:?})", ins.pc));
            };
            if !decisions::image_atomic_form(&mut tr.emission, Some(ins.pc), op) {
                tr.warn(format!("{:#x}: unsupported {name}: image_atomic_form_unsupported (translated: swap, cmpswap, add, sub, smin, umin, smax, umax, and, or, xor)", ins.pc));
                return Ok(());
            }
            let mut cs = Vec::new();
            for _ in 0..coord_count(idim) {
                let v = ad.take_int(tr, a16)?;
                cs.push(tr.to_i(v)?);
            }
            if let Some(at) = clamped_slice(idim, rdim) && let Some(&l) = cs.get(at) {
                cs[at] = slice_clamp(tr, ins, image, l, Layers::of(storage, rdim))?;
            }
            let sample = ms_sample(tr, idim, rdim, &cs);
            let coord = int_coord(tr, idim, rdim, cs)?;
            let signed = class == NumClass::Sint;
            let data = tr.vreg(vd)?;
            let cmp = if op == "cmpswap" { Some(tr.vreg(vd + 1)?) } else { None };
            let (data, cmp) = if signed { (tr.to_i(data)?, cmp.map(|c| tr.to_i(c)).transpose()?) } else { (data, cmp) };
            let glc = ins.glc();
            let act = tr.active()?;
            let pty = tr.b.type_pointer(None, StorageClass::Image, comp_ty);
            // SPIR-V `OpImageTexelPointer`: "Sample ... the sample number of a multisampled image" (0 for a single-sample one). The fragment id of a
            // multisampled DIM is the instruction's own (`ms_sample`).
            let sample = match sample {
                Some(s) => s,
                None => tr.u(0),
            };
            tr.guarded(act, &mut |tr| {
                let texel = e(tr.b.image_texel_pointer(pty, None, el, coord, sample))?;
                if table.is_some() || bind.is_some() {
                    tr.b.decorate(texel, Decoration::NonUniform, []);
                }
                if let Some(old) = atomic_op_in(tr, comp_ty, op, texel, spirv::Scope::Device, data, cmp)? {
                    if glc {
                        let old = tr.to_u(old)?;
                        tr.set_vreg_raw(vd, old)?;
                    }
                }
                Ok(())
            })?;
            // An atomic has no level operand: the view's level (its base level).
            if tr.spec.bindless && tr.spec.lod_stats {
                super::lodfeed::after_operand(tr, ins, None, observer)?;
            }
            Ok(())
        }
        Info => {
            // [width, height, depth or layers, levels]
            let lodv = ad.take(tr)?;
            let lod = tr.to_i(lodv)?;
            let (n, sty) = match rdim {
                ImageDim::D1 | ImageDim::D2 | ImageDim::Cube | ImageDim::D2Msaa => (2, tr.t.v2i),
                // Cube arrays report (w, h, layers) where layers count cubes.
                _ => (3, tr.t.v3i),
            };
            let ms = matches!(rdim, ImageDim::D2Msaa | ImageDim::D2MsaaArray);
            let size = if storage || ms { e(tr.b.image_query_size(sty, None, image))? } else { e(tr.b.image_query_size_lod(sty, None, image, lod))? };
            let levels = if storage || ms { tr.i(1) } else { e(tr.b.image_query_levels(tr.t.i32, None, image))? };
            // 1D images are 2D on the host: 1D arrays report (width, layers).
            let order: [u32; 3] = if rdim == ImageDim::D1Array { [0, 2, 1] } else { [0, 1, 2] };
            let mut vals = Vec::new();
            for (pos, c) in order.into_iter().enumerate() {
                let one_d = matches!(rdim, ImageDim::D1) && pos == 1;
                if c < n && !one_d {
                    vals.push(e(tr.b.composite_extract(tr.t.i32, None, size, [c]))?);
                } else {
                    vals.push(tr.i(1));
                }
            }
            vals.push(levels);
            let mut k = 0;
            for (c, v) in vals.iter().enumerate() {
                if dmask & (1 << c) != 0 {
                    let x = tr.to_u(*v)?;
                    tr.set_vreg(vd + k, x)?;
                    k += 1;
                }
            }
            Ok(())
        }
        Sample => sample(tr, ins, name, image, image_slot, img_ty, si, idim, rdim, depth, res_ty, &write_result, observer),
        _ => {
            tr.warn(format!("{:#x}: unsupported {name}", ins.pc));
            Ok(())
        }
    }
}

/// View `lod` (clamped to the views bound) of a storage image bound as one
/// view per mip level (`BindingKind::StorageImageMips`), per invocation.
///
/// The fixed layout (`bind` = the dword of the SGPR data's mip block, `super::mip_block_offset`): `var` is the bindless storage
/// array of the image's kind and the dword `bind + level` holds the index of that level's view (0, the null slot, for a level the
/// command bound no view of). The index is per lane: a non-uniform descriptor index (Vulkan, "Descriptor Indexing":
/// `shaderStorageImageArrayNonUniformIndexing`, the capability the translation declares).
fn mip_view<H: EmissionHook>(tr: &mut T<'_, H>, var: Word, img_ty: Word, lod: Word, bind: Option<u32>) -> R<Word> {
    let u = tr.t.u32;
    let max = tr.u(super::MIP_VIEWS - 1);
    let idx = tr.glsl2(u, GLOp::UMin, lod, max)?;
    if let Some(base) = bind {
        let b = tr.u(base);
        let at = e(tr.b.i_add(u, None, b, idx))?;
        let at = tr.sgpr_index(at)?;
        let slot = tr.sgpr_raw(at)?;
        tr.b.decorate(slot, Decoration::NonUniform, []);
        let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, img_ty);
        let p = e(tr.b.access_chain(pt, None, var, [slot]))?;
        tr.b.decorate(p, Decoration::NonUniform, []);
        let img = e(tr.b.load(img_ty, None, p, None, []))?;
        tr.b.decorate(img, Decoration::NonUniform, []);
        return Ok(img);
    }
    tr.b.decorate(idx, Decoration::NonUniform, []);
    let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, img_ty);
    let p = e(tr.b.access_chain(pt, None, var, [idx]))?;
    tr.b.decorate(p, Decoration::NonUniform, []);
    let img = e(tr.b.load(img_ty, None, p, None, []))?;
    tr.b.decorate(img, Decoration::NonUniform, []);
    Ok(img)
}

/// Whether mip `lod` (from BASE_LEVEL) of an image instruction's T# is at
/// most its LAST_LEVEL (T# dword 3 bits 12..15 and 16..19).
fn mip_in_range<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, lod: Word) -> R<Word> {
    let u = tr.t.u32;
    let w3 = tr.sreg(ins.mimg_srsrc() as u32 + 3)?;
    let (k12, k16, k4) = (tr.u(12), tr.u(16), tr.u(4));
    let base = e(tr.b.bit_field_u_extract(u, None, w3, k12, k4))?;
    let last = e(tr.b.bit_field_u_extract(u, None, w3, k16, k4))?;
    // Clamped first: base + lod must not wrap.
    let l = tr.glsl2(u, GLOp::UMin, lod, k16)?;
    let level = e(tr.b.i_add(u, None, base, l))?;
    e(tr.b.u_less_than_equal(tr.t.bool_, None, level, last))
}

/// Index of the image table entry the T# of table load `pc` selects (per
/// invocation; clamped to the bound entries).
fn table_index<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, pc: u32) -> R<Word> {
    let u = tr.t.u32;
    let ov = *decisions::table_index(&mut tr.emission, Some(ins.pc), tr.table_offsets.get(&pc)).ok_or_else(|| format!("{:#x}: image table load {pc:#x} not translated", ins.pc))?;
    let off = e(tr.b.load(u, None, ov, None, []))?;
    let k5 = tr.u(5);
    let idx = e(tr.b.shift_right_logical(u, None, off, k5))?;
    let max = tr.u(super::IMAGE_TABLE_LEN - 1);
    let idx = tr.glsl2(u, GLOp::UMin, idx, max)?;
    tr.b.decorate(idx, Decoration::NonUniform, []);
    Ok(idx)
}

/// The bindless index the image table entry a lane selects holds (`Spec::bindless`; the table block, one dword per
/// entry). An index at or past the table's declared count, or an entry of 0 (the binder found no usable view for it),
/// gives slot 0, the null slot, and the lane appends a HOLE to the GPU refusal ring (`image_table_index_out_of_range`,
/// `image_table_entry`): never another entry's slot, never an index past the array. Vulkan, "Descriptor Set
/// Binding" (descriptor array indexing): an index at or past an array's size is undefined, and robustness2's
/// nullDescriptor only covers a null descriptor, not an out of range index, so no lane indexes past slot 0 or a
/// CPU-written index.
fn table_slot<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, pc: u32, r: usize) -> R<Word> {
    let entry = table_entry::<false, _>(tr, ins, pc, r)?;
    tr.b.decorate(entry, Decoration::NonUniform, []);
    Ok(entry)
}

/// The entry the lane selects, as the table block holds it, or 0 (the null slot) when the index is out of range or the entry is
/// empty (each appends its HOLE to the ring, as `table_slot` says).
fn table_entry<const TABLE_PROBE: bool, H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, pc: u32, r: usize) -> R<Word> {
    let u = tr.t.u32;
    let bt = tr.t.bool_;
    let ov = *decisions::table_entry(&mut tr.emission, Some(ins.pc), tr.table_offsets.get(&pc)).ok_or_else(|| format!("{:#x}: image table load {pc:#x} not translated", ins.pc))?;
    let off = e(tr.b.load(u, None, ov, None, []))?;
    let raw_index = super::ImageTableIndex::from_offset(off, |off, shift| {
        let shift = tr.u(shift);
        e(tr.b.shift_right_logical(u, None, off, shift))
    })?;
    let raw = raw_index.0;
    // The table's own count and, past the block's `IMAGE_TABLE_LEN` entries, where the rest are (the table's row of the bind block).
    let row = super::bind_info_offset(tr.plan) + super::BIND_INFO_DWORDS * r as u32;
    let len = tr.sgpr_data(row + super::TABLE_ROW_LEN)?;
    let over = tr.sgpr_data(row + super::TABLE_ROW_OVERFLOW)?;
    let inr = raw_index.below(len, |raw, len| e(tr.b.u_less_than(bt, None, raw, len)))?;
    let z = tr.u(super::TABLE_NULL_SLOT);
    let safe = e(tr.b.select(u, None, inr, raw, z))?;
    let fixed = tr.u(super::IMAGE_TABLE_LEN);
    let in_fixed = e(tr.b.u_less_than(bt, None, safe, fixed))?;
    let base = tr.u(super::table_block_offset(tr.plan) + super::IMAGE_TABLE_LEN * super::table_slot(tr.plan, r));
    let near = e(tr.b.i_add(u, None, base, safe))?;
    let past = e(tr.b.i_sub(u, None, safe, fixed))?;
    let far_at = e(tr.b.i_add(u, None, over, past))?;
    let at = e(tr.b.select(u, None, in_fixed, near, far_at))?;
    let at = tr.sgpr_index(at)?;
    let entry = tr.sgpr_raw(at)?;
    let set = e(tr.b.i_not_equal(bt, None, entry, z))?;
    let ok = e(tr.b.logical_and(bt, None, inr, set))?;
    let slot = e(tr.b.select(u, None, ok, entry, z))?;
    let act = tr.active()?;
    if TABLE_PROBE {
        let output = tr.table_probe_output.ok_or("private table probe result unavailable")?;
        let outside = tr.u(super::TABLE_PROBE_OUTSIDE);
        let null = tr.u(super::TABLE_PROBE_NULL);
        let bound = tr.u(super::TABLE_PROBE_BOUND);
        let in_range = e(tr.b.select(u, None, set, bound, null))?;
        let branch = e(tr.b.select(u, None, inr, in_range, outside))?;
        let index = if matches!(tr.spec.resources.get(r), Some(ResSpec::Image { class: NumClass::Any, .. })) {
            let mask = tr.u((1 << super::TABLE_CLASS_SHIFT) - 1);
            e(tr.b.bitwise_and(u, None, slot, mask))?
        } else {
            slot
        };
        tr.guarded(act, &mut |tr| write_private_table_result(tr, output, branch, raw, index, ok))?;
    } else {
        let far = e(tr.b.logical_not(bt, None, inr))?;
        let far = e(tr.b.logical_and(bt, None, far, act))?;
        tr.guarded(far, &mut |tr| emit_ring_hole(tr, super::ring::CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE, raw, z))?;
        let empty = e(tr.b.logical_not(bt, None, set))?;
        let empty = e(tr.b.logical_and(bt, None, inr, empty))?;
        let empty = e(tr.b.logical_and(bt, None, empty, act))?;
        tr.guarded(empty, &mut |tr| emit_ring_hole(tr, super::ring::CODE_IMAGE_TABLE_ENTRY, z, raw))?;
    }
    if let Some((probe, bits, sites)) = &mut tr.table_probe_address {
        let (probe, bits) = (*probe, *bits);
        let site = super::TableLookupSite { image_pc: ins.pc, load_pc: pc, resource: r };
        let ordinal = sites.iter().position(|known| *known == site).unwrap_or_else(|| {
            let ordinal = sites.len();
            sites.push(site);
            ordinal
        });
        let zero_addr = tr.u64c(0);
        let enabled = e(tr.b.i_not_equal(bt, None, probe, zero_addr))?;
        let enabled = e(tr.b.logical_and(bt, None, enabled, act))?;
        tr.guarded(enabled, &mut |tr| table_probe_selection(tr, probe, bits, ordinal as u32, raw, len, inr, set, slot))?;
    }
    Ok(slot)
}

#[derive(Clone, Copy)]
pub(super) struct TableProbeBits {
    bound: u32,
    null: u32,
    outside: u32,
    inside: u32,
}

pub(super) fn table_probe_seal() -> (TableProbeBits, crate::seal::TableProbeSeal) {
    use crate::seal::{Evaluation, TableProbeEmission};
    let mut schema = crate::seal::TableProbeSeal::default();
    let mut evaluation = Evaluation::<TableProbeEmission>::begin(&mut schema,
        || unreachable!("table probe translation takes no replay input"));
    let bits = TableProbeBits {
        bound: table_bound_marker(&mut evaluation),
        null: table_null_marker(&mut evaluation),
        outside: table_outside_marker(&mut evaluation),
        inside: table_inside_marker(&mut evaluation),
    };
    // A buffer bit indexes the checked marker at that position.
    assert_eq!([bits.bound, bits.null, bits.outside, bits.inside], [1, 2, 4, 8]);
    (bits, schema)
}

fn table_bound_marker(evaluation: &mut crate::seal::Evaluation<'_, crate::seal::TableProbeEmission>) -> u32 {
    crate::decide!(crate::seal::TableProbeEmission, evaluation, "range.table.slot.bound", super::TABLE_PROBE_SUCCESS)
}

fn table_null_marker(evaluation: &mut crate::seal::Evaluation<'_, crate::seal::TableProbeEmission>) -> u32 {
    crate::decide!(crate::seal::TableProbeEmission, evaluation, "range.table.slot.null", super::TABLE_PROBE_NULL_BIT)
}

fn table_outside_marker(evaluation: &mut crate::seal::Evaluation<'_, crate::seal::TableProbeEmission>) -> u32 {
    crate::decide!(crate::seal::TableProbeEmission, evaluation, "range.table.index.outside", super::TABLE_PROBE_OUTSIDE_BIT)
}

fn table_inside_marker(evaluation: &mut crate::seal::Evaluation<'_, crate::seal::TableProbeEmission>) -> u32 {
    crate::decide!(crate::seal::TableProbeEmission, evaluation, "range.table.index.inside", super::TABLE_PROBE_INSIDE_BIT)
}

/// Mark the branch of the same lane's table lookup that returns the binding.
/// The record is private to replay. Atomic OR is idempotent across lanes
/// and keeps both branch bits if execution ever sees inconsistent bindings.
fn table_probe_selection<H: EmissionHook>(tr: &mut T<'_, H>, probe: Word, bits: TableProbeBits, site: u32, raw: Word, len: Word, in_range: Word, set: Word, slot: Word) -> R<()> {
    use super::{TABLE_PROBE_ENTRY_BYTES, TABLE_PROBE_HEADER_BYTES, TABLE_PROBE_LOOKUP_BYTES};
    let (u, q, bt) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let physical = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u);
    let load = |tr: &mut T<'_, H>, addr| {
        let p = e(tr.b.convert_u_to_ptr(physical, None, addr))?;
        e(tr.b.load(u, None, p, Some(spirv::MemoryAccess::ALIGNED), [Operand::LiteralBit32(4)]))
    };
    let count = load(tr, probe)?;
    let four = tr.u64c(4);
    let header = tr.u64c(TABLE_PROBE_HEADER_BYTES);
    let entries = e(tr.b.i_add(q, None, probe, header))?;
    let site = tr.u(site);
    let tables_address = e(tr.b.i_add(q, None, probe, four))?;
    let tables = load(tr, tables_address)?;
    let tracked = e(tr.b.u_less_than(bt, None, site, tables))?;
    tr.guarded(tracked, &mut |tr| {
        // The lookup ordinal addresses its own complete slot row.
        // Index len is reserved for the rejected selector class.
        let count = e(tr.b.u_convert(q, None, count))?;
        let record_bytes = tr.u64c(TABLE_PROBE_ENTRY_BYTES);
        let kept_bytes = e(tr.b.i_mul(q, None, count, record_bytes))?;
        let directory = e(tr.b.i_add(q, None, entries, kept_bytes))?;
        let site = e(tr.b.u_convert(q, None, site))?;
        let column = e(tr.b.i_mul(q, None, site, four))?;
        let row = e(tr.b.i_add(q, None, directory, column))?;
        let relative = load(tr, row)?;
        let base = e(tr.b.u_convert(q, None, relative))?;
        let base = e(tr.b.i_add(q, None, probe, base))?;
        let entry = e(tr.b.select(u, None, in_range, raw, len))?;
        let mut entry = e(tr.b.u_convert(q, None, entry))?;
        if let Some(draw) = tr.table_probe_draw_index {
            let len = e(tr.b.u_convert(q, None, len))?;
            let one = tr.u64c(1);
            let cells = e(tr.b.i_add(q, None, len, one))?;
            let draw = e(tr.b.u_convert(q, None, draw))?;
            let start = e(tr.b.i_mul(q, None, draw, cells))?;
            entry = e(tr.b.i_add(q, None, start, entry))?;
        }
        let stride = tr.u64c(TABLE_PROBE_LOOKUP_BYTES);
        let offset = e(tr.b.i_mul(q, None, entry, stride))?;
        let output = e(tr.b.i_add(q, None, base, offset))?;
        let bound = tr.u(bits.inside | bits.bound);
        let null = tr.u(bits.inside | bits.null);
        let outside = tr.u(bits.outside);
        let in_row = e(tr.b.select(u, None, set, bound, null))?;
        let taken = e(tr.b.select(u, None, in_range, in_row, outside))?;
        let dst = e(tr.b.convert_u_to_ptr(physical, None, output))?;
        let device = tr.u(spirv::Scope::Device as u32);
        let zero = tr.u(0);
        // SPIR-V OpAtomicOr preserves the selected branch across invocations
        // without racing. All lanes selecting a cell share its command block.
        e(tr.b.atomic_or(u, None, dst, device, zero, taken))?;
        let rejected = e(tr.b.logical_not(bt, None, in_range))?;
        let has_payload = e(tr.b.logical_or(bt, None, rejected, set))?;
        tr.guarded(has_payload, &mut |tr| {
            let word = e(tr.b.i_add(q, None, output, four))?;
            let dst = e(tr.b.convert_u_to_ptr(physical, None, word))?;
            // An in-range cell reads one command slot. The outside cell
            // keeps an index that a lane actually used in that command.
            let payload = e(tr.b.select(u, None, in_range, slot, raw))?;
            e(tr.b.atomic_u_max(u, None, dst, device, zero, payload))?;
            Ok(())
        })
    })
}

pub(super) fn private_table_entry<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, load_pc: u32, res: usize) -> R<()> {
    table_entry::<true, _>(tr, ins, load_pc, res).map(|_| ())
}

fn write_private_table_result<H: EmissionHook>(tr: &mut T<'_, H>, output: Word, branch: Word, raw: Word, slot: Word, pass: Word) -> R<()> {
    let u = tr.t.u32;
    let z = tr.u(0);
    let one = tr.u(1);
    let device = tr.u(spirv::Scope::Device as u32);
    // Vulkan/SPIR-V: relaxed atomic reservation guarantees a unique index;
    // the batch's shader-write to host-read barrier and fence publish data.
    let head = e(tr.b.access_chain(tr.t.sb_u32, None, output, [z, z]))?;
    let index = e(tr.b.atomic_i_add(u, None, head, device, z, one))?;
    let cap = tr.u(super::TABLE_PROBE_SLOTS);
    let fits = e(tr.b.u_less_than(tr.t.bool_, None, index, cap))?;
    tr.guarded(fits, &mut |tr| {
        let stride = tr.u(super::TABLE_PROBE_WORDS);
        let first = e(tr.b.i_mul(u, None, index, stride))?;
        let pass = tr.bool_to_u(pass)?;
        for (i, word) in [branch, raw, slot, pass].into_iter().enumerate() {
            let field = tr.u(i as u32 + 1);
            let at = e(tr.b.i_add(u, None, first, field))?;
            let ptr = e(tr.b.access_chain(tr.t.sb_u32, None, output, [z, at]))?;
            super::ok(tr.b.store(ptr, word, None, []))?;
        }
        Ok(())
    })
}

/// The sampler a sampling instruction of image resource `ri` takes when its pair with sampler resource `smp` has a row of its own
/// (`super::sampler_pairs`; `None` otherwise: the sampler resource's bind block row is the sampler). The pair's row of the SGPR data holds
/// the bindless sampler index the command that bound the image chose for it (the sampler object that carries the border colour mapping of
/// this image's view): one dword for an image resource, and for an image table the dword of the entry the lane selects, so each entry
/// of a table gets the sampler its own T# needs. Cost: one scalar dword load per sample (a table: the index arithmetic of `table_entry` and one
/// load); nothing for a sampler resource used with one image resource.
fn pair_sampler<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, smp: usize, compare: bool) -> R<Option<(Word, Word)>> {
    let Some(&(ri, _)) = tr.plan.inst_res.get(&ins.pc) else { return Ok(None) };
    let Some(k) = tr.pairs.iter().position(|&p| p == (ri, smp)) else { return Ok(None) };
    let var = tr.bindless_sampler_array(smp, compare)?;
    let sty = tr.sampler_ty;
    let row = super::pair_row_offset(tr.plan, &tr.pairs, k);
    match tr.image_tables.get(&ri).copied() {
        Some(pc) => {
            let idx = table_pair_slot(tr, ins, pc, ri, k, compare, row)?;
            tr.b.extension("SPV_EXT_descriptor_indexing");
            tr.b.capability(Capability::ShaderNonUniform);
            tr.b.capability(Capability::SampledImageArrayNonUniformIndexing);
            tr.b.decorate(idx, Decoration::NonUniform, []);
            let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, sty);
            let p = e(tr.b.access_chain(pt, None, var, [idx]))?;
            tr.b.decorate(p, Decoration::NonUniform, []);
            let s = e(tr.b.load(sty, None, p, None, []))?;
            tr.b.decorate(s, Decoration::NonUniform, []);
            Ok(Some((s, idx)))
        }
        None => {
            let idx = tr.sgpr_data(row + u32::from(compare))?;
            let p = tr.bindless_element_at_index(var, sty, idx)?;
            Ok(Some((e(tr.b.load(sty, None, p, None, []))?, idx)))
        }
    }
}

/// The sampler index of pair `k` (`row`: its first dword in the pair block) for the table entry a lane selects: the same entry index
/// `table_entry` computes (clamped to the table's own count), read from the pair's plain or comparing column, in the fixed part of the
/// block for the first `IMAGE_TABLE_LEN` entries and in the pair's column of the table's overflow area after them
/// (`super::table_pair_over_column`).
fn table_pair_slot<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, pc: u32, r: usize, k: usize, compare: bool, row: u32) -> R<Word> {
    let u = tr.t.u32;
    let bt = tr.t.bool_;
    let ov = *decisions::table_pair(&mut tr.emission, Some(ins.pc), tr.table_offsets.get(&pc)).ok_or_else(|| format!("{:#x}: image table load {pc:#x} not translated", ins.pc))?;
    let off = e(tr.b.load(u, None, ov, None, []))?;
    let k5 = tr.u(5);
    let raw = e(tr.b.shift_right_logical(u, None, off, k5))?;
    let brow = super::bind_info_offset(tr.plan) + super::BIND_INFO_DWORDS * r as u32;
    let len = tr.sgpr_data(brow + super::TABLE_ROW_LEN)?;
    let over = tr.sgpr_data(brow + super::TABLE_ROW_OVERFLOW)?;
    let inr = e(tr.b.u_less_than(bt, None, raw, len))?;
    let z = tr.u(0);
    let safe = e(tr.b.select(u, None, inr, raw, z))?;
    let fixed = tr.u(super::IMAGE_TABLE_LEN);
    let in_fixed = e(tr.b.u_less_than(bt, None, safe, fixed))?;
    let base = tr.u(row + super::IMAGE_TABLE_LEN * u32::from(compare));
    let near = e(tr.b.i_add(u, None, base, safe))?;
    // The entries past the fixed part: the pair's column starts `column * (len - IMAGE_TABLE_LEN)` after the overflow place.
    let past = e(tr.b.i_sub(u, None, safe, fixed))?;
    let n_over = e(tr.b.i_sub(u, None, len, fixed))?;
    let column = tr.u(super::table_pair_over_column(&tr.pairs, k, compare));
    let skip = e(tr.b.i_mul(u, None, n_over, column))?;
    let far_at = e(tr.b.i_add(u, None, over, skip))?;
    let far_at = e(tr.b.i_add(u, None, far_at, past))?;
    let at = e(tr.b.select(u, None, in_fixed, near, far_at))?;
    let at = tr.sgpr_index(at)?;
    tr.sgpr_raw(at)
}

/// The slot and the class of the entry a lane selects in a table of no one class (`NumClass::Any`): the entry holds the index in
/// its low [`super::TABLE_CLASS_SHIFT`] bits and the class (0 float, 1 sint, 2 uint) above them. Both are per lane (the lanes of a
/// subgroup select their own entries): the index is non-uniform, and the class switch (`image`) runs each lane's own variant.
fn table_slot_class<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, pc: u32, r: usize) -> R<(Word, Word)> {
    let u = tr.t.u32;
    let entry = table_entry::<false, _>(tr, ins, pc, r)?;
    let shift = tr.u(super::TABLE_CLASS_SHIFT);
    let class = e(tr.b.shift_right_logical(u, None, entry, shift))?;
    let mask = tr.u((1 << super::TABLE_CLASS_SHIFT) - 1);
    let slot = e(tr.b.bitwise_and(u, None, entry, mask))?;
    tr.b.decorate(slot, Decoration::NonUniform, []);
    Ok((slot, class))
}

/// Validate and adopt both operands of a refusal before emitting its call.
fn ring_hole<H: EmissionHook>(tr: &mut T<'_, H>) -> R<(Word, [Word; 4])> {
    let (seq, queue, ring, gate) = decisions::ring_values(&mut tr.emission, None, tr.ring_vals).ok_or("the refusal ring's push constants were not read")?;
    let f = decisions::ring_function(&mut tr.emission, None, tr.ring_fn).ok_or("a refusal's call without the module's refusal function")?;
    Ok((f, [seq, queue, ring, gate]))
}

/// Names a refusal in the GPU refusal ring (`super::ring`) once for each distinct refusal of a command, not once for each lane that hit it: a
/// call of the module's one refusal function (`ring_name_function`, defined once before the program's own function and called by every
/// site, so a program with many sites does not carry the gate once for each; the driver compiles it once). The call carries the command's
/// sequence number, queue, the ring's and the gate block's addresses (read from the push constants once, at the function's start,
/// `ring_load_push`), the code, and the site's two values: `addr` the lane's own address and `extra` the key (the entry, the resource, the
/// layer count; for an out-of-range index `addr` is the key). A site costs a call and its argument words; a lane that names nothing costs
/// nothing.
fn emit_ring_hole<H: EmissionHook>(tr: &mut T<'_, H>, code: u32, addr: Word, extra: Word) -> R<()> {
    let (f, [seq, queue, ring, gate]) = ring_hole(tr)?;
    let code = tr.u(code);
    let void = tr.t.void;
    e(tr.b.function_call(void, None, f, [seq, queue, ring, gate, code, addr, extra]))?;
    Ok(())
}

/// `ring_hole` of a resource's extent refusal (`CODE_GLOBAL_OUT_OF_EXTENT` or `CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT`): `addr` is the lane's byte
/// offset, the key the plan's resource `r`.
fn ring_hole_res<H: EmissionHook>(tr: &mut T<'_, H>, code: u32, addr: Word, r: usize) -> R<()> {
    let rc = tr.u(r as u32);
    emit_ring_hole(tr, code, addr, rc)
}

/// Reads the push constants the refusal ring's sites share, once, in the function's entry block (which dominates every site): the command's
/// sequence number, its queue (0 in a layout with none), the ring's address and the gate block's address (0: none, so every lane names its
/// refusal).
pub fn ring_load_push<H: EmissionHook>(tr: &mut T<'_, H>) -> R<()> {
    let (u, u64t) = (tr.t.u32, tr.t.u64);
    let (var, m_seq, m_addr) = decisions::ring_push(&mut tr.emission, None, tr.ring_push).ok_or("the refusal ring's push constants were not declared")?;
    let pu = tr.b.type_pointer(None, StorageClass::PushConstant, u);
    let pq = tr.b.type_pointer(None, StorageClass::PushConstant, u64t);
    let (i1, i2) = (tr.u(m_seq), tr.u(m_addr));
    let ps = e(tr.b.access_chain(pu, None, var, [i1]))?;
    let seq = e(tr.b.load(u, None, ps, None, []))?;
    // The command's queue: the sequence number is the queue's own, so two queues number their commands alike.
    let queue = match tr.ring_queue {
        Some(m) => {
            let im = tr.u(m);
            let pq32 = e(tr.b.access_chain(pu, None, var, [im]))?;
            e(tr.b.load(u, None, pq32, None, []))?
        }
        None => tr.u(0),
    };
    let pa = e(tr.b.access_chain(pq, None, var, [i2]))?;
    let ring = e(tr.b.load(u64t, None, pa, None, []))?;
    let gate = match tr.ring_gate {
        Some(m) => {
            let im = tr.u(m);
            let pg = e(tr.b.access_chain(pq, None, var, [im]))?;
            e(tr.b.load(u64t, None, pg, None, []))?
        }
        None => tr.u64c(0),
    };
    tr.ring_vals = Some((seq, queue, ring, gate));
    Ok(())
}

/// The module's one refusal function (see `ring_hole`): `(seq, queue, ring, gate, code, addr, extra)`. The lanes that reach it name a refusal;
/// it lets through the first lane of each key and appends its entry (`ring_append`), the rest name nothing:
/// * `gate` is the command's gate block address (`super::ring::GATE_WORDS`; the pixel stage's follows the vertex stage's); 0 means the command has
///   none (the host's capacity ran out, or the layout has none), and every lane then appends, as the ring's contract had it before gates.
/// * A gate only turns away a refusal whose exact key is held already by a lane that appended it, so no refusal is lost, whatever its value; a
///   key a one-value word has no room for is appended by every tangle that names it, and the reader folds the repeats.
/// * A resource's extent (`CODE_GLOBAL_OUT_OF_EXTENT`, `CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT`, key `extra`): one bit for each resource 0 to 63, one
///   elected lane and one atomic OR for the tangle; a resource of 64 or more, one value.
/// * An image table entry (`CODE_IMAGE_TABLE_ENTRY`, key `extra`): 0 to 63 one bit in two words, the tangle's bits combined by subgroup OR, one
///   elected lane's two atomic ORs, one entry for the bits no lane had named (`CODE_IMAGE_TABLE_ENTRY_MASK`); 64 or more, one value.
/// * The index past the table (key `addr`) and the layer count (key `extra`): one value each. A value gate keeps the key plus one in its word
///   (0: none yet), one compare-exchange from 0 by the elected lane of the tangle's first value (a lane of any other value goes alone); a lane
///   skips only when it finds its own key there, so the one value whose key wraps to 0 (`u32::MAX`) is named by every tangle.
/// * Vulkan, "Helper Invocations": "Stores and atomics performed by helper invocations must not have any effect on memory, and values returned
///   by atomic instructions in helper invocations are undefined." So a pixel stage's helper lanes name nothing (the lane a gate elects must not
///   be one): a non-helper lane of the same refusal names it.
/// No loop, no barrier. The subgroup operations are the translator's own already (`GroupNonUniform*`; the capabilities are declared after
/// the check of the program's own cross-lane code, which these do not touch: a tangle of any lanes is correct).
pub fn ring_name_function<H: EmissionHook>(tr: &mut T<'_, H>) -> R<Word> {
    use super::ring as rg;
    let (u, u64t, bt, void) = (tr.t.u32, tr.t.u64, tr.t.bool_, tr.t.void);
    let fn_ty = tr.b.type_function(void, [u, u, u64t, u64t, u, u, u]);
    let f = e(tr.b.begin_function(void, None, spirv::FunctionControl::DONT_INLINE, fn_ty))?;
    let seq = e(tr.b.function_parameter(u))?;
    let queue = e(tr.b.function_parameter(u))?;
    let ring = e(tr.b.function_parameter(u64t))?;
    let gate = e(tr.b.function_parameter(u64t))?;
    let code = e(tr.b.function_parameter(u))?;
    let addr = e(tr.b.function_parameter(u))?;
    let extra = e(tr.b.function_parameter(u))?;
    e(tr.b.begin_block(None))?;
    if !tr.subgroup_aggregation {
        let append = |tr: &mut T<'_, H>| ring_append(tr, ring, seq, queue, code, addr, extra, None);
        // The unaggregated form uses the ring's original per-lane append.
        // Fragment helpers have no defined result from an atomic.
        if tr.spec.stage == Stage::Fragment {
            let helper = fragment_helper(tr)?;
            let active = e(tr.b.logical_not(bt, None, helper))?;
            tr.guarded(active, &mut |tr| append(tr))?;
        } else {
            append(tr)?;
        }
        ok(tr.b.ret())?;
        ok(tr.b.end_function())?;
        return Ok(f);
    }
    let zero = tr.u(0);
    let one = tr.u(1);
    let zero64 = tr.u64c(0);
    // What this lane does after the gate: 0 nothing, 1 append the refusal, 2 append the entry mask (`mask_v`).
    let want_v = tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(zero));
    let fn_u64 = tr.b.type_pointer(None, StorageClass::Function, u64t);
    let mask_v = tr.b.variable(fn_u64, None, StorageClass::Function, Some(zero64));
    tr.ring_caps = true;
    let stage_at = if tr.spec.stage == Stage::Fragment { u64::from(rg::GATE_BYTES) } else { 0 };
    let fragment = tr.spec.stage == Stage::Fragment;
    let body = |tr: &mut T<'_, H>| -> R<()> {
        let p32 = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u);
        let sg = tr.u(spirv::Scope::Subgroup as u32);
        let scope = tr.u(spirv::Scope::Device as u32);
        let sem = tr.u(0);
        let zero = tr.u(0);
        let one = tr.u(1);
        let has = e(tr.b.i_not_equal(bt, None, gate, zero64))?;
        let bare = e(tr.b.logical_not(bt, None, has))?;
        tr.guarded(bare, &mut |tr| ok(tr.b.store(want_v, one, None, [])))?;
        tr.guarded(has, &mut |tr| {
            let blk = if stage_at == 0 {
                gate
            } else {
                let k = tr.u64c(stage_at);
                e(tr.b.i_add(u64t, None, gate, k))?
            };
            // The word `k` of the block (`k` an id of a 32-bit value).
            let word_at = |tr: &mut T<'_, H>, k: Word| -> R<Word> {
                let k64 = e(tr.b.u_convert(u64t, None, k))?;
                let two = tr.u(2);
                let off = e(tr.b.shift_left_logical(u64t, None, k64, two))?;
                let a = e(tr.b.i_add(u64t, None, blk, off))?;
                e(tr.b.convert_u_to_ptr(p32, None, a))
            };
            let word = |tr: &mut T<'_, H>, k: u32| -> R<Word> {
                let kk = tr.u(k);
                word_at(tr, kk)
            };
            let name = |tr: &mut T<'_, H>| -> R<()> { ok(tr.b.store(want_v, one, None, [])) };
            // A gate of one value in word `w`: the key is `v` plus one.
            let value_gate = |tr: &mut T<'_, H>, w: Word, v: Word| -> R<()> {
                let try_key = |tr: &mut T<'_, H>, v: Word| -> R<()> {
                    let one = tr.u(1);
                    let key = e(tr.b.i_add(u, None, v, one))?;
                    let old = e(tr.b.atomic_compare_exchange(u, None, w, scope, sem, sem, key, zero))?;
                    let known = e(tr.b.i_equal(bt, None, old, key))?;
                    let held = e(tr.b.i_not_equal(bt, None, old, zero))?;
                    let skip = e(tr.b.logical_and(bt, None, known, held))?;
                    let fresh = e(tr.b.logical_not(bt, None, skip))?;
                    tr.guarded(fresh, &mut |tr| name(tr))
                };
                let first = e(tr.b.group_non_uniform_broadcast_first(u, None, sg, v))?;
                let same = e(tr.b.i_equal(bt, None, v, first))?;
                tr.guarded(same, &mut |tr| {
                    let el = e(tr.b.group_non_uniform_elect(bt, None, sg))?;
                    tr.guarded(el, &mut |tr| try_key(tr, first))
                })?;
                let other = e(tr.b.logical_not(bt, None, same))?;
                tr.guarded(other, &mut |tr| try_key(tr, v))
            };
            let is = |tr: &mut T<'_, H>, c: u32| -> R<Word> {
                let k = tr.u(c);
                e(tr.b.i_equal(bt, None, code, k))
            };
            let c27 = is(tr, rg::CODE_GLOBAL_OUT_OF_EXTENT)?;
            let c28 = is(tr, rg::CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT)?;
            let res = e(tr.b.logical_or(bt, None, c27, c28))?;
            // (The three executed-undecided codes are a resource's too, one bit each: one refusal per resource and command. Only a translation
            // with the buffer ring can append them (`name_undecided`): any other translation, a global ring's or an image table's alone, is the
            // function it was, so the translation WhatIf Off keeps is the base build's.)
            let res = if super::buffer_ring(tr.plan, tr.spec) {
                let (u30, u31, u32c) = (is(tr, rg::CODE_BUFFER_TYPE_NOT_BUFFER_EXECUTED)?, is(tr, rg::CODE_BUFFER_WORDS_UNMAPPED_EXECUTED)?, is(tr, rg::CODE_BUFFER_FORMAT_UNSUPPORTED_EXECUTED)?);
                let res = e(tr.b.logical_or(bt, None, res, u30))?;
                let res = e(tr.b.logical_or(bt, None, res, u31))?;
                e(tr.b.logical_or(bt, None, res, u32c))?
            } else {
                res
            };
            let c2 = is(tr, rg::CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE)?;
            let c40 = is(tr, rg::CODE_IMAGE_SLICE_OUT_OF_RANGE)?;
            let c3 = is(tr, rg::CODE_IMAGE_TABLE_ENTRY)?;
            // The key is `extra` (the resource, the entry, the layer count), but the index past the table's is `addr`.
            let a1 = e(tr.b.logical_or(bt, None, res, c2))?;
            let a2 = e(tr.b.logical_or(bt, None, c40, c3))?;
            let known = e(tr.b.logical_or(bt, None, a1, a2))?;
            let key = e(tr.b.select(u, None, c2, addr, extra))?;
            // A resource of 0 to 63 or an entry of 0 to 63: one bit in the two words of its kind (a resource's 0 and 1, an entry's 2 and 3).
            let kbits = tr.u(rg::GATE_RES_BITS);
            let small = e(tr.b.u_less_than(bt, None, extra, kbits))?;
            let bit_kind = e(tr.b.logical_or(bt, None, res, c3))?;
            let bits = e(tr.b.logical_and(bt, None, bit_kind, small))?;
            tr.guarded(bits, &mut |tr| {
                let (k31, k32) = (tr.u(31), tr.u(32));
                let sh = e(tr.b.bitwise_and(u, None, extra, k31))?;
                let bit = e(tr.b.shift_left_logical(u, None, one, sh))?;
                let in_lo = e(tr.b.u_less_than(bt, None, extra, k32))?;
                let lo_bit = e(tr.b.select(u, None, in_lo, bit, zero))?;
                let hi_bit = e(tr.b.select(u, None, in_lo, zero, bit))?;
                let mlo = e(tr.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::Reduce, lo_bit, None))?;
                let mhi = e(tr.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::Reduce, hi_bit, None))?;
                let at = tr.u(rg::GATE_MASK_AT);
                let base = e(tr.b.select(u, None, res, zero, at))?;
                let w_lo = word_at(tr, base)?;
                let b1 = e(tr.b.i_add(u, None, base, one))?;
                let w_hi = word_at(tr, b1)?;
                let el = e(tr.b.group_non_uniform_elect(bt, None, sg))?;
                tr.guarded(el, &mut |tr| {
                    let old_lo = e(tr.b.atomic_or(u, None, w_lo, scope, sem, mlo))?;
                    let old_hi = e(tr.b.atomic_or(u, None, w_hi, scope, sem, mhi))?;
                    let nlo = e(tr.b.not(u, None, old_lo))?;
                    let nhi = e(tr.b.not(u, None, old_hi))?;
                    let new_lo = e(tr.b.bitwise_and(u, None, mlo, nlo))?;
                    let new_hi = e(tr.b.bitwise_and(u, None, mhi, nhi))?;
                    let any = e(tr.b.bitwise_or(u, None, new_lo, new_hi))?;
                    let fresh = e(tr.b.i_not_equal(bt, None, any, zero))?;
                    tr.guarded(fresh, &mut |tr| {
                        // A resource's extent: this lane names it (its own address). An entry: the bits no lane named before, in one entry.
                        let (lo64, hi64) = (e(tr.b.u_convert(u64t, None, new_lo))?, e(tr.b.u_convert(u64t, None, new_hi))?);
                        let k32w = tr.u(32);
                        let hi64 = e(tr.b.shift_left_logical(u64t, None, hi64, k32w))?;
                        let both = e(tr.b.bitwise_or(u64t, None, lo64, hi64))?;
                        ok(tr.b.store(mask_v, both, None, []))?;
                        let two = tr.u(2);
                        let how = e(tr.b.select(u, None, res, one, two))?;
                        ok(tr.b.store(want_v, how, None, []))
                    })
                })
            })?;
            // Any other key (a resource or an entry of 64 or more, the index past the table, the layer count): one value in its own word.
            let not_small = e(tr.b.logical_not(bt, None, bits))?;
            let value = e(tr.b.logical_and(bt, None, known, not_small))?;
            tr.guarded(value, &mut |tr| {
                let (at_res, at_entry, at_index, at_layers) = (tr.u(rg::GATE_RES_AT), tr.u(rg::GATE_ENTRY_AT), tr.u(rg::GATE_INDEX_AT), tr.u(rg::GATE_LAYERS_AT));
                let wi = e(tr.b.select(u, None, c3, at_entry, at_res))?;
                let wi = e(tr.b.select(u, None, c40, at_layers, wi))?;
                let wi = e(tr.b.select(u, None, c2, at_index, wi))?;
                let w = word_at(tr, wi)?;
                value_gate(tr, w, key)
            })?;
            // A code with no gate: every lane names it.
            let other = e(tr.b.logical_not(bt, None, known))?;
            tr.guarded(other, &mut |tr| name(tr))
        })?;
        // The one append, by the lanes the gate let through: the refusal itself (1) or the entry mask (2).
        let wv = e(tr.b.load(u, None, want_v, None, []))?;
        let named = e(tr.b.i_not_equal(bt, None, wv, zero))?;
        tr.guarded(named, &mut |tr| {
            let two = tr.u(2);
            let masked = e(tr.b.i_equal(bt, None, wv, two))?;
            let both = e(tr.b.load(u64t, None, mask_v, None, []))?;
            let own = e(tr.b.u_convert(u64t, None, extra))?;
            let wide = e(tr.b.select(u64t, None, masked, both, own))?;
            let mask_code = tr.u(rg::CODE_IMAGE_TABLE_ENTRY_MASK);
            let code_out = e(tr.b.select(u, None, masked, mask_code, code))?;
            let addr_out = e(tr.b.select(u, None, masked, zero, addr))?;
            ring_append(tr, ring, seq, queue, code_out, addr_out, extra, Some(wide))
        })
    };
    if fragment {
        let h = fragment_helper(tr)?;
        let nh = e(tr.b.logical_not(bt, None, h))?;
        tr.guarded(nh, &mut |tr| body(tr))?;
    } else {
        body(tr)?;
    }
    ok(tr.b.ret())?;
    ok(tr.b.end_function())?;
    Ok(f)
}

fn fragment_helper<H: EmissionHook>(tr: &mut T<'_, H>) -> R<Word> {
    let variable = match tr.helper_var {
        Some(v) => v,
        None => {
            let v = tr.input(tr.t.bool_, Some(BuiltIn::HelperInvocation), None);
            tr.helper_var = Some(v);
            v
        }
    };
    e(tr.b.load(tr.t.bool_, None, variable, None, []))
}


/// The append of `ring_hole`: the slot, the overflow word (the first sequence number that found the ring full, plus one: the reader
/// names it) and the entry. `wide`: the entry's `extra` as 64 bits (the entry mask), where `extra` holds 32.
fn ring_append<H: EmissionHook>(tr: &mut T<'_, H>, ring: Word, seq: Word, queue: Word, code: Word, addr: Word, extra: Word, wide: Option<Word>) -> R<()> {
    use super::ring as rg;
    let (u, u64t, bt) = (tr.t.u32, tr.t.u64, tr.t.bool_);
    let p32 = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u);
    let p64 = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, u64t);
    let word = |tr: &mut T<'_, H>, ptr_ty: Word, at: u64| -> R<Word> {
        let k = tr.u64c(at);
        let a = e(tr.b.i_add(u64t, None, ring, k))?;
        e(tr.b.convert_u_to_ptr(ptr_ty, None, a))
    };
    let count = word(tr, p32, 0)?;
    let scope = tr.u(spirv::Scope::Device as u32);
    let sem = tr.u(0);
    let one = tr.u(1);
    let slot = e(tr.b.atomic_i_add(u, None, count, scope, sem, one))?;
    let cap_p = word(tr, p32, 4)?;
    let (ma, ops) = aligned(4);
    let cap = e(tr.b.load(u, None, cap_p, ma, ops))?;
    let room = e(tr.b.u_less_than(bt, None, slot, cap))?;
    let full = e(tr.b.logical_not(bt, None, room))?;
    tr.guarded(full, &mut |tr| {
        // The first lane to find the ring full leaves its command's sequence number plus one (the word is 0 until then).
        let o = word(tr, p32, 8)?;
        let (scope, sem, zero) = (tr.u(spirv::Scope::Device as u32), tr.u(0), tr.u(0));
        let one = tr.u(1);
        let first = e(tr.b.i_add(tr.t.u32, None, seq, one))?;
        e(tr.b.atomic_compare_exchange(tr.t.u32, None, o, scope, sem, sem, first, zero))?;
        Ok(())
    })?;
    tr.guarded(room, &mut |tr| {
        let slot64 = e(tr.b.u_convert(u64t, None, slot))?;
        let size = tr.u64c(u64::from(rg::ENTRY_BYTES));
        let at = e(tr.b.i_mul(u64t, None, slot64, size))?;
        let head = tr.u64c(u64::from(rg::HEADER_BYTES));
        let at = e(tr.b.i_add(u64t, None, at, head))?;
        let entry = e(tr.b.i_add(u64t, None, ring, at))?;
        let field = |tr: &mut T<'_, H>, ptr_ty: Word, by: u64| -> R<Word> {
            let k = tr.u64c(by);
            let a = e(tr.b.i_add(u64t, None, entry, k))?;
            e(tr.b.convert_u_to_ptr(ptr_ty, None, a))
        };
        let code_c = code;
        let detail = queue;
        let hole = tr.u(rg::KIND_HOLE);
        let addr64 = e(tr.b.u_convert(u64t, None, addr))?;
        let extra64 = match wide {
            Some(w) => w,
            None => e(tr.b.u_convert(u64t, None, extra))?,
        };
        for (by, wide, v) in [(0u64, false, seq), (4, false, code_c), (8, true, addr64), (16, false, detail), (20, false, hole), (24, true, extra64)] {
            let p = field(tr, if wide { p64 } else { p32 }, by)?;
            let (ma, ops) = aligned(if wide { 8 } else { 4 });
            ok(tr.b.store(p, v, ma, ops))?;
        }
        Ok(())
    })
}

/// Where the layer count a 2D-array instruction's slice is clamped to comes from (`slice_clamp`).
#[derive(Clone, Copy)]
enum Layers {
    /// The view of a sampled image: its size query at level 0.
    Sampled,
    /// The view of a storage image, or of a multisampled one (sampled or stored): its size query, which has no level
    /// (SPIR-V `OpImageQuerySize`: "Image must have a Dim of 2D with MS of 1, or a storage image"; `OpImageQuerySizeLod` is not valid for a
    /// multisampled image).
    Storage,
}

impl Layers {
    fn of(storage: bool, rdim: ImageDim) -> Layers {
        if storage || is_msaa(rdim) { Layers::Storage } else { Layers::Sampled }
    }
}

/// The address component that holds the slice of an integer image instruction of dimension `idim` on a resource declared as `rdim`, where the slice takes
/// the layer clamp (`slice_clamp`): the arrayed forms of the dimensions a view can make an array of or take one layer of, each on a resource declared as
/// the same arrayed dimension (RDNA 2 ISA, Table 42: `load / store / atomics` rows "1D Array: x, slice", "2D Array: x, y, slice" and "2D Array MSAA: x, y,
/// slice, fragid"). The 1D array is a 2D-array variable of height 1 (`bindless_dim`: 1D and 2D images are 2D views), so its size query has the layers in the same
/// component. None: no slice to clamp (every other pair).
fn clamped_slice(idim: ImageDim, rdim: ImageDim) -> Option<usize> {
    match (idim, rdim) {
        (ImageDim::D1Array, ImageDim::D1Array) => Some(1),
        (ImageDim::D2Array, ImageDim::D2Array) | (ImageDim::D2MsaaArray, ImageDim::D2MsaaArray) => Some(2),
        _ => None,
    }
}

/// The slice operand of an integer 2D-array image instruction (DIM 5: a load, a store, an atomic) of an arrayed resource takes
/// Vulkan's layer clamp when the code does not prove it is 0 (`Plan::slice_zero`): the layer is `clamp(slice, 0, layerCount - 1)` of
/// the bound view (Vulkan, textures.adoc, layer selection: "layer = clamp(RNE(coord), 0, layerCount - 1)"; the slice of these forms is
/// already an integer, so the rounding is the identity). A 2D T# the game reads with a 2D-array instruction is bound as a one-layer 2D
/// array (RDNA 2 ISA, Table 45: only the 2D-array types hold a first and a last slice), so its every slice reads its layer 0 and a real
/// array T# with a slice past its layers reads its last one. The sampled forms (samples and gathers) need no code: the sampler does
/// this clamp of a float layer, rounded to nearest even, itself. A resource that is not arrayed in the shader (`ImageDim::D2`: the
/// 2D resource the code also reads with the 2D-array DIM) has no layer operand at all (`int_coord` and the sample coordinate drop
/// the slice), which is the clamp to its one layer. `layers` is read from the image at run time (`OpImageQuerySizeLod`; a storage
/// image has no levels and is queried without one), so one translation serves a 2D T# and a real 2D-array T#; a view of no layers
/// (a null descriptor: its size query returns 0) takes layer 0, as `max(min(slice, layers - 1), 0)` reads. Cost: one size query and
/// two integer min/max per such instruction, no branch and no write to the refusal ring; nothing when the slice is proven 0.
/// Returns the slice the instruction addresses.
fn slice_clamp<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, image: Word, slice: Word, view: Layers) -> R<Word> {
    if tr.plan.slice_zero.get(&ins.pc).copied().unwrap_or(false) {
        return Ok(slice);
    }
    let z = tr.i(0);
    let layers = match view {
        // A storage image has no levels to query (`OpImageQuerySize`, as `image_get_resinfo` does for one); a sampled one its first.
        Layers::Storage => {
            let size = e(tr.b.image_query_size(tr.t.v3i, None, image))?;
            e(tr.b.composite_extract(tr.t.i32, None, size, [2]))?
        }
        Layers::Sampled => {
            let size = e(tr.b.image_query_size_lod(tr.t.v3i, None, image, z))?;
            e(tr.b.composite_extract(tr.t.i32, None, size, [2]))?
        }
    };
    let one = tr.i(1);
    let last = e(tr.b.i_sub(tr.t.i32, None, layers, one))?;
    let low = tr.glsl2(tr.t.i32, GLOp::SMin, slice, last)?;
    tr.glsl2(tr.t.i32, GLOp::SMax, low, z)
}

/// How a sampling instruction selects its level of detail (LOD statistics).
enum LodHow {
    /// From the implicit derivatives (fragment), plus the bias operand.
    Implicit(Option<Word>),
    /// The LOD operand.
    Explicit(Word),
    /// From the gradient operands (x and y per dimension).
    Grad(Vec<Word>, Vec<Word>),
    /// The view's first mip (LOD zero).
    Base,
}

/// The coordinate of a level-of-detail query: without the array layer.
pub(super) fn lod_coord<H: EmissionHook>(tr: &mut T<'_, H>, coord: Word, rdim: ImageDim) -> R<Word> {
    let f = tr.t.f32;
    let n = match rdim {
        ImageDim::D1Array | ImageDim::D2Array => 2,
        ImageDim::CubeArray => 3,
        _ => return Ok(coord),
    };
    let mut c = Vec::new();
    for k in 0..n {
        c.push(e(tr.b.composite_extract(f, None, coord, [k]))?);
    }
    e(tr.b.composite_construct(if n == 2 { tr.t.v2f } else { tr.t.v3f }, None, c))
}

/// Level of detail from explicit gradients, relative to the view's first
/// mip: log2 of the longer footprint axis in texels.
fn grad_lod<H: EmissionHook>(tr: &mut T<'_, H>, image: Word, rdim: ImageDim, dx: &[Word], dy: &[Word]) -> R<Word> {
    let f = tr.t.f32;
    let sty = match rdim {
        ImageDim::D1Array | ImageDim::D2Array | ImageDim::D3 | ImageDim::CubeArray => tr.t.v3i,
        _ => tr.t.v2i,
    };
    let z = tr.i(0);
    let size = e(tr.b.image_query_size_lod(sty, None, image, z))?;
    let mut sx = tr.f(0.0);
    let mut sy = tr.f(0.0);
    for (j, (&gx, &gy)) in dx.iter().zip(dy.iter()).enumerate() {
        let s = e(tr.b.composite_extract(tr.t.i32, None, size, [j as u32]))?;
        let s = e(tr.b.convert_s_to_f(f, None, s))?;
        let a = e(tr.b.f_mul(f, None, gx, s))?;
        let a2 = e(tr.b.f_mul(f, None, a, a))?;
        sx = e(tr.b.f_add(f, None, sx, a2))?;
        let b = e(tr.b.f_mul(f, None, gy, s))?;
        let b2 = e(tr.b.f_mul(f, None, b, b))?;
        sy = e(tr.b.f_add(f, None, sy, b2))?;
    }
    let m = tr.glsl2(f, GLOp::FMax, sx, sy)?;
    let l = tr.glsl1(f, GLOp::Log2, m)?;
    let half = tr.f(0.5);
    e(tr.b.f_mul(f, None, l, half))
}

/// Hardware LOD statistics (`Spec::lod_stats`): when the sampled T# enables
/// counting ([`super::LOD_INFO_ENABLED`]), adds the active, non-helper lanes
/// to its counter bank: the finest mip they sample (the level of detail
/// relative to the texture's mip 0, floored, 0..14) and their number. The
/// lanes of a subgroup sampling one bank add one atomic pair.
#[allow(clippy::too_many_arguments)]
fn record_lod<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, image: Word, simg: Word, coord: Word, rdim: ImageDim, how: LodHow) -> R<()> {
    let Some(stats) = tr.lod_stats_var else { return Ok(()) };
    let Some(&(r, _)) = tr.plan.inst_res.get(&ins.pc) else { return Ok(()) };
    let u = tr.t.u32;
    let f = tr.t.f32;
    let bt = tr.t.bool_;
    let info = match tr.image_tables.get(&r).copied() {
        Some(pc) => {
            let idx = table_index(tr, ins, pc)?;
            let base = tr.u(super::lod_info_offset(&tr.plan) + super::IMAGE_TABLE_LEN * super::table_slot(&tr.plan, r));
            let i = e(tr.b.i_add(u, None, base, idx))?;
            let i = tr.sgpr_index(i)?;
            tr.sgpr_raw(i)?
        }
        None => tr.res_info(r, 0)?,
    };
    // In uniform control flow (implicit derivatives).
    let rel = match how {
        LodHow::Implicit(bias) => {
            let c = lod_coord(tr, coord, rdim)?;
            let q = e(tr.b.image_query_lod(tr.t.v2f, None, simg, c))?;
            let y = e(tr.b.composite_extract(f, None, q, [1]))?;
            match bias {
                Some(b) => {
                    let bf = tr.to_f(b)?;
                    e(tr.b.f_add(f, None, y, bf))?
                }
                None => y,
            }
        }
        LodHow::Explicit(l) => tr.to_f(l)?,
        LodHow::Grad(dx, dy) => grad_lod(tr, image, rdim, &dx, &dy)?,
        LodHow::Base => tr.f(0.0),
    };
    let k8 = tr.u(8);
    let k15 = tr.u(15);
    let sh = e(tr.b.shift_right_logical(u, None, info, k8))?;
    let base = e(tr.b.bitwise_and(u, None, sh, k15))?;
    let basef = e(tr.b.convert_u_to_f(f, None, base))?;
    let abs = e(tr.b.f_add(f, None, rel, basef))?;
    let z = tr.f(0.0);
    let hi = tr.f(14.0);
    let lo = tr.glsl2(f, GLOp::NMax, abs, z)?;
    let cl = tr.glsl2(f, GLOp::NMin, lo, hi)?;
    let fl = tr.glsl1(f, GLOp::Floor, cl)?;
    let mip = e(tr.b.convert_f_to_u(u, None, fl))?;
    let kff = tr.u(0xFF);
    let bank = e(tr.b.bitwise_and(u, None, info, kff))?;
    let ken = tr.u(super::LOD_INFO_ENABLED);
    let enabled = e(tr.b.u_greater_than_equal(bt, None, info, ken))?;
    let act = tr.active()?;
    let mut cond = e(tr.b.logical_and(bt, None, enabled, act))?;
    if tr.spec.stage == Stage::Fragment {
        let hv = match tr.helper_var {
            Some(v) => v,
            None => {
                let v = tr.input(bt, Some(BuiltIn::HelperInvocation), None);
                tr.helper_var = Some(v);
                v
            }
        };
        let h = e(tr.b.load(bt, None, hv, None, []))?;
        let nh = e(tr.b.logical_not(bt, None, h))?;
        cond = e(tr.b.logical_and(bt, None, cond, nh))?;
    }
    // `Spec::lod_lean`: this invocation's count slot, by its position.
    let slot = if tr.spec.lod_lean { Some(lod_count_slot(tr)?) } else { None };
    tr.guarded(cond, &mut |tr| {
        tr.b.capability(spirv::Capability::GroupNonUniform);
        tr.b.capability(spirv::Capability::GroupNonUniformBallot);
        tr.b.capability(spirv::Capability::GroupNonUniformArithmetic);
        let sg = tr.u(spirv::Scope::Subgroup as u32);
        let scope = tr.u(spirv::Scope::Device as u32);
        let sem = tr.u(0);
        let zero = tr.u(0);
        let k256 = tr.u(256);
        let first = e(tr.b.group_non_uniform_broadcast_first(u, None, sg, bank))?;
        let same = e(tr.b.i_equal(bt, None, bank, first))?;
        let count_at = e(tr.b.i_add(u, None, bank, k256))?;
        let count_at = match slot {
            Some(s) => {
                let off = e(tr.b.i_mul(u, None, s, k256))?;
                e(tr.b.i_add(u, None, count_at, off))?
            }
            None => count_at,
        };
        // The bank's finest mip; under `lod_lean` only when finer than the
        // one it holds.
        let store_min = |tr: &mut T<'_, H>, p: Word, m: Word| -> R<()> {
            if slot.is_none() {
                e(tr.b.atomic_u_min(u, None, p, scope, sem, m))?;
                return Ok(());
            }
            let held = e(tr.b.load(u, None, p, None, []))?;
            let finer = e(tr.b.u_greater_than(bt, None, held, m))?;
            tr.guarded(finer, &mut |tr| {
                e(tr.b.atomic_u_min(u, None, p, scope, sem, m))?;
                Ok(())
            })
        };
        // Lanes sampling the subgroup's first bank (usually all): one lane
        // adds for them.
        tr.guarded(same, &mut |tr| {
            let one = tr.u(1);
            let mm = e(tr.b.group_non_uniform_u_min(u, None, sg, spirv::GroupOperation::Reduce, mip, None))?;
            let n = e(tr.b.group_non_uniform_i_add(u, None, sg, spirv::GroupOperation::Reduce, one, None))?;
            let el = e(tr.b.group_non_uniform_elect(bt, None, sg))?;
            tr.guarded(el, &mut |tr| {
                let p = e(tr.b.access_chain(tr.t.sb_u32, None, stats, [zero, bank]))?;
                store_min(tr, p, mm)?;
                let p = e(tr.b.access_chain(tr.t.sb_u32, None, stats, [zero, count_at]))?;
                e(tr.b.atomic_i_add(u, None, p, scope, sem, n))?;
                Ok(())
            })
        })?;
        let other = e(tr.b.logical_not(bt, None, same))?;
        tr.guarded(other, &mut |tr| {
            let one = tr.u(1);
            let p = e(tr.b.access_chain(tr.t.sb_u32, None, stats, [zero, bank]))?;
            store_min(tr, p, mip)?;
            let p = e(tr.b.access_chain(tr.t.sb_u32, None, stats, [zero, count_at]))?;
            e(tr.b.atomic_i_add(u, None, p, scope, sem, one))?;
            Ok(())
        })
    })
}

/// The LOD-statistics count slot of this invocation (`Spec::lod_lean`):
/// from its position, 8-pixel tiles (pixel stage), its workgroup and wave
/// (compute), its vertex (vertex stage), so that neighbouring subgroups add
/// to different slots.
pub(super) fn lod_count_slot<H: EmissionHook>(tr: &mut T<'_, H>) -> R<Word> {
    let u = tr.t.u32;
    let k3 = tr.u(3);
    let k5 = tr.u(5);
    let km = tr.u(super::LOD_COUNT_SLOTS - 1);
    let h = match tr.spec.stage {
        Stage::Fragment if tr.frag_coord.is_some() => {
            let fc = e(tr.b.load(tr.t.v4f, None, tr.frag_coord.unwrap(), None, []))?;
            let x = e(tr.b.composite_extract(tr.t.f32, None, fc, [0]))?;
            let y = e(tr.b.composite_extract(tr.t.f32, None, fc, [1]))?;
            let x = e(tr.b.convert_f_to_u(u, None, x))?;
            let y = e(tr.b.convert_f_to_u(u, None, y))?;
            let x = e(tr.b.shift_right_logical(u, None, x, k3))?;
            let y = e(tr.b.shift_right_logical(u, None, y, k3))?;
            let y = e(tr.b.shift_left_logical(u, None, y, k3))?;
            e(tr.b.bitwise_xor(u, None, x, y))?
        }
        Stage::Compute if tr.wg_id.is_some() => {
            let w = tr.wg_id.unwrap();
            let x = e(tr.b.composite_extract(u, None, w, [0]))?;
            let y = e(tr.b.composite_extract(u, None, w, [1]))?;
            let y = e(tr.b.shift_left_logical(u, None, y, k3))?;
            let h = e(tr.b.bitwise_xor(u, None, x, y))?;
            match tr.local_index {
                Some(li) => {
                    let wave = e(tr.b.shift_right_logical(u, None, li, k5))?;
                    e(tr.b.i_add(u, None, h, wave))?
                }
                None => h,
            }
        }
        _ => match tr.vertex_ids {
            Some((v, _)) => e(tr.b.shift_right_logical(u, None, v, k5))?,
            None => tr.u(0),
        },
    };
    e(tr.b.bitwise_and(u, None, h, km))
}

#[allow(clippy::too_many_arguments)]
// AMD RDNA2 ISA §12.16: the MIMG opcode selects compare, derivatives,
// offsets and LOD operands. Lowering and replay use the same projection.
pub(super) struct SampleOperands {
    pub gather: bool,
    pub get_lod: bool,
    pub offset: bool,
    pub compare: bool,
    pub derivative: bool,
    pub lod: bool,
    pub bias: bool,
    pub clamp: bool,
    pub lod_zero: bool,
}

pub(super) fn sample_operands(name: &str) -> SampleOperands {
    let mods: Vec<&str> = name.trim_start_matches("image_sample").trim_start_matches("image_gather4")
        .split('_').filter(|s| !s.is_empty()).collect();
    let has = |modifier| mods.contains(&modifier);
    SampleOperands {
        gather: name.starts_with("image_gather4"),
        get_lod: name == "image_get_lod",
        offset: has("o"),
        compare: has("c"),
        derivative: has("d") || has("cd"),
        lod: has("l"),
        bias: has("b"),
        clamp: has("cl"),
        lod_zero: has("lz"),
    }
}

pub(super) fn is_cube(dim: ImageDim) -> bool {
    matches!(dim, ImageDim::Cube | ImageDim::CubeArray)
}

pub(super) fn sample_offset_allowed(dim: ImageDim) -> bool {
    matches!(dim, ImageDim::D2 | ImageDim::D2Array)
}

pub(super) fn sample_lod_stage(stage: Stage) -> bool {
    stage == Stage::Fragment
}

pub(super) fn sample_ignores_clamp(clamp: bool, lod: bool) -> bool {
    clamp && !lod
}

pub(super) fn sample_ignores_color_compare(compare: bool, depth: bool, manual: bool, query: bool) -> bool {
    compare && !depth && !manual && !query
}

pub(super) fn sample_color_compare(compare: bool, depth: bool, query: bool, dim: ImageDim) -> bool {
    compare && !depth && !query && matches!(dim, ImageDim::D1 | ImageDim::D1Array | ImageDim::D2 | ImageDim::D2Array)
}

pub(super) fn sample_cube_dimension_mismatch(idim: ImageDim) -> bool {
    idim != ImageDim::Cube
}

fn sample<const REPLAY: bool, H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, name: &str, image: Word, image_slot: Option<Word>, img_ty: Word, si: Option<usize>, idim: ImageDim, rdim: ImageDim, depth: bool, res_ty: Word, write_result: &dyn Fn(&mut T<'_, H>, Word) -> R<()>, observer: &mut Observer<REPLAY, impl FnMut(Visit)>) -> R<()> {
    let f = tr.t.f32;
    let SampleOperands {
        gather, get_lod, offset: has_o, compare: has_c, derivative: has_d,
        lod: has_l, bias: has_b, clamp: has_cl, lod_zero: has_lz,
    } = sample_operands(name);
    let Some(sidx) = decisions::sampler(&mut tr.emission, Some(ins.pc), si) else { return Err(format!("{:#x}: sample without sampler", ins.pc)) };
    // Vulkan compares only on depth formats (on the RTX 4090 not R16_UNORM,
    // R16/R32_SFLOAT): comparisons on color views are emulated with a plain
    // sampler (`compare_texels`).
    let manual_cmp = sample_color_compare(has_c, depth, get_lod, rdim);
    if !decisions::color_compare(&mut tr.emission, Some(ins.pc), has_c, depth, manual_cmp, get_lod) {
        tr.warn(format!("{:#x}: depth comparison on a color {rdim:?} image (not emulated)", ins.pc));
    }
    let compare = has_c && !manual_cmp && !get_lod;
    let selected = tr.selected_lod.is_some_and(|layout| layout.row(ins.pc).is_some());
    let (sampler, sampler_slot) = match pair_sampler(tr, ins, sidx, compare)? {
        Some((sampler, slot)) => (sampler, Some(slot)),
        None if selected => {
            let var = tr.bindless_sampler_array(sidx, compare)?;
            let at = super::bind_info_offset(tr.plan) + super::BIND_INFO_DWORDS * sidx as u32 + u32::from(compare);
            let idx = tr.sgpr_data(at)?;
            let p = tr.bindless_element_at_index(var, tr.sampler_ty, idx)?;
            (e(tr.b.load(tr.sampler_ty, None, p, None, []))?, Some(idx))
        }
        None => (tr.sampler_value(sidx, compare)?, None),
    };
    let si_ty = tr.b.type_sampled_image(img_ty);
    let simg = e(tr.b.sampled_image(si_ty, None, image, sampler))?;
    if tr.plan.inst_res.get(&ins.pc).is_some_and(|&(r, _)| tr.image_tables.contains_key(&r)) {
        tr.b.decorate(simg, Decoration::NonUniform, []);
    }
    let mut ad = Addr { ins, next: 0 };
    let offset = if has_o { Some(ad.take(tr)?) } else { None };
    let bias = if has_b { Some(ad.take(tr)?) } else { None };
    let zcmp = if has_c { Some(ad.take(tr)?) } else { None };
    let gdims = match idim {
        ImageDim::D1 | ImageDim::D1Array => 1,
        ImageDim::D3 => 3,
        _ => 2,
    };
    let derivs = if has_d {
        let mut dx = Vec::new();
        let mut dy = Vec::new();
        for _ in 0..gdims {
            let v = ad.take(tr)?;
            dx.push(tr.to_f(v)?);
        }
        for _ in 0..gdims {
            let v = ad.take(tr)?;
            dy.push(tr.to_f(v)?);
        }
        Some((dx, dy))
    } else {
        None
    };
    let mut cs = Vec::new();
    for _ in 0..coord_count(idim) {
        let v = ad.take(tr)?;
        cs.push(tr.to_f(v)?);
    }
    let lod_or_clamp = if has_l || has_cl { Some(ad.take(tr)?) } else { None };
    let cube = is_cube(rdim);
    let coord = if cube {
        if !decisions::cube_dimension(&mut tr.emission, Some(ins.pc), idim) {
            tr.warn(format!("{:#x}: cube image sampled with dim {:?}", ins.pc, idim));
        }
        let face = cs.get(2).copied().unwrap_or_else(|| tr.f(0.0));
        if rdim == ImageDim::CubeArray {
            // Face coordinate = slice * 8 + face.
            let k8 = tr.f(8.0);
            let q = e(tr.b.f_div(f, None, face, k8))?;
            let slice = tr.glsl1(f, GLOp::Floor, q)?;
            let s8 = e(tr.b.f_mul(f, None, slice, k8))?;
            let fc = e(tr.b.f_sub(f, None, face, s8))?;
            let d = cube_dir(tr, cs[0], cs[1], fc)?;
            let x = e(tr.b.composite_extract(f, None, d, [0]))?;
            let y = e(tr.b.composite_extract(f, None, d, [1]))?;
            let z = e(tr.b.composite_extract(f, None, d, [2]))?;
            e(tr.b.composite_construct(tr.t.v4f, None, [x, y, z, slice]))?
        } else {
            cube_dir(tr, cs[0], cs[1], face)?
        }
    } else {
        let n_space = match idim {
            ImageDim::D1 | ImageDim::D1Array => 1,
            ImageDim::D3 | ImageDim::Cube => 3,
            _ => 2,
        };
        let mut v: Vec<Word> = cs.iter().take(n_space).copied().collect();
        let layer = if is_array(idim) { cs.get(n_space).copied() } else { None };
        // (The sampler's layer selection clamps a 2D-array sample's slice: Vulkan, textures.adoc, "layer = clamp(RNE(coord), 0,
        // layerCount - 1)", so a 2D-array sample of a 2D T# or of an array T# needs no code for it, `slice_clamp`.)
        if matches!(rdim, ImageDim::D1 | ImageDim::D1Array | ImageDim::D2 | ImageDim::D2Array) {
            if v.len() == 1 {
                // Row centre of the height-1 host image.
                v.push(tr.f(0.5));
            }
            v.truncate(2);
        }
        // A 3D resource sampled by a 1D or 2D instruction (ps 0x1008895d00):
        // the address register after them is its r coordinate, else 0.
        if rdim == ImageDim::D3 && v.len() < 3 {
            if let Some(l) = layer.filter(|_| v.len() == 2) {
                v.push(l);
            }
            while v.len() < 3 {
                v.push(tr.f(0.0));
            }
        }
        if is_array(rdim) {
            let l = match layer {
                Some(l) => l,
                None => tr.f(0.0),
            };
            v.push(l);
        }
        match v.len() {
            1 => v[0],
            2 => e(tr.b.composite_construct(tr.t.v2f, None, v))?,
            3 => e(tr.b.composite_construct(tr.t.v3f, None, v))?,
            _ => e(tr.b.composite_construct(tr.t.v4f, None, v))?,
        }
    };
    if get_lod {
        if !decisions::query_stage(&mut tr.emission, Some(ins.pc), tr.spec.stage) {
            tr.warn(format!("{:#x}: image_get_lod outside fragment shaders returns 0", ins.pc));
            let z = tr.f(0.0);
            let r = e(tr.b.composite_construct(tr.t.v4f, None, [z, z, z, z]))?;
            return write_result(tr, r);
        }
        let l = e(tr.b.image_query_lod(tr.t.v2f, None, simg, coord))?;
        let x = e(tr.b.composite_extract(f, None, l, [0]))?;
        let y = e(tr.b.composite_extract(f, None, l, [1]))?;
        let z = tr.f(0.0);
        let r = e(tr.b.composite_construct(tr.t.v4f, None, [x, y, z, z]))?;
        return write_result(tr, r);
    }
    let implicit_ok = tr.spec.stage == Stage::Fragment;
    let mut operands: Vec<Operand> = Vec::new();
    let mut mask = ImageOperands::NONE;
    let explicit;
    if let (Some((dx, dy)), false) = (&derivs, cube) {
        let (vty, dx, dy) = if gdims == 1 {
            // 1D images are 2D on the host: zero y gradient.
            let z = tr.f(0.0);
            (tr.t.v2f, vec![dx[0], z], vec![dy[0], z])
        } else {
            (if gdims == 2 { tr.t.v2f } else { tr.t.v3f }, dx.clone(), dy.clone())
        };
        let gx = e(tr.b.composite_construct(vty, None, dx))?;
        let gy = e(tr.b.composite_construct(vty, None, dy))?;
        mask |= ImageOperands::GRAD;
        operands.push(Operand::IdRef(gx));
        operands.push(Operand::IdRef(gy));
        explicit = true;
    } else if has_l || has_lz || !implicit_ok || (derivs.is_some() && cube) {
        if !decisions::cube_grad(&mut tr.emission, Some(ins.pc), derivs.is_some()) {
            tr.warn(format!("{:#x}: cube derivatives replaced by lod 0", ins.pc));
        }
        let lod = if has_l {
            let v = lod_or_clamp.unwrap();
            tr.to_f(v)?
        } else {
            tr.f(0.0)
        };
        mask |= ImageOperands::LOD;
        operands.push(Operand::IdRef(lod));
        explicit = true;
    } else {
        if let Some(bv) = bias {
            let bf = tr.to_f(bv)?;
            mask |= ImageOperands::BIAS;
            operands.insert(0, Operand::IdRef(bf));
        }
        explicit = false;
    }
    let mut coord = coord;
    if let (Some(ov), false) = (offset, gather) {
        if decisions::sample_offset(&mut tr.emission, Some(ins.pc), rdim) {
            // Vulkan permits the Offset operand only on gathers: shift the
            // coordinates by offset / level size instead.
            let u = tr.t.u32;
            let z = tr.u(0);
            let six = tr.u(6);
            let k8 = tr.u(8);
            let x = e(tr.b.bit_field_s_extract(u, None, ov, z, six))?;
            let y = e(tr.b.bit_field_s_extract(u, None, ov, k8, six))?;
            let xi = tr.to_i(x)?;
            let yi = tr.to_i(y)?;
            let xf = e(tr.b.convert_s_to_f(f, None, xi))?;
            let yf = e(tr.b.convert_s_to_f(f, None, yi))?;
            let level = if has_l {
                let lv = tr.to_f(lod_or_clamp.unwrap())?;
                let r = tr.glsl1(f, GLOp::RoundEven, lv)?;
                e(tr.b.convert_f_to_s(tr.t.i32, None, r))?
            } else if !has_lz && implicit_ok && derivs.is_none() {
                let q = e(tr.b.image_query_lod(tr.t.v2f, None, simg, coord))?;
                let lv = e(tr.b.composite_extract(f, None, q, [0]))?;
                let r = tr.glsl1(f, GLOp::RoundEven, lv)?;
                e(tr.b.convert_f_to_s(tr.t.i32, None, r))?
            } else {
                tr.i(0)
            };
            let sty = if rdim == ImageDim::D2Array { tr.t.v3i } else { tr.t.v2i };
            let size = e(tr.b.image_query_size_lod(sty, None, image, level))?;
            let w = e(tr.b.composite_extract(tr.t.i32, None, size, [0]))?;
            let h = e(tr.b.composite_extract(tr.t.i32, None, size, [1]))?;
            let wf = e(tr.b.convert_s_to_f(f, None, w))?;
            let hf = e(tr.b.convert_s_to_f(f, None, h))?;
            let dx = e(tr.b.f_div(f, None, xf, wf))?;
            let dy = e(tr.b.f_div(f, None, yf, hf))?;
            let cx = e(tr.b.composite_extract(f, None, coord, [0]))?;
            let cy = e(tr.b.composite_extract(f, None, coord, [1]))?;
            let nx = e(tr.b.f_add(f, None, cx, dx))?;
            let ny = e(tr.b.f_add(f, None, cy, dy))?;
            let cty = if rdim == ImageDim::D2Array { tr.t.v3f } else { tr.t.v2f };
            coord = e(tr.b.composite_insert(cty, None, nx, coord, [0]))?;
            coord = e(tr.b.composite_insert(cty, None, ny, coord, [1]))?;
        } else {
            tr.warn(format!("{:#x}: sample offset on non-2D image ignored", ins.pc));
        }
    }
    if let (Some(ov), true) = (offset, gather) {
        if decisions::gather_offset(&mut tr.emission, Some(ins.pc), rdim) {
            let u = tr.t.u32;
            let z = tr.u(0);
            let six = tr.u(6);
            let k8 = tr.u(8);
            let x = e(tr.b.bit_field_s_extract(u, None, ov, z, six))?;
            let y = e(tr.b.bit_field_s_extract(u, None, ov, k8, six))?;
            let xi = tr.to_i(x)?;
            let yi = tr.to_i(y)?;
            let off = e(tr.b.composite_construct(tr.t.v2i, None, [xi, yi]))?;
            mask |= ImageOperands::OFFSET;
            operands.push(Operand::IdRef(off));
        } else {
            tr.warn(format!("{:#x}: sample offset on non-2D image ignored", ins.pc));
        }
    }
    if !decisions::min_lod(&mut tr.emission, Some(ins.pc), has_cl, has_l) {
        tr.warn(format!("{:#x}: min-lod clamp ignored", ins.pc));
    }
    let m = if mask == ImageOperands::NONE { None } else { Some(mask) };
    let res = if let (true, Some(zc)) = (manual_cmp, zcmp) {
        let zf = tr.to_f(zc)?;
        // A gather's offset operand (samples had theirs folded into coord).
        let goff = if gather && mask.contains(ImageOperands::OFFSET) { operands.last().cloned() } else { None };
        let arrayed = matches!(rdim, ImageDim::D1Array | ImageDim::D2Array);
        compare_texels(tr, ins, image, simg, coord, zf, arrayed, gather, goff)?
    } else if gather {
        let comp = tr.u(match ins.mimg_dmask() {
            2 => 1,
            4 => 2,
            8 => 3,
            _ => 0,
        });
        // Gather has no LOD/gradient operands (it samples level 0).
        let (m, operands) = if explicit {
            let keep: Vec<Operand> = if mask.contains(ImageOperands::OFFSET) { vec![operands.last().unwrap().clone()] } else { vec![] };
            (if keep.is_empty() { None } else { Some(ImageOperands::OFFSET) }, keep)
        } else {
            (m, operands)
        };
        if let Some(zc) = zcmp {
            let zf = tr.to_f(zc)?;
            e(tr.b.image_dref_gather(res_ty, None, simg, coord, zf, m, operands))?
        } else {
            e(tr.b.image_gather(res_ty, None, simg, coord, comp, m, operands))?
        }
    } else if let Some(zc) = zcmp {
        let zf = tr.to_f(zc)?;
        let r = if explicit { e(tr.b.image_sample_dref_explicit_lod(f, None, simg, coord, zf, mask, operands))? } else { e(tr.b.image_sample_dref_implicit_lod(f, None, simg, coord, zf, m, operands))? };
        let z = tr.f(0.0);
        let one = tr.f(1.0);
        e(tr.b.composite_construct(tr.t.v4f, None, [r, z, z, one]))?
    } else if matches!(rdim, ImageDim::D2Msaa | ImageDim::D2MsaaArray) {
        // A sample of a multisampled resource (learned specs of four programs,
        // e.g. cs 0xffafd65f8762677f): SPIR-V samples none, so sample 0 of
        // the texel the coordinates fall in is fetched.
        ms_fetch(tr, image, coord, rdim == ImageDim::D2MsaaArray, res_ty)?
    } else if explicit {
        e(tr.b.image_sample_explicit_lod(res_ty, None, simg, coord, mask, operands))?
    } else {
        e(tr.b.image_sample_implicit_lod(res_ty, None, simg, coord, m, operands))?
    };
    // After the sample (its sampled image is consumed in this block; the
    // statistics open blocks of their own).
    if tr.spec.bindless && tr.spec.lod_stats {
        // The fixed layout: the feedback buffer by address and the level determined by the form's rule (`lodfeed`).
        let msaa = matches!(rdim, ImageDim::D2Msaa | ImageDim::D2MsaaArray);
        let lu = super::lodfeed::lod_use(name, tr.spec.stage, msaa);
        // Gradients of a cube are replaced by LOD 0 in the read above: the level Vulkan selects is that of an explicit LOD 0.
        let form = if lu.form == super::lodfeed::LodForm::Gradient && cube { super::lodfeed::LodForm::ExplicitZero } else { lu.form };
        if form.handled() {
            let grad = match (&derivs, cube) {
                (Some((dx, dy)), false) => Some((dx.as_slice(), dy.as_slice())),
                _ => None,
            };
            let s = super::lodfeed::SampleIn {
                image,
                simg,
                slots: image_slot.zip(sampler_slot),
                coord,
                rdim,
                bias,
                lod: if has_l { lod_or_clamp } else { None },
                clamp: if has_cl && !has_l { lod_or_clamp } else { None },
                grad,
            };
            super::lodfeed::after_sample(tr, ins, &s, form, observer)?;
        }
    } else if tr.lod_stats_var.is_some() && !gather && !has_c {
        let how = match (&derivs, cube) {
            (Some((dx, dy)), false) => LodHow::Grad(dx.clone(), dy.clone()),
            _ if has_l => LodHow::Explicit(lod_or_clamp.unwrap()),
            _ if explicit => LodHow::Base,
            _ => LodHow::Implicit(bias),
        };
        record_lod(tr, ins, image, simg, coord, rdim, how)?;
    }
    write_result(tr, res)
}

/// Depth-comparison sampling of a color image (emulated: Vulkan defines
/// comparison only for depth formats): gathers the 2x2 footprint with a plain
/// sampler, compares each texel with the reference by the S# DEPTH_COMPARE_FUNC
/// (word0[14:12], `ref func texel` as the hardware and Vulkan define it) and,
/// for samples, filters the four results bilinearly (LINEAR mag filter,
/// word2[20]; PCF as the hardware does) or takes the nearest one. Gathers
/// return the four comparisons. The result is (r, 0, 0, 1) for samples.
#[allow(clippy::too_many_arguments)]
fn compare_texels<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, image: Word, simg: Word, coord: Word, zref: Word, arrayed: bool, gather: bool, goff: Option<Operand>) -> R<Word> {
    let f = tr.t.f32;
    let u = tr.t.u32;
    let bt = tr.t.bool_;
    let comp0 = tr.u(0);
    let (gm, gops) = match goff {
        Some(o) => (Some(ImageOperands::OFFSET), vec![o]),
        None => (None, vec![]),
    };
    let g = e(tr.b.image_gather(tr.t.v4f, None, simg, coord, comp0, gm, gops))?;
    let sb = ins.mimg_ssamp() as u32;
    let w0 = tr.sreg(sb)?;
    let w2 = tr.sreg(sb + 2)?;
    let k12 = tr.u(12);
    let k7 = tr.u(7);
    let func = e(tr.b.shift_right_logical(u, None, w0, k12))?;
    let func = e(tr.b.bitwise_and(u, None, func, k7))?;
    let one = tr.f(1.0);
    let zero = tr.f(0.0);
    let t_true = tr.b.constant_true(bt);
    let t_false = tr.b.constant_false(bt);
    let mut c = [0; 4];
    for (k, ck) in c.iter_mut().enumerate() {
        let t = e(tr.b.composite_extract(f, None, g, [k as u32]))?;
        let lt = e(tr.b.f_ord_less_than(bt, None, zref, t))?;
        let eq = e(tr.b.f_ord_equal(bt, None, zref, t))?;
        let gt = e(tr.b.f_ord_greater_than(bt, None, zref, t))?;
        let le = e(tr.b.logical_or(bt, None, lt, eq))?;
        let ge = e(tr.b.logical_or(bt, None, gt, eq))?;
        let ne = e(tr.b.f_unord_not_equal(bt, None, zref, t))?;
        let mut r = t_false;
        for (v, cond) in [(1u32, lt), (2, eq), (3, le), (4, gt), (5, ne), (6, ge), (7, t_true)] {
            let kv = tr.u(v);
            let is = e(tr.b.i_equal(bt, None, func, kv))?;
            r = e(tr.b.select(bt, None, is, cond, r))?;
        }
        *ck = e(tr.b.select(f, None, r, one, zero))?;
    }
    if gather {
        return Ok(e(tr.b.composite_construct(tr.t.v4f, None, c))?);
    }
    // Weights of the footprint: gather order x = (i0,j1), y = (i1,j1),
    // z = (i1,j0), w = (i0,j0).
    let lod0 = tr.i(0);
    let szty = if arrayed { tr.t.v3i } else { tr.t.v2i };
    let size = e(tr.b.image_query_size_lod(szty, None, image, lod0))?;
    let half = tr.f(0.5);
    let mut fr = [0; 2];
    for (k, fk) in fr.iter_mut().enumerate() {
        let n = e(tr.b.composite_extract(tr.t.i32, None, size, [k as u32]))?;
        let nf = e(tr.b.convert_s_to_f(f, None, n))?;
        let x = e(tr.b.composite_extract(f, None, coord, [k as u32]))?;
        let tx = e(tr.b.f_mul(f, None, x, nf))?;
        let tx = e(tr.b.f_sub(f, None, tx, half))?;
        *fk = tr.glsl1(f, GLOp::Fract, tx)?;
    }
    let bottom = tr.glsl3(f, GLOp::FMix, c[3], c[2], fr[0])?;
    let top = tr.glsl3(f, GLOp::FMix, c[0], c[1], fr[0])?;
    let bil = tr.glsl3(f, GLOp::FMix, bottom, top, fr[1])?;
    let ihi = e(tr.b.f_ord_greater_than_equal(bt, None, fr[0], half))?;
    let jhi = e(tr.b.f_ord_greater_than_equal(bt, None, fr[1], half))?;
    let nb = e(tr.b.select(f, None, ihi, c[2], c[3]))?;
    let nt = e(tr.b.select(f, None, ihi, c[1], c[0]))?;
    let near = e(tr.b.select(f, None, jhi, nt, nb))?;
    let k20 = tr.u(20);
    let k1 = tr.u(1);
    let mag = e(tr.b.shift_right_logical(u, None, w2, k20))?;
    let mag = e(tr.b.bitwise_and(u, None, mag, k1))?;
    let k0 = tr.u(0);
    let lin = e(tr.b.i_not_equal(bt, None, mag, k0))?;
    let r = e(tr.b.select(f, None, lin, bil, near))?;
    let z = tr.f(0.0);
    let one = tr.f(1.0);
    Ok(e(tr.b.composite_construct(tr.t.v4f, None, [r, z, z, one]))?)
}

// ---------------------------------------------------------------------------
// Exports

/// The two Z clip planes as clip distances (`Spec::clip_planes`): near is the position's z (a primitive is clipped where it
/// is below 0, the Vulkan clip volume 0 <= z <= w) and far is w - z. The draw's clip control dword (`clip_info_offset`, bit 0
/// near, bit 1 far) says which plane clips; one that does not writes 1.0, positive everywhere, so no primitive is clipped by
/// it. Vulkan (chapters/clipping.adoc, Primitive Clipping): a primitive is clipped to the half-space where each clip distance
/// is not negative, and the interpolated distance is linear in clip space, as the hardware clips against its plane.
///
/// With the stage's own clip distances (`Spec::vs_out`, `posexport`) the array is longer (the two planes are its first two elements) and
/// the planes are stored as elements; without them it is the two-element array stored whole, as it always was.
fn clip_distances<H: EmissionHook>(tr: &mut T<'_, H>, z: Word, w: Word) -> R<()> {
    let (u, f, bt) = (tr.t.u32, tr.t.f32, tr.t.bool_);
    let two = tr.u(2);
    let arr_ty = tr.b.type_array(f, two);
    let (var, len) = super::posexport::clip_var(tr);
    let info = tr.sgpr_data(super::clip_info_offset(&tr.plan, tr.spec.bindless))?;
    let zero = tr.u(0);
    let one_f = tr.f(1.0);
    let far_d = e(tr.b.f_sub(f, None, w, z))?;
    let mut d = Vec::with_capacity(2);
    for (bit, plane) in [(1u32, z), (2, far_d)] {
        let m = tr.u(bit);
        let on = e(tr.b.bitwise_and(u, None, info, m))?;
        let clips = e(tr.b.i_not_equal(bt, None, on, zero))?;
        d.push(e(tr.b.select(f, None, clips, plane, one_f))?);
    }
    if len == 2 {
        let v = e(tr.b.composite_construct(arr_ty, None, d))?;
        return ok(tr.b.store(var, v, None, []));
    }
    let p = tr.b.type_pointer(None, StorageClass::Output, f);
    for (k, plane) in d.into_iter().enumerate() {
        let at = tr.u(k as u32);
        let elem = e(tr.b.access_chain(p, None, var, [at]))?;
        ok(tr.b.store(elem, plane, None, []))?;
    }
    Ok(())
}

/// A word of the vertex form block (`Spec::pa_form`, `vertex_form_info_offset`), as the u32 the draw wrote.
fn vf_word<H: EmissionHook>(tr: &mut T<'_, H>, k: u32) -> R<Word> {
    tr.sgpr_data(super::vertex_form_info_offset(&tr.plan, tr.spec.bindless) + k)
}

/// A word of the vertex form block as f32.
fn vf_f32<H: EmissionHook>(tr: &mut T<'_, H>, k: u32) -> R<Word> {
    let w = vf_word(tr, k)?;
    tr.to_f(w)
}

/// Bit `n` of a u32 word, as a bool.
fn bit_set<H: EmissionHook>(tr: &mut T<'_, H>, word: Word, n: u32) -> R<Word> {
    let (u, bt) = (tr.t.u32, tr.t.bool_);
    let m = tr.u(1 << n);
    let a = e(tr.b.bitwise_and(u, None, word, m))?;
    let z = tr.u(0);
    e(tr.b.i_not_equal(bt, None, a, z))
}

/// The console's position as the Vulkan clip position of the render-area viewport (`PaForm::xform`): the transform the console runs after its
/// vertex stage (PA_CL_VTE_CNTL, RDNA2 register database `gfx103.json`; the viewport words of the draw's block) and the inverse of the Vulkan
/// viewport transform (Vulkan, Controlling the Viewport: x_f = (w / 2) x_d + (x + w / 2)), so the Vulkan viewport maps the result to the window
/// coordinate the console's transform gives. Per axis a: `n_a` the position divided by the clip w (`wc`) unless its format bit says it was
/// already divided (VTX_XY_FMT 1 for x and y, VTX_Z_FMT 1 for z; radeonsi pairs both with all six enables clear and CLIP_DISABLE for
/// window-space positions, `si_state_shaders.cpp`), then the console's window coordinate `S_a n_a + O_a` (the block holds the scale 1 and offset 0 of
/// an enable that is clear), then `((window - O_vk) / S_vk) wc`. `wc` is the position's w (VTX_W0_FMT 1, the form radeonsi sets on every ordinary
/// draw) or its reciprocal (0: W0 holds 1/w, the only other reading). Exact for every combination up to f32 rounding; per vertex, about
/// twenty-five ALU operations, only in a form draw.
fn window_form<H: EmissionHook>(tr: &mut T<'_, H>, raw: &[Word]) -> R<Vec<Word>> {
    use super::{VF_TARGET, VF_VIEWPORT, VF_VTE};
    let f = tr.t.f32;
    let vte = vf_word(tr, VF_VTE)?;
    let xy_fmt = bit_set(tr, vte, 8)?;
    let z_fmt = bit_set(tr, vte, 9)?;
    let w0_fmt = bit_set(tr, vte, 10)?;
    let one = tr.f(1.0);
    let inv = e(tr.b.f_div(f, None, one, raw[3]))?;
    let wc = e(tr.b.select(f, None, w0_fmt, raw[3], inv))?;
    let mut out = Vec::with_capacity(4);
    for (k, fmt) in [(0u32, xy_fmt), (1, xy_fmt), (2, z_fmt)] {
        let div = e(tr.b.f_div(f, None, raw[k as usize], wc))?;
        let n = e(tr.b.select(f, None, fmt, raw[k as usize], div))?;
        let s = vf_f32(tr, VF_VIEWPORT + 2 * k)?;
        let o = vf_f32(tr, VF_VIEWPORT + 2 * k + 1)?;
        let win = tr.glsl3(f, GLOp::Fma, s, n, o)?;
        let inv_vk = vf_f32(tr, VF_TARGET + 2 * k)?;
        let off_vk = vf_f32(tr, VF_TARGET + 2 * k + 1)?;
        let d = e(tr.b.f_sub(f, None, win, off_vk))?;
        let ndc = e(tr.b.f_mul(f, None, d, inv_vk))?;
        out.push(e(tr.b.f_mul(f, None, ndc, wc))?);
    }
    out.push(wc);
    Ok(out)
}

/// The clip and cull distances of a vertex stage with a vertex form (`Spec::pa_form`), from the console's position `raw` (x, y, z, w) as the program
/// exported it: the two Z planes (the near plane is `a z + b w` of the block where the form has a programmable near plane or the position
/// transform, else z as `clip_distances` has it), the user clip planes (PA_CL_UCP_n: a vertex is clipped where dot(plane, position) is negative;
/// Vulkan, clipping.adoc: clipped to the half-space where a clip distance is not negative, or, as `CullDistance`, discarded where it is negative at
/// every vertex of a primitive), and with `xy_clip` the planes x = +-w, y = +-w. A plane that is off writes 1.0, positive everywhere. Per vertex: four
/// multiply-adds and a select per declared plane.
fn form_distances<H: EmissionHook>(tr: &mut T<'_, H>, raw: &[Word]) -> R<()> {
    use super::{VF_CONTROL, VF_NEAR_A, VF_NEAR_B, VF_PLANES};
    let (u, f, bt) = (tr.t.u32, tr.t.f32, tr.t.bool_);
    let form = tr.spec.pa_form;
    let (z, w) = (raw[2], raw[3]);
    let info = tr.sgpr_data(super::clip_info_offset(&tr.plan, tr.spec.bindless))?;
    let zero = tr.u(0);
    let one_f = tr.f(1.0);
    let far_d = e(tr.b.f_sub(f, None, w, z))?;
    let near_d = if form.prog_near || form.xform {
        let (a, b) = (vf_f32(tr, VF_NEAR_A)?, vf_f32(tr, VF_NEAR_B)?);
        let bw = e(tr.b.f_mul(f, None, b, w))?;
        tr.glsl3(f, GLOp::Fma, a, z, bw)?
    } else {
        z
    };
    let p = tr.b.type_pointer(None, StorageClass::Output, f);
    let (clip, clip_len) = super::posexport::clip_var(tr);
    let own = tr.spec.vs_out.map_or((0, 0), |w| super::posexport::Layout::of(w).counts());
    let z_planes = u32::from(tr.spec.clip_planes) * 2;
    let mut clip_at = z_planes + own.0;
    let mut cull_at = own.1;
    let mut store = |tr: &mut T<'_, H>, var: Word, at: u32, v: Word| -> R<()> {
        let at = tr.u(at);
        let elem = e(tr.b.access_chain(p, None, var, [at]))?;
        ok(tr.b.store(elem, v, None, []))
    };
    if tr.spec.clip_planes {
        for (k, (bit, plane)) in [(1u32, near_d), (2, far_d)].into_iter().enumerate() {
            let m = tr.u(bit);
            let on = e(tr.b.bitwise_and(u, None, info, m))?;
            let clips = e(tr.b.i_not_equal(bt, None, on, zero))?;
            let d = e(tr.b.select(f, None, clips, plane, one_f))?;
            store(tr, clip, k as u32, d)?;
        }
    }
    debug_assert!(clip_len >= clip_at);
    let control = vf_word(tr, VF_CONTROL)?;
    let mut rank = 0;
    for k in 0..6u32 {
        if form.ucp >> k & 1 == 0 {
            continue;
        }
        let mut comp = Vec::with_capacity(4);
        for c in 0..4 {
            comp.push(vf_f32(tr, VF_PLANES + 4 * k + c)?);
        }
        let mut acc = e(tr.b.f_mul(f, None, comp[3], raw[3]))?;
        for c in (0..3).rev() {
            acc = tr.glsl3(f, GLOp::Fma, comp[c], raw[c], acc)?;
        }
        let on = bit_set(tr, control, k)?;
        let d = e(tr.b.select(f, None, on, acc, one_f))?;
        if form.ucp_culls() {
            let (cull, _) = super::posexport::cull_var(tr);
            store(tr, cull, cull_at + rank, d)?;
        } else {
            store(tr, clip, clip_at + rank, d)?;
        }
        rank += 1;
    }
    if form.ucp_culls() {
        cull_at += rank;
        let _ = cull_at;
    } else {
        clip_at += rank;
    }
    if form.xy_clip {
        let on = bit_set(tr, control, 6)?;
        let mut sides = Vec::with_capacity(4);
        for c in [0usize, 1] {
            sides.push(e(tr.b.f_sub(f, None, w, raw[c]))?);
            sides.push(e(tr.b.f_add(f, None, w, raw[c]))?);
        }
        for (k, d) in sides.into_iter().enumerate() {
            let d = e(tr.b.select(f, None, on, d, one_f))?;
            store(tr, clip, clip_at + k as u32, d)?;
        }
    }
    Ok(())
}

/// The point size of the draw (`Spec::clip_planes`): `PointSize` is the size the draw's control dword (`clip_info_offset`, bits 16..31) holds in
/// 12.4 fixed point of the half size (PA_SU_POINT_SIZE after PA_SU_POINT_MINMAX; radeonsi `si_state.c`: "HEIGHT = WIDTH = size * 8" for a size of
/// `size` pixels), i.e. bits / 8 pixels. A word of 0 is Vulkan's default (Built-in Variables, PointSize: "If PointSize is not written, a default
/// value of 1.0 is used"). Vulkan clamps the written value to pointSizeRange and supports a size other than 1.0 only with largePoints; the draw
/// refuses (`point_size_unoffered`) a size the device does not offer. Per vertex: one load of the dword, a shift, a convert, a divide and a select.
///
/// The stage has one `PointSize` variable (`posexport::point_size_var`) and one writer of it: where PA_CL_VS_OUT_CNTL.USE_VTX_POINT_SIZE is set the
/// program's own export is the size (the hardware reads it from the position export, `posexport`) and the draw's dword is not read, else this
/// is (`posexport::program_sets_point_size`).
fn point_size<H: EmissionHook>(tr: &mut T<'_, H>) -> R<()> {
    if super::posexport::program_sets_point_size(tr.spec.vs_out) {
        return Ok(());
    }
    let (u, f, bt) = (tr.t.u32, tr.t.f32, tr.t.bool_);
    let var = super::posexport::point_size_var(tr);
    let info = tr.sgpr_data(super::clip_info_offset(&tr.plan, tr.spec.bindless))?;
    let sixteen = tr.u(16);
    let half = e(tr.b.shift_right_logical(u, None, info, sixteen))?;
    let zero = tr.u(0);
    let unset = e(tr.b.i_equal(bt, None, half, zero))?;
    let x = e(tr.b.convert_u_to_f(f, None, half))?;
    let eight = tr.f(8.0);
    let size = e(tr.b.f_div(f, None, x, eight))?;
    let one = tr.f(1.0);
    let v = e(tr.b.select(f, None, unset, one, size))?;
    ok(tr.b.store(var, v, None, []))
}

pub(super) fn packed_export_enable_supported(en: u32) -> bool {
    matches!(en, 0 | 3 | 12 | 15)
}

pub(super) fn mrt_format_supported(format: u8) -> bool {
    format <= 9
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ExportTarget {
    Color,
    Depth,
    NoData,
    Position,
    AdditionalPosition,
    Parameter,
    Undefined,
}

pub(super) fn export_target(target: u32) -> ExportTarget {
    decisions::decide_export_target(&mut crate::seal::Evaluation::off(), target)
}

/// An export to the Z target (MRTZ, target 8): the pixel's depth, stencil reference and coverage mask.
///
/// The ISA guide defines the target ("8: Z") and the EN bits, and says nothing of what each channel carries. The channels are
/// those of AMD's own compiler code, Mesa `src/amd/common/ac_shader_util.c`, `ac_export_mrt_z` (read from the Fuchsia mirror of that
/// file): "All other formats" (32-bit data, COMPR 0): depth in `out[0]` (enabled-channels bit 0x1), stencil in `out[1]` (0x2),
/// sample mask in `out[2]` (0x4); the `V_028710_SPI_SHADER_UINT16_ABGR` format (COMPR 1, stencil and sample mask only): stencil in
/// X[23:16] ("Stencil should be in X[23:16]", `out[0]`, enabled channels 0x3) and the sample mask in Y[15:0] ("SampleMask should be
/// in Y[15:0]", `out[1]`, 0xc), X and Y being the two dwords (VSRC0 and VSRC1) of a compressed export. The alpha channel (0x8) is
/// Mesa's GFX11 alpha-to-coverage route only; no DB field of this hardware reads it (`gfx103.json` DB_SHADER_CONTROL), so it is
/// ignored and counted (`mrtz_alpha`).
///
/// The stencil is Vulkan's `FragStencilRefEXT` (VK_EXT_shader_stencil_export, `StencilExportEXT`, SPV_EXT_shader_stencil_export)
/// and the mask its `SampleMask` output, each a value for all samples of the fragment: Vulkan (chapters/builtins, FragStencilRefEXT):
/// "will make that variable contain the new stencil reference value for all samples covered by the fragment. This value will be used
/// as the stencil reference value used in stencil testing." and "Only the least significant s bits of the integer value of the
/// variable decorated with FragStencilRefEXT are considered for stencil testing, where s is the number of bits in the stencil
/// framebuffer attachment, and higher order bits are discarded." The value the guest exports is the stencil value and the mask as
/// the compiler above emits them, so the same bits go to the same built-ins. Which channels the hardware reads is the stage's
/// SPI_SHADER_Z_FORMAT (`Spec` does not carry it: the store build checks each MRTZ export against the format its pixel shader's
/// header records, `wholeset::relayout`).
///
/// With `Spec::stencil_dropped` the stencil channel is not emitted: no value, no output, no `StencilExportEXT` capability or
/// extension and no `StencilRefReplacingEXT` mode (the runtime sets it only for a draw whose stencil test reads no exported value;
/// Vulkan: the exported value "will be used as the stencil reference value used in stencil testing", so nothing reads it). The
/// export is noted in `T::stencil_dropped` for the early-fragment-test decision. The depth and the mask are emitted as before.
///
/// With `PaForm::stencil_bit` (one bit pass of a stencil export, a device without the extension) the stencil value is kept as a value and not
/// an output, and the fragment is discarded (`OpKill`) where bit `b` of it is clear, for the active lanes. With `PaForm::stencil_class` `(value, mask)`
/// (one class pass of a stencil export, the same devices) the stencil value is likewise no output and the fragment is discarded where
/// `exported & mask != value`. Vulkan (Fragment Operations, Shader Termination and Demotion): a fragment shader terminated by `OpKill` has "samples covered by
/// that shader invocation have their coverage mask bits set to 0", so a discarded fragment's depth, stencil and colour writes do not happen. The export has a
/// stencil channel or the form changes nothing (the runtime builds it only for a program whose registers export one).
fn mrtz<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, vals: &[Word], act: Word) -> R<()> {
    let en = ins.exp_en();
    let (u, f) = (tr.t.u32, tr.t.f32);
    let (mut depth, mut stencil, mut mask): (Option<Word>, Option<Word>, Option<Word>) = (None, None, None);
    // `PaForm::stencil_bit` and `stencil_class`: the stencil value is read for the discard below and is no output of the module (the export counts as present).
    let (bit_pass, class_pass) = (tr.spec.pa_form.stencil_bit, tr.spec.pa_form.stencil_class);
    let pass = bit_pass.is_some() || class_pass.is_some();
    if ins.exp_compr() {
        // Valid EN for a compressed export: 0x0, 0x3, 0xC, 0xF (guide, Table 56): [0] enables VSRC0, [2] enables VSRC1.
        if !decisions::packed_export(&mut tr.emission, Some(ins.pc), en) {
            tr.warn(format!("{:#x}: mrtz compressed export with EN {en:#x}", ins.pc));
            return Ok(());
        }
        if en & 3 != 0 {
            if tr.spec.stencil_dropped && !pass {
                tr.stencil_dropped = true;
            } else {
                let x = tr.to_u(vals[0])?;
                let k16 = tr.u(16);
                let k8 = tr.u(8);
                stencil = Some(e(tr.b.bit_field_u_extract(u, None, x, k16, k8))?);
            }
        }
        // `Spec::smask_dropped` (covdbs2 row 74): the mask channel is not emitted, the depth block reads none (MASK_EXPORT_ENABLE clear).
        if en & 0xC != 0 && !tr.spec.smask_dropped {
            let y = tr.to_u(vals[1])?;
            let z = tr.u(0);
            let k16 = tr.u(16);
            mask = Some(e(tr.b.bit_field_u_extract(u, None, y, z, k16))?);
        }
    } else {
        if en & 1 != 0 {
            depth = Some(tr.to_f(vals[0])?);
        }
        if en & 2 != 0 {
            if tr.spec.stencil_dropped && !pass {
                tr.stencil_dropped = true;
            } else {
                stencil = Some(tr.to_u(vals[1])?);
            }
        }
        if en & 4 != 0 && !tr.spec.smask_dropped {
            mask = Some(tr.to_u(vals[2])?);
        }
        // The alpha channel (0x8) has no consumer on this hardware: no DB register field takes an alpha from the Z export (Mesa
        // `gfx103.json` DB_SHADER_CONTROL: Z_EXPORT_ENABLE, STENCIL_TEST_VAL_EXPORT_ENABLE, STENCIL_OP_VAL_EXPORT_ENABLE and
        // MASK_EXPORT_ENABLE are the Z exports; Mesa routes alpha to coverage through the Z export on GFX11 only). It is ignored,
        // and a draw whose pixel stage exports it counts `mrtz_alpha_ignored` (`mrtz_alpha`).
        // `Spec::mrtz_alpha_color0` (covdbs2 row 73): with COVERAGE_TO_MASK_ENABLE the alpha is the one alpha to coverage reads (Mesa
        // `radv_cmd_buffer.c`: "the alpha value from MRTZ.a for alpha-to-coverage"), which Vulkan reads from the Location 0 output alone (Fragment
        // Operations, Multisample Coverage): it is stored to the alpha of the float output at Location 0, whose other channels the export to colour
        // target 0 writes (`color_export` leaves the alpha to this store).
        if en & 8 != 0 && tr.spec.mrtz_alpha_color0 {
            let alpha = tr.to_f(vals[3])?;
            let var = color0_float_output(tr)?;
            let fp = tr.b.type_pointer(None, StorageClass::Output, tr.t.f32);
            let three = tr.u(3);
            tr.guarded(act, &mut |tr| {
                let elem = e(tr.b.access_chain(fp, None, var, [three]))?;
                ok(tr.b.store(elem, alpha, None, []))
            })?;
        }
    }
    if let (true, Some(value)) = (pass, stencil) {
        // One pass of a stencil export (`PaForm::stencil_bit`, `stencil_class`): the fragment whose exported value is not the pass's is discarded, so the
        // pass's fixed-function stencil operations (a REPLACE of 0xFF under the write mask of one bit, or the game's own operations with the reference
        // register set to the class value) reach only the fragments the pass is for. The export itself is no output (no capability, no extension, no
        // `FragStencilRefEXT`): the module is the dropped module plus this discard.
        tr.stencil_dropped = true;
        stencil = None;
        let zero = tr.u(0);
        let off_pass = match (bit_pass, class_pass) {
            (Some(bit), _) => {
                let bit_mask = tr.u(1u32 << (bit & 7));
                let and = e(tr.b.bitwise_and(u, None, value, bit_mask))?;
                e(tr.b.i_equal(tr.t.bool_, None, and, zero))?
            }
            (None, Some((class, mask))) => {
                let (class, mask) = (tr.u(u32::from(class & mask)), tr.u(u32::from(mask)));
                let and = e(tr.b.bitwise_and(u, None, value, mask))?;
                e(tr.b.i_not_equal(tr.t.bool_, None, and, class))?
            }
            (None, None) => unreachable!("`pass` is set by one of the two forms"),
        };
        let kill_if = e(tr.b.logical_and(tr.t.bool_, None, act, off_pass))?;
        let (merge, kill) = (tr.b.id(), tr.b.id());
        ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
        ok(tr.b.branch_conditional(kill_if, kill, merge, []))?;
        e(tr.b.begin_block(Some(kill)))?;
        super::pops_end(tr)?;
        ok(tr.b.kill())?;
        e(tr.b.begin_block(Some(merge)))?;
    }
    if let Some(d) = depth {
        let var = match tr.out_depth {
            Some(v) => v,
            None => {
                let v = tr.output(f, Some(BuiltIn::FragDepth), None);
                tr.out_depth = Some(v);
                v
            }
        };
        tr.guarded(act, &mut |tr| ok(tr.b.store(var, d, None, [])))?;
    }
    if let Some(sv) = stencil {
        let var = match tr.out_stencil {
            Some(v) => v,
            None => {
                tr.b.capability(spirv::Capability::StencilExportEXT);
                tr.b.extension("SPV_EXT_shader_stencil_export");
                let v = tr.output(tr.t.i32, Some(BuiltIn::FragStencilRefEXT), None);
                tr.out_stencil = Some(v);
                v
            }
        };
        let si = tr.to_i(sv)?;
        tr.guarded(act, &mut |tr| ok(tr.b.store(var, si, None, [])))?;
    }
    if let Some(mv) = mask {
        let var = super::psout::mask_var(tr);
        // A form with per-pixel AA masks (`psout`): the program's mask is narrowed by the pixel's.
        let mv = match (tr.spec.ps_out.aa, tr.aa_val) {
            (Some(a), Some(m)) if a.out => e(tr.b.bitwise_and(u, None, mv, m))?,
            _ => mv,
        };
        let p = tr.b.type_pointer(None, StorageClass::Output, u);
        let z = tr.u(0);
        tr.guarded(act, &mut |tr| {
            let elem = e(tr.b.access_chain(p, None, var, [z]))?;
            ok(tr.b.store(elem, mv, None, []))
        })?;
    }
    Ok(())
}

/// The float output of colour slot 0 at its Location (the one `export`'s colour path declares for a single-class float slot), found or declared: the
/// `mrtz_alpha_color0` form writes its alpha from the Z export, whichever of the two exports comes first.
fn color0_float_output<H: EmissionHook>(tr: &mut T<'_, H>) -> R<Word> {
    if let Some(&(_, var)) = tr.out_mrt.get(&0) {
        return Ok(var);
    }
    let ty = tr.t.v4f;
    if tr.mrt_at[0] == u32::MAX {
        return Err("mrtz_alpha_color0: the program exports no colour target 0 (no Location 0)".to_string());
    }
    let v = tr.output(ty, None, Some(tr.mrt_at[0]));
    tr.out_mrt.insert(0, (ty, v));
    Ok(v)
}

/// The 32-bit channel enables of a COMPR parameter export with half-dword enables `en` (valid 0x0, 3, C, F: `packed_export_enable_supported`):
/// the VSRC0 dword (EN bits 0 and 1) is channel 0 and the VSRC1 dword (EN bits 2 and 3) channel 1. A half enable that does not enable the
/// whole dword (EN 1, 2, 4..) names no valid export and enables nothing.
/// Cost: none per frame; a few bit operations per export at translation time.
pub fn compressed_param_en(en: u32) -> u32 {
    u32::from(en & 3 == 3) | u32::from(en & 0xC == 0xC) << 1
}

/// Whether the program exports the alpha channel (enabled-channels bit 0x8 of an uncompressed export) to the Z target: the draw counts
/// `mrtz_alpha_ignored` for it (`mrtz`: no DB field of this hardware reads it).
pub fn mrtz_alpha(insts: &[Inst]) -> bool {
    insts.iter().any(|i| i.enc == Enc::Exp && i.exp_target() == 8 && !i.exp_compr() && i.exp_en() & 8 != 0)
}

/// Whether every fragment of a draw exports the same stencil value from this pixel program (`StencilExportShape::value_uniform` of the runtime's stencil
/// export plan). Proven only for the one shape of program that makes it plain: the program's instructions are scalar loads, constant moves into
/// vector registers, exports and non-branching SOPP instructions, so no vector register holds anything but a constant move of an SGPR or an inline or
/// literal constant (the SGPRs of a pixel stage are its user data and its scalar loads: the same for every fragment of the draw), and every Z export that
/// has a stencil channel (EN bit 1 of an uncompressed export; a compressed export packs it and is not proven) reads a vector register that exactly one
/// constant move writes. A program with an interpolation, a texture or buffer access, a branch, a vector ALU instruction other than the constant
/// move, a scalar ALU instruction, or no Z export with a stencil channel is not proven (false: the plan then orders the passes by primitive, which is exact
/// and dearer). The SGPR operands that count as uniform are 0 to 105, the inline constants 128 to 208 and 240 to 248 and the literal (255): a special
/// register (VCC, M0, EXEC, SCC) is lane or wave state.
/// Cost: one pass over the program, once per distinct draw key.
pub fn stencil_export_uniform(insts: &[Inst]) -> bool {
    let uniform_source = |src: u16| src < 106 || (128..=208).contains(&src) || (240..=248).contains(&src) || src == crate::OP_LITERAL;
    // The VGPRs the constant moves seen so far wrote, in program order (the program has no branch: it runs once, in this order).
    let mut movers: Vec<u16> = Vec::new();
    let mut proven = false;
    for i in insts {
        match i.enc {
            Enc::Exp => {
                if i.exp_target() == 8 {
                    if i.exp_compr() {
                        if i.exp_en() & 3 != 0 {
                            return false;
                        }
                    } else if i.exp_en() & 2 != 0 {
                        let src = i.exp_src(1);
                        if movers.iter().filter(|&&m| m == src).count() != 1 {
                            return false;
                        }
                        proven = true;
                    }
                }
            }
            Enc::Sopp if i.branch_target().is_none() => {}
            Enc::Smem if i.base_name().is_some_and(|n| n.starts_with("s_load") || n.starts_with("s_buffer_load")) => {}
            Enc::Vop1 if i.base_name() == Some("v_mov_b32") && uniform_source(i.src(0)) => movers.push(i.vdst()),
            _ => return false,
        }
    }
    proven
}

/// The rule for an export with EN=0 to a colour target (MRT0-7) or MRTZ, named `export_enable_empty_color_no_write`. Best evidence (owner
/// G391: no console to ask, a general answer is taken): RDNA 2 ISA Table 106 (EXP EN) and Table 56 give EN=0 the meaning "no channel
/// is written" for the NULL pixel shader export; the game's own compiled pixel programs emit `exp mrt0 off,off,off,off done` and the
/// console runs them; LLVM's AMDGPU gfx10 disassembler test (`gfx10_exp.txt`) accepts the form. So the export writes no channel of its
/// target: no output is declared or stored for the location, DONE still ends the export sequence and VM keeps its meaning (a lane the
/// valid mask names inactive is killed). Vulkan leaves a colour attachment's value undefined where the fragment program writes nothing
/// to its location, so the draw gives such a location no attachment write (`ColorSelect::mask` follows `Output::mrt_mask`, which only
/// an export with a channel sets). EN=0 to POS0-4, PRIM and PARAM stays the refusal `export_enable_empty_non_null`. Strict translation
/// only; the unstrict (live) form is unchanged. Cost: none per draw; one compare per export at translation time.
pub const EXPORT_ENABLE_EMPTY_COLOR_NO_WRITE: &str = "export_enable_empty_color_no_write";

/// An export `export_enable_empty_color_no_write` applies to: no enabled channel, to MRT0-7 or MRTZ.
pub fn export_writes_nothing(ins: &Inst) -> bool {
    ins.enc == Enc::Exp && ins.exp_target() <= 8 && ins.exp_en() == 0
}

/// Whether the program has an export `export_enable_empty_color_no_write` applies to (`export_writes_nothing`): the draw counts
/// `export_enable_empty_color_no_write` for it. Cost: one pass over the program's instructions, made once with the program.
pub fn exports_no_write(insts: &[Inst]) -> bool {
    insts.iter().any(export_writes_nothing)
}

/// `x` as the blender reads it for an attachment of the fold's clamp (`AlphaFold::clamp`): unchanged for a floating-point attachment, else a NaN is 0
/// (its conversion to a normalized value: `x == x` is false for it) and the value is clamped to [0, 1] (UNORM, sRGB) or [-1, 1] (SNORM). Vulkan,
/// Framebuffer, Blending: "the components of the source and destination values and blend factors are each clamped to [0,1] or [-1,1] respectively".
fn fold_clamp<H: EmissionHook>(tr: &mut T<'_, H>, clamp: u8, x: Word) -> R<Word> {
    if clamp == 0 {
        return Ok(x);
    }
    let f = tr.t.f32;
    let bt = tr.t.bool_;
    let (zero, one) = (tr.f(0.0), tr.f(1.0));
    let ordered = e(tr.b.f_ord_equal(bt, None, x, x))?;
    let x = e(tr.b.select(f, None, ordered, x, zero))?;
    let lo = if clamp == 2 { tr.f(-1.0) } else { zero };
    let below = tr.glsl2(f, GLOp::FMin, x, one)?;
    tr.glsl2(f, GLOp::FMax, below, lo)
}

/// The colour output of a slot under `Spec::alpha_fold` (`super::AlphaFold`): `cs` (R, G, B, A, floats) becomes the output the draw blends with the alpha
/// equation (ONE, ZERO, ADD). With A the exported alpha (clamped, a NaN 0, `fold_clamp`), A1 the alpha of the program's second export `sec` (R, G, B, A of
/// export 1, clamped the same way), fs and fd the folded factors (`constant + slope * A + second * A1`): ADD A * fs + fd, SUBTRACT A * fs - fd,
/// REVERSE_SUBTRACT fd - A * fs, MIN min(A, 1), MAX max(A, 1) (Vulkan, Framebuffer, Blending, the blend operations with the destination alpha 1), PASS A.
/// R, G and B (clamped) are multiplied by the colour factor the fold takes over: `rgb_saturate` min(A, 0), the SRC_ALPHA_SATURATE factor min(A, 1 - A_d)
/// with A_d = 1, or `rgb_mul` (A, 1 - A, the clamped second export's colour or alpha, or one minus it). The result is the carry, the colour and alpha before
/// the fold, when `carry` (the second source of slot 0). Cost: at most a few dozen scalar operations per fold export, none for a stage with no fold.
fn fold_alpha<H: EmissionHook>(tr: &mut T<'_, H>, fold: super::AlphaFold, slot: u32, cs: &mut [Word], sec: Option<[Word; 4]>) -> R<Option<[Word; 4]>> {
    use super::{FoldOp, FoldRgb};
    let f = tr.t.f32;
    let bt = tr.t.bool_;
    let (zero, one) = (tr.f(0.0), tr.f(1.0));
    if fold.encodes(slot) {
        // The sRGB transfer function (Vulkan, Textures, sRGB transfer functions) of R, G and B clamped to [0, 1] (a NaN is 0): 12.92 c up to
        // 0.0031308, else 1.055 c^(1/2.4) - 0.055. The alpha is not encoded.
        let (k_low, k_a, k_b, k_pow, knee) = (tr.f(12.92), tr.f(1.055), tr.f(0.055), tr.f(1.0 / 2.4), tr.f(0.0031308));
        for c in cs.iter_mut().take(3) {
            let ordered = e(tr.b.f_ord_equal(bt, None, *c, *c))?;
            let x = e(tr.b.select(f, None, ordered, *c, zero))?;
            let below = tr.glsl2(f, GLOp::FMin, x, one)?;
            let x = tr.glsl2(f, GLOp::FMax, below, zero)?;
            let low = e(tr.b.f_mul(f, None, x, k_low))?;
            let powered = tr.glsl2(f, GLOp::Pow, x, k_pow)?;
            let scaled = e(tr.b.f_mul(f, None, powered, k_a))?;
            let high = e(tr.b.f_sub(f, None, scaled, k_b))?;
            let is_low = e(tr.b.f_ord_less_than_equal(bt, None, x, knee))?;
            *c = e(tr.b.select(f, None, is_low, low, high))?;
        }
    }
    if !fold.folds(slot) {
        return Ok(None);
    }
    let a = fold_clamp(tr, fold.clamp, cs[3])?;
    let a1 = match sec {
        Some(s) => Some(fold_clamp(tr, fold.clamp, s[3])?),
        None => None,
    };
    // The exported colour as the blender reads it, needed by the colour factor the fold takes over and by the carry.
    let wants_colour = fold.carry || fold.rgb_saturate || fold.rgb_mul != FoldRgb::None;
    let mut pre = [cs[0], cs[1], cs[2]];
    if wants_colour {
        for c in pre.iter_mut() {
            *c = fold_clamp(tr, fold.clamp, *c)?;
        }
    }
    let carried = fold.carry.then(|| [pre[0], pre[1], pre[2], a]);
    // The factor of R, G and B the fold applies (the blend's source colour factor the draw now has as ONE).
    let mul: Option<[Word; 3]> = if fold.rgb_saturate {
        let m = tr.glsl2(f, GLOp::FMin, a, zero)?;
        Some([m, m, m])
    } else {
        let one_minus = |tr: &mut T<'_, H>, x: Word| e(tr.b.f_sub(tr.t.f32, None, one, x));
        match (fold.rgb_mul, sec) {
            (FoldRgb::None, _) => None,
            (FoldRgb::SrcAlpha, _) => Some([a; 3]),
            (FoldRgb::OneMinusSrcAlpha, _) => {
                let m = one_minus(tr, a)?;
                Some([m; 3])
            }
            (kind, Some(s)) => {
                let clamped = [fold_clamp(tr, fold.clamp, s[0])?, fold_clamp(tr, fold.clamp, s[1])?, fold_clamp(tr, fold.clamp, s[2])?];
                let a1 = a1.unwrap_or(zero);
                match kind {
                    FoldRgb::Src1Color => Some(clamped),
                    FoldRgb::OneMinusSrc1Color => Some([one_minus(tr, clamped[0])?, one_minus(tr, clamped[1])?, one_minus(tr, clamped[2])?]),
                    FoldRgb::Src1Alpha => Some([a1; 3]),
                    _ => {
                        let m = one_minus(tr, a1)?;
                        Some([m; 3])
                    }
                }
            }
            (_, None) => return Err("an alpha fold that reads the second export without it".into()),
        }
    };
    if let Some(mul) = mul {
        for k in 0..3 {
            cs[k] = e(tr.b.f_mul(f, None, pre[k], mul[k]))?;
        }
    }
    let factor = |tr: &mut T<'_, H>, k: super::FoldFactor| -> R<Word> {
        let mut v = tr.f(f32::from_bits(k.constant));
        if k.slope << 1 != 0 {
            let s = tr.f(f32::from_bits(k.slope));
            let m = e(tr.b.f_mul(f, None, s, a))?;
            v = e(tr.b.f_add(f, None, v, m))?;
        }
        if k.second << 1 != 0 {
            let s = tr.f(f32::from_bits(k.second));
            let m = e(tr.b.f_mul(f, None, s, a1.ok_or("an alpha fold that reads the second export without it")?))?;
            v = e(tr.b.f_add(f, None, v, m))?;
        }
        Ok(v)
    };
    cs[3] = match fold.op {
        FoldOp::Pass => cs[3],
        FoldOp::Min => tr.glsl2(f, GLOp::FMin, a, one)?,
        FoldOp::Max => tr.glsl2(f, GLOp::FMax, a, one)?,
        op => {
            let (fs, fd) = (factor(tr, fold.src)?, factor(tr, fold.dst)?);
            let t = e(tr.b.f_mul(f, None, a, fs))?;
            match op {
                FoldOp::Add => e(tr.b.f_add(f, None, t, fd))?,
                FoldOp::Subtract => e(tr.b.f_sub(f, None, t, fd))?,
                _ => e(tr.b.f_sub(f, None, fd, t))?,
            }
        }
    };
    Ok(carried)
}

/// A private four-float variable of the fold form (`T::fold_second`, `T::fold_inputs`).
fn fold_private<H: EmissionHook>(tr: &mut T<'_, H>) -> Word {
    let pt = tr.b.type_pointer(None, StorageClass::Private, tr.t.v4f);
    tr.global_var(pt, StorageClass::Private)
}

/// The four floats of a private four-float variable of the fold form.
fn fold_load<H: EmissionHook>(tr: &mut T<'_, H>, var: Word) -> R<[Word; 4]> {
    let v = e(tr.b.load(tr.t.v4f, None, var, None, []))?;
    let f = tr.t.f32;
    Ok([e(tr.b.composite_extract(f, None, v, [0]))?, e(tr.b.composite_extract(f, None, v, [1]))?, e(tr.b.composite_extract(f, None, v, [2]))?, e(tr.b.composite_extract(f, None, v, [3]))?])
}

pub fn export<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst) -> R<()> {
    if tr.strict_pops {
        super::emit::export_fields(ins, &mut tr.emission).map_err(|why| format!("{why} at {:#x}", ins.pc))?;
    }
    let no_write = tr.strict_pops && export_writes_nothing(ins);
    // The DONE flag ("the final pixel shader or vertex-position export of the program ... set to zero for parameters", RDNA 2 ISA
    // guide, Table 56) marks the last export for the hardware's output unit; it carries no data, so it changes nothing in the
    // translation (`exp_done` is read by no rule: both values give the same module). Cost: none.
    let tgt = ins.exp_target();
    let en = ins.exp_en();
    let f = tr.t.f32;
    let mut vals = Vec::new();
    for k in 0..4 {
        if no_write {
            break; // no channel is enabled: no source register is read
        }
        let v = tr.vreg(ins.exp_src(k) as u32)?;
        vals.push(v);
    }
    let act = tr.active()?;
    // Kill inactive fragments at the valid-mask export.
    if tr.spec.stage == Stage::Fragment && ins.exp_vm() {
        let nact = e(tr.b.logical_not(tr.t.bool_, None, act))?;
        let merge = tr.b.id();
        let kill = tr.b.id();
        ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
        ok(tr.b.branch_conditional(nact, kill, merge, []))?;
        e(tr.b.begin_block(Some(kill)))?;
        super::pops_end(tr)?;
        ok(tr.b.kill())?;
        e(tr.b.begin_block(Some(merge)))?;
    }
    if no_write {
        // `EXPORT_ENABLE_EMPTY_COLOR_NO_WRITE`: DONE and VM were handled above; nothing is written and no output is declared.
        return Ok(());
    }
    match decisions::export_target(&mut tr.emission, Some(ins.pc), tgt) {
        ExportTarget::Color => {
            let mrt = tr.spec.mrt[tgt as usize];
            // SPI_SHADER_COL_FORMAT is a 4-bit field whose enum (Mesa `gfx103.json`, SPI_SHADER_EX_FORMAT) names 0 to 9; 10 to 15 name
            // nothing, so an export to a slot with one is the named refusal `export_format_undefined` (it used to be taken as FP16).
            if !decisions::mrt_format(&mut tr.emission, Some(ins.pc), mrt.export_format) {
                tr.warn(format!("{:#x}: export to mrt{tgt} with SPI_SHADER_COL_FORMAT {} ignored: export_format_undefined (the enum names 0 to 9)", ins.pc, mrt.export_format));
                return Ok(());
            }
            let comps: Vec<Word> = if ins.exp_compr() {
                let mut c = Vec::new();
                for &w in vals.iter().take(2) {
                    let op = match mrt.export_format {
                        5 => Some(GLOp::UnpackUnorm2x16),
                        6 => Some(GLOp::UnpackSnorm2x16),
                        7 | 8 => None,
                        _ => Some(GLOp::UnpackHalf2x16),
                    };
                    if let Some(op) = op {
                        let v = tr.glsl1(tr.t.v2f, op, w)?;
                        c.push(e(tr.b.composite_extract(f, None, v, [0]))?);
                        c.push(e(tr.b.composite_extract(f, None, v, [1]))?);
                    } else {
                        let u = tr.t.u32;
                        let z = tr.u(0);
                        let k16 = tr.u(16);
                        let (lo, hi) = if mrt.export_format == 8 {
                            (e(tr.b.bit_field_s_extract(u, None, w, z, k16))?, e(tr.b.bit_field_s_extract(u, None, w, k16, k16))?)
                        } else {
                            (e(tr.b.bit_field_u_extract(u, None, w, z, k16))?, e(tr.b.bit_field_u_extract(u, None, w, k16, k16))?)
                        };
                        c.push(tr.to_f(lo)?);
                        c.push(tr.to_f(hi)?);
                    }
                }
                c
            } else {
                let mut c = Vec::new();
                for v in vals.iter().take(4) {
                    c.push(tr.to_f(*v)?);
                }
                c
            };
            // A second form for a target that stores its components in another order than its format's own (`MrtSpec::swz`, from the
            // CB's COMP_SWAP, `mrt_swz`): channel j of the output takes the exported component the order names, so the plain format
            // of the same bits holds the bytes the console's CB would store. One extra composite per export, in that form only.
            let comps: Vec<Word> = if mrt.swz >> super::cbpack::CODE_SHIFT != 0 && mrt.class != super::MRT_SRC1 {
                // A target whose bytes no Vulkan format has (`cbpack`): the element's words, converted and packed as the CB does, written as
                // the unsigned output of the plain unsigned format of the element's size (`mrt_slot_classes`). The words ride as float
                // words here and are read back as unsigned by the output below. Per fragment: about ten instructions for each field.
                let plan = super::cbpack::plan_of(mrt.swz).ok_or_else(|| format!("{:#x}: export to mrt{tgt} names a colour pack no rule defines ({:#x})", ins.pc, mrt.swz >> super::cbpack::CODE_SHIFT))?;
                let zero = tr.f(0.0);
                let mut four = [zero; 4];
                for (slot, c) in four.iter_mut().zip(comps.iter()) {
                    *slot = *c;
                }
                let words = super::cbpack::pack(&mut super::cbpack::Emit(&mut *tr), &plan, four)?;
                let mut out = Vec::with_capacity(4);
                for w in words {
                    out.push(tr.to_f(w)?);
                }
                out
            } else if mrt.swz & 0xFFFF != 0 {
                (0..4).map(|j| comps.get(super::mrt_swz_source(mrt.swz & 0xFFFF, j)).copied().unwrap_or_else(|| tr.f(0.0))).collect()
            } else {
                comps
            };
            // A multi-class slot (`mrt_multi`: an untyped export format whose class the program's code does not fix to one) writes its
            // colour once per output class it may be bound to (`mrt_slot_classes`: float, sint, uint) at consecutive Locations; the
            // draw's attachment-location remap picks the one of the bound target's class and the writes to the others are
            // discarded (Vulkan, interfaces.adoc, Fragment Output Interface: "must be discarded").
            // The dual-source form (`mrt_dual`) declares outputs for slots 0 and 1 only: a later slot's export has no output (the draw
            // names a bound, written target of one as a refusal before it asks for the form).
            let dual = super::mrt_dual(&tr.spec.mrt);
            // A fold form (`Spec::alpha_fold`) that consumes the second export itself or makes the second source (`MRT_SRC1_FOLDED`) is a dual-source
            // layout whose slot 1 has no output of its own.
            let folded = tr.spec.mrt[1].class == super::MRT_SRC1_FOLDED;
            let classes: &[u8] = if dual && (tgt >= 2 || (folded && tgt >= 1)) { &[] } else { super::mrt_slot_classes(&mrt) };
            let fold_set = tr.spec.alpha_fold;
            let second_used = fold_set.is_some_and(|set| set.second_used());
            // The second export of a fold form that reads it (`AlphaFold::second_used`): its colour is kept for the folds, and a fold of slot 0 that
            // was already exported (slot 0 before slot 1) is made again with it (`fold_alpha`); one exported later reads it at its own export.
            if second_used && tgt == 1 {
                let mut c4: Vec<Word> = comps.clone();
                while c4.len() < 4 {
                    c4.push(tr.f(0.0));
                }
                let sec = [c4[0], c4[1], c4[2], c4[3]];
                let var = match tr.fold_second {
                    Some(v) => v,
                    None => {
                        let v = fold_private(tr);
                        tr.fold_second = Some(v);
                        v
                    }
                };
                let both = e(tr.b.composite_construct(tr.t.v4f, None, sec))?;
                tr.guarded(act, &mut |tr| ok(tr.b.store(var, both, None, [])))?;
                let (input, out0) = (tr.fold_inputs.get(&0).copied(), tr.out_mrt.get(&0).map(|x| x.1));
                if let (Some(member), Some(input), Some(out0)) = (fold_set.and_then(|set| set.get(0)), input, out0) {
                    if member.second_used() {
                        let mut raw = fold_load(tr, input)?;
                        fold_alpha(tr, member, 0, &mut raw, Some(sec))?;
                        let v = e(tr.b.composite_construct(tr.t.v4f, None, raw))?;
                        tr.guarded(act, &mut |tr| ok(tr.b.store(out0, v, None, [])))?;
                    }
                }
            }
            let multi = super::mrt_multi(&mrt);
            let base = if classes.is_empty() { 0 } else { tr.mrt_at[tgt as usize] };
            tr.mrt_mask |= 1 << tgt;
            for (k, &class) in classes.iter().enumerate() {
                let found = if multi { tr.out_mrt_split.get(&tgt).map(|a| a[class as usize]) } else { tr.out_mrt.get(&tgt).copied() };
                let found = found.filter(|&(_, var)| !(multi && var == 0));
                let (ty, var) = match found {
                    Some(x) => x,
                    None => {
                        let ty = match class {
                            1 => tr.t.v4i,
                            2 => tr.t.v4u,
                            _ => tr.t.v4f,
                        };
                        let v = tr.output(ty, None, Some(base + k as u32));
                        if dual && tgt == 1 {
                            tr.b.decorate(v, spirv::Decoration::Index, [Operand::LiteralBit32(1)]);
                        }
                        if multi {
                            let mut three = tr.out_mrt_split.get(&tgt).copied().unwrap_or([(ty, 0); 3]);
                            three[class as usize] = (ty, v);
                            tr.out_mrt_split.insert(tgt, three);
                        } else {
                            tr.out_mrt.insert(tgt, (ty, v));
                        }
                        (ty, v)
                    }
                };
                let mut cs = Vec::new();
                for &c in &comps {
                    cs.push(if ty == tr.t.v4f {
                        c
                    } else {
                        let u = tr.to_u(c)?;
                        if ty == tr.t.v4i { tr.to_i(u)? } else { u }
                    });
                }
                while cs.len() < 4 {
                    cs.push(if ty == tr.t.v4f { tr.f(0.0) } else if ty == tr.t.v4i { tr.i(0) } else { tr.u(0) });
                }
                // The `mrtz_alpha_color0` form (a single float class at Location 0, no dual source, no probe): the colour export writes the three colour
                // channels and the Z export writes the alpha (`mrtz`).
                if tr.spec.mrtz_alpha_color0 && tgt == 0 && !multi && !dual && ty == tr.t.v4f && tr.probe_var.is_none() {
                    let fp = tr.b.type_pointer(None, StorageClass::Output, f);
                    for (c, &val) in cs.iter().take(3).enumerate() {
                        let k = tr.u(c as u32);
                        tr.guarded(act, &mut |tr| {
                            let elem = e(tr.b.access_chain(fp, None, var, [k]))?;
                            ok(tr.b.store(elem, val, None, []))
                        })?;
                    }
                    continue;
                }
                // The alpha fold form (`Spec::alpha_fold`): the slot's float output carries the alpha the console's blender gives.
                let mut carried = None;
                if ty == tr.t.v4f && let Some(fold) = fold_set.and_then(|set| set.get(tgt)) {
                    let sec = if fold.second_used() {
                        // The program's second export, if it was exported before this one (else its export makes the fold again, above).
                        let raw = [cs[0], cs[1], cs[2], cs[3]];
                        let var = match tr.fold_inputs.get(&tgt) {
                            Some(&v) => v,
                            None => {
                                let v = fold_private(tr);
                                tr.fold_inputs.insert(tgt, v);
                                v
                            }
                        };
                        let kept = e(tr.b.composite_construct(tr.t.v4f, None, raw))?;
                        tr.guarded(act, &mut |tr| ok(tr.b.store(var, kept, None, [])))?;
                        match tr.fold_second {
                            Some(v) => Some(fold_load(tr, v)?),
                            None => Some([tr.f(0.0); 4]),
                        }
                    } else {
                        None
                    };
                    carried = fold_alpha(tr, fold, tgt, &mut cs, sec)?;
                }
                let mut v = e(tr.b.composite_construct(ty, None, cs))?;
                if let Some(pv) = tr.probe_var {
                    let pu = e(tr.b.load(tr.t.u32, None, pv, None, []))?;
                    v = if ty == tr.t.v4f {
                        let pf = tr.to_f(pu)?;
                        let one = tr.f(1.0);
                        e(tr.b.composite_construct(ty, None, [pf, pf, pf, one]))?
                    } else {
                        // Integer targets: the raw bits in every channel.
                        let pc = if ty == tr.t.v4i { tr.to_i(pu)? } else { pu };
                        e(tr.b.composite_construct(ty, None, [pc, pc, pc, pc]))?
                    };
                }
                tr.guarded(act, &mut |tr| ok(tr.b.store(var, v, None, [])))?;
                if let Some(carry) = carried.filter(|_| dual && tgt == 0) {
                    // The second source of slot 0 (Location 0, Index 1; the dual form's slot 1 output): the exported colour and alpha before the fold,
                    // which the draw's SRC1 colour factors read in place of the folded export of the first output.
                    // `out_mrt` at slot 1 holds its variable (no other export of the form has an output there).
                    let second = match tr.out_mrt.get(&1).copied() {
                        Some((_, var)) => var,
                        None => {
                            let var = tr.output(tr.t.v4f, None, Some(base));
                            tr.b.decorate(var, spirv::Decoration::Index, [Operand::LiteralBit32(1)]);
                            tr.out_mrt.insert(1, (tr.t.v4f, var));
                            var
                        }
                    };
                    let both = e(tr.b.composite_construct(tr.t.v4f, None, carry))?;
                    tr.guarded(act, &mut |tr| ok(tr.b.store(second, both, None, [])))?;
                }
            }
        }
        ExportTarget::Depth => mrtz(tr, ins, &vals, act)?,
        // null; NGG primitive export (the mesh form takes the primitive's indices and its null flag)
        ExportTarget::NoData => {
            if tgt == 20 && matches!(tr.spec.stage, Stage::MeshGs(_)) {
                super::meshgs::primitive_export(tr, vals[0])?;
            }
        }
        ExportTarget::Position => {
            let var = match tr.out_pos {
                Some(v) => v,
                None => {
                    let v = tr.output(tr.t.v4f, Some(BuiltIn::Position), None);
                    // Passes that test depth EQUAL against a prepass need
                    // bit-identical positions from separately built pipelines
                    // (the mesh form's block member carries the decoration).
                    if !matches!(tr.spec.stage, Stage::MeshGs(_)) {
                        tr.b.decorate(v, spirv::Decoration::Invariant, []);
                    }
                    tr.out_pos = Some(v);
                    v
                }
            };
            let mut cs = Vec::new();
            for v in vals.iter() {
                cs.push(tr.to_f(*v)?);
            }
            // A position with a NaN or infinite component: the console's
            // clipper discards the primitive (the D3D rule), which the
            // title's instancing relies on: a draw covers a fixed number of
            // instance slots, the unused ones zero records whose vertices
            // come out NaN (a zero-length normal normalized). Vulkan leaves
            // such primitives undefined, and the RTX driver drew them as
            // plant-shaped streaks across the view (the tutorial's opening
            // tunnel). Such a vertex goes to one point outside the clip
            // volume (z < 0) instead: a primitive with all three there is
            // dropped.
            // The test reads the bits (`alu::nonfinite_bits`): `OpIsNan` / `OpIsInf` may be
            // folded to false by a driver free to assume no NaNs, as the RTX 50 series did
            // before the modules declared NaN preservation there (0.1.4).
            let bt = tr.t.bool_;
            let mut bad = tr.bool_c(false);
            for &c in &cs {
                let ni = super::alu::nonfinite_bits(tr, c)?;
                bad = e(tr.b.logical_or(bt, None, bad, ni))?;
            }
            // Diagnosis (`Spec::outlier`): finite positions counted in the program's census
            // slots: beyond the threshold (|x|, |y| or |w|) under the code hash, and with |w|
            // under 1e-4 (points at or near infinity, all-zero ones too) under the hash with its
            // lowest bit flipped.
            if let (Some((tbits, tag)), Some(buf)) = (tr.spec.outlier, tr.dump_buf) {
                let f = tr.t.f32;
                let u = tr.t.u32;
                let ax = tr.glsl1(f, GLOp::FAbs, cs[0])?;
                let ay = tr.glsl1(f, GLOp::FAbs, cs[1])?;
                let aw = tr.glsl1(f, GLOp::FAbs, cs[3])?;
                let m1 = tr.glsl2(f, GLOp::FMax, ax, ay)?;
                let m = tr.glsl2(f, GLOp::FMax, m1, aw)?;
                let t = tr.f(f32::from_bits(tbits));
                let over = e(tr.b.f_ord_greater_than(bt, None, m, t))?;
                let tiny = tr.f(1.0e-4);
                let wz = e(tr.b.f_ord_less_than(bt, None, aw, tiny))?;
                let fin = e(tr.b.logical_not(bt, None, bad))?;
                let live = e(tr.b.logical_and(bt, None, fin, act))?;
                let mu = tr.to_u(m)?;
                let mut raw = Vec::with_capacity(6);
                for &c in &cs {
                    raw.push(tr.to_u(c)?);
                }
                // (The first two user-data SGPRs: which draw, e.g. its vertex buffer's address.)
                let ub = tr.spec.user_base as u32;
                raw.push(tr.sreg(ub)?);
                raw.push(tr.sreg(ub + 1)?);
                for (class_tag, c) in [(tag, over), (tag ^ 1, wz)] {
                    let cond = e(tr.b.logical_and(bt, None, c, live))?;
                    let base = super::outlier_slot(class_tag) * super::OUTLIER_STRIDE;
                    tr.guarded(cond, &mut |tr| {
                        let z = tr.u(0);
                        let at = |tr: &mut T<'_, H>, k: u32| -> R<Word> {
                            let i = tr.u(base + k);
                            e(tr.b.access_chain(tr.t.sb_u32, None, buf, [z, i]))
                        };
                        let p0 = at(tr, 0)?;
                        let lo = tr.u(class_tag as u32);
                        ok(tr.b.store(p0, lo, None, []))?;
                        let p1 = at(tr, 1)?;
                        let hi = tr.u((class_tag >> 32) as u32);
                        ok(tr.b.store(p1, hi, None, []))?;
                        let scope = tr.u(spirv::Scope::Device as u32);
                        let sem = tr.u(0);
                        let one = tr.u(1);
                        let p2 = at(tr, 2)?;
                        e(tr.b.atomic_i_add(u, None, p2, scope, sem, one))?;
                        let p3 = at(tr, 3)?;
                        e(tr.b.atomic_u_max(u, None, p3, scope, sem, mu))?;
                        for (k, &v) in raw.iter().enumerate() {
                            let p = at(tr, 4 + k as u32)?;
                            ok(tr.b.store(p, v, None, []))?;
                        }
                        Ok(())
                    })?;
                }
            }
            for (k, c) in cs.iter_mut().enumerate() {
                let o = tr.f([0.0, 0.0, -1.0, 1.0][k]);
                *c = e(tr.b.select(tr.t.f32, None, bad, o, *c))?;
            }
            // The vertex form's position transform (`PaForm::xform`): the clip distances stay the console's, from `cs` as exported; the
            // position stored is the Vulkan viewport's clip position of the same point, a result that is not a number is the one point
            // outside the clip volume the rule above names.
            let mut pos = cs.clone();
            if tr.spec.pa_form.xform {
                let moved = window_form(tr, &cs)?;
                let mut bad2 = tr.bool_c(false);
                for &c in &moved {
                    let ni = super::alu::nonfinite_bits(tr, c)?;
                    bad2 = e(tr.b.logical_or(bt, None, bad2, ni))?;
                }
                for (k, c) in moved.into_iter().enumerate() {
                    let o = tr.f([0.0, 0.0, -1.0, 1.0][k]);
                    pos[k] = e(tr.b.select(tr.t.f32, None, bad2, o, c))?;
                }
            }
            let p = e(tr.b.composite_construct(tr.t.v4f, None, pos))?;
            ok(tr.b.store(var, p, None, []))?;
            if tr.spec.clip_planes {
                if tr.spec.pa_form.vertex_part() {
                    form_distances(tr, &cs)?;
                } else {
                    clip_distances(tr, cs[2], cs[3])?;
                }
                point_size(tr)?;
            }
        }
        // The guide's target list has "12-16 Position 0..4" (Table 56) and says what only POS0 carries (x, y, z, w). What POS1 to POS3
        // carry is the vertex stage's export ABI, laid out by PA_CL_VS_OUT_CNTL (`posexport`: the misc vector, then the clip and cull
        // distances): with the layout (`Spec::vs_out`) each lands in its Vulkan built-in. Without one, and for POS4 (no vector of
        // PA_CL_VS_OUT_CNTL lands there), the export is a named refusal: `export_pos_channels_undefined`.
        ExportTarget::AdditionalPosition if decisions::position(&mut tr.emission, Some(ins.pc), tgt, tr.spec.vs_out.is_some()) => {
            let w = tr.spec.vs_out.unwrap_or_default();
            super::posexport::export(tr, ins, w, &vals)?;
        }
        ExportTarget::AdditionalPosition => tr.warn(format!("export to pos{} ignored: export_pos_channels_undefined (no layout of PA_CL_VS_OUT_CNTL gives the target a vector)", tgt - 12)),
        ExportTarget::Parameter => {
            let p = tgt - 32;
            // A parameter the pair's link made per-primitive (`semantic::PRIMITIVE_PARAM`): the primitive thread's attribute, the mesh form's `PerPrimitiveEXT` output.
            // No other stage has a form for it: the pair is refused by name rather than written as a per-vertex value the pixel stage would read as one.
            let primitive = super::semantic::out_primitive_location(&tr.spec.out_semantics, p);
            if primitive.is_some() && !matches!(tr.spec.stage, Stage::MeshGs(_)) {
                return Err(format!("{}: parameter {p} is exported per primitive in a stage that is not the mesh form at {:#x}", super::semantic::PRIMITIVE_PARAM_STAGE, ins.pc));
            }
            // The interface by semantic: a parameter is written at its semantic's Location, and one no semantic names is not.
            let location = if primitive.is_some() {
                primitive
            } else if tr.spec.out_semantics.is_empty() {
                Some(p)
            } else {
                super::semantic::out_location(&tr.spec.out_semantics, p)
            };
            let Some(location) = location else {
                tr.params = tr.params.max(p + 1);
                return Ok(());
            };
            let var = match tr.out_params.get(&p) {
                Some(&v) => v,
                None => {
                    let v = if primitive.is_some() { tr.output_primitive(tr.t.v4f, location) } else { tr.output(tr.t.v4f, None, Some(location)) };
                    tr.out_params.insert(p, v);
                    v
                }
            };
            tr.params = tr.params.max(p + 1);
            // COMPR 1 (RDNA 2 ISA 11.1, Table 56 and Table 106): "Compressed data. When set, indicates that the data being exported is 16-bits
            // per component rather than the usual 32-bit"; EN is a half-dword enable (valid 0x0, 3, C, F): "[0] enables VSRC0 : R,G from one
            // VGPR", "[2] enables VSRC1 : B,A from one VGPR"; the data is "written to consecutive components (rgba or xyzw)". Four 16-bit
            // components are two packed dwords: the dword of VSRC0 (x in its low half, y in its high half) and the dword of VSRC1 (z, w). The
            // parameter holds them as the dwords they are, bit for bit, in the first two channels (`compressed_param_en`): a pixel stage's 16-bit
            // interpolation then reads the halves of those dwords as it reads any 16-bit input (`psfp16`: low half ATTR0, high half ATTR1;
            // Mesa `ac_nir_export_parameters` packs 16-bit varyings the same way, one low and one high half per 32-bit channel, and exports them
            // with COMPR clear), while the old reading took the four VGPRs of the instruction as four 32-bit channels (VSRC1 into the second
            // channel for EN 3 and VSRC2 and VSRC3, which a compressed export does not carry, for EN 0xC). Best evidence, named
            // `param_compr_dwords` (G391: no text says where the SPI places the halves; the ISA's two-dword form and the 16-bit input forms agree).
            // A non-compressed export is read as it was.
            let en = if ins.exp_compr() { compressed_param_en(en) } else { en };
            let mut cs = Vec::new();
            for (k, v) in vals.iter().enumerate() {
                // Disabled channels export 0.
                cs.push(if en >> k & 1 != 0 { tr.to_f(*v)? } else { tr.f(0.0) });
            }
            let pv = e(tr.b.composite_construct(tr.t.v4f, None, cs))?;
            ok(tr.b.store(var, pv, None, []))?;
        }
        // Targets the guide's list (Table 56: 0..7, 8, 9, 12..16, 20, 32..63) does not name: 10, 11, 17..19, 21..31.
        ExportTarget::Undefined => tr.warn(format!("export target {tgt} ignored: export_target_undefined (not in the guide's target list)")),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// LDS / GDS

/// GDS instructions on the shared GDS storage buffer. Address: M0[15:0]
/// (allocation base) + instruction offset (+ VGPR address except for
/// append/consume/ordered count). Lanes are waves of one, so ds_append /
/// ds_consume add / subtract 1 per active lane and return the pre-op value.
fn gds<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, name: &str) -> R<()> {
    let u = tr.t.u32;
    let Some(gds) = decisions::gds_binding(&mut tr.emission, Some(ins.pc), tr.gds) else { return Err(format!("{:#x}: GDS binding missing", ins.pc)) };
    let append = matches!(name, "ds_append" | "ds_consume" | "ds_ordered_count");
    if !decisions::gds_barrier(&mut tr.emission, Some(ins.pc), name) {
        tr.warn(format!("{:#x}: {name} (global wave sync) ignored", ins.pc));
        return Ok(());
    }
    if !decisions::gds_ordered(&mut tr.emission, Some(ins.pc), name) {
        tr.warn(format!("{:#x}: ds_ordered_count approximated by an unordered atomic add", ins.pc));
    }
    let off16 = ins.ds_offset0() | (ins.ds_offset1() << 8);
    let m0 = tr.sreg(crate::OP_M0 as u32)?;
    let lo16 = tr.u(0xFFFF);
    let base = e(tr.b.bitwise_and(u, None, m0, lo16))?;
    let k = tr.u(off16);
    let mut addr = e(tr.b.i_add(u, None, base, k))?;
    if !append {
        let va = tr.vreg(ins.ds_addr() as u32)?;
        addr = e(tr.b.i_add(u, None, addr, va))?;
    }
    let two = tr.u(2);
    let dw = e(tr.b.shift_right_logical(u, None, addr, two))?;
    let lim = tr.u(super::GDS_BYTES / 4 - 1);
    let dw = e(tr.b.bitwise_and(u, None, dw, lim))?;
    let p = dword_ptr(tr, gds, dw)?;
    let vd = ins.vdst() as u32;
    let d0 = ins.ds_data0() as u32;
    let act = tr.active()?;
    let mut unsupported = false;
    let name = name.to_string();
    tr.guarded(act, &mut |tr| {
        let one = tr.u(1);
        let ret = match name.as_str() {
            "ds_append" => atomic_op(tr, "add", p, spirv::Scope::Device, one, None)?,
            "ds_consume" => atomic_op(tr, "sub", p, spirv::Scope::Device, one, None)?,
            "ds_ordered_count" => {
                let v = tr.vreg(d0)?;
                atomic_op(tr, "add", p, spirv::Scope::Device, v, None)?
            }
            "ds_write_b32" => {
                let v = tr.vreg(d0)?;
                ok(tr.b.store(p, v, None, []))?;
                None
            }
            "ds_read_b32" => Some(e(tr.b.load(u, None, p, None, []))?),
            n => {
                let rtn = n.contains("_rtn_");
                let op = decisions::gds_atomic(&mut tr.emission, Some(ins.pc), checks::gds_opcode(n));
                let v = tr.vreg(d0)?;
                match atomic_op_kind(tr, u, op, p, spirv::Scope::Device, v, None)? {
                    Some(old) => rtn.then_some(old),
                    None => {
                        unsupported = true;
                        None
                    }
                }
            }
        };
        if let Some(r) = ret {
            tr.set_vreg_raw(vd, r)?;
        }
        Ok(())
    })?;
    if unsupported {
        tr.warn(format!("{:#x}: unsupported GDS {}", ins.pc, ins.name().unwrap_or("")));
    }
    Ok(())
}

/// ds_swizzle_b32 (no LDS access): offset bit 15 selects quad permute mode
/// (lane i of each quad reads lane offset[2i+1:2i]); otherwise lanes read
/// lane ((id & and) | or) ^ xor within groups of 32.
fn swizzle<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst) -> R<()> {
    tr.frame_site(ins.pc, "ds_swizzle_b32");
    let u = tr.t.u32;
    let off = ins.ds_offset0() | (ins.ds_offset1() << 8);
    let v = tr.vreg(ins.ds_data0() as u32)?;
    let lane = tr.subgroup_lane()?;
    let src = if off & 0x8000 != 0 {
        let three = tr.u(3);
        let q = e(tr.b.bitwise_and(u, None, lane, three))?;
        let qbase = e(tr.b.i_sub(u, None, lane, q))?;
        let two = tr.u(2);
        let sh = e(tr.b.i_mul(u, None, q, two))?;
        let c = tr.u(off & 0xFF);
        let sel = e(tr.b.shift_right_logical(u, None, c, sh))?;
        let sel = e(tr.b.bitwise_and(u, None, sel, three))?;
        e(tr.b.bitwise_or(u, None, qbase, sel))?
    } else {
        let (and, or, xor) = (off & 0x1F, (off >> 5) & 0x1F, (off >> 10) & 0x1F);
        let m31 = tr.u(31);
        let l = e(tr.b.bitwise_and(u, None, lane, m31))?;
        let hi_mask = tr.u(!31);
        let hi = e(tr.b.bitwise_and(u, None, lane, hi_mask))?;
        let ka = tr.u(and);
        let ko = tr.u(or);
        let kx = tr.u(xor);
        let s = e(tr.b.bitwise_and(u, None, l, ka))?;
        let s = e(tr.b.bitwise_or(u, None, s, ko))?;
        let s = e(tr.b.bitwise_xor(u, None, s, kx))?;
        e(tr.b.bitwise_or(u, None, hi, s))?
    };
    let (r, _) = tr.lane_fetch_active(v, src)?;
    tr.set_vreg(ins.vdst() as u32, r)
}

/// The subgroup lane (0 to 31) `ds_swizzle_b32` with the immediate `off` reads, for lane `l` (RDNA2 ISA 12.13.1, pseudocode
/// "offset = offset1:offset0"; the swizzle works inside groups of 32 lanes, `j |= i & 0x20`, which is one Vulkan subgroup
/// under `Spec::lane_identity`): FFT (offset >= 0xe000): `j = reverse_bits(i & 0x1f) >> count_ones(mask) | (i & mask)`;
/// rotate (0xc000 to 0xdfff): `j = (i & mask) | ((i + rotate) & ~mask)`, offset[9:5] the rotation, negated when offset[10]
/// is set, mask offset[4:0], the result kept inside the lane's 32-lane half (`j |= i & 0x20` and section 10.4.4: a half-wave
/// is its own wave32; the 5-bit lane number wraps, as the guide's mask 0 examples show). The guide's rotate examples with a
/// mask other than 0 (rotate left by 1, mask 1: the example gives lane 0 the value of lane 1, the pseudocode lane 0's own)
/// do not follow its pseudocode; the pseudocode is the guide's formal text and is what this takes (owner G391: the best
/// evidence, named; the census row `swizzle_rotate_pseudocode` counts the programs that use a mask). Quad (offset[15]):
/// lane i of each four reads lane offset[2 (i % 4) + 1 : 2 (i % 4)] of its four; else
/// `j = (((i & 0x1f) & and_mask) | or_mask) ^ xor_mask` (and [4:0], or [9:5], xor [14:10]). Every offset has a lane map.
fn swizzle_source<H: EmissionHook>(tr: &mut T<'_, H>, off: u32, l: Word) -> R<Word> {
    let u = tr.t.u32;
    let k = |tr: &mut T<'_, H>, v: u32| tr.u(v);
    let and = |tr: &mut T<'_, H>, a: Word, v: u32| -> R<Word> {
        let c = tr.u(v);
        e(tr.b.bitwise_and(tr.t.u32, None, a, c))
    };
    if off >= 0xE000 {
        let mask = off & 0x1F;
        // reverse_bits of the 5-bit lane number
        let mut rev = tr.u(0);
        for bit in 0..5u32 {
            let b = and(tr, l, 1 << bit)?;
            let sh = 4 - 2 * bit as i32;
            let b = if sh > 0 {
                let c = k(tr, sh as u32);
                e(tr.b.shift_left_logical(u, None, b, c))?
            } else if sh < 0 {
                let c = k(tr, (-sh) as u32);
                e(tr.b.shift_right_logical(u, None, b, c))?
            } else {
                b
            };
            rev = e(tr.b.bitwise_or(u, None, rev, b))?;
        }
        let c = k(tr, mask.count_ones());
        let rev = e(tr.b.shift_right_logical(u, None, rev, c))?;
        let own = and(tr, l, mask)?;
        return Ok(e(tr.b.bitwise_or(u, None, rev, own))?);
    }
    if off >= 0xC000 {
        let mask = off & 0x1F;
        let r = (off >> 5) & 0x1F;
        // -rotate in the 5-bit lane space (the half's 32 lanes wrap): 32 - r.
        let rot = if off & 0x400 != 0 { (32 - r) & 31 } else { r };
        let c = k(tr, rot);
        let t = e(tr.b.i_add(u, None, l, c))?;
        let t = and(tr, t, 31)?;
        if mask == 0 {
            return Ok(t);
        }
        // j = (i & mask) | ((i + rotate) & ~mask), inside the 5-bit lane number (mask 0x1f keeps the lane itself).
        let own = and(tr, l, mask)?;
        let moved = and(tr, t, !mask & 31)?;
        return Ok(e(tr.b.bitwise_or(u, None, own, moved))?);
    }
    if off & 0x8000 != 0 {
        let three = k(tr, 3);
        let q = e(tr.b.bitwise_and(u, None, l, three))?;
        let base = e(tr.b.i_sub(u, None, l, q))?;
        let two = k(tr, 2);
        let sh = e(tr.b.i_mul(u, None, q, two))?;
        let c = k(tr, off & 0xFF);
        let sel = e(tr.b.shift_right_logical(u, None, c, sh))?;
        let sel = e(tr.b.bitwise_and(u, None, sel, three))?;
        return Ok(e(tr.b.bitwise_or(u, None, base, sel))?);
    }
    let (and_m, or_m, xor_m) = (off & 0x1F, (off >> 5) & 0x1F, (off >> 10) & 0x1F);
    let s = and(tr, l, and_m)?;
    let co = k(tr, or_m);
    let s = e(tr.b.bitwise_or(u, None, s, co))?;
    let cx = k(tr, xor_m);
    Ok(e(tr.b.bitwise_xor(u, None, s, cx))?)
}

/// `ds_swizzle_b32` for `Spec::lane_identity` (every offset mode the guide defines, `swizzle_source`): a read of the
/// source lane's VGPR, 0 where that lane is not in EXEC (guide: "reading from an invalid thread results in 0x0"). One
/// ballot, one shuffle and the lane's EXEC bit through a second shuffle, per instruction and invocation.
fn swizzle_exact<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst) -> R<()> {
    tr.exchange_site(ins, "ds_swizzle_b32");
    let off = ins.ds_offset0() | (ins.ds_offset1() << 8);
    let v = tr.vreg(ins.ds_data0() as u32)?;
    // The swizzle works inside a group of 32 lanes (`j |= i & 0x20`): in a wide subgroup the lane is the lane in its 32-lane window and
    // the source lane is in that window too (`sgframe`); in the 32-lane frame the subgroup is the window.
    let wide = tr.guest_window().is_some();
    let s = tr.subgroup_lane()?;
    let l = if wide {
        let k31 = tr.u(31);
        e(tr.b.bitwise_and(tr.t.u32, None, s, k31))?
    } else {
        s
    };
    let src = swizzle_source(tr, off, l)?;
    let src = if wide { tr.in_window(32, src)? } else { src };
    let (r, _) = tr.lane_fetch_active(v, src)?;
    tr.set_vreg(ins.vdst() as u32, r)
}

/// `ds_bpermute_b32` and `ds_permute_b32` for `Spec::lane_identity` (RDNA2 ISA 10.4.4 and 12.13): index = (VGPR[ADDR] +
/// OFFSET) / 4; "only index bits [6:2] are used", so the lane is that mod 32, and in a wave64 each half is its own wave32
/// (a subgroup here). The guide's pseudocode says `mod 64` over a wave64; its text for 10.4.4 says half-waves and 5 bits.
/// This follows the text for every index below 128 (where both agree) and for the rest (the text defines the wrap, the
/// pseudocode would address an absent lane). The text adds `offset0` only, the pseudocode a single OFFSET: a nonzero
/// offset1 is a warning. Backward (`ds_bpermute_b32`): dst[i] = EXEC[src] ? src_data[src] : 0 for EXEC lanes. Forward
/// (`ds_permute_b32`): every EXEC lane i writes lane idx(i); a lane nobody writes gets 0; with several writers the
/// pseudocode says the highest-numbered source lane wins (the prose says "not predictable but will be the value from one of the writers", which
/// that satisfies): the sources of lane d are those whose index equals d, found by five ballots (one per index bit) and an
/// AND, the winner by a find-highest-bit, the value by one shuffle.
fn permute_exact<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, name: &str) -> R<()> {
    let u = tr.t.u32;
    let bt = tr.t.bool_;
    tr.exchange_site(ins, name);
    if !decisions::ds_offset(&mut tr.emission, Some(ins.pc), ins.ds_offset1()) {
        tr.warn(format!("{:#x}: {name} with offset1 {:#x}: the guide's text adds offset0 only", ins.pc, ins.ds_offset1()));
        return Ok(());
    }
    let a = tr.vreg(ins.ds_addr() as u32)?;
    let k = tr.u(ins.ds_offset0());
    let a = e(tr.b.i_add(u, None, a, k))?;
    let two = tr.u(2);
    let idx = e(tr.b.shift_right_logical(u, None, a, two))?;
    let k31 = tr.u(31);
    let idx = e(tr.b.bitwise_and(u, None, idx, k31))?;
    let v = tr.vreg(ins.ds_data0() as u32)?;
    let vd = ins.vdst() as u32;
    // In a wide subgroup the 32 lanes of the permute are the lane's 32-lane window (`sgframe`): sources are `B | index`, ballots
    // are read at the window's word.
    let wide = tr.guest_window().is_some();
    if name == "ds_bpermute_b32" {
        let idx = if wide { tr.in_window(32, idx)? } else { idx };
        let (r, _) = tr.lane_fetch_active(v, idx)?;
        return tr.set_vreg(vd, r);
    }
    tr.b.capability(Capability::GroupNonUniformBallot);
    let sg = tr.u(spirv::Scope::Subgroup as u32);
    let act = tr.active()?;
    let lane = tr.subgroup_lane()?;
    let mut sources = {
        let b = e(tr.b.group_non_uniform_ballot(tr.t.v4u, None, sg, act))?;
        if wide {
            tr.window_mask(b, 32)?.0
        } else {
            e(tr.b.composite_extract(u, None, b, [0]))?
        }
    };
    for bit in 0..5u32 {
        let kb = tr.u(bit);
        let one = tr.u(1);
        let ib = e(tr.b.shift_right_logical(u, None, idx, kb))?;
        let ib = e(tr.b.bitwise_and(u, None, ib, one))?;
        let z = tr.u(0);
        let set = e(tr.b.i_not_equal(bt, None, ib, z))?;
        let c = e(tr.b.logical_and(bt, None, act, set))?;
        let b = e(tr.b.group_non_uniform_ballot(tr.t.v4u, None, sg, c))?;
        let m = if wide { tr.window_mask(b, 32)?.0 } else { e(tr.b.composite_extract(u, None, b, [0]))? };
        let nm = e(tr.b.not(u, None, m))?;
        let lb = e(tr.b.shift_right_logical(u, None, lane, kb))?;
        let lb = e(tr.b.bitwise_and(u, None, lb, one))?;
        let mine = e(tr.b.i_not_equal(bt, None, lb, z))?;
        let pick = e(tr.b.select(u, None, mine, m, nm))?;
        sources = e(tr.b.bitwise_and(u, None, sources, pick))?;
    }
    let z = tr.u(0);
    let any = e(tr.b.i_not_equal(bt, None, sources, z))?;
    let msb = tr.glsl1(tr.t.i32, spirv::GlslStd450Op::FindUMsb, sources)?;
    let msb = tr.to_u(msb)?;
    let src = e(tr.b.select(u, None, any, msb, z))?;
    let src = if wide { tr.in_window(32, src)? } else { src };
    let (x, _) = tr.lane_fetch(v, src)?;
    let r = e(tr.b.select(u, None, any, x, z))?;
    tr.set_vreg(vd, r)
}

pub fn ds<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst) -> R<()> {
    let name = ins.name().unwrap_or("");
    if ins.ds_gds() {
        return gds(tr, ins, name);
    }
    if name == "ds_swizzle_b32" {
        return if tr.spec.lane_identity { swizzle_exact(tr, ins) } else { swizzle(tr, ins) };
    }
    if tr.spec.lane_identity && (name == "ds_bpermute_b32" || name == "ds_permute_b32") {
        return permute_exact(tr, ins, name);
    }
    let u = tr.t.u32;
    let off16 = ins.ds_offset0() | (ins.ds_offset1() << 8);
    let vd = ins.vdst() as u32;
    let d0 = ins.ds_data0() as u32;
    let d1 = ins.ds_data1() as u32;
    if name == "ds_bpermute_b32" || name == "ds_permute_b32" {
        // Lane-addressed exchange (address / 4 = lane) within 32 lanes.
        let a = tr.vreg(ins.ds_addr() as u32)?;
        let k = tr.u(off16);
        let a = e(tr.b.i_add(u, None, a, k))?;
        let two = tr.u(2);
        let l = e(tr.b.shift_right_logical(u, None, a, two))?;
        let k31 = tr.u(31);
        let l = e(tr.b.bitwise_and(u, None, l, k31))?;
        let v = tr.vreg(d0)?;
        if !decisions::ds_forward(&mut tr.emission, Some(ins.pc), name) {
            tr.warn(format!("{:#x}: ds_permute_b32 approximated as a backward permute", ins.pc));
        }
        tr.frame_site(ins.pc, name);
        let l = if tr.guest_window().is_some() { tr.in_window(32, l)? } else { l };
        let (r, _) = tr.lane_fetch_active(v, l)?;
        return tr.set_vreg(vd, r);
    }
    if name.ends_with("_addtid_b32") && tr.lds.is_none() {
        // A stage without LDS (vertex, pixel): the lane-addressed forms are
        // the compiler's register spills (address M0 + offset + lane * 4,
        // each lane its own dword), held in a private array per invocation.
        // Dropped before, the spilled values read back as stale registers:
        // pixel shaders that spill (many) computed garbage after the spill
        // (1-2's crystal creatures wrote negative colors and bloomed into
        // vertical streaks).
        let arr = tr.spill_var();
        let m0 = tr.sreg(crate::OP_M0 as u32)?;
        let k = tr.u(off16);
        let a = e(tr.b.i_add(u, None, m0, k))?;
        let k7 = tr.u(7);
        let slot = e(tr.b.shift_right_logical(u, None, a, k7))?;
        let km = tr.u(super::SPILL_SLOTS - 1);
        let slot = e(tr.b.bitwise_and(u, None, slot, km))?;
        let pp = tr.b.type_pointer(None, StorageClass::Private, u);
        let p = e(tr.b.access_chain(pp, None, arr, [slot]))?;
        if name.starts_with("ds_read") {
            let v = e(tr.b.load(u, None, p, None, []))?;
            return tr.set_vreg(vd, v);
        }
        let act = tr.active()?;
        let v = tr.vreg(d0)?;
        return tr.guarded(act, &mut |tr| ok(tr.b.store(p, v, None, [])));
    }
    let Some(lds) = decisions::ds_lds(&mut tr.emission, Some(ins.pc), tr.lds) else {
        tr.warn(format!("{:#x}: {name} without LDS", ins.pc));
        return Ok(());
    };
    tr.lds_order(ins.pc, !name.starts_with("ds_read"))?;
    let p_wg = tr.b.type_pointer(None, StorageClass::Workgroup, u);
    let mut addr = tr.vreg(ins.ds_addr() as u32)?;
    if name.ends_with("_addtid_b32") {
        // Address = M0 base + offset + lane id * 4.
        let m0 = tr.sreg(crate::OP_M0 as u32)?;
        let lane = tr.lane()?;
        let k4 = tr.u(4);
        let t = e(tr.b.i_mul(u, None, lane, k4))?;
        addr = e(tr.b.i_add(u, None, m0, t))?;
    }
    let two = tr.u(2);
    let elem = |tr: &mut T<'_, H>, byte: Word| -> R<Word> {
        let i = e(tr.b.shift_right_logical(u, None, byte, two))?;
        e(tr.b.access_chain(p_wg, None, lds, [i]))
    };
    let add = |tr: &mut T<'_, H>, a: Word, k: u32| -> R<Word> {
        let kk = tr.u(k);
        e(tr.b.i_add(u, None, a, kk))
    };
    let act = tr.active()?;
    let nwords = |n: &str| -> u32 {
        if n.ends_with("b128") {
            4
        } else if n.ends_with("b96") {
            3
        } else if n.ends_with("b64") {
            2
        } else {
            1
        }
    };
    use checks::DsForm::*;
    match decisions::ds_form(&mut tr.emission, Some(ins.pc), name) {
        Write => {
            let n = nwords(name);
            tr.guarded(act, &mut |tr| {
                let a = add(tr, addr, off16)?;
                for k in 0..n {
                    let ak = add(tr, a, k * 4)?;
                    let p = elem(tr, ak)?;
                    let v = tr.vreg(d0 + k)?;
                    ok(tr.b.store(p, v, None, []))?;
                }
                Ok(())
            })?;
        }
        WritePair => {
            let st = if name.contains("st64") { 64 } else { 1 };
            let esz = if name.ends_with("b64") { 8 } else { 4 };
            tr.guarded(act, &mut |tr| {
                for (off, src) in [(ins.ds_offset0(), d0), (ins.ds_offset1(), d1)] {
                    let a = add(tr, addr, off * esz * st)?;
                    for w in 0..(esz / 4) {
                        let aw = add(tr, a, w * 4)?;
                        let p = elem(tr, aw)?;
                        let v = tr.vreg(src + w)?;
                        ok(tr.b.store(p, v, None, []))?;
                    }
                }
                Ok(())
            })?;
        }
        WriteNarrow => {
            let nb = if name.contains("b8") { 8 } else { 16 };
            tr.guarded(act, &mut |tr| {
                let a = add(tr, addr, off16)?;
                let p = elem(tr, a)?;
                let mut v = tr.vreg(d0)?;
                if name.ends_with("_hi") {
                    let k16 = tr.u(16);
                    v = e(tr.b.shift_right_logical(u, None, v, k16))?;
                }
                let k3 = tr.u(3);
                let sub = e(tr.b.bitwise_and(u, None, a, k3))?;
                let sh = e(tr.b.shift_left_logical(u, None, sub, k3))?;
                let m = tr.u((1u32 << nb) - 1);
                let mask = e(tr.b.shift_left_logical(u, None, m, sh))?;
                let vm = e(tr.b.bitwise_and(u, None, v, m))?;
                let vs = e(tr.b.shift_left_logical(u, None, vm, sh))?;
                let scope = tr.u(spirv::Scope::Workgroup as u32);
                let sem = tr.u(0);
                let nm = e(tr.b.not(u, None, mask))?;
                e(tr.b.atomic_and(u, None, p, scope, sem, nm))?;
                e(tr.b.atomic_or(u, None, p, scope, sem, vs))?;
                Ok(())
            })?;
        }
        Read => {
            let n = nwords(name);
            let a = add(tr, addr, off16)?;
            for k in 0..n {
                let ak = add(tr, a, k * 4)?;
                let p = elem(tr, ak)?;
                let v = e(tr.b.load(u, None, p, None, []))?;
                tr.set_vreg(vd + k, v)?;
            }
        }
        ReadPair => {
            let st = if name.contains("st64") { 64 } else { 1 };
            let esz = if name.ends_with("b64") { 8 } else { 4 };
            let mut dst = vd;
            for off in [ins.ds_offset0(), ins.ds_offset1()] {
                let a = add(tr, addr, off * esz * st)?;
                for w in 0..(esz / 4) {
                    let aw = add(tr, a, w * 4)?;
                    let p = elem(tr, aw)?;
                    let v = e(tr.b.load(u, None, p, None, []))?;
                    tr.set_vreg(dst, v)?;
                    dst += 1;
                }
            }
        }
        ReadNarrow => {
            let nb = if name.ends_with('8') { 8 } else { 16 };
            let a = add(tr, addr, off16)?;
            let p = elem(tr, a)?;
            let w = e(tr.b.load(u, None, p, None, []))?;
            let k3 = tr.u(3);
            let sub = e(tr.b.bitwise_and(u, None, a, k3))?;
            let sh = e(tr.b.shift_left_logical(u, None, sub, k3))?;
            let kw = tr.u(nb);
            let r = if name.contains("_i") { e(tr.b.bit_field_s_extract(u, None, w, sh, kw))? } else { e(tr.b.bit_field_u_extract(u, None, w, sh, kw))? };
            tr.set_vreg(vd, r)?;
        }
        Atomic => {
            // Atomics; only active lanes perform them.
            let rtn = name.contains("_rtn_");
            let op = decisions::ds_atomic(&mut tr.emission, Some(ins.pc), checks::ds_opcode(name));
            let mut unsupported = false;
            tr.guarded(act, &mut |tr| {
                let a = add(tr, addr, off16)?;
                let p = elem(tr, a)?;
                let v = tr.vreg(d0)?;
                // ds_cmpst: data0 = compare value, data1 = new value.
                let (v, cmp) = if matches!(op, Some(checks::Atomic::CompareSwap)) { (tr.vreg(d1)?, Some(v)) } else { (v, None) };
                match atomic_op_kind(tr, u, op, p, spirv::Scope::Workgroup, v, cmp)? {
                    Some(old) if rtn => tr.set_vreg_raw(vd, old)?,
                    Some(_) => {}
                    None => unsupported = true,
                }
                Ok(())
            })?;
            if unsupported {
                tr.warn(format!("{:#x}: unsupported {name}", ins.pc));
            }
        }
        Unsupported => tr.warn(format!("{:#x}: unsupported {name}", ins.pc)),
    }
    Ok(())
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod lane_forms_tests;
