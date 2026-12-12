//! The depth block's control registers (piece covdbs): the rules for DB_RENDER_CONTROL's copy parameters, DB_RENDER_OVERRIDE's colour kill and
//! forced hierarchical tests, DB_RENDER_OVERRIDE2's separate hierarchical functions, DB_DFSM_CONTROL's punch-out mode and the depth-result colour
//! write bits of DB_DEPTH_CONTROL. Every rule is a few bit tests on words the draw decode already reads; nothing here reaches the device.
//!
//! Sources: Mesa `gfx103.json` types DB_RENDER_CONTROL, DB_RENDER_OVERRIDE, DB_RENDER_OVERRIDE2, DB_DFSM_CONTROL and DB_DEPTH_CONTROL (field
//! names, bit positions and the enums ForceControl, ZLimitSumm, CompareFrag, DB_DFSM_CONTROL__PUNCHOUT_MODE); AMD `gc_10_3_0_sh_mask.h`
//! (the same bit positions); PAL `gfx9GraphicsPipeline.cpp` `PsAllowsPunchout` (the punch-out is a culling of the pixel stage the depth block does
//! beside EXEC_ON_HIER_FAIL, EXEC_ON_NOOP and Z_ORDER); Vulkan, Fragment Operations (`fragops.txt`): the per-fragment tests "adhere to rasterization order"
//! and a fragment that fails a test is discarded.

use super::refusal;

/// DB_RENDER_CONTROL.DEPTH_COPY (bit 2) and STENCIL_COPY (bit 3).
///
/// Third pass (covdbs3, rows 3 and 4). What the PS5 result is, read from radeonsi (Mesa 26.3.2, Debian `src/gallium/drivers/radeonsi/gfx/si_blit.c`, the one place
/// the bits are set; `si_state.c` `si_emit_db_render_state` writes them):
/// * `si_blit_dbcb_copy`: `if (planes & PIPE_MASK_Z) sctx->dbcb_depth_copy_enabled = true; if (planes & PIPE_MASK_S) sctx->dbcb_stencil_copy_enabled = true;`
///   then, per level, layer and sample, `zsurf.texture = &src->buffer.b.b; ... cbsurf = zsurf; cbsurf.texture = &dst->buffer.b.b; cbsurf.format = dst->buffer.b.b.format;`
///   `sctx->dbcb_copy_sample = sample;` and `util_blitter_custom_depth_stencil(sctx->blitter, &zsurf, &cbsurf, 1 << sample, sctx->custom_dsa_flush, 1.0f);`
///   (`assert(sctx->gfx_level < GFX11)`: the bits are the RDNA1 and 2 depth block's).
/// * `si_emit_db_render_state`: `db_render_control |= S_028000_DEPTH_COPY(sctx->dbcb_depth_copy_enabled) | S_028000_STENCIL_COPY(sctx->dbcb_stencil_copy_enabled) |
///   S_028000_COPY_CENTROID(1) | S_028000_COPY_SAMPLE(sctx->dbcb_copy_sample);`
/// So the result is: a draw of the blitter's geometry whose bound colour surface (a texture of the depth plane's own texel size, the flushed depth texture) receives, at
/// each pixel and each sample the draw covers (the sample mask names one), the depth value (DEPTH_COPY) or the stencil byte (STENCIL_COPY) of the bound plane at that
/// sample (COPY_SAMPLE; COPY_CENTROID is always set beside it, so the sample is the covered one: best evidence, named `copy_covered_sample`, no AMD text defines the
/// centroid bit). The shader's own colour is not what is written.
/// The PC way is a draw whose pixel stage reads the plane's value at its own position and sample and writes it as the colour (the draw's own geometry, scissor and
/// sample mask decide what is covered; nothing is read back to the CPU).
/// Fourth pass (covdbs4, rows 3 and 4): built. The two bits are handled by `copy_of` (the register half of the domain, below) and `draw/dbcopy.rs` (the pixel
/// program half, the second form `forms_copy.rs`, the plane's sampled view and the descriptor set 1 bind). The game's pixel stage is replaced by
/// `rdna::kernels::plane_copy` (`OpImageFetch` of the plane at the fragment's pixel and covered sample, exported to Location 0), made against an extended
/// interface (the program's set 0 and the plane set 1) with the program's own vertex stage made again against it (and covvgt2a's geometry stage for the rect lists
/// of types 7 and 17, which lifts the RECTLIST refusal covdbs3 named). The depth image stays the draw's depth attachment, read-only for the copied plane
/// (`DepthForm`: the layouts Vulkan names for a read-only attachment that is also sampled), and the plane is read through a sampled view of that image.
/// Fifth pass (covdbs4c): the copy's AA masks are the four pixel masks of the draw (one mask for all: unequal masks are `db_copy_sample`), the sample is read
/// against the PLANE's sample count (DB_Z_INFO.NUM_SAMPLES, `plane_samples`), an sRGB target is taken (the export goes through the format's own conversion), the
/// game's own export must write colour slot 0 and no other slot (`db_copy_target`, `dbcopy::take_pixel`), a draw that also needs a generated pixel-stage output
/// is `db_copy_pixel_output`, and the copy form is made of the stored program with the vertex stage in the draw's rasterizer forms (`forms_copy::build_copy`).
/// Counts, every value of every saved capture's register lists (`coverage/cmdscan-pair/regvals.tsv` and `coverage/cmdscan/regvals.tsv`, the draws each value
/// was in force for): DB_RENDER_CONTROL is 0x10 (26 draws, 38 in the wider scan), 0x60 (218, 381), 0x3F800000 (1 draw, 2 dispatches) or 0xBF800000 (22
/// dispatches), and the rest of the 56892 draws never write it (0): bits 3:2 clear in all, zero copy draws, so the copy costs nothing per frame there.
/// DB_RENDER_OVERRIDE is 0 (56866 draws) or 0x20000000 (26 draws; 38): FORCE_HIZ, FORCE_HIS0, FORCE_HIS1 and FORCE_FULL_Z_RANGE clear in all, zero
/// `db_hier_force_unmodeled`. DB_RENDER_OVERRIDE2 is 0 for all 56892 draws and 36084 dispatches: zero `db_hier_func_separate`. Both stay named.
pub(in crate::gpu::native_frame) const COPY_BITS: u32 = 0xC;
/// DB_RENDER_CONTROL.COPY_CENTROID (bit 7) and COPY_SAMPLE (bits 11:8): the centroid and sample a copy reads. Read only by a copy
/// (Mesa `gfx103.json` field names; radeonsi sets them beside DEPTH_COPY and STENCIL_COPY), so with both copy bits clear they name nothing.
pub(super) const COPY_PARAMS: u32 = 0xF80;
/// DB_RENDER_CONTROL.DECOMPRESS_ENABLE (bit 12): an in-place decompress of the plane's HTILE, which a native plane does not have.
pub(super) const DECOMPRESS: u32 = 0x1000;

/// The DB_RENDER_CONTROL bits a draw with a plane bound passes, given `base` (the bits that pass whatever the copy bits say): the copy
/// parameters pass with both copy bits clear. A pure mask, two compares.
#[inline]
pub(super) fn render_control_allowed(db: u32, base: u32) -> u32 {
    if db & COPY_BITS == 0 { base | COPY_PARAMS } else { base }
}

/// DB_RENDER_CONTROL.COPY_CENTROID (bit 7) and COPY_SAMPLE (bits 11:8).
const COPY_CENTROID: u32 = 1 << 7;

/// What a copy draw reads: the plane (`rdna::kernels::plane_copy::Plane`) and whether the plane has more than one sample.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_frame) struct Copy {
    pub plane: rdna::kernels::plane_copy::Plane,
    pub multisampled: bool,
}

/// The colour surface of a copy draw, as the decoded targets give it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_frame) struct CopyTarget {
    /// How many colour slots the draw writes.
    pub slots: usize,
    /// The format of slot 0 when it is written.
    pub slot0: Option<ash::vk::Format>,
    /// The components slot 0 writes (CB_TARGET_MASK and CB_SHADER_MASK nibble 0, `ColorSelect::mask(0)`).
    pub write_mask: u8,
    /// CB_BLEND0_CONTROL.ENABLE (bit 30).
    pub blend: bool,
}

/// The sample count of the depth image a draw's depth view is made of: DB_Z_INFO.NUM_SAMPLES (bits 3:2, Mesa `gfx103.json`) is its log2, the rule
/// `images::depth_target_spec` makes the image by. The copy reads this plane, so its samples are this count, not the rasterizer's.
#[inline]
pub(in crate::gpu::native_frame) fn plane_samples(zinfo: u32) -> u32 {
    1 << ((zinfo >> 2) & 3)
}

/// Whether a colour format has exactly one component (R8_*, R16_*, R32_*): the only formats a copy may write with a mask other than the first component alone
/// (`copy_of`). A `const fn` over the format values: no allocation, no string.
pub(in crate::gpu::native_frame) const fn one_component(f: ash::vk::Format) -> bool {
    use ash::vk::Format as F;
    matches!(
        f,
        F::R8_UNORM | F::R8_SNORM | F::R8_USCALED | F::R8_SSCALED | F::R8_UINT | F::R8_SINT | F::R8_SRGB
            | F::R16_UNORM | F::R16_SNORM | F::R16_USCALED | F::R16_SSCALED | F::R16_UINT | F::R16_SINT | F::R16_SFLOAT
            | F::R32_UINT | F::R32_SINT | F::R32_SFLOAT
    )
}

/// The register half of the domain of a depth or stencil copy (covdbs4 and covdbs4c, rows 3 and 4; the sources are quoted at `COPY_BITS`): `Ok` with what the copy
/// reads, or the named refusal. A pure function of the draw's words, about 30 bit tests; called only by a draw that sets DEPTH_COPY or STENCIL_COPY with a plane
/// bound.
/// * Exactly one of the two bits: both is radeonsi's packed colour formats only (`db_copy_both_planes`).
/// * The named plane is bound (`db_copy_plane_absent`) and the draw neither writes nor clears it (`db_copy_plane_written`; the other plane may be written).
/// * The sample read. `samples` is (the rasterizer's sample count, the plane's: the depth image's DB_Z_INFO.NUM_SAMPLES, `plane_samples`). `masks` are the four pixel
///   masks of the draw (PA_SC_AA_MASK_X0Y0_X1Y0 and PA_SC_AA_MASK_X0Y1_X1Y1, `pastate::aa_masks`' words), which radeonsi writes as one mask for all pixels
///   (`util_blitter_custom_depth_stencil(.., 1 << sample, ..)`): they must be equal (the Vulkan sample mask is one mask for the draw, `drawstate::sample_mask_of`).
///   A one-sample plane: the plane has one value, every covered sample of every pixel receives it, and COPY_CENTROID or COPY_SAMPLE 0 names it. More samples: the
///   mask leaves exactly one of the rasterizer's samples covered, a sample s the plane has, and COPY_CENTROID is set (radeonsi always sets it) or COPY_SAMPLE is s
///   (best evidence, named `copy_covered_sample`: no AMD text defines the centroid bit, and radeonsi's only form draws with `1 << sample`); else `db_copy_sample`.
///   Choosing a "centroid" sample by the hardware's priority order in a shader is hardware internals and is not built.
/// * The colour surface: exactly slot 0, blending off, the depth into a float, unorm or snorm class format and the stencil into an unsigned integer class
///   format, the written components the first only unless the format has one component (`db_copy_target`). An sRGB format is taken: the copy's colour export goes
///   through the target format's own conversion like every colour export of the engine (Vulkan, Fragment Output: the fixed-function format conversion; the PS5's
///   CB applies NUMBER_SRGB to every export).
pub(in crate::gpu::native_frame) fn copy_of(
    db: u32, planes: (bool, bool), written: (bool, bool), samples: (u32, u32), masks: [u32; 4], target: CopyTarget,
) -> Result<Copy, &'static str> {
    use rdna::kernels::plane_copy::Plane;
    let (depth, stencil) = (db & 4 != 0, db & 8 != 0);
    if depth && stencil {
        return Err(refusal::DB_COPY_BOTH_PLANES);
    }
    let plane = if depth { Plane::Depth } else { Plane::Stencil };
    let (bound, plane_written) = if depth { (planes.0, written.0) } else { (planes.1, written.1) };
    if !bound {
        return Err(refusal::DB_COPY_PLANE_ABSENT);
    }
    if plane_written {
        return Err(refusal::DB_COPY_PLANE_WRITTEN);
    }
    let (raster, plane_samples) = samples;
    let sample = (db >> 8) & 0xF;
    let centroid = db & COPY_CENTROID != 0;
    if plane_samples <= 1 {
        if !(centroid || sample == 0) {
            return Err(refusal::DB_COPY_SAMPLE);
        }
    } else {
        let keep = (1u32 << raster.min(16)) - 1;
        let covered = masks[0] & keep;
        if masks.iter().any(|&m| m & keep != covered) || covered.count_ones() != 1 {
            return Err(refusal::DB_COPY_SAMPLE);
        }
        let s = covered.trailing_zeros();
        if s >= plane_samples || !(centroid || s == sample) {
            return Err(refusal::DB_COPY_SAMPLE);
        }
    }
    let (Some(format), 1, false) = (target.slot0, target.slots, target.blend) else { return Err(refusal::DB_COPY_TARGET) };
    let class = crate::gpu::native_pass::direct::store_client::split_class(format).map_err(|_| refusal::DB_COPY_TARGET)?;
    if class != if depth { 0 } else { 2 } {
        return Err(refusal::DB_COPY_TARGET);
    }
    if target.write_mask & 1 == 0 || (target.write_mask != 1 && !one_component(format)) {
        return Err(refusal::DB_COPY_TARGET);
    }
    Ok(Copy { plane, multisampled: plane_samples > 1 })
}

/// Whether the draw's colour is killed (the covdbs rule for rows ctx-0038 and ctx-0478): DB_RENDER_OVERRIDE.FORCE_COLOR_KILL (bit 10), or
/// DB_DEPTH_CONTROL.DISABLE_COLOR_WRITES_ON_DEPTH_PASS (bit 31) with ENABLE_COLOR_WRITES_ON_DEPTH_FAIL (bit 30) clear while a test can fail:
/// a fragment that passes writes no colour by bit 31, and one that fails writes none by default (Vulkan, Fragment Operations: a fragment that
/// fails a test is discarded), so no fragment writes colour. The PS5's result is that every slot's write mask is 0, the path a zero
/// CB_TARGET_MASK nibble takes (`ColorSelect::of`). `tests_can_fail` is asked only for the second form.
#[inline]
pub(super) fn color_killed(dctl: u32, over: u32, tests_can_fail: impl FnOnce() -> bool) -> bool {
    over & (1 << 10) != 0 || (dctl >> 30 == 2 && tests_can_fail())
}

/// DB_DFSM_CONTROL.PUNCHOUT_MODE (bits 1:0): AUTO (0) and FORCE_OFF (2, what RADV writes) leave the pixel stage launched for every fragment the tests
/// pass; FORCE_ON (1) makes the depth block cull pixel-stage launches in a binner batch, and RESERVED (3) is undefined.
/// Second pass (covdbs2, row 61): the punch-out is the depth block's culling of launches in the deferred shading the binner batches
/// (PAL `PsAllowsPunchout` beside `DetermineBinningOnOff`, the two decisions PAL makes together); with PA_SC_BINNER_CNTL_0.BINNING_MODE
/// (0x28C44 bits 1:0, enum BinningMode) at DISABLE_BINNING_USE_NEW_SC (2) or DISABLE_BINNING_USE_LEGACY_SC (3) no batch is formed, the punch-out has
/// nothing to cull in, and every mode is the plain launch of the tested fragments (best evidence, named `dfsm_needs_binning`: no source states the
/// punch-out in a draw with binning disabled; RADV writes FORCE_OFF always).
/// Third pass (covdbs3, row 61): with binning allowed (0) or forced on (1), FORCE_ON on a draw whose pixel program PAL's `PsAllowsPunchout` allows is the
/// culling the hardware's AUTO does on that same program (`gfx9GraphicsPipeline.cpp`, quoted in `ps_allows_punchout`): the engine already reads AUTO as the
/// plain launch (a fragment the punch-out culls is one a later fragment overwrites, with no side effect to lose: the program has no kill, no
/// EXEC_ON_HIER_FAIL, no EXEC_ON_NOOP and tests early), so FORCE_ON there is the plain launch too (best evidence, named `punchout_allowed_is_auto`).
/// FORCE_ON on a program PAL does not allow, and RESERVED, stay refused: no source gives the cull a forced mode makes where the program has a side
/// effect (a kill, a store another reader sees) or tests late; its result is the hardware's, unknowable from any text. The saved frames set only FORCE_OFF
/// (value 2, 113592 draws and 51564 dispatches of seven saves, `coverage/cmdscan/regvals.tsv`).
#[inline]
pub(super) fn dfsm_punchout_forced(word: u32, binner: u32, ps_allows: bool) -> bool {
    binner & 3 < 2 && match word & 3 {
        3 => true,
        1 => !ps_allows,
        _ => false,
    }
}

/// PAL `GraphicsPipeline::PsAllowsPunchout` (`gfx9GraphicsPipeline.cpp`, about line 2279, quoted in `coverage/public/r6c`):
/// `(cbShaderMask != 0) && (KILL_ENABLE == 0) && (EXEC_ON_HIER_FAIL == 0) && (EXEC_ON_NOOP == 0) && (Z_ORDER == EARLY_Z_THEN_LATE_Z)`,
/// from CB_SHADER_MASK (0x2823C) and DB_SHADER_CONTROL (KILL_ENABLE bit 6, Z_ORDER bits 5:4, EXEC_ON_HIER_FAIL bit 9, EXEC_ON_NOOP bit 10;
/// enum ZOrder 1 is EARLY_Z_THEN_LATE_Z, `gfx9_plus_merged_enum.h`).
#[inline]
pub(super) fn ps_allows_punchout(cb_shader_mask: u32, shader: u32) -> bool {
    cb_shader_mask != 0 && shader & ((1 << 6) | (1 << 9) | (1 << 10)) == 0 && (shader >> 4) & 3 == 1
}

const FORCE_ENABLE: u32 = 1;
const FORCE_DISABLE: u32 = 2;
const FORCE_RESERVED: u32 = 3;
/// DB_Z_INFO.TILE_SURFACE_ENABLE and DB_STENCIL_INFO.TILE_STENCIL_DISABLE (bit 29 of each, Mesa `gfx103.json`).
const TILE_BIT: u32 = 1 << 29;

/// Which planes of the draw have a tile surface (the HTILE the hierarchical tests read): the depth plane when DB_Z_INFO.TILE_SURFACE_ENABLE is set,
/// the stencil plane when DB_STENCIL_INFO.TILE_STENCIL_DISABLE is clear beside it (the stencil bits live in the depth plane's HTILE: with a depth plane
/// bound the stencil has a tile only when the depth plane has one). `(z, s)`. Mesa `ac_surface`/addrlib give HTILE only its addressing, so a
/// plane with no tile surface has nothing for a hierarchical test to read: best evidence, named `hier_reads_tile_surface`.
#[inline]
pub(super) fn tile_planes(zinfo: u32, sinfo: u32) -> (bool, bool) {
    let (z_bound, s_bound) = (zinfo & 3 != 0, sinfo & 1 != 0);
    let tile_z = z_bound && zinfo & TILE_BIT != 0;
    (tile_z, s_bound && sinfo & TILE_BIT == 0 && (!z_bound || tile_z))
}

/// The hierarchical-test overrides that have no form (`db_hier_force_unmodeled`, `db_hier_func_separate`), for a draw with a depth or stencil plane
/// bound. DB_RENDER_OVERRIDE FORCE_HIZ_ENABLE (bits 1:0), FORCE_HIS_ENABLE0 (3:2), FORCE_HIS_ENABLE1 (5:4) and FORCE_FULL_Z_RANGE (14:13) are enum
/// ForceControl (0 FORCE_OFF, 1 FORCE_ENABLE, 2 FORCE_DISABLE, 3 FORCE_RESERVED).
///
/// Second pass (covdbs2, rows 20 to 22, 30, 51 to 54): the hierarchical tests (HiZ, HiS, the full Z range) read the plane's tile surface, so a field that
/// acts on a plane with no tile surface (`tile_planes`) changes nothing for any of its four values: inert. With a tile surface a disabled or off accelerator,
/// and an enabled one that tests the values the per-pixel test tests, give the same fragments; FORCE_ENABLE of the hierarchical depth or stencil test beside
/// a program that exports the depth (DB_SHADER_CONTROL bit 0) or the stencil value (bits 1, 2) tests interpolated values the export replaces (its result
/// depends on the HTILE min and max the PS5 keeps, which no source defines, and reproducing them is hardware internals), and FORCE_RESERVED is undefined:
/// refused. FORCE_FULL_Z_RANGE is a field of the depth plane's tile surface.
/// DB_RENDER_OVERRIDE2.SEPARATE_HIZS_FUNC_ENABLE (bit 11) gives the hierarchical tests a compare function of their own (HIZ_ZFUNC 14:12,
/// HIS_SFUNC_FF 17:15, HIS_SFUNC_BF 20:18, enum CompareFrag as ZFUNC 6:4, STENCILFUNC 10:8 and STENCILFUNC_BF 22:20): a function that differs from
/// the per-pixel one, for a test that runs, on a plane with a tile surface whose hierarchical test is not forced off, is a second test the native draw does
/// not make. Equal functions are the same test; a test forced off (FORCE_DISABLE) reads no function; a plane with no tile surface has no hierarchical test.
/// Third pass (covdbs3, rows 20 to 22, 30, 51 to 54): a hierarchical function that accepts every relation the per-pixel one accepts skips nothing the
/// per-pixel test passes (`covers`), so it too is the same test; FORCE_HIZ_ENABLE beside a depth export that promises its direction against the depth function
/// (`conservative_matches`) tests what the per-pixel test tests. What stays refused is exactly the hardware's own tile-bounds result: a function that refuses a
/// relation the per-pixel test accepts, FORCE_ENABLE of a hierarchical test beside an export that makes no such promise, and the reserved value 3 (no source
/// defines it: `gfx103.json` and `gc_10_3_0_sh_mask.h` name it FORCE_RESERVED). The hardware's culling is no metadata the engine's plain images hold: reproducing the
/// HTILE bounds of a PS5 surface is hardware internals, not the PC way.
pub(super) fn hier_refusal(over: u32, over2: u32, shader: u32, dctl: u32, zinfo: u32, sinfo: u32, z_test: bool, s_test: bool) -> Option<&'static str> {
    let (tile_z, tile_s) = tile_planes(zinfo, sinfo);
    // Third pass (covdbs3): a depth export that promises its direction against a depth test that fails the other way leaves the hierarchical test exact.
    let exports_z = shader & 1 != 0 && !(z_test && conservative_matches(shader, dctl));
    let exports_s = shader & 6 != 0;
    let fields = [((over, 0), exports_z, tile_z), ((over, 2), exports_s, tile_s), ((over, 4), exports_s, tile_s), ((over >> 13, 0), false, tile_z)];
    for ((word, lo), exports, tiled) in fields {
        let value = (word >> lo) & 3;
        if tiled && (value == FORCE_RESERVED || (value == FORCE_ENABLE && exports)) {
            return Some(refusal::DB_HIER_FORCE_UNMODELED);
        }
    }
    if over2 & (1 << 11) != 0 {
        let differs = |own: u32, per_pixel: u32| !covers(own, per_pixel);
        let his_off = (over >> 2) & 3 == FORCE_DISABLE && (over >> 4) & 3 == FORCE_DISABLE;
        if (z_test && tile_z && over & 3 != FORCE_DISABLE && differs(over2 >> 12, dctl >> 4))
            || (s_test && tile_s && !his_off && (differs(over2 >> 15, dctl >> 8) || differs(over2 >> 18, dctl >> 20)))
        {
            return Some(refusal::DB_HIER_FUNC_SEPARATE);
        }
    }
    None
}

/// Whether the hierarchical function `own` accepts every relation the per-pixel function accepts (third pass, covdbs3, rows 51 to 54). `CompareFrag` is a
/// bit set over the relations of the incoming value to the stored one: bit 0 less, bit 1 equal, bit 2 greater (NEVER 0, LESS 1, EQUAL 2, LESS_EQUAL 3,
/// GREATER 4, NOT_EQUAL 5, GREATER_EQUAL 6, ALWAYS 7; Mesa `gfx103.json` enum CompareFrag). The hierarchical test is an acceleration that may skip only a
/// tile in which no pixel can pass (Mesa `ac_descriptors.h`, HTILE definitions: an expansion of the Z bounds is "No change to image data. It only affects
/// subsequent Z tests", and `FORCE_FULL_Z_RANGE` "makes the HW ignore the Z bounds"), so a function that accepts at least what the per-pixel test accepts
/// skips nothing the per-pixel test passes and the stored values are the per-pixel test's alone (best evidence, named `hier_func_superset_is_exact`). One that
/// refuses a relation the per-pixel test accepts can skip a tile whose pixels pass: the result is the hardware's tile bounds, which a native image does not have.
#[inline]
pub(super) fn covers(own: u32, per_pixel: u32) -> bool {
    per_pixel & !own & 7 == 0
}

/// DB_SHADER_CONTROL.CONSERVATIVE_Z_EXPORT (bits 14:13, enum ConservativeZExport: 1 EXPORT_LESS_THAN_Z, 2 EXPORT_GREATER_THAN_Z) against the depth function
/// (DB_DEPTH_CONTROL.ZFUNC, bits 6:4): a promise that the exported depth is not greater than the interpolated one (as Vulkan's `DepthLess`) leaves a test
/// that fails a greater incoming value (GREATER, GREATER_EQUAL) with the same fragments failing at the interpolated depth, and a promise of not less (`DepthGreater`)
/// does the same for LESS and LESS_EQUAL; the early test at the interpolated value, the one a hierarchical test makes, then leaves the result alone (Vulkan,
/// Fragment Operations: with those modes "the implementation may perform depth bounds test before fragment shading and perform an additional depth test
/// immediately after that using the interpolated depth value"). Best evidence, named `hiz_with_conservative_export`.
#[inline]
pub(super) fn conservative_matches(shader: u32, dctl: u32) -> bool {
    matches!(((shader >> 13) & 3, (dctl >> 4) & 7), (1, 4 | 6) | (2, 1 | 3))
}

/// What a draw whose depth test can fail needs of its colour write (rows 68 and 69, second pass): DB_DEPTH_CONTROL.ENABLE_COLOR_WRITES_ON_DEPTH_FAIL
/// (bit 30) and DISABLE_COLOR_WRITES_ON_DEPTH_PASS (bit 31). Vulkan discards a fragment that fails a test (Fragment Operations: "If a fragment operation results
/// in all bits of the coverage mask being 0, the fragment is discarded"), so the colour of a failing fragment is written by a draw whose test is the
/// failing fragments' (the PC way, the draw state alone, nothing in a program):
/// * bit 30 alone (colour on a pass and on a fail, which is every fragment) with no depth write: the depth test off, `TestOff`;
/// * bit 30 alone with the depth write on: the colour draw with the depth test off and no depth write, then the depth-only draw with the game's test
///   and every colour write mask 0, `Split` (two draws of a program that writes no memory, so that no store runs twice);
/// * bits 30 and 31 (colour on a fail only) with no depth write: the depth compare inverted (`CompareFrag` is a bit set, a ^ 7 is the opposite
///   test: NEVER and ALWAYS, LESS and GREATER_EQUAL, EQUAL and NOT_EQUAL, LESS_EQUAL and GREATER), `Invert`.
/// Refused (`depth_result_color_write_unsupported`, the sub-reason in the comment of its arm): any stencil test and any depth bounds test (no source
/// says a stencil or bounds failure counts as the depth failure that bit 30 names), and bits 30 and 31 with a depth write (the failure is against a depth
/// the same draw writes, and the colour draw's fragments would see it). A draw with no test that can fail has no failure: `Plain`, as covdbs had it. Source for
/// the field names and bits: Mesa `gfx103.json` DB_DEPTH_CONTROL. Best evidence, named `color_on_depth_fail_is_the_failing_fragments`: no AMD text defines
/// the fragments a stencil or bounds failure leaves.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu::native_frame) enum DepthResult {
    Plain,
    TestOff,
    Invert,
    Split,
}

#[inline]
pub(in crate::gpu::native_frame) fn depth_result_form(dctl: u32, z_test: bool, z_write: bool, s_test: bool, has_depth: bool) -> Result<DepthResult, &'static str> {
    if dctl & (1 << 30) == 0 || !(z_test || s_test) {
        return Ok(DepthResult::Plain);
    }
    // Any stencil test, and the depth bounds test of a plane bound (DEPTH_BOUNDS_ENABLE is independent of Z_ENABLE).
    if s_test || (has_depth && dctl & (1 << 3) != 0) {
        return Err(refusal::DEPTH_RESULT_COLOR_WRITE_UNSUPPORTED);
    }
    match (dctl >> 31 != 0, z_write) {
        (false, false) => Ok(DepthResult::TestOff),
        (false, true) => Ok(DepthResult::Split),
        (true, false) => Ok(DepthResult::Invert),
        (true, true) => Err(refusal::DEPTH_RESULT_COLOR_WRITE_UNSUPPORTED),
    }
}

/// The opposite depth test of a compare function (`DepthResult::Invert`): `CompareFrag` is NEVER 0, LESS 1, EQUAL 2, LESS_EQUAL 3, GREATER 4, NOT_EQUAL 5,
/// GREATER_EQUAL 6, ALWAYS 7, so the opposite of f is f ^ 7.
#[inline]
pub(in crate::gpu::native_frame) fn inverse_compare(zfunc: u32) -> u32 {
    (zfunc & 7) ^ 7
}

/// DB_DEPTH_CLEAR (f32) and DB_STENCIL_CLEAR (CLEAR in bits 7:0), Mesa `gfx103.json`.
pub(in crate::gpu::native_frame) const DB_STENCIL_CLEAR: u32 = 0x28028;
pub(in crate::gpu::native_frame) const DB_DEPTH_CLEAR: u32 = 0x2802C;

/// The DB_RENDER_CONTROL clears (rows 1 and 2, second pass). DEPTH_CLEAR_ENABLE (bit 0) and STENCIL_CLEAR_ENABLE (bit 1) make the depth block write
/// DB_DEPTH_CLEAR and DB_STENCIL_CLEAR.CLEAR into the plane for every fragment the draw covers (best evidence, named `db_clear_replaces_value`: the field
/// and register names of Mesa `gfx103.json` and the draw radeonsi's `si_blitter` makes with them: depth write on, ZFUNC ALWAYS, stencil REPLACE).
/// The PC way is the draw state alone, nothing in a program (`apply_clear`): the viewport's depth range is [c, c] (Vulkan, Fragment Operations, viewport
/// transform: zf = minDepth + zn * (maxDepth - minDepth) = c), the depth test is on with ALWAYS and the depth write on; the stencil test is on with every
/// operation REPLACE under ALWAYS, the reference CLEAR and both masks 0xFF.
/// The domain, a refusal of `depth_clear_unsupported` outside it (no source orders the clear against a test that can fail, a bias, an export or a partial
/// write mask, and a read-only view makes the plane unwritable): no Z or stencil export (DB_SHADER_CONTROL bits 2:0 clear), the plane's view not read-only,
/// no depth bias (PA_SU_SC_MODE_CNTL POLY_OFFSET_FRONT_ENABLE and BACK_ENABLE, bits 11 and 12), a depth test that cannot fail (off or ZFUNC ALWAYS) and no
/// bounds test, c in [0, 1]; for the stencil, the stencil test off or both faces ALWAYS with the write mask 0xFF.
/// Cost: a few compares per draw that has the bits; the state change is on the draw's own state, nothing extra is recorded.
pub(super) fn clear_refusal(
    clear_z: bool, clear_s: bool, dctl: u32, shader: u32, mode: u32, view: u32, refm: u32, refm_bf: u32, depth_clear: u32, s_test: bool,
) -> Option<&'static str> {
    if shader & 7 != 0 || (clear_z && (view & (1 << 24) != 0 || mode & (3 << 11) != 0 || dctl & (1 << 3) != 0)) || (clear_s && view & (1 << 25) != 0) {
        return Some(refusal::DEPTH_CLEAR_UNSUPPORTED);
    }
    if clear_z && dctl & 2 != 0 && (dctl >> 4) & 7 != 7 {
        return Some(refusal::DEPTH_CLEAR_UNSUPPORTED);
    }
    if clear_z && !(0.0..=1.0).contains(&f32::from_bits(depth_clear)) {
        return Some(refusal::DEPTH_CLEAR_UNSUPPORTED);
    }
    if clear_s && s_test {
        let back = dctl & (1 << 7) != 0;
        let faces = [((dctl >> 8) & 7, refm), if back { ((dctl >> 20) & 7, refm_bf) } else { ((dctl >> 8) & 7, refm) }];
        if faces.iter().any(|&(func, words)| func != 7 || (words >> 16) & 0xFF != 0xFF) {
            return Some(refusal::DEPTH_CLEAR_UNSUPPORTED);
        }
    }
    None
}
