use super::*;
use rdna::tables::*;

fn op(t: &[(u16, &str)], n: &str) -> u32 {
    t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap_or_else(|| panic!("no op {n}")).0 as u32
}

const ENDPGM: u32 = 0xBF81_0000;
/// The 9-bit operand of VGPR `n`.
const fn v(n: u32) -> u32 {
    256 + n
}
/// The 9-bit operand of the inline integer constant `n` (0..=64), and of -`n` (1..=16).
const fn k(n: u32) -> u32 {
    128 + n
}
const fn neg(n: u32) -> u32 {
    192 + n
}
const HALF: u32 = 240;
const ONE: u32 = 242;
const TWO: u32 = 244;
const FOUR: u32 = 246;
const MINUS_ONE: u32 = 243;

fn vop1(name: &str, vdst: u32, src0: u32) -> Vec<u32> {
    vec![0x7E00_0000 | (vdst << 17) | (op(VOP1, name) << 9) | src0]
}

/// VOP2 `name vdst, src0, vsrc1` (`vsrc1` a VGPR number).
fn vop2(name: &str, vdst: u32, src0: u32, vsrc1: u32) -> Vec<u32> {
    vec![(op(VOP2, name) << 25) | (vdst << 17) | (vsrc1 << 9) | src0]
}

/// VOPC `name vcc, src0, vsrc1`.
fn vopc(name: &str, src0: u32, vsrc1: u32) -> Vec<u32> {
    vec![0x7C00_0000 | (op(VOPC, name) << 17) | (vsrc1 << 9) | src0]
}

/// A VOP3-only op.
fn vop3(name: &str, vdst: u32, a: u32, b: u32, c: u32) -> Vec<u32> {
    vec![0xD400_0000 | (op(VOP3, name) << 16) | vdst, a | (b << 9) | (c << 18)]
}

fn sop1(name: &str, sdst: u32, ssrc0: u32) -> Vec<u32> {
    vec![0xBE80_0000 | (sdst << 16) | (op(SOP1, name) << 8) | ssrc0]
}

fn sop2(name: &str, sdst: u32, ssrc0: u32, ssrc1: u32) -> Vec<u32> {
    vec![0x8000_0000 | (op(SOP2, name) << 23) | (sdst << 16) | (ssrc1 << 8) | ssrc0]
}

/// SOP2 with a literal as the second source.
fn sop2_lit(name: &str, sdst: u32, ssrc0: u32, lit: u32) -> Vec<u32> {
    vec![0x8000_0000 | (op(SOP2, name) << 23) | (sdst << 16) | (255 << 8) | ssrc0, lit]
}

fn sopp(name: &str, simm: u32) -> Vec<u32> {
    vec![0xBF80_0000 | (op(SOPP, name) << 16) | simm]
}

fn exp(target: u32, srcs: [u32; 4]) -> Vec<u32> {
    vec![0xF800_0000 | (1 << 11) | (target << 4) | 0xF, srcs[0] | (srcs[1] << 8) | (srcs[2] << 16) | (srcs[3] << 24)]
}

/// `s_load_dwordx2 s[sdst:sdst+1], s[sbase:sbase+1], null`.
fn s_load(sdst: u32, sbase: u32) -> Vec<u32> {
    vec![0xF400_0000 | (op(SMEM, "s_load_dwordx2") << 18) | (sdst << 6) | (sbase >> 1), 125 << 25]
}

/// EXEC every lane: `s_mov_b64 exec, -1`.
fn all_lanes() -> Vec<u32> {
    sop1("s_mov_b64", 126, 193)
}

fn insts(parts: &[Vec<u32>]) -> Vec<Inst> {
    let words: Vec<u32> = parts.iter().flatten().copied().collect();
    rdna::decode_program(&words).expect("a program")
}

fn vertex(parts: &[Vec<u32>]) -> Result<VsPos, &'static str> {
    prove_vertex(&insts(parts), 4, 8)
}

/// The title's quad: vertex ids 0..3 as a triangle strip, x = (id << 1 & 2) - 1, y = 1 - 2 * (id >> 1), z = w = 1.0 (the NGG
/// prologue is `s_mov_b64 exec, -1`).
fn quad_program() -> Vec<Vec<u32>> {
    vec![
        all_lanes(),
        vop2("v_lshlrev_b32", 2, k(1), 5),
        vop2("v_lshrrev_b32", 1, k(1), 5),
        vop2("v_and_b32", 0, k(1), 5),
        vop2("v_and_b32", 3, k(2), 2),
        vop3("v_mul_lo_u32", 2, neg(2), v(1), 0),
        vop1("v_cvt_f32_i32", 0, v(0)),
        vop1("v_cvt_f32_i32", 1, v(1)),
        vop2("v_add_u32", 3, neg(1), 3),
        vop2("v_add_u32", 4, k(1), 2),
        vop1("v_cvt_f32_i32", 2, v(3)),
        vop1("v_cvt_f32_i32", 3, v(4)),
        vop1("v_mov_b32", 4, ONE),
        exp(12, [2, 3, 4, 4]),
        vec![ENDPGM],
    ]
}

/// One big triangle from vertex ids 0..2: (-1, -1), (3, -1), (-1, 3), z = w = 1.0; `scale` is the literal of the multiply.
fn triangle_program(scale: u32, z: u32, w: u32) -> Vec<Vec<u32>> {
    vec![
        all_lanes(),
        vop2("v_and_b32", 0, k(1), 5),
        vop2("v_lshrrev_b32", 1, k(1), 5),
        vop1("v_cvt_f32_u32", 0, v(0)),
        vop1("v_cvt_f32_u32", 1, v(1)),
        {
            // v_fma_f32 v2, v0, <scale>, -1.0 (a literal as the second source).
            let mut w = vop3("v_fma_f32", 2, v(0), 255, MINUS_ONE);
            w.push(scale);
            w
        },
        {
            let mut w = vop3("v_fma_f32", 3, v(1), 255, MINUS_ONE);
            w.push(scale);
            w
        },
        vop1("v_mov_b32", 4, z),
        vop1("v_mov_b32", 6, w),
        exp(12, [2, 3, 4, 6]),
        vec![ENDPGM],
    ]
}

fn raster() -> Raster {
    Raster {
        topology: vk::PrimitiveTopology::TRIANGLE_STRIP,
        polygon: vk::PolygonMode::FILL,
        cull: vk::CullModeFlags::NONE,
        front: vk::FrontFace::COUNTER_CLOCKWISE,
        discard: false,
        alpha_to_coverage: false,
        logic: false,
        samples: vk::SampleCountFlags::TYPE_1,
        sample_mask: [!0, !0],
        negative_one: false,
        viewport: [0.0, 0.0, 64.0, 64.0],
        scissor: (0, 0, 64, 64),
        target: (64, 64),
    }
}

fn run(vs: &VsPos, user: &[u32; 32], vertices: u32, r: &Raster) -> Result<Rect, &'static str> {
    must_rect(&Draw { vs, user, first_vertex: 0, vertices, instances: 1, raster: r, kill_enable: false, mem: None })
}

const USER: [u32; 32] = [0; 32];
const SCALE_4: u32 = 0x4080_0000;

fn quad() -> VsPos {
    vertex(&quad_program()).expect("the quad's position")
}

/// The position of the standard big triangle (ids 0..2 at (-1,-1), (3,-1), (-1,3), z = w = 1): the draw tests' stand-in vertex stage.
pub(in crate::gpu::native_frame) fn big_triangle() -> VsPos {
    vertex(&triangle_program(SCALE_4, ONE, ONE)).expect("the triangle's position")
}

pub(in crate::gpu::native_frame) fn big_triangle_program() -> Vec<u32> {
    triangle_program(SCALE_4, ONE, ONE).into_iter().flatten().collect()
}

#[test]
fn the_title_quad_as_a_strip_covers_the_whole_level_and_a_scissor_narrows_it() {
    let vs = quad();
    assert_eq!(run(&vs, &USER, 4, &raster()), Ok((0, 0, 64, 64)));
    let mut r = raster();
    r.scissor = (8, 4, 40, 50);
    assert_eq!(run(&vs, &USER, 4, &r), Ok((8, 4, 40, 50)));
    // The viewport bounds it as the scissor does: x 0..32 only.
    let mut r = raster();
    r.viewport = [0.0, 0.0, 32.0, 64.0];
    r.target = (64, 64);
    assert_eq!(run(&vs, &USER, 4, &r), Ok((0, 0, 32, 64)));
    // The render area bounds it too.
    let mut r = raster();
    r.target = (50, 60);
    assert_eq!(run(&vs, &USER, 4, &r), Ok((0, 0, 50, 60)));
}

fn run_reach(vs: &VsPos, vertices: u32, r: &Raster) -> Result<(Rect, bool), &'static str> {
    must_rect_reach(&Draw { vs, user: &USER, first_vertex: 0, vertices, instances: 1, raster: r, kill_enable: false, mem: None })
}

#[test]
fn an_integer_rectangle_reaches_only_its_cover_and_a_half_pixel_edge_or_one_triangle_does_not() {
    let vs = quad();
    // The quad on a 32 x 32 viewport of a 64 x 64 target: exactly pixels 0..32 and nothing beyond.
    let mut r = raster();
    r.viewport = [0.0, 0.0, 32.0, 32.0];
    assert_eq!(run_reach(&vs, 4, &r), Ok(((0, 0, 32, 32), true)));
    assert_eq!(run(&vs, &USER, 4, &r), Ok((0, 0, 32, 32)));
    r.scissor = (4, 2, 20, 30);
    assert_eq!(run_reach(&vs, 4, &r), Ok(((4, 2, 20, 30), true)));
    // Edges on half pixels: the cover is the whole pixels, the edge pixels may have covered samples too.
    let mut r = raster();
    r.viewport = [0.5, 0.0, 32.0, 32.0];
    assert_eq!(run_reach(&vs, 4, &r), Ok(((1, 0, 32, 32), false)));
    // One triangle proves its region only, never its reach.
    let mut r = raster();
    r.topology = vk::PrimitiveTopology::TRIANGLE_LIST;
    assert_eq!(run_reach(&big_triangle(), 3, &r), Ok(((0, 0, 64, 64), false)));
}

#[test]
fn the_standard_big_triangle_covers_the_viewport_with_its_hypotenuse_through_the_corner() {
    let vs = big_triangle();
    let mut r = raster();
    r.topology = vk::PrimitiveTopology::TRIANGLE_LIST;
    assert_eq!(run(&vs, &USER, 3, &r), Ok((0, 0, 64, 64)));
    r.scissor = (10, 12, 30, 40);
    assert_eq!(run(&vs, &USER, 3, &r), Ok((10, 12, 30, 40)));
    // A fan of three is the same triangle.
    let mut r = raster();
    r.topology = vk::PrimitiveTopology::TRIANGLE_FAN;
    assert_eq!(run(&vs, &USER, 3, &r), Ok((0, 0, 64, 64)));
}

/// A quad from the four user words (x0, x1, y0, y1): x picks x0 or x1 by the vertex id's bit 0, y by bit 1 (compares and selects).
fn user_quad_program() -> Vec<Vec<u32>> {
    vec![
        all_lanes(),
        vop2("v_and_b32", 0, k(1), 5),
        vop2("v_lshrrev_b32", 1, k(1), 5),
        vopc("v_cmp_lg_u32", k(0), 0),
        vop1("v_mov_b32", 7, 9),
        vop2("v_cndmask_b32", 2, 8, 7),
        vopc("v_cmp_lg_u32", k(0), 1),
        vop1("v_mov_b32", 7, 11),
        vop2("v_cndmask_b32", 3, 10, 7),
        vop1("v_mov_b32", 4, ONE),
        exp(12, [2, 3, 4, 4]),
        vec![ENDPGM],
    ]
}

fn words(x0: f32, x1: f32, y0: f32, y1: f32) -> [u32; 32] {
    let mut u = [0u32; 32];
    u[..4].copy_from_slice(&[x0.to_bits(), x1.to_bits(), y0.to_bits(), y1.to_bits()]);
    u
}

#[test]
fn an_interior_quad_with_fractional_edges_covers_the_pixels_inside_it() {
    let vs = vertex(&user_quad_program()).expect("a quad of user words");
    // ndc +-63/128 on a 64 wide viewport: 16.25 and 47.75, so pixels 17 to 46.
    let e = 63.0 / 128.0;
    let u = words(-e, e, -e, e);
    assert_eq!(run(&vs, &u, 4, &raster()), Ok((17, 17, 47, 47)));
    // Whole numbers: ndc -0.5 and 0.5 are 16 and 48.
    let u = words(-0.5, 0.5, -0.5, 0.5);
    assert_eq!(run(&vs, &u, 4, &raster()), Ok((16, 16, 48, 48)));
    // The same quad as a list of two triangles (vertex ids 0 1 2, then the program's ids 3 4 5 select again by bits): not the
    // rectangle (the ids repeat), so it is refused rather than guessed.
    let mut r = raster();
    r.topology = vk::PrimitiveTopology::TRIANGLE_LIST;
    assert!(run(&vs, &u, 6, &r).is_err());
}

#[test]
fn a_quad_with_an_inexact_corner_is_refused_and_a_triangle_needs_a_pixel_of_margin() {
    let vs = vertex(&user_quad_program()).expect("a quad of user words");
    // The edge at 48.0078125 has left every sample center on its original side.
    let u = words(-0.5, 0.5 + 2f32.powi(-12), -0.5, 0.5);
    assert_eq!(run(&vs, &u, 4, &raster()), Ok((16, 16, 48, 48)));
    let mut r = raster();
    r.scissor = (17, 17, 40, 40);
    assert_eq!(run(&vs, &u, 4, &r), Ok((17, 17, 40, 40)));
    // A displacement beyond half a grid step needs the general margin
    // on the uncertain right edge. The full draw cannot be inferred.
    let u = words(-0.5, 0.5 + 5.0 * 2f32.powi(-12), -0.5, 0.5);
    assert_eq!(run(&vs, &u, 4, &raster()), Err(name::SHAPE));
    r.scissor = (20, 20, 40, 40);
    assert_eq!(run(&vs, &u, 4, &r), Ok((20, 20, 40, 40)));
    r.scissor = (20, 20, 47, 40);
    assert_eq!(run(&vs, &u, 4, &r), Err(name::SHAPE));
    // The big triangle with a scale just over 4: its far vertices are off the grid, so its hypotenuse through the viewport
    // corner is not enough. A sub-scissor well inside the hypotenuse is proved.
    let vs = vertex(&triangle_program(0x4080_0001, ONE, ONE)).expect("the triangle");
    let mut r = raster();
    r.topology = vk::PrimitiveTopology::TRIANGLE_LIST;
    assert_eq!(run(&vs, &USER, 3, &r), Err(name::SHAPE));
    // (The viewport's own edges are the triangle's: a region touching them is not a pixel inside.)
    r.scissor = (4, 4, 16, 16);
    assert_eq!(run(&vs, &USER, 3, &r), Ok((4, 4, 16, 16)));
    r.scissor = (0, 0, 16, 16);
    assert_eq!(run(&vs, &USER, 3, &r), Err(name::SHAPE));
}

#[test]
fn draws_that_must_stay_unproven_do_stay_unproven() {
    let vs = quad();
    let tri = big_triangle();
    let one = |r: &Raster, vs: &VsPos, n: u32| run(vs, &USER, n, r);
    // w is not 1.
    let w2 = vertex(&triangle_program(SCALE_4, ONE, TWO)).unwrap();
    let mut list = raster();
    list.topology = vk::PrimitiveTopology::TRIANGLE_LIST;
    assert_eq!(one(&list, &w2, 3), Err(name::W));
    // z outside the clip volume: 2.0 over 0 <= z <= w, and -2.0 over -w <= z <= w.
    let z2 = vertex(&triangle_program(SCALE_4, TWO, ONE)).unwrap();
    assert_eq!(one(&list, &z2, 3), Err(name::CLIP_Z));
    let mut neg1 = list.clone();
    neg1.negative_one = true;
    assert_eq!(one(&neg1, &z2, 3), Err(name::CLIP_Z));
    // z = 1.0 is inside either volume.
    assert_eq!(one(&neg1, &tri, 3), Ok((0, 0, 64, 64)));
    // The quad is front facing under CCW (a > 0): culling the front faces culls it; culling the back faces keeps it.
    let mut r = raster();
    r.cull = vk::CullModeFlags::FRONT;
    assert_eq!(one(&r, &vs, 4), Err(name::CULL));
    r.cull = vk::CullModeFlags::BACK;
    assert_eq!(one(&r, &vs, 4), Ok((0, 0, 64, 64)));
    // The other winding turns them round.
    r.front = vk::FrontFace::CLOCKWISE;
    assert_eq!(one(&r, &vs, 4), Err(name::CULL));
    // Lines, discard, alpha to coverage, a logic op, a sample mask that drops a sample.
    for edit in [
        (|r: &mut Raster| r.polygon = vk::PolygonMode::LINE) as fn(&mut Raster),
        |r| r.discard = true,
        |r| r.alpha_to_coverage = true,
        |r| r.logic = true,
        |r| {
            r.samples = vk::SampleCountFlags::TYPE_4;
            r.sample_mask = [0b0111, 0];
        },
        |r| r.topology = vk::PrimitiveTopology::LINE_STRIP,
    ] {
        let mut r = raster();
        edit(&mut r);
        assert_eq!(one(&r, &vs, 4), Err(name::STATE));
    }
    // Four samples with every bit of the mask set are fine.
    let mut r = raster();
    r.samples = vk::SampleCountFlags::TYPE_4;
    r.sample_mask = [0b1111, 0];
    assert_eq!(one(&r, &vs, 4), Ok((0, 0, 64, 64)));
    // Three triangles (a strip of five), seven vertices, no vertex, no instance.
    assert_eq!(one(&raster(), &vs, 5), Err(name::PRIMS));
    assert_eq!(one(&raster(), &vs, 7), Err(name::DRAW_KIND));
    assert_eq!(one(&raster(), &vs, 2), Err(name::DRAW_KIND));
    assert_eq!(must_rect(&Draw { vs: &vs, user: &USER, first_vertex: 0, vertices: 4, instances: 0, raster: &raster(), kill_enable: false, mem: None }), Err(name::DRAW_KIND));
    // KILL_ENABLE.
    assert_eq!(must_rect(&Draw { vs: &vs, user: &USER, first_vertex: 0, vertices: 4, instances: 1, raster: &raster(), kill_enable: true, mem: None }), Err(name::PS_KILL));
    // A viewport that holds no pixel of the scissor.
    let mut r = raster();
    r.scissor = (70, 70, 80, 80);
    assert_eq!(one(&r, &vs, 4), Err(name::SHAPE));
}

#[test]
fn a_triangle_that_does_not_cover_the_region_is_refused() {
    // The big triangle on a viewport twice the size of the region the scissor leaves: the triangle covers the viewport, so any
    // sub-rectangle is covered. Shrink the triangle instead: x, y in (-1, 1) only: scale 2 gives vertices (-1,-1), (1,-1), (-1,1).
    let half = vertex(&triangle_program(TWO_F, ONE, ONE)).unwrap();
    let mut r = raster();
    r.topology = vk::PrimitiveTopology::TRIANGLE_LIST;
    assert_eq!(run(&half, &USER, 3, &r), Err(name::SHAPE));
    // Its lower left half under the hypotenuse is inside: the corner (32, 32) of a 32 x 32 region is on the hypotenuse.
    r.scissor = (0, 0, 32, 32);
    assert_eq!(run(&half, &USER, 3, &r), Ok((0, 0, 32, 32)));
}

const TWO_F: u32 = 0x4000_0000;

#[test]
fn an_instance_id_a_scalar_load_an_unknown_op_and_a_missing_exec_refuse_the_position_by_name() {
    // The position from the instance id (VGPR 8).
    let by_instance = vertex(&[all_lanes(), vop1("v_cvt_f32_u32", 2, v(8)), vop1("v_mov_b32", 3, v(2)), vop1("v_mov_b32", 4, ONE), exp(12, [2, 3, 4, 4]), vec![ENDPGM]]);
    assert_eq!(by_instance, Err(name::VS_INSTANCE));
    // From a scalar load.
    let loaded = vertex(&[all_lanes(), s_load(10, 8), vop1("v_mov_b32", 2, 10), vop1("v_mov_b32", 3, 11), vop1("v_mov_b32", 4, ONE), exp(12, [2, 3, 4, 4]), vec![ENDPGM]]);
    assert_eq!(loaded, Err(name::VS_LOAD));
    // From an op with no rule.
    let unknown = vertex(&[all_lanes(), vop1("v_cvt_f32_u32", 0, v(5)), vop1("v_rcp_f32", 2, v(0)), vop1("v_mov_b32", 3, v(0)), vop1("v_mov_b32", 4, ONE), exp(12, [2, 3, 4, 4]), vec![ENDPGM]]);
    assert_eq!(unknown, Err("cover_vs_op:v_rcp_f32"));
    // EXEC never set: the vector writes are under a mask nothing is known of.
    let no_exec = vertex(&quad_program()[1..]);
    assert_eq!(no_exec, Err(name::VS_EXEC));
    // EXEC set by something the walk cannot read.
    let moved = vertex(&[sop1("s_mov_b64", 126, 104)].into_iter().chain(quad_program()[1..].iter().cloned()).collect::<Vec<_>>());
    assert_eq!(moved, Err(name::VS_EXEC));
    // No position export at all, and two.
    assert_eq!(vertex(&[all_lanes(), vec![ENDPGM]]), Err(name::VS_NO_POS));
    let mut twice = quad_program();
    let at = twice.len() - 1;
    twice.insert(at, exp(12, [2, 3, 4, 4]));
    assert_eq!(vertex(&twice), Err(name::VS_EXPORT));
    // A branch the walk cannot show is not taken.
    let mut branchy = quad_program();
    branchy.insert(1, sopp("s_cbranch_scc0", 1));
    assert_eq!(vertex(&branchy), Err(name::VS_BRANCH));
    // A forward execz with EXEC every lane is not taken: the program is straight line.
    let mut execz = quad_program();
    execz.insert(1, sopp("s_cbranch_execz", 1));
    assert!(vertex(&execz).is_ok());
}

#[test]
fn the_ngg_prologue_sets_exec_from_the_wave_info_and_the_position_follows() {
    // s_bfe_u32 vcc_hi, s3, 0x80008 ; s_and_b32 s0, s3, 0xff ; s_lshl_b32 vcc_lo, vcc_hi, 12 ; s_or_b32 m0, s0, vcc_lo ;
    // s_sub_i32 vcc_lo, 64, vcc_hi ; s_lshr_b64 exec, -1, vcc_lo ; s_sub_i32 vcc_lo, 64, s0 ; s_lshr_b64 exec, -1, vcc_lo.
    let prologue = vec![
        sopp("s_inst_prefetch", 2),
        sop2_lit("s_bfe_u32", 107, 3, 0x80008),
        sop2_lit("s_and_b32", 0, 3, 0xff),
        sop2("s_lshl_b32", 106, 107, k(12)),
        sop2("s_or_b32", 124, 0, 106),
        sopp("s_nop", 0),
        // sendmsg(MSG_GS_ALLOC_REQ): message 9 (RDNA 2 ISA 12.5.1), the one message the NGG stage may send here.
        sopp("s_sendmsg", 9),
        sop2("s_sub_i32", 106, k(64), 107),
        sop2("s_lshr_b64", 126, 193, 106),
        exp(20, [0, 255, 255, 255]),
        sop2("s_sub_i32", 106, k(64), 0),
        sopp("s_waitcnt", 0),
        sop2("s_lshr_b64", 126, 193, 106),
    ];
    let mut p = quad_program();
    p[0] = prologue.into_iter().flatten().collect();
    let vs = vertex(&p).expect("the title's vertex program");
    assert_eq!(run(&vs, &USER, 4, &raster()), Ok((0, 0, 64, 64)));
    // A thread count short of the wave (s_lshr_b64 by 1: the top lane is off) is not every lane.
    let mut p = quad_program();
    p[0] = sop2("s_lshr_b64", 126, 193, k(1));
    assert_eq!(vertex(&p), Err(name::VS_EXEC));
}

#[test]
fn eval_follows_the_ops_and_flags_what_it_rounded() {
    // v2 = float(id) * 0.1 + <an inline integer constant>: an inline integer is a denormal as a float operand, which is not followed.
    let tenth = 0.1f32.to_bits();
    let mut w = vop3("v_fma_f32", 2, v(0), 255, k(1));
    w.push(tenth);
    let vs = vertex(&[all_lanes(), vop1("v_cvt_f32_u32", 0, v(5)), w, vop1("v_mov_b32", 3, v(2)), vop1("v_mov_b32", 4, ONE), exp(12, [2, 3, 4, 4]), vec![ENDPGM]]);
    assert_eq!(vs, Err(name::VS_OPERAND));
    // v2 = float(id) * 0.1 + 0.5: not exact for every vertex, with an error bound where it rounded.
    let mut w = vop3("v_fma_f32", 2, v(0), 255, HALF);
    w.push(tenth);
    let vs = vertex(&[all_lanes(), vop1("v_cvt_f32_u32", 0, v(5)), w, vop1("v_mov_b32", 4, ONE), exp(12, [2, 2, 4, 4]), vec![ENDPGM]]).unwrap();
    let p = vs.eval(3, &USER).unwrap();
    assert_eq!(f32::from_bits(p[0].bits), 3.0f32.mul_add(0.1, 0.5));
    assert!(p[0].err > 0.0, "an inexact result carries an error bound");
    let p = vs.eval(0, &USER).unwrap();
    assert_eq!(f32::from_bits(p[0].bits), 0.5);
    assert_eq!(p[0].err, 0.0, "an exact result carries none");
}

/// The pixel programs.
fn pixel(parts: &[Vec<u32>]) -> Result<(), &'static str> {
    prove_pixel(&insts(parts)).map(|_| ())
}

fn colour() -> Vec<Vec<u32>> {
    vec![vop1("v_mov_b32", 0, ONE), exp(0, [0, 0, 0, 0]), vec![ENDPGM]]
}

// Reduced from the shared RGB pass. Keep the two saved pairs, the actual compare,
// branch to the first restore, successive restores and packed valid-mask export.
fn rgb_skip(body: &[Vec<u32>]) -> Vec<Vec<u32>> {
    let mut code = vec![
        sop1("s_mov_b64", 26, 126),
        sop1("s_mov_b64", 24, 126),
        vopc("v_cmpx_lt_f32", k(0), 0),
        sopp("s_cbranch_execz", body.iter().map(|part| part.len() as u32).sum()),
    ];
    code.extend_from_slice(body);
    code.extend([
        sop1("s_mov_b64", 126, 24),
        vop2("v_cvt_pkrtz_f16_f32", 0, v(0), 1),
        sop1("s_mov_b64", 126, 26),
        vec![0xf800_1c0f, 0x0000_0100],
        vec![ENDPGM],
    ]);
    code
}

#[test]
fn pixel_exec_restore_proves_the_rgb_export_after_both_paths_rejoin() {
    // Recorded scalar load widths and destinations, including x16 directly above the outer pair.
    let body = [
        vec![0xf40c_000a, 0xfa00_0370],
        sopp("s_waitcnt", 0xc07f),
        vec![0xf09c_0208, 0x0080_0d0b],
        vec![0xf410_070a, 0xfa00_03b0],
        vec![0xf400_1a8a, 0xfa00_0014],
        sopp("s_waitcnt", 0xc07f),
        vec![0x101a_1cf9, 0x0606_260d],
    ];
    let program = insts(&rgb_skip(&body));
    assert_eq!(program[3].branch_target(), Some(program[4 + body.len()].pc));
    let proved = prove_pixel(&program).unwrap();
    assert!(proved.covers_color(0, 4, 7, 7));
    assert!(!proved.covers_color(0, 4, 7, 15));
    assert_eq!(pixel(&rgb_skip(&[sop1("s_mov_b32", 23, k(0))])), Ok(()));
}

#[test]
fn pixel_exec_restore_requires_intact_pairs_on_both_paths() {
    let mut sdwa = vopc("v_cmp_lt_f32", 249, 0);
    sdwa.push(0x0606_9800); // SD = 1, SDST = s24
    for op in [
        sop1("s_mov_b32", 24, k(0)),
        sop1("s_mov_b32", 25, k(0)),
        sop1("s_mov_b32", 27, k(0)),
        sop1("s_mov_b64", 24, 126), // A new copy from narrowed EXEC cannot count.
        sop1("s_movreld_b32", 0, k(0)),
        vec![0xf410_040a, 0xfa00_03b0], // s[16:31]
        vop1("v_readfirstlane_b32", 25, v(0)),
        vop3("v_add_co_u32_e64", 26 << 8, v(0), v(1), 0),
        sdwa,
    ] {
        assert_eq!(pixel(&rgb_skip(std::slice::from_ref(&op))), Err(name::PS_EXEC), "{op:x?}");
    }
    let mut program = rgb_skip(&[s_load(0, 20)]);
    program[1] = sopp("s_nop", 0); // Inner save missing.
    assert_eq!(pixel(&program), Err(name::PS_EXEC));
    let mut program = rgb_skip(&[s_load(0, 20)]);
    program.insert(2, sop1("s_mov_b32", 25, k(0))); // Clobber before CMPX.
    assert_eq!(pixel(&program), Err(name::PS_EXEC));
}

#[test]
fn pixel_exec_restore_refuses_partial_exports_kills_and_escapes() {
    for op in [
        exp(0, [0; 4]),
        exp(8, [0; 4]),
        sopp("s_setkill", 1),
        sopp("s_cbranch_execz", 2),
        sopp("s_branch", 1),
        sop1("s_setpc_b64", 0, 0),
        sop1("s_mov_b32", 126, k(0)),
        vopc("v_cmpx_lt_f32", k(0), 0),
        vec![ENDPGM],
    ] {
        assert_eq!(pixel(&rgb_skip(std::slice::from_ref(&op))), Err(name::PS_EXEC), "{op:x?}");
    }
    let program = rgb_skip(&[s_load(0, 20)]);
    for offset in [1, 3, 0xffff, 0x7fff] { // Mid-load, past restore, self, outside the program.
        let mut bad = program.clone();
        bad[3] = sopp("s_cbranch_execz", offset);
        assert_eq!(pixel(&bad), Err(name::PS_EXEC));
    }
    for restore in [sopp("s_nop", 0), sop2("s_and_b64", 126, 126, 24), sop1("s_mov_b32", 126, 24)] {
        let mut bad = program.clone();
        bad[5] = restore;
        assert_eq!(pixel(&bad), Err(name::PS_EXEC));
    }
}

#[test]
fn a_pixel_program_whose_exports_run_on_every_live_lane_is_proved() {
    assert_eq!(pixel(&colour()), Ok(()));
    // The wave quad mode set-up and its restore.
    let wqm = vec![
        sop1("s_mov_b64", 20, 126),
        sop1("s_wqm_b64", 126, 126),
        vop1("v_mov_b32", 0, ONE),
        sop2("s_and_b64", 126, 126, 20),
        exp(0, [0, 0, 0, 0]),
        vec![ENDPGM],
    ];
    assert_eq!(pixel(&wqm), Ok(()));
    // A forward s_cbranch_execz.
    let mut p = colour();
    p.insert(0, sopp("s_cbranch_execz", 1));
    p.insert(1, vop1("v_mov_b32", 1, ONE));
    assert_eq!(pixel(&p), Ok(()));
}

#[test]
fn a_pixel_program_that_can_drop_a_lane_before_an_export_is_refused() {
    // v_cmpx narrows EXEC; s_and_saveexec too; a restore from a copy that was overwritten; a write of EXEC from a register.
    let cmpx = vec![vop1("v_mov_b32", 0, ONE), vopc("v_cmpx_lt_f32", k(0), 0), exp(0, [0, 0, 0, 0]), vec![ENDPGM]];
    assert_eq!(pixel(&cmpx), Err(name::PS_EXEC));
    let saveexec = vec![sop1("s_and_saveexec_b64", 20, 106), exp(0, [0, 0, 0, 0]), vec![ENDPGM]];
    assert_eq!(pixel(&saveexec), Err(name::PS_EXEC));
    let overwritten = vec![
        sop1("s_mov_b64", 20, 126),
        sop1("s_wqm_b64", 126, 126),
        sop2("s_and_b64", 22, 106, 106),
        sop2("s_and_b64", 20, 106, 106),
        sop2("s_and_b64", 126, 126, 20),
        exp(0, [0, 0, 0, 0]),
        vec![ENDPGM],
    ];
    assert_eq!(pixel(&overwritten), Err(name::PS_EXEC));
    let moved = vec![sop1("s_mov_b64", 126, 106), exp(0, [0, 0, 0, 0]), vec![ENDPGM]];
    assert_eq!(pixel(&moved), Err(name::PS_EXEC));
    // A branch that is not a forward execz (a data dependent one skips an export), and a backward one.
    let scc = vec![sopp("s_cbranch_scc0", 1), exp(0, [0, 0, 0, 0]), vec![ENDPGM]];
    assert_eq!(pixel(&scc), Err(name::PS_BRANCH));
    let back = vec![vop1("v_mov_b32", 0, ONE), sopp("s_cbranch_execz", 0xFFFF), exp(0, [0, 0, 0, 0]), vec![ENDPGM]];
    assert_eq!(pixel(&back), Err(name::PS_BRANCH));
    // Code after an s_endpgm that is not padding (a branch target beyond the first end keeps the decoder going past it).
    let after = vec![sopp("s_cbranch_execz", 3), vec![ENDPGM], vop1("v_mov_b32", 0, ONE), exp(0, [0, 0, 0, 0]), vec![ENDPGM]];
    assert_eq!(pixel(&after), Err(name::PS_BRANCH));
}

#[test]
fn covpairs_color_export_and_write_masks_have_to_cover_every_format_channel() {
    use super::super::draw;
    let formats = [vk::Format::R16_SFLOAT, vk::Format::R16G16_SFLOAT, vk::Format::B10G11R11_UFLOAT_PACK32, vk::Format::R16G16B16A16_SFLOAT];
    for packed in [false, true] {
        for en in 0..16 {
            let mut export = exp(0, [0; 4]);
            export[0] = (export[0] & !0xF) | en | (u32::from(packed) << 10);
            let proof = prove_pixel(&insts(&[export, vec![ENDPGM]])).unwrap();
            for (format, &channels) in formats.iter().zip(&[1u8, 3, 7, 15]) {
                assert_eq!(draw::reads::format_channels(*format), channels);
                for col in 0..16u8 {
                    let expected = match (packed, col) {
                        (false, 1) => 1,
                        (false, 2) => 3,
                        (false, 3) => 9,
                        (false, 9) => 15,
                        (true, 4..=8) if matches!(en, 3 | 12 | 15) => 15,
                        _ => 0,
                    } & en as u8;
                    for enabled in 0..16 {
                        assert_eq!(proof.covers_color(0, col, enabled, channels), expected & enabled & channels == channels,
                            "COMPR={packed} EN={en:#x} COL_FORMAT={col} WRITE_MASK={enabled:#x} {format:?}");
                        assert!(!proof.covers_color(1, col, enabled, channels), "missing MRT 1 EXP");
                    }
                }
            }
        }
    }
    let mut rg = exp(0, [0; 4]);
    rg[0] = (rg[0] & !0xF) | 3 | (1 << 10);
    let mut ba = rg.clone();
    ba[0] = (ba[0] & !0xF) | 12;
    assert!(!prove_pixel(&insts(&[rg, ba, vec![ENDPGM]])).unwrap().covers_color(0, 4, 15, 15), "separate EXP instructions are vector stores");
    let complete = insts(&[exp(0, [0; 4]), vec![ENDPGM]]);
    assert!(prove_pixel(&complete[..complete.len() - 1]).is_err(), "the export must have a complete instruction walk");
}

/// `export_enable_empty_color_no_write`: an export with no enabled channel stores nothing to its slot, so it neither proves coverage of
/// the slot nor takes away what an earlier real export proved; a real export is unchanged.
#[test]
fn covpairs_a_no_write_export_leaves_the_value_an_earlier_export_proved() {
    let with = |en: u32, packed: bool| {
        let mut export = exp(0, [0; 4]);
        export[0] = (export[0] & !0xF) | en | (u32::from(packed) << 10);
        export
    };
    for packed in [false, true] {
        let (full, col) = if packed { (15, 4) } else { (15, 9) };
        let real = prove_pixel(&insts(&[with(full, packed), vec![ENDPGM]])).unwrap();
        assert!(real.covers_color(0, col, 15, 15));
        // A no-write export after the real one (and before it) leaves the proof as it was.
        let after = prove_pixel(&insts(&[with(full, packed), with(0, packed), vec![ENDPGM]])).unwrap();
        let before = prove_pixel(&insts(&[with(0, packed), with(full, packed), vec![ENDPGM]])).unwrap();
        assert_eq!(after, real, "COMPR={packed}");
        assert_eq!(before, real, "COMPR={packed}");
        // Alone it proves nothing.
        let alone = prove_pixel(&insts(&[with(0, packed), vec![ENDPGM]])).unwrap();
        assert!((0..16u8).all(|c| !alone.covers_color(0, c, 15, 1)), "COMPR={packed}");
    }
}

#[test]
fn covpairs_every_raster_sample_must_be_enabled() {
    let vs = quad();
    for count in [1u32, 2, 4, 8, 16, 32, 64] {
        let mut r = raster();
        r.samples = vk::SampleCountFlags::from_raw(count);
        r.sample_mask = [!0, !0];
        assert_eq!(run(&vs, &USER, 4, &r), Ok((0, 0, 64, 64)));
        for sample in 0..count {
            r.sample_mask[(sample / 32) as usize] ^= 1u32 << (sample % 32);
            assert_eq!(run(&vs, &USER, 4, &r), Err(name::STATE), "sample {sample} of {count}");
            r.sample_mask = [!0, !0];
        }
    }
    let mut r = raster();
    r.samples = vk::SampleCountFlags::from_raw(3);
    assert_eq!(run(&vs, &USER, 4, &r), Err(name::STATE));
}

// ---------------------------------------------------------------------------------------------
// The typed buffer fetch of the position (strict replay)
// ---------------------------------------------------------------------------------------------

/// `buffer_load_format_<n> v[vdata..], v[vaddr], s[srsrc..srsrc+3], <soffset> idxen/offen offset:<offset>` (MUBUF, RDNA 2 ISA 8.1.2
/// microcode: OFFSET 11:0, OFFEN 12, IDXEN 13, OP 25:18; word 1: VADDR 7:0, VDATA 15:8, SRSRC 20:16, TFE 23, SOFFSET 31:24).
fn mubuf(name: &str, vdata: u32, vaddr: u32, srsrc: u32, soffset: u32, idxen: bool, offen: bool, offset: u32) -> Vec<u32> {
    vec![0xE000_0000 | (op(MUBUF, name) << 18) | (u32::from(idxen) << 13) | (u32::from(offen) << 12) | offset, vaddr | (vdata << 8) | ((srsrc / 4) << 16) | (soffset << 24)]
}

/// `tbuffer_load_format_<n>` (MTBUF: FORMAT 25:19, OP 18:16 and word 1 bit 21 for the fourth opcode bit), with IDXEN.
fn mtbuf(name: &str, vdata: u32, vaddr: u32, srsrc: u32, soffset: u32, format: u32) -> Vec<u32> {
    let o = op(MTBUF, name);
    vec![0xE800_0000 | (format << 19) | ((o & 7) << 16) | (1 << 13), vaddr | (vdata << 8) | ((srsrc / 4) << 16) | ((o >> 3) << 21) | (soffset << 24)]
}

/// A V#: base, stride, number of records, destination selects, format (RDNA 2 ISA Table 37: base 47:0, stride 61:48, NUM_RECORDS 95:64,
/// DST_SEL 107:96 as four 3 bit fields, FORMAT 114:108, OOB_SELECT 125:124), with OOB_SELECT 0 (a structured buffer: NUM_RECORDS counts records).
fn vsharp(base: u64, stride: u32, records: u32, dst_sel: u32, format: u32) -> [u32; 4] {
    vsharp_oob(base, stride, records, dst_sel, format, 0)
}

fn vsharp_oob(base: u64, stride: u32, records: u32, dst_sel: u32, format: u32, oob: u32) -> [u32; 4] {
    [base as u32, (base >> 32) as u32 | (stride << 16), records, dst_sel | (format << 12) | (oob << 28)]
}

/// The identity x, y, z and 1 (selects 4, 5, 6 and 1).
const XYZ1: u32 = 4 | (5 << 3) | (6 << 6) | (1 << 9);
const BASE: u64 = 0x10_0000_0000;

fn user_of(v: [u32; 4]) -> [u32; 32] {
    let mut u = [0u32; 32];
    u[..4].copy_from_slice(&v);
    u
}

/// A save's memory: one region, with a switch for "a command wrote it".
struct Mem {
    base: u64,
    data: Vec<u8>,
    written: bool,
    reads: std::cell::Cell<u32>,
}

impl Mem {
    fn floats(base: u64, f: &[f32]) -> Mem {
        Mem { base, data: f.iter().flat_map(|x| x.to_le_bytes()).collect(), written: false, reads: Default::default() }
    }

    fn bytes(base: u64, data: Vec<u8>) -> Mem {
        Mem { base, data, written: false, reads: Default::default() }
    }
}

impl FetchMem for Mem {
    fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), &'static str> {
        self.reads.set(self.reads.get() + 1);
        let at = addr.checked_sub(self.base).ok_or(name::VS_LOAD)? as usize;
        if self.written || at + out.len() > self.data.len() {
            return Err(name::VS_LOAD);
        }
        out.copy_from_slice(&self.data[at..at + out.len()]);
        Ok(())
    }
}

/// The four corners (x, y, z), as a strip: (x0, y0), (x1, y0), (x0, y1), (x1, y1).
fn corners(x0: f32, x1: f32, y0: f32, y1: f32) -> Vec<f32> {
    vec![x0, y0, 0.0, x1, y0, 0.0, x0, y1, 0.0, x1, y1, 0.0]
}

/// A program that fetches into v0.. with `load`, then w = 1.0, as the title's quads fetch.
fn fetch_quad(load: Vec<u32>) -> Vec<Vec<u32>> {
    vec![all_lanes(), load, vop1("v_mov_b32", 3, ONE), exp(12, [0, 1, 2, 3]), vec![ENDPGM]]
}

pub(in crate::gpu::native_frame) fn fetch_vs() -> VsPos {
    vertex(&fetch_quad(mubuf("buffer_load_format_xyz", 0, 5, 8, k(0), true, false, 0))).expect("a fetched position")
}

fn screen() -> Raster {
    let mut r = raster();
    r.viewport = [0.0, 0.0, 1920.0, 540.0];
    r.scissor = (0, 0, 1920, 540);
    r.target = (1920, 540);
    r
}

fn run_mem(vs: &VsPos, user: &[u32; 32], mem: &dyn FetchMem, r: &Raster) -> Result<Rect, &'static str> {
    must_rect(&Draw { vs, user, first_vertex: 0, vertices: 4, instances: 1, raster: r, kill_enable: false, mem: Some(mem) })
}

#[test]
fn a_quad_fetched_from_a_float_buffer_covers_what_its_corners_cover() {
    let vs = fetch_vs();
    let user = user_of(vsharp(BASE, 12, 4, XYZ1, 74));
    let full = Mem::floats(BASE, &corners(-1.0, 1.0, -1.0, 1.0));
    assert_eq!(run_mem(&vs, &user, &full, &screen()), Ok((0, 0, 1920, 540)));
    // One 12 byte read of the save for each of the four vertices (not one for each component).
    assert_eq!(full.reads.get(), 4);
    // Half the width: x from -1 to 0.
    let half = Mem::floats(BASE, &corners(-1.0, 0.0, -1.0, 1.0));
    assert_eq!(run_mem(&vs, &user, &half, &screen()), Ok((0, 0, 960, 540)));
    // Half the height, and a scissor cuts it as for any quad.
    let low = Mem::floats(BASE, &corners(-1.0, 1.0, 0.0, 1.0));
    assert_eq!(run_mem(&vs, &user, &low, &screen()), Ok((0, 270, 1920, 540)));
    let mut r = screen();
    r.scissor = (100, 0, 200, 540);
    assert_eq!(run_mem(&vs, &user, &full, &r), Ok((100, 0, 200, 540)));
}

/// A rectangle as the list of two triangles (a b c) and (a c d): the diagonal is fetched twice, x and y are ndc, z is 0.
fn rect_list(x0: f32, x1: f32, y0: f32, y1: f32) -> Vec<f32> {
    let (a, b, c, d) = ((x0, y0), (x1, y0), (x1, y1), (x0, y1));
    [a, b, c, a, c, d].iter().flat_map(|&(x, y)| [x, y, 0.0]).collect()
}

fn list_draw<'a>(vs: &'a VsPos, user: &'a [u32; 32], mem: &'a dyn FetchMem, r: &'a Raster) -> Draw<'a> {
    Draw { vs, user, first_vertex: 0, vertices: 6, instances: 1, raster: r, kill_enable: false, mem: Some(mem) }
}

fn run_list(floats: &[f32]) -> Result<Rect, &'static str> {
    let mut r = screen();
    r.topology = vk::PrimitiveTopology::TRIANGLE_LIST;
    let user = user_of(vsharp(BASE, 12, 6, XYZ1, 74));
    let mem = Mem::floats(BASE, floats);
    must_rect(&list_draw(&fetch_vs(), &user, &mem, &r))
}

fn reach_list(floats: &[f32], r: &Raster) -> Result<(Rect, bool), &'static str> {
    let user = user_of(vsharp(BASE, 12, 6, XYZ1, 74));
    let mem = Mem::floats(BASE, floats);
    must_rect_reach(&list_draw(&fetch_vs(), &user, &mem, r))
}

#[test]
fn an_inexact_quad_that_holds_the_region_reaches_only_the_scissor_and_the_whole_pixel_viewport() {
    let mut r = screen();
    r.topology = vk::PrimitiveTopology::TRIANGLE_LIST;
    // Off-grid corners well outside the target: the quad is the inexact path's, the region is the scissor and nothing lies beyond it.
    let wide = rect_list(-1.01, 1.01, -1.05, 1.05);
    assert_eq!(reach_list(&wide, &r), Ok(((0, 0, 1920, 540), true)));
    r.scissor = (0, 0, 515, 73);
    assert_eq!(reach_list(&wide, &r), Ok(((0, 0, 515, 73), true)));
    // A viewport edge inside a pixel: the region drops the partial pixel, the reach keeps it, so the cover is not exact.
    let mut r = screen();
    r.topology = vk::PrimitiveTopology::TRIANGLE_LIST;
    r.viewport = [0.5, 0.0, 1919.0, 540.0];
    assert_eq!(reach_list(&wide, &r), Ok(((1, 0, 1919, 540), false)));
    // A quad that does not hold the region has no cover and so no reach.
    let mut r = screen();
    r.topology = vk::PrimitiveTopology::TRIANGLE_LIST;
    assert_eq!(reach_list(&rect_list(-1.01, 0.99, -1.05, 1.05), &r), Err(name::SHAPE));
}

#[test]
fn two_fetched_triangles_with_off_grid_corners_cover_a_region_that_is_well_inside_their_quad() {
    // ndc -1.01 and 1.01 are -9.6 and 1929.6 pixels (off the 1/16 grid) and -1.05 and 1.05 are -13.5 and 553.5: every corner of the target
    // is more than 9 pixels inside the quad.
    assert_eq!(run_list(&rect_list(-1.01, 1.01, -1.05, 1.05)), Ok((0, 0, 1920, 540)));
    // The exact rectangle as the same list is still the exact path's.
    assert_eq!(run_list(&rect_list(-1.0, 1.0, -1.0, 1.0)), Ok((0, 0, 1920, 540)));
}

#[test]
fn a_fullscreen_rectangle_with_one_exact_axis_keeps_its_exact_edges_and_the_margin_on_the_other() {
    // x = -1 and 1 are the pixels 0 and 1920 (exact); y = -1.05 and 1.05 are -13.5 and 553.5 (off the 1/16 grid). The left and right edges are
    // exact lines through the target's corners; only the top and bottom edges need the margin, and they have 13.5 pixels.
    assert_eq!(run_list(&rect_list(-1.0, 1.0, -1.05, 1.05)), Ok((0, 0, 1920, 540)));
    // The same as the strip of the title's quads.
    let user = user_of(vsharp(BASE, 12, 4, XYZ1, 74));
    let mem = Mem::floats(BASE, &corners(-1.0, 1.0, -1.05, 1.05));
    assert_eq!(run_mem(&fetch_vs(), &user, &mem, &screen()), Ok((0, 0, 1920, 540)));
    // The inexact axis keeps its margin: 1 pixel and three bounds of 0.0625 along the 1920 pixel edge are 1.19 pixels. y = -1.0046 is 1.24 out,
    // -1.0042 is 1.13 and -1.0018 is 0.49: those are refused.
    assert_eq!(run_list(&rect_list(-1.0, 1.0, -1.0046, 1.0046)), Ok((0, 0, 1920, 540)));
    assert_eq!(run_list(&rect_list(-1.0, 1.0, -1.0042, 1.0042)), Err(name::SHAPE));
    assert_eq!(run_list(&rect_list(-1.0, 1.0, -1.0018, 1.0018)), Err(name::SHAPE));
    // An exact side inside the region is not one the target is inside: x = 0.5 is the pixel 1440.
    assert_eq!(run_list(&rect_list(-1.0, 0.5, -1.05, 1.05)), Err(name::SHAPE));
    // The repeated diagonal corner one ulp off its twin is not proved to be the same corner.
    let mut f = rect_list(-1.0, 1.0, -1.05, 1.05);
    f[12] = f32::from_bits(f[12].to_bits() + 1);
    assert_eq!(run_list(&f), Err(name::QUAD_INEXACT));
    // With both axes inexact the old margin holds: the corner on or just inside the side is not a pixel inside.
    assert_eq!(run_list(&rect_list(-1.0001, 1.0001, -1.05, 1.05)), Err(name::SHAPE));
}

#[test]
fn single_sample_rounding_covers_only_the_axis_aligned_pixel_centers() {
    let mut r = screen();
    r.viewport = [0.0, 2160.0, 3840.0, -2160.0];
    r.scissor = (0, 0, 3840, 2160);
    r.target = (3840, 2160);
    let user = user_of(vsharp(BASE, 12, 4, XYZ1, 74));
    let x1 = f32::from_bits(0x3f800001);
    let y1 = f32::from_bits(0xbf7fffff);
    let strip = Mem::floats(BASE, &corners(-1.0, x1, 1.0, y1));
    assert_eq!(run_mem(&fetch_vs(), &user, &strip, &r), Ok(r.scissor));
    r.samples = vk::SampleCountFlags::TYPE_4;
    assert_eq!(run_mem(&fetch_vs(), &user, &strip, &r), Err(name::SHAPE));
    let mut r = screen();
    r.viewport = [0.0, 540.0, 1920.0, -540.0];
    r.topology = vk::PrimitiveTopology::TRIANGLE_LIST;
    let user = user_of(vsharp(BASE, 12, 6, XYZ1, 74));
    let vs = fetch_vs();
    let check = |v: &[f32]| {
        let mem = Mem::floats(BASE, v);
        must_rect(&list_draw(&vs, &user, &mem, &r))
    };
    let mut list = rect_list(-1.0, f32::from_bits(0xbf091111), f32::from_bits(0x3f2314dc), 1.0);
    assert_eq!(check(&list), Ok((0, 0, 446, 98)));
    list[12] = f32::from_bits(list[12].to_bits() + 1);
    assert!(check(&list).is_err(), "the diagonal must still agree exactly");
    assert!(check(&rect_list(-1.0, 0.9995, -1.0, 1.0)).is_err(), "uncertain center coverage");
}

#[test]
fn an_inexact_quad_is_refused_for_a_thin_margin_a_short_side_an_unproved_diagonal_or_no_quad() {
    // The left edge is at -0.4992 pixels: the target's corner is inside by half a pixel, less than the pixel of margin.
    assert_eq!(run_list(&rect_list(-1.000_52, 1.01, -1.05, 1.05)), Err(name::SHAPE));
    // Short on the right (1910.4) and at the top (513).
    assert_eq!(run_list(&rect_list(-1.01, 0.99, -1.05, 1.05)), Err(name::SHAPE));
    assert_eq!(run_list(&rect_list(-1.01, 1.01, -1.05, 0.9)), Err(name::SHAPE));
    // The second copy of a diagonal corner is one ulp away: the triangles are not proved to share the edge.
    let mut f = rect_list(-1.01, 1.01, -1.05, 1.05);
    f[12] = f32::from_bits(f[12].to_bits() + 1);
    assert_eq!(run_list(&f), Err(name::QUAD_INEXACT));
    // Two triangles on one side of their shared edge are not a convex quad.
    let pts = [(-1.01, -1.05), (1.01, -1.05), (1.01, 1.05), (-1.01, -1.05), (1.01, 1.05), (1.0, -0.5)];
    let f: Vec<f32> = pts.iter().flat_map(|&(x, y)| [x, y, 0.0]).collect();
    assert_eq!(run_list(&f), Err(name::SHAPE));
}

#[test]
fn a_refused_fetched_draw_keeps_its_coordinates_in_one_bounded_line_written_once_per_distinct_draw() {
    let mut r = screen();
    r.topology = vk::PrimitiveTopology::TRIANGLE_LIST;
    let user = user_of(vsharp(BASE, 12, 6, XYZ1, 74));
    let mem = Mem::floats(BASE, &rect_list(-1.01, 1.01, -1.05, 0.9));
    let vs = fetch_vs();
    let d = list_draw(&vs, &user, &mem, &r);
    let (mut rows, mut seen) = ([NO_ROW; 6], 0usize);
    assert_eq!(prove_rect(&d, &mut rows, &mut seen), Err(name::SHAPE));
    assert_eq!(seen, 6);
    assert_eq!(rows[1].ndc[0], 1.01f32.to_bits());
    assert!((rows[0].fb[0] - (960.0 * f64::from(-1.01f32) + 960.0)).abs() < 1e-9);
    let line = coords_line(name::SHAPE, &d, &rows[..seen]);
    assert!(line.contains("why=cover_shape") && line.contains("v5[") && !line.contains("v6["));
    assert!(line.len() < 2000);
    // A repeat of the last line is not written, and no more than the limit of distinct ones.
    let (count, last) = (AtomicUsize::new(0), AtomicU64::new(0));
    let key = coords_key(name::SHAPE, &d, &rows[..seen]);
    assert!(admit(&count, &last, key, 2));
    assert!(!admit(&count, &last, key, 2));
    assert!(admit(&count, &last, key + 2, 2));
    assert!(!admit(&count, &last, key + 4, 2));
}

#[test]
fn a_fetch_over_bytes_a_command_wrote_or_with_no_memory_stays_cover_vs_load() {
    let vs = fetch_vs();
    let user = user_of(vsharp(BASE, 12, 4, XYZ1, 74));
    let mut written = Mem::floats(BASE, &corners(-1.0, 1.0, -1.0, 1.0));
    written.written = true;
    assert_eq!(run_mem(&vs, &user, &written, &screen()), Err(name::VS_LOAD));
    // A draw without an eligible CPU byte source cannot prove a position fetch.
    let raster = screen();
    let d = Draw { vs: &vs, user: &user, first_vertex: 0, vertices: 4, instances: 1, raster: &raster, kill_enable: false, mem: None };
    assert_eq!(must_rect(&d), Err(name::VS_LOAD));
    assert_eq!(vs.eval(0, &user), Err(name::VS_LOAD));
    // Bytes outside the memory the walk holds.
    let far = user_of(vsharp(BASE + 0x1000, 12, 4, XYZ1, 74));
    let full = Mem::floats(BASE, &corners(-1.0, 1.0, -1.0, 1.0));
    assert_eq!(run_mem(&vs, &far, &full, &screen()), Err(name::VS_LOAD));
}

#[test]
fn a_constant_position_program_is_proved_as_before_with_or_without_memory() {
    let vs = quad();
    let raster = raster();
    let none = Draw { vs: &vs, user: &USER, first_vertex: 0, vertices: 4, instances: 1, raster: &raster, kill_enable: false, mem: None };
    assert_eq!(must_rect(&none), Ok((0, 0, 64, 64)));
    let mem = Mem::floats(BASE, &[]);
    let some = Draw { mem: Some(&mem), ..none };
    assert_eq!(must_rect(&some), Ok((0, 0, 64, 64)));
    assert_eq!(mem.reads.get(), 0, "no fetch, no read");
    // A load that is not the fetch form keeps its refusal.
    let scalar = vertex(&[all_lanes(), s_load(12, 8), vop1("v_mov_b32", 0, 12), exp(12, [0, 0, 0, 0]), vec![ENDPGM]]);
    assert_eq!(scalar, Err(name::VS_LOAD));
}

#[test]
fn the_format_a_fetch_names_is_followed_exactly_as_the_isa_defines_it_and_every_other_is_refused_by_name() {
    // The formats followed: whole bytes of 8, 16 or 32 bits and a number format the ISA gives a register for.
    let followed: Vec<u16> = (0u16..=182).filter(|&i| fetch_format(i).is_ok()).collect();
    let want: Vec<u16> = vec![
        1, 2, 5, 6, // 8: unorm, snorm, uint, sint
        7, 8, 11, 12, 13, // 16
        14, 15, 18, 19, // 8_8
        20, 21, 22, // 32
        23, 24, 27, 28, 29, // 16_16
        56, 57, 60, 61, // 8_8_8_8
        62, 63, 64, // 32_32
        65, 66, 69, 70, 71, // 16_16_16_16
        72, 73, 74, // 32_32_32
        75, 76, 77, // 32_32_32_32
    ];
    assert_eq!(followed, want);
    // The others, by their names: packed, scaled, sRGB, block compressed, special.
    for (id, n) in [(36u16, "10_11_11_FLOAT"), (3, "8_USCALED"), (4, "8_SSCALED"), (130, "8_8_8_8_SRGB"), (181, "BC7_UNORM"), (132, "5_9_9_9_FLOAT"), (133, "5_6_5_UNORM"), (141, "8_24_UNORM")] {
        assert_eq!(fetch_format(id), Err(format_refusal(n)), "format {id}");
        assert_eq!(fetch_format(id).unwrap_err(), format!("cover_vs_load_format:{n}"));
    }
    assert_eq!(fetch_format(0), Err("cover_vs_load_format:id0"));
    assert_eq!(fetch_format(100), Err("cover_vs_load_format:id100"));
    // Through a V#: the draw is refused by that name (an unsupported format in the V# of a MUBUF fetch).
    let vs = fetch_vs();
    let mem = Mem::floats(BASE, &corners(-1.0, 1.0, -1.0, 1.0));
    let user = user_of(vsharp(BASE, 12, 4, XYZ1, 36));
    assert_eq!(run_mem(&vs, &user, &mem, &screen()), Err("cover_vs_load_format:10_11_11_FLOAT"));
    let user = user_of(vsharp(BASE, 12, 4, XYZ1, 3));
    assert_eq!(run_mem(&vs, &user, &mem, &screen()), Err("cover_vs_load_format:8_USCALED"));
    // A format of the instruction (MTBUF) refuses the program's position at the proof.
    let t = vertex(&fetch_quad(mtbuf("tbuffer_load_format_xyz", 0, 5, 8, k(0), 36)));
    assert_eq!(t, Err("cover_vs_load_format:10_11_11_FLOAT"));
}

#[test]
fn a_tbuffer_fetch_takes_its_format_from_the_instruction_and_zeros_the_components_the_format_lacks() {
    let vs = vertex(&fetch_quad(mtbuf("tbuffer_load_format_xyz", 0, 5, 8, k(0), 74))).expect("a tbuffer fetch");
    // The V# format and destination selects are not used (a tbuffer's are the instruction's and the identity).
    let user = user_of(vsharp(BASE, 12, 4, 0, 0));
    let mem = Mem::floats(BASE, &corners(-1.0, 1.0, -1.0, 1.0));
    assert_eq!(run_mem(&vs, &user, &mem, &screen()), Ok((0, 0, 1920, 540)));
    // 32_32 (64) loaded as xyz: z is 0 by the identity selects ("XY00").
    let vs = vertex(&fetch_quad(mtbuf("tbuffer_load_format_xyz", 0, 5, 8, k(0), 64))).expect("a tbuffer fetch");
    let user = user_of(vsharp(BASE, 8, 4, 0, 0));
    let mem = Mem::floats(BASE, &[-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0]);
    assert_eq!(run_mem(&vs, &user, &mem, &screen()), Ok((0, 0, 1920, 540)));
    let p = vs.eval_with(3, &user, Some(&mem)).unwrap();
    assert_eq!([p[0].bits, p[1].bits, p[2].bits], [1.0f32.to_bits(), 1.0f32.to_bits(), 0]);
}

#[test]
fn a_mubuf_fetch_applies_the_destination_selects_of_the_v_sharp() {
    let vs = fetch_vs();
    let mem = Mem::floats(BASE, &[0.25, 0.5, 0.75, 0.25, 0.5, 0.75, 0.25, 0.5, 0.75, 0.25, 0.5, 0.75]);
    let eval = |dst_sel: u32| vs.eval_with(0, &user_of(vsharp(BASE, 12, 4, dst_sel, 74)), Some(&mem)).map(|p| p.map(|v| f32::from_bits(v.bits)));
    // R, G, B; swapped; a 0 and a 1 (a float format's 1 is 1.0); the same channel twice.
    assert_eq!(eval(XYZ1).map(|p| [p[0], p[1], p[2]]), Ok([0.25, 0.5, 0.75]));
    assert_eq!(eval(5 | (4 << 3) | (6 << 6)).map(|p| [p[0], p[1], p[2]]), Ok([0.5, 0.25, 0.75]));
    assert_eq!(eval(1 << 3 | (6 << 6)).map(|p| [p[0], p[1], p[2]]), Ok([0.0, 1.0, 0.75]));
    assert_eq!(eval(6 | (6 << 3) | (6 << 6)).map(|p| [p[0], p[1], p[2]]), Ok([0.75, 0.75, 0.75]));
    // A select the table does not define (2, 3) reads as the constant 1 (`dst_sel_2_and_3_read_one`: PAL SQ_SEL_N_BC_1, SQ_SEL_RESERVED_1), and the alpha
    // channel a 3 component format does not have is not followed.
    assert_eq!(eval(2).map(|p| [p[0], p[1], p[2]]), Ok([1.0, 0.0, 0.0]));
    assert_eq!(eval(3 | (5 << 3) | (6 << 6)).map(|p| [p[0], p[1], p[2]]), Ok([1.0, 0.5, 0.75]));
    assert_eq!(eval(7 | (5 << 3) | (6 << 6)), Err(name::VS_LOAD));
    // An integer format's 1 is the integer 1.
    let ints = Mem::bytes(BASE, vec![7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    let p = vs.eval_with(0, &user_of(vsharp(BASE, 12, 4, 4 | (1 << 3) | (0 << 6), 72)), Some(&ints)).unwrap();
    assert_eq!([p[0].bits, p[1].bits, p[2].bits], [7, 1, 0]);
}

#[test]
fn the_index_is_the_vertex_id_plus_or_minus_a_constant_and_no_other_form() {
    let mem = Mem::floats(BASE, &[9.0, 9.0, 9.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2]);
    let user = user_of(vsharp(BASE, 12, 5, XYZ1, 74));
    let at = |prog: Vec<Vec<u32>>, vid: u32| vertex(&prog).and_then(|vs| vs.eval_with(vid, &user, Some(&mem))).map(|p| f32::from_bits(p[0].bits));
    let load = |vaddr: u32| mubuf("buffer_load_format_xyz", 0, vaddr, 8, k(0), true, false, 0);
    let with = |pre: Vec<u32>, vaddr: u32| vec![all_lanes(), pre, load(vaddr), vop1("v_mov_b32", 3, ONE), exp(12, [0, 1, 2, 3]), vec![ENDPGM]];
    // The vertex id itself, plus a constant (either operand order), minus a constant.
    assert_eq!(at(fetch_quad(load(5)), 2), Ok(0.4));
    assert_eq!(at(with(vop2("v_add_u32", 7, k(1), 5), 7), 0), Ok(0.1));
    assert_eq!(at(with(vop2("v_add_u32", 7, k(2), 5), 7), 1), Ok(0.7));
    assert_eq!(at(with(vop2("v_subrev_u32", 7, k(1), 5), 7), 4), Ok(0.7));
    // Another form: the id doubled, a constant index, another register, an instance id.
    assert_eq!(at(with(vop2("v_lshlrev_b32", 7, k(1), 5), 7), 1), Err(name::VS_LOAD));
    assert_eq!(at(with(vop1("v_mov_b32", 7, k(1)), 7), 1), Err(name::VS_LOAD));
    assert_eq!(at(with(vop2("v_add_u32", 7, 8 + 256, 5), 7), 1), Err(name::VS_LOAD));
    assert_eq!(at(fetch_quad(load(8)), 1), Err(name::VS_LOAD));
    // A VGPR offset (the register after the index) that is a constant is added; one that is not a constant is another form.
    let offen = |off: Vec<u32>| vec![all_lanes(), off, mubuf("buffer_load_format_xyz", 0, 5, 8, k(0), true, true, 0), vop1("v_mov_b32", 3, ONE), exp(12, [0, 1, 2, 3]), vec![ENDPGM]];
    // (v5 is the vertex id: the offset register is v6.)
    assert_eq!(at(offen(vop1("v_mov_b32", 6, k(0))), 1), Ok(0.1));
    assert_eq!(at(offen(vop2("v_add_u32", 6, k(1), 5)), 1), Err(name::VS_LOAD));
    // A constant VGPR offset of 4 bytes into 16 byte records.
    let wide = Mem::floats(BASE, &[9.0, 9.0, 9.0, 9.0, 0.5, 0.6, 0.7, 0.8, 9.0, 9.0, 9.0, 9.0]);
    let user = user_of(vsharp(BASE, 16, 3, XYZ1, 74));
    let p = vertex(&offen(vop1("v_mov_b32", 6, k(4)))).and_then(|vs| vs.eval_with(1, &user, Some(&wide))).unwrap();
    assert_eq!([f32::from_bits(p[0].bits), f32::from_bits(p[2].bits)], [0.6, 0.8]);
    // The same offset into 12 byte records runs past the record.
    let user = user_of(vsharp(BASE, 12, 5, XYZ1, 74));
    assert_eq!(vertex(&offen(vop1("v_mov_b32", 6, k(4)))).and_then(|vs| vs.eval_with(1, &user, Some(&mem))), Err(name::VS_LOAD));
}

#[test]
fn the_access_must_be_in_range_aligned_and_of_a_plain_v_sharp() {
    let vs = fetch_vs();
    let mem = Mem::floats(BASE, &corners(-1.0, 1.0, -1.0, 1.0));
    let eval = |w: [u32; 4], vid: u32| vs.eval_with(vid, &user_of(w), Some(&mem)).map(|p| f32::from_bits(p[0].bits));
    let good = vsharp(BASE, 12, 4, XYZ1, 74);
    assert_eq!(eval(good, 3), Ok(1.0));
    // A raw buffer (OOB_SELECT 3, no swizzle): NUM_RECORDS counts bytes, the access ends inside them.
    assert_eq!(eval(vsharp_oob(BASE, 12, 48, XYZ1, 74, 3), 3), Ok(1.0));
    assert_eq!(eval(vsharp_oob(BASE, 12, 47, XYZ1, 74, 3), 3), Err(name::VS_LOAD));
    // The index at or past the number of records, and no records at all.
    assert_eq!(eval(vsharp(BASE, 12, 3, XYZ1, 74), 3), Err(name::VS_LOAD));
    assert_eq!(eval(vsharp(BASE, 12, 3, XYZ1, 74), 2), Ok(-1.0));
    assert_eq!(eval(vsharp(BASE, 12, 0, XYZ1, 74), 0), Err(name::VS_LOAD));
    // A record shorter than the 12 bytes moved.
    assert_eq!(eval(vsharp(BASE, 8, 4, XYZ1, 74), 0), Err(name::VS_LOAD));
    // Not dword aligned.
    assert_eq!(eval(vsharp(BASE + 2, 12, 4, XYZ1, 74), 0), Err(name::VS_LOAD));
    // A swizzled V# (word 1 bit 31) is read at its swizzled bytes (`a_swizzled_v_sharp_is_fetched_at_its_swizzled_bytes`): over the bytes of this
    // linear table (48 bytes) its dwords at 32 and 64 are not held.
    let mut w = good;
    w[1] |= 1 << 31;
    assert_eq!(eval(w, 0), Err(name::VS_LOAD));
    // One that adds the thread id (word 3 bit 23: the vertex has no lane here), a type that is not a buffer (bits 31:30), bits no source defines.
    let mut w = good;
    w[3] |= 1 << 23;
    assert_eq!(eval(w, 0), Err(name::VS_LOAD));
    for bit in [30, 31, 19, 20, 25] {
        let mut w = good;
        w[3] |= 1 << bit;
        assert_eq!(eval(w, 0), Err(name::VS_LOAD), "word 3 bit {bit}");
    }
    // The cache swizzle bit (word 1 bit 30) and the resource level are read and ignored (Vsharp documents both).
    let mut w = good;
    w[1] |= 1 << 30;
    w[3] |= 1 << 24;
    assert_eq!(eval(w, 3), Ok(1.0));
    // An unbound resource (all zero) is refused.
    assert_eq!(eval([0; 4], 0), Err(name::VS_LOAD));
}

#[test]
fn the_forms_the_walk_does_not_follow_stay_cover_vs_load() {
    let load = |m: Vec<u32>| vertex(&fetch_quad(m));
    // D16 forms, TFE (word 1 bit 23) and LDS (word 0 bit 16).
    assert_eq!(load(mubuf("buffer_load_format_d16_xyz", 0, 5, 8, k(0), true, false, 0)), Err(name::VS_LOAD));
    let mut tfe = mubuf("buffer_load_format_xyz", 0, 5, 8, k(0), true, false, 0);
    tfe[1] |= 1 << 23;
    assert_eq!(load(tfe), Err(name::VS_LOAD));
    let mut lds = mubuf("buffer_load_format_xyz", 0, 5, 8, k(0), true, false, 0);
    lds[0] |= 1 << 16;
    assert_eq!(load(lds), Err(name::VS_LOAD));
    // Without IDXEN (no index to vary), a plain dword load, and a V# that is not the user data or constants (an SGPR a load wrote).
    assert_eq!(load(mubuf("buffer_load_format_xyz", 0, 5, 8, k(0), false, false, 0)), Err(name::VS_LOAD));
    assert_eq!(load(mubuf("buffer_load_dwordx3", 0, 5, 8, k(0), true, false, 0)), Err(name::VS_LOAD));
    let loaded = vec![all_lanes(), s_load(8, 8), mubuf("buffer_load_format_xyz", 0, 5, 8, k(0), true, false, 0), vop1("v_mov_b32", 3, ONE), exp(12, [0, 1, 2, 3]), vec![ENDPGM]];
    assert_eq!(vertex(&loaded), Err(name::VS_LOAD));
    // A fifth fetch of a program feeding the position (at most four are followed); the fourth is.
    let many = |n: u32| {
        let mut p = vec![all_lanes()];
        for r in 0..n {
            p.push(mubuf("buffer_load_format_x", r, 5, 8, k(0), true, false, 0));
        }
        p.extend([exp(12, [0, 1, 2, n - 1]), vec![ENDPGM]]);
        p
    };
    assert!(vertex(&many(4)).is_ok());
    assert_eq!(vertex(&many(5)), Err(name::VS_LOAD));
}

#[test]
fn each_number_format_decodes_as_the_isa_and_vulkan_define_it() {
    let comp = |id: u16, bytes: &[u8], k: usize| component(&fetch_format(id).unwrap(), bytes, k).map(|v| (v.bits, v.err));
    let f = |x: f32| x.to_bits();
    // UNORM: c / (2^b - 1), exact at 0 and 1.
    assert_eq!(comp(1, &[0], 0), Ok((f(0.0), 0.0)));
    assert_eq!(comp(1, &[255], 0), Ok((f(1.0), 0.0)));
    let (b, e) = comp(1, &[51], 0).unwrap();
    assert_eq!(f32::from_bits(b), 0.2);
    assert!(e > 0.0 && e < 1e-6);
    assert_eq!(comp(7, &[0xFF, 0xFF], 0), Ok((f(1.0), 0.0)));
    assert_eq!(f32::from_bits(comp(23, &[0x00, 0x80, 0xFF, 0xFF], 0).unwrap().0), 32768.0 / 65535.0);
    assert_eq!(comp(23, &[0x00, 0x80, 0xFF, 0xFF], 1), Ok((f(1.0), 0.0)));
    // SNORM: max(c / (2^(b-1) - 1), -1): -128 and -127 are both -1, 127 is 1.
    assert_eq!(comp(2, &[0x80], 0), Ok((f(-1.0), 0.0)));
    assert_eq!(comp(2, &[0x81], 0), Ok((f(-1.0), 0.0)));
    assert_eq!(comp(2, &[0x7F], 0), Ok((f(1.0), 0.0)));
    assert_eq!(comp(2, &[0x00], 0), Ok((f(0.0), 0.0)));
    let (b, e) = comp(2, &[0x40], 0).unwrap();
    assert_eq!(f32::from_bits(b), 64.0 / 127.0);
    assert!(e > 0.0);
    assert_eq!(comp(8, &[0x00, 0x80], 0), Ok((f(-1.0), 0.0)));
    // UINT and SINT: the integer, zero or sign extended, as the register's bits.
    assert_eq!(comp(5, &[0xFF], 0), Ok((255, 0.0)));
    assert_eq!(comp(6, &[0xFF], 0), Ok((u32::MAX, 0.0)));
    assert_eq!(comp(11, &[0x34, 0x12], 0), Ok((0x1234, 0.0)));
    assert_eq!(comp(12, &[0x00, 0x80], 0), Ok((0xFFFF_8000, 0.0)));
    assert_eq!(comp(20, &[1, 2, 3, 4], 0), Ok((0x0403_0201, 0.0)));
    assert_eq!(comp(21, &[0xFE, 0xFF, 0xFF, 0xFF], 0), Ok((u32::MAX - 1, 0.0)));
    // FLOAT: 32 bit as is, 16 bit exact (1.0, -2.0, 65504, the zeros), not the subnormal, the infinity or the NaN.
    assert_eq!(comp(22, &1.5f32.to_le_bytes(), 0), Ok((f(1.5), 0.0)));
    assert_eq!(comp(13, &[0x00, 0x3C], 0), Ok((f(1.0), 0.0)));
    assert_eq!(comp(13, &[0x00, 0xC0], 0), Ok((f(-2.0), 0.0)));
    assert_eq!(comp(13, &[0xFF, 0x7B], 0), Ok((f(65504.0), 0.0)));
    assert_eq!(comp(13, &[0x00, 0x80], 0), Ok((f(-0.0), 0.0)));
    assert_eq!(comp(13, &[0x01, 0x00], 0), Err(name::VS_VALUE));
    assert_eq!(comp(13, &[0x00, 0x7C], 0), Err(name::VS_VALUE));
    assert_eq!(comp(13, &[0x01, 0x7E], 0), Err(name::VS_VALUE));
    assert_eq!(comp(29, &[0x00, 0x3C, 0x00, 0xBC], 1), Ok((f(-1.0), 0.0)));
    // The components follow one another, x at the lowest address.
    assert_eq!(comp(60, &[1, 2, 3, 4], 3), Ok((4, 0.0)));
    assert_eq!(comp(64, &[0, 0, 0x80, 0x3F, 0, 0, 0, 0x40], 1), Ok((f(2.0), 0.0)));
}

#[test]
fn a_float16_and_a_normalized_position_are_proved_with_their_rounding_bound() {
    // 16_16_16_16_FLOAT (71): the halves of -1, 1, 0 and 1.
    let half = |x: i8| -> [u8; 2] {
        match x {
            1 => [0x00, 0x3C],
            -1 => [0x00, 0xBC],
            _ => [0, 0],
        }
    };
    let rec = |a: i8, b: i8| [half(a), half(b), half(0), half(1)].concat();
    let data: Vec<u8> = [rec(-1, -1), rec(1, -1), rec(-1, 1), rec(1, 1)].concat();
    let mem = Mem::bytes(BASE, data);
    let vs = fetch_vs();
    assert_eq!(run_mem(&vs, &user_of(vsharp(BASE, 8, 4, XYZ1, 71)), &mem, &screen()), Ok((0, 0, 1920, 540)));
    // 8_8_8_8_SNORM (57): +-127 is +-1 exactly: the whole screen; -64 is -64/127, off the 1/16 grid: a quad that is not exact is refused.
    let rec = |a: i8, b: i8| vec![a as u8, b as u8, 0, 0];
    let data: Vec<u8> = [rec(-127, -127), rec(127, -127), rec(-127, 127), rec(127, 127)].concat();
    let mem = Mem::bytes(BASE, data);
    assert_eq!(run_mem(&vs, &user_of(vsharp(BASE, 4, 4, XYZ1, 57)), &mem, &screen()), Ok((0, 0, 1920, 540)));
    let data: Vec<u8> = [rec(-64, -127), rec(127, -127), rec(-64, 127), rec(127, 127)].concat();
    let mem = Mem::bytes(BASE, data);
    assert_eq!(run_mem(&vs, &user_of(vsharp(BASE, 4, 4, XYZ1, 57)), &mem, &screen()), Err(name::SHAPE));
}

/// A test arena for [`SaveBytes`]: the frame-start bytes, a hole and a device write the test sets.
struct Held {
    bytes: Vec<u8>,
    hole: bool,
    gpu: bool,
}

impl crate::gpu::native_frame::issue::seam::Arena for Held {
    fn locate(&self, _r: crate::gpu::native_frame::compute::GuestRange) -> Result<crate::gpu::native_frame::issue::seam::BufRef, &'static str> {
        Err("no_device")
    }
    fn read(&self, r: crate::gpu::native_frame::compute::GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        let at = r.base as usize;
        out.copy_from_slice(self.bytes.get(at..at + out.len()).ok_or("arena_gap")?);
        Ok(())
    }
    fn save_hole(&self, _r: crate::gpu::native_frame::compute::GuestRange) -> Option<&str> {
        self.hole.then_some("gpu_image_contents")
    }
    fn gpu_written(&self, _r: crate::gpu::native_frame::compute::GuestRange) -> bool {
        self.gpu
    }
}

/// An arena whose bytes were written by device work that is finished: `gpu_written` (pending) says no, `device_wrote` (ever) says yes (the live arena
/// after a publish, ALIAS-07c).
struct Finished(Held);
impl crate::gpu::native_frame::issue::seam::Arena for Finished {
    fn locate(&self, r: crate::gpu::native_frame::compute::GuestRange) -> Result<crate::gpu::native_frame::issue::seam::BufRef, &'static str> {
        crate::gpu::native_frame::issue::seam::Arena::locate(&self.0, r)
    }
    fn read(&self, r: crate::gpu::native_frame::compute::GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
        crate::gpu::native_frame::issue::seam::Arena::read(&self.0, r, out)
    }
    fn save_hole(&self, r: crate::gpu::native_frame::compute::GuestRange) -> Option<&str> {
        crate::gpu::native_frame::issue::seam::Arena::save_hole(&self.0, r)
    }
    fn device_wrote(&self, _r: crate::gpu::native_frame::compute::GuestRange) -> bool {
        true
    }
}

/// ALIAS-07c-live: a range device work wrote and published is never read by the CPU for a cover (`cover_vs_load_device_wrote`); the strict
/// replay's arena (`device_wrote` is the default, `gpu_written`) answers as before, and an arena nothing wrote is read as before.
#[test]
fn a_fetch_over_bytes_finished_device_work_wrote_is_cover_vs_load_device_wrote() {
    use crate::gpu::native_frame::compute::GuestRange;
    let mut bytes = vec![0u8; 64];
    bytes[16..20].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    let none = |_r: GuestRange| false;
    let mut out = [0u8; 4];
    let finished = Finished(Held { bytes: bytes.clone(), hole: false, gpu: false });
    assert_eq!(SaveBytes { arena: &finished, unrun: &none, image_newer: &none }.read(16, &mut out), Err(name::VS_LOAD_DEVICE_WROTE));
    // Strict: the default `device_wrote` is `gpu_written`, so the answer (and its name) is the one before.
    let strict = Held { bytes: bytes.clone(), hole: false, gpu: true };
    assert_eq!(SaveBytes { arena: &strict, unrun: &none, image_newer: &none }.read(16, &mut out), Err(name::VS_LOAD));
    let plain = Held { bytes, hole: false, gpu: false };
    assert_eq!(SaveBytes { arena: &plain, unrun: &none, image_newer: &none }.read(16, &mut out), Ok(()));
    assert_eq!(u32::from_le_bytes(out), 0x1234_5678, "nothing wrote it: read as before");
}

#[test]
fn the_save_bytes_are_given_only_where_nothing_wrote_or_may_have_written_them() {
    use crate::gpu::native_frame::compute::GuestRange;
    let mut bytes = vec![0u8; 64];
    bytes[16..20].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    let held = |hole: bool, gpu: bool| Held { bytes: bytes.clone(), hole, gpu };
    let read = |arena: &Held, unrun: bool, image: bool, at: u64| {
        let (u, i) = (move |_r: GuestRange| unrun, move |_r: GuestRange| image);
        let mut out = [0u8; 4];
        SaveBytes { arena, unrun: &u, image_newer: &i }.read(at, &mut out).map(|_| u32::from_le_bytes(out))
    };
    assert_eq!(read(&held(false, false), false, false, 16), Ok(0x1234_5678));
    // A save hole, a device write, a skipped command that may have written it, an image that holds newer bytes.
    assert_eq!(read(&held(true, false), false, false, 16), Err(name::VS_LOAD));
    assert_eq!(read(&held(false, true), false, false, 16), Err(name::VS_LOAD));
    assert_eq!(read(&held(false, false), true, false, 16), Err(name::VS_LOAD));
    assert_eq!(read(&held(false, false), false, true, 16), Err(name::VS_LOAD));
    // Bytes the arena does not hold.
    assert_eq!(read(&held(false, false), false, false, 1000), Err(name::VS_LOAD));
}

/// covdesc2v2 (COVDESC-0034): a fetch through a V# with SWIZZLE_ENABLE reads each dword at the address of RDNA 2 ISA 8.1.5 (`fmtbuf::swz_byte_offset`):
/// `(index_msb * stride + offset_msb * 4) * IS + index_lsb * 4`, for every index stride and for indices of more than one group; the range rules
/// of Table 35 are proved under every reading (index below the records, `offset + payload` within the stride, dword alignment).
#[test]
fn a_swizzled_v_sharp_is_fetched_at_its_swizzled_bytes() {
    let vs = fetch_vs();
    for code in 0..4u32 {
        let is = 8u64 << code;
        let (stride, records) = (12u64, 2 * is as u32);
        // Four vertices: index 0, 1, is - 1 and is (the next group), each three floats whose value names it.
        let positions: Vec<(u32, [f32; 3])> = vec![(0, [-1.0, -1.0, 0.0]), (1, [1.0, -1.0, 0.0]), (is as u32 - 1, [-1.0, 1.0, 0.0]), (is as u32, [1.0, 1.0, 0.0])];
        let mut bytes = vec![0u8; (2 * is * stride) as usize];
        for &(index, xyz) in &positions {
            for (j, v) in xyz.iter().enumerate() {
                let at = crate::gpu::native_frame::fmtbuf::swz_byte_offset(u64::from(index), 4 * j as u64, stride, is, true) as usize;
                bytes[at..at + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        let mem = Mem::bytes(BASE, bytes);
        let mut w = vsharp(BASE, stride as u32, records, XYZ1, 74);
        w[1] |= 1 << 31;
        w[3] |= code << 21;
        let at = |vertex_index: u32| -> Result<[f32; 3], &'static str> {
            let user = user_of(w);
            // (The walk's vertex id is the fetch's index.)
            vs.eval_with(vertex_index, &user, Some(&mem)).map(|p| [f32::from_bits(p[0].bits), f32::from_bits(p[1].bits), f32::from_bits(p[2].bits)])
        };
        for &(index, xyz) in &positions {
            assert_eq!(at(index), Ok(xyz), "index stride {is} index {index}");
        }
        // An index past the records is out of range; an offset past the stride is too; a record of the table not held is not read.
        assert_eq!(at(records), Err(name::VS_LOAD));
        let mut short = w;
        short[1] = (short[1] & !(0x3FFF << 16)) | 8 << 16;
        assert_eq!(vs.eval_with(0, &user_of(short), Some(&mem)), Err(name::VS_LOAD));
        // A stride of 0 is not followed (the readings of Table 35 differ), nor is a base that is not dword aligned.
        let mut zero = w;
        zero[1] &= !(0x3FFF << 16);
        assert_eq!(vs.eval_with(0, &user_of(zero), Some(&mem)), Err(name::VS_LOAD));
        let mut odd = w;
        odd[0] += 2;
        assert_eq!(vs.eval_with(0, &user_of(odd), Some(&mem)), Err(name::VS_LOAD));
    }
}
