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
    must_rect(&Draw { vs, user, vertices, instances: 1, raster: r, kill_enable: false })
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
    // x1 = 0.5 + 2^-12 puts 32 * x1 + 32 off the 1/16 grid: not exact.
    let vs = vertex(&user_quad_program()).expect("a quad of user words");
    let u = words(-0.5, 0.5 + 2f32.powi(-12), -0.5, 0.5);
    assert_eq!(run(&vs, &u, 4, &raster()), Err(name::QUAD_INEXACT));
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
    assert_eq!(must_rect(&Draw { vs: &vs, user: &USER, vertices: 4, instances: 0, raster: &raster(), kill_enable: false }), Err(name::DRAW_KIND));
    // KILL_ENABLE.
    assert_eq!(must_rect(&Draw { vs: &vs, user: &USER, vertices: 4, instances: 1, raster: &raster(), kill_enable: true }), Err(name::PS_KILL));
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
    prove_pixel(&insts(parts))
}

fn colour() -> Vec<Vec<u32>> {
    vec![vop1("v_mov_b32", 0, ONE), exp(0, [0, 0, 0, 0]), vec![ENDPGM]]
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
