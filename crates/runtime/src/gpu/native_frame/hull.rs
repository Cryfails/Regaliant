//! The hull pass of a tessellation draw (rows COVVGT-0007 LS_EN, COVVGT-0008 HS_EN, COVVGT-0012 DYNAMIC_HS): the merged front-end program, the game's
//! first-stage (LS) program joined to its hull (HS) program (`rdna::translate::tess::join_ls_hs`), run as one compute dispatch of the draw's patches.
//!
//! Vulkan has no stage that can be the hull program (it needs workgroup memory and a barrier, the tessellation control stage has neither in the form the
//! game's programs use), so the engine runs it as a compute pass whose writes go to the engine's own rings (`tess::ring_plan`, `tess::RING_BYTES`: the
//! off-chip ring the domain program reads and the factor ring the generated control stage reads), then draws the patches through the card's
//! tessellator (the generated vertex and control stages and the game's domain program as the evaluation stage). Nothing here reads the game's ring
//! registers (`VGT_TF_RING_SIZE`, `VGT_HS_OFFCHIP_PARAM`, `VGT_TF_MEMORY_BASE`): the rings are the engine's and their sizes come from the programs' proven reach.
//!
//! This file holds the pure part: the pass's spec from the registers' fields, the words of the blocks the translation reads (`tess::H_*`, `tess::E_*`),
//! the SGPR data and the dispatch geometry; and the one device call that records a dispatch. The draw's sequence (chunks, barriers) is `draw/tess.rs`.

#![allow(dead_code)]

use rdna::translate::tess::{self, LsHsConfig, RingPlan};
use rdna::translate::{Spec, Stage as TStage};
use super::stagedecode::{common_spec_of, DeviceFacts};

pub mod refusal {
    /// The merged group (patches times the wider of the two control point counts, rounded to whole waves) is more invocations than the device runs in a group.
    pub const GROUP_OVER_DEVICE: &str = "tess_hull_group_over_device";
    /// The merged program reads an image, a sampler or a formatted buffer: the pass binds buffers by address only (the vertex fetch of a first-stage
    /// program through a typed buffer is not built).
    pub const RESOURCE: &str = "tess_hull_resource_unsupported";
    /// The HS user data words the draw's registers give are not the count the HS's own RSRC2 names.
    pub const USER_WORDS: &str = "tess_hull_user_words";
}

/// `SPI_SHADER_PGM_RSRC1_HS.LS_VGPR_COMP_CNT` (bits 29:28, `gfx103.json`): the vector registers the front end loads for the first stage after the two
/// it always loads (Mesa `si_get_vs_vgpr_comp_cnt`).
pub fn ls_vgpr_comp_cnt(rsrc1: u32) -> u32 {
    rsrc1 >> 28 & 3
}

/// The user data words of `SPI_SHADER_PGM_RSRC2_HS` (USER_SGPR bits 5:1, USER_SGPR_MSB bit 27).
pub fn hs_user_count(rsrc2: u32) -> u32 {
    (rsrc2 >> 1 & 0x1F) | (rsrc2 >> 27 & 1) << 5
}

/// What the registers and the programs give the pass.
pub struct HullIn<'a> {
    /// The first-stage and hull programs' words, each ending its own way (`join_ls_hs` checks).
    pub ls: &'a [u32],
    pub hs: &'a [u32],
    /// `SPI_SHADER_PGM_RSRC1_HS` and `SPI_SHADER_PGM_RSRC2_HS`.
    pub hs_rsrc1: u32,
    pub hs_rsrc2: u32,
    /// `VGT_LS_HS_CONFIG`'s fields.
    pub config: LsHsConfig,
    /// `VGT_SHADER_STAGES_EN.HS_W32_EN`.
    pub wave32: bool,
}

/// The merged program and the spec it is translated with.
pub struct Hull {
    pub code: Vec<u32>,
    pub spec: Spec,
    /// The HS user data words (the spec's user words are these between the prefix and the block).
    pub user: u32,
    /// The merged group's threads as the programs count them (`patches * max(input control points, output control points)`) and as the dispatch
    /// runs them (whole waves).
    pub threads: u32,
    pub local: u32,
}

/// The merged program of a draw and its spec. `max_invocations` is the device's `maxComputeWorkGroupInvocations`. Refused by name when the HS asks for
/// scratch or more user data than the layout holds (`tess::hull_rsrc2_refusal`), the join does not hold (`tess::join_ls_hs`), or the group is more
/// invocations than the device runs. The spec is the engine's compute form (`common_spec_of`) with the bindless layout, buffers read by device address, the
/// hull marker (`tess::RSRC2_HULL`) and the first stage's vector register count in `cs_rsrc2`. Cost: one program decode and a join per distinct pair of
/// programs (the caller keeps the result), nothing per draw.
pub fn hull_of(device: &DeviceFacts, max_invocations: u32, input: &HullIn<'_>) -> Result<Hull, &'static str> {
    if let Some(why) = tess::hull_rsrc2_refusal(input.hs_rsrc2) {
        return Err(why);
    }
    let comp = ls_vgpr_comp_cnt(input.hs_rsrc1);
    let code = tess::join_ls_hs(input.ls, input.hs, comp)?;
    let user = hs_user_count(input.hs_rsrc2);
    let wave = if input.wave32 { 32 } else { 64 };
    let threads = (input.config.patches * input.config.input_cp.max(input.config.output_cp)).max(1);
    let local = threads.next_multiple_of(wave);
    if local > max_invocations {
        return Err(refusal::GROUP_OVER_DEVICE);
    }
    let mut spec = common_spec_of(device, TStage::Compute);
    spec.user_base = 0;
    spec.user_sgprs = (tess::HULL_PREFIX_DWORDS + user + tess::HULL_BLOCK_DWORDS) as u16;
    spec.cs_local_size = [local, 1, 1];
    spec.wave64 = !input.wave32;
    // The exception and trap bits of the HS's RSRC2 (bits 26:18 to 23:15, as `hull_rsrc2_refusal`'s fields), the first stage's vector register count.
    spec.cs_rsrc2 = tess::RSRC2_HULL | (input.hs_rsrc2 >> 18 & 0x1FF) << 15 | comp << tess::HULL_LS_COMP_SHIFT;
    spec.bindless = true;
    spec.addresses = true;
    spec.float_mode = Some(rdna::translate::floatmode::FloatMode::from_rsrc1(TStage::Compute, input.hs_rsrc1));
    spec.vgprs = Some(rdna::vgprs::Allocation::of_field(input.hs_rsrc1 & rdna::vgprs::FIELD_MASK, spec.wave64));
    Ok(Hull { code, spec, user, threads, local })
}

/// The patches of the draw's chunk and where the draw's instances put them: `first` is the chunk's first patch in the draw (over all instances),
/// `patches` how many the chunk holds, `per_instance` the patches of one instance (0: the draw has one instance and the patch id is the draw's own).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk {
    pub first: u32,
    pub patches: u32,
    pub per_instance: u32,
}

/// The thread groups a chunk dispatches: whole groups of `config.patches` patches, the last one partial.
pub fn groups(config: LsHsConfig, chunk: Chunk) -> u32 {
    chunk.patches.div_ceil(config.patches.max(1))
}

/// The hull block (`tess::H_*`, the last `HULL_BLOCK_DWORDS` of the user SGPRs): the ring slots' sizes, the groups the rings hold, the chunk, the geometry
/// word and the device address of the extension block (`ext_block`).
pub fn hull_block(rings: RingPlan, config: LsHsConfig, chunk: Chunk, ext_address: u64) -> [u32; tess::HULL_BLOCK_DWORDS as usize] {
    let mut w = [0u32; tess::HULL_BLOCK_DWORDS as usize];
    w[tess::H_SLOT_BYTES as usize] = rings.oc_slot_bytes | rings.tf_group_bytes << 16;
    w[tess::H_GROUPS as usize] = rings.groups;
    w[tess::H_TOTAL_PATCHES as usize] = chunk.patches;
    w[tess::H_GEOMETRY as usize] = tess::hull_geometry(config);
    w[tess::H_FIRST_PATCH as usize] = chunk.first;
    w[tess::H_PATCHES_PER_INSTANCE as usize] = chunk.per_instance;
    w[tess::H_EXT_LO as usize] = ext_address as u32;
    w[tess::H_EXT_HI as usize] = (ext_address >> 32) as u32;
    w
}

/// How the draw reads its first stage's vertex ids: no index buffer (ids from the draw's first vertex), or the address of the draw's first index and its
/// element (`tess::INDEX_U8`, `INDEX_U16`, `INDEX_U32`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ids {
    Direct { first_vertex: u32 },
    Indexed { address: u64, kind: u32, vertex_offset: u32 },
}

/// The extension block (`tess::E_*`, device memory the pass reads by address): the engine ring's address, the vertex id base and the index source.
pub fn ext_block(ring: u64, ids: Ids) -> [u32; tess::EXT_DWORDS as usize] {
    let mut w = [0u32; tess::EXT_DWORDS as usize];
    w[tess::E_RING_LO as usize] = ring as u32;
    w[tess::E_RING_HI as usize] = (ring >> 32) as u32;
    match ids {
        Ids::Direct { first_vertex } => {
            w[tess::E_VERTEX_BASE as usize] = first_vertex;
            w[tess::E_INDEX_KIND as usize] = tess::INDEX_NONE;
        }
        Ids::Indexed { address, kind, vertex_offset } => {
            w[tess::E_VERTEX_BASE as usize] = vertex_offset;
            w[tess::E_INDEX_LO as usize] = address as u32;
            w[tess::E_INDEX_HI as usize] = (address >> 32) as u32;
            w[tess::E_INDEX_KIND as usize] = kind;
        }
    }
    w
}

/// The pass's SGPR data (what the translation reads through the push constants' address): the user SGPRs (the prefix, which the pass computes and no
/// program reads from here, the HS's user words, then the hull block), zeros after them for the info blocks of any buffers the pass is given (`put_buffer`).
/// `user` is the HS's user word count; refused when the words given are not that many. Cost: one allocation of the translation's SGPR data size per chunk.
pub fn sgpr_data(plan: &rdna::analysis::Plan, user: u32, user_words: &[u32], block: &[u32; tess::HULL_BLOCK_DWORDS as usize]) -> Result<Vec<u32>, &'static str> {
    if user_words.len() != user as usize {
        return Err(refusal::USER_WORDS);
    }
    let dwords = (rdna::translate::sgpr_data_dwords_bindless(plan) as usize).max((tess::HULL_PREFIX_DWORDS + user + tess::HULL_BLOCK_DWORDS) as usize);
    let mut data = vec![0u32; dwords];
    let at = tess::HULL_PREFIX_DWORDS as usize;
    data[at..at + user as usize].copy_from_slice(user_words);
    let block_at = at + user as usize;
    data[block_at..block_at + block.len()].copy_from_slice(block);
    Ok(data)
}

/// A buffer resource the pass reads by address: its info block `{bias 0, stride, bytes, limit}` and its address entry `{address, bytes, limit, kind}` in the
/// SGPR data, as `draw.rs` writes an `Item::Address` and the formatted-buffer device tests write theirs. `zero_page` is the address the entry block's header
/// names for ranges with no bytes. An index past the data is refused by name.
pub fn put_buffer(data: &mut [u32], plan: &rdna::analysis::Plan, res: usize, address: u64, bytes: u32, stride: u32, limit: u32, kind: u32, zero_page: u64) -> Result<(), &'static str> {
    use rdna::translate as tr;
    let ai = tr::addr_info_offset(plan) as usize;
    let ri = (tr::res_info_offset(plan) + tr::RES_INFO_DWORDS * res as u32) as usize;
    let entry = ai + (tr::ADDR_HEADER_DWORDS + tr::ADDR_INFO_DWORDS * res as u32) as usize;
    if entry + tr::ADDR_INFO_DWORDS as usize > data.len() || ri + 4 > data.len() || ai + 2 > data.len() {
        return Err(refusal::RESOURCE);
    }
    data[ai] = zero_page as u32;
    data[ai + 1] = (zero_page >> 32) as u32;
    data[ri..ri + 4].copy_from_slice(&[0, stride, bytes, limit]);
    data[entry..entry + tr::ADDR_INFO_DWORDS as usize].copy_from_slice(&[address as u32, (address >> 32) as u32, bytes, u32::MAX, kind]);
    Ok(())
}

/// Whether a translation's plan has only resources the pass binds (buffers by address): every resource a plain buffer.
pub fn buffers_only(plan: &rdna::analysis::Plan) -> bool {
    plan.resources.iter().all(|r| r.kind == rdna::analysis::ResKind::Buffer && !r.formatted)
}

/// The push constant bytes of the pass (`bindless::PUSH_RANGE`): the refusal ring's address at 16 and the SGPR data's device address at 24; the stage's SGPR
/// base (offset 0) is 0 for the compute form.
pub fn push_bytes(ring: u64, sgpr: u64) -> [u8; super::bindless::PUSH_BYTES as usize] {
    let mut push = [0u8; super::bindless::PUSH_BYTES as usize];
    push[16..24].copy_from_slice(&ring.to_le_bytes());
    push[24..32].copy_from_slice(&sgpr.to_le_bytes());
    push
}

#[cfg(test)]
mod tests {
    use super::*;

    const SETPC_S6: u32 = 0xBE80_2006;
    const ENDPGM: u32 = 0xBF81_0000;

    fn config() -> LsHsConfig {
        LsHsConfig { patches: 85, input_cp: 3, output_cp: 3 }
    }

    pub(crate) fn input<'a>(ls: &'a [u32], hs: &'a [u32]) -> HullIn<'a> {
        // RSRC1_HS with LS_VGPR_COMP_CNT 3 (the game's hull program has it), RSRC2_HS with 2 user words (the game's has 2).
        HullIn { ls, hs, hs_rsrc1: 3 << 28, hs_rsrc2: 2 << 1, config: config(), wave32: false }
    }

    #[test]
    fn the_register_fields_the_pass_reads() {
        assert_eq!(ls_vgpr_comp_cnt(3 << 28 | 0xFFF), 3);
        assert_eq!(ls_vgpr_comp_cnt(1 << 28), 1);
        assert_eq!(hs_user_count(2 << 1), 2);
        assert_eq!(hs_user_count(0x1F << 1 | 1 << 27), 0x3F);
    }

    #[test]
    fn the_pass_joins_the_programs_and_rounds_the_group_to_whole_waves() {
        let device = DeviceFacts::default();
        let hull = hull_of(&device, 1024, &input(&[SETPC_S6], &[ENDPGM])).expect("a made-up first stage joins the hull");
        assert_eq!(hull.code, vec![ENDPGM], "the jump is the fall-through into the hull");
        assert_eq!((hull.user, hull.threads, hull.local), (2, 255, 256));
        assert_eq!(hull.spec.user_sgprs as u32, tess::HULL_PREFIX_DWORDS + 2 + tess::HULL_BLOCK_DWORDS);
        assert_eq!(hull.spec.cs_local_size, [256, 1, 1]);
        assert_eq!(hull.spec.cs_rsrc2 & tess::RSRC2_HULL, tess::RSRC2_HULL);
        assert_eq!(hull.spec.cs_rsrc2 >> tess::HULL_LS_COMP_SHIFT & 3, 3);
        assert!(hull.spec.bindless && hull.spec.addresses && hull.spec.wave64);
        // Wave 32: whole waves of 32.
        let mut w32 = input(&[SETPC_S6], &[ENDPGM]);
        w32.wave32 = true;
        w32.config = LsHsConfig { patches: 5, input_cp: 3, output_cp: 1 };
        let hull = hull_of(&device, 1024, &w32).unwrap();
        assert_eq!((hull.threads, hull.local, hull.spec.wave64), (15, 32, false));
        // The merged group is at most what the device runs.
        assert_eq!(hull_of(&device, 255, &input(&[SETPC_S6], &[ENDPGM])).err(), Some(refusal::GROUP_OVER_DEVICE));
    }

    #[test]
    fn the_pass_refuses_by_name_what_it_cannot_run() {
        let device = DeviceFacts::default();
        let mut scratch = input(&[SETPC_S6], &[ENDPGM]);
        scratch.hs_rsrc2 |= 1;
        assert_eq!(hull_of(&device, 1024, &scratch).err(), Some(tess::HULL_SCRATCH));
        let mut users = input(&[SETPC_S6], &[ENDPGM]);
        users.hs_rsrc2 = 0x1F << 1 | 1 << 27;
        assert_eq!(hull_of(&device, 1024, &users).err(), Some(tess::HULL_USER_OVER));
        // A first stage that does not end in the jump to the hull.
        assert_eq!(hull_of(&device, 1024, &input(&[ENDPGM], &[ENDPGM])).err(), Some(tess::LS_JOIN_UNPROVEN));
        // A first stage that reads UserVGPR1 (v4) before writing it, with comp_cnt 3: v_mov_b32 v6, v4.
        let reads_v4 = 0x7E00_0000 | 6 << 17 | 1 << 9 | (256 + 4);
        assert_eq!(hull_of(&device, 1024, &input(&[reads_v4, SETPC_S6], &[ENDPGM])).err(), Some(tess::LS_VGPR_UNPROVEN));
    }

    #[test]
    fn the_blocks_hold_the_chunk_the_rings_and_the_index_source() {
        let rings = RingPlan { oc_slot_bytes: 4096, tf_group_bytes: 1360, groups: 49 };
        let chunk = Chunk { first: 170, patches: 200, per_instance: 90 };
        let w = hull_block(rings, config(), chunk, 0x1234_5678_9ABC_DEF0);
        assert_eq!(w[tess::H_SLOT_BYTES as usize], 4096 | 1360 << 16);
        assert_eq!(&w[tess::H_GROUPS as usize..=tess::H_PATCHES_PER_INSTANCE as usize], &[49, 200, 85 | 3 << 8 | 3 << 14, 170, 90]);
        assert_eq!((w[tess::H_EXT_LO as usize], w[tess::H_EXT_HI as usize]), (0x9ABC_DEF0, 0x1234_5678));
        assert_eq!(groups(config(), chunk), 3);
        assert_eq!(groups(config(), Chunk { patches: 85, ..chunk }), 1);
        assert_eq!(groups(config(), Chunk { patches: 0, ..chunk }), 0);
        let direct = ext_block(0x11_2222_3333, Ids::Direct { first_vertex: 7 });
        assert_eq!(direct, [0x2222_3333, 0x11, 7, 0, 0, tess::INDEX_NONE, 0, 0]);
        let indexed = ext_block(0x11_2222_3333, Ids::Indexed { address: 0x44_5555_6666, kind: tess::INDEX_U16, vertex_offset: 9 });
        assert_eq!(indexed, [0x2222_3333, 0x11, 9, 0x5555_6666, 0x44, tess::INDEX_U16, 0, 0]);
    }

    #[test]
    fn the_sgpr_data_holds_the_user_words_then_the_block() {
        let plan = rdna::analysis::Plan::default();
        let block = [10, 11, 12, 13, 14, 15, 16, 17];
        let data = sgpr_data(&plan, 2, &[0xAA, 0xBB], &block).unwrap();
        let at = tess::HULL_PREFIX_DWORDS as usize;
        assert_eq!(&data[..at], &[0; 8], "the prefix is the pass's own");
        assert_eq!(&data[at..at + 2], &[0xAA, 0xBB]);
        assert_eq!(&data[at + 2..at + 10], &block);
        assert_eq!(sgpr_data(&plan, 2, &[1], &block).err(), Some(refusal::USER_WORDS));
        assert!(buffers_only(&plan));
    }

    /// A made-up hull program that stores `v0` at `s2 + rel_patch * 4` and `s4 + rel_patch * 4` (the engine's two rings).
    pub(crate) fn made_up_hull() -> Vec<u32> {
        let mut w = vec![0x1B << 25 | 10 << 17 | 1 << 9 | 255, 0xFF, 0x1A << 25 | 10 << 17 | 10 << 9 | 128 + 2];
        for soffset in [2u32, 4] {
            w.extend([(0x38 << 26) | (0x1c << 18) | (1 << 12), 10 | 0 << 8 | (8 / 4) << 16 | soffset << 24]);
        }
        w.push(ENDPGM);
        w
    }

    /// Rows COVVGT-0007, 0008: the engine's ring sizes come from the programs' proven reach and the draw's patches (`tess::ring_reaches`,
    /// `tess::ring_plan`); the registers of the game's ring setup are read by nothing in the route.
    #[test]
    fn ring_plan_from_program_reaches_not_registers() {
        let hs = made_up_hull();
        let mut input = input(&[SETPC_S6], &hs);
        input.hs_rsrc2 = 4 << 1;
        input.config = LsHsConfig { patches: 8, input_cp: 4, output_cp: 4 };
        input.wave32 = true;
        let pass = hull_of(&DeviceFacts::default(), 1024, &input).expect("joins");
        let insts = rdna::decode_native_program(&pass.code).unwrap();
        let plan = rdna::analysis::analyze_native(&insts, pass.spec.user_sgprs, 0, &rdna::translate::spec_seeds(&pass.spec));
        assert_eq!((plan.rings.len(), plan.resources.len()), (2, 0));
        let [oc, tf] = tess::ring_reaches(&plan).unwrap();
        assert_eq!((oc, tf), (1024, 1024));
        let rings = tess::ring_plan(input.config, tess::Domain::Triangles, oc, tf).unwrap();
        assert_eq!((rings.oc_slot_bytes, rings.tf_group_bytes), (1024, 1024));
        assert_eq!(rings.groups, 0xFFFF / 1024 + 1);
        // The reach is the program's: a program that stores no further than 16 bytes past the base gives a smaller slot, with no register in sight.
        let small = [0xBF81_0000u32];
        let pass = hull_of(&DeviceFacts::default(), 1024, &HullIn { hs: &small, ..input }).unwrap();
        let insts = rdna::decode_native_program(&pass.code).unwrap();
        let plan = rdna::analysis::analyze_native(&insts, pass.spec.user_sgprs, 0, &rdna::translate::spec_seeds(&pass.spec));
        assert_eq!(tess::ring_reaches(&plan), Ok([0, 0]));
        assert_eq!(tess::ring_plan(input.config, tess::Domain::Triangles, 0, 0).unwrap().oc_slot_bytes, 16);
    }
}
