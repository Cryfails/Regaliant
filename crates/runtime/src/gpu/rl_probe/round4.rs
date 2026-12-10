//! M2 H-rlprobe round 4 (test only, no product code): T# word 2 bit 31 ("resource level"), 0 versus 1, for the Hi-Z
//! pyramid and its depth source of the title's 4-2 frame, with exactly the operations its programs apply to them:
//!
//! * `image_sample_l` (the consumers P2 to P5, resource 4: the whole 9-level chain) and `image_load` (the producer:
//!   level k-1 or the depth) and `image_store` (the producer: level k); the instruction names are from the frame's
//!   census (`H-rlprobe3/census-4-2-v6-782062f5-f2`), and the lane decodes them again (`envelope::image_uses`).
//! * (a) R32_SFLOAT 2D 512x256, 9 mips: the driver's own T# patched to word 2 bit 31 = 1 (V1) and 0 (V0); the full chain
//!   and every single-level view (base = last = k) read through both: sample at explicit LODs, gather, fetch.
//! * (b) STORE: one dispatch per level k stores a hash pattern through a single-level view with bit 31 = 0 (image A) and
//!   bit 31 = 1 (image B); after every dispatch both images are copied out and every byte of every level is compared:
//!   A = B, the levels so far hold the pattern (CPU), the levels after hold what the clear left.
//! * (c) D32_SFLOAT 1024x512, 1 mip, read as the producer reads it (sample, gather, fetch), V0 against V1 and the CPU.
//!
//! Own Vulkan device on vendor 0x1002 / device 0x164E (`Ctx`), raw image descriptors in a descriptor buffer
//! (VK_EXT_descriptor_buffer). Run: `cargo test --release -p dsport rl_probe4 -- --ignored --nocapture` (the same line as
//! rounds 1 and 2, with the test name `rl_probe4`).
#![allow(clippy::all)]
#![allow(dead_code)]

use super::*;

const W4: u32 = 512;
const H4: u32 = 256;
const MIPS4: u32 = 9;
const DW: u32 = 1024;
const DH: u32 = 512;
/// The slots of one read dispatch set: the chain and nine single-level views, each as V1 then V0.
const VIEWS: usize = 10;

/// The pattern a store writes: a hash of (x, y, salt) whose low 24 bits, over 2^24, are the float written (exact).
fn store_val(x: u32, y: u32, salt: u32) -> f32 {
    let mut h = x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663) ^ salt.wrapping_mul(0x9E37_79B1);
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    (h & 0xff_ffff) as f32 * (1.0 / 16_777_216.0)
}

/// What the clear leaves in every texel (the store test's start value).
const CLEAR_F: f32 = -1.0;

// ---------------------------------------------------------------------------------------------
// The store shader: one workgroup of 8x8 per tile, texel (x, y) of the bound level gets store_val(x, y, salt).
// ---------------------------------------------------------------------------------------------

fn build_store_shader() -> Vec<u32> {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(spirv::Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
    let t_void = b.type_void();
    let t_fn = b.type_function(t_void, []);
    let t_bool = b.type_bool();
    let t_u32 = b.type_int(32, 0);
    let t_i32 = b.type_int(32, 1);
    let t_f32 = b.type_float(32, None);
    let t_v2i = b.type_vector(t_i32, 2);
    let t_v3u = b.type_vector(t_u32, 3);
    let t_v4f = b.type_vector(t_f32, 4);
    let t_img = b.type_image(t_f32, spirv::Dim::Dim2D, 0, 0, 0, 2, spirv::ImageFormat::R32f, None);
    let t_p_img = b.type_pointer(None, spirv::StorageClass::UniformConstant, t_img);
    let v_img = b.variable(t_p_img, None, spirv::StorageClass::UniformConstant, None);
    let lit = |v: u32| [Operand::LiteralBit32(v)];
    b.decorate(v_img, spirv::Decoration::DescriptorSet, lit(0));
    b.decorate(v_img, spirv::Decoration::Binding, lit(0));
    let t_pc = b.type_struct([t_u32; 4]);
    b.decorate(t_pc, spirv::Decoration::Block, []);
    for i in 0..4u32 {
        b.member_decorate(t_pc, i, spirv::Decoration::Offset, lit(i * 4));
    }
    let t_p_pc = b.type_pointer(None, spirv::StorageClass::PushConstant, t_pc);
    let t_p_pc_u32 = b.type_pointer(None, spirv::StorageClass::PushConstant, t_u32);
    let v_pc = b.variable(t_p_pc, None, spirv::StorageClass::PushConstant, None);
    let t_p_in_v3u = b.type_pointer(None, spirv::StorageClass::Input, t_v3u);
    let v_gid = b.variable(t_p_in_v3u, None, spirv::StorageClass::Input, None);
    b.decorate(v_gid, spirv::Decoration::BuiltIn, [Operand::BuiltIn(spirv::BuiltIn::GlobalInvocationId)]);
    let cu = |b: &mut Builder, v: u32| b.constant_bit32(t_u32, v);
    let c0 = cu(&mut b, 0);
    let c1 = cu(&mut b, 1);
    let c2 = cu(&mut b, 2);
    let c13 = cu(&mut b, 13);
    let c16 = cu(&mut b, 16);
    let c24m = cu(&mut b, 0xff_ffff);
    let ch1 = cu(&mut b, 73856093);
    let ch2 = cu(&mut b, 19349663);
    let ch3 = cu(&mut b, 0x9E37_79B1);
    let ch4 = cu(&mut b, 0x85EB_CA6B);
    let ch5 = cu(&mut b, 0xC2B2_AE35);
    let c_inv = b.constant_bit32(t_f32, (1.0f32 / 16_777_216.0).to_bits());
    let c_f0 = b.constant_bit32(t_f32, 0);
    let f = b.begin_function(t_void, None, spirv::FunctionControl::NONE, t_fn).unwrap();
    b.begin_block(None).unwrap();
    let gid = b.load(t_v3u, None, v_gid, None, []).unwrap();
    let x = b.composite_extract(t_u32, None, gid, [0]).unwrap();
    let y = b.composite_extract(t_u32, None, gid, [1]).unwrap();
    let mut pcw = Vec::new();
    for i in [c0, c1, c2] {
        let p = b.access_chain(t_p_pc_u32, None, v_pc, [i]).unwrap();
        pcw.push(b.load(t_u32, None, p, None, []).unwrap());
    }
    let (pw, ph, salt) = (pcw[0], pcw[1], pcw[2]);
    let inx = b.u_less_than(t_bool, None, x, pw).unwrap();
    let iny = b.u_less_than(t_bool, None, y, ph).unwrap();
    let inside = b.logical_and(t_bool, None, inx, iny).unwrap();
    let l_do = b.id();
    let l_end = b.id();
    b.selection_merge(l_end, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(inside, l_do, l_end, []).unwrap();
    b.begin_block(Some(l_do)).unwrap();
    {
        let m1 = b.i_mul(t_u32, None, x, ch1).unwrap();
        let m2 = b.i_mul(t_u32, None, y, ch2).unwrap();
        let m3 = b.i_mul(t_u32, None, salt, ch3).unwrap();
        let h = b.bitwise_xor(t_u32, None, m1, m2).unwrap();
        let h = b.bitwise_xor(t_u32, None, h, m3).unwrap();
        let h = b.i_mul(t_u32, None, h, ch4).unwrap();
        let s = b.shift_right_logical(t_u32, None, h, c13).unwrap();
        let h = b.bitwise_xor(t_u32, None, h, s).unwrap();
        let h = b.i_mul(t_u32, None, h, ch5).unwrap();
        let s = b.shift_right_logical(t_u32, None, h, c16).unwrap();
        let h = b.bitwise_xor(t_u32, None, h, s).unwrap();
        let h = b.bitwise_and(t_u32, None, h, c24m).unwrap();
        let fv = b.convert_u_to_f(t_f32, None, h).unwrap();
        let fv = b.f_mul(t_f32, None, fv, c_inv).unwrap();
        let xi = b.bitcast(t_i32, None, x).unwrap();
        let yi = b.bitcast(t_i32, None, y).unwrap();
        let coord = b.composite_construct(t_v2i, None, [xi, yi]).unwrap();
        let texel = b.composite_construct(t_v4f, None, [fv, c_f0, c_f0, c_f0]).unwrap();
        let im = b.load(t_img, None, v_img, None, []).unwrap();
        b.image_write(im, coord, texel, None, []).unwrap();
        b.branch(l_end).unwrap();
    }
    b.begin_block(Some(l_end)).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();
    b.entry_point(spirv::ExecutionModel::GLCompute, f, "main", [v_gid, v_img, v_pc]);
    b.execution_mode(f, spirv::ExecutionMode::LocalSize, [8, 8, 1]);
    b.module().assemble()
}

// ---------------------------------------------------------------------------------------------
// Part 1: reads, (a) and (c)
// ---------------------------------------------------------------------------------------------

/// Differing result texels between two variants' outputs, per op slot `z` (sample table, gather, fetch per mip).
fn diff_z(a: &[u32], b: &[u32]) -> Vec<u64> {
    (0..NZ)
        .map(|z| {
            let mut d = 0;
            for cell in 0..GRID {
                let o = (z * GRID + cell) * 4;
                if a[o..o + 4] != b[o..o + 4] {
                    d += 1;
                }
            }
            d
        })
        .collect()
}

#[derive(Default)]
struct ReadRow {
    name: String,
    /// V0 against V1: texels differing in the sample, gather and (in-range) fetch ops, and in the out-of-range fetches.
    sample: u64,
    gather: u64,
    fetch: u64,
    fetch_oor: u64,
    /// The CPU checks of V1 and V0: wrong lookups.
    cpu_bad: u64,
    cpu_n: u64,
    hashes: [u64; 2],
    dcc: bool,
}

struct Pipes {
    pl: vk::PipelineLayout,
    sl0: vk::DescriptorSetLayout,
    sl1: vk::DescriptorSetLayout,
    pipe: vk::Pipeline,
    size0: u64,
    off_img: u64,
    off_sbuf: u64,
    size1: u64,
    off_samp: u64,
}

unsafe fn read_pipe(cx: &Ctx) -> R<Pipes> {
    let dev = &cx.dev;
    let stages = vk::ShaderStageFlags::COMPUTE;
    let l0 = [
        vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(NV as u32).stage_flags(stages),
        vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(stages),
    ];
    let l1 = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(NS as u32).stage_flags(stages)];
    let sl0 = ve(dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&l0), None), "dsl0")?;
    let sl1 = ve(dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&l1), None), "dsl1")?;
    let pcr = [vk::PushConstantRange::default().stage_flags(stages).offset(0).size(32)];
    let sls = [sl0, sl1];
    let pl = ve(dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls).push_constant_ranges(&pcr), None), "pipeline layout")?;
    let code = build_shader(Kind::D2, false);
    let sm = ve(dev.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Test), "shader module")?;
    let stage = vk::PipelineShaderStageCreateInfo::default().stage(stages).module(sm).name(c"main");
    let ci = [vk::ComputePipelineCreateInfo::default().flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT).stage(stage).layout(pl)];
    let p = dev.work_compute_pipelines(vk::PipelineCache::null(), &ci, None, Site::Test).map_err(|(_, e)| format!("create_compute_pipelines: {e:?}"))?;
    dev.destroy_shader_module(sm, None);
    Ok(Pipes {
        pl,
        sl0,
        sl1,
        pipe: p[0],
        size0: align_up(cx.db.get_descriptor_set_layout_size(sl0), cx.desc_align),
        off_img: cx.db.get_descriptor_set_layout_binding_offset(sl0, 0),
        off_sbuf: cx.db.get_descriptor_set_layout_binding_offset(sl0, 1),
        size1: align_up(cx.db.get_descriptor_set_layout_size(sl1), cx.desc_align),
        off_samp: cx.db.get_descriptor_set_layout_binding_offset(sl1, 0),
    })
}

/// One image (colour R32_SFLOAT 512x256 x 9 mips for (a), depth D32_SFLOAT 1024x512 x 1 mip for (c)): every view in
/// `views` (base level, level count) read through V1 and V0. Returns the rows and the output hashes of every slot.
unsafe fn read_image(cx: &Ctx, pp: &Pipes, res_buf: &Buf, samp_buf: &Buf, out_buf: &Buf, tx: &Tex, depth: bool, views: &[(u32, u32)], sb: &[u8], outdir: &Path) -> R<(Vec<ReadRow>, Vec<u64>)> {
    let dev = &cx.dev;
    let (extent, aspect) = (vk::Extent3D { width: tx.w, height: tx.h, depth: 1 }, if depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR });
    let usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
    let img = ve(
        dev.create_image(
            &vk::ImageCreateInfo::default().image_type(vk::ImageType::TYPE_2D).format(tx.fmt).extent(extent).mip_levels(tx.mips).array_layers(1).samples(vk::SampleCountFlags::TYPE_1).tiling(vk::ImageTiling::OPTIMAL).usage(usage).initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        ),
        "create_image",
    )?;
    let rq = dev.get_image_memory_requirements(img);
    let mt = cx.mem_type(rq.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local type")?;
    let imem = ve(dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(rq.size).memory_type_index(mt), None), "alloc image")?;
    ve(dev.bind_image_memory(img, imem, 0), "bind image")?;
    let (bytes, mut regs) = fill(tx);
    for r in regs.iter_mut() {
        r.image_subresource.aspect_mask = aspect;
    }
    let stg = cx.buf(bytes.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC, false)?;
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), stg.ptr, bytes.len());
    let full_range = vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: tx.mips, base_array_layer: 0, layer_count: 1 };
    cx.submit(|cb| {
        let b1 = [vk::ImageMemoryBarrier::default().image(img).subresource_range(full_range).old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
        dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &b1);
        dev.cmd_copy_buffer_to_image(cb, stg.buf, img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regs);
        let b2 = [vk::ImageMemoryBarrier::default().image(img).subresource_range(full_range).old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL).src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
        dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[], &[], &b2);
    })?;
    cx.free_buf(stg);
    // The descriptors: slot 2i = V1 (the driver's own words), 2i + 1 = V0 (word 2 bit 31 cleared), nothing else changed.
    let mut var = [[0u32; 8]; NV];
    let mut vks = Vec::new();
    for (i, &(base, cnt)) in views.iter().enumerate() {
        let v = ve(
            dev.create_image_view(
                &vk::ImageViewCreateInfo::default().image(img).view_type(vk::ImageViewType::TYPE_2D).format(tx.fmt).subresource_range(vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: base, level_count: cnt, base_array_layer: 0, layer_count: 1 }),
                None,
            ),
            "view",
        )?;
        vks.push(v);
        let d = cx.image_desc(v)?;
        println!("  {} view base {base} levels {cnt}: driver T# {}", tx.name, hex8(&d));
        var[2 * i] = d;
        var[2 * i + 1] = {
            let mut w = d;
            w[2] &= !BIT31;
            w
        };
        for j in 0..8 {
            if j != 2 && var[2 * i][j] != var[2 * i + 1][j] {
                return Err("V0 and V1 differ outside word 2".into());
            }
        }
        if d[2] & BIT31 == 0 {
            return Err("the driver's own T# has bit 31 clear: V1 would not be the driver's".into());
        }
    }
    let nslots = 2 * views.len();
    let mut written = vec![0u8; pp.size0 as usize];
    std::ptr::copy_nonoverlapping(res_buf.ptr, written.as_mut_ptr(), pp.size0 as usize);
    for i in 0..NV {
        for j in 0..8 {
            let o = pp.off_img as usize + i * 32 + j * 4;
            written[o..o + 4].copy_from_slice(&var[i][j].to_le_bytes());
        }
    }
    std::ptr::copy_nonoverlapping(written.as_ptr(), res_buf.ptr, pp.size0 as usize);
    std::ptr::write_bytes(out_buf.ptr, 0xA5, out_buf.size as usize);
    cx.submit(|cb| {
        dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pp.pipe);
        let bi = [
            vk::DescriptorBufferBindingInfoEXT::default().address(res_buf.addr).usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT),
            vk::DescriptorBufferBindingInfoEXT::default().address(samp_buf.addr).usage(vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT),
        ];
        cx.db.cmd_bind_descriptor_buffers(cb, &bi);
        cx.db.cmd_set_descriptor_buffer_offsets(cb, vk::PipelineBindPoint::COMPUTE, pp.pl, 0, &[0, 1], &[0, 0]);
        for slot in 0..nslots {
            let (base, _) = views[slot / 2];
            // The fetch coordinates scale with the size of the view's first level.
            let pc: [u32; 8] = [slot as u32, (slot * VAR_WORDS) as u32, (tx.w >> base).max(1), (tx.h >> base).max(1), 1, 0, 0, 0];
            let bytes: Vec<u8> = pc.iter().flat_map(|w| w.to_le_bytes()).collect();
            dev.cmd_push_constants(cb, pp.pl, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
            dev.cmd_dispatch(cb, 64, NZ as u32, 1);
        }
    })?;
    let readback_ok = std::slice::from_raw_parts(res_buf.ptr, pp.size0 as usize) == &written[..] && std::slice::from_raw_parts(res_buf.ptr.add(pp.off_sbuf as usize), sb.len()) == sb;
    println!("  {}: descriptor buffer read back equal to what was written: {readback_ok}", tx.name);
    if !readback_ok {
        return Err("descriptor buffer changed under the dispatch".into());
    }
    let o: &[u32] = std::slice::from_raw_parts(out_buf.ptr as *const u32, NV * VAR_WORDS);
    let vo = |i: usize| &o[i * VAR_WORDS..(i + 1) * VAR_WORDS];
    let mut rows = Vec::new();
    let mut hashes = Vec::new();
    for i in 0..nslots {
        hashes.push(fnv(vo(i)));
    }
    for (i, &(base, cnt)) in views.iter().enumerate() {
        let (v1, v0) = (vo(2 * i), vo(2 * i + 1));
        let dz = diff_z(v0, v1);
        let mut r = ReadRow { name: format!("{} base {base} levels {cnt}", tx.name), ..Default::default() };
        r.sample = dz[..NS * NL].iter().sum();
        r.gather = dz[NS * NL..NS * NL + NS].iter().sum();
        for m in 0..NF {
            let n = dz[NS * NL + NS + m];
            if (m as u32) < cnt {
                r.fetch += n;
            } else {
                r.fetch_oor += n;
            }
        }
        r.hashes = [hashes[2 * i], hashes[2 * i + 1]];
        r.dcc = var[2 * i][6] & (1 << 21) != 0;
        // The CPU: the view's first level is mip 0 of a texture whose data is level `base`'s.
        let tk = Tex { w: (tx.w >> base).max(1), h: (tx.h >> base).max(1), mips: cnt, lvl0: base, ..*tx };
        let lods = if cnt == 1 { 0..NL } else { 0..3 };
        let mut cpu = Res::default();
        let mut parts = Vec::new();
        for (nm, o) in [("V1", v1), ("V0", v0)] {
            let f = chk_fetch(&tk, o, cnt as usize);
            let (gd, gt) = (chk_gather(&tk, o, 0, 0..4), chk_gather(&tk, o, 0, 4..6));
            let (sd, st) = (chk_sample(&tk, o, &[0, 2], lods.clone()), chk_sample(&tk, o, &[4], lods.clone()));
            parts.push(format!("{nm} fetch {} | gather driver S# {} title S# {} | nearest sample driver S# {} title S#4 {}", f.s(), gd.s(), gt.s(), sd.s(), st.s()));
            for x in [&f, &gd, &gt, &sd, &st] {
                cpu.add(x);
            }
        }
        r.cpu_bad = cpu.bad;
        r.cpu_n = cpu.n;
        println!(
            "  {}: V0 vs V1 differing texels: sample {}/{} gather {}/{} fetch {}/{} (fetch of levels past the view, not data: {}) | CPU {}",
            r.name,
            r.sample,
            NS * NL * GRID,
            r.gather,
            NS * GRID,
            r.fetch,
            cnt as usize * GRID,
            r.fetch_oor,
            parts.join(" || ")
        );
        if r.sample + r.gather + r.fetch + r.fetch_oor != 0 {
            let td = outdir.join(format!("{}-{}-{}", tx.name, base, cnt));
            std::fs::create_dir_all(&td).ok();
            std::fs::write(td.join("out.V1.bin"), words_bytes(v1)).ok();
            std::fs::write(td.join("out.V0.bin"), words_bytes(v0)).ok();
        }
        rows.push(r);
    }
    std::fs::write(outdir.join(format!("{}.t#.bin", tx.name)), var.iter().take(nslots).flat_map(|w| words_bytes(w)).collect::<Vec<u8>>()).ok();
    for v in vks {
        dev.destroy_image_view(v, None);
    }
    dev.destroy_image(img, None);
    dev.free_memory(imem, None);
    Ok((rows, hashes))
}

// ---------------------------------------------------------------------------------------------
// Part 2: stores, (b)
// ---------------------------------------------------------------------------------------------

#[derive(Default)]
struct StoreRow {
    level: u32,
    /// Bytes differing between the image written through V0 and the one written through V1, over every level.
    ab_differ: u64,
    /// Wrong texels against the CPU pattern in the levels 0..=level (both images), and in the levels after (the clear).
    wrong_written: u64,
    wrong_untouched: u64,
    bytes: u64,
}

unsafe fn run_store(cx: &Ctx, outdir: &Path) -> R<(Vec<StoreRow>, u64)> {
    let dev = &cx.dev;
    if cx.sz_simg != 32 {
        return Err(format!("storage image descriptor is {} bytes, not 32", cx.sz_simg));
    }
    let stages = vk::ShaderStageFlags::COMPUTE;
    let l0 = [vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).descriptor_count(1).stage_flags(stages)];
    let sl0 = ve(dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().flags(vk::DescriptorSetLayoutCreateFlags::DESCRIPTOR_BUFFER_EXT).bindings(&l0), None), "store dsl")?;
    let pcr = [vk::PushConstantRange::default().stage_flags(stages).offset(0).size(16)];
    let sls = [sl0];
    let pl = ve(dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&sls).push_constant_ranges(&pcr), None), "store pipeline layout")?;
    let code = build_store_shader();
    if let Ok(val) = std::env::var("RL_SPIRV_VAL") {
        let p = std::env::temp_dir().join(format!("rlprobe4-store-{}.spv", std::process::id()));
        std::fs::write(&p, words_bytes(&code)).ok();
        let o = std::process::Command::new(&val).args(["--target-env", "vulkan1.3"]).arg(&p).output();
        let _ = std::fs::remove_file(&p);
        println!("spirv-val store shader: {:?}", o.map(|o| (o.status.code(), String::from_utf8_lossy(&o.stderr).to_string())));
    }
    let sm = ve(dev.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None, Site::Test), "store shader module")?;
    let ci = [vk::ComputePipelineCreateInfo::default().flags(vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT).stage(vk::PipelineShaderStageCreateInfo::default().stage(stages).module(sm).name(c"main")).layout(pl)];
    let pipe = dev.work_compute_pipelines(vk::PipelineCache::null(), &ci, None, Site::Test).map_err(|(_, e)| format!("create store pipeline: {e:?}"))?[0];
    dev.destroy_shader_module(sm, None);
    let set_size = align_up(cx.db.get_descriptor_set_layout_size(sl0), cx.desc_align);
    let set_off = cx.db.get_descriptor_set_layout_binding_offset(sl0, 0);
    let nsets = 2 * MIPS4 as u64;
    let desc_buf = cx.buf(set_size * nsets, vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT, true)?;
    // Two images: A is written through bit 31 = 0, B through bit 31 = 1.
    let mk = || -> R<(vk::Image, vk::DeviceMemory)> {
        let img = ve(
            dev.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R32_SFLOAT)
                    .extent(vk::Extent3D { width: W4, height: H4, depth: 1 })
                    .mip_levels(MIPS4)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
                    .initial_layout(vk::ImageLayout::UNDEFINED),
                None,
            ),
            "store image",
        )?;
        let rq = dev.get_image_memory_requirements(img);
        let mt = cx.mem_type(rq.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL).ok_or("no device-local type")?;
        let mem = ve(dev.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(rq.size).memory_type_index(mt), None), "alloc store image")?;
        ve(dev.bind_image_memory(img, mem, 0), "bind store image")?;
        Ok((img, mem))
    };
    let ims = [mk()?, mk()?];
    let range = vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: 0, level_count: MIPS4, base_array_layer: 0, layer_count: 1 };
    let clear = vk::ClearColorValue { float32: [CLEAR_F, CLEAR_F, CLEAR_F, CLEAR_F] };
    cx.submit(|cb| {
        for (img, _) in &ims {
            let b1 = [vk::ImageMemoryBarrier::default().image(*img).subresource_range(range).old_layout(vk::ImageLayout::UNDEFINED).new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
            dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TOP_OF_PIPE, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &b1);
            dev.cmd_clear_color_image(cb, *img, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &clear, &[range]);
            let b2 = [vk::ImageMemoryBarrier::default().image(*img).subresource_range(range).old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL).new_layout(vk::ImageLayout::GENERAL).src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::SHADER_READ).src_queue_family_index(vk::QUEUE_FAMILY_IGNORED).dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)];
            dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[], &[], &b2);
        }
    })?;
    // Descriptors: set 2k = image A level k with bit 31 = 0, set 2k + 1 = image B level k with the driver's bit 31 = 1.
    let mut views = Vec::new();
    for k in 0..MIPS4 {
        for (n, (img, _)) in ims.iter().enumerate() {
            let v = ve(
                dev.create_image_view(
                    &vk::ImageViewCreateInfo::default().image(*img).view_type(vk::ImageViewType::TYPE_2D).format(vk::Format::R32_SFLOAT).subresource_range(vk::ImageSubresourceRange { aspect_mask: vk::ImageAspectFlags::COLOR, base_mip_level: k, level_count: 1, base_array_layer: 0, layer_count: 1 }),
                    None,
                ),
                "store view",
            )?;
            views.push(v);
            let ii = vk::DescriptorImageInfo::default().image_view(v).image_layout(vk::ImageLayout::GENERAL);
            let gi = vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::STORAGE_IMAGE).data(vk::DescriptorDataEXT { p_storage_image: &ii });
            let mut raw = [0u8; 32];
            cx.db.get_descriptor(&gi, &mut raw);
            let mut w = [0u32; 8];
            for i in 0..8 {
                w[i] = u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap());
            }
            if w[2] & BIT31 == 0 {
                return Err("the driver's own storage T# has bit 31 clear".into());
            }
            println!("  store level {k} {}: driver storage T# {}", if n == 0 { "A (V0 patched)" } else { "B (V1 as is)" }, hex8(&w));
            if n == 0 {
                w[2] &= !BIT31;
            }
            let at = (2 * k as u64 + n as u64) * set_size + set_off;
            for (i, x) in w.iter().enumerate() {
                std::ptr::copy_nonoverlapping(x.to_le_bytes().as_ptr(), desc_buf.ptr.add(at as usize + i * 4), 4);
            }
        }
    }
    // The readback buffers: every level of an image, packed.
    let level_bytes: Vec<u64> = (0..MIPS4).map(|l| ((W4 >> l).max(1) as u64) * ((H4 >> l).max(1) as u64) * 4).collect();
    let total: u64 = level_bytes.iter().sum();
    let mut offs = Vec::new();
    let mut acc = 0u64;
    for b in &level_bytes {
        offs.push(acc);
        acc += b;
    }
    let rb = [cx.buf(total, vk::BufferUsageFlags::TRANSFER_DST, false)?, cx.buf(total, vk::BufferUsageFlags::TRANSFER_DST, false)?];
    let regions: Vec<vk::BufferImageCopy> = (0..MIPS4)
        .map(|l| {
            vk::BufferImageCopy::default()
                .buffer_offset(offs[l as usize])
                .image_subresource(vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: l, base_array_layer: 0, layer_count: 1 })
                .image_extent(vk::Extent3D { width: (W4 >> l).max(1), height: (H4 >> l).max(1), depth: 1 })
        })
        .collect();
    let mut rows = Vec::new();
    let mut hasher = 0xcbf2_9ce4_8422_2325u64;
    for k in 0..MIPS4 {
        cx.submit(|cb| {
            dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            let bi = [vk::DescriptorBufferBindingInfoEXT::default().address(desc_buf.addr).usage(vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT)];
            cx.db.cmd_bind_descriptor_buffers(cb, &bi);
            for n in 0..2u64 {
                cx.db.cmd_set_descriptor_buffer_offsets(cb, vk::PipelineBindPoint::COMPUTE, pl, 0, &[0], &[(2 * k as u64 + n) * set_size]);
                let (pw, ph) = ((W4 >> k).max(1), (H4 >> k).max(1));
                let pc: [u32; 4] = [pw, ph, k, 0];
                let bytes: Vec<u8> = pc.iter().flat_map(|w| w.to_le_bytes()).collect();
                dev.cmd_push_constants(cb, pl, stages, 0, &bytes);
                dev.cmd_dispatch(cb, pw.div_ceil(8), ph.div_ceil(8), 1);
            }
            let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
            dev.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &mb, &[], &[]);
            for (n, (img, _)) in ims.iter().enumerate() {
                dev.cmd_copy_image_to_buffer(cb, *img, vk::ImageLayout::GENERAL, rb[n].buf, &regions);
            }
        })?;
        let a = std::slice::from_raw_parts(rb[0].ptr, total as usize);
        let b = std::slice::from_raw_parts(rb[1].ptr, total as usize);
        let mut row = StoreRow { level: k, bytes: total, ..Default::default() };
        row.ab_differ = a.iter().zip(b.iter()).filter(|(x, y)| x != y).count() as u64;
        for (img, data) in [(0, a), (1, b)] {
            let _ = img;
            for l in 0..MIPS4 {
                let (w, h) = ((W4 >> l).max(1), (H4 >> l).max(1));
                for y in 0..h {
                    for x in 0..w {
                        let o = (offs[l as usize] + 4 * (y as u64 * w as u64 + x as u64)) as usize;
                        let got = u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
                        if l <= k {
                            if got != store_val(x, y, l).to_bits() {
                                row.wrong_written += 1;
                            }
                        } else if got != CLEAR_F.to_bits() {
                            row.wrong_untouched += 1;
                        }
                    }
                }
            }
        }
        hasher = (hasher ^ fnv(&data_words(a))).wrapping_mul(0x100_0000_01b3);
        println!("  store level {k} (bit 31 = 0 through A, = 1 through B): bytes differing A vs B over all 9 levels {} of {total}; texels wrong against the CPU pattern in levels 0..={k}: {} (of {} x2); texels of levels {}..9 not the clear value: {}", row.ab_differ, row.wrong_written, level_bytes[..=k as usize].iter().sum::<u64>() / 4, k + 1, row.wrong_untouched);
        if row.ab_differ != 0 || row.wrong_written != 0 || row.wrong_untouched != 0 {
            let td = outdir.join(format!("store-level-{k}"));
            std::fs::create_dir_all(&td).ok();
            std::fs::write(td.join("A.bin"), a).ok();
            std::fs::write(td.join("B.bin"), b).ok();
        }
        rows.push(row);
    }
    for b in rb {
        cx.free_buf(b);
    }
    for v in views {
        dev.destroy_image_view(v, None);
    }
    for (img, mem) in ims {
        dev.destroy_image(img, None);
        dev.free_memory(mem, None);
    }
    dev.destroy_pipeline(pipe, None);
    dev.destroy_pipeline_layout(pl, None);
    dev.destroy_descriptor_set_layout(sl0, None);
    cx.free_buf(desc_buf);
    Ok((rows, hasher))
}

fn data_words(b: &[u8]) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}

// ---------------------------------------------------------------------------------------------
// One run and the test
// ---------------------------------------------------------------------------------------------

struct RunOut {
    rows: Vec<ReadRow>,
    hashes: Vec<Vec<u64>>,
    store: Vec<StoreRow>,
    store_hash: u64,
}

unsafe fn run_once4(run: usize, outdir: &Path) -> R<RunOut> {
    let cx = Ctx::new()?;
    println!("run {run}: {}", cx.info);
    let dev = &cx.dev;
    let pp = read_pipe(&cx)?;
    println!("  layout: set0 size {} images@{} storage@{}; set1 size {} samplers@{}", pp.size0, pp.off_img, pp.off_sbuf, pp.size1, pp.off_samp);
    let res_buf = cx.buf(pp.size0.max(4096), vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT, true)?;
    let samp_buf = cx.buf(pp.size1.max(4096), vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT, true)?;
    let out_buf = cx.buf((NV * VAR_WORDS * 4) as u64, vk::BufferUsageFlags::STORAGE_BUFFER, true)?;
    let mk = |mag: vk::Filter, mode: vk::SamplerAddressMode| -> R<vk::Sampler> {
        ve(
            dev.create_sampler(
                &vk::SamplerCreateInfo::default().mag_filter(mag).min_filter(mag).mipmap_mode(if mag == vk::Filter::LINEAR { vk::SamplerMipmapMode::LINEAR } else { vk::SamplerMipmapMode::NEAREST }).address_mode_u(mode).address_mode_v(mode).address_mode_w(mode).min_lod(0.0).max_lod(16.0).border_color(vk::BorderColor::FLOAT_TRANSPARENT_BLACK),
                None,
            ),
            "sampler",
        )
    };
    let smps = [mk(vk::Filter::NEAREST, vk::SamplerAddressMode::CLAMP_TO_EDGE)?, mk(vk::Filter::LINEAR, vk::SamplerAddressMode::CLAMP_TO_EDGE)?, mk(vk::Filter::NEAREST, vk::SamplerAddressMode::REPEAT)?, mk(vk::Filter::LINEAR, vk::SamplerAddressMode::REPEAT)?];
    let mut sdesc: Vec<[u32; 4]> = Vec::new();
    for s in smps {
        sdesc.push(cx.sampler_desc(s)?);
    }
    for t in TITLE_S {
        sdesc.push(t);
    }
    println!("  samplers (words): {}", sdesc.iter().map(|w| hex8(w)).collect::<Vec<_>>().join(" | "));
    for (i, w) in sdesc.iter().enumerate() {
        for j in 0..4 {
            std::ptr::copy_nonoverlapping(w[j].to_le_bytes().as_ptr(), samp_buf.ptr.add(pp.off_samp as usize + i * 16 + j * 4), 4);
        }
    }
    let ai = vk::DescriptorAddressInfoEXT::default().address(out_buf.addr).range(out_buf.size).format(vk::Format::UNDEFINED);
    let gi = vk::DescriptorGetInfoEXT::default().ty(vk::DescriptorType::STORAGE_BUFFER).data(vk::DescriptorDataEXT { p_storage_buffer: &ai });
    let mut sb = vec![0u8; cx.sz_sbuf];
    cx.db.get_descriptor(&gi, &mut sb);
    std::ptr::copy_nonoverlapping(sb.as_ptr(), res_buf.ptr.add(pp.off_sbuf as usize), sb.len());
    // (a) the colour pyramid image: the chain and every single level.
    let r32 = Tex { id: 9, name: "r32f_512x256", fmt: vk::Format::R32_SFLOAT, w: W4, h: H4, d: 1, kind: Kind::D2, mips: MIPS4, cls: Cls::D32, color_attach: false, lvl0: 0 };
    let mut views: Vec<(u32, u32)> = vec![(0, MIPS4)];
    views.extend((0..MIPS4).map(|k| (k, 1)));
    assert_eq!(views.len(), VIEWS);
    let (mut rows, h1) = read_image(&cx, &pp, &res_buf, &samp_buf, &out_buf, &r32, false, &views, &sb, outdir)?;
    // (c) the depth image read through the depth view.
    let d32 = Tex { id: 10, name: "d32_1024x512", fmt: vk::Format::D32_SFLOAT, w: DW, h: DH, d: 1, kind: Kind::D2, mips: 1, cls: Cls::D32, color_attach: false, lvl0: 0 };
    let (r2, h2) = read_image(&cx, &pp, &res_buf, &samp_buf, &out_buf, &d32, true, &[(0, 1)], &sb, outdir)?;
    rows.extend(r2);
    // (b) the stores.
    let (store, store_hash) = run_store(&cx, outdir)?;
    for s in smps {
        dev.destroy_sampler(s, None);
    }
    dev.destroy_pipeline(pp.pipe, None);
    dev.destroy_pipeline_layout(pp.pl, None);
    dev.destroy_descriptor_set_layout(pp.sl0, None);
    dev.destroy_descriptor_set_layout(pp.sl1, None);
    cx.free_buf(res_buf);
    cx.free_buf(samp_buf);
    cx.free_buf(out_buf);
    dev.destroy_command_pool(cx.pool, None);
    dev.destroy_device(None);
    cx.inst.destroy_instance(None);
    Ok(RunOut { rows, hashes: vec![h1, h2], store, store_hash })
}

#[test]
#[ignore]
fn rl_probe4() {
    let root = probe_output_root(ROUND4_OUTPUT_ROOT_DEFAULT, std::env::var_os(OUTPUT_ROOT_ENV));
    std::fs::create_dir_all(&root).unwrap();
    let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_secs();
    let mut outs: Vec<RunOut> = Vec::new();
    let mut failed: Option<String> = None;
    for run in 0..2usize {
        let dir = root.join(format!("run{run}-{stamp}"));
        std::fs::create_dir(&dir).unwrap();
        match unsafe { run_once4(run, &dir) } {
            Ok(o) => outs.push(o),
            Err(e) => {
                println!("RUN {run} FAILED: {e}");
                failed = Some(e);
                break;
            }
        }
    }
    println!("--- summary ---");
    if let Some(f) = &failed {
        println!("UNKNOWN: a run failed ({f}); a device loss would be an effect that cannot be interpreted");
    }
    let mut pass_all = failed.is_none() && outs.len() == 2;
    for (r, o) in outs.iter().enumerate() {
        for row in &o.rows {
            let ok = row.sample == 0 && row.gather == 0 && row.fetch == 0 && row.fetch_oor == 0;
            let cpu = row.cpu_bad == 0 && row.cpu_n > 0;
            println!("run {r} READ {}: V0 = V1 in sample/gather/fetch (fetch past the view too): {ok} | CPU wrong {}/{} lookups | DCC enabled in the driver's T#: {}", row.name, row.cpu_bad, row.cpu_n, row.dcc);
            pass_all &= ok && cpu;
        }
        for s in &o.store {
            let ok = s.ab_differ == 0 && s.wrong_written == 0 && s.wrong_untouched == 0;
            println!("run {r} STORE level {}: A = B over every byte of every level, levels 0..={} = the pattern, the rest = the clear: {ok}", s.level, s.level);
            pass_all &= ok;
        }
    }
    if outs.len() == 2 {
        let (a, b) = (&outs[0], &outs[1]);
        let same_reads = a.hashes == b.hashes;
        let same_store = a.store_hash == b.store_hash;
        println!("run0 vs run1: every read output identical {same_reads}, store image bytes identical {same_store}");
        pass_all &= same_reads && same_store;
    }
    println!("ROUND4 ALL ROWS PASS (V0 bit-identical to V1 in 2 runs for every op and level): {pass_all}");
}
