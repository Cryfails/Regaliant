//! M1 compute-forms probe (test only, no product code): are the cross-lane forms of the portable lockstep
//! translation of the game's own compute words bit-identical to a CPU model written from AMD's RDNA2 ISA
//! reference guide, when run on this machine's AMD iGPU (vendor 0x1002, device 0x164E)?
//!
//! Own Vulkan device, no descriptor buffer. Each case is a small guest program (RDNA2 words, built by the helper
//! assembler below; each word is decoded back to its name as a check), lowered by `compute::lower` with the native
//! spec (wave64, the store's own path), run on the iGPU, and compared bit for bit with a CPU model of the guide.
//! The guest reads its inputs from a buffer, sets EXEC with `v_cmpx_lg_u32 0, v6` (a mask buffer), runs the form,
//! restores EXEC with `s_mov_b64 exec, -1` and stores every lane's result (masked lanes included).
//!
//! Guide: "RDNA 2" Instruction Set Architecture: Reference Guide, AMD, 30 November 2020 (gpuopen.com,
//! rdna2-shader-instruction-set-architecture.pdf; the page numbers are the guide's own "n of 283").
//!
//! Run: `cargo test -p dsport lane_probe -- --ignored --nocapture` (AMD iGPU only; never the NVIDIA card).
#![allow(clippy::all)]

use crate::gpu::native_pass::direct::store::compute::{ComputeCapture, ComputeRegs, lower, lower_unchecked_lanes, native_spec};
use crate::gpu::shaders;
use crate::gpu::native_pass::direct::work::{DeviceWork, Site};
use ash::vk;
use rdna::analysis::{Prov, ResKind};
use rdna::translate::{self as tr, BindingKind, ImageDim, NumClass, ResSpec};
use rdna::{Enc, decode};

type R<T> = Result<T, String>;

fn ve<T>(r: ash::prelude::VkResult<T>, what: &str) -> R<T> {
    r.map_err(|e| format!("{what}: {e:?}"))
}

// ---------------------------------------------------------------------------------------------
// STEP 0 (throwaway, kept): lower the six programs the plan names
// ---------------------------------------------------------------------------------------------

/// `DS_CW_DUMP=<folder of ComputeCapture files and .specs>`: lowers the six programs the plan names, wave64,
/// with the specs the title's descriptors give, and prints what each gives (the refusal name, or "translated, no
/// warning") and the cross-lane instruction forms each holds.
#[test]
#[ignore]
fn step0_lower_the_six() {
    let dir = std::path::PathBuf::from(std::env::var("DS_CW_DUMP").expect("DS_CW_DUMP")).join("compute");
    let want: [(u64, &str); 6] = [
        (0xd94082e9f222266c, "0x100892b200 fog"),
        (0xffafd65f8762677f, "0x10088ab600"),
        (0x9f792730c34856cf, "0x10088b8200"),
        (0x7baa4de7bb347fd5, "0x1008a08e00"),
        (0xb7df96780f5680ce, "0x1008a0f200"),
        (0xf33e47153550b458, "0x1008946900 (#1093)"),
    ];
    let mut seen = 0;
    for e in std::fs::read_dir(&dir).unwrap() {
        let path = e.unwrap().path();
        let c = ComputeCapture::read(&path).unwrap();
        let Some((_, name)) = want.iter().find(|w| w.0 == c.code_hash) else { continue };
        seen += 1;
        let insts = rdna::decode_program(&c.code).unwrap();
        let regs = ComputeRegs::read(&c.header).unwrap();
        let plan = rdna::analysis::analyze_opts(&insts, regs.user_sgprs() as u16, 0, false);
        let kinds: Vec<String> = plan.resources.iter().map(|r| format!("{:?}{}", r.kind, if r.formatted { "F" } else { "" })).collect();
        let side = std::fs::read_to_string(dir.parent().unwrap().join(format!("{:016x}.specs", c.code_hash))).unwrap();
        let specs: Vec<ResSpec> = plan.resources.iter().zip(side.lines()).map(|(r, line)| match r.kind {
            ResKind::Global => ResSpec::Global,
            ResKind::Sampler => ResSpec::Sampler,
            _ => parse_spec(line),
        }).collect();
        {
            let mut forms: std::collections::BTreeMap<String, u32> = Default::default();
            for i in insts.iter().filter(|i| rdna::cross_lane(i) || matches!(i.base_name(), Some(n) if n.contains("addtid") || n.starts_with("v_cmpx") || n.starts_with("v_cube") || n.starts_with("s_ff1") || n.starts_with("v_mbcnt") || n.starts_with("v_bcnt"))) {
                let ext = match i.ext {
                    rdna::Ext::Dpp16(d) => format!(" dpp16 ctrl {:#x} bc {} fi {} bank {:x} row {:x} src0 v{}", (d >> 8) & 0x1ff, (d >> 19) & 1, (d >> 18) & 1, (d >> 24) & 15, (d >> 28) & 15, d & 0xff),
                    rdna::Ext::Dpp8(d, fi) => format!(" dpp8 {d:#x} fi {fi}"),
                    _ => String::new(),
                };
                *forms.entry(format!("{}{ext}", i.name().unwrap_or("?"))).or_default() += 1;
            }
            for (f, n) in &forms {
                println!("STEP0FORM {name}: {f} x{n}");
            }
        }
        if let Some(o) = std::env::var_os("DS_CW_BIN") {
            let bytes: Vec<u8> = c.code.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&o).join(format!("{:016x}.bin", c.code_hash)), bytes).unwrap();
        }
        let out = match lower(&c, true, Some(&specs)) {
            Ok(l) => format!("translated, no warning (spirv {} words, warnings {:?})", l.spirv.len(), l.warnings),
            Err(r) => format!("REFUSED {r}"),
        };
        println!("STEP0 {name} code {:016x} header {} local {:?} rsrc2 {:#x} resources {kinds:?}: {out}", c.code_hash, c.header.len(), regs.num_thread, regs.rsrc2);
    }
    println!("STEP0 seen {seen} of 6");
}

fn parse_spec(line: &str) -> ResSpec {
    let line = line.strip_prefix("TABLE64 [Some(").unwrap_or(line);
    let line = line.strip_prefix("Ok(").unwrap_or(line);
    if let Some(rest) = line.strip_prefix("Buffer { format: ") {
        let (f, rest) = rest.split_once(", dst_sel: ").unwrap();
        let d = rest.split(' ').next().unwrap();
        return ResSpec::Buffer { format: f.parse().unwrap(), dst_sel: d.parse().unwrap() };
    }
    let rest = line.strip_prefix("Image { dim: ").unwrap_or_else(|| panic!("spec line {line}"));
    let (dim, rest) = rest.split_once(", class: ").unwrap();
    let (class, rest) = rest.split_once(", depth: ").unwrap();
    let depth = rest.starts_with("true");
    let dim = match dim {
        "D1" => ImageDim::D1, "D2" => ImageDim::D2, "D3" => ImageDim::D3, "Cube" => ImageDim::Cube, "D1Array" => ImageDim::D1Array,
        "D2Array" => ImageDim::D2Array, "D2Msaa" => ImageDim::D2Msaa, "D2MsaaArray" => ImageDim::D2MsaaArray, "CubeArray" => ImageDim::CubeArray,
        other => panic!("dim {other}"),
    };
    let class = match class { "Float" => NumClass::Float, "Sint" => NumClass::Sint, "Uint" => NumClass::Uint, o => panic!("class {o}") };
    ResSpec::Image { dim, class, depth }
}

// ---------------------------------------------------------------------------------------------
// A small assembler: encodings by field layout (RDNA2 guide chapter 13), opcodes found by name through the decoder
// ---------------------------------------------------------------------------------------------

pub(crate) mod asm {
    use super::*;

    pub const EXEC: u32 = 126;
    pub const VCC: u32 = 106;
    pub const M0: u32 = 124;
    pub const NEG1: u32 = 193;
    pub const ZERO: u32 = 128;
    pub const fn v(n: u32) -> u32 { 256 + n }
    pub const fn k(n: u32) -> u32 { 128 + n }

    fn template(enc: Enc) -> (u32, u32, u32, usize) {
        // (base word, op shift, op count, words in the instruction)
        match enc {
            Enc::Sop1 => (0xBE80_0000, 8, 256, 1),
            Enc::Sop2 => (0x8000_0000, 23, 128, 1),
            Enc::Sopk => (0xB000_0000, 23, 32, 1),
            Enc::Sopc => (0xBF00_0000, 16, 128, 1),
            Enc::Sopp => (0xBF80_0000, 16, 128, 1),
            Enc::Vop1 => (0x7E00_0000, 9, 256, 1),
            Enc::Vop2 => (0x0000_0000, 25, 64, 1),
            Enc::Vopc => (0x7C00_0000, 17, 256, 1),
            Enc::Vop3 => (0xD400_0000, 16, 1024, 2),
            Enc::Mubuf => (0xE000_0000, 18, 256, 2),
            Enc::Ds => (0xD800_0000, 18, 256, 2),
            _ => panic!("no template"),
        }
    }

    /// The opcode of `name` in `enc` (the decoder's own table: the same names the translator dispatches on).
    pub fn op(enc: Enc, name: &str) -> u32 {
        let (base, shift, count, _) = template(enc);
        for op in 0..count {
            let w = [base | (op << shift), 0, 0];
            if let Ok(i) = decode(&w, 0) {
                if i.enc == enc && i.name() == Some(name) {
                    return op;
                }
            }
        }
        panic!("opcode {name} not found in {enc:?}")
    }

    pub fn sop1(name: &str, sdst: u32, ssrc0: u32) -> Vec<u32> {
        vec![0xBE80_0000 | sdst << 16 | op(Enc::Sop1, name) << 8 | ssrc0]
    }
    pub fn sopk(name: &str, sdst: u32, imm: u32) -> Vec<u32> {
        vec![0xB000_0000 | op(Enc::Sopk, name) << 23 | sdst << 16 | (imm & 0xFFFF)]
    }
    pub fn sop2(name: &str, sdst: u32, s0: u32, s1: u32) -> Vec<u32> {
        vec![0x8000_0000 | op(Enc::Sop2, name) << 23 | sdst << 16 | s1 << 8 | s0]
    }
    pub fn sopp(name: &str, imm: u32) -> Vec<u32> {
        vec![0xBF80_0000 | op(Enc::Sopp, name) << 16 | imm]
    }
    pub fn vop1(name: &str, vdst: u32, src0: u32) -> Vec<u32> {
        vec![0x7E00_0000 | vdst << 17 | op(Enc::Vop1, name) << 9 | src0]
    }
    pub fn vop2(name: &str, vdst: u32, src0: u32, vsrc1: u32) -> Vec<u32> {
        vec![op(Enc::Vop2, name) << 25 | vdst << 17 | (vsrc1 & 0xFF) << 9 | src0]
    }
    /// VOP2 with src0 a DPP16 word: (vdst, dpp source VGPR, vsrc1, ctrl, bound_ctrl, fetch_inactive, bank mask, row mask).
    pub fn vop2_dpp(name: &str, vdst: u32, dsrc: u32, vsrc1: u32, ctrl: u32, bc: u32, fi: u32, bank: u32, row: u32) -> Vec<u32> {
        vec![
            op(Enc::Vop2, name) << 25 | vdst << 17 | (vsrc1 & 0xFF) << 9 | 250,
            dsrc | ctrl << 8 | fi << 18 | bc << 19 | bank << 24 | row << 28,
        ]
    }
    pub fn vop1_dpp(name: &str, vdst: u32, dsrc: u32, ctrl: u32, bc: u32, fi: u32, bank: u32, row: u32) -> Vec<u32> {
        vec![
            0x7E00_0000 | vdst << 17 | op(Enc::Vop1, name) << 9 | 250,
            dsrc | ctrl << 8 | fi << 18 | bc << 19 | bank << 24 | row << 28,
        ]
    }
    pub fn vopc(name: &str, src0: u32, vsrc1: u32) -> Vec<u32> {
        vec![0x7C00_0000 | op(Enc::Vopc, name) << 17 | (vsrc1 & 0xFF) << 9 | src0]
    }
    pub fn vop3(name: &str, vdst: u32, s0: u32, s1: u32, s2: u32, opsel: u32) -> Vec<u32> {
        vec![0xD400_0000 | op(Enc::Vop3, name) << 16 | opsel << 11 | vdst, s0 | s1 << 9 | s2 << 18]
    }
    pub fn buffer(name: &str, vdata: u32, vaddr: u32, srsrc_sgpr: u32, offen: bool, offset: u32) -> Vec<u32> {
        vec![
            0xE000_0000 | op(Enc::Mubuf, name) << 18 | u32::from(offen) << 12 | offset,
            vaddr | vdata << 8 | (srsrc_sgpr / 4) << 16 | 128 << 24,
        ]
    }
    pub fn ds(name: &str, addr: u32, d0: u32, vdst: u32, off0: u32, off1: u32) -> Vec<u32> {
        vec![0xD800_0000 | op(Enc::Ds, name) << 18 | off1 << 8 | off0, addr | d0 << 8 | vdst << 24]
    }

    /// Decodes `words` back and returns the instruction names (the check that every word is the instruction meant).
    pub fn names(words: &[u32]) -> Vec<String> {
        rdna::decode_program(words).unwrap().iter().map(|i| i.name().unwrap_or("?").to_string()).collect()
    }
}

// ---------------------------------------------------------------------------------------------
// Vulkan device on the AMD iGPU
// ---------------------------------------------------------------------------------------------

struct Ctx {
    _entry: ash::Entry,
    inst: ash::Instance,
    dev: ash::Device,
    q: vk::Queue,
    mp: vk::PhysicalDeviceMemoryProperties,
    pool: vk::CommandPool,
    sg_min: u32,
    sg_max: u32,
    info: String,
}

struct Buf {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut u8,
    size: u64,
}

impl Ctx {
    unsafe fn new() -> R<Ctx> {
        let entry = ve(ash::Entry::load().map_err(|_| vk::Result::ERROR_INITIALIZATION_FAILED), "load")?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let inst = ve(entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None), "create_instance")?;
        let pds = ve(inst.enumerate_physical_devices(), "enumerate")?;
        let mut pick = None;
        for &pd in &pds {
            let p = inst.get_physical_device_properties(pd);
            if p.vendor_id == 0x1002 && p.device_id == 0x164E {
                pick = Some((pd, p));
            }
        }
        let (pd, props) = pick.ok_or("no device 0x1002:0x164E")?;
        let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p12).push_next(&mut p13);
        inst.get_physical_device_properties2(pd, &mut p2);
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
        inst.get_physical_device_features2(pd, &mut f2);
        let qf = inst.get_physical_device_queue_family_properties(pd).iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)).ok_or("no queue")? as u32;
        let pri = [1.0f32];
        let qci = [vk::DeviceQueueCreateInfo::default().queue_family_index(qf).queue_priorities(&pri)];
        // Every feature the device offers is enabled: the translated modules ask for what they need.
        let dci = vk::DeviceCreateInfo::default().queue_create_infos(&qci).push_next(&mut f2);
        let dev = ve(inst.create_device(pd, &dci, None), "create_device")?;
        let q = dev.get_device_queue(qf, 0);
        let mp = inst.get_physical_device_memory_properties(pd);
        let pool = ve(dev.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(qf), None), "pool")?;
        let name = std::ffi::CStr::from_ptr(props.device_name.as_ptr()).to_string_lossy().into_owned();
        let drv = std::ffi::CStr::from_ptr(p12.driver_info.as_ptr()).to_string_lossy().into_owned();
        let info = format!(
            "device {name} {:04x}:{:04x}, Vulkan {}.{}.{}, driver {} ({}), subgroup sizes {}-{}, subgroupSizeControl {}",
            props.vendor_id, props.device_id,
            vk::api_version_major(props.api_version), vk::api_version_minor(props.api_version), vk::api_version_patch(props.api_version),
            props.driver_version, drv, p13.min_subgroup_size, p13.max_subgroup_size, f13.subgroup_size_control
        );
        Ok(Ctx { _entry: entry, inst, dev, q, mp, pool, sg_min: p13.min_subgroup_size, sg_max: p13.max_subgroup_size, info })
    }

    fn host_type(&self, bits: u32) -> R<u32> {
        let want = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        (0..self.mp.memory_type_count).find(|&i| bits & (1 << i) != 0 && self.mp.memory_types[i as usize].property_flags.contains(want)).ok_or_else(|| "no host memory type".to_string())
    }

    unsafe fn buf(&self, size: u64, usage: vk::BufferUsageFlags) -> R<Buf> {
        let size = size.max(16);
        let buf = ve(self.dev.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None), "create_buffer")?;
        let rq = self.dev.get_buffer_memory_requirements(buf);
        let ai = vk::MemoryAllocateInfo::default().allocation_size(rq.size).memory_type_index(self.host_type(rq.memory_type_bits)?);
        let mem = ve(self.dev.allocate_memory(&ai, None), "allocate_memory")?;
        ve(self.dev.bind_buffer_memory(buf, mem, 0), "bind")?;
        let ptr = ve(self.dev.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()), "map")? as *mut u8;
        std::ptr::write_bytes(ptr, 0, size as usize);
        Ok(Buf { buf, mem, ptr, size })
    }

    unsafe fn free_buf(&self, b: Buf) {
        self.dev.destroy_buffer(b.buf, None);
        self.dev.free_memory(b.mem, None);
    }
}

fn put_words(b: &Buf, words: &[u32]) {
    assert!(words.len() * 4 <= b.size as usize);
    unsafe { std::ptr::copy_nonoverlapping(words.as_ptr() as *const u8, b.ptr, words.len() * 4) };
}

fn get_words(b: &Buf, n: usize) -> Vec<u32> {
    let mut v = vec![0u32; n];
    unsafe { std::ptr::copy_nonoverlapping(b.ptr, v.as_mut_ptr() as *mut u8, n * 4) };
    v
}

/// The entry point's name in a SPIR-V module (the first OpEntryPoint).
fn entry_name(words: &[u32]) -> std::ffi::CString {
    let mut i = 5;
    while i < words.len() {
        let (wc, op) = ((words[i] >> 16) as usize, words[i] & 0xFFFF);
        if op == 15 {
            let bytes: Vec<u8> = words[i + 3..i + wc].iter().flat_map(|w| w.to_le_bytes()).take_while(|&b| b != 0).collect();
            return std::ffi::CString::new(bytes).unwrap();
        }
        i += wc.max(1);
    }
    panic!("no entry point")
}

/// A guest program to run: its code, user SGPRs, LDS size (units of 128 dwords), and its buffers: (the user SGPR its V#
/// starts at, initial words).
struct Guest<'a> {
    code: &'a [u32],
    user: &'a [u32],
    lds_units: u32,
    bufs: &'a [(u16, Vec<u32>)],
}

/// What a guest program was lowered to (by the store's own path), for a report.
struct Lowering {
    spirv_words: usize,
    warnings: Vec<String>,
    /// The invocations the group has past its threads (`Spec::lane_pad`).
    padded_lanes: u32,
}

/// Lowers (`compute::lower`, wave64, native spec) and runs `g` on the device with a required subgroup size
/// (None: the driver's default). Returns each buffer's words after the run.
unsafe fn run(ctx: &Ctx, g: &Guest, subgroup: Option<u32>) -> R<(Vec<Vec<u32>>, Lowering)> {
    run_group(ctx, g, subgroup, [64, 1, 1], true, false)
}

/// `run` for a group of `local` threads, wave64 or wave32; `checked`: lowered by `lower` (the cross-lane check runs) instead of
/// `lower_unchecked_lanes`.
unsafe fn run_group(ctx: &Ctx, g: &Guest, subgroup: Option<u32>, local: [u32; 3], wave64: bool, checked: bool) -> R<(Vec<Vec<u32>>, Lowering)> {
    let rsrc2 = 16 << 1 | g.lds_units << 15;
    let cap = ComputeCapture::from_dispatch_registers(g.code, 0x402c_0000, rsrc2, local).map_err(|e| e.to_string())?;
    let regs = ComputeRegs::read(&cap.header).map_err(|e| e.to_string())?;
    let insts = rdna::decode_program(&cap.code).map_err(|e| e.0)?;
    let plan = rdna::analysis::analyze_opts(&insts, regs.user_sgprs() as u16, 0, false);
    let specs: Vec<ResSpec> = plan.resources.iter().map(|r| match r.kind {
        ResKind::Buffer => ResSpec::Buffer { format: 0, dst_sel: 0 },
        ResKind::Global => ResSpec::Global,
        other => panic!("probe program uses {other:?}"),
    }).collect();
    let lowered = if checked { lower(&cap, wave64, Some(&specs)) } else { lower_unchecked_lanes(&cap, wave64, Some(&specs)) }.map_err(|e| format!("lower refused: {e}"))?;
    let mut spec = native_spec(&regs, wave64, specs.clone());
    spec.lane_pad = lowered.group_padded_lanes != 0;
    let translated = shaders::translate_code_unkept(&cap.code, cap.code_hash, spec)?;

    // The SGPR block: user data, resource info (bias 0, stride 0, bytes, no index limit), code base 0.
    let dwords = tr::sgpr_data_dwords(&translated.plan) as usize;
    let mut block = vec![0u32; dwords.next_multiple_of(4).max(tr::SGPR_DATA_USER as usize)];
    block[..g.user.len()].copy_from_slice(g.user);
    let ri = tr::res_info_offset(&translated.plan) as usize;
    let mut res_buf: Vec<Option<usize>> = Vec::new();
    for (i, r) in translated.plan.resources.iter().enumerate() {
        let found = match (&r.kind, r.dwords.first()) {
            (ResKind::Buffer, Some(Prov::User(base))) => g.bufs.iter().position(|b| b.0 == *base),
            _ => None,
        };
        let at = found.ok_or_else(|| format!("resource {i} of the probe program has no buffer"))?;
        block[ri + 4 * i + 2] = (g.bufs[at].1.len() * 4) as u32;
        block[ri + 4 * i + 3] = u32::MAX;
        res_buf.push(Some(at));
    }

    let store = vk::BufferUsageFlags::STORAGE_BUFFER;
    let ubo = ctx.buf((block.len() * 4) as u64, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
    put_words(&ubo, &block);
    let bufs: Vec<Buf> = g.bufs.iter().map(|(_, w)| { let b = ctx.buf((w.len() * 4) as u64, store)?; put_words(&b, w); Ok(b) }).collect::<R<Vec<Buf>>>()?;
    let wd = ctx.buf(tr::WATCHDOG_DWORDS as u64 * 4, store)?;

    // Layout and set from the program's own bindings.
    let program = &lowered.program;
    let lb: Vec<vk::DescriptorSetLayoutBinding> = program.bindings.iter().map(|b| vk::DescriptorSetLayoutBinding::default()
        .binding(b.slot).descriptor_type(vk::DescriptorType::from_raw(b.kind as i32)).descriptor_count(b.count).stage_flags(vk::ShaderStageFlags::COMPUTE)).collect();
    let set_layout = ve(ctx.dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&lb), None), "set layout")?;
    let layouts = [set_layout];
    let pl = ve(ctx.dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts), None), "pipeline layout")?;
    let sizes = [
        vk::DescriptorPoolSize::default().ty(vk::DescriptorType::UNIFORM_BUFFER).descriptor_count(4),
        vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(64),
    ];
    let pool = ve(ctx.dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None), "pool")?;
    let set = ve(ctx.dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts)), "set")?[0];
    let mut infos: Vec<(u32, vk::DescriptorType, vk::DescriptorBufferInfo)> = Vec::new();
    for b in &translated.out.bindings {
        let (ty, buf, size) = match b.kind {
            BindingKind::SgprUniform => (vk::DescriptorType::UNIFORM_BUFFER, ubo.buf, (block.len() * 4) as u64),
            BindingKind::Buffer(i) => {
                let at = res_buf[i].unwrap();
                (vk::DescriptorType::STORAGE_BUFFER, bufs[at].buf, bufs[at].size)
            }
            BindingKind::Watchdog => (vk::DescriptorType::STORAGE_BUFFER, wd.buf, wd.size),
            other => return Err(format!("probe cannot bind {other:?}")),
        };
        infos.push((b.binding, ty, vk::DescriptorBufferInfo { buffer: buf, offset: 0, range: size }));
    }
    let writes: Vec<vk::WriteDescriptorSet> = infos.iter().map(|(slot, ty, info)| vk::WriteDescriptorSet::default()
        .dst_set(set).dst_binding(*slot).descriptor_type(*ty).buffer_info(std::slice::from_ref(info))).collect();
    ctx.dev.update_descriptor_sets(&writes, &[]);

    if let Some(d) = std::env::var_os("DS_CW_SPV") {
        let bytes: Vec<u8> = lowered.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        let _ = std::fs::write(std::path::Path::new(&d).join(format!("{:016x}.spv", cap.code_hash)), bytes);
    }
    let module = ve(ctx.dev.work_shader_module(&vk::ShaderModuleCreateInfo::default().code(&lowered.spirv), None, Site::Test), "shader module")?;
    let name = entry_name(&lowered.spirv);
    let mut req = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(subgroup.unwrap_or(0));
    let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(&name);
    if subgroup.is_some() {
        stage = stage.push_next(&mut req);
    }
    if subgroup == Some(32) {
        // The lane identity of the translation (`Spec::lane_identity`) needs 32-lane full subgroups.
        stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
    }
    let ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(pl);
    let pipe = ctx.dev.work_compute_pipelines(vk::PipelineCache::null(), &[ci], None, Site::Test).map_err(|(_, e)| format!("create_compute_pipelines: {e:?}"))?[0];

    let cb = ve(ctx.dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(ctx.pool).command_buffer_count(1)), "alloc cb")?[0];
    ve(ctx.dev.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)), "begin")?;
    ctx.dev.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
    ctx.dev.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, pl, 0, &[set], &[]);
    ctx.dev.cmd_dispatch(cb, 1, 1, 1);
    ve(ctx.dev.end_command_buffer(cb), "end")?;
    let cbs = [cb];
    ve(ctx.dev.queue_submit(ctx.q, &[vk::SubmitInfo::default().command_buffers(&cbs)], vk::Fence::null()), "queue_submit")?;
    ve(ctx.dev.queue_wait_idle(ctx.q), "queue_wait_idle")?;

    let out: Vec<Vec<u32>> = bufs.iter().zip(g.bufs).map(|(b, (_, w))| get_words(b, w.len())).collect();
    ctx.dev.free_command_buffers(ctx.pool, &cbs);
    ctx.dev.destroy_pipeline(pipe, None);
    ctx.dev.destroy_shader_module(module, None);
    ctx.dev.destroy_descriptor_pool(pool, None);
    ctx.dev.destroy_pipeline_layout(pl, None);
    ctx.dev.destroy_descriptor_set_layout(set_layout, None);
    for b in bufs {
        ctx.free_buf(b);
    }
    ctx.free_buf(ubo);
    ctx.free_buf(wd);
    Ok((out, Lowering { spirv_words: lowered.spirv.len(), warnings: lowered.warnings, padded_lanes: lowered.group_padded_lanes }))
}

// ---------------------------------------------------------------------------------------------
// Programs: prologue, body, epilogue
// ---------------------------------------------------------------------------------------------

use asm::{EXEC, M0, NEG1, VCC, ZERO, k, v};

const IN_WORDS: usize = 256; // A, B, C, D regions of 64 dwords
const OUT_WORDS: usize = 1024; // 16 regions of 64 dwords
const S_WAITCNT_VM0: u32 = 0xBF8C_3F70;

/// What one result region holds.
#[derive(Clone, Copy)]
enum Out {
    /// VGPR n, stored from every lane.
    V(u32),
    /// SGPR n, copied to VGPR 7 under the full EXEC and stored from every lane.
    S(u32),
}

/// Program: v2 = tid*4; v{a} = A[tid]; v3 = B[tid] (the old destination); v5 = C[tid]; v6 = D[tid] (the mask); EXEC =
/// the lanes whose mask is not 0 (`v_cmpx_lg_u32 0, v6`); `body`; EXEC = all; the outputs stored to regions 0, 1, ...
fn program(a_reg: u32, body: Vec<u32>, outs: &[Out], with_mask: bool) -> Vec<u32> {
    let mut p = Vec::new();
    p.extend(asm::vop2("v_lshlrev_b32", 2, k(2), v(0)));
    p.extend(asm::buffer("buffer_load_dword", a_reg, 2, 0, true, 0));
    p.extend(asm::buffer("buffer_load_dword", 3, 2, 0, true, 256));
    p.extend(asm::buffer("buffer_load_dword", 5, 2, 0, true, 512));
    p.extend(asm::buffer("buffer_load_dword", 6, 2, 0, true, 768));
    p.push(S_WAITCNT_VM0);
    if with_mask {
        p.extend(asm::vopc("v_cmpx_lg_u32", ZERO, v(6)));
    }
    p.extend(body);
    p.extend(asm::sop1("s_mov_b64", EXEC, NEG1));
    for (n, o) in outs.iter().enumerate() {
        let reg = match *o {
            Out::V(r) => r,
            Out::S(s) => {
                p.extend(asm::vop1("v_mov_b32", 7, s));
                7
            }
        };
        p.extend(asm::buffer("buffer_store_dword", reg, 2, 4, true, 256 * n as u32));
    }
    p.extend(asm::sopp("s_endpgm", 0));
    p
}

fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// EXEC patterns: (name, mask).
fn patterns() -> Vec<(String, u64)> {
    let mut v: Vec<(String, u64)> = vec![
        ("all_on".into(), !0),
        ("all_off".into(), 0),
        ("lane0".into(), 1),
        ("lane63".into(), 1 << 63),
        ("lanes31_32".into(), 1 << 31 | 1 << 32),
        ("even".into(), 0x5555_5555_5555_5555),
        ("odd".into(), 0xAAAA_AAAA_AAAA_AAAA),
        ("low32".into(), 0xFFFF_FFFF),
        ("high32".into(), 0xFFFF_FFFF_0000_0000),
        ("half_rows02".into(), 0x0000_FFFF_0000_FFFF),
        ("half_rows13".into(), 0xFFFF_0000_FFFF_0000),
        ("all_but_lane15".into(), !(1u64 << 15)),
        ("all_but_lane16".into(), !(1u64 << 16)),
    ];
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    for i in 0..64 {
        // Half of the random patterns are dense, a quarter sparse.
        let mut m = xorshift(&mut s);
        if i % 4 == 1 { m |= xorshift(&mut s); }
        if i % 4 == 3 { m &= xorshift(&mut s); }
        v.push((format!("random{i}"), m));
    }
    v
}

/// The inputs of one run: A (64 random distinct words), B (old destination), C (second operand), D (the mask words).
struct Inputs {
    a: [u32; 64],
    b: [u32; 64],
    c: [u32; 64],
    exec: u64,
}

fn inputs(seed: u64, exec: u64, float: bool) -> Inputs {
    let mut s = seed | 1;
    let mut genv = |float: bool| -> [u32; 64] {
        let mut o = [0u32; 64];
        for x in o.iter_mut() {
            let r = xorshift(&mut s);
            *x = if float { (((r >> 20) % 20001) as f32 / 100.0 - 100.0 + 0.125).to_bits() } else { (r >> 16) as u32 | 1 };
        }
        o
    };
    Inputs { a: genv(float), b: genv(float), c: genv(float), exec }
}

fn in_buffer(i: &Inputs) -> Vec<u32> {
    let mut w = vec![0u32; IN_WORDS];
    w[0..64].copy_from_slice(&i.a);
    w[64..128].copy_from_slice(&i.b);
    w[128..192].copy_from_slice(&i.c);
    for n in 0..64 {
        w[192 + n] = ((i.exec >> n) & 1) as u32;
    }
    w
}

fn on(exec: u64, n: usize) -> bool {
    exec >> n & 1 != 0
}

// ---------------------------------------------------------------------------------------------
// Cases: a program, its user words, and the CPU model of the guide
// ---------------------------------------------------------------------------------------------

/// One expected output region: per lane Some(word) or None where the guide does not define the result.
type Region = Vec<Option<u32>>;

struct Case {
    name: String,
    /// The form of the translator's cross-lane instruction this case exercises, as `store::lanes` keys it.
    form: String,
    code: Vec<u32>,
    lds_units: u32,
    user: Vec<u32>,
    float: bool,
    model: Box<dyn Fn(&Inputs) -> Vec<Region>>,
}

fn all(v: [u32; 64]) -> Region {
    v.iter().map(|&x| Some(x)).collect()
}

fn scalar_region(x: u32) -> Region {
    vec![Some(x); 64]
}

/// The DPP16 source lane of lane `n` for a control, and whether it is inside the row (guide 13.3.9, Table 91, p.268).
fn dpp_src(ctrl: u32, n: usize) -> Option<usize> {
    let pos = n & 15;
    let row = n & !15;
    match ctrl {
        0x000..=0x0FF => Some((n & !3) | ((ctrl >> (2 * (n & 3))) & 3) as usize),
        0x101..=0x10F => { let c = (ctrl & 15) as usize; (pos < 16 - c).then(|| n + c) }
        0x111..=0x11F => { let c = (ctrl & 15) as usize; (pos >= c).then(|| n - c) }
        0x121..=0x12F => { let c = (ctrl & 15) as usize; Some(if pos >= c { n - c } else { n + 16 - c }) }
        0x140 => Some(row | (15 - pos)),
        0x141 => Some(row | (7 - (pos & 7)) | (pos & 8)),
        other => panic!("ctrl {other:#x} not modelled"),
    }
}

/// A DPP16 case: dest = op(dpp(A), C) for the active lanes. Guide 13.3.9 (p.267-268): FI 0 = "read zero for any inactive
/// lanes"; BC 0 = "do not write when source is out of range", 1 = "write" (the value read for an out-of-range source
/// is 0: LLVM AMDGPU modifier syntax, `bound_ctrl`, "Accessing data from an invalid lane will return zero."); the row/bank
/// masks are 0xF here.
fn dpp_case(name: &str, ctrl: u32, bc: u32, float: bool) -> Case {
    dpp_case_in(name, ctrl, bc, float, 0)
}

/// `inplace`: the game's reduction shape, `op v1, dpp(v1), v1` (the destination, the DPP source and the second operand are one register).
fn dpp_case_in(name: &str, ctrl: u32, bc: u32, float: bool, mode: u32) -> Case {
    let inplace = mode == 1;
    let (dst, vs1) = match mode { 1 => (1, 1), 2 => (3, 1), _ => (3, 5) };
    let body = if name == "v_mov_b32" { asm::vop1_dpp(name, dst, 1, ctrl, bc, 0, 0xF, 0xF) } else { asm::vop2_dpp(name, dst, 1, vs1, ctrl, bc, 0, 0xF, 0xF) };
    let form = format!("{name} dpp16 ctrl {ctrl:#x} bc {bc} fi 0 bank f row f{}", match mode { 1 => " in place", 2 => " v1 twice", _ => "" });
    let nm = name.to_string();
    Case {
        name: form.clone(), form, code: program(1, body, &[Out::V(dst)], true), lds_units: 0, user: vec![], float,
        model: Box::new(move |i| {
            let mut o = vec![None; 64];
            for n in 0..64 {
                let old = if inplace { i.a[n] } else { i.b[n] };
                let other = if mode != 0 { i.a[n] } else { i.c[n] };
                o[n] = if !on(i.exec, n) {
                    Some(old)
                } else {
                    // BC 1 with a source outside the row reads 0 (LLVM `bound_ctrl`) and writes.
                    match dpp_src(ctrl, n) {
                        None if bc == 0 => Some(old),
                        s => {
                            let src = match s { Some(s) if on(i.exec, s) => i.a[s], _ => 0 };
                            Some(match nm.as_str() {
                                "v_or_b32" => src | other,
                                "v_mov_b32" => src,
                                "v_sub_f32" => (f32::from_bits(src) - f32::from_bits(other)).to_bits(),
                                "v_add_f32" => (f32::from_bits(src) + f32::from_bits(other)).to_bits(),
                                "v_add_u32" => src.wrapping_add(other),
                                "v_min_f32" => f32::from_bits(src).min(f32::from_bits(other)).to_bits(),
                                "v_max_f32" => f32::from_bits(src).max(f32::from_bits(other)).to_bits(),
                                other => panic!("{other}"),
                            })
                        }
                    }
                };
            }
            vec![o]
        }),
    }
}

/// v_permlanex16_b32 v3, v1, -1, -1 opsel:2 (guide 12.12, p.186): lane selects all 15: D.lane[row*16+i] =
/// S0.lane[altrow*16+15] with altrow = {row[1], ~row[0]}. A source lane that is not in EXEC: the guide gives the FI bit
/// ("fetch inactive") no value for it, so the result is None.
fn permlane_case() -> Case {
    let body = asm::vop3("v_permlanex16_b32", 3, v(1), NEG1, NEG1, 2);
    Case {
        name: "v_permlanex16_b32 -1 -1 opsel 0x2".into(), form: "v_permlanex16_b32 opsel 0x2 sel -1 -1".into(),
        code: program(1, body, &[Out::V(3)], true), lds_units: 0, user: vec![], float: false,
        model: Box::new(|i| {
            let o = (0..64).map(|n| {
                if !on(i.exec, n) { return Some(i.b[n]); }
                let s = (((n >> 4) ^ 1) << 4) | 15;
                on(i.exec, s).then(|| i.a[s])
            }).collect();
            vec![o]
        }),
    }
}

/// v_readlane_b32 s28, v1, L (guide 12.12, p.183: "Lane is S1 % 64 if wave64 ... Ignores exec mask"), then
/// `v_mov_b32 v3, s28` under the pattern.
fn readlane_case(lane: u32) -> Case {
    let mut body = asm::vop3("v_readlane_b32_e64", 28, v(1), k(lane), 0, 0);
    body.extend(asm::vop1("v_mov_b32", 3, 28));
    Case {
        name: format!("v_readlane_b32 lane {lane}"), form: format!("v_readlane_b32 lane {lane}"),
        code: program(1, body, &[Out::V(3), Out::S(28)], true), lds_units: 0, user: vec![], float: false,
        model: Box::new(move |i| {
            let s = i.a[lane as usize];
            vec![(0..64).map(|n| Some(if on(i.exec, n) { s } else { i.b[n] })).collect(), scalar_region(s)]
        }),
    }
}

/// v_readfirstlane_b32 s28, v1 (guide 12.8, p.137: "Lane# = FindFirst1fromLSB(exec) (Lane# = 0 if exec is zero). Ignores
/// exec mask for the access.").
fn readfirstlane_case() -> Case {
    let mut body = asm::vop1("v_readfirstlane_b32", 28, v(1));
    body.extend(asm::vop1("v_mov_b32", 3, 28));
    Case {
        name: "v_readfirstlane_b32".into(), form: "v_readfirstlane_b32".into(),
        code: program(1, body, &[Out::V(3), Out::S(28)], true), lds_units: 0, user: vec![], float: false,
        model: Box::new(|i| {
            let l = if i.exec == 0 { 0 } else { i.exec.trailing_zeros() as usize };
            let s = i.a[l];
            vec![(0..64).map(|n| Some(if on(i.exec, n) { s } else { i.b[n] })).collect(), scalar_region(s)]
        }),
    }
}

/// ds_write_addtid_b32 / ds_read_addtid_b32 (guide 12.13, p.204): LDS[LDS_BASE + {OFFSET1,OFFSET0} + M0[15:0] + TID*4].
/// First every lane writes C under the full EXEC, then the active lanes write A, then every lane reads (full EXEC).
fn addtid_case(m0: u32, off: u32) -> Case {
    let mut body = Vec::new();
    // Under the pattern: the fill under the full EXEC comes first, so it is done before the cmpx: rebuilt below.
    body.extend(asm::sop1("s_mov_b32", M0, 10));
    body.extend(asm::ds("ds_write_addtid_b32", 0, 1, 0, off & 255, off >> 8));
    let mut p = Vec::new();
    p.extend(asm::vop2("v_lshlrev_b32", 2, k(2), v(0)));
    p.extend(asm::buffer("buffer_load_dword", 1, 2, 0, true, 0));
    p.extend(asm::buffer("buffer_load_dword", 3, 2, 0, true, 256));
    p.extend(asm::buffer("buffer_load_dword", 5, 2, 0, true, 512));
    p.extend(asm::buffer("buffer_load_dword", 6, 2, 0, true, 768));
    p.push(S_WAITCNT_VM0);
    p.extend(asm::sop1("s_mov_b32", M0, 10));
    p.extend(asm::ds("ds_write_addtid_b32", 0, 5, 0, off & 255, off >> 8)); // every lane writes C (full EXEC)
    p.extend(asm::vopc("v_cmpx_lg_u32", ZERO, v(6)));
    p.extend(asm::ds("ds_write_addtid_b32", 0, 1, 0, off & 255, off >> 8)); // the active lanes write A
    p.extend(asm::sop1("s_mov_b64", EXEC, NEG1));
    p.extend(asm::ds("ds_read_addtid_b32", 0, 0, 3, off & 255, off >> 8)); // every lane reads
    p.push(0xBF8C_C07F); // s_waitcnt lgkmcnt(0): the LDS read (the game's own 0xc07f)
    p.extend(asm::buffer("buffer_store_dword", 3, 2, 4, true, 0));
    p.extend(asm::sopp("s_endpgm", 0));
    Case {
        name: format!("ds_{{write,read}}_addtid_b32 m0 {m0} offset {off}"), form: "ds_write_addtid_b32 + ds_read_addtid_b32".into(),
        // The LDS holds the 64 lanes' words at M0 + offset (LDS_SIZE counts 128 dwords).
        code: p, lds_units: (m0 + off + 256).div_ceil(512).max(1), user: vec![0, 0, 0, 0, 0, 0, 0, 0, 0, 0, m0],
        float: false,
        model: Box::new(|i| vec![(0..64).map(|n| Some(if on(i.exec, n) { i.a[n] } else { i.c[n] })).collect()]),
    }
}


/// The source lane (inside the 32 lanes of lane `n`'s half) `ds_swizzle_b32` with `off` reads (guide 12.13.1 pseudocode).
fn swizzle_src(off: u32, n: usize) -> usize {
    let i = n & 31;
    let j = if off >= 0xE000 {
        let mask = off & 0x1F;
        let rev = (0..5).fold(0usize, |a, b| a | ((i >> b) & 1) << (4 - b));
        (rev >> mask.count_ones()) | (i & mask as usize)
    } else if off >= 0xC000 {
        // Guide 12.13.1 pseudocode: j = (i & mask) | ((i + rotate) & ~mask), the 5-bit lane number wrapping inside the half.
        let rot = ((off >> 5) & 0x1F) as usize;
        let rot = if off & 0x400 != 0 { (32 - rot) & 31 } else { rot };
        let mask = (off & 0x1F) as usize;
        (i & mask) | (((i + rot) & 31) & !mask)
    } else if off & 0x8000 != 0 {
        (i & !3) | ((off >> (2 * (i & 3))) & 3) as usize
    } else {
        ((((i as u32) & (off & 0x1F)) | ((off >> 5) & 0x1F)) ^ ((off >> 10) & 0x1F)) as usize
    };
    (n & 32) | j
}

/// ds_swizzle_b32 v3, v1 offset:`off` (guide 12.13.1): EXEC lanes read the source lane's v1, 0 where that lane is not in EXEC.
fn swizzle_case(off: u32) -> Case {
    let mut body = asm::ds("ds_swizzle_b32", 0, 1, 3, off & 255, off >> 8);
    body.push(0xBF8C_C07F);
    Case {
        name: format!("ds_swizzle_b32 offset {off:#x}"), form: format!("ds_swizzle_b32:{off:#x}"),
        code: program(1, body, &[Out::V(3)], true), lds_units: 0, user: vec![], float: false,
        model: Box::new(move |i| vec![(0..64).map(|n| {
            if !on(i.exec, n) { return Some(i.b[n]); }
            let j = swizzle_src(off, n);
            Some(if on(i.exec, j) { i.a[j] } else { 0 })
        }).collect()]),
    }
}

/// ds_bpermute_b32 / ds_permute_b32 v3, v5 (index), v1 (data) offset:`off0` (guide 10.4.4, 12.13): index (v5 + offset0) / 4 mod 32
/// inside the lane's half-wave. Backward: dst[n] = EXEC[src] ? a[src] : 0. Forward: the highest EXEC source lane naming the
/// lane writes it, 0 where none does.
fn permute_case(forward: bool, off0: u32) -> Case {
    let name = if forward { "ds_permute_b32" } else { "ds_bpermute_b32" };
    let mut body = asm::ds(name, 5, 1, 3, off0, 0);
    body.push(0xBF8C_C07F);
    Case {
        name: format!("{name} offset {off0}"), form: name.into(),
        code: program(1, body, &[Out::V(3)], true), lds_units: 0, user: vec![], float: false,
        model: Box::new(move |i| {
            let idx = |n: usize| (n & 32) | ((i.c[n].wrapping_add(off0) >> 2) & 31) as usize;
            let mut tmp = [0u32; 64];
            if forward {
                for n in 0..64 {
                    if on(i.exec, n) { tmp[idx(n)] = i.a[n]; }
                }
            }
            vec![(0..64).map(|n| {
                if !on(i.exec, n) { return Some(i.b[n]); }
                Some(if forward { tmp[n] } else { let s = idx(n); if on(i.exec, s) { i.a[s] } else { 0 } })
            }).collect()]
        }),
    }
}

/// The game's reduction block (0x10088ab600 at 0xc38..0xc88, the fog's at 0x5b0): EXEC set to all lanes (saving it in
/// VCC), `v_cndmask` of the lane's value, the four DPP row_shr OR steps, `v_permlanex16_b32 v0, v1, -1, -1`, the OR,
/// EXEC restored, the two `v_readlane_b32` of lanes 31 and 63, their OR, and the `s_ff1` of it. Guide: S_ORN2_SAVEEXEC_B64
/// "D.u64 = EXEC; EXEC = S0.u64 | ~EXEC" (12.3, p.117); the DPP scan "requires the EXEC mask to be set to all 1's"
/// (6.9, p.50).
pub(crate) fn reduce_words() -> Vec<u32> {
    let mut b = Vec::new();
    b.extend(asm::sop1("s_orn2_saveexec_b64", VCC, EXEC));
    b.push(S_WAITCNT_VM0);
    b.extend(asm::vop2("v_cndmask_b32", 1, ZERO, v(0)));
    for ctrl in [0x111, 0x112, 0x114, 0x118] {
        b.extend(asm::vop2_dpp("v_or_b32", 1, 1, 1, ctrl, 0, 0, 0xF, 0xF));
    }
    b.extend(asm::vop3("v_permlanex16_b32", 0, v(1), NEG1, NEG1, 2));
    b.extend(asm::vop2("v_or_b32", 1, v(1), 0));
    b.extend(asm::sop1("s_mov_b64", EXEC, VCC));
    b.extend(asm::vop3("v_readlane_b32_e64", 28, v(1), k(31), 0, 0));
    b.extend(asm::vop3("v_readlane_b32_e64", 29, v(1), k(63), 0, 0));
    b.extend(asm::sop2("s_or_b32", 86, 28, 29));
    b
}

/// Harness check: v0 (the thread id), v2 (its byte offset) and v1 (the lane's input) stored as they are.
fn sanity_case() -> Case {
    Case {
        name: "harness: v0, v2, v1 stored as they are".into(), form: "harness".into(),
        code: program(1, vec![], &[Out::V(0), Out::V(2), Out::V(1)], true), lds_units: 0, user: vec![], float: false,
        model: Box::new(|i| vec![(0..64).map(|n| Some(n as u32)).collect(), (0..64).map(|n| Some(4 * n as u32)).collect(), all(i.a)]),
    }
}

fn reduce_case() -> Case {
    let mut body = reduce_words();
    body.extend(asm::sop1("s_ff1_i32_b32", 87, 86));
    Case {
        name: "composite reduce (the game's OR-reduce, readlane 31/63, s_ff1)".into(), form: "composite reduce".into(),
        code: program(0, body, &[Out::V(1), Out::V(0), Out::S(28), Out::S(29), Out::S(86), Out::S(87)], true), lds_units: 0, user: vec![], float: false,
        model: Box::new(|i| {
            // v1 = lane's value if it was in EXEC else 0; four row_shr steps (BC 0: lanes shifted out of the row keep
            // their value); v0 = lane 15 of the other row of the 32; v1 |= v0.
            let mut v1: Vec<u32> = (0..64).map(|n| if on(i.exec, n) { i.a[n] } else { 0 }).collect();
            for c in [1usize, 2, 4, 8] {
                let old = v1.clone();
                for n in 0..64 {
                    if n & 15 >= c { v1[n] = old[n - c] | old[n]; }
                }
            }
            let v0: Vec<u32> = (0..64).map(|n| v1[(((n >> 4) ^ 1) << 4) | 15]).collect();
            for n in 0..64 { v1[n] |= v0[n]; }
            let (s28, s29) = (v1[31], v1[63]);
            let s86 = s28 | s29;
            let s87 = if s86 == 0 { u32::MAX } else { s86.trailing_zeros() };
            vec![v1.iter().map(|&x| Some(x)).collect(), v0.iter().map(|&x| Some(x)).collect(), scalar_region(s28), scalar_region(s29), scalar_region(s86), scalar_region(s87)]
        }),
    }
}

// ---------------------------------------------------------------------------------------------
// The report
// ---------------------------------------------------------------------------------------------

#[derive(Default, Clone)]
struct Tally {
    runs: u32,
    ok: u32,
    mismatch: u32,
    undef_only: u32,
    first: Option<String>,
}

fn compare(case: &Case, i: &Inputs, got: &[Vec<u32>]) -> (bool, bool, String) {
    // (all defined lanes equal, some lane undefined by the guide, first difference)
    let want = (case.model)(i);
    let (mut equal, mut undef, mut first) = (true, false, String::new());
    for (r, w) in want.iter().enumerate() {
        for n in 0..64 {
            match w[n] {
                None => undef = true,
                Some(x) if x != got[0][r * 64 + n] => {
                    if equal {
                        first = format!("region {r} lane {n}: got {:#010x} want {x:#010x}; got lanes 0-4 {:x?} want {:x?}; a {:x?} c {:x?}", got[0][r * 64 + n],
                            &got[0][r * 64..r * 64 + 5], &w[..5], &i.a[..5], &i.c[..5]);
                    }
                    equal = false;
                }
                _ => {}
            }
        }
    }
    (equal, undef, first)
}

unsafe fn run_case(ctx: &Ctx, case: &Case, subgroup: Option<u32>, only_all_on: bool) -> R<(Vec<(String, bool, bool, String)>, Lowering)> {
    let mut rows = Vec::new();
    let mut low = None;
    for (pn, exec) in patterns() {
        if only_all_on && pn != "all_on" { continue; }
        let inp = inputs(0xC0FFEE ^ exec, exec, case.float);
        let mut user = case.user.clone();
        user.resize(16, 0);
        let g = Guest { code: &case.code, user: &user, lds_units: case.lds_units, bufs: &[(0, in_buffer(&inp)), (4, vec![0xDEAD_BEEF; OUT_WORDS])] };
        let (out, lw) = run(ctx, &g, subgroup)?;
        low = Some(lw);
        let (eq, undef, first) = compare(case, &inp, &out[1..2]);
        rows.push((pn, eq, undef, first));
    }
    Ok((rows, low.unwrap()))
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    v.push(sanity_case());
    for ctrl in [0x111, 0x112, 0x114, 0x118] {
        v.push(dpp_case("v_or_b32", ctrl, 0, false));
        v.push(dpp_case("v_min_f32", ctrl, 0, true));
        v.push(dpp_case("v_max_f32", ctrl, 0, true));
        v.push(dpp_case_in("v_min_f32", ctrl, 0, true, 1));
        v.push(dpp_case_in("v_max_f32", ctrl, 0, true, 1));
    }
    // BC 1 on the shifts: the lanes whose source is outside the row read 0 and are written.
    for ctrl in [0x101, 0x108, 0x10F, 0x111, 0x118, 0x11F] {
        v.push(dpp_case("v_or_b32", ctrl, 1, false));
        v.push(dpp_case_in("v_add_u32", ctrl, 1, false, 1));
    }
    // The add forms of the title's and the 4-2's programs: the reduction shape `op v1, dpp(v1), v1`.
    v.push(dpp_case_in("v_add_f32", 0x111, 0, true, 1));
    v.push(dpp_case_in("v_add_u32", 0x111, 0, false, 1));
    v.push(dpp_case_in("v_add_f32", 0xb1, 1, true, 1));
    for ctrl in [0x128, 0xb1] {
        v.push(dpp_case("v_mov_b32", ctrl, 1, false));
        v.push(dpp_case("v_sub_f32", ctrl, 1, true));
        v.push(dpp_case_in("v_sub_f32", ctrl, 1, true, 2));
    }
    v.push(permlane_case());
    v.push(reduce_case());
    for l in [31, 63, 0, 17, 40, 1, 6, 11, 13] {
        v.push(readlane_case(l));
    }
    v.push(readfirstlane_case());
    // Every swizzle mode (and/or/xor, quad, FFT, rotate with and without a mask), both permutes.
    for off in [0x041F, 0x401F, 0x7C10, 0x0400 | 0x1F, 0x8000 | 0x1B, 0x8000 | 0xE4, 0xE000 | 0x10, 0xE000, 0xE000 | 0x1F, 0xC000 | 5 << 5, 0xC000 | 0x400 | 3 << 5, 0xC000 | 1 << 5, 0xC000 | 1 << 5 | 1, 0xC000 | 0x400 | 1 << 5 | 1, 0xC000 | 7 << 5 | 0x15, 0xC000 | 0x1F] {
        v.push(swizzle_case(off));
    }
    for off0 in [0, 4, 100] {
        v.push(permute_case(false, off0));
        v.push(permute_case(true, off0));
    }
    // (M0, offset1 << 8 | offset0): the first four as before, then the offset1 forms the title's and the 4-2's programs use (M0 0).
    for (m0, off) in [(0, 0), (128, 0), (0, 64), (256, 4), (0, 1 << 8), (0, 2 << 8), (0, 5 << 8), (0, 6 << 8), (0, 10 << 8)] {
        v.push(addtid_case(m0, off));
    }
    v
}

fn sub_groups(ctx: &Ctx) -> Vec<Option<u32>> {
    let mut v = vec![Some(32)];
    if ctx.sg_max >= 64 {
        v.push(Some(64));
    }
    v.push(None);
    v
}

/// The assembler against words the game's programs hold (read in the capture dumps): `v_readlane_b32 s24, v1, 31`
/// and `v_permlanex16_b32 v0, v1, -1, -1 opsel:0x2`.
#[test]
fn assembler_matches_the_games_words() {
    assert_eq!(asm::vop3("v_readlane_b32_e64", 24, v(1), k(31), 0, 0), vec![0xd760_0018, 0x0001_3f01]);
    assert_eq!(asm::vop3("v_readlane_b32_e64", 25, v(1), k(63), 0, 0), vec![0xd760_0019, 0x0001_7f01]);
    assert_eq!(asm::vop3("v_permlanex16_b32", 0, v(1), NEG1, NEG1, 2), vec![0xd778_1000, 0x0305_8301]);
    assert_eq!(asm::sopp("s_endpgm", 0), vec![0xbf81_0000]);
    assert_eq!(asm::sop1("s_mov_b32", 0, 128), vec![0xbe80_0380]);
    // Every body's words decode back to the names meant.
    for case in cases() {
        let n = asm::names(&case.code);
        assert!(n.iter().all(|x| x != "?"), "{}: {n:?}", case.name);
    }
}

/// The composite reduction block of `reduce_words`, word for word, against the game's program 0x10088ab600 (dump:
/// `DS_CW_DUMP`, its capture): the instructions at pc 0xc38 up to `s_or_b32 s86, s28, s29`.
#[test]
#[ignore]
fn reduce_words_equal_the_games() {
    let dir = std::path::PathBuf::from(std::env::var("DS_CW_DUMP").expect("DS_CW_DUMP")).join("compute");
    for e in std::fs::read_dir(&dir).unwrap() {
        let c = ComputeCapture::read(&e.unwrap().path()).unwrap();
        if c.code_hash != 0xffafd65f8762677f { continue; }
        let at = 0xc38 / 4;
        let mine = reduce_words();
        assert_eq!(&c.code[at..at + mine.len()], &mine[..], "the game's words differ from the assembled block");
        println!("LANEPROBE reduce block: {} words equal the game's program 0x10088ab600 at pc 0xc38", mine.len());
    }
}

/// Every case, every subgroup mode, every EXEC pattern: prints one line per (case, mode) with the patterns that differ.
#[test]
#[ignore]
fn lane_probe_forms() {
    unsafe {
        let ctx = Ctx::new().expect("device");
        println!("LANEPROBE {}", ctx.info);
        for case in cases() {
            println!("LANEPROBE case {}: words {:?}", case.name, asm::names(&case.code));
            for sg in sub_groups(&ctx) {
                match run_case(&ctx, &case, sg, false) {
                    Err(e) => println!("LANEPROBE {} sg={sg:?}: ERROR {e}", case.name),
                    Ok((rows, lw)) => {
                        let bad: Vec<_> = rows.iter().filter(|r| !r.1).collect();
                        let undef = rows.iter().filter(|r| r.2).count();
                        let all_on = rows.iter().find(|r| r.0 == "all_on").map(|r| r.1);
                        println!("LANEPROBE {} sg={sg:?}: spirv {} words, warnings {:?}; patterns {} all_on_equal {all_on:?} differ {} undefined_in {undef}",
                            case.name, lw.spirv_words, lw.warnings, rows.len(), bad.len());
                        for b in bad.iter().take(4) {
                            println!("LANEPROBE   differs under {}: {}", b.0, b.3);
                        }
                    }
                }
            }
        }
    }
}

/// A group that is not a whole number of 32-lane subgroups, run padded on the iGPU (`Spec::lane_pad`): the module's workgroup is the
/// thread count rounded up to a multiple of 32, the invocations past the group start with EXEC off (they write nothing: their
/// output words keep the sentinel), and a ballot read as a value is the valid mask, bit for bit. Run: `cargo test -p dsport
/// padded_group -- --ignored --nocapture` (AMD iGPU only; skips where there is none).
#[cfg(test)]
mod padded_group {
    use super::*;

    const SENTINEL: u32 = 0xDEAD_BEEF;
    const SG: u32 = 16;

    /// Guest: v2 = tid * 4; v1 = A[tid] (tid + 1); EXEC at entry, the ballot of A != 0, readlane of the lanes the user SGPRs name, a
    /// neighbour swap in the quad (DPP or ds_swizzle); results stored to regions of `n` dwords of the output buffer (s[4:7]) under the
    /// EXEC the program was launched with. User data: s8 = a lane that exists, s9 = a lane past the group.
    fn guest(wave64: bool, swap: Vec<u32>, wait_lgkm: bool) -> Vec<u32> {
        let mut p = Vec::new();
        p.extend(asm::sop1(if wave64 { "s_mov_b64" } else { "s_mov_b32" }, 20, EXEC));
        p.extend(asm::vop2("v_lshlrev_b32", 2, k(2), v(0)));
        p.extend(asm::buffer("buffer_load_dword", 1, 2, 0, true, 0));
        p.push(S_WAITCNT_VM0);
        p.extend(asm::vopc("v_cmp_lg_u32", ZERO, v(1)));
        p.extend(asm::sop1(if wave64 { "s_mov_b64" } else { "s_mov_b32" }, 22, VCC));
        p.extend(asm::vop3("v_readlane_b32_e64", 24, v(1), 8, 0, 0));
        p.extend(asm::vop3("v_readlane_b32_e64", 25, v(1), 9, 0, 0));
        p.extend(swap);
        if wait_lgkm {
            p.push(0xBF8C_C07F);
        }
        for (n, s) in [20u32, 21, 22, 23, 24, 25].iter().enumerate() {
            p.extend(asm::vop1("v_mov_b32", 4 + n as u32, *s));
        }
        for (n, r) in [3u32, 4, 5, 6, 7, 8, 9].iter().enumerate() {
            p.extend(asm::buffer("buffer_store_dword", *r, 2, 4, true, 256 * n as u32));
        }
        p.extend(asm::sopp("s_endpgm", 0));
        p
    }

    fn run_it(ctx: &Ctx, code: &[u32], threads: u32, wave64: bool) -> R<(Vec<u32>, Lowering)> {
        let a: Vec<u32> = (0..64).map(|t| if t < threads { t + 1 } else { 0x7777_0000 + t }).collect();
        let user = [0, 0, 0, 0, 0, 0, 0, 0, 5, if wave64 { 55 } else { 25 }];
        let g = Guest { code, user: &user, lds_units: 0, bufs: &[(0, a), (4, vec![SENTINEL; 7 * 64])] };
        let (out, lw) = unsafe { run_group(ctx, &g, Some(32), [threads, 1, 1], wave64, true)? };
        Ok((out[1].clone(), lw))
    }

    fn region(out: &[u32], n: usize) -> &[u32] {
        &out[n * 64..n * 64 + 64]
    }

    #[test]
    #[ignore]
    fn padded_group_wave64_48_threads_on_the_device() {
        let Ok(ctx) = (unsafe { Ctx::new() }) else { println!("PADDED skipped: no AMD iGPU"); return };
        let swap = asm::vop1_dpp("v_mov_b32", 3, 1, 0xB1, 0, 1, 0xF, 0xF);
        let code = guest(true, swap, false);
        let (out, lw) = run_it(&ctx, &code, 48, true).expect("run");
        assert_eq!(lw.padded_lanes, 16, "{:?}", lw.warnings);
        assert!(lw.warnings.is_empty(), "{:?}", lw.warnings);
        for t in 0..48usize {
            // The neighbour in the pair (quad_perm [1,0,3,2]), FI 1.
            assert_eq!(region(&out, 0)[t], (t as u32 ^ 1) + 1, "dpp lane {t}");
            // EXEC at entry: the valid mask of the 48 work-items.
            assert_eq!((region(&out, 1)[t], region(&out, 2)[t]), (0xFFFF_FFFF, 0x0000_FFFF), "exec lane {t}");
            // The ballot of A != 0, read as a value: the 48-bit valid mask.
            assert_eq!((region(&out, 3)[t], region(&out, 4)[t]), (0xFFFF_FFFF, 0x0000_FFFF), "ballot lane {t}");
            // A lane that exists, and one that has no work-item (0).
            assert_eq!((region(&out, 5)[t], region(&out, 6)[t]), (6, 0), "readlane lane {t}");
        }
        // Past the group: nothing written (EXEC 0 from the start).
        for r in 0..7 {
            for t in 48..64 {
                assert_eq!(region(&out, r)[t], SENTINEL, "region {r} lane {t}");
            }
        }
        println!("PADDED wave64 48: ok");
    }

    #[test]
    #[ignore]
    fn padded_group_wave32_20_threads_on_the_device() {
        let Ok(ctx) = (unsafe { Ctx::new() }) else { println!("PADDED skipped: no AMD iGPU"); return };
        let swap = asm::ds("ds_swizzle_b32", 0, 1, 3, 0xB1, 0x80);
        let code = guest(false, swap, true);
        let (out, lw) = run_it(&ctx, &code, 20, false).expect("run");
        assert_eq!(lw.padded_lanes, 12, "{:?}", lw.warnings);
        assert!(lw.warnings.is_empty(), "{:?}", lw.warnings);
        for t in 0..20usize {
            assert_eq!(region(&out, 0)[t], (t as u32 ^ 1) + 1, "swizzle lane {t}");
            assert_eq!(region(&out, 1)[t], 0x000F_FFFF, "exec lane {t}");
            assert_eq!(region(&out, 3)[t], 0x000F_FFFF, "ballot lane {t}");
            assert_eq!((region(&out, 5)[t], region(&out, 6)[t]), (6, 0), "readlane lane {t}");
        }
        for r in 0..7 {
            for t in 20..32 {
                assert_eq!(region(&out, r)[t], SENTINEL, "region {r} lane {t}");
            }
        }
        println!("PADDED wave32 20: ok");
    }
}
