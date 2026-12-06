//! M1 lane B: the draw consumer of the native replay (`issue::seam::DrawConsumer`).
//!
//! At each draw the walk hands over the register file. This lane
//! 1. prepares the draw's two stages from the registers (`shaders::prepare_ngg` and `prepare_ps`, the old core's
//!    resolver: the stage's code hash, its descriptors decoded from guest memory, its SGPR data) and looks the pair
//!    up in the shader store (`ShaderStore::graphics`; a miss is the hole `store_miss`);
//! 2. decodes the targets (`targets.rs`) and the pipeline state from the registers, through the code the native part
//!    uses (`emit::State::from_facts`, `RasterRegs::facts`, `DsRegs::facts`, `viewport_of`, `scissor_of`, the native
//!    tables of `native_pass::tables`);
//! 3. keeps one rendering instance open for consecutive draws with the same targets (a pass group) and ends it in
//!    [`DrawConsumer::close`];
//! 4. resolves vertex and constant buffers through the arena, textures and samplers through the image store, writes
//!    the descriptors and the SGPR data block, and records the draw.
//!
//! Strict: a draw this lane cannot prove is skipped and named (`Verdict::Skip(name)` and a hole with the draw's
//! address and screen area), never drawn with a guessed value. Drawn forms: DRAW_INDEX_AUTO, DRAW_INDEX_OFFSET_2
//! (16 and 32-bit indices from the arena), DRAW_INDEX_INDIRECT, DRAW_INDEX_INDIRECT_MULTI and DRAW_INDIRECT (straight
//! from the arena with `vkCmdDrawIndexedIndirect` and `vkCmdDrawIndirect`: the argument records are never read on the
//! CPU, except the base vertex and start instance words while no recorded command wrote them). The other forms
//! (DRAW_INDEX_2, DRAW_INDEX_MULTI_AUTO, DRAW_INDIRECT_MULTI) refuse by name.
//!
//! An indirect draw reads memory the walk's skipped commands may have written (the culls and copies write the argument
//! records and the culled index buffers): the walk's [`Unrun`](super::issue::seam::Unrun) book says whether any
//! skipped command may have; if so the draw refuses by name (`indirect_args_unrun_writer`, `index_unrun_writer`).
//!
//! The Vulkan calls sit behind [`DrawDevice`], the stage preparation behind [`Stages`]: tests drive the lane with
//! fakes of both and of the seam's traits. [`VkDraw`] and [`OldStages`] are the real ones.
//!
//! What this lane needs from the others (checked at the draw, refused by name when it does not hold):
//! * Lane A: `Recorder::image_use` leaves a surface in `GENERAL` for every use (attachments and sampled images are
//!   bound in GENERAL, as the old core does); `Recorder::buffer_use` is declared before the rendering begins (this
//!   lane does); the arena buffers have STORAGE_BUFFER usage. The replay brings Vulkan up with
//!   `direct::device::enable_tool()` called first (the shader-object device), and the frame's blocks are mapped in
//!   the process while a draw is prepared (`OldStages` reads descriptors from guest memory, as `census.rs` does).
//! * Lane F: the pair's stages are translations of the stages this draw prepares (the descriptor binding numbers of
//!   the stored objects are the translation's); `GraphicsProgram::set_layout` is a push-descriptor layout and its
//!   `pipeline_layout` has the 8-byte SGPR push range when a stage uses it; every resource the translation binds is
//!   named in `GraphicsProgram::bindings` (checked: `store_bindings_differ`).
//! * Lane D: `texture`, `color_target` and `depth_target` return views of the kind the translation declares.

#![allow(dead_code)]

use super::compute::{At, BindKind, GuestRange, Verdict};
use super::issue::seam::{Area, BufRef, Ctx, DrawConsumer, GfxStage, GraphicsKey, GraphicsProgram, Hole, Surface, Use, hole};
use super::reader::CommandCtx;
use super::regs::{Regs, Space};
use super::targets::{self, ColorSelect, PassViews, Targets};
use crate::gpu::native_pass::direct::device::Capabilities;
use crate::gpu::native_pass::direct::part::{
    DsFacts, EmitState, RasterEmission, RasterRegs, Seven, depth_clamp_of, scissor_of, topology_of, viewport_of,
};
use crate::gpu::native_pass::direct::shaders::GraphicsShaders;
use crate::gpu::native_pass::tables;
use crate::gpu::shaders::{self, Prepared, RegRead, Resolved};
use crate::hle::libs::agc_cmd::op;
use ash::vk;
use rdna::translate::{self as tr, BindingKind};

/// Refusal names of the draw lane (stable: holes-<i>.txt is matched by them). The target names are in
/// `targets::refusal`, the store's and the image store's are theirs.
pub mod refusal {
    pub const DRAW_OPCODE_UNSUPPORTED: &str = "draw_opcode_unsupported";
    pub const DRAW_PREDICATED: &str = "draw_predicated_unproven";
    pub const DRAW_INSTANCES: &str = "draw_instances_unsupported";
    pub const STAGE_PREPARE_FAILED: &str = "stage_prepare_failed";
    pub const PRIMITIVE_UNSUPPORTED: &str = "primitive_unsupported";
    /// A rect list needs the geometry stage the store pair does not carry.
    pub const RECT_LIST: &str = "rect_list_unsupported";
    pub const VIEWPORT_TRANSFORM_OFF: &str = "viewport_transform_disabled";
    pub const POLYGON_MODE: &str = "polygon_mode_unsupported";
    pub const BLEND_UNSUPPORTED: &str = "blend_unsupported";
    pub const LOGIC_OP: &str = "logic_op_unsupported";
    pub const SAMPLE_MASK: &str = "sample_mask_unsupported";
    pub const STORE_BINDINGS_DIFFER: &str = "store_bindings_differ";
    pub const BINDING_KIND: &str = "binding_kind_unsupported";
    pub const COMPARE_SAMPLER: &str = "compare_sampler_unsupported";
    pub const ADDRESS_MODE: &str = "address_mode_unsupported";
    pub const BATCHED: &str = "batched_stage_unsupported";
    pub const BUFFER_UNBOUNDED: &str = "buffer_unbounded";
    pub const BUFFER_EMPTY: &str = "buffer_empty";
    pub const BINDING_MISMATCH: &str = "binding_resource_mismatch";
    pub const IMAGE_TABLE: &str = "image_table_unsupported";
    pub const TEXTURE_IS_TARGET: &str = "texture_is_target";
    pub const SGPR_RING_FULL: &str = "sgpr_ring_full";
    /// The draw initiator is not the plain form measured on the saved frames (0 indexed, 2 auto index).
    pub const DRAW_INITIATOR: &str = "draw_initiator_unsupported";
    /// VGT_INDEX_TYPE is not 16 or 32 bits.
    pub const INDEX_TYPE_UNSUPPORTED: &str = "index_type_unsupported";
    pub const INDEX_BASE_MISALIGNED: &str = "index_base_misaligned";
    /// DRAW_INDEX_OFFSET_2: offset + count past the packet's max size.
    pub const INDEX_PAST_MAX_SIZE: &str = "index_past_max_size";
    /// VGT_INDX_OFFSET is not 0.
    pub const INDEX_OFFSET_UNSUPPORTED: &str = "index_offset_unsupported";
    /// Primitive restart on a strip or fan with a reset index that is not all ones of the index width.
    pub const RESTART_INDEX_UNSUPPORTED: &str = "restart_index_unsupported";
    /// An indirect packet names an SGPR for the base vertex, start index or start instance.
    pub const INDIRECT_SGPR_LOCS: &str = "indirect_sgpr_locs";
    pub const MULTI_COUNT_INDIRECT: &str = "multi_count_indirect";
    pub const MULTI_DRAW_INDEX: &str = "multi_draw_index";
    pub const MULTI_USE_VGPRS: &str = "multi_use_vgprs";
    pub const MULTI_DRAW_INDIRECT_UNAVAILABLE: &str = "multi_draw_indirect_unavailable";
    pub const MULTI_STRIDE: &str = "multi_stride";
    /// The device was not brought up with `drawIndirectFirstInstance`: records with a start instance are invalid.
    pub const INDIRECT_FIRST_INSTANCE_UNAVAILABLE: &str = "indirect_first_instance_unavailable";
    /// An indirect argument range is not 4-byte aligned on the device.
    pub const INDIRECT_ARGS_MISALIGNED: &str = "indirect_args_misaligned";
    /// The vertex stage's header names no readable start-instance slot decision.
    pub const INSTANCE_SLOT_UNREAD: &str = "instance_slot_unread";
    /// The vertex stage takes the start instance from a user SGPR: the saved store has no base-instance form yet.
    pub const STORE_BASE_INSTANCE_FORM: &str = "store_base_instance_form";
    /// A skipped command may have written the argument records.
    pub const INDIRECT_ARGS_UNRUN_WRITER: &str = "indirect_args_unrun_writer";
    /// A skipped command may have written the index buffer an indirect draw reads.
    pub const INDEX_UNRUN_WRITER: &str = "index_unrun_writer";
    /// A skipped command may have written memory the draw reads (a vertex or constant buffer it binds, the index
    /// buffer of a direct indexed draw), or one may have written anywhere (an unknown writer precedes the draw).
    pub const UNRUN_WRITER_READ: &str = "unrun_writer_read";
    /// A readable argument record has a nonzero base vertex (indexed) or start vertex.
    pub const INDIRECT_BASE_VERTEX: &str = "indirect_base_vertex";
    /// A readable argument record has a start instance and the vertex stage has no slot for it.
    pub const INDIRECT_START_INSTANCE: &str = "indirect_start_instance";
    /// Drawn, but the base vertex words are GPU-written: not proven zero (a hole named with the draw).
    pub const INDIRECT_BASE_VERTEX_UNREAD: &str = "indirect_base_vertex_unread";
    /// Drawn, but the start instance words are GPU-written: not proven zero (a hole named with the draw).
    pub const INDIRECT_START_INSTANCE_UNREAD: &str = "indirect_start_instance_unread";
}

/// A save hole kind (meta.txt) as a refusal name: the GPU-written contents are `read_before_write` (as the image
/// store names them), the others keep the save's own name.
pub(super) fn save_kind_name(kind: &str) -> &'static str {
    use std::sync::{Mutex, OnceLock};
    match kind {
        "gpu_image_contents" | "target_contents" => hole::READ_BEFORE_WRITE,
        other => {
            // A handful of kinds exist (save.rs): each is leaked once.
            static NAMES: OnceLock<Mutex<Vec<&'static str>>> = OnceLock::new();
            let mut names = NAMES.get_or_init(Default::default).lock().unwrap();
            match names.iter().find(|n| **n == other) {
                Some(n) => n,
                None => {
                    let n: &'static str = Box::leak(other.to_string().into_boxed_str());
                    names.push(n);
                    n
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Stage preparation
// ---------------------------------------------------------------------------------------------

/// What one prepared stage hands the draw: plain data, so tests need no translation.
#[derive(Clone, Debug)]
pub struct StageIo {
    /// `Prepared::code_hash`: the stage's half of the store key.
    pub code_hash: u64,
    /// The translation's bindings: descriptor slot and kind.
    pub bindings: Vec<tr::Binding>,
    /// The descriptors the stage's code names, by plan resource index.
    pub resources: Vec<Resolved>,
    /// Per plan resource: the stage stores to it.
    pub written: Vec<bool>,
    /// Per plan resource: the stage's code reads it (buffer loads, atomics, scalar buffer loads). Empty: unknown, so
    /// every resource counts as read.
    pub read: Vec<bool>,
    /// The guest memory the preparation read (address, bytes): the user-data pointer chains, the descriptors and the
    /// constants the scalar loads fetched. A skipped command that may have written any of it makes the stage's words
    /// not the save's.
    pub reads: Vec<(u64, u64)>,
    /// The SGPR data block (user data, resolved loads, resource info blocks) as prepared.
    pub sgpr_data: Vec<u32>,
    /// Dword offset of the resource info blocks in `sgpr_data`.
    pub res_info: usize,
    /// The stage reads its SGPR data offset from the push constants at this byte offset.
    pub sgpr_pc: Option<u32>,
    /// `Spec::hw_bounds` and `Output::unchecked_res`.
    pub hw_bounds: bool,
    pub unchecked_res: u64,
    /// `Output::mrt_mask` (the pixel stage's exports).
    pub mrt_mask: u32,
    /// Address mode, GPU-resolved loads or written-bit marks: the stage reads through the page table.
    pub address_mode: bool,
    pub batched: bool,
    /// Every sampling instruction: (image res, sampler res, plain image_sample*, MIMG dim).
    pub sample_uses: Vec<(usize, usize, bool, u32)>,
}

impl StageIo {
    pub fn of(p: &Prepared) -> StageIo {
        let d = p.tr.derived();
        StageIo {
            code_hash: p.code_hash,
            bindings: p.tr.out.bindings.clone(),
            resources: p.resources.clone(),
            written: p.tr.plan.resources.iter().map(|r| r.written).collect(),
            read: p.tr.plan.resources.iter().map(|r| r.read).collect(),
            reads: p.reads.clone(),
            sgpr_data: p.sgpr_data.clone(),
            res_info: d.res_info as usize,
            sgpr_pc: p.tr.out.sgpr_pc,
            hw_bounds: p.tr.spec.hw_bounds,
            unchecked_res: p.tr.out.unchecked_res,
            mrt_mask: p.tr.out.mrt_mask,
            address_mode: d.zero_page || d.has_marks || d.gpu_res != 0 || d.gpu_loads != 0,
            batched: p.tr.out.batched,
            sample_uses: {
                let mut v: Vec<(usize, usize, bool, u32)> = p.tr.plan.inst_res.iter().filter_map(|(pc, &(img, smp))| {
                    let smp = smp?;
                    let ins = p.insts.binary_search_by_key(pc, |i| i.pc).ok().map(|k| &p.insts[k]);
                    let plain = ins.and_then(|i| i.name()).is_some_and(is_plain_sample);
                    Some((img, smp, plain, ins.map_or(u32::MAX, |i| i.mimg_dim())))
                }).collect();
                v.sort_unstable();
                v
            },
        }
    }
}

/// Where the vertex stage takes the start instance of an indirect draw, as its shader header says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instance {
    /// The header could not be found or read, or is not a vertex stage's: not proven.
    Unread,
    /// The header's draw modifier names no start-instance slot: the stage does not read one.
    NoSlot,
    /// The stage reads the start instance from this user SGPR slot (SGPR 8 + slot; the CP writes START_INST_LOC there).
    Slot(u8),
}

impl StageIo {
    /// Whether the stage stores to any resource it binds.
    pub fn writes_any(&self) -> bool {
        self.written.iter().any(|w| *w)
    }
}

/// The two stages of a draw.
pub struct StagePair {
    pub vertex: StageIo,
    pub pixel: Option<StageIo>,
    /// The vertex stage's start-instance slot (only an indirect draw needs it).
    pub instance: Instance,
}

impl StagePair {
    /// Whether a draw of these stages may write a buffer (a stage stores to a resource).
    pub fn writes_any(&self) -> bool {
        self.vertex.writes_any() || self.pixel.as_ref().is_some_and(StageIo::writes_any)
    }
}

/// The start-instance slot a vertex shader header names: the draw modifier of its specials (as the title's decoder
/// reads it: `store_id.rs` `RegisteredStage::read`). `rd32` reads the process's mapped guest memory. The specials
/// pointer is an absolute address in the saved frame (the header was relocated before the save) or an offset from the
/// pointer's own address in a freshly registered one.
pub(super) fn instance_of_header(h: u64, kind: u8, rd32: &dyn Fn(u64) -> Option<u32>) -> Instance {
    let rd64 = |a: u64| Some(rd32(a)? as u64 | (rd32(a + 4)? as u64) << 32);
    if kind != 2 {
        return Instance::Unread;
    }
    let (Some(header_size), Some(w58)) = (rd32(h + 0x40), rd32(h + 0x58)) else { return Instance::Unread };
    // The specials are 0x30 bytes (header +0x58); a header of another shape is not decoded.
    if w58 & 0xFFFF != 0x30 || !(0x60..=64 * 1024).contains(&header_size) {
        return Instance::Unread;
    }
    let Some(off) = rd64(h + 0x28) else { return Instance::Unread };
    if off == 0 {
        return Instance::Unread;
    }
    let sp = if off >= h { off } else { h + 0x28 + off };
    if sp < h + 0x60 || sp + 0x30 > h + header_size as u64 {
        return Instance::Unread;
    }
    if rd32(sp + 8) != Some(0x2d5) {
        return Instance::Unread;
    }
    let Some(modifier) = rd64(sp + 0x18) else { return Instance::Unread };
    if modifier & 0x14 == 4 { Instance::Slot(((modifier >> 19) & 31) as u8) } else { Instance::NoSlot }
}

/// Where a draw's stages come from.
pub trait Stages {
    fn prepare(&mut self, regs: &Regs) -> Result<StagePair, &'static str>;
}

struct RegView<'a>(&'a Regs);

impl RegRead for RegView<'_> {
    fn sh(&self, i: u32) -> u32 {
        self.0.sh.get(i as usize).copied().unwrap_or(0)
    }
    fn ctx(&self, a: u32) -> u32 {
        targets::ctx(self.0, a)
    }
}

/// The old core's stage preparation over the walk's registers (guest memory is read in place).
#[derive(Default)]
pub struct OldStages {
    /// The text of the last failure (the refusal name stays `stage_prepare_failed`).
    pub last_error: Option<String>,
    /// Stage addresses whose shader object was registered (see `register`), with the start-instance slot of the
    /// header found next to the code.
    registered: std::collections::HashMap<u64, Instance>,
}

impl OldStages {
    /// Registers the shader object laid out after a stage's code, as the game's own registration did and as the
    /// store input's walk did (`census::locate_header`): the program's size is then the registered one, which is
    /// what the stage's code hash covers (and so what the store's `GraphicsKey` holds). A stage without a header
    /// next to its code (the eboot's) stays unregistered.
    fn register(&mut self, addr: u64) -> Instance {
        if addr == 0 {
            return Instance::Unread;
        }
        *self.registered.entry(addr).or_insert_with(|| match super::census::locate_header(addr) {
            Some((h, kind, _)) => {
                let rd = |a: u64| -> Option<u32> { crate::mem::readable(a, 4).then(|| unsafe { std::ptr::read_unaligned(a as *const u32) }) };
                instance_of_header(h, kind, &rd)
            }
            None => Instance::Unread,
        })
    }
}

impl Stages for OldStages {
    fn prepare(&mut self, regs: &Regs) -> Result<StagePair, &'static str> {
        let view = RegView(regs);
        let instance = self.register(shaders::ngg_addr_of(&view));
        self.register(shaders::ps_addr_of(&view));
        let mut fail = |e: String| {
            self.last_error = Some(e);
            refusal::STAGE_PREPARE_FAILED
        };
        let vs = shaders::prepare_ngg(&view).map_err(&mut fail)?;
        let ps = if shaders::ps_addr_of(&view) != 0 { Some(shaders::prepare_ps(&view).map_err(&mut fail)?) } else { None };
        Ok(StagePair { vertex: StageIo::of(&vs), pixel: ps.as_ref().map(StageIo::of), instance })
    }
}

// ---------------------------------------------------------------------------------------------
// The device
// ---------------------------------------------------------------------------------------------

/// One descriptor write of the draw's push set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DescWrite {
    Buffer { binding: u32, uniform: bool, buffer: vk::Buffer, offset: u64, range: u64 },
    Image { binding: u32, view: vk::ImageView },
    Sampler { binding: u32, sampler: vk::Sampler },
}

/// The Vulkan side of the lane: every call records into the command buffer `cb` the recorder hands out.
pub trait DrawDevice {
    fn caps(&self) -> Capabilities;
    fn min_storage_alignment(&self) -> u64;
    fn min_uniform_alignment(&self) -> u64;
    /// A host-written block of dwords the draw reads (SGPR data). Never reused within the frame.
    fn upload(&mut self, words: &[u32], align: u64) -> Result<BufRef, &'static str>;
    fn begin_rendering(&mut self, cb: vk::CommandBuffer, views: &PassViews);
    fn end_rendering(&mut self, cb: vk::CommandBuffer);
    /// The state commands from `old` to `new`.
    fn set_state(&mut self, cb: vk::CommandBuffer, old: Option<&EmitState>, new: &EmitState);
    fn bind_shaders(&mut self, cb: vk::CommandBuffer, vertex: vk::ShaderEXT, pixel: Option<vk::ShaderEXT>);
    fn push_descriptors(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, writes: &[DescWrite]);
    /// The 8-byte SGPR push range: the dword offsets of the vertex and the pixel stage's data.
    fn push_sgpr_bases(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, bases: [u32; 2]);
    fn draw(&mut self, cb: vk::CommandBuffer, vertices: u32);
    /// Binds the index buffer: `offset` bytes into `buffer`, indices of type `ty`.
    fn bind_index(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, ty: vk::IndexType);
    /// `count` indices from the bound index buffer's start, one instance (no first index, vertex offset or instance).
    fn draw_indexed(&mut self, cb: vk::CommandBuffer, count: u32);
    /// `count` records of 20 bytes `stride` apart from `buffer` at `offset`.
    fn draw_indexed_indirect(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count: u32, stride: u32);
    /// `count` records of 16 bytes `stride` apart from `buffer` at `offset`.
    fn draw_indirect(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count: u32, stride: u32);
}

/// Bytes of the SGPR data ring: a draw's stages take a few KiB each.
const RING_BYTES: u64 = 16 << 20;

/// The real device: the process's Vulkan context and its shader-object device (`ctx().direct`).
pub struct VkDraw {
    ring: vk::Buffer,
    mapped: *mut u8,
    used: u64,
}

impl VkDraw {
    pub fn new() -> Result<VkDraw, String> {
        let c = crate::gpu::vk::ctx();
        if c.direct.is_none() {
            return Err("the shader-object device is not up (direct::device::enable_tool before vk::init)".into());
        }
        let (ring, _mem, mapped) = c.host_buffer(RING_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::UNIFORM_BUFFER)?;
        Ok(VkDraw { ring, mapped, used: 0 })
    }
}

impl DrawDevice for VkDraw {
    fn caps(&self) -> Capabilities {
        crate::gpu::vk::ctx().direct.as_ref().map(|d| d.capabilities).unwrap_or_default()
    }

    fn min_storage_alignment(&self) -> u64 {
        crate::gpu::vk::ctx().limits.min_storage_buffer_offset_alignment.max(4)
    }

    fn min_uniform_alignment(&self) -> u64 {
        crate::gpu::vk::ctx().limits.min_uniform_buffer_offset_alignment.max(4)
    }

    fn upload(&mut self, words: &[u32], align: u64) -> Result<BufRef, &'static str> {
        let at = self.used.next_multiple_of(align.max(16));
        let bytes = 4 * words.len() as u64;
        if at + bytes > RING_BYTES {
            return Err(refusal::SGPR_RING_FULL);
        }
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), self.mapped.add(at as usize), bytes as usize) };
        self.used = at + bytes;
        Ok(BufRef { buffer: self.ring, offset: at, len: bytes })
    }

    fn begin_rendering(&mut self, cb: vk::CommandBuffer, views: &PassViews) {
        let colors: Vec<vk::RenderingAttachmentInfo> = views.colors.iter().map(|v| targets::attachment(*v)).collect();
        let depth = views.depth.map(|(v, d, s)| (targets::attachment(Some(v)), d, s));
        let mut ri = vk::RenderingInfo::default()
            .render_area(vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: views.area.0, height: views.area.1 } })
            .layer_count(1)
            .color_attachments(&colors);
        if let Some((info, has_depth, has_stencil)) = &depth {
            if *has_depth {
                ri = ri.depth_attachment(info);
            }
            if *has_stencil {
                ri = ri.stencil_attachment(info);
            }
        }
        unsafe { crate::gpu::vk::ctx().device.cmd_begin_rendering(cb, &ri) };
    }

    fn end_rendering(&mut self, cb: vk::CommandBuffer) {
        unsafe { crate::gpu::vk::ctx().device.cmd_end_rendering(cb) };
    }

    fn set_state(&mut self, cb: vk::CommandBuffer, old: Option<&EmitState>, new: &EmitState) {
        let c = crate::gpu::vk::ctx();
        let Some(direct) = c.direct.as_ref() else { return };
        unsafe { new.record_changes(old, direct.capabilities, cb, &c.device, direct.shaders.fp()) };
    }

    fn bind_shaders(&mut self, cb: vk::CommandBuffer, vertex: vk::ShaderEXT, pixel: Option<vk::ShaderEXT>) {
        let Some(direct) = crate::gpu::vk::ctx().direct.as_ref() else { return };
        let stages = [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT];
        let shaders = [vertex, pixel.unwrap_or_default()];
        unsafe { crate::gpu::vk::defer::bind_shaders(cb, direct.shaders.fp(), &stages, &shaders) };
    }

    fn push_descriptors(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, writes: &[DescWrite]) {
        let buffers: Vec<[vk::DescriptorBufferInfo; 1]> = writes
            .iter()
            .map(|w| match *w {
                DescWrite::Buffer { buffer, offset, range, .. } => [vk::DescriptorBufferInfo { buffer, offset, range }],
                _ => [vk::DescriptorBufferInfo::default()],
            })
            .collect();
        let images: Vec<[vk::DescriptorImageInfo; 1]> = writes
            .iter()
            .map(|w| match *w {
                DescWrite::Image { view, .. } => [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: vk::ImageLayout::GENERAL }],
                DescWrite::Sampler { sampler, .. } => [vk::DescriptorImageInfo { sampler, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }],
                _ => [vk::DescriptorImageInfo::default()],
            })
            .collect();
        let sets: Vec<vk::WriteDescriptorSet> = writes
            .iter()
            .enumerate()
            .map(|(i, w)| match *w {
                DescWrite::Buffer { binding, uniform, .. } => vk::WriteDescriptorSet::default()
                    .dst_binding(binding)
                    .descriptor_type(if uniform { vk::DescriptorType::UNIFORM_BUFFER } else { vk::DescriptorType::STORAGE_BUFFER })
                    .buffer_info(&buffers[i]),
                DescWrite::Image { binding, .. } => vk::WriteDescriptorSet::default().dst_binding(binding).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&images[i]),
                DescWrite::Sampler { binding, .. } => vk::WriteDescriptorSet::default().dst_binding(binding).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&images[i]),
            })
            .collect();
        unsafe { crate::gpu::vk::ctx().push_descriptors(cb, vk::PipelineBindPoint::GRAPHICS, layout, 0, &sets) };
    }

    fn push_sgpr_bases(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, bases: [u32; 2]) {
        let mut bytes = [0u8; 8];
        bytes[..4].copy_from_slice(&bases[0].to_le_bytes());
        bytes[4..].copy_from_slice(&bases[1].to_le_bytes());
        unsafe { crate::gpu::vk::ctx().device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, &bytes) };
    }

    fn draw(&mut self, cb: vk::CommandBuffer, vertices: u32) {
        unsafe { crate::gpu::vk::ctx().device.cmd_draw(cb, vertices, 1, 0, 0) };
    }

    fn bind_index(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, ty: vk::IndexType) {
        unsafe { crate::gpu::vk::ctx().device.cmd_bind_index_buffer(cb, buffer, offset, ty) };
    }

    fn draw_indexed(&mut self, cb: vk::CommandBuffer, count: u32) {
        unsafe { crate::gpu::vk::ctx().device.cmd_draw_indexed(cb, count, 1, 0, 0, 0) };
    }

    fn draw_indexed_indirect(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count: u32, stride: u32) {
        unsafe { crate::gpu::vk::ctx().device.cmd_draw_indexed_indirect(cb, buffer, offset, count, stride) };
    }

    fn draw_indirect(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count: u32, stride: u32) {
        unsafe { crate::gpu::vk::ctx().device.cmd_draw_indirect(cb, buffer, offset, count, stride) };
    }
}

// ---------------------------------------------------------------------------------------------
// State from the registers
// ---------------------------------------------------------------------------------------------

/// The pipeline state of a draw: the native part's `State` over the registers (`from_facts`), the blend of each
/// written slot, and the seven fields a register file proves. A value Vulkan or the old core's pipeline cannot
/// express is a named refusal.
pub(in crate::gpu) fn state_of(regs: &Regs, t: &Targets, facts: &DsFacts, sel: ColorSelect, indexed: bool) -> Result<EmitState, &'static str> {
    use targets::ctx;
    let area = t.area().ok_or(targets::refusal::NO_TARGET)?;
    let clip = ctx(regs, 0x28810);
    let prim = regs.get(Space::Uc, 0x242) & 0x3F;
    let (topology, _class, rect) = topology_of(prim).ok_or(refusal::PRIMITIVE_UNSUPPORTED)?;
    if rect {
        return Err(refusal::RECT_LIST);
    }
    let console = [0x2843C, 0x28440, 0x28444, 0x28448, 0x2844C, 0x28450].map(|a| ctx(regs, a));
    // PA_CL_VTE_CNTL (0x28818); 0x2840C is the primitive restart index.
    let (viewport, approximated) = viewport_of(ctx(regs, 0x28818), console, area);
    if approximated {
        return Err(refusal::VIEWPORT_TRANSFORM_OFF);
    }
    let rect_of = |tl: u32, br: u32| (ctx(regs, tl), ctx(regs, br));
    let vport = ctx(regs, 0x28A48) & 2 != 0;
    let s = scissor_of(
        [rect_of(0x28030, 0x28034), rect_of(0x28204, 0x28208), rect_of(0x28240, 0x28244), if vport { rect_of(0x28250, 0x28254) } else { (0, 0) }],
        vport,
        area,
    );
    let scissor = vk::Rect2D {
        offset: vk::Offset2D { x: s.0, y: s.1 },
        extent: vk::Extent2D { width: (s.2 - s.0).max(0) as u32, height: (s.3 - s.1).max(0) as u32 },
    };
    let mode = ctx(regs, 0x28814);
    // POLY_MODE (bits 3 to 4) is the dual mode: a front and a back polygon type (bits 5 to 7 and 8 to 10, 2 = triangles).
    // Both triangles is the fill the pipeline draws; any other type is a point or line mode this lane does not draw.
    if mode & (3 << 3) != 0 && ((mode >> 5) & 7 != 2 || (mode >> 8) & 7 != 2) {
        return Err(refusal::POLYGON_MODE);
    }
    let raster = RasterRegs {
        mode,
        rect,
        prim,
        indexed,
        restart_word: ctx(regs, 0x28A94),
        dctl: ctx(regs, 0x28800),
        sctl: ctx(regs, 0x2842C),
        z_test: facts.z_test,
        z_write: facts.z_write,
        refm: facts.refm,
        refm_bf: facts.refm_bf,
        poly: [0x28B7C, 0x28B80, 0x28B84, 0x28B88, 0x28B8C].map(|a| ctx(regs, a)),
        depth_clear: ctx(regs, 0x2802C),
        eq_bias: None,
    }
    .facts();
    let depth_clamp = depth_clamp_of(clip);
    // The seven fields: what the registers prove, or a refusal.
    if (ctx(regs, 0x28C38), ctx(regs, 0x28C3C)) != (!0, !0) {
        return Err(refusal::SAMPLE_MASK);
    }
    if (ctx(regs, 0x28808) >> 16) & 0xFF != 0xCC {
        return Err(refusal::LOGIC_OP);
    }
    let bounds_on = ctx(regs, 0x28800) & (1 << 3) != 0;
    let seven = Seven {
        sample_mask: [!0; 2],
        alpha_to_coverage: ctx(regs, 0x28B70) & 1 != 0,
        alpha_to_one: false,
        logic_enable: false,
        logic_op: None,
        depth_clip: !depth_clamp,
        depth_bounds_test: bounds_on,
        depth_bounds: if bounds_on { [ctx(regs, 0x28020), ctx(regs, 0x28024)] } else { [0; 2] },
    };
    let emission = RasterEmission {
        discard: clip & (1 << 22) != 0,
        polygon: vk::PolygonMode::FILL,
        line_width: 1f32.to_bits(),
        samples: vk::SampleCountFlags::TYPE_1,
    };
    let mut state = EmitState::from_facts(topology, viewport, scissor, &raster, facts, depth_clamp, &seven, emission);
    let count = t.color_count();
    state.color_count = count as u8;
    for (i, slot) in t.colors.iter().enumerate() {
        if slot.is_none() {
            continue;
        }
        let control = ctx(regs, 0x28780 + 4 * i as u32);
        let enable = control & (1 << 30) != 0;
        let mut blend = state.colors[i];
        blend.write_mask = vk::ColorComponentFlags::from_raw(u32::from(sel.mask(i)));
        if enable {
            let e = tables::blend_equation(control).map_err(|_| refusal::BLEND_UNSUPPORTED)?;
            blend.enable = true;
            blend.color = (e.src_color, e.dst_color, e.color_op);
            blend.alpha = (e.src_alpha, e.dst_alpha, e.alpha_op);
        }
        state.colors[i] = blend;
    }
    if count > 0 {
        state.blend_constants = Some([0x28414, 0x28418, 0x2841C, 0x28420].map(|a| ctx(regs, a)));
    }
    Ok(state)
}

// ---------------------------------------------------------------------------------------------
// The binding plan of one stage
// ---------------------------------------------------------------------------------------------

/// One thing a stage binds, in the translation's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Item {
    Sgpr { binding: u32, uniform: bool },
    Buffer { binding: u32, res: usize },
    Image { binding: u32, res: usize },
    Sampler { binding: u32, res: usize },
}

impl StageIo {
    /// The stage's bindings this lane binds; any other kind is refused by name (nothing is bound as a guess).
    pub fn items(&self) -> Result<Vec<Item>, &'static str> {
        if self.address_mode {
            return Err(refusal::ADDRESS_MODE);
        }
        if self.batched {
            return Err(refusal::BATCHED);
        }
        let mut out = Vec::with_capacity(self.bindings.len());
        for b in &self.bindings {
            out.push(match b.kind {
                BindingKind::SgprData => Item::Sgpr { binding: b.binding, uniform: false },
                BindingKind::SgprUniform => Item::Sgpr { binding: b.binding, uniform: true },
                BindingKind::Buffer(res) => Item::Buffer { binding: b.binding, res },
                BindingKind::Image(res) => Item::Image { binding: b.binding, res },
                BindingKind::Sampler(res) => Item::Sampler { binding: b.binding, res },
                BindingKind::CompareSampler(_) => return Err(refusal::COMPARE_SAMPLER),
                _ => return Err(refusal::BINDING_KIND),
            });
        }
        Ok(out)
    }

    /// The buffer a resource names: guest range, stride and the structured-range limit of its info block.
    fn buffer(&self, res: usize) -> Result<(GuestRange, u32, u32), &'static str> {
        let (base, size, stride, limit) = match self.resources.get(res) {
            Some(Resolved::Buffer(v)) => (v.base, v.byte_size(), v.stride, v.index_limit()),
            Some(Resolved::Global(base, n)) => (*base, *n, 0, u32::MAX),
            _ => return Err(refusal::BINDING_MISMATCH),
        };
        let size = size.ok_or(refusal::BUFFER_UNBOUNDED)?;
        Ok((GuestRange { base, len: size }, stride, limit))
    }

    fn texture(&self, res: usize) -> Result<[u32; 8], &'static str> {
        match self.resources.get(res) {
            Some(Resolved::Image(t)) => Ok(t.raw),
            Some(Resolved::ImageTable(_)) => Err(refusal::IMAGE_TABLE),
            _ => Err(refusal::BINDING_MISMATCH),
        }
    }

    fn sampler(&self, res: usize) -> Result<[u32; 4], &'static str> {
        match self.resources.get(res) {
            Some(Resolved::Sampler(s)) => Ok(*s),
            _ => Err(refusal::BINDING_MISMATCH),
        }
    }

    fn uses_of(&self, smp: usize) -> crate::gpu::native_pass::rres_sampler::SampleUses {
        let mut any = false;
        let ok = self.sample_uses.iter().filter(|u| u.1 == smp).all(|&(img, _, plain, dim)| {
            any = true;
            plain && dim == 1 && matches!(self.resources.get(img), Some(Resolved::Image(t)) if (t.raw[3] >> 28) == 9)
        });
        crate::gpu::native_pass::rres_sampler::SampleUses { plain_2d_only: any && ok }
    }

    fn is_written(&self, res: usize) -> bool {
        self.written.get(res).copied().unwrap_or(false)
    }

    /// Whether the stage's code reads the resource (true when the stage does not say).
    fn is_read(&self, res: usize) -> bool {
        self.read.get(res).copied().unwrap_or(true)
    }
}

/// Whether an image instruction is a plain `image_sample*`: not a gather, a get_lod or a depth-compare sample. The
/// compare samples are `image_sample_c` and `image_sample_c_*` (not `_cl*` clamp and `_cd*` derivative variants).
/// AMD's driver sets the S# trunc_coord bit only when the compare function is Never, so a compare use proves nothing
/// about what truncation does for it: it is not plain, and `trunc_coord` refuses by its sampler name.
pub(in crate::gpu) fn is_plain_sample(name: &str) -> bool {
    name.starts_with("image_sample") && name != "image_sample_c" && !name.starts_with("image_sample_c_")
}

/// A draw that changes no colour, depth, stencil or memory: it can only act on the depth surface's HTILE metadata
/// (an in-place decompress or a resummarize), which native targets do not have. The replay draws nothing for it.
/// True only when every one of these holds (AMD field names, `gc_10_1_0_sh_mask.h`):
/// * DB_RENDER_CONTROL (0x28000) has no bit outside 4 to 6 (RESUMMARIZE_ENABLE, STENCIL_COMPRESS_DISABLE,
///   DEPTH_COMPRESS_DISABLE): not DEPTH_CLEAR_ENABLE (0), STENCIL_CLEAR_ENABLE (1), the copies, DECOMPRESS_ENABLE (12);
/// * CB_COLOR_CONTROL.MODE (0x28808 bits 4 to 6) is CB_DISABLE (0), or CB_NORMAL (1) with no slot written
///   (CB_TARGET_MASK and CB_SHADER_MASK, SPI_SHADER_COL_FORMAT: `ColorSelect`); any other mode is not inert;
/// * the depth and stencil registers (DB_Z_INFO, DB_STENCIL_INFO, DB_DEPTH_CONTROL Z_WRITE_ENABLE, the stencil
///   write masks) give no depth write, stencil write or clear;
/// * VGT_STRMOUT_CONFIG (0x28B94) is 0: no streamout;
/// * neither stage writes a resource or reads through the page table (marks, GPU-resolved loads).
pub(in crate::gpu) fn inert(regs: &Regs, stages: &[&StageIo]) -> bool {
    let ctx = |a: u32| targets::ctx(regs, a);
    if ctx(0x28000) & !0x70 != 0 || ctx(0x28B94) != 0 {
        return false;
    }
    match (ctx(0x28808) >> 4) & 7 {
        0 => {}
        1 => {
            let sel = ColorSelect::of(regs, 0xFF);
            if (0..8).any(|i| sel.mask(i) != 0) {
                return false;
            }
        }
        _ => return false,
    }
    let f = targets::ds_regs(regs, ctx(0x28040) & 3 != 0, ctx(0x28044) & 1 != 0).facts();
    if f.z_write || f.s_write || f.clear_z || f.clear_s {
        return false;
    }
    stages.iter().all(|s| !s.address_mode && !s.written.iter().any(|&w| w))
}

/// The store names every resource the translation binds (`store_bindings_differ` otherwise).
fn check_program(program: &GraphicsProgram, stage: GfxStage, items: &[Item]) -> Result<(), &'static str> {
    let named = |res: usize, kind: BindKind| program.bindings.iter().any(|(s, b)| *s == stage && b.res as usize == res && b.kind == kind);
    for item in items {
        let ok = match *item {
            Item::Sgpr { .. } => true,
            Item::Buffer { res, .. } => named(res, BindKind::Buffer),
            Item::Image { res, .. } => named(res, BindKind::Image),
            Item::Sampler { res, .. } => named(res, BindKind::Sampler),
        };
        if !ok {
            return Err(refusal::STORE_BINDINGS_DIFFER);
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// The lane
// ---------------------------------------------------------------------------------------------

/// What a draw uses that a barrier may be owed for; the group remembers what it declared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum UseKey {
    Texture([u32; 8]),
    Buffer { base: u64, len: u64, write: bool },
    /// An index range the draw fetches from (a read).
    Index { base: u64, len: u64 },
    /// An indirect draw's argument records (an indirect-command read).
    Args { base: u64, len: u64 },
}

/// One open rendering instance and what its draws have declared and resolved.
struct Group {
    cb: vk::CommandBuffer,
    targets: Targets,
    colors: Vec<Option<Surface>>,
    depth: Option<Surface>,
    textures: Vec<([u32; 8], Surface)>,
    samplers: Vec<(([u32; 4], crate::gpu::native_pass::rres_sampler::SampleUses), vk::Sampler)>,
    buffers: Vec<((u64, u64), BufRef)>,
    declared: Vec<UseKey>,
    /// The index buffer bound inside this instance: (buffer, offset, type).
    index: Option<(vk::Buffer, u64, vk::IndexType)>,
}

/// The draw consumer.
pub struct DrawLane {
    dev: Box<dyn DrawDevice>,
    stages: Box<dyn Stages>,
    group: Option<Group>,
    /// The state last recorded, and the command buffer it was recorded into.
    last: Option<(vk::CommandBuffer, EmitState)>,
}

/// Why a draw is skipped, and where on screen (best effort: known once the targets decode).
struct Skip {
    name: &'static str,
    detail: Option<u32>,
    area: Option<Area>,
}

impl Skip {
    fn of(name: &'static str) -> Skip {
        Skip { name, detail: None, area: None }
    }
}

impl From<&'static str> for Skip {
    fn from(name: &'static str) -> Skip {
        Skip::of(name)
    }
}

/// What a draw that went through names beside its verdict: holes for what it drew without proof.
#[derive(Default)]
struct Drawn {
    notes: Vec<&'static str>,
    area: Option<Area>,
}

/// A guest range and where it lies on the device.
#[derive(Clone, Copy, Debug)]
struct Place {
    range: GuestRange,
    buf: BufRef,
}

/// What one draw issues, with its ranges already placed.
enum Issue {
    /// DRAW_INDEX_AUTO: this many vertices.
    Auto(u32),
    /// DRAW_INDEX_OFFSET_2: `count` indices starting at the placed index range.
    Indexed { ty: vk::IndexType, index: Place, count: u32 },
    /// The indirect forms: `count` argument records `stride` bytes apart; an indexed one also fetches its indices.
    Indirect { indexed: bool, args: Place, count: u32, stride: u32, index: Option<(vk::IndexType, Place)> },
}

impl Issue {
    fn indexed(&self) -> bool {
        match self {
            Issue::Auto(_) => false,
            Issue::Indexed { .. } => true,
            Issue::Indirect { indexed, .. } => *indexed,
        }
    }

    /// The ranges the draw reads through its own commands (not through a stage's descriptors).
    fn uses(&self) -> Vec<(UseKey, BufRef, Use)> {
        let index_use = |p: &Place| (UseKey::Index { base: p.range.base, len: p.range.len }, p.buf, Use::Read);
        match self {
            Issue::Auto(_) => Vec::new(),
            Issue::Indexed { index, .. } => vec![index_use(index)],
            Issue::Indirect { args, index, .. } => {
                let mut v = vec![(UseKey::Args { base: args.range.base, len: args.range.len }, args.buf, Use::Indirect)];
                if let Some((_, p)) = index {
                    v.push(index_use(p));
                }
                v
            }
        }
    }
}

/// An argument record is 20 bytes for an indexed draw and 16 for the others (`VkDrawIndexedIndirectCommand` and
/// `VkDrawIndirectCommand`, the layouts AMD's driver headers give and the saved frames agree with).
const fn record_bytes(indexed: bool) -> u64 {
    if indexed { 20 } else { 16 }
}

/// A save hole kind found on a range, or the range's arena run and offset: the range placed for the draw.
fn place(cx: &Ctx<'_>, range: GuestRange, align: u64, misaligned: &'static str) -> Result<Place, &'static str> {
    let buf = cx.io.arena.locate(range)?;
    if let Some(kind) = cx.io.arena.save_hole(range) {
        return Err(save_kind_name(kind));
    }
    if buf.offset % align != 0 {
        return Err(misaligned);
    }
    Ok(Place { range, buf })
}

/// VGT_INDEX_TYPE (uconfig 0x243, bits 1:0: 0 16-bit, 1 32-bit, 2 8-bit; AMD's `VGT_INDEX_TYPE_MODE`): the Vulkan type
/// and the index width in bytes. The 8-bit type needs an extension this lane does not use.
fn index_type_of(regs: &Regs) -> Result<(vk::IndexType, u64), &'static str> {
    match regs.get(Space::Uc, 0x243) & 3 {
        0 => Ok((vk::IndexType::UINT16, 2)),
        1 => Ok((vk::IndexType::UINT32, 4)),
        _ => Err(refusal::INDEX_TYPE_UNSUPPORTED),
    }
}

/// The index state Vulkan does not express: a VGT_INDX_OFFSET (0x28408) other than 0, and a primitive restart whose
/// reset index (0x2840C) is not all ones of the index width (Vulkan's restart index is fixed).
fn index_state_ok(regs: &Regs, width: u64) -> Result<(), &'static str> {
    use targets::ctx;
    if ctx(regs, 0x28408) != 0 {
        return Err(refusal::INDEX_OFFSET_UNSUPPORTED);
    }
    let prim = regs.get(Space::Uc, 0x242) & 0x3F;
    if ctx(regs, 0x28A94) & 1 != 0 && matches!(prim, 3 | 5 | 6) {
        let all_ones = if width == 2 { 0xFFFF } else { 0xFFFF_FFFF };
        if ctx(regs, 0x2840C) != all_ones {
            return Err(refusal::RESTART_INDEX_UNSUPPORTED);
        }
    }
    Ok(())
}

/// The hole area of a draw: the first target's base and the draw's scissor.
fn area_of(regs: &Regs, tgt: &Targets, facts: &DsFacts, sel: ColorSelect, indexed: bool) -> Option<Area> {
    let mut a = tgt.first_base().zip(tgt.area()).map(|(surface, (w, h))| Area { surface, x: 0, y: 0, w, h })?;
    // The scissor of the draw is the area it would have touched.
    if let Ok(s) = state_of(regs, tgt, facts, sel, indexed) {
        (a.x, a.y, a.w, a.h) = (s.scissor.offset.x.max(0) as u32, s.scissor.offset.y.max(0) as u32, s.scissor.extent.width, s.scissor.extent.height);
    }
    Some(a)
}

/// What a draw reads that a skipped command may have written. An unknown writer may have written anything the draw
/// reads (its descriptors, constants and every buffer and texture it binds): the draw refuses. Otherwise the memory
/// each stage's preparation read (its pointer chains, descriptors and scalar-loaded constants), each buffer
/// the stage's code reads, a direct index buffer and each texture is checked against the ranges noted; a refusal
/// is `unrun_writer_read` for buffers and `read_before_write` for a texture (the name the image store gives the
/// surfaces a skipped draw would have written). Indirect arguments and an indirect draw's indices are
/// `check_indirect`'s.
fn check_unrun_reads(cx: &Ctx<'_>, pair: &StagePair, items: [&[Item]; 2], issue: &Issue) -> Result<(), &'static str> {
    let unrun = &*cx.unrun;
    if unrun.unknown > 0 {
        return Err(refusal::UNRUN_WRITER_READ);
    }
    if let Issue::Indexed { index, .. } = issue {
        if unrun.covers(index.range) {
            return Err(refusal::UNRUN_WRITER_READ);
        }
    }
    for (io, items) in [(Some(&pair.vertex), items[0]), (pair.pixel.as_ref(), items[1])] {
        let Some(io) = io else { continue };
        // The stage's own words: the pointer chains, descriptors and scalar-loaded constants it was prepared from.
        if io.reads.iter().any(|&(base, len)| unrun.covers(GuestRange { base, len })) {
            return Err(refusal::UNRUN_WRITER_READ);
        }
        for item in items {
            match *item {
                Item::Buffer { res, .. } if io.is_read(res) => {
                    let (r, ..) = io.buffer(res)?;
                    if unrun.covers(r) {
                        return Err(refusal::UNRUN_WRITER_READ);
                    }
                }
                Item::Image { res, .. } => {
                    if super::images::texture_bytes(&io.texture(res)?).is_ok_and(|r| unrun.covers_memory(r)) {
                        return Err(hole::READ_BEFORE_WRITE);
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// A skipped stage's stores: the range of each buffer it stores to, the memory of each storage image, and the image
/// named to the image store. A pointer store, an unbounded buffer or an image whose extent is not modelled cannot be
/// bounded: `unknown`, with its cause.
fn note_stage_writes(io: &StageIo, cx: &mut Ctx<'_>, unknown: &mut Option<&'static str>) {
    for (res, w) in io.written.iter().enumerate() {
        if !*w {
            continue;
        }
        match io.resources.get(res) {
            Some(Resolved::Buffer(v)) => match v.byte_size() {
                Some(0) => {}
                Some(n) => cx.unrun.note(GuestRange { base: v.base, len: n }),
                None => { unknown.get_or_insert("stage_store_buffer_unbounded"); },
            },
            Some(Resolved::Global(..)) => { unknown.get_or_insert("stage_store_pointer"); },
            Some(Resolved::Image(t)) => {
                cx.images.refused_write(t.base);
                match super::images::texture_write_bytes(&t.raw) {
                    Ok(r) => cx.unrun.note_image(r),
                    Err(why) => { unknown.get_or_insert(why); },
                }
            }
            Some(Resolved::ImageTable(_)) => { unknown.get_or_insert("stage_store_image_table"); },
            Some(Resolved::Sampler(_)) | None => { unknown.get_or_insert("stage_store_unresolved"); },
        }
    }
}

/// A skipped draw's targets, from the registers alone: every colour slot the draw could write (whatever the pixel
/// stage exports) and the depth surface when it writes depth. Each is named to the image store (`refused_write`) and its
/// memory goes on the book; a surface whose extent is not modelled (or MSAA) raises `unknown`.
fn note_target_writes(regs: &Regs, cx: &mut Ctx<'_>, unknown: &mut Option<&'static str>) {
    use targets::ctx;
    let msaa = ctx(regs, 0x28BE0) & 7 != 0;
    let cb_mode = (ctx(regs, 0x28808) >> 4) & 7;
    let sel = ColorSelect::of(regs, 0xFF);
    if cb_mode > 1 {
        unknown.get_or_insert("target_cb_mode");
    } else if cb_mode == 1 {
        for i in 0..8usize {
            if sel.mask(i) == 0 {
                continue;
            }
            match super::images::color_target_spec(regs, i as u32) {
                Ok(spec) => {
                    cx.images.refused_write(spec.base);
                    match super::images::target_bytes(&spec, false) {
                        Ok(_) if msaa => { unknown.get_or_insert("target_msaa_extent"); },
                        Ok(r) => cx.unrun.note_image(r),
                        Err(why) => { unknown.get_or_insert(why); },
                    }
                }
                // No colour target bound in this slot: nothing is written there.
                Err(super::images::name::TARGET_UNBOUND) => {}
                Err(_) => { unknown.get_or_insert("target_spec"); },
            }
        }
    }
    let (zinfo, sinfo) = (ctx(regs, 0x28040), ctx(regs, 0x28044));
    let (depth_bound, stencil_bound) = (zinfo & 3 != 0, sinfo & 1 != 0);
    if depth_bound || stencil_bound {
        let f = targets::ds_regs(regs, depth_bound, stencil_bound).facts();
        if f.z_write || f.s_write || f.clear_z || f.clear_s {
            match super::images::depth_target_spec(regs) {
                Ok(spec) => {
                    cx.images.refused_write(spec.base);
                    let stencil_base = ((ctx(regs, 0x2804C) as u64) << 8) | ((ctx(regs, 0x2806C) as u64 & 0xFF) << 40);
                    // The depth plane when it is bound; the stencil plane is memory of its own (a stencil-only
                    // surface is that plane alone).
                    let mut planes = Vec::new();
                    if depth_bound && (f.z_write || f.clear_z) {
                        planes.push(super::images::target_bytes(&spec, true));
                    }
                    if stencil_bound && (f.s_write || f.clear_s) {
                        planes.push(super::images::stencil_bytes(&spec, sinfo, stencil_base));
                    }
                    for plane in planes {
                        match plane {
                            Ok(_) if msaa => { unknown.get_or_insert("target_msaa_extent"); }
                            Ok(r) => cx.unrun.note_image(r),
                            Err(why) => { unknown.get_or_insert(why); }
                        }
                    }
                }
                Err(_) => { unknown.get_or_insert("target_spec"); }
            }
        }
    }
}

impl DrawLane {
    pub fn new(dev: Box<dyn DrawDevice>, stages: Box<dyn Stages>) -> DrawLane {
        DrawLane { dev, stages, group: None, last: None }
    }

    /// The real lane: the process's Vulkan device and the old core's stage preparation.
    pub fn live() -> Result<DrawLane, String> {
        Ok(DrawLane::new(Box::new(VkDraw::new()?), Box::new(OldStages::default())))
    }

    /// Whether a rendering instance is open (tests).
    pub fn is_open(&self) -> bool {
        self.group.is_some()
    }

    fn end_group(&mut self) {
        if let Some(g) = self.group.take() {
            self.dev.end_rendering(g.cb);
        }
    }

    /// A skipped draw recorded nothing. Everything it would have written goes on the walk's book (`Unrun`), from its
    /// registers and its prepared stages (no execution): the surfaces it would have drawn into (every colour slot its
    /// registers could write, whatever its pixel stage exports, and the depth surface when it writes depth) are named
    /// to the image store, so a later read of one is `read_before_write` and the display is not counted as written by
    /// it, and their memory goes on the book; the buffer and image ranges its stages store to go on the book. Only
    /// what cannot be known (stages that did not prepare, an unbounded or pointer store, a target whose extent is not
    /// modelled) raises `unknown`, with its cause.
    fn note_skipped_writes(&mut self, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, prepared: Option<&StagePair>, refusal_name: &'static str) {
        let fresh;
        let pair = match prepared {
            Some(p) => Some(p),
            None if refusal_name == refusal::STAGE_PREPARE_FAILED => None,
            None => match self.stages.prepare(c.regs) {
                Ok(p) => {
                    fresh = p;
                    Some(&fresh)
                }
                Err(_) => None,
            },
        };
        let mut unknown = None;
        match pair {
            Some(p) => {
                note_stage_writes(&p.vertex, cx, &mut unknown);
                if let Some(px) = &p.pixel {
                    note_stage_writes(px, cx, &mut unknown);
                }
            }
            None => unknown = Some("draw_stages_unprepared"),
        }
        note_target_writes(c.regs, cx, &mut unknown);
        // One command, one unknown: the first thing about it that cannot be bounded.
        if let Some(why) = unknown {
            cx.unrun.raise(why);
        }
    }

    /// DRAW_INDEX_OFFSET_2 (payload: max size, index offset, index count, draw initiator): the checks before the stages
    /// are prepared. None: nothing to draw.
    fn plan_offset(&self, c: &CommandCtx<'_>, cx: &Ctx<'_>) -> Result<Option<Issue>, Skip> {
        let regs = c.regs;
        let Some(&[max_size, offset, count, initiator]) = c.payload.get(..4) else { return Err(Skip { detail: Some(c.opcode), ..Skip::of(refusal::DRAW_OPCODE_UNSUPPORTED) }) };
        if initiator != 0 {
            return Err(Skip::of(refusal::DRAW_INITIATOR));
        }
        let (ty, width) = index_type_of(regs)?;
        if c.index_base % width != 0 {
            return Err(Skip::of(refusal::INDEX_BASE_MISALIGNED));
        }
        if u64::from(offset) + u64::from(count) > u64::from(max_size) {
            return Err(Skip::of(refusal::INDEX_PAST_MAX_SIZE));
        }
        if count == 0 {
            return Ok(None);
        }
        index_state_ok(regs, width)?;
        let base = c.index_base.checked_add(u64::from(offset) * width).ok_or(hole::ARENA_GAP)?;
        let index = place(cx, GuestRange { base, len: u64::from(count) * width }, width, refusal::INDEX_BASE_MISALIGNED)?;
        Ok(Some(Issue::Indexed { ty, index, count }))
    }

    /// DRAW_INDEX_INDIRECT, DRAW_INDEX_INDIRECT_MULTI and DRAW_INDIRECT: the checks before the stages are prepared.
    /// Payloads: [data offset, base vertex loc | start index loc << 16, start instance loc, initiator] and, multi,
    /// [data offset, locs, start instance loc, flags, count, count address lo, hi, stride, initiator] (AMD's packet
    /// layouts). None: nothing to draw.
    fn plan_indirect(&self, c: &CommandCtx<'_>, cx: &Ctx<'_>) -> Result<Option<Issue>, Skip> {
        let regs = c.regs;
        let indexed = c.opcode != op::DRAW_INDIRECT;
        let multi = c.opcode == op::DRAW_INDEX_INDIRECT_MULTI;
        let words = if multi { 9 } else { 4 };
        if c.payload.len() < words {
            return Err(Skip { detail: Some(c.opcode), ..Skip::of(refusal::DRAW_OPCODE_UNSUPPORTED) });
        }
        let p = |i: usize| c.payload[i];
        // The initiator the saved frames carry: DMA source for the indexed forms, auto index for DRAW_INDIRECT.
        let initiator = if multi { p(8) } else { p(3) };
        if initiator != if indexed { 0 } else { 2 } {
            return Err(Skip::of(refusal::DRAW_INITIATOR));
        }
        if p(1) != 0 || p(2) != 0 {
            return Err(Skip::of(refusal::INDIRECT_SGPR_LOCS));
        }
        let record = record_bytes(indexed);
        let caps = self.dev.caps();
        let (count, stride) = if multi {
            let flags = p(3);
            // Bits 15:0 draw index loc, 28 start index enable (both name an SGPR the CP would write).
            if flags & 0xFFFF != 0 || flags & (1 << 28) != 0 {
                return Err(Skip::of(refusal::INDIRECT_SGPR_LOCS));
            }
            if flags & (1 << 30) != 0 {
                return Err(Skip::of(refusal::MULTI_COUNT_INDIRECT));
            }
            if flags & (1 << 31) != 0 {
                return Err(Skip::of(refusal::MULTI_DRAW_INDEX));
            }
            if flags & (1 << 27) != 0 {
                return Err(Skip::of(refusal::MULTI_USE_VGPRS));
            }
            let (count, stride) = (p(4), p(7));
            if count == 0 {
                return Ok(None);
            }
            if count > caps.max_indirect_count.max(1) {
                return Err(Skip::of(refusal::MULTI_DRAW_INDIRECT_UNAVAILABLE));
            }
            if count > 1 && (stride % 4 != 0 || u64::from(stride) < record) {
                return Err(Skip::of(refusal::MULTI_STRIDE));
            }
            (count, if count > 1 { stride } else { record as u32 })
        } else {
            (1, record as u32)
        };
        // Records may carry a start instance (the GPU wrote them: unread): Vulkan allows that only with the feature.
        if !caps.draw_indirect_first_instance {
            return Err(Skip::of(refusal::INDIRECT_FIRST_INSTANCE_UNAVAILABLE));
        }
        let mut width = 0;
        let mut ty = vk::IndexType::UINT16;
        if indexed {
            (ty, width) = index_type_of(regs)?;
            if c.index_base % width != 0 {
                return Err(Skip::of(refusal::INDEX_BASE_MISALIGNED));
            }
            index_state_ok(regs, width)?;
        }
        let args_base = c.draw_indirect_base.checked_add(u64::from(p(0))).ok_or(hole::ARENA_GAP)?;
        let args_len = u64::from(count - 1) * u64::from(stride) + record;
        let args = place(cx, GuestRange { base: args_base, len: args_len }, 4, refusal::INDIRECT_ARGS_MISALIGNED)?;
        let index = if indexed {
            if c.index_count == 0 {
                return Err(Skip::of(refusal::BUFFER_EMPTY));
            }
            let range = GuestRange { base: c.index_base, len: u64::from(c.index_count) * width };
            Some((ty, place(cx, range, width, refusal::INDEX_BASE_MISALIGNED)?))
        } else {
            None
        };
        Ok(Some(Issue::Indirect { indexed, args, count, stride, index }))
    }

    /// What an indirect draw needs once its stages are prepared: the start-instance form the store has, no skipped
    /// command that may have written its arguments or indices, and base vertex and start instance words that are
    /// zero (read from the arena while no recorded command wrote them; else named after the draw). Returns the holes
    /// to name with a draw that goes through.
    fn check_indirect(&self, cx: &Ctx<'_>, pair: &StagePair, issue: &Issue) -> Result<Vec<&'static str>, Skip> {
        let Issue::Indirect { indexed, args, count, stride, index } = issue else { return Ok(Vec::new()) };
        match pair.instance {
            Instance::Unread => return Err(Skip::of(refusal::INSTANCE_SLOT_UNREAD)),
            Instance::Slot(_) => return Err(Skip::of(refusal::STORE_BASE_INSTANCE_FORM)),
            Instance::NoSlot => {}
        }
        let unrun = |name: &'static str| Skip { detail: Some(cx.unrun.unknown.min(u64::from(u32::MAX)) as u32), ..Skip::of(name) };
        if cx.unrun.covers(args.range) {
            return Err(unrun(refusal::INDIRECT_ARGS_UNRUN_WRITER));
        }
        if index.as_ref().is_some_and(|(_, p)| cx.unrun.covers(p.range)) {
            return Err(unrun(refusal::INDEX_UNRUN_WRITER));
        }
        // Words per record: (base vertex or start vertex, start instance).
        let (vertex_word, instance_word) = if *indexed { (3, 4) } else { (2, 3) };
        let record = record_bytes(*indexed) as usize;
        let (mut vertex_unread, mut instance_unread) = (false, false);
        for i in 0..u64::from(*count) {
            let at = GuestRange { base: args.range.base + i * u64::from(*stride), len: record as u64 };
            let mut bytes = [0u8; 20];
            match cx.io.arena.read(at, &mut bytes[..record]) {
                Ok(()) => {
                    let word = |k: usize| u32::from_le_bytes([bytes[4 * k], bytes[4 * k + 1], bytes[4 * k + 2], bytes[4 * k + 3]]);
                    if word(vertex_word) != 0 {
                        return Err(Skip::of(refusal::INDIRECT_BASE_VERTEX));
                    }
                    if word(instance_word) != 0 {
                        return Err(Skip::of(refusal::INDIRECT_START_INSTANCE));
                    }
                }
                Err(super::compute::refusal::DESC_BLOCK_GPU_WRITTEN) => {
                    vertex_unread = true;
                    instance_unread = true;
                }
                Err(e) => return Err(Skip::of(e)),
            }
        }
        let mut notes = Vec::new();
        if vertex_unread {
            notes.push(refusal::INDIRECT_BASE_VERTEX_UNREAD);
        }
        if instance_unread {
            notes.push(refusal::INDIRECT_START_INSTANCE_UNREAD);
        }
        Ok(notes)
    }

    fn run(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, prepared: &mut Option<StagePair>) -> Result<Drawn, Skip> {
        let _ = at;
        let direct = matches!(c.opcode, op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2);
        let indirect = matches!(c.opcode, op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT);
        if !direct && !indirect {
            return Err(Skip { detail: Some(c.opcode), ..Skip::of(refusal::DRAW_OPCODE_UNSUPPORTED) });
        }
        if c.predicated {
            return Err(Skip::of(refusal::DRAW_PREDICATED));
        }
        if direct && c.num_instances != 1 {
            return Err(Skip { detail: Some(c.num_instances), ..Skip::of(refusal::DRAW_INSTANCES) });
        }
        let planned = match c.opcode {
            op::DRAW_INDEX_AUTO => {
                let vertices = c.payload.first().copied().ok_or(refusal::DRAW_OPCODE_UNSUPPORTED)?;
                (vertices != 0).then_some(Issue::Auto(vertices))
            }
            op::DRAW_INDEX_OFFSET_2 => self.plan_offset(c, cx)?,
            _ => self.plan_indirect(c, cx)?,
        };
        let Some(issue) = planned else { return Ok(Drawn::default()) };
        let regs = c.regs;
        let pair: &StagePair = prepared.insert(self.stages.prepare(regs)?);
        if inert(regs, &[&pair.vertex].into_iter().chain(pair.pixel.as_ref()).collect::<Vec<_>>()) {
            // It writes nothing the native frame holds (HTILE only): it draws no pixel, as an empty scissor does.
            return Ok(Drawn::default());
        }
        self.issue(c, cx, pair, issue)
    }

    fn issue(&mut self, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, pair: &StagePair, issue: Issue) -> Result<Drawn, Skip> {
        let regs = c.regs;
        let indexed = issue.indexed();
        let sel = ColorSelect::of(regs, pair.pixel.as_ref().map_or(0, |p| p.mrt_mask));
        let notes = match self.check_indirect(cx, pair, &issue) {
            Ok(n) => n,
            Err(mut s) => {
                // Best effort: where on screen the draw would have been.
                s.area = targets::decode(regs, sel).ok().and_then(|(t, f)| area_of(regs, &t, &f, sel, indexed));
                return Err(s);
            }
        };
        let key = GraphicsKey { vertex: pair.vertex.code_hash, pixel: pair.pixel.as_ref().map(|p| p.code_hash) };
        let program = cx.shaders.graphics(&key)?;
        let (tgt, facts) = targets::decode(regs, sel)?;
        match self.draw_checked(c, cx, pair, &program, &tgt, &facts, sel, &issue) {
            Err(e) => Err(Skip { area: area_of(regs, &tgt, &facts, sel, indexed), ..Skip::of(e) }),
            Ok(false) => {
                // Nothing is drawn, but the vertex stage runs whatever the scissor says: its stores are not recorded.
                let mut unknown = None;
                note_stage_writes(&pair.vertex, cx, &mut unknown);
                if let Some(why) = unknown {
                    cx.unrun.raise(why);
                }
                Ok(Drawn::default())
            }
            Ok(true) => Ok(Drawn { area: if notes.is_empty() { None } else { area_of(regs, &tgt, &facts, sel, indexed) }, notes }),
        }
    }

    /// Records the draw. Ok(true): drawn; Ok(false): nothing of it is inside the scissor.
    #[allow(clippy::too_many_arguments)]
    fn draw_checked(
        &mut self, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, pair: &StagePair, program: &GraphicsProgram, tgt: &Targets, facts: &DsFacts,
        sel: ColorSelect, issue: &Issue,
    ) -> Result<bool, &'static str> {
        let regs = c.regs;
        let caps = self.dev.caps();
        let state = state_of(regs, tgt, facts, sel, issue.indexed())?;
        if state.scissor.extent.width == 0 || state.scissor.extent.height == 0 {
            // Nothing of the draw is inside the scissor: it draws no pixel.
            return Ok(false);
        }
        // The class of each exported slot against the bound target's (a store record made from a saved frame knows it).
        let bound: [Option<vk::Format>; 8] = std::array::from_fn(|i| tgt.colors[i].map(|c| c.format));
        crate::gpu::native_pass::direct::store_client::check_mrt_classes(&program.mrt, &bound).map_err(|r| r.name())?;
        state.validate(caps, GraphicsShaders { vertex: program.vertex, geometry: vk::ShaderEXT::null(), fragment: program.pixel.unwrap_or_default() })?;
        if program.pixel.is_some() != pair.pixel.is_some() {
            return Err(refusal::STORE_BINDINGS_DIFFER);
        }
        let v_items = pair.vertex.items()?;
        check_program(program, GfxStage::Vertex, &v_items)?;
        let p_items = match &pair.pixel {
            Some(p) => {
                let items = p.items()?;
                check_program(program, GfxStage::Pixel, &items)?;
                items
            }
            None => Vec::new(),
        };
        // What the draw reads and writes, resolved to keys now (nothing recorded yet).
        let mut needs: Vec<UseKey> = Vec::new();
        for (io, items) in [(Some(&pair.vertex), &v_items), (pair.pixel.as_ref(), &p_items)] {
            let Some(io) = io else { continue };
            for item in items {
                match *item {
                    Item::Buffer { res, .. } => {
                        let (r, ..) = io.buffer(res)?;
                        needs.push(UseKey::Buffer { base: r.base, len: r.len, write: io.is_written(res) });
                    }
                    Item::Image { res, .. } => needs.push(UseKey::Texture(io.texture(res)?)),
                    Item::Sampler { res, .. } => {
                        io.sampler(res)?;
                    }
                    Item::Sgpr { .. } => {}
                }
            }
        }
        let uses = issue.uses();
        // The rendering instance goes on only when the targets are the same and every use is already declared
        // (a barrier or an upload cannot be recorded inside it). An index range or argument records not yet declared
        // may be declared inside it when the recorder says no barrier is owed for them.
        let cb = cx.io.rec.cmd();
        let same = self.group.as_ref().is_some_and(|g| {
            g.cb == cb
                && g.targets == *tgt
                && needs.iter().all(|n| g.declared.contains(n))
                && uses.iter().all(|(k, b, u)| g.declared.contains(k) || !cx.io.rec.would_barrier(*b, *u))
        });
        if same {
            if let Some(g) = self.group.as_mut() {
                for (k, b, u) in &uses {
                    if !g.declared.contains(k) {
                        cx.io.rec.buffer_use(*b, *u);
                        g.declared.push(*k);
                    }
                }
            }
        } else {
            self.end_group();
            self.begin_group(cx, regs, tgt, facts, &needs, &uses, cb, pair, &v_items, &p_items)?;
        }
        // Reads that follow a skipped writer (after the checks above, so those keep their names): the draw refuses.
        check_unrun_reads(cx, pair, [&v_items, &p_items], issue)?;
        let group = self.group.as_ref().expect("a group is open");
        // State, shaders, descriptors, the draw.
        let old = self.last.as_ref().filter(|(lcb, _)| *lcb == cb).map(|(_, s)| s);
        self.dev.set_state(cb, old, &state);
        self.last = Some((cb, state));
        self.dev.bind_shaders(cb, program.vertex, program.pixel);
        let mut writes: Vec<DescWrite> = Vec::new();
        let mut sgpr_pc_used = false;
        for (io, items) in [(Some(&pair.vertex), &v_items), (pair.pixel.as_ref(), &p_items)] {
            let Some(io) = io else { continue };
            let mut data = io.sgpr_data.clone();
            let mut sgpr_item = None;
            let mut stage_writes: Vec<DescWrite> = Vec::new();
            for item in items {
                match *item {
                    Item::Sgpr { binding, uniform } => sgpr_item = Some((binding, uniform)),
                    Item::Buffer { binding, res } => {
                        let (r, stride, limit) = io.buffer(res)?;
                        let (_, placed) = group.buffers.iter().find(|(k, _)| *k == (r.base, r.len)).ok_or(refusal::BINDING_MISMATCH)?;
                        let (buffer, offset, range) = place_buffer(io, res, r.len, *placed, self.dev.min_storage_alignment(), stride, limit, &mut data)?;
                        stage_writes.push(DescWrite::Buffer { binding, uniform: false, buffer, offset, range });
                    }
                    Item::Image { binding, res } => {
                        let t = io.texture(res)?;
                        let (_, s) = group.textures.iter().find(|(k, _)| *k == t).ok_or(refusal::BINDING_MISMATCH)?;
                        stage_writes.push(DescWrite::Image { binding, view: s.view });
                    }
                    Item::Sampler { binding, res } => {
                        let s = (io.sampler(res)?, io.uses_of(res));
                        let (_, smp) = group.samplers.iter().find(|(k, _)| *k == s).ok_or(refusal::BINDING_MISMATCH)?;
                        stage_writes.push(DescWrite::Sampler { binding, sampler: *smp });
                    }
                }
            }
            if let Some((binding, uniform)) = sgpr_item {
                let align = if uniform { self.dev.min_uniform_alignment() } else { self.dev.min_storage_alignment() };
                let up = self.dev.upload(&data, align)?;
                let range = if uniform { up.len.next_multiple_of(16) } else { up.len };
                writes.push(DescWrite::Buffer { binding, uniform, buffer: up.buffer, offset: up.offset, range });
            }
            sgpr_pc_used |= io.sgpr_pc.is_some();
            writes.extend(stage_writes);
        }
        self.dev.push_descriptors(cb, program.pipeline_layout, &writes);
        if sgpr_pc_used {
            // Each stage's data block starts at its binding's offset: the dword offset the shader adds is 0.
            self.dev.push_sgpr_bases(cb, program.pipeline_layout, [0, 0]);
        }
        // The index buffer, bound again only when it changes inside the instance.
        let index = match issue {
            Issue::Indexed { ty, index, .. } => Some((*ty, index)),
            Issue::Indirect { index: Some((ty, p)), .. } => Some((*ty, p)),
            _ => None,
        };
        if let Some((ty, p)) = index {
            let bind = (p.buf.buffer, p.buf.offset, ty);
            let g = self.group.as_mut().expect("a group is open");
            if g.index != Some(bind) {
                g.index = Some(bind);
                self.dev.bind_index(cb, bind.0, bind.1, ty);
            }
        }
        match issue {
            Issue::Auto(vertices) => self.dev.draw(cb, *vertices),
            Issue::Indexed { count, .. } => self.dev.draw_indexed(cb, *count),
            Issue::Indirect { indexed: true, args, count, stride, .. } => self.dev.draw_indexed_indirect(cb, args.buf.buffer, args.buf.offset, *count, *stride),
            Issue::Indirect { indexed: false, args, count, stride, .. } => self.dev.draw_indirect(cb, args.buf.buffer, args.buf.offset, *count, *stride),
        }
        // The draw is recorded: only now do its targets count as written (a draw refused above wrote nothing).
        let group = self.group.as_ref().expect("a group is open");
        for (i, color) in group.colors.iter().enumerate() {
            if let Some(s) = color.filter(|_| sel.mask(i) != 0) {
                cx.images.mark_written(s.base);
            }
        }
        if let Some(d) = group.depth.filter(|_| facts.z_write || facts.s_write || facts.clear_z || facts.clear_s) {
            cx.images.mark_written(d.base);
        }
        Ok(true)
    }

    /// Opens a rendering instance: resolves the targets and every resource the draw needs, declares their uses to
    /// the recorder, then begins.
    #[allow(clippy::too_many_arguments)]
    fn begin_group(
        &mut self, cx: &mut Ctx<'_>, regs: &Regs, tgt: &Targets, facts: &DsFacts, needs: &[UseKey], uses: &[(UseKey, BufRef, Use)], cb: vk::CommandBuffer,
        pair: &StagePair, v_items: &[Item], p_items: &[Item],
    ) -> Result<(), &'static str> {
        let mut colors: Vec<Option<Surface>> = Vec::new();
        for slot in 0..tgt.color_count() {
            colors.push(match tgt.colors[slot] {
                Some(_) => Some(cx.images.color_target(&mut cx.io, regs, slot as u32)?),
                None => None,
            });
        }
        let depth = match tgt.depth {
            Some(_) => Some(cx.images.depth_target(&mut cx.io, regs)?),
            None => None,
        };
        let mut g = Group { cb, targets: *tgt, colors, depth, textures: Vec::new(), samplers: Vec::new(), buffers: Vec::new(), declared: Vec::new(), index: None };
        for (io, items) in [(Some(&pair.vertex), v_items), (pair.pixel.as_ref(), p_items)] {
            let Some(io) = io else { continue };
            for item in items {
                match *item {
                    Item::Buffer { res, .. } => {
                        let (r, ..) = io.buffer(res)?;
                        if g.buffers.iter().any(|(k, _)| *k == (r.base, r.len)) {
                            continue;
                        }
                        let placed = if r.len == 0 { return Err(refusal::BUFFER_EMPTY) } else { cx.io.arena.locate(r)? };
                        g.buffers.push(((r.base, r.len), placed));
                    }
                    Item::Image { res, .. } => {
                        let t = io.texture(res)?;
                        if g.textures.iter().any(|(k, _)| *k == t) {
                            continue;
                        }
                        let s = cx.images.texture(&mut cx.io, &t, false)?;
                        if g.colors.iter().flatten().chain(g.depth.iter()).any(|a| a.image == s.image) {
                            return Err(refusal::TEXTURE_IS_TARGET);
                        }
                        g.textures.push((t, s));
                    }
                    Item::Sampler { res, .. } => {
                        let s = (io.sampler(res)?, io.uses_of(res));
                        if g.samplers.iter().any(|(k, _)| *k == s) {
                            continue;
                        }
                        let smp = cx.images.sampler_used(&s.0, s.1)?;
                        g.samplers.push((s, smp));
                    }
                    Item::Sgpr { .. } => {}
                }
            }
        }
        // Uses, before the rendering begins.
        for n in needs {
            match *n {
                UseKey::Buffer { base, len, write } => {
                    if let Some((_, b)) = g.buffers.iter().find(|(k, _)| *k == (base, len)) {
                        cx.io.rec.buffer_use(*b, if write { Use::Write } else { Use::Read });
                    }
                }
                UseKey::Texture(t) => {
                    if let Some((_, s)) = g.textures.iter().find(|(k, _)| *k == t) {
                        cx.io.rec.image_use(s.image, s.aspect, Use::Read);
                    }
                }
                // The draw's own ranges are in `uses`.
                UseKey::Index { .. } | UseKey::Args { .. } => {}
            }
            g.declared.push(*n);
        }
        for (k, b, u) in uses {
            cx.io.rec.buffer_use(*b, *u);
            g.declared.push(*k);
        }
        for s in g.colors.iter().flatten() {
            cx.io.rec.image_use(s.image, s.aspect, Use::Color);
        }
        if let Some(d) = &g.depth {
            cx.io.rec.image_use(d.image, d.aspect, Use::Depth { write: facts.z_write || facts.s_write });
        }
        let views = PassViews {
            area: tgt.area().ok_or(targets::refusal::NO_TARGET)?,
            colors: g.colors.iter().map(|s| s.map(|s| s.view)).collect(),
            depth: match (&g.depth, tgt.depth) {
                (Some(s), Some(d)) => Some((s.view, d.has_depth, d.has_stencil)),
                _ => None,
            },
        };
        self.dev.begin_rendering(cb, &views);
        self.group = Some(g);
        Ok(())
    }
}

/// Places a buffer resource for the descriptor: the arena offset aligned down to the device's storage alignment,
/// the bias that remains, and the resource's info block in the SGPR data (as the old core fills it:
/// `[bias, stride, bound bytes, structured limit]`). Returns (buffer, offset, range).
#[allow(clippy::too_many_arguments)]
fn place_buffer(
    io: &StageIo, res: usize, size: u64, placed: BufRef, align: u64, stride: u32, limit: u32, data: &mut [u32],
) -> Result<(vk::Buffer, u64, u64), &'static str> {
    let off = placed.offset & !(align - 1);
    let bias = placed.offset - off;
    let mut range = (bias + size).next_multiple_of(4);
    // `Spec::hw_bounds`: loads past the range read 0 on the device; a buffer whose scalar loads go unchecked ends
    // where their checks did (dword (bias + o) / 4 is in range exactly when o < size, whatever the bias).
    if io.hw_bounds && res < 64 && io.unchecked_res & (1u64 << res) != 0 {
        let exact = (bias & !3) + size.next_multiple_of(4);
        range = range.min(exact);
    }
    let ri = io.res_info + tr::RES_INFO_DWORDS as usize * res;
    let block = data.get_mut(ri..ri + 4).ok_or(refusal::BINDING_MISMATCH)?;
    block.copy_from_slice(&[bias as u32, stride, size.min(u32::MAX as u64) as u32, limit]);
    Ok((placed.buffer, off, range))
}

impl DrawConsumer for DrawLane {
    fn draw(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Verdict {
        let mut prepared = None;
        match self.run(at, c, cx, &mut prepared) {
            Ok(d) => {
                // Drawn, with holes for what was not proven (GPU-written argument words).
                for name in d.notes {
                    let mut h = Hole::new(name, c.at);
                    h.at = Some(*at);
                    h.area = d.area;
                    cx.io.holes.hole(h);
                }
                Verdict::Done
            }
            Err(s) => {
                self.note_skipped_writes(c, cx, prepared.as_ref(), s.name);
                let mut h = Hole::new(s.name, c.at);
                h.at = Some(*at);
                h.area = s.area;
                cx.io.holes.hole(h);
                match s.detail {
                    Some(d) => Verdict::SkipDetail(s.name, d),
                    None => Verdict::Skip(s.name),
                }
            }
        }
    }

    fn close(&mut self, _cx: &mut Ctx<'_>) {
        self.end_group();
    }
}

#[cfg(test)]
mod tests;
