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
//! address and screen area), never drawn with a guessed value. Only DRAW_INDEX_AUTO is drawn; the other forms refuse
//! by name.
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

use super::compute::{At, BindKind, GuestRange, LOOP_WATCHDOG_STOPPED, LOOP_WATCHDOG_UNREAD, Verdict, WATCHDOG_SLOT_BYTES, WATCHDOG_SLOTS, refusal as cs_refusal};
use super::issue::seam::{Area, BufRef, Ctx, DrawConsumer, GfxStage, GraphicsKey, GraphicsProgram, Hole, ImageUses, Surface, Use};
use super::reader::CommandCtx;
use super::regs::{Regs, Space};
use super::targets::{self, ColorSelect, PassViews, Targets};
use crate::gpu::native_pass::direct::device::Capabilities;
use crate::gpu::native_pass::direct::part::{
    DsFacts, EmitState, RasterEmission, RasterRegs, Seven, depth_clamp_of, scissor_of, topology_of, viewport_of,
};
use crate::gpu::native_pass::direct::shaders::GraphicsShaders;
use crate::gpu::native_pass::tables;
use crate::gpu::desc::Tsharp;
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
    /// `binding_kind_unsupported`, naming the translation's binding kind the lane has no form for (the kinds it
    /// binds are `Item`'s: SGPR block, buffer, sampled image, sampler).
    pub fn binding_kind(kind: super::BindingKind) -> &'static str {
        use super::BindingKind as K;
        match kind {
            K::ImageAlt(_) => "binding_kind_unsupported:image_alt",
            K::StorageImage(_) => "binding_kind_unsupported:storage_image",
            K::StorageImageMips(_) => "binding_kind_unsupported:storage_image_mips",
            K::ImageArray(_) => "binding_kind_unsupported:image_array",
            K::Gds => "binding_kind_unsupported:gds",
            K::Debug => "binding_kind_unsupported:debug",
            K::LodStats => "binding_kind_unsupported:lod_stats",
            K::Address(_) => "binding_kind_unsupported:address",
            K::Marks => "binding_kind_unsupported:marks",
            K::SgprData | K::SgprUniform | K::Buffer(_) | K::Image(_) | K::Sampler(_) | K::CompareSampler(_) | K::Watchdog => BINDING_KIND,
        }
    }
    pub const COMPARE_SAMPLER: &str = "compare_sampler_unsupported";
    pub const ADDRESS_MODE: &str = "address_mode_unsupported";
    pub const BATCHED: &str = "batched_stage_unsupported";
    /// A V# whose OOB_SELECT says no range check (`Vsharp::byte_size`): nothing proves how far the shader reaches.
    pub const BUFFER_UNBOUNDED: &str = "buffer_unbounded:v_sharp_no_range_check";
    /// A global (pointer) resource whose extent the program's own code does not give (`Resolved::Global`'s size).
    pub const BUFFER_UNBOUNDED_GLOBAL: &str = "buffer_unbounded:global_extent_unknown";
    pub const BUFFER_EMPTY: &str = "buffer_empty";
    pub const BINDING_MISMATCH: &str = "binding_resource_mismatch";
    pub const IMAGE_TABLE: &str = "image_table_unsupported";
    pub const TEXTURE_IS_TARGET: &str = "texture_is_target";
    pub const SGPR_RING_FULL: &str = "sgpr_ring_full";
    /// A pixel stage that stores to an image, whose depth and stencil tests may reject a fragment, built without the
    /// early tests: where the hardware ran the shader for a rejected fragment is not proven.
    pub const PS_STORE_TEST_ORDER: &str = "ps_image_store_test_order_unproven";
    /// The draw's DEPTH_BEFORE_SHADER is not what the stored pixel stage was built with.
    pub const PS_EARLY_TESTS_DIFFER: &str = "ps_early_tests_differ_from_store";
    /// The draw asks for early tests and the pixel stage exports depth or stencil (DB_SHADER_CONTROL bits 0 to 2): the
    /// translation drops the early tests for a depth export (`translate/mod.rs`, Fragment `execution_mode`), so the stored
    /// order is not the one the draw asked for. Refused, not assumed.
    pub const PS_EARLY_TESTS_DEPTH_EXPORT: &str = "ps_early_tests_with_depth_or_stencil_export_unproven";
    /// A storage image of a stage the lane has no form for (only the pixel stage's are bound).
    pub const STORAGE_IMAGE_VERTEX: &str = "binding_kind_unsupported:storage_image_vertex";
    /// A storage image that is also a target or sampled in the same draw.
    pub const STORAGE_IMAGE_ALIASED: &str = "storage_image_aliased";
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
    /// Per plan resource: the image operations the stage applies to it (`images::image_uses`).
    pub image_uses: Vec<ImageUses>,
}

impl StageIo {
    pub fn of(p: &Prepared) -> StageIo {
        let d = p.tr.derived();
        StageIo {
            code_hash: p.code_hash,
            bindings: p.tr.out.bindings.clone(),
            resources: p.resources.clone(),
            written: p.tr.plan.resources.iter().map(|r| r.written).collect(),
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
            image_uses: super::images::image_uses(&p.insts, &p.tr.plan),
        }
    }
}

/// The two stages of a draw.
pub struct StagePair {
    pub vertex: StageIo,
    pub pixel: Option<StageIo>,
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
    /// Stage addresses whose shader object was registered (see `register`).
    registered: std::collections::HashSet<u64>,
}

impl OldStages {
    /// Registers the shader object laid out after a stage's code, as the game's own registration did and as the
    /// store input's walk did (`census::locate_header`): the program's size is then the registered one, which is
    /// what the stage's code hash covers (and so what the store's `GraphicsKey` holds). A stage without a header
    /// next to its code (the eboot's) stays unregistered.
    fn register(&mut self, addr: u64) {
        if addr != 0 && self.registered.insert(addr) {
            let _ = super::census::locate_header(addr);
        }
    }
}

impl Stages for OldStages {
    fn prepare(&mut self, regs: &Regs) -> Result<StagePair, &'static str> {
        let view = RegView(regs);
        self.register(shaders::ngg_addr_of(&view));
        self.register(shaders::ps_addr_of(&view));
        let mut fail = |e: String| {
            self.last_error = Some(e);
            refusal::STAGE_PREPARE_FAILED
        };
        let vs = shaders::prepare_ngg(&view).map_err(&mut fail)?;
        let ps = if shaders::ps_addr_of(&view) != 0 { Some(shaders::prepare_ps(&view).map_err(&mut fail)?) } else { None };
        Ok(StagePair { vertex: StageIo::of(&vs), pixel: ps.as_ref().map(StageIo::of) })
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
    StorageImage { binding: u32, view: vk::ImageView },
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
    /// The loop watchdog's buffer, `WATCHDOG_SLOTS` slots of `WATCHDOG_SLOT_BYTES` (made at the first call).
    fn watchdog(&mut self) -> Result<vk::Buffer, &'static str> {
        Err(cs_refusal::WATCHDOG_UNAVAILABLE)
    }
}

/// Bytes of the SGPR data ring: a draw's stages take a few KiB each.
const RING_BYTES: u64 = 16 << 20;

/// The real device: the process's Vulkan context and its shader-object device (`ctx().direct`).
pub struct VkDraw {
    ring: vk::Buffer,
    mapped: *mut u8,
    used: u64,
    /// The loop watchdog's buffer (`WATCHDOG_SLOTS` slots), made at the first draw that has a loop.
    watchdog: Option<vk::Buffer>,
}

impl VkDraw {
    pub fn new() -> Result<VkDraw, String> {
        let c = crate::gpu::vk::ctx();
        if c.direct.is_none() {
            return Err("the shader-object device is not up (direct::device::enable_tool before vk::init)".into());
        }
        let (ring, _mem, mapped) = c.host_buffer(RING_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::UNIFORM_BUFFER)?;
        Ok(VkDraw { ring, mapped, used: 0, watchdog: None })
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
                DescWrite::Image { view, .. } | DescWrite::StorageImage { view, .. } => [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: vk::ImageLayout::GENERAL }],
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
                DescWrite::StorageImage { binding, .. } => vk::WriteDescriptorSet::default().dst_binding(binding).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&images[i]),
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

    fn watchdog(&mut self) -> Result<vk::Buffer, &'static str> {
        if let Some(b) = self.watchdog {
            return Ok(b);
        }
        // A slot's offset must be a valid storage-buffer offset: the Vulkan limit is at most 256 bytes.
        if self.min_storage_alignment() > WATCHDOG_SLOT_BYTES {
            return Err(cs_refusal::WATCHDOG_UNAVAILABLE);
        }
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let (buffer, _memory) = crate::gpu::vk::ctx().device_buffer(WATCHDOG_SLOTS * WATCHDOG_SLOT_BYTES, usage).map_err(|_| cs_refusal::WATCHDOG_UNAVAILABLE)?;
        self.watchdog = Some(buffer);
        Ok(buffer)
    }
}

// ---------------------------------------------------------------------------------------------
// State from the registers
// ---------------------------------------------------------------------------------------------

/// The pipeline state of a draw: the native part's `State` over the registers (`from_facts`), the blend of each
/// written slot, and the seven fields a register file proves. A value Vulkan or the old core's pipeline cannot
/// express is a named refusal.
pub(in crate::gpu) fn state_of(regs: &Regs, t: &Targets, facts: &DsFacts, sel: ColorSelect) -> Result<EmitState, &'static str> {
    use targets::ctx;
    let area = t.area().ok_or(targets::refusal::NO_TARGET)?;
    let clip = ctx(regs, 0x28810);
    let prim = regs.get(Space::Uc, 0x242) & 0x3F;
    let (topology, _class, rect) = topology_of(prim).ok_or(refusal::PRIMITIVE_UNSUPPORTED)?;
    if rect {
        return Err(refusal::RECT_LIST);
    }
    let console = [0x2843C, 0x28440, 0x28444, 0x28448, 0x2844C, 0x28450].map(|a| ctx(regs, a));
    let (viewport, approximated) = viewport_of(ctx(regs, 0x2840C), console, area);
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
        indexed: false,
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
    /// The stage's loop-watchdog scratch buffer: a slot of the draw lane's own zeroed buffer.
    Watchdog { binding: u32 },
    /// A T# the stage stores to (a storage image view in GENERAL).
    StorageImage { binding: u32, res: usize },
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
                BindingKind::Watchdog => Item::Watchdog { binding: b.binding },
                BindingKind::StorageImage(res) => Item::StorageImage { binding: b.binding, res },
                other => return Err(refusal::binding_kind(other)),
            });
        }
        Ok(out)
    }

    /// The buffer a resource names: guest range, stride and the structured-range limit of its info block.
    fn buffer(&self, res: usize) -> Result<(GuestRange, u32, u32), &'static str> {
        let (base, size, stride, limit, unbounded) = match self.resources.get(res) {
            Some(Resolved::Buffer(v)) => (v.base, v.byte_size(), v.stride, v.index_limit(), refusal::BUFFER_UNBOUNDED),
            Some(Resolved::Global(base, n)) => (*base, *n, 0, u32::MAX, refusal::BUFFER_UNBOUNDED_GLOBAL),
            _ => return Err(refusal::BINDING_MISMATCH),
        };
        let size = size.ok_or(unbounded)?;
        Ok((GuestRange { base, len: size }, stride, limit))
    }

    fn texture(&self, res: usize) -> Result<[u32; 8], &'static str> {
        match self.resources.get(res) {
            Some(Resolved::Image(t)) => Ok(t.raw),
            Some(Resolved::ImageTable(_)) => Err(refusal::IMAGE_TABLE),
            _ => Err(refusal::BINDING_MISMATCH),
        }
    }

    /// The T# a stage stores to: the resource must be one the stage's code writes.
    fn storage_texture(&self, res: usize) -> Result<[u32; 8], &'static str> {
        if !self.is_written(res) {
            return Err(refusal::BINDING_MISMATCH);
        }
        self.texture(res)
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

    /// What the stage's instructions do with image resource `res`.
    fn image_uses_of(&self, res: usize) -> ImageUses {
        self.image_uses.get(res).copied().unwrap_or_default()
    }

    fn is_written(&self, res: usize) -> bool {
        self.written.get(res).copied().unwrap_or(false)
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
            Item::Watchdog { binding } => program.watchdogs.contains(&(stage, binding)),
            Item::StorageImage { binding, res } => program.storage_images.contains(&(stage, res as u32, binding)),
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
    /// The lane's loop-watchdog buffer, written by the shaders.
    Watchdog,
    /// A T# a pixel stage stores to.
    StorageTexture([u32; 8]),
}

/// One open rendering instance and what its draws have declared and resolved.
struct Group {
    cb: vk::CommandBuffer,
    targets: Targets,
    colors: Vec<Option<Surface>>,
    depth: Option<Surface>,
    textures: Vec<([u32; 8], Surface)>,
    /// The T#s the pixel stage stores to, resolved for writing.
    storage: Vec<([u32; 8], Surface)>,
    samplers: Vec<(([u32; 4], crate::gpu::native_pass::rres_sampler::SampleUses), vk::Sampler)>,
    buffers: Vec<((u64, u64), BufRef)>,
    declared: Vec<UseKey>,
}

/// The draw consumer.
pub struct DrawLane {
    dev: Box<dyn DrawDevice>,
    stages: Box<dyn Stages>,
    group: Option<Group>,
    /// The state last recorded, and the command buffer it was recorded into.
    last: Option<(vk::CommandBuffer, EmitState)>,
    wd: WatchdogBook,
    /// The guest bases of the images the last prepared draw's stages store to (a refused draw names them to the
    /// image store: `ImageStore::refused_write`).
    stored: Vec<u64>,
}

/// The loop watchdog's slots of the frame: the buffer is zeroed once, at the first draw that needs one, and each
/// stage of a draw with a loop takes the next slot (the translation's record is `WATCHDOG_DWORDS` dwords at the
/// start of it). The dispatch lane has its own buffer.
#[derive(Default)]
struct WatchdogBook {
    buffer: Option<vk::Buffer>,
    filled: bool,
    /// The draw that holds each slot in use, by slot.
    slots: Vec<At>,
}

const WATCHDOG_RANGE: u64 = tr::WATCHDOG_DWORDS as u64 * 4;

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

impl DrawLane {
    pub fn new(dev: Box<dyn DrawDevice>, stages: Box<dyn Stages>) -> DrawLane {
        DrawLane { dev, stages, group: None, last: None, wd: WatchdogBook::default(), stored: Vec::new() }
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

    /// A refused draw recorded nothing: the surfaces it would have drawn into (every slot its registers could write,
    /// whatever its pixel stage exports, and the depth surface when it writes depth) are named to the image store, so a
    /// later read of one is `read_before_write` and the display is not counted as written by it.
    fn note_refused_writes(&self, regs: &Regs, cx: &mut Ctx<'_>) {
        let Ok((tgt, facts)) = targets::decode(regs, ColorSelect::of(regs, 0xFF)) else { return };
        let sel = ColorSelect::of(regs, 0xFF);
        for (i, color) in tgt.colors.iter().enumerate() {
            if let Some(t) = color.filter(|_| sel.mask(i) != 0) {
                cx.images.refused_write(t.base);
            }
        }
        if let Some(d) = tgt.depth.filter(|_| facts.z_write || facts.s_write || facts.clear_z || facts.clear_s) {
            cx.images.refused_write(d.base);
        }
    }

    fn run(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Result<(), Skip> {
        let _ = at;
        if c.opcode != op::DRAW_INDEX_AUTO {
            return Err(Skip { name: refusal::DRAW_OPCODE_UNSUPPORTED, detail: Some(c.opcode), area: None });
        }
        if c.predicated {
            return Err(Skip::of(refusal::DRAW_PREDICATED));
        }
        if c.num_instances != 1 {
            return Err(Skip { name: refusal::DRAW_INSTANCES, detail: Some(c.num_instances), area: None });
        }
        let vertices = c.payload.first().copied().ok_or(refusal::DRAW_OPCODE_UNSUPPORTED)?;
        if vertices == 0 {
            return Ok(());
        }
        let regs = c.regs;
        self.stored.clear();
        let pair = self.stages.prepare(regs)?;
        for io in [Some(&pair.vertex), pair.pixel.as_ref()].into_iter().flatten() {
            for b in &io.bindings {
                if let BindingKind::StorageImage(res) = b.kind {
                    if let Ok(t) = io.storage_texture(res) {
                        self.stored.push(Tsharp::decode(&t).base);
                    }
                }
            }
        }
        if inert(regs, &[&pair.vertex].into_iter().chain(pair.pixel.as_ref()).collect::<Vec<_>>()) {
            // It writes nothing the native frame holds (HTILE only): it draws no pixel, as an empty scissor does.
            return Ok(());
        }
        let key = GraphicsKey { vertex: pair.vertex.code_hash, pixel: pair.pixel.as_ref().map(|p| p.code_hash) };
        let program = cx.shaders.graphics(&key)?;
        let sel = ColorSelect::of(regs, pair.pixel.as_ref().map_or(0, |p| p.mrt_mask));
        let (tgt, facts) = targets::decode(regs, sel)?;
        let mut area_hint = tgt.first_base().zip(tgt.area()).map(|(surface, (w, h))| Area { surface, x: 0, y: 0, w, h });
        let result = self.draw_checked(at, c, cx, &pair, &program, &tgt, &facts, sel, vertices);
        if let Err(e) = result {
            // The scissor of the draw is the area it would have touched.
            if let (Some(a), Ok(s)) = (area_hint.as_mut(), state_of(regs, &tgt, &facts, sel)) {
                (a.x, a.y, a.w, a.h) = (s.scissor.offset.x.max(0) as u32, s.scissor.offset.y.max(0) as u32, s.scissor.extent.width, s.scissor.extent.height);
            }
            return Err(Skip { area: area_hint, ..Skip::of(e) });
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_checked(
        &mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, pair: &StagePair, program: &GraphicsProgram, tgt: &Targets, facts: &DsFacts,
        sel: ColorSelect, vertices: u32,
    ) -> Result<(), &'static str> {
        let regs = c.regs;
        let caps = self.dev.caps();
        let state = state_of(regs, tgt, facts, sel)?;
        if state.scissor.extent.width == 0 || state.scissor.extent.height == 0 {
            // Nothing of the draw is inside the scissor: it draws no pixel.
            return Ok(());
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
        // A pixel stage that stores to an image: where the shader runs against the depth and stencil tests decides what
        // it stores. The stored stage has the early tests exactly when the game's DEPTH_BEFORE_SHADER (DB_SHADER_CONTROL
        // bit 12) asked; the draw's own bit must be that. Without the early tests the order is proven only when the
        // tests cannot reject a fragment (DB_DEPTH_CONTROL bit 0 stencil, bit 1 depth test, bit 3 depth bounds, bits 4 to
        // 6 ZFUNC where 7 is always).
        if p_items.iter().any(|i| matches!(i, Item::StorageImage { .. })) {
            let early = targets::ctx(regs, 0x2880C) & (1 << 12) != 0;
            if early != program.ps_early_tests {
                return Err(refusal::PS_EARLY_TESTS_DIFFER);
            }
            if early && targets::ctx(regs, 0x2880C) & 7 != 0 {
                return Err(refusal::PS_EARLY_TESTS_DEPTH_EXPORT);
            }
            let dctl = targets::ctx(regs, 0x28800);
            let may_reject = dctl & 1 != 0 || dctl & (1 << 3) != 0 || (dctl & 2 != 0 && (dctl >> 4) & 7 != 7);
            if !early && may_reject {
                return Err(refusal::PS_STORE_TEST_ORDER);
            }
        }
        if v_items.iter().any(|i| matches!(i, Item::StorageImage { .. })) {
            return Err(refusal::STORAGE_IMAGE_VERTEX);
        }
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
                    Item::StorageImage { res, .. } => needs.push(UseKey::StorageTexture(io.storage_texture(res)?)),
                    Item::Sgpr { .. } | Item::Watchdog { .. } => {}
                }
            }
        }
        // A stage with a loop writes its watchdog slot: the buffer is zeroed once, before any rendering instance
        // that uses it (a fill cannot be recorded inside one).
        let slots_needed = v_items.iter().chain(&p_items).filter(|i| matches!(i, Item::Watchdog { .. })).count();
        if slots_needed > 0 {
            if self.wd.slots.len() + slots_needed > WATCHDOG_SLOTS as usize {
                return Err(cs_refusal::WATCHDOG_SLOTS_FULL);
            }
            let buffer = self.dev.watchdog()?;
            if !self.wd.filled {
                self.end_group();
                cx.io.rec.cp_fill(BufRef { buffer, offset: 0, len: WATCHDOG_SLOTS * WATCHDOG_SLOT_BYTES }, 0)?;
                self.wd.buffer = Some(buffer);
                self.wd.filled = true;
            }
            needs.push(UseKey::Watchdog);
        }
        // The rendering instance goes on only when the targets are the same and every use is already declared
        // (a barrier or an upload cannot be recorded inside it).
        let cb = cx.io.rec.cmd();
        let same = self.group.as_ref().is_some_and(|g| g.cb == cb && g.targets == *tgt && needs.iter().all(|n| g.declared.contains(n)));
        if !same {
            self.end_group();
            self.begin_group(cx, regs, tgt, facts, &needs, cb, pair, &v_items, &p_items)?;
        }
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
                    Item::StorageImage { binding, res } => {
                        let t = io.storage_texture(res)?;
                        let (_, s) = group.storage.iter().find(|(k, _)| *k == t).ok_or(refusal::BINDING_MISMATCH)?;
                        stage_writes.push(DescWrite::StorageImage { binding, view: s.view });
                    }
                    Item::Watchdog { binding } => {
                        let buffer = self.wd.buffer.ok_or(cs_refusal::WATCHDOG_UNAVAILABLE)?;
                        let offset = self.wd.slots.len() as u64 * WATCHDOG_SLOT_BYTES;
                        self.wd.slots.push(*at);
                        stage_writes.push(DescWrite::Buffer { binding, uniform: false, buffer, offset, range: WATCHDOG_RANGE });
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
        self.dev.draw(cb, vertices);
        // The draw is recorded: only now do its targets count as written (a draw refused above wrote nothing).
        for (i, color) in group.colors.iter().enumerate() {
            if let Some(s) = color.filter(|_| sel.mask(i) != 0) {
                cx.images.mark_written(s.base);
            }
        }
        if let Some(d) = group.depth.filter(|_| facts.z_write || facts.s_write || facts.clear_z || facts.clear_s) {
            cx.images.mark_written(d.base);
        }
        for item in &p_items {
            if let Item::StorageImage { res, .. } = *item {
                if let Some(io) = pair.pixel.as_ref() {
                    let t = io.storage_texture(res)?;
                    if let Some((_, s)) = group.storage.iter().find(|(k, _)| *k == t) {
                        cx.images.mark_written(s.base);
                    }
                }
            }
        }
        Ok(())
    }

    /// Opens a rendering instance: resolves the targets and every resource the draw needs, declares their uses to
    /// the recorder, then begins.
    #[allow(clippy::too_many_arguments)]
    fn begin_group(
        &mut self, cx: &mut Ctx<'_>, regs: &Regs, tgt: &Targets, facts: &DsFacts, needs: &[UseKey], cb: vk::CommandBuffer, pair: &StagePair,
        v_items: &[Item], p_items: &[Item],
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
        let mut g = Group { cb, targets: *tgt, colors, depth, textures: Vec::new(), storage: Vec::new(), samplers: Vec::new(), buffers: Vec::new(), declared: Vec::new() };
        // The images a stage stores to first: they are made for writing, and may be no target and no sampled texture.
        for (io, items) in [(Some(&pair.vertex), v_items), (pair.pixel.as_ref(), p_items)] {
            let Some(io) = io else { continue };
            for item in items {
                if let Item::StorageImage { res, .. } = *item {
                    let t = io.storage_texture(res)?;
                    if g.storage.iter().any(|(k, _)| *k == t) {
                        continue;
                    }
                    let s = cx.images.texture(&mut cx.io, &t, true)?;
                    if g.colors.iter().flatten().chain(g.depth.iter()).any(|a| a.image == s.image) {
                        return Err(refusal::STORAGE_IMAGE_ALIASED);
                    }
                    g.storage.push((t, s));
                }
            }
        }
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
                        // Every operation of both stages on this T# (a T# bound in two stages is made once).
                        let mut uses = ImageUses::default();
                        for (o, its) in [(Some(&pair.vertex), v_items), (pair.pixel.as_ref(), p_items)] {
                            let Some(o) = o else { continue };
                            for it in its {
                                if let Item::Image { res, .. } = *it {
                                    if o.texture(res).is_ok_and(|w| w == t) {
                                        uses = uses.merge(o.image_uses_of(res));
                                    }
                                }
                            }
                        }
                        let s = cx.images.texture_used(&mut cx.io, &t, false, uses)?;
                        if g.colors.iter().flatten().chain(g.depth.iter()).any(|a| a.image == s.image) {
                            return Err(refusal::TEXTURE_IS_TARGET);
                        }
                        if g.storage.iter().any(|(_, w)| w.image == s.image) {
                            return Err(refusal::STORAGE_IMAGE_ALIASED);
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
                    Item::Sgpr { .. } | Item::Watchdog { .. } | Item::StorageImage { .. } => {}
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
                UseKey::StorageTexture(t) => {
                    if let Some((_, s)) = g.storage.iter().find(|(k, _)| *k == t) {
                        cx.io.rec.image_use(s.image, s.aspect, Use::Write);
                    }
                }
                UseKey::Watchdog => {
                    if let Some(buffer) = self.wd.buffer {
                        cx.io.rec.buffer_use(BufRef { buffer, offset: 0, len: WATCHDOG_SLOTS * WATCHDOG_SLOT_BYTES }, Use::Write);
                    }
                }
            }
            g.declared.push(*n);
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
        match self.run(at, c, cx) {
            Ok(()) => Verdict::Done,
            Err(s) => {
                self.note_refused_writes(c.regs, cx);
                for base in std::mem::take(&mut self.stored) {
                    cx.images.refused_write(base);
                }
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

    /// Reads the frame's watchdog slots back once. A slot whose first dword is not 0 holds a stopped loop: the
    /// translation counts each stopped invocation there and stores its program address (`LOOP_LIMIT`'s record).
    /// The draw itself already returned `Done`: a tripped loop is done with a loud hole, so a draw counted done is not
    /// a proof that its output is right.
    fn frame_end(&mut self, cx: &mut Ctx<'_>) {
        self.end_group();
        let Some(buffer) = self.wd.buffer.filter(|_| !self.wd.slots.is_empty()) else { return };
        let mut bytes = vec![0u8; self.wd.slots.len() * WATCHDOG_SLOT_BYTES as usize];
        if cx.io.rec.read_back(BufRef { buffer, offset: 0, len: bytes.len() as u64 }, &mut bytes).is_err() {
            cx.io.holes.hole(Hole::new(LOOP_WATCHDOG_UNREAD, 0));
            return;
        }
        for (at, slot) in self.wd.slots.iter().zip(bytes.chunks_exact(WATCHDOG_SLOT_BYTES as usize)) {
            let word = |i: usize| u32::from_le_bytes([slot[4 * i], slot[4 * i + 1], slot[4 * i + 2], slot[4 * i + 3]]);
            if word(0) != 0 {
                cx.io.holes.hole(Hole { name: LOOP_WATCHDOG_STOPPED.to_string(), addr: word(1) as u64 | (word(2) as u64) << 32, at: Some(*at), area: None });
            }
        }
    }
}

#[cfg(test)]
mod tests;
