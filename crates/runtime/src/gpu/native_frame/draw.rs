//! M1 lane B: the draw consumer of the native replay (`issue::seam::DrawConsumer`).
//!
//! At each draw the walk hands over the register file. This lane
//! 1. prepares the draw's two stages from the registers (`stagedecode::NativeStages`: the stage's code hash, its
//!    descriptors decoded through the arena, its SGPR data) and looks the pair
//!    up in the shader store (`ShaderStore::graphics`; a miss is the hole `store_miss`);
//! 2. decodes the targets (`targets.rs`) and the pipeline state from the registers, through the code the native part
//!    uses (`emit::State::from_facts`, `RasterRegs::facts`, `DsRegs::facts`, `viewport_of`, `scissor_of`, the native
//!    tables of `native_pass::tables`);
//! 3. keeps one rendering instance open for consecutive draws with the same targets (a pass group) and ends it in
//!    [`DrawConsumer::close`];
//! 4. resolves vertex and constant buffers through the arena, textures and samplers through the image store, writes
//!    the descriptors and the SGPR data block, and records the draw;
//! 5. names a target's frame-start holes when the draw reads the target's old contents (`reads`: blending, a partial
//!    write mask, a depth or stencil test) and refuses that draw, unless this frame's recorded draws already
//!    overwrote the draw's scissor of that plane and view; a draw that only overwrites a target names nothing.
//!
//! Strict: a draw this lane cannot prove is skipped and named (`Verdict::Skip(name)` and a hole with the draw's
//! address and screen area), never drawn with a guessed value. Drawn forms: DRAW_INDEX_AUTO, DRAW_INDEX_OFFSET_2 and
//! DRAW_INDEX_2 (16 and 32-bit indices from the arena; one instance count, NUM_INSTANCES, for every direct draw), DRAW_INDEX_INDIRECT, DRAW_INDEX_INDIRECT_MULTI and DRAW_INDIRECT (straight
//! from the arena with `vkCmdDrawIndexedIndirect` and `vkCmdDrawIndirect`: the argument records are never read on the
//! CPU, except the base vertex and start instance words while no recorded command wrote them). The other forms
//! (DRAW_INDEX_MULTI_AUTO, DRAW_INDIRECT_MULTI) refuse by name.
//!
//! An indirect draw reads memory the walk's skipped commands may have written (the culls and copies write the argument
//! records and the culled index buffers): the walk's [`Unrun`](super::issue::seam::Unrun) book says whether any
//! skipped command may have; if so the draw refuses by name (`indirect_args_unrun_writer`, `index_unrun_writer`).
//!
//! The Vulkan calls sit behind [`DrawDevice`], the stage preparation behind [`Stages`]: tests drive the lane with
//! fakes of both and of the seam's traits. [`VkDraw`] and `stagedecode::NativeStages` are the real ones.
//!
//! What this lane needs from the others (checked at the draw, refused by name when it does not hold):
//! * Lane A: `Recorder::image_use` leaves a surface in `GENERAL` for every use (attachments and sampled images are
//!   bound in GENERAL, as the old core does); `Recorder::buffer_use` is declared before the rendering begins (this
//!   lane does); the arena buffers have STORAGE_BUFFER usage. The replay brings Vulkan up with
//!   `direct::device::enable_tool()` called first (the shader-object device), and the frame's blocks are mapped in
//!   the process while a draw is prepared (the shader objects' headers are found there, as `census.rs` does).
//! * Lane F: the pair's stages are translations of the stages this draw prepares (the descriptor binding numbers of
//!   the stored objects are the translation's); `GraphicsProgram::set_layout` is a push-descriptor layout and its
//!   `pipeline_layout` has the 8-byte SGPR push range when a stage uses it; every resource the translation binds is
//!   named in `GraphicsProgram::bindings` (checked: `store_bindings_differ`).
//! * Lane D: `texture`, `color_target` and `depth_target` return views of the kind the translation declares.

#![allow(dead_code)]

use super::compute::{At, BindKind, GuestRange, Verdict, refusal as cs_refusal};
#[cfg(feature = "loop-watchdog")]
use super::compute::{LOOP_WATCHDOG_STOPPED, LOOP_WATCHDOG_UNREAD, WATCHDOG_SLOT_BYTES, WATCHDOG_SLOTS};
use super::issue::taint;
use super::issue::seam::{Area, BufRef, Ctx, DrawConsumer, GfxStage, GraphicsKey, GraphicsProgram, Hole, ImageUses, Surface, Use, hole};
use super::reader::CommandCtx;
use super::regs::{Regs, Space};
use super::targets::{self, ColorSelect, PassViews, Targets};
use std::collections::BTreeSet;
use crate::gpu::native_pass::direct::device::Capabilities;
use crate::gpu::native_pass::direct::part::{
    DsFacts, EmitState, RasterEmission, RasterFacts, Seven, scissor_of,
};
use crate::gpu::native_pass::direct::shaders::GraphicsShaders;
use crate::gpu::native_pass::tables;
use crate::gpu::desc::Tsharp;
use crate::gpu::desc::Resolved;
use crate::gpu::shaders::Translated;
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
    /// Not a refusal: `--run-all` asked the walk to read a range device work wrote back into the CPU view, and the draw is called
    /// again for the same command afterwards (no hole, no book).
    pub const READ_BACK_ASKED: &str = "read_back_asked";
    /// A stage address whose code hashed to another value in an earlier frame of the session: the registration the
    /// store's pair was built with is no longer proven for it.
    pub const STAGE_CODE_CHANGED: &str = "stage_code_changed";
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
    pub const COMPARE_SAMPLER_NOT_DEPTH: &str = "compare_sampler_not_depth";
    pub const COMPARE_SAMPLER_FORMAT: &str = "compare_sampler_depth_format_unsupported";
    pub const COMPARE_SAMPLER_SWIZZLE: &str = "compare_sampler_swizzle_unsupported";
    pub const ADDRESS_MODE: &str = "address_mode_unsupported";
    pub const BATCHED: &str = "batched_stage_unsupported";
    /// A V# whose OOB_SELECT says no range check (`Vsharp::byte_size`): nothing proves how far the shader reaches.
    pub const BUFFER_UNBOUNDED: &str = "buffer_unbounded:v_sharp_no_range_check";
    /// A global (pointer) resource whose extent the program's own code does not give (`Resolved::Global`'s size).
    pub const BUFFER_UNBOUNDED_GLOBAL: &str = "buffer_unbounded:global_extent_unknown";
    pub const BUFFER_EMPTY: &str = "buffer_empty";
    pub const BINDING_MISMATCH: &str = "binding_resource_mismatch";
    pub const IMAGE_TABLE: &str = "image_table_unsupported";
    /// An entry of an image table that is no usable T# (a null base, a format or type no image has, or another dimension
    /// than the table's first): the whole array is bound, so none may be unusable.
    pub const IMAGE_TABLE_ENTRY: &str = "image_table_entry_unusable";
    pub const TEXTURE_IS_TARGET: &str = "texture_is_target";
    /// The draw samples the image of its own depth target and writes depth or stencil: no source gives that read a
    /// fixed value, so it stays refused (the read-only depth form needs a draw that writes neither).
    pub const TEXTURE_IS_TARGET_DEPTH_WRITTEN: &str = "texture_is_target:depth_written";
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
    /// The device lacks `VK_KHR_dynamic_rendering_local_read` (the attachment location remap of an untyped colour output).
    pub const ATTACHMENT_LOCATIONS_UNAVAILABLE: &str = "attachment_locations_unavailable";
    /// The untyped colour outputs and the typed ones take more Locations than the device has fragment output attachments.
    pub const MRT_UNTYPED_OVER_LOCATIONS: &str = "mrt_untyped_over_locations";
    /// An untyped colour output whose class the program's own code fixes (float, signed, unsigned, or signed and unsigned) bound to
    /// a target of another class (the same name as the store's class check, `store_client::mrt::Refusal::ClassMismatch`).
    pub const MRT_CLASS_MISMATCH: &str = "mrt_class_mismatch";
    /// A depth comparison sampler on an image whose format has no depth-comparison feature (a colour format).
    pub const COMPARE_ON_COLOR_FORMAT: &str = "compare_on_color_format";
    pub const MULTI_STRIDE: &str = "multi_stride";
    /// The device was not brought up with `drawIndirectFirstInstance`: records with a start instance are invalid.
    pub const INDIRECT_FIRST_INSTANCE_UNAVAILABLE: &str = "indirect_first_instance_unavailable";
    /// An indirect argument range is not 4-byte aligned on the device.
    pub const INDIRECT_ARGS_MISALIGNED: &str = "indirect_args_misaligned";
    /// The vertex stage's header names no readable start-instance slot decision.
    pub const INSTANCE_SLOT_UNREAD: &str = "instance_slot_unread";
    /// A skipped command may have written the argument records.
    pub const INDIRECT_ARGS_UNRUN_WRITER: &str = "indirect_args_unrun_writer";
    /// A skipped command may have written the index buffer an indirect draw reads.
    pub const INDEX_UNRUN_WRITER: &str = "index_unrun_writer";
    /// A skipped command may have written memory the draw reads (a vertex or constant buffer it binds, the index
    /// buffer of a direct indexed draw), or one may have written anywhere (an unknown writer precedes the draw).
    pub const UNRUN_WRITER_READ: &str = "unrun_writer_read";
    /// `--run-all`: a readable argument record of a draw whose arguments a command that did not run wrote names indices
    /// past the index buffer the draw binds (Vulkan's index range rule for an indexed draw).
    pub const INDIRECT_ARGS_PAST_INDEX_BUFFER: &str = "indirect_args_past_index_buffer";
    /// `--run-all`: an argument record a command that did not run (or ran tainted) may have written that a recorded command
    /// also wrote, so the CPU cannot read it: it cannot be checked against Vulkan's rules, so the draw is refused.
    pub const INDIRECT_ARGS_TAINTED_UNREAD: &str = "indirect_args_tainted_unread";
    /// A readable argument record has a nonzero base vertex (indexed) or start vertex.
    pub const INDIRECT_BASE_VERTEX: &str = "indirect_base_vertex";
    /// A readable argument record has a start instance and the vertex stage has no slot for it.
    pub const INDIRECT_START_INSTANCE: &str = "indirect_start_instance";
    /// An indirect packet's start-instance location is neither 0 nor the user-data register of the slot the vertex
    /// stage's header names (or the header names no slot): not the request the game made, so not issued.
    pub const INDIRECT_START_INSTANCE_LOC_MISMATCH: &str = "indirect_start_instance_loc_mismatch";
    /// Drawn, but the base vertex words are GPU-written: not proven zero (a hole named with the draw).
    pub const INDIRECT_BASE_VERTEX_UNREAD: &str = "indirect_base_vertex_unread";
    /// Drawn, but the start instance words are GPU-written: not proven zero (a hole named with the draw).
    pub const INDIRECT_START_INSTANCE_UNREAD: &str = "indirect_start_instance_unread";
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
    /// The draw reads the old contents of a target (blend, a partial write mask, a depth or stencil test) whose
    /// frame-start contents the save does not prove; the start holes themselves are named with it.
    pub const TARGET_READ: &str = crate::gpu::native_frame::issue::seam::hole::READ_BEFORE_WRITE;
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
    /// The stage's code hash (`compute::content_hash` of its words): its half of the store key.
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
    /// Per plan resource: the image operations the stage applies to it (`images::image_uses`).
    pub image_uses: Vec<ImageUses>,
    /// Distinct depth-comparison sampling pairs: (image res, sampler res).
    pub compare_pairs: Vec<(usize, usize)>,
    /// A write of the stage's code that no descriptor bounds (`rdna::analysis::unbounded_store`), by name.
    pub unbounded_store: Option<&'static str>,
    /// The image resources whose class the shader of a class-agnostic form reads from their info block's dword
    /// `tr::IMAGE_CLASS_INFO` (`rdna::translate::class_agnostic_images`), ascending. Written for every draw that binds the
    /// image, whatever form the program is in (a form with a concrete class never reads it).
    pub class_agnostic: std::sync::Arc<[usize]>,
    /// A vertex stage translated with `Spec::clip_planes`: the dword of `sgpr_data` that holds the clip control
    /// (`rdna::translate::clip_info_offset`), which the draw writes from PA_CL_CLIP_CNTL (`drawstate::clip_plane_bits`).
    pub clip_info: Option<usize>,
    /// A pixel stage: the dword of `sgpr_data` that holds the presence word (`rdna::translate::presence_info_offset`), which the
    /// draw writes from `StagePair::presence`.
    pub presence_at: Option<usize>,
    /// A pixel stage with colour slots that write more than one output class (`rdna::translate::mrt_multi`, exported): the slots
    /// (bit each), the output classes each writes (a bit per class: 0 float, 1 sint, 2 uint; `mrt_slot_classes`), the first
    /// output Location of every slot (`rdna::translate::mrt_locations`) and how many Locations the stage's colour outputs take.
    /// The draw maps each such slot's attachment to the Location of its target's class, or refuses it (`mrt_class_mismatch`).
    pub mrt_split: u8,
    pub mrt_classes: [u8; 8],
    pub mrt_at: [u32; 8],
    pub mrt_count: u32,
}

impl StageIo {
    /// A prepared stage as the lane takes it: the program, its translation, the descriptors it read and the SGPR data.
    pub fn build(insts: &[rdna::Inst], tr: &Translated, code_hash: u64, resources: Vec<Resolved>, reads: Vec<(u64, u64)>, sgpr_data: Vec<u32>) -> StageIo {
        let d = tr.derived();
        // The native range covers every access the shader analysis can prove.
        let resources = resources.into_iter().enumerate().map(|(i, r)| match (r, tr.plan.resources.get(i)) {
            (Resolved::Global(base, _), Some(res)) if res.kind == rdna::analysis::ResKind::Global => Resolved::Global(base, res.proven_extent.map(u64::from)),
            (r, _) => r,
        }).collect();
        let mut compare_pairs = Vec::new();
        let mut sample_uses: Vec<_> = tr.plan.inst_res.iter().filter_map(|(pc, &(img, smp))| {
            let smp = smp?;
            let ins = insts.binary_search_by_key(pc, |i| i.pc).ok().map(|k| &insts[k]);
            let name = ins.and_then(|i| i.name());
            if name.is_some_and(super::images::is_compare_sample) {
                compare_pairs.push((img, smp));
            }
            Some((img, smp, name.is_some_and(is_plain_sample), ins.map_or(u32::MAX, |i| i.mimg_dim())))
        }).collect();
        sample_uses.sort_unstable();
        compare_pairs.sort_unstable();
        compare_pairs.dedup();
        StageIo {
            code_hash,
            bindings: tr.out.bindings.clone(),
            resources,
            written: tr.plan.resources.iter().map(|r| r.written).collect(),
            read: tr.plan.resources.iter().map(|r| r.read).collect(),
            reads,
            sgpr_data,
            res_info: d.res_info as usize,
            sgpr_pc: tr.out.sgpr_pc,
            hw_bounds: tr.spec.hw_bounds,
            unchecked_res: tr.out.unchecked_res,
            mrt_mask: tr.out.mrt_mask,
            address_mode: d.zero_page || d.has_marks || d.gpu_res != 0 || d.gpu_loads != 0,
            batched: tr.out.batched,
            sample_uses,
            image_uses: super::images::image_uses(insts, &tr.plan),
            compare_pairs,
            unbounded_store: rdna::analysis::unbounded_store(insts),
            class_agnostic: tr.class_agnostic(insts),
            clip_info: tr.spec.clip_planes.then(|| tr::clip_info_offset(&tr.plan) as usize),
            presence_at: (tr.spec.stage == tr::Stage::Fragment).then(|| tr::presence_info_offset(&tr.plan) as usize),
            mrt_split: (0..8u8).filter(|&n| tr::mrt_multi(&tr.spec.mrt[n as usize]) && tr.out.mrt_mask >> n & 1 != 0).fold(0, |m, n| m | 1 << n),
            mrt_classes: std::array::from_fn(|n| tr::mrt_slot_classes(&tr.spec.mrt[n]).iter().fold(0, |m, &c| m | 1 << c)),
            mrt_at: tr::mrt_locations(&tr.spec.mrt, tr.out.mrt_mask),
            mrt_count: tr::mrt_location_count(&tr.spec.mrt, tr.out.mrt_mask),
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
    /// The address of the vertex stage's shader object header (`census::locate_header`), None when the stage has none
    /// next to its code or the source of the stages has no guest memory behind it.
    pub header: Option<u64>,
    /// The shared store's key of the pair in the plain form (`store::shared::SharedKey`), or the name the pair is
    /// refused by without one (None: the replay does not use the shared store).
    pub key: Option<Result<u64, &'static str>>,
    /// The same key of the base-instance form of the vertex stage, with the slot `instance` names: what an indirect
    /// draw is looked up by. None when the replay does not use the shared store or `instance` names no slot.
    pub key_indirect: Option<Result<u64, &'static str>>,
    /// The same keys with each typed buffer read at run time (`FORMAT_RT`), the form the whole-game set holds
    /// (`key_rt` for the plain form, `key_rt_indirect` for the base-instance one). None: the replay does not use the
    /// whole-game set, or no stage of the pair has a typed buffer. Err: the name of the buffer the form has none for.
    pub key_rt: Option<Result<u64, &'static str>>,
    pub key_rt_indirect: Option<Result<u64, &'static str>>,
    /// The pixel stage's presence word (`rdna::translate::semantic::presence`): bit `i` is set when the vertex stage writes the
    /// semantic of pixel input `i`. The draw writes it at the pixel stage's `StageIo::presence_at`.
    pub presence: u32,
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

/// The form of the vertex stage the store is asked for. A direct draw: the plain form (None). An indirect draw: the
/// base-instance form with the slot the vertex shader object's header names (`census::header_instance_slot`), the plain
/// form when it names none. The header is read twice (the draw's own decode, `pair.instance`, and the census's); a pair
/// whose two reads differ is refused, never looked up. A pair with no header address (stages from no guest memory) has
/// only the first read.
/// Whether a T# TYPE (RDNA2 ISA Table 45: 9 2D, 11 cube or cube array, 13 2D array) can be the image of a depth comparison.
/// Vulkan: "OpImage*Dref* instructions must not consume an image whose Dim is 3D" (VUID-StandaloneSpirv-OpImage-04777);
/// SPIR-V `OpImageSampleDref*Lod`: "The MS operand of the underlying OpTypeImage must be 0" (a multisampled image, T# TYPE
/// 14 and 15, is not one) and the Dim is anything but Buffer. 1D and 1D array T#s (8, 12) are not built as images.
pub(crate) fn compare_view_type(ty: u32) -> bool {
    matches!(ty, 9 | 11 | 13)
}

/// The first instance a direct draw passes: the one form of the vertex stage (`stagedecode`): the stage reads its start
/// instance from `gl_BaseInstance` (`Spec::base_instance_sgpr`), and the console's direct draw has it in the user word the
/// stage's header names (the SGPR the stage would read), so that word is the first instance: the stage's SGPR then holds that
/// word and its instance index (`InstanceIndex - BaseInstance`) counts from 0, as the plain form's did. Indirect draws take it
/// from their records. Per draw: one read of a word of the stage's data.
fn first_instance_of(issue: &Issue, pair: &StagePair) -> u32 {
    match (issue, pair.instance) {
        (Issue::Auto(_) | Issue::Indexed { .. }, Instance::Slot(slot)) => pair.vertex.sgpr_data.get(usize::from(slot)).copied().unwrap_or(0),
        _ => 0,
    }
}

/// The attachment-to-Location map of a pixel stage with multi-class colour slots (`StageIo::mrt_split`): attachment `i` is read at
/// the stage's Location for slot `i` (its target's class picks the slot's output of that class among its float, sint and uint
/// ones), or not at all (`u32::MAX`) for a slot with no target or one the program does not export. A target whose class the slot
/// writes no output of is `mrt_class_mismatch`: Vulkan (interfaces.adoc, Fragment Output Interface) makes the values of an output
/// whose type does not match its attachment's format poison, so it is never drawn. A fragment output Location with no attachment
/// mapped to it is discarded. Per draw (when the stage or the targets change): one pass over at most 8 slots.
fn attachment_locations(p: &StageIo, tgt: &Targets) -> Result<Vec<u32>, &'static str> {
    (0..tgt.color_count())
        .map(|slot| {
            let Some(target) = tgt.colors[slot] else { return Ok(u32::MAX) };
            if p.mrt_mask >> slot & 1 == 0 {
                return Ok(u32::MAX);
            }
            if p.mrt_split >> slot & 1 == 0 {
                return Ok(p.mrt_at[slot]);
            }
            let class = crate::gpu::native_pass::direct::store_client::split_class(target.format).map_err(|r| r.name())?;
            let classes = u32::from(p.mrt_classes[slot]);
            if classes >> class & 1 == 0 {
                return Err(refusal::MRT_CLASS_MISMATCH);
            }
            Ok(p.mrt_at[slot] + (classes & ((1 << class) - 1)).count_ones())
        })
        .collect()
}

fn instance_slot_of(issue: &Issue, pair: &StagePair) -> Result<Option<u8>, &'static str> {
    instance_slot_for(matches!(issue, Issue::Indirect { .. }), pair)
}

/// [`instance_slot_of`] for a draw known to be indirect or not.
fn instance_slot_for(indirect: bool, pair: &StagePair) -> Result<Option<u8>, &'static str> {
    if !indirect {
        // The one form of the vertex stage (`stagedecode`) takes the start instance from its slot in every draw: a
        // direct draw passes the slot's user word as its first instance (`first_instance_of`).
        return Ok(match pair.instance {
            Instance::Slot(slot) => Some(slot),
            _ => None,
        });
    }
    let decoded = match pair.instance {
        Instance::Unread => return Err(refusal::INSTANCE_SLOT_UNREAD),
        Instance::NoSlot => None,
        Instance::Slot(slot) => Some(slot),
    };
    if let Some(h) = pair.header {
        if super::census::header_instance_slot(h) != Ok(decoded) {
            return Err(refusal::INSTANCE_SLOT_UNREAD);
        }
    }
    Ok(decoded)
}

/// What a stage's preparation reads: guest words through the walk's arena, and the image store (whether a sampled image
/// is a depth view).
pub struct StageMem<'a> {
    pub arena: &'a dyn super::issue::seam::Arena,
    pub images: &'a dyn super::issue::seam::ImageStore,
    /// The frame's number of the submission the draw is in (`Arena::submission`): the page versions it sees. None: no numbering.
    pub sub: Option<u32>,
}

/// One resource a stage's code stores to, as its plan names it: the descriptor words are still to be read (by the
/// user data and the program's address).
#[derive(Clone, Debug)]
pub struct CodeStore {
    pub kind: rdna::analysis::ResKind,
    pub proven_extent: Option<u32>,
    pub dwords: Vec<rdna::analysis::Prov>,
    pub user: [u32; 32],
    pub code_base: u64,
}

/// Where a draw's stages come from.
pub trait Stages {
    /// The draw's two stages from its registers; `mem` is what the lane reads guest words and the frame's surfaces from.
    fn prepare(&mut self, regs: &Regs, mem: &StageMem<'_>) -> Result<StagePair, &'static str>;
    /// The detail of the last refusal of `prepare`, when the lane keeps one.
    fn last_refusal(&self) -> Option<&'static str> {
        None
    }
    /// What the draw's stages write, from their code alone (no resolved descriptors, no translation): the program of
    /// each stage is read, and a write no descriptor bounds names its cause. A stage whose code stores nothing is
    /// absent from the answer. Used for a draw whose stages did not prepare (`note_skipped_writes`).
    fn code_only(&mut self, _regs: &Regs, _mem: &StageMem<'_>) -> Result<Vec<CodeStore>, &'static str> {
        Err("draw_stages_unprepared")
    }
    /// The next frame of a session starts.
    fn begin_frame(&mut self) {}
    /// `--run-all` (a replay only): a word the save does not prove is read as the arena holds it, and the lane names the
    /// taint from the ranges the stage's `reads` lists. Off by default.
    fn set_run_all(&mut self, _on: bool) {}
    /// The guest address of the word the last refusal is about when it is `desc_block_gpu_written` (a range device work
    /// wrote): `--run-all` asks the walk to read it back. None otherwise.
    fn last_gpu_written(&self) -> Option<u64> {
        None
    }
    /// `--run-all` (stand-in `desc_words_saved_bytes`): the asks to read device results back are used up; the next `prepare` reads
    /// a stage's words in a range device work wrote as the CPU view holds them. The lane sets it for one retry.
    fn set_saved_bytes(&mut self, _on: bool) {}
    /// `--run-all`: the stand-ins the stages of the last `prepare` took (device-written words read as the CPU view holds them,
    /// words in an arena gap read as zero, an unbounded pointer bound as far as the arena holds bytes).
    fn stand_ins(&self) -> Vec<super::issue::taint::StandIn> {
        Vec::new()
    }
}

/// Whether a stage address's code hash `now` contradicts the one it had in an earlier frame (`seen`: hash and frame).
pub fn code_changed(seen: Option<(u64, u64)>, now: u64, frame: u64) -> bool {
    matches!(seen, Some((hash, first)) if first < frame && hash != now)
}

// ---------------------------------------------------------------------------------------------
// The device
// ---------------------------------------------------------------------------------------------

/// One descriptor write of the draw's descriptor set (pushed, or written into an ordinary set).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DescWrite {
    Buffer { binding: u32, uniform: bool, buffer: vk::Buffer, offset: u64, range: u64 },
    Image { binding: u32, view: vk::ImageView },
    StorageImage { binding: u32, view: vk::ImageView },
    Sampler { binding: u32, sampler: vk::Sampler },
    /// A sampled view of the draw's own depth target, written with layout DEPTH_STENCIL_READ_ONLY_OPTIMAL (the layout
    /// the draw's `Use::Depth { write: false }` leaves the image in).
    DepthRead { binding: u32, view: vk::ImageView },
    /// An image table: the array's `IMAGE_TABLE_LEN` sampled views in order (null past the table's own entries), each with
    /// whether its image is read as a depth plane (DEPTH_STENCIL_READ_ONLY_OPTIMAL, else GENERAL).
    ImageTable { binding: u32, views: Vec<(vk::ImageView, bool)> },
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
    /// The same writes for a program whose set layout is not a push layout (more descriptors than `maxPushDescriptors`
    /// guarantees, an image table's 64 images): written into a set allocated for the draw and bound. Refused by name when no
    /// set can be had.
    fn bind_set(&mut self, _cb: vk::CommandBuffer, _layout: vk::PipelineLayout, _set_layout: vk::DescriptorSetLayout, _writes: &[DescWrite]) -> Result<(), &'static str> {
        Err(cs_refusal::DESCRIPTOR_SET_UNAVAILABLE)
    }
    /// The 8-byte SGPR push range: the dword offsets of the vertex and the pixel stage's data.
    fn push_sgpr_bases(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, bases: [u32; 2]);
    fn draw(&mut self, cb: vk::CommandBuffer, vertices: u32, instances: u32);
    /// `draw` with a first instance (`gl_BaseInstance`): a direct draw of a vertex stage that takes the start instance from a user
    /// word (`Spec::base_instance_sgpr`) passes that word. A device that cannot record it draws from instance 0.
    fn draw_first(&mut self, cb: vk::CommandBuffer, vertices: u32, instances: u32, _first_instance: u32) {
        self.draw(cb, vertices, instances);
    }
    /// Binds the index buffer: `offset` bytes into `buffer`, indices of type `ty`.
    fn bind_index(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, ty: vk::IndexType);
    /// `count` indices from the bound index buffer's start, one instance (no first index, vertex offset or instance).
    fn draw_indexed(&mut self, cb: vk::CommandBuffer, count: u32, instances: u32);
    /// `draw_indexed` with a first instance (`draw_first`).
    fn draw_indexed_first(&mut self, cb: vk::CommandBuffer, count: u32, instances: u32, _first_instance: u32) {
        self.draw_indexed(cb, count, instances);
    }
    /// Maps the pass's colour attachments to fragment output Locations (`vkCmdSetRenderingAttachmentLocations`): attachment `i`
    /// reads Location `locations[i]`, `u32::MAX` none (its writes are disabled). Recorded inside the rendering instance.
    fn set_attachment_locations(&mut self, _cb: vk::CommandBuffer, _locations: &[u32]) {}
    /// Whether the device can map `count` Locations (`mrt_untyped_over_locations` when its fragment outputs are fewer,
    /// `attachment_locations_unavailable` without the extension).
    fn locations_ok(&self, _count: u32) -> Result<(), &'static str> {
        Ok(())
    }
    /// `count` records of 20 bytes `stride` apart from `buffer` at `offset`.
    fn draw_indexed_indirect(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count: u32, stride: u32);
    /// `count` records of 16 bytes `stride` apart from `buffer` at `offset`.
    fn draw_indirect(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count: u32, stride: u32);
    /// The next frame of a session starts (the last was submitted and waited for): data given out by `upload` may be reused.
    fn begin_frame(&mut self) {}
    /// The loop watchdog's buffer, `WATCHDOG_SLOTS` slots of `WATCHDOG_SLOT_BYTES` (made at the first call).
    #[cfg(feature = "loop-watchdog")]
    fn watchdog(&mut self) -> Result<vk::Buffer, &'static str> {
        Err(cs_refusal::WATCHDOG_UNAVAILABLE)
    }
}

/// Bytes of the SGPR data ring: a draw's stages take a few KiB each.
const RING_BYTES: u64 = 16 << 20;
/// SPI_SHADER_USER_DATA_GS_0 as a draw packet's location field names it: its dword offset from the SH register base
/// (the offset a SET_SH_REG of it carries). The GS stage has 32 user words from there; an NGG draw's vertex stage is it.
const GS_USER_DATA: u32 = 0x8C;

/// The Vulkan writes of `writes` (their buffer and image infos kept alive for `f`), for a push or for a set.
fn with_descriptor_writes<R>(writes: &[DescWrite], f: impl FnOnce(&[vk::WriteDescriptorSet]) -> R) -> R {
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
            DescWrite::DepthRead { view, .. } => [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL }],
            DescWrite::Sampler { sampler, .. } => [vk::DescriptorImageInfo { sampler, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }],
            _ => [vk::DescriptorImageInfo::default()],
        })
        .collect();
    // An image table's entries: one info each, in the array's order (an empty list, no allocation, for every other write).
    let tables: Vec<Vec<vk::DescriptorImageInfo>> = writes
        .iter()
        .map(|w| match w {
            DescWrite::ImageTable { views, .. } => views
                .iter()
                .map(|&(view, depth)| vk::DescriptorImageInfo {
                    sampler: vk::Sampler::null(),
                    image_view: view,
                    image_layout: if depth { vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL } else { vk::ImageLayout::GENERAL },
                })
                .collect(),
            _ => Vec::new(),
        })
        .collect();
    let sets: Vec<vk::WriteDescriptorSet> = writes
        .iter()
        .enumerate()
        .map(|(i, w)| match w {
            DescWrite::Buffer { binding, uniform, .. } => vk::WriteDescriptorSet::default()
                .dst_binding(*binding)
                .descriptor_type(if *uniform { vk::DescriptorType::UNIFORM_BUFFER } else { vk::DescriptorType::STORAGE_BUFFER })
                .buffer_info(&buffers[i]),
            DescWrite::Image { binding, .. } | DescWrite::DepthRead { binding, .. } => vk::WriteDescriptorSet::default().dst_binding(*binding).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&images[i]),
            DescWrite::StorageImage { binding, .. } => vk::WriteDescriptorSet::default().dst_binding(*binding).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&images[i]),
            DescWrite::Sampler { binding, .. } => vk::WriteDescriptorSet::default().dst_binding(*binding).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&images[i]),
            DescWrite::ImageTable { binding, .. } => vk::WriteDescriptorSet::default().dst_binding(*binding).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&tables[i]),
        })
        .collect();
    f(&sets)
}

/// The real device: the process's Vulkan context and its shader-object device (`ctx().direct`).
pub struct VkDraw {
    ring: vk::Buffer,
    mapped: *mut u8,
    used: u64,
    /// The frame's ordinary (non-push) descriptor sets (`setpool`).
    sets: super::setpool::SetPool,
    /// The loop watchdog's buffer (`WATCHDOG_SLOTS` slots), made at the first draw that has a loop.
    #[cfg(feature = "loop-watchdog")]
    watchdog: Option<vk::Buffer>,
}

impl VkDraw {
    pub fn new() -> Result<VkDraw, String> {
        let c = crate::gpu::vk::ctx();
        if c.direct.is_none() {
            return Err("the shader-object device is not up (direct::device::enable_tool before vk::init)".into());
        }
        let (ring, _mem, mapped) = c.host_buffer(RING_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::UNIFORM_BUFFER)?;
        Ok(VkDraw { ring, mapped, used: 0, sets: Default::default(), #[cfg(feature = "loop-watchdog")] watchdog: None })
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

    fn begin_frame(&mut self) {
        self.used = 0;
        // The earlier frame is complete: every ordinary set it used is free again, all at once.
        self.sets.reset();
    }

    fn begin_rendering(&mut self, cb: vk::CommandBuffer, views: &PassViews) {
        let colors: Vec<vk::RenderingAttachmentInfo> = views.colors.iter().map(|v| targets::attachment(*v)).collect();
        let depth = views.depth.map(|(v, d, s)| {
            let mut info = targets::attachment(Some(v));
            if views.depth_read_only {
                info = info.image_layout(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
            }
            (info, d, s)
        });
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
        with_descriptor_writes(writes, |sets| unsafe { crate::gpu::vk::ctx().push_descriptors(cb, vk::PipelineBindPoint::GRAPHICS, layout, 0, sets) });
    }

    fn bind_set(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, set_layout: vk::DescriptorSetLayout, writes: &[DescWrite]) -> Result<(), &'static str> {
        let set = self.sets.set_for(set_layout)?;
        let c = crate::gpu::vk::ctx();
        with_descriptor_writes(writes, |sets| unsafe {
            let sets: Vec<vk::WriteDescriptorSet> = sets.iter().map(|w| w.dst_set(set)).collect();
            c.device.update_descriptor_sets(&sets, &[]);
            c.device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[set], &[]);
        });
        Ok(())
    }

    fn push_sgpr_bases(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, bases: [u32; 2]) {
        let mut bytes = [0u8; 8];
        bytes[..4].copy_from_slice(&bases[0].to_le_bytes());
        bytes[4..].copy_from_slice(&bases[1].to_le_bytes());
        unsafe { crate::gpu::vk::ctx().device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT, 0, &bytes) };
    }

    fn draw(&mut self, cb: vk::CommandBuffer, vertices: u32, instances: u32) {
        unsafe { crate::gpu::vk::ctx().device.cmd_draw(cb, vertices, instances, 0, 0) };
    }

    fn draw_first(&mut self, cb: vk::CommandBuffer, vertices: u32, instances: u32, first_instance: u32) {
        unsafe { crate::gpu::vk::ctx().device.cmd_draw(cb, vertices, instances, 0, first_instance) };
    }

    fn set_attachment_locations(&mut self, cb: vk::CommandBuffer, locations: &[u32]) {
        if let Some(lr) = crate::gpu::vk::local_read() {
            let info = vk::RenderingAttachmentLocationInfoKHR::default().color_attachment_locations(locations);
            unsafe { lr.cmd_set_rendering_attachment_locations(cb, &info) };
        }
    }

    fn locations_ok(&self, count: u32) -> Result<(), &'static str> {
        if crate::gpu::vk::local_read().is_none() {
            return Err(refusal::ATTACHMENT_LOCATIONS_UNAVAILABLE);
        }
        if count > crate::gpu::vk::ctx().limits.max_fragment_output_attachments {
            return Err(refusal::MRT_UNTYPED_OVER_LOCATIONS);
        }
        Ok(())
    }

    fn bind_index(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, ty: vk::IndexType) {
        unsafe { crate::gpu::vk::ctx().device.cmd_bind_index_buffer(cb, buffer, offset, ty) };
    }

    fn draw_indexed(&mut self, cb: vk::CommandBuffer, count: u32, instances: u32) {
        unsafe { crate::gpu::vk::ctx().device.cmd_draw_indexed(cb, count, instances, 0, 0, 0) };
    }

    fn draw_indexed_first(&mut self, cb: vk::CommandBuffer, count: u32, instances: u32, first_instance: u32) {
        unsafe { crate::gpu::vk::ctx().device.cmd_draw_indexed(cb, count, instances, 0, 0, first_instance) };
    }

    fn draw_indexed_indirect(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count: u32, stride: u32) {
        unsafe { crate::gpu::vk::ctx().device.cmd_draw_indexed_indirect(cb, buffer, offset, count, stride) };
    }

    fn draw_indirect(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count: u32, stride: u32) {
        unsafe { crate::gpu::vk::ctx().device.cmd_draw_indirect(cb, buffer, offset, count, stride) };
    }
    #[cfg(feature = "loop-watchdog")]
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

/// The pipeline state of a draw: the native part's `State` over the registers, each field decided by the rule of
/// `drawstate` for every value its register can take (its sources are cited there), the blend of each written slot, and the
/// seven fields a register file proves. A value Vulkan cannot express, or that no cited source defines, is a named refusal.
/// Pure: a few dozen bit operations a draw, no allocation (the one string of a format name is made only for a logic op).
pub(in crate::gpu) fn state_of(regs: &Regs, t: &Targets, facts: &DsFacts, sel: ColorSelect, indexed: bool) -> Result<EmitState, &'static str> {
    use super::drawstate as ds;
    use targets::ctx;
    let area = t.area().ok_or(targets::refusal::NO_TARGET)?;
    let prim = regs.get(Space::Uc, 0x242) & 0x3F;
    let topology = match ds::primitive(prim)? {
        ds::Prim::Topology(t) => t,
        // The rectangle list: the translator lane's rectangle expansion (`rect_list_gs`) owns it.
        ds::Prim::Rect => return Err(refusal::RECT_LIST),
    };
    let console = [0x2843C, 0x28440, 0x28444, 0x28448, 0x2844C, 0x28450].map(|a| ctx(regs, a));
    // PA_CL_VTE_CNTL (0x28818); 0x2840C is the primitive restart index.
    let viewport = ds::viewport(ctx(regs, 0x28818), console)?;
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
    let polygon = ds::polygon_mode(mode, false)?;
    let lines = matches!(topology, vk::PrimitiveTopology::LINE_LIST | vk::PrimitiveTopology::LINE_STRIP) || polygon == vk::PolygonMode::LINE;
    ds::points(topology, polygon)?;
    ds::assembly(mode, ctx(regs, 0x28200), ctx(regs, 0x2881C), ctx(regs, 0x28B94), ctx(regs, 0x2820C), lines)?;
    ds::shader_control(ctx(regs, 0x2880C))?;
    let dctl = ctx(regs, 0x28800);
    let restart = ds::restart(ctx(regs, 0x28A94), topology, indexed)?;
    let stencil = ds::stencil(dctl, ctx(regs, 0x2842C), facts.refm, facts.refm_bf, facts.s_test, facts.z_test)?;
    let (bias_on, bias, _) = ds::depth_bias(regs, mode, false, t.depth.map(|d| d.format))?;
    let raster = RasterFacts {
        cull: match (mode & 1 != 0, mode & 2 != 0) {
            (false, false) => vk::CullModeFlags::NONE,
            (true, false) => vk::CullModeFlags::FRONT,
            (false, true) => vk::CullModeFlags::BACK,
            (true, true) => vk::CullModeFlags::FRONT_AND_BACK,
        },
        front: if mode & 4 != 0 { vk::FrontFace::CLOCKWISE } else { vk::FrontFace::COUNTER_CLOCKWISE },
        restart,
        zop: tables::compare_op((dctl >> 4) & 7).map_err(|_| ds::refusal::STENCIL_OP)?,
        stencil,
        bias_on,
        bias,
    };
    let (depth_clamp, depth_clip, discard) =
        ds::clip_volume(ctx(regs, 0x28810), ctx(regs, 0x2800C), ctx(regs, 0x282D0), ctx(regs, 0x282D4), [viewport[4], viewport[5]])?;
    // The seven fields: what the registers prove, or a refusal.
    let (bounds_on, depth_bounds) = ds::depth_bounds(dctl, ctx(regs, 0x28020), ctx(regs, 0x28024))?;
    let rop3 = (ctx(regs, 0x28808) >> 16) & 0xFF;
    let logic = ds::logic_op(rop3)?;
    let seven = Seven {
        sample_mask: ds::sample_mask(ctx(regs, 0x28C38), ctx(regs, 0x28C3C))?,
        alpha_to_coverage: ds::alpha_to_coverage(ctx(regs, 0x28B70))?,
        alpha_to_one: false,
        logic_enable: logic.is_some(),
        logic_op: logic,
        depth_clip,
        depth_bounds_test: bounds_on,
        depth_bounds,
    };
    let emission = RasterEmission {
        discard,
        polygon,
        line_width: ds::line_width(ctx(regs, 0x28A08), lines)?,
        samples: vk::SampleCountFlags::TYPE_1,
    };
    let mut state = EmitState::from_facts(topology, viewport, scissor, &raster, facts, depth_clamp, &seven, emission);
    let count = t.color_count();
    state.color_count = count as u8;
    // The logic op (one for the draw in Vulkan) applies to the slots whose CB_BLENDn_CONTROL.DISABLE_ROP3 (bit 31) is clear:
    // they must all be the written ones, none blends, and none is a float or sRGB target (the Vulkan specification applies a
    // logic op to neither).
    let mut rop_slots = (false, false);
    for (i, slot) in t.colors.iter().enumerate() {
        let Some(slot) = slot else { continue };
        let control = ctx(regs, 0x28780 + 4 * i as u32);
        let enable = control & (1 << 30) != 0;
        let mut blend = state.colors[i];
        blend.write_mask = vk::ColorComponentFlags::from_raw(u32::from(sel.mask(i)));
        if enable {
            let e = tables::blend_equation(control).map_err(|_| refusal::BLEND_UNSUPPORTED)?;
            if ds::is_integer(slot.format) {
                return Err(ds::refusal::BLEND_INTEGER);
            }
            if [e.src_color, e.dst_color, e.src_alpha, e.dst_alpha].into_iter().any(ds::dual_source) {
                return Err(ds::refusal::BLEND_DUAL_SOURCE);
            }
            blend.enable = true;
            blend.color = (e.src_color, e.dst_color, e.color_op);
            blend.alpha = (e.src_alpha, e.dst_alpha, e.alpha_op);
        }
        if logic.is_some() && sel.mask(i) != 0 {
            if control & (1 << 31) == 0 {
                rop_slots.0 = true;
                if enable {
                    return Err(ds::refusal::LOGIC_OP_BLEND);
                }
                if !ds::takes_logic_op(slot.format) {
                    return Err(ds::refusal::LOGIC_OP_FLOAT);
                }
            } else {
                rop_slots.1 = true;
            }
        }
        state.colors[i] = blend;
    }
    if rop_slots.0 && rop_slots.1 {
        return Err(ds::refusal::LOGIC_OP_SLOTS);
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
    /// A table of T#s the stage indexes at run time (`ResKind::ImageTable`): one binding of `IMAGE_TABLE_LEN` sampled
    /// images, an array every entry of which is bound.
    ImageTable { binding: u32, res: usize },
    Sampler { binding: u32, res: usize },
    /// The same S# with depth comparison on (`BindingKind::CompareSampler`): the sampler of its depth-compare instructions.
    CompareSampler { binding: u32, res: usize },
    /// The stage's loop-watchdog scratch buffer: a slot of the draw lane's own zeroed buffer.
    #[cfg(feature = "loop-watchdog")]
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
                BindingKind::ImageArray(res) => Item::ImageTable { binding: b.binding, res },
                BindingKind::Sampler(res) => Item::Sampler { binding: b.binding, res },
                BindingKind::CompareSampler(res) if self.compare_pairs.iter().any(|&(_, smp)| smp == res) =>
                    Item::CompareSampler { binding: b.binding, res },
                BindingKind::CompareSampler(_) => return Err(refusal::COMPARE_SAMPLER),
                #[cfg(feature = "loop-watchdog")]
                BindingKind::Watchdog => Item::Watchdog { binding: b.binding },
                // A default build binds no watchdog: a stage whose translation has one is refused by name.
                #[cfg(not(feature = "loop-watchdog"))]
                BindingKind::Watchdog => return Err(cs_refusal::LOOP_WATCHDOG_NOT_BUILT),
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

    /// The T#s of the table a resource names, every entry a usable T# (`stagedecode`'s resolution kept the ones it could not
    /// use as holes in the list: an array the shader may index at any entry binds none of them unproven).
    fn table(&self, res: usize) -> Result<Vec<[u32; 8]>, &'static str> {
        match self.resources.get(res) {
            Some(Resolved::ImageTable(entries)) => entries.iter().map(|e| e.map(|t| t.raw).ok_or(refusal::IMAGE_TABLE_ENTRY)).collect(),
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
/// (an in-place decompress or a resummarize), which native targets do not have. The replay records nothing for it, and
/// it neither marks nor refuses any level of the image ledger (the depth is not written by it).
///
/// A native engine does this the same way. Mesa's AMD drivers do the in-place decompress as a draw with depth and stencil
/// writes off and compression disabled on the view (radeonsi `si_blit_decompress_zs_planes_in_place`, `si_blit.c`;
/// RADV `radv_meta_decompress.c`: `depthWriteEnable = false`, `stencilTestEnable = false`, `depth_compress_disable` on
/// the view), so it is a pure metadata operation on the depth image. Vulkan has no such draw: RADV does the same
/// expand itself on the layout transition that follows (`radv_cmd_buffer.c`, a depth image leaving an HTILE-compressed
/// layout is `radv_expand_depth_stencil`), and the recorder's `image_use` makes that transition for the later T# read
/// of the depth image, over every mip and layer.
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
    inert_regs(regs) && stages.iter().all(|s| !s.address_mode && !s.written.iter().any(|&w| w))
}

/// The register half of [`inert`]: nothing the draw's state can write (a colour slot, depth, stencil, a clear, streamout).
pub(in crate::gpu) fn inert_regs(regs: &Regs) -> bool {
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
    !(f.z_write || f.s_write || f.clear_z || f.clear_s)
}

/// The store names every resource the translation binds (`store_bindings_differ` otherwise).
fn check_program(program: &GraphicsProgram, stage: GfxStage, items: &[Item]) -> Result<(), &'static str> {
    let named = |res: usize, kind: BindKind| program.bindings.iter().any(|(s, b)| *s == stage && b.res as usize == res && b.kind == kind);
    for item in items {
        let ok = match *item {
            Item::Sgpr { .. } => true,
            Item::Buffer { res, .. } => named(res, BindKind::Buffer),
            Item::Image { res, .. } => named(res, BindKind::Image),
            Item::ImageTable { res, .. } => named(res, BindKind::ImageTable),
            Item::Sampler { res, .. } => named(res, BindKind::Sampler),
            Item::CompareSampler { binding, res } => program.compare_samplers.contains(&(stage, res as u32, binding)),
            #[cfg(feature = "loop-watchdog")]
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
    /// An index range the draw fetches from (a read).
    Index { base: u64, len: u64 },
    /// An indirect draw's argument records (an indirect-command read).
    Args { base: u64, len: u64 },
    /// The lane's loop-watchdog buffer, written by the shaders.
    #[cfg(feature = "loop-watchdog")]
    Watchdog,
    /// A T# a pixel stage stores to.
    StorageTexture([u32; 8]),
}

/// The texture the T# `t` names, fetched for the draw whose group is `g`: made once for every binding of the draw that
/// names it (`table_uses`: what a table's instructions do with its entries, merged with the plain bindings' of the same T#),
/// refused when it is a target of the draw or aliases one (the draw's own depth target is read in its read-only form).
#[allow(clippy::too_many_arguments)]
fn bind_texture(
    cx: &mut Ctx<'_>, g: &mut Group, grown: &mut u64, facts: &DsFacts, pair: &StagePair, v_items: &[Item], p_items: &[Item],
    t: [u32; 8], table_uses: ImageUses,
) -> Result<(), &'static str> {
    if g.textures.iter().any(|(k, _)| *k == t) {
        return Ok(());
    }
    // Every operation of both stages on this T# (a T# bound in two stages is made once).
    let mut uses = table_uses;
    for (o, its) in [(Some(&pair.vertex), v_items), (pair.pixel.as_ref(), p_items)] {
        let Some(o) = o else { continue };
        for it in its {
            match *it {
                Item::Image { res, .. } if o.texture(res).is_ok_and(|w| w == t) => uses = uses.merge(o.image_uses_of(res)),
                Item::ImageTable { res, .. } if o.table(res).is_ok_and(|e| e.contains(&t)) => uses = uses.merge(o.image_uses_of(res)),
                _ => {}
            }
        }
    }
    let s = cx.images.texture_used(&mut cx.io, &t, false, uses)?;
    // This read made the image of a surface larger (a read of more layers than a bind named): a handle an earlier fetch of
    // this draw holds on that base is the image that was replaced.
    if cx.images.grown() != *grown {
        *grown = cx.images.grown();
        if g.colors.iter().flatten().chain(g.depth.iter()).chain(g.textures.iter().map(|(_, a)| a)).chain(g.storage.iter().map(|(_, a)| a)).any(|a| a.base == s.base) {
            return Err(super::images::name::SURFACE_GROWN_IN_FETCH);
        }
    }
    // `--run-all` stand-in `target_read_copy`: a read of a surface the draw renders into samples a copy of it.
    let into_target = g.colors.iter().flatten().any(|a| a.image == s.image) || (g.depth.iter().any(|a| a.image == s.image) && (facts.z_write || facts.s_write || facts.clear_z || facts.clear_s));
    if into_target && cx.unrun.run_all() {
        let c = cx.images.texture_copy(&mut cx.io, &t, uses)?;
        g.textures.push((t, c));
        return Ok(());
    }
    if g.colors.iter().flatten().any(|a| a.image == s.image) {
        return Err(refusal::TEXTURE_IS_TARGET);
    }
    if g.depth.iter().any(|a| a.image == s.image) {
        // The draw's own depth target as a texture: read-only depth form, only when the draw writes neither depth nor
        // stencil (no clear either) and the view is the depth plane.
        if facts.z_write || facts.s_write || facts.clear_z || facts.clear_s {
            return Err(refusal::TEXTURE_IS_TARGET_DEPTH_WRITTEN);
        }
        // One plane of the target: the depth plane, or the stencil plane of a depth and stencil image.
        if s.aspect != vk::ImageAspectFlags::DEPTH && s.aspect != vk::ImageAspectFlags::STENCIL {
            return Err(refusal::TEXTURE_IS_TARGET);
        }
        g.depth_read.push(t);
    }
    if g.storage.iter().any(|(_, w)| w.image == s.image) {
        return Err(refusal::STORAGE_IMAGE_ALIASED);
    }
    g.textures.push((t, s));
    Ok(())
}

/// One open rendering instance and what its draws have declared and resolved.
struct Group {
    cb: vk::CommandBuffer,
    targets: Targets,
    colors: Vec<Option<Surface>>,
    depth: Option<Surface>,
    textures: Vec<([u32; 8], Surface)>,
    /// The `textures` that are the depth target's own image, read while the depth attachment is read-only.
    depth_read: Vec<[u32; 8]>,
    /// The T#s the pixel stage stores to, resolved for writing.
    storage: Vec<([u32; 8], Surface)>,
    /// By the S# words, what the stage's instructions do with it, and whether it is the depth-compare variant.
    samplers: Vec<((([u32; 4], crate::gpu::native_pass::rres_sampler::SampleUses), bool), vk::Sampler)>,
    buffers: Vec<((u64, u64), BufRef)>,
    declared: Vec<UseKey>,
    /// The index buffer bound inside this instance: (buffer, offset, type).
    index: Option<(vk::Buffer, u64, vk::IndexType)>,
    /// The attachment-to-Location map last recorded in this instance (None: the identity one a rendering begins with).
    locations: Option<Vec<u32>>,
}

/// The draw consumer.
pub struct DrawLane {
    dev: Box<dyn DrawDevice>,
    stages: Box<dyn Stages>,
    group: Option<Group>,
    /// The state last recorded, and the command buffer it was recorded into.
    last: Option<(vk::CommandBuffer, EmitState)>,
    #[cfg(feature = "loop-watchdog")]
    wd: WatchdogBook,
    /// The guest bases of the images the last prepared draw's stages store to (a refused draw names them to the
    /// image store: `ImageStore::refused_write`).
    stored: Vec<u64>,
    /// The start holes already named in this frame (surface, name): a surface's holes are named once.
    named: BTreeSet<(u64, String)>,
    /// What this frame's recorded draws wrote without reading (see `reads::Wrote`).
    wrote: reads::Wrote,
    /// `--run-all`: ranges the draw asked the walk to read back (what recorded device work wrote there), for `take_wants`.
    wants: Vec<GuestRange>,
    /// The command the asks below belong to, the words already asked for in it, and the stand-ins it has taken so far (a
    /// command is called again after each ask; the stand-ins taint it when it is recorded).
    asking: Option<At>,
    asked: Vec<u64>,
    stood: Vec<taint::StandIn>,
    /// `--run-all`: the parts of guest memory this frame's asks replaced in the CPU view with what recorded device work wrote
    /// there (read back). A draw that reads any of it took the stand-in, whichever draw asked.
    read_back: super::issue::arena::RangeSet,
}

/// The most ranges `--run-all` asks the walk to read back for one draw; after them a word in a range device work wrote
/// reads as the CPU view holds it (stand-in `desc_words_saved_bytes`, `indirect_args_saved_bytes`).
const MAX_ASKS: usize = 32;

/// The loop watchdog's slots of the frame: the buffer is zeroed once, at the first draw that needs one, and each
/// stage of a draw with a loop takes the next slot (the translation's record is `WATCHDOG_DWORDS` dwords at the
/// start of it). The dispatch lane has its own buffer.
#[cfg(feature = "loop-watchdog")]
#[derive(Default)]
struct WatchdogBook {
    buffer: Option<vk::Buffer>,
    filled: bool,
    /// The draw that holds each slot in use, by slot.
    slots: Vec<At>,
}

#[cfg(feature = "loop-watchdog")]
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
    Indirect { indexed: bool, args: Place, count: u32, stride: u32, index: Option<(vk::IndexType, Place)>, start_loc: u32 },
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
fn place(cx: &mut Ctx<'_>, range: GuestRange, align: u64, misaligned: &'static str, sub: Option<u32>) -> Result<Place, &'static str> {
    let arena = cx.io.arena;
    let buf = arena.locate(range)?;
    if let Some(kind) = arena.save_hole(range) {
        // Pages the CPU rewrote between reads, each with the version this submission sees in the save, are put on the
        // device before the draw (`swap_pages`); any other hole stays the draw's refusal.
        if super::guest::rewrote_pages(arena, &[], sub, range).is_none() {
            // `--run-all`: the range's bytes are whatever the arena holds, and the draw is tainted by the save's own hole.
            if !cx.unrun.run_all() {
                return Err(save_kind_name(kind));
            }
            cx.unrun.taint_note(save_kind_name(kind), range.base, &[]);
        }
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

/// One thing a draw reads that no command that ran proved: what it is named by, where, and the commands it comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Finding {
    pub kind: &'static str,
    pub addr: u64,
    /// The commands (`At::seq`) whose writes it may see; none: the save itself does not hold it.
    pub roots: Vec<u64>,
    /// It depends on a command that did not run or ran on unproven data (it goes away when that one is proven), not on the
    /// save.
    pub cascade: bool,
}

/// The commands whose writes a read of the image at `base` (memory `range`, when known) may see: the refused, skipped or
/// tainted commands that wrote the surface, and those that noted a write of its memory.
pub(super) fn image_roots(cx: &Ctx<'_>, base: u64, range: Option<GuestRange>) -> Vec<u64> {
    let mut v = cx.unrun.image_taint_roots(base).unwrap_or_default();
    if let Some(r) = range {
        v.extend(cx.unrun.roots(r));
    }
    v.sort_unstable();
    v.dedup();
    v
}

/// What a draw reads that a skipped command may have written. An unknown writer may have written anything the draw
/// reads (its descriptors, constants and every buffer and texture it binds): the draw refuses. Otherwise the memory
/// each stage's preparation read (its pointer chains, descriptors and scalar-loaded constants), each buffer
/// the stage's code reads, a direct index buffer and each texture is checked against the ranges noted; a refusal
/// is `unrun_writer_read` for buffers and `read_before_write` for a texture (the name the image store gives the
/// surfaces a skipped draw would have written). Indirect arguments and an indirect draw's indices are
/// `check_indirect`'s.
///
/// Returns every finding up to the first error of resolving what is read (`all`), or only the first finding (not `all`:
/// then the first finding is what the refusal is named by, as it always was), and the error that stopped the walk over
/// the draw's items, if one did (it is the refusal when no finding came before it).
fn unrun_findings(cx: &Ctx<'_>, pair: &StagePair, items: [&[Item]; 2], issue: &Issue, all: bool) -> (Vec<Finding>, Option<&'static str>) {
    let mut out: Vec<Finding> = Vec::new();
    // A live engine runs every command: nothing was skipped, so no read follows a skipped writer, and the image store
    // keeps no unproven contents to name. Only a replay (the unrun book) checks.
    if !cx.unrun.is_replay() {
        return (out, None);
    }
    let unrun = &cx.unrun;
    let run_all = unrun.run_all();
    macro_rules! found {
        ($kind:expr, $addr:expr, $roots:expr, $cascade:expr) => {{
            out.push(Finding { kind: $kind, addr: $addr, roots: $roots, cascade: $cascade });
            if !all {
                return (out, None);
            }
        }};
    }
    if unrun.unknown() > 0 {
        found!(refusal::UNRUN_WRITER_READ, 0, unrun.unknown_roots(), true);
    }
    if let Issue::Indexed { index, .. } = issue {
        if unrun.covers(index.range) {
            found!(refusal::UNRUN_WRITER_READ, index.range.base, unrun.roots_or_unknown(index.range), true);
        }
    }
    for (io, items) in [(Some(&pair.vertex), items[0]), (pair.pixel.as_ref(), items[1])] {
        let Some(io) = io else { continue };
        // The stage's own words: the pointer chains, descriptors and scalar-loaded constants it was prepared from.
        let mut hit: Option<(u64, Vec<u64>)> = None;
        for &(base, len) in &io.reads {
            let r = GuestRange { base, len };
            if unrun.covers(r) {
                let roots = unrun.roots_or_unknown(r);
                match &mut hit {
                    Some((_, v)) => v.extend(roots),
                    None => hit = Some((base, roots)),
                }
                if !all {
                    break;
                }
            }
        }
        if let Some((base, mut roots)) = hit {
            roots.sort_unstable();
            roots.dedup();
            found!(refusal::UNRUN_WRITER_READ, base, roots, true);
        }
        // `--run-all`: the words were read as the arena holds them where the save does not prove them.
        if run_all {
            for &(base, len) in &io.reads {
                if let Some(kind) = cx.io.arena.save_hole(GuestRange { base, len }) {
                    found!(save_kind_name(kind), base, Vec::new(), false);
                }
            }
        }
        for item in items {
            match *item {
                Item::Buffer { res, .. } if io.is_read(res) => {
                    let r = match io.buffer(res) {
                        Ok((r, ..)) => r,
                        Err(e) => return (out, Some(e)),
                    };
                    if unrun.covers(r) {
                        found!(refusal::UNRUN_WRITER_READ, r.base, unrun.roots_or_unknown(r), true);
                    }
                }
                Item::Image { .. } | Item::ImageTable { .. } => {
                    // A table's every entry is read as a plain texture is: the shader may index any of them.
                    let textures = match *item {
                        Item::Image { res, .. } => io.texture(res).map(|t| vec![t]),
                        Item::ImageTable { res, .. } => io.table(res),
                        _ => unreachable!(),
                    };
                    let textures = match textures {
                        Ok(t) => t,
                        Err(e) => return (out, Some(e)),
                    };
                    for t in textures {
                        let d = Tsharp::decode(&t);
                        let bytes = super::images::texture_bytes(&t).ok();
                        if bytes.is_some_and(|r| unrun.covers_memory(r)) {
                            found!(hole::READ_BEFORE_WRITE, d.base, image_roots(cx, d.base, bytes), true);
                        }
                        // The image's own contents, level by level over the view: nothing that ran wrote them and the save does
                        // not prove them.
                        if let Some((name, _level, refused)) = cx.images.unproven_contents_why(d.base, d.base_level, d.last_level, super::images::texture_layers(&t)) {
                            found!(name, d.base, if refused { image_roots(cx, d.base, bytes) } else { Vec::new() }, refused);
                        }
                        // `--run-all`: something tainted or refused wrote the surface, whatever the ledger says of it now.
                        if run_all {
                            if let Some(roots) = unrun.image_taint_roots(d.base) {
                                found!(hole::READ_BEFORE_WRITE, d.base, roots, true);
                            }
                        }
                    }
                }
                Item::StorageImage { res, .. } if io.is_read(res) => {
                    // A storage view is its base level only.
                    let t = match io.storage_texture(res) {
                        Ok(t) => t,
                        Err(e) => return (out, Some(e)),
                    };
                    let d = Tsharp::decode(&t);
                    if let Some((name, _level, refused)) = cx.images.unproven_contents_why(d.base, d.base_level, d.base_level, super::images::texture_layers(&t)) {
                        found!(name, d.base, if refused { image_roots(cx, d.base, None) } else { Vec::new() }, refused);
                    }
                    if run_all {
                        if let Some(roots) = unrun.image_taint_roots(d.base) {
                            found!(hole::READ_BEFORE_WRITE, d.base, roots, true);
                        }
                    }
                }
                _ => {}
            }
        }
    }
    (out, None)
}

/// Reads that follow a skipped writer (after the other checks, so those keep their names): the draw refuses; under
/// `--run-all` it is tainted by each of them instead.
fn check_unrun_reads(cx: &mut Ctx<'_>, pair: &StagePair, items: [&[Item]; 2], issue: &Issue) -> Result<(), &'static str> {
    if !cx.unrun.is_replay() {
        return Ok(());
    }
    let run_all = cx.unrun.run_all();
    let (found, err) = unrun_findings(cx, pair, items, issue, run_all);
    if !run_all {
        return match (found.first(), err) {
            (Some(f), _) => Err(f.kind),
            (None, Some(e)) => Err(e),
            (None, None) => Ok(()),
        };
    }
    for f in &found {
        cx.unrun.taint_note(f.kind, f.addr, &f.roots);
    }
    err.map_or(Ok(()), Err)
}

/// A draw's scissor as the taint book's rectangle (pixels of the surface's first level).
fn rect_to_taint(r: reads::Rect) -> taint::Rect {
    let c = |v: i64| v.clamp(0, i64::from(u32::MAX)) as u32;
    (c(r.0), c(r.1), c(r.2), c(r.3))
}

/// The hole area of a refused draw as the taint book's rectangle: the whole surface when the area is not known.
fn area_to_taint(a: Option<Area>) -> taint::Rect {
    a.map_or(taint::ALL, |a| (a.x, a.y, a.x.saturating_add(a.w), a.y.saturating_add(a.h)))
}

/// A skipped stage's stores: the range of each buffer it stores to, the memory of each storage image, and the image
/// named to the image store. A pointer store, an unbounded buffer or an image whose extent is not modelled cannot be
/// bounded: `unknown`, with its cause.
fn note_stage_writes(io: &StageIo, cx: &mut Ctx<'_>, unknown: &mut Option<&'static str>) {
    // A flat, scratch, global-by-VGPR or GDS write has no descriptor in the plan: nothing bounds it.
    if let Some(why) = io.unbounded_store {
        unknown.get_or_insert(why);
    }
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
            Some(Resolved::Global(base, Some(n))) if base.checked_add(*n).is_some() => {
                cx.unrun.note(GuestRange { base: *base, len: *n });
            }
            Some(Resolved::Global(..)) => { unknown.get_or_insert("stage_store_pointer"); },
            Some(Resolved::Image(t)) => {
                cx.images.refused_write_levels(t.base, 0, 0, super::images::texture_layers(&t.raw));
                cx.unrun.taint_image(t.base, taint::ALL);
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
fn note_target_writes(regs: &Regs, cx: &mut Ctx<'_>, unknown: &mut Option<&'static str>, rect: taint::Rect) {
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
                    cx.images.refused_write_layers(spec.base, (spec.slice, spec.slice_count));
                    cx.unrun.taint_image(spec.base, rect);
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
                    cx.images.refused_write_layers(spec.base, (spec.slice, spec.slice_count));
                    cx.unrun.taint_image(spec.base, rect);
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

/// Whether the vertex stage takes the start instance from a user word (Some(true)), or none (false), and the refusals of
/// the packet's start-instance location against that decision: the checks of an indirect draw that need only the stages.
fn indirect_slot(pair: &StagePair, start_loc: u32) -> Result<bool, &'static str> {
    match pair.instance {
        Instance::Unread => Err(refusal::INSTANCE_SLOT_UNREAD),
        Instance::Slot(slot) => {
            if start_loc != 0 && start_loc != GS_USER_DATA + u32::from(slot) {
                return Err(refusal::INDIRECT_START_INSTANCE_LOC_MISMATCH);
            }
            Ok(true)
        }
        Instance::NoSlot => {
            if start_loc != 0 {
                return Err(refusal::INDIRECT_START_INSTANCE_LOC_MISMATCH);
            }
            Ok(false)
        }
    }
}

impl DrawLane {
    pub fn new(dev: Box<dyn DrawDevice>, stages: Box<dyn Stages>) -> DrawLane {
        DrawLane { dev, stages, group: None, last: None, #[cfg(feature = "loop-watchdog")] wd: WatchdogBook::default(), stored: Vec::new(), named: BTreeSet::new(), wrote: reads::Wrote::default(), wants: Vec::new(), asking: None, asked: Vec::new(), stood: Vec::new(), read_back: Default::default() }
    }

    /// The real lane: the process's Vulkan device and the native stage decode.
    pub fn live() -> Result<DrawLane, String> {
        Ok(DrawLane::new(Box::new(VkDraw::new()?), Box::new(super::stagedecode::NativeStages::new(false))))
    }

    /// `live`, with each draw's shared-store key made (the replay's store is the shared one).
    pub fn live_shared() -> Result<DrawLane, String> {
        Ok(DrawLane::new(Box::new(VkDraw::new()?), Box::new(super::stagedecode::NativeStages::new(true))))
    }

    /// `--run-all` (the replay's test side): the stage preparation reads a word the save does not prove as the arena holds it, and
    /// the lane taints the draw instead of refusing it. Off by default.
    pub fn set_run_all(&mut self, on: bool) {
        self.stages.set_run_all(on);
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
    fn note_skipped_writes(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, prepared: Option<&StagePair>, refusal_name: &'static str, rect: taint::Rect) {
        let fresh;
        let pair = match prepared {
            Some(p) => Some(p),
            None if refusal_name == refusal::STAGE_PREPARE_FAILED => None,
            None => match self.stages.prepare(c.regs, &StageMem { arena: cx.io.arena, images: &*cx.images, sub: cx.io.arena.submission(at.queue, at.submit) }) {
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
            None => self.note_code_writes(at, c, cx, &mut unknown),
        }
        note_target_writes(c.regs, cx, &mut unknown, rect);
        // One command, one unknown: the first thing about it that cannot be bounded.
        if let Some(why) = unknown {
            cx.unrun.raise(why);
        }
    }

    /// A skipped draw whose stages did not prepare: what its stages' code writes, from the code alone (a replay only;
    /// the live engine runs every command). A stage with no store writes nothing. A write no descriptor bounds, a
    /// resource that cannot be bounded (a pointer, an image table, an unbounded V#, an image whose extent is not
    /// modelled) and a descriptor word that cannot be read raise `unknown` under their own names; a code that cannot
    /// be read or analysed raises `draw_stages_unprepared` (or the cause `code_only` names).
    fn note_code_writes(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, unknown: &mut Option<&'static str>) {
        if !cx.unrun.is_replay() {
            *unknown = Some("draw_stages_unprepared");
            return;
        }
        let stores = match self.stages.code_only(c.regs, &StageMem { arena: cx.io.arena, images: &*cx.images, sub: cx.io.arena.submission(at.queue, at.submit) }) {
            Ok(s) => s,
            Err(why) => {
                *unknown = Some(why);
                return;
            }
        };
        enum Store {
            Buffer(GuestRange),
            Image([u32; 8]),
        }
        let mut found: Vec<Store> = Vec::new();
        {
            // Not `blanket`: an unknown writer would block every word, and the cause named here is the draw's own (the
            // unknown only grows within a frame, so every reader is gated while it is above zero anyway). Words a
            // skipped command may have written, or the GPU wrote, are refused by name.
            let guest = super::guest::Guest { arena: cx.io.arena, written: &[], stale: &Default::default(), unrun: cx.unrun.book(), blanket: false, log: None, sub: cx.io.arena.submission(at.queue, at.submit), lax: None, saved: false };
            for s in &stores {
                let mut w = [0u32; 8];
                let mut unread: Option<&'static str> = None;
                for (k, p) in s.dwords.iter().take(8).enumerate() {
                    match guest.prov(p, &s.user, s.code_base) {
                        Ok(v) => w[k] = v,
                        Err(e) => {
                            unread.get_or_insert(if e.verdict == super::compute::refusal::DESC_NOT_PROVEN { save_kind_name(&e.hole) } else { e.verdict });
                        }
                    }
                }
                if let Some(e) = unread {
                    unknown.get_or_insert(e);
                    continue;
                }
                match s.kind {
                    rdna::analysis::ResKind::Buffer => {
                        let v = crate::gpu::desc::Vsharp::decode(&w);
                        match v.byte_size() {
                            Some(0) => {}
                            Some(n) => found.push(Store::Buffer(GuestRange { base: v.base, len: n })),
                            None => { unknown.get_or_insert("stage_store_buffer_unbounded"); }
                        }
                    }
                    rdna::analysis::ResKind::Image => found.push(Store::Image(w)),
                    rdna::analysis::ResKind::Global => {
                        let base = u64::from(w[0]) | (u64::from(w[1]) << 32);
                        if let Some(len) = s.proven_extent.map(u64::from).filter(|len| base.checked_add(*len).is_some()) {
                            found.push(Store::Buffer(GuestRange { base, len }));
                        } else {
                            unknown.get_or_insert("stage_store_pointer");
                        }
                    }
                    rdna::analysis::ResKind::ImageTable => { unknown.get_or_insert("stage_store_image_table"); }
                    rdna::analysis::ResKind::Sampler => {}
                }
            }
        }
        for s in found {
            match s {
                Store::Buffer(r) => cx.unrun.note(r),
                Store::Image(w) => {
                    cx.images.refused_write(Tsharp::decode(&w).base);
                    match super::images::texture_write_bytes(&w) {
                        Ok(r) => cx.unrun.note_image(r),
                        Err(why) => { unknown.get_or_insert(why); }
                    }
                }
            }
        }
    }

    /// DRAW_INDEX_OFFSET_2 (payload: max size, index offset, index count, draw initiator): the checks before the stages
    /// are prepared. None: nothing to draw.
    fn plan_offset(&self, c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Result<Option<Issue>, Skip> {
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
        let index = place(cx, GuestRange { base, len: u64::from(count) * width }, width, refusal::INDEX_BASE_MISALIGNED, cx.io.arena.submission(c.queue, c.submit))?;
        Ok(Some(Issue::Indexed { ty, index, count }))
    }

    /// DRAW_INDEX_2 (payload: max size, index base low and high dwords, index count, draw initiator; RADV's
    /// `radv_cs_emit_draw_indexed_packet` writes it as `max_index_count, index_va, index_va >> 32, index_count`, and the
    /// initiator `DI_SRC_SEL_DMA` | NOT_EOP): the same checks as `plan_offset` over an index base the packet carries itself. A
    /// count past the max size (where the hardware returns 0 for the indices) is the same named refusal. None: nothing to draw.
    fn plan_index2(&self, c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Result<Option<Issue>, Skip> {
        let regs = c.regs;
        let Some(&[max_size, lo, hi, count, initiator]) = c.payload.get(..5) else { return Err(Skip { detail: Some(c.opcode), ..Skip::of(refusal::DRAW_OPCODE_UNSUPPORTED) }) };
        if initiator != 0 {
            return Err(Skip::of(refusal::DRAW_INITIATOR));
        }
        let (ty, width) = index_type_of(regs)?;
        let base = u64::from(lo) | (u64::from(hi) << 32);
        if base % width != 0 {
            return Err(Skip::of(refusal::INDEX_BASE_MISALIGNED));
        }
        if u64::from(count) > u64::from(max_size) {
            return Err(Skip::of(refusal::INDEX_PAST_MAX_SIZE));
        }
        if count == 0 {
            return Ok(None);
        }
        index_state_ok(regs, width)?;
        let index = place(cx, GuestRange { base, len: u64::from(count) * width }, width, refusal::INDEX_BASE_MISALIGNED, cx.io.arena.submission(c.queue, c.submit))?;
        Ok(Some(Issue::Indexed { ty, index, count }))
    }

    /// DRAW_INDEX_INDIRECT, DRAW_INDEX_INDIRECT_MULTI and DRAW_INDIRECT: the checks before the stages are prepared.
    /// Payloads: [data offset, base vertex loc | start index loc << 16, start instance loc, initiator] and, multi,
    /// [data offset, locs, start instance loc, flags, count, count address lo, hi, stride, initiator] (AMD's packet
    /// layouts). None: nothing to draw.
    fn plan_indirect(&mut self, c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Result<Option<Issue>, Skip> {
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
        // The base vertex location is 0. The start instance location is 0 or one of the 32 GS user-data registers (the
        // vertex stage's header says which one it is: `check_indirect`).
        if p(1) != 0 || (p(2) != 0 && !(GS_USER_DATA..GS_USER_DATA + 32).contains(&p(2))) {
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
            let (mut count, stride) = (p(4), p(7));
            if count == 0 {
                return Ok(None);
            }
            if count > caps.max_indirect_count.max(1) {
                // `--run-all` (stand-in `count_clamped`): the count is cut to the device's limit (`maxDrawIndirectCount`).
                if !cx.unrun.run_all() {
                    return Err(Skip::of(refusal::MULTI_DRAW_INDIRECT_UNAVAILABLE));
                }
                self.stood.push(taint::StandIn { name: "count_clamped", hole: refusal::MULTI_DRAW_INDIRECT_UNAVAILABLE, addr: c.index_base });
                count = caps.max_indirect_count.max(1);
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
        let args = place(cx, GuestRange { base: args_base, len: args_len }, 4, refusal::INDIRECT_ARGS_MISALIGNED, cx.io.arena.submission(c.queue, c.submit))?;
        let index = if indexed {
            if c.index_count == 0 {
                return Err(Skip::of(refusal::BUFFER_EMPTY));
            }
            let range = GuestRange { base: c.index_base, len: u64::from(c.index_count) * width };
            Some((ty, place(cx, range, width, refusal::INDEX_BASE_MISALIGNED, cx.io.arena.submission(c.queue, c.submit))?))
        } else {
            None
        };
        Ok(Some(Issue::Indirect { indexed, args, count, stride, index, start_loc: p(2) }))
    }

    /// What an indirect draw needs once its stages are prepared: a start-instance slot decision that is read and a
    /// packet whose start-instance location is the one that decision allows, and in a replay no skipped command that may
    /// have written its arguments or indices, and base vertex words that are zero (read from the arena while no
    /// recorded command wrote them; else named after the draw). The live engine reads no record. Returns the holes to
    /// name with a draw that goes through.
    ///
    /// The game's draw modifier names the user word the start instance goes to (`pair.instance`); the packet's
    /// location field is 0 or that word's register. The command processor writes a record's start instance to the
    /// register a location names; the translation reads it back as `gl_BaseInstance` (the base-instance form), which is
    /// the record's start instance. So with a slot any record start instance is what the game asked for; with none, a
    /// nonzero one has nowhere to go.
    /// [`instance_slot_of`]; under `--run-all` (stand-in `instance_slot_from_packet`) a slot the header did not give (or two reads of
    /// the header that differ) is the packet's own start-instance location: a user word of the vertex stage, or none.
    fn instance_slot_run(&mut self, cx: &Ctx<'_>, issue: &Issue, pair: &StagePair) -> Result<Option<u8>, &'static str> {
        match instance_slot_of(issue, pair) {
            Err(refusal::INSTANCE_SLOT_UNREAD) if cx.unrun.run_all() => {
                let Issue::Indirect { start_loc, args, .. } = issue else { return Err(refusal::INSTANCE_SLOT_UNREAD) };
                let s = taint::StandIn { name: "instance_slot_from_packet", hole: refusal::INSTANCE_SLOT_UNREAD, addr: args.range.base };
                if !self.stood.contains(&s) {
                    self.stood.push(s);
                }
                Ok((*start_loc != 0).then(|| (*start_loc - GS_USER_DATA) as u8))
            }
            r => r,
        }
    }

    fn check_indirect(&mut self, at: &At, cx: &mut Ctx<'_>, pair: &StagePair, issue: &Issue) -> Result<Vec<&'static str>, Skip> {
        let _ = at;
        let Issue::Indirect { indexed, args, count, stride, index, start_loc } = issue else { return Ok(Vec::new()) };
        let slotted = match indirect_slot(pair, *start_loc) {
            // `--run-all` (stand-in `instance_slot_from_packet`): the header's start-instance slot was not read; the packet's own
            // start-instance location names the user word the CP writes the start instance to (0: none), which is what the
            // draw's slot is (the packet checks above name the location a register of the vertex stage's user data).
            Err(refusal::INSTANCE_SLOT_UNREAD) if cx.unrun.run_all() => {
                let s = taint::StandIn { name: "instance_slot_from_packet", hole: refusal::INSTANCE_SLOT_UNREAD, addr: args.range.base };
                if !self.stood.contains(&s) {
                    self.stood.push(s);
                }
                *start_loc != 0
            }
            r => r.map_err(Skip::of)?,
        };
        // The record words are read only in a replay (the save holds the arena); a live engine reads no record.
        if !cx.unrun.is_replay() {
            return Ok(Vec::new());
        }
        let run_all = cx.unrun.run_all();
        let detail = cx.unrun.unknown().min(u64::from(u32::MAX)) as u32;
        // Whether the arguments are what a command that did not run may have left (`--run-all`): their records are then
        // checked against what Vulkan allows, since the device reads them as they stand.
        let mut guessed = false;
        let mut args_tainted = false;
        // The arguments and indices a command that did not run may have written: refused, or (`--run-all`) read as the
        // arena holds them, and the draw is tainted.
        if cx.unrun.covers(args.range) {
            if !run_all {
                return Err(Skip { detail: Some(detail), ..Skip::of(refusal::INDIRECT_ARGS_UNRUN_WRITER) });
            }
            let roots = cx.unrun.roots_or_unknown(args.range);
            cx.unrun.taint_note(refusal::INDIRECT_ARGS_UNRUN_WRITER, args.range.base, &roots);
            guessed = true;
            args_tainted = true;
        }
        if let Some((_, p)) = index.as_ref().filter(|(_, p)| cx.unrun.covers(p.range)) {
            if !run_all {
                return Err(Skip { detail: Some(detail), ..Skip::of(refusal::INDEX_UNRUN_WRITER) });
            }
            let roots = cx.unrun.roots_or_unknown(p.range);
            cx.unrun.taint_note(refusal::INDEX_UNRUN_WRITER, p.range.base, &roots);
            guessed = true;
        }
        // Words per record: (base vertex or start vertex, start instance).
        let (vertex_word, instance_word) = if *indexed { (3, 4) } else { (2, 3) };
        let record = record_bytes(*indexed) as usize;
        let (mut vertex_unread, mut instance_unread) = (false, false);
        for i in 0..u64::from(*count) {
            let at = GuestRange { base: args.range.base + i * u64::from(*stride), len: record as u64 };
            let mut bytes = [0u8; 20];
            let mut read = cx.io.arena.read(at, &mut bytes[..record]);
            // `--run-all`: a record in a range recorded device work wrote is read back (the walk reads it and calls again, stand-in
            // `indirect_args_read_back`); when the asks are used up it reads as the CPU view holds it (`indirect_args_saved_bytes`).
            if read == Err(super::compute::refusal::DESC_BLOCK_GPU_WRITTEN) && run_all {
                let hole = if args_tainted { refusal::INDIRECT_ARGS_TAINTED_UNREAD } else { cs_refusal::DESC_BLOCK_GPU_WRITTEN };
                if let Some(ask) = self.ask_read_back(cx, at.base, "indirect_args_read_back", hole) {
                    return Err(ask);
                }
                self.stood.push(taint::StandIn { name: "indirect_args_saved_bytes", hole, addr: at.base });
                read = cx.io.arena.read_stand_in(at, &mut bytes[..record]);
            }
            if read.is_ok() && self.read_back.overlaps(at.base, at.base + at.len) && !self.stood.iter().any(|t| t.name == "indirect_args_read_back") {
                self.stood.push(taint::StandIn { name: "indirect_args_read_back", hole: if args_tainted { refusal::INDIRECT_ARGS_TAINTED_UNREAD } else { cs_refusal::DESC_BLOCK_GPU_WRITTEN }, addr: at.base });
            }
            match read {
                Ok(()) => {
                    let word = |k: usize| u32::from_le_bytes([bytes[4 * k], bytes[4 * k + 1], bytes[4 * k + 2], bytes[4 * k + 3]]);
                    if word(vertex_word) != 0 {
                        return Err(Skip::of(refusal::INDIRECT_BASE_VERTEX));
                    }
                    if !slotted && word(instance_word) != 0 {
                        return Err(Skip::of(refusal::INDIRECT_START_INSTANCE));
                    }
                    // (indexCount, instanceCount, firstIndex, ..): the indices the record fetches lie inside the index buffer
                    // the draw binds. Only for arguments a command that did not run may have written.
                    if guessed && *indexed {
                        let width = index.as_ref().map_or(2, |(ty, _)| if *ty == vk::IndexType::UINT32 { 4 } else { 2 });
                        let have = index.as_ref().map_or(0, |(_, p)| p.range.len / width);
                        if u64::from(word(0)) != 0 && u64::from(word(2)) + u64::from(word(0)) > have {
                            return Err(Skip::of(refusal::INDIRECT_ARGS_PAST_INDEX_BUFFER));
                        }
                    }
                }
                // Tainted arguments the CPU cannot read cannot be checked: never run unchecked.
                Err(super::compute::refusal::DESC_BLOCK_GPU_WRITTEN) if args_tainted => return Err(Skip::of(refusal::INDIRECT_ARGS_TAINTED_UNREAD)),
                Err(super::compute::refusal::DESC_BLOCK_GPU_WRITTEN) => {
                    vertex_unread = true;
                    instance_unread = !slotted;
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

    /// `--run-all` (stand-in `name`, covering `desc_block_gpu_written`): the word at `addr` lies in a range recorded device work
    /// wrote, so the CPU view holds the frame start's bytes there. The walk is asked to read the range back (the window the
    /// dispatch lane asks for, narrowed where the arena does not place it whole) and to call the draw again; the stand-in is
    /// named for the command. Some(the skip that returns for the call); None: this word was asked for already, or the command
    /// has used its asks.
    fn ask_read_back(&mut self, cx: &Ctx<'_>, addr: u64, name: &'static str, hole: &'static str) -> Option<Skip> {
        if self.asked.len() >= MAX_ASKS || self.asked.contains(&addr) {
            return None;
        }
        let want = [1u64 << 20, 1 << 16, 1 << 12].into_iter().map(|w| GuestRange { base: addr & !(w - 1), len: w }).find(|r| cx.io.arena.locate(*r).is_ok()).unwrap_or(GuestRange { base: addr & !3, len: 4 });
        for (s, e) in cx.io.arena.gpu_written_pieces(want) {
            self.read_back.add(s, e);
        }
        self.asked.push(addr);
        self.wants.push(want);
        self.stood.push(taint::StandIn { name, hole, addr });
        Some(Skip::of(refusal::READ_BACK_ASKED))
    }

    fn run(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, prepared: &mut Option<StagePair>) -> Result<Drawn, Skip> {
        let _ = at;
        let direct = matches!(c.opcode, op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDEX_2);
        let indirect = matches!(c.opcode, op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT);
        if !direct && !indirect {
            return Err(Skip { detail: Some(c.opcode), ..Skip::of(refusal::DRAW_OPCODE_UNSUPPORTED) });
        }
        if c.predicated {
            return Err(Skip::of(refusal::DRAW_PREDICATED));
        }
        let planned = match c.opcode {
            op::DRAW_INDEX_AUTO => {
                let vertices = c.payload.first().copied().ok_or(refusal::DRAW_OPCODE_UNSUPPORTED)?;
                (vertices != 0).then_some(Issue::Auto(vertices))
            }
            op::DRAW_INDEX_OFFSET_2 => self.plan_offset(c, cx)?,
            op::DRAW_INDEX_2 => self.plan_index2(c, cx)?,
            _ => self.plan_indirect(c, cx)?,
        };
        let Some(issue) = planned else { return Ok(Drawn::default()) };
        let regs = c.regs;
        self.stored.clear();
        let run_all = cx.unrun.run_all();
        let mut saved = false;
        let made = loop {
            match self.stages.prepare(regs, &StageMem { arena: cx.io.arena, images: &*cx.images, sub: cx.io.arena.submission(at.queue, at.submit) }) {
                Ok(p) => break Ok(p),
                Err(e) => {
                    // `--run-all`: a stage word in a range device work wrote. The walk reads the range back (what the recorded work
                    // wrote there) and calls again; when the asks are used up the word reads as the CPU view holds it.
                    let gpu_written = if run_all && e == refusal::STAGE_PREPARE_FAILED { self.stages.last_gpu_written() } else { None };
                    match gpu_written {
                        Some(addr) if !saved => match self.ask_read_back(cx, addr, "desc_words_read_back", cs_refusal::DESC_BLOCK_GPU_WRITTEN) {
                            Some(ask) => break Err(ask),
                            None => {
                                saved = true;
                                self.stages.set_saved_bytes(true);
                            }
                        },
                        _ => {
                            // A draw whose registers write nothing and whose stages' code stores nothing is a metadata draw whatever the
                            // descriptors its stages read are (a block the GPU wrote this frame cannot be read, and no pixel of this
                            // draw depends on it): the same inert draw as below, decided from the code alone.
                            let mem = StageMem { arena: cx.io.arena, images: &*cx.images, sub: cx.io.arena.submission(at.queue, at.submit) };
                            if inert_regs(regs) && matches!(self.stages.code_only(regs, &mem), Ok(stores) if stores.is_empty()) {
                                if saved {
                                    self.stages.set_saved_bytes(false);
                                }
                                self.plan_inert_depth(regs, cx);
                                return Ok(Drawn::default());
                            }
                            break Err(Skip::of(e));
                        }
                    }
                }
            }
        };
        if saved {
            self.stages.set_saved_bytes(false);
        }
        self.stood.extend(self.stages.stand_ins());
        let mut made = made?;
        if run_all {
            // Test-only stand-in: bind an unknown extent to the end of its arena run.
            let _ = cx.images.take_stand_ins();
            global_extent_stand_in(&mut made, cx);
        }
        let pair: &StagePair = prepared.insert(made);
        // Words that were read back in this frame (by this draw's asks or an earlier draw's) are device results read into the CPU view.
        for io in [Some(&pair.vertex), pair.pixel.as_ref()].into_iter().flatten() {
            if let Some(&(base, _)) = io.reads.iter().find(|&&(b, l)| self.read_back.overlaps(b, b + l)) {
                let s = taint::StandIn { name: "desc_words_read_back", hole: cs_refusal::DESC_BLOCK_GPU_WRITTEN, addr: base };
                if !self.stood.iter().any(|t| t.name == s.name) {
                    self.stood.push(s);
                }
            }
        }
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
            // It writes nothing the native frame holds (HTILE only): it draws no pixel, as an empty scissor does. Its
            // depth surface is still the surface the game binds from here on: it is planned now (made, or made again
            // over an image only a read made), so a read of it that comes before the first draw that renders into it
            // finds the depth image and not a second one of the same memory. Planning records no draw; making the image
            // records its first contents (a clear), which cannot sit inside a rendering instance, so one that is open
            // ends first, and only when an image has to be made.
            self.plan_inert_depth(regs, cx);
            return Ok(Drawn::default());
        }
        self.issue(at, c, cx, pair, issue)
    }

    /// The depth surface an inert draw binds, planned (see the comment in `run`): made, or made again over an image only a
    /// read made; a rendering instance that is open ends first, and only when an image has to be made.
    fn plan_inert_depth(&mut self, regs: &Regs, cx: &mut Ctx<'_>) {
        let (zinfo, sinfo) = (targets::ctx(regs, 0x28040), targets::ctx(regs, 0x28044));
        if (zinfo & 3 != 0 || sinfo & 1 != 0) && !cx.images.depth_planned(regs) {
            self.end_group();
            // A refusal here is the later draw's to name: nothing was asked of the surface yet.
            let _ = cx.images.depth_target(&mut cx.io, regs);
        }
    }

    fn issue(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, pair: &StagePair, issue: Issue) -> Result<Drawn, Skip> {
        let regs = c.regs;
        let indexed = issue.indexed();
        let sel = ColorSelect::of(regs, pair.pixel.as_ref().map_or(0, |p| p.mrt_mask));
        let mut notes = match self.check_indirect(at, cx, pair, &issue) {
            Ok(n) => n,
            Err(mut s) => {
                // Best effort: where on screen the draw would have been.
                s.area = targets::decode(regs, sel).ok().and_then(|(t, f)| area_of(regs, &t, &f, sel, indexed));
                return Err(s);
            }
        };
        let instance_slot = match self.instance_slot_run(cx, &issue, pair) {
            Ok(slot) => slot,
            Err(name) => {
                let area = targets::decode(regs, sel).ok().and_then(|(t, f)| area_of(regs, &t, &f, sel, indexed));
                return Err(Skip { area, ..Skip::of(name) });
            }
        };
        // `--run-all`: what the draw took in place of a refusal taints it (before anything is recorded for it).
        for s in std::mem::take(&mut self.stood) {
            cx.unrun.taint_stand_in(s);
        }
        // The shared store is asked by the key of the form the draw needs; a pair the key could not be made for is refused by its name.
        let shared = match if instance_slot.is_some() { pair.key_indirect } else { pair.key } {
            Some(Err(name)) => {
                let area = targets::decode(regs, sel).ok().and_then(|(t, f)| area_of(regs, &t, &f, sel, indexed));
                return Err(Skip { area, ..Skip::of(name) });
            }
            Some(Ok(key)) => Some(key),
            None => None,
        };
        let rt = if instance_slot.is_some() { pair.key_rt_indirect } else { pair.key_rt };
        let key = GraphicsKey { vertex: pair.vertex.code_hash, pixel: pair.pixel.as_ref().map(|p| p.code_hash), instance_slot, key: shared, rt };
        let program = cx.shaders.graphics(&key)?;
        let (tgt, facts) = targets::decode(regs, sel)?;
        match self.draw_checked(at, c, cx, pair, &program, &tgt, &facts, sel, &issue) {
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
            Ok(true) => {
                // The clip volume Vulkan holds only approximately (`drawstate::clip_volume`): drawn, with the named hole.
                if pair.vertex.clip_info.is_none() && super::drawstate::clip_approximated(targets::ctx(regs, 0x28810)) {
                    notes.push(super::drawstate::refusal::CLIP_PLANES_DIFFER);
                }
                // The depth bias of the two faces, when Vulkan's one state is the front face's (`drawstate::depth_bias`).
                if super::drawstate::depth_bias(regs, targets::ctx(regs, 0x28814), false, tgt.depth.map(|d| d.format)).is_ok_and(|b| b.2) {
                    notes.push(super::drawstate::refusal::DEPTH_BIAS_FACES);
                }
                Ok(Drawn { area: if notes.is_empty() { None } else { area_of(regs, &tgt, &facts, sel, indexed) }, notes })
            }
        }
    }

    /// Records the draw. Ok(true): drawn; Ok(false): nothing of it is inside the scissor.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(feature = "loop-watchdog"), allow(unused_variables))]
    fn draw_checked(
        &mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, pair: &StagePair, program: &GraphicsProgram, tgt: &Targets, facts: &DsFacts,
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
        // Untyped colour outputs (`MRT_SPLIT`): the attachment of each is mapped to the Location of its target's class.
        let locations = match pair.pixel.as_ref() {
            Some(p) if p.mrt_split != 0 => {
                self.dev.locations_ok(p.mrt_count)?;
                Some(attachment_locations(p, tgt)?)
            }
            _ => None,
        };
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
                    Item::ImageTable { res, .. } => {
                        for t in io.table(res)? {
                            let key = UseKey::Texture(t);
                            if !needs.contains(&key) {
                                needs.push(key);
                            }
                        }
                    }
                    Item::Sampler { res, .. } | Item::CompareSampler { res, .. } => {
                        io.sampler(res)?;
                    }
                    Item::StorageImage { res, .. } => needs.push(UseKey::StorageTexture(io.storage_texture(res)?)),
                    Item::Sgpr { .. } => {}
                    #[cfg(feature = "loop-watchdog")]
                    Item::Watchdog { .. } => {}
                }
            }
        }
        // A stage with a loop writes its watchdog slot: the buffer is zeroed once, before any rendering instance
        // that uses it (a fill cannot be recorded inside one).
        #[cfg(feature = "loop-watchdog")]
        let slots_needed = v_items.iter().chain(&p_items).filter(|i| matches!(i, Item::Watchdog { .. })).count();
        #[cfg(feature = "loop-watchdog")]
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
        let uses = issue.uses();
        // Pages the CPU rewrote between reads: this submission's version goes on the device before the draw reads them. A
        // write cannot be recorded inside a rendering instance: an open one ends first, and only when a page changes.
        // (No submission number: no page has a version, so there is nothing to swap; the walk is skipped.)
        if let Some(sub) = cx.io.arena.submission(at.queue, at.submit) {
            let mut ranges: Vec<GuestRange> = Vec::new();
            for (io, items) in [(Some(&pair.vertex), &v_items), (pair.pixel.as_ref(), &p_items)] {
                let Some(io) = io else { continue };
                for item in items {
                    if let Item::Buffer { res, .. } = *item {
                        if !io.is_written(res) {
                            ranges.push(io.buffer(res)?.0);
                        }
                    }
                }
            }
            match issue {
                Issue::Auto(_) => {}
                Issue::Indexed { index, .. } => ranges.push(index.range),
                Issue::Indirect { args, index, .. } => {
                    ranges.push(args.range);
                    ranges.extend(index.iter().map(|(_, p)| p.range));
                }
            }
            let mut pages: Vec<(u64, u32)> = Vec::new();
            for r in ranges.into_iter().filter(|r| r.len > 0) {
                pages.extend(super::guest::rewrote_pages(cx.io.arena, &[], Some(sub), r).unwrap_or_default());
            }
            pages.sort_unstable();
            pages.dedup();
            if super::guest::swaps_needed(cx.io.arena, &pages) {
                self.end_group();
                super::guest::swap_pages(cx.io.arena, cx.io.rec, sub, &pages)?;
            }
        }
        // The rendering instance goes on only when the targets are the same and every use is already declared
        // (a barrier or an upload cannot be recorded inside it). An index range or argument records not yet declared
        // may be declared inside it when the recorder says no barrier is owed for them.
        let cb = cx.io.rec.cmd();
        let same = self.group.as_ref().is_some_and(|g| {
            g.cb == cb
                && g.targets == *tgt
                // A group that samples its own depth target keeps the depth attachment read-only: a draw that writes
                // depth or stencil opens its own.
                && !(!g.depth_read.is_empty() && (facts.z_write || facts.s_write))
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
        let reads = reads::reads_of(&state, tgt, sel);
        let (over, rect) = (reads::overwrites_of(&state, tgt, sel, &reads), reads::rect_of(&state));
        self.refuse_old_reads(cx, regs, &reads, rect)?;
        // `--run-all`: the image store's stand-ins this draw's fetches made are reasons it is tainted.
        if cx.unrun.run_all() {
            for (kind, addr) in cx.images.take_stand_ins() {
                cx.unrun.taint_note(&kind, addr, &[]);
            }
        }
        // Reads that follow a skipped writer (after the checks above, so those keep their names): the draw refuses.
        check_unrun_reads(cx, pair, [&v_items, &p_items], issue)?;
        {
            let count = tgt.color_count();
            let g = self.group.as_mut().expect("a group is open");
            if locations.as_deref() != g.locations.as_deref() {
                let map: Vec<u32> = locations.clone().unwrap_or_else(|| (0..count as u32).collect());
                self.dev.set_attachment_locations(cb, &map);
                g.locations = locations;
            }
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
            if let Some(at) = io.clip_info {
                *data.get_mut(at).ok_or(refusal::BINDING_MISMATCH)? = super::drawstate::clip_plane_bits(targets::ctx(regs, 0x28810));
            }
            if let Some(at) = io.presence_at {
                *data.get_mut(at).ok_or(refusal::BINDING_MISMATCH)? = pair.presence;
            }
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
                        put_image_class(io, res, &t, &mut data)?;
                        let (_, s) = group.textures.iter().find(|(k, _)| *k == t).ok_or(refusal::BINDING_MISMATCH)?;
                        // A plane of a depth or stencil image is in DEPTH_STENCIL_READ_ONLY_OPTIMAL when read (`barrier.rs`
                        // `layout_of`), as the draw's own read-only depth target is: the descriptor names that layout.
                        let depth_image = s.image_aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
                        stage_writes.push(if group.depth_read.contains(&t) || depth_image { DescWrite::DepthRead { binding, view: s.view } } else { DescWrite::Image { binding, view: s.view } });
                    }
                    Item::ImageTable { binding, res } => {
                        // Every entry, its view and the layout the entry's image is read in.
                        let mut views = Vec::new();
                        for t in io.table(res)? {
                            let (_, s) = group.textures.iter().find(|(k, _)| *k == t).ok_or(refusal::BINDING_MISMATCH)?;
                            let depth_image = s.image_aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
                            views.push((s.view, group.depth_read.contains(&t) || depth_image));
                        }
                        // The array is `IMAGE_TABLE_LEN` descriptors wide and every one is statically used: the entries past the
                        // table's own are null descriptors (the device enables `nullDescriptor`), never read by the shader.
                        views.resize(tr::IMAGE_TABLE_LEN as usize, (vk::ImageView::null(), false));
                        stage_writes.push(DescWrite::ImageTable { binding, views });
                    }
                    Item::Sampler { binding, res } => {
                        let s = (io.sampler(res)?, io.uses_of(res));
                        let (_, smp) = group.samplers.iter().find(|(k, _)| *k == (s, false)).ok_or(refusal::BINDING_MISMATCH)?;
                        stage_writes.push(DescWrite::Sampler { binding, sampler: *smp });
                    }
                    Item::CompareSampler { binding, res } => {
                        let s = (io.sampler(res)?, io.uses_of(res));
                        let (_, smp) = group.samplers.iter().find(|(k, _)| *k == (s, true)).ok_or(refusal::BINDING_MISMATCH)?;
                        stage_writes.push(DescWrite::Sampler { binding, sampler: *smp });
                    }
                    Item::StorageImage { binding, res } => {
                        let t = io.storage_texture(res)?;
                        put_image_class(io, res, &t, &mut data)?;
                        let (_, s) = group.storage.iter().find(|(k, _)| *k == t).ok_or(refusal::BINDING_MISMATCH)?;
                        stage_writes.push(DescWrite::StorageImage { binding, view: s.view });
                    }
                    #[cfg(feature = "loop-watchdog")]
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
        // A program with more descriptors than a push set holds (an image table is 64) has an ordinary set layout: its set is
        // allocated for the draw, written and bound; the sets of a frame are all freed when the next frame starts.
        if program.push {
            self.dev.push_descriptors(cb, program.pipeline_layout, &writes);
        } else {
            self.dev.bind_set(cb, program.pipeline_layout, program.set_layout, &writes)?;
        }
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
        let first = first_instance_of(issue, pair);
        match issue {
            Issue::Auto(vertices) if first != 0 => self.dev.draw_first(cb, *vertices, c.num_instances, first),
            Issue::Indexed { count, .. } if first != 0 => self.dev.draw_indexed_first(cb, *count, c.num_instances, first),
            Issue::Auto(vertices) => self.dev.draw(cb, *vertices, c.num_instances),
            Issue::Indexed { count, .. } => self.dev.draw_indexed(cb, *count, c.num_instances),
            Issue::Indirect { indexed: true, args, count, stride, .. } => self.dev.draw_indexed_indirect(cb, args.buf.buffer, args.buf.offset, *count, *stride),
            Issue::Indirect { indexed: false, args, count, stride, .. } => self.dev.draw_indirect(cb, args.buf.buffer, args.buf.offset, *count, *stride),
        }
        // The draw is recorded: only now do its targets count as written (a draw refused above wrote nothing).
        let group = self.group.as_ref().expect("a group is open");
        for (i, color) in group.colors.iter().enumerate() {
            if let Some(s) = color.filter(|_| sel.mask(i) != 0) {
                let layers = super::images::color_target_spec(regs, i as u32).map_or((0, 1), |t| (t.slice, t.slice_count));
                cx.images.mark_written_layers(s.base, layers);
            }
        }
        if let Some(d) = group.depth.filter(|_| facts.z_write || facts.s_write || facts.clear_z || facts.clear_s) {
            let layers = super::images::depth_target_spec(regs).map_or((0, 1), |t| (t.slice, t.slice_count));
            cx.images.mark_written_layers(d.base, layers);
        }
        for item in &p_items {
            if let Item::StorageImage { res, .. } = *item {
                if let Some(io) = pair.pixel.as_ref() {
                    let t = io.storage_texture(res)?;
                    if let Some((_, s)) = group.storage.iter().find(|(k, _)| *k == t) {
                        cx.images.mark_written_levels(s.base, 0, 0, super::images::texture_layers(&t));
                    }
                }
            }
        }
        // Only `refuse_old_reads` reads what this notes: a replay's.
        if cx.unrun.is_replay() {
            self.note_overwrites(regs, &over, rect);
            // `--run-all`: a draw that ran on data nothing proved. What it wrote is tainted for every later reader, as the
            // book keeps what a skipped draw would have written (the same ranges and surfaces, from the same registers).
            if cx.unrun.tainted_now() {
                let mut unknown = None;
                note_stage_writes(&pair.vertex, cx, &mut unknown);
                if let Some(px) = &pair.pixel {
                    note_stage_writes(px, cx, &mut unknown);
                }
                note_target_writes(regs, cx, &mut unknown, rect_to_taint(rect));
                if let Some(why) = unknown {
                    cx.unrun.raise(why);
                }
            }
        }
        Ok(true)
    }

    /// A draw that reads the old contents of a target (see `reads`) whose frame-start contents the save does not prove
    /// names those holes (each once per frame, with the surface's whole area) and is refused, unless this frame's
    /// recorded draws already overwrote the draw's scissor of that plane of the surface. A draw that only overwrites
    /// names nothing.
    fn refuse_old_reads(&mut self, cx: &mut Ctx<'_>, regs: &Regs, reads: &reads::Reads, rect: reads::Rect) -> Result<(), &'static str> {
        // The frame-start contents the save does not prove exist only in a replay.
        if !cx.unrun.is_replay() || !reads.any() {
            return Ok(());
        }
        let group = self.group.as_ref().expect("a group is open");
        let mut refused = false;
        let mut refused_bases: Vec<u64> = Vec::new();
        let mut name = |cx: &mut Ctx<'_>, base: u64, names: &[String]| {
            for n in names {
                if self.named.insert((base, n.clone())) {
                    let area = cx.images.start_holes(base).into_iter().find(|h| &h.name == n).and_then(|h| h.area);
                    cx.io.holes.hole(Hole { name: n.clone(), addr: base, at: None, area, detail: None });
                }
            }
        };
        for (i, why) in reads.color.iter().enumerate() {
            let (Some(_), Some(Some(s))) = (why, group.colors.get(i)) else { continue };
            let names: Vec<String> = cx.images.start_holes(s.base).into_iter().map(|h| h.name).collect();
            if names.is_empty() || self.wrote.covers(s.base, reads::Plane::Color, reads::view_word(regs, reads::Plane::Color, i as u32), rect) {
                continue;
            }
            refused = true;
            refused_bases.push(s.base);
            name(cx, s.base, &names);
        }
        if let Some(d) = &group.depth {
            let all: Vec<String> = cx.images.start_holes(d.base).into_iter().map(|h| h.name).collect();
            for (why, plane) in [(reads.depth, reads::Plane::Depth), (reads.stencil, reads::Plane::Stencil)] {
                let names = reads::plane_names(all.clone(), plane == reads::Plane::Stencil);
                if why.is_none() || names.is_empty() || self.wrote.covers(d.base, plane, reads::view_word(regs, plane, 0), rect) {
                    continue;
                }
                refused = true;
                refused_bases.push(d.base);
                name(cx, d.base, &names);
            }
        }
        if !refused {
            return Ok(());
        }
        // `--run-all`: the draw runs on the old contents the arena holds (the surface's hole pattern) and is tainted. The
        // holes are named all the same.
        if cx.unrun.run_all() {
            for base in refused_bases {
                cx.unrun.taint_note(refusal::TARGET_READ, base, &[]);
            }
            return Ok(());
        }
        Err(refusal::TARGET_READ)
    }

    /// The draw was recorded: the planes it wrote without reading their old contents are overwritten over its scissor
    /// (what a later reading draw of the same surface and view may rely on).
    fn note_overwrites(&mut self, regs: &Regs, over: &reads::Overwrites, rect: reads::Rect) {
        let Some(group) = self.group.as_ref() else { return };
        for (i, s) in group.colors.iter().enumerate() {
            if let (Some(s), true) = (s, over.color[i]) {
                self.wrote.add(s.base, reads::Plane::Color, reads::view_word(regs, reads::Plane::Color, i as u32), rect);
            }
        }
        if let Some(d) = &group.depth {
            for (on, plane) in [(over.depth, reads::Plane::Depth), (over.stencil, reads::Plane::Stencil)] {
                if on {
                    self.wrote.add(d.base, plane, reads::view_word(regs, plane, 0), rect);
                }
            }
        }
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
        let mut grown = cx.images.grown();
        let mut g = Group { cb, targets: *tgt, colors, depth, textures: Vec::new(), depth_read: Vec::new(), storage: Vec::new(), samplers: Vec::new(), buffers: Vec::new(), declared: Vec::new(), index: None, locations: None };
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
                        bind_texture(cx, &mut g, &mut grown, facts, pair, v_items, p_items, t, ImageUses::default())?;
                    }
                    Item::ImageTable { res, .. } => {
                        // Every entry of the array, each as a plain texture of the draw, with what the table's own
                        // instructions do with an entry added to what the stages do with the same T#.
                        let uses = io.image_uses_of(res);
                        for t in io.table(res)? {
                            bind_texture(cx, &mut g, &mut grown, facts, pair, v_items, p_items, t, uses)?;
                        }
                    }
                    Item::Sampler { res, .. } | Item::CompareSampler { res, .. } => {
                        let compare = matches!(*item, Item::CompareSampler { .. });
                        let s = (io.sampler(res)?, io.uses_of(res));
                        if g.samplers.iter().any(|(k, _)| *k == (s, compare)) {
                            continue;
                        }
                        let smp = cx.images.sampler_compare(&s.0, compare, s.1)?;
                        g.samplers.push(((s, compare), smp));
                    }
                    Item::Sgpr { .. } | Item::StorageImage { .. } => {}
                    #[cfg(feature = "loop-watchdog")]
                    Item::Watchdog { .. } => {}
                }
            }
        }
        // Vulkan Sampling: a Dref instruction on a depth/stencil format needs "VK_IMAGE_ASPECT_DEPTH_BIT".
        // VUID-vkCmdDraw-None-06479: "the image view's format features must contain
        // VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT".
        for io in [Some(&pair.vertex), pair.pixel.as_ref()].into_iter().flatten() {
            for &(img, smp) in &io.compare_pairs {
                if !io.bindings.iter().any(|b| b.kind == BindingKind::CompareSampler(smp)) {
                    continue;
                }
                let t = io.texture(img)?;
                let (_, surface) = g.textures.iter().find(|(k, _)| *k == t).ok_or(refusal::COMPARE_SAMPLER)?;
                if !compare_view_type(t[3] >> 28) {
                    return Err(refusal::COMPARE_SAMPLER_NOT_DEPTH);
                }
                if surface.aspect != vk::ImageAspectFlags::DEPTH {
                    // A colour view: Vulkan (textures.adoc, depth comparison) makes a Dref invalid only on a depth/stencil view without the
                    // depth aspect; a colour format that has SAMPLED_IMAGE_DEPTH_COMPARISON takes it, one that has not is the named hole.
                    if !cx.images.depth_compare_format(surface.format) {
                        return Err(refusal::COMPARE_ON_COLOR_FORMAT);
                    }
                } else if !cx.images.depth_compare_format(surface.format) {
                    return Err(refusal::COMPARE_SAMPLER_FORMAT);
                }
                // Vulkan Sampling: opaque black with a non-identity component mapping produces poison.
                // RDNA2 ISA Tables 45/46: DST_SEL identity is XYZW, S# border type 1 is opaque black.
                let sampler = io.sampler(smp)?;
                if (t[3] & 7) != 4 || (sampler[3] >> 30 == 1 && t[3] & 0xfff != 0xfac) {
                    return Err(refusal::COMPARE_SAMPLER_SWIZZLE);
                }
            }
        }
        // Uses, before the rendering begins.
        for n in needs {
            match *n {
                UseKey::Buffer { base, len, write } => {
                    if let Some((_, b)) = g.buffers.iter().find(|(k, _)| *k == (base, len)) {
                        cx.io.rec.buffer_use(*b, if write { Use::Write } else { Use::Read });
                        if write {
                            cx.images.memory_written(GuestRange { base, len });
                        }
                    }
                }
                UseKey::Texture(t) => {
                    // A depth-read texture is the depth attachment's image: its one use is the `Use::Depth` below, which
                    // already leaves it in DEPTH_STENCIL_READ_ONLY_OPTIMAL; a `Use::Read` would add a conflicting change.
                    if let Some((_, s)) = g.textures.iter().find(|(k, _)| *k == t).filter(|_| !g.depth_read.contains(&t)) {
                        cx.io.rec.image_use(s.image, s.image_aspect, Use::Read);
                    }
                }
                // The draw's own ranges are in `uses`.
                UseKey::Index { .. } | UseKey::Args { .. } => {}
                UseKey::StorageTexture(t) => {
                    if let Some((_, s)) = g.storage.iter().find(|(k, _)| *k == t) {
                        cx.io.rec.image_use(s.image, s.image_aspect, Use::Write);
                    }
                }
                #[cfg(feature = "loop-watchdog")]
                UseKey::Watchdog => {
                    if let Some(buffer) = self.wd.buffer {
                        cx.io.rec.buffer_use(BufRef { buffer, offset: 0, len: WATCHDOG_SLOTS * WATCHDOG_SLOT_BYTES }, Use::Write);
                    }
                }
            }
            g.declared.push(*n);
        }
        for (k, b, u) in uses {
            cx.io.rec.buffer_use(*b, *u);
            g.declared.push(*k);
        }
        for s in g.colors.iter().flatten() {
            cx.io.rec.image_use(s.image, s.image_aspect, Use::Color);
        }
        if let Some(d) = &g.depth {
            cx.io.rec.image_use(d.image, d.image_aspect, Use::Depth { write: facts.z_write || facts.s_write });
        }
        let views = PassViews {
            area: tgt.area().ok_or(targets::refusal::NO_TARGET)?,
            colors: g.colors.iter().map(|s| s.map(|s| s.view)).collect(),
            depth: match (&g.depth, tgt.depth) {
                (Some(s), Some(d)) => Some((s.view, d.has_depth, d.has_stencil)),
                _ => None,
            },
            depth_read_only: !g.depth_read.is_empty(),
        };
        self.dev.begin_rendering(cb, &views);
        self.group = Some(g);
        Ok(())
    }
}

/// The class of a bound T# for a class-agnostic image: its format's number class (`compute::num_class`), as the info block
/// word the shader's switch reads (0 float, 1 sint, 2 uint). Per draw: one dword written per class-agnostic image.
fn put_image_class(io: &StageIo, res: usize, raw: &[u32; 8], data: &mut [u32]) -> Result<(), &'static str> {
    if io.class_agnostic.binary_search(&res).is_ok() {
        let at = io.res_info + tr::RES_INFO_DWORDS as usize * res + tr::IMAGE_CLASS_INFO as usize;
        *data.get_mut(at).ok_or(refusal::BINDING_MISMATCH)? = super::compute::num_class(Tsharp::decode(raw).format).code();
    }
    Ok(())
}

/// The most a stand-in extent covers: what a storage buffer binding may hold at least (Vulkan `maxStorageBufferRange` is
/// at least 2^27).
const STAND_IN_EXTENT_MAX: u64 = 1 << 27;

/// `--run-all` stand-in `global_extent_to_run_end`: a buffer whose extent the code does not bound (`Resolved::Global` with no
/// extent) is bound from its base to the end of the arena run that holds it (at most `STAND_IN_EXTENT_MAX`), where the strict
/// path refuses `buffer_unbounded:global_extent_unknown`. The draw is tainted by the stand-in and the refusal's name.
fn global_extent_stand_in(pair: &mut StagePair, cx: &mut Ctx<'_>) {
    let mut found: Vec<u64> = Vec::new();
    for io in std::iter::once(&mut pair.vertex).chain(pair.pixel.as_mut()) {
        for r in io.resources.iter_mut() {
            let Resolved::Global(base, extent @ None) = r else { continue };
            // The longest range from the base the arena places in one buffer (a range grows by dwords; the run is contiguous).
            let (mut lo, mut hi) = (0u64, STAND_IN_EXTENT_MAX / 4);
            while lo < hi {
                let mid = (lo + hi).div_ceil(2);
                if cx.io.arena.locate(GuestRange { base: *base, len: mid * 4 }).is_ok() {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            if lo > 0 {
                *extent = Some(lo * 4);
                found.push(*base);
            }
        }
    }
    for base in found {
        cx.unrun.taint_note("stand_in:global_extent_to_run_end", base, &[]);
        cx.unrun.taint_note(refusal::BUFFER_UNBOUNDED_GLOBAL, base, &[]);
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
        // A command asked for ranges is called again: what it asked and took stays with it.
        if self.asking != Some(*at) {
            self.asking = Some(*at);
            self.asked.clear();
            self.stood.clear();
            self.wants.clear();
        }
        let mut prepared = None;
        cx.unrun.taint_begin();
        match self.run(at, c, cx, &mut prepared) {
            Ok(d) => {
                // (`--run-all`: it ran; with a reason found it is tainted.)
                cx.unrun.taint_finish(at.seq);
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
                // What was found for it as tainted is dropped: it does not run (the survey names its reasons).
                cx.unrun.taint_discard();
                // Asking names no hole for this call: the walk calls again once the range is in the CPU view.
                if s.name == refusal::READ_BACK_ASKED {
                    return Verdict::Skip(s.name);
                }
                // The stages the refusal's notes and the replay report need (prepared here once, as the notes did).
                let fresh;
                // (The stages' own refusal, when they did not prepare: a reason of its own for the report.)
                let mut prepare_err = None;
                let pair = match prepared.as_ref() {
                    Some(p) => Some(p),
                    None if s.name == refusal::STAGE_PREPARE_FAILED => {
                        prepare_err = Some(s.name);
                        None
                    }
                    None => match self.stages.prepare(c.regs, &StageMem { arena: cx.io.arena, images: &*cx.images, sub: cx.io.arena.submission(at.queue, at.submit) }) {
                        Ok(p) => {
                            fresh = p;
                            Some(&fresh)
                        }
                        Err(e) => {
                            prepare_err = Some(e);
                            None
                        }
                    },
                };
                // Report only, before this command's own unknown writes are booked: every other reason it fails for.
                let reasons = cx.unrun.is_replay().then(|| self.survey(at, c, cx, pair, prepare_err, s.name));
                // (No stages: they were just tried, so the notes need not try again.)
                self.note_skipped_writes(at, c, cx, pair, if pair.is_none() { refusal::STAGE_PREPARE_FAILED } else { s.name }, area_to_taint(s.area));
                for base in std::mem::take(&mut self.stored) {
                    cx.images.refused_write(base);
                }
                // A stage that did not prepare names its cause (`stage_prepare_failed:<detail>`); the verdict keeps the name.
                let mut h = match self.stages.last_refusal() {
                    Some(d) if s.name == refusal::STAGE_PREPARE_FAILED => Hole::new(format!("{}:{d}", s.name), c.at),
                    _ => Hole::new(s.name, c.at),
                };
                h.at = Some(*at);
                h.area = s.area;
                cx.io.holes.hole(h);
                if let Some(r) = reasons {
                    cx.io.holes.also(r);
                }
                match s.detail {
                    Some(d) => Verdict::SkipDetail(s.name, d),
                    None => Verdict::Skip(s.name),
                }
            }
        }
    }

    fn take_wants(&mut self) -> Vec<GuestRange> {
        std::mem::take(&mut self.wants)
    }

    fn close(&mut self, _cx: &mut Ctx<'_>) {
        self.end_group();
        // Command buffer state is undefined when recording begins again (Vulkan spec, vkBeginCommandBuffer), and the
        // recorder begins the same handle after each submit: the emitted state of before the close proves nothing.
        self.last = None;
    }

    fn begin_frame(&mut self) {
        self.end_group();
        self.last = None;
        self.read_back = Default::default();
        self.named.clear();
        self.wrote.clear();
        self.dev.begin_frame();
        self.stages.begin_frame();
    }

    /// Reads the frame's watchdog slots back once. A slot whose first dword is not 0 holds a stopped loop: the
    /// translation counts each stopped invocation there and stores its program address (`LOOP_LIMIT`'s record).
    /// The draw itself already returned `Done`: a tripped loop is done with a loud hole, so a draw counted done is not
    /// a proof that its output is right.
    #[cfg_attr(not(feature = "loop-watchdog"), allow(unused_variables))]
    fn frame_end(&mut self, cx: &mut Ctx<'_>) {
        self.end_group();
        #[cfg(feature = "loop-watchdog")]
        self.read_watchdog(cx);
    }
}

#[cfg(feature = "loop-watchdog")]
impl DrawLane {
    fn read_watchdog(&mut self, cx: &mut Ctx<'_>) {
        let Some(buffer) = self.wd.buffer.filter(|_| !self.wd.slots.is_empty()) else { return };
        let mut bytes = vec![0u8; self.wd.slots.len() * WATCHDOG_SLOT_BYTES as usize];
        if cx.io.rec.read_back(BufRef { buffer, offset: 0, len: bytes.len() as u64 }, &mut bytes).is_err() {
            cx.io.holes.hole(Hole::new(LOOP_WATCHDOG_UNREAD, 0));
            return;
        }
        for (at, slot) in self.wd.slots.iter().zip(bytes.chunks_exact(WATCHDOG_SLOT_BYTES as usize)) {
            let word = |i: usize| u32::from_le_bytes([slot[4 * i], slot[4 * i + 1], slot[4 * i + 2], slot[4 * i + 3]]);
            if word(0) != 0 {
                cx.io.holes.hole(Hole { name: LOOP_WATCHDOG_STOPPED.to_string(), addr: word(1) as u64 | (word(2) as u64) << 32, at: Some(*at), area: None, detail: None });
            }
        }
    }
}

pub mod reads;
mod survey;
#[cfg(test)]
mod tests;
