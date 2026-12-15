//! M1 lane B: the draw consumer of the native replay (`issue::seam::DrawConsumer`).
//!
//! At each draw the walk hands over the register file. This lane
//! 1. prepares the draw's two stages from the registers (`stagedecode::NativeStages`: the stage's code hash, its
//!    descriptors decoded through the arena, its SGPR data) and looks the pair
//!    up in the shader store (`ShaderStore::graphics`; a miss is the hole `store_miss`);
//! 2. decodes the targets (`targets.rs`) and the pipeline state from the registers, through the code the native part
//!    uses (`emit::State::from_facts`, `RasterRegs::facts`, `DsRegs::facts`, `viewport_of`, `scissor_of`, the native
//!    tables of `native_pass::tables`);
//! 3. keeps one rendering instance open for consecutive draws whose targets and raster area fit the pass and ends it in
//!    [`DrawConsumer::close`];
//! 4. resolves vertex and constant buffers through the arena, textures and samplers through the image store, writes
//!    the descriptors and the SGPR data block, and records the draw;
//! 5. checks colour LOAD over the entire render area of every bound layer before opening a pass. The first draw can
//!    preserve proved colour values. Depth and stencil reads use their scissor ledger.
//!
//! Strict: a draw this lane cannot prove is skipped and named (`Verdict::Skip(name)` and a hole with the draw's
//! address and screen area), never drawn with a guessed value. Drawn forms: DRAW_INDEX_AUTO, DRAW_INDEX_OFFSET_2 and
//! DRAW_INDEX_2 (16 and 32-bit indices from the arena; one instance count, NUM_INSTANCES, for every direct draw),
//! DRAW_INDEX_INDIRECT, DRAW_INDEX_INDIRECT_MULTI, DRAW_INDIRECT and DRAW_INDIRECT_MULTI,
//! with a count word or without (`vkCmdDraw(Indexed)Indirect` and `vkCmdDraw(Indexed)IndirectCount`, from the engine's indirect
//! ring: an args job of the resolver kernel copies the argument records there and checks Vulkan's rules on the device, so no
//! record word is ever read on the CPU). The other form (DRAW_INDEX_MULTI_AUTO) refuses by name.
//!
//! An indirect draw reads memory the walk's skipped commands may have written (the culls and copies write the argument
//! records and the culled index buffers): the walk's [`Unrun`](super::issue::seam::Unrun) book says whether any
//! skipped command may have; if so the draw refuses by name (`indirect_args_unrun_writer`, `index_unrun_writer`).
//!
//! The Vulkan calls sit behind [`DrawDevice`], the stage preparation behind [`Stages`]: tests drive the lane with
//! fakes of both and of the seam's traits. [`VkDraw`] and `stagedecode::NativeStages` are the real ones.
//!
//! What this lane needs from the others (checked at the draw, refused by name when it does not hold):
//! * Lane A: `Recorder::image_use` leaves a surface in the layout of its use (`barrier::layout_of`: a sampled image in
//!   SHADER_READ_ONLY_OPTIMAL; [`sampled_layout`] names the descriptor's); `Recorder::buffer_use` is declared before the rendering begins (this
//!   lane does); the arena buffers have STORAGE_BUFFER usage. The replay brings Vulkan up with
//!   `direct::device::enable_tool()` called first (the shader-object device), and the frame's blocks are mapped in
//!   the process while a draw is prepared (the shader objects' headers are found there, as `census.rs` does).
//! * Lane F: the pair's stages are translations of the stages this draw prepares (the descriptor binding numbers of
//!   the stored objects are the translation's); `GraphicsProgram::set_layout` is a push-descriptor layout and its
//!   `pipeline_layout` has the 8-byte SGPR push range when a stage uses it; every resource the translation binds is
//!   named in `GraphicsProgram::bindings` (checked: `store_bindings_differ`).
//! * Lane D: `texture`, `color_target` and `depth_target` return views of the kind the translation declares.

#![allow(dead_code)]

use super::prtpics::policy::{Off as PicturesOff, Policy as PicturePolicy};
use super::compute::{At, BindKind, GuestRange, Verdict, refusal as cs_refusal};
use super::coverproof::{self, StageCover};
#[cfg(feature = "loop-watchdog")]
use super::compute::{LOOP_WATCHDOG_STOPPED, LOOP_WATCHDOG_UNREAD, WATCHDOG_SLOT_BYTES, WATCHDOG_SLOTS};
use super::forms::{self, FormKey, FormRequest};
use super::issue::taint;
use super::issue::seam::{Area, BookRef, BufRef, Ctx, DrawConsumer, GfxStage, GraphicsKey, GraphicsProgram, Hole, ImageStore, ImageUse, ImageUses, Io, LevelReach, Recorder, RefillUse, Surface, Unrun, UnrunBook, Use, ViewForm, hole};
use super::reader::CommandCtx;
use super::regs::{Regs, Space};
use super::resolve::{self, GpuRes, Job};
use super::issue::barrier::{ClearEvidence, Held as DepthPattern, Subresources};
use super::targets::{self, ColorLoad, ColorSelect, DepthForm, DepthLoad, PassViews, Targets};
use std::collections::BTreeSet;
use std::sync::Arc;
use crate::gpu::native_pass::direct::device::Capabilities;
use crate::gpu::native_pass::direct::part::{
    BiasUnit, DsFacts, EmitState, EmitViewport as Viewport, RasterEmission, RasterFacts, Seven, StencilWords, scissor_of, POINT_SIZE_ONE,
};
use crate::gpu::native_pass::direct::shaders::GraphicsShaders;
use crate::gpu::native_pass::{rres_sampler::{self, SampleUses}, tables};
use crate::gpu::desc::Tsharp;
use crate::gpu::desc::Resolved;
use crate::gpu::shaders::Translated;
use crate::hle::libs::agc_cmd::op;
use ash::vk;
use rdna::translate::fmtplan::Form;
use rdna::translate::{self as tr, BindingKind};

pub mod indirect_trace;
pub(super) mod overlay_trace;
mod writer_spans;
pub(super) mod alias_draw;
mod dbforms;
mod dbcopy;
pub(crate) mod native_alternatives;
pub(crate) mod primitive_conversion;
pub(crate) mod output_conversion;
mod reshape_reprepare;
mod prtscratch;
use prtscratch::ScratchRun;
use targets::depth_block;
mod indexform;
use indexform::{IndexForm, IndexRewrite};
pub(crate) mod lookup_guard;

/// Refusal names of the draw lane (stable: holes-<i>.txt is matched by them). The target names are in
/// `targets::refusal`, the store's and the image store's are theirs.
pub mod refusal {
    pub const DRAW_OPCODE_UNSUPPORTED: &str = "draw_opcode_unsupported";
    pub const DRAW_PREDICATED: &str = "draw_predicated_unproven";
    /// A draw on a queue whose NUM_INSTANCES was never set (by its packet or SET_UCONFIG_REG_INDEX index 3, or by a saved frame's seed): PAL's
    /// NUM_INSTANCES packet carries only a 32-bit count and no source gives the value the hardware holds before the first one, so the old core's start
    /// value 1 is not used. Cost: one bool test per draw.
    pub const NUM_INSTANCES_UNSET: &str = "num_instances_unset";
    /// A live engine: the batch the draw records into closed while its image uses were declared (another queue's image had to be
    /// waited for), twice running. Vulkan (`vkEndCommandBuffer`): nothing is recorded into an ended command buffer.
    pub const DRAW_BATCH_SPLIT: &str = "draw_batch_split";
    /// A live engine: the queue could not give a command buffer for the draw (its ring stayed full, or the device is lost).
    pub const DRAW_NO_COMMAND_BUFFER: &str = "draw_no_command_buffer";
    pub const DRAW_INSTANCES: &str = "draw_instances_unsupported";
    pub const STAGE_PREPARE_FAILED: &str = "stage_prepare_failed";
    /// A stage address whose code hashed to another value in an earlier frame of the session: the registration the
    /// store's pair was built with is no longer proven for it.
    pub const STAGE_CODE_CHANGED: &str = "stage_code_changed";
    pub const PRIMITIVE_UNSUPPORTED: &str = "primitive_unsupported";
    /// A rect list needs the geometry stage the store pair does not carry.
    pub const RECT_LIST: &str = "rect_list_unsupported";
    /// A scanning index form (a line loop or a rectangle list with the primitive restart, over a long range or over the records of an indirect draw)
    /// whose rewritten indices would take more than `indexform::MAX_SCAN_OUT_ELEMS` (2^28, 1 GiB of the args ring): an indirect draw's records are written
    /// by the GPU, so each gets an output region for its longest possible range (the whole bound range), `count` regions in all. No length of one range
    /// is a cap: the scan has none.
    pub const INDEX_SCAN_OVER_BUDGET: &str = "index_scan_over_budget";
    /// The source range of an index rewrite has no device address.
    pub const INDEX_REWRITE_SOURCE: &str = "index_rewrite_source_unmapped";
    /// An index rewrite under WhatIf (the table probes bind their own index ranges and know no rewrite).
    pub const INDEX_REWRITE_WHAT_IF: &str = "index_rewrite_what_if_unmodeled";
    /// A rect-list draw on a device that does not offer the geometry stage (`Capabilities::geometry_shader`).
    pub const RECT_LIST_GEOMETRY: &str = "rect_list_geometry_unoffered";
    /// A rect-list draw under WhatIf (the table probes bind their own shaders and know no geometry stage).
    pub const RECT_LIST_WHAT_IF: &str = "rect_list_what_if_unmodeled";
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
            K::TexelBuffer(_) => "binding_kind_unsupported:texel_buffer",
            K::SgprData | K::SgprUniform | K::Buffer(_) | K::Image(_) | K::Sampler(_) | K::CompareSampler(_) | K::Watchdog => BINDING_KIND,
        }
    }
    pub const COMPARE_SAMPLER: &str = "compare_sampler_unsupported";
    pub const COMPARE_SAMPLER_NOT_DEPTH: &str = "compare_sampler_not_depth";
    pub const COMPARE_SAMPLER_FORMAT: &str = "compare_sampler_depth_format_unsupported";
    pub const COMPARE_SAMPLER_SWIZZLE: &str = "compare_sampler_swizzle_unsupported";
    /// An opaque black S# is used with an image whose T# the device reads (or the S# is read by the device and an image needs a border
    /// mapping): the sampler object the view needs cannot be chosen on the CPU.
    /// A CB RESOLVE whose two slots are one image: Vulkan resolves into another image (VUID-VkRenderingAttachmentInfo-imageView-06861).
    pub const COLOR_SLOTS_ALIAS_RESOLVE: &str = "msaa_resolve_same_image";
    pub const RESOLVE_EXTENT_OVER_DEVICE_LIMIT: &str = "resolve_extent_over_device_limit";
    pub const SAMPLER_BORDER_MAP_GPU_RESOLVED: &str = "sampler_border_map_gpu_resolved";
    /// A stage without pair rows (the fixed layout: one sampler binding per S#) whose images need different border mappings of one S#.
    pub const SAMPLER_BORDER_FIXED_LAYOUT: &str = "sampler_border_fixed_layout";
    /// One S# bound in the fixed layout (no pair rows: one binding is one sampler object) used with images whose T# MIN_LOD clamps differ (`images::sampler_lod_floor`: the sampler's
    /// `minLod` and `maxLod` carry it, covdesc2t6 R1): one object cannot hold two clamps. A sampler held per pair (every bindless S# used with two images or a table) gives each
    /// image its own object and never refuses.
    pub const SAMPLER_MIN_LOD_FIXED_LAYOUT: &str = "sampler_min_lod_fixed_layout";
    pub const ADDRESS_MODE: &str = "address_mode_unsupported";
    pub const BATCHED: &str = "batched_stage_unsupported";
    /// A V# whose OOB_SELECT says no range check (`Vsharp::byte_size`): nothing proves how far the shader reaches.
    pub const BUFFER_UNBOUNDED: &str = "buffer_unbounded:v_sharp_no_range_check";
    /// A global (pointer) resource whose extent the program's own code does not give (`Resolved::Global`'s size).
    pub const BUFFER_UNBOUNDED_GLOBAL: &str = "buffer_unbounded:global_extent_unknown";
    pub const BUFFER_EMPTY: &str = "buffer_empty";
    /// A stage reads its buffers by device address and the device gives none for the buffer (or no zero page).
    pub const BUFFER_UNRESOLVED: &str = "buffer_unresolved";
    pub const BINDING_MISMATCH: &str = "binding_resource_mismatch";
    pub const IMAGE_TABLE: &str = "image_table_unsupported";
    /// An entry of an image table that is no usable T# (a null base, a format or type no image has, or another dimension
    /// than the table's first): the whole array is bound, so none may be unusable.
    pub const IMAGE_TABLE_ENTRY: &str = "image_table_entry_unusable";
    pub const TEXTURE_IS_TARGET: &str = "texture_is_target";
    /// The image a draw reads and renders on one cell is made again with the attachment feedback loop's usage bit (`ImageStore::want_feedback`): the
    /// draw is prepared a second time. Never reported once; the second answer is this name as the refusal (the remake did not give the image the bit).
    pub const FEEDBACK_REMAKE: &str = "texture_is_target:feedback_remake";
    /// The draw samples a view of the image of its own depth target that stands for neither plane while it writes depth or stencil
    /// (`own_plane`): there is no one plane to copy. A named refusal; every sampled plane that the draw writes (the depth plane, the
    /// stencil plane whatever bits it reads, a filtered or unproven read) is read from a copy taken before the draw instead.
    pub const TEXTURE_IS_TARGET_DEPTH_WRITTEN: &str = "texture_is_target:depth_written";
    pub const SGPR_RING_FULL: &str = "sgpr_ring_full";
    /// A bindless program's SGPR block, with its bind block, is past what a uniform block holds, and the block the stage
    /// was prepared with is one: the stored translation reads it as a storage buffer.
    pub const BINDLESS_SGPR_FORM: &str = "bindless_sgpr_form_differs";
    /// The draw initiator is not the plain form measured on the saved frames (0 indexed, 2 auto index).
    pub const DRAW_INITIATOR: &str = "draw_initiator_unsupported";
    /// VGT_INDEX_TYPE is not 16 or 32 bits.
    pub const INDEX_TYPE_UNSUPPORTED: &str = "index_type_unsupported";
    /// The 8-bit index type (VGT_INDEX_8) on a device that does not offer `indexTypeUint8` (VK_KHR_index_type_uint8).
    pub const INDEX_TYPE_UINT8_UNOFFERED: &str = "index_type_uint8_unoffered";
    pub const INDEX_BASE_MISALIGNED: &str = "index_base_misaligned";
    /// DRAW_INDEX_OFFSET_2: offset + count past the packet's max size.
    pub const INDEX_PAST_MAX_SIZE: &str = "index_past_max_size";
    /// VGT_INDX_OFFSET is not 0.
    pub const INDEX_OFFSET_UNSUPPORTED: &str = "vgt_state_unproven:VGT_INDX_OFFSET";
    /// Primitive restart with a compare value that is neither all ones of the index width nor (MATCH_ALL_BITS) one no index of the width can equal.
    pub const RESTART_INDEX_UNSUPPORTED: &str = "restart_index_unsupported";
    /// An indirect packet names an SGPR for the base vertex, start index or start instance.
    pub const INDIRECT_SGPR_LOCS: &str = "indirect_sgpr_locs";
    /// A count-word draw (COUNT_INDIRECT_ENABLE) on a device without `drawIndirectCount` (core 1.2).
    pub const DRAW_INDIRECT_COUNT_UNAVAILABLE: &str = "draw_indirect_count_unavailable";
    /// A multi-draw packet field no source defines (bit 28 of a non-indexed multi packet).
    pub const MULTI_RESERVED_BITS: &str = "multi_reserved_bits";
    /// The args job's source is in no memory the device holds, or the draw's indirect ring has no place left.
    pub const INDIRECT_ARGS_UNMAPPED: &str = "indirect_args_unmapped";
    /// SET_BASE named a base the reader does not decode (`reader::SET_BASE_UNKNOWN`) since the last SET_BASE that set this one.
    pub const SET_BASE_UNKNOWN: &str = "set_base_unknown";
    pub const MULTI_DRAW_INDEX: &str = "multi_draw_index";
    pub const MULTI_USE_VGPRS: &str = "multi_use_vgprs";
    pub const MULTI_DRAW_INDIRECT_UNAVAILABLE: &str = "multi_draw_indirect_unavailable";
    /// The device lacks `VK_KHR_dynamic_rendering_local_read` (the attachment location remap of an untyped colour output).
    pub const ATTACHMENT_LOCATIONS_UNAVAILABLE: &str = "attachment_locations_unavailable";
    /// The colour outputs of the stage's one form, fitted to the device (`rdna::translate::mrt_fit`: the signed class of an untyped
    /// slot is dropped first, then the unsigned one, until the form fits), still take more Locations than the device has fragment
    /// output attachments: the stage exports more colour slots than the device has Locations (not on a device with 8).
    pub const MRT_UNTYPED_OVER_LOCATIONS: &str = "mrt_untyped_over_locations";
    /// An untyped colour output whose class the program's own code fixes (float, signed, unsigned, or signed and unsigned), or the
    /// classes left to it by the fit to the device's Locations (`rdna::translate::mrt_fit`), bound to a target of a class it has no
    /// output of (the same name as the store's class check, `store_client::mrt::Refusal::ClassMismatch`).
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
    /// A private multi-instanced draw (`CommandCtx::instance_ids`) that names an ids table, drawn, whose vertex program names no instance-id
    /// VGPR (`FetchProof::names_instance_id`): the table is not read by it. A label on a drawn command.
    pub const MULTI_INSTANCED_IDS_UNREAD: &str = "draw_multi_instanced_ids_unread";
    /// A private multi-instanced draw that names an ids table whose vertex program names the instance-id VGPR (or whose code the stage
    /// cannot say): the table is bound, with no form of the program of its own (`Issue::Indexed::ids`): every instance is drawn alone with
    /// `firstInstance = ids[i]`, so the plain form's `InstanceIndex` is `ids[i]` (Vulkan, interfaces.adoc, `InstanceIndex`: the instance
    /// number counted from the draw's `firstInstance`). Also the answer of a stage that has no code at hand (`FetchProof::names_instance_id`).
    pub const MULTI_INSTANCED_IDS_UNBOUND: &str = "draw_multi_instanced_ids_unbound";
    /// A private multi-instanced draw that binds an ids table whose vertex stage is the form that counts the instance id from 0
    /// (`Spec::base_instance_sgpr` or `Spec::clip_planes`: `InstanceIndex - BaseInstance`): `firstInstance = ids[i]` is subtracted again, so
    /// no `firstInstance` gives the shader `ids[i]`. A refused draw: the only other way is a vertex form that reads the id from a buffer, a
    /// variant of the program (G274), and no source says what the start-instance word of such a draw would be.
    pub const MULTI_INSTANCED_IDS_BASE_FORM: &str = "draw_multi_instanced_ids_base_form";
    /// A private multi-instanced draw whose ids table address is not a multiple of 4 (the table is read as dwords, `VkDrawIndexedIndirectCommand::firstInstance` is 32 bits).
    pub const MULTI_INSTANCED_IDS_MISALIGNED: &str = "draw_multi_instanced_ids_misaligned";
    /// A stage's shader object header is laid out after its code, but a word its registration or its record is made of (the
    /// SH register pairs, the specials, the semantic arrays) is not in the saved memory.
    pub const SHADER_HEADER_UNREAD: &str = "shader_header_unread";
    /// A stage's shader object header names another program address than the code it follows.
    pub const SHADER_HEADER_PROGRAM_DIFFERS: &str = "shader_header_program_differs";
    /// A stage's shader object declares a program of 1 MiB or more (or none): the game's registry keeps a program size of 1 byte
    /// to 1 MiB less one only (`agc::shader_code_size`: `n > 0 && n < 1 << 20`), so a size outside that is no registration.
    pub const SHADER_PROGRAM_SIZE_OUT_OF_RANGE: &str = "shader_program_size_out_of_range";
    /// A stage's shader object is of a kind with no program register (`agc::shader::program_register`): the game's
    /// `sceAgcCreateShader` makes no program registration for it, so the program's size is not the game's to give.
    pub const SHADER_STAGE_WITHOUT_PROGRAM_REGISTER: &str = "shader_stage_without_program_register";
    /// A dispatch's program address is a shader object of a stage kind other than compute (the game's registry holds the program of
    /// every kind that has a program register, but a dispatch runs a compute program).
    pub const SHADER_STAGE_NOT_COMPUTE: &str = "shader_stage_not_compute";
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
    /// An argument record (the device names it after the fence, `ring::code_name`) has a nonzero base vertex (indexed) or start
    /// vertex, where the packet's location for it is 0.
    pub const INDIRECT_BASE_VERTEX: &str = "indirect_base_vertex";
    /// An argument record (named after the fence) has a start instance and the vertex stage has no slot for it.
    pub const INDIRECT_START_INSTANCE: &str = "indirect_start_instance";
    /// An indirect packet's start-instance location is neither 0 nor the user-data register of the slot the vertex
    /// stage's header names (or the header names no slot): not the request the game made, so not issued.
    pub const INDIRECT_START_INSTANCE_LOC_MISMATCH: &str = "indirect_start_instance_loc_mismatch";
    /// A pixel stage that stores to an image, whose depth and stencil tests may reject a fragment, built without the early tests, and
    /// whose program's memory writes the draw does not show (`StageIo::writes_memory` not true): the order of the tests against it is not
    /// known (`targets::ps_order` gives every program that writes memory one).
    pub const PS_STORE_TEST_ORDER: &str = "ps_image_store_test_order_unproven";
    /// The draw's DEPTH_BEFORE_SHADER is not what the stored pixel stage was built with.
    pub const PS_EARLY_TESTS_DIFFER: &str = "ps_early_tests_differ_from_store";
    /// A storage image of a stage the lane has no form for (only the pixel stage's are bound).
    pub const STORAGE_IMAGE_VERTEX: &str = "binding_kind_unsupported:storage_image_vertex";
    /// A storage image that is also a target or sampled in the same draw.
    pub const STORAGE_IMAGE_ALIASED: &str = "storage_image_aliased";
    /// The draw reads the old contents of a target (blend, a partial write mask, a depth or stencil test) whose
    /// frame-start contents the save does not prove; the start holes themselves are named with it.
    pub const TARGET_READ: &str = crate::gpu::native_frame::issue::seam::hole::READ_BEFORE_WRITE;
    pub const COLOR_LOAD_UNPROVEN: &str = "color_attachment_load_unproven";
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
    /// Device copies into this stage's SGPR block for scalar words that the CPU cannot read.
    pub gpu_loads: Vec<Job>,
    /// The resources whose descriptor words a shader of the frame wrote: the device resolves them into the stage's bind block.
    pub gpu_res: Vec<GpuRes>,
    /// Dword offset of the resource info blocks in `sgpr_data`.
    pub res_info: usize,
    /// The stage reads its SGPR data offset from the push constants at this byte offset.
    pub sgpr_pc: Option<u32>,
    /// `Spec::hw_bounds` and `Output::unchecked_res`.
    pub hw_bounds: bool,
    pub unchecked_res: u64,
    /// `Output::mrt_mask` (the pixel stage's exports).
    pub mrt_mask: u32,
    /// The program exports a sample mask in its Z export (`rdna::translate::exports_sample_mask`): the `SampleMask` output of its translation.
    pub writes_sample_mask: bool,
    /// The program exports a stencil value in its Z export (`rdna::translate::exports_stencil`): the draw may need the form without it (`forms::kind::STENCIL_DROP`).
    pub writes_stencil: bool,
    /// Address mode the lane has no form for (GPU-resolved loads or written-bit marks: the stage reads through the page table,
    /// or an address block the lane does not write). The dyn_buffers form (`Spec::addresses`) is [`Addressing`].
    pub address_mode: bool,
    /// The stage reads its buffers and global bases by device address (`Spec::addresses`).
    pub addressing: Addressing,
    pub batched: bool,
    /// The border colour table entries of the stage's type 3 S# that clamp to their border, by sampler resource: the four words read at the table the draw's
    /// TA_BC_BASE_ADDR names, or why they were not (`bordertable.rs`). Empty for a stage with no such S#, and for one made without the registers.
    pub border_tables: Vec<(usize, Result<[u32; 4], crate::gpu::native_pass::rres_sampler::BorderTable>)>,
    /// Every sampling instruction: (image res, sampler res, plain image_sample*, MIMG dim).
    pub sample_uses: Vec<(usize, usize, bool, u32)>,
    /// Image instructions by resource and use. A row with no sampler is included so a compare copy cannot replace an image read by a load or query.
    /// For sampler proofs, a stage made without the scan reads forms from `sample_uses`.
    pub sample_forms: Vec<(usize, Option<usize>, super::images::minmax::SampleForms)>,
    /// Per plan resource: the image operations the stage applies to it (`images::image_uses`).
    pub image_uses: Vec<ImageUses>,
    /// The stage's own code, asked whether it names the instance-id VGPR (`FetchProof::names_instance_id`, a multi-instanced draw with an ids table).
    pub fetch: FetchProof,
    /// Distinct depth-comparison sampling pairs: (image res, sampler res).
    pub compare_pairs: Vec<(usize, usize)>,
    /// The (image, sampler) pairs whose sampler index the translation reads from a row of its own (`rdna::translate::sampler_pairs`):
    /// each use of an S# gets the sampler object its image's view needs (the border colour mapping).
    pub pairs: Vec<PairRow>,
    /// A write of the stage's code that no descriptor bounds (`rdna::analysis::unbounded_store`), by name.
    pub unbounded_store: Option<&'static str>,
    /// Whether an absent read can use the translated BDA refusal path in run-all.
    pub ring_global: bool,
    pub ring_buffer: bool,
    null_reads: Vec<usize>,
    /// Per resource bound by its map extent (`bind_map_extents`, `ptrext`): the bound length, or the rule's refusal name.
    map_extent: Vec<(usize, Result<u64, &'static str>)>,
    /// Per resource: what the stage's accesses can reach from the V#'s base, `(proven_extent, proven_index)` of a buffer (`rdna::analysis::Resource::reach`:
    /// the bytes are the first plus the second times the V#'s stride); None where the analysis proves none.
    pub reach: Vec<Option<(u32, u32)>>,
    /// Per resource: what the stage's accesses prove for a swizzled V# (`fmtbuf::SwzUse`: the reach apart in its VGPR offset and SGPR offset, and
    /// whether a scalar memory read touches it), and whether the stage runs 64-lane waves (ADD_TID's thread id: `fmtbuf::swizzled_bytes` takes 64 lanes).
    pub swz_use: Vec<super::fmtbuf::SwzUse>,
    pub wave64: bool,
    /// A vertex stage translated with `Spec::vertex_input_limit`: it declares input variables below that Location only, and reads each
    /// attribute past it by device address (`vtxin::of_stage` gives every resource that has one the raw route).
    pub input_limit: Option<u32>,
    /// The image resources whose class the shader of a class-agnostic form reads from their info block's dword
    /// `tr::IMAGE_CLASS_INFO` (`rdna::translate::class_agnostic_images`), ascending. Written for every draw that binds the
    /// image, whatever form the program is in (a form with a concrete class never reads it).
    pub class_agnostic: std::sync::Arc<[usize]>,
    /// A vertex stage translated with `Spec::clip_planes`: the dword of `sgpr_data` that holds the clip control
    /// (`rdna::translate::clip_info_offset`), which the draw writes from PA_CL_CLIP_CNTL (`drawstate::clip_plane_bits`). This
    /// is the offset of the plain form (this stage's decode is made in it); the fixed layout holds it at `fixed_end`.
    pub clip_info: Option<usize>,
    /// The dword after the stage's data, its bind block and its table block (`rdna::translate::sgpr_data_dwords_bindless`):
    /// where the fixed layout's shader reads the clip control and the presence word (`clip_info_offset`,
    /// `presence_info_offset` with `bindless`). The stage here is decoded in the plain form, so those two offsets of `StageIo`
    /// are the plain form's; a draw of the fixed layout writes them at this one.
    pub fixed_end: usize,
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
    /// What a second form of the stage is made from (`forms`): a pixel stage's colour and interpolation forms, a vertex stage's rasterizer-state forms.
    pub form: Option<super::forms::FormSource>,
    /// What the stage's formatted buffers are to the card's own units (`rdna::translate::fmtplan`): its vertex input attributes
    /// and texel buffer accesses.
    pub fmt: std::sync::Arc<rdna::translate::fmtplan::FormatPlan>,
    /// Strict replay's position or unconditional pixel export evidence. Ordinary stage preparation leaves it deferred.
    pub cover: StageCover,
    /// A pixel stage's constant colour exports (`psfillproof.rs`, made once with the stage), None for another stage or a program the proof refuses.
    pub ps_exports: Option<std::sync::Arc<super::psfillproof::PsExports>>,
    /// The stage's program writes memory (`rdna::translate::writes_memory`, made once with the program: `stagedecode::Code`): the order of
    /// the depth and stencil tests against a pixel program matters only to one that does (`targets::ps_order`). None: not known (a stage
    /// known only by its analysis, `of_plan`).
    pub writes_memory: Option<bool>,
    /// The address slot when the stage was translated with LOD feedback (`Spec::lod_stats`).
    lod_feed: Option<super::lodfeed::FeedSlot>,
    /// What the stage's sampling instructions do with each plan resource (`lodfeed::forms_by_resource`; empty: it has no image).
    pub lod_forms: std::sync::Arc<[super::lodfeed::ResForm]>,
    /// Translated layout by resource index, empty for stages without image tables.
    pub(super) table_layouts: std::sync::Arc<[Option<super::bindless::TableLayout>]>,
    /// The program exports the alpha channel to the Z target (`rdna::translate::mrtz_alpha`): the draw counts `mrtz_alpha_ignored`
    /// (no depth-block field of this hardware reads it, `gfx103.json` `DB_SHADER_CONTROL`).
    pub mrtz_alpha: bool,
    /// The program has an export with no enabled channel to a colour target or MRTZ (`rdna::translate::exports_no_write`): the strict
    /// translation lowers it as a no-write export and the draw counts `export_enable_empty_color_no_write`.
    pub export_no_write: bool,
    /// The stage is the mesh form of a geometry stage (`rdna::translate::Stage::MeshGs`): what the draw's launch and the device's mesh limits need of it.
    pub mesh: Option<MeshStage>,
}

/// What a draw needs of the mesh form of a geometry stage besides its shader object (`StageIo::mesh`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshStage {
    /// The class of primitive the program emits.
    pub out: tr::MeshOut,
    /// The stage's user words: the draw's words (`rdna::translate::meshgs::WORDS`) follow them in the SGPR data.
    pub user_sgprs: u16,
    /// Workgroup memory the program declares (dwords).
    pub lds_dwords: u32,
    /// Parameter exports the program makes (`Output::params`).
    pub params: u32,
}

/// What the stage's own code says of the instance id (`StageIo::fetch`): whether it names the instance-id VGPR, made on the first ask and
/// kept (a stage that no multi-instanced draw asks about pays nothing). (The proofs of the bits a fetch depends on are gone with the
/// pre-draw copy of every written plane that samples it: `own_plane`.)
#[derive(Clone, Default)]
pub struct FetchProof {
    src: Option<Arc<super::stagedecode::Code>>,
    /// Whether the stage's code names the instance-id VGPR (`names_instance_id`), made on the first ask.
    instance_id: Arc<std::sync::OnceLock<Result<bool, &'static str>>>,
}

/// The VGPR a vertex stage of the merged NGG form starts with the instance id in (RDNA 2 ISA, NGG vertex stage VGPR initialization:
/// VGPR 5 vertex id, VGPR 8 instance id; the same fact `rdna::translate::mem::stage_inputs` and `fmtplan` hold).
const INSTANCE_ID_VGPR: u32 = 8;

impl FetchProof {
    /// The proof of the stage whose program is `code`.
    pub fn of(code: Arc<super::stagedecode::Code>) -> FetchProof {
        FetchProof { src: Some(code), instance_id: Default::default() }
    }

    /// Whether the stage's code names the instance-id VGPR in any operand (`rdna::vgprs::names_vgpr`): a program that does not cannot read
    /// the instance id the hardware starts it with, directly or as the index of an attribute fetch. Err: the stage has no code here, or an
    /// operand cannot be sized (a named refusal). Made once per stage, on the first multi-instanced draw that asks; nothing otherwise.
    pub fn names_instance_id(&self) -> Result<bool, &'static str> {
        *self.instance_id.get_or_init(|| match &self.src {
            Some(code) => rdna::vgprs::names_vgpr(&code.insts, INSTANCE_ID_VGPR).map_err(|r| r.name),
            None => Err(refusal::MULTI_INSTANCED_IDS_UNBOUND),
        })
    }

    /// A proof that has said whether the stage names the instance id (a stage built by hand).
    #[cfg(test)]
    pub fn with_instance_id(self, v: Result<bool, &'static str>) -> FetchProof {
        let _ = self.instance_id.set(v);
        self
    }
}

impl std::fmt::Debug for FetchProof {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FetchProof({})", self.src.is_some())
    }
}

impl PartialEq for FetchProof {
    fn eq(&self, o: &FetchProof) -> bool {
        Arc::ptr_eq(&self.instance_id, &o.instance_id) || (self.src.is_none() && o.src.is_none())
    }
}

impl Eq for FetchProof {}

/// A stage that reads its buffers by device address (`Spec::addresses`): the lane writes each resource's address entry into the
/// stage's SGPR data (`addr_info`, `tr::ADDR_HEADER_DWORDS` of header, then `tr::ADDR_INFO_DWORDS` a resource) and the resource
/// info block, and the zero page's address into the header.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Addressing {
    pub on: bool,
    /// Dword offset of the address block in the SGPR data (`TrDerived::addr_info`).
    pub addr_info: usize,
    /// The spec of each plan resource the stage was translated under (what a resource the device resolves is checked against).
    pub specs: Vec<rdna::translate::ResSpec>,
    /// Per plan resource: the program reads the V#'s format (`Resource::formatted`).
    pub formatted: Vec<bool>,
}

impl StageIo {
    /// A stage known only by its analysis (`StagePair::deferred`): what it writes and whether the engine's own marks mode applies.
    /// Nothing of it can be bound.
    pub fn of_plan(code_hash: u64, plan: &rdna::analysis::Plan, marks: bool) -> StageIo {
        StageIo {
            code_hash,
            bindings: Vec::new(),
            resources: Vec::new(),
            written: plan.resources.iter().map(|r| r.written).collect(),
            read: plan.resources.iter().map(|r| r.read).collect(),
            reads: Vec::new(),
            sgpr_data: Vec::new(),
            gpu_loads: Vec::new(),
            gpu_res: Vec::new(),
            res_info: 0,
            sgpr_pc: None,
            hw_bounds: false,
            unchecked_res: 0,
            mrt_mask: 0,
            writes_sample_mask: false,
            writes_stencil: false,
            address_mode: marks,
            addressing: Addressing::default(),
            batched: false,
            border_tables: Vec::new(),
            sample_uses: Vec::new(),
            sample_forms: Vec::new(),
            image_uses: Vec::new(),
            fetch: FetchProof::default(),
            compare_pairs: Vec::new(),
            pairs: Vec::new(),
            unbounded_store: None,
            ring_global: false,
            ring_buffer: false,
            null_reads: Vec::new(),
            map_extent: Vec::new(),
            reach: plan.resources.iter().map(|r| if r.kind == rdna::analysis::ResKind::Buffer { r.proven_extent.map(|e| (e, r.proven_index)) } else { None }).collect(),
            swz_use: plan.resources.iter().map(super::fmtbuf::SwzUse::of).collect(),
            wave64: false,
            input_limit: None,
            class_agnostic: std::sync::Arc::from([]),
            clip_info: None,
            fixed_end: tr::clip_info_offset(plan, true) as usize,
            presence_at: None,
            mrt_split: 0,
            mrt_classes: [0; 8],
            mrt_at: [0; 8],
            mrt_count: 0,
            form: None,
            fmt: Default::default(),
            cover: StageCover::Deferred,
            ps_exports: None,
            writes_memory: None,
            lod_feed: None,
            lod_forms: std::sync::Arc::from([]),
            table_layouts: Default::default(),
            mrtz_alpha: false,
            export_no_write: false,
            mesh: None,
        }
    }

    /// A prepared stage as the lane takes it: the program, its translation, the descriptors it read and the SGPR data.
    pub fn build(insts: &[rdna::Inst], tr: &Translated, code_hash: u64, resources: Vec<Resolved>, reads: Vec<(u64, u64)>, sgpr_data: Vec<u32>, writes_memory: bool) -> StageIo {
        let d = tr.derived();
        // Stage decode has already proved the range of a raw SMEM binding that serves
        // only a pointer table. Other globals use the analysis of all their accesses.
        let resources: Vec<Resolved> = resources.into_iter().enumerate().map(|(i, r)| match (r, tr.plan.resources.get(i)) {
            (Resolved::Global(base, _), Some(res)) if res.kind == rdna::analysis::ResKind::Global
                && !tr.plan.table_backings.iter().any(|&(_, backing, _)| backing == i) => {
                    Resolved::Global(base, res.proven_extent.map(u64::from))
                }
            (r, _) => r,
        }).collect();
        let mut compare_pairs = Vec::new();
        let sample_forms: Vec<_> = tr.plan.inst_res.iter().filter_map(|(pc, &(img, smp))| {
            use rdna::analysis::ResKind;
            if !matches!(tr.plan.resources.get(img).map(|r| r.kind), Some(ResKind::Image | ResKind::ImageTable)) {
                return None;
            }
            let ins = insts.binary_search_by_key(pc, |i| i.pc).ok().map(|k| &insts[k]);
            let mut forms = super::images::minmax::SampleForms::default();
            forms.add(ins.and_then(|i| i.name()), ins.map_or(u32::MAX, |i| i.mimg_dim()));
            Some((img, smp, forms))
        }).collect();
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
        let mut image_uses = form_uses(super::images::image_uses(insts, &tr.plan), &tr.spec.resources, &tr.plan, &resources);
        direct_sample_masks(insts, &tr.plan, &resources, &mut image_uses);
        prt_zero_uses(insts, &tr.plan, &resources, &mut image_uses);
        level_reach_uses(insts, &tr.plan, &resources, &mut image_uses);
        degamma_uses(insts, &tr.plan, &resources, &mut image_uses);
        let store_form = super::stagedecode::store_form_bindless(&tr.spec);
        let lod_feed = tr.spec.lod_stats.then(|| {
            let at = *tr.lod_feed_at.get_or_init(|| tr::lod_feed_offset(&tr.plan));
            super::lodfeed::FeedSlot::at(at)
        });
        let pairs = tr::sampler_pairs(&tr.plan);
        StageIo {
            code_hash,
            bindings: tr.out.bindings.clone(),
            resources,
            written: tr.plan.resources.iter().map(|r| r.written).collect(),
            read: tr.plan.resources.iter().map(|r| r.read).collect(),
            reads,
            sgpr_data,
            gpu_loads: Vec::new(),
            gpu_res: Vec::new(),
            res_info: d.res_info as usize,
            sgpr_pc: tr.out.sgpr_pc,
            hw_bounds: tr.spec.hw_bounds,
            unchecked_res: tr.out.unchecked_res,
            mrt_mask: tr.out.mrt_mask,
            writes_sample_mask: rdna::translate::exports_sample_mask(insts),
            writes_stencil: rdna::translate::exports_stencil(insts),
            address_mode: (d.zero_page && !tr.spec.addresses) || d.has_marks || d.gpu_res != 0 || d.gpu_loads != 0,
            addressing: if tr.spec.addresses {
                Addressing { on: true, addr_info: d.addr_info as usize, specs: tr.spec.resources.clone(), formatted: tr.plan.resources.iter().map(|r| r.formatted).collect() }
            } else {
                Addressing::default()
            },
            batched: tr.out.batched,
            border_tables: Vec::new(),
            sample_uses,
            sample_forms,
            image_uses,
            fetch: FetchProof::default(),
            // (The stage is decoded in the plain form; the pairs are the plan's, used by a bindless program.)
            pairs: {
                let has = |kind: BindingKind| tr.out.bindings.iter().any(|b| b.kind == kind);
                pairs.iter().enumerate().map(|(k, &(img, smp))| {
                    let table = tr.plan.resources[img].kind == rdna::analysis::ResKind::ImageTable;
                    PairRow {
                        img,
                        smp,
                        at: tr::pair_row_offset(&tr.plan, &pairs, k) as usize,
                        table,
                        over_column: if table { tr::table_pair_over_column(&pairs, k, false) as usize } else { 0 },
                        plain: has(BindingKind::Sampler(smp)),
                        compare: has(BindingKind::CompareSampler(smp)) && compare_pairs.contains(&(img, smp)),
                    }
                }).collect()
            },
            compare_pairs,
            unbounded_store: rdna::analysis::unbounded_store(insts),
            // The rings are those of the translation the store keeps for the stage (fixed layout, `store_form_bindless`), not of the decode
            // (`tr.spec.bindless` is never set by it): a draw that binds an arena run for a pointer the stored shader checks against it.
            ring_global: tr::global_ring_of_form(&tr.plan, &tr.spec, store_form),
            ring_buffer: tr::buffer_ring_of_form(&tr.plan, &tr.spec, store_form),
            null_reads: Vec::new(),
            map_extent: Vec::new(),
            reach: tr.plan.resources.iter().map(|r| if r.kind == rdna::analysis::ResKind::Buffer { r.proven_extent.map(|e| (e, r.proven_index)) } else { None }).collect(),
            swz_use: tr.plan.resources.iter().map(super::fmtbuf::SwzUse::of).collect(),
            wave64: tr.spec.wave64,
            input_limit: tr.spec.vertex_input_limit,
            class_agnostic: tr.class_agnostic(insts),
            clip_info: tr.spec.clip_planes.then(|| tr::clip_info_offset(&tr.plan, tr.spec.bindless) as usize),
            fixed_end: tr::clip_info_offset(&tr.plan, true) as usize,
            presence_at: (tr.spec.stage == tr::Stage::Fragment).then(|| tr::presence_info_offset(&tr.plan, tr.spec.bindless) as usize),
            mrt_split: (0..8u8).filter(|&n| tr::mrt_multi(&tr.spec.mrt[n as usize]) && tr.out.mrt_mask >> n & 1 != 0).fold(0, |m, n| m | 1 << n),
            mrt_classes: std::array::from_fn(|n| tr::mrt_slot_classes(&tr.spec.mrt[n]).iter().fold(0, |m, &c| m | 1 << c)),
            mrt_at: tr::mrt_locations(&tr.spec.mrt, tr.out.mrt_mask),
            mrt_count: tr::mrt_location_count(&tr.spec.mrt, tr.out.mrt_mask),
            form: None,
            fmt: tr.format_plan(insts),
            cover: StageCover::Deferred,
            ps_exports: (tr.spec.stage == tr::Stage::Fragment).then(|| super::psfillproof::prove(insts, tr.spec.user_sgprs).ok().map(std::sync::Arc::new)).flatten(),
            writes_memory: Some(writes_memory),
            lod_feed,
            lod_forms: if tr.plan.resources.iter().any(|r| matches!(r.kind, rdna::analysis::ResKind::Image | rdna::analysis::ResKind::ImageTable)) {
                std::sync::Arc::from(super::lodfeed::forms_by_resource(insts, &tr.plan, tr.spec.stage))
            } else {
                std::sync::Arc::from([])
            },
            table_layouts: Default::default(),
            mrtz_alpha: tr::mrtz_alpha(insts),
            export_no_write: false,
            mesh: match tr.spec.stage {
                tr::Stage::MeshGs(out) => Some(MeshStage { out, user_sgprs: tr.spec.user_sgprs, lds_dwords: tr::meshgs::lds_dwords(tr.spec.cs_rsrc2), params: tr.out.params }),
                _ => None,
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
    /// The address of the vertex stage's shader object header (`census::locate_header`), None when the stage has none
    /// next to its code or the source of the stages has no guest memory behind it.
    pub header: Option<u64>,
    /// The start-instance slot the vertex shader object's header names, decoded a second time (`census::instance_slot_with`), over the
    /// same memory as `instance`: Some when `header` is. An indirect draw whose two decodes differ is refused.
    pub slot_check: Option<Result<Option<u8>, &'static str>>,
    /// The shared store's key of the pair in the plain form (`store::shared::SharedKey`), or the name the pair is
    /// refused by without one (None: the replay does not use the shared store).
    pub key: Option<Result<u64, &'static str>>,
    /// The same key of the base-instance form of the vertex stage, with the slot `instance` names: what an indirect
    /// draw is looked up by. None when the replay does not use the shared store or `instance` names no slot.
    pub key_indirect: Option<Result<u64, &'static str>>,
    /// The stages were prepared only as far as what they write (`StageIo::of_plan`): the store holds no translation of them for the
    /// resources a shader of the frame wrote the descriptors of, the cause being the name. Such a draw is decided by what it writes:
    /// one that writes nothing the native frame holds (`inert`) is done, any other is refused as `stage_prepare_failed` with this cause.
    pub deferred: Option<&'static str>,
    /// The same keys with each formatted buffer converted by the card's own units (`FORMAT_NATIVE`), the form the whole-game set holds
    /// (`key_rt` for the plain form, `key_rt_indirect` for the base-instance one). None: the replay does not use the
    /// whole-game set, or no stage of the pair has a typed buffer. Err: the name of the buffer the form has none for.
    pub key_rt: Option<Result<u64, &'static str>>,
    pub key_rt_indirect: Option<Result<u64, &'static str>>,
    /// The pixel stage's presence word (`rdna::translate::semantic::presence`): bit `i` is set when the vertex stage writes the
    /// semantic of pixel input `i`. The draw writes it at the pixel stage's `StageIo::presence_at`.
    pub presence: u32,
    /// The code hash of a pixel stage the draw never invokes (`targetstate::ps_depth_only`: PS_INVOKE_DISABLE with a depth or stencil plane
    /// bound) and so does not bind: `pixel` is None for it, and every decision made from the pair is the vertex-only draw's. The shared
    /// store still holds the program as the game made it with its pixel stage (`GraphicsKey::pixel`), so the lookup asks by this hash and
    /// the draw binds no fragment shader object. None for every other draw.
    pub pixel_off: Option<u64>,
    /// The draw is a depth or stencil copy (`dbcopy`): its game pixel stage was taken out (its hash is in `pixel_off`), and the draw's colour is the copy's: slot 0 alone.
    pub copy: bool,
}

impl StagePair {
    /// Drops the pixel stage of a draw that never invokes it (`targetstate::ps_depth_only`), keeping its code hash for the store's key.
    /// A draw with no pixel stage, or whose registers invoke it, is left as it was: one register read in the ordinary draw.
    pub(super) fn drop_uninvoked_pixel(&mut self, regs: &Regs) {
        if super::targetstate::ps_depth_only(regs) {
            if let Some(p) = self.pixel.take() {
                self.pixel_off = Some(p.code_hash);
            }
        }
    }

    /// The fragment shader object the draw binds: the stored program's, unless the draw never invokes its pixel stage.
    pub(super) fn bound_pixel(&self, program: &GraphicsProgram) -> Option<vk::ShaderEXT> {
        if self.copy {
            // A copy draw binds the copy form's fragment object only (`dbcopy::form`): the stored program's is the game's pixel stage, which the copy replaces.
            return program.copy.as_ref().and(program.pixel);
        }
        // A second form's own generated pixel stage (`forms::build_generated`) is bound though the game's pair has none.
        if program.generated != super::issue::seam::Generated::No {
            return program.pixel;
        }
        self.pixel.as_ref().and(program.pixel)
    }

    /// The colour slots the draw's pixel stage exports (`StageIo::mrt_mask`): a copy draw's pixel stage writes slot 0 alone.
    pub(super) fn mrt_mask(&self) -> u32 {
        if self.copy { 1 } else { self.pixel.as_ref().map_or(0, |p| p.mrt_mask) }
    }

    /// Whether a draw of these stages may write a buffer (a stage stores to a resource).
    pub fn writes_any(&self) -> bool {
        self.vertex.writes_any() || self.pixel.as_ref().is_some_and(StageIo::writes_any)
    }

    /// The pair of a draw built with no fragment stage (`targets::ps_no_consumer`): the vertex stage and the keys the store was asked by, no
    /// pixel stage (nothing of it is bound, checked or recorded as written). Made only for a draw that has no consumer of its pixel program.
    pub fn without_pixel(&self) -> StagePair {
        StagePair {
            vertex: self.vertex.clone(),
            pixel: None,
            instance: self.instance,
            header: self.header,
            slot_check: self.slot_check,
            key: self.key,
            key_indirect: self.key_indirect,
            deferred: self.deferred,
            key_rt: self.key_rt,
            key_rt_indirect: self.key_rt_indirect,
            presence: self.presence,
            pixel_off: self.pixel_off,
            copy: self.copy,
        }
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

/// A compare-capable source keeps its own view. Otherwise take a private depth view before opening rendering.
fn compare_draw_view(
    cx: &mut Ctx<'_>, pair: &StagePair, words: [u32; 8], form: ViewForm, source: Surface,
) -> Result<Option<Surface>, &'static str> {
    use super::images::native_sampler::{CompareCopyRoute, compare_copy_route, process_copy_offer};

    // The null descriptor has no Vulkan image view to validate.
    if source.is_null() {
        return Ok(None);
    }
    if !compare_view_type(words[3] >> 28) {
        return Err(refusal::COMPARE_SAMPLER_NOT_DEPTH);
    }
    let red = (words[3] & 7) == 4;
    if cx.images.depth_compare_format(source.format) {
        if !red && !super::images::is_unbound_base(Tsharp::decode(&words).base) {
            return Err(refusal::COMPARE_SAMPLER_SWIZZLE);
        }
        return Ok(None);
    }
    if source.aspect == vk::ImageAspectFlags::DEPTH {
        return Err(refusal::COMPARE_SAMPLER_FORMAT);
    }
    let route = compare_copy_route(source.format, source.aspect, process_copy_offer())?;
    if matches!(route, CompareCopyRoute::Convert { .. })
        && [Some(&pair.vertex), pair.pixel.as_ref()].into_iter().flatten().any(|stage| stage.plain_image_binding(words, form))
    {
        return Err(refusal::COMPARE_ON_COLOR_FORMAT);
    }
    if !red {
        return Err(refusal::COMPARE_SAMPLER_SWIZZLE);
    }
    let copy = cx.images.compare_snapshot(&mut cx.io, &words, source)?.ok_or(refusal::COMPARE_ON_COLOR_FORMAT)?;
    Ok(Some(copy))
}

#[cfg(test)]
#[test]
fn n23int5_draw_compare_copy_distinguishes_plain_uses_of_the_same_view() {
    use super::images::minmax::SampleForms;

    let words = [0x40, 0xc0700000, 0x0005c00b, 0x90900204, 0, 0x00700000, 0, 0];
    let mut other = words;
    other[0] = 0x80;
    let mut io = StageIo::of_plan(0, &rdna::analysis::Plan::default(), false);
    io.resources = vec![Resolved::Image(Tsharp::decode(&words)), Resolved::Image(Tsharp::decode(&other))];
    let form = ImageUses::default().key_form();
    io.sample_forms.push((0, Some(2), SampleForms { other: true, ..Default::default() }));
    io.sample_forms.push((1, Some(2), SampleForms::plain()));
    assert!(!io.plain_image_binding(words, form));
    assert!(io.plain_image_binding(other, form));
    io.sample_forms.push((0, None, SampleForms::default()));
    assert!(io.plain_image_binding(words, form));
    io.image_uses = vec![ImageUses { array_form: true, ..Default::default() }];
    assert!(!io.plain_image_binding(words, form));
    assert!(io.plain_image_binding(words, io.image_uses_of(0).key_form()));
    io.resources[0] = Resolved::ImageTable(vec![None, Some(Tsharp::decode(&words))]);
    io.sample_forms[2] = (0, Some(2), SampleForms { gather: true, ..Default::default() });
    assert!(io.plain_image_binding(words, io.image_uses_of(0).key_form()));
}

/// The first instance a direct draw passes: the one form of the vertex stage (`stagedecode`): the stage reads its start
/// instance from `gl_BaseInstance` (`Spec::base_instance_sgpr`), and the console's direct draw has it in the user word the
/// stage's header names (the SGPR the stage would read), so that word is the first instance: the stage's SGPR then holds that
/// word and its instance index (`InstanceIndex - BaseInstance`) counts from 0, as the plain form's did. Indirect draws take it
/// from their records. Per draw: one read of a word of the stage's data.
/// The first instance the draw passes where the CPU knows it: a direct draw's (`first_instance_of`), 0 for an indirect draw of a stage that
/// reads no start instance (its records' start instance is 0 or the draw is refused), None for an indirect draw of a stage that does read
/// one (the records, which a shader may have written, name it: Vulkan's instance-rate vertex fetch starts at it).
fn first_instance_known(issue: &Issue, pair: &StagePair) -> Option<u32> {
    match (issue, pair.instance) {
        (Issue::Indirect { .. }, Instance::NoSlot) => Some(0),
        (Issue::Indirect { .. }, _) => None,
        _ => Some(first_instance_of(issue, pair)),
    }
}

fn first_instance_of(issue: &Issue, pair: &StagePair) -> u32 {
    match (issue, pair.instance) {
        (Issue::Auto(_) | Issue::Generated { .. } | Issue::Indexed { .. }, Instance::Slot(slot)) => pair.vertex.sgpr_data.get(usize::from(slot)).copied().unwrap_or(0),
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
    attachment_locations_of(p.mrt_mask, p.mrt_split, &p.mrt_classes, &p.mrt_at, false, tgt)
}

/// `attachment_locations` for any map of colour outputs: a stage's (`StageIo::mrt_*`) or a second form's (`forms::MrtMap`). In the
/// dual-source form (`dual`) only attachment 0 is read, at Location 0 (Index 0, and its second source is the Index 1 output); every
/// other attachment is unwritten (`u32::MAX`), as the console's blender leaves the target of the second source alone.
fn attachment_locations_of(mask: u32, split: u8, classes: &[u8; 8], at: &[u32; 8], dual: bool, tgt: &Targets) -> Result<Vec<u32>, &'static str> {
    (0..tgt.color_count())
        .map(|slot| {
            let Some(target) = tgt.colors[slot] else { return Ok(u32::MAX) };
            if mask >> slot & 1 == 0 || (dual && slot != 0) {
                return Ok(u32::MAX);
            }
            if split >> slot & 1 == 0 {
                return Ok(at[slot]);
            }
            let class = crate::gpu::native_pass::direct::store_client::split_class(target.format).map_err(|r| r.name())?;
            let classes = u32::from(classes[slot]);
            if classes >> class & 1 == 0 {
                return Err(refusal::MRT_CLASS_MISMATCH);
            }
            Ok(at[slot] + (classes & ((1 << class) - 1)).count_ones())
        })
        .collect()
}

/// Whether a draw needs a second form of its pixel program (`forms`), and which: the classes the draw's targets give the slots whose
/// stored class set lacks them (`FormKey::classes`), and whether the blend of attachment 0 reads the second source (`SRC1_*`).
/// None: the stored form serves the draw. Refusals: the second source on an attachment after the first
/// (`blend_dual_source_not_target0`), a program that exports no slot 1 (`blend_dual_source_no_second_export`), a later target the draw
/// writes (`blend_dual_source_other_target_written`). Per draw: one pass over at most 8 slots, no allocation.
fn form_need(p: &StageIo, tgt: &Targets, state: &EmitState, sel: ColorSelect) -> Result<Option<(u16, bool)>, &'static str> {
    let reads_second = |i: usize| {
        let b = &state.colors[i];
        tgt.colors[i].is_some() && b.enable && !b.write_mask.is_empty()
            && [b.color.0, b.color.1, b.alpha.0, b.alpha.1].into_iter().any(super::drawstate::dual_source)
    };
    let class_of = |slot: usize| -> Result<u32, &'static str> {
        let target = tgt.colors[slot].ok_or(refusal::MRT_CLASS_MISMATCH)?;
        crate::gpu::native_pass::direct::store_client::split_class(target.format).map_err(|r| r.name())
    };
    let count = tgt.color_count();
    let mut dual = false;
    for i in 0..count {
        if reads_second(i) {
            if i != 0 {
                return Err(super::drawstate::refusal::BLEND_DUAL_NOT_TARGET0);
            }
            dual = true;
        }
    }
    if dual {
        if p.mrt_mask & 3 != 3 {
            return Err(super::drawstate::refusal::BLEND_DUAL_NO_SECOND_EXPORT);
        }
        for slot in 2..count {
            if tgt.colors[slot].is_some() && p.mrt_mask >> slot & 1 != 0 && sel.mask(slot) != 0 {
                return Err(super::drawstate::refusal::BLEND_DUAL_OTHER_TARGET_WRITTEN);
            }
        }
        let typed = if p.mrt_split & 1 != 0 { FormKey::pack([(0, class_of(0)? as u8)]) } else { 0 };
        return Ok(Some((typed, true)));
    }
    let mut classes = 0u16;
    for slot in 0..count {
        // A packed target (`ColorTarget::swz`, covcb2t2r2b) writes one unsigned output of the element's bytes whatever class the program's
        // data has (`rdna::translate::mrt_slot_classes`); the data must be of the class its number type reads (the float and normalized
        // and scaled types read floats, UINT unsigned, SINT signed values) or the draw is `mrt_class_mismatch`, as for any slot.
        if p.mrt_mask >> slot & 1 != 0 && let Some(pack) = tgt.colors[slot].and_then(|t| rdna::translate::cbpack::plan_of(t.swz)) {
            let want = match pack.num {
                rdna::translate::cbpack::Num::Uint => 2,
                rdna::translate::cbpack::Num::Sint => 1,
                _ => 0,
            };
            if u32::from(p.mrt_classes[slot]) >> want & 1 == 0 {
                return Err(refusal::MRT_CLASS_MISMATCH);
            }
            continue;
        }
        if tgt.colors[slot].is_none() || p.mrt_mask >> slot & 1 == 0 || p.mrt_split >> slot & 1 == 0 {
            continue;
        }
        let class = class_of(slot)?;
        if u32::from(p.mrt_classes[slot]) >> class & 1 == 0 {
            classes |= FormKey::pack([(slot, class as u8)]);
        }
    }
    Ok((classes != 0).then_some((classes, false)))
}

/// Vulkan still sees every factor in the pipeline state. Remove SRC1 only
/// where its components cannot be read by the equation the draw issues.
fn drop_inactive_dual_sources(state: &mut EmitState) {
    use vk::{BlendFactor as F, BlendOp as O};
    let remove = |factor: &mut F| {
        if super::drawstate::dual_source(*factor) {
            *factor = F::ONE;
        }
    };
    for blend in state.colors.iter_mut().filter(|blend| blend.enable) {
        let mask = blend.write_mask.as_raw();
        if mask & 7 == 0 || matches!(blend.color.2, O::MIN | O::MAX) {
            remove(&mut blend.color.0);
            remove(&mut blend.color.1);
        }
        if mask & 8 == 0 || matches!(blend.alpha.2, O::MIN | O::MAX) {
            remove(&mut blend.alpha.0);
            remove(&mut blend.alpha.1);
        }
    }
}

fn suppress_draw_color(state: &mut EmitState, select: &mut ColorSelect) {
    select.write_masks = 0;
    for blend in &mut state.colors {
        blend.enable = false;
        blend.write_mask = vk::ColorComponentFlags::empty();
    }
}

/// The output forms of the pixel stage a draw needs (`rdna::translate::psout`, `FormKey::out`): the per-pixel AA masks (`pastate::aa_masks`: a `SampleMask`
/// output where the pixels of a quad differ, the covered-samples input under COVERAGE_AA_MASK_ENABLE) and the depth offset of line and point
/// primitives (`pastate::para_bias`: a `FragDepth` output). A program that exports depth itself (DB_SHADER_CONTROL.Z_EXPORT_ENABLE, bit 0) has its own
/// depth replace the offset one (the hardware offsets the interpolated depth the export then replaces), so that draw needs no form. A program ordered
/// early against its stores (`targets::ps_order` `ByGame`, `EarlyAndLate`, `EarlyOnly`) is `depth_bias_line_point_early_tests`: Vulkan applies a written
/// depth after the early tests. Per draw: the register tests of the two rules, nothing else for a draw that uses neither.
fn ps_out_need(regs: &Regs, p: &StageIo, tgt: &Targets, state: &EmitState) -> Result<rdna::translate::psout::PsOut, &'static str> {
    let reads_coverage = p.form.as_ref().is_some_and(|f| f.tr.spec.ps_input_addr & (1 << 14) != 0);
    let aa = super::pastate::aa_masks(regs, tgt.raster.samples, reads_coverage);
    let bias = super::pastate::para_bias(regs, state.topology, tgt.depth.is_some())?;
    let bias = if bias.is_some() {
        super::pastate::bias_for_program(bias, targets::ctx(regs, 0x2880C), p.writes_memory != Some(false), crate::gpu::offer_modes::current().early_and_late)?
    } else {
        None
    };
    Ok(rdna::translate::psout::PsOut { aa, bias })
}

/// The output forms a draw with no pixel stage needs (`ps_out_need` without a program): the per-pixel AA masks as a `SampleMask` output, and the line and
/// point depth offset as a `FragDepth` output, which a generated minimal pixel stage writes (`forms::build_generated`). No program of the game's has
/// an order of tests to keep, a depth export to replace or a coverage input to narrow. Per draw: the register tests of the two rules.
pub(super) fn ps_out_need_no_pixel(regs: &Regs, samples: u32, topology: vk::PrimitiveTopology, depth: bool) -> Result<rdna::translate::psout::PsOut, &'static str> {
    let aa = super::pastate::aa_masks(regs, samples, false);
    let bias = super::pastate::para_bias(regs, topology, depth)?;
    Ok(rdna::translate::psout::PsOut { aa, bias })
}

/// CB_BLEND_RED, GREEN, BLUE and ALPHA (f32 bits): the blend constants.
fn blend_constants(regs: &Regs) -> [u32; 4] {
    [0x28414, 0x28418, 0x2841C, 0x28420].map(|a| targets::ctx(regs, a))
}

/// The folds of the pixel stage's colour exports a draw needs (covcb2b2, covcb2b3, `rdna::translate::AlphaFolds`): one for each written, blending slot
/// with CB_COLORn_ATTRIB.FORCE_DST_ALPHA_1 whose blend is not an equation alone (`drawstate::forced_dst_alpha_plan`), and one for each written slot that
/// is an 8_8_8_8 UNORM attachment of a DEGAMMA_ENABLE draw beside a logic operation (`targets::degamma_logic`: the colour is sRGB encoded). None for
/// every draw whose slots are served by the stored form. A fold that makes the second source (`AlphaFold::carry`) or reads the program's second export is
/// Vulkan's second input of the blend of slot 0 only (the unit of Location 0): on a later slot it is `blend_dual_source_not_target0`. Per draw: a
/// compare of at most 8 slots; for a slot with the bit set, the equation and its fold (a few compares).
fn fold_need(regs: &Regs, tgt: &Targets, state: &EmitState, sel: ColorSelect) -> Result<Option<rdna::translate::AlphaFolds>, &'static str> {
    use rdna::translate::{AlphaFold, AlphaFolds, FoldFactor, FoldOp, FoldRgb};
    let mut folds: [Option<AlphaFold>; 8] = [None; 8];
    let degamma = targets::ctx(regs, 0x28808) & (1 << 3) != 0;
    for i in 0..tgt.color_count() {
        let Some(target) = tgt.colors[i] else { continue };
        if sel.mask(i) == 0 {
            continue;
        }
        let mut member: Option<AlphaFold> = None;
        if state.colors[i].enable {
            let attrib = targets::ctx(regs, 0x28C74 + 0x3C * i as u32);
            if attrib & super::drawstate::FORCE_DST_ALPHA_1 != 0
                && let Ok(equation) = tables::blend_equation(targets::ctx(regs, 0x28780 + 4 * i as u32))
            {
                let (_, fold) = super::drawstate::forced_dst_alpha_plan(equation, target.format, attrib, sel.mask(i), blend_constants(regs), i)?;
                if let Some(f) = fold {
                    // The second source is the blend unit of Location 0 only (the console's blender takes the program's export 1 for MRT0).
                    if (f.carry || f.second_used()) && i != 0 {
                        return Err(super::drawstate::refusal::BLEND_DUAL_NOT_TARGET0);
                    }
                    member = Some(f);
                }
            }
        }
        if degamma && targets::degamma_logic(regs, i as u32, targets::ctx(regs, 0x28C70 + 0x3C * i as u32)) {
            let zero = FoldFactor { constant: 0, slope: 0, second: 0 };
            member = Some(match member {
                Some(f) => AlphaFold { srgb: 1 << i, ..f },
                None => AlphaFold { slot: i as u8, clamp: 0, op: FoldOp::Pass, src: zero, dst: zero, rgb_saturate: false, srgb: 1 << i, carry: false, rgb_mul: FoldRgb::None },
            });
        }
        folds[i] = member;
    }
    Ok(AlphaFolds::of(folds.into_iter().flatten()))
}

fn instance_slot_of(issue: &Issue, pair: &StagePair) -> Result<Option<u8>, &'static str> {
    instance_slot_for(matches!(issue, Issue::Indirect { .. }), pair)
}

/// [`instance_slot_of`] for a draw known to be indirect or not.
fn instance_slot_for(indirect: bool, pair: &StagePair) -> Result<Option<u8>, &'static str> {
    instance_location::<false>(pair, InstanceLocation::Program { indirect }).value
}

#[derive(Clone, Copy)]
enum InstanceLocation {
    Program { indirect: bool },
    IndirectPacket(u32),
}

#[inline]
fn instance_location<const OBSERVE: bool>(
    pair: &StagePair, location: InstanceLocation,
) -> ProductionCheck<Result<Option<u8>, &'static str>> {
    let result = admit_instance_location(&mut rdna::seal::Evaluation::off(), pair, location);
    ProductionCheck::new::<OBSERVE>("draw.rs::instance_location", result,
        |result| result.as_ref().map(|_| ()).map_err(|&name| name))
}

#[inline]
fn instance_location_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, pair: &StagePair, location: InstanceLocation,
) -> Result<Option<u8>, &'static str> {
    let decoded = match pair.instance {
        Instance::Unread => Err(refusal::INSTANCE_SLOT_UNREAD),
        Instance::NoSlot => Ok(None),
        Instance::Slot(slot) => Ok(Some(slot)),
    };
    // The direct draw passes the declared user word as its first instance.
    if matches!(location, InstanceLocation::Program { indirect: false }) {
        return rdna::decide!(P, evaluation, "draw.stage.instance_location.direct", Ok(decoded.ok().flatten()));
    }
    let slot = match decoded {
        Ok(slot) => slot,
        Err(reason) => return rdna::decide!(P, evaluation, "draw.stage.instance_location.unread", Err(reason)),
    };
    match location {
        InstanceLocation::Program { .. } if pair.slot_check.is_some_and(|proof| proof != Ok(slot)) => {
            rdna::decide!(P, evaluation, "draw.stage.instance_location.header_conflict", Err(refusal::INSTANCE_SLOT_UNREAD))
        }
        InstanceLocation::Program { .. } => {
            rdna::decide!(P, evaluation, "draw.stage.instance_location.header_agrees", Ok(slot))
        }
        InstanceLocation::IndirectPacket(word) if word == 0 || slot.is_some_and(|slot| word == GS_USER_DATA + u32::from(slot)) => {
            rdna::decide!(P, evaluation, "draw.stage.instance_location.packet_agrees", Ok(slot))
        }
        InstanceLocation::IndirectPacket(_) => {
            rdna::decide!(P, evaluation, "draw.stage.instance_location.packet_conflict", Err(refusal::INDIRECT_START_INSTANCE_LOC_MISMATCH))
        }
    }
}

#[inline]
fn admit_instance_location<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, pair: &StagePair, location: InstanceLocation,
) -> Result<Option<u8>, &'static str> {
    let result = instance_location_predicate(evaluation, pair, location);
    rdna::consume_decision!(P, evaluation, "draw.stage.instance_location.consume", result)
}

#[inline]
fn instance_location_at<const OBSERVE: bool>(
    pair: &StagePair, location: InstanceLocation, visit: Option<&mut DrawVisit<'_>>,
) -> Result<Option<u8>, &'static str> {
    if OBSERVE && let Some(visit) = visit {
        let class = match location {
            InstanceLocation::Program { indirect: false } => "direct_program",
            InstanceLocation::Program { indirect: true } => "indirect_program",
            InstanceLocation::IndirectPacket(_) => "indirect_packet",
        };
        if let Some(mut evaluation) = survey_seal::exact(visit, survey_seal::INSTANCE_LOCATION, class,
            "prepared vertex header and packet form", 0)
        {
            return admit_instance_location(&mut evaluation, pair, location);
        }
    }
    instance_location::<false>(pair, location).value
}

/// What a stage's preparation reads: guest words through the walk's arena, and the image store (whether a sampled image
/// is a depth view).
pub struct StageMem<'a> {
    pub arena: &'a dyn super::issue::seam::Arena,
    pub images: &'a dyn super::issue::seam::ImageStore,
    /// The frame's number of the submission the draw is in (`Arena::submission`): the page versions it sees. None: no numbering.
    pub sub: Option<u32>,
    /// The shader store: the pairs a stage whose image descriptors a shader of the frame wrote takes its specs from (None: none).
    pub shaders: Option<&'a dyn super::issue::seam::ShaderStore>,
}

/// One resource a stage's code stores to, as its plan names it: the descriptor words are still to be read (by the
/// user data and the program's address).
#[derive(Clone, Debug)]
pub struct CodeStore {
    pub kind: rdna::analysis::ResKind,
    pub proven_extent: Option<u32>,
    pub proven_index: u32,
    pub dwords: Vec<rdna::analysis::Prov>,
    pub user: Vec<u32>,
    pub code_base: u64,
}

/// The stage of a draw program `Stages::code_only` reads: the vertex (NGG) program of `SPI_SHADER_PGM_LO_ES`/`HI_ES`
/// or the pixel program of `SPI_SHADER_PGM_LO_PS`/`HI_PS`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgramStage {
    Vertex,
    Pixel,
}

/// A stage program whose bytes the arena could not supply at all: its stage, guest address and the length the read
/// asked for (`stagedecode::missing_program_len`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MissingProgram {
    pub stage: ProgramStage,
    pub base: u64,
    pub len: u64,
}

/// Why `Stages::code_only` has no answer: the refusal's name and, when it is a program the arena could not supply,
/// that program's range. The range is what the read already held; it changes no refusal and no order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodeRefusal {
    pub refusal: &'static str,
    pub missing: Option<MissingProgram>,
}

impl From<&'static str> for CodeRefusal {
    fn from(refusal: &'static str) -> Self {
        Self { refusal, missing: None }
    }
}

/// Where a draw's stages come from.
pub trait Stages {
    fn take_table_census(&mut self) -> Option<super::compute::TableExtentCounts> { None }
    fn take_census_rows(&mut self) -> allwhy::CensusRows { Default::default() }

    fn observe_binding_ranges(&self, _regs: &Regs, _mem: &StageMem<'_>, _unrun: Option<super::issue::seam::BookRef<'_>>, capture: &allwhy::what_if::wifrange::Capture<'_>) {
        use allwhy::what_if::wifrange::{RangeRule, Watch};
        capture.unknown(RangeRule::ResourcePlan, "stage_binding_visitor_unavailable");
    }
    fn what_if_stages(&self, _at: At, _regs: &Regs, _mem: &StageMem<'_>, _instance_table: bool, _unrun: Option<super::issue::seam::BookRef<'_>>, _scope: &mut allwhy::what_if::Scope) {}

    /// The draw's two stages from its registers; `mem` is what the lane reads guest words and the frame's surfaces from.
    fn prepare(&mut self, regs: &Regs, mem: &StageMem<'_>) -> Result<StagePair, &'static str>;

    fn prepare_selected(
        &mut self, regs: &Regs, mem: &StageMem<'_>, _: &super::reader::GraphicsSelections, cover: bool,
    ) -> Result<StagePair, &'static str> {
        if cover { self.prepare_depth_cover(regs, mem) } else { self.prepare(regs, mem) }
    }
    /// A tessellation draw's stages (`tess::route` gave `form`): the domain program as the stored tessellation evaluation form in the vertex slot of the
    /// pair, and the hull pass. `max_invocations` is the device's `maxComputeWorkGroupInvocations`. A source of stages that has none refuses by name.
    fn prepare_tess(&mut self, _regs: &Regs, _mem: &StageMem<'_>, _form: &tess_form::TessForm, _max_invocations: u32) -> Result<(StagePair, super::stagedecode::HullStage), &'static str> {
        Err("tess_stages_unavailable")
    }
    /// Resolve deferred proofs from the two already bound stages. No new stage preparation or guest reads.
    fn color_opening_cover(&mut self, _pair: &StagePair) -> Option<(StageCover, StageCover)> { None }
    /// Prepare stages with cached depth and stencil evidence for saved replay.
    fn prepare_depth_cover(&mut self, regs: &Regs, mem: &StageMem<'_>) -> Result<StagePair, &'static str> {
        self.prepare(regs, mem)
    }
    fn prepare_what_if(&mut self, regs: &Regs, mem: &StageMem<'_>, depth_cover: bool, _visit: &mut DrawVisit<'_>,
        _translation_stop: &mut Option<allwhy::what_if::translation_seal::Refused>,
        _capture: Option<&allwhy::what_if::wifrange::Capture<'_>>) -> Result<StagePair, &'static str> {
        if depth_cover {
            self.prepare_depth_cover(regs, mem)
        } else {
            self.prepare(regs, mem)
        }
    }

    fn prepare_range_replay(
        &mut self, regs: &Regs, mem: &StageMem<'_>, cover: bool, _: &allwhy::what_if::wifrange::Capture<'_>,
    ) -> Result<StagePair, &'static str> {
        if cover { self.prepare_depth_cover(regs, mem) } else { self.prepare(regs, mem) }
    }
    /// The detail of the last refusal of `prepare`, when the lane keeps one.
    fn last_refusal(&self) -> Option<&'static str> {
        None
    }
    /// What the draw's stages write, from their code alone (no resolved descriptors, no translation): the program of
    /// each stage is read, and a write no descriptor bounds names its cause. A stage whose code stores nothing is
    /// absent from the answer. Used for a draw whose stages did not prepare (`note_skipped_writes`).
    fn code_only(&mut self, _regs: &Regs, _mem: &StageMem<'_>) -> Result<Vec<CodeStore>, CodeRefusal> {
        Err(CodeRefusal::from("draw_stages_unprepared"))
    }
    /// Whether the code of every stage of the draw is a closed program that stores nothing (no store, atomic or write of any
    /// kind, bounded or not): such a draw writes nothing through its stages, whatever it binds. False when a stage cannot be read
    /// or stores. The answer for a program is kept by its code hash. Used for a draw that does not run (`note_skipped_writes`).
    fn stores_nothing(&mut self, _regs: &Regs, _mem: &StageMem<'_>) -> bool {
        false
    }
    /// The next frame of a session starts.
    fn begin_frame(&mut self) {}
    /// `--run-all` (a replay only): a word the save does not prove is read as the arena holds it, and the lane names the
    /// taint from the ranges the stage's `reads` lists. Off by default.
    fn set_run_all(&mut self, _on: bool) {}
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
    /// A sampled view in `layout`: the layout the draw's declared use leaves the image in ([`sampled_layout`]).
    Image { binding: u32, view: vk::ImageView, layout: vk::ImageLayout },
    StorageImage { binding: u32, view: vk::ImageView },
    Sampler { binding: u32, sampler: vk::Sampler },
    /// A sampled view of the draw's own depth target, written with layout DEPTH_STENCIL_READ_ONLY_OPTIMAL (the layout
    /// the draw's `Use::Depth { write: false }` leaves the image in).
    DepthRead { binding: u32, view: vk::ImageView },
}

/// The Vulkan side of the lane: every call records into the command buffer `cb` the recorder hands out.
pub trait DrawDevice {
    fn caps(&self) -> Capabilities;
    /// The device's maxFramebufferWidth and maxFramebufferHeight: the largest render area of a rendering instance.
    fn max_framebuffer(&self) -> (u32, u32);
    fn min_storage_alignment(&self) -> u64;
    fn max_storage_range(&self) -> u64 { u64::MAX }
    fn null_storage(&self) -> bool { true }
    fn min_uniform_alignment(&self) -> u64;
    /// A host-written block of dwords the draw reads (SGPR data). Never reused within the frame.
    fn upload(&mut self, words: &[u32], align: u64) -> Result<BufRef, &'static str>;
    fn upload_resolved(&mut self, _cb: vk::CommandBuffer, _words: &[u32], _align: u64) -> Result<BufRef, &'static str> {
        Err(resolve::refusal::RESOLVER_UNAVAILABLE)
    }
    /// Whether `resolve_loads` of `jobs` jobs, now, would join the open batch of resolves (record no dispatch, so it may be
    /// recorded inside a rendering instance: `Resolver::joins`).
    fn resolve_joins(&self, _cb: vk::CommandBuffer, _stamp: resolve::Stamp, _jobs: usize, _ring: u64, _runs: &super::issue::arena::DeviceRuns, _uses: bool) -> bool {
        false
    }
    /// Records the resolve of the jobs of a draw as part of a batch: Ok(true) when it recorded the batch's dispatch (outside a
    /// rendering instance), Ok(false) when it joined the open batch (nothing recorded).
    #[allow(clippy::too_many_arguments)]
    fn resolve_loads(&mut self, _cb: vk::CommandBuffer, _jobs: &[Job], _stamp: resolve::Stamp, _at: &At, _ring: u64, _runs: &super::issue::arena::DeviceRuns, _uses: bool) -> Result<bool, &'static str> {
        Err(resolve::refusal::RESOLVER_UNAVAILABLE)
    }

    #[allow(clippy::too_many_arguments)]
    fn guard_draw_bindings(
        &mut self, _io: &mut Io<'_>, _cb: vk::CommandBuffer, _resolver: super::resource::Operation,
        _consumer: super::resource::Operation, _args: resolve::validation::GuardArgs, _inputs: &[super::resource::Input],
        _jobs: &[Job], _runs: &super::issue::arena::DeviceRuns, _ring: u64,
        _tables: &resolve::validation::DrawLookupTables,
    ) -> Result<resolve::validation::GuardedWork, &'static str> {
        Err("gpu_lookup_validation_unavailable")
    }

    fn draw_guarded(&mut self, _cb: vk::CommandBuffer, _guard: resolve::validation::GuardedWork) -> Result<(), &'static str> {
        Err("gpu_lookup_validation_unavailable")
    }

    /// Records the resolve of jobs that read what the jobs of the same draw (recorded just before by `resolve_loads`) wrote: the open batch is ended, so they
    /// are a batch of their own, dispatched after it with the barriers between (the scanning index form's second phase). Outside a rendering instance.
    #[allow(clippy::too_many_arguments)]
    fn resolve_second_phase(&mut self, _cb: vk::CommandBuffer, _jobs: &[Job], _stamp: resolve::Stamp, _at: &At, _ring: u64, _runs: &super::issue::arena::DeviceRuns, _uses: bool) -> Result<bool, &'static str> {
        Err(resolve::refusal::RESOLVER_UNAVAILABLE)
    }

    fn resolve_picture_loads(&mut self, _cb: vk::CommandBuffer, _jobs: &[Job], _stamp: resolve::Stamp, _at: &At, _ring: u64, _runs: &super::issue::arena::DeviceRuns, _picture_ring: u64, _evidence: Option<resolve::PictureJobEvidence<'_>>) -> Result<bool, &'static str> {
        unreachable!("picture resolution requires the replay draw device")
    }

    /// Whether commands recorded for this device run on the replay's Vulkan device. A table probe resolver
    /// writes its completion marker into the command buffer, so a device with no real recorder skips it.
    fn records_table_probe(&self) -> bool {
        false
    }

    fn resolve_table_probe(&mut self, _cb: vk::CommandBuffer, _jobs: &[Job], _stamp: resolve::Stamp, _at: &At, _ring: u64, _runs: &super::issue::arena::DeviceRuns, _uses: bool, _picture_ring: Option<u64>, _marker: u64, _evidence: Option<resolve::PictureJobEvidence<'_>>) -> Result<(bool, Option<resolve::TexturePublication>), &'static str> {
        Err("table_probe_resolver_unavailable")
    }
    /// The device address of `buffer` (a stage that reads its buffers by address, `Addressing`).
    fn address_of(&mut self, _buffer: vk::Buffer) -> Result<u64, &'static str> {
        Err(refusal::BUFFER_UNRESOLVED)
    }
    /// Sets the vertex input state and binds the vertex buffers of `input` (`vkCmdSetVertexInputEXT`, `vkCmdBindVertexBuffers2`).
    fn set_vertex_input(&mut self, _cb: vk::CommandBuffer, _input: &super::vtxin::VertexInput) -> Result<(), &'static str> {
        Err(super::fmtbuf::refusal::VERTEX_INPUT_UNAVAILABLE)
    }
    /// The device's limits for vertex attributes and texel buffers (`fmtbuf::Limits`).
    fn fmt_limits(&self) -> super::fmtbuf::Limits {
        super::fmtbuf::Limits::GUARANTEED
    }
    /// Whether the device gives a buffer of this format the features (`vkGetPhysicalDeviceFormatProperties`, buffer features).
    fn buffer_format_supports(&self, _format: vk::Format, _features: vk::FormatFeatureFlags) -> bool {
        true
    }
    /// The engine's tessellation rings of this device (`tess::EngineRings`): made at the first call, its device address. Each draw device has its own (a live
    /// engine's frames in flight never share one); a device that cannot make them, or has no tessellation, refuses by name.
    fn tess_rings(&mut self) -> Result<u64, &'static str> {
        Err(tess::DEVICE_UNSUPPORTED)
    }
    /// A shader object of the engine's own for a tessellation draw (`tess::ObjectKind`), made from SPIR-V `words` (the caller keeps the handle and asks once for
    /// each kind and words). `wave64`: the hull pass's wave size (its compute object's subgroup size). Owned by the device.
    fn tess_object(&mut self, _kind: tess::ObjectKind, _words: &[u32], _wave64: bool) -> Result<vk::ShaderEXT, &'static str> {
        Err(tess::DEVICE_UNSUPPORTED)
    }
    /// Binds a tessellation draw's stages: the generated first stage, the pixel stage, the generated control stage and the game's domain program.
    fn bind_tess_shaders(&mut self, _cb: vk::CommandBuffer, _vertex: vk::ShaderEXT, _pixel: Option<vk::ShaderEXT>, _control: vk::ShaderEXT, _evaluation: vk::ShaderEXT) {}
    /// The dynamic state only a tessellation draw sets: the patch size (1: the generated first stage makes one control point a patch), and the domain origin
    /// (the pipeline default, upper left), and the patch list topology.
    fn tess_state(&mut self, _cb: vk::CommandBuffer) {}
    /// Dispatches the hull pass (`shader`, a compute object) over `groups` thread groups, with the bindless table bound at the compute bind point.
    fn hull_dispatch(&mut self, _cb: vk::CommandBuffer, _shader: vk::ShaderEXT, _layout: vk::PipelineLayout, _groups: u32) {}
    /// A barrier of a tessellation draw's chunk (`tess::record_barrier`).
    fn tess_barrier(&mut self, _cb: vk::CommandBuffer, _barrier: tess::Barrier) {}
    /// The device address of the zero page (what a read outside a resource's range loads from; `tr::ADDR_HEADER_DWORDS`): made once.
    fn zero_page(&mut self) -> Result<u64, &'static str> {
        Err(refusal::BUFFER_UNRESOLVED)
    }
    /// Whether a descriptor or a vertex buffer binding may be null (Vulkan robustness2 `nullDescriptor`: reads return zero, writes are
    /// discarded). A V# of no records is bound so (RDNA 2 ISA Tables 33 and 35: every access of an empty range is out of range).
    fn null_descriptors(&self) -> bool {
        false
    }
    fn begin_rendering(&mut self, cb: vk::CommandBuffer, views: &PassViews);
    /// A draw's HTILE shading rate could not be given by an attachment: counted (`vrs_htile_rate_full`).
    fn note_vrs_htile_full(&mut self) {}
    /// Opens (or widens) the fault window of the open instance (covdbz5, `images/prtfault.rs`): fills pixel rectangles of its depth (`false`) or
    /// stencil (`true`) attachment with the value a page that is not resident reads under FAULT_ONE (depth 1.0, stencil 0xFF), over `layers` layers
    /// from the view's first, and takes the rectangles to be cleared back to the value a missing page holds on the dense route (0.0 and 0) before the
    /// instance ends, whoever ends it. Each rectangle is `[x0, y0, x1, y1)` inside the render area. Nothing in the default (a device that records
    /// nothing).
    fn fault_window_fill(&mut self, _cb: vk::CommandBuffer, _fills: &[(bool, [u32; 4])], _layers: u32) {}
    /// Closes part of the window now (a draw that writes a plane's non-resident pixels without being cut): the rectangles are cleared back to the
    /// value of a missing page and are no longer cleared when the instance ends.
    fn fault_window_restore(&mut self, _cb: vk::CommandBuffer, _fills: &[(bool, [u32; 4])], _layers: u32) {}
    /// The scratch round trip's copies (covdbz6, `images/prtfault.rs`, `draw/prtscratch.rs`): `vkCmdCopyImage` of each region of `copies` from `src` (in
    /// TRANSFER_SRC_OPTIMAL) to `dst` (TRANSFER_DST_OPTIMAL), the same layer and rectangle in both images, outside a rendering instance. Nothing in the
    /// default (a device that records nothing).
    fn ds_copy(&mut self, _cb: vk::CommandBuffer, _src: vk::Image, _dst: vk::Image, _copies: &[DsCopy]) {}
    /// Fills rectangles of the open instance's depth (`stencil` false: `depth`) or stencil (`stencil_value`) attachment with the value the scratch holds over
    /// the pages that are not resident, `(layer, [x0, y0, x1, y1])` each, the layer counted from the view's first (`vkCmdClearAttachments`). Nothing in the
    /// default.
    fn fault_clear_values(&mut self, _cb: vk::CommandBuffer, _stencil: bool, _depth: f32, _stencil_value: u32, _rects: &[(u32, [u32; 4])]) {}
    fn end_rendering(&mut self, cb: vk::CommandBuffer);
    fn begin_tracked_rendering(&mut self, cb: vk::CommandBuffer, views: &PassViews, _color_end: Option<&Arc<color_pass::End>>) {
        self.begin_rendering(cb, views);
    }
    fn end_tracked_rendering(&mut self, cb: vk::CommandBuffer, color_end: Option<&Arc<color_pass::End>>) {
        self.end_rendering(cb);
        if let Some(end) = color_end {
            end.finish();
        }
    }
    /// Whether the rendering instance this device began in `cb` is still open. A live engine ends an instance from outside the draw
    /// lane (a batch end, a CP operation, an image barrier: none can be recorded inside one), so the lane's own `rendering` flag can
    /// be stale; the replay's device never ends one but through the lane, and always answers true.
    fn rendering_open(&self, _cb: vk::CommandBuffer) -> bool {
        true
    }
    /// A draw is about to be prepared: nothing of it is recorded yet and no command buffer is held. A live engine rotates its
    /// per-frame resources here (`live_draw`), or refuses the draw by name when the next set is still in use by the device.
    fn draw_start(&mut self) -> Result<(), &'static str> {
        Ok(())
    }
    /// Whether the logical device enabled ordered pixel interlock.
    fn pixel_interlock(&self) -> bool {
        crate::gpu::offer_modes::current().pixel_interlock
    }
    /// A live engine's flip: the device moves to the next frame's resources, once the device is done with them (nothing for the
    /// replay's device, which starts over in `begin_frame`).
    fn flipped(&mut self) {}
    /// The rendering-instance leaf a live device shares with its queue's recorder (`live_draw::RenderLeaf`).
    fn leaf(&self) -> Option<Arc<super::live_draw::RenderLeaf>> {
        None
    }
    /// The state commands from `old` to `new`.
    fn set_state(&mut self, cb: vk::CommandBuffer, old: Option<&EmitState>, new: &EmitState);
    /// Binds the draw's stages; `geometry` is the rect form's geometry object (null for every other draw: the slot is bound empty).
    fn bind_shaders(&mut self, cb: vk::CommandBuffer, vertex: vk::ShaderEXT, pixel: Option<vk::ShaderEXT>, geometry: vk::ShaderEXT);
    /// The mesh form of a geometry-set draw (`vgt_gs`): `mesh` is the shader object of the mesh stage, the vertex stage (and the geometry stage) are bound
    /// empty, the pixel stage as `bind_shaders`. A device without the mesh stage records nothing (a draw never gets here without `caps().mesh`).
    fn bind_mesh_shaders(&mut self, _cb: vk::CommandBuffer, _mesh: vk::ShaderEXT, _pixel: Option<vk::ShaderEXT>) {}
    /// One mesh draw (`vkCmdDrawMeshTasksEXT(groups, instances, 1)`): the workgroups of the draw in x, its instances in y.
    fn draw_mesh(&mut self, _cb: vk::CommandBuffer, _groups: u32, _instances: u32) {}
    fn push_descriptors(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, writes: &[DescWrite]);
    /// The same writes for a program whose set layout is not a push layout (more descriptors than `maxPushDescriptors`
    /// guarantees, an image table's 64 images): written into a set allocated for the draw and bound. Refused by name when no
    /// set can be had.
    fn bind_set(&mut self, _cb: vk::CommandBuffer, _layout: vk::PipelineLayout, _set_layout: vk::DescriptorSetLayout, _at: u32, _writes: &[DescWrite]) -> Result<(), &'static str> {
        Err(cs_refusal::DESCRIPTOR_SET_UNAVAILABLE)
    }
    /// The 8-byte SGPR push range: the dword offsets of the vertex and the pixel stage's data.
    fn push_sgpr_bases(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, bases: [u32; 2]);
    /// A bindless program (`GraphicsProgram::bindless`): binds the bindless table as set 0, once for a command buffer.
    fn bind_bindless_set(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout) {
        let _ = (cb, layout);
    }
    /// A bindless program's push set (set 1); the default is `push_descriptors`.
    fn push_descriptors_bindless(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, writes: &[DescWrite]) {
        self.push_descriptors(cb, layout, writes);
    }
    /// A bindless program's fixed push range (`bindless::PUSH_RANGE`): the two stages' SGPR bases, the draw's sequence number
    /// and the GPU refusal ring's address. The default is `push_sgpr_bases`.
    fn push_bindless_constants(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, bases: [u32; 2], seq: u32, queue: u32, ring: u64, gate: u64, sgpr: [u64; 2]) {
        let _ = (seq, queue, ring, gate, sgpr);
        self.push_sgpr_bases(cb, layout, bases);
    }
    fn draw(&mut self, cb: vk::CommandBuffer, vertices: u32, instances: u32);
    /// A direct draw with a GE_INDX_OFFSET other than 0 (`index_offset_of`): indexed, `vertex_offset` is the draw's `vertexOffset`; not indexed it is
    /// the `firstVertex` (the same bits). `count` is the index or vertex count, `first_instance` as `draw_first`. No default body: a device that
    /// cannot record it must say so, never draw without the offset.
    fn draw_offset(&mut self, cb: vk::CommandBuffer, indexed: bool, count: u32, instances: u32, first_instance: u32, vertex_offset: i32);
    /// `draw` with a first instance (`gl_BaseInstance`): a direct draw of a vertex stage that takes the start instance from a user
    /// word (`Spec::base_instance_sgpr`) passes that word. A device that cannot record it draws from instance 0.
    fn draw_first(&mut self, cb: vk::CommandBuffer, vertices: u32, instances: u32, _first_instance: u32) {
        self.draw(cb, vertices, instances);
    }
    /// Binds the index buffer: `offset` bytes into `buffer`, indices of type `ty`.
    fn sized_index_binding(&self) -> bool;
    fn bind_index(&mut self, cb: vk::CommandBuffer, range: BufRef, ty: vk::IndexType);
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
    /// Whether the device can take a dual-source blend: `maxFragmentDualSrcAttachments` of at least 1 (`dualSrcBlend` is a required
    /// device feature, `vk/mod.rs`).
    fn dual_source_ok(&self) -> Result<(), &'static str> {
        Ok(())
    }
    /// `count` records of 20 bytes `stride` apart from `buffer` at `offset`.
    fn draw_indexed_indirect(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count: u32, stride: u32);
    /// `count` records of 16 bytes `stride` apart from `buffer` at `offset`.
    fn draw_indirect(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count: u32, stride: u32);
    /// As `draw_indexed_indirect`, with the count `min(the word at count_buffer + count_offset, max)`.
    #[allow(clippy::too_many_arguments)]
    fn draw_indexed_indirect_count(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count_buffer: vk::Buffer, count_offset: u64, max: u32, stride: u32);
    /// As `draw_indirect`, with the count `min(the word at count_buffer + count_offset, max)`.
    #[allow(clippy::too_many_arguments)]
    fn draw_indirect_count(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count_buffer: vk::Buffer, count_offset: u64, max: u32, stride: u32);
    /// Whether the device was brought up with `drawIndirectCount` (core 1.2).
    fn has_draw_indirect_count(&self) -> bool {
        false
    }
    /// A place for `bytes` of indirect arguments in the frame's ring (`Resolver::args_alloc`): (buffer, offset, device address).
    fn args_alloc(&mut self, _bytes: u64) -> Result<(vk::Buffer, u64, u64), &'static str> {
        Err(resolve::refusal::RESOLVER_UNAVAILABLE)
    }
    fn args_alloc_readback(&mut self, bytes: u64) -> Result<(vk::Buffer, u64, u64), &'static str> {
        self.args_alloc(bytes)
    }
    /// The device address of a buffer (0: none).
    fn buffer_address(&self, _buffer: vk::Buffer) -> u64 {
        0
    }
    /// Look up or bind a draw table's CPU-known entries in the native descriptor set.
    fn image_table_slots(&mut self, binding: u32, classed: Option<[u32; 3]>, entries: &[super::bindless::TableEntry]) -> Result<(Vec<u32>, Vec<(u32, String, u64)>), &'static str> {
        super::bindless::table_block(binding, classed, entries)
    }
    /// The index of a sampler with the mapping a table's image needs.
    fn table_sampler_slot(&mut self, binding: u32, sampler: vk::Sampler, key: super::bindless::Key) -> Result<u32, &'static str> {
        let slot = super::bindless::table().map_err(|_| super::bindless::UNAVAILABLE)?.sampler(sampler, Some(key))?;
        if slot.binding != binding {
            return Err(super::bindless::BINDING_DIFFERS);
        }
        Ok(slot.index)
    }
    /// The next frame of a session starts (the last was submitted and waited for): data given out by `upload` may be reused.
    fn begin_frame(&mut self) {}
    /// Gives a block of `dwords` its place in the data ring (as `upload` would) without writing it: the descriptor check
    /// patches the block through its address before the draw, and `fill` writes the rest when the draw's data is built.
    fn reserve(&mut self, dwords: usize, align: u64) -> Result<BufRef, &'static str> {
        let _ = (dwords, align);
        Err(refusal::SGPR_RING_FULL)
    }
    /// Writes the words of a block reserved with `reserve`.
    fn fill(&mut self, at: BufRef, words: &[u32]) {
        let _ = (at, words);
    }
    /// The loop watchdog's buffer, `WATCHDOG_SLOTS` slots of `WATCHDOG_SLOT_BYTES` (made at the first call).
    #[cfg(feature = "loop-watchdog")]
    fn watchdog(&mut self) -> Result<vk::Buffer, &'static str> {
        Err(cs_refusal::WATCHDOG_UNAVAILABLE)
    }
}

/// Bytes of the SGPR data ring: a draw's stages take a few KiB each.
const RING_BYTES: u64 = 16 << 20;
/// A live segment is started over at a draw's start once more than this of its data ring is used (three quarters).
const RING_PRESSED: u64 = RING_BYTES / 4 * 3;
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
            DescWrite::Image { view, layout, .. } => [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: layout }],
            DescWrite::StorageImage { view, .. } => [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: vk::ImageLayout::GENERAL }],
            DescWrite::DepthRead { view, .. } => [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL }],
            DescWrite::Sampler { sampler, .. } => [vk::DescriptorImageInfo { sampler, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }],
            _ => [vk::DescriptorImageInfo::default()],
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
        })
        .collect();
    f(&sets)
}

/// The real device: the process's Vulkan context and its shader-object device (`ctx().direct`).
pub struct VkDraw {
    ring: vk::Buffer,
    mapped: *mut u8,
    used: u64,
    /// The frame's ordinary (non-push) descriptor sets (`setpool`): a plain program with more descriptors than a push set holds.
    sets: super::setpool::SetPool,
    resolver: resolve::Resolver,
    lookup: Option<resolve::validation::SharedLookup>,
    /// The loop watchdog's buffer (`WATCHDOG_SLOTS` slots), made at the first draw that has a loop.
    #[cfg(feature = "loop-watchdog")]
    watchdog: Option<vk::Buffer>,
    /// The zero page (`ZERO_PAGE_BYTES` of zeros in host-visible, addressable memory), made at the first stage that reads by address.
    zero: Option<(vk::Buffer, u64)>,
    /// The fault window's rectangles of the open instance (`fault_window_fill`), cleared back before `end_rendering` ends it, and their layer count.
    window: Vec<(bool, [u32; 4])>,
    window_layers: u32,
    /// The engine's tessellation rings and the shader objects made for tessellation draws, made at the first tessellation draw (`tess_rings`, `tess_object`).
    tess: Option<tess::EngineRings>,
    tess_objects: Vec<vk::ShaderEXT>,
}

/// Records the clears of `fills` inside the open rendering instance of `cb`: depth `depth` over the depth rectangles and stencil `stencil` over the
/// stencil ones, `layers` layers from the view's first. Vulkan, vkCmdClearAttachments: it "executes as a drawing command, rather than a transfer
/// command, with writes performed by it executed in rasterization order"; each rectangle must be inside the render area (the caller clips them to it).
pub(super) fn record_fault_clear(cb: vk::CommandBuffer, fills: &[(bool, [u32; 4])], layers: u32, depth: f32, stencil: u32) {
    for is_stencil in [false, true] {
        let rects: Vec<vk::ClearRect> = fills.iter().filter(|f| f.0 == is_stencil).map(|f| vk::ClearRect {
            rect: vk::Rect2D { offset: vk::Offset2D { x: f.1[0] as i32, y: f.1[1] as i32 }, extent: vk::Extent2D { width: f.1[2] - f.1[0], height: f.1[3] - f.1[1] } },
            base_array_layer: 0,
            layer_count: layers.max(1),
        }).collect();
        if rects.is_empty() {
            continue;
        }
        let clear = vk::ClearAttachment {
            aspect_mask: if is_stencil { vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::DEPTH },
            color_attachment: 0,
            clear_value: vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth, stencil } },
        };
        unsafe { crate::gpu::vk::ctx().device.cmd_clear_attachments(cb, &[clear], &rects) };
    }
}

/// One region of a scratch copy: the aspect, the layer of the image (not of a view), the mip level (the same in both images, covdbz7 R2) and the pixel
/// rectangle `[x0, y0, x1, y1)` of that level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DsCopy {
    pub aspect: vk::ImageAspectFlags,
    pub layer: u32,
    pub mip: u32,
    pub rect: [u32; 4],
}

/// Records `copies` from `src` to `dst` (`DrawDevice::ds_copy`): one `vkCmdCopyImage` of all regions. Vulkan, vkCmdCopyImage: outside a render pass instance,
/// both images the same format and sample count, the aspect of each region present in both.
pub(super) fn record_ds_copy(cb: vk::CommandBuffer, src: vk::Image, dst: vk::Image, copies: &[DsCopy]) {
    if copies.is_empty() {
        return;
    }
    let regions: Vec<vk::ImageCopy> = copies.iter().map(|c| {
        let layers = vk::ImageSubresourceLayers { aspect_mask: c.aspect, mip_level: c.mip, base_array_layer: c.layer, layer_count: 1 };
        vk::ImageCopy {
            src_subresource: layers,
            src_offset: vk::Offset3D { x: c.rect[0] as i32, y: c.rect[1] as i32, z: 0 },
            dst_subresource: layers,
            dst_offset: vk::Offset3D { x: c.rect[0] as i32, y: c.rect[1] as i32, z: 0 },
            extent: vk::Extent3D { width: c.rect[2] - c.rect[0], height: c.rect[3] - c.rect[1], depth: 1 },
        }
    }).collect();
    unsafe { crate::gpu::vk::ctx().device.cmd_copy_image(cb, src, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, dst, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions) };
}

/// Records the fills of `DrawDevice::fault_clear_values` inside the open rendering instance of `cb`: one `vkCmdClearAttachments` of the aspect with a
/// rectangle per entry (Vulkan: it "executes as a drawing command, rather than a transfer command"; each rectangle inside the render area, its layer
/// counted from the view's first).
pub(super) fn record_fault_values(cb: vk::CommandBuffer, stencil: bool, depth: f32, stencil_value: u32, rects: &[(u32, [u32; 4])]) {
    if rects.is_empty() {
        return;
    }
    let rects: Vec<vk::ClearRect> = rects.iter().map(|(layer, r)| vk::ClearRect {
        rect: vk::Rect2D { offset: vk::Offset2D { x: r[0] as i32, y: r[1] as i32 }, extent: vk::Extent2D { width: r[2] - r[0], height: r[3] - r[1] } },
        base_array_layer: *layer,
        layer_count: 1,
    }).collect();
    let clear = vk::ClearAttachment {
        aspect_mask: if stencil { vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::DEPTH },
        color_attachment: 0,
        clear_value: vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth, stencil: stencil_value } },
    };
    unsafe { crate::gpu::vk::ctx().device.cmd_clear_attachments(cb, &[clear], &rects) };
}

impl Drop for VkDraw {
    /// The tessellation objects and rings die with the device that holds them (before the logical device: a draw device is dropped with its lane).
    fn drop(&mut self) {
        let c = crate::gpu::vk::ctx();
        if let Some(direct) = c.direct.as_ref() {
            for shader in self.tess_objects.drain(..) {
                unsafe { direct.destroy_form(shader) };
            }
        }
    }
}

/// Bytes of the zero page: a stage's reads outside a resource's range land in it (`rdna::translate::ADDR_HEADER_DWORDS`).
const ZERO_PAGE_BYTES: u64 = 4096;

impl VkDraw {
    pub fn new() -> Result<VkDraw, String> {
        let c = crate::gpu::vk::ctx();
        if c.direct.is_none() {
            return Err("the shader-object device is not up (direct::device::enable_tool before vk::init)".into());
        }
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::UNIFORM_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC;
        let (ring, _mem, mapped) = c.host_buffer(RING_BYTES, usage)?;
        Ok(VkDraw { ring, mapped, used: 0, sets: Default::default(), resolver: resolve::Resolver::new(), lookup: None, #[cfg(feature = "loop-watchdog")] watchdog: None, zero: None, window: Vec::new(), window_layers: 1, tess: None, tess_objects: Vec::new() })
    }
}

impl VkDraw {
    /// Whether more than three quarters of a ring this device fills is used (`live_draw::Segment`): two compares.
    pub(super) fn ring_pressed(&self) -> bool {
        self.used > RING_PRESSED || self.resolver.pressed()
    }
}

/// The writes of a push set, as set `set` of the pipeline layout.
fn push_set(cb: vk::CommandBuffer, layout: vk::PipelineLayout, set: u32, writes: &[DescWrite]) {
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
                DescWrite::Image { view, layout, .. } => [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: layout }],
                DescWrite::StorageImage { view, .. } => [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: vk::ImageLayout::GENERAL }],
                DescWrite::DepthRead { view, .. } => [vk::DescriptorImageInfo { sampler: vk::Sampler::null(), image_view: view, image_layout: vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL }],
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
                DescWrite::Image { binding, .. } | DescWrite::DepthRead { binding, .. } => vk::WriteDescriptorSet::default().dst_binding(binding).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&images[i]),
                DescWrite::StorageImage { binding, .. } => vk::WriteDescriptorSet::default().dst_binding(binding).descriptor_type(vk::DescriptorType::STORAGE_IMAGE).image_info(&images[i]),
                DescWrite::Sampler { binding, .. } => vk::WriteDescriptorSet::default().dst_binding(binding).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&images[i]),
            })
            .collect();
        unsafe { crate::gpu::vk::ctx().push_descriptors(cb, vk::PipelineBindPoint::GRAPHICS, layout, set, &sets) };
}

impl DrawDevice for VkDraw {
    fn guard_draw_bindings(
        &mut self, io: &mut Io<'_>, cb: vk::CommandBuffer, resolver: super::resource::Operation,
        consumer: super::resource::Operation, args: resolve::validation::GuardArgs, inputs: &[super::resource::Input],
        jobs: &[Job], runs: &super::issue::arena::DeviceRuns, ring: u64,
        tables: &resolve::validation::DrawLookupTables,
    ) -> Result<resolve::validation::GuardedWork, &'static str> {
        resolve::validation::guard_work_with_selection(&mut self.lookup, &mut self.resolver, io, cb, resolver,
            consumer, args, inputs, &tables.entries, jobs, runs, ring, Some((tables, self.ring)))
    }

    fn draw_guarded(&mut self, cb: vk::CommandBuffer, guard: resolve::validation::GuardedWork) -> Result<(), &'static str> {
        let super::resource::BindingProof::Dynamic(ticket) = guard.proof else { return Err("lookup_wrong_consumer") };
        unsafe { guard.indirect.record(&mut guard.storage.lock(), cb, ticket.consumer) }
    }

    fn records_table_probe(&self) -> bool {
        true
    }

    fn caps(&self) -> Capabilities {
        crate::gpu::vk::ctx().direct.as_ref().map(|d| d.capabilities).unwrap_or_default()
    }

    fn max_framebuffer(&self) -> (u32, u32) {
        let l = &crate::gpu::vk::ctx().limits;
        (l.max_framebuffer_width, l.max_framebuffer_height)
    }

    fn min_storage_alignment(&self) -> u64 {
        crate::gpu::vk::ctx().limits.min_storage_buffer_offset_alignment.max(4)
    }

    fn null_storage(&self) -> bool {
        crate::gpu::vk::ctx().null_descriptor
    }

    fn max_storage_range(&self) -> u64 {
        super::compute::device_max_range(&super::live::winhost::VkDevice)
    }

    fn min_uniform_alignment(&self) -> u64 {
        crate::gpu::vk::ctx().limits.min_uniform_buffer_offset_alignment.max(4)
    }

    fn upload(&mut self, words: &[u32], align: u64) -> Result<BufRef, &'static str> {
        let at = self.reserve(words.len(), align)?;
        self.fill(at, words);
        Ok(at)
    }

    /// A block the resolver kernel completes lives in the ordinary host-visible ring: the CPU wrote its words before the submit,
    /// the kernel writes the resolved ones when the batch's dispatch executes (which may be before this draw's own place in the
    /// stream), so neither overwrites the other, and nothing here is recorded inside a rendering instance.
    fn upload_resolved(&mut self, _cb: vk::CommandBuffer, words: &[u32], align: u64) -> Result<BufRef, &'static str> {
        self.upload(words, align)
    }

    fn resolve_joins(&self, cb: vk::CommandBuffer, stamp: resolve::Stamp, jobs: usize, ring: u64, runs: &super::issue::arena::DeviceRuns, uses: bool) -> bool {
        self.resolver.joins(cb, stamp, jobs, ring, runs, uses)
    }

    fn resolve_loads(&mut self, cb: vk::CommandBuffer, jobs: &[Job], stamp: resolve::Stamp, at: &At, ring: u64, runs: &super::issue::arena::DeviceRuns, uses: bool) -> Result<bool, &'static str> {
        self.resolver.record(cb, jobs, stamp, at.seq as u32, at.queue, ring, runs, uses)
    }

    fn resolve_second_phase(&mut self, cb: vk::CommandBuffer, jobs: &[Job], stamp: resolve::Stamp, at: &At, ring: u64, runs: &super::issue::arena::DeviceRuns, uses: bool) -> Result<bool, &'static str> {
        self.resolver.close_batch();
        self.resolver.record(cb, jobs, stamp, at.seq as u32, at.queue, ring, runs, uses)
    }

    fn resolve_picture_loads(&mut self, cb: vk::CommandBuffer, jobs: &[Job], stamp: resolve::Stamp, at: &At, ring: u64, runs: &super::issue::arena::DeviceRuns, picture_ring: u64, evidence: Option<resolve::PictureJobEvidence<'_>>) -> Result<bool, &'static str> {
        self.resolver.record_pictures_with(cb, jobs, stamp, at.seq as u32, at.queue, ring, runs, picture_ring, evidence)
    }

    fn resolve_table_probe(&mut self, cb: vk::CommandBuffer, jobs: &[Job], stamp: resolve::Stamp, at: &At, ring: u64, runs: &super::issue::arena::DeviceRuns, uses: bool, picture_ring: Option<u64>, marker: u64, evidence: Option<resolve::PictureJobEvidence<'_>>) -> Result<(bool, Option<resolve::TexturePublication>), &'static str> {
        self.resolver.record_table_probe(cb, jobs, stamp, at.seq as u32, at.queue, ring, runs, uses, picture_ring, &[], marker, evidence)
    }

    fn reserve(&mut self, dwords: usize, align: u64) -> Result<BufRef, &'static str> {
        let at = self.used.next_multiple_of(align.max(16));
        let bytes = 4 * dwords as u64;
        if at + bytes > RING_BYTES {
            return Err(refusal::SGPR_RING_FULL);
        }
        self.used = at + bytes;
        Ok(BufRef { buffer: self.ring, offset: at, len: bytes })
    }

    fn fill(&mut self, at: BufRef, words: &[u32]) {
        debug_assert_eq!(at.len, 4 * words.len() as u64);
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr().cast::<u8>(), self.mapped.add(at.offset as usize), 4 * words.len()) };
    }

    fn begin_frame(&mut self) {
        self.used = 0;
        // The earlier frame is complete: every ordinary set it used is free again, all at once.
        self.sets.reset();
        self.resolver.reset();
    }

    fn address_of(&mut self, buffer: vk::Buffer) -> Result<u64, &'static str> {
        let a = crate::gpu::vk::ctx().buffer_address(buffer);
        if a == 0 { Err(refusal::BUFFER_UNRESOLVED) } else { Ok(a) }
    }

    /// Host-visible memory zeroed by the CPU once: nothing is recorded into the command stream, so a draw inside an open rendering
    /// instance can use it (a fill cannot be recorded there). Reads of it are the out-of-range ones only.
    fn zero_page(&mut self) -> Result<u64, &'static str> {
        if let Some((_, a)) = self.zero {
            return Ok(a);
        }
        let c = crate::gpu::vk::ctx();
        let (b, _mem, mapped) = c.host_buffer(ZERO_PAGE_BYTES, vk::BufferUsageFlags::STORAGE_BUFFER).map_err(|_| refusal::BUFFER_UNRESOLVED)?;
        let a = c.buffer_address(b);
        if a == 0 {
            return Err(refusal::BUFFER_UNRESOLVED);
        }
        // SAFETY: `mapped` is the start of a host-visible mapping of ZERO_PAGE_BYTES bytes.
        unsafe { std::ptr::write_bytes(mapped, 0, ZERO_PAGE_BYTES as usize) };
        self.zero = Some((b, a));
        Ok(a)
    }

    fn note_vrs_htile_full(&mut self) {
        crate::gpu::native_pass::direct::part::note_htile_full();
    }

    fn begin_rendering(&mut self, cb: vk::CommandBuffer, views: &PassViews) {
        // A slot whose image the draws of the instance also read on the cell they render into has the feedback loop enabled (`pass_attachments`). The
        // structure is one constant: the chains point at it.
        let feedback = targets::AttachmentFeedbackLoopInfo::ENABLED;
        let (colors, depth) = pass_attachments(views, &feedback);
        let (x0, y0, x1, y1) = views.area;
        let mut ri = vk::RenderingInfo::default()
            .render_area(vk::Rect2D { offset: vk::Offset2D { x: x0 as i32, y: y0 as i32 }, extent: vk::Extent2D { width: x1 - x0, height: y1 - y0 } })
            // One layer, or the slice count every attachment view has when the vertex stage writes `Layer` (`Targets::layered`: Vulkan's layer
            // is an index from each view's first layer, so the views, made over exactly the slice range, take layers 0 to count - 1).
            .layer_count(views.layers.max(1))
            .color_attachments(&colors);
        if let Some(([depth, stencil], has_depth, has_stencil)) = &depth {
            if *has_depth {
                ri = ri.depth_attachment(depth);
            }
            if *has_stencil {
                ri = ri.stencil_attachment(stencil);
            }
        }
        // The shading rate attachment (VK_KHR_fragment_shading_rate, `images::vrsrate`): the view the HTILE rate was built into, in the layout the
        // build left it in, one texel per `texel` x `texel` pixels.
        let mut rate_info;
        if let Some((view, texel)) = views.vrs {
            rate_info = vk::RenderingFragmentShadingRateAttachmentInfoKHR::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR)
                .shading_rate_attachment_texel_size(vk::Extent2D { width: texel, height: texel });
            ri = ri.push_next(&mut rate_info);
        }
        unsafe { crate::gpu::vk::ctx().device.cmd_begin_rendering(cb, &ri) };
    }

    fn end_rendering(&mut self, cb: vk::CommandBuffer) {
        // The fault window is cleared back before the instance ends (covdbz5): the pages' pixels hold the value of a missing page afterwards.
        if !self.window.is_empty() {
            record_fault_clear(cb, &std::mem::take(&mut self.window), self.window_layers, 0.0, 0);
        }
        unsafe { crate::gpu::vk::ctx().device.cmd_end_rendering(cb) };
    }

    fn fault_window_fill(&mut self, cb: vk::CommandBuffer, fills: &[(bool, [u32; 4])], layers: u32) {
        record_fault_clear(cb, fills, layers, 1.0, 0xFF);
        self.window.extend_from_slice(fills);
        self.window_layers = layers;
    }

    fn fault_window_restore(&mut self, cb: vk::CommandBuffer, fills: &[(bool, [u32; 4])], layers: u32) {
        record_fault_clear(cb, fills, layers, 0.0, 0);
        self.window.retain(|w| !fills.contains(w));
    }

    fn ds_copy(&mut self, cb: vk::CommandBuffer, src: vk::Image, dst: vk::Image, copies: &[DsCopy]) {
        record_ds_copy(cb, src, dst, copies);
    }

    fn fault_clear_values(&mut self, cb: vk::CommandBuffer, stencil: bool, depth: f32, stencil_value: u32, rects: &[(u32, [u32; 4])]) {
        record_fault_values(cb, stencil, depth, stencil_value, rects);
    }

    fn set_state(&mut self, cb: vk::CommandBuffer, old: Option<&EmitState>, new: &EmitState) {
        let c = crate::gpu::vk::ctx();
        let Some(direct) = c.direct.as_ref() else { return };
        unsafe { new.record_changes(old, direct.capabilities, cb, &c.device, direct.shaders.fp()) };
    }

    fn set_vertex_input(&mut self, cb: vk::CommandBuffer, input: &super::vtxin::VertexInput) -> Result<(), &'static str> {
        let c = crate::gpu::vk::ctx();
        let Some(direct) = c.direct.as_ref() else { return Err(super::fmtbuf::refusal::VERTEX_INPUT_UNAVAILABLE) };
        let bindings: Vec<vk::VertexInputBindingDescription2EXT> = input.bindings.iter().map(|b| {
            vk::VertexInputBindingDescription2EXT::default()
                .binding(b.binding)
                .stride(b.stride)
                .input_rate(if b.instance { vk::VertexInputRate::INSTANCE } else { vk::VertexInputRate::VERTEX })
                .divisor(1)
        }).collect();
        let attrs: Vec<vk::VertexInputAttributeDescription2EXT> = input.attrs.iter().map(|a| {
            vk::VertexInputAttributeDescription2EXT::default().location(a.location).binding(a.binding).format(a.format).offset(a.offset)
        }).collect();
        unsafe { crate::gpu::vk::defer::vertex_input(cb, direct.shaders.fp(), &bindings, &attrs) };
        if !input.buffers.is_empty() {
            let (bufs, offs, sizes): (Vec<_>, Vec<_>, Vec<_>) = input.buffers.iter().map(|b| (b.0, b.1, b.2)).fold((Vec::new(), Vec::new(), Vec::new()), |mut acc, b| {
                acc.0.push(b.0);
                acc.1.push(b.1);
                // (A null binding, an empty V#: `nullDescriptor` reads 0; its size is not one.)
                acc.2.push(if b.0 == vk::Buffer::null() { vk::WHOLE_SIZE } else { b.2 });
                acc
            });
            // (Strides come from the vertex input state, not this command: no `pStrides`.)
            unsafe { c.device.cmd_bind_vertex_buffers2(cb, 0, &bufs, &offs, Some(&sizes), None) };
        }
        Ok(())
    }

    fn fmt_limits(&self) -> super::fmtbuf::Limits {
        super::fmtbuf::device_limits()
    }

    fn null_descriptors(&self) -> bool {
        crate::gpu::vk::ctx().robust2_null
    }

    fn buffer_format_supports(&self, format: vk::Format, features: vk::FormatFeatureFlags) -> bool {
        let c = crate::gpu::vk::ctx();
        super::fmtbuf::log_card_buffer_formats();
        let p = unsafe { c.instance.get_physical_device_format_properties(c.pdev, format) };
        // A texel buffer view has the usage of its buffer unless it names its own (VK_KHR_maintenance5), and the arena's buffers have
        // both texel usages: without maintenance5 the format must serve both (VUID-VkBufferViewCreateInfo-format-08779, see `bindless::texel`).
        let both = vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER | vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER;
        let features = if !c.maintenance5 && features.intersects(both) { features | both } else { features };
        p.buffer_features.contains(features)
    }

    fn bind_shaders(&mut self, cb: vk::CommandBuffer, vertex: vk::ShaderEXT, pixel: Option<vk::ShaderEXT>, geometry: vk::ShaderEXT) {
        let Some(direct) = crate::gpu::vk::ctx().direct.as_ref() else { return };
        let null = vk::ShaderEXT::null();
        let (stages, shaders, len) = direct.capabilities.bind_list(vertex, pixel.unwrap_or_default(), geometry, (null, null), null);
        unsafe { crate::gpu::vk::defer::bind_shaders(cb, direct.shaders.fp(), &stages[..len], &shaders[..len]) };
    }

    fn tess_rings(&mut self) -> Result<u64, &'static str> {
        if self.tess.is_none() {
            self.tess = Some(tess::EngineRings::make()?);
        }
        Ok(self.tess.as_ref().map_or(0, |r| r.address))
    }

    fn tess_object(&mut self, kind: tess::ObjectKind, words: &[u32], wave64: bool) -> Result<vk::ShaderEXT, &'static str> {
        use vk::ShaderStageFlags as S;
        let c = crate::gpu::vk::ctx();
        let direct = c.direct.as_ref().ok_or(tess::DEVICE_UNSUPPORTED)?;
        let layouts = [super::bindless::set_layout().map_err(|_| tess::DEVICE_UNSUPPORTED)?];
        let interface = crate::gpu::native_pass::direct::shaders::Interface { set_layouts: &layouts, push_ranges: super::bindless::push_range(), layout_generation: 0 };
        let (stage, next, subgroup) = match kind {
            tess::ObjectKind::Vertex => (S::VERTEX, S::TESSELLATION_CONTROL, None),
            tess::ObjectKind::Control => (S::TESSELLATION_CONTROL, S::TESSELLATION_EVALUATION, None),
            tess::ObjectKind::Hull => (S::COMPUTE, S::empty(), (!wave64 && c.wants_subgroup32(S::COMPUTE)).then_some(32)),
        };
        let shader = unsafe { direct.create_words_stage(&interface, stage, next, words, subgroup) }.map_err(|_| tess::OBJECT_UNAVAILABLE)?;
        self.tess_objects.push(shader);
        Ok(shader)
    }

    fn bind_tess_shaders(&mut self, cb: vk::CommandBuffer, vertex: vk::ShaderEXT, pixel: Option<vk::ShaderEXT>, control: vk::ShaderEXT, evaluation: vk::ShaderEXT) {
        let Some(direct) = crate::gpu::vk::ctx().direct.as_ref() else { return };
        let null = vk::ShaderEXT::null();
        let (stages, shaders, len) = direct.capabilities.bind_list(vertex, pixel.unwrap_or_default(), null, (control, evaluation), null);
        unsafe { crate::gpu::vk::defer::bind_shaders(cb, direct.shaders.fp(), &stages[..len], &shaders[..len]) };
    }

    fn bind_mesh_shaders(&mut self, cb: vk::CommandBuffer, mesh: vk::ShaderEXT, pixel: Option<vk::ShaderEXT>) {
        let Some(direct) = crate::gpu::vk::ctx().direct.as_ref() else { return };
        let null = vk::ShaderEXT::null();
        let (stages, shaders, len) = direct.capabilities.bind_list(null, pixel.unwrap_or_default(), null, (null, null), mesh);
        unsafe { crate::gpu::vk::defer::bind_shaders(cb, direct.shaders.fp(), &stages[..len], &shaders[..len]) };
    }

    fn draw_mesh(&mut self, cb: vk::CommandBuffer, groups: u32, instances: u32) {
        let Some(direct) = crate::gpu::vk::ctx().direct.as_ref() else { return };
        unsafe { crate::gpu::vk::defer::shader_state(cb, direct.shaders.fp(), crate::gpu::vk::defer::ShaderState::DrawMesh([groups, instances, 1])) };
    }

    fn tess_state(&mut self, cb: vk::CommandBuffer) {
        let Some(direct) = crate::gpu::vk::ctx().direct.as_ref() else { return };
        use crate::gpu::vk::defer::{shader_state, ShaderState};
        unsafe {
            crate::gpu::vk::ctx().device.cmd_set_primitive_topology(cb, vk::PrimitiveTopology::PATCH_LIST);
            shader_state(cb, direct.shaders.fp(), ShaderState::PatchControlPoints(1));
            shader_state(cb, direct.shaders.fp(), ShaderState::TessellationDomainOrigin(vk::TessellationDomainOrigin::UPPER_LEFT));
        }
    }

    fn hull_dispatch(&mut self, cb: vk::CommandBuffer, shader: vk::ShaderEXT, layout: vk::PipelineLayout, groups: u32) {
        let Some(direct) = crate::gpu::vk::ctx().direct.as_ref() else { return };
        let Ok(table) = super::bindless::table() else { return };
        unsafe {
            crate::gpu::vk::defer::bind_shaders(cb, direct.shaders.fp(), &[vk::ShaderStageFlags::COMPUTE], &[shader]);
            crate::gpu::vk::ctx().device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[table.set], &[]);
            crate::gpu::vk::ctx().device.cmd_dispatch(cb, groups, 1, 1);
        }
    }

    fn tess_barrier(&mut self, cb: vk::CommandBuffer, barrier: tess::Barrier) {
        unsafe { tess::record_barrier(cb, barrier) };
    }

    fn push_descriptors(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, writes: &[DescWrite]) {
        push_set(cb, layout, 0, writes);
    }

    fn bind_set(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, set_layout: vk::DescriptorSetLayout, at: u32, writes: &[DescWrite]) -> Result<(), &'static str> {
        let set = self.sets.set_for(set_layout)?;
        let c = crate::gpu::vk::ctx();
        with_descriptor_writes(writes, |sets| unsafe {
            let sets: Vec<vk::WriteDescriptorSet> = sets.iter().map(|w| w.dst_set(set)).collect();
            c.device.update_descriptor_sets(&sets, &[]);
            c.device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, layout, at, &[set], &[]);
        });
        Ok(())
    }

    fn bind_bindless_set(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout) {
        if let Ok(t) = super::bindless::table() {
            unsafe { crate::gpu::vk::ctx().device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::GRAPHICS, layout, 0, &[t.set], &[]) };
        }
    }

    fn push_descriptors_bindless(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, writes: &[DescWrite]) {
        push_set(cb, layout, tr::PUSH_SET, writes);
    }

    fn push_bindless_constants(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, bases: [u32; 2], seq: u32, queue: u32, ring: u64, gate: u64, sgpr: [u64; 2]) {
        let mut bytes = [0u8; super::bindless::PUSH_BYTES as usize];
        bytes[..4].copy_from_slice(&bases[0].to_le_bytes());
        bytes[4..8].copy_from_slice(&bases[1].to_le_bytes());
        bytes[8..12].copy_from_slice(&seq.to_le_bytes());
        bytes[12..16].copy_from_slice(&queue.to_le_bytes());
        bytes[16..24].copy_from_slice(&ring.to_le_bytes());
        bytes[24..32].copy_from_slice(&sgpr[0].to_le_bytes());
        bytes[32..40].copy_from_slice(&sgpr[1].to_le_bytes());
        bytes[40..48].copy_from_slice(&gate.to_le_bytes());
        // Every stage of the range (Vulkan, vkCmdPushConstants: stageFlags names all stages of each range the bytes meet).
        unsafe { crate::gpu::vk::ctx().device.cmd_push_constants(cb, layout, super::bindless::push_range()[0].stage_flags, 0, &bytes) };
    }

    fn push_sgpr_bases(&mut self, cb: vk::CommandBuffer, layout: vk::PipelineLayout, bases: [u32; 2]) {
        let mut bytes = [0u8; 8];
        bytes[..4].copy_from_slice(&bases[0].to_le_bytes());
        bytes[4..].copy_from_slice(&bases[1].to_le_bytes());
        unsafe { crate::gpu::vk::ctx().device.cmd_push_constants(cb, layout, vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT | crate::gpu::offer_mesh::graphics_stages(), 0, &bytes) };
    }

    fn draw(&mut self, cb: vk::CommandBuffer, vertices: u32, instances: u32) {
        unsafe { crate::gpu::vk::ctx().device.cmd_draw(cb, vertices, instances, 0, 0) };
    }

    fn draw_first(&mut self, cb: vk::CommandBuffer, vertices: u32, instances: u32, first_instance: u32) {
        unsafe { crate::gpu::vk::ctx().device.cmd_draw(cb, vertices, instances, 0, first_instance) };
    }

    fn draw_offset(&mut self, cb: vk::CommandBuffer, indexed: bool, count: u32, instances: u32, first_instance: u32, vertex_offset: i32) {
        let device = &crate::gpu::vk::ctx().device;
        // Vulkan: `vertexOffset` of vkCmdDrawIndexed is added to the vertex index; `firstVertex` of vkCmdDraw starts `VertexIndex` there.
        unsafe {
            if indexed {
                device.cmd_draw_indexed(cb, count, instances, 0, vertex_offset, first_instance)
            } else {
                device.cmd_draw(cb, count, instances, vertex_offset as u32, first_instance)
            }
        };
    }

    fn set_attachment_locations(&mut self, cb: vk::CommandBuffer, locations: &[u32]) {
        if let Some(lr) = crate::gpu::vk::local_read() {
            let info = vk::RenderingAttachmentLocationInfoKHR::default().color_attachment_locations(locations);
            unsafe { lr.cmd_set_rendering_attachment_locations(cb, &info) };
        }
    }

    fn dual_source_ok(&self) -> Result<(), &'static str> {
        if crate::gpu::vk::ctx().limits.max_fragment_dual_src_attachments < 1 {
            return Err(super::drawstate::refusal::BLEND_DUAL_SOURCE);
        }
        Ok(())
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

    fn sized_index_binding(&self) -> bool {
        crate::gpu::vk::ctx().maintenance5_index.is_some()
    }

    fn bind_index(&mut self, cb: vk::CommandBuffer, range: BufRef, ty: vk::IndexType) {
        let c = crate::gpu::vk::ctx();
        // Vulkan vkCmdBindIndexBuffer2KHR takes an explicit size;
        // vkCmdBindIndexBuffer extends to the end of the VkBuffer.
        unsafe {
            if let Some(m5) = &c.maintenance5_index {
                m5.cmd_bind_index_buffer2(cb, range.buffer, range.offset, range.len, ty);
            } else {
                c.device.cmd_bind_index_buffer(cb, range.buffer, range.offset, ty);
            }
        }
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

    fn draw_indexed_indirect_count(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count_buffer: vk::Buffer, count_offset: u64, max: u32, stride: u32) {
        unsafe { crate::gpu::vk::ctx().device.cmd_draw_indexed_indirect_count(cb, buffer, offset, count_buffer, count_offset, max, stride) };
    }

    fn draw_indirect_count(&mut self, cb: vk::CommandBuffer, buffer: vk::Buffer, offset: u64, count_buffer: vk::Buffer, count_offset: u64, max: u32, stride: u32) {
        unsafe { crate::gpu::vk::ctx().device.cmd_draw_indirect_count(cb, buffer, offset, count_buffer, count_offset, max, stride) };
    }

    fn has_draw_indirect_count(&self) -> bool {
        crate::gpu::vk::ctx().draw_indirect_count
    }

    fn args_alloc(&mut self, bytes: u64) -> Result<(vk::Buffer, u64, u64), &'static str> {
        self.resolver.args_alloc(bytes)
    }

    fn args_alloc_readback(&mut self, bytes: u64) -> Result<(vk::Buffer, u64, u64), &'static str> {
        self.resolver.args_alloc_for::<true>(bytes)
    }

    fn buffer_address(&self, buffer: vk::Buffer) -> u64 {
        crate::gpu::vk::ctx().buffer_address(buffer)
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
    state_of_faces(regs, t, facts, sel, indexed, None)
}

/// `state_of` for a reader that wants only the draw's scissor and the like (the survey of a skipped draw, a hole's area): a
/// draw whose two faces have another polygon type each (`polygon_mode_faces_differ`) takes the front face's state.
pub(in crate::gpu) fn state_of_any(regs: &Regs, t: &Targets, facts: &DsFacts, sel: ColorSelect, indexed: bool) -> Result<EmitState, &'static str> {
    match state_of_faces(regs, t, facts, sel, indexed, None) {
        Err(super::drawstate::refusal::POLYGON_FACES) => state_of_faces(regs, t, facts, sel, indexed, Some(super::drawstate::FRONT_FACES_ONLY)),
        r => r,
    }
}

/// `state_of` for one face of a draw whose two faces have different state (`drawstate::faces_differ`): `faces` is the
/// culling the face's draw has (`drawstate::FRONT_FACES_ONLY` or `BACK_FACES_ONLY`, which replace the draw's two cull bits), so
/// the cull mode, the depth bias and the polygon mode are the one face's. `None`: the draw's own.
pub(in crate::gpu) fn state_of_faces(regs: &Regs, t: &Targets, facts: &DsFacts, sel: ColorSelect, indexed: bool, faces: Option<u32>) -> Result<EmitState, &'static str> {
    state_of_faces_with::<false>(regs, t, facts, sel, indexed, faces).value
}

#[inline]
fn draw_topology_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, prim: u32,
) -> Result<vk::PrimitiveTopology, &'static str> {
    match super::drawstate::primitive(prim) {
        // A line loop (type 18) is the line strip over its indices and the first one again (`indexform`): Vulkan has no line loop topology.
        Ok(prim @ (super::drawstate::Prim::Topology(_) | super::drawstate::Prim::LineLoop)) => {
            let topology = match prim {
                super::drawstate::Prim::Topology(topology) => topology,
                _ => vk::PrimitiveTopology::LINE_STRIP,
            };
            rdna::decide!(P, evaluation, "draw.state.topology.native", Ok(topology))
        }
        // A rectangle (types 7 and 17) is drawn as the triangle list of its three vertices with the fourth corner a geometry stage completes
        // (`rect_form`, `forms::build_rect`); the draw's program is the rect form. Best evidence for the corner (G391, web text of Mesa's radeonsi VS blit
        // shader, 2017: `sel_x1` = vertex_id <= 1 and `sel_y1` = vertex_id != 1, "only the middle one should use y2"): the three vertices are
        // v0 = (x1, y1), v1 = (x1, y2), v2 = (x2, y1), so v0 is the shared corner and the generated one, (x2, y2), is v1 + v2 - v0 (`rect_list_gs`).
        Ok(super::drawstate::Prim::Rect) => rdna::decide!(P, evaluation, "draw.state.topology.rectangle", Ok(vk::PrimitiveTopology::TRIANGLE_LIST)),
        Err(name) => rdna::decide!(P, evaluation, "draw.state.topology.unsupported", Err(name)),
    }
}

#[inline]
fn admit_draw_topology<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, prim: u32,
) -> Result<vk::PrimitiveTopology, &'static str> {
    let topology = draw_topology_predicate(evaluation, prim);
    rdna::consume_decision!(P, evaluation, "draw.state.topology.consume", topology)
}

// State decisions used by the draw recorder. A replay asks for the same
// decision without having to construct or submit a Vulkan command.
mod state_predicate {
    use super::*;
    use super::super::drawstate as ds;

    macro_rules! result_checks {
        ($($name:ident($($arg:ident: $ty:ty),*) -> $ret:ty => $body:block)*) => {
            $(
                #[inline]
                pub(super) fn $name<const OBSERVE: bool>($($arg: $ty),*) -> ProductionCheck<Result<$ret, &'static str>> {
                    let result = $body;
                    ProductionCheck::new::<OBSERVE>(concat!("draw.rs::state_predicate::", stringify!($name)),
                        result, |result| result.as_ref().map(|_| ()).map_err(|&name| name))
                }
            )*
        };
    }

    result_checks! {
        topology(prim: u32) -> vk::PrimitiveTopology => {
            admit_draw_topology(&mut rdna::seal::Evaluation::off(), prim)
        }
        polygon_mode(mode: u32, rect: bool) -> vk::PolygonMode => { ds::polygon_mode(mode, rect) }
        points(topology: vk::PrimitiveTopology, polygon: vk::PolygonMode, vs_out: u32, size: u32, minmax: u32) -> u16 => { ds::points(topology, polygon, vs_out, size, minmax) }
        vertex_outputs(vs_out: u32, fill: bool) -> () => { ds::vs_out_outputs(vs_out, fill) }
        assembly(mode: u32, window_offset: u32, vs_out: u32, strmout: u32, cliprect_rule: u32, lines: bool) -> () => { ds::assembly(mode, window_offset, vs_out, strmout, cliprect_rule, lines) }
        line_mode(word: u32, lines: bool) -> vk::LineRasterizationModeEXT => { ds::line_mode(word, lines) }
        line_width(word: u32, lines: bool) -> u32 => { ds::line_width(word, lines) }
        shader_control(word: u32, alpha_to_mask: u32) -> () => { ds::shader_control(word, alpha_to_mask) }
        raster_registers_ms(regs: &Regs, lines: bool, points: bool, msaa: bool) -> () => { ds::raster_registers_handled(regs, lines, points, msaa, ds::Handled::PASS_TWO) }
        depth_bounds(dctl: u32, min: u32, max: u32) -> (bool, [u32; 2]) => { ds::depth_bounds(dctl, min, max) }
        depth_bias(regs: &Regs, mode: u32, rect: bool, depth: Option<vk::Format>) -> (bool, Option<[u32; 3]>, bool, BiasUnit) => { ds::depth_bias(regs, mode, rect, depth) }
        stencil(dctl: u32, sctl: u32, refm: u32, refm_bf: u32, s_test: bool, z_test: bool) -> [StencilWords; 2] => { ds::stencil(dctl, sctl, refm, refm_bf, s_test, z_test) }
        sample_mask(w0: u32, w1: u32, samples: u32) -> [u32; 2] => { ds::sample_mask_of(w0, w1, samples) }
        alpha_to_coverage(word: u32, shader: u32) -> bool => { ds::alpha_to_coverage(word, shader) }
        viewport(vte: u32, console: [u32; 6], range_free: bool, negative_one: bool) -> [u32; 6] => { ds::viewport(vte, console, range_free, negative_one) }
        clip_volume(clip: u32, render_override: u32, zmin: u32, zmax: u32, depth: [u32; 2]) -> (bool, bool, bool) => { ds::clip_volume(clip, render_override, zmin, zmax, depth) }
        logic_operation(rop3: u32) -> Option<vk::LogicOp> => { ds::logic_op(rop3) }
    }

    #[inline]
    pub(super) fn viewport_clamp<const OBSERVE: bool>(clip: u32, zmin: u32, zmax: u32, depth: [u32; 2], user: Option<[u32; 2]>) -> ProductionCheck<bool> {
        let fits = ds::viewport_clamp_matches(clip, zmin, zmax, depth, user);
        ProductionCheck::new::<OBSERVE>("draw.rs::state_predicate::viewport_clamp", fits, |fits| {
            if *fits { Ok(()) } else { Err(ds::refusal::VS_OUT_VIEWPORT_CLAMP) }
        })
    }

    #[inline]
    pub(super) fn blend_equation<const OBSERVE: bool>(control: u32) -> ProductionCheck<Result<tables::BlendEquation, &'static str>> {
        let equation = admit_blend_equation(&mut rdna::seal::Evaluation::off(), control);
        ProductionCheck::new::<OBSERVE>("draw.rs::state_predicate::blend_equation", equation,
            |result| result.as_ref().map(|_| ()).map_err(|&name| name))
    }

    #[inline]
    fn blend_equation_predicate<P: rdna::seal::EvaluationPolicy>(
        evaluation: &mut rdna::seal::Evaluation<'_, P>, control: u32,
    ) -> Result<tables::BlendEquation, &'static str> {
        match tables::blend_equation(control) {
            Ok(equation) => rdna::decide!(P, evaluation, "draw.state.blend_equation.supported", Ok(equation)),
            Err(_) => rdna::decide!(P, evaluation, "draw.state.blend_equation.unsupported", Err(refusal::BLEND_UNSUPPORTED)),
        }
    }

    #[inline]
    pub(super) fn admit_blend_equation<P: rdna::seal::EvaluationPolicy>(
        evaluation: &mut rdna::seal::Evaluation<'_, P>, control: u32,
    ) -> Result<tables::BlendEquation, &'static str> {
        let result = blend_equation_predicate(evaluation, control);
        rdna::consume_decision!(P, evaluation, "draw.state.blend_equation.consume", result)
    }

    #[inline]
    fn blend_offer_predicate<P: rdna::seal::EvaluationPolicy>(
        evaluation: &mut rdna::seal::Evaluation<'_, P>, reported: bool,
    ) -> bool {
        if reported {
            rdna::decide!(P, evaluation, "draw.state.blend_offer.reported", true)
        } else {
            rdna::decide!(P, evaluation, "draw.state.blend_offer.unavailable", false)
        }
    }

    #[inline]
    pub(super) fn admit_blend_offer<P: rdna::seal::EvaluationPolicy>(
        evaluation: &mut rdna::seal::Evaluation<'_, P>, reported: bool,
    ) -> bool {
        let result = blend_offer_predicate(evaluation, reported);
        rdna::consume_decision!(P, evaluation, "draw.state.blend_offer.consume", result)
    }

    #[inline]
    pub(super) fn blend_offer<const OBSERVE: bool>(
        format: vk::Format, offer: impl FnOnce(vk::Format) -> Option<bool>,
    ) -> ProductionCheck<Option<bool>> {
        let offered = offer(format);
        ProductionCheck::new::<OBSERVE>("draw.rs::state_predicate::blend_offer", offered, |offered| match offered {
            Some(true) => Ok(()),
            Some(false) => Err(ds::refusal::BLEND_FORMAT),
            None => Err("unknown:blend_format:device_offer"),
        })
    }

    #[inline]
    pub(super) fn logic_format<const OBSERVE: bool>(format: vk::Format) -> ProductionCheck<bool> {
        let fits = ds::takes_logic_op(format);
        ProductionCheck::new::<OBSERVE>("draw.rs::state_predicate::logic_format", fits, |fits| {
            if *fits { Ok(()) } else { Err(ds::refusal::LOGIC_OP_FLOAT) }
        })
    }
}

fn state_of_faces_with<const OBSERVE: bool>(regs: &Regs, t: &Targets, facts: &DsFacts, sel: ColorSelect, indexed: bool, faces: Option<u32>) -> ProductionCheck<Result<EmitState, &'static str>> {
    let result = state_of_faces_inner::<OBSERVE, false>(regs, t, facts, sel, indexed, faces, false, None);
    ProductionCheck::new::<OBSERVE>("draw.rs::state_of_faces_with", result,
        |result| result.as_ref().map(|_| ()).map_err(|&name| name))
}

type FaceInput<'a> = (&'a Regs, &'a Targets, &'a DsFacts, ColorSelect, bool, &'a StagePair);
type FaceState = Result<(EmitState, Option<EmitState>), &'static str>;

#[inline]
fn draw_face_state_predicate<P: rdna::seal::EvaluationPolicy, const OBSERVE: bool>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, input: FaceInput<'_>, shadow: Option<&mut DrawVisit<'_>>,
) -> FaceState {
    let state = decode_draw_faces::<OBSERVE>(input, shadow);
    match state {
        state @ Ok(_) => rdna::decide!(P, evaluation, "draw.state.decoded.admitted", state),
        state @ Err(_) => rdna::decide!(P, evaluation, "draw.state.decoded.refused", state),
    }
}

#[inline]
fn take_draw_face_state<P: rdna::seal::EvaluationPolicy, const OBSERVE: bool>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, input: FaceInput<'_>, shadow: Option<&mut DrawVisit<'_>>,
) -> FaceState {
    let state = draw_face_state_predicate::<P, OBSERVE>(evaluation, input, shadow);
    rdna::consume_decision!(P, evaluation, "draw.state.decoded.consume", state)
}

#[inline]
fn decode_draw_faces<const OBSERVE: bool>(input: FaceInput<'_>, mut shadow: Option<&mut DrawVisit<'_>>) -> FaceState {
    use super::drawstate as ds;
    let (regs, tgt, facts, sel, indexed, pair) = input;
    let mode = targets::ctx(regs, 0x28814);
    // COVERAGE_TO_MASK_ENABLE is the draw's to decide where the program can take the MRTZ alpha form (`dbforms`); `second_form` decides the rest.
    let alpha_l0 = pair.pixel.as_ref().is_some_and(dbforms::mrtz_alpha_domain);
    // A colour write on a depth fail with the depth write on is two draws of the same primitives (rows 68, `depth_block::DepthResult::Split`): the stages run
    // twice, so none may write memory, and the faces must have one state.
    let dctl = targets::ctx(regs, 0x28800);
    let split = tgt.colors.iter().any(Option::is_some)
        && depth_block::depth_result_form(dctl, facts.z_test, facts.z_write, facts.s_test, facts.has_z)? == depth_block::DepthResult::Split;
    if split && (ds::faces_differ(regs, mode, tgt.depth.and_then(|d| d.bias_format())) || ![Some(&pair.vertex), pair.pixel.as_ref()].into_iter().flatten().all(|io| io.is_inert())) {
        return Err(targets::refusal::DEPTH_RESULT_COLOR_WRITE_UNSUPPORTED);
    }
    if !split && ds::faces_differ(regs, mode, tgt.depth.and_then(|d| d.bias_format())) {
        let front = state_of_faces_inner::<false, OBSERVE>(regs, tgt, facts, sel, indexed, Some(ds::FRONT_FACES_ONLY), alpha_l0, shadow.as_deref_mut())?;
        let back = state_of_faces_inner::<false, OBSERVE>(regs, tgt, facts, sel, indexed, Some(ds::BACK_FACES_ONLY), alpha_l0, shadow.as_deref_mut())?;
        if [Some(&pair.vertex), pair.pixel.as_ref()].into_iter().flatten().all(|io| io.is_inert()) && ds::faces_commute(&front) {
            return Ok((front, Some(back)));
        }
    }
    let state = state_of_faces_inner::<false, OBSERVE>(regs, tgt, facts, sel, indexed, None, alpha_l0, shadow)?;
    if split {
        let (colour, depth) = dbforms::split_depth_result(state);
        return Ok((colour, Some(depth)));
    }
    Ok((state, None))
}

const LOGIC_BLEND_SLOTS: [&str; 8] = ["slot0", "slot1", "slot2", "slot3", "slot4", "slot5", "slot6", "slot7"];

const VIEWPORT_CLASSES: [&str; 16] = [
    "viewport0", "viewport1", "viewport2", "viewport3",
    "viewport4", "viewport5", "viewport6", "viewport7",
    "viewport8", "viewport9", "viewport10", "viewport11",
    "viewport12", "viewport13", "viewport14", "viewport15",
];

#[inline]
fn state_viewport<const SEAL: bool>(
    vte: u32, words: [u32; 6], range_free: bool, negative_one: bool, viewport: usize, visit: Option<&mut DrawVisit<'_>>,
) -> Result<[u32; 6], &'static str> {
    use super::drawstate as ds;
    if SEAL && let Some(mut evaluation) = visit.and_then(|visit| {
        visit.exact_guard_evaluation("draw.state.viewport", 0, Some(VIEWPORT_CLASSES[viewport]))
    }) {
        ds::admit_viewport(&mut evaluation, vte, words, range_free, negative_one)
    } else {
        ds::viewport(vte, words, range_free, negative_one)
    }
}

fn state_of_faces_inner<const OBSERVE: bool, const SEAL: bool>(
    regs: &Regs, t: &Targets, facts: &DsFacts, sel: ColorSelect, indexed: bool, faces: Option<u32>, alpha_l0: bool,
    mut shadow: Option<&mut DrawVisit<'_>>,
) -> Result<EmitState, &'static str> {
    use super::drawstate as ds;
    use targets::ctx;
    // (Every decoded `Targets` has an area: its attachments', or the scissors' for a draw with none. A default value has none.)
    let area = t.area().ok_or(targets::refusal::TARGET_SIZE)?;
    let prim = regs.get(Space::Uc, 0x242) & 0x3F;
    // A geometry draw (GS_EN, bit 5 of VGT_SHADER_STAGES_EN) rasterizes the geometry shader's output class (`vgt_gs::raster_prim`); one AND for every other draw.
    let prim = if ctx(regs, 0x28B54) & 0x20 != 0 { vgt_gs::raster_prim(ctx(regs, 0x28A6C), prim) } else { prim };
    let topology = if SEAL && regs.proven_addr(0x30908) && let Some(mut evaluation) = shadow.as_deref_mut()
        .and_then(|visit| visit.exact_guard_evaluation("draw.state.topology", 0, None))
    {
        admit_draw_topology(&mut evaluation, prim)
    } else {
        state_predicate::topology::<false>(prim).value
    }?;
    // PA_CL_VTE_CNTL (0x28818); 0x2840C is the primitive restart index.
    // The depth range outside [0, 1] needs a depth attachment that is not fixed-point (`drawstate::viewport`); a fixed-point one takes it with the
    // depth clamp (`pastate::fixed_point_range`), so the viewport predicate is asked for the range of a float attachment.
    let range_free = t.depth.is_none_or(|d| !d.has_depth || matches!(d.guest, vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT));
    let fixed_point = !range_free;
    let negative_one = ds::clip_negative_one(ctx(regs, 0x28810));
    // The transform enables, the zero and non-finite scales, the half pixel and the vertex window offset (`pastate::geometry`, covpa2v).
    let geometry = super::pastate::geometry(regs, 0, area, || super::pastate::plain_triangles(regs));
    let viewport_raw = state_viewport::<SEAL>(geometry.vte, geometry.words, true, negative_one, 0, shadow.as_deref_mut())?;
    let viewport = super::pastate::shifted(viewport_raw, geometry.shift);
    let window_offset = super::pastate::window_offset(regs);
    let (rects, vport) = targets::scissor_words(regs);
    let s = super::pastate::window_scissor(rects, vport, area, window_offset);
    let scissor = vk::Rect2D {
        offset: vk::Offset2D { x: s.0, y: s.1 },
        extent: vk::Extent2D { width: (s.2 - s.0).max(0) as u32, height: (s.3 - s.1).max(0) as u32 },
    };

    let mode = match faces {
        Some(only) => (ctx(regs, 0x28814) & !3) | only,
        None => ctx(regs, 0x28814),
    };
    let polygon = if SEAL && let Some(mut evaluation) = shadow.as_deref_mut()
        .and_then(|visit| visit.exact_guard_evaluation("draw.state.polygon", 0, None))
    {
        ds::admit_polygon_mode(&mut evaluation, mode, false)
    } else {
        ds::polygon_mode(mode, false)
    }?;
    let lines = matches!(topology, vk::PrimitiveTopology::LINE_LIST | vk::PrimitiveTopology::LINE_STRIP) || polygon == vk::PolygonMode::LINE;
    // PA_SU_SC_MODE_CNTL.PERSP_CORR_DIS (bit 20) is the pixel form's linear interpolation (`pastate::persp_off`, `forms`) where a perspective barycentric input is
    // enabled, and does nothing a program can read where none is: the sealed assembly check sees the word without it.
    let assembly_mode = super::pastate::mode_for_form(mode, rdna::translate::PaForm { persp_off: true, ..Default::default() });
    let point_size = if SEAL && let Some(mut evaluation) = shadow.as_deref_mut()
        .and_then(|visit| visit.exact_guard_evaluation("draw.state.point_size", 0, None))
    {
        ds::admit_points(&mut evaluation, topology, polygon, ctx(regs, 0x2881C), ctx(regs, 0x28A00), ctx(regs, 0x28A04))
    } else {
        ds::points(topology, polygon, ctx(regs, 0x2881C), ctx(regs, 0x28A00), ctx(regs, 0x28A04))
    }?;
    if SEAL && let Some(mut evaluation) = shadow.as_deref_mut()
        .and_then(|visit| visit.exact_guard_evaluation("draw.state.assembly", 0, None))
    {
        ds::admit_assembly(&mut evaluation, assembly_mode, 0, ctx(regs, 0x2881C), ctx(regs, 0x28B94), super::pastate::unmodeled_rule(ctx(regs, 0x2820C)), lines)
    } else {
        ds::assembly(assembly_mode, 0, ctx(regs, 0x2881C), ctx(regs, 0x28B94), super::pastate::unmodeled_rule(ctx(regs, 0x2820C)), lines)
    }?;
    // The clip rectangles, the line stipple and the conservative mode (`pastate`): each its Vulkan state or a named refusal; the clip rectangles' scissor
    // intersection applies to every scissor of the draw (below). Cost: three compares for a draw that uses none of them.
    let pa = super::pastate::decide(regs, topology, polygon, t.depth.is_some())?;
    // The vertex stage's edge flag output (`posexport`): inert in fill mode, a named refusal in any other (`drawstate::vs_out_outputs`). Its layer
    // output is the rendering's layer count (`Targets::layered`, decoded with the targets) and its viewport index output the draw's sixteen
    // viewports and scissors (`viewport_set`, below).
    if SEAL && let Some(mut evaluation) = shadow.as_deref_mut()
        .and_then(|visit| visit.exact_guard_evaluation("draw.state.vertex_outputs", 0, None))
    {
        ds::admit_vs_out_outputs(&mut evaluation, ctx(regs, 0x2881C), polygon == vk::PolygonMode::FILL)
    } else {
        ds::vs_out_outputs(ctx(regs, 0x2881C), polygon == vk::PolygonMode::FILL)
    }?;
    if SEAL && let Some(mut evaluation) = shadow.as_deref_mut()
        .and_then(|visit| visit.exact_guard_evaluation("draw.state.shader_control", 0, None))
    {
        ds::admit_shader_control(&mut evaluation, ctx(regs, 0x2880C) & !(u32::from(alpha_l0) << 7), ctx(regs, 0x28B70))
    } else {
        ds::shader_control(ctx(regs, 0x2880C) & !(u32::from(alpha_l0) << 7), ctx(regs, 0x28B70))
    }?;
    if SEAL && let Some(mut evaluation) = shadow.as_deref_mut()
        .and_then(|visit| visit.exact_guard_evaluation("draw.state.raster_registers", 0, None))
    {
        ds::admit_raster_registers_ms(&mut evaluation, regs, lines, topology == vk::PrimitiveTopology::POINT_LIST || polygon == vk::PolygonMode::POINT, t.raster.samples > 1, ds::Handled::PASS_TWO)
    } else {
        ds::raster_registers_handled(regs, lines, topology == vk::PrimitiveTopology::POINT_LIST || polygon == vk::PolygonMode::POINT, t.raster.samples > 1, ds::Handled::PASS_TWO)
    }?;
    // The window offset and the guard band, which the call above leaves to `pastate` (covpa2v): the bands below one are a scissor of the viewport's
    // centre (`pastate::band_scissor`), each other band a named refusal, at the place the table's own check was.
    let band = super::pastate::guard_band(regs, t.raster.samples > 1)?;
    let dctl = ctx(regs, 0x28800);
    // A rectangle list with the restart on has its restarts consumed by the rewrite (`indexform`, `ARGS_INDEX_WALK_RECT`): its indices have none.
    let restart = !is_rect_list(regs) && ds::restart_enabled(ctx(regs, 0x28A94), ctx(regs, 0x2840C), ds::index_width_of(regs.get(Space::Uc, 0x243)), indexed);
    // Whether the depth test can fail for the stencil operation that runs on a depth failure: from the one rule of the tests that can
    // reject, over the planes bound (`targets::tests_can_reject`). The bounds bit is read only where a depth plane is bound.
    let rejects = targets::tests_can_reject(dctl, t);
    let stencil_dctl = (dctl & !(1 << 3)) | (u32::from(rejects.bounds) << 3);
    let stencil = if SEAL && let Some(mut evaluation) = shadow.as_deref_mut()
        .and_then(|visit| visit.exact_guard_evaluation("draw.state.stencil", 0, None))
    {
        ds::admit_stencil(&mut evaluation, stencil_dctl, targets::stencil_control(regs), facts.refm, facts.refm_bf, facts.s_test, facts.z_test)
    } else {
        ds::stencil(stencil_dctl, targets::stencil_control(regs), facts.refm, facts.refm_bf, facts.s_test, facts.z_test)
    }?;
    let (bias_on, bias, _, bias_unit) = if SEAL && let Some(mut evaluation) = shadow.as_deref_mut()
        .and_then(|visit| visit.exact_guard_evaluation("draw.state.depth_bias", 0, None))
    {
        ds::admit_depth_bias(&mut evaluation, regs, mode, false, t.depth.and_then(|d| d.bias_format()))
    } else {
        ds::depth_bias(regs, mode, false, t.depth.and_then(|d| d.bias_format()))
    }?;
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
    // The clip word with CLIP_DISABLE as what it does (`pastate::clip_normal`) and the clamp range ordered, NaN bounds replaced by the attachment's own
    // limits and cut to a fixed-point format's [0, 1] (`pastate::clamp_words`); the sealed predicates see the state left after those rules.
    let clip_n = super::pastate::clip_normal(ctx(regs, 0x28810), polygon == vk::PolygonMode::FILL);
    // The second forms the draw's rasterizer state needs (`pastate::pa_form`, covpa2v2): user clip planes, the programmable near plane and the position transform are the
    // vertex stage's form, the linear interpolation the pixel stage's. The sealed predicates see the clip word left after the form took its part (`clip_for_form`).
    let mut form = super::pastate::pa_form(regs, clip_n, &geometry, topology == vk::PrimitiveTopology::POINT_LIST || polygon == vk::PolygonMode::POINT, || crate::gpu::vk::try_ctx().map_or_else(Default::default, |c| c.vs_out.clone()))?;
    form.persp_off = super::pastate::persp_off(regs);
    let clip_f = super::pastate::clip_for_form(clip_n, form);
    let [zmin, zmax] = super::pastate::clamp_words(ctx(regs, 0x282D0), ctx(regs, 0x282D4), fixed_point);
    let (mut depth_clamp, depth_clip, discard) =
        if SEAL && let Some(mut evaluation) = shadow.as_deref_mut()
            .and_then(|visit| visit.exact_guard_evaluation("draw.state.clip_volume", 0, None))
        {
            ds::admit_clip_volume(&mut evaluation, clip_f, ctx(regs, 0x2800C), zmin, zmax, [viewport[4], viewport[5]])
        } else {
            ds::clip_volume(clip_f, ctx(regs, 0x2800C), zmin, zmax, [viewport[4], viewport[5]])
        }?;
    // A clamp range that is not the viewport's is the draw's own (VK_EXT_depth_clamp_control, `drawstate::clamp_range`); a viewport depth range outside
    // [0, 1] on a fixed-point depth attachment is clamped to the range cut to [0, 1] (`pastate::fixed_point_range`).
    let mut clamp_range = ds::clamp_range(clip_f, zmin, zmax, [viewport[4], viewport[5]]);
    if let Some(range) = super::pastate::fixed_point_range(ctx(regs, 0x2800C), zmin, zmax, [viewport[4], viewport[5]], fixed_point)? {
        depth_clamp = true;
        clamp_range = Some(range);
    }
    // The clamp beyond the Z clip disables (DISABLE_VIEWPORT_CLAMP, a depth export, a narrow ZMIN and ZMAX): `viewport_clamp::decide`, on the state the rules above left.
    let zmin_zmax = if regs.proven_addr(0x282D0) && regs.proven_addr(0x282D4) { [zmin, zmax] } else { [viewport[4], viewport[5]] };
    let clamp_form = super::viewport_clamp::decide(
        clip_f, ctx(regs, 0x2800C), ctx(regs, 0x2880C), (depth_clamp, depth_clip), clamp_range, facts.z_test, range_free, zmin_zmax, [viewport[4], viewport[5]],
    )?;
    let (depth_clamp, depth_clip, clamp_range) = (clamp_form.clamp, clamp_form.clip, clamp_form.range);
    let fits = if SEAL && let Some(mut evaluation) = shadow.as_deref_mut()
        .and_then(|visit| visit.exact_guard_evaluation("draw.state.clamp_range", 0, None))
    {
        admit_clamp_range(&mut evaluation, range_free, clamp_range)
    } else {
        clamp_range_fits(range_free, clamp_range)
    };
    if !fits {
        return Err(ds::refusal::CLAMP_RANGE);
    }
    // The viewports 1 to 15 of a draw whose vertex stage writes the viewport index (`drawstate::vs_out_viewports`): each from its own transform
    // words and viewport scissor, and its depth clamp the one Vulkan clamps it to. A slot never programmed (all six words zero) is no viewport:
    // it gets viewport 0's values and an empty scissor, a hole the draw names (`refusal::VS_OUT_VIEWPORT_SLOT`). Cost, for such a draw only:
    // fifteen times the work of viewport 0's transform and scissor (about forty register loads and a few dozen f32 operations), one small
    // allocation; nothing for any other draw.
    let mut extra: Vec<(Viewport, vk::Rect2D)> = Vec::new();
    if ds::vs_out_viewports(ctx(regs, 0x2881C)) {
        // The other viewports' ZMIN and ZMAX are compared with the clamp range of viewport 0 below; a clamp state of `viewport_clamp` is a rule about
        // the draw's one depth, not about sixteen viewports' ranges.
        if clamp_form.changed {
            return Err(ds::refusal::VS_OUT_VIEWPORT_CLAMP);
        }
        extra.reserve_exact(ds::VIEWPORTS - 1);
        for n in 1..ds::VIEWPORTS as u32 {
            let words = ds::viewport_words(regs, n);
            if ds::viewport_unprogrammed(words) {
                extra.push((Viewport(viewport), vk::Rect2D::default()));
                continue;
            }
            let g = super::pastate::geometry(regs, n, area, || super::pastate::plain_triangles(regs));
            // The vertex form's position transform is one transform for the draw: a viewport the stage can pick that is not viewport 0's is a named stop.
            if g.xform != geometry.xform {
                return Err(super::pastate::form_refusal::TRANSFORM_BY_VIEWPORT_INDEX);
            }
            let v = state_viewport::<SEAL>(g.vte, g.words, true, negative_one, n as usize, shadow.as_deref_mut())?;
            // A viewport no sample can lie in (`pastate::geometry`): a primitive the vertex stage sends to it draws nothing, an empty scissor.
            if g.discard.is_some() {
                extra.push((Viewport(viewport), vk::Rect2D::default()));
                continue;
            }
            // (A viewport depth range outside [0, 1] on a fixed-point attachment needs the clamp viewport 0 already has: `fixed_point_range`.)
            if fixed_point && super::pastate::depth_outside_unit([v[4], v[5]]) && !depth_clamp && clamp_range.is_none() {
                return Err(ds::refusal::VS_OUT_VIEWPORT_CLAMP);
            }
            let clip = clip_f;
            let [zmin, zmax] = super::pastate::clamp_words(ctx(regs, 0x282D0 + 8 * n), ctx(regs, 0x282D4 + 8 * n), fixed_point);
            let fits = if SEAL && let Some(mut evaluation) = shadow.as_deref_mut().and_then(|visit| {
                visit.exact_guard_evaluation("draw.state.viewport_clamp", 0, Some(VIEWPORT_CLASSES[n as usize]))
            }) {
                ds::admit_viewport_clamp_matches(&mut evaluation, clip, zmin, zmax, [v[4], v[5]], clamp_range)
            } else {
                ds::viewport_clamp_matches(clip, zmin, zmax, [v[4], v[5]], clamp_range)
            };
            if !fits {
                return Err(ds::refusal::VS_OUT_VIEWPORT_CLAMP);
            }
            let (rects, vport) = targets::scissor_words_at(regs, n);
            let s = super::pastate::window_scissor(rects, vport, area, window_offset);
            extra.push((
                Viewport(super::pastate::shifted(v, g.shift)),
                vk::Rect2D { offset: vk::Offset2D { x: s.0, y: s.1 }, extent: vk::Extent2D { width: (s.2 - s.0).max(0) as u32, height: (s.3 - s.1).max(0) as u32 } },
            ));
        }
    }
    // The seven fields: what the registers prove, or a refusal.
    let (bounds_on, depth_bounds) = if SEAL && let Some(mut evaluation) = shadow.as_deref_mut()
        .and_then(|visit| visit.exact_guard_evaluation("draw.state.depth_bounds", 0, None))
    {
        ds::admit_depth_bounds(&mut evaluation, dctl, ctx(regs, 0x28020), ctx(regs, 0x28024))
    } else {
        ds::depth_bounds(dctl, ctx(regs, 0x28020), ctx(regs, 0x28024))
    }?;
    let rop3 = (ctx(regs, 0x28808) >> 16) & 0xFF;
    let logic = if SEAL && let Some(mut evaluation) = shadow.as_deref_mut()
        .and_then(|visit| visit.exact_guard_evaluation("draw.state.logic_operation", 0, None))
    {
        ds::admit_logic_op(&mut evaluation, rop3)
    } else {
        ds::logic_op(rop3)
    }?;
    // AA masks that differ between the pixels of a quad have no Vulkan sample mask: the draw's is all ones and the pixel stage's form writes each
    // pixel's own (`pastate::aa_masks`, `forms::FormKey::out`; `second_form` refuses a draw with no pixel stage).
    let (aa0, aa1) = if super::pastate::aa_masks_differ(regs, t.raster.samples) { (!0, !0) } else { (ctx(regs, 0x28C38), ctx(regs, 0x28C3C)) };
    let seven = Seven {
        sample_mask: if SEAL && let Some(mut evaluation) = shadow.as_deref_mut()
            .and_then(|visit| visit.exact_guard_evaluation("draw.state.sample_mask", 0, None))
        {
            ds::admit_sample_mask(&mut evaluation, aa0, aa1, t.raster.samples)
        } else {
            ds::sample_mask_of(aa0, aa1, t.raster.samples)
        }?,
        alpha_to_coverage: if SEAL && let Some(mut evaluation) = shadow.as_deref_mut()
            .and_then(|visit| visit.exact_guard_evaluation("draw.state.alpha_to_coverage", 0, None))
        {
            ds::admit_alpha_to_coverage(&mut evaluation, ctx(regs, 0x28B70), ctx(regs, 0x2880C))
        } else {
            ds::alpha_to_coverage(ctx(regs, 0x28B70), ctx(regs, 0x2880C))
        }?,
        alpha_to_one: false,
        logic_enable: logic.is_some(),
        logic_op: logic,
        depth_clip,
        depth_bounds_test: bounds_on,
        depth_bounds,
    };
    // PS_INVOKE_DISABLE (DB_RENDER_CONTROL bit 13) with no depth or stencil plane bound: the pixel stage is never invoked, so nothing is
    // written: `rasterizerDiscardEnable` (`targetstate`; `targets::decode` refused the word with a plane bound). Census `ps_invoke_disabled`.
    // A viewport 0 that no sample can lie in (`pastate::geometry`: a non-finite or zero scale): nothing is rasterized; a draw whose vertex stage picks the
    // viewport (`vs_out_viewports`) still draws through the others, so its viewport 0 gets an empty scissor instead (below).
    let by_index = ds::vs_out_viewports(ctx(regs, 0x2881C));
    let discard = discard || super::targetstate::ps_invoke_disabled(regs) || (geometry.discard.is_some() && !by_index);
    let emission = RasterEmission {
        discard,
        polygon,
        line_width: if SEAL && let Some(mut evaluation) = shadow.as_deref_mut()
            .and_then(|visit| visit.exact_guard_evaluation("draw.state.line_width", 0, Some(if lines { "lines" } else { "non_line" })))
        {
            ds::admit_line_width(&mut evaluation, ctx(regs, 0x28A08), lines)
        } else {
            ds::line_width(ctx(regs, 0x28A08), lines)
        }?,
        // The rasterizer's samples (`msaa::decide`, in `Targets::raster`): the count of the bound attachments, one for every draw of the saved frames.
        samples: vk::SampleCountFlags::from_raw(t.raster.samples),
    };
    // The clears (covdbs2 rows 1 and 2): the depth is the register's value for every covered fragment, the viewport's depth range [c, c]; a depth clamp that
    // would move c, outside the clamp's range, is the named refusal. The clamp is checked against the range of the draw (`clamp_range`, else the viewport's own).
    let (viewport, extra) = if facts.clear_z {
        let mut extra = extra;
        let c = ctx(regs, depth_block::DB_DEPTH_CLEAR);
        let cf = f32::from_bits(c);
        let [a, b] = [viewport[4], viewport[5]].map(f32::from_bits);
        let range = clamp_range.map_or((a.min(b), a.max(b)), |[lo, hi]| (f32::from_bits(lo), f32::from_bits(hi)));
        if depth_clamp && !(range.0 <= cf && cf <= range.1) {
            return Err(targets::refusal::DEPTH_CLEAR_UNSUPPORTED);
        }
        let at_c = |mut v: [u32; 6]| { v[4] = c; v[5] = c; v };
        let moved = at_c(viewport);
        for e in extra.iter_mut() {
            e.0.0 = at_c(e.0.0);
        }
        (moved, extra)
    } else {
        (viewport, extra)
    };
    let mut state = EmitState::from_facts(topology, viewport, scissor, &raster, facts, depth_clamp, &seven, emission);
    if facts.clear_z || facts.clear_s {
        dbforms::apply_clear(&mut state, facts, ctx(regs, depth_block::DB_STENCIL_CLEAR));
    }
    if t.colors.iter().any(Option::is_some) {
        dbforms::apply_depth_result(depth_block::depth_result_form(dctl, facts.z_test, facts.z_write, facts.s_test, facts.has_z)?, dctl, &mut state)?;
    }
    state.extra = extra;
    state.pa = pa.emit;
    state.pa.form = form;
    // A zero scale under the overestimate mode: the primitives that collapse, for the device's answer (`pastate::degenerate`, `State::validate`).
    state.pa.degenerate = super::pastate::degenerate(&geometry, state.pa.conservative, topology, polygon);
    if pa.scissor.is_some() {
        state.scissor = super::pastate::clip_scissor(state.scissor, pa.scissor);
        for (_, rect) in &mut state.extra {
            *rect = super::pastate::clip_scissor(*rect, pa.scissor);
        }
    }
    if geometry.discard.is_some() && by_index {
        state.scissor.extent = vk::Extent2D { width: 0, height: 0 };
    }
    // The guard band below the viewport (`pastate::guard_band`) as a scissor of the band, for every viewport.
    if band != super::pastate::Band::default() {
        // With the position transform the Vulkan viewport is the render area: the band is the console's viewport's (`Xform::words`).
        let console = geometry.xform.map(|x| {
            let [xs, xo, ys, yo, ..] = x.words.map(f32::from_bits);
            super::pastate::shifted([xo - xs, yo - ys, 2.0 * xs, 2.0 * ys, 0.0, 0.0].map(f32::to_bits), geometry.shift)
        });
        let at = |rect: vk::Rect2D, v: &Viewport| {
            let (x0, y0, x1, y1) = super::pastate::band_scissor(
                (rect.offset.x, rect.offset.y, rect.offset.x + rect.extent.width as i32, rect.offset.y + rect.extent.height as i32), console.unwrap_or(v.0), band);
            vk::Rect2D { offset: vk::Offset2D { x: x0, y: y0 }, extent: vk::Extent2D { width: (x1 - x0).max(0) as u32, height: (y1 - y0).max(0) as u32 } }
        };
        state.scissor = at(state.scissor, &state.viewport);
        for (v, rect) in &mut state.extra {
            *rect = at(*rect, v);
        }
    }
    state.clip_negative_one = negative_one;
    state.provoking_last = ds::provoking_last(mode);
    // The draw's fragment shading rate (covdbz4; full rate for every draw whose enable and combiner are clear, the saves' words).
    state.fsr = super::shading_rate::fsr_of(regs, true);
    state.line_mode = if SEAL && let Some(mut evaluation) = shadow.as_deref_mut()
        .and_then(|visit| visit.exact_guard_evaluation("draw.state.line_mode", 0, Some(if lines { "lines" } else { "non_line" })))
    {
        ds::admit_line_mode(&mut evaluation, ctx(regs, 0x28BDC), lines)
    } else {
        ds::line_mode(ctx(regs, 0x28BDC), lines)
    }?;
    state.clamp_range = clamp_range;
    state.sample_locations = t.raster.locations;
    state.depth_attached = t.depth.is_some();
    state.bias_unit = bias_unit;
    state.point_size = point_size;
    // (PA_SU_POINT_MINMAX of a point whose size the vertex stage's program gives: `State::validate` compares it with the device's pointSizeRange.)
    state.point_limits = ((ctx(regs, 0x28A04) & 0xFFFF) as u16, (ctx(regs, 0x28A04) >> 16) as u16);
    let count = t.color_count();
    state.color_count = count as u8;
    // The logic op (one for the draw in Vulkan) applies to the slots whose CB_BLENDn_CONTROL.DISABLE_ROP3 (bit 31) is clear:
    // they must all be the written ones, none blends, and none is a float or sRGB target (the Vulkan specification applies a
    // logic op to neither).
    let mut rop_slots = (false, false);
    for (i, slot) in t.colors.iter().enumerate() {
        let Some(slot) = slot else { continue };
        let control = ctx(regs, 0x28780 + 4 * i as u32);
        let enable = !blend_disabled(control);
        let mut blend = state.colors[i];
        // The CB's write mask names exported components; a target whose channels hold them in another order is masked by channel
        // (`format_table::stored_write_mask`).
        if super::images::format_table::packed_mask_partial(sel.mask(i), slot.swz) {
            return Err(ds::refusal::PACK_MASK_PARTIAL);
        }
        blend.write_mask = vk::ColorComponentFlags::from_raw(u32::from(super::images::format_table::stored_write_mask(sel.mask(i), slot.swz, super::images::format_table::target_channels(slot.format))));
        if enable {
            // A slot whose CB_COLORn_INFO.BLEND_BYPASS is set, or whose number type is UINT or SINT (AMD drivers always bypass there: Mesa
            // `ac_descriptors.c` "set blend bypass according to docs if SINT/UINT"), writes the source. Vulkan, Fragment Operations: "Blending
            // is only defined for floating-point, UNORM, SNORM, and sRGB formats", so the slot is drawn with `blendEnable` false
            // (`targetstate`; census `blend_bypass_writes_source`). Any other slot takes the equation (a factor that reads the second
            // source is served by the program's dual-source form, `form_need`).
            // The equation (its factors, SRC1_* among them) is read only for a slot that blends: a bypassed slot never picks the dual-source
            // form (`form_need` reads `blend.enable`) and is never refused for an equation it does not use.
            if !super::targetstate::slot_bypasses_blend(ctx(regs, 0x28C70 + 0x3C * i as u32)) {
                // Separate-face decodes can be discarded by the later order check.
                let e = if SEAL && faces.is_none() && regs.proven_addr(0x28780 + 4 * i as u32)
                    && let Some(mut evaluation) = shadow.as_deref_mut()
                        .and_then(|visit| survey_seal::blend_equation(visit, i))
                {
                    state_predicate::admit_blend_equation(&mut evaluation, control)
                } else {
                    state_predicate::blend_equation::<false>(control).value
                }?;
                // FORCE_DST_ALPHA_1 (CB_COLORn_ATTRIB bit 17): the destination alpha reads 1 in the blend (`tables::force_dst_alpha_one`).
                // Where an equation alone is not the console's result, the draw is served by the fold form (`fold_need`, `forms`): the equation here is
                // the one the Vulkan blend runs with it.
                // A slot the draw writes no channel of (the program exports no such slot, or its masks are zero: the console writes nothing there, so
                // the fold has nothing to do, covcb2b3) is no draw's to refuse for an equation it never runs: the equation is as the plan gives it where
                // it can and the game's own where it cannot.
                let (e, _fold) = if sel.mask(i) == 0 {
                    ds::forced_dst_alpha_plan(e, slot.format, ctx(regs, 0x28C74 + 0x3C * i as u32), 0, blend_constants(regs), i).unwrap_or((e, None))
                } else {
                    ds::forced_dst_alpha_plan(e, slot.format, ctx(regs, 0x28C74 + 0x3C * i as u32), sel.mask(i), blend_constants(regs), i)?
                };
                // Only a format whose features say it can blend (the device's report, not the format's class alone): a slot that is not
                // bypassed is a float, UNORM, SNORM or sRGB one, which Vulkan defines blending for.
                let blendable = state_predicate::blend_offer::<false>(slot.format, |format| {
                    if OBSERVE { ds::observed_blend_offer(format) } else { Some(ds::blendable(format)) }
                }).value
                    .ok_or("unknown:blend_format:device_offer")?;
                let offered = if SEAL && faces.is_none() && crate::gpu::vk::try_ctx().is_some()
                    && let Some(mut evaluation) = shadow.as_deref_mut()
                        .and_then(|visit| survey_seal::blend_offer(visit, i, slot.format, blendable))
                {
                    state_predicate::admit_blend_offer(&mut evaluation, blendable)
                } else {
                    state_predicate::admit_blend_offer(&mut rdna::seal::Evaluation::off(), blendable)
                };
                if !offered {
                    return Err(ds::refusal::BLEND_FORMAT);
                }
                ds::swap_blend(slot.swz, super::images::format_table::target_channels(slot.format), [e.src_color, e.dst_color, e.src_alpha, e.dst_alpha])?;
                blend.enable = true;
                blend.color = (e.src_color, e.dst_color, e.color_op);
                blend.alpha = (e.src_alpha, e.dst_alpha, e.alpha_op);
            }
        }
        if logic.is_some() && sel.mask(i) != 0 {
            if control & (1 << 31) == 0 {
                rop_slots.0 = true;
                ds::forced_dst_alpha_logic(ctx(regs, 0x28C74 + 0x3C * i as u32), logic.unwrap_or(vk::LogicOp::COPY), slot.format, sel.mask(i))?;
                let logic_blend_fits = if SEAL && let Some(mut evaluation) = shadow.as_deref_mut()
                    .and_then(|visit| visit.exact_guard_evaluation("draw.state.logic_blend", 0, Some(LOGIC_BLEND_SLOTS[i])))
                {
                    admit_logic_blend(&mut evaluation, enable)
                } else {
                    !enable
                };
                if !logic_blend_fits {
                    return Err(ds::refusal::LOGIC_OP_BLEND);
                }
                let logic_format_supported = if SEAL && let Some(mut evaluation) = shadow.as_deref_mut()
                    .and_then(|visit| visit.exact_guard_evaluation("draw.state.logic_format", 0, Some(LOGIC_BLEND_SLOTS[i])))
                {
                    ds::admit_logic_format(&mut evaluation, slot.format)
                } else {
                    ds::takes_logic_op(slot.format)
                };
                if !logic_format_supported {
                    return Err(ds::refusal::LOGIC_OP_FLOAT);
                }
            } else {
                rop_slots.1 = true;
            }
        }
        state.colors[i] = blend;
    }
    let logic_slots_fit = if SEAL && let Some(mut evaluation) = shadow.as_deref_mut()
        .and_then(|visit| visit.exact_guard_evaluation("draw.state.logic_mixed_slots", 0, None))
    {
        admit_logic_slots(&mut evaluation, rop_slots.0, rop_slots.1)
    } else {
        logic_slots_compatible(rop_slots)
    };
    if !logic_slots_fit {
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

/// A sampler/image pair whose sampler index the translation reads from the pair's row of the stage's SGPR data (`StageIo::pairs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairRow {
    pub img: usize,
    pub smp: usize,
    /// The row's first dword in the stage's data (`rdna::translate::pair_row_offset`): the plain sampler's index, then the comparing
    /// one's; an image table's row is that many dwords for each kind (the entries' indices of each).
    pub at: usize,
    pub table: bool,
    /// The plain sampler's overflow column, followed by the comparing sampler's column.
    over_column: usize,
    /// The translation samples the pair without depth comparison / with it.
    pub plain: bool,
    pub compare: bool,
}

/// One thing a stage binds, in the translation's order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Item {
    Sgpr { binding: u32, uniform: bool },
    Buffer { binding: u32, res: usize },
    /// A buffer or global base the stage reads by device address (`Spec::addresses`): no descriptor, an address entry in the
    /// stage's SGPR data.
    Address { res: usize },
    Image { binding: u32, res: usize },
    Sampler { binding: u32, res: usize },
    /// The same S# with depth comparison on (`BindingKind::CompareSampler`): the sampler of its depth-compare instructions.
    CompareSampler { binding: u32, res: usize },
    /// The stage's loop-watchdog scratch buffer: a slot of the draw lane's own zeroed buffer.
    #[cfg(feature = "loop-watchdog")]
    Watchdog { binding: u32 },
    /// A T# the stage stores to (a storage image view in GENERAL).
    StorageImage { binding: u32, res: usize },
    /// An image table (`ResKind::ImageTable`): a bindless program's table block holds the bindless index of each entry.
    ImageTable { binding: u32, res: usize },
    /// A formatted buffer (`rdna::translate::fmtplan`): a vertex attribute (the card's vertex input unit reads the V#'s range as a
    /// vertex buffer, `vtxin`) or a texel buffer view in the bindless table (its index in the bind block).
    Formatted { res: usize },
}

#[derive(Clone, Copy)]
enum SamplerUse<'a> {
    Single { smp: usize, bindless: bool },
    Pair(&'a PairRow),
}

enum SamplerUses {
    Single(SampleUses),
    Pair(Vec<(PairKey, SampleUses)>),
}

impl SamplerUses {
    fn single(self) -> SampleUses {
        let Self::Single(uses) = self else { unreachable!("single sampler decision") };
        uses
    }

    fn pair(self) -> Vec<(PairKey, SampleUses)> {
        let Self::Pair(uses) = self else { unreachable!("paired sampler decision") };
        uses
    }
}

impl StageIo {
    /// The stage's bindings this lane binds; any other kind is refused by name (nothing is bound as a guess).
    pub fn items(&self) -> Result<Vec<Item>, &'static str> {
        self.items_check::<false>().value
    }

    #[inline]
    fn items_check<const OBSERVE: bool>(&self) -> ProductionCheck<Result<Vec<Item>, &'static str>> {
        let result = self.admit_stage_items(&mut rdna::seal::Evaluation::off());
        ProductionCheck::new::<OBSERVE>("draw.rs::items_check", result,
            |result| result.as_ref().map(|_| ()).map_err(|&name| name))
    }

    #[inline]
    fn stage_items_predicate<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Result<Vec<Item>, &'static str> {
        if self.address_mode {
            return rdna::decide!(P, evaluation, "draw.stage.items.address_mode", Err(refusal::ADDRESS_MODE));
        }
        if self.batched {
            return rdna::decide!(P, evaluation, "draw.stage.items.batched", Err(refusal::BATCHED));
        }
        let mut out = Vec::with_capacity(self.bindings.len());
        for b in &self.bindings {
            out.push(match b.kind {
                BindingKind::SgprData => Item::Sgpr { binding: b.binding, uniform: false },
                BindingKind::SgprUniform => Item::Sgpr { binding: b.binding, uniform: true },
                BindingKind::Buffer(res) => Item::Buffer { binding: b.binding, res },
                BindingKind::Address(res) if self.addressing.on => Item::Address { res },
                BindingKind::Image(res) => Item::Image { binding: b.binding, res },
                BindingKind::ImageArray(res) => {
                    // A class-agnostic translation declares the same table for each numeric class. It has one SGPR index row.
                    if out.iter().any(|i| matches!(*i, Item::ImageTable { res: r, .. } if r == res)) {
                        continue;
                    }
                    Item::ImageTable { binding: b.binding, res }
                }
                BindingKind::Sampler(res) => Item::Sampler { binding: b.binding, res },
                BindingKind::CompareSampler(res) if self.compare_pairs.iter().any(|&(_, smp)| smp == res) =>
                    Item::CompareSampler { binding: b.binding, res },
                BindingKind::CompareSampler(_) => {
                    return rdna::decide!(P, evaluation, "draw.stage.items.compare_pair_missing", Err(refusal::COMPARE_SAMPLER));
                }
                #[cfg(feature = "loop-watchdog")]
                BindingKind::Watchdog => Item::Watchdog { binding: b.binding },
                BindingKind::StorageImage(res) => Item::StorageImage { binding: b.binding, res },
                BindingKind::TexelBuffer(res) => Item::Formatted { res },
                other => {
                    let reason = match other {
                        // A default build binds no watchdog.
                        #[cfg(not(feature = "loop-watchdog"))]
                        BindingKind::Watchdog => cs_refusal::LOOP_WATCHDOG_NOT_BUILT,
                        _ => refusal::binding_kind(other),
                    };
                    return rdna::decide!(P, evaluation, "draw.stage.items.binding_unsupported", Err(reason));
                }
            });
        }
        // The vertex attributes have no binding: the vertex input unit reads them.
        for &(res, form) in &self.fmt.forms {
            if form == Form::Attribute && !self.fmt.has_form(res, Form::Texel) {
                out.push(Item::Formatted { res });
            }
        }
        rdna::decide!(P, evaluation, "draw.stage.items.decoded", Ok(out))
    }

    #[inline]
    fn admit_stage_items<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>,
    ) -> Result<Vec<Item>, &'static str> {
        let result = self.stage_items_predicate(evaluation);
        rdna::consume_decision!(P, evaluation, "draw.stage.items.consume", result)
    }

    #[inline]
    fn stage_items_at<const OBSERVE: bool>(
        &self, stage: &'static str, visit: Option<&mut DrawVisit<'_>>,
    ) -> Result<Vec<Item>, &'static str> {
        if OBSERVE && let Some(mut evaluation) = visit.and_then(|visit| {
            survey_seal::exact(visit, survey_seal::STAGE_ITEMS, stage, "prepared stage and translated binding list", 0)
        }) {
            return self.admit_stage_items(&mut evaluation);
        }
        self.items()
    }

    /// `items` without the images (sampled or stored) and samplers the device resolves (`gpu_res`): the CPU has no resource to bind for them.
    pub fn cpu_items(&self, mut items: Vec<Item>) -> Vec<Item> {
        if !self.gpu_res.is_empty() {
            items.retain(|i| !matches!(*i, Item::Image { res, .. } | Item::StorageImage { res, .. } | Item::ImageTable { res, .. } | Item::Sampler { res, .. } | Item::Address { res } if self.gpu_res.iter().any(|g| g.res == res)));
        }
        items
    }

    fn table_layout(&self, res: usize) -> Result<super::bindless::TableLayout, &'static str> {
        self.table_layouts.get(res).copied().flatten().ok_or(refusal::BINDING_MISMATCH)
    }

    fn table_extent(&self, block: &[u32], res: usize) -> Result<super::bindless::TableExtent, &'static str> {
        Ok(super::bindless::TableExtent::read(block, self.table_layout(res)?.bind))
    }

    fn resolver_job_count(&self) -> Result<usize, &'static str> {
        let mut count = self.gpu_loads.len();
        for g in &self.gpu_res {
            if g.table {
                count += draw_table_entry_count(g)?;
                continue;
            }
            count += 1;
            if g.kind == resolve::Kind::Sampler {
                for p in self.pairs.iter().filter(|p| p.smp == g.res && p.plain) {
                    if p.table && self.empty_image_table(p.img) {
                        continue;
                    }
                    count += if p.table {
                        self.table_extent_len(p.img)?.max(super::bindless::TABLE_FIXED)
                    } else {
                        1
                    };
                }
            }
        }
        Ok(count)
    }

    fn table_extent_len(&self, res: usize) -> Result<usize, &'static str> {
        if let Some(g) = self.gpu_res.iter().find(|g| g.table && g.res == res) {
            draw_table_entry_count(g)
        } else {
            Ok(self.table(res)?.len())
        }
    }

    /// Which decision the table's extent takes, as the class of its executed-run evaluation.
    fn table_extent_class(&self, res: usize) -> &'static str {
        match self.table_extent_len(res) {
            Err(_) => "length_refused",
            Ok(len) if super::bindless::table_gate(len as u64).is_err() => "gate_refused",
            Ok(_) => "admitted",
        }
    }

    #[inline]
    fn table_extent_admission<const OBSERVE: bool>(&self, res: usize) -> ProductionCheck<Result<usize, &'static str>> {
        let result = admit_table_extent(&mut rdna::seal::Evaluation::off(), self.table_extent_len(res), super::bindless::table_gate);
        ProductionCheck::new::<OBSERVE>("draw.rs::StageIo::table_extent_admission", result,
            |result| result.as_ref().map(|_| ()).map_err(|&name| name))
    }

    /// Shader reach for a vector V# without a byte limit.
    pub(super) fn proven_reach(&self, res: usize, v: &crate::gpu::desc::Vsharp) -> Option<u64> {
        if !v.unchecked() {
            return None;
        }
        // (A swizzled V#'s reach is its swizzled address of the stage's own offsets and index: `fmtbuf::swizzled_bytes`.)
        if super::fmtbuf::swizzled(v) {
            return super::fmtbuf::swizzled_bytes(v, self.swz_use.get(res).and_then(|u| u.reach), self.lanes()).ok().flatten();
        }
        super::ranges::linear_bytes(v, self.reach.get(res).copied().flatten())
    }

    /// The lanes of one of the stage's waves.
    pub(super) fn lanes(&self) -> u32 {
        if self.wave64 { 64 } else { 32 }
    }

    pub(super) fn names_unchecked(&self, res: usize) -> bool {
        self.ring_buffer && self.addressing.on && !(self.fmt.has_form(res, Form::Texel) && self.fmt.has_form(res, Form::Attribute))
    }


    /// The resources whose extent no proof gives and whose every lane the translated shader checks against the bound length (a global
    /// pointer of a stage with the global ring, `ring_global`; a V# that checks no offset, `names_unchecked`, outside the texel and attribute
    /// forms) are bound by the game's own GPU-visible mapping that holds their base (`ptrext::pointer_extent`; a written one needs
    /// PROT_GPU_WRITE). Read by address, the VkBuffer behind the range (the arena run) is the device's limit. A base the rule refuses keeps
    /// the resource unbounded, with the rule's name for the run-all stand-in. Returns how many were bound (the census row
    /// `buffer_unbounded_arena_run`). A stage whose globals are all proven binds exactly as before. Cost: one map lookup, one image cut
    /// and one arena locate per such resource.
    pub(super) fn bind_map_extents(&mut self, arena: &dyn super::issue::seam::Arena, images: &dyn ImageStore) -> u32 {
        self.map_extent.clear();
        if !self.addressing.on {
            return 0;
        }
        let mut bound = 0;
        for i in 0..self.resources.len() {
            let base = match &self.resources[i] {
                Resolved::Global(base, None) if self.ring_global => *base,
                Resolved::Buffer(v) if self.names_unchecked(i) && !self.fmt.has_form(i, Form::Attribute)
                    && !self.fmt.has_form(i, Form::Texel)
                    && self.buffer(i) == Err(refusal::BUFFER_UNBOUNDED) => v.base,
                _ => continue,
            };
            let extent = super::ptrext::pointer_extent(arena, images, base, self.is_written(i), None).map(|b| b.len);
            bound += u32::from(extent.is_ok());
            self.map_extent.push((i, extent));
        }
        bound
    }

    /// The length `bind_map_extents` bound resource `res` to.
    fn map_len(&self, res: usize) -> Option<u64> {
        self.map_extent.iter().find(|(i, _)| *i == res).and_then(|(_, e)| e.ok())
    }

    /// Only address-based reads with bounds checks can use a zero-length
    /// substitute. Unknown writers go through the ordinary skip/taint path.
    fn use_null_reads(&mut self, stood: &mut Vec<taint::StandIn>) {
        if !self.addressing.on {
            return;
        }
        for (i, resource) in self.resources.iter().enumerate() {
            if self.is_written(i) || self.map_len(i).is_some() {
                continue;
            }
            // A base the map-extent rule refused names that rule.
            let rule = self.map_extent.iter().find(|(k, _)| *k == i).and_then(|(_, e)| e.err());
            let (addr, hole) = match resource {
                Resolved::Global(base, None) if self.ring_global => (*base, refusal::BUFFER_UNBOUNDED_GLOBAL),
                Resolved::Buffer(v) if self.names_unchecked(i) && !self.fmt.has_form(i, Form::Attribute)
                    && !self.fmt.has_form(i, Form::Texel)
                    && self.buffer(i) == Err(refusal::BUFFER_UNBOUNDED) => (v.base, refusal::BUFFER_UNBOUNDED),
                _ => continue,
            };
            self.null_reads.push(i);
            stood.push(taint::StandIn { name: "buffer_empty_unproven_range", hole: rule.unwrap_or(hole), addr });
        }
    }

    /// The buffer a resource names: guest range, stride and the structured-range limit of its info block.
    #[inline]
    pub(super) fn buffer(&self, res: usize) -> Result<(GuestRange, u32, u32), &'static str> {
        self.buffer_decision::<false>(res).result
    }

    #[inline]
    fn buffer_decision<const OBSERVE: bool>(&self, res: usize) -> DrawDecision<(GuestRange, u32, u32)> {
        let result = self.admit_buffer_descriptor(&mut rdna::seal::Evaluation::off(), res, ());
        DrawDecision::new::<OBSERVE>(DrawGate::BufferDescriptor, result)
    }

    #[inline]
    fn buffer_descriptor_predicate<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, res: usize, watch: impl RangeWatch,
    ) -> Result<(GuestRange, u32, u32), &'static str> {
        match self.buffer_with(res, watch) {
            Ok(buffer) => rdna::decide!(P, evaluation, "draw.stage.buffer_descriptor.decoded", Ok(buffer)),
            Err(reason) => rdna::decide!(P, evaluation, "draw.stage.buffer_descriptor.refused", Err(reason)),
        }
    }

    #[inline]
    fn admit_buffer_descriptor<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, res: usize, watch: impl RangeWatch,
    ) -> Result<(GuestRange, u32, u32), &'static str> {
        let result = self.buffer_descriptor_predicate(evaluation, res, watch);
        rdna::consume_decision!(P, evaluation, "draw.stage.buffer_descriptor.consume", result)
    }

    fn buffer_with(&self, res: usize, watch: impl RangeWatch) -> Result<(GuestRange, u32, u32), &'static str> {
        // A V# in AMD's swizzled layout (ADD_TID_ENABLE or SWIZZLE_ENABLE; RDNA 2 ISA, 8.1, Tables 33 and 37, "Swizzled Buffer Addressing") has
        // another address formula than the linear one every translated access of the stage computes (`buffer_addr`). A vector access of it is
        // served where the stage reads its buffers by address, whose translation has the swizzled side of every buffer access
        // (`rdna::translate::mem::swz_branch`): its bound is `fmtbuf::swizzled_bytes`; a stage with no address block names
        // `buffer_swizzled_addressing` (a native bindless compute stage with a buffer always has one, `specialization_spec`).
        // A scalar memory read of it is a linear read: "Buffer constant fields used: base_address, stride, num_records. Other fields are ignored.
        // Scalar memory read does not support swizzled buffers. Stride is used only for memory address bounds checking" (RDNA2 ISA 7.2.1), so
        // it binds `ranges::scalar_span` whatever SWIZZLE_ENABLE and ADD_TID say. A native plan keeps the scalar and the vector reads of one V#
        // as two resources (`Plan::resource` with `native_table_offsets`), each bound by its own rule (`scalar_reads_of_a_swizzled_v_sharp_are_linear`).
        // An undecided V# (`fmtbuf::executed_only`) is named by the lane that runs an access through it: the stage needs its address block and the
        // refusal ring for that (`ring_buffer`), or the refusal comes back at the bind, as it was at decode.
        if let Some(Resolved::Buffer(v)) = self.resources.get(res) {
            if let Some(name) = super::fmtbuf::deferred_name(v) {
                if !(self.addressing.on && self.ring_buffer) {
                    return Err(name);
                }
            }
        }
        let swz_size = match self.resources.get(res) {
            Some(Resolved::Buffer(v)) if super::fmtbuf::swizzled(v) && !self.swz_use.get(res).is_some_and(|u| u.scalar) => {
                if !self.addressing.on {
                    return Err(super::fmtbuf::refusal::SWIZZLED_ADDRESSING);
                }
                let u = self.swz_use.get(res).copied().unwrap_or_default();
                Some(super::fmtbuf::swizzled_bytes(v, u.reach, self.lanes())?)
            }
            _ => None,
        };
        let (base, size, stride, limit, kind) = match self.resources.get(res) {
            Some(Resolved::Buffer(v)) if swz_size.is_none() && self.swz_use.get(res).is_some_and(|u| u.scalar) => {
                let range = super::ranges::scalar_span(v);
                (range.base, Some(range.len), 0, u32::MAX, rdna::analysis::ResKind::Buffer)
            }
            Some(Resolved::Buffer(v)) => (
                v.base,
                swz_size.unwrap_or_else(|| {
                    if watch.enabled() && self.null_reads.contains(&res) {
                        // The replay substitute below supplies the length.
                        None
                    } else {
                        super::ranges::linear_bytes_with(v, || self.reach.get(res).copied().flatten(), watch).or_else(|| self.map_len(res))
                    }
                }),
                v.stride,
                v.index_limit(),
                rdna::analysis::ResKind::Buffer,
            ),
            Some(Resolved::Global(base, n)) => (*base, n.or_else(|| self.map_len(res)), 0, u32::MAX, rdna::analysis::ResKind::Global),
            _ => return Err(refusal::BINDING_MISMATCH),
        };
        let len = if self.null_reads.contains(&res) { 0 } else { super::ranges::require_bytes_with(size, kind, watch)? };
        u32::try_from(len).map_err(|_| "buffer_over_shader_range")?;
        Ok((super::ranges::guest_range_with(base, len, watch)?, stride, limit))
    }

    fn texture(&self, res: usize) -> Result<[u32; 8], &'static str> {
        self.image_descriptor::<false>(res, false).value
    }

    #[inline]
    fn image_descriptor<const OBSERVE: bool>(&self, res: usize, write: bool) -> ProductionCheck<Result<[u32; 8], &'static str>> {
        let result = self.admit_image_descriptor(&mut rdna::seal::Evaluation::off(), res, write);
        ProductionCheck::new::<OBSERVE>("draw.rs::StageIo::image_descriptor", result,
            |result| result.as_ref().map(|_| ()).map_err(|&name| name))
    }

    #[inline]
    fn image_descriptor_predicate<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, res: usize, write: bool,
    ) -> Result<[u32; 8], &'static str> {
        if write && !self.is_written(res) {
            return rdna::decide!(P, evaluation, "draw.stage.image_descriptor.not_written", Err(refusal::BINDING_MISMATCH));
        }
        match self.resources.get(res) {
            Some(Resolved::Image(t)) => rdna::decide!(P, evaluation, "draw.stage.image_descriptor.decoded", Ok(t.raw)),
            Some(Resolved::ImageTable(_)) => rdna::decide!(P, evaluation, "draw.stage.image_descriptor.table", Err(refusal::IMAGE_TABLE)),
            _ => rdna::decide!(P, evaluation, "draw.stage.image_descriptor.mismatch", Err(refusal::BINDING_MISMATCH)),
        }
    }

    #[inline]
    fn admit_image_descriptor<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, res: usize, write: bool,
    ) -> Result<[u32; 8], &'static str> {
        let result = self.image_descriptor_predicate(evaluation, res, write);
        rdna::consume_decision!(P, evaluation, "draw.stage.image_descriptor.consume", result)
    }

    /// The entries of an image table resource (None: no usable T#).
    fn table(&self, res: usize) -> Result<&[Option<Tsharp>], &'static str> {
        self.table_check::<false>(res).value
    }

    #[inline]
    fn table_check<const OBSERVE: bool>(&self, res: usize) -> ProductionCheck<Result<&[Option<Tsharp>], &'static str>> {
        let result = self.admit_table_descriptor(&mut rdna::seal::Evaluation::off(), res);
        ProductionCheck::new::<OBSERVE>("draw.rs::StageIo::table_check", result,
            |result| result.as_ref().map(|_| ()).map_err(|&name| name))
    }

    #[inline]
    fn table_descriptor_predicate<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, res: usize,
    ) -> Result<&[Option<Tsharp>], &'static str> {
        match self.resources.get(res) {
            Some(Resolved::ImageTable(entries)) => rdna::decide!(P, evaluation, "draw.stage.table_descriptor.decoded", Ok(entries.as_slice())),
            _ => rdna::decide!(P, evaluation, "draw.stage.table_descriptor.mismatch", Err(refusal::BINDING_MISMATCH)),
        }
    }

    #[inline]
    fn admit_table_descriptor<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, res: usize,
    ) -> Result<&[Option<Tsharp>], &'static str> {
        let result = self.table_descriptor_predicate(evaluation, res);
        rdna::consume_decision!(P, evaluation, "draw.stage.table_descriptor.consume", result)
    }

    #[inline]
    fn image_descriptor_at<const OBSERVE: bool>(
        &self, res: usize, write: bool, stage: &str, visit: Option<&mut DrawVisit<'_>>,
    ) -> Result<[u32; 8], &'static str> {
        if OBSERVE && let Some(mut evaluation) =
            survey_seal::resource(visit, survey_seal::IMAGE_DESCRIPTOR, stage)
        {
            return self.admit_image_descriptor(&mut evaluation, res, write);
        }
        self.image_descriptor::<false>(res, write).value
    }

    fn empty_image_table(&self, res: usize) -> bool {
        self.table(res).is_ok_and(|entries| entries.is_empty()) && !self.gpu_res.iter().any(|g| g.table && g.res == res)
    }

    /// The T# a stage stores to: the resource must be one the stage's code writes.
    fn storage_texture(&self, res: usize) -> Result<[u32; 8], &'static str> {
        self.image_descriptor::<false>(res, true).value
    }

    fn sampler(&self, res: usize) -> Result<[u32; 4], &'static str> {
        self.sampler_check::<false>(res).value
    }

    #[inline]
    fn sampler_check<const OBSERVE: bool>(&self, res: usize) -> ProductionCheck<Result<[u32; 4], &'static str>> {
        let result = self.admit_sampler_descriptor(&mut rdna::seal::Evaluation::off(), res);
        ProductionCheck::new::<OBSERVE>("draw.rs::StageIo::sampler_check", result,
            |result| result.as_ref().map(|_| ()).map_err(|&name| name))
    }

    #[inline]
    fn sampler_descriptor_predicate<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, res: usize,
    ) -> Result<[u32; 4], &'static str> {
        match self.resources.get(res) {
            Some(Resolved::Sampler(words)) => rdna::decide!(P, evaluation, "draw.stage.sampler_descriptor.decoded", Ok(*words)),
            _ => rdna::decide!(P, evaluation, "draw.stage.sampler_descriptor.mismatch", Err(refusal::BINDING_MISMATCH)),
        }
    }

    #[inline]
    fn admit_sampler_descriptor<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, res: usize,
    ) -> Result<[u32; 4], &'static str> {
        let result = self.sampler_descriptor_predicate(evaluation, res);
        rdna::consume_decision!(P, evaluation, "draw.stage.sampler_descriptor.consume", result)
    }

    /// The border colour mapping sampler resource `smp` needs for the image whose T# is `t` (`images::border_map`: an opaque black S#
    /// border under a T# whose DST_SEL is not the identity). `t` None is an image the device reads the T# of: its DST_SEL is not
    /// known here, so an opaque black S# cannot be given the mapping the view needs (`sampler_border_map_gpu_resolved`, never an
    /// unmapped bind with a border Vulkan leaves undefined); any other border colour needs none. A sampler resource the device
    /// reads (no `Resolved::Sampler`) is bound by the resolver, which makes no mapping: the same refusal when its image is not the
    /// identity, and the image's own refusal is the caller's.
    fn border_for(&self, smp: usize, t: Option<&[u32; 8]>) -> Result<Option<(u16, bool)>, &'static str> {
        let Some(Resolved::Sampler(s)) = self.resources.get(smp) else {
            // A sampler the device reads (the resolver binds it): its border is unknown, so a DST_SEL 2 (`SQ_SEL_N_BC_1`, 1 except a border texel) cannot be proven.
            return if t.is_some_and(super::images::has_n_bc_1) { Err(super::images::name::TEXTURE_DST_SEL_N_BC_1_BORDER) } else { Ok(None) };
        };
        // A custom border (type 3) whose colour the stage read (`border_table_of`: `BorderTable::Colour`) is mapped and classed as the opaque black one is; one
        // whose colour is not proven keeps the named refusal of its mapping (the sampler's own decode names the table).
        let proven = matches!(self.border_table_of(smp, s), crate::gpu::native_pass::rres_sampler::BorderTable::Colour(_));
        match t {
            Some(t) if s[3] >> 30 == 3 && !proven && super::images::uses_border(s) => super::images::border_check(s, t),
            // (A DST_SEL 2 under a clamp to the border stays refused whatever the table holds: `border_check`.)
            Some(t) if s[3] >> 30 == 3 && super::images::has_n_bc_1(t) && super::images::uses_border(s) => Err(super::images::name::TEXTURE_DST_SEL_N_BC_1_BORDER),
            Some(t) if s[3] >> 30 == 3 && !super::images::uses_border(s) => Ok(super::images::border_check_proven(s, t)),
            Some(t) if s[3] >> 30 == 3 => Ok(super::images::border_check_proven(s, t)),
            Some(t) => super::images::border_check(s, t),
            // (An S# that addresses with its border and is not the custom one needs the integer class of its view too: its format is as unknown.)
            None if s[3] >> 30 == 1 || (super::images::uses_border(s) && (s[3] >> 30 != 3 || proven)) => Err(refusal::SAMPLER_BORDER_MAP_GPU_RESOLVED),
            None => Ok(None),
        }
    }

    /// What the stage proves of the border colour table entry of sampler resource `smp` with S# words `s` (`SampleUses::border_table`): nothing for an
    /// S# whose border colour type is not 3 (`Unproven`, the default, so every other sampler is unchanged), `Unneeded` for one that never clamps to its border, else
    /// what the reader found (`border_tables`, `bordertable.rs`) with the one view format of the images the S# samples and the device's report
    /// (`rres_sampler::border_table_proof`). Cost: for a type 3 S# one scan of its sample uses; nothing for any other.
    fn border_table_of(&self, smp: usize, s: &[u32; 4]) -> crate::gpu::native_pass::rres_sampler::BorderTable {
        use crate::gpu::native_pass::rres_sampler::{BorderTable, border_table_proof, uses_border_axis};
        if s[3] >> 30 != 3 {
            return BorderTable::Unproven;
        }
        if !uses_border_axis(*s) {
            return BorderTable::Unneeded;
        }
        let Some((_, entry)) = self.border_tables.iter().find(|(r, _)| *r == smp) else { return BorderTable::Unproven };
        let mut format = None;
        let mut one = true;
        for t in self.sampled_with(smp) {
            let f = t.and_then(|t| super::images::vkformat::resolve(Tsharp::decode(&t).format).ok().map(|nf| nf.format));
            match (f, format) {
                (None, _) => one = false,
                (Some(f), None) => format = Some(f),
                (Some(f), Some(g)) if f != g => one = false,
                _ => {}
            }
        }
        border_table_proof(*entry, format.filter(|_| one), crate::gpu::vk::custom_border_offer())
    }

    /// Every image use of sampler resource `smp` as the T#s the stage resolved (None: a use whose T# the device reads).
    fn sampled_with(&self, smp: usize) -> Vec<Option<[u32; 8]>> {
        let mut seen: Vec<usize> = Vec::new();
        let mut out = Vec::new();
        for &(img, _, _, _) in self.sample_uses.iter().filter(|u| u.1 == smp) {
            if seen.contains(&img) {
                continue;
            }
            seen.push(img);
            match self.resources.get(img) {
                Some(Resolved::Image(t)) => out.push(Some(t.raw)),
                Some(Resolved::ImageTable(e)) => out.extend(e.iter().flatten().map(|t| Some(t.raw))),
                _ => out.push(None),
            }
        }
        out
    }

    /// The pair row of sampler resource `smp` with image resource `img`, if the translation holds the sampler per pair
    /// (`rdna::translate::sampler_pairs`).
    fn pair_of(&self, img: usize, smp: usize) -> Option<&PairRow> {
        self.pairs.iter().find(|p| p.img == img && p.smp == smp)
    }

    /// Whether sampler resource `smp` is held per pair in a program of this form (its S# bind row is not what the shader reads; the
    /// fixed layout has no pair rows).
    fn paired(&self, bindless: bool, smp: usize) -> bool {
        bindless && self.pairs.iter().any(|p| p.smp == smp)
    }

    /// What the stage proved about every instruction that samples with sampler resource `smp`, and the border colour mapping its
    /// sampler object carries when the S# is held in its own bind row (a sampler resource used with one image resource; a sampler
    /// held per pair gets its mapping per pair, `pair_uses`). RDNA2 ISA (section 8.2.7, S# BORDER_COLOR_TYPE 1 = opaque black; T# dst_sel
    /// x/y/z/w 0 = 0, 1 = 1, 4 to 7 = R, G, B, A): the border colour is returned as a texel, through the T#'s DST_SEL. Vulkan
    /// (VkPhysicalDeviceBorderColorSwizzleFeaturesEXT, VkSamplerBorderColorComponentMappingCreateInfoEXT): a sampler used with an image
    /// view whose components are not the identity returns defined border values only with `borderColorSwizzle`, the mapping "from
    /// components of the border color to components of the vector returned by shader image instructions" being the view's own. Only an
    /// opaque black border needs it (transparent black and opaque white hold one value in every component: a selector of 0 or 1 gives
    /// the constant the T# names whatever the border holds). In the fixed layout (no pair rows) one binding is one sampler object, so
    /// images that need different mappings of one S# are the named refusal `sampler_border_fixed_layout`.
    fn uses_of(&self, smp: usize, _compare: bool, bindless: bool) -> Result<SampleUses, &'static str> {
        self.sampler_use::<false>(SamplerUse::Single { smp, bindless }).value.map(SamplerUses::single)
    }

    #[inline]
    fn sampler_use<const OBSERVE: bool>(&self, kind: SamplerUse<'_>) -> ProductionCheck<Result<SamplerUses, &'static str>> {
        let result = self.admit_sampler_use(&mut rdna::seal::Evaluation::off(), kind);
        ProductionCheck::new::<OBSERVE>("draw.rs::StageIo::sampler_use", result,
            |result| result.as_ref().map(|_| ()).map_err(|&name| name))
    }

    #[inline]
    fn sampler_use_predicate<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, kind: SamplerUse<'_>,
    ) -> Result<SamplerUses, &'static str> {
        match kind {
            SamplerUse::Single { smp, bindless } => match self.single_sampler_uses(smp, bindless) {
                Ok(uses) => rdna::decide!(P, evaluation, "draw.program.sampler_view_use.single", Ok(SamplerUses::Single(uses))),
                Err(reason) => rdna::decide!(P, evaluation, "draw.program.sampler_view_use.single_refused", Err(reason)),
            },
            SamplerUse::Pair(pair) => match self.pair_sampler_uses(pair) {
                Ok(uses) => rdna::decide!(P, evaluation, "draw.program.sampler_view_use.pair", Ok(SamplerUses::Pair(uses))),
                Err(reason) => rdna::decide!(P, evaluation, "draw.program.sampler_view_use.pair_refused", Err(reason)),
            },
        }
    }

    #[inline]
    fn admit_sampler_use<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, kind: SamplerUse<'_>,
    ) -> Result<SamplerUses, &'static str> {
        let result = self.sampler_use_predicate(evaluation, kind);
        rdna::consume_decision!(P, evaluation, "draw.program.sampler_view_use.consume", result)
    }

    #[inline]
    fn sampler_use_at<const OBSERVE: bool>(
        &self, kind: SamplerUse<'_>, visit: Option<&mut DrawVisit<'_>>,
    ) -> Result<SamplerUses, &'static str> {
        if OBSERVE && let Some(visit) = visit {
            let class = match kind {
                SamplerUse::Single { .. } => "fixed_sampler",
                SamplerUse::Pair(_) => "paired_sampler",
            };
            if let Some(mut evaluation) = survey_seal::exact(visit, survey_seal::SAMPLER_USE, class,
                "resolved sampler, translated sampling uses and image views", 0)
            {
                return self.admit_sampler_use(&mut evaluation, kind);
            }
        }
        self.sampler_use::<false>(kind).value
    }

    /// How the stage's instructions use sampler resource `smp` (`SampleForms`), over the images that are not empty tables (the uses `single_sampler_uses`
    /// reads). A stage made without the scan (`sample_forms` empty) takes each use of `sample_uses` as a sample when plain and as another use otherwise.
    /// Cost: a pass over the stage's sample uses, once per stage build of an S# with a bit that needs it.
    fn forms_of(&self, smp: usize) -> super::images::minmax::SampleForms {
        let mut forms = super::images::minmax::SampleForms::default();
        if self.sample_forms.is_empty() {
            for &(_, _, plain, dim) in self.sample_uses.iter().filter(|u| u.1 == smp && !self.empty_image_table(u.0)) {
                forms.add(plain.then_some("image_sample"), dim);
            }
        } else {
            for (_, _, f) in self.sample_forms.iter().filter(|u| u.1 == Some(smp) && !self.empty_image_table(u.0)) {
                forms.sample |= f.sample;
                forms.gather |= f.gather;
                forms.other |= f.other;
                forms.offset |= f.offset;
                forms.dims |= f.dims;
            }
        }
        forms
    }

    fn single_sampler_uses(&self, smp: usize, bindless: bool) -> Result<SampleUses, &'static str> {
        let mut any = false;
        let uses = || self.sample_uses.iter().filter(|u| u.1 == smp && !self.empty_image_table(u.0));
        let ok = uses().all(|&(img, _, plain, dim)| {
            any = true;
            plain && dim == 1 && matches!(self.resources.get(img), Some(Resolved::Image(t)) if (t.raw[3] >> 28) == 9)
        });
        // The z filter of the S# has an axis only on a volume (RDNA2 ISA Table 46, "z filter ... Volume Filter"): every use must be an
        // instruction whose MIMG dim is not 3D (2) on a resolved T# whose type is not 10 (3D), one T# or every entry of an image table.
        // The tables' entries are what the stage resolved (`sampled_with`); an unplaced instruction (`u32::MAX`) or an unresolved
        // image is no proof. Cost: one pass over the stage's sample uses per sampler, once per stage build of the draw.
        let non_volume = uses().next().is_some()
            && uses().all(|&(img, _, _, dim)| {
                dim != u32::MAX && dim != 2 && match self.resources.get(img) {
                    Some(Resolved::Image(t)) => (t.raw[3] >> 28) != 10,
                    Some(Resolved::ImageTable(e)) => e.iter().flatten().next().is_some() && e.iter().flatten().all(|t| (t.raw[3] >> 28) != 10),
                    _ => false,
                }
            });
        let mut border_dst_sel = None;
        let mut lod_floor = 0;
        if !self.paired(bindless, smp) {
            let mut seen = Vec::new();
            let mut floors: Vec<u16> = Vec::new();
            for t in self.sampled_with(smp) {
                let b = self.border_for(smp, t.as_ref())?;
                if !seen.contains(&b) {
                    seen.push(b);
                }
                // The sampler's clamp for the T# MIN_LOD past the view (`images::sampler_lod_floor`; a T# the device reads has none the CPU can know: 0).
                let f = t.as_ref().map_or(0, super::images::sampler_lod_floor);
                if !floors.contains(&f) {
                    floors.push(f);
                }
            }
            // One sampler object holds one clamp: images that need different ones of this S# are `sampler_min_lod_fixed_layout`.
            match floors.as_slice() {
                [] => {}
                [f] => lod_floor = *f,
                _ => return Err(refusal::SAMPLER_MIN_LOD_FIXED_LAYOUT),
            }
            match seen.as_slice() {
                [] => {}
                [b] => border_dst_sel = *b,
                _ => return Err(refusal::SAMPLER_BORDER_FIXED_LAYOUT),
            }
        }
        // The perf_mod the S#'s secondary LOD bias is scaled by (RDNA2 ISA Table 46, "lod bias sec ... scaled by T#.perf_modulation"): asked of
        // the resolved T#s only when the S# has a secondary bias, so a sampler without one keeps one memo entry. One pass over the S#'s
        // images, once per stage build of the draw; None (unknown or mixed) makes the decode refuse `lod_bias_sec` by name.
        let perf_mod = match self.resources.get(smp) {
            Some(Resolved::Sampler(s)) if crate::gpu::native_pass::rres_sampler::lod_bias_sec_raw(*s) != 0 => {
                let ts = self.sampled_with(smp);
                crate::gpu::native_pass::rres_sampler::common_perf_mod(ts.iter().map(|t| t.as_ref()))
            }
            _ => None,
        };
        // `force_degamma` (RDNA2 ISA Table 46: "force format to srgb if data_format allows"): the sampler is read as the sRGB view of every image
        // it samples, which holds only when each of those image resources is read through force-degamma samplers alone (`ImageUses::srgb_view`);
        // an image that is also read another way is `texture_force_degamma_mixed_uses`. (Whether the T# formats have an sRGB twin is the image
        // store's: `texture_force_degamma_no_srgb_pair`.) Cost: a bit test of the S#; for a force-degamma S#, one pass over its sample uses.
        let degamma_view = match self.resources.get(smp) {
            Some(Resolved::Sampler(s)) if crate::gpu::native_pass::rres_sampler::force_degamma(*s) && !crate::gpu::native_pass::rres_sampler::skip_degamma(*s) => {
                let mut imgs = uses().map(|u| u.0).peekable();
                if imgs.peek().is_none() || !imgs.all(|i| self.image_uses_of(i).srgb_view()) {
                    return Err(super::images::name::TEXTURE_DEGAMMA_MIXED);
                }
                true
            }
            _ => false,
        };
        // A min or max FILTER_MODE (RDNA2 ISA Table 46: "1 = min, 2 = max") needs the device's `samplerFilterMinmax` and, of every image the S# samples, a
        // format with `SAMPLED_IMAGE_FILTER_MINMAX` (`images::minmax::minmax_proof`); SKIP_DEGAMMA ("disabled degamma (sRGBLinear) conversion") needs every
        // image to be a non-sRGB view (`no_srgb_proof`). Cost: a bit test of the S#; for an S# with either bit, one pass over its images, once per stage build.
        let (minmax, no_srgb_views, unnorm) = match self.resources.get(smp) {
            Some(Resolved::Sampler(s)) if crate::gpu::native_pass::rres_sampler::filter_mode(*s) != 0 || crate::gpu::native_pass::rres_sampler::skip_degamma(*s)
                || crate::gpu::native_pass::rres_sampler::force_unnormalized(*s) => {
                let ts = self.sampled_with(smp);
                let forms = self.forms_of(smp);
                let minmax = match crate::gpu::vk::try_ctx().map(crate::gpu::native_pass::rres_sampler::native_caps) {
                    Some(caps) => super::images::minmax::minmax_proof(*s, caps, super::images::minmax::MinmaxDevice::of_process(), forms, ts.iter().map(|t| t.as_ref())),
                    None => Default::default(),
                };
                (minmax, super::images::minmax::no_srgb_proof(*s, ts.iter().map(|t| t.as_ref())), super::images::minmax::unnorm_proof(*s, forms, ts.iter().map(|t| t.as_ref())))
            }
            _ => Default::default(),
        };
        // `skip_degamma` ("disabled degamma (sRGBLinear) conversion"): the sampler is read as the UNORM view of every image it samples, which holds only when each of
        // those image resources is read through skip-degamma samplers alone (`ImageUses::unorm_view`); else the bit keeps its refusal unless the images are not sRGB
        // (`no_srgb_views`). Cost: a bit test of the S#; for a skip-degamma S#, one pass over its sample uses.
        let (unorm_view, border_table) = match self.resources.get(smp) {
            Some(Resolved::Sampler(s)) => {
                let unorm = crate::gpu::native_pass::rres_sampler::skip_degamma(*s) && {
                    let mut imgs = uses().map(|u| u.0).peekable();
                    imgs.peek().is_some() && imgs.all(|i| self.image_uses_of(i).unorm_view())
                };
                (unorm, self.border_table_of(smp, s))
            }
            _ => Default::default(),
        };
        Ok(crate::gpu::native_pass::rres_sampler::SampleUses { plain_2d_only: any && ok, border_dst_sel, non_volume, perf_mod, degamma_view, minmax, no_srgb_views, unnorm, border_table, unorm_view, lod_floor })
    }

    /// The sampler uses of one pair row, each as the (S# words, uses) key of `group.samplers` and the sampler object it names (`PairKey`: the
    /// border mapping it carries and the perf_mod its secondary LOD bias is scaled by): for an image resource one use; for an image table the
    /// distinct (mapping, perf_mod) its entries need (an entry without a T# needs none, and takes the perf_mod of the table's first entry
    /// with one: its image is the null slot, which no bias scales anything of). Every sampler object the pair needs, for the plain and the
    /// comparing form the pair has.
    ///
    /// The perf_mod is the pair's own image's (`rres_sampler::perf_mod_of_use`: RDNA2 ISA T# table "perf mod ... scales sampler's perf Z, perf
    /// mip, aniso-bias, lod-bias-sec"): a sampler held per pair has one object for each image, so one S# used with images of different
    /// perf_mod is one sampler object for each, with its own folded bias (`SampleUses::perf_mod`). Cost: a field read per pair or table entry
    /// of an S# with a secondary bias, nothing for any other S#.
    fn pair_uses(&self, p: &PairRow) -> Result<Vec<(PairKey, SampleUses)>, &'static str> {
        self.sampler_use::<false>(SamplerUse::Pair(p)).value.map(SamplerUses::pair)
    }

    fn pair_sampler_uses(&self, p: &PairRow) -> Result<Vec<(PairKey, SampleUses)>, &'static str> {
        let base = self.single_sampler_uses(p.smp, true)?;
        let words = match self.resources.get(p.smp) {
            Some(Resolved::Sampler(s)) => Some(*s),
            _ => None,
        };
        let perf = |t: Option<&[u32; 8]>| words.and_then(|s| crate::gpu::native_pass::rres_sampler::perf_mod_of_use(s, t));
        // The sampler's clamp of the pair's own image (`images::sampler_lod_floor`): a sampler held per pair has one object for each (covdesc2t6 R1).
        let floor = |t: Option<&[u32; 8]>| t.map_or(0, super::images::sampler_lod_floor);
        let mut keys: Vec<PairKey> = Vec::new();
        let mut push = |k: PairKey| {
            if !keys.contains(&k) {
                keys.push(k);
            }
        };
        match self.resources.get(p.img) {
            Some(Resolved::Image(t)) => push((self.border_for(p.smp, Some(&t.raw))?, perf(Some(&t.raw)), floor(Some(&t.raw)))),
            Some(Resolved::ImageTable(e)) => {
                let mapping = if self.gpu_res.iter().any(|g| g.table && g.res == p.img) { self.border_for(p.smp, None)? } else { None };
                push((mapping, self.null_perf(p.smp, e), 0));
                for t in e.iter().flatten() {
                    push((self.border_for(p.smp, Some(&t.raw))?, perf(Some(&t.raw)), floor(Some(&t.raw))));
                }
            }
            _ => push((self.border_for(p.smp, None)?, perf(None), 0)),
        }
        Ok(keys.into_iter().map(|k| (k, crate::gpu::native_pass::rres_sampler::SampleUses { border_dst_sel: k.0, perf_mod: k.1, lod_floor: k.2, ..base })).collect())
    }

    /// The perf_mod of the sampler an image table's null slot takes (an entry with no T#): that of the table's first entry with a T#, or None
    /// when it has none (an S# with a secondary bias then refuses by name, as with any use that is not known).
    fn null_perf(&self, smp: usize, entries: &[Option<Tsharp>]) -> Option<u8> {
        let Some(Resolved::Sampler(s)) = self.resources.get(smp) else { return None };
        let first = entries.iter().flatten().next()?;
        crate::gpu::native_pass::rres_sampler::perf_mod_of_use(*s, Some(&first.raw))
    }

    /// What the stage's instructions do with image resource `res`.
    fn image_uses_of(&self, res: usize) -> ImageUses {
        self.image_uses.get(res).copied().unwrap_or_default()
    }

    /// The group shares a sampled view by T# and form, including across stages and table entries.
    fn plain_image_binding(&self, words: [u32; 8], form: ViewForm) -> bool {
        self.sample_forms.iter().any(|&(res, sampler, uses)| {
            (sampler.is_none() || uses.sample || uses.gather)
                && self.image_uses_of(res).key_form() == form
                && match self.resources.get(res) {
                    Some(Resolved::Image(t)) => t.raw == words,
                    Some(Resolved::ImageTable(entries)) => entries.iter().flatten().any(|t| t.raw == words),
                    _ => false,
                }
        })
    }

    fn is_written(&self, res: usize) -> bool {
        self.written.get(res).copied().unwrap_or(false)
    }

    /// The stage's code writes no memory: no store, atomic or storage-image write to a resource (`written`), none through a
    /// descriptor a shader of the frame wrote (`gpu_res`), none no descriptor bounds (`unbounded_store`). Such a stage can run
    /// twice, or in another primitive order, and leave the same (`drawstate::faces_commute`).
    fn is_inert(&self) -> bool {
        self.unbounded_store.is_none() && !self.written.iter().any(|w| *w) && !self.gpu_res.iter().any(|g| g.written)
    }

    /// An invocation may also update a game-visible sampling counter.
    fn has_lod_effects(&self) -> bool {
        self.lod_feed.is_some() && !self.sample_uses.is_empty()
    }

    /// Whether the stage's code reads the resource (true when the stage does not say).
    fn is_read(&self, res: usize) -> bool {
        self.read.get(res).copied().unwrap_or(true)
    }

    /// Whether running the stage a second time over the same inputs leaves memory as running it once (covdbz5, R6: a draw cut into pieces runs its
    /// vertex stage once per piece). A plain store writes a value that is a function of the stage's inputs (registers, constants, the vertex and instance
    /// index), never of the memory it writes, when nothing the stage reads can be the memory it writes; the second run then stores the same values to the
    /// same addresses. So: no store beyond a descriptor's bounds, no descriptor written by a shader of the frame, every written resource a buffer or pointer of
    /// a known extent that the stage does not read (`read` known: buffer loads and atomics count as reads), and no resource the stage reads, and no guest
    /// memory it fetched while it was prepared (`reads`: constants and descriptors), overlaps a written extent (an unknown extent of a read is a stop).
    /// A load after a store or an atomic is not idempotent, and the stop stays named for it. (A clock read, `s_memtime`, is not translated, so no such
    /// stage reaches a draw.) Cost: a pass over the stage's resources per draw that is cut into pieces and whose vertex stage stores, nothing otherwise.
    fn rerun_is_same(&self) -> bool {
        if self.unbounded_store.is_some() || self.gpu_res.iter().any(|g| g.written) {
            return false;
        }
        let written: Vec<usize> = (0..self.written.len()).filter(|&i| self.written[i]).collect();
        if written.is_empty() {
            return true;
        }
        if self.read.len() != self.resources.len() || self.written.len() != self.resources.len() {
            return false;
        }
        let extent = |r: &Resolved| match r {
            Resolved::Buffer(v) => v.byte_size().map(|n| (v.base, n)),
            Resolved::Global(base, Some(n)) => Some((*base, *n)),
            _ => None,
        };
        let mut stored: Vec<(u64, u64)> = Vec::with_capacity(written.len());
        for &i in &written {
            match (self.read[i], extent(&self.resources[i])) {
                (false, Some(e)) => stored.push(e),
                _ => return false,
            }
        }
        let overlaps = |(base, n): (u64, u64)| stored.iter().any(|&(b, m)| base < b.saturating_add(m) && b < base.saturating_add(n));
        for (j, r) in self.resources.iter().enumerate() {
            if self.read[j] && !self.written[j] && extent(r).is_none_or(overlaps) {
                return false;
            }
        }
        !self.reads.iter().any(|&r| overlaps(r))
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
    inert_regs(regs) && stages.iter().all(|s| !s.address_mode && s.is_inert()
        && s.writes_memory != Some(true) && !s.has_lod_effects())
}

/// CB_COLOR_CONTROL.MODE is one of the in-place colour passes whose result a changed register clear would show (2, 4, 6).
pub(in crate::gpu) fn eliminate_mode(regs: &Regs) -> bool {
    matches!((targets::ctx(regs, 0x28808) >> 4) & 7, 2 | 4 | 6)
}

/// A fast-clear eliminate, colour decompress or DCC decompress pass (CB_COLOR_CONTROL.MODE 2, 4 or 6, inert by `inert_regs`) over a target whose register clear was
/// applied with other CB_COLORn_CLEAR_WORD0/1 than the registers hold: the card would expand it with the new words, the native image holds the
/// colour of the fill. Refused by name (`targets::refusal::FAST_CLEAR_ELIMINATE_WORD_CHANGED`). Mode bits and a map lookup, only for such a pass.
fn eliminate_words_changed(cx: &Ctx<'_>, regs: &Regs) -> bool {
    eliminate_mode(regs) && cx.images.register_clear_words_changed(regs)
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
        // FMASK_DECOMPRESS (5): the card rewrites a multisampled surface's samples to its fragment-mask-free layout. A native multisampled image
        // has no fragment mask (Vulkan, Image Layouts and "Resource Memory Association": the arrangement of an optimal-tiling image is
        // implementation-dependent; RADV `radv_expand_fmask_image_inplace` runs on layout transitions only, never for a draw), and every read of
        // it is one `OpImageFetch` of a sample: the draw has nothing to do. A guest read of the FMASK or CMASK words is `target_cmask_fmask_unmodeled`.
        5 => {}
        // CB_ELIMINATE_FAST_CLEAR (2) and CB_DCC_DECOMPRESS (6): AMD's driver sets these modes with every channel of the target enabled to rewrite
        // how the surface is STORED, not what it holds: PAL `gfx9GraphicsPipeline.cpp` ("DCC decompress ops imply fmask decompress and
        // fast-clear eliminate"). A native image holds its plain colours (Vulkan, Resource Memory Association: the arrangement of an optimal
        // tiling image is implementation-dependent; RADV expands on layout transitions itself, never for a draw), and every DCC clear code is
        // applied as a Vulkan clear when it is filled (`metaclear`: 0x00, 0x40, 0x80, 0xC0 and the register clear 0x20 by CB_COLORn_CLEAR_WORD), so
        // the draw has nothing to do. The one case where the card's result is not the native colours is a register clear expanded with other
        // words than the fill used: `images::register_clear_words_changed`, asked where this is decided to be inert (`eliminate_words_changed`).
        // CB_DECOMPRESS (4) is the same family (Mesa `gfx103.json` and PAL enum CBMode 2 to 6 name in-place metadata passes). Best evidence (owner
        // G391), named: Mesa's r600 driver (evergreen) builds its colour decompress blit from V_028808_CB_DECOMPRESS for CMASK and FMASK surfaces, a
        // pass that expands the storage of the surface in place (web text, not a local copy). The engine keeps no CMASK, FMASK or DCC (a fast clear,
        // compression or a nonzero CMASK or FMASK base is `target_cmask_fmask_unmodeled`), so the pass rewrites nothing a native image holds; the
        // one case where it would, a register clear expanded with other words, is `fast_clear_eliminate_word_changed` (`eliminate_words_changed`).
        // CB_RESERVED (7) is reserved in the register database and PAL: it defines no meaning and stays refused (`cb_mode_unsupported`).
        2 | 4 | 6 => {}
        _ => return false,
    }
    let f = targets::ds_regs(regs, ctx(0x28040) & 3 != 0, ctx(0x28044) & 1 != 0).facts();
    !(f.z_write || f.s_write || f.clear_z || f.clear_s)
}

/// Whether a table entry's T# reads what a skipped command may have written (a replay only: the draw's own check for an
/// `Image` item, `check_unrun_reads`, but a table entry that fails it is the null slot, not a refusal of the draw). A
/// dispatch's table entries ask the same.
#[inline]
fn table_entry_admission<const OBSERVE: bool>(
    unrun: &super::issue::seam::UnrunBook<'_>, images: &dyn super::issue::seam::ImageStore,
    entry: Option<&Tsharp>, reach: super::issue::seam::LevelReach, shadow: Option<&mut DrawVisit<'_>>,
) -> ProductionCheck<Result<(), &'static str>> {
    let unproven = entry.and_then(|entry| table_entry_unproven_with::<OBSERVE>(unrun, images, &entry.raw, reach, shadow));
    let result = admit_table_entry(&mut rdna::seal::Evaluation::<rdna::seal::Off>::off(), entry.is_some(), unproven);
    ProductionCheck::new::<OBSERVE>("draw.rs::table_entry_admission", result, |result| *result)
}

/// The slot the shader selects: no T# in it is the null slot (`unusable_in_prepare`), a T# whose contents a skipped command may
/// have written is refused by that command's name, any other is admitted.
#[inline]
fn table_entry_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, present: bool, unproven: Option<&'static str>,
) -> Result<(), &'static str> {
    if !present {
        rdna::decide!(P, evaluation, "draw.stage.device_selection.unusable", Err("unusable_in_prepare"))
    } else if let Some(name) = unproven {
        rdna::decide!(P, evaluation, "draw.stage.device_selection.unproven", Err(name))
    } else {
        rdna::decide!(P, evaluation, "draw.stage.device_selection.admitted", Ok(()))
    }
}

#[inline]
fn admit_table_entry<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, present: bool, unproven: Option<&'static str>,
) -> Result<(), &'static str> {
    let result = table_entry_predicate(evaluation, present, unproven);
    rdna::consume_decision!(P, evaluation, "draw.stage.device_selection.consume", result)
}

pub(super) fn table_entry_unproven(unrun: &super::issue::seam::UnrunBook<'_>, images: &dyn super::issue::seam::ImageStore, t: &[u32; 8], reach: super::issue::seam::LevelReach) -> Option<&'static str> {
    table_entry_unproven_with::<false>(unrun, images, t, reach, None)
}

#[inline]
fn table_entry_unproven_with<const OBSERVE: bool>(
    unrun: &UnrunBook<'_>, images: &dyn ImageStore, t: &[u32; 8], reach: super::issue::seam::LevelReach,
    mut shadow: Option<&mut DrawVisit<'_>>,
) -> Option<&'static str> {
    if !unrun.is_replay() {
        return None;
    }
    let bytes = super::images::texture_bytes(t);
    let blocked = match bytes {
        Ok(range) => writer_range_with::<OBSERVE, true>(unrun, WriterRead::TableEntryMemory, range, shadow.as_deref_mut(), |visit, class| {
            let missing = table_entry_contents::<false>(images, t, reach, None);
            visit.guarded(class, |visit| visit.report_table_view_after_missing_writer(missing));
        }),
        Err(why) => {
            if OBSERVE && let Some(visit) = &mut shadow {
                let (rule, part) = WriterRead::TableEntryMemory.rule();
                visit.check(rule, part, allwhy::what_if::Outcome::Unresolved(why), None);
            }
            false
        }
    };
    if blocked {
        return Some(hole::READ_BEFORE_WRITE);
    }
    table_entry_contents::<OBSERVE>(images, t, reach, shadow)
}

// The ordered image ledger supplies the view's contents independently of the buffer writer
// book. The native lookup is shared by a real admission and a feasible shadow continuation.
#[inline]
fn table_entry_contents<const OBSERVE: bool>(
    images: &dyn ImageStore, t: &[u32; 8], reach: LevelReach, shadow: Option<&mut DrawVisit<'_>>,
) -> Option<&'static str> {
    let d = Tsharp::decode(t);
    let view = super::images::view_range(&d);
    let (lo, hi) = reach.levels(view.0, view.1, d.min_lod);
    let layers = super::images::texture_layers(t);
    if OBSERVE && let Some(visit) = shadow {
        let status = images.unproven_draw_view(d.base, lo, hi, layers, 2, visit);
        visit.check(TEXTURE_WRITER_VIEW, 2, allwhy::what_if::Outcome::Exact(status.is_none()), Some(d.base));
        status.map(|(name, _, _)| name)
    } else {
        images.unproven_contents(d.base, lo, hi, layers).map(|(name, _)| name)
    }
}

/// The layout a sampled view of a draw is bound in, and the key purpose of its slot: the layout the draw's declared use leaves
/// the image in (`Recorder::image_use`, `barrier::layout_of`), because a descriptor's layout must match the image's layout at the
/// access (Vulkan, "Descriptor Set Binding" / `VkDescriptorImageInfo::imageLayout`: the layout must match the actual layout of
/// each image subresource accessed through the descriptor). A plane of a depth or stencil image is read in
/// DEPTH_STENCIL_READ_ONLY_OPTIMAL; any other image is a read, in SHADER_READ_ONLY_OPTIMAL (the purpose a dispatch's read-only view
/// has too, so the GPU resolver's key lookup finds one slot for one view). An image the draw also writes through an attachment or a storage
/// view, on other cells than the draw samples (`Group::shared`, `sampled_meets_written`), is in GENERAL for the instance: its sampled view is in
/// GENERAL (`Purpose::Sampled`, the key a dispatch's sampled view of an image it also writes has), as Vulkan lets every kind of access name it
/// (Image Layouts: GENERAL "supports all types of device access"); a read of the same cells is refused before (`texture_is_target`,
/// `storage_image_aliased`).
///
/// `held` is the layout the instance holds a shared image in (`Group::held_layout`): GENERAL, or on a device without `unifiedImageLayouts` an image whose
/// attachment has the feedback loop enabled, ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT ("read-only access in a shader as a sampled image", Vulkan, Image
/// Layouts), whose key purpose is `Purpose::SampledLoop`.
fn sampled_layout(depth: bool, held: Option<vk::ImageLayout>) -> (vk::ImageLayout, super::bindless::Purpose) {
    use super::bindless::Purpose;
    if held == Some(vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT) {
        (vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT, Purpose::SampledLoop)
    } else if held.is_some() {
        (vk::ImageLayout::GENERAL, Purpose::Sampled)
    } else if depth {
        (vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL, Purpose::DepthRead)
    } else {
        (vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, Purpose::SampledReadOnly)
    }
}

/// What a bindless resource is bound as.
enum Bound {
    Sampled(vk::ImageView, vk::ImageLayout, Option<super::bindless::Key>),
    Storage(vk::ImageView, super::bindless::Key),
    Sampler(vk::Sampler, super::bindless::Key),
    /// The null descriptor, element 0 of the array: a NULL stand-in of an unbound resource (`images::null_stand_in`).
    Null,
}

/// The table index of resource `res` of `stage`: the slot of its view or sampler, which must be in the array the stored
/// translation declared for the resource (an exact compare: any difference is a named refusal, never another array's slot).
/// The array of the stored translation a resource's table index is in: one entry for a plain resource; for a class-agnostic one
/// (`NumClass::Any`) one array per class, and the one of the bound T#'s class (`compute::image_num_class`: 0 float, 1 sint, 2 uint) is
/// taken. No array of that class is the first entry (a view of another class is then `bindless_binding_differs`).
fn bindless_binding_of(slots: &[(GfxStage, u32, u32)], stage: GfxStage, res: usize, class: Option<u32>) -> Option<u32> {
    let mut named = slots.iter().filter(|(s, r, _)| *s == stage && *r as usize == res).map(|b| b.2);
    let first = named.clone().next();
    class.and_then(|c| named.find(|&b| super::bindless::array_dim_class(b).is_some_and(|(_, k)| k == c))).or(first)
}

/// The stored image table declares one array, or three arrays of the same view type in numeric-class order.
fn draw_table_binding(program: &GraphicsProgram, stage: GfxStage, res: usize) -> Result<(u32, Option<[u32; 3]>), &'static str> {
    use super::bindless::array_dim_class;
    let mut rows = program.bindless_slots.iter().filter(|(s, r, _)| *s == stage && *r as usize == res).map(|b| b.2);
    let first = rows.next().ok_or(refusal::STORE_BINDINGS_DIFFER)?;
    let Some(second) = rows.next() else { return Ok((first, None)) };
    let third = rows.next().ok_or(refusal::STORE_BINDINGS_DIFFER)?;
    let (dim, _) = array_dim_class(first).ok_or(refusal::STORE_BINDINGS_DIFFER)?;
    let mut classes = [0; 3];
    for binding in [first, second, third] {
        let (d, c) = array_dim_class(binding).ok_or(refusal::STORE_BINDINGS_DIFFER)?;
        if d != dim || classes[c as usize] != 0 {
            return Err(refusal::STORE_BINDINGS_DIFFER);
        }
        classes[c as usize] = binding;
    }
    if rows.next().is_some() {
        return Err(refusal::STORE_BINDINGS_DIFFER);
    }
    Ok((classes[0], Some(classes)))
}

fn bindless_index(program: &GraphicsProgram, stage: GfxStage, res: usize, what: Bound, class: Option<u32>) -> Result<u32, &'static str> {
    let binding = bindless_binding_of(&program.bindless_slots, stage, res, class).ok_or(refusal::STORE_BINDINGS_DIFFER)?;
    // A NULL stand-in of an unbound resource is element 0 of the array, the table's null descriptor: no slot is asked of the table (covdesc2t4, covdesc2t5).
    if let Bound::Null = what {
        return Ok(0);
    }
    let mut table = super::bindless::table().map_err(|_| super::bindless::UNAVAILABLE)?;
    let slot = match what {
        Bound::Sampled(view, layout, key) => table.sampled(view, layout, binding, key)?,
        Bound::Storage(view, key) => table.storage(view, binding, Some(key))?,
        Bound::Sampler(sampler, key) => table.sampler(sampler, Some(key))?,
        Bound::Null => unreachable!("answered above"),
    };
    if slot.binding != binding {
        return Err(super::bindless::BINDING_DIFFERS);
    }
    Ok(slot.index)
}

fn comparison_table_slots(
    binding: u32, classed: Option<[u32; 3]>, entries: &[super::bindless::TableEntry], copies: &[vk::ImageView],
) -> Result<(Vec<u32>, Vec<(u32, String, u64)>), &'static str> {
    use super::bindless;
    let mut table = bindless::table().map_err(|_| bindless::UNAVAILABLE)?;
    let mut slot_of = |view, layout, binding, key| {
        table.sampled(view, layout, binding, (!copies.contains(&view)).then_some(key))
    };
    Ok(match classed {
        Some(by_class) => bindless::table_block_classed(&by_class, entries, &mut slot_of),
        None => bindless::table_block_with(binding, entries, &mut slot_of),
    })
}

/// The table index of a formatted buffer resource read or written through a texel buffer view (`Form::Texel`): the view of the V#'s
/// range in the V#'s format (`fmtbuf::map`), in the array of the stored translation's own binding for the resource. Checked by name
/// before any view is made: the format and swizzle map to a Vulkan format the device can use as a (storage) texel buffer, the
/// V#'s layout is linear, the class of the V#'s format is the class the code uses the value as, and the stride, offsets, alignment
/// and range are what a view can show (`fmtbuf::texel_binding`). Cost: a hash lookup per draw and resource once the view exists.
#[allow(clippy::too_many_arguments)]
fn texel_index(
    program: &GraphicsProgram, stage: GfxStage, io: &StageIo, res: usize, len: u64, stride: u32, placed: BufRef, limits: &super::fmtbuf::Limits,
    supports: &dyn Fn(vk::Format, vk::FormatFeatureFlags) -> bool, watch: impl RangeWatch,
) -> Result<(TexelWord, super::fmtbuf::TexelInfo), &'static str> {
    let Some(Resolved::Buffer(v)) = io.resources.get(res) else { return Err(refusal::BINDING_MISMATCH) };
    // Storage when the code stores through the resource (the translator's rule, `FormatPlan::texel_of`), not by the first row the
    // store names for it (that can be its address row).
    let (class, storage) = io.fmt.texel_of(res).ok_or(refusal::BINDING_MISMATCH)?;
    let mine: Vec<_> = io.fmt.texels.iter().filter(|t| t.res == res).collect();
    let (bind, view_class, info) = super::fmtbuf::texel_view_with_watch(limits, supports, v, &mine, class, storage, stride, len, placed.offset, watch)?;
    let class_word = (class == tr::NumClass::Any).then(|| view_class.code());
    match bind {
        super::fmtbuf::TexelBind::View { format, range } => {
            // The array of the view's class (a class the code says is the stored translation's only one).
            let binding = bindless_binding_of(&program.bindless_slots, stage, res, Some(view_class.code())).ok_or(refusal::STORE_BINDINGS_DIFFER)?;
            // (Its kind is the one the view is made for.)
            if super::bindless::array_kind(binding) != Some(if storage { super::bindless::ArrayKind::Storage } else { super::bindless::ArrayKind::Sampled }) {
                return Err(refusal::STORE_BINDINGS_DIFFER);
            }
            let mut table = super::bindless::table().map_err(|_| super::bindless::UNAVAILABLE)?;
            // (The view starts `info.back` bytes before the V#'s range when its offset is not one a view may have: `fmtbuf::view_lead`.)
            // (A range of no whole element has no view: slot 0 of the array, the null descriptor, `fmtbuf::texel_view`.)
            let index = if range == 0 { 0 } else {
                super::issue::allwhy::what_if::wifrange::evaluate_range!(watch,
                    "bindless.rs::observe_texel_registration", "binding.register.allocation",
                    "the actual texel buffer, descriptor range, format and table binding",
                    super::bindless::Table::texel_evaluated, &mut table, placed.buffer, placed.offset - info.back,
                    range, format, binding)?.index
            };
            // (A class the code does not say: the translation picks its variable by this word of the bind block.)
            Ok((TexelWord::View { index, class_word }, info))
        }
        // No texel buffer of the format for the use: the shader reads the range by its address (`Item::Address`), by the layout word.
        super::fmtbuf::TexelBind::Raw { layout, view_refusal } => Ok((TexelWord::Raw { layout, class_word, view_refusal }, info)),
    }
}

/// What a texel buffer resource's bind block gets (`texel_index`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TexelWord {
    /// The index of the view in the table and the class word of a class the code did not say.
    View { index: u32, class_word: Option<u32> },
    /// A raw texel buffer: the layout field (`fmtplan::raw_word`) and the class word.
    Raw { layout: u32, class_word: Option<u32>, view_refusal: &'static str },
}

/// The push set binding of a buffer resource in a bindless program's stored translation.
fn stored_buffer_slot(program: &GraphicsProgram, stage: GfxStage, res: usize) -> Result<u32, &'static str> {
    program.buffer_slots.iter().find(|(s, r, _)| *s == stage && *r as usize == res).map(|b| b.2).ok_or(refusal::STORE_BINDINGS_DIFFER)
}

/// The store names every resource the translation binds (`store_bindings_differ` otherwise).
fn check_program(program: &GraphicsProgram, stage: GfxStage, items: &[Item]) -> Result<(), &'static str> {
    program_binding_check::<false>(program, ProgramBinding::Resources(stage, items)).value
}

#[derive(Clone, Copy)]
enum ProgramBinding<'a> {
    Pixel(&'a StagePair),
    Resources(GfxStage, &'a [Item]),
}

#[inline]
fn program_binding_check<const OBSERVE: bool>(
    program: &GraphicsProgram, binding: ProgramBinding<'_>,
) -> ProductionCheck<Result<(), &'static str>> {
    let result = admit_program_bindings(&mut rdna::seal::Evaluation::off(), program, binding);
    ProductionCheck::new::<OBSERVE>("draw.rs::program_binding_check", result, |result| *result)
}

#[inline]
fn program_binding_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, program: &GraphicsProgram, binding: ProgramBinding<'_>,
) -> Result<(), &'static str> {
    match binding {
        ProgramBinding::Pixel(pair) => {
            if program.pixel.is_some() == (pair.copy || pair.pixel.is_some() || pair.pixel_off.is_some() || program.generated != super::issue::seam::Generated::No) {
                rdna::decide!(P, evaluation, "draw.program.stage_bindings.pixel_matches", Ok(()))
            } else {
                rdna::decide!(P, evaluation, "draw.program.stage_bindings.pixel_differs", Err(refusal::STORE_BINDINGS_DIFFER))
            }
        }
        ProgramBinding::Resources(stage, items) => match check_program_resources(program, stage, items) {
            Ok(()) => rdna::decide!(P, evaluation, "draw.program.stage_bindings.items_match", Ok(())),
            Err(reason) => rdna::decide!(P, evaluation, "draw.program.stage_bindings.items_differ", Err(reason)),
        },
    }
}

#[inline]
fn admit_program_bindings<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, program: &GraphicsProgram, binding: ProgramBinding<'_>,
) -> Result<(), &'static str> {
    let result = program_binding_predicate(evaluation, program, binding);
    rdna::consume_decision!(P, evaluation, "draw.program.stage_bindings.consume", result)
}

#[inline]
fn program_bindings<const OBSERVE: bool>(
    program: &GraphicsProgram, binding: ProgramBinding<'_>, visit: Option<&mut DrawVisit<'_>>,
) -> Result<(), &'static str> {
    if OBSERVE && let Some(visit) = visit {
        let class = match binding {
            ProgramBinding::Pixel(_) => "pixel_presence",
            ProgramBinding::Resources(GfxStage::Vertex, _) => "vertex_items",
            ProgramBinding::Resources(GfxStage::Pixel, _) => "pixel_items",
        };
        if let Some(mut evaluation) = survey_seal::exact(visit, survey_seal::PROGRAM_BINDINGS, class,
            "selected native store program and translated stage items", 0)
        {
            return admit_program_bindings(&mut evaluation, program, binding);
        }
    }
    program_binding_check::<false>(program, binding).value
}

fn check_program_resources(program: &GraphicsProgram, stage: GfxStage, items: &[Item]) -> Result<(), &'static str> {
    let named = |res: usize, kind: BindKind| program.bindings.iter().any(|(s, b)| *s == stage && b.res as usize == res && b.kind == kind);
    for item in items {
        let ok = match *item {
            Item::Sgpr { .. } => true,
            Item::Buffer { res, .. } => named(res, BindKind::Buffer),
            Item::Address { res } => program.addressed.contains(&(stage, res as u32)),
            // An attribute is the code's own (its form is a function of the code); a texel buffer's stored row is looked up where its
            // index is made (`texel_index`: `store_bindings_differ` when the store has none).
            Item::Formatted { .. } => true,
            Item::Image { res, .. } => named(res, BindKind::Image),
            Item::Sampler { res, .. } => named(res, BindKind::Sampler),
            // A bindless program's comparing sampler is an element of the table's sampler array, as a plain sampler is: the
            // stored row names the array (the stage's own binding number is the push-set form's).
            Item::CompareSampler { res, .. } if program.bindless => program.bindless_slots.iter().any(|(s, r, _)| *s == stage && *r as usize == res),
            Item::CompareSampler { binding, res } => program.compare_samplers.contains(&(stage, res as u32, binding)),
            #[cfg(feature = "loop-watchdog")]
            Item::Watchdog { binding } => program.watchdogs.contains(&(stage, binding)),
            // A bindless program's storage image is an element of the table: the stored row names its array, the
            // translation the old core made names a push set binding that does not exist there.
            Item::StorageImage { res, .. } if program.bindless => program.bindless_slots.iter().any(|(s, r, _)| *s == stage && *r as usize == res),
            Item::StorageImage { binding, res } => program.storage_images.contains(&(stage, res as u32, binding)),
            // Only a bindless program has a form for a table; any other keeps the refusal it always had.
            Item::ImageTable { res, .. } if program.bindless => program.bindless_slots.iter().any(|(s, r, _)| *s == stage && *r as usize == res),
            Item::ImageTable { .. } => return Err(refusal::binding_kind(BindingKind::ImageArray(0))),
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

/// `uses` with the form each plain image resource's spec reads it in (`ImageUses::form`, the dimension the stage declares the image as, which
/// `stagedecode::dim_agrees` made of the code's DIM and the T#'s type; and its two cases `array_form` and `plain_form`, which the view maker
/// still reads): a form is recorded only where the stage declares the image as another dimension than its T#'s own (`own_dim`; a cube and a cube array
/// are one case), so every shader that agrees with its T# keeps the key it always had and a table's entries (which record none) share its view.
/// The image of a 2D T# read as a 2D array is the one-layer array, of a cube T# read as 2D the face, of a 2D-array T# read as a cube array the cubes
/// (`images::view_form_built`, `tsharp::viewform::form_view`). Once per stage, with the stage's `StageIo`.
fn form_uses(mut uses: Vec<ImageUses>, specs: &[tr::ResSpec], plan: &rdna::analysis::Plan, resources: &[Resolved]) -> Vec<ImageUses> {
    for (i, u) in uses.iter_mut().enumerate() {
        if plan.resources.get(i).is_some_and(|r| r.kind == rdna::analysis::ResKind::Image) {
            if let Some(tr::ResSpec::Image { dim, .. }) = specs.get(i) {
                let own = match resources.get(i) {
                    Some(Resolved::Image(t)) => tr::ImageDim::from_type(t.ty, t.depth.saturating_sub(t.base_array)),
                    _ => None,
                };
                if own.is_some_and(|own| !same_view_dim(own, *dim)) {
                    *u = u.with_form(ViewForm::As(*dim));
                }
            }
            match specs.get(i) {
                Some(tr::ResSpec::Image { dim: tr::ImageDim::D2Array, .. }) => u.array_form = true,
                Some(tr::ResSpec::Image { dim: tr::ImageDim::D2, .. }) => u.plain_form = true,
                _ => {}
            }
        }
    }
    uses
}

/// Whether two dimensions are one view of an image: equal, or a cube and a cube array (the T# layer count tells which).
fn same_view_dim(a: tr::ImageDim, b: tr::ImageDim) -> bool {
    use tr::ImageDim::{Cube, CubeArray};
    a == b || (matches!(a, Cube | CubeArray) && matches!(b, Cube | CubeArray))
}

/// A missing plan binding invalidates the proof for this stage. An unknown
/// instruction of a known resource invalidates only that resource. Resolve
/// the DMASK through the actual sampled view later, never the raw SGPR number.
fn direct_sample_masks(insts: &[rdna::Inst], plan: &rdna::analysis::Plan, resources: &[Resolved], uses: &mut [ImageUses]) {
    if !uses.iter().any(|u| u.sample) { return; }
    let mut mapped = 0;
    let mut previous = None;
    for i in insts {
        if i.enc != rdna::Enc::Mimg { continue; }
        let Some(&(img, sampler)) = plan.inst_res.get(&i.pc).filter(|_| previous.is_none_or(|pc| i.pc > pc)) else {
            for u in uses { u.sample_mask = 0; }
            return;
        };
        previous = Some(i.pc);
        if !matches!(resources.get(img), Some(Resolved::Image(_))) { continue; }
        let Some(slot) = uses.get_mut(img) else {
            for u in uses { u.sample_mask = 0; }
            return;
        };
        mapped += 1;
        let mask = i.mimg_dmask() as u8;
        let exact = i.name() == Some("image_sample_lz") && i.mimg_dim() == 1 && mask != 0
            && !i.mimg_d16() && i.w0 & (3 << 16) == 0
            && matches!(sampler.and_then(|s| resources.get(s)), Some(Resolved::Sampler(_)));
        slot.sample_mask |= if exact { mask } else { 15 };
    }
    // inst_res also contains buffer operations. Count only direct image
    // entries. A missing instruction cannot silently narrow the union.
    let expected = plan.inst_res.values().filter(|(i, _)| matches!(resources.get(*i), Some(Resolved::Image(_)))).count();
    if mapped != expected {
        for u in uses { u.sample_mask = 0; }
    }
}

#[cfg(test)]
#[test]
fn rgb_direct_sample_masks_use_the_plan_and_every_instruction() {
    let image = || Resolved::Image(Tsharp::decode(&[0x1000, 0, 0, (9 << 28) | 0xfac, 0, 0, 0, 0]));
    let resources = [image(), image(), Resolved::Sampler([0; 4])];
    let mut plan = rdna::analysis::Plan::default();
    let mut insts = Vec::new();
    for (n, (resource, mask)) in [(0usize, 3u32), (1, 8), (0, 4)].into_iter().enumerate() {
        let mut i = rdna::decode(&[0xf09c0008u32 | (mask << 8), 0], 0).unwrap();
        i.pc = n as u32 * 8;
        plan.inst_res.insert(i.pc, (resource, Some(2)));
        insts.push(i);
    }
    let masks = |insts: &[rdna::Inst], plan: &rdna::analysis::Plan| {
        let mut uses = [ImageUses { sample: true, ..ImageUses::default() }; 3];
        direct_sample_masks(insts, plan, &resources, &mut uses);
        uses.map(|u| u.sample_mask)
    };
    assert_eq!(masks(&insts, &plan), [7, 8, 0]);
    insts[2].w0 |= 8 << 8;
    assert_eq!(masks(&insts, &plan), [15, 8, 0]);
    assert_eq!(masks(&insts[..2], &plan), [0; 3]);
    plan.inst_res.remove(&insts[2].pc);
    assert_eq!(masks(&insts, &plan), [0; 3]);
}

/// The part of `ImageUses` that says whether the source (the S# bit) defines the zero texel for every fetch of the image
/// (`ImageUses::prt_zero_ok`), from the stage's instructions and the S# words it resolved. It feeds only the census split of a read of a
/// non-resident layer (`prt_nonresident_device_value:blend_zero_prt`, `images/tsharp.rs` `count_device_value`); it refuses nothing (owner G391).
/// RDNA 2 ISA (sampler word 2, `blend_zero_prt`): "For PRT fetches, zero out texel if not resident"; MIMG dword 0 (ISA 13.7.1): bit 16
/// "Partially resident texture, texture fail enable" (TFE), bit 17 "LOD Warning Enable" (LWE), both of which return status the engine does not
/// give (`ImageUses::prt_tfe`). A fetch has the source's zero only when it is a plain sample or a non-compare gather (a fetch with a sampler), its
/// resolved S# has the bit set and TFE and LWE are clear. `image_get_resinfo` and `image_get_lod` fetch no texel. Every other use (a load, a store,
/// an atomic, a compare, an unnamed opcode, a sampler the stage cannot read) is `prt_unproven`: no source gives it a value, so it gets the
/// device's. Cost: one pass over the stage's image instructions when the stage is built (`StageIo::build`, once per prepared stage), a bit test per
/// sampling instruction; nothing per draw.
fn prt_zero_uses(insts: &[rdna::Inst], plan: &rdna::analysis::Plan, resources: &[Resolved], uses: &mut [ImageUses]) {
    for i in insts {
        let Some(&(img, smp)) = plan.inst_res.get(&i.pc) else { continue };
        let Some(slot) = uses.get_mut(img) else { continue };
        let bit = smp.and_then(|s| resources.get(s)).is_some_and(|r| matches!(r, Resolved::Sampler(s) if crate::gpu::native_pass::rres_sampler::blend_zero_prt(*s)));
        match prt_fetch(i.name(), i.w0, bit) {
            PrtFetch::NoTexel => {}
            PrtFetch::Proven => slot.prt_proven = true,
            PrtFetch::Unproven => slot.prt_unproven = true,
        }
    }
}

/// The mip levels each image resource's fetches can reach (`ImageUses::reach`), from the stage's instructions and the S# words it
/// resolved: the one level rule of every read (`LevelReach`). A sampling instruction (`image_sample*`, compare or not) through a sampler
/// that decodes reaches the levels Vulkan's level selection gives the sampler object made from that S# (`rres_sampler::lod_interval` and
/// its mip filter); a gather reaches the base level; `image_get_resinfo` and `image_get_lod` fetch no texel; every other use (a load, a
/// store, an atomic, a sampling instruction whose sampler the stage cannot read or does not decode, an unnamed opcode) keeps the whole
/// view. Cost: one pass over the stage's image instructions when the stage is built, nothing per draw.
fn level_reach_uses(insts: &[rdna::Inst], plan: &rdna::analysis::Plan, resources: &[Resolved], uses: &mut [ImageUses]) {
    let sampler = |s: usize| match resources.get(s) {
        Some(Resolved::Sampler(w)) => Some(*w),
        _ => None,
    };
    for (slot, f) in uses.iter_mut().zip(super::images::fetches(insts, plan)) {
        slot.reach = super::images::reach_of_fetches(&f, sampler);
    }
}

/// What names one sampler object of a pair row: the border colour mapping it carries (`images::border_map`), the T# perf_mod its secondary
/// LOD bias is scaled by (`SampleUses::perf_mod`; None for an S# without such a bias) and the clamp of its image's T# MIN_LOD past the view
/// (`SampleUses::lod_floor`; 0 for none).
type PairKey = (Option<(u16, bool)>, Option<u8>, u16);

/// The `force_degamma` flags of `ImageUses` (`degamma`, `no_degamma`) of each image resource, from the stage's instructions and the S# words it
/// resolved (`images::degamma_of_fetches`). RDNA2 ISA Table 46, S# bit 20: "force format to srgb if data_format allows". Cost: one pass over the
/// stage's image instructions when the stage is built, nothing per draw; an image no force-degamma sampler reads keeps its `ImageUses`.
fn degamma_uses(insts: &[rdna::Inst], plan: &rdna::analysis::Plan, resources: &[Resolved], uses: &mut [ImageUses]) {
    let sampler = |s: usize| match resources.get(s) {
        Some(Resolved::Sampler(w)) => Some(*w),
        _ => None,
    };
    for (slot, f) in uses.iter_mut().zip(super::images::fetches(insts, plan)) {
        let (degamma, mixed) = super::images::degamma_of_fetches(&f, sampler);
        slot.degamma = degamma;
        slot.no_degamma = mixed;
        let (skip, no_skip) = super::images::skip_of_fetches(&f, sampler);
        slot.skip = skip;
        slot.no_skip = no_skip;
    }
}

/// What one image instruction does to the zero under a non-resident texel (`prt_zero_uses`), for the census split only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrtFetch {
    /// It fetches no texel (`image_get_resinfo`, `image_get_lod`).
    NoTexel,
    /// A sampler fetch (a plain sample or a non-compare gather) whose S# has `blend_zero_prt` (`sampler_bit`), with MIMG TFE and LWE
    /// (`w0` bits 16 and 17) clear.
    Proven,
    Unproven,
}

fn prt_fetch(name: Option<&str>, w0: u32, sampler_bit: bool) -> PrtFetch {
    if matches!(name, Some("image_get_resinfo" | "image_get_lod")) {
        return PrtFetch::NoTexel;
    }
    let sampler_fetch = name.is_some_and(|n| (n.starts_with("image_sample") || n.starts_with("image_gather4")) && !super::images::is_compare_sample(n));
    if sampler_fetch && (w0 >> 16) & 3 == 0 && sampler_bit {
        PrtFetch::Proven
    } else {
        PrtFetch::Unproven
    }
}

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

/// Whether a stage of the pair has a descriptor the device resolves into an image slot (a table or an image a shader wrote words of).
fn has_image_jobs(pair: &StagePair) -> bool {
    [Some(&pair.vertex), pair.pixel.as_ref()].into_iter().flatten().any(|io| io.gpu_res.iter().any(|g| g.table || g.kind == resolve::Kind::Image))
}

fn stores_gpu_image(io: &StageIo) -> bool {
    io.gpu_res.iter().any(|g| g.written && g.kind == resolve::Kind::Image && !g.table)
}

#[inline]
fn pixel_storage_admission<const OBSERVE: bool>(
    regs: &Regs, tgt: &Targets, early_tests: bool, order: Option<targets::PsOrder>,
) -> ProductionCheck<Result<(), &'static str>> {
    let result = pixel_storage_checks(regs, tgt, early_tests, order, Err);
    ProductionCheck::new::<OBSERVE>("draw.rs::pixel_storage_admission", result, |result| *result)
}

#[inline]
fn instance_table_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, invalid_form: bool, table: u64,
    caps: impl FnOnce() -> Capabilities, mut refuse: impl FnMut(&'static str) -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    if invalid_form && let Err(name) = refuse(refusal::MULTI_INSTANCED_IDS_BASE_FORM) {
        return rdna::decide!(P, evaluation, "draw.stage.instance_table.base_form", Err(name));
    }
    if !range_offset_aligned(table, 4) && let Err(name) = refuse(refusal::MULTI_INSTANCED_IDS_MISALIGNED) {
        return rdna::decide!(P, evaluation, "draw.stage.instance_table.alignment", Err(name));
    }
    if !indirect_first_instance_offered(caps()) && let Err(name) = refuse(refusal::INDIRECT_FIRST_INSTANCE_UNAVAILABLE) {
        return rdna::decide!(P, evaluation, "draw.stage.instance_table.unoffered", Err(name));
    }
    rdna::decide!(P, evaluation, "draw.stage.instance_table.admitted", Ok(()))
}

#[inline]
fn admit_instance_table<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, invalid_form: bool, table: u64, caps: impl FnOnce() -> Capabilities,
) -> Result<(), &'static str> {
    let result = instance_table_predicate(evaluation, invalid_form, table, caps, Err);
    rdna::consume_decision!(P, evaluation, "draw.stage.instance_table.consume", result)
}

fn pixel_storage_checks(regs: &Regs, tgt: &Targets, early_tests: bool, order: Option<targets::PsOrder>,
    refusal: impl FnMut(&'static str) -> Result<(), &'static str>) -> Result<(), &'static str> {
    pixel_storage_predicate(&mut rdna::seal::Evaluation::off(), regs, tgt, early_tests, order, refusal)
}

#[inline]
fn pixel_storage_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, regs: &Regs, tgt: &Targets, early_tests: bool,
    order: Option<targets::PsOrder>, mut refuse: impl FnMut(&'static str) -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    let early = targets::ctx(regs, 0x2880C) & (1 << 12) != 0;
    if early != early_tests && let Err(name) = refuse(refusal::PS_EARLY_TESTS_DIFFER) {
        return rdna::decide!(P, evaluation, "draw.program.pixel_storage_order.shader_declaration", Err(name));
    }
    if !early && order == Some(targets::PsOrder::Unseen) && targets::tests_can_reject(targets::ctx(regs, 0x28800), tgt).any()
        && let Err(name) = refuse(refusal::PS_STORE_TEST_ORDER)
    {
        return rdna::decide!(P, evaluation, "draw.program.pixel_storage_order.unseen_order", Err(name));
    }
    rdna::decide!(P, evaluation, "draw.program.pixel_storage_order.admitted", Ok(()))
}

#[inline]
fn admit_pixel_storage<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, regs: &Regs, tgt: &Targets,
    early_tests: bool, order: Option<targets::PsOrder>,
) -> Result<(), &'static str> {
    let result = pixel_storage_predicate(evaluation, regs, tgt, early_tests, order, Err);
    rdna::consume_decision!(P, evaluation, "draw.program.pixel_storage_order.consume", result)
}

/// A T# held in `held_forms` forms in one draw (`seam::forms_of`, the asked form counted): the first two have the plain and the array purposes
/// (`Purpose::array_of`), the third has its own (`Purpose::third_of`). A form past what the device's table holds is refused. `layout_purposes`
/// (`bindless::layout_form_purposes`, which clones the layout sizes) is asked only from the third form on, so the bind of a T# in one or two
/// forms pays nothing for it. A device report that holds fewer than three (`bindless::form_purposes` over made-up sizes) refuses the third.
fn forms_refused(held_forms: usize, layout_purposes: impl FnOnce() -> usize) -> bool {
    held_forms > 2 && held_forms > layout_purposes()
}

/// The purpose a T# is bound with in `form`, from the purpose its use has in the first place: the place of the form among the forms of `t` in the
/// group's keys (`seam::view_place`) picks the plain, array or third purpose (`Purpose::form_of`). A place past the third refuses by name.
fn form_purpose<'a>(
    purpose: super::bindless::Purpose, keys: impl Iterator<Item = &'a ([u32; 8], ViewForm)>, t: [u32; 8], form: ViewForm,
) -> Result<super::bindless::Purpose, &'static str> {
    purpose.form_of(super::issue::seam::view_place(keys, t, form)).ok_or(super::images::name::IMAGE_VIEW_FORMS_DIFFER)
}

#[cfg(test)]
#[test]
fn n20lz_a_third_view_form_of_one_t_binds_its_own_purpose_and_a_form_past_the_layout_refuses() {
    use super::bindless::{Purpose, form_purposes, layout_form_purposes, FORM_PURPOSES};
    use rdna::translate::ImageDim::{D2Array, CubeArray};
    let t = [9u32; 8];
    let held = [(t, ViewForm::Unset), (t, ViewForm::As(D2Array))];
    // A third form: its place is 2 and its purpose is the third family's, for sampled and storage.
    let third = ViewForm::As(CubeArray);
    let keys = [(t, ViewForm::Unset), (t, ViewForm::As(D2Array)), (t, third)];
    assert_eq!(form_purpose(Purpose::Sampled, keys.iter(), t, third), Ok(Purpose::SampledThird));
    assert_eq!(form_purpose(Purpose::Storage, keys.iter(), t, third), Ok(Purpose::StorageThird));
    assert_eq!(form_purpose(Purpose::DepthRead, keys.iter(), t, third), Ok(Purpose::DepthReadThird));
    // Must change nothing: the first and second forms keep the plain and array purposes, with or without the third held beside them.
    for group in [&held[..], &keys[..]] {
        assert_eq!(form_purpose(Purpose::Sampled, group.iter(), t, ViewForm::Unset), Ok(Purpose::Sampled));
        assert_eq!(form_purpose(Purpose::Sampled, group.iter(), t, ViewForm::As(D2Array)), Ok(Purpose::SampledArray));
        assert_eq!(form_purpose(Purpose::Storage, group.iter(), t, ViewForm::As(D2Array)), Ok(Purpose::StorageArray));
    }
    // Another T# in the group has its own places.
    let other = [(t, ViewForm::Unset), ([1u32; 8], ViewForm::As(D2Array))];
    assert_eq!(form_purpose(Purpose::Sampled, other.iter(), [1u32; 8], ViewForm::As(D2Array)), Ok(Purpose::Sampled));
    // A fourth form has no place: named refusal.
    assert_eq!(form_purpose(Purpose::Sampled, keys.iter(), t, ViewForm::Mixed), Err(super::images::name::IMAGE_VIEW_FORMS_DIFFER));
    // The count: one and two forms never ask the layout; three ask it and pass on a layout of three; the fourth refuses; a made-up layout of two refuses the third.
    let never = || -> usize { panic!("the layout is asked from the third form on") };
    assert!(!forms_refused(1, never));
    assert!(!forms_refused(2, never));
    assert!(!forms_refused(3, || FORM_PURPOSES));
    assert!(forms_refused(4, || FORM_PURPOSES));
    assert!(forms_refused(3, || 2));
    assert!(!forms_refused(2, || 2));
    // A real group's count through `seam::forms_of` (the asked form counted), over this device's layout and over a made-up smaller one.
    let count = |keys: &[([u32; 8], ViewForm)], form| super::issue::seam::forms_of(keys.iter(), t, form);
    assert_eq!(count(&held, third), 3);
    assert!(!forms_refused(count(&held, third), layout_form_purposes));
    assert!(forms_refused(count(&keys, ViewForm::Mixed), layout_form_purposes), "four forms refuse on the full layout");
    let mut small = super::bindless::table_sizes(0, 0);
    let storage = (0..tr::BINDLESS_BINDINGS as usize).find(|&b| tr::bindless_binding_shape(b as u32).is_some_and(|s| s.1 == 2)).unwrap();
    small[storage] = 3; // the null slot and two usable slots: two forms of one T#
    assert_eq!(form_purposes(&small), 2);
    assert!(forms_refused(count(&held, third), || form_purposes(&small)), "the third form refuses on a layout that holds two");
    assert!(!forms_refused(count(&held, ViewForm::Unset), || form_purposes(&small)), "two forms still bind on it");
    assert!(forms_refused(count(&held, third), || form_purposes(&[])), "a layout that holds none");
}

/// The texture the T# `t` names, fetched for the draw whose group is `g`: made once for every binding of the draw that
/// names it (`table_uses`: what a table's instructions do with its entries, merged with the plain bindings' of the same T#),
/// refused when it is a target of the draw or aliases one (the draw's own depth target is read in its read-only form).
#[allow(clippy::too_many_arguments)]
fn bind_texture(
    cx: &mut Ctx<'_>, g: &mut Group, grown: &mut u64, facts: &DsFacts, pair: &StagePair, v_items: &[Item], p_items: &[Item],
    t: [u32; 8], form: ViewForm, table_uses: ImageUses, loop_on: bool, watch: impl RangeWatch,
) -> Result<(), &'static str> {
    if g.textures.iter().any(|(k, _)| *k == (t, form)) {
        return Ok(());
    }
    // A T# held in three forms of one draw: the third has a purpose of its own in the bindless table (`Purpose::third_of`, `seam::view_place`). A form
    // past what this device's table holds (`bindless::layout_form_purposes`, asked only from the third form on: it clones the layout sizes) is refused.
    if forms_refused(super::issue::seam::forms_of(g.textures.iter().map(|(k, _)| k), t, form), super::bindless::layout_form_purposes) {
        return Err(super::images::name::IMAGE_VIEW_FORMS_DIFFER);
    }
    // Every operation of both stages on this T# in this form (a T# bound in two stages is made once; one read in both forms, as a
    // plain 2D image and as the one-layer 2D array, has a view of each: `Group::textures`).
    let mut uses = table_uses;
    let mut direct_masks = table_uses == ImageUses::default();
    // The levels the draw's bindings of this T# can reach, as the union of each binding's reach (a binding that says nothing is the whole view):
    // `uses.reach` is whole once a binding with a reach meets the empty start of `table_uses` (`LevelReach::merge`), which would make the
    // overlap test of `sampled_meets_written` always read the whole view.
    let mut reach = table_uses.reach;
    for (o, its) in [(Some(&pair.vertex), v_items), (pair.pixel.as_ref(), p_items)] {
        let Some(o) = o else { continue };
        for it in its {
            match *it {
                Item::Image { res, .. } if o.texture(res).is_ok_and(|w| w == t) && o.image_uses_of(res).key_form() == form => {
                    let u = o.image_uses_of(res);
                    uses = uses.merge(u);
                    direct_masks &= u.sample_mask != 0;
                    reach = reach.merge_use(if o.image_uses_of(res).reach.known { o.image_uses_of(res).reach } else { LevelReach::WHOLE });
                }
                Item::ImageTable { res, .. } if o.table(res).is_ok_and(|e| e.iter().flatten().any(|x| x.raw == t)) && o.image_uses_of(res).key_form() == form => {
                    uses = uses.merge(o.image_uses_of(res));
                    direct_masks = false; // a table is never a direct sampled view
                    reach = reach.merge_use(if o.image_uses_of(res).reach.known { o.image_uses_of(res).reach } else { LevelReach::WHOLE });
                }
                _ => {}
            }
        }
    }
    if !direct_masks { uses.sample_mask = 0; }
    let uses = with_degamma_scope(uses, pair, v_items, p_items, t, form);
    let s = super::images::texture_used_watched(&mut *cx.images, &mut cx.io, &t, false, uses, watch).inspect_err(|&why| {
        alias_draw::failed(&cx.unrun, why, "sample_bind", 0, Some(t), Some(uses));
        super::live::trace_draw_sample_bind(why, &t, uses);
    })?;
    // Rebind a partial reader on every draw: a later shader may use the
    // same descriptor with a different DMASK even inside the same pass.
    if s.format == vk::Format::R16G16B16A16_SFLOAT && uses.sample_mask != 0 && uses.sample_mask != 15
        && cx.images.sampled_rgb_current(&s, uses)
    {
        g.copied.push(t);
    }
    // A NULL stand-in of an unbound resource names no image: it is no target, no alias and no growth (covdesc2t4).
    if s.is_null() {
        g.textures.push(((t, form), s));
        return Ok(());
    }
    // This read made the image of a surface larger (a read of more layers than a bind named): a handle an earlier fetch of
    // this draw holds on that base is the image that was replaced.
    if cx.images.grown() != *grown {
        *grown = cx.images.grown();
        if g.colors.iter().flatten().chain(g.depth.iter()).chain(g.textures.iter().map(|(_, a)| a)).chain(g.storage.iter().map(|(_, a)| a)).any(|a| a.base == s.base) {
            return Err(super::images::name::SURFACE_GROWN_IN_FETCH);
        }
    }
    // Apply the native attachment rule before considering replay's labelled stand-in (merge 100 tail roots, section 2). A colour attachment of
    // the same image is a target the texture meets only when a subresource is both sampled and attached (`sampled_meets_written`); another
    // level or layer of the image is sampled in GENERAL while it is attached (`Group::shared`).
    let color_meets = g.colors.iter().flatten().any(|a| a.image == s.image && sampled_meets_written(&s, &t, reach, a));
    // A cell both read and attached is an attachment feedback loop where the device offers it (`feedback_route`); else the named refusal.
    let fed_back = color_meets && loop_on && feedback_route(cx, g, &s, t)?;
    let color_target = color_meets && !fed_back;
    let color_disjoint = !color_meets && g.colors.iter().flatten().any(|a| a.image == s.image);
    let target_copy = if color_target {
        Err(refusal::TEXTURE_IS_TARGET)
    } else if g.depth.iter().any(|a| a.image == s.image) && depth_general_route(g, facts, &s, &t, reach) {
        Ok(None)
    } else if g.depth.iter().any(|a| a.image == s.image) && depth_loop_route(cx, g, facts, &s, t, reach, loop_on)? {
        Ok(None)
    } else if g.depth.iter().any(|a| a.image == s.image) {
        sample_own_depth(g, facts, t, s.aspect).and_then(|copy| {
            if !copy {
                return Ok(None);
            }
            let surface = cx.images.texture_pre_draw_copy(&mut cx.io, &t, uses)?;
            // A later draw that needs this plane takes its own copy before rendering.
            g.copied.push(t);
            Ok(Some(surface))
        })
    } else {
        Ok(None)
    };
    let copy = match target_copy {
        Ok(copy) => copy,
        Err(_) if cx.unrun.run_all() && (color_target || sampled_plane_written(s.aspect, facts)) => {
            Some(cx.images.texture_copy(&mut cx.io, &t, uses)?)
        }
        Err(name) => return Err(name),
    };
    if let Some(copy) = copy {
        g.textures.push(((t, form), copy));
        return Ok(());
    }
    // A storage view of the image the draw also samples: the image is held in GENERAL, which both name. Where the cells meet the read and the
    // store race, as they do on the console (the texture cache and the store's path have no order within a draw, RDNA2 ISA 8.x, Table 38: a
    // vector read can hit older data, a store is Miss-Evict); the cells of the draw's other levels and layers do not (`sampled_meets_written`).
    let mut shared = color_disjoint || fed_back || g.storage.iter().any(|(_, w)| w.image == s.image);
    if shared && !g.shared.contains(&s.image) {
        g.shared.push(s.image);
    }
    g.textures.push(((t, form), s));
    Ok(())
}

/// A texture of the draw reads a (level, layer) cell of a colour image the draw also attaches (`sampled_meets_written`), on a device that offers the
/// attachment feedback loop: true when the image has the loop's usage bit (the cell is then read in GENERAL while the attachment, with the loop enabled,
/// writes it: Vulkan, Render Pass, "Non-Overlapping Access Between Resources": "The only exception to this is if a subresource is explicitly specified
/// for use as a feedback loop attachment ... the overlap is defined to occur at a per-pixel granularity"), after which the image is a `Group::feedback`
/// one and the T# keeps a draw that reads it out of an open instance (`prepare`'s join test: the barrier of the instance break orders every
/// earlier draw's write). The image that lacks the bit is made again once (`FEEDBACK_REMAKE`, the caller prepares the draw a second time); one that cannot
/// have it keeps the named refusal `texture_is_target`. What the draw reads of the cells its own earlier fragments wrote is a race, as on the console
/// (G391 best evidence: the read sees memory from before the draw unless an earlier draw wrote it; RDNA2 ISA 11.2.1: exports go to the colour block's
/// own path, Table 38: "For stores the L0 cache is always Miss-Evict" and a read can hit older data). Cost: one map lookup per such texture.
///
/// On a device that enables the loop by the layout (`Group::loop_optimal`) the image is in ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT, which Vulkan allows only
/// "as either a color attachment or depth/stencil attachment and/or read-only access in a shader as a sampled image, combined image/sampler, or input
/// attachment" (Image Layouts): no storage view of the image shares the instance, so a texture of an image the draw also stores to keeps the named refusal.
fn feedback_route(cx: &mut Ctx<'_>, g: &mut Group, s: &Surface, t: [u32; 8]) -> Result<bool, &'static str> {
    if g.loop_optimal && g.storage.iter().any(|(_, w)| w.image == s.image) {
        return Ok(false);
    }
    match cx.images.want_feedback(s.base) {
        super::issue::seam::FeedbackAsk::Ready => {
            if !g.feedback.contains(&s.image) {
                g.feedback.push(s.image);
            }
            g.feedback_t.push(t);
            Ok(true)
        }
        super::issue::seam::FeedbackAsk::Remake => Err(refusal::FEEDBACK_REMAKE),
        super::issue::seam::FeedbackAsk::Unavailable => Ok(false),
    }
}

/// Whether a storage view of an image and a colour attachment of the draw share a (level, layer) cell: the view's whole levels and layers against the
/// attachment's (a view the table does not know meets: nothing is assumed).
fn storage_meets_attachment(storage: &Surface, attachment: &Surface) -> bool {
    let (Some(r), Some(w)) = (super::bindless::view_info(storage.view), super::bindless::view_info(attachment.view)) else { return true };
    cells_meet(r, (r.levels.0, r.levels.0 + r.levels.1.max(1) - 1), w)
}

/// Whether the cells a texture read can reach meet the cells `written` (a colour attachment or a storage view of the same image) writes
/// in one draw. Vulkan (Render Pass, "Non-Overlapping Access Between Resources"): "it is invalid to access a non-attachment subresource that
/// is simultaneously being used as an attachment where either access performs a write", and (Resource Creation, "Image layout is per-image
/// subresource") a subresource is a mip level and array layer of the image: another level or layer is no overlap. A mip-chain downsample,
/// which samples level n - 1 while it renders level n, is therefore defined, and the PS5's result for it (the texels of level n - 1) is the
/// PC result. The read cells are the levels the T# names narrowed by the reach the engine proves for the stage (`LevelReach::levels`), in the
/// image's own level numbers (the view's first level, not the T#'s: a T# may reach the chain through an alias), and the view's layers; a view
/// that is not in the view table, or that does not hold the levels and layers its T# names, is taken to meet (the refusal stays; nothing is
/// assumed). Cost: two view-table lookups (one lock, one hash each) and a few integer compares, only for a texture of an image the draw also writes.
fn sampled_meets_written(read: &Surface, t: &[u32; 8], reach: LevelReach, written: &Surface) -> bool {
    let (Some(r), Some(w)) = (super::bindless::view_info(read.view), super::bindless::view_info(written.view)) else { return true };
    let d = Tsharp::decode(t);
    let reach = reach.levels(d.base_level, d.last_level, d.min_lod);
    cells_meet(r, read_levels(r, (d.base_level, d.last_level), reach), w)
}

/// The levels (first, last) of the image a read through `view` can touch: `reach` (levels of the T#, `base..=last`) moved to the image's own
/// numbering by the view's first level, and one level more for the second level of a LINEAR mip filter (Vulkan, "Image Level(s) Selection":
/// "d_lo = min(d_hi + 1, level_base + q)": the access is made even where its weight is 0, and an access is what the rule is about), the view's
/// last level at most. The view's levels whole when it does not hold exactly the T#'s levels (a view clamped to the image).
fn read_levels(view: super::bindless::ViewInfo, (base, last): (u32, u32), reach: (u32, u32)) -> (u32, u32) {
    let (first, count) = (view.levels.0, view.levels.1.max(1));
    let end = first + count - 1;
    if last < base || count != last - base + 1 || reach.0 < base || reach.1 < reach.0 {
        return (first, end);
    }
    (first + (reach.0 - base).min(count - 1), (first + (reach.1 - base) + 1).min(end))
}

/// Whether the cells `read` (levels `read_levels`, the view's layers) and `written` (the view's levels and layers) share a (level, layer)
/// subresource. A volume (`TYPE_3D`) has one layer: its levels alone decide.
fn cells_meet(read: super::bindless::ViewInfo, (lo, hi): (u32, u32), written: super::bindless::ViewInfo) -> bool {
    let w_end = written.levels.0 + written.levels.1.max(1) - 1;
    if hi < written.levels.0 || w_end < lo {
        return false;
    }
    if read.volume || written.volume {
        return true;
    }
    let (r0, r_end) = (read.layers.0, read.layers.0 + read.layers.1.max(1) - 1);
    let (w0, w1) = (written.layers.0, written.layers.0 + written.layers.1.max(1) - 1);
    !(r_end < w0 || w1 < r0)
}

/// `uses` of the view of T# `t` in this form with the `force_degamma` scope of the whole draw: one view serves every binding of the T# in both
/// stages (`bind_texture`), so a binding that is not read through force-degamma samplers alone (`ImageUses::degamma`) beside one that is makes
/// the view `no_degamma`, which the image store refuses by name (`texture_force_degamma_mixed_uses`). Unchanged when no use is force-degamma.
fn with_degamma_scope(mut uses: ImageUses, pair: &StagePair, v_items: &[Item], p_items: &[Item], t: [u32; 8], form: ViewForm) -> ImageUses {
    if !uses.degamma && !uses.skip {
        return uses;
    }
    for (o, its) in [(Some(&pair.vertex), v_items), (pair.pixel.as_ref(), p_items)] {
        let Some(o) = o else { continue };
        for it in its {
            let res = match *it {
                Item::Image { res, .. } if o.texture(res).is_ok_and(|w| w == t) => res,
                Item::ImageTable { res, .. } if o.table(res).is_ok_and(|e| e.iter().flatten().any(|x| x.raw == t)) => res,
                _ => continue,
            };
            let u = o.image_uses_of(res);
            if u.key_form() == form {
                // (The same scope for the UNORM view of a skip-degamma use: a binding of the T# read any other way makes the view `no_skip`.)
                if uses.degamma && !u.srgb_view() {
                    uses.no_degamma = true;
                }
                if uses.skip && !u.unorm_view() {
                    uses.no_skip = true;
                }
            }
        }
    }
    uses
}

/// The planes (depth, stencil) a draw writes, a clear of a plane included.
fn ds_writes(f: &DsFacts) -> (bool, bool) {
    (f.z_write || f.clear_z, f.s_write || f.clear_s)
}

/// The planes (depth, stencil) a draw reads or writes in the attachment: it tests the plane, writes it, or clears it. The fault window (covdbz5, F1) is closed
/// for a plane the draw touches without being served by it (`fault_window`): a draw whose test is on and whose fault behaviour is FAULT_ZERO would read the
/// window's one where the console reads zero, and a draw that writes the plane without being cut would leave its write in the window's memory.
fn ds_touches(f: &DsFacts) -> (bool, bool) {
    (f.z_test || f.z_write || f.clear_z, f.s_test || f.s_write || f.clear_s)
}

/// Whether the plane `aspect` of the draw's own depth target is written by the draw (a view that is neither plane stands for
/// the whole image: any write). A plane that is sampled and written in one draw is a feedback loop: the sampled values are
/// undefined (Vulkan, Synchronization, "Feedback Loops"), so the draw does not take it.
fn sampled_plane_written(aspect: vk::ImageAspectFlags, facts: &DsFacts) -> bool {
    let (z, s) = ds_writes(facts);
    if aspect == vk::ImageAspectFlags::DEPTH {
        z
    } else if aspect == vk::ImageAspectFlags::STENCIL {
        s
    } else {
        z || s
    }
}

/// Whether a read of the depth target's own plane on the attachment's cell can be the feedback loop, by what the draw and the view say (the device and the
/// image are asked after): the view is one plane (a view of both aspects cannot be a descriptor, VUID-VkDescriptorImageInfo-imageView-01976, and keeps
/// `own_plane`'s refusal), the image has one sample (a multisampled depth image keeps the copy route: its layout change carries sample locations), no clear of
/// the attachment is pending, and the draw writes the plane (a plane it does not write is read read-only, `sample_own_depth`).
fn depth_loop_shape(aspect: vk::ImageAspectFlags, samples: u32, clear_pending: bool, plane_written: bool) -> bool {
    (aspect == vk::ImageAspectFlags::DEPTH || aspect == vk::ImageAspectFlags::STENCIL) && samples == 1 && !clear_pending && plane_written
}

/// A texture of the draw's own depth target on the cell (level, layer) the attachment renders into, while the plane it reads is written by the draw: the depth
/// attachment feedback loop, in place of the pre-draw copy of the plane (`sample_own_depth`) where the device offers the loop
/// (`Capabilities::attachment_feedback_loop`) and the image has, or is made again with, the loop's usage bit (`ImageStore::want_feedback`, asked of the
/// depth image: `FEEDBACK_REMAKE` the first time).
/// Source: Vulkan, Render Pass, "Non-Overlapping Access Between Resources": the overlap of a feedback loop attachment "is defined to occur at a per-pixel
/// granularity"; for "a depth-stencil attachment" the bound pipeline, or with shader objects the dynamic state, must enable it:
/// `vkCmdSetAttachmentFeedbackLoopEnableEXT` with an `aspectMask` that "includes all aspects which require feedback loop" (here the plane read: DEPTH or
/// STENCIL, `Group::feedback_aspects`); the loop is on for the attachment by `VkAttachmentFeedbackLoopInfoEXT` in GENERAL (`unifiedImageLayouts`,
/// VUID-VkAttachmentFeedbackLoopInfoEXT-unifiedImageLayouts-10782) or by the layout ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT (`DepthForm::LoopOptimal`), and the
/// view needs the image's usage bit with DEPTH_STENCIL_ATTACHMENT and SAMPLED (VUID-VkRenderingAttachmentInfo-imageView-10780). What a fragment reads of
/// the cell is a race with the earlier fragments' depth writes, as on the console (G391 best evidence: RDNA2 ISA 11.2.1, the depth block's own path; the
/// read sees what was stored before). The view reads one plane (a descriptor of a view with both depth and stencil aspects is invalid,
/// VUID-VkDescriptorImageInfo-imageView-01976, the number the brief names; the descriptor chapter is not among the local copies of the specification): a T# that
/// is neither plane keeps `texture_is_target:depth_written` (`own_plane`). Taken only for one sample (the layout change of a multisampled image carries
/// sample locations: the copy route stays there), no clear of the attachment pending (`AttachmentClear` orders it), and no read-only reader of the plane
/// in the group (one image, one layout). A draw that reads such a T# begins an instance of its own (`Group::feedback_t`). Cost: two view lookups and one
/// store lookup per texture of the depth image; per such draw one instance break, and `vkCmdSetAttachmentFeedbackLoopEnableEXT` where the mask changes;
/// the whole-plane copy is not made.
fn depth_loop_route(cx: &mut Ctx<'_>, g: &mut Group, facts: &DsFacts, s: &Surface, t: [u32; 8], reach: LevelReach, loop_on: bool) -> Result<bool, &'static str> {
    let Some(d) = g.depth else { return Ok(false) };
    let wanted = g.depth_general || g.depth_read.is_empty();
    if !loop_on || !wanted || !depth_loop_shape(s.aspect, g.targets.raster.samples, g.depth_clear.is_some(), sampled_plane_written(s.aspect, facts))
        || !sampled_meets_written(s, &t, reach, &d)
    {
        return Ok(false);
    }
    match cx.images.want_feedback(d.base) {
        super::issue::seam::FeedbackAsk::Ready => {}
        super::issue::seam::FeedbackAsk::Remake => return Err(refusal::FEEDBACK_REMAKE),
        super::issue::seam::FeedbackAsk::Unavailable => return Ok(false),
    }
    g.depth_loop |= s.aspect;
    g.depth_general = true;
    g.feedback_t.push(t);
    if !g.shared.contains(&s.image) {
        g.shared.push(s.image);
    }
    Ok(true)
}

/// A texture of the draw's own depth target on other levels or layers than the attachment renders into, while a plane the draw writes is sampled: the
/// image is held in GENERAL for the instance (`DepthForm::General`), the layout Vulkan allows a depth attachment and a sampled view of disjoint
/// subresources in, and the plane is read as it stands (levels the draw does not write) instead of from a pre-draw copy of the whole plane.
/// Source: Vulkan, Render Pass, "Non-Overlapping Access Between Resources" ("invalid to access a non-attachment subresource that is simultaneously
/// being used as an attachment where either access performs a write operation": another subresource is no overlap) and Resource Creation, "Image layout is
/// per-image subresource" (GENERAL supports all types of device access; an attachment may be in GENERAL, VUID-VkRenderingAttachmentInfo-imageView-06135).
/// A Hi-Z style chain (render level n, sample level n - 1) is this case. Taken only when the view is one plane, the cells do not meet (`sampled_meets_written`),
/// the image has one sample (a layout change of a custom-locations image carries sample locations: the depth lanes' path), no clear of the attachment is
/// pending (its begin clear is ordered by `AttachmentClear`), and no read-only reader of the plane is in the group (one image, one layout); else the
/// route that existed (the pre-draw copy, `sample_own_depth`). A texture of the image that is read-only on this route too (the group is `General`) is sampled
/// in GENERAL as well. Cost: two view lookups per texture of the depth image; per instance one layout change, replacing a whole-plane copy per draw.
fn depth_general_route(g: &mut Group, facts: &DsFacts, s: &Surface, t: &[u32; 8], reach: LevelReach) -> bool {
    let Some(d) = g.depth else { return false };
    let one_plane = s.aspect == vk::ImageAspectFlags::DEPTH || s.aspect == vk::ImageAspectFlags::STENCIL;
    let wanted = g.depth_general || (sampled_plane_written(s.aspect, facts) && g.depth_read.is_empty());
    if !one_plane || !wanted || g.targets.raster.samples != 1 || g.depth_clear.is_some() || sampled_meets_written(s, t, reach, &d) {
        return false;
    }
    g.depth_general = true;
    if !g.shared.contains(&s.image) {
        g.shared.push(s.image);
    }
    true
}

/// A texture that is a plane of the draw's own depth target. A plane the draw does not write is sampled read-only (`DepthForm`: the layouts
/// Vulkan names for a depth/stencil attachment whose one aspect is read through a descriptor while the other is written); `Ok(false)`.
/// A plane the draw samples and writes is a feedback loop, which Vulkan leaves undefined (Synchronization, "Feedback Loops"), so it
/// is sampled from a copy of the plane taken before the draw (`Ok(true)`, `own_plane`). A texture of the image that is neither plane is
/// `texture_is_target`. Cost: a few comparisons per texture bound, nothing per draw otherwise; the copy is one plane copy and one
/// rendering break, per such draw, where it applies (census `texture_is_target:predraw_copy`, one per copy).
fn sample_own_depth(g: &mut Group, facts: &DsFacts, t: [u32; 8], aspect: vk::ImageAspectFlags) -> Result<bool, &'static str> {
    if sampled_plane_written(aspect, facts) {
        own_plane(aspect)?;
        return Ok(true);
    }
    // One plane of the target: the depth plane, or the stencil plane of a depth and stencil image.
    if aspect != vk::ImageAspectFlags::DEPTH && aspect != vk::ImageAspectFlags::STENCIL {
        return Err(refusal::TEXTURE_IS_TARGET);
    }
    g.depth_read.push(t);
    g.depth_sampled |= aspect;
    Ok(false)
}

/// Whether a plane of the draw's own depth target that the draw writes is sampled from a copy taken before the draw: every plane, whichever
/// bits the stage reads of it, however it filters, and whether or not the pixels it reads are proved.
/// Source: Vulkan (Synchronization, "Feedback Loops"; renderpass.adoc, "Non-Overlapping Access Between Resources": "invalid to access a
/// non-attachment subresource that is simultaneously being used as an attachment" where either access writes) leaves a read of an attachment
/// the same draw writes undefined, so the engine reads an image that is not the attachment: a copy of the plane, made with its own Vulkan
/// copy before the draw's rendering begins, which the attachment never aliases. The stage's own code decides what it reads of the copy
/// (the bits, the filter: the copy is an ordinary sampled image of the plane's own format, so a sampler that the format does not
/// support has the refusal any texture of that format has).
/// This is the best evidence, not a one-to-one answer (owner G391, G392): on the console the read races the depth block's cache (a feedback
/// loop) and has no fixed value; a well-formed game expects the plane's contents from before the draw. The pre-draw copy gives exactly that,
/// for every read of the draw alike. R498 built the copy for the stencil bits the draw does not write; the proofs it needed (`fetched_bits`,
/// the nearest sampler, bits disjoint from the write masks, the depth plane left out) described a console value that does not exist, and are gone.
/// A view that is neither plane stands for the whole image: no one plane to copy, a named refusal. A plane whose texel the copy cannot
/// hold (a packed 24-bit depth) is the named refusal `PLANE_COPY_UNAVAILABLE` of the image store.
fn own_plane(aspect: vk::ImageAspectFlags) -> Result<(), &'static str> {
    if aspect != vk::ImageAspectFlags::DEPTH && aspect != vk::ImageAspectFlags::STENCIL {
        return Err(refusal::TEXTURE_IS_TARGET_DEPTH_WRITTEN);
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct DepthDraw {
    pattern: DepthPattern,
    custom: bool,
    range: Subresources,
    view_layers: u32,
}

/// One open rendering instance and what its draws have declared and resolved.
struct Group {
    cb: vk::CommandBuffer,
    /// The recorder's `recording()` when the instance began: a pooled command buffer keeps its handle from one batch to the next, so the
    /// handle alone does not say the group's commands are in the batch that is open now.
    rec: u64,
    rendering: bool,
    overlay_pass: Option<overlay_trace::Pass>,
    area: super::images::CoverRect,
    targets: Targets,
    colors: Vec<Option<Surface>>,
    color_clears: [Option<super::images::ColorClearJob>; 8],
    replacement_slots: u8,
    color_end: Option<Arc<color_pass::End>>,
    color_diagnostic: bool,
    depth: Option<Surface>,
    depth_draw: Option<DepthDraw>,
    depth_written: Option<vk::ImageAspectFlags>,
    depth_clear: Option<super::images::DepthClearJob>,
    /// By the T# and the form it is read in (`ImageUses::key_form`: the one-layer 2D array of a 2D T#, or its own view): a draw that reads one T# in
    /// both forms has a view of each of the one image (the two views are told apart in the bindless table by `bindless::Purpose::array_of`).
    textures: Vec<(([u32; 8], ViewForm), Surface)>,
    /// Private depth views used for compares. They have no guest bindless key.
    compare_copies: Vec<vk::ImageView>,
    /// The `textures` that are the depth target's own image, read while the plane they sample is read-only.
    depth_read: Vec<[u32; 8]>,
    /// The planes of the depth target those textures sample.
    depth_sampled: vk::ImageAspectFlags,
    /// The T#s whose texture in `textures` is a copy of a plane of the depth target taken before the group's first draw (`own_plane`): a later
    /// draw that samples one begins its own group, since the draws before it may have written the plane.
    copied: Vec<[u32; 8]>,
    /// How the depth and stencil attachment is held, from the planes sampled and the planes the group's first draw writes.
    form: DepthForm,
    /// The plane a copy draw of the group reads (`dbcopy`): the group's depth form holds it read-only.
    copy: Option<dbcopy::CopyPlane>,
    /// The T#s the pixel stage stores to, resolved for writing.
    storage: Vec<(([u32; 8], ViewForm), Surface)>,
    /// The images a texture of the draw samples on cells (levels, layers) that no colour attachment or storage view of the draw writes
    /// (`sampled_meets_written`): such an image is in GENERAL for the instance, the layout Vulkan allows both a sampled and an attached use in
    /// (the sampled view is in GENERAL, the attachment's `imageLayout` is GENERAL: `ImageIntent::ColorAttachment::general`).
    shared: Vec<vk::Image>,
    /// The images among `shared` whose cell a texture or storage view of the draws reads where a colour attachment of the instance writes it (the
    /// attachment feedback loop, `bind_texture`): the attachment has the loop enabled (`PassViews::feedback`) and the draws of the instance that
    /// read the cell set `vkCmdSetAttachmentFeedbackLoopEnableEXT`. Empty on a device without the loop (the draw is refused instead).
    feedback: Vec<vk::Image>,
    /// A plane the instance's first draw writes is sampled on other levels or layers than it renders into (`depth_general_route`): the depth image is
    /// held in GENERAL for the instance (`DepthForm::General`), replacing the pre-draw plane copy for that read.
    depth_general: bool,
    /// The device enables the loop by the layout alone (`Capabilities::feedback_loop_optimal`): an image of `feedback`, and the depth image when `depth_loop`
    /// is not empty, is held in ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT for the instance, every sampled view of it in that layout (`Group::held_layout`).
    loop_optimal: bool,
    /// The planes of the depth image the draws of the instance read on the cell the attachment renders into while the draw writes them (the depth feedback
    /// loop, `depth_loop_route`): empty, DEPTH, STENCIL or both. The depth attachment has the loop enabled (`PassViews::depth_feedback`).
    depth_loop: vk::ImageAspectFlags,
    /// The T#s of the textures that are such a read: a later draw that reads one begins an instance of its own, so the barrier before it orders
    /// every earlier draw's write to the cell (Vulkan leaves the overlap of draws of one instance a race, Render Pass, feedback loops).
    feedback_t: Vec<[u32; 8]>,
    /// By the S# words, what the stage's instructions do with it, and whether it is the depth-compare variant.
    samplers: Vec<((([u32; 4], crate::gpu::native_pass::rres_sampler::SampleUses), bool), vk::Sampler)>,
    buffers: Vec<((u64, u64), BufRef)>,
    declared: Vec<UseKey>,
    /// The T#s of image table entries that could not be bound, and why: their entries hold the null slot.
    table_failed: Vec<([u32; 8], &'static str)>,
    /// The index buffer bound inside this instance: (buffer, offset, type).
    index: Option<(BufRef, vk::IndexType)>,
    /// The attachment-to-Location map last recorded in this instance (None: the identity one a rendering begins with).
    locations: Option<Vec<u32>>,
    /// The image uses (textures, storage views, targets) the group's resolve asked the image store to serve: a draw that would join the
    /// group asks the store whether a write since left one of them owed (`ImageStore::refill_owed`).
    refill: Vec<RefillUse>,
    /// The scratch depth/stencil view the instance about to open (or open) renders into instead of the depth surface's own (covdbz6, `draw/prtscratch.rs`): set
    /// for the span of one draw. A group in such an instance is never joined.
    depth_scratch: Option<vk::ImageView>,
    /// The shading rate attachment of the instance, built from the depth surface's HTILE when the group's first draw combines it
    /// (`PA_CL_VRS_CNTL.HTILE_RATE_COMBINER_MODE` not PASSTHRU, covdbz4), and whether the group was asked for one (a draw that needs the
    /// attachment joins only a group that was; one the build failed for shades every such draw at the HTILE rate 1x1, `vrs_htile_rate_full`).
    vrs: Option<super::images::RateAttachment>,
    vrs_tried: bool,
    /// The fault window of the open rendering instance (covdbz5): the rectangles of the depth (`false`) or stencil (`true`) plane that hold the value one
    /// now, as the draws asked them (clipped to the render area). Empty whenever no instance is open: the device clears them back before it ends one.
    window: Vec<(bool, [u32; 4])>,
}

impl Group {
    /// The layout this instance holds `image` in when a texture or storage view of it is read beside an attachment (`Group::shared`): None when the image is
    /// not shared; GENERAL, or ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT for an image whose attachment has the loop enabled on a device that enables it by the
    /// layout (`Group::loop_optimal`). One layout per image: the barrier, the attachment info and every descriptor of the instance name this one.
    fn held_layout(&self, image: vk::Image) -> Option<vk::ImageLayout> {
        if !self.shared.contains(&image) {
            return None;
        }
        let looped = self.feedback.contains(&image) || (!self.depth_loop.is_empty() && self.depth.is_some_and(|d| d.image == image));
        Some(if self.loop_optimal && looped { vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT } else { vk::ImageLayout::GENERAL })
    }

    /// The images of `feedback` that are held in the feedback loop layout (empty on the GENERAL route).
    fn looped_images(&self) -> &[vk::Image] {
        if self.loop_optimal { &self.feedback } else { &[] }
    }

    /// `vkCmdSetAttachmentFeedbackLoopEnableEXT`'s mask for the draws of this instance: COLOR when a colour attachment is fed back, and the planes of the
    /// depth attachment that are (Vulkan: "only attachments with the aspects specified in aspectMask can be accessed as non-attachments by subsequent drawing
    /// commands"; the mask must include every aspect that needs the loop).
    fn feedback_aspects(&self) -> vk::ImageAspectFlags {
        let color = if self.feedback.is_empty() { vk::ImageAspectFlags::empty() } else { vk::ImageAspectFlags::COLOR };
        color | self.depth_loop
    }
}

/// The draw consumer.
pub struct DrawLane<C: allwhy::Census = super::images::NoDiag, P: PicturePolicy = PicturesOff, W: allwhy::what_if::Policy = allwhy::what_if::Off> {
    picture_policy: std::marker::PhantomData<(P, W)>,
    census: C::Rows,
    indirect_trace: Option<Box<indirect_trace::Trace>>,
    overlay_trace: Option<Arc<overlay_trace::Trace>>,
    dev: Box<dyn DrawDevice>,
    stages: Box<dyn Stages>,
    group: Option<Group>,
    /// Native host lanes publish resource versions. Replay lanes use their
    /// existing saved-frame writer book.
    publish_writes: bool,
    /// The refusal names of registers the next `draw_with` runs carried (G487, owner G488 unit FW2): the draw's stream left them unproven, no
    /// record stated them, and the call carries, so they were proven as the register file holds them (`drawlayer::answer`). `draw_with` notes
    /// each as the taint `register_carried:<NAME>` right after it begins the command's taint book, and empties this.
    carried_regs: Vec<&'static str>,
    draw_writes: color_pass::DrawWrites,
    clear_writes: color_pass::DrawWrites,
    /// The state last recorded, and the command buffer it was recorded into.
    last: Option<(vk::CommandBuffer, EmitState)>,
    /// The scratch depth images of the PRT fault round trip the recorder already holds a sample-locations history for (covdbz7 R4, `draw/prtscratch.rs`).
    scratch_seen: Vec<vk::Image>,
    #[cfg(feature = "loop-watchdog")]
    wd: WatchdogBook,
    /// The T#s of the images the last prepared draw's stages store to (a refused draw names them to the image store:
    /// `ImageStore::refused_write_levels`, by the levels and layers each T# reaches).
    stored: Vec<[u32; 8]>,
    /// The start holes already named in this frame (surface, name): a surface's holes are named once.
    named: BTreeSet<(u64, String)>,
    /// What this frame's recorded draws wrote without reading (see `reads::Wrote`).
    wrote: reads::Wrote,
    /// The command buffer the bindless set was last bound in (a command buffer's bindings are undefined when it begins again).
    bindless_in: Option<vk::CommandBuffer>,
    /// The (command buffer, recording) the state above belongs to: another one forgets it (`draw_checked`).
    at_rec: Option<(vk::CommandBuffer, u64)>,
    /// The vertex input the last draw set in its command buffer (`vtxin`).
    vin: Option<(vk::CommandBuffer, super::vtxin::VertexInput)>,
    /// `--run-all`: the stand-ins this draw took (`instance_slot_from_packet`, `stage_stand_ins`); they taint it when it is recorded.
    stood: Vec<taint::StandIn>,
    /// This frame's draws that did not join the open group only because a use of it owed a refill (the group ended before the copy).
    refill_breaks: u64,
    /// The tessellation draws' objects, ring flag and the step of the draw being recorded (`tess::TessLane`): idle for every other draw.
    tess: tess::TessLane,
}

/// `DrawLane::pause_group` over the two fields it needs, so a sink that holds both can pause the group (`tess::LaneSink`).
fn pause_group_of(dev: &mut dyn DrawDevice, group: &mut Option<Group>) -> bool {
    if let Some(g) = group.as_mut().filter(|g| g.rendering) {
        dev.end_tracked_rendering(g.cb, g.color_end.take().as_ref());
        if let Some(pass) = g.overlay_pass.take() {
            pass.end("pause");
        }
        g.rendering = false;
        g.window.clear();
        return true;
    }
    false
}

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

#[derive(Default)]
pub(crate) struct DrawReceiptProgress {
    form: Option<Arc<GraphicsProgram>>,
    form_stopped: bool,
    bound: bool,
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

/// What a draw that went through names beside its verdict: proof holes and observations.
#[derive(Default)]
struct Drawn {
    notes: Vec<&'static str>,
    area: Option<Area>,
}

/// Replay has its own writer book. Live acceptance must reach the recorder.
/// A live acceptance is counted by its reason (`no_draw_reasons`, owner G488): the status says why an accepted draw recorded no call.
fn accept_no_draw(cx: &mut Ctx<'_>, at: At, proof: super::resource::NoDraw) -> Result<(), &'static str> {
    proof.validate(at)?;
    if cx.unrun.is_live() {
        cx.io.rec.write_claims()?.no_draw(at, proof)?;
        no_draw_reasons::note_live(proof);
    }
    Ok(())
}

/// Why an accepted draw recorded no call (owner G488, row R20 of the live list). One relaxed atomic per reason, always on: it costs one
/// `fetch_add` on a draw that records nothing, and nothing on any other draw. The status prints them (`live.rs`, `refusal_census_rows`), so a
/// run can tell inert draws (HTILE-only, zero counts) from a draw whose scissor or count was decoded wrong.
pub(crate) mod no_draw_reasons {
    use super::super::resource::NoDraw;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    /// The reasons, in `index` order. A `ZeroCount` is split by which count was zero (`elements` first when both are).
    pub(crate) const NAMES: [&str; 6] = ["zero_elements", "zero_instances", "empty_scissor", "inert_stages", "inert_code", "resolve"];

    /// The slot of a proof's reason in `NAMES`.
    pub(crate) fn index(proof: NoDraw) -> usize {
        match proof {
            NoDraw::ZeroCount { elements: 0, .. } => 0,
            NoDraw::ZeroCount { .. } => 1,
            NoDraw::EmptyScissor { .. } => 2,
            NoDraw::InertStages => 3,
            NoDraw::InertCode => 4,
            NoDraw::Resolve { .. } => 5,
        }
    }

    pub(crate) struct Counts([AtomicU64; NAMES.len()]);

    impl Counts {
        pub(crate) const fn new() -> Self {
            Self([const { AtomicU64::new(0) }; NAMES.len()])
        }

        pub(crate) fn note(&self, proof: NoDraw) {
            self.0[index(proof)].fetch_add(1, Relaxed);
        }

        /// `NFRAME LIVE no_draw total=<n> zero_elements=<n> zero_instances=<n> empty_scissor=<n> inert_stages=<n> inert_code=<n> resolve=<n>`,
        /// None while no draw was accepted without a call.
        pub(crate) fn row(&self) -> Option<String> {
            let counts: Vec<u64> = self.0.iter().map(|n| n.load(Relaxed)).collect();
            let total = counts.iter().fold(0u64, |sum, n| sum.saturating_add(*n));
            if total == 0 {
                return None;
            }
            let mut row = format!("NFRAME LIVE no_draw total={total}");
            for (name, n) in NAMES.iter().zip(&counts) {
                row.push_str(&format!(" {name}={n}"));
            }
            Some(row)
        }
    }

    /// The process's live acceptances.
    static LIVE: Counts = Counts::new();

    /// A live draw was accepted with this proof and records no call.
    pub(crate) fn note_live(proof: NoDraw) {
        LIVE.note(proof);
    }

    /// The status row of the process (`Counts::row`).
    pub(crate) fn row() -> Option<String> {
        LIVE.row()
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Every `NoDraw` form lands in its own slot, a zero element count wins over a zero instance count, and the row names each.
        #[test]
        fn no_draw_reasons_count_each_form_in_its_own_slot_and_print_one_row() {
            let counts = Counts::new();
            assert_eq!(counts.row(), None, "nothing accepted: no row");
            let at = crate::gpu::native_frame::compute::At { queue: 0, submit: 0, packet: 0, seq: 0 };
            let op = crate::gpu::native_frame::resource::Operation {
                at,
                batch: crate::gpu::native_frame::resource::Batch { timeline: crate::gpu::native_frame::resource::Timeline::Queue(0), value: 1 },
                recording: 0,
                ordinal: 0,
            };
            let proofs = [
                NoDraw::ZeroCount { elements: 0, instances: 4 },
                NoDraw::ZeroCount { elements: 0, instances: 0 },
                NoDraw::ZeroCount { elements: 3, instances: 0 },
                NoDraw::EmptyScissor { clipped: (5, 5, 5, 9) },
                NoDraw::InertStages,
                NoDraw::InertStages,
                NoDraw::InertStages,
                NoDraw::InertCode,
                NoDraw::Resolve { op },
            ];
            for proof in proofs {
                counts.note(proof);
            }
            assert_eq!(
                counts.row().as_deref(),
                Some("NFRAME LIVE no_draw total=9 zero_elements=2 zero_instances=1 empty_scissor=1 inert_stages=3 inert_code=1 resolve=1")
            );
            // Each named slot is the one `index` gives.
            for (slot, name) in NAMES.iter().enumerate() {
                let one = Counts::new();
                let proof = match slot {
                    0 => NoDraw::ZeroCount { elements: 0, instances: 1 },
                    1 => NoDraw::ZeroCount { elements: 1, instances: 0 },
                    2 => NoDraw::EmptyScissor { clipped: (0, 0, 0, 0) },
                    3 => NoDraw::InertStages,
                    4 => NoDraw::InertCode,
                    _ => NoDraw::Resolve { op },
                };
                one.note(proof);
                assert_eq!(index(proof), slot, "{name}");
                assert!(one.row().unwrap().contains(&format!(" {name}=1")), "{name}");
            }
        }

        /// Must change nothing: counting never decides a verdict (`note` takes the proof by value and returns nothing), and the process
        /// counter starts empty in a process that accepted nothing live.
        #[test]
        fn no_draw_reasons_the_status_row_is_absent_until_a_live_draw_is_accepted() {
            let counts = Counts::new();
            assert!(counts.row().is_none());
            counts.note(NoDraw::InertCode);
            assert!(counts.row().unwrap().starts_with("NFRAME LIVE no_draw total=1 "));
        }
    }
}

#[derive(Clone, Copy)]
struct DrawWriteInputs<'a> {
    scissor: reads::Rect,
    select: ColorSelect,
    facts: &'a DsFacts,
    pair: &'a StagePair,
    rasterizer_discard: bool,
    color_outputs: u8,
}

fn color_outputs(state: &EmitState, exports: u32, locations: Option<&[u32]>, count: usize) -> u8 {
    state.colors[..count].iter().enumerate().fold(0, |mask, (slot, color)| {
        if exports & (1 << slot) != 0 && !color.write_mask.is_empty()
            && locations.is_none_or(|map| map.get(slot).is_some_and(|&loc| loc != u32::MAX))
        {
            mask | (1 << slot)
        } else {
            mask
        }
    })
}

#[cfg(test)]
fn draw_lookup_proof(
    consumer: super::resource::Operation, required: usize,
    ticket: super::resource::LookupTicket, result: &super::resource::LookupResult,
) -> Result<super::resource::BindingProof, &'static str> {
    use super::resource::BindingProof;
    if usize::try_from(ticket.required).ok() != Some(required) {
        return Err("lookup_incomplete");
    }
    let proof = BindingProof::Dynamic(ticket);
    proof.permit(Some(result))?.check(consumer)?;
    Ok(proof)
}

enum ShaderStoreWrite {
    Image(color_pass::Read),
    Buffer(GuestRange, BufRef),
}

fn shader_stores(
    group: &Group, pair: &StagePair, rasterizer_discard: bool,
    mut visit: impl FnMut(u32, ShaderStoreWrite, bool) -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    let stages = [Some(&pair.vertex), pair.pixel.as_ref().filter(|_| !rasterizer_discard)];
    let mut output = 10u32;
    for io in stages.into_iter().flatten() {
        for (index, _) in io.written.iter().enumerate().filter(|&(_, wrote)| *wrote) {
            let destination = match io.resources.get(index) {
                Some(Resolved::Image(_)) => {
                    let raw = io.storage_texture(index)?;
                    let (_, surface) = group.storage.iter().find(|(key, _)| *key == (raw, io.image_uses_of(index).key_form()))
                        .ok_or(refusal::BINDING_MISMATCH)?;
                    (!surface.is_null()).then(|| ShaderStoreWrite::Image(color_pass::Read {
                        surface: *surface, level: reads::image_levels(&Tsharp::decode(&raw), None).0,
                        layers: super::images::texture_layers(&raw), samples: 1,
                    }))
                }
                Some(Resolved::Buffer(_) | Resolved::Global(..)) => {
                    let (bytes, _, _) = io.buffer(index)?;
                    if bytes.len == 0 {
                        None
                    } else {
                        let &(_, buffer) = group.buffers.iter().find(|(key, _)| *key == (bytes.base, bytes.len))
                            .ok_or(refusal::BINDING_MISMATCH)?;
                        (!is_null_buffer(&buffer)).then_some(ShaderStoreWrite::Buffer(bytes, buffer))
                    }
                }
                _ => return Err("draw_storage_destination_unproven"),
            };
            if let Some(destination) = destination {
                visit(output, destination, io.is_read(index))?;
            }
            output = output.checked_add(1).ok_or("draw_write_outputs_overflow")?;
        }
    }
    Ok(())
}

fn reserve_draw_writes(
    writes: &mut color_pass::DrawWrites, cx: &mut Ctx<'_>, group: &Group, at: At,
    area: super::images::CoverRect, end: Option<&color_pass::End>, inputs: DrawWriteInputs<'_>,
) -> Result<(), &'static str> {
    use super::{images::Must, resource::{Content, Coverage, Region, Resource, WriteDeclaration}};

    let DrawWriteInputs { scissor, select, facts, pair, rasterizer_discard, color_outputs } = inputs;
    if end.is_some_and(|end| end.rgb_image.is_some()) {
        return Ok(());
    }
    let op = cx.io.rec.write_claims()?.operation(at, 1)?;
    let cb = group.cb;
    let targets = &group.targets;
    if !rasterizer_discard && let Some(area) = color_cover::intersection(rect_to_taint(scissor), area) {
        let layers = targets.layered.unwrap_or(1);
        for (slot, surface) in group.colors.iter().copied().enumerate() {
            let (Some(surface), Some(target)) = (surface, targets.colors[slot]) else { continue };
            if color_outputs & (1 << slot) == 0 || !color_enabled(select.mask(slot), target.swz, &surface) {
                continue;
            }
            let read = color_pass::Read { surface, level: target.mip, layers: (target.first_layer(), target.layers_of(layers)), samples: targets.raster.samples };
            let overwrite = end.map_or(Must::Nothing, |end| end.first_cover(at, &read));
            writes.image(cx, cb, op, slot as u32, Use::Color, read, Some(area), overwrite, Content::Native)?;
            if end.is_some_and(|end| end.first == at) && read.level == 0 && read.layers == (0, 1) && read.samples == 1
                && let Some(range) = cx.images.live_view_layer(surface, 0, read.layers)
            {
                cx.io.rec.reserve_color(cb, surface, range);
            }
        }
        if let (Some(surface), Some(depth)) = (group.depth, targets.depth) {
            for (plane, write) in [(vk::ImageAspectFlags::DEPTH, facts.z_write || facts.clear_z), (vk::ImageAspectFlags::STENCIL, facts.s_write || facts.clear_s)] {
                if !write {
                    continue;
                }
                let read = color_pass::Read { surface: Surface { aspect: plane, ..surface }, level: depth.mip,
                    layers: (depth.slices.0, layers), samples: targets.raster.samples };
                writes.image(cx, cb, op, if plane == vk::ImageAspectFlags::DEPTH { 8 } else { 9 },
                    Use::Depth { write: true }, read, Some(area), Must::Nothing, Content::Native)?;
            }
        }
    }
    // Shader writes are independent of the raster rectangle. Reserve every
    // bound destination and preserve its actual old-contents dependency.
    shader_stores(group, pair, rasterizer_discard, |output, destination, read_old| {
        match destination {
            ShaderStoreWrite::Image(read) => {
                // Resource access alone does not prove coordinates or coverage.
                // The declaration also preserves any texels the shader may leave untouched.
                writes.image_access(cx, cb, op, output, Use::Write, read, None, Must::Nothing, Content::Native, read_old)
            }
            ShaderStoreWrite::Buffer(bytes, buffer) => {
                let region = Region { resource: Resource::Buffer(buffer), bytes, rect: None, z: None, samples: None };
                writes.reserve(cx, cb, WriteDeclaration { op, output, usage: Use::Write,
                    reach: region, load: reads::storage_load(read_old), overwrite: Coverage::None }, Content::Plain)
            }
        }
    })
}

/// A guest range and where it lies on the device.
#[derive(Clone, Copy, Debug)]
struct Place {
    range: GuestRange,
    buf: BufRef,
}

/// The CPU view of a live position fetch whose binding is already prepared for this draw.
struct BoundCoverBytes<'a> {
    bytes: coverproof::SaveBytes<'a>,
    buffers: &'a [((u64, u64), BufRef)],
}

impl coverproof::FetchMem for BoundCoverBytes<'_> {
    fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), &'static str> {
        let range = GuestRange { base: addr, len: out.len() as u64 };
        let end = addr.checked_add(range.len).ok_or(coverproof::name::VS_LOAD)?;
        // Locate checks the live mapping and pending CP effects. The slice must still
        // refer to the same buffer and offset that the draw bound.
        let current = self.bytes.arena.locate(range).map_err(|_| coverproof::name::VS_LOAD)?;
        if !self.buffers.iter().any(|&((base, len), bound)| {
            base <= addr && base.checked_add(len).is_some_and(|limit| limit >= end)
                && !is_null_buffer(&bound) && bound.buffer == current.buffer
                && current.len == range.len
                && bound.offset.checked_add(addr - base) == Some(current.offset)
        }) {
            return Err(coverproof::name::VS_LOAD);
        }
        coverproof::FetchMem::read(&self.bytes, addr, out)
    }
}

/// The mesh form's launch of a geometry draw (`Draw::mesh_launch`): the words after the stage's user words, and the groups and instances launched.
struct MeshLaunch {
    words: [u32; rdna::translate::meshgs::WORDS as usize],
    groups: u32,
    instances: u32,
}

/// What `draw_checked` recorded for a draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Recorded {
    /// Nothing of the draw is inside its scissor and no call was recorded. The flag: its vertex stage may store (not proven quiet), so those
    /// stores are booked as not run and counted (owner G487: a draw is never skipped for a proof it lacks). Only a clear draw gets here with it
    /// set: any other draw whose vertex stage may store is drawn with the rasterizer discarded.
    EmptyScissor(super::images::CoverRect, bool),
    Drawn { split: bool, color_suppressed: bool },
}

/// What one draw issues, with its ranges already placed.
enum Issue {
    /// DRAW_INDEX_AUTO: this many vertices.
    Auto(u32),
    /// DRAW_INDEX_OFFSET_2: `count` indices starting at the placed index range. `ids`: the placed ids table of a private multi-instanced
    /// draw whose vertex program reads the instance id (one dword per instance, `CommandCtx::num_instances` of them): the instances are
    /// drawn one by one by an indirect draw whose records the args job makes from it (`rdna::kernels::ARGS_FORM_IDS`).
    /// `rewrite`: the range is made into the 32-bit index range the draw binds (a custom reset index, a line loop: `indexform`).
    Indexed { ty: vk::IndexType, index: Place, count: u32, ids: Option<Place>, rewrite: Option<IndexRewrite> },
    /// The indirect forms: `count` argument records `stride` bytes apart; an indexed one also fetches its indices.
    /// `count_word`: the count the packet reads from memory (COUNT_INDIRECT_ENABLE; `count` is then the most it may be).
    /// `rewrite`: as for `Indexed`, over the whole bound index range.
    Indirect { indexed: bool, args: Place, count: u32, stride: u32, index: Option<(vk::IndexType, Place)>, start_loc: u32, count_word: Option<Place>, rewrite: Option<IndexRewrite> },
    /// DRAW_INDEX_AUTO of a line loop: `count` vertices drawn as an indexed draw over the indices the device generates (`rewrite`, `indexform::auto_plan`):
    /// 0 .. count-1 and 0 again, with the draw's vertex offset (GE_INDX_OFFSET) as the vertex number the hardware counts from.
    Generated { count: u32, rewrite: IndexRewrite },
}

fn guarded_draw_args(
    issue: &Issue, instances: u32, first_instance: u32, vertex_offset: i32,
) -> Result<resolve::validation::GuardArgs, &'static str> {
    use resolve::validation::GuardArgs;
    match issue {
        Issue::Auto(vertices) => Ok(GuardArgs::Draw([*vertices, instances, vertex_offset as u32, first_instance])),
        Issue::Indexed { count, ids: None, rewrite: None, .. } =>
            Ok(GuardArgs::DrawIndexed([*count, instances, 0, vertex_offset as u32, first_instance])),
        _ => Err("draw_lookup_launch_unproved"),
    }
}

/// The image-history pin of one published view for a guarded draw (the pin is the same whether the draw's own descriptors bind the view or
/// only the table publishes it): the view's image at the version the table entry was published against. Under carry (G487) a region whose
/// history answers with a proof name is a reason the draw is tainted (with its roots) and the draw goes on; the table's own version check is
/// asked only when every region pinned. Returns whether a region came back carried.
fn pin_guard_view(
    cx: &mut Ctx<'_>, consumer: super::resource::Operation, surface: Surface, span: super::issue::seam::Span,
    source: super::resource::VersionId,
) -> Result<bool, &'static str> {
    if cx.unrun.carry() {
        let mut carried: Vec<(GuestRange, &'static str)> = Vec::new();
        let pinned = resolve::pin_selected_images_carrying(cx.io.arena, cx.images, consumer,
            std::iter::once(resolve::ImageInput { surface, span, depth_compare: false, expected: None }),
            Some(&mut |images: &mut dyn super::issue::seam::ImageStore| images.map_work(&mut cx.io)),
            &mut |region: super::resource::Region, why: &'static str| carried.push((region.bytes, why)))?;
        if carried.is_empty() {
            if !pinned.versions.contains(&source) { return Err("lookup_table_image_version_changed"); }
            return Ok(false);
        }
        for (bytes, why) in carried {
            let roots = cx.unrun.roots_or_unknown(bytes);
            cx.unrun.taint_note(why, bytes.base, &roots);
        }
        return Ok(true);
    }
    let pinned = resolve::pin_selected_images_applying(cx.io.arena, cx.images, consumer,
        std::iter::once(resolve::ImageInput { surface, span, depth_compare: false, expected: None }),
        Some(&mut |images: &mut dyn super::issue::seam::ImageStore| images.map_work(&mut cx.io)))?;
    if !pinned.versions.contains(&source) { return Err("lookup_table_image_version_changed"); }
    Ok(false)
}

/// The table choices of a guarded draw (R26, G487): a descriptor the GPU wrote can name any view or sampler the bindless table has published,
/// so the choices of each image or sampler job are every published key it can read (`Table::published_keys` and
/// `resolve::validation::plan_published_tables`), not only the views the draw's own CPU-decoded descriptors bound (those lead and are
/// never left out).
///
/// Native form: the table's key buffer is resident on the device and updated incrementally as keys publish and retire
/// (`Table::flush_keys`); a draw that can pin every key the device could select has the resolver read that buffer in place
/// (`DrawLookupTables::resident`), so nothing is built or uploaded per draw. The engine cannot learn before the draw runs which view the
/// GPU lookup selects, so every chosen view's image is pinned at the version its entry was published against (`pin_guard_view`): pin by
/// version, with the counts in `bindless::GUARD_*`.
///
/// A published key the device could select but this draw cannot take is left out of the choices and so cannot stay hidden in a resident
/// buffer: a version not yet ordered before the draw (`ready`), a view whose image cannot be pinned (no held surface at its base, another
/// image there now, or the pin refuses), and a view of one of the draw's own colour targets (the draw never samples what it draws to). For
/// such a draw the keys are projected into the resolver's job area for the draw as before (`resident` false), now over every choice
/// instead of a capped few, so the device misses them exactly as it did. Only a draw's own bound key that cannot be pinned fails the draw.
///
/// Cost, per guarded draw (a draw with an image or sampler job whose descriptor the GPU wrote): K = published keys of the asked purposes
/// (`IMAGE_PURPOSES`, `Sampler`): one pass over the registry and the view map, one probe of the CPU key table for each, a `ready` check for each,
/// a pass over K for each image or sampler job (`plan_published_tables`), one map of the job's choices (`selection_copies_with`), one
/// pin of the key table entries of each choice for the resolver and for the consumer (`prepare_resident_lookup`, `guard_bindings`), and one
/// image-history pin for each distinct (view, source version) among the choices. No Vulkan call, no upload and no CPU read of GPU memory
/// for a resident draw; a projected draw adds the projection (64 bytes for each of up to twice K entries) written into the job area.
fn guarded_draw_tables(
    cx: &mut Ctx<'_>, group: &Group, consumer: super::resource::Operation, jobs: &[Job],
) -> Result<resolve::validation::DrawLookupTables, &'static str> {
    use super::bindless::{self, Key, Purpose};
    use super::issue::seam::Span;
    use super::resource::{Access, Dependency, VersionId};
    use resolve::validation::plan_published_tables;
    use std::sync::atomic::Ordering::Relaxed;

    let has_image_job = jobs.iter().any(|job| job.kind == resolve::Kind::Image);
    let has_sampler_job = jobs.iter().any(|job| job.kind == resolve::Kind::Sampler);
    if !has_image_job && !has_sampler_job {
        return Ok(resolve::validation::DrawLookupTables::default());
    }
    let arena = cx.io.arena;
    let order = arena.queue_order()?;

    // The keys the draw's own descriptors bind, with the surface, span and history source each is pinned by.
    let mut bound: Vec<Key> = Vec::new();
    let mut bound_pins: Vec<(Key, Surface, Span, VersionId)> = Vec::new();
    let mut published = {
        let mut table = bindless::table().map_err(|_| "lookup_table_unavailable")?;
        if has_image_job {
            let views = table.published_views();
            for &((words, _), surface) in &group.textures {
                if surface.is_null() || group.colors.iter().flatten().any(|color| color.image == surface.image) {
                    continue;
                }
                let Some(view) = bindless::view_info(surface.view) else { continue };
                let (lo, hi) = view.levels;
                let (first, count) = if view.volume { (0, 1) } else { view.layers };
                let span = Span { base: surface.base, lo, hi, first, count };
                for purpose in [Purpose::SampledReadOnly, Purpose::Sampled, Purpose::DepthRead] {
                    let key = Key::tsharp(&words, purpose);
                    let Some(version) = table.current_version(key) else { continue };
                    let Some(value) = table.key_value(&key) else { continue };
                    let Some(source) = table.view_source(key, version) else { continue };
                    if !views.get(&(value.binding, value.index)).is_some_and(|published| {
                        published.view == surface.view && published.image == surface.image && published.layout_ok
                    }) {
                        continue;
                    }
                    bound.push(key);
                    bound_pins.push((key, surface, span, source));
                }
            }
        }
        if has_sampler_job {
            for &(((words, uses), compare), sampler) in &group.samplers {
                if compare { continue; }
                let key = Key::ssharp_full(&words, false, uses.border_dst_sel, uses.perf_mod, uses.border_table, uses.lod_floor);
                let Some(version) = table.current_version(key) else { continue };
                let Some(value) = table.sampler_pair(key, version).map(|pair| pair.ordinary) else { continue };
                if table.key_value(&key) != Some(value)
                    || table.slot_of_sampler(sampler).is_none_or(|slot| (slot.binding, slot.index) != (value.binding, value.index))
                {
                    continue;
                }
                bound.push(key);
            }
        }
        table.published_keys(has_image_job, has_sampler_job, &bound, bindless::GUARD_KEY_UNCAPPED)
    };

    // Keys the device could select (they hold a layout the image is in) that this draw cannot take as a choice: a view of the colour image
    // it draws to, and a version it is not ordered after.
    let targets: Vec<vk::Image> = group.colors.iter().flatten().map(|color| color.image).collect();
    let access = Access::Gpu { op: consumer, usage: Use::Read };
    let mut hidden = bindless::retain_choosable(&mut published, &targets,
        &mut |version| matches!(version.dependency(access, order), Ok(Dependency::Ready)));

    // The choices from every key left; then the views they name are pinned, and a key that cannot be pinned is removed and the choices
    // are made again (a bound key's failure stays the draw's own error).
    let mut pinned: std::collections::HashMap<(vk::ImageView, VersionId), bool> = std::collections::HashMap::new();
    let mut planned = loop {
        let planned = {
            let mut table = bindless::table().map_err(|_| "lookup_table_unavailable")?;
            plan_published_tables(jobs, &published, &mut |_| true, &mut |key: &Key| table.key_value(key))?
        };
        let chosen: std::collections::HashSet<Key> = planned.entries.iter().map(|&(key, _)| key).collect();
        let mut removed: Vec<Key> = Vec::new();
        for entry in published.keys.iter().filter(|entry| chosen.contains(&entry.key)) {
            let (Some((view, info)), Some(source)) = (entry.view, entry.source) else { continue };
            if pinned.get(&(view, source)) == Some(&true) {
                continue;
            }
            let attempt = if entry.bound {
                match bound_pins.iter().find(|(key, ..)| *key == entry.key) {
                    Some(&(_, surface, span, source)) => pin_guard_view(cx, consumer, surface, span, source),
                    None => Err("lookup_table_selection_unproven"),
                }
            } else {
                match (cx.images.held(info.base), entry.span()) {
                    (Some(mut surface), Some(span)) if surface.image == info.image && !surface.is_null() => {
                        surface.view = view;
                        pin_guard_view(cx, consumer, surface, span, source)
                    }
                    _ => Err("lookup_table_image_version_changed"),
                }
            };
            match attempt {
                Ok(carried) => {
                    bindless::GUARD_VIEW_PINS.fetch_add(1, Relaxed);
                    if carried { bindless::GUARD_VIEW_CARRIED.fetch_add(1, Relaxed); }
                    pinned.insert((view, source), true);
                }
                Err(why) if entry.bound => return Err(why),
                Err(_) => {
                    removed.push(entry.key);
                    pinned.insert((view, source), false);
                }
            }
        }
        if removed.is_empty() {
            break planned;
        }
        hidden += removed.len();
        published.keys.retain(|entry| !removed.contains(&entry.key));
    };

    let resident = hidden == 0 && bindless::table().map_err(|_| "lookup_table_unavailable")?.resident_key_table().is_some();
    planned.resident = resident;
    bindless::GUARD_CHOSEN_KEYS.fetch_add(planned.entries.len() as u64, Relaxed);
    bindless::GUARD_HIDDEN_KEYS.fetch_add(hidden as u64, Relaxed);
    if resident {
        bindless::GUARD_RESIDENT_DRAWS.fetch_add(1, Relaxed);
    } else {
        bindless::GUARD_PROJECTED_DRAWS.fetch_add(1, Relaxed);
    }
    Ok(planned)
}

/// ALIAS-09-tiled: whether an inert in-place decompress draw covers every texel of its depth target (the same proof as a depth overwrite, `cover_of`,
/// from the draw's own recorded state: scissor, viewport and the primitives read from the vertex data it binds through `SaveBytes`); then the target's
/// first layer is decompressed (`ImageStore::stencil_decompressed`). The name of what is not proven otherwise. Cost: one decode of the state and at most
/// six vertex evaluations, for a draw with the bit set over a tracked plane only.
fn decompress_cover(cx: &mut Ctx<'_>, regs: &Regs, pair: &StagePair, issue: &Issue, instances: u32, sel: ColorSelect) -> Result<(), &'static str> {
    let (tgt, facts) = targets::decode(regs, sel)?;
    let state = state_of(regs, &tgt, &facts, sel, false)?;
    // A shader-selected layer or viewport does not prove the first layer's cover from register state.
    if tgt.layered.is_some() || !state.extra.is_empty() {
        return Err(coverproof::name::STATE);
    }
    let area = tgt.area().ok_or(coverproof::name::STATE)?;
    let r = {
        let (arena, images, unrun) = (cx.io.arena, &*cx.images, &cx.unrun);
        let (unrun_has, image_newer) = (|r: GuestRange| unrun.covers(r), |r: GuestRange| images.guest_sync_owed(arena, r));
        let save = coverproof::SaveBytes { arena, unrun: &unrun_has, image_newer: &image_newer };
        cover_of(pair, regs, issue, instances, &state, &tgt, false, Some(&save))?
    };
    if r.0 <= 0 && r.1 <= 0 && r.2 >= i64::from(area.0) && r.3 >= i64::from(area.1) {
        cx.images.stencil_decompressed(regs);
        Ok(())
    } else {
        Err(coverproof::name::PARTIAL)
    }
}

/// The rectangle of its target a draw is proved to cover (`coverproof::must_rect`), or the name of why not. Only an auto
/// draw of at most six vertices is asked: an indexed or an indirect one has no proof, and nothing is guessed from the size of its
/// issue. `split`: a draw made once for each face has the state of one face only. Saved vertex bytes must have current contents.
fn cover_of(pair: &StagePair, regs: &Regs, issue: &Issue, instances: u32, state: &EmitState, tgt: &Targets, split: bool, mem: Option<&dyn coverproof::FetchMem>) -> Result<reads::Rect, &'static str> {
    cover_of_stages(pair, &pair.vertex.cover, pair.pixel.as_ref().map(|p| &p.cover), regs, issue, instances, state, tgt, split, mem)
}

fn cover_of_stages(pair: &StagePair, vertex: &StageCover, pixel: Option<&StageCover>, regs: &Regs, issue: &Issue,
    instances: u32, state: &EmitState, tgt: &Targets, split: bool, mem: Option<&dyn coverproof::FetchMem>,
) -> Result<reads::Rect, &'static str> {
    cover_reach_of_stages(pair, vertex, pixel, regs, issue, instances, state, tgt, split, mem).map(|(rect, _)| rect)
}

/// `cover_of_stages`, and whether the draw covers no pixel outside the rectangle (`coverproof::must_rect_reach`; its interior
/// sample precondition is `overwrite_samples_interior`, checked here).
fn cover_reach_of_stages(pair: &StagePair, vertex: &StageCover, pixel: Option<&StageCover>, regs: &Regs, issue: &Issue,
    instances: u32, state: &EmitState, tgt: &Targets, split: bool, mem: Option<&dyn coverproof::FetchMem>,
) -> Result<(reads::Rect, bool), &'static str> {
    let Issue::Auto(vertices) = issue else { return Err(coverproof::name::DRAW_KIND) };
    if split {
        return Err(coverproof::name::STATE);
    }
    let vs = match vertex {
        StageCover::Vertex(Ok(v)) => v,
        StageCover::Vertex(Err(e)) => return Err(e),
        _ => return Err(coverproof::name::DEFERRED),
    };
    match pixel {
        None | Some(StageCover::Pixel(Ok(_))) => {}
        Some(StageCover::Pixel(Err(e))) => return Err(e),
        Some(_) => return Err(coverproof::name::DEFERRED),
    }
    // Vulkan Fragment Operations, Sample Mask: a fragment shader's SampleMask output can turn off
    // covered samples even when the fixed-function mask is full.
    if pair.pixel.as_ref().is_some_and(|p| p.writes_sample_mask) {
        return Err(coverproof::name::STATE);
    }
    if !overwrite_samples_interior(state) {
        return Err(coverproof::name::SAMPLE_EDGE);
    }
    let area = tgt.area().ok_or(coverproof::name::STATE)?;
    let raster = coverproof::Raster::of(state, area);
    let user = super::stagedecode::vertex_user(regs);
    // DB_SHADER_CONTROL.KILL_ENABLE (bit 6).
    let kill_enable = targets::ctx(regs, 0x2880C) & (1 << 6) != 0;
    let first_vertex = index_offset_of(regs) as u32;
    coverproof::must_rect_reach(&coverproof::Draw { vs, user, first_vertex, vertices: *vertices, instances, raster: &raster, kill_enable, mem })
}

#[inline]
fn depth_coverage<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>,
    prove: impl FnOnce() -> Result<reads::Rect, &'static str>,
) -> Result<reads::Rect, &'static str> {
    // The caller may publish a depth/stencil overwrite only from the
    // rectangle returned by the native raster proof.
    match prove() {
        covered @ Ok(_) => rdna::decide!(P, evaluation, "draw.depth.overwrite_coverage.proved", covered),
        unproved @ Err(_) => rdna::decide!(P, evaluation, "draw.depth.overwrite_coverage.unproved", unproved),
    }
}

#[inline]
fn adopt_depth_coverage<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>,
    prove: impl FnOnce() -> Result<reads::Rect, &'static str>,
) -> Result<reads::Rect, &'static str> {
    let coverage = depth_coverage(evaluation, prove);
    rdna::consume_decision!(P, evaluation, "draw.depth.overwrite_coverage.consume", coverage)
}

#[inline]
fn prove_depth_overwrite<const REPORT: bool>(pair: &StagePair, regs: &Regs, issue: &Issue, instances: u32,
    state: &EmitState, tgt: &Targets, split: bool, mem: &dyn coverproof::FetchMem, mut visit: Option<&mut DrawVisit<'_>>,
) -> Result<reads::Rect, &'static str> {
    use rdna::seal::{Provenance, RowKey};
    let prove = || cover_of(pair, regs, issue, instances, state, tgt, split, Some(mem));
    let proof = if REPORT && let Some(mut evaluation) = visit.as_deref_mut().and_then(|visit| {
        let row = RowKey { family: "wifdraw", owner: "draw.rs::draw_checked",
            check: "draw.depth.overwrite_coverage", part: "8",
            prerequisite: "untainted replay draw and unconditional bound plane write" };
        visit.evaluation(row, "pre_raster_coverage", "must_cover_rectangle",
            Provenance::Premise { missing: "rasterized contents of the forthcoming depth or stencil draw",
                preserved: "actual untainted command, writable plane, vertex program and raster state" },
            0, "native_depth_coverage")
    }) {
        adopt_depth_coverage(&mut evaluation, prove)
    } else {
        adopt_depth_coverage(&mut rdna::seal::Evaluation::off(), prove)
    };
    if REPORT && let Some(visit) = visit {
        visit.result(survey::DEPTH_OVERWRITE, 8, &proof, None);
    }
    proof
}

/// Vulkan Basic Polygon Rasterization guarantees one covered sample on a shared edge,
    /// but “special treatment is given to a sample whose sample location lies on a polygon edge.”
    /// The closed-corner proof needs samples inside their pixel. Check the same decoded
    /// locations the rasterizer is given, including every pixel in a custom sample grid.
fn overwrite_samples_interior(state: &EmitState) -> bool {
    let samples = state.samples.as_raw();
    match state.sample_locations {
        super::msaa::Locations::Standard => matches!(samples, 1 | 2 | 4 | 8),
        super::msaa::Locations::Custom { grid2, packed } => {
            if !matches!(samples, 2 | 4 | 8 | 16) || (grid2 && samples == 16) {
                return false;
            }
            let (locations, count) = super::msaa::vulkan_locations(samples, grid2, &packed);
            locations[..count].iter().all(|p| p.x > 0.0 && p.x < 1.0 && p.y > 0.0 && p.y < 1.0)
        }
    }
}

/// Whether a draw whose colour write mask is `mask` (CB_TARGET_MASK and CB_SHADER_MASK, exported components) writes the target's surface
/// (a target with a component order, `swz` nonzero, stores only the components its order names).
fn color_enabled(mask: u8, swz: u32, surface: &Surface) -> bool {
    mask & super::images::format_table::stored_components(swz, super::images::format_table::target_channels(surface.format)).unwrap_or_else(|| reads::format_channels(surface.format)) != 0
}

/// Records a draw's write of a target: the layers are touched; the proved rectangle (when there is one) is proved of the first layer
/// at level 0 and nothing of the others (`images::cover`: a rectangle is texels of one layer's level).
fn mark_cover(images: &mut dyn super::issue::seam::ImageStore, base: u64, level: u32, layers: (u32, u32), proved: Option<reads::Rect>, ds: Option<vk::ImageAspectFlags>) {
    use super::images::Must;
    let mut mark = |layers, must| {
        if let Some(aspects) = ds {
            images.mark_depth_cover(base, level, layers, aspects, must);
        } else {
            images.mark_written_cover(base, level, level, layers, must);
        }
    };
    match proved {
        Some((x0, y0, x1, y1)) => {
            let rect = (x0.max(0) as u32, y0.max(0) as u32, x1.max(0) as u32, y1.max(0) as u32);
            mark((layers.0, 1), Must::Rect { rect, extent: (0, 0) });
            if layers.1 > 1 {
                mark((layers.0 + 1, layers.1 - 1), Must::Nothing);
            }
        }
        None => mark(layers, Must::Nothing),
    }
}

impl Issue {
    /// The device rewrite of the draw's index range, if it has one.
    fn rewrite(&self) -> Option<&IndexRewrite> {
        match self {
            Issue::Indexed { rewrite, .. } | Issue::Indirect { rewrite, .. } => rewrite.as_ref(),
            Issue::Generated { rewrite, .. } => Some(rewrite),
            Issue::Auto(_) => None,
        }
    }

    fn indexed(&self) -> bool {
        match self {
            // (A generated draw is the game's draw that is not indexed: no restart applies to it.)
            Issue::Auto(_) | Issue::Generated { .. } => false,
            Issue::Indexed { .. } => true,
            Issue::Indirect { indexed, .. } => *indexed,
        }
    }

    /// The ranges the draw reads through its own commands (not through a stage's descriptors).
    fn uses(&self) -> Vec<(UseKey, BufRef, Use)> {
        let index_use = |p: &Place| (UseKey::Index { base: p.range.base, len: p.range.len }, p.buf, Use::Read);
        match self {
            Issue::Auto(_) | Issue::Generated { .. } => Vec::new(),
            Issue::Indexed { index, ids, .. } => {
                let mut v = vec![index_use(index)];
                // The ids table is read by the args job on the device, as an indirect draw's records are.
                if let Some(p) = ids {
                    v.push((UseKey::Args { base: p.range.base, len: p.range.len }, p.buf, Use::Indirect));
                }
                v
            }
            Issue::Indirect { args, index, count_word, .. } => {
                let mut v = vec![(UseKey::Args { base: args.range.base, len: args.range.len }, args.buf, Use::Indirect)];
                if let Some(p) = count_word {
                    v.push((UseKey::Args { base: p.range.base, len: p.range.len }, p.buf, Use::Indirect));
                }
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

// The decision retains which gate selected the branch and its original refusal.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DrawGate {
    InstanceCount,
    IndirectBase,
    RangeShape,
    RangePlacement,
    BufferDescriptor,
    EmptyBuffer,
    ImageTableIndex,
    IndirectRecordSelection,
    Production(&'static str),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DrawBranch {
    Accepted(DrawGate),
    Refused(DrawGate, &'static str),
}

impl DrawBranch {
    pub(super) fn indirect_record_selection(selection: rdna::kernels::SelectedDrawArguments) -> Self {
        use rdna::kernels::DrawArgumentOrdinalBranch::{Enter, Exit};
        let gate = DrawGate::IndirectRecordSelection;
        match selection.branch() {
            Enter => Self::Accepted(gate),
            Exit => Self::Refused(gate, "indirect_no_selected_record"),
        }
    }
}

#[cfg(test)]
impl DrawBranch {
    const INDIRECT_RECORD_PREDICATE: &str = "rdna/kernels.rs::draw_argument_ordinal_selected";

    pub(super) fn predicate(self) -> &'static str {
        let gate = match self {
            Self::Accepted(gate) | Self::Refused(gate, _) => gate,
        };
        match gate {
            DrawGate::InstanceCount => "draw.rs::instance_count_proof",
            DrawGate::IndirectBase => "draw.rs::indirect_base_proof",
            DrawGate::RangeShape => "draw.rs::draw_range_shape",
            DrawGate::RangePlacement => "draw.rs::draw_range_placement",
            DrawGate::BufferDescriptor => "draw.rs::StageIo::buffer_decision",
            DrawGate::EmptyBuffer => "draw.rs::DrawLane::empty_buffer",
            DrawGate::ImageTableIndex => "rdna/translate/mod.rs::ImageTableIndex::below",
            DrawGate::IndirectRecordSelection => Self::INDIRECT_RECORD_PREDICATE,
            DrawGate::Production(function) => function,
        }
    }

    pub(super) fn identifies(self, predicate: &str) -> bool {
        if predicate == Self::INDIRECT_RECORD_PREDICATE {
            return matches!(self, Self::Accepted(DrawGate::IndirectRecordSelection) | Self::Refused(DrawGate::IndirectRecordSelection, _));
        }
        self.predicate() == predicate
    }
}

enum EmptyBuffer {
    Address,
    Descriptor,
}

/// The entry count of an image table, admitted by the device's table gate.
#[inline]
fn table_extent_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, extent: Result<usize, &'static str>,
    gate: impl FnOnce(u64) -> Result<(), &'static str>,
) -> Result<usize, &'static str> {
    match extent {
        Err(name) => rdna::decide!(P, evaluation, "draw.stage.image_table_extent.length_refused", Err(name)),
        Ok(len) => match gate(len as u64) {
            Err(name) => rdna::decide!(P, evaluation, "draw.stage.image_table_extent.gate_refused", Err(name)),
            Ok(()) => rdna::decide!(P, evaluation, "draw.stage.image_table_extent.admitted", Ok(len)),
        },
    }
}

#[inline]
fn admit_table_extent<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, extent: Result<usize, &'static str>,
    gate: impl FnOnce(u64) -> Result<(), &'static str>,
) -> Result<usize, &'static str> {
    let result = table_extent_predicate(evaluation, extent, gate);
    rdna::consume_decision!(P, evaluation, "draw.stage.image_table_extent.consume", result)
}

#[inline]
fn empty_buffer_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, address: bool, null_descriptors: bool,
) -> Result<EmptyBuffer, &'static str> {
    if address {
        rdna::decide!(P, evaluation, "draw.stage.empty_buffer.address", Ok(EmptyBuffer::Address))
    } else if null_descriptors {
        rdna::decide!(P, evaluation, "draw.stage.empty_buffer.descriptor", Ok(EmptyBuffer::Descriptor))
    } else {
        rdna::decide!(P, evaluation, "draw.stage.empty_buffer.refused", Err(refusal::BUFFER_EMPTY))
    }
}

#[inline]
fn admit_empty_buffer<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, address: bool, null_descriptors: bool,
) -> Result<EmptyBuffer, &'static str> {
    let result = empty_buffer_predicate(evaluation, address, null_descriptors);
    rdna::consume_decision!(P, evaluation, "draw.stage.empty_buffer.consume", result)
}

pub(super) struct ProductionCheck<T> {
    pub(super) value: T,
    pub(super) branch: Option<DrawBranch>,
}

impl<T> ProductionCheck<T> {
    #[inline]
    pub(super) fn new<const OBSERVE: bool>(
        function: &'static str, value: T, verdict: impl FnOnce(&T) -> Result<(), &'static str>,
    ) -> Self {
        let branch = if OBSERVE {
            let gate = DrawGate::Production(function);
            Some(match verdict(&value) {
                Ok(()) => DrawBranch::Accepted(gate),
                Err(name) => DrawBranch::Refused(gate, name),
            })
        } else {
            None
        };
        Self { value, branch }
    }
}

struct DrawDecision<T> {
    result: Result<T, &'static str>,
    branch: Option<DrawBranch>,
}

impl<T> DrawDecision<T> {
    #[inline]
    fn new<const OBSERVE: bool>(gate: DrawGate, result: Result<T, &'static str>) -> Self {
        let branch = if OBSERVE {
            Some(match &result {
                Ok(_) => DrawBranch::Accepted(gate),
                Err(reason) => DrawBranch::Refused(gate, reason),
            })
        } else {
            None
        };
        Self { result, branch }
    }
}

#[inline]
fn instance_count_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, delivered: bool,
) -> Result<(), &'static str> {
    if delivered {
        rdna::decide!(P, evaluation, "draw.instances.proof.delivered", Ok(()))
    } else {
        rdna::decide!(P, evaluation, "draw.instances.proof.missing", Err(refusal::NUM_INSTANCES_UNSET))
    }
}

#[inline]
fn admit_instance_count<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, delivered: bool,
) -> Result<(), &'static str> {
    let result = instance_count_predicate(evaluation, delivered);
    rdna::consume_decision!(P, evaluation, "draw.instances.proof.consume", result)
}

#[inline]
fn indirect_base_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, base: Option<u64>,
) -> Result<u64, &'static str> {
    if let Some(base) = base {
        rdna::decide!(P, evaluation, "draw.indirect.set_base.delivered", Ok(base))
    } else {
        rdna::decide!(P, evaluation, "draw.indirect.set_base.missing", Err(refusal::SET_BASE_UNKNOWN))
    }
}

#[inline]
fn admit_indirect_base<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, base: Option<u64>,
) -> Result<u64, &'static str> {
    let result = indirect_base_predicate(evaluation, base);
    rdna::consume_decision!(P, evaluation, "draw.indirect.set_base.consume", result)
}

#[inline]
fn instance_count_proof<const OBSERVE: bool>(c: &CommandCtx<'_>) -> DrawDecision<()> {
    let result = admit_instance_count(&mut rdna::seal::Evaluation::off(), c.num_instances_set);
    DrawDecision::new::<OBSERVE>(DrawGate::InstanceCount, result)
}

#[inline]
fn indirect_base_proof<const OBSERVE: bool>(c: &CommandCtx<'_>) -> DrawDecision<u64> {
    let known_base = (c.bases_unknown & 1 == 0).then_some(c.draw_indirect_base);
    let result = admit_indirect_base(&mut rdna::seal::Evaluation::off(), known_base);
    DrawDecision::new::<OBSERVE>(DrawGate::IndirectBase, result)
}

#[inline]
fn draw_range_shape<const OBSERVE: bool>(range: GuestRange) -> DrawDecision<GuestRange> {
    let result = admit_draw_range_shape(&mut rdna::seal::Evaluation::off(), range);
    DrawDecision::new::<OBSERVE>(DrawGate::RangeShape, result)
}

#[inline]
fn draw_range_shape_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, range: GuestRange,
) -> Result<GuestRange, &'static str> {
    match super::ranges::guest_range(range.base, range.len) {
        Ok(range) => rdna::decide!(P, evaluation, "draw.range.shape.valid", Ok(range)),
        Err(reason) => rdna::decide!(P, evaluation, "draw.range.shape.outside", Err(reason)),
    }
}

#[inline]
fn admit_draw_range_shape<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, range: GuestRange,
) -> Result<GuestRange, &'static str> {
    let result = draw_range_shape_predicate(evaluation, range);
    rdna::consume_decision!(P, evaluation, "draw.range.shape.consume", result)
}

#[inline]
fn draw_range_placement<const OBSERVE: bool>(arena: &dyn super::issue::seam::Arena, range: GuestRange) -> DrawDecision<BufRef> {
    let result = admit_draw_range_placement(&mut rdna::seal::Evaluation::off(), arena, range);
    DrawDecision::new::<OBSERVE>(DrawGate::RangePlacement, result)
}

#[inline]
fn range_placement_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, arena: &dyn super::issue::seam::Arena, range: GuestRange,
) -> Result<BufRef, &'static str> {
    match arena.locate(range) {
        Ok(buf) => rdna::decide!(P, evaluation, "draw.range.placement.mapped", Ok(buf)),
        Err(reason) => rdna::decide!(P, evaluation, "draw.range.placement.unmapped", Err(reason)),
    }
}

#[inline]
fn admit_draw_range_placement<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, arena: &dyn super::issue::seam::Arena, range: GuestRange,
) -> Result<BufRef, &'static str> {
    let result = range_placement_predicate(evaluation, arena, range);
    rdna::consume_decision!(P, evaluation, "draw.range.placement.consume", result)
}

fn range_offset_aligned(offset: u64, align: u64) -> bool {
    range_offset_aligned_check::<false>(offset, align).value
}

#[inline]
pub(super) fn admit_range_alignment<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, offset: u64, align: u64,
) -> bool {
    let result = range_aligned_predicate(evaluation, offset, align);
    rdna::consume_decision!(P, evaluation, "draw.range.alignment.consume", result)
}

#[inline]
fn range_aligned_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, offset: u64, align: u64,
) -> bool {
    if offset % align == 0 {
        rdna::decide!(P, evaluation, "draw.range.alignment.aligned", true)
    } else {
        rdna::decide!(P, evaluation, "draw.range.alignment.misaligned", false)
    }
}

#[inline]
fn range_offset_aligned_check<const OBSERVE: bool>(offset: u64, align: u64) -> ProductionCheck<bool> {
    let value = admit_range_alignment(&mut rdna::seal::Evaluation::off(), offset, align);
    ProductionCheck::new::<OBSERVE>("draw.rs::range_offset_aligned_check", value, |value| {
        if *value { Ok(()) } else { Err("draw_range_misaligned") }
    })
}

fn place_save_hole(arena: &dyn super::issue::seam::Arena, sub: Option<u32>, range: GuestRange) -> Option<&str> {
    place_save_hole_check::<false>(arena, sub, range).value
}

#[inline]
fn place_save_hole_check<const OBSERVE: bool>(arena: &dyn super::issue::seam::Arena, sub: Option<u32>, range: GuestRange) -> ProductionCheck<Option<&str>> {
    let hole = admit_saved_range(&mut rdna::seal::Evaluation::off(), arena, sub, range);
    ProductionCheck::new::<OBSERVE>("draw.rs::place_save_hole_check", hole, |hole| hole.map_or(Ok(()), |kind| Err(save_kind_name(kind))))
}

#[inline]
fn saved_range_predicate<'a, P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, arena: &'a dyn super::issue::seam::Arena,
    sub: Option<u32>, range: GuestRange,
) -> Option<&'a str> {
    match arena.save_hole(range).filter(|_| super::guest::rewrote_pages(arena, &[], sub, range).is_none()) {
        None => rdna::decide!(P, evaluation, "draw.range.saved_version.available", None),
        Some(kind) => rdna::decide!(P, evaluation, "draw.range.saved_version.hole", Some(kind)),
    }
}

#[inline]
fn admit_saved_range<'a, P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, arena: &'a dyn super::issue::seam::Arena,
    sub: Option<u32>, range: GuestRange,
) -> Option<&'a str> {
    let result = saved_range_predicate(evaluation, arena, sub, range);
    rdna::consume_decision!(P, evaluation, "draw.range.saved_version.consume", result)
}

#[inline]
fn stage_save_hole_check<const OBSERVE: bool>(arena: &dyn super::issue::seam::Arena, sub: Option<u32>, range: GuestRange) -> ProductionCheck<Option<&str>> {
    let hole = admit_stage_version(&mut rdna::seal::Evaluation::off(), arena, sub, range);
    ProductionCheck::new::<OBSERVE>("draw.rs::stage_save_hole_check", hole, |hole| hole.map_or(Ok(()), |kind| Err(save_kind_name(kind))))
}

#[inline]
fn stage_version_predicate<'a, P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, arena: &'a dyn super::issue::seam::Arena,
    sub: Option<u32>, range: GuestRange,
) -> Option<&'a str> {
    match super::guest::unversioned_save_hole(arena, sub, range) {
        None => rdna::decide!(P, evaluation, "draw.stage.input_version.available", None),
        Some(kind) => rdna::decide!(P, evaluation, "draw.stage.input_version.hole", Some(kind)),
    }
}

#[inline]
fn admit_stage_version<'a, P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, arena: &'a dyn super::issue::seam::Arena,
    sub: Option<u32>, range: GuestRange,
) -> Option<&'a str> {
    let result = stage_version_predicate(evaluation, arena, sub, range);
    rdna::consume_decision!(P, evaluation, "draw.stage.input_version.consume", result)
}

/// A save hole kind found on a range, or the range's arena run and offset: the range placed for the draw.
fn place<const OBSERVE: bool>(
    cx: &mut Ctx<'_>, range: GuestRange, align: u64, misaligned: &'static str, sub: Option<u32>,
    mut visit: Option<&mut DrawVisit<'_>>,
) -> Result<Place, &'static str> {
    let range = if OBSERVE && let Some(mut evaluation) = visit.as_deref_mut().and_then(|visit| {
        survey_seal::exact(visit, survey_seal::RANGE_SHAPE, "range", "command range and unsigned extent", 0)
    }) {
        admit_draw_range_shape(&mut evaluation, range)
    } else {
        draw_range_shape::<false>(range).result
    }?;
    let arena = cx.io.arena;
    let buf = if OBSERVE && let Some(mut evaluation) = visit.as_deref_mut().and_then(|visit| {
        survey_seal::exact(visit, survey_seal::RANGE_PLACEMENT, "arena", "command range and replay arena", 0)
    }) {
        admit_draw_range_placement(&mut evaluation, arena, range)
    } else {
        draw_range_placement::<false>(arena, range).result
    }?;
    // Rewritten pages with a saved version are put on the device before the draw.
    let hole = if OBSERVE && let Some(mut evaluation) = visit.and_then(|visit| {
        survey_seal::exact(visit, survey_seal::RANGE_VERSION, "saved_pages", "command range and submission's save map", 0)
    }) {
        admit_saved_range(&mut evaluation, arena, sub, range)
    } else {
        place_save_hole(arena, sub, range)
    };
    if let Some(kind) = hole {
        // Run-all reads what the arena holds and taints the draw.
        if !cx.unrun.run_all() {
            return Err(save_kind_name(kind));
        }
        cx.unrun.taint_note(save_kind_name(kind), range.base, &[]);
    }
    if !range_offset_aligned(buf.offset, align) {
        return Err(misaligned);
    }
    Ok(Place { range, buf })
}

#[inline]
fn index_binding_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, arena: &dyn super::issue::seam::Arena,
    index: Option<Place>, sized: bool,
) -> Option<Result<(), Skip>> {
    if sized {
        return rdna::decide!(P, evaluation, "draw.index.exact_device_binding.sized", Some(Ok(())));
    }
    // A missing placement stops upstream of the exact binding decision.
    let index = index?;
    if arena.buffer_ends_at(index.range, index.buf) {
        rdna::decide!(P, evaluation, "draw.index.exact_device_binding.exact_tail", Some(Ok(())))
    } else {
        rdna::decide!(P, evaluation, "draw.index.exact_device_binding.extra_tail",
            Some(Err(Skip::of("index_buffer_exact_binding_unavailable"))))
    }
}

#[inline]
fn admit_index_binding<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, arena: &dyn super::issue::seam::Arena,
    index: Option<Place>, sized: bool,
) -> Option<Result<(), Skip>> {
    let result = index_binding_predicate(evaluation, arena, index, sized);
    rdna::consume_decision!(P, evaluation, "draw.index.exact_device_binding.consume", result)
}

/// VGT_INDEX_TYPE (uconfig 0x243, bits 1:0: 0 16-bit, 1 32-bit, 2 8-bit; AMD's `VGT_INDEX_TYPE_MODE`, PAL `gfx9_plus_merged_enum.h`
/// VGT_INDEX_16, VGT_INDEX_32, VGT_INDEX_8): the Vulkan type and the index width in bytes. The 8-bit type is Vulkan's `VK_INDEX_TYPE_UINT8`
/// (VK_KHR_index_type_uint8: "indexTypeUint8 indicates that VK_INDEX_TYPE_UINT8 can be used with vkCmdBindIndexBuffer"), a device fact
/// (`Capabilities::index_uint8`) asked only for the 8-bit encoding (`uint8`, called once): a device without it stops the draw by name
/// (`index_type_uint8_unoffered`). The undefined encoding 3 stays `index_type_unsupported`.
fn index_type_of(regs: &Regs, uint8: impl FnOnce() -> bool) -> Result<(vk::IndexType, u64), &'static str> {
    let value = regs.get(Space::Uc, 0x243) & 3;
    index_type_encoding_on(value, value == 2 && uint8())
}

#[inline(always)]
fn index_type_encoding_on(value: u32, uint8: bool) -> Result<(vk::IndexType, u64), &'static str> {
    admit_draw_index_type(&mut rdna::seal::Evaluation::off(), value, uint8)
}

#[inline(always)]
fn index_type_encoding(value: u32) -> Result<(vk::IndexType, u64), &'static str> {
    index_type_predicate::<false>(value, None)
}

/// The decode of the replay's what-if, which has no device report: the 8-bit encoding is then the one a device without the feature stops.
#[inline(always)]
fn index_type_predicate<const REPORT: bool>(value: u32, visit: Option<&mut DrawVisit<'_>>) -> Result<(vk::IndexType, u64), &'static str> {
    let decoded = admit_draw_index_type(&mut rdna::seal::Evaluation::off(), value, false);
    if REPORT && let Some(visit) = visit {
        use allwhy::what_if::{Outcome, Rule};
        visit.scope.check(visit.at, Rule::DrawIndexType, 0, Outcome::Exact(decoded.is_ok()), Some(u64::from(value)));
    }
    decoded
}

#[inline]
fn draw_index_type_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, value: u32,
) -> Result<(vk::IndexType, u64), &'static str> {
    match value {
        0 => rdna::decide!(P, evaluation, "draw.index.type.uint16", Ok((vk::IndexType::UINT16, 2))),
        1 => rdna::decide!(P, evaluation, "draw.index.type.uint32", Ok((vk::IndexType::UINT32, 4))),
        // One decision for both stops (the seal registry holds one site per label): the 8-bit encoding the device does not offer keeps its own name.
        _ => rdna::decide!(P, evaluation, "draw.index.type.unsupported",
            Err(if value == 2 { refusal::INDEX_TYPE_UINT8_UNOFFERED } else { refusal::INDEX_TYPE_UNSUPPORTED })),
    }
}

#[inline]
fn admit_draw_index_type<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, value: u32, uint8: bool,
) -> Result<(vk::IndexType, u64), &'static str> {
    // The 8-bit encoding on a device that offers `indexTypeUint8` is a device fact, not a register decision: it is taken before the sealed
    // decisions (only the engine's own `Evaluation::off()` and the what-if, which has no device report and passes `false`, reach this function).
    if value == 2 && uint8 {
        return Ok((vk::IndexType::UINT8_KHR, 1));
    }
    let decoded = draw_index_type_predicate(evaluation, value);
    rdna::consume_decision!(P, evaluation, "draw.index.type.consume", decoded)
}

/// The size in bytes of one index of a Vulkan index type this lane binds (`index_type_of`).
fn index_type_bytes(ty: vk::IndexType) -> u64 {
    if ty == vk::IndexType::UINT32 { 4 } else if ty == vk::IndexType::UINT8_KHR { 1 } else { 2 }
}

fn index_type_partition(visit: &mut DrawVisit<'_>) -> u64 {
    // Both bits of VGT_INDEX_TYPE.MODE are unknown. The four encodings are
    // the complete domain. Other bits never change the selected element size.
    let mut pass = 0;
    for mode in 0..4 {
        let result = if let Some(mut evaluation) = visit.packet_range_evaluation("draw.index.type", "index_type_bits") {
            admit_draw_index_type(&mut evaluation, mode, false)
        } else {
            index_type_encoding(mode)
        };
        pass |= u64::from(result.is_ok()) << mode;
    }
    pass
}

// Minimum payload words, excluding the PM4 header (AMD PAL PFP draw packet definitions).
#[inline]
fn draw_packet_words(opcode: u32) -> usize {
    match opcode {
        op::DRAW_INDEX_AUTO => 2,
        op::DRAW_INDEX_2 => 5,
        op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT => 4,
        op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI => 9,
        _ => 0,
    }
}

fn what_if_packet(at: At, c: &CommandCtx<'_>, shadow: &mut allwhy::what_if::Scope) {
    let admitted = draw_predication::<true>(c.predicated, Some(&mut DrawVisit { at, scope: shadow }));
    if !admitted {
        shadow.guarded(at, "draw_predicate_executes", |shadow| what_if_route(at, c, shadow));
    } else {
        what_if_route(at, c, shadow);
    }
}

#[inline]
fn draw_predication<const REPORT: bool>(predicated: bool, visit: Option<&mut DrawVisit<'_>>) -> bool {
    let admitted = admit_draw_predication(&mut rdna::seal::Evaluation::off(), predicated);
    if REPORT && let Some(visit) = visit {
        visit.scope.named(visit.at, allwhy::what_if::Rule::DrawPredication, 0,
            allwhy::what_if::Outcome::Exact(admitted), None, Some(refusal::DRAW_PREDICATED));
    }
    admitted
}

#[inline]
fn predication_guard<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, predicated: bool,
) -> bool {
    if predicated {
        rdna::decide!(P, evaluation, "draw.predication.refused", false)
    } else {
        true
    }
}

#[inline]
fn admit_draw_predication<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, predicated: bool,
) -> bool {
    let admitted = predication_guard(evaluation, predicated);
    rdna::consume_decision!(P, evaluation, "draw.predication.consume", admitted)
}

fn predication_evaluation<'a>(visit: &'a mut DrawVisit<'_>) -> Option<rdna::seal::Evaluation<'a, rdna::seal::On>> {
    let row = rdna::seal::RowKey { family: "wifdraw", owner: "draw.rs::what_if_packet",
        check: "draw.predication", part: "0", prerequisite: "identified draw" };
    visit.evaluation(row, "unresolved_predicate", "predicated_packet", rdna::seal::Provenance::Premise {
        missing: "evaluated GPU predicate shared with the packet stream",
        preserved: "identified draw packet and decoded predication bit",
    }, 0, "packet_predication")
}

#[inline]
pub(super) fn admit_cb_resolve_mode<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, mode: u32,
) -> bool {
    let result = color_route_predicate(evaluation, mode);
    rdna::consume_decision!(P, evaluation, "draw.color_route.consume", result)
}

#[inline]
fn color_route_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, mode: u32,
) -> bool {
    if mode == targets::CB_MODE_RESOLVE {
        rdna::decide!(P, evaluation, "draw.color_route.resolve", true)
    } else {
        rdna::decide!(P, evaluation, "draw.color_route.geometry", false)
    }
}

#[inline]
pub(super) fn resolve_route<const REPORT: bool>(mode: u32, visit: Option<&mut DrawVisit<'_>>) -> bool {
    let resolve = admit_cb_resolve_mode(&mut rdna::seal::Evaluation::off(), mode);
    if REPORT && let Some(visit) = visit {
        use allwhy::what_if::{Outcome, Rule};
        visit.scope.check(visit.at, Rule::DrawRoute, 0, Outcome::Selector { taken: resolve, route: "resolve" },
            Some(u64::from(mode)));
    }
    resolve
}

fn what_if_route(at: At, c: &CommandCtx<'_>, shadow: &mut allwhy::what_if::Scope) {
    use allwhy::what_if::{Outcome, Rule, wifdraw::Visit};
    use super::regs::regvalid;
    let mode = c.regs.proven_addr(targets::CB_COLOR_CONTROL).then(|| targets::cb_mode(c.regs));
    match mode {
        Some(mode) => {
            resolve_route::<true>(mode, Some(&mut Visit { at, scope: shadow }));
        }
        None => {
            let mut visit = Visit { at, scope: shadow };
            let mut resolve_bits = 0;
            // MODE is three bits. A missing value permits all eight encodings.
            for mode in 0..8 {
                let resolve = if let Some(mut evaluation) = visit.packet_range_evaluation("draw.color_route", "cb_route") {
                    admit_cb_resolve_mode(&mut evaluation, mode)
                } else {
                    targets::is_cb_resolve_mode(mode)
                };
                resolve_bits |= u64::from(resolve) << mode;
            }
            shadow.check(at, Rule::DrawRoute, 0, Outcome::Finite { encodings: 8, pass_bits: resolve_bits }, None);
        }
    }
    if mode.is_some_and(targets::is_cb_resolve_mode) {
        regvalid::what_if_draw(c.regs, c.opcode, true, &mut Visit { at, scope: shadow });
        shadow.check(at, Rule::DrawIndexType, 0, Outcome::NotApplicable("cb_resolve"), None);
    } else if mode.is_none() {
        shadow.guarded(at, "CB_COLOR_CONTROL.MODE=3", |shadow| regvalid::what_if_draw(c.regs, c.opcode, true, &mut Visit { at, scope: shadow }));
        shadow.guarded(at, "CB_COLOR_CONTROL.MODE!=3", |shadow| what_if_geometry(at, c, shadow));
    } else {
        what_if_geometry(at, c, shadow);
    }
}

fn what_if_geometry(at: At, c: &CommandCtx<'_>, shadow: &mut allwhy::what_if::Scope) {
    use allwhy::what_if::{Outcome, Rule, wifdraw::Visit};
    let indexed = super::regs::regvalid::indexed_geometry(c.opcode);
    let initiator = match c.opcode {
        op::DRAW_INDEX_AUTO => 1,
        op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT => 3,
        op::DRAW_INDEX_2 => 4,
        op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT_MULTI => 8,
        _ => {
            shadow.check(at, Rule::DrawInitiator, 0, Outcome::Unresolved("draw_packet_layout_unknown"), None);
            return;
        }
    };
    super::regs::regvalid::what_if_draw(c.regs, c.opcode, false, &mut Visit { at, scope: shadow });
    vgt::what_if(at, c.regs, indexed, c.payload.get(initiator).copied(), shadow);
    if !indexed {
        shadow.check(at, Rule::DrawIndexType, 0, Outcome::NotApplicable("non_indexed"), None);
        return;
    }
    let regs = c.regs;
    let width = if regs.proven_addr(0x3090c) {
        let encoding = regs.get(Space::Uc, 0x243) & 3;
        index_type_predicate::<true>(encoding, Some(&mut Visit { at, scope: shadow }))
            .ok().map(|(_, width)| width)
    } else {
        let mut visit = Visit { at, scope: shadow };
        let pass_bits = index_type_partition(&mut visit);
        shadow.check(at, Rule::DrawIndexType, 0, Outcome::Finite { encodings: 4, pass_bits }, None);
        None
    };
    let reset_en = regs.proven_addr(0x28a94).then(|| targets::ctx(regs, 0x28a94));
    let enabled = reset_en.map(|word| word & 1 != 0);
    let prim = regs.proven_addr(0x30908).then(|| regs.get(Space::Uc, 0x242) & 0x3f);
    let count = match c.opcode {
        op::DRAW_INDEX_2 => c.payload.get(3).copied(),
        op::DRAW_INDEX_OFFSET_2 => c.payload.get(2).copied(),
        op::DRAW_INDEX_INDIRECT_MULTI => c.payload.get(4).copied(),
        _ => Some(1),
    };
    if count == Some(0) || enabled == Some(false) || prim.is_some_and(|n| !(1..=6).contains(&n)) {
        shadow.check(at, Rule::DrawRestartIndex, 0, Outcome::NotApplicable("restart_inactive"), None);
        return;
    }
    let sentinel = regs.proven_addr(0x2840c).then(|| targets::ctx(regs, 0x2840c));
    let assign_matching = |shadow: &mut allwhy::what_if::Scope, width, match_all| {
        if let Some(word) = sentinel {
            restart_index_predicate::<true>(word, match_all, width, Some(&mut Visit { at, scope: shadow }));
        } else {
            let domain = missing_restart_word(&mut Visit { at, scope: shadow }, width, match_all);
            shadow.check(at, Rule::DrawRestartIndex, width as u8, domain, None);
        }
    };
    // The compare of the reset word depends on VGT_MULTI_PRIM_IB_RESET_EN.MATCH_ALL_BITS (bit 1): a register the replay has not proved is both.
    let assign = |shadow: &mut allwhy::what_if::Scope, width| match reset_en {
        Some(word) => assign_matching(shadow, width, word & 2 != 0),
        None => {
            shadow.guarded(at, "MATCH_ALL_BITS=0", |shadow| assign_matching(shadow, width, false));
            shadow.guarded(at, "MATCH_ALL_BITS=1", |shadow| assign_matching(shadow, width, true));
        }
    };
    let by_width = |shadow: &mut allwhy::what_if::Scope| match width {
        Some(width) => assign(shadow, width),
        None if !regs.proven_addr(0x3090c) => {
            shadow.guarded(at, "VGT_INDEX_TYPE.INDEX_TYPE=0", |shadow| assign(shadow, 2));
            shadow.guarded(at, "VGT_INDEX_TYPE.INDEX_TYPE=1", |shadow| assign(shadow, 4));
            shadow.guarded(at, "VGT_INDEX_TYPE.INDEX_TYPE=2..=3", |shadow| {
                shadow.check(at, Rule::DrawRestartIndex, 0, Outcome::NotApplicable("unsupported_index_type"), None);
            });
        }
        None => shadow.check(at, Rule::DrawRestartIndex, 0, Outcome::NotApplicable("unsupported_index_type"), None),
    };
    if enabled.is_none() || prim.is_none() || count.is_none() {
        shadow.guarded(at, "RESET_EN=1&&PRIM_TYPE=1..=6&&draw_count!=0", by_width);
        shadow.guarded(at, "RESET_EN=0||PRIM_TYPE outside 1..=6||draw_count=0", |shadow| {
            shadow.check(at, Rule::DrawRestartIndex, 0, Outcome::NotApplicable("restart_inactive"), None);
        });
    } else {
        by_width(shadow);
    }
}

/// All ones of the bound index width: the one value Vulkan restarts on.
#[inline(always)]
fn restart_value(width: u64) -> u32 {
    // Vulkan Primitive Restart: "the restart index is 0xFFFFFFFF,
    // 0xFFFF or 0xFF" depending on indexType.
    super::drawstate::index_ones(width)
}

#[inline]
fn restart_index_predicate<const REPORT: bool>(word: u32, match_all: bool, width: u64, visit: Option<&mut DrawVisit<'_>>) -> bool {
    let pass = admit_restart_word(&mut rdna::seal::Evaluation::off(), word, match_all, width);
    if REPORT && let Some(visit) = visit {
        visit.scope.check(visit.at, allwhy::what_if::Rule::DrawRestartIndex, width as u8, allwhy::what_if::Outcome::Exact(pass), Some(u64::from(word)));
    }
    pass
}

/// Whether the compare value of the restart is one Vulkan has (`drawstate::restart_mode`: all ones of the width, or a value no index of the
/// width can equal): the `matches` arm. Any other compare value is the `differs` arm (`restart_index_unsupported`).
#[inline]
fn restart_word_predicate<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, word: u32, match_all: bool, width: u64) -> bool {
    if super::drawstate::restart_mode(1 | (u32::from(match_all) << 1), word, width) != super::drawstate::Restart::Custom {
        rdna::decide!(P, evaluation, "draw.index.restart.matches", true)
    } else {
        rdna::decide!(P, evaluation, "draw.index.restart.differs", false)
    }
}

#[inline]
fn admit_restart_word<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, word: u32, match_all: bool, width: u64) -> bool {
    let matches = restart_word_predicate(evaluation, word, match_all, width);
    rdna::consume_decision!(P, evaluation, "draw.index.restart.admission", matches)
}

/// The passing words of the reset index register when it is not proved. MATCH_ALL_BITS clear: the words whose low `width` bytes are all ones.
/// Set: the words at or above all ones of the width (equal: Vulkan's restart; above: no index can match, restart off).
fn missing_restart_word(visit: &mut DrawVisit<'_>, width: u64, match_all: bool) -> allwhy::what_if::Outcome {
    use allwhy::what_if::Outcome;
    let expected = restart_value(width);
    let mut probe = |word, class| {
        if let Some(mut evaluation) = visit.restart_word_evaluation(width, class) {
            admit_restart_word(&mut evaluation, word, match_all, width)
        } else {
            restart_index_predicate::<false>(word, match_all, width, None)
        }
    };
    let matches = probe(expected, "sentinel");
    let differs = probe(expected ^ 1, "different_word");
    if !(matches && !differs) {
        return Outcome::Unresolved("restart_word_partition_disagrees_with_native_predicate");
    }
    if !match_all || expected == u32::MAX {
        Outcome::MaskEqual { mask: expected, expected }
    } else if restart_index_predicate::<false>(expected + 1, true, width, None) && restart_index_predicate::<false>(u32::MAX, true, width, None) {
        Outcome::UnsignedWindow { lo: u64::from(expected), hi: u64::from(u32::MAX), max: u64::from(u32::MAX) }
    } else {
        Outcome::Unresolved("restart_word_partition_disagrees_with_native_predicate")
    }
}

fn restart_index_ok(regs: &Regs, width: u64) -> Result<(), &'static str> {
    use targets::ctx;
    let prim = regs.get(Space::Uc, 0x242) & 0x3F;
    // Vulkan's restart index is fixed (all ones of the index width) for every topology that has the restart: the strips and fans, and the lists
    // where the device offers primitiveTopologyListRestart (`State::validate` names the device that does not). The compare value is all ones
    // of the width (the restart), or one no index of the width can equal under MATCH_ALL_BITS (no restart, `drawstate::restart_mode`); any
    // other value would need the index it names rewritten, which Vulkan has no state for.
    // A compare value that is some other index is a custom reset index: 8 and 16-bit ranges are rewritten to Vulkan's all-ones one on the device
    // (`indexform`); a 32-bit range cannot be (an element 0xFFFFFFFF that is not the compare value would restart), a named stop.
    // A 32-bit range with a custom compare value is rebased on the device and the draw adds the rebase to its vertex offset (`indexform`), exact for
    // every element, so no compare value of any width stops here any more.
    let _ = (ctx(regs, 0x28A94), prim, width);
    Ok(())
}

#[inline]
fn framebuffer_fits((w, h): (u32, u32), (max_w, max_h): (u32, u32)) -> bool {
    framebuffer_fits_check::<false>((w, h), (max_w, max_h)).value
}

#[inline]
fn attachless_extent<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, (w, h): (u32, u32), (max_w, max_h): (u32, u32),
) -> bool {
    if w <= max_w && h <= max_h {
        rdna::decide!(P, evaluation, "draw.state.attachless_extent.fits", true)
    } else {
        rdna::decide!(P, evaluation, "draw.state.attachless_extent.over_limit", false)
    }
}

#[inline]
fn admit_attachless_extent<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, (w, h): (u32, u32), (max_w, max_h): (u32, u32),
) -> bool {
    let result = attachless_extent(evaluation, (w, h), (max_w, max_h));
    rdna::consume_decision!(P, evaluation, "draw.state.attachless_extent.consume", result)
}

#[inline]
fn framebuffer_fits_check<const OBSERVE: bool>((w, h): (u32, u32), (max_w, max_h): (u32, u32)) -> ProductionCheck<bool> {
    let value = admit_attachless_extent(&mut rdna::seal::Evaluation::off(), (w, h), (max_w, max_h));
    ProductionCheck::new::<OBSERVE>("draw.rs::framebuffer_fits_check", value, |value| {
        if *value { Ok(()) } else { Err(targets::refusal::ATTACHLESS_AREA_OVER_DEVICE) }
    })
}

#[inline]
fn resolve_framebuffer_extent<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, extent: (u32, u32), limits: (u32, u32),
) -> Result<(), &'static str> {
    // VkRenderingInfo VUIDs 07815 and 07816 require each extent plus its offset
    // to be "less than or equal to" its matching framebuffer limit. The offsets are zero.
    if framebuffer_fits(extent, limits) {
        rdna::decide!(P, evaluation, "draw.resolve.extent.fits", Ok(()))
    } else {
        rdna::decide!(P, evaluation, "draw.resolve.extent.over_device_limit", Err(refusal::RESOLVE_EXTENT_OVER_DEVICE_LIMIT))
    }
}

#[inline]
pub(super) fn resolve_extent_admission<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, extent: (u32, u32), limits: (u32, u32),
) -> Result<(), &'static str> {
    let result = resolve_framebuffer_extent(evaluation, extent, limits);
    rdna::consume_decision!(P, evaluation, "draw.resolve.extent.admission", result)
}

#[inline]
fn draw_state_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, decoded: Result<(Targets, DsFacts), &'static str>,
) -> Result<(Targets, DsFacts), &'static str> {
    match decoded {
        Ok(state) => rdna::decide!(P, evaluation, "draw.stage.draw_state_descendants.decoded", Ok(state)),
        Err(name) => rdna::decide!(P, evaluation, "draw.stage.draw_state_descendants.refused", Err(name)),
    }
}

#[inline]
fn admit_draw_state<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, decoded: Result<(Targets, DsFacts), &'static str>,
) -> Result<(Targets, DsFacts), &'static str> {
    let result = draw_state_predicate(evaluation, decoded);
    rdna::consume_decision!(P, evaluation, "draw.stage.draw_state_descendants.consume", result)
}

#[inline]
fn draw_target_state<const OBSERVE: bool>(
    regs: &Regs, selection: ColorSelect, modes: &crate::gpu::offer_modes::Modes,
) -> ProductionCheck<Result<(Targets, DsFacts), &'static str>> {
    let result = admit_draw_state(&mut rdna::seal::Evaluation::off(), targets::decode_with(regs, selection, modes));
    ProductionCheck::new::<OBSERVE>("draw.rs::draw_target_state", result,
        |result| result.as_ref().map(|_| ()).map_err(|&name| name))
}

#[inline]
fn sample_shading_check<const OBSERVE: bool>(per_sample: bool, caps: Capabilities) -> ProductionCheck<Result<(), &'static str>> {
    let result = super::msaa::sample_shading_offered(per_sample, caps);
    ProductionCheck::new::<OBSERVE>("draw.rs::sample_shading_check", result, |result| *result)
}

#[inline]
fn scissor_route<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, state: &EmitState,
) -> bool {
    if state.scissors_empty() {
        rdna::decide!(P, evaluation, "draw.state.scissors.empty", true)
    } else {
        rdna::decide!(P, evaluation, "draw.state.scissors.visible", false)
    }
}

#[inline]
fn admit_scissor_route<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, state: &EmitState,
) -> bool {
    let result = scissor_route(evaluation, state);
    rdna::consume_decision!(P, evaluation, "draw.state.scissors.consume", result)
}

#[inline]
fn scissors_empty_check<const OBSERVE: bool>(state: &EmitState) -> ProductionCheck<bool> {
    let empty = admit_scissor_route(&mut rdna::seal::Evaluation::off(), state);
    ProductionCheck::new::<OBSERVE>("draw.rs::scissors_empty_check", empty, |empty| {
        if *empty { Ok(()) } else { Err("draw_scissors_nonempty") }
    })
}

#[inline]
fn program_mrt_classes<const OBSERVE: bool>(program: &GraphicsProgram, bound: &[Option<vk::Format>; 8]) -> ProductionCheck<Result<(), &'static str>> {
    let result = admit_mrt_classes(&mut rdna::seal::Evaluation::off(), program, bound);
    ProductionCheck::new::<OBSERVE>("draw.rs::program_mrt_classes", result, |result| *result)
}

#[inline]
fn mrt_classes_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, program: &GraphicsProgram, bound: &[Option<vk::Format>; 8],
) -> Result<(), &'static str> {
    match crate::gpu::native_pass::direct::store_client::check_mrt_classes(&program.mrt, bound) {
        Ok(()) => rdna::decide!(P, evaluation, "draw.program.mrt_classes.compatible", Ok(())),
        Err(reason) => rdna::decide!(P, evaluation, "draw.program.mrt_classes.incompatible", Err(reason.name())),
    }
}

#[inline]
fn admit_mrt_classes<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, program: &GraphicsProgram, bound: &[Option<vk::Format>; 8],
) -> Result<(), &'static str> {
    let result = mrt_classes_predicate(evaluation, program, bound);
    rdna::consume_decision!(P, evaluation, "draw.program.mrt_classes.consume", result)
}

#[inline]
fn indirect_count_feature<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, offered: bool,
) -> bool {
    if offered {
        rdna::decide!(P, evaluation, "draw.indirect.count_feature.offered", true)
    } else {
        rdna::decide!(P, evaluation, "draw.indirect.count_feature.unavailable", false)
    }
}

#[inline]
fn admit_indirect_count_feature<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, offered: bool,
) -> bool {
    let result = indirect_count_feature(evaluation, offered);
    rdna::consume_decision!(P, evaluation, "draw.indirect.count_feature.consume", result)
}

#[inline]
fn indirect_count_offer<const OBSERVE: bool>(dev: &dyn DrawDevice) -> ProductionCheck<bool> {
    let offered = admit_indirect_count_feature(&mut rdna::seal::Evaluation::off(), dev.has_draw_indirect_count());
    ProductionCheck::new::<OBSERVE>("draw.rs::indirect_count_offer", offered, |offered| {
        if *offered { Ok(()) } else { Err(refusal::DRAW_INDIRECT_COUNT_UNAVAILABLE) }
    })
}

#[inline]
fn indirect_index_backing<const OBSERVE: bool>(count: u32) -> ProductionCheck<bool> {
    let nonempty = admit_indirect_index_backing(&mut rdna::seal::Evaluation::off(), count);
    ProductionCheck::new::<OBSERVE>("draw.rs::indirect_index_backing", nonempty, |nonempty| {
        if *nonempty { Ok(()) } else { Err(refusal::BUFFER_EMPTY) }
    })
}

#[inline]
fn indirect_index_backing_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, count: u32,
) -> bool {
    if zero_draw_count(count) {
        rdna::decide!(P, evaluation, "draw.index.indirect_backing_count.empty", false)
    } else {
        rdna::decide!(P, evaluation, "draw.index.indirect_backing_count.nonempty", true)
    }
}

#[inline]
fn admit_indirect_index_backing<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, count: u32,
) -> bool {
    let result = indirect_index_backing_predicate(evaluation, count);
    rdna::consume_decision!(P, evaluation, "draw.index.indirect_backing_count.consume", result)
}

#[inline]
pub(super) fn sampler_spec_check<const OBSERVE: bool>(
    words: &[u32; 4], compare: bool, caps: crate::gpu::native_pass::rres_sampler::SamplerCaps,
    uses: crate::gpu::native_pass::rres_sampler::SampleUses,
) -> ProductionCheck<Result<crate::gpu::native_pass::rres_sampler::SamplerSpec, crate::gpu::native_pass::rres_sampler::SamplerRefusal>> {
    use crate::gpu::native_pass::rres_sampler;
    let result = admit_sampler_spec(&mut rdna::seal::Evaluation::off(), words, compare, caps, uses);
    ProductionCheck::new::<OBSERVE>("draw.rs::sampler_spec_check", result,
        |result| result.as_ref().map(|_| ()).map_err(|&reason| rres_sampler::refusal_name(reason)))
}

#[inline]
fn sampler_spec_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, decode: impl FnOnce() -> Result<crate::gpu::native_pass::rres_sampler::SamplerSpec, crate::gpu::native_pass::rres_sampler::SamplerRefusal>,
) -> Result<crate::gpu::native_pass::rres_sampler::SamplerSpec, crate::gpu::native_pass::rres_sampler::SamplerRefusal> {
    match decode() {
        Ok(spec) => rdna::decide!(P, evaluation, "draw.program.sampler_compatible.decoded", Ok(spec)),
        Err(reason) => rdna::decide!(P, evaluation, "draw.program.sampler_compatible.refused", Err(reason)),
    }
}

#[inline]
fn admit_sampler_spec<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, words: &[u32; 4], compare: bool,
    caps: crate::gpu::native_pass::rres_sampler::SamplerCaps, uses: SampleUses,
) -> Result<crate::gpu::native_pass::rres_sampler::SamplerSpec, crate::gpu::native_pass::rres_sampler::SamplerRefusal> {
    admit_sampler_spec_with(evaluation, || crate::gpu::native_pass::rres_sampler::decode_for(*words, compare, caps, uses))
}

#[inline]
fn admit_sampler_spec_with<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, decode: impl FnOnce() -> Result<crate::gpu::native_pass::rres_sampler::SamplerSpec, crate::gpu::native_pass::rres_sampler::SamplerRefusal>,
) -> Result<crate::gpu::native_pass::rres_sampler::SamplerSpec, crate::gpu::native_pass::rres_sampler::SamplerRefusal> {
    let result = sampler_spec_predicate(evaluation, decode);
    rdna::consume_decision!(P, evaluation, "draw.program.sampler_compatible.consume", result)
}

pub(super) fn sampler_spec_at(
    words: &[u32; 4], compare: bool, caps: crate::gpu::native_pass::rres_sampler::SamplerCaps,
    uses: SampleUses, visit: &mut DrawVisit<'_>,
) -> Result<crate::gpu::native_pass::rres_sampler::SamplerSpec, crate::gpu::native_pass::rres_sampler::SamplerRefusal> {
    sampler_spec_at_with(words, compare, caps, uses, visit, || {
        crate::gpu::native_pass::rres_sampler::decode_for(*words, compare, caps, uses)
    })
}

pub(super) fn sampler_spec_at_with(
    _words: &[u32; 4], compare: bool, caps: crate::gpu::native_pass::rres_sampler::SamplerCaps,
    _uses: SampleUses, visit: &mut DrawVisit<'_>,
    decode: impl FnOnce() -> Result<crate::gpu::native_pass::rres_sampler::SamplerSpec, crate::gpu::native_pass::rres_sampler::SamplerRefusal>,
) -> Result<crate::gpu::native_pass::rres_sampler::SamplerSpec, crate::gpu::native_pass::rres_sampler::SamplerRefusal> {
    let class = if compare { "depth_compare" } else { "ordinary_sample" };
    let offer = (u64::from(caps.max_lod_bias.to_bits()) << 32) | u64::from(caps.max_anisotropy.to_bits());
    if let Some(mut evaluation) = survey_seal::exact(visit, survey_seal::SAMPLER_SPEC, class,
        "actual sampler words, image uses and reported sampler offer on a cache miss", offer)
    {
        admit_sampler_spec_with(&mut evaluation, decode)
    } else {
        decode()
    }
}

#[inline]
fn bind_draw_sampler<const OBSERVE: bool>(
    images: &mut dyn ImageStore, words: &[u32; 4], compare: bool, uses: SampleUses, visit: Option<&mut DrawVisit<'_>>,
) -> Result<vk::Sampler, &'static str> {
    if OBSERVE && let Some(visit) = visit {
        images.sampler_compare_what_if(words, compare, uses, visit)
    } else {
        images.sampler_compare(words, compare, uses)
    }
}

#[inline]
fn pixel_stage_invoked<const OBSERVE: bool>(
    regs: &Regs, facts: &DsFacts, tgt: &Targets, visit: Option<&mut DrawVisit<'_>>,
) -> bool {
    let shader = targets::ctx(regs, 0x2880C);
    let alpha_to_mask = targets::ctx(regs, 0x28B70);
    let color_written = tgt.color_count() > 0;
    if OBSERVE && let Some(mut evaluation) = visit.and_then(|visit| {
        survey_seal::exact(visit, survey_seal::PIXEL_INVOCATION, "stage_and_targets",
            "pixel shader control and decoded target consumers", 0)
    }) {
        targets::admit_pixel_invocation(&mut evaluation, shader, alpha_to_mask, facts, color_written)
    } else {
        !targets::ps_no_consumer(shader, alpha_to_mask, facts, color_written)
    }
}

fn resolver_jobs_fit(jobs: usize) -> bool {
    resolver_jobs_fit_check::<false>(jobs).value
}

#[inline]
fn resolver_jobs_admitted<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, jobs: usize,
) -> bool {
    if jobs <= resolve::MAX_JOBS {
        rdna::decide!(P, evaluation, "draw.program.resolver_capacity.admitted", true)
    } else {
        rdna::decide!(P, evaluation, "draw.program.resolver_capacity.refused", false)
    }
}

#[inline]
fn admit_resolver_jobs<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, jobs: usize,
) -> bool {
    let admitted = resolver_jobs_admitted(evaluation, jobs);
    rdna::consume_decision!(P, evaluation, "draw.program.resolver_capacity.consume", admitted)
}

#[inline]
fn resolver_jobs_fit_check<const OBSERVE: bool>(jobs: usize) -> ProductionCheck<bool> {
    let value = admit_resolver_jobs(&mut rdna::seal::Evaluation::off(), jobs);
    ProductionCheck::new::<OBSERVE>("draw.rs::resolver_jobs_fit_check", value, |value| {
        if *value { Ok(()) } else { Err(resolve::refusal::TOO_MANY) }
    })
}

fn resolver_ring_present(ring: u64) -> bool {
    resolver_ring_present_check::<false>(ring).value
}

#[inline]
fn resolver_ring_ready<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, ring: u64,
) -> bool {
    if ring != 0 {
        rdna::decide!(P, evaluation, "draw.program.resolver_available.admitted", true)
    } else {
        rdna::decide!(P, evaluation, "draw.program.resolver_available.refused", false)
    }
}

#[inline]
fn admit_resolver_ring<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, ring: u64,
) -> bool {
    let admitted = resolver_ring_ready(evaluation, ring);
    rdna::consume_decision!(P, evaluation, "draw.program.resolver_available.consume", admitted)
}

#[inline]
fn resolver_ring_present_check<const OBSERVE: bool>(ring: u64) -> ProductionCheck<bool> {
    let value = admit_resolver_ring(&mut rdna::seal::Evaluation::off(), ring);
    ProductionCheck::new::<OBSERVE>("draw.rs::resolver_ring_present_check", value, |value| {
        if *value { Ok(()) } else { Err(resolve::refusal::NO_RING) }
    })
}

fn stored_tests_match(program: &GraphicsProgram, shader: u32, writes: bool, early_and_late: bool) -> bool {
    stored_tests_match_check::<false>(program, shader, writes, early_and_late).value
}

#[inline]
fn tests_declaration_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, program: &GraphicsProgram, shader: u32, writes: bool, early_and_late: bool,
) -> bool {
    if program.ps_tests_declare == targets::tests_declare_of(shader, writes, early_and_late) {
        rdna::decide!(P, evaluation, "draw.program.pixel_tests_declaration.matches", true)
    } else {
        rdna::decide!(P, evaluation, "draw.program.pixel_tests_declaration.differs", false)
    }
}

#[inline]
fn admit_tests_declaration<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, program: &GraphicsProgram, shader: u32, writes: bool, early_and_late: bool,
) -> bool {
    let matches = tests_declaration_predicate(evaluation, program, shader, writes, early_and_late);
    rdna::consume_decision!(P, evaluation, "draw.program.pixel_tests_declaration.consume", matches)
}

#[inline]
fn stored_tests_match_check<const OBSERVE: bool>(program: &GraphicsProgram, shader: u32, writes: bool, early_and_late: bool) -> ProductionCheck<bool> {
    let value = admit_tests_declaration(&mut rdna::seal::Evaluation::off(), program, shader, writes, early_and_late);
    ProductionCheck::new::<OBSERVE>("draw.rs::stored_tests_match_check", value, |value| {
        if *value { Ok(()) } else { Err(targets::refusal::PS_SHADER_CONTROL_DIFFERS) }
    })
}

fn stored_pops_match(program: &GraphicsProgram, pops: targets::PopsForm) -> bool {
    stored_pops_match_check::<false>(program, pops).value
}

#[inline]
fn pops_agrees<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, program: &GraphicsProgram, pops: targets::PopsForm,
) -> bool {
    if program.ps_pops_interlock == (pops == targets::PopsForm::Interlock) {
        rdna::decide!(P, evaluation, "draw.program.pixel_interlock_declaration.admitted", true)
    } else {
        rdna::decide!(P, evaluation, "draw.program.pixel_interlock_declaration.refused", false)
    }
}

#[inline]
fn admit_pops_declaration<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, program: &GraphicsProgram, pops: targets::PopsForm,
) -> bool {
    let admitted = pops_agrees(evaluation, program, pops);
    rdna::consume_decision!(P, evaluation, "draw.program.pixel_interlock_declaration.consume", admitted)
}

#[inline]
fn stored_pops_match_check<const OBSERVE: bool>(program: &GraphicsProgram, pops: targets::PopsForm) -> ProductionCheck<bool> {
    let value = admit_pops_declaration(&mut rdna::seal::Evaluation::off(), program, pops);
    ProductionCheck::new::<OBSERVE>("draw.rs::stored_pops_match_check", value, |value| {
        if *value { Ok(()) } else { Err(targets::refusal::PS_SHADER_CONTROL_DIFFERS) }
    })
}

fn storage_stage_supported(stage: GfxStage) -> bool {
    storage_stage_supported_check::<false>(stage).value
}

/// A storage image is written by the stage's code: the vertex stage cannot (the pixel stage can).
#[inline]
fn storage_stage_guard<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, stage: GfxStage,
) -> bool {
    if stage == GfxStage::Vertex {
        rdna::decide!(P, evaluation, "draw.stage.image_storage_stage.vertex_refused", false)
    } else {
        true
    }
}

#[inline]
fn admit_storage_stage<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, stage: GfxStage,
) -> bool {
    let supported = storage_stage_guard(evaluation, stage);
    rdna::consume_decision!(P, evaluation, "draw.stage.image_storage_stage.consume", supported)
}

#[inline]
fn storage_stage_supported_check<const OBSERVE: bool>(stage: GfxStage) -> ProductionCheck<bool> {
    let value = admit_storage_stage(&mut rdna::seal::Evaluation::off(), stage);
    ProductionCheck::new::<OBSERVE>("draw.rs::storage_stage_supported_check", value, |value| {
        if *value { Ok(()) } else { Err(refusal::STORAGE_IMAGE_VERTEX) }
    })
}

fn blend_disabled(control: u32) -> bool {
    blend_disabled_check::<false>(control).value
}

#[inline]
fn logic_blend_admitted<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, enabled: bool,
) -> bool {
    if !enabled {
        rdna::decide!(P, evaluation, "draw.state.logic_blend.admitted", true)
    } else {
        rdna::decide!(P, evaluation, "draw.state.logic_blend.refused", false)
    }
}

#[inline]
fn admit_logic_blend<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, enabled: bool,
) -> bool {
    let admitted = logic_blend_admitted(evaluation, enabled);
    rdna::consume_decision!(P, evaluation, "draw.state.logic_blend.consume", admitted)
}

#[inline]
fn blend_disabled_check<const OBSERVE: bool>(control: u32) -> ProductionCheck<bool> {
    let value = control & (1 << 30) == 0;
    ProductionCheck::new::<OBSERVE>("draw.rs::blend_disabled_check", value, |value| {
        if *value { Ok(()) } else { Err(super::drawstate::refusal::LOGIC_OP_BLEND) }
    })
}

fn logic_slots_compatible((enabled, disabled): (bool, bool)) -> bool {
    logic_slots_compatible_check::<false>((enabled, disabled)).value
}

#[inline]
fn logic_slots_admitted<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, enabled: bool, disabled: bool,
) -> bool {
    if !(enabled && disabled) {
        rdna::decide!(P, evaluation, "draw.state.logic_mixed_slots.admitted", true)
    } else {
        rdna::decide!(P, evaluation, "draw.state.logic_mixed_slots.refused", false)
    }
}

#[inline]
fn admit_logic_slots<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, enabled: bool, disabled: bool,
) -> bool {
    let admitted = logic_slots_admitted(evaluation, enabled, disabled);
    rdna::consume_decision!(P, evaluation, "draw.state.logic_mixed_slots.consume", admitted)
}

#[inline]
fn logic_slots_compatible_check<const OBSERVE: bool>((enabled, disabled): (bool, bool)) -> ProductionCheck<bool> {
    let value = admit_logic_slots(&mut rdna::seal::Evaluation::off(), enabled, disabled);
    ProductionCheck::new::<OBSERVE>("draw.rs::logic_slots_compatible_check", value, |value| {
        if *value { Ok(()) } else { Err(super::drawstate::refusal::LOGIC_OP_SLOTS) }
    })
}

fn depth_plane_load_proved(no_holes: bool, covers: impl FnOnce() -> bool) -> bool {
    depth_plane_load_proved_check::<false>(no_holes, covers).value
}

#[inline]
fn depth_load_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, no_holes: bool, covers: impl FnOnce() -> bool,
) -> bool {
    // A proved initial image has no missing writer premise to evaluate.
    if no_holes {
        return true;
    }
    if covers() {
        rdna::decide!(P, evaluation, "draw.depth.load_contents.overwritten", true)
    } else {
        rdna::decide!(P, evaluation, "draw.depth.load_contents.uncovered", false)
    }
}

#[inline]
fn admit_depth_load<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, no_holes: bool, covers: impl FnOnce() -> bool,
) -> bool {
    let loaded = depth_load_predicate(evaluation, no_holes, covers);
    rdna::consume_decision!(P, evaluation, "draw.depth.load_contents.consume", loaded)
}

#[inline]
fn depth_plane_load_proved_check<const OBSERVE: bool>(no_holes: bool, covers: impl FnOnce() -> bool) -> ProductionCheck<bool> {
    let value = admit_depth_load(&mut rdna::seal::Evaluation::off(), no_holes, covers);
    ProductionCheck::new::<OBSERVE>("draw.rs::depth_plane_load_proved_check", value, |value| {
        if *value { Ok(()) } else { Err(refusal::TARGET_READ) }
    })
}

fn resolver_jobs(pair: &StagePair, issue: &Issue, regs: &Regs) -> Result<usize, &'static str> {
    Ok(pair.vertex.resolver_job_count()? + pair.pixel.as_ref().map_or(Ok(0), StageIo::resolver_job_count)?
        + usize::from(matches!(issue, Issue::Indirect { .. } | Issue::Indexed { ids: Some(_), .. }))
        // The closing lines of an indirect line loop are made by a second args job.
        + usize::from(loop_closes(issue, regs))
        + issue.rewrite().map_or(0, |r| r.jobs()))
}

#[inline]
fn clamp_range_fits(range_free: bool, clamp: Option<[u32; 2]>) -> bool {
    clamp_range_fits_check::<false>(range_free, clamp).value
}

#[inline]
fn clamp_admitted<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, range_free: bool, clamp: Option<[u32; 2]>,
) -> bool {
    if range_free || clamp.is_none_or(|range| range.into_iter().all(|word| (0.0..=1.0).contains(&f32::from_bits(word)))) {
        rdna::decide!(P, evaluation, "draw.state.clamp_range.admitted", true)
    } else {
        rdna::decide!(P, evaluation, "draw.state.clamp_range.refused", false)
    }
}

#[inline]
fn admit_clamp_range<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, range_free: bool, clamp: Option<[u32; 2]>,
) -> bool {
    let admitted = clamp_admitted(evaluation, range_free, clamp);
    rdna::consume_decision!(P, evaluation, "draw.state.clamp_range.consume", admitted)
}

#[inline]
fn clamp_range_fits_check<const OBSERVE: bool>(range_free: bool, clamp: Option<[u32; 2]>) -> ProductionCheck<bool> {
    let value = admit_clamp_range(&mut rdna::seal::Evaluation::off(), range_free, clamp);
    ProductionCheck::new::<OBSERVE>("draw.rs::clamp_range_fits_check", value, |value| {
        if *value { Ok(()) } else { Err(super::drawstate::refusal::CLAMP_RANGE) }
    })
}

#[inline]
fn index_end_fits(max: u32, offset: u32, count: u32) -> bool {
    index_end_fits_check::<false>(max, offset, count).value
}

#[inline]
fn index_end_fits_check<const OBSERVE: bool>(max: u32, offset: u32, count: u32) -> ProductionCheck<bool> {
    let value = admit_packet_index_extent(&mut rdna::seal::Evaluation::off(), max, offset, count);
    ProductionCheck::new::<OBSERVE>("draw.rs::index_end_fits_check", value, |value| {
        if *value { Ok(()) } else { Err(refusal::INDEX_PAST_MAX_SIZE) }
    })
}

#[inline]
fn packet_index_extent<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, max: u32, offset: u32, count: u32) -> bool {
    if u64::from(offset) + u64::from(count) <= u64::from(max) {
        rdna::decide!(P, evaluation, "draw.packet.index_extent.accept", true)
    } else {
        rdna::decide!(P, evaluation, "draw.packet.index_extent.refuse", false)
    }
}

#[inline]
fn admit_packet_index_extent<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, max: u32, offset: u32, count: u32) -> bool {
    let admitted = packet_index_extent(evaluation, max, offset, count);
    rdna::consume_decision!(P, evaluation, "draw.packet.index_extent.admission", admitted)
}

fn draw_opcode_supported(opcode: u32) -> bool {
    draw_opcode_supported_check::<false>(opcode).value
}

#[inline]
fn draw_opcode_supported_check<const OBSERVE: bool>(opcode: u32) -> ProductionCheck<bool> {
    let value = admit_opcode(&mut rdna::seal::Evaluation::off(), opcode);
    ProductionCheck::new::<OBSERVE>("draw.rs::draw_opcode_supported_check", value, |value| {
        if *value { Ok(()) } else { Err(refusal::DRAW_OPCODE_UNSUPPORTED) }
    })
}

#[inline]
fn opcode_predicate<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, opcode: u32) -> bool {
    if draw_packet_words(opcode) != 0 {
        rdna::decide!(P, evaluation, "draw.packet.opcode.admitted", true)
    } else {
        rdna::decide!(P, evaluation, "draw.packet.opcode.refused", false)
    }
}

#[inline]
fn admit_opcode<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, opcode: u32) -> bool {
    let admitted = opcode_predicate(evaluation, opcode);
    rdna::consume_decision!(P, evaluation, "draw.packet.opcode.admission", admitted)
}

#[inline]
fn draw_packet_payload<'a, P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, opcode: u32, payload: &'a [u32],
) -> Option<&'a [u32]> {
    if let Some(words) = payload.get(..draw_packet_words(opcode)) {
        rdna::decide!(P, evaluation, "draw.packet.required_words.complete", Some(words))
    } else {
        rdna::decide!(P, evaluation, "draw.packet.required_words.truncated", None)
    }
}

#[inline]
fn admit_draw_packet_payload<'a, P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, opcode: u32, payload: &'a [u32],
) -> Option<&'a [u32]> {
    let result = draw_packet_payload(evaluation, opcode, payload);
    rdna::consume_decision!(P, evaluation, "draw.packet.required_words.consume", result)
}

// The admitted opcodes have seven distinct packet forms. The required span
// is fixed by the form. Its only two outcomes are a complete payload or a
// payload shorter than the PFP packet definition.
fn packet_form(opcode: u32) -> Option<&'static str> {
    match opcode {
        op::DRAW_INDEX_AUTO => Some("auto"),
        op::DRAW_INDEX_OFFSET_2 => Some("indexed_offset"),
        op::DRAW_INDEX_2 => Some("indexed_address"),
        op::DRAW_INDEX_INDIRECT => Some("indexed_indirect"),
        op::DRAW_INDIRECT => Some("indirect"),
        op::DRAW_INDEX_INDIRECT_MULTI => Some("indexed_multi"),
        op::DRAW_INDIRECT_MULTI => Some("multi"),
        _ => None,
    }
}

#[inline]
fn required_packet_words<'a, const OBSERVE: bool>(
    c: &CommandCtx<'a>, visit: Option<&mut DrawVisit<'_>>,
) -> Option<&'a [u32]> {
    if OBSERVE && let Some(mut evaluation) = visit.and_then(|visit| visit.exact_guard_evaluation(
        "draw.packet.required_words", 0, packet_form(c.opcode),
    )) {
        admit_draw_packet_payload(&mut evaluation, c.opcode, c.payload)
    } else {
        draw_packet_body::<false>(c).value
    }
}

#[inline]
fn draw_packet_body<'a, const OBSERVE: bool>(c: &CommandCtx<'a>) -> ProductionCheck<Option<&'a [u32]>> {
    let words = admit_draw_packet_payload(&mut rdna::seal::Evaluation::off(), c.opcode, c.payload);
    ProductionCheck::new::<OBSERVE>("draw.rs::draw_packet_body", words,
        |words| words.map(|_| ()).ok_or(refusal::DRAW_OPCODE_UNSUPPORTED))
}

fn zero_draw_count(count: u32) -> bool {
    zero_draw_count_check::<false>(count).value
}

#[inline]
fn zero_draw_count_check<const OBSERVE: bool>(count: u32) -> ProductionCheck<bool> {
    let value = admit_packet_zero_work(&mut rdna::seal::Evaluation::off(), count);
    ProductionCheck::new::<OBSERVE>("draw.rs::zero_draw_count_check", value, |value| {
        if *value { Ok(()) } else { Err("draw_nonzero_work") }
    })
}

#[inline]
fn packet_zero_work<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, count: u32) -> bool {
    if count == 0 {
        rdna::decide!(P, evaluation, "draw.packet.zero_work.accept", true)
    } else {
        rdna::decide!(P, evaluation, "draw.packet.zero_work.refuse", false)
    }
}

#[inline]
fn admit_packet_zero_work<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, count: u32) -> bool {
    let admitted = packet_zero_work(evaluation, count);
    rdna::consume_decision!(P, evaluation, "draw.packet.zero_work.admission", admitted)
}

fn index_start(base: u64, offset: u32, width: u64) -> Option<u64> {
    index_start_check::<false>(base, offset, width).value
}

#[inline]
pub(super) fn admit_index_address<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, base: u64, offset: u32, width: u64,
) -> Option<u64> {
    let result = index_address_predicate(evaluation, base, offset, width);
    rdna::consume_decision!(P, evaluation, "draw.index.byte_address.consume", result)
}

#[inline]
fn index_address_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, base: u64, offset: u32, width: u64,
) -> Option<u64> {
    if let Some(address) = base.checked_add(u64::from(offset) * width) {
        rdna::decide!(P, evaluation, "draw.index.byte_address.address", Some(address))
    } else {
        rdna::decide!(P, evaluation, "draw.index.byte_address.overflow", None)
    }
}

#[inline]
fn index_start_check<const OBSERVE: bool>(base: u64, offset: u32, width: u64) -> ProductionCheck<Option<u64>> {
    let value = admit_index_address(&mut rdna::seal::Evaluation::off(), base, offset, width);
    ProductionCheck::new::<OBSERVE>("draw.rs::index_start_check", value, |value| {
        if value.is_some() { Ok(()) } else { Err(hole::ARENA_GAP) }
    })
}

fn indirect_start(base: u64, offset: u32) -> Option<u64> {
    indirect_start_check::<false>(base, offset).value
}

#[inline]
pub(super) fn admit_indirect_address<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, base: u64, offset: u32,
) -> Option<u64> {
    let result = indirect_address_predicate(evaluation, base, offset);
    rdna::consume_decision!(P, evaluation, "draw.indirect.byte_address.consume", result)
}

#[inline]
fn indirect_address_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, base: u64, offset: u32,
) -> Option<u64> {
    if let Some(address) = base.checked_add(u64::from(offset)) {
        rdna::decide!(P, evaluation, "draw.indirect.byte_address.address", Some(address))
    } else {
        rdna::decide!(P, evaluation, "draw.indirect.byte_address.overflow", None)
    }
}

#[inline]
fn indirect_start_check<const OBSERVE: bool>(base: u64, offset: u32) -> ProductionCheck<Option<u64>> {
    let value = admit_indirect_address(&mut rdna::seal::Evaluation::off(), base, offset);
    ProductionCheck::new::<OBSERVE>("draw.rs::indirect_start_check", value, |value| {
        if value.is_some() { Ok(()) } else { Err(hole::ARENA_GAP) }
    })
}

const INDIRECT_DRAW_INDEX_LOC: u32 = 0xffff;
const INDIRECT_START_INDEX_ENABLE: u32 = 1 << 28;
const INDIRECT_DRAW_INDEX_ENABLE: u32 = 1 << 31;
const INDIRECT_USE_VGPRS: u32 = 1 << 27;
const INDIRECT_COUNT_ALIGNMENT: u32 = 3;

fn clear_packet_bits(word: u32, mask: u32) -> bool {
    clear_packet_bits_check::<false>(word, mask).value
}

#[inline]
fn clear_packet_bits_check<const OBSERVE: bool>(word: u32, mask: u32) -> ProductionCheck<bool> {
    let value = admit_packet_mask_clear(&mut rdna::seal::Evaluation::off(), word, mask);
    ProductionCheck::new::<OBSERVE>("draw.rs::clear_packet_bits_check", value, |value| {
        if *value { Ok(()) } else { Err("draw_packet_bits_set") }
    })
}

#[inline]
fn packet_mask_clear<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, word: u32, mask: u32) -> bool {
    if word & mask == 0 {
        rdna::decide!(P, evaluation, "draw.packet.mask_clear.accept", true)
    } else {
        rdna::decide!(P, evaluation, "draw.packet.mask_clear.refuse", false)
    }
}

#[inline]
fn admit_packet_mask_clear<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, word: u32, mask: u32) -> bool {
    let admitted = packet_mask_clear(evaluation, word, mask);
    rdna::consume_decision!(P, evaluation, "draw.packet.mask_clear.admission", admitted)
}

fn indirect_count_fits(count: u32, device_limit: u32) -> bool {
    indirect_count_fits_check::<false>(count, device_limit).value
}

#[inline]
fn indirect_count_fits_check<const OBSERVE: bool>(count: u32, device_limit: u32) -> ProductionCheck<bool> {
    let value = admit_indirect_capacity(&mut rdna::seal::Evaluation::off(), count, device_limit);
    ProductionCheck::new::<OBSERVE>("draw.rs::indirect_count_fits_check", value, |value| {
        if *value { Ok(()) } else { Err(refusal::MULTI_DRAW_INDIRECT_UNAVAILABLE) }
    })
}

#[inline]
fn indirect_capacity_predicate<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, count: u32, device_limit: u32) -> bool {
    if count <= device_limit.max(1) {
        rdna::decide!(P, evaluation, "draw.packet.indirect_capacity.admitted", true)
    } else {
        rdna::decide!(P, evaluation, "draw.packet.indirect_capacity.refused", false)
    }
}

#[inline]
fn admit_indirect_capacity<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, count: u32, device_limit: u32) -> bool {
    let admitted = indirect_capacity_predicate(evaluation, count, device_limit);
    rdna::consume_decision!(P, evaluation, "draw.packet.indirect_capacity.admission", admitted)
}

#[inline]
fn indirect_first_instance_offered(caps: Capabilities) -> bool {
    indirect_first_instance_offered_check::<false>(caps).value
}

#[inline]
fn indirect_instance_feature<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, offered: bool,
) -> bool {
    if offered {
        rdna::decide!(P, evaluation, "draw.indirect.first_instance_offer.offered", true)
    } else {
        rdna::decide!(P, evaluation, "draw.indirect.first_instance_offer.unavailable", false)
    }
}

#[inline]
fn admit_indirect_instance_feature<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, offered: bool,
) -> bool {
    let result = indirect_instance_feature(evaluation, offered);
    rdna::consume_decision!(P, evaluation, "draw.indirect.first_instance_offer.consume", result)
}

#[inline]
fn indirect_first_instance_offered_check<const OBSERVE: bool>(caps: Capabilities) -> ProductionCheck<bool> {
    let value = admit_indirect_instance_feature(&mut rdna::seal::Evaluation::off(), caps.draw_indirect_first_instance);
    ProductionCheck::new::<OBSERVE>("draw.rs::indirect_first_instance_offered_check", value, |value| {
        if *value { Ok(()) } else { Err(refusal::INDIRECT_FIRST_INSTANCE_UNAVAILABLE) }
    })
}

fn indirect_start_loc(word: u32) -> bool {
    indirect_sgpr_check::<false>(word, true).value
}

#[inline]
fn indirect_sgpr_check<const OBSERVE: bool>(word: u32, instance: bool) -> ProductionCheck<bool> {
    let legal = admit_packet_sgpr_location(&mut rdna::seal::Evaluation::off(), word, instance);
    ProductionCheck::new::<OBSERVE>("draw.rs::indirect_sgpr_check", legal, |legal| {
        if *legal { Ok(()) } else { Err(refusal::INDIRECT_SGPR_LOCS) }
    })
}

#[inline]
fn packet_sgpr_location<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, word: u32, instance: bool) -> bool {
    if word == 0 || (instance && (GS_USER_DATA..GS_USER_DATA + 32).contains(&word)) {
        rdna::decide!(P, evaluation, "draw.packet.sgpr_location.accept", true)
    } else {
        rdna::decide!(P, evaluation, "draw.packet.sgpr_location.refuse", false)
    }
}

#[inline]
fn admit_packet_sgpr_location<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, word: u32, instance: bool) -> bool {
    let admitted = packet_sgpr_location(evaluation, word, instance);
    rdna::consume_decision!(P, evaluation, "draw.packet.sgpr_location.admission", admitted)
}

pub(super) fn indirect_stride_ok(stride: u32, record: u64) -> bool {
    indirect_stride_ok_check::<false>(stride, record).value
}

#[inline]
fn indirect_stride_ok_check<const OBSERVE: bool>(stride: u32, record: u64) -> ProductionCheck<bool> {
    let value = admit_packet_stride(&mut rdna::seal::Evaluation::off(), stride, record);
    ProductionCheck::new::<OBSERVE>("draw.rs::indirect_stride_ok_check", value, |value| {
        if *value { Ok(()) } else { Err(refusal::MULTI_STRIDE) }
    })
}

#[inline]
fn packet_stride<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, stride: u32, record: u64) -> bool {
    if stride % 4 == 0 && u64::from(stride) >= record {
        rdna::decide!(P, evaluation, "draw.packet.stride.accept", true)
    } else {
        rdna::decide!(P, evaluation, "draw.packet.stride.refuse", false)
    }
}

#[inline]
fn admit_packet_stride<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, stride: u32, record: u64) -> bool {
    let admitted = packet_stride(evaluation, stride, record);
    rdna::consume_decision!(P, evaluation, "draw.packet.stride.admission", admitted)
}

/// The hole area of a draw: the first target's base and the draw's scissor.
fn area_of(regs: &Regs, tgt: &Targets, facts: &DsFacts, sel: ColorSelect, indexed: bool) -> Option<Area> {
    let mut a = tgt.first_base().zip(tgt.area()).map(|(surface, (w, h))| Area { surface, x: 0, y: 0, w, h })?;
    // The scissor of the draw is the area it would have touched.
    if let Ok(s) = state_of_any(regs, tgt, facts, sel, indexed) {
        // (One viewport's scissor, or the box of the sixteen of a draw that writes a viewport index.)
        let (x0, y0, x1, y1) = s.scissor_bounds();
        (a.x, a.y, a.w, a.h) = (x0 as u32, y0 as u32, (x1 - x0).max(0) as u32, (y1 - y0).max(0) as u32);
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
    /// The memory range of the image it names, when the draw knows it (`images::texture_bytes` of the texture's own descriptor). None for a
    /// storage image and for every finding that is not an image's. The census links a refused image read by it (`live::note_image_roots`).
    pub bytes: Option<GuestRange>,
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

pub(super) enum WriterRangeBook<'a> {
    Ordered(BookRef<'a>),
    Known(&'a Unrun),
}

/// Shared by the real reader and the shadow probes of a missing destination.
#[inline(always)]
pub(super) fn writer_range_decision<const OBSERVE: bool, const TEXTURE_MEMORY: bool>(
    book: WriterRangeBook<'_>, reader: WriterRead, range: GuestRange,
    witness: Option<(&mut DrawVisit<'_>, DecisionForm, Option<&'static str>)>,
) -> bool {
    if OBSERVE && let Some((visit, form, reason)) = witness {
        // fixm3b1b: the refusal delta in a buffer-like read's set, asked of the command's held executed-write
        // view, is the related T input of draw.refused_writer_set on this same ledger decision.
        let related = if !TEXTURE_MEMORY && matches!(form, DecisionForm::Exact) { visit.refused_set_related(range) } else { None };
        let blocked = if let Some(mut evaluation) = visit.writer_range_evaluation(reader, form, reason)
            .map(|evaluation| match related { Some(input) => evaluation.with_related_inputs(vec![input]), None => evaluation })
        {
            admit_writer_range::<_, TEXTURE_MEMORY>(&mut evaluation, book, range)
        } else {
            admit_writer_range::<_, TEXTURE_MEMORY>(&mut rdna::seal::Evaluation::off(), book, range)
        };
        let (rule, part) = reader.rule();
        let outcome = match form {
            DecisionForm::Tainted(evidence) => allwhy::what_if::Outcome::DrawTainted { pass: !blocked, evidence },
            _ => allwhy::what_if::Outcome::Exact(!blocked),
        };
        visit.named(rule, part, outcome, Some(range.base), reason.unwrap_or(rule.reason()));
        return blocked;
    }
    admit_writer_range::<_, TEXTURE_MEMORY>(&mut rdna::seal::Evaluation::off(), book, range)
}

#[inline(always)]
fn writer_range_predicate<P: rdna::seal::EvaluationPolicy, const TEXTURE_MEMORY: bool>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, book: WriterRangeBook<'_>, range: GuestRange,
) -> bool {
    let blocked = match book {
        WriterRangeBook::Ordered(book) => if TEXTURE_MEMORY { book.covers_memory(range) } else { book.covers(range) },
        WriterRangeBook::Known(book) => if TEXTURE_MEMORY { book.covers_memory_known(range) } else { book.covers_known(range) },
    };
    if blocked {
        rdna::decide!(P, evaluation, "draw.writer.range.blocked", true)
    } else {
        rdna::decide!(P, evaluation, "draw.writer.range.readable", false)
    }
}

#[inline(always)]
fn admit_writer_range<P: rdna::seal::EvaluationPolicy, const TEXTURE_MEMORY: bool>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, book: WriterRangeBook<'_>, range: GuestRange,
) -> bool {
    let blocked = writer_range_predicate::<P, TEXTURE_MEMORY>(evaluation, book, range);
    rdna::consume_decision!(P, evaluation, "draw.writer.range.admission", blocked)
}

#[inline(always)]
pub(super) fn writer_range<const OBSERVE: bool, const TEXTURE_MEMORY: bool>(
    unrun: &UnrunBook<'_>, reader: WriterRead, range: GuestRange, shadow: Option<&mut DrawVisit<'_>>,
) -> bool {
    writer_range_with::<OBSERVE, TEXTURE_MEMORY>(unrun, reader, range, shadow, |_, _| {})
}

#[inline(always)]
fn writer_range_with<const OBSERVE: bool, const TEXTURE_MEMORY: bool>(
    unrun: &UnrunBook<'_>, reader: WriterRead, range: GuestRange, shadow: Option<&mut DrawVisit<'_>>,
    mut on_readable: impl FnMut(&mut DrawVisit<'_>, &'static str),
) -> bool {
    let Some(book) = unrun.book() else { return false };
    if OBSERVE && let Some(visit) = shadow && let BookRef::Plain(ordered) = book && ordered.run_all {
        let blocked = writer_range_decision::<true, TEXTURE_MEMORY>(
            WriterRangeBook::Ordered(book), reader, range, Some((visit, DecisionForm::Exact, None)),
        );
        if ordered.unknown != 0 {
            let readable = visit.missing_writer::<TEXTURE_MEMORY>(reader, range, ordered);
            for class in allwhy::what_if::wifdraw::readable_writer_classes(readable) {
                on_readable(visit, class);
            }
        }
        return blocked;
    }
    writer_range_decision::<false, TEXTURE_MEMORY>(WriterRangeBook::Ordered(book), reader, range, None)
}

#[inline(always)]
fn texture_memory_writer<const OBSERVE: bool>(
    unrun: &UnrunBook<'_>, reader: WriterRead, bytes: Result<GuestRange, &'static str>, shadow: Option<&mut DrawVisit<'_>>,
) -> bool {
    match bytes {
        Ok(range) => writer_range::<OBSERVE, true>(unrun, reader, range, shadow),
        Err(why) => {
            if OBSERVE && let Some(visit) = shadow {
                let (rule, part) = reader.rule();
                visit.check(rule, part, allwhy::what_if::Outcome::Unresolved(why), None);
            }
            false
        }
    }
}

/// Sourced from the current run-all image store, including refused writes
/// whose image identity is known but whose byte extent could not be bounded.
#[inline(always)]
fn texture_writer_contents<const OBSERVE: bool>(
    images: &dyn ImageStore, base: u64, levels: (u32, u32), layers: (u32, u32), part: u8, shadow: Option<&mut DrawVisit<'_>>,
) -> Option<(&'static str, u32, bool)> {
    if OBSERVE && let Some(visit) = shadow {
        let status = images.unproven_draw_view(base, levels.0, levels.1, layers, part, visit);
        visit.check(TEXTURE_WRITER_VIEW, part, allwhy::what_if::Outcome::Exact(status.is_none()), Some(base));
        status
    } else {
        images.unproven_contents_why(base, levels.0, levels.1, layers)
    }
}

/// The taint book is keyed by the actual guest image base. A byte overlap is
/// not an image taint entry. Use the roots the replay already holds.
#[inline(always)]
fn texture_writer_taint<const OBSERVE: bool>(
    book: &UnrunBook<'_>, base: u64, part: u8, shadow: Option<&mut DrawVisit<'_>>,
) -> Option<Vec<u64>> {
    if OBSERVE && let Some(visit) = shadow {
        let roots = if let Some(taint) = book.taint() {
            if let Some(mut evaluation) = visit.ordered_writer_state_evaluation(TEXTURE_WRITER_TAINT, part) {
                taint.admit_image_roots(&mut evaluation, base)
            } else {
                taint.image_roots(base)
            }
        } else { None };
        visit.check(TEXTURE_WRITER_TAINT, part, allwhy::what_if::Outcome::Exact(roots.is_none()), Some(base));
        return roots;
    }
    book.image_taint_roots(base)
}

#[inline]
fn ordered_writer_state<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, unrun: &UnrunBook<'_>,
) -> bool {
    if unrun.unknown() == 0 {
        rdna::decide!(P, evaluation, "draw.writer.destinations.bounded", true)
    } else {
        rdna::decide!(P, evaluation, "draw.writer.destinations.unknown", false)
    }
}

#[inline]
fn admit_ordered_writers<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, unrun: &UnrunBook<'_>,
) -> bool {
    let bounded = ordered_writer_state(evaluation, unrun);
    rdna::consume_decision!(P, evaluation, "draw.writer.destinations.admission", bounded)
}

#[cfg(test)]
pub(super) fn seal_ordered_writer_states_fixture() -> rdna::seal::WitnessBatch {
    use allwhy::what_if::Scope;
    let at = At { queue: 0, submit: 1, seq: 2, packet: 0x20 };
    let mut scope = Scope::seal_fixture();
    let mut visit = DrawVisit { at, scope: &mut scope };
    let mut ordered = Unrun::default();
    let base = crate::mem::GUEST_BASE + 256;
    for blocked in [false, true] {
        if blocked {
            ordered.raise("unknown_destination");
            ordered.taint.image_note(base, taint::ALL, 8);
            ordered.taint.image_note(base, taint::ALL, 7);
        }
        let book = UnrunBook::replay(&mut ordered);
        for part in 0..2 {
            let roots = texture_writer_taint::<true>(&book, base, part, Some(&mut visit));
            assert_eq!(roots, blocked.then(|| vec![7, 8]));
            assert!(texture_writer_taint::<true>(&book, base + 256, part, Some(&mut visit)).is_none());
        }
        let mut evaluation = visit.ordered_writer_state_evaluation(UNKNOWN_WRITER_READ, 0).unwrap();
        assert_eq!(admit_ordered_writers(&mut evaluation, &book), !blocked);
    }
    scope.take_sealed()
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
fn unrun_findings<const OBSERVE: bool>(
    cx: &Ctx<'_>, pair: &StagePair, items: [&[Item]; 2], issue: &Issue, sub: Option<u32>, all: bool, shadow: Option<&mut DrawVisit<'_>>,
) -> (Vec<Finding>, Option<&'static str>) {
    bound_unrun_findings::<OBSERVE>(cx, pair, items, issue, sub, all, shadow, None)
}

fn bound_unrun_findings<const OBSERVE: bool>(
    cx: &Ctx<'_>, pair: &StagePair, items: [&[Item]; 2], issue: &Issue, sub: Option<u32>, all: bool, mut shadow: Option<&mut DrawVisit<'_>>, group: Option<&Group>,
) -> (Vec<Finding>, Option<&'static str>) {
    let mut out: Vec<Finding> = Vec::new();
    // No book (`UnrunBook::live()`): every command runs and nothing was skipped. A book (a replay's, or a live call's over the shared live
    // book, where a command with no PC form was skipped) checks; G487: a live call then carries (`UnrunBook::carry`), so each finding
    // is a reason the draw is tainted, not a refusal.
    if !cx.unrun.is_replay() {
        return (out, None);
    }
    let unrun = &cx.unrun;
    let run_all = unrun.run_all();
    macro_rules! found {
        ($kind:expr, $addr:expr, $roots:expr, $cascade:expr) => {{
            found!($kind, $addr, $roots, $cascade, None)
        }};
        ($kind:expr, $addr:expr, $roots:expr, $cascade:expr, $bytes:expr) => {{
            out.push(Finding { kind: $kind, addr: $addr, roots: $roots, cascade: $cascade, bytes: $bytes });
            if !all {
                return (out, None);
            }
        }};
    }
    let writers_bounded = if OBSERVE && let Some(visit) = &mut shadow {
        let bounded = if let Some(mut evaluation) = visit.ordered_writer_state_evaluation(UNKNOWN_WRITER_READ, 0) {
            admit_ordered_writers(&mut evaluation, unrun)
        } else {
            admit_ordered_writers(&mut rdna::seal::Evaluation::off(), unrun)
        };
        visit.check(UNKNOWN_WRITER_READ, 0, allwhy::what_if::Outcome::Exact(bounded), None);
        bounded
    } else {
        admit_ordered_writers(&mut rdna::seal::Evaluation::off(), unrun)
    };
    if !writers_bounded {
        found!(refusal::UNRUN_WRITER_READ, 0, unrun.unknown_roots(), true);
    }
    if let Issue::Indexed { index, ids, .. } = issue {
        if writer_range::<OBSERVE, false>(unrun, WriterRead::DirectIndex, index.range, shadow.as_deref_mut()) {
            found!(refusal::UNRUN_WRITER_READ, index.range.base, unrun.roots_or_unknown(index.range), true);
        }
        if let Some(p) = ids.as_ref().filter(|p| writer_range::<OBSERVE, false>(unrun, WriterRead::InstanceIds, p.range, shadow.as_deref_mut())) {
            found!(refusal::UNRUN_WRITER_READ, p.range.base, unrun.roots_or_unknown(p.range), true);
        }
    }
    for (io, items) in [(Some(&pair.vertex), items[0]), (pair.pixel.as_ref(), items[1])] {
        let Some(io) = io else { continue };
        // The stage's own words: the pointer chains, descriptors and scalar-loaded constants it was prepared from.
        let mut hit: Option<(u64, Vec<u64>)> = None;
        for &(base, len) in &io.reads {
            let r = GuestRange { base, len };
            if writer_range::<OBSERVE, false>(unrun, WriterRead::StageInput, r, shadow.as_deref_mut()) {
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
                let range = GuestRange { base, len };
                let hole = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut().and_then(|visit| {
                    survey_seal::exact(visit, survey_seal::STAGE_VERSION, "stage_pages", "saved stage range and submission", 0)
                }) {
                    admit_stage_version(&mut evaluation, cx.io.arena, sub, range)
                } else {
                    stage_save_hole_check::<false>(cx.io.arena, sub, range).value
                };
                if let Some(kind) = hole {
                    found!(save_kind_name(kind), base, Vec::new(), false);
                }
            }
        }
        for item in items {
            match *item {
                Item::Buffer { res, .. } | Item::Address { res } | Item::Formatted { res } if io.is_read(res) => {
                    let r = match io.buffer(res) {
                        Ok((r, ..)) => r,
                        Err(e) => return (out, Some(e)),
                    };
                    if writer_range::<OBSERVE, false>(unrun, WriterRead::ShaderBuffer, r, shadow.as_deref_mut()) {
                        found!(refusal::UNRUN_WRITER_READ, r.base, unrun.roots_or_unknown(r), true);
                    }
                }
                Item::Image { .. } | Item::ImageTable { .. } => {
                    // A table's every entry is read as a plain texture is: the shader may index any of them.
                    let textures: Result<Vec<[u32; 8]>, &'static str> = match *item {
                        Item::Image { res, .. } => io.texture(res).map(|t| vec![t]),
                        Item::ImageTable { res, .. } => io.table(res).map(|e| e.iter().flatten().map(|t| t.raw).collect()),
                        _ => unreachable!(),
                    };
                    let textures = match textures {
                        Ok(t) => t,
                        Err(e) => return (out, Some(e)),
                    };
                    for t in textures {
                        let d = Tsharp::decode(&t);
                        let footprint = super::images::texture_bytes(&t);
                        let bytes = footprint.ok();
                        if texture_memory_writer::<OBSERVE>(unrun, WriterRead::TextureMemory, footprint, shadow.as_deref_mut()) {
                            if !all { super::live::trace_texture(hole::READ_BEFORE_WRITE, "texture_bytes", &t, None, bytes); }
                            found!(hole::READ_BEFORE_WRITE, d.base, image_roots(cx, d.base, bytes), true, bytes);
                        }
                        // The image's own contents, level by level over the view: nothing that ran wrote them and the save does
                        // not prove them.
                        // Only the levels a fetch through the stage's samplers can reach (`LevelReach`).
                        let res = match *item { Item::Image { res, .. } | Item::ImageTable { res, .. } => res, _ => unreachable!() };
                        let (lo, hi) = reads::image_levels(&d, Some(io.image_uses_of(res)));
                        cx.images.log_read(d.base, &|| {
                            let mut smps: Vec<[u32; 4]> = Vec::new();
                            for u in io.sample_uses.iter().filter(|u| u.0 == res) {
                                if let Some(Resolved::Sampler(w)) = io.resources.get(u.1) {
                                    if !smps.contains(w) {
                                        smps.push(*w);
                                    }
                                }
                            }
                            super::images::describe_read(&d, io.image_uses_of(res), (lo, hi), &smps)
                        });
                        if let Some((name, _level, refused)) = texture_writer_contents::<OBSERVE>(cx.images, d.base, (lo, hi), super::images::texture_layers(&t), 0, shadow.as_deref_mut()) {
                            let uses = io.image_uses_of(res);
                            // The rgb proof is off when every finding is asked for (`all`: a replay's survey, `--run-all`); a live carry call asks for
                            // every finding too, and keeps the proof, as a clean live draw has it.
                            let rgb = !refused && (!all || unrun.is_live()) && matches!(*item, Item::Image { .. })
                                && (lo, hi) == (0, 0) && super::images::texture_layers(&t) == (0, 1)
                                && matches!(name, hole::IMAGE_CONTENTS_UNPROVEN | hole::READ_BEFORE_WRITE)
                                && group.and_then(|g| g.textures.iter().find(|(k, _)| *k == (t, uses.key_form())))
                                    .is_some_and(|(_, s)| s.base == d.base && cx.images.sampled_rgb_current(s, uses));
                            if !rgb {
                                if !all {
                                    alias_draw::failed(unrun, name, "sample_contents", 0, Some(t), Some(uses));
                                    super::live::trace_texture(name, "sample_contents", &t, Some(_level), None);
                                }
                                found!(name, d.base, if refused { image_roots(cx, d.base, bytes) } else { Vec::new() }, refused, bytes);
                            }
                        }
                        // `--run-all`: something tainted or refused wrote the surface, whatever the ledger says of it now.
                        if run_all {
                            if cx.images.replay_map_order_unproven(d.base, None) {
                                found!(super::images::name::PRT_REPLAY_MAP_ORDER_UNPROVEN, d.base, Vec::new(), false);
                            }
                            if let Some(roots) = texture_writer_taint::<OBSERVE>(unrun, d.base, 0, shadow.as_deref_mut()) {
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
                    if let Some((name, _level, refused)) = texture_writer_contents::<OBSERVE>(cx.images, d.base, reads::image_levels(&d, None), super::images::texture_layers(&t), 1, shadow.as_deref_mut()) {
                        if !all {
                            alias_draw::failed(unrun, name, "storage_contents", 0, Some(t), None);
                            super::live::trace_texture(name, "storage_contents", &t, Some(_level), None);
                        }
                        found!(name, d.base, if refused { image_roots(cx, d.base, None) } else { Vec::new() }, refused);
                    }
                    if run_all {
                        if cx.images.replay_map_order_unproven(d.base, None) {
                            found!(super::images::name::PRT_REPLAY_MAP_ORDER_UNPROVEN, d.base, Vec::new(), false);
                        }
                        if let Some(roots) = texture_writer_taint::<OBSERVE>(unrun, d.base, 1, shadow.as_deref_mut()) {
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

/// Reads that follow a skipped writer (after the other checks, so those keep their names): a strict replay refuses the draw. G487 carry (a live
/// call, or a `--run-all` replay): the draw runs on the inputs as they are in queue order and each finding is a reason it is tainted
/// (`UnrunBook::taint_note`), with the commands behind it as its roots. A live call that ran tainted publishes its writes like a clean one
/// (`UnrunBook::publishes_tainted`); the live wrapper counts the reasons (`refusal_census::note_unproven`).
fn check_unrun_reads<const OBSERVE: bool>(
    cx: &mut Ctx<'_>, at: At, pair: &StagePair, items: [&[Item]; 2], issue: &Issue, sub: Option<u32>, shadow: Option<&mut DrawVisit<'_>>, group: Option<&Group>,
) -> Result<(), &'static str> {
    if !cx.unrun.is_replay() {
        return Ok(());
    }
    let carry = cx.unrun.carry();
    let (found, err) = bound_unrun_findings::<OBSERVE>(cx, pair, items, issue, sub, carry, shadow, group);
    if !carry {
        return match (found.first(), err) {
            (Some(f), _) => {
                // A live draw (no replay's uses): the refused image read's commands and memory reach the census on this thread, before the draw's
                // refusal is booked, so the reader can be linked to the command that wrote the image (`live::note_image_roots`; the booking's
                // hole is at the image's base, `live::draw_read`). Findings of other names have no image to link.
                if !cx.unrun.records_uses() && (f.kind == hole::READ_BEFORE_WRITE || f.kind == hole::IMAGE_CONTENTS_UNPROVEN) {
                    super::live::note_image_roots(at, f.addr, &f.roots, f.bytes);
                }
                Err(f.kind)
            }
            (None, Some(e)) => Err(e),
            (None, None) => Ok(()),
        };
    }
    for f in &found {
        cx.unrun.taint_note(f.kind, f.addr, &f.roots);
    }
    carried_error(cx, err)
}

/// G487 (owner G488, unit FW2, fixlist L4): the error a carrying call's unrun-read check ends with. An error that is a proof name
/// (`resolve::carries`) is a taint and the draw runs on the inputs as they are in queue order; any other error is a descriptor that could not
/// be decoded (no resource can be made), the one allowed skip, and refuses by its own name.
fn carried_error(cx: &mut Ctx<'_>, err: Option<&'static str>) -> Result<(), &'static str> {
    match err {
        Some(name) if resolve::carries(name) => {
            cx.unrun.taint_note(name, 0, &[]);
            Ok(())
        }
        Some(name) => Err(name),
        None => Ok(()),
    }
}

fn rect_contains(outer: super::images::CoverRect, inner: super::images::CoverRect) -> bool {
    outer.0 <= inner.0 && outer.1 <= inner.1 && outer.2 >= inner.2 && outer.3 >= inner.3
}

/// The render area a draw's exact cover gives its instance: the cover in pixels, non-empty and strictly inside the scissors' area.
fn narrowed_area(rect: reads::Rect, area: super::images::CoverRect) -> Option<super::images::CoverRect> {
    let to = |v: i64| u32::try_from(v).ok();
    let cover = (to(rect.0)?, to(rect.1)?, to(rect.2)?, to(rect.3)?);
    (cover.0 < cover.2 && cover.1 < cover.3 && cover != area && rect_contains(area, cover)).then_some(cover)
}

/// An ordinary draw refused only because its cover does not hold its scissors' area (`color_cover::name::AREA`), whose cover is every
/// pixel it can reach (`coverproof::must_rect_reach`): its instance opens on the cover. VkRenderingInfo: renderArea is “the render area
/// that is affected by the render pass instance”; every sample the draw covers is inside it, so nothing it writes is lost and the pixels
/// outside are not touched (they keep their bytes, as on the console). A later draw of the wider area opens its own instance (`joins`:
/// `rect_contains(g.area, area)`). Only where a slot the narrowed proof overwrites has holes over the scissors' area (a proved LOAD
/// keeps the shared instance), with no pending clear and no depth plane (each acts on the whole render area). Cost: one hole query
/// and `prove` again, for such a draw only.
fn narrowed_cover(cx: &Ctx<'_>, g: &Group, tgt: &Targets, draw: &color_cover::Draw<'_>, slots: &[color_cover::Slot],
    feedback: &dyn Fn(vk::Image) -> bool, rect: reads::Rect, area: super::images::CoverRect,
) -> Option<(color_cover::Proof, super::images::CoverRect)> {
    let cover = narrowed_area(rect, area)?;
    if g.depth.is_some() || g.depth_clear.is_some() || g.color_clears.iter().any(Option::is_some) || tgt.layered.is_some() {
        return None;
    }
    let reads: Vec<Option<color_pass::Read>> = slots.iter().map(|s| {
        let (surface, target) = (g.colors.get(s.index).copied().flatten()?, tgt.colors[s.index]?);
        Some(color_pass::Read { surface, level: target.mip, layers: (target.first_layer(), target.layers_of(1)), samples: tgt.raster.samples })
    }).collect();
    let owed = slots.iter().zip(cx.images.color_pass_holes(&reads, area)).filter(|(_, holes)| !holes.is_empty())
        .fold(0u8, |m, (s, _)| m | 1 << s.index);
    if owed == 0 {
        return None;
    }
    let proof = color_cover::prove(&color_cover::Draw { needed: cover, ..*draw }, slots, feedback, || Ok(rect));
    (proof.draw == color_cover::name::PROVED && proof.overwrite.slots & owed == owed).then_some((proof, cover))
}

/// The render area an ordinary draw's geometry gives its instance when its overwrite proof never ran (`Group::color_overwrite`): `None`
/// where no load is owed over `area` or a pending clear needs the original area;
/// otherwise the narrow area, or the name of why not (`color_pass::reach_name` or the
/// geometry's own refusal). The narrow area is taken only when it removes the holes of at least one slot over `area`; the remaining
/// holes keep their refusal in `Plan::open`. `geometry` is asked only after the load is owed.
fn reach_narrowed(cx: &Ctx<'_>, g: &Group, tgt: &Targets, slots: &[color_cover::Slot], area: super::images::CoverRect,
    state: &EmitState,
    geometry: impl FnOnce() -> Result<(reads::Rect, bool), &'static str>,
) -> Option<Result<super::images::CoverRect, &'static str>> {
    if g.depth_clear.is_some() || g.color_clears.iter().any(Option::is_some) {
        return None;
    }
    let layers = tgt.layered.unwrap_or(1);
    let reads: [Option<color_pass::Read>; 8] = std::array::from_fn(|index| {
        let s = slots.get(index)?;
        let (surface, target) = (g.colors.get(s.index).copied().flatten()?, tgt.colors[s.index]?);
        Some(color_pass::Read { surface, level: target.mip, layers: (target.first_layer(), target.layers_of(layers)), samples: tgt.raster.samples })
    });
    let reads = &reads[..slots.len()];
    let wide = cx.images.color_pass_holes(reads, area);
    if wide.iter().all(Vec::is_empty) {
        return None;
    }
    Some((|| {
        let narrow = if g.depth.is_some() || tgt.layered.is_some() {
            color_pass::viewport_area(state, area)
        } else {
            geometry()
                .and_then(|(rect, inside)| color_pass::reach_area(rect, inside, area))
                .or_else(|_| color_pass::viewport_area(state, area))
        }?;
        color_pass::reach_gain(&wide, &cx.images.color_pass_holes(reads, narrow)).then_some(narrow).ok_or(color_pass::reach_name::NO_GAIN)
    })())
}

#[cfg(test)]
#[test]
fn a_narrowed_area_is_a_nonempty_cover_strictly_inside_the_scissors() {
    assert_eq!(narrowed_area((0, 0, 681, 98), (0, 0, 1920, 540)), Some((0, 0, 681, 98)));
    assert_eq!(narrowed_area((0, 0, 1920, 540), (0, 0, 1920, 540)), None);
    assert_eq!(narrowed_area((0, 0, 0, 98), (0, 0, 1920, 540)), None);
    assert_eq!(narrowed_area((-1, 0, 8, 8), (0, 0, 1920, 540)), None);
    assert_eq!(narrowed_area((8, 8, 1921, 16), (0, 0, 1920, 540)), None);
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

// A sole storage output requires ordinary vertex/pixel stages and no competing target, metadata or streamout writes.
fn storage_only_regs(regs: &Regs) -> bool {
    matches!(vgt::stage_set(targets::ctx(regs, 0x28B54)), Ok(vgt::StageSet::Vertex))
        && targets::cb_mode(regs) <= 1 && inert_regs(regs)
}

// These routes book the same refusal. Only the image store can prove that
// an already recorded, full partner is physically outside every writer.
#[derive(Clone, Copy)]
enum DrawStorage<'r> {
    Direct,
    Only,
    WithColor(&'r Regs),
}

impl DrawStorage<'_> {
    fn label(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Only => "storage",
            Self::WithColor(_) => "storage_with_color",
        }
    }

    fn route(self, t: &Tsharp) -> &'static str {
        draw_storage_refusal(t, !matches!(self, Self::Direct)).err().unwrap_or(self.label())
    }
}

const STORAGE_OUTPUT_REGS: [u32; 17] = [
    0x28B54, 0x28B94, 0x28808, 0x28238, 0x2823C, 0x28714, 0x28800, 0x2800C, 0x28000,
    0x28008, 0x28040, 0x28044, 0x2842C, 0x28430, 0x28434, 0x2880C, 0x28BE0,
];

fn one_color_output(regs: &Regs) -> bool {
    let ctx = |a| targets::ctx(regs, a);
    if targets::cb_mode(regs) != 1 || ctx(0x28B94) != 0 || ctx(0x28000) & !0x70 != 0 || ctx(0x28BE0) & 7 != 0
        || !matches!(vgt::stage_set(ctx(0x28B54)), Ok(vgt::StageSet::Vertex))
        || !STORAGE_OUTPUT_REGS.iter().all(|&addr| regs.proven_addr(addr))
    {
        return false;
    }
    let facts = targets::ds_regs(regs, ctx(0x28040) & 3 != 0, ctx(0x28044) & 1 != 0).facts();
    let colors = ColorSelect::of(regs, 0xff);
    !facts.z_write && !facts.s_write && !facts.clear_z && !facts.clear_s
        && (0..8).filter(|&i| colors.mask(i) != 0).count() == 1
}

// Only the pair prepared by this draw can vouch for its saved binding. The MIMG plan names all eight words
// (rdna analysis, Enc::Mimg). Reject device-resolved words, substitute descriptors and stale preparation inputs.
fn skipped_draw_storage<'r>(
    regs: &'r Regs, pair: &StagePair, stored: &[[u32; 8]], book: &UnrunBook<'_>, trace_at: Option<&At>,
) -> Result<DrawStorage<'r>, &'static str> {
    let [words] = stored else { return Err("stored_count") };
    let Some(px) = &pair.pixel else { return Err("pixel_absent") };
    if pair.deferred.is_some() { return Err("deferred_stages"); }
    if pair.copy { return Err("copy_stage"); }
    if !pair.vertex.is_inert() { return Err("vertex_writes"); }
    if px.unbounded_store.is_some() { return Err("pixel_unbounded_store"); }
    if px.gpu_res.iter().any(|g| g.written) { return Err("pixel_gpu_store"); }
    if book.run_all() { return Err("run_all"); }
    let unknown = book.unknown();
    if unknown != 0 {
        if let Some(at) = trace_at {
            crate::info!("NFRAME draw_storage veto gfx#{} unknown_writer count={unknown}", at.seq);
        }
        return Err("unknown_writer");
    }
    let route = if storage_only_regs(regs) {
        DrawStorage::Only
    } else if one_color_output(regs) {
        if let Some(why) = book.storage_group_veto() { return Err(why); }
        DrawStorage::WithColor(regs)
    } else {
        return Err("register_outputs");
    };
    let mut outputs = px.written.iter().enumerate().filter(|(_, w)| **w);
    let Some((res, _)) = outputs.next() else { return Err("pixel_no_write") };
    if outputs.next().is_some() { return Err("pixel_multiple_writes"); }
    if px.gpu_res.iter().any(|g| g.res == res) { return Err("pixel_gpu_descriptor"); }
    if px.storage_texture(res).as_ref() != Ok(words) { return Err("pixel_descriptor_mismatch"); }
    for (name, stage) in [("vertex_stale_preparation", &pair.vertex), ("pixel_stale_preparation", px)] {
        if let Some(&(base, len)) = stage.reads.iter().find(|&&(base, len)| book.covers(GuestRange { base, len })) {
            if let Some(at) = trace_at {
                crate::info!("NFRAME draw_storage veto gfx#{} {name} base={base:#x} len={len:#x}", at.seq);
            }
            return Err(name);
        }
    }
    Ok(route)
}

fn draw_storage_refusal(t: &Tsharp, bounded: bool) -> Result<(), &'static str> {
    if !bounded { return Err("direct"); }
    if super::images::is_unbound(&t.raw) { return Err("direct_unbound_words"); }
    if super::images::is_unbound_base(t.base) { return Err("direct_unbound_base"); }
    if super::images::is_null_stand_in(t.base) { return Err("direct_null_stand_in"); }
    Ok(())
}

fn refuse_draw_image(images: &mut dyn ImageStore, t: &Tsharp, route: DrawStorage<'_>) {
    if draw_storage_refusal(t, !matches!(route, DrawStorage::Direct)).is_ok() {
        match route {
            DrawStorage::Only => return images.refused_storage_write(t),
            DrawStorage::WithColor(regs) => return images.refused_storage_with_colors(t, regs),
            DrawStorage::Direct => {}
        }
    }
    let (lo, hi) = super::images::view_range(t);
    images.refused_write_levels(t.base, lo, hi, super::images::texture_layers(&t.raw));
}

/// Opt-in receipts for refused graphics draws. No GPU reads or new preparation.
#[derive(Clone, Copy)]
enum SkippedDrawStorageSelect {
    Sequence(u64, u64),
    Packet(u64),
    PacketMask { value: u64, mask: u64 },
}

impl SkippedDrawStorageSelect {
    fn parse(s: &str) -> Option<Self> {
        if let Some(hex) = s.strip_prefix("0x") {
            if let Some((value, mask)) = hex.split_once("/0x") {
                let value = u64::from_str_radix(value, 16).ok()?;
                let mask = u64::from_str_radix(mask, 16).ok()?;
                return (mask != 0 && value & !mask == 0 && value % 4 == 0)
                    .then_some(Self::PacketMask { value, mask });
            }
            let packet = u64::from_str_radix(hex, 16).ok()?;
            return (packet != 0 && packet % 4 == 0).then_some(Self::Packet(packet));
        }
        let (lo, hi) = s.split_once("..").unwrap_or((s, s));
        let (lo, hi) = (lo.parse::<u64>().ok()?, hi.parse::<u64>().ok()?);
        (lo != 0 && lo <= hi && hi - lo < 64 && hi < (1 << super::compute::CMD_SEQ_BITS))
            .then_some(Self::Sequence(lo, hi))
    }

    fn matches(self, at: &At) -> bool {
        at.queue == crate::gpu::GFX && match self {
            Self::Sequence(lo, hi) => (lo..=hi).contains(&at.seq),
            Self::Packet(packet) => at.packet == packet,
            Self::PacketMask { value, mask } => at.packet & mask == value,
        }
    }

    fn selected(at: &At) -> Option<Self> {
        static SELECT: std::sync::OnceLock<Option<SkippedDrawStorageSelect>> = std::sync::OnceLock::new();
        let choice = *SELECT.get_or_init(|| {
            std::env::var("DS_LIVE_DRAW_STORAGE_TRACE").ok().as_deref().and_then(Self::parse)
        });
        choice.filter(|s| s.matches(at))
    }

    fn has_candidate(self, pair: Option<&StagePair>) -> bool {
        if !matches!(self, Self::PacketMask { .. }) {
            return true;
        }
        pair.is_some_and(|pair| {
            std::iter::once(&pair.vertex).chain(pair.pixel.iter()).any(|io| {
                io.bindings.iter().any(|b| matches!(b.kind, BindingKind::StorageImage(_) | BindingKind::StorageImageMips(_)))
                    || io.gpu_res.iter().any(|g| g.written && g.kind == resolve::Kind::Image)
                    || io.resources.iter().enumerate().any(|(res, r)| {
                        io.is_written(res) && matches!(r, Resolved::Image(_) | Resolved::ImageTable(_))
                    })
            })
        })
    }

    fn take(self, pair: Option<&StagePair>) -> bool {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        const MAX_COMMANDS: usize = 8;
        COUNT.load(Relaxed) < MAX_COMMANDS
            && self.has_candidate(pair)
            && COUNT.fetch_add(1, Relaxed) < MAX_COMMANDS
    }
}

const DRAW_STORAGE_TRACE_ROWS: usize = 32;

#[cfg(test)]
#[test]
fn skipped_draw_storage_selector_is_bounded_and_gfx_only() {
    let mut at = At { queue: crate::gpu::GFX, seq: 89_263, submit: 481, packet: 0x1005e01838 };
    for select in ["89263", "89260..89265", "0x1005e01838"] {
        let select = SkippedDrawStorageSelect::parse(select).unwrap();
        assert!(select.matches(&at));
        at.queue = 56;
        assert!(!select.matches(&at));
        at.queue = crate::gpu::GFX;
    }
    assert!(!SkippedDrawStorageSelect::parse("89262").unwrap().matches(&at));
    assert!(!SkippedDrawStorageSelect::parse("0x1005e0183c").unwrap().matches(&at));
    let mask = SkippedDrawStorageSelect::parse("0x1838/0xffff").unwrap();
    for packet in [0x1006301838, 0x1005c01838, 0x1005e01838] {
        at.packet = packet;
        assert!(mask.matches(&at));
    }
    at.packet += 4;
    assert!(!mask.matches(&at));
    assert!(!mask.has_candidate(None));
    for invalid in ["", "0", "0x0", "0x1005e01839", "4..3", "1..65", "89263,89264", "1099511627776",
        "0x1838/0x0", "0x1838/0xff", "0x1839/0xffff"] {
        assert!(SkippedDrawStorageSelect::parse(invalid).is_none(), "{invalid}");
    }
}

#[cfg(test)]
#[test]
fn skipped_draw_storage_veto_keeps_the_same_refusal_routes() {
    let mut regs = Regs::new();
    assert!(regs.write_by_addr(0x28B54, 0x0200_2000));
    assert!(regs.write_by_addr(0x28808, 0));
    assert!(regs.write_by_addr(0x28000, 0));
    assert!(regs.write_by_addr(0x28B94, 0));
    let words = [280989696, 3295674368, 10600735, 2444234668, 0, 7340032, 1887109120, 1108611];
    let mut pixel = StageIo::of_plan(2, &Default::default(), false);
    pixel.resources.push(Resolved::Image(Tsharp::decode(&words)));
    pixel.written.push(true);
    let mut pair = StagePair {
        vertex: StageIo::of_plan(1, &Default::default(), false),
        pixel: Some(pixel), instance: Instance::NoSlot, header: None, slot_check: None,
        key: None, key_indirect: None, key_rt: None, key_rt_indirect: None, deferred: None,
        presence: 0, pixel_off: None, copy: false,
    };
    let book = UnrunBook::live();
    let mask = SkippedDrawStorageSelect::parse("0x1838/0xffff").unwrap();
    assert!(mask.has_candidate(Some(&pair)));
    assert!(!mask.has_candidate(Some(&pair.without_pixel())));
    assert_eq!(skipped_draw_storage(&regs, &pair, &[words], &book, None).map(DrawStorage::label), Ok("storage"));
    let t = Tsharp::decode(&words);
    assert_eq!(draw_storage_refusal(&t, true), Ok(()));
    assert_eq!(draw_storage_refusal(&t, false), Err("direct"));
    assert!(draw_storage_refusal(&Tsharp::decode(&[0; 8]), true).is_err());
    assert_eq!(skipped_draw_storage(&regs, &pair, &[words, words], &book, None).map(DrawStorage::label), Err("stored_count"));
    pair.pixel.as_mut().unwrap().written.push(true);
    assert_eq!(skipped_draw_storage(&regs, &pair, &[words], &book, None).map(DrawStorage::label), Err("pixel_multiple_writes"));
    pair.pixel.as_mut().unwrap().written.pop();
    assert!(regs.write_by_addr(0x28B94, 1));
    assert_eq!(skipped_draw_storage(&regs, &pair, &[words], &book, None).map(DrawStorage::label), Err("register_outputs"));
    assert!(regs.write_by_addr(0x28B94, 0));
    // The color selector and descriptor of a skipped draw. A second output
    // is a candidate for a combined bound, never the sole-storage shortcut.
    let mut color = Regs::new();
    for (a, v) in STORAGE_OUTPUT_REGS.into_iter().zip([
        0x02002000, 0, 0x00cc0010, 0xffffffff, 0xf, 4, 0x2002f3, 0, 0,
        0, 0xa0000183, 0x20000181, 0, 0x1ff4040, 0x1ff4040, 0x1410, 0,
    ]) {
        assert!(color.write_by_addr(a, v));
    }
    assert!(!storage_only_regs(&color));
    assert!(one_color_output(&color));
    let shared = super::issue::seam::LiveBook::default();
    let mut delta = Unrun::default();
    {
        let live = UnrunBook::live_call(&shared, &mut delta);
        let prove = |c: &Regs| skipped_draw_storage(c, &pair, &[words], &live, None).map(DrawStorage::label);
        assert_eq!(prove(&color), Ok("storage_with_color"));
        for (addr, value) in [(0x28B94, 1), (0x28000, 1), (0x28BE0, 1), (0x28808, 0x40)] {
            let old = targets::ctx(&color, addr);
            assert!(color.write_by_addr(addr, value));
            assert_eq!(prove(&color), Err("register_outputs"));
            assert!(color.write_by_addr(addr, old));
        }
        assert!(color.write_by_addr(0x28714, 0x44));
        assert!(color.write_by_addr(0x2823c, 0xff));
        assert_eq!(prove(&color), Err("register_outputs"));
        assert!(color.write_by_addr(0x2823c, 0xf));
    }
    assert_eq!(skipped_draw_storage(&color, &pair, &[words], &book, None).map(DrawStorage::label), Err("not_live"));
    delta.device_ranged("test_draw_unbounded");
    let live = UnrunBook::live_call(&shared, &mut delta);
    assert_eq!(skipped_draw_storage(&color, &pair, &[words], &live, None).map(DrawStorage::label), Err("unbounded_writer"));
    let mut earlier = Unrun::default();
    earlier.note(GuestRange { base: 0x10000, len: 16 });
    pair.vertex.reads.push((0x10008, 4));
    assert_eq!(skipped_draw_storage(&regs, &pair, &[words], &UnrunBook::replay(&mut earlier), None).map(DrawStorage::label),
        Err("vertex_stale_preparation"));
}

#[cold]
fn trace_skipped_draw_storage_stage(at: &At, name: &str, io: &StageIo, storage: DrawStorage<'_>) {
    const LIMIT: usize = DRAW_STORAGE_TRACE_ROWS;
    let writes = io.written.iter().filter(|&&w| w).count();
    let gpu_writes = io.gpu_res.iter().filter(|g| g.written).count();
    let bindings = io.bindings.iter().filter(|b| {
        matches!(b.kind, BindingKind::StorageImage(_) | BindingKind::StorageImageMips(_))
            || b.kind_resource().is_some_and(|res| io.is_written(res))
    });
    let bindings_count = bindings.clone().count();
    crate::info!(
        "NFRAME draw_storage stage gfx#{} {name} hash={:016x} inert={} unbounded={:?} writes={writes} gpu_writes={gpu_writes} tracked_reads={} outputs_truncated={} bindings={bindings_count}",
        at.seq, io.code_hash, io.is_inert(), io.unbounded_store, io.reads.len(),
        writes > LIMIT || io.gpu_res.len() > LIMIT || bindings_count > LIMIT,
    );
    for binding in bindings.take(LIMIT) {
        crate::info!("NFRAME draw_storage binding gfx#{} {name} slot={} kind={:?}", at.seq, binding.binding, binding.kind);
    }
    for (res, _) in io.written.iter().enumerate().filter(|(_, w)| **w).take(LIMIT) {
        let gpu = io.gpu_res.iter().any(|g| g.res == res);
        match io.resources.get(res) {
            Some(Resolved::Buffer(v)) => {
                crate::info!("NFRAME draw_storage output gfx#{} {name} res={res} gpu={gpu} buffer={:08x?}", at.seq, v.raw);
            }
            Some(Resolved::Global(base, len)) => {
                crate::info!("NFRAME draw_storage output gfx#{} {name} res={res} gpu={gpu} global={base:#x} len={len:x?}", at.seq);
            }
            Some(Resolved::Image(t)) => {
                let route = if gpu { "unknown_gpu" } else { storage.route(t) };
                crate::info!("NFRAME draw_storage output gfx#{} {name} res={res} gpu={gpu} image={:08x?} base={:#x} stage_refusal={route}", at.seq, t.raw, t.base);
            }
            Some(Resolved::ImageTable(entries)) => {
                let words = entries.iter().take(LIMIT).map(|entry| entry.as_ref().map(|t| t.raw));
                crate::info!("NFRAME draw_storage output gfx#{} {name} res={res} gpu={gpu} table_len={} truncated={} words={:08x?}",
                    at.seq, entries.len(), entries.len() > LIMIT, DebugIter(words));
            }
            Some(Resolved::Sampler(words)) => {
                crate::info!("NFRAME draw_storage output gfx#{} {name} res={res} gpu={gpu} sampler={words:08x?}", at.seq);
            }
            None => {
                crate::info!("NFRAME draw_storage output gfx#{} {name} res={res} gpu={gpu} unresolved", at.seq);
            }
        }
    }
    for g in io.gpu_res.iter().filter(|g| g.written || io.is_written(g.res)).take(LIMIT) {
        // A GPU word reports its source. Its evaluated value is unavailable on the CPU.
        let words = g.words.iter().take(LIMIT).map(|word| match word {
            resolve::Src::Known(value) => (Some(*value), None),
            resolve::Src::Chain(chain) => (None, Some((chain.base, chain.ops.len()))),
        });
        crate::info!(
            "NFRAME draw_storage gpu gfx#{} {name} res={} written={} kind={:?} table={} word_count={} truncated={} known_or_chain_base_ops={:x?}",
            at.seq, g.res, g.written, g.kind, g.table, g.words.len(), g.words.len() > LIMIT, DebugIter(words),
        );
    }
    // The predicate above reports the first actual stale range. Sampling the
    // others would record a second blocked shared read in the live book.
    crate::info!("NFRAME draw_storage read_sample gfx#{} {name} truncated={} base_len={:x?}",
        at.seq, io.reads.len() > LIMIT, &io.reads[..io.reads.len().min(LIMIT)]);
}

struct DebugIter<I>(I);

impl<I: Iterator + Clone> std::fmt::Debug for DebugIter<I>
where I::Item: std::fmt::Debug {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.0.clone()).finish()
    }
}

#[cold]
fn trace_skipped_draw_storage(
    at: &At, regs: &Regs, pair: Option<&StagePair>, stored: &[[u32; 8]], book: &UnrunBook<'_>,
    proof: Result<DrawStorage<'_>, &'static str>, refusal: &Skip, prepared: bool, prepare_err: Option<&str>,
) {
    let verdict = proof.map(DrawStorage::label);
    let ctx = |addr| targets::ctx(regs, addr);
    let ds = targets::ds_regs(regs, ctx(0x28040) & 3 != 0, ctx(0x28044) & 1 != 0).facts();
    let color = ColorSelect::of(regs, 0xff);
    let mask = std::array::from_fn::<_, 8, _>(|i| color.mask(i));
    let register_words = STORAGE_OUTPUT_REGS.map(|addr| (addr, ctx(addr), regs.proven_addr(addr)));
    crate::info!(
        "NFRAME draw_storage prebook gfx#{} submit={} packet={:#x} refusal={} detail={:?} prepared={prepared} prepare_err={prepare_err:?} output_proof={verdict:?} stored_count={} stored_truncated={} stored={:08x?} run_all={} unknown_sample={} stage_set={:?} cb_mode={} inert_regs={} color_mask={mask:x?} z_s_clear_z_s={:?} regs_addr_word_proven={register_words:x?}",
        at.seq, at.submit, at.packet, refusal.name, refusal.detail, stored.len(), stored.len() > DRAW_STORAGE_TRACE_ROWS,
        &stored[..stored.len().min(DRAW_STORAGE_TRACE_ROWS)], book.run_all(), book.unknown(),
        vgt::stage_set(ctx(0x28B54)), targets::cb_mode(regs), inert_regs(regs),
        (ds.z_write, ds.s_write, ds.clear_z, ds.clear_s),
    );
    if let Some(pair) = pair {
        crate::info!(
            "NFRAME draw_storage pair gfx#{} vertex={:016x} pixel={:016x?} pixel_off={:016x?} copy={} deferred={:?} keys={:016x?}",
            at.seq, pair.vertex.code_hash, pair.pixel.as_ref().map(|p| p.code_hash), pair.pixel_off, pair.copy, pair.deferred,
            [pair.key, pair.key_indirect, pair.key_rt, pair.key_rt_indirect],
        );
        trace_skipped_draw_storage_stage(at, "vertex", &pair.vertex, DrawStorage::Direct);
        if let Some(pixel) = &pair.pixel {
            trace_skipped_draw_storage_stage(at, "pixel", pixel, proof.unwrap_or(DrawStorage::Direct));
        }
    }
}

/// A skipped stage's stores: the range of each buffer it stores to, the memory of each storage image, and the image
/// named to the image store. A pointer store, an unbounded buffer or an image whose extent is not modelled cannot be
/// bounded: `unknown`, with its cause.
fn note_stage_writes(io: &StageIo, storage: DrawStorage<'_>, cx: &mut Ctx<'_>, unknown: &mut super::issue::seam::Unknowns) {
    // A flat, scratch, global-by-VGPR or GDS write has no descriptor in the plan: nothing bounds it.
    if let Some(why) = io.unbounded_store {
        unknown.get_or_insert(why);
    }
    for (res, w) in io.written.iter().enumerate() {
        if !*w {
            continue;
        }
        // A resource the device resolves (`gpu_res`) was written where only the device knows: the draw is a device-ranged writer.
        if io.gpu_res.iter().any(|g| g.res == res) {
            unknown.get_or_insert(super::compute::refusal::DESC_GPU_WRITTEN_STORE);
            continue;
        }
        match io.resources.get(res) {
            Some(Resolved::Buffer(_) | Resolved::Global(..)) => match io.buffer(res) {
                Ok((range, _, _)) if range.len > 0 => cx.unrun.note(range),
                Ok(_) => {}
                Err(why) => {
                    // fixlive5b: a store through a base of unproven extent could have written only where the game's own mapping runs from the base.
                    let base = match io.resources.get(res) {
                        Some(Resolved::Buffer(v)) => Some(v.base),
                        Some(Resolved::Global(base, _)) => Some(*base),
                        _ => None,
                    };
                    let cause = match why {
                        refusal::BUFFER_UNBOUNDED => "stage_store_buffer_unbounded",
                        refusal::BUFFER_UNBOUNDED_GLOBAL => "stage_store_pointer",
                        _ => why,
                    };
                    match base {
                        Some(base) if matches!(why, refusal::BUFFER_UNBOUNDED | refusal::BUFFER_UNBOUNDED_GLOBAL) => {
                            let (arena, images) = (cx.io.arena, &*cx.images);
                            unknown.bounded(&mut cx.unrun, cause, base, || super::ptrext::pointer_extent(arena, images, base, true, None).map(|bound| bound.len));
                        }
                        _ => unknown.get_or_insert(cause),
                    }
                }
            },
            Some(Resolved::Image(t)) => {
                refuse_draw_image(cx.images, t, storage);
                cx.images.unrun_texture_write(&t.raw);
                cx.unrun.taint_image(t.base, taint::ALL);
                // (A 3D UAV T# of a level above 0 stores into the volume the image store holds, as a dispatch's does: `images::texture_write_span`, covdesc2t5.)
                match super::images::texture_write_span(&*cx.images, &t.raw) {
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
fn note_target_writes(regs: &Regs, cx: &mut Ctx<'_>, unknown: &mut super::issue::seam::Unknowns, rect: taint::Rect, color_area: Option<taint::Rect>) {
    use targets::ctx;
    let msaa = ctx(regs, 0x28BE0) & 7 != 0;
    let cb_mode = (ctx(regs, 0x28808) >> 4) & 7;
    #[cfg(feature = "live5-timing")]
    let _tc = super::live5time::part(super::live5time::Part::TColor);
    let sel = ColorSelect::of(regs, 0xFF);
    if cb_mode > 1 {
        // A decompress or fast-clear eliminate pass rewrites the colour metadata of any bound target: every slot's DCC is void.
        for i in 0..8u32 {
            cx.images.unrun_target_write(regs, Some(i));
        }
        unknown.get_or_insert("target_cb_mode");
    } else if cb_mode == 1 {
        for i in 0..8usize {
            if sel.mask(i) == 0 {
                continue;
            }
            {
                #[cfg(feature = "live5-timing")]
                let _t = super::live5time::part(super::live5time::Part::TImages);
                cx.images.unrun_target_write(regs, Some(i as u32));
            }
            match super::images::color_target_spec(regs, i as u32) {
                Ok(spec) => {
                    {
                        #[cfg(feature = "live5-timing")]
                        let _t = super::live5time::part(super::live5time::Part::TImages);
                        let layers = spec.store_layers();
                        if let Some(area) = color_area {
                            cx.images.refuse_color_area(spec.base, spec.mip, layers, area);
                        } else {
                            cx.images.refused_color_target(&spec, regs, i as u32);
                        }
                    }
                    #[cfg(feature = "live5-timing")]
                    let _t = super::live5time::part(super::live5time::Part::TTaint);
                    cx.unrun.taint_image(spec.base, color_area.unwrap_or(rect));
                    #[cfg(feature = "live5-timing")]
                    drop(_t);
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
    #[cfg(feature = "live5-timing")]
    drop(_tc);
    #[cfg(feature = "live5-timing")]
    let _td = super::live5time::part(super::live5time::Part::TDepth);
    let (zinfo, sinfo) = (ctx(regs, 0x28040), ctx(regs, 0x28044));
    let (depth_bound, stencil_bound) = (zinfo & 3 != 0, sinfo & 1 != 0);
    if depth_bound || stencil_bound {
        let f = targets::ds_regs(regs, depth_bound, stencil_bound).facts();
        if f.z_write || f.s_write || f.clear_z || f.clear_s {
            {
                #[cfg(feature = "live5-timing")]
                let _t = super::live5time::part(super::live5time::Part::TDepthImages);
                cx.images.unrun_target_write(regs, None);
            }
            match super::images::depth_target_spec(regs) {
                Ok(spec) => {
                    {
                        #[cfg(feature = "live5-timing")]
                        let _t = super::live5time::part(super::live5time::Part::TDepthImages);
                        // The aspects the refused writer would have written (`DsRegs::facts`, the draw's own decision): a depth-only writer leaves
                        // the stencil aspect's rows alone (`heldstencil.rs`).
                        let mut aspects = vk::ImageAspectFlags::empty();
                        if f.z_write || f.clear_z {
                            aspects |= vk::ImageAspectFlags::DEPTH;
                        }
                        if f.s_write || f.clear_s {
                            aspects |= vk::ImageAspectFlags::STENCIL;
                        }
                        cx.images.refused_depth_levels(spec.base, spec.mip, spec.mip, (spec.slice, spec.slice_count), aspects);
                    }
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
    instance_location::<false>(pair, InstanceLocation::IndirectPacket(start_loc)).value
        .map(|slot| slot.is_some())
}

impl DrawLane {
    pub fn new(dev: Box<dyn DrawDevice>, stages: Box<dyn Stages>) -> DrawLane {
        Self::with_census(dev, stages)
    }

    /// `live_shared` for the running game: the stage decode finds the shader objects through the process's mapped guest memory (no saved
    /// registry: there is no save), the shared store's keys made with the live store's facts (`savedstore::store_key_facts`), the ones the
    /// capture makes keys with.
    pub fn live_shared_mapped() -> Result<DrawLane, String> {
        Ok(Self::native_live(Box::new(VkDraw::new()?)))
    }

    /// The live lane: three frames in flight of the data ring, set pool and resolver (`live_draw::LiveDrawDev`), the leaf its device shares
    /// with the gfx recorder, the gfx queue's timeline, and the stage decode over the process's mapped guest memory (as `live_shared_mapped`).
    pub fn live_engine(leaf: Arc<super::live_draw::RenderLeaf>, clock: Box<dyn super::live_draw::Timeline>) -> Result<DrawLane, String> {
        let segs = (0..super::live_draw::SEGMENTS).map(|_| VkDraw::new()).collect::<Result<Vec<_>, _>>()?;
        let dev = super::live_draw::LiveDrawDev::new(segs, leaf, clock);
        Ok(Self::native_live(Box::new(dev)))
    }

    fn native_live(dev: Box<dyn DrawDevice>) -> Self {
        let stages = super::stagedecode::NativeStages::with_device(true, super::savedstore::store_key_facts());
        let mut lane = Self::new(dev, Box::new(stages));
        lane.publish_writes = true;
        lane
    }
}

impl<C: allwhy::Census, P: PicturePolicy, W: allwhy::what_if::Policy> DrawLane<C, P, W> {
    fn with_census(dev: Box<dyn DrawDevice>, stages: Box<dyn Stages>) -> Self {
        Self { picture_policy: std::marker::PhantomData, census: Default::default(), indirect_trace: None, overlay_trace: None, dev, stages, group: None, publish_writes: false, carried_regs: Vec::new(), draw_writes: Default::default(), clear_writes: Default::default(), last: None, scratch_seen: Vec::new(), #[cfg(feature = "loop-watchdog")] wd: WatchdogBook::default(), stored: Vec::new(), named: BTreeSet::new(), wrote: reads::Wrote::default(), bindless_in: None, at_rec: None, vin: None, stood: Vec::new(), refill_breaks: 0, tess: tess::TessLane::default() }
    }

    /// The saved-frame consumer uses the session's census policy through stage preparation.
    pub(super) fn on_replay(shared_keys: bool, registry: Arc<super::issue::sched::SavedRegistry>) -> Result<Self, String> {
        let stages = super::stagedecode::NativeStages::<C>::on_saved(
            shared_keys, super::stagedecode::DeviceFacts::of_device(), registry,
        );
        Ok(Self::with_census(Box::new(VkDraw::new()?), Box::new(stages)))
    }

    pub(super) fn set_overlay_trace(&mut self, trace: Option<Arc<overlay_trace::Trace>>) {
        self.overlay_trace = trace;
    }

    /// `--run-all` (the replay's test side): the stage preparation reads a word the save does not prove as the arena holds it, and
    /// the lane taints the draw instead of refusing it. Off by default.
    pub fn set_run_all(&mut self, on: bool) {
        self.stages.set_run_all(on);
    }

    /// A draw the live engine does not run (M3 slice 1: draws are not recorded yet): nothing of it is recorded, what it would
    /// have written goes on the book exactly as a skipped replay draw's does (its stages' stores, its targets), and the hole
    /// `name` is named at the draw. The verdict for the rows.
    pub fn not_run(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, name: &'static str) -> Verdict {
        self.note_skipped_writes::<false>(at, c, cx, None, DrawStorage::Direct, name, taint::ALL, None);
        let mut h = Hole::new(name, c.at);
        h.at = Some(*at);
        cx.io.holes.hole(h);
        Verdict::Skip(name)
    }

    /// A live engine's flip: the frame's instance and state are dropped (the batch ended at the flip, and with it the instance), what the
    /// lane keeps per frame starts over (the same as `begin_frame`, which the live device must not run: it would start a ring over that the
    /// device may still read), and the device moves to its next frame's resources.
    pub fn live_flip(&mut self) {
        self.end_group();
        self.last = None;
        self.bindless_in = None;
        self.at_rec = None;
        self.vin = None;
        self.named.clear();
        self.stages.begin_frame();
        self.dev.flipped();
    }

    /// The leaf of the live device (None: the replay's).
    pub fn device_leaf(&self) -> Option<Arc<super::live_draw::RenderLeaf>> {
        self.dev.leaf()
    }

    /// A live engine's non-draw command on the gfx queue (a dispatch): the replay's `close`, without a context.
    pub fn live_close(&mut self) {
        self.end_group();
        self.last = None;
        self.bindless_in = None;
        self.at_rec = None;
        self.vin = None;
    }

    /// Whether a draw group is open (a rendering instance, when it has begun one): it draws into its surfaces after the call that began it.
    pub fn is_open(&self) -> bool {
        self.group.is_some()
    }

    /// The draws of this frame that ended the open group because a use of it owed a refill (the cost line of `images/refill.rs`).
    pub fn refill_breaks(&self) -> u64 {
        self.refill_breaks
    }

    fn check_recording(&mut self, cb: vk::CommandBuffer, recording: u64) {
        let key = (cb, recording);
        if self.at_rec != Some(key) {
            self.last = None;
            self.bindless_in = None;
            self.vin = None;
            self.at_rec = Some(key);
        }
    }

    /// Ends the rendering instance of the open group and keeps the group (its targets and declared uses): `open_group` begins
    /// the instance again.
    fn pause_group(&mut self) -> bool {
        pause_group_of(&mut *self.dev, &mut self.group)
    }

    #[inline]
    fn admit_empty_item<Q: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, Q>, item: Item,
    ) -> Result<EmptyBuffer, &'static str> {
        admit_empty_buffer(evaluation, matches!(item, Item::Address { .. }), self.dev.null_descriptors())
    }

    /// Empty buffer address items use the zero-page path. Descriptor items
    /// need the device's null-descriptor offer.
    #[inline]
    fn empty_buffer<const OBSERVE: bool>(&self, item: Item) -> DrawDecision<EmptyBuffer> {
        let result = self.admit_empty_item(&mut rdna::seal::Evaluation::off(), item);
        DrawDecision::new::<OBSERVE>(DrawGate::EmptyBuffer, result)
    }

    /// Serve the guest bytes of any image newer than a buffer-like read.
    /// An owed copy cannot be recorded inside a rendering instance.
    fn serve_images(&mut self, cx: &mut Ctx<'_>, r: GuestRange) -> Result<(), &'static str> {
        if r.len == 0 || !cx.images.guest_sync_owed(cx.io.arena, r) {
            return Ok(());
        }
        self.pause_group();
        super::compute::serve_images(cx, r)
    }

    fn end_group(&mut self) {
        if let Some(g) = self.group.take() {
            if g.rendering {
                self.dev.end_tracked_rendering(g.cb, g.color_end.as_ref());
                if let Some(pass) = g.overlay_pass {
                    pass.end("close");
                }
            }
        }
    }

    /// A skipped draw recorded nothing. Everything it would have written goes on the walk's book (`Unrun`), from its
    /// registers and its prepared stages (no execution): the surfaces it would have drawn into (every colour slot its
    /// registers could write, whatever its pixel stage exports, and the depth surface when it writes depth) are named
    /// to the image store, so a later read of one is `read_before_write` and the display is not counted as written by
    /// it, and their memory goes on the book; the buffer and image ranges its stages store to go on the book. Only
    /// what cannot be known (stages that did not prepare, an unbounded or pointer store, a target whose extent is not
    /// modelled) raises `unknown`, with its cause.
    fn note_skipped_writes<const REPORT: bool>(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, prepared: Option<&StagePair>, storage: DrawStorage<'_>, refusal_name: &'static str, rect: taint::Rect, visit: Option<&mut DrawVisit<'_>>) {
        let fresh;
        // A stage whose code stores nothing names nothing here, and the stages are not prepared for a draw that does not run when
        // neither stage of it stores (the code's own fact, kept by its hash): what a native engine would not decode for work it
        // does not do. A stage that stores, or whose code cannot be read as a closed program, is prepared as it was.
        let stages_store_nothing = prepared.is_none()
            && refusal_name != refusal::STAGE_PREPARE_FAILED
            && self.stages.stores_nothing(c.regs, &StageMem { arena: cx.io.arena, images: &*cx.images, sub: cx.io.arena.submission(at.queue, at.submit), shaders: Some(cx.shaders) });
        let pair = match prepared {
            Some(p) => Some(p),
            None if refusal_name == refusal::STAGE_PREPARE_FAILED => None,
            None if stages_store_nothing => None,
            None => match {
                #[cfg(feature = "live5-timing")]
                let _t = super::live5time::part(super::live5time::Part::Prepare);
                self.stages.prepare(c.regs, &StageMem { arena: cx.io.arena, images: &*cx.images, sub: cx.io.arena.submission(at.queue, at.submit), shaders: Some(cx.shaders) })
            } {
                Ok(p) => {
                    fresh = p;
                    Some(&fresh)
                }
                Err(_) => None,
            },
        };
        let mut unknown = super::issue::seam::Unknowns::default();
        match pair {
            Some(p) => {
                #[cfg(feature = "live5-timing")]
                let _t = super::live5time::part(super::live5time::Part::StageWrites);
                note_stage_writes(&p.vertex, DrawStorage::Direct, cx, &mut unknown);
                if let Some(px) = &p.pixel {
                    note_stage_writes(px, storage, cx, &mut unknown);
                }
            }
            None if stages_store_nothing => {}
            None => {
                #[cfg(feature = "live5-timing")]
                let _t = super::live5time::part(super::live5time::Part::CodeWrites);
                self.note_code_writes(at, c, cx, &mut unknown)
            }
        }
        {
            #[cfg(feature = "live5-timing")]
            let _t = super::live5time::part(super::live5time::Part::TargetWrites);
            note_target_writes(c.regs, cx, &mut unknown, rect, None);
        }
        // One command, one unknown: the first thing about it that cannot be bounded.
        note_writer_coverage::<REPORT>(&mut cx.unrun, unknown.cause(), unknown.is_bounded(), visit);
    }

    /// A skipped draw whose stages did not prepare: what its stages' code writes, from the code alone (a replay only;
    /// the live engine runs every command). A stage with no store writes nothing. A write no descriptor bounds, a
    /// resource that cannot be bounded (a pointer, an image table, an unbounded V#, an image whose extent is not
    /// modelled) and a descriptor word that cannot be read raise `unknown` under their own names; a code that cannot
    /// be read or analysed raises `draw_stages_unprepared` (or the cause `code_only` names).
    fn note_code_writes(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, unknown: &mut super::issue::seam::Unknowns) {
        if !cx.unrun.is_replay() {
            unknown.set("draw_stages_unprepared");
            return;
        }
        let stores = match self.stages.code_only(c.regs, &StageMem { arena: cx.io.arena, images: &*cx.images, sub: cx.io.arena.submission(at.queue, at.submit), shaders: Some(cx.shaders) }) {
            Ok(s) => s,
            Err(why) => {
                unknown.set(why.refusal);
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
            let guest = super::guest::Guest { arena: cx.io.arena, stale: &Default::default(), unrun: cx.unrun.book(), blanket: false, log: None, sub: cx.io.arena.submission(at.queue, at.submit), lax: None, watch: () };
            for s in &stores {
                let mut w = [0u32; 8];
                let mut unread: Option<&'static str> = None;
                for (k, p) in s.dwords.iter().take(8).enumerate() {
                    match guest.prov(p, &s.user, s.code_base) {
                        Ok(v) => w[k] = v,
                        Err(e) => {
                            // A store's descriptor word a shader of the frame wrote: the write goes where the device resolves, which the CPU cannot bound.
                            unread.get_or_insert(if e.verdict == super::compute::refusal::DESC_NOT_PROVEN {
                                save_kind_name(&e.hole)
                            } else if e.verdict == super::compute::refusal::DESC_GPU_WRITTEN_LOAD {
                                super::compute::refusal::DESC_GPU_WRITTEN_STORE
                            } else {
                                e.verdict
                            });
                        }
                    }
                }
                if let Some(e) = unread {
                    unknown.get_or_insert(e);
                    continue;
                }
                match s.kind {
                    rdna::analysis::ResKind::Buffer => {
                        // (A store through an unbound V#, FORMAT 0, is dropped: no records, `Vsharp::decode_bound`.)
                        let v = crate::gpu::desc::Vsharp::decode_bound(&w);
                        let len = if super::fmtbuf::swizzled(&v) || v.unmapped_field().is_some() {
                            None
                        } else {
                            super::ranges::linear_bytes(&v, s.proven_extent.map(|end| (end, s.proven_index)))
                        };
                        match len.and_then(|len| super::ranges::guest_range(v.base, len).ok()) {
                            Some(r) if r.len == 0 => {}
                            Some(r) => found.push(Store::Buffer(r)),
                            // (a replay's code-only read: a replay keeps no reach, `Unknowns::bounded` is for a live call's stores)
                            None => { unknown.get_or_insert("stage_store_buffer_unbounded"); }
                        }
                    }
                    rdna::analysis::ResKind::Image => found.push(Store::Image(w)),
                    rdna::analysis::ResKind::Global => {
                        let range = super::guest::pointer_address(u64::from(w[0]) | (u64::from(w[1]) << 32)).ok()
                            .zip(s.proven_extent.map(u64::from))
                            .and_then(|(base, len)| super::ranges::guest_range(base, len).ok());
                        if let Some(range) = range {
                            found.push(Store::Buffer(range));
                        } else {
                            unknown.get_or_insert("stage_store_pointer");
                        }
                    }
                    rdna::analysis::ResKind::ImageTable => { unknown.get_or_insert("stage_store_image_table"); }
                    rdna::analysis::ResKind::Sampler => {}
                }
            }
        }
        // Count the original outputs, including stores whose descriptor words failed above.
        let sole = stores.len() == 1 && stores[0].dwords.len() == 8 && !cx.unrun.run_all()
            && cx.unrun.unknown() == 0 && storage_only_regs(c.regs);
        for s in found {
            match s {
                Store::Buffer(r) => cx.unrun.note(r),
                Store::Image(w) => {
                    // The levels and layers the T# reaches (a store names its level from the T#'s base level, and a mip store up to its
                    // last level: RDNA2 ISA, image instructions), as a refused dispatch's store is named.
                    let d = Tsharp::decode(&w);
                    refuse_draw_image(cx.images, &d, if sole { DrawStorage::Only } else { DrawStorage::Direct });
                    cx.images.unrun_texture_write(&w);
                    match super::images::texture_write_span(&*cx.images, &w) {
                        Ok(r) => cx.unrun.note_image(r),
                        Err(why) => { unknown.get_or_insert(why); }
                    }
                }
            }
        }
    }

    #[inline]
    fn check_index_range<const OBSERVE: bool>(
        &self, arena: &dyn super::issue::seam::Arena, index: Place, visit: Option<&mut DrawVisit<'_>>,
    ) -> Result<(), Skip> {
        let sized = self.dev.sized_index_binding();
        if OBSERVE && let Some(mut evaluation) = visit.and_then(|visit| survey_seal::index_binding(visit, sized)) {
            admit_index_binding(&mut evaluation, arena, Some(index), sized)
        } else {
            admit_index_binding(&mut rdna::seal::Evaluation::off(), arena, Some(index), sized)
        }
        .expect("index is placed")
    }

    #[inline]
    fn index_binding_proof(&self, arena: &dyn super::issue::seam::Arena, index: Option<Place>) -> Option<Result<(), Skip>> {
        self.index_binding_proof_check::<false>(arena, index).value
    }

    #[inline]
    fn index_binding_proof_check<const OBSERVE: bool>(&self, arena: &dyn super::issue::seam::Arena, index: Option<Place>) -> ProductionCheck<Option<Result<(), Skip>>> {
        let result = admit_index_binding(&mut rdna::seal::Evaluation::off(), arena, index, self.dev.sized_index_binding());
        ProductionCheck::new::<OBSERVE>("draw.rs::index_binding_proof_check", result,
            |result| {
            result.as_ref().ok_or("index_backing_unplaced")?.as_ref().map(|_| ()).map_err(|skip| skip.name)
        })
    }

    /// DRAW_INDEX_OFFSET_2 (payload: max size, index offset, index count, draw initiator): the checks before the stages
    /// are prepared. None: nothing to draw.
    fn plan_offset<const OBSERVE: bool>(&mut self, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, mut shadow: Option<&mut DrawVisit<'_>>) -> Result<Option<Issue>, Skip> {
        let regs = c.regs;
        let payload = required_packet_words::<OBSERVE>(c, shadow.as_deref_mut());
        let Some(&[max_size, offset, count, initiator]) = payload else { return Err(Skip { detail: Some(c.opcode), ..Skip::of(refusal::DRAW_OPCODE_UNSUPPORTED) }) };
        vgt::initiator(initiator, 0)?;
        let index8 = self.dev.caps().index_uint8;
        let (ty, width) = index_type_of(regs, || index8 || self.publish_writes)?;
        if !range_offset_aligned(c.index_base, width) {
            return Err(Skip::of(refusal::INDEX_BASE_MISALIGNED));
        }
        if !index_end_fits(max_size, offset, count) {
            return Err(Skip::of(refusal::INDEX_PAST_MAX_SIZE));
        }
        if zero_draw_count(count) {
            return Ok(None);
        }
        restart_index_ok(regs, width)?;
        let Some(rewrite) = indexform::plan(regs, width, count, W::ENABLED)? else { return Ok(None) };
        let rewrite = indexform::widen_if_needed(regs, width, count, index8, rewrite);
        let base = index_start(c.index_base, offset, width).ok_or(hole::ARENA_GAP)?;
        let range = GuestRange { base, len: u64::from(count) * width };
        self.serve_images(cx, range)?;
        let index = place::<OBSERVE>(cx, range, width, refusal::INDEX_BASE_MISALIGNED, cx.io.arena.submission(c.queue, c.submit), shadow.as_deref_mut())?;
        self.check_index_range::<OBSERVE>(cx.io.arena, index, shadow.as_deref_mut())?;
        Ok(Some(Issue::Indexed { ty, index, count, ids: None, rewrite }))
    }

    /// DRAW_INDEX_2 (payload: max size, index base low and high dwords, index count, draw initiator; RADV's
    /// `radv_cs_emit_draw_indexed_packet` writes it as `max_index_count, index_va, index_va >> 32, index_count`, and the
    /// initiator `DI_SRC_SEL_DMA` | NOT_EOP): the same checks as `plan_offset` over an index base the packet carries itself. A
    /// count past the max size (where the hardware returns 0 for the indices) is the same named refusal. None: nothing to draw.
    fn plan_index2<const OBSERVE: bool>(&mut self, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, mut shadow: Option<&mut DrawVisit<'_>>) -> Result<Option<Issue>, Skip> {
        let regs = c.regs;
        let payload = required_packet_words::<OBSERVE>(c, shadow.as_deref_mut());
        let Some(&[max_size, lo, hi, count, initiator]) = payload else { return Err(Skip { detail: Some(c.opcode), ..Skip::of(refusal::DRAW_OPCODE_UNSUPPORTED) }) };
        vgt::initiator(initiator, 0)?;
        let index8 = self.dev.caps().index_uint8;
        let (ty, width) = index_type_of(regs, || index8 || self.publish_writes)?;
        let base = u64::from(lo) | (u64::from(hi) << 32);
        if !range_offset_aligned(base, width) {
            return Err(Skip::of(refusal::INDEX_BASE_MISALIGNED));
        }
        if !index_end_fits(max_size, 0, count) {
            return Err(Skip::of(refusal::INDEX_PAST_MAX_SIZE));
        }
        if zero_draw_count(count) {
            return Ok(None);
        }
        restart_index_ok(regs, width)?;
        let Some(rewrite) = indexform::plan(regs, width, count, W::ENABLED)? else { return Ok(None) };
        let rewrite = indexform::widen_if_needed(regs, width, count, index8, rewrite);
        let range = GuestRange { base, len: u64::from(count) * width };
        self.serve_images(cx, range)?;
        let index = place::<OBSERVE>(cx, range, width, refusal::INDEX_BASE_MISALIGNED, cx.io.arena.submission(c.queue, c.submit), shadow.as_deref_mut())?;
        self.check_index_range::<OBSERVE>(cx.io.arena, index, shadow.as_deref_mut())?;
        Ok(Some(Issue::Indexed { ty, index, count, ids: None, rewrite }))
    }

    /// DRAW_INDEX_INDIRECT, DRAW_INDEX_INDIRECT_MULTI, DRAW_INDIRECT and DRAW_INDIRECT_MULTI: the checks before the stages are
    /// prepared. Payloads, after PAL's packet structs (`PM4_PFP_DRAW_INDEX_INDIRECT`, `_MULTI`, `PM4_PFP_DRAW_INDIRECT`,
    /// `_MULTI`, gfx9_plus_merged_f32_pfp_pm4_packets.h): [data offset, base vertex loc (15:0) | start index loc (31:16),
    /// start instance loc (15:0) | start index enable (28, non-multi indexed), initiator]; a multi packet has instead of the
    /// initiator [flags, count, count address (31:2) low, high, stride, initiator], the flags word being draw_index_loc (15:0),
    /// use_vgprs (27), start_indx_enable (28, indexed only), thread_trace_marker_enable (29), count_indirect_enable (30) and
    /// draw_index_enable (31). The data offset is from the SET_BASE base. None: nothing to draw.
    fn plan_indirect<const OBSERVE: bool>(&mut self, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, mut shadow: Option<&mut DrawVisit<'_>>) -> Result<Option<Issue>, Skip> {
        let regs = c.regs;
        // A line loop's vertex count is in the records, which the CPU does not read: its closing lines are made on the device from the records
        // (`rdna::kernels::ARGS_CLOSE_LOOP`, `loop_close_start`). Under WhatIf the table probes know no such records (named). With the primitive restart
        // on (an indexed draw) the segments of each record's range are found on the device instead: the scanning index form over the records
        // (`indexform::plan_indirect`), which closes each segment on its own first index inside the rewritten range.
        let closes = indexform::is_line_loop(regs);
        if closes && W::ENABLED {
            return Err(Skip::of(refusal::INDEX_REWRITE_WHAT_IF));
        }
        let typed = cx.indirect_draw.take().transpose().map_err(Skip::of)?;
        let indexed = typed.as_ref().map_or_else(
            || super::regs::regvalid::indexed_geometry(c.opcode), |draw| draw.index.is_some(),
        );
        let multi = matches!(c.opcode, op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI);
        let payload = if typed.is_none() {
            required_packet_words::<OBSERVE>(c, shadow.as_deref_mut()).ok_or(Skip {
                detail: Some(c.opcode), ..Skip::of(refusal::DRAW_OPCODE_UNSUPPORTED)
            })?
        } else {
            &[]
        };
        let p = |i: usize| payload[i];
        let initiator = typed.as_ref().map_or_else(|| if multi { p(8) } else { p(3) }, |draw| draw.initiator);
        vgt::initiator(initiator, if indexed { 0 } else { 2 })?;
        let base_loc = typed.as_ref().map_or_else(|| p(1), |draw| draw.base_vertex_location);
        let start_loc = typed.as_ref().map_or_else(|| p(2), |draw| draw.start_instance_location);
        if !indirect_sgpr_check::<false>(base_loc, false).value || !indirect_start_loc(start_loc) {
            return Err(Skip::of(refusal::INDIRECT_SGPR_LOCS));
        }
        let record = record_bytes(indexed);
        let caps = self.dev.caps();
        let (index_base, index_count) = typed.as_ref().and_then(|draw| draw.index.as_ref())
            .map_or((c.index_base, c.index_count), |index| (index.base, index.count));
        let mut count_addr = None;
        let (count, stride) = if multi {
            let flags = match &typed {
                Some(draw) => draw.multi_control.ok_or(Skip::of(refusal::DRAW_OPCODE_UNSUPPORTED))?,
                None => p(3),
            };
            // Bits 15:0 draw index loc, 28 start index enable (both name an SGPR the CP would write).
            if !clear_packet_bits(flags, INDIRECT_DRAW_INDEX_LOC) || (indexed && !clear_packet_bits(flags, INDIRECT_START_INDEX_ENABLE)) {
                return Err(Skip::of(refusal::INDIRECT_SGPR_LOCS));
            }
            if !indexed && !clear_packet_bits(flags, INDIRECT_START_INDEX_ENABLE) {
                return Err(Skip::of(refusal::MULTI_RESERVED_BITS));
            }
            if !clear_packet_bits(flags, INDIRECT_DRAW_INDEX_ENABLE) {
                return Err(Skip::of(refusal::MULTI_DRAW_INDEX));
            }
            if !clear_packet_bits(flags, INDIRECT_USE_VGPRS) {
                return Err(Skip::of(refusal::MULTI_USE_VGPRS));
            }
            let (mut count, stride) = typed.as_ref().map_or_else(|| (p(4), p(7)), |draw| (draw.draw_count, draw.stride));
            if flags & (1 << 30) != 0 {
                // The count is read from memory when the draw executes: min(the word, `count`) records.
                let offered = self.dev.has_draw_indirect_count();
                let admits_count = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut()
                    .and_then(|visit| visit.exact_guard_evaluation("draw.indirect.count_feature", u64::from(offered), None))
                {
                    admit_indirect_count_feature(&mut evaluation, offered)
                } else {
                    admit_indirect_count_feature(&mut rdna::seal::Evaluation::off(), offered)
                };
                if !admits_count {
                    return Err(Skip::of(refusal::DRAW_INDIRECT_COUNT_UNAVAILABLE));
                }
                count_addr = if let Some(draw) = &typed {
                    draw.count_word.map(|bytes| bytes.base)
                } else {
                    if !clear_packet_bits(p(5), INDIRECT_COUNT_ALIGNMENT) {
                        return Err(Skip::of(refusal::INDIRECT_ARGS_MISALIGNED));
                    }
                    Some(u64::from(p(5)) | u64::from(p(6)) << 32)
                };
            }
            if zero_draw_count(count) {
                return Ok(None);
            }
            if !indirect_count_fits(count, caps.max_indirect_count) {
                // `--run-all` (stand-in `count_clamped`): the count is cut to the device's limit (`maxDrawIndirectCount`).
                if !cx.unrun.run_all() {
                    return Err(Skip::of(refusal::MULTI_DRAW_INDIRECT_UNAVAILABLE));
                }
                self.stood.push(taint::StandIn { name: "count_clamped", hole: refusal::MULTI_DRAW_INDIRECT_UNAVAILABLE, addr: c.index_base });
                count = caps.max_indirect_count.max(1);
            }
            if count > 1 && !indirect_stride_ok(stride, record) {
                return Err(Skip::of(refusal::MULTI_STRIDE));
            }
            (count, if count > 1 { stride } else { record as u32 })
        } else {
            (1, record as u32)
        };
        // Records may carry a start instance (the GPU wrote them: unread): Vulkan allows that only with the feature.
        let admits_instance = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut()
            .and_then(|visit| visit.exact_guard_evaluation("draw.indirect.first_instance_offer", u64::from(caps.draw_indirect_first_instance), None))
        {
            admit_indirect_instance_feature(&mut evaluation, caps.draw_indirect_first_instance)
        } else {
            indirect_first_instance_offered(caps)
        };
        if !admits_instance {
            return Err(Skip::of(refusal::INDIRECT_FIRST_INSTANCE_UNAVAILABLE));
        }
        let mut width = 0;
        let mut ty = vk::IndexType::UINT16;
        let mut rewrite = None;
        if indexed {
            (ty, width) = index_type_of(regs, || caps.index_uint8 || self.publish_writes)?;
            if !range_offset_aligned(index_base, width) {
                return Err(Skip::of(refusal::INDEX_BASE_MISALIGNED));
            }
            restart_index_ok(regs, width)?;
            // A custom reset index rewrites the whole bound range (the records' own first index and count stay valid: the elements keep their places).
            // A line loop without the restart is not rewritten: its closing lines are separate records (`loop_closes`). The walking forms (a restart line
            // loop or rectangle list) are the scanning form over the records: each record's range gets an output region of its own and the device writes
            // the record's index count and first index (`indexform::plan_indirect`).
            let restarts = super::drawstate::restart_mode(targets::ctx(regs, 0x28A94), targets::ctx(regs, 0x2840C), width) != super::drawstate::Restart::Off;
            if !closes || restarts {
                rewrite = indexform::plan_indirect(regs, width, index_count, count, W::ENABLED)?;
                if closes && !rewrite.is_some_and(|r| r.scans()) {
                    // (A restart that no index can match: the loop without one, closed by the args job.)
                    rewrite = None;
                }
            }
        }
        let sub = cx.io.arena.submission(c.queue, c.submit);
        let args_range = if let Some(draw) = &typed {
            draw.arguments.ok_or(hole::ARENA_GAP)?
        } else {
            let indirect_base = indirect_base_proof::<false>(c).result?;
            let base = indirect_start(indirect_base, p(0)).ok_or(hole::ARENA_GAP)?;
            GuestRange { base, len: u64::from(count - 1) * u64::from(stride) + record }
        };
        self.serve_images(cx, args_range)?;
        let args = place::<OBSERVE>(cx, args_range, 4, refusal::INDIRECT_ARGS_MISALIGNED, sub, shadow.as_deref_mut())?;
        let count_word = match count_addr {
            Some(a) => {
                self.serve_images(cx, GuestRange { base: a, len: 4 })?;
                Some(place::<OBSERVE>(cx, GuestRange { base: a, len: 4 }, 4, refusal::INDIRECT_ARGS_MISALIGNED, sub, shadow.as_deref_mut())?)
            }
            None => None,
        };
        let index = if indexed {
            let backing = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut().and_then(|visit| {
                survey_seal::exact(visit, survey_seal::INDEX_BACKING, "index_count", "command index buffer count", 0)
            }) {
                admit_indirect_index_backing(&mut evaluation, index_count)
            } else {
                indirect_index_backing::<false>(index_count).value
            };
            if !backing {
                return Err(Skip::of(refusal::BUFFER_EMPTY));
            }
            let range = GuestRange { base: index_base, len: u64::from(index_count) * width };
            self.serve_images(cx, range)?;
            let index = place::<OBSERVE>(cx, range, width, refusal::INDEX_BASE_MISALIGNED, sub, shadow.as_deref_mut())?;
            self.check_index_range::<OBSERVE>(cx.io.arena, index, shadow.as_deref_mut())?;
            Some((ty, index))
        } else {
            None
        };
        Ok(Some(Issue::Indirect { indexed, args, count, stride, index, start_loc, count_word, rewrite }))
    }

    /// What an indirect draw needs once its stages are prepared: a start-instance slot decision that is read and a packet whose
    /// start-instance location is the one that decision allows, and in a replay no skipped command that may have written its
    /// arguments, count word or indices (`--run-all`: noted as taint and drawn from what the arena holds). No record word is read
    /// here or anywhere on the CPU: the args job copies the records and the device refuses the ones Vulkan or the packet does
    /// not allow (`ring::code_name`: `indirect_base_vertex`, `indirect_start_instance`, `indirect_args_past_index_buffer`).
    ///
    /// The game's draw modifier names the user word the start instance goes to (`pair.instance`); the packet's
    /// location field is 0 or that word's register. The command processor writes a record's start instance to the
    /// register a location names; the translation reads it back as `gl_BaseInstance` (the base-instance form), which is
    /// the record's start instance. So with a slot any record start instance is what the game asked for; with none, a
    /// nonzero one has nowhere to go (the args job refuses it).
    ///
    /// `--run-all` (stand-in `instance_slot_from_packet`): the header's start-instance slot was not read; the packet's own
    /// start-instance location names the user word the CP writes the start instance to (0: none), which is what the draw's slot is.
    fn slotted<const OBSERVE: bool>(
        &mut self, cx: &Ctx<'_>, pair: &StagePair, start_loc: u32, args_base: u64, visit: Option<&mut DrawVisit<'_>>,
    ) -> Result<bool, &'static str> {
        let slot = instance_location_at::<OBSERVE>(pair, InstanceLocation::IndirectPacket(start_loc), visit);
        match slot.map(|slot| slot.is_some()) {
            Err(refusal::INSTANCE_SLOT_UNREAD) if cx.unrun.run_all() => {
                let s = taint::StandIn { name: "instance_slot_from_packet", hole: refusal::INSTANCE_SLOT_UNREAD, addr: args_base };
                if !self.stood.contains(&s) {
                    self.stood.push(s);
                }
                Ok(start_loc != 0)
            }
            r => r,
        }
    }

    /// [`instance_slot_of`]; under `--run-all` (stand-in `instance_slot_from_packet`) a slot the header did not give (or two reads of
    /// the header that differ) is the packet's own start-instance location: a user word of the vertex stage, or none.
    fn instance_slot_run<const OBSERVE: bool>(
        &mut self, cx: &Ctx<'_>, issue: &Issue, pair: &StagePair, visit: Option<&mut DrawVisit<'_>>,
    ) -> Result<Option<u8>, &'static str> {
        let location = InstanceLocation::Program { indirect: matches!(issue, Issue::Indirect { .. }) };
        match instance_location_at::<OBSERVE>(pair, location, visit) {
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

    fn check_indirect<const OBSERVE: bool>(&mut self, cx: &mut Ctx<'_>, pair: &StagePair, issue: &Issue, mut shadow: Option<&mut DrawVisit<'_>>) -> Result<Vec<&'static str>, Skip> {
        let Issue::Indirect { args, index, start_loc, count_word, .. } = issue else { return Ok(Vec::new()) };
        let slotted = self.slotted::<OBSERVE>(cx, pair, *start_loc, args.range.base, shadow.as_deref_mut()).map_err(Skip::of)?;
        if !cx.unrun.is_replay() {
            return Ok(Vec::new());
        }
        // G487: `carry()` (a live call, or a `--run-all` replay).
        let carry = cx.unrun.carry();
        let detail = cx.unrun.unknown().min(u64::from(u32::MAX)) as u32;
        // The arguments, count word and indices a command that did not run may have written: refused, or (carry) read by
        // the device as the arena holds them, and the draw is tainted. The args job still bounds every count it launches by.
        for (p, name, reader) in [
            (Some(args), refusal::INDIRECT_ARGS_UNRUN_WRITER, WriterRead::IndirectArgs),
            (count_word.as_ref(), refusal::INDIRECT_ARGS_UNRUN_WRITER, WriterRead::IndirectCount),
            (index.as_ref().map(|(_, p)| p), refusal::INDEX_UNRUN_WRITER, WriterRead::IndirectIndex),
        ] {
            // A live draw's arguments and count word follow an exact same-queue replacement of older refused bytes, as a dispatch's do.
            let ordered = !OBSERVE && cx.unrun.is_live() && !matches!(reader, WriterRead::IndirectIndex);
            let Some(p) = p.filter(|p| if ordered {
                cx.unrun.covers_indirect(p.range)
            } else {
                writer_range::<OBSERVE, false>(&cx.unrun, reader, p.range, shadow.as_deref_mut())
            }) else { continue };
            if !carry {
                super::live::trace_draw_argument_read(name, p.range);
                return Err(Skip { detail: Some(detail), ..Skip::of(name) });
            }
            let roots = cx.unrun.roots_or_unknown(p.range);
            cx.unrun.taint_note(name, p.range.base, &roots);
        }
        Ok(Vec::new())
    }

    fn start_draw<const OBSERVE: bool>(&mut self, mut visit: Option<&mut DrawVisit<'_>>) -> Result<(), &'static str> {
        let result = if OBSERVE && let Some(mut evaluation) = visit.as_deref_mut().and_then(draw_start_evaluation) {
            admit_draw_start(&mut evaluation, || self.dev.draw_start())
        } else {
            admit_draw_start(&mut rdna::seal::Evaluation::off(), || self.dev.draw_start())
        };
        if OBSERVE && let Some(visit) = visit {
            visit.result(survey::DRAW_START, 0, &result, None);
        }
        result
    }

    fn run<const OBSERVE: bool, const WHAT_IF: bool>(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, prepared: &mut Option<StagePair>, mut evidence: Option<&mut allwhy::Evidence>, mut shadow: Option<&mut DrawVisit<'_>>, watch: impl RangeWatch) -> Result<Drawn, Skip> {
        self.start_draw::<OBSERVE>(shadow.as_deref_mut())?;
        let opcode_supported = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut().and_then(DrawVisit::draw_opcode_evaluation) {
            admit_opcode(&mut evaluation, c.opcode)
        } else {
            draw_opcode_supported(c.opcode)
        };
        if !opcode_supported {
            return Err(Skip { detail: Some(c.opcode), ..Skip::of(refusal::DRAW_OPCODE_UNSUPPORTED) });
        }
        let unpredicated = if OBSERVE && c.predicated
            && let Some(mut evaluation) = shadow.as_deref_mut().and_then(predication_evaluation)
        {
            admit_draw_predication(&mut evaluation, c.predicated)
        } else {
            draw_predication::<false>(c.predicated, None)
        };
        if !unpredicated {
            return Err(Skip::of(refusal::DRAW_PREDICATED));
        }
        // Every register the draw applies must have been written (`regvalid`): else the draw is refused by the register's name, and no
        // register is read as 0 for a value the game never gave.
        let proof = if W::ENABLED && OBSERVE && let Some(visit) = &mut shadow {
            super::regs::regvalid::draw_observed(c.regs, c.opcode, visit.at, visit.scope)?
        } else {
            super::regs::regvalid::draw(c.regs, c.opcode)?
        };
        instance_count_proof::<false>(c).result?;
        // CB_RESOLVE checks the packet's POPS fields before binding the two views. It issues no geometry or fragment work.
        if proof.is_resolve() {
            targets::pops_request(targets::ctx(c.regs, targets::DB_SHADER_CONTROL))?;
            let mut drawn = self.resolve_cb::<OBSERVE>(cx, c.regs, *at, evidence.as_deref_mut(), shadow)?;
            if cx.unrun.records_uses() {
                proof.note_defaults(c.regs, &mut drawn.notes);
            }
            return Ok(drawn);
        }
        let direct_count_word = match c.opcode {
            op::DRAW_INDEX_AUTO => Some(0),
            op::DRAW_INDEX_OFFSET_2 => Some(2),
            op::DRAW_INDEX_2 => Some(3),
            _ => None,
        };
        if c.num_instances == 0 && let Some(word) = direct_count_word {
            let payload = required_packet_words::<OBSERVE>(c, shadow.as_deref_mut())
                .ok_or(refusal::DRAW_OPCODE_UNSUPPORTED)?;
            let initiator = *payload.last().ok_or(refusal::DRAW_OPCODE_UNSUPPORTED)?;
            vgt::initiator(initiator, if c.opcode == op::DRAW_INDEX_AUTO { 2 } else { 0 })?;
            let elements = payload[word];
            accept_no_draw(cx, *at, super::resource::NoDraw::ZeroCount { elements, instances: 0 })?;
            return Ok(Drawn::default());
        }
        // The hardware stages and input assembly the registers describe (`vgt`): refused by name when not the form the engine draws.
        // A WhatIf survey keeps the gate (its refusals are the survey's rows); the engine's own draws take the route: the vertex and geometry forms or
        // the tessellation set (`tess::route`), which stops at `tess_form::admit` unless the draw has both halves of the front end.
        let tess_form = if WHAT_IF {
            vgt::gate(c.regs, proof.indexed())?;
            None
        } else {
            match tess::route(c.regs, proof.indexed(), Some(&tess_form::TessDevice::of(&self.dev.caps())))? {
                tess::Route::Vertex | tess::Route::Geometry => None,
                tess::Route::Tess(form) => {
                    let indirect = !matches!(c.opcode, op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDEX_2);
                    tess_form::admit(super::stagedecode::ls_addr(c.regs), super::stagedecode::hull_addr(c.regs), indirect)?;
                    Some(form)
                }
            }
        };
        self.tess.pending = None;
        let pops = targets::pops_request(targets::ctx(c.regs, targets::DB_SHADER_CONTROL))?
            .resolve_with::<OBSERVE>(|| self.dev.pixel_interlock(), shadow.as_deref_mut())?;
        let planned = match c.opcode {
            op::DRAW_INDEX_AUTO => {
                let payload = required_packet_words::<OBSERVE>(c, shadow.as_deref_mut());
                let Some(&[vertices, initiator]) = payload else {
                    return Err(refusal::DRAW_OPCODE_UNSUPPORTED.into());
                };
                // The packet's draw initiator (dw2) is the plain auto-index form the saved draws carry (`vgt::initiator`).
                vgt::initiator(initiator, 2)?;
                if zero_draw_count(vertices) {
                    None
                } else if indexform::is_line_loop(c.regs) {
                    // A line loop of a draw that is not indexed: its indices are generated on the device, 0 .. n-1 and 0 again (`indexform`).
                    indexform::auto_plan(vertices, W::ENABLED)?.map(|rewrite| Issue::Generated { count: vertices, rewrite })
                } else {
                    Some(Issue::Auto(vertices))
                }
            }
            op::DRAW_INDEX_OFFSET_2 => self.plan_offset::<OBSERVE>(c, cx, shadow.as_deref_mut())?,
            op::DRAW_INDEX_2 => self.plan_index2::<OBSERVE>(c, cx, shadow.as_deref_mut())?,
            _ => self.plan_indirect::<OBSERVE>(c, cx, shadow.as_deref_mut())?,
        };
        let Some(mut issue) = planned_draw_geometry::<OBSERVE>(planned, c.opcode, shadow.as_deref_mut()) else {
            let count_word = direct_count_word.unwrap_or(4);
            let count = c.payload.get(count_word).copied().ok_or("draw_no_work_unproven")?;
            let no_draw = if count == 0 {
                super::resource::NoDraw::ZeroCount { elements: count, instances: c.num_instances }
            } else {
                // The conversion knows no primitive reaches rasterization. Check
                // the surviving vertex invocations before omitting the draw.
                let regs = c.regs;
                if !matches!(vgt::stage_set(targets::ctx(regs, 0x28B54)), Ok(vgt::StageSet::Vertex))
                    || targets::ctx(regs, 0x28B94) != 0
                    || targets::ctx(regs, 0x28000) & !0x70 != 0 || targets::cb_mode(regs) > 1
                {
                    return Err("draw_no_work_unproven".into());
                }
                let mem = StageMem { arena: cx.io.arena, images: &*cx.images, sub: cx.io.arena.submission(at.queue, at.submit), shaders: Some(cx.shaders) };
                let pair = self.stages.prepare(regs, &mem).map_err(|_| "draw_no_work_unproven")?;
                if pair.deferred.is_some() || pair.vertex.writes_memory != Some(false) || !pair.vertex.is_inert()
                    || pair.vertex.has_lod_effects()
                {
                    return Err("draw_no_work_unproven".into());
                }
                super::resource::NoDraw::InertStages
            };
            accept_no_draw(cx, *at, no_draw)?;
            if WHAT_IF && cx.unrun.run_all() && let Some(visit) = &mut shadow {
                let reason = match c.opcode {
                    op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDEX_2 => "vertex_or_index_count",
                    _ => "zero_draw_count",
                };
                visit.scope.shader_probe.no_work(*at, 0, tr::Stage::Vertex, reason);
            }
            return Ok(Drawn::default());
        };
        let regs = c.regs;
        self.stored.clear();
        let run_all = cx.unrun.run_all();
        let mem = StageMem { arena: cx.io.arena, images: &*cx.images, sub: cx.io.arena.submission(at.queue, at.submit), shaders: Some(cx.shaders) };
        // The cover proof (`coverproof.rs`) is attached to the stages for an auto draw of at most six vertices when the strict replay may overwrite
        // a depth or stencil plane with it, or (live and replay alike, ALIAS-07c) when a colour slot it writes has a depth partner with HTILE
        // words (`color_word_partner`: one `is_empty` check of the overlap map while no surface overlaps another). The attach is cached per program.
        let depth_cover = (cx.unrun.records_uses() && matches!(&issue, Issue::Auto(3..=6)) && targets::ctx(regs, 0x28800) & 3 != 0)
            || (matches!(&issue, Issue::Auto(3..=6)) && cx.images.color_word_partner(regs))
            // ALIAS-09-tiled: an in-place stencil decompress draw (STENCIL_COMPRESS_DISABLE) over a tracked stencil plane is asked for its cover.
            || (matches!(&issue, Issue::Auto(3..=6)) && targets::ctx(regs, 0x28000) & 0x20 != 0 && cx.images.stencil_decompress_wanted(regs));
        let mut translation_stop = None;
        let stages = if let Some(form) = &tess_form {
            // The tessellation set: the domain program and the hull pass (`Stages::prepare_tess`); no what-if, range or cover form of it.
            let max = self.dev.caps().compute_group_max;
            self.stages.prepare_tess(regs, &mem, form, max).map(|(pair, hull)| {
                self.tess.pending = Some((*form, hull));
                pair
            })
        } else {
            watch.with_native_capture(|capture| {
            if OBSERVE && let Some(visit) = shadow.as_deref_mut() {
                self.stages.prepare_what_if(regs, &mem, depth_cover, visit, &mut translation_stop, capture)
            } else if let Some(capture) = capture {
                self.stages.prepare_range_replay(regs, &mem, depth_cover, capture)
            } else if let Some(graphics) = cx.graphics.as_ref() {
                self.stages.prepare_selected(regs, &mem, graphics, depth_cover)
            } else if depth_cover {
                self.stages.prepare_depth_cover(regs, &mem)
            } else {
                self.stages.prepare(regs, &mem)
            }
            })
        };
        let stages = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut().and_then(draw_stage_evaluation) {
            admit_draw_stage(&mut evaluation, stages)
        } else {
            admit_draw_stage(&mut rdna::seal::Evaluation::off(), stages)
        };
        if OBSERVE && let Some(visit) = &mut shadow {
            visit.result(survey::STAGE_PREPARE, 0, &stages, None);
        }
        let made = match stages {
            Ok(p) => Ok(p),
            Err(e) => {
                // A draw whose registers write nothing and whose stages' code stores nothing is a metadata draw whatever the
                // descriptors its stages read are (a block the GPU wrote this frame cannot be read, and no pixel of this
                // draw depends on it): the same inert draw as below, decided from the code alone.
                let inert_registers = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut().and_then(inert_registers_evaluation) {
                    admit_inert_registers(&mut evaluation, regs)
                } else {
                    admit_inert_registers(&mut rdna::seal::Evaluation::off(), regs)
                };
                if OBSERVE && let Some(visit) = &mut shadow {
                    visit.check(survey::INERT_REGISTERS, 0, allwhy::what_if::Outcome::Exact(inert_registers), None);
                }
                let code = (inert_registers && tess_form.is_none()).then(|| self.stages.code_only(regs, &mem));
                let code_inert = match code {
                    Some(Ok(stores)) => {
                        let inert = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut().and_then(inert_code_evaluation) {
                            use_inert_code(&mut evaluation, Ok(&stores))
                        } else {
                            use_inert_code(&mut rdna::seal::Evaluation::off(), Ok(&stores))
                        };
                        if OBSERVE && let Some(visit) = &mut shadow {
                            visit.check(survey::INERT_STAGE_CODE, 0, allwhy::what_if::Outcome::Exact(inert), None);
                        }
                        inert
                    }
                    // A stage program the arena could not supply stops the code-only route on its failing arm: the
                    // range names the bytes that exist nowhere for this command (the same refusal, nothing read again).
                    Some(Err(CodeRefusal { refusal, missing: Some(program) })) => {
                        let inert = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut()
                            .and_then(|visit| missing_program_evaluation(visit, program))
                        {
                            use_inert_code(&mut evaluation, Err(program))
                        } else {
                            use_inert_code(&mut rdna::seal::Evaluation::off(), Err(program))
                        };
                        if OBSERVE && let Some(visit) = &mut shadow {
                            visit.check(survey::INERT_STAGE_CODE, 0, allwhy::what_if::Outcome::Unresolved(refusal), None);
                        }
                        inert
                    }
                    absent => {
                        if OBSERVE && let Some(visit) = &mut shadow {
                            use allwhy::what_if::Outcome;
                            let outcome = match absent {
                                Some(Err(why)) => Outcome::Unresolved(why.refusal),
                                _ => Outcome::NotApplicable("registers_can_write"),
                            };
                            visit.check(survey::INERT_STAGE_CODE, 0, outcome, None);
                        }
                        false
                    }
                };
                if code_inert {
                    if eliminate_words_changed(cx, regs) {
                        return Err(Skip::of(targets::refusal::FAST_CLEAR_ELIMINATE_WORD_CHANGED));
                    }
                    accept_no_draw(cx, *at, super::resource::NoDraw::InertCode)?;
                    self.plan_inert_depth::<OBSERVE>(regs, cx, shadow);
                    return Ok(Drawn::default());
                }
                if OBSERVE && let (Some(visit), Some(stop)) = (shadow.as_deref_mut(), translation_stop) {
                    stop.publish(*at, e, visit.scope);
                }
                Err(Skip::of(e))
            }
        };
        self.stood.extend(self.stages.stand_ins());
        let mut made = made?;
        if run_all {
            let _ = cx.images.take_stand_ins();
        }
        // PS_INVOKE_DISABLE with a plane bound: the pixel stage never runs, the draw is decided as one with no pixel stage (`targetstate`).
        made.drop_uninvoked_pixel(regs);
        // DEPTH_COPY or STENCIL_COPY with a plane bound: the game's pixel stage is replaced by the copy's (`dbcopy`, covdbs4); every other draw is returned as it was.
        dbcopy::take_pixel::<WHAT_IF>(&mut made, regs).map_err(Skip::of)?;
        if cx.ring != 0 {
            let mut bound = 0;
            for io in std::iter::once(&mut made.vertex).chain(made.pixel.as_mut()) {
                bound += io.bind_map_extents(cx.io.arena, &*cx.images);
            }
            if bound > 0 {
                cx.images.note_arena_runs(bound);
            }
        }
        if run_all && cx.ring != 0 {
            for io in std::iter::once(&mut made.vertex).chain(made.pixel.as_mut()) {
                io.use_null_reads(&mut self.stood);
            }
        }
        let pair: &StagePair = prepared.insert(made);
        for io in [Some(&pair.vertex), pair.pixel.as_ref()].into_iter().flatten() {
            for b in &io.bindings {
                if let BindingKind::StorageImage(res) = b.kind {
                    // (A storage image a shader wrote is the device's: its T# words here are not the draw's.)
                    if io.gpu_res.iter().any(|g| g.res == res) {
                        continue;
                    }
                    if let Ok(t) = io.storage_texture(res) {
                        self.stored.push(t);
                    }
                }
            }
        }
        if tess_form.is_none() && match &pair.pixel {
            Some(pixel) => inert(regs, &[&pair.vertex, pixel]),
            None => inert(regs, &[&pair.vertex]),
        } {
            if eliminate_words_changed(cx, regs) {
                return Err(Skip::of(targets::refusal::FAST_CLEAR_ELIMINATE_WORD_CHANGED));
            }
            accept_no_draw(cx, *at, super::resource::NoDraw::InertStages)?;
            // It writes nothing the native frame holds (HTILE only): it draws no pixel, as an empty scissor does. Its
            // depth surface is still the surface the game binds from here on: it is planned now (made, or made again
            // over an image only a read made), so a read of it that comes before the first draw that renders into it
            // finds the depth image and not a second one of the same memory. Planning records no draw; making the image
            // records its first contents (a clear), which cannot sit inside a rendering instance, so one that is open
            // ends first, and only when an image has to be made.
            self.plan_inert_depth::<OBSERVE>(regs, cx, shadow);
            // ALIAS-09-tiled: an in-place decompress draw of the stencil plane (STENCIL_COMPRESS_DISABLE, no write; radeonsi `si_blit_decompress_zs_planes_in_place`)
            // that is proved to cover its target leaves the layer's stencil tiles uncompressed: the plane holds the stencil. Nothing for another draw.
            if targets::ctx(regs, 0x28000) & 0x20 != 0 && matches!(&issue, Issue::Auto(3..=6)) && cx.images.stencil_decompress_wanted(regs) {
                let sel = ColorSelect::of(regs, pair.pixel.as_ref().map_or(0, |p| p.mrt_mask));
                if let Err(why) = decompress_cover(cx, regs, pair, &issue, c.num_instances, sel) {
                    cx.images.stencil_expand_refused(why);
                }
            }
            return Ok(Drawn::default());
        }
        if OBSERVE {
            let evidence = evidence.as_deref_mut().expect("run-all evidence");
            self.observe_stages(at, c, cx, pair, self.stood.is_empty(), evidence, shadow.as_deref_mut());
            evidence.unevaluated("draw_recording:command_buffer");
            evidence.unevaluated("draw_recording:target_and_resource_binding");
            evidence.unevaluated("draw_recording:state_and_descriptor_record");
        }
        // A draw that is not inert needs the stored translation its stages were refused (`StagePair::deferred`).
        if pair.deferred.is_some() {
            *prepared = None;
            return Err(Skip::of(refusal::STAGE_PREPARE_FAILED));
        }
        self.bind_instance_ids::<OBSERVE>(c, cx, pair, &mut issue, shadow.as_deref_mut())?;
        self.issue::<OBSERVE, WHAT_IF>(at, c, cx, pair, issue, pops, proof, evidence, shadow, watch)
    }

    /// A CB RESOLVE as Vulkan's own resolve: a rendering instance of the multisampled source (slot 0, contents kept) whose colour attachment resolves
    /// into the one-sample destination (slot 1, VK_RESOLVE_MODE_AVERAGE_BIT) when it ends, and no draw in it (`targets::decode_resolve`). The open instance
    /// ends first (the uses are declared outside one). The resolve consumes the entire source extent, with no raster scissor.
    fn resolve_cb<const OBSERVE: bool>(&mut self, cx: &mut Ctx<'_>, regs: &Regs, at: At, mut evidence: Option<&mut allwhy::Evidence>, mut shadow: Option<&mut DrawVisit<'_>>) -> Result<Drawn, Skip> {
        let pair = targets::decode_resolve(regs)?;
        let extent = (pair.source.width, pair.source.height);
        let limits = self.dev.max_framebuffer();
        let admission = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut()
            .and_then(|visit| visit.resolve_extent_evaluation(limits))
        {
            resolve_extent_admission(&mut evaluation, extent, limits)
        } else {
            resolve_extent_admission(&mut rdna::seal::Evaluation::off(), extent, limits)
        };
        if OBSERVE && let Some(visit) = &mut shadow {
            survey::record_resolve_extent(extent, &admission, visit);
            if admission.is_err() {
                survey::what_if_unreached_resolve_operations(visit, 0, refusal::RESOLVE_EXTENT_OVER_DEVICE_LIMIT);
            }
        }
        admission?;
        self.end_group();
        cx.images.refill_watch_begin();
        let area = (0, 0, extent.0, extent.1);
        let src = bind_draw_color::<OBSERVE>(cx, regs, 0, Some((area, 1)), shadow.as_deref_mut());
        let dst = bind_resolve_destination::<OBSERVE>(cx, regs, shadow.as_deref_mut());
        let _ = cx.images.refill_watch_end();
        if OBSERVE {
            let evidence = evidence.as_deref_mut().expect("run-all evidence");
            for (role, result) in [("source", src.as_ref().err()), ("destination", dst.as_ref().err())] {
                if let Some(name) = result {
                    evidence.failure(*name);
                    evidence.detail(name, role);
                }
            }
            if src.is_err() || dst.is_err() {
                evidence.unevaluated("resolve_alias:bound_views");
                evidence.unevaluated("resolve_recording:bound_views");
            }
        }
        if OBSERVE && let Some(visit) = &mut shadow && (src.is_err() || dst.is_err()) {
            visit.check(survey::RESOLVE_ALIAS, 0, allwhy::what_if::Outcome::Unresolved("resolve_views_bound"), None);
            survey::what_if_unreached_resolve_operations(visit, 0, "resolve_views_bound");
        }
        let ((src, clear), dst) = admit_resolve_views::<OBSERVE>(src, dst, shadow.as_deref_mut())?;
        let source_layers = (pair.source.first_layer(), 1);
        let read = color_pass::Read { surface: src, level: pair.source.mip, layers: source_layers, samples: pair.samples };
        let Some(source) = distinct_resolve_source::<OBSERVE>(read, dst, shadow.as_deref_mut()) else {
            if OBSERVE && let Some(visit) = &mut shadow {
                visit.check(survey::RESOLVE_RECORDING, 0, allwhy::what_if::Outcome::NotApplicable("resolve_images_alias"), None);
            }
            return Err(Skip::of(refusal::COLOR_SLOTS_ALIAS_RESOLVE));
        };
        let plan = resolve_source_load::<OBSERVE>(cx, &mut self.named, source, clear.map(|c| c.bits()),
            area, evidence, shadow.as_deref_mut());
        if OBSERVE && let Some(visit) = &mut shadow {
            if plan.is_err() {
                survey::what_if_unreached_resolve_operations(visit, 0, "resolve_source_load_plan_legal");
            }
        }
        let plan = plan?;
        let used = resolve_image_uses::<OBSERVE>(cx.io.rec, [
            ImageUse::color_level(src.image, pair.source.mip, source_layers),
            ImageUse::color_level(dst.image, pair.dest.mip, (pair.dest.first_layer(), 1)),
        ], shadow.as_deref_mut());
        if OBSERVE && let Some(visit) = &mut shadow {
            if used.is_err() {
                survey::what_if_unreached_resolve_operations(visit, 1, "resolve_image_use_succeeds");
            }
        }
        used?;
        let recorded = resolve_recording_cmd::<OBSERVE>(cx.io.rec, shadow.as_deref_mut());
        if OBSERVE && let Some(visit) = &mut shadow {
            if recorded.is_err() {
                survey::what_if_unreached_resolve_operations(visit, 2, "resolve_has_recording_command_buffer");
            }
        }
        let cb = recorded?;
        let clears = clear.as_slice();
        if OBSERVE && let Some(visit) = &mut shadow { cx.images.what_if_clear_claims(clears, None, visit); }
        let load = plan.colors[0].expect("fixed resolve source is bound").1;
        let resolve_op = if self.publish_writes && load != ColorLoad::Diagnostic {
            use super::{images::Must, resource::{ClearValue, Content}};
            let op = cx.io.rec.write_claims()?.operation(at, 0)?;
            let dest = color_pass::Read { surface: dst, level: pair.dest.mip, layers: (pair.dest.first_layer(), 1), samples: 1 };
            let reserve = (|| {
                if let ColorLoad::Clear(words) = load {
                    self.draw_writes.image(cx, cb, op, 0, Use::Color, read, Some(area), Must::Whole,
                        Content::Clear(ClearValue::Color { format: src.format, words }))?;
                }
                self.draw_writes.image(cx, cb, op, 1, Use::Color, dest, Some(area), Must::Whole, Content::Native)
            })();
            if let Err(why) = reserve {
                self.draw_writes.cancel(cx.io.rec);
                return Err(why.into());
            }
            Some(op)
        } else {
            None
        };
        let loads = [(load == ColorLoad::Load).then_some(read)];
        let views = PassViews {
            area,
            layers: 1,
            colors: plan.colors,
            general: [false; 8],
            feedback: [false; 8],
            depth_feedback: false,
            loop_optimal: false,
            resolves: vec![Some((dst.view, pair.mode))],
            depth: None,
            depth_load: DepthLoad::default(),
            depth_form: DepthForm::Attachment,
            vrs: None,
        };
        let cx_recording = self.overlay_trace.as_ref().map_or(0, |_| cx.io.rec.recording());
        let mut overlay_pass = None;
        let began = begin_resolve_pass::<OBSERVE>(cx.images, &loads, area, clears, &mut |_| {
            self.dev.begin_rendering(cb, &views);
            if let Some(trace) = &self.overlay_trace {
                let target = color_pass::Read {
                    surface: dst, level: pair.dest.mip, layers: (pair.dest.first_layer(), 1), samples: 1,
                };
                overlay_pass = trace.begin(at, cb, cx_recording, &views, &[Some(read)], Some(target));
            }
        }, shadow.as_deref_mut());
        if let Err(why) = began {
            if resolve_op.is_some() {
                self.draw_writes.cancel(cx.io.rec);
            }
            return Err(why.into());
        }
        self.dev.end_rendering(cb);
        if resolve_op.is_some() {
            self.draw_writes.finish(cx, cb)?;
        }
        if let Some(pass) = overlay_pass {
            pass.end("fixed_resolve");
        }
        if W::ENABLED && let Some(mut log) = cx.io.rec.writer_log().and_then(|w| w.recorded(Some(cx.unrun.what_if_replay_book()))) {
            use allwhy::writer_log::Strength;
            use super::images::ImageWrite;
            cx.images.publish_pass_clears(&mut log, clears, None, area);
            if load == ColorLoad::Diagnostic {
                writer_spans::diagnostic_clear(&mut log, &*cx.images, src, pair.source.mip, source_layers, area);
            }
            // Vulkan Render Pass Multisample Resolve Operations: "Fixed-function
            // resolve operations only update values within the defined render area".
            let strength = if load == ColorLoad::Diagnostic { Strength::May } else { Strength::Definite };
            let mut write = ImageWrite::new(dst.aspect, 0, (pair.dest.first_layer(), 1), strength);
            write.area = Some(area);
            cx.images.publish_image_write(&mut log, dst, write);
        }
        if !clears.is_empty() {
            cx.images.finish_color_clears(clears, None);
        }
        // Vulkan Render Pass, Multisample Resolve Operations: “A final resolve operation for
        // all pixels in the render area”. This render area is the destination's full selected layer.
        if load == ColorLoad::Diagnostic {
            // The diagnostic clear changes the source, and resolving that value cannot prove the destination.
            cx.images.unrun_target_write(regs, Some(0));
            cx.images.refused_write_levels(src.base, pair.source.mip, pair.source.mip, source_layers);
            cx.unrun.taint_image(src.base, area);
            Self::note_unproven_resolve::<false>(cx, regs, None);
        } else {
            cx.images.record_color_resolve(dst, pair.dest.mip, pair.dest.first_layer(), at);
            if let Some(op) = resolve_op {
                accept_no_draw(cx, at, super::resource::NoDraw::Resolve { op })?;
            }
        }
        Ok(Drawn::default())
    }

    fn note_unproven_resolve<const REPORT: bool>(cx: &mut Ctx<'_>, regs: &Regs, visit: Option<&mut DrawVisit<'_>>) {
        cx.images.unrun_target_write(regs, Some(1));
        let dest = match super::images::color_target_spec(regs, 1) {
            Ok(dest) => dest,
            Err(why) => {
                note_writer_coverage::<REPORT>(&mut cx.unrun, Some(why), false, visit);
                return;
            }
        };
        cx.images.refused_write_levels(dest.base, dest.mip, dest.mip, dest.store_layers());
        cx.unrun.taint_image(dest.base, (0, 0, dest.width, dest.height));
        let unknown = match super::images::target_bytes(&dest, false) {
            Ok(range) => {
                cx.unrun.note_image(range);
                None
            }
            Err(why) => Some(why),
        };
        note_writer_coverage::<REPORT>(&mut cx.unrun, unknown, false, visit);
    }

    /// A private multi-instanced draw whose packet names an ids table (`CommandCtx::instance_ids`): a vertex program that names no
    /// instance-id VGPR never reads it (`draw_multi_instanced_ids_unread`, a label on the drawn command, `issue`); any other program
    /// (or one whose code is not at hand) is given the table as the instance ids. Instance `i` is drawn alone with `firstInstance =
    /// ids[i]`, and Vulkan's `InstanceIndex` counts from the draw's `firstInstance` (interfaces.adoc, `InstanceIndex`), so the plain form of
    /// the vertex stage (`InstanceIndex` as the instance id, `rdna::translate::mem::stage_inputs`) reads `ids[i]`: no shader change and no
    /// variant (G274). A stage of the form that subtracts the start instance (`Spec::base_instance_sgpr`, `Spec::clip_planes`) would
    /// subtract `ids[i]` again: refused by name. Vulkan: `firstInstance` of an indirect record needs `drawIndirectFirstInstance`
    /// (`indirect_first_instance_unavailable` without it). The table is read as one dword per instance (no source gives the entry's width:
    /// the instance id VGPR and `firstInstance` are both 32 bits, the best evidence, G391). Cost: nothing for any other draw; for this one
    /// a placed range and one args job (one invocation, `instances` records of 20 bytes).
    fn bind_instance_ids<const OBSERVE: bool>(
        &mut self, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, pair: &StagePair, issue: &mut Issue,
        mut shadow: Option<&mut DrawVisit<'_>>,
    ) -> Result<(), Skip> {
        let Some(table) = c.instance_ids.filter(|&t| t != 0) else { return Ok(()) };
        let Issue::Indexed { ids, .. } = issue else { return Ok(()) };
        if pair.vertex.fetch.names_instance_id() == Ok(false) {
            return Ok(());
        }
        if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut().and_then(|visit| {
            visit.exact_guard_evaluation("draw.stage.instance_table", 0, None)
        }) {
            let invalid_form = matches!(pair.instance, Instance::Slot(_)) || pair.vertex.clip_info.is_some();
            admit_instance_table(&mut evaluation, invalid_form, table, || self.dev.caps())?;
        } else {
            self.instance_id_table_admission::<false>(pair, table).value?;
        }
        let range = GuestRange { base: table, len: 4 * u64::from(c.num_instances) };
        self.serve_images(cx, range)?;
        *ids = Some(place::<OBSERVE>(cx, range, 4, refusal::MULTI_INSTANCED_IDS_MISALIGNED,
            cx.io.arena.submission(c.queue, c.submit), shadow)?);
        Ok(())
    }

    #[inline]
    fn instance_id_table_admission<const OBSERVE: bool>(&self, pair: &StagePair, table: u64) -> ProductionCheck<Result<(), &'static str>> {
        let result = self.instance_id_table_checks(pair, table, Err);
        ProductionCheck::new::<OBSERVE>("draw.rs::instance_id_table_admission", result, |result| *result)
    }

    fn instance_id_table_checks(&self, pair: &StagePair, table: u64, mut refusal: impl FnMut(&'static str) -> Result<(), &'static str>) -> Result<(), &'static str> {
        let invalid_form = matches!(pair.instance, Instance::Slot(_)) || pair.vertex.clip_info.is_some();
        instance_table_predicate(&mut rdna::seal::Evaluation::off(), invalid_form, table, || self.dev.caps(), &mut refusal)
    }

    /// The depth surface an inert draw binds, planned (see the comment in `run`): made, or made again over an image only a
    /// read made; a rendering instance that is open ends first, and only when an image has to be made.
    fn plan_inert_depth<const OBSERVE: bool>(&mut self, regs: &Regs, cx: &mut Ctx<'_>, mut shadow: Option<&mut DrawVisit<'_>>) {
        let (zinfo, sinfo) = (targets::ctx(regs, 0x28040), targets::ctx(regs, 0x28044));
        let bound = zinfo & 3 != 0 || sinfo & 1 != 0;
        let needs_binding = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut().and_then(inert_depth_evaluation) {
            select_inert_depth(&mut evaluation, bound, || cx.images.depth_planned(regs))
        } else {
            select_inert_depth(&mut rdna::seal::Evaluation::off(), bound, || cx.images.depth_planned(regs))
        };
        if OBSERVE && let Some(visit) = &mut shadow {
            visit.check(survey::INERT_DEPTH_SETUP, 0, allwhy::what_if::Outcome::Exact(needs_binding), None);
        }
        if needs_binding {
            self.end_group();
            // A refusal here is the later draw's to name: nothing was asked of the surface yet.
            if OBSERVE && let Some(visit) = &mut shadow {
                let _ = cx.images.depth_target_what_if(&mut cx.io, regs, visit);
            } else {
                let _ = cx.images.depth_target(&mut cx.io, regs);
            }
        } else if OBSERVE && let Some(visit) = &mut shadow {
            use allwhy::what_if::Outcome;
            visit.check(survey::INERT_DEPTH_SETUP, 1, Outcome::NotApplicable(if bound { "inert_depth_already_planned" } else { "inert_depth_unbound" }), None);
        }
    }

    /// A tessellation draw's plan: its patches over the engine's rings (`tess::plan`), the engine's rings (made at the first one), and how the first stage reads
    /// its ids. `Ok(None)`: the draw makes no patch. Refused by name when the draw is not one the generated stages take: an indirect or generated issue, an index
    /// rewrite or an ids table, a first instance, a count that is not whole patches. Cost: about ten integer operations and one address lookup.
    fn tess_step(&mut self, c: &CommandCtx<'_>, pair: &StagePair, issue: &Issue, form: tess_form::TessForm, hull: super::stagedecode::HullStage) -> Result<Option<tess::TessStep>, &'static str> {
        use super::hull::Ids;
        let (count, ids) = match issue {
            Issue::Auto(n) => (*n, Ids::Direct { first_vertex: index_offset_of(c.regs) as u32 }),
            Issue::Indexed { ty, index, count, ids: None, rewrite: None } => {
                let address = self.dev.buffer_address(index.buf.buffer);
                if address == 0 {
                    return Err(tess::ISSUE_UNSUPPORTED);
                }
                let kind = if *ty == vk::IndexType::UINT32 { rdna::translate::tess::INDEX_U32 } else if *ty == vk::IndexType::UINT8_KHR { rdna::translate::tess::INDEX_U8 } else { rdna::translate::tess::INDEX_U16 };
                (*count, Ids::Indexed { address: address + index.buf.offset, kind, vertex_offset: index_offset_of(c.regs) as u32 })
            }
            _ => return Err(tess::ISSUE_UNSUPPORTED),
        };
        let shape = tess::Shape { count, instances: c.num_instances, first_instance: first_instance_of(issue, pair) };
        let Some(plan) = tess::plan(&form, hull.rings, shape)? else { return Ok(None) };
        let ring = self.dev.tess_rings()?;
        Ok(Some(tess::TessStep {
            form, pass: hull.pass, user_words: hull.user_words, plan, ids, instances: c.num_instances.max(1), ring,
            chunk: tess::Chunk { index: 0, first: 0, patches: 0 }, hull_sgpr: 0, block: 0,
            vs: vk::ShaderEXT::null(), tcs: vk::ShaderEXT::null(), hull_object: vk::ShaderEXT::null(),
        }))
    }

    /// The shader object of `kind` the device made for `key` (made from `words()` at the first ask: the cache is the lane's, the object the device's).
    fn tess_object(&mut self, kind: tess::ObjectKind, key: u64, wave64: bool, words: impl FnOnce() -> Vec<u32>) -> Result<vk::ShaderEXT, &'static str> {
        if let Some(&object) = self.tess.objects.get(&(kind, key)) {
            return Ok(object);
        }
        let object = self.dev.tess_object(kind, &words(), wave64)?;
        self.tess.objects.insert((kind, key), object);
        Ok(object)
    }

    /// What a tessellation chunk needs before its draw records: the engine's shader objects (once for the draw's programs), then the steps of `tess::pre_chunk`
    /// (the rendering instance ends, the barrier of earlier reads of the rings, the chunk's words, the hull pass, the barrier of its writes).
    fn tess_pre(&mut self, cb: vk::CommandBuffer, at: &At, ring: u64, program: &GraphicsProgram) -> Result<(), &'static str> {
        let (modes, patches, pass) = match self.tess.step.as_ref() {
            Some(step) => (step.form.modes, step.form.config.patches, step.pass.clone()),
            None => return Err(tess::DEVICE_UNSUPPORTED),
        };
        let vs = self.tess_object(tess::ObjectKind::Vertex, 0, false, || rdna::translate::tess::tess_vs(tr::push_sgpr_addr_offset(tr::Stage::Vertex)))?;
        let tcs_key = {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            (modes, patches).hash(&mut h);
            h.finish()
        };
        let tcs = self.tess_object(tess::ObjectKind::Control, tcs_key, false, || rdna::translate::tess::tess_tcs(modes, patches))?;
        let hull_object = self.tess_object(tess::ObjectKind::Hull, pass.key, pass.hull.spec.wave64, || pass.spirv.clone())?;
        let step = self.tess.step.as_mut().expect("the tessellation step");
        (step.vs, step.tcs, step.hull_object) = (vs, tcs, hull_object);
        let chunk = step.chunk;
        let group = &mut self.group;
        let mut end = |dev: &mut dyn DrawDevice| {
            pause_group_of(dev, group);
        };
        let mut sink = tess::LaneSink {
            dev: &mut *self.dev, end: &mut end, cb, step, layout: program.pipeline_layout, hull: hull_object, seq: at.seq as u32, queue: at.queue, ring,
        };
        tess::pre_chunk(&mut sink, &mut self.tess.ring_read, chunk)
    }

    /// The generated first stage's block of a tessellation chunk (`tess::draw_block`), in frame memory: its device address is what the chunk's draw pushes as
    /// the first stage's SGPR data. `domain_sgpr` is the device address of the domain program's SGPR data (the block carries it to the evaluation stage).
    fn tess_draw_block(&mut self, domain_sgpr: u64) -> Result<u64, &'static str> {
        let step = self.tess.step.as_mut().ok_or(tess::DEVICE_UNSUPPORTED)?;
        step.upload_block(&mut *self.dev, domain_sgpr)
    }

    fn issue<const OBSERVE: bool, const WHAT_IF: bool>(
        &mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, pair: &StagePair,
        issue: Issue, pops: targets::PopsForm, proof: super::regs::regvalid::DrawProof, mut evidence: Option<&mut allwhy::Evidence>, mut shadow: Option<&mut DrawVisit<'_>>, watch: impl RangeWatch,
    ) -> Result<Drawn, Skip> {
        let regs = c.regs;
        let indexed = issue.indexed();
        let sel = ColorSelect::of(regs, pair.mrt_mask());
        let mut notes = match self.check_indirect::<OBSERVE>(cx, pair, &issue, shadow.as_deref_mut()) {
            Ok(n) => n,
            Err(mut s) => {
                // Best effort: where on screen the draw would have been.
                s.area = targets::decode(regs, sel).ok().and_then(|(t, f)| area_of(regs, &t, &f, sel, indexed));
                return Err(s);
            }
        };
        let instance_slot = match self.instance_slot_run::<OBSERVE>(cx, &issue, pair, shadow.as_deref_mut()) {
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
                if OBSERVE && let Some(visit) = shadow.as_deref_mut() {
                    allwhy::what_if::translation_seal::stopped_graphics_key(
                        visit.scope, *at, pair.vertex.code_hash,
                        pair.pixel.as_ref().map(|p| p.code_hash).or(pair.pixel_off), instance_slot, name,
                    );
                }
                let area = targets::decode(regs, sel).ok().and_then(|(t, f)| area_of(regs, &t, &f, sel, indexed));
                return Err(Skip { area, ..Skip::of(name) });
            }
            Some(Ok(key)) => Some(key),
            None => None,
        };
        let rt = if instance_slot.is_some() { pair.key_rt_indirect } else { pair.key_rt };
        let key = GraphicsKey { vertex: pair.vertex.code_hash, pixel: pair.pixel.as_ref().map(|p| p.code_hash).or(pair.pixel_off), instance_slot, key: shared, rt };
        cx.unrun.note_program(|| format!("vs={:x} ps={} key={}", key.vertex, key.pixel.map_or("-".to_string(), |p| format!("{p:x}")), key.key.map_or("-".to_string(), |k| format!("{k:x}"))));
        // A per-sample draw's pixel stage (SampleId, capability SampleRateShading) is not made on a device without the core feature: the stop is
        // named before the shader is asked for (`msaa::sample_shading_offered`, the device's own report; one bool test per draw). The targets are
        // decoded once, as before; only their order against the program moved.
        let decoded = draw_target_state::<false>(regs, sel, crate::gpu::offer_modes::current()).value;
        if OBSERVE && let Some(visit) = &mut shadow {
            // Decoding can be followed by a shader store miss before the
            // draw adopts the targets. Report it without a receipt here.
            visit.result(survey::TARGET_DECODE, 0, &decoded, None);
        }
        if let Ok((t, _)) = &decoded {
            let caps = self.dev.caps();
            if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut().and_then(|visit| {
                visit.exact_guard_evaluation("draw.state.sample_shading_offer", u64::from(caps.sample_rate_shading), None)
            }) {
                super::msaa::admit_sample_shading(&mut evaluation, t.raster.per_sample, caps)?;
            } else {
                sample_shading_check::<false>(t.raster.per_sample, caps).value?;
            }
        }
        let program = lookup_draw_program::<OBSERVE>(cx, &key, shadow.as_deref_mut());
        if matches!(program, Err("store_miss")) && pair.header.is_none() && key.pixel.is_some() && cx.unrun.is_live() {
            trace_headerless_graphics_miss(at, regs, &key);
        }
        if OBSERVE && let Err(name) = &program && let Some(visit) = shadow.as_deref_mut() {
            allwhy::what_if::translation_seal::stopped_graphics(
                visit.scope, *at, cx.shaders, &key, name, cx.unrun.tainted_now() || !self.stood.is_empty(),
            );
        }
        let program = program?;
        let decoded = if OBSERVE && !cx.unrun.tainted_now()
            && let Some(mut evaluation) = shadow.as_deref_mut().and_then(draw_targets_evaluation)
        {
            admit_draw_targets(&mut evaluation, decoded)
        } else {
            admit_draw_targets(&mut rdna::seal::Evaluation::off(), decoded)
        };
        let (tgt, facts) = decoded.map_err(|name| {
            if OBSERVE && let Some(visit) = shadow.as_deref_mut() {
                allwhy::what_if::translation_seal::stopped_selected_graphics(
                    visit.scope, *at, cx.shaders, &key, &program, pair.bound_pixel(&program), name,
                    cx.unrun.tainted_now() || !self.stood.is_empty(),
                );
            }
            name
        })?;
        // A draw with EXEC_ON_NOOP clear and no consumer of its pixel program is built with no fragment stage (`targets::ps_no_consumer`, the
        // hardware turns the stage off with its memory writes; Vulkan defines a pipeline with no fragment shader): the pair and the program
        // lose their pixel parts for this draw. The census counts it. A draw with a consumer pays one word test and no copy.
        let stripped;
        let (pair, program) = if pair.pixel.is_some() && !pixel_stage_invoked::<OBSERVE>(regs, &facts, &tgt, shadow.as_deref_mut()) {
            if C::ENABLED && cx.unrun.is_replay() {
                cx.images.note_ps_order(targets::ps_rows::NO_STAGE);
            }
            stripped = (pair.without_pixel(), Arc::new(program.without_pixel()));
            (&stripped.0, &stripped.1)
        } else {
            (pair, &program)
        };
        // A tessellation draw records once for each chunk of its patches (`tess::pre_chunk` before each draw, in `draw_checked`); every other draw, once.
        let tess_step = match self.tess.pending.take() {
            Some((form, hull)) => match self.tess_step(c, pair, &issue, form, hull) {
                Ok(Some(step)) => Some(step),
                Ok(None) => return Err("draw_no_work_unproven".into()),
                Err(name) => return Err(Skip::of(name)),
            },
            None => None,
        };
        let recorded = match tess_step {
            None => self.draw_checked::<OBSERVE, WHAT_IF>(at, c, cx, pair, program, &key, &tgt, &facts, sel, &issue, pops, evidence, shadow.as_deref_mut(), watch),
            Some(step) => {
                let chunks: Vec<(u32, u32)> = step.plan.chunks().collect();
                self.tess.step = Some(step);
                let mut result = Err("draw_no_work_unproven");
                for (index, (first, patches)) in chunks.into_iter().enumerate() {
                    if let Some(step) = self.tess.step.as_mut() {
                        step.chunk = tess::Chunk { index: index as u32, first, patches };
                    }
                    result = self.draw_checked::<OBSERVE, WHAT_IF>(at, c, cx, pair, program, &key, &tgt, &facts, sel, &issue, pops, evidence.as_deref_mut(), shadow.as_deref_mut(), watch);
                    if result.is_err() {
                        break;
                    }
                }
                self.tess.step = None;
                result
            }
        };
        if OBSERVE && let Some(visit) = shadow.as_deref_mut() {
            let receipt = std::mem::take(&mut visit.scope.translation_draw);
            if let Err(name) = recorded && !receipt.bound {
                let selected = receipt.form.as_deref().unwrap_or(program);
                let pixel = if receipt.form_stopped { None } else { pair.bound_pixel(selected) };
                allwhy::what_if::translation_seal::stopped_selected_graphics(
                    visit.scope, *at, cx.shaders, &key, selected, pixel, name,
                    cx.unrun.tainted_now() || !self.stood.is_empty(),
                );
            }
        }
        match recorded {
            Err(e) => Err(Skip { area: area_of(regs, &tgt, &facts, sel, indexed), ..Skip::of(e) }),
            Ok(Recorded::EmptyScissor(clipped, stores)) => {
                // The empty-scissor exit accepts the base selection before looking for a second form.
                if OBSERVE && let Some(visit) = shadow {
                    allwhy::what_if::translation_seal::adopted_graphics(
                        visit.scope, *at, cx.shaders, &key, program, pair.bound_pixel(program),
                        cx.unrun.tainted_now() || !self.stood.is_empty(),
                    );
                }
                accept_no_draw(cx, *at, super::resource::NoDraw::EmptyScissor { clipped })?;
                if stores {
                    // The vertex stage may store and no call was recorded: its stores are not run, and counted (the 12-10 route).
                    let mut unknown = super::issue::seam::Unknowns::default();
                    note_stage_writes(&pair.vertex, DrawStorage::Direct, cx, &mut unknown);
                    unknown.raise_on(&mut cx.unrun);
                }
                Ok(Drawn::default())
            }
            Ok(recorded) => {
                if cx.unrun.records_uses() {
                    proof.note_defaults(regs, &mut notes);
                }
                if C::ENABLED {
                    C::record(&self.census, |out| {
                        out.targets.add(super::targetstate::rows_of(regs, &tgt, sel));
                        // The inert raster fields the draw holds set (covpa2r): one named count each, nothing for the saved words.
                        super::pastate::census_rows(regs, tgt.raster.samples, |name| *out.cover.entry(name).or_default() += 1);
                    });
                }
                // The clip volume Vulkan holds only approximately (`drawstate::clip_volume`): drawn, with the named hole.
                if pair.vertex.clip_info.is_none() && super::drawstate::clip_approximated(super::pastate::clip_normal(targets::ctx(regs, 0x28810), true)) {
                    notes.push(super::drawstate::refusal::CLIP_PLANES_DIFFER);
                }
                // The scissor reaches outside the viewport: the console's guard band may keep geometry Vulkan's clip volume removes there.
                // (Each of the sixteen viewports of a draw that writes a viewport index, `drawstate::vs_out_viewports`: one viewport otherwise.)
                let viewports = if super::drawstate::vs_out_viewports(targets::ctx(regs, 0x2881C)) { super::drawstate::VIEWPORTS as u32 } else { 1 };
                if tgt.area().is_some_and(|a| (0..viewports).any(|n| super::drawstate::scissor_beyond_viewport_n(regs, a, n))) {
                    notes.push(super::drawstate::refusal::SCISSOR_BEYOND_VIEWPORT);
                }
                // The second pass of the rasterizer state (`pastate`, covpa2v): a viewport nothing can lie in, and the clip bits that only need a census line.
                if let Some(name) = tgt.area().and_then(|a| super::pastate::geometry(regs, 0, a, || super::pastate::plain_triangles(regs)).discard) {
                    notes.push(name);
                }
                super::pastate::clip_notes(targets::ctx(regs, 0x28810), targets::ctx(regs, super::pastate::SPI_PS_INPUT_ENA), targets::ctx(regs, 0x2881C), &mut notes);
                // What the second forms of the rasterizer state serve, and the bits they leave inert or best-evidence (`pastate::form_notes`, covpa2v2).
                if let Some(a) = tgt.area() {
                    super::pastate::form_notes(regs, a, &mut notes);
                }
                // A viewport slot never programmed, which a primitive's index can still name: the draw gives it an empty scissor (`state_of_faces`).
                if (1..viewports).any(|n| super::drawstate::viewport_unprogrammed(super::drawstate::viewport_words(regs, n))) {
                    notes.push(super::drawstate::refusal::VS_OUT_VIEWPORT_SLOT);
                }
                // The pixel stage exports the alpha channel to the Z target: no field of this hardware's depth block reads it, so the
                // export is dropped (`rdna::translate::mrtz_alpha`); counted, not refused.
                if pair.pixel.as_ref().is_some_and(|p| p.mrtz_alpha) {
                    notes.push(super::drawstate::refusal::MRTZ_ALPHA_IGNORED);
                }
                // An export with no enabled channel to an MRT or MRTZ writes nothing. Report that exact behavior as an observation.
                if pair.pixel.as_ref().is_some_and(|p| p.export_no_write) {
                    notes.push(super::drawstate::refusal::EXPORT_NO_WRITE);
                }
                // A register the console's layout (gfx103) does not have holds a value: counted, not refused (`drawstate::gfx10_only_register`).
                if let Some(name) = super::drawstate::gfx10_only_register(regs) {
                    notes.push(name);
                }
                // The depth bias of the two faces, when Vulkan's one state is the front face's (`drawstate::depth_bias`): not a hole
                // when the draw was made once for each face (`Recorded::Split`).
                if matches!(recorded, Recorded::Drawn { color_suppressed: true, .. }) {
                    notes.push(super::drawstate::refusal::BLEND_DUAL_NO_SECOND_EXPORT);
                }
                if !matches!(recorded, Recorded::Drawn { split: true, .. }) && super::drawstate::depth_bias(regs, targets::ctx(regs, 0x28814), false, tgt.depth.and_then(|d| d.bias_format())).is_ok_and(|b| b.2) {
                    notes.push(super::drawstate::refusal::DEPTH_BIAS_FACES);
                }
                // The colour write conversion bits against the card's own Vulkan conversion (`targets::conversion_holes`): drawn, with the named hole.
                targets::conversion_holes(regs, &tgt, &mut notes);
                // A private multi-instanced draw that names an ids table whose vertex program names no instance-id VGPR never reads it
                // (a label); one that does is given the table (`bind_instance_ids`).
                if c.instance_ids.is_some_and(|ids| ids != 0) && pair.vertex.fetch.names_instance_id() == Ok(false) {
                    notes.push(refusal::MULTI_INSTANCED_IDS_UNREAD);
                }
                Ok(Drawn { area: if notes.is_empty() { None } else { area_of(regs, &tgt, &facts, sel, indexed) }, notes })
            }
        }
    }

    /// The second form of the program a draw needs, if it needs one (`form_need`): ready (a replay waits for it), refused by name, or
    /// still being built (live play: `form_pending`, the draw is held back). A store with no forms refuses it by the name the draw had
    /// before forms existed.
    #[allow(clippy::too_many_arguments)]
    fn second_form<const OBSERVE: bool>(&self, cx: &Ctx<'_>, pair: &StagePair, program: &Arc<GraphicsProgram>, key: &GraphicsKey,
        tgt: &Targets, facts: &DsFacts, state: &EmitState, sel: ColorSelect, at: &At, regs: &Regs, shadow: Option<&mut DrawVisit<'_>>,
    ) -> Result<Option<Arc<GraphicsProgram>>, &'static str> {
        // The rasterizer-state forms of the draw (`state.pa.form`, covpa2v2) ride on the same key as the pixel stage's colour and dual-source forms (`form_need`) and
        // its output forms (`ps_out_need`, covpa2r).
        let pa = state.pa.form;
        // The folds of the colour exports a draw needs for FORCE_DST_ALPHA_1 and for DEGAMMA beside a logic operation (`fold_need`, covcb2b2, covcb2b3):
        // a carry fold fills the second source itself (the program's own stored-form need is not asked), a fold that reads the program's second export
        // is the dual-source layout of slot 0 as well. A draw with no pixel stage has none.
        let fold = if pair.pixel.is_some() { fold_need(regs, tgt, state, sel)? } else { None };
        let carry = fold.is_some_and(|f| f.carry());
        let consumes = fold.is_some_and(|f| f.second_used());
        let (need, out, swz, ordered) = match pair.pixel.as_ref() {
            Some(p) => {
                let need = if carry { None } else { form_need(p, tgt, state, sel)? };
                #[cfg(feature = "form-probe")]
                let need = forms::probe::apply(need, p, tgt, key, program, cx.shaders);
                if consumes {
                    // The program's export 1 is the second source: the form needs it, and no slot after it may be written.
                    if p.mrt_mask & 3 != 3 {
                        return Err(super::drawstate::refusal::BLEND_DUAL_NO_SECOND_EXPORT);
                    }
                    for slot in 2..tgt.color_count() {
                        if tgt.colors[slot].is_some() && p.mrt_mask >> slot & 1 != 0 && sel.mask(slot) != 0 {
                            return Err(super::drawstate::refusal::BLEND_DUAL_OTHER_TARGET_WRITTEN);
                        }
                    }
                } else if carry {
                    // No other output Location may be written (VUID-vkCmdDraw-maxFragmentDualSrcAttachments-09239).
                    for slot in 1..tgt.color_count() {
                        if tgt.colors[slot].is_some() && p.mrt_mask >> slot & 1 != 0 && sel.mask(slot) != 0 {
                            return Err(super::drawstate::refusal::BLEND_DUAL_OTHER_TARGET_WRITTEN);
                        }
                    }
                }
                if carry {
                    // The device must offer the second source (the carry is the draw's SRC1 factor).
                    self.dev.dual_source_ok()?;
                }
                // The slots whose target stores the pixel stage's components in another order (`ColorTarget::swap`) the draw writes: one pass
                // over at most 8 slots, no allocation; a draw whose targets keep the format's own order pays nothing more.
                let mut swz = [0u32; 8];
                for slot in 0..tgt.color_count() {
                    if let Some(t) = tgt.colors[slot].filter(|t| t.swz != 0 && p.mrt_mask >> slot & 1 != 0 && sel.mask(slot) != 0) {
                        swz[slot] = t.swz;
                    }
                }
                let ordered = swz != [0; 8];
                let need = match (need, ordered) {
                    (None, false) => None,
                    (None, true) => Some((0, false)),
                    (found, _) => found,
                };
                (need, ps_out_need(regs, p, tgt, state)?, swz, ordered)
            }
            // Per-pixel AA masks need the pixel stage's `SampleMask` output (`pastate::aa_masks`), a line or point depth offset its `FragDepth` output:
            // a draw with no pixel stage gets a generated minimal one (`forms::build_generated`), made of the vertex stage's source. A draw that needs
            // neither has no such form (two register tests).
            None => (None, ps_out_need_no_pixel(regs, tgt.raster.samples, state.topology, tgt.depth.is_some())?, [0; 8], false),
        };
        // The depth-block kinds (`dbforms`): what the draw's DB registers ask of the one stored program beyond its colour outputs (a draw with a pixel stage only).
        let kinds = match pair.pixel.as_ref() {
            Some(p) => dbforms::kinds(regs, p, tgt, facts, state, sel, crate::gpu::offer_modes::current())?,
            None => 0,
        };
        let generated = pair.pixel.is_none() && !out.is_default();
        let pa = rdna::translate::PaForm { persp_off: pa.persp_off && pair.pixel.is_some(), ..pa };
        if need.is_none() && out.is_default() && pa == rdna::translate::PaForm::default() && kinds == 0 && fold.is_none() {
            return Ok(None);
        }
        let (mut classes, dual) = need.unwrap_or((0, false));
        if let (Some(f), Some(p)) = (fold, pair.pixel.as_ref()) {
            // The fold form writes each folded slot as the float output it blends (an untyped export the stored form writes in three classes
            // is typed float) and needs the program to export the slot. In the dual-source layout (the program's own second source, a carry or a
            // consumed second export) only slot 0 is folded: the layout has no output after it.
            if f.slots() & !(p.mrt_mask as u8) != 0 || ((dual || carry || consumes) && f.slots() & !1 != 0) || (dual && carry) {
                return Err(super::drawstate::refusal::FORCE_DST_ALPHA_UNEXPRESSIBLE);
            }
            for slot in (0..8usize).filter(|&slot| f.slots() >> slot & 1 != 0 && p.mrt_split >> slot & 1 != 0) {
                classes = (classes & !(3 << (2 * slot))) | FormKey::pack([(slot, 0)]);
            }
        }
        if dual {
            self.dev.dual_source_ok()?;
        }
        // The stage each part is made from: the pixel stage for the colour forms, the output forms and the linear interpolation (the vertex stage for the generated
        // pixel stage of a draw with none), the vertex stage for the rest. A stage that cannot be given a form (no source: a store without forms) refuses by the name
        // the draw had before forms existed.
        let pixel_part = need.is_some() || pa.persp_off || !out.is_default() || kinds != 0 || fold.is_some();
        let vertex = if pa.vertex_part() {
            match pair.vertex.form.as_ref().filter(|_| pair.vertex.clip_info.is_some()) {
                Some(v) => Some(v),
                None => return Err(super::pastate::unserved(pa)),
            }
        } else {
            None
        };
        let src = if generated {
            pair.vertex.form.as_ref().ok_or(forms::refusal::NO_SOURCE)?
        } else if pixel_part {
            match pair.pixel.as_ref().and_then(|p| p.form.as_ref()) {
                Some(src) => src,
                None if need.is_none() && pa.persp_off => return Err(super::drawstate::refusal::PERSP_CORR_OFF),
                None if fold.is_some() => return Err(if dual { super::drawstate::refusal::BLEND_DUAL_SOURCE } else { super::drawstate::refusal::FORCE_DST_ALPHA_UNEXPRESSIBLE }),
                None if need.is_none() => return Err(forms::refusal::NO_SOURCE),
                None => return Err(if dual { super::drawstate::refusal::BLEND_DUAL_SOURCE } else if ordered { targets::refusal::TARGET_SWAP_UNMAPPED } else { refusal::MRT_CLASS_MISMATCH }),
            }
        } else {
            vertex.ok_or(refusal::MRT_CLASS_MISMATCH)?
        };
        let pixel = if generated { pair.pixel_off.unwrap_or(0) } else { pair.pixel.as_ref().map_or(0, |p| p.code_hash) };
        let key = FormKey {
            vertex: key.vertex, pixel, instance_slot: key.instance_slot, shared: key.key,
            rt: key.rt.and_then(Result::ok), classes, dual, out, generated, pa, swz, kinds, fold,
        };
        self.form_of::<OBSERVE>(cx, src, vertex, program, key, shadow, at)
    }

    /// The form of `key` from the store's service: ready, or the named stop (`form_pending` while it is built in live play, its refusal otherwise).
    #[allow(clippy::too_many_arguments)]
    fn form_of<const OBSERVE: bool>(&self, cx: &Ctx<'_>, src: &forms::FormSource, vertex: Option<&forms::FormSource>, program: &Arc<GraphicsProgram>, key: FormKey,
        shadow: Option<&mut DrawVisit<'_>>, at: &At,
    ) -> Result<Option<Arc<GraphicsProgram>>, &'static str> {
        match cx.shaders.second_form(&FormRequest { key, src, base: program, vertex, stored: None }) {
            forms::Form::Ready(f) => Ok(Some(f)),
            stopped @ (forms::Form::Pending | forms::Form::Refused(_)) => {
                let name = match stopped {
                    forms::Form::Pending => {
                        cx.defer_form(forms::PendingForm::Graphics(key));
                        forms::refusal::PENDING
                    }
                    forms::Form::Refused(name) => name,
                    forms::Form::Ready(_) => unreachable!(),
                };
                if OBSERVE && let Some(visit) = shadow {
                    visit.scope.translation_draw.form_stopped = true;
                    allwhy::what_if::translation_seal::refused_form(visit.scope, *at, cx.shaders, &key, name,
                        cx.unrun.tainted_now() || !self.stood.is_empty());
                }
                Err(name)
            }
        }
    }

    /// The rect form of the program a rect-list draw (VGT_PRIMITIVE_TYPE 7 or 17) needs: the program with its vertex object made again with the
    /// geometry stage as its next stage and the geometry object `rdna::translate::gs::rect_list_gs` made for the program's own outputs
    /// (`forms::build_rect`): each three vertices are one rectangle, the geometry stage emits the strip v0 v1 v2 v3 with v3 = v1 + v2 - v0 for the
    /// position, every parameter and the clip distances (the topology of the vertex stage is the triangle list, `draw_topology_predicate`).
    /// Ready (a replay waits for it), refused by name, or still being built (live play: `form_pending`, the draw is held back).
    ///
    /// The one check, a named stop, comes before the lookup: a device without the geometry stage (`Capabilities::geometry_shader`, the device's own
    /// report). The vertex stage's `Layer` and `ViewportIndex` are passed by the geometry stage, a pixel stage fed by a barycentric geometry stage
    /// has its barycentrics made by the same stage (`rectgs`), and the primitive restart is the index form's (`indexform`). `provoking_last`: the
    /// layer and viewport index come from the rectangle's last vertex (PA_SU_SC_MODE_CNTL.PROVOKING_VTX_LAST), else its first; part of the form's key.
    fn rect_form<const OBSERVE: bool>(&self, cx: &Ctx<'_>, pair: &StagePair, program: &Arc<GraphicsProgram>, regs: &Regs, indexed: bool, provoking_last: bool) -> Result<Arc<GraphicsProgram>, &'static str> {
        rect_list_admitted(regs, indexed, self.dev.caps().geometry_shader)?;
        let Some(vertex) = pair.vertex.form.as_ref() else { return Err(forms::refusal::NO_SOURCE) };
        let (ps_in_mask, bary) = match pair.pixel.as_ref() {
            None => (0, None),
            Some(p) => {
                let Some(form) = p.form.as_ref() else { return Err(forms::refusal::NO_SOURCE) };
                // A pixel stage fed by a barycentric geometry stage (a device without fragment barycentrics): the rect form's one geometry stage also makes
                // the barycentrics and the per-vertex values (`rectgs::bary_gs_with`).
                (form.tr.out.in_mask, form.tr.out.bary_gs.as_ref())
            }
        };
        let request = forms::RectRequest { vertex, ps_in_mask, bary, provoking_last, base: program };
        match cx.shaders.rect_form(&request) {
            forms::Form::Ready(f) => Ok(f),
            forms::Form::Pending => {
                cx.defer_form(forms::PendingForm::Rectangle(request.key()));
                Err(forms::refusal::PENDING)
            }
            forms::Form::Refused(name) => Err(name),
        }
    }

    /// Records the draw or returns an empty scissor with no observable draw work.
    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(feature = "loop-watchdog"), allow(unused_variables))]
    fn draw_checked<const OBSERVE: bool, const WHAT_IF: bool>(
        &mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, pair: &StagePair, program: &Arc<GraphicsProgram>, key: &GraphicsKey, tgt: &Targets, facts: &DsFacts,
        mut sel: ColorSelect, issue: &Issue, pops: targets::PopsForm, mut evidence: Option<&mut allwhy::Evidence>, mut shadow: Option<&mut DrawVisit<'_>>, watch: impl RangeWatch,
    ) -> Result<Recorded, &'static str> {
        // The recorder's write epoch before this command declares anything: a batch of resolves is joined only if nothing wrote
        // memory since its last command (`resolve::Resolver::joins`).
        let epoch0 = cx.io.rec.write_epoch();
        // A tessellation chunk (`issue` set its step): the state is decoded with the patch list as the triangle list (the primitive type only names the topology;
        // `tess_state` sets the patch list and the patch size after the state), every other register as the game wrote it.
        let tess = self.tess.step.is_some();
        let tess_regs;
        let regs = if tess {
            let mut swapped = c.regs.clone();
            swapped.set(Space::Uc, 0x242, (c.regs.get(Space::Uc, 0x242) & !0x3F) | 4);
            tess_regs = swapped;
            &tess_regs
        } else {
            c.regs
        };
        let caps = self.dev.caps();
        // DB_SHADER_CONTROL.MASK_EXPORT_ENABLE is the program's own mask export (`drawstate::mask_export`).
        super::drawstate::mask_export(targets::ctx(regs, 0x2880C), pair.pixel.as_ref().is_some_and(|p| p.writes_sample_mask))?;
        // A draw whose two faces have different state (`drawstate::faces_differ`) is two draws of the same command, one for each
        // face, when no order of their fragments can show (`drawstate::faces_commute`, and stages that write nothing); else the
        // one draw with the front face's state and its named hole (the polygon types: the refusal).
        let face_input = (regs, tgt, facts, sel, issue.indexed(), pair);
        let (mut state, mut back) = if OBSERVE && let Some(visit) = shadow.as_deref_mut() {
            visit.with_target_evaluation(
                survey_seal::STATE_DECODED, "observed", "decoded_targets",
                rdna::seal::Provenance::Exact { facts: "native target state and the draw's proved fixed-function registers" },
                0, 0, face_input,
                |evaluation, visit, input| take_draw_face_state::<_, OBSERVE>(evaluation, input, Some(visit)),
                |visit, input| take_draw_face_state::<_, OBSERVE>(&mut rdna::seal::Evaluation::off(), input, Some(visit)),
            )
        } else {
            take_draw_face_state::<_, false>(&mut rdna::seal::Evaluation::off(), face_input, None)
        }?;
        drop_inactive_dual_sources(&mut state);
        if let Some(back) = &mut back {
            drop_inactive_dual_sources(back);
        }
        let scissors_empty = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut()
            .and_then(|visit| visit.exact_guard_evaluation("draw.state.scissors", 0, None))
        {
            admit_scissor_route(&mut evaluation, &state)
        } else {
            scissors_empty_check::<false>(&state).value
        };
        let plain_frontend = !tess && program.geometry.is_none() && pair.vertex.mesh.is_none() && !is_rect_list(regs);
        let clipped_empty = !scissors_empty && plain_frontend && !facts.clear_z && !facts.clear_s
            && reads::viewport_scissor_empty(&state)
            && back.as_ref().is_none_or(reads::viewport_scissor_empty);
        let vertex_quiet = (scissors_empty || clipped_empty) && plain_frontend
            && pair.vertex.writes_memory == Some(false) && pair.vertex.is_inert() && !pair.vertex.has_lod_effects()
            && targets::ctx(regs, 0x28B94) == 0;
        // Nothing of the draw is inside the scissor, and its vertex stage may store: it draws no pixel, but the console runs its vertex stage
        // (pre-raster work) and its stores happen. So the draw is recorded with the rasterizer discarded, the card's own fixed function: no
        // fragment is made, the vertex stage runs, and its stores are booked as this batch's writes like those of any other discard draw
        // (`shader_stores`). No proof of the stage's effects is asked for (owner G487). A clear draw acts on the whole render area of its pass and
        // is not drawn this way (it keeps the no-draw exit below, its stores booked as not run). A device without
        // `vertexPipelineStoresAndAtomics` never holds a program whose vertex stage stores (`Offer::stage_stores_refusal`, at translation).
        let discard_empty = scissors_empty && !vertex_quiet && !facts.clear_z && !facts.clear_s;
        if discard_empty {
            state.rasterizer_discard = true;
            if let Some(back) = &mut back {
                back.rasterizer_discard = true;
            }
        } else if scissors_empty || vertex_quiet {
            // Nothing of the draw is inside the scissor (of any viewport it can use): it draws no pixel.
            // Pre-raster work still runs on the game GPU: a vertex stage not proven quiet (a clear draw only) has its stores booked as not run.
            if OBSERVE {
                let evidence = evidence.as_deref_mut().expect("run-all evidence");
                for check in ["draw_recording:command_buffer", "draw_recording:target_and_resource_binding", "draw_recording:state_and_descriptor_record"] {
                    evidence.evaluated(check);
                }
            }
            if WHAT_IF && cx.unrun.run_all() && let Some(visit) = &mut shadow {
                visit.scope.shader_probe.no_work(*at, 0, tr::Stage::Vertex, "empty_scissors");
            }
            let scissor = state.scissor;
            let (x, y) = (i64::from(scissor.offset.x), i64::from(scissor.offset.y));
            let rect = if clipped_empty { (0, 0, 0, 0) } else {
                (x, y, x + i64::from(scissor.extent.width), y + i64::from(scissor.extent.height))
            };
            return Ok(Recorded::EmptyScissor(rect_to_taint(rect), !vertex_quiet));
        }
        let scissor = reads::rect_of(&state);
        let (width, height) = tgt.area().ok_or(targets::refusal::TARGET_SIZE)?;
        // (A discard draw of an empty scissor takes its render area from the target: VkRenderingInfo needs a non-zero render area
        // (VUID-VkRenderingInfo-None-08994 and -08995), and with the rasterizer discarded the scissor bounds nothing.)
        let area = if tgt.color_count() == 0 || discard_empty {
            (0, 0, width, height)
        } else {
            // AMD gc_10_3_0: the SCREEN, WINDOW, GENERIC and selected VPORT_SCISSOR_n TL/BR
            // fields, with PA_SC_MODE_CNTL_0.VPORT_SCISSOR_ENABLE, are decoded by state_of_faces.
            // Use the box of those active scissors clipped to the smallest attachment extent
            // (CB_COLORn_ATTRIB2.MIP0_WIDTH/HEIGHT for colour). The viewport transform alone
            // does not bound every primitive's coverage, e.g. a point expanded around its centre.
            // VkRenderingInfo: renderArea is “the render area that is affected by the render pass instance.”
            rect_to_taint(scissor)
        };
        // A rendering instance with no attachment has the render area of the scissors, which the device bounds
        // (VUID-VkRenderingInfo-renderArea-07815 and -07816); one compare, for a draw with no attachment only.
        if let Some(extent) = tgt.attachless {
            let limits = self.dev.max_framebuffer();
            let fits = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut().and_then(|visit| {
                let report = (u64::from(limits.0) << 32) | u64::from(limits.1);
                visit.exact_guard_evaluation("draw.state.attachless_extent", report, None)
            }) {
                admit_attachless_extent(&mut evaluation, extent, limits)
            } else {
                framebuffer_fits(extent, limits)
            };
            if !fits {
                return Err(targets::refusal::ATTACHLESS_AREA_OVER_DEVICE);
            }
        }
        // A draw the stored form cannot serve (a target of a class the stored form dropped from a slot, or a blend that reads the
        // second source) gets a second form of the program (`forms`): one hash lookup per such draw, nothing for the others.
        // A depth or stencil copy draw has none: its form is the copy form below, made of the stored program (`dbcopy::form`; a second form would build a vertex or
        // generated stage the copy never binds, inside the same budget).
        let formed: Arc<GraphicsProgram>;
        let original_color = sel;
        let mut color_suppressed = false;
        let second = if pair.copy { None } else {
            match self.second_form::<OBSERVE>(cx, pair, program, key, tgt, facts, &state, sel, at, regs, shadow.as_deref_mut()) {
                Err(super::drawstate::refusal::BLEND_DUAL_NO_SECOND_EXPORT) if self.publish_writes => {
                    color_suppressed = true;
                    suppress_draw_color(&mut state, &mut sel);
                    if let Some(back) = &mut back {
                        suppress_draw_color(back, &mut sel);
                    }
                    self.second_form::<OBSERVE>(cx, pair, program, key, tgt, facts, &state, sel, at, regs, shadow.as_deref_mut())?
                }
                other => other?,
            }
        };
        let program: &Arc<GraphicsProgram> = match second {
            Some(f) => {
                if OBSERVE && let Some(visit) = &mut shadow {
                    visit.scope.translation_draw.form = Some(Arc::clone(&f));
                }
                formed = f;
                &formed
            }
            None => program,
        };
        // The geometry set: the mesh form's launch and the draw's words (`mesh_launch`), refused by name where the device or the draw has none. A draw of
        // any other stage pays one `Option` test.
        let mesh = match pair.vertex.mesh {
            None => None,
            Some(m) => Some(self.mesh_launch(regs, c, pair, issue, &state, back.as_ref(), tgt, m, caps)?),
        };
        // A rect-list draw (types 7 and 17) is drawn through the program's rect form: its vertex object and the geometry object that adds the
        // fourth corner (`rect_form`). One hash lookup per rect draw; nothing for any other draw.
        let rect_formed: Arc<GraphicsProgram>;
        let program: &GraphicsProgram = if pair.copy {
            // A depth or stencil copy draw is drawn through its copy form (`dbcopy::form`): its vertex stage (and the rect geometry stage of a rect list) with the
            // plane-fetch pixel stage. One hash lookup per copy draw; nothing for any other draw.
            rect_formed = dbcopy::form(cx, pair, program, key, regs, tgt, &state, issue.indexed(), self.dev.caps().geometry_shader)?;
            &rect_formed
        } else if is_rect_list(regs) && pair.vertex.mesh.is_none() {
            if WHAT_IF {
                return Err(refusal::RECT_LIST_WHAT_IF);
            }
            rect_formed = self.rect_form::<OBSERVE>(cx, pair, program, regs, issue.indexed(), state.provoking_last)?;
            &rect_formed
        } else {
            program
        };
        if OBSERVE {
            let shaders = GraphicsShaders { vertex: program.vertex, geometry: program.geometry.unwrap_or_default(), fragment: pair.bound_pixel(program).unwrap_or_default() };
            self.observe_bound_program(c, cx, pair, program, tgt, facts, &state, back.as_ref(), issue, shaders, pops,
                evidence.as_mut().expect("run-all evidence"), shadow.as_deref_mut());
        }
        // The class of each exported slot against the bound target's (a store record made from a saved frame knows it).
        let bound: [Option<vk::Format>; 8] = std::array::from_fn(|i| tgt.colors[i].map(|c| c.format));
        if pair.pixel_off.is_none() {
            if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut().and_then(|visit| {
                survey_seal::exact(visit, survey_seal::PROGRAM_MRT, "exports_and_attachments", "selected program export classes and bound formats", 0)
            }) {
                admit_mrt_classes(&mut evaluation, program, &bound)?;
            } else {
                program_mrt_classes::<false>(program, &bound).value?;
            }
        }
        // Untyped colour outputs (`MRT_SPLIT`): the attachment of each is mapped to the Location of its target's class.
        let locations = match (pair.pixel.as_ref(), program.form.as_ref()) {
            // A second form maps the attachments by its own outputs.
            (Some(p), Some(m)) => {
                self.dev.locations_ok(m.count)?;
                Some(attachment_locations_of(p.mrt_mask, m.split, &m.classes, &m.at, m.dual, tgt)?)
            }
            (Some(p), None) if p.mrt_split != 0 => {
                self.dev.locations_ok(p.mrt_count)?;
                Some(attachment_locations(p, tgt)?)
            }
            _ => None,
        };
        let shaders = GraphicsShaders { vertex: program.vertex, geometry: program.geometry.unwrap_or_default(), fragment: pair.bound_pixel(program).unwrap_or_default() };
        // The modules whose f32 denormals the device decides (`float_denorm32_device_choice`), by handle: counted once a frame by the census tool.
        // Where the device offers the modes no flag is set and this is two bool tests.
        if C::ENABLED && program.denorm32_left[0] {
            cx.images.note_float_module(ash::vk::Handle::as_raw(program.vertex));
        }
        if C::ENABLED {
            if let (true, Some(px)) = (program.denorm32_left[1], pair.bound_pixel(program)) {
                cx.images.note_float_module(ash::vk::Handle::as_raw(px));
            }
        }
        state.validate(caps, shaders)?;
        if let Some(back) = &back {
            back.validate(caps, shaders)?;
        }
        program_bindings::<OBSERVE>(program, ProgramBinding::Pixel(pair), shadow.as_deref_mut())?;
        // One more job for an indirect draw: the args job that copies its records into the engine's indirect ring.
        let job_count = resolver_jobs(pair, issue, c.regs)?;
        let binding_jobs = if self.publish_writes {
            pair.vertex.resolver_job_count()? + pair.pixel.as_ref().map_or(Ok(0), StageIo::resolver_job_count)?
        } else {
            0
        };
        let jobs_fit = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut()
            .and_then(|visit| visit.exact_guard_evaluation("draw.program.resolver_capacity", 0, None))
        {
            admit_resolver_jobs(&mut evaluation, job_count)
        } else {
            resolver_jobs_fit(job_count)
        };
        if !jobs_fit {
            return Err(resolve::refusal::TOO_MANY);
        }
        if job_count != 0 {
            let ring_ready = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut()
                .and_then(|visit| visit.exact_guard_evaluation("draw.program.resolver_available", 0, None))
            {
                admit_resolver_ring(&mut evaluation, cx.ring)
            } else {
                resolver_ring_present(cx.ring)
            };
            if !ring_ready {
                return Err(resolve::refusal::NO_RING);
            }
        }
        // The stored program names every resource the translation binds, those the device resolves too; the lane binds the
        // others (`StageIo::cpu_items`).
        let v_items = pair.vertex.stage_items_at::<OBSERVE>("vertex", shadow.as_deref_mut())?;
        program_bindings::<OBSERVE>(program, ProgramBinding::Resources(GfxStage::Vertex, &v_items), shadow.as_deref_mut())?;
        let v_items = pair.vertex.cpu_items(v_items);
        let p_items = match &pair.pixel {
            Some(p) => {
                let items = p.stage_items_at::<OBSERVE>("pixel", shadow.as_deref_mut())?;
                program_bindings::<OBSERVE>(program, ProgramBinding::Resources(GfxStage::Pixel, &items), shadow.as_deref_mut())?;
                p.cpu_items(items)
            }
            None => Vec::new(),
        };
        // The order of the depth and stencil tests against a pixel program that writes memory (DB_SHADER_CONTROL's Z_ORDER and EXEC_ON_HIER_FAIL,
        // `targets::ps_order`): the program carries the declaration (it is in its spec, so in its store key, `targets::tests_declare_of`) and the
        // draw's own word must give the same one (`ps_shader_control_differs`: one program met with two order values). The census counts the
        // draws that write memory by the three fields and the order they got; a program that writes no memory returns at once.
        let order = match pair.pixel.as_ref() {
            Some(p) => {
                let early_and_late = crate::gpu::offer_modes::current().early_and_late;
                let ps = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut()
                    .and_then(|visit| survey_seal::pixel_execution(visit, early_and_late))
                {
                    targets::admit_ps_draw(&mut evaluation, regs, facts, tgt, p.writes_memory, early_and_late)
                } else {
                    targets::ps_draw_of(regs, facts, tgt, p.writes_memory, early_and_late)
                }?;
                let shader = targets::ctx(regs, 0x2880C);
                let tests_match = if OBSERVE && regs.proven_addr(targets::DB_SHADER_CONTROL) && let Some(writes) = p.writes_memory
                    && let Some(mut evaluation) = shadow.as_deref_mut().and_then(|visit| {
                        visit.exact_guard_evaluation("draw.program.pixel_tests_declaration", u64::from(early_and_late), None)
                    })
                {
                    admit_tests_declaration(&mut evaluation, program, shader, writes, early_and_late)
                } else {
                    stored_tests_match(program, shader, p.writes_memory == Some(true), early_and_late)
                };
                if !tests_match {
                    return Err(targets::refusal::PS_SHADER_CONTROL_DIFFERS);
                }
                let interlock = pops == targets::PopsForm::Interlock;
                let pops_matches = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut()
                    .and_then(|visit| visit.exact_guard_evaluation("draw.program.pixel_interlock_declaration", 0, None))
                {
                    admit_pops_declaration(&mut evaluation, program, pops)
                } else {
                    stored_pops_match(program, pops)
                };
                if !pops_matches {
                    return Err(targets::refusal::PS_SHADER_CONTROL_DIFFERS);
                }
                if program.pops_delivery_mask != 0 && !ps.no_stage {
                    if OBSERVE && self.stood.is_empty() && !cx.unrun.tainted_now() && let Some(visit) = shadow.as_deref_mut() {
                        targets::pops_delivery_what_if(regs, program.pops_delivery_mask, key, program.pixel, visit)?;
                    } else {
                        targets::pops_delivery(regs, program.pops_delivery_mask)?;
                    }
                }
                if C::ENABLED && interlock && cx.unrun.is_replay() && !ps.no_stage {
                    cx.images.note_ps_order(targets::ps_rows::OVERLAP_INTERLOCK);
                }
                // (The census counts a replay's draws only: a live draw takes no lock for it.)
                if C::ENABLED && ps.order != targets::PsOrder::Unseen && cx.unrun.is_replay() {
                    cx.images.note_ps_order(targets::ps_split_row(shader));
                    match ps.order {
                        targets::PsOrder::EarlyAndLate | targets::PsOrder::EarlyOnly => cx.images.note_ps_order(targets::ps_rows::EARLY_LATE),
                        targets::PsOrder::LateFallback => cx.images.note_ps_order(targets::ps_rows::LATE_FALLBACK),
                        _ => {}
                    }
                    if ps.early_alpha_to_mask {
                        cx.images.note_ps_order(targets::ps_rows::EARLY_ALPHA_TO_MASK);
                    }
                }
                // DEPTH_BEFORE_SHADER with a depth or stencil export: the early tests are kept and the export reaches no test
                // (`targets::early_export_is_inert`). Counted, whether or not the program writes memory.
                if C::ENABLED && targets::early_export_is_inert(shader) && cx.unrun.is_replay() {
                    cx.images.note_ps_order(targets::ps_rows::EXPORT_INERT_EARLY);
                }
                ps.order
            }
            None => targets::PsOrder::Unseen,
        };
        // A pixel stage that stores to an image: where the shader runs against the depth and stencil tests decides what
        // it stores. The stored stage has the early tests exactly when the game's DEPTH_BEFORE_SHADER (DB_SHADER_CONTROL
        // bit 12) asked; the draw's own bit must be that. Without the early tests the order is proven only when the
        // tests cannot reject a fragment (DB_DEPTH_CONTROL bit 0 stencil, bit 1 depth test, bit 3 depth bounds, bits 4 to
        // 6 ZFUNC where 7 is always), or the order is known (`order`: a program that writes memory has one, `ps_order`; one whose
        // memory writes the draw's own stage list contradicts does not).
        // A storage image whose T# a shader wrote is no item here (the device resolves it): it is the same store.
        if p_items.iter().any(|i| matches!(i, Item::StorageImage { .. })) || pair.pixel.as_ref().is_some_and(stores_gpu_image) {
            if OBSERVE && regs.proven_addr(targets::DB_SHADER_CONTROL) && let Some(mut evaluation) = shadow.as_deref_mut().and_then(|visit| {
                visit.exact_guard_evaluation("draw.program.pixel_storage_order", 0, None)
            }) {
                admit_pixel_storage(&mut evaluation, regs, tgt, program.ps_early_tests, Some(order))?;
            } else {
                pixel_storage_admission::<false>(regs, tgt, program.ps_early_tests, Some(order)).value?;
            }
        }
        if v_items.iter().any(|i| matches!(i, Item::StorageImage { .. })) || stores_gpu_image(&pair.vertex) {
            let supported = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut().and_then(|visit| {
                visit.exact_guard_evaluation("draw.stage.image_storage_stage", 0, Some("vertex_resource"))
            }) {
                admit_storage_stage(&mut evaluation, GfxStage::Vertex)
            } else {
                storage_stage_supported(GfxStage::Vertex)
            };
            // The vertex stage's descriptor words, asked of the ordered writer log when an executed command wrote them.
            if OBSERVE && let Some(visit) = shadow.as_deref_mut()
                && let Some(mut ordered) = wifdraw::stage_t::ordered_resource(visit, survey_seal::STORAGE_STAGE, survey::STAGE_STORAGE_STAGE, "vertex", &pair.vertex.reads)
            {
                let _ = admit_storage_stage(&mut ordered, GfxStage::Vertex);
            }
            if !supported {
                return Err(refusal::STORAGE_IMAGE_VERTEX);
            }
        }
        // What the draw reads and writes, resolved to keys now (nothing recorded yet).
        let mut needs: Vec<UseKey> = Vec::new();
        for (stage, io, items) in [("vertex", Some(&pair.vertex), &v_items), ("pixel", pair.pixel.as_ref(), &p_items)] {
            let Some(io) = io else { continue };
            watch.stage(stage);
            for item in items {
                match *item {
                    Item::Buffer { res, .. } | Item::Address { res } | Item::Formatted { res } => {
                        watch.resource(res);
                        let mut bind = || if OBSERVE && let Some(mut evaluation) =
                            survey_seal::resource(shadow.as_deref_mut(), survey_seal::BUFFER_DESCRIPTOR, stage)
                        {
                            io.admit_buffer_descriptor(&mut evaluation, res, watch)
                        } else {
                            io.buffer_with(res, watch)
                        };
                        let range = if watch.seals_ranges() {
                            watch.under_exact_vsharp(!cx.unrun.tainted_now(), bind)
                        } else {
                            bind()
                        };
                        if watch.enabled() && matches!(*item, Item::Buffer { .. })
                            && matches!(range, Err(refusal::BUFFER_UNBOUNDED | refusal::BUFFER_UNBOUNDED_GLOBAL)) {
                            watch.under_proof("storage_descriptor_with_finite_length_and_placeable_range", || {
                                super::ranges::observe_unplaced_storage(None, self.dev.min_storage_alignment(), self.dev.max_storage_range(), watch);
                            });
                        }
                        let (r, ..) = range?;
                        needs.push(UseKey::Buffer { base: r.base, len: r.len, write: io.is_written(res) });
                    }
                    Item::Image { res, .. } => {
                        needs.push(UseKey::Texture(io.image_descriptor_at::<OBSERVE>(res, false, stage, shadow.as_deref_mut())?));
                    }
                    Item::Sampler { res, .. } | Item::CompareSampler { res, .. } => {
                        if OBSERVE && let Some(mut evaluation) =
                            survey_seal::resource(shadow.as_deref_mut(), survey_seal::SAMPLER_DESCRIPTOR, stage)
                        {
                            io.admit_sampler_descriptor(&mut evaluation, res)?;
                        } else {
                            io.sampler(res)?;
                        }
                    }
                    Item::StorageImage { res, .. } => {
                        needs.push(UseKey::StorageTexture(io.image_descriptor_at::<OBSERVE>(res, true, stage, shadow.as_deref_mut())?));
                    }
                    Item::ImageTable { res, .. } => {
                        let entries = if OBSERVE && let Some(mut evaluation) =
                            survey_seal::resource(shadow.as_deref_mut(), survey_seal::TABLE_DESCRIPTOR, stage)
                        {
                            io.admit_table_descriptor(&mut evaluation, res)
                        } else {
                            io.table(res)
                        }?;
                        for t in entries.iter().flatten() {
                            if !needs.contains(&UseKey::Texture(t.raw)) {
                                needs.push(UseKey::Texture(t.raw));
                            }
                        }
                    }
                    Item::Sgpr { .. } => {}
                    #[cfg(feature = "loop-watchdog")]
                    Item::Watchdog { .. } => {}
                }
            }
        }
        // Decide a pattern change before any resource or command buffer work for this draw.
        let depth_draw = if tgt.raster.samples > 1 && tgt.depth.is_some() {
            let view = super::images::depth_target_spec(regs)?;
            // History covers the layers named by VkRenderingInfo::layerCount, starting at the view's base layer.
            let range = Subresources { mip: 0, levels: 1, layer: view.slice, layers: tgt.layered.unwrap_or(1) };
            let same = self.group.as_ref().filter(|g| g.rendering && g.targets == *tgt)
                .and_then(|g| g.depth_draw).filter(|d| d.range == range && d.view_layers == view.slice_count);
            if let Some(active) = same {
                Some((active, false))
            } else {
                let pattern = super::msaa::depth_pattern(tgt.raster.samples, &tgt.raster.locations).ok_or("sample_locations_not_offered")?;
                let custom = !caps.standard_sample_locations || matches!(tgt.raster.locations, super::msaa::Locations::Custom { .. });
                cx.images.depth_preflight(cx.io.rec, regs, range, pattern, custom, caps)?;
                Some((DepthDraw { pattern, custom, range, view_layers: view.slice_count }, true))
            }
        } else {
            None
        };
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
                    if let Item::Buffer { res, .. } | Item::Address { res } | Item::Formatted { res } = *item {
                        if !io.is_written(res) {
                            let r = io.buffer(res)?.0;
                            if r.len > 0 {
                                ranges.push(r);
                            }
                        }
                    }
                }
            }
            match issue {
                Issue::Auto(_) | Issue::Generated { .. } => {}
                Issue::Indexed { index, ids, .. } => {
                    ranges.push(index.range);
                    ranges.extend(ids.iter().map(|p| p.range));
                }
                Issue::Indirect { args, index, count_word, .. } => {
                    ranges.push(args.range);
                    ranges.extend(count_word.iter().map(|p| p.range));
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
        let mut cb = cx.io.rec.cmd();
        if OBSERVE {
            evidence.as_deref_mut().expect("run-all evidence").evaluated("draw_recording:command_buffer");
        }
        if let Some(n) = cx.io.rec.failed() {
            return Err(n);
        }
        if cb == vk::CommandBuffer::null() {
            return Err(refusal::DRAW_NO_COMMAND_BUFFER);
        }
        let rec0 = cx.io.rec.recording();
        // A draw whose descriptors the device resolves stays in the open instance when its resolve joins the open batch (no
        // dispatch to record); it ends the instance (here or below, if the batch turns out closed) when it must dispatch.
        // An image whose descriptor a shader wrote is sampled with no use declared: the images written before it must be visible
        // (one global barrier, outside the rendering instance), so such a draw does not stay in an instance that began before.
        let image_jobs = has_image_jobs(pair);
        let storage_jobs = [Some(&pair.vertex), pair.pixel.as_ref()].into_iter().flatten().any(|io| io.gpu_res.iter().any(|g| g.kind == resolve::Kind::Image && g.written));
        let join_runs = if job_count != 0 { cx.io.arena.device_runs() } else { None };
        let probe_resolver = WHAT_IF && cx.unrun.run_all() && shadow.is_some() && self.dev.records_table_probe();
        let joinable = join_runs.as_ref().is_some_and(|runs| {
            let stamp = resolve::Stamp { recording: cx.io.rec.recording(), start: epoch0, now: cx.io.rec.write_epoch() };
            self.dev.resolve_joins(cb, stamp, job_count, cx.ring, runs, cx.unrun.records_uses())
        });
        let mut resolver_launches = 0;
        // (A mesh draw has no table probe: the probe shaders are vertex and fragment stages.)
        let mut table_probes = if WHAT_IF && cx.unrun.run_all() && mesh.is_none()
            && let Some(visit) = &mut shadow
        {
            let multi_record = match issue {
                Issue::Indexed { ids: Some(_), .. } => c.num_instances > 1 && self.dev.caps().max_indirect_count > 1,
                Issue::Indirect { count, .. } => *count > 1,
                _ => false,
            };
            graphics_table_probes(key, pair, program, cx.shaders, visit.scope, multi_record)
        } else {
            None
        };
        // Vulkan vkCmdUpdateBuffer and vkCmdFillBuffer must be recorded outside
        // rendering. The normal group transition orders the previous STORE
        // before the LOAD for a draw which has private table blocks to initialize.
        let vrs_want = state.fsr.htile;
        let joins = (!WHAT_IF || table_probes.is_none()) && self.group.as_ref().is_some_and(|g| {
            (job_count == 0 || joinable) && g.rendering && g.depth_scratch.is_none() && g.cb == cb && g.rec == rec0 && self.dev.rendering_open(cb)
                // A draw that combines the HTILE rate joins only an instance that was made for one (a rendering instance has one
                // attachment, begun with it).
                && (!vrs_want || g.vrs_tried)
                && !(image_jobs && cx.io.rec.would_sync_unbounded_images(storage_jobs))
                && g.targets == *tgt
                && rect_contains(g.area, area)
                && depth_draw.is_none_or(|(d, _)| g.depth_draw.is_some_and(|p| p.range == d.range && p.view_layers == d.view_layers))
                // A group that samples its own depth target holds the plane it samples read-only: a draw that writes
                // that plane opens its own.
                && g.form.admits(ds_writes(facts))
                // A copy draw joins only a group that holds the same plane read-only through the same view (`dbcopy::joins`).
                && dbcopy::joins(g, pair, regs, tgt)
                && needs.iter().all(|n| g.declared.contains(n))
                // A texture of the group that is a copy of a plane taken before its first draw is not read by a later draw (the earlier
                // draws may have written the plane since).
                && !needs.iter().any(|n| matches!(n, UseKey::Texture(t) if g.copied.contains(t)))
                // A draw that reads the cell an attachment of the group writes (the feedback loop) begins an instance of its own: the barrier
                // before it (the instance break) orders every earlier draw's write, which no barrier inside the instance would.
                && !needs.iter().any(|n| matches!(n, UseKey::Texture(t) | UseKey::StorageTexture(t) if g.feedback_t.contains(t)))
                && uses.iter().all(|(k, b, u)| g.declared.contains(k) || !cx.io.rec.would_barrier(*b, *u))
        });
        // A write since the group began (a buffer write over the memory of an image it holds) left a cell of one of its views owed a
        // refill. A copy cannot be recorded inside a rendering instance (Vulkan, vkCmdCopyBufferToImage: "This command must only be
        // called outside of a render pass instance"), so a draw that would join ends the group; the next one resolves its resources
        // again and serves the cell before it begins (`prepare_group`). One emptiness test per joining draw while nothing is marked.
        let owed = joins && self.group.as_ref().is_some_and(|g| cx.images.group_refill_owed(&g.refill, g.depth));
        self.refill_breaks += u64::from(owed);
        let same = joins && !owed;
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
            if let Some((depth, false)) = depth_draw {
                cx.images.depth_preflight(cx.io.rec, regs, depth.range, depth.pattern, depth.custom, caps)?;
            }
            self.end_group();
            if image_jobs {
                cx.io.rec.sync_unbounded_images(storage_jobs);
            }
            let ordinary = back.is_none() && !tess && mesh.is_none() && !pair.copy && !color_suppressed
                && program.geometry.is_none() && program.generated == super::issue::seam::Generated::No
                && shaders.fragment != vk::ShaderEXT::null()
                && locations.as_deref().is_none_or(|map| map.iter().copied().eq(0..tgt.color_count() as u32));
            let replacements = if ordinary && job_count == 0 {
                self.color_replacements(cx, regs, issue, c.num_instances, &state, tgt, sel, pair, area)
            } else {
                0
            };
            let mut begun = self.prepare_group::<OBSERVE>(cx, regs, tgt, facts, &needs, &uses, (cb, rec0), pair, &v_items, &p_items, job_count == 0, program.bindless, depth_draw.map(|(d, _)| d), area, (*at, replacements), evidence.as_deref_mut(), shadow.as_deref_mut(), watch);
            // An image the draw reads and renders on one cell was marked for the feedback loop (`ImageStore::want_feedback`): its next bind of the target
            // makes it again with the usage bit, so the draw is prepared once more. A second remake request is the named refusal (the bit was not given).
            if begun == Err(refusal::FEEDBACK_REMAKE) {
                let _ = cx.images.refill_watch_end();
                begun = self.prepare_group::<OBSERVE>(cx, regs, tgt, facts, &needs, &uses, (cb, rec0), pair, &v_items, &p_items, job_count == 0, program.bindless, depth_draw.map(|(d, _)| d), area, (*at, 0), evidence.as_deref_mut(), shadow.as_deref_mut(), watch);
            }
            // A surface one fetch of the draw held was replaced by a later fetch (a read of the same memory in another shape, a twin made, a
            // plane taken) or by another queue's call: the recorder refused its handle by name (`imagelife::Refuse::Buried`) when the group's uses
            // were declared. The store holds the replacement (its contents were moved by a copy recorded before the old image was buried), so the
            // draw is prepared once more and every target and texture is fetched again, as for the feedback remake above. A second refusal stays.
            // K9: prepared again until the fetch is stable, at most reshape_reprepare::REPREPARE_MAX times, each counted.
            begun = reshape_reprepare::settle(begun, || {
                let _ = cx.images.refill_watch_end();
                self.prepare_group::<OBSERVE>(cx, regs, tgt, facts, &needs, &uses, (cb, rec0), pair, &v_items, &p_items, job_count == 0, program.bindless, depth_draw.map(|(d, _)| d), area, (*at, 0), evidence.as_deref_mut(), shadow.as_deref_mut(), watch)
            });
            // A resolve that was refused keeps no list of its image uses (the watch stops with it, not at the next frame).
            if begun.is_err() {
                let _ = cx.images.refill_watch_end();
            }
            // (The batch the group's uses were declared in is the open one when this returns: `prepare_group` takes the command buffer after
            // its image uses, which may close the batch.)
            cb = begun?;
        }
        if OBSERVE {
            let evidence = evidence.as_deref_mut().expect("run-all evidence");
            evidence.evaluated("draw_recording:target_and_resource_binding");
            if job_count != 0 {
                evidence.unevaluated("draw_recording:device_resolve_record");
            }
        }
        // The state last recorded belongs to one batch's command buffer: another batch of the same pooled handle starts from nothing.
        self.check_recording(cb, cx.io.rec.recording());
        // (An empty-scissor discard draw tests no depth or stencil: no fragment is made, so it reads none of the targets' old contents.)
        let reads = if discard_empty { reads::Reads::default() } else { reads::reads_of(&state, tgt) };
        let replay = cx.unrun.records_uses();
        let run_all = cx.unrun.run_all();
        // A shader-selected layer or viewport does not prove an overwrite from register state.
        let overwrites = (replay && tgt.depth.is_some()).then(|| {
            if tgt.layered.is_some() || !state.extra.is_empty() {
                reads::Overwrites::default()
            } else {
                reads::overwrites_of(&state, tgt, &reads)
            }
        });
        let rect = replay.then_some(scissor);
        let rasterizer_discard = state.rasterizer_discard;
        let prove = |cx: &Ctx<'_>, census: &C::Rows, visit: Option<&mut DrawVisit<'_>>| overwrites.as_ref().filter(|over| over.depth || over.stencil).and_then(|_| {
            let (arena, images, unrun) = (cx.io.arena, &*cx.images, &cx.unrun);
            let (unrun_has, image_newer) = (|r: GuestRange| unrun.covers(r), |r: GuestRange| images.guest_sync_owed(arena, r));
            let save = coverproof::SaveBytes { arena, unrun: &unrun_has, image_newer: &image_newer };
            let r = prove_depth_overwrite::<OBSERVE>(pair, regs, issue, c.num_instances, &state, tgt, back.is_some(), &save, visit);
            if C::ENABLED {
                C::record(census, |out| {
                    let name = r.as_ref().map_or_else(|e| *e, |_| coverproof::name::PROVED);
                    *out.cover.entry(name).or_default() += 1;
                });
            }
            r.ok()
        });
        let proved = if replay && !run_all { prove(cx, &self.census, None) } else { None };
        if OBSERVE && replay && run_all
            && let Some(visit) = &mut shadow
            && overwrites.as_ref().is_some_and(|over| over.depth || over.stencil)
        {
            let (arena, images, unrun) = (cx.io.arena, &*cx.images, &cx.unrun);
            // This read is consumed by the replay's hypothetical overwrite proof.
            // Its result does not change run-all depth coverage or draw admission.
            let visit = std::cell::RefCell::new(&mut **visit);
            let unrun_has = |r| writer_range::<true, false>(unrun, WriterRead::DepthOverwriteFetch, r, Some(&mut **visit.borrow_mut()));
            let image_newer = |r| images.guest_sync_owed(arena, r);
            let save = coverproof::SaveBytes { arena, unrun: &unrun_has, image_newer: &image_newer };
            let result = prove_depth_overwrite::<false>(pair, regs, issue, c.num_instances, &state, tgt, back.is_some(), &save, None);
            visit.borrow_mut().named(survey::DEPTH_OVERWRITE, 8, allwhy::what_if::Outcome::Assumed {
                pass: result.is_ok(), proof: "depth_overwrite_proof_requested",
            }, None, result.err().unwrap_or(coverproof::name::PROVED));
        }
        if OBSERVE {
            self.observe_depth_load(cx, regs, &reads, rect, evidence.as_mut().expect("run-all evidence"));
        }
        if OBSERVE && let Some(visit) = &mut shadow {
            self.what_if_depth_load(cx, regs, &reads, rect, visit);
        }
        self.check_depth_reads::<OBSERVE>(cx, regs, &reads, rect)?;
        if OBSERVE && run_all && !rasterizer_discard {
            let group = self.group.as_ref().expect("a group is open");
            // Vulkan Logical Operations gives CLEAR "0", COPY "s", COPY_INVERTED "not s", and SET "all 1s".
            let logic_reads_destination = state.logic_op.is_some_and(|op|
                !matches!(op, vk::LogicOp::CLEAR | vk::LogicOp::COPY | vk::LogicOp::COPY_INVERTED | vk::LogicOp::SET));
            for (surface, color) in group.colors.iter().zip(&state.colors) {
                if (color.enable || logic_reads_destination) && !color.write_mask.is_empty()
                    && let Some(surface) = surface
                    && cx.images.replay_map_order_unproven(surface.base, Some(surface.image))
                {
                    cx.unrun.taint_note(super::images::name::PRT_REPLAY_MAP_ORDER_UNPROVEN, surface.base, &[]);
                }
            }
        }
        // `--run-all`: the image store's stand-ins this draw's fetches made are reasons it is tainted. G487 carry (live too): the owed reads
        // (`stand.carry` makes the store note them, never a stand-in) are the same kind of reason.
        if cx.unrun.carry() {
            // (An owed read carries the roots of its writers: `images::note_stand_ins`.)
            super::images::note_stand_ins(&mut cx.unrun, cx.images.take_stand_ins());
        }
        // Reads that follow a skipped writer (after the checks above, so those keep their names): the draw refuses.
        check_unrun_reads::<OBSERVE>(cx, *at, pair, [&v_items, &p_items], issue, cx.io.arena.submission(at.queue, at.submit), shadow.as_deref_mut(), self.group.as_ref())?;
        let proved = if replay && run_all && !cx.unrun.tainted_now() { prove(cx, &self.census, shadow.as_deref_mut()) } else { proved };
        // ALIAS-07c: whether the draw is proved to write every texel of its colour targets (`images/alias/psword.rs`), asked only of a pixel program
        // whose exports `psfillproof` proved constant. The proof is `cover_of` (`coverproof::must_rect`) from the draw's own recorded state: its
        // scissor, viewport and primitives (a rect list, a full-screen triangle or a quad) read from the vertex bytes the draw binds, as the draw is
        // recorded, in the live path and the strict replay alike. The vertex bytes are read through `SaveBytes`: a range device work wrote, a
        // pending GPU write, a skipped writer or a newer image refuses (`cover_vs_load`), so no byte a GPU wrote is read by the CPU. A draw the
        // proof cannot give is `cover_unproven` with its coverproof name (`ImageStore::color_cover_why`). Cost: nothing for another program; for
        // one, a few vertices.
        let mut cover_why: Option<&'static str> = None;
        let color_cover: Option<bool> = pair.pixel.as_ref().filter(|p| p.ps_exports.is_some()).and_then(|_| {
            if tgt.depth.is_some() || tgt.layered.is_some() || !state.extra.is_empty() {
                return Some(false);
            }
            let area = tgt.area()?;
            let (arena, images, unrun) = (cx.io.arena, &*cx.images, &cx.unrun);
            let (unrun_has, image_newer) = (|r: GuestRange| unrun.covers(r), |r: GuestRange| images.guest_sync_owed(arena, r));
            let save = coverproof::SaveBytes { arena, unrun: &unrun_has, image_newer: &image_newer };
            match cover_of(pair, regs, issue, c.num_instances, &state, tgt, back.is_some(), Some(&save)) {
                Ok(r) => Some(r.0 <= 0 && r.1 <= 0 && r.2 >= i64::from(area.0) && r.3 >= i64::from(area.1)),
                Err(why) => {
                    cover_why = Some(why);
                    None
                }
            }
        });
        if let Some(why) = cover_why {
            cx.images.color_cover_why(why);
        }
        if OBSERVE && let Some(visit) = &mut shadow {
            use allwhy::what_if::Outcome;
            if cx.unrun.tainted_now() {
                visit.check(survey::DEPTH_OVERWRITE, 8, Outcome::NotApplicable("tainted_draw_cannot_prove_overwrite"), None);
            } else if !overwrites.as_ref().is_some_and(|over| over.depth || over.stencil) {
                visit.check(survey::DEPTH_OVERWRITE, 8, Outcome::NotApplicable("no_writable_unconditional_depth_or_stencil_plane"), None);
            }
        }
        let group = self.group.as_ref().expect("a group is open");
        // The vertex input: the vertex stage's attribute loads (`vtxin`), and which of its resources the vertex input unit does not serve
        // (read as raw buffers: their bind words and info blocks are written below).
        let vplan = {
            let first = first_instance_known(issue, pair);
            let limits = self.dev.fmt_limits();
            super::vtxin::of_stage(
                &pair.vertex,
                &limits,
                first,
                &|base, len| group.buffers.iter().find(|(k, _)| *k == (base, len)).map(|(_, b)| *b),
                &|f| self.dev.buffer_format_supports(f, vk::FormatFeatureFlags::VERTEX_BUFFER),
                program.bindless && pair.vertex.addressing.on,
            )?
        };
        let mut jobs = Vec::with_capacity(job_count);
        let mut writes: Vec<DescWrite> = Vec::new();
        let mut sgpr_pc_used = false;
        // The fixed layout: each stage's SGPR data is read by its device address, which the push constants hold.
        let mut sgpr_addrs = [0u64; 2];
        for (si, (io, items, stage)) in [(Some(&pair.vertex), &v_items, GfxStage::Vertex), (pair.pixel.as_ref(), &p_items, GfxStage::Pixel)].into_iter().enumerate() {
            let Some(io) = io else { continue };
            watch.stage(if si == 0 { "vertex" } else { "pixel" });
            let mut data = io.sgpr_data.clone();
            // The mesh form's draw words follow the stage's user words (`rdna::translate::meshgs::word`).
            if si == 0 && let (Some(m), Some(launch)) = (io.mesh, &mesh) {
                let at = usize::from(m.user_sgprs);
                if data.len() < at + launch.words.len() {
                    data.resize(at + launch.words.len(), 0);
                }
                data[at..at + launch.words.len()].copy_from_slice(&launch.words);
            }
            let mut sgpr_item = None;
            let mut stage_writes: Vec<DescWrite> = Vec::new();
            // `stagedecode::sgpr_block` ends at `tr::bind_info_offset`. Keep space through the translator's fixed layout
            // before appending table overflow. Clip, presence and LOD feedback are reserved below before any overflow.
            let bind_at = data.len();
            if program.bindless {
                let bind_end = bind_at + tr::BIND_INFO_DWORDS as usize * io.resources.len();
                let end = if io.table_layouts.is_empty() && io.pairs.is_empty() { bind_end } else { io.fixed_end.max(bind_end) };
                data.resize(end, 0);
            }
            // The clip control dword (`Spec::clip_planes`): after the SGPR data, and after a bindless stage's blocks.
            if let Some(at) = io.clip_info {
                let at = if program.bindless { io.fixed_end } else { at };
                if data.len() <= at {
                    data.resize(at + 1, 0);
                }
                // Bits 0..1 the clip planes, bits 16..31 the point size (`Spec::clip_planes`); a split draw's faces have one size between them.
                let point = std::iter::once(&state).chain(back.as_ref()).map(|s| s.point_size).find(|&p| p != POINT_SIZE_ONE).unwrap_or(POINT_SIZE_ONE);
                let clip_n = super::pastate::clip_normal(targets::ctx(regs, 0x28810), true);
                let form = state.pa.form;
                // A draw served by the near plane or the position transform of the vertex form takes its Z planes from the raw position (`pastate::form_plane_bits`); the
                // vertex form block follows the clip control dword and the LOD feedback address (`rdna::translate::vertex_form_info_offset`).
                data[at] = if si == 0 && (form.prog_near || form.xform) { super::pastate::form_plane_bits(clip_n) } else { super::drawstate::clip_plane_bits(clip_n) } | u32::from(point) << 16;
                if si == 0 && form.vertex_part() {
                    let area = tgt.area().ok_or(targets::refusal::TARGET_SIZE)?;
                    let g = super::pastate::geometry(regs, 0, area, || super::pastate::plain_triangles(regs));
                    let block = super::pastate::vertex_block(regs, form, clip_n, area, &g, super::drawstate::clip_negative_one(targets::ctx(regs, 0x28810)));
                    let from = at + 3;
                    if data.len() < from + block.len() {
                        data.resize(from + block.len(), 0);
                    }
                    data[from..from + block.len()].copy_from_slice(&block);
                }
            }
            // The presence word of a pixel stage (`StagePair::presence`): in the same place, after the same blocks.
            if let Some(at) = io.presence_at {
                let at = if program.bindless { io.fixed_end } else { at };
                if data.len() <= at {
                    data.resize(at + 1, 0);
                }
                data[at] = pair.presence;
            }
            // The LOD feedback of a stage translated with it (`lodfeed`): the buffer's address and the samplers' LOD values; what the images bound below add.
            let lod_stage = put_lod_stage(io, if si == 0 { tr::Stage::Vertex } else { tr::Stage::Fragment }, program.bindless, &mut data, super::lodfeed::feed_address, !run_all);
            let fixed_dwords = data.len();
            if program.bindless {
                for (res, layout) in io.table_layouts.iter().enumerate().filter_map(|(res, layout)| layout.map(|layout| (res, layout))) {
                    let len = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut().and_then(|visit| {
                        visit.exact_guard_evaluation("draw.stage.image_table_extent", res as u64, Some(io.table_extent_class(res)))
                    }) {
                        admit_table_extent(&mut evaluation, io.table_extent_len(res), super::bindless::table_gate)
                    } else {
                        io.table_extent_admission::<false>(res).value
                    };
                    // The table's descriptor words, asked of the ordered writer log when an executed command wrote them.
                    if OBSERVE && let Some(visit) = shadow.as_deref_mut()
                        && let Some(mut ordered) = wifdraw::stage_t::ordered_resource(visit, survey_seal::TABLE_EXTENT, survey::STAGE_TABLE_SHAPE, if si == 0 { "vertex" } else { "pixel" }, &io.reads)
                    {
                        let _ = admit_table_extent(&mut ordered, io.table_extent_len(res), super::bindless::table_gate);
                    }
                    let len = len?;
                    layout.reserve(&mut data, len);
                }
            }
            // A stage that reads its buffers by address has the zero page's address in the address block's header.
            if io.addressing.on {
                let z = self.dev.zero_page()?;
                data.get_mut(io.addressing.addr_info..io.addressing.addr_info + 2).ok_or(refusal::BINDING_MISMATCH)?.copy_from_slice(&[z as u32, (z >> 32) as u32]);
            }
            for item in items {
                match *item {
                    Item::Sgpr { binding, uniform } => sgpr_item = Some((binding, uniform)),
                    Item::Address { res } => {
                        // The range starts at the address itself (no bias): `{bias 0, stride, bytes, limit}` and `{address, bytes, marks}`.
                        watch.resource(res);
                        let (r, stride, limit) = io.buffer_with(res, watch)?;
                        // (An MTBUF load with a standard unpack reads the range by address: the V#'s layout and swizzle are checked.)
                        if io.fmt.has_form(res, Form::Unpacked) {
                            let Some(Resolved::Buffer(v)) = io.resources.get(res) else { return Err(refusal::BINDING_MISMATCH) };
                            let mine: Vec<_> = io.fmt.unpacked.iter().filter(|u| u.res == res).collect();
                            super::fmtbuf::unpacked_ok(v, &mine)?;
                        }
                        // (An empty range: the zero page and no length, every access out of range.)
                        let va = if r.len == 0 {
                            self.dev.zero_page()?
                        } else {
                            let (_, placed) = group.buffers.iter().find(|(k, _)| *k == (r.base, r.len)).ok_or(refusal::BINDING_MISMATCH)?;
                            self.dev.address_of(placed.buffer)?.checked_add(placed.offset).ok_or("buffer_device_address_overflow")?
                        };
                        let len = r.len as u32;
                        let ri = io.res_info + tr::RES_INFO_DWORDS as usize * res;
                        let ai = io.addressing.addr_info + (tr::ADDR_HEADER_DWORDS + tr::ADDR_INFO_DWORDS * res as u32) as usize;
                        data.get_mut(ri..ri + 4).ok_or(refusal::BINDING_MISMATCH)?.copy_from_slice(&[0, stride, len, limit]);
                        let kind = match io.resources.get(res) {
                            Some(Resolved::Buffer(v)) => {
                                let scalar = io.swz_use.get(res).is_some_and(|uses| uses.scalar);
                                (if !scalar && v.unchecked() { tr::ADDR_RANGE_UNCHECKED } else { 0 }) | super::fmtbuf::swizzle_kind(v) | super::fmtbuf::not_decided_kind(v)
                            },
                            _ => 0,
                        };
                        data.get_mut(ai..ai + tr::ADDR_INFO_DWORDS as usize).ok_or(refusal::BINDING_MISMATCH)?.copy_from_slice(&[va as u32, (va >> 32) as u32, len, u32::MAX, kind]);
                    }
                    Item::Formatted { res } => {
                        // An attribute has nothing to bind here (the vertex input state carries it, `vtxin`) unless the unit does not serve
                        // its resource: that one is a raw buffer by device address (`vplan.raw`), its info block and bind word written
                        // here as a raw texel buffer's are. A texel buffer is a view in the bindless table whose index the bind block holds.
                        let raw_attr = if si == 0 { vplan.raw.iter().find(|a| a.res == res).copied() } else { None };
                        if io.fmt.has_form(res, Form::Texel) {
                            watch.resource(res);
                            let (r, stride, limit) = io.buffer_with(res, watch)?;
                            let (_, placed) = group.buffers.iter().find(|(k, _)| *k == (r.base, r.len)).ok_or(refusal::BINDING_MISMATCH)?;
                            let limits = self.dev.fmt_limits();
                            // (A resource whose attributes are raw has one bind word for both forms: its texel accesses are raw too.)
                            let (word, info) = texel_index(program, stage, io, res, r.len, stride, *placed, &limits,
                                &|f, features| raw_attr.is_none() && self.dev.buffer_format_supports(f, features), watch)?;
                            // (A raw texel buffer is read by the resource's device address: the stage has the address block.)
                            if let TexelWord::Raw { view_refusal, layout, .. } = word {
                                if !io.addressing.on {
                                    return Err(view_refusal);
                                }
                                // A module that stores a scaled format here is counted once a frame by the census tool
                                // (`texel_scaled_store_cvt_rule`); else this is a shift and a compare per raw resource.
                                if super::fmtbuf::raw_is_scaled(layout) && io.fmt.texels.iter().any(|t| t.res == res && t.store) {
                                    let module = if si == 0 { Some(program.vertex) } else { program.pixel };
                                    if C::ENABLED {
                                        if let Some(m) = module {
                                            cx.images.note_scaled_store_module(ash::vk::Handle::as_raw(m));
                                        }
                                    }
                                }
                            }
                            let (class_word, index) = match word {
                                TexelWord::View { index, class_word } => (class_word, Some(index)),
                                TexelWord::Raw { class_word, .. } => (class_word, None),
                            };
                            let ri = io.res_info + tr::RES_INFO_DWORDS as usize * res;
                            // (A texel buffer's info block: the element size, the count of elements, the index scale: `fmtbuf::TexelInfo`.)
                            let _ = (limit, r);
                            data.get_mut(ri..ri + 4).ok_or(refusal::BINDING_MISMATCH)?.copy_from_slice(&[info.bound, info.stride, info.count, info.index_scale]);
                            if let Some(index) = index {
                                *data.get_mut(bind_at + tr::BIND_INFO_DWORDS as usize * res).ok_or(refusal::BINDING_MISMATCH)? = index;
                            }
                            // A V# with vertex fetches and texel accesses has one swizzle word: the two must agree (one word, not two).
                            let mut class_word = class_word;
                            let mut srgb = 0;
                            if let Some(raw) = raw_attr {
                                // (One layout word and one swizzle word for the resource: the attributes' must be the texel accesses'.)
                                match word {
                                    TexelWord::Raw { layout, .. } if layout == raw.layout => {}
                                    _ => return Err(super::fmtbuf::refusal::FORMAT_UNSUPPORTED),
                                }
                                if raw.info.swizzle != info.swizzle {
                                    return Err(super::fmtbuf::refusal::SWIZZLE_UNSUPPORTED);
                                }
                            } else if io.fmt.has_form(res, Form::Attribute) {
                                let Some(Resolved::Buffer(v)) = io.resources.get(res) else { return Err(refusal::BINDING_MISMATCH) };
                                let attrs: Vec<_> = io.fmt.attrs.iter().filter(|a| a.res == res).collect();
                                let (swizzle, _, attr_class) = super::fmtbuf::attribute_swizzle(v, &attrs)?;
                                if swizzle != info.swizzle {
                                    return Err(super::fmtbuf::refusal::SWIZZLE_UNSUPPORTED);
                                }
                                // (Both read the class of the V#'s own format from the one word.)
                                class_word = class_word.or(attr_class);
                                srgb = super::fmtbuf::srgb_word(v, &attrs);
                            }
                            // (The class of a view the code gave none, and the swizzle word the loads apply: `fmtbuf::bind_word`.)
                            let unchecked = matches!(io.resources.get(res), Some(Resolved::Buffer(v)) if v.unchecked());
                            *data.get_mut(bind_at + tr::BIND_INFO_DWORDS as usize * res + 1).ok_or(refusal::BINDING_MISMATCH)? = match word {
                                TexelWord::View { .. } => super::fmtbuf::bind_word(class_word, info.swizzle, info.lead, unchecked),
                                TexelWord::Raw { layout, .. } => super::fmtbuf::bind_word_raw(class_word, info.swizzle, layout, unchecked),
                            } | srgb;
                        } else if let Some(raw) = raw_attr {
                            // An attribute resource the unit does not serve: the raw texel buffer's info block (`fmtbuf::raw_texel_info`) and
                            // bind word, as `fmtbuf::bind_word_raw` makes them; the resource's address entry is the `Item::Address` above.
                            let Some(Resolved::Buffer(v)) = io.resources.get(res) else { return Err(refusal::BINDING_MISMATCH) };
                            if !io.addressing.on {
                                return Err(super::fmtbuf::refusal::VERTEX_INPUT_UNAVAILABLE);
                            }
                            let ri = io.res_info + tr::RES_INFO_DWORDS as usize * res;
                            data.get_mut(ri..ri + 4).ok_or(refusal::BINDING_MISMATCH)?.copy_from_slice(&[raw.info.bound, raw.info.stride, raw.info.count, raw.info.index_scale]);
                            *data.get_mut(bind_at + tr::BIND_INFO_DWORDS as usize * res + 1).ok_or(refusal::BINDING_MISMATCH)? = super::fmtbuf::bind_word_raw(None, raw.info.swizzle, raw.layout, v.unchecked());
                        } else if io.fmt.has_form(res, Form::Attribute) {
                            // A vertex attribute: the V#'s DST_SEL, for the loads that take it, in the bind block (a program with no bind
                            // block has no word for it: a swizzle is the named refusal there).
                            let Some(Resolved::Buffer(v)) = io.resources.get(res) else { return Err(refusal::BINDING_MISMATCH) };
                            let mine: Vec<_> = io.fmt.attrs.iter().filter(|a| a.res == res).collect();
                            let (swizzle, used, class_word) = super::fmtbuf::attribute_swizzle(v, &mine)?;
                            let srgb = super::fmtbuf::srgb_word(v, &mine);
                            // A V# that does not check the byte offset: the bind word flags it, and the info block gives the shader what it tests
                            // each attribute's element against (the stride, the bytes bound, the bytes of the element of its format).
                            let unchecked = v.unchecked();
                            if unchecked {
                                let (r, stride, _) = io.buffer(res)?;
                                let bytes = super::fmtbuf::attribute_bytes(v, &mine, used)?;
                                let ri = io.res_info + tr::RES_INFO_DWORDS as usize * res;
                                // (Dword 0: the V#'s own index limit in records, `u32::MAX` where it checks none: a lane past it reads 0 and is no hole.)
                                data.get_mut(ri..ri + 4).ok_or(refusal::BINDING_MISMATCH)?.copy_from_slice(&[v.index_limit(), stride, r.len as u32, bytes]);
                            }
                            if swizzle != 0 || class_word.is_some() || srgb != 0 || unchecked {
                                if !program.bindless {
                                    // (No word to choose by: the float input only, an integer V# is the named mismatch; an sRGB one has no decode.)
                                    if srgb != 0 {
                                        return Err(super::fmtbuf::refusal::FORMAT_UNSUPPORTED);
                                    }
                                    if swizzle != 0 {
                                        return Err(super::fmtbuf::refusal::SWIZZLE_UNSUPPORTED);
                                    }
                                    if class_word != Some(0) {
                                        return Err(super::fmtbuf::refusal::VERTEX_ATTR_CLASS_MISMATCH);
                                    }
                                }
                                *data.get_mut(bind_at + tr::BIND_INFO_DWORDS as usize * res + 1).ok_or(refusal::BINDING_MISMATCH)? = super::fmtbuf::bind_word(class_word, swizzle, 0, unchecked) | srgb;
                            }
                        }
                    }
                    Item::Buffer { binding, res } => {
                        // A bindless translation numbers its push set bindings without the table's images: the stored row's slot.
                        let binding = if program.bindless { stored_buffer_slot(program, stage, res)? } else { binding };
                        let (r, stride, limit) = io.buffer(res)?;
                        let (_, placed) = group.buffers.iter().find(|(k, _)| *k == (r.base, r.len)).ok_or(refusal::BINDING_MISMATCH)?;
                        if r.len == 0 && !self.dev.null_storage() {
                            return Err("buffer_null_descriptor_unavailable");
                        }
                        watch.resource(res);
                        let (buffer, offset, range) = place_buffer(io, res, r.len, *placed, self.dev.min_storage_alignment(), self.dev.max_storage_range(), stride, limit, &mut data, watch)?;
                        stage_writes.push(DescWrite::Buffer { binding, uniform: false, buffer, offset, range });
                    }
                    Item::Image { binding, res } => {
                        let t = io.texture(res)?;
                        put_image_class(io, res, &t, &mut data)?;
                        put_lod_info(io, res, &t, io.res_info + tr::RES_INFO_DWORDS as usize * res, &mut data, lod_stage)?;
                        let form = io.image_uses_of(res).key_form();
                        let (_, s) = group.textures.iter().find(|(k, _)| *k == (t, form)).ok_or(refusal::BINDING_MISMATCH)?;
                        // A plane of a depth or stencil image is in DEPTH_STENCIL_READ_ONLY_OPTIMAL when read (`barrier.rs`
                        // `layout_of`), as the draw's own read-only depth target is: the descriptor names that layout.
                        let depth_image = s.image_aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
                        let depth = group.depth_read.contains(&t) || depth_image;
                        let (layout, purpose) = sampled_layout(depth, group.held_layout(s.image));
                        // The array form of a T# the draw also reads as a plain image: a key of its own.
                        let purpose = form_purpose(purpose, group.textures.iter().map(|(k, _)| k), t, form)?;
                        // The sRGB view of a force-degamma use is a view of its own, so a key of its own (`Purpose::srgb_of`).
                        let purpose = io.image_uses_of(res).view_purpose(purpose);
                        if program.bindless {
                            let key = (!group.compare_copies.contains(&s.view)).then(|| super::bindless::Key::tsharp(&t, purpose));
                            data[bind_at + tr::BIND_INFO_DWORDS as usize * res] = bindless_index(program, stage, res, if s.is_null() { Bound::Null } else { Bound::Sampled(s.view, layout, key) }, Some(super::compute::image_num_class(Tsharp::decode(&t).format)?.code()))?;
                        } else {
                            stage_writes.push(if depth && !group.shared.contains(&s.image) { DescWrite::DepthRead { binding, view: s.view } } else { DescWrite::Image { binding, view: s.view, layout } });
                        }
                    }
                    Item::Sampler { binding, res } => {
                        let words = io.sampler(res)?;
                        // A sampler held per pair has its rows below.
                        if io.paired(program.bindless, res) {
                            continue;
                        }
                        let s = (words, io.uses_of(res, false, program.bindless)?);
                        let (_, smp) = group.samplers.iter().find(|(k, _)| *k == (s, false)).ok_or(refusal::BINDING_MISMATCH)?;
                        if program.bindless {
                            data[bind_at + tr::BIND_INFO_DWORDS as usize * res] = bindless_index(program, stage, res, Bound::Sampler(*smp, super::bindless::Key::ssharp_full(&s.0, false, s.1.border_dst_sel, s.1.perf_mod, s.1.border_table, s.1.lod_floor)), None)?;
                        } else {
                            stage_writes.push(DescWrite::Sampler { binding, sampler: *smp });
                        }
                    }
                    Item::CompareSampler { binding, res } => {
                        let words = io.sampler(res)?;
                        if io.paired(program.bindless, res) {
                            continue;
                        }
                        let s = (words, io.uses_of(res, true, program.bindless)?);
                        let (_, smp) = group.samplers.iter().find(|(k, _)| *k == (s, true)).ok_or(refusal::BINDING_MISMATCH)?;
                        if program.bindless {
                            // The comparing sampler's index is the bind row's second dword (`Translator::sampler_value`).
                            data[bind_at + tr::BIND_INFO_DWORDS as usize * res + 1] = bindless_index(program, stage, res, Bound::Sampler(*smp, super::bindless::Key::ssharp_full(&s.0, true, s.1.border_dst_sel, s.1.perf_mod, s.1.border_table, s.1.lod_floor)), None)?;
                        } else {
                            stage_writes.push(DescWrite::Sampler { binding, sampler: *smp });
                        }
                    }
                    Item::StorageImage { binding, res } => {
                        let t = io.storage_texture(res)?;
                        put_image_class(io, res, &t, &mut data)?;
                        let form = io.image_uses_of(res).key_form();
                        let (_, s) = group.storage.iter().find(|(k, _)| *k == (t, form)).ok_or(refusal::BINDING_MISMATCH)?;
                        let purpose = form_purpose(super::bindless::Purpose::Storage, group.storage.iter().map(|(k, _)| k), t, form)?;
                        if program.bindless {
                            data[bind_at + tr::BIND_INFO_DWORDS as usize * res] = bindless_index(program, stage, res, if s.is_null() { Bound::Null } else { Bound::Storage(s.view, super::bindless::Key::tsharp(&t, purpose)) }, Some(super::compute::image_num_class(Tsharp::decode(&t).format)?.code()))?;
                        } else {
                            stage_writes.push(DescWrite::StorageImage { binding, view: s.view });
                        }
                    }
                    Item::ImageTable { res, .. } => {
                        // An entry with no view, or one that
                        // is not the stored translation's kind of view, holds 0 (the null slot) and its reason: the
                        // shader's own refusal names it only when a lane selects it.
                        let entries = io.table(res)?;
                        let layout = io.table_layout(res)?;
                        let extent = io.table_extent(&data, res)?;
                        let (binding, classed) = draw_table_binding(program, stage, res)?;
                        let mut failed: Vec<(u32, String, u64)> = Vec::new();
                        let mut known = Vec::new();
                        let mut lod_overflow = false;
                        let uses = io.image_uses_of(res);
                        let form = uses.key_form();
                        for (k, entry) in entries.iter().enumerate() {
                            let Some(t) = entry else {
                                let admission = table_entry_admission::<false>(&cx.unrun, &*cx.images, None, uses.reach, None).value;
                                failed.push((k as u32, admission.expect_err("unusable row").to_string(), 0));
                                continue;
                            };
                            // LOD feedback keeps its separate fixed row. Its existing overflow diagnostic is independent of sampling.
                            if k < super::bindless::TABLE_FIXED {
                                put_lod_info(io, res, &t.raw, layout.lod_info + k, &mut data, lod_stage)?;
                            } else {
                                lod_overflow |= (t.raw[5] >> 25) & 1 != 0;
                            }
                            let admission = table_entry_admission::<OBSERVE>(&cx.unrun, &*cx.images, Some(t), uses.reach, shadow.as_deref_mut()).value;
                            // G487 carry: an entry whose contents nothing proved (a skipped writer may have written them) is bound as its view, as it
                            // is in queue order, and noted as a reason the draw is tainted; it is not the null slot. (`unusable_in_prepare`, an
                            // entry with no T#, stays the null slot: `Some(t)` is never that.)
                            let admission = match admission {
                                Err(name) if name != "unusable_in_prepare" && cx.unrun.carry() => {
                                    let roots = image_roots(cx, t.base, super::images::texture_bytes(&t.raw).ok());
                                    cx.unrun.taint_note(name, t.base, &roots);
                                    Ok(())
                                }
                                other => other,
                            };
                            if let Err(name) = admission {
                                failed.push((k as u32, name.to_string(), t.base));
                            } else if let Some((_, s)) = group.textures.iter().find(|(k, _)| *k == (t.raw, form)) {
                                let depth = group.depth_read.contains(&t.raw) || s.image_aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
                                let (layout, purpose) = sampled_layout(depth, group.held_layout(s.image));
                                let purpose = form_purpose(purpose, group.textures.iter().map(|(k, _)| k), t.raw, form)?;
                                let purpose = uses.view_purpose(purpose);
                                known.push(super::bindless::TableEntry { index: k as u32, words: t.raw, view: s.view, layout, purpose, base: t.base });
                            } else {
                                failed.push((k as u32, group.table_failed.iter().find(|(k, _)| *k == t.raw).map_or("texture_unresolved", |f| f.1).to_string(), t.base));
                            }
                        }
                        if lod_overflow {
                            super::lodfeed::taint(super::lodfeed::name::TABLE_OVERFLOW);
                        }
                        let (indices, slot_failed) = if group.compare_copies.is_empty() {
                            self.dev.image_table_slots(binding, classed, &known)?
                        } else {
                            comparison_table_slots(binding, classed, &known, &group.compare_copies)?
                        };
                        layout.entries(extent).write(&mut data, &indices);
                        failed.extend(slot_failed);
                        if !failed.is_empty() || entries.len() < tr::IMAGE_TABLE_LEN as usize {
                            if let Some(notes) = &cx.notes {
                                notes.add(super::ring::TableNote { at: *at, entries: entries.len() as u32, failed });
                            }
                        }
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
            // The pair rows (`StageIo::pairs`): each use of an S# takes the sampler object its image's view needs. For an image resource
            // one dword of each kind the pair has; for an image table, one per entry (the entries' mappings each name their sampler;
            // an entry with no T# takes the unmapped sampler, its image being the null slot). One slot lookup per distinct mapping.
            if program.bindless {
                for p in &io.pairs {
                    if p.table && io.empty_image_table(p.img) {
                        if p.compare {
                            let words = super::bindless::EMPTY_TABLE_COMPARE_SAMPLER;
                            let (_, sampler) = group.samplers.iter().find(|(k, _)| *k == ((words, Default::default()), true)).ok_or(refusal::BINDING_MISMATCH)?;
                            let binding = bindless_binding_of(&program.bindless_slots, stage, p.smp, None).ok_or(refusal::STORE_BINDINGS_DIFFER)?;
                            data[p.at + super::bindless::TABLE_FIXED] =
                                self.dev.table_sampler_slot(binding, *sampler, super::bindless::Key::ssharp_perf(&words, true, None, None))?;
                        }
                        continue;
                    }
                    let Ok(words) = io.sampler(p.smp) else { continue };
                    let uses = io.pair_uses(p)?;
                    for compare in [false, true] {
                        if !(if compare { p.compare } else { p.plain }) {
                            continue;
                        }
                        let kind = usize::from(compare);
                        let mut slot_of = |key: PairKey| -> Result<u32, &'static str> {
                            let (_, u) = uses.iter().find(|(m, _)| *m == key).ok_or(refusal::BINDING_MISMATCH)?;
                            let (_, smp) = group.samplers.iter().find(|(k, _)| *k == ((words, *u), compare)).ok_or(refusal::BINDING_MISMATCH)?;
                            let key = super::bindless::Key::ssharp_full(&words, compare, key.0, u.perf_mod, u.border_table, u.lod_floor);
                            if p.table {
                                let binding = bindless_binding_of(&program.bindless_slots, stage, p.smp, None).ok_or(refusal::STORE_BINDINGS_DIFFER)?;
                                self.dev.table_sampler_slot(binding, *smp, key)
                            } else {
                                bindless_index(program, stage, p.smp, Bound::Sampler(*smp, key), None)
                            }
                        };
                        // The sampler object of one image: its border mapping and the perf_mod of its own T# (`pair_uses`).
                        let key_of = |t: Option<&[u32; 8]>| -> Result<PairKey, &'static str> {
                            Ok((io.border_for(p.smp, t)?, crate::gpu::native_pass::rres_sampler::perf_mod_of_use(words, t), t.map_or(0, super::images::sampler_lod_floor)))
                        };
                        if p.table {
                            let extent = io.table_extent(&data, p.img)?;
                            let row = extent.column(p.at + kind * super::bindless::TABLE_FIXED, p.over_column + kind);
                            let null = (None, match io.resources.get(p.img) {
                                Some(Resolved::ImageTable(entries)) => io.null_perf(p.smp, entries),
                                _ => None,
                            }, 0);
                            let none = slot_of(null)?;
                            row.fill(&mut data, extent.len, none);
                            if let Some(Resolved::ImageTable(entries)) = io.resources.get(p.img) {
                                let mut known: Vec<(PairKey, u32)> = vec![(null, none)];
                                for (k, entry) in entries.iter().enumerate() {
                                    let Some(t) = entry else { continue };
                                    let key = key_of(Some(&t.raw))?;
                                    let slot = match known.iter().find(|(m, _)| *m == key) {
                                        Some(&(_, s)) => s,
                                        None => {
                                            let s = slot_of(key)?;
                                            known.push((key, s));
                                            s
                                        }
                                    };
                                    data[row.at(k)] = slot;
                                }
                            }
                        } else {
                            let key = match io.resources.get(p.img) {
                                Some(Resolved::Image(t)) => key_of(Some(&t.raw))?,
                                _ => key_of(None)?,
                            };
                            data[p.at + kind] = slot_of(key)?;
                        }
                    }
                }
            }
            // The images, samplers and buffers whose descriptors a shader wrote: the device writes the bindless indices of the first
            // two into the bind block, and a buffer's resource info block and address entry (the V# decoded as the CPU does).
            let mut stage_jobs: Vec<Job> = Vec::with_capacity(io.gpu_res.len());
            for g in &io.gpu_res {
                if !program.bindless {
                    return Err(resolve::refusal::NOT_BINDLESS);
                }
                if g.table {
                    let (expect, classed) = draw_table_binding(program, stage, g.res)?;
                    let row = io.table_layout(g.res)?.entries(io.table_extent(&data, g.res)?);
                    stage_jobs.extend(draw_table_jobs(&g.words, row, expect, classed.is_some()));
                    continue;
                }
                let out = (bind_at + tr::BIND_INFO_DWORDS as usize * g.res) as u32;
                // A sampler the device reads that the translation holds per pair: the resolver writes one row dword for each use too, under
                // the mapping the use's view needs (`Job::sampler_mapped`): the T# of an image the CPU holds gives it (`border_map` of an opaque
                // black S#, which the kernel applies only to an S# that is opaque black), for an image table each entry's own, and an entry with
                // no T# none. An image whose T# the device reads too has no mapping to give: `sampler_border_map_gpu_resolved`.
                if g.kind == resolve::Kind::Sampler {
                    let expect = program.bindless_slots.iter().find(|(s, r, _)| *s == stage && *r as usize == g.res).map(|b| b.2).ok_or(refusal::STORE_BINDINGS_DIFFER)?;
                    for p in io.pairs.iter().filter(|p| p.smp == g.res) {
                        if p.table && io.empty_image_table(p.img) {
                            continue;
                        }
                        if p.compare {
                            return Err(refusal::BINDING_MISMATCH);
                        }
                        match io.resources.get(p.img) {
                            Some(Resolved::Image(t)) if p.plain => stage_jobs.push(Job::sampler_mapped(g.words.clone(), p.at as u32, expect, Some(&t.raw))),
                            Some(Resolved::ImageTable(entries)) if p.plain => {
                                if io.gpu_res.iter().any(|r| r.table && r.res == p.img) {
                                    return Err(refusal::SAMPLER_BORDER_MAP_GPU_RESOLVED);
                                }
                                let extent = io.table_extent(&data, p.img)?;
                                let row = extent.column(p.at, p.over_column);
                                stage_jobs.extend(resolve::sampler_table_jobs(&g.words, expect, (0..extent.len.max(super::bindless::TABLE_FIXED)).map(|k| (row.at(k) as u32, entries.get(k).and_then(|e| e.as_ref()).map(|t| &t.raw)))));
                            }
                            Some(Resolved::Image(_) | Resolved::ImageTable(_)) => {}
                            _ => return Err(refusal::SAMPLER_BORDER_MAP_GPU_RESOLVED),
                        }
                    }
                }
                // A sampler the device reads that has its own bind row (one image resource): its sampler object carries the mapping that image's
                // view needs, looked up under the mapped key (`Job::sampler_mapped`); an image whose T# the device reads gives none to look up.
                let smap = if g.kind == resolve::Kind::Sampler && !io.paired(program.bindless, g.res) {
                    let imgs: Vec<usize> = io.sample_uses.iter().filter(|u| u.1 == g.res).map(|u| u.0).collect();
                    resolve::sampler_view(imgs, |img| match io.resources.get(img) {
                        Some(Resolved::Image(t)) => Some(t.raw),
                        _ => None,
                    })?
                } else {
                    None
                };
                stage_jobs.push(match g.kind {
                    resolve::Kind::Buffer => {
                        // Only the address form of the program reads a buffer whose V# the CPU cannot read.
                        if !io.addressing.on || !program.addressed.contains(&(stage, g.res as u32)) {
                            return Err(resolve::refusal::NOT_ADDRESSED);
                        }
                        let Some(&rdna::translate::ResSpec::Buffer { format, dst_sel }) = io.addressing.specs.get(g.res) else { return Err(refusal::STORE_BINDINGS_DIFFER) };
                        let info = (io.res_info + tr::RES_INFO_DWORDS as usize * g.res) as u32;
                        let entry = (io.addressing.addr_info + (tr::ADDR_HEADER_DWORDS + tr::ADDR_INFO_DWORDS * g.res as u32) as usize) as u32;
                        let formatted = io.addressing.formatted.get(g.res).copied().unwrap_or(false);
                        let unpacked_offset = if formatted { io.fmt.device_unpack_offset(g.res) } else { None };
                        Job::addressed_buffer(g.words.clone(), info, entry, (format, dst_sel), formatted, unpacked_offset)?
                            .with_buffer_proof(resolve::BufferProof {
                                scalar: io.swz_use.get(g.res).is_some_and(|u| u.scalar),
                                access: io.reach.get(g.res).copied().flatten(),
                            })
                    }
                    resolve::Kind::Image | resolve::Kind::Sampler => {
                        let expect = program.bindless_slots.iter().find(|(s, r, _)| *s == stage && *r as usize == g.res).map(|b| b.2).ok_or(refusal::STORE_BINDINGS_DIFFER)?;
                        match (g.kind, g.written) {
                            (resolve::Kind::Image, true) => Job::storage_image(g.words.clone(), out, expect),
                            (resolve::Kind::Image, false) => Job::image(g.words.clone(), out, expect),
                            _ => Job::sampler_mapped(g.words.clone(), out, expect, smap.as_ref()),
                        }
                    }
                    resolve::Kind::Load | resolve::Kind::Args => return Err(resolve::refusal::NOT_ADDRESSED),
                });
            }
            if WHAT_IF && let Some(probe) = table_probes.as_mut().and_then(|probes| probes[si].as_mut().ok()?.as_mut()) {
                probe.lookups.extend(io.table_layouts.iter().enumerate().filter_map(|(table, layout)| {
                    let entries = super::bindless::TableExtent::read(&data, layout.as_ref()?.bind).len;
                    Some(table_readback::Lookup { table, entries })
                }));
            }
            if let Some((binding, uniform)) = sgpr_item {
                // Keep the fixed-form check. Table overflow is read through the bindless stage's device address,
                // so the plain translation's uniform limit does not constrain those extra dwords.
                if program.bindless && uniform && fixed_dwords as u32 > tr::SGPR_UBO_MAX_DWORDS {
                    return Err(refusal::BINDLESS_SGPR_FORM);
                }
                let align = if uniform { self.dev.min_uniform_alignment() } else { self.dev.min_storage_alignment() };
                let up = if io.gpu_loads.is_empty() && stage_jobs.is_empty() {
                    self.dev.upload(&data, align)?
                } else {
                    if uniform {
                        data.resize(data.len().next_multiple_of(4), 0);
                    }
                    let up = self.dev.upload_resolved(cb, &data, align)?;
                    jobs.extend(io.gpu_loads.iter().cloned().chain(stage_jobs.drain(..)).map(|mut j| {
                        j.block = (up.buffer, up.offset);
                        j
                    }));
                    up
                };
                if program.bindless {
                    sgpr_addrs[si] = self.dev.address_of(up.buffer)? + up.offset;
                } else {
                    let range = if uniform { up.len.next_multiple_of(16) } else { up.len };
                    writes.push(DescWrite::Buffer { binding, uniform, buffer: up.buffer, offset: up.offset, range });
                }
            }
            sgpr_pc_used |= io.sgpr_pc.is_some();
            writes.extend(stage_writes);
        }
        // The records of an indirect draw: copied into the engine's ring, where the draw reads them (below).
        let mut indirect_at: Option<(vk::Buffer, u64, u64)> = None;
        let mut diagnostic_args = None;
        // The records of an indirect draw whose index range is the scanning form's (`indexform::ScanRecords`).
        let mut scan_records: Option<indexform::ScanRecords> = None;
        let stage_job_count = jobs.len();
        if let Issue::Indirect { indexed, args, count, stride, index, start_loc, count_word, .. } = issue {
            let slotted = indirect_slot(pair, *start_loc)?;
            let record = record_bytes(*indexed);
            // The ring holds, 16 bytes apart: the count word, then the records packed `record` apart (the stride Vulkan is
            // given is the record's own, so the game's stride is only the source's).
            let mut bytes = 16 + u64::from(*count) * record;
            // An indirect line loop's closing lines: a second region of the same allocation (`loop_close_start`): its count word, its records and the
            // pairs of indices they draw.
            let closes = loop_closes(issue, c.regs);
            let close_at = loop_close_start(*count, record);
            if closes {
                bytes = close_at + loop_close_bytes(*count);
            }
            let (buffer, offset, addr) = if WHAT_IF || (C::ENABLED && self.indirect_trace.is_some()) { self.dev.args_alloc_readback(bytes) } else { self.dev.args_alloc(bytes) }?;
            let src = |p: &Place| {
                let a = self.dev.buffer_address(p.buf.buffer);
                if a == 0 { Err(refusal::INDIRECT_ARGS_UNMAPPED) } else { Ok(a + p.buf.offset) }
            };
            let index_elems = match index {
                Some((ty, p)) => (p.range.len / index_type_bytes(*ty)).min(u64::from(u32::MAX)) as u32,
                None => 0,
            };
            // The draw's GE_INDX_OFFSET and the rebase of its index range are added to every output record's vertex word on the device (`ARGS_ADD_VERTEX`,
            // the same two's complement sum as a direct draw's vertex offset); the record's own word is still the packet's, checked as before.
            let add = index_offset_of(c.regs).wrapping_add(issue.rewrite().map_or(0, |r| r.vertex_offset()));
            let a = resolve::ArgsJob {
                src: src(args)?,
                guest: args.range.base,
                form: if *indexed { rdna::kernels::ARGS_FORM_INDEXED } else { rdna::kernels::ARGS_FORM_DRAW },
                count: *count,
                // The record's vertex word reaches no shader (the packet's location for it is 0); its first instance word only
                // where the vertex stage has a slot for it.
                flags: rdna::kernels::ARGS_ZERO_VERTEX | if slotted { 0 } else { rdna::kernels::ARGS_ZERO_INSTANCE } | if count_word.is_some() { rdna::kernels::ARGS_COUNT_WORD } else { 0 }
                    | if add != 0 { rdna::kernels::ARGS_ADD_VERTEX } else { 0 },
                src_stride: *stride,
                dst_stride: record as u32,
                index_elems,
                count_src: match count_word {
                    Some(p) => src(p)?,
                    None => 0,
                },
                count_dst: addr, tail_dst: 0, empty_last: 0,
                limits: [0, add as u32, 0],
                local: [1; 3],
            };
            if W::ENABLED && OBSERVE && shadow.is_some() {
                let arena = cx.io.arena;
                let current = |p: &Place| arena.save_hole(p.range).is_none() && !arena.gpu_image_dirty(p.range);
                let device_bytes = arena.gpu_written(args.range)
                    || count_word.as_ref().is_some_and(|p| arena.gpu_written(p.range));
                if device_bytes && current(args) && count_word.as_ref().is_none_or(current) {
                    diagnostic_args = Some((args.range.base, count_word.as_ref().map(|p| p.range.base), a.clone(),
                        wifdraw::indirect::Sources { records: args.buf, count: count_word.as_ref().map(|p| (p.range.base, p.buf)) }));
                }
            }
            if issue.rewrite().is_some_and(|r| r.is_record_scan()) {
                // The scanning index form reads the same records on the device and writes each output record's index count and first index (words 0 and 2).
                scan_records = Some(indexform::ScanRecords {
                    src: src(args)?,
                    src_stride: *stride,
                    dst: addr + 16,
                    dst_stride: record as u32,
                    count_word: match count_word {
                        Some(p) => src(p)?,
                        None => 0,
                    },
                    bound_elems: index_elems,
                    flags: a.flags & (rdna::kernels::ARGS_ZERO_VERTEX | rdna::kernels::ARGS_ZERO_INSTANCE | rdna::kernels::ARGS_COUNT_WORD),
                });
            }
            if closes {
                // The same records and count word, read again: the output records are `ARGS_CLOSE_LOOP`'s (20 bytes each, the indexed form), and the
                // job's local dwords carry the bound index range's address and width (0 for a draw that is not indexed).
                let mut close = a.clone();
                close.flags |= rdna::kernels::ARGS_CLOSE_LOOP;
                close.dst_stride = record_bytes(true) as u32;
                close.count_dst = addr + close_at;
                close.local = match index {
                    Some((ty, p)) => {
                        let base = src(p)?;
                        [base as u32, (base >> 32) as u32, index_type_bytes(*ty) as u32]
                    }
                    None => [0; 3],
                };
                jobs.push(Job::args(close, (buffer, offset + close_at + 16)));
            }
            jobs.push(Job::args(a, (buffer, offset + 16)));
            indirect_at = Some((buffer, offset, 16));
        }
        // The records of a private multi-instanced draw's ids table: one indexed record per instance, made on the device from the table
        // (the table may be a shader's output: no word is read here) into the same ring.
        if let Issue::Indexed { count, ids: Some(table), .. } = issue {
            let record = record_bytes(true);
            let bytes = 16 + u64::from(c.num_instances) * record;
            let (buffer, offset, _) = if WHAT_IF || (C::ENABLED && self.indirect_trace.is_some()) { self.dev.args_alloc_readback(bytes) } else { self.dev.args_alloc(bytes) }?;
            let a = self.dev.buffer_address(table.buf.buffer);
            if a == 0 {
                return Err(refusal::INDIRECT_ARGS_UNMAPPED);
            }
            let add = index_offset_of(c.regs).wrapping_add(issue.rewrite().map_or(0, |r| r.vertex_offset()));
            let job = resolve::ArgsJob {
                src: a + table.buf.offset,
                guest: table.range.base,
                form: rdna::kernels::ARGS_FORM_IDS,
                count: c.num_instances,
                flags: if add != 0 { rdna::kernels::ARGS_ADD_VERTEX } else { 0 },
                src_stride: 4,
                dst_stride: record as u32,
                index_elems: 0,
                count_src: 0,
                count_dst: 0, tail_dst: 0, empty_last: 0,
                // The ids form's index count (`rdna::kernels::ARGS_IDS_INDEX_COUNT`): the indices the draw draws (a line loop's closing one included).
                // The vertex offset is the draw's GE_INDX_OFFSET and the rebase of the range (`ARGS_ADD_VALUE`, limit y).
                limits: [issue.rewrite().map_or(*count, |r| r.out_elems()), add as u32, 0],
                local: [1; 3],
            };
            jobs.push(Job::args(job, (buffer, offset + 16)));
            indirect_at = Some((buffer, offset, 16));
        }
        // The index range the draw binds, rewritten on the device (`indexform`: a custom reset index at 8 or 16 bits, a line loop): the source
        // range's elements made 32-bit in the engine's ring, `ceil(n / 256)` jobs of the same resolver batch. One ring range of 4 bytes an index.
        let mut rewritten: Option<BufRef> = None;
        // The scanning index form's second phase: jobs that read what the first phase's wrote, so a batch of their own, recorded after the draw's others.
        let mut second_phase: Vec<Job> = Vec::new();
        if let Some(r) = issue.rewrite() {
            // The source range (none for a generated one: the device makes the indices from their ordinals).
            let source = match issue {
                Issue::Indexed { index, .. } => Some(index),
                Issue::Indirect { index: Some((_, p)), .. } => Some(p),
                Issue::Generated { .. } => None,
                _ => return Err(refusal::INDEX_REWRITE_SOURCE),
            };
            let address = match source {
                Some(source) => {
                    let address = self.dev.buffer_address(source.buf.buffer);
                    if address == 0 {
                        return Err(refusal::INDEX_REWRITE_SOURCE);
                    }
                    address + source.buf.offset
                }
                None => 0,
            };
            // A rewrite can allocate the shared argument ring before the first selected draw.
            let trace_args = C::ENABLED && self.indirect_trace.is_some();
            let (buffer, offset, out_addr) = if trace_args { self.dev.args_alloc_readback(r.ring_bytes()) } else { self.dev.args_alloc(r.ring_bytes()) }?;
            if r.scans() {
                // The scanning form: the block summaries (their own ring place), the first phase's jobs with the draw's others, the second phase's recorded
                // as a batch of its own after the first (`second_phase`).
                let (_, _, summary) = if trace_args { self.dev.args_alloc_readback(r.scan_summary_bytes()) } else { self.dev.args_alloc(r.scan_summary_bytes()) }?;
                let place = indexform::ScanPlace { src: address, guest: source.map_or(0, |p| p.range.base), summary, out: (buffer, offset), out_addr, records: scan_records };
                if r.is_record_scan() != scan_records.is_some() {
                    return Err(refusal::INDEX_REWRITE_SOURCE);
                }
                jobs.extend(indexform::scan_jobs(r, &place, false));
                second_phase = indexform::scan_jobs(r, &place, true);
            } else {
                jobs.extend(indexform::jobs(r, address, source.map_or(0, |p| p.range.base), (buffer, offset)));
            }
            rewritten = Some(BufRef { buffer, offset, len: r.ring_bytes() });
        }
        let mut guarded = None;
        if job_count != 0 {
            if jobs.len() != job_count {
                return Err(refusal::STORE_BINDINGS_DIFFER);
            }
            let runs = cx.io.arena.device_runs().ok_or(resolve::refusal::NO_RING)?;
            // A load of known data must be at a mapped, aligned address (its first chain is the data itself); the other jobs follow
            // chains the kernel checks on the device.
            for job in jobs.iter().filter(|j| j.kind == resolve::Kind::Load && matches!(&j.words[0], resolve::Src::Chain(c) if c.ops.is_empty())) {
                let base = job.first_addr();
                let (address, _) = resolve::find_run(&runs.runs, base, 4 * u64::from(job.out2)).ok_or(resolve::refusal::LOAD_ADDRESS_UNPROVEN)?;
                if base % 4 != 0 || address == 0 || address % 4 != 0 {
                    return Err(resolve::refusal::LOAD_ADDRESS_UNPROVEN);
                }
            }
            let uses = cx.unrun.records_uses();
            let picture_limit = if P::ENABLED && uses && jobs.iter().any(|job| job.kind == resolve::Kind::Image) {
                cx.io.rec.picture_resolve_jobs()
            } else {
                None
            };
            let stamp = resolve::Stamp { recording: cx.io.rec.recording(), start: epoch0, now: cx.io.rec.write_epoch() };
            // A dispatch cannot be recorded inside a rendering instance (Vulkan, vkCmdDispatch): if this resolve cannot join the
            // open batch (a key or layout changed while the draw was prepared, say) the instance pauses and goes on after it.
            // The guarded lookup path's conditions (`lookup_guard`, owner G488, units FW and FW2), decided here so a closed guard can take the
            // unguarded route below. A strict replay (no carry) refuses by the one name, as before. A call that carries (G487: a live call, a
            // `--run-all` replay) does not skip the draw for a condition that is only a limit of the guarded form: the same jobs go through the
            // unguarded resolve (`resolve_loads`, the route every replay lane already takes), which reads the descriptor words where the
            // GPU job left them in queue order, and the draw runs tainted `draw_lookup_unguarded:<condition>`. A draw is skipped only where
            // the resolve itself cannot be built (a device fact the resolve answers).
            let closed = if binding_jobs == 0 {
                None
            } else {
                lookup_guard::Inputs {
                    not_bindless: !program.bindless,
                    run_all: cx.unrun.run_all(),
                    tainted: lookup_guard::taint_closes_lookup(&cx.unrun),
                    jobs_mismatch: binding_jobs != stage_job_count || binding_jobs != jobs.len(),
                    tess,
                    mesh: mesh.is_some(),
                    geometry: program.geometry.is_some(),
                    two_faces: back.is_some(),
                    depth_target: tgt.depth.is_some(),
                    color_suppressed,
                    group_state: self.group.as_ref().is_none_or(|g| g.color_clears.iter().any(Option::is_some)
                        || g.replacement_slots != 0 || !g.feedback.is_empty() || !g.storage.is_empty()),
                    writes_memory: pair.vertex.writes_memory != Some(false)
                        || pair.pixel.as_ref().is_some_and(|stage| stage.writes_memory != Some(false)),
                    // Both are decided after the PRT plan, below. The plan cuts a draw into pieces or a scratch only for a depth plane, which
                    // `depth_target` closes already, so they are false here; the checks below stay as the guard's own safety net.
                    split_pieces: false,
                    track_writes: [Some(&pair.vertex), pair.pixel.as_ref()].into_iter().flatten().any(|stage| stage.unbounded_store.is_some()),
                }
                .first()
            };
            let route = lookup_guard::route(binding_jobs != 0, closed, cx.unrun.carry());
            let guard_jobs = if let lookup_guard::Route::Unguarded(index) = route {
                lookup_guard::note(index);
                cx.unrun.taint_note(&lookup_guard::unguarded_taint(index), 0, &[]);
                0
            } else {
                binding_jobs
            };
            let joins_resolver = guard_jobs == 0 && !(P::ENABLED && picture_limit.is_some())
                && second_phase.is_empty()
                && self.dev.resolve_joins(cb, stamp, jobs.len(), cx.ring, &runs, uses);
            if !joins_resolver && self.pause_group() {
                // This draw initially joined an open instance. Its attachments
                // now have a STORE to order before the resumed instance's LOAD.
                let group = self.group.as_ref().expect("a paused group");
                let mut attachments: Vec<_> = color_pass::attachment_uses(&group.colors, &group.targets).collect();
                color_pass::share(&mut attachments, &group.shared, group.looped_images());
                if !attachments.is_empty() {
                    cx.io.rec.image_uses(&attachments);
                    let current = cx.io.rec.cmd();
                    if let Some(why) = cx.io.rec.failed() {
                        return Err(why);
                    }
                    if current != cb || cx.io.rec.recording() != group.rec {
                        return Err(refusal::DRAW_BATCH_SPLIT);
                    }
                }
            }
            if guard_jobs != 0 {
                // A condition that holds here is a strict replay's (a carrying call took the unguarded route above): counted by its own name
                // (`lookup_guard`, owner G488), the refusal as it was.
                if let lookup_guard::Route::Refuse(index) = route {
                    lookup_guard::note(index);
                    return Err("draw_lookup_outputs_unproven");
                }
                let args = guarded_draw_args(issue, c.num_instances, first_instance_of(issue, pair), index_offset_of(c.regs))?;
                let resolver = cx.io.rec.write_claims()?.operation(*at, 0)?;
                let consumer = cx.io.rec.write_claims()?.operation(*at, 1)?;
                let inputs = jobs.iter().map(|job| resolve::pin_guard_source(cx, resolve::guard_source(job)?, resolver))
                    .collect::<Result<Vec<_>, _>>()?;
                let group = self.group.as_ref().expect("guarded draw has a prepared group");
                let tables = guarded_draw_tables(cx, group, consumer, &jobs)?;
                if cx.io.rec.recording() != consumer.recording {
                    return Err(refusal::DRAW_BATCH_SPLIT);
                }
                guarded = Some(self.dev.guard_draw_bindings(&mut cx.io, cb, resolver, consumer, args, &inputs, &jobs, &runs, cx.ring, &tables)?);
            } else if P::ENABLED && picture_limit.is_some() {
                let limit = picture_limit.expect("selected picture job budget");
                cx.images.note_prt_resolver_reads();
                let ring = cx.ring;
                resolve::record_picture_batches::<W>(cx.io.rec, limit, &jobs, epoch0, cx.images, |cb, chunk, stamp, picture_ring, mut evidence| {
                    if probe_resolver && let Some(visit) = &mut shadow {
                        return visit.scope.shader_probe.record_resolver(cb, *at, &mut resolver_launches, table_readback::Emitter::DrawResolver, |marker| {
                            if let Some(marker) = marker {
                                self.dev.resolve_table_probe(cb, chunk, stamp, at, ring, &runs, uses, Some(picture_ring), marker, evidence.take())
                            } else {
                                self.dev.resolve_picture_loads(cb, chunk, stamp, at, ring, &runs, picture_ring, evidence.take()).map(|recorded| (recorded, None))
                            }
                        }).map(|(recorded, _)| recorded);
                    }
                    self.dev.resolve_picture_loads(cb, chunk, stamp, at, ring, &runs, picture_ring, evidence)
                })?;
                cb = cx.io.rec.cmd();
                let recording = cx.io.rec.recording();
                self.check_recording(cb, recording);
                if let Some(group) = &mut self.group {
                    group.cb = cb;
                    group.rec = recording;
                }
            } else if probe_resolver && !joins_resolver && let Some(visit) = &mut shadow {
                visit.scope.shader_probe.record_resolver(cb, *at, &mut resolver_launches, table_readback::Emitter::DrawResolver, |marker| {
                    if let Some(marker) = marker {
                        self.dev.resolve_table_probe(cb, &jobs, stamp, at, cx.ring, &runs, uses, None, marker, None)
                    } else {
                        self.dev.resolve_loads(cb, &jobs, stamp, at, cx.ring, &runs, uses).map(|recorded| (recorded, None))
                    }
                })?;
            } else {
                self.dev.resolve_loads(cb, &jobs, stamp, at, cx.ring, &runs, uses)?;
            }
            if !second_phase.is_empty() {
                // The scanning form's second phase: a batch after the first phase's barrier, outside a rendering instance (the draw paused its group above:
                // `joins_resolver` is false for it).
                self.dev.resolve_second_phase(cb, &second_phase, stamp, at, cx.ring, &runs, uses)?;
            }
            if OBSERVE {
                evidence.as_deref_mut().expect("run-all evidence").evaluated("draw_recording:device_resolve_record");
            }
            cx.io.rec.read_unbounded();
            // The same source just entered the native resolver. Capture only
            // on its existing command buffer, outside dynamic rendering.
            if W::ENABLED && OBSERVE && let Some((base, count_base, job, sources)) = diagnostic_args
                && let Some(visit) = shadow.as_deref_mut()
            {
                if !self.group.as_ref().is_some_and(|group| group.rendering)
                    && let Some(writers) = cx.io.rec.writer_log()
                        .and_then(|log| log.read_view(cx.unrun.what_if_replay_book()))
                {
                    wifdraw::indirect::record(visit, cx.io.rec, job, sources, writers);
                } else {
                    wifdraw::indirect::unavailable(visit, count_base.unwrap_or(base));
                }
            }
            if uses {
                if W::ENABLED {
                    resolve::note_writer_prefix(cx, at, c.opcode, evidence.as_deref());
                }
                resolve::note_proofs::<OBSERVE>(cx, at, &jobs, evidence.as_deref());
            }
        }
        // A tessellation chunk: the hull pass and its barriers come first, outside a rendering instance (`tess_pre`); the chunk's draw is then recorded below as any
        // draw is, with its own bind, state, push block and patch draw. Two faces would run the hull passes twice: refused by name.
        if tess && (back.is_some() || !program.bindless) {
            return Err(if back.is_some() { tess::TWO_FACED } else { tess::NOT_BINDLESS });
        }
        // State, shaders, descriptors, the draw.
        // The pieces a partially resident depth plane's FAULT_BEHAVIOR cuts the draw into (covdbz4, `images/prtfault.rs`): the first piece is the draw
        // as it is recorded below, the others are issued after it with their own scissor and test state. A draw whose planes ask nothing of a missing
        // page (every draw of the saved frames: PARTIALLY_RESIDENT 0) is the one variant, unchanged.
        let FaultPlan { state, back, extra, fills, layers: fill_layers, acts, scratch } = self.prt_fault_variants(cx, regs, tgt, facts, pair, state, back)?;
        let split = back.is_some() || !extra.is_empty();
        if guarded.is_some() && (split || scratch.is_some() || !fills.is_empty()) {
            lookup_guard::note(lookup_guard::SPLIT_PIECES);
            return Err("draw_lookup_outputs_unproven");
        }
        if tess {
            if split || scratch.is_some() {
                return Err(tess::FAULT_RENDERING_UNSUPPORTED);
            }
            self.tess_pre(cb, at, cx.ring, program)?;
        }
        // The scratch round trip (covdbz6, covdbz7 R3, `draw/prtscratch.rs`): the draw is recorded into a scratch depth/stencil image that holds what the
        // missing pages read. Its copy in comes first, before any of the draw's own state or bindings are recorded: the copies can start a new recording (a
        // batch split), which the draw then follows as the picture batches do (`check_recording` drops the state held for the old one, so the draw's state is
        // set again in the new buffer). A pending clear of the real depth image (a group's first instance) is applied by an instance on the real image first.
        let mut scratch_run: Option<ScratchRun> = None;
        if let Some(plan) = scratch {
            if self.group.as_ref().is_some_and(|g| !g.rendering && g.depth_clear.is_some()) {
                let mut trace = color_pass::OpeningTrace::new(cx, self.group.as_ref(), pair, regs, issue, c.num_instances, sel);
                self.open_group::<OBSERVE>(cx, *at, area, color_cover::Overwrite::NONE, false, false, None,
                    evidence.as_deref_mut(), shadow.as_deref_mut(), trace.as_mut())?;
            }
            scratch_run = Some(self.scratch_begin(cx, plan)?);
            cb = cx.io.rec.cmd();
            let recording = cx.io.rec.recording();
            self.check_recording(cb, recording);
            if let Some(group) = &mut self.group {
                group.cb = cb;
                group.rec = recording;
            }
        }
        let color_outputs = color_outputs(&state, pair.mrt_mask(), locations.as_deref(), tgt.color_count());
        let old = self.last.as_ref().filter(|(lcb, _)| *lcb == cb).map(|(_, s)| s);
        let had_state = old.is_some();
        // All pieces use the same feedback state. When depth is redirected to scratch,
        // the source depth image remains a descriptor read, and only colour can feed back.
        let mut feedback = self.group.as_ref().map_or(vk::ImageAspectFlags::empty(), Group::feedback_aspects);
        if scratch_run.is_some() {
            feedback &= vk::ImageAspectFlags::COLOR;
        }
        // The draw's HTILE rate is the attachment's where the instance has one; where the build failed the draw shades at the HTILE rate 1x1.
        let mut state = state;
        state.feedback = feedback;
        state.fsr.htile = state.fsr.htile && self.group.as_ref().is_some_and(|g| g.vrs.is_some());
        self.dev.set_state(cb, old, &state);
        let tess_trace_state = (tess && self.overlay_trace.as_ref().is_some_and(|trace|
            self.group.as_ref().is_some_and(|g| trace.has_color(&g.colors))))
            .then(|| state.clone());
        self.last = Some((cb, state));
        if tess {
            // The patch list, the patch size and the domain origin: dynamic state the state cache does not hold, so the next draw emits its whole state.
            self.dev.tess_state(cb);
            self.last = None;
        }
        let draw_count = 1 + u32::from(back.is_some()) + extra.iter().map(|(_, b)| 1 + u32::from(b.is_some())).sum::<u32>();
        let pixel = pair.bound_pixel(program);

        let mut table_recording = if WHAT_IF && let (Some(probes), Some(visit)) = (table_probes, &mut shadow) {
            let mut first_launch = resolver_launches;
            let mut launches = Vec::new();
            let limit = indexed_batch_limit(&*self.dev, issue);
            let first = first_instance_of(issue, pair);
            // The ordered writer log at this draw's read position, held for the table's descriptor reads after the fence.
            let writers = cx.io.rec.writer_log().and_then(|log| log.read_view(cx.unrun.what_if_replay_book()));
            for _ in 0..draw_count {
                for_each_draw_call(issue, c.num_instances, first, index_offset_of(c.regs), indirect_at, limit, |call| {
                    let arguments = call.arguments();
                    let mut tickets = std::array::from_fn(|index| {
                        let Some(probe) = probes[index].as_ref().map_err(|&reason| reason)? else { return Ok(None) };
                        if index == 1 && rasterizer_discard {
                            return Err("table_probe_rasterizer_discard");
                        }
                        let mut ticket = visit.scope.shader_probe.begin_graphics(
                            *at, first_launch, cb, probe.stage, sgpr_addrs[index], cx.io.rec.write_epoch(),
                            &probe.lookups, arguments, &probe.shader.sites, probe.shader.seal,
                        )?;
                        if let Some(view) = &writers {
                            let stage = if index == 0 { Some(&pair.vertex) } else { pair.pixel.as_ref() };
                            ticket.hold_stage_reads(view.clone(), stage.map(|io| io.reads.clone()).unwrap_or_default());
                        }
                        Ok(Some(ticket))
                    });
                    if probes[1].as_ref().ok().and_then(Option::as_ref).is_some_and(|probe| probe.reads_draw_index)
                        && !matches!(tickets[0], Ok(Some(_))) && matches!(tickets[1], Ok(Some(_)))
                    {
                        tickets[1] = Err("table_probe_draw_index_vertex_block_unavailable");
                    }
                    launches.push((first_launch, tickets));
                    first_launch += u64::from(arguments.capacity().max(1));
                });
            }
            if launches.is_empty() {
                for (index, stage) in [tr::Stage::Vertex, tr::Stage::Fragment].into_iter().enumerate() {
                    if !matches!(probes[index], Ok(None)) {
                        visit.scope.shader_probe.no_work(*at, first_launch, stage, "instance_count");
                    }
                }
            }
            Some(GraphicsTableRecording {
                launches: launches.into_iter(),
                shaders: probes.map(|probe| probe.ok().flatten().map(|probe| probe.shader.shader)),
                addresses: sgpr_addrs,
                gate: 0,
                ring: cx.ring,
                layout: program.pipeline_layout,
                at: *at,
                bindless: program.bindless,
                canonical: (program.vertex, pixel),
                current: (program.vertex, pixel),
            })
        } else {
            None
        };
        if tess {
            let step = self.tess.step.as_ref().expect("the tessellation step");
            self.dev.bind_tess_shaders(cb, step.vs, pixel, step.tcs, program.vertex);
        } else if mesh.is_some() {
            // The stored shader object of a geometry program is its mesh form: bound as the mesh stage, the vertex and geometry stages empty.
            self.dev.bind_mesh_shaders(cb, program.vertex, pixel);
        } else {
            self.dev.bind_shaders(cb, program.vertex, pixel, program.geometry.unwrap_or_default());
        }
        if OBSERVE && let Some(visit) = &mut shadow {
            visit.scope.translation_draw.bound = true;
            allwhy::what_if::translation_seal::adopted_graphics(
                visit.scope, *at, cx.shaders, key, program, pixel,
                cx.unrun.tainted_now() || !self.stood.is_empty(),
            );
        }
        // The vertex input: the vertex stage's attribute loads (`vtxin`), set when it or its buffers differ from what the command
        // buffer holds (a command buffer's first draw has the empty input `set_state` gave it).
        {
            let input = vplan;
            let held = match (&self.vin, had_state) {
                (Some((c, v)), true) if *c == cb => v.clone(),
                _ => Default::default(),
            };
            if held != input {
                if !input.is_empty() || !held.is_empty() {
                    self.dev.set_vertex_input(cb, &input)?;
                }
                self.vin = Some((cb, input));
            }
        }
        if program.bindless {
            if self.bindless_in != Some(cb) {
                self.dev.bind_bindless_set(cb, program.pipeline_layout);
                self.bindless_in = Some(cb);
            }
            // The fixed layout has no set of the program's own (no push descriptor, no set to allocate): every stage reads its data
            // by the address in the push constants, so the draw makes no descriptor call. Each stage's data block starts at its
            // address: the dword offset the shader adds is 0.
            if !writes.is_empty() {
                return Err(refusal::BINDING_MISMATCH);
            }
            // The draw's gate blocks (`ring::Gates`): the vertex stage's, and the pixel stage's right after it.
            let gate = if cx.ring != 0 { cx.gates.take(2) } else { 0 };
            if WHAT_IF && let Some(recording) = &mut table_recording {
                recording.gate = gate;
            } else {
                // A tessellation chunk: the first stage of the draw is the engine's generated one, whose data is the chunk's block; the domain program's own data
                // is what the block names.
                let pushed = if tess { [self.tess_draw_block(sgpr_addrs[0])?, sgpr_addrs[1]] } else { sgpr_addrs };
                self.dev.push_bindless_constants(cb, program.pipeline_layout, [0, 0], at.seq as u32, at.queue, cx.ring, gate, pushed);
            }
        } else {
            // A plain program with more descriptors than a push set holds (an image table is no part of this form) has an
            // ordinary set layout: its set is allocated for the draw, written and bound.
            if program.push {
                self.dev.push_descriptors(cb, program.pipeline_layout, &writes);
            } else {
                self.dev.bind_set(cb, program.pipeline_layout, program.set_layout, 0, &writes)?;
            }
            if sgpr_pc_used {
                // Each stage's data block starts at its binding's offset: the dword offset the shader adds is 0.
                self.dev.push_sgpr_bases(cb, program.pipeline_layout, [0, 0]);
            }
        }
        // A copy form's plane set (covdbs4): set 1 of the form's extended layout, beside the program's own set 0 (the layouts are compatible for set 0 and the
        // push constants, so nothing bound above is disturbed).
        if let Some(copy) = &program.copy {
            let write = self.group.as_ref().and_then(dbcopy::plane_write).ok_or(refusal::BINDING_MISMATCH)?;
            self.dev.bind_set(cb, copy.layout, copy.set_layout, 1, &[write])?;
        }
        // The scratch is the group's depth attachment from here (nothing fallible is left before the instance begins).
        if let Some(run) = &scratch_run {
            self.scratch_attach(run);
        }
        // The attachment plan is applied after the fallible draw bindings.
        // G487: a live draw that ran tainted publishes its writes like a clean one (`publishes_tainted`); a `--run-all` replay's tainted draw
        // does not (its writes are booked as a skipped draw's, below). The other reasons for no tracking keep their answers, so
        // `draw_lookup_outputs_unproven` follows only them.
        let track_writes = self.publish_writes && (!cx.unrun.tainted_now() || cx.unrun.publishes_tainted()) && !tess
            && scratch_run.is_none()
            && [Some(&pair.vertex), pair.pixel.as_ref()].into_iter().flatten().all(|stage| stage.unbounded_store.is_none());
        if self.publish_writes && !cx.unrun.run_all() && (!cx.unrun.tainted_now() || cx.unrun.publishes_tainted()) {
            let group = self.group.as_ref().expect("a group is prepared");
            reads::pin_draw_images(cx, *at, group, pair, &v_items, &p_items, rasterizer_discard)?;
        }
        if let Some(guard) = &guarded {
            if !track_writes {
                lookup_guard::note(lookup_guard::TRACK_WRITES);
                return Err("draw_lookup_outputs_unproven");
            }
            self.draw_writes.set_bindings(guard.proof.clone());
        }
        let lookup = guarded.as_ref().map(|guard| guard.storage.clone());
        let write_inputs = track_writes.then_some(DrawWriteInputs { scissor, select: sel, facts, pair, rasterizer_discard, color_outputs });
        if self.group.as_ref().is_some_and(|g| !g.rendering) {
            let direct = guarded.is_none() && !split && !tess && mesh.is_none() && program.geometry.is_none()
                && locations.as_deref().is_none_or(|map| map.iter().copied().eq(0..tgt.color_count() as u32))
                && !rasterizer_discard;
            let mut trace = color_pass::OpeningTrace::new(cx, self.group.as_ref(), pair, regs, issue, c.num_instances, sel);
            let (overwrite, rgb, open_area) = if scratch_run.is_some() { (color_cover::Overwrite::NONE, false, area) } else {
                let ordinary = direct && !pair.copy && pixel.is_some_and(|p| p != vk::ShaderEXT::null())
                    && program.generated == super::issue::seam::Generated::No;
                self.color_overwrite(&*cx, at, pair, regs, issue, c.num_instances, tgt, sel, split, proved, area, ordinary, job_count == 0, trace.as_mut())
            };
            let publish_cover = direct && overwrite.slots != 0 && !cx.unrun.run_all() && cx.unrun.unknown() == 0
                && pair.vertex.writes_memory == Some(false) && pair.pixel.as_ref().is_some_and(|p| p.writes_memory == Some(false));
            // A newly resolved proof may remove a LOAD only when it can also be published.
            // In particular, keep the ordinary unknown-writer check above for a deferred pair.
            // The geometric reach still bounds which pixels may need a LOAD.
            let overwrite = if guarded.is_some() || !publish_cover && matches!(pair.vertex.cover, StageCover::Deferred) {
                color_cover::Overwrite::NONE
            } else { overwrite };
            if let Err(why) = self.open_group::<OBSERVE>(cx, *at, open_area, overwrite, rgb && direct, publish_cover, write_inputs,
                evidence.as_deref_mut(), shadow.as_deref_mut(), trace.as_mut())
            {
                self.draw_writes.cancel(cx.io.rec);
                return Err(why);
            }
        } else if let Some(inputs) = write_inputs {
            let group = self.group.as_ref().expect("a group is open");
            if let Err(why) = reserve_draw_writes(&mut self.draw_writes, cx, group, *at, group.area, group.color_end.as_deref(), inputs) {
                self.draw_writes.cancel(cx.io.rec);
                return Err(why);
            }
        }
        if let Some(run) = &scratch_run {
            self.scratch_fill(cb, run);
        }
        {
            let g = self.group.as_mut().expect("a group is open");
            if locations.as_deref() != g.locations.as_deref() {
                let map: Vec<u32> = locations.clone().unwrap_or_else(|| (0..tgt.color_count() as u32).collect());
                self.dev.set_attachment_locations(cb, &map);
                g.locations = locations;
            }
        }
        // The index buffer, bound again only when it changes inside the instance.
        let index = match (issue, rewritten) {
            // A rewritten (or generated) range is bound as the 32-bit indices the device made of it.
            (_, Some(buf)) => Some((buf, vk::IndexType::UINT32)),
            (Issue::Indexed { ty, index, .. }, None) => Some((index.buf, *ty)),
            (Issue::Indirect { index: Some((ty, p)), .. }, None) => Some((p.buf, *ty)),
            _ => None,
        };
        if let Some(bind) = index.filter(|_| !tess) {
            let g = self.group.as_mut().expect("a group is open");
            if g.index != Some(bind) {
                g.index = Some(bind);
                self.dev.bind_index(cb, bind.0, bind.1);
            }
        }
        let first = first_instance_of(issue, pair);
        // The fault window (covdbz5, `images/prtfault.rs`): pages that read one (FAULT_ONE where the compare is not constant) hold the value one for the
        // span of the instance, opened here by the first draw that asks and cleared back by the device before the instance ends; a draw that writes a
        // plane's pages without being cut closes that plane's part first. No fill per draw: the draws that read the one keep the compare and write nothing
        // there.
        if !extra.is_empty() {
            super::images::PRT_FAULT_EXTRA_DRAWS.fetch_add(extra.len() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        self.fault_window(cb, &fills, fill_layers, ds_touches(facts), acts);
        let launch = mesh.as_ref().map(|m| (m.groups, m.instances));
        if let Some(guard) = guarded {
            if let Err(why) = self.dev.draw_guarded(cb, guard) {
                self.draw_writes.cancel(cx.io.rec);
                return Err(why);
            }
        } else if let Some(step) = &self.tess.step {
            // One vertex per patch. The patch IDs carry the instances.
            self.dev.draw(cb, step.chunk.patches, 1);
            if let Some(state) = &tess_trace_state {
                let call = DrawCall::Direct { indexed: false, vertices: step.chunk.patches, instances: 1, first: 0, offset: 0 };
                overlay_trace::draw(self.group.as_ref(), Some(state), *at, cb, call);
            }
        } else {
            self.record_draw::<WHAT_IF>(cb, c, issue, first, launch, indirect_at, index,
                table_recording.as_mut(), shadow.as_deref_mut(), *at);
            // Once per emitted packet. Split faces and pieces share these records.
            if C::ENABLED && launch.is_none() && let Some(trace) = &mut self.indirect_trace
                && let (Issue::Indirect { indexed, args, count, count_word, .. }, Some((buffer, offset, _))) = (issue, indirect_at)
            {
                trace.note(*at, args.range.base, *indexed, *count, buffer, offset, count_word.is_some(), loop_closes(issue, c.regs));
            }
        }
        if OBSERVE {
            evidence.as_deref_mut().expect("run-all evidence").evaluated("draw_recording:state_and_descriptor_record");
        }
        // The other face of a draw whose faces have different state (`drawstate::faces_differ`): the same command again with
        // that face's state (the cull mode, and the bias or polygon mode that differ). WhatIf binds a separate marker
        // block for every emitted call. The ordinary resource bindings stay as they are.
        if let Some(back) = back {
            let (_, front) = self.last.take().expect("the front face's state was just set");
            let mut back = back;
            back.feedback = feedback;
            back.fsr.htile = back.fsr.htile && self.group.as_ref().is_some_and(|g| g.vrs.is_some());
            self.dev.set_state(cb, Some(&front), &back);
            self.last = Some((cb, back));
            self.record_draw::<WHAT_IF>(cb, c, issue, first, launch, indirect_at, index,
                table_recording.as_mut(), shadow.as_deref_mut(), *at);
        }
        // The other pieces of a draw cut by a plane's PRT fault behaviour: the same command again over each piece's pixels (and, where a plane's test is
        // forced to pass there, with that test passing and its writes off). The pieces are disjoint, so every fragment is shaded once.
        for (front, back) in extra {
            for mut next in std::iter::once(front).chain(back) {
                next.feedback = feedback;
                next.fsr.htile = next.fsr.htile && self.group.as_ref().is_some_and(|g| g.vrs.is_some());
                let (_, last) = self.last.take().expect("the last piece's state was just set");
                self.dev.set_state(cb, Some(&last), &next);
                self.last = Some((cb, next));
                self.record_draw::<WHAT_IF>(cb, c, issue, first, launch, indirect_at, index,
                    table_recording.as_mut(), shadow.as_deref_mut(), *at);
            }
        }
        if let Some(why) = cx.io.rec.failed() {
            self.draw_writes.cancel(cx.io.rec);
            return Err(why);
        }
        let group = self.group.as_mut().expect("a group is open");
        if let (Some(draw), Some(surface)) = (group.depth_draw, group.depth) {
            let mut written = vk::ImageAspectFlags::empty();
            if facts.z_write {
                written |= vk::ImageAspectFlags::DEPTH;
            }
            if facts.s_write {
                written |= vk::ImageAspectFlags::STENCIL;
            }
            if let Some(run) = &scratch_run {
                // A draw into the scratch renders the scratch image, with the sample locations of the draw (covdbz7 R4; the real image takes them back by the
                // copy back).
                cx.io.rec.depth_image_rendered(run.scratch_image(), draw.range, draw.pattern, written);
            } else if group.depth_written.is_none_or(|seen| !seen.contains(written)) {
                cx.io.rec.depth_image_rendered(surface.image, draw.range, draw.pattern, written);
                group.depth_written = Some(group.depth_written.unwrap_or_default() | written);
            }
        }
        // A store through a descriptor the device decoded: the draw may have written any byte of the arena. The next use of anything
        // waits for it (one global barrier, `Recorder::write_unbounded`), so the instance ends here; the CPU view of the arena is
        // stale everywhere (`--run-all`: an unknown writer, as before).
        let ranged = [Some(&pair.vertex), pair.pixel.as_ref()].into_iter().flatten().any(|io| io.gpu_res.iter().any(|g| g.written && !g.table));
        #[cfg(test)]
        {
            use super::resource::fixtures::joined::proof::{Event, observe};
            observe(|| Event::Issued { at: *at, program: pair.pixel.as_ref().unwrap_or(&pair.vertex).code_hash });
        }
        // The draw is recorded: only now do its targets count as written (a draw refused above wrote nothing).
        let group = self.group.as_ref().expect("a group is open");
        if W::ENABLED && writer_spans::possible_work(issue, c.num_instances)
            && let Some(mut log) = cx.io.rec.writer_log().and_then(|w| w.recorded(Some(cx.unrun.what_if_replay_book())))
        {
            let pixel = pair.pixel.as_ref().filter(|_| !rasterizer_discard);
            writer_spans::shader(&mut log, &*cx.images, group, [(Some(&pair.vertex), &v_items), (pixel, &p_items)]);
            if !rasterizer_discard {
                writer_spans::attachments(&mut log, &*cx.images, group, regs, tgt, sel, facts,
                    rect_to_taint(scissor), overwrites.as_ref(), proved, cx.unrun.tainted_now());
            }
        }
        let mut recorded_colors = color_pass::RecordedColors::default();
        // (G487: a live draw that ran tainted records its colour stores like a clean one, so the image store knows it wrote its targets.)
        if let Some(end) = group.color_end.as_ref().filter(|_| !rasterizer_discard && (!cx.unrun.tainted_now() || cx.unrun.publishes_tainted())) {
            let writes: [Option<color_pass::Read>; 8] = std::array::from_fn(|i| {
                if color_outputs & (1 << i) == 0 {
                    return None;
                }
                let surface = group.colors.get(i).copied().flatten().filter(|s| color_enabled(sel.mask(i), tgt.colors[i].map_or(0, |t| t.swz), s))?;
                let target = tgt.colors[i]?;
                Some(color_pass::Read { surface, level: target.mip, layers: (target.first_layer(), target.layers_of(tgt.layered.unwrap_or(1))), samples: tgt.raster.samples })
            });
            // ALIAS-07c: a pixel program that exports a proven constant to a slot whose target has an HTILE partner: the one word every dword of
            // the target's bytes then holds is armed for the writes reported next (`images/alias/psword.rs`). The target's cover is proved by the
            // draw's own geometry (`color_cover`, live and strict replay); no depth or stencil target may drop a pixel.
            if lookup.is_none() && end.rgb_image.is_none() && let Some(exports) = pair.pixel.as_ref().and_then(|io| io.ps_exports.as_deref()) {
                for (i, w) in writes[..group.colors.len()].iter().enumerate() {
                    let (Some(_), Some((compr, en, words))) = (w, exports.words(i, super::stagedecode::pixel_user(regs))) else { continue };
                    cx.images.arm_color_word(regs, i as u32, (compr, en, words), color_cover);
                }
            }
            // A guarded draw writes pixels only where its guard passes, and completion publishes the checked stores. Its opening
            // overwrite is NONE, so its store marks claim no cover: they only note that the target was stored to, which is
            // conservative if the guard skips the draw. The ordinary stamps of the matched cells stay with the unguarded draw.
            if lookup.is_none() {
                if track_writes {
                    recorded_colors.record(cx, cb, &writes[..group.colors.len()], end, *at);
                } else {
                    cx.images.record_draw_stores(cx.io.rec, cb, &writes[..group.colors.len()], end, *at);
                }
            } else { cx.images.record_color_stores(&writes[..group.colors.len()], end, *at); }
            cx.images.disarm_color_words();
            // ALIAS-08: a recorded draw with DCC on writes its compression words over its DCC range. A guarded draw marks them too: if
            // the guard skips it the words stay marked as possibly rewritten, never as proved. Its store marks above claim no cover
            // either (its opening overwrite is NONE), so the same two marks follow every recorded colour draw, guarded or not.
            // The marks are conservative only; no pixel is proved by them.
            color_pass::target_metas(cx.images, regs, &writes[..group.colors.len()]);
        }
        if track_writes {
            if let Err(why) = self.draw_writes.stamp_colors(cx.io.rec, &recorded_colors) {
                self.draw_writes.cancel(cx.io.rec);
                return Err(why);
            }
            self.draw_writes.finish_checked(cx, cb, lookup.clone())?;
            if lookup.is_none() {
                recorded_colors.publish(cx.io.rec, cb);
            }
        }
        if let Some(d) = group.depth.filter(|_| facts.z_write || facts.s_write || facts.clear_z || facts.clear_s) {
            let (level, layers) = super::images::depth_target_spec(regs).map_or((0, (0, 1)), |t| (t.mip, (t.slice, t.slice_count)));
            // The ledger's cover is per image, not per plane: every plane the image holds must be overwritten. A depth clear draw
            // (`cover_depth_clear`) proves nothing.
            let cover = proved.filter(|_| {
                if cx.unrun.tainted_now() {
                    return false;
                }
                if facts.clear_z || facts.clear_s {
                    if C::ENABLED {
                        C::record(&self.census, |out| *out.cover.entry(coverproof::name::DEPTH_CLEAR).or_default() += 1);
                    }
                    return false;
                }
                let (has_depth, has_stencil) = tgt.depth.map_or((false, false), |d| (d.has_depth, d.has_stencil));
                overwrites.as_ref().is_some_and(|over| {
                    (has_depth || has_stencil) && (!has_depth || over.depth) && (!has_stencil || over.stencil)
                })
            });
            let mut aspects = vk::ImageAspectFlags::empty();
            if facts.z_write || facts.clear_z {
                aspects |= vk::ImageAspectFlags::DEPTH;
            }
            if facts.s_write || facts.clear_s {
                aspects |= vk::ImageAspectFlags::STENCIL;
            }
            if aspects.contains(vk::ImageAspectFlags::STENCIL) {
                // ALIAS-09-tiled: a stencil write the DB makes with DB_RENDER_CONTROL.STENCIL_COMPRESS_DISABLE (bit 5) keeps a stencil plane's tiles
                // uncompressed; a clear (`facts.clear_s`) or any other write leaves the layers unknown. Cost: one map lookup while a layer is tracked.
                cx.images.stencil_db_write(d.base, layers, targets::ctx(regs, 0x28000) & 0x20 != 0 && !facts.clear_s);
            }
            mark_cover(&mut *cx.images, d.base, level, layers, cover, Some(aspects));
        }
        // The compatibility ledger uses the same destinations as the
        // receipt path. Update it after recording, for either stage.
        if track_writes {
            shader_stores(group, pair, rasterizer_discard, |_, destination, _| {
                match destination {
                    ShaderStoreWrite::Image(read) => cx.images.mark_written_cover(read.surface.base, read.level, read.level, read.layers, super::images::Must::Nothing),
                    ShaderStoreWrite::Buffer(bytes, _) => cx.images.memory_written(bytes),
                }
                Ok(())
            })?;
        } else {
            for item in &p_items {
                if let Item::StorageImage { res, .. } = *item
                    && let Some(io) = pair.pixel.as_ref().filter(|_| !rasterizer_discard)
                {
                    let t = io.storage_texture(res)?;
                    if let Some((_, s)) = group.storage.iter().find(|(k, _)| *k == (t, io.image_uses_of(res).key_form())).filter(|(_, s)| !s.is_null()) {
                        let level = reads::image_levels(&Tsharp::decode(&t), None).0;
                        cx.images.mark_written_cover(s.base, level, level, super::images::texture_layers(&t), super::images::Must::Nothing);
                    }
                }
            }
        }
        let diagnostic_area = group.color_diagnostic.then_some(group.area);
        if color_suppressed {
            for (slot, target) in tgt.colors.iter().enumerate() {
                let Some(target) = target.filter(|_| original_color.mask(slot) != 0) else { continue };
                let layers = (target.first_layer(), target.layers_of(tgt.layered.unwrap_or(1)));
                cx.images.unrun_target_write(regs, Some(slot as u32));
                cx.images.refuse_color_area(target.base, target.mip, layers, rect_to_taint(scissor));
            }
        }
        // No second draw can blend against, or otherwise observe, the
        // discarded lane. The next rendering instance must prove its LOAD.
        if lookup.is_some() || color_suppressed || group.color_end.as_ref().is_some_and(|end| end.rgb_image.is_some()) {
            self.end_group();
        }
        if ranged {
            cx.io.rec.write_unbounded(!cx.unrun.run_all());
            cx.unrun.device_ranged(super::compute::refusal::DESC_GPU_WRITTEN_STORE);
            self.end_group();
        } else if discard_empty && let Some(why) = pair.vertex.unbounded_store {
            // The vertex stage of this discard draw stores where no descriptor bounds it (a flat, scratch or global store by VGPR): the draw may
            // have written any byte of the arena, as the skipped draw it replaces was booked (`note_stage_writes`). Counted by the stage's cause.
            cx.io.rec.write_unbounded(!cx.unrun.run_all());
            let mut unknown = super::issue::seam::Unknowns::default();
            unknown.get_or_insert(why);
            unknown.raise_on(&mut cx.unrun);
            self.end_group();
        }
        if lookup.is_none() && let (Some(over), Some(rect)) = (overwrites.as_ref(), rect) {
            self.note_overwrites(regs, over, rect);
        }
        if let Some(rect) = rect {
            // `--run-all`: a draw that ran on data nothing proved. What it wrote is tainted for every later reader, as the
            // book keeps what a skipped draw would have written (the same ranges and surfaces, from the same registers).
            // G487: only a replay does this. A live draw that ran tainted published its writes above, so its readers find a version and
            // carry on; booking it as a skipped writer would be the cascade again.
            if cx.unrun.tainted_now() && cx.unrun.run_all() {
                let mut unknown = super::issue::seam::Unknowns::default();
                note_stage_writes(&pair.vertex, DrawStorage::Direct, cx, &mut unknown);
                if let Some(px) = &pair.pixel {
                    note_stage_writes(px, DrawStorage::Direct, cx, &mut unknown);
                }
                let rect = rect_to_taint(rect);
                note_target_writes(regs, cx, &mut unknown, rect, Some(diagnostic_area.unwrap_or(rect)));
                unknown.raise_on(&mut cx.unrun);
                // A later draw must establish its own LOAD after a diagnostic or tainted write.
                self.end_group();
            }
        }
        if let Some(run) = scratch_run {
            self.scratch_end(cx, run)?;
        }
        Ok(Recorded::Drawn { split, color_suppressed })
    }

    /// The geometry set's launch (`rdna::translate::meshgs`): the group size P from the draw's subgroup registers (`vgt_gs::prims_per_group`), the
    /// device's own limits (`MeshOffer::stop`, `fits`), the input primitives of the draw and the words the shader reads (`vgt_gs::draw_words`, written after the
    /// stage's user words in its SGPR data). Each stop is a named refusal; nothing is dropped. Cost: about 10 bit operations and 6 min or divisions, one
    /// device address for an indexed draw, no allocation; a draw with no geometry stage never gets here.
    #[allow(clippy::too_many_arguments)]
    fn mesh_launch(&mut self, regs: &Regs, c: &CommandCtx<'_>, pair: &StagePair, issue: &Issue, state: &EmitState, back: Option<&EmitState>,
        tgt: &Targets, m: MeshStage, caps: Capabilities,
    ) -> Result<MeshLaunch, &'static str> {
        use super::draw::vgt_gs::{self as gs};
        let lanes = if pair.vertex.wave64 { 64 } else { 32 };
        // The forms the mesh route has no draw for.
        if state.polygon_mode != vk::PolygonMode::FILL || back.is_some_and(|b| b.polygon_mode != vk::PolygonMode::FILL) {
            return Err(gs::POLYGON_MODE);
        }
        let restart = super::drawstate::restart(targets::ctx(regs, 0x28A94), issue.indexed());
        let input = gs::input(regs.get(Space::Uc, 0x242) & 0x3F, restart)?;
        // GE_INDX_OFFSET is added to every vertex index (`index_offset_of`): the base vertex of an indexed draw, the first vertex of one with no index buffer.
        let offset = index_offset_of(regs) as u32;
        let (vertices, index) = match issue {
            Issue::Auto(v) => (*v, None),
            // The primitive types that need a rewritten index range (restart, line loop) are refused by `gs::input` above; a rewrite that reaches here is named.
            Issue::Generated { .. } | Issue::Indexed { rewrite: Some(_), .. } => return Err(gs::INDEX_REWRITE),
            Issue::Indexed { ids: Some(_), .. } => return Err(gs::INSTANCE_IDS),
            Issue::Indexed { ty, index, count, .. } => {
                use rdna::translate::meshgs::word::{KIND_U16, KIND_U32, KIND_U8};
                let kind = match *ty {
                    vk::IndexType::UINT16 => KIND_U16,
                    vk::IndexType::UINT32 => KIND_U32,
                    vk::IndexType::UINT8_EXT => KIND_U8,
                    _ => return Err(gs::INDEX_ADDRESS),
                };
                let address = self.dev.address_of(index.buf.buffer)?.checked_add(index.buf.offset).ok_or(gs::INDEX_ADDRESS)?;
                (*count, Some(gs::IndexSource { address, kind, first: 0, base_vertex: offset, count: *count }))
            }
            Issue::Indirect { .. } => return Err(gs::INDIRECT_DRAW),
        };
        let per_group = gs::prims_per_group(lanes, input.corners, gs::Sizing::of(regs))?;
        let (groups, instances) = gs::launch(input, per_group, vertices, c.num_instances)?;
        // The device's mesh limits against what the program declares: every stop names the fact the device lacks (`offer_mesh`). The component counts
        // are an upper bound (4 position, 1 point size, 8 clip and cull, 4 per parameter).
        let need = crate::gpu::offer_mesh::MeshNeed {
            lanes,
            shared_bytes: m.lds_dwords * 4,
            out_vertices: lanes,
            out_primitives: lanes,
            components_per_vertex: 13 + 4 * m.params,
            components_per_primitive: 4,
            layers: tgt.layered.unwrap_or(1),
        };
        if let Some(name) = caps.mesh.stop(&need) {
            return Err(name);
        }
        if !caps.mesh.fits(groups, instances) {
            return Err(crate::gpu::offer_mesh::GROUP_COUNT);
        }
        let words = gs::draw_words(input, per_group, state.provoking_last, vertices, offset, index, first_instance_of(issue, pair));
        Ok(MeshLaunch { words, groups, instances })
    }

    fn record_draw<const WHAT_IF: bool>(&mut self, cb: vk::CommandBuffer, c: &CommandCtx<'_>, issue: &Issue,
        first: u32, mesh: Option<(u32, u32)>, indirect_at: Option<(vk::Buffer, u64, u64)>,
        index: Option<(BufRef, vk::IndexType)>, mut table: Option<&mut GraphicsTableRecording>,
        mut visit: Option<&mut DrawVisit<'_>>, packet: At,
    ) {
        let state = self.last.as_ref().map(|(_, state)| state);
        // The geometry set's mesh form: one launch of the draw's groups and instances (`mesh_launch`), no draw call of the issue's own.
        if let Some((groups, instances)) = mesh {
            let call = DrawCall::Mesh { groups, instances };
            call.record(&mut *self.dev, cb);
            if self.overlay_trace.is_some() {
                overlay_trace::draw(self.group.as_ref(), state, packet, cb, call);
            }
            return;
        }
        let limit = indexed_batch_limit(&*self.dev, issue);
        let closes = !WHAT_IF && loop_closes(issue, c.regs);
        if closes && let Some(bind) = index {
            // A closing draw binds its own pairs. Restore the main draw's
            // actual binding on the next piece, including a widened stream.
            let g = self.group.as_mut().expect("a group is open");
            if g.index != Some(bind) {
                g.index = Some(bind);
                self.dev.bind_index(cb, bind.0, bind.1);
            }
        }
        for_each_draw_call(issue, c.num_instances, first, index_offset_of(c.regs), indirect_at, limit, |call| {
            if WHAT_IF && let Some(table) = &mut table {
                let probe = &mut visit.as_mut().expect("WhatIf draw visit").scope.shader_probe;
                table.record(&mut *self.dev, cb, call, probe);
            } else {
                call.record(&mut *self.dev, cb);
                if self.overlay_trace.is_some() {
                    overlay_trace::draw(self.group.as_ref(), state, packet, cb, call);
                }
            }
        });
        if closes && let Issue::Indirect { indexed, count, count_word, .. } = issue {
            // The closing line of every record: a strip of its last and first index, from the pairs the closing job made.
            let (buffer, offset, _) = indirect_at.expect("the draw arguments were resolved");
            let at = offset + loop_close_start(*count, record_bytes(*indexed));
            let pairs = BufRef { buffer, offset: at + 16 + u64::from(*count) * record_bytes(true), len: u64::from(*count) * 8 };
            let g = self.group.as_mut().expect("a group is open");
            if g.index != Some((pairs, vk::IndexType::UINT32)) {
                g.index = Some((pairs, vk::IndexType::UINT32));
                self.dev.bind_index(cb, pairs, vk::IndexType::UINT32);
            }
            let call = DrawCall::Indirect { indexed: true, buffer, offset: at + 16, count: *count, stride: record_bytes(true) as u32, count_offset: count_word.as_ref().map(|_| at) };
            call.record(&mut *self.dev, cb);
            if self.overlay_trace.is_some() {
                overlay_trace::draw(self.group.as_ref(), state, packet, cb, call);
            }
        }
    }

    /// A draw that reads the old contents of a depth or stencil plane names holes once per frame.
    fn check_depth_reads<const OBSERVE: bool>(&mut self, cx: &mut Ctx<'_>, regs: &Regs, reads: &reads::Reads, rect: Option<reads::Rect>) -> Result<(), &'static str> {
        if !cx.unrun.is_replay() || (reads.depth.is_none() && reads.stencil.is_none()) {
            return Ok(());
        }
        let group = self.group.as_ref().expect("a group is open");
        // G487: a live call that carries runs the draw on these old contents, so it names no hole (a booked hole makes the command a refusal);
        // the reason is noted below, as taint, for the census.
        let live_carry = cx.unrun.carry() && !cx.unrun.run_all();
        let mut refused = false;
        let mut refused_bases: Vec<u64> = Vec::new();
        let name = |named: &mut BTreeSet<(u64, String)>, cx: &mut Ctx<'_>, base: u64, names: &[String]| {
            for n in names {
                if named.insert((base, n.clone())) {
                    let area = cx.images.start_holes(base).into_iter().find(|h| &h.name == n).and_then(|h| h.area);
                    cx.io.holes.hole(Hole { name: n.clone(), addr: base, at: None, area, detail: None, span: None });
                }
            }
        };
        let depth_clear = group.depth_clear.as_ref().map(|clear| clear.load());
        if let Some(d) = &group.depth {
            let layers = group.targets.depth.map_or((0, 1), |t| (t.slices.0, t.slices.1 - t.slices.0 + 1));
            let map_order_unproven = OBSERVE && cx.unrun.run_all() && cx.images.replay_map_order_unproven(d.base, Some(d.image));
            for (why, plane) in [(reads.depth, reads::Plane::Depth), (reads.stencil, reads::Plane::Stencil)] {
                let stencil = plane == reads::Plane::Stencil;
                if why.is_none() || depth_clear.is_some_and(|load| if stencil { load.stencil.is_some() } else { load.depth.is_some() }) {
                    continue;
                }
                if map_order_unproven {
                    cx.unrun.taint_note(super::images::name::PRT_REPLAY_MAP_ORDER_UNPROVEN, d.base, &[]);
                }
                let all = cx.images.depth_start_holes(d.base, layers, stencil).into_iter().map(|h| h.name);
                let names = reads::plane_names(all, stencil);
                if depth_plane_load_proved(names.is_empty(), || rect.is_some_and(|r| self.wrote.covers(d.base, plane, reads::view_word(regs, plane, 0), r))) {
                    continue;
                }
                refused = true;
                refused_bases.push(d.base);
                if !live_carry {
                    name(&mut self.named, cx, d.base, &names);
                }
            }
        }
        if !refused {
            return Ok(());
        }
        // G487 carry (a live call, or `--run-all`): the draw runs on the old contents the image store holds (a replay: the surface's
        // hole pattern) and is tainted. The holes are named all the same.
        if cx.unrun.carry() {
            for base in refused_bases {
                cx.unrun.taint_note(refusal::TARGET_READ, base, &[]);
            }
            return Ok(());
        }
        Err(refusal::TARGET_READ)
    }

    /// The scissor ledger for depth and stencil.
    fn note_overwrites(&mut self, regs: &Regs, over: &reads::Overwrites, rect: reads::Rect) {
        let Some(group) = self.group.as_ref() else { return };
        if let Some(d) = &group.depth {
            for (on, plane) in [(over.depth, reads::Plane::Depth), (over.stencil, reads::Plane::Stencil)] {
                if on {
                    self.wrote.add(d.base, plane, reads::view_word(regs, plane, 0), rect);
                }
            }
        }
    }

    /// Resolves the targets and every resource the draw needs, then declares their uses to the recorder.
    #[allow(clippy::too_many_arguments)]
    fn prepare_group<const OBSERVE: bool>(
        &mut self, cx: &mut Ctx<'_>, regs: &Regs, tgt: &Targets, facts: &DsFacts, needs: &[UseKey], uses: &[(UseKey, BufRef, Use)], seen: (vk::CommandBuffer, u64),
        pair: &StagePair, v_items: &[Item], p_items: &[Item], no_jobs: bool, bindless: bool, depth_draw: Option<DepthDraw>, area: super::images::CoverRect,
        replacements: (At, u8), evidence: Option<&mut allwhy::Evidence>, mut shadow: Option<&mut DrawVisit<'_>>, watch: impl RangeWatch,
    ) -> Result<vk::CommandBuffer, &'static str> {
        let (cb, rec0) = seen;
        // Whether the device offers the attachment feedback loop (`Capabilities::attachment_feedback_loop`).
        let loop_on = self.dev.caps().attachment_feedback_loop;
        // The image uses this resolve asks for are kept with the group (`Group::refill`).
        cx.images.refill_watch_begin();
        let mut colors = Vec::with_capacity(tgt.color_count());
        let mut color_clears = [None; 8];
        let mut replacement_slots = 0;
        // A clear needed by a descriptor or alias read has to be recorded before that use.
        let defer_color = no_jobs && !bindless && !needs.iter().any(|n| matches!(n, UseKey::Texture(_) | UseKey::StorageTexture(_)));
        let begin = defer_color.then_some((area, tgt.layered.unwrap_or(1)));
        for (slot, decoded) in tgt.colors[..tgt.color_count()].iter().enumerate() {
            if let Some(target) = decoded {
                let mut bind = || bind_draw_color::<OBSERVE>(cx, regs, slot as u32, begin, shadow.as_deref_mut());
                let bound = if replacements.1 & (1 << slot) != 0 {
                    let (bound, used) = color_pass::bind_replacement(regs, replacements.0, *target, bind);
                    if used { replacement_slots |= 1 << slot; }
                    bound
                } else {
                    bind()
                };
                if let (Err(why), Some(d)) = (&bound, decoded) {
                    alias_draw::failed(&cx.unrun, why, "color_bind", d.base, None, None);
                    super::live::trace_attachment(why, "color_bind", d.base, d.mip, (d.first_layer(), d.layers_of(tgt.layered.unwrap_or(1))));
                }
                if OBSERVE && let Some(visit) = &mut shadow {
                    use allwhy::what_if::Outcome;
                    if bound.is_err() {
                        for later in tgt.colors[slot + 1..].iter().flatten() {
                            visit.check(survey::TARGET_NATIVE_BIND, later.slot, Outcome::Unresolved("earlier_color_bind_refused"), Some(later.base));
                        }
                        if let Some(depth) = tgt.depth {
                            visit.check(survey::TARGET_NATIVE_BIND, 8, Outcome::Unresolved("earlier_color_bind_refused"), Some(depth.base));
                        }
                    }
                }
                admit_color_attachment::<OBSERVE>(bound, slot as u8, decoded.map(|d| d.base),
                    &mut colors, &mut color_clears[slot], shadow.as_deref_mut())?;
            } else {
                colors.push(None);
            }
        }
        let (depth, depth_clear) = if let Some(d) = tgt.depth {
            // Shader/resolve reads must see a preceding transfer clear. With no such reads and
            // a full render area a load clear can perform the same operation as the group opens.
            // The deferred HTILE load clear proves exactly one slice. A layered pass uses the transfer clear.
            let defer = depth_draw.is_some_and(|draw| draw.range.layers == 1) && no_jobs && area == (0, 0, d.width, d.height)
                && !needs.iter().any(|n| matches!(n, UseKey::Texture(_) | UseKey::StorageTexture(_)))
                // A copy draw reads the plane: the transfer clear must have happened (covdbs4).
                && !pair.copy;
            let pattern = depth_draw.map(|d| (d.pattern, d.custom));
            let bound = bind_draw_depth::<OBSERVE>(cx, regs, pattern, defer, shadow.as_deref_mut());
            if let Err(why) = &bound { alias_draw::failed(&cx.unrun, why, "depth_bind", d.base, None, None); }
            admit_depth_attachment::<OBSERVE>(bound, d.base, shadow.as_deref_mut())?
        } else {
            (None, None)
        };
        let mut grown = cx.images.grown();
        let mut g = Group { vrs: None, vrs_tried: false, cb, rec: rec0, rendering: false, overlay_pass: None, area, targets: *tgt, colors, color_clears, replacement_slots, color_end: None, color_diagnostic: false, depth, depth_draw, depth_written: None, depth_clear, textures: Vec::new(), compare_copies: Vec::new(), shared: Vec::new(), feedback: Vec::new(), loop_optimal: loop_on && self.dev.caps().feedback_loop_optimal, depth_loop: vk::ImageAspectFlags::empty(), feedback_t: Vec::new(), depth_general: false, depth_read: Vec::new(), depth_sampled: vk::ImageAspectFlags::empty(), copied: Vec::new(), form: DepthForm::Attachment, copy: None, storage: Vec::new(), samplers: Vec::new(), buffers: Vec::new(), declared: Vec::new(), table_failed: Vec::new(), index: None, locations: None, refill: Vec::new(), depth_scratch: None, window: Vec::new() };
        // A depth or stencil copy reads a plane of the draw's own depth attachment: its sampled view, and the plane marked sampled so the group holds it read-only.
        if pair.copy {
            dbcopy::bind_view(&mut *cx.images, regs, tgt, &mut g)?;
        }
        // The images a stage stores to first: they are made for writing, and may be no target and no sampled texture.
        for (stage, io, items) in [("vertex", Some(&pair.vertex), v_items), ("pixel", pair.pixel.as_ref(), p_items)] {
            let Some(io) = io else { continue };
            watch.stage(stage);
            for item in items {
                if let Item::StorageImage { res, .. } = *item {
                    watch.resource(res);
                    let t = io.storage_texture(res)?;
                    // The form the binding reads the T# in (`ImageUses::key_form`, `array_form`, `plain_form`): a written 2D T# its stage reads as a
                    // 2D array is the one-layer 2D-array storage view, as a sampled one is. A T# two bindings read in both forms has a
                    // view of each (`Group::storage`).
                    let u = io.image_uses_of(res);
                    if g.storage.iter().any(|(k, _)| *k == (t, u.key_form())) {
                        continue;
                    }
                    // Three forms of one T# in one draw: the third has a purpose of its own (`bind_texture`); a form past the device's table is refused.
                    if forms_refused(super::issue::seam::forms_of(g.storage.iter().map(|(k, _)| k), t, u.key_form()), super::bindless::layout_form_purposes) {
                        return Err(super::images::name::IMAGE_VIEW_FORMS_DIFFER);
                    }
                    let forms = ImageUses { array_form: u.array_form, plain_form: u.plain_form, form: u.form, ..ImageUses::default() };
                    let s = super::images::texture_used_watched(&mut *cx.images, &mut cx.io, &t, true, forms, watch).inspect_err(|&why| {
                        alias_draw::failed(&cx.unrun, why, "storage_bind", 0, Some(t), Some(u));
                        super::live::trace_texture(why, "storage_bind", &t, None, None)
                    })?;
                    // A depth attachment has no storage usage (`createinfo::usage_by_features`: a depth format is made with DEPTH_STENCIL_ATTACHMENT
                    // only), so no PC way holds one image as both: the named refusal stays. A colour attachment of the same image: another level or
                    // layer is held in GENERAL beside the store (`Group::shared`); the same cell is the feedback loop where the device offers it.
                    if !s.is_null() && g.depth.iter().any(|a| a.image == s.image) {
                        return Err(refusal::STORAGE_IMAGE_ALIASED);
                    }
                    let (mut meets, mut beside) = (false, false);
                    for a in g.colors.iter().flatten().filter(|a| a.image == s.image) {
                        if storage_meets_attachment(&s, a) { meets = true } else { beside = true }
                    }
                    if meets {
                        // The layout route holds the image in ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT, which no storage view names (`feedback_route`).
                        if !loop_on || g.loop_optimal {
                            return Err(refusal::STORAGE_IMAGE_ALIASED);
                        }
                        if !feedback_route(cx, &mut g, &s, t)? {
                            return Err(refusal::STORAGE_IMAGE_ALIASED);
                        }
                    }
                    if (meets || beside) && !g.shared.contains(&s.image) {
                        g.shared.push(s.image);
                    }
                    g.storage.push(((t, u.key_form()), s));
                }
            }
        }
        for (stage, io, items) in [("vertex", Some(&pair.vertex), v_items), ("pixel", pair.pixel.as_ref(), p_items)] {
            let Some(io) = io else { continue };
            watch.stage(stage);
            for item in items {
                match *item {
                    Item::Buffer { res, .. } | Item::Address { res } | Item::Formatted { res } => {
                        watch.resource(res);
                        let (r, ..) = io.buffer(res)?;
                        if g.buffers.iter().any(|(k, _)| *k == (r.base, r.len)) {
                            continue;
                        }
                        // A range with no byte in it (a V# of no records, a V# or a pointer with no memory behind it): every lane is out of range,
                        // reads 0 and drops its write (RDNA2 ISA 8.1, Table 35, notes 1 and 2). Read by address its entry is the zero page's and
                        // there is nothing to place; any other form binds the null descriptor (`null_buffer`) where the device has one.
                        let placed = if r.len == 0 {
                            let address = matches!(*item, Item::Address { .. });
                            let null = self.dev.null_descriptors();
                            let empty = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut().and_then(|visit| {
                                visit.exact_guard_evaluation("draw.stage.empty_buffer", u64::from(null), Some(
                                    if address { "address_item" } else if null { "descriptor_null_offered" } else { "descriptor_null_unoffered" }))
                            }) {
                                admit_empty_buffer(&mut evaluation, address, null)
                            } else {
                                self.empty_buffer::<false>(*item).result
                            };
                            // The descriptor words this stage read, asked of the ordered writer log when an executed command wrote them.
                            if OBSERVE && let Some(visit) = shadow.as_deref_mut()
                                && let Some(mut ordered) = wifdraw::stage_t::ordered_resource(visit, survey_seal::EMPTY_BUFFER, survey::STAGE_EMPTY_BUFFER, stage, &io.reads)
                            {
                                let _ = admit_empty_buffer(&mut ordered, address, null);
                            }
                            match empty? {
                                EmptyBuffer::Address => continue,
                                EmptyBuffer::Descriptor => null_buffer(),
                            }
                        } else {
                            // (Read through a descriptor over an image's memory: its guest bytes are put in the arena first. No rendering
                            // instance is open here: the draw begins a group.)
                            if io.is_read(res) {
                                self.serve_images(cx, r)?;
                            }
                            let placed = draw_range_placement::<false>(cx.io.arena, r).result;
                            if watch.enabled() && placed.is_err() && matches!(*item, Item::Buffer { .. }) {
                                watch.under_proof("storage_descriptor_has_placed_buffer", || {
                                    super::ranges::observe_unplaced_storage(Some(r.len), self.dev.min_storage_alignment(), self.dev.max_storage_range(), watch);
                                });
                            }
                            placed?
                        };
                        g.buffers.push(((r.base, r.len), placed));
                    }
                    Item::Image { res, .. } => {
                        watch.resource(res);
                        let t = io.texture(res)?;
                        bind_texture(cx, &mut g, &mut grown, facts, pair, v_items, p_items, t, io.image_uses_of(res).key_form(), ImageUses::default(), loop_on, watch)?;
                    }
                    Item::Sampler { res, .. } | Item::CompareSampler { res, .. } => {
                        let compare = matches!(*item, Item::CompareSampler { .. });
                        let words = io.sampler(res)?;
                        // A sampler held per pair gets its objects with its pairs (below).
                        if io.paired(bindless, res) {
                            continue;
                        }
                        let use_kind = SamplerUse::Single { smp: res, bindless };
                        let uses = io.sampler_use_at::<OBSERVE>(use_kind, shadow.as_deref_mut())?.single();
                        let s = (words, uses);
                        if g.samplers.iter().any(|(k, _)| *k == (s, compare)) {
                            continue;
                        }
                        let smp = bind_draw_sampler::<OBSERVE>(cx.images, &s.0, compare, s.1, shadow.as_deref_mut())?;
                        g.samplers.push(((s, compare), smp));
                    }
                    Item::ImageTable { res, .. } => {
                        // An entry that cannot be bound is the null slot with its reason (`table_failed`), not a refusal of the draw.
                        watch.resource(res);
                        for (entry, t) in io.table(res)?.iter().enumerate().filter_map(|(i, t)| t.as_ref().map(|t| (i, t.raw))) {
                            watch.row(entry as u64);
                            let form = io.image_uses_of(res).key_form();
                            if g.textures.iter().any(|(k, _)| *k == (t, form)) || g.table_failed.iter().any(|(k, _)| *k == t) {
                                continue;
                            }
                            let uses = with_degamma_scope(io.image_uses_of(res), pair, v_items, p_items, t, form);
                            let resolved = super::images::texture_used_watched(&mut *cx.images, &mut cx.io, &t, false, uses, watch).and_then(|s| {
                                // An image the draw also writes: refused where a subresource is both read and written (`sampled_meets_written`),
                                // else read in GENERAL beside the write (`Group::shared`).
                                let (mut same, mut meets) = (false, false);
                                for a in g.colors.iter().flatten().filter(|a| a.image == s.image) {
                                    meets |= sampled_meets_written(&s, &t, uses.reach, a);
                                    same = true;
                                }
                                // The same cell: the feedback loop where the device offers it (`feedback_route`), else the refusal.
                                if meets && (!loop_on || !feedback_route(cx, &mut g, &s, t)?) {
                                    return Err(refusal::TEXTURE_IS_TARGET);
                                }
                                // A storage view of the image (`bind_texture`): GENERAL, the same cell a race as on the console.
                                same |= g.storage.iter().any(|(_, w)| w.image == s.image);
                                if same && !g.shared.contains(&s.image) {
                                    g.shared.push(s.image);
                                }
                                // A plane of the draw's own depth target: sampled while read-only, as a plain binding of it is, or from a copy
                                // taken before the draw when the draw writes it and the proof holds (`own_plane`).
                                if g.depth.iter().any(|a| a.image == s.image) && depth_general_route(&mut g, facts, &s, &t, uses.reach) {
                                    return Ok(s);
                                }
                                if g.depth.iter().any(|a| a.image == s.image) && depth_loop_route(cx, &mut g, facts, &s, t, uses.reach, loop_on)? {
                                    return Ok(s);
                                }
                                if g.depth.iter().any(|a| a.image == s.image) && sample_own_depth(&mut g, facts, t, s.aspect)? {
                                    let c = cx.images.texture_pre_draw_copy(&mut cx.io, &t, io.image_uses_of(res))?;
                                    g.copied.push(t);
                                    return Ok(c);
                                }
                                Ok(s)
                            });
                            match resolved {
                                Ok(s) => g.textures.push(((t, form), s)),
                                // The image is made again for the feedback loop: the whole draw is prepared again (`draw_checked`).
                                Err(refusal::FEEDBACK_REMAKE) => return Err(refusal::FEEDBACK_REMAKE),
                                Err(name) => g.table_failed.push((t, name)),
                            }
                        }
                    }
                    Item::Sgpr { .. } | Item::StorageImage { .. } => {}
                    #[cfg(feature = "loop-watchdog")]
                    Item::Watchdog { .. } => {}
                }
            }
            // The sampler objects of the stage's pair rows: one per (S#, border mapping) its images need, made once and shared.
            // A sampler the device reads gets no object here (the resolver writes its rows, below).
            for p in io.pairs.iter().filter(|_| bindless) {
                if p.table && io.empty_image_table(p.img) {
                    let key = ((super::bindless::EMPTY_TABLE_COMPARE_SAMPLER, Default::default()), true);
                    if p.compare && !g.samplers.iter().any(|(k, _)| *k == key) {
                        let sampler = bind_draw_sampler::<OBSERVE>(cx.images, &key.0.0, true, key.0.1, shadow.as_deref_mut())?;
                        g.samplers.push((key, sampler));
                    }
                    continue;
                }
                let Ok(words) = io.sampler(p.smp) else { continue };
                let uses = io.sampler_use_at::<OBSERVE>(SamplerUse::Pair(p), shadow.as_deref_mut())?.pair();
                for (_, uses) in uses {
                    for compare in [false, true] {
                        if !(if compare { p.compare } else { p.plain }) {
                            continue;
                        }
                        let s = (words, uses);
                        if g.samplers.iter().any(|(k, _)| *k == (s, compare)) {
                            continue;
                        }
                        let smp = bind_draw_sampler::<OBSERVE>(cx.images, &s.0, compare, s.1, shadow.as_deref_mut())?;
                        g.samplers.push(((s, compare), smp));
                    }
                }
            }
        }
        // Vulkan Sampling: a Dref instruction on a depth/stencil format needs "VK_IMAGE_ASPECT_DEPTH_BIT".
        // VUID-vkCmdDraw-None-06479: "the image view's format features must contain
        // VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT".
        for io in [Some(&pair.vertex), pair.pixel.as_ref()].into_iter().flatten() {
            for &(img, smp) in &io.compare_pairs {
                if io.empty_image_table(img) {
                    continue;
                }
                if !io.bindings.iter().any(|b| b.kind == BindingKind::CompareSampler(smp)) {
                    continue;
                }
                let form = io.image_uses_of(img).key_form();
                if let Some(Resolved::ImageTable(entries)) = io.resources.get(img) {
                    for t in entries.iter().flatten() {
                        // Rows without a bound view retain the table's existing null value and reason.
                        if let Some((_, surface)) = g.textures.iter_mut().find(|(k, _)| *k == (t.raw, form))
                            && let Some(copy) = compare_draw_view(cx, pair, t.raw, form, *surface)?
                        {
                            *surface = copy;
                            g.compare_copies.push(copy.view);
                            g.copied.push(t.raw);
                        }
                    }
                } else {
                    let t = io.texture(img)?;
                    let (_, surface) = g.textures.iter_mut().find(|(k, _)| *k == (t, form)).ok_or(refusal::COMPARE_SAMPLER)?;
                    if let Some(copy) = compare_draw_view(cx, pair, t, form, *surface)? {
                        *surface = copy;
                        g.compare_copies.push(copy.view);
                        g.copied.push(t);
                    }
                }
            }
        }
        // A descriptor a shader wrote names an image the device picks: every image of the bindless table's slots is served before the rendering
        // instance begins, or the draw is refused by the name of what cannot be given (`ImageStore::refill_for_slots`).
        if has_image_jobs(pair) {
            if OBSERVE {
                cx.images.observe_refill_slots(cx.io.arena, evidence.expect("run-all evidence"));
            }
            cx.images.refill_for_slots(&mut cx.io)?;
        }
        g.refill = cx.images.refill_watch_end();
        // Uses, before the rendering begins, and before the command buffer is taken: an image use may have to wait for another queue's
        // batch, which closes this queue's open one (`Recorder::image_use`), and a draw recorded into the closed buffer would be recorded
        // into an ended command buffer (Vulkan, vkEndCommandBuffer: it is ended when the batch is submitted). The barriers and layouts
        // a closed batch got are given back at its end (`imagelife`), so when the recording changed while the uses were declared they are
        // all declared again in the new one by the recorder itself (`Recorder::image_use` carries a command's earlier uses across a split, as it
        // does for every command, once or as often as the waits close the batch); a recording that changes after the uses were declared (seen
        // by `cmd()` below) refuses the draw.
        cx.io.rec.cmd();
        if let Some(n) = cx.io.rec.failed() {
            return Err(n);
        }
        {
            g.declared.clear();
            let mut image_uses = Vec::new();
            for n in needs {
                match *n {
                    UseKey::Buffer { base, len, write } => {
                        if let Some((_, b)) = g.buffers.iter().find(|(k, _)| *k == (base, len)).filter(|(_, b)| !is_null_buffer(b)) {
                            cx.io.rec.buffer_use(*b, if write { Use::Write } else { Use::Read });
                            if write && !self.publish_writes {
                                cx.images.memory_written(GuestRange { base, len });
                            }
                        }
                    }
                    UseKey::Texture(t) => {
                        // A depth-read texture is the depth attachment's image: its one use is the `Use::Depth` below, which
                        // already leaves it in DEPTH_STENCIL_READ_ONLY_OPTIMAL; a `Use::Read` would add a conflicting change.
                        // A texture of an image the draw writes on other cells is in GENERAL with that write's own use (`Group::shared`): the one use
                        // of the image in this batch (a second use would leave it in the last one's layout).
                        for (_, s) in g.textures.iter().filter(|(k, s)| k.0 == t && !s.is_null()).filter(|_| !g.depth_read.contains(&t)).filter(|(_, s)| !g.shared.contains(&s.image)) {
                            image_uses.push(ImageUse::new(s.image, s.image_aspect, Use::Read));
                        }
                    }
                    // The draw's own ranges are in `uses`.
                    UseKey::Index { .. } | UseKey::Args { .. } => {}
                    UseKey::StorageTexture(t) => {
                        // A storage view of the image a colour attachment of the draw holds in GENERAL: the attachment's shared use is the image's one
                        // use of the batch (a second would leave it in the last one's layout).
                        for (_, s) in g.storage.iter().filter(|(k, s)| k.0 == t && !s.is_null())
                            .filter(|(_, s)| !(g.shared.contains(&s.image) && g.colors.iter().flatten().any(|a| a.image == s.image)))
                        {
                            image_uses.push(ImageUse::new(s.image, s.image_aspect, Use::Write));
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
            if OBSERVE && let Some(visit) = &mut shadow {
                color_pass::declare_attachment_uses(&g.colors, tgt, &mut image_uses, visit);
            } else {
                image_uses.extend(color_pass::attachment_uses(&g.colors, tgt));
            }
            color_pass::share(&mut image_uses, &g.shared, g.looped_images());
            cx.io.rec.image_uses(&image_uses);
            g.form = if !g.depth_loop.is_empty() && g.loop_optimal {
                DepthForm::LoopOptimal
            } else if g.depth_general {
                DepthForm::General
            } else {
                DepthForm::of(g.depth_sampled, ds_writes(facts))
            };
            if let Some(d) = &g.depth {
                // The use of the whole rendering instance, not of this draw alone: later draws join the instance with their own
                // depth and stencil writes (the pass's targets are equal, its writes are not part of that), and the instance has
                // one layout (`rendering_layouts`), the form's.
                if let Some(draw) = depth_draw {
                    let evidence = if g.depth_clear.is_some() { ClearEvidence::PendingFull } else { ClearEvidence::Recorded };
                    cx.io.rec.depth_pattern_check(d.image, draw.range, draw.pattern, evidence)?;
                }
                if g.depth_clear.is_some() {
                    cx.io.rec.depth_attachment_clear(d.image, d.image_aspect, depth_use(g.form));
                } else if g.form == DepthForm::General {
                    cx.io.rec.image_uses(&[ImageUse::depth_general(d.image, d.image_aspect)]);
                } else if g.form == DepthForm::LoopOptimal {
                    cx.io.rec.image_uses(&[ImageUse::depth_loop_optimal(d.image, d.image_aspect)]);
                } else {
                    cx.io.rec.image_use(d.image, d.image_aspect, depth_use(g.form));
                }
            }
        }
        if let Some(n) = cx.io.rec.failed() {
            return Err(n);
        }
        let seen_rec = cx.io.rec.recording();
        let cb_now = cx.io.rec.cmd();
        if let Some(n) = cx.io.rec.failed() {
            return Err(n);
        }
        if cb_now == vk::CommandBuffer::null() {
            return Err(refusal::DRAW_NO_COMMAND_BUFFER);
        }
        if cx.io.rec.recording() != seen_rec {
            return Err(refusal::DRAW_BATCH_SPLIT);
        }
        g.cb = cb_now;
        g.rec = seen_rec;
        // The shading rate attachment (covdbz4), built before the instance begins: one gather of the guest's HTILE, one kernel, one copy, per
        // group that has a draw combining the HTILE rate; nothing for every other group.
        if super::shading_rate::fsr_of(regs, true).htile {
            g.vrs_tried = true;
            g.vrs = self.htile_rate_attachment(cx, tgt);
            if cx.io.rec.recording() != seen_rec {
                return Err(refusal::DRAW_BATCH_SPLIT);
            }
        }
        self.group = Some(g);
        Ok(cb_now)
    }

    /// Bind-time proof for an ordinary draw whose shader, raster state and
    /// vertex positions alone establish a whole-cell overwrite.
    fn color_replacements(&mut self, cx: &Ctx<'_>, regs: &Regs, issue: &Issue, instances: u32,
        state: &EmitState, tgt: &Targets, sel: ColorSelect, pair: &StagePair, area: super::images::CoverRect,
    ) -> u8 {
        if !self.publish_writes || tgt.color_count() == 0 || tgt.depth.is_some() || cx.unrun.run_all()
            || cx.unrun.tainted_now() || cx.unrun.unknown() != 0 || !matches!(issue, Issue::Auto(3..=6))
            || instances != 1 || pair.vertex.writes_memory != Some(false)
        {
            return 0;
        }
        let Some(pixel) = pair.pixel.as_ref().filter(|p| p.writes_memory == Some(false) && !p.writes_sample_mask) else { return 0 };
        if tgt.colors.iter().flatten().all(|target| area != (0, 0, target.width, target.height)) {
            return 0;
        }
        let deferred = if matches!((&pair.vertex.cover, &pixel.cover), (StageCover::Deferred, StageCover::Deferred)) {
            self.stages.color_opening_cover(pair)
        } else {
            None
        };
        let (vs, ps) = deferred.as_ref().map_or((&pair.vertex.cover, &pixel.cover), |(vs, ps)| (vs, ps));
        let draw = color_cover::Draw { regs, state, tgt, sel, pixel: Some(ps), writes_sample_mask: pixel.writes_sample_mask,
            tainted: false, needed: area };
        color_cover::replacement_slots(&draw, color_outputs(state, pixel.mrt_mask, None, tgt.color_count()), || {
            cover_of_stages(pair, vs, Some(ps), regs, issue, instances, state, tgt, false, None)
        })
    }

    /// The uncleared colour slots of the instance about to open that this draw overwrites whole (`color_cover::prove`), recorded in the
    /// census by the name of the first fact that failed. Run once per rendering instance, only when such a slot is bound: the draw's cover
    /// rectangle is the depth path's `proved` when it made one, else `cover_of`. The live opening can evaluate typed position fetches
    /// from its bound CPU-owned buffers. Cost: at most one geometry proof for the opening, up to six vertex evaluations.
    /// The third value is the render area to open with: `area`, or an ordinary draw's exact cover (`narrowed_cover`).
    fn color_overwrite(&mut self, cx: &Ctx<'_>, at: &At, pair: &StagePair, regs: &Regs, issue: &Issue, instances: u32, tgt: &Targets,
        sel: ColorSelect, split: bool, proved: Option<reads::Rect>, area: super::images::CoverRect,
        ordinary: bool, cpu_bindings: bool, mut trace: Option<&mut color_pass::OpeningTrace<'_>>) -> (color_cover::Overwrite, bool, super::images::CoverRect) {
        // The state just set for this draw (its front face's).
        let (Some(g), Some((_, state))) = (self.group.as_ref(), self.last.as_ref()) else { return (color_cover::Overwrite::NONE, false, area) };
        let slots: Vec<color_cover::Slot> = (0..g.colors.len().min(8)).filter_map(|i| {
            let surface = g.colors[i]?;
            tgt.colors[i]?;
            g.color_clears[i].is_none().then_some(color_cover::Slot { index: i, image: surface.image, format: surface.format })
        }).collect();
        if slots.is_empty() {
            return (color_cover::Overwrite::NONE, false, area);
        }
        let pixel = pair.pixel.as_ref();
        // Plain colour draws did not request depth/HTILE evidence. Ask for their cached stage proofs
        // only here, after all bindings succeeded and only for an uncleared, potentially blind write.
        // Never replace a failed proof or use this evidence for other draws, depth or alias tracking.
        let deferred = if ordinary && matches!(issue, Issue::Auto(3..=6)) && instances == 1
            && matches!(pair.vertex.cover, StageCover::Deferred) && pair.vertex.writes_memory == Some(false)
            && pixel.is_some_and(|p| matches!(p.cover, StageCover::Deferred) && p.writes_memory == Some(false) && !p.writes_sample_mask)
            && g.depth.is_none() && g.shared.is_empty() && g.feedback.is_empty() && g.storage.is_empty()
            && !cx.unrun.run_all() && !cx.unrun.tainted_now()
            && slots.iter().any(|s| {
                let i = s.index;
                let req = reads::format_channels(s.format);
                color_cover::blend_gate(regs, state, i, s.format).is_ok() && req != 0 && sel.mask(i) & req == req
                    && state.colors[i].write_mask.as_raw() as u8 & req == req
            })
        {
            self.stages.color_opening_cover(pair)
        } else {
            None
        };
        let (vertex_cover, pixel_cover) = match &deferred {
            Some((vs, ps)) => (vs, Some(ps)),
            None => (&pair.vertex.cover, pixel.map(|p| &p.cover)),
        };
        let draw = color_cover::Draw {
            regs, state, tgt, sel, pixel: pixel_cover, writes_sample_mask: pixel.is_some_and(|p| p.writes_sample_mask),
            tainted: cx.unrun.tainted_now(), needed: area,
        };
        let feedback = |image: vk::Image| g.textures.iter().any(|(_, s)| s.image == image) || g.storage.iter().any(|(_, s)| s.image == image);
        // The geometry of the draw against one pixel stage cover: the proof's, or `None` for the reach alone (a pixel stage
        // can only remove coverage, so the vertex geometry bounds every pixel the draw can write whatever the stage is).
        let reach_with = |pixel_cover: Option<&StageCover>| match proved {
            Some(r) => Ok((r, false)),
            None => {
                let (arena, images, unrun) = (cx.io.arena, &*cx.images, &cx.unrun);
                let (unrun_has, image_newer) = (|r: GuestRange| unrun.covers(r), |r: GuestRange| images.guest_sync_owed(arena, r));
                let save = coverproof::SaveBytes { arena, unrun: &unrun_has, image_newer: &image_newer };
                if cx.unrun.records_uses() {
                    return cover_reach_of_stages(pair, vertex_cover, pixel_cover, regs, issue, instances, state, tgt, split, Some(&save));
                }
                let binding = BoundCoverBytes { bytes: save, buffers: &g.buffers };
                // Only ordinary draws with direct bindings can use a CPU vertex read
                // as part of a live opening proof. This proof must be publishable.
                let live_fetch = ordinary && cpu_bindings && cx.unrun.unknown() == 0
                    && pair.vertex.writes_memory == Some(false) && pixel.is_some_and(|p| p.writes_memory == Some(false))
                    && g.storage.is_empty() && g.shared.is_empty() && g.feedback.is_empty();
                let mem = live_fetch.then_some(&binding as &dyn coverproof::FetchMem);
                cover_reach_of_stages(pair, vertex_cover, pixel_cover, regs, issue, instances, state, tgt, split, mem)
            }
        };
        // The cover, kept when the draw reaches no pixel outside it (`coverproof::must_rect_reach`).
        let exact = std::cell::Cell::new(None);
        let asked = std::cell::Cell::new(false);
        let proof = color_cover::prove(&draw, &slots, &feedback, || {
            asked.set(true);
            let geometry = reach_with(pixel_cover).map(|(rect, inside)| {
                if inside {
                    exact.set(Some(rect));
                }
                rect
            });
            if let Some(trace) = trace.as_deref_mut() {
                trace.geometry = Some(geometry);
            }
            geometry
        });
        // An ordinary draw refused only for its area opens on its exact cover where that removes an unproven load.
        let narrowed = match exact.get() {
            Some(rect) if ordinary && proof.draw == color_cover::name::AREA => narrowed_cover(cx, g, tgt, &draw, &slots, &feedback, rect, area),
            _ => None,
        };
        let (proof, area) = narrowed.unwrap_or((proof, area));
        // `prove` asks for the geometry only after its register facts passed, so a draw refused earlier (export, a blend that reads
        // the destination, ...) never had its reach looked at: its render area was always the whole scissors' box and its LOAD had
        // to be proved over all of it. The reach does not depend on those facts: an ordinary draw whose primitives cover no sample
        // outside a rectangle (`inside`) leaves the rest of the box untouched, so the instance opens on the reach clipped to the
        // box and only that area needs its old contents (`reach_narrowed`). The overwrite stays refused: the draw is still loaded.
        // Cost: one hole query when a load is owed, then one geometry proof (at most six vertex evaluations), once per opening.
        let reach = if ordinary && proof.overwrite.slots == 0 && proof.draw != color_cover::name::TAINTED && !cx.unrun.tainted_now() {
            reach_narrowed(cx, g, tgt, &slots, area, state, || {
                if asked.get() || proved.is_some() {
                    return exact.get().map(|rect| (rect, true)).ok_or(color_pass::reach_name::NOT_EXACT);
                }
                let reach = reach_with(None);
                if let Some(trace) = trace.as_deref_mut() {
                    trace.geometry = Some(reach.map(|(rect, _)| rect));
                }
                reach
            })
        } else {
            None
        };
        let area = match reach {
            Some(Ok(cover)) => cover,
            _ => area,
        };
        if let Some(trace) = trace.as_deref_mut() {
            trace.coverage = Some((proof.clone(), deferred.is_some()));
            trace.reach = reach;
        }
        static REPORTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        static SECOND: AttachmentLossBudget = AttachmentLossBudget::new();
        for slot in &slots {
            let i = slot.index;
            if let Some(surface) = g.colors[i] && !trace.as_ref().is_some_and(|trace| trace.selects(surface.base))
                && (attachment_probe(surface.base, &REPORTS)
                || (attachment_loss_enabled() && attachment_loss_window(surface.base, at.cmd()).is_some_and(|w| SECOND.take(w, proof.overwrite.has(i)))))
            {
                let kind = match issue {
                    Issue::Auto(n) => ("auto", *n),
                    Issue::Indexed { count, .. } => ("indexed", *count),
                    Issue::Indirect { count, .. } => ("indirect", *count),
                    Issue::Generated { count, .. } => ("generated", *count),
                };
                crate::info!("NFRAME LIVE attachment_probe proof base={:#x} at={at:x?} cmd={} slot={i} kind={kind:?} instances={instances} needed={area:?} draw={} slot_reason={:?} overwrite={:?} rgb_candidate={} late={} vs={:016x} ps={:016x?} blend={} eq={:?}/{:?} const={:x?} mask={:x} format={:?}",
                    surface.base, super::compute::cmd_name(at.cmd()), proof.draw, proof.slots[i], proof.overwrite, proof.rgb,
                    deferred.is_some(), pair.vertex.code_hash, pixel.map(|p| p.code_hash), state.colors[i].enable, state.colors[i].color, state.colors[i].alpha, state.blend_constants, sel.mask(i), slot.format);
            }
        }
        if C::ENABLED {
            C::record(&self.census, |out| {
                *out.cover.entry(proof.draw).or_default() += 1;
                for name in proof.slots.iter().flatten() {
                    *out.cover.entry(name).or_default() += 1;
                }
                match reach {
                    Some(Ok(_)) => *out.cover.entry(color_pass::reach_name::NARROWED).or_default() += 1,
                    Some(Err(name)) => *out.cover.entry(name).or_default() += 1,
                    None => {}
                }
            });
        }
        let rgb = proof.rgb && !cx.unrun.run_all() && cx.unrun.unknown() == 0
            && pair.vertex.writes_memory == Some(false)
            && pixel.is_some_and(|p| p.writes_memory == Some(false))
            && g.storage.is_empty() && g.shared.is_empty() && g.feedback.is_empty();
        (proof.overwrite, rgb, area)
    }

    /// The shading rate attachment of the group about to open, from the HTILE of its depth surface: `None` (counted `vrs_htile_rate_full`) where the
    /// device or the surface cannot give it (see `images::vrsrate`): no depth surface, an array or layered one, an encoding of 0 or the reserved 3, or a failure
    /// of the build. Both encodings are built: the single-layer 4BIT encoding (Mesa `ac_descriptors.c` `zs_vrs`: x rate bits 7:6, y rate bits 11:10) and, since
    /// covdbz6 (row COVDBZ-0034), the 2BIT encoding (VRS_HTILE_ENCODING 1). Source of 2BIT: PAL `src/core/hw/gfxip/gfx9/gfx9MaskRam.cpp`, `Gfx9Htile::GetInitialValue`
    /// (pinned c5e80007, `coverage/public/covdbz6-vrs/SOURCE.md`): for Z + stencil with the 2 bit VRS encoding "VRS Y-rate 0" is bit 11 and "VRS X-rate 0" is
    /// bit 10, "unused bits used to encode the LSB of the VRS X and Y rates"; and "1: two bit encoding in hTile, 2: four bit encoding in hTile" for the field.
    /// (covdbz5c read Mesa alone, which writes the 4BIT form only, and kept `vrs_htile_rate_full`.)
    fn htile_rate_attachment(&mut self, cx: &mut Ctx<'_>, tgt: &Targets) -> Option<super::images::RateAttachment> {
        let caps = self.dev.caps().fsr;
        let built = (|| {
            let d = tgt.depth.filter(|_| tgt.layered.is_none() && tgt.raster.samples == 1).ok_or("vrs_htile_layers")?;
            let h = d.htile.filter(|h| matches!(h.vrs_encoding, 1 | 2) && d.slices.0 == 0).ok_or("vrs_htile_encoding_layout")?;
            let source = super::images::RateSource { encoding: h.vrs_encoding, base: h.base, width: d.width, height: d.height, samples: tgt.raster.samples };
            cx.images.htile_rate_attachment(&mut cx.io, source, &caps)
        })();
        match built {
            Ok(a) => Some(a),
            Err(_) => {
                self.dev.note_vrs_htile_full();
                None
            }
        }
    }

    fn open_group<const OBSERVE: bool>(&mut self, cx: &mut Ctx<'_>, at: At, area: super::images::CoverRect, mut overwrite: color_cover::Overwrite, rgb: bool, publish_cover: bool,
        write_inputs: Option<DrawWriteInputs<'_>>,
        evidence: Option<&mut allwhy::Evidence>, mut shadow: Option<&mut DrawVisit<'_>>, mut trace: Option<&mut color_pass::OpeningTrace<'_>>) -> Result<(), &'static str> {
        let g = self.group.as_mut().expect("a group is prepared");
        // A new instance begins with no window (the one before it was cleared back when it ended).
        g.window.clear();
        let tgt = &g.targets;
        let layers = tgt.layered.unwrap_or(1);
        let reads: [Option<color_pass::Read>; 8] = std::array::from_fn(|i| {
            let surface = g.colors.get(i).copied().flatten()?;
            let target = tgt.colors[i]?;
            Some(color_pass::Read { surface, level: target.mip, layers: (target.first_layer(), target.layers_of(layers)), samples: tgt.raster.samples })
        });
        let retain_cover = publish_cover && g.depth.is_none() && g.storage.is_empty() && g.shared.is_empty() && g.feedback.is_empty();
        if self.publish_writes && overwrite.slots != 0 {
            let outputs = write_inputs.filter(|_| retain_cover).map_or(0, |inputs| inputs.color_outputs);
            overwrite.slots &= outputs;
            for slot in 0..g.colors.len() {
                if overwrite.has(slot) && !color_pass::representable_cover(&reads[..g.colors.len()], tgt, slot, area) {
                    overwrite.slots &= !(1 << slot);
                }
            }
        }
        for (slot, read) in reads.iter().enumerate().filter(|(slot, _)| g.replacement_slots & (1 << slot) != 0) {
            let Some(read) = read else { return Err("draw_attachment_replacement_changed") };
            let target = tgt.colors[slot].ok_or("draw_attachment_replacement_changed")?;
            let whole = (0, 0, target.width, target.height);
            if read.surface.base != target.base || read.surface.format != target.format
                || (read.surface.extent.width, read.surface.extent.height, read.surface.extent.depth) != (target.width, target.height, 1)
                || read.surface.aspect != vk::ImageAspectFlags::COLOR || area != whole
                || (!overwrite.has(slot) || !overwrite.holds(whole)) && g.color_clears[slot].is_none()
            {
                return Err("draw_attachment_replacement_changed");
            }
        }
        let preferred = if g.depth.is_none() && g.colors.iter().any(Option::is_some) {
            tgt.area().map_or(area, |(w, h)| (0, 0, w, h))
        } else {
            area
        };
        if OBSERVE && let Some(visit) = &mut shadow { color_pass::what_if_attachment_uses(&g.colors, tgt, visit); }
        // RGB is a separate failed-load recipe. Never add this slot to
        // Overwrite: its alpha remains unknown. Proven or cleared loads use
        // the ordinary plan, including preservation of existing alpha.
        let rgb_target = reads[0].filter(|r| rgb && g.colors.len() == 1
            && g.color_clears[0].is_none() && g.depth.is_none() && g.depth_clear.is_none()
            && r.level == 0 && r.layers == (0, 1) && r.samples == 1
            && area == (0, 0, r.surface.extent.width, r.surface.extent.height)
            && preferred == area && cx.images.fresh_rgb_target(&r.surface));
        let plan = if let Some(r) = rgb_target {
            color_pass::Plan { area, colors: vec![Some((r.surface.view, ColorLoad::DontCare))] }
        } else {
            let plan = color_pass::Plan::open_proved::<OBSERVE>(cx, &mut self.named, &reads[..g.colors.len()],
                &g.color_clears.map(|c| c.map(|c| c.bits())), area, preferred, overwrite, evidence, shadow.as_deref_mut(), trace.as_deref_mut());
            if let Some(trace) = trace && matches!(plan, Err(refusal::COLOR_LOAD_UNPROVEN)) {
                trace.finish(at, g, self.last.as_ref().map(|(_, state)| state), overwrite, rgb, publish_cover);
            }
            plan?
        };
        let end = reads.iter().any(Option::is_some).then(|| {
            let mut end = color_pass::End::new(at, g.rec);
            end.rgb_image = rgb_target.map(|r| r.surface.image);
            if retain_cover {
                end.retain_opening_covers(&reads[..g.colors.len()], tgt, &plan, overwrite);
            }
            Arc::new(end)
        });
        let (area, colors) = (plan.area, plan.colors);
        let clears: Vec<_> = g.color_clears.iter().flatten().copied().collect();
        if OBSERVE && let Some(visit) = &mut shadow { cx.images.what_if_clear_claims(&clears, g.depth_clear.as_ref(), visit); }
        let loads = std::array::from_fn::<_, 8, _>(|i| {
            reads[i].filter(|_| colors.get(i).is_some_and(|entry| entry.is_some_and(|(_, op)| op == ColorLoad::Load)))
        });
        if self.publish_writes && !cx.unrun.run_all() && (!cx.unrun.tainted_now() || cx.unrun.publishes_tainted()) {
            color_pass::pin_loads(cx, at, &loads, area)?;
        }
        let mut views = PassViews {
            area,
            layers,
            colors,
            general: std::array::from_fn(|i| g.colors.get(i).copied().flatten().is_some_and(|s| g.shared.contains(&s.image))),
            feedback: std::array::from_fn(|i| g.colors.get(i).copied().flatten().is_some_and(|s| g.feedback.contains(&s.image))),
            depth_feedback: g.depth_scratch.is_none() && !g.depth_loop.is_empty(),
            loop_optimal: g.loop_optimal,
            resolves: Vec::new(),
            depth: match (&g.depth, tgt.depth) {
                (Some(s), Some(d)) => Some((g.depth_scratch.unwrap_or(s.view), d.has_depth, d.has_stencil)),
                _ => None,
            },
            depth_load: DepthLoad::default(),
            depth_form: if g.depth_scratch.is_some() { DepthForm::Attachment } else { g.form },
            vrs: g.vrs.map(|a| (a.view, a.texel)),
        };
        let depth_clear = g.depth_clear.as_ref().filter(|_| g.depth_scratch.is_none());
        let track_clears = self.publish_writes && (!clears.is_empty() || depth_clear.is_some());
        if track_clears {
            use super::{images::Must, resource::{ClearValue, Content}};
            let op = cx.io.rec.write_claims()?.operation(at, 0)?;
            let reserve = (|| {
                for (slot, (read, color)) in reads.iter().zip(&views.colors).enumerate() {
                    let (Some(read), Some((_, ColorLoad::Clear(words)))) = (read, color) else { continue };
                    self.clear_writes.image(cx, g.cb, op, slot as u32, Use::Color, *read, Some(area), Must::Whole,
                        Content::Clear(ClearValue::Color { format: read.surface.format, words: *words }))?;
                }
                if let Some(job) = depth_clear {
                    // The open below revalidates the very same jobs under the store lock.
                    let depth_load = cx.images.claim_attachment_clears(&clears, Some(job))?;
                    let surface = g.depth.ok_or("draw_depth_clear_view_missing")?;
                    let depth = tgt.depth.ok_or("draw_depth_clear_view_missing")?;
                    let stencil = depth_load.stencil.map(u8::try_from).transpose().map_err(|_| "draw_stencil_clear_out_of_range")?;
                    let values = [
                        (8, vk::ImageAspectFlags::DEPTH, depth_load.depth.map(ClearValue::Depth)),
                        (9, vk::ImageAspectFlags::STENCIL, stencil.map(ClearValue::Stencil)),
                    ];
                    for (slot, aspect, value) in values {
                        let Some(value) = value else { continue };
                        let read = color_pass::Read { surface: Surface { aspect, ..surface }, level: depth.mip,
                            layers: (depth.slices.0, layers), samples: tgt.raster.samples };
                        self.clear_writes.image(cx, g.cb, op, slot, Use::Depth { write: true }, read,
                            Some(area), Must::Whole, Content::Clear(value))?;
                    }
                }
                Ok(())
            })();
            if let Err(why) = reserve {
                self.clear_writes.cancel(cx.io.rec);
                return Err(why);
            }
        }
        // Beginning the instance can discard previously stored pixels. Reserve
        // the opening draw before that side effect, after the final area is known.
        if let Some(inputs) = write_inputs
            && let Err(why) = reserve_draw_writes(&mut self.draw_writes, cx, g, at, area, end.as_deref(), inputs)
        {
            self.clear_writes.cancel(cx.io.rec);
            self.draw_writes.cancel(cx.io.rec);
            return Err(why);
        }
        let begun = cx.images.begin_color_pass(&loads[..g.colors.len()], area, &clears, g.depth_clear.as_ref(), &mut |depth_load| {
            views.depth_load = depth_load;
            self.dev.begin_tracked_rendering(g.cb, &views, end.as_ref());
            if let Some(trace) = &self.overlay_trace {
                g.overlay_pass = trace.begin(at, g.cb, g.rec, &views, &reads, None);
            }
        });
        if begun.is_err() {
            self.clear_writes.cancel(cx.io.rec);
            self.draw_writes.cancel(cx.io.rec);
        }
        let depth_load = begun?;
        if track_clears && let Err(why) = self.clear_writes.finish(cx, g.cb) {
            self.draw_writes.cancel(cx.io.rec);
            self.dev.end_tracked_rendering(g.cb, end.as_ref());
            if let Some(pass) = g.overlay_pass.take() {
                pass.end("write_receipt");
            }
            return Err(why);
        }
        if W::ENABLED && (!clears.is_empty() || g.depth_clear.is_some()
            || views.colors.iter().flatten().any(|(_, load)| *load == ColorLoad::Diagnostic))
            && let Some(mut log) = cx.io.rec.writer_log().and_then(|w| w.recorded(Some(cx.unrun.what_if_replay_book())))
        {
            cx.images.publish_pass_clears(&mut log, &clears, g.depth_clear.as_ref(), area);
            for (read, color) in reads.iter().zip(&views.colors) {
                if let (Some(read), Some((_, ColorLoad::Diagnostic))) = (read, color) {
                    writer_spans::diagnostic_clear(&mut log, &*cx.images, read.surface, read.level, read.layers, area);
                }
            }
        }
        let clear = g.depth_clear.take();
        g.color_clears.fill(None);
        g.color_end = end;
        if !clears.is_empty() {
            cx.images.finish_color_clears(&clears, g.color_end.as_ref());
        }
        g.color_diagnostic = views.colors.iter().flatten().any(|(_, load)| *load == ColorLoad::Diagnostic);
        for (read, color) in reads.iter().zip(&views.colors) {
            if let (Some(read), Some((_, ColorLoad::Diagnostic))) = (read, color) {
                cx.images.refuse_color_area(read.surface.base, read.level, read.layers, area);
                cx.unrun.taint_image(read.surface.base, area);
            }
        }
        if let (Some(draw), Some(surface), Some(clear)) = (g.depth_draw, g.depth, clear) {
            let mut written = vk::ImageAspectFlags::DEPTH;
            if depth_load.stencil.is_some() {
                written |= vk::ImageAspectFlags::STENCIL;
            }
            cx.io.rec.depth_image_rendered(surface.image, draw.range, draw.pattern, written);
            g.depth_written = Some(written);
            cx.images.finish_depth_clear(clear);
        }
        g.area = area;
        g.rendering = true;
        g.locations = None;
        Ok(())
    }
}

/// The stages one draw binds and their shader objects, and how many of the three are used.
///
/// VUID-vkCmdDraw-None-08687: "If the geometryShader feature is enabled, and a shader object is bound to the
/// VK_SHADER_STAGE_GEOMETRY_BIT stage or VK_NULL_HANDLE ..." (every draw needs the stage bound, VK_NULL_HANDLE allowed; the same
/// rule holds for vkCmdDrawIndexed, vkCmdDrawIndirect and the other draw commands). The device enables geometryShader whenever the
/// card has it (`Capabilities::geometry_shader`), so the stage is bound, empty (these programs have no geometry stage), in the
/// same call as the other two: one more list word per bind, no extra command.
///
/// With the mesh stage enabled (`mesh_shader`, `Capabilities::mesh`), VUID-vkCmdDraw-None-08689 and the stages' rule for the mesh stage: the stage is
/// bound null (a vertex draw is not a mesh draw), in the same call. `geometry` is the rect form's geometry object (null for every other draw).
#[cfg(test)]
fn graphics_binds(vertex: vk::ShaderEXT, pixel: Option<vk::ShaderEXT>, geometry_shader: bool, geometry: vk::ShaderEXT, mesh_shader: bool) -> ([vk::ShaderStageFlags; 4], [vk::ShaderEXT; 4], usize) {
    binds_of(vertex, geometry, vk::ShaderEXT::null(), pixel, geometry_shader, mesh_shader)
}

/// The binds of a mesh draw (`vkCmdDrawMeshTasksEXT`): the mesh object, the vertex and geometry stages null, the pixel stage as for any draw.
#[cfg(test)]
fn mesh_binds(mesh: vk::ShaderEXT, pixel: Option<vk::ShaderEXT>, geometry_shader: bool) -> ([vk::ShaderStageFlags; 4], [vk::ShaderEXT; 4], usize) {
    binds_of(vk::ShaderEXT::null(), vk::ShaderEXT::null(), mesh, pixel, geometry_shader, true)
}

#[cfg(test)]
fn binds_of(vertex: vk::ShaderEXT, geometry: vk::ShaderEXT, mesh: vk::ShaderEXT, pixel: Option<vk::ShaderEXT>, geometry_shader: bool, mesh_shader: bool) -> ([vk::ShaderStageFlags; 4], [vk::ShaderEXT; 4], usize) {
    let mut stages = [vk::ShaderStageFlags::VERTEX, vk::ShaderStageFlags::FRAGMENT, vk::ShaderStageFlags::GEOMETRY, vk::ShaderStageFlags::GEOMETRY];
    let mut shaders = [vertex, pixel.unwrap_or_default(), geometry, vk::ShaderEXT::null()];
    let mut len = 2;
    if geometry_shader {
        len += 1;
    }
    if mesh_shader {
        stages[len] = vk::ShaderStageFlags::MESH_EXT;
        shaders[len] = mesh;
        len += 1;
    }
    (stages, shaders, len)
}

/// How a rendering instance uses its depth target, by its form (`DepthForm`): a plain attachment is a writable one, since the draws that
/// join the instance decide per draw (by the pipeline's own state) whether they write; a plane sampled by the instance's draws makes it a
/// read-only attachment, or the split form where the other plane is written. The recorder's layout for it is the layout of the attachment.
fn depth_use(form: DepthForm) -> Use {
    match form {
        DepthForm::Attachment | DepthForm::General | DepthForm::LoopOptimal => Use::Depth { write: true },
        DepthForm::ReadOnly => Use::Depth { write: false },
        DepthForm::StencilWritable => Use::DepthSplit { depth_writes: false },
        DepthForm::DepthWritable => Use::DepthSplit { depth_writes: true },
    }
}

/// The colour and depth/stencil attachment infos of a rendering instance, with the feedback loop of the draws that read what they render:
/// - a colour slot (`PassViews::feedback`) is in ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT on a device that enables the loop by the layout
///   (`PassViews::loop_optimal`), else in GENERAL with `VkAttachmentFeedbackLoopInfoEXT` chained to its info ("Feedback loop is enabled for an attachment
///   if ... the corresponding attachment is in the VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT layout [or] VkAttachmentFeedbackLoopInfoEXT::
///   feedbackLoopEnable is VK_TRUE", Vulkan, Render Pass; the structure may be enabled only with `unifiedImageLayouts`,
///   VUID-VkAttachmentFeedbackLoopInfoEXT-unifiedImageLayouts-10782, so the layout route never chains it);
/// - the depth and stencil attachment of an instance that reads a plane on the cell it renders into (`PassViews::depth_feedback`) the same way, the
///   structure on both infos of the one view, the layout `DepthForm::LoopOptimal`'s on the layout route.
/// `feedback` is the structure the chains point at; it must outlive the begin.
fn pass_attachments(views: &PassViews, feedback: *const targets::AttachmentFeedbackLoopInfo) -> (Vec<vk::RenderingAttachmentInfo<'static>>, Option<([vk::RenderingAttachmentInfo<'static>; 2], bool, bool)>) {
    // The layouts are the recorder's own for these uses (`rendering_layouts`): one source for the barriers and this info.
    let (color_layout, depth_layout) = rendering_layouts(views.depth_form);
    let colors: Vec<vk::RenderingAttachmentInfo> = views
        .colors
        .iter()
        .enumerate()
        .map(|(i, slot)| match *slot {
            Some((view, load)) => {
                // A slot whose image is also sampled on other cells is held in GENERAL (the recorder's layout for that use); one whose draws read
                // the cell it renders into is in the feedback loop layout on a device without `unifiedImageLayouts` (`ImageIntent::ColorLoopOptimal`).
                let fed = views.feedback.get(i).copied().unwrap_or(false);
                let layout = if fed && views.loop_optimal {
                    vk::ImageLayout::ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT
                } else if views.general.get(i).copied().unwrap_or(false) {
                    vk::ImageLayout::GENERAL
                } else {
                    color_layout
                };
                let mut info = load.attachment(view, layout, views.resolves.get(i).copied().flatten());
                if fed && !views.loop_optimal {
                    info.p_next = feedback.cast();
                }
                info
            }
            None => targets::attachment(None, color_layout),
        })
        .collect();
    let mut depth = views.depth.map(|(v, d, s)| (targets::depth_attachments(v, depth_layout, views.depth_load), d, s));
    if views.depth_feedback && !views.loop_optimal && let Some(([d, s], _, _)) = depth.as_mut() {
        d.p_next = feedback.cast();
        s.p_next = feedback.cast();
    }
    (colors, depth)
}

/// The layouts of a rendering instance's colour and depth attachments, read from the recorder's `layout_of` for the uses the
/// instance declares (colour: `Use::Color`; depth: `depth_use`), so a barrier's new layout and the rendering info's
/// `imageLayout` are one value (VUID-vkCmdBeginRendering-pRenderingInfo-09592).
fn rendering_layouts(form: DepthForm) -> (vk::ImageLayout, vk::ImageLayout) {
    use super::issue::barrier::layout_of;
    (
        layout_of(Use::Color, vk::ImageAspectFlags::COLOR),
        // (`ImageIntent::DepthGeneral` holds the image in GENERAL, `DepthLoopOptimal` in the feedback loop layout; `layout_of` is by use alone.)
        match form.layout() {
            Some(l) if matches!(form, DepthForm::General | DepthForm::LoopOptimal) => l,
            _ => layout_of(depth_use(form), vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL),
        },
    )
}



/// The class of a bound T# for a class-agnostic image: its format's number class (`compute::image_num_class`), as the info block
/// word the shader's switch reads (0 float, 1 sint, 2 uint). Per draw: one dword written per class-agnostic image.
fn put_image_class(io: &StageIo, res: usize, raw: &[u32; 8], data: &mut [u32]) -> Result<(), &'static str> {
    if io.class_agnostic.binary_search(&res).is_ok() {
        let at = io.res_info + tr::RES_INFO_DWORDS as usize * res + tr::IMAGE_CLASS_INFO as usize;
        *data.get_mut(at).ok_or(refusal::BINDING_MISMATCH)? = super::compute::image_num_class(Tsharp::decode(raw).format)?.code();
    }
    Ok(())
}

/// The LOD feedback's info word of a bound T# (`lodfeed::tsharp_info`): written at `at` when the T# counts, and the taint (if any) noted for the interval
/// the next LOD_STATS packet reports. A T# that does not count (word 5 bit 25, LOD_HDW_CNT_EN) costs one bit test.
fn put_lod_info(io: &StageIo, res: usize, raw: &[u32; 8], at: usize, data: &mut [u32], stage: super::lodfeed::StageLod) -> Result<(), &'static str> {
    if super::images::lod_counter(raw).is_none() {
        return Ok(());
    }
    let t = Tsharp::decode(raw);
    let form = io.lod_forms.get(res).copied().unwrap_or_default();
    let (info, why) = super::lodfeed::tsharp_info(&t, &form, stage);
    if let Some(why) = why {
        super::lodfeed::taint(why);
    }
    *data.get_mut(at).ok_or(refusal::BINDING_MISMATCH)? = info;
    Ok(())
}

fn draw_table_entry_count(g: &GpuRes) -> Result<usize, &'static str> {
    if g.words.len() % 8 != 0 {
        return Err(refusal::BINDING_MISMATCH);
    }
    Ok(g.words.len() / 8)
}

/// Each T# has a resolver destination in the same row the shader reads.
fn draw_table_jobs(words: &[resolve::Src], row: super::bindless::TableRow, binding: u32, classed: bool) -> impl Iterator<Item = Job> + '_ {
    words.chunks_exact(8).enumerate().map(move |(k, entry)| {
        let out = row.at(k) as u32;
        if classed { Job::table_entry_classed(entry.to_vec(), out, binding) } else { Job::table_entry(entry.to_vec(), out, binding) }
    })
}

/// Whether every image a device-resolved sampler can read has a current CPU
/// descriptor with counting disabled. A T# resolved by the GPU takes precedence
/// over the resource placeholder, even if its placeholder words are all zero.
fn draw_gpu_sampler_needs_lod(io: &StageIo, sampler: usize) -> bool {
    let images = io.sample_uses.iter().filter_map(|&(img, smp, _, _)| (smp == sampler).then_some(img));
    super::lodfeed::gpu_sampler_needs_lod(images, |img| {
        if io.gpu_res.iter().any(|r| r.res == img) {
            return false;
        }
        match io.resources.get(img) {
            Some(Resolved::Image(t)) => super::images::lod_counter(&t.raw).is_none(),
            Some(Resolved::ImageTable(entries)) => entries.iter().all(|entry| {
                entry.as_ref().is_some_and(|t| super::images::lod_counter(&t.raw).is_none())
            }),
            _ => false,
        }
    })
}

/// A stage translated with the LOD feedback (`Spec::lod_stats`), as a draw gives it its data (`lodfeed`): the feedback buffer's address, the LOD
/// values of the samplers a bias or explicit-LOD sample reads, and the taints of the images and samplers the device resolves (the CPU cannot see
/// whether their T# counts). Returns the stage's standing for the images the draw then binds.
fn put_lod_stage(
    io: &StageIo, kind: tr::Stage, bindless: bool, data: &mut Vec<u32>, feed_address: impl FnOnce() -> u64, strict_descriptors: bool,
) -> super::lodfeed::StageLod {
    use super::lodfeed as lod;
    if !bindless {
        return lod::StageLod::Off { offered: false };
    }
    let offered = lod::device_offer().of(kind);
    let translated = io.lod_feed.is_some();
    let feed = if let Some(slot) = io.lod_feed {
        let feed = feed_address();
        data.resize(slot.block_dwords(data.len()), 0);
        slot.write(data, feed);
        feed
    } else {
        0
    };
    let stage = lod::StageLod::of(translated, feed, offered);
    if feed != 0 {
        for (res, r) in io.resources.iter().enumerate() {
            let Resolved::Sampler(words) = r else { continue };
            if !io.lod_forms.get(res).is_some_and(|f| f.chain) {
                continue;
            }
            if let (Some(w), Some(dst)) = (lod::sampler_words(words), data.get_mut(io.res_info + tr::RES_INFO_DWORDS as usize * res..io.res_info + tr::RES_INFO_DWORDS as usize * res + 4)) {
                dst.copy_from_slice(&w);
            }
        }
    }
    // A T# or S# a shader of the frame wrote: whether it counts is not known here.
    for g in &io.gpu_res {
        let form = io.lod_forms.get(g.res).copied().unwrap_or_default();
        match g.kind {
            resolve::Kind::Image => {
                if let Some(why) = lod::draw_gpu_resolved_image(form, translated, offered) {
                    lod::taint(why);
                }
            }
            resolve::Kind::Sampler if form.chain && translated
                && (!strict_descriptors || draw_gpu_sampler_needs_lod(io, g.res)) => lod::taint(lod::name::SSHARP_GPU_RESOLVED),
            _ => {}
        }
    }
    stage
}

/// What a V# of no records is bound to: no buffer (Vulkan robustness2 `nullDescriptor`; `DrawDevice::null_descriptors`).
fn null_buffer() -> BufRef {
    BufRef { buffer: vk::Buffer::null(), offset: 0, len: 0 }
}

/// Whether a placed range is the null descriptor of an empty V# (`null_buffer`: no buffer and no length; a range of a buffer the arena
/// gave as the null handle has its length).
fn is_null_buffer(b: &BufRef) -> bool {
    b.buffer == vk::Buffer::null() && b.len == 0
}

/// Places a buffer resource for the descriptor: the arena offset aligned down to the device's storage alignment,
/// the bias that remains, and the resource's info block in the SGPR data (as the old core fills it:
/// `[bias, stride, bound bytes, structured limit]`). Returns (buffer, offset, range).
#[allow(clippy::too_many_arguments)]
fn place_buffer(
    io: &StageIo, res: usize, size: u64, placed: BufRef, align: u64, max: u64, stride: u32, limit: u32, data: &mut [u32],
    watch: impl RangeWatch,
) -> Result<(vk::Buffer, u64, u64), &'static str> {
    super::issue::allwhy::what_if::wifrange::evaluate_range!(
        watch, "ranges.rs::storage_window", "range.storage.positive",
        "placed buffer, descriptor length, and the device's storage offset and range limits",
        place_buffer_evaluated, io, res, size, placed, align, max, stride, limit, data, watch)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) fn place_buffer_evaluated<P: rdna::seal::EvaluationPolicy>(
    io: &StageIo, res: usize, size: u64, placed: BufRef, align: u64, max: u64, stride: u32, limit: u32, data: &mut [u32],
    watch: impl RangeWatch, evaluation: &mut rdna::seal::Evaluation<'_, P>,
) -> Result<(vk::Buffer, u64, u64), &'static str> {
    // An empty range: the null descriptor (`null_buffer`) over the whole of nothing, the info block's size 0.
    if is_null_buffer(&placed) {
        let ri = io.res_info + tr::RES_INFO_DWORDS as usize * res;
        data.get_mut(ri..ri + 4).ok_or(refusal::BINDING_MISMATCH)?.copy_from_slice(&[0, stride, 0, limit]);
        return Ok((vk::Buffer::null(), 0, vk::WHOLE_SIZE));
    }
    let window = super::ranges::StorageWindowVisits::new(watch);
    let (off, range, bias) = match super::ranges::storage_window_decision(placed.offset, size, align, max, &window, evaluation) {
        Ok(window) => window,
        Err(name) => {
            window.binding_decision();
            return super::ranges::adopt_storage_window(evaluation, Err(name));
        }
    };
    let bytes = u32::try_from(size).map_err(|_| "buffer_over_shader_range")?;
    let ri = io.res_info + tr::RES_INFO_DWORDS as usize * res;
    let block = data.get_mut(ri..ri + 4).ok_or(refusal::BINDING_MISMATCH)?;
    block.copy_from_slice(&[bias, stride, bytes, limit]);
    window.binding_decision();
    super::ranges::adopt_storage_window(evaluation, Ok((placed.buffer, off, range)))
}

use super::issue::allwhy;
use super::issue::allwhy::what_if::wifrange::{Watch as RangeWatch};
use allwhy::what_if::table_readback;
use allwhy::what_if::wifdraw::{self, DecisionForm, DrawRule, Edge, TEXTURE_WRITER_TAINT, TEXTURE_WRITER_VIEW, UNKNOWN_WRITER_READ, WriterRead, Visit as DrawVisit, decide};

const UNBOUNDED_DRAW_WRITER_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifdraw", owner: "draw.rs::draw_with", check: "draw.refused_writer_unbounded_destination",
    part: "writer and affected reads",
    prerequisite: "refused-writer delta without a declared extent; every legal nonempty destination in the guest memory map",
};

struct GraphicsTableProbe {
    stage: tr::Stage,
    shader: super::compute::ReplayTableShader,
    lookups: Vec<table_readback::Lookup>,
    reads_draw_index: bool,
}

#[derive(Clone, Copy, Debug)]
pub(super) enum DrawCall {
    /// `offset`: GE_INDX_OFFSET (`index_offset_of`), added to every vertex index: Vulkan's `vertexOffset` (indexed) or `firstVertex` (not indexed).
    Direct { indexed: bool, vertices: u32, instances: u32, first: u32, offset: i32 },
    /// `vkCmdDrawMeshTasksEXT(groups, instances, 1)`: the geometry set's mesh form (`mesh_launch`).
    Mesh { groups: u32, instances: u32 },
    Indirect { indexed: bool, buffer: vk::Buffer, offset: u64, count: u32, stride: u32, count_offset: Option<u64> },
}

impl DrawCall {
    pub(super) fn arguments(self) -> table_readback::Arguments {
        use table_readback::Arguments;
        match self {
            Self::Direct { vertices, instances, .. } => Arguments::Draw { vertices, instances },
            // (A mesh draw has no table probe: `draw_checked` makes none, `record_draw` never asks.)
            Self::Mesh { groups, instances } => Arguments::Draw { vertices: groups, instances },
            Self::Indirect { buffer, offset, count, stride, count_offset, .. } =>
                Arguments::DrawIndirect { buffer, offset, max_draws: count, stride, count_offset },
        }
    }

    pub(super) fn record(self, dev: &mut dyn DrawDevice, cb: vk::CommandBuffer) {
        match self {
            Self::Mesh { groups, instances } => dev.draw_mesh(cb, groups, instances),
            // Offset 0 is the draws as they were recorded before the register was read (the same calls, nothing added).
            Self::Direct { indexed, vertices, instances, first, offset: 0 } => match (indexed, first) {
                (true, 0) => dev.draw_indexed(cb, vertices, instances),
                (true, _) => dev.draw_indexed_first(cb, vertices, instances, first),
                (false, 0) => dev.draw(cb, vertices, instances),
                (false, _) => dev.draw_first(cb, vertices, instances, first),
            },
            Self::Direct { indexed, vertices, instances, first, offset } => dev.draw_offset(cb, indexed, vertices, instances, first, offset),
            Self::Indirect { indexed, buffer, offset, count, stride, count_offset } => match (indexed, count_offset) {
                (true, None) => dev.draw_indexed_indirect(cb, buffer, offset, count, stride),
                (false, None) => dev.draw_indirect(cb, buffer, offset, count, stride),
                (true, Some(at)) => dev.draw_indexed_indirect_count(cb, buffer, offset, buffer, at, count, stride),
                (false, Some(at)) => dev.draw_indirect_count(cb, buffer, offset, buffer, at, count, stride),
            },
        }
    }
}

/// Whether an indirect draw is a line loop whose closing lines are separate records (`rdna::kernels::ARGS_CLOSE_LOOP`): the strip over each record's
/// range is the draw's own records, and each record's last and first index make one more line. Not with the primitive restart on over an indexed range:
/// the scanning form (`indexform`) closes every segment of each record's range inside the rewritten range itself.
#[inline]
fn loop_closes(issue: &Issue, regs: &Regs) -> bool {
    matches!(issue, Issue::Indirect { rewrite, .. } if !rewrite.is_some_and(|r| r.scans())) && indexform::is_line_loop(regs)
}

/// Where the closing lines' region starts in an indirect draw's ring allocation (16 bytes aligned, after the draw's own count word and records):
/// the region is a count word (16 bytes), `count` records of the indexed form, then `count` pairs of 32-bit indices (the last and the first index
/// of the record). Per draw: `count` * 28 more ring bytes and one more args job.
fn loop_close_start(count: u32, record: u64) -> u64 {
    (16 + u64::from(count) * record).next_multiple_of(16)
}

/// The bytes of the closing lines' region (`loop_close_start`).
fn loop_close_bytes(count: u32) -> u64 {
    16 + u64::from(count) * (record_bytes(true) + 8)
}

/// GE_INDX_OFFSET (uconfig 0x30928): the draw's index offset, the register's one 32-bit field `INDX_OFFSET` (31:0; AMD `gc_10_3_0_sh_mask.h`,
/// `GE_INDX_OFFSET__INDX_OFFSET_MASK` 0xFFFFFFFF), added to every vertex index before the vertex stage sees it. Vulkan's counterpart is
/// `vertexOffset` of `vkCmdDrawIndexed` ("the value added to the vertex index before indexing into the vertex buffer") for an indexed draw and
/// `firstVertex` of `vkCmdDraw` (`VertexIndex` = firstVertex + the vertex number) for a draw that is not; both are 32-bit and the sum wraps the same
/// way, so the register's bits are taken as the two's complement `i32` (`firstVertex` as the same bits). Best evidence for the auto-index form (G391):
/// Mesa's r600 driver writes the older twin `VGT_INDX_OFFSET` as the index bias of an indexed draw and as the start vertex of a draw with no index
/// buffer (`r600_draw_vbo`). Cost: one register load a draw; nothing on the device (it is an argument of the draw call).
#[inline]
fn index_offset_of(regs: &Regs) -> i32 {
    regs.get(Space::Uc, GE_INDX_OFFSET_INDEX) as i32
}

/// Whether the draw's primitive type is a rectangle list: DI_PT_2D_RECTANGLE (7) or DI_PT_RECTLIST (17) (`drawstate::primitive`). One mask and two compares.
#[inline]
fn is_rect_list(regs: &Regs) -> bool {
    matches!(regs.get(Space::Uc, 0x242) & 0x3F, 7 | 17)
}

/// The stop of a rect-list draw that comes before its form: a device without the geometry stage (`geometry`, the device's own report). The primitive
/// restart on an indexed draw is the walking index form's (`indexform`: a restart ends the rectangle), and a vertex stage that writes `Layer` or
/// `ViewportIndex` (PA_CL_VS_OUT_CNTL USE_VTX_RENDER_TARGET_INDX and USE_VTX_VIEWPORT_INDX) has them passed by the rect form (`forms::build_rect`).
fn rect_list_admitted(regs: &Regs, indexed: bool, geometry: bool) -> Result<(), &'static str> {
    // The primitive restart is the walking index form's (`indexform`, `ARGS_INDEX_WALK_RECT`) and the vertex stage's layer and viewport index are
    // passed by the rect form (`forms::build_rect`): neither stops a rectangle list any more.
    let _ = (regs, indexed);
    if !geometry {
        return Err(refusal::RECT_LIST_GEOMETRY);
    }
    Ok(())
}

/// The uconfig register index of GE_INDX_OFFSET (address 0x30928).
const GE_INDX_OFFSET_INDEX: u32 = 0x24A;


fn indexed_batch_limit(dev: &dyn DrawDevice, issue: &Issue) -> u32 {
    if matches!(issue, Issue::Indexed { ids: Some(_), .. }) { dev.caps().max_indirect_count.max(1) } else { 1 }
}

fn for_each_draw_call(issue: &Issue, instances: u32, first: u32, offset: i32, indirect: Option<(vk::Buffer, u64, u64)>,
    limit: u32, mut call: impl FnMut(DrawCall),
) {
    match *issue {
        Issue::Auto(vertices) => call(DrawCall::Direct { indexed: false, vertices, instances, first, offset }),
        Issue::Indexed { ids: Some(_), .. } => {
            let (buffer, offset, _) = indirect.expect("the indexed instance arguments were resolved");
            let stride = record_bytes(true);
            let mut done = 0u32;
            while done < instances {
                // Vulkan vkCmdDrawIndexedIndirect: drawCount is limited
                // by maxDrawIndirectCount, or one without multiDrawIndirect.
                let count = (instances - done).min(limit);
                call(DrawCall::Indirect { indexed: true, buffer, offset: offset + 16 + u64::from(done) * stride,
                    count, stride: stride as u32, count_offset: None });
                done += count;
            }
        }
        // The indices of a rewrite are its output (a closing one, the padding of a walking form); its rebase is added to the vertex offset (a 32-bit custom compare).
        Issue::Indexed { count, rewrite, .. } => call(DrawCall::Direct {
            indexed: true,
            vertices: rewrite.map_or(count, |r| r.out_elems()),
            instances,
            first,
            offset: offset.wrapping_add(rewrite.map_or(0, |r| r.vertex_offset())),
        }),
        Issue::Generated { rewrite, .. } => call(DrawCall::Direct { indexed: true, vertices: rewrite.out_elems(), instances, first, offset }),
        Issue::Indirect { indexed, count, ref count_word, .. } => {
            let (buffer, offset, _) = indirect.expect("the draw arguments were resolved");
            call(DrawCall::Indirect { indexed, buffer, offset: offset + 16, count, stride: record_bytes(indexed) as u32,
                count_offset: count_word.as_ref().map(|_| offset) });
        }
    }
}

#[cfg(test)]
pub(super) fn table_readback_fixture_calls(indexed_instances: bool, indirect: vk::Buffer) -> Vec<DrawCall> {
    let mut calls = Vec::new();
    if indexed_instances {
        let index = Place { range: GuestRange { base: 0, len: 4 },
            buf: BufRef { buffer: indirect, offset: 0, len: 4 } };
        let issue = Issue::Indexed { ty: vk::IndexType::UINT16, index, count: 1, ids: Some(index), rewrite: None };
        // A made-up device offer of one draw per call forces two batches.
        for_each_draw_call(&issue, 2, 0, 0, Some((indirect, 32, 0)), 1, |call| calls.push(call));
    } else {
        let issue = Issue::Auto(1);
        for _ in 0..2 {
            for_each_draw_call(&issue, 1, 0, 0, None, 1, |call| calls.push(call));
        }
    }
    calls
}

type GraphicsProbes<T> = [Result<Option<T>, &'static str>; 2];

struct GraphicsTableRecording {
    launches: std::vec::IntoIter<(u64, GraphicsProbes<table_readback::Ticket>)>,
    shaders: [Option<vk::ShaderEXT>; 2],
    addresses: [u64; 2],
    gate: u64,
    ring: u64,
    layout: vk::PipelineLayout,
    at: At,
    bindless: bool,
    canonical: (vk::ShaderEXT, Option<vk::ShaderEXT>),
    current: (vk::ShaderEXT, Option<vk::ShaderEXT>),
}

impl GraphicsTableRecording {
    fn record(&mut self, dev: &mut dyn DrawDevice, cb: vk::CommandBuffer, call: DrawCall, probe: &mut table_readback::Probe) {
        let (launch, tickets) = self.launches.next().expect("each prepared Vulkan draw has a ticket slot");
        let ticket = |i: usize| tickets[i].as_ref().ok().and_then(Option::as_ref);
        let shader = |i: usize| ticket(i).and(self.shaders[i]);
        let addresses = std::array::from_fn(|i| ticket(i).map_or(self.addresses[i], |ticket| ticket.graphics_address()));
        let bound = (shader(0).unwrap_or(self.canonical.0), shader(1).or(self.canonical.1));
        if bound != self.current {
            dev.bind_shaders(cb, bound.0, bound.1, vk::ShaderEXT::null());
            self.current = bound;
        }
        if self.bindless {
            dev.push_bindless_constants(cb, self.layout, [0, 0], self.at.seq as u32, self.at.queue, self.ring, self.gate, addresses);
        }
        call.record(dev, cb);
        for (stage, ticket) in [tr::Stage::Vertex, tr::Stage::Fragment].into_iter().zip(tickets) {
            match ticket {
                Ok(Some(ticket)) => probe.queue(ticket),
                Err(reason) => probe.queue_unavailable(self.at, launch, stage, call.arguments(), reason),
                Ok(None) => {}
            }
        }
    }
}

fn graphics_table_probes(
    key: &GraphicsKey, pair: &StagePair, program: &GraphicsProgram,
    store: &dyn super::issue::seam::ShaderStore, scope: &mut allwhy::what_if::Scope, multi_record: bool,
) -> Option<GraphicsProbes<GraphicsTableProbe>> {
    use tr::{TableProbeDrawIndex as Index, TABLE_PROBE_VARYING_CONFLICT};
    let stages = [
        (tr::Stage::Vertex, Some(&pair.vertex), Some(program.vertex)),
        (tr::Stage::Fragment, pair.pixel.as_ref(), pair.bound_pixel(program)),
    ];
    let wanted = stages.map(|(_, io, _)| {
        io.is_some_and(|io| io.table_layouts.iter().any(Option::is_some))
    });
    if !wanted[0] && !wanted[1] { return None; }

    let mut stage_probe = |i: usize, index: Index| -> Result<Option<GraphicsTableProbe>, &'static str> {
        let carrier = i == 0 && matches!(index, Index::Varying(_));
        if !wanted[i] && !carrier { return Ok(None); }
        if !program.bindless { return Err("table_probe_layout_unavailable"); }
        let (stage, io, shader) = stages[i];
        let io = io.ok_or("table_probe_graphics_code_unavailable")?;
        let shader = shader.ok_or("table_probe_graphics_code_unavailable")?;
        let shader = scope.shader_probe.graphics_shader(shader, index, || {
            let code = io.fetch.src.as_deref().ok_or("table_probe_graphics_code_unavailable")?;
            store.what_if_graphics_table_shader(key, program, stage, code, io.form.as_ref(), index)
        })?;
        if wanted[i] && shader.sites.is_empty() {
            return Err("table_probe_shader_sites_unavailable");
        }
        Ok(Some(GraphicsTableProbe {
            stage, shader, lookups: Vec::new(), reads_draw_index: i == 1 && matches!(index, Index::Varying(_)),
        }))
    };
    if multi_record && wanted[1] {
        let limits = &crate::gpu::vk::ctx().limits;
        // Vulkan Shader Interfaces: a Location must be below the respective
        // component limit divided by four. Prefer a lower unoccupied location.
        let locations = limits.max_vertex_output_components.min(limits.max_fragment_input_components) / 4;
        let mut refusal = "table_probe_draw_index_varying_unavailable";
        for location in 0..locations {
            let index = Index::Varying(location);
            let result = stage_probe(0, index).and_then(|vertex| Ok([vertex, stage_probe(1, index)?]));
            match result {
                Ok(probes) => return Some(probes.map(Ok)),
                Err(TABLE_PROBE_VARYING_CONFLICT) => {}
                Err(name) => {
                    refusal = name;
                    break;
                }
            }
        }
        return Some([stage_probe(0, Index::Vertex), Err(refusal)]);
    }

    let index = if multi_record { Index::Vertex } else { Index::Single };
    Some([stage_probe(0, index), stage_probe(1, index)])
}

#[inline]
fn refused_writer_destination<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, unknown: Option<&'static str>,
) -> Option<&'static str> {
    match unknown {
        unknown @ Some(_) => rdna::decide!(P, evaluation, "draw.refused_writer_unbounded_destination.unknown", unknown),
        None => rdna::decide!(P, evaluation, "draw.refused_writer_unbounded_destination.bounded", None),
    }
}

#[inline]
fn apply_refused_writer_destination<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>,
    book: &mut super::issue::seam::UnrunBook<'_>, unknown: Option<&'static str>, bounded: bool,
) -> Option<&'static str> {
    let unknown = refused_writer_destination(evaluation, unknown);
    if let Some(why) = unknown {
        book.raise_with(why, bounded);
    }
    rdna::consume_decision!(P, evaluation, "draw.refused_writer_unbounded_destination.consume", unknown)
}

#[inline]
fn note_writer_coverage<const REPORT: bool>(
    book: &mut super::issue::seam::UnrunBook<'_>, unknown: Option<&'static str>, bounded: bool, visit: Option<&mut DrawVisit<'_>>,
) {
    if REPORT && let Some(visit) = visit {
        let unknown = if let Some(mut evaluation) = visit.evaluation(
            UNBOUNDED_DRAW_WRITER_ROW, "refused_draw", "writer_extent_known_or_unknown",
            rdna::seal::Provenance::Varied {
                domain: "refused-draw destinations with proved bounds or no proved bounds",
                representative: "writer_extent_known_or_unknown",
                preserved: "the actual refused draw and its ordered reader prefix",
            }, 0, "draw_writer_coverage",
        ) {
            apply_refused_writer_destination(&mut evaluation, book, unknown, bounded)
        } else {
            apply_refused_writer_destination(&mut rdna::seal::Evaluation::off(), book, unknown, bounded)
        };
        visit.writer_coverage(survey::REFUSED_WRITERS, unknown);
        return;
    }
    apply_refused_writer_destination(&mut rdna::seal::Evaluation::off(), book, unknown, bounded);
}

fn distinct_resolve_images<const REPORT: bool>(source: vk::Image, dest: vk::Image, visit: Option<&mut DrawVisit<'_>>) -> bool {
    let mut visit = visit;
    let distinct = if REPORT && let Some(mut evaluation) = visit.as_deref_mut().and_then(resolve_identity_evaluation) {
        use_distinct_resolve_images(&mut evaluation, source, dest)
    } else {
        use_distinct_resolve_images(&mut rdna::seal::Evaluation::off(), source, dest)
    };
    if REPORT && let Some(visit) = visit {
        visit.check(survey::RESOLVE_ALIAS, 0, allwhy::what_if::Outcome::Exact(distinct), None);
    }
    distinct
}

#[inline]
fn resolve_image_identity<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, source: vk::Image, destination: vk::Image,
) -> bool {
    // VkImageCreateInfo::samples specifies the "number of samples per texel".
    // resolve_cb only reaches this after decode_resolve and both native binds.
    // Decode requires different sample counts. materialize_target matches them
    // in Family for a held allocation and supplies them to image creation for a
    // new one. Vulkan Fundamentals, Object Model: an enabled privateData
    // feature guarantees a handle that is "unique among objects created on
    // that device". The required Vulkan 1.3 feature is enabled at device creation.
    // A same-handle input still takes the native refusal.
    if source == destination {
        false
    } else {
        rdna::decide!(P, evaluation, "draw.resolve.distinct_images.distinct", true)
    }
}

#[inline]
fn use_distinct_resolve_images<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, source: vk::Image, destination: vk::Image,
) -> bool {
    let distinct = resolve_image_identity(evaluation, source, destination);
    rdna::consume_decision!(P, evaluation, "draw.resolve.distinct_images.consume", distinct)
}

const RESOLVE_IDENTITY_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifdraw", owner: "draw.rs::resolve_cb", check: "draw.resolve.distinct_images",
    part: "predicate part", prerequisite: "source and destination identities",
};

fn resolve_identity_evaluation<'a>(visit: &'a mut DrawVisit<'_>) -> Option<rdna::seal::Evaluation<'a, rdna::seal::On>> {
    visit.evaluation(RESOLVE_IDENTITY_ROW, "observed", "bound_resolve_images", rdna::seal::Provenance::Exact {
        facts: "native image identities of the bound multisample and single-sample attachments",
    }, 0, "fixed_color_resolve")
}

const DRAW_GEOMETRY_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifdraw", owner: "draw.rs::run", check: "draw.packet.geometry_planned",
    part: "predicate part", prerequisite: "admitted packet and original draws",
};

#[inline]
fn planned_draw_geometry<const REPORT: bool>(planned: Option<Issue>, opcode: u32, visit: Option<&mut DrawVisit<'_>>) -> Option<Issue> {
    if REPORT && let Some(visit) = visit {
        let form = packet_form(opcode).expect("admitted draw packet has a form");
        let planned = if let Some(mut evaluation) = visit.evaluation(DRAW_GEOMETRY_ROW, "admitted_packet", form,
            rdna::seal::Provenance::Varied {
                domain: "admitted draw packets with an issued geometry plan or an empty draw count",
                representative: form,
                preserved: "the packet layout and the checks that precede geometry admission",
            }, 0, "draw_packet")
        {
            adopt_draw_geometry(&mut evaluation, planned)
        } else {
            adopt_draw_geometry(&mut rdna::seal::Evaluation::off(), planned)
        };
        visit.check(survey::ISSUE_PLANNED, 0, allwhy::what_if::Outcome::Selector {
            taken: planned.is_some(), route: "issue_has_geometry",
        }, None);
        return planned;
    }
    adopt_draw_geometry(&mut rdna::seal::Evaluation::off(), planned)
}

#[inline]
fn draw_geometry_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, planned: Option<Issue>,
) -> Option<Issue> {
    match planned {
        planned @ Some(_) => rdna::decide!(P, evaluation, "draw.packet.geometry_planned.issue", planned),
        None => rdna::decide!(P, evaluation, "draw.packet.geometry_planned.empty", None),
    }
}

#[inline]
fn adopt_draw_geometry<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, planned: Option<Issue>,
) -> Option<Issue> {
    let selected = draw_geometry_predicate(evaluation, planned);
    rdna::consume_decision!(P, evaluation, "draw.packet.geometry_planned.consume", selected)
}

type ColorBinding = (Surface, Option<super::images::ColorClearJob>);
type DepthBinding = (Surface, Option<super::images::DepthClearJob>);

fn bind_draw_color<const REPORT: bool>(cx: &mut Ctx<'_>, regs: &Regs, slot: u32,
    begin: Option<(super::images::CoverRect, u32)>, visit: Option<&mut DrawVisit<'_>>,
) -> Result<ColorBinding, &'static str> {
    if REPORT && let Some(visit) = visit {
        return cx.images.color_pass_target_what_if(&mut cx.io, regs, slot, begin, visit);
    }
    cx.images.color_pass_target(&mut cx.io, regs, slot, begin)
}

fn bind_resolve_destination<const REPORT: bool>(cx: &mut Ctx<'_>, regs: &Regs, visit: Option<&mut DrawVisit<'_>>) -> Result<Surface, &'static str> {
    if REPORT && let Some(visit) = visit {
        return cx.images.color_target_what_if(&mut cx.io, regs, 1, visit);
    }
    cx.images.color_target(&mut cx.io, regs, 1)
}

fn bind_draw_depth<const REPORT: bool>(cx: &mut Ctx<'_>, regs: &Regs, pattern: Option<(super::issue::barrier::Held, bool)>,
    defer: bool, visit: Option<&mut DrawVisit<'_>>,
) -> Result<DepthBinding, &'static str> {
    if REPORT && let Some(visit) = visit {
        return cx.images.depth_target_draw_what_if(&mut cx.io, regs, pattern, defer, visit);
    }
    cx.images.depth_target_draw(&mut cx.io, regs, pattern, defer)
}

const TARGET_NATIVE_BIND_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifdraw", owner: "draw.rs::prepare_group", check: "draw.target.native_binding",
    part: "slot or 8", prerequisite: "actual colour or depth bind result",
};
const NATIVE_BIND_SLOTS: [&str; 9] = [
    "color_slot0", "color_slot1", "color_slot2", "color_slot3",
    "color_slot4", "color_slot5", "color_slot6", "color_slot7", "depth",
];

fn native_attachment_evaluation<'a>(visit: &'a mut DrawVisit<'_>, slot: u8) -> Option<rdna::seal::Evaluation<'a, rdna::seal::On>> {
    let offer = crate::gpu::offer_modes::current().digest_bits();
    visit.evaluation(TARGET_NATIVE_BIND_ROW, "actual_bind", NATIVE_BIND_SLOTS[slot as usize],
        rdna::seal::Provenance::Device { offer, observation: "result of binding the selected attachment on the Vulkan device" },
        offer, "prepare_draw_group")
}

#[inline]
fn color_attachment_binding<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, bound: Result<ColorBinding, &'static str>,
    colors: &mut Vec<Option<Surface>>, clear: &mut Option<super::images::ColorClearJob>,
) -> Result<(), &'static str> {
    match bound {
        Ok((surface, job)) => {
            *clear = job;
            colors.push(Some(surface));
            rdna::decide!(P, evaluation, "draw.target.native_binding.color_bound", Ok(()))
        }
        Err(why) => rdna::decide!(P, evaluation, "draw.target.native_binding.color_refused", Err(why)),
    }
}

#[inline]
fn adopt_color_attachment<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, bound: Result<ColorBinding, &'static str>,
    colors: &mut Vec<Option<Surface>>, clear: &mut Option<super::images::ColorClearJob>,
) -> Result<(), &'static str> {
    let attachment = color_attachment_binding(evaluation, bound, colors, clear);
    rdna::consume_decision!(P, evaluation, "draw.target.native_binding.color_adoption", attachment)
}

type BoundDepthAttachment = (Option<Surface>, Option<super::images::DepthClearJob>);

#[inline]
fn depth_attachment_binding<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, bound: Result<DepthBinding, &'static str>,
) -> Result<BoundDepthAttachment, &'static str> {
    match bound {
        Ok((surface, clear)) => rdna::decide!(P, evaluation, "draw.target.native_binding.depth_bound", Ok((Some(surface), clear))),
        Err(why) => rdna::decide!(P, evaluation, "draw.target.native_binding.depth_refused", Err(why)),
    }
}

#[inline]
fn adopt_depth_attachment<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, bound: Result<DepthBinding, &'static str>,
) -> Result<BoundDepthAttachment, &'static str> {
    let attachment = depth_attachment_binding(evaluation, bound);
    rdna::consume_decision!(P, evaluation, "draw.target.native_binding.depth_adoption", attachment)
}

#[inline]
fn admit_color_attachment<const REPORT: bool>(
    bound: Result<ColorBinding, &'static str>, slot: u8, base: Option<u64>,
    colors: &mut Vec<Option<Surface>>, clear: &mut Option<super::images::ColorClearJob>, visit: Option<&mut DrawVisit<'_>>,
) -> Result<(), &'static str> {
    if REPORT && let Some(visit) = visit {
        visit.result(survey::TARGET_NATIVE_BIND, slot, &bound, base);
        if let Some(mut evaluation) = native_attachment_evaluation(visit, slot) {
            return adopt_color_attachment(&mut evaluation, bound, colors, clear);
        }
    }
    adopt_color_attachment(&mut rdna::seal::Evaluation::off(), bound, colors, clear)
}

#[inline]
fn admit_depth_attachment<const REPORT: bool>(
    bound: Result<DepthBinding, &'static str>, base: u64, visit: Option<&mut DrawVisit<'_>>,
) -> Result<BoundDepthAttachment, &'static str> {
    if REPORT && let Some(visit) = visit {
        visit.result(survey::TARGET_NATIVE_BIND, 8, &bound, Some(base));
        if let Some(mut evaluation) = native_attachment_evaluation(visit, 8) {
            return adopt_depth_attachment(&mut evaluation, bound);
        }
    }
    adopt_depth_attachment(&mut rdna::seal::Evaluation::off(), bound)
}

#[inline]
fn admit_resolve_views<const REPORT: bool>(
    source: Result<ColorBinding, &'static str>, destination: Result<Surface, &'static str>, mut visit: Option<&mut DrawVisit<'_>>,
) -> Result<(ColorBinding, Surface), &'static str> {
    if REPORT && let Some(visit) = &mut visit {
        visit.result(survey::RESOLVE_VIEW, 0, &source, None);
    }
    if REPORT && source.is_ok() && let Some(visit) = &mut visit {
        visit.result(survey::RESOLVE_VIEW, 1, &destination, None);
    }
    if REPORT && let Some(mut evaluation) = visit.and_then(resolve_view_evaluation) {
        adopt_resolve_views(&mut evaluation, source, destination)
    } else {
        adopt_resolve_views(&mut rdna::seal::Evaluation::off(), source, destination)
    }
}

#[inline]
fn resolve_view_pair<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>,
    source: Result<ColorBinding, &'static str>, destination: Result<Surface, &'static str>,
) -> Result<(ColorBinding, Surface), &'static str> {
    let source = match source {
        Ok(source) => source,
        Err(why) => return rdna::decide!(P, evaluation, "draw.resolve.target_view.source_refused", Err(why)),
    };
    match destination {
        Ok(destination) => rdna::decide!(P, evaluation, "draw.resolve.target_view.bound", Ok((source, destination))),
        Err(why) => rdna::decide!(P, evaluation, "draw.resolve.target_view.destination_refused", Err(why)),
    }
}

#[inline]
fn adopt_resolve_views<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>,
    source: Result<ColorBinding, &'static str>, destination: Result<Surface, &'static str>,
) -> Result<(ColorBinding, Surface), &'static str> {
    let pair = resolve_view_pair(evaluation, source, destination);
    rdna::consume_decision!(P, evaluation, "draw.resolve.target_view.consume", pair)
}

/// A refused resolve view stops `resolve_cb` before its image uses, command
/// buffer and begin pass run, so their results exist nowhere for this command.
pub(crate) const RESOLVE_UNREACHED_AFTER_VIEWS: allwhy::what_if::wifdraw::AbsentOperand =
    allwhy::what_if::wifdraw::AbsentOperand {
        row: rdna::seal::RowKey { family: "wifdraw", owner: "draw.rs::resolve_cb",
            check: "draw.resolve.unreached_environment", part: "missing input",
            prerequisite: "actual image-use, command-buffer or begin-pass result absent; known geometry and device extent are evaluated independently" },
        class: "after_view_stop",
        operand: "resolve image-use, command-buffer and begin-pass results",
        stop: "draw.resolve.target_view",
    };

fn resolve_view_evaluation<'a>(visit: &'a mut DrawVisit<'_>) -> Option<rdna::seal::Evaluation<'a, rdna::seal::On>> {
    let row = rdna::seal::RowKey { family: "wifdraw", owner: "draw.rs::resolve_cb",
        check: "draw.resolve.target_view", part: "predicate part",
        prerequisite: "CB resolve and actual view-bind attempt" };
    let unreached = visit.absent_input(RESOLVE_UNREACHED_AFTER_VIEWS, "fixed_color_resolve");
    let evaluation = visit.evaluation(row, "observed", "resolve_view_pair", rdna::seal::Provenance::Exact {
        facts: "ordered native resolve source and destination attachment binding results",
    }, 0, "fixed_color_resolve")?;
    Some(evaluation.with_related_inputs(unreached.into_iter().collect()))
}

const RESOLVE_LOAD_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifdraw", owner: "draw.rs::resolve_cb", check: "draw.resolve.source_load_plan",
    part: "occurrence", prerequisite: "distinct bound source and destination",
};

#[derive(Clone, Copy)]
struct DistinctResolveSource(color_pass::Read);

#[inline]
fn distinct_resolve_source<const REPORT: bool>(
    source: color_pass::Read, destination: Surface, visit: Option<&mut DrawVisit<'_>>,
) -> Option<DistinctResolveSource> {
    distinct_resolve_images::<REPORT>(source.surface.image, destination.image, visit)
        .then_some(DistinctResolveSource(source))
}

fn resolve_source_load<const REPORT: bool>(
    cx: &mut Ctx<'_>, named: &mut BTreeSet<(u64, String)>, source: DistinctResolveSource,
    clear: Option<[u32; 4]>, area: super::images::CoverRect, evidence: Option<&mut allwhy::Evidence>, mut visit: Option<&mut DrawVisit<'_>>,
) -> Result<color_pass::Plan, &'static str> {
    let run_all = REPORT && cx.unrun.run_all();
    let plan = color_pass::Plan::open_with_load_check::<REPORT>(
        cx, named, &[Some(source.0)], &[clear], area, area, evidence, visit.as_deref_mut(),
        |clear, unknown, holes, slot, base, writer, visit| resolve_load_check::<REPORT>(run_all, clear, unknown, holes, slot, base, writer, visit),
    );
    if REPORT && let Some(visit) = visit {
        if plan.as_ref().is_ok_and(|plan| plan.colors[0].is_some_and(|(_, load)| load == ColorLoad::Diagnostic)) {
            visit.named(survey::RESOLVE_SOURCE_LOAD, 0, allwhy::what_if::Outcome::DrawTainted {
                pass: true, evidence: "diagnostic_color_load",
            }, None, refusal::COLOR_LOAD_UNPROVEN);
        } else {
            visit.result(survey::RESOLVE_SOURCE_LOAD, 0, &plan, None);
        }
    }
    plan
}

#[inline]
fn resolve_load_check<const REPORT: bool>(
    run_all: bool, clear: bool, unknown: bool, holes: &[Hole], slot: u8, base: u64,
    writer: Option<&color_pass::AttachmentRead>, mut visit: Option<&mut DrawVisit<'_>>,
) -> bool {
    use rdna::seal::Provenance;
    // The source's cells have one known producer in the executed-write log: the T input of the same decision.
    let ordered = if REPORT && run_all && let Some(visit) = visit.as_deref_mut()
        && let Some(mut evaluation) = color_pass::attachment_evaluation(visit, RESOLVE_LOAD_ROW, writer, slot, base, "fixed_color_resolve")
    {
        Some(color_pass::adopt_resolve_load(&mut evaluation, clear, unknown, holes))
    } else {
        None
    };
    let diagnostic = if let Some(diagnostic) = ordered {
        diagnostic
    } else if REPORT && run_all && let Some(visit) = visit.as_deref_mut() {
        // DistinctResolveSource admitted this slot. Classify the clear job and
        // incoming coverage facts before the shared load predicate reads them.
        let (scenario, class, provenance) = match (clear, unknown, holes) {
            (true, _, _) => ("run_all_bound_views", "game_clear",
                Provenance::Exact { facts: "distinct bound images and an ordered source clear job" }),
            (false, false, []) => ("run_all_bound_views", "load",
                Provenance::Exact { facts: "distinct bound images and proved current LOAD coverage" }),
            (false, _, _) => ("diagnostic_source_contents", "diagnostic_clear", Provenance::Premise {
                missing: "proved source contents for LOAD; replay permits a diagnostic clear",
                preserved: "distinct bound source and destination, decoded render area and layer",
            }),
        };
        if let Some(mut evaluation) = visit.evaluation(RESOLVE_LOAD_ROW, scenario, class, provenance, 0, "fixed_color_resolve") {
            color_pass::adopt_resolve_load(&mut evaluation, clear, unknown, holes)
        } else {
            color_pass::adopt_resolve_load(&mut rdna::seal::Evaluation::off(), clear, unknown, holes)
        }
    } else {
        color_pass::adopt_resolve_load(&mut rdna::seal::Evaluation::off(), clear, unknown, holes)
    };
    if REPORT && let Some(visit) = visit {
        color_pass::report_diagnostic_load(visit, slot, base, diagnostic);
    }
    diagnostic
}

#[inline]
fn end_recording_result<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, result: Result<(), vk::Result>,
) -> Result<(), &'static str> {
    // vkCmdBeginRendering returns void. vkEndCommandBuffer reports recording
    // errors with "an unsuccessful return code returned by vkEndCommandBuffer".
    match result {
        Ok(()) => rdna::decide!(P, evaluation, "draw.recording.end.success", Ok(())),
        Err(error) => {
            crate::error!("native issue: vkEndCommandBuffer: {error}");
            rdna::decide!(P, evaluation, "draw.recording.end.failed", Err("vk_end_failed"))
        }
    }
}

#[inline]
pub(super) fn adopt_end_recording_result<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, result: Result<(), vk::Result>,
) -> Result<(), &'static str> {
    let ended = end_recording_result(evaluation, result);
    rdna::consume_decision!(P, evaluation, "draw.recording.end.consume", ended)
}

#[inline]
fn queue_submit_result<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, result: Result<(), vk::Result>,
    report_lost: impl FnOnce(&str) -> bool,
) -> Result<(), &'static str> {
    // vkQueueSubmit2 is a "queue submission command, with each batch defined
    // by an element of pSubmits". Its VkResult has batch scope.
    match result {
        Ok(()) => rdna::decide!(P, evaluation, "draw.recording.submit.success", Ok(())),
        Err(error) => {
            crate::error!("native issue: submit: vkQueueSubmit2: {error}");
            let stop = super::issue::barrier::submit_stop(error, report_lost);
            rdna::decide!(P, evaluation, "draw.recording.submit.failed", Err(stop))
        }
    }
}

#[inline]
pub(super) fn adopt_queue_submit_result<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, result: Result<(), vk::Result>,
    report_lost: impl FnOnce(&str) -> bool,
) -> Result<(), &'static str> {
    let submitted = queue_submit_result(evaluation, result, report_lost);
    rdna::consume_decision!(P, evaluation, "draw.recording.submit.consume", submitted)
}

fn resolve_image_uses<const REPORT: bool>(recorder: &mut dyn Recorder, uses: [ImageUse; 2], visit: Option<&mut DrawVisit<'_>>) -> Result<(), &'static str> {
    let mut visit = visit;
    let result = if REPORT && let Some(mut evaluation) = visit.as_deref_mut()
        .and_then(|visit| resolve_recording_evaluation(visit, "image_uses"))
    {
        adopt_resolve_image_uses(&mut evaluation, recorder, uses)
    } else {
        adopt_resolve_image_uses(&mut rdna::seal::Evaluation::off(), recorder, uses)
    };
    if REPORT && let Some(visit) = visit {
        visit.result(survey::RESOLVE_RECORDING, 0, &result, None);
    }
    result
}

#[inline]
fn record_resolve_image_uses<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, recorder: &mut dyn Recorder, uses: [ImageUse; 2],
) -> Result<(), &'static str> {
    recorder.image_uses(&uses);
    match recorder.failed() {
        Some(why) => Err(why),
        None => rdna::decide!(P, evaluation, "draw.resolve.image_uses.recorded", Ok(())),
    }
}

#[inline]
fn adopt_resolve_image_uses<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, recorder: &mut dyn Recorder, uses: [ImageUse; 2],
) -> Result<(), &'static str> {
    let result = record_resolve_image_uses(evaluation, recorder, uses);
    rdna::consume_decision!(P, evaluation, "draw.resolve.image_uses.consume", result)
}

fn resolve_recording_cmd<const REPORT: bool>(recorder: &mut dyn Recorder, visit: Option<&mut DrawVisit<'_>>) -> Result<vk::CommandBuffer, &'static str> {
    let mut visit = visit;
    let result = if REPORT && let Some(mut evaluation) = visit.as_deref_mut()
        .and_then(|visit| resolve_recording_evaluation(visit, "command_buffer"))
    {
        adopt_resolve_cmd(&mut evaluation, recorder)
    } else {
        adopt_resolve_cmd(&mut rdna::seal::Evaluation::off(), recorder)
    };
    if REPORT && let Some(visit) = visit {
        visit.result(survey::RESOLVE_RECORDING, 1, &result, None);
    }
    result
}

#[inline]
fn resolve_cmd<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, recorder: &mut dyn Recorder,
) -> Result<vk::CommandBuffer, &'static str> {
    let cb = recorder.cmd();
    if let Some(why) = recorder.failed() {
        return Err(why);
    }
    if cb == vk::CommandBuffer::null() {
        return Err(refusal::DRAW_NO_COMMAND_BUFFER);
    }
    rdna::decide!(P, evaluation, "draw.resolve.command_buffer.available", Ok(cb))
}

#[inline]
fn adopt_resolve_cmd<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, recorder: &mut dyn Recorder,
) -> Result<vk::CommandBuffer, &'static str> {
    let result = resolve_cmd(evaluation, recorder);
    rdna::consume_decision!(P, evaluation, "draw.resolve.command_buffer.consume", result)
}

fn begin_resolve_pass<const REPORT: bool>(
    images: &mut dyn ImageStore, loads: &[Option<color_pass::Read>], area: super::images::CoverRect,
    clears: &[super::images::ColorClearJob], begin: &mut dyn FnMut(DepthLoad), visit: Option<&mut DrawVisit<'_>>,
) -> Result<DepthLoad, &'static str> {
    let mut visit = visit;
    let start = || images.begin_color_pass(loads, area, clears, None, begin);
    let result = if REPORT && let Some(mut evaluation) = visit.as_deref_mut()
        .and_then(|visit| resolve_recording_evaluation(visit, "begin_pass"))
    {
        adopt_resolve_begin(&mut evaluation, start)
    } else {
        adopt_resolve_begin(&mut rdna::seal::Evaluation::off(), start)
    };
    if REPORT && let Some(visit) = visit {
        visit.result(survey::RESOLVE_RECORDING, 2, &result, None);
    }
    result
}

#[inline]
fn resolve_begin<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, start: impl FnOnce() -> Result<DepthLoad, &'static str>,
) -> Result<DepthLoad, &'static str> {
    match start() {
        result @ Ok(_) => rdna::decide!(P, evaluation, "draw.resolve.begin_pass.begun", result),
        result @ Err(_) => rdna::decide!(P, evaluation, "draw.resolve.begin_pass.refused", result),
    }
}

#[inline]
fn adopt_resolve_begin<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, start: impl FnOnce() -> Result<DepthLoad, &'static str>,
) -> Result<DepthLoad, &'static str> {
    let result = resolve_begin(evaluation, start);
    rdna::consume_decision!(P, evaluation, "draw.resolve.begin_pass.consume", result)
}

fn resolve_recording_evaluation<'a>(
    visit: &'a mut DrawVisit<'_>, class: &'static str,
) -> Option<rdna::seal::Evaluation<'a, rdna::seal::On>> {
    let row = rdna::seal::RowKey { family: "wifdraw", owner: "draw.rs::resolve_cb",
        check: "draw.resolve.recording", part: "route/occurrence",
        prerequisite: "resolve source load and distinct bound images; image uses, command buffer, rendering begin" };
    visit.evaluation(row, "observed", class, rdna::seal::Provenance::Exact {
        facts: "native fixed color resolve recorder result at this step",
    }, 0, class)
}


fn draw_start_evaluation<'a>(visit: &'a mut DrawVisit<'_>) -> Option<rdna::seal::Evaluation<'a, rdna::seal::On>> {
    let row = rdna::seal::RowKey { family: "wifdraw", owner: "draw.rs::run",
        check: "draw.recorder.start", part: "predicate part", prerequisite: "actual recorder draw start" };
    visit.evaluation(row, "observed", "draw_start", rdna::seal::Provenance::Exact {
        facts: "actual recorder draw start",
    }, 0, "draw_start")
}

#[inline]
fn draw_start_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, start: impl FnOnce() -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    match start() {
        value @ Ok(()) => rdna::decide!(P, evaluation, "draw.recorder.start.yes", value),
        Err(why) => Err(why),
    }
}

#[inline]
fn admit_draw_start<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, start: impl FnOnce() -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    let decision = draw_start_predicate(evaluation, start);
    rdna::consume_decision!(P, evaluation, "draw.recorder.start.consume", decision)
}

fn draw_stage_evaluation<'a>(visit: &'a mut DrawVisit<'_>) -> Option<rdna::seal::Evaluation<'a, rdna::seal::On>> {
    let row = rdna::seal::RowKey { family: "wifdraw", owner: "draw.rs::run",
        check: "draw.stage.prepared", part: "predicate part", prerequisite: "nonzero work reaching stage preparation" };
    visit.evaluation(row, "observed", "draw_stage", rdna::seal::Provenance::Exact {
        facts: "nonzero work reaching stage preparation",
    }, 0, "draw_stage")
}

#[inline]
fn draw_stage_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, stages: Result<StagePair, &'static str>,
) -> Result<StagePair, &'static str> {
    match stages {
        value @ Ok(_) => rdna::decide!(P, evaluation, "draw.stage.prepared.yes", value),
        value @ Err(_) => rdna::decide!(P, evaluation, "draw.stage.prepared.no", value),
    }
}

#[inline]
fn admit_draw_stage<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, stages: Result<StagePair, &'static str>,
) -> Result<StagePair, &'static str> {
    let decision = draw_stage_predicate(evaluation, stages);
    rdna::consume_decision!(P, evaluation, "draw.stage.prepared.consume", decision)
}

fn inert_registers_evaluation<'a>(visit: &'a mut DrawVisit<'_>) -> Option<rdna::seal::Evaluation<'a, rdna::seal::On>> {
    let row = rdna::seal::RowKey { family: "wifdraw", owner: "draw.rs::run",
        check: "draw.inert_registers", part: "occurrence", prerequisite: "stage preparation refused" };
    visit.evaluation(row, "observed", "inert_registers", rdna::seal::Provenance::Exact {
        facts: "stage preparation refused",
    }, 0, "inert_registers")
}

#[inline]
fn inert_registers_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, regs: &Regs,
) -> bool {
    if inert_regs(regs) {
        rdna::decide!(P, evaluation, "draw.inert_registers.yes", true)
    } else {
        rdna::decide!(P, evaluation, "draw.inert_registers.no", false)
    }
}

#[inline]
fn admit_inert_registers<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, regs: &Regs,
) -> bool {
    let decision = inert_registers_predicate(evaluation, regs);
    rdna::consume_decision!(P, evaluation, "draw.inert_registers.consume", decision)
}

fn inert_depth_evaluation<'a>(visit: &'a mut DrawVisit<'_>) -> Option<rdna::seal::Evaluation<'a, rdna::seal::On>> {
    let row = rdna::seal::RowKey { family: "wifdraw", owner: "draw.rs::plan_inert_depth",
        check: "draw.inert_depth_setup", part: "0", prerequisite: "inert draw selects setup for bound depth with no held plan" };
    visit.evaluation(row, "observed", "inert_depth", rdna::seal::Provenance::Exact {
        facts: "inert draw selects setup for bound depth with no held plan",
    }, 0, "inert_depth")
}

#[inline]
fn inert_depth_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, bound: bool, planned: impl FnOnce() -> bool,
) -> bool {
    if bound && !planned() {
        rdna::decide!(P, evaluation, "draw.inert_depth_setup.yes", true)
    } else {
        rdna::decide!(P, evaluation, "draw.inert_depth_setup.no", false)
    }
}

#[inline]
fn select_inert_depth<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, bound: bool, planned: impl FnOnce() -> bool,
) -> bool {
    let decision = inert_depth_predicate(evaluation, bound, planned);
    rdna::consume_decision!(P, evaluation, "draw.inert_depth_setup.consume", decision)
}

fn inert_code_evaluation<'a>(visit: &'a mut DrawVisit<'_>) -> Option<rdna::seal::Evaluation<'a, rdna::seal::On>> {
    let row = rdna::seal::RowKey { family: "wifdraw", owner: "draw.rs::run",
        check: "draw.inert_stage_code", part: "route/occurrence",
        prerequisite: "stage preparation refused; inert registers; actual code store scan" };
    visit.evaluation(row, "code_without_stage_resources", "native_code_store_scan", rdna::seal::Provenance::Premise {
        missing: "prepared stage descriptor and resource contract",
        preserved: "actual complete decoded code and inert register proof",
    }, 0, "inert_stage_code")
}

/// The missing-input row of the code-only route: its stop is `draw.inert_stage_code`, whose failing arm a stage
/// program the arena could not supply takes.
pub(crate) const INERT_CODE_MISSING_PROGRAM_ROW: rdna::seal::RowKey<'static> = rdna::seal::RowKey {
    family: "wifdraw", owner: "draw.rs::run", check: "draw.inert_stage_code_missing_program", part: "missing input",
    prerequisite: "game program bytes or program address absent; no closed instruction set to analyze",
};
pub(crate) const INERT_CODE_STOP: &str = "draw.inert_stage_code";

/// The class and operand name of a missing program, by stage (the two programs `Stages::code_only` reads).
pub(crate) fn missing_program_operand(stage: ProgramStage) -> (&'static str, &'static str) {
    match stage {
        ProgramStage::Vertex => ("vertex_program", "vertex (NGG) stage program bytes at SPI_SHADER_PGM_LO_ES/HI_ES"),
        ProgramStage::Pixel => ("pixel_program", "pixel stage program bytes at SPI_SHADER_PGM_LO_PS/HI_PS"),
    }
}

/// The absent input the code-only stop carries: the missing program's operand and range, before the stop decides.
pub(crate) fn missing_program_input(program: MissingProgram) -> (&'static str, rdna::seal::Provenance) {
    let (class, operand) = missing_program_operand(program.stage);
    (class, rdna::seal::Provenance::Absent {
        operand, stop: INERT_CODE_STOP, bytes: Some(program.base..program.base + program.len),
    })
}

fn missing_program_evaluation<'a>(visit: &'a mut DrawVisit<'_>, program: MissingProgram) -> Option<rdna::seal::Evaluation<'a, rdna::seal::On>> {
    let (class, provenance) = missing_program_input(program);
    visit.evaluation(INERT_CODE_MISSING_PROGRAM_ROW, allwhy::what_if::wifdraw::AbsentOperand::SCENARIO, class,
        provenance, 0, "inert_stage_code")
}

/// The code-only route: a draw whose stages' code stores nothing is inert. A program the arena could not supply has
/// no instruction set to scan: the route stops on its failing arm, as it does for code that stores.
#[inline]
fn inert_code_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, code: Result<&[CodeStore], MissingProgram>,
) -> bool {
    match code {
        Ok(stores) if stores.is_empty() => rdna::decide!(P, evaluation, "draw.inert_stage_code.no_stores", true),
        Ok(_) => rdna::decide!(P, evaluation, "draw.inert_stage_code.stores", false),
        Err(_) => rdna::decide!(P, evaluation, "draw.inert_stage_code.program_absent", false),
    }
}

#[inline]
fn use_inert_code<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, code: Result<&[CodeStore], MissingProgram>,
) -> bool {
    let inert = inert_code_predicate(evaluation, code);
    rdna::consume_decision!(P, evaluation, "draw.inert_stage_code.consume", inert)
}

fn draw_targets_evaluation<'a>(visit: &'a mut DrawVisit<'_>) -> Option<rdna::seal::Evaluation<'a, rdna::seal::On>> {
    let row = rdna::seal::RowKey { family: "wifdraw", owner: "draw.rs::issue",
        check: "draw.targets.decoded", part: "predicate part", prerequisite: "prepared stages and target selectors" };
    visit.evaluation(row, "observed", "draw_targets", rdna::seal::Provenance::Exact {
        facts: "prepared stages and target selectors",
    }, 0, "draw_targets")
}

#[inline]
fn draw_targets_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, decoded: Result<(Targets, DsFacts), &'static str>,
) -> Result<(Targets, DsFacts), &'static str> {
    match decoded {
        value @ Ok(_) => rdna::decide!(P, evaluation, "draw.targets.decoded.yes", value),
        value @ Err(_) => rdna::decide!(P, evaluation, "draw.targets.decoded.no", value),
    }
}

#[inline]
fn admit_draw_targets<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, decoded: Result<(Targets, DsFacts), &'static str>,
) -> Result<(Targets, DsFacts), &'static str> {
    let decision = draw_targets_predicate(evaluation, decoded);
    rdna::consume_decision!(P, evaluation, "draw.targets.decoded.consume", decision)
}

fn draw_program_evaluation<'a>(visit: &'a mut DrawVisit<'_>) -> Option<rdna::seal::Evaluation<'a, rdna::seal::On>> {
    let row = rdna::seal::RowKey { family: "wifdraw", owner: "draw.rs::issue",
        check: "draw.program.store", part: "predicate part", prerequisite: "actual graphics key" };
    visit.evaluation(row, "observed", "draw_program", rdna::seal::Provenance::Exact {
        facts: "actual graphics key",
    }, 0, "draw_program")
}

#[inline]
fn draw_program_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, lookup: impl FnOnce() -> Result<Arc<GraphicsProgram>, &'static str>,
) -> Result<Arc<GraphicsProgram>, &'static str> {
    match lookup() {
        value @ Ok(_) => rdna::decide!(P, evaluation, "draw.program.store.yes", value),
        value @ Err(_) => rdna::decide!(P, evaluation, "draw.program.store.no", value),
    }
}

#[inline]
fn admit_draw_program<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, lookup: impl FnOnce() -> Result<Arc<GraphicsProgram>, &'static str>,
) -> Result<Arc<GraphicsProgram>, &'static str> {
    let decision = draw_program_predicate(evaluation, lookup);
    rdna::consume_decision!(P, evaluation, "draw.program.store.consume", decision)
}

fn draw_result_evaluation<'a>(visit: &'a mut DrawVisit<'_>) -> Option<rdna::seal::Evaluation<'a, rdna::seal::On>> {
    let row = rdna::seal::RowKey { family: "wifdraw", owner: "draw.rs::draw_with",
        check: "draw.native.result", part: "predicate part", prerequisite: "canonical result" };
    visit.evaluation(row, "observed", "draw_result", rdna::seal::Provenance::Exact {
        facts: "canonical result",
    }, 0, "draw_result")
}

/// A draw that ran adopts the command-local taint book's verdict: a tainted command keeps its reasons.
#[inline(always)]
fn adopt_clean_inputs<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, unrun: &mut UnrunBook<'_>, cmd: u64,
) -> bool {
    let clean = unrun.clean_inputs(evaluation);
    let clean = rdna::consume_decision!(P, evaluation, "draw.native.clean_inputs.consume", clean);
    if !clean {
        unrun.taint_finish(cmd);
    }
    clean
}

#[inline]
fn draw_result_predicate<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, drawn: Result<Drawn, Skip>,
) -> Result<Drawn, Skip> {
    match drawn {
        value @ Ok(_) => rdna::decide!(P, evaluation, "draw.native.result.yes", value),
        value @ Err(_) => rdna::decide!(P, evaluation, "draw.native.result.no", value),
    }
}

#[inline]
fn adopt_draw_result<P: rdna::seal::EvaluationPolicy>(
    evaluation: &mut rdna::seal::Evaluation<'_, P>, drawn: Result<Drawn, Skip>,
) -> Result<Drawn, Skip> {
    let decision = draw_result_predicate(evaluation, drawn);
    rdna::consume_decision!(P, evaluation, "draw.native.result.consume", decision)
}

/// Log the command's raw input interface alongside the exact refused lookup key.
#[cold]
fn trace_headerless_graphics_miss(at: &At, regs: &Regs, key: &GraphicsKey) {
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
    static ENABLED: OnceLock<bool> = OnceLock::new();
    static ROWS: AtomicU32 = AtomicU32::new(0);
    if !*ENABLED.get_or_init(|| std::env::var("DS_LIVE_REFUSAL_CENSUS").as_deref() == Ok("1"))
        || ROWS.fetch_update(Relaxed, Relaxed, |count| (count < 64).then_some(count + 1)).is_err()
    {
        return;
    }
    // Each tuple carries the current raw word and its register proof bit.
    let read = |addr| (regs.by_addr(addr), regs.proven_addr(addr));
    let in_control = read(0x286d8); // SPI_PS_IN_CONTROL
    let count = super::stagedecode::pixel_input_total(in_control.0).min(32);
    let inputs: Vec<_> = (0..count).map(|i| read(0x28644 + 4 * i)).collect();
    let vs_config = read(0x286c4); // SPI_VS_OUT_CONFIG, including NO_PC_EXPORT.
    let vs_layout = read(0x2881c); // PA_CL_VS_OUT_CNTL
    let stages = read(0x28b54); // VGT_SHADER_STAGES_EN
    let prim = read(0x30908); // VGT_PRIMITIVE_TYPE
    let interp = read(0x286d4); // SPI_INTERP_CONTROL_0
    crate::info!(
        "NFRAME LIVE GRAPHICS_MISS_INPUT q{}#{} submit={} packet=0x{:x} key={:016x?} whole={:016x?} vs={:016x} ps={:016x?} instance_slot={:?} vs_config={vs_config:08x?} vs_layout={vs_layout:08x?} stages={stages:08x?} prim={prim:08x?} interp={interp:08x?} in_control={in_control:08x?} inputs={inputs:08x?}",
        at.queue, at.seq, at.submit, at.packet, key.key, key.rt, key.vertex, key.pixel, key.instance_slot,
    );
}

fn lookup_draw_program<const REPORT: bool>(cx: &Ctx<'_>, key: &GraphicsKey, mut visit: Option<&mut DrawVisit<'_>>) -> Result<Arc<GraphicsProgram>, &'static str> {
    let program = if REPORT && !cx.unrun.tainted_now()
        && let Some(mut evaluation) = visit.as_deref_mut().and_then(draw_program_evaluation)
    {
        admit_draw_program(&mut evaluation, || cx.shaders.graphics(key))
    } else {
        admit_draw_program(&mut rdna::seal::Evaluation::off(), || cx.shaders.graphics(key))
    };
    if REPORT && let Some(visit) = visit {
        if cx.unrun.tainted_now() {
            visit.named(survey::PROGRAM_STORE, 0, allwhy::what_if::Outcome::DrawTainted {
                pass: program.is_ok(), evidence: "store_key_equals_actual_run_all_graphics_key",
            }, key.key, program.as_ref().err().copied().unwrap_or(survey::PROGRAM_STORE.reason()));
        } else {
            visit.result(survey::PROGRAM_STORE, 0, &program, key.key);
        }
    }
    program
}

/// The depth values z can take in the draw (covdbz7 R1, `images/prtfault.rs` `ZRange`): the span of its viewports or clamp range (`EmitState::depth_span`; a
/// non-finite span is every finite float), a fixed-point held format widened by one unit on each side and limited to [0, 1] (the integer conversion of zf), and
/// whether a clear of the scratch may store any float (a floating-point format and VK_EXT_depth_range_unrestricted enabled; VUID-VkClearDepthStencilValue-depth-00022).
fn fault_z_range(state: &EmitState, back: Option<&EmitState>, format: vk::Format, unrestricted: bool) -> super::images::PrtZRange {
    let (mut lo, mut hi) = state.depth_span();
    if let Some(b) = back {
        let (l, h) = b.depth_span();
        (lo, hi) = (lo.min(l), hi.max(h));
    }
    if !(lo.is_finite() && hi.is_finite() && lo <= hi) {
        (lo, hi) = (-f32::MAX, f32::MAX);
    }
    if matches!(format, vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT) {
        return super::images::PrtZRange { lo, hi, fixed: false, any: unrestricted };
    }
    let bits = if matches!(format, vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT) { 16 } else { 24 };
    let unit = 1.0 / ((1u32 << bits) - 1) as f32;
    super::images::PrtZRange { lo: (lo.clamp(0.0, 1.0) - unit).max(0.0), hi: (hi.clamp(0.0, 1.0) + unit).min(1.0), fixed: true, any: false }
}

/// Where a failing test still has an effect (covdbz7 R5, `Piece::z_fail`, `s_fail`): per plane whether the cell where the fault behaviour fails the test is
/// still drawn. A depth-failing fragment runs `depthFailOp` (a stencil op that writes) and a pixel stage that stores runs before a failing test unless the
/// program declares early tests (Vulkan Fragment Operations, Stencil Test and the order of the per-fragment tests; the program carries the order the
/// console has, `TestsDeclare`); a stencil-failing fragment runs `failOp` on the missing page (dropped) and the pixel stage's stores.
fn fault_fail_runs(state: &EmitState, back: Option<&EmitState>, pair: &StagePair) -> (bool, bool) {
    let stores = pair.pixel.as_ref().is_some_and(|p| !p.is_inert());
    let depth_fail_writes = |st: &EmitState| st.stencil_test && st.stencil_values().iter().any(|(ops, _, write, _)| *write != 0 && ops.2 != vk::StencilOp::KEEP);
    (stores || [Some(state), back].into_iter().flatten().any(depth_fail_writes), stores)
}

/// What `prt_fault_variants` plans for a draw: its state and back state (the first piece), the states of the other pieces, the window's rectangles the
/// draw reads the one from (clipped to the render area), the layers the window clears, and per plane (depth, stencil) whether the cut keeps the plane's
/// non-resident pages unwritten.
struct FaultPlan {
    state: EmitState,
    back: Option<EmitState>,
    extra: Vec<(EmitState, Option<EmitState>)>,
    fills: Vec<(bool, [u32; 4])>,
    layers: u32,
    acts: [bool; 2],
    /// The draw is recorded once through a scratch depth/stencil image (covdbz6, `draw/prtscratch.rs`) instead of being cut.
    scratch: Option<super::images::PrtScratchPlan>,
}

impl FaultPlan {
    /// A draw that is not cut: as it is.
    fn none(state: EmitState, back: Option<EmitState>) -> FaultPlan {
        FaultPlan { state, back, extra: Vec::new(), fills: Vec::new(), layers: 1, acts: [false; 2], scratch: None }
    }
}

impl<C: allwhy::Census, P: PicturePolicy, W: allwhy::what_if::Policy> DrawLane<C, P, W> {
    /// The variants a draw is recorded as when a partially resident depth or stencil plane's FAULT_BEHAVIOR acts on a page that is not resident
    /// (covdbz4 and covdbz5, rows COVDBZ-0005, 0007, 0016, 0018; `images/prtfault.rs` has the rule, its sources and its named stops): the draw's state
    /// (and its back face's) as it is, and the further (front, back) states of the other pieces, each its own scissor and, where a plane's test passes
    /// by the fault behaviour, that plane's compare op ALWAYS with its writes off, where it reads the window's one its compare kept and its writes off.
    /// A draw with no piece to draw (every pixel in a failing page) is one variant whose scissor has no pixel. Nothing changes for a draw whose planes
    /// are not partially resident (two register reads and a compare) or that clears the plane (a clear does not test), and a draw whose vertex stage
    /// stores is never issued twice (`target_prt_fault_split_vertex_writes`). The layers asked are the rendering's base layer for a draw that exports
    /// no layer (`Targets::layered` None), else the view's slices.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn prt_fault_variants(&self, cx: &Ctx<'_>, regs: &Regs, tgt: &Targets, facts: &DsFacts, pair: &StagePair, state: EmitState, back: Option<EmitState>)
        -> Result<FaultPlan, &'static str> {
        use super::images::prt_fault_name as pn;
        // A draw the plane does not ask anything of (every draw of the saved frames) is the cut's one test and no copy of the state.
        let asked = tgt.depth.is_some_and(|d| {
            let on = |has: bool, reg: u32| has && super::images::PrtFault::of_info(targets::ctx(regs, reg)).is_some();
            on(d.has_depth, 0x28040) || on(d.has_stencil, 0x28044)
        }) && !facts.clear_z && !facts.clear_s;
        if !asked {
            return self.prt_fault_cut_variants(cx, regs, tgt, facts, pair, state, back);
        }
        let kept = (state.clone(), back.clone());
        match self.prt_fault_cut_variants(cx, regs, tgt, facts, pair, state, back) {
            // The stops of the cut that the scratch round trip serves (covdbz6): a z-dependent ONE with no form, layers whose holes differ, a vertex stage
            // that stores, a plane the instance samples or holds read only. Where it cannot serve either, the stop is the cut's own.
            Err(name @ (pn::ONE_COMPARE | pn::LAYERS_DIFFER | pn::SPLIT_VERTEX_WRITES | pn::ONE_SAMPLED | pn::ONE_READ_ONLY)) => {
                self.prt_fault_scratch_variant(cx, regs, tgt, facts, kept.0, kept.1, name)
            }
            other => other,
        }
    }

    /// The scratch round trip for a draw the cut stopped at `stop` (`prtfault::ScratchPlan`): one issue of the draw (and its back face) into a scratch image
    /// that holds, over the holes of each plane that acts, the value a missing page reads. A draw with no hole inside its region is the draw as it is; one
    /// with a plane that acts over a hole and has neither a stored value (`prtfault::stored_depth_in`, `stored_stencil`) nor a compare to replace
    /// (`prtfault::Sub`), a layout the rectangles cannot be taken from, or a scratch that cannot be made, keeps `stop`. A draw into a mip level above 0 takes
    /// the same route at that level (covdbz7 R2).
    #[allow(clippy::too_many_arguments)]
    fn prt_fault_scratch_variant(&self, cx: &Ctx<'_>, regs: &Regs, tgt: &Targets, facts: &DsFacts, state: EmitState, back: Option<EmitState>, stop: &'static str)
        -> Result<FaultPlan, &'static str> {
        use super::images::{PrtAskMore, PrtFault, PrtFaultAsk, PrtFaultPx, PrtScratchAsk};
        let (Some(d), Some(group)) = (tgt.depth, self.group.as_ref()) else { return Err(stop) };
        let Some(surface) = group.depth else { return Err(stop) };
        let plane = |on: bool, reg: u32| if on { PrtFault::of_info(targets::ctx(regs, reg)) } else { None };
        let faces = state.stencil_values();
        // The ask is the first issue's; a back-face issue whose depth or stencil compare differs would need its own values over the holes: the stop stays.
        let compare_of = |st: &EmitState| (st.depth_test, st.depth_compare, st.stencil_test, st.stencil_values().map(|f| (f.0 .3, f.3, f.1)));
        if back.as_ref().is_some_and(|b| compare_of(b) != compare_of(&state)) {
            return Err(stop);
        }
        let ask = PrtFaultAsk {
            z: plane(d.has_depth, 0x28040), z_test: state.depth_test, z_compare: state.depth_compare,
            s: plane(d.has_stencil, 0x28044), s_test: state.stencil_test, s_faces: [(faces[0].0 .3, faces[0].3, faces[0].1), (faces[1].0 .3, faces[1].3, faces[1].1)],
            fill_ok: false, mirror_ok: false,
            more: PrtAskMore { z_range: fault_z_range(&state, back.as_ref(), d.format, self.dev.caps().depth_range_unrestricted), level: d.mip, z_fail_runs: false, s_fail_runs: false },
        };
        // The region the draw can reach: its scissors, clipped to the render area and to the level.
        let (sx0, sy0, sx1, sy1) = state.scissor_bounds();
        let (ax0, ay0, ax1, ay1) = group.area;
        let region = PrtFaultPx {
            x0: sx0.max(i64::from(ax0)).clamp(0, i64::from(d.width)) as u32, y0: sy0.max(i64::from(ay0)).clamp(0, i64::from(d.height)) as u32,
            x1: sx1.min(i64::from(ax1)).clamp(0, i64::from(d.width)) as u32, y1: sy1.min(i64::from(ay1)).clamp(0, i64::from(d.height)) as u32,
        };
        if region.x1 <= region.x0 || region.y1 <= region.y0 {
            // The draw has no pixel: nothing to serve.
            return Ok(FaultPlan::none(state.cut_to([0; 4]), back.as_ref().map(|b| b.cut_to([0; 4]))));
        }
        let (touch, write) = (ds_touches(facts), ds_writes(facts));
        let sa = PrtScratchAsk {
            ask,
            level: d.mip,
            z_bounds: state.depth_bounds_test.then(|| state.depth_bounds.map(f32::from_bits)),
            touch: [touch.0, touch.1],
            write: [write.0, write.1],
            region,
        };
        let layers = (d.slices.0, tgt.layered.map_or(1, |_| d.slices.1 - d.slices.0 + 1));
        match cx.images.prt_fault_scratch_plan(cx.io.arena, surface.base, layers, &sa) {
            Ok(None) => Ok(FaultPlan::none(state, back)),
            Ok(Some(plan)) => {
                // A plane whose compare no stored value serves has its compare replaced in both issues (R1c, `EmitState::substituted`).
                let (z_op, s_faces) = (plan.sub.z.map(|z| z.op), plan.sub.s.map(|s| s.faces));
                let (state, back) = if z_op.is_some() || s_faces.is_some() {
                    (state.substituted(z_op, s_faces), back.map(|b| b.substituted(z_op, s_faces)))
                } else {
                    (state, back)
                };
                let mut out = FaultPlan::none(state, back);
                out.scratch = Some(plan);
                Ok(out)
            }
            Err(_) => Err(stop),
        }
    }

    /// The cut of `prt_fault_variants`.
    #[allow(clippy::type_complexity, clippy::too_many_arguments)]
    fn prt_fault_cut_variants(&self, cx: &Ctx<'_>, regs: &Regs, tgt: &Targets, facts: &DsFacts, pair: &StagePair, state: EmitState, back: Option<EmitState>)
        -> Result<FaultPlan, &'static str> {
        use super::images::{PrtAskMore, PrtFault, PrtFaultAsk};
        let (Some(d), Some(group)) = (tgt.depth, self.group.as_ref()) else { return Ok(FaultPlan::none(state, back)) };
        let plane = |on: bool, reg: u32| if on { PrtFault::of_info(targets::ctx(regs, reg)) } else { None };
        let (z, s) = (plane(d.has_depth, 0x28040), plane(d.has_stencil, 0x28044));
        if z.is_none() && s.is_none() || facts.clear_z || facts.clear_s {
            return Ok(FaultPlan::none(state, back));
        }
        let Some(surface) = group.depth else { return Ok(FaultPlan::none(state, back)) };
        let faces = state.stencil_values();
        let caps = self.dev.caps();
        // (A float attachment's bias unit follows the primitive's depth exponent; the held format is what the device bias reads.)
        let float_attachment = matches!(d.format, vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT);
        let ask = PrtFaultAsk {
            z, z_test: state.depth_test, z_compare: state.depth_compare,
            s, s_test: state.stencil_test, s_faces: [(faces[0].0 .3, faces[0].3, faces[0].1), (faces[1].0 .3, faces[1].3, faces[1].1)],
            fill_ok: false,
            // The mirrored compare (`EmitState::mirrored_depth`) is exact where the fragment depth is the rasterizer's alone: no depth export by the pixel
            // stage (DB_SHADER_CONTROL bit 0: an exported depth is not transformed by the viewport), and a bias whose unit does not follow the depth
            // (`mirror_bias_exact`) on every face's state. The depth bounds test and the clamp range are carried by the mirror itself (R2).
            mirror_ok: targets::ctx(regs, 0x2880C) & 1 == 0
                && [Some(&state), back.as_ref()].into_iter().flatten().all(|st| st.mirror_bias_exact(caps, float_attachment)),
            more: {
                let (z_fail_runs, s_fail_runs) = fault_fail_runs(&state, back.as_ref(), pair);
                PrtAskMore { z_range: fault_z_range(&state, back.as_ref(), d.format, caps.depth_range_unrestricted), level: d.mip, z_fail_runs, s_fail_runs }
            },
        };
        // A draw that exports no layer renders the rendering's base layer only (Vulkan: layer 0 of the attachment views); one that does is one issue
        // over every layer of the view.
        let first = d.slices.0;
        let layers = (first, tgt.layered.map_or(1, |_| d.slices.1 - d.slices.0 + 1));
        let Some(cut) = cx.images.prt_fault_pieces(cx.io.arena, surface.base, layers, &ask)? else { return Ok(FaultPlan::none(state, back)) };
        let pieces = cut.pieces;
        // A vertex stage that stores runs once per piece: allowed where a second run stores the same values to the same places (`StageIo::rerun_is_same`).
        if pieces.len() > 1 && pair.vertex.written.iter().any(|w| *w) && !pair.vertex.rerun_is_same() {
            return Err(super::images::prt_fault_name::SPLIT_VERTEX_WRITES);
        }
        // The window's rectangles, clipped to the render area (the clear must be inside it). The instance holds a plane writable only in its own forms:
        // a plane the instance samples is `target_prt_fault_one_sampled` (one memory serves the test and the sampler), one it holds in a read-only
        // layout without sampling it is `target_prt_fault_one_read_only` (the fill is a write).
        let writable = |stencil: bool| match group.form {
            DepthForm::Attachment | DepthForm::General | DepthForm::LoopOptimal => true,
            DepthForm::ReadOnly => false,
            DepthForm::StencilWritable => stencil,
            DepthForm::DepthWritable => !stencil,
        };
        let sampled = |stencil: bool| {
            (group.depth_sampled | group.depth_loop).contains(if stencil { vk::ImageAspectFlags::STENCIL } else { vk::ImageAspectFlags::DEPTH })
        };
        let (ax0, ay0, ax1, ay1) = group.area;
        let mut fills = Vec::new();
        for f in &cut.fills {
            if sampled(f.stencil) {
                return Err(super::images::prt_fault_name::ONE_SAMPLED);
            }
            if !writable(f.stencil) {
                return Err(super::images::prt_fault_name::ONE_READ_ONLY);
            }
            let (x0, y0, x1, y1) = (f.rect.x0.max(ax0), f.rect.y0.max(ay0), f.rect.x1.min(ax1), f.rect.y1.min(ay1));
            if x0 < x1 && y0 < y1 {
                fills.push((f.stencil, [x0, y0, x1, y1]));
            }
        }
        let mirror = cut.mirror;
        // A piece whose mirrored depth bounds test fails for the stored one has no coverage: no variant (`EmitState::mirrored_depth`).
        let variant = |p: &super::images::PrtFaultPiece| {
            let r = [p.rect.x0, p.rect.y0, p.rect.x1, p.rect.y1];
            let one = |st: &EmitState| {
                let mut st = st.cut_to(r).forced_pass(p.z_pass, p.s_pass);
                if p.z_fail || p.s_fail {
                    st = st.forced_fail(p.z_fail, p.s_fail);
                }
                if p.z_keep {
                    st = if mirror { st.mirrored_depth()? } else { st.kept(true, false) };
                }
                if let Some([front, back]) = p.s_faces {
                    st = st.faces_const(front, back);
                }
                Some(st)
            };
            let first = one(&state)?;
            // (The other face has the same bounds test, so it too has a piece where the first has.)
            let second = match back.as_ref() {
                Some(b) => Some(one(b)?),
                None => None,
            };
            Some((first, second))
        };
        let mut all: Vec<(EmitState, Option<EmitState>)> = pieces.iter().filter_map(variant).collect();
        if all.is_empty() {
            // Every pixel is in a failing page (or no piece has coverage): one variant whose scissor has no pixel.
            all.push((state.cut_to([0; 4]), back.as_ref().map(|b| b.cut_to([0; 4]))));
        }
        let (first, first_back) = all.remove(0);
        Ok(FaultPlan { state: first, back: first_back, extra: all, fills, layers: tgt.layered.unwrap_or(1), acts: cut.acts, scratch: None })
    }

    /// The fault window of the open instance for the draw about to be recorded (covdbz5): the planes this draw tests, writes or clears without being served by
    /// the window (`touched` the planes it touches, `acts` the planes whose pages its cut keeps unwritten and reads the one from) are cleared back first, so
    /// a draw whose fault behaviour is zero (or whose pages are not asked) reads the zero a missing page reads and a write is never left in the window; then the rectangles
    /// the draw reads the one from that the window does not hold yet are filled. Per instance, not per draw: a draw that asks nothing of an empty window
    /// is one emptiness test.
    fn fault_window(&mut self, cb: vk::CommandBuffer, fills: &[(bool, [u32; 4])], layers: u32, touched: (bool, bool), acts: [bool; 2]) {
        let Some(g) = self.group.as_mut() else { return };
        if g.window.is_empty() && fills.is_empty() {
            return;
        }
        let unsafe_plane = [touched.0 && !acts[0], touched.1 && !acts[1]];
        let close: Vec<(bool, [u32; 4])> = g.window.iter().copied().filter(|w| unsafe_plane[usize::from(w.0)]).collect();
        if !close.is_empty() {
            self.dev.fault_window_restore(cb, &close, layers);
            g.window.retain(|w| !unsafe_plane[usize::from(w.0)]);
        }
        let open: Vec<(bool, [u32; 4])> = fills.iter().copied().filter(|f| !g.window.contains(f)).collect();
        if !open.is_empty() {
            self.dev.fault_window_fill(cb, &open, layers);
            g.window.extend(open);
        }
    }

    fn draw_with<const OBSERVE: bool, const WHAT_IF: bool>(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, mut evidence: Option<&mut allwhy::Evidence>, mut shadow: Option<&mut DrawVisit<'_>>, watch: impl RangeWatch) -> Verdict {
        let applicable = OBSERVE && self.observe_prefix(at, c, cx, evidence.as_deref_mut().expect("run-all evidence"), shadow.as_deref_mut());
        if applicable {
            if let Some(visit) = shadow.as_deref_mut() {
                vgt::replay_census(c.regs, visit);
            }
        }
        self.stood.clear();
        let mut prepared = None;
        cx.unrun.taint_begin();
        // G487: a register the stream left unproven and the title's record did not state runs as the file holds it, tainted by name.
        for name in std::mem::take(&mut self.carried_regs) {
            cx.unrun.taint_note(&format!("register_carried:{}", super::drawlayer::answer::register_of(name)), 0, &[]);
        }
        if OBSERVE && let Some(visit) = shadow.as_deref_mut() {
            visit.scope.command_load_writers.clear();
        }
        let result = self.run::<OBSERVE, WHAT_IF>(at, c, cx, &mut prepared, evidence.as_deref_mut(), shadow.as_deref_mut(), watch);
        if OBSERVE && let Some(visit) = &mut shadow {
            let proved = !cx.unrun.tainted_now() && self.stood.is_empty();
            let select = prepared.as_ref().filter(|_| proved).map(|pair| ColorSelect::of(c.regs, pair.mrt_mask()));
            targets::what_if_targets(c.regs, c.opcode, select, &crate::gpu::offer_modes::current(), visit);
            let (detail, reason) = match &result {
                Ok(_) => (None, "-"),
                Err(skip) => (skip.detail.map(u64::from), skip.name),
            };
            visit.named(survey::NATIVE_DRAW, 0, allwhy::what_if::Outcome::Exact(result.is_ok()), detail, reason);
            visit.check(survey::NATIVE_TAINT, 0, allwhy::what_if::Outcome::Exact(!cx.unrun.tainted_now()), None);
        }
        if OBSERVE {
            let evidence = evidence.as_mut().expect("run-all evidence");
            if let Some(taint) = cx.unrun.taint() {
                evidence.taints(&taint.cur);
            }
            if result.is_err() {
                for s in &self.stood {
                    evidence.stand_in(s.hole, &format!("{}{name}", taint::STAND_IN, name = s.name));
                }
            }
        }
        let result = if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut().and_then(draw_result_evaluation) {
            adopt_draw_result(&mut evaluation, result)
        } else {
            adopt_draw_result(&mut rdna::seal::Evaluation::off(), result)
        };
        match result {
            Ok(d) => {
                // (`--run-all`: it ran; with a reason found it is tainted.)
                if OBSERVE && let Some(mut evaluation) = shadow.as_deref_mut().and_then(|visit| visit.clean_inputs_evaluation()) {
                    adopt_clean_inputs(&mut evaluation, &mut cx.unrun, at.cmd());
                } else {
                    adopt_clean_inputs(&mut rdna::seal::Evaluation::off(), &mut cx.unrun, at.cmd());
                }
                for name in d.notes {
                    let mut h = Hole::new(name, c.at);
                    h.at = Some(*at);
                    h.area = d.area;
                    if name == super::drawstate::refusal::EXPORT_NO_WRITE {
                        cx.io.holes.observation(h);
                    } else {
                        cx.io.holes.hole(h);
                    }
                }
                Verdict::Done
            }
            Err(s) => {
                // A refused writer can invalidate the colour proof the open pass started with.
                self.end_group();
                // What was found for it as tainted is dropped: it does not run (the survey names its reasons).
                cx.unrun.taint_discard();
                if s.name == forms::refusal::PENDING && cx.pending_form.get().is_some() {
                    return Verdict::Skip(s.name);
                }
                let writer_mark = if OBSERVE && shadow.is_some() {
                    allwhy::what_if::wifdraw::WriterMark::before(&cx.unrun)
                } else {
                    None
                };
                let report_writers = |cx: &Ctx<'_>, shadow: Option<&mut DrawVisit<'_>>| {
                    if let (Some(mark), Some(visit)) = (writer_mark, shadow) {
                        mark.visit(visit, survey::REFUSED_WRITERS, &cx.unrun, cx.io.rec.write_epoch(), s.name);
                    }
                };
                if OBSERVE && applicable && prepared.is_none() && super::regs::regvalid::is_proof_refusal(s.name) {
                    let evidence = evidence.as_mut().expect("run-all evidence");
                    Self::unknown_stages(evidence, "register_proof");
                }
                if OBSERVE && applicable && prepared.is_none() {
                    evidence.as_deref_mut().expect("run-all evidence").unevaluated("draw_recording:stage_and_packet_proof");
                }
                let storage_select = SkippedDrawStorageSelect::selected(at);
                if super::regs::regvalid::is_proof_refusal(s.name) {
                    if storage_select.is_some_and(|select| select.take(None)) {
                        crate::info!("NFRAME draw_storage prebook gfx#{} submit={} packet={:#x} refusal={} detail={:?} sole=not_checked:register_proof cleanup=not_reached",
                            at.seq, at.submit, at.packet, s.name, s.detail);
                    }
                    note_writer_coverage::<OBSERVE>(&mut cx.unrun, Some(s.name), false, shadow.as_deref_mut());
                    report_writers(cx, shadow);
                    let mut hole = Hole::new(s.name, c.at);
                    hole.at = Some(*at);
                    cx.io.holes.hole(hole);
                    return Verdict::Skip(s.name);
                }
                // Fixed CB resolve does not prepare stages, including after an early failure.
                if !adopt_stage_route(&mut rdna::seal::Evaluation::off(), targets::cb_mode(c.regs)) {
                    if storage_select.is_some_and(|select| select.take(None)) {
                        crate::info!("NFRAME draw_storage prebook gfx#{} submit={} packet={:#x} refusal={} detail={:?} sole=not_checked:fixed_resolve cleanup=not_reached",
                            at.seq, at.submit, at.packet, s.name, s.detail);
                    }
                    let reasons = (cx.unrun.records_uses() && cx.io.holes.wants_reasons()).then(|| self.survey(at, c, cx, None, None, s.name));
                    Self::note_unproven_resolve::<OBSERVE>(cx, c.regs, shadow.as_deref_mut());
                    if s.name == super::images::name::SURFACE_ALIAS { alias_draw::report(c, &cx.unrun, None, s.area); }
                    report_writers(cx, shadow);
                    let mut hole = Hole::new(s.name, c.at);
                    hole.at = Some(*at);
                    cx.io.holes.hole(hole);
                    if let Some(reasons) = reasons {
                        cx.io.holes.also(reasons);
                    }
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
                    None => match self.stages.prepare(c.regs, &StageMem { arena: cx.io.arena, images: &*cx.images, sub: cx.io.arena.submission(at.queue, at.submit), shaders: Some(cx.shaders) }) {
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
                if OBSERVE && applicable && prepared.is_none() {
                    let evidence = evidence.as_mut().expect("run-all evidence");
                    if let Some(pair) = pair {
                        self.observe_stages(at, c, cx, pair, self.stages.stand_ins().is_empty(), evidence, shadow.as_deref_mut());
                        evidence.unevaluated("draw_store:unreached");
                    } else {
                        if let Some(name) = prepare_err {
                            if let (refusal::STAGE_PREPARE_FAILED, Some(detail)) = (name, self.stages.last_refusal()) {
                                evidence.failure(format!("{name}:{detail}"));
                            } else {
                                evidence.failure(name);
                            }
                        }
                        Self::unknown_stages(evidence, "stage_prepare");
                    }
                }
                // Report only, before this command's own unknown writes are booked: every other reason it fails for.
                let reasons = (cx.unrun.records_uses() && cx.io.holes.wants_reasons()).then(|| self.survey(at, c, cx, pair, prepare_err, s.name));
                // (No stages: they were just tried, so the notes need not try again.)
                // Decide before booking any output. The cleanup refusal below must use the same bounds.
                let trace_storage = storage_select.is_some_and(|select| select.take(pair));
                let storage_proof = prepared.as_ref().ok_or("no_original_pair")
                    .and_then(|p| skipped_draw_storage(c.regs, p, &self.stored, &cx.unrun, trace_storage.then_some(at)));
                let storage = storage_proof.unwrap_or(DrawStorage::Direct);
                if trace_storage {
                    trace_skipped_draw_storage(at, c.regs, pair, &self.stored, &cx.unrun,
                        storage_proof, &s, prepared.is_some(), prepare_err.or_else(|| self.stages.last_refusal()));
                }
                self.note_skipped_writes::<OBSERVE>(at, c, cx, pair, storage,
                    if pair.is_none() { refusal::STAGE_PREPARE_FAILED } else { s.name },
                    area_to_taint(s.area), shadow.as_deref_mut());
                if s.name == super::images::name::SURFACE_ALIAS {
                    alias_draw::report(c, &cx.unrun, pair, s.area);
                }
                report_writers(cx, shadow);
                let mut cleanup_rows = 0;
                for t in std::mem::take(&mut self.stored) {
                    let d = Tsharp::decode(&t);
                    if trace_storage && cleanup_rows < DRAW_STORAGE_TRACE_ROWS {
                        crate::info!("NFRAME draw_storage cleanup gfx#{} index={cleanup_rows} base={:#x} words={t:08x?} route={}",
                            at.seq, d.base, storage.route(&d));
                        cleanup_rows += 1;
                    }
                    refuse_draw_image(cx.images, &d, storage);
                }
                if trace_storage {
                    crate::info!("NFRAME draw_storage cleanup_done gfx#{} logged={cleanup_rows} output_proof={}", at.seq, storage.label());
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
}

#[inline]
fn check_stage_route<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, mode: u32) -> bool {
    if targets::is_cb_resolve_mode(mode) {
        return rdna::decide!(P, evaluation, "translation.stage.route.resolve", false);
    }
    rdna::decide!(P, evaluation, "translation.stage.route.geometry", true)
}

#[inline]
fn adopt_stage_route<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>, mode: u32) -> bool {
    let geometry = check_stage_route(evaluation, mode);
    rdna::consume_decision!(P, evaluation, "translation.stage.route.consume", geometry)
}

const STAGE_ROUTE_CLASSES: [&str; 8] = ["mode_0", "mode_1", "mode_2", "mode_3", "mode_4", "mode_5", "mode_6", "mode_7"];

fn trial_stage_route(batch: &mut rdna::seal::WitnessBatch, run: rdna::seal::Run, at: At, mode: u32, exact: bool) -> bool {
    use rdna::seal::{Evaluation, Input, Occurrence, On, Provenance, RowKey};
    let class = STAGE_ROUTE_CLASSES[mode as usize];
    let mut evaluation = Evaluation::<On>::begin(batch, || Input {
        row: RowKey {
            family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/draw.rs::what_if_stages",
            check: "stage.route", part: "0", prerequisite: "CB_COLOR_CONTROL known or conditional",
        },
        scenario: "color_control_mode", class, run,
        occurrence: Occurrence { command: at.cmd(), version: at.submit, generation: at.packet },
        provenance: if exact {
            Provenance::Exact { facts: "proven CB_COLOR_CONTROL.MODE" }
        } else {
            Provenance::Varied {
                domain: "all eight encodings of the three-bit CB_COLOR_CONTROL.MODE field",
                representative: class, preserved: "draw packet, other register fields and device offer",
            }
        },
        device_offer: 0, specialization: "draw_stage_route",
    });
    adopt_stage_route(&mut evaluation, mode)
}

impl<C: allwhy::Census, P: PicturePolicy, W: allwhy::what_if::Policy> DrawConsumer for DrawLane<C, P, W> {
    fn select_indirect_trace(&mut self, windows: &str) -> bool {
        self.indirect_trace = indirect_trace::Trace::parse(windows);
        self.indirect_trace.is_some()
    }

    fn copy_indirect_trace(&mut self, rec: &mut dyn Recorder) -> Option<indirect_trace::Pending> {
        self.indirect_trace.take()?.record(rec)
    }

    fn what_if_stages(&mut self, at: At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, scope: &mut allwhy::what_if::Scope) {
        use allwhy::what_if::{Outcome, wiftrans::{Check, record}};
        let mode = c.regs.proven_addr(targets::CB_COLOR_CONTROL).then(|| targets::cb_mode(c.regs));
        let run = scope.shader_checks.seal_run();
        let mut geometry = |mode, exact| {
            use allwhy::what_if::{On, Policy};
            if let Some(run) = run {
                trial_stage_route(On::seal_batch(scope), run, at, mode, exact)
            } else {
                adopt_stage_route(&mut rdna::seal::Evaluation::off(), mode)
            }
        };
        if mode.is_some_and(|mode| !geometry(mode, true)) {
            record(scope, at, Check::Route, 0, Outcome::NotApplicable("fixed_color_resolve"), mode.map(u64::from), "-");
            return;
        }
        let route = if mode.is_some() {
            Outcome::Selector { taken: true, route: "geometry" }
        } else {
            let pass_bits = (0..8).filter(|&mode| geometry(mode, false)).fold(0, |bits, mode| bits | 1 << mode);
            Outcome::Finite { encodings: 8, pass_bits }
        };
        record(scope, at, Check::Route, 0, route, mode.map(u64::from), "-");
        let mem = StageMem { arena: cx.io.arena, images: &*cx.images, sub: cx.io.arena.submission(at.queue, at.submit), shaders: Some(cx.shaders) };
        let instance_table = c.instance_ids.is_some_and(|table| table != 0);
        let visit = |scope: &mut allwhy::what_if::Scope| self.stages.what_if_stages(at, c.regs, &mem, instance_table, cx.unrun.book(), scope);
        let visit_route = |scope: &mut allwhy::what_if::Scope| {
            if mode.is_none() {
                scope.guarded(at, "CB_COLOR_CONTROL.MODE!=RESOLVE", visit);
            } else {
                visit(scope);
            }
        };
        if c.predicated {
            scope.guarded(at, "draw_predicate_passes", visit_route);
        } else {
            visit_route(scope);
        }
        if scope.shader_probes.needs_capture(at) {
            self.close(cx);
            allwhy::what_if::shader_probe::Queue::capture_graphics_descriptors(scope, at, cx);
            scope.shader_probes.capture_graphics(at, cx.io.rec);
        }
    }

    fn take_table_census(&mut self) -> Option<super::compute::TableExtentCounts> { self.stages.take_table_census() }

    fn take_census_rows(&mut self) -> allwhy::CensusRows {
        let mut rows = C::take(&mut self.census);
        rows.pixel_words = self.stages.take_census_rows().pixel_words;
        rows
    }

    #[cfg(feature = "live5-timing")]
    fn not_run(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Verdict {
        Self::not_run(self, at, c, cx, name_live_not_run())
    }

    fn draw(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>) -> Verdict {
        // Owner G488 (unit FW): the title's own record of this draw, joined by the packet's address (`drawlayer::feed`). Where the stream
        // left registers unproven and a field of the record states them, the draw is prepared from the stream with those registers
        // written once, before anything is booked (no draw is refused and then retried). Counted by name either way (`answer`). With the
        // draw layer off this is one relaxed load.
        let record = if super::drawlayer::installed() { super::drawlayer::feed::take(c.at, c.opcode, c.payload) } else { None };
        if let Some(prepared) = super::drawlayer::answer::attempt(record.as_deref(), c.regs, c.opcode, cx.unrun.carry()) {
            self.carried_regs = prepared.carried;
            let answered = with_regs(c, &prepared.regs);
            return self.draw_with::<false, false>(at, &answered, cx, None, None, ());
        }
        self.draw_with::<false, false>(at, c, cx, None, None, ())
    }

    fn draw_observed(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, evidence: &mut allwhy::Evidence) -> Verdict {
        // A carrying replay (`--run-all`) runs the draw by the same rule as a live call (G487); a strict replay keeps the register refusal.
        if cx.unrun.carry() {
            let record = if super::drawlayer::installed() { super::drawlayer::feed::take(c.at, c.opcode, c.payload) } else { None };
            if let Some(prepared) = super::drawlayer::answer::attempt(record.as_deref(), c.regs, c.opcode, true) {
                self.carried_regs = prepared.carried;
                let answered = with_regs(c, &prepared.regs);
                return self.draw_with::<true, false>(at, &answered, cx, Some(evidence), None, ());
            }
        }
        self.draw_with::<true, false>(at, c, cx, Some(evidence), None, ())
    }

    fn draw_what_if(&mut self, at: &At, c: &CommandCtx<'_>, cx: &mut Ctx<'_>, evidence: &mut allwhy::Evidence, scope: &mut allwhy::what_if::Scope) -> Verdict {
        what_if_packet(*at, c, scope);
        let mut range_scope = scope.range_call_scope();
        let mut visit = DrawVisit { at: *at, scope };
        self.what_if_prefix(c, cx, &mut visit);
        let capture = allwhy::what_if::wifrange::Capture::native(*at, &mut range_scope, cx.io.rec.write_epoch());
        capture.set_context("draw_reaches_resource_binding");
        let verdict = self.draw_with::<true, true>(at, c, cx, Some(evidence), Some(&mut visit), &capture);
        scope.append_range_checks(*at, range_scope);
        verdict
    }

    fn what_if_binding_ranges(&self, at: &At, c: &CommandCtx<'_>, cx: &Ctx<'_>, capture: &allwhy::what_if::wifrange::Capture<'_>) {
        use allwhy::what_if::{Outcome, wifrange::{RangeRule, Watch}};
        if c.regs.proven_addr(targets::CB_COLOR_CONTROL) && targets::cb_mode(c.regs) == targets::CB_MODE_RESOLVE {
            capture.record(RangeRule::ResourcePlan, 0, Outcome::NotApplicable("fixed_color_resolve"), None, None);
            return;
        }
        if c.opcode == op::DRAW_INDEX_AUTO && c.payload.first() == Some(&0) {
            capture.record(RangeRule::ResourcePlan, 0, Outcome::NotApplicable("draw_auto_zero_vertices"), None, None);
            return;
        }
        let mem = StageMem { arena: cx.io.arena, images: &*cx.images, sub: cx.io.arena.submission(at.queue, at.submit), shaders: Some(cx.shaders) };
        capture.set_context("draw_reaches_geometry_stage_binding");
        self.stages.observe_binding_ranges(c.regs, &mem, cx.unrun.book(), capture);
    }

    fn close(&mut self, _cx: &mut Ctx<'_>) {
        self.end_group();
        // Command buffer state is undefined when recording begins again (Vulkan spec, vkBeginCommandBuffer), and the
        // recorder begins the same handle after each submit: the emitted state of before the close proves nothing.
        self.last = None;
        self.bindless_in = None;
        self.vin = None;
    }

    fn begin_frame(&mut self) {
        self.end_group();
        self.refill_breaks = 0;
        self.last = None;
        self.bindless_in = None;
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
impl<C: allwhy::Census, P: PicturePolicy, W: allwhy::what_if::Policy> DrawLane<C, P, W> {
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
                cx.io.holes.hole(Hole { name: LOOP_WATCHDOG_STOPPED.to_string(), addr: word(1) as u64 | (word(2) as u64) << 32, at: Some(*at), area: None, detail: None, span: None });
            }
        }
    }
}

pub mod reads;
pub(in crate::gpu::native_frame) mod vgt;
pub(in crate::gpu::native_frame) mod vgt_gs;
pub(crate) mod tess_form;
pub(in crate::gpu::native_frame) mod tess;
pub(in crate::gpu::native_frame) mod survey;
mod survey_seal;
#[cfg(test)]
pub(crate) use tests::witness_fixdrawsa::fixdrawsa_batch;
pub(in crate::gpu::native_frame) mod color_pass;
pub(in crate::gpu::native_frame) mod color_cover;
#[cfg(test)]
pub(in crate::gpu::native_frame) mod tests;
#[cfg(test)]
pub(crate) mod fixtrreadc;
#[cfg(test)]
mod fixm3b1_loads;
#[cfg(test)]
mod color_cover_plan;
#[cfg(test)]
pub(crate) use fixm3b1_loads::attachment_load_writers as fixm3b1_attachment_load_writers;
#[cfg(test)]
pub(super) use tests::witness_storage_binding;


/// The first base gets the original attachment trace. The optional second
/// base only gets proof-loss events, with independent limits.
struct AttachmentTrace {
    primary: Option<u64>,
    second: Option<u64>,
    gfx_windows: Option<[(u64, u64); 2]>,
}

impl AttachmentTrace {
    fn base(hex: &str) -> Option<u64> {
        u64::from_str_radix(hex.strip_prefix("0x").unwrap_or(hex), 16).ok().filter(|&base| base != 0)
    }

    fn windows(value: &str) -> Option<[(u64, u64); 2]> {
        fn window(value: &str) -> Option<(u64, u64)> {
            let (start, end) = value.split_once("..")?;
            let (start, end) = (start.parse().ok()?, end.parse().ok()?);
            (start <= end && end < (1u64 << super::compute::CMD_SEQ_BITS)).then_some((start, end))
        }
        let (first, second) = value.split_once(',')?;
        let (first, second) = (window(first)?, window(second)?);
        (first.1 < second.0).then_some([first, second])
    }

    fn new(primary: Option<&str>, second: Option<&str>, windows: Option<&str>) -> Self {
        let primary = primary.and_then(Self::base);
        let gfx_windows = windows.and_then(Self::windows);
        let second = second.and_then(Self::base)
            .filter(|&base| primary != Some(base) && (windows.is_none() || gfx_windows.is_some()));
        Self { primary, second, gfx_windows }
    }

    #[inline]
    fn loss_window(&self, base: u64, cmd: u64) -> Option<usize> {
        if self.second != Some(base) {
            return None;
        }
        let Some(windows) = self.gfx_windows else { return Some(0) };
        if cmd >> super::compute::CMD_SEQ_BITS != 0xffff {
            return None;
        }
        let seq = super::compute::cmd_seq(cmd);
        windows.iter().position(|&(start, end)| (start..=end).contains(&seq))
    }
}

#[inline]
fn attachment_trace() -> &'static AttachmentTrace {
    static TRACE: std::sync::OnceLock<AttachmentTrace> = std::sync::OnceLock::new();
    TRACE.get_or_init(|| {
        if std::env::var("DS_LIVE_PRESENT_TRACE").as_deref() != Ok("1") {
            return AttachmentTrace::new(None, None, None);
        }
        AttachmentTrace::new(
            std::env::var("DS_LIVE_ATTACHMENT_BASE").ok().as_deref(),
            std::env::var("DS_LIVE_ATTACHMENT_SECOND_BASE").ok().as_deref(),
            std::env::var("DS_LIVE_ATTACHMENT_SECOND_GFX").ok().as_deref(),
        )
    })
}

#[inline]
pub(super) fn attachment_selected(base: u64) -> bool {
    attachment_trace().primary == Some(base)
}

#[inline]
pub(super) fn attachment_probe(base: u64, budget: &std::sync::atomic::AtomicUsize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    attachment_selected(base) && budget.load(Relaxed) < 16 && budget.fetch_add(1, Relaxed) < 16
}

#[inline]
pub(super) fn attachment_loss_enabled() -> bool {
    attachment_trace().second.is_some()
}

#[inline]
pub(super) fn attachment_loss_window(base: u64, cmd: u64) -> Option<usize> {
    attachment_trace().loss_window(base, cmd)
}

pub(super) struct AttachmentLossBudget([[std::sync::atomic::AtomicUsize; 2]; 2]);

impl AttachmentLossBudget {
    pub(super) const fn new() -> Self {
        Self([const { [const { std::sync::atomic::AtomicUsize::new(0) }; 2] }; 2])
    }

    fn counter(&self, window: usize, full: bool) -> &std::sync::atomic::AtomicUsize {
        &self.0[window][usize::from(full)]
    }

    #[inline]
    pub(super) fn available(&self, window: usize, full: bool) -> bool {
        self.counter(window, full).load(std::sync::atomic::Ordering::Relaxed) < 3
    }

    #[inline]
    pub(super) fn take(&self, window: usize, full: bool) -> bool {
        self.available(window, full)
            && self.counter(window, full).fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 3
    }
}

#[cfg(test)]
#[test]
fn attachment_loss_second_selector_and_budgets_are_independent() {
    let trace = AttachmentTrace::new(Some("0x100"), Some("200"), Some("12..18,80..100"));
    let gfx = |seq| At { queue: u32::MAX, seq, submit: 0, packet: 0 }.cmd();
    assert_eq!(trace.primary, Some(0x100));
    assert_eq!(trace.loss_window(0x100, gfx(12)), None);
    assert_eq!(trace.loss_window(0x200, gfx(11)), None);
    assert_eq!(trace.loss_window(0x200, gfx(12)), Some(0));
    assert_eq!(trace.loss_window(0x200, gfx(18)), Some(0));
    assert_eq!(trace.loss_window(0x200, gfx(19)), None);
    assert_eq!(trace.loss_window(0x200, gfx(80)), Some(1));
    assert_eq!(trace.loss_window(0x200, gfx(100)), Some(1));
    assert_eq!(trace.loss_window(0x200, gfx(101)), None);
    assert_eq!(trace.loss_window(0x200, 80), None);
    assert_eq!(trace.loss_window(0x200, u64::MAX), None);
    assert_eq!(AttachmentTrace::new(Some("100"), Some("100"), None).second, None);
    assert_eq!(AttachmentTrace::new(None, Some("0"), None).second, None);
    assert_eq!(AttachmentTrace::new(None, Some("200"), Some("0..12,12..20")).second, None);
    assert_eq!(AttachmentTrace::new(None, Some("200"), None).loss_window(0x200, 12), Some(0));

    let budget = AttachmentLossBudget::new();
    for _ in 0..3 {
        assert!(budget.take(0, false));
    }
    assert!(!budget.take(0, false));
    assert!(budget.take(0, true));
    assert!(budget.take(1, false));
    assert!(budget.take(1, true));
}

/// The command `c` with the register file `regs` in place of its own (every other field as it was): what a draw whose registers a
/// draw-layer record answered is prepared from (`drawlayer::answer::attempt`).
fn with_regs<'b>(c: &CommandCtx<'b>, regs: &'b Regs) -> CommandCtx<'b> {
    CommandCtx {
        queue: c.queue,
        submit: c.submit,
        seq: c.seq,
        opcode: c.opcode,
        at: c.at,
        payload: c.payload,
        regs,
        index_base: c.index_base,
        index_count: c.index_count,
        draw_indirect_base: c.draw_indirect_base,
        dispatch_indirect_base: c.dispatch_indirect_base,
        bases_unknown: c.bases_unknown,
        num_instances: c.num_instances,
        num_instances_set: c.num_instances_set,
        predicated: c.predicated,
        instance_ids: c.instance_ids,
    }
}

#[cfg(feature = "live5-timing")]
fn name_live_not_run() -> &'static str {
    super::live::name::LIVE_DRAW_NOT_RUN
}

/// G487 carry, draw level: what `check_unrun_reads` does with a read that follows a skipped writer, by book kind. A strict replay refuses by
/// the same name; a `--run-all` replay and a live call run the draw and note the reason, with the skipped command as its root.
#[cfg(test)]
mod carry_tests {
    use super::*;
    use crate::gpu::native_frame::images::Fixm3b1AttachmentRig as Rig;
    use crate::gpu::native_frame::issue::seam::{Io, LiveBook, Unrun, UnrunBook, fakes::{HoleList, NoShaders, NoteRecorder, OneRun}};

    const AT: At = At { queue: 0, submit: 0, seq: 3, packet: 0x40 };
    const READ: GuestRange = GuestRange { base: 0x10008, len: 4 };

    /// A draw with a vertex stage whose one tracked word is at `READ` (no pixel stage, no items).
    fn pair() -> StagePair {
        let mut vertex = StageIo::of_plan(1, &Default::default(), false);
        vertex.reads.push((READ.base, READ.len));
        StagePair {
            vertex, pixel: None, instance: Instance::NoSlot, header: None, slot_check: None,
            key: None, key_indirect: None, key_rt: None, key_rt_indirect: None, deferred: None,
            presence: 0, pixel_off: None, copy: false,
        }
    }

    /// `mode`: 0 a live call, 1 a strict replay, 2 a `--run-all` replay. `setup` puts what a skipped command wrote on the book (its command is 7).
    /// Returns the verdict, the reasons the draw was tainted by (kind, address, roots) and the holes booked.
    fn check(mode: u8, setup: impl FnOnce(&mut Unrun)) -> (Result<(), &'static str>, Vec<(String, u64, Vec<u64>)>, usize) {
        let mut rig = Rig::new(true);
        let arena = OneRun { base: 0x10_0000, bytes: vec![0; 0x1000], save_holes: Vec::new() };
        let (mut rec, mut holes) = (NoteRecorder(Vec::new()), HoleList::default());
        let shared = LiveBook::default();
        let mut delta = Unrun { run_all: mode == 2, ..Unrun::default() };
        delta.cmd = 7;
        setup(&mut delta);
        let pair = pair();
        let result = {
            let mut cx = if mode == 0 {
                Ctx::live_call(Io { arena: &arena, rec: &mut rec, holes: &mut holes }, rig.images(), &NoShaders, UnrunBook::live_call(&shared, &mut delta))
            } else {
                Ctx::replay(Io { arena: &arena, rec: &mut rec, holes: &mut holes }, rig.images(), &NoShaders, &mut delta)
            };
            check_unrun_reads::<false>(&mut cx, AT, &pair, [&[], &[]], &Issue::Auto(3), None, None, None)
        };
        let reasons = delta.taint.cur.iter().map(|r| (r.kind.clone(), r.addr, r.roots.clone())).collect();
        (result, reasons, holes.0.len())
    }

    fn written(delta: &mut Unrun) {
        delta.note(GuestRange { base: 0x10000, len: 16 });
    }

    /// A live draw whose stage reads bytes a skipped command wrote runs: no refusal, no hole, one reason with that command as its root.
    /// A live draw with an unknown writer on the book runs too, with the address-0 reason. A clean live draw notes nothing.
    #[test]
    fn carry_a_live_draw_after_a_skipped_writer_runs_with_the_reason_and_its_root() {
        let (result, reasons, holes) = check(0, written);
        assert_eq!(result, Ok(()));
        assert_eq!(reasons, vec![(refusal::UNRUN_WRITER_READ.to_string(), READ.base, vec![7u64])]);
        assert_eq!(holes, 0);

        let (result, reasons, holes) = check(0, |delta| delta.raise("test_unknown_writer"));
        assert_eq!(result, Ok(()));
        let kinds: Vec<_> = reasons.iter().map(|(kind, addr, _)| (kind.as_str(), *addr)).collect();
        assert_eq!(kinds, vec![(refusal::UNRUN_WRITER_READ, 0)]);
        assert_eq!(holes, 0);

        let (result, reasons, holes) = check(0, |_| {});
        assert_eq!(result, Ok(()));
        assert!(reasons.is_empty() && holes == 0, "a clean live draw is untouched: {reasons:?}");
    }

    /// Must change nothing: a strict replay refuses by the same name and notes no reason; a `--run-all` replay runs the draw tainted by it.
    #[test]
    fn carry_a_strict_replay_still_refuses_and_a_run_all_replay_is_tainted_as_before() {
        let (result, reasons, _) = check(1, written);
        assert_eq!(result, Err(refusal::UNRUN_WRITER_READ));
        assert!(reasons.is_empty(), "{reasons:?}");

        let (result, reasons, _) = check(2, written);
        assert_eq!(result, Ok(()));
        assert!(reasons.iter().any(|(kind, addr, roots)| kind == refusal::UNRUN_WRITER_READ && *addr == READ.base && roots == &[7u64]), "{reasons:?}");
    }

    /// The error a carrying call's unrun-read check ends with, by call mode (0 a live call, 2 a `--run-all` replay): the verdict and the kinds of
    /// the taint reasons it left.
    fn ended_with(mode: u8, err: Option<&'static str>) -> (Result<(), &'static str>, Vec<String>) {
        let mut rig = Rig::new(true);
        let arena = OneRun { base: 0x10_0000, bytes: vec![0; 0x1000], save_holes: Vec::new() };
        let (mut rec, mut holes) = (NoteRecorder(Vec::new()), HoleList::default());
        let shared = LiveBook::default();
        let mut delta = Unrun { run_all: mode == 2, ..Unrun::default() };
        let result = {
            let mut cx = if mode == 0 {
                Ctx::live_call(Io { arena: &arena, rec: &mut rec, holes: &mut holes }, rig.images(), &NoShaders, UnrunBook::live_call(&shared, &mut delta))
            } else {
                Ctx::replay(Io { arena: &arena, rec: &mut rec, holes: &mut holes }, rig.images(), &NoShaders, &mut delta)
            };
            cx.unrun.taint_begin();
            carried_error(&mut cx, err)
        };
        (result, delta.taint.cur.iter().map(|r| r.kind.clone()).collect())
    }

    /// Fixlist L4 (owner G488, unit FW2): under carry an error that is a missing proof (`resolve::carries`) is a taint and the draw runs; an
    /// error that is not one (a descriptor that could not be decoded: nothing to build) still refuses by its own name; no error is no change.
    #[test]
    fn carry_an_error_that_is_a_proof_name_is_a_taint_and_any_other_error_still_refuses() {
        for mode in [0u8, 2] {
            assert_eq!(ended_with(mode, Some("image_contents_unproven")), (Ok(()), vec!["image_contents_unproven".to_string()]), "mode {mode}");
            assert_eq!(ended_with(mode, Some("buffer_empty")), (Err("buffer_empty"), Vec::new()), "mode {mode}");
            assert_eq!(ended_with(mode, Some("image_unresolved")), (Err("image_unresolved"), Vec::new()), "the wrappers are not proof names");
            assert_eq!(ended_with(mode, None), (Ok(()), Vec::new()), "mode {mode}");
        }
    }
}

/// The command a draw-layer answer prepares a draw from (owner G488, unit FW): tests in their own file.
#[cfg(test)]
mod feed_ctx_tests;
