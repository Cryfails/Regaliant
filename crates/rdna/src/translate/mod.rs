//! RDNA (gfx10) -> SPIR-V translation.
//!
//! Ported from the earlier native port's GCN translator and re-keyed by gfx10
//! instruction names. Execution model: each SPIR-V invocation emulates one
//! hardware lane as a wave of one. Scalar registers are per-invocation copies
//! (scalar inputs are uniform, so the copies agree across lanes); EXEC/VCC and
//! compare masks keep this lane's bit in bit 0. VALU results are written only
//! when the lane is active. Branchy programs run in a loop + switch
//! dispatcher over basic blocks. Cross-lane operations within 32 lanes (DPP
//! rows, permlane, swizzles) use subgroup operations; wave64 operations that
//! cross 32-lane halves are approximated and reported as warnings.
//!
//! Hardware lanes of a wave execute in lockstep, and shaders rely on it:
//! lanes exchange data through LDS without barriers. Invocations do not run
//! in lockstep, so LDS accesses get workgroup barriers wherever another
//! lane's earlier access could conflict (in blocks every invocation executes
//! alike).
//!
//! Programs whose loops nest (each loop a contiguous address range from its
//! header to its last back edge, entered only at the header) need no
//! dispatcher: their blocks are emitted in address order, each run when the
//! next address is its start, and each loop range as a structured loop that
//! repeats while the next address is its header (an invocation's path visits
//! the blocks of one iteration in increasing order; exits, early ends and
//! jumps to an outer header fall through the remaining guards). The driver
//! then sees structured control flow instead of one loop over a switch.
//! Others (overlapping or irreducible loops) keep the dispatcher. Compute programs that use LDS run in *lockstep mode* when their
//! workgroup is a single wave, or when no scalar value can differ between
//! its waves (no v_readlane / v_readfirstlane, no wave id): lane-dependent
//! branches are decided for the whole workgroup by a vote (as the hardware
//! decides them for each wave), so every block is uniform and all LDS
//! accesses are ordered. With several waves a wave whose lanes are all
//! inactive runs a region with EXEC empty instead of skipping it.
//! Single-wave compute programs that read compare masks as values (ballots
//! they store or count: [`crate::wavemask::reads_mask_values`]) run in
//! lockstep mode as well, with or without LDS.
//!
//! Outside lockstep mode invocations that took different paths reach a
//! uniform block after different numbers of dispatcher steps, so the
//! workgroup barriers placed there (LDS ordering, wave64 lane exchanges,
//! s_barrier) would be different dynamic instances: invalid in Vulkan, and on
//! NVIDIA a warp whose threads arrive at different steps passes the barrier
//! early (a 64-lane luminance reduction raced and the exposure came out
//! wrong, depending on timing). Such blocks are *sync blocks*: the dispatcher
//! runs in rounds, and an invocation that reaches a sync block after other
//! blocks of its round ends the round there; every invocation then starts
//! the next round at that block together (see `emit_dispatch_loop`).
//!
//! Single-wave lockstep programs run in *wave-mask mode*: lane masks (EXEC,
//! VCC, compare results) have the hardware layout, bit i for lane i, so
//! masks used as values (ballots kept in LDS, counted, scanned with s_ff1)
//! and the scalar state derived from them agree across invocations, and
//! branches need no votes. A compare computes its own lane's bit; a ballot
//! through workgroup memory completes the mask wherever it may be read as a
//! whole (see [`crate::wavemask`]); elsewhere an invocation keeps a partial
//! mask whose own bit is right.
//!
//! *Subgroup waves* (`Spec::sg_waves`) run wave-mask mode per subgroup, for
//! wave64 programs without LDS whose results do not depend on how many lanes
//! a wave has (the runtime lists them, each checked by reading its code):
//! each subgroup is a wave of its own, its invocations lanes 0 to its size
//! - 1 (`SubgroupLocalInvocationId`), the wave's other lanes absent (their
//! mask bits 0, lane reads of them 0). Subgroup ballots complete the masks,
//! and no workgroup barrier is needed.

mod active;
mod alu;
#[cfg(test)]
mod batchshrink;
pub mod cbpack;
pub mod export_class;
pub mod floatmode;
pub mod fmtplan;
pub mod preflight;
pub mod gs;
pub mod tess;
mod mem;
mod psinput;
mod roll;
pub mod partial_tail;
pub mod meshgs;
pub mod lodfeed;
pub mod emission_seal;
pub mod sgframe;
#[path = "native_lowering/workgroup.rs"]
mod native_workgroup;
pub use sgframe::{translate_for_stage, translate_in_frame, SgFrame};
pub mod pops;
/// The merged wave info (s3) the NGG vertex stage starts with (`mem::stage_inputs`): the native cover proof reads the program's EXEC set-up from it.
pub use mem::{export_writes_nothing, exports_no_write, mrtz_alpha, stencil_export_uniform, EXPORT_ENABLE_EMPTY_COLOR_NO_WRITE, NGG_WAVE_INFO};
#[cfg(any(test, feature = "swz-marks-unrolled"))]
pub use mem::set_swz_marks_unrolled;
pub mod native;
pub mod posexport;
pub mod psout;
pub mod semantic;
mod waveor;
mod wlane;
pub mod what_if;
use what_if::{Visit, pops_checks::Observer};

use crate::seal::{Evaluation, EvaluationPolicy, Input, Off, On, WitnessBatch};
use what_if::emit_checks as emit;
pub(crate) use what_if::emit_checks::{EmissionHook, NoEmissionVisits};
use crate::analysis::{Plan, ResKind};
use crate::{Enc, Inst};
use rspirv::binary::Assemble;
use rspirv::dr::{Builder, Operand};
use rspirv::spirv::{self, BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, StorageClass, Word};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use crate::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    /// NGG primitive shader (merged ES/GS) run as a Vulkan vertex shader:
    /// per-vertex work only; primitive exports are dropped.
    Vertex,
    Fragment,
    Compute,
    /// NGG primitive shader with a geometry stage (ES+GS, `VGT_SHADER_STAGES_EN.GS_EN`) run as one Vulkan mesh shader workgroup of one wave
    /// (`meshgs`): its exports are the mesh outputs, its allocation request the mesh output counts. Appended after `Compute` so the stages
    /// that exist keep their identity.
    MeshGs(MeshOut),
    /// The domain program of a tessellation draw (the game's NGG passthrough form of a domain shader, `OC_LDS_EN` 1) run as a Vulkan
    /// tessellation evaluation shader (`translate::tess`): its work is the vertex stage's (positions and parameter exports), its inputs
    /// are the tessellator's coordinates, the patch id and the words the control stage forwards (`tess::PATCH_WORDS`).
    TessEval,
}

/// The primitive class a geometry program emits (`VGT_GS_OUT_PRIM_TYPE.OUTPRIM_TYPE` 0, 1 and 2): the mesh shader's output primitive mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MeshOut {
    Points,
    Lines,
    Triangles,
}

impl MeshOut {
    /// The vertex indices of one output primitive.
    pub const fn indices(self) -> u32 {
        match self {
            MeshOut::Points => 1,
            MeshOut::Lines => 2,
            MeshOut::Triangles => 3,
        }
    }
}

impl Stage {
    /// A stage that runs as a workgroup of invocations with workgroup memory and barriers: compute and the mesh form of the geometry stage.
    #[inline]
    pub const fn is_group(self) -> bool {
        matches!(self, Stage::Compute | Stage::MeshGs(_))
    }

    /// A small number of the stage that is the same one the enum's discriminant gave before the mesh form had a payload (Vertex 0, Fragment 1,
    /// Compute 2); the mesh forms follow (3 points, 4 lines, 5 triangles); the tessellation evaluation stage follows (6).
    #[inline]
    pub const fn index(self) -> u8 {
        match self {
            Stage::Vertex => 0,
            Stage::Fragment => 1,
            Stage::Compute => 2,
            Stage::MeshGs(MeshOut::Points) => 3,
            Stage::MeshGs(MeshOut::Lines) => 4,
            Stage::MeshGs(MeshOut::Triangles) => 5,
            Stage::TessEval => 6,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImageDim {
    D1,
    D2,
    D3,
    Cube,
    D1Array,
    D2Array,
    D2Msaa,
    D2MsaaArray,
    CubeArray,
    /// Compute: a sampled resource its instructions address as 3D, bound
    /// with a 3D or a 2D texture (the title binds 2D textures where an
    /// effect's program samples a 3D one: its dispatches alternated between
    /// two pipelines). The shader holds a 3D and a 2D variable
    /// (`BindingKind::Image`, `BindingKind::ImageAlt`) and picks by the T#'s
    /// TYPE when it runs; a 2D texture is addressed at (x, y), as the
    /// hardware's address unit does. The runtime binds the other one null.
    D3OrD2,
}

impl ImageDim {
    /// From a T# TYPE field (word3[31:28]) and its layer count (cube
    /// descriptors count faces: more than 6 make a cube array).
    pub fn from_type(t: u32, layers: u32) -> Option<ImageDim> {
        Some(match t {
            8 => ImageDim::D1,
            9 => ImageDim::D2,
            10 => ImageDim::D3,
            11 if layers > 6 => ImageDim::CubeArray,
            11 => ImageDim::Cube,
            12 => ImageDim::D1Array,
            13 => ImageDim::D2Array,
            14 => ImageDim::D2Msaa,
            15 => ImageDim::D2MsaaArray,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NumClass {
    Float,
    Sint,
    Uint,
    /// An unfiltered image resource (a load, store, atomic, size query or plain gather: `MimgFacts::class_agnostic`)
    /// whose number class only the bound T# names: the MIMG instruction has no number-type field and the type is the
    /// T#'s format (RDNA 2 ISA, section 8.2.6, Table 45: DATA_FORMAT/NUM_FORMAT, bits 60:52). The shader declares the
    /// float, sint and uint variables of the image on one binding and picks one by the class dword the draw writes into
    /// the resource's info block ([`IMAGE_CLASS_INFO`]; 0 float, 1 sint, 2 uint). Vulkan (chapters/interfaces.adoc,
    /// Shader Interface Matching): "If multiple shader variables are declared with the same set and binding values, and
    /// with the same underlying descriptor type, they can all be statically used within the same shader"; the format
    /// against the Sampled Type is checked per access (VUID-vkCmdDraw-viewType-07752 / 07753 family), and only the
    /// variable of the bound view's class is executed. Never an image the code samples with a filter or a comparison. An image
    /// table (bindless form) of this class has each entry name its own class ([`TABLE_CLASS_SHIFT`]).
    Any,
}

/// An entry of the table block of an image table of no one class ([`NumClass::Any`], bindless form) holds the bindless index of the
/// entry's view in its low bits and the class of the view (0 float, 1 sint, 2 uint, [`NumClass::code`]) from this bit up: the shader
/// reads the entry's class from the entry itself, so one translation serves a table whose entries are of any classes.
pub const TABLE_CLASS_SHIFT: u32 = 30;

/// Which dword of an image resource's info block holds the class of a [`NumClass::Any`] resource (the block's dword 1 is
/// a buffer's stride and is not read for an image).
pub const IMAGE_CLASS_INFO: u32 = 1;

/// Dword 1 of a formatted buffer resource's bind block (`Spec::bindless`): bits 0 to 3 the class code of a texel buffer the code gave
/// no class (`NumClass::Any`: 0 float, 1 sint, 2 uint), bits `FMT_SWIZZLE_SHIFT` and up the V#'s DST_SEL xor [`FMT_IDENTITY_SEL`] (RDNA 2
/// ISA, Table 37: 0 the constant 0, 1 the constant 1, 4 to 7 the components R, G, B, A), which the load applies when it is not 0.
pub const FMT_SWIZZLE_SHIFT: u32 = 4;
/// The 12 bits of the swizzle word, and where the elements a texel view starts before the V#'s range begin (bits `FMT_LEAD_SHIFT` and
/// up: the alignment Vulkan wants of a view's offset, `fmtbuf::view_lead`; the load adds them to its texel index).
pub const FMT_SWIZZLE_MASK: u32 = 0xFFF;
pub const FMT_LEAD_SHIFT: u32 = 16;
/// The elements a texel view starts early are the 14 bits from `FMT_LEAD_SHIFT` (bits 16 to 29).
pub const FMT_LEAD_MASK: u32 = 0x3FFF;
/// Bit 30 of the bind word: the resource's V# does not check the byte offset (RDNA2 ISA 8.1, Table 35, OOB_SELECT 1 and 2, `Vsharp::unchecked`).
/// What the hardware reads for such a V# is the memory at the base plus the offsets the program forms (Table 35), so the engine binds, for
/// every access form (the view's range, the raw buffer, the vertex binding's size, the address entry's range), the bytes the program's own
/// address math reaches where that is proven (`fmtbuf::unchecked_binding`), and the guest-memory arena run behind the V#'s base where it is
/// not; only a lane that leaves what was bound names itself to the refusal ring (`ring::CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT`). A vertex
/// attribute's lane is tested by the element it fetches: the stride, the bound bytes and the element's bytes are dwords 1, 2 and 3 of the
/// resource's info block (written by the draw for such a V#).
pub const FMT_UNCHECKED: u32 = 1 << 30;
/// Bit 31 of the bind word (`FMT_SRGB_BIT` is the bit's number): the vertex attribute of the resource is the UNORM unit's value of an sRGB V#
/// and the load decodes it (Vulkan has no sRGB vertex format: the card's vertex unit gives the UNORM value, the shader applies the sRGB
/// transfer function of the Khronos Data Format Specification, section "sRGB transfer functions", to R, G and B).
pub const FMT_SRGB_BIT: u32 = 31;
/// Bit 3 of the bind block's dword 1 (`fmtbuf::bind_word_raw`): the texel buffer resource is read and written as a raw buffer, by
/// device address, with the format's own unpack and pack in the shader (`fmtplan::RawKind`; the card offers no texel buffer of the
/// V#'s format for the use). The layout of the format is in bits `FMT_RAW_SHIFT` and up (`fmtplan::raw_word`, which ends below bit 30);
/// there are no view elements to start before (the lead field is not used).
pub const FMT_RAW: u32 = 8;
pub const FMT_RAW_SHIFT: u32 = 16;
/// The DST_SEL that selects R, G, B, A (4, 5, 6, 7 in 3-bit fields).
pub const FMT_IDENTITY_SEL: u32 = 0xFAC;

impl NumClass {
    /// The class the draw writes for a bound T#: 0 float, 1 sint, 2 uint.
    pub fn code(self) -> u32 {
        match self {
            NumClass::Float | NumClass::Any => 0,
            NumClass::Sint => 1,
            NumClass::Uint => 2,
        }
    }
}

/// How the MIMG instructions of a program use one image resource (RDNA 2 ISA, section 13.7 "Vector Memory Image Format",
/// and the MIMG opcode names).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MimgFacts {
    /// The dimensions the instructions name (the MIMG DIM field).
    pub dims: std::collections::BTreeSet<u8>,
    /// A filtered sample (`image_sample*` without a compare): the view's format must be a floating point or normalized one.
    pub filtered: bool,
    /// A depth-comparison sample or gather (`_c_`).
    pub compared: bool,
    /// How many arrayed instructions (DIM 4 1D array, DIM 5 2D array, DIM 7 multisampled 2D array) of the resource have a slice operand the code does not
    /// prove is 0 in every lane that runs them (`analysis::Plan::slice_zero`): each clamps its slice to the view's layers, Vulkan's layer selection
    /// (`mem::slice_clamp`; the census row `slice_clamped`). Every form is covered: a sample or gather by the sampler, a load, a store
    /// or an atomic by the clamp the translation makes, a resource info or a LOD query reads no slice.
    pub slice_clamped: u32,
    /// An atomic (`image_atomic_*`): the number class it needs of the image, `Sint` where some atomic is a signed min or max and
    /// `Uint` for the rest (SPIR-V `OpAtomic*` on an `OpImageTexelPointer` takes a 32-bit one-component integer image: format
    /// R32ui or R32i, Vulkan "Image Format" of OpTypeImage in the SPIR-V environment appendix).
    pub atomic: Option<NumClass>,
    /// Some atomic of the resource returns the value the memory held (`glc`, MIMG dword 0 bit 13: RDNA2 ISA, MIMG "GLC: ... for atomics, return pre-op
    /// value to VGPRs"). False when no atomic returns one, or there is none.
    pub atomic_returns: bool,
    /// Some instruction of the resource writes it (`image_store*`, `image_atomic_*`): the stage reaches it through a storage descriptor, not a
    /// sampled one, which is the use a view of a 3D image as 2D asks its device feature for (`declared_view_offered`).
    pub stored: bool,
}

impl MimgFacts {
    /// The image has no filtered sample, no comparison and no atomic: its class is the bound T#'s (`NumClass::Any`).
    pub fn class_agnostic(&self) -> bool {
        !self.filtered && !self.compared && self.atomic.is_none()
    }
}

/// The instruction-side facts of every image resource of the plan (kind `Image` or `ImageTable`), by resource index. The one
/// reading the shader store's enumerator, the translator and the draw share.
pub fn mimg_facts(insts: &[Inst], plan: &Plan) -> std::collections::BTreeMap<usize, MimgFacts> {
    let mut out: std::collections::BTreeMap<usize, MimgFacts> = plan
        .resources
        .iter()
        .enumerate()
        .filter(|(_, r)| matches!(r.kind, ResKind::Image | ResKind::ImageTable))
        .map(|(i, _)| (i, MimgFacts::default()))
        .collect();
    for inst in insts {
        if inst.enc != Enc::Mimg {
            continue;
        }
        let Some(&(r, _)) = plan.inst_res.get(&inst.pc) else { continue };
        let Some(facts) = out.get_mut(&r) else { continue };
        facts.dims.insert(inst.mimg_dim() as u8);
        let name = inst.name().unwrap_or("");
        facts.stored |= name.starts_with("image_store") || name.starts_with("image_atomic_");
        if matches!(inst.mimg_dim(), 4 | 5 | 7) && !plan.slice_zero.get(&inst.pc).copied().unwrap_or(false) {
            facts.slice_clamped += 1;
        }
        if let Some(op) = name.strip_prefix("image_atomic_") {
            let signed = matches!(op, "smin" | "smax");
            facts.atomic = Some(if signed || facts.atomic == Some(NumClass::Sint) { NumClass::Sint } else { NumClass::Uint });
            facts.atomic_returns |= inst.glc();
        }
        let compare = name.trim_start_matches("image_sample").trim_start_matches("image_gather4").split('_').any(|m| m == "c");
        if name.starts_with("image_sample") || name.starts_with("image_gather4") {
            if compare {
                facts.compared = true;
            } else if name.starts_with("image_sample") && name != "image_get_lod" {
                facts.filtered = true;
            }
        }
    }
    out
}

/// The resources of a graphics stage whose spec is `NumClass::Any`: the plain images (not tables) the code names a
/// dimension of and neither samples with a filter nor compares. Ascending resource indices.
pub fn class_agnostic_images(insts: &[Inst], plan: &Plan) -> Vec<usize> {
    mimg_facts(insts, plan)
        .into_iter()
        .filter(|(i, f)| plan.resources[*i].kind == ResKind::Image && !f.dims.is_empty() && f.class_agnostic())
        .map(|(i, _)| i)
        .collect()
}

/// Whether a 2D T# (TYPE 9) read by instructions that all name the 2D-array dimension (DIM 5) is read as the one-layer 2D array of
/// its own layer: RDNA 2 ISA, Table 45 lists a last slice, `depth`, and a first slice, `base array`, for the array types only, so a
/// 2D T# has no slice but its one layer, and Vulkan, textures.adoc, layer selection: "layer = clamp(RNE(coord), 0, layerCount - 1)"
/// (the view's layers), so a 2D-array view of layerCount 1 reads its layer 0 for every slice. Every slice the code does not prove is
/// 0 takes that clamp (`mem::slice_clamp`), so the rule needs no run-time check and holds in every layout (a layout without the
/// refusal ring, a batched translation) and for every form of instruction, a sample, a load, a store or an atomic. Any other case
/// stays `image_type_not_dim`.
pub fn array_view_of_2d(dim: ImageDim, f: &MimgFacts) -> bool {
    dim == ImageDim::D2 && f.dims.len() == 1 && declared_view(dim, f) == Some(ImageDim::D2Array)
}

/// What the view of a T#'s image as another dimension asks of the image's creation and of the device (`view_need`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ViewNeed {
    /// Nothing beyond the image's own type: Vulkan, "Image View Type" compatibility table (resources chapter): a 2D image has 2D and
    /// 2D-array views, a 1D image 1D and 1D-array views, and a view of an array image may select one layer (`layerCount` 1 at the
    /// T#'s base array).
    Plain,
    /// The image is made with `VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT` (VUID-VkImageViewCreateInfo-image-01003), has a square extent and a layer
    /// count that is a multiple of 6 (VkImageCreateInfo valid usage for the flag), and the device offers `imageCubeArray`
    /// (VUID-VkImageViewCreateInfo-viewType-01004). The layer count is the bound T#'s and is asked where the view is made.
    CubeCompatible,
    /// A 2D view of a 3D image (VUID-VkImageViewCreateInfo-image-06728): the image is made with `VK_IMAGE_CREATE_2D_VIEW_COMPATIBLE_BIT_EXT`
    /// (or `2D_ARRAY_COMPATIBLE`), the view has one level (VUID-VkImageViewCreateInfo-image-04970), and as a descriptor the device offers
    /// `VK_EXT_image_2d_view_of_3d`: `sampler2DViewOf3D` for a sampled use, `image2DViewOf3D` for a storage use (`ViewOffer`).
    TwoDOfThreeD,
}

/// What the device offers for views of an image as another type, from its reported Vulkan features: `imageCubeArray`, and the two features of
/// `VK_EXT_image_2d_view_of_3d` (`VkPhysicalDeviceImage2DViewOf3DFeaturesEXT::sampler2DViewOf3D` and `::image2DViewOf3D`). The caller fills it
/// from the device's report; nothing here asks a device, so a made-up report decides the same way on any card.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ViewOffer {
    pub cube_array: bool,
    pub sampled_2d_of_3d: bool,
    pub storage_2d_of_3d: bool,
}

/// Why no view of the T#'s image as the dimension the code names is made (`declared_view_offered`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ViewRefusal {
    /// No Vulkan view type of the T#'s image type is the code's dimension (a 1D, 3D, or multisampled image read as another family), or the
    /// code names several dimensions none of which is the T#'s. The Vulkan source of each pair is `view_source`.
    NoView,
    /// The code reads a 3D image as a 2D array: Vulkan has such a view (`VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT`) for attachments only, and a
    /// descriptor refuses it (`VUID-VkDescriptorImageInfo-imageView-06712`: "imageView must not be a 2D array image view created from a 3D image").
    TwoDArrayOfThreeD,
    /// The code names a cube dimension and the device does not offer `imageCubeArray`.
    CubeArrayUnoffered,
    /// The code reads a 3D image as 2D through a sampled descriptor and the device does not offer `sampler2DViewOf3D`.
    SampledTwoDOfThreeDUnoffered,
    /// The code writes a 3D image through a 2D storage descriptor and the device does not offer `image2DViewOf3D`.
    StorageTwoDOfThreeDUnoffered,
}

impl ViewRefusal {
    /// The name the census counts the refusal under (`image_view_<case>`).
    pub fn name(self) -> &'static str {
        match self {
            ViewRefusal::NoView => "image_view_none",
            ViewRefusal::TwoDArrayOfThreeD => "image_view_2d_array_of_3d",
            ViewRefusal::CubeArrayUnoffered => "image_view_cube_array_unoffered",
            ViewRefusal::SampledTwoDOfThreeDUnoffered => "image_view_sampled_2d_of_3d_unoffered",
            ViewRefusal::StorageTwoDOfThreeDUnoffered => "image_view_storage_2d_of_3d_unoffered",
        }
    }
}

/// The view types Vulkan can make of an image whose T# has dimension `from` as a view of dimension `to`, and what that needs (None: Vulkan
/// has no such view, `view_source` names the line that says so). VkImageViewCreateInfo valid usage and its "Image Type and Image View Type
/// Compatibility" table (resources chapter, Table 2):
///
/// * 2D to 2D array, 2D array to 2D (one layer at the T#'s base array), 1D array to 1D, multisampled 2D array to multisampled 2D: `Plain`.
/// * 1D to 1D array and multisampled 2D to multisampled 2D array: `Plain` too (a view of layerCount 1; the translation clamps the slice of such an
///   instruction to that one layer, `mem::slice_clamp`, DIM 4 and DIM 7 as DIM 5).
/// * A cube or cube-array T# is a 2D-array image made cube compatible: its 2D and 2D-array views are `Plain`, and a cube is a cube array
///   view of 6 layers and the other way round (`Plain`: the image is already cube compatible).
/// * A 2D-array image as a cube array (6 layers or a multiple of 6): `CubeCompatible`.
/// * A 3D image as a 2D view: `TwoDOfThreeD`. A 3D image as a 2D-array view is `ViewRefusal::TwoDArrayOfThreeD` (not here: it is a view Vulkan makes for
///   attachments, and no descriptor takes it).
/// * 1D family against 2D or 3D, 3D against anything else, and 2D family as 3D or 1D: none.
pub fn view_need(from: ImageDim, to: ImageDim) -> Option<ViewNeed> {
    use ImageDim::*;
    Some(match (from, to) {
        (a, b) if a == b => ViewNeed::Plain,
        (D2, D2Array) | (D2Array, D2) | (D1, D1Array) | (D1Array, D1) | (D2Msaa, D2MsaaArray) | (D2MsaaArray, D2Msaa) => ViewNeed::Plain,
        (Cube | CubeArray, D2 | D2Array) | (Cube, CubeArray) | (CubeArray, Cube) => ViewNeed::Plain,
        (D2Array, CubeArray | Cube) => ViewNeed::CubeCompatible,
        (D3, D2) => ViewNeed::TwoDOfThreeD,
        _ => return None,
    })
}

/// The Vulkan source line that says there is no view of an image whose T# has dimension `from` as dimension `to` (`view_need` is None), as text for the
/// census and the report; None where `view_need` names a view or the pair is `ViewRefusal::TwoDArrayOfThreeD`. Local copies: `vulkan-spec-r18/resources.txt`
/// (Table 2 and the VkImageViewCreateInfo valid usage under it) and `covspips6-vk/spirvenv.adoc` (VUID-RuntimeSpirv-samples-08725, 08726).
pub fn view_source(from: ImageDim, to: ImageDim) -> Option<&'static str> {
    use ImageDim::*;
    if view_need(from, to).is_some() || (from == D3 && to == D2Array) {
        return None;
    }
    let one_d = |d| matches!(d, D1 | D1Array);
    let msaa = |d| matches!(d, D2Msaa | D2MsaaArray);
    let cube = |d| matches!(d, Cube | CubeArray);
    Some(match (from, to) {
        (f, t) if msaa(f) != msaa(t) => "VUID-RuntimeSpirv-samples-08725 and -08726: an OpTypeImage with MS operand 0 is bound to an image of one sample, and one with MS operand 1 to an image of more (covspips6-vk/spirvenv.adoc); a view keeps its image's sample count, so no view changes it; and VUID-VkImageViewCreateInfo-image-04972: an image of more than one sample has a view of type 2D or 2D_ARRAY only (resources.txt, VkImageViewCreateInfo valid usage)",
        (f, t) if one_d(f) && !one_d(t) => "Table 2, Image Type and Image View Type Compatibility Requirements (resources.txt): view types 2D, 2D_ARRAY, CUBE, CUBE_ARRAY and 3D list the image types 2D and 3D, 2D, 2D and 3D, 2D and 3D, never VK_IMAGE_TYPE_1D",
        (f, t) if one_d(t) && !one_d(f) => "Table 2 (resources.txt): view types 1D and 1D_ARRAY list the image type 1D only",
        (_, D3) => "Table 2 (resources.txt): view type 3D lists the image type 3D only",
        (D3, t) if cube(t) => "Table 2 and VUID-VkImageViewCreateInfo-image-01003 (resources.txt): view types CUBE and CUBE_ARRAY list the image type 2D only, and need an image made with CUBE_COMPATIBLE, which is a 2D image flag (VUID-VkImageCreateInfo-flags-00949)",
        (D3, _) => "Table 2 (resources.txt): a 3D image has the view types 2D (with 2D_VIEW_COMPATIBLE or 2D_ARRAY_COMPATIBLE), 2D_ARRAY (2D_ARRAY_COMPATIBLE) and 3D only",
        (D2, t) | (D2Array, t) if cube(t) => "VUID-VkImageViewCreateInfo-viewType-02960 and -02961 (resources.txt): a cube view has 6 layers and a cube array view a multiple of 6, and VUID-VkImageCreateInfo-flags-08866: CUBE_COMPATIBLE needs arrayLayers of 6 or more; a one-layer 2D image has no such view",
        _ => "Table 2 (resources.txt): the image type of this T# is not in the view type's row",
    })
}

/// The dimension the code reads a T# of dimension `dim` as, when Vulkan can view the T#'s image as it (RDNA 2 ISA, MIMG DIM names the
/// dimension of the resource constant; the stage declares the image variable of that dimension and the draw views the T#'s image so). None:
/// the code names no dimension, names several that are not the T#'s, or no view gives the T#'s image that dimension (`view_need`).
///
/// * The code names the T#'s own dimension (any of the dimensions it names is one the T# type has, `dims_of_mimg`): that dimension, the same
///   view as ever; a 2D T# the code reads with both DIM 2D and DIM 2D-array is the 2D view and its array slice clamps to the one layer.
/// * Otherwise the code names one dimension, and the view is of it when `view_need(dim, it)` has one: a 2D T# as a one-layer 2D array
///   (`array_view_of_2d`), a 2D-array T# as a 2D view of its base layer, a cube as 2D or 2D array, a 3D as 2D, a 2D-array as cube array, a 1D as a one-layer
///   1D array, a multisampled 2D as a one-layer multisampled 2D array, and the other way round for the arrays.
///   The cube dimension names the cube array (the stage's one form: `table_form`).
///
/// Which dimensions a device offers is `declared_view_offered`'s.
pub fn declared_view(dim: ImageDim, f: &MimgFacts) -> Option<ImageDim> {
    declared_target(dim, f).ok()
}

/// `declared_view` with the reason where there is none.
fn declared_target(dim: ImageDim, f: &MimgFacts) -> Result<ImageDim, ViewRefusal> {
    if f.dims.is_empty() {
        return Err(ViewRefusal::NoView);
    }
    if f.dims.iter().any(|&d| dims_of_mimg(d).contains(&dim)) {
        return Ok(dim);
    }
    let [d] = f.dims.iter().copied().collect::<Vec<_>>()[..] else { return Err(ViewRefusal::NoView) };
    let to = if d == 3 { ImageDim::CubeArray } else { dims_of_mimg(d)[0] };
    if dim == ImageDim::D3 && to == ImageDim::D2Array {
        return Err(ViewRefusal::TwoDArrayOfThreeD);
    }
    view_need(dim, to).ok_or(ViewRefusal::NoView)?;
    Ok(to)
}

/// `declared_view` under what the device offers: the dimension the stage reads the T# as, or the named refusal (`ViewRefusal::name`). The
/// 3D read as 2D asks the device's `VK_EXT_image_2d_view_of_3d` feature for the descriptor the stage uses (`MimgFacts::stored`: storage, else
/// sampled), and a 2D array read as a cube array asks `imageCubeArray`; a made-up `ViewOffer` decides the same on every device.
pub fn declared_view_offered(dim: ImageDim, f: &MimgFacts, offer: &ViewOffer) -> Result<ImageDim, ViewRefusal> {
    let to = declared_target(dim, f)?;
    if to == dim {
        return Ok(to);
    }
    match view_need(dim, to) {
        Some(ViewNeed::TwoDOfThreeD) if f.stored && !offer.storage_2d_of_3d => Err(ViewRefusal::StorageTwoDOfThreeDUnoffered),
        Some(ViewNeed::TwoDOfThreeD) if !f.stored && !offer.sampled_2d_of_3d => Err(ViewRefusal::SampledTwoDOfThreeDUnoffered),
        Some(ViewNeed::CubeCompatible) if !offer.cube_array => Err(ViewRefusal::CubeArrayUnoffered),
        Some(_) => Ok(to),
        None => Err(ViewRefusal::NoView),
    }
}

/// The image dimensions a MIMG DIM field allows (RDNA 2 ISA, MIMG DIM: "Set to bits [3:1] of the resource type field";
/// `ImageDim::from_type`): the cube dimension is a cube and a cube array, which only the bound T#'s layer count tells apart.
pub fn dims_of_mimg(dim: u8) -> Vec<ImageDim> {
    match dim {
        0 => vec![ImageDim::D1],
        1 => vec![ImageDim::D2],
        2 => vec![ImageDim::D3],
        3 => vec![ImageDim::Cube, ImageDim::CubeArray],
        4 => vec![ImageDim::D1Array],
        5 => vec![ImageDim::D2Array],
        6 => vec![ImageDim::D2Msaa],
        _ => vec![ImageDim::D2MsaaArray],
    }
}

/// Fragment output / export conversion for one MRT.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct MrtSpec {
    /// SPI_SHADER_COL_FORMAT value for this target (0 = none).
    pub export_format: u8,
    /// 0 float, 1 sint, 2 uint (render target number type), [`MRT_SPLIT`]: the slot's export format names no type (the
    /// 32-bit formats 1, 2, 3, 9), so the stage writes the colour as float, sint and uint outputs at three Locations
    /// (`mrt_locations`) and the draw maps the target's attachment to the Location of the target's own class
    /// (`vkCmdSetRenderingAttachmentLocations`).
    pub class: u8,
    /// The channel permutation of a second form of the stage whose target stores its components in another order than the
    /// format's own (`mrt_swz`): 0 is the identity (every stored form), else nibble `j` (bits `4j..4j+4`) is 0 where the target's
    /// channel `j` takes the exported component `j`, else the exported component `nibble - 1` (0 R .. 3 A). Components past the
    /// exported four are written as zero. Bits 16 to 31 are the CB's number conversion and packing of a target whose bytes are no Vulkan
    /// format's (`cbpack`, covcb2t2r2b: a 12 bit code of FORMAT, NUMBER_TYPE, COMP_SWAP and ENDIAN, 0 none); such a slot has the order in
    /// the code and bits 0 to 15 zero, and writes one unsigned output of the element's bytes (`mrt_slot_classes`). Hashed and printed only
    /// when set, so every form without one keeps its key and its text.
    pub swz: u32,
}

impl std::hash::Hash for MrtSpec {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.export_format.hash(state);
        self.class.hash(state);
        if self.swz != 0 {
            self.swz.hash(state);
        }
    }
}

/// The component of the pixel stage's exported colour that channel `j` of a target stores under `swz` (`MrtSpec::swz`).
pub fn mrt_swz_source(swz: impl Into<u32>, j: usize) -> usize {
    match (swz.into() >> (4 * j)) & 0xF {
        0 => j,
        v => v as usize - 1,
    }
}

/// `MrtSpec::swz` of a target of `channels` channels (1 to 4) under CB_COLORn_INFO.COMP_SWAP `swap` (0 STD, 1 ALT, 2 STD_REV, 3 ALT_REV),
/// or None for an order whose meaning no source gives. The meaning of each order is Mesa's `ac_translate_colorswap` (`ac_formats.c`,
/// Mesa 26.3.2): the swizzle it tests maps each exported component to the channel that holds it, so for the order it returns for a
/// format, channel `j` (least significant first) stores:
/// four channels: STD R G B A, ALT B G R A (ZYXW), STD_REV A B G R (WZYX), ALT_REV A R G B (YZWX: R in channel 1, G 2, B 3, A 0);
/// three: STD R G B, STD_REV B G R (ZYX); two: STD R G, STD_REV G R (YX), ALT R A (X__Y), ALT_REV A R (Y__X); one: STD R, ALT_REV A (___X).
/// The orders Mesa never returns for a width (one channel ALT and STD_REV, three channels ALT and ALT_REV) are None. Identity orders
/// give 0.
pub fn mrt_swz(channels: u8, swap: u8) -> Option<u16> {
    mrt_order(channels, swap).map(mrt_swz_of)
}

/// The component (0 R .. 3 A) each channel (least significant first) of a target of `channels` channels stores under COMP_SWAP `swap`
/// (the lists of `mrt_swz`); channels past the count keep their own index. None for an order no source defines.
pub fn mrt_order(channels: u8, swap: u8) -> Option<[u8; 4]> {
    let order: &[u8] = match (channels, swap) {
        (1..=4, 0) => &[0, 1, 2, 3],
        (4, 1) => &[2, 1, 0, 3],
        (4, 2) => &[3, 2, 1, 0],
        (4, 3) => &[3, 0, 1, 2],
        (3, 2) => &[2, 1, 0],
        (2, 2) => &[1, 0],
        (2, 1) => &[0, 3],
        (2, 3) => &[3, 0],
        (1, 3) => &[3],
        _ => return None,
    };
    let mut out = [0, 1, 2, 3];
    out[..order.len().min(channels as usize)].copy_from_slice(&order[..order.len().min(channels as usize)]);
    Some(out)
}

/// `MrtSpec::swz` of a channel order (`mrt_order`): 0 for the identity.
pub fn mrt_swz_of(order: [u8; 4]) -> u16 {
    order.iter().enumerate().fold(0u16, |m, (j, &src)| if src as usize == j { m } else { m | (u16::from(src) + 1) << (4 * j) })
}

/// `MrtSpec::class` of an untyped export slot whose class the program's own code does not name (`export_class`): float, signed
/// and unsigned outputs at three Locations.
pub const MRT_SPLIT: u8 = 3;
/// `MrtSpec::class` of an untyped export slot the program's code makes both signed and unsigned: two Locations.
pub const MRT_INTS: u8 = 4;
/// `MrtSpec::class` of an untyped slot that is float or signed: two Locations.
pub const MRT_FLOAT_SINT: u8 = 5;
/// `MrtSpec::class` of an untyped slot that is float or unsigned: two Locations.
pub const MRT_FLOAT_UINT: u8 = 6;

/// `MrtSpec::class` of slot 1 in a dual-source form (`mrt_dual`, a session-only second form of a pixel stage: never stored): the
/// slot's export is the second blend source of slot 0, a float output at Location 0 with Index 1. Vulkan (interfaces.adoc, Fragment
/// Output Interface): "Outputs identified with an Index of one are directed to the second input of the corresponding blending
/// unit". The form declares no other colour output: VUID-vkCmdDraw-maxFragmentDualSrcAttachments-09239 keeps every Location of a
/// shader whose blend uses the second input below `maxFragmentDualSrcAttachments` (1 on the development card). The console's
/// blender takes the second source from the program's export 1 (radeonsi `si_state.c`: `dual_src_blend` is set for MRT0 and the
/// shader's colour outputs 0 and 1 feed it).
pub const MRT_SRC1: u8 = 7;

/// `MrtSpec::class` of slot 1 in a fold form (`Spec::alpha_fold`) whose pixel stage consumes the program's second export itself (an alpha factor or
/// a colour factor of the fold reads it: `AlphaFold::second_used`) or makes the second source of slot 0 (`AlphaFold::carry`), and whose blend does
/// not read the program's own second source (the form of `MRT_SRC1`): the dual-source layout (`mrt_dual`: slot 0 the first source, no output of
/// any slot after it) in which slot 1 has no output of its own; with `AlphaFold::carry` the second source of slot 0 is the carry, else there is none.
pub const MRT_SRC1_FOLDED: u8 = 8;

/// Whether the spec is the dual-source form: slot 1 is [`MRT_SRC1`], slot 0 the first source, and no other slot has an output.
pub fn mrt_dual(mrt: &[MrtSpec; 8]) -> bool {
    matches!(mrt[1].class, MRT_SRC1 | MRT_SRC1_FOLDED)
}

/// The alpha blend operation of an [`AlphaFold`] (Vulkan, Framebuffer, Blending: the blend operations table).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FoldOp {
    /// The alpha is not changed (a fold of the colour factor alone).
    Pass,
    Add,
    Subtract,
    ReverseSubtract,
    Min,
    Max,
}

/// A blend factor of an [`AlphaFold`] as the value it has for the fold's alpha channel once the destination alpha reads 1: the f32 bits of
/// `constant + slope * A + second * A1` where A is the source alpha the blend sees (`AlphaFold::clamp`) and A1 the alpha of the program's second
/// export (the second source, export 1; clamped like A). ZERO is (0, 0, 0), ONE (1, 0, 0), SRC_ALPHA or SRC_COLOR (as an alpha factor) (0, 1, 0),
/// ONE_MINUS_SRC_ALPHA (1, -1, 0), SRC1_ALPHA or SRC1_COLOR (as an alpha factor: the A of the second output) (0, 0, 1), ONE_MINUS_SRC1_ALPHA (1, 0, -1),
/// a blend constant c (c, 0, 0), one minus it (1 - c, 0, 0) (Vulkan, Framebuffer, Blending: the blend factor tables).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FoldFactor {
    pub constant: u32,
    pub slope: u32,
    pub second: u32,
}

/// The factor the fold multiplies the exported colour (R, G and B) by, for the colour blend factor of the draw that the fold takes over (covcb2b3):
/// the blend's source colour factor, which reads the source alpha the fold has changed, or the second source the form uses for something else, is
/// ONE in the draw and the fold form writes the colour already multiplied (the blender clamps the source colour and the factor to the attachment's
/// range, and the product is the same: the form clamps both the same way first). Vulkan, Framebuffer, Blending: the blend factor table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FoldRgb {
    None,
    /// SRC_ALPHA: the source alpha before the fold, A.
    SrcAlpha,
    /// ONE_MINUS_SRC_ALPHA: 1 - A.
    OneMinusSrcAlpha,
    /// SRC1_COLOR: the second export's R, G and B (clamped).
    Src1Color,
    OneMinusSrc1Color,
    /// SRC1_ALPHA: the second export's A in every channel (clamped).
    Src1Alpha,
    OneMinusSrc1Alpha,
}

impl FoldRgb {
    /// Whether the factor reads the program's second export.
    pub fn reads_second(self) -> bool {
        matches!(self, FoldRgb::Src1Color | FoldRgb::OneMinusSrc1Color | FoldRgb::Src1Alpha | FoldRgb::OneMinusSrc1Alpha)
    }

    fn code(self) -> u32 {
        self as u32
    }

    fn of_code(c: u32) -> Option<FoldRgb> {
        Some(match c {
            0 => FoldRgb::None,
            1 => FoldRgb::SrcAlpha,
            2 => FoldRgb::OneMinusSrcAlpha,
            3 => FoldRgb::Src1Color,
            4 => FoldRgb::OneMinusSrc1Color,
            5 => FoldRgb::Src1Alpha,
            6 => FoldRgb::OneMinusSrc1Alpha,
            _ => return None,
        })
    }
}

/// A pixel stage's colour export folded for CB_COLORn_ATTRIB.FORCE_DST_ALPHA_1 (`Spec::alpha_fold`, a session-only second form of a pixel
/// stage: never stored). The console's blender reads the destination alpha as 1; a Vulkan attachment holds the stored alpha, which no
/// factor pair turns into 1 for an alpha equation that adds, subtracts or compares the destination (Vulkan, Framebuffer, Blending). The
/// form writes the alpha the console's alpha equation gives with A_d = 1, op(A * fs, 1 * fd) (MIN: min(A, 1), MAX: max(A, 1)), as the
/// exported alpha of colour slot `slot` and the draw blends the alpha with (ONE, ZERO, ADD), which writes it unchanged. A is the exported
/// alpha, clamped first when `clamp` is 1 (to [0, 1]: an UNORM or sRGB attachment) or 2 (to [-1, 1]: an SNORM one); Vulkan, Framebuffer,
/// Blending: "the components of the source and destination values and blend factors are each clamped to [0,1] or [-1,1] respectively for an
/// unsigned normalized or signed normalized color attachment"; a NaN is 0 (its conversion to a normalized value); 0 leaves the alpha as it is
/// (a floating-point attachment). `rgb_saturate`: the colour factor SRC_ALPHA_SATURATE, min(A, 1 - A_d) = min(A, 0), multiplies the exported
/// colour (the draw's colour factor is then ONE); `rgb_mul`: so does another source colour factor the fold takes over. The draw's destination
/// colour factor that reads the source the fold changed reads the carry (`carry`) instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AlphaFold {
    pub slot: u8,
    pub clamp: u8,
    pub op: FoldOp,
    pub src: FoldFactor,
    pub dst: FoldFactor,
    pub rgb_saturate: bool,
    /// Colour slots (a bit each) whose exported R, G and B are encoded with the sRGB transfer function (clamped to [0, 1] first) before they are
    /// written: the UNORM attachment of a draw whose CB_COLOR_CONTROL.DEGAMMA_ENABLE treats it as sRGB beside a logic operation (Vulkan applies no
    /// logic operation to an sRGB attachment; the console converts the colour to sRGB before the ROP). Independent of `slot` and `op`.
    pub srgb: u8,
    /// The draw's destination colour factor that reads the source colour or alpha reads the SECOND source instead (`SRC1_COLOR`, `SRC1_ALPHA` and
    /// their one-minus), and this form writes the exported colour and alpha before the fold (clamped like A for a normalized attachment) as the
    /// second source (Index 1) of slot 0, because the exported colour and alpha of the slot are the folded ones. Needs `slot` 0 folded and no other
    /// colour output (Vulkan, interfaces: with the second source in use every output Location stays below maxFragmentDualSrcAttachments): the
    /// spec's slot 1 is then [`MRT_SRC1_FOLDED`].
    pub carry: bool,
    /// The colour factor the fold takes over from the draw's source colour factor.
    pub rgb_mul: FoldRgb,
}

impl AlphaFold {
    /// Whether the fold changes the alpha or the colour of slot `slot` by a factor (not only the sRGB encoding of its colour).
    pub fn folds(&self, slot: u32) -> bool {
        u32::from(self.slot) == slot && (self.op != FoldOp::Pass || self.rgb_saturate || self.rgb_mul != FoldRgb::None || self.carry)
    }

    /// The colour slots (a bit each) the fold changes the export of.
    pub fn slots(&self) -> u8 {
        self.srgb | if self.folds(u32::from(self.slot)) { 1 << self.slot } else { 0 }
    }

    /// Whether the exported colour of `slot` is sRGB encoded.
    pub fn encodes(&self, slot: u32) -> bool {
        slot < 8 && self.srgb >> slot & 1 != 0
    }

    /// Whether the form reads the program's second export (export 1) in the pixel stage: an alpha factor or the colour factor of the fold reads it.
    pub fn second_used(&self) -> bool {
        let reads = |f: FoldFactor| f.second << 1 != 0;
        reads(self.src) || reads(self.dst) || self.rgb_mul.reads_second()
    }

    /// The fold's words, `x<slot>.<flags>.<op>.<src>.<dst>.<srgb>.<rgb_mul>` in hex (`src` and `dst` each three words: constant, slope, second),
    /// flags bits 0 and 1 the clamp, bit 2 rgb_saturate, bit 3 carry, op 0 to 5 in the order of [`FoldOp`].
    pub fn words(&self) -> String {
        let op = match self.op {
            FoldOp::Pass => 0,
            FoldOp::Add => 1,
            FoldOp::Subtract => 2,
            FoldOp::ReverseSubtract => 3,
            FoldOp::Min => 4,
            FoldOp::Max => 5,
        };
        format!("x{:x}.{:x}.{op:x}.{:x}.{:x}.{:x}.{:x}.{:x}.{:x}.{:x}.{:x}", self.slot, self.clamp | u8::from(self.rgb_saturate) << 2 | u8::from(self.carry) << 3, self.src.constant,
            self.src.slope, self.src.second, self.dst.constant, self.dst.slope, self.dst.second, self.srgb, self.rgb_mul.code())
    }

    /// The fold of `words` (one `x...` token of `AlphaFolds::words`), None if it is not one.
    pub fn from_words(w: &str) -> Option<AlphaFold> {
        let n = w.strip_prefix('x')?.split('.').map(|v| u32::from_str_radix(v, 16).ok()).collect::<Option<Vec<u32>>>()?;
        if n.len() != 11 || n[0] > 7 || n[1] > 14 || n[1] & 3 == 3 || n[9] > 0xFF {
            return None;
        }
        let op = match n[2] {
            0 => FoldOp::Pass,
            1 => FoldOp::Add,
            2 => FoldOp::Subtract,
            3 => FoldOp::ReverseSubtract,
            4 => FoldOp::Min,
            5 => FoldOp::Max,
            _ => return None,
        };
        Some(AlphaFold {
            slot: n[0] as u8, clamp: (n[1] & 3) as u8, op, src: FoldFactor { constant: n[3], slope: n[4], second: n[5] },
            dst: FoldFactor { constant: n[6], slope: n[7], second: n[8] }, rgb_saturate: n[1] & 4 != 0, srgb: n[9] as u8, carry: n[1] & 8 != 0,
            rgb_mul: FoldRgb::of_code(n[10])?,
        })
    }
}

/// The folds of a pixel stage's colour exports, at most one a slot (`Spec::alpha_fold`, `forms::FormKey::fold`): a draw whose slots need a
/// fold each gets the one form that folds them all (covcb2b3). Each member's `slot` is its index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AlphaFolds([Option<AlphaFold>; 8]);

impl AlphaFolds {
    /// The folds `folds` (a slot twice, or a slot after 7, is None; so is none at all).
    pub fn of(folds: impl IntoIterator<Item = AlphaFold>) -> Option<AlphaFolds> {
        let mut set = [None; 8];
        for f in folds {
            let slot = usize::from(f.slot);
            if slot > 7 || set[slot].is_some() {
                return None;
            }
            set[slot] = Some(f);
        }
        set.iter().any(Option::is_some).then_some(AlphaFolds(set))
    }

    /// The fold of slot `slot`, if it has one.
    pub fn get(&self, slot: u32) -> Option<AlphaFold> {
        self.0.get(slot as usize).copied().flatten()
    }

    /// The folds, in slot order.
    pub fn iter(&self) -> impl Iterator<Item = AlphaFold> + '_ {
        self.0.iter().flatten().copied()
    }

    /// The colour slots (a bit each) whose export a fold changes.
    pub fn slots(&self) -> u8 {
        self.iter().fold(0, |m, f| m | f.slots())
    }

    /// Whether some fold uses the second source (`AlphaFold::carry`).
    pub fn carry(&self) -> bool {
        self.iter().any(|f| f.carry)
    }

    /// Whether some fold reads the program's second export in the pixel stage (`AlphaFold::second_used`).
    pub fn second_used(&self) -> bool {
        self.iter().any(|f| f.second_used())
    }

    /// The words (`Spec::to_words`): each fold's words joined with `+`.
    pub fn words(&self) -> String {
        self.iter().map(|f| f.words()).collect::<Vec<_>>().join("+")
    }

    /// The folds of `words`, None if they are not.
    pub fn from_words(w: &str) -> Option<AlphaFolds> {
        let folds = w.split('+').map(AlphaFold::from_words).collect::<Option<Vec<_>>>()?;
        AlphaFolds::of(folds)
    }
}

/// The export formats (SPI_SHADER_COL_FORMAT) that name no number type: the 32-bit ones (1, 2, 3, 9).
pub fn mrt_untyped(export_format: u8) -> bool {
    matches!(export_format, 1 | 2 | 3 | 9)
}

/// Whether a slot's class writes more than one output type (`MRT_SPLIT`, `MRT_INTS`); only an untyped export has one.
pub fn mrt_multi(m: &MrtSpec) -> bool {
    (MRT_SPLIT..=MRT_FLOAT_UINT).contains(&m.class) && mrt_untyped(m.export_format) && m.swz >> cbpack::CODE_SHIFT == 0
}

/// The output classes (0 float, 1 signed, 2 unsigned: the render target's) a colour slot writes, in Location order.
pub fn mrt_slot_classes(m: &MrtSpec) -> &'static [u8] {
    // A slot the CB packs (`cbpack`) writes the element's bytes as one unsigned output, whatever class the program's data has.
    if m.swz >> cbpack::CODE_SHIFT != 0 && m.class != MRT_SRC1 {
        return &[2];
    }
    match m.class {
        MRT_SPLIT if mrt_untyped(m.export_format) => &[0, 1, 2],
        MRT_INTS if mrt_untyped(m.export_format) => &[1, 2],
        MRT_FLOAT_SINT if mrt_untyped(m.export_format) => &[0, 1],
        MRT_FLOAT_UINT if mrt_untyped(m.export_format) => &[0, 2],
        0 => &[0],
        1 => &[1],
        2 => &[2],
        _ => &[0],
    }
}

/// The colour slots (bit each) a program exports (the export target field of EXP, RDNA 2 ISA section 13.8: 0 to 7).
pub fn mrt_exports(code: &[Inst]) -> u32 {
    code.iter().filter(|i| i.enc == crate::Enc::Exp && i.exp_target() < 8).fold(0u32, |m, i| m | 1 << i.exp_target())
}

/// The colour slots (bit each) a strict translation writes: `mrt_exports` without the exports `export_enable_empty_color_no_write` makes
/// no-write (a slot only such an export names has no output, no Location and no attachment write). Cost: one pass at stage preparation.
pub fn mrt_exports_written(code: &[Inst]) -> u32 {
    code.iter().filter(|i| i.enc == crate::Enc::Exp && i.exp_target() < 8 && !export_writes_nothing(i)).fold(0u32, |m, i| m | 1 << i.exp_target())
}

/// Whether the pixel program exports a stencil value: an export to the Z target (target 8) that carries it, as `mem::mrtz` reads the export (Mesa
/// `ac_export_mrt_z`): enabled channel 1 (EN bit 1) of an uncompressed export, or the X dword (EN 0x3) of a compressed one. Cost: one pass over the program's
/// instructions at stage preparation.
pub fn exports_stencil(code: &[Inst]) -> bool {
    code.iter().any(|i| {
        if i.enc != crate::Enc::Exp || i.exp_target() != 8 {
            return false;
        }
        let en = i.exp_en();
        if i.exp_compr() {
            en & !0xF == 0 && en & 3 == 3
        } else {
            en & 2 != 0
        }
    })
}

/// Whether the pixel program exports a sample mask: an export to the Z target (target 8) that carries it, as `mem::mrtz` reads the export (Mesa
/// `ac_export_mrt_z`): enabled channel 2 (EN bit 2) of an uncompressed export, or the Y dword (EN 0xC, valid with EN 0x0 or 0x3 for the X dword) of a compressed
/// one. Cost: one pass over the program's instructions at stage preparation.
pub fn exports_sample_mask(code: &[Inst]) -> bool {
    code.iter().any(|i| {
        if i.enc != crate::Enc::Exp || i.exp_target() != 8 {
            return false;
        }
        let en = i.exp_en();
        if i.exp_compr() {
            en & !0xF == 0 && matches!(en & 3, 0 | 3) && en & 0xC == 0xC
        } else {
            en & 4 != 0
        }
    })
}

/// The class of each untyped colour slot of the program, from its own data flow (`export_class`): the `MrtSpec::class` the slot
/// takes in the one form of the stage. A typed slot (an export format that names its type) keeps `MrtSpec::class` as the
/// caller has it, so this is for the slots whose `mrt_untyped(export_format)` holds.
pub fn mrt_export_classes(code: &[Inst]) -> [Option<u8>; 8] {
    export_class::slot_classes(code).map(|c| c.map(export_class::slot_mrt_class))
}

/// `mrt_export_classes`, and for each slot the code leaves unknown the opcode that made it so (the dry run counts them).
pub fn mrt_export_classes_why(code: &[Inst], why: &mut dyn FnMut(usize, &'static str)) -> [Option<u8>; 8] {
    export_class::slot_classes_causes(code, why).map(|c| c.map(export_class::slot_mrt_class))
}

/// The first output Location of each colour slot. A pixel stage with no multi-class slot (`mrt_multi`) writes slot n at
/// Location n. With one, the exported slots take consecutive Locations in slot order, as many as the slot has output
/// classes (`mrt_slot_classes`); a slot the program does not export has none (`u32::MAX`). The draw's location remap uses
/// the same function over the same two inputs.
pub fn mrt_locations(mrt: &[MrtSpec; 8], exported: u32) -> [u32; 8] {
    // The dual-source form: slots 0 and 1 are Location 0 (Index 0 and Index 1); no other slot has a Location.
    if mrt_dual(mrt) {
        return std::array::from_fn(|n| if n < 2 && exported >> n & 1 != 0 { 0 } else { u32::MAX });
    }
    if !mrt.iter().enumerate().any(|(n, m)| mrt_multi(m) && exported >> n & 1 != 0) {
        return std::array::from_fn(|n| n as u32);
    }
    let mut at = 0u32;
    std::array::from_fn(|n| {
        if exported >> n & 1 == 0 {
            return u32::MAX;
        }
        let first = at;
        at += mrt_slot_classes(&mrt[n]).len() as u32;
        first
    })
}

/// How many Locations the stage's colour outputs take (`mrt_locations`): the highest used plus one.
pub fn mrt_location_count(mrt: &[MrtSpec; 8], exported: u32) -> u32 {
    if mrt_dual(mrt) {
        return u32::from(exported & 3 != 0);
    }
    let at = mrt_locations(mrt, exported);
    (0..8).filter(|&n| exported >> n & 1 != 0).map(|n| at[n] + mrt_slot_classes(&mrt[n]).len() as u32).max().unwrap_or(0)
}

/// Fits a pixel stage's one form into the Locations the device has (`limit`: maxFragmentOutputAttachments). The stage writes
/// every untyped colour slot as each output class its code allows and the draw maps the attachment to the Location of its target's
/// class (`mrt_locations`); a stage whose slots need more Locations than the device has cannot be declared at all (Vulkan,
/// interfaces.adoc, Location and Component Assignment: "Each effective Location must have a value less than the number of Location
/// slots available"; fragment output: `maxFragmentOutputAttachments`). Two outputs of different numeric types cannot share a
/// Location ("If two variables are placed within the same Location, they must have the same numeric type") and two attachments
/// cannot share one (VUID-VkRenderingAttachmentLocationInfo-pColorAttachmentLocations-09513: each location must be unique), so
/// every (slot, class) pair the form keeps takes a Location of its own. The classes are therefore dropped until the form fits:
/// the signed class of the highest slot that has more than one class first, then the unsigned class likewise. A slot keeps at
/// least one class. A draw whose target for a slot is of a dropped class is refused (`mrt_class_mismatch`, as for any class the
/// slot's set lacks); nothing is ever written as a type its target is not. Whatever the code gives (a typed slot, a slot whose
/// code names one class) is untouched, and a stage that already fits changes nothing. `exported`: `mrt_exports`.
/// Per stage, at translation time only; no per-draw work.
pub fn mrt_fit(mrt: &mut [MrtSpec; 8], exported: u32, limit: u32) {
    // The class numbers dropped, in order: signed (1), then unsigned (2).
    for drop in [1u8, 2u8] {
        for n in (0..8).rev() {
            if mrt_location_count(mrt, exported) <= limit {
                return;
            }
            if exported >> n & 1 == 0 || !mrt_multi(&mrt[n]) {
                continue;
            }
            let set = mrt_slot_classes(&mrt[n]).iter().fold(0u8, |m, &c| m | 1 << c);
            if set >> drop & 1 != 0 && set.count_ones() > 1 {
                mrt[n].class = export_class::slot_mrt_class(set & !(1 << drop));
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PsInput {
    /// Vertex parameter index feeding this attribute (SPI_PS_INPUT_CNTL.OFFSET).
    pub param: u8,
    pub flat: bool,
    /// Use a constant default instead of a vertex output (0..3 per DEFAULT_VAL). From [`PsInput::BY_PRESENCE`] up (the
    /// interface by semantic, `semantic::ps_inputs`): the input is the vertex output at its Location when the draw's vertex
    /// stage writes the semantic and the constant `default - BY_PRESENCE` (DEFAULT_VAL of the input's own word) when it
    /// does not; the draw says which in the stage's presence dword ([`presence_info_offset`]). Use [`PsInput::constant`]
    /// and [`PsInput::by_presence`], never the field, to ask which.
    pub default: Option<u8>,
}

/// The refusal of a pixel stage with a cylindrically wrapped interpolant (SPI_PS_INPUT_CNTL.CYL_WRAP) on a device that does not offer
/// per-vertex values (VK_KHR_fragment_shader_barycentric `fragmentShaderBarycentric`).
pub const CYL_WRAP_UNOFFERED: &str = "cyl_wrap_unoffered";

/// The refusal of a wave64 stage with wave-shared VGPRs (RSRC2 SHARED_VGPR_CNT, `vgprs::Allocation::shared`) whose program names a VGPR at or past its private
/// allocation, directly or through M0 (RDNA 2 ISA 3.6.5: the shared VGPRs "logically occupy the VGPR addresses immediately following the private VGPRs",
/// and are shared between the two halves of the wave64). The translation keeps one register per lane, so a shared register would be two registers, one per half,
/// and the ISA does not say how the halves of one instruction order a write and a read of it. Every program that names none is translated as before.
pub const SHARED_VGPR_ACCESS: &str = "shared_vgpr_access";

/// Whether a program of the allocation `a` names no VGPR at or past its private allocation (`a.allocated`) and has no M0-relative VGPR access: it cannot touch a
/// shared VGPR. A program whose operands cannot all be sized (`vgprs::VgprRefusal`) is not proved. Cost: one linear walk of the program, in the translation
/// (store build) of a stage with a nonzero SHARED_VGPR_CNT only; never per frame.
pub fn shared_vgprs_untouched(code: &[Inst], a: crate::vgprs::Allocation) -> bool {
    matches!(crate::vgprs::vgpr_extent_bounded(code), Ok(x) if !x.relative && x.fixed <= a.allocated)
}

/// The refusal of a pixel stage that reads an interpolant in the parameter cache's passthrough form (SPI_PS_INPUT_CNTL.OFFSET bit 5 with a
/// parameter, `PsWords::passthrough`) on a device that gives no per-vertex values: neither `fragmentShaderBarycentric` nor the geometry-stage
/// route (`Spec::bary_gs`) with locations free for it. There is no faceted fallback: the raw value of each vertex is the input.
pub const PASSTHROUGH_UNOFFERED: &str = "ps_input_passthrough_unoffered";

/// The pixel stage's input words that change what the translation builds (SPI_BARYC_CNTL and SPI_PS_INPUT_CNTL fields), set by the
/// runtime from the draw's registers and only where they differ from the default form. Part of the spec's words and hash only when
/// not the default, so a stage whose words are the defaults keeps its key.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct PsWords {
    /// SPI_BARYC_CNTL.POS_FLOAT_ULC 1 (Mesa `si_shader_ps`: `S_0286E0_POS_FLOAT_ULC(pixel_center_integer)`): the position VGPRs
    /// (POS_X_FLOAT, POS_Y_FLOAT) hold the upper-left corner of the pixel, `FragCoord.xy - 0.5` (GLSL `pixel_center_integer`),
    /// not its center. 0 (the default): the center, Vulkan's `FragCoord` itself.
    pub pos_ulc: bool,
    /// SPI_BARYC_CNTL.FRONT_FACE_ALL_BITS 1 (the game's own value): the front face VGPR (SPI_PS_INPUT_ADDR bit 12) has every bit of the
    /// register carry the facing, all ones for a front face and zero for a back face, which a program reads as an integer nonzero test
    /// (the game's own pixel programs: `v_cmp_lg_u32 0, v`). 0 (the default): the float sign form, +1.0 front and -1.0 back (Mesa's
    /// ACO reads it as `0.0 < v`; `load_front_face_fsign` copies it). Set by the runtime only for a program that has bit 12.
    pub front_all_bits: bool,
    /// SPI_BARYC_CNTL.POS_FLOAT_LOCATION 0 at a per-sample stage (RADV `radv_emit_rasterization_samples`: 2 when the pixel shader runs per
    /// sample, else 0): the position VGPRs (POS_X_FLOAT, POS_Y_FLOAT) hold the pixel's centre, not the shaded sample's position that Vulkan's
    /// `FragCoord` has under sample shading ("the x and y components of FragCoord reflect the location of one of the samples corresponding to
    /// the shader invocation"): `floor(FragCoord.xy) + 0.5` (`floor` alone with POS_FLOAT_ULC). Set by the runtime only for a per-sample stage
    /// whose address has POS_X or POS_Y; POS_Z and POS_W are the sample's own values (`psinput::POS_CENTER_DEPTH_PER_SAMPLE`).
    pub pos_center: bool,
    /// SPI_PS_INPUT_CNTL_n.CYL_WRAP (PAL "Cylindrical wrap control", 4 bits), one entry per interpolant (`Spec::ps_inputs`), or empty
    /// when no interpolant wraps. Bit `c` wraps channel `c`: the interpolation goes the shorter way round [0, 1] between the
    /// vertices' values (`mem::cyl_wrap_vertex`), which needs the per-vertex values (`Spec::barycentric`).
    pub cyl_wrap: Vec<u8>,
    /// SPI_PS_INPUT_CNTL_n OFFSET bit 5 with a parameter (RADV `radv_ps_input_type_bits`, "Force parameter cache to be read in passthrough
    /// mode": OFFSET 1 << 5 and FLAT_SHADE), one entry per interpolant (`Spec::ps_inputs`), or empty when none is: 0 an ordinary input, 1 the
    /// parameter cache read as it is, 2 ROTATE_PC_PTR 1 as well ("Rotate parameter cache contents to strict vertex order", Vulkan's
    /// `PerVertexKHR` order). The input is each vertex's raw value, not an interpolation of them: `v_interp_mov` reads the vertex the
    /// instruction names, `v_interp_p1` is P10 * S + P0 and `v_interp_p2` P20 * S + D with P0, P10 and P20 the raw values of vertices 0, 1 and
    /// 2 (RDNA 2 ISA 10.4.2). Needs the per-vertex values (`Spec::barycentric` or `Spec::bary_gs`).
    pub passthrough: Vec<u8>,
    /// SPI_PS_INPUT_CNTL_n.PT_SPRITE_TEX 1 with SPI_INTERP_CONTROL_0's point sprite fields (RADV `radv_emit_ps_inputs`: the point coordinate
    /// input has PT_SPRITE_TEX and OFFSET 0x20), one entry per interpolant (`Spec::ps_inputs`), or empty when none is: 0 an ordinary input,
    /// else `SPRITE_ON` with the override of each channel in 3 bits from bit 0 (PNT_SPRITE_OVRD_X, Y, Z, W: `SPRITE_SEL_0` 0.0, `SPRITE_SEL_1` 1.0,
    /// `SPRITE_SEL_S` the point coordinate's s, `SPRITE_SEL_T` its t, `SPRITE_SEL_NONE` the input's own value; Mesa gfx103.json enum
    /// SPI_PNT_SPRITE_OVERRIDE) and `SPRITE_TOP_1` (PNT_SPRITE_TOP_1: t counts from the bottom of the point, PAL "pointCoordOrigin !=
    /// UpperLeft"; 0 is Vulkan's upper-left origin). Only for points: the point coordinate is defined for point primitives.
    pub sprite: Vec<u16>,
    /// SPI_PS_INPUT_CNTL_n.FP16_INTERP_MODE with ATTR0_VALID and ATTR1_VALID (and the second half's own defaults), one entry per interpolant
    /// (`Spec::ps_inputs`), or empty when none is: 0 an ordinary 32-bit input, else `FP16_ON` with `FP16_ATTR0` (the low 16 bits of each
    /// parameter dword are valid), `FP16_ATTR1` (the high 16 bits are), and with ATTR1_VALID the second half's own source:
    /// `FP16_DEFAULT1` (USE_DEFAULT_ATTR1, the constant vector `FP16_DEFAULT_VAL_SHIFT` gives) or `FP16_SPRITE1` (PT_SPRITE_TEX_ATTR1, the
    /// point sprite channel, `PsWords::sprite`). RADV `radv_ps_input_type_bits` sets FP16_INTERP_MODE with ATTR0_VALID for a 16-bit input and ATTR1_VALID too for
    /// the high half; the pixel program reads the halves with the three 16-bit interpolation instructions (RDNA 2 ISA 10.4.3 and 12.12). The
    /// parameter dword is the vertex stage's 32-bit varying, bit-exact (Vulkan SPIR-V OpLoad and OpBitcast keep bits), read per vertex.
    pub fp16: Vec<u8>,
}

/// `PsWords::fp16`: the input is a 16-bit (FP16_INTERP_MODE) input.
pub const FP16_ON: u8 = 1;
/// `PsWords::fp16`: ATTR0_VALID, the low half of each parameter dword is valid.
pub const FP16_ATTR0: u8 = 1 << 1;
/// `PsWords::fp16`: ATTR1_VALID, the high half is valid.
pub const FP16_ATTR1: u8 = 1 << 2;
/// `PsWords::fp16`: USE_DEFAULT_ATTR1 with ATTR1_VALID: the high half is the constant DEFAULT_VAL_ATTR1 (`FP16_DEFAULT_VAL_SHIFT`).
pub const FP16_DEFAULT1: u8 = 1 << 3;
/// `PsWords::fp16`: the 2-bit DEFAULT_VAL_ATTR1 starts at this bit.
pub const FP16_DEFAULT_VAL_SHIFT: u32 = 4;
/// `PsWords::fp16`: PT_SPRITE_TEX_ATTR1 with ATTR1_VALID: the high half is the point sprite channel.
pub const FP16_SPRITE1: u8 = 1 << 6;

/// `PsWords::fp16`: PT_SPRITE_TEX with FP16_INTERP_MODE: the low half is the point sprite channel.
pub const FP16_SPRITE0: u8 = 1 << 7;

/// `PsWords::sprite`: the input is a point sprite coordinate.
pub const SPRITE_ON: u16 = 1 << 15;
/// `PsWords::sprite`: PNT_SPRITE_TOP_1.
pub const SPRITE_TOP_1: u16 = 1 << 12;
/// The override codes of a point sprite channel (`PsWords::sprite`, Mesa gfx103.json enum SPI_PNT_SPRITE_OVERRIDE).
pub const SPRITE_SEL_NONE: u16 = 4;

impl PsWords {
    /// The words of the default form (position at the pixel center, no wrapped channel).
    pub fn is_default(&self) -> bool {
        !self.pos_ulc && !self.front_all_bits && !self.pos_center && self.cyl_wrap.iter().all(|&m| m == 0) && self.passthrough.iter().all(|&m| m == 0) && self.sprite.iter().all(|&m| m == 0) && self.fp16.iter().all(|&m| m == 0)
    }

    /// The point sprite word of interpolant `attr` (0: an ordinary input).
    pub fn sprite_of(&self, attr: u32) -> u16 {
        self.sprite.get(attr as usize).copied().unwrap_or(0)
    }

    /// The passthrough form of interpolant `attr` (0: an ordinary input).
    pub fn passthrough_of(&self, attr: u32) -> u8 {
        self.passthrough.get(attr as usize).copied().unwrap_or(0)
    }

    /// The 16-bit form of interpolant `attr` (0: an ordinary 32-bit input).
    pub fn fp16_of(&self, attr: u32) -> u8 {
        self.fp16.get(attr as usize).copied().unwrap_or(0)
    }

    /// CYL_WRAP of interpolant `attr` (0: none).
    pub fn wrap_of(&self, attr: u32) -> u8 {
        self.cyl_wrap.get(attr as usize).copied().unwrap_or(0)
    }
}

impl PsInput {
    /// Bit 7 of [`PsInput::param`] (a Location below `semantic::SEMANTIC_LOCATIONS` after the pair's link): the input is a per-primitive attribute, the tail of
    /// SPI_PS_IN_CONTROL.NUM_PRIM_INTERP (`semantic::mark_primitive_inputs`). It is read at `PsInput::location()` from the mesh form's `PerPrimitiveEXT`
    /// output of the parameter (`meshgs::output_primitive`), never interpolated: the input is flat.
    pub const PRIMITIVE: u8 = 0x80;

    /// Whether the input is a per-primitive attribute (`PsInput::PRIMITIVE`).
    pub fn primitive(&self) -> bool {
        self.param & Self::PRIMITIVE != 0
    }

    /// The Location of the input: `param` without the per-primitive bit.
    pub fn location(&self) -> u32 {
        u32::from(self.param & !Self::PRIMITIVE)
    }

    /// `default` of an input taken from the vertex output when the draw's vertex stage writes its semantic and from the
    /// constant `default - BY_PRESENCE` when it does not.
    pub const BY_PRESENCE: u8 = 4;

    /// The input that is the vertex output or, when the draw's vertex stage does not write it, the constant `absent` (0..3).
    pub fn selected(param: u8, flat: bool, absent: u8) -> PsInput {
        PsInput { param, flat, default: Some(Self::BY_PRESENCE + (absent & 3)) }
    }

    /// DEFAULT_VAL of an input that is always the constant.
    pub fn constant(&self) -> Option<u8> {
        self.default.filter(|&d| d < Self::BY_PRESENCE)
    }

    /// DEFAULT_VAL taken when the draw's vertex stage lacks the input's semantic: Some for an input chosen by presence.
    pub fn by_presence(&self) -> Option<u8> {
        self.default.and_then(|d| d.checked_sub(Self::BY_PRESENCE))
    }
}

/// `ResSpec::Buffer` format: the V#'s FORMAT and DST_SEL are read from its
/// word 3 when the program runs and decoded through [`rt_format_entry`]'s
/// table (`dst_sel` unused), so one translation serves every typed buffer
/// format the title binds there (the runtime's compute stages, buffers the
/// program only loads formatted).
pub const FORMAT_RT: u8 = 0xFF;

/// `ResSpec::Buffer` format: a formatted access (`buffer_load_format_*`, `buffer_store_format_*`, `tbuffer_*`) is converted by the
/// card's own units, not by the shader: the program's own code decides whether each resource's accesses are vertex input
/// attributes or texel buffer elements (`fmtplan::format_plan`), and the draw gives the unit the V#'s format. One translation
/// serves every format the title binds there; no shader decodes a format or a swizzle.
pub const FORMAT_NATIVE: u8 = 0xFE;

/// [`FORMAT_RT`]'s table entry of a unified format: the component widths
/// (6 bits each from bit 0, component X first) and the number class (bits
/// 24-26: 0 UNORM, 1 SNORM, 2 USCALED, 3 SSCALED, 4 UINT, 5 SINT, 6 FLOAT),
/// bit 31 set; 0 for a format the decoder does not read (block-compressed,
/// sRGB, floats other than 16 and 32 bits, components across dwords, sizes
/// other than 1, 2, 4, 8, 12 and 16 bytes): such a binding keeps its format
/// in the spec.
pub fn rt_format_entry(id: u16) -> u32 {
    use crate::format::Num;
    let Some(f) = crate::format::gfx10(id) else { return 0 };
    if f.block || f.components() == 0 {
        return 0;
    }
    let class = match f.num {
        Num::Unorm => 0,
        Num::Snorm => 1,
        Num::Uscaled => 2,
        Num::Sscaled => 3,
        Num::Uint => 4,
        Num::Sint => 5,
        Num::Float => 6,
        _ => return 0,
    };
    let (mut e, mut off) = (0u32, 0u32);
    for (c, &w) in f.bits.iter().enumerate() {
        let w = w as u32;
        if w == 0 {
            break;
        }
        if class == 6 && w != 16 && w != 32 || off / 32 != (off + w - 1) / 32 {
            return 0;
        }
        e |= w << (6 * c);
        off += w;
    }
    if off % 8 != 0 || !matches!(off / 8, 1 | 2 | 4 | 8 | 12 | 16) {
        return 0;
    }
    e | class << 24 | 1 << 31
}

/// Per-resource specialization resolved from descriptors at draw time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResSpec {
    /// V#: unified FORMAT (word3[18:12]) and DST_SEL_XYZW (word3[11:0]).
    Buffer { format: u8, dst_sel: u16 },
    /// `depth`: bound as a depth/stencil view (depth-comparison sampling
    /// works; on color views it is emulated, see `mem::compare_texels`).
    Image { dim: ImageDim, class: NumClass, depth: bool },
    Sampler,
    /// Base address of GLOBAL instructions (bound like a raw buffer).
    Global,
}

/// How a pixel stage meets the samples of its pixel (`Spec::sample_mode`, the draw's multisample state as the pixel program sees it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SampleMode {
    /// One invocation covers the whole pixel, and the stage reads nothing of the samples: every one-sample draw, and a multisampled draw whose
    /// program reads no coverage. Nothing of the stage depends on the sample count. The key of every stage of the saved frames.
    #[default]
    Single,
    /// A multisampled draw whose program reads SAMPLE_COVERAGE (SPI_PS_INPUT_ADDR bit 14): the coverage VGPR holds the pixel's covered samples, the
    /// SPIR-V `SampleMask` input ("a bitmask of the set of samples covered by the primitive", Vulkan, interfaces, SampleMask) instead of the one-sample
    /// constant 1.
    Multi,
    /// The pixel stage runs once for every sample (PS_ITER_SAMPLES the sample count): sample shading, which a shader-object stage has by reading
    /// `SampleId` ("Sample Shading is considered enabled with a minSampleShading value of 1.0", Vulkan, interfaces, SamplePosition and SampleId), and
    /// the ANCILLARY VGPR holds the sample id in bits 11:8 (AMD's LLPC, `LowerInOut.cpp` `BuiltInSampleId`: "gl_SampleID = Ancillary[11:8]").
    PerSample,
}

/// Bit 6 of COMPUTE_PGM_RSRC2 and of SPI_SHADER_PGM_RSRC2_{PS,VS,GS} (TRAP_PRESENT): a trap handler is enabled.
pub const RSRC2_TRAP_PRESENT: u32 = 1 << 6;

/// Bit 25 of SPI_SHADER_PGM_RSRC2_PS (LOAD_COLLISION_WAVEID, `sh-0023`): the wave's SGPRs carry the POPS collision wave id (RDNA 2 ISA
/// 3.12.2, pixel shader SGPR initialisation: "POPS collision wave ID", enabled by SPI_SHADER_PGM_RSRC2_PS.load_collision).
pub const RSRC2_LOAD_COLLISION_WAVEID: u32 = 1 << 25;
/// Bit 26 of SPI_SHADER_PGM_RSRC2_PS (LOAD_INTRAWAVE_COLLISION, `sh-0024`): one more SGPR, `{16'b0, Intra-Wave Quad Overlap[15:0]}` (same table).
pub const RSRC2_LOAD_INTRAWAVE_COLLISION: u32 = 1 << 26;
/// OC_LDS_EN of SPI_SHADER_PGM_RSRC2_GS (`sh-0123`, register bit 18) as the NGG stage's spec carries it, [`Spec::cs_rsrc2`] bit 31: SGPR 4 of the stage holds the
/// off-chip LDS base (RDNA 2 ISA 3.12.2, Geometry Shader table: SGPR 4 "Off-chip LDS base [31:0]", enabled by SPI_SHADER_PGM_RSRC2_GS.oc_lds_en; the user data
/// follow at SGPR 8 whatever the enables are, so no other register moves). The register's own bit 18 is not used: it lies in the LDS_SIZE field the compute
/// reading of the same word (`mem::lds_dwords`) takes, and bit 31 is read by nothing. The engine runs no stage that writes an off-chip LDS (the tessellation
/// stages of a draw are refused by the stage gate), so a program that reads SGPR 4 is refused [`NGG_OFFCHIP_LDS_BASE_READ`]; one that does not is translated as
/// it is with the bit clear.
pub const RSRC2_NGG_OC_LDS_EN: u32 = 1 << 31;
/// The part of an NGG stage's SPI_SHADER_PGM_RSRC2 its spec carries ([`Spec::cs_rsrc2`] of a vertex stage holds this and nothing else): TRAP_PRESENT as it is
/// and OC_LDS_EN as [`RSRC2_NGG_OC_LDS_EN`].
pub const fn ngg_rsrc2_bits(rsrc2: u32) -> u32 {
    (rsrc2 & RSRC2_TRAP_PRESENT) | ((rsrc2 >> 18) & 1) << 31
}
/// The refusal of an NGG stage with OC_LDS_EN whose program reads SGPR 4 (the off-chip LDS base).
pub const NGG_OFFCHIP_LDS_BASE_READ: &str = "ngg_offchip_lds_base_read";

/// The bits of a pixel stage's SPI_SHADER_PGM_RSRC2 the translation reads: [`Spec::cs_rsrc2`] of a pixel stage holds these and nothing else.
pub const RSRC2_PS_BITS: u32 = RSRC2_TRAP_PRESENT | RSRC2_LOAD_COLLISION_WAVEID | RSRC2_LOAD_INTRAWAVE_COLLISION;

// Synthetic collision values used by the separate reference translator only.
const POPS_WAVE_ID: u32 = 1;
const POPS_COLLISION_SGPR: u32 = POPS_WAVE_ID;
/// The SGPRs of a pixel stage that hold the collision wave id and the intra-wave quad overlap word, as the wave's SGPR initialisation lays them
/// out (RDNA 2 ISA 3.12.2, pixel shader: the user data, then {bc_optimize, prim_mask, lds_offset} (always one SGPR), then {ps_wave_id, ps_wave_index}
/// when WAVE_CNT_EN (refused by the stage decode: never present), then the collision wave id when LOAD_COLLISION_WAVEID, then the quad overlap
/// word when LOAD_INTRAWAVE_COLLISION: "only the enabled values are loaded, and they are packed into consecutive SGPRs"). `(None, None)` for a
/// program that loads neither and for every other stage.
pub fn ps_collision_sgprs(spec: &Spec) -> (Option<u32>, Option<u32>) {
    if spec.stage != Stage::Fragment {
        return (None, None);
    }
    let mut at = u32::from(spec.user_base) + u32::from(spec.user_sgprs) + 1;
    let collision = (spec.cs_rsrc2 & RSRC2_LOAD_COLLISION_WAVEID != 0).then(|| {
        at += 1;
        at - 1
    });
    let intrawave = (spec.cs_rsrc2 & RSRC2_LOAD_INTRAWAVE_COLLISION != 0).then_some(at);
    (collision, intrawave)
}
const POPS_EXITING_WAVE_ID: u32 = POPS_WAVE_ID;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spec {
    pub stage: Stage,
    /// Number of user-data dwords.
    pub user_sgprs: u16,
    /// First SGPR receiving user data (8 for NGG shaders, 0 otherwise).
    pub user_base: u16,
    /// The program's address. Translations do not depend on it (the
    /// shader reads it from the SGPR data, `code_base_offset`), except for
    /// the DS_WAVEMASK diagnosis filter.
    pub code_base: u64,
    /// Wave64 (else wave32): lane numbering for cross-lane operations.
    pub wave64: bool,
    pub ps_input_addr: u32,
    pub ps_inputs: Vec<PsInput>,
    /// Pixel stage: how the stage meets the samples of its pixel (`SampleMode`). `Single` for every stage of a one-sample draw; hashed and written
    /// only when it is not, so no key of a one-sample stage changes (the words grammar's `r` token: `r1` Multi, `r2` PerSample).
    pub sample_mode: SampleMode,
    /// Fragment barycentrics and per-vertex inputs are available
    /// (VK_KHR_fragment_shader_barycentric): the barycentric VGPRs hold the
    /// real (i, j) and v_interp_mov reads each vertex's value.
    pub barycentric: bool,
    /// Without them: a generated geometry shader hands a pixel stage that
    /// reads per vertex each vertex's values and the barycentrics as inputs
    /// (`gs::bary_gs`; `Output::bary_gs` names their locations).
    pub bary_gs: bool,
    pub mrt: [MrtSpec; 8],
    pub cs_local_size: [u32; 3],
    /// COMPUTE_PGM_RSRC2 (TGID enables, TG size, TIDIG count, LDS size). A graphics stage carries only
    /// [`RSRC2_TRAP_PRESENT`] of its SPI_SHADER_PGM_RSRC2 here, a pixel stage also its two collision loads ([`RSRC2_PS_BITS`]; the other bits are not the translation's).
    pub cs_rsrc2: u32,
    pub resources: Vec<ResSpec>,
    /// Binding index of the first binding (stages share one descriptor set).
    pub binding_base: u32,
    /// Debugging: (pc, register): the value of the register after the
    /// instruction at `pc` replaces the color of every MRT export ((v, v, v,
    /// 1) as float), or (compute) the data of every image and buffer store.
    /// The register is a VGPR number, or an SGPR with PROBE_SGPR; with
    /// PROBE_UINT / PROBE_SINT its integer value is converted to float.
    pub probe: Option<(u32, u32)>,
    /// Debugging (compute): (pc, workgroup id): after each execution of the
    /// instruction at pc, the invocations of that workgroup write their
    /// registers to the debug binding (see [`DUMP_STRIDE`]). Vertex stage:
    /// (pc, [first vertex index, instance index, instances n]): the
    /// invocations of the n instances from that one with vertex indices from
    /// the first one do (8192 / n slots per instance; n 0 counts as 1). With
    /// [`DUMP_POS`] in n, at a position export: only the exported position,
    /// four dwords per slot, 64 vertex slots per instance (n & !DUMP_POS
    /// instances, up to 16384).
    pub dump: Option<(u32, [u32; 3])>,
    /// The loop-and-switch dispatcher instead of structured control flow:
    /// for every program, or for programs with loops only (A/B comparisons).
    pub force_dispatcher: bool,
    pub dispatcher_for_loops: bool,
    /// Structured control flow with each block inside the guarded region of
    /// its immediate dominator (`emit_nested`): its guard is tested only in
    /// passes where the dominator ran, instead of every block's guard on
    /// every pass.
    pub dom_nest: bool,
    /// One variable per register (programs without relative addressing),
    /// else the register files as arrays (the earlier form, for A/B).
    pub reg_vars: bool,
    /// Runs of vector instructions that only touch their own lane's
    /// registers (`lane_local`) are translated inside one lane guard (`if`
    /// this lane is active) with plain register writes, instead of a select
    /// against the old value for every write (smaller programs: compile time
    /// grows with their size).
    pub lane_guards: bool,
    /// Storage images whose instructions select mip levels (image_store_mip,
    /// image_load_mip) are bound one view per level
    /// (`BindingKind::StorageImageMips`); else as one view of the T#'s base
    /// level that every level is written to (the earlier form, for A/B).
    pub mip_views: bool,
    /// Hardware LOD statistics (`sceAgcDcbGetLodStats`, the title's texture
    /// streaming feedback): sampling instructions on textures whose T#
    /// enables counting record the finest mip they sample and a count in
    /// the T#'s counter bank (`BindingKind::LodStats`, [`LOD_INFO_ENABLED`]).
    pub lod_stats: bool,
    /// With `lod_stats`: a bank's mip is stored only when it is finer than
    /// the one the bank holds (read first: banks only get finer between
    /// resets, so a stale read costs an atomic at most), and counts go to
    /// the count slot the subgroup's position selects (`LOD_COUNT_SLOTS`):
    /// the statistics cost the vista 4% of its GPU time as one min and one
    /// add on one address per bank and subgroup (FINDINGS.md 2026-10-30).
    pub lod_lean: bool,
    /// Pixel stage: the depth and stencil tests run before the shader
    /// (DB_SHADER_CONTROL.DEPTH_BEFORE_SHADER, D3D's [earlydepthstencil]), so
    /// fragments that fail them do not run it and its image and buffer stores
    /// do not happen (`EarlyFragmentTests`; not with a depth export). Without
    /// it a Vulkan fragment shader with stores runs for every rasterized
    /// fragment: the courtyard's decal volumes (stencil-marked boxes whose
    /// shader rewrites the G-buffer through image stores) darkened the whole
    /// screen rectangle of a box instead of the ground inside it.
    pub early_tests: bool,
    /// Pixel stage: the title's state lets the depth and stencil tests run
    /// before a program that writes no memory and exports no depth without
    /// changing what it draws (the hardware tests early there): the program
    /// cannot kill (DB_SHADER_CONTROL.KILL_ENABLE clear, no coverage or
    /// depth export) or the draw writes neither depth nor stencil (a kill then
    /// undoes nothing a test wrote), and no alpha to coverage while it does.
    /// Such programs declare EarlyFragmentTests when they write no memory
    /// themselves (`writes_memory`): the LOD statistics' atomics (and any
    /// side effect of ours) otherwise make the driver run them for every
    /// rasterized fragment, hidden ones too (the Arcade's G-buffer passes
    /// through its ivy: 1.2 ms a draw, FINDINGS.md 2026-10-30). A kill at a
    /// valid-mask export then drops the fragment's colors only, as the
    /// hardware's export without KILL_ENABLE does.
    pub early_ok: bool,
    /// Compute: translate per lane, each invocation a wave of one, even when
    /// the program would run in lockstep or wave-mask mode: for programs
    /// whose cross-lane operations only scalarize per-lane work (their
    /// lane masks OR-reduced across the wave and walked with s_ff1, values
    /// broadcast with v_readlane / v_readfirstlane in waterfall loops, LDS
    /// slots addressed by lane): walking only this lane's part gives each
    /// lane the same result. The runtime decides per program (its list of
    /// verified programs).
    pub per_lane: bool,
    /// Per lane: EXEC and VCC branches are decided for the 32-lane subgroup
    /// (`branch_cond`), for programs whose cross-lane reads (after saving
    /// EXEC and enabling all lanes) must find lanes EXEC masked off earlier.
    /// It costs time where lanes would have skipped a region alone.
    pub lane_votes: bool,
    /// Compute: no lockstep (and wave-mask) mode although cross-lane
    /// operations sit in code the invocations may not all run, for programs
    /// whose such reads are waterfall loops (v_readfirstlane: each 32-lane
    /// subgroup walks its own lanes' values), wave-wide OR reductions of
    /// per-lane masks walked with s_ff1 under per-lane tests (each subgroup
    /// walks its own half) and DPP within quads and rows, and that use no
    /// LDS: each subgroup then gives its lanes the wave's results. The
    /// runtime decides per program (its list of verified programs).
    pub lockstep_off: bool,
    /// Compute, wave-mask mode: subgroup waves (see the module
    /// documentation): each subgroup a wave of its own, no workgroup
    /// barriers. For wave64 programs without LDS whose lane-0 elections,
    /// appends and reductions are per wave and that use no lane index as
    /// data, so that two waves of 32 lanes give what one of 64 gives. The
    /// runtime decides per program (its list of verified programs).
    pub sg_waves: bool,
    /// Compute: wave-aggregated appends done per subgroup ([`Appends`]),
    /// when all of the program's are of that form (the runtime sets it for
    /// programs with one, `has_append`).
    pub sg_appends: bool,
    /// Per-invocation translations (not lockstep, wave-mask mode or lane
    /// votes): where this invocation's EXEC bit is known set
    /// ([`active::known_active`]), register writes are plain (no select, no
    /// lane guard) and stores unguarded.
    pub known_active: bool,
    /// Scalar buffer loads (`s_buffer_load`, a dynamic `s_load` through a
    /// binding) of buffers that only scalar loads read, without a range check
    /// of each dword (`Output::unchecked_res`): the device reads 0 past a
    /// binding's range (robustness2's robustBufferAccess2), and the runtime
    /// binds such a buffer to end where the checks did, and an empty or
    /// unmapped resource as a null descriptor.
    pub hw_bounds: bool,
    /// Vertex stage of a draw whose arguments the GPU reads (indexed
    /// indirect draws, see the runtime's `DrawArgs::gpu_args`): this SGPR
    /// receives the start instance (`gl_BaseInstance`), as the command
    /// processor writes it into the user SGPR the packet names, and the
    /// instance id VGPR counts from 0.
    pub base_instance_sgpr: Option<u16>,
    /// The SGPR data binding covers many commands' data and this stage reads
    /// its own from a dword offset in a push constant at this byte offset
    /// ([`sgpr_pc_offset`]): the runtime binds its ring once per batch and
    /// pushes each command's offset, so a command whose resources equal the
    /// one before pushes no descriptors. None: the binding starts at the
    /// command's data.
    pub sgpr_pc: Option<u32>,
    /// Buffer resources are read and written through device addresses
    /// (`PhysicalStorageBuffer64`): each is listed as `BindingKind::Address`
    /// without a descriptor, and the runtime writes its range's address and
    /// size into the SGPR data's address block ([`addr_info_offset`]).
    /// Accesses outside the range read 0 (the block's zero page) and do not
    /// write, as robust buffer access did for descriptors.
    pub addresses: bool,
    /// Compute, with `addresses`: one dispatch runs consecutive dispatches of
    /// the program (`BATCH_ENTRY_DWORDS` per workgroup): the push constant
    /// at byte 0 holds the dword offset of a table in the SGPR data binding
    /// (the whole ring), and workgroup x's entry gives its command's SGPR
    /// data offset and its workgroup x within that command.
    /// Vertex and pixel stages, with `addresses`: one multi-draw runs
    /// consecutive draws of the programs (`BATCH_DRAW_ENTRY_DWORDS` per
    /// draw): the vertex stage reads the table's offset from push constant
    /// byte 0 and its draw's entry by `DrawIndex` (its own SGPR data offset
    /// and the pixel stage's), and hands the pixel stage its offset in a
    /// flat varying at `BATCH_VARYING`.
    pub batched: bool,
    /// Mirror mode (the runtime's `DS_RESIDENT=2`): every buffer store and
    /// atomic also sets the bits of the dwords it writes in the written-bit
    /// map (`BindingKind::Marks`: one bit per dword of the mirror), from its
    /// resource's first map word in dword 3 of the resource's address-block
    /// entry (u32::MAX: not marked; a marked binding starts at a multiple of
    /// 128 bytes of the mirror). Only dwords inside the bound range count.
    pub write_marks: bool,
    /// With `write_marks`, timing only (the runtime's `tune mark_touch 0`):
    /// stores set their dwords' bits but do not enter their pages in the
    /// touched-page list (`touch_page`), so write-backs find nothing to
    /// write and GPU writes never reach guest memory.
    pub marks_untouched: bool,
    /// With `write_marks` (the runtime's front end 2): a store reads its
    /// page's touched bit first and sets it (the atomic whose result decides
    /// the list append) only when it finds it clear, and the mark words one
    /// store sets in one page touch that page once (`touch_page`).
    pub touch_test: bool,
    /// With `write_marks`, an exact ballast (the runtime's `tune tr_ballast`
    /// bit 0): every store's marking is done twice. The second sets the
    /// same bits and finds its pages touched, so what reaches guest memory
    /// is the same and only the marking's cost doubles: what it takes from
    /// live frames prices a leaner form.
    pub mark_twice: bool,
    /// Exact ballast (diagnosis, the runtime's `tune tr_ballast` bit 2):
    /// each store's page-touch test (`touch_test`: the load of the page's
    /// touched bit and the branch on it) done twice, both loads volatile.
    pub touch_twice: bool,
    /// Exact ballast (diagnosis, `tune tr_ballast` bit 3): each store's
    /// partitioned reduction and its leader's OR into the map done twice
    /// (`marks_part`; not the page touch).
    pub part_twice: bool,
    /// Exact ballast (diagnosis): two dependent loads of the SGPR data
    /// before the user SGPRs, whose loads then depend on them (zero offsets
    /// at run time): what fetching a stage's descriptors from memory at its
    /// start would cost the GPU.
    pub dep_loads: bool,
    /// With `write_marks`, the lanes of a store that mark one map word OR
    /// their bits by a partitioned reduction (OpGroupNonUniformPartitionEXT:
    /// the device offers VK_NV_shader_subgroup_partitioned), the
    /// partition's lowest lane storing them: the same bits and pages as the
    /// subgroup ORs over up to five words and the per-lane path, in one
    /// reduction per word.
    pub marks_part: bool,
    /// With `write_marks`, stores into pages whose bit is set in the map's
    /// held region (`kernels::MARK_HELD_AT`: front end 4's held pages) set
    /// no marks and touch no page (C5: a held page's release copies it
    /// whole from the mirror, so its words need no marks).
    pub marks_held: bool,
    /// How the SGPR data binding is declared: 0 a storage buffer (u32
    /// array), 1 a uniform buffer (`BindingKind::SgprUniform`: a std140
    /// array of uvec4 sized to the plan's SGPR data) where the binding is the
    /// command's own range (not with `sgpr_pc` or `batched`, whose binding is
    /// the whole ring; at most [`SGPR_UBO_MAX_DWORDS`]), else a storage
    /// buffer decorated NonWritable; 2 a storage buffer decorated
    /// NonWritable; 3 as 1, and batched compute translations read a uniform
    /// buffer of [`SGPR_WINDOW_DWORDS`] (the runtime binds a window of the
    /// ring holding the run's table and its commands' SGPR data, the table
    /// offset and the entries relative to it). NVIDIA reads uniform buffers
    /// through the constant cache (operands and uniform registers instead of
    /// per-lane loads).
    pub sgpr_ubo: u8,
    /// GPU-resolved chains (RENDERER.md "GPU-resolved item passes"; needs
    /// `addresses`): bit k set, the plan's load k is read by the shader
    /// itself from the address its base SGPRs hold when it runs, through the
    /// guest page table (the address block's header dwords 2-3 hold the
    /// table's device address; [`PT_BASE`]); its words are not taken from
    /// the SGPR data. Pages the table does not map read 0.
    pub gpu_loads: u64,
    /// Bit r set: buffer resource r (read-only) is addressed through the V#
    /// its instructions' SGPRs hold when they run and the guest page table:
    /// base, stride and range from the V# (as `Vsharp::extent` and
    /// `index_limit`), bytes outside the range read 0; its info block and
    /// address entry are unused.
    pub gpu_res: u64,
    /// GPU-resolved buffers (`gpu_res`) read one buffer that holds
    /// [PT_BASE, PT_END) at guest offsets (front end 2's mirror) instead of
    /// going through the page table: the device address of guest PT_BASE in
    /// it is in the resource's address entry (dwords 0-1, unused otherwise),
    /// addresses outside the span read 0, and their reads are not counted.
    /// GPU-resolved scalar loads read the mirror too (its address in the
    /// address block's header, dwords 2-3), outside the span the zero page,
    /// uncounted (`report_miss`).
    pub pt_linear: bool,
    /// Diagnosis (vertex stage): (a threshold as f32 bits, the program's code hash): every
    /// vertex whose exported position is finite with |x|, |y| or |w| above the threshold counts
    /// in the debug binding's slot of the hash ([`outlier_slot`], [`OUTLIER_STRIDE`]): the
    /// hash, a count, the largest magnitude and a sample position.
    pub outlier: Option<(u32, u64)>,
    /// `v_cvt_pkrtz_f16_f32` rounds toward zero as the hardware does (a finite value above 65504
    /// packs as 65504) instead of GLSL's nearest (an infinity from 65520 up); `tune pkrtz_rtz`.
    /// Part of the spec's words and hash, so translations made either way never mix.
    pub pkrtz_rtz: bool,
    /// Images and samplers are not bound by the program's own descriptor set: each is an element of the
    /// bindless table (set [`BINDLESS_SET`], one array binding per image kind, [`bindless_sampled_binding`],
    /// [`bindless_storage_binding`], [`BINDLESS_SAMPLERS`]) at the index the SGPR data's bind block holds
    /// ([`bind_info_offset`]); every other binding is in the push-descriptor set ([`PUSH_SET`]). An image table's
    /// entries are indices in the table block ([`table_block_offset`]), and storage images with mip views keep their
    /// own pushed bindings.
    pub bindless: bool,
    /// Vertex stage: the two Z clip planes are clip distances. The stage writes `ClipDistance[0]` (the near plane, the
    /// position's z) and `ClipDistance[1]` (the far plane, its w minus z) and the draw says, in the dword at
    /// [`clip_info_offset`] of the SGPR data (bit 0 the near plane, bit 1 the far plane), which of them clip: the one
    /// stage serves every combination of PA_CL_CLIP_CNTL's two Z clip disables (a plane that does not clip writes 1.0,
    /// which no primitive is clipped by). The same dword carries the draw's point size: bits 16..31 are PA_SU_POINT_SIZE's size after
    /// PA_SU_POINT_MINMAX in 12.4 fixed point of the half size, so the stage writes `PointSize` = those bits / 8 (8 is one pixel; 0, which no draw
    /// writes for a point, is Vulkan's default 1.0). Part of the spec's words and hash only when set.
    pub clip_planes: bool,
    /// Vertex stage: the semantic of each parameter the stage exports, `(parameter, semantic)` (`semantic::out_semantics`).
    /// When it is not empty a parameter is written at the Location of its semantic (`semantic::out_location`) and one with no
    /// entry is not written: the interface by semantic, which does not depend on the pixel stage the stage is paired with.
    /// Empty: a parameter is written at the Location of its number (the registers' interface). Part of the spec's words and
    /// hash only when not empty.
    pub out_semantics: Vec<(u8, u8)>,
    /// Compute: the guest's thread numbering is built from the subgroup built-ins, not from `LocalInvocationId` and
    /// `LocalInvocationIndex` (see `T::lane_identity`): the guest's thread index in its group is
    /// `SubgroupId * 32 + SubgroupLocalInvocationId`, its 3D thread ids are cut from that index, the workgroup is declared
    /// as one row of the group's threads, and the pipeline must give 32-lane full subgroups. A group that is not a whole
    /// number of 32-lane subgroups keeps the old numbering and any cross-lane operation in it is a warning (a refusal), unless
    /// the spec has `lane_pad`: then the group runs padded to whole subgroups and the numbering is the same one.
    pub lane_identity: bool,
    /// Pixel stage: the program's export of a stencil value (the Z export's stencil channel, `FragStencilRefEXT`) is left out of the
    /// module: no `StencilExportEXT` capability, no `SPV_EXT_shader_stencil_export` extension, no output and no `StencilRefReplacingEXT`.
    /// The runtime sets it for a draw that exports the stencil (DB_SHADER_CONTROL bits 1 and 2) but does not consume the exported value:
    /// the stencil is not tested or the test and operations never read a reference value. Vulkan (VK_EXT_shader_stencil_export,
    /// FragStencilRefEXT): the exported value "will be used as the stencil reference value used in stencil testing", so with no stencil
    /// test reading a reference it has no effect. The early-fragment-test decision still treats the export as present (`T::stencil_dropped`).
    /// False: the export is declared as the program writes it (the old core's translations, tests). Part of the spec's words and hash only
    /// when set.
    pub stencil_dropped: bool,
    /// Compute, with `lane_identity`: the group's thread count is not a multiple of 32 and the group runs padded. The workgroup is
    /// declared as one row of the thread count rounded up to the next multiple of 32 (`T::pad_threads`), so every 32-lane subgroup
    /// is whole (Vulkan, VkPipelineShaderStageCreateFlagBits REQUIRE_FULL_SUBGROUPS: "subgroup sizes must be launched with all
    /// invocations active", valid when the local size in X is a multiple of the required subgroup size 32), and the invocations
    /// past the group start with their guest EXEC bit 0, as the last wave of a group starts with EXEC = the work-item valid mask
    /// (RDNA 2 ISA, section 3.12.1, Table 6: EXEC "workitem valid mask. Indicates which workitems are valid for this wavefront").
    /// The runtime sets it for a group whose translation needs subgroup operations (`Output::pad_needed`); a spec
    /// without it is the words and the hash it always had. Part of the spec's words and hash only when set.
    pub lane_pad: bool,
    /// Compute, bindless, a group of more than one thread (covcomp2, covcomp3): the module reads the per-dispatch partial-group word
    /// (`ring::PUSH_CS_PARTIAL`, push constant byte 4). A launch with the word 0 is whole groups and the module runs its own entry. With the word set,
    /// the group is the console's partial last thread group (COMPUTE_DISPATCH_INITIATOR.PARTIAL_TG_EN with COMPUTE_NUM_THREAD_PARTIAL, or
    /// USE_THREAD_DIMENSIONS with a dimension that is not a whole number of groups): a thread group of the counts' threads, packed as every group is
    /// (`partial_tail`: the thread ids, the thread-group word and the lanes of a group of that many threads; the first lanes' EXEC in the wave-mask
    /// and subgroup-wave modes). The runtime launches the last groups alone with the word set (`vkCmdDispatchBase`, or one indirect launch whose
    /// word says where the counts are). Part of the spec's words and hash only when set; the translation may decline (`Output::partial_tail` false:
    /// a spec that is not bindless compute of more than one thread), and the caller then clears the flag.
    pub partial_tail: bool,
    /// Vertex stage: the device's `maxVertexInputAttributes`, for a stage that has vertex attributes past it. The stage declares input
    /// variables (`Input`) only at Locations below the limit and reads each attribute of a Location at or past it as a raw buffer by device
    /// address (`mem::native_formatted`, the raw route of `raw_access`): Vulkan, "Shader Input and Output Locations": "Each effective Location
    /// must have a value less than the number of Location slots available for the given interface" and for the vertex input "The number of
    /// available vertex input Location slots is given by the maxVertexInputAttributes member of the VkPhysicalDeviceLimits structure". One
    /// translation per device limit, for the stages that have such an attribute (the runtime sets it from the format plan and the device,
    /// `stagedecode::limit_vertex_inputs`); a stage whose attributes all fit has `None` and its translation is as it was. Needs `bindless` and
    /// `addresses` (else the stage is refused by name, `fmtplan::refusal::VERTEX_INPUT_OVER_LIMIT`). Part of the spec's words and hash only
    /// when set.
    pub vertex_input_limit: Option<u32>,
    /// The program's own float mode, from its stage's RSRC1 (`floatmode::FloatMode`): the module declares its own Vulkan float controls
    /// and the OMOD, CLAMP and MODE rules follow it. None: no mode (the old core's translations, tests): the module declares none. Part of
    /// the spec's words and hash only when set.
    pub float_mode: Option<floatmode::FloatMode>,
    /// The program's own VGPR allocation (`vgprs::Allocation::of_field` of the VGPRS field [5:0] of its stage's RSRC1 and `wave64`: the
    /// encoded count rounded up to the gfx10.3 allocation granule). Only the M0-relative VGPR accesses (`v_movrels_b32` and the other
    /// relative forms) read it: the index is range checked against the allocation (`Allocation::range`), an index at or past it reads
    /// VGPR0 or drops the write (RDNA2 ISA 3.6.1). Any other program translates to the same module whatever it holds. None: no allocation
    /// (the old core's translations, tests): the relative index wraps at 256 as it always did. Part of the spec's words and hash only
    /// when set.
    pub vgprs: Option<crate::vgprs::Allocation>,
    /// What the pixel stage declares about where the depth and stencil tests run against it beyond the game's DEPTH_BEFORE_SHADER (which
    /// is `early_tests`): the case of a program that writes memory under a Z_ORDER that tests early and late (`TestsDeclare`, decided by the
    /// runtime from DB_SHADER_CONTROL, the program and the device's offer). `Nothing` for every other program, whatever it holds. Part of
    /// the spec's words and hash only when set, so a program that declares differently has another store key.
    pub tests_declare: TestsDeclare,
    /// Device-enabled ordered pixel interlock. The native translator replaces an admitted POPS
    /// wait and release with its exact region boundaries. A register-only ordered shader
    /// retains the entry/exit wrapping. The flag is part of the store key.
    pub pops_interlock: bool,
    /// Pixel stage (second form, covdbs2 row 74): the program's export of a sample mask (the Z export's mask channel, the `SampleMask` output) is left
    /// out of the module: no output, no store. The runtime sets it for a draw whose DB_SHADER_CONTROL.MASK_EXPORT_ENABLE (bit 8) is clear: the
    /// depth block reads no mask channel then, so the exported mask changes no coverage. Part of the spec's words (flag bit 40) and hash only when set.
    pub smask_dropped: bool,
    /// Pixel stage (second form, covdbs2 row 73): the alpha of the program's Z export (MRTZ, enabled channel 0x8), which DB_SHADER_CONTROL.COVERAGE_TO_MASK_ENABLE
    /// (bit 7) makes the alpha that alpha to coverage reads, is written to the alpha of the colour output at Location 0 and the alpha of the program's
    /// own export to colour target 0 is not (Vulkan's alpha to coverage reads the alpha of the Location 0 output alone). Part of the spec's words
    /// (flag bit 41) and hash only when set.
    pub mrtz_alpha_color0: bool,
    /// Pixel stage (second form, covdbs2 row 83): the module declares `PostDepthCoverage` (capability SampleMaskPostDepthCoverage, extension
    /// SPV_KHR_post_depth_coverage), so the `SampleMask` input holds the coverage after the early depth and stencil tests, as DB_SHADER_CONTROL.
    /// PRE_SHADER_DEPTH_COVERAGE_ENABLE (bit 23) asks of the coverage input. Part of the spec's words (flag bit 42) and hash only when set.
    pub post_depth_coverage: bool,
    /// The pixel stage's input words (`PsWords`): the position corner and the wrapped interpolant channels. Part of the spec's words and
    /// hash only when not the default.
    pub ps_words: PsWords,
    /// Vertex stage: the layout of the position exports after POS0 (`posexport`): PA_CL_VS_OUT_CNTL under `posexport::MASK`. The
    /// exports to POS1 to POS3 land in the built-ins the word names (point size, layer, viewport index, clip and cull distances); None:
    /// no layout is known and such an export is the named refusal `export_pos_channels_undefined`. A program that exports nothing after POS0
    /// has None (`posexport::spec_word`), so its translation is the same for every word. Part of the spec's words and hash only when set.
    pub vs_out: Option<u32>,
    /// The pixel stage's output forms (`psout`): per-pixel AA masks and the depth offset of line and point primitives. The default builds nothing;
    /// part of the spec's words and hash only when not the default.
    pub ps_out: psout::PsOut,
    /// The rasterizer-state forms of a stage (`PaForm`): the user clip planes, the programmable near plane, the window-space position
    /// transform and the linear interpolation of the second forms (`covpa2v2`). Default: none, the stored form. Part of the spec's words
    /// and hash only when not the default, so the stored form's bytes, keys and golden are as they were.
    pub pa_form: PaForm,
    /// Pixel stage: the colour export of one slot folded for FORCE_DST_ALPHA_1 (`AlphaFold`; a session-only second form). None for every stored
    /// form. Part of the spec's words and hash only when set.
    pub alpha_fold: Option<AlphaFolds>,
}

/// The rasterizer-state forms a second form of a stage has (`Spec::pa_form`; Vulkan fixes each of them in the shader: a `ClipDistance` or
/// `CullDistance` output, a position rewrite, an interpolation decoration). The vertex stage's four fields read their per-draw values from the
/// SGPR data's vertex form block ([`vertex_form_info_offset`]); the pixel stage's one is a decoration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PaForm {
    /// Vertex: the user clip planes declared (bits 0..5, one output element each, in plane order); bit 7: they cull (`CullDistance`) instead of
    /// clipping (`ClipDistance`).
    pub ucp: u8,
    /// Vertex: the programmable near plane (PA_CL_CLIP_CNTL.ZCLIP_PROG_NEAR_ENA): the near distance is `a * z + b * w` from the block.
    pub prog_near: bool,
    /// Vertex: the position is rewritten from the console's transform (window-space formats, a mirrored x, a scale the Vulkan viewport cannot hold).
    pub xform: bool,
    /// Vertex: with `xform`, the clip planes x = +-w and y = +-w of the console's own clip volume are four more clip distances (the position is
    /// no longer the viewport's own clip space).
    pub xy_clip: bool,
    /// Pixel: every perspective barycentric input is the linear one and every interpolated input is `NoPerspective`.
    pub persp_off: bool,
    /// Pixel: the module of one bit pass of a stencil export (the runtime's `StencilBitPlan`, on a device without VK_EXT_shader_stencil_export). The Z
    /// export's stencil value is not an output (as with `Spec::stencil_dropped`, which the pass module has too), and a fragment whose exported value has
    /// bit `b` (0 to 7) clear is discarded (`OpKill`), so the pass's fixed-function stencil store (REPLACE of 0xFF under the write mask `1 << b`) reaches
    /// only the fragments that export that bit as 1. `None` (the default): the export is declared or dropped as `Spec::stencil_dropped` says. Held in
    /// the word as `b + 1` in bits 12 to 15. A form field and not a `Spec` field because every other `Spec` literal of the runtime names each field.
    pub stencil_bit: Option<u8>,
    /// Pixel: the module of one class pass of a stencil export (the runtime's `StencilClassPlan`, on a device without VK_EXT_shader_stencil_export), `(value, mask)`.
    /// The Z export's stencil value is not an output (as with `stencil_bit`), and a fragment whose exported value `v` has `v & mask != value` is discarded
    /// (`OpKill`), so the pass (the game's draw, with the stencil reference register set to `value`) runs only the fragments of that class of exported value.
    /// `mask` is never 0 (a class of every value is the plain module without the export) and `value & !mask` is 0. Held in the word as `value` in bits 16 to 23
    /// and `mask` in bits 24 to 31, with no `stencil_bit`.
    pub stencil_class: Option<(u8, u8)>,
}

impl PaForm {
    /// The planes the vertex form declares, and whether they cull.
    pub fn ucp_planes(self) -> u32 {
        u32::from(self.ucp & 0x3F).count_ones()
    }

    pub fn ucp_culls(self) -> bool {
        self.ucp & 0x80 != 0
    }

    /// Whether the vertex stage's translation changes.
    pub fn vertex_part(self) -> bool {
        self.ucp & 0x3F != 0 || self.prog_near || self.xform || self.xy_clip
    }

    /// The `ClipDistance` elements the form adds after the stage's own: the user planes (unless they cull) and the four x, y planes.
    pub fn clip_elements(self) -> u32 {
        (if self.ucp_culls() { 0 } else { self.ucp_planes() }) + if self.xy_clip { 4 } else { 0 }
    }

    /// The `CullDistance` elements the form adds after the stage's own.
    pub fn cull_elements(self) -> u32 {
        if self.ucp_culls() { self.ucp_planes() } else { 0 }
    }

    /// The form as one word (the spec's words), and back.
    pub fn bits(self) -> u32 {
        u32::from(self.ucp) | u32::from(self.prog_near) << 8 | u32::from(self.xform) << 9 | u32::from(self.xy_clip) << 10 | u32::from(self.persp_off) << 11
            | u32::from(self.stencil_bit.map_or(0, |bit| (bit & 7) + 1)) << 12
            | self.stencil_class.map_or(0, |(value, mask)| u32::from(value & mask) << 16 | u32::from(mask) << 24)
    }

    /// The form of a word of `bits`; None for a word `bits` never writes (bit 6, a stencil bit code above 8, a class whose value has a bit outside its mask or whose
    /// mask is 0, a class beside a stencil bit).
    pub fn from_bits(w: u32) -> Option<PaForm> {
        let stencil = (w >> 12) & 0xF;
        let (value, mask) = ((w >> 16) as u8, (w >> 24) as u8);
        let class = match (mask, value) {
            (0, 0) => None,
            (0, _) => return None,
            (mask, value) if value & !mask == 0 => Some((value, mask)),
            _ => return None,
        };
        (w & 0x40 == 0 && stencil <= 8 && (class.is_none() || stencil == 0)).then(|| PaForm {
            ucp: w as u8, prog_near: w >> 8 & 1 != 0, xform: w >> 9 & 1 != 0, xy_clip: w >> 10 & 1 != 0, persp_off: w >> 11 & 1 != 0,
            stencil_bit: (stencil as u8).checked_sub(1),
            stencil_class: class,
        })
    }
}

/// The execution mode a pixel stage declares for its depth and stencil tests beyond `Spec::early_tests` (`Spec::tests_declare`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TestsDeclare {
    /// No declaration of its own: Vulkan's default order, or the one `early_tests` and `early_ok` give.
    #[default]
    Nothing,
    /// `EarlyFragmentTests` (SPIR-V execution mode 9; Vulkan, Fragment Operations: the tests are performed before fragment shading).
    EarlyFragmentTests,
    /// `EarlyAndLateFragmentTestsAMD` (execution mode 5017 of SPV_AMD_shader_early_and_late_fragment_tests, Vulkan feature
    /// `shaderEarlyAndLateFragmentTests` of VK_AMD_shader_early_and_late_fragment_tests): the early test culls the program, the late test follows
    /// it. Only for a device that offers it (`offer_modes::Modes::early_and_late`).
    EarlyAndLateFragmentTests,
}

impl TestsDeclare {
    /// The spec word's code (`Spec::to_words`): 1 and 2.
    fn code(self) -> Option<u8> {
        match self {
            TestsDeclare::Nothing => None,
            TestsDeclare::EarlyFragmentTests => Some(1),
            TestsDeclare::EarlyAndLateFragmentTests => Some(2),
        }
    }

    fn of_code(c: u8) -> Option<TestsDeclare> {
        match c {
            1 => Some(TestsDeclare::EarlyFragmentTests),
            2 => Some(TestsDeclare::EarlyAndLateFragmentTests),
            _ => None,
        }
    }
}

/// The refusal for a pixel stage that declares its tests (`Spec::tests_declare`) and also exports depth or stencil: the translation
/// declares neither form for such a program (Vulkan, Fragment Operations: with `DepthReplacing` or `StencilRefReplacingEXT` the
/// early tests are not the ones declared), so the declaration the draw asked for would not be the one the module carries.
pub const TESTS_DECLARE_WITH_DEPTH_EXPORT: &str = "pixel_tests_declared_with_depth_or_stencil_export";

/// The guest page table of GPU-resolved chains (`Spec::gpu_loads`,
/// `gpu_res`): per 4 KiB page of [PT_BASE, PT_END) a u64, the device address
/// where the page's contents are for the GPU (0: none).
pub const PT_BASE: u64 = 0x10_0000_0000;
pub const PT_END: u64 = 0x18_0000_0000;
pub const PT_PAGE_SHIFT: u32 = 12;
/// Byte offset, from the table's address, of the u64 device address of
/// its feedback words (u32: reads through unmapped pages, then the last
/// such guest address, low and high).
pub const PT_FEEDBACK: u64 = ((PT_END - PT_BASE) >> PT_PAGE_SHIFT) * 8;

/// The largest SGPR data a uniform-buffer binding holds (`Spec::sgpr_ubo`;
/// Vulkan guarantees maxUniformBufferRange >= 16 KiB).
pub const SGPR_UBO_MAX_DWORDS: u32 = 4096;
/// A batched compute translation's uniform window of the ring
/// (`Spec::sgpr_ubo` 3; needs maxUniformBufferRange >= 64 KiB).
pub const SGPR_WINDOW_DWORDS: u32 = 16384;

/// Dwords per workgroup in a batched dispatch's table (`Spec::batched`):
/// the command's SGPR data offset, the workgroup's x in its command.
pub const BATCH_ENTRY_DWORDS: u32 = 2;
/// A batched translation's push constant with this bit set holds the
/// command's own SGPR data offset (a dispatch of its own, no table).
pub const BATCH_SINGLE: u32 = 1 << 31;
/// Dwords per draw in a batched draw's table (`Spec::batched`): the vertex
/// and the pixel stage's SGPR data offsets.
pub const BATCH_DRAW_ENTRY_DWORDS: u32 = 2;
/// The location of the flat varying that carries a batched draw's pixel
/// stage's SGPR data offset (the vertex stage's parameters must leave it
/// free: `Output::param_mask` bit 28; a pixel stage reading a parameter
/// there is not translated batched). 28 keeps the interface within the
/// 128-component limits with the built-ins (a pixel stage's up to 12:
/// 28 * 4 + 1 + 12 = 125); at 31 the validation layer reported the batched
/// stages over maxVertexOutputComponents and maxFragmentInputComponents
/// (2026-11-18, while the GPU-resolved draws lost the device).
pub const BATCH_VARYING: u32 = 28;
/// The locations a stage's interface may use (`bary_gs_io`'s free ones lie
/// below it).
pub const VARYING_LOCATIONS: u32 = 31;

/// The byte offset of a stage's SGPR data offset in the push constants
/// (`Spec::sgpr_pc`): the vertex and pixel stages of a draw push both.
pub fn sgpr_pc_offset(stage: Stage) -> u32 {
    match stage {
        Stage::Fragment => 4,
        Stage::Vertex | Stage::Compute | Stage::MeshGs(_) | Stage::TessEval => 0,
    }
}

/// The analysis seeds of a stage's program as the engine runs it: a tessellation evaluation program's wave starts with the off-chip LDS base in s4 (AMD
/// RDNA 2 ISA 3.12.2, "Primitive Shader (GS)" SGPR 4), the base of the engine's own ring (`tess::ring_plan`), so a buffer access at that SOFFSET names no
/// resource (`analysis::Plan::rings`). Every other stage has the default seeds (the analysis as it was). Cost: nothing per frame; one match at plan time.
pub fn stage_seeds(stage: Stage) -> crate::analysis::Seeds {
    match stage {
        Stage::TessEval => crate::analysis::Seeds {
            rings: [Some(tess::DOMAIN_OFFCHIP_SGPR), None],
            front_vgpr: Some((tess::DOMAIN_REL_PATCH_VGPR, tess::REL_PATCH_MAX)),
            ..Default::default()
        },
        Stage::Vertex | Stage::Fragment | Stage::Compute | Stage::MeshGs(_) => crate::analysis::Seeds::default(),
    }
}

/// The analysis seeds of a spec's program as the engine runs it: `stage_seeds`, and for the hull pass (`Stage::Compute` with `tess::RSRC2_HULL`) the
/// front-end wave state (`Seeds::hull_user`, the HS's user words are the spec's user words less the prefix and the block), the largest thread id of
/// its group (`cs_local_size`) and the two rings of the hull wave (s2 off-chip, s4 factor). One function for every site that analyses a spec's program,
/// so the plan the translation uses and the plan the draw binds descriptors from are one. Cost: a match and a few compares at plan time.
pub fn spec_seeds(spec: &Spec) -> crate::analysis::Seeds {
    if spec.stage == Stage::Compute && spec.cs_rsrc2 & tess::RSRC2_HULL != 0 {
        let user = u32::from(spec.user_sgprs).saturating_sub(tess::HULL_PREFIX_DWORDS + tess::HULL_BLOCK_DWORDS);
        return crate::analysis::Seeds {
            tid_max: [Some(spec.cs_local_size[0].saturating_sub(1)), None, None],
            hull_user: Some(user.min(255) as u8),
            rings: [Some(tess::HULL_OFFCHIP_SGPR), Some(tess::HULL_FACTOR_SGPR)],
            front_vgpr: None,
        };
    }
    stage_seeds(spec.stage)
}

/// As derived, except that `base_instance_sgpr`, `sgpr_pc` and the later
/// switches are hashed only when set: translations and pipelines keyed by
/// the hash of a spec without them keep their keys (pipeline cache files
/// are named by them).
impl std::hash::Hash for Spec {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.stage.hash(state);
        self.user_sgprs.hash(state);
        self.user_base.hash(state);
        self.code_base.hash(state);
        self.wave64.hash(state);
        self.ps_input_addr.hash(state);
        self.ps_inputs.hash(state);
        self.barycentric.hash(state);
        self.mrt.hash(state);
        self.cs_local_size.hash(state);
        self.cs_rsrc2.hash(state);
        self.resources.hash(state);
        self.binding_base.hash(state);
        self.probe.hash(state);
        self.dump.hash(state);
        self.force_dispatcher.hash(state);
        self.dispatcher_for_loops.hash(state);
        self.reg_vars.hash(state);
        self.lane_guards.hash(state);
        self.mip_views.hash(state);
        self.lod_stats.hash(state);
        self.lod_lean.hash(state);
        self.early_tests.hash(state);
        if self.early_ok {
            0x4541_524Cu32.hash(state);
        }
        self.per_lane.hash(state);
        self.lane_votes.hash(state);
        if self.lockstep_off {
            0x4C4F_4646u32.hash(state);
        }
        if self.sg_waves {
            0x5347_5756u32.hash(state);
        }
        if self.hw_bounds {
            0x4842_4E44u32.hash(state);
        }
        if self.dom_nest {
            0x444F_4D4Eu32.hash(state);
        }
        if let Some(s) = self.base_instance_sgpr {
            s.hash(state);
        }
        if let Some(o) = self.sgpr_pc {
            0x5350_4330u32.hash(state);
            o.hash(state);
        }
        if self.addresses {
            0x4144_4452u32.hash(state);
        }
        if self.batched {
            0x4241_5443u32.hash(state);
        }
        if self.write_marks {
            0x4D41_524Bu32.hash(state);
        }
        if self.marks_untouched {
            0x4D55_4E54u32.hash(state);
        }
        if self.mark_twice {
            0x4D32_5458u32.hash(state);
        }
        if self.touch_twice {
            0x5454_5754u32.hash(state);
        }
        if self.part_twice {
            0x5054_5754u32.hash(state);
        }

        if self.dep_loads {
            0x4445_504Cu32.hash(state);
        }
        if self.marks_part {
            0x4D50_5254u32.hash(state);
        }
        if self.marks_held {
            0x4D48_4C44u32.hash(state);
        }
        if self.touch_test {
            0x5454_5354u32.hash(state);
        }
        if self.sgpr_ubo != 0 {
            (0x5542_4F00u32 | self.sgpr_ubo as u32).hash(state);
        }
        if self.gpu_loads != 0 || self.gpu_res != 0 {
            0x4750_5552u32.hash(state);
            self.gpu_loads.hash(state);
            self.gpu_res.hash(state);
            if self.pt_linear {
                0x4C49_4E52u32.hash(state);
            }
        }
        if self.sg_appends {
            0x5347_4150u32.hash(state);
        }
        if self.known_active {
            0x4B41_4354u32.hash(state);
        }
        if self.bary_gs {
            0x4247_5348u32.hash(state);
        }
        if self.pkrtz_rtz {
            0x504B_5254u32.hash(state);
        }
        if self.bindless {
            0x424E_444Cu32.hash(state);
        }
        if self.clip_planes {
            // (The form's control dword also carries the point size and the stage writes `PointSize` from it: another form than the one
            // `CLIP` stood for, so another key.)
            0x434C_5053u32.hash(state);
        }
        if !self.out_semantics.is_empty() {
            0x4F53_454Du32.hash(state);
            self.out_semantics.hash(state);
        }
        if self.lane_identity {
            0x4C41_4944u32.hash(state);
        }
        if self.stencil_dropped {
            0x5354_4452u32.hash(state);
        }
        if self.lane_pad {
            0x4C50_4144u32.hash(state);
        }
        if self.partial_tail {
            0x5054_4C31u32.hash(state);
        }
        if let Some(n) = self.vertex_input_limit {
            0x5649_4C4Du32.hash(state);
            n.hash(state);
        }
        if let Some(fm) = self.float_mode {
            0x464C_4D44u32.hash(state);
            fm.hash(state);
        }
        if let Some(a) = self.vgprs {
            0x5647_5052u32.hash(state);
            a.hash(state);
        }
        if self.tests_declare != TestsDeclare::Nothing {
            0x5444_434Cu32.hash(state);
            self.tests_declare.hash(state);
        }
        if self.pops_interlock {
            0x504F_5053u32.hash(state);
        }
        if self.smask_dropped {
            0x534D_4452u32.hash(state);
        }
        if self.mrtz_alpha_color0 {
            0x4D5A_4130u32.hash(state);
        }
        if self.post_depth_coverage {
            0x5044_4356u32.hash(state);
        }
        if !self.ps_words.is_default() {
            0x5053_5744u32.hash(state);
            self.ps_words.hash(state);
        }
        if let Some(w) = self.vs_out {
            0x5653_4F54u32.hash(state);
            w.hash(state);
        }
        if !self.ps_out.is_default() {
            0x5053_4F55u32.hash(state);
            self.ps_out.hash(state);
        }
        if self.pa_form != PaForm::default() {
            0x5041_464Du32.hash(state);
            self.pa_form.hash(state);
        }
        if self.sample_mode != SampleMode::Single {
            0x5341_4D50u32.hash(state);
            self.sample_mode.hash(state);
        }
        if let Some((t, tag)) = self.outlier {
            0x4F55_544Cu32.hash(state);
            t.hash(state);
            tag.hash(state);
        }
        if let Some(f) = self.alpha_fold {
            0x464F_4C44u32.hash(state);
            f.hash(state);
        }
    }
}

/// Spill slots of a stage without LDS (`T::spill_var`): one dword per
/// 128 bytes of LDS address (a spill slot holds a dword per lane, 128 bytes
/// for wave32 and 256 for wave64), the first 8 KiB.
pub const SPILL_SLOTS: u32 = 64;

/// Entries of an image table bound as one array of sampled images
/// (`ResKind::ImageTable`); later entries are not reachable.
pub const IMAGE_TABLE_LEN: u32 = 64;
/// The most entries one image table has in a bindless command's block (one dword each, after the block's fixed part: 64 KiB at the
/// most for a table). A table of more is refused by name; the count is the table's own (a V#'s range check or the length the
/// analysis proved), never cut.
pub const IMAGE_TABLE_MAX: u32 = 16384;

/// RDNA2 ISA Table 45, T#: a shader selects a 32-byte descriptor by its
/// byte offset. A bound table admits an unsigned descriptor index below its
/// recorded count. The translator and the replay's concrete evaluator lower
/// the same operations into SPIR-V instructions and Rust values respectively.
struct ImageTableIndex<T>(T);

impl<T: Copy> ImageTableIndex<T> {
    fn from_offset<E>(offset: T, shift: impl FnOnce(T, u32) -> Result<T, E>) -> Result<Self, E> {
        shift(offset, 5).map(Self)
    }

    fn below<R>(&self, entries: T, unsigned_less: impl FnOnce(T, T) -> R) -> R {
        unsigned_less(self.0, entries)
    }
}

/// The two edges of the unsigned comparison consumed by the translated
/// descriptor selection and its out-of-range refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageTableIndexBranch {
    BelowCount,
    AtOrAboveCount,
}

#[inline]
fn image_table_index_predicate<P: crate::seal::EvaluationPolicy>(
    evaluation: &mut crate::seal::Evaluation<'_, P>, byte_offset: u32, entries: u32,
) -> bool {
    let index = ImageTableIndex::from_offset(byte_offset, |word, shift| Ok::<_, std::convert::Infallible>(word >> shift))
        .expect("a 32-byte descriptor shift is defined");
    if index.below(entries, |index, entries| index < entries) {
        crate::decide!(P, evaluation, "draw.stage.image_table_selection.inside", true)
    } else {
        crate::decide!(P, evaluation, "draw.stage.image_table_selection.outside", false)
    }
}

#[inline]
pub fn admit_image_table_index<P: crate::seal::EvaluationPolicy>(
    evaluation: &mut crate::seal::Evaluation<'_, P>, byte_offset: u32, entries: u32,
) -> bool {
    let inside = image_table_index_predicate(evaluation, byte_offset, entries);
    crate::consume_decision!(P, evaluation, "draw.stage.image_table_selection.consume", inside)
}

pub fn image_table_index_branch(byte_offset: u32, entries: u32) -> ImageTableIndexBranch {
    if admit_image_table_index(&mut crate::seal::Evaluation::off(), byte_offset, entries) {
        ImageTableIndexBranch::BelowCount
    } else {
        ImageTableIndexBranch::AtOrAboveCount
    }
}

pub fn image_table_index_in_bounds(byte_offset: u32, entries: u32) -> bool {
    image_table_index_branch(byte_offset, entries) == ImageTableIndexBranch::BelowCount
}

#[test]
fn image_table_index_branch_decides_every_descriptor_byte_at_the_edge() {
    use ImageTableIndexBranch::{AtOrAboveCount, BelowCount};
    for count in [0, 1, IMAGE_TABLE_LEN, IMAGE_TABLE_MAX] {
        let boundary = count * 32;
        for offset in boundary.saturating_sub(32)..boundary + 32 {
            assert_eq!(image_table_index_branch(offset, count),
                if offset < boundary { BelowCount } else { AtOrAboveCount });
        }
        assert_eq!(image_table_index_branch(u32::MAX, count), AtOrAboveCount);
    }
}

/// Views bound for a storage image whose program selects mip levels
/// (`BindingKind::StorageImageMips`).
pub const MIP_VIEWS: u32 = 16;

// The bindless table (`Spec::bindless`).
//
// Vulkan, "DescriptorSet and Binding Assignment": "If multiple shader variables with the same set and binding values are
// declared in a single shader" but "with different declared types, where any of those are not supported by the relevant
// bound descriptor", the shader "can only be executed if the variables with the unsupported type are not statically
// used". One binding holding views of several image types would therefore make every program that declares two kinds
// invalid; the table has one array binding per (view dimension, numeric class) instead, so each variable's declared type
// is the type of every descriptor in its array.

/// The descriptor set of the bindless table: the same layout in every program.
pub const BINDLESS_SET: u32 = 0;

/// Byte offset in the fixed layout's push constants of the device address (u64) of the SGPR data of a stage: the vertex or compute
/// stage's, the pixel stage's.
pub fn push_sgpr_addr_offset(stage: Stage) -> u32 {
    if stage == Stage::Fragment { 32 } else { 24 }
}
/// The program's own push-descriptor set (SGPR data, buffers, the watchdog, image tables, mip-view storage images).
pub const PUSH_SET: u32 = 1;
/// The binding of the sampler array.
pub const BINDLESS_SAMPLERS: u32 = 0;
/// Elements of the sampler array. Vulkan's minimum for `maxSamplerAllocationCount` is 4000.
pub const BINDLESS_SAMPLER_SLOTS: u32 = 2048;
/// The image view kinds the table has an array for: the host view type a shader image dimension is bound with.
pub const BINDLESS_DIMS: u32 = 8;
/// The last array kind: texel buffers (`BindingKind::TexelBuffer`), a sampled array of uniform texel buffer views and a storage
/// array of storage texel buffer views for each numeric class.
pub const BINDLESS_DIM_TEXEL: u32 = 7;
/// Elements of the array of 2D float sampled images (the common kind), and of every other image array.
pub const BINDLESS_SLOTS_2D_FLOAT: u32 = 65536;
pub const BINDLESS_SLOTS_OTHER: u32 = 4096;
/// Bindings of the bindless set: the samplers, then a sampled array and a storage array per (dimension, class).
pub const BINDLESS_BINDINGS: u32 = 1 + 2 * BINDLESS_DIMS * 3;
/// Dwords per resource in the SGPR data's bind block: the table index of the resource (0: the null slot), and, for a
/// sampler resource, of its depth-comparing form, or, for a `D3OrD2` image, of its 2D variable.
pub const BIND_INFO_DWORDS: u32 = 2;
/// An image table's row of the bind block (an `ImageTable` resource has no view index of its own): dword 0 is where the entries
/// from [`IMAGE_TABLE_LEN`] on are in the block (entry `k` at `row[0] + k - IMAGE_TABLE_LEN`; unused while the table has no more
/// than `IMAGE_TABLE_LEN` entries), dword 1 the count of entries the table has (an index at or past it is out of range).
pub const TABLE_ROW_OVERFLOW: u32 = 0;
/// See [`TABLE_ROW_OVERFLOW`].
pub const TABLE_ROW_LEN: u32 = 1;

/// The index (0..[`BINDLESS_DIMS`]) of the array a shader image dimension is bound from: 1D and 2D images are 2D views.
/// `D3OrD2` is the 3D kind (its 2D variable is `D2`).
pub fn bindless_dim(dim: ImageDim) -> u32 {
    match dim {
        ImageDim::D1 | ImageDim::D2 => 0,
        ImageDim::D1Array | ImageDim::D2Array => 1,
        ImageDim::D3 | ImageDim::D3OrD2 => 2,
        ImageDim::Cube => 3,
        ImageDim::CubeArray => 4,
        ImageDim::D2Msaa => 5,
        ImageDim::D2MsaaArray => 6,
    }
}

fn bindless_class(class: NumClass) -> u32 {
    match class {
        NumClass::Float => 0,
        NumClass::Sint => 1,
        NumClass::Uint => 2,
        NumClass::Any => unreachable!("a bindless array holds one concrete class"),
    }
}

/// The binding of the sampled-image array for a dimension index (`bindless_dim`) and numeric class.
pub fn bindless_sampled_binding(dim: u32, class: NumClass) -> u32 {
    1 + dim * 3 + bindless_class(class)
}

/// The binding of the storage-image array.
pub fn bindless_storage_binding(dim: u32, class: NumClass) -> u32 {
    1 + BINDLESS_DIMS * 3 + dim * 3 + bindless_class(class)
}

/// Elements of the array at binding `binding` of the bindless set, and its descriptor type's kind
/// (0 sampler, 1 sampled image, 2 storage image); None past the last binding.
pub fn bindless_binding_shape(binding: u32) -> Option<(u32, u32)> {
    let images = BINDLESS_DIMS * 3;
    match binding {
        BINDLESS_SAMPLERS => Some((BINDLESS_SAMPLER_SLOTS, 0)),
        b if b <= images => Some((if b == 1 { BINDLESS_SLOTS_2D_FLOAT } else { BINDLESS_SLOTS_OTHER }, 1)),
        b if b <= 2 * images => Some((BINDLESS_SLOTS_OTHER, 2)),
        _ => None,
    }
}

/// Count slots per counter bank of the LOD-statistics binding: with
/// `Spec::lod_lean` a subgroup adds its lanes to the slot its position
/// selects (one address per bank held every subgroup's atomic in turn), the
/// CPU sums them.
pub const LOD_COUNT_SLOTS: u32 = 8;
/// The LOD-statistics binding (`Spec::lod_stats`): per counter bank the
/// finest mip sampled (dwords 0..256; 15: none), then LOD_COUNT_SLOTS
/// counts of sampling lanes (dwords 256 + 256 * slot + bank; slot 0 alone
/// without `Spec::lod_lean`).
pub const LOD_STATS_DWORDS: u32 = 256 + 256 * LOD_COUNT_SLOTS;
/// LOD information of a sampled image, filled from its T# when binding
/// (resource info dword 0 of an image; one dword per entry of an image
/// table from [`lod_info_offset`]): counting enabled (T# word 5 bit 25,
/// LOD_HDW_CNT_EN) in bit 31, the counter bank (word 6 bits 0..7) in
/// bits 0..7. The old layout (`!Spec::bindless`) holds the T#'s base level
/// in bits 8..11; the fixed layout's feedback (`lodfeed::info_word`) holds
/// the view's level count minus one there, its minimum LOD in bits 12..23 and the T#'s base level in bits 24..27.
pub const LOD_INFO_ENABLED: u32 = 1 << 31;

/// Dword offset of the device address (low, high dword; 0: none) of the frame's LOD feedback buffer in the SGPR data of a fixed-layout
/// stage translated with `Spec::lod_stats` (`lodfeed`): the dword after the stage's clip control or presence word, which sits at
/// [`sgpr_data_dwords_bindless`] (a compute stage has none of them and leaves that dword unused). Put after them so that the offsets of every
/// program that carries no feedback stay where they were (the stored translations' keys and layouts are unchanged).
pub fn lod_feed_offset(plan: &Plan) -> u32 {
    sgpr_data_dwords_bindless(plan) + 1
}

/// Probe register flags (see `Spec::probe`).
pub const PROBE_SGPR: u32 = 1 << 12;
pub const PROBE_UINT: u32 = 1 << 13;
pub const PROBE_SINT: u32 = 1 << 14;

/// Dwords per invocation in the debug binding: VGPRs 0..256, SGPRs at 256
/// (128), SCC at 384, execution count at 385.
pub const DUMP_STRIDE: u32 = 512;
/// Size of the debug binding in dwords (up to 8192 invocations: a vertex
/// of each of thousands of instances).
pub const DUMP_DWORDS: u32 = 8192 * DUMP_STRIDE;
/// Flag in a vertex dump's instance count: positions only (see `Spec::dump`).
pub const DUMP_POS: u32 = 1 << 31;
/// Private replay result layout: a counter followed by this many words per
/// slot: hit count, register value, and three invocation identity words.
pub const PRIVATE_PROBE_SLOT_WORDS: u32 = 5;
pub const PRIVATE_PROBE_MAX_SLOTS: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrivateProbe {
    pub pc: u32,
    /// VGPRs 0..256, followed by SGPRs 0..128.
    pub register_word: u32,
    pub slots: u32,
}
/// Vertex slots per instance of a positions-only dump.
pub const DUMP_POS_VERTICES: u32 = 64;

/// The vertex outlier census (`Spec::outlier`): slots of the debug binding, `OUTLIER_STRIDE`
/// dwords each: [code hash low, high, vertices counted, the largest magnitude (f32 bits), a
/// sample position x, y, z, w (f32 bits), the sample's first two user-data SGPRs, 0, 0].
pub const OUTLIER_SLOTS: u32 = 32768;
pub const OUTLIER_STRIDE: u32 = 12;

/// The census slot of a program's code hash (`Spec::outlier`).
pub fn outlier_slot(tag: u64) -> u32 {
    (tag.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 49) as u32 & (OUTLIER_SLOTS - 1)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BindingKind {
    /// u32 array: user data, resolved scalar loads, resource info blocks
    /// (see [`SGPR_DATA_USER`], [`load_offsets`], [`res_info_offset`]).
    SgprData,
    /// The same data as a uniform buffer (`Spec::sgpr_ubo`): uvec4 array.
    SgprUniform,
    /// Raw u32 storage buffer: a V# range or a global base address.
    Buffer(usize),
    Image(usize),
    /// The 2D variable of an `ImageDim::D3OrD2` resource (`Image` holds
    /// its 3D one).
    ImageAlt(usize),
    StorageImage(usize),
    /// MIP_VIEWS storage images, one view per mip level from the T#'s base
    /// level (views past its last level repeat the last): image_store_mip
    /// and image_load_mip select one by their mip operand, the other
    /// instructions use the first.
    StorageImageMips(usize),
    /// IMAGE_TABLE_LEN sampled images: the entries of an image table.
    ImageArray(usize),
    /// A sampler resource's S# for its instructions without depth comparison.
    Sampler(usize),
    /// The same S# with depth comparison enabled, for its depth-compare
    /// instructions (Vulkan samplers compare only for Dref instructions and
    /// must not be used otherwise; the title uses some samplers both ways).
    CompareSampler(usize),
    /// u32 array: the global data share (GDS_BYTES), shared by all shaders.
    Gds,
    /// u32 array of DUMP_DWORDS: register dumps (`Spec::dump`).
    Debug,
    /// u32 array of WATCHDOG_DWORDS: the loop watchdog's record (see [`LOOP_LIMIT`]).
    Watchdog,
    /// u32 array of LOD_STATS_DWORDS: the LOD statistics (`Spec::lod_stats`).
    LodStats,
    /// A buffer resource read through its device address (`Spec::addresses`):
    /// no descriptor (its `binding` is unused); the runtime places it as a
    /// `Buffer` and writes the address block.
    Address(usize),
    /// u32 array: mirror mode's written-bit map (`Spec::write_marks`).
    Marks,
    /// A formatted buffer resource read or written through a texel buffer view (`FORMAT_NATIVE`, `fmtplan::Form::Texel`): an
    /// element of the bindless table's texel buffer arrays (`BINDLESS_DIM_TEXEL`; storage when its binding is a storage one),
    /// at the index the bind block holds.
    TexelBuffer(usize),
}

/// Size of the global data share.
pub const GDS_BYTES: u32 = 64 << 10;

/// Loop watchdog (only in builds with the `loop-watchdog` feature; a default build translates loops unchanged):
/// an invocation of a program with backward branches leaves
/// after this many blocks. A lane that never leaves a loop would otherwise
/// run until the driver declares the device lost (seen in Outpost Passage),
/// which also stalls other applications' GPU work. A stopped invocation adds
/// 1 to dword 0 of the watchdog binding and stores its program address
/// (from the SGPR data, `code_base_offset`) in dwords 1 (low) and 2 (high)
/// and its SGPRs s0-s31 in dwords 4-35 (the last stopped invocation's).
/// 2^16 since 2026-11-11 (2^20 before): a culling program's plane loop
/// running on a wrong count took ~450 ms of GPU to reach 2^20 blocks (~430
/// ns a block), a walk's 584 ms frame; level loads (2026-10-12/13) and a
/// 9-level tour (2026-11-11) at 2^14 stopped nothing.
pub const LOOP_LIMIT: u32 = 1 << 16;
/// The limit translations use: LOOP_LIMIT unless set (`set_loop_limit`;
/// diagnosis of device losses, `DS_LOOP_LIMIT`: a lower limit names a
/// shader whose every invocation loops long instead of losing the device).
static LOOP_LIMIT_SET: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub fn set_loop_limit(n: u32) {
    LOOP_LIMIT_SET.store(n, std::sync::atomic::Ordering::Relaxed);
}

pub fn loop_limit() -> u32 {
    match LOOP_LIMIT_SET.load(std::sync::atomic::Ordering::Relaxed) {
        0 => LOOP_LIMIT,
        n => n,
    }
}
/// Size of the watchdog binding in dwords (`LOOP_LIMIT`'s record).
pub const WATCHDOG_DWORDS: u32 = 36;
/// The first of the watchdog record's SGPR dwords (s0-s31).
pub const WATCHDOG_SGPRS_AT: u32 = 4;

#[derive(Clone, Debug, Hash)]
pub struct Binding {
    pub binding: u32,
    pub kind: BindingKind,
}

impl Binding {
    /// Plan resource index of a resource binding.
    pub fn kind_resource(&self) -> Option<usize> {
        match self.kind {
            BindingKind::Buffer(i) | BindingKind::Address(i) | BindingKind::Image(i) | BindingKind::ImageAlt(i) | BindingKind::StorageImage(i) | BindingKind::StorageImageMips(i) | BindingKind::ImageArray(i) | BindingKind::Sampler(i) | BindingKind::CompareSampler(i) | BindingKind::TexelBuffer(i) => Some(i),
            _ => None,
        }
    }
}

#[derive(Clone, Hash)]
pub struct Output {
    /// Required PA_SC producer enables for a native POPS wait.
    pub pops_delivery_mask: u32,
    pub spirv: Vec<u32>,
    pub bindings: Vec<Binding>,
    /// Number of vertex parameters exported (vertex) / highest attribute read (fragment).
    pub params: u32,
    /// Bit mask of MRTs written (fragment).
    pub mrt_mask: u32,
    /// Bit mask of parameter locations exported (vertex).
    pub param_mask: u32,
    pub writes_depth: bool,
    pub warnings: Vec<String>,
    /// The stage reads its SGPR data offset from the push constants at this
    /// byte offset (`Spec::sgpr_pc`).
    pub sgpr_pc: Option<u32>,
    /// `Spec::batched`: the SGPR data binding is the whole ring and the push
    /// constant at byte 0 the dword offset of the workgroups' table.
    pub batched: bool,
    /// Lane-dependent branches lockstep mode decided without a vote
    /// (`masked_skip`).
    pub masked_skips: u32,
    /// The lane model translated (statistics): lockstep, and wave-mask mode
    /// within it.
    pub lockstep: bool,
    pub wave_masks: bool,
    /// Wave-mask mode per subgroup (`Spec::sg_waves`).
    pub sg_waves: bool,
    /// Wave-aggregated appends done per subgroup ([`Appends`]).
    pub sg_appends: u32,
    /// Instructions known active (`Spec::known_active`).
    pub known_active: u32,
    /// Buffer resources (bit n: resource n) whose scalar loads have no range
    /// check (`Spec::hw_bounds`): bound with a range ending where the checks
    /// did, dword (bias + o) / 4 in range exactly when o < size, for any bias
    /// (the binding's bias rounded down to a dword plus the size rounded up).
    pub unchecked_res: u64,
    /// The input Locations the stage declares (bit n = Location n; a pixel
    /// stage's: a rect-list draw's geometry shader outputs each of them).
    pub in_mask: u32,
    /// A pixel stage translated with `Spec::bary_gs` that reads per vertex:
    /// the locations its geometry shader writes (`gs::bary_gs`).
    pub bary_gs: Option<gs::BaryIo>,
    /// How each `v_readfirstlane_b32` was translated, by pc (see [`FirstLane`]). Filled by a fresh translation; a
    /// translation read back from the translation cache (`trcache`) does not carry it, so it is empty there.
    pub first_lane: Vec<(u32, FirstLane)>,
    /// A compute group of lane identity whose thread count is not a multiple of 32, translated without `Spec::lane_pad`, whose program
    /// uses subgroup operations: it is not proven unpadded (the warning says so), and translated with `lane_pad` it is.
    pub pad_needed: bool,
    /// The invocations a padded group (`Spec::lane_pad`) has past its threads: the thread count rounded up to a multiple of 32, minus
    /// the thread count. 0: not padded.
    pub group_padded_lanes: u32,
    /// `Spec::partial_tail` was honoured: the module reads the partial-group push word (`ring::PUSH_CS_PARTIAL`) and gives a tail group its
    /// packed layout. False when the spec did not ask, or the translation declined; a module without it runs every invocation of a launch's
    /// groups, so the runtime must not launch it with a partial group.
    pub partial_tail: bool,
}

/// How the translation of a `v_readfirstlane_b32` reads the wave's first active lane.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum FirstLane {
    /// A wave64 compute program in a uniform block (every invocation of the group runs it together), more than 32 threads
    /// in the group: each 32-lane subgroup finds its first active lane with a ballot and the two halves of the wave
    /// combine their candidates through workgroup memory (`T::wave_read_first`). Written for 32-lane subgroups.
    Exchange,
    /// A compute group of at most 32 threads, or a wave32 program: the subgroup's first active lane.
    OneSubgroup,
    /// Wave-mask mode per subgroup (`Spec::sg_waves`): the subgroup's first active lane.
    SubgroupWaves,
    /// Outside a uniform block (or not compute): the first active lane of the invocation's own 32-lane subgroup, reported as
    /// a warning.
    SubgroupOnly,
    /// The result of an append done per subgroup ([`Appends`]): its leader's value.
    Leader,
    /// The invocation's own value: outside a uniform block, or the result of an atomic ([`atomic_result_reads`]).
    Own,
}

impl Output {
    /// Whether the module has a subgroup operation that runs after its invocations may have diverged ([`after_divergence`] over its
    /// SPIR-V). A device that does not offer maximal reconvergence refuses such a module by name (`reconvergence_not_offered`).
    pub fn after_divergence(&self) -> bool {
        after_divergence(&self.spirv)
    }
}

/// Whether a SPIR-V module has a subgroup operation (`OpGroupNonUniform*`, `OpSubgroup*KHR`, `OpGroupNonUniformPartitionNV`) that runs
/// where the subgroup's invocations may have diverged and come back together. Vulkan ("Shader Execution": invocations converge at a
/// structured merge only in a module that declares `MaximallyReconvergesKHR`, SPV_KHR_maximal_reconvergence) promises that only to a
/// module that declares it; so a module with such an operation needs the declaration, and the others do not.
///
/// The rule reads only the module's structured control flow, and over-approximates (never misses): an operation in the entry point
/// function counts when it is after the merge block of any `OpSelectionMerge` or `OpLoopMerge` in block order (a lane-guarded region,
/// a divergent branch and a uniform one are all selections: the module does not say which), or inside any loop (a later iteration
/// follows the earlier one's divergence; the loop header's own operations count too), and every operation in another function
/// counts (it may be called from anywhere). An operation before any branch, or inside the first selection construct before its merge,
/// does not. Words that are not a module read as false. Cost: one pass over the words, once per translation or shader object.
pub fn after_divergence(spirv: &[u32]) -> bool {
    const OP_ENTRY_POINT: u32 = 15;
    const OP_FUNCTION: u32 = 54;
    const OP_LOOP_MERGE: u32 = 246;
    const OP_SELECTION_MERGE: u32 = 247;
    const OP_LABEL: u32 = 248;
    // OpGroupNonUniformElect .. OpGroupNonUniformQuadSwap; OpSubgroupBallotKHR .. OpSubgroupReadInvocationKHR; OpGroupNonUniformPartitionNV.
    let is_group = |op: u32| (333..=366).contains(&op) || (4421..=4432).contains(&op) || op == 5296;
    if spirv.len() < 5 || spirv[0] != 0x0723_0203 {
        return false;
    }
    let mut entry = None;
    let mut in_entry = false;
    let mut merged = false;
    let mut group_in_block = false;
    let mut selection_merges: Vec<u32> = Vec::new();
    let mut loop_merges: Vec<u32> = Vec::new();
    let mut i = 5;
    while i < spirv.len() {
        let (wc, op) = ((spirv[i] >> 16) as usize, spirv[i] & 0xffff);
        if wc == 0 || i + wc > spirv.len() {
            return false;
        }
        match op {
            OP_ENTRY_POINT if wc >= 3 => entry = Some(spirv[i + 2]),
            OP_FUNCTION if wc >= 3 => {
                in_entry = entry == Some(spirv[i + 2]);
                merged = false;
                group_in_block = false;
                selection_merges.clear();
                loop_merges.clear();
            }
            OP_LABEL => group_in_block = false,
            OP_LOOP_MERGE if wc >= 2 => {
                // (The header's own operations before this instruction run again on every iteration.)
                if group_in_block {
                    return true;
                }
                loop_merges.push(spirv[i + 1]);
            }
            OP_SELECTION_MERGE if wc >= 2 => selection_merges.push(spirv[i + 1]),
            _ => {}
        }
        if op == OP_LABEL && wc >= 2 {
            let id = spirv[i + 1];
            if selection_merges.contains(&id) {
                merged = true;
            }
            if let Some(at) = loop_merges.iter().position(|&m| m == id) {
                loop_merges.truncate(at);
                merged = true;
            }
        }
        if is_group(op) {
            if !in_entry || merged || !loop_merges.is_empty() {
                return true;
            }
            group_in_block = true;
        }
        i += wc;
    }
    false
}

#[cfg(test)]
mod after_divergence_tests {
    use super::after_divergence;
    use rspirv::binary::Assemble;
    use rspirv::dr::Builder;
    use rspirv::spirv::{self, Capability};

    /// Which shape the test module has: where its one subgroup ballot is.
    #[derive(Clone, Copy)]
    enum At {
        None,
        BeforeAnyBranch,
        InsideThen,
        AfterMerge,
        InLoopBody,
        InLoopHeader,
        InOtherFunction,
    }

    fn module(at: At, selection: bool) -> Vec<u32> {
        let mut b = Builder::new();
        b.set_version(1, 3);
        b.capability(Capability::Shader);
        b.capability(Capability::GroupNonUniform);
        b.capability(Capability::GroupNonUniformBallot);
        b.memory_model(spirv::AddressingModel::Logical, spirv::MemoryModel::GLSL450);
        let void = b.type_void();
        let bool_ = b.type_bool();
        let u32t = b.type_int(32, 0);
        let v4u = b.type_vector(u32t, 4);
        let fnty = b.type_function(void, []);
        let t = b.constant_true(bool_);
        let sg = b.constant_bit32(u32t, spirv::Scope::Subgroup as u32);
        // A helper function with the ballot, called from the entry point.
        let helper = b.begin_function(void, None, spirv::FunctionControl::NONE, fnty).unwrap();
        b.begin_block(None).unwrap();
        if matches!(at, At::InOtherFunction) {
            b.group_non_uniform_ballot(v4u, None, sg, t).unwrap();
        }
        b.ret().unwrap();
        b.end_function().unwrap();
        let f = b.begin_function(void, None, spirv::FunctionControl::NONE, fnty).unwrap();
        b.entry_point(spirv::ExecutionModel::GLCompute, f, "main", []);
        b.execution_mode(f, spirv::ExecutionMode::LocalSize, [1, 1, 1]);
        b.begin_block(None).unwrap();
        b.function_call(void, None, helper, []).unwrap();
        if matches!(at, At::BeforeAnyBranch) {
            b.group_non_uniform_ballot(v4u, None, sg, t).unwrap();
        }
        let (header, body, cont, merge) = (b.id(), b.id(), b.id(), b.id());
        if selection {
            let (then_b, sel_merge) = (b.id(), b.id());
            b.selection_merge(sel_merge, spirv::SelectionControl::NONE).unwrap();
            b.branch_conditional(t, then_b, sel_merge, []).unwrap();
            b.begin_block(Some(then_b)).unwrap();
            if matches!(at, At::InsideThen) {
                b.group_non_uniform_ballot(v4u, None, sg, t).unwrap();
            }
            b.branch(sel_merge).unwrap();
            b.begin_block(Some(sel_merge)).unwrap();
            if matches!(at, At::AfterMerge) {
                b.group_non_uniform_ballot(v4u, None, sg, t).unwrap();
            }
        }
        b.branch(header).unwrap();
        b.begin_block(Some(header)).unwrap();
        if matches!(at, At::InLoopHeader) {
            b.group_non_uniform_ballot(v4u, None, sg, t).unwrap();
        }
        b.loop_merge(merge, cont, spirv::LoopControl::NONE, []).unwrap();
        b.branch_conditional(t, body, merge, []).unwrap();
        b.begin_block(Some(body)).unwrap();
        if matches!(at, At::InLoopBody) {
            b.group_non_uniform_ballot(v4u, None, sg, t).unwrap();
        }
        b.branch(cont).unwrap();
        b.begin_block(Some(cont)).unwrap();
        b.branch(header).unwrap();
        b.begin_block(Some(merge)).unwrap();
        b.ret().unwrap();
        b.end_function().unwrap();
        b.module().assemble()
    }

    #[test]
    fn a_subgroup_operation_counts_only_where_the_invocations_may_have_diverged() {
        assert!(!after_divergence(&module(At::None, true)), "no subgroup operation");
        assert!(!after_divergence(&module(At::BeforeAnyBranch, true)), "before any branch");
        assert!(!after_divergence(&module(At::InsideThen, true)), "inside the first selection, before its merge");
        assert!(after_divergence(&module(At::AfterMerge, true)), "after a selection's merge");
        // (No selection before the loop: the loop alone makes the later operations count.)
        assert!(after_divergence(&module(At::InLoopBody, false)), "in a loop body");
        assert!(after_divergence(&module(At::InLoopHeader, false)), "in a loop header");
        assert!(!after_divergence(&module(At::None, false)), "a loop without an operation");
        assert!(after_divergence(&module(At::InOtherFunction, false)), "in a function the entry point may call after anything");
        assert!(!after_divergence(&[]), "not a module");
        assert!(!after_divergence(&[1, 2, 3, 4, 5, 6]), "not a module");
    }
}

/// Dwords of user data at the start of the SGPR data buffer.
pub const SGPR_DATA_USER: u32 = 32;
/// Dwords per resource info block: [byte bias of the resource base within
/// the bound range, stride, bound bytes, records an index may address
/// (structured range check; u32::MAX: none)].
pub const RES_INFO_DWORDS: u32 = 4;

/// Offsets (in dwords) of each scalar load in the SGPR data buffer.
pub fn load_offsets(plan: &Plan) -> Vec<u32> {
    let mut v = Vec::with_capacity(plan.loads.len());
    let mut off = SGPR_DATA_USER;
    for l in &plan.loads {
        v.push(off);
        off += l.dwords;
    }
    v
}

/// Dword offset of the first resource info block in the SGPR data buffer.
pub fn res_info_offset(plan: &Plan) -> u32 {
    SGPR_DATA_USER + plan.loads.iter().map(|l| l.dwords).sum::<u32>()
}

/// Dword offset of the program's address (low, high dword) in the SGPR
/// data buffer, after the resource info blocks: s_getpc_b64 and the loop
/// watchdog read it, so one translation serves every copy of a program
/// (the title loads the same code at several addresses, and streamed
/// shaders land at different addresses in every run).
pub fn code_base_offset(plan: &Plan) -> u32 {
    res_info_offset(plan) + RES_INFO_DWORDS * plan.resources.len() as u32
}

/// Dword offset of the image tables' LOD information (IMAGE_TABLE_LEN
/// dwords per image table resource, in plan order; [`LOD_INFO_ENABLED`]),
/// after the program's address.
pub fn lod_info_offset(plan: &Plan) -> u32 {
    code_base_offset(plan) + 2
}

/// Position of image table resource `r` among the plan's image tables.
pub fn table_slot(plan: &Plan, r: usize) -> u32 {
    plan.resources[..r].iter().filter(|x| x.kind == ResKind::ImageTable).count() as u32
}

/// Dwords per resource in the address block (`Spec::addresses`): the
/// address of the bound range (low, high dword), its size in bytes, its
/// first word in the written-bit map (`Spec::write_marks`), and the range's
/// kind ([`ADDR_RANGE_UNCHECKED`] or 0).
pub const ADDR_INFO_DWORDS: u32 = 5;
/// The range-kind word of an address entry (dword 4) when the buffer's V# does not check the byte offset (RDNA2 ISA 8.1,
/// Table 35, OOB_SELECT 1 and 2): the range is the bytes the V# states, and a lane that leaves it is not out of range on the
/// hardware (it reads memory there): it names itself to the refusal ring (`ring::CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT`) and
/// reads 0 or drops its write, as the engine has nothing to give it.
pub const ADDR_RANGE_UNCHECKED: u32 = 1;
/// The kind word's swizzle bits (round 9, lane vtx). Bit 0 is [`ADDR_RANGE_UNCHECKED`]. Bit 1, SWIZZLED: the V# has SWIZZLE_ENABLE (word 1 bit
/// 31, RDNA 2 ISA 8.1, Table 37 "Swizzle enable": "swizzle AOS according to stride, index_stride, and element_size, else linear (stride * index +
/// offset)"). Bits 2 and 3, INDEX_STRIDE: the V#'s two index stride bits (word 3 bits 22:21, Table 37 "Index stride": "0:8, 1:16, 2:32, or 3:64").
/// Bit 4, ADD_TID: word 3 bit 23 ("Add thread ID to the index for to calculate the address"). Bit 5, OFFSET_CHECKED: OOB_SELECT is 0, whose
/// check is "(index >= NumRecords) | (offset >= stride)" (Table 35), which Mesa's `ac_set_buf_desc_word3` (GFX10) states in the same words.
pub const ADDR_SWIZZLED: u32 = 1 << 1;
pub const ADDR_INDEX_STRIDE_SHIFT: u32 = 2;
pub const ADDR_ADD_TID: u32 = 1 << 4;
pub const ADDR_OFFSET_CHECKED: u32 = 1 << 5;
/// Bit 6, OFFSET_END_CHECKED: OOB_SELECT is 3 on a swizzled or ADD_TID V#, whose check is made at the end of the access (RDNA 2 ISA Table 35,
/// "if (swizzle_en & const_stride != 0x0) OOB = (index >= NumRecords() || (offset+payload > stride)) else OOB = (offset+payload > NumRecords)",
/// "num_records is reduced by sgpr_offset"; note 4: a dword load or store checks each component, note 3: a format access all or nothing).
/// The lane checks `offset + bytes <= stride` for a swizzled, strided V# and `sgpr_offset + offset + bytes <= NumRecords` (the info block's
/// limit word then holds NumRecords, `Vsharp::index_limit`) for any other, with no index check in the second case (`mem::buffer_addr_swz`).
pub const ADDR_OFFSET_END_CHECKED: u32 = 1 << 6;
/// Bits 7 to 9 of the kind word (covdesc2v2, COVDESC-0041 and 0045): a V# the CPU left UNDECIDED because no source gives it a result, decided only
/// if a lane executes an access through it ("decide only what executes"): bit 7 its TYPE is not 0 (RDNA 2 ISA 8.1.8 Table 37 "Value == 0 for
/// buffer"), bit 8 a bit of word 3 that no source lists (bits 20:19 and 25), bit 9 its FORMAT is an id no source names (78 to 127, Table 47 ends at
/// 77) for a formatted access that reads the V#'s own format. The V# is bound as an unbound resource (no records: every access is out of range and
/// reads 0 or drops its write, RDNA 2 ISA 8.1.4 under Table 31), and a lane that executes an access through it names itself to the refusal ring
/// (`ring::CODE_BUFFER_TYPE_NOT_BUFFER_EXECUTED`, `CODE_BUFFER_WORDS_UNMAPPED_EXECUTED`, `CODE_BUFFER_FORMAT_UNSUPPORTED_EXECUTED`), where the
/// stage used to be refused whether or not the access ran. An access that does not read FORMAT (a raw, atomic or scalar access, a formatted one
/// with its own format) takes bits 7 and 8 only. Cost: nothing for a lane inside its range; a lane outside it tests three more bits of the kind
/// word it reads already.
pub const ADDR_NOT_DECIDED_TYPE: u32 = 1 << 7;
pub const ADDR_NOT_DECIDED_WORDS: u32 = 1 << 8;
pub const ADDR_NOT_DECIDED_FORMAT: u32 = 1 << 9;
/// Dwords before the resources' entries in the address block: the zero
/// page's address (low, high; out-of-range reads load from it), the page
/// table's.
pub const ADDR_HEADER_DWORDS: u32 = 4;

/// Dword offset of the address block in the SGPR data buffer, after the
/// image tables' LOD information (the earlier layout ended there).
pub fn addr_info_offset(plan: &Plan) -> u32 {
    lod_info_offset(plan) + IMAGE_TABLE_LEN * plan.resources.iter().filter(|x| x.kind == ResKind::ImageTable).count() as u32
}

/// Dword offset of the bind block ([`BIND_INFO_DWORDS`] per plan resource: `Spec::bindless`), after the address block:
/// where the CPU-built SGPR data ends.
pub fn bind_info_offset(plan: &Plan) -> u32 {
    sgpr_data_dwords(plan)
}

/// Dword offset of the table block of a bindless translation ([`IMAGE_TABLE_LEN`] dwords per image table, in plan
/// order): the bindless index of each entry of each table, after the bind block. 0 is the null slot.
pub fn table_block_offset(plan: &Plan) -> u32 {
    bind_info_offset(plan) + BIND_INFO_DWORDS * plan.resources.len() as u32
}

/// Total dwords of the fixed part of the SGPR data buffer of a bindless translation: the block `sgpr_data_dwords` counts, the bind,
/// table, mip and sampler pair blocks. A table of more than [`IMAGE_TABLE_LEN`] entries has the rest after all fixed data of the
/// command, including any stage control or LOD feedback words. [`TABLE_ROW_OVERFLOW`] holds the resulting absolute dword offset.
pub fn sgpr_data_dwords_bindless(plan: &Plan) -> u32 {
    pair_block_offset(plan) + pair_block_dwords(plan)
}

/// The (image resource, sampler resource) pairs of a bindless program whose sampler index is held per pair, ascending by sampler resource
/// then image resource: every pair of a sampler resource that the program uses with two or more image resources or with an image table.
/// One S# then serves images whose views need different samplers (a sampler object carries the border colour mapping of its image view,
/// `VkSamplerBorderColorComponentMappingCreateInfoEXT`), so the shader takes the sampler of each use from the pair's row of the SGPR data
/// ([`pair_row_offset`]), written by the command that binds the images. A sampler resource used with one image resource keeps its bind
/// block row (the program and its stored translation do not change).
pub fn sampler_pairs(plan: &Plan) -> Vec<(usize, usize)> {
    let mut by_sampler: std::collections::BTreeMap<usize, BTreeSet<usize>> = std::collections::BTreeMap::new();
    for &(img, smp) in plan.inst_res.values() {
        if let Some(smp) = smp {
            by_sampler.entry(smp).or_default().insert(img);
        }
    }
    let mut out = Vec::new();
    for (smp, imgs) in by_sampler {
        if imgs.len() >= 2 || imgs.iter().any(|&i| plan.resources.get(i).is_some_and(|r| r.kind == ResKind::ImageTable)) {
            out.extend(imgs.into_iter().map(|img| (img, smp)));
        }
    }
    out
}

/// Dword offset of the pair block of a bindless translation, after the mip block: for each pair of [`sampler_pairs`] (in that order) the
/// bindless sampler index of its plain sampling and (the next dword) of its depth-comparing sampling; a pair whose image is an image table
/// holds [`IMAGE_TABLE_LEN`] such dwords of each kind (plain, then comparing), one per table entry, indexed as the table's entries are
/// (past [`IMAGE_TABLE_LEN`] entries, in the table's overflow area: [`table_pair_over_column`]). 0 is the null slot.
pub fn pair_block_offset(plan: &Plan) -> u32 {
    mip_block_offset(plan) + mip_block_dwords(plan)
}

/// Dwords of one pair's row ([`pair_block_offset`]).
pub fn pair_width(plan: &Plan, pair: (usize, usize)) -> u32 {
    if plan.resources.get(pair.0).is_some_and(|r| r.kind == ResKind::ImageTable) { 2 * IMAGE_TABLE_LEN } else { 2 }
}

/// Dword offset of the row of pair `k` of `pairs` (`sampler_pairs`).
pub fn pair_row_offset(plan: &Plan, pairs: &[(usize, usize)], k: usize) -> u32 {
    pair_block_offset(plan) + pairs[..k].iter().map(|&p| pair_width(plan, p)).sum::<u32>()
}

/// Dwords of the pair block ([`pair_block_offset`]).
pub fn pair_block_dwords(plan: &Plan) -> u32 {
    sampler_pairs(plan).iter().map(|&p| pair_width(plan, p)).sum()
}

/// Which column of the overflow area of a table's entries past [`IMAGE_TABLE_LEN`] holds the sampler indices of pair `k` (`compare`: the
/// depth-comparing ones): column 0 is the table's own entries, then two columns for each pair on the table in pair order (plain, comparing).
/// A column is `len - IMAGE_TABLE_LEN` dwords, starting `column * (len - IMAGE_TABLE_LEN)` after the table row's overflow place.
pub fn table_pair_over_column(pairs: &[(usize, usize)], k: usize, compare: bool) -> u32 {
    let rank = pairs[..k].iter().filter(|p| p.0 == pairs[k].0).count() as u32;
    1 + 2 * rank + u32::from(compare)
}

/// How many columns the overflow area of image table resource `table` has ([`table_pair_over_column`]).
pub fn table_over_columns(pairs: &[(usize, usize)], table: usize) -> u32 {
    1 + 2 * pairs.iter().filter(|p| p.0 == table).count() as u32
}

/// Position of the storage image resource `r` among the plan's written image resources (the mip block's rows).
pub fn mip_slot(plan: &Plan, r: usize) -> u32 {
    plan.resources[..r].iter().filter(|x| x.kind == ResKind::Image && x.written).count() as u32
}

/// Dword offset of the mip block of a bindless translation, after the table block: [`MIP_VIEWS`] dwords for each written image
/// resource of the plan, in plan order, the bindless index of the storage view of each mip level of the T#'s image (level 0 is the
/// T#'s base level; 0 is the null slot). A storage image whose code selects the mip level of a store or load (`image_store_mip`,
/// `image_load_mip`) reads its view's index here by the level (Vulkan, "Descriptor Set and Binding": a storage image descriptor
/// views one mip level range, so one view per level is the way a program names a level chosen at run time). Only a compute
/// dispatch fills it (a draw refuses a stage that has such a binding, `binding_kind_unsupported:storage_image_mips`); its dwords
/// are in every bindless block so a stage's blocks (clip, presence) sit after one layout.
pub fn mip_block_offset(plan: &Plan) -> u32 {
    table_block_offset(plan) + IMAGE_TABLE_LEN * plan.resources.iter().filter(|x| x.kind == ResKind::ImageTable).count() as u32
}

/// Dwords of the mip block ([`mip_block_offset`]).
pub fn mip_block_dwords(plan: &Plan) -> u32 {
    MIP_VIEWS * plan.resources.iter().filter(|x| x.kind == ResKind::Image && x.written).count() as u32
}

/// The GPU refusal ring a shader appends to (`native_frame::ring`, GPU-data plan contract C1): the layout of its header
/// and entries, and the push constant bytes that hold the command's sequence number and the ring's device address.
pub mod ring {
    /// Bytes of the header `{count, cap, overflow, frame}`.
    pub const HEADER_BYTES: u32 = 16;
    /// Bytes of an entry `{seq u32, code u32, addr u64, detail u32, kind u32, extra u64}`.
    pub const ENTRY_BYTES: u32 = 32;
    /// `kind` of an entry that is a refusal.
    pub const KIND_HOLE: u32 = 0;
    /// A destination-select component of an image descriptor was SEL_1 (RDNA2 ISA).
    pub const CODE_DESC_GPU_DST_SEL_ONE: u32 = 1;
    /// An image table index at or past [`super::IMAGE_TABLE_LEN`]: `addr` is the index.
    pub const CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE: u32 = 2;
    /// An image table entry that holds the null slot: `extra` is the entry's index.
    pub const CODE_IMAGE_TABLE_ENTRY: u32 = 3;
    /// Several image table entries of 0 to 63 that hold the null slot, named together (`extra` holds one bit for each entry): the host
    /// reads each bit as the `CODE_IMAGE_TABLE_ENTRY` of that entry, once for each (command, entry). Never named by a program of the
    /// ungated layout; the shader appends it for the entries a command's gate has not named yet.
    pub const CODE_IMAGE_TABLE_ENTRY_MASK: u32 = 29;
    /// A GPU-resolved chain reached memory no run of the arena's run table holds (a gap, or a range that straddles two runs).
    pub const CODE_DESC_GPU_UNMAPPED: u32 = 16;
    /// A T# a shader wrote that the key table (C4) holds no view of (`desc_gpu_image_unregistered`): the engine made no view of those
    /// words, because no command the CPU decoded named them. Vulkan has no device-made image descriptor.
    pub const CODE_DESC_GPU_IMAGE_UNREGISTERED: u32 = 17;
    /// An S# a shader wrote that the key table holds no sampler of (`desc_gpu_sampler_unregistered`): as for a T#, a sampler is made on the CPU.
    pub const CODE_DESC_GPU_SAMPLER_UNREGISTERED: u32 = 26;
    /// The descriptor the device found is not of the kind (dimension, class, binding or buffer format) the stored program was made for.
    pub const CODE_DESC_GPU_SPEC_DIFFERS: u32 = 18;
    /// The view the key names is not in the layout its slot says (its image is out of that layout).
    pub const CODE_DESC_GPU_LAYOUT: u32 = 19;
    /// A descriptor field the engine does not decode (add_tid, swizzle bits, a swizzled raw buffer, a range past 32 bits).
    pub const CODE_DESC_GPU_REFUSED: u32 = 20;
    /// An access through a global pointer whose extent the analysis could not prove (`Resource::proven_extent` None), outside the
    /// range the engine bound (from the pointer to the end of the memory the arena holds behind it): the load reads 0 and the store
    /// is dropped, and the lane appends this HOLE. `addr` is the byte offset from the pointer, `extra` the plan's resource index.
    pub const CODE_GLOBAL_OUT_OF_EXTENT: u32 = 27;
    /// An access through a buffer V# whose OOB_SELECT checks no offset (1: the index only; 2: `NumRecords == 0` only; RDNA 2 ISA,
    /// Table 35; `ADDR_RANGE_UNCHECKED`), outside the range the engine bound (from the V#'s base to the end of the memory the arena holds
    /// behind it: the hardware reads memory past the bytes the V# states, the engine binds the run it has): the load reads 0 and the store is
    /// dropped, and the lane appends this HOLE. `addr` is the byte offset from the V#'s base, `extra` the plan's resource index.
    pub const CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT: u32 = 28;
    /// A lane executed an access through a V# the CPU left undecided (`ADDR_NOT_DECIDED_TYPE`, `_WORDS`, `_FORMAT`; covdesc2v2): the V#'s TYPE is not
    /// 0 (RDNA 2 ISA 8.1.8 Table 37 "Value == 0 for buffer"), it has a word 3 bit no source lists, or a formatted access reads a FORMAT no source
    /// names. No source gives the access a result, so it is the refusal `buffer_type_not_buffer`, `buffer_words_unmapped` or
    /// `buffer_format_unsupported`, named only because a lane ran the access. `addr` is the lane's byte offset, `extra` the plan's resource index.
    pub const CODE_BUFFER_TYPE_NOT_BUFFER_EXECUTED: u32 = 30;
    pub const CODE_BUFFER_WORDS_UNMAPPED_EXECUTED: u32 = 31;
    pub const CODE_BUFFER_FORMAT_UNSUPPORTED_EXECUTED: u32 = 32;
    /// The rounded slice a lane gave a 2D-array image instruction (DIM 5) was outside the layers of the view bound to the image. No
    /// shader writes it now: such a slice takes Vulkan's layer clamp (`mem::slice_clamp`), and the code stays so a ring written
    /// before still reads (`addr` the slice's bits, `extra` the view's layer count). The codes the
    /// ring holds are 1 to 3 and 16 to 27 here and 22 to 25 of `kernels` (the argument checks); 40 is no other code's, and leaves
    /// 28 to 39 to the refusals other parts add beside this one.
    pub const CODE_IMAGE_SLICE_OUT_OF_RANGE: u32 = 40;
    /// Several stored variants fit the program (named by the CPU, never written by a shader).
    /// `kind` of an entry that records what a GPU-resolved read bound (replay and test builds only).
    pub const KIND_USE: u32 = 1;
    /// A USE entry's `code`: a buffer (`addr` its guest base, `extra` its size in bytes), an image (`addr` its binding, `extra` its
    /// index), a scalar load's data words (`addr` the guest address, `extra` the bytes).
    pub const USE_BUFFER: u32 = 1;
    pub const USE_IMAGE: u32 = 2;
    pub const USE_LOAD: u32 = 3;
    /// Byte offset of the command's sequence number in the push constants (the stages' own SGPR offsets take 0 and 4).
    pub const PUSH_SEQ: u32 = 8;
    /// Byte offset of the command's queue in the push constants (the fixed layout only; the word after the sequence number).
    pub const PUSH_QUEUE: u32 = 12;
    /// Byte offset of the compute partial-group word in the push constants (`Spec::partial_tail`; the fixed layout, compute stages only: the bytes the
    /// pixel stage's SGPR base takes in the graphics layouts, which no compute block reads). Bits 0 to 9 the thread count on X, 10 to 19 on Y and 20 to 29
    /// on Z, each 1 to 1023; a count of 0 is the whole axis, and the word 0 is a launch of whole groups.
    pub const PUSH_CS_PARTIAL: u32 = 4;
    /// The bits of one axis' count in the partial-group word.
    pub const CS_PARTIAL_BITS: u32 = 10;
    /// Bit 30 of the partial-group word (covcomp3, an indirect launch): a count applies on an axis only in the group whose `WorkgroupId` on that axis
    /// is the last one of the launch (`NumWorkgroups` minus one). The Vulkan spec ("Compute Shaders", `NumWorkgroups`): "the number of local workgroups
    /// that are part of the dispatch"; an indirect launch has no base (`vkCmdDispatchIndirect`), so its last group is `NumWorkgroups - 1`. A word
    /// without the bit applies its counts in every group of the launch (a direct sub-launch holds only last groups).
    pub const CS_PARTIAL_BY_LAST_GROUP: u32 = 1 << 30;
    /// Bit 31 of the partial-group word (covcomp3, an indirect launch): the counts are not in bits 0 to 29 but are the dword [`CS_TAIL_DWORD`] of the
    /// command's SGPR data block, written on the GPU by the arguments kernel from the indirect arguments (the thread dimensions of the
    /// `USE_THREAD_DIMENSIONS` launch are GPU-written, so the CPU never reads them). Bit 30 is set with it.
    pub const CS_PARTIAL_FROM_BLOCK: u32 = 1 << 31;
    /// Dword of the SGPR data block holding the counts of [`CS_PARTIAL_FROM_BLOCK`]: the last of the user dwords ([`super::SGPR_DATA_USER`] is
    /// 32 and a compute stage has at most 16 user SGPRs).
    pub const CS_TAIL_DWORD: u32 = 31;
    /// Byte offset of the ring's device address in the push constants.
    pub const PUSH_ADDR: u32 = 16;

    /// Byte offset of the command's gate block in the push constants (the device address of its first block: the vertex or compute
    /// stage's own block; a pixel stage's is `GATE_BYTES` after it; 0 when the command has none).
    pub const PUSH_GATE: u32 = 40;
    /// The graphics queue's number in the ring entry's `detail`.
    pub const QUEUE_GFX: u32 = u32::MAX;

    /// The ring names each distinct refusal once, not once for each lane that hit it, through the command's gate block: a few words of
    /// device-local memory the host zeroes at each frame start (`native_frame::ring::Gates`) and never reads. A stage's block is
    /// [`GATE_WORDS`] words, and the pixel stage's block follows the vertex stage's (a compute stage has one). Each refusal site tests the
    /// gate of its own kind before it appends, with the subgroup's operations (one lane acts for the lanes of its tangle that name the
    /// same refusal) and one atomic for each tangle that has something new to say; no lane loops, calls or waits. A gate only turns away a
    /// refusal whose exact key is held already by a lane that appended it, so no refusal is lost, whatever its value; a key a gate has
    /// no room for (a second value in a one-value word) is appended by every tangle that names it, never skipped, and the host folds
    /// the repeats (`native_frame::ring::holes_from_bytes_with`).
    ///
    /// The words of a block: 0 and 1 hold one bit for each resource 0 to 63 (a global pointer's or buffer's `CODE_GLOBAL_OUT_OF_EXTENT` or
    /// `CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT`: one resource is one kind, so one bit is one key); 2 and 3 one bit for each image table entry 0 to
    /// 63 (`CODE_IMAGE_TABLE_ENTRY`, named together in a `CODE_IMAGE_TABLE_ENTRY_MASK` entry); 4 holds the one entry of 64 or more and 5 the
    /// one index past the table (`CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE`), 6 the one layer count (`CODE_IMAGE_SLICE_OUT_OF_RANGE`) and 7 the
    /// one resource of 64 or more, each as the value plus one (0: none yet).
    pub const GATE_WORDS: u32 = 8;
    /// Bytes of a stage's gate block.
    pub const GATE_BYTES: u32 = GATE_WORDS * 4;
    /// Resources a bit stands for in words 0 and 1.
    pub const GATE_RES_BITS: u32 = 64;
    /// Word of the first of the two entry-mask words.
    pub const GATE_MASK_AT: u32 = 2;
    /// Table entries a bit stands for in the entry-mask words.
    pub const GATE_MASK_BITS: u32 = 64;
    /// Word of the one table entry of `GATE_MASK_BITS` or more.
    pub const GATE_ENTRY_AT: u32 = 4;
    /// Word of the one index past the table.
    pub const GATE_INDEX_AT: u32 = 5;
    /// Word of the one layer count.
    pub const GATE_LAYERS_AT: u32 = 6;
    /// Word of the one resource of `GATE_RES_BITS` or more.
    pub const GATE_RES_AT: u32 = 7;

    /// The key a refusal site gives its gate.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
    pub enum Gate {
        /// A resource's extent refusal (the plan's resource index).
        Res(u32),
        /// An image table entry the CPU left at the null slot.
        Entry(u32),
        /// An image table index past the table.
        Index(u32),
        /// A slice outside the view's layers (the view's layer count).
        Layers(u32),
    }

    /// What a tangle (the lanes of one subgroup that name a refusal of one site together) appends for `keys`, one for each lane, as plain
    /// code (the shader's own sequence, `mem::ring_hole`, for the tests): `words` is the command's gate block, and the result the ring
    /// entries the tangle appends in order, each (code, key or mask). A gate that is `None` has no block: every lane appends.
    pub fn gate_tangle(words: Option<&mut [u32; GATE_WORDS as usize]>, keys: &[Gate]) -> Vec<(u32, u64)> {
        let mut out = Vec::new();
        let Some(w) = words else {
            for k in keys {
                out.push(match *k {
                    Gate::Res(r) => (0, u64::from(r)),
                    Gate::Entry(v) => (CODE_IMAGE_TABLE_ENTRY, u64::from(v)),
                    Gate::Index(v) => (CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE, u64::from(v)),
                    Gate::Layers(v) => (CODE_IMAGE_SLICE_OUT_OF_RANGE, u64::from(v)),
                });
            }
            return out;
        };
        // A value gate: the first lane's value is tried by one lane, any other value by each of its lanes.
        let value = |w: &mut u32, v: u32, code: u32, out: &mut Vec<(u32, u64)>| {
            let key = v.wrapping_add(1);
            let old = *w;
            if old == 0 {
                *w = key;
            }
            // A lane skips only when the word holds its own key, set by a lane that named it (a word of 0 holds none: the key that wraps to 0
            // is named by every tangle).
            if !(old == key && old != 0) {
                out.push((code, u64::from(v)));
            }
        };
        // Bits first (one lane acts for the tangle), then the values.
        let (mut res_bits, mut mask_bits) = ([0u32; 2], [0u32; 2]);
        for k in keys {
            match *k {
                Gate::Res(r) if r < GATE_RES_BITS => res_bits[(r / 32) as usize] |= 1 << (r % 32),
                Gate::Entry(v) if v < GATE_MASK_BITS => mask_bits[(v / 32) as usize] |= 1 << (v % 32),
                _ => {}
            }
        }
        for (i, bits) in res_bits.iter().enumerate() {
            if *bits != 0 {
                // The tangle's lanes name one resource each (a site has one): one entry for each new bit.
                let new = bits & !w[i];
                w[i] |= bits;
                for b in (0..32).filter(|b| new >> b & 1 != 0) {
                    out.push((0, u64::from(i as u32 * 32 + b)));
                }
            }
        }
        let new: Vec<u32> = (0..2).map(|i| mask_bits[i] & !w[GATE_MASK_AT as usize + i]).collect();
        for i in 0..2 {
            w[GATE_MASK_AT as usize + i] |= mask_bits[i];
        }
        if new.iter().any(|&n| n != 0) {
            out.push((CODE_IMAGE_TABLE_ENTRY_MASK, u64::from(new[1]) << 32 | u64::from(new[0])));
        }
        let mut seen = std::collections::BTreeSet::new();
        for k in keys {
            match *k {
                Gate::Res(r) if r >= GATE_RES_BITS => {
                    if seen.insert((GATE_RES_AT, r)) {
                        value(&mut w[GATE_RES_AT as usize], r, 0, &mut out);
                    }
                }
                Gate::Entry(v) if v >= GATE_MASK_BITS => {
                    if seen.insert((GATE_ENTRY_AT, v)) {
                        value(&mut w[GATE_ENTRY_AT as usize], v, CODE_IMAGE_TABLE_ENTRY, &mut out);
                    }
                }
                Gate::Index(v) => {
                    if seen.insert((GATE_INDEX_AT, v)) {
                        value(&mut w[GATE_INDEX_AT as usize], v, CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE, &mut out);
                    }
                }
                Gate::Layers(v) => {
                    if seen.insert((GATE_LAYERS_AT, v)) {
                        value(&mut w[GATE_LAYERS_AT as usize], v, CODE_IMAGE_SLICE_OUT_OF_RANGE, &mut out);
                    }
                }
                _ => {}
            }
        }
        out
    }

}

/// A buffer V# the program's own code does not show to check the byte offset: its word 3 is not a constant whose OOB_SELECT (bits 29:28)
/// is 0 (index and offset below the stride: RDNA 2 ISA, Table 35) or 3 (raw: the offset below `NumRecords`; Mesa `radv_cmd_buffer.c`,
/// "OOB_SELECT chooses the out-of-bounds check ... 3: offset >= NUM_RECORDS (Raw)"). Whether such a V# checks it is the V#'s own word 3 when the
/// command runs (`Vsharp::unchecked`: the address entry's range kind `ADDR_RANGE_UNCHECKED`, the bind word's `FMT_UNCHECKED`); a program with
/// such a V# is translated with the refusal ring (`buffer_ring`), and a lane outside the range the engine bound for an unchecked V# (the
/// arena run behind its base) names itself (`ring::CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT`). A program whose every V# is shown to check the offset
/// has no ring for buffers: nothing there can be unchecked.
pub fn maybe_unchecked_buffer(r: &crate::analysis::Resource) -> bool {
    r.kind == ResKind::Buffer && !matches!(r.dwords.get(3), Some(crate::analysis::Prov::Const(w)) if matches!((w >> 28) & 3, 0 | 3))
}

/// Whether the translation of `plan` under `spec` carries the refusal ring for buffers that may not check their offset.
pub fn buffer_ring(plan: &crate::analysis::Plan, spec: &Spec) -> bool {
    buffer_ring_of_form(plan, spec, spec.bindless)
}

/// `buffer_ring` for the translation of the same stage in the fixed (bindless) layout when `bindless` says it is of that form, whatever
/// `spec.bindless` of the decode says (see `store_form_bindless`).
pub fn buffer_ring_of_form(plan: &crate::analysis::Plan, spec: &Spec, bindless: bool) -> bool {
    bindless && spec.addresses && !spec.batched && plan.resources.iter().any(maybe_unchecked_buffer)
}

/// Whether a stage translated in the fixed layout takes the extent ring for its global pointers (`mem.rs`, `CODE_GLOBAL_OUT_OF_EXTENT`: a lane past the
/// extent the CPU binds appends `CODE_GLOBAL_OUT_OF_EXTENT`): it reads and writes by address and has a global pointer the analysis could not
/// bound (`unproven_global`). `bindless` is whether the translation is of the fixed layout (`store_form_bindless`).
pub fn global_ring_of_form(plan: &crate::analysis::Plan, spec: &Spec, bindless: bool) -> bool {
    bindless && spec.addresses && plan.resources.iter().any(unproven_global)
}

/// Whether the translation a store keeps for a stage decoded under `spec` is of the fixed (bindless) layout, which alone has the refusal
/// ring (`ring::PUSH_ADDR`): the decode spec says so, or the store holds bindless programs only (`records`: every canonical record is made of
/// that form, `Spec::bindless` set), and the stage is not batched (a batched translation is never of that layout). The decode of a stage
/// never sets `Spec::bindless` itself, so the rings a draw takes the extent for are decided from this, not from the decode's own flag.
pub fn store_form_bindless(spec: &Spec, records: bool) -> bool {
    !spec.batched && (spec.bindless || records)
}

/// A global pointer whose accesses the analysis could not bound (`Resource::proven_extent`).
pub fn unproven_global(r: &crate::analysis::Resource) -> bool {
    r.kind == ResKind::Global && r.proven_extent.is_none()
}

/// Dword offset of the clip control of a vertex stage translated with `Spec::clip_planes`: one dword after the
/// SGPR data (bit 0: the near plane clips, bit 1: the far plane clips). The draw sizes the stage's data one dword
/// longer (`clip_data_dwords`).
pub fn clip_info_offset(plan: &Plan, bindless: bool) -> u32 {
    if bindless { sgpr_data_dwords_bindless(plan) } else { sgpr_data_dwords(plan) }
}

/// Dword offset of the presence word of a pixel stage with inputs chosen by presence (`PsInput::by_presence`): the dword where
/// a vertex stage has its clip control (a stage has one of the two), after the SGPR data and, in the fixed layout, after its
/// bind and table blocks. Bit `i` is set when the draw's vertex stage writes the semantic of input `i`. The draw sizes the
/// stage's data one dword longer (`ps_data_dwords`).
pub fn presence_info_offset(plan: &Plan, bindless: bool) -> u32 {
    clip_info_offset(plan, bindless)
}

/// The dwords of a pixel stage's SGPR data with its presence word.
pub fn ps_data_dwords(plan: &Plan, bindless: bool) -> u32 {
    presence_info_offset(plan, bindless) + 1
}

/// The dwords of the vertex form block (`Spec::pa_form`'s vertex part): the per-draw values the second form reads.
/// +0..23 the user clip planes' X, Y, Z, W (PA_CL_UCP_0..5, f32), +24 the control (bits 0..5 the planes that clip or cull now, bit 6 the
/// x and y planes of the console's clip volume), +25 and +26 the near plane's z and w factors (f32), +27 PA_CL_VTE_CNTL, +28..33 the console's
/// viewport 0 words (XSCALE, XOFFSET, YSCALE, YOFFSET, ZSCALE, ZOFFSET, f32), +34..39 the Vulkan viewport the form converts to (1 / scale and
/// offset of x, y, z, f32).
pub const VERTEX_FORM_DWORDS: u32 = 40;
pub const VF_PLANES: u32 = 0;
pub const VF_CONTROL: u32 = 24;
pub const VF_NEAR_A: u32 = 25;
pub const VF_NEAR_B: u32 = 26;
pub const VF_VTE: u32 = 27;
pub const VF_VIEWPORT: u32 = 28;
pub const VF_TARGET: u32 = 34;

/// Dword offset of the vertex form block of a vertex stage translated with a `Spec::pa_form` that has a vertex part: after the clip control
/// dword and the two dwords the LOD feedback address takes (`lod_feed_offset`), in the plain and the fixed layout alike.
pub fn vertex_form_info_offset(plan: &Plan, bindless: bool) -> u32 {
    clip_info_offset(plan, bindless) + 3
}

/// The dwords of a stage's SGPR data with its clip control (`Spec::clip_planes`) when it has one.
pub fn clip_data_dwords(plan: &Plan, bindless: bool, clip_planes: bool) -> u32 {
    clip_info_offset(plan, bindless) + u32::from(clip_planes)
}

/// Total dwords of the SGPR data buffer.
pub fn sgpr_data_dwords(plan: &Plan) -> u32 {
    addr_info_offset(plan) + ADDR_HEADER_DWORDS + ADDR_INFO_DWORDS * plan.resources.len() as u32
}

pub(crate) struct Types {
    pub bool_: Word,
    pub void: Word,
    pub u32: Word,
    pub i32: Word,
    pub f32: Word,
    pub u64: Word,
    pub v2f: Word,
    pub v3f: Word,
    pub v4f: Word,
    pub v2u: Word,
    pub v3u: Word,
    pub v4u: Word,
    pub v4i: Word,
    pub v2i: Word,
    pub v3i: Word,
    pub fn_u32: Word,
    pub fn_bool: Word,
    pub sb_u32: Word,
}

#[derive(Clone, Copy)]
pub(crate) struct ImageRes {
    pub var: Word,
    pub img_ty: Word,
    pub dim: ImageDim,
    pub class: NumClass,
    pub storage: bool,
    /// Bound as a depth/stencil view (`ResSpec::Image::depth`).
    pub depth: bool,
    /// Bound as MIP_VIEWS views, one per mip level (`var` is their array).
    pub mips: bool,
    /// `Spec::bindless`: `var` is the runtime array of the table's binding, and the dword of the SGPR data holding the
    /// element's index.
    pub bind: Option<u32>,
}

/// The reads of a batched compute translation's SGPR data, each dword once (`T::sgpr_data`). The batched form reads dword `i` of its
/// command at `base + i` (the command's offset in the window, a value of the entry block), so every read costs its index math, an
/// access chain and a load; the program reads the same few dwords again and again (a resource's info block at each access). A read
/// is emitted where it is first asked for and moved here at once: the loads go into the entry block right after `base` is made
/// (they depend on nothing else), where they dominate every use, and a later read of the dword takes the id. The data is read-only
/// for the whole dispatch (a uniform buffer, or a storage buffer decorated NonWritable: no store of the module reaches it) and the
/// loaded value depends on `base` and the index alone, so a load made once in the entry block is the value every use would read, for
/// any `base` (it need not be the same in each workgroup: it is one SSA value of each invocation).
pub(crate) struct SgprHoist {
    /// The function (index in the module) whose reads are taken once: the program's own.
    pub func: usize,
    /// The id of `base`: the loads go right after the instruction that makes it.
    pub after: Word,
    /// The instructions moved out of the blocks where the reads were asked for, in order.
    pub loads: Vec<rspirv::dr::Instruction>,
    /// Dword index of the command's SGPR data -> the id of its load.
    pub at: HashMap<u32, Word>,
    /// The window form (a uniform buffer of uvec4): `base` split into its element (`base >> 2`) and component (`base & 3`) once.
    pub split: Option<(Word, Word)>,
    /// For each `i & 3` of a dword `i` read: the element `(base + (i & 3)) >> 2`, the component `(base + (i & 3)) & 3`. Dword `i` is at
    /// element `((base + (i & 3)) >> 2) + (i >> 2)` and that component, since `base + i = 4 * ((base >> 2) + (i >> 2)) + (base & 3) +
    /// (i & 3)` and `(base & 3) + (i & 3)` is at most 6: a read then adds its constant `i >> 2` to the element and shifts nothing.
    pub by_low: HashMap<u32, (Word, Word)>,
}

pub(crate) struct T<'a, H: EmissionHook = NoEmissionVisits> {
    emission: H,
    pub b: Builder,
    /// The float mode's f16 types (`floatmode`).
    pub fm: floatmode::FmState,
    pub t: Types,
    pub glsl: Word,
    pub spec: &'a Spec,
    pub strict_pops: bool,
    pops_region: Option<pops::Region>,
    pub plan: &'a Plan,
    /// Register files as arrays (programs with relative addressing,
    /// s_movrel* / v_movrel*), else 0 ...
    pub sgpr: Word,
    pub vgpr: Word,
    /// ... and one variable per register instead (no access chain per use:
    /// the arrays made about a third of the translated modules' words).
    pub sregs: Vec<Word>,
    pub vregs: Vec<Word>,
    /// This lane's EXEC bit as computed in a block (function, block): reused
    /// there until EXEC is written (it was recomputed for every VGPR write).
    active_cache: Option<((usize, usize), Word)>,
    pub scc: Word,
    pub consts: HashMap<(Word, u32), Word>,
    pub interface: Vec<Word>,
    pub sgpr_data: Word,
    /// The SGPR data is a uniform buffer (`Spec::sgpr_ubo`): the pointer
    /// type of its dwords (Uniform u32).
    pub sgpr_ub: Option<Word>,
    /// The command's offset into the SGPR data binding (`Spec::sgpr_pc`),
    /// loaded in the entry block.
    pub sgpr_base: Option<Word>,
    /// A batched compute translation's reads of the SGPR data made once each (`Spec::batched`; [`SgprHoist`]).
    pub sgpr_hoist: Option<SgprHoist>,
    /// The fixed layout (`Spec::bindless`): the SGPR data's device address (u64), loaded from the push constants in the entry
    /// block ([`push_sgpr_addr_offset`]).
    pub sgpr_addr: Option<Word>,
    pub load_offsets: Vec<u32>,
    pub res_info: u32,
    /// Offset of the program's address in the SGPR data.
    pub code_base_at: u32,
    pub buffers: HashMap<usize, Word>,
    pub images: HashMap<usize, ImageRes>,
    /// `ImageDim::D3OrD2` resources' 2D variables (`images` holds the 3D
    /// one).
    pub image_alts: HashMap<usize, ImageRes>,
    /// `NumClass::Any` resources' sint and uint variables (`images` holds the float one): the same binding, picked by the
    /// class dword of the resource's info block (`mem::image`).
    pub image_class_alts: HashMap<usize, [ImageRes; 2]>,
    /// The table slot of the image instruction being translated, taken before its class switch (a table of `NumClass::Any`: the
    /// entry's class picks the variable, `mem::image`); `mem::image_with` takes it in place of reading the entry again.
    pub table_slot_pending: Option<Word>,
    /// Image tables: resource -> pc of the load that reads its T#, and the
    /// byte offset each such load used (Function variables).
    pub image_tables: HashMap<usize, u32>,
    /// `ring_writes`: the push constant block variable holding the command's sequence number and the refusal ring's
    /// address (`ring::PUSH_SEQ`, `ring::PUSH_ADDR`), and the members of the two in it.
    pub ring_push: Option<(Word, u32, u32)>,
    /// Private replay observation address. Ordinary translations never declare or load it.
    table_probe_address: Option<(Word, mem::TableProbeBits, &'a mut Vec<TableLookupSite>)>,
    table_probe_draw_index: Option<Word>,
    /// The member of the push constant block holding the command's gate block address (`ring::PUSH_GATE`); none in the layouts that have
    /// no gate (every lane then appends, as the ring's contract had it before the claim).
    pub ring_gate: Option<u32>,
    /// What the refusal ring's sites pass their call (`mem::ring_load_push`, read once in the entry block): the command's sequence number, its
    /// queue (0 where the layout has none), the ring's address and the gate block's address (0: none).
    pub ring_vals: Option<(Word, Word, Word, Word)>,
    /// The module's one refusal function (`mem::ring_name_function`), made before the program's own function when the translation carries the ring.
    pub ring_fn: Option<Word>,
    /// Repeated buffer accesses can share the three ordered field tests that call the refusal function.
    pub undecided_fn: Option<Word>,
    /// The refusal function uses subgroup operations: the capabilities are declared after the check of the program's own cross-lane code.
    pub ring_caps: bool,
    /// The member of the push constant block holding the command's queue (the fixed layout's pad word), written to a HOLE's `detail`.
    pub ring_queue: Option<u32>,
    pub table_offsets: HashMap<u32, Word>,
    /// Sampler resources, and their variables (declared at first use) for
    /// plain and for depth-compare instructions.
    pub sampler_res: BTreeSet<usize>,
    pub samplers: HashMap<usize, Word>,
    pub compare_sampler_vars: HashMap<usize, Word>,
    /// The program's [`sampler_pairs`] (bindless only; none otherwise).
    pub pairs: Vec<(usize, usize)>,
    /// `Spec::bindless`: the runtime array of samplers, declared at the first sampler use.
    pub sampler_array: Option<Word>,
    pub sampler_ty: Word,
    pub bindings: Vec<Binding>,
    pub next_binding: u32,
    // stage interface
    pub out_pos: Option<Word>,
    pub out_params: HashMap<u32, Word>,
    pub out_mrt: HashMap<u32, (Word, Word)>,
    /// A fold form that reads the program's second export (`AlphaFold::second_used`): the private variable that holds export 1's four floats, and the
    /// one that holds the exported four floats of each folded slot (`mem::export`).
    pub fold_second: Option<Word>,
    pub fold_inputs: HashMap<u32, Word>,
    /// A split slot's three outputs (float, sint, uint), `MRT_SPLIT`.
    pub out_mrt_split: HashMap<u32, [(Word, Word); 3]>,
    /// The colour slots the program exports (`mrt_exports`) and their first Locations (`mrt_locations`).
    pub mrt_at: [u32; 8],
    /// The stage's ClipDistance output (`Spec::clip_planes` and the clip distances of `Spec::vs_out`).
    pub clip_var: Option<Word>,
    /// The stage's CullDistance, PointSize, Layer and ViewportIndex outputs (`Spec::vs_out`, `posexport`), made at their first export. The one
    /// `PointSize` variable has one writer: the program's export where PA_CL_VS_OUT_CNTL.USE_VTX_POINT_SIZE is set, else the draw's size
    /// (`Spec::clip_planes`, `mem::point_size`).
    pub cull_var: Option<Word>,
    pub out_psize: Option<Word>,
    pub out_layer: Option<Word>,
    pub out_viewport: Option<Word>,
    /// The outputs of `Spec::vs_out` an export wrote (`mem::Seen`): the end of the translation names one the layout enables and no
    /// export wrote.
    pub pos_seen: u32,
    pub out_depth: Option<Word>,
    /// The fragment's stencil reference (`FragStencilRefEXT`) and sample mask (`SampleMask`) outputs: an export to the Z target.
    pub out_stencil: Option<Word>,
    /// The program has a stencil export that `Spec::stencil_dropped` left out of the module (the early-fragment-test decision takes it as present).
    pub stencil_dropped: bool,
    pub out_smask: Option<Word>,
    /// The AA mask of the fragment's quad position (`Spec::ps_out`, `psout::aa_value`), made in the entry block.
    pub aa_val: Option<Word>,
    /// Fragment inputs by location (vertex parameter): one variable per
    /// location, shared by the attributes that read it.
    pub in_attrs: HashMap<u32, Word>,
    /// Locations read per vertex (`per_vertex_locations`, with
    /// `Spec::barycentric`), and their per-vertex input arrays.
    pub per_vertex_locs: BTreeSet<u32>,
    pub per_vertex_in: HashMap<u32, Word>,
    /// The pixel program's layout findings (`psinput::interp_pairs`): the pair each interpolation reads when proven.
    pub ps_layout: psinput::PsLayout,
    /// Route A (`psinput`): the pair bit of each input Location whose smooth interpolations all read one non-centre pair; its variable is
    /// decorated NoPerspective, Centroid or Sample.
    pub loc_pair: BTreeMap<u32, u8>,
    /// The per-vertex Locations whose smooth interpolations are the ISA's formula with the VSRC VGPR's own value (some interpolation of
    /// them is not proven to read PERSP_CENTER): every smooth step of such a Location is the formula, so that p1 and p2 stay consistent.
    pub isa_locs: BTreeSet<u32>,
    /// The ADDR bits of the CENTROID and SAMPLE pairs whose VGPR values the stage builds (read as data or by a per-vertex interpolation).
    pub pair_values: u32,
    /// The BaryCoordKHR and BaryCoordNoPerspKHR input variables (or the geometry-stage route's inputs) the pair values interpolate.
    pub bary_vars: Option<(Word, Word)>,
    /// `Spec::bary_gs`: where the geometry shader puts each vertex's values
    /// and the barycentrics, and the three flat inputs of each per-vertex
    /// location.
    pub bary_io: Option<gs::BaryIo>,
    pub per_vertex_gs: HashMap<u32, [Word; 3]>,
    /// BaryCoordKHR / BaryCoordNoPerspKHR inputs (loaded at entry).
    pub bary: Option<(Word, Word)>,
    pub frag_coord: Option<Word>,
    /// The `PointCoord` input of a pixel stage with a point sprite input (`PsWords::sprite`).
    pub point_coord: Option<Word>,
    pub lds: Option<Word>,
    /// Register spills of stages without LDS (`spill_var`).
    pub spill: Option<Word>,
    /// GDS storage buffer (when the program uses GDS instructions).
    pub gds: Option<Word>,
    /// The written-bit map binding (`Spec::write_marks`, programs with
    /// written buffers).
    pub marks: Option<Word>,
    /// Hardware lane index within the wave (compute: from the local index).
    pub lane_id: Option<Word>,
    /// LocalInvocationIndex (compute).
    pub local_index: Option<Word>,
    /// The mesh form of a geometry stage (`meshgs`): its outputs, scratch and the entry-block instructions queued for it.
    pub(super) mesh: Option<meshgs::State>,
    /// `Function` variables the mesh form needs, placed with the entry block's variables when the function is complete.
    pub(super) mesh_cells: Vec<rspirv::dr::Instruction>,
    /// Workgroup array for wave64 lane exchanges (created on first use).
    pub xchg: Option<Word>,
    /// Workgroup array for wave64 first-lane reads: values, then flags.
    pub xchg_first: Option<Word>,
    /// Blocks every invocation of the workgroup executes alike (barriers allowed).
    pub uniformity: crate::uniform::Uniformity,
    /// Lockstep mode (see the module documentation).
    pub lockstep: bool,
    /// Lockstep ballots: workgroup u32[6] (three rotating (lo, hi) slots)
    /// and this invocation's ballot counter (mod 3).
    pub vote: Option<Word>,
    pub vote_ctr: Option<Word>,
    /// Sync blocks (see the module documentation) and the dispatcher steps
    /// of the current round.
    pub sync_starts: Vec<u32>,
    pub sync_steps: Option<Word>,
    /// LDS accesses since the last workgroup barrier: bit 0 reads, bit 1
    /// writes (3 at block entry: unknown).
    pub lds_state: u8,
    /// Inside a lane guard (`emit_block_body`): this lane is active, so
    /// register writes need no select and `active` is true.
    pub lane_guard: bool,
    /// Lane-dependent branches decided without a vote (`masked_skip`).
    pub masked_skips: u32,
    /// Inside a lane guard, for the current block only (values made in a
    /// nested construct do not dominate the code after it): VGPR values
    /// written or loaded there, and bitcast pairs (f32 <-> u32) made there,
    /// reused instead of another load or a bitcast back.
    vcache: HashMap<u32, Word>,
    bitcasts: HashMap<Word, Word>,
    vcache_block: Option<(usize, usize)>,
    /// SubgroupLocalInvocationId input (created on first use).
    pub sg_lane_var: Option<Word>,
    /// (vgpr, lane) slots written by v_writelane with constant lanes (SGPR
    /// spills): per-invocation copies of those lanes' values.
    pub lane_slots: HashMap<(u32, u32), Word>,
    /// Lane reads that take the invocation's own value (see
    /// [`atomic_result_reads`]).
    pub own_lane_reads: BTreeSet<u32>,
    /// How each `v_readfirstlane_b32` was translated (`Output::first_lane`).
    pub first_lane: Vec<(u32, FirstLane)>,
    /// Lane-0 elections: compare pc -> source operand (0/1) holding the lane
    /// index, compared as lane 0 (see [`lane0_elections`]).
    pub elections: HashMap<u32, usize>,
    /// Wave-aggregated appends done per subgroup ([`Appends`]), and the
    /// subgroup index of the invocation adding the count (`subgroup_leader`).
    pub sg: Appends,
    pub leader: Option<Word>,
    /// Pcs at whose start this invocation's EXEC bit is known set
    /// (`Spec::known_active`), and the instruction being translated.
    pub known_active: crate::HashSet<u32>,
    /// The lane reads of a wave64 pixel shader that are the halves of a proven wave OR reduction ([`waveor`]).
    pub or_reads: HashMap<u32, waveor::OrRead>,
    pub cur_pc: u32,
    /// Buffers only scalar loads read (`Spec::hw_bounds`), and those whose
    /// loads went unchecked (`Output::unchecked_res`).
    pub scalar_only: u64,
    pub unchecked_res: u64,
    /// Input Locations declared (`Output::in_mask`).
    pub in_locs: u32,
    /// Wave-mask mode (see the module documentation).
    pub wave_masks: bool,
    /// Subgroup waves (`Spec::sg_waves`).
    pub sg_waves: bool,
    /// The number of invocations in the subgroup the stage runs in, as the device offers it (Vulkan `subgroupSize`, or the required
    /// subgroup size the stage's pipeline is made with), or 0 when the translation was not told (`translate`): see [`wlane::LaneRead`].
    /// Its frame is `frame` (`SgFrame::for_size`, or the caller's own where the size was not told); a size the frame refuses is named
    /// once, by `frame_site`.
    pub subgroup_lanes: u32,
    /// Lane identity by construction (`Spec::lane_identity`, compute, a group of a whole number of 32-lane subgroups, or a group that is
    /// not one and runs padded to whole ones, `Spec::lane_pad`; not subgroup waves). The guest's thread index in the group, and so its lane in its wave and its thread ids, are made
    /// from `SubgroupId` and `SubgroupLocalInvocationId` only, the workgroup is declared as one row (`LocalSize`
    /// [threads, 1, 1]) and the runtime creates the pipeline with 32-lane full subgroups. Vulkan spec, built-in
    /// variables: SubgroupId is the "index of the subgroup within the local workgroup", in [0, NumSubgroups-1];
    /// SubgroupLocalInvocationId is the "index of the invocation within the subgroup", in [0, SubgroupSize-1]. Vulkan spec,
    /// VkPipelineShaderStageCreateFlagBits, REQUIRE_FULL_SUBGROUPS: "subgroup sizes must be launched with all invocations
    /// active", valid when the local size in X is a multiple of requiredSubgroupSize (VkPipelineShaderStageRequired
    /// SubgroupSizeCreateInfo, here 32). So subgroup `s` holds exactly the invocations the guest numbers 32 s to 32 s +
    /// 31, every Vulkan subgroup operation (ballot, shuffle) acts on one guest half-wave or wave32, and no relation
    /// between LocalInvocationIndex and SubgroupLocalInvocationId is assumed.
    pub identity: bool,
    /// `Spec::lane_identity` with a group that is not a whole number of 32-lane subgroups, and no `Spec::lane_pad`: Vulkan does not
    /// say which invocations such a group's partial subgroup holds, so any subgroup operation in the translation is a warning
    /// (a refusal in the native store) and the output says the group needs padding (`Output::pad_needed`).
    pub identity_unproven: bool,
    /// What the translation does about the stage's subgroup size (`sgframe`): `Exact32` is the 32-lane subgroup as the translator
    /// always assumed. Not part of the `Spec` (the runtime's modes decide it per device and are in every store's key).
    pub frame: SgFrame,
    /// `Spec::lane_pad` (with `identity`): the invocations the workgroup is declared with, the group's thread count rounded up to
    /// the next multiple of 32. The invocations from the thread count up have guest EXEC bit 0 (`T::entry_exec`); they run the
    /// control flow, so barriers and subgroup operations see whole subgroups, and nothing is written for them while their bit is
    /// off. Their thread ids are cut from the same index and lie past the group. 0: the group is not padded.
    pub pad_threads: u32,
    /// `Spec::partial_tail`, honoured: the partial-group push word, loaded once in the entry block (`ring::PUSH_CS_PARTIAL`).
    pub cs_partial: Option<Word>,
    /// `Spec::partial_tail` honoured for this module (set before `known_active`; `cs_partial` is the loaded word).
    pub cs_partial_on: bool,
    /// The partial-group entry is in the early-exit form (`partial_tail::early_exit_ok`): an invocation with no work-item returns.
    pub cs_early_exit: bool,
    /// The partial-group entry is in the two-body form (covcomp4, `partial_tail::bodies`): when the duplication fits the budget, a module with
    /// `known_active` pcs in a whole launch is built twice inside its one function, behind the uniform test of the push word: word 0 the body with
    /// the entry shortcut, word not 0 the tail body (the packed group's EXEC, no shortcut).
    pub cs_two_bodies: bool,
    /// The values the tail entry needs, kept for [`partial_tail::bodies`] (set by [`partial_tail::entry`] in the two-body form).
    pub cs_tail_entry: Option<(Word, Word, u32, Option<u32>)>,
    /// Entry work-item participation, independent of guest EXEC changes.
    work_item: Option<Word>,
    prepared: bool,
    subgroup_aggregation: bool,
    selected_lod: Option<&'a lodfeed::SelectedLayout>,
    /// [`FORMAT_RT`] buffers: [`rt_format_entry`]'s table (a private array
    /// of 128 entries, made when the spec has such a buffer), and the
    /// instruction's V# word 3 while a typed access is translated.
    pub fmt_table: Option<Word>,
    /// `FORMAT_NATIVE`: the program's formatted accesses by unit (`fmtplan::format_plan`), and each vertex attribute load's
    /// input variable and vector type.
    pub fmt_plan: Option<fmtplan::FormatPlan>,
    /// The module's one function that converts a raw formatted element (`mem::raw_load_function`), made before the program's own function
    /// when the program has formatted buffers and the raw side (bindless, addresses).
    pub raw_fn: Option<Word>,
    /// Raw store packing helpers indexed by number of source components (1..=4).
    pub raw_pack: [Option<Word>; 5],
    pub attr_vars: HashMap<u32, (Word, Word)>,
    /// A vertex attribute of `NumClass::Any`: its sint and uint inputs (`attr_vars` holds the float one).
    pub attr_alts: HashMap<u32, [(Word, Word); 2]>,
    /// `FORMAT_NATIVE`: the texel buffer array each texel resource reads or writes through (`bind`: its index dword).
    pub texel: HashMap<usize, ImageRes>,
    /// A texel buffer resource of `NumClass::Any` (the code does not say one class): its sint and uint variables (`texel` holds
    /// the float one), picked by the class the draw wrote in the second dword of the resource's bind block.
    pub texel_alts: HashMap<usize, [ImageRes; 2]>,
    pub rt_word3: Option<Word>,
    /// The buffer instruction being translated is a structured access (`idxen`): whether its index was inside the V#'s index limit. An access
    /// past it is out of range by the V#'s own check (RDNA 2 ISA, Table 35: it reads 0 and writes nothing), not past what the engine bound,
    /// so its lane is no hole.
    pub buf_index_ok: Option<Word>,
    /// The swizzled layout of the buffer instruction being translated (`mem::buffer_addr_swz`, `mem::raw_swizzle`): where dword `j` of the
    /// instruction's offset space lies in the resource's bound range. None: the linear layout (the access is as it was).
    pub swz: Option<Swz>,
    /// The instruction is an access of an address-mode resource, one body for every layout (`mem::swz_unified`): `buffer_addr` makes the
    /// virtual offset and sets `swz`, and the vector access is made by the lanes whose dwords are adjacent (`SwzUni::plain`) only.
    pub swz_side: bool,
    /// `mem::vec_access` is asking `addr_ref` for the pointer of a vector access: a lane that makes none (`SwzUni::plain` false) names no hole for it.
    pub vec_probe: bool,
    /// Each address-mode resource's address entry kind word, loaded once in the entry block.
    pub addr_kinds: HashMap<usize, Word>,
    /// Wave-mask mode: pcs of the mask writes that produce complete masks.
    pub complete: crate::HashSet<u32>,
    /// Wave-mask mode: whether this lane's bit lies in the high dword of a
    /// mask, and its position in that dword.
    pub own_bit: Option<(Word, Word)>,
    pub warnings: Vec<String>,
    pub params: u32,
    pub mrt_mask: u32,
    pub pc_var: Word,
    /// Probe value (see `Spec::probe`).
    pub probe_var: Option<Word>,
    /// Loop watchdog binding and this invocation's block counter (programs
    /// with backward branches; see [`LOOP_LIMIT`]).
    pub watchdog: Option<Word>,
    pub loop_ctr: Option<Word>,
    /// Debug binding (see `Spec::dump`) and WorkgroupId (compute).
    pub dump_buf: Option<Word>,
    table_probe: Option<(u32, u32)>,
    table_probe_output: Option<Word>,
    private_probe: Option<PrivateProbe>,
    private_probe_slot: Option<Word>,
    /// The LOD-statistics binding (`Spec::lod_stats`).
    pub lod_stats_var: Option<Word>,
    /// gl_HelperInvocation (fragment LOD statistics skip helper lanes).
    pub helper_var: Option<Word>,
    pub wg_id: Option<Word>,
    /// VertexIndex and InstanceIndex (vertex stage; register dumps).
    pub vertex_ids: Option<(Word, Word)>,
    /// A tessellation evaluation stage: the ids of the words its patch inputs carry (`tess::patch_words`).
    pub tess_words: Option<[Word; tess::PATCH_WORD_COUNT]>,
    /// A tessellation stage's rings (`tess::ring_access`): the u64 base of the off-chip ring and of the factor ring as the engine placed them
    /// (`Plan::rings`: the accesses whose SOFFSET is the ring's base SGPR). None where the stage has no ring.
    pub ring_bases: [Option<Word>; 2],
    pub sb_struct: Option<Word>,
    /// Binding of each raw buffer variable, and its uvec2/uvec4 views
    /// (aliases of the same binding for aligned 8/16-byte accesses).
    pub buffer_binding: HashMap<Word, u32>,
    pub buffer_views: HashMap<(Word, u32), Word>,
    /// Block struct types of the vector views (created once: types are deduplicated).
    pub view_structs: HashMap<u32, Word>,
    /// `Spec::addresses`: the resource index of each buffer resource's
    /// placeholder id (stands for the resource where a variable would).
    pub buffer_res: HashMap<Word, usize>,
    /// Dword offset of the address block in the SGPR data.
    pub addr_info_at: u32,
    /// Address-mode resources' base address (u64) and range, and the zero
    /// page's address, loaded once in the entry block (`mem::preload_addresses`):
    /// loaded at every access they put three dependent reads before each
    /// load and store (the gate ran 35% slower, GPU-bound).
    pub addr_vals: HashMap<usize, (Word, Word)>,
    pub zero_addr: Option<Word>,
    /// `Spec::batched`: this workgroup's x within its command, and its
    /// WorkgroupId as loaded (loaded once in the entry block).
    pub batch_wg: Option<(Word, Word)>,
    /// GPU-resolved chains: the guest page table's device address (loaded
    /// in the entry block), the V# of the buffer instruction being
    /// translated when its resource is GPU-resolved (resource, base u64,
    /// stride, index limit, range in bytes), and u64 constants.
    pub pt_addr: Option<Word>,
    pub rt_vsharp: Option<RtVsharp>,
    pub consts64: HashMap<u64, Word>,
}

/// Where the dwords of one buffer instruction's offset space lie in resource `r`'s bound range: the byte at virtual dword `j` is `p0 + j * mult`
/// (u64 and u32 words). The linear layout is `p0` 0 (the sum folded into the virtual offset) and `mult` 4; the swizzled one is RDNA 2 ISA 8.1.5,
/// "Swizzled Buffer Addressing" (`mem::buffer_addr_swz`). `ok`: the lane's index is inside the V#'s checks and its start is dword aligned.
#[derive(Clone, Copy)]
pub struct Swz {
    pub r: usize,
    pub p0: Word,
    pub mult: Word,
    pub ok: Word,
    /// Set by the buffer accesses of address-mode resources (`mem::buffer_addr_swz`), whose one body serves every layout.
    pub uni: Option<SwzUni>,
}

/// What the one body of a buffer access needs beyond `Swz`, for the lanes of every layout (`mem::buffer_addr_swz`): the byte of virtual
/// offset `off` is `p0 + (off >> vsh) * mult64`, with `vsh` 2 and `mult64` the dword step for a lane that is swizzled or adds the thread id,
/// and `vsh` 0 and `mult64` 1 (the byte as given) for every other lane. `range64`: the bound range as u64. `plain`: neither swizzled nor
/// ADD_TID (the lane that may make a vector access: its dwords are adjacent).
#[derive(Clone, Copy)]
pub struct SwzUni {
    pub vsh: Word,
    pub mult64: Word,
    pub range64: Word,
    pub plain: Word,
    /// OOB_SELECT 3's end check (`ADDR_OFFSET_END_CHECKED`): an access of `bytes` at virtual offset `off` is in when `(off - end_adj) + bytes <=
    /// end_lim` (u64, the largest value for a lane that has no end check). `end_adj` (u32) is what the virtual offset holds besides the
    /// ISA's `Offset` term (an ADD_TID linear lane's virtual offset is its whole address), 0 for every other lane.
    pub end_lim: Word,
    pub end_adj: Word,
}

/// A GPU-resolved buffer resource's V# as its instruction reads it.
#[derive(Clone, Copy)]
pub(crate) struct RtVsharp {
    pub r: usize,
    /// The V#'s base aligned down to 16 bytes, and the bytes it was moved
    /// (offsets are from the aligned base, as the CPU path's placements).
    pub base: Word,
    pub bias: Word,
    pub stride: Word,
    pub limit: Word,
    pub range: Word,
}

pub type R<T> = Result<T, String>;

pub(crate) fn e<E: std::fmt::Debug>(r: Result<Word, E>) -> R<Word> {
    r.map_err(|x| format!("spirv builder: {x:?}"))
}

pub(crate) fn ok<E: std::fmt::Debug>(r: Result<(), E>) -> R<()> {
    r.map_err(|x| format!("spirv builder: {x:?}"))
}

impl<'a, H: EmissionHook> T<'a, H> {
    pub fn u(&mut self, v: u32) -> Word {
        let ty = self.t.u32;
        *self.consts.entry((ty, v)).or_insert_with(|| self.b.constant_bit32(ty, v))
    }
    pub fn u64c(&mut self, v: u64) -> Word {
        let ty = self.t.u64;
        *self.consts64.entry(v).or_insert_with(|| self.b.constant_bit64(ty, v))
    }
    pub fn i(&mut self, v: i32) -> Word {
        let ty = self.t.i32;
        *self.consts.entry((ty, v as u32)).or_insert_with(|| self.b.constant_bit32(ty, v as u32))
    }
    pub fn f(&mut self, v: f32) -> Word {
        let ty = self.t.f32;
        *self.consts.entry((ty, v.to_bits())).or_insert_with(|| self.b.constant_bit32(ty, v.to_bits()))
    }
    pub fn bool_c(&mut self, v: bool) -> Word {
        let ty = self.t.bool_;
        *self.consts.entry((ty, v as u32)).or_insert_with(|| if v { self.b.constant_true(ty) } else { self.b.constant_false(ty) })
    }

    fn reg_ptr(&mut self, file: Word, idx: u32) -> R<Word> {
        let i = self.u(idx);
        let pt = self.t.fn_u32;
        e(self.b.access_chain(pt, None, file, [i]))
    }

    fn sreg_ptr(&mut self, idx: u32) -> R<Word> {
        match self.sregs.get(idx as usize) {
            Some(&v) => Ok(v),
            None => self.reg_ptr(self.sgpr, idx),
        }
    }
    fn vreg_ptr(&mut self, idx: u32) -> R<Word> {
        match self.vregs.get(idx as usize) {
            Some(&v) => Ok(v),
            None => self.reg_ptr(self.vgpr, idx),
        }
    }

    /// Raw 32-bit value of a scalar register slot (0..127; NULL reads 0).
    pub fn sreg(&mut self, idx: u32) -> R<Word> {
        if idx == crate::OP_NULL as u32 || idx >= 128 {
            return Ok(self.u(0));
        }
        // An NGG stage with OC_LDS_EN has the off-chip LDS base in SGPR 4 (`RSRC2_NGG_OC_LDS_EN`): no stage of this engine writes an off-chip LDS, so a read of it
        // is refused by name. (A stage with the bit clear, every stage of the saves, takes one compare of a stage and a bit per scalar read at translation.)
        if idx == 4 && matches!(self.spec.stage, Stage::Vertex | Stage::MeshGs(_)) && self.spec.cs_rsrc2 & RSRC2_NGG_OC_LDS_EN != 0 {
            self.warn(format!("{:#x}: {NGG_OFFCHIP_LDS_BASE_READ}: SGPR 4 holds the off-chip LDS base", self.cur_pc));
        }
        let p = self.sreg_ptr(idx)?;
        e(self.b.load(self.t.u32, None, p, None, []))
    }
    pub fn set_sreg(&mut self, idx: u32, v: Word) -> R<()> {
        if idx >= 128 || idx == crate::OP_NULL as u32 {
            return Ok(()); // writes to constants / null are ignored
        }
        // A compute program runs with STATUS.PRIV clear (a program with PRIV set that names a trap temporary is refused at its dispatch,
        // `priv_trap_handler_mode`), and RDNA2 ISA 3.10: "All Trap temporary SGPRs (TTMP*) are privileged for writes ... When not privileged, writes to
        // these are ignored." The translation of a compute stage drops them.
        if (108..=123).contains(&idx) && self.spec.stage == Stage::Compute {
            return Ok(());
        }
        if idx == crate::OP_EXEC_LO as u32 || idx == crate::OP_EXEC_HI as u32 {
            self.active_cache = None;
        }
        let p = self.sreg_ptr(idx)?;
        ok(self.b.store(p, v, None, []))
    }
    pub fn vreg(&mut self, idx: u32) -> R<Word> {
        if self.lane_guard && self.vcache_here() {
            if let Some(&v) = self.vcache.get(&(idx & 255)) {
                return Ok(v);
            }
        }
        let p = self.vreg_ptr(idx & 255)?;
        let v = e(self.b.load(self.t.u32, None, p, None, []))?;
        if self.lane_guard {
            self.vcache.insert(idx & 255, v);
        }
        Ok(v)
    }
    /// Unconditional VGPR write (initialization, lane-exact writes).
    pub fn set_vreg_raw(&mut self, idx: u32, v: Word) -> R<()> {
        let p = self.vreg_ptr(idx & 255)?;
        ok(self.b.store(p, v, None, []))?;
        if self.lane_guard && self.vcache_here() {
            self.vcache.insert(idx & 255, v);
        }
        Ok(())
    }
    /// Whether the lane guard's caches hold for the block being emitted
    /// (else they are emptied and tied to it).
    fn vcache_here(&mut self) -> bool {
        let here = self.b.selected_function().zip(self.b.selected_block());
        if here.is_some() && here == self.vcache_block {
            return true;
        }
        self.vcache.clear();
        self.bitcasts.clear();
        self.vcache_block = here;
        false
    }
    /// The label of the block being emitted (a phi's predecessor after code
    /// that may have opened blocks).
    pub fn current_label(&mut self) -> R<Word> {
        let (f, bi) = emit::LABEL_BLOCK.native_result(0, &mut self.emission, |evaluation| emission_seal::label_block(evaluation, self.b.selected_function().zip(self.b.selected_block())))?;
        let label = self.b.module_ref().functions[f].blocks[bi].label.as_ref().and_then(|l| l.result_id);
        Ok(emit::LABEL_ID.native_result(bi as u32, &mut self.emission, |evaluation| emission_seal::label_id(evaluation, label))?)
    }

    /// Empties the lane guard's caches (a guard begins or ends).
    pub fn reset_vcache(&mut self) {
        self.vcache.clear();
        self.bitcasts.clear();
        self.vcache_block = None;
    }
    /// VGPR write predicated on this lane being active.
    pub fn set_vreg(&mut self, idx: u32, v: Word) -> R<()> {
        if self.lane_guard {
            return self.set_vreg_raw(idx, v);
        }
        let act = self.active()?;
        if act == self.bool_c(true) {
            return self.set_vreg_raw(idx, v);
        }
        let old = self.vreg(idx)?;
        let nv = e(self.b.select(self.t.u32, None, act, v, old))?;
        self.set_vreg_raw(idx, nv)
    }
    pub fn active(&mut self) -> R<Word> {
        if self.lane_guard {
            return Ok(self.bool_c(true));
        }
        if self.known_active.contains(&self.cur_pc) {
            return Ok(self.work_item.unwrap_or_else(|| self.bool_c(true)));
        }
        let here = self.b.selected_function().zip(self.b.selected_block());
        if let (Some((at, v)), Some(h)) = (self.active_cache, here) {
            if at == h {
                return Ok(v);
            }
        }
        let lo = self.sreg(crate::OP_EXEC_LO as u32)?;
        let hi = if self.own_bit.is_some() { self.sreg(crate::OP_EXEC_HI as u32)? } else { self.u(0) };
        let mut v = self.mask_bit(lo, hi)?;
        if let Some(exists) = self.work_item {
            v = e(self.b.logical_and(self.t.bool_, None, v, exists))?;
        }
        // Not with relative addressing: a v/s_movreld could write EXEC
        // through the array.
        if self.sregs.is_empty() {
            self.active_cache = None;
        } else if let Some(h) = here {
            self.active_cache = Some((h, v));
        }
        Ok(v)
    }

    /// This lane's bit of a lane mask (lo, hi): bit 0, or in wave-mask mode
    /// the bit of the lane's index.
    pub fn mask_bit(&mut self, lo: Word, hi: Word) -> R<Word> {
        let u = self.t.u32;
        let w = match self.own_bit {
            Some((in_hi, sh)) => {
                let w = e(self.b.select(u, None, in_hi, hi, lo))?;
                e(self.b.shift_right_logical(u, None, w, sh))?
            }
            None => lo,
        };
        let one = self.u(1);
        let zero = self.u(0);
        let b = e(self.b.bitwise_and(u, None, w, one))?;
        e(self.b.i_not_equal(self.t.bool_, None, b, zero))
    }

    /// Lane mask (lo, hi) of a per-lane condition written at `pc` (lanes
    /// outside EXEC 0): this lane's bit alone (bit 0; in wave-mask mode the
    /// bit of its index), or in wave-mask mode the complete mask where the
    /// value may be read as a whole (a ballot).
    pub fn lane_mask(&mut self, pc: u32, c: Word) -> R<(Word, Word)> {
        let u = self.t.u32;
        let z = self.u(0);
        if c == self.bool_c(false) {
            return Ok((z, z));
        }
        let act = self.active()?;
        let c = e(self.b.logical_and(self.t.bool_, None, c, act))?;
        match self.own_bit {
            Some(_) if self.complete.contains(&pc) => {
                if self.sg_waves {
                    self.subgroup_ballot(c)
                } else {
                    self.wave_ballot(c)
                }
            }
            Some((in_hi, sh)) => {
                let one = self.u(1);
                let bit = e(self.b.shift_left_logical(u, None, one, sh))?;
                let m = e(self.b.select(u, None, c, bit, z))?;
                let lo = e(self.b.select(u, None, in_hi, z, m))?;
                let hi = e(self.b.select(u, None, in_hi, m, z))?;
                Ok((lo, hi))
            }
            None if self.sg.ballots.contains(&pc) => self.subgroup_ballot(c),
            None => Ok((self.bool_to_u(c)?, z)),
        }
    }

    /// The mask of the subgroup's invocations with `c` in the hardware
    /// layout (bit i for lane i of the wave; other subgroups' lanes 0): an
    /// append's ballot done per subgroup ([`Appends`]), or a complete mask
    /// of subgroup waves.
    pub fn subgroup_ballot(&mut self, c: Word) -> R<(Word, Word)> {
        let u = self.t.u32;
        let lane = self.lane()?;
        let one = self.u(1);
        let k31 = self.u(31);
        let pos = e(self.b.bitwise_and(u, None, lane, k31))?;
        let bit = e(self.b.shift_left_logical(u, None, one, pos))?;
        let z = self.u(0);
        let mine = e(self.b.select(u, None, c, bit, z))?;
        self.b.capability(Capability::GroupNonUniform);
        self.b.capability(Capability::GroupNonUniformArithmetic);
        let sg = self.u(spirv::Scope::Subgroup as u32);
        if !self.spec.wave64 {
            let lo = e(self.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::Reduce, mine, None))?;
            return Ok((lo, z));
        }
        let k32 = self.u(32);
        let lower = e(self.b.u_less_than(self.t.bool_, None, lane, k32))?;
        let lo_part = e(self.b.select(u, None, lower, mine, z))?;
        let hi_part = e(self.b.select(u, None, lower, z, mine))?;
        let lo = e(self.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::Reduce, lo_part, None))?;
        let hi = e(self.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::Reduce, hi_part, None))?;
        Ok((lo, hi))
    }

    /// The OR of `x` over the subgroup's invocations that run this instruction.
    pub fn subgroup_or(&mut self, x: Word) -> R<Word> {
        self.b.capability(Capability::GroupNonUniform);
        self.b.capability(Capability::GroupNonUniformArithmetic);
        let sg = self.u(spirv::Scope::Subgroup as u32);
        e(self.b.group_non_uniform_bitwise_or(self.t.u32, None, sg, spirv::GroupOperation::Reduce, x, None))
    }

    /// Whether this invocation is the first of its subgroup with its lane
    /// active (EXEC): the one that adds an append's count ([`Appends`]). Its
    /// subgroup index is kept for `leader_read`.
    pub fn subgroup_leader(&mut self) -> R<Word> {
        let u = self.t.u32;
        let bt = self.t.bool_;
        let act = self.active()?;
        self.b.capability(Capability::GroupNonUniform);
        self.b.capability(Capability::GroupNonUniformBallot);
        self.b.capability(Capability::GroupNonUniformVote);
        let sg = self.u(spirv::Scope::Subgroup as u32);
        let ballot = e(self.b.group_non_uniform_ballot(self.t.v4u, None, sg, act))?;
        let first = e(self.b.group_non_uniform_ballot_find_lsb(u, None, sg, ballot))?;
        let id = self.subgroup_lane()?;
        let me = e(self.b.i_equal(bt, None, id, first))?;
        let lead = e(self.b.logical_and(bt, None, act, me))?;
        // (None active: no leader; reads then take invocation 0's value.)
        let any = e(self.b.group_non_uniform_any(bt, None, sg, act))?;
        let z = self.u(0);
        let first = e(self.b.select(u, None, any, first, z))?;
        let var = emit::LEADER_WRITE.native_result(0, &mut self.emission, |evaluation| emission_seal::leader_write(evaluation, self.leader))?;
        ok(self.b.store(var, first, None, []))?;
        Ok(lead)
    }

    /// `v`'s value in the invocation `subgroup_leader` chose last: a lane
    /// read of an append's result ([`Appends`]).
    pub fn leader_read(&mut self, v: Word) -> R<Word> {
        let var = emit::LEADER_READ.native_result(0, &mut self.emission, |evaluation| emission_seal::leader_read(evaluation, self.leader))?;
        let id = e(self.b.load(self.t.u32, None, var, None, []))?;
        let (x, _) = self.lane_fetch(v, id)?;
        Ok(x)
    }
    pub fn get_scc(&mut self) -> R<Word> {
        e(self.b.load(self.t.bool_, None, self.scc, None, []))
    }
    pub fn set_scc(&mut self, v: Word) -> R<()> {
        ok(self.b.store(self.scc, v, None, []))
    }

    /// 32-bit value of an operand (SGPR, VGPR, inline constant, literal, special).
    pub fn operand(&mut self, ins: &Inst, op: u16) -> R<Word> {
        use emit::OperandForm::*;
        Ok(match emit::operand(ins, op, self.spec.stage, self.strict_pops, &mut self.emission) {
            Sgpr => self.sreg(op as u32)?,
            UnsignedInline => self.u((op - 128) as u32),
            SignedInline => self.u((-((op - 192) as i32)) as u32),
            FloatInline(bits) => self.u(bits),
            PopsDenied => {
                return Err(if self.spec.stage == Stage::Fragment { pops::COLLISION_STATE } else { pops::EXITING_OUTSIDE_PIXEL }.into());
            }
            PopsLegacy => self.u(POPS_EXITING_WAVE_ID),
            MaskZero => {
                let r = if op == crate::OP_VCCZ { crate::OP_VCC_LO } else { crate::OP_EXEC_LO } as u32;
                let lo = self.sreg(r)?;
                let hi = if self.spec.wave64 { self.sreg(r + 1)? } else { self.u(0) };
                let o = e(self.b.bitwise_or(self.t.u32, None, lo, hi))?;
                let z = self.u(0);
                let c = e(self.b.i_equal(self.t.bool_, None, o, z))?;
                self.bool_to_u(c)?
            }
            Scc => {
                let s = self.get_scc()?;
                self.bool_to_u(s)?
            }
            Literal => self.u(ins.lit.unwrap_or(0)),
            Vgpr => self.vreg((op - 256) as u32)?,
            Unsupported => {
                if self.strict_pops && emit::reserved_operand(ins, op) {
                    return Err(format!("{}: source {op} at {:#x}", emit::RESERVED_OPERAND_NAME, ins.pc));
                }
                self.warn(format!("{:#x}: unsupported operand {}", ins.pc, crate::operand_name(op)));
                self.u(0)
            }
        })
    }

    pub fn to_f(&mut self, v: Word) -> R<Word> {
        self.bitcast_cached(self.t.f32, v)
    }
    pub fn to_u(&mut self, v: Word) -> R<Word> {
        self.bitcast_cached(self.t.u32, v)
    }
    /// A bitcast between f32 and u32; inside a lane guard the value it was
    /// made from when that is the other half of an earlier pair.
    fn bitcast_cached(&mut self, ty: Word, v: Word) -> R<Word> {
        if self.lane_guard && self.vcache_here() {
            if let Some(&x) = self.bitcasts.get(&v) {
                return Ok(x);
            }
            let x = e(self.b.bitcast(ty, None, v))?;
            self.bitcasts.insert(v, x);
            self.bitcasts.insert(x, v);
            return Ok(x);
        }
        e(self.b.bitcast(ty, None, v))
    }
    pub fn to_i(&mut self, v: Word) -> R<Word> {
        e(self.b.bitcast(self.t.i32, None, v))
    }
    pub fn glsl1(&mut self, ty: Word, op: spirv::GlslStd450Op, a: Word) -> R<Word> {
        e(self.b.ext_inst(ty, None, self.glsl, op as u32, [Operand::IdRef(a)]))
    }
    pub fn glsl2(&mut self, ty: Word, op: spirv::GlslStd450Op, a: Word, c: Word) -> R<Word> {
        e(self.b.ext_inst(ty, None, self.glsl, op as u32, [Operand::IdRef(a), Operand::IdRef(c)]))
    }
    pub fn glsl3(&mut self, ty: Word, op: spirv::GlslStd450Op, a: Word, c: Word, d: Word) -> R<Word> {
        e(self.b.ext_inst(ty, None, self.glsl, op as u32, [Operand::IdRef(a), Operand::IdRef(c), Operand::IdRef(d)]))
    }
    pub fn bool_to_u(&mut self, c: Word) -> R<Word> {
        let one = self.u(1);
        let z = self.u(0);
        e(self.b.select(self.t.u32, None, c, one, z))
    }
    #[inline(always)]
    fn sealed_lowering<A, R>(
        &mut self, check: &'static str, pc: Option<u32>, operands: A,
        off: LoweringCheck<Off, A, R>, on: LoweringCheck<On, A, R>,
    ) -> R {
        if H::SEALED_DECISIONS && let Some(mut evaluation) = self.emission.seal_input(check, pc) {
            let result = on(&mut evaluation, operands);
            return adopt_lowering(&mut evaluation, result);
        }
        off(&mut Evaluation::off(), operands)
    }


    pub fn warn(&mut self, s: String) {
        if emit::WARN_UNIQUE.native_guard(0, &mut self.emission, |evaluation| emission_seal::warn_unique(evaluation, &self.warnings, &s)) {
            self.warnings.push(s);
        }
    }

    /// The per-invocation private array holding a stage's register spills
    /// through the lane-addressed LDS forms when the stage has no LDS
    /// (vertex, pixel; `mem::ds`), made at its first use.
    pub fn spill_var(&mut self) -> Word {
        if let Some(v) = self.spill {
            return v;
        }
        let n = self.u(SPILL_SLOTS);
        let arr = self.b.type_array(self.t.u32, n);
        let pt = self.b.type_pointer(None, StorageClass::Private, arr);
        let v = self.global_var(pt, StorageClass::Private);
        self.spill = Some(v);
        v
    }

    /// Reads dword `idx` of the SGPR data buffer. In a batched compute translation (`T::sgpr_hoist`) each dword is read once, in the
    /// entry block, and later reads take its value.
    pub fn sgpr_data(&mut self, idx: u32) -> R<Word> {
        let Some(h) = self.sgpr_hoist.as_ref() else { return self.sgpr_data_read(idx) };
        if self.b.selected_function() != Some(h.func) {
            return self.sgpr_data_read(idx);
        }
        if let Some(&v) = h.at.get(&idx) {
            return Ok(v);
        }
        let (f, bi) = (h.func, emit::SGPR_LOAD_BLOCK.native_result(idx, &mut self.emission, |evaluation| emission_seal::sgpr_load_block(evaluation, self.b.selected_block()))?);
        let before = self.b.module_ref().functions[f].blocks[bi].instructions.len();
        let v = if self.sgpr_ub.is_some() { self.sgpr_data_split(idx)? } else { self.sgpr_data_read(idx)? };
        let moved = self.b.module_mut().functions[f].blocks[bi].instructions.split_off(before);
        self.attach_hoisted_reads(idx, v, moved)?;
        Ok(v)
    }

    fn attach_hoisted_reads(&mut self, idx: u32, v: Word, moved: Vec<rspirv::dr::Instruction>) -> R<()> {
        let h = emit::SGPR_HOIST_TABLE.native_result(idx, &mut self.emission, |evaluation| emission_seal::sgpr_hoist_table(evaluation, self.sgpr_hoist.as_mut()))?;
        h.loads.extend(moved);
        h.at.insert(idx, v);
        Ok(())
    }

    fn start_sgpr_hoist(&mut self, base: Word) -> R<()> {
        let func = emit::SGPR_HOIST_FUNCTION.native_result(0, &mut self.emission, |evaluation| emission_seal::sgpr_hoist_function(evaluation, self.b.selected_function()))?;
        self.sgpr_hoist = Some(SgprHoist { func, after: base, loads: Vec::new(), at: HashMap::default(), split: None, by_low: HashMap::default() });
        Ok(())
    }

    /// The reads of `sgpr_data` that were moved into the entry block, put there (after the instruction that makes the command's
    /// offset): called once the program's function is complete.
    fn place_sgpr_hoist(&mut self) -> R<()> {
        let Some(h) = self.sgpr_hoist.take() else { return Ok(()) };
        if h.loads.is_empty() {
            return Ok(());
        }
        let entry = self.b.module_mut().functions.get_mut(h.func).and_then(|f| f.blocks.first_mut());
        let entry = emit::SGPR_ENTRY_BLOCK.native_result(h.func as u32, &mut self.emission, |evaluation| emission_seal::sgpr_entry_block(evaluation, entry))?;
        let at = emit::SGPR_ENTRY_OFFSET.native_result(h.after, &mut self.emission, |evaluation| emission_seal::sgpr_entry_offset(evaluation, entry.instructions.iter().position(|i| i.result_id == Some(h.after))))?;
        entry.instructions.splice(at + 1..at + 1, h.loads);
        Ok(())
    }

    /// Dword `idx` of the command's data in the window (a uniform buffer of uvec4), through the command's offset split once (see
    /// [`SgprHoist::by_low`]): the read's own work is an add of a constant to the element (none when `idx < 4`), an access chain and a
    /// load, in place of the add of the offset, the shift and the mask each read made. Exact for every offset below 2^32 - 6 (the
    /// window holds 2^14 dwords: a read past it is out of range with either form).
    fn sgpr_data_split(&mut self, idx: u32) -> R<Word> {
        let pt = emit::SGPR_UNIFORM.native_result(idx, &mut self.emission, |evaluation| emission_seal::sgpr_uniform(evaluation, self.sgpr_ub))?;
        let base = emit::SGPR_SPLIT_OFFSET.native_result(idx, &mut self.emission, |evaluation| emission_seal::sgpr_split_offset(evaluation, self.sgpr_base))?;
        let u32t = self.t.u32;
        let (two, three) = (self.u(2), self.u(3));
        let (bq, br) = match self.sgpr_hoist.as_ref().and_then(|h| h.split) {
            Some(x) => x,
            None => {
                let bq = e(self.b.shift_right_logical(u32t, None, base, two))?;
                let br = e(self.b.bitwise_and(u32t, None, base, three))?;
                if let Some(h) = self.sgpr_hoist.as_mut() {
                    h.split = Some((bq, br));
                }
                (bq, br)
            }
        };
        let low = idx & 3;
        let (qd, r) = match self.sgpr_hoist.as_ref().and_then(|h| h.by_low.get(&low).copied()) {
            Some(x) => x,
            None if low == 0 => (bq, br),
            None => {
                let k = self.u(low);
                let t = e(self.b.i_add(u32t, None, br, k))?;
                let carry = e(self.b.shift_right_logical(u32t, None, t, two))?;
                let r = e(self.b.bitwise_and(u32t, None, t, three))?;
                let qd = e(self.b.i_add(u32t, None, bq, carry))?;
                (qd, r)
            }
        };
        if let Some(h) = self.sgpr_hoist.as_mut() {
            h.by_low.insert(low, (qd, r));
        }
        let q = if idx >> 2 == 0 {
            qd
        } else {
            let k = self.u(idx >> 2);
            e(self.b.i_add(u32t, None, qd, k))?
        };
        let z = self.u(0);
        let p = e(self.b.access_chain(pt, None, self.sgpr_data, [z, q, r]))?;
        e(self.b.load(u32t, None, p, None, []))
    }

    fn sgpr_data_read(&mut self, idx: u32) -> R<Word> {
        if let (Some(pt), false) = (self.sgpr_ub, self.spec.batched) {
            // A command's own uniform buffer (no command base): constant
            // element and component.
            let z = self.u(0);
            let q = self.u(idx / 4);
            let r = self.u(idx % 4);
            let p = e(self.b.access_chain(pt, None, self.sgpr_data, [z, q, r]))?;
            return e(self.b.load(self.t.u32, None, p, None, []));
        }
        let i = self.u(idx);
        let i = self.sgpr_index(i)?;
        self.sgpr_raw(i)
    }

    /// Reads dword `i` of the SGPR data binding itself (no command offset).
    pub fn sgpr_raw(&mut self, i: Word) -> R<Word> {
        if let Some(base) = self.sgpr_addr {
            // The fixed layout: dword `i` at `base + 4 * i`, a Vulkan physical storage buffer access (aligned to its 4 bytes).
            let (u64t, pu) = (self.t.u64, self.t.u32);
            let two = self.u(2);
            let i64_ = e(self.b.u_convert(u64t, None, i))?;
            let two64 = self.u64c(2);
            let _ = two;
            let off = e(self.b.shift_left_logical(u64t, None, i64_, two64))?;
            let a = e(self.b.i_add(u64t, None, base, off))?;
            let pt = self.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, pu);
            let p = e(self.b.convert_u_to_ptr(pt, None, a))?;
            return e(self.b.load(pu, None, p, Some(spirv::MemoryAccess::ALIGNED), [Operand::LiteralBit32(4)]));
        }
        let z = self.u(0);
        if let Some(pt) = self.sgpr_ub {
            let two = self.u(2);
            let three = self.u(3);
            let q = e(self.b.shift_right_logical(self.t.u32, None, i, two))?;
            let r = e(self.b.bitwise_and(self.t.u32, None, i, three))?;
            let p = e(self.b.access_chain(pt, None, self.sgpr_data, [z, q, r]))?;
            return e(self.b.load(self.t.u32, None, p, None, []));
        }
        let p = e(self.b.access_chain(self.t.sb_u32, None, self.sgpr_data, [z, i]))?;
        e(self.b.load(self.t.u32, None, p, None, []))
    }

    /// The SGPR data binding's index of dword `i` of the command's data:
    /// offset by the command's base with `Spec::sgpr_pc`.
    pub fn sgpr_index(&mut self, i: Word) -> R<Word> {
        if self.spec.sgpr_pc.is_none() && !self.spec.batched {
            return Ok(i);
        }
        let base = emit::SGPR_INDEX_OFFSET.native_result(0, &mut self.emission, |evaluation| emission_seal::sgpr_index_offset(evaluation, self.sgpr_base))?;
        e(self.b.i_add(self.t.u32, None, base, i))
    }

    /// The program's address (low, high dword) from the SGPR data.
    pub fn code_base(&mut self) -> R<(Word, Word)> {
        let i = self.code_base_at;
        Ok((self.sgpr_data(i)?, self.sgpr_data(i + 1)?))
    }

    /// Dword `k` of resource `r`'s info block (0 bias, 1 stride, 2 num_records).
    pub fn res_info(&mut self, r: usize, k: u32) -> R<Word> {
        let idx = self.res_info + RES_INFO_DWORDS * r as u32 + k;
        self.sgpr_data(idx)
    }

    /// Dword `k` of resource `r`'s address entry (`Spec::addresses`: 0, 1
    /// the address of its bound range, 2 the range's size in bytes).
    pub fn addr_info(&mut self, r: usize, k: u32) -> R<Word> {
        let idx = self.addr_info_at + ADDR_HEADER_DWORDS + ADDR_INFO_DWORDS * r as u32 + k;
        self.sgpr_data(idx)
    }

    /// Dword `k` of the address block's header (0, 1: the zero page).
    pub fn addr_header(&mut self, k: u32) -> R<Word> {
        let idx = self.addr_info_at + k;
        self.sgpr_data(idx)
    }

    /// Creates a module-scope OpVariable (never inside the current block).
    pub fn global_var(&mut self, ptr_ty: Word, sc: StorageClass) -> Word {
        let id = self.b.id();
        let inst = rspirv::dr::Instruction::new(spirv::Op::Variable, Some(ptr_ty), Some(id), vec![Operand::StorageClass(sc)]);
        self.b.module_mut().types_global_values.push(inst);
        id
    }

    /// The sampler of resource `i` for instructions with (`compare`) or without depth comparison, loaded.
    pub fn sampler_value(&mut self, i: usize, compare: bool) -> R<Word> {
        if !self.spec.bindless {
            let svar = self.sampler_var(i, compare)?;
            return e(self.b.load(self.sampler_ty, None, svar, None, []));
        }
        let var = self.bindless_sampler_array(i, compare)?;
        let at = bind_info_offset(self.plan) + BIND_INFO_DWORDS * i as u32 + compare as u32;
        let p = self.bindless_element(var, self.sampler_ty, at)?;
        e(self.b.load(self.sampler_ty, None, p, None, []))
    }

    /// The bindless array of samplers, with sampler resource `i` (plain or `compare`) recorded as a binding of the program.
    pub fn bindless_sampler_array(&mut self, i: usize, compare: bool) -> R<Word> {
        if !emit::SAMPLER_FIXED.native_guard(i as u32, &mut self.emission, |evaluation| emission_seal::sampler_fixed(evaluation, &self.sampler_res, i)) {
            return Err(format!("resource {i} is not a sampler"));
        }
        let var = match self.sampler_array {
            Some(v) => v,
            None => {
                let v = self.bindless_array(self.sampler_ty, BINDLESS_SAMPLERS);
                self.sampler_array = Some(v);
                v
            }
        };
        let known = if compare { &mut self.compare_sampler_vars } else { &mut self.samplers };
        if !known.contains_key(&i) {
            known.insert(i, var);
            self.bindings.push(Binding { binding: BINDLESS_SAMPLERS, kind: if compare { BindingKind::CompareSampler(i) } else { BindingKind::Sampler(i) } });
        }
        Ok(var)
    }

    /// The variable of sampler resource `i` for instructions with (`compare`)
    /// or without depth comparison, declared and bound at its first use.
    fn sampler_var(&mut self, i: usize, compare: bool) -> R<Word> {
        let known = if compare { self.compare_sampler_vars.get(&i) } else { self.samplers.get(&i) };
        if let Some(&v) = known {
            return Ok(v);
        }
        if !emit::SAMPLER_PUSH.native_guard(i as u32, &mut self.emission, |evaluation| emission_seal::sampler_push(evaluation, &self.sampler_res, i)) {
            return Err(format!("resource {i} is not a sampler"));
        }
        let pt = self.b.type_pointer(None, StorageClass::UniformConstant, self.sampler_ty);
        let v = self.global_var(pt, StorageClass::UniformConstant);
        let bnd = self.alloc_binding(if compare { BindingKind::CompareSampler(i) } else { BindingKind::Sampler(i) });
        self.decorate_binding(v, bnd);
        if compare {
            self.compare_sampler_vars.insert(i, v);
        } else {
            self.samplers.insert(i, v);
        }
        Ok(v)
    }

    fn alloc_binding(&mut self, kind: BindingKind) -> u32 {
        let n = self.spec.binding_base + self.next_binding;
        self.next_binding += 1;
        self.bindings.push(Binding { binding: n, kind });
        n
    }

    fn decorate_binding(&mut self, var: Word, binding: u32) {
        let set = if self.spec.bindless { PUSH_SET } else { 0 };
        self.b.decorate(var, Decoration::DescriptorSet, [Operand::LiteralBit32(set)]);
        self.b.decorate(var, Decoration::Binding, [Operand::LiteralBit32(binding)]);
    }

    /// A variable of the bindless table: a runtime array of `elem` at `binding` of the bindless set, declared with the
    /// extension and capability runtime descriptor arrays need. The caller lists the binding in the output with the
    /// resource's kind; it is no descriptor of the program's own set.
    fn bindless_array(&mut self, elem: Word, binding: u32) -> Word {
        self.b.extension("SPV_EXT_descriptor_indexing");
        self.b.capability(Capability::RuntimeDescriptorArray);
        let arr = self.b.type_runtime_array(elem);
        let pt = self.b.type_pointer(None, StorageClass::UniformConstant, arr);
        let v = self.global_var(pt, StorageClass::UniformConstant);
        self.b.decorate(v, Decoration::DescriptorSet, [Operand::LiteralBit32(BINDLESS_SET)]);
        self.b.decorate(v, Decoration::Binding, [Operand::LiteralBit32(binding)]);
        v
    }

    /// The element of a bindless array at the index dword `at` of the SGPR data holds: its pointer type, the
    /// access chain. The index is the same for every invocation of a command, except in a batched translation (many
    /// commands in one dispatch), where it is non-uniform.
    pub(crate) fn bindless_element(&mut self, var: Word, elem: Word, at: u32) -> R<Word> {
        let idx = self.sgpr_data(at)?;
        self.bindless_element_at_index(var, elem, idx)
    }

    /// As above, with the descriptor index already read before choosing a typed array.
    fn bindless_element_at_index(&mut self, var: Word, elem: Word, idx: Word) -> R<Word> {
        let pt = self.b.type_pointer(None, StorageClass::UniformConstant, elem);
        let p = e(self.b.access_chain(pt, None, var, [idx]))?;
        if self.spec.batched {
            self.b.extension("SPV_EXT_descriptor_indexing");
            self.b.capability(Capability::ShaderNonUniform);
            self.b.capability(Capability::SampledImageArrayNonUniformIndexing);
            self.b.capability(Capability::StorageImageArrayNonUniformIndexing);
            self.b.decorate(p, Decoration::NonUniform, []);
        }
        Ok(p)
    }

    /// Uniform buffer `struct { uvec4 data[n]; }` variable holding `dwords`
    /// (`Spec::sgpr_ubo`; std140: 16-byte array stride). Its array and
    /// struct types are its own (layout decorations on shared types would
    /// reach other uses).
    fn sgpr_ubo_var(&mut self, dwords: u32) -> Word {
        let n = self.u(dwords.div_ceil(4).max(1));
        let arr = self.b.id();
        self.b.type_array_id(Some(arr), self.t.v4u, n);
        self.b.decorate(arr, Decoration::ArrayStride, [Operand::LiteralBit32(16)]);
        let st = self.b.id();
        self.b.type_struct_id(Some(st), [arr]);
        self.b.decorate(st, Decoration::Block, []);
        self.b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
        let pt = self.b.type_pointer(None, StorageClass::Uniform, st);
        self.global_var(pt, StorageClass::Uniform)
    }

    /// Storage buffer `struct { uint data[]; }` variable.
    fn sb_var(&mut self) -> Word {
        // rspirv deduplicates identical types: create and decorate the block type once.
        let st = match self.sb_struct {
            Some(s) => s,
            None => {
                let rta = self.b.type_runtime_array(self.t.u32);
                self.b.decorate(rta, Decoration::ArrayStride, [Operand::LiteralBit32(4)]);
                let st = self.b.type_struct([rta]);
                self.b.decorate(st, Decoration::Block, []);
                self.b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
                self.sb_struct = Some(st);
                st
            }
        };
        let pt = self.b.type_pointer(None, StorageClass::StorageBuffer, st);
        self.global_var(pt, StorageClass::StorageBuffer)
    }

    /// `struct { uvecN data[]; }` view (N = 2 or 4) of the binding of raw
    /// buffer variable `var`, for aligned 8/16-byte accesses.
    pub fn vec_view(&mut self, var: Word, n: u32) -> Option<Word> {
        if let Some(&v) = self.buffer_views.get(&(var, n)) {
            return Some(v);
        }
        let binding = *self.buffer_binding.get(&var)?;
        let st = match self.view_structs.get(&n) {
            Some(&s) => s,
            None => {
                let vt = if n == 2 { self.t.v2u } else { self.t.v4u };
                let rta = self.b.type_runtime_array(vt);
                self.b.decorate(rta, Decoration::ArrayStride, [Operand::LiteralBit32(4 * n)]);
                let st = self.b.type_struct([rta]);
                self.b.decorate(st, Decoration::Block, []);
                self.b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
                self.view_structs.insert(n, st);
                st
            }
        };
        let pt = self.b.type_pointer(None, StorageClass::StorageBuffer, st);
        let v = self.global_var(pt, StorageClass::StorageBuffer);
        self.decorate_binding(v, binding);
        self.b.decorate(v, Decoration::Aliased, []);
        self.buffer_views.insert((var, n), v);
        Some(v)
    }

    /// This invocation's index in its subgroup (for cross-lane operations).
    pub fn subgroup_lane(&mut self) -> R<Word> {
        self.b.capability(Capability::GroupNonUniform);
        let var = match self.sg_lane_var {
            Some(v) => v,
            None => {
                let v = self.input(self.t.u32, Some(BuiltIn::SubgroupLocalInvocationId), None);
                if self.spec.stage == Stage::Fragment {
                    self.b.decorate(v, Decoration::Flat, []);
                }
                self.sg_lane_var = Some(v);
                v
            }
        };
        e(self.b.load(self.t.u32, None, var, None, []))
    }

    /// Source numbering for a row or quad exchange.
    fn exchange_lane(&mut self) -> R<Word> {
        if self.frame == SgFrame::Workgroup {
            self.lane_id.ok_or_else(|| "workgroup_lane_phase_unproven".into())
        } else {
            self.subgroup_lane()
        }
    }

    /// Whether the module so far uses any subgroup operation or the subgroup built-ins (capability GroupNonUniform and
    /// its group operation families).
    fn uses_subgroup_ops(&self) -> bool {
        self.b.module_ref().capabilities.iter().any(|c| matches!(c.operands.first(), Some(Operand::Capability(cap)) if format!("{cap:?}").starts_with("GroupNonUniform")))
    }

    /// Hardware lane index of this invocation within its wave.
    pub fn lane(&mut self) -> R<Word> {
        match self.lane_id {
            Some(l) => Ok(l),
            // A wide subgroup holds the guest wave as a window of it: the guest lane is the lane in the window (`sgframe`).
            None => match self.guest_window() {
                Some(k) => self.window_lane(k),
                None => {
                    let pc = self.cur_pc;
                    self.frame_site(pc, "a guest lane number");
                    self.subgroup_lane()
                }
            },
        }
    }

    /// A lane exchange by subgroup shuffle (DPP, permlane) at `ins`. It reads the values of the other invocations of the
    /// subgroup, which are the wave's other lanes only where every invocation executes it together (a block
    /// [`crate::uniform`] calls uniform): in a block some invocations skipped, their lanes read 0 where the hardware reads
    /// their registers. Reported for compute (a warning is a refusal in the native store).
    pub fn exchange_site(&mut self, ins: &Inst, what: &str) {
        self.frame_site(ins.pc, what);
        if self.spec.stage.is_group() && !emit::LANE_EXCHANGE.native_guard(ins.pc, &mut self.emission, |evaluation| emission_seal::lane_exchange(evaluation, &self.uniformity, ins.pc)) {
            self.warn(format!("{:#x}: {what} in divergent code reads lanes that may not be executing it", ins.pc));
        }
    }

    /// Value of `v` in subgroup lane `src` (subgroup shuffle).
    /// Value of `v` in subgroup lane `src` and whether that invocation is
    /// executing here. Invocations that diverged away read as 0 (shuffles
    /// from them are undefined), like hardware lanes outside EXEC under
    /// whole-wave mode.
    pub fn lane_fetch(&mut self, v: Word, src: Word) -> R<(Word, Word)> {
        if self.frame == SgFrame::Workgroup {
            return self.workgroup_lane_fetch(v, src, false);
        }
        self.b.capability(Capability::GroupNonUniformShuffle);
        self.b.capability(Capability::GroupNonUniformBallot);
        let sg = self.u(spirv::Scope::Subgroup as u32);
        let exists = self.work_item.unwrap_or_else(|| self.bool_c(true));
        let ballot = e(self.b.group_non_uniform_ballot(self.t.v4u, None, sg, exists))?;
        let live = e(self.b.group_non_uniform_ballot_bit_extract(self.t.bool_, None, sg, ballot, src))?;
        let x = e(self.b.group_non_uniform_shuffle(self.t.u32, None, sg, v, src))?;
        let z = self.u(0);
        let x = e(self.b.select(self.t.u32, None, live, x, z))?;
        Ok((x, live))
    }

    /// Lane fetch that also requires the source lane's EXEC bit.
    pub fn lane_fetch_active(&mut self, v: Word, src: Word) -> R<(Word, Word)> {
        if self.frame == SgFrame::Workgroup {
            return self.workgroup_lane_fetch(v, src, true);
        }
        let u = self.t.u32;
        let (x, live) = self.lane_fetch(v, src)?;
        let act = self.active()?;
        let one = self.u(1);
        let z = self.u(0);
        let exb = e(self.b.select(u, None, act, one, z))?;
        let (sex, _) = self.lane_fetch(exb, src)?;
        let act = e(self.b.i_not_equal(self.t.bool_, None, sex, z))?;
        let ok_ = e(self.b.logical_and(self.t.bool_, None, live, act))?;
        let x = e(self.b.select(u, None, ok_, x, z))?;
        Ok((x, ok_))
    }

    /// Value of `v` in hardware lane `lane` of this invocation's wave. Wave32
    /// waves are subgroups. Wave64 compute code in uniform blocks (see
    /// [`crate::uniform`]) exchanges values through workgroup memory between
    /// barriers; elsewhere wave64 reads stay within the 32-lane subgroup
    /// (reported).
    ///
    /// A lane of the group's last wave that has no work-item (a group that is not a whole number of waves) has no register value the
    /// ISA gives (section 12.12, V_READLANE_B32 reads "VMEM[S0_ADDR][lane]" and "Ignores exec mask"; section 3.12.1, Table 6: only the
    /// work-items the EXEC valid mask names exist). A read of one by a lane select the code does not fix (an SGPR) returns 0, the value
    /// a source lane that is off reads with FI 0 (section 6.9, DPP), and the exchange's workgroup array is sized for the whole last wave.
    /// Cost: where the group is not a whole number of waves and the lane is not an inline constant, one and, one add, one compare and
    /// one select per read; none otherwise.
    pub fn wave_read(&mut self, ins: &Inst, v: Word, lane: Word) -> R<Word> {
        if self.frame == SgFrame::Workgroup {
            return self.workgroup_lane_read(ins, v, lane);
        }
        let r = self.wave_read_lane(ins, v, lane)?;
        let threads: u32 = self.spec.cs_local_size.iter().map(|&x| x.max(1)).product();
        let wave: u32 = if self.spec.wave64 { 64 } else { 32 };
        let Some(li) = self.local_index else { return Ok(r) };
        if !self.spec.stage.is_group() || self.sg_waves || threads % wave == 0 || ins.const_lane_op().is_some() {
            return Ok(r);
        }
        let u = self.t.u32;
        let km = self.u(wave - 1);
        let sel = e(self.b.bitwise_and(u, None, lane, km))?;
        let kb = self.u(!(wave - 1));
        let base = e(self.b.bitwise_and(u, None, li, kb))?;
        let src = e(self.b.i_add(u, None, base, sel))?;
        let kt = self.u(threads);
        let exists = e(self.b.u_less_than(self.t.bool_, None, src, kt))?;
        let z = self.u(0);
        e(self.b.select(u, None, exists, r, z))
    }

    fn wave_read_lane(&mut self, ins: &Inst, v: Word, lane: Word) -> R<Word> {
        let u = self.t.u32;
        self.frame_site(ins.pc, "a lane read");
        // A wide subgroup holds the whole guest wave as a window (`sgframe`): lane S1 % wave size of this invocation's window, one
        // shuffle, in divergent code too (a lane that is not executing reads 0, `lane_fetch`).
        if let (Some(k), false) = (self.guest_window(), self.sg_waves) {
            let km = self.u(k - 1);
            let l = e(self.b.bitwise_and(u, None, lane, km))?;
            let src = self.in_window(k, l)?;
            return Ok(self.lane_fetch(v, src)?.0);
        }
        let exchange = !self.sg_waves && self.spec.wave64 && self.spec.stage.is_group() && self.uniformity.is_uniform(ins.pc) && self.local_index.is_some();
        if exchange {
            self.lds_state = 0;
        }
        if !exchange {
            return wlane::unexchanged_read(self, ins, v, lane);
        }
        let li = self.local_index.unwrap();
        let xchg = match self.xchg {
            Some(x) => x,
            None => {
                // Every lane of every wave of the group, the last wave's absent lanes included (a read of one is masked in `wave_read`).
                let n = self.spec.cs_local_size.iter().map(|&x| x.max(1)).product::<u32>().next_multiple_of(64);
                let len = self.u(n);
                let arr = self.b.type_array(u, len);
                let pt = self.b.type_pointer(None, StorageClass::Workgroup, arr);
                let x = self.global_var(pt, StorageClass::Workgroup);
                self.xchg = Some(x);
                x
            }
        };
        let p_wg = self.b.type_pointer(None, StorageClass::Workgroup, u);
        let wg = self.u(spirv::Scope::Workgroup as u32);
        let sem = self.u((spirv::MemorySemantics::ACQUIRE_RELEASE | spirv::MemorySemantics::WORKGROUP_MEMORY).bits());
        ok(self.b.control_barrier(wg, wg, sem))?;
        let mine = e(self.b.access_chain(p_wg, None, xchg, [li]))?;
        ok(self.b.store(mine, v, None, []))?;
        ok(self.b.control_barrier(wg, wg, sem))?;
        let m = self.u(!63);
        let base = e(self.b.bitwise_and(u, None, li, m))?;
        let k63 = self.u(63);
        let l = e(self.b.bitwise_and(u, None, lane, k63))?;
        let idx = e(self.b.i_add(u, None, base, l))?;
        let src = e(self.b.access_chain(p_wg, None, xchg, [idx]))?;
        e(self.b.load(u, None, src, None, []))
    }

    /// v_readfirstlane: the value of `v` in the first active lane of this
    /// invocation's wave (lane 0 when EXEC is empty), the same in every lane.
    /// Exact within a subgroup; wave64 compute code in uniform blocks
    /// combines the two 32-lane halves through workgroup memory; elsewhere a
    /// wave64 read stays within the 32-lane subgroup (reported).
    pub fn wave_read_first(&mut self, ins: &Inst, v: Word) -> R<Word> {
        if self.frame == SgFrame::Workgroup {
            self.first_lane.push((ins.pc, FirstLane::Exchange));
            return self.workgroup_first_lane_read(ins, v);
        }
        // A group of one thread (`Spec::lane_identity`): its wave has the one lane, lane 0, which is this invocation whatever
        // its EXEC bit is ("Lane# = 0 if exec is zero", guide 12.8), so the value is its own. No subgroup operation: Vulkan does not
        // say which SubgroupLocalInvocationId a lone invocation has.
        if self.spec.lane_identity && self.spec.stage == Stage::Compute && !self.sg_waves && self.pad_threads == 0 && self.spec.cs_local_size.iter().all(|&x| x.max(1) == 1) {
            self.first_lane.push((ins.pc, FirstLane::OneSubgroup));
            return Ok(v);
        }
        let u = self.t.u32;
        let bt = self.t.bool_;
        self.frame_site(ins.pc, "a first-lane read");
        self.b.capability(Capability::GroupNonUniformBallot);
        let sg = self.u(spirv::Scope::Subgroup as u32);
        let one = self.u(1);
        let z = self.u(0);
        let act = self.active()?;
        let ballot = e(self.b.group_non_uniform_ballot(self.t.v4u, None, sg, act))?;
        // A wide subgroup holds the whole guest wave as a window (`sgframe`): the first active lane of the window's ballot word or
        // words (lane 0 of the window when none), read by one shuffle. Exact for every EXEC and group size.
        if let (Some(k), false) = (self.guest_window(), self.sg_waves) {
            let (lo, hi) = self.window_mask(ballot, k)?;
            let find = |tr: &mut Self, w: Word| -> R<Word> {
                let l = tr.glsl1(tr.t.i32, spirv::GlslStd450Op::FindILsb, w)?;
                tr.to_u(l)
            };
            let any_lo = e(self.b.i_not_equal(bt, None, lo, z))?;
            let lsb_lo = find(self, lo)?;
            let in_window = if k == 32 {
                e(self.b.select(u, None, any_lo, lsb_lo, z))?
            } else {
                let any_hi = e(self.b.i_not_equal(bt, None, hi, z))?;
                let lsb_hi = find(self, hi)?;
                let k32 = self.u(32);
                let lsb_hi = e(self.b.i_add(u, None, lsb_hi, k32))?;
                let upper = e(self.b.select(u, None, any_hi, lsb_hi, z))?;
                e(self.b.select(u, None, any_lo, lsb_lo, upper))?
            };
            let first = self.in_window(k, in_window)?;
            let (val, _) = self.lane_fetch(v, first)?;
            self.first_lane.push((ins.pc, FirstLane::OneSubgroup));
            return Ok(val);
        }
        if self.sg_waves {
            // Subgroup waves: the subgroup's first active invocation.
            self.b.capability(Capability::GroupNonUniformVote);
            let any = e(self.b.group_non_uniform_any(bt, None, sg, act))?;
            let lsb = e(self.b.group_non_uniform_ballot_find_lsb(u, None, sg, ballot))?;
            let first = e(self.b.select(u, None, any, lsb, z))?;
            self.first_lane.push((ins.pc, FirstLane::SubgroupWaves));
            return Ok(self.lane_fetch(v, first)?.0);
        }
        let bits = e(self.b.composite_extract(u, None, ballot, [0]))?;
        let any = e(self.b.i_not_equal(bt, None, bits, z))?;
        let lsb = self.glsl1(self.t.i32, spirv::GlslStd450Op::FindILsb, bits)?;
        let lsb = self.to_u(lsb)?;
        let first = e(self.b.select(u, None, any, lsb, z))?;
        let (val, _) = self.lane_fetch(v, first)?;
        let threads: u32 = self.spec.cs_local_size.iter().map(|&x| x.max(1)).product();
        let compute = self.spec.stage.is_group();
        if !self.spec.wave64 || (compute && threads <= 32) {
            self.first_lane.push((ins.pc, FirstLane::OneSubgroup));
            return Ok(val);
        }
        let exchange = compute && self.uniformity.is_uniform(ins.pc) && self.local_index.is_some();
        if !emit::FIRST_LANE.native_guard(ins.pc, &mut self.emission, |evaluation| emission_seal::first_lane(evaluation, exchange, self.frame)) {
            self.warn(wlane::first_lane_warning(self.subgroup_lanes, ins.pc));
        }
        if !exchange {
            self.first_lane.push((ins.pc, FirstLane::SubgroupOnly));
            return Ok(val);
        }
        self.first_lane.push((ins.pc, FirstLane::Exchange));
        // Each lane publishes its half's candidate and whether that half has
        // an active lane; the wave takes the lower half's unless it has none.
        self.lds_state = 0;
        let li = self.local_index.unwrap();
        let n = threads.next_multiple_of(64);
        let xf = match self.xchg_first {
            Some(x) => x,
            None => {
                let len = self.u(2 * n);
                let arr = self.b.type_array(u, len);
                let pt = self.b.type_pointer(None, StorageClass::Workgroup, arr);
                let x = self.global_var(pt, StorageClass::Workgroup);
                self.xchg_first = Some(x);
                x
            }
        };
        let p_wg = self.b.type_pointer(None, StorageClass::Workgroup, u);
        let wg = self.u(spirv::Scope::Workgroup as u32);
        let sem = self.u((spirv::MemorySemantics::ACQUIRE_RELEASE | spirv::MemorySemantics::WORKGROUP_MEMORY).bits());
        let kn = self.u(n);
        ok(self.b.control_barrier(wg, wg, sem))?;
        let p = e(self.b.access_chain(p_wg, None, xf, [li]))?;
        ok(self.b.store(p, val, None, []))?;
        let anyu = e(self.b.select(u, None, any, one, z))?;
        let i = e(self.b.i_add(u, None, kn, li))?;
        let p = e(self.b.access_chain(p_wg, None, xf, [i]))?;
        ok(self.b.store(p, anyu, None, []))?;
        ok(self.b.control_barrier(wg, wg, sem))?;
        let m = self.u(!63);
        let base = e(self.b.bitwise_and(u, None, li, m))?;
        let k32 = self.u(32);
        let upper = e(self.b.i_add(u, None, base, k32))?;
        let load = |tr: &mut Self, idx: Word| -> R<Word> {
            let p = e(tr.b.access_chain(p_wg, None, xf, [idx]))?;
            e(tr.b.load(u, None, p, None, []))
        };
        let lower_val = load(self, base)?;
        let upper_val = load(self, upper)?;
        let i = e(self.b.i_add(u, None, kn, base))?;
        let lower_any = load(self, i)?;
        let i = e(self.b.i_add(u, None, kn, upper))?;
        let upper_any = load(self, i)?;
        // Lanes past the end of a partial last wave do not exist.
        let kt = self.u(threads);
        let exists = e(self.b.u_less_than(bt, None, upper, kt))?;
        let lower_none = e(self.b.i_equal(bt, None, lower_any, z))?;
        let upper_some = e(self.b.i_not_equal(bt, None, upper_any, z))?;
        let use_upper = e(self.b.logical_and(bt, None, lower_none, upper_some))?;
        let use_upper = e(self.b.logical_and(bt, None, use_upper, exists))?;
        e(self.b.select(u, None, use_upper, upper_val, lower_val))
    }

    fn input(&mut self, ty: Word, builtin: Option<BuiltIn>, location: Option<u32>) -> Word {
        let pt = self.b.type_pointer(None, StorageClass::Input, ty);
        let v = self.global_var(pt, StorageClass::Input);
        if let Some(bi) = builtin {
            self.b.decorate(v, Decoration::BuiltIn, [Operand::BuiltIn(bi)]);
        }
        if let Some(l) = location {
            self.b.decorate(v, Decoration::Location, [Operand::LiteralBit32(l)]);
            if l < 32 {
                self.in_locs |= 1 << l;
            }
        }
        self.interface.push(v);
        v
    }

    /// The pointer a lane stores its per-primitive attribute through (`semantic::PRIMITIVE_PARAM`): the mesh form only (`meshgs::output_primitive`); another
    /// stage has no per-primitive output and the caller refuses by name before asking.
    fn output_primitive(&mut self, ty: Word, location: u32) -> Word {
        meshgs::output_primitive(self, ty, location)
    }

    fn output(&mut self, ty: Word, builtin: Option<BuiltIn>, location: Option<u32>) -> Word {
        if matches!(self.spec.stage, Stage::MeshGs(_)) {
            return meshgs::output(self, ty, builtin, location);
        }
        let pt = self.b.type_pointer(None, StorageClass::Output, ty);
        let v = self.global_var(pt, StorageClass::Output);
        if let Some(bi) = builtin {
            self.b.decorate(v, Decoration::BuiltIn, [Operand::BuiltIn(bi)]);
        }
        if let Some(l) = location {
            self.b.decorate(v, Decoration::Location, [Operand::LiteralBit32(l)]);
        }
        self.interface.push(v);
        v
    }

    /// Data VGPR of a store; a compute probe replaces it (see `Spec::probe`).
    pub fn store_vreg(&mut self, idx: u32) -> R<Word> {
        match (self.spec.stage, self.probe_var) {
            (Stage::Compute, Some(pv)) => e(self.b.load(self.t.u32, None, pv, None, [])),
            _ => self.vreg(idx),
        }
    }

    /// Workgroup barrier ordering workgroup memory (uniform blocks only).
    pub fn workgroup_barrier(&mut self) -> R<()> {
        let wg = self.u(spirv::Scope::Workgroup as u32);
        let sem = self.u((spirv::MemorySemantics::ACQUIRE_RELEASE | spirv::MemorySemantics::WORKGROUP_MEMORY).bits());
        ok(self.b.control_barrier(wg, wg, sem))?;
        self.lds_state = 0;
        Ok(())
    }

    /// Orders an LDS access after other lanes' earlier accesses, as lockstep
    /// hardware lanes are: a barrier before a read that follows writes, or a
    /// write that follows any access, since the last barrier.
    pub fn lds_order(&mut self, pc: u32, write: bool) -> R<()> {
        if !self.spec.stage.is_group() {
            return Ok(());
        }
        if !emit::LDS_ORDER.native_guard(pc, &mut self.emission, |evaluation| emission_seal::lds_order(evaluation, &self.uniformity, pc)) {
            self.warn(format!("{pc:#x}: LDS access in divergent code is not ordered across lanes"));
            return Ok(());
        }
        let need = if write { self.lds_state != 0 } else { self.lds_state & 2 != 0 };
        if need {
            self.workgroup_barrier()?;
        }
        self.lds_state |= if write { 2 } else { 1 };
        Ok(())
    }

    /// Ballot of a per-lane condition over the workgroup (lockstep mode: the
    /// workgroup is one wave): (lo, hi) lane masks. Each subgroup ORs its
    /// lanes' bits of either half and one of its invocations adds them to a
    /// slot. Three rotating slots of workgroup memory need one barrier per
    /// ballot: a slot is cleared (by lane 0) after the barrier of the ballot
    /// following its use, when every lane has read it, and reused after the
    /// next barrier.
    pub fn wave_ballot(&mut self, c: Word) -> R<(Word, Word)> {
        let (vote, ctr, li) = emit::WAVE_BALLOT.native_result(0, &mut self.emission, |evaluation| emission_seal::wave_ballot(evaluation, self.vote.zip(self.vote_ctr).zip(self.local_index).map(|((vote, ctr), li)| (vote, ctr, li))))?;
        let u = self.t.u32;
        let k = e(self.b.load(u, None, ctr, None, []))?;
        let one = self.u(1);
        let two = self.u(2);
        let three = self.u(3);
        let kn = e(self.b.i_add(u, None, k, one))?;
        let kn = e(self.b.u_mod(u, None, kn, three))?;
        ok(self.b.store(ctr, kn, None, []))?;
        let base = e(self.b.i_mul(u, None, k, two))?;
        let k31 = self.u(31);
        let pos = e(self.b.bitwise_and(u, None, li, k31))?;
        let bit = e(self.b.shift_left_logical(u, None, one, pos))?;
        let z = self.u(0);
        let mut parts = None;
        if self.subgroup_aggregation {
            parts = Some(e(self.b.select(u, None, c, bit, z))?);
        }
        let k32 = self.u(32);
        let lower = e(self.b.u_less_than(self.t.bool_, None, li, k32))?;
        let p_wg = if let Some(mine) = parts {
            let lo_part = e(self.b.select(u, None, lower, mine, z))?;
            let hi_part = e(self.b.select(u, None, lower, z, mine))?;
            self.b.capability(Capability::GroupNonUniform);
            self.b.capability(Capability::GroupNonUniformArithmetic);
            let sg = self.u(spirv::Scope::Subgroup as u32);
            let lo_sum = e(self.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::Reduce, lo_part, None))?;
            let hi_sum = e(self.b.group_non_uniform_bitwise_or(u, None, sg, spirv::GroupOperation::Reduce, hi_part, None))?;
            let elected = e(self.b.group_non_uniform_elect(self.t.bool_, None, sg))?;
            let p_wg = self.b.type_pointer(None, StorageClass::Workgroup, u);
            self.guarded(elected, &mut |tr| {
                let scope = tr.u(spirv::Scope::Workgroup as u32);
                let sem = tr.u(0);
                let p = e(tr.b.access_chain(p_wg, None, vote, [base]))?;
                e(tr.b.atomic_or(u, None, p, scope, sem, lo_sum))?;
                let base1 = e(tr.b.i_add(u, None, base, one))?;
                let p = e(tr.b.access_chain(p_wg, None, vote, [base1]))?;
                e(tr.b.atomic_or(u, None, p, scope, sem, hi_sum))?;
                Ok(())
            })?;
            p_wg
        } else {
            let p_wg = self.b.type_pointer(None, StorageClass::Workgroup, u);
            self.guarded(c, &mut |tr| {
                let scope = tr.u(spirv::Scope::Workgroup as u32);
                let upper = e(tr.b.i_add(u, None, base, one))?;
                let word = e(tr.b.select(u, None, lower, base, upper))?;
                let p = e(tr.b.access_chain(p_wg, None, vote, [word]))?;
                e(tr.b.atomic_or(u, None, p, scope, z, bit))?;
                Ok(())
            })?;
            p_wg
        };
        self.workgroup_barrier()?;
        let p = e(self.b.access_chain(p_wg, None, vote, [base]))?;
        let lo = e(self.b.load(u, None, p, None, []))?;
        let base1 = e(self.b.i_add(u, None, base, one))?;
        let p = e(self.b.access_chain(p_wg, None, vote, [base1]))?;
        let hi = e(self.b.load(u, None, p, None, []))?;
        let old = e(self.b.i_add(u, None, k, two))?;
        let old = e(self.b.u_mod(u, None, old, three))?;
        let old = e(self.b.i_mul(u, None, old, two))?;
        let first = e(self.b.i_equal(self.t.bool_, None, li, z))?;
        self.guarded(first, &mut |tr| {
            let p = e(tr.b.access_chain(p_wg, None, vote, [old]))?;
            ok(tr.b.store(p, z, None, []))?;
            let old1 = e(tr.b.i_add(u, None, old, one))?;
            let p = e(tr.b.access_chain(p_wg, None, vote, [old1]))?;
            ok(tr.b.store(p, z, None, []))
        })?;
        Ok((lo, hi))
    }

    /// Whether any invocation of the workgroup has `c` (lockstep mode; the
    /// slot protocol of `wave_ballot` with one dword).
    pub fn wave_any(&mut self, c: Word) -> R<Word> {
        let (vote, ctr, li) = emit::WAVE_ANY.native_result(0, &mut self.emission, |evaluation| emission_seal::wave_any(evaluation, self.vote.zip(self.vote_ctr).zip(self.local_index).map(|((vote, ctr), li)| (vote, ctr, li))))?;
        let u = self.t.u32;
        let k = e(self.b.load(u, None, ctr, None, []))?;
        let one = self.u(1);
        let two = self.u(2);
        let three = self.u(3);
        let kn = e(self.b.i_add(u, None, k, one))?;
        let kn = e(self.b.u_mod(u, None, kn, three))?;
        ok(self.b.store(ctr, kn, None, []))?;
        let idx = e(self.b.i_mul(u, None, k, two))?;
        let p_wg = self.b.type_pointer(None, StorageClass::Workgroup, u);
        self.guarded(c, &mut |tr| {
            let p = e(tr.b.access_chain(p_wg, None, vote, [idx]))?;
            let scope = tr.u(spirv::Scope::Workgroup as u32);
            let sem = tr.u(0);
            e(tr.b.atomic_or(u, None, p, scope, sem, one))?;
            Ok(())
        })?;
        self.workgroup_barrier()?;
        let p = e(self.b.access_chain(p_wg, None, vote, [idx]))?;
        let x = e(self.b.load(u, None, p, None, []))?;
        let old = e(self.b.i_add(u, None, k, two))?;
        let old = e(self.b.u_mod(u, None, old, three))?;
        let old = e(self.b.i_mul(u, None, old, two))?;
        let z = self.u(0);
        let first = e(self.b.i_equal(self.t.bool_, None, li, z))?;
        self.guarded(first, &mut |tr| {
            let p = e(tr.b.access_chain(p_wg, None, vote, [old]))?;
            ok(tr.b.store(p, z, None, []))
        })?;
        e(self.b.i_not_equal(self.t.bool_, None, x, z))
    }

    /// Whether `c` holds in every active invocation of the subgroup.
    pub fn subgroup_all(&mut self, c: Word) -> R<Word> {
        self.b.capability(Capability::GroupNonUniformVote);
        let sg = self.u(spirv::Scope::Subgroup as u32);
        e(self.b.group_non_uniform_all(self.t.bool_, None, sg, c))
    }

    /// Emits `f` in a block executed only when `cond` holds.
    pub fn guarded(&mut self, cond: Word, f: &mut dyn FnMut(&mut Self) -> R<()>) -> R<()> {
        let merge = self.b.id();
        let body = self.b.id();
        ok(self.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
        ok(self.b.branch_conditional(cond, body, merge, []))?;
        e(self.b.begin_block(Some(body)))?;
        f(self)?;
        ok(self.b.branch(merge))?;
        e(self.b.begin_block(Some(merge)))?;
        Ok(())
    }

    /// Emits `f` once for each `k` in `0..n` (`n` a constant of at least 2) as one structured loop (SPIR-V 2.11 "Structured Control Flow":
    /// a header with the OpLoopMerge, the body, the continue block with the back edge, the merge block; `LoopControl::DontUnroll`, so a
    /// driver keeps one body), `k` a u32 in the header's phi. The trip count is a constant, so every invocation that reaches the loop
    /// runs the same `n` iterations in step (the subgroup operations of the body see the same active lanes at iteration `k` as the body
    /// `k` of `n` straight copies would).
    pub fn counted_loop(&mut self, n: u32, f: &mut dyn FnMut(&mut Self, Word) -> R<()>) -> R<()> {
        let (u, bt) = (self.t.u32, self.t.bool_);
        let (f_ix, b_ix) = emit::LOOP_BLOCK.native_result(0, &mut self.emission, |evaluation| {
            emission_seal::loop_block(evaluation, &self.b)
        })?;
        let label = self.b.module_ref().functions[f_ix].blocks[b_ix].label.as_ref().and_then(|l| l.result_id);
        let entry = emit::LOOP_LABEL.native_result(b_ix as u32, &mut self.emission, |evaluation| emission_seal::loop_label(evaluation, label))?;
        let (head, body, cont, merge) = (self.b.id(), self.b.id(), self.b.id(), self.b.id());
        let (k, next) = (self.b.id(), self.b.id());
        ok(self.b.branch(head))?;
        e(self.b.begin_block(Some(head)))?;
        let (z, one, kn) = (self.u(0), self.u(1), self.u(n));
        e(self.b.phi(u, Some(k), [(z, entry), (next, cont)]))?;
        let more = e(self.b.u_less_than(bt, None, k, kn))?;
        ok(self.b.loop_merge(merge, cont, spirv::LoopControl::DONT_UNROLL, []))?;
        ok(self.b.branch_conditional(more, body, merge, []))?;
        e(self.b.begin_block(Some(body)))?;
        f(self, k)?;
        ok(self.b.branch(cont))?;
        e(self.b.begin_block(Some(cont)))?;
        e(self.b.i_add(u, Some(next), k, one))?;
        ok(self.b.branch(head))?;
        e(self.b.begin_block(Some(merge)))?;
        Ok(())
    }
}

/// Lane reads (v_readlane / v_readfirstlane) of a value an atomic has just
/// returned: the wave-aggregated atomic (a ballot counts the lanes, one lane
/// adds the count, every lane takes the old value from that lane and adds
/// its v_mbcnt prefix). Each invocation is a wave of one here (its ballot
/// holds only its own bit, its prefix is 0), so it ran the atomic for itself
/// and the result to take is its own; another lane's would make all lanes
/// share one slot.
fn atomic_result_reads(code: &[Inst]) -> BTreeSet<u32> {
    let mut out = BTreeSet::new();
    for (i, ins) in code.iter().enumerate() {
        if !matches!(ins.base_name(), Some("v_readlane_b32" | "v_readfirstlane_b32")) {
            continue;
        }
        let s = ins.src(0);
        if s < crate::OP_VGPR0 {
            continue;
        }
        let v = s - crate::OP_VGPR0;
        for p in code[..i].iter().rev().take(32) {
            match vgpr_def(p, v) {
                Some(atomic) => {
                    if atomic {
                        out.insert(ins.pc);
                    }
                    break;
                }
                None => {}
            }
        }
    }
    out
}

/// Lane-0 elections of wave-aggregated atomics that count with popcounts of
/// lane masks. Pattern (the deferred lighting's tile classification appends
/// each 8x8 block of tiles this way):
///
///   v_cmp_lg_u32 vcc, 0, vL            ; vL: the lane's index in the group
///   s_not_b64 vcc, vcc                 ; (or v_cmp_eq_u32 directly)
///   s_mov_b64 exec, vcc                ; lane 0 only
///   v_bcnt_u32_b32 vN, sMaskHi, 0      ; lanes taking part
///   v_bcnt_u32_b32 vN, sMaskLo, vN
///   buffer_atomic_add vN, ... glc      ; lane 0 reserves their slots
///   v_readlane_b32 sBase, vN, 0        ; every lane takes the base ...
///   ... v_mbcnt (mask) + sBase         ; ... plus its prefix
///
/// The workgroup is a single wave, so vL is its lane index. Here every
/// invocation is a wave of one: its masks hold only its own bit and its
/// prefix is 0, so it must reserve its own slot (with its own count) and read
/// its own result (`atomic_result_reads`). The compare therefore takes lane
/// 0's result in every lane. Lane-0 work that adds a count gathered across
/// lanes (DPP sums read with v_readlane) is left alone.
/// Returns compare pc -> index of the source operand holding vL.
fn lane0_elections(code: &[Inst], spec: &Spec) -> HashMap<u32, usize> {
    lane0_elections_for(code, spec.stage, spec.wave64, spec.cs_local_size)
}

fn lane0_elections_for(code: &[Inst], stage: Stage, wave64: bool, local: [u32; 3]) -> HashMap<u32, usize> {
    use crate::{OP_EXEC_LO, OP_VCC_LO, OP_VGPR0};
    let mut out = HashMap::default();
    let wave = if wave64 { 64 } else { 32 };
    let [sx, sy, sz] = local.map(|x| x.max(1));
    if !stage.is_group() || sx * sy * sz != wave {
        return out;
    }
    // Writes of VGPR v anywhere in the program (pcs).
    let writes = |v: u16| -> Vec<usize> { code.iter().enumerate().filter(|(_, p)| vgpr_def(p, v).is_some()).map(|(i, _)| i).collect() };
    // Whether VGPR v holds the lane index (the linear local invocation index
    // of a single-wave group) at instruction `at`.
    let lane_index = |v: u16, at: usize| -> bool {
        let w = writes(v);
        if w.iter().any(|&i| i >= at) && w.len() != 1 {
            return false;
        }
        match w.as_slice() {
            [] => v == 0 && sy == 1 && sz == 1,
            [i] if *i < at => {
                let p = &code[*i];
                // v_lshl_add_u32 vL, v1, log2(sx), v0 with v0/v1 still the
                // local invocation id.
                let k = p.src(1);
                p.base_name() == Some("v_lshl_add_u32")
                    && p.src(0) == OP_VGPR0 + 1
                    && p.src(2) == OP_VGPR0
                    && (129..=192).contains(&k)
                    && 1u32 << (k - 128) == sx
                    && sz == 1
                    && writes(0).iter().chain(writes(1).iter()).all(|&j| j >= *i)
            }
            _ => false,
        }
    };
    // Compare operands and destination: (cmp, src0, src1, sdst).
    let cmp_parts = |p: &Inst| -> Option<(&'static str, u16, u16, u16)> {
        let name = p.base_name()?;
        let rest = name.strip_prefix("v_cmp_")?;
        let cmp = match rest {
            "eq_u32" | "eq_i32" => "eq",
            "lg_u32" | "lg_i32" | "ne_u32" | "ne_i32" => "ne",
            _ => return None,
        };
        match (p.enc, p.ext) {
            (crate::Enc::Vopc, crate::Ext::Sdwa(d)) => {
                let s0 = if d >> 23 & 1 != 0 { (d & 0xFF) as u16 } else { OP_VGPR0 + (d & 0xFF) as u16 };
                let s1 = if d >> 31 & 1 != 0 { (p.w0 >> 9 & 0xFF) as u16 } else { OP_VGPR0 + (p.w0 >> 9 & 0xFF) as u16 };
                Some((cmp, s0, s1, p.sdwa_sdst().unwrap_or(OP_VCC_LO)))
            }
            (crate::Enc::Vopc, _) => Some((cmp, p.src(0), p.src(1), OP_VCC_LO)),
            (crate::Enc::Vop3, _) => Some((cmp, p.src(0), p.src(1), p.vdst())),
            _ => None,
        }
    };
    for (ia, a) in code.iter().enumerate() {
        let name = a.base_name().unwrap_or("");
        if !(name.starts_with("buffer_atomic_add") || name.starts_with("global_atomic_add")) || !a.glc() {
            continue;
        }
        let d = a.vdst();
        // The data: a popcount of SGPR lane masks.
        let Some(id) = (0..ia).rev().take(24).find(|&i| vgpr_def(&code[i], d).is_some()) else { continue };
        let def = &code[id];
        if def.base_name() != Some("v_bcnt_u32_b32") || def.src(0) >= 106 {
            continue;
        }
        // The result is read with v_readlane / v_readfirstlane.
        let read = code[ia + 1..].iter().take(8).any(|p| matches!(p.base_name(), Some("v_readlane_b32" | "v_readfirstlane_b32")) && p.src(0) == OP_VGPR0 + d);
        if !read {
            continue;
        }
        // EXEC at the atomic: s_mov_b64 exec, X.
        let Some(ie) = (0..ia).rev().take(24).find(|&i| writes_sgpr(&code[i], OP_EXEC_LO)) else { continue };
        let e = &code[ie];
        if e.base_name() != Some("s_mov_b64") || e.sdst() != OP_EXEC_LO {
            continue;
        }
        // X from a compare, possibly inverted by s_not_b64.
        let mut want = e.ssrc0();
        let mut from = ie;
        let mut negated = false;
        let mut found = None;
        for _ in 0..3 {
            let Some(ix) = (0..from).rev().take(24).find(|&i| writes_sgpr(&code[i], want)) else { break };
            let x = &code[ix];
            if x.base_name() == Some("s_not_b64") && x.sdst() == want {
                negated = !negated;
                want = x.ssrc0();
                from = ix;
                continue;
            }
            if let Some((cmp, s0, s1, sd)) = cmp_parts(x) {
                if sd == want {
                    found = Some((ix, cmp, s0, s1));
                }
            }
            break;
        }
        let Some((ix, cmp, s0, s1)) = found else { continue };
        // Lane 0 must end up active: (0 == vL) or not(0 != vL).
        if (cmp == "eq") == negated {
            continue;
        }
        let zero = 128u16;
        let lane_op = if s0 == zero && s1 >= OP_VGPR0 && lane_index(s1 - OP_VGPR0, ix) {
            1
        } else if s1 == zero && s0 >= OP_VGPR0 && lane_index(s0 - OP_VGPR0, ix) {
            0
        } else {
            continue;
        };
        out.insert(code[ix].pc, lane_op);
    }
    out
}

/// Whether `p` may write SGPR `s` (pairs count both halves).
fn writes_sgpr(p: &Inst, s: u16) -> bool {
    use crate::{OP_EXEC_LO, OP_VCC_LO};
    let name = p.base_name().unwrap_or("");
    let pair = |d: u16| s == d || s == d + 1;
    match p.enc {
        crate::Enc::Sop1 | crate::Enc::Sop2 | crate::Enc::Sopk => {
            let d = p.sdst();
            d == s || (name.ends_with("_b64") || name.ends_with("_u64") || name.ends_with("_i64")) && d + 1 == s || name.contains("saveexec") && pair(OP_EXEC_LO)
        }
        crate::Enc::Smem => p.sdst() <= s && s < p.sdst() + 16,
        crate::Enc::Vopc => {
            if name.starts_with("v_cmpx") {
                pair(OP_EXEC_LO)
            } else {
                pair(p.sdwa_sdst().unwrap_or(OP_VCC_LO))
            }
        }
        crate::Enc::Vop3 if name.starts_with("v_cmpx") => pair(OP_EXEC_LO),
        crate::Enc::Vop3 if name.starts_with("v_cmp") => pair(p.vdst()),
        crate::Enc::Vop3 if p.is_vop3b() => pair(p.vop3_sdst()),
        crate::Enc::Vop3 if matches!(name, "v_readlane_b32" | "v_readfirstlane_b32") => p.vdst() == s,
        crate::Enc::Vop1 if name == "v_readfirstlane_b32" => p.vdst() == s,
        crate::Enc::Vop2 => (name.contains("_co_") || name.contains("_ci_")) && pair(OP_VCC_LO),
        _ => false,
    }
}

/// Wave-aggregated appends done per subgroup (`Spec::sg_appends`). On the
/// hardware a ballot of the lanes taking part is counted (v_bcnt), one lane
/// adds the count to a counter with an atomic returning the old value, every
/// lane reads that lane's result (v_readlane / v_readfirstlane) and adds its
/// rank among the lanes taking part (v_mbcnt of the ballot):
///
///   v_cmp_lg_u32 s[0:1], 0, v15        ; the lanes taking part
///   s_and_b64 s16, exec, 1             ; lane 0 (or a compare with the lane index)
///   s_mov_b64 exec, s16
///   v_bcnt_u32_b32 v1, s1, 0           ; the count ...
///   v_bcnt_u32_b32 v1, s0, v1
///   v_mul_u32_u24 v1, 3, v1            ; (scaled)
///   buffer_atomic_add v1, ... glc      ; ... added by lane 0
///   v_readlane_b32 vcc_lo, v1, 0       ; the old value for every lane
///   s_mov_b64 exec, -1
///   v_cmpx_lg_u32 0, v15
///   v_mbcnt_hi_u32_b32 v0, s1, 0       ; plus the lane's rank
///   v_mbcnt_lo_u32_b32 v0, s0, v0
///
/// (the title's triangle culls into index buffers, cs 0x1008994d00 and its
/// siblings; the deferred lighting's tile classification cs 0x10088ab000).
/// Exact, such ballots need wave-mask mode: lockstep, with a workgroup
/// barrier for each. Instead each
/// subgroup does the same for its own lanes: the ballot is the mask of the
/// subgroup's lanes in the hardware layout (other subgroups' lanes 0), so
/// v_bcnt counts the subgroup's lanes and v_mbcnt ranks a lane among them;
/// the EXEC write before the atomic leaves the subgroup's first active
/// invocation alone, which adds the subgroup's count; the result's lane
/// reads take that invocation's value. Every lane gets a slot of its own and
/// the counter the total; a subgroup's slots are contiguous and the
/// subgroups' ranges come in the order of their atomics (a wave's on the
/// hardware, in the order of the waves'). The election itself (s16 above)
/// stays exact for its other uses (cs 0x1008994d00's lane 0 of group 0
/// writes the draw's arguments with it).
///
/// Found when every append of the program has that form and nothing else
/// reads the ballots (`wavemask::ballots_for`); each append's ballots, its
/// election and its EXEC write in one uniform block with no other EXEC
/// write between them; the result's reads in uniform blocks, read only lane
/// by lane (`wavemask::read_by_lanes_only`: the subgroups' values differ).
/// The translation must be structured (no dispatcher), so that a subgroup
/// runs those blocks together.
#[derive(Default)]
pub struct Appends {
    /// The ballots' compares.
    pub ballots: crate::HashSet<u32>,
    /// v_mbcnt of the ballots (the mask taken as it is).
    pub ranks: crate::HashSet<u32>,
    /// `s_and_b64 X, exec, 1` elections (made exact: lane 0's bit).
    pub lane0: crate::HashSet<u32>,
    /// Compares with the lane index that elect lane 0 (left exact, not
    /// [`lane0_elections`]).
    pub lane0_compares: crate::HashSet<u32>,
    /// The EXEC writes before the atomics.
    pub leaders: crate::HashSet<u32>,
    /// Lane reads of the atomics' results.
    pub results: crate::HashSet<u32>,
}

/// An atomic of a wave-aggregated append: `buffer_atomic_add` /
/// `global_atomic_add` returning the old value whose data is a popcount of
/// SGPR masks (v_bcnt_u32_b32, accumulated, perhaps then scaled in place by
/// a constant): (the v_bcnt pcs, their SGPRs).
fn append_count(code: &[Inst], ia: usize) -> Option<(Vec<u32>, Vec<u16>)> {
    let a = &code[ia];
    if !matches!(a.base_name(), Some("buffer_atomic_add" | "global_atomic_add")) || !a.glc() {
        return None;
    }
    let d = a.vdst();
    let def_of = |before: usize| (0..before).rev().take(24).find(|&i| vgpr_def(&code[i], d).is_some());
    let mut at = def_of(ia)?;
    let p = &code[at];
    let constant = |op: u16| (128..=208).contains(&op) || op == crate::OP_LITERAL;
    if matches!(p.base_name(), Some("v_mul_u32_u24" | "v_mul_lo_u32")) && p.vdst() == d {
        let (s0, s1) = (p.src(0), p.src(1));
        if !(constant(s0) && s1 == crate::OP_VGPR0 + d || constant(s1) && s0 == crate::OP_VGPR0 + d) {
            return None;
        }
        at = def_of(at)?;
    }
    let (mut pcs, mut masks) = (Vec::new(), Vec::new());
    loop {
        let p = &code[at];
        if p.base_name() != Some("v_bcnt_u32_b32") || p.vdst() != d || vgpr_def(p, d) != Some(false) {
            return None;
        }
        let s = p.src(0);
        if s > crate::OP_VCC_LO + 1 {
            return None;
        }
        pcs.push(p.pc);
        masks.push(s);
        match p.src(1) {
            128 => break,
            x if x == crate::OP_VGPR0 + d => at = def_of(at)?,
            _ => return None,
        }
    }
    Some((pcs, masks))
}

/// Lane reads (v_readlane of lane 0, v_readfirstlane) of the result of the
/// atomic `code[ia]` within the next 8 instructions.
fn append_result_reads(code: &[Inst], ia: usize) -> Vec<usize> {
    let d = code[ia].vdst();
    let mut out = Vec::new();
    for (j, p) in code.iter().enumerate().skip(ia + 1).take(8) {
        match p.base_name() {
            Some("v_readlane_b32") if p.src(0) == crate::OP_VGPR0 + d && p.src(1) == 128 => out.push(j),
            Some("v_readfirstlane_b32") if p.src(0) == crate::OP_VGPR0 + d => out.push(j),
            _ => {}
        }
        if vgpr_def(p, d).is_some() {
            break;
        }
    }
    out
}

/// Whether the program has an atomic of a wave-aggregated append whose
/// result is read back (the runtime's cheap test before `Spec::sg_appends`).
pub fn has_append(code: &[Inst]) -> bool {
    (0..code.len()).any(|ia| append_count(code, ia).is_some() && !append_result_reads(code, ia).is_empty())
}

/// The program's wave-aggregated appends when all of them can be done per
/// subgroup (see [`Appends`]), or why not.
pub fn subgroup_appends(code: &[Inst], spec: &Spec) -> Result<Appends, &'static str> {
    subgroup_appends_with(code, spec, &mut NoEmissionVisits)
}

fn subgroup_appends_with<H: EmissionHook>(code: &[Inst], spec: &Spec, emission: &mut H) -> Result<Appends, &'static str> {
    subgroup_append_proof(code, spec.stage, spec.wave64, spec.cs_local_size, emission)
}

fn subgroup_append_proof<H: EmissionHook>(code: &[Inst], stage: Stage, wave64: bool, local: [u32; 3], emission: &mut H) -> Result<Appends, &'static str> {
    use crate::OP_EXEC_LO;
    use emit::{APPEND_AND_BLOCK, APPEND_BALLOT_BLOCK, APPEND_BALLOT_UNIFORM, APPEND_BALLOT_USES, APPEND_COMPARE_BLOCK, APPEND_ELECTION_FORM, APPEND_ELECTION_WRITE, APPEND_EXEC_COPY, APPEND_EXEC_WRITE, APPEND_LANE_RESULT, APPEND_PAIR, APPEND_PRESENT, APPEND_STAGE, APPEND_UNIFORM_RESULT};
    APPEND_STAGE.native_result(0, emission, |evaluation| emission_seal::append_stage(evaluation, stage, code))?;
    let u = crate::uniform::analyze(code);
    let starts = block_starts(code);
    // Whether code[i..j] lies in one block.
    let one_block = |i: usize, j: usize| code[i + 1..=j].iter().all(|p| !starts.contains(&p.pc));
    let writes_exec = |p: &Inst| writes_sgpr(p, OP_EXEC_LO);
    let targets: crate::HashSet<u32> = code.iter().filter_map(|p| p.branch_target()).collect();
    let le = lane0_elections_for(code, stage, wave64, local);
    let mut out = Appends::default();
    let mut reads = crate::HashSet::default();
    // Each append's EXEC write (index), for the ballots' check below.
    let mut execs = Vec::new();
    let mut first_error = None;
    for ia in 0..code.len() {
        let Some((bcnts, mut masks)) = append_count(code, ia) else { continue };
        masks.sort();
        let results = append_result_reads(code, ia);
        let pc = code[ia].pc;
        APPEND_PAIR.native_continue(pc, &mut first_error, emission, |evaluation| emission_seal::append_pair(evaluation, wave64, &masks))?;
        APPEND_UNIFORM_RESULT.native_continue(pc, &mut first_error, emission, |evaluation| emission_seal::append_uniform_result(evaluation, code, &u, &results))?;
        // EXEC at the atomic: s_mov X, from an election in its block.
        let ie = match APPEND_EXEC_WRITE.native_result(pc, emission, |evaluation| emission_seal::append_exec_write(evaluation, code, ia, writes_exec)) {
            Ok(ie) => ie,
            Err(why) if H::ACTIVE => { first_error.get_or_insert(why); continue; }
            Err(why) => return Err(why),
        };
        let e = &code[ie];
        let x = e.ssrc0();
        let mov = if wave64 { "s_mov_b64" } else { "s_mov_b32" };
        // (Reached from it alone: no branch lands between.)
        APPEND_EXEC_COPY.native_continue(pc, &mut first_error, emission, |evaluation| emission_seal::append_exec_copy(evaluation, code, (ie, ia), mov, &u, &targets))?;
        let ix = match APPEND_ELECTION_WRITE.native_result(pc, emission, |evaluation| emission_seal::append_election_write(evaluation, code, ie, x)) {
            Ok(ix) => ix,
            Err(why) if H::ACTIVE => { first_error.get_or_insert(why); continue; }
            Err(why) => return Err(why),
        };
        let xd = &code[ix];
        let and = if wave64 { "s_and_b64" } else { "s_and_b32" };
        let (s0, s1) = (xd.ssrc0(), xd.ssrc1());
        if xd.base_name() == Some(and) && xd.sdst() == x && (s0 == OP_EXEC_LO && s1 == 129 || s1 == OP_EXEC_LO && s0 == 129) {
            APPEND_AND_BLOCK.native_continue(pc, &mut first_error, emission, |evaluation| emission_seal::append_and_block(evaluation, code, ix, ie, one_block, writes_exec))?;
            out.lane0.insert(xd.pc);
        } else {
            // A compare with the lane index, perhaps inverted.
            let (mut want, mut from, mut found) = (x, ie, None);
            for _ in 0..3 {
                let Some(k) = (0..from).rev().take(24).find(|&i| writes_sgpr(&code[i], want)) else { break };
                let p = &code[k];
                if matches!(p.base_name(), Some("s_not_b64" | "s_not_b32")) && p.sdst() == want {
                    want = p.ssrc0();
                    from = k;
                    continue;
                }
                if le.contains_key(&p.pc) {
                    found = Some(k);
                }
                break;
            }
            let k = match APPEND_ELECTION_FORM.native_result(pc, emission, |evaluation| emission_seal::append_election_form(evaluation, found)) {
                Ok(k) => k,
                Err(why) if H::ACTIVE => { first_error.get_or_insert(why); continue; }
                Err(why) => return Err(why),
            };
            APPEND_COMPARE_BLOCK.native_continue(pc, &mut first_error, emission, |evaluation| emission_seal::append_compare_block(evaluation, code, k, ie, one_block, writes_exec))?;
            out.lane0_compares.insert(code[k].pc);
        }
        out.leaders.insert(e.pc);
        out.results.extend(results.iter().map(|&j| code[j].pc));
        reads.extend(bcnts);
        // The ranks: v_mbcnt of the ballot's SGPRs after the atomic.
        for p in code.iter().skip(ia + 1).take(48) {
            if matches!(p.base_name(), Some("v_mbcnt_lo_u32_b32" | "v_mbcnt_hi_u32_b32")) && masks.contains(&p.src(0)) {
                out.ranks.insert(p.pc);
                reads.insert(p.pc);
            }
        }
        execs.push(ie);
    }
    APPEND_PRESENT.native_result(0, emission, |evaluation| emission_seal::append_present(evaluation, &out)).map_err(|why| first_error.unwrap_or(why))?;
    let ballots = APPEND_BALLOT_USES.native_result(0, emission, |evaluation| emission_seal::append_ballot_uses(evaluation, code, wave64, &reads)).map_err(|why| first_error.unwrap_or(why))?;
    // Each ballot in an append's block before its EXEC write, no other EXEC
    // write between.
    for (ib, b) in code.iter().enumerate().filter(|(_, b)| ballots.contains(&b.pc)) {
        APPEND_BALLOT_BLOCK.native_continue(b.pc, &mut first_error, emission, |evaluation| emission_seal::append_ballot_block(evaluation, code, ib, &execs, one_block, writes_exec))?;
        APPEND_BALLOT_UNIFORM.native_continue(b.pc, &mut first_error, emission, |evaluation| emission_seal::append_ballot_uniform(evaluation, &u, b.pc))?;
    }
    APPEND_LANE_RESULT.native_continue(0, &mut first_error, emission, |evaluation| emission_seal::append_lane_result(evaluation, code, wave64, &out.results))?;
    out.ballots = ballots;
    first_error.map_or(Ok(out), Err)
}

/// Attributes that v_interp_mov_f32 reads as P10 or P20: the title
/// interpolates packed 16-bit attributes itself (flat-shaded inputs whose
/// parameter cache holds each vertex's value, combined with the barycentric
/// VGPRs through v_fma_mix_f32), e.g. the UVs of alpha-tested foliage.
fn per_vertex_attrs(code: &[Inst]) -> BTreeSet<u32> {
    code.iter().filter(|i| i.enc == Enc::Vintrp && i.base_name() == Some("v_interp_mov_f32") && i.intrp_vsrc() & 3 != 2).map(|i| i.intrp_attr()).collect()
}

/// Whether a pixel stage has a per-primitive attribute (`PsInput::PRIMITIVE`): its module is SPIR-V 1.4 (SPV_EXT_mesh_shader's `PerPrimitiveEXT` input), with every
/// global variable in the entry point's interface as the mesh form's is (`meshgs::interface`). False for every stage the pair link left as it was.
pub(crate) fn uses_primitive_inputs(spec: &Spec) -> bool {
    spec.stage == Stage::Fragment && spec.ps_inputs.iter().any(PsInput::primitive)
}

/// Vertex parameter (location) of attribute `attr` and whether it is
/// flat-shaded; None for an attribute with a constant default.
pub(crate) fn attr_location(spec: &Spec, attr: u32) -> Option<(u32, bool)> {
    match spec.ps_inputs.get(attr as usize) {
        Some(pi) if pi.constant().is_some() => None,
        Some(pi) => Some((pi.location(), pi.flat)),
        None => Some((attr, false)),
    }
}

/// Locations a fragment shader reads through per-vertex input arrays: those
/// of attributes read per vertex (`per_vertex_attrs`), of interpolated
/// attributes read as P0 (vertex 0's value), and locations that attributes
/// read both flat and interpolated. Each location is a single input
/// variable: Vulkan has no aliasing of a location's flat, interpolated and
/// per-vertex inputs (the title maps two attributes to one parameter, one
/// read per vertex, one flat: the G-buffer shaders of World 4-1's cliffs,
/// whose UVs became constant per triangle).
fn per_vertex_locations(code: &[Inst], spec: &Spec) -> BTreeSet<u32> {
    let mut out: BTreeSet<u32> = per_vertex_attrs(code).into_iter().filter_map(|a| attr_location(spec, a).map(|(loc, _)| loc)).collect();
    let mut kinds: HashMap<u32, (bool, bool)> = HashMap::default();
    for i in code.iter().filter(|i| i.enc == Enc::Vintrp) {
        let Some((loc, flat)) = attr_location(spec, i.intrp_attr()) else { continue };
        if !flat && i.base_name() == Some("v_interp_mov_f32") {
            out.insert(loc);
        }
        let k = kinds.entry(loc).or_default();
        if flat {
            k.0 = true;
        } else {
            k.1 = true;
        }
    }
    out.extend(kinds.into_iter().filter(|(_, (f, s))| *f && *s).map(|(l, _)| l));
    out.extend(wrapped_or_passthrough_locations(code, spec));
    out.extend(fp16_smooth_locations(code, spec));
    out
}

/// The refusal of a pixel stage that interpolates a smooth 16-bit input (`PsWords::fp16`) on a device that gives no per-vertex values: the
/// parameter dword is the vertex stage's 32-bit varying, whose halves an interpolating input would blend as one float.
pub const FP16_UNOFFERED: &str = "ps_input_fp16_unoffered";

/// Whether `i` is one of the three 16-bit parameter interpolation instructions of VOP3 (`alu::psfp16`).
pub(crate) fn is_interp16(i: &Inst) -> bool {
    i.enc == Enc::Vop3 && i.base_name().is_some_and(|n| matches!(n, "v_interp_p1ll_f16" | "v_interp_p1lv_f16") || n.starts_with("v_interp_p2_f16"))
}

/// The attribute a 16-bit interpolation reads: the low six bits of SRC0 (`{attr_word, attr_chan, attr}`, RDNA 2 ISA 10.4.3).
fn interp16_attr(i: &Inst) -> u32 {
    u32::from(i.src(0)) & 63
}

/// The locations a 16-bit interpolation reads smooth: read per vertex (their bits travel exactly, nothing is interpolated as a float).
/// A 16-bit input in the passthrough form (`PsWords::passthrough`, flat by its word) is read per vertex as well: each vertex's raw halves, not the provoking vertex's.
fn fp16_smooth_locations(code: &[Inst], spec: &Spec) -> BTreeSet<u32> {
    code.iter()
        .filter(|i| is_interp16(i))
        .filter_map(|i| {
            let attr = interp16_attr(i);
            attr_location(spec, attr).filter(|&(_, flat)| !flat || spec.ps_words.passthrough_of(attr) != 0).map(|(loc, _)| loc)
        })
        .collect()
}

/// The attribute a pixel interpolation instruction reads: the ATTR field of a VINTRP instruction, the attribute of a 16-bit VOP3 interpolation (`interp16_attr`).
fn interp_attr_of(i: &Inst) -> Option<u32> {
    if i.enc == Enc::Vintrp {
        Some(i.intrp_attr())
    } else if is_interp16(i) {
        Some(interp16_attr(i))
    } else {
        None
    }
}

/// The locations read through an interpolant that needs the per-vertex values by its own word: a wrapped channel
/// (`PsWords::cyl_wrap`, interpolated from the per-vertex values) and a passthrough input (`PsWords::passthrough`, the raw value of each vertex).
fn wrapped_or_passthrough_locations(code: &[Inst], spec: &Spec) -> BTreeSet<u32> {
    let mut out = BTreeSet::new();
    for attr in code.iter().filter_map(interp_attr_of) {
        if let Some((loc, flat)) = attr_location(spec, attr) {
            if !flat && spec.ps_words.wrap_of(attr) != 0 || spec.ps_words.passthrough_of(attr) != 0 {
                out.insert(loc);
            }
        }
    }
    out
}

/// Where a pixel stage reading the per-vertex locations `pv` gets them
/// without fragment barycentrics (`Spec::bary_gs`): each location keeps
/// vertex 0's value, vertices 1 and 2 and the two barycentrics take free
/// locations below `VARYING_LOCATIONS` other than `BATCH_VARYING` (None
/// when too few are free: the stage keeps vertex 0's values, faceted).
fn bary_gs_io(code: &[Inst], spec: &Spec, pv: &BTreeSet<u32>) -> Option<gs::BaryIo> {
    let mut used: u32 = if spec.batched { 1 << BATCH_VARYING } else { 0 };
    for i in code.iter().filter(|i| i.enc == Enc::Vintrp) {
        if let Some((loc, _)) = attr_location(spec, i.intrp_attr()) {
            used |= 1u32.checked_shl(loc).unwrap_or(0);
        }
    }
    for i in code.iter().filter(|i| is_interp16(i)) {
        if let Some((loc, _)) = attr_location(spec, interp16_attr(i)) {
            used |= 1u32.checked_shl(loc).unwrap_or(0);
        }
    }
    for &l in pv {
        used |= 1u32.checked_shl(l).unwrap_or(0);
    }
    let mut free = (0..VARYING_LOCATIONS).filter(|l| used & (1 << l) == 0);
    let mut per_vertex = Vec::new();
    for &l in pv {
        per_vertex.push((l, [free.next()?, free.next()?]));
    }
    let bary = [free.next()?, free.next()?];
    Some(gs::BaryIo { per_vertex, bary })
}

/// Whether `p` may write VGPR `v`: Some(true) for an atomic returning the
/// previous value into it, Some(false) for any other (possible) write.
fn vgpr_def(p: &Inst, v: u16) -> Option<bool> {
    let name = p.base_name().unwrap_or("");
    let d = p.vdst();
    match p.enc {
        Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Global | Enc::Flat | Enc::Scratch | Enc::Ds => {
            let atomic = name.contains("atomic") && (p.enc == Enc::Ds || p.glc()) || name.contains("_rtn");
            let returns = atomic && (p.enc != Enc::Ds || name.contains("_rtn"));
            let store = name.contains("store") || name.contains("write") || name.contains("atomic") && !returns;
            if store || !(d..d + 4).contains(&v) {
                return None;
            }
            Some(returns && d == v)
        }
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vintrp => {
            // Compares and lane reads write SGPRs; 64-bit results two
            // registers (v_mqsad_u32_u8 four), others one (a v_mov_b32 v0
            // counted as a write of v1 hid cs 0x1008994d00's append count).
            if name.starts_with("v_cmp") || matches!(name, "v_readlane_b32" | "v_readfirstlane_b32") {
                return None;
            }
            let n = if name.starts_with("v_mqsad_u32") {
                4
            } else if name.contains("64") || name.contains("qsad") {
                2
            } else {
                1
            };
            (d <= v && v < d + n).then_some(false)
        }
        _ => None,
    }
}

/// Splits the program into basic blocks: returns block start pcs.
fn block_starts(code: &[Inst]) -> BTreeSet<u32> {
    let mut s = BTreeSet::new();
    s.insert(code[0].pc);
    for (i, ins) in code.iter().enumerate() {
        if let Some(t) = ins.branch_target() {
            s.insert(t);
            if let Some(n) = code.get(i + 1) {
                s.insert(n.pc);
            }
        }
        if ins.is_endpgm() {
            if let Some(n) = code.get(i + 1) {
                s.insert(n.pc);
            }
        }
    }
    s
}

#[inline]
fn uses_structured_body(code: &[Inst], spec: &Spec) -> bool {
    let starts = block_starts(code);
    starts.len() == 1 || matches!(loop_ranges(code, &starts), Some(loops) if !spec.force_dispatcher && (loops.is_empty() || !spec.dispatcher_for_loops))
}

#[inline]
fn emission_ring_writes(plan: &Plan, spec: &Spec) -> bool {
    spec.bindless && (plan.resources.iter().any(|x| x.kind == ResKind::ImageTable || (spec.addresses && unproven_global(x)))) || buffer_ring(plan, spec)
}

fn emit_body<const TABLE_PROBE: bool, const PRIVATE_PROBE: bool, const REPLAY: bool, H: EmissionHook>(tr: &mut T<'_, H>, code: &[Inst], observer: &mut Observer<REPLAY, impl FnMut(Visit)>) -> R<()> {
    if tr.prepared && (tr.cs_partial_on && !tr.cs_early_exit || tr.pad_threads != 0) {
        let lo = tr.sreg(crate::OP_EXEC_LO as u32)?;
        let hi = tr.sreg(crate::OP_EXEC_HI as u32)?;
        tr.work_item = Some(tr.mask_bit(lo, hi)?);
        tr.active_cache = None;
    }
    pops_begin(tr)?;
    let starts = block_starts(code);
    if starts.len() == 1 {
        for ins in code {
            pops::boundary(tr, ins.pc)?;
            if ins.is_endpgm() { break; }
            translate_inst::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, ins, observer)?;
        }
        pops_end(tr)?;
        return ok(tr.b.ret());
    }
    let loops = loop_ranges(code, &starts).filter(|loops| !tr.spec.force_dispatcher && (loops.is_empty() || !tr.spec.dispatcher_for_loops));
    if !emit::POPS_STRUCTURED.native_guard(code[0].pc, &mut tr.emission, |evaluation| emission_seal::pops_structured(evaluation, loops.as_deref(), tr.pops_region)) {
        return Err(pops::WAIT_SEQUENCE.into());
    }
    match loops {
        Some(loops) => emit_structured::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, code, &starts, &loops, observer),
        None => emit_dispatch_loop::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, code, &starts, observer),
    }
}

/// Begins the invocation interlock of a primitive-ordered pixel program (`Spec::pops_interlock`): the first instruction of the entry
/// function's body, before any program instruction, so every invocation that runs executes it exactly once (the SPIR-V extension's rule:
/// "dynamically execute each of OpBeginInvocationInterlockEXT and OpEndInvocationInterlockEXT, in that program order, exactly once").
/// Nothing for any other module. One instruction per module.
fn pops_begin<H: EmissionHook>(tr: &mut T<'_, H>) -> R<()> {
    if tr.spec.stage == Stage::Fragment && tr.spec.pops_interlock && tr.pops_region.is_none() {
        ok(tr.b.begin_invocation_interlock_ext())?;
    }
    Ok(())
}

/// Ends it on every path that leaves the entry function: before each return and before the kill of an inactive lane's valid-mask export
/// (`mem::export`), so the second instruction too runs exactly once whatever the path. One instruction per such path.
pub(crate) fn pops_end<H: EmissionHook>(tr: &mut T<'_, H>) -> R<()> {
    if matches!(tr.spec.stage, Stage::MeshGs(_)) {
        meshgs::epilogue(tr)?;
    }
    if tr.spec.stage == Stage::Fragment && tr.spec.pops_interlock && tr.pops_region.is_none() {
        ok(tr.b.end_invocation_interlock_ext())?;
    }
    Ok(())
}

pub fn translate(code: &[Inst], plan: &Plan, spec: &Spec) -> R<Output> {
    translate_with::<false>(code, plan, spec, SgFrame::Exact32, 0, false, false)
}

/// [`translate`] for a stage that runs in subgroups of `subgroup_lanes` invocations (the device's reported `subgroupSize`, or the
/// required subgroup size of the stage's pipeline; 0: not told, the translation every caller had before). The size decides the stage's
/// [`SgFrame`] ([`SgFrame::for_size`]: 32 lanes the guest wave as it was, 64 or 128 a window of it, any other size a named refusal at
/// the first guest cross-lane form), and a wave64 lane read outside the workgroup exchange ([`wlane::LaneRead`]).
pub fn translate_for_subgroup(code: &[Inst], plan: &Plan, spec: &Spec, subgroup_lanes: u32) -> R<Output> {
    translate_with::<false>(code, plan, spec, if subgroup_lanes == 0 { SgFrame::Exact32 } else { SgFrame::for_size(subgroup_lanes) }, subgroup_lanes, false, false)
}

/// `translate` for a stage whose subgroups the device gives `frame` (`sgframe`), `subgroup_lanes` of them (0: not told).
pub(crate) fn translate_with<const REPLAY: bool>(code: &[Inst], plan: &Plan, spec: &Spec, frame: SgFrame, subgroup_lanes: u32, strict_pops: bool, pops_memory_model: bool) -> R<Output> {
    emission_seal::translation_result(&mut Evaluation::off(), || {
        translate_inner::<false, false, REPLAY, _>(code, plan, spec, frame, subgroup_lanes, strict_pops, pops_memory_model, None, None, None, None, &[], NoEmissionVisits, &mut Observer(|_| {}))
    })
}

pub(crate) fn translate_prepared(
    code: &[Inst], plan: &Plan, spec: &Spec, frame: SgFrame, subgroup_lanes: u32, pops_memory_model: bool, subgroup_aggregation: bool,
    selected_lod: Option<&lodfeed::SelectedLayout>,
) -> R<Output> {
    translate_inner::<false, false, false, _>(code, plan, spec, frame, subgroup_lanes, true, pops_memory_model,
        Some(PreparedOptions { subgroup_aggregation, selected_lod }), None, None, None, &[], NoEmissionVisits, &mut Observer(|_| {}))
}

/// Replay-only module. Uses the stored stage's translator, descriptor layout
/// and device offer. A graphics stage receives a private address pair in its
/// ordinary SGPR-address push field: the real SGPR block and its marker region.
pub fn translate_table_probe(
    code: &[Inst], plan: &Plan, spec: &Spec, frame: SgFrame, subgroup_lanes: u32, pops_memory_model: bool,
) -> R<(Output, crate::seal::TableProbeSeal, Vec<TableLookupSite>)> {
    translate_table_probe_draw(code, plan, spec, frame, subgroup_lanes, pops_memory_model, TableProbeDrawIndex::Single, 0)
}

/// How a WhatIf graphics shader identifies records inside one Vulkan call.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum TableProbeDrawIndex {
    Single,
    Vertex,
    Varying(u32),
}

pub const TABLE_PROBE_VARYING_CONFLICT: &str = "table_probe_draw_index_varying_conflict";
pub const TABLE_PROBE_VARYING_LIMIT: &str = "table_probe_draw_index_varying_limit";
pub const TABLE_PROBE_DRAW_INDEX_GEOMETRY: &str = "table_probe_draw_index_geometry_unavailable";
mod table_probe_iface;

pub fn translate_table_probe_draw(
    code: &[Inst], plan: &Plan, spec: &Spec, frame: SgFrame, subgroup_lanes: u32, pops_memory_model: bool,
    draw_index: TableProbeDrawIndex, varying_components: u32,
) -> R<(Output, crate::seal::TableProbeSeal, Vec<TableLookupSite>)> {
    if !spec.bindless || spec.batched {
        return Err("table probe requires an unbatched bindless module".into());
    }
    match (draw_index, spec.stage) {
        (TableProbeDrawIndex::Single, _) | (TableProbeDrawIndex::Vertex, Stage::Vertex) => {}
        (TableProbeDrawIndex::Varying(_), Stage::Vertex | Stage::Fragment) => {}
        _ => return Err("table probe draw index is unavailable for this stage".into()),
    }
    let (bits, seal) = mem::table_probe_seal();
    let mut sites = Vec::new();
    let output = translate_inner::<false, false, false, _>(code, plan, spec, frame, subgroup_lanes,
        true, pops_memory_model, None, None, Some((bits, &mut sites, draw_index, varying_components)), None, &[], NoEmissionVisits, &mut Observer(|_| {}))?;
    Ok((output, seal, sites))
}

/// The emitted directory ordinal identifies a distinct native lookup, even
/// when two image instructions select from the same descriptor table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableLookupSite {
    pub image_pc: u32,
    pub load_pc: u32,
    pub resource: usize,
}

pub const TABLE_PROBE_MAX_JOBS: usize = 8;
// The resolver appends its actual texture guard result, slot and layout
// fact after the lookup shader's original selected-slot word.
pub const TABLE_PROBE_ENTRY_BYTES: u64 = 88;
pub const TABLE_PROBE_HEADER_BYTES: u64 = 8;
pub const TABLE_PROBE_LOOKUP_BYTES: u64 = 8;
pub const TABLE_PROBE_SUCCESS: u32 = 1;
pub const TABLE_PROBE_NULL_BIT: u32 = 2;
pub const TABLE_PROBE_OUTSIDE_BIT: u32 = 4;
pub const TABLE_PROBE_INSIDE_BIT: u32 = 8;

pub const TABLE_PROBE_SLOTS: u32 = 64;
pub const TABLE_PROBE_WORDS: u32 = 4;

/// The branch IDs are emitted by table_entry in the private translation.
pub const TABLE_PROBE_OUTSIDE: u32 = 1;
pub const TABLE_PROBE_NULL: u32 = 2;
pub const TABLE_PROBE_BOUND: u32 = 3;

pub const TABLE_NULL_SLOT: u32 = 0;

/// The slot branch of table_entry, over the table's packed entry words.
pub fn table_slot_is_bound(entry: u32) -> bool {
    entry != TABLE_NULL_SLOT
}

/// Run a closed, original compute program up through its table selection. The
/// normal scalar lowering and table-entry predicate run on the device. The
/// terminal image instruction has no output to the replay's image or memory.
pub fn translate_private_table_probe(code: &[Inst], plan: &Plan, spec: &Spec, subgroup_lanes: u32) -> R<Output> {
    let refuse = || "probe_table_shader_envelope_unproved".to_string();
    if spec.stage != Stage::Compute || !spec.bindless || !spec.addresses || spec.batched
        || spec.gpu_loads != 0 || spec.gpu_res != 0 || spec.dump.is_some()
        || spec.probe.is_some() || spec.lod_stats || spec.pops_interlock || spec.outlier.is_some()
        || !plan.errors.is_empty() || !plan.loads.is_empty()
        || !(3..=64).contains(&code.len()) || !code.last().is_some_and(Inst::is_endpgm)
        || plan.resources.iter().any(|resource| resource.written || resource.atomic
            || !matches!(resource.kind, ResKind::ImageTable | ResKind::Global | ResKind::Buffer))
    {
        return Err(refuse());
    }
    let mut tables = plan.resources.iter().enumerate().filter(|(_, r)| r.kind == ResKind::ImageTable);
    let (res, table) = tables.next().ok_or_else(refuse)?;
    if tables.next().is_some() {
        return Err(refuse());
    }
    let table_pc = table.table.ok_or_else(refuse)?;
    let mut mimg = None;
    let mut reached_load = false;
    let user_end = spec.user_base.checked_add(spec.user_sgprs).ok_or_else(refuse)?;
    let mut known: BTreeSet<u16> = (spec.user_base..user_end).collect();
    let source = |ins: &Inst, operand: u16, known: &BTreeSet<u16>| {
        known.contains(&operand) || (128..=192).contains(&operand) || operand == crate::OP_LITERAL && ins.lit.is_some()
    };
    // RDNA2 ISA SOP1/SOP2 use full scalar words. Each operand must be a
    // proved user word, a prior definition, or an inline/literal constant.
    // After the table load, only the terminal table operation may consume
    // its T#. The load's normal offset calculation dominates the selector.
    for ins in &code[..code.len() - 1] {
        match (ins.enc, ins.name()) {
            (Enc::Sop1, Some("s_mov_b32")) if !reached_load && source(ins, ins.ssrc0(), &known) => {
                if ins.sdst() >= 102 { return Err(refuse()); }
                known.insert(u16::from(ins.sdst()));
            }
            (Enc::Sop2, Some("s_and_b32" | "s_or_b32" | "s_add_u32" | "s_lshl_b32" | "s_lshr_b32"))
                if !reached_load && source(ins, ins.ssrc0(), &known) && source(ins, ins.ssrc1(), &known) =>
            {
                if ins.sdst() >= 102 { return Err(refuse()); }
                known.insert(u16::from(ins.sdst()));
            }
            (Enc::Smem, Some("s_load_dwordx8" | "s_buffer_load_dwordx8"))
                if ins.pc == table_pc && (ins.smem_soffset() == crate::OP_NULL || source(ins, ins.smem_soffset(), &known)) =>
            {
                reached_load = true;
            }
            (Enc::Sopp, Some("s_waitcnt" | "s_nop")) => {}
            (Enc::Mimg, Some("image_load"))
                if reached_load && mimg.is_none() && plan.inst_res.get(&ins.pc).is_some_and(|&(index, _)| index == res) =>
            {
                mimg = Some(ins.pc);
            }
            _ => return Err(refuse()),
        }
    }
    let image_pc = mimg.ok_or_else(refuse)?;
    let frame = if subgroup_lanes == 0 { SgFrame::Exact32 } else { SgFrame::for_size(subgroup_lanes) };
    translate_inner::<true, false, true, _>(code, plan, spec, frame, subgroup_lanes, true, false, None, Some((table_pc, image_pc)), None, None, &[], NoEmissionVisits, &mut Observer(|_| {}))
}

/// Translates the same guest program to a private pipeline that binds its own
/// result buffer. The probe configuration never enters `Spec` or store keys.
pub fn translate_private_probe(code: &[Inst], plan: &Plan, spec: &Spec, frame: SgFrame, subgroup_lanes: u32, probe: PrivateProbe) -> R<Output> {
    translate_private_probe_with_texels(code, plan, spec, frame, subgroup_lanes, probe, &[])
}

/// The private set already has a view of one known numeric class. Use that
/// class for its texel variable, leaving the regular translator's bind word
/// and plain interface discovery unchanged.
pub fn translate_private_probe_with_texels(code: &[Inst], plan: &Plan, spec: &Spec, frame: SgFrame, subgroup_lanes: u32, probe: PrivateProbe, texel_classes: &[Option<NumClass>]) -> R<Output> {
    if spec.bindless || spec.batched || spec.addresses || spec.dump.is_some()
        || spec.pops_interlock || spec.outlier.is_some() || spec.probe.is_some()
        || !(1..=PRIVATE_PROBE_MAX_SLOTS).contains(&probe.slots)
        || probe.register_word >= 384 || !code.iter().any(|ins| ins.pc == probe.pc && !ins.is_endpgm())
    {
        return Err("private_probe_configuration_unproved".into());
    }
    translate_inner::<false, true, true, _>(code, plan, spec, frame, subgroup_lanes, true, false, None, None, None, Some(probe), texel_classes, NoEmissionVisits, &mut Observer(|_| {}))
}

struct EmissionModes {
    sg: Appends,
    sg_why: Option<&'static str>,
    lockstep: bool,
    wave_masks: bool,
    sg_waves: bool,
    sg_waves_why: Option<&'static str>,
}

#[inline(always)]
fn emission_modes<const REPLAY: bool, H: EmissionHook>(code: &[Inst], spec: &Spec, emission: &mut H) -> EmissionModes {
    emission_modes_for::<REPLAY, H>(code, spec, emission, false)
}

#[inline(always)]
fn emission_modes_for<const REPLAY: bool, H: EmissionHook>(code: &[Inst], spec: &Spec, emission: &mut H, prepared: bool) -> EmissionModes {
    // Wave-aggregated appends per subgroup: structured translations only
    // (each subgroup runs the appends' blocks together).
    let structured = uses_structured_body(code, spec);
    let (sg, sg_why) = match spec.sg_appends {
        false => (Appends::default(), None),
        true if !structured => (Appends::default(), Some("a dispatcher translation")),
        true => {
            let proof = subgroup_appends_with(code, spec, emission);
            let proof = emit::APPEND_ATTEMPT.native_result(0, emission, |evaluation| {
                emission_seal::append_attempt(evaluation, proof)
            });
            match proof {
                Ok(a) => (a, None),
                Err(why) => (Appends::default(), Some(why)),
            }
        }
    };
    let (lockstep, one_wave) = lockstep_mode::<REPLAY>(spec, code, &sg.ballots, emission, prepared);
    // Wave-mask mode for a single wave that reads a lane mask as a value
    // (a ballot it stores or counts); one that reads none runs on votes, as
    // several waves do: each vote one workgroup barrier at a lane-dependent
    // branch, `masked_skip` sparing most, against a ballot at every compare
    // whose mask reaches EXEC or a branch (single-wave passes 2.2x faster at
    // most, the same shots: FINDINGS.md 2026-11-03 early morning).
    let wave_masks = lockstep && one_wave && (prepared || REPLAY || wave_masks_wanted(spec.code_base, emission)) && crate::wavemask::reads_mask_values_except(code, spec.wave64, &sg.ballots);
    // (In wave-mask mode the appends are exact.)
    let sg_why = if wave_masks && !sg.leaders.is_empty() { Some("other masks read as values") } else { sg_why };
    let sg = if wave_masks { Appends::default() } else { sg };
    // Subgroup waves for the programs the runtime lists (`DS_SGWAVE`: others
    // too, by address), where the translation allows.
    let sg_waves_asked = spec.sg_waves || (!prepared && !REPLAY && sg_waves_wanted(spec.code_base, emission));
    let sg_waves_why = if !sg_waves_asked {
        None
    } else if !wave_masks {
        Some("not in wave-mask mode")
    } else {
        sg_waves_refusal(spec.stage, spec.wave64, code, structured)
    };
    let sg_waves = sg_waves_asked && sg_waves_why.is_none();
    EmissionModes { sg, sg_why, lockstep, wave_masks, sg_waves, sg_waves_why }
}

fn translate_emission<H: EmissionHook>(code: &[Inst], plan: &Plan, spec: &Spec, frame: SgFrame, subgroup_lanes: u32, strict_pops: bool, pops_memory_model: bool, emission: H) -> R<Output> {
    translate_inner::<false, false, false, _>(code, plan, spec, frame, subgroup_lanes, strict_pops, pops_memory_model, None, None, None, None, &[], emission, &mut Observer(|_| {}))
}

/// Replay-only entry for a versioned, already identified wave reduction candidate.
/// The result is the actual native builder output, including its first refusal.
pub fn translate_with_wave_witness(
    code: &[Inst], plan: &Plan, spec: &Spec, frame: SgFrame, subgroup_lanes: u32,
    pops_memory_model: bool, pc: u32, evaluation: &mut crate::seal::Evaluation<'_, crate::seal::On>,
) -> R<Output> {
    let emission = emit::WaveReduction { pc, evaluation: Some(evaluation) };
    translate_emission(code, plan, spec, frame, subgroup_lanes, true, pops_memory_model, emission)
}

type LoweringCheck<P, A, R> = fn(&mut Evaluation<'_, P>, A) -> R;

#[inline(always)]
fn adopt_lowering<P: EvaluationPolicy, R>(evaluation: &mut Evaluation<'_, P>, result: R) -> R {
    crate::consume_decision!(P, evaluation, "translation.lowering.consume", result)
}

/// Replay runs the normal builder with a scoped input for each selected guard.
pub fn translate_lowering_sealed<const REPLAY: bool>(
    code: &[Inst], plan: &Plan, spec: &Spec, frame: SgFrame, subgroup_lanes: u32,
    pops_memory_model: bool, batch: &mut WitnessBatch,
    provide: impl FnMut(&'static str, Option<u32>) -> Option<Input>,
    wave_inputs: impl FnMut(u32) -> Vec<(&'static str, Input)>,
    visit: impl FnMut(what_if::Visit),
) -> R<Output> {
    translate_lowering_inputs_sealed::<REPLAY>(
        code, plan, spec, frame, subgroup_lanes, pops_memory_model, batch, provide, |_| Vec::new(),
        wave_inputs, visit,
    )
}

pub fn translate_lowering_inputs_sealed<const REPLAY: bool>(
    code: &[Inst], plan: &Plan, spec: &Spec, frame: SgFrame, subgroup_lanes: u32,
    pops_memory_model: bool, batch: &mut WitnessBatch,
    mut provide: impl FnMut(&'static str, Option<u32>) -> Option<Input>,
    related: impl FnMut(&Input) -> Vec<Input>,
    wave_inputs: impl FnMut(u32) -> Vec<(&'static str, Input)>,
    visit: impl FnMut(what_if::Visit),
) -> R<Output> {
    let summary = provide("shader.translation.inputs:-", Some(0));
    let visit = std::cell::RefCell::new(visit);
    emission_seal::evaluate_translation(batch, summary, |batch| translate_with_checks(
        code,
        plan,
        spec,
        frame,
        subgroup_lanes,
        true,
        pops_memory_model,
        emit::SealedLowering {
            batch, provide, related, wave_inputs, prepared_reads: None,
            visit: |row| visit.borrow_mut()(row),
        },
        &mut Observer::<REPLAY, _>(|row| visit.borrow_mut()(row)),
    ))
}

pub(crate) fn translate_with_checks<const REPLAY: bool, H: EmissionHook>(
    code: &[Inst], plan: &Plan, spec: &Spec, frame: SgFrame, subgroup_lanes: u32,
    strict_pops: bool, pops_memory_model: bool, emission: H,
    observer: &mut Observer<REPLAY, impl FnMut(Visit)>,
) -> R<Output> {
    translate_inner::<false, false, REPLAY, _>(code, plan, spec, frame, subgroup_lanes, strict_pops,
        pops_memory_model, None, None, None, None, &[], emission, observer)
}

#[derive(Clone, Copy)]
struct PreparedOptions<'a> {
    subgroup_aggregation: bool,
    selected_lod: Option<&'a lodfeed::SelectedLayout>,
}

fn translate_inner<const TABLE_PROBE: bool, const PRIVATE_PROBE: bool, const REPLAY: bool, H: EmissionHook>(
    code: &[Inst], plan: &Plan, spec: &Spec, frame: SgFrame, subgroup_lanes: u32,
    strict_pops: bool, pops_memory_model: bool, preparation: Option<PreparedOptions<'_>>, table_probe: Option<(u32, u32)>, table_probe_bits: Option<(mem::TableProbeBits, &mut Vec<TableLookupSite>, TableProbeDrawIndex, u32)>,
    private_probe: Option<PrivateProbe>,
    texel_classes: &[Option<NumClass>],
    mut emission: H,
    observer: &mut Observer<REPLAY, impl FnMut(Visit)>,
) -> R<Output> {
    let prepared = preparation.is_some();
    if !emission.evaluate("site.28840bfa027b.1", 0,
        |evaluation| emission_seal::program_extent(evaluation, code)) {
        return Err("empty program".into());
    }
    if let Some(a) = spec.vgprs && a.has_shared(spec.wave64) && !H::SHADOW && !shared_vgprs_untouched(code, a) {
        return Err(SHARED_VGPR_ACCESS.into());
    }
    // The diagnostic instantiation builds only to visit native predicates.
    // Policy refusals that leave the lowering operands intact need not stop
    // its private builder. It can never return a shader.
    if !emission.evaluate("site.934480649bdc.1", 0,
        |evaluation| emission_seal::address_mode(evaluation, spec)) && !H::SHADOW {
        return Err("GPU-resolved chains need device addresses (`Spec::addresses`)".into());
    }
    if let Some(r) = (0..plan.resources.len().min(64)).find(|&r| {
        !emit::RESOLVED_RESOURCE.native_guard(r as u32, &mut emission, |evaluation| emission_seal::resolved_resource(evaluation, plan, spec, r))
    }) && !H::SHADOW {
        return Err(format!("GPU-resolved resource {r} is not a read-only buffer"));
    }
    let probe_table = table_probe_bits.is_some();
    let mut draw_varying = None;
    let (pops_region, shadow_pops_missing) = if strict_pops {
        let prepared = emission.prepare_pops(code, spec);
        match emission.evaluate("shader.translation.inputs:translation_pops_sequence", 0,
            |evaluation| emission_seal::pops_preparation(evaluation, prepared)) {
            Ok(region) => (region, false),
            Err(_) if H::SHADOW => {
                emission.missing_builder_input("pops_protocol_region_unproved");
                (None, true)
            }
            Err(why) => return Err(why),
        }
    } else {
        (None, false)
    };
    if !shadow_pops_missing && !emit::POPS_ORDER.native_guard(0, &mut emission, |evaluation| emission_seal::pops_order(evaluation, pops_region, code, plan, spec)) && !H::SHADOW {
        return Err(pops::WAIT_SEQUENCE.into());
    }
    let needs_pops_memory = pops_region.is_some_and(pops::Region::uses_memory);
    if !shadow_pops_missing && !emit::POPS_MEMORY.native_guard_case(0, &mut emission,
        || emission_seal::domain::pops_memory_class(needs_pops_memory, pops_memory_model),
        |evaluation| emission_seal::pops_memory(evaluation, needs_pops_memory, pops_memory_model)) && !H::SHADOW {
        return Err(pops::MEMORY_UNOFFERED.into());
    }
    let lowered = pops_region.map(|r| r.body(code));
    let code = lowered.as_deref().unwrap_or(code);
    let mut b = Builder::new();
    // The mesh form needs SPIR-V 1.4 (SPV_EXT_mesh_shader; VK_EXT_mesh_shader requires VK_KHR_spirv_1_4).
    b.set_version(1, if matches!(spec.stage, Stage::MeshGs(_)) || uses_primitive_inputs(spec) { 4 } else { 3 });
    b.capability(Capability::Shader);
    if spec.stage == Stage::TessEval {
        b.capability(Capability::Tessellation);
    }
    b.capability(Capability::ImageQuery);
    b.capability(Capability::StorageImageWriteWithoutFormat);
    b.capability(Capability::StorageImageReadWithoutFormat);
    b.capability(Capability::Int64);
    b.capability(Capability::Sampled1D);
    b.capability(Capability::Image1D);
    b.capability(Capability::SampledCubeArray);
    b.capability(Capability::ImageCubeArray);
    b.capability(Capability::ImageGatherExtended);
    b.extension("SPV_KHR_storage_buffer_storage_class");
    // A bindless image table's refusals are appended to the GPU refusal ring through its device address.
    // A global pointer with no proven extent is bound as far as the arena holds memory behind it, and an access past that appends a
    // HOLE to the ring (`ring::CODE_GLOBAL_OUT_OF_EXTENT`) instead of reading 0 unseen (fixed layout with addresses only).
    // A buffer read or written by address names a lane that leaves the bytes of a V# that does not check the byte offset too
    // (`ring::CODE_BUFFER_UNCHECKED_OUT_OF_EXTENT`): which V# that is is known only when the command runs.
    let ring_writes = !TABLE_PROBE && emission_ring_writes(plan, spec);
    // A batched translation's commands share one dispatch: its push constants cannot name one command's sequence number.
    if !emit::RING_BATCHED.native_guard(0, &mut emission, |evaluation| emission_seal::ring_batched(evaluation, ring_writes, spec)) && !H::SHADOW {
        return Err("a bindless image table is not a batched translation's (the refusal ring's push constants name one command)".into());
    }
    // The fixed layout (`Spec::bindless`): the SGPR data is read by its device address from the push constants.
    if !emit::FIXED_BATCHED.native_guard_case(0, &mut emission,
        || emission_seal::domain::fixed_batch_class(spec.bindless, spec.batched),
        |evaluation| emission_seal::fixed_batched(evaluation, spec)) && !H::SHADOW {
        return Err("layout_fixed_unsupported:batched".into());
    }
    if spec.addresses || ring_writes || spec.bindless {
        b.capability(Capability::PhysicalStorageBufferAddresses);
        b.extension("SPV_KHR_physical_storage_buffer");
    }
    let glsl = b.ext_inst_import("GLSL.std.450");
    let addressing = if spec.addresses || ring_writes || spec.bindless { spirv::AddressingModel::PhysicalStorageBuffer64 } else { spirv::AddressingModel::Logical };
    if needs_pops_memory {
        b.extension("SPV_KHR_vulkan_memory_model");
        b.capability(Capability::VulkanMemoryModel);
        b.capability(Capability::VulkanMemoryModelDeviceScope);
        b.memory_model(addressing, spirv::MemoryModel::Vulkan);
    } else {
        b.memory_model(addressing, spirv::MemoryModel::GLSL450);
    }
    let void = b.type_void();
    let bool_ = b.type_bool();
    let u32t = b.type_int(32, 0);
    let i32t = b.type_int(32, 1);
    let f32t = b.type_float(32, None);
    let u64t = b.type_int(64, 0);
    let v2f = b.type_vector(f32t, 2);
    let v3f = b.type_vector(f32t, 3);
    let v4f = b.type_vector(f32t, 4);
    let v2u = b.type_vector(u32t, 2);
    let v3u = b.type_vector(u32t, 3);
    let v4u = b.type_vector(u32t, 4);
    let v2i = b.type_vector(i32t, 2);
    let v3i = b.type_vector(i32t, 3);
    let v4i = b.type_vector(i32t, 4);
    let t = Types {
        bool_,
        void,
        u32: u32t,
        i32: i32t,
        f32: f32t,
        u64: u64t,
        v2f,
        v3f,
        v4f,
        v2u,
        v3u,
        v4u,
        v2i,
        v3i,
        v4i,
        fn_u32: b.type_pointer(None, StorageClass::Function, u32t),
        fn_bool: b.type_pointer(None, StorageClass::Function, bool_),
        sb_u32: b.type_pointer(None, StorageClass::StorageBuffer, u32t),
    };
    let sampler_ty = b.type_sampler();
    let EmissionModes { sg, sg_why, lockstep, wave_masks, sg_waves, sg_waves_why } = emission_modes_for::<REPLAY, _>(code, spec, &mut emission, prepared);
    // A wrapped interpolant channel (`PsWords::cyl_wrap`) is interpolated from the per-vertex values, which the device offers with
    // VK_KHR_fragment_shader_barycentric (`Spec::barycentric`) or through the geometry stage (`Spec::bary_gs`): a spec that asks for one with
    // neither is refused by name here, and one whose geometry-stage locations do not fit is refused below.
    if !emit::CYL_WRAP.native_guard_case(0, &mut emission, || emission_seal::domain::wrap_class(spec),
        |evaluation| emission_seal::cyl_wrap(evaluation, spec)) && !H::SHADOW {
        return Err(CYL_WRAP_UNOFFERED.to_string());
    }
    // The layout VGPRs of the pixel stage (`psinput`): which pair each interpolation reads, and the VGPRs the translation has no value for,
    // refused by name only where the program names one.
    let ps_layout = if spec.stage == Stage::Fragment { psinput::interp_pairs(code, spec)? } else { psinput::PsLayout::default() };
    if spec.stage == Stage::Fragment && !H::SHADOW {
        if let Some(name) = psinput::layout_refusal(spec, &ps_layout) {
            return Err(name.to_string());
        }
    }
    let frag = spec.stage == Stage::Fragment;
    // Route B (`psinput`): a Location read by interpolations of different pairs, or by an unproven VSRC, is read per vertex.
    let classes = if frag { psinput::location_classes(code, spec, &ps_layout) } else { Default::default() };
    let route_b: BTreeSet<u32> = classes.iter().filter(|(_, c)| psinput::route_b(c)).map(|(&l, _)| l).collect();
    let mut pv_locs = if (spec.barycentric || spec.bary_gs) && frag { per_vertex_locations(code, spec) } else { BTreeSet::new() };
    if spec.barycentric || spec.bary_gs {
        pv_locs.extend(route_b.iter().copied());
    }
    // A pair that is not the perspective centre in a Location that needs the per-vertex values has no value without them (the old form read
    // every pair as the centre's perspective): refused by name on a device without them.
    if frag && !(spec.barycentric || spec.bary_gs) && !H::SHADOW {
        let off_center = classes.iter().any(|(_, c)| psinput::route_b(c) && c.iter().any(|k| k.is_some_and(|b| b != 1)));
        if off_center {
            return Err(psinput::INTERP_LOCATION_UNOFFERED.to_string());
        }
    }
    let wants_bary = frag && psinput::needs_barycentrics(&ps_layout);
    let bary_io = if spec.bary_gs && !spec.barycentric && (!pv_locs.is_empty() || wants_bary) { bary_gs_io(code, spec, &pv_locs) } else { None };
    // (Too few free locations for the geometry shader: vertex 0's values.)
    let pv_locs = if spec.barycentric || bary_io.is_some() { pv_locs } else { BTreeSet::new() };
    // The values the stage builds for the CENTROID and SAMPLE pairs: read as data, or by an interpolation of a per-vertex Location.
    let mut pair_values = ps_layout.data & psinput::OFF_CENTER_BITS;
    if frag {
        for i in code.iter().filter(|i| i.enc == Enc::Vintrp && i.op <= 1) {
            if let (Some(bit), Some((loc, false))) = (ps_layout.pair_at(i.pc), attr_location(spec, i.intrp_attr())) {
                if pv_locs.contains(&loc) {
                    pair_values |= (1 << bit) & psinput::OFF_CENTER_BITS;
                }
            }
        }
    }
    let loc_pair: BTreeMap<u32, u8> =
        classes.iter().filter(|(l, _)| !pv_locs.contains(l)).filter_map(|(&l, c)| psinput::route_a_pair(c).map(|b| (l, b))).collect();
    let isa_locs: BTreeSet<u32> =
        classes.iter().filter(|(l, c)| pv_locs.contains(l) && !(c.len() == 1 && c.contains(&Some(1)))).map(|(&l, _)| l).collect();
    if frag && wants_bary && !(spec.barycentric || bary_io.is_some()) && !H::SHADOW {
        // The pair values and the pull model interpolate Vulkan's barycentrics: a device report that offers neither route (or whose
        // geometry-stage locations do not fit) refuses by name. A one-sample stage keeps the centre values it has always had for a pair.
        if ps_layout.vgpr_named >> 3 & 1 != 0 {
            return Err(psinput::PULL_MODEL_UNOFFERED.to_string());
        }
        if spec.sample_mode != SampleMode::Single {
            return Err(psinput::INTERP_LOCATION_UNOFFERED.to_string());
        }
    }
    // A wrapped channel or a passthrough input has no value without the per-vertex values: never the faceted fallback (vertex 0's value). The
    // device offers them with `Spec::barycentric`, or with `Spec::bary_gs` when the geometry-stage route's locations fit (`bary_gs_io`).
    if spec.stage == Stage::Fragment && !(spec.barycentric || bary_io.is_some()) && !H::SHADOW {
        let needed = wrapped_or_passthrough_locations(code, spec);
        if !needed.is_empty() {
            let wrapped = code.iter().filter_map(interp_attr_of).any(|attr| {
                attr_location(spec, attr).is_some_and(|(_, flat)| !flat) && spec.ps_words.wrap_of(attr) != 0
            });
            return Err(if wrapped { CYL_WRAP_UNOFFERED } else { PASSTHROUGH_UNOFFERED }.to_string());
        }
    }
    // A smooth 16-bit input needs the per-vertex values; never a faceted fallback.
    if frag && !(spec.barycentric || bary_io.is_some()) && !H::SHADOW && !fp16_smooth_locations(code, spec).is_empty() {
        return Err(FP16_UNOFFERED.to_string());
    }
    // The threads of the group (a compute stage): the lane identity and the padding below are by it.
    let group_threads: u64 = spec.cs_local_size.iter().map(|&x| u64::from(x.max(1))).product();
    let lanes = u64::from(frame.lanes());
    let partial = group_threads % lanes != 0;
    let lane_identity = spec.lane_identity && spec.stage == Stage::Compute && !sg_waves;
    let mut tr = T {
        b,
        t,
        glsl,
        spec,
        strict_pops,
        pops_region,
        plan,
        sgpr: 0,
        vgpr: 0,
        sregs: Vec::new(),
        vregs: Vec::new(),
        active_cache: None,
        scc: 0,
        consts: HashMap::default(),
        interface: Vec::new(),
        sgpr_data: 0,
        sgpr_ub: None,
        sgpr_base: None,
        sgpr_hoist: None,
        sgpr_addr: None,
        load_offsets: load_offsets(plan),
        res_info: res_info_offset(plan),
        code_base_at: code_base_offset(plan),
        buffers: HashMap::default(),
        images: HashMap::default(),
        image_alts: HashMap::default(),
        image_class_alts: HashMap::default(),
        table_slot_pending: None,
        sampler_res: BTreeSet::new(),
        samplers: HashMap::default(),
        compare_sampler_vars: HashMap::default(),
        pairs: if spec.bindless { sampler_pairs(plan) } else { Vec::new() },
        sampler_array: None,
        sampler_ty,
        bindings: Vec::new(),
        next_binding: 0,
        out_pos: None,
        out_params: HashMap::default(),
        out_mrt: HashMap::default(),
        fold_second: None,
        fold_inputs: HashMap::default(),
        out_mrt_split: HashMap::default(),
        // A strict translation names no Location for a slot only a no-write export (`EXPORT_ENABLE_EMPTY_COLOR_NO_WRITE`) names, as the
        // draw's remap (`mrt_locations` over `Output::mrt_mask`) does not.
        mrt_at: mrt_locations(&spec.mrt, if strict_pops { mrt_exports_written(code) } else { mrt_exports(code) }),
        clip_var: None,
        cull_var: None,
        out_psize: None,
        out_layer: None,
        out_viewport: None,
        pos_seen: 0,
        out_depth: None,
        out_stencil: None,
        stencil_dropped: false,
        out_smask: None,
        aa_val: None,
        in_attrs: HashMap::default(),
        per_vertex_locs: pv_locs,
        per_vertex_in: HashMap::default(),
        ps_layout,
        loc_pair,
        isa_locs,
        pair_values,
        bary_vars: None,
        bary_io,
        per_vertex_gs: HashMap::default(),
        bary: None,
        frag_coord: None,
        point_coord: None,
        lds: None,
        spill: None,
        gds: None,
        marks: None,
        lane_id: None,
        local_index: None,
        mesh: None,
        mesh_cells: Vec::new(),
        xchg: None,
        xchg_first: None,
        uniformity: crate::uniform::analyze(code),
        lockstep: false,
        fmt_table: None,
        fmt_plan: None,
        raw_fn: None,
        raw_pack: [None; 5],
        ring_gate: None,
        ring_vals: None,
        ring_fn: None,
        undecided_fn: None,
        ring_caps: false,
        attr_vars: HashMap::default(),
        attr_alts: HashMap::default(),
        texel: HashMap::default(),
        texel_alts: HashMap::default(),
        rt_word3: None,
        buf_index_ok: None,
        swz: None,
        swz_side: false,
        vec_probe: false,
        addr_kinds: HashMap::default(),
        vote: None,
        vote_ctr: None,
        sync_starts: Vec::new(),
        sync_steps: None,
        lds_state: 0,
        lane_guard: false,
        masked_skips: 0,
        vcache: HashMap::default(),
        bitcasts: HashMap::default(),
        vcache_block: None,
        sg_lane_var: None,
        lane_slots: HashMap::default(),
        image_tables: HashMap::default(),
        ring_push: None,
        table_probe_address: None,
        table_probe_draw_index: None,
        ring_queue: None,
        table_offsets: HashMap::default(),
        // In wave-mask mode lane reads and elections are exact.
        first_lane: Vec::new(),
        own_lane_reads: if wave_masks { BTreeSet::new() } else { atomic_result_reads(code).into_iter().filter(|pc| !sg.results.contains(pc)).collect() },
        elections: if wave_masks { HashMap::default() } else { lane0_elections(code, spec).into_iter().filter(|(pc, _)| !sg.lane0_compares.contains(pc)).collect() },
        sg,
        leader: None,
        known_active: crate::HashSet::default(),
        // (A wave64 pixel shader runs each subgroup as a wave of its own: [`waveor`].)
        or_reads: if spec.stage == Stage::Fragment && spec.wave64 && !sg_waves && !wave_masks && frame == SgFrame::Exact32 { emission.wave_or_reads(code) } else { HashMap::default() },
        emission,
        scalar_only: 0,
        unchecked_res: 0,
        cur_pc: 0,
        in_locs: 0,
        wave_masks,
        sg_waves,
        identity: lane_identity && (!partial || spec.lane_pad),
        identity_unproven: lane_identity && partial && !spec.lane_pad,
        frame,
        subgroup_lanes,
        pad_threads: if lane_identity && spec.lane_pad && partial { group_threads.next_multiple_of(lanes) as u32 } else { 0 },
        cs_partial: None,
        cs_partial_on: false,
        cs_early_exit: false,
        cs_two_bodies: false,
        cs_tail_entry: None,
        work_item: None,
        prepared,
        subgroup_aggregation: preparation.is_none_or(|options| options.subgroup_aggregation),
        selected_lod: preparation.and_then(|options| options.selected_lod),
        complete: if wave_masks { crate::wavemask::complete_masks(code, spec.wave64) } else { Default::default() },
        own_bit: None,
        warnings: Vec::new(),
        fm: Default::default(),
        params: 0,
        mrt_mask: 0,
        pc_var: 0,
        probe_var: None,
        watchdog: None,
        loop_ctr: None,
        dump_buf: None,
        table_probe,
        table_probe_output: None,
        private_probe,
        private_probe_slot: None,
        lod_stats_var: None,
        helper_var: None,
        wg_id: None,
        vertex_ids: None,
        tess_words: None,
        ring_bases: [None; 2],
        sb_struct: None,
        buffer_binding: HashMap::default(),
        buffer_views: HashMap::default(),
        view_structs: HashMap::default(),
        buffer_res: HashMap::default(),
        addr_info_at: addr_info_offset(plan),
        addr_vals: HashMap::default(),
        zero_addr: None,
        batch_wg: None,
        pt_addr: None,
        rt_vsharp: None,
        consts64: HashMap::default(),
    };
    sgframe::note_lane_modes(&mut tr);
    let sg_why = emit::APPEND_FALLBACK.native_option(0, &mut tr.emission, true, |evaluation| {
        emission_seal::append_fallback(evaluation, sg_why)
    });
    if let Some(why) = sg_why {
        tr.warn(format!("wave-aggregated appends left as they were ({why})"));
    }
    let sg_waves_why = emit::SG_WAVE_FALLBACK.native_option(0, &mut tr.emission, true, |evaluation| {
        emission_seal::wave_fallback(evaluation, sg_waves_why)
    });
    if let Some(why) = sg_waves_why {
        tr.warn(format!("subgroup waves left out ({why})"));
    }
    let elected = tr.elections.keys().copied().collect();
    if let Some(elected) = emit::ELECTION_FALLBACK.native_option(0, &mut tr.emission, true, |evaluation| {
        emission_seal::election_fallback(evaluation, elected)
    }) {
        for pc in elected {
            tr.warn(format!("{pc:#x}: lane-0 election of a wave-aggregated atomic taken by every lane (each appends itself)"));
        }
    }
    // SGPR data buffer (binding base + 0).
    let presence = spec.stage == Stage::Fragment && spec.ps_inputs.iter().any(|i| i.by_presence().is_some());
    let stored_dwords = clip_data_dwords(plan, spec.bindless, spec.clip_planes) + u32::from(presence);
    // A vertex stage with a vertex form block has the block after the clip control: the data is that much longer, and the stage keeps the
    // kind of buffer (uniform or storage) its stored form has.
    let sgpr_dwords = if spec.stage == Stage::Vertex && spec.pa_form.vertex_part() { stored_dwords.max(vertex_form_info_offset(plan, spec.bindless) + VERTEX_FORM_DWORDS) } else { stored_dwords };
    let window = !spec.bindless && spec.sgpr_ubo == 3 && spec.batched && spec.stage == Stage::Compute;
    let ubo = window || (!spec.bindless && spec.sgpr_ubo & 1 == 1 && !spec.batched && spec.sgpr_pc.is_none() && stored_dwords <= SGPR_UBO_MAX_DWORDS);
    if spec.bindless {
        // The fixed layout: no descriptor, the data is at the address the push constants hold (listed with no binding slot, as an
        // address-form buffer is).
        tr.bindings.push(Binding { binding: u32::MAX, kind: BindingKind::SgprData });
    } else {
        let sd = if ubo { tr.sgpr_ubo_var(if window { SGPR_WINDOW_DWORDS } else { sgpr_dwords }) } else { tr.sb_var() };
        let bnd = tr.alloc_binding(if ubo { BindingKind::SgprUniform } else { BindingKind::SgprData });
        tr.decorate_binding(sd, bnd);
        if !ubo && (spec.addresses || spec.sgpr_ubo != 0) {
            // Read-only: its loads need not wait for device-pointer stores.
            tr.b.decorate(sd, Decoration::NonWritable, []);
        }
        tr.sgpr_data = sd;
        if ubo {
            tr.sgpr_ub = Some(tr.b.type_pointer(None, StorageClass::Uniform, tr.t.u32));
        }
    }
    if spec.bindless {
        // A binding of the old per-program set has no place in the fixed layout: refused by name, never bound as a guess.
        let refusal = emit::fixed_inputs(code, spec, plan, &mut tr.emission);
        if let Some(why) = refusal && !H::SHADOW {
            return Err(format!("layout_fixed_unsupported:{why}"));
        }
    }
    if !spec.bindless && code.iter().any(|i| i.enc == Enc::Ds && i.ds_gds()) {
        let v = tr.sb_var();
        let bnd = tr.alloc_binding(BindingKind::Gds);
        tr.decorate_binding(v, bnd);
        tr.gds = Some(v);
    }
    if !spec.bindless && spec.write_marks && plan.resources.iter().any(|r| r.written) {
        let v = tr.sb_var();
        let bnd = tr.alloc_binding(BindingKind::Marks);
        tr.decorate_binding(v, bnd);
        tr.marks = Some(v);
    }
    // Only test builds cap loops (feature `loop-watchdog`): a default build translates every loop as the game wrote
    // it, and a loop that never ends is the driver's device loss.
    #[cfg(feature = "loop-watchdog")]
    if !spec.bindless && code.iter().any(|i| i.branch_target().is_some_and(|t| t <= i.pc)) {
        let v = tr.sb_var();
        let bnd = tr.alloc_binding(BindingKind::Watchdog);
        tr.decorate_binding(v, bnd);
        tr.watchdog = Some(v);
    }
    if !spec.bindless && (PRIVATE_PROBE || preflight::debug_binding(spec)) {
        let v = tr.sb_var();
        let bnd = tr.alloc_binding(BindingKind::Debug);
        tr.decorate_binding(v, bnd);
        tr.dump_buf = Some(v);
    }
    if TABLE_PROBE {
        let v = tr.sb_var();
        let binding = tr.alloc_binding(BindingKind::Debug);
        tr.decorate_binding(v, binding);
        tr.table_probe_output = Some(v);
    }
    if !spec.bindless && spec.lod_stats && code.iter().any(|i| i.name().is_some_and(|n| n.starts_with("image_sample"))) {
        let v = tr.sb_var();
        let bnd = tr.alloc_binding(BindingKind::LodStats);
        tr.decorate_binding(v, bnd);
        tr.lod_stats_var = Some(v);
    }
    // Images whose instructions select a mip level (bound one view per level
    // when they are storage images).
    let mip_res = mip_resources(code, plan);
    // The resources a class-agnostic spec may name (`NumClass::Any`), found only when the spec has one.
    let agnostic: BTreeSet<usize> = if spec.resources.iter().any(|r| matches!(r, ResSpec::Image { class: NumClass::Any, .. })) {
        class_agnostic_images(code, plan).into_iter().collect()
    } else {
        BTreeSet::new()
    };
    // Resource bindings in plan order.
    for (i, r) in plan.resources.iter().enumerate() {
        let image = tr.emission.evaluate("site.b126851277fc.1", i as u64,
            |evaluation| emission_seal::image_specialization(evaluation, r.kind, spec, i));
        match (r.kind, image) {
            (ResKind::Buffer | ResKind::Global, _) if spec.addresses => {
                // A placeholder id in place of a variable (`T::buffer_res`).
                let v = tr.b.id();
                tr.bindings.push(Binding { binding: u32::MAX, kind: BindingKind::Address(i) });
                tr.buffer_res.insert(v, i);
                tr.buffers.insert(i, v);
            }
            (ResKind::Buffer | ResKind::Global, _) => {
                let v = tr.sb_var();
                let bnd = tr.alloc_binding(BindingKind::Buffer(i));
                tr.decorate_binding(v, bnd);
                // Vector views of the same binding alias it.
                tr.b.decorate(v, Decoration::Aliased, []);
                tr.buffer_binding.insert(v, bnd);
                tr.buffers.insert(i, v);
            }
            (ResKind::Image, Some(ResSpec::Image { dim: ImageDim::D3OrD2, class, depth })) if !r.written => {
                let (class, depth) = (*class, *depth);
                if !tr.emission.evaluate("site.a6e25b9f7e42.1", i as u64,
                    |evaluation| emission_seal::runtime_image_class(evaluation, class)) {
                    if H::SHADOW {
                        tr.emission.missing_builder_input("runtime_image_number_class_unproved");
                        continue;
                    }
                    return Err(format!("image resource {i}: a class-agnostic spec on a run-time dimension"));
                }
                let sampled_ty = match class {
                    NumClass::Float => tr.t.f32,
                    NumClass::Sint => tr.t.i32,
                    NumClass::Uint => tr.t.u32,
                    NumClass::Any => unreachable!("checked runtime image class"),
                };
                for (alt, sd, dim) in [(false, spirv::Dim::Dim3D, ImageDim::D3), (true, spirv::Dim::Dim2D, ImageDim::D2)] {
                    let img_ty = tr.b.type_image(sampled_ty, sd, 0, 0, 0, 1, spirv::ImageFormat::Unknown, None);
                    let kind = if alt { BindingKind::ImageAlt(i) } else { BindingKind::Image(i) };
                    let (v, bind) = if tr.spec.bindless {
                        let binding = bindless_sampled_binding(bindless_dim(dim), class);
                        let v = tr.bindless_array(img_ty, binding);
                        tr.bindings.push(Binding { binding, kind });
                        (v, Some(bind_info_offset(plan) + BIND_INFO_DWORDS * i as u32 + alt as u32))
                    } else {
                        let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, img_ty);
                        let v = tr.global_var(pt, StorageClass::UniformConstant);
                        let bnd = tr.alloc_binding(kind);
                        tr.decorate_binding(v, bnd);
                        (v, None)
                    };
                    let res = ImageRes { var: v, img_ty, dim, class, storage: false, depth, mips: false, bind };
                    if alt {
                        tr.image_alts.insert(i, res);
                    } else {
                        tr.images.insert(i, res);
                    }
                }
            }
            (ResKind::Image, Some(ResSpec::Image { dim, class, depth })) => {
                let (dim, class, depth) = (*dim, *class, *depth);
                let any = class == NumClass::Any;
                if !emit::IMAGE_CLASS.native_guard(i as u32, &mut tr.emission, |evaluation| emission_seal::image_class(evaluation, class, dim, || agnostic.contains(&i))) {
                    if H::SHADOW {
                        tr.emission.missing_builder_input("image_number_class_unproved");
                        continue;
                    }
                    return Err(format!("image resource {i}: a class-agnostic spec on an image the code samples, or a run-time dimension"));
                }
                // 1D images are 2D images of height 1 on the host (so they can
                // alias other images); coordinates get a zero y component.
                let (sd, arrayed, ms) = match dim {
                    ImageDim::D1 | ImageDim::D2 => (spirv::Dim::Dim2D, 0, 0),
                    ImageDim::D3 | ImageDim::D3OrD2 => (spirv::Dim::Dim3D, 0, 0),
                    ImageDim::Cube => (spirv::Dim::DimCube, 0, 0),
                    ImageDim::CubeArray => (spirv::Dim::DimCube, 1, 0),
                    ImageDim::D1Array | ImageDim::D2Array => (spirv::Dim::Dim2D, 1, 0),
                    ImageDim::D2Msaa => (spirv::Dim::Dim2D, 0, 1),
                    ImageDim::D2MsaaArray => (spirv::Dim::Dim2D, 1, 1),
                };
                let storage = r.written;
                let mips = storage && spec.mip_views && mip_res.contains(&i);
                // One variable of the resource's class, or (`NumClass::Any`) one of each class: on one binding of the push set, or
                // (the bindless table) each on its own class's array, the draw filling the array of the bound T#'s class.
                let classes: &[NumClass] = if any { &[NumClass::Float, NumClass::Sint, NumClass::Uint] } else { std::slice::from_ref(&class) };
                let mut made: Vec<ImageRes> = Vec::with_capacity(3);
                let mut bnd = None;
                for &class in classes {
                    let sampled_ty = emit::image_sample_type(class, &tr.t, i, &mut tr.emission)?;
                    // An image the code applies atomics to is declared with the 32-bit one-component integer format its sampled
                    // type names (Vulkan, "Image Format" of OpTypeImage in the SPIR-V environment: OpImageTexelPointer needs
                    // R32ui, R32i or R32f). The class is the one the atomics need (`MimgFacts::atomic`) and the T# of the
                    // bound image has to be of it: a 32-bit one-component integer format.
                    let format = match (storage && r.atomic && !mips, class) {
                        (true, NumClass::Uint) => spirv::ImageFormat::R32ui,
                        (true, NumClass::Sint) => spirv::ImageFormat::R32i,
                        _ => spirv::ImageFormat::Unknown,
                    };
                    let img_ty = tr.b.type_image(sampled_ty, sd, 0, arrayed, ms, if storage { 2 } else { 1 }, format, None);
                    if storage && ms == 1 {
                        // SPIR-V, capabilities: `StorageImageMultisample` allows an `OpTypeImage` with MS = 1 and Sampled = 2, `ImageMSArray` one that is also
                        // arrayed; the Vulkan SPIR-V environment asks `shaderStorageImageMultisample` of both (`offer.rs`, the capability rules). Declared once.
                        let caps = [Capability::StorageImageMultisample, Capability::ImageMSArray];
                        for cap in &caps[..if arrayed == 1 { 2 } else { 1 }] {
                            let declared = tr.b.module_ref().capabilities.iter().any(|c| matches!(c.operands.first(), Some(Operand::Capability(x)) if x == cap));
                            if !declared {
                                tr.b.capability(*cap);
                            }
                        }
                    }
                    let var_ty = if mips {
                        // Indexed by each lane's mip operand.
                        tr.b.extension("SPV_EXT_descriptor_indexing");
                        tr.b.capability(Capability::ShaderNonUniform);
                        tr.b.capability(Capability::StorageImageArrayNonUniformIndexing);
                        let n = tr.u(MIP_VIEWS);
                        tr.b.type_array(img_ty, n)
                    } else {
                        img_ty
                    };
                    let kind = if mips {
                        BindingKind::StorageImageMips(i)
                    } else if storage {
                        BindingKind::StorageImage(i)
                    } else {
                        BindingKind::Image(i)
                    };
                    let (v, bind) = if tr.spec.bindless {
                        let d = bindless_dim(dim);
                        let binding = if storage { bindless_storage_binding(d, class) } else { bindless_sampled_binding(d, class) };
                        let v = tr.bindless_array(img_ty, binding);
                        tr.bindings.push(Binding { binding, kind });
                        if mips {
                            // One storage view per mip level, each an element of the table's storage array: the mip block holds
                            // their indices, the level selects the dword (`mem::mip_view`).
                            tr.b.extension("SPV_EXT_descriptor_indexing");
                            tr.b.capability(Capability::ShaderNonUniform);
                            tr.b.capability(Capability::StorageImageArrayNonUniformIndexing);
                            (v, Some(mip_block_offset(plan) + MIP_VIEWS * mip_slot(plan, i)))
                        } else {
                            (v, Some(bind_info_offset(plan) + BIND_INFO_DWORDS * i as u32))
                        }
                    } else {
                        let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, var_ty);
                        let v = tr.global_var(pt, StorageClass::UniformConstant);
                        let b = *bnd.get_or_insert_with(|| tr.alloc_binding(kind));
                        tr.decorate_binding(v, b);
                        if any {
                            tr.b.decorate(v, Decoration::Aliased, []);
                        }
                        (v, None)
                    };
                    made.push(ImageRes { var: v, img_ty, dim, class, storage, depth, mips, bind });
                }
                tr.images.insert(i, made[0]);
                if any {
                    tr.image_class_alts.insert(i, [made[1], made[2]]);
                }
            }
            (ResKind::Sampler, _) => {
                // Bound at first use (`sampler_var`), plain or comparing.
                tr.sampler_res.insert(i);
            }
            (ResKind::ImageTable, Some(ResSpec::Image { dim, class, .. })) => {
                if !lodfeed::table_admitted(r, i, tr.spec.lod_stats, observer, &mut tr.emission) {
                    if H::SHADOW {
                        tr.emission.missing_builder_input("storage_image_table_unsupported");
                        continue;
                    }
                    return Err(format!("image table {i} is written (storage tables unsupported)"));
                }
                let (dim, class) = (*dim, *class);
                if !tr.emission.evaluate("site.991d33a4b47b.1", i as u64,
                    |evaluation| emission_seal::table_class(evaluation, class, tr.spec.bindless)) {
                    if H::SHADOW {
                        tr.emission.missing_builder_input("image_table_class_unproved_for_binding_form");
                        continue;
                    }
                    return Err(format!("image table {i}: a class-agnostic spec on a table (not in the bindless form)"));
                }
                let sampled_ty = match class {
                    NumClass::Float => tr.t.f32,
                    NumClass::Sint => tr.t.i32,
                    NumClass::Uint => tr.t.u32,
                    // The bindless form's one table: the entry names its class (below).
                    NumClass::Any => tr.t.f32,
                };
                let (sd, arrayed) = match dim {
                    ImageDim::D1 | ImageDim::D2 | ImageDim::D2Msaa => (spirv::Dim::Dim2D, 0),
                    ImageDim::D3 | ImageDim::D3OrD2 => (spirv::Dim::Dim3D, 0),
                    ImageDim::Cube => (spirv::Dim::DimCube, 0),
                    ImageDim::CubeArray => (spirv::Dim::DimCube, 1),
                    ImageDim::D1Array | ImageDim::D2Array | ImageDim::D2MsaaArray => (spirv::Dim::Dim2D, 1),
                };
                tr.b.extension("SPV_EXT_descriptor_indexing");
                tr.b.capability(Capability::ShaderNonUniform);
                tr.b.capability(Capability::SampledImageArrayNonUniformIndexing);
                if tr.spec.bindless {
                    // The entries are indices into the bindless table's array of this view kind (the table block holds
                    // one per entry); the array is the same one a plain image of the kind is an element of.
                    if !emit::TABLE_DIMENSION.native_guard(i as u32, &mut tr.emission, |evaluation| emission_seal::table_dimension(evaluation, dim, tr.spec.bindless)) {
                        if H::SHADOW {
                            tr.emission.missing_builder_input("image_table_dimension_unproved_for_binding_form");
                            continue;
                        }
                        return Err(format!("image table {i} is a 3D-or-2D view (not in the bindless form)"));
                    }
                    let ms = u32::from(matches!(dim, ImageDim::D2Msaa | ImageDim::D2MsaaArray));
                    // A table of no one class (`NumClass::Any`): one array of each class, and each entry of the table block names the
                    // array its view is in (`TABLE_CLASS_SHIFT`), so one translation serves a table of any classes; else the one array.
                    let classes: &[NumClass] = if class == NumClass::Any { &[NumClass::Float, NumClass::Sint, NumClass::Uint] } else { std::slice::from_ref(&class) };
                    let mut made: Vec<ImageRes> = Vec::with_capacity(3);
                    for &class in classes {
                        let sampled_ty = match class {
                            NumClass::Sint => tr.t.i32,
                            NumClass::Uint => tr.t.u32,
                            _ => tr.t.f32,
                        };
                        let img_ty = tr.b.type_image(sampled_ty, sd, 0, arrayed, ms, 1, spirv::ImageFormat::Unknown, None);
                        let binding = bindless_sampled_binding(bindless_dim(dim), class);
                        let v = tr.bindless_array(img_ty, binding);
                        tr.bindings.push(Binding { binding, kind: BindingKind::ImageArray(i) });
                        made.push(ImageRes { var: v, img_ty, dim, class, storage: false, depth: false, mips: false, bind: None });
                    }
                    tr.images.insert(i, made[0]);
                    if made.len() == 3 {
                        tr.image_class_alts.insert(i, [made[1], made[2]]);
                    }
                    let load = emit::TABLE_LOAD_FIXED.native_result(i as u32, &mut tr.emission, |evaluation| emission_seal::table_load_fixed(evaluation, r));
                    if H::SHADOW && load.is_err() {
                        tr.images.remove(&i);
                        tr.image_class_alts.remove(&i);
                        tr.emission.missing_builder_input("image_table_load_origin_unproved");
                        continue;
                    }
                    let load = load?;
                    tr.image_tables.insert(i, load);
                    continue;
                }
                let img_ty = tr.b.type_image(sampled_ty, sd, 0, arrayed, 0, 1, spirv::ImageFormat::Unknown, None);
                let n = tr.u(IMAGE_TABLE_LEN);
                let arr = tr.b.type_array(img_ty, n);
                let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, arr);
                let v = tr.global_var(pt, StorageClass::UniformConstant);
                let bnd = tr.alloc_binding(BindingKind::ImageArray(i));
                tr.decorate_binding(v, bnd);
                tr.images.insert(i, ImageRes { var: v, img_ty, dim, class, storage: false, depth: false, mips: false, bind: None });
                let load = emit::TABLE_LOAD_PUSH.native_result(i as u32, &mut tr.emission, |evaluation| emission_seal::table_load_push(evaluation, r));
                if H::SHADOW && load.is_err() {
                    tr.images.remove(&i);
                    tr.emission.missing_builder_input("image_table_load_origin_unproved");
                    continue;
                }
                tr.image_tables.insert(i, load?);
            }
            (ResKind::Image | ResKind::ImageTable, _) if H::SHADOW => {
                tr.emission.missing_builder_input("image_specialization_unobserved");
            }
            (ResKind::Image | ResKind::ImageTable, _) => return Err(format!("image resource {i} has no specialization")),
        }
    }
    if tr.spec.addresses && tr.spec.bindless && tr.spec.resources.iter().any(|r| matches!(r, ResSpec::Buffer { format: FORMAT_NATIVE, .. })) {
        tr.raw_fn = Some(mem::raw_load_function(&mut tr)?);
        if tr.spec.stage == Stage::Compute {
            mem::raw_pack_functions(&mut tr, code)?;
        }
    }
    // The refusal ring's one function (a program with sites calls it from each).
    if ring_writes {
        let ring = mem::ring_name_function(&mut tr)?;
        tr.ring_fn = Some(ring);
        // Three buffer instructions amortize the shared body even for two-field accesses.
        // Count distinct instruction PCs in the existing plan, independent of device or instrumentation.
        if spec.addresses && plan.inst_res.values()
            .filter(|&&(r, _)| plan.resources.get(r).is_some_and(|res| res.kind == ResKind::Buffer))
            .nth(2).is_some()
        {
            tr.undecided_fn = Some(mem::undecided_function(&mut tr, ring)?);
        }
    }
    // The program's float mode: the refusals its value and code give (`floatmode`).
    floatmode::check_program(&mut tr, code);
    // Function.
    let fn_ty = tr.b.type_function(void, []);
    let func = e(tr.b.begin_function(void, None, spirv::FunctionControl::NONE, fn_ty))?;
    e(tr.b.begin_block(None))?;
    let arr_s = {
        let n = tr.u(128);
        tr.b.type_array(tr.t.u32, n)
    };
    let arr_v = {
        let n = tr.u(256);
        tr.b.type_array(tr.t.u32, n)
    };
    let p_arr_s = tr.b.type_pointer(None, StorageClass::Function, arr_s);
    let p_arr_v = tr.b.type_pointer(None, StorageClass::Function, arr_v);
    // Relative register addressing needs the files as arrays; otherwise
    // one variable per register (zero).
    let relative = code.iter().any(|i| i.name().is_some_and(|n| n.starts_with("s_movrel") || n.starts_with("v_movrel")));
    if relative || !spec.reg_vars {
        tr.sgpr = tr.b.variable(p_arr_s, None, StorageClass::Function, None);
        tr.vgpr = tr.b.variable(p_arr_v, None, StorageClass::Function, None);
    } else {
        let z = tr.u(0);
        tr.sregs = (0..128).map(|_| tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z))).collect();
        tr.vregs = (0..256).map(|_| tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z))).collect();
    }
    tr.scc = tr.b.variable(tr.t.fn_bool, None, StorageClass::Function, None);
    tr.pc_var = tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, None);
    if tr.watchdog.is_some() {
        let z = tr.u(0);
        tr.loop_ctr = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z)));
    }
    if tr.spec.probe.is_some() {
        let z = tr.u(0);
        tr.probe_var = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z)));
    }
    if PRIVATE_PROBE {
        let invalid = tr.u(u32::MAX);
        tr.private_probe_slot = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(invalid)));
    }
    let mut table_pcs: Vec<u32> = tr.image_tables.values().copied().collect();
    table_pcs.sort();
    table_pcs.dedup();
    for pc in table_pcs {
        let z = tr.u(0);
        let v = tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z));
        tr.table_offsets.insert(pc, v);
    }
    // Lockstep mode (see the module documentation).
    tr.lockstep = lockstep;
    // `Spec::partial_tail` honoured (decided here, before the entry EXEC bit is read for `known_active`; the push word is loaded below).
    tr.cs_partial_on = spec.partial_tail
        && spec.stage == Stage::Compute
        && spec.bindless
        && !spec.batched
        && spec.cs_local_size.iter().map(|&x| x.max(1)).product::<u32>() > 1;
    tr.cs_early_exit = tr.cs_partial_on && partial_tail::early_exit_ok(&tr, code);
    if tr.lockstep {
        // (Subgroup waves vote nowhere: no workgroup memory.)
        if !tr.sg_waves {
            let z = tr.u(0);
            tr.vote_ctr = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z)));
            let len = tr.u(6);
            let arr = tr.b.type_array(tr.t.u32, len);
            let pt = tr.b.type_pointer(None, StorageClass::Workgroup, arr);
            tr.vote = Some(tr.global_var(pt, StorageClass::Workgroup));
        }
        tr.uniformity.set_lockstep();
    }
    if tr.spec.resources.iter().any(|r| matches!(r, ResSpec::Buffer { format: FORMAT_RT, .. })) {
        let n = tr.u(128);
        let arr = tr.b.type_array(tr.t.u32, n);
        let entries: Vec<Word> = (0..128u16).map(|id| tr.u(rt_format_entry(id))).collect();
        let init = tr.b.constant_composite(arr, entries);
        let pt = tr.b.type_pointer(None, StorageClass::Private, arr);
        // (Module scope, with its initializer.)
        let id = tr.b.id();
        let inst = rspirv::dr::Instruction::new(spirv::Op::Variable, Some(pt), Some(id), vec![Operand::StorageClass(StorageClass::Private), Operand::IdRef(init)]);
        tr.b.module_mut().types_global_values.push(inst);
        tr.fmt_table = Some(id);
    }
    let format_plan = if tr.spec.resources.iter().any(|r| matches!(r, ResSpec::Buffer { format: FORMAT_NATIVE, .. })) {
        let format = fmtplan::format_plan_native(code, plan, tr.spec.stage == Stage::Vertex, &mut tr.emission);
        match tr.emission.evaluate("shader.translation.inputs:translation_format_plan", 0,
            |evaluation| emission_seal::format_plan_result(evaluation, format)) {
            Ok(form) => Some(form),
            Err(why) if H::SHADOW => {
                tr.emission.missing_builder_input(why);
                None
            }
            Err(why) => return Err(why.to_string()),
        }
    } else {
        None
    };
    if let Some(fp) = format_plan {
        // A texel access whose byte offset has a register part has only the raw side by byte position, which reads by device address: a
        // translation with no address block has no form for it (the view side cannot show it).
        if !emit::TEXEL_OFFSET.native_guard(0, &mut tr.emission, |evaluation| emission_seal::texel_offset(evaluation, &fp, tr.spec)) && !H::SHADOW {
            return Err(fmtplan::refusal::TEXEL_OFFSET_NOT_ELEMENT.to_string());
        }
        // Each vertex attribute is an input of the class the code uses its value as (Vulkan: the variable's numeric type must
        // match the attribute format's).
        for a in &fp.attrs {
            // An attribute past the device's vertex input Locations (`Spec::vertex_input_limit`) has no input variable: its load reads the
            // element by device address only (`mem::native_formatted`), so the stage needs the address block and the bind block.
            let past = tr.spec.vertex_input_limit.is_some_and(|limit| a.past(limit));
            if !emit::VERTEX_LIMIT.native_guard(a.pc, &mut tr.emission, |evaluation| emission_seal::vertex_limit(evaluation, past, tr.spec)) && !H::SHADOW {
                return Err(fmtplan::refusal::VERTEX_INPUT_OVER_LIMIT.to_string());
            }
            if past {
                continue;
            }
            let ty_of = |class: NumClass, tr: &T<'_, H>| match class {
                NumClass::Float | NumClass::Any => tr.t.v4f,
                NumClass::Sint => tr.t.v4i,
                NumClass::Uint => tr.t.v4u,
            };
            if a.class == NumClass::Any && tr.spec.bindless {
                // A class the code does not say: one input of each class on three Locations (`AttrFetch::span`), the one the load reads
                // chosen by the class word of the resource's bind block.
                let mut vars = Vec::with_capacity(3);
                for (k, class) in [NumClass::Float, NumClass::Sint, NumClass::Uint].into_iter().enumerate() {
                    let ty = ty_of(class, &tr);
                    vars.push((tr.input(ty, None, Some(a.location + k as u32)), ty));
                }
                tr.attr_vars.insert(a.pc, vars[0]);
                tr.attr_alts.insert(a.pc, [vars[1], vars[2]]);
            } else {
                // (A program with no bind block has no word to choose by: the float input, and the draw names an integer V#.)
                let ty = ty_of(a.class, &tr);
                let v = tr.input(ty, None, Some(a.location));
                tr.attr_vars.insert(a.pc, (v, ty));
            }
        }
        // Each texel buffer resource is an element of the bindless table's array of its class (sampled, or storage when the
        // program stores through it).
        for &(res, form) in &fp.forms {
            if form != fmtplan::Form::Texel {
                continue;
            }
            let access = emit::texel_access(&fp, res, &mut tr.emission);
            if H::SHADOW && access.is_err() {
                tr.emission.missing_builder_input("formatted_buffer_texel_access_unproved");
                continue;
            }
            let (class, storage) = access?;
            let class = if PRIVATE_PROBE {
                let declared = texel_classes.get(res).copied().flatten().ok_or("private_texel_view_class_unproved")?;
                if declared == NumClass::Any || (class != NumClass::Any && class != declared) {
                    return Err("private_texel_view_class_mismatch".into());
                }
                declared
            } else {
                class
            };
            // A class the code does not say (`NumClass::Any`): one variable of each class, each on its own class's array, and the
            // draw gives the view the array of the V#'s own format's class (the card's unit gives that class's value).
            let classes: &[NumClass] = if class == NumClass::Any { &[NumClass::Float, NumClass::Sint, NumClass::Uint] } else { std::slice::from_ref(&class) };
            let mut made: Vec<ImageRes> = Vec::with_capacity(3);
            let mut plain_binding = None;
            for &class in classes {
                let sampled_ty = match class {
                    NumClass::Float => tr.t.f32,
                    NumClass::Sint => tr.t.i32,
                    _ => tr.t.u32,
                };
                tr.b.capability(if storage { Capability::ImageBuffer } else { Capability::SampledBuffer });
                let img_ty = tr.b.type_image(sampled_ty, spirv::Dim::DimBuffer, 0, 0, 0, if storage { 2 } else { 1 }, spirv::ImageFormat::Unknown, None);
                let (v, bind) = if tr.spec.bindless {
                    let binding = if storage { bindless_storage_binding(BINDLESS_DIM_TEXEL, class) } else { bindless_sampled_binding(BINDLESS_DIM_TEXEL, class) };
                    let v = tr.bindless_array(img_ty, binding);
                    tr.bindings.push(Binding { binding, kind: BindingKind::TexelBuffer(res) });
                    (v, Some(bind_info_offset(plan) + BIND_INFO_DWORDS * res as u32))
                } else {
                    // The plain form (a stage's description for the engine; the store's bindless form is what runs): one variable on
                    // a binding of the program's own set, the class variables sharing it.
                    let pt = tr.b.type_pointer(None, StorageClass::UniformConstant, img_ty);
                    let v = tr.global_var(pt, StorageClass::UniformConstant);
                    let b = *plain_binding.get_or_insert_with(|| tr.alloc_binding(BindingKind::TexelBuffer(res)));
                    tr.decorate_binding(v, b);
                    if classes.len() > 1 {
                        tr.b.decorate(v, Decoration::Aliased, []);
                    }
                    (v, None)
                };
                made.push(ImageRes { var: v, img_ty, dim: ImageDim::D2, class, storage, depth: false, mips: false, bind });
            }
            tr.texel.insert(res, made[0]);
            if made.len() == 3 {
                tr.texel_alts.insert(res, [made[1], made[2]]);
            }
        }
        tr.fmt_plan = Some(fp);
    }
    if spec.known_active && !tr.lockstep && !tr.wave_masks && !spec.lane_votes {
        // Wait for the format plan so we can bound duplication before emitting either body.
        // A shared body must allow EXEC 0 on entry, even for a whole launch. Keep every
        // shortcut proved independently of that bit, e.g. after the shader sets all lanes.
        let plain = !REPLAY && !TABLE_PROBE && !PRIVATE_PROBE && !H::ACTIVE && !H::LOWERING && !H::SHADOW && !H::SEALED_DECISIONS && !H::MEMORY_DECISIONS;
        let needs_group = tr.cs_partial_on && !tr.cs_early_exit;
        let split = needs_group && plain && tr.pad_threads == 0 && !partial_tail::large_texel_body(&tr);
        let entry_set = tr.pad_threads == 0 && (!needs_group || split);
        tr.known_active = active::known_active(code, spec.wave64, &tr.sg, entry_set);
        tr.cs_two_bodies = split && !tr.known_active.is_empty();
    }
    for ins in code {
        if let Some((true, vgpr, lane)) = ins.const_lane_op() {
            if !tr.lane_slots.contains_key(&(vgpr as u32, lane)) {
                let v = tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, None);
                tr.lane_slots.insert((vgpr as u32, lane), v);
            }
        }
    }
    if !tr.sg.leaders.is_empty() {
        let z = tr.u(0);
        tr.leader = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z)));
    }
    tr.sync_starts = sync_starts(&tr, code);
    if !tr.sync_starts.is_empty() {
        let z = tr.u(0);
        tr.sync_steps = Some(tr.b.variable(tr.t.fn_u32, None, StorageClass::Function, Some(z)));
    }
    // The command's SGPR data offset (`Spec::sgpr_pc`), loaded once in the
    // entry block (after its variables), which dominates every read.
    if spec.batched && spec.stage == Stage::Compute {
        // The table's offset (push constant byte 0), this workgroup's entry:
        // its command's SGPR data offset and its x within that command.
        let st = tr.b.id();
        tr.b.type_struct_id(Some(st), [tr.t.u32]);
        tr.b.decorate(st, Decoration::Block, []);
        tr.b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
        let pt = tr.b.type_pointer(None, StorageClass::PushConstant, st);
        let var = tr.global_var(pt, StorageClass::PushConstant);
        let pu = tr.b.type_pointer(None, StorageClass::PushConstant, tr.t.u32);
        let z = tr.u(0);
        let p = e(tr.b.access_chain(pu, None, var, [z]))?;
        let pc = e(tr.b.load(tr.t.u32, None, p, None, []))?;
        let wid = tr.input(tr.t.v3u, Some(BuiltIn::WorkgroupId), None);
        let w = e(tr.b.load(tr.t.v3u, None, wid, None, []))?;
        let gx = e(tr.b.composite_extract(tr.t.u32, None, w, [0]))?;
        // [`BATCH_SINGLE`] set: a dispatch of its own, the value its SGPR
        // data offset (indirect dispatches, ones the runtime does not batch).
        let flag = tr.u(BATCH_SINGLE);
        let low = tr.u(!BATCH_SINGLE);
        let fl = e(tr.b.bitwise_and(tr.t.u32, None, pc, flag))?;
        let single = e(tr.b.i_not_equal(tr.t.bool_, None, fl, z))?;
        let own = e(tr.b.bitwise_and(tr.t.u32, None, pc, low))?;
        let k = tr.u(BATCH_ENTRY_DWORDS);
        let at = e(tr.b.i_mul(tr.t.u32, None, gx, k))?;
        let at = e(tr.b.i_add(tr.t.u32, None, at, pc))?;
        let at = e(tr.b.select(tr.t.u32, None, single, z, at))?;
        let one = tr.u(1);
        let at1 = e(tr.b.i_add(tr.t.u32, None, at, one))?;
        let base = tr.sgpr_raw(at)?;
        let local = tr.sgpr_raw(at1)?;
        let base = e(tr.b.select(tr.t.u32, None, single, own, base))?;
        let local = e(tr.b.select(tr.t.u32, None, single, gx, local))?;
        tr.sgpr_base = Some(base);
        tr.batch_wg = Some((local, w));
        // The SGPR data is read-only for the dispatch (see `SgprHoist`): a uniform buffer, or a storage buffer decorated NonWritable.
        if ubo || spec.addresses || spec.sgpr_ubo != 0 {
            tr.start_sgpr_hoist(base)?;
        }
    } else if spec.batched && spec.stage == Stage::Vertex {
        // A batched draw: the table's offset (push constant byte 0), this
        // draw's entry by its draw index (DrawParameters is core in SPIR-V
        // 1.3): its SGPR data offset, and the pixel stage's for the varying.
        tr.b.capability(Capability::DrawParameters);
        let st = tr.b.id();
        tr.b.type_struct_id(Some(st), [tr.t.u32]);
        tr.b.decorate(st, Decoration::Block, []);
        tr.b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(0)]);
        let pt = tr.b.type_pointer(None, StorageClass::PushConstant, st);
        let var = tr.global_var(pt, StorageClass::PushConstant);
        let pu = tr.b.type_pointer(None, StorageClass::PushConstant, tr.t.u32);
        let z = tr.u(0);
        let p = e(tr.b.access_chain(pu, None, var, [z]))?;
        let pc = e(tr.b.load(tr.t.u32, None, p, None, []))?;
        let dv = tr.input(tr.t.u32, Some(BuiltIn::DrawIndex), None);
        let di = e(tr.b.load(tr.t.u32, None, dv, None, []))?;
        let k = tr.u(BATCH_DRAW_ENTRY_DWORDS);
        let at = e(tr.b.i_mul(tr.t.u32, None, di, k))?;
        let at = e(tr.b.i_add(tr.t.u32, None, at, pc))?;
        let one = tr.u(1);
        let at1 = e(tr.b.i_add(tr.t.u32, None, at, one))?;
        let own = tr.sgpr_raw(at)?;
        let ps = tr.sgpr_raw(at1)?;
        tr.sgpr_base = Some(own);
        let out = tr.output(tr.t.u32, None, Some(BATCH_VARYING));
        ok(tr.b.store(out, ps, None, []))?;
    } else if spec.stage == Stage::TessEval {
        // The generated vertex stage reads push constants and the control stage forwards the domain program's SGPR block
        // and ring addresses in tess::PATCH_WORDS. A domain program that needs the refusal ring cannot use those words to log
        // a refusal, so it returns tess_eval_table_access. The domain program uses the fixed bindless layout.
        if spec.batched || !spec.bindless {
            return Err(tess::TESS_EVAL_LAYOUT.into());
        }
        if ring_writes {
            return Err(tess::TESS_EVAL_TABLE_ACCESS.into());
        }
        let words = tess::patch_words(&mut tr)?;
        if spec.sgpr_pc.is_some() {
            tr.sgpr_base = Some(words[tess::W_SGPR_BASE]);
        }
        let lo = e(tr.b.u_convert(tr.t.u64, None, words[tess::W_SGPR_ADDR_LO]))?;
        let hi = e(tr.b.u_convert(tr.t.u64, None, words[tess::W_SGPR_ADDR_HI]))?;
        let thirty_two = tr.u(32);
        let hi = e(tr.b.shift_left_logical(tr.t.u64, None, hi, thirty_two))?;
        let address = e(tr.b.bitwise_or(tr.t.u64, None, lo, hi))?;
        tr.sgpr_addr = Some(address);
        let (ring_lo, ring_hi) = (e(tr.b.u_convert(tr.t.u64, None, words[tess::W_OC_RING_LO]))?, e(tr.b.u_convert(tr.t.u64, None, words[tess::W_OC_RING_HI]))?);
        let ring_hi = e(tr.b.shift_left_logical(tr.t.u64, None, ring_hi, thirty_two))?;
        tr.ring_bases[0] = Some(e(tr.b.bitwise_or(tr.t.u64, None, ring_lo, ring_hi))?);
        tr.tess_words = Some(words);
    } else if spec.batched && spec.stage == Stage::Fragment {
        // A batched draw's pixel stage: its SGPR data offset from the
        // vertex stage (not when one of its own inputs is that location:
        // the runtime then prepares the pair unbatched).
        if !emit::BATCH_INPUT.native_guard(0, &mut tr.emission, |evaluation| emission_seal::batch_input(evaluation, spec)) && !H::SHADOW {
            return Err(format!("a batched pixel stage reads parameter {BATCH_VARYING}, the batched draw's varying"));
        }
        let v = tr.input(tr.t.u32, None, Some(BATCH_VARYING));
        tr.b.decorate(v, Decoration::Flat, []);
        tr.sgpr_base = Some(e(tr.b.load(tr.t.u32, None, v, None, []))?);
    } else if spec.bindless {
        // The fixed layout's one push constant block ([`PUSH_RANGE`] of the runtime: every stage of every program has these
        // members at these offsets): the stage's SGPR data offset (when it has one), the command's sequence number, the refusal
        // ring's address and the SGPR data's device address (one for the vertex or compute stage, one for the pixel stage).
        let st = tr.b.id();
        let compute_probe = probe_table && spec.stage == Stage::Compute;
        // `Spec::partial_tail`: one more u32 member, at byte 4, last in the member list (the other members keep their indices). Every mode takes it
        // (covcomp3: wave-mask and subgroup-wave modules build the first-n-lanes mask in `partial_tail::entry`). A batched module is never bindless
        // (`store/receipts.rs`: bindless with batched is invalid), so it never has the word.
        let partial_tail = tr.cs_partial_on;
        let mut members = vec![tr.t.u32, tr.t.u32, tr.t.u32, tr.t.u64, tr.t.u64];
        if ring_writes || compute_probe {
            members.push(tr.t.u64);
        }
        if compute_probe {
            members.push(tr.t.u64);
        }
        let partial_member = members.len() as u32;
        if partial_tail {
            members.push(tr.t.u32);
        }
        tr.b.type_struct_id(Some(st), members);
        tr.b.decorate(st, Decoration::Block, []);
        tr.b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(spec.sgpr_pc.unwrap_or(0))]);
        tr.b.member_decorate(st, 1, Decoration::Offset, [Operand::LiteralBit32(ring::PUSH_SEQ)]);
        tr.b.member_decorate(st, 2, Decoration::Offset, [Operand::LiteralBit32(ring::PUSH_QUEUE)]);
        tr.b.member_decorate(st, 3, Decoration::Offset, [Operand::LiteralBit32(ring::PUSH_ADDR)]);
        tr.b.member_decorate(st, 4, Decoration::Offset, [Operand::LiteralBit32(push_sgpr_addr_offset(spec.stage))]);
        if ring_writes || compute_probe {
            tr.b.member_decorate(st, if compute_probe { 6 } else { 5 }, Decoration::Offset, [Operand::LiteralBit32(ring::PUSH_GATE)]);
        }
        // The ordinary compute block uses offsets 24 and 40. Offset 32
        // is the fragment stage's own address and is unused by compute.
        if compute_probe {
            tr.b.member_decorate(st, 5, Decoration::Offset, [Operand::LiteralBit32(32)]);
        }
        if partial_tail {
            tr.b.member_decorate(st, partial_member, Decoration::Offset, [Operand::LiteralBit32(ring::PUSH_CS_PARTIAL)]);
        }
        let pt = tr.b.type_pointer(None, StorageClass::PushConstant, st);
        let var = tr.global_var(pt, StorageClass::PushConstant);
        let pu = tr.b.type_pointer(None, StorageClass::PushConstant, tr.t.u32);
        let p64 = tr.b.type_pointer(None, StorageClass::PushConstant, tr.t.u64);
        let (z, four) = (tr.u(0), tr.u(4));
        if spec.sgpr_pc.is_some() {
            let p = e(tr.b.access_chain(pu, None, var, [z]))?;
            tr.sgpr_base = Some(e(tr.b.load(tr.t.u32, None, p, None, []))?);
        }
        let p = e(tr.b.access_chain(p64, None, var, [four]))?;
        let address = e(tr.b.load(tr.t.u64, None, p, None, []))?;
        tr.sgpr_addr = Some(address);
        if partial_tail {
            let member = tr.u(partial_member);
            let p = e(tr.b.access_chain(pu, None, var, [member]))?;
            tr.cs_partial = Some(e(tr.b.load(tr.t.u32, None, p, None, []))?);
        }
        if let Some((bits, sites, draw_index, varying_components)) = table_probe_bits {
            if matches!(draw_index, TableProbeDrawIndex::Varying(_)) && tr.bary_io.is_some() {
                return Err(TABLE_PROBE_DRAW_INDEX_GEOMETRY.into());
            }
            // Vulkan DrawIndex: a "zero-based index of the draw" in the
            // vertex stage. Pass it through a flat integer varying when
            // the paired fragment shader also needs the record identity.
            tr.table_probe_draw_index = match (draw_index, spec.stage) {
                (TableProbeDrawIndex::Single, _) => None,
                (index, Stage::Vertex) => {
                    tr.b.capability(Capability::DrawParameters);
                    let input = tr.input(tr.t.u32, Some(BuiltIn::DrawIndex), None);
                    let draw = e(tr.b.load(tr.t.u32, None, input, None, []))?;
                    if let TableProbeDrawIndex::Varying(location) = index {
                        let out = tr.output(tr.t.u32, None, Some(location));
                        draw_varying = Some((out, StorageClass::Output, location, varying_components));
                        ok(tr.b.store(out, draw, None, []))?;
                    }
                    Some(draw)
                }
                (TableProbeDrawIndex::Varying(location), Stage::Fragment) => {
                    let inputs = tr.in_locs;
                    let input = tr.input(tr.t.u32, None, Some(location));
                    tr.in_locs = inputs;
                    draw_varying = Some((input, StorageClass::Input, location, varying_components));
                    tr.b.decorate(input, Decoration::Flat, []);
                    Some(e(tr.b.load(tr.t.u32, None, input, None, []))?)
                }
                _ => unreachable!("table probe draw-index stage validated before lowering"),
            };
            let marker = if compute_probe {
                let field = tr.u(5);
                let p = e(tr.b.access_chain(p64, None, var, [field]))?;
                e(tr.b.load(tr.t.u64, None, p, None, []))?
            } else {
                let physical = tr.b.type_pointer(None, StorageClass::PhysicalStorageBuffer, tr.t.u64);
                let p = e(tr.b.convert_u_to_ptr(physical, None, address))?;
                let aligned = Some(spirv::MemoryAccess::ALIGNED);
                tr.sgpr_addr = Some(e(tr.b.load(tr.t.u64, None, p, aligned, [Operand::LiteralBit32(8)]))?);
                let eight = tr.u64c(8);
                let marker_address = e(tr.b.i_add(tr.t.u64, None, address, eight))?;
                let p = e(tr.b.convert_u_to_ptr(physical, None, marker_address))?;
                e(tr.b.load(tr.t.u64, None, p, aligned, [Operand::LiteralBit32(8)]))?
            };
            tr.table_probe_address = Some((marker, bits, sites));
        }
        if ring_writes {
            tr.ring_push = Some((var, 1, 3));
            tr.ring_queue = Some(2);
            tr.ring_gate = Some(if compute_probe { 6 } else { 5 });
        }
    } else if let Some(off) = spec.sgpr_pc {
        // A struct type of its own (rspirv merges identical ones, and
        // this one's member offset is the stage's). With a refusal ring the one push constant block of the entry point
        // also holds the sequence number and the ring's address (Vulkan allows one push constant block per entry point).
        let st = tr.b.id();
        if ring_writes {
            tr.b.type_struct_id(Some(st), [tr.t.u32, tr.t.u32, tr.t.u64]);
        } else {
            tr.b.type_struct_id(Some(st), [tr.t.u32]);
        }
        tr.b.decorate(st, Decoration::Block, []);
        tr.b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(off)]);
        if ring_writes {
            tr.b.member_decorate(st, 1, Decoration::Offset, [Operand::LiteralBit32(ring::PUSH_SEQ)]);
            tr.b.member_decorate(st, 2, Decoration::Offset, [Operand::LiteralBit32(ring::PUSH_ADDR)]);
        }
        let pt = tr.b.type_pointer(None, StorageClass::PushConstant, st);
        let var = tr.global_var(pt, StorageClass::PushConstant);
        let pu = tr.b.type_pointer(None, StorageClass::PushConstant, tr.t.u32);
        let z = tr.u(0);
        let p = e(tr.b.access_chain(pu, None, var, [z]))?;
        tr.sgpr_base = Some(e(tr.b.load(tr.t.u32, None, p, None, []))?);
        if ring_writes {
            tr.ring_push = Some((var, 1, 2));
        }
    } else if ring_writes {
        // No SGPR offset in the push constants (the stage's data block starts at its binding's offset): the block holds
        // the sequence number and the ring's address only.
        let st = tr.b.id();
        tr.b.type_struct_id(Some(st), [tr.t.u32, tr.t.u64]);
        tr.b.decorate(st, Decoration::Block, []);
        tr.b.member_decorate(st, 0, Decoration::Offset, [Operand::LiteralBit32(ring::PUSH_SEQ)]);
        tr.b.member_decorate(st, 1, Decoration::Offset, [Operand::LiteralBit32(ring::PUSH_ADDR)]);
        let pt = tr.b.type_pointer(None, StorageClass::PushConstant, st);
        tr.ring_push = Some((tr.global_var(pt, StorageClass::PushConstant), 0, 1));
    }
    if tr.ring_push.is_some() && tr.ring_fn.is_some() {
        mem::ring_load_push(&mut tr)?;
    }
    // Initial state: all registers defined (zero), this lane active.
    let f = tr.bool_c(false);
    tr.set_scc(f)?;
    let zero = tr.u(0);
    if tr.sregs.is_empty() {
        let zs = tr.b.constant_null(arr_s);
        ok(tr.b.store(tr.sgpr, zs, None, []))?;
        let zv = tr.b.constant_null(arr_v);
        ok(tr.b.store(tr.vgpr, zv, None, []))?;
    }
    // EXEC holds this lane's bit (bit 0) only; in wave-mask mode the lanes
    // of the wave (subgroup waves: of the subgroup).
    let (exec_lo, exec_hi) = if tr.sg_waves {
        let t = tr.bool_c(true);
        tr.subgroup_ballot(t)?
    } else if tr.wave_masks {
        let threads: u32 = spec.cs_local_size.iter().map(|&x| x.max(1)).product();
        let lo = if threads >= 32 { u32::MAX } else { (1u32 << threads) - 1 };
        let hi = if !spec.wave64 || threads <= 32 { 0 } else if threads >= 64 { u32::MAX } else { (1u32 << (threads - 32)) - 1 };
        (tr.u(lo), tr.u(hi))
    } else {
        (tr.u(1), zero)
    };
    tr.set_sreg(crate::OP_EXEC_LO as u32, exec_lo)?;
    tr.set_sreg(crate::OP_EXEC_HI as u32, exec_hi)?;
    // (`Spec::dep_loads`: the program address's high dword shifted right
    // by 16, zero for every user-space address (below 2^47), read twice, the
    // second at an index the first gives, offsets every user SGPR's index.)
    let dep = if spec.dep_loads {
        let hi = tr.code_base_at + 1;
        let eight = tr.u(16);
        let k1 = tr.u(hi);
        let k1 = tr.sgpr_index(k1)?;
        let w1 = tr.sgpr_raw(k1)?;
        let d1 = e(tr.b.shift_right_logical(tr.t.u32, None, w1, eight))?;
        let k2 = tr.u(hi);
        let k2 = e(tr.b.i_add(tr.t.u32, None, k2, d1))?;
        let k2 = tr.sgpr_index(k2)?;
        let w2 = tr.sgpr_raw(k2)?;
        Some(e(tr.b.shift_right_logical(tr.t.u32, None, w2, eight))?)
    } else {
        None
    };
    for i in 0..spec.user_sgprs.min(SGPR_DATA_USER as u16) as u32 {
        let v = match dep {
            Some(d) => {
                let k = tr.u(i);
                let k = e(tr.b.i_add(tr.t.u32, None, k, d))?;
                let k = tr.sgpr_index(k)?;
                tr.sgpr_raw(k)?
            }
            None => tr.sgpr_data(i)?,
        };
        tr.set_sreg(spec.user_base as u32 + i, v)?;
    }
    // A merged ES+GS wave's SGPRs 0 and 1 are its user data address (`analysis::USER_ADDR`): the last two dwords of the SGPR data's user area,
    // which the runtime fills from SPI_SHADER_USER_DATA_ADDR_LO/HI_GS. Read once here, so every later read of the incoming pair is exact.
    if tr.plan.user_addr && spec.user_base == crate::analysis::MERGED_USER_BASE {
        for k in 0..2u32 {
            let at = u32::from(crate::analysis::USER_ADDR) + k;
            let v = match dep {
                Some(d) => {
                    let k = tr.u(at);
                    let k = e(tr.b.i_add(tr.t.u32, None, k, d))?;
                    let k = tr.sgpr_index(k)?;
                    tr.sgpr_raw(k)?
                }
                None => tr.sgpr_data(at)?,
            };
            tr.set_sreg(k, v)?;
        }
    }
    if spec.addresses {
        mem::preload_addresses(&mut tr)?;
    }
    mem::stage_inputs(&mut tr)?;
    if tr.wave_masks {
        let lane = tr.lane()?;
        let k32 = tr.u(32);
        let k31 = tr.u(31);
        let in_hi = e(tr.b.u_greater_than_equal(tr.t.bool_, None, lane, k32))?;
        let sh = e(tr.b.bitwise_and(tr.t.u32, None, lane, k31))?;
        tr.own_bit = Some((in_hi, sh));
    }
    if let (Some(vote), Some(li)) = (tr.vote, tr.local_index) {
        // Ballot slots start cleared.
        let z = tr.u(0);
        let first = e(tr.b.i_equal(tr.t.bool_, None, li, z))?;
        let p_wg = tr.b.type_pointer(None, StorageClass::Workgroup, tr.t.u32);
        tr.guarded(first, &mut |tr| {
            for k in 0..6 {
                let i = tr.u(k);
                let p = e(tr.b.access_chain(p_wg, None, vote, [i]))?;
                ok(tr.b.store(p, z, None, []))?;
            }
            Ok(())
        })?;
        tr.workgroup_barrier()?;
    }

    // Buffers only scalar loads read (`Spec::hw_bounds`: their loads go
    // unchecked; a buffer vector instructions also access keeps its checks,
    // as one binding's range cannot end where both kinds' checks do when
    // its base is off a dword boundary).
    if spec.hw_bounds {
        let (mut scalar, mut other) = (0u64, 0u64);
        for ins in code {
            if let Some(&(r, _)) = plan.inst_res.get(&ins.pc) {
                if r >= 64 {
                    continue;
                }
                let load = ins.enc == Enc::Smem && ins.name().is_some_and(|n| n.starts_with("s_buffer_load_dword") || n.starts_with("s_load_dword"));
                if load {
                    scalar |= 1u64 << r;
                } else {
                    other |= 1u64 << r;
                }
            }
        }
        tr.scalar_only = scalar & !other;
    }

    // Body.
    if PRIVATE_PROBE {
        reserve_private_probe_slot(&mut tr, private_probe.expect("private probe translation"))?;
        if spec.stage != Stage::Compute && plan.resources.iter().any(|r| r.written || r.atomic) {
            // Vulkan Shader Memory Access Ordering permits repeated vertex
            // and fragment invocations. Execute a writable diagnostic body
            // only for the invocation whose atomic reservation got slot 0.
            // The runtime admits only lane-local code for this experiment.
            let slot = tr.private_probe_slot.unwrap();
            let first = e(tr.b.load(tr.t.u32, None, slot, None, []))?;
            let one = tr.u(1);
            let leave = e(tr.b.i_not_equal(tr.t.bool_, None, first, one))?;
            let ret = tr.b.id();
            let body = tr.b.id();
            ok(tr.b.selection_merge(body, spirv::SelectionControl::NONE))?;
            ok(tr.b.branch_conditional(leave, ret, body, []))?;
            e(tr.b.begin_block(Some(ret)))?;
            ok(tr.b.ret())?;
            e(tr.b.begin_block(Some(body)))?;
        }
    }
    #[cfg(test)]
    H::before_body(&mut tr)?;
    if shadow_pops_missing {
        // The entry and its declarations are available even though the
        // ordered region needed to emit the body has no proof.
        ok(tr.b.ret())?;
    } else {
        partial_tail::bodies(&mut tr, &mut |tr| emit_body::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, code, &mut *observer))?;
    }
    ok(tr.b.end_function())?;
    tr.place_sgpr_hoist()?;
    meshgs::place_entry(&mut tr)?;
    if H::SHADOW {
        emit::shadow_partial_subgroup(tr.identity_unproven, tr.uses_subgroup_ops(), &mut tr.emission);
        if spec.bindless {
            emit::shadow_fixed_bindings(&tr.bindings, &mut tr.emission);
        }
        // This builder may describe independent branches behind a refusal.
        // Its partial module must never be assembled or supplied to Vulkan.
        return Err(emit::SHADOW_FINISHED.into());
    }
    // An output the position layout enables that no export wrote is a named refusal (`posexport`).
    posexport::finish(&mut tr, observer);

    let model = match spec.stage {
        Stage::Vertex => ExecutionModel::Vertex,
        Stage::Fragment => ExecutionModel::Fragment,
        Stage::Compute => ExecutionModel::GLCompute,
        Stage::MeshGs(_) => ExecutionModel::MeshEXT,
        Stage::TessEval => ExecutionModel::TessellationEvaluation,
    };
    let mut iface = tr.interface.clone();
    if matches!(spec.stage, Stage::MeshGs(_)) || uses_primitive_inputs(spec) {
        // SPIR-V 1.4: the interface lists every global variable the entry point uses, of any storage class but Function.
        iface = meshgs::interface(&tr, iface);
    }
    tr.b.entry_point(model, func, "main", iface);
    floatmode::declare(&mut tr, func);
    // Hardware rounds every float multiply and add (v_mad_f32 / v_mac_f32
    // are not fused): keep the driver from contracting them into FMAs, which
    // changes results in the last bit (texture coordinates on texel
    // boundaries select other texels).
    let ids: Vec<Word> = tr
        .b
        .module_ref()
        .functions
        .iter()
        .flat_map(|f| f.blocks.iter())
        .flat_map(|b| b.instructions.iter())
        .filter(|i| matches!(i.class.opcode, spirv::Op::FAdd | spirv::Op::FSub | spirv::Op::FMul))
        .filter_map(|i| i.result_id)
        .collect();
    for id in ids {
        tr.b.decorate(id, Decoration::NoContraction, []);
    }
    match spec.stage {
        Stage::Fragment => {
            tr.b.execution_mode(func, ExecutionMode::OriginUpperLeft, []);
            if tr.out_stencil.is_some() {
                tr.b.execution_mode(func, ExecutionMode::StencilRefReplacingEXT, []);
            }
            // A declared order of the tests (`Spec::tests_declare`, one execution mode, no cost at run time beyond what the mode itself
            // gives): not with a depth or stencil export, whose early tests are not the ones declared, refused by name.
            let exports = tr.out_depth.is_some() || tr.out_stencil.is_some() || tr.stencil_dropped;
            if !emit::EARLY_DEPTH.native_guard_case(0, &mut tr.emission,
                || emission_seal::domain::depth_declaration_class(spec.tests_declare, exports),
                |evaluation| emission_seal::early_depth(evaluation, spec, exports)) {
                return Err(TESTS_DECLARE_WITH_DEPTH_EXPORT.into());
            }
            // A depth or stencil export under the game's DEPTH_BEFORE_SHADER keeps the early tests (cgshdpsorderjoin): radeonsi
            // `si_state_shaders.cpp`, the table above the DB_SHADER_CONTROL setup: "In cases 3 and 4, HW will force Z_ORDER to EarlyZ
            // regardless of what's set in the register", so the console tests early against the rasterized depth and stencil and the
            // export reaches no test. Vulkan, Fragment Operations: with EarlyFragmentTests the tests "are performed before fragment
            // shading"; Depth Replacement and Stencil Reference Replacement are fragment shading operations and apply "after the
            // fragment shader" to the tests that follow it, which with early tests there are none. What the export still does is
            // what Vulkan's Depth Attachment Writes says: the sample's depth value (the replaced one) is what a passed depth write
            // stores. Only the game's own bit keeps them: `early_ok` is a title-state hint for programs with no export, and a declared
            // order (`tests_declare`) with an export is refused above.
            // A stencil export the spec left out of the module (`Spec::stencil_dropped`) is still an export of the program.
            if tr.out_depth.is_some() {
                tr.b.execution_mode(func, ExecutionMode::DepthReplacing, []);
            }
            // PostDepthCoverage (covdbs2 row 83): the coverage input is the mask after the early depth and stencil tests; Vulkan requires the
            // EarlyFragmentTests mode beside it, which the stage declares when the game's own DEPTH_BEFORE_SHADER is set (`Spec::early_tests`, with or
            // without an export): the form without it is the named refusal `post_depth_coverage_needs_early_tests`.
            if spec.post_depth_coverage {
                if !spec.early_tests {
                    return Err("post_depth_coverage_needs_early_tests".into());
                }
                tr.b.capability(spirv::Capability::SampleMaskPostDepthCoverage);
                tr.b.extension("SPV_KHR_post_depth_coverage");
                tr.b.execution_mode(func, ExecutionMode::PostDepthCoverage, []);
            }
            // Primitive ordered pixel shading where the device offers the pixel interlock (`Spec::pops_interlock`): Vulkan's fragment
            // shader interlock, SPV_EXT_fragment_shader_interlock with its capability and execution mode (token names from the registry).
            if spec.pops_interlock {
                tr.b.capability(spirv::Capability::FragmentShaderPixelInterlockEXT);
                tr.b.extension("SPV_EXT_fragment_shader_interlock");
                tr.b.execution_mode(func, ExecutionMode::PixelInterlockOrderedEXT, []);
            }
            if exports {
                if spec.early_tests {
                    tr.b.execution_mode(func, ExecutionMode::EarlyFragmentTests, []);
                }
            } else if spec.early_tests || spec.tests_declare == TestsDeclare::EarlyFragmentTests || (spec.early_ok && !writes_memory(code)) {
                tr.b.execution_mode(func, ExecutionMode::EarlyFragmentTests, []);
            } else if spec.tests_declare == TestsDeclare::EarlyAndLateFragmentTests {
                // SPV_AMD_shader_early_and_late_fragment_tests: the extension names the mode, which needs no capability.
                tr.b.extension("SPV_AMD_shader_early_and_late_fragment_tests");
                tr.b.execution_mode(func, ExecutionMode::EarlyAndLateFragmentTestsAMD, []);
            }
        }
        Stage::Compute => {
            let l = spec.cs_local_size;
            // The guest's group is one Vulkan workgroup. With lane identity its threads are one row; a padded group's row is the
            // thread count rounded up to whole 32-lane subgroups (`Spec::lane_pad`).
            let size = if tr.pad_threads != 0 {
                [tr.pad_threads, 1, 1]
            } else if tr.identity {
                [l.iter().map(|&x| x.max(1)).product::<u32>(), 1, 1]
            } else {
                [l[0].max(1), l[1].max(1), l[2].max(1)]
            };
            tr.b.execution_mode(func, ExecutionMode::LocalSize, size);
        }
        Stage::MeshGs(out) => meshgs::execution_modes(&mut tr, func, out),
        // The tessellation modes (domain, spacing, winding, point mode) are declared by the generated control stage (`tess::tess_tcs`), which
        // is made for the draw's own VGT_TF_PARAM: the program's form carries none, so one form serves every value (owner G254).
        Stage::Vertex | Stage::TessEval => {}
    }
    // A group that is not a whole number of 32-lane subgroups, with no padding (`Spec::lane_pad`): Vulkan does not say which invocations
    // its partial subgroup holds. A program of it that uses subgroup operations is not proven that way: it is said to need the padding (the
    // runtime translates it again with `lane_pad`, where the subgroups are whole), and a caller that does not pad gets the warning. A
    // program with no subgroup operation (a lane read by the workgroup exchange included) is as it was.
    // Subgroup operations in a tessellation evaluation stage need the device to offer them there (`subgroupSupportedStages` has
    // TESSELLATION_EVALUATION, Vulkan, Subgroup Operations): the offers of `lodfeed::LodOffer` name the vertex, pixel and compute stages
    // only, so the program is refused by name.
    if spec.stage == Stage::TessEval && tr.uses_subgroup_ops() {
        return Err(tess::TESS_EVAL_SUBGROUP.into());
    }
    let pad_needed = emit::partial_subgroup(tr.identity_unproven, tr.identity_unproven && tr.uses_subgroup_ops(), &mut tr.emission);
    if pad_needed {
        tr.warn(format!(
            "lane identity: a group of {} threads is not a whole number of {}-lane subgroups, and Vulkan does not say which invocations its partial subgroup holds: subgroup operations here are not proven",
            spec.cs_local_size.iter().map(|&x| u64::from(x.max(1))).product::<u64>(),
            frame.lanes()
        ));
    }
    let group_padded_lanes = if tr.pad_threads != 0 { tr.pad_threads - spec.cs_local_size.iter().map(|&x| x.max(1)).product::<u32>() } else { 0 };
    // The refusal function's subgroup operations (an elected lane, a broadcast, an OR over the lanes that name a refusal together) are correct
    // for any set of lanes, so a partial subgroup does not make them unproven: declared after the check above, which is of the program's own.
    if tr.ring_caps {
        tr.b.capability(spirv::Capability::GroupNonUniform);
        tr.b.capability(spirv::Capability::GroupNonUniformBallot);
        tr.b.capability(spirv::Capability::GroupNonUniformArithmetic);
    }
    if needs_pops_memory {
        tr.emission.mark_ordered(tr.b.module_mut(), observer)?;
    }
    let param_mask = tr.out_params.keys().filter(|&&p| p < 32).fold(0u32, |m, &p| m | 1 << p);
    let mut module = tr.b.module();
    if spec.stage == Stage::Compute {
        roll::compute(&mut module, func, tr.t.u32, tr.t.bool_, tr.glsl, [tr.raw_fn, tr.ring_fn, tr.undecided_fn]);
    }
    if let Some((variable, storage, location, limit)) = draw_varying {
        table_probe_iface::check(&module, &tr.interface, variable, storage, location, limit)?;
    }
    let spirv = module.assemble();
    // The early-exit form of the partial-group entry leaves invocations with no work-item: the module must hold no operation that needs
    // them (`partial_tail::early_exit_ok` keeps the program out of it; this is the check of the words).
    if let Some(op) = partial_tail::first_convergent_op(&spirv).filter(|_| tr.cs_early_exit && tr.cs_partial.is_some()) {
        return Err(format!("{}:op{op}", partial_tail::EARLY_EXIT_CONVERGENT));
    }
    // Batched translations bind the whole ring as their SGPR data (their
    // offsets come from a table): the runtime takes that from `sgpr_pc`.
    let batched = spec.batched;
    let sgpr_pc = if batched { Some(sgpr_pc_offset(spec.stage)) } else { spec.sgpr_pc };
    if spec.bindless {
        // The fixed layout has set 0 and the push constants only: a binding of the old per-program set (a storage buffer or a
        // storage image's per-mip array) is refused by name.
        let forbidden = if TABLE_PROBE { tr.bindings.iter().find(|b| match b.kind {
            BindingKind::Debug => !TABLE_PROBE,
            BindingKind::SgprUniform | BindingKind::Buffer(_) | BindingKind::Gds
            | BindingKind::Watchdog | BindingKind::LodStats | BindingKind::Marks => true,
            _ => false,
        }) } else { emit::fixed_binding(&tr.bindings, &mut tr.emission) };
        if let Some(b) = forbidden {
            return Err(format!("layout_fixed_unsupported:{:?}", b.kind));
        }
    }
    Ok(Output { pops_delivery_mask: if pops_region.is_some() { pops::WAVE_DELIVERY } else { 0 }, spirv, bindings: tr.bindings, params: tr.params, mrt_mask: tr.mrt_mask, param_mask, writes_depth: tr.out_depth.is_some(), warnings: tr.warnings, sgpr_pc, batched, masked_skips: tr.masked_skips, lockstep: tr.lockstep, wave_masks: tr.wave_masks, sg_waves: tr.sg_waves, sg_appends: tr.sg.leaders.len() as u32, known_active: tr.known_active.len() as u32, unchecked_res: tr.unchecked_res, in_mask: tr.in_locs, bary_gs: tr.bary_io, first_lane: tr.first_lane, pad_needed, group_padded_lanes, partial_tail: tr.cs_partial.is_some() })
}

/// Wave-mask mode for the shader at `addr` (diagnosis: `DS_WAVEMASK=0`
/// disables it, `DS_WAVEMASK=<hex address>[,...]` keeps it for those
/// shaders only).
#[inline]
fn wave_setup<const REPLAY: bool>(
    code: &[Inst], spec: &Spec,
) -> (Appends, Option<&'static str>, bool, bool, bool, Option<&'static str>) {
    let EmissionModes { sg, sg_why, lockstep, wave_masks, sg_waves, sg_waves_why } =
        emission_modes::<REPLAY, _>(code, spec, &mut NoEmissionVisits);
    (sg, sg_why, lockstep, wave_masks, sg_waves, sg_waves_why)
}

fn mip_resources(code: &[Inst], plan: &Plan) -> BTreeSet<usize> {
    code
        .iter()
        .filter(|i| matches!(i.name(), Some("image_store_mip" | "image_load_mip")))
        .filter_map(|i| plan.inst_res.get(&i.pc).map(|&(ri, _)| ri))
        .collect()
}

fn structured_wave_code(code: &[Inst], force_dispatcher: bool, dispatcher_for_loops: bool) -> bool {
    let starts = block_starts(code);
    starts.len() == 1 || matches!(loop_ranges(code, &starts), Some(loops) if !force_dispatcher && (loops.is_empty() || !dispatcher_for_loops))
}

fn wave_masks_wanted(addr: u64, emission: &mut impl EmissionHook) -> bool {
    emit::host_selection(emit::MASK_ENV, addr, std::env::var("DS_WAVEMASK").as_deref().ok(), true, &[','], emission)
}

/// `DS_SGWAVE=<hex,...>`: subgroup waves for these programs too (by code
/// address; diagnosis, e.g. with `rdnadis --translate`).
fn sg_waves_wanted(addr: u64, emission: &mut impl EmissionHook) -> bool {
    emit::host_selection(emit::SG_WAVE_ENV, addr, std::env::var("DS_SGWAVE").as_deref().ok(), false, &[',', ';'], emission)
}

/// Why a wave-mask program cannot run as subgroup waves, if it cannot:
/// they are wave64 compute programs translated structured (each subgroup's
/// invocations take its branches together), with no LDS (the waves would
/// address the workgroup's alike) or lane exchange through it, and no
/// s_barrier.
fn sg_waves_refusal(stage: Stage, wave64: bool, code: &[Inst], structured: bool) -> Option<&'static str> {
    if stage != Stage::Compute || !wave64 {
        return Some("not a wave64 compute program");
    }
    if !structured {
        return Some("a dispatcher translation");
    }
    if code.iter().any(|i| i.enc == Enc::Ds) {
        return Some("LDS or a lane exchange through it");
    }
    if code.iter().any(|i| i.base_name() == Some("s_barrier")) {
        return Some("s_barrier");
    }
    None
}

/// Lockstep mode, and whether the workgroup is a single wave (see the
/// module documentation).
fn lockstep_mode<const REPLAY: bool>(spec: &Spec, code: &[Inst], sg_ballots: &crate::HashSet<u32>, emission: &mut impl EmissionHook, prepared: bool) -> (bool, bool) {
    let threads: u32 = spec.cs_local_size.iter().map(|&x| x.max(1)).product();
    let uses_lds = code.iter().any(|i| i.enc == Enc::Ds && !i.ds_gds() && !matches!(i.name(), Some("ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32")));
    let one_wave = threads <= if spec.wave64 { 64 } else { 32 };
    let wave_scalars = spec.cs_rsrc2 & (1 << 10) != 0 || code.iter().any(|i| matches!(i.base_name(), Some("v_readlane_b32" | "v_readfirstlane_b32")));
    // A single wave that reads lane masks as values (ballots it stores or
    // counts) needs wave-mask mode, which runs in lockstep, with or without
    // LDS (the title's batch culling stores one compare ballot per 32 items);
    // the ballots of appends done per subgroup do not count.
    // (`DS_MASK_VALUES=0`: not for such programs, diagnosis.)
    let mask_values = spec.stage.is_group()
        && one_wave
        && !uses_lds
        && (prepared || REPLAY || std::env::var("DS_MASK_VALUES").ok().as_deref() != Some("0"))
        && crate::wavemask::reads_mask_values_except(code, spec.wave64, sg_ballots);
    // A single wave whose cross-lane operations sit in code its invocations
    // may not all run (since 2026-11-02, when the mask analysis stopped
    // reading unused source fields: such programs left lockstep then).
    let divergent_lanes = spec.stage.is_group() && one_wave && !uses_lds && !mask_values && !divergent_lane_ops(code).is_empty();
    let lockstep = spec.stage.is_group()
        && (uses_lds || mask_values || divergent_lanes)
        && (one_wave || !wave_scalars)
        && (prepared || REPLAY || std::env::var("DS_LOCKSTEP").ok().as_deref() != Some("0"))
        && !spec.per_lane
        && !spec.lockstep_off
        && (prepared || REPLAY || !lockstep_off(spec.code_base, emission));
    (lockstep, one_wave)
}

/// Pcs of the cross-lane operations ([`crate::cross_lane`]) in blocks a
/// program's invocations may not all run, lane reads of values every lane
/// holds alike left out: outside lockstep a wave64 reads only its 32-lane
/// subgroup there, and other lanes' values from invocations that may be
/// elsewhere (such single waves run in lockstep).
pub fn divergent_lane_ops(code: &[Inst]) -> Vec<u32> {
    if code.is_empty() {
        return Vec::new();
    }
    let u = crate::uniform::analyze(code);
    let starts = block_starts(code);
    code.iter().enumerate().filter(|(k, i)| crate::cross_lane(i) && !u.is_uniform(i.pc) && !uniform_lane_read(code, &starts, *k)).map(|(_, i)| i.pc).collect()
}

/// Whether the lane read at `code[k]` (v_readlane_b32, v_readfirstlane_b32)
/// reads a VGPR whose value every lane holds alike, so that any lane's copy
/// is the one the hardware reads ([`uniform_vgpr`]).
fn uniform_lane_read(code: &[Inst], starts: &BTreeSet<u32>, k: usize) -> bool {
    let i = &code[k];
    if !matches!(i.base_name(), Some("v_readlane_b32" | "v_readfirstlane_b32")) || !matches!(i.ext, crate::Ext::None) {
        return false;
    }
    let src = i.src(0);
    src >= crate::OP_VGPR0 && uniform_vgpr(code, starts, k, src - crate::OP_VGPR0, 12)
}

/// Whether VGPR `v` holds the same value in every lane where `code[k]`
/// reads it: its last write before `k` within the block computes it from
/// SGPRs, constants and such VGPRs only (a lane-local VALU instruction), or
/// loads it with a buffer load whose address VGPRs are such. Conservative:
/// a write outside the block, any other writer, a 64-bit write whose
/// extent is unclear, or `depth` used up count as lane-dependent.
fn uniform_vgpr(code: &[Inst], starts: &BTreeSet<u32>, k: usize, v: u16, depth: u8) -> bool {
    if depth == 0 {
        return false;
    }
    // Scalar operands are one value for the wave, but lane masks (VCC,
    // EXEC, SCC and their tests) are each invocation's own outside wave-mask
    // mode: SGPRs s0-s105, M0, inline constants and literals count.
    let src_ok = |op: u16, at: usize| match op {
        0..=105 | crate::OP_M0 | 128..=248 | 255 => true,
        _ if op >= crate::OP_VGPR0 => uniform_vgpr(code, starts, at, op - crate::OP_VGPR0, depth - 1),
        _ => false,
    };
    let mut j = k;
    while j > 0 && !starts.contains(&code[j].pc) {
        j -= 1;
        let w = &code[j];
        let Some(name) = w.base_name() else { return false };
        let valu = matches!(w.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3);
        let load = matches!(w.enc, Enc::Mubuf) && name.starts_with("buffer_load_") && !name.contains("lds");
        if !valu && !load {
            // Scalar instructions, compares, exports and waits write no
            // VGPR; other vector writes (and returning atomics) are not
            // followed: lane-dependent where they may write `v`.
            let writes = matches!(w.enc, Enc::Mtbuf | Enc::Mimg | Enc::Ds | Enc::Flat | Enc::Global | Enc::Scratch | Enc::Vintrp | Enc::Vop3p) || w.enc == Enc::Mubuf && name.contains("atomic");
            if writes && w.vdst() <= v && v < w.vdst().saturating_add(4) {
                return false;
            }
            continue;
        }
        if valu && w.enc == Enc::Vop3 && crate::vop3_kind(w.op) == crate::Vop3Kind::FromVopc {
            continue;
        }
        // (Lane reads write an SGPR.)
        if name.starts_with("v_readlane") || name.starts_with("v_readfirstlane") {
            continue;
        }
        let d = w.vdst();
        let n: u16 = if load {
            match ["x4", "xyzw", "x3", "xyz", "x2", "xy"].iter().position(|x| name.ends_with(x)) {
                Some(0 | 1) => 4,
                Some(2 | 3) => 3,
                Some(_) => 2,
                None => 1,
            }
        } else {
            1
        };
        let wide = valu && name.contains("64");
        if wide && (v == d + 1 || v == d) {
            return false;
        }
        if !(d <= v && v < d + n) {
            continue;
        }
        if load {
            let a = crate::OP_VGPR0 + w.buf_vaddr();
            return !(w.buf_idxen() || bits_offen(w)) || src_ok(a, j) && (!(w.buf_idxen() && bits_offen(w)) || src_ok(a + 1, j));
        }
        // A lane-local VALU instruction: its result depends on its sources.
        if !matches!(w.ext, crate::Ext::None) || (w.enc == Enc::Vop3 && w.is_vop3b()) {
            return false;
        }
        if name.starts_with("v_cmp") || name.starts_with("v_writelane") || name.starts_with("v_permlane") || name.starts_with("v_movrel") || name.starts_with("v_swap") || name.starts_with("v_mbcnt") || name.starts_with("v_cndmask") || name.starts_with("v_interp") || name.contains("_co_") || name.contains("_ci_") {
            return false;
        }
        let n_src = match w.enc {
            Enc::Vop1 => 1,
            Enc::Vop2 => 2,
            _ => match crate::vop3_kind(w.op) {
                crate::Vop3Kind::FromVop1 => 1,
                crate::Vop3Kind::FromVop2 => 2,
                _ => 3,
            },
        };
        // VOP2's mac/fma forms also read their destination.
        let acc = name.starts_with("v_mac_") || name.starts_with("v_fmac_");
        return (0..n_src).all(|s| src_ok(w.src(s), j)) && (!acc || uniform_vgpr(code, starts, j, d, depth - 1));
    }
    false
}

/// MUBUF OFFEN (word 0 bit 12).
fn bits_offen(i: &Inst) -> bool {
    (i.w0 >> 12) & 1 != 0
}

/// Diagnosis: `DS_LOCKSTEP_OFF=<hex address>[,...]` translates those
/// shaders without lockstep (and wave-mask) mode, each invocation a wave
/// of one (translations are then keyed by address, as with DS_WAVEMASK;
/// `;` separates too, for run drivers that split their variables at commas).
fn lockstep_off(addr: u64, emission: &mut impl EmissionHook) -> bool {
    emit::host_selection(emit::LOCKSTEP_ENV, addr, std::env::var("DS_LOCKSTEP_OFF").as_deref().ok(), false, &[',', ';'], emission)
}

const PC_EXIT: u32 = 0xFFFF_FFFF;

/// Branch condition of a conditional SOPP branch (None = always taken).
/// `before` holds the block's instructions before the branch.
fn branch_cond<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, before: &[Inst]) -> R<Option<Word>> {
    let name = ins.name().unwrap_or("");
    let bt = tr.t.bool_;
    if tr.lockstep && !tr.wave_masks && tr.uniformity.divergent_branches.contains(&ins.pc) {
        // The wave's decision: EXEC/VCC zero when no lane has its bit; SCC
        // from lane masks is the OR of the lanes' SCC (results != 0), or the
        // AND for equality compares.
        let (lane, all) = match name {
            "s_cbranch_vccz" | "s_cbranch_vccnz" | "s_cbranch_execz" | "s_cbranch_execnz" => {
                let src = if name.contains("vcc") { crate::OP_VCC_LO } else { crate::OP_EXEC_LO } as u32;
                let lo = tr.sreg(src)?;
                let hi = tr.sreg(src + 1)?;
                let o = e(tr.b.bitwise_or(tr.t.u32, None, lo, hi))?;
                let z = tr.u(0);
                (e(tr.b.i_not_equal(bt, None, o, z))?, false)
            }
            "s_cbranch_scc0" | "s_cbranch_scc1" => {
                let definition = before.iter().rev().find(|i| crate::uniform::writes_scc(i));
                let all = match emit::SCC_DEFINITION.native_result(ins.pc, &mut tr.emission, |evaluation| emission_seal::scc_definition(evaluation, definition)) {
                    Ok(w) => {
                        let n = w.name().unwrap_or("");
                        n.starts_with("s_cmp_eq_") || n.starts_with("s_cmpk_eq_")
                    }
                    Err(_) => {
                        tr.warn(format!("{:#x}: lane-dependent SCC from another block decided as any-lane", ins.pc));
                        false
                    }
                };
                (tr.get_scc()?, all)
            }
            _ => return Ok(Some(tr.bool_c(false))),
        };
        let wave = if all {
            let not = e(tr.b.logical_not(bt, None, lane))?;
            let any_not = tr.wave_any(not)?;
            e(tr.b.logical_not(bt, None, any_not))?
        } else {
            tr.wave_any(lane)?
        };
        return Ok(Some(match name {
            "s_cbranch_scc1" | "s_cbranch_vccnz" | "s_cbranch_execnz" => wave,
            _ => e(tr.b.logical_not(bt, None, wave))?,
        }));
    }
    use emit::BranchForm::*;
    Ok(match emit::direct_branch(ins, name, &mut tr.emission) {
        Always => None,
        SccZero => {
            let s = tr.get_scc()?;
            Some(e(tr.b.logical_not(bt, None, s))?)
        }
        SccOne => Some(tr.get_scc()?),
        MaskZero { vcc, negate } => {
            let src = if vcc { crate::OP_VCC_LO } else { crate::OP_EXEC_LO } as u32;
            let lo = tr.sreg(src)?;
            let hi = if tr.spec.wave64 { tr.sreg(src + 1)? } else { tr.u(0) };
            let o = e(tr.b.bitwise_or(tr.t.u32, None, lo, hi))?;
            let z = tr.u(0);
            let zero = e(tr.b.i_equal(bt, None, o, z))?;
            // `Spec::lane_votes` (per lane): decided for the 32-lane subgroup
            // as the hardware decides for the wave, so a lane whose EXEC (or
            // VCC: compares leave inactive lanes' bits clear) is empty stays
            // with its subgroup through the region, writing nothing, where
            // cross-lane operations (DPP, permlanes, lane reads after an
            // EXEC-all-lanes save) read it as hardware reads a lane EXEC
            // masked off. Decided per invocation, it left the region and the
            // reads found no value (the froxel fog's light-mask unions took
            // garbage at the volume's right edge, whose lanes skip the work).
            let zero = if tr.spec.lane_votes { tr.subgroup_all(zero)? } else { zero };
            Some(if negate { e(tr.b.logical_not(bt, None, zero))? } else { zero })
        }
        Unsupported => {
            tr.warn(format!("{:#x}: {name} never taken", ins.pc));
            Some(tr.bool_c(false))
        }
    })
}

/// Starts of the sync blocks of a compute program outside lockstep mode:
/// uniform blocks with an instruction that may place a workgroup barrier
/// (s_barrier, an LDS access, a wave64 v_readlane / v_readfirstlane).
fn sync_starts<H: EmissionHook>(tr: &T<'_, H>, code: &[Inst]) -> Vec<u32> {
    if !tr.spec.stage.is_group() || tr.lockstep {
        return Vec::new();
    }
    let starts: Vec<u32> = block_starts(code).into_iter().collect();
    if starts.len() <= 1 {
        return Vec::new();
    }
    let barrier = |i: &Inst| match i.base_name() {
        Some("s_barrier") => true,
        Some("v_readlane_b32" | "v_readfirstlane_b32") => tr.spec.wave64,
        _ => i.enc == Enc::Ds && !i.ds_gds() && !matches!(i.name(), Some("ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32")),
    };
    let mut out = Vec::new();
    for (bi, &s) in starts.iter().enumerate() {
        let end = starts.get(bi + 1).copied().unwrap_or(u32::MAX);
        if code.iter().any(|i| i.pc >= s && i.pc < end && tr.uniformity.is_uniform(i.pc) && barrier(i)) {
            out.push(s);
        }
    }
    out
}

/// Translates block [start, end) and stores the address of the block to
/// run next (PC_EXIT after s_endpgm) in `pc_var`.
/// A vector instruction that reads and writes only its own lane's registers
/// (and reads SGPRs): no SGPR, VCC or EXEC write (compares, carries, VOP3b,
/// lane reads), no other lane's register (DPP, permlane, writelane). Runs of
/// them share one lane guard (`Spec::lane_guards`).
fn lane_local(ins: &Inst) -> bool {
    if !matches!(ins.enc, Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p) || !matches!(ins.ext, crate::Ext::None | crate::Ext::Sdwa(_)) {
        return false;
    }
    if ins.enc == Enc::Vop3 && ins.is_vop3b() {
        return false;
    }
    let Some(name) = ins.base_name() else { return false };
    !(name.starts_with("v_cmp")
        || name.starts_with("v_readlane")
        || name.starts_with("v_readfirstlane")
        || name.starts_with("v_writelane")
        || name.starts_with("v_permlane")
        || name.starts_with("v_movrel")
        || name.starts_with("v_swap")
        || name.contains("_co_")
        || name.contains("_ci_"))
}

/// Shortest run of lane-local instructions given a lane guard of its own
/// (the guard's branch and labels cost about one select's words).
const LANE_GUARD_MIN: usize = 3;

/// Whether `ins` has no effect in a lane EXEC masks off: a lane-local VALU
/// op, a vector memory or LDS access (not GDS) or a wait (`masked_skip`).
/// Whether a program writes memory (buffer, image, flat and global stores
/// and atomics; LDS and scratch stay private): side effects that depth and
/// stencil tests before the shader would leave out for hidden fragments
/// (`Spec::early_ok`).
pub fn writes_memory(code: &[Inst]) -> bool {
    code.iter().any(|ins| {
        let Some(n) = ins.name() else { return false };
        match ins.enc {
            Enc::Mubuf | Enc::Mtbuf | Enc::Flat | Enc::Global => n.contains("_store") || n.contains("_atomic"),
            Enc::Mimg => n.starts_with("image_store") || n.starts_with("image_atomic"),
            Enc::Ds => ins.ds_gds(),
            _ => false,
        }
    })
}

fn exec_masked(ins: &Inst) -> bool {
    match ins.enc {
        Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Flat | Enc::Global | Enc::Scratch => true,
        Enc::Ds => !ins.ds_gds(),
        Enc::Sopp => matches!(ins.name(), Some("s_waitcnt" | "s_nop" | "s_inst_prefetch")),
        _ => lane_local(ins),
    }
}

/// A forward s_cbranch_execz over (or s_cbranch_execnz past) instructions
/// that all have no effect in lanes EXEC masks off: whether a wave takes it
/// changes nothing when it has no active lane, so lockstep mode need not
/// decide it for the workgroup (a vote: a workgroup barrier each time).
/// Some(false): execz never taken (the region runs, each lane by its EXEC
/// bit, as it does already for a wave with no active lane beside an active
/// one); Some(true): execnz always taken (the region it skips runs only
/// with no lane active). The bitonic sort steps of the title's particle
/// sorting cast two such votes per step (FINDINGS.md 2026-10-30).
/// `DS_MASKED_SKIP=0` (diagnosis): every lane-dependent branch of lockstep
/// mode decided by a vote, as before 2026-10-30.
pub(crate) fn masked_skip_on() -> bool {
    static W: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *W.get_or_init(|| std::env::var("DS_MASKED_SKIP").ok().as_deref() != Some("0"))
}

pub(crate) fn masked_skip(code: &[Inst], k: usize) -> Option<bool> {
    let ins = &code[k];
    let taken = match ins.name()? {
        "s_cbranch_execz" => false,
        "s_cbranch_execnz" => true,
        _ => return None,
    };
    let target = ins.branch_target()?;
    if target <= ins.pc {
        return None;
    }
    code[k + 1..].iter().take_while(|i| i.pc < target).all(exec_masked).then_some(taken)
}

fn emit_block_body<const TABLE_PROBE: bool, const PRIVATE_PROBE: bool, const REPLAY: bool, H: EmissionHook>(tr: &mut T<'_, H>, code: &[Inst], start: u32, end: u32, observer: &mut Observer<REPLAY, impl FnMut(Visit)>) -> R<()> {
    // LDS accesses of other blocks are unknown here.
    tr.lds_state = 3;
    let mut next_pc = PC_EXIT;
    let mut terminated = false;
    let mut first = None;
    // The end (exclusive index) of the lane-guarded run being translated.
    let mut guarded_until = 0usize;
    for (k, ins) in code.iter().enumerate() {
        if ins.pc < start || ins.pc >= end {
            continue;
        }
        if k < guarded_until {
            continue;
        }
        let first = *first.get_or_insert(k);
        tr.cur_pc = ins.pc;
        pops::boundary(tr, ins.pc)?;
        if tr.spec.lane_guards && lane_local(ins) {
            let mut j = k;
            while j < code.len() && code[j].pc < end && lane_local(&code[j]) && !code[j].is_endpgm() && code[j].branch_target().is_none()
                && (j == k || !pops::is_boundary(tr, code[j].pc)) {
                j += 1;
            }
            if j - k >= LANE_GUARD_MIN {
                let act = tr.active()?;
                let run = &code[k..j];
                let mut body = |tr: &mut T<'_, H>| {
                    tr.reset_vcache();
                    tr.lane_guard = true;
                    let r = run.iter().try_for_each(|i| translate_inst::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, i, observer));
                    tr.lane_guard = false;
                    tr.reset_vcache();
                    r
                };
                if act == tr.bool_c(true) {
                    body(tr)?;
                } else {
                    tr.guarded(act, &mut body)?;
                }
                guarded_until = j;
                next_pc = code.get(j).map(|n| n.pc).unwrap_or(PC_EXIT);
                continue;
            }
        }
        next_pc = code.get(k + 1).map(|n| n.pc).unwrap_or(PC_EXIT);
        if ins.is_endpgm() {
            let x = tr.u(PC_EXIT);
            ok(tr.b.store(tr.pc_var, x, None, []))?;
            terminated = true;
            break;
        }
        if let Some(target) = ins.branch_target() {
            // (Lockstep mode, `masked_skip`: no vote. `DS_MASKED_SKIP=0`:
            // every lane-dependent branch voted on, as before 2026-10-30.)
            // (Wave-mask mode with `DS_EXEC_PARTIAL=1` too: EXEC may then be
            // partial there.)
            let decide = (tr.prepared || masked_skip_on()) && tr.lockstep && if tr.wave_masks { crate::wavemask::exec_partial() } else { tr.uniformity.divergent_branches.contains(&ins.pc) };
            let skip = decide.then(|| masked_skip(code, k)).flatten();
            let cond = match skip {
                Some(taken) => {
                    tr.masked_skips += 1;
                    Some(tr.bool_c(taken))
                }
                None => branch_cond(tr, ins, &code[first..k])?,
            };
            let tv = tr.u(target);
            let val = match cond {
                None => tv,
                Some(c) => {
                    let fv = tr.u(next_pc);
                    e(tr.b.select(tr.t.u32, None, c, tv, fv))?
                }
            };
            ok(tr.b.store(tr.pc_var, val, None, []))?;
            terminated = true;
            break;
        }
        translate_inst::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, ins, observer)?;
    }
    if !terminated {
        let x = tr.u(if end == u32::MAX { PC_EXIT } else { next_pc });
        ok(tr.b.store(tr.pc_var, x, None, []))?;
    }
    Ok(())
}

/// Next-address value after the loop watchdog stopped an invocation (no
/// block starts there).
const PC_STOPPED: u32 = 0xFFFF_FFFE;

/// The loops of a program as address ranges [header, end) (end: the end of
/// the block of its last back edge), outermost first for equal headers; None
/// when two ranges overlap without nesting or a branch enters a range
/// elsewhere than at its header (the dispatcher handles those).
fn loop_ranges(code: &[Inst], starts: &BTreeSet<u32>) -> Option<Vec<(u32, u32)>> {
    let block_end = |pc: u32| starts.range(pc + 1..).next().copied().unwrap_or(u32::MAX);
    let mut loops: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();
    for ins in code {
        if let Some(t) = ins.branch_target() {
            if t <= ins.pc {
                let e = block_end(ins.pc);
                let x = loops.entry(t).or_insert(e);
                *x = (*x).max(e);
            }
        }
    }
    let list: Vec<(u32, u32)> = loops.into_iter().collect();
    for (i, &(_, e1)) in list.iter().enumerate() {
        for &(h2, e2) in &list[i + 1..] {
            // h1 < h2: nested (e2 <= e1) or disjoint (h2 >= e1).
            if h2 < e1 && e2 > e1 {
                return None;
            }
        }
    }
    for ins in code {
        if let Some(t) = ins.branch_target() {
            for &(h, e) in &list {
                let inside = |a: u32| a >= h && a < e;
                if inside(t) && t != h && !inside(ins.pc) {
                    return None;
                }
            }
        }
    }
    Some(list)
}

/// Structured control flow (see the module documentation): the blocks of
/// [lo, hi) in address order, loops as structured loops.
fn emit_structured<const TABLE_PROBE: bool, const PRIVATE_PROBE: bool, const REPLAY: bool, H: EmissionHook>(tr: &mut T<'_, H>, code: &[Inst], starts: &BTreeSet<u32>, loops: &[(u32, u32)], observer: &mut Observer<REPLAY, impl FnMut(Visit)>) -> R<()> {
    let first = code[0].pc;
    let s0 = tr.u(first);
    ok(tr.b.store(tr.pc_var, s0, None, []))?;
    let starts_vec: Vec<u32> = starts.iter().copied().collect();
    emit_range::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, code, &starts_vec, loops, 0, starts_vec.len(), None, observer)?;
    emit_watchdog_record(tr)?;
    pops_end(tr)?;
    ok(tr.b.ret())?;
    Ok(())
}

/// Blocks `lo..hi` of `starts`; `inside`: the header of the loop being
/// emitted (its own range is not a nested loop).
fn emit_range<const TABLE_PROBE: bool, const PRIVATE_PROBE: bool, const REPLAY: bool, H: EmissionHook>(tr: &mut T<'_, H>, code: &[Inst], starts: &[u32], loops: &[(u32, u32)], lo: usize, hi: usize, inside: Option<u32>, observer: &mut Observer<REPLAY, impl FnMut(Visit)>) -> R<()> {
    if tr.spec.dom_nest {
        return emit_nested::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, code, starts, loops, lo, hi, inside, observer);
    }
    let mut i = lo;
    while i < hi {
        let s = starts[i];
        if let Some(&(h, end)) = loops.iter().find(|&&(h, _)| h == s && Some(h) != inside) {
            let j = starts.iter().position(|&x| x >= end).unwrap_or(starts.len()).min(hi);
            emit_loop::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, code, starts, loops, i, j, h, observer)?;
            i = j;
            continue;
        }
        let end = starts.get(i + 1).copied().unwrap_or(u32::MAX);
        let pc = e(tr.b.load(tr.t.u32, None, tr.pc_var, None, []))?;
        let k = tr.u(s);
        let here = e(tr.b.i_equal(tr.t.bool_, None, pc, k))?;
        let (body, merge) = (tr.b.id(), tr.b.id());
        ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
        ok(tr.b.branch_conditional(here, body, merge, []))?;
        e(tr.b.begin_block(Some(body)))?;
        emit_block_body::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, code, s, end, observer)?;
        ok(tr.b.branch(merge))?;
        e(tr.b.begin_block(Some(merge)))?;
        i += 1;
    }
    Ok(())
}

/// The addresses block [s, e) may store as the next one, as
/// `emit_block_body` stores them: its branch's target and, for a
/// conditional branch, the next instruction's (PC_EXIT past the program);
/// PC_EXIT after s_endpgm; else the next block (PC_EXIT for the last).
fn block_succs(code: &[Inst], s: u32, e: u32) -> Vec<u32> {
    let first = code.partition_point(|i| i.pc < s);
    for (k, ins) in code.iter().enumerate().skip(first) {
        if ins.pc >= e {
            break;
        }
        if ins.is_endpgm() {
            return vec![PC_EXIT];
        }
        if let Some(t) = ins.branch_target() {
            let mut out = vec![t];
            if ins.name() != Some("s_branch") {
                out.push(code.get(k + 1).map_or(PC_EXIT, |n| n.pc));
            }
            return out;
        }
    }
    vec![if e == u32::MAX { PC_EXIT } else { e }]
}

/// A node of a range's forward graph (`emit_nested`): one block (`lo`), or
/// a nested loop over blocks `lo..hi` entered only at its header.
struct Node {
    lo: usize,
    hi: usize,
    start: u32,
    header: Option<u32>,
}

/// A range's forward graph and dominator tree (`emit_nested`).
struct Graph {
    nodes: Vec<Node>,
    /// Dominated nodes of each node in address order; `kids[n]`: the
    /// virtual root's.
    kids: Vec<Vec<usize>>,
    /// Forward edges to the range's nodes.
    succ: Vec<Vec<usize>>,
    /// The node may leave the pass otherwise: a back edge, a target outside
    /// the range, the end of the program, or (a loop) the loop watchdog.
    exits: Vec<bool>,
    /// Pre-order position in the dominator tree and the subtree's size.
    pre: Vec<usize>,
    size: Vec<usize>,
    /// Nodes in pre-order (a subtree is `order[pre[k]..pre[k] + size[k]]`).
    order: Vec<usize>,
}

/// Nesting depth of guarded regions beyond which a block's dominated
/// blocks follow its region instead of nesting in it (a long chain of
/// joins would nest as deep as it is long).
const MAX_NEST: u32 = 24;

/// Blocks `lo..hi` of `starts` (`Spec::dom_nest`), each emitted inside the
/// guarded region of its immediate dominator over the range's forward edges
/// (back edges end a pass; exits leave it): a block can run in a pass only
/// after its dominator ran in it, so its guard is tested only then. Address
/// order is a topological order of forward edges, and emitting siblings in
/// it, each with its dominated blocks, keeps every block after all its
/// predecessors (they are all dominated by its dominator). A block every
/// path from its dominator's region reaches (an if's join) needs no guard
/// (`emit_tree`). Blocks no forward edge reaches hang off a virtual root and
/// stay at the range's level.
fn emit_nested<const TABLE_PROBE: bool, const PRIVATE_PROBE: bool, const REPLAY: bool, H: EmissionHook>(tr: &mut T<'_, H>, code: &[Inst], starts: &[u32], loops: &[(u32, u32)], lo: usize, hi: usize, inside: Option<u32>, observer: &mut Observer<REPLAY, impl FnMut(Visit)>) -> R<()> {
    let mut nodes: Vec<Node> = Vec::new();
    let mut i = lo;
    while i < hi {
        let s = starts[i];
        if let Some(&(h, end)) = loops.iter().find(|&&(h, _)| h == s && Some(h) != inside) {
            let j = starts.iter().position(|&x| x >= end).unwrap_or(starts.len()).min(hi);
            nodes.push(Node { lo: i, hi: j, start: s, header: Some(h) });
            i = j;
        } else {
            nodes.push(Node { lo: i, hi: i + 1, start: s, header: None });
            i += 1;
        }
    }
    let n = nodes.len();
    let at: HashMap<u32, usize> = nodes.iter().enumerate().map(|(k, x)| (x.start, k)).collect();
    let mut succ: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut exits = vec![false; n];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (k, node) in nodes.iter().enumerate() {
        let span_end = starts.get(node.hi).copied().unwrap_or(u32::MAX);
        exits[k] = node.header.is_some();
        for b in node.lo..node.hi {
            let (s, e) = (starts[b], starts.get(b + 1).copied().unwrap_or(u32::MAX));
            for t in block_succs(code, s, e) {
                // A nested loop's own edges stay inside it.
                if node.header.is_some() && t >= node.start && t < span_end {
                    continue;
                }
                match at.get(&t) {
                    Some(&m) if m > k => {
                        if !succ[k].contains(&m) {
                            succ[k].push(m);
                            preds[m].push(k);
                        }
                    }
                    _ => exits[k] = true,
                }
            }
        }
    }
    // Immediate dominators (Cooper, Harvey and Kennedy over the topological
    // order; `n` is the virtual root).
    let root = n;
    let mut idom = vec![root; n];
    for k in 1..n {
        let mut d: Option<usize> = None;
        for &p in &preds[k] {
            d = Some(match d {
                None => p,
                Some(mut a) => {
                    let mut b = p;
                    while a != b {
                        if a == root || b == root {
                            a = root;
                            break;
                        }
                        if a > b {
                            a = idom[a];
                        } else {
                            b = idom[b];
                        }
                    }
                    a
                }
            });
        }
        idom[k] = d.unwrap_or(root);
    }
    let mut kids: Vec<Vec<usize>> = vec![Vec::new(); n + 1];
    for k in 0..n {
        kids[idom[k]].push(k);
    }
    // Pre-order numbering (iterative).
    let (mut pre, mut size, mut order) = (vec![0; n], vec![1; n], Vec::with_capacity(n));
    let mut stack: Vec<(usize, bool)> = kids[root].iter().rev().map(|&k| (k, false)).collect();
    while let Some((k, done)) = stack.pop() {
        if done {
            size[k] = 1 + kids[k].iter().map(|&c| size[c]).sum::<usize>();
            continue;
        }
        pre[k] = order.len();
        order.push(k);
        stack.push((k, true));
        for &c in kids[k].iter().rev() {
            stack.push((c, false));
        }
    }
    let g = Graph { nodes, kids, succ, exits, pre, size, order };
    let top = g.kids[root].clone();
    emit_tree::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, code, starts, loops, &g, top, None, 0, observer)
}

/// Nodes `list` (siblings in address order) of `emit_nested`, each with
/// the nodes it dominates: inside its guarded region, or after it (a loop,
/// or at `MAX_NEST`). With `parent` (the list is its dominated nodes),
/// a node whose every way in from the parent's region so far leads to it
/// (no exits, no loops, every edge of the parent and of the earlier
/// siblings' subtrees into those or to it) runs without a guard: the next
/// address is certainly its own there.
fn emit_tree<const TABLE_PROBE: bool, const PRIVATE_PROBE: bool, const REPLAY: bool, H: EmissionHook>(tr: &mut T<'_, H>, code: &[Inst], starts: &[u32], loops: &[(u32, u32)], g: &Graph, list: Vec<usize>, parent: Option<usize>, depth: u32, observer: &mut Observer<REPLAY, impl FnMut(Visit)>) -> R<()> {
    // The parent's region so far: its members, their edges leaving it, and
    // whether one may exit.
    let mut members: crate::HashSet<usize> = crate::HashSet::default();
    let mut out: crate::HashSet<usize> = crate::HashSet::default();
    let mut bad = true;
    if let Some(p) = parent {
        members.insert(p);
        out.extend(g.succ[p].iter().copied());
        bad = g.exits[p];
    }
    let direct: crate::HashSet<usize> = list.iter().copied().collect();
    let mut queue: VecDeque<usize> = list.into();
    while let Some(k) = queue.pop_front() {
        let node = &g.nodes[k];
        let certain = parent.is_some() && direct.contains(&k) && !bad && out.iter().all(|&t| t == k);
        if parent.is_some() && direct.contains(&k) {
            // The parent's region grows by this node's subtree (emitted
            // before the next sibling, from the queue or nested).
            for &m in &g.order[g.pre[k]..g.pre[k] + g.size[k]] {
                members.insert(m);
                bad |= g.exits[m];
                out.extend(g.succ[m].iter().copied());
            }
            out.retain(|t| !members.contains(t));
        }
        if let Some(h) = node.header {
            emit_loop::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, code, starts, loops, node.lo, node.hi, h, observer)?;
            for &c in g.kids[k].iter().rev() {
                queue.push_front(c);
            }
            continue;
        }
        let s = node.start;
        let end = starts.get(node.lo + 1).copied().unwrap_or(u32::MAX);
        let nested = depth < MAX_NEST;
        if certain {
            emit_block_body::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, code, s, end, observer)?;
            if nested && !g.kids[k].is_empty() {
                emit_tree::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, code, starts, loops, g, g.kids[k].clone(), Some(k), depth + 1, observer)?;
            } else {
                for &c in g.kids[k].iter().rev() {
                    queue.push_front(c);
                }
            }
            continue;
        }
        let pc = e(tr.b.load(tr.t.u32, None, tr.pc_var, None, []))?;
        let ks = tr.u(s);
        let here = e(tr.b.i_equal(tr.t.bool_, None, pc, ks))?;
        let (body, merge) = (tr.b.id(), tr.b.id());
        ok(tr.b.selection_merge(merge, spirv::SelectionControl::NONE))?;
        ok(tr.b.branch_conditional(here, body, merge, []))?;
        e(tr.b.begin_block(Some(body)))?;
        emit_block_body::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, code, s, end, observer)?;
        if nested && !g.kids[k].is_empty() {
            emit_tree::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, code, starts, loops, g, g.kids[k].clone(), Some(k), depth + 1, observer)?;
        }
        ok(tr.b.branch(merge))?;
        e(tr.b.begin_block(Some(merge)))?;
        if !nested {
            for &c in g.kids[k].iter().rev() {
                queue.push_front(c);
            }
        }
    }
    Ok(())
}

/// The loop with header `h` over blocks `lo..hi`: repeats while the next
/// address is `h` (counted by the loop watchdog).
fn emit_loop<const TABLE_PROBE: bool, const PRIVATE_PROBE: bool, const REPLAY: bool, H: EmissionHook>(tr: &mut T<'_, H>, code: &[Inst], starts: &[u32], loops: &[(u32, u32)], lo: usize, hi: usize, h: u32, observer: &mut Observer<REPLAY, impl FnMut(Visit)>) -> R<()> {
    let (head, body, cont, merge) = (tr.b.id(), tr.b.id(), tr.b.id(), tr.b.id());
    ok(tr.b.branch(head))?;
    e(tr.b.begin_block(Some(head)))?;
    ok(tr.b.loop_merge(merge, cont, spirv::LoopControl::NONE, []))?;
    ok(tr.b.branch(body))?;
    e(tr.b.begin_block(Some(body)))?;
    emit_range::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, code, starts, loops, lo, hi, Some(h), observer)?;
    ok(tr.b.branch(cont))?;
    e(tr.b.begin_block(Some(cont)))?;
    let bt = tr.t.bool_;
    let pc = e(tr.b.load(tr.t.u32, None, tr.pc_var, None, []))?;
    let kh = tr.u(h);
    let mut again = e(tr.b.i_equal(bt, None, pc, kh))?;
    if let Some(ctr) = tr.loop_ctr {
        let n = e(tr.b.load(tr.t.u32, None, ctr, None, []))?;
        let one = tr.u(1);
        let n = e(tr.b.i_add(tr.t.u32, None, n, one))?;
        ok(tr.b.store(ctr, n, None, []))?;
        let lim = tr.u(loop_limit());
        let over = e(tr.b.u_greater_than_equal(bt, None, n, lim))?;
        // Stopped: no block runs any more (the record follows at the end).
        let stop = e(tr.b.logical_and(bt, None, again, over))?;
        let ks = tr.u(PC_STOPPED);
        let npc = e(tr.b.select(tr.t.u32, None, stop, ks, pc))?;
        ok(tr.b.store(tr.pc_var, npc, None, []))?;
        let go = e(tr.b.logical_not(bt, None, over))?;
        again = e(tr.b.logical_and(bt, None, again, go))?;
    }
    ok(tr.b.branch_conditional(again, head, merge, []))?;
    e(tr.b.begin_block(Some(merge)))?;
    Ok(())
}

/// After the program: an invocation left with a block still to run was
/// stopped by the loop watchdog; it records that and the program address.
fn emit_watchdog_record<H: EmissionHook>(tr: &mut T<'_, H>) -> R<()> {
    let Some(wd) = tr.watchdog else { return Ok(()) };
    let ex = tr.u(PC_EXIT);
    let pc3 = e(tr.b.load(tr.t.u32, None, tr.pc_var, None, []))?;
    let stopped = e(tr.b.i_not_equal(tr.t.bool_, None, pc3, ex))?;
    let rec = tr.b.id();
    let end = tr.b.id();
    ok(tr.b.selection_merge(end, spirv::SelectionControl::NONE))?;
    ok(tr.b.branch_conditional(stopped, rec, end, []))?;
    e(tr.b.begin_block(Some(rec)))?;
    let z = tr.u(0);
    let p = e(tr.b.access_chain(tr.t.sb_u32, None, wd, [z, z]))?;
    let scope = tr.u(spirv::Scope::Device as u32);
    let one = tr.u(1);
    e(tr.b.atomic_i_add(tr.t.u32, None, p, scope, z, one))?;
    let (bl, bh) = tr.code_base()?;
    for (k, c) in [(1, bl), (2, bh)] {
        let i = tr.u(k);
        let p = e(tr.b.access_chain(tr.t.sb_u32, None, wd, [z, i]))?;
        ok(tr.b.store(p, c, None, []))?;
    }
    // Its SGPRs as they were when it stopped (a loop's bound read from
    // memory, the user data's pointers).
    for k in 0..32u32 {
        let v = tr.sreg(k)?;
        let i = tr.u(WATCHDOG_SGPRS_AT + k);
        let p = e(tr.b.access_chain(tr.t.sb_u32, None, wd, [z, i]))?;
        ok(tr.b.store(p, v, None, []))?;
    }
    ok(tr.b.branch(end))?;
    e(tr.b.begin_block(Some(end)))?;
    Ok(())
}

/// The dispatcher: a loop over a switch on the next block's address. With
/// sync blocks it runs in rounds (an outer loop): an invocation reaching a
/// sync block after other blocks of the round leaves the inner loop, whose
/// merge reconverges each subgroup, and the next round starts at that block
/// for every invocation, so its barriers are the same dynamic instances.
fn emit_dispatch_loop<const TABLE_PROBE: bool, const PRIVATE_PROBE: bool, const REPLAY: bool, H: EmissionHook>(tr: &mut T<'_, H>, code: &[Inst], starts: &BTreeSet<u32>, observer: &mut Observer<REPLAY, impl FnMut(Visit)>) -> R<()> {
    let first = code[0].pc;
    let s0 = tr.u(first);
    ok(tr.b.store(tr.pc_var, s0, None, []))?;
    let rounds = match tr.sync_steps {
        Some(steps) if !tr.sync_starts.is_empty() => {
            let (oh, ob, oc, ox) = (tr.b.id(), tr.b.id(), tr.b.id(), tr.b.id());
            ok(tr.b.branch(oh))?;
            e(tr.b.begin_block(Some(oh)))?;
            ok(tr.b.loop_merge(ox, oc, spirv::LoopControl::NONE, []))?;
            ok(tr.b.branch(ob))?;
            e(tr.b.begin_block(Some(ob)))?;
            let z = tr.u(0);
            ok(tr.b.store(steps, z, None, []))?;
            Some((steps, oh, oc, ox))
        }
        _ => None,
    };
    let header = tr.b.id();
    let dispatch = tr.b.id();
    let sw_merge = tr.b.id();
    let cont = tr.b.id();
    let exit = tr.b.id();
    ok(tr.b.branch(header))?;
    e(tr.b.begin_block(Some(header)))?;
    ok(tr.b.loop_merge(exit, cont, spirv::LoopControl::NONE, []))?;
    ok(tr.b.branch(dispatch))?;
    e(tr.b.begin_block(Some(dispatch)))?;
    let pc = e(tr.b.load(tr.t.u32, None, tr.pc_var, None, []))?;
    if let Some((steps, ..)) = rounds {
        let bt = tr.t.bool_;
        let n = e(tr.b.load(tr.t.u32, None, steps, None, []))?;
        let mut at_sync = tr.bool_c(false);
        for s in tr.sync_starts.clone() {
            let k = tr.u(s);
            let eq = e(tr.b.i_equal(bt, None, pc, k))?;
            at_sync = e(tr.b.logical_or(bt, None, at_sync, eq))?;
        }
        let z = tr.u(0);
        let started = e(tr.b.i_not_equal(bt, None, n, z))?;
        let leave = e(tr.b.logical_and(bt, None, at_sync, started))?;
        let (brk, go) = (tr.b.id(), tr.b.id());
        ok(tr.b.selection_merge(go, spirv::SelectionControl::NONE))?;
        ok(tr.b.branch_conditional(leave, brk, go, []))?;
        e(tr.b.begin_block(Some(brk)))?;
        ok(tr.b.branch(exit))?;
        e(tr.b.begin_block(Some(go)))?;
        let one = tr.u(1);
        let n1 = e(tr.b.i_add(tr.t.u32, None, n, one))?;
        ok(tr.b.store(steps, n1, None, []))?;
    }
    let block_ids: Vec<(u32, Word)> = starts.iter().map(|&s| (s, tr.b.id())).collect();
    ok(tr.b.selection_merge(sw_merge, spirv::SelectionControl::NONE))?;
    let targets: Vec<(Operand, Word)> = block_ids.iter().map(|&(s, id)| (Operand::LiteralBit32(s), id)).collect();
    ok(tr.b.switch(pc, sw_merge, targets))?;
    let starts_vec: Vec<u32> = starts.iter().copied().collect();
    for (bi, &(start, id)) in block_ids.iter().enumerate() {
        e(tr.b.begin_block(Some(id)))?;
        let end = starts_vec.get(bi + 1).copied().unwrap_or(u32::MAX);
        emit_block_body::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, code, start, end, observer)?;
        ok(tr.b.branch(sw_merge))?;
    }
    e(tr.b.begin_block(Some(sw_merge)))?;
    ok(tr.b.branch(cont))?;
    e(tr.b.begin_block(Some(cont)))?;
    let pc2 = e(tr.b.load(tr.t.u32, None, tr.pc_var, None, []))?;
    let ex = tr.u(PC_EXIT);
    let mut done = e(tr.b.i_equal(tr.t.bool_, None, pc2, ex))?;
    if let Some(ctr) = tr.loop_ctr {
        let n = e(tr.b.load(tr.t.u32, None, ctr, None, []))?;
        let one = tr.u(1);
        let n = e(tr.b.i_add(tr.t.u32, None, n, one))?;
        ok(tr.b.store(ctr, n, None, []))?;
        let lim = tr.u(loop_limit());
        let over = e(tr.b.u_greater_than_equal(tr.t.bool_, None, n, lim))?;
        done = e(tr.b.logical_or(tr.t.bool_, None, done, over))?;
    }
    ok(tr.b.branch_conditional(done, exit, header, []))?;
    e(tr.b.begin_block(Some(exit)))?;
    if let Some((_, oh, oc, ox)) = rounds {
        // Next round unless finished (or stopped by the watchdog).
        ok(tr.b.branch(oc))?;
        e(tr.b.begin_block(Some(oc)))?;
        let pc3 = e(tr.b.load(tr.t.u32, None, tr.pc_var, None, []))?;
        let mut fin = e(tr.b.i_equal(tr.t.bool_, None, pc3, ex))?;
        if let Some(ctr) = tr.loop_ctr {
            let n = e(tr.b.load(tr.t.u32, None, ctr, None, []))?;
            let lim = tr.u(loop_limit());
            let over = e(tr.b.u_greater_than_equal(tr.t.bool_, None, n, lim))?;
            fin = e(tr.b.logical_or(tr.t.bool_, None, fin, over))?;
        }
        ok(tr.b.branch_conditional(fin, ox, oh, []))?;
        e(tr.b.begin_block(Some(ox)))?;
    }
    emit_watchdog_record(tr)?;
    pops_end(tr)?;
    ok(tr.b.ret())?;
    Ok(())
}

fn translate_inst<const TABLE_PROBE: bool, const PRIVATE_PROBE: bool, const REPLAY: bool, H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, observer: &mut Observer<REPLAY, impl FnMut(Visit)>) -> R<()> {
    if H::SHADOW {
        if tr.emission.skip_instruction(ins.pc) {
            return Ok(());
        }
        if ins.enc == Enc::Mimg
            && let Some((res, _)) = preflight::resource(tr.plan, ins)
            && !tr.images.contains_key(&res)
        {
            tr.emission.missing_builder_input("image_instruction_specialization_unobserved");
            return Ok(());
        }
        let result = translate_inst_body::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, ins, observer);
        if result.is_err() {
            tr.emission.instruction_refused(ins.pc);
        }
        return result;
    }
    translate_inst_body::<TABLE_PROBE, PRIVATE_PROBE, REPLAY, H>(tr, ins, observer)
}

#[inline]
fn translate_inst_body<const TABLE_PROBE: bool, const PRIVATE_PROBE: bool, const REPLAY: bool, H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, observer: &mut Observer<REPLAY, impl FnMut(Visit)>) -> R<()> {
    tr.cur_pc = ins.pc;
    if TABLE_PROBE && let Some((table_pc, image_pc)) = tr.table_probe && ins.pc == image_pc {
        let &(res, _) = tr.plan.inst_res.get(&ins.pc).ok_or("private table probe resource unavailable")?;
        mem::private_table_entry(tr, ins, table_pc, res)?;
        return Ok(());
    }
    translate_one::<TABLE_PROBE, REPLAY, H>(tr, ins, observer)?;
    if let (Some((pc, reg)), Some(var)) = (tr.spec.probe, tr.probe_var) {
        if ins.pc == pc {
            let n = reg & 0xFFF;
            let v = if reg & PROBE_SGPR != 0 { tr.sreg(n)? } else { tr.vreg(n)? };
            let v = if reg & (PROBE_UINT | PROBE_SINT) != 0 {
                let (u, f) = (tr.t.u32, tr.t.f32);
                let x = if reg & PROBE_SINT != 0 {
                    let i = e(tr.b.bitcast(tr.t.i32, None, v))?;
                    e(tr.b.convert_s_to_f(f, None, i))?
                } else {
                    e(tr.b.convert_u_to_f(f, None, v))?
                };
                e(tr.b.bitcast(u, None, x))?
            } else {
                v
            };
            ok(tr.b.store(var, v, None, []))?;
        }
    }
    if let Some((pc, g)) = tr.spec.dump {
        if ins.pc == pc {
            if g[2] & DUMP_POS != 0 && ins.enc == Enc::Exp {
                emit_pos_dump(tr, ins, g)?;
            } else {
                emit_dump(tr, g)?;
            }
        }
    }
    if PRIVATE_PROBE {
        let probe = tr.private_probe.expect("private probe translation");
        if ins.pc == probe.pc {
            write_private_probe_value(tr, probe)?;
        }
    }
    Ok(())
}

// Vulkan Fragment Operations: "Multiple fragment shader invocations may be
// executed for the same fragment" and their stores and atomics have their
// normal effect. Reserve by device-scope atomic add in every stage. No
// invocation reads another invocation's record, so relaxed ordering suffices.
fn reserve_private_probe_slot<H: EmissionHook>(tr: &mut T<'_, H>, probe: PrivateProbe) -> R<()> {
    let slot = tr.private_probe_slot.unwrap();
    let buf = tr.dump_buf.unwrap();
    let u = tr.t.u32;
    let bt = tr.t.bool_;
    let covered = if tr.spec.stage == Stage::Fragment {
        let var = match tr.helper_var {
            Some(var) => var,
            None => {
                let var = tr.input(bt, Some(BuiltIn::HelperInvocation), None);
                tr.helper_var = Some(var);
                var
            }
        };
        let helper = e(tr.b.load(bt, None, var, None, []))?;
        e(tr.b.logical_not(bt, None, helper))?
    } else {
        tr.bool_c(true)
    };
    tr.guarded(covered, &mut |tr| {
        let z = tr.u(0);
        let one = tr.u(1);
        let count = e(tr.b.access_chain(tr.t.sb_u32, None, buf, [z, z]))?;
        let scope = tr.u(spirv::Scope::Device as u32);
        let index = e(tr.b.atomic_i_add(u, None, count, scope, z, one))?;
        let capacity = tr.u(probe.slots);
        let inside = e(tr.b.u_less_than(bt, None, index, capacity))?;
        tr.guarded(inside, &mut |tr| {
            let width = tr.u(PRIVATE_PROBE_SLOT_WORDS);
            let offset = e(tr.b.i_mul(u, None, index, width))?;
            let first = e(tr.b.i_add(u, None, offset, one))?;
            ok(tr.b.store(slot, first, None, []))?;
            let id = match tr.spec.stage {
                Stage::Compute => {
                    // Vulkan GlobalInvocationId: each component is the workgroup index
                    // multiplied by its size "plus LocalInvocationId". Adjacent
                    // invocations in a multi-invocation workgroup have distinct IDs.
                    let input = tr.input(tr.t.v3u, Some(BuiltIn::GlobalInvocationId), None);
                    let id = e(tr.b.load(tr.t.v3u, None, input, None, []))?;
                    [0, 1, 2].map(|axis| e(tr.b.composite_extract(u, None, id, [axis])))
                }
                Stage::Vertex | Stage::TessEval => {
                    let (vertex, instance) = tr.vertex_ids.unwrap();
                    [Ok(vertex), Ok(instance), Ok(z)]
                }
                // (The private probe is an experiment of the plain stages; the mesh form of a geometry stage never runs it.)
                Stage::MeshGs(_) => [Ok(z), Ok(z), Ok(z)],
                Stage::Fragment => {
                    let coord = tr.frag_coord.unwrap();
                    let coord = e(tr.b.load(tr.t.v4f, None, coord, None, []))?;
                    let mut xy = [z; 2];
                    for (axis, word) in xy.iter_mut().enumerate() {
                        let component = e(tr.b.composite_extract(tr.t.f32, None, coord, [axis as u32]))?;
                        *word = e(tr.b.bitcast(u, None, component))?;
                    }
                    [Ok(xy[0]), Ok(xy[1]), Ok(z)]
                }
            };
            for (axis, word) in id.into_iter().enumerate() {
                let field = tr.u(2 + axis as u32);
                let at = e(tr.b.i_add(u, None, first, field))?;
                let ptr = e(tr.b.access_chain(tr.t.sb_u32, None, buf, [z, at]))?;
                ok(tr.b.store(ptr, word?, None, []))?;
            }
            Ok(())
        })
    })
}

fn write_private_probe_value<H: EmissionHook>(tr: &mut T<'_, H>, probe: PrivateProbe) -> R<()> {
    let u = tr.t.u32;
    let buf = tr.dump_buf.unwrap();
    let slot = tr.private_probe_slot.unwrap();
    let first = e(tr.b.load(u, None, slot, None, []))?;
    let invalid = tr.u(u32::MAX);
    let assigned = e(tr.b.i_not_equal(tr.t.bool_, None, first, invalid))?;
    tr.guarded(assigned, &mut |tr| {
        let z = tr.u(0);
        let one = tr.u(1);
        let hits = e(tr.b.access_chain(tr.t.sb_u32, None, buf, [z, first]))?;
        let count = e(tr.b.load(u, None, hits, None, []))?;
        let next = e(tr.b.i_add(u, None, count, one))?;
        ok(tr.b.store(hits, next, None, []))?;
        let word = e(tr.b.i_add(u, None, first, one))?;
        let out = e(tr.b.access_chain(tr.t.sb_u32, None, buf, [z, word]))?;
        let value = if probe.register_word < 256 {
            tr.vreg(probe.register_word)?
        } else {
            tr.sreg(probe.register_word - 256)?
        };
        ok(tr.b.store(out, value, None, []))
    })
}

/// Positions-only vertex dump at a position export (see `Spec::dump`): the
/// four exported registers of each vertex of the selected instances.
fn emit_pos_dump<H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, g: [u32; 3]) -> R<()> {
    let u = tr.t.u32;
    let bt = tr.t.bool_;
    let (Some(buf), Some((vi, ii))) = (tr.dump_buf, tr.vertex_ids) else { return Ok(()) };
    let count = (g[2] & !DUMP_POS).clamp(1, DUMP_DWORDS / 4 / DUMP_POS_VERTICES);
    let first = tr.u(g[0]);
    let v = e(tr.b.i_sub(u, None, vi, first))?;
    let pn = tr.u(DUMP_POS_VERTICES);
    let inside = e(tr.b.u_less_than(bt, None, v, pn))?;
    let inst = tr.u(g[1]);
    let k = e(tr.b.i_sub(u, None, ii, inst))?;
    let cn = tr.u(count);
    let ours = e(tr.b.u_less_than(bt, None, k, cn))?;
    let cond = e(tr.b.logical_and(bt, None, inside, ours))?;
    tr.guarded(cond, &mut |tr| {
        let kp = e(tr.b.i_mul(u, None, k, pn))?;
        let slot = e(tr.b.i_add(u, None, kp, v))?;
        let four = tr.u(4);
        let base = e(tr.b.i_mul(u, None, slot, four))?;
        let z = tr.u(0);
        for c in 0..4u32 {
            let val = tr.vreg(ins.exp_src(c as usize) as u32)?;
            let kk = tr.u(c);
            let i = e(tr.b.i_add(u, None, base, kk))?;
            let p = e(tr.b.access_chain(tr.t.sb_u32, None, buf, [z, i]))?;
            ok(tr.b.store(p, val, None, []))?;
        }
        Ok(())
    })
}

/// Register dump of the invocations of workgroup `g`, or of a range of
/// vertices (see `Spec::dump`).
fn emit_dump<H: EmissionHook>(tr: &mut T<'_, H>, g: [u32; 3]) -> R<()> {
    let u = tr.t.u32;
    let bt = tr.t.bool_;
    let (buf, li, cond) = match (tr.dump_buf, tr.wg_id, tr.local_index, tr.vertex_ids) {
        (Some(buf), Some(wg), Some(li), _) => {
            let mut cond = tr.bool_c(true);
            for (k, gk) in g.iter().enumerate() {
                let c = e(tr.b.composite_extract(u, None, wg, [k as u32]))?;
                let kk = tr.u(*gk);
                let eq = e(tr.b.i_equal(bt, None, c, kk))?;
                cond = e(tr.b.logical_and(bt, None, cond, eq))?;
            }
            (buf, li, cond)
        }
        (Some(buf), _, _, Some((vi, ii))) => {
            let count = g[2].clamp(1, DUMP_DWORDS / DUMP_STRIDE);
            let per = DUMP_DWORDS / DUMP_STRIDE / count;
            let first = tr.u(g[0]);
            let v = e(tr.b.i_sub(u, None, vi, first))?;
            let pn = tr.u(per);
            let inside = e(tr.b.u_less_than(bt, None, v, pn))?;
            let inst = tr.u(g[1]);
            let k = e(tr.b.i_sub(u, None, ii, inst))?;
            let cn = tr.u(count);
            let ours = e(tr.b.u_less_than(bt, None, k, cn))?;
            let cond = e(tr.b.logical_and(bt, None, inside, ours))?;
            let kp = e(tr.b.i_mul(u, None, k, pn))?;
            let slot = e(tr.b.i_add(u, None, kp, v))?;
            (buf, slot, cond)
        }
        _ => return Ok(()),
    };
    tr.guarded(cond, &mut |tr| {
        let stride = tr.u(DUMP_STRIDE);
        let base = e(tr.b.i_mul(u, None, li, stride))?;
        let z = tr.u(0);
        let put = |tr: &mut T<'_, H>, k: u32, v: Word| -> R<()> {
            let kk = tr.u(k);
            let i = e(tr.b.i_add(u, None, base, kk))?;
            let p = e(tr.b.access_chain(tr.t.sb_u32, None, buf, [z, i]))?;
            ok(tr.b.store(p, v, None, []))
        };
        for k in 0..256 {
            let v = tr.vreg(k)?;
            put(tr, k, v)?;
        }
        for k in 0..128 {
            let v = tr.sreg(k)?;
            put(tr, 256 + k, v)?;
        }
        let s = tr.get_scc()?;
        let s = tr.bool_to_u(s)?;
        put(tr, 384, s)?;
        let k385 = tr.u(385);
        let i = e(tr.b.i_add(u, None, base, k385))?;
        let p = e(tr.b.access_chain(tr.t.sb_u32, None, buf, [z, i]))?;
        let n = e(tr.b.load(u, None, p, None, []))?;
        let one = tr.u(1);
        let n1 = e(tr.b.i_add(u, None, n, one))?;
        ok(tr.b.store(p, n1, None, []))
    })
}

fn translate_one<const TABLE_PROBE: bool, const REPLAY: bool, H: EmissionHook>(tr: &mut T<'_, H>, ins: &Inst, observer: &mut Observer<REPLAY, impl FnMut(Visit)>) -> R<()> {
    match ins.enc {
        Enc::Sop2 | Enc::Sop1 | Enc::Sopc | Enc::Sopk | Enc::Sopp => alu::scalar(tr, ins),
        Enc::Vop1 | Enc::Vop2 | Enc::Vopc | Enc::Vop3 | Enc::Vop3p => {
            if tr.strict_pops && let crate::Ext::Sdwa(word) = ins.ext {
                emit::sdwa_fields(ins, word, &mut tr.emission).map_err(|why| format!("{why} at {:#x}", ins.pc))?;
            }
            alu::vector(tr, ins)
        }
        Enc::Smem => mem::smem::<TABLE_PROBE, H>(tr, ins),
        Enc::Vintrp => mem::interp(tr, ins),
        Enc::Mubuf | Enc::Mtbuf => mem::buffer(tr, ins),
        Enc::Mimg => mem::image(tr, ins, observer),
        Enc::Exp => mem::export(tr, ins),
        Enc::Ds => mem::ds(tr, ins),
        // RDNA 2 ISA, section 13.8.1 (FLAT fields): "LDS: 0 = normal, 1 = transfer data between LDS and memory instead of VGPRs and memory". The
        // translation moves the data to and from VGPRs, so the LDS form is a named refusal, never read as the plain access. One bit test per
        // instruction at translation; nothing in the shader.
        Enc::Global | Enc::Flat | Enc::Scratch => {
            let supported = if tr.strict_pops {
                emit::flat_segment(ins, &mut tr.emission).map_err(|why| format!("{why} at {:#x}", ins.pc))?
            } else {
                emit::flat_supported(ins.enc)
            };
            if !supported {
                tr.warn(format!("{:#x}: {} unsupported", ins.pc, ins.name().unwrap_or("flat/scratch")));
                Ok(())
            } else if !tr.emission.evaluate("site.18f14f4b193c.1", u64::from(ins.pc),
                |evaluation| emission_seal::global_lds(evaluation, ins)) {
                tr.warn(format!("{:#x}: {} with the LDS bit (data goes to LDS, not VGPRs) unsupported", ins.pc, ins.name().unwrap_or("global")));
                Ok(())
            } else {
                mem::global(tr, ins)
            }
        }
    }
}

/// A spec as one line of words and back (`to_words`, `from_words`): every field in order, the
/// flags as one mask. The runtime's learned store keeps the exact key spec of each compute
/// pipeline a session made this way, so that its compute step can make all of them again after a
/// driver update or a refused store (2026-11-21: the learned specs, five fields, could not name
/// batched programs' address variants, LOD-statistics variants or every buffer-format mix, and a
/// store the compute step made again left ~330 compute pipelines to first sessions). Both take
/// every field by name: a field added to `Spec` fails to compile here until it is written too.
/// The version token that starts a spec's words (`Spec::to_words`, read by `Spec::from_words`, part of every stored stage's key through its
/// words). `s1` (the words of a build before the spec words were joined: flags up to bit 35, trailing words `o a m g`) is not read: its `g`
/// word was `g<small>.<large>` (the two granule readings of the VGPRS field, `large` twice `small`), and the same text now reads
/// `g<encoded>.<allocated>` (the encoded count and the count rounded up to the allocation granule), so an old word read with the new meaning
/// would give a program an allocation it does not have. `s2`: the flags `stencil_dropped` bit 36, `lane_pad` bit 37 and `pops_interlock`
/// bit 38 and the trailing words `o a m g t p v` in that one order (`partial_tail`, bit 39, was added later: set only by a spec of the partial group word, so a spec without it has the words it always had; covdbs2: `smask_dropped` bit 40, `mrtz_alpha_color0` bit 41, `post_depth_coverage` bit 42, the same way). A word of another token is `None` (a named "can't decode spec" at the
/// store), never read by the other grammar. Bump it whenever a word changes meaning or position.
pub const WORDS_TOKEN: &str = "s2";

/// The name a stored or learned spec whose words start with another version token is counted and skipped under (`words_other_token`): never
/// read with this grammar, never an error of the build, the preload or the boot; the entry is made again under `WORDS_TOKEN`.
pub const OLD_TOKEN_NAME: &str = "spec_words_old_token";

/// The version token of `words` when it has the form of one (`s` and digits, as `WORDS_TOKEN` has) and is not `WORDS_TOKEN`, so the words of
/// another grammar (`s1`) are told from text that is no spec words at all (None). Reads the first word only.
pub fn words_other_token(words: &str) -> Option<&str> {
    let token = words.split_whitespace().next()?;
    let digits = token.strip_prefix('s')?;
    (token != WORDS_TOKEN && !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit())).then_some(token)
}

impl Spec {
    /// The spec with no write-back marks: the written-bit map and every variant of it off. A native engine's stage
    /// translation is of this form by construction (the map is the old core's way of writing GPU results back to guest
    /// memory; the PS5 has none and a native engine needs none), so every native key spec and capture goes through it.
    pub fn clear_marks(&mut self) {
        self.write_marks = false;
        self.marks_untouched = false;
        self.touch_test = false;
        self.mark_twice = false;
        self.touch_twice = false;
        self.part_twice = false;
        self.marks_part = false;
        self.marks_held = false;
    }

    /// Whether the spec has any write-back marks field set (`clear_marks` clears them all).
    pub fn has_marks(&self) -> bool {
        self.write_marks || self.marks_untouched || self.touch_test || self.mark_twice || self.touch_twice || self.part_twice || self.marks_part || self.marks_held
    }

    pub fn to_words(&self) -> String {
        let Spec {
            stage,
            user_sgprs,
            user_base,
            code_base,
            wave64,
            ps_input_addr,
            ps_inputs,
            sample_mode,
            barycentric,
            bary_gs,
            mrt,
            cs_local_size,
            cs_rsrc2,
            resources,
            binding_base,
            probe,
            dump,
            force_dispatcher,
            dispatcher_for_loops,
            dom_nest,
            reg_vars,
            lane_guards,
            mip_views,
            lod_stats,
            lod_lean,
            early_tests,
            early_ok,
            per_lane,
            lane_votes,
            lockstep_off,
            sg_waves,
            sg_appends,
            known_active,
            hw_bounds,
            base_instance_sgpr,
            sgpr_pc,
            addresses,
            batched,
            write_marks,
            marks_untouched,
            touch_test,
            mark_twice,
            touch_twice,
            part_twice,
            dep_loads,
            marks_part,
            marks_held,
            sgpr_ubo,
            gpu_loads,
            gpu_res,
            pt_linear,
            outlier,
            pkrtz_rtz,
            bindless,
            clip_planes,
            out_semantics,
            lane_identity,
            stencil_dropped,
            lane_pad,
            partial_tail,
            vertex_input_limit,
            float_mode,
            vgprs,
            tests_declare,
            pops_interlock,
            smask_dropped,
            mrtz_alpha_color0,
            post_depth_coverage,
            ps_words,
            vs_out,
            ps_out,
            pa_form,
            alpha_fold,
        } = self;
        let flags = [
            *wave64,
            *barycentric,
            *bary_gs,
            *force_dispatcher,
            *dispatcher_for_loops,
            *dom_nest,
            *reg_vars,
            *lane_guards,
            *mip_views,
            *lod_stats,
            *lod_lean,
            *early_tests,
            *early_ok,
            *per_lane,
            *lane_votes,
            *lockstep_off,
            *sg_waves,
            *sg_appends,
            *known_active,
            *hw_bounds,
            *addresses,
            *batched,
            *write_marks,
            *marks_untouched,
            *touch_test,
            *mark_twice,
            *touch_twice,
            *part_twice,
            *dep_loads,
            *marks_part,
            *marks_held,
            *pt_linear,
            *pkrtz_rtz,
            *bindless,
            *clip_planes,
            *lane_identity,
            *stencil_dropped,
            *lane_pad,
            *pops_interlock,
            *partial_tail,
            *smask_dropped,
            *mrtz_alpha_color0,
            *post_depth_coverage,
        ];
        let mask: u64 = flags.iter().enumerate().fold(0, |m, (i, &f)| m | (f as u64) << i);
        let opt = |o: Option<String>| o.unwrap_or_else(|| "-".into());
        let mut w: Vec<String> = vec![
            WORDS_TOKEN.into(),
            match stage {
                Stage::Vertex => "v",
                Stage::Fragment => "f",
                Stage::Compute => "c",
                Stage::MeshGs(MeshOut::Points) => "g0",
                Stage::MeshGs(MeshOut::Lines) => "g1",
                Stage::MeshGs(MeshOut::Triangles) => "g2",
                Stage::TessEval => "t",
            }
            .into(),
            user_sgprs.to_string(),
            user_base.to_string(),
            format!("{code_base:x}"),
            ps_input_addr.to_string(),
            format!("{mask:x}"),
            format!("{},{},{}", cs_local_size[0], cs_local_size[1], cs_local_size[2]),
            cs_rsrc2.to_string(),
            binding_base.to_string(),
            opt(probe.map(|(a, b)| format!("{a},{b}"))),
            opt(dump.map(|(a, b)| format!("{a},{},{},{}", b[0], b[1], b[2]))),
            opt(base_instance_sgpr.map(|v| v.to_string())),
            opt(sgpr_pc.map(|v| v.to_string())),
            sgpr_ubo.to_string(),
            format!("{gpu_loads:x}"),
            format!("{gpu_res:x}"),
            opt(outlier.map(|(a, b)| format!("{a},{b:x}"))),
        ];
        w.push(mrt.iter().map(|m| if m.swz == 0 { format!("{}.{}", m.export_format, m.class) } else { format!("{}.{}.{}", m.export_format, m.class, m.swz) }).collect::<Vec<_>>().join(","));
        w.push(if ps_inputs.is_empty() {
            "-".into()
        } else {
            ps_inputs.iter().map(|i| format!("{}.{}.{}", i.param, i.flat as u8, i.default.map_or("-".into(), |d| d.to_string()))).collect::<Vec<_>>().join(",")
        });
        let dim = |d: ImageDim| match d {
            ImageDim::D1 => 0,
            ImageDim::D2 => 1,
            ImageDim::D3 => 2,
            ImageDim::Cube => 3,
            ImageDim::D1Array => 4,
            ImageDim::D2Array => 5,
            ImageDim::D2Msaa => 6,
            ImageDim::D2MsaaArray => 7,
            ImageDim::CubeArray => 8,
            ImageDim::D3OrD2 => 9,
        };
        let class = |c: NumClass| match c {
            NumClass::Float => 0,
            NumClass::Sint => 1,
            NumClass::Uint => 2,
            NumClass::Any => 3,
        };
        w.push(if resources.is_empty() {
            "-".into()
        } else {
            resources
                .iter()
                .map(|r| match r {
                    ResSpec::Buffer { format, dst_sel } => format!("b{format}.{dst_sel}"),
                    ResSpec::Image { dim: d, class: c, depth } => format!("i{}.{}.{}", dim(*d), class(*c), *depth as u8),
                    ResSpec::Sampler => "s".into(),
                    ResSpec::Global => "g".into(),
                })
                .collect::<Vec<_>>()
                .join(",")
        });
        if !out_semantics.is_empty() {
            w.push(format!("o{}", out_semantics.iter().map(|(p, s)| format!("{p}.{s}")).collect::<Vec<_>>().join(",")));
        }
        if let Some(n) = vertex_input_limit {
            w.push(format!("a{n}"));
        }
        if let Some(fm) = float_mode {
            w.push(format!("m{:x}", fm.word()));
        }
        if let Some(a) = vgprs {
            if a.shared == 0 {
                w.push(format!("g{}.{}", a.encoded, a.allocated));
            } else {
                w.push(format!("g{}.{}.{}", a.encoded, a.allocated, a.shared));
            }
        }
        if let Some(c) = tests_declare.code() {
            w.push(format!("t{c}"));
        }
        if !ps_words.is_default() {
            let cyl = if ps_words.cyl_wrap.iter().all(|&m| m == 0) { "-".to_string() } else { ps_words.cyl_wrap.iter().map(|m| format!("{m:x}")).collect() };
            // The first digit is the flags: bit 0 POS_FLOAT_ULC, bit 1 FRONT_FACE_ALL_BITS, bit 2 the pixel-centre position of a per-sample stage (a word of an earlier form has 0 to 3).
            let flags = ps_words.pos_ulc as u8 | (ps_words.front_all_bits as u8) << 1 | (ps_words.pos_center as u8) << 2;
            // A third field only for a passthrough interpolant (one hex digit each) and a fourth only for a point sprite one (four hex digits each):
            // a word of an earlier form reads back as it was.
            let pass: String = if ps_words.passthrough.iter().all(|&m| m == 0) { "-".into() } else { ps_words.passthrough.iter().map(|m| format!("{m:x}")).collect() };
            let sprite: String = if ps_words.sprite.iter().all(|&m| m == 0) { "-".into() } else { ps_words.sprite.iter().map(|m| format!("{m:04x}")).collect() };
            if !ps_words.fp16.iter().all(|&m| m == 0) {
                // A fifth field only for a 16-bit interpolant (two hex digits each).
                let fp16: String = ps_words.fp16.iter().map(|m| format!("{m:02x}")).collect();
                w.push(format!("p{flags}.{cyl}.{pass}.{sprite}.{fp16}"));
            } else if sprite != "-" {
                w.push(format!("p{flags}.{cyl}.{pass}.{sprite}"));
            } else if pass != "-" {
                w.push(format!("p{flags}.{cyl}.{pass}"));
            } else {
                w.push(format!("p{flags}.{cyl}"));
            }
        }
        // One token only for a stage that meets samples (the key of a one-sample stage is as it was): `r1` Multi, `r2` PerSample.
        match sample_mode {
            SampleMode::Single => {}
            SampleMode::Multi => w.push("r1".into()),
            SampleMode::PerSample => w.push("r2".into()),
        }
        if let Some(v) = vs_out {
            w.push(format!("v{v:x}"));
        }
        w.extend(ps_out.words());
        // The rasterizer-state forms (`PaForm`): one token only for a form that is not the default, so the stored form's words are as they were.
        if *pa_form != PaForm::default() {
            w.push(format!("j{:x}", pa_form.bits()));
        }
        if let Some(fold) = alpha_fold {
            w.push(fold.words());
        }
        w.join(" ")
    }

    pub fn from_words(line: &str) -> Option<Spec> {
        let mut t = line.split_whitespace();
        if t.next()? != WORDS_TOKEN {
            return None;
        }
        let stage = match t.next()? {
            "v" => Stage::Vertex,
            "f" => Stage::Fragment,
            "c" => Stage::Compute,
            "g0" => Stage::MeshGs(MeshOut::Points),
            "g1" => Stage::MeshGs(MeshOut::Lines),
            "g2" => Stage::MeshGs(MeshOut::Triangles),
            "t" => Stage::TessEval,
            _ => return None,
        };
        let user_sgprs: u16 = t.next()?.parse().ok()?;
        let user_base: u16 = t.next()?.parse().ok()?;
        let code_base = u64::from_str_radix(t.next()?, 16).ok()?;
        let ps_input_addr: u32 = t.next()?.parse().ok()?;
        let mask = u64::from_str_radix(t.next()?, 16).ok()?;
        let f = |i: u32| mask >> i & 1 == 1;
        let ls: Vec<u32> = t.next()?.split(',').map(|v| v.parse().ok()).collect::<Option<Vec<u32>>>()?;
        if ls.len() != 3 {
            return None;
        }
        let cs_rsrc2: u32 = t.next()?.parse().ok()?;
        let binding_base: u32 = t.next()?.parse().ok()?;
        let opt = |w: &str| if w == "-" { None } else { Some(w.to_string()) };
        let nums = |w: &str| w.split(',').map(|v| v.parse::<u32>().ok()).collect::<Option<Vec<u32>>>();
        let probe = match opt(t.next()?) {
            None => None,
            Some(v) => {
                let n = nums(&v)?;
                if n.len() != 2 {
                    return None;
                }
                Some((n[0], n[1]))
            }
        };
        let dump = match opt(t.next()?) {
            None => None,
            Some(v) => {
                let n = nums(&v)?;
                if n.len() != 4 {
                    return None;
                }
                Some((n[0], [n[1], n[2], n[3]]))
            }
        };
        let base_instance_sgpr = match opt(t.next()?) {
            None => None,
            Some(v) => Some(v.parse::<u16>().ok()?),
        };
        let sgpr_pc = match opt(t.next()?) {
            None => None,
            Some(v) => Some(v.parse::<u32>().ok()?),
        };
        let sgpr_ubo: u8 = t.next()?.parse().ok()?;
        let gpu_loads = u64::from_str_radix(t.next()?, 16).ok()?;
        let gpu_res = u64::from_str_radix(t.next()?, 16).ok()?;
        let outlier = match opt(t.next()?) {
            None => None,
            Some(v) => {
                let (a, b) = v.split_once(',')?;
                Some((a.parse::<u32>().ok()?, u64::from_str_radix(b, 16).ok()?))
            }
        };
        let mrt_w: Vec<&str> = t.next()?.split(',').collect();
        if mrt_w.len() != 8 {
            return None;
        }
        let mut mrt = [MrtSpec::default(); 8];
        for (m, w) in mrt.iter_mut().zip(mrt_w) {
            let mut f = w.split('.');
            let (a, b) = (f.next()?, f.next()?);
            let swz = match f.next() {
                Some(z) => z.parse().ok()?,
                None => 0,
            };
            *m = MrtSpec { export_format: a.parse().ok()?, class: b.parse().ok()?, swz };
        }
        let ps_w = t.next()?;
        let ps_inputs = if ps_w == "-" {
            Vec::new()
        } else {
            ps_w.split(',')
                .map(|w| {
                    let mut p = w.split('.');
                    let param: u8 = p.next()?.parse().ok()?;
                    let flat = p.next()? == "1";
                    let d = p.next()?;
                    let default = if d == "-" { None } else { Some(d.parse::<u8>().ok()?) };
                    Some(PsInput { param, flat, default })
                })
                .collect::<Option<Vec<_>>>()?
        };
        let res_w = t.next()?;
        let dim = |v: u32| {
            Some(match v {
                0 => ImageDim::D1,
                1 => ImageDim::D2,
                2 => ImageDim::D3,
                3 => ImageDim::Cube,
                4 => ImageDim::D1Array,
                5 => ImageDim::D2Array,
                6 => ImageDim::D2Msaa,
                7 => ImageDim::D2MsaaArray,
                8 => ImageDim::CubeArray,
                9 => ImageDim::D3OrD2,
                _ => return None,
            })
        };
        let class = |v: u32| {
            Some(match v {
                0 => NumClass::Float,
                1 => NumClass::Sint,
                2 => NumClass::Uint,
                3 => NumClass::Any,
                _ => return None,
            })
        };
        let resources = if res_w == "-" {
            Vec::new()
        } else {
            res_w
                .split(',')
                .map(|w| {
                    if w == "s" {
                        return Some(ResSpec::Sampler);
                    }
                    if w == "g" {
                        return Some(ResSpec::Global);
                    }
                    if let Some(b) = w.strip_prefix('b') {
                        let (a, d) = b.split_once('.')?;
                        return Some(ResSpec::Buffer { format: a.parse().ok()?, dst_sel: d.parse().ok()? });
                    }
                    let i = w.strip_prefix('i')?;
                    let n = i.split('.').map(|v| v.parse::<u32>().ok()).collect::<Option<Vec<u32>>>()?;
                    if n.len() != 3 {
                        return None;
                    }
                    Some(ResSpec::Image { dim: dim(n[0])?, class: class(n[1])?, depth: n[2] == 1 })
                })
                .collect::<Option<Vec<_>>>()?
        };
        let mut out_semantics = Vec::new();
        let mut rest = t.next();
        if let Some(list) = rest.and_then(|w| w.strip_prefix('o')) {
            out_semantics = list
                .split(',')
                .map(|w| {
                    let (p, s) = w.split_once('.')?;
                    Some((p.parse().ok()?, s.parse().ok()?))
                })
                .collect::<Option<Vec<(u8, u8)>>>()?;
            rest = t.next();
        }
        let mut vertex_input_limit = None;
        if let Some(n) = rest.and_then(|w| w.strip_prefix('a')) {
            vertex_input_limit = Some(n.parse::<u32>().ok()?);
            rest = t.next();
        }
        let mut float_mode = None;
        if let Some(w) = rest.and_then(|w| w.strip_prefix('m')) {
            float_mode = Some(floatmode::FloatMode::from_word(u32::from_str_radix(w, 16).ok()?)?);
            rest = t.next();
        }
        let mut vgprs = None;
        if let Some(w) = rest.and_then(|w| w.strip_prefix('g')) {
            let mut parts = w.split('.');
            let (encoded, allocated) = (parts.next()?, parts.next()?);
            // The third part is the wave-shared count, written only when nonzero (`Allocation::shared`).
            let shared = match parts.next() {
                None => 0,
                Some(n) => n.parse::<u32>().ok().filter(|&n| (1..=15).contains(&n))?,
            };
            if parts.next().is_some() {
                return None;
            }
            let a = crate::vgprs::Allocation { encoded: encoded.parse().ok()?, allocated: allocated.parse().ok()?, shared };
            // The allocation holds at least the encoded count (`Allocation::of_field` rounds up).
            if a.allocated < a.encoded {
                return None;
            }
            vgprs = Some(a);
            rest = t.next();
        }
        let mut tests_declare = TestsDeclare::Nothing;
        if let Some(w) = rest.and_then(|w| w.strip_prefix('t')) {
            tests_declare = TestsDeclare::of_code(w.parse().ok()?)?;
            rest = t.next();
        }
        let mut ps_words = PsWords::default();
        if let Some(w) = rest.and_then(|w| w.strip_prefix('p')) {
            let (ulc, rest_fields) = w.split_once('.')?;
            let mut fields = rest_fields.split('.');
            let (cyl, pass, sprite, fp16) = (fields.next()?, fields.next(), fields.next(), fields.next());
            if fields.next().is_some() {
                return None;
            }
            let flags = match ulc {
                "0" => 0,
                "1" => 1,
                "2" => 2,
                "3" => 3,
                "4" => 4,
                "5" => 5,
                "6" => 6,
                "7" => 7,
                _ => return None,
            };
            ps_words.pos_ulc = flags & 1 != 0;
            ps_words.front_all_bits = flags & 2 != 0;
            ps_words.pos_center = flags & 4 != 0;
            if cyl != "-" {
                ps_words.cyl_wrap = cyl.chars().map(|c| c.to_digit(16).map(|d| d as u8)).collect::<Option<Vec<u8>>>()?;
            }
            if let Some(pass) = pass.filter(|&p| p != "-") {
                ps_words.passthrough = pass.chars().map(|c| c.to_digit(16).filter(|&d| d <= 2).map(|d| d as u8)).collect::<Option<Vec<u8>>>()?;
            }
            if let Some(fp16) = fp16 {
                let digits: Vec<char> = fp16.chars().collect();
                if digits.len() % 2 != 0 {
                    return None;
                }
                ps_words.fp16 = digits.chunks(2).map(|c| u8::from_str_radix(&c.iter().collect::<String>(), 16).ok()).collect::<Option<Vec<u8>>>()?;
            }
            if let Some(sprite) = sprite.filter(|&p| p != "-") {
                let digits: Vec<char> = sprite.chars().collect();
                if digits.len() % 4 != 0 {
                    return None;
                }
                ps_words.sprite = digits.chunks(4).map(|c| u16::from_str_radix(&c.iter().collect::<String>(), 16).ok()).collect::<Option<Vec<u16>>>()?;
            }
            // Only a form that is not the default has words of its own.
            if ps_words.is_default() {
                return None;
            }
            rest = t.next();
        }
        let mut sample_mode = SampleMode::Single;
        match rest {
            Some("r1") => {
                sample_mode = SampleMode::Multi;
                rest = t.next();
            }
            Some("r2") => {
                sample_mode = SampleMode::PerSample;
                rest = t.next();
            }
            _ => {}
        }
        let mut vs_out = None;
        if let Some(w) = rest.and_then(|w| w.strip_prefix('v')) {
            vs_out = Some(u32::from_str_radix(w, 16).ok()?);
            rest = t.next();
        }
        let mut ps_out = psout::PsOut::default();
        // The output-form words (`qa`, `qb`) come first, then the rasterizer-state word (`j`).
        while let Some(w) = rest {
            let Some(read) = ps_out.read(w) else { break };
            read.ok()?;
            rest = t.next();
        }
        let mut pa_form = PaForm::default();
        if let Some(w) = rest.and_then(|w| w.strip_prefix('j')) {
            pa_form = PaForm::from_bits(u32::from_str_radix(w, 16).ok()?)?;
            if pa_form == PaForm::default() {
                return None;
            }
            rest = t.next();
        }
        let mut alpha_fold = None;
        if let Some(w) = rest.filter(|w| w.starts_with('x')) {
            alpha_fold = Some(AlphaFolds::from_words(w)?);
            rest = t.next();
        }
        if rest.is_some() {
            return None;
        }
        Some(Spec {
            stage,
            user_sgprs,
            user_base,
            code_base,
            wave64: f(0),
            ps_input_addr,
            ps_inputs,
            sample_mode,
            barycentric: f(1),
            bary_gs: f(2),
            mrt,
            cs_local_size: [ls[0], ls[1], ls[2]],
            cs_rsrc2,
            resources,
            binding_base,
            probe,
            dump,
            force_dispatcher: f(3),
            dispatcher_for_loops: f(4),
            dom_nest: f(5),
            reg_vars: f(6),
            lane_guards: f(7),
            mip_views: f(8),
            lod_stats: f(9),
            lod_lean: f(10),
            early_tests: f(11),
            early_ok: f(12),
            per_lane: f(13),
            lane_votes: f(14),
            lockstep_off: f(15),
            sg_waves: f(16),
            sg_appends: f(17),
            known_active: f(18),
            hw_bounds: f(19),
            base_instance_sgpr,
            sgpr_pc,
            addresses: f(20),
            batched: f(21),
            write_marks: f(22),
            marks_untouched: f(23),
            touch_test: f(24),
            mark_twice: f(25),
            touch_twice: f(26),
            part_twice: f(27),
            dep_loads: f(28),
            marks_part: f(29),
            marks_held: f(30),
            sgpr_ubo,
            gpu_loads,
            gpu_res,
            pt_linear: f(31),
            outlier,
            pkrtz_rtz: f(32),
            bindless: f(33),
            clip_planes: f(34),
            out_semantics,
            lane_identity: f(35),
            stencil_dropped: f(36),
            lane_pad: f(37),
            partial_tail: f(39),
            vertex_input_limit,
            float_mode,
            vgprs,
            tests_declare,
            pops_interlock: f(38),
            smask_dropped: f(40),
            mrtz_alpha_color0: f(41),
            post_depth_coverage: f(42),
            ps_words,
            vs_out,
            ps_out,
            pa_form,
            alpha_fold,
        })
    }
}

#[cfg(test)]
mod pa_form_tests;

#[cfg(test)]
mod pad_tests;
#[cfg(test)]
mod partial_tail_tests;

#[cfg(test)]
mod spec_bits_tests;
#[cfg(test)]
mod psout_tests;

#[cfg(test)]
mod spish_tests;

#[cfg(test)]
mod msaa_store_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// `mrt_locations`: no split slot keeps slot n at Location n; a split slot takes three consecutive Locations and the
    /// exported slots after it follow; an unexported slot has none.
    #[test]
    fn mrt_locations_are_slot_order_with_three_for_a_split_slot() {
        let typed = MrtSpec { export_format: 4, class: 0, swz: 0 };
        let split = MrtSpec { export_format: 9, class: MRT_SPLIT, swz: 0 };
        let mut mrt = [typed; 8];
        assert_eq!(mrt_locations(&mrt, 0b1011), [0, 1, 2, 3, 4, 5, 6, 7]);
        mrt[1] = split;
        assert_eq!(mrt_locations(&mrt, 0b1011), [0, 1, u32::MAX, 4, u32::MAX, u32::MAX, u32::MAX, u32::MAX]);
        assert_eq!(mrt_location_count(&mrt, 0b1011), 5);
        // A split slot that the program does not export changes nothing.
        assert_eq!(mrt_locations(&mrt, 0b1001), [0, 1, 2, 3, 4, 5, 6, 7]);
        assert!(mrt_untyped(9) && !mrt_untyped(4));
    }

    /// `mrt_fit`: a stage that fits keeps every class; one over the limit loses the signed class of its highest multi-class slot
    /// first, then the next, then the unsigned class; typed and single-class slots are never touched.
    #[test]
    fn mrt_fit_drops_signed_then_unsigned_until_the_form_fits() {
        let typed = MrtSpec { export_format: 4, class: 0, swz: 0 };
        let split = MrtSpec { export_format: 1, class: MRT_SPLIT, swz: 0 };
        let uint = MrtSpec { export_format: 1, class: 2, swz: 0 };
        // The shape of a decal pass: two untyped slots the code does not type, two unsigned, two typed: 3+1+3+1+1+1 = 10.
        let mrt = [split, uint, split, uint, typed, typed, MrtSpec::default(), MrtSpec::default()];
        let exported = 0b11_1111;
        assert_eq!(mrt_location_count(&mrt, exported), 10);
        let mut fit = mrt;
        mrt_fit(&mut fit, exported, 8);
        // Dropping the signed class of slot 2 (9) and of slot 0 (8) makes it fit; slot 0 and 2 are float or unsigned.
        assert_eq!(mrt_location_count(&fit, exported), 8);
        assert_eq!((fit[0].class, fit[2].class), (MRT_FLOAT_UINT, MRT_FLOAT_UINT));
        assert_eq!([fit[1], fit[3], fit[4], fit[5]], [mrt[1], mrt[3], mrt[4], mrt[5]]);
        // One Location short only: the highest slot loses its signed class and the lower one keeps all three.
        let mut fit = mrt;
        mrt_fit(&mut fit, exported, 9);
        assert_eq!((fit[0].class, fit[2].class), (MRT_SPLIT, MRT_FLOAT_UINT));
        // A form that fits is untouched.
        let mut same = mrt;
        mrt_fit(&mut same, exported, 10);
        assert_eq!(same, mrt);
        // Signed and unsigned only: the signed one goes first and leaves the unsigned class alone; then nothing is left to drop
        // from a slot with one class, so the form stays over the limit (the draw's `mrt_untyped_over_locations`).
        let ints = MrtSpec { export_format: 9, class: MRT_INTS, swz: 0 };
        let mut many = [ints; 8];
        mrt_fit(&mut many, 0xff, 8);
        assert!(many.iter().all(|m| m.class == 2) && mrt_location_count(&many, 0xff) == 8);
        let mut tiny = [ints; 8];
        mrt_fit(&mut tiny, 0xff, 4);
        assert_eq!(mrt_location_count(&tiny, 0xff), 8);
        // Float or signed loses the signed class and keeps the float.
        let fs = MrtSpec { export_format: 2, class: MRT_FLOAT_SINT, swz: 0 };
        let mut one = [fs, fs, typed, typed, typed, typed, typed, typed];
        mrt_fit(&mut one, 0xff, 9);
        assert_eq!((one[0].class, one[1].class), (MRT_FLOAT_SINT, 0));
        mrt_fit(&mut one, 0xff, 8);
        assert_eq!((one[0].class, one[1].class), (0, 0));
    }

    /// `Spec::to_words` and `from_words`: every field away from its default comes back.
    #[test]
    fn spec_words_round_trip() {
        let mut s = cs_spec([16, 4, 2]);
        let mut flip = 0u32;
        let mut b = || {
            flip += 1;
            flip % 3 != 0
        };
        s.stage = Stage::Compute;
        s.user_sgprs = 12;
        s.user_base = 3;
        s.code_base = 0x10_0889_a200;
        s.wave64 = b();
        s.ps_input_addr = 0x7f;
        s.ps_inputs = vec![PsInput { param: 3, flat: true, default: None }, PsInput { param: 7, flat: false, default: Some(2) }];
        s.barycentric = b();
        s.bary_gs = b();
        s.mrt[0] = MrtSpec { export_format: 4, class: 2, swz: 0 };
        s.mrt[7] = MrtSpec { export_format: 9, class: 1, swz: 0 };
        s.cs_rsrc2 = 0x8984;
        s.resources = vec![
            ResSpec::Buffer { format: 20, dst_sel: 4 },
            ResSpec::Image { dim: ImageDim::D2Array, class: NumClass::Uint, depth: true },
            ResSpec::Image { dim: ImageDim::D3OrD2, class: NumClass::Sint, depth: false },
            ResSpec::Sampler,
            ResSpec::Global,
        ];
        s.binding_base = 5;
        s.probe = Some((3, 9));
        s.dump = Some((1, [2, 3, 4]));
        s.force_dispatcher = b();
        s.dispatcher_for_loops = b();
        s.dom_nest = b();
        s.reg_vars = b();
        s.lane_guards = b();
        s.mip_views = b();
        s.lod_stats = b();
        s.lod_lean = b();
        s.early_tests = b();
        s.early_ok = b();
        s.per_lane = b();
        s.lane_votes = b();
        s.lockstep_off = b();
        s.sg_waves = b();
        s.sg_appends = b();
        s.known_active = b();
        s.hw_bounds = b();
        s.base_instance_sgpr = Some(6);
        s.sgpr_pc = Some(0x140);
        s.addresses = b();
        s.batched = b();
        s.write_marks = b();
        s.marks_untouched = b();
        s.touch_test = b();
        s.mark_twice = b();
        s.touch_twice = b();
        s.part_twice = b();
        s.dep_loads = b();
        s.marks_part = b();
        s.marks_held = b();
        s.sgpr_ubo = 7;
        s.gpu_loads = 0xdead_beef_0000_1234;
        s.gpu_res = 0x55;
        s.pt_linear = b();
        s.outlier = Some((11, 0xabc));
        s.pkrtz_rtz = true;
        s.lane_identity = b();
        s.lane_pad = b();
        s.bindless = true;
        s.out_semantics = vec![(1, 4), (2, 9)];
        s.vertex_input_limit = Some(32);
        let w = s.to_words();
        assert_eq!(Spec::from_words(&w).as_ref(), Some(&s), "{w}");
        // The device's vertex input limit is a word of its own only when set (a stage whose attributes all fit has the words it always had).
        let mut unlimited = s.clone();
        unlimited.vertex_input_limit = None;
        assert!(w.ends_with(" a32") && !unlimited.to_words().contains(" a32"));
        assert_eq!(Spec::from_words(&unlimited.to_words()).as_ref(), Some(&unlimited));
        // The flag is part of the words and the hash, and a spec without it is the words it always had.
        let mut off = s.clone();
        off.bindless = false;
        assert_ne!(off.to_words(), w);
        let hash = |s: &Spec| {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut h);
            h.finish()
        };
        assert_ne!(hash(&off), hash(&s));
        // The defaults too, and every flag on in turn (the mask's bits stay apart).
        let d = cs_spec([8, 8, 1]);
        assert_eq!(Spec::from_words(&d.to_words()).as_ref(), Some(&d));
        assert!(Spec::from_words("s2 c 2").is_none());
        assert!(Spec::from_words(&format!("{w} extra")).is_none());
    }

    /// The bindless table's shape: every binding is named once, in the order the layout lists them, with the sizes
    /// the layout is made with; the image arrays are one per (dimension, class).
    #[test]
    fn bindless_bindings_are_distinct_and_sized() {
        let mut seen = std::collections::BTreeSet::new();
        assert!(seen.insert(BINDLESS_SAMPLERS));
        let dims = [ImageDim::D2, ImageDim::D2Array, ImageDim::D3, ImageDim::Cube, ImageDim::CubeArray, ImageDim::D2Msaa, ImageDim::D2MsaaArray];
        for dim in dims {
            for class in [NumClass::Float, NumClass::Sint, NumClass::Uint] {
                let (sampled, storage) = (bindless_sampled_binding(bindless_dim(dim), class), bindless_storage_binding(bindless_dim(dim), class));
                assert!(seen.insert(sampled) && seen.insert(storage), "{dim:?} {class:?}");
                assert_eq!(bindless_binding_shape(sampled).map(|s| s.1), Some(1));
                assert_eq!(bindless_binding_shape(storage).map(|s| s.1), Some(2));
            }
        }
        // The last array kind is the texel buffers (`BINDLESS_DIM_TEXEL`): a sampled and a storage array per class.
        for class in [NumClass::Float, NumClass::Sint, NumClass::Uint] {
            let (sampled, storage) = (bindless_sampled_binding(BINDLESS_DIM_TEXEL, class), bindless_storage_binding(BINDLESS_DIM_TEXEL, class));
            assert!(seen.insert(sampled) && seen.insert(storage), "texel buffers {class:?}");
            assert_eq!(bindless_binding_shape(sampled).map(|s| s.1), Some(1));
            assert_eq!(bindless_binding_shape(storage).map(|s| s.1), Some(2));
        }
        assert_eq!(BINDLESS_DIM_TEXEL + 1, BINDLESS_DIMS);
        assert_eq!(seen.len() as u32, BINDLESS_BINDINGS);
        assert_eq!(seen.iter().copied().collect::<Vec<_>>(), (0..BINDLESS_BINDINGS).collect::<Vec<_>>());
        assert_eq!(bindless_binding_shape(BINDLESS_BINDINGS), None);
        assert_eq!(bindless_binding_shape(BINDLESS_SAMPLERS), Some((BINDLESS_SAMPLER_SLOTS, 0)));
        assert_eq!(bindless_binding_shape(bindless_sampled_binding(0, NumClass::Float)), Some((BINDLESS_SLOTS_2D_FLOAT, 1)));
        // 1D and 2D images are 2D views, a D3OrD2 resource's main variable is the 3D kind.
        assert_eq!((bindless_dim(ImageDim::D1), bindless_dim(ImageDim::D3OrD2)), (bindless_dim(ImageDim::D2), bindless_dim(ImageDim::D3)));
    }

    /// V_MED3_F32 with the fog's operands, med3(71.0, v0, 0) (assembled here: VOP3 0x157, a
    /// literal, v0, the inline 0): translated with the hardware's NaN rule, bit tests and a
    /// select, no `OpIsNan`. `RDNA_GS_DUMP=<dir>` writes the module there for spirv-val.
    #[test]
    fn med3_takes_the_hardware_nan_rule() {
        let words = [0xd557_0000, 0x0202_00ff, 0x428e_0000, 0xbf81_0000];
        let code = crate::decode_program(&words).unwrap();
        let spec = cs_spec([64, 1, 1]);
        let plan = crate::analysis::analyze(&code, 0, 0);
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        let mut ops = Vec::new();
        let mut i = 5;
        while i < out.spirv.len() {
            ops.push(out.spirv[i] & 0xFFFF);
            i += ((out.spirv[i] >> 16) as usize).max(1);
        }
        let count = |op: u32| ops.iter().filter(|&&o| o == op).count();
        assert_eq!(count(156), 0, "OpIsNan");
        assert!(count(172) >= 3, "OpUGreaterThan: the three NaN tests");
        assert!(count(169) >= 1, "OpSelect");
        if let Some(dir) = std::env::var_os("RDNA_GS_DUMP") {
            let dir = std::path::PathBuf::from(dir);
            std::fs::write(dir.join("med3.spv"), out.spirv.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).expect("written");
        }
    }

    /// `v_cvt_pkrtz_f16_f32 v0, v1, v2` (assembled here: VOP3 0x12f) with `Spec::pkrtz_rtz`: the
    /// unpacked halves compared with the inputs' bits and stepped back (an `OpISub`, the
    /// compares); without it the plain pack, as before.
    #[test]
    fn pkrtz_translation_follows_the_switch() {
        let words = [0xd52f_0000, 0x0002_0501, 0xbf81_0000];
        let code = crate::decode_program(&words).unwrap();
        let count = |rtz: bool| {
            let mut spec = cs_spec([64, 1, 1]);
            spec.pkrtz_rtz = rtz;
            let plan = crate::analysis::analyze(&code, 0, 0);
            let out = translate(&code, &plan, &spec).unwrap();
            assert!(out.warnings.is_empty(), "{:?}", out.warnings);
            let mut ops = Vec::new();
            let mut i = 5;
            while i < out.spirv.len() {
                ops.push(out.spirv[i] & 0xFFFF);
                i += ((out.spirv[i] >> 16) as usize).max(1);
            }
            let c = |op: u32| ops.iter().filter(|&&o| o == op).count();
            (c(130), c(172), c(156))
        };
        let (sub_on, gt_on, isnan_on) = count(true);
        let (sub_off, gt_off, _) = count(false);
        assert_eq!(sub_on, 1, "OpISub");
        assert_eq!(sub_off, 0);
        assert!(gt_on >= gt_off + 4, "OpUGreaterThan: two magnitude compares and two NaN tests");
        assert_eq!(isnan_on, 0, "OpIsNan");
        let (mut a, mut b) = (cs_spec([64, 1, 1]), cs_spec([64, 1, 1]));
        a.pkrtz_rtz = true;
        b.pkrtz_rtz = false;
        assert_ne!(a, b);
        assert_ne!(a.to_words(), b.to_words());
        use std::hash::{Hash, Hasher};
        let h = |s: &Spec| {
            let mut x = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut x);
            x.finish()
        };
        assert_ne!(h(&a), h(&b));
    }

    /// The fixed layout (`Spec::bindless`): the SGPR data is no binding of a set (its row has no binding number), it is read through
    /// the device address in the push constants (a PhysicalStorageBuffer pointer); the plain form still has its set-1 binding.
    /// A buffer read through a descriptor of the old per-program set has no place in the fixed layout: refused by name.
    #[test]
    fn the_fixed_layout_reads_the_sgpr_data_by_address_and_refuses_a_descriptor_buffer() {
        let code = crate::decode_program(&[0xBF81_0000]).unwrap();
        let plan = crate::analysis::analyze(&code, 4, 0);
        let mut fixed = cs_spec([64, 1, 1]);
        fixed.bindless = true;
        let out = translate(&code, &plan, &fixed).unwrap();
        let sgpr = out.bindings.iter().find(|b| b.kind == BindingKind::SgprData).expect("the SGPR data row");
        assert_eq!(sgpr.binding, u32::MAX);
        assert!(out.bindings.iter().all(|b| b.binding == u32::MAX || bindless_binding_shape(b.binding).is_some() || !matches!(b.kind, BindingKind::SgprData)));
        let has_pointer = |spirv: &[u32]| {
            let mut i = 5;
            while i < spirv.len() {
                // OpTypePointer (32) of the storage class PhysicalStorageBuffer (5349).
                if spirv[i] & 0xFFFF == 32 && spirv[i + 2] == 5349 {
                    return true;
                }
                i += ((spirv[i] >> 16) as usize).max(1);
            }
            false
        };
        assert!(has_pointer(&out.spirv));
        let plain = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
        assert!(!has_pointer(&plain.spirv));
        assert_ne!(plain.bindings.iter().find(|b| b.kind == BindingKind::SgprData).unwrap().binding, u32::MAX);
        // A buffer with no device address form (`Spec::addresses` off) is a descriptor of the program's own set.
        let mut with_buffer = plan.clone();
        with_buffer.resources.push(crate::analysis::Resource { kind: ResKind::Buffer, dwords: Vec::new(), written: false, read: true, formatted: false, atomic: false, table: None, extent: None, proven_extent: None, proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false });
        let refused = translate(&code, &with_buffer, &fixed).err().expect("refused");
        assert_eq!(refused, "layout_fixed_unsupported:buffer_descriptor");
    }

    /// A storage image whose code selects the mip level of its stores (`image_store_mip`) in the fixed layout (`Spec::bindless`): no
    /// binding of the program's own set, the views are elements of the table's storage array and the mip block of the SGPR data
    /// (after the table block, `MIP_VIEWS` dwords for each written image) holds their indices. The block ends with it, so a stage's
    /// clip or presence word sits after one layout.
    #[test]
    fn a_mip_selecting_storage_image_in_the_fixed_layout_reads_its_levels_from_the_mip_block() {
        use crate::tables::MIMG;
        let op = |n: &str| MIMG.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        // image_store_mip v[4:7], v[0:2], s[0:7] dmask 0xf dim 2D; s_endpgm.
        let words = [(0x3C << 26) | (op("image_store_mip") << 18) | (0xF << 8) | (1 << 3), 4 << 8, 0xBF81_0000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let written: Vec<usize> = plan.resources.iter().enumerate().filter(|(_, r)| r.kind == ResKind::Image && r.written).map(|(i, _)| i).collect();
        assert_eq!(written.len(), 1, "{:?}", plan.resources);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 8;
        spec.mip_views = true;
        spec.bindless = true;
        spec.resources = plan.resources.iter().map(|r| if r.kind == ResKind::Image { ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false } } else { ResSpec::Global }).collect();
        let out = translate(&code, &plan, &spec).expect("the fixed layout takes a mip-selecting storage image");
        let mips = out.bindings.iter().find(|b| matches!(b.kind, BindingKind::StorageImageMips(_))).expect("the per-level storage binding");
        assert_eq!(mips.binding, bindless_storage_binding(bindless_dim(ImageDim::D2), NumClass::Float));
        // The mip block follows the table block and ends the block: one row of MIP_VIEWS dwords for the one written image.
        assert_eq!(mip_block_offset(&plan), table_block_offset(&plan) + IMAGE_TABLE_LEN * 0);
        assert_eq!(mip_block_dwords(&plan), MIP_VIEWS);
        assert_eq!(sgpr_data_dwords_bindless(&plan), mip_block_offset(&plan) + MIP_VIEWS);
        assert_eq!(mip_slot(&plan, written[0]), 0);
        assert_eq!(presence_info_offset(&plan, true), sgpr_data_dwords_bindless(&plan));
        // The plain form keeps the per-program set's array of views.
        let mut plain = spec.clone();
        plain.bindless = false;
        let out = translate(&code, &plan, &plain).unwrap();
        assert!(out.bindings.iter().any(|b| matches!(b.kind, BindingKind::StorageImageMips(_))));
    }

    /// image_atomic_umax on a storage image: the image is declared R32ui (OpImageTexelPointer needs it) and the atomic is an
    /// OpAtomicUMax on the texel pointer; a float-class image is refused by name, and the other storage images keep Unknown.
    #[test]
    fn an_image_atomic_is_an_atomic_on_a_texel_pointer_of_a_r32ui_image() {
        use crate::tables::MIMG;
        let op = |n: &str| MIMG.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        // image_atomic_umax v13, v[0:1], s[0:7] dmask 1 dim 2D glc; s_endpgm.
        let words = [(0x3C << 26) | (op("image_atomic_umax") << 18) | (1 << 13) | (1 << 8) | (1 << 3), 13 << 8, 0xBF81_0000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        assert!(plan.resources.iter().any(|r| r.kind == ResKind::Image && r.written && r.atomic), "{:?}", plan.resources);
        let facts = mimg_facts(&code, &plan);
        assert_eq!(facts.values().next().unwrap().atomic, Some(NumClass::Uint));
        let spec_of = |class| {
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 8;
            spec.resources = plan.resources.iter().map(|r| if r.kind == ResKind::Image { ResSpec::Image { dim: ImageDim::D2, class, depth: false } } else { ResSpec::Global }).collect();
            spec
        };
        let out = translate(&code, &plan, &spec_of(NumClass::Uint)).expect("a uint storage image takes atomics");
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        // OpImageTexelPointer (60), OpAtomicUMax (239), OpTypeImage ... R32ui (format 33) in the module.
        let ops: Vec<u32> = {
            let mut v = Vec::new();
            let mut at = 5;
            while at < out.spirv.len() {
                v.push(out.spirv[at] & 0xFFFF);
                at += (out.spirv[at] >> 16).max(1) as usize;
            }
            v
        };
        assert!(ops.contains(&60) && ops.contains(&239), "{ops:?}");
        assert!(translate(&code, &plan, &spec_of(NumClass::Float)).is_err());
    }

    /// s_trap with no trap handler (compute RSRC2 TRAP_PRESENT = 0) is a nop.
    #[test]
    fn s_trap_without_handler_is_nop() {
        let tr = |w1: u32, rsrc2: u32, stage: Stage| {
            let code = crate::decode_program(&[w1, 0xBF810000]).unwrap();
            let plan = crate::analysis::analyze(&code, 2, 0);
            let mut spec = cs_spec([1, 1, 1]);
            spec.stage = stage;
            spec.cs_rsrc2 = rsrc2;
            translate(&code, &plan, &spec).unwrap()
        };
        let trap = 0xBF920001;
        let a = tr(trap, 0x4, Stage::Compute);
        let nop = tr(0xBF800000, 0x4, Stage::Compute);
        assert!(a.warnings.is_empty(), "{:?}", a.warnings);
        assert_eq!(a.spirv, nop.spirv);
        let b = tr(trap, 0x44, Stage::Compute);
        assert!(b.warnings.iter().any(|w| w.contains("unsupported s_trap")), "{:?}", b.warnings);
        // A graphics stage carries only TRAP_PRESENT of its SPI_SHADER_PGM_RSRC2: absent, the same nop; present, refused.
        let c = tr(trap, 0, Stage::Fragment);
        let c_nop = tr(0xBF800000, 0, Stage::Fragment);
        assert!(c.warnings.iter().all(|w| !w.contains("s_trap")), "{:?}", c.warnings);
        assert_eq!(c.spirv, c_nop.spirv);
        let d = tr(trap, RSRC2_TRAP_PRESENT, Stage::Fragment);
        assert!(d.warnings.iter().any(|w| w.contains("unsupported s_trap")), "{:?}", d.warnings);
        let e = tr(trap, RSRC2_TRAP_PRESENT, Stage::Vertex);
        assert!(e.warnings.iter().any(|w| w.contains("unsupported s_trap")), "{:?}", e.warnings);
    }

    /// s_sendmsg (RDNA 2 ISA 12.5.1): the NGG stage's GS alloc req (message 9, no operand bits) is the one message that emits nothing; every other
    /// message of the table, a message the table does not define, a message 9 with operand bits, the message 9 in a stage that is not the NGG
    /// stage, and `s_sendmsghalt` are refused by name.
    #[test]
    fn s_sendmsg_gs_alloc_req_is_a_nop_in_the_ngg_stage_and_every_other_message_is_refused() {
        let tr = |w1: u32, stage: Stage| {
            let code = crate::decode_program(&[w1, 0xBF810000]).unwrap();
            let plan = crate::analysis::analyze(&code, 2, 0);
            let mut spec = cs_spec([1, 1, 1]);
            spec.stage = stage;
            translate(&code, &plan, &spec).unwrap()
        };
        let sendmsg = |simm: u32| 0xBF90_0000 | simm;
        let nop = tr(0xBF800000, Stage::Vertex);
        let a = tr(sendmsg(9), Stage::Vertex);
        assert!(a.warnings.is_empty(), "{:?}", a.warnings);
        assert_eq!(a.spirv, nop.spirv);
        // Every other message id 0..=15 in the NGG stage.
        for id in (0..=15).filter(|&id| id != 9) {
            let r = tr(sendmsg(id), Stage::Vertex);
            let name = match id { 0 => "message_none", 2 => "message_gs", 3 => "message_gs_done", 4 => "message_save_wave", 5 => "message_stall_wave_gen", 6 => "message_halt_waves", 7 => "message_ordered_ps_done", _ => "message_undefined" };
            assert!(r.warnings.iter().any(|w| w.contains(&format!("unsupported s_sendmsg {name}"))), "id {id}: {:?}", r.warnings);
        }
        // The operation and stream bits (SIMM16[9:4]) belong to the GS messages: on message 9 they are not defined.
        let b = tr(sendmsg(0x109), Stage::Vertex);
        assert!(b.warnings.iter().any(|w| w.contains("unsupported s_sendmsg message_gs_alloc_req_with_operand_bits")), "{:?}", b.warnings);
        let b = tr(sendmsg(0x19), Stage::Vertex);
        assert!(b.warnings.iter().any(|w| w.contains("message_gs_alloc_req_with_operand_bits")), "{:?}", b.warnings);
        // Not the NGG stage.
        for stage in [Stage::Fragment, Stage::Compute] {
            let c = tr(sendmsg(9), stage);
            assert!(c.warnings.iter().any(|w| w.contains("unsupported s_sendmsg message_gs_alloc_req")), "{stage:?}: {:?}", c.warnings);
        }
        // s_sendmsghalt also halts the wave: never a nop.
        let d = tr(0xBF91_0009, Stage::Vertex);
        assert!(d.warnings.iter().any(|w| w.contains("unsupported s_sendmsghalt")), "{:?}", d.warnings);
    }

    /// Runs the straight-line SPIR-V of a translation for one active lane: every id's 32-bit value where it is known (constants, the
    /// registers the program stored, bitcasts, float add, subtract, multiply and negate), `None` where it is not (builtins, anything
    /// else). A select of an unknown condition takes its true side (the lane is active).
    fn lane_values(m: &rspirv::dr::Module) -> std::collections::HashMap<Word, Option<u32>> {
        use rspirv::dr::Operand as O;
        use rspirv::spirv::Op;
        use std::collections::HashMap;
        let id = |o: &O| match o {
            O::IdRef(i) => *i,
            other => panic!("{other:?}"),
        };
        fn known(val: &HashMap<Word, Option<u32>>, o: &O) -> Option<u32> {
            match o {
                O::IdRef(i) => val.get(i).copied().flatten(),
                _ => None,
            }
        }
        let mut val: HashMap<Word, Option<u32>> = HashMap::new();
        let mut ptr: HashMap<Word, (Word, Vec<u32>)> = HashMap::new();
        let mut mem: HashMap<(Word, Vec<u32>), Option<u32>> = HashMap::new();
        let body = m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter());
        for ins in m.types_global_values.iter().chain(body) {
            let Some(r) = ins.result_id else {
                if ins.class.opcode == Op::Store {
                    if let Some(k) = ptr.get(&id(&ins.operands[0])) {
                        mem.insert(k.clone(), known(&val, &ins.operands[1]));
                    }
                }
                continue;
            };
            let f = |o: &O| f32::from_bits(known(&val, o).unwrap_or(0));
            let both = |a: &O, b: &O| known(&val, a).is_some() && known(&val, b).is_some();
            let v = match ins.class.opcode {
                Op::Constant => match ins.operands.first() {
                    Some(O::LiteralBit32(v)) => Some(*v),
                    _ => None,
                },
                Op::ConstantTrue => Some(1),
                Op::ConstantFalse => Some(0),
                Op::Variable => {
                    ptr.insert(r, (r, Vec::new()));
                    None
                }
                Op::AccessChain => {
                    let (base, mut path) = ptr.get(&id(&ins.operands[0])).cloned().unwrap_or((id(&ins.operands[0]), Vec::new()));
                    for o in &ins.operands[1..] {
                        path.push(known(&val, o).unwrap_or(u32::MAX));
                    }
                    ptr.insert(r, (base, path));
                    None
                }
                Op::Load => ptr.get(&id(&ins.operands[0])).and_then(|k| mem.get(k).copied().flatten()),
                Op::Bitcast => known(&val, &ins.operands[0]),
                Op::FMul if both(&ins.operands[0], &ins.operands[1]) => Some((f(&ins.operands[0]) * f(&ins.operands[1])).to_bits()),
                Op::FAdd if both(&ins.operands[0], &ins.operands[1]) => Some((f(&ins.operands[0]) + f(&ins.operands[1])).to_bits()),
                Op::FSub if both(&ins.operands[0], &ins.operands[1]) => Some((f(&ins.operands[0]) - f(&ins.operands[1])).to_bits()),
                Op::FNegate => known(&val, &ins.operands[0]).map(|b| b ^ 0x8000_0000),
                Op::Select => match known(&val, &ins.operands[0]) {
                    Some(0) => known(&val, &ins.operands[2]),
                    _ => known(&val, &ins.operands[1]),
                },
                _ => None,
            };
            val.insert(r, v);
        }
        val
    }

    /// Translates `words` as a compute program for one active lane and returns the float the last float add made, after checking that
    /// the program has one separately rounded multiply and one add (the add of the multiply's result), both decorated NoContraction,
    /// and no fused multiply-add.
    fn mad_result(words: &[u32]) -> f32 {
        use rspirv::dr::Operand as O;
        use rspirv::spirv::Op;
        let code = crate::decode_program(words).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        let mut spec = cs_spec([1, 1, 1]);
        spec.known_active = true;
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        let m = rspirv::dr::load_words(&out.spirv).expect("a module");
        let body: Vec<&rspirv::dr::Instruction> = m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).collect();
        let of = |op: Op| body.iter().filter(|i| i.class.opcode == op).collect::<Vec<_>>();
        let (muls, adds) = (of(Op::FMul), of(Op::FAdd));
        assert_eq!((muls.len(), adds.len()), (1, 1), "one multiply and one add");
        assert_eq!(adds[0].operands[0], O::IdRef(muls[0].result_id.unwrap()), "the add takes the multiply's result");
        for i in muls.iter().chain(&adds) {
            let id = i.result_id.unwrap();
            assert!(
                m.annotations.iter().any(|a| a.class.opcode == Op::Decorate && a.operands[0] == O::IdRef(id) && a.operands[1] == O::Decoration(Decoration::NoContraction)),
                "NoContraction on {id}"
            );
        }
        // GLSL.std.450 Fma is extended instruction 50.
        assert!(!body.iter().any(|i| i.class.opcode == Op::ExtInst && i.operands.get(1) == Some(&O::LiteralExtInstInteger(50))), "no fused multiply-add");
        let val = lane_values(&m);
        f32::from_bits(val[&adds[0].result_id.unwrap()].expect("the add's value is known"))
    }

    /// The four previous-generation multiply-add instructions (RDNA 1.0 ISA, Table 73 and Table 80; the RDNA 2 ISA lists them as removed): the
    /// operation each defines, with the operands in their roles, rounded as a multiply and then an add (not fused), the MAD forms' denormal
    /// flush and the output-modifier rules left to the module-wide float mode:
    /// v_mac_f32 D = S0 * S1 + D, v_madmk_f32 D = S0 * K + S1, v_madak_f32 D = S0 * S1 + K, v_mad_f32 D = S0 * S1 + S2.
    #[test]
    fn the_previous_generations_multiply_add_instructions_follow_their_definitions() {
        use crate::tables::{Table, VOP1, VOP2, VOP3};
        let op = |t: Table, n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap_or_else(|| panic!("{n}")).0 as u32;
        let mov = |d: u32, bits: f32| vec![(0x3F << 25) | (d << 17) | (op(VOP1, "v_mov_b32") << 9) | 255, bits.to_bits()];
        let movb = |d: u32, bits: u32| vec![(0x3F << 25) | (d << 17) | (op(VOP1, "v_mov_b32") << 9) | 255, bits];
        let vop2 = |name: &str, vdst: u32, src0: u32, vsrc1: u32| (op(VOP2, name) << 25) | (vdst << 17) | (vsrc1 << 9) | src0;
        let vop3 = |name: &str, vdst: u32, s: [u32; 3]| vec![(0x35 << 26) | (op(VOP3, name) << 16) | vdst, s[0] | (s[1] << 9) | (s[2] << 18)];
        let end = vec![0xBF81_0000u32];
        let join = |parts: Vec<Vec<u32>>| parts.concat();
        const TWO: u32 = 244; // inline constant 2.0 (RDNA 2 ISA, Table 41, the same operand codes in RDNA 1.0)
        const V1: u32 = 256 + 1;
        const V2: u32 = 256 + 2;
        // v_mac_f32 v2, 2.0, v1 with v1 = 3, v2 = 5: 2 * 3 + 5 (the accumulator is the destination's old value).
        let mac = join(vec![mov(1, 3.0), mov(2, 5.0), vec![vop2("v_mac_f32", 2, TWO, 1)], end.clone()]);
        assert_eq!(mad_result(&mac), 11.0);
        // v_madmk_f32 v3, 2.0, K = 7, v2 with v2 = 5: S0 * K + S1 (K is the literal after the instruction).
        let madmk = join(vec![mov(2, 5.0), vec![vop2("v_madmk_f32", 3, TWO, 2), 7.0f32.to_bits()], end.clone()]);
        assert_eq!(mad_result(&madmk), 19.0);
        // v_madak_f32 v3, 2.0, v2, K = 7 with v2 = 5: S0 * S1 + K.
        let madak = join(vec![mov(2, 5.0), vec![vop2("v_madak_f32", 3, TWO, 2), 7.0f32.to_bits()], end.clone()]);
        assert_eq!(mad_result(&madak), 17.0);
        // v_mad_f32 v3, 2.0, v1, v2 with v1 = 3, v2 = 5: S0 * S1 + S2.
        let mad = join(vec![mov(1, 3.0), mov(2, 5.0), vop3("v_mad_f32", 3, [TWO, V1, V2]), end.clone()]);
        assert_eq!(mad_result(&mad), 11.0);
        // Not fused: (1 + 2^-13) * (1 - 2^-13) = 1 - 2^-26 rounds to 1.0, and 1.0 - 1.0 = 0 (a fused multiply-add gives -2^-26).
        let (a, b, c) = (0x3F80_0400u32, 0x3F7F_F800u32, 0xBF80_0000u32);
        assert_ne!(f32::from_bits(a).mul_add(f32::from_bits(b), f32::from_bits(c)), 0.0);
        let unfused = join(vec![movb(1, a), movb(2, b), movb(4, c), vop3("v_mad_f32", 3, [V1, V2, 256 + 4]), end.clone()]);
        assert_eq!(mad_result(&unfused), 0.0);
        let unfused_mac = join(vec![movb(1, a), movb(2, b), movb(3, c), vec![vop2("v_mac_f32", 3, V1, 2)], end]);
        assert_eq!(mad_result(&unfused_mac), 0.0);
    }

    pub(super) fn cs_spec(local: [u32; 3]) -> Spec {
        Spec {
            stage: Stage::Compute,
            user_sgprs: 2,
            user_base: 0,
            code_base: 0x1000,
            wave64: true,
            ps_input_addr: 0,
            ps_inputs: Vec::new(),
            sample_mode: Default::default(),
            barycentric: false,
            bary_gs: false,
            mrt: [MrtSpec::default(); 8],
            cs_local_size: local,
            cs_rsrc2: 0,
            resources: Vec::new(),
            binding_base: 0,
            probe: None,
            dump: None,
            force_dispatcher: false,
            dispatcher_for_loops: false,
            dom_nest: false,
            reg_vars: true,
            lane_guards: true,
            mip_views: true,
            lod_stats: false,
            lod_lean: false,
            early_tests: false,
            early_ok: false,
            per_lane: false,
            lane_votes: false,
            lockstep_off: false,
            sg_waves: false,
            sg_appends: false,
            known_active: false,
            hw_bounds: false,
            base_instance_sgpr: None,
            sgpr_pc: None,
            addresses: false,
            batched: false,
            write_marks: false,
            marks_untouched: false,
            touch_test: false,
            mark_twice: false,
            touch_twice: false,
            part_twice: false,
            dep_loads: false,
            marks_part: false,
            marks_held: false,
            sgpr_ubo: 0,
            gpu_loads: 0,
            gpu_res: 0,
            pt_linear: false,
            outlier: None,
            pkrtz_rtz: false,
            bindless: false,
            clip_planes: false,
            out_semantics: Vec::new(),
            lane_identity: false,
            stencil_dropped: false,
            lane_pad: false,
            partial_tail: false,
            vertex_input_limit: None,
            float_mode: None,
            vgprs: None,
            tests_declare: TestsDeclare::Nothing,
            pops_interlock: false,
            smask_dropped: false,
            mrtz_alpha_color0: false,
            post_depth_coverage: false,
            ps_words: PsWords::default(),
            vs_out: None,
            ps_out: psout::PsOut::default(),
            pa_form: Default::default(),
            alpha_fold: None,
        }
    }

    /// The tile classification's append kernel (cs 0x10088ab000 of PPSA01341
    /// 01.007.000; one invocation per tile, 8x8 per wave): lane 0 of each
    /// wave reserves the slots counted with v_bcnt of the class masks.
    #[test]
    fn lane0_election_of_mask_counted_append() {
        let Some(words) = crate::title_words("append_kernel") else { return };
        let code = crate::decode_program(&words).unwrap();
        let e = lane0_elections(&code, &cs_spec([8, 8, 1]));
        // v_cmp_lg_u32 vcc, 0, v0 (v0 = ly * 8 + lx): operand 1 is the lane.
        assert_eq!(e.into_iter().collect::<Vec<_>>(), vec![(0x9c, 1)]);
        // Not for groups of several waves.
        assert!(lane0_elections(&code, &cs_spec([16, 8, 1])).is_empty());
    }

    /// The append kernel above done per subgroup (`Spec::sg_appends`): its
    /// two class ballots (ORed) only counted and ranked, lane 0 elected by
    /// the lane-index compare (left exact), one EXEC write before the
    /// atomic, one read of its result; translated without wave-mask mode.
    #[test]
    fn append_per_subgroup() {
        let Some(words) = crate::title_words("append_kernel") else { return };
        let code = crate::decode_program(&words).unwrap();
        let mut spec = cs_spec([8, 8, 1]);
        assert!(has_append(&code));
        let a = subgroup_appends(&code, &spec).unwrap();
        let sorted = |s: &crate::HashSet<u32>| {
            let mut v: Vec<u32> = s.iter().copied().collect();
            v.sort();
            v
        };
        assert_eq!(sorted(&a.ballots), vec![0xa0, 0xa8]);
        assert_eq!(sorted(&a.ranks), vec![0x118, 0x120]);
        assert_eq!(sorted(&a.lane0_compares), vec![0x9c]);
        assert!(a.lane0.is_empty());
        assert_eq!(sorted(&a.leaders), vec![0xc4]);
        assert_eq!(sorted(&a.results), vec![0xf8]);
        let plan = crate::analysis::analyze(&code, 2, 0);
        spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0xFAC }).collect();
        let before = translate(&code, &plan, &spec).unwrap();
        assert!(before.wave_masks && before.sg_appends == 0);
        spec.sg_appends = true;
        let after = translate(&code, &plan, &spec).unwrap();
        assert!(!after.wave_masks && !after.lockstep && after.sg_appends == 1);
        // Not for groups of several waves: then the compare elects no lane.
        assert!(subgroup_appends(&code, &cs_spec([16, 8, 1])).is_err());
    }

    /// Subgroup waves (`Spec::sg_waves`): the append kernel above in
    /// wave-mask mode per subgroup, its masks completed by subgroup ballots:
    /// no workgroup memory, no barrier.
    #[test]
    fn subgroup_waves() {
        let Some(words) = crate::title_words("append_kernel") else { return };
        let code = crate::decode_program(&words).unwrap();
        let mut spec = cs_spec([8, 8, 1]);
        let plan = crate::analysis::analyze(&code, 2, 0);
        spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0xFAC }).collect();
        let ops = |w: &[u32]| {
            let mut v = Vec::new();
            let mut i = 5;
            while i < w.len() {
                v.push(w[i] & 0xFFFF);
                i += (w[i] >> 16).max(1) as usize;
            }
            v
        };
        let barrier = rspirv::spirv::Op::ControlBarrier as u32;
        let before = translate(&code, &plan, &spec).unwrap();
        assert!(before.wave_masks && !before.sg_waves);
        assert!(ops(&before.spirv).contains(&barrier));
        spec.sg_waves = true;
        let after = translate(&code, &plan, &spec).unwrap();
        assert!(after.wave_masks && after.sg_waves, "{:?}", after.warnings);
        assert!(!after.warnings.iter().any(|w| w.contains("subgroup") || w.contains("wave64")), "{:?}", after.warnings);
        assert!(!ops(&after.spirv).contains(&barrier));
        // Not for groups of several waves (no wave-mask mode there).
        let mut spec = cs_spec([16, 8, 1]);
        spec.resources = plan.resources.iter().map(|_| ResSpec::Buffer { format: 0, dst_sel: 0xFAC }).collect();
        spec.sg_waves = true;
        let several = translate(&code, &plan, &spec).unwrap();
        assert!(!several.sg_waves && several.warnings.iter().any(|w| w.contains("subgroup waves left out")));
    }

    /// `Spec::addresses`: the append kernel above without buffer
    /// descriptors - its buffers listed as address entries, the module with
    /// the PhysicalStorageBufferAddresses capability (validated with spvval
    /// over a frame capture: `rdnadis --translate` with RDNA_ADDRESSES).
    #[test]
    fn buffers_by_device_address() {
        let Some(words) = crate::title_words("append_kernel") else { return };
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        let mut spec = cs_spec([8, 8, 1]);
        spec.resources = plan
            .resources
            .iter()
            .map(|r| match r.kind {
                ResKind::Global => ResSpec::Global,
                _ => ResSpec::Buffer { format: 0, dst_sel: 0xFAC },
            })
            .collect();
        let a = translate(&code, &plan, &spec).unwrap();
        spec.addresses = true;
        let b = translate(&code, &plan, &spec).unwrap();
        let count = |o: &Output, addr: bool| o.bindings.iter().filter(|x| if addr { matches!(x.kind, BindingKind::Address(_)) } else { matches!(x.kind, BindingKind::Buffer(_)) }).count();
        assert!(count(&a, false) > 0);
        assert_eq!(count(&a, true), 0);
        assert_eq!(count(&b, false), 0);
        assert_eq!(count(&b, true), count(&a, false));
        // OpCapability PhysicalStorageBufferAddresses (5347).
        let cap = |w: &[u32]| w.windows(2).any(|x| x[0] == (2 << 16 | 17) && x[1] == 5347);
        assert!(cap(&b.spirv) && !cap(&a.spirv));
        // (The test's buffer specs have no format: its formatted store warns in both.)
        assert_eq!(a.warnings, b.warnings);
    }

    /// A buffer V# the program's own code does not show to check the byte offset (OOB_SELECT 1 or 2, or a word 3 it does not hold as a
    /// constant) is read by a bindless program with the refusal ring: a lane outside the bound range appends `buffer_out_of_extent`.
    /// A V# whose constant word 3 says offset-checked (0, structured with offset; 3, raw) has none: the same program, no ring.
    #[test]
    fn a_buffer_whose_v_sharp_checks_no_offset_is_translated_with_the_refusal_ring() {
        // s_mov_b32 s7, <word 3> ; s_mov_b32 s6, 16 ; s_mov_b32 s4, 0 ; s_mov_b32 s5, 0 ; buffer_load_dword v0, v1, s[4:7], 0 offen ;
        // s_waitcnt ; s_endpgm.
        let words = |w3: u32| vec![0xBE87_03FF, w3, 0xBE86_0390, 0xBE84_0380, 0xBE85_0380, (0x38 << 26) | (12 << 18) | (1 << 12), 1 | 1 << 16 | 0x80 << 24, 0xBF8C_0F70, 0xBF81_0000];
        let make = |w3: u32, bindless: bool| {
            let code = crate::decode_program(&words(w3)).unwrap();
            let plan = crate::analysis::analyze(&code, 2, 0);
            assert!(plan.errors.is_empty(), "{:?}", plan.errors);
            assert_eq!(plan.resources.len(), 1, "{:?}", plan.resources);
            let mut spec = cs_spec([64, 1, 1]);
            spec.bindless = bindless;
            spec.addresses = true;
            spec.resources = vec![ResSpec::Buffer { format: 0, dst_sel: 0xFAC }];
            let ring = buffer_ring(&plan, &spec);
            let out = translate(&code, &plan, &spec).unwrap();
            (maybe_unchecked_buffer(&plan.resources[0]), ring, out.spirv.len())
        };
        // OOB_SELECT in bits 29:28 of word 3: 0 structured with offset, 1 structured, 2 disabled, 3 raw (Mesa gfx10-rsrc.json).
        let base = 0x0000_5004;
        let (c0, c1, c2, c3) = (make(base, true), make(base | 1 << 28, true), make(base | 2 << 28, true), make(base | 3 << 28, true));
        assert_eq!((c0.0, c0.1), (false, false));
        assert_eq!((c1.0, c1.1), (true, true));
        assert_eq!((c2.0, c2.1), (true, true));
        assert_eq!((c3.0, c3.1), (false, false));
        // The ring is more code: the checking forms are the shorter module.
        assert!(c1.2 > c0.2 && c2.2 > c3.2, "{c0:?} {c1:?} {c2:?} {c3:?}");
        // The plain layout (not the fixed one) has no ring to write.
        let plain = make(base | 1 << 28, false);
        assert_eq!((plain.0, plain.1), (true, false));
    }

    /// The gate names a key once however many lanes hit it, and loses none, whatever its value (the shader's own sequence as plain code,
    /// `ring::gate_tangle`): a tangle of a million lanes of one entry names it once, the 64 entries of the mask are one entry, and every
    /// value at the edges of what a key can hold is named at least once.
    #[test]
    fn a_gate_names_each_refusal_once_and_never_loses_one_for_any_value() {
        use super::ring as rg;
        let fresh = || [0u32; rg::GATE_WORDS as usize];
        // One entry of a million lanes: one mask entry for the first tangle, none for the rest.
        let mut w = fresh();
        let lanes = vec![rg::Gate::Entry(4); 1_000_000];
        assert_eq!(rg::gate_tangle(Some(&mut w), &lanes), [(rg::CODE_IMAGE_TABLE_ENTRY_MASK, 1 << 4)]);
        assert!(rg::gate_tangle(Some(&mut w), &lanes).is_empty());
        // All 64 entries of the mask in one tangle: one entry holding every bit; a later tangle with a new entry names only that one.
        let mut w = fresh();
        let all: Vec<_> = (0..64).map(rg::Gate::Entry).collect();
        assert_eq!(rg::gate_tangle(Some(&mut w), &all), [(rg::CODE_IMAGE_TABLE_ENTRY_MASK, u64::MAX)]);
        assert!(rg::gate_tangle(Some(&mut w), &all).is_empty());
        let mut w = fresh();
        rg::gate_tangle(Some(&mut w), &[rg::Gate::Entry(3), rg::Gate::Entry(40)]);
        assert_eq!(rg::gate_tangle(Some(&mut w), &[rg::Gate::Entry(3), rg::Gate::Entry(41), rg::Gate::Entry(63)]), [(rg::CODE_IMAGE_TABLE_ENTRY_MASK, 1 << 41 | 1 << 63)]);
        // The edge values of each value gate: the first tangle names the value, the second does not (a key of u32::MAX plus one is 0, which
        // reads as no key: every tangle names it, never fewer).
        for edge in [0, 1, 63, 64, 65, 16_383, 16_384, u32::MAX - 1, u32::MAX] {
            for (gate, code) in [
                (rg::Gate::Entry(edge), rg::CODE_IMAGE_TABLE_ENTRY),
                (rg::Gate::Index(edge), rg::CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE),
                (rg::Gate::Layers(edge), rg::CODE_IMAGE_SLICE_OUT_OF_RANGE),
            ] {
                let mut w = fresh();
                let first = rg::gate_tangle(Some(&mut w), &[gate, gate, gate]);
                let again = rg::gate_tangle(Some(&mut w), &[gate]);
                if matches!(gate, rg::Gate::Entry(v) if v < rg::GATE_MASK_BITS) {
                    assert_eq!((first, again.len()), (vec![(rg::CODE_IMAGE_TABLE_ENTRY_MASK, 1 << edge)], 0), "{gate:?}");
                } else if edge == u32::MAX {
                    assert_eq!((first.len(), again.len()), (1, 1), "{gate:?}: the key that wraps is named by every tangle");
                    assert_eq!(first[0], (code, u64::from(edge)));
                } else {
                    assert_eq!((first, again.len()), (vec![(code, u64::from(edge))], 0), "{gate:?}");
                }
            }
        }
        // Two values in one command: the second is named though the word holds the first; the first stays quiet.
        let mut w = fresh();
        assert_eq!(rg::gate_tangle(Some(&mut w), &[rg::Gate::Index(70)]).len(), 1);
        assert_eq!(rg::gate_tangle(Some(&mut w), &[rg::Gate::Index(71), rg::Gate::Index(70)]).len(), 1, "71 is named, 70 is not");
        assert!(rg::gate_tangle(Some(&mut w), &[rg::Gate::Index(70)]).is_empty());
        // A resource: bits for 0 to 63 (one entry each), a value for the rest.
        let mut w = fresh();
        assert_eq!(rg::gate_tangle(Some(&mut w), &[rg::Gate::Res(5); 1000]), [(0, 5)]);
        assert!(rg::gate_tangle(Some(&mut w), &[rg::Gate::Res(5)]).is_empty());
        assert_eq!(rg::gate_tangle(Some(&mut w), &[rg::Gate::Res(63)]), [(0, 63)]);
        assert_eq!(rg::gate_tangle(Some(&mut w), &[rg::Gate::Res(64), rg::Gate::Res(64)]), [(0, 64)]);
        assert!(rg::gate_tangle(Some(&mut w), &[rg::Gate::Res(64)]).is_empty());
        assert_eq!(rg::gate_tangle(Some(&mut w), &[rg::Gate::Res(900)]).len(), 1);
        // A command with no block: every lane names its own.
        assert_eq!(rg::gate_tangle(None, &[rg::Gate::Entry(4); 7]).len(), 7);
    }

    /// No key the lanes name is lost over many tangles in any order: every distinct key a lane named is among the entries the gate let
    /// through (a mask bit counts as its entry), and no key is named twice while its value is the one the word holds.
    #[test]
    fn a_gate_loses_no_key_over_many_tangles() {
        use super::ring as rg;
        let mut state = 0x2545_F491_4F6C_DD1D_u64;
        let mut next = move |n: u32| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 33) as u32 % n
        };
        for round in 0..200 {
            let mut w = [0u32; rg::GATE_WORDS as usize];
            let mut named = std::collections::BTreeSet::new();
            let mut asked = std::collections::BTreeSet::new();
            for _ in 0..30 {
                let lanes = 1 + next(40);
                let keys: Vec<rg::Gate> = (0..lanes)
                    .map(|_| {
                        let v = [0, 1, 5, 63, 64, 70, 16_383, u32::MAX][next(8) as usize];
                        match next(4) {
                            0 => rg::Gate::Entry(v),
                            1 => rg::Gate::Index(v),
                            2 => rg::Gate::Layers(v),
                            _ => rg::Gate::Res(v % 200),
                        }
                    })
                    .collect();
                for k in &keys {
                    asked.insert(*k);
                }
                for (code, key) in rg::gate_tangle(Some(&mut w), &keys) {
                    if code == rg::CODE_IMAGE_TABLE_ENTRY_MASK {
                        for b in (0..64).filter(|b| key >> b & 1 != 0) {
                            named.insert(rg::Gate::Entry(b));
                        }
                    } else {
                        named.insert(match code {
                            rg::CODE_IMAGE_TABLE_ENTRY => rg::Gate::Entry(key as u32),
                            rg::CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE => rg::Gate::Index(key as u32),
                            rg::CODE_IMAGE_SLICE_OUT_OF_RANGE => rg::Gate::Layers(key as u32),
                            _ => rg::Gate::Res(key as u32),
                        });
                    }
                }
            }
            assert_eq!(asked, named, "round {round}: every key asked for is named");
        }
    }

    /// Decode the actual emitted masks, branches and gate arguments. A CPU model of the descriptor alone would miss a
    /// wrong SPIR-V operand, a changed call order or the loss of a call when more than one bit is set.
    #[test]
    fn shared_buffer_refusals_preserve_each_field_and_ring_decision() {
        use rspirv::spirv::Op;
        let is = |w: &[u32], op: Op| w[0] & 0xffff == op as u32;
        for formatted in [false, true] {
            // Three independent accesses through the same V#. The formatted instruction has a raw and a view path.
            let mut words = Vec::new();
            if formatted {
                let op = crate::tables::MUBUF.iter().find(|(_, n)| n.split('/').next() == Some("buffer_load_format_xyz")).unwrap().0;
                for _ in 0..3 {
                    words.extend([(0x38 << 26) | (u32::from(op) << 18) | (1 << 13), (4 << 8) | (0x80 << 24)]);
                }
            } else {
                words.extend([0xBE87_03FF, 0x1000_5004, 0xBE86_0390, 0xBE84_0380, 0xBE85_0380]);
                for _ in 0..3 {
                    words.extend([(0x38 << 26) | (12 << 18) | (1 << 12), 1 | 1 << 16 | 0x80 << 24]);
                }
            }
            words.extend([0xBF8C_0F70, 0xBF81_0000]);
            let code = crate::decode_program(&words).unwrap();
            let users = if formatted { 8 } else { 2 };
            let plan = crate::analysis::analyze(&code, users, 0);
            assert!(plan.errors.is_empty(), "{:?}", plan.errors);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = users;
            spec.bindless = true;
            spec.addresses = true;
            spec.resources = vec![ResSpec::Buffer { format: if formatted { FORMAT_NATIVE } else { 0 }, dst_sel: 0xFAC }];
            let out = translate_for_stage(&code, &plan, &spec, SgFrame::Exact32, 32, false).unwrap();
            assert!(out.warnings.is_empty(), "{:?}", out.warnings);
            rspirv::dr::load_words(&out.spirv).unwrap();
            let mut checks = Vec::new();
            let mut classes = Vec::new();
            let mut plans = 0;
            let observed = mem::diagnostics::translate_memory_observed(
                &code, &plan, &spec, SgFrame::Exact32, 32, false, &mut crate::seal::WitnessBatch::default(),
                |name, point| {
                    if name == "translate.memory.texel_class" { classes.push(point.variant.unwrap()); }
                    if name == "translate.memory.texel_plan" { plans += 1; }
                    if matches!(name, "translate.memory.ring_values" | "translate.memory.ring_function") {
                        checks.push(name);
                    }
                    None
                },
            ).unwrap();
            assert_eq!(out.spirv, observed.spirv);

            let mut ins = Vec::new();
            let mut rest = &out.spirv[5..];
            while !rest.is_empty() {
                let n = (rest[0] >> 16) as usize;
                assert!(n > 0);
                ins.push(&rest[..n]);
                rest = &rest[n..];
            }
            let literal = |id| ins.iter().find(|w| is(w, Op::Constant) && w[2] == id).unwrap()[3];
            let funcs: Vec<_> = ins.iter().enumerate().filter_map(|(i, w)| is(w, Op::Function).then_some(i)).collect();
            let [.., gate, helper, main] = funcs[..] else { panic!("missing buffer refusal function") };
            let body = &ins[helper..main];
            assert_eq!(body[0][3], spirv::FunctionControl::DONT_INLINE.bits());
            let params: Vec<_> = body[1..8].iter().map(|w| {
                assert!(is(w, Op::FunctionParameter));
                w[2]
            }).collect();
            assert!(is(body[8], Op::Label));
            let mut fields = Vec::new();
            for part in body[9..].chunks_exact(8) {
                let &[and, eq, merge, branch, label, call, end, next] = part else { unreachable!() };
                assert!(is(and, Op::BitwiseAnd) && is(eq, Op::IEqual) && is(merge, Op::SelectionMerge));
                assert!(is(branch, Op::BranchConditional) && is(label, Op::Label) && is(call, Op::FunctionCall));
                assert!(is(end, Op::Branch) && is(next, Op::Label));
                assert_eq!((and[3], eq[3], eq[4]), (params[4], and[2], and[4]));
                assert_eq!((branch[1], branch[2], branch[3]), (eq[2], label[1], next[1]));
                assert_eq!((merge[1], end[1]), (next[1], next[1]));
                assert_eq!(call[3], ins[gate][2]);
                assert_eq!(&call[4..8], &params[..4]);
                assert_eq!(&call[9..], &params[5..]);
                fields.push((literal(and[4]), literal(call[8])));
            }
            assert_eq!(fields.len(), 3);
            assert_eq!(body.len(), 9 + 3 * 8 + 2);
            assert!(is(body[body.len() - 2], Op::Return));
            let (mut direct, mut grouped) = (0, 0);
            for pair in ins[main..].windows(2) {
                let (mask, call) = (pair[0], pair[1]);
                if !is(call, Op::FunctionCall) { continue; }
                if call[3] == ins[gate][2] {
                    assert_eq!(literal(call[8]), 28, "the unchecked-extent predicate stays separate");
                    direct += 1;
                }
                if call[3] != body[0][2] { continue; }
                grouped += 1;
                assert!(is(mask, Op::BitwiseAnd) && mask[2] == call[8]);
                for kind in 0..1024 {
                    let selected = kind & literal(mask[4]);
                    let emitted: Vec<_> = fields.iter().filter_map(|&(bit, code)| (selected & bit == bit).then_some(code)).collect();
                    let mut expected = Vec::new();
                    if kind & 128 != 0 { expected.push(30); }
                    if kind & 256 != 0 { expected.push(31); }
                    if formatted && kind & 512 != 0 { expected.push(32); }
                    assert_eq!(emitted, expected, "formatted={formatted}, kind={kind:#x}");
                }
            }
            assert!(grouped >= 3);
            assert_eq!(direct, grouped);
            if formatted {
                assert_eq!(grouped, 6, "one raw and one view site per instruction");
                assert_eq!(classes, [NumClass::Float, NumClass::Sint, NumClass::Uint].repeat(3));
                assert_eq!(plans, classes.len());
            }
            let sites = direct + grouped * if formatted { 3 } else { 2 };
            assert_eq!(checks, ["translate.memory.ring_values", "translate.memory.ring_function"].repeat(sites));
        }
    }

    /// A bindless translation with the refusal ring (a V# that checks no offset) names a refusal through the gate: a call of the module's one
    /// refusal function at each site, which holds the subgroup operations and the atomics, no loop and no barrier; the plain layout has no ring.
    #[test]
    fn the_refusal_ring_shader_gates_before_it_names() {
        let words = vec![0xBE87_03FF, 0x1000_5004, 0xBE86_0390, 0xBE84_0380, 0xBE85_0380, (0x38 << 26) | (12 << 18) | (1 << 12), 1 | 1 << 16 | 0x80 << 24, 0xBF8C_0F70, 0xBF81_0000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        let make = |bindless: bool| {
            let mut spec = cs_spec([64, 1, 1]);
            spec.bindless = bindless;
            spec.addresses = true;
            spec.resources = vec![ResSpec::Buffer { format: 0, dst_sel: 0xFAC }];
            translate(&code, &plan, &spec).unwrap().spirv
        };
        // OpFunctionCall is opcode 57, OpMemoryBarrier 225, OpAtomicOr 241, OpGroupNonUniformElect 333, OpLoopMerge 246 (SPIR-V 3.52).
        let count = |w: &[u32], opcode: u32| {
            let mut n = 0;
            let mut i = 5;
            while i < w.len() {
                let (len, op) = ((w[i] >> 16) as usize, w[i] & 0xFFFF);
                n += usize::from(op == opcode);
                i += len.max(1);
            }
            n
        };
        assert_eq!((count(&make(false), 57), count(&make(false), 241), count(&make(false), 333)), (0, 0, 0));
        // The gate is one function of the module (OpFunction is opcode 54): its one atomic OR for a resource's bit and two for the entry mask,
        // elected lanes, and no loop or barrier; each site is a call.
        let ring = make(true);
        assert_eq!(count(&ring, 54), 2, "the program's function and the refusal function");
        assert!(count(&ring, 57) > 0, "a call at each site");
        assert_eq!(count(&ring, 241), 2, "two ORs for the bits of a resource or an entry (the lanes' bits combined)");
        assert!(count(&ring, 333) > 0, "elected lanes");
        assert_eq!((count(&ring, 225), count(&ring, 246)), (0, 0), "no barrier, no loop in the module");
    }

    /// `Spec::write_marks`: a program with buffer stores gets the marks
    /// binding (and nothing else changes: the same bindings otherwise).
    /// RDNA_MARKS_DUMP=<dir> writes the module for spvval.
    #[test]
    fn write_marks_binding() {
        let Some(words) = crate::title_words("append_kernel") else { return };
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        assert!(plan.resources.iter().any(|r| r.written));
        let mut spec = cs_spec([8, 8, 1]);
        spec.resources = plan
            .resources
            .iter()
            .map(|r| match r.kind {
                ResKind::Global => ResSpec::Global,
                _ => ResSpec::Buffer { format: 0, dst_sel: 0xFAC },
            })
            .collect();
        let a = translate(&code, &plan, &spec).unwrap();
        spec.write_marks = true;
        let b = translate(&code, &plan, &spec).unwrap();
        let marks = |o: &Output| o.bindings.iter().filter(|x| x.kind == BindingKind::Marks).count();
        assert_eq!(marks(&a), 0);
        assert_eq!(marks(&b), 1);
        assert_eq!(a.bindings.len() + 1, b.bindings.len());
        assert_eq!(a.warnings, b.warnings);
        if let Ok(dir) = std::env::var("RDNA_MARKS_DUMP") {
            let bytes: Vec<u8> = b.spirv.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("write_marks.spv"), bytes).unwrap();
        }
        // C5 (`Spec::marks_held`), with the ballot and the partitioned forms:
        // the same bindings and warnings, a longer module.
        for (part, name) in [(false, "write_marks_held.spv"), (true, "write_marks_held_part.spv")] {
            spec.marks_part = part;
            spec.marks_held = false;
            let plain = translate(&code, &plan, &spec).unwrap();
            spec.marks_held = true;
            let held = translate(&code, &plan, &spec).unwrap();
            assert_eq!(plain.bindings.len(), held.bindings.len());
            assert_eq!(marks(&held), 1);
            assert_eq!(plain.warnings, held.warnings);
            assert!(held.spirv.len() > plain.spirv.len());
            if let Ok(dir) = std::env::var("RDNA_MARKS_DUMP") {
                let bytes: Vec<u8> = held.spirv.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(std::path::Path::new(&dir).join(name), bytes).unwrap();
            }
        }
    }

    /// `rt_format_entry`: component widths from the least significant
    /// (2_10_10_10: X, Y and Z 10 bits, W 2) and classes; 0 for what the
    /// run-time decoder does not read.
    #[test]
    fn run_time_format_table() {
        let w = |e: u32| (0..4).map(|c| (e >> (6 * c)) & 63).collect::<Vec<_>>();
        let e = rt_format_entry(56);
        assert_eq!((w(e), (e >> 24) & 7, e >> 31), (vec![8, 8, 8, 8], 0, 1));
        let e = rt_format_entry(74);
        assert_eq!((w(e), (e >> 24) & 7), (vec![32, 32, 32, 0], 6));
        let e = rt_format_entry(50);
        assert_eq!((w(e), (e >> 24) & 7), (vec![10, 10, 10, 2], 0));
        // 10_11_11 floats, BC1, an id without a format.
        assert_eq!((rt_format_entry(36), rt_format_entry(169), rt_format_entry(0)), (0, 0, 0));
    }

    /// `FORMAT_RT`: a formatted load reads its format from the V# when the
    /// program runs (the table a private array, no warning, the same
    /// bindings as with the format in the spec). RDNA_RT_FORMAT_DUMP=<dir>
    /// writes both modules for spvval.
    #[test]
    fn run_time_buffer_formats() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        // MUBUF, IDXEN, SOFFSET 0 (inline constant).
        let mubuf = |opc: u32, vaddr: u32, vdata: u32, srsrc: u32| [(0x38 << 26) | (opc << 18) | (1 << 13), vaddr | vdata << 8 | (srsrc / 4) << 16 | 0x80 << 24];
        // buffer_load_format_xyzw v[4:7], v0, s[0:3] ; buffer_store_dwordx4 v[4:7], v0, s[4:7] ; s_endpgm
        let mut words = Vec::new();
        words.extend(mubuf(op(MUBUF, "buffer_load_format_xyzw"), 0, 4, 0));
        words.extend(mubuf(op(MUBUF, "buffer_store_dwordx4"), 0, 4, 4));
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        assert_eq!(plan.resources.iter().filter(|r| r.formatted).count(), 1);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 8;
        let specs = |rt: bool| -> Vec<ResSpec> {
            plan.resources
                .iter()
                .map(|r| match r.kind {
                    ResKind::Global => ResSpec::Global,
                    _ if r.formatted && rt => ResSpec::Buffer { format: FORMAT_RT, dst_sel: 0 },
                    _ if r.formatted => ResSpec::Buffer { format: 56, dst_sel: 0xFAC },
                    _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
                })
                .collect()
        };
        spec.resources = specs(false);
        let a = translate(&code, &plan, &spec).unwrap();
        spec.resources = specs(true);
        let b = translate(&code, &plan, &spec).unwrap();
        assert!(a.warnings.is_empty() && b.warnings.is_empty(), "{:?} {:?}", a.warnings, b.warnings);
        assert_eq!(a.bindings.len(), b.bindings.len());
        // OpVariable (59) in Private (6): the table, only with FORMAT_RT.
        let private = |w: &[u32]| {
            let mut i = 5;
            let mut n = 0;
            while i < w.len() && w[i] >> 16 != 0 {
                n += (w[i] & 0xFFFF == 59 && w.get(i + 3) == Some(&6)) as usize;
                i += (w[i] >> 16) as usize;
            }
            n
        };
        assert_eq!((private(&a.spirv), private(&b.spirv)), (0, 1));
        if let Ok(dir) = std::env::var("RDNA_RT_FORMAT_DUMP") {
            for (name, o) in [("rt_formats_static.spv", &a), ("rt_formats.spv", &b)] {
                let bytes: Vec<u8> = o.spirv.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(std::path::Path::new(&dir).join(name), bytes).unwrap();
            }
        }
    }

    /// `FORMAT_RT` stores (2026-11-18): a formatted store packs per the
    /// format the V# names when the program runs, translated without a
    /// warning beside the same program with the format in the spec, the
    /// table only in the run-time one. RDNA_RT_FORMAT_DUMP=<dir> writes both
    /// modules for spvval.
    #[test]
    fn run_time_buffer_store_formats() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let mubuf = |opc: u32, vaddr: u32, vdata: u32, srsrc: u32| [(0x38 << 26) | (opc << 18) | (1 << 13), vaddr | vdata << 8 | (srsrc / 4) << 16 | 0x80 << 24];
        // buffer_load_dwordx4 v[4:7], v0, s[0:3] ; buffer_store_format_xyzw v[4:7], v0, s[4:7] ;
        // buffer_store_format_x v4, v0, s[4:7] ; s_endpgm
        let mut words = Vec::new();
        words.extend(mubuf(op(MUBUF, "buffer_load_dwordx4"), 0, 4, 0));
        words.extend(mubuf(op(MUBUF, "buffer_store_format_xyzw"), 0, 4, 4));
        words.extend(mubuf(op(MUBUF, "buffer_store_format_x"), 0, 4, 4));
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        assert_eq!(plan.resources.iter().filter(|r| r.formatted).count(), 1);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 8;
        let specs = |rt: bool| -> Vec<ResSpec> {
            plan.resources
                .iter()
                .map(|r| match r.kind {
                    ResKind::Global => ResSpec::Global,
                    _ if r.formatted && rt => ResSpec::Buffer { format: FORMAT_RT, dst_sel: 0 },
                    _ if r.formatted => ResSpec::Buffer { format: 56, dst_sel: 0xFAC },
                    _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
                })
                .collect()
        };
        spec.resources = specs(false);
        let a = translate(&code, &plan, &spec).unwrap();
        spec.resources = specs(true);
        let b = translate(&code, &plan, &spec).unwrap();
        assert!(a.warnings.is_empty() && b.warnings.is_empty(), "{:?} {:?}", a.warnings, b.warnings);
        assert_eq!(a.bindings.len(), b.bindings.len());
        let private = |w: &[u32]| {
            let mut i = 5;
            let mut n = 0;
            while i < w.len() && w[i] >> 16 != 0 {
                n += (w[i] & 0xFFFF == 59 && w.get(i + 3) == Some(&6)) as usize;
                i += (w[i] >> 16) as usize;
            }
            n
        };
        assert_eq!((private(&a.spirv), private(&b.spirv)), (0, 1));
        if let Ok(dir) = std::env::var("RDNA_RT_FORMAT_DUMP") {
            for (name, o) in [("rt_store_static.spv", &a), ("rt_store.spv", &b)] {
                let bytes: Vec<u8> = o.spirv.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(std::path::Path::new(&dir).join(name), bytes).unwrap();
            }
        }
    }

    /// Inspect the emitted instructions. Each class has its own typed descriptor,
    /// but the address, in-range predicate and masked component writes are shared.
    #[test]
    fn typed_texel_load_shares_only_the_class_independent_work() {
        use rspirv::spirv::Op;
        for (load, store) in [(true, false), (true, true), (false, true)] {
            let mut words = Vec::new();
            for (enabled, name) in [(load, "buffer_load_format_xyz"), (store, "buffer_store_format_xyz")] {
                if enabled {
                    let op = crate::tables::MUBUF.iter().find(|(_, n)| n.split('/').next() == Some(name)).unwrap().0;
                    words.extend([(0x38 << 26) | (u32::from(op) << 18) | (1 << 13) | 12, (4 << 8) | (0x80 << 24)]);
                }
            }
            words.push(0xBF81_0000);
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 8, 0);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 8;
            spec.bindless = true;
            spec.addresses = true;
            spec.resources = vec![ResSpec::Buffer { format: FORMAT_NATIVE, dst_sel: 0xFAC }];
            let out = translate(&code, &plan, &spec).unwrap();
            assert!(out.warnings.is_empty(), "{:?}", out.warnings);
            let m = rspirv::dr::load_words(&out.spirv).unwrap();
            let count = |op| m.all_inst_iter().filter(|i| i.class.opcode == op).count();
            assert_eq!(count(Op::ImageWrite), if store { 6 } else { 0 }); // plain and swizzled for each store class
            assert_eq!(count(Op::ImageRead), if load && store { 3 } else { 0 });
            assert_eq!(count(Op::ImageFetch), if load && !store { 3 } else { 0 });
            let blocks = &m.functions.last().unwrap().blocks;
            let label = |b: &rspirv::dr::Block| b.label.as_ref().unwrap().result_id.unwrap();
            let block = |id| blocks.iter().find(|b| label(b) == id).unwrap();
            let literal = |id| m.types_global_values.iter().find(|i| i.result_id == Some(id)).unwrap().operands[0].unwrap_literal_bit32();
            let id = |i: &rspirv::dr::Instruction, n: usize| i.operands[n].unwrap_id_ref();
            let switches: Vec<_> = blocks.iter().filter(|b| b.instructions.last().is_some_and(|i| i.class.opcode == Op::Switch)).collect();
            assert_eq!(switches.len(), usize::from(load) + usize::from(store));
            if store {
                let ops = &switches.last().unwrap().instructions;
                let merge = block(id(&ops[ops.len() - 2], 0));
                assert!(!merge.instructions.iter().any(|i| i.class.opcode == Op::Phi));
            }
            if !load { continue; }
            let head = &switches[0].instructions;
            let switch = head.last().unwrap();
            assert_eq!((switch.operands[2].unwrap_literal_bit32(), switch.operands[4].unwrap_literal_bit32()), (1, 2));
            let merge = block(id(&head[head.len() - 2], 0));
            let (bits, one) = (&merge.instructions[0], &merge.instructions[1]);
            assert_eq!((bits.class.opcode, one.class.opcode), (Op::Phi, Op::Phi));
            let mut inputs = std::collections::BTreeSet::new();
            let mut arrays = std::collections::BTreeSet::new();
            for k in 0..3 {
                let from = id(switch, k * 2 + 1);
                let arm = &block(from).instructions;
                assert_eq!(arm.len(), if k == 2 { 4 } else { 5 });
                assert_eq!(arm[0].class.opcode, Op::AccessChain);
                assert_eq!(arm[1].class.opcode, Op::Load);
                assert_eq!(arm[2].class.opcode, if store { Op::ImageRead } else { Op::ImageFetch });
                assert_eq!(Some(id(&arm[1], 0)), arm[0].result_id);
                assert_eq!(Some(id(&arm[2], 0)), arm[1].result_id);
                arrays.insert(id(&arm[0], 0));
                inputs.insert((id(&arm[0], 1), id(&arm[2], 1)));
                if k != 2 {
                    assert_eq!(arm[3].class.opcode, Op::Bitcast);
                    assert_eq!(Some(id(&arm[3], 0)), arm[2].result_id);
                }
                assert_eq!(id(arm.last().unwrap(), 0), label(merge));
                assert_eq!(Some(id(bits, k * 2)), arm[arm.len() - 2].result_id);
                assert_eq!((id(bits, k * 2 + 1), id(one, k * 2 + 1)), (from, from));
                assert_eq!(literal(id(one, k * 2)), if k == 0 { 1.0f32.to_bits() } else { 1 });
            }
            assert_eq!((arrays.len(), inputs.len()), (3, 1));
            let coord = inputs.first().unwrap().1;
            let guarded = head.iter().find(|i| i.result_id == Some(coord)).unwrap();
            assert_eq!(guarded.class.opcode, Op::Select);
            assert_eq!(literal(id(guarded, 2)), 0);
            let masks: Vec<_> = merge.instructions.windows(2).filter(|w| w[0].class.opcode == Op::CompositeExtract).collect();
            assert_eq!(masks.len(), 4);
            for pair in masks {
                assert_eq!(Some(id(&pair[0], 0)), bits.result_id);
                assert_eq!(pair[1].class.opcode, Op::Select);
                assert_eq!(id(&pair[1], 0), id(guarded, 0));
                assert_eq!(Some(id(&pair[1], 1)), pair[0].result_id);
                assert_eq!(literal(id(&pair[1], 2)), 0);
            }
        }
    }

    /// A formatted buffer (`FORMAT_NATIVE`) read and stored through, bindless with addresses: the texel access has the raw side
    /// (`mem::raw_texel_access`, the bind word's `FMT_RAW` bit) beside the view of the table; no warning, the table's texel arrays
    /// (storage, as it is stored through) and the address entry, a module that parses. The first row a resource has in the bindings is its
    /// address entry, not an array of the table: the kind of the texel arrays is the plan's (`FormatPlan::texel_of`), never the first
    /// row's (the dispatch and the draw read it from the plan; the first row said "not storage" for every addressed resource).
    #[test]
    fn a_formatted_buffer_has_a_raw_side_with_addresses() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let mubuf = |opc: u32, vaddr: u32, vdata: u32, srsrc: u32| [(0x38 << 26) | (opc << 18) | (1 << 13), vaddr | vdata << 8 | (srsrc / 4) << 16 | 0x80 << 24];
        // buffer_load_format_xyz v[4:6], v0, s[0:3] idxen ; buffer_store_format_xyz v[4:6], v0, s[0:3] idxen ; s_endpgm
        let mut words = Vec::new();
        words.extend(mubuf(op(MUBUF, "buffer_load_format_xyz"), 0, 4, 0));
        words.extend(mubuf(op(MUBUF, "buffer_store_format_xyz"), 0, 4, 0));
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        let res = plan.resources.iter().position(|r| r.formatted).unwrap();
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 8;
        spec.bindless = true;
        spec.addresses = true;
        spec.resources = plan.resources.iter().map(|r| match r.kind {
            ResKind::Global => ResSpec::Global,
            _ if r.formatted => ResSpec::Buffer { format: FORMAT_NATIVE, dst_sel: 0xFAC },
            _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
        }).collect();
        let o = translate(&code, &plan, &spec).unwrap();
        assert!(o.warnings.is_empty(), "{:?}", o.warnings);
        let rows: Vec<&Binding> = o.bindings.iter().filter(|b| b.kind_resource() == Some(res)).collect();
        // The three class variables of a resource the code gives no class, all storage arrays (it is stored through); the address entry first.
        assert!(matches!(rows[0].kind, BindingKind::Address(_)), "{rows:?}");
        let texel: Vec<_> = rows.iter().filter(|b| matches!(b.kind, BindingKind::TexelBuffer(_))).collect();
        assert_eq!(texel.len(), 3);
        for b in &texel {
            assert_eq!(bindless_binding_shape(b.binding).map(|s| s.1), Some(2), "storage array: {b:?}");
        }
        // The module parses (the raw side is in it).
        rspirv::dr::load_words(&o.spirv).expect("the module parses");
        if let Ok(dir) = std::env::var("RDNA_RAW_TEXEL_DUMP") {
            let bytes: Vec<u8> = o.spirv.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("raw_texel.spv"), bytes).unwrap();
        }
    }

    /// A raw texel store (`mem::raw_encode`) has its scaled conversion (the one body of `v_cvt_u32_f32` and `v_cvt_i32_f32`, which compares with
    /// `OpFOrdGreaterThanEqual`) only inside a structured branch (`OpSelectionMerge` then `OpBranchConditional`) of each component, and every
    /// `OpPhi` of the module names blocks that are the predecessors of its own (an invalid phi crashed the driver's compiler, 2026-11-10; there
    /// is no `spirv-val` here). Loads, which have no such conversion, have none of these blocks.
    #[test]
    fn a_raw_texel_stores_scaled_conversion_is_in_a_branch_of_its_own() {
        use crate::tables::*;
        use rspirv::spirv::Op;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let mubuf = |opc: u32, vaddr: u32, vdata: u32, srsrc: u32| [(0x38 << 26) | (opc << 18) | (1 << 13), vaddr | vdata << 8 | (srsrc / 4) << 16 | 0x80 << 24];
        let build = |name: &str| {
            let mut words = Vec::new();
            words.extend(mubuf(op(MUBUF, name), 0, 4, 0));
            words.push(0xBF81_0000);
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 8, 0);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 8;
            spec.bindless = true;
            spec.addresses = true;
            spec.resources = plan.resources.iter().map(|r| match r.kind {
                ResKind::Global => ResSpec::Global,
                _ if r.formatted => ResSpec::Buffer { format: FORMAT_NATIVE, dst_sel: 0xFAC },
                _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
            }).collect();
            let o = translate(&code, &plan, &spec).unwrap();
            assert!(o.warnings.is_empty(), "{:?}", o.warnings);
            rspirv::dr::load_words(&o.spirv).expect("the module parses")
        };
        let id_of = |ins: &rspirv::dr::Instruction, k: usize| match ins.operands[k] {
            rspirv::dr::Operand::IdRef(id) => id,
            ref other => panic!("an id was expected, not {other:?}"),
        };
        for (name, comps) in [("buffer_store_format_x", 1usize), ("buffer_store_format_xyz", 3), ("buffer_store_format_xyzw", 4)] {
            let m = build(name);
            let blocks: Vec<&rspirv::dr::Block> = m.functions.iter().flat_map(|f| f.blocks.iter()).collect();
            let label = |b: &rspirv::dr::Block| b.label.as_ref().and_then(|l| l.result_id).unwrap();
            // Each block's successors, and the blocks that are the body of a structured conditional (`OpSelectionMerge`, `OpBranchConditional`).
            let mut preds: std::collections::BTreeMap<u32, Vec<u32>> = std::collections::BTreeMap::new();
            let mut bodies = std::collections::BTreeSet::new();
            for b in &blocks {
                let mut merge = false;
                for ins in &b.instructions {
                    match ins.class.opcode {
                        Op::SelectionMerge => merge = true,
                        Op::Branch => preds.entry(id_of(ins, 0)).or_default().push(label(b)),
                        Op::BranchConditional => {
                            for k in [1, 2] {
                                preds.entry(id_of(ins, k)).or_default().push(label(b));
                            }
                            if merge {
                                bodies.insert(id_of(ins, 1));
                            }
                        }
                        Op::Switch => {
                            preds.entry(id_of(ins, 1)).or_default().push(label(b));
                            for k in (3..ins.operands.len()).step_by(2) {
                                preds.entry(id_of(ins, k)).or_default().push(label(b));
                            }
                        }
                        _ => {}
                    }
                }
            }
            let mut conversions = 0;
            for b in &blocks {
                let has = b.instructions.iter().filter(|i| i.class.opcode == Op::FOrdGreaterThanEqual).count();
                if has > 0 {
                    conversions += 1;
                    assert!(bodies.contains(&label(b)), "{name}: a block with the scaled conversion is not the body of a structured branch");
                    assert_eq!(has, 2, "{name}: the unsigned and the signed conversion of one component are in the one block");
                }
                for ins in b.instructions.iter().filter(|i| i.class.opcode == Op::Phi) {
                    for pair in ins.operands.chunks(2) {
                        let from = match pair[1] {
                            rspirv::dr::Operand::IdRef(id) => id,
                            ref other => panic!("{name}: a phi parent was expected, not {other:?}"),
                        };
                        assert!(preds.get(&label(b)).is_some_and(|p| p.contains(&from)), "{name}: a phi names a block that is not a predecessor of its own");
                    }
                }
            }
            // (A store that takes the V#'s DST_SEL has the plain side, one branch for each component it supplies, and the side that gathers
            // the four channels by the word, one for each of the four: `mem::raw_store_fields` on both sides of one uniform branch.)
            assert_eq!(conversions, comps + 4, "{name}: one branch of the scaled conversion for each component stored, and four for the gathered side");
        }
        // A load has none of them.
        let m = build("buffer_load_format_xyz");
        let n = m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).filter(|i| i.class.opcode == Op::FOrdGreaterThanEqual).count();
        assert_eq!(n, 0, "a texel load has no scaled conversion");
    }

    /// A vertex attribute load (`fmtplan::AttrFetch`) of a stage that reads buffers by address has the raw side beside the input variable
    /// (`mem::native_formatted`, the bind word's `FMT_RAW` bit: vertex pulling); the module parses and the input variables stay declared at
    /// their Locations (the draw's vertex input state describes them either way).
    #[test]
    fn a_vertex_attribute_has_a_raw_side_with_addresses() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let mubuf = |opc: u32, vaddr: u32, vdata: u32, srsrc: u32| [(0x38 << 26) | (opc << 18) | (1 << 13), vaddr | vdata << 8 | (srsrc / 4) << 16 | 0x80 << 24];
        // buffer_load_format_xyzw v[8:11], v5, s[0:3] idxen ; buffer_load_format_xy v[12:13], v5, s[4:7] idxen ; s_endpgm
        let mut words = Vec::new();
        words.extend(mubuf(op(MUBUF, "buffer_load_format_xyzw"), 5, 8, 0));
        words.extend(mubuf(op(MUBUF, "buffer_load_format_xy"), 5, 12, 4));
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        let build = |bindless: bool| {
            let mut spec = cs_spec([1, 1, 1]);
            spec.stage = Stage::Vertex;
            spec.user_sgprs = 8;
            spec.bindless = bindless;
            spec.addresses = bindless;
            spec.resources = plan.resources.iter().map(|r| if r.formatted { ResSpec::Buffer { format: FORMAT_NATIVE, dst_sel: 0xFAC } } else { ResSpec::Buffer { format: 0, dst_sel: 0 } }).collect();
            translate(&code, &plan, &spec).unwrap()
        };
        let raw = build(true);
        assert!(raw.warnings.is_empty(), "{:?}", raw.warnings);
        rspirv::dr::load_words(&raw.spirv).expect("the module parses");
        // One input per class on three Locations for each of the two loads (the code gives no class); the raw side beside each.
        assert_eq!(input_locations(&raw.spirv).len(), 6);
        // The cost, in module words: the same program with one load of the two, and (the plain form, no addresses: no raw side) the same
        // two sizes (the difference of the two is one load site).
        let sized = |loads: usize, bindless: bool, addresses: bool| {
            let mut words = Vec::new();
            words.extend(mubuf(op(MUBUF, "buffer_load_format_xyzw"), 5, 8, 0));
            if loads > 1 {
                words.extend(mubuf(op(MUBUF, "buffer_load_format_xy"), 5, 12, 4));
            }
            words.push(0xBF81_0000);
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 8, 0);
            let mut spec = cs_spec([1, 1, 1]);
            spec.stage = Stage::Vertex;
            spec.user_sgprs = 8;
            spec.bindless = bindless;
            spec.addresses = addresses;
            spec.resources = plan.resources.iter().map(|r| if r.formatted { ResSpec::Buffer { format: FORMAT_NATIVE, dst_sel: 0xFAC } } else { ResSpec::Buffer { format: 0, dst_sel: 0 } }).collect();
            let spirv = translate(&code, &plan, &spec).unwrap().spirv;
            if let Ok(dir) = std::env::var("RDNA_RAW_ATTR_DUMP") {
                let bytes: Vec<u8> = spirv.iter().flat_map(|x| x.to_le_bytes()).collect();
                std::fs::write(std::path::Path::new(&dir).join(format!("raw_attr_{loads}_{bindless}_{addresses}.spv")), bytes).unwrap();
            }
            spirv.len()
        };
        let (b1, b2, p1, p2) = (sized(1, true, true), sized(2, true, true), sized(1, false, false), sized(2, false, false));
        assert!(b2 > b1 && p2 > p1);
        println!(
            "vertex attribute load site, SPIR-V words: {} with the raw side (bindless, addresses), {} in the plain form",
            b2 - b1,
            p2 - p1
        );
        if let Ok(dir) = std::env::var("RDNA_RAW_ATTR_DUMP") {
            let bytes: Vec<u8> = raw.spirv.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("raw_attr.spv"), bytes).unwrap();
        }
    }

    /// `ImageDim::D3OrD2`: an image_load addressed as 3D on a resource that
    /// may be bound with a 2D texture gets a 3D and a 2D variable (`Image`,
    /// `ImageAlt`) and no warning. RDNA_D3OR2D_DUMP=<dir> writes the module
    /// for spvval.
    #[test]
    fn three_d_or_two_d_images() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        // image_load v[4:7], v[0:2], s[0:7] dmask 0xf dim 3D ;
        // buffer_store_dwordx4 v[4:7], v0, s[8:11] idxen ; s_endpgm
        let words = [
            (0x3C << 26) | (op(MIMG, "image_load") << 18) | (0xF << 8) | (2 << 3),
            4 << 8,
            (0x38 << 26) | (op(MUBUF, "buffer_store_dwordx4") << 18) | (1 << 13),
            4 << 8 | 2 << 16 | 0x80 << 24,
            0xBF81_0000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 12, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 12;
        spec.resources = plan
            .resources
            .iter()
            .map(|r| match r.kind {
                ResKind::Image => ResSpec::Image { dim: ImageDim::D3OrD2, class: NumClass::Float, depth: false },
                _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
            })
            .collect();
        let o = translate(&code, &plan, &spec).unwrap();
        assert!(o.warnings.is_empty(), "{:?}", o.warnings);
        let kinds: Vec<BindingKind> = o.bindings.iter().map(|b| b.kind).collect();
        assert!(kinds.iter().any(|k| matches!(k, BindingKind::Image(_))) && kinds.iter().any(|k| matches!(k, BindingKind::ImageAlt(_))), "{kinds:?}");
        if let Ok(dir) = std::env::var("RDNA_D3OR2D_DUMP") {
            let bytes: Vec<u8> = o.spirv.iter().flat_map(|x| x.to_le_bytes()).collect();
            std::fs::write(std::path::Path::new(&dir).join("d3or2d.spv"), bytes).unwrap();
        }
    }

    /// A sampler resource used with two image resources has a pair row for each (the shader takes the sampler of each use from the
    /// SGPR data, so a sampler object that carries one view's border mapping serves only that view); one used with a single image
    /// resource keeps its bind row, and the layout and the program are what they were without pairs.
    #[test]
    fn a_sampler_used_with_two_images_has_a_row_for_each_pair() {
        use crate::tables::*;
        use rspirv::spirv::Op;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        // image_sample v[4:7], v[0:1], s[<srsrc>], s[8:11] dmask 0xf dim 2D, once or twice; s_endpgm
        let sample = |srsrc: u32| [(0x3C << 26) | (op(MIMG, "image_sample") << 18) | (0xF << 8) | (1 << 3), 4 << 8 | srsrc << 16 | 2 << 21];
        let build = |images: &[u32]| {
            let mut words: Vec<u32> = images.iter().flat_map(|&s| sample(s)).collect();
            words.push(0xBF81_0000);
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 24, 0);
            assert!(plan.errors.is_empty(), "{:?}", plan.errors);
            (code, plan)
        };
        let translate_bindless = |code: &[Inst], plan: &Plan| {
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 24;
            spec.bindless = true;
            spec.addresses = true;
            spec.resources = plan
                .resources
                .iter()
                .map(|r| match r.kind {
                    ResKind::Image => ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false },
                    ResKind::Sampler => ResSpec::Sampler,
                    _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
                })
                .collect();
            translate(code, plan, &spec)
        };
        let loads = |o: &Output| {
            let m = rspirv::dr::load_words(&o.spirv).unwrap();
            m.functions.iter().flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter())).filter(|i| i.class.opcode == Op::AccessChain).count()
        };
        // One image: no pair rows, the block ends where it did, and the bind row is the sampler's.
        let (code, plan) = build(&[0]);
        assert!(sampler_pairs(&plan).is_empty());
        assert_eq!(pair_block_dwords(&plan), 0);
        assert_eq!(sgpr_data_dwords_bindless(&plan), mip_block_offset(&plan) + mip_block_dwords(&plan));
        let one = translate_bindless(&code, &plan).expect("one image, one sampler");
        // Two images on one sampler: a pair for each, plain and comparing dword each.
        let (code2, plan2) = build(&[0, 4]);
        let pairs = sampler_pairs(&plan2);
        assert_eq!(pairs.len(), 2, "{:?}", plan2.inst_res);
        assert_eq!(pairs[0].1, pairs[1].1);
        assert_ne!(pairs[0].0, pairs[1].0);
        assert_eq!(pair_block_dwords(&plan2), 4);
        assert_eq!(pair_row_offset(&plan2, &pairs, 0), pair_block_offset(&plan2));
        assert_eq!(pair_row_offset(&plan2, &pairs, 1), pair_block_offset(&plan2) + 2);
        assert_eq!(sgpr_data_dwords_bindless(&plan2), mip_block_offset(&plan2) + mip_block_dwords(&plan2) + 4);
        let two = translate_bindless(&code2, &plan2).expect("two images, one sampler");
        // The same bindings, and the sampler element of each sample is read at a row of the pair block (an access chain more than the
        // plain form's one image and one sampler for each sample).
        assert_eq!(one.bindings.iter().filter(|b| matches!(b.kind, BindingKind::Sampler(_))).count(), 1);
        assert_eq!(two.bindings.iter().filter(|b| matches!(b.kind, BindingKind::Sampler(_))).count(), 1);
        assert!(loads(&two) >= 2 * 2, "{}", loads(&two));
    }

    /// The overflow columns of an image table with pair rows: column 0 the table's entries, then plain and comparing for each pair.
    #[test]
    fn a_table_pair_has_its_own_columns_in_the_table_row() {
        // Pairs (image, sampler): resource 1 is a table used with samplers 2 and 3, resource 4 an image with sampler 2.
        let pairs = [(1, 2), (1, 3), (4, 2)];
        assert_eq!(table_pair_over_column(&pairs, 0, false), 1);
        assert_eq!(table_pair_over_column(&pairs, 0, true), 2);
        assert_eq!(table_pair_over_column(&pairs, 1, false), 3);
        assert_eq!(table_pair_over_column(&pairs, 1, true), 4);
        assert_eq!(table_pair_over_column(&pairs, 2, false), 1);
        assert_eq!(table_over_columns(&pairs, 1), 5);
        assert_eq!(table_over_columns(&pairs, 4), 3);
        assert_eq!(table_over_columns(&pairs, 7), 1);
    }

    /// `NumClass::Any`: an image_load whose class only the bound T# names gets a float, a sint and a uint variable on one
    /// binding (Aliased) and one switch on the info block's class dword; the same program with a concrete class has one
    /// variable and no switch, and the same bindings. A sampled image refuses the form.
    #[test]
    fn a_class_agnostic_image_has_one_variable_per_class_on_one_binding() {
        use crate::tables::*;
        use rspirv::spirv::Op;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        // <name> v[4:7], v[0:1], s[0:7] (, s[8:11]) dmask 0xf dim 2D ; buffer_store_dwordx4 v[4:7], v0, s[12:15] idxen ; s_endpgm
        let program = |name: &str| {
            let words = [
                (0x3C << 26) | (op(MIMG, name) << 18) | (0xF << 8) | (1 << 3),
                4 << 8 | 2 << 21,
                (0x38 << 26) | (op(MUBUF, "buffer_store_dwordx4") << 18) | (1 << 13),
                4 << 8 | 3 << 16 | 0x80 << 24,
                0xBF81_0000,
            ];
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 16, 0);
            (code, plan)
        };
        let make = |name: &str, class: NumClass| {
            let (code, plan) = program(name);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 16;
            spec.resources = plan
                .resources
                .iter()
                .map(|r| match r.kind {
                    ResKind::Image => ResSpec::Image { dim: ImageDim::D2, class, depth: false },
                    ResKind::Sampler => ResSpec::Sampler,
                    _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
                })
                .collect();
            translate(&code, &plan, &spec)
        };
        let count = |o: &Output, of: Op| rspirv::dr::load_words(&o.spirv).unwrap().functions.iter().flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter())).filter(|i| i.class.opcode == of).count();
        let variables = |o: &Output, deco: Decoration| {
            let m = rspirv::dr::load_words(&o.spirv).unwrap();
            m.annotations.iter().filter(|i| i.class.opcode == spirv::Op::Decorate && i.operands[1] == Operand::Decoration(deco)).count()
        };
        let any = make("image_load", NumClass::Any).unwrap();
        let float = make("image_load", NumClass::Float).unwrap();
        assert!(any.warnings.is_empty(), "{:?}", any.warnings);
        // The same bindings; three fetches (one per class) behind one switch, and three variables decorated Aliased.
        assert_eq!(any.bindings.iter().map(|b| b.kind).collect::<Vec<_>>(), float.bindings.iter().map(|b| b.kind).collect::<Vec<_>>());
        assert_eq!((count(&any, Op::Switch), count(&any, Op::ImageFetch)), (1, 3));
        assert_eq!((count(&float, Op::Switch), count(&float, Op::ImageFetch)), (0, 1));
        assert_eq!(variables(&any, Decoration::Aliased), variables(&float, Decoration::Aliased) + 3);
        // Each image variable of the class-agnostic form has the binding of the image's one descriptor.
        let m = rspirv::dr::load_words(&any.spirv).unwrap();
        let image_bindings: std::collections::BTreeSet<u32> = m
            .annotations
            .iter()
            .filter(|i| i.class.opcode == spirv::Op::Decorate && i.operands[1] == Operand::Decoration(Decoration::Binding))
            .map(|i| (i.operands[0].unwrap_id_ref(), i.operands[2].unwrap_literal_bit32()))
            .filter(|(id, _)| m.types_global_values.iter().any(|v| v.class.opcode == Op::Variable && v.result_id == Some(*id) && v.operands[0] == Operand::StorageClass(StorageClass::UniformConstant)))
            .map(|(_, b)| b)
            .collect();
        assert_eq!(image_bindings.len(), 1, "{image_bindings:?}");
        // The facts the form is made from: a load is class-agnostic, a filtered sample is not.
        let (code, plan) = program("image_load");
        assert_eq!(class_agnostic_images(&code, &plan), vec![0]);
        let (code, plan) = program("image_sample");
        assert!(class_agnostic_images(&code, &plan).is_empty());
        assert!(mimg_facts(&code, &plan)[&0].filtered);
        assert!(make("image_sample", NumClass::Any).is_err());
        // In the bindless form the same image is one variable per class, each on the class's own array binding.
        let (code, plan) = program("image_load");
        let mut spec = cs_spec([64, 1, 1]);
        spec.user_sgprs = 16;
        spec.bindless = true;
        // The fixed layout reads buffers by address.
        spec.addresses = true;
        spec.resources = plan
            .resources
            .iter()
            .map(|r| match r.kind {
                ResKind::Image => ResSpec::Image { dim: ImageDim::D2, class: NumClass::Any, depth: false },
                ResKind::Sampler => ResSpec::Sampler,
                _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
            })
            .collect();
        let bl = translate(&code, &plan, &spec).unwrap();
        let mut want: Vec<u32> = [NumClass::Float, NumClass::Sint, NumClass::Uint].iter().map(|c| bindless_sampled_binding(bindless_dim(ImageDim::D2), *c)).collect();
        let mut got: Vec<u32> = bl.bindings.iter().filter(|b| matches!(b.kind, BindingKind::Image(_))).map(|b| b.binding).collect();
        want.sort();
        got.sort();
        assert_eq!(got, want);
        // Its spec survives the words form.
        let mut s = cs_spec([64, 1, 1]);
        s.resources = vec![ResSpec::Image { dim: ImageDim::Cube, class: NumClass::Any, depth: false }];
        assert_eq!(Spec::from_words(&s.to_words()).unwrap().resources, s.resources);
    }

    /// Resources of another kind than the instruction names (learned specs):
    /// a 2D-array fetch from a 3D resource keeps its slice as the depth, and a
    /// sample of a multisampled resource becomes a fetch of sample 0 (SPIR-V
    /// samples no multisampled image).
    #[test]
    fn instruction_and_resource_dims_differ() {
        use crate::tables::*;
        use rspirv::spirv::Op;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        // (MIMG word 0: dmask [11:8], dim [5:3]; word 1: vaddr [7:0], vdata
        // [15:8], srsrc/4 [20:16], ssamp/4 [25:21].)
        let translate_one = |name: &str, dim: u32, res: ImageDim| {
            // <name> v[4:7], v[0:2], s[0:7] (, s[8:11]) dmask 0xf ;
            // buffer_store_dwordx4 v[4:7], v0, s[12:15] idxen ; s_endpgm
            let words = [
                (0x3C << 26) | (op(MIMG, name) << 18) | (0xF << 8) | (dim << 3),
                4 << 8 | 2 << 21,
                (0x38 << 26) | (op(MUBUF, "buffer_store_dwordx4") << 18) | (1 << 13),
                4 << 8 | 3 << 16 | 0x80 << 24,
                0xBF81_0000,
            ];
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 16, 0);
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 16;
            spec.resources = plan
                .resources
                .iter()
                .map(|r| match r.kind {
                    ResKind::Image => ResSpec::Image { dim: res, class: NumClass::Float, depth: false },
                    ResKind::Sampler => ResSpec::Sampler,
                    _ => ResSpec::Buffer { format: 0, dst_sel: 0 },
                })
                .collect();
            let o = translate(&code, &plan, &spec).unwrap();
            rspirv::dr::load_words(&o.spirv).unwrap()
        };
        // The component count of the coordinate operand of each instruction `of`.
        let coords = |m: &rspirv::dr::Module, of: Op| -> Vec<u32> {
            let insts: Vec<&rspirv::dr::Instruction> = m.types_global_values.iter().chain(m.functions.iter().flat_map(|f| f.blocks.iter().flat_map(|b| b.instructions.iter()))).collect();
            let def = |id: u32| insts.iter().find(|i| i.result_id == Some(id)).copied();
            insts
                .iter()
                .filter(|i| i.class.opcode == of)
                .map(|i| {
                    let c = def(i.operands[1].unwrap_id_ref()).unwrap();
                    let t = def(c.result_type.unwrap()).unwrap();
                    if t.class.opcode == Op::TypeVector { t.operands[1].unwrap_literal_bit32() } else { 1 }
                })
                .collect()
        };
        // image_load, dim 2D_ARRAY (5), on a 3D resource: (x, y, slice).
        let m = translate_one("image_load", 5, ImageDim::D3);
        assert_eq!(coords(&m, Op::ImageFetch), vec![3]);
        // image_sample_lz, dim 2D (1), on a multisampled resource.
        let m = translate_one("image_sample_lz", 1, ImageDim::D2Msaa);
        assert!(coords(&m, Op::ImageSampleExplicitLod).is_empty() && coords(&m, Op::ImageSampleImplicitLod).is_empty());
        assert_eq!(coords(&m, Op::ImageFetch), vec![2]);
    }

    /// A program's translation does not depend on its address (s_getpc_b64,
    /// the loop watchdog's record): copies at other addresses share it.
    #[test]
    fn translation_is_position_independent() {
        // s_mov_b32 s0, 0; s_getpc_b64 s[4:5]; loop: s_add_u32 s0, s0, 1;
        // s_cmp_lt_u32 s0, 10; s_cbranch_scc1 loop; s_endpgm
        let words = [0xbe800380, 0xbe841f00, 0x80008100, 0xbf0a8a00, 0xbf85fffd, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[1].name(), Some("s_getpc_b64"));
        let plan = crate::analysis::analyze(&code, 2, 0);
        let a = cs_spec([64, 1, 1]);
        let mut b = cs_spec([64, 1, 1]);
        b.code_base = 0x7_1234_5000;
        let (ta, tb) = (translate(&code, &plan, &a).unwrap(), translate(&code, &plan, &b).unwrap());
        assert_eq!(ta.spirv, tb.spirv);
    }

    /// Only a build with the `loop-watchdog` feature caps a loop and binds its record; a default build translates the
    /// loop as the game wrote it (no binding, no counter), and a program without a loop is the same in both.
    #[test]
    fn a_loop_gets_the_watchdog_binding_only_in_a_watchdog_build() {
        // s_mov_b32 s0, 0; s_getpc_b64 s[4:5]; loop: s_add_u32 s0, s0, 1; s_cmp_lt_u32 s0, 10; s_cbranch_scc1 loop; s_endpgm
        let looped = [0xbe800380, 0xbe841f00, 0x80008100, 0xbf0a8a00, 0xbf85fffd, 0xbf810000];
        // s_mov_b32 s0, 0; s_endpgm
        let straight = [0xbe800380, 0xbf810000];
        let spec = cs_spec([64, 1, 1]);
        let kinds = |words: &[u32], start: u16| {
            let code = crate::decode_program(words).unwrap();
            let plan = crate::analysis::analyze(&code, start, 0);
            translate(&code, &plan, &spec).unwrap().bindings.iter().map(|b| b.kind).collect::<Vec<_>>()
        };
        let loop_kinds = kinds(&looped, 2);
        assert_eq!(loop_kinds.contains(&BindingKind::Watchdog), cfg!(feature = "loop-watchdog"), "{loop_kinds:?}");
        assert!(!kinds(&straight, 0).contains(&BindingKind::Watchdog));
    }

    pub(super) fn ps_spec(inputs: &[(u8, bool)]) -> Spec {
        let mut s = cs_spec([1, 1, 1]);
        s.stage = Stage::Fragment;
        s.barycentric = true;
        s.ps_input_addr = 0x2;
        s.ps_inputs = inputs.iter().map(|&(param, flat)| PsInput { param, flat, default: None }).collect();
        s
    }

    /// Input variables (Location, PerVertexKHR, Flat) of a SPIR-V module.
    fn input_locations(spirv: &[u32]) -> Vec<(u32, bool, bool)> {
        let mut decs: HashMap<u32, (Option<u32>, bool, bool)> = HashMap::default();
        let mut inputs = Vec::new();
        let mut i = 5;
        while i < spirv.len() {
            let (op, n) = (spirv[i] & 0xFFFF, (spirv[i] >> 16) as usize);
            let a = &spirv[i + 1..i + n];
            match op {
                71 => {
                    let d = decs.entry(a[0]).or_default();
                    match a[1] {
                        30 => d.0 = Some(a[2]),
                        14 => d.2 = true,
                        5285 => d.1 = true,
                        _ => {}
                    }
                }
                59 if a[2] == 1 => inputs.push(a[1]),
                _ => {}
            }
            i += n.max(1);
        }
        let mut out: Vec<_> = inputs.iter().filter_map(|v| decs.get(v).and_then(|d| d.0.map(|l| (l, d.1, d.2)))).collect();
        out.sort();
        out
    }

    /// Variables (Location) of one storage class (1 Input, 3 Output) of a SPIR-V module, and the built-ins it decorates.
    fn locations_of(spirv: &[u32], class: u32) -> Vec<u32> {
        let (mut decs, mut vars) = (HashMap::<u32, u32>::default(), Vec::new());
        let mut i = 5;
        while i < spirv.len() {
            let (op, n) = (spirv[i] & 0xFFFF, (spirv[i] >> 16) as usize);
            let a = &spirv[i + 1..i + n];
            match op {
                71 if a[1] == 30 => { decs.insert(a[0], a[2]); }
                59 if a[2] == class => vars.push(a[1]),
                _ => {}
            }
            i += n.max(1);
        }
        let mut out: Vec<u32> = vars.iter().filter_map(|v| decs.get(v).copied()).collect();
        out.sort();
        out
    }

    /// Whether a module decorates a variable with the built-in `builtin` (OpDecorate BuiltIn).
    fn has_builtin(spirv: &[u32], builtin: u32) -> bool {
        let mut i = 5;
        while i < spirv.len() {
            let (op, n) = (spirv[i] & 0xFFFF, (spirv[i] >> 16) as usize);
            if op == 71 && n >= 4 && spirv[i + 2] == 11 && spirv[i + 3] == builtin {
                return true;
            }
            i += n.max(1);
        }
        false
    }

    /// N22-PS4: a per-primitive pixel input (`PsInput::PRIMITIVE`) is a flat input at its Location decorated `PerPrimitiveEXT` (5271) in a SPIR-V 1.4 module with
    /// the `MeshShadingEXT` capability (5283) and `SPV_EXT_mesh_shader`; the same input without the mark is the SPIR-V 1.3 module it always was, with none of them.
    #[test]
    fn n22ps4_a_per_primitive_input_is_flat_perprimitive_in_a_spirv_1_4_module() {
        let words = [0xc8280200, 0xc8290201, 0xf800180f, 0x0b0b0b0a, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let count = |spirv: &[u32], op: u32, word: u32, at: usize| {
            let (mut n, mut i) = (0, 5);
            while i < spirv.len() {
                let len = ((spirv[i] >> 16) as usize).max(1);
                n += usize::from(spirv[i] & 0xFFFF == op && spirv.get(i + at) == Some(&word));
                i += len;
            }
            n
        };
        let mut spec = ps_spec(&[(3 | PsInput::PRIMITIVE, true)]);
        assert!(uses_primitive_inputs(&spec));
        let marked = translate(&code, &plan, &spec).unwrap();
        assert_eq!(marked.spirv[1], 0x0001_0400, "SPIR-V 1.4");
        assert_eq!(count(&marked.spirv, 71, 5271, 2), 1, "one PerPrimitiveEXT decoration");
        assert_eq!(count(&marked.spirv, 17, 5283, 1), 1, "the MeshShadingEXT capability, once");
        assert_eq!(locations_of(&marked.spirv, 1), vec![3], "the Location without the mark");
        assert_eq!(input_locations(&marked.spirv), vec![(3, false, true)], "flat, and not per vertex");
        spec.ps_inputs = vec![PsInput { param: 3, flat: true, default: None }];
        assert!(!uses_primitive_inputs(&spec));
        let plain = translate(&code, &plan, &spec).unwrap();
        assert_eq!(plain.spirv[1], 0x0001_0300, "SPIR-V 1.3");
        assert_eq!((count(&plain.spirv, 71, 5271, 2), count(&plain.spirv, 17, 5283, 1)), (0, 0));
        assert_eq!(input_locations(&plain.spirv), vec![(3, false, true)]);
    }

    /// N22-PS4: the per-primitive marks are words of the stage (`o` of the vertex stage, `a` of the pixel stage's inputs), read back, and a stage without one has the
    /// words and the hash it had.
    #[test]
    fn n22ps4_per_primitive_marks_are_in_the_words_and_the_hash_only_when_set() {
        use super::semantic::PRIMITIVE_PARAM;
        let hash = |s: &Spec| {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut h);
            h.finish()
        };
        let mut vs = cs_spec([1, 1, 1]);
        vs.stage = Stage::MeshGs(MeshOut::Triangles);
        vs.out_semantics = vec![(1, 4), (2, 9)];
        let plain = vs.to_words();
        vs.out_semantics = vec![(1, 4), (2 | PRIMITIVE_PARAM, 9)];
        let marked = vs.to_words();
        assert_ne!(plain, marked);
        assert!(plain.contains("o1.4,2.9") && marked.contains("o1.4,130.9"), "{plain} / {marked}");
        assert_eq!(Spec::from_words(&marked).as_ref(), Some(&vs), "{marked}");
        let mut unmarked = vs.clone();
        unmarked.out_semantics = vec![(1, 4), (2, 9)];
        assert_ne!(hash(&unmarked), hash(&vs));
        let mut ps = ps_spec(&[(1, false), (2, true)]);
        let plain = ps.to_words();
        ps.ps_inputs[1].param |= PsInput::PRIMITIVE;
        let marked = ps.to_words();
        assert_ne!(plain, marked);
        assert_eq!(Spec::from_words(&marked).as_ref(), Some(&ps), "{marked}");
        assert_eq!(Spec::from_words(&plain).map(|s| s.ps_inputs.iter().map(PsInput::primitive).collect::<Vec<_>>()), Some(vec![false, false]));
    }

    /// An input chosen by presence (`PsInput::by_presence`) reads the vertex output at its Location and picks it or the
    /// constant by the presence dword; a constant input declares no input at all.
    #[test]
    fn an_input_chosen_by_presence_is_declared_and_selected() {
        // v_interp_p1_f32 v10, v0, attr0.z; v_interp_p2_f32 v10, v1, attr0.z; exp mrt0 v10 done vm; s_endpgm
        let words = [0xc8280200, 0xc8290201, 0xf800180f, 0x0b0b0b0a, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = ps_spec(&[(3, false)]);
        spec.ps_inputs = vec![PsInput::selected(3, false, 2)];
        let by_presence = translate(&code, &plan, &spec).unwrap();
        assert_eq!(locations_of(&by_presence.spirv, 1), vec![3]);
        let mut constant = spec.clone();
        constant.ps_inputs = vec![PsInput { param: 3, flat: false, default: Some(2) }];
        let constant = translate(&code, &plan, &constant).unwrap();
        assert!(locations_of(&constant.spirv, 1).is_empty());
        // The select (OpSelect, 169) is the presence's, and the constant has none.
        let selects = |w: &[u32]| { let (mut n, mut i) = (0, 5); while i < w.len() { n += usize::from(w[i] & 0xFFFF == 169); i += ((w[i] >> 16) as usize).max(1); } n };
        assert!(selects(&by_presence.spirv) > selects(&constant.spirv));
        assert_eq!(spec.ps_inputs[0].by_presence(), Some(2));
        assert_eq!(constant_of(&spec.ps_inputs[0]), None);
    }

    fn constant_of(i: &PsInput) -> Option<u8> {
        i.constant()
    }

    /// The vertex stage of the interface by semantic declares an output at every Location its list names: the exported
    /// semantics and, as zero, the others; with the one form's instance index counting from the first instance.
    #[test]
    fn a_vertex_stage_by_semantic_writes_every_location_of_its_list() {
        use super::semantic::ZERO_PARAM;
        let code = crate::decode_program(&[0xbf810000]).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = cs_spec([1, 1, 1]);
        spec.stage = Stage::Vertex;
        spec.out_semantics = vec![(ZERO_PARAM, 2), (ZERO_PARAM, 5)];
        let out = translate(&code, &plan, &spec).unwrap();
        assert_eq!(locations_of(&out.spirv, 3), vec![2, 5]);
        // The plain form reads no BaseInstance; the one form (clip planes) does, whatever its start-instance word.
        assert!(!has_builtin(&out.spirv, 4425));
        spec.clip_planes = true;
        assert!(has_builtin(&translate(&code, &plan, &spec).unwrap().spirv, 4425));
    }

    /// A 2D-array read of a 2D T# (`array_view_of_2d`): the stage translates with the image as the 2D-array dimension its instructions
    /// name, whatever the layout: a slice the code does not prove is 0 takes Vulkan's layer clamp, which a sample gets from its sampler
    /// (RDNA 2 ISA, Table 45: a 2D T# has no slice but its one layer; Vulkan, textures.adoc, layer selection), so there is no size
    /// query, no ring write and no branch for it, with the refusal ring or without, and a slice the code proves 0 changes nothing.
    #[test]
    fn a_2d_array_sample_of_a_2d_t_sharp_takes_the_samplers_layer_clamp() {
        let mut words = crate::analysis::TEXT_PS_2DA.to_vec();
        let at = words.iter().position(|&w| w == 0x7e224702).unwrap();
        let facts_of = |words: &[u32]| {
            let code = crate::decode_program(words).unwrap();
            let plan = crate::analysis::analyze(&code, 2, 0);
            let facts = mimg_facts(&code, &plan);
            (code, plan, facts)
        };
        let ops = |spirv: &[u32], op: u32| {
            let (mut i, mut n) = (5, 0);
            while i < spirv.len() {
                n += usize::from(spirv[i] & 0xFFFF == op);
                i += ((spirv[i] >> 16) as usize).max(1);
            }
            n
        };
        let translated_as = |code: &[Inst], plan: &Plan, bindless: bool, dim: ImageDim| {
            let mut spec = ps_spec(&[(1, false), (0, false)]);
            spec.user_sgprs = 2;
            spec.bindless = bindless;
            spec.resources = plan
                .resources
                .iter()
                .map(|r| match r.kind {
                    ResKind::Image => ResSpec::Image { dim, class: NumClass::Float, depth: false },
                    _ => ResSpec::Sampler,
                })
                .collect();
            translate(code, plan, &spec).unwrap()
        };
        const IMAGE_QUERY_SIZE_LOD: u32 = 103;
        // (A refusal site is a call of the module's refusal function: OpFunctionCall, opcode 57.)
        const ATOMIC_I_ADD: u32 = 57;
        // As the game has it, the slice is an interpolated attribute: not proven, and counted as a clamped slice.
        let (code, plan, facts) = facts_of(&words);
        assert_eq!(facts[&0].dims.iter().copied().collect::<Vec<_>>(), vec![5]);
        assert_eq!(facts[&0].slice_clamped, 2, "the two samples of the program");
        // The view is the same in every layout: no ring is asked for.
        assert!(array_view_of_2d(ImageDim::D2, &facts[&0]));
        // Not a 2D-array T#'s, a volume's or a plain 2D read's question.
        assert!(!array_view_of_2d(ImageDim::D3, &facts[&0]));
        assert!(!array_view_of_2d(ImageDim::D2Array, &facts[&0]));
        let mut mixed = facts[&0].clone();
        mixed.dims.insert(1);
        assert!(!array_view_of_2d(ImageDim::D2, &mixed), "a mixed DIM is no one-layer array");
        for (dim, bindless) in [(ImageDim::D2Array, true), (ImageDim::D2Array, false), (ImageDim::D2, true), (ImageDim::D2, false)] {
            let out = translated_as(&code, &plan, bindless, dim);
            assert!(out.bindings.iter().any(|b| matches!(b.kind, BindingKind::Image(_))));
            assert_eq!(ops(&out.spirv, IMAGE_QUERY_SIZE_LOD), 0, "the sampler clamps: no size query ({dim:?} {bindless})");
            assert_eq!(ops(&out.spirv, ATOMIC_I_ADD), 0, "no hole for the ring ({dim:?} {bindless})");
        }
        // v_mov_b32 v17, 0 for the v_rndne_f32: proven, so the slice is not counted and the form stays the view.
        words[at] = 0x7e220280;
        let (code, plan, facts) = facts_of(&words);
        assert_eq!(facts[&0].slice_clamped, 0);
        assert!(array_view_of_2d(ImageDim::D2, &facts[&0]));
        let proven = translated_as(&code, &plan, true, ImageDim::D2Array);
        assert_eq!((ops(&proven.spirv, IMAGE_QUERY_SIZE_LOD), ops(&proven.spirv, ATOMIC_I_ADD)), (0, 0));
    }

    /// A load, a store or an atomic through a 2D-array instruction (DIM 5) clamps the slice it does not prove is 0 to the view's layers
    /// (`mem::slice_clamp`; RDNA 2 ISA, Table 42: one address row for `load / store / atomics`, `x, y, slice`; Vulkan, textures.adoc,
    /// layer selection: "layer = clamp(RNE(coord), 0, layerCount - 1)"): on an array view one size query and two integer min/max, on a
    /// 2D resource (its one layer) nothing, on a proven slice nothing; never a ring write, in any layout; an atomic and a resource
    /// info are covered too.
    #[test]
    fn a_2d_array_load_store_and_atomic_clamp_the_slice_they_do_not_prove() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        // [v_mov_b32 v10, 0 when proven;] image_xxx v[4:7], v[8:10], s[0:7] dmask dim 2D-array ; s_endpgm
        let program = |name: &str, proven: bool, dmask: u32| {
            let mut words = Vec::new();
            if proven {
                words.push(0x7e140280);
            }
            words.extend([(0x3C << 26) | (op(MIMG, name) << 18) | (dmask << 8) | (5 << 3), 8 | 4 << 8, 0xBF81_0000]);
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 16, 0);
            (code, plan)
        };
        let translated = |code: &[Inst], plan: &Plan, dim: ImageDim, class: NumClass, ring: bool| {
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 16;
            spec.bindless = ring;
            spec.addresses = ring;
            spec.resources = plan.resources.iter().map(|r| if r.kind == ResKind::Image { ResSpec::Image { dim, class, depth: false } } else { ResSpec::Buffer { format: 0, dst_sel: 0 } }).collect();
            translate(code, plan, &spec).unwrap()
        };
        let ops = |spirv: &[u32], op: u32| {
            let (mut i, mut n) = (5, 0);
            while i < spirv.len() {
                n += usize::from(spirv[i] & 0xFFFF == op);
                i += ((spirv[i] >> 16) as usize).max(1);
            }
            n
        };
        const IMAGE_QUERY_SIZE: u32 = 104;
        const IMAGE_QUERY_SIZE_LOD: u32 = 103;
        // (A refusal site is a call of the module's refusal function: OpFunctionCall, opcode 57.)
        const ATOMIC_I_ADD: u32 = 57;
        let queries = |spirv: &[u32]| ops(spirv, IMAGE_QUERY_SIZE) + ops(spirv, IMAGE_QUERY_SIZE_LOD);
        // (instruction, dmask, the class of the image: an atomic needs a 32-bit integer one)
        for (name, dmask, class) in [("image_store", 0xF, NumClass::Float), ("image_load", 0xF, NumClass::Float), ("image_atomic_add", 0x1, NumClass::Uint)] {
            let (code, plan) = program(name, false, dmask);
            let f = &mimg_facts(&code, &plan)[&0];
            assert_eq!(f.slice_clamped, 1, "{name}");
            // A store and an atomic reach the image through a storage descriptor, a load through a sampled one (`MimgFacts::stored`).
            assert_eq!(f.stored, name != "image_load", "{name}");
            // The array view of a 2D T# (and a 2D-array T#): the same clamp, every layout, one size query and no ring write.
            assert!(array_view_of_2d(ImageDim::D2, f), "{name}");
            for ring in [true, false] {
                let array = translated(&code, &plan, ImageDim::D2Array, class, ring);
                assert_eq!((queries(&array.spirv), ops(&array.spirv, ATOMIC_I_ADD)), (1, 0), "{name} ring={ring}: a size query, no hole");
                // A 2D resource the code reads with the array DIM is its one layer: the slice is dropped, nothing to query.
                let one = translated(&code, &plan, ImageDim::D2, class, ring);
                assert_eq!((queries(&one.spirv), ops(&one.spirv, ATOMIC_I_ADD)), (0, 0), "{name} ring={ring}: one layer");
            }
            // A slice the code proves 0 (v_mov_b32 v10, 0) is not counted and changes nothing: no query, no clamp.
            let (code, plan) = program(name, true, dmask);
            let f = &mimg_facts(&code, &plan)[&0];
            assert_eq!(f.slice_clamped, 0, "{name}");
            assert!(array_view_of_2d(ImageDim::D2, f), "{name}");
            let proven = translated(&code, &plan, ImageDim::D2Array, class, true);
            assert_eq!((queries(&proven.spirv), ops(&proven.spirv, ATOMIC_I_ADD)), (0, 0), "{name} proven");
        }
        // The written image is queried without a level, a sampled one at its first level.
        let (code, plan) = program("image_store", false, 0xF);
        assert!(plan.resources[0].written);
        assert_eq!(ops(&translated(&code, &plan, ImageDim::D2Array, NumClass::Float, true).spirv, IMAGE_QUERY_SIZE), 1);
        let (code, plan) = program("image_load", false, 0xF);
        assert_eq!(ops(&translated(&code, &plan, ImageDim::D2Array, NumClass::Float, true).spirv, IMAGE_QUERY_SIZE_LOD), 1);
    }

    fn dims_facts(dims: &[u8]) -> MimgFacts {
        MimgFacts { dims: dims.iter().copied().collect(), ..Default::default() }
    }

    /// `declared_view`: every (T# dimension, MIMG DIM) pair of the hardware has the answer the Vulkan view rules give (VkImageViewCreateInfo valid
    /// usage and its image type and view type table): the T#'s own dimension where the code names it, else the one dimension the code names when a
    /// view of the T#'s image is of it, and none for the rest. The table is written out pair by pair; the function is checked against it for all
    /// 9 T# dimensions and all 8 DIM values, and `array_view_of_2d` is the one pair the earlier rule had.
    #[test]
    fn declared_view_follows_the_vulkan_view_rules_for_every_dimension_pair() {
        use ImageDim::*;
        let t_dims = [D1, D2, D3, Cube, CubeArray, D1Array, D2Array, D2Msaa, D2MsaaArray];
        // (T# dimension, DIM) -> the dimension the code reads it as, where it is not the T#'s own
        let promoted: &[(ImageDim, u8, ImageDim)] = &[
            (D2, 5, D2Array),
            (D2Array, 1, D2),
            (Cube, 1, D2),
            (CubeArray, 1, D2),
            (Cube, 5, D2Array),
            (CubeArray, 5, D2Array),
            (D2Array, 3, CubeArray),
            (D3, 1, D2),
            (D1Array, 0, D1),
            (D2MsaaArray, 6, D2Msaa),
            (D1, 4, D1Array),
            (D2Msaa, 7, D2MsaaArray),
        ];
        for dim in t_dims {
            for d in 0u8..8 {
                let f = dims_facts(&[d]);
                let want = if dims_of_mimg(d).contains(&dim) {
                    Some(dim)
                } else {
                    promoted.iter().find(|(from, code, _)| *from == dim && *code == d).map(|(_, _, to)| *to)
                };
                assert_eq!(declared_view(dim, &f), want, "T# {dim:?} DIM {d}");
                assert_eq!(array_view_of_2d(dim, &f), dim == D2 && d == 5, "T# {dim:?} DIM {d}");
            }
        }
        // No dimension named, or several of which none is the T#'s: none; several of which one is the T#'s: the T#'s (the extra array
        // coordinate of a 2D T# read with both DIMs clamps to its one layer).
        assert_eq!(declared_view(D2, &dims_facts(&[])), None);
        assert_eq!(declared_view(D2, &dims_facts(&[2, 5])), None);
        assert_eq!(declared_view(D2Array, &dims_facts(&[2, 4])), None);
        assert_eq!(declared_view(D2, &dims_facts(&[1, 5])), Some(D2));
        assert_eq!(declared_view(D2Array, &dims_facts(&[1, 5])), Some(D2Array));
        assert!(!array_view_of_2d(D2, &dims_facts(&[1, 5])));
        // Compute's own dimension is no view of a T#.
        assert_eq!(declared_view(D3OrD2, &dims_facts(&[1])), None);
    }

    /// `view_need`: what each allowed view asks of the image and the device, from the Vulkan valid usage lines it names.
    #[test]
    fn view_need_names_what_each_view_asks_of_the_image() {
        use ImageDim::*;
        // The image's own type allows these with no flag.
        for (from, to) in [(D2, D2Array), (D2Array, D2), (D1, D1Array), (D1Array, D1), (D2Msaa, D2MsaaArray), (D2MsaaArray, D2Msaa), (Cube, D2), (CubeArray, D2Array), (Cube, D2Array)] {
            assert_eq!(view_need(from, to), Some(ViewNeed::Plain), "{from:?} as {to:?}");
        }
        assert_eq!(view_need(D2Array, CubeArray), Some(ViewNeed::CubeCompatible));
        assert_eq!(view_need(D2Array, Cube), Some(ViewNeed::CubeCompatible));
        assert_eq!(view_need(D3, D2), Some(ViewNeed::TwoDOfThreeD));
        // A one-layer 2D image has no cube; the 1D family has no 2D or 3D view; a 3D image has no 2D-array view in a descriptor; nothing of
        // the 2D family is a volume or a line.
        for (from, to) in [(D2, Cube), (D2, CubeArray), (D1, D2), (D1Array, D2), (D1Array, D2Array), (D1, D3), (D3, D2Array), (D3, D1), (D2, D3), (D2, D1), (D2Array, D1Array), (D2Array, D3), (Cube, D3), (D2Msaa, D2), (D2, D2Msaa)] {
            assert_eq!(view_need(from, to), None, "{from:?} as {to:?}");
        }
        for d in [D1, D2, D3, Cube, CubeArray, D1Array, D2Array, D2Msaa, D2MsaaArray] {
            assert_eq!(view_need(d, d), Some(ViewNeed::Plain), "{d:?}");
        }
    }

    /// `view_source`: every pair `view_need` has no view for names the Vulkan line that says so, and every pair that has a view (or is the 3D
    /// as a 2D array, whose own refusal names its VUID) names none. All 9 T# dimensions against all 9.
    #[test]
    fn every_pair_with_no_view_has_a_vulkan_source_line() {
        use ImageDim::*;
        let all = [D1, D2, D3, Cube, CubeArray, D1Array, D2Array, D2Msaa, D2MsaaArray];
        let mut none = 0;
        for from in all {
            for to in all {
                match (view_need(from, to), view_source(from, to)) {
                    (Some(_), None) => {}
                    (None, None) => assert!((from, to) == (D3, D2Array), "{from:?} as {to:?} has no source line"),
                    (None, Some(line)) => {
                        none += 1;
                        assert!(line.contains("resources.txt") || line.contains("spirvenv.adoc"), "{from:?} as {to:?}: {line}");
                    }
                    (Some(_), Some(line)) => panic!("{from:?} as {to:?} has a view and a refusal line: {line}"),
                }
            }
        }
        assert_eq!(none, 81 - all.iter().map(|&f| all.iter().filter(|&&t| view_need(f, t).is_some()).count()).sum::<usize>() - 1);
        // The classes name their rule.
        assert!(view_source(D1, D2).unwrap().contains("Table 2"));
        assert!(view_source(D2, D1).unwrap().contains("1D"));
        assert!(view_source(D2, D3).unwrap().contains("3D"));
        assert!(view_source(D2Msaa, D2).unwrap().contains("08725"));
        assert!(view_source(D2Msaa, Cube).unwrap().contains("04972"));
        assert!(view_source(D3, CubeArray).unwrap().contains("01003"));
        assert!(view_source(D2, CubeArray).unwrap().contains("02961"));
    }

    /// A load, a store or an atomic through a 1D-array instruction (DIM 4) or a multisampled 2D-array one (DIM 7) clamps the slice it does not prove is 0
    /// as the 2D-array one does (`mem::clamped_slice`; RDNA 2 ISA, Table 42 rows "1D Array: x, slice" and "2D Array MSAA: x, y, slice, fragid"): one size query on
    /// the array view (a level-less one for a multisampled image, which `OpImageQuerySizeLod` does not accept), nothing on the non-array resource (its one
    /// layer) and nothing on a slice the code proves 0 (the analysis proves it for DIM 4, 5 and 7); never a ring write.
    #[test]
    fn a_1d_array_and_a_multisampled_array_instruction_clamp_the_slice_they_do_not_prove() {
        use crate::tables::*;
        let op = |t: &[(u16, &str)], n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        // image_xxx v[4:7], v[8:..], s[0:7] dmask dim ; the slice is v9 of the 1D array (x, slice) and v10 of the 2D MSAA array (x, y, slice, fragid)
        let program = |name: &str, dim: u32, proven: Option<u32>| {
            let mut words = Vec::new();
            if let Some(reg) = proven {
                words.push(0x7e000280 | (reg << 17));
            }
            words.extend([(0x3C << 26) | (op(MIMG, name) << 18) | (0xF << 8) | (dim << 3), 8 | 4 << 8, 0xBF81_0000]);
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 16, 0);
            (code, plan)
        };
        let translated = |code: &[Inst], plan: &Plan, dim: ImageDim, ring: bool| {
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 16;
            spec.bindless = ring;
            spec.addresses = ring;
            spec.resources = plan.resources.iter().map(|r| if r.kind == ResKind::Image { ResSpec::Image { dim, class: NumClass::Float, depth: false } } else { ResSpec::Buffer { format: 0, dst_sel: 0 } }).collect();
            translate(code, plan, &spec).unwrap()
        };
        let ops = |spirv: &[u32], op: u32| {
            let (mut i, mut n) = (5, 0);
            while i < spirv.len() {
                n += usize::from(spirv[i] & 0xFFFF == op);
                i += ((spirv[i] >> 16) as usize).max(1);
            }
            n
        };
        const IMAGE_QUERY_SIZE: u32 = 104;
        const IMAGE_QUERY_SIZE_LOD: u32 = 103;
        const ATOMIC_I_ADD: u32 = 57;
        // (DIM, the array dimension it names, the one it is a view of, the register of its slice)
        for (dim, array, plain, slice_reg) in [(4u32, ImageDim::D1Array, ImageDim::D1, 9u32), (7, ImageDim::D2MsaaArray, ImageDim::D2Msaa, 10)] {
            for name in ["image_store", "image_load"] {
                let (code, plan) = program(name, dim, None);
                let f = &mimg_facts(&code, &plan)[&0];
                assert_eq!(f.slice_clamped, 1, "{name} DIM {dim}");
                assert_eq!(declared_view(plain, f), Some(array), "{name} DIM {dim}");
                for ring in [true, false] {
                    let out = translated(&code, &plan, array, ring);
                    let (plain_size, lod_size) = (ops(&out.spirv, IMAGE_QUERY_SIZE), ops(&out.spirv, IMAGE_QUERY_SIZE_LOD));
                    // A written image, and a multisampled one, is queried without a level; a sampled one at its first.
                    let level_free = name == "image_store" || dim == 7;
                    assert_eq!((plain_size, lod_size, ops(&out.spirv, ATOMIC_I_ADD)), (usize::from(level_free), usize::from(!level_free), 0), "{name} DIM {dim} ring={ring}");
                    let one = translated(&code, &plan, plain, ring);
                    assert_eq!((ops(&one.spirv, IMAGE_QUERY_SIZE), ops(&one.spirv, IMAGE_QUERY_SIZE_LOD)), (0, 0), "{name} DIM {dim} ring={ring}: one layer");
                }
                // The slice register set to 0 first: the analysis proves a slice 0 for DIM 4 (address component 1), DIM 5 and DIM 7 (component 2)
                // (`analysis::slice_component`, RDNA 2 ISA Table 42), so the slice is not clamped and the code makes no size query for it, ring or no ring.
                let (code, plan) = program(name, dim, Some(slice_reg));
                let f = &mimg_facts(&code, &plan)[&0];
                assert_eq!(f.slice_clamped, 0, "{name} DIM {dim} proven by the analysis");
                for ring in [true, false] {
                    let out = translated(&code, &plan, array, ring);
                    assert_eq!(ops(&out.spirv, IMAGE_QUERY_SIZE) + ops(&out.spirv, IMAGE_QUERY_SIZE_LOD), 0, "{name} DIM {dim} ring={ring}: the proven slice needs no size query");
                }
            }
        }
    }

    /// `declared_view_offered`: the device's features decide the views that need one, by a made-up report that says the same on any card; the refusals
    /// have their names; a view of the image's own type or a plain one needs nothing of the device.
    #[test]
    fn declared_view_offered_asks_the_device_only_where_a_view_needs_a_feature() {
        use ImageDim::*;
        let none = ViewOffer::default();
        let all = ViewOffer { cube_array: true, sampled_2d_of_3d: true, storage_2d_of_3d: true };
        let sampled = |dims: &[u8]| dims_facts(dims);
        let stored = |dims: &[u8]| MimgFacts { stored: true, ..dims_facts(dims) };
        // Nothing asked of the device.
        for (dim, d, to) in [(D2, 5u8, D2Array), (D2Array, 1, D2), (Cube, 1, D2), (CubeArray, 5, D2Array), (D1Array, 0, D1), (D2MsaaArray, 6, D2Msaa), (D2, 1, D2), (D3, 2, D3)] {
            for offer in [none, all] {
                assert_eq!(declared_view_offered(dim, &sampled(&[d]), &offer), Ok(to), "{dim:?} DIM {d}");
            }
        }
        // A 3D image as 2D: the feature of the descriptor the stage uses.
        let (sampled_only, storage_only) = (ViewOffer { sampled_2d_of_3d: true, ..none }, ViewOffer { storage_2d_of_3d: true, ..none });
        assert_eq!(declared_view_offered(D3, &sampled(&[1]), &none), Err(ViewRefusal::SampledTwoDOfThreeDUnoffered));
        assert_eq!(declared_view_offered(D3, &sampled(&[1]), &storage_only), Err(ViewRefusal::SampledTwoDOfThreeDUnoffered));
        assert_eq!(declared_view_offered(D3, &sampled(&[1]), &sampled_only), Ok(D2));
        assert_eq!(declared_view_offered(D3, &stored(&[1]), &none), Err(ViewRefusal::StorageTwoDOfThreeDUnoffered));
        assert_eq!(declared_view_offered(D3, &stored(&[1]), &sampled_only), Err(ViewRefusal::StorageTwoDOfThreeDUnoffered));
        assert_eq!(declared_view_offered(D3, &stored(&[1]), &storage_only), Ok(D2));
        assert_eq!(declared_view_offered(D3, &stored(&[1]), &all), Ok(D2));
        // A cube array view of a 2D-array image: imageCubeArray.
        assert_eq!(declared_view_offered(D2Array, &sampled(&[3]), &none), Err(ViewRefusal::CubeArrayUnoffered));
        assert_eq!(declared_view_offered(D2Array, &sampled(&[3]), &ViewOffer { cube_array: true, ..none }), Ok(CubeArray));
        // An array of a non-array image: the 1D and the multisampled 2D one, whose slice the translation clamps as the 2D one's (`mem::clamped_slice`).
        assert_eq!(declared_view_offered(D1, &sampled(&[4]), &none), Ok(D1Array));
        assert_eq!(declared_view_offered(D2Msaa, &sampled(&[7]), &none), Ok(D2MsaaArray));
        // No view: the named source of each pair (`view_source`); a 3D image as a 2D array has its own name.
        assert_eq!(declared_view_offered(D1Array, &sampled(&[1]), &all), Err(ViewRefusal::NoView));
        assert_eq!(declared_view_offered(D3, &sampled(&[5]), &all), Err(ViewRefusal::TwoDArrayOfThreeD));
        assert_eq!(declared_view_offered(D2, &sampled(&[2]), &all), Err(ViewRefusal::NoView));
        assert_eq!(declared_view_offered(D2, &sampled(&[]), &all), Err(ViewRefusal::NoView));
        // The names are distinct and print as the census rows.
        let names = [ViewRefusal::NoView, ViewRefusal::TwoDArrayOfThreeD, ViewRefusal::CubeArrayUnoffered, ViewRefusal::SampledTwoDOfThreeDUnoffered, ViewRefusal::StorageTwoDOfThreeDUnoffered].map(ViewRefusal::name);
        assert!(names.iter().all(|n| n.starts_with("image_view_")));
        assert_eq!(names.iter().collect::<std::collections::BTreeSet<_>>().len(), names.len());
    }

    /// Two attributes on one parameter, one read per vertex and one flat (ps
    /// 0x139d9a6500, World 4-1's cliffs: input_cntl [0x0 0x401 0x401
    /// 0x402]): one per-vertex input at that location, none flat.
    #[test]
    fn shared_parameter_has_one_input() {
        // v_interp_mov_f32 v5, p0, attr1.w; v_interp_mov_f32 v8, p10, attr1.w;
        // v_interp_mov_f32 v11, p20, attr1.w; v_interp_mov_f32 v22, p0, attr2.x;
        // v_interp_p1_f32 v10, v0, attr0.z; v_interp_p2_f32 v10, v1, attr0.z;
        // v_interp_mov_f32 v9, p0, attr3.x; v_interp_mov_f32 v12, p10, attr3.x;
        // exp mrt0 v5, v8, v11, v22 done vm; s_endpgm
        let words = [
            0xc8160702, 0xc8220700, 0xc82e0701, 0xc85a0802, 0xc8280200, 0xc8290201, 0xc8260c02, 0xc8320c00, 0xf800180f, 0x160b0805, 0xbf810000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let spec = ps_spec(&[(0, false), (1, true), (1, true), (2, true)]);
        assert_eq!(per_vertex_locations(&code, &spec).into_iter().collect::<Vec<_>>(), vec![1, 2]);
        let plan = crate::analysis::analyze(&code, 0, 0);
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        assert_eq!(input_locations(&out.spirv), vec![(0, false, false), (1, true, false), (2, true, false)]);
    }

    /// The same program without fragment barycentrics (`Spec::bary_gs`): each
    /// per-vertex location's three values as flat inputs (vertex 0's at the
    /// location, 1's and 2's at free ones), then the barycentrics.
    #[test]
    fn per_vertex_from_geometry_shader() {
        let words = [
            0xc8160702, 0xc8220700, 0xc82e0701, 0xc85a0802, 0xc8280200, 0xc8290201, 0xc8260c02, 0xc8320c00, 0xf800180f, 0x160b0805, 0xbf810000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let mut spec = ps_spec(&[(0, false), (1, true), (1, true), (2, true)]);
        spec.barycentric = false;
        spec.bary_gs = true;
        let plan = crate::analysis::analyze(&code, 0, 0);
        let out = translate(&code, &plan, &spec).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        let io = out.bary_gs.clone().expect("geometry shader inputs");
        assert_eq!(io, gs::BaryIo { per_vertex: vec![(1, [3, 4]), (2, [5, 6])], bary: [7, 8] });
        let flat = |l| (l, false, true);
        assert_eq!(input_locations(&out.spirv), vec![(0, false, false), flat(1), flat(2), flat(3), flat(4), flat(5), flat(6), (7, false, false), (8, false, false)]);
        assert!(!out.spirv.windows(2).any(|w| w[0] & 0xFFFF == 17 && w[1] == 5284), "no FragmentBarycentricKHR capability");
        // The geometry shader for it, with a vertex stage writing 0..=2.
        let g = gs::bary_gs(0b111, out.in_mask, &io, false, false);
        assert_eq!(rspirv::dr::load_words(&g).expect("parses").entry_points[0].operands.len() - 3, 2 + 3 + 1 + 6 + 2);
        // `RDNA_GS_DUMP=<dir>`: both stages written there for spirv-val.
        if let Some(dir) = std::env::var_os("RDNA_GS_DUMP") {
            let dir = std::path::PathBuf::from(dir);
            for (name, w) in [("bary_ps.spv", &out.spirv), ("bary_ps_gs.spv", &g)] {
                std::fs::write(dir.join(name), w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()).expect("written");
            }
        }
    }

    fn count_ops(spirv: &[u32], op: spirv::Op) -> usize {
        let mut loader = rspirv::dr::Loader::new();
        rspirv::binary::parse_words(spirv, &mut loader).unwrap();
        loader.module().functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).filter(|i| i.class.opcode == op).count()
    }

    /// The pixel stage's input words (`Spec::ps_words`) are words and hash of their own only when not the default, and read back.
    #[test]
    fn ps_words_are_part_of_the_words_and_hash_only_when_set() {
        use std::hash::{Hash, Hasher};
        let hash = |s: &Spec| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut h);
            h.finish()
        };
        let plain = ps_spec(&[(0, false), (1, true), (2, false)]);
        assert!(plain.ps_words.is_default() && !plain.to_words().split_whitespace().any(|w| w.starts_with('p')));
        for words in [
            PsWords { pos_ulc: true, cyl_wrap: Vec::new(), ..PsWords::default() },
            PsWords { pos_ulc: false, cyl_wrap: vec![0xF, 0, 5], ..PsWords::default() },
            PsWords { pos_ulc: true, cyl_wrap: vec![3, 0, 0], ..PsWords::default() },
            PsWords { front_all_bits: true, ..PsWords::default() },
            PsWords { pos_ulc: true, front_all_bits: true, cyl_wrap: vec![0, 9], ..PsWords::default() },
            PsWords { sprite: vec![0, SPRITE_ON | SPRITE_TOP_1 | 2 | 3 << 3 | 4 << 6 | 1 << 9, 0], ..PsWords::default() },
            PsWords { sprite: vec![SPRITE_ON | 0x4 << 0], passthrough: vec![0, 2], ..PsWords::default() },
            PsWords { passthrough: vec![0, 1, 2], ..PsWords::default() },
            PsWords { cyl_wrap: vec![3, 0, 0], passthrough: vec![0, 2, 1], pos_ulc: true, ..PsWords::default() },
        ] {
            let mut s = plain.clone();
            s.ps_words = words.clone();
            let w = s.to_words();
            assert_eq!(Spec::from_words(&w).as_ref(), Some(&s), "{w}");
            assert_ne!(w, plain.to_words());
            assert_ne!(hash(&s), hash(&plain), "{words:?}");
        }
        // No wrapped channel and no corner: the words and the hash it always had.
        let mut zeros = plain.clone();
        zeros.ps_words.cyl_wrap = vec![0, 0, 0];
        assert!(zeros.ps_words.is_default());
        assert_eq!(zeros.to_words(), plain.to_words());
        assert_eq!(hash(&zeros), hash(&plain));
        assert_eq!(Spec::from_words(&format!("{} p0.-", plain.to_words())), None);
        // A passthrough field of zeros is the default, and a form past 2 names none.
        assert_eq!(Spec::from_words(&format!("{} p0.-.00", plain.to_words())), None);
        assert_eq!(Spec::from_words(&format!("{} p0.-.3", plain.to_words())), None);
        assert_eq!(Spec::from_words(&format!("{} p0.-.-.0000", plain.to_words())), None);
        assert_eq!(Spec::from_words(&format!("{} p0.-.-.800", plain.to_words())), None);
    }

    /// POS_FLOAT_ULC 1 (`PsWords::pos_ulc`): POS_X_FLOAT and POS_Y_FLOAT (SPI_PS_INPUT_ADDR bits 8 and 9) are FragCoord minus a half
    /// (one subtract each), the depth (bit 10) and every other input are not; 0 is the module the translation always built.
    #[test]
    fn pos_float_ulc_puts_the_upper_left_corner_in_the_position_vgprs() {
        // v_mov_b32 v7, v0; v_mov_b32 v7, v1; v_mov_b32 v7, v2; s_endpgm (reads the first three input VGPRs)
        let words = [0x7e0e0300, 0x7e0e0301, 0x7e0e0302, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let subs = |addr: u32, ulc: bool| {
            let mut spec = ps_spec(&[]);
            spec.ps_input_addr = addr;
            spec.ps_words.pos_ulc = ulc;
            let out = translate(&code, &plan, &spec).unwrap();
            (count_ops(&out.spirv, spirv::Op::FSub), out.spirv)
        };
        for (addr, want) in [(0x100u32, 1usize), (0x200, 1), (0x300, 2), (0x700, 2), (0x400, 0), (0x2, 0)] {
            let (n, _) = subs(addr, true);
            let (base, _) = subs(addr, false);
            assert_eq!(n, base + want, "{addr:#x}");
        }
        // A program with neither position input is the same module with the word set.
        assert_eq!(subs(0x402, true).1, subs(0x402, false).1);
        assert_ne!(subs(0x300, true).1, subs(0x300, false).1);
    }

    /// The 32-bit constants of a module, as `(float?, bits)` for each OpConstant of type f32 or u32.
    fn constants(spirv: &[u32]) -> Vec<u32> {
        let mut loader = rspirv::dr::Loader::new();
        rspirv::binary::parse_words(spirv, &mut loader).unwrap();
        loader
            .module()
            .types_global_values
            .iter()
            .filter(|i| i.class.opcode == spirv::Op::Constant)
            .filter_map(|i| match i.operands.first() {
                Some(rspirv::dr::Operand::LiteralBit32(v)) => Some(*v),
                _ => None,
            })
            .collect()
    }

    /// FRONT_FACE_ALL_BITS (`PsWords::front_all_bits`): the front face VGPR (SPI_PS_INPUT_ADDR bit 12) is the float sign (+1.0 front,
    /// -1.0 back) at value 0 and all ones (front) or zero (back) at value 1, one select either way; a program without bit 12 is the same
    /// module with the word set (must change nothing).
    #[test]
    fn front_face_all_bits_gives_each_value_its_own_form() {
        // v_mov_b32 v7, v0; s_endpgm: the first input VGPR, which is the front face when it is the only input.
        let words = [0x7e0e0300, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let module = |addr: u32, all: bool| {
            let mut spec = ps_spec(&[]);
            spec.ps_input_addr = addr;
            spec.ps_words.front_all_bits = all;
            translate(&code, &plan, &spec).unwrap().spirv
        };
        let (one, minus_one, all_ones) = (1.0f32.to_bits(), (-1.0f32).to_bits(), u32::MAX);
        let float_form = module(0x1000, false);
        let int_form = module(0x1000, true);
        let c0 = constants(&float_form);
        assert!(c0.contains(&one) && c0.contains(&minus_one) && !c0.contains(&all_ones), "value 0: the float sign");
        let c1 = constants(&int_form);
        assert!(c1.contains(&all_ones) && !c1.contains(&minus_one), "value 1: every bit the facing");
        assert_eq!(count_ops(&float_form, spirv::Op::Select), count_ops(&int_form, spirv::Op::Select), "one select either way");
        assert_ne!(float_form, int_form);
        // The default words are the module the translation always built.
        let mut plain = ps_spec(&[]);
        plain.ps_input_addr = 0x1000;
        assert_eq!(translate(&code, &plan, &plain).unwrap().spirv, float_form);
        // No front face VGPR in the input address: the word changes nothing.
        for addr in [0x2u32, 0x402, 0x302] {
            assert_eq!(module(addr, true), module(addr, false), "{addr:#x}");
        }
    }

    /// CYL_WRAP (`PsWords::cyl_wrap`): a wrapped smooth interpolant is read from the per-vertex values (location 0 becomes a
    /// PerVertexKHR input) and each vertex's value is taken the shorter way round (two compares and two selects per channel read); an
    /// unwrapped interpolant and a flat one are as they were; a device without per-vertex values refuses by name.
    #[test]
    fn cyl_wrap_interpolates_from_per_vertex_values_and_refuses_without_them() {
        let words = [
            0xc8160702, 0xc8220700, 0xc82e0701, 0xc85a0802, 0xc8280200, 0xc8290201, 0xc8260c02, 0xc8320c00, 0xf800180f, 0x160b0805, 0xbf810000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = ps_spec(&[(0, false), (1, true), (1, true), (2, true)]);
        let plain = translate(&code, &plan, &spec).unwrap();
        assert_eq!(input_locations(&plain.spirv), vec![(0, false, false), (1, true, false), (2, true, false)]);
        assert_eq!(count_ops(&plain.spirv, spirv::Op::FOrdGreaterThan), 0);
        // Every channel of attribute 0 wraps.
        spec.ps_words.cyl_wrap = vec![0xF, 0, 0, 0];
        assert_eq!(per_vertex_locations(&code, &spec).into_iter().collect::<Vec<_>>(), vec![0, 1, 2]);
        let wrapped = translate(&code, &plan, &spec).unwrap();
        assert_eq!(input_locations(&wrapped.spirv), vec![(0, true, false), (1, true, false), (2, true, false)]);
        assert!(count_ops(&wrapped.spirv, spirv::Op::FOrdGreaterThan) > 0 && count_ops(&wrapped.spirv, spirv::Op::FOrdLessThan) > 0);
        // A wrapped flat interpolant (attribute 1 reads location 1 flat): no wrap, the module is the plain one.
        let mut flat = ps_spec(&[(0, false), (1, true), (1, true), (2, true)]);
        flat.ps_words.cyl_wrap = vec![0, 0xF, 0xF, 0xF];
        assert_eq!(translate(&code, &plan, &flat).unwrap().spirv, plain.spirv);
        // Only channels whose bit is set wrap (the program reads channel 2 of attribute 0): bit 2 alone wraps as the full mask does; the
        // other bits leave the channel unwrapped, though the location is still read per vertex.
        let with = |mask: u8| {
            let mut s = ps_spec(&[(0, false), (1, true), (1, true), (2, true)]);
            s.ps_words.cyl_wrap = vec![mask, 0, 0, 0];
            translate(&code, &plan, &s).unwrap()
        };
        let gt = |o: &Output| count_ops(&o.spirv, spirv::Op::FOrdGreaterThan);
        assert_eq!(gt(&with(0b0100)), gt(&wrapped));
        let other = with(0b1011);
        assert_eq!(gt(&other), 0);
        assert_eq!(input_locations(&other.spirv), vec![(0, true, false), (1, true, false), (2, true, false)]);
        // Without VK_KHR_fragment_shader_barycentric: refused by name.
        spec.barycentric = false;
        assert_eq!(translate(&code, &plan, &spec).err().as_deref(), Some(CYL_WRAP_UNOFFERED));
        // Through the geometry stage (`Spec::bary_gs`, locations free for it): taken, the per-vertex values are three flat inputs of each location.
        spec.bary_gs = true;
        let through_gs = translate(&code, &plan, &spec).unwrap();
        assert!(through_gs.bary_gs.is_some());
        assert_ne!(through_gs.spirv, plain.spirv);
        assert!(count_ops(&through_gs.spirv, spirv::Op::FOrdGreaterThan) > 0);
        // ... and refused by name when the locations do not fit: no faceted fallback.
        let mut crowded = ps_spec(&(0..28).map(|p| (p, p != 0)).collect::<Vec<_>>());
        crowded.barycentric = false;
        crowded.bary_gs = true;
        crowded.ps_words.cyl_wrap = vec![0xF];
        let mut crowded_code: Vec<u32> = (1..28u32).map(|a| 0xc816_0002 | a << 10).collect();
        crowded_code.extend([0xc828_0200, 0xc829_0201, 0xbf81_0000]);
        let crowded_code = crate::decode_program(&crowded_code).unwrap();
        let crowded_plan = crate::analysis::analyze(&crowded_code, 0, 0);
        assert_eq!(translate(&crowded_code, &crowded_plan, &crowded).err().as_deref(), Some(CYL_WRAP_UNOFFERED));
    }

    /// OFFSET bit 5 of SPI_PS_INPUT_CNTL (`PsWords::passthrough`, RADV "Force parameter cache to be read in passthrough mode"): the input is each
    /// vertex's raw value. `v_interp_mov` of P10 or P20 is vertex 1's or 2's value (an interpolated input gives its difference from vertex 0),
    /// `v_interp_p1` is P10 * S + P0 and `v_interp_p2` P20 * S + D with S the instruction's own VGPR (no barycentric weights of the
    /// built-in), the location is read per vertex, and a device without per-vertex values refuses by name. An ordinary input is as it was.
    #[test]
    fn passthrough_inputs_read_each_vertexs_raw_value() {
        // v_interp_mov_f32 v5 = P10 of attribute 0 x (vsrc 0), then the two steps of an interpolation of attribute 0 z.
        let mov = crate::decode_program(&[0xc816_0000, 0xbf81_0000]).unwrap();
        let steps = crate::decode_program(&[0xc828_0200, 0xc829_0201, 0xbf81_0000]).unwrap();
        let ext = |o: &Output| count_ops(&o.spirv, spirv::Op::ExtInst);
        for (code, differs) in [(&mov, spirv::Op::FSub), (&steps, spirv::Op::ExtInst)] {
            let plan = crate::analysis::analyze(code, 0, 0);
            let mut spec = ps_spec(&[(0, false)]);
            let plain = translate(code, &plan, &spec).unwrap();
            // The default words are the plain form (must change nothing): a zero entry is no passthrough.
            spec.ps_words.passthrough = vec![0];
            assert_eq!(translate(code, &plan, &spec).unwrap().spirv, plain.spirv);
            for form in [1u8, 2] {
                spec.ps_words.passthrough = vec![form];
                assert_eq!(per_vertex_locations(code, &spec).into_iter().collect::<Vec<_>>(), vec![0]);
                let raw = translate(code, &plan, &spec).unwrap();
                assert_eq!(input_locations(&raw.spirv), vec![(0, true, false)], "location 0 is read per vertex");
                assert_ne!(raw.spirv, plain.spirv);
                if differs == spirv::Op::FSub {
                    assert!(count_ops(&plain.spirv, spirv::Op::FSub) > 0 && count_ops(&raw.spirv, spirv::Op::FSub) == 0, "raw vertex 1, not P10 = v1 - v0");
                } else {
                    // Two fused multiply-adds (one per step), no more: the plain form is the fixed-function interpolation, none at all.
                    assert_eq!((ext(&plain), ext(&raw)), (0, 2));
                }
                // The raw value of each vertex is the input on every route: through the geometry stage too, refused by name with neither.
                let mut gs = spec.clone();
                gs.barycentric = false;
                gs.bary_gs = true;
                assert!(translate(code, &plan, &gs).unwrap().bary_gs.is_some());
                gs.bary_gs = false;
                assert_eq!(translate(code, &plan, &gs).err().as_deref(), Some(PASSTHROUGH_UNOFFERED));
            }
            // Words: the passthrough form is a word of its own, read back equal, and a different key from the plain one.
            let mut s = ps_spec(&[(0, false)]);
            s.ps_words.passthrough = vec![2];
            assert_eq!(Spec::from_words(&s.to_words()).unwrap().ps_words, s.ps_words);
            assert_ne!(s.to_words(), ps_spec(&[(0, false)]).to_words());
        }
        // Crowded locations: no free locations for the geometry-stage route, no faceted fallback.
        let mut codes: Vec<u32> = (1..28u32).map(|a| 0xc816_0002 | a << 10).collect();
        codes.extend([0xc828_0200, 0xc829_0201, 0xbf81_0000]);
        let code = crate::decode_program(&codes).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut crowded = ps_spec(&(0..28).map(|p| (p, p != 0)).collect::<Vec<_>>());
        crowded.barycentric = false;
        crowded.bary_gs = true;
        crowded.ps_words.passthrough = vec![1];
        assert_eq!(translate(&code, &plan, &crowded).err().as_deref(), Some(PASSTHROUGH_UNOFFERED));
    }

    /// SPI_PS_INPUT_CNTL.PT_SPRITE_TEX with SPI_INTERP_CONTROL_0 (`PsWords::sprite`): each channel is 0.0, 1.0, the point coordinate's s, its t (or
    /// 1 - t with PNT_SPRITE_TOP_1) or, for SEL_NONE, the input's own value; PointCoord (BuiltIn 16) is declared only for a stage with a sprite
    /// input that reads it, and the input at its location only when a channel keeps its own value. An ordinary input is as it was.
    #[test]
    fn point_sprite_channels_are_overridden_by_the_point_coordinate() {
        const POINT_COORD: u32 = 16;
        // The two steps of an interpolation of attribute 0 z (channel 2).
        let code = crate::decode_program(&[0xc828_0200, 0xc829_0201, 0xbf81_0000]).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let plain_spec = ps_spec(&[(0, false)]);
        let plain = translate(&code, &plan, &plain_spec).unwrap();
        assert_eq!(input_locations(&plain.spirv).len(), 1);
        assert!(!has_builtin(&plain.spirv, POINT_COORD));
        // A zero entry is no sprite: the plain module (must change nothing).
        let mut zero = plain_spec.clone();
        zero.ps_words.sprite = vec![0];
        assert_eq!(translate(&code, &plan, &zero).unwrap().spirv, plain.spirv);
        let words = |sel: u16, top: bool| SPRITE_ON | if top { SPRITE_TOP_1 } else { 0 } | sel << 6;
        for top in [false, true] {
            for sel in 0..5u16 {
                let mut spec = plain_spec.clone();
                spec.ps_words.sprite = vec![words(sel, top)];
                let out = translate(&code, &plan, &spec).unwrap();
                assert_eq!(has_builtin(&out.spirv, POINT_COORD), sel == 2 || sel == 3, "sel {sel}");
                assert_eq!(input_locations(&out.spirv).len(), usize::from(sel == SPRITE_SEL_NONE), "sel {sel}: the input's own value is read for NONE only");
                // t counts from the bottom with TOP_1: one subtraction (1 - t) in each of the two interpolation steps, none otherwise.
                let subs = count_ops(&out.spirv, spirv::Op::FSub);
                assert_eq!(subs, 2 * usize::from(sel == 3 && top), "sel {sel} top {top}");
                if sel != SPRITE_SEL_NONE {
                    assert_ne!(out.spirv, plain.spirv);
                }
            }
            // The other channels of the word are not the program's channel: channel 2 reads its own override whatever they hold.
            let mut a = plain_spec.clone();
            a.ps_words.sprite = vec![words(2, top) | 3 | 1 << 3];
            let mut b = plain_spec.clone();
            b.ps_words.sprite = vec![words(2, top)];
            assert_eq!(translate(&code, &plan, &a).unwrap().spirv, translate(&code, &plan, &b).unwrap().spirv);
        }
        // SEL_NONE on every channel (the word RADV writes with the overrides off): the plain module apart from nothing.
        let mut none = plain_spec.clone();
        none.ps_words.sprite = vec![SPRITE_ON | 4 | 4 << 3 | 4 << 6 | 4 << 9];
        assert_eq!(translate(&code, &plan, &none).unwrap().spirv, plain.spirv);
        // An override code past 4 is no code.
        let mut bad = plain_spec.clone();
        bad.ps_words.sprite = vec![words(5, false)];
        assert!(translate(&code, &plan, &bad).is_err());
    }

    /// Execution modes (OpExecutionMode operands after the entry point) of a
    /// SPIR-V module.
    fn execution_modes(spirv: &[u32]) -> Vec<u32> {
        let mut out = Vec::new();
        let mut i = 5;
        while i < spirv.len() {
            let (n, op) = ((spirv[i] >> 16) as usize, spirv[i] & 0xFFFF);
            if op == 16 && n >= 3 {
                out.push(spirv[i + 2]);
            }
            i += n.max(1);
        }
        out
    }

    /// DEPTH_BEFORE_SHADER (`Spec::early_tests`) makes the fragment shader
    /// declare EarlyFragmentTests (mode 9), only when asked.
    #[test]
    fn early_fragment_tests() {
        // The pixel shader of shared_parameter_has_one_input (mrt0 export).
        let words = [
            0xc8160702, 0xc8220700, 0xc82e0701, 0xc85a0802, 0xc8280200, 0xc8290201, 0xc8260c02, 0xc8320c00, 0xf800180f, 0x160b0805, 0xbf810000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = ps_spec(&[(0, false), (1, true), (1, true), (2, true)]);
        let late = translate(&code, &plan, &spec).unwrap();
        assert!(!execution_modes(&late.spirv).contains(&9));
        spec.early_tests = true;
        let early = translate(&code, &plan, &spec).unwrap();
        assert!(execution_modes(&early.spirv).contains(&9));
        // Allowed by the draw's state (`early_ok`): a program that writes no
        // memory tests early; one with a store does not.
        spec.early_tests = false;
        spec.early_ok = true;
        let allowed = translate(&code, &plan, &spec).unwrap();
        assert!(execution_modes(&allowed.spirv).contains(&9));
        assert!(!writes_memory(&code));
        // buffer_store_dword v1, v0, s[0:3], 0 idxen; s_endpgm
        let store = crate::decode_program(&[0xE0702000, 0x80000100, 0xbf810000]).unwrap();
        assert!(writes_memory(&store));
    }

    /// A declared order of the tests (`Spec::tests_declare`): each form puts its own execution mode in the module of a program that
    /// writes memory (and the extension the second one needs), none puts neither; the declaration is in the spec's words and hash (so
    /// in the store key) and a program that exports depth refuses it by name.
    #[test]
    fn declared_tests_are_in_the_module_the_words_and_the_hash() {
        use std::hash::{Hash, Hasher};
        // buffer_store_dword v1, v0, s[0:3], 0 idxen; s_endpgm
        let store = crate::decode_program(&[0xE0702000, 0x80000100, 0xbf810000]).unwrap();
        assert!(writes_memory(&store));
        let plan = crate::analysis::analyze(&store, 0, 0);
        let mut spec = ps_spec(&[]);
        let hash = |s: &Spec| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut h);
            h.finish()
        };
        let has_ext = |spirv: &[u32]| String::from_utf8_lossy(&spirv.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).contains("SPV_AMD_shader_early_and_late_fragment_tests");
        let plain = translate(&store, &plan, &spec).unwrap();
        assert!(!execution_modes(&plain.spirv).iter().any(|&m| m == 9 || m == 5017));
        assert!(!has_ext(&plain.spirv));
        let mut seen = vec![(hash(&spec), spec.to_words())];
        spec.tests_declare = TestsDeclare::EarlyFragmentTests;
        let early = translate(&store, &plan, &spec).unwrap();
        assert!(execution_modes(&early.spirv).contains(&9) && !execution_modes(&early.spirv).contains(&5017));
        assert!(!has_ext(&early.spirv));
        seen.push((hash(&spec), spec.to_words()));
        spec.tests_declare = TestsDeclare::EarlyAndLateFragmentTests;
        let both = translate(&store, &plan, &spec).unwrap();
        assert!(execution_modes(&both.spirv).contains(&5017) && !execution_modes(&both.spirv).contains(&9));
        assert!(has_ext(&both.spirv));
        seen.push((hash(&spec), spec.to_words()));
        // Three declarations, three hashes and three word lines, each read back as it was written.
        for i in 0..3 {
            for j in 0..i {
                assert_ne!(seen[i].0, seen[j].0);
                assert_ne!(seen[i].1, seen[j].1);
            }
        }
        for (declare, (_, words)) in [TestsDeclare::Nothing, TestsDeclare::EarlyFragmentTests, TestsDeclare::EarlyAndLateFragmentTests].into_iter().zip(&seen) {
            assert_eq!(Spec::from_words(words).unwrap().tests_declare, declare);
        }
        // A word of an unknown declaration is no spec.
        assert!(Spec::from_words(&format!("{} t9", seen[0].1)).is_none());
        // A program that exports depth (EXP target 8, one channel) is refused for a declaration, and translates without one.
        let depth = crate::decode_program(&[0xF8000081, 0x00000000, 0xbf810000]).unwrap();
        let dplan = crate::analysis::analyze(&depth, 0, 0);
        spec.tests_declare = TestsDeclare::Nothing;
        assert!(translate(&depth, &dplan, &spec).is_ok());
        for declare in [TestsDeclare::EarlyFragmentTests, TestsDeclare::EarlyAndLateFragmentTests] {
            spec.tests_declare = declare;
            assert_eq!(translate(&depth, &dplan, &spec).err().as_deref(), Some(TESTS_DECLARE_WITH_DEPTH_EXPORT));
        }
    }

    /// A depth or stencil export under the game's DEPTH_BEFORE_SHADER (`Spec::early_tests`) keeps `EarlyFragmentTests` beside `DepthReplacing` and
    /// `StencilRefReplacingEXT` (cgshdpsorderjoin); without the game's bit an export still declares no early tests, whatever the title's state hint
    /// (`early_ok`) says; a program with no export is as it was.
    #[test]
    fn an_export_under_the_games_early_tests_keeps_them() {
        // (SPIR-V execution modes: EarlyFragmentTests 9, DepthReplacing 12, StencilRefReplacingEXT 5027.)
        let depth = crate::decode_program(&[0xF8000081, 0x00000000, 0xbf810000]).unwrap();
        let stencil = crate::decode_program(&[0xF8000082, 0x00000000, 0xbf810000]).unwrap();
        let both = crate::decode_program(&[0xF8000083, 0x00000100, 0xbf810000]).unwrap();
        for (name, code, has_depth, has_stencil) in [("depth", &depth, true, false), ("stencil", &stencil, false, true), ("both", &both, true, true)] {
            let plan = crate::analysis::analyze(code, 0, 0);
            let mut spec = ps_spec(&[]);
            let modes = |spec: &Spec| execution_modes(&translate(code, &plan, spec).unwrap().spirv);
            // The game's bit: the early tests and the replacing modes, together.
            spec.early_tests = true;
            let m = modes(&spec);
            assert!(m.contains(&9), "{name}: {m:?}");
            assert_eq!(m.contains(&12), has_depth, "{name}: {m:?}");
            assert_eq!(m.contains(&5027), has_stencil, "{name}: {m:?}");
            // Without the game's bit: the replacing modes alone, whether or not the title's state hint allows early tests.
            for early_ok in [false, true] {
                spec.early_tests = false;
                spec.early_ok = early_ok;
                let m = modes(&spec);
                assert!(!m.contains(&9), "{name} early_ok {early_ok}: {m:?}");
                assert_eq!(m.contains(&12), has_depth, "{name}: {m:?}");
                assert_eq!(m.contains(&5027), has_stencil, "{name}: {m:?}");
            }
            // The early tests are in the spec's hash and words either way (they were before: one program, one key).
            spec.early_ok = false;
            let off = spec.to_words();
            spec.early_tests = true;
            assert_ne!(off, spec.to_words(), "{name}");
        }
    }

    /// Primitive ordered pixel shading as the pixel interlock (`Spec::pops_interlock`, cgshdpsorderjoin): the module declares the capability, the
    /// extension and `PixelInterlockOrderedEXT`, begins the interlock once at the start and ends it once on every path out (each return and the
    /// kill of an inactive lane), for a straight program, one with a valid-mask kill and one with a loop.
    /// A spec without it is the module it was (and the flag is in the words and the hash).
    #[test]
    fn the_pixel_interlock_wraps_the_program_once_on_every_path() {
        use std::hash::{Hash, Hasher};
        // (SPIR-V: OpBeginInvocationInterlockEXT 5364, OpEndInvocationInterlockEXT 5365, OpKill 252, OpReturn 253; mode PixelInterlockOrderedEXT 5366.)
        let count = |spirv: &[u32], op: u32| {
            let (mut n, mut i) = (0, 5);
            while i < spirv.len() {
                let (w, o) = ((spirv[i] >> 16) as usize, spirv[i] & 0xFFFF);
                n += usize::from(o == op);
                i += w.max(1);
            }
            n
        };
        let has_text = |spirv: &[u32], t: &str| String::from_utf8_lossy(&spirv.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>()).contains(t);
        let hash = |s: &Spec| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut h);
            h.finish()
        };
        let programs: [(&str, Vec<u32>, usize, usize); 2] = [
            ("straight", vec![0xbe800380, 0xbf810000], 0, 1),
            // The valid-mask export of the early tests' program: one kill path, one return.
            ("kill", vec![0xc8160702, 0xc8220700, 0xc82e0701, 0xc85a0802, 0xc8280200, 0xc8290201, 0xc8260c02, 0xc8320c00, 0xf800180f, 0x160b0805, 0xbf810000], 1, 1),
        ];
        for (name, words, kills, returns) in programs {
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 0, 0);
            let mut spec = ps_spec(&[(0, false), (1, true), (1, true), (2, true)]);
            let plain = translate_for_stage(&code, &plan, &spec, SgFrame::Exact32, 32, false).unwrap();
            assert_eq!(count(&plain.spirv, 5364) + count(&plain.spirv, 5365), 0, "{name}");
            assert!(!execution_modes(&plain.spirv).contains(&5366), "{name}");
            assert!(!has_text(&plain.spirv, "SPV_EXT_fragment_shader_interlock"), "{name}");
            let words_off = spec.to_words();
            let hash_off = hash(&spec);
            spec.pops_interlock = true;
            let wrapped = translate_for_stage(&code, &plan, &spec, SgFrame::Exact32, 32, false).unwrap();
            assert!(execution_modes(&wrapped.spirv).contains(&5366), "{name}");
            assert!(has_text(&wrapped.spirv, "SPV_EXT_fragment_shader_interlock"), "{name}");
            assert_eq!(count(&wrapped.spirv, 5364), 1, "{name}");
            assert_eq!(count(&wrapped.spirv, 5365), kills + returns, "{name}");
            assert_eq!(count(&wrapped.spirv, 252), kills, "{name}");
            let mut previous = 0;
            let mut offset = 5;
            while offset < wrapped.spirv.len() {
                let instruction = wrapped.spirv[offset];
                let opcode = instruction & 0xFFFF;
                if matches!(opcode, 252 | 253) {
                    assert_eq!(previous, 5365, "{name}: interlock ends immediately before exit");
                }
                previous = opcode;
                offset += (instruction >> 16) as usize;
            }
            // The words and the hash carry it, and read back.
            assert_ne!(words_off, spec.to_words(), "{name}");
            assert_ne!(hash_off, hash(&spec), "{name}");
            assert!(Spec::from_words(&spec.to_words()).unwrap().pops_interlock, "{name}");
            assert!(!Spec::from_words(&words_off).unwrap().pops_interlock, "{name}");
            // Only a pixel stage declares it.
            let mut cs = cs_spec([1, 1, 1]);
            cs.pops_interlock = true;
            let c = translate_for_stage(&code, &plan, &cs, SgFrame::Exact32, 32, false).unwrap();
            assert_eq!(count(&c.spirv, 5364) + count(&c.spirv, 5365), 0, "{name}");
        }
        // A program with a loop (structured or dispatcher): still one begin and one end (its one return).
        let looped = crate::decode_program(&[0xbe800380, 0xbe841f00, 0x80008100, 0xbf0a8a00, 0xbf85fffd, 0xbf810000]).unwrap();
        let plan = crate::analysis::analyze(&looped, 2, 0);
        let mut spec = ps_spec(&[]);
        spec.pops_interlock = true;
        let m = translate_for_stage(&looped, &plan, &spec, SgFrame::Exact32, 32, false).unwrap();
        assert_eq!(count(&m.spirv, 5364), 1);
        assert_eq!(count(&m.spirv, 5365), 1);
    }

    /// The old synthetic program selects a disabled packer on some overlapping waves,
    /// uses unmasked wave IDs and copies the quad word.
    fn pops_program(user_sgprs: u32, with_msg: bool, ordered_end: bool) -> Vec<u32> {
        use crate::tables::*;
        let op = |t: Table, n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let sopc = |o: &str, a: u32, b: u32| (0x17E << 23) | (op(SOPC, o) << 16) | (b << 8) | a;
        let sopp = |o: &str, imm: u32| (0x17F << 23) | (op(SOPP, o) << 16) | (imm & 0xFFFF);
        let sop1 = |o: &str, d: u32, a: u32| (0x17D << 23) | (d << 16) | (op(SOP1, o) << 8) | a;
        let sop2 = |o: &str, d: u32, a: u32, b: u32| (2 << 30) | (op(SOP2, o) << 23) | (d << 16) | (b << 8) | a;
        let sopk = |o: &str, d: u32, imm: u32| (0xB << 28) | (op(SOPK, o) << 23) | (d << 16) | imm;
        // s{prim} = prim_mask, s{prim + 1} = the collision wave id, s{prim + 2} = the quad overlap word.
        let (coll, quad) = (user_sgprs + 1, user_sgprs + 2);
        let mut w = vec![
            sopc("s_bitcmp1_b32", coll, 128 + 31),               // did overlap?
            sopp("s_cbranch_scc0", 8),                           // no: skip the whole begin sequence
            sopk("s_setreg_b32", coll, 25 | (2 << 11)),          // hwreg(POPS_PACKER (25), 0, 3) = s{coll}
            sop1("s_not_b32", 10, coll),                         // remap offset: ~wave id
            sop2("s_lshr_b32", 11, coll, 128 + 16),              // newest overlapped wave id
            sop2("s_add_i32", 11, 11, 10),                       // remapped
            sopp("s_sleep", 0xFFFF),                             // loop: sleep, then poll the exiting wave id
            sop2("s_add_i32", 12, 239, 10),                      // s12 = src_pops_exiting_wave_id + remap offset
            sopc("s_cmp_gt_u32", 12, 11),
            sopp("s_cbranch_scc0", 0xFFFC),                      // back to the sleep until it passes
            sop1("s_mov_b32", 13, quad),                         // the section reads the quad overlap word
        ];
        if with_msg {
            w.push(sopp("s_sendmsg", 7)); // ORDERED_PS_DONE
        }
        w.push(if ordered_end { 0xbf9e0000 } else { 0xbf810000 });
        w
    }

    #[test]
    fn the_old_pops_fixture_refuses_on_the_native_route() {
        for user in [0u32, 4] {
            let code = crate::decode_native_program(&pops_program(user, true, false)).unwrap();
            let plan = crate::analysis::analyze(&code, user as u16, 0);
            let mut spec = ps_spec(&[]);
            spec.user_sgprs = user as u16;
            spec.cs_rsrc2 = RSRC2_LOAD_COLLISION_WAVEID | RSRC2_LOAD_INTRAWAVE_COLLISION;
            spec.pops_interlock = true;
            let result = translate_for_stage(&code, &plan, &spec, SgFrame::Exact32, 32, true);
            assert_eq!(result.err().as_deref(), Some(pops::COLLISION_STATE));
        }
    }

    /// The pixel SGPRs of a program that loads the POPS words (RDNA 2 ISA 3.12.2): after the user data and the always-present prim_mask word, the
    /// collision wave id when loaded, then the quad overlap word when loaded, packed. Every combination of the two loads and several user counts.
    #[test]
    fn the_pops_sgprs_follow_the_user_data_and_the_prim_mask_packed() {
        let mut spec = ps_spec(&[]);
        for user in [0u16, 1, 5, 32] {
            for base in [0u16, 8] {
                spec.user_sgprs = user;
                spec.user_base = base;
                let first = u32::from(user) + u32::from(base) + 1;
                for (bits, want) in [
                    (0, (None, None)),
                    (RSRC2_TRAP_PRESENT, (None, None)),
                    (RSRC2_LOAD_COLLISION_WAVEID, (Some(first), None)),
                    (RSRC2_LOAD_INTRAWAVE_COLLISION, (None, Some(first))),
                    (RSRC2_LOAD_COLLISION_WAVEID | RSRC2_LOAD_INTRAWAVE_COLLISION | RSRC2_TRAP_PRESENT, (Some(first), Some(first + 1))),
                ] {
                    spec.cs_rsrc2 = bits;
                    assert_eq!(ps_collision_sgprs(&spec), want, "user {user} base {base} bits {bits:#x}");
                }
            }
        }
        // Another stage has none.
        let mut cs = cs_spec([1, 1, 1]);
        cs.cs_rsrc2 = RSRC2_LOAD_COLLISION_WAVEID | RSRC2_LOAD_INTRAWAVE_COLLISION;
        assert_eq!(ps_collision_sgprs(&cs), (None, None));
        // The bits are the RSRC2 fields sh-0023 and sh-0024 (bits 25 and 26) and are part of what a pixel stage's key reads.
        assert_eq!((RSRC2_LOAD_COLLISION_WAVEID, RSRC2_LOAD_INTRAWAVE_COLLISION), (1 << 25, 1 << 26));
        assert_eq!(RSRC2_PS_BITS, RSRC2_TRAP_PRESENT | (3 << 25));
        let words = |bits| {
            let mut s = ps_spec(&[]);
            s.cs_rsrc2 = bits;
            s.to_words()
        };
        assert_ne!(words(0), words(RSRC2_LOAD_COLLISION_WAVEID));
        assert_ne!(words(RSRC2_LOAD_COLLISION_WAVEID), words(RSRC2_LOAD_INTRAWAVE_COLLISION));
    }

    /// Outside a pixel stage the POPS operand and the message stay refused by name; a pixel program with none of it keeps its module whatever the two
    /// load bits say; the load bits change the module only by the SGPR stores.
    #[test]
    fn the_reference_route_retains_its_pops_behavior() {
        use crate::tables::*;
        let op = |t: Table, n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let read239 = [(2 << 30) | (op(SOP2, "s_add_i32") << 23) | (6 << 16) | (128 << 8) | 239, 0xbf810000];
        let msg7 = [(0x17F << 23) | (op(SOPP, "s_sendmsg") << 16) | 7, 0xbf810000];
        let packer = [(0xB << 28) | (op(SOPK, "s_setreg_b32") << 23) | (1 << 16) | 25 | (2 << 11), 0xbf810000];
        for (name, words) in [("exiting wave id", read239.to_vec()), ("ordered ps done", msg7.to_vec())] {
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 0, 0);
            let px = translate(&code, &plan, &ps_spec(&[])).unwrap();
            assert!(px.warnings.is_empty(), "{name}: {:?}", px.warnings);
            let mut cs = cs_spec([1, 1, 1]);
            let c = translate(&code, &plan, &cs).unwrap();
            assert!(c.warnings.iter().any(|w| w.contains("unsupported")), "{name} compute: {:?}", c.warnings);
            cs.stage = Stage::Vertex;
            let v = translate(&code, &plan, &cs).unwrap();
            assert!(v.warnings.iter().any(|w| w.contains("unsupported")), "{name} vertex: {:?}", v.warnings);
        }
        // Any other message in a pixel stage, and message 7 with other bits, stay refused.
        for imm in [0x17u32, 0x107, 3, 2, 9] {
            let words = [(0x17F << 23) | (op(SOPP, "s_sendmsg") << 16) | imm, 0xbf810000];
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 0, 0);
            let px = translate(&code, &plan, &ps_spec(&[])).unwrap();
            assert!(px.warnings.iter().any(|w| w.contains("unsupported")), "message {imm:#x}: {:?}", px.warnings);
        }
        // The packer write is a no-op in a pixel stage and in the module's other stages alike.
        let code = crate::decode_program(&packer).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        assert!(translate(&code, &plan, &ps_spec(&[])).unwrap().warnings.is_empty());
        // A pixel program that touches none of it: the module is the same with the load bits clear or set, bar the two stores.
        let words = [0xbe800380u32, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let base = translate(&code, &plan, &ps_spec(&[])).unwrap();
        let mut with_trap = ps_spec(&[]);
        with_trap.cs_rsrc2 = RSRC2_TRAP_PRESENT;
        assert_eq!(translate(&code, &plan, &with_trap).unwrap().spirv, base.spirv);
        let stores = |spirv: &[u32]| {
            let (mut n, mut i) = (0, 5);
            while i < spirv.len() {
                n += usize::from(spirv[i] & 0xFFFF == 62);
                i += ((spirv[i] >> 16) as usize).max(1);
            }
            n
        };
        for (bits, extra) in [(RSRC2_LOAD_COLLISION_WAVEID, 1), (RSRC2_LOAD_INTRAWAVE_COLLISION, 1), (RSRC2_LOAD_COLLISION_WAVEID | RSRC2_LOAD_INTRAWAVE_COLLISION, 2)] {
            let mut s = ps_spec(&[]);
            s.cs_rsrc2 = bits;
            let m = translate(&code, &plan, &s).unwrap();
            assert!(m.warnings.is_empty(), "{:?}", m.warnings);
            assert_eq!(stores(&m.spirv), stores(&base.spirv) + extra, "bits {bits:#x}");
        }
    }

    /// 16-bit instructions of the title's compute shaders (cs 0x100898d500's
    /// `v_add_u16_e64 v5, 0xffff, v7`, cs 0x10089e3a00's v_cmpx_gt_f16)
    /// translate without warnings.
    #[test]
    fn sixteen_bit_ops_translate() {
        // v_add_u16_e64 v5, 0xffff, v7; v_cmpx_gt_f16 1.0, v1;
        // v_max_i16 v2, v3, v4 op_sel:[0,0,0,1]; s_endpgm
        let words = [0xd7030005, 0x00020eff, 0x0000ffff, 0x7db802f2, 0xd70a4002, 0x00020903, 0xbf810000];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[0].base_name(), Some("v_add_u16"));
        assert_eq!(code[1].name(), Some("v_cmpx_gt_f16"));
        assert_eq!(code[2].base_name(), Some("v_max_i16"));
        let plan = crate::analysis::analyze(&code, 2, 0);
        let out = translate(&code, &plan, &cs_spec([64, 1, 1])).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
    }

    /// v_interp_mov_f32 of P10 / P20 (cs 0x100cc3d100's foliage alpha test:
    /// P10, P0, P20 of attribute 0): that attribute is read per vertex; a
    /// lone P0 read (a flat value) is not.
    #[test]
    fn per_vertex_attributes() {
        let code = crate::decode_program(&[0xc80e0000, 0xc80a0002, 0xc8120001, 0xbf810000]).unwrap();
        assert_eq!(per_vertex_attrs(&code).into_iter().collect::<Vec<_>>(), vec![0]);
        let code = crate::decode_program(&[0xc80a0002, 0xbf810000]).unwrap();
        assert!(per_vertex_attrs(&code).is_empty());
    }

    /// Wave-mask mode (one wave, LDS): the compare whose mask is counted
    /// gets a ballot (two subgroup ORs), the one only selected from does
    /// not; the module parses.
    #[test]
    fn wave_mask_ballots_only_whole_reads() {
        use crate::tables::*;
        let op = |t: Table, n: &str| t.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let vopc = |o: u32, s0: u32, v1: u32| (0x3E << 25) | (o << 17) | (v1 << 9) | s0;
        let words = [
            vopc(op(VOPC, "v_cmp_gt_u32"), 0xA0, 0),                              // vcc = 32 > v0
            (0x17D << 23) | (4 << 16) | (op(SOP1, "s_bcnt1_i32_b64") << 8) | 106, // s4 = popcount(vcc)
            vopc(op(VOPC, "v_cmp_lt_f32"), 256, 1),                               // vcc = v0 < v1
            (op(VOP2, "v_cndmask_b32") << 25) | (2 << 17) | (1 << 9) | 256,       // v2 = vcc ? v1 : v0
            (0x3F << 25) | (3 << 17) | (op(VOP1, "v_mov_b32") << 9) | 4,          // v3 = s4
            (0x36 << 26) | (op(DS, "ds_write_b32") << 18),                        // ds_write_b32 v0, v3
            3 << 8,
            0xBF81_0000, // s_endpgm
        ];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(crate::wavemask::complete_masks(&code, true).into_iter().collect::<Vec<_>>(), vec![code[0].pc]);
        let plan = crate::analysis::analyze(&code, 2, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.cs_rsrc2 = 1 << 15;
        let out = translate(&code, &plan, &spec).unwrap();
        let mut loader = rspirv::dr::Loader::new();
        rspirv::binary::parse_words(&out.spirv, &mut loader).unwrap();
        let ors = loader.module().functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).filter(|i| i.class.opcode == spirv::Op::GroupNonUniformBitwiseOr).count();
        assert_eq!(ors, 2);
    }

    /// A vertex stage with `clip_planes` writes a two-element ClipDistance (near: z, far: w - z, each 1.0 when its bit of the clip
    /// control dword is clear); without it the module has none.
    #[test]
    fn clip_planes_write_a_two_plane_clip_distance_only_when_asked() {
        // exp pos0 v0, v1, v2, v3 done; s_endpgm
        let words = [0xF800_0000 | (12 << 4) | 0xF | (1 << 11), 0x0302_0100, 0xBF81_0000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        let count = |clip: bool, builtin: spirv::BuiltIn| {
            let mut spec = cs_spec([1, 1, 1]);
            spec.stage = Stage::Vertex;
            spec.clip_planes = clip;
            let out = translate(&code, &plan, &spec).unwrap();
            let mut loader = rspirv::dr::Loader::new();
            rspirv::binary::parse_words(&out.spirv, &mut loader).unwrap();
            loader.module().annotations.iter().filter(|i| i.class.opcode == spirv::Op::Decorate
                && i.operands.iter().any(|o| matches!(o, rspirv::dr::Operand::BuiltIn(b) if *b == builtin))).count()
        };
        assert_eq!((count(false, spirv::BuiltIn::ClipDistance), count(true, spirv::BuiltIn::ClipDistance)), (0, 1));
        // The same form writes PointSize (from the control dword's size bits); a stage without the form writes none (the module is as it was).
        assert_eq!((count(false, spirv::BuiltIn::PointSize), count(true, spirv::BuiltIn::PointSize)), (0, 1));
    }

    /// The Z export (target 8) of a pixel stage: depth to FragDepth, the stencil to FragStencilRefEXT (capability StencilExportEXT),
    /// the sample mask to SampleMask; a compressed export takes the stencil from X[23:16] and the mask from Y[15:0] (Mesa
    /// `ac_export_mrt_z`). The alpha channel is ignored (`mrtz_alpha` counts it); an invalid compressed EN stays a warning.
    #[test]
    fn mrtz_export_forms() {
        let run = |en: u32, compr: bool| {
            let words = [0xF800_0000 | (8 << 4) | en | (u32::from(compr) << 10) | (1 << 11), 0x0302_0100, 0xBF81_0000];
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 2, 0);
            let out = translate(&code, &plan, &ps_spec(&[])).unwrap();
            let mut loader = rspirv::dr::Loader::new();
            rspirv::binary::parse_words(&out.spirv, &mut loader).unwrap();
            let m = loader.module();
            let builtin = |b: spirv::BuiltIn| m.annotations.iter().filter(|i| i.class.opcode == spirv::Op::Decorate
                && i.operands.iter().any(|o| matches!(o, rspirv::dr::Operand::BuiltIn(x) if *x == b))).count();
            let stencil_cap = m.capabilities.iter().any(|c| matches!(c.operands.first(), Some(rspirv::dr::Operand::Capability(spirv::Capability::StencilExportEXT))));
            (builtin(spirv::BuiltIn::FragDepth), builtin(spirv::BuiltIn::FragStencilRefEXT), builtin(spirv::BuiltIn::SampleMask), stencil_cap, out.warnings)
        };
        let (d, s, m, cap, w) = run(0x1, false);
        assert_eq!((d, s, m, cap, w.is_empty()), (1, 0, 0, false, true));
        let (d, s, m, cap, w) = run(0x7, false);
        assert_eq!((d, s, m, cap, w.is_empty()), (1, 1, 1, true, true));
        let (d, s, m, cap, w) = run(0x3, true);
        assert_eq!((d, s, m, cap, w.is_empty()), (0, 1, 0, true, true));
        let (d, s, m, cap, w) = run(0xF, true);
        assert_eq!((d, s, m, cap, w.is_empty()), (0, 1, 1, true, true));
        // The alpha channel has no consumer on this hardware: ignored, no warning (a draw counts it, `mrtz_alpha`). With every channel
        // on, the depth, the stencil and the mask are exported and nothing else changes.
        let (d, s, m, cap, w) = run(0x8, false);
        assert_eq!((d, s, m, cap, w.is_empty()), (0, 0, 0, false, true), "{w:?}");
        let (d, s, m, cap, w) = run(0xF, false);
        assert_eq!((d, s, m, cap, w.is_empty()), (1, 1, 1, true, true), "{w:?}");
        let (d4, s4, m4, cap4, _) = run(0x7, false);
        assert_eq!((d, s, m, cap), (d4, s4, m4, cap4), "alpha adds nothing to the exports");
        let (_, _, _, _, w) = run(0x1, true);
        assert!(w.iter().any(|x| x.contains("mrtz compressed export with EN")), "{w:?}");
    }

    /// What a pixel stage's translation says of the samples: (SampleId input, SampleMask input, SampleMask output, SampleRateShading capability,
    /// SAMPLE_COVERAGE warning), for `ps_input_addr` and `mode`, of a program that only ends.
    fn sample_facts(addr: u32, mode: SampleMode) -> (bool, bool, bool, bool, bool, Vec<u32>) {
        let code = crate::decode_program(&[0xBF81_0000]).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        let mut spec = ps_spec(&[]);
        spec.ps_input_addr = addr;
        spec.sample_mode = mode;
        let out = translate(&code, &plan, &spec).unwrap();
        let mut loader = rspirv::dr::Loader::new();
        rspirv::binary::parse_words(&out.spirv, &mut loader).unwrap();
        let m = loader.module();
        let has = |b: spirv::BuiltIn| m.annotations.iter().any(|i| i.class.opcode == spirv::Op::Decorate
            && i.operands.iter().any(|o| matches!(o, rspirv::dr::Operand::BuiltIn(x) if *x == b)));
        let cap = m.capabilities.iter().any(|c| matches!(c.operands.first(), Some(rspirv::dr::Operand::Capability(spirv::Capability::SampleRateShading))));
        // The SampleMask built-in is an input here exactly when a variable of the Input class is decorated with it: the output form is the Z export's.
        let storage_of = |b: spirv::BuiltIn| -> Vec<spirv::StorageClass> {
            let ids: Vec<u32> = m.annotations.iter().filter(|i| i.class.opcode == spirv::Op::Decorate
                && i.operands.iter().any(|o| matches!(o, rspirv::dr::Operand::BuiltIn(x) if *x == b))).filter_map(|i| match i.operands[0] { rspirv::dr::Operand::IdRef(id) => Some(id), _ => None }).collect();
            m.types_global_values.iter().filter(|i| i.class.opcode == spirv::Op::Variable && i.result_id.is_some_and(|r| ids.contains(&r)))
                .filter_map(|i| match i.operands[0] { rspirv::dr::Operand::StorageClass(c) => Some(c), _ => None }).collect()
        };
        let mask_in = storage_of(spirv::BuiltIn::SampleMask).contains(&spirv::StorageClass::Input);
        let warn = out.warnings.iter().any(|w| w.contains("sample coverage VGPR"));
        (has(spirv::BuiltIn::SampleId), mask_in, has(spirv::BuiltIn::SampleMask) && !mask_in, cap, warn, vec![])
    }

    /// The samples of a pixel stage, by `SampleMode`: `Single` is the translation it always was, whatever the input word (no SampleId, no SampleMask
    /// input, no capability); `Multi` reads the covered samples where the stage reads SAMPLE_COVERAGE (bit 14); `PerSample` reads SampleId (always: it is
    /// what makes the stage run for every sample) and gives ANCILLARY (bit 13) the id; the words grammar writes a token only for the last two.
    #[test]
    fn the_samples_of_a_pixel_stage_follow_its_sample_mode() {
        let (anc, cov) = (1u32 << 13, 1u32 << 14);
        for addr in [0x2u32, 0x2 | anc, 0x2 | cov, 0x2 | anc | cov] {
            let (id, mask_in, mask_out, cap, warn, _) = sample_facts(addr, SampleMode::Single);
            assert_eq!((id, mask_in, mask_out, cap, warn), (false, false, false, false, false), "Single {addr:#x}");
        }
        // Multi: the SampleMask input only where the coverage VGPR is read.
        assert_eq!(sample_facts(0x2, SampleMode::Multi).1, false);
        assert_eq!(sample_facts(0x2 | anc, SampleMode::Multi).1, false);
        let (id, mask_in, _, cap, warn, _) = sample_facts(0x2 | cov, SampleMode::Multi);
        assert_eq!((id, mask_in, cap, warn), (false, true, false, false));
        // PerSample: SampleId and the capability whatever the VGPRs, no mask input; the coverage VGPR is a warning (a refusal).
        for (addr, want_warn) in [(0x2u32, false), (0x2 | anc, false), (0x2 | cov, true), (0x2 | anc | cov, true)] {
            let (id, mask_in, _, cap, warn, _) = sample_facts(addr, SampleMode::PerSample);
            assert_eq!((id, mask_in, cap, warn), (true, false, true, want_warn), "PerSample {addr:#x}");
        }
        // The words grammar: no token for Single, `r1` and `r2` for the others, back to the same spec; a Single spec's words end as they did.
        let mut spec = ps_spec(&[]);
        let single = spec.to_words();
        assert!(!single.split(' ').any(|w| w.starts_with('r')));
        for (mode, token) in [(SampleMode::Multi, "r1"), (SampleMode::PerSample, "r2")] {
            spec.sample_mode = mode;
            let words = spec.to_words();
            assert_eq!(words, format!("{single} {token}"));
            assert_eq!(Spec::from_words(&words).unwrap(), spec);
            // The keys of two modes differ, and neither is the Single key.
        }
        spec.sample_mode = SampleMode::Single;
        assert_eq!(Spec::from_words(&single).unwrap(), spec);
        assert!(Spec::from_words(&format!("{single} r3")).is_none());
        let hash = |m: SampleMode| {
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            Spec { sample_mode: m, ..ps_spec(&[]) }.hash(&mut h);
            h.finish()
        };
        assert_ne!(hash(SampleMode::Single), hash(SampleMode::Multi));
        assert_ne!(hash(SampleMode::Multi), hash(SampleMode::PerSample));
        assert_ne!(hash(SampleMode::Single), hash(SampleMode::PerSample));
    }

    /// `exports_sample_mask` agrees with the translation: the SampleMask output exists exactly when it says so, for every EN of both forms.
    #[test]
    fn the_program_that_exports_a_mask_is_the_one_whose_translation_has_a_sample_mask_output() {
        for compr in [false, true] {
            for en in 0..16u32 {
                let words = [0xF800_0000 | (8 << 4) | en | (u32::from(compr) << 10) | (1 << 11), 0x0302_0100, 0xBF81_0000];
                let code = crate::decode_program(&words).unwrap();
                let plan = crate::analysis::analyze(&code, 2, 0);
                let out = translate(&code, &plan, &ps_spec(&[])).unwrap();
                let mut loader = rspirv::dr::Loader::new();
                rspirv::binary::parse_words(&out.spirv, &mut loader).unwrap();
                let m = loader.module();
                let has = m.annotations.iter().any(|i| i.class.opcode == spirv::Op::Decorate
                    && i.operands.iter().any(|o| matches!(o, rspirv::dr::Operand::BuiltIn(x) if *x == spirv::BuiltIn::SampleMask)));
                assert_eq!(exports_sample_mask(&code), has, "compressed {compr} EN {en:#x}");
            }
        }
        // Another target's export, or no export, has none.
        let words = [0xF800_0000 | 0xF, 0x0302_0100, 0xBF81_0000];
        assert!(!exports_sample_mask(&crate::decode_program(&words).unwrap()));
        assert!(!exports_sample_mask(&crate::decode_program(&[0xBF81_0000]).unwrap()));
    }

    /// The value `FragStencilRefEXT` is stored with, per export format (Mesa `ac_export_mrt_z`, the layout `mem::mrtz` cites): the plain
    /// export (Z format with a 32-bit stencil channel) stores its second source dword, G, as it is; the compressed export (`UINT16_ABGR`)
    /// stores bits 23:16 of its first source dword (`OpBitFieldUExtract` of offset 16 and count 8), and neither reads the other's source.
    /// Walks the value's defining instructions back from the store to the output variable; the stencil's own instructions are the same
    /// whether the Z export also carries the depth and the mask or not.
    #[test]
    fn the_stencil_output_is_stored_from_the_stencil_channel_of_each_export_format() {
        use std::collections::{HashMap, HashSet};
        // The instruction count, extract offset and count constants of what the FragStencilRefEXT store reads.
        let cone = |en: u32, compr: bool| {
            let words = [0xF800_0000 | (8 << 4) | en | (u32::from(compr) << 10) | (1 << 11), 0x0302_0100, 0xBF81_0000];
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 2, 0);
            let out = translate(&code, &plan, &ps_spec(&[])).unwrap();
            assert!(out.warnings.is_empty(), "{:?}", out.warnings);
            let mut loader = rspirv::dr::Loader::new();
            rspirv::binary::parse_words(&out.spirv, &mut loader).unwrap();
            let m = loader.module();
            let var = m
                .annotations
                .iter()
                .find(|i| i.class.opcode == spirv::Op::Decorate && i.operands.iter().any(|o| matches!(o, rspirv::dr::Operand::BuiltIn(spirv::BuiltIn::FragStencilRefEXT))))
                .and_then(|i| match i.operands[0] {
                    rspirv::dr::Operand::IdRef(id) => Some(id),
                    _ => None,
                })
                .expect("a FragStencilRefEXT output");
            let consts: HashMap<u32, u32> = m
                .types_global_values
                .iter()
                .filter(|i| i.class.opcode == spirv::Op::Constant)
                .filter_map(|i| match (i.result_id, i.operands.first()) {
                    (Some(id), Some(rspirv::dr::Operand::LiteralBit32(v))) => Some((id, *v)),
                    _ => None,
                })
                .collect();
            let insts: Vec<&rspirv::dr::Instruction> = m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).collect();
            let defs: HashMap<u32, &rspirv::dr::Instruction> = insts.iter().filter_map(|i| i.result_id.map(|id| (id, *i))).collect();
            let stores: Vec<&&rspirv::dr::Instruction> = insts
                .iter()
                .filter(|i| i.class.opcode == spirv::Op::Store && matches!(i.operands[0], rspirv::dr::Operand::IdRef(id) if id == var))
                .collect();
            assert_eq!(stores.len(), 1, "one store of the stencil value");
            let mut seen = HashSet::new();
            let mut todo = vec![match stores[0].operands[1] {
                rspirv::dr::Operand::IdRef(id) => id,
                _ => panic!("store value"),
            }];
            let mut extracts = Vec::new();
            let mut count = 0usize;
            while let Some(id) = todo.pop() {
                if !seen.insert(id) {
                    continue;
                }
                let Some(i) = defs.get(&id) else { continue };
                count += 1;
                let ids: Vec<u32> = i.operands.iter().filter_map(|o| if let rspirv::dr::Operand::IdRef(x) = o { Some(*x) } else { None }).collect();
                if i.class.opcode == spirv::Op::BitFieldUExtract {
                    extracts.push((consts.get(&ids[1]).copied(), consts.get(&ids[2]).copied()));
                }
                todo.extend(ids);
            }
            (count, extracts)
        };
        // Plain export: the stencil is the second source as it is, whatever else the Z export carries.
        for en in [0x2, 0x3, 0x6, 0x7] {
            let (count, extracts) = cone(en, false);
            assert!(extracts.is_empty(), "plain EN {en:#x}: no field extract");
            assert!(count >= 1);
        }
        // Compressed export: bits 23:16 of the first source dword, with and without the mask in the second.
        for en in [0x3, 0xF] {
            let (_, extracts) = cone(en, true);
            assert_eq!(extracts, vec![(Some(16), Some(8))], "compressed EN {en:#x}");
        }
        // The same stencil value whatever the other channels are: the plain cone is one size for every combination.
        let sizes: Vec<usize> = [0x2, 0x3, 0x6, 0x7].iter().map(|&en| cone(en, false).0).collect();
        assert!(sizes.windows(2).all(|w| w[0] == w[1]), "{sizes:?}");
        let sizes: Vec<usize> = [0x3, 0xF].iter().map(|&en| cone(en, true).0).collect();
        assert!(sizes.windows(2).all(|w| w[0] == w[1]), "{sizes:?}");
    }

    /// `Spec::stencil_dropped`: the Z export's stencil channel is left out of the module (no `StencilExportEXT` capability, no
    /// `SPV_EXT_shader_stencil_export` extension, no `FragStencilRefEXT` output, no `StencilRefReplacingEXT` mode) for every form of the
    /// export (plain and compressed, alone and with the depth and the mask), and the depth and the mask stay. The early-fragment-test
    /// decision is the same with the bit on and off (the export counts as present). A program with no stencil export is the same module
    /// with the bit on and off, and the bit is part of the spec's words and hash only when set.
    #[test]
    fn a_dropped_stencil_export_leaves_no_declaration_and_changes_nothing_else() {
        const STENCIL_REF_REPLACING: u32 = 5027;
        const EARLY_FRAGMENT_TESTS: u32 = 9;
        const DEPTH_REPLACING: u32 = 12;
        let z_export = |en: u32, compr: bool, drop: bool, early: bool, early_ok: bool| {
            let words = [0xF800_0000 | (8 << 4) | en | (u32::from(compr) << 10) | (1 << 11), 0x0302_0100, 0xBF81_0000];
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 2, 0);
            let mut spec = ps_spec(&[]);
            spec.stencil_dropped = drop;
            spec.early_tests = early;
            spec.early_ok = early_ok;
            let out = translate(&code, &plan, &spec).unwrap();
            let mut loader = rspirv::dr::Loader::new();
            rspirv::binary::parse_words(&out.spirv, &mut loader).unwrap();
            let m = loader.module();
            let builtin = |b: spirv::BuiltIn| m.annotations.iter().filter(|i| i.class.opcode == spirv::Op::Decorate
                && i.operands.iter().any(|o| matches!(o, rspirv::dr::Operand::BuiltIn(x) if *x == b))).count();
            let cap = m.capabilities.iter().any(|c| matches!(c.operands.first(), Some(rspirv::dr::Operand::Capability(spirv::Capability::StencilExportEXT))));
            let ext = m.extensions.iter().any(|i| matches!(i.operands.first(), Some(rspirv::dr::Operand::LiteralString(n)) if n == "SPV_EXT_shader_stencil_export"));
            let modes = execution_modes(&out.spirv);
            assert!(out.warnings.is_empty(), "{:?}", out.warnings);
            (out.spirv.clone(), builtin(spirv::BuiltIn::FragStencilRefEXT), builtin(spirv::BuiltIn::FragDepth), builtin(spirv::BuiltIn::SampleMask), cap, ext, modes)
        };
        // Every form of the export that carries a stencil: plain with each channel combination, and compressed (stencil in X, mask in Y).
        for (en, compr, depth, mask) in [(0x2, false, 0, 0), (0x3, false, 1, 0), (0x6, false, 0, 1), (0x7, false, 1, 1), (0x3, true, 0, 0), (0xF, true, 0, 1)] {
            let (kept, k_stencil, k_depth, k_mask, k_cap, k_ext, k_modes) = z_export(en, compr, false, false, false);
            assert_eq!((k_stencil, k_depth, k_mask, k_cap, k_ext), (1, depth, mask, true, true), "kept EN {en:#x} compr {compr}");
            assert!(k_modes.contains(&STENCIL_REF_REPLACING));
            let (dropped, d_stencil, d_depth, d_mask, d_cap, d_ext, d_modes) = z_export(en, compr, true, false, false);
            assert_eq!((d_stencil, d_depth, d_mask, d_cap, d_ext), (0, depth, mask, false, false), "dropped EN {en:#x} compr {compr}");
            assert!(!d_modes.contains(&STENCIL_REF_REPLACING), "{d_modes:?}");
            assert_eq!(d_modes.contains(&DEPTH_REPLACING), depth == 1);
            assert_ne!(kept, dropped, "the module differs: EN {en:#x} compr {compr}");
            // The early-fragment-test decision is the same with the bit on and off (the dropped export still counts as an export): the
            // game's own DEPTH_BEFORE_SHADER keeps the mode beside the export (cgshdpsorderjoin), the title-state hint `early_ok` does
            // not, and the other modes are the kept ones less StencilRefReplacing.
            for (early, early_ok) in [(true, false), (false, true), (true, true)] {
                let (_, _, _, _, _, _, k) = z_export(en, compr, false, early, early_ok);
                let (_, _, _, _, _, _, d) = z_export(en, compr, true, early, early_ok);
                assert!(k.contains(&EARLY_FRAGMENT_TESTS) == early && d.contains(&EARLY_FRAGMENT_TESTS) == early, "EN {en:#x} compr {compr} early {early} ok {early_ok}");
                assert_eq!(d, k.iter().copied().filter(|&m| m != STENCIL_REF_REPLACING).collect::<Vec<_>>());
            }
        }
        // A program with no stencil channel (depth only, mask only, a compressed export with only the mask) is the same module either way.
        for (en, compr) in [(0x1, false), (0x4, false), (0x5, false), (0xC, true)] {
            for (early, early_ok) in [(false, false), (true, false), (false, true)] {
                let kept = z_export(en, compr, false, early, early_ok);
                let dropped = z_export(en, compr, true, early, early_ok);
                assert_eq!(kept, dropped, "EN {en:#x} compr {compr}");
                assert!(!kept.4 && !kept.5 && kept.1 == 0);
            }
        }
        // A program with no Z export (a colour export) is the same module either way, and still declares the early tests when asked.
        let words = [
            0xc8160702, 0xc8220700, 0xc82e0701, 0xc85a0802, 0xc8280200, 0xc8290201, 0xc8260c02, 0xc8320c00, 0xf800180f, 0x160b0805, 0xbf810000,
        ];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 0, 0);
        let mut spec = ps_spec(&[(0, false), (1, true), (1, true), (2, true)]);
        spec.early_tests = true;
        let kept = translate(&code, &plan, &spec).unwrap();
        spec.stencil_dropped = true;
        let dropped = translate(&code, &plan, &spec).unwrap();
        assert_eq!(kept.spirv, dropped.spirv);
        assert!(execution_modes(&dropped.spirv).contains(&EARLY_FRAGMENT_TESTS));
    }

    /// `PaForm::stencil_bit` (L13a, one bit pass of a stencil export on a device without VK_EXT_shader_stencil_export): the module declares no stencil export
    /// (no capability, extension, `FragStencilRefEXT` or `StencilRefReplacing`), discards (`OpKill`) the active fragments whose exported value has the bit
    /// clear, and keeps the depth and the mask; each of the eight bits is its own module; a program with no stencil channel is the same module with the form
    /// on and off; the form is part of the spec's words only when set, and reads back; the early-test decision is the dropped form's.
    #[test]
    fn a_stencil_bit_pass_discards_where_the_exported_bit_is_clear_and_declares_no_export() {
        const STENCIL_REF_REPLACING: u32 = 5027;
        let module = |en: u32, compr: bool, bit: Option<u8>, dropped: bool| {
            let words = [0xF800_0000 | (8 << 4) | en | (u32::from(compr) << 10) | (1 << 11), 0x0302_0100, 0xBF81_0000];
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 2, 0);
            let mut spec = ps_spec(&[]);
            spec.stencil_dropped = dropped;
            spec.pa_form = PaForm { stencil_bit: bit, ..PaForm::default() };
            let out = translate(&code, &plan, &spec).unwrap();
            assert!(out.warnings.is_empty(), "{:?}", out.warnings);
            let mut loader = rspirv::dr::Loader::new();
            rspirv::binary::parse_words(&out.spirv, &mut loader).unwrap();
            let m = loader.module();
            let kills = m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).filter(|i| i.class.opcode == spirv::Op::Kill).count();
            let stencil_ref = m.annotations.iter().filter(|i| i.class.opcode == spirv::Op::Decorate
                && i.operands.iter().any(|o| matches!(o, rspirv::dr::Operand::BuiltIn(x) if *x == spirv::BuiltIn::FragStencilRefEXT))).count();
            let cap = m.capabilities.iter().any(|c| matches!(c.operands.first(), Some(rspirv::dr::Operand::Capability(spirv::Capability::StencilExportEXT))));
            let modes = execution_modes(&out.spirv);
            (out.spirv.clone(), kills, stencil_ref, cap, modes)
        };
        for (en, compr) in [(0x2, false), (0x3, false), (0x6, false), (0x7, false), (0x3, true), (0xF, true)] {
            let (dropped, d_kills, d_ref, d_cap, d_modes) = module(en, compr, None, true);
            assert_eq!((d_kills, d_ref, d_cap), (0, 0, false), "dropped EN {en:#x} compr {compr}");
            let mut seen = vec![dropped.clone()];
            for bit in 0..8u8 {
                // With and without `stencil_dropped`: the form is the dropped module plus the discard either way.
                let (a, kills, stencil_ref, cap, modes) = module(en, compr, Some(bit), true);
                let (b, ..) = module(en, compr, Some(bit), false);
                assert_eq!((kills, stencil_ref, cap), (1, 0, false), "bit {bit} EN {en:#x} compr {compr}");
                assert_eq!(a, b);
                assert!(!modes.contains(&STENCIL_REF_REPLACING) && modes == d_modes, "{modes:?} {d_modes:?}");
                assert!(!seen.contains(&a), "bit {bit}: its own module");
                seen.push(a);
            }
        }
        // No stencil channel (depth only, mask only, a compressed export with only the mask): the form changes nothing.
        for (en, compr) in [(0x1, false), (0x4, false), (0xC, true)] {
            for bit in [0u8, 7] {
                assert_eq!(module(en, compr, None, true), module(en, compr, Some(bit), true), "EN {en:#x} compr {compr}");
            }
        }
        // The word: nothing for the default, a code of `bit + 1` in bits 12 to 15 otherwise, read back; a word `bits` never writes is no form.
        let plain = ps_spec(&[]);
        assert!(!plain.to_words().split_whitespace().any(|w| w.starts_with('j')));
        for bit in 0..8u8 {
            for form in [PaForm { stencil_bit: Some(bit), ..PaForm::default() }, PaForm { persp_off: true, stencil_bit: Some(bit), ..PaForm::default() }] {
                assert_eq!(form.bits() >> 12, u32::from(bit) + 1);
                assert_eq!(PaForm::from_bits(form.bits()), Some(form));
                let mut spec = ps_spec(&[]);
                spec.pa_form = form;
                assert_eq!(Spec::from_words(&spec.to_words()).unwrap().pa_form, form);
                let mut other = spec.clone();
                other.pa_form.stencil_bit = None;
                assert_ne!(spec.to_words(), other.to_words());
            }
        }
        assert_eq!(PaForm::default().bits(), 0);
        for bad in [9u32 << 12, 0xF << 12, 1 << 16, 0x40] {
            assert_eq!(PaForm::from_bits(bad), None, "{bad:#x}");
        }
        // The hash covers it, and the default form's hash is the stored form's.
        let hash_of = |spec: &Spec| { use std::hash::{Hash, Hasher}; let mut h = std::collections::hash_map::DefaultHasher::new(); spec.hash(&mut h); h.finish() };
        let mut on = ps_spec(&[]);
        on.pa_form.stencil_bit = Some(3);
        assert_ne!(hash_of(&on), hash_of(&plain));
    }

    /// `PaForm::stencil_class` (L13a, one class pass of a stencil export whose compare reads the exported value, on a device without
    /// VK_EXT_shader_stencil_export): the module declares no stencil export, discards (`OpKill`) the active fragments whose exported value `v` has
    /// `v & mask != value`, keeps the depth and the mask; each class is its own module and differs from every bit module; a program with no stencil
    /// channel is the same module with the form on and off; the word holds `value` in bits 16 to 23 and `mask` in bits 24 to 31, reads back, and a
    /// word `bits` never writes is no form (a mask of 0, a value outside its mask, a class beside a stencil bit).
    #[test]
    fn a_stencil_class_pass_discards_where_the_exported_value_is_outside_the_class_and_declares_no_export() {
        const STENCIL_REF_REPLACING: u32 = 5027;
        let module = |en: u32, compr: bool, form: PaForm, dropped: bool| {
            let words = [0xF800_0000 | (8 << 4) | en | (u32::from(compr) << 10) | (1 << 11), 0x0302_0100, 0xBF81_0000];
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 2, 0);
            let mut spec = ps_spec(&[]);
            spec.stencil_dropped = dropped;
            spec.pa_form = form;
            let out = translate(&code, &plan, &spec).unwrap();
            assert!(out.warnings.is_empty(), "{:?}", out.warnings);
            let mut loader = rspirv::dr::Loader::new();
            rspirv::binary::parse_words(&out.spirv, &mut loader).unwrap();
            let m = loader.module();
            let kills = m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter()).filter(|i| i.class.opcode == spirv::Op::Kill).count();
            let stencil_ref = m.annotations.iter().filter(|i| i.class.opcode == spirv::Op::Decorate
                && i.operands.iter().any(|o| matches!(o, rspirv::dr::Operand::BuiltIn(x) if *x == spirv::BuiltIn::FragStencilRefEXT))).count();
            let cap = m.capabilities.iter().any(|c| matches!(c.operands.first(), Some(rspirv::dr::Operand::Capability(spirv::Capability::StencilExportEXT))));
            let modes = execution_modes(&out.spirv);
            (out.spirv.clone(), kills, stencil_ref, cap, modes)
        };
        let class = |value: u8, mask: u8| PaForm { stencil_class: Some((value, mask)), ..PaForm::default() };
        let classes = [(0x00u8, 0x01u8), (0x01, 0x01), (0x05, 0x0F), (0x80, 0x80), (0xFF, 0xFF), (0x30, 0xF0)];
        for (en, compr) in [(0x2, false), (0x3, false), (0x6, false), (0x7, false), (0x3, true), (0xF, true)] {
            let (dropped, d_kills, d_ref, d_cap, d_modes) = module(en, compr, PaForm::default(), true);
            assert_eq!((d_kills, d_ref, d_cap), (0, 0, false), "dropped EN {en:#x} compr {compr}");
            let mut seen = vec![dropped.clone()];
            for (value, mask) in classes {
                // With and without `stencil_dropped`: the form is the dropped module plus the discard either way.
                let (a, kills, stencil_ref, cap, modes) = module(en, compr, class(value, mask), true);
                let (b, ..) = module(en, compr, class(value, mask), false);
                assert_eq!((kills, stencil_ref, cap), (1, 0, false), "class {value:#x}/{mask:#x} EN {en:#x} compr {compr}");
                assert_eq!(a, b);
                assert!(!modes.contains(&STENCIL_REF_REPLACING) && modes == d_modes, "{modes:?} {d_modes:?}");
                assert!(!seen.contains(&a), "class {value:#x}/{mask:#x}: its own module");
                seen.push(a);
            }
            // A class and a bit are different modules (the bit module tests one bit, the class module the masked value).
            let (bit0, ..) = module(en, compr, PaForm { stencil_bit: Some(0), ..PaForm::default() }, true);
            assert!(!seen.contains(&bit0), "bit 0 is not a class module");
        }
        // No stencil channel (depth only, mask only, a compressed export with only the mask): the form changes nothing.
        for (en, compr) in [(0x1, false), (0x4, false), (0xC, true)] {
            for (value, mask) in [(0u8, 1u8), (0xFF, 0xFF)] {
                assert_eq!(module(en, compr, PaForm::default(), true), module(en, compr, class(value, mask), true), "EN {en:#x} compr {compr}");
            }
        }
        // The word.
        for (value, mask) in classes {
            for form in [class(value, mask), PaForm { persp_off: true, ..class(value, mask) }] {
                assert_eq!(form.bits() >> 16, u32::from(mask) << 8 | u32::from(value));
                assert_eq!(PaForm::from_bits(form.bits()), Some(form));
                let mut spec = ps_spec(&[]);
                spec.pa_form = form;
                assert_eq!(Spec::from_words(&spec.to_words()).unwrap().pa_form, form);
                let mut other = spec.clone();
                other.pa_form.stencil_class = None;
                assert_ne!(spec.to_words(), other.to_words());
            }
        }
        for bad in [0x01u32 << 24 | 0x02 << 16, 0x00 << 24 | 0x01 << 16, 0x0Fu32 << 24 | 0x10 << 16, 1 << 24 | 1 << 12, 0xFFu32 << 24 | 0xFF << 16 | 0x40] {
            assert_eq!(PaForm::from_bits(bad), None, "{bad:#x}");
        }
        // A word with a mask and a value inside it, no other field, is the form; with a mask of 0 and a value of 0 it is the default.
        assert_eq!(PaForm::from_bits(0x0F << 24 | 0x05 << 16), Some(class(0x05, 0x0F)));
        assert_eq!(PaForm::from_bits(0), Some(PaForm::default()));
        // The hash covers it.
        let hash_of = |spec: &Spec| { use std::hash::{Hash, Hasher}; let mut h = std::collections::hash_map::DefaultHasher::new(); spec.hash(&mut h); h.finish() };
        let plain = ps_spec(&[]);
        let mut on = ps_spec(&[]);
        on.pa_form.stencil_class = Some((5, 0x0F));
        assert_ne!(hash_of(&on), hash_of(&plain));
    }

    /// `stencil_export_uniform`: proven only for a program of scalar loads, constant moves, exports and non-branching SOPP instructions whose every Z export with
    /// a stencil channel reads a vector register that exactly one constant move writes (an inline constant, a literal or an SGPR 0 to 105); every other program is
    /// not proven, whichever way it fails (a vector source, a special register source, two writers, no writer, a branch, a vector ALU instruction, an
    /// interpolation, a compressed export, no stencil channel).
    #[test]
    fn a_program_that_exports_one_constant_stencil_is_proven_uniform_and_nothing_else_is() {
        const END: u32 = 0xBF81_0000;
        // v_mov_b32 v<dst>, <src0> (VOP1 op 1).
        let mov = |dst: u32, src: u32| 0x7E00_0000 | dst << 17 | 1 << 9 | src;
        // exp mrtz (target 8) with the given EN, vsrc0 v0, vsrc1 v1: done.
        let exp = |en: u32, compr: bool| [0xF800_0000 | (8 << 4) | en | (u32::from(compr) << 10) | (1 << 11), 0x0000_0100];
        let uniform = |words: &[u32]| super::stencil_export_uniform(&crate::decode_program(words).unwrap());
        let program = |body: &[u32], export: [u32; 2]| { let mut w = body.to_vec(); w.extend(export); w.push(END); w };
        // An inline constant, a literal and an SGPR are uniform sources of the one mover of v1.
        assert!(uniform(&program(&[mov(1, 128 + 5)], exp(2, false))));
        assert!(uniform(&program(&[mov(1, 0)], exp(2, false))));
        assert!(uniform(&program(&[mov(1, 255), 0x0000_0042], exp(2, false))));
        assert!(uniform(&program(&[mov(1, 104)], exp(6, false))));
        // The depth channel with the stencil: the same.
        assert!(uniform(&program(&[mov(0, 240), mov(1, 129)], exp(3, false))));
        // Not proven: a vector source, the special registers (VCC_LO 106, M0 124, EXEC_LO 126, SCC 253), LDS direct (254), two writers, no writer.
        assert!(!uniform(&program(&[mov(1, 256)], exp(2, false))));
        for special in [106u32, 124, 126, 253, 254] {
            assert!(!uniform(&program(&[mov(1, special)], exp(2, false))), "{special}");
        }
        assert!(!uniform(&program(&[mov(1, 129), mov(1, 130)], exp(2, false))));
        assert!(!uniform(&program(&[], exp(2, false))));
        assert!(!uniform(&program(&[mov(2, 129)], exp(2, false))));
        // No stencil channel (depth only, mask only) and a compressed export with a stencil half: nothing to prove, or not proven.
        assert!(!uniform(&program(&[mov(0, 129)], exp(1, false))));
        assert!(!uniform(&program(&[mov(1, 129)], exp(4, false))));
        assert!(!uniform(&program(&[mov(1, 129)], exp(3, true))));
        // Not proven: a branch, a vector ALU instruction (v_add_f32 v1, v0, v1), an interpolation (v_interp_p1_f32 v1, v0, attr0.x), a scalar ALU instruction.
        assert!(!uniform(&program(&[mov(1, 129), 0xBF82_0000], exp(2, false))));
        assert!(!uniform(&program(&[mov(1, 129), 0x0602_0300], exp(2, false))));
        assert!(!uniform(&program(&[mov(1, 129), 0xC804_0000 | 1 << 18], exp(2, false))));
        assert!(!uniform(&program(&[mov(1, 129), 0xBE80_0300], exp(2, false))));
        // The move after the export does not count: the export read the register before it was written.
        let late = [exp(2, false)[0], exp(2, false)[1], mov(1, 129), END];
        assert!(!uniform(&late));
        // A later second move of the register does not change what the export read.
        assert!(uniform(&[mov(1, 129), exp(2, false)[0], exp(2, false)[1], mov(1, 130), END]));
        // Waits and nops are harmless.
        assert!(uniform(&program(&[mov(1, 129), 0xBF80_0000, 0xBF8C_0000], exp(2, false))));
    }

    /// Module facts of a translation: (builtin decorations of `b`, capability named, extension named, execution modes).
    fn depth_block_facts(code: &[crate::Inst], spec: &Spec) -> Result<(Vec<u32>, Vec<u32>, Vec<String>, Vec<u32>), String> {
        let plan = crate::analysis::analyze(code, 2, 0);
        let out = translate(code, &plan, spec)?;
        if !out.warnings.is_empty() {
            return Err(format!("{:?}", out.warnings));
        }
        let mut loader = rspirv::dr::Loader::new();
        rspirv::binary::parse_words(&out.spirv, &mut loader).unwrap();
        let m = loader.module();
        let builtins = m.annotations.iter().filter(|i| i.class.opcode == spirv::Op::Decorate)
            .filter_map(|i| i.operands.iter().find_map(|o| if let rspirv::dr::Operand::BuiltIn(b) = o { Some(*b as u32) } else { None })).collect();
        let caps = m.capabilities.iter().filter_map(|c| if let Some(rspirv::dr::Operand::Capability(c)) = c.operands.first() { Some(*c as u32) } else { None }).collect();
        let exts = m.extensions.iter().filter_map(|i| if let Some(rspirv::dr::Operand::LiteralString(n)) = i.operands.first() { Some(n.clone()) } else { None }).collect();
        Ok((builtins, caps, exts, execution_modes(&out.spirv)))
    }

    /// `Spec::smask_dropped` (covdbs2 row 74): the Z export's mask channel leaves no `SampleMask` output, for the plain (EN bit 2) and the compressed (EN 0xC)
    /// export, with the depth kept; a program with no mask channel is the same module either way.
    #[test]
    fn a_dropped_mask_export_leaves_no_sample_mask_output() {
        const SAMPLE_MASK: u32 = 20;
        const FRAG_DEPTH: u32 = 22;
        let facts = |en: u32, compr: bool, drop: bool| {
            let words = [0xF800_0000 | (8 << 4) | en | (u32::from(compr) << 10) | (1 << 11), 0x0302_0100, 0xBF81_0000];
            let code = crate::decode_program(&words).unwrap();
            let mut spec = ps_spec(&[]);
            spec.smask_dropped = drop;
            depth_block_facts(&code, &spec).unwrap()
        };
        let count = |f: &(Vec<u32>, Vec<u32>, Vec<String>, Vec<u32>), b: u32| f.0.iter().filter(|&&x| x == b).count();
        for (en, compr, depth) in [(0x4, false, 0), (0x5, false, 1), (0xC, true, 0), (0xF, true, 0)] {
            let (kept, dropped) = (facts(en, compr, false), facts(en, compr, true));
            assert_eq!((count(&kept, SAMPLE_MASK), count(&kept, FRAG_DEPTH)), (1, depth), "kept EN {en:#x} compr {compr}");
            assert_eq!((count(&dropped, SAMPLE_MASK), count(&dropped, FRAG_DEPTH)), (0, depth), "dropped EN {en:#x} compr {compr}");
        }
        for (en, compr) in [(0x1, false), (0x3, true)] {
            assert_eq!(facts(en, compr, false), facts(en, compr, true), "no mask channel: EN {en:#x} compr {compr}");
        }
    }

    /// `Spec::post_depth_coverage` (covdbs2 row 83): the module declares the capability, the extension and the `PostDepthCoverage` mode, with the early tests
    /// it needs; without the early tests the translation is the named refusal; off, nothing of it is declared.
    #[test]
    fn post_depth_coverage_declares_the_mode_beside_the_early_tests() {
        const POST_DEPTH_COVERAGE_MODE: u32 = 4446;
        const EARLY_FRAGMENT_TESTS: u32 = 9;
        const POST_DEPTH_COVERAGE_CAP: u32 = 4447;
        let words = [0xF800_0000 | 0x0F | (1 << 11), 0x0302_0100, 0xBF81_0000];
        let code = crate::decode_program(&words).unwrap();
        let mut spec = ps_spec(&[]);
        spec.mrt[0] = MrtSpec { export_format: 4, class: 0, swz: 0 };
        spec.early_tests = true;
        let off = depth_block_facts(&code, &spec).unwrap();
        assert!(!off.3.contains(&POST_DEPTH_COVERAGE_MODE) && !off.1.contains(&POST_DEPTH_COVERAGE_CAP) && !off.2.iter().any(|e| e == "SPV_KHR_post_depth_coverage"));
        spec.post_depth_coverage = true;
        let on = depth_block_facts(&code, &spec).unwrap();
        assert!(on.3.contains(&POST_DEPTH_COVERAGE_MODE) && on.3.contains(&EARLY_FRAGMENT_TESTS), "{:?}", on.3);
        assert!(on.1.contains(&POST_DEPTH_COVERAGE_CAP), "{:?}", on.1);
        assert!(on.2.iter().any(|e| e == "SPV_KHR_post_depth_coverage"), "{:?}", on.2);
        spec.early_tests = false;
        assert!(depth_block_facts(&code, &spec).unwrap_err().contains("post_depth_coverage_needs_early_tests"));
    }

    /// `Spec::mrtz_alpha_color0` (covdbs2 row 73): the Z export's alpha is stored to the alpha of the Location 0 output, whichever export comes first; the
    /// module has one output at Location 0; off, the alpha is not stored (the stored form).
    #[test]
    fn the_mrtz_alpha_goes_to_the_location_zero_alpha() {
        let colour = [0xF800_0000 | 0x0F | (1 << 11), 0x0302_0100];
        let z = [0xF800_0000 | (8 << 4) | 0x0F | (1 << 11), 0x0302_0100];
        for z_first in [false, true] {
            let words: Vec<u32> = if z_first { [&z[..], &colour[..], &[0xBF81_0000]].concat() } else { [&colour[..], &z[..], &[0xBF81_0000]].concat() };
            let code = crate::decode_program(&words).unwrap();
            let mut spec = ps_spec(&[]);
            spec.mrt[0] = MrtSpec { export_format: 4, class: 0, swz: 0 };
            spec.mrtz_alpha_color0 = true;
            let (a, b) = (translate(&code, &crate::analysis::analyze(&code, 2, 0), &{ let mut s = spec.clone(); s.mrtz_alpha_color0 = false; s }).unwrap(), translate(&code, &crate::analysis::analyze(&code, 2, 0), &spec).unwrap());
            assert_eq!(a.mrt_mask, b.mrt_mask, "the colour outputs are the stored form's");
            assert_ne!(a.spirv, b.spirv, "z first {z_first}: the alpha store changes the module");
        }
    }

    /// The three depth-block flags (bits 39 to 41) are part of the words and of the hash only when set: a spec with them clear has the words and the hash it
    /// always had.
    #[test]
    fn the_depth_block_bits_are_part_of_the_key_only_when_set() {
        use std::hash::{Hash, Hasher};
        let hash = |s: &Spec| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut h);
            h.finish()
        };
        let off = ps_spec(&[(0, false)]);
        for (n, set) in [(40u32, (|s: &mut Spec| s.smask_dropped = true) as fn(&mut Spec)), (41, |s| s.mrtz_alpha_color0 = true), (42, |s| s.post_depth_coverage = true)] {
            let mut on = off.clone();
            set(&mut on);
            assert_ne!(hash(&off), hash(&on), "bit {n}");
            assert_eq!(Spec::from_words(&on.to_words()).as_ref(), Some(&on), "bit {n}");
            let mask = |s: &Spec| u64::from_str_radix(s.to_words().split(' ').nth(6).unwrap(), 16).unwrap();
            assert_eq!(mask(&off) ^ mask(&on), 1 << n, "bit {n}");
        }
    }

    /// `Spec::stencil_dropped` is part of the words and of the hash only when set: a spec with it clear has the words and the hash it
    /// always had, and the words read back with it set.
    #[test]
    fn the_dropped_stencil_bit_is_part_of_the_key_only_when_set() {
        use std::hash::{Hash, Hasher};
        let hash = |s: &Spec| {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            s.hash(&mut h);
            h.finish()
        };
        let off = ps_spec(&[(0, false)]);
        let mut on = off.clone();
        on.stencil_dropped = true;
        assert_ne!(off, on);
        assert_ne!(off.to_words(), on.to_words());
        assert_ne!(hash(&off), hash(&on));
        assert_eq!(Spec::from_words(&on.to_words()).as_ref(), Some(&on));
        assert_eq!(Spec::from_words(&off.to_words()).as_ref(), Some(&off));
        // Only the flag mask differs; bit 36 is a bit of its own (the 36 flags before it keep their places).
        let (a, b): (Vec<String>, Vec<String>) = (off.to_words().split(' ').map(String::from).collect(), on.to_words().split(' ').map(String::from).collect());
        assert_eq!(a.len(), b.len());
        let differing: Vec<usize> = (0..a.len()).filter(|&i| a[i] != b[i]).collect();
        assert_eq!(differing, vec![6]);
        let (ma, mb) = (u64::from_str_radix(&a[6], 16).unwrap(), u64::from_str_radix(&b[6], 16).unwrap());
        assert_eq!(ma ^ mb, 1 << 36);
        // The hash of a spec with it clear is the one before the field existed: it adds no word (the same spec twice, and a clone).
        assert_eq!(hash(&off), hash(&off.clone()));
    }

    /// `mrtz_alpha`: the programs a draw counts `mrtz_alpha_ignored` for: an uncompressed export to the Z target that enables bit 0x8.
    #[test]
    fn mrtz_alpha_is_counted_for_an_uncompressed_z_export_with_the_alpha_channel() {
        let alpha = |target: u32, en: u32, compr: bool| {
            let words = [0xF800_0000 | (target << 4) | en | (u32::from(compr) << 10) | (1 << 11), 0x0302_0100, 0xBF81_0000];
            mrtz_alpha(&crate::decode_program(&words).unwrap())
        };
        for en in 0..16u32 {
            assert_eq!(alpha(8, en, false), en & 8 != 0, "EN {en:#x}");
            // A compressed export has no alpha channel (its bit 3 is the second half of VSRC1), and another target is not the Z target.
            assert!(!alpha(8, en, true), "compressed EN {en:#x}");
            assert!(!alpha(0, en, false), "mrt0 EN {en:#x}");
        }
    }

    /// The colour outputs (Location, Index, component type) of a pixel stage that exports slots 0, 1 and 2, under `mrt`: a form
    /// typed by the draw has one output per slot at the slot's Location; the dual-source form (`MRT_SRC1` on slot 1) has Location 0
    /// at Index 0 and at Index 1, and none for slot 2.
    fn colour_outputs(mrt: [MrtSpec; 8]) -> (Vec<(u32, u32, &'static str)>, u32) {
        let mut words = Vec::new();
        for t in 0..3u32 {
            words.push(0xF800_0000 | (t << 4) | 0xF);
            words.push(0x0302_0100);
        }
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        let mut spec = ps_spec(&[]);
        spec.mrt = mrt;
        let out = translate(&code, &plan, &spec).unwrap();
        let mut loader = rspirv::dr::Loader::new();
        rspirv::binary::parse_words(&out.spirv, &mut loader).unwrap();
        let m = loader.module();
        let deco = |id: u32, d: spirv::Decoration| m.annotations.iter().find_map(|i| match (i.operands.first(), i.operands.get(1), i.operands.get(2)) {
            (Some(rspirv::dr::Operand::IdRef(x)), Some(rspirv::dr::Operand::Decoration(y)), Some(rspirv::dr::Operand::LiteralBit32(v))) if *x == id && *y == d => Some(*v),
            _ => None,
        });
        let mut found = Vec::new();
        for v in m.types_global_values.iter().filter(|i| i.class.opcode == spirv::Op::Variable) {
            if !matches!(v.operands.first(), Some(rspirv::dr::Operand::StorageClass(spirv::StorageClass::Output))) {
                continue;
            }
            let id = v.result_id.unwrap();
            let Some(loc) = deco(id, spirv::Decoration::Location) else { continue };
            // The pointee's type: v4f, v4i or v4u (OpTypePointer, then OpTypeVector of OpTypeFloat / OpTypeInt).
            let ptr = v.result_type.unwrap();
            let pointee = m.types_global_values.iter().find(|i| i.result_id == Some(ptr)).and_then(|i| match i.operands.get(1) {
                Some(rspirv::dr::Operand::IdRef(t)) => Some(*t),
                _ => None,
            }).unwrap();
            let vec = m.types_global_values.iter().find(|i| i.result_id == Some(pointee)).unwrap();
            let Some(rspirv::dr::Operand::IdRef(comp)) = vec.operands.first() else { panic!() };
            let comp = m.types_global_values.iter().find(|i| i.result_id == Some(*comp)).unwrap();
            let ty = match (comp.class.opcode, comp.operands.get(1)) {
                (spirv::Op::TypeFloat, _) => "f",
                (_, Some(rspirv::dr::Operand::LiteralBit32(1))) => "i",
                _ => "u",
            };
            found.push((loc, deco(id, spirv::Decoration::Index).unwrap_or(0), ty));
        }
        found.sort_unstable();
        (found, out.mrt_mask)
    }

    /// Mesa 26.3.2 `ac_translate_colorswap` (`ac_formats.c`) for a plain format, with `swizzle[i]` the channel (0 to 3, least significant
    /// first) that holds component i (R G B A), 4 where it holds none: the tests of its `switch`, as written there (X Y Z W are the
    /// channels 0 to 3 `desc->swizzle` names; the 8 bit and `is_array` cases only matter for the YZWX test). 0 STD, 1 ALT, 2 STD_REV, 3 ALT_REV.
    fn mesa_colorswap(nr_channels: usize, swizzle: [u8; 4], is_array: bool, do_endian_swap: bool) -> Option<u8> {
        let has = |chan: usize, swz: u8| swizzle[chan] == swz;
        const NONE: u8 = 6;
        let (x, y, z, w) = (0u8, 1u8, 2u8, 3u8);
        match nr_channels {
            1 => {
                if has(0, x) { return Some(0) } // X___
                if has(3, x) { return Some(3) } // ___X
            }
            2 => {
                if (has(0, x) && has(1, y)) || (has(0, x) && has(1, NONE)) || (has(0, NONE) && has(1, y)) { return Some(0) } // XY__
                if (has(0, y) && has(1, x)) || (has(0, y) && has(1, NONE)) || (has(0, NONE) && has(1, x)) { return Some(if do_endian_swap { 0 } else { 2 }) } // YX__
                if has(0, x) && has(3, y) { return Some(1) } // X__Y
                if has(0, y) && has(3, x) { return Some(3) } // Y__X
            }
            3 => {
                if has(0, x) { return Some(if do_endian_swap { 2 } else { 0 }) }
                if has(0, z) { return Some(2) } // ZYX
            }
            4 => {
                if has(1, y) && has(2, z) { return Some(0) } // XYZW
                if has(1, z) && has(2, y) { return Some(2) } // WZYX
                if has(1, y) && has(2, x) { return Some(1) } // ZYXW
                if has(1, z) && has(2, w) { return Some(if is_array { 3 } else if do_endian_swap { 1 } else { 3 }) } // YZWX
            }
            _ => {}
        }
        None
    }

    /// covcb2t2r step 1: `mrt_swz`, the order of each COMP_SWAP by channel count, is the order Mesa's function returns that swap for. For every
    /// (channel count, swap) the table gives, the swizzle of its channel list makes the Mesa function return that swap (so the list is the
    /// layout Mesa's swap names); for every channel assignment of every width, the swap Mesa returns is one the table has (the orders it
    /// has no list for, one channel ALT and STD_REV, three channels ALT and ALT_REV, are ones Mesa never returns).
    #[test]
    fn the_channel_order_of_each_swap_is_the_one_mesa_names() {
        for channels in 1..=4usize {
            for swap in 0..4u8 {
                let Some(swz) = mrt_swz(channels as u8, swap) else { continue };
                // The channel list least significant first: channel j stores component `mrt_swz_source(swz, j)`.
                let mut swizzle = [4u8; 4];
                for j in 0..channels {
                    swizzle[mrt_swz_source(swz, j)] = j as u8;
                }
                assert_eq!(mesa_colorswap(channels, swizzle, false, false), Some(swap), "{channels} channels, swap {swap}, list {:?}", (0..channels).map(|j| mrt_swz_source(swz, j)).collect::<Vec<_>>());
            }
        }
        // Every assignment of components to channels: whatever swap Mesa returns has an order in the table.
        fn assignments(n: usize, used: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
            if used.len() == n {
                out.push(used.clone());
                return;
            }
            for c in 0..4 {
                if !used.contains(&c) {
                    used.push(c);
                    assignments(n, used, out);
                    used.pop();
                }
            }
        }
        for channels in 1..=4usize {
            let mut all = Vec::new();
            assignments(channels, &mut Vec::new(), &mut all);
            for list in all {
                let mut swizzle = [4u8; 4];
                for (j, &comp) in list.iter().enumerate() {
                    swizzle[comp] = j as u8;
                }
                for array in [false, true] {
                    for endian in [false, true] {
                        if let Some(swap) = mesa_colorswap(channels, swizzle, array, endian) {
                            assert!(mrt_swz(channels as u8, swap).is_some(), "{channels} channels {list:?} gives swap {swap}");
                        }
                    }
                }
            }
        }
        // The orders no source names.
        assert_eq!([mrt_swz(1, 1), mrt_swz(1, 2), mrt_swz(3, 1), mrt_swz(3, 3)], [None; 4]);
    }

    /// The constituents (ids) of every four-component float `OpCompositeConstruct` of the function of a pixel stage that exports its four
    /// channels from v0 to v3 to slot 0, under `mrt`.
    fn colour_constituents(mrt: [MrtSpec; 8]) -> Vec<Vec<u32>> {
        let words = [0xF800_000Fu32, 0x0302_0100, 0xBF81_0000];
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        let mut spec = ps_spec(&[]);
        spec.mrt = mrt;
        let out = translate(&code, &plan, &spec).unwrap();
        let mut loader = rspirv::dr::Loader::new();
        rspirv::binary::parse_words(&out.spirv, &mut loader).unwrap();
        let m = loader.module();
        let mut found = Vec::new();
        for f in &m.functions {
            for b in &f.blocks {
                for i in &b.instructions {
                    if i.class.opcode == spirv::Op::CompositeConstruct && i.operands.len() == 4 {
                        found.push(i.operands.iter().filter_map(|o| match o { rspirv::dr::Operand::IdRef(x) => Some(*x), _ => None }).collect());
                    }
                }
            }
        }
        found
    }

    /// covcb2t2r: a form with a channel order (`MrtSpec::swz`) writes the colour output's channel `j` from the exported component the order
    /// names, for every order of every channel count; the stored form (swz 0) is the form it always was, byte for byte, and its key
    /// and text are what they were.
    #[test]
    fn a_form_with_a_channel_order_permutes_its_output_channels() {
        let typed = MrtSpec { export_format: 4, class: 0, swz: 0 };
        let mut mrt = [MrtSpec::default(); 8];
        mrt[0] = typed;
        let plain = colour_constituents(mrt);
        let ids = plain.iter().find(|c| c.len() == 4 && c.iter().collect::<std::collections::HashSet<_>>().len() == 4).expect("the export's four components").clone();
        for channels in 1..=4u8 {
            for swap in 0..4u8 {
                let Some(swz) = mrt_swz(channels, swap) else { continue };
                mrt[0].swz = u32::from(swz);
                let got = colour_constituents(mrt);
                if swz == 0 {
                    assert_eq!(got, plain, "identity {channels} {swap}");
                    continue;
                }
                let want: Vec<u32> = (0..4).map(|j| ids[mrt_swz_source(swz, j)]).collect();
                assert!(got.contains(&want), "channels {channels} swap {swap}: want {want:?} in {got:?}");
            }
        }
        // The default's hash and text carry no trace of the field; a set field changes both.
        use std::hash::{Hash, Hasher};
        let h = |m: &MrtSpec| {
            let mut s = std::collections::hash_map::DefaultHasher::new();
            m.hash(&mut s);
            s.finish()
        };
        let mut s = std::collections::hash_map::DefaultHasher::new();
        (4u8, 0u8).hash(&mut s);
        assert_eq!(h(&typed), s.finish());
        assert_ne!(h(&MrtSpec { swz: 1, ..typed }), h(&typed));
    }

    /// covcb2t2r2b: a slot whose target is packed (`cbpack`, the code in `MrtSpec::swz`) has one unsigned output at its Location of the element's
    /// words, whatever the slot's export class (typed or split) was, and the module translates and validates for every number type, order and
    /// endian the plan admits; the slots after it keep their Locations and classes; a slot with no code is as it was.
    #[test]
    fn a_packed_slot_has_one_unsigned_output_for_every_admitted_plan() {
        let typed = MrtSpec { export_format: 4, class: 0, swz: 0 };
        let split = MrtSpec { export_format: 9, class: MRT_SPLIT, swz: 0 };
        let mut admitted = 0;
        for layout in 0..32u32 {
            for ntype in 0..8u32 {
                for swap in 0..4u32 {
                    for endian in 0..4u32 {
                        if cbpack::plan(layout, ntype, swap, endian).is_err() {
                            continue;
                        }
                        let code = cbpack::code_of(layout, ntype, swap, endian);
                        for first in [typed, split] {
                            let mut mrt = [MrtSpec::default(); 8];
                            mrt[0] = MrtSpec { swz: code, ..first };
                            mrt[1] = typed;
                            let (found, mask) = colour_outputs(mrt);
                            assert_eq!(mask, 0b111, "({layout},{ntype},{swap},{endian})");
                            assert_eq!(found[0], (0, 0, "u"), "({layout},{ntype},{swap},{endian}): {found:?}");
                            assert_eq!(found[1], (1, 0, "f"), "({layout},{ntype},{swap},{endian}): {found:?}");
                        }
                        admitted += 1;
                    }
                }
            }
        }
        assert!(admitted > 100, "{admitted}");
        let mut mrt = [MrtSpec::default(); 8];
        mrt[0] = split;
        assert_eq!(mrt_location_count(&mrt, 0b1), 3, "a split slot with no code is the three Locations it was");
        assert!(!mrt_multi(&MrtSpec { swz: cbpack::code_of(10, 2, 0, 0), ..split }));
        assert_eq!(mrt_slot_classes(&MrtSpec { swz: cbpack::code_of(10, 2, 0, 0), ..typed }), &[2]);
    }

    /// A form typed by the draw (each untyped slot has one class: `MrtSpec::class` 0, 1 or 2) has one output at each slot's own
    /// Location, whatever the stored form's classes were; the dual-source form has Location 0 at Index 0 and Index 1 and no
    /// output for a later slot, and still reports every exported slot in `mrt_mask`.
    #[test]
    fn a_form_typed_by_the_draw_and_the_dual_source_form_declare_their_outputs() {
        let typed = |class| MrtSpec { export_format: 1, class, swz: 0 };
        let none = MrtSpec::default();
        let mut mrt = [none; 8];
        mrt[0] = typed(1);
        mrt[1] = typed(2);
        mrt[2] = typed(0);
        assert_eq!(mrt_location_count(&mrt, 0b111), 3);
        assert_eq!(colour_outputs(mrt), (vec![(0, 0, "i"), (1, 0, "u"), (2, 0, "f")], 0b111));
        // The stored form of a split slot: three Locations for slot 0 (float, signed, unsigned), the others after it.
        mrt[0] = typed(MRT_SPLIT);
        assert_eq!(colour_outputs(mrt).0, vec![(0, 0, "f"), (1, 0, "i"), (2, 0, "u"), (3, 0, "u"), (4, 0, "f")]);
        // Dual source: slot 0 typed by the draw, slot 1 the second source.
        mrt[0] = typed(0);
        mrt[1] = MrtSpec { export_format: 4, class: MRT_SRC1, swz: 0 };
        assert!(mrt_dual(&mrt) && !mrt_multi(&mrt[1]));
        assert_eq!(mrt_locations(&mrt, 0b111), [0, 0, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX, u32::MAX]);
        assert_eq!(mrt_location_count(&mrt, 0b111), 1);
        assert_eq!(colour_outputs(mrt), (vec![(0, 0, "f"), (0, 1, "f")], 0b111));
        // A dual-source form of a program that exports slots 0 and 1 only.
        assert_eq!(mrt_location_count(&mrt, 0b10), 1);
        assert_eq!(mrt_location_count(&mrt, 0b100), 0);
    }

    /// The alpha of the exported colour of slot 0 (R, G, B, A moved into v0 to v3 as floats) after `Spec::alpha_fold`, read off the module's
    /// own SPIR-V by evaluating its scalar float operations (constants, bitcasts, register variables, multiplies, adds, subtracts, selects,
    /// ordered equality, GLSL FMin and FMax and the output vector's construction), as the lane that runs it sees it.
    fn fold_export_of(fold: Option<AlphaFolds>, rgba: [f32; 4]) -> [f32; 4] {
        fold_outputs(fold, rgba, false).into_iter().find(|&(index, _)| index == 0).expect("an output at Index 0").1
    }

    /// Every colour output the stage stores, as (its Index decoration, its value): the fold form of `fold_export_of`, with slot 1 marked as the second
    /// source (`MRT_SRC1`) when `dual` (a carry form).
    fn fold_outputs(fold: Option<AlphaFolds>, rgba: [f32; 4], dual: bool) -> Vec<(u32, [f32; 4])> {
        fold_outputs_of(fold, rgba, None, false, if dual { MRT_SRC1_FOLDED } else { 0 })
    }

    /// `fold_outputs` of a program that also exports slot 1 (`second`, after slot 0 or, with `second_first`, before it) with `class` as slot 1's class (`MRT_SRC1`,
    /// `MRT_SRC1_FOLDED`, or 0 for no dual layout). The last value stored to each output is the output's.
    fn fold_outputs_of(fold: Option<AlphaFolds>, rgba: [f32; 4], second: Option<[f32; 4]>, second_first: bool, class: u8) -> Vec<(u32, [f32; 4])> {
        use rspirv::dr::Operand as O;
        use rspirv::spirv::Op;
        use std::collections::HashMap;
        let op = |n: &str| crate::tables::VOP1.iter().find(|(_, x)| x.split('/').next() == Some(n)).unwrap().0 as u32;
        let mut words = Vec::new();
        for (d, v) in rgba.iter().enumerate() {
            words.extend([(0x3F << 25) | ((d as u32) << 17) | (op("v_mov_b32") << 9) | 255, v.to_bits()]);
        }
        let export0 = [0xF800_0000 | 0xF, 0x0302_0100];
        let export1 = [0xF800_0000 | 1 << 4 | 0xF, 0x0706_0504];
        if let Some(sec) = second {
            for (d, v) in sec.iter().enumerate() {
                words.extend([(0x3F << 25) | (((4 + d) as u32) << 17) | (op("v_mov_b32") << 9) | 255, v.to_bits()]);
            }
        }
        match (second.is_some(), second_first) {
            (false, _) => words.extend(export0),
            (true, false) => words.extend(export0.into_iter().chain(export1)),
            (true, true) => words.extend(export1.into_iter().chain(export0)),
        }
        words.push(0xBF81_0000);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 8, 0);
        let mut spec = ps_spec(&[]);
        spec.known_active = true;
        spec.mrt[0] = MrtSpec { export_format: 9, class: 0, swz: 0 };
        if class != 0 {
            spec.mrt[1] = MrtSpec { export_format: 9, class, swz: 0 };
        }
        spec.alpha_fold = fold;
        let out = translate(&code, &plan, &spec).unwrap();
        let m = rspirv::dr::load_words(&out.spirv).expect("a module");
        let id = |o: &O| match o {
            O::IdRef(i) => *i,
            other => panic!("{other:?}"),
        };
        // A value is one scalar or a vector; a pointer is a variable and an access path.
        #[derive(Clone, Debug)]
        enum Val {
            S(u32),
            V(Vec<u32>),
        }
        let mut val: HashMap<Word, Val> = HashMap::new();
        let mut ptr: HashMap<Word, (Word, Vec<u32>)> = HashMap::new();
        let mut mem: HashMap<(Word, Vec<u32>), Val> = HashMap::new();
        let mut stored: Vec<(Word, Val)> = Vec::new();
        let outputs: Vec<Word> = m.types_global_values.iter().filter(|i| i.class.opcode == Op::Variable && matches!(i.operands.first(), Some(O::StorageClass(spirv::StorageClass::Output)))).filter_map(|i| i.result_id).collect();
        let body = m.functions.iter().flat_map(|f| f.blocks.iter()).flat_map(|b| b.instructions.iter());
        for ins in m.types_global_values.iter().chain(body) {
            let scalar = |val: &HashMap<Word, Val>, o: &O| match val.get(&id(o)) {
                Some(Val::S(v)) => Some(*v),
                _ => None,
            };
            let Some(r) = ins.result_id else {
                if ins.class.opcode == Op::Store {
                    let target = id(&ins.operands[0]);
                    if let (Some(k), Some(v)) = (ptr.get(&target), val.get(&id(&ins.operands[1]))) {
                        mem.insert(k.clone(), v.clone());
                        if outputs.contains(&k.0) {
                            stored.push((k.0, v.clone()));
                        }
                    }
                }
                continue;
            };
            let f = |val: &HashMap<Word, Val>, o: &O| scalar(val, o).map(f32::from_bits);
            let v = match ins.class.opcode {
                Op::Constant => match ins.operands.first() {
                    Some(O::LiteralBit32(v)) => Some(Val::S(*v)),
                    _ => None,
                },
                Op::ConstantTrue => Some(Val::S(1)),
                Op::ConstantFalse => Some(Val::S(0)),
                Op::Variable => {
                    ptr.insert(r, (r, Vec::new()));
                    None
                }
                Op::AccessChain => {
                    let (base, mut path) = ptr.get(&id(&ins.operands[0])).cloned().unwrap_or((id(&ins.operands[0]), Vec::new()));
                    for o in &ins.operands[1..] {
                        path.push(scalar(&val, o).unwrap_or(u32::MAX));
                    }
                    ptr.insert(r, (base, path));
                    None
                }
                Op::Load => ptr.get(&id(&ins.operands[0])).and_then(|k| mem.get(k).cloned()),
                Op::Bitcast => val.get(&id(&ins.operands[0])).cloned(),
                Op::FMul => Some(Val::S((f(&val, &ins.operands[0]).unwrap() * f(&val, &ins.operands[1]).unwrap()).to_bits())),
                Op::FAdd => Some(Val::S((f(&val, &ins.operands[0]).unwrap() + f(&val, &ins.operands[1]).unwrap()).to_bits())),
                Op::FSub => Some(Val::S((f(&val, &ins.operands[0]).unwrap() - f(&val, &ins.operands[1]).unwrap()).to_bits())),
                Op::FOrdEqual => Some(Val::S(u32::from(f(&val, &ins.operands[0]).unwrap() == f(&val, &ins.operands[1]).unwrap()))),
                Op::FOrdLessThanEqual => Some(Val::S(u32::from(f(&val, &ins.operands[0]).unwrap() <= f(&val, &ins.operands[1]).unwrap()))),
                Op::Select => match scalar(&val, &ins.operands[0]) {
                    Some(0) => val.get(&id(&ins.operands[2])).cloned(),
                    _ => val.get(&id(&ins.operands[1])).cloned(),
                },
                // GLSL.std.450 Pow is 26, FMin 37 and FMax 40.
                Op::ExtInst if matches!(ins.operands.get(1), Some(O::LiteralExtInstInteger(26 | 37 | 40))) => {
                    let (a, b) = (f(&val, &ins.operands[2]).unwrap(), f(&val, &ins.operands[3]).unwrap());
                    Some(Val::S(match ins.operands[1] {
                        O::LiteralExtInstInteger(37) => a.min(b),
                        O::LiteralExtInstInteger(40) => a.max(b),
                        _ => a.powf(b),
                    }.to_bits()))
                }
                Op::CompositeConstruct => Some(Val::V(ins.operands.iter().filter_map(|o| scalar(&val, o)).collect())),
                Op::CompositeExtract => match (val.get(&id(&ins.operands[0])), ins.operands.get(1)) {
                    (Some(Val::V(v)), Some(O::LiteralBit32(i))) => v.get(*i as usize).map(|x| Val::S(*x)),
                    _ => None,
                },
                _ => None,
            };
            if let Some(v) = v {
                val.insert(r, v);
            }
        }
        assert!(!stored.is_empty(), "no colour output stored");
        let index_of = |var: Word| {
            m.annotations.iter().find_map(|a| match (a.class.opcode, a.operands.as_slice()) {
                (Op::Decorate, [O::IdRef(t), O::Decoration(spirv::Decoration::Index), O::LiteralBit32(i)]) if *t == var => Some(*i),
                _ => None,
            }).unwrap_or(0)
        };
        // The last value stored to each output is the output's (a fold form makes slot 0's output again at the export of the second source).
        let mut last: Vec<(Word, Val)> = Vec::new();
        for (var, v) in stored {
            match last.iter_mut().find(|(x, _)| *x == var) {
                Some(entry) => entry.1 = v,
                None => last.push((var, v)),
            }
        }
        last.into_iter().map(|(var, v)| {
            let Val::V(v) = v else { panic!("a colour output is a vector") };
            assert_eq!(v.len(), 4);
            (index_of(var), [f32::from_bits(v[0]), f32::from_bits(v[1]), f32::from_bits(v[2]), f32::from_bits(v[3])])
        }).collect()
    }

    /// covcb2b2, covcb2b3: the alpha fold form (`Spec::alpha_fold`) of a pixel stage: with no fold the export is the program's colour; with a fold of each
    /// operation the exported alpha is the value the operation gives with the destination alpha read as 1 (and the colour is the program's, or the
    /// program's colour times the factor the fold takes over: min(A, 0) for `rgb_saturate`, A, 1 - A or the second export's for `rgb_mul`). A factor that
    /// reads the second export reads it whether the program exports it before or after slot 0. The carry is the colour and alpha before the fold. The
    /// folds are part of the spec's hash and words, and absent from both when None.
    #[test]
    fn the_alpha_fold_form_exports_the_alpha_the_console_blender_gives() {
        use std::hash::{Hash, Hasher};
        let ff = |constant: f32, slope: f32, second: f32| FoldFactor { constant: constant.to_bits(), slope: slope.to_bits(), second: second.to_bits() };
        let one = ff(1.0, 0.0, 0.0);
        let zero = ff(0.0, 0.0, 0.0);
        let src_a = ff(0.0, 1.0, 0.0);
        let inv_src_a = ff(1.0, -1.0, 0.0);
        let mk = |clamp, op, src, dst, rgb_saturate| AlphaFold { slot: 0, clamp, op, src, dst, rgb_saturate, srgb: 0, carry: false, rgb_mul: FoldRgb::None };
        let set = |f: AlphaFold| AlphaFolds::of([f]);
        let fold = |clamp, op, src, dst, rgb_saturate| set(mk(clamp, op, src, dst, rgb_saturate));
        let rgba = [0.25, 0.5, 0.75, 0.4];
        // No fold: the program's colour, exactly.
        assert_eq!(fold_export_of(None, rgba), rgba);
        for a in [0.0f32, 0.4, 1.0, 1.5, -0.5] {
            let c = [0.25, 0.5, 0.75, a];
            let unit = a.clamp(0.0, 1.0);
            // ADD: A * ONE + (1 - A) (the alpha equation ONE, ONE_MINUS_SRC_ALPHA).
            assert_eq!(fold_export_of(fold(1, FoldOp::Add, one, inv_src_a, false), c)[3], unit * 1.0 + (1.0 + -1.0 * unit));
            assert_eq!(fold_export_of(fold(0, FoldOp::Add, one, inv_src_a, false), c)[3], a * 1.0 + (1.0 + -1.0 * a));
            assert_eq!(fold_export_of(fold(1, FoldOp::Subtract, src_a, one, false), c)[3], unit * unit - 1.0);
            assert_eq!(fold_export_of(fold(1, FoldOp::ReverseSubtract, src_a, one, false), c)[3], 1.0 - unit * unit);
            assert_eq!(fold_export_of(fold(2, FoldOp::Min, zero, zero, false), c)[3], a.clamp(-1.0, 1.0).min(1.0));
            assert_eq!(fold_export_of(fold(0, FoldOp::Max, zero, zero, false), c)[3], a.max(1.0));
            assert_eq!(fold_export_of(fold(1, FoldOp::Max, zero, zero, false), c)[3], 1.0);
            // PASS leaves the alpha; the colour is untouched by every fold but the saturate one.
            assert_eq!(fold_export_of(fold(0, FoldOp::Pass, zero, zero, false), c), c);
            assert_eq!(fold_export_of(fold(1, FoldOp::Add, one, one, false), c)[..3], c[..3]);
            // rgb_saturate: the colour (clamped like the alpha) times min(A, 0); the alpha is left (PASS).
            let sat = fold_export_of(fold(2, FoldOp::Pass, zero, zero, true), [1.5, -0.5, 0.25, a]);
            let m = a.clamp(-1.0, 1.0).min(0.0);
            assert_eq!(sat, [1.0 * m, -0.5 * m, 0.25 * m, a]);
            // rgb_mul SRC_ALPHA and ONE_MINUS_SRC_ALPHA (covcb2b3): the clamped colour times A or 1 - A, the alpha folded as asked.
            for (kind, f) in [(FoldRgb::SrcAlpha, unit), (FoldRgb::OneMinusSrcAlpha, 1.0 - unit)] {
                let got = fold_export_of(set(AlphaFold { rgb_mul: kind, ..mk(1, FoldOp::Add, one, inv_src_a, false) }), [1.5, -0.5, 0.25, a]);
                assert_eq!(got[..3], [1.0 * f, 0.0 * f, 0.25 * f], "{kind:?} a {a}");
                assert_eq!(got[3], unit * 1.0 + (1.0 + -1.0 * unit));
            }
        }
        // The sRGB encoding of the colour of the slots the mask names (Vulkan, Textures, sRGB transfer functions), the alpha and the other slots as they were.
        let encode = |c: f32| {
            let c = c.clamp(0.0, 1.0);
            if c <= 0.0031308 { c * 12.92 } else { c.powf(1.0 / 2.4) * 1.055 - 0.055 }
        };
        let enc = set(AlphaFold { srgb: 1, ..mk(0, FoldOp::Pass, zero, zero, false) });
        for c in [[0.0f32, 0.002, 0.0031308, 0.5], [0.25, 0.75, 1.0, 0.3], [1.5, -0.25, 0.04, 1.0]] {
            let got = fold_export_of(enc, c);
            for k in 0..3 {
                assert!((got[k] - encode(c[k])).abs() < 1e-6, "{c:?} -> {got:?}");
            }
            assert_eq!(got[3], c[3]);
            // Another slot's mask does not encode slot 0.
            assert_eq!(fold_export_of(set(AlphaFold { srgb: 2, ..mk(0, FoldOp::Pass, zero, zero, false) }), c), c);
        }
        // A carry form (`AlphaFold::carry`, the dual-source layout): the first output is the folded colour, the second (Index 1) the colour and alpha before
        // the fold (clamped like the fold's A, a NaN 0), and no output exists but those two; without `carry` there is one output and its words differ.
        let carry = |clamp, op, src, dst, rgb_saturate| set(AlphaFold { carry: true, ..mk(clamp, op, src, dst, rgb_saturate) });
        for a in [0.0f32, 0.4, 1.0, 1.5, -0.5, f32::NAN] {
            let c = [0.25, 1.5, -0.75, a];
            let unit = if a.is_nan() { 0.0 } else { a.clamp(0.0, 1.0) };
            let outs = fold_outputs(carry(1, FoldOp::Add, one, inv_src_a, false), c, true);
            assert_eq!(outs.len(), 2, "{outs:?}");
            let first = outs.iter().find(|o| o.0 == 0).unwrap().1;
            let second = outs.iter().find(|o| o.0 == 1).unwrap().1;
            assert_eq!(first[3], unit * 1.0 + (1.0 + -1.0 * unit));
            assert_eq!(second, [0.25, 1.0, 0.0, unit]);
            let floating = fold_outputs(carry(0, FoldOp::Min, zero, zero, false), [0.25, 0.5, 0.75, a], true);
            if !a.is_nan() {
                assert_eq!(floating.iter().find(|o| o.0 == 1).unwrap().1, [0.25, 0.5, 0.75, a]);
            }
        }
        // No carry: one output, as before (must change nothing).
        assert_eq!(fold_outputs(fold(1, FoldOp::Add, one, inv_src_a, false), rgba, true).len(), 0 + 1);
        assert_eq!(fold_outputs(fold(1, FoldOp::Add, one, inv_src_a, false), rgba, false).len(), 1);
        // A NaN alpha is 0 in a normalized attachment.
        assert_eq!(fold_export_of(fold(1, FoldOp::Add, one, zero, false), [0.0, 0.0, 0.0, f32::NAN])[3], 0.0 * 1.0 + 0.0);
        // The program's second export (covcb2b3): an alpha factor of the second source (SRC1_ALPHA, one minus it) and a colour factor of it
        // (`rgb_mul`) read export 1 of the program whichever of the two exports comes first, and the form has the layout without an output for it.
        let sec_a = ff(0.0, 0.0, 1.0);
        let inv_sec_a = ff(1.0, 0.0, -1.0);
        for second_first in [false, true] {
            for a1 in [0.0f32, 0.3, 1.0, 1.7, -0.4] {
                let sec = [0.9, 0.2, 1.4, a1];
                let u1 = a1.clamp(0.0, 1.0);
                let outs = |f: AlphaFold| fold_outputs_of(AlphaFolds::of([f]), [0.25, 0.5, 0.75, 0.4], Some(sec), second_first, MRT_SRC1_FOLDED);
                let add = outs(mk(1, FoldOp::Add, sec_a, inv_sec_a, false));
                assert_eq!(add.len(), 1, "{add:?}: no output for export 1");
                assert_eq!(add[0].1[3], 0.4 * u1 + (1.0 - u1), "second_first {second_first} a1 {a1}");
                assert_eq!(add[0].1[..3], [0.25, 0.5, 0.75]);
                let colour = outs(AlphaFold { rgb_mul: FoldRgb::Src1Color, ..mk(1, FoldOp::Pass, zero, zero, false) });
                assert_eq!(colour[0].1, [0.25 * 0.9, 0.5 * 0.2, 0.75 * 1.0, 0.4], "second_first {second_first}");
                let one_minus = outs(AlphaFold { rgb_mul: FoldRgb::OneMinusSrc1Alpha, ..mk(1, FoldOp::Pass, zero, zero, false) });
                assert_eq!(one_minus[0].1[..3], [0.25 * (1.0 - u1), 0.5 * (1.0 - u1), 0.75 * (1.0 - u1)]);
                // A carry beside it: Index 1 holds the colour and alpha before the fold, not the program's export.
                let both = fold_outputs_of(AlphaFolds::of([AlphaFold { carry: true, rgb_mul: FoldRgb::Src1Alpha, ..mk(1, FoldOp::Add, one, inv_src_a, false) }]),
                    [0.25, 0.5, 0.75, 0.4], Some(sec), second_first, MRT_SRC1_FOLDED);
                assert_eq!(both.len(), 2, "{both:?}");
                assert_eq!(both.iter().find(|o| o.0 == 1).unwrap().1, [0.25, 0.5, 0.75, 0.4]);
                assert_eq!(both.iter().find(|o| o.0 == 0).unwrap().1[..3], [0.25 * u1, 0.5 * u1, 0.75 * u1]);
            }
        }
        // The program's own second source (`MRT_SRC1`) still has its Index 1 output beside a fold that reads it.
        let own = fold_outputs_of(AlphaFolds::of([mk(1, FoldOp::Add, sec_a, zero, false)]), [0.25, 0.5, 0.75, 0.4], Some([0.9, 0.2, 1.4, 0.5]), false, MRT_SRC1);
        assert_eq!(own.len(), 2, "{own:?}");
        assert_eq!(own.iter().find(|o| o.0 == 1).unwrap().1, [0.9, 0.2, 1.4, 0.5]);
        assert_eq!(own.iter().find(|o| o.0 == 0).unwrap().1[3], 0.4 * 0.5);
        // The words round-trip, and a stored form's words and hash are as they were (no token, no extra hash).
        let mut spec = ps_spec(&[]);
        let plain_words = spec.to_words();
        assert!(!plain_words.contains(" x"));
        assert_eq!(Spec::from_words(&plain_words).unwrap(), spec);
        let plain_hash = {
            let mut h = std::collections::hash_map::DefaultHasher::new();
            spec.hash(&mut h);
            h.finish()
        };
        let two = AlphaFolds::of([mk(1, FoldOp::Add, one, inv_src_a, false), AlphaFold { slot: 2, rgb_mul: FoldRgb::OneMinusSrc1Color, ..mk(2, FoldOp::Min, zero, zero, false) }]);
        assert_eq!(two.map(|s| (s.slots(), s.carry(), s.second_used())), Some((0b101, false, true)));
        assert_eq!(AlphaFolds::of([mk(1, FoldOp::Add, one, one, false), mk(1, FoldOp::Add, one, zero, false)]), None, "one fold a slot");
        let mut seen = std::collections::HashSet::new();
        for f in [carry(1, FoldOp::Add, one, inv_src_a, false), fold(1, FoldOp::Add, one, inv_src_a, false), fold(0, FoldOp::Min, zero, zero, true), fold(2, FoldOp::ReverseSubtract, src_a, one, false),
            fold(0, FoldOp::Pass, zero, zero, true), set(AlphaFold { rgb_mul: FoldRgb::Src1Alpha, ..mk(1, FoldOp::Add, sec_a, inv_sec_a, false) }), two] {
            spec.alpha_fold = f;
            let words = spec.to_words();
            assert_eq!(Spec::from_words(&words).unwrap(), spec, "{words}");
            let mut h = std::collections::hash_map::DefaultHasher::new();
            spec.hash(&mut h);
            assert_ne!(h.finish(), plain_hash);
            assert!(seen.insert(words), "every fold has words of its own");
        }
        assert!(Spec::from_words(&format!("{plain_words} x0.7.0.0.0.0.0.0.0.0.0")).is_none(), "a clamp of 3 is no clamp");
        assert!(Spec::from_words(&format!("{plain_words} x9.0.0.0.0.0.0.0.0.0.0")).is_none(), "a slot after 7 is no slot");
        assert!(Spec::from_words(&format!("{plain_words} x0.0.0.0.0.0.0.0.0.0.9")).is_none(), "a colour factor after 6 is none");
        assert!(Spec::from_words(&format!("{plain_words} x0.0.0.0.0.0.0.0.0.0.0+x0.0.0.0.0.0.0.0.0.0.0")).is_none(), "a slot twice");
    }

    /// The counting kernel (cs 0x10088aa500) sums the class masks with DPP
    /// and v_readlane; its lane 0 adds the wave's total: no election.
    #[test]
    fn lane0_election_not_for_wave_sums() {
        let Some(words) = crate::title_words("count_kernel") else { return };
        let code = crate::decode_program(&words).unwrap();
        assert!(lane0_elections(&code, &cs_spec([8, 8, 1])).is_empty());
    }

    // ---- Coverage round R3: translation rules of the global form, the cache-policy bits, the wave64 lane read and the layout refusals ----

    fn r3_op(t: &[(u16, &str)], name: &str) -> u32 {
        t.iter().find(|(_, x)| x.split('/').next() == Some(name)).unwrap_or_else(|| panic!("{name}")).0 as u32
    }

    /// Opcodes of one kind in a SPIR-V module (OpFunctionCall is 57: the refusal ring's one function is called at each site).
    fn r3_count(spirv: &[u32], opcode: u32) -> usize {
        let (mut i, mut n) = (5, 0);
        while i < spirv.len() {
            n += usize::from(spirv[i] & 0xFFFF == opcode);
            i += ((spirv[i] >> 16) as usize).max(1);
        }
        n
    }

    /// `s_load_dwordx4 s[48:51], s[0:1], 0x8` and, when `known`, `v_mov_b32 v1, 0`, then `load` (a GLOBAL/FLAT/SCRATCH instruction of two words)
    /// and s_endpgm: the translation of it as a compute stage of the plain layout (`bindless`, `addresses`: the fixed layout with the ring).
    fn r3_translate_global(known: bool, load: [u32; 2], bindless: bool, addresses: bool) -> (Plan, R<Output>) {
        let mut words = vec![0xf408_0c00, 0xfa00_0008];
        if known {
            words.push(0x7e00_0000 | 1 << 17 | r3_op(crate::tables::VOP1, "v_mov_b32") << 9 | 128);
        }
        words.extend_from_slice(&load);
        words.push(0xbf81_0000);
        let code = crate::decode_program(&words).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        let mut spec = cs_spec([64, 1, 1]);
        spec.bindless = bindless;
        spec.addresses = addresses;
        spec.resources = plan.resources.iter().map(|r| if r.kind == ResKind::Global { ResSpec::Global } else { ResSpec::Buffer { format: 0, dst_sel: 0xFAC } }).collect();
        let out = translate(&code, &plan, &spec);
        (plan, out)
    }

    /// Row isa-1166 (RDNA 2 ISA 13.8.1, Table 102, the FLAT fields): of a `global_load_dword v1, v1, s48 offset:12` every field the 9205 programs of the
    /// game's files use is handled: SEG 2 with the SGPR base SADDR, the signed 12-bit OFFSET, and GLC, SLC and DLC (cache-policy bits: the loaded value
    /// is the one the memory holds, so the module is the same with and without them; a global atomic's GLC returns the old value, see the MUBUF test
    /// below). The other values are named refusals: LDS = 1 (the data goes to LDS), SADDR NULL or exec_hi (a 64-bit VGPR address: 0 programs in
    /// 20,879), the ADDTID forms, SEG 0 (FLAT) and SEG 1 (SCRATCH): 0 programs. Per frame: no cost beyond the access itself (the bits are read at
    /// translation).
    #[test]
    fn a_global_access_translates_by_its_fields_and_refuses_the_values_it_has_no_form_for() {
        let plain = [0xdc30_800c, 0x0130_0001];
        let ok = |load: [u32; 2]| {
            let out = r3_translate_global(true, load, false, false).1.unwrap();
            assert!(out.warnings.is_empty(), "{:?}", out.warnings);
            out.spirv
        };
        let warns = |known: bool, load: [u32; 2], what: &str| {
            let w = r3_translate_global(known, load, false, false).1.unwrap().warnings;
            assert!(w.iter().any(|m| m.contains(what)), "{what}: {w:?}");
        };
        let base = ok(plain);
        // DLC (bit 12), GLC (16) and SLC (17): the module does not change.
        assert_eq!(ok([plain[0] | 1 << 12 | 1 << 16 | 1 << 17, plain[1]]), base);
        // The signed OFFSET is a field of the access: -4 (0xffc) is another module.
        assert_ne!(ok([plain[0] & !0xfff | 0xffc, plain[1]]), base);
        // LDS = 1; the ADDTID form; SADDR NULL (0x7d: a 64-bit VGPR address); FLAT and SCRATCH.
        warns(true, [plain[0] | 1 << 13, plain[1]], "LDS bit");
        warns(true, [0xdc00_800c | r3_op(crate::tables::GLOBAL, "global_load_dword_addtid") << 18, plain[1]], "unsupported");
        warns(true, [plain[0], 0x017d_0001], "64-bit VGPR address");
        let flat = 0xdc00_000c | r3_op(crate::tables::FLAT, "flat_load_dword") << 18;
        warns(true, [flat, 0x0600_0007], "unsupported");
        let scratch = 0xdc00_4000 | r3_op(crate::tables::SCRATCH, "scratch_load_dword") << 18;
        warns(true, [scratch, 0x0600_0007], "unsupported");
    }

    /// Row proof-0207 (MUBUF GLC, SLC, DLC): the cache-policy bits of a buffer load change no value (RDNA 2 ISA 13.7, MUBUF fields: GLC "globally
    /// coherent (bypass L0 cache) or for atomics, return pre-op value to VGPR", SLC "system level coherent, used in conjunction with DLC to determine
    /// L2 cache policies"), and coherence between waves of a Vulkan shader is made by barriers and the memory model, not by a cache bit: the load
    /// module is the same with and without the three bits. The one value they carry is an atomic's GLC: with it the old value goes to the VGPR, without
    /// it the instruction returns nothing, so the modules differ. Per frame: no cost (read at translation).
    #[test]
    fn the_cache_policy_bits_of_a_buffer_load_change_nothing_and_an_atomics_glc_returns_the_old_value() {
        use crate::tables::MUBUF;
        // s_mov_b32 s7, <word 3>; s_mov_b32 s6, 16; s_mov_b32 s4, 0; s_mov_b32 s5, 0; <mubuf>; s_waitcnt; s_endpgm.
        let make = |name: &str, bits: u32| {
            let words = vec![0xBE87_03FF, 0x1000_5004, 0xBE86_0390, 0xBE84_0380, 0xBE85_0380, (0x38 << 26) | (r3_op(MUBUF, name) << 18) | (1 << 12) | bits, 1 | 1 << 16 | 0x80 << 24, 0xBF8C_0F70, 0xBF81_0000];
            let code = crate::decode_program(&words).unwrap();
            assert_eq!(code[4].base_name(), Some(name));
            let plan = crate::analysis::analyze(&code, 2, 0);
            let mut spec = cs_spec([64, 1, 1]);
            spec.resources = vec![ResSpec::Buffer { format: 0, dst_sel: 0xFAC }];
            let out = translate(&code, &plan, &spec).unwrap();
            assert!(out.warnings.is_empty(), "{:?}", out.warnings);
            out.spirv
        };
        // GLC bit 14, DLC bit 15, SLC bit 17.
        let bits = 1 << 14 | 1 << 15 | 1 << 17;
        assert_eq!(make("buffer_load_dword", 0), make("buffer_load_dword", bits));
        assert_eq!(make("buffer_load_dwordx4", 0), make("buffer_load_dwordx4", bits));
        assert_ne!(make("buffer_atomic_add", 0), make("buffer_atomic_add", 1 << 14));
        // SLC and DLC alone leave an atomic as it is.
        assert_eq!(make("buffer_atomic_add", 0), make("buffer_atomic_add", 1 << 15 | 1 << 17));
    }

    /// Row sh-0225 (MEM_ORDERED, RSRC1 of every stage): the field says in which order the hardware's `s_waitcnt` counters report completions
    /// (LLVM AMDGPUUsage, COMPUTE_PGM_RSRC1: "If 0 vmcnt reports completion of load and atomic with return out of order with sample instructions ...
    /// If 1 vmcnt reports completion of load, atomic with return and sample instructions in order"). The translation runs every memory instruction in
    /// program order, gives its result to the next instruction at once, and `s_waitcnt` is no instruction: the module of a program with loads, an
    /// atomic with return and waits is the same for MEM_ORDERED 0 and 1 and for any wait count. Per frame: no cost (nothing is read at run time).
    #[test]
    fn mem_ordered_changes_no_module() {
        use crate::tables::MUBUF;
        use floatmode::FloatMode;
        // s_mov_b32 s7, <word 3>; s_mov_b32 s6, 16; s_mov_b32 s4, 0; s_mov_b32 s5, 0; <load>; s_waitcnt <w>; <atomic with return (GLC)>; s_waitcnt <w>; s_endpgm.
        let make = |rsrc1: u32, wait: u32| {
            let mubuf = |name: &str, bits: u32| [(0x38 << 26) | (r3_op(MUBUF, name) << 18) | (1 << 12) | bits, 1 | 1 << 16 | 0x80 << 24];
            let mut words = vec![0xBE87_03FF, 0x1000_5004, 0xBE86_0390, 0xBE84_0380, 0xBE85_0380];
            words.extend(mubuf("buffer_load_dword", 0));
            words.push(0xBF8C_0000 | wait);
            words.extend(mubuf("buffer_atomic_add", 1 << 14));
            words.push(0xBF8C_0000 | wait);
            words.push(0xBF81_0000);
            let code = crate::decode_program(&words).unwrap();
            let plan = crate::analysis::analyze(&code, 2, 0);
            let mut spec = cs_spec([64, 1, 1]);
            spec.resources = vec![ResSpec::Buffer { format: 0, dst_sel: 0xFAC }];
            spec.float_mode = Some(FloatMode::from_rsrc1(Stage::Compute, rsrc1));
            let out = translate(&code, &plan, &spec).unwrap();
            assert!(out.warnings.is_empty(), "{:?}", out.warnings);
            out.spirv
        };
        let game = (192u32 << 12) | (1 << 21);
        let ordered = game | 1 << 30;
        let reference = make(game, 0x0F70);
        assert_eq!(reference, make(ordered, 0x0F70), "MEM_ORDERED 1");
        // vmcnt(3), vmcnt(0) with expcnt(0), and no counter wait at all (the default max counts): the same module.
        assert_eq!(reference, make(game, 0x0F73));
        assert_eq!(reference, make(ordered, 0x0F00));
        assert_eq!(reference, make(game, 0x3F7F));
    }

    /// Row proof-0099: a wave64 program's lane read (`v_readlane_b32` with a lane the code does not fix) in a pixel stage reads within the
    /// 32-lane subgroup the card runs it in: Vulkan gives a subgroup operation only the invocations of the subgroup (spec, "Subgroups"; the subgroup
    /// size is the device's), so a lane above 31 of a 64-lane wave is no invocation here, and the stage is refused by name
    /// (`wave64 lane read within the 32-lane subgroup`). The same program in a wave32 stage reads its lane and says nothing. (The compute and the
    /// subgroup-wave forms exchange through workgroup memory or are subgroup waves: `subgroup_waves`.)
    #[test]
    fn a_wave64_pixel_stage_refuses_a_lane_read_it_cannot_make_in_its_subgroup() {
        // v_readlane_b32 s8, v0, s4; s_endpgm.
        let words = [0xd500_0000 | r3_op(crate::tables::VOP3, "v_readlane_b32_e64") << 16 | 8, 0x100 | 4 << 9, 0xbf81_0000];
        let code = crate::decode_program(&words).unwrap();
        assert_eq!(code[0].base_name(), Some("v_readlane_b32"));
        let plan = crate::analysis::analyze(&code, 2, 0);
        let run = |wave64: bool, stage: Stage| {
            let mut spec = ps_spec(&[]);
            spec.stage = stage;
            spec.wave64 = wave64;
            translate(&code, &plan, &spec).unwrap().warnings
        };
        let refused = |w: &[String]| w.iter().any(|m| m.contains("wave64 lane read within the 32-lane subgroup"));
        assert!(refused(&run(true, Stage::Fragment)));
        assert!(!refused(&run(false, Stage::Fragment)));
    }

    /// Rows proof-0197 and proof-0199: a GPU-resolved stage (`Spec::gpu_loads`, `gpu_res`) needs the device addresses (`Spec::addresses`) and reads a
    /// buffer it does not write (a V#: not a global base, not an image); a batched pixel stage whose own input is the batch varying's location is
    /// refused (the runtime prepares that pair unbatched). Each is a named `Err`, and the neighbouring value of each (addresses on, a read-only
    /// buffer, another input location) is not refused.
    #[test]
    fn a_gpu_resolved_stage_and_a_batched_pixel_stage_are_refused_by_name_for_what_they_cannot_hold() {
        let message = |r: R<Output>| r.err().unwrap_or_default();
        let code = crate::decode_program(&[0xf408_0c00, 0xfa00_0008, 0x7e02_0280, 0xdc30_800c, 0x0130_0001, 0xbf81_0000]).unwrap();
        let plan = crate::analysis::analyze(&code, 2, 0);
        assert_eq!(plan.resources.iter().map(|r| r.kind).collect::<Vec<_>>(), vec![ResKind::Global]);
        let mut spec = cs_spec([64, 1, 1]);
        spec.gpu_loads = 1;
        assert!(message(translate(&code, &plan, &spec)).contains("GPU-resolved chains need device addresses"));
        // With the addresses, a resource that is not a read-only buffer (a global base) is refused.
        spec.addresses = true;
        spec.gpu_loads = 0;
        spec.gpu_res = 1;
        assert!(message(translate(&code, &plan, &spec)).contains("GPU-resolved resource 0 is not a read-only buffer"));
        // A batched pixel stage that reads the batch varying's location (BATCH_VARYING) as its own input.
        let ps = crate::decode_program(&[0xbf81_0000]).unwrap();
        let ps_plan = crate::analysis::analyze(&ps, 2, 0);
        let batched = |param: u32| {
            let mut spec = ps_spec(&[(param as u8, false)]);
            spec.batched = true;
            message(translate(&ps, &ps_plan, &spec))
        };
        assert!(batched(BATCH_VARYING).contains("a batched pixel stage reads parameter"));
        assert!(!batched(0).contains("a batched pixel stage reads parameter"));
    }

    /// Row proof-0198: the fixed layout (`Spec::bindless`) has no form for a batched translation or for a written buffer's marks (and, in
    /// `the_fixed_layout_reads_the_sgpr_data_by_address_and_refuses_a_descriptor_buffer`, a buffer with no device address): each is the named
    /// `layout_fixed_unsupported:<why>`, and the same stage of the plain layout is not refused.
    #[test]
    fn the_fixed_layout_refuses_a_batched_translation_and_marks_by_name() {
        let code = crate::decode_program(&[0xBF81_0000]).unwrap();
        let mut plan = crate::analysis::analyze(&code, 4, 0);
        let mut fixed = cs_spec([64, 1, 1]);
        fixed.bindless = true;
        fixed.batched = true;
        assert_eq!(translate(&code, &plan, &fixed).err().as_deref(), Some("layout_fixed_unsupported:batched"));
        let mut plain = cs_spec([64, 1, 1]);
        plain.batched = true;
        assert!(!translate(&code, &plan, &plain).err().unwrap_or_default().contains("layout_fixed_unsupported"));
        // A written buffer with write marks.
        plan.resources.push(crate::analysis::Resource {
            kind: ResKind::Buffer,
            dwords: Vec::new(),
            written: true,
            read: false,
            formatted: false,
            atomic: false,
            table: None,
            extent: None,
            proven_extent: None,
            proven_index: 0,
            proven_voffset: 0,
            proven_soffset: 0,
            scalar: false,
        });
        let mut marks = cs_spec([64, 1, 1]);
        marks.bindless = true;
        marks.write_marks = true;
        assert_eq!(translate(&code, &plan, &marks).err().as_deref(), Some("layout_fixed_unsupported:marks"));
    }

    /// Row proof-0162 (and the fixed-layout rule behind it, `global_ring_of_form`): a global pointer whose accesses the analysis could not bound
    /// (`unproven_global`) is read and written by address in the fixed layout with the refusal ring: each access is a call of the module's refusal
    /// function for a lane outside the extent the CPU binds (`CODE_GLOBAL_OUT_OF_EXTENT`, compare and branch per access, one append for a lane that
    /// fails). A pointer the code bounds (v1 = 0) has no ring; neither has the plain layout or a layout with no device addresses.
    #[test]
    fn an_unbounded_global_pointer_in_the_fixed_layout_names_a_lane_outside_its_extent() {
        let load = [0xdc30_800c, 0x0130_0001];
        let calls = |known: bool, bindless: bool, addresses: bool| {
            let (plan, out) = r3_translate_global(known, load, bindless, addresses);
            assert_eq!(unproven_global(&plan.resources[0]), !known);
            assert_eq!(global_ring_of_form(&plan, &{ let mut s = cs_spec([64, 1, 1]); s.addresses = addresses; s }, bindless), !known && bindless && addresses);
            out.map(|o| r3_count(&o.spirv, 57))
        };
        assert!(calls(false, true, true).unwrap() > 0, "a call at the unproven access");
        assert_eq!(calls(true, true, true), Ok(0), "proven by the code: no ring");
        assert_eq!(calls(false, false, false), Ok(0), "the plain layout has no ring");
        // The fixed layout without device addresses has no form for a global base at all: the named refusal.
        assert_eq!(calls(false, true, false), Err("layout_fixed_unsupported:buffer_descriptor".to_string()));
    }

    pub(super) fn table_load_code() -> [u32; 10] {
        use crate::tables::{MIMG, MUBUF, SOP2};
        // s_and_b32 s2, s2, 3; s_lshl_b32 s2, s2, 5; s_load_dwordx8 s[8:15], s[0:1], s2; s_waitcnt; image_load v[4:7], v[0:2], s[8:15];
        // buffer_store_dwordx4 v[4:7], v0, s[4:7]; s_endpgm.
        [
            (0b10 << 30) | (r3_op(SOP2, "s_and_b32") << 23) | (2 << 16) | ((128 + 3) << 8) | 2,
            (0b10 << 30) | (r3_op(SOP2, "s_lshl_b32") << 23) | (2 << 16) | ((128 + 5) << 8) | 2,
            0xf40c_0200,
            0x0400_0000,
            0xbf8c_c07f,
            (0x3C << 26) | (r3_op(MIMG, "image_load") << 18) | (0xF << 8) | (1 << 3),
            4 << 8 | 2 << 16,
            (0x38 << 26) | (r3_op(MUBUF, "buffer_store_dwordx4") << 18) | (1 << 13),
            4 << 8 | 1 << 16 | 0x80 << 24,
            0xBF81_0000,
        ]
    }

    /// Rows proof-0160 and proof-0161: a bindless image table names both an index outside the table's declared count
    /// (`CODE_IMAGE_TABLE_INDEX_OUT_OF_RANGE`) and an entry that holds the null slot (`CODE_IMAGE_TABLE_ENTRY`).
    #[test]
    fn an_image_table_in_the_fixed_layout_names_an_index_past_the_table_and_an_empty_entry() {
        let code = crate::decode_program(&table_load_code()).unwrap();
        let plan = crate::analysis::analyze_opts(&code, 8, 0, false);
        assert_eq!(plan.resources.iter().map(|r| r.kind).collect::<Vec<_>>(), vec![ResKind::Global, ResKind::ImageTable, ResKind::Buffer]);
        let make = |bindless: bool| {
            let mut spec = cs_spec([64, 1, 1]);
            spec.user_sgprs = 8;
            spec.bindless = bindless;
            spec.addresses = bindless;
            spec.resources = vec![ResSpec::Global, ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false }, ResSpec::Buffer { format: 0, dst_sel: 0xFAC }];
            spec
        };
        let fixed_spec = make(true);
        let fixed = translate(&code, &plan, &fixed_spec).unwrap();
        assert!(r3_count(&fixed.spirv, 57) >= 2, "an index site and an entry site: {}", r3_count(&fixed.spirv, 57));
        let (diagnostic, _, _) = translate_table_probe(&code, &plan, &fixed_spec, SgFrame::Exact32, 0, false).unwrap();
        assert_ne!(fixed.spirv, diagnostic.spirv);
        assert_eq!(fixed.spirv, translate(&code, &plan, &fixed_spec).unwrap().spirv);
        // (The plain layout has no ring: its module, where it is made, has no call of the refusal function.)
        if let Ok(plain) = translate(&code, &plan, &make(false)) {
            assert_eq!(r3_count(&plain.spirv, 57), 0);
        }
    }

    #[test]
    fn graphics_image_table_draw_index_respects_emitted_interface_and_limits() {
        let code = crate::decode_program(&table_load_code()).unwrap();
        let plan = crate::analysis::analyze_opts(&code, 8, 0, false);
        let mut spec = cs_spec([64, 1, 1]);
        spec.stage = Stage::Vertex;
        spec.user_sgprs = 8;
        spec.bindless = true;
        spec.addresses = true;
        spec.bary_gs = true; // The device offers it, but this code has no geometry stage.
        spec.resources = vec![ResSpec::Global, ResSpec::Image { dim: ImageDim::D2, class: NumClass::Float, depth: false },
            ResSpec::Buffer { format: 0, dst_sel: 0xFAC }];
        spec.out_semantics = vec![(semantic::ZERO_PARAM, 2), (semantic::ZERO_PARAM, 5)];
        let canonical = translate(&code, &plan, &spec).unwrap().spirv;
        let varying = |location, limit| translate_table_probe_draw(&code, &plan, &spec, SgFrame::Exact32, 0,
            false, TableProbeDrawIndex::Varying(location), limit).map(|(out, _, _)| out.spirv);
        for location in [2, 5] {
            assert_eq!(varying(location, 128), Err(TABLE_PROBE_VARYING_CONFLICT.into()));
        }
        assert_eq!(varying(0, 8), Err(TABLE_PROBE_VARYING_LIMIT.into()));
        assert_eq!(varying(32, 128), Err(TABLE_PROBE_VARYING_LIMIT.into()));
        assert_ne!(varying(0, 128).unwrap(), canonical);
        assert_eq!(translate(&code, &plan, &spec).unwrap().spirv, canonical);
    }

    #[test]
    fn graphics_image_tables_load_from_the_declared_extent_and_overflow_address() {
        use rspirv::spirv::Op;
        let code = crate::decode_program(&table_load_code()).unwrap();
        let plan = crate::analysis::analyze_opts(&code, 8, 0, false);
        let res = plan.resources.iter().position(|r| r.kind == ResKind::ImageTable).unwrap();
        let row = bind_info_offset(&plan) + BIND_INFO_DWORDS * res as u32;
        let fixed = table_block_offset(&plan) + IMAGE_TABLE_LEN * table_slot(&plan, res);
        for stage in [Stage::Vertex, Stage::Fragment, Stage::Compute] {
            for class in [NumClass::Float, NumClass::Any] {
                let mut spec = cs_spec([64, 1, 1]);
                spec.stage = stage;
                spec.user_sgprs = 8;
                spec.bindless = true;
                spec.addresses = true;
                spec.resources = vec![ResSpec::Global, ResSpec::Image { dim: ImageDim::D2, class, depth: false }, ResSpec::Buffer { format: 0, dst_sel: 0xFAC }];
                let canonical = translate_for_stage(&code, &plan, &spec, SgFrame::Exact32, 0, false).unwrap();
                let (probe, _, _) = translate_table_probe(&code, &plan, &spec, SgFrame::Exact32, 0, false).unwrap();
                let out = translate_for_stage(&code, &plan, &spec, SgFrame::Exact32, 0, false).unwrap();
                assert_eq!(out.spirv, canonical.spirv);
                assert_ne!(probe.spirv, out.spirv);
                let module = rspirv::dr::load_words(&out.spirv).unwrap();
                let insts: Vec<_> = module.functions.iter().flat_map(|f| &f.blocks).flat_map(|b| &b.instructions).collect();
                let defs: HashMap<_, _> = module.types_global_values.iter().chain(insts.iter().copied()).filter_map(|i| Some((i.result_id?, i))).collect();
                let args = |id, op| defs.get(&id).filter(|i| i.class.opcode == op).map(|i| i.operands.as_slice());
                let id = |ins: &[Operand], n: usize| ins[n].unwrap_id_ref();
                let constant = |w| args(w, Op::Constant).and_then(|a| match a { [Operand::LiteralBit32(v)] => Some(*v), _ => None });
                // Physical SGPR loads address base + 4 * index. Recover the dword index from the emitted load.
                let load_at = |w| -> Option<Word> {
                    let load = args(w, Op::Load)?;
                    let ptr = args(id(load, 0), Op::ConvertUToPtr)?;
                    let addr = args(id(ptr, 0), Op::IAdd)?;
                    let bytes = args(id(addr, 1), Op::ShiftLeftLogical)?;
                    let index = args(id(bytes, 0), Op::UConvert)?;
                    Some(id(index, 0))
                };
                let uses_overflow = |w| -> Option<()> {
                    let select = args(load_at(w)?, Op::Select)?;
                    let in_fixed = args(id(select, 0), Op::ULessThan)?;
                    let safe = id(in_fixed, 0);
                    let checked = args(safe, Op::Select)?;
                    let in_range = args(id(checked, 0), Op::ULessThan)?;
                    let near = args(id(select, 1), Op::IAdd)?;
                    let far = args(id(select, 2), Op::IAdd)?;
                    let past = args(id(far, 1), Op::ISub)?;
                    (constant(id(in_fixed, 1)) == Some(IMAGE_TABLE_LEN)
                        && load_at(id(in_range, 1)).and_then(constant) == Some(row + TABLE_ROW_LEN)
                        && constant(id(near, 0)) == Some(fixed) && id(near, 1) == safe
                        && load_at(id(far, 0)).and_then(constant) == Some(row + TABLE_ROW_OVERFLOW)
                        && id(past, 0) == safe && constant(id(past, 1)) == Some(IMAGE_TABLE_LEN)).then_some(())
                };
                assert!(insts.iter().filter_map(|i| i.result_id).any(|w| uses_overflow(w).is_some()), "{stage:?} {class:?}");
            }
        }
    }
}
