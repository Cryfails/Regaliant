//! Specialized graphics forms that a draw can select from a session cache.
//! Startup can resolve the required keys with preflight and seal the cache
//! before command issue. Unsealed sessions can still queue work on the worker.
//!
//! Three kinds of draw need one, all about the colour outputs of the pixel stage (`rdna::translate::MrtSpec`):
//!
//! * the stored form of a stage whose untyped colour slots (export formats 1, 2, 3, 9) would take more output Locations than the
//!   device has dropped the signed (then the unsigned) class of its highest multi-class slots (`rdna::translate::mrt_fit`); a draw
//!   that binds a target of a dropped class to such a slot is served by the form that writes that slot as the target's class;
//! * a draw whose blend equation of attachment 0 reads the second source (the blend factors `SRC1_*`) is served by the dual-source
//!   form: the program's export 0 at Location 0 Index 0 and its export 1 at Location 0 Index 1, and no other colour output.
//!
//! * a draw whose colour target stores the components in another order than its format's own (CB_COLORn_INFO.COMP_SWAP with no Vulkan
//!   format of the same bytes: `format_table::color_plan`, `ColorTarget::swap`) is served by the form whose output channels for that slot
//!   are permuted by the order (`FormKey::swaps`, `MrtSpec::swz`); an attachment view cannot swizzle (Vulkan requires an identity swizzle
//!   for a colour attachment view), so the order is in the shader.
//!
//! The form comes from the same translator and the same program; only the `Spec`'s colour slots differ
//! (`stagedecode::second_form_spec`), so its bindings, push constants and SGPR data are the stored program's (checked when the form is
//! built: a form whose layout differs is refused, `second_form_layout_differs`). The fragment object is created unlinked next to the
//! stored vertex object (VK_EXT_shader_object), against the stored program's set layouts and push ranges. Nothing compiles on the
//! frame thread: one worker thread translates and creates, the frame only looks the key up (one hash lookup per draw that needs a
//! form; a draw served by the stored form pays nothing).
//!
//! A third kind needs no pixel program of the game's: a draw with no pixel stage (or one whose pixel stage the game never invokes) that needs a
//! pixel-stage output Vulkan fixes in the fragment shader (`rdna::translate::psout`: the per-pixel AA masks as a `SampleMask` output, the depth
//! offset of line and point primitives as a `FragDepth` output). The form is a generated minimal pixel stage (the translation of a program that
//! only ends, with the output forms of the key: no bindings, no inputs, no colour output) next to the stored vertex object, which is made again
//! with `nextStage` FRAGMENT where the stored one was made for a program with no fragment stage (`FormKey::generated`; its source is the
//! vertex stage's). The form owns the objects it made (`GraphicsProgram::generated`).
//!
//! Preflight and waiting replays can wait for an outstanding request. Live
//! issue sees `form_pending` and owns retention of the original draw.
//! A sealed cache reports `form_unprepared` for a key absent at startup.
//!
//! The vertex kind (`covpa2v2`): a draw whose rasterizer state Vulkan fixes in the vertex shader (user clip planes as `ClipDistance` or `CullDistance`
//! outputs, the programmable near plane, the position transform of the window-space vertex formats, a mirrored x or a degenerate scale) is served by a
//! second form of the program's vertex stage, `FormKey::pa`'s vertex fields: the translator's `Spec::pa_form`, created next to the stored pixel object the same way
//! (`create_vertex_form`), the per-draw values in the vertex form block of the stage's SGPR data (`pastate::vertex_block`). A key with both kinds has both
//! objects; the pixel stage's own kind (the linear interpolation of PERSP_CORR_DIS) is `FormKey::pa`'s `persp_off`.

use super::issue::allwhy::what_if::translation_seal::{self, Adopted};
use super::issue::seam::{Generated, GraphicsProgram};
use super::stagedecode::Code;
use crate::gpu::shaders::Translated;
use parking_lot::{Condvar, Mutex};
use rdna::translate::{self, MrtSpec, PaForm};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::Arc;
use std::time::Instant;

/// The most second forms one session builds (the owner's limit, G279: "unless it's over 1000 shaders for the game").
pub const BUDGET: usize = 1000;

pub mod refusal {
    /// A draw needs a second form and the session has built [`super::BUDGET`] already.
    pub const BUDGET: &str = "second_form_budget";
    /// The draw needs a second form that is being built (live play): held back, drawn once ready.
    pub const PENDING: &str = "form_pending";
    /// The prepared-only store has no matching form for this command.
    pub const UNPREPARED: &str = "form_unprepared";
    /// The translator refused the program in the form (or it warns where the stored form does not).
    pub const TRANSLATE: &str = "second_form_translate_failed";
    /// The form's bindings or push constants are not the stored program's.
    pub const LAYOUT_DIFFERS: &str = "second_form_layout_differs";
    /// The device refused the fragment object.
    pub const CREATE: &str = "second_form_create_failed";
    /// The form's builder panicked.
    pub const PANICKED: &str = "second_form_builder_panicked";
    /// The stored program holds no objects to create the form against, or the stage keeps no source to translate again.
    pub const NO_SOURCE: &str = "second_form_no_source";
    /// A pair specialization must start with the same linked stage as its base program.
    pub const LINKED_SPEC: &str = "second_form_linked_spec_unavailable";
    /// A rect-list form on a device without the geometry stage (the device's own report).
    pub const RECT_GEOMETRY: &str = "rect_list_geometry_unoffered";
    /// A rect-list draw whose vertex stage is a batched one: its batch varying is not in the parameter mask the geometry stage passes.
    pub const RECT_BATCHED: &str = "rect_list_vs_batched";
    /// A rect-list draw whose vertex stage writes the layer or the viewport index, with no free location left for the varying that carries it
    /// to the geometry stage (all 32 are the stage's parameters).
    pub const RECT_VS_OUT: &str = "rect_list_vs_output_unpassed";
    /// A copy form of a layered draw on a device without the geometry capability (the fetch stage reads the `Layer` input; the device's own report).
    pub const COPY_LAYERED: &str = "db_copy_layered_unoffered";
}

/// What a draw's pixel stage keeps so a second form can be made of it: its program and its translation (spec, plan, output).
/// Two reference counts a draw.
#[derive(Clone)]
pub struct FormSource {
    pub code: Arc<Code>,
    pub tr: Arc<Translated>,
    /// The exact specialization the store keeps for the stage (the stored program's own layout: the fixed layout of a bindless store), where the store knows it
    /// (`FormRequest::stored`, asked once for a key a vertex or linear form needs). None: the decode's spec (`tr.spec`).
    pub stored: Option<Arc<translate::Spec>>,
}

impl std::fmt::Debug for FormSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FormSource({:#x})", self.code.hash)
    }
}

/// A second form: the stored program's key and what the draw needs different. `classes` holds two bits per colour slot: 0 the stored
/// form's, else the target class plus one (1 float, 2 signed, 3 unsigned) the slot is written as. `dual`: the dual-source form
/// (the slot 0 class is the target's, slot 1 is the second source).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct FormKey {
    pub vertex: u64,
    pub pixel: u64,
    pub instance_slot: Option<u8>,
    pub shared: Option<u64>,
    pub rt: Option<u64>,
    pub classes: u16,
    pub dual: bool,
    /// The pixel stage's output forms Vulkan fixes in the shader (`rdna::translate::psout`): the per-pixel AA masks (a `SampleMask` output, or the
    /// covered-samples input) and the depth offset of line and point primitives (a `FragDepth` output). The default is the stored form's.
    pub out: translate::psout::PsOut,
    /// A generated minimal pixel stage (`build_generated`): the draw has no pixel stage to make a form of. `pixel` is then the code hash of the pixel
    /// stage the draw never invokes, or 0; the key's source is the vertex stage's.
    pub generated: bool,
    /// The rasterizer-state forms (`covpa2v2`, `rdna::translate::PaForm`): the vertex stage's user clip planes, programmable near plane and position transform, and
    /// the pixel stage's linear interpolation. Default: none.
    pub pa: PaForm,
    /// Per colour slot: 0 where the stored form's channel order serves, else the order the slot's target stores its components in
    /// (`format_table::ColorPlan::swz`), so the form permutes that slot's output channels (`rdna::translate::MrtSpec::swz`).
    pub swz: [u32; 8],
    /// The depth-block kinds (`kind::*`, bits): what else the draw needs of the program's form beside the colour outputs (covdbs2).
    pub kinds: u8,
    /// The folds of the colour exports of the draw's slots for FORCE_DST_ALPHA_1 (`rdna::translate::AlphaFolds`; covcb2b2, covcb2b3), None for the stored form's.
    pub fold: Option<translate::AlphaFolds>,
}

/// The depth-block kinds a second form can have (`FormKey::kinds`); each changes only the Z export or the coverage of the stored program.
pub mod kind {
    /// The Z export's mask channel is left out (`Spec::smask_dropped`): the draw's DB_SHADER_CONTROL.MASK_EXPORT_ENABLE is clear.
    pub const MASK_DROP: u8 = 1;
    /// The Z export's alpha is the Location 0 alpha (`Spec::mrtz_alpha_color0`): COVERAGE_TO_MASK_ENABLE.
    pub const MRTZ_ALPHA_L0: u8 = 2;
    /// The coverage input is the post-depth coverage (`Spec::post_depth_coverage`): PRE_SHADER_DEPTH_COVERAGE_ENABLE.
    pub const POST_DEPTH_COV: u8 = 4;
    /// The Z export's stencil channel is left out (`Spec::stencil_dropped`): no reachable consumer reads the exported reference.
    pub const STENCIL_DROP: u8 = 8;
    /// One pass of a stencil export drawn as passes (`targets::StencilBitPlan`, `targets::StencilClassPlan`; a device without VK_EXT_shader_stencil_export): the
    /// module has no stencil export (`Spec::stencil_dropped`, as `STENCIL_DROP`) and discards the fragments outside the pass. Which pass is in the key's `pa`
    /// (`PaForm::stencil_bit`, `PaForm::stencil_class`: exactly one is set), so every pass of every draw is its own key; `FormKey::with_stencil_pass` builds it.
    /// The clearing pass of a bit plan and a class pass of every fragment (mask 0) are the stored module and carry no kind.
    pub const STENCIL_PASS: u8 = 16;
}

/// Sets the `Spec` fields of the depth-block kinds of `key` on a form's spec (the one line `stagedecode::second_form_spec` adds).
pub fn db_kinds(spec: &mut translate::Spec, key: &FormKey) {
    spec.smask_dropped = key.kinds & kind::MASK_DROP != 0;
    spec.mrtz_alpha_color0 = key.kinds & kind::MRTZ_ALPHA_L0 != 0;
    spec.post_depth_coverage = key.kinds & kind::POST_DEPTH_COV != 0;
    if key.kinds & kind::STENCIL_DROP != 0 {
        spec.stencil_dropped = true;
    }
    if key.kinds & kind::STENCIL_PASS != 0 {
        // The pass module: no export (the discard reads the value), and the pass the key names. `second_form_spec` gave the form's `pa_form` its linear interpolation only.
        spec.stencil_dropped = true;
        spec.pa_form.stencil_bit = key.pa.stencil_bit;
        spec.pa_form.stencil_class = key.pa.stencil_class;
    }
}

impl FormKey {
    /// Whether the key has a form of the vertex stage.
    pub fn vertex_part(&self) -> bool {
        self.pa.vertex_part()
    }

    /// Whether the key has a form of the pixel stage: the linear interpolation, or any other field of the key (the colour classes, the dual-source form, and every
    /// field another kind adds) that is not the vertex part or the identity of the program.
    pub fn pixel_part(&self) -> bool {
        let identity = FormKey { vertex: self.vertex, pixel: self.pixel, instance_slot: self.instance_slot, shared: self.shared, rt: self.rt, ..FormKey::default() };
        self.pa.persp_off || self.pa.stencil_bit.is_some() || self.pa.stencil_class.is_some() || FormKey { pa: PaForm::default(), ..*self } != identity
    }

    /// The key of one pass of a stencil export (`targets::StencilBitPass::pa_form`, `targets::StencilClassPass::pa_form`) of the draw whose key is `self`: the same key
    /// with the pass's pixel module (`kind::STENCIL_PASS`, `pa.stencil_bit` or `pa.stencil_class`). A form with neither field (the clearing pass, a class pass of every
    /// fragment) is the stored module: `self` unchanged. Refused as `second_form_translate_failed` for a form no plan makes (both fields; a bit above 7; a class of mask 0
    /// or with a bit outside its mask), the same words `PaForm::from_bits` refuses.
    pub fn with_stencil_pass(self, form: PaForm) -> Result<FormKey, &'static str> {
        let valid = match (form.stencil_bit, form.stencil_class) {
            (None, None) => return Ok(self),
            (Some(bit), None) => bit <= 7,
            (None, Some((value, mask))) => mask != 0 && value & !mask == 0,
            (Some(_), Some(_)) => false,
        };
        if !valid {
            return Err(refusal::TRANSLATE);
        }
        let pa = PaForm { stencil_bit: form.stencil_bit, stencil_class: form.stencil_class, ..self.pa };
        Ok(FormKey { pa, kinds: self.kinds | kind::STENCIL_PASS, ..self })
    }

    /// The class (0 float, 1 signed, 2 unsigned) the key gives slot `n`, None where it keeps the stored form's.
    pub fn class_of(&self, n: usize) -> Option<u8> {
        match self.classes >> (2 * n) & 3 {
            0 => None,
            c => Some(c as u8 - 1),
        }
    }

    /// `swz` of slots with an order `(slot, swz)`.
    pub fn pack_swz<Z: Into<u32>>(orders: impl IntoIterator<Item = (usize, Z)>) -> [u32; 8] {
        let mut out = [0u32; 8];
        for (n, z) in orders {
            out[n] = z.into();
        }
        out
    }

    /// `classes` of slots typed `(slot, class)`.
    pub fn pack(typed: impl IntoIterator<Item = (usize, u8)>) -> u16 {
        typed.into_iter().fold(0u16, |m, (n, c)| m | (u16::from(c) + 1) << (2 * n))
    }
}

/// The colour outputs of a form as the draw maps its attachments by (what `StageIo::mrt_*` holds for a stored form).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MrtMap {
    /// The slots that write more than one class (bit each), exported ones only.
    pub split: u8,
    /// The output classes each slot writes (a bit per class: 0 float, 1 signed, 2 unsigned).
    pub classes: [u8; 8],
    /// The first output Location of every slot.
    pub at: [u32; 8],
    /// How many Locations the colour outputs take.
    pub count: u32,
    /// The dual-source form: only attachment 0 is written (Location 0), every other attachment is unwritten.
    pub dual: bool,
}

impl MrtMap {
    /// The map of colour slots `mrt` of a stage that exports `mask`.
    pub fn of(mrt: &[MrtSpec; 8], mask: u32) -> MrtMap {
        MrtMap {
            split: (0..8u8).filter(|&n| translate::mrt_multi(&mrt[n as usize]) && mask >> n & 1 != 0).fold(0, |m, n| m | 1 << n),
            classes: std::array::from_fn(|n| translate::mrt_slot_classes(&mrt[n]).iter().fold(0, |m, &c| m | 1 << c)),
            at: translate::mrt_locations(mrt, mask),
            count: translate::mrt_location_count(mrt, mask),
            dual: translate::mrt_dual(mrt),
        }
    }
}

/// What a draw asks the store for.
pub struct FormRequest<'a> {
    pub key: FormKey,
    /// The pixel stage's source; for a draw with no pixel stage, the vertex stage's.
    pub src: &'a FormSource,
    pub base: &'a Arc<GraphicsProgram>,
    /// The vertex stage's source, for a key with a vertex part (`FormKey::vertex_part`).
    pub vertex: Option<&'a FormSource>,
    /// The store's exact specialization of a stage and a program's code hash (`FormSource::stored`), asked once for the key's first request.
    pub stored: Option<&'a (dyn Fn(translate::Stage, u64) -> Option<translate::Spec> + Sync)>,
}

/// What a rect-list draw asks the store for: the program's vertex stage (its translation: the outputs the geometry stage passes on and the module
/// the form's vertex object is made again from), the pixel stage's input locations (`Output::in_mask`: the ones the vertex stage does not write get
/// zeros), and the program (the stored one, or its pixel second form) whose vertex object the form replaces and whose geometry slot it fills.
pub struct RectRequest<'a> {
    pub vertex: &'a FormSource,
    pub ps_in_mask: u32,
    /// The barycentric geometry stage's inputs when the pixel stage reads per vertex values on a device without fragment barycentrics
    /// (`Output::bary_gs`): the rect form's geometry stage then also makes them (`rectgs::bary_gs_with`).
    pub bary: Option<&'a translate::gs::BaryIo>,
    /// The vertex a rectangle's layer and viewport index come from is the last of its three (PA_SU_SC_MODE_CNTL.PROVOKING_VTX_LAST), not the first.
    pub provoking_last: bool,
    pub base: &'a Arc<GraphicsProgram>,
}

/// What the rect builder is given besides the vertex stage and the program (`RectRequest`, owned for the worker).
#[derive(Clone, Debug)]
pub struct RectParams {
    pub ps_in_mask: u32,
    pub bary: Option<translate::gs::BaryIo>,
    pub provoking_last: bool,
}

/// The identity of a rect form: the raw handles of the program's vertex object and pixel object (0 for none), and whether the provoking vertex is the last.
/// The geometry stage is a function of the vertex translation, the pixel input mask and the pixel stage's barycentric inputs, and all three are fixed by
/// the objects; the provoking vertex is the one draw state the geometry stage depends on.
pub type RectKey = (u64, u64, bool);

impl RectRequest<'_> {
    pub fn key(&self) -> RectKey {
        use ash::vk::Handle;
        (self.base.vertex.as_raw(), self.base.pixel.map_or(0, |p| p.as_raw()), self.provoking_last)
    }
}

/// What a depth or stencil copy draw asks the store for (`FormService::lookup_copy`): the program's vertex stage (its translation: the module the form's vertex
/// object is made again from, as for a rect form), whether the draw is a rect list (the form adds the rect geometry stage), the pixel kernel of the copy
/// (`rdna::kernels::plane_copy`: the plane, multisampled, arrayed, float-exact), the rasterizer forms of the vertex stage (`pa`: user clip planes, the programmable
/// near plane, the position transform; a rect list's geometry stage and the copy's own fetch stage have no use of the others), the provoking vertex (the rect
/// geometry stage's layer and viewport index), and the program whose set layouts and push ranges the form is made against.
pub struct CopyRequest<'a> {
    pub vertex: &'a FormSource,
    pub rect: bool,
    pub kernel: rdna::kernels::plane_copy::CopyKernel,
    /// The rasterizer forms of the draw (`persp_off` is always false: the copy's stage reads no varying).
    pub pa: PaForm,
    pub provoking_last: bool,
    /// The program's pixel and render-target keys, for the store's exact specialization of the vertex stage (`FormKey::shared`, `FormKey::rt`).
    pub shared: Option<u64>,
    pub rt: Option<u64>,
    /// The store's exact specialization of the vertex stage and its code hash, asked once for the first request of a key with a vertex part.
    pub stored: Option<&'a (dyn Fn(translate::Stage, u64) -> Option<translate::Spec> + Sync)>,
    pub base: &'a Arc<GraphicsProgram>,
}

/// What the copy builder is given besides the vertex stage and the program (`CopyRequest`, owned for the worker).
#[derive(Clone, Copy, Debug)]
pub struct CopyParams {
    pub rect: bool,
    pub kernel: rdna::kernels::plane_copy::CopyKernel,
    pub pa: PaForm,
    pub provoking_last: bool,
}

/// The identity of a copy form: the raw handles of the program's vertex object and pixel object (the program's set layouts are a function of the pair; 0 for
/// none), whether it is a rect form, the kernel, the rasterizer forms of the vertex stage and the provoking vertex (the two draw states the form's vertex and
/// geometry stages depend on).
pub type CopyKey = (u64, u64, bool, rdna::kernels::plane_copy::CopyKernel, PaForm, bool);

impl CopyRequest<'_> {
    pub fn key(&self) -> CopyKey {
        use ash::vk::Handle;
        (self.base.vertex.as_raw(), self.base.pixel.map_or(0, |p| p.as_raw()), self.rect, self.kernel, self.pa, self.provoking_last)
    }

    fn params(&self) -> CopyParams {
        CopyParams { rect: self.rect, kernel: self.kernel, pa: self.pa, provoking_last: self.provoking_last }
    }
}

/// The answer.
#[derive(Clone, Debug)]
pub enum Form {
    Ready(Arc<GraphicsProgram>),
    /// Being built; the frame draws it later (live play).
    Pending,
    Refused(&'static str),
}

/// The exact outstanding form of a retained command, in its store's form service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PendingForm {
    Graphics(FormKey),
    Rectangle(RectKey),
    Copy(CopyKey),
}

/// The graphics queue's blocked head. Followers stay in the owning queue until this command returns.
pub(crate) struct FormRetry<C> {
    command: C,
    pending: PendingForm,
}

pub(crate) enum FormRetryResult<C> {
    Waiting(FormRetry<C>),
    Ready(C),
    Refused(C, &'static str),
}

impl<C> FormRetry<C> {
    pub(crate) fn new(command: C, pending: PendingForm) -> Self {
        Self { command, pending }
    }

    /// Keep the original command until this exact form resolves. A blocking caller must release
    /// the queue and recording locks required by builders and producers first.
    pub(crate) fn resume(self, store: &FormService, wait: bool) -> FormRetryResult<C> {
        match store.retry(self.pending, wait) {
            Ok(false) => FormRetryResult::Waiting(self),
            Ok(true) => FormRetryResult::Ready(self.command),
            Err(name) => FormRetryResult::Refused(self.command, name),
        }
    }
}

#[derive(Clone)]
enum State {
    Pending,
    Ready(Arc<GraphicsProgram>),
    Refused(&'static str),
}

/// How a form is made from a request (the service's worker calls it). The Vulkan one is [`build`]; a test passes its own.
pub type Builder = dyn Fn(&FormKey, &FormSource, &Arc<GraphicsProgram>) -> Result<Arc<GraphicsProgram>, &'static str> + Send + Sync;

/// How the vertex part of a form is made: the base program with its vertex object replaced by the form's (the worker calls it before the pixel builder,
/// which then takes the result as its base). The Vulkan one is [`build_vertex`].
pub type VertexBuilder = Builder;

struct Job {
    key: FormKey,
    src: FormSource,
    vertex: Option<FormSource>,
    base: Arc<GraphicsProgram>,
}

/// A rect form to build (`FormService::lookup_rect`).
struct RectJob {
    key: RectKey,
    vertex: FormSource,
    params: RectParams,
    base: Arc<GraphicsProgram>,
}

/// A copy form to build (`FormService::lookup_copy`).
struct CopyJob {
    key: CopyKey,
    vertex: FormSource,
    params: CopyParams,
    base: Arc<GraphicsProgram>,
}

/// What the worker is asked to build.
enum Work {
    Pixel(Job),
    Rect(RectJob),
    Copy(CopyJob),
}

/// How a copy form is made from a request (the worker calls it). The Vulkan one is `forms_copy::build_copy`; a test passes its own.
pub type CopyBuilder = dyn Fn(&FormSource, &CopyParams, &Arc<GraphicsProgram>, &super::forms_copy::PlaneSet) -> Result<Arc<GraphicsProgram>, &'static str> + Send + Sync;

/// How a rect form is made from a request (the worker calls it). The Vulkan one is [`build_rect`]; a test passes its own.
pub type RectBuilder = dyn Fn(&FormSource, &RectParams, &Arc<GraphicsProgram>) -> Result<Arc<GraphicsProgram>, &'static str> + Send + Sync;

struct Shared {
    forms: Mutex<HashMap<FormKey, State>>,
    done: Condvar,
    /// The rect forms (`lookup_rect`), with their own lock and wake-up.
    rects: Mutex<HashMap<RectKey, State>>,
    rect_done: Condvar,
    /// The copy forms (`lookup_copy`), with their own lock and wake-up.
    copies: Mutex<HashMap<CopyKey, State>>,
    copy_done: Condvar,
    /// The plane set's layout the copy forms are made against (`forms_copy::PlaneSet`): the session's, made on the worker at the first copy form and destroyed
    /// with the service after the copy forms' pipeline layouts.
    plane_set: super::forms_copy::PlaneSet,
    reservations: Mutex<usize>,
    /// A replay waits for a form; live play does not.
    waits: AtomicBool,
    prepared_only: AtomicBool,
    built: AtomicU64,
    refused: AtomicU64,
    held: AtomicU64,
}

impl Shared {
    fn reserve(&self, preflight: bool) -> Result<(), &'static str> {
        let mut reservations = self.reservations.lock();
        if !preflight && self.prepared_only.load(Ordering::Relaxed) {
            return Err(refusal::UNPREPARED);
        }
        if *reservations >= BUDGET {
            self.refused.fetch_add(1, Ordering::Relaxed);
            return Err(refusal::BUDGET);
        }
        *reservations += 1;
        Ok(())
    }

    fn wait_for(&self, preflight: bool) -> bool {
        preflight || (self.waits.load(Ordering::Relaxed) && !self.prepared_only.load(Ordering::Acquire))
    }
}

/// The session's second forms and the worker that makes them.
pub struct FormService {
    shared: Arc<Shared>,
    tx: Mutex<Option<Sender<Work>>>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl FormService {
    /// A service whose forms are made by `builder`. It makes no rect form (`lookup_rect` refuses `second_form_no_source`).
    pub fn with_builder(builder: Arc<Builder>, waits: bool) -> FormService {
        Self::with_all_builders(builder, Arc::new(build_vertex), Arc::new(|_, _, _| Err(refusal::NO_SOURCE)), waits)
    }

    /// A service whose pixel forms are made by `builder` and whose vertex forms by `vertex_builder`. It makes no rect form.
    pub fn with_builders(builder: Arc<Builder>, vertex_builder: Arc<VertexBuilder>, waits: bool) -> FormService {
        Self::with_all_builders(builder, vertex_builder, Arc::new(|_, _, _| Err(refusal::NO_SOURCE)), waits)
    }

    /// A service whose pixel forms are made by `builder`, whose vertex forms by `vertex_builder` and whose rect forms are made by `rect_builder`.
    pub fn with_all_builders(builder: Arc<Builder>, vertex_builder: Arc<VertexBuilder>, rect_builder: Arc<RectBuilder>, waits: bool) -> FormService {
        Self::with_every_builder(builder, vertex_builder, rect_builder, Arc::new(|_, _, _, _| Err(refusal::NO_SOURCE)), waits)
    }

    /// A service whose pixel forms are made by `builder`, its vertex forms by `vertex_builder`, its rect forms by `rect_builder` and its copy forms by `copy_builder`.
    pub fn with_every_builder(
        builder: Arc<Builder>, vertex_builder: Arc<VertexBuilder>, rect_builder: Arc<RectBuilder>, copy_builder: Arc<CopyBuilder>, waits: bool,
    ) -> FormService {
        let shared = Arc::new(Shared {
            forms: Mutex::new(HashMap::new()), done: Condvar::new(), rects: Mutex::new(HashMap::new()), rect_done: Condvar::new(),
            copies: Mutex::new(HashMap::new()), copy_done: Condvar::new(), plane_set: Default::default(), reservations: Mutex::new(0),
            waits: AtomicBool::new(waits), prepared_only: AtomicBool::new(false), built: AtomicU64::new(0), refused: AtomicU64::new(0), held: AtomicU64::new(0),
        });
        let (tx, rx) = channel::<Work>();
        let s = Arc::clone(&shared);
        let worker = std::thread::Builder::new()
            .name("form-worker".into())
            .spawn(move || {
                super::flipstats::register_thread(super::flipstats::ROLE_FORMS);
                while let Ok(work) = rx.recv() {
                    // A builder that panics refuses its form by name; a replay waiting on it must not wait for ever.
                    let made = match &work {
                        Work::Pixel(job) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| make(&*builder, &*vertex_builder, job))).unwrap_or(Err(refusal::PANICKED)),
                        Work::Rect(job) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rect_builder(&job.vertex, &job.params, &job.base))).unwrap_or(Err(refusal::PANICKED)),
                        Work::Copy(job) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| copy_builder(&job.vertex, &job.params, &job.base, &s.plane_set))).unwrap_or(Err(refusal::PANICKED)),
                    };
                    let state = match made {
                        Ok(p) => {
                            s.built.fetch_add(1, Ordering::Relaxed);
                            State::Ready(p)
                        }
                        Err(name) => {
                            s.refused.fetch_add(1, Ordering::Relaxed);
                            State::Refused(name)
                        }
                    };
                    match work {
                        Work::Pixel(job) => {
                            s.forms.lock().insert(job.key, state);
                            s.done.notify_all();
                        }
                        Work::Rect(job) => {
                            s.rects.lock().insert(job.key, state);
                            s.rect_done.notify_all();
                        }
                        Work::Copy(job) => {
                            s.copies.lock().insert(job.key, state);
                            s.copy_done.notify_all();
                        }
                    }
                }
            })
            .expect("the form worker thread starts");
        FormService { shared, tx: Mutex::new(Some(tx)), worker: Mutex::new(Some(worker)) }
    }

    /// The service of a Vulkan device ([`build`], [`build_rect`]).
    pub fn vulkan(waits: bool) -> FormService {
        Self::with_every_builder(Arc::new(build), Arc::new(build_vertex), Arc::new(build_rect), Arc::new(super::forms_copy::build_copy), waits)
    }

    /// Whether a draw waits for its form (a replay) or is held back (live play).
    pub fn set_waits(&self, waits: bool) {
        self.shared.waits.store(waits, Ordering::Relaxed);
    }

    /// Command issue may only use existing forms. Explicit preparation can
    /// still add a form at a later loading boundary. An outstanding request
    /// reports Pending so issue can retain the original command.
    pub(crate) fn require_prepared(&self) {
        let _reservations = self.shared.reservations.lock();
        self.shared.prepared_only.store(true, Ordering::Release);
    }

    pub(crate) fn preflight(&self, req: &FormRequest<'_>) -> Form {
        self.request(req, true)
    }

    pub(crate) fn preflight_rect(&self, req: &RectRequest<'_>) -> Form {
        self.request_rect(req, true)
    }

    pub(crate) fn preflight_copy(&self, req: &CopyRequest<'_>) -> Form {
        self.request_copy(req, true)
    }

    /// Check an already queued form. Retry only observes the original worker's result and never starts new work.
    pub(super) fn retry(&self, pending: PendingForm, wait: bool) -> Result<bool, &'static str> {
        fn existing<K: Eq + std::hash::Hash>(key: K, entries: &Mutex<HashMap<K, State>>, changed: &Condvar, wait: bool) -> Result<bool, &'static str> {
            let mut entries = entries.lock();
            loop {
                match entries.get(&key) {
                    Some(State::Ready(_)) => return Ok(true),
                    Some(State::Refused(name)) => return Err(name),
                    Some(State::Pending) if wait => changed.wait(&mut entries),
                    Some(State::Pending) => return Ok(false),
                    None => return Err(refusal::UNPREPARED),
                }
            }
        }
        match pending {
            PendingForm::Graphics(key) => existing(key, &self.shared.forms, &self.shared.done, wait),
            PendingForm::Rectangle(key) => existing(key, &self.shared.rects, &self.shared.rect_done, wait),
            PendingForm::Copy(key) => existing(key, &self.shared.copies, &self.shared.copy_done, wait),
        }
    }

    /// Find the specialization request of the exact fragment object the draw
    /// adopted, when WhatIf builds its private marker variant.
    pub(super) fn replay_form_key(&self, shader: ash::vk::ShaderEXT) -> Option<FormKey> {
        self.shared.forms.lock().iter().find_map(|(key, state)| match state {
            State::Ready(program) if key.pixel_part() && program.pixel == Some(shader) => Some(*key),
            _ => None,
        })
    }

    /// The key of the vertex form whose object is `shader`.
    pub(super) fn replay_vertex_form_key(&self, shader: ash::vk::ShaderEXT) -> Option<FormKey> {
        self.shared.forms.lock().iter().find_map(|(key, state)| match state {
            State::Ready(program) if key.vertex_part() && program.vertex == shader => Some(*key),
            _ => None,
        })
    }

    /// The form of `req`: ready, being built (live play), or refused. The first request of a key starts its build; a replay
    /// waits for it. One hash lookup once the form is known.
    pub fn lookup(&self, req: &FormRequest<'_>) -> Form {
        self.request(req, false)
    }

    fn request(&self, req: &FormRequest<'_>, preflight: bool) -> Form {
        let mut forms = self.shared.forms.lock();
        if !forms.contains_key(&req.key) {
            if let Err(name) = self.shared.reserve(preflight) {
                return Form::Refused(name);
            }
            forms.insert(req.key, State::Pending);
            // The linked store specialization is required before changing a stage's output form.
            let with_stored = |source: &FormSource, stage: translate::Stage| {
                let mut source = source.clone();
                if source.stored.is_none() && (req.key.vertex_part() || !req.key.generated) {
                    source.stored = req.stored.and_then(|f| f(stage, source.code.hash)).map(Arc::new);
                }
                source
            };
            let pixel_stage = if req.key.pixel_part() && !req.key.generated { translate::Stage::Fragment } else { translate::Stage::Vertex };
            let source = with_stored(req.src, pixel_stage);
            let vertex = req.vertex.map(|vertex| with_stored(vertex, translate::Stage::Vertex));
            if (req.key.shared.is_some() || req.key.rt.is_some()) && !req.key.generated
                && ((req.key.pixel_part() && source.stored.is_none())
                    || (req.key.vertex_part() && vertex.as_ref().is_some_and(|vertex| vertex.stored.is_none())))
            {
                self.shared.refused.fetch_add(1, Ordering::Relaxed);
                forms.insert(req.key, State::Refused(refusal::LINKED_SPEC));
                return Form::Refused(refusal::LINKED_SPEC);
            }
            let job = Work::Pixel(Job {
                key: req.key,
                src: source,
                vertex,
                base: Arc::clone(req.base),
            });
            let sent = self.tx.lock().as_ref().is_some_and(|tx| tx.send(job).is_ok());
            if !sent {
                // The worker is gone (the service is shutting down): nothing will build it.
                forms.insert(req.key, State::Refused(refusal::CREATE));
            }
        }
        loop {
            match forms.get(&req.key) {
                Some(State::Ready(p)) => return Form::Ready(Arc::clone(p)),
                Some(State::Refused(name)) => return Form::Refused(name),
                Some(State::Pending) | None if self.shared.wait_for(preflight) => self.shared.done.wait(&mut forms),
                _ => {
                    self.shared.held.fetch_add(1, Ordering::Relaxed);
                    return Form::Pending;
                }
            }
        }
    }

    /// The rect form of `req`: ready, being built (live play), or refused, as [`Self::lookup`] answers for a pixel form. The first request of a key
    /// starts its build; a replay waits for it. One hash lookup once the form is known. The session's [`BUDGET`] counts both kinds of form.
    pub fn lookup_rect(&self, req: &RectRequest<'_>) -> Form {
        self.request_rect(req, false)
    }

    fn request_rect(&self, req: &RectRequest<'_>, preflight: bool) -> Form {
        let key = req.key();
        let mut rects = self.shared.rects.lock();
        if !rects.contains_key(&key) {
            if let Err(name) = self.shared.reserve(preflight) {
                return Form::Refused(name);
            }
            rects.insert(key, State::Pending);
            let params = RectParams { ps_in_mask: req.ps_in_mask, bary: req.bary.cloned(), provoking_last: req.provoking_last };
            let job = Work::Rect(RectJob { key, vertex: req.vertex.clone(), params, base: Arc::clone(req.base) });
            let sent = self.tx.lock().as_ref().is_some_and(|tx| tx.send(job).is_ok());
            if !sent {
                rects.insert(key, State::Refused(refusal::CREATE));
            }
        }
        loop {
            match rects.get(&key) {
                Some(State::Ready(p)) => return Form::Ready(Arc::clone(p)),
                Some(State::Refused(name)) => return Form::Refused(name),
                Some(State::Pending) | None if self.shared.wait_for(preflight) => self.shared.rect_done.wait(&mut rects),
                _ => {
                    self.shared.held.fetch_add(1, Ordering::Relaxed);
                    return Form::Pending;
                }
            }
        }
    }

    /// The copy form of `req`: ready, being built (live play), or refused, as [`Self::lookup_rect`] answers for a rect form. The first request of a key starts its
    /// build; a replay waits for it. One hash lookup once the form is known. The session's [`BUDGET`] counts the pixel, rect and copy forms together.
    pub fn lookup_copy(&self, req: &CopyRequest<'_>) -> Form {
        self.request_copy(req, false)
    }

    fn request_copy(&self, req: &CopyRequest<'_>, preflight: bool) -> Form {
        let key = req.key();
        let mut copies = self.shared.copies.lock();
        if !copies.contains_key(&key) {
            if let Err(name) = self.shared.reserve(preflight) {
                return Form::Refused(name);
            }
            copies.insert(key, State::Pending);
            // The store's exact specialization of the vertex stage, asked once, for the first request of a key with a vertex part (as `lookup`).
            let mut vertex = req.vertex.clone();
            if vertex.stored.is_none() && req.pa.vertex_part() {
                vertex.stored = req.stored.and_then(|f| f(translate::Stage::Vertex, vertex.code.hash)).map(Arc::new);
            }
            let job = Work::Copy(CopyJob { key, vertex, params: req.params(), base: Arc::clone(req.base) });
            let sent = self.tx.lock().as_ref().is_some_and(|tx| tx.send(job).is_ok());
            if !sent {
                copies.insert(key, State::Refused(refusal::CREATE));
            }
        }
        loop {
            match copies.get(&key) {
                Some(State::Ready(p)) => return Form::Ready(Arc::clone(p)),
                Some(State::Refused(name)) => return Form::Refused(name),
                Some(State::Pending) | None if self.shared.wait_for(preflight) => self.shared.copy_done.wait(&mut copies),
                _ => {
                    self.shared.held.fetch_add(1, Ordering::Relaxed);
                    return Form::Pending;
                }
            }
        }
    }

    /// (forms built, forms refused, draws held back while pending), for the session's report.
    pub fn counts(&self) -> (u64, u64, u64) {
        (self.shared.built.load(Ordering::Relaxed), self.shared.refused.load(Ordering::Relaxed), self.shared.held.load(Ordering::Relaxed))
    }
}

impl Drop for FormService {
    fn drop(&mut self) {
        // Closing the channel ends the worker once it has finished the form it is on.
        self.tx.lock().take();
        if let Some(w) = self.worker.lock().take() {
            let _ = w.join();
        }
        let forms = std::mem::take(&mut *self.shared.forms.lock());
        let rects = std::mem::take(&mut *self.shared.rects.lock());
        let copies = std::mem::take(&mut *self.shared.copies.lock());
        if let Some(d) = crate::gpu::vk::try_ctx().and_then(|c| c.direct.as_ref()) {
            for (key, state) in forms {
                if let State::Ready(p) = state {
                    if key.pixel_part() {
                        if let Some(shader) = p.pixel {
                            unsafe { d.destroy_form(shader) };
                        }
                    }
                    if key.vertex_part() {
                        unsafe { d.destroy_form(p.vertex) };
                    }
                    // The vertex object a generated form made again is the form's own.
                    if p.generated == Generated::PixelAndVertex {
                        unsafe { d.destroy_form(p.vertex) };
                    }
                }
            }
            // A rect form owns its vertex object and its geometry object (its pixel object is the program's, shared with the form it was made from).
            for (_, state) in rects {
                if let State::Ready(p) = state {
                    unsafe { d.destroy_form(p.vertex) };
                    if let Some(shader) = p.geometry {
                        unsafe { d.destroy_form(shader) };
                    }
                }
            }
            // A copy form owns all its stage objects (its vertex, its geometry if a rect, its pixel kernel) and its extended pipeline layout (the plane's set
            // layout is the session's one, `forms_copy::PlaneSet`, destroyed below).
            for (_, state) in copies {
                if let State::Ready(p) = state {
                    unsafe { d.destroy_form(p.vertex) };
                    if let Some(shader) = p.geometry {
                        unsafe { d.destroy_form(shader) };
                    }
                    if let Some(shader) = p.pixel {
                        unsafe { d.destroy_form(shader) };
                    }
                    if let Some(copy) = p.copy {
                        unsafe { c_destroy_layout(copy.layout) };
                    }
                }
            }
            // The plane set's layout, after the pipeline layouts that were made against it.
            self.shared.plane_set.destroy();
        }
    }
}

/// One form of a job: the vertex part first (the base program with the form's vertex object), then the pixel part over it. A pixel part that fails
/// destroys the vertex object it was to sit beside.
fn make(builder: &Builder, vertex_builder: &VertexBuilder, job: &Job) -> Result<Arc<GraphicsProgram>, &'static str> {
    let mut base = Arc::clone(&job.base);
    if job.key.vertex_part() {
        let source = job.vertex.as_ref().ok_or(refusal::NO_SOURCE)?;
        base = vertex_builder(&job.key, source, &base)?;
    }
    if !job.key.pixel_part() {
        return Ok(base);
    }
    match builder(&job.key, &job.src, &base) {
        Ok(p) => Ok(p),
        Err(name) => {
            if job.key.vertex_part() && base.vertex != job.base.vertex {
                if let Some(d) = crate::gpu::vk::try_ctx().and_then(|c| c.direct.as_ref()) {
                    unsafe { d.destroy_form(base.vertex) };
                }
            }
            Err(name)
        }
    }
}

/// The vertex form's spec and translation: the stage's stored spec (the store's exact specialization where it knows it, else the decode's) with the key's vertex form
/// (`stagedecode::second_vertex_spec`), over the decode's plan. It must bind as the stage does without the form: the same descriptor bindings, push constants, no warning
/// the stage lacks (`second_form_layout_differs`).
pub fn translate_vertex_form(key: &FormKey, src: &FormSource) -> Result<(translate::Spec, translate::Output), &'static str> {
    translate_vertex_form_with(key, src, &super::stagedecode::DeviceFacts::of_device().vs_out, |spec| crate::gpu::offer_modes::translate_stage(&src.code.insts, &src.tr.plan, spec))
}

pub(crate) fn translate_vertex_form_with(
    key: &FormKey, src: &FormSource, offer: &translate::posexport::Offer,
    lower: impl Fn(&translate::Spec) -> translate::R<translate::Output>,
) -> Result<(translate::Spec, translate::Output), &'static str> {
    translate_vertex_pa_with(key.pa, src, offer, lower)
}

/// The vertex stage in the rasterizer forms `pa` (`translate_vertex_form_with` for a copy form, which has no `FormKey`, `forms_copy::build_copy`).
pub(crate) fn translate_vertex_pa_with(
    pa: PaForm, src: &FormSource, offer: &translate::posexport::Offer,
    lower: impl Fn(&translate::Spec) -> translate::R<translate::Output>,
) -> Result<(translate::Spec, translate::Output), &'static str> {
    let stored = src.stored.as_deref().unwrap_or(&src.tr.spec);
    let spec = super::stagedecode::second_vertex_spec_pa(stored, pa, offer)?;
    let out = lower(&spec).map_err(|_| refusal::TRANSLATE)?;
    let base = lower(stored).map_err(|_| refusal::TRANSLATE)?;
    if out.warnings != base.warnings {
        return Err(refusal::TRANSLATE);
    }
    if format!("{:?}", out.bindings) != format!("{:?}", base.bindings) || out.sgpr_pc != base.sgpr_pc {
        return Err(refusal::LAYOUT_DIFFERS);
    }
    Ok((spec, out))
}

/// The Vulkan vertex builder: translate the program's vertex stage in the form's spec, check it binds as the stored one does, create the vertex object against the
/// stored program's layouts, and return the stored program with its vertex object replaced. Logs `vertex_form_ready` with the times (once per key, on the worker).
pub fn build_vertex(key: &FormKey, src: &FormSource, base: &Arc<GraphicsProgram>) -> Result<Arc<GraphicsProgram>, &'static str> {
    let objects = base.objects.ok_or(refusal::NO_SOURCE)?;
    let start = Instant::now();
    let (_spec, out) = translate_vertex_form(key, src)?;
    let translate_us = start.elapsed().as_micros();
    let c = crate::gpu::vk::ctx();
    let d = c.direct.as_ref().ok_or(refusal::CREATE)?;
    let left = crate::gpu::spirv_code::float_check(&out.spirv)?;
    let words = crate::gpu::spirv_code::module_code_for_objects(&out.spirv);
    if let Some(missing) = crate::gpu::offer::shader_current().and_then(|offer| offer.module_missing(&words)) {
        return Err(missing.detail());
    }
    let start = Instant::now();
    let subgroup = c.wants_subgroup32(ash::vk::ShaderStageFlags::VERTEX).then_some(32);
    // The stored vertex object's next stage is the pixel object the program has, so the form's is the same (a generated form's pixel stage is the next stage of a
    // program that has none: `build_generated` then keeps this vertex object instead of making another).
    let next = if base.pixel.is_some() || key.generated { ash::vk::ShaderStageFlags::FRAGMENT } else { ash::vk::ShaderStageFlags::empty() };
    let shader = unsafe { d.create_vertex_form(&objects.interface(), &words, next, subgroup) }.map_err(|_| refusal::CREATE)?;
    let create_us = start.elapsed().as_micros();
    let mut p = (**base).clone();
    p.vertex = shader;
    p.denorm32_left[0] = left;
    eprintln!("vertex_form_ready vertex={:#x} form={:#06x} translate_ms={:.2} create_ms={:.2}", key.vertex, key.pa.bits(), translate_us as f64 / 1000.0, create_us as f64 / 1000.0);
    Ok(Arc::new(p))
}

/// Destroys a copy form's extended pipeline layout (at teardown of the service that holds it).
unsafe fn c_destroy_layout(layout: ash::vk::PipelineLayout) {
    if let Some(c) = crate::gpu::vk::try_ctx() {
        unsafe { c.device.destroy_pipeline_layout(layout, None) };
    }
}

/// The Vulkan builder: translate the program's pixel stage in the form's spec, check it binds as the stored program does, create the
/// fragment object against the stored program's layouts, and return the stored program with its pixel object and colour map
/// replaced. Logs `form_ready` with the translate and create times (the cost of a second form, once per key, on the worker).
pub fn build(key: &FormKey, src: &FormSource, base: &Arc<GraphicsProgram>) -> Result<Arc<GraphicsProgram>, &'static str> {
    build_with(key, src, base, translate_form)
}

/// The two modules of a rect form (`build_rect`, and `forms_copy::build_copy` for a rect-list copy draw): the vertex module made again (`vertex_module`: the
/// stage's own translation, or its translation in a rasterizer form) with the layer and the viewport index written as flat varyings, and the geometry stage that
/// completes each rectangle. Pure: no device. A vertex stage's layer and viewport index (PA_CL_VS_OUT_CNTL USE_VTX_RENDER_TARGET_INDX and USE_VTX_VIEWPORT_INDX):
/// a geometry stage cannot read a vertex stage's `Layer` or `ViewportIndex` built-in, so the vertex module writes each as a flat varying at a free location and
/// the geometry stage writes the built-in from it (`rectgs::builtins_to_varyings`, `RectPass`). One extra output of the vertex stage per value, nothing else.
pub(crate) fn rect_stages(vs: &FormSource, vertex_module: &[u32], params: &RectParams) -> Result<(Vec<u32>, Vec<u32>), &'static str> {
    let out = &vs.tr.out;
    let ps_in_mask = params.ps_in_mask;
    let layout = translate::posexport::Layout::of(vs.tr.spec.vs_out.unwrap_or(0));
    // With all 32 locations taken by parameters the two values are packed into the vertex stage's `PointSize`, which a geometry stage may read where the device
    // offers `shaderTessellationAndGeometryPointSize` (`rectgs::builtins_to_point_size`, covvgt4a). A named stop only when neither fits.
    let point_size = crate::gpu::offer::shader_current().is_some_and(|offer| offer.geometry_point_size());
    let wanted = super::rectgs::RectPass::choose(out.param_mask, layout.layer(), layout.viewport(), params.provoking_last, point_size).ok_or(refusal::RECT_VS_OUT)?;
    let (vertex_module, pass) = if wanted.is_packed() {
        super::rectgs::builtins_to_point_size(vertex_module, &wanted).map_err(|_| refusal::TRANSLATE)?
    } else if wanted.any() {
        super::rectgs::builtins_to_varyings(vertex_module, &wanted).map_err(|_| refusal::TRANSLATE)?
    } else {
        (vertex_module.to_vec(), wanted)
    };
    let geometry = match params.bary.as_ref() {
        Some(io) => super::rectgs::bary_gs_with(out.param_mask, ps_in_mask, io, false, vs.tr.spec.clip_planes, Some(&pass)),
        None => super::rectgs::rect_list_gs_with(out.param_mask, out.param_mask | ps_in_mask, vs.tr.spec.clip_planes, &pass),
    };
    Ok((vertex_module, geometry))
}

/// The Vulkan rect builder: the geometry stage that completes each rectangle (`rdna::translate::gs::rect_list_gs`: v3 = v1 + v2 - v0 for the
/// position, every parameter the vertex stage writes and its clip distances; the pixel inputs the vertex stage does not write get zeros), and the
/// stored program's vertex module made again as a vertex object that may be followed by the geometry stage. The program returned is the one it was
/// made from with those two objects in place; its pixel object is the same one. Logs `form_ready rect` with the create time (once per key, on the
/// worker). Cost on the device: one geometry invocation per rectangle that emits four vertices.
pub fn build_rect(vs: &FormSource, params: &RectParams, base: &Arc<GraphicsProgram>) -> Result<Arc<GraphicsProgram>, &'static str> {
    let ps_in_mask = params.ps_in_mask;
    let objects = base.objects.ok_or(refusal::NO_SOURCE)?;
    let c = crate::gpu::vk::ctx();
    let d = c.direct.as_ref().ok_or(refusal::CREATE)?;
    if !d.offers_geometry() {
        return Err(refusal::RECT_GEOMETRY);
    }
    let out = &vs.tr.out;
    // The batch varying is written by the vertex stage and left out of its parameter mask by design: the geometry stage would drop it.
    if out.batched {
        return Err(refusal::RECT_BATCHED);
    }
    let start = Instant::now();
    let (vertex_module, geometry) = rect_stages(vs, &out.spirv, params)?;
    crate::gpu::spirv_code::float_check(&geometry)?;
    let geometry_words = crate::gpu::spirv_code::module_code_for_objects(&geometry);
    if let Some(missing) = crate::gpu::offer::shader_current().and_then(|offer| offer.module_missing(&geometry_words)) {
        return Err(missing.detail());
    }
    let vertex_words = crate::gpu::spirv_code::module_code_for_objects(&vertex_module);
    let subgroup = c.wants_subgroup32(ash::vk::ShaderStageFlags::VERTEX).then_some(32);
    let (vertex, gs) = unsafe { d.create_rect_form(&objects.interface(), &vertex_words, subgroup, &geometry_words, base.pixel.is_some()) }.map_err(|_| refusal::CREATE)?;
    let mut p = (**base).clone();
    p.vertex = vertex;
    p.geometry = Some(gs);
    eprintln!("form_ready rect param_mask={:#x} ps_in_mask={ps_in_mask:#x} clip={} create_ms={:.2}", out.param_mask, vs.tr.spec.clip_planes, start.elapsed().as_micros() as f64 / 1000.0);
    Ok(Arc::new(p))
}

// Only the WhatIf worker keeps lowering receipts. The live and strict
// builder use build() and do not allocate form receipt state.
#[derive(Default)]
pub(crate) struct FormOrigins {
    ready: Mutex<HashMap<usize, Arc<Adopted>>>,
    refused: Mutex<HashMap<FormKey, (&'static str, Arc<Adopted>)>>,
}

impl FormOrigins {
    pub(crate) fn ready(&self, program: &GraphicsProgram) -> Option<Arc<Adopted>> {
        self.ready.lock().get(&(std::ptr::from_ref(program) as usize)).cloned()
    }

    pub(crate) fn refused(&self, key: &FormKey, name: &'static str) -> Option<Arc<Adopted>> {
        let refused = self.refused.lock();
        let (stop, receipt) = refused.get(key)?;
        (*stop == name).then(|| Arc::clone(receipt))
    }

    pub(crate) fn build(
        &self, key: &FormKey, src: &FormSource, base: &Arc<GraphicsProgram>,
    ) -> Result<Arc<GraphicsProgram>, &'static str> {
        let mut origin = None;
        let built = build_with(key, src, base, |key, src| translate_form_with(key, src, |spec| {
            let (adopted, result) = translation_seal::lower_in_process(src.code.hash, &src.code.insts, &src.tr.plan, spec);
            origin = Some(adopted);
            result
        }));
        if let Some(origin) = origin {
            match &built {
                Ok(program) => {
                    self.ready.lock().insert(std::ptr::from_ref(program.as_ref()) as usize, Arc::new(origin));
                }
                Err(name) => {
                    self.refused.lock().insert(*key, (*name, Arc::new(origin)));
                }
            }
        }
        built
    }
}

/// The device's check of a translated module and the words its shader object is made from: the float modes the module needs (`float_check`, whether
/// the module leaves its f32 denormals to the device) and the declarations the device does not offer.
fn module_words(out: &translate::Output) -> Result<(std::borrow::Cow<'_, [u32]>, bool), &'static str> {
    let left = crate::gpu::spirv_code::float_check(&out.spirv)?;
    let words = crate::gpu::spirv_code::module_code_for_objects(&out.spirv);
    if let Some(missing) = crate::gpu::offer::shader_current().and_then(|offer| offer.module_missing(&words)) {
        return Err(missing.detail());
    }
    Ok((words, left))
}

/// The translation of the generated minimal pixel stage of a key, before the layout check (`translate_generated_pixel`): a program that only ends
/// (`s_endpgm`), in a fragment spec with the key's output forms. It has no resource, no input and no colour export.
fn generated_pixel_raw(out: translate::psout::PsOut) -> Result<translate::Output, &'static str> {
    let insts = rdna::decode_program(&[0xBF81_0000]).map_err(|_| refusal::TRANSLATE)?;
    let plan = rdna::analysis::analyze(&insts, 0, 0);
    let mut spec = super::stagedecode::common_spec_of(&super::stagedecode::DeviceFacts::of_device(), translate::Stage::Fragment);
    spec.ps_out = out;
    crate::gpu::offer_modes::translate_stage(&insts, &plan, &spec).map_err(|_| refusal::TRANSLATE)
}

/// What the layout check of a generated pixel stage finds wrong (`None`: it binds as nothing). The SGPR data of the stage (listed in every translation, read by no
/// instruction of a program that only ends) is no resource of the draw; any other binding, a colour export, a warning or a push-constant offset would
/// need what the draw has no pixel stage to bind.
fn generated_layout_fault(out: &translate::Output) -> Option<String> {
    let resources = out.bindings.iter().filter(|b| !matches!(b.kind, translate::BindingKind::SgprData | translate::BindingKind::SgprUniform)).count();
    (resources != 0 || out.mrt_mask != 0 || !out.warnings.is_empty() || out.sgpr_pc.is_some())
        .then(|| format!("bindings {:?} mrt_mask {:#x} warnings {:?} sgpr_pc {:?}", out.bindings, out.mrt_mask, out.warnings, out.sgpr_pc))
}

/// The translation of the generated minimal pixel stage of a key (`FormKey::generated`): `generated_pixel_raw`, bound as nothing.
pub fn translate_generated_pixel(out: translate::psout::PsOut) -> Result<translate::Output, &'static str> {
    let t = generated_pixel_raw(out)?;
    if generated_layout_fault(&t).is_some() {
        return Err(refusal::LAYOUT_DIFFERS);
    }
    Ok(t)
}

/// The vertex stage translated again as the stored one is (the same spec over the same plan), for the vertex object a generated form makes with
/// `nextStage` FRAGMENT. It must bind as the stored program does, as a pixel form must (`translate_form`).
pub fn translate_generated_vertex(src: &FormSource) -> Result<translate::Output, &'static str> {
    let out = crate::gpu::offer_modes::translate_stage(&src.code.insts, &src.tr.plan, &src.tr.spec).map_err(|_| refusal::TRANSLATE)?;
    if out.warnings != src.tr.out.warnings {
        return Err(refusal::TRANSLATE);
    }
    if format!("{:?}", out.bindings) != format!("{:?}", src.tr.out.bindings) || out.sgpr_pc != src.tr.out.sgpr_pc {
        return Err(refusal::LAYOUT_DIFFERS);
    }
    Ok(out)
}

/// The generated form (`FormKey::generated`, `src` the vertex stage's source): the minimal pixel stage of `translate_generated_pixel`, created next to
/// the stored vertex object, or next to a vertex object made again with `nextStage` FRAGMENT where the stored one has no fragment stage to follow it
/// (`PreparedObjects::shaders.fragment` null). Once per key, on the worker.
fn build_generated(key: &FormKey, src: &FormSource, base: &Arc<GraphicsProgram>) -> Result<Arc<GraphicsProgram>, &'static str> {
    let objects = base.objects.ok_or(refusal::NO_SOURCE)?;
    if key.out.is_default() {
        return Err(refusal::NO_SOURCE);
    }
    let start = Instant::now();
    let pixel = translate_generated_pixel(key.out)?;
    // A key with a vertex form (`FormKey::vertex_part`) has its vertex object already, made with `nextStage` FRAGMENT (`build_vertex`).
    let vertex = (objects.shaders.fragment == ash::vk::ShaderEXT::null() && !key.vertex_part()).then(|| translate_generated_vertex(src)).transpose()?;
    let translate_us = start.elapsed().as_micros();
    let c = crate::gpu::vk::ctx();
    let d = c.direct.as_ref().ok_or(refusal::CREATE)?;
    let (pixel_words, pixel_left) = module_words(&pixel)?;
    let vertex_words = vertex.as_ref().map(module_words).transpose()?;
    let start = Instant::now();
    let frag = unsafe { d.create_fragment_form(&objects.interface(), &pixel_words, c.wants_subgroup32(ash::vk::ShaderStageFlags::FRAGMENT).then_some(32)) }
        .map_err(|_| refusal::CREATE)?;
    let mut p = (**base).clone();
    p.pixel = Some(frag);
    p.generated = Generated::Pixel;
    p.denorm32_left[1] = pixel_left;
    p.form = None;
    if let Some((words, left)) = vertex_words {
        match unsafe { d.create_vertex_form(&objects.interface(), &words, ash::vk::ShaderStageFlags::FRAGMENT, c.wants_subgroup32(ash::vk::ShaderStageFlags::VERTEX).then_some(32)) } {
            Ok(v) => {
                p.vertex = v;
                p.generated = Generated::PixelAndVertex;
                p.denorm32_left[0] = left;
            }
            Err(_) => {
                unsafe { d.destroy_form(frag) };
                return Err(refusal::CREATE);
            }
        }
    }
    let create_us = start.elapsed().as_micros();
    eprintln!("form_ready generated pixel={:#x} vertex_again={} aa_out={} line_bias={} translate_ms={:.2} create_ms={:.2}", key.pixel, vertex.is_some(),
        key.out.aa.is_some_and(|a| a.out), key.out.bias.is_some(), translate_us as f64 / 1000.0, create_us as f64 / 1000.0);
    Ok(Arc::new(p))
}

fn build_with(
    key: &FormKey, src: &FormSource, base: &Arc<GraphicsProgram>,
    translate: impl FnOnce(&FormKey, &FormSource) -> Result<(translate::Spec, translate::Output), &'static str>,
) -> Result<Arc<GraphicsProgram>, &'static str> {
    if key.generated {
        return build_generated(key, src, base);
    }
    let objects = base.objects.ok_or(refusal::NO_SOURCE)?;
    let start = Instant::now();
    let (spec, out) = translate(key, src)?;
    let translate_us = start.elapsed().as_micros();
    let c = crate::gpu::vk::ctx();
    let d = c.direct.as_ref().ok_or(refusal::CREATE)?;
    // The form's module is checked against the device as the stored program's was (`spirv_code::float_check`, once per form).
    let pixel_left = crate::gpu::spirv_code::float_check(&out.spirv)?;
    let words = crate::gpu::spirv_code::module_code_for_objects(&out.spirv);
    if let Some(missing) = crate::gpu::offer::shader_current().and_then(|offer| offer.module_missing(&words)) {
        return Err(missing.detail());
    }
    let start = Instant::now();
    let subgroup = c.wants_subgroup32(ash::vk::ShaderStageFlags::FRAGMENT).then_some(32);
    let shader = unsafe { d.create_fragment_form(&objects.interface(), &words, subgroup) }.map_err(|_| refusal::CREATE)?;
    let create_us = start.elapsed().as_micros();
    let map = MrtMap::of(&spec.mrt, out.mrt_mask);
    let mut p = (**base).clone();
    p.pixel = Some(shader);
    // The form's own module is the pixel stage now: its f32 denormals are the device's or not as its own check said.
    p.denorm32_left[1] = pixel_left;
    p.mrt = form_classes(&base.mrt, &spec.mrt, key);
    // A form of the output forms alone (`FormKey::out`) writes the stored form's colour outputs: its attachments keep the stored program's mapping.
    if key.classes != 0 || key.dual {
        p.form = Some(map);
    }
    let p = Arc::new(p);
    eprintln!("form_ready pixel={:#x} classes={:#06x} dual={} aa_out={} aa_cover={} line_bias={} translate_ms={:.2} create_ms={:.2}", key.pixel, key.classes, key.dual,
        key.out.aa.is_some_and(|a| a.out), key.out.aa.is_some_and(|a| a.cover), key.out.bias.is_some(), translate_us as f64 / 1000.0, create_us as f64 / 1000.0);
    Ok(p)
}

/// The form's spec and translation: the stored translation's spec with the colour slots the key names
/// (`stagedecode::second_form_spec`), translated over the stored translation's plan. The form must bind as the stored program does
/// (the same descriptor bindings, push constants and exported slots, no warning the stored one lacks), else `second_form_layout_differs`.
pub fn translate_form(key: &FormKey, src: &FormSource) -> Result<(translate::Spec, translate::Output), &'static str> {
    translate_form_with(key, src, |spec| {
        crate::gpu::offer_modes::translate_stage(&src.code.insts, &src.tr.plan, spec)
    })
}

fn translate_form_with(
    key: &FormKey, src: &FormSource,
    lower: impl FnOnce(&translate::Spec) -> translate::R<translate::Output>,
) -> Result<(translate::Spec, translate::Output), &'static str> {
    // Output changes still use the base program's linked inputs and exact layout.
    let stored = src.stored.as_deref();
    let spec = super::stagedecode::second_form_spec(stored.unwrap_or(&src.tr.spec), &src.code.insts, key)?;
    let out = lower(&spec).map_err(|_| refusal::TRANSLATE)?;
    let own;
    let base = match stored {
        Some(stored) => {
            own = crate::gpu::offer_modes::translate_stage(&src.code.insts, &src.tr.plan, stored).map_err(|_| refusal::TRANSLATE)?;
            &own
        }
        None => &src.tr.out,
    };
    if out.warnings != base.warnings {
        return Err(refusal::TRANSLATE);
    }
    if format!("{:?}", out.bindings) != format!("{:?}", base.bindings) || out.sgpr_pc != base.sgpr_pc || out.mrt_mask != base.mrt_mask {
        return Err(refusal::LAYOUT_DIFFERS);
    }
    Ok((spec, out))
}

/// The stored program's per-slot class record (`GraphicsProgram::mrt`) for a form: the slots the key types have the class it gives;
/// in the dual-source form slot 1 (the second source) and the slots after it have none (they are no attachment).
pub fn form_classes(base: &crate::gpu::native_pass::direct::store_id::MrtClasses, mrt: &[MrtSpec; 8], key: &FormKey) -> crate::gpu::native_pass::direct::store_id::MrtClasses {
    use crate::gpu::native_pass::direct::store_id::MrtClass;
    let mut out = *base;
    for n in 0..8 {
        if let Some(c) = key.class_of(n) {
            out[n] = Some(match c {
                0 => MrtClass::Float,
                1 => MrtClass::Sint,
                _ => MrtClass::Uint,
            });
        }
    }
    if translate::mrt_dual(mrt) {
        for slot in out.iter_mut().skip(1) {
            *slot = None;
        }
    }
    out
}

/// The `form-probe` test build (see the feature in `Cargo.toml`): research only, absent from the default build.
#[cfg(feature = "form-probe")]
pub mod probe {
    use super::*;
    use crate::gpu::native_frame::draw::StageIo;
    use crate::gpu::native_frame::targets::Targets;
    use std::sync::OnceLock;

    fn mode() -> u8 {
        static MODE: OnceLock<u8> = OnceLock::new();
        *MODE.get_or_init(|| match std::env::var("DS_FORM_PROBE").as_deref() {
            Ok("class") => 1,
            Ok("dual") => 2,
            Ok("both") => 3,
            _ => 0,
        })
    }

    static BUILT_DUAL: AtomicU64 = AtomicU64::new(0);
    static REFUSED_DUAL: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());

    /// Changes what a draw asks for: `class` types every split slot of the draw by its target even where the stored form has the class;
    /// `dual` also asks the store for the dual-source form of every program that exports slots 0 and 1 and discards the answer.
    pub fn apply(need: Option<(u16, bool)>, p: &StageIo, tgt: &Targets, key: &crate::gpu::native_frame::issue::seam::GraphicsKey, base: &Arc<GraphicsProgram>, store: &dyn crate::gpu::native_frame::issue::seam::ShaderStore) -> Option<(u16, bool)> {
        let mode = mode();
        if mode == 0 || matches!(need, Some((_, true))) {
            return need;
        }
        let class_of = |slot: usize| tgt.colors[slot].and_then(|t| crate::gpu::native_pass::direct::store_client::split_class(t.format).ok());
        if mode & 2 != 0 && p.mrt_mask & 3 == 3 && tgt.colors[0].is_some() {
            if let Some(src) = p.form.as_ref() {
                let typed = if p.mrt_split & 1 != 0 { class_of(0).map_or(0, |c| FormKey::pack([(0, c as u8)])) } else { 0 };
                let fk = FormKey { vertex: key.vertex, pixel: p.code_hash, instance_slot: key.instance_slot, shared: key.key, rt: key.rt.and_then(Result::ok), classes: typed, dual: true, out: Default::default(), generated: false, pa: PaForm::default(), swz: [0; 8], kinds: 0, fold: None };
                match store.second_form(&FormRequest { key: fk, src, base, vertex: None, stored: None }) {
                    Form::Ready(_) => {
                        BUILT_DUAL.fetch_add(1, Ordering::Relaxed);
                    }
                    Form::Refused(name) => {
                        let mut r = REFUSED_DUAL.lock();
                        match r.iter_mut().find(|(n, _)| *n == name) {
                            Some((_, c)) => *c += 1,
                            None => r.push((name, 1)),
                        }
                    }
                    Form::Pending => {}
                }
            }
        }
        if mode & 1 != 0 && need.is_none() {
            let mut classes = 0u16;
            for slot in (0..tgt.color_count()).filter(|&s| p.mrt_split >> s & 1 != 0 && p.mrt_mask >> s & 1 != 0) {
                match class_of(slot) {
                    Some(c) => classes |= FormKey::pack([(slot, c as u8)]),
                    None => return need,
                }
            }
            return (classes != 0).then_some((classes, false));
        }
        need
    }

    /// (dual-source forms built and discarded, refusals of them by name).
    pub fn dual_counts() -> (u64, Vec<(&'static str, u64)>) {
        (BUILT_DUAL.load(Ordering::Relaxed), REFUSED_DUAL.lock().clone())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use ash::vk::{self, Handle};
    use std::sync::atomic::AtomicUsize;

    fn key(n: u64) -> FormKey {
        FormKey { vertex: 1, pixel: n, instance_slot: None, shared: None, rt: None, classes: FormKey::pack([(0, 1)]), dual: false, out: Default::default(), generated: false, pa: PaForm::default(), swz: [0; 8], kinds: 0, fold: None }
    }

    pub(crate) fn base() -> Arc<GraphicsProgram> {
        Arc::new(GraphicsProgram {
            vertex: vk::ShaderEXT::from_raw(1),
            pixel: Some(vk::ShaderEXT::from_raw(2)),
            set_layout: vk::DescriptorSetLayout::null(),
            pipeline_layout: vk::PipelineLayout::null(),
            bindings: Vec::new(),
            bindless: false,
            bindless_slots: Vec::new(),
            buffer_slots: Vec::new(),
            addressed: Vec::new(),
            #[cfg(feature = "loop-watchdog")]
            watchdogs: Vec::new(),
            storage_images: Vec::new(),
            compare_samplers: Vec::new(),
            ps_early_tests: false,
            ps_tests_declare: rdna::translate::TestsDeclare::Nothing,
            ps_pops_interlock: false, pops_delivery_mask: 0,
            denorm32_left: [false; 2],
            push: true,
            mrt: [None; 8],
            objects: None,
            form: None,
            generated: Default::default(),
            geometry: None,
            copy: None,
        })
    }

    /// A pixel program that exports colour slots 0, 1 and 2 (their four channels from v0 to v3) and ends, translated in the
    /// stored form `mrt`.
    pub(crate) fn exporting(mrt: [MrtSpec; 8]) -> FormSource {
        exporting_slots(mrt, 3)
    }

    /// `exporting` for a program that exports slots 0 to `slots - 1`.
    pub(crate) fn exporting_slots(mrt: [MrtSpec; 8], slots: u32) -> FormSource {
        let mut words = Vec::new();
        for t in 0..slots {
            words.push(0xF800_0000 | (t << 4) | 0xF);
            words.push(0x0302_0100);
        }
        words.push(0xBF81_0000);
        let insts = rdna::decode_program(&words).unwrap();
        let plan = Arc::new(rdna::analysis::analyze(&insts, 2, 0));
        let mut spec = super::super::stagedecode::common_spec_of(&super::super::stagedecode::DeviceFacts::default(), translate::Stage::Fragment);
        spec.mrt = mrt;
        let out = translate::translate(&insts, &plan, &spec).unwrap();
        let tr = Arc::new(super::super::stagedecode::translated(&insts, out, &plan, 0, 0, spec));
        FormSource { code: Arc::new(Code { hash: 7, writes_memory: translate::writes_memory(&insts), words, insts, mrtz_alpha: false, export_no_write: false }), tr, stored: None }
    }

    fn source() -> FormSource {
        exporting([MrtSpec::default(); 8])
    }

    /// The SPIR-V words of a module after the header, as (opcode, operands).
    fn spirv_instructions(spirv: &[u32]) -> Vec<(u32, Vec<u32>)> {
        let (mut out, mut i) = (Vec::new(), 5);
        while i < spirv.len() {
            let (op, n) = (spirv[i] & 0xFFFF, (spirv[i] >> 16) as usize);
            out.push((op, spirv[i + 1..i + n].to_vec()));
            i += n.max(1);
        }
        out
    }

    /// The generated minimal pixel stage (`translate_generated_pixel`, `FormKey::generated`) of every output form: no binding, no input, no colour output;
    /// the `SampleMask` built-in for the per-pixel AA masks, `FragDepth` (DepthReplacing, no early tests) for the line and point depth offset, both for both;
    /// a generated key differs from the same key of a program's form; the default form has no key of its own (`build_generated` refuses it).
    #[test]
    fn the_generated_pixel_stage_has_only_the_outputs_of_its_forms() {
        use translate::psout::{AaMasks, LineBias, PsOut};
        const SAMPLE_MASK: u32 = 20;
        const FRAG_DEPTH: u32 = 22;
        let aa = AaMasks { masks: [1, 3, 3, 1], out: true, cover: false };
        let bias = LineBias { offset: 2f32.to_bits(), scale: 0.5f32.to_bits(), clamp: 0, neg: -24, float_fmt: false };
        for (out, mask, depth) in [
            (PsOut { aa: Some(aa), bias: None }, true, false),
            (PsOut { aa: None, bias: Some(bias) }, false, true),
            (PsOut { aa: Some(aa), bias: Some(LineBias { float_fmt: true, neg: -23, ..bias }) }, true, true),
            (PsOut::default(), false, false),
        ] {
            let raw = generated_pixel_raw(out).unwrap_or_else(|e| panic!("{out:?}: {e}"));
            assert_eq!(generated_layout_fault(&raw), None, "{out:?}");
            let t = translate_generated_pixel(out).unwrap_or_else(|e| panic!("{out:?}: {e}"));
            let ins = spirv_instructions(&t.spirv);
            let builtins: Vec<u32> = ins.iter().filter(|(op, a)| *op == 71 && a[1] == 11).map(|(_, a)| a[2]).collect();
            assert_eq!(builtins.contains(&SAMPLE_MASK), mask, "{out:?}");
            assert_eq!(builtins.contains(&FRAG_DEPTH), depth, "{out:?}");
            // No colour output Location (OpDecorate Location, decoration 30), no early tests (ExecutionMode 9).
            assert!(!ins.iter().any(|(op, a)| *op == 71 && a[1] == 30), "{out:?}: no colour output");
            assert!(!ins.iter().any(|(op, a)| *op == 16 && a[1] == 9), "{out:?}: no early tests");
            assert_eq!(ins.iter().any(|(op, a)| *op == 16 && a[1] == 12), depth, "{out:?}: DepthReplacing");
        }
        // Two keys of one program that differ in the generated flag or in a value of the forms are two forms.
        let (a, b) = (FormKey { generated: true, ..key(0) }, key(0));
        assert_ne!(a, b);
        let c = FormKey { out: PsOut { aa: Some(aa), bias: None }, ..a };
        let d = FormKey { out: PsOut { aa: Some(AaMasks { masks: [1, 3, 3, 3], ..aa }), bias: None }, ..a };
        assert!(c != a && c != d);
        // The default key has no form to make; a program with no stored objects (a unit test's) has no vertex object to put it next to.
        let (src, base) = (source(), base());
        assert_eq!(build_with(&a, &src, &base, |_, _| unreachable!()).err(), Some(refusal::NO_SOURCE));
    }

    #[test]
    fn a_key_packs_two_bits_a_slot() {
        let k = key(1);
        assert_eq!((k.class_of(0), k.class_of(1)), (Some(1), None));
        assert_eq!(FormKey::pack([(2, 0), (7, 2)]), 1 << 4 | 3 << 14);
        let k = FormKey { classes: FormKey::pack([(2, 0), (7, 2)]), ..k };
        assert_eq!((k.class_of(2), k.class_of(7), k.class_of(3)), (Some(0), Some(2), None));
    }

    /// Pending, then ready, then reused: live play (no waiting) holds the draw while the worker builds, a replay waits, and a
    /// second draw of the same key builds nothing.
    #[test]
    fn a_form_is_pending_then_ready_then_reused() {
        let built = Arc::new(AtomicUsize::new(0));
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let (b, g) = (Arc::clone(&built), Arc::clone(&gate));
        let builder: Arc<Builder> = Arc::new(move |_k, _s, base| {
            let mut open = g.0.lock();
            while !*open {
                g.1.wait(&mut open);
            }
            b.fetch_add(1, Ordering::SeqCst);
            let mut p = (**base).clone();
            p.pixel = Some(vk::ShaderEXT::from_raw(99));
            Ok(Arc::new(p))
        });
        let svc = FormService::with_builder(builder, false);
        let (src, base) = (source(), base());
        let req = |n| FormRequest { key: key(n), src: &src, base: &base, vertex: None, stored: None };
        assert!(matches!(svc.lookup(&req(1)), Form::Pending));
        assert!(matches!(svc.lookup(&req(1)), Form::Pending));
        *gate.0.lock() = true;
        gate.1.notify_all();
        // Startup preflight takes over the pending request without a second build.
        let Form::Ready(p) = svc.preflight(&req(1)) else { panic!("ready") };
        assert_eq!(p.pixel, Some(vk::ShaderEXT::from_raw(99)));
        assert!(matches!(svc.lookup(&req(1)), Form::Ready(_)));
        assert_eq!(built.load(Ordering::SeqCst), 1);
        // Another key builds another.
        assert!(matches!(svc.preflight(&req(2)), Form::Ready(_)));
        assert_eq!(built.load(Ordering::SeqCst), 2);
        let (made, refused, held) = svc.counts();
        assert_eq!((made, refused, held), (2, 0, 2));
        svc.require_prepared();
        assert!(matches!(svc.lookup(&req(1)), Form::Ready(_)));
        assert!(matches!(svc.lookup(&req(3)), Form::Refused(refusal::UNPREPARED)));
        assert_eq!(built.load(Ordering::SeqCst), 2);
        assert!(matches!(svc.preflight(&req(3)), Form::Ready(_)));
        assert!(matches!(svc.lookup(&req(3)), Form::Ready(_)));
        assert_eq!(built.load(Ordering::SeqCst), 3);
    }

    /// The two kinds of a key (`covpa2v2`): the vertex fields never make a pixel part, the colour classes and the linear interpolation never make a vertex part, and a key
    /// with neither is the identity of the program.
    #[test]
    fn covpa2v2_pixel_part_ignores_vertex_fields() {
        let plain = FormKey { classes: 0, ..key(1) };
        assert!(!plain.pixel_part() && !plain.vertex_part());
        let vertex = FormKey { pa: PaForm { ucp: 0x3F, prog_near: true, xform: true, xy_clip: true, ..PaForm::default() }, ..plain };
        assert!(vertex.vertex_part() && !vertex.pixel_part());
        let linear = FormKey { pa: PaForm { persp_off: true, ..PaForm::default() }, ..plain };
        assert!(linear.pixel_part() && !linear.vertex_part());
        assert!(key(1).pixel_part() && !key(1).vertex_part(), "the colour classes");
        assert!(FormKey { dual: true, ..plain }.pixel_part());
        // The vertex bits are part of the key's identity.
        assert_ne!(plain, vertex);
        assert_ne!(vertex, FormKey { pa: PaForm { ucp: 0x3E, ..vertex.pa }, ..vertex });
    }

    /// A key with a vertex part builds its vertex object with the vertex builder and leaves the pixel object of the stored program; a key with both builds the vertex object
    /// first and hands the pixel builder the program that has it; a key with only a pixel part never calls the vertex builder.
    #[test]
    fn covpa2v2_vertex_part_builds_beside_the_stored_pixel_object() {
        let vertex_built = Arc::new(AtomicUsize::new(0));
        let pixel_built = Arc::new(AtomicUsize::new(0));
        let (vb, pb) = (Arc::clone(&vertex_built), Arc::clone(&pixel_built));
        let vertex_builder: Arc<VertexBuilder> = Arc::new(move |_k, _s, base| {
            vb.fetch_add(1, Ordering::SeqCst);
            let mut p = (**base).clone();
            p.vertex = vk::ShaderEXT::from_raw(77);
            Ok(Arc::new(p))
        });
        let builder: Arc<Builder> = Arc::new(move |_k, _s, base| {
            pb.fetch_add(1, Ordering::SeqCst);
            let mut p = (**base).clone();
            p.pixel = Some(vk::ShaderEXT::from_raw(99));
            Ok(Arc::new(p))
        });
        let svc = FormService::with_builders(builder, vertex_builder, true);
        let (src, base) = (source(), base());
        let stored_pixel = base.pixel;
        let identity = FormKey { classes: 0, ..key(1) };
        let vertex_only = FormKey { pa: PaForm { ucp: 0x3F, ..PaForm::default() }, ..identity };
        let both = FormKey { classes: FormKey::pack([(0, 1)]), ..vertex_only };
        let pixel_only = FormKey { classes: FormKey::pack([(0, 1)]), ..identity };
        let req = |key: FormKey| FormRequest { key, src: &src, base: &base, vertex: Some(&src), stored: None };
        let Form::Ready(p) = svc.lookup(&req(vertex_only)) else { panic!("vertex only") };
        assert_eq!((p.vertex, p.pixel), (vk::ShaderEXT::from_raw(77), stored_pixel), "the stored pixel object stays");
        assert_eq!((vertex_built.load(Ordering::SeqCst), pixel_built.load(Ordering::SeqCst)), (1, 0));
        let Form::Ready(p) = svc.lookup(&req(both)) else { panic!("both") };
        assert_eq!((p.vertex, p.pixel), (vk::ShaderEXT::from_raw(77), Some(vk::ShaderEXT::from_raw(99))));
        assert_eq!((vertex_built.load(Ordering::SeqCst), pixel_built.load(Ordering::SeqCst)), (2, 1));
        let Form::Ready(p) = svc.lookup(&req(pixel_only)) else { panic!("pixel only") };
        assert_eq!((p.vertex, p.pixel), (base.vertex, Some(vk::ShaderEXT::from_raw(99))));
        assert_eq!((vertex_built.load(Ordering::SeqCst), pixel_built.load(Ordering::SeqCst)), (2, 2));
        // A vertex part with no vertex source is refused by name, never dropped.
        let none = FormRequest { key: FormKey { pixel: 3, ..vertex_only }, src: &src, base: &base, vertex: None, stored: None };
        assert!(matches!(svc.lookup(&none), Form::Refused(refusal::NO_SOURCE)));
    }

    /// covcb2t2r: the slots whose colour target stores the components in another order are in the key (`swz`, a permutation a slot) and the form
    /// permutes those slots' output channels (`MrtSpec::swz`): the order of each slot, only exported slots, the second source of the dual-source form in
    /// the order of attachment 0; a key without an order is the form it was.
    #[test]
    fn a_colour_target_order_is_in_the_key_and_permutes_the_forms_output() {
        let typed = MrtSpec { export_format: 4, class: 0, swz: 0 };
        let src = exporting([typed, typed, typed, MrtSpec::default(), MrtSpec::default(), MrtSpec::default(), MrtSpec::default(), MrtSpec::default()]);
        let (rgba_rev, alpha_only) = (u32::from(translate::mrt_swz(4, 2).unwrap()), u32::from(translate::mrt_swz(1, 3).unwrap()));
        assert_eq!(FormKey::pack_swz([(0, rgba_rev), (3, alpha_only)]), [rgba_rev, 0, 0, alpha_only, 0, 0, 0, 0]);
        let base = FormKey { classes: 0, ..key(1) };
        let k = FormKey { swz: FormKey::pack_swz([(0, rgba_rev), (2, alpha_only)]), ..base };
        let stored = translate_form(&base, &src).unwrap();
        let (spec, out) = translate_form(&k, &src).unwrap();
        assert_eq!(spec.mrt.map(|m| m.swz), [rgba_rev, 0, alpha_only, 0, 0, 0, 0, 0]);
        assert_eq!(stored.0.mrt.map(|m| m.swz), [0; 8]);
        // The same exports at the same Locations, in another module.
        assert_eq!((out.mrt_mask, MrtMap::of(&spec.mrt, out.mrt_mask)), (stored.1.mrt_mask, MrtMap::of(&stored.0.mrt, stored.1.mrt_mask)));
        assert_ne!(out.spirv, stored.1.spirv);
        // A slot the program does not export has nothing to permute: the key is refused as a slot the code does not allow.
        let unexported = FormKey { swz: FormKey::pack_swz([(5, rgba_rev)]), ..base };
        assert_eq!(translate_form(&unexported, &src).err(), Some(super::super::draw::refusal::MRT_CLASS_MISMATCH));
        // The dual-source form's second source is stored in the order of attachment 0.
        let dual = FormKey { classes: 0, dual: true, swz: FormKey::pack_swz([(0, rgba_rev)]), ..key(1) };
        let (spec, _) = translate_form(&dual, &src).unwrap();
        assert_eq!((spec.mrt[0].swz, spec.mrt[1].swz, spec.mrt[1].class), (rgba_rev, rgba_rev, translate::MRT_SRC1));
        // A second key per order: two draws of one program on targets of different orders are two forms.
        assert_ne!(k, FormKey { swz: FormKey::pack_swz([(0, translate::mrt_swz(4, 3).unwrap())]), ..k });
    }

    /// covcb2t2r2b: a packed colour target (the pack code in the key's `swz`) is served by the form that writes the element's bytes as one unsigned
    /// output at the slot's Location, whatever class the program's export has; its blend source (the dual-source form) is no packed target's.
    #[test]
    fn a_packed_colour_target_is_in_the_key_and_writes_one_unsigned_output() {
        let typed = MrtSpec { export_format: 4, class: 0, swz: 0 };
        let untyped = MrtSpec { export_format: 9, class: translate::MRT_SPLIT, swz: 0 };
        let src = exporting([typed, untyped, typed, MrtSpec::default(), MrtSpec::default(), MrtSpec::default(), MrtSpec::default(), MrtSpec::default()]);
        let code = translate::cbpack::code_of(10, 2, 0, 0);
        let wide = translate::cbpack::code_of(12, 7, 0, 3);
        let base = FormKey { classes: 0, ..key(1) };
        let stored = translate_form(&base, &src).unwrap();
        let k = FormKey { swz: FormKey::pack_swz([(0, code), (1, wide)]), ..base };
        let (spec, out) = translate_form(&k, &src).unwrap();
        assert_eq!(spec.mrt.map(|m| m.swz), [code, wide, 0, 0, 0, 0, 0, 0]);
        // Slot 0 (a typed float export) and slot 1 (an untyped split export) are one unsigned output each; slot 2 keeps its float output.
        let map = MrtMap::of(&spec.mrt, out.mrt_mask);
        assert_eq!(map.classes[..3], [0b100, 0b100, 0b001]);
        assert_eq!(map.at[..3], [0, 1, 2]);
        assert_eq!(MrtMap::of(&stored.0.mrt, stored.1.mrt_mask).classes[..3], [0b001, 0b111, 0b001], "the stored form is as it was");
        assert_ne!(out.spirv, stored.1.spirv);
        // Two pack codes are two forms; the same code on another slot is another key.
        assert_ne!(k, FormKey { swz: FormKey::pack_swz([(0, wide), (1, wide)]), ..k });
        assert_ne!(k, FormKey { swz: FormKey::pack_swz([(0, code), (2, wide)]), ..k });
        // A packed slot the program does not export has nothing to pack.
        let unexported = FormKey { swz: FormKey::pack_swz([(5, code)]), ..base };
        assert_eq!(translate_form(&unexported, &src).err(), Some(super::super::draw::refusal::MRT_CLASS_MISMATCH));
        // No blend reads a packed target: the dual-source form of a packed attachment 0 is refused.
        let dual = FormKey { classes: 0, dual: true, swz: FormKey::pack_swz([(0, code)]), ..key(1) };
        assert_eq!(translate_form(&dual, &src).err(), Some(super::super::drawstate::refusal::BLEND_FORMAT));
    }

    /// A refused form stays refused by its name, and past the budget a new key is refused `second_form_budget`.
    #[test]
    fn a_refusal_is_kept_and_the_budget_ends_at_1000() {
        let builder: Arc<Builder> = Arc::new(|k, _s, base| if k.pixel == 5 { Err(refusal::TRANSLATE) } else { Ok(Arc::clone(base)) });
        let svc = FormService::with_builder(builder, true);
        let (src, base) = (source(), base());
        let req = |n| FormRequest { key: key(n), src: &src, base: &base, vertex: None, stored: None };
        assert!(matches!(svc.lookup(&req(5)), Form::Refused(refusal::TRANSLATE)));
        assert!(matches!(svc.lookup(&req(5)), Form::Refused(refusal::TRANSLATE)));
        for n in 100..100 + (BUDGET as u64 - 1) {
            assert!(matches!(svc.lookup(&req(n)), Form::Ready(_)), "{n}");
        }
        assert!(matches!(svc.lookup(&req(9999)), Form::Refused(refusal::BUDGET)));
        // A key already built still answers.
        assert!(matches!(svc.lookup(&req(100)), Form::Ready(_)));
    }

    /// The stored form of a stage whose slots 0 and 2 lost their signed class to the device's Locations (`mrt_fit`): the key that
    /// types slot 0 as signed gives a form that writes slot 0 as one signed output at Location 0 and binds as the stored program
    /// does; a slot the key types that is no untyped export is `mrt_class_mismatch`; the dual-source form has the stored
    /// program's exported slots, its outputs at Location 0 Index 0 and 1, and needs slot 1 exported.
    #[test]
    fn a_second_form_is_the_stored_translation_with_the_slots_the_key_names() {
        let fu = MrtSpec { export_format: 1, class: translate::MRT_FLOAT_UINT, swz: 0 };
        let typed = MrtSpec { export_format: 4, class: 0, swz: 0 };
        let mut mrt = [MrtSpec::default(); 8];
        mrt[0] = fu;
        mrt[1] = typed;
        mrt[2] = fu;
        let src = exporting(mrt);
        assert_eq!(src.tr.out.mrt_mask, 0b111);
        let mut k = key(1);
        k.classes = FormKey::pack([(0, 1)]);
        let (spec, out) = translate_form(&k, &src).unwrap();
        assert_eq!((spec.mrt[0].class, spec.mrt[2].class), (1, translate::MRT_FLOAT_UINT));
        assert_eq!(out.mrt_mask, 0b111);
        let map = MrtMap::of(&spec.mrt, out.mrt_mask);
        // Slot 0 is one Location, slot 1 the next, slot 2 (float or unsigned) takes two.
        assert_eq!((map.split, map.at[..3].to_vec(), map.count, map.dual), (0b100, vec![0, 1, 2], 4, false));
        assert_eq!(map.classes[0], 0b010);
        // A class the program's code rules out, or a slot that is no untyped export, is a mismatch.
        k.classes = FormKey::pack([(1, 1)]);
        assert_eq!(translate_form(&k, &src).err(), Some(super::super::draw::refusal::MRT_CLASS_MISMATCH));
        k.classes = FormKey::pack([(5, 0)]);
        assert_eq!(translate_form(&k, &src).err(), Some(super::super::draw::refusal::MRT_CLASS_MISMATCH));
        // The dual-source form: slot 0 typed by the draw, slot 1 the second source, one Location in all.
        let dual = FormKey { classes: FormKey::pack([(0, 0)]), dual: true, ..key(1) };
        let (spec, out) = translate_form(&dual, &src).unwrap();
        assert_eq!((spec.mrt[0].class, spec.mrt[1].class), (0, translate::MRT_SRC1));
        let map = MrtMap::of(&spec.mrt, out.mrt_mask);
        assert_eq!((map.dual, map.count, map.at[0], map.at[1], map.at[2]), (true, 1, 0, 0, u32::MAX));
        // A program that exports only slot 0 has no second source; an untyped slot 0 the key does not type is no form.
        let one = exporting_slots(mrt, 1);
        assert_eq!(translate_form(&dual, &one).err(), Some(super::super::drawstate::refusal::BLEND_DUAL_NO_SECOND_EXPORT));
        let untyped = FormKey { classes: 0, dual: true, ..key(1) };
        assert_eq!(translate_form(&untyped, &src).err(), Some(super::super::draw::refusal::MRT_CLASS_MISMATCH));
        // A slot 1 whose export format is an integer type cannot be the second source.
        let mut ints = mrt;
        ints[1] = MrtSpec { export_format: 7, class: 2, swz: 0 };
        assert_eq!(translate_form(&dual, &exporting(ints)).err(), Some(super::super::drawstate::refusal::BLEND_DUAL_NO_SECOND_EXPORT));
    }

    /// covcb2b2, covcb2b3: a fold in the key (`translate::AlphaFolds`) gives a form whose translation carries it (`Spec::alpha_fold`) on each slot the program
    /// exports as float; the same key with another fold is another form; a fold on a slot the program does not export, on a slot other than 0 beside
    /// the dual-source form, or on a slot the key leaves integer is `force_dst_alpha_unexpressible`. A key with no fold is the form it was. Two slots fold in
    /// one form; a fold that reads the program's second export needs it exported and makes the layout of slot 0 alone.
    #[test]
    fn a_fold_in_the_key_is_the_stored_translation_with_the_fold() {
        use translate::{AlphaFold, AlphaFolds, FoldFactor, FoldOp, FoldRgb};
        let fu = MrtSpec { export_format: 1, class: translate::MRT_FLOAT_UINT, swz: 0 };
        let mut mrt = [MrtSpec::default(); 8];
        mrt[0] = fu;
        mrt[2] = fu;
        let src = exporting(mrt);
        let zero = FoldFactor { constant: 0, slope: 0, second: 0 };
        let fold = AlphaFold { slot: 0, clamp: 1, op: FoldOp::Add, src: zero, dst: zero, rgb_saturate: false, srgb: 0, carry: false, rgb_mul: FoldRgb::None };
        let set = |f: AlphaFold| AlphaFolds::of([f]);
        let with = FormKey { classes: FormKey::pack([(0, 0)]), fold: set(fold), ..key(1) };
        let (spec, _) = translate_form(&with, &src).unwrap();
        assert_eq!(spec.alpha_fold, set(fold));
        assert_eq!(spec.mrt[0].class, 0);
        let (plain, _) = translate_form(&FormKey { fold: None, ..with }, &src).unwrap();
        assert_eq!(plain.alpha_fold, None);
        assert_ne!(with, FormKey { fold: set(AlphaFold { clamp: 2, ..fold }), ..with });
        let refused = super::super::drawstate::refusal::FORCE_DST_ALPHA_UNEXPRESSIBLE;
        // Slot 5 is not exported; a slot the key does not type is no one float output.
        assert_eq!(translate_form(&FormKey { fold: set(AlphaFold { slot: 5, ..fold }), ..with }, &src).err(), Some(refused));
        assert!(translate_form(&FormKey { dual: true, ..with }, &src).is_ok(), "the program's own second source takes the fold of slot 0");
        // The slot left untyped by the key stays the stored split class: not one float output (the draw types every folded slot).
        assert_eq!(translate_form(&FormKey { classes: 0, ..with }, &src).err(), Some(refused));
        // The colour of a slot (the sRGB encoding of a DEGAMMA draw with a logic operation) is a fold as well, and two slots fold in one form (covcb2b3).
        let enc = |slot: u8| AlphaFold { slot, op: FoldOp::Pass, srgb: 1 << slot, ..fold };
        let both = AlphaFolds::of([enc(0), AlphaFold { slot: 2, ..fold }]);
        let (spec, _) = translate_form(&FormKey { classes: FormKey::pack([(0, 0), (2, 0)]), fold: both, ..with }, &src).unwrap();
        assert_eq!((spec.alpha_fold, spec.alpha_fold.map(|s| s.slots())), (both, Some(0b101)));
        assert_eq!(translate_form(&FormKey { classes: FormKey::pack([(0, 0)]), fold: both, ..with }, &src).err(), Some(refused), "slot 2 is not typed float by the key");
        // A carry fold (`AlphaFold::carry`) is the dual-source layout of slot 0 with no export of slot 1 needed: slot 1 is the second source the form makes.
        let carry = AlphaFold { carry: true, ..fold };
        let (spec, _) = translate_form(&FormKey { classes: FormKey::pack([(0, 0)]), fold: set(carry), ..key(1) }, &src).unwrap();
        assert_eq!((spec.mrt[0].class, spec.mrt[1].class, spec.alpha_fold), (0, translate::MRT_SRC1_FOLDED, set(carry)));
        let map = MrtMap::of(&spec.mrt, 0b101);
        assert_eq!((map.dual, map.count, map.at[0]), (true, 1, 0));
        // A carry on another slot, or beside slot 2's fold, is no carry form (the second source is slot 0's).
        assert_eq!(translate_form(&FormKey { classes: FormKey::pack([(0, 0), (2, 0)]), fold: set(AlphaFold { slot: 2, ..carry }), ..key(1) }, &src).err(), Some(refused));
        assert_eq!(translate_form(&FormKey { classes: FormKey::pack([(0, 0), (2, 0)]), fold: AlphaFolds::of([carry, AlphaFold { slot: 2, ..fold }]), ..key(1) }, &src).err(), Some(refused));
        // A fold that reads the program's second export (`AlphaFold::second_used`) needs it exported (a float), and is the layout of slot 0 with no output of
        // slot 1 (`MRT_SRC1_FOLDED`) unless the draw's own equation reads the second source (`dual`).
        let reads = AlphaFold { src: FoldFactor { second: 1f32.to_bits(), ..zero }, ..fold };
        let only_first = exporting_slots(mrt, 1);
        let no_second = translate_form(&FormKey { classes: FormKey::pack([(0, 0)]), fold: set(reads), ..key(1) }, &only_first).err();
        assert_eq!(no_second, Some(super::super::drawstate::refusal::BLEND_DUAL_NO_SECOND_EXPORT), "the program exports no slot 1");
        let mut both_slots = [MrtSpec::default(); 8];
        both_slots[0] = fu;
        both_slots[1] = fu;
        let dual_src = exporting(both_slots);
        let (spec, _) = translate_form(&FormKey { classes: FormKey::pack([(0, 0)]), fold: set(reads), ..key(1) }, &dual_src).unwrap();
        assert_eq!((spec.mrt[1].class, spec.alpha_fold), (translate::MRT_SRC1_FOLDED, set(reads)));
        // The program's own second source (the dual form) takes a fold of slot 0 beside it, and one that reads it, never a carry (the one second source is the
        // program's).
        let dual_key = FormKey { dual: true, classes: FormKey::pack([(0, 0)]), ..key(1) };
        let (spec, _) = translate_form(&FormKey { fold: set(fold), ..dual_key }, &dual_src).unwrap();
        assert_eq!((spec.mrt[1].class, spec.alpha_fold), (translate::MRT_SRC1, set(fold)));
        let (spec, _) = translate_form(&FormKey { fold: set(reads), ..dual_key }, &dual_src).unwrap();
        assert_eq!((spec.mrt[1].class, spec.alpha_fold), (translate::MRT_SRC1, set(reads)));
        assert_eq!(translate_form(&FormKey { fold: set(carry), ..dual_key }, &dual_src).err(), Some(refused));
        assert_eq!(translate_form(&FormKey { fold: set(AlphaFold { slot: 1, ..fold }), ..dual_key }, &dual_src).err(), Some(refused));
    }
    fn copy_kernel(plane: rdna::kernels::plane_copy::Plane, ms: bool, arrayed: bool, float32_exact: bool) -> rdna::kernels::plane_copy::CopyKernel {
        rdna::kernels::plane_copy::CopyKernel { plane, ms, arrayed, float32_exact }
    }

    /// A copy request of the vertex stage `vertex` and the program `base` with no rasterizer form and the first provoking vertex.
    fn copy_req<'a>(vertex: &'a FormSource, rect: bool, kernel: rdna::kernels::plane_copy::CopyKernel, base: &'a Arc<GraphicsProgram>) -> CopyRequest<'a> {
        CopyRequest { vertex, rect, kernel, pa: PaForm::default(), provoking_last: false, shared: None, rt: None, stored: None, base }
    }

    fn copy_service(copy: Arc<CopyBuilder>, waits: bool) -> FormService {
        FormService::with_every_builder(
            Arc::new(|_, _, base| Ok(Arc::clone(base))), Arc::new(|_, _, base| Ok(Arc::clone(base))), Arc::new(|_, _, base| Ok(Arc::clone(base))), copy, waits,
        )
    }

    /// The copy form of one program is one form per kernel, per rect or plain vertex form, per rasterizer form of the vertex stage and per provoking vertex:
    /// sixteen kernels and both, each built once and kept.
    #[test]
    fn covdbs4_copy_key_per_kernel_and_rect() {
        let built = Arc::new(AtomicUsize::new(0));
        let b = Arc::clone(&built);
        let copy: Arc<CopyBuilder> = Arc::new(move |_vs, params, base, _planes| {
            b.fetch_add(1, Ordering::SeqCst);
            let mut p = (**base).clone();
            let kernel = params.kernel;
            p.pixel = Some(vk::ShaderEXT::from_raw(500 + u64::from(params.rect) + 2 * kernel.ms as u64 + 4 * kernel.arrayed as u64 + 8 * kernel.float32_exact as u64));
            Ok(Arc::new(p))
        });
        let svc = copy_service(copy, true);
        let (src, base) = (source(), base());
        let mut seen = std::collections::HashSet::new();
        for kernel in rdna::kernels::plane_copy::CopyKernel::all() {
            for rect in [false, true] {
                let req = copy_req(&src, rect, kernel, &base);
                assert!(seen.insert(req.key()), "{kernel:?} rect {rect}: one key per kernel and rect");
                let Form::Ready(p) = svc.lookup_copy(&req) else { panic!("ready") };
                assert!(p.pixel.is_some());
            }
        }
        assert_eq!(seen.len(), 32);
        assert_eq!(built.load(Ordering::SeqCst), 32);
        // Asked again, nothing is built; a rect form and a pixel form of the same program are keys of their own.
        let kernel = copy_kernel(rdna::kernels::plane_copy::Plane::Depth, false, false, true);
        assert!(matches!(svc.lookup_copy(&copy_req(&src, true, kernel, &base)), Form::Ready(_)));
        assert_eq!(built.load(Ordering::SeqCst), 32);
        // The rasterizer form of the vertex stage and the provoking vertex are part of the key (the form's vertex and geometry stages depend on them): each its own form.
        let clipped = CopyRequest { pa: PaForm { ucp: 1, ..PaForm::default() }, ..copy_req(&src, false, kernel, &base) };
        let last = CopyRequest { provoking_last: true, ..copy_req(&src, true, kernel, &base) };
        assert_ne!(clipped.key(), copy_req(&src, false, kernel, &base).key());
        assert_ne!(last.key(), copy_req(&src, true, kernel, &base).key());
        assert!(matches!(svc.lookup_copy(&clipped), Form::Ready(_)));
        assert!(matches!(svc.lookup_copy(&last), Form::Ready(_)));
        assert_eq!(built.load(Ordering::SeqCst), 34);
        let (made, refused, held) = svc.counts();
        assert_eq!((made, refused, held), (34, 0, 0));
    }

    /// `rect_stages` (the modules of a rect form, factored out of `build_rect` for the copy form's rect geometry stage): with no layer or viewport index in the
    /// vertex stage the vertex module is the stage's own and the geometry stage is `rectgs::rect_list_gs_with` over the parameters the vertex stage writes and the
    /// pixel inputs asked (the copy form asks none: its kernel reads no varying); the provoking vertex is the pass's. Must change nothing: the same modules as
    /// the rect form made before the factoring.
    #[test]
    fn covdbs4c_rect_stages_are_the_rect_forms_modules() {
        use super::super::rectgs::{rect_list_gs_with, RectPass};
        let src = source();
        let out = &src.tr.out;
        for last in [false, true] {
            for ps_in_mask in [0u32, 3] {
                let params = RectParams { ps_in_mask, bary: None, provoking_last: last };
                let (vertex, geometry) = rect_stages(&src, &out.spirv, &params).unwrap();
                assert_eq!(vertex, out.spirv, "no layer or viewport index: the vertex module is the stage's own");
                let pass = RectPass::at_free_locations(out.param_mask, false, false, last).unwrap();
                assert_eq!(geometry, rect_list_gs_with(out.param_mask, out.param_mask | ps_in_mask, src.tr.spec.clip_planes, &pass), "last {last} inputs {ps_in_mask:#x}");
            }
        }
        // The pixel inputs the vertex stage does not write are in the geometry stage's outputs: another mask is another module.
        let at = |mask| rect_stages(&src, &out.spirv, &RectParams { ps_in_mask: mask, bary: None, provoking_last: false }).unwrap().1;
        assert_ne!(at(0), at(3));
    }

    /// The builder is given what the request says: the rect flag, the kernel, the rasterizer forms and the provoking vertex.
    #[test]
    fn covdbs4_copy_builder_gets_the_request() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let s = Arc::clone(&seen);
        let copy: Arc<CopyBuilder> = Arc::new(move |_vs, params, base, _planes| {
            s.lock().push((params.rect, params.kernel, params.pa, params.provoking_last));
            Ok(Arc::clone(base))
        });
        let svc = copy_service(copy, true);
        let (src, base) = (source(), base());
        let kernel = copy_kernel(rdna::kernels::plane_copy::Plane::Stencil, true, true, false);
        let pa = PaForm { prog_near: true, ..PaForm::default() };
        let req = CopyRequest { pa, provoking_last: true, ..copy_req(&src, true, kernel, &base) };
        assert!(matches!(svc.preflight_copy(&req), Form::Ready(_)));
        svc.require_prepared();
        assert!(matches!(svc.lookup_copy(&req), Form::Ready(_)));
        assert!(matches!(svc.lookup_copy(&CopyRequest { rect: false, ..req }), Form::Refused(refusal::UNPREPARED)));
        assert_eq!(*seen.lock(), vec![(true, kernel, pa, true)]);
    }

    /// The pixel, rect and copy forms are counted against the session's budget of 1000 (a pixel lookup counts the pixel and copy forms, a rect lookup the three,
    /// a copy lookup the three), a refusal of a copy is kept by its name, and a copy form built before the budget ends still answers. A live draw (no waiting)
    /// is held while the copy is built, as for the other forms.
    #[test]
    fn covdbs4_copy_forms_share_the_budget() {
        let copy: Arc<CopyBuilder> = Arc::new(|_vs, params, base, _planes| if params.kernel.ms { Err(refusal::COPY_LAYERED) } else { Ok(Arc::clone(base)) });
        let svc = copy_service(copy, true);
        let (src, base) = (source(), base());
        let depth = copy_kernel(rdna::kernels::plane_copy::Plane::Depth, false, false, true);
        let stencil = copy_kernel(rdna::kernels::plane_copy::Plane::Stencil, false, false, true);
        let ms = copy_kernel(rdna::kernels::plane_copy::Plane::Depth, true, false, true);
        let req = |kernel, rect| copy_req(&src, rect, kernel, &base);
        assert!(matches!(svc.lookup_copy(&req(ms, false)), Form::Refused(refusal::COPY_LAYERED)));
        assert!(matches!(svc.lookup_copy(&req(ms, false)), Form::Refused(refusal::COPY_LAYERED)));
        // 998 pixel forms and the refused copy make 999; the built copy is the thousandth.
        for n in 100..100 + 998u64 {
            let r = FormRequest { key: key(n), src: &src, base: &base, vertex: None, stored: None };
            assert!(matches!(svc.lookup(&r), Form::Ready(_)), "{n}");
        }
        assert!(matches!(svc.lookup_copy(&req(depth, false)), Form::Ready(_)));
        // The thousandth form is refused whatever its kind.
        assert!(matches!(svc.lookup_copy(&req(stencil, false)), Form::Refused(refusal::BUDGET)));
        assert!(matches!(svc.lookup(&FormRequest { key: key(9999), src: &src, base: &base, vertex: None, stored: None }), Form::Refused(refusal::BUDGET)));
        assert!(matches!(
            svc.lookup_rect(&RectRequest { vertex: &src, ps_in_mask: 0, bary: None, provoking_last: false, base: &base }),
            Form::Refused(refusal::BUDGET)
        ));
        // A form already built still answers.
        assert!(matches!(svc.lookup_copy(&req(depth, false)), Form::Ready(_)));
        assert!(matches!(svc.lookup_copy(&req(ms, false)), Form::Refused(refusal::COPY_LAYERED)));
        // A live draw is held while a copy is built.
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let g = Arc::clone(&gate);
        let slow: Arc<CopyBuilder> = Arc::new(move |_vs, _params, base, _planes| {
            let mut open = g.0.lock();
            while !*open {
                g.1.wait(&mut open);
            }
            Ok(Arc::clone(base))
        });
        let live = copy_service(slow, false);
        assert!(matches!(live.lookup_copy(&req(depth, false)), Form::Pending));
        *gate.0.lock() = true;
        gate.1.notify_all();
        live.set_waits(true);
        assert!(matches!(live.lookup_copy(&req(depth, false)), Form::Ready(_)));
    }

    /// With no copy form asked the budget counts are the cycle 1 ones: 999 pixel forms and one rect form fill the session exactly as before (covdbs4c).
    #[test]
    fn covdbs4_copy_bits_clear_change_nothing_in_the_budget() {
        let svc = copy_service(Arc::new(|_, _, base, _| Ok(Arc::clone(base))), true);
        let (src, base) = (source(), base());
        for n in 100..100 + 999u64 {
            let r = FormRequest { key: key(n), src: &src, base: &base, vertex: None, stored: None };
            assert!(matches!(svc.lookup(&r), Form::Ready(_)), "{n}");
        }
        // The thousandth is the rect form; another rect form is refused. A pixel lookup does not count the rect forms (as at the cycle 1 tree): one more pixel form is
        // made, and then the next is refused.
        assert!(matches!(svc.lookup_rect(&RectRequest { vertex: &src, ps_in_mask: 0, bary: None, provoking_last: false, base: &base }), Form::Ready(_)));
        assert!(matches!(svc.lookup_rect(&RectRequest { vertex: &src, ps_in_mask: 0, bary: None, provoking_last: true, base: &base }), Form::Refused(refusal::BUDGET)));
        assert!(matches!(svc.lookup(&FormRequest { key: key(5000), src: &src, base: &base, vertex: None, stored: None }), Form::Ready(_)));
        assert!(matches!(svc.lookup(&FormRequest { key: key(5001), src: &src, base: &base, vertex: None, stored: None }), Form::Refused(refusal::BUDGET)));
    }

    /// The key of a stencil-export pass (L13a): `with_stencil_pass` of the draw's key names the pass in `pa` and `kind::STENCIL_PASS`; each of the eight bit passes
    /// and each class is its own key (so its own form); the clearing pass and a class of every fragment are the stored module (the key unchanged); a form no plan makes
    /// is refused; the key is a pixel form (`pixel_part`) and no vertex form; the spec of the form (`db_kinds`) has no stencil export and the pass in `pa_form`; a key with
    /// no pass sets neither (must change nothing).
    #[test]
    fn a_stencil_pass_is_its_own_pixel_form_with_the_pass_in_the_key_and_the_spec() {
        let base_key = key(7);
        assert!(!base_key.pixel_part() || base_key.classes != 0);
        let mut seen = vec![base_key];
        for bit in 0..8u8 {
            let pass = base_key.with_stencil_pass(PaForm { stencil_bit: Some(bit), ..PaForm::default() }).unwrap();
            assert_eq!((pass.kinds, pass.pa.stencil_bit, pass.pa.stencil_class), (kind::STENCIL_PASS, Some(bit), None));
            assert!(pass.pixel_part() && !pass.vertex_part());
            assert!(!seen.contains(&pass), "bit {bit}");
            seen.push(pass);
        }
        for (value, mask) in [(0u8, 1u8), (1, 1), (0x80, 0x81), (0xFF, 0xFF), (0x05, 0x0F)] {
            let pass = base_key.with_stencil_pass(PaForm { stencil_class: Some((value, mask)), ..PaForm::default() }).unwrap();
            assert_eq!((pass.kinds, pass.pa.stencil_bit, pass.pa.stencil_class), (kind::STENCIL_PASS, None, Some((value, mask))));
            assert!(pass.pixel_part() && !pass.vertex_part());
            assert!(!seen.contains(&pass), "class {value:#x}/{mask:#x}");
            seen.push(pass);
        }
        // The pass keeps what the draw's key has (linear interpolation, other kinds) and adds its own.
        let drawn = FormKey { pa: PaForm { persp_off: true, ..PaForm::default() }, kinds: kind::MASK_DROP, ..base_key };
        let pass = drawn.with_stencil_pass(PaForm { stencil_bit: Some(3), ..PaForm::default() }).unwrap();
        assert_eq!((pass.pa.persp_off, pass.kinds), (true, kind::MASK_DROP | kind::STENCIL_PASS));
        // No pass: the stored module, the key unchanged.
        assert_eq!(base_key.with_stencil_pass(PaForm::default()), Ok(base_key));
        // A form no plan makes.
        for bad in [
            PaForm { stencil_bit: Some(8), ..PaForm::default() },
            PaForm { stencil_bit: Some(0), stencil_class: Some((0, 1)), ..PaForm::default() },
            PaForm { stencil_class: Some((0, 0)), ..PaForm::default() },
            PaForm { stencil_class: Some((2, 1)), ..PaForm::default() },
        ] {
            assert_eq!(base_key.with_stencil_pass(bad), Err(refusal::TRANSLATE), "{bad:?}");
        }
        // The spec: the pass key sets the export dropped and the pass in the form; a key without sets neither.
        let facts = super::super::stagedecode::DeviceFacts::default();
        let plain = || super::super::stagedecode::common_spec_of(&facts, translate::Stage::Fragment);
        let mut spec = plain();
        db_kinds(&mut spec, &base_key);
        assert_eq!((spec.stencil_dropped, spec.pa_form), (false, PaForm::default()));
        for pass_key in &seen[1..] {
            let mut spec = plain();
            db_kinds(&mut spec, pass_key);
            assert!(spec.stencil_dropped);
            assert_eq!((spec.pa_form.stencil_bit, spec.pa_form.stencil_class), (pass_key.pa.stencil_bit, pass_key.pa.stencil_class));
            // The spec's word holds the pass and reads back.
            assert_eq!(PaForm::from_bits(spec.pa_form.bits()), Some(spec.pa_form));
        }
        // STENCIL_DROP alone (the export dropped, no pass): the export is dropped and no pass is named.
        let mut spec = plain();
        db_kinds(&mut spec, &FormKey { kinds: kind::STENCIL_DROP, ..base_key });
        assert_eq!((spec.stencil_dropped, spec.pa_form.stencil_bit, spec.pa_form.stencil_class), (true, None, None));
    }
}
