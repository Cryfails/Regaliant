//! Second forms of pixel programs: a program is stored in one form (the shader store keeps no variants), and a draw whose state the
//! stored form cannot serve gets a second form of the same program, translated and created on its first appearance, in the
//! background, and kept for the session only (nothing is stored; one form is stored per program).
//!
//! Two kinds of draw need one, and both are about the colour outputs of the pixel stage (`rdna::translate::MrtSpec`):
//!
//! * the stored form of a stage whose untyped colour slots (export formats 1, 2, 3, 9) would take more output Locations than the
//!   device has dropped the signed (then the unsigned) class of its highest multi-class slots (`rdna::translate::mrt_fit`); a draw
//!   that binds a target of a dropped class to such a slot is served by the form that writes that slot as the target's class;
//! * a draw whose blend equation of attachment 0 reads the second source (the blend factors `SRC1_*`) is served by the dual-source
//!   form: the program's export 0 at Location 0 Index 0 and its export 1 at Location 0 Index 1, and no other colour output.
//!
//! The form comes from the same translator and the same program; only the `Spec`'s colour slots differ
//! (`stagedecode::second_form_spec`), so its bindings, push constants and SGPR data are the stored program's (checked when the form is
//! built: a form whose layout differs is refused, `second_form_layout_differs`). The fragment object is created unlinked next to the
//! stored vertex object (VK_EXT_shader_object), against the stored program's set layouts and push ranges. Nothing compiles on the
//! frame thread: one worker thread translates and creates, the frame only looks the key up (one hash lookup per draw that needs a
//! form; a draw served by the stored form pays nothing).
//!
//! While a form is not ready: a replay (strict, `--run-all`) waits for it, so its pictures are exact; live play holds the draw back and
//! names it `form_pending` until the form is ready, then draws it (play never stalls; the frame lacks that one draw's pixels meanwhile).
//! At most [`BUDGET`] forms a session; the next draw that needs a new one is refused `second_form_budget`, never dropped silently.

use super::issue::allwhy::what_if::translation_seal::{self, Adopted};
use super::issue::seam::GraphicsProgram;
use super::stagedecode::Code;
use crate::gpu::shaders::Translated;
use parking_lot::{Condvar, Mutex};
use rdna::translate::{self, MrtSpec};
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
    /// A rect-list form on a device without the geometry stage (the device's own report).
    pub const RECT_GEOMETRY: &str = "rect_list_geometry_unoffered";
    /// A rect-list draw whose vertex stage is a batched one: its batch varying is not in the parameter mask the geometry stage passes.
    pub const RECT_BATCHED: &str = "rect_list_vs_batched";
    /// A copy form of a layered draw on a device without the geometry capability (the fetch stage reads the `Layer` input; the device's own report).
    pub const COPY_LAYERED: &str = "db_copy_layered_unoffered";
}

/// What a draw's pixel stage keeps so a second form can be made of it: its program and its translation (spec, plan, output).
/// Two reference counts a draw.
#[derive(Clone)]
pub struct FormSource {
    pub code: Arc<Code>,
    pub tr: Arc<Translated>,
}

impl std::fmt::Debug for FormSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FormSource({:#x})", self.code.hash)
    }
}

/// A second form: the stored program's key and what the draw needs different. `classes` holds two bits per colour slot: 0 the stored
/// form's, else the target class plus one (1 float, 2 signed, 3 unsigned) the slot is written as. `dual`: the dual-source form
/// (the slot 0 class is the target's, slot 1 is the second source).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FormKey {
    pub vertex: u64,
    pub pixel: u64,
    pub instance_slot: Option<u8>,
    pub shared: Option<u64>,
    pub rt: Option<u64>,
    pub classes: u16,
    pub dual: bool,
    /// The depth-block kinds (`kind::*`, bits): what else the draw needs of the program's form beside the colour outputs (covdbs2).
    pub kinds: u8,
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
}

/// Sets the `Spec` fields of the depth-block kinds of `key` on a form's spec (the one line `stagedecode::second_form_spec` adds).
pub fn db_kinds(spec: &mut translate::Spec, key: &FormKey) {
    spec.smask_dropped = key.kinds & kind::MASK_DROP != 0;
    spec.mrtz_alpha_color0 = key.kinds & kind::MRTZ_ALPHA_L0 != 0;
    spec.post_depth_coverage = key.kinds & kind::POST_DEPTH_COV != 0;
    if key.kinds & kind::STENCIL_DROP != 0 {
        spec.stencil_dropped = true;
    }
}

impl FormKey {
    /// The class (0 float, 1 signed, 2 unsigned) the key gives slot `n`, None where it keeps the stored form's.
    pub fn class_of(&self, n: usize) -> Option<u8> {
        match self.classes >> (2 * n) & 3 {
            0 => None,
            c => Some(c as u8 - 1),
        }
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
    pub src: &'a FormSource,
    pub base: &'a Arc<GraphicsProgram>,
}

/// What a rect-list draw asks the store for: the program's vertex stage (its translation: the outputs the geometry stage passes on and the module
/// the form's vertex object is made again from), the pixel stage's input locations (`Output::in_mask`: the ones the vertex stage does not write get
/// zeros), and the program (the stored one, or its pixel second form) whose vertex object the form replaces and whose geometry slot it fills.
pub struct RectRequest<'a> {
    pub vertex: &'a FormSource,
    pub ps_in_mask: u32,
    pub base: &'a Arc<GraphicsProgram>,
}

/// The identity of a rect form: the raw handles of the program's vertex object and pixel object (0 for none). The geometry stage is a function of
/// the vertex translation and the pixel input mask, and both are fixed by the objects.
pub type RectKey = (u64, u64);

impl RectRequest<'_> {
    pub fn key(&self) -> RectKey {
        use ash::vk::Handle;
        (self.base.vertex.as_raw(), self.base.pixel.map_or(0, |p| p.as_raw()))
    }
}

/// What a depth or stencil copy draw asks the store for (`FormService::lookup_copy`): the program's vertex stage (its translation: the module the form's vertex
/// object is made again from, as for a rect form), whether the draw is a rect list (the form adds the rect geometry stage), the pixel kernel of the copy
/// (`rdna::kernels::plane_copy`: the plane, multisampled, arrayed, float-exact), and the program whose set layouts and push ranges the form is made against.
pub struct CopyRequest<'a> {
    pub vertex: &'a FormSource,
    pub rect: bool,
    pub kernel: rdna::kernels::plane_copy::CopyKernel,
    pub base: &'a Arc<GraphicsProgram>,
}

/// The identity of a copy form: the raw handles of the program's vertex object and pixel object (the program's set layouts are a function of the pair; 0 for
/// none), whether it is a rect form, and the kernel.
pub type CopyKey = (u64, u64, bool, rdna::kernels::plane_copy::CopyKernel);

impl CopyRequest<'_> {
    pub fn key(&self) -> CopyKey {
        use ash::vk::Handle;
        (self.base.vertex.as_raw(), self.base.pixel.map_or(0, |p| p.as_raw()), self.rect, self.kernel)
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

#[derive(Clone)]
enum State {
    Pending,
    Ready(Arc<GraphicsProgram>),
    Refused(&'static str),
}

/// How a form is made from a request (the service's worker calls it). The Vulkan one is [`build`]; a test passes its own.
pub type Builder = dyn Fn(&FormKey, &FormSource, &Arc<GraphicsProgram>) -> Result<Arc<GraphicsProgram>, &'static str> + Send + Sync;

struct Job {
    key: FormKey,
    src: FormSource,
    base: Arc<GraphicsProgram>,
}

/// A rect form to build (`FormService::lookup_rect`).
struct RectJob {
    key: RectKey,
    vertex: FormSource,
    ps_in_mask: u32,
    base: Arc<GraphicsProgram>,
}

/// A copy form to build (`FormService::lookup_copy`).
struct CopyJob {
    key: CopyKey,
    vertex: FormSource,
    base: Arc<GraphicsProgram>,
}

/// What the worker is asked to build.
enum Work {
    Pixel(Job),
    Rect(RectJob),
    Copy(CopyJob),
}

/// How a copy form is made from a request (the worker calls it). The Vulkan one is `forms_copy::build_copy`; a test passes its own.
pub type CopyBuilder = dyn Fn(&FormSource, bool, rdna::kernels::plane_copy::CopyKernel, &Arc<GraphicsProgram>) -> Result<Arc<GraphicsProgram>, &'static str> + Send + Sync;

/// How a rect form is made from a request (the worker calls it). The Vulkan one is [`build_rect`]; a test passes its own.
pub type RectBuilder = dyn Fn(&FormSource, u32, &Arc<GraphicsProgram>) -> Result<Arc<GraphicsProgram>, &'static str> + Send + Sync;

struct Shared {
    forms: Mutex<HashMap<FormKey, State>>,
    done: Condvar,
    /// The rect forms (`lookup_rect`), with their own lock and wake-up.
    rects: Mutex<HashMap<RectKey, State>>,
    rect_done: Condvar,
    /// The copy forms (`lookup_copy`), with their own lock and wake-up.
    copies: Mutex<HashMap<CopyKey, State>>,
    copy_done: Condvar,
    /// A replay waits for a form; live play does not.
    waits: AtomicBool,
    built: AtomicU64,
    refused: AtomicU64,
    held: AtomicU64,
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
        Self::with_builders(builder, Arc::new(|_, _, _| Err(refusal::NO_SOURCE)), waits)
    }

    /// A service whose pixel forms are made by `builder` and whose rect forms are made by `rect_builder`.
    pub fn with_builders(builder: Arc<Builder>, rect_builder: Arc<RectBuilder>, waits: bool) -> FormService {
        Self::with_all_builders(builder, rect_builder, Arc::new(|_, _, _, _| Err(refusal::NO_SOURCE)), waits)
    }

    /// A service whose pixel forms are made by `builder`, its rect forms by `rect_builder` and its copy forms by `copy_builder`.
    pub fn with_all_builders(builder: Arc<Builder>, rect_builder: Arc<RectBuilder>, copy_builder: Arc<CopyBuilder>, waits: bool) -> FormService {
        let shared = Arc::new(Shared {
            forms: Mutex::new(HashMap::new()), done: Condvar::new(), rects: Mutex::new(HashMap::new()), rect_done: Condvar::new(),
            copies: Mutex::new(HashMap::new()), copy_done: Condvar::new(),
            waits: AtomicBool::new(waits), built: AtomicU64::new(0), refused: AtomicU64::new(0), held: AtomicU64::new(0),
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
                        Work::Pixel(job) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| builder(&job.key, &job.src, &job.base))).unwrap_or(Err(refusal::PANICKED)),
                        Work::Rect(job) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| rect_builder(&job.vertex, job.ps_in_mask, &job.base))).unwrap_or(Err(refusal::PANICKED)),
                        Work::Copy(job) => std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| copy_builder(&job.vertex, job.key.2, job.key.3, &job.base))).unwrap_or(Err(refusal::PANICKED)),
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
        Self::with_all_builders(Arc::new(build), Arc::new(build_rect), Arc::new(super::forms_copy::build_copy), waits)
    }

    /// Whether a draw waits for its form (a replay) or is held back (live play).
    pub fn set_waits(&self, waits: bool) {
        self.shared.waits.store(waits, Ordering::Relaxed);
    }

    /// Find the specialization request of the exact fragment object the draw
    /// adopted, when WhatIf builds its private marker variant.
    pub(super) fn replay_form_key(&self, shader: ash::vk::ShaderEXT) -> Option<FormKey> {
        self.shared.forms.lock().iter().find_map(|(key, state)| match state {
            State::Ready(program) if program.pixel == Some(shader) => Some(*key),
            _ => None,
        })
    }

    /// The form of `req`: ready, being built (live play), or refused. The first request of a key starts its build; a replay
    /// waits for it. One hash lookup once the form is known.
    pub fn lookup(&self, req: &FormRequest<'_>) -> Form {
        let waits = self.shared.waits.load(Ordering::Relaxed);
        let mut forms = self.shared.forms.lock();
        if !forms.contains_key(&req.key) {
            if forms.len() + self.shared.rects.lock().len() + self.shared.copies.lock().len() >= BUDGET {
                self.shared.refused.fetch_add(1, Ordering::Relaxed);
                return Form::Refused(refusal::BUDGET);
            }
            forms.insert(req.key, State::Pending);
            let job = Work::Pixel(Job { key: req.key, src: req.src.clone(), base: Arc::clone(req.base) });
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
                Some(State::Pending) | None if waits => self.shared.done.wait(&mut forms),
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
        let waits = self.shared.waits.load(Ordering::Relaxed);
        let key = req.key();
        let pixel_forms = self.shared.forms.lock().len() + self.shared.copies.lock().len();
        let mut rects = self.shared.rects.lock();
        if !rects.contains_key(&key) {
            if pixel_forms + rects.len() >= BUDGET {
                self.shared.refused.fetch_add(1, Ordering::Relaxed);
                return Form::Refused(refusal::BUDGET);
            }
            rects.insert(key, State::Pending);
            let job = Work::Rect(RectJob { key, vertex: req.vertex.clone(), ps_in_mask: req.ps_in_mask, base: Arc::clone(req.base) });
            let sent = self.tx.lock().as_ref().is_some_and(|tx| tx.send(job).is_ok());
            if !sent {
                rects.insert(key, State::Refused(refusal::CREATE));
            }
        }
        loop {
            match rects.get(&key) {
                Some(State::Ready(p)) => return Form::Ready(Arc::clone(p)),
                Some(State::Refused(name)) => return Form::Refused(name),
                Some(State::Pending) | None if waits => self.shared.rect_done.wait(&mut rects),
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
        let waits = self.shared.waits.load(Ordering::Relaxed);
        let key = req.key();
        let others = self.shared.forms.lock().len() + self.shared.rects.lock().len();
        let mut copies = self.shared.copies.lock();
        if !copies.contains_key(&key) {
            if others + copies.len() >= BUDGET {
                self.shared.refused.fetch_add(1, Ordering::Relaxed);
                return Form::Refused(refusal::BUDGET);
            }
            copies.insert(key, State::Pending);
            let job = Work::Copy(CopyJob { key, vertex: req.vertex.clone(), base: Arc::clone(req.base) });
            let sent = self.tx.lock().as_ref().is_some_and(|tx| tx.send(job).is_ok());
            if !sent {
                copies.insert(key, State::Refused(refusal::CREATE));
            }
        }
        loop {
            match copies.get(&key) {
                Some(State::Ready(p)) => return Form::Ready(Arc::clone(p)),
                Some(State::Refused(name)) => return Form::Refused(name),
                Some(State::Pending) | None if waits => self.shared.copy_done.wait(&mut copies),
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
            for (_, state) in forms {
                if let State::Ready(p) = state {
                    if let Some(shader) = p.pixel {
                        unsafe { d.destroy_form(shader) };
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
            // layout is the session's one, `forms_copy::plane_set_layout`).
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
        }
    }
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

/// The Vulkan rect builder: the geometry stage that completes each rectangle (`rdna::translate::gs::rect_list_gs`: v3 = v1 + v2 - v0 for the
/// position, every parameter the vertex stage writes and its clip distances; the pixel inputs the vertex stage does not write get zeros), and the
/// stored program's vertex module made again as a vertex object that may be followed by the geometry stage. The program returned is the one it was
/// made from with those two objects in place; its pixel object is the same one. Logs `form_ready rect` with the create time (once per key, on the
/// worker). Cost on the device: one geometry invocation per rectangle that emits four vertices.
pub fn build_rect(vs: &FormSource, ps_in_mask: u32, base: &Arc<GraphicsProgram>) -> Result<Arc<GraphicsProgram>, &'static str> {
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
    let geometry = translate::gs::rect_list_gs(out.param_mask, out.param_mask | ps_in_mask, vs.tr.spec.clip_planes);
    crate::gpu::spirv_code::float_check(&geometry)?;
    let geometry_words = crate::gpu::spirv_code::module_code_for_objects(&geometry);
    if let Some(missing) = crate::gpu::offer::shader_current().and_then(|offer| offer.module_missing(&geometry_words)) {
        return Err(missing.detail());
    }
    let vertex_words = crate::gpu::spirv_code::module_code_for_objects(&out.spirv);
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

fn build_with(
    key: &FormKey, src: &FormSource, base: &Arc<GraphicsProgram>,
    translate: impl FnOnce(&FormKey, &FormSource) -> Result<(translate::Spec, translate::Output), &'static str>,
) -> Result<Arc<GraphicsProgram>, &'static str> {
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
    p.form = Some(map);
    let p = Arc::new(p);
    eprintln!("form_ready pixel={:#x} classes={:#06x} dual={} translate_ms={:.2} create_ms={:.2}", key.pixel, key.classes, key.dual, translate_us as f64 / 1000.0, create_us as f64 / 1000.0);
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
    let spec = super::stagedecode::second_form_spec(&src.tr.spec, &src.code.insts, key)?;
    let out = lower(&spec).map_err(|_| refusal::TRANSLATE)?;
    if out.warnings != src.tr.out.warnings {
        return Err(refusal::TRANSLATE);
    }
    if format!("{:?}", out.bindings) != format!("{:?}", src.tr.out.bindings) || out.sgpr_pc != src.tr.out.sgpr_pc || out.mrt_mask != src.tr.out.mrt_mask {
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
                let fk = FormKey { vertex: key.vertex, pixel: p.code_hash, instance_slot: key.instance_slot, shared: key.key, rt: key.rt.and_then(Result::ok), classes: typed, dual: true, kinds: 0 };
                match store.second_form(&FormRequest { key: fk, src, base }) {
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
        FormKey { vertex: 1, pixel: n, instance_slot: None, shared: None, rt: None, classes: FormKey::pack([(0, 1)]), dual: false, kinds: 0 }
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
        FormSource { code: Arc::new(Code { hash: 7, writes_memory: translate::writes_memory(&insts), words, insts, mrtz_alpha: false, export_no_write: false }), tr }
    }

    fn source() -> FormSource {
        exporting([MrtSpec::default(); 8])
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
        let req = |n| FormRequest { key: key(n), src: &src, base: &base };
        assert!(matches!(svc.lookup(&req(1)), Form::Pending));
        assert!(matches!(svc.lookup(&req(1)), Form::Pending));
        *gate.0.lock() = true;
        gate.1.notify_all();
        // A replay waits for the form.
        svc.set_waits(true);
        let Form::Ready(p) = svc.lookup(&req(1)) else { panic!("ready") };
        assert_eq!(p.pixel, Some(vk::ShaderEXT::from_raw(99)));
        assert!(matches!(svc.lookup(&req(1)), Form::Ready(_)));
        assert_eq!(built.load(Ordering::SeqCst), 1);
        // Another key builds another.
        assert!(matches!(svc.lookup(&req(2)), Form::Ready(_)));
        assert_eq!(built.load(Ordering::SeqCst), 2);
        let (made, refused, held) = svc.counts();
        assert_eq!((made, refused, held), (2, 0, 2));
    }

    /// A refused form stays refused by its name, and past the budget a new key is refused `second_form_budget`.
    #[test]
    fn a_refusal_is_kept_and_the_budget_ends_at_1000() {
        let builder: Arc<Builder> = Arc::new(|k, _s, base| if k.pixel == 5 { Err(refusal::TRANSLATE) } else { Ok(Arc::clone(base)) });
        let svc = FormService::with_builder(builder, true);
        let (src, base) = (source(), base());
        let req = |n| FormRequest { key: key(n), src: &src, base: &base };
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
        let fu = MrtSpec { export_format: 1, class: translate::MRT_FLOAT_UINT };
        let typed = MrtSpec { export_format: 4, class: 0 };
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
        ints[1] = MrtSpec { export_format: 7, class: 2 };
        assert_eq!(translate_form(&dual, &exporting(ints)).err(), Some(super::super::drawstate::refusal::BLEND_DUAL_NO_SECOND_EXPORT));
    }

    fn copy_kernel(plane: rdna::kernels::plane_copy::Plane, ms: bool, arrayed: bool, float32_exact: bool) -> rdna::kernels::plane_copy::CopyKernel {
        rdna::kernels::plane_copy::CopyKernel { plane, ms, arrayed, float32_exact }
    }

    /// The copy form of one program is one form per kernel and per rect or plain vertex form: sixteen kernels and both, each built once and kept.
    #[test]
    fn covdbs4_copy_key_per_kernel_and_rect() {
        let built = Arc::new(AtomicUsize::new(0));
        let b = Arc::clone(&built);
        let copy: Arc<CopyBuilder> = Arc::new(move |_vs, rect, kernel, base| {
            b.fetch_add(1, Ordering::SeqCst);
            let mut p = (**base).clone();
            p.pixel = Some(vk::ShaderEXT::from_raw(500 + u64::from(rect) + 2 * kernel.ms as u64 + 4 * kernel.arrayed as u64 + 8 * kernel.float32_exact as u64));
            Ok(Arc::new(p))
        });
        let svc = FormService::with_all_builders(Arc::new(|_, _, base| Ok(Arc::clone(base))), Arc::new(|_, _, base| Ok(Arc::clone(base))), copy, true);
        let (src, base) = (source(), base());
        let mut seen = std::collections::HashSet::new();
        for kernel in rdna::kernels::plane_copy::CopyKernel::all() {
            for rect in [false, true] {
                let req = CopyRequest { vertex: &src, rect, kernel, base: &base };
                assert!(seen.insert(req.key()), "{kernel:?} rect {rect}: one key per kernel and rect");
                let Form::Ready(p) = svc.lookup_copy(&req) else { panic!("ready") };
                assert!(p.pixel.is_some());
            }
        }
        assert_eq!(seen.len(), 32);
        assert_eq!(built.load(Ordering::SeqCst), 32);
        // Asked again, nothing is built; a rect form and a pixel form of the same program are keys of their own.
        let req = CopyRequest { vertex: &src, rect: true, kernel: copy_kernel(rdna::kernels::plane_copy::Plane::Depth, false, false, true), base: &base };
        assert!(matches!(svc.lookup_copy(&req), Form::Ready(_)));
        assert_eq!(built.load(Ordering::SeqCst), 32);
        let (made, refused, held) = svc.counts();
        assert_eq!((made, refused, held), (32, 0, 0));
    }

    /// The pixel, rect and copy forms are counted together against the session's budget of 1000, a refusal of a copy is kept by its name, and a copy form
    /// built before the budget ends still answers. A live draw (no waiting) is held while the copy is built, as for the other forms.
    #[test]
    fn covdbs4_copy_forms_share_the_budget() {
        let copy: Arc<CopyBuilder> = Arc::new(|_vs, _rect, kernel, base| if kernel.ms { Err(refusal::COPY_LAYERED) } else { Ok(Arc::clone(base)) });
        let svc = FormService::with_all_builders(Arc::new(|_, _, base| Ok(Arc::clone(base))), Arc::new(|_, _, base| Ok(Arc::clone(base))), copy, true);
        let (src, base) = (source(), base());
        let depth = copy_kernel(rdna::kernels::plane_copy::Plane::Depth, false, false, true);
        let stencil = copy_kernel(rdna::kernels::plane_copy::Plane::Stencil, false, false, true);
        let ms = copy_kernel(rdna::kernels::plane_copy::Plane::Depth, true, false, true);
        let req = |kernel, rect| CopyRequest { vertex: &src, rect, kernel, base: &base };
        assert!(matches!(svc.lookup_copy(&req(ms, false)), Form::Refused(refusal::COPY_LAYERED)));
        assert!(matches!(svc.lookup_copy(&req(ms, false)), Form::Refused(refusal::COPY_LAYERED)));
        // 998 pixel forms and the refused copy make 999; the built copy is the thousandth.
        for n in 100..100 + 998u64 {
            let r = FormRequest { key: key(n), src: &src, base: &base };
            assert!(matches!(svc.lookup(&r), Form::Ready(_)), "{n}");
        }
        assert!(matches!(svc.lookup_copy(&req(depth, false)), Form::Ready(_)));
        // The thousandth form is refused whatever its kind.
        assert!(matches!(svc.lookup_copy(&req(stencil, false)), Form::Refused(refusal::BUDGET)));
        assert!(matches!(svc.lookup(&FormRequest { key: key(9999), src: &src, base: &base }), Form::Refused(refusal::BUDGET)));
        assert!(matches!(svc.lookup_rect(&RectRequest { vertex: &src, ps_in_mask: 0, base: &base }), Form::Refused(refusal::BUDGET)));
        // A form already built still answers.
        assert!(matches!(svc.lookup_copy(&req(depth, false)), Form::Ready(_)));
        assert!(matches!(svc.lookup_copy(&req(ms, false)), Form::Refused(refusal::COPY_LAYERED)));
        // A live draw is held while a copy is built.
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let g = Arc::clone(&gate);
        let slow: Arc<CopyBuilder> = Arc::new(move |_vs, _rect, _kernel, base| {
            let mut open = g.0.lock();
            while !*open {
                g.1.wait(&mut open);
            }
            Ok(Arc::clone(base))
        });
        let live = FormService::with_all_builders(Arc::new(|_, _, base| Ok(Arc::clone(base))), Arc::new(|_, _, base| Ok(Arc::clone(base))), slow, false);
        assert!(matches!(live.lookup_copy(&req(depth, false)), Form::Pending));
        *gate.0.lock() = true;
        gate.1.notify_all();
        live.set_waits(true);
        assert!(matches!(live.lookup_copy(&req(depth, false)), Form::Ready(_)));
    }

}
