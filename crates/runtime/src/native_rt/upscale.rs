//! Native's upscalers on the executor's side (docs/NATIVE-UPSCALERS.md "The build"): the title's
//! post chain found by its programs' code addresses (`shadow::POST_PROGS`), the images its TAA
//! reads and writes found by the record's handles, and the upscaler's evaluation recorded after the
//! title's TAA (`::native::upscale`).

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The post chain's programs' hashes as the shadow first made them (0: not met yet), in
/// `shadow::POST_PROGS`' order: the TAA, the scene's composite, the output pass.
pub static POST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Names for the log, in `POST`'s order.
pub const POST_NAMES: [&str; 3] = ["TAA", "scene's composite", "output pass"];

/// The shadow made program `hash` for the post chain's program `i`.
pub fn note_post(i: usize, hash: u64) {
    if let Some(p) = POST.get(i) {
        p.store(hash, Relaxed);
    }
}

/// Which of the post chain's programs `hash` is.
pub fn post_index(hash: u64) -> Option<usize> {
    if hash == 0 {
        return None;
    }
    POST.iter().position(|p| p.load(Relaxed) == hash)
}

/// The post chain's programs' dispatches logged (`Front::post_seen`): how many times, and the
/// images' signature last logged.
pub static POST_SEEN: std::sync::Mutex<[(u32, u64); 3]> = std::sync::Mutex::new([(0, 0); 3]);

/// Whether `Front::post_seen` still logs program `i`'s dispatches.
pub fn post_logging(i: usize) -> bool {
    POST_SEEN.lock().map(|s| s.get(i).is_some_and(|e| e.0 < 6)).unwrap_or(false)
}

use ::native::exec::{Exec, ImageDesc, NImage};
use ::native::upscale::fsr::Fsr;
use ::native::upscale::kernels::{MERGE_PC_DWORDS, Merge};
use ::native::upscale::{Eval, Img};
use ash::vk;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

/// The upscaler native renders with: `native set fsr 0|1` while a test sets it, else the PC
/// menu's Anti-Aliasing choice (or `DS_UPSCALER`: `gpu::upscale::choice`) where native has that
/// upscaler (NATIVE-UPSCALERS.md "The build"); else none, the title's TAA.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Choice {
    Off,
    Fsr,
}

pub fn choice() -> Choice {
    match AB_FSR.load(Relaxed) {
        0 => Choice::Off,
        1 => Choice::Fsr,
        _ => match crate::gpu::upscale::choice() {
            crate::gpu::upscale::Kind::Fsr => Choice::Fsr,
            _ => Choice::Off,
        },
    }
}

/// The upscalers' texture bias on the title's surface textures (`Reg::samplers_follow`), in
/// 1/16 steps: their guides' log2 of the render size over the output's, less one for FSR and
/// DLSS (XeSS's without), so that surfaces keep the detail the output shows; 0 with the title's
/// own TAA (its own biases at every size).
pub fn mip_bias16() -> i32 {
    if !active() {
        return 0;
    }
    let r = crate::dispmode::render_size();
    let o = crate::dispmode::upscale_output().filter(|o| o.0 >= r.0 && o.1 >= r.1).unwrap_or(r);
    if r.1 == 0 || o.1 == 0 {
        return 0;
    }
    let less = match choice() {
        Choice::Fsr => 1.0,
        Choice::Off => return 0,
    };
    (((r.1 as f32 / o.1 as f32).log2() - less) * 16.0).round() as i32
}

/// `native set fsr 0|1` (live, for A/Bs and the bursts): FSR off or on while the game runs (2,
/// the boot's value: the settings').
pub static AB_FSR: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(2);

/// The exposure FSR is given (`native set fsrexpo 0|1`): 1 the title's (its TAA's), 0 FSR's own
/// estimate.
pub static AB_FSR_EXPO: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(1);

/// The camera's jitter while FSR runs (`native set fsrphase <n>`): 0 the title's own (eight
/// phases, its scale `0.5 / render size`), 1 FSR's phase count (8 x the ratio squared) at twice
/// the title's scale, 2 FSR's phase count at the title's scale.
pub static AB_FSR_PHASE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(1);

/// At each flip: the camera's jitter for the upscaler that runs (`crate::jitter`), the title's
/// own otherwise. (A view jittered before a change is told to the upscaler as it was made.)
pub fn jitter_follow() {
    let mode = AB_FSR_PHASE.load(Relaxed);
    let want = if active() && mode != 0 {
        let r = crate::dispmode::render_size();
        let o = crate::dispmode::upscale_output().filter(|&(w, h)| w >= r.0 && h >= r.1).unwrap_or(r);
        // (FSR's own count: 8 x (output / render) squared, its width's ratio, cut to an integer.)
        let ratio = o.0 as f32 / r.0.max(1) as f32;
        let phases = ((8.0 * ratio * ratio) as u32).max(8);
        Some((phases, if mode == 1 { 2.0 } else { 1.0 }))
    } else {
        None
    };
    crate::jitter::set_upscaler_jitter(want);
}

/// Test (`native set fsrjit <n>`): the factor on the jitter handed to the upscaler, 0 as made
/// (x1), 1 x2, 2 x0.5, 3 x-1 (the factor that holds FSR's picture still on a still camera tells
/// the title's jitter's units).
pub static AB_FSR_JIT: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The chosen upscaler could not run (said once; the title's TAA then, and the display mode's
/// sizes the title's again).
static FAILED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether native runs an upscaler in the TAA's place (`gpu::upscale::active` while native
/// renders: the display mode then renders below the screen by the Upscaling mode and the
/// upscaler writes the screen's size, `dispmode::upscale_output`).
pub fn active() -> bool {
    choice() != Choice::Off && !FAILED.load(Relaxed)
}

/// What the TAA's upscaler left for this frame's composite (stage B, the output above the render
/// size): the TAA output's guest base, the render and output sizes, the upscaled image's sampled
/// heap index (`Front::upscale_composite`).
#[derive(Clone, Copy, Debug)]
pub struct Plan {
    pub flip: u64,
    pub taa_base: u64,
    pub r: (u32, u32),
    pub o: (u32, u32),
    pub up_index: u32,
}

pub static PLAN: Mutex<Option<Plan>> = Mutex::new(None);

/// What the composite drawn again left for the output pass: the title's composite target's guest
/// base, the sizes, our composite's sampled heap index (`Front::upscale_output_pass`).
#[derive(Clone, Copy, Debug)]
pub struct Done {
    pub flip: u64,
    pub comp_base: u64,
    pub r: (u32, u32),
    pub o: (u32, u32),
    pub index: u32,
}

pub static DONE: Mutex<Option<Done>> = Mutex::new(None);

/// The title's TAA's plan resources (main's pass map, NATIVE-UPSCALERS.md: colour, depth, motion
/// vectors, output, constants); `DS_NATIVE_TAA_RES=<c>,<d>,<m>,<o>,<k>` for a test of another
/// reading.
pub fn taa_res() -> [usize; 5] {
    static R: OnceLock<[usize; 5]> = OnceLock::new();
    *R.get_or_init(|| {
        let v: Vec<usize> = std::env::var("DS_NATIVE_TAA_RES").ok().map(|s| s.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or_default();
        if v.len() == 5 { [v[0], v[1], v[2], v[3], v[4]] } else { [1, 2, 4, 9, 0] }
    })
}

/// Flips a smaller TAA than the scene's last one is left to the title (the equipment menu's
/// character preview runs its own TAA at 640x360 in turn with the scene's); after them any size
/// is the scene's.
const VIEW_HOLD: u64 = 120;

/// The upscalers' state on the executor (one executor thread; a static so that the executor's
/// state needs no field for a choice most runs leave off).
pub struct Up {
    fsr: Option<Arc<Mutex<Fsr>>>,
    /// Why the chosen upscaler is not used (said once; then the title's TAA alone).
    failed: Option<String>,
    merge: Option<Merge>,
    /// The upscaler's output and its storage view (own), at the output size.
    out: Option<(NImage, vk::ImageView)>,
    last: Option<Instant>,
    /// The flip of the last evaluation and the TAA's inputs then (a change or a gap: a new
    /// history; its output swaps with its history every frame, so it is left out).
    last_flip: u64,
    seen: [vk::Image; 3],
    pub evals: u64,
    /// The output image's sampled view and its heap index (stage B: the composite reads it).
    out_index: Option<(vk::ImageView, u32)>,
    /// The render and output sizes of the last evaluation (a change: a new history) and of the
    /// last logged.
    last_size: ((u32, u32), (u32, u32)),
    last_logged: ((u32, u32), (u32, u32)),
    /// The camera of the last evaluation (a cut against it: a new history).
    last_cam: Option<crate::jitter::Cam>,
    /// Cuts seen (said at powers of two).
    cuts: u64,
    /// The scene's TAA: its size and the flip it last ran (`scene_view`).
    view: (u32, u32, u64),
    /// Stage B's composite at the output size: the image, its view, its sampled heap index.
    pub comp: Option<(NImage, vk::ImageView, u32, vk::ImageView)>,
    /// Stage B's depth-of-field tiles at the output size / 16: the image, its sampled view, its
    /// sampled and storage heap indices (the composite may read them either way).
    pub tiles: Option<(NImage, vk::ImageView, u32, Option<(vk::ImageView, u32)>)>,
    /// The exposure the upscaler is given: a 1x1 R32 image the title's exposure (its TAA's
    /// constants' first float) is copied into before each evaluation.
    expo: Option<(NImage, vk::ImageView)>,
}

pub static UP: Mutex<Option<Up>> = Mutex::new(None);

/// The evaluations that failed on the recording side (said there, the first few).
static RECORD_FAILS: AtomicU64 = AtomicU64::new(0);

/// The TAA's images and constants as its record names them (`Front::upscale_taa`).
pub struct TaaInputs {
    pub color: (crate::gpu::images::ImageKey, Img),
    pub depth: (crate::gpu::images::ImageKey, Img),
    pub motion: (crate::gpu::images::ImageKey, Img),
    pub output: (crate::gpu::images::ImageKey, Img),
    /// A storage view of the TAA output made for this evaluation (retired after it).
    pub output_view: vk::ImageView,
    /// The exposure's device address (0: none found).
    pub exposure: u64,
}

pub fn img_of(n: &NImage) -> Img {
    Img { image: n.image, view: vk::ImageView::null(), format: n.desc.format, width: n.desc.width, height: n.desc.height, levels: n.desc.levels }
}

fn lib_dir() -> std::path::PathBuf {
    match std::env::var_os("DS_UPSCALER_DIR") {
        Some(d) => d.into(),
        None => crate::paths().upscalers(),
    }
}

impl Up {
    fn new() -> Up {
        Up { fsr: None, failed: None, merge: None, out: None, last: None, last_flip: 0, seen: [vk::Image::null(); 3], evals: 0, out_index: None, last_size: ((0, 0), (0, 0)), last_logged: ((0, 0), (0, 0)), view: (0, 0, 0), comp: None, tiles: None, last_cam: None, cuts: 0, expo: None }
    }

    /// The chosen upscaler cannot run: said once, the title's TAA from now on.
    fn fail(&mut self, e: String) {
        crate::warn!("native upscaler: {e}: the title's TAA alone");
        FAILED.store(true, Relaxed);
        self.failed = Some(e);
    }

    /// Whether the title's TAA at `w`x`h` in flip `flip` is the scene's: the size the display mode
    /// renders at, the scene's last or a larger one, or any once the scene's has not run for
    /// `VIEW_HOLD` flips.
    fn scene_view(&mut self, w: u32, h: u32, flip: u64) -> bool {
        let (vw, vh, at) = self.view;
        let scene = (w, h) == (vw, vh) || (w, h) == crate::dispmode::render_size() || u64::from(w) * u64::from(h) > u64::from(vw) * u64::from(vh) || flip > at + VIEW_HOLD;
        if scene {
            if (w, h) != (vw, vh) && vw != 0 {
                crate::info!("native upscaler: the scene's view is {w}x{h} now (it was {vw}x{vh}, last at flip {at})");
            }
            self.view = (w, h, flip);
        }
        scene
    }

    /// FSR and the merge, made at their first use.
    fn ready(&mut self, ex: &mut Exec) -> Result<(), String> {
        if let Some(e) = &self.failed {
            return Err(e.clone());
        }
        if self.fsr.is_none() {
            let g = &ex.gpu;
            match Fsr::load(&lib_dir(), &g.instance, g.device.handle(), g.pdev) {
                Ok(f) => {
                    crate::info!("native upscaler: FSR's loader from {} (signed by {})", lib_dir().display(), f.signer);
                    self.fsr = Some(Arc::new(Mutex::new(f)));
                }
                Err(e) => {
                    let e = format!("FSR could not be started: {e}");
                    self.fail(e.clone());
                    return Err(e);
                }
            }
        }
        if self.merge.is_none() {
            let device = ex.gpu.device.clone();
            let gpu = &ex.gpu;
            match Merge::new(&device, |spirv, layout| gpu.compute_pipeline(spirv, layout).map(|(p, _)| p)) {
                Ok(m) => self.merge = Some(m),
                Err(e) => {
                    let e = format!("the upscalers' merge kernel could not be made: {e}");
                    self.fail(e.clone());
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    /// The output image at `size` (`format`), made again when the size changes (the old one
    /// retired with its views; its heap index is not given again).
    /// The exposure's image (made once).
    fn expo_img(&mut self, ex: &mut Exec) -> Result<Img, String> {
        if let Some((n, _)) = &self.expo {
            return Ok(img_of(n));
        }
        let d = ImageDesc { format: vk::Format::R32_SFLOAT, width: 1, height: 1, layers: 1, levels: 1, ty3d: false, cube: false };
        let n = ex.make_image(&d)?;
        let v = match ex.image_view(&n, vk::ImageViewType::TYPE_2D, d.format, vk::ComponentMapping::default(), 0, 1, 0, 1, false) {
            Ok(v) => v,
            Err(e) => {
                ex.retire_image(n, Vec::new());
                return Err(e);
            }
        };
        let img = img_of(&n);
        self.expo = Some((n, v));
        Ok(img)
    }

    fn out_for(&mut self, ex: &mut Exec, size: (u32, u32)) -> Result<(Img, vk::ImageView), String> {
        if let Some((n, v)) = &self.out
            && (n.desc.width, n.desc.height) == size
        {
            return Ok((img_of(n), *v));
        }
        if let Some((n, v)) = self.out.take() {
            self.forget_view(ex, v);
            let mut views = vec![v];
            views.extend(self.out_index.take().map(|(sv, _)| sv));
            ex.retire_image(n, views);
        }
        let d = ImageDesc { format: vk::Format::R16G16B16A16_SFLOAT, width: size.0, height: size.1, layers: 1, levels: 1, ty3d: false, cube: false };
        let n = ex.make_image(&d)?;
        if !n.storage {
            ex.retire_image(n, Vec::new());
            return Err("the upscaler's output image cannot be a storage image".into());
        }
        let v = match ex.image_view(&n, vk::ImageViewType::TYPE_2D, d.format, vk::ComponentMapping::default(), 0, 1, 0, 1, true) {
            Ok(v) => v,
            Err(e) => {
                ex.retire_image(n, Vec::new());
                return Err(e);
            }
        };
        crate::info!("native upscaler: its output image made at {}x{}", size.0, size.1);
        let img = img_of(&n);
        self.out = Some((n, v));
        Ok((img, v))
    }

    /// The output image's sampled view in an own heap index (stage B), made once per image.
    fn out_sampled(&mut self, ex: &mut Exec, img: &mut super::images::Reg) -> Result<u32, String> {
        if let Some((_, i)) = self.out_index {
            return Ok(i);
        }
        let Some((n, _)) = self.out.as_ref() else { return Err("no output image".into()) };
        let v = ex.image_view(n, vk::ImageViewType::TYPE_2D, n.desc.format, vk::ComponentMapping::default(), 0, 1, 0, 1, false)?;
        let Some(i) = img.own_index(false, rdna::translate::NumClass::Float) else {
            ex.retire_views(vec![v]);
            return Err("no heap index left for the upscaler's output".into());
        };
        ex.heap_put_ordered(rdna::translate::native::HEAP_SAMPLED, i, v, vk::Sampler::null());
        self.out_index = Some((v, i));
        Ok(i)
    }

    /// The merge's sets that use `view` freed once the GPU is done with them.
    fn forget_view(&mut self, ex: &mut Exec, view: vk::ImageView) {
        if let Some(m) = self.merge.as_mut() {
            let sets = m.forget(view);
            if !sets.is_empty() {
                let (device, pool) = (ex.gpu.device.clone(), m.pool());
                ex.retire_fn(Box::new(move || Merge::free_sets(&device, pool, &sets)));
            }
        }
    }
}

/// After the title's TAA dispatch at flip `flip`: the chosen upscaler's evaluation of the TAA's
/// inputs into its own image, then the merge of its colour (times the exposure) with the TAA
/// output's alpha, recorded as one hook among the executor's commands. At the render size
/// (native anti-aliasing, NATIVE-UPSCALERS.md stage A) the merge writes the TAA output; above it
/// (stage B: the display mode's upscaler output, `dispmode::upscale_output`) the upscaler's own
/// image, which this frame's composite then draws from at that size (`PLAN`,
/// `Front::upscale_composite`).
pub fn after_taa(ex: &mut Exec, img: &mut super::images::Reg, flip: u64, t: &TaaInputs) {
    let taa_view = t.output_view;
    let mut g = UP.lock().unwrap_or_else(|e| e.into_inner());
    let up = g.get_or_insert_with(Up::new);
    let (c, o) = (&t.color.1, &t.output.1);
    let why = if up.ready(ex).is_err() {
        None
    } else if (c.width, c.height) != (o.width, o.height) {
        Some(format!("its colour at {}x{} and its output at {}x{}", c.width, c.height, o.width, o.height))
    } else if !up.scene_view(o.width, o.height, flip) {
        Some(format!("at {}x{} not the scene's view ({:?}; the render size {:?})", o.width, o.height, up.view, crate::dispmode::render_size()))
    } else {
        Some(String::new())
    };
    if why.as_ref().is_none_or(|w| !w.is_empty()) {
        // (Passed over: said the first time and then at powers of two.)
        static N: AtomicU64 = AtomicU64::new(0);
        let n = N.fetch_add(1, Relaxed) + 1;
        if let Some(w) = why.filter(|_| n.is_power_of_two()) {
            crate::info!("native upscaler: the title's TAA at flip {flip} left alone ({n} so far): {w}");
        }
        ex.retire_views(vec![taa_view]);
        return;
    }
    let render = (c.width, c.height);
    // (The output: the display mode's upscaler output above the render size, else the render
    // size itself.)
    let size = crate::dispmode::upscale_output().filter(|&(w, h)| w >= render.0 && h >= render.1 && (w, h) != render).unwrap_or(render);
    let staged = size != render;
    let (out, out_view) = match up.out_for(ex, size) {
        Ok(x) => x,
        Err(e) => {
            up.fail(e);
            ex.retire_views(vec![taa_view]);
            return;
        }
    };
    // (Stage B: the output's sampled view in the heap, where the composite's patched record
    // reads it.)
    let up_index = if staged {
        match up.out_sampled(ex, img) {
            Ok(i) => Some(i),
            Err(e) => {
                up.fail(e);
                ex.retire_views(vec![taa_view]);
                return;
            }
        }
    } else {
        None
    };
    let Some(merge) = up.merge.as_mut() else {
        ex.retire_views(vec![taa_view]);
        return;
    };
    let set = match merge.set_once([out_view, taa_view, if staged { out_view } else { taa_view }]) {
        Ok(s) => s,
        Err(e) => {
            ex.retire_views(vec![taa_view]);
            crate::warn!("native upscaler: {e}");
            return;
        }
    };
    let (pipeline, layout, pool) = (merge.pipeline, merge.layout, merge.pool());
    // (The jitter of the frame whose TAA this is: the title's offset in clip units, its scale
    // half a pixel's width or less, made pixels of the render size; y down.)
    let j = crate::jitter::for_flip(flip);
    let jitter = j.map_or((0.0, 0.0), |j| (j.x * j.scale.0 * render.0 as f32, -j.y * j.scale.1 * render.1 as f32));
    let k = match AB_FSR_JIT.load(std::sync::atomic::Ordering::Relaxed) {
        1 => 2.0,
        2 => 0.5,
        3 => -1.0,
        _ => 1.0,
    };
    let jitter = (jitter.0 * k, jitter.1 * k);
    let now = Instant::now();
    let images = [t.color.1.image, t.depth.1.image, t.motion.1.image];
    // (The view's camera, read once its constants were written whole: the frame before's while
    // it is not yet; a cut, a jump of the camera's place or direction or of its field of view,
    // starts a new history.)
    let cam = j.and_then(|j| j.cam).or(up.last_cam);
    let cut = match (cam, up.last_cam) {
        (Some(c), Some(l)) => {
            let d = ((c.pos[0] - l.pos[0]).powi(2) + (c.pos[1] - l.pos[1]).powi(2) + (c.pos[2] - l.pos[2]).powi(2)).sqrt();
            let dot = c.fwd[0] * l.fwd[0] + c.fwd[1] * l.fwd[1] + c.fwd[2] * l.fwd[2];
            let why = if d > CUT_METRES {
                Some(format!("the camera moved {d:.1} m"))
            } else if dot < CUT_COS {
                Some(format!("the camera turned {:.0} degrees", dot.clamp(-1.0, 1.0).acos().to_degrees()))
            } else if (c.fov_y / l.fov_y - 1.0).abs() > 0.2 {
                Some(format!("the field of view went from {:.1} to {:.1} degrees", l.fov_y.to_degrees(), c.fov_y.to_degrees()))
            } else {
                None
            };
            if let Some(w) = &why {
                up.cuts += 1;
                if up.cuts.is_power_of_two() {
                    crate::info!("native upscaler: a cut at flip {flip} ({} so far): {w}: a new history", up.cuts);
                }
            }
            why.is_some()
        }
        _ => false,
    };
    up.last_cam = cam;
    let reset = up.evals == 0 || cut || up.seen != images || flip > up.last_flip + 2 || up.last_size != (render, size);
    let dt_ms = up.last.map_or(16.7, |l| (now - l).as_secs_f32() * 1000.0);
    up.last = Some(now);
    up.last_flip = flip;
    up.seen = images;
    up.last_size = (render, size);
    // (The title's exposure for the upscaler: copied from its TAA's constants in the mirror into
    // a 1x1 image before the evaluation; without them, the upscaler's own estimate.)
    let expo = if t.exposure != 0 && AB_FSR_EXPO.load(Relaxed) == 1 {
        match up.expo_img(ex) {
            Ok(x) => Some((x, t.exposure - ex.mirror.address, ex.mirror.buffer)),
            Err(e) => {
                static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                if !SAID.swap(true, Relaxed) {
                    crate::warn!("native upscaler: no image for the exposure ({e}): FSR's own estimate");
                }
                None
            }
        }
    } else {
        None
    };
    let eval = Eval {
        exposure: expo.map(|x| x.0),
        color: t.color.1,
        depth: t.depth.1,
        motion: t.motion.1,
        output: out,
        render,
        jitter,
        // (The title's vectors: a screen fraction, current minus previous; FSR's: pixels of the
        // render size, from the current place to the previous.)
        mv_scale: (-(render.0 as f32), -(render.1 as f32)),
        reset,
        dt_ms,
        near: cam.map_or(0.1, |c| c.near),
        far: cam.map_or(3000.0, |c| c.far),
        fov_y: cam.map_or(0.75, |c| c.fov_y),
    };
    if up.evals == 0 || reset && up.last_logged != (render, size) {
        up.last_logged = (render, size);
        crate::info!(
            "native upscaler: FSR {} at {}x{} from {}x{} after the title's TAA: colour {:?}, depth {:?}, motion {:?}, output {:?}; jitter {:?} (title {:?}, {} phases); exposure at {:#x}; camera {}",
            if staged { "upscaling" } else { "native anti-aliasing" },
            size.0, size.1, render.0, render.1, c.format, t.depth.1.format, t.motion.1.format, o.format, jitter, j.map(|j| (j.x, j.y, j.scale)), j.map_or(0, |j| j.phases), t.exposure,
            cam.map_or("not read (stand-ins: near 0.1, far 3000, 43 degrees)".to_string(), |c| format!("near {}, far {}, {:.1} degrees", c.near, c.far, c.fov_y.to_degrees()))
        );
    }
    up.evals += 1;
    let fsr = up.fsr.clone().expect("FSR is made in ready");
    // (The context for this size, made here; one of another size is destroyed once the GPU is
    // past this frame, its evaluations all before it.)
    let made = fsr.lock().map_err(|_| "FSR's lock was poisoned".to_string()).and_then(|mut f| f.ensure(size, expo.is_none()));
    let ctx = match made {
        Ok((c, stale)) => {
            if let Some(old) = stale {
                let f = fsr.clone();
                ex.retire_fn(Box::new(move || {
                    if let Ok(mut f) = f.lock() {
                        f.destroy(old);
                    }
                }));
            }
            c
        }
        Err(e) => {
            up.fail(e);
            ex.retire_views(vec![taa_view]);
            let device = ex.gpu.device.clone();
            ex.retire_fn(Box::new(move || Merge::free_sets(&device, pool, &[set])));
            return;
        }
    };
    let device = ex.gpu.device.clone();
    // (The alpha's coordinates per output pixel: the TAA output's nearest pixel.)
    let pc: [u32; MERGE_PC_DWORDS as usize] = [t.exposure as u32, (t.exposure >> 32) as u32, size.0, size.1, (render.0 as f32 / size.0 as f32).to_bits(), (render.1 as f32 / size.1 as f32).to_bits()];
    // (Test, `native set fsrjit 9` at the render size: the TAA's input colour itself in place of
    // FSR's picture, to measure the render's shift from frame to frame against the jitter.)
    let bypass = AB_FSR_JIT.load(Relaxed) == 9 && render == size && eval.color.format == eval.output.format;
    if bypass {
        crate::info!("native upscaler: bypass at flip {flip}: jitter {:?}", j.map(|j| (j.frame, j.index, j.phases, j.x, j.y)));
    }
    let r = ex.hook_tagged(TAG_EVAL, Box::new(move |cb| {
        let r = if bypass {
            let sub = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
            let region = vk::ImageCopy::default().src_subresource(sub).dst_subresource(sub).extent(vk::Extent3D { width: render.0, height: render.1, depth: 1 });
            let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)];
            let mb2 = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_WRITE)];
            unsafe {
                device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &mb, &[], &[]);
                device.cmd_copy_image(cb, eval.color.image, vk::ImageLayout::GENERAL, eval.output.image, vk::ImageLayout::GENERAL, &[region]);
                device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &mb2, &[], &[]);
            }
            Ok(())
        } else {
            if let Some((x, off, buf)) = expo {
                // (The exposure as the title's passes before the TAA left it: their writes
                // before the copy, the copy before FSR's reads.)
                let sub = vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1);
                let region = vk::BufferImageCopy::default().buffer_offset(off).image_subresource(sub).image_extent(vk::Extent3D { width: 1, height: 1, depth: 1 });
                let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)];
                let mb2 = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ)];
                unsafe {
                    device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &mb, &[], &[]);
                    device.cmd_copy_buffer_to_image(cb, buf, x.image, vk::ImageLayout::GENERAL, &[region]);
                    device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &mb2, &[], &[]);
                }
            }
            fsr.lock().map_err(|_| "FSR's lock was poisoned".to_string()).and_then(|mut f| f.record(ctx, cb, &eval))
        };
        for m in ::native::upscale::fsr::take_messages() {
            crate::info!("native upscaler: FSR says {m}");
        }
        match r {
            Ok(()) => {
                // (FSR's writes of its output before the merge reads it.)
                let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                unsafe {
                    device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &mb, &[], &[]);
                    Merge::record(&device, cb, pipeline, layout, set, pc);
                }
            }
            Err(e) => {
                // (The frames after this take the title's TAA: a composite drawn from an image
                // this frame did not write would show an older frame.)
                FAILED.store(true, Relaxed);
                if RECORD_FAILS.fetch_add(1, Relaxed) < 4 {
                    crate::warn!("native upscaler: {e}: the title's TAA from now on");
                }
            }
        }
    }));
    if let Err(e) = r {
        crate::warn!("native upscaler: the hook could not be recorded: {e}");
        ex.retire_views(vec![taa_view]);
        return;
    }
    // (The view and the set are this evaluation's: gone once the GPU has passed it.)
    ex.retire_views(vec![taa_view]);
    let device = ex.gpu.device.clone();
    ex.retire_fn(Box::new(move || Merge::free_sets(&device, pool, &[set])));
    if let Some(i) = up_index {
        *PLAN.lock().unwrap_or_else(|e| e.into_inner()) = Some(Plan { flip, taa_base: t.output.0.base, r: render, o: size, up_index: i });
    }
}

/// A cut for the upscalers' history: the camera moved further than this in one frame (the
/// title's units, metres: a sprint moves ~0.1 a frame) or turned more than ~50 degrees.
const CUT_METRES: f32 = 2.0;
const CUT_COS: f32 = 0.64;

/// The upscalers' hooks' tags on the GPU profile's marks (`GK_HOOK`): the evaluation with the
/// merge, the depth of field's tiles enlarged, the composite drawn again (the mark after it), the
/// output pass's size constants given and put back.
pub const TAG_EVAL: u64 = 0xa1;
pub const TAG_TILES: u64 = 0xa3;
pub const TAG_COMPOSITE: u64 = 0xa4;
pub const TAG_CONSTS_IN: u64 = 0xa5;
pub const TAG_CONSTS_OUT: u64 = 0xa6;

/// This frame's plan for its composite (`PLAN`), if one is waiting (`Run::draw` keeps the
/// composite's own loads for its second draw only then).
pub fn plan_for(flip: u64) -> bool {
    PLAN.lock().unwrap_or_else(|e| e.into_inner()).is_some_and(|p| p.flip == flip)
}

/// This frame's plan, taken once (an older frame's is dropped).
pub fn take_plan(flip: u64) -> Option<Plan> {
    PLAN.lock().unwrap_or_else(|e| e.into_inner()).take().filter(|p| p.flip == flip)
}

/// Whether this frame's composite was drawn again (`Run::draw` reads the output pass's buffers
/// only then).
pub fn done_for(flip: u64) -> bool {
    DONE.lock().unwrap_or_else(|e| e.into_inner()).is_some_and(|d| d.flip == flip)
}

pub fn take_done(flip: u64) -> Option<Done> {
    DONE.lock().unwrap_or_else(|e| e.into_inner()).take().filter(|d| d.flip == flip)
}

/// The composite drawn again: said the first time and when its sizes change.
pub fn note_done(d: Done, tiles: (u32, u32), taa_n: usize, tile_n: usize) {
    static LAST: Mutex<((u32, u32), (u32, u32))> = Mutex::new(((0, 0), (0, 0)));
    let mut l = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *l != (d.r, d.o) {
        *l = (d.r, d.o);
        crate::info!("native upscaler: the scene's composite drawn again at {}x{} from the upscaled image (render {}x{}; {taa_n} TAA output view(s) and {tile_n} depth-of-field tile view(s) of {}x{} replaced)", d.o.0, d.o.1, d.r.0, d.r.1, tiles.0, tiles.1);
    }
    *DONE.lock().unwrap_or_else(|e| e.into_inner()) = Some(d);
}

/// Something of stage B not as expected this frame (the title's composite and output pass then
/// show it, at the render size): said the first few times.
pub fn stage_b_note(why: String) {
    static N: AtomicU64 = AtomicU64::new(0);
    if N.fetch_add(1, Relaxed) < 6 {
        crate::warn!("native upscaler: {why}");
    }
}

/// Stage B cannot run (its images or commands could not be made): the upscaler stops, the
/// title's TAA from the next frame.
pub fn stage_b_failed(why: String) {
    let mut g = UP.lock().unwrap_or_else(|e| e.into_inner());
    match g.as_mut() {
        Some(up) => up.fail(format!("upscaling stopped: {why}")),
        None => FAILED.store(true, Relaxed),
    }
}

/// Stage B's images of this frame: the composite's target and its sampled heap index, the
/// enlarged tiles and theirs.
pub struct StageB {
    pub comp_view: vk::ImageView,
    pub comp_sampled: u32,
    pub tile_image: vk::Image,
    pub tile_sampled: u32,
    pub tile_storage: Option<u32>,
}

/// Stage B's images at the output size `o` (the composite's target in `comp_format`) and the
/// tiles at `tiles` (`tile_format`, with a storage view when `storage_tiles`), made or made
/// again when a size or format changes (the old ones retired with their views; their heap
/// indices are not given again).
pub fn stage_b_images(ex: &mut Exec, img: &mut super::images::Reg, comp_format: vk::Format, o: (u32, u32), tile_format: vk::Format, tiles: (u32, u32), storage_tiles: bool) -> Result<StageB, String> {
    use rdna::translate::NumClass;
    use rdna::translate::native::{HEAP_SAMPLED, HEAP_STORAGE};
    let mut g = UP.lock().unwrap_or_else(|e| e.into_inner());
    let up = g.get_or_insert_with(Up::new);
    let fits = |n: &NImage, f: vk::Format, s: (u32, u32)| n.desc.format == f && (n.desc.width, n.desc.height) == s;
    if up.comp.as_ref().is_some_and(|c| !fits(&c.0, comp_format, o)) {
        let (n, v, _, a) = up.comp.take().expect("checked");
        ex.retire_image(n, vec![v, a]);
    }
    if up.comp.is_none() {
        let n = ex.make_image(&ImageDesc { format: comp_format, width: o.0, height: o.1, layers: 1, levels: 1, ty3d: false, cube: false })?;
        // (Two views: in the heap what the output pass samples, a sampled one; the second draw's
        // target, an attachment one. Until 2026-12-11 the sampled view was the target too, which
        // the validation layer refuses (a view made for sampling only), run -234717.)
        let v = match ex.image_view(&n, vk::ImageViewType::TYPE_2D, comp_format, vk::ComponentMapping::default(), 0, 1, 0, 1, false) {
            Ok(v) => v,
            Err(e) => {
                ex.retire_image(n, Vec::new());
                return Err(format!("the composite's image at {}x{}: {e}", o.0, o.1));
            }
        };
        let a = match ex.attachment_view(&n, comp_format, 0, 0) {
            Ok(a) => a,
            Err(e) => {
                ex.retire_image(n, vec![v]);
                return Err(format!("the composite's image at {}x{} as a target: {e}", o.0, o.1));
            }
        };
        let Some(i) = img.own_index(false, NumClass::Float) else {
            ex.retire_image(n, vec![v, a]);
            return Err("no heap index left for the composite's image".into());
        };
        ex.heap_put_ordered(HEAP_SAMPLED, i, v, vk::Sampler::null());
        crate::info!("native upscaler: the composite's image made at {}x{} ({comp_format:?})", o.0, o.1);
        up.comp = Some((n, v, i, a));
    }
    let tiles_fit = up.tiles.as_ref().is_some_and(|t| fits(&t.0, tile_format, tiles) && (t.3.is_some() || !storage_tiles));
    if !tiles_fit {
        if let Some((n, v, _, st)) = up.tiles.take() {
            let mut views = vec![v];
            views.extend(st.map(|(sv, _)| sv));
            ex.retire_image(n, views);
        }
        let n = ex.make_image(&ImageDesc { format: tile_format, width: tiles.0, height: tiles.1, layers: 1, levels: 1, ty3d: false, cube: false })?;
        let v = match ex.image_view(&n, vk::ImageViewType::TYPE_2D, tile_format, vk::ComponentMapping::default(), 0, 1, 0, 1, false) {
            Ok(v) => v,
            Err(e) => {
                ex.retire_image(n, Vec::new());
                return Err(format!("the tiles' image: {e}"));
            }
        };
        let Some(i) = img.own_index(false, NumClass::Float) else {
            ex.retire_image(n, vec![v]);
            return Err("no heap index left for the tiles".into());
        };
        ex.heap_put_ordered(HEAP_SAMPLED, i, v, vk::Sampler::null());
        let mut st = None;
        if storage_tiles && n.storage {
            if let (Ok(sv), Some(si)) = (ex.image_view(&n, vk::ImageViewType::TYPE_2D, tile_format, vk::ComponentMapping::default(), 0, 1, 0, 1, true), img.own_index(true, NumClass::Float)) {
                ex.heap_put_ordered(HEAP_STORAGE, si, sv, vk::Sampler::null());
                st = Some((sv, si));
            }
        }
        up.tiles = Some((n, v, i, st));
    }
    let c = up.comp.as_ref().expect("made");
    let t = up.tiles.as_ref().expect("made");
    Ok(StageB { comp_view: c.3, comp_sampled: c.2, tile_image: t.0.image, tile_sampled: t.2, tile_storage: t.3.map(|x| x.1) })
}

/// Where `words` hold the size constants of `r` (width, height, their reciprocals, f32), if
/// anywhere.
pub fn size_consts_at(words: &[u32], r: (u32, u32)) -> Option<usize> {
    let (w, h) = ((r.0 as f32).to_bits(), (r.1 as f32).to_bits());
    let near = |x: u32, v: f32| (f32::from_bits(x) - v).abs() <= v * 1e-4;
    (0..words.len().saturating_sub(3)).find(|&i| words[i] == w && words[i + 1] == h && near(words[i + 2], 1.0 / r.0 as f32) && near(words[i + 3], 1.0 / r.1 as f32))
}

/// The size constants of `o` into `words` (four).
pub fn size_consts_put(words: &mut [u32], o: (u32, u32)) {
    let v = [o.0 as f32, o.1 as f32, 1.0 / o.0 as f32, 1.0 / o.1 as f32];
    for (w, x) in words.iter_mut().zip(v) {
        *w = x.to_bits();
    }
}

/// The output pass's size constants in the mirror while it draws: where they are and the
/// buffer their own bytes wait in.
pub struct Stash {
    off: u64,
    buf: vk::Buffer,
}

/// The output pass's size constants at guest address `a` given for `o` in the mirror, their own
/// bytes copied aside first (in stream order, before its draw).
pub fn output_pass_patch(ex: &mut Exec, a: u64, o: (u32, u32)) -> Option<Stash> {
    if !ex.mirror.contains(a, 16) {
        return None;
    }
    static STASH: Mutex<Option<vk::Buffer>> = Mutex::new(None);
    let buf = {
        let mut g = STASH.lock().unwrap_or_else(|e| e.into_inner());
        match *g {
            Some(b) => b,
            None => {
                // (Kept for the run: 16 bytes.)
                let b = ex.gpu.buffer(64, false).ok()?;
                *g = Some(b.buffer);
                b.buffer
            }
        }
    };
    let off = a - ex.mirror.base;
    let (mirror, device) = (ex.mirror.buffer, ex.gpu.device.clone());
    let mut w = [0u32; 4];
    size_consts_put(&mut w, o);
    let bytes: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    let r = ex.hook_tagged(TAG_CONSTS_IN, Box::new(move |cb| unsafe {
        device.cmd_copy_buffer(cb, mirror, buf, &[vk::BufferCopy { src_offset: off, dst_offset: 0, size: 16 }]);
        let mb = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)];
        device.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &mb, &[], &[]);
        device.cmd_update_buffer(cb, mirror, off, &bytes);
    }));
    r.ok().map(|_| Stash { off, buf })
}

/// The output pass's own size constants back in the mirror after its draw.
pub fn output_pass_restore(ex: &mut Exec, s: Stash) {
    let (mirror, device) = (ex.mirror.buffer, ex.gpu.device.clone());
    let r = ex.hook_tagged(TAG_CONSTS_OUT, Box::new(move |cb| unsafe {
        device.cmd_copy_buffer(cb, s.buf, mirror, &[vk::BufferCopy { src_offset: 0, dst_offset: s.off, size: 16 }]);
    }));
    if let Err(e) = r {
        stage_b_failed(format!("the output pass's constants could not be put back: {e}"));
    }
}

/// The output pass reads ours: said the first time and when what it found changes.
pub fn note_output_pass(views: usize, in_rec: usize, at: Option<u64>, patched: bool) {
    static LAST: Mutex<Option<(usize, usize, bool, bool)>> = Mutex::new(None);
    let now = (views, in_rec, at.is_some(), patched);
    let mut l = LAST.lock().unwrap_or_else(|e| e.into_inner());
    if *l != Some(now) {
        *l = Some(now);
        if in_rec == 0 && !patched {
            crate::warn!("native upscaler: the output pass reads the upscaled composite ({views} view(s)) but its size constants were not found: it scales it as if at the render size");
        } else {
            crate::info!("native upscaler: the output pass reads the upscaled composite ({views} view(s)); its size constants given for it {} ({in_rec} in its record{})", if patched { "in the mirror around its draw" } else { "in its record" }, at.map_or(String::new(), |a| format!(", at {a:#x}")));
        }
    }
}
