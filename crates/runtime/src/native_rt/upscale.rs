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

/// The upscaler native renders with: `DS_NATIVE_UPSCALER` (`fsr`; else none) until the PC menu's
/// choice reaches native (NATIVE-UPSCALERS.md "The build").
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Choice {
    Off,
    Fsr,
}

pub fn choice() -> Choice {
    static C: OnceLock<Choice> = OnceLock::new();
    *C.get_or_init(|| match std::env::var("DS_NATIVE_UPSCALER").ok().as_deref().map(str::trim) {
        Some("fsr") => Choice::Fsr,
        _ => Choice::Off,
    })
}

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

/// Views below this width keep the title's TAA (the menus' small previews).
const MIN_WIDTH: u32 = 1024;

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
        Up { fsr: None, failed: None, merge: None, out: None, last: None, last_flip: 0, seen: [vk::Image::null(); 3], evals: 0 }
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
                    crate::warn!("native upscaler: {e}: the title's TAA alone");
                    self.failed = Some(e.clone());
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
                    crate::warn!("native upscaler: {e}: the title's TAA alone");
                    self.failed = Some(e.clone());
                    return Err(e);
                }
            }
        }
        Ok(())
    }

    /// The output image at `size` (`format`), made again when the size changes (the old one
    /// retired with its view).
    fn out_for(&mut self, ex: &mut Exec, size: (u32, u32)) -> Result<(Img, vk::ImageView), String> {
        if let Some((n, v)) = &self.out
            && (n.desc.width, n.desc.height) == size
        {
            return Ok((img_of(n), *v));
        }
        if let Some((n, v)) = self.out.take() {
            self.forget_view(ex, v);
            ex.retire_image(n, vec![v]);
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
/// output's alpha into the TAA output, recorded as one hook among the executor's commands.
/// Native anti-aliasing for now (the output at the render size: NATIVE-UPSCALERS.md stage A).
pub fn after_taa(ex: &mut Exec, flip: u64, t: &TaaInputs) {
    let taa_view = t.output_view;
    let mut g = UP.lock().unwrap_or_else(|e| e.into_inner());
    let up = g.get_or_insert_with(Up::new);
    let (c, o) = (&t.color.1, &t.output.1);
    if up.ready(ex).is_err() || o.width < MIN_WIDTH || (c.width, c.height) != (o.width, o.height) {
        ex.retire_views(vec![taa_view]);
        return;
    }
    let render = (c.width, c.height);
    let (out, out_view) = match up.out_for(ex, render) {
        Ok(x) => x,
        Err(e) => {
            crate::warn!("native upscaler: {e}: the title's TAA alone");
            up.failed = Some(e);
            ex.retire_views(vec![taa_view]);
            return;
        }
    };
    let Some(merge) = up.merge.as_mut() else {
        ex.retire_views(vec![taa_view]);
        return;
    };
    let set = match merge.set_once([out_view, taa_view, taa_view]) {
        Ok(s) => s,
        Err(e) => {
            ex.retire_views(vec![taa_view]);
            crate::warn!("native upscaler: {e}");
            return;
        }
    };
    let (pipeline, layout, pool) = (merge.pipeline, merge.layout, merge.pool());
    // (The jitter of the frame whose TAA this is: the title's offset in clip units, its scale
    // half a pixel's width or less, made pixels; y down.)
    let j = crate::jitter::for_flip(flip);
    let jitter = j.map_or((0.0, 0.0), |j| (j.x * j.scale.0 * render.0 as f32, -j.y * j.scale.1 * render.1 as f32));
    let now = Instant::now();
    let images = [t.color.1.image, t.depth.1.image, t.motion.1.image];
    let reset = up.evals == 0 || up.seen != images || flip > up.last_flip + 2;
    let dt_ms = up.last.map_or(16.7, |l| (now - l).as_secs_f32() * 1000.0);
    up.last = Some(now);
    up.last_flip = flip;
    up.seen = images;
    let eval = Eval {
        color: t.color.1,
        depth: t.depth.1,
        motion: t.motion.1,
        output: out,
        render,
        jitter,
        // (The title's vectors: a screen fraction, current minus previous; FSR's: pixels, from the
        // current place to the previous.)
        mv_scale: (-(render.0 as f32), -(render.1 as f32)),
        reset,
        dt_ms,
        near: 0.1,
        far: 10000.0,
        fov_y: 1.0,
    };
    if up.evals == 0 {
        crate::info!(
            "native upscaler: FSR native anti-aliasing at {}x{} after the title's TAA: colour {:?}, depth {:?}, motion {:?}, output {:?}; jitter {:?} (title {:?}); exposure at {:#x}; camera planes and field of view stand-ins (0.1, 10000, 1 rad)",
            render.0, render.1, c.format, t.depth.1.format, t.motion.1.format, o.format, jitter, j.map(|j| (j.x, j.y, j.scale)), t.exposure
        );
    }
    up.evals += 1;
    let fsr = up.fsr.clone().expect("FSR is made in ready");
    let device = ex.gpu.device.clone();
    let pc: [u32; MERGE_PC_DWORDS as usize] = [t.exposure as u32, (t.exposure >> 32) as u32, render.0, render.1, 1.0f32.to_bits(), 1.0f32.to_bits()];
    let r = ex.hook(Box::new(move |cb| {
        let r = fsr.lock().map_err(|_| "FSR's lock was poisoned".to_string()).and_then(|mut f| f.record(cb, &eval));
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
                if RECORD_FAILS.fetch_add(1, Relaxed) < 4 {
                    crate::warn!("native upscaler: {e}: this frame keeps the title's TAA");
                }
            }
        }
    }));
    if let Err(e) = r {
        crate::warn!("native upscaler: the hook could not be recorded: {e}");
    }
    // (The view and the set are this evaluation's: gone once the GPU has passed it.)
    ex.retire_views(vec![taa_view]);
    let device = ex.gpu.device.clone();
    ex.retire_fn(Box::new(move || Merge::free_sets(&device, pool, &[set])));
}
