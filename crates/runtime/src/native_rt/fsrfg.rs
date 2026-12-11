//! FSR frame generation (NATIVE-UPSCALERS.md, FSR frame generation): AMD's, through native's own
//! module of it (`::native::upscale::fsrfg`), where DLSS-G is not offered (AMD's and Intel's
//! cards, NVIDIA's before the RTX 40) or `native set fgkind 1` asks for it on any card.
//!
//! - The device is made with its three queues where its library is in the upscalers folder
//!   (`library_here`, `upscale::make_device`).
//! - Each frame's depth (its depth aspect) and motion vectors are copied at its TAA, in the
//!   hook DLSS-G's tags are made in, into buffers of this module's (`stage_for`); at the flip
//!   into the slots beside the picture's (`Exec::share_copy`); the frame's view kept by its
//!   number (`view_for`).
//! - The presenter turns it on and off (AMD's swapchain in place of its own) and makes each
//!   picture's configure and prepare right before that picture's present (`present.rs`).

use std::collections::VecDeque;
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering::Relaxed};

use ::native::exec::Exec;
use ::native::exec::FgxCopy;
use ::native::upscale::Img;
use ::native::upscale::dlss::View as DlssView;
use ::native::upscale::fsrfg::LIBRARY;
use ash::vk;

/// Its library in the upscalers folder (`DS_NATIVE_FSRFG=0`: never used).
pub fn library_here(dir: &Path) -> bool {
    std::env::var("DS_NATIVE_FSRFG").ok().as_deref() != Some("0") && dir.join(LIBRARY).is_file()
}

/// The device's queues for AMD's swapchain (`Gpu::fg_queues`, set at the presenter's making):
/// its present queue, image acquire queue and async compute queue, each (queue, family).
static QUEUES: Mutex<Option<[(vk::Queue, u32); 3]>> = Mutex::new(None);

/// The device's queues for it noted (the presenter's making).
pub fn set_queues(q: Option<[(u32, u32, vk::Queue); 3]>) {
    *QUEUES.lock().unwrap_or_else(|e| e.into_inner()) = q.map(|a| a.map(|(f, _, q)| (q, f)));
}

/// The device's queues for it, if it was made with them.
pub fn queues() -> Option<[(vk::Queue, u32); 3]> {
    *QUEUES.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether it can run here: native on its own, its library in the folder, the device made with
/// its queues.
pub fn offered() -> bool {
    super::own() && queues().is_some() && library_here(&super::upscale::lib_dir())
}

/// Whether the settings may offer it before the device is made: native on its own and its
/// library in the folder.
pub fn may_offer() -> bool {
    super::own() && library_here(&super::upscale::lib_dir()) && (queues().is_some() || !DEVICE_KNOWN.load(Relaxed))
}

/// The device was made (its queues known: `set_queues`).
static DEVICE_KNOWN: AtomicBool = AtomicBool::new(false);

/// The device's making done: whether it has the queues is known from now.
pub fn device_known() {
    DEVICE_KNOWN.store(true, Relaxed);
}

/// FSR's frame generation is the one chosen: Frame Generation on, offered here, and DLSS-G not
/// (or `native set fgkind 1`).
pub fn wanted() -> bool {
    super::framegen::AB_FG.load(Relaxed) != 0 && offered() && (super::framegen::AB_FG_KIND.load(Relaxed) == 1 || !super::framegen::offered())
}

/// AMD's swapchain is the presenter's now (generating where a picture has its inputs).
static ON: AtomicBool = AtomicBool::new(false);

pub fn on() -> bool {
    ON.load(Relaxed)
}

/// Set by the presenter's switch.
pub fn set_on(v: bool) {
    ON.store(v, Relaxed);
}

/// A switch that failed: 1 turning it on, 2 turning it off (not tried again until the choice
/// changes).
static REFUSED: AtomicU8 = AtomicU8::new(0);

/// Its swapchain to be made (Some(true)) or ended (Some(false)) now.
pub fn switch_due() -> Option<bool> {
    let want = wanted();
    let r = REFUSED.load(Relaxed);
    if (r == 1 && !want) || (r == 2 && want) {
        REFUSED.store(0, Relaxed);
    }
    if want == on() {
        return None;
    }
    let r = REFUSED.load(Relaxed);
    if (want && r == 1) || (!want && r == 2) {
        return None;
    }
    Some(want)
}

/// A switch that failed: said, not tried again until the choice changes.
pub fn refused(on: bool, e: &str) {
    crate::warn!("native framegen: FSR frame generation not turned {}: {e}", if on { "on" } else { "off" });
    REFUSED.store(if on { 1 } else { 2 }, Relaxed);
    if on {
        crate::pcsettings::popup::note("PC_NOTE_FG", "PC_NOTE_FG_OFF");
    }
}

/// A frame's view for the prepare (FSR's upscaler's conventions: the offset of the sample from
/// the pixel's centre in pixels, the vectors' scale to pixels).
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub render: (u32, u32),
    pub jitter: (f32, f32),
    pub mv_scale: (f32, f32),
    pub near: f32,
    pub far: f32,
    pub fov_y: f32,
    pub reset: bool,
    pub pos: [f32; 3],
    pub up: [f32; 3],
    pub right: [f32; 3],
    pub fwd: [f32; 3],
    /// When its frame's TAA was reached (the time between frames for the prepare).
    pub at: std::time::Instant,
}

/// The newest frames' views by frame number.
static VIEWS: Mutex<VecDeque<(u64, View)>> = Mutex::new(VecDeque::new());

/// Frame `f`'s view, and the time since the frame before's (ms; 16.7 where it is not known).
pub fn view_for(f: u64) -> Option<(View, f32)> {
    let v = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    let at = v.iter().position(|x| x.0 == f)?;
    let view = v[at].1;
    let dt = v.iter().find(|x| x.0 + 1 == f).map_or(1000.0 / 60.0, |p| view.at.saturating_duration_since(p.1.at).as_secs_f32() * 1000.0);
    Some((view, dt))
}

/// The staging buffers: the newest frame's depth (32-bit floats) and motion vectors, tightly
/// packed at `size`, the frame they hold.
struct Stage {
    depth: ::native::gpu::Buffer,
    motion: ::native::gpu::Buffer,
    /// The largest size they hold, and the motion vectors' bytes a texel.
    cap: (u32, u32),
    bpp: u32,
    /// The frame staged last and its render size and motion vectors' format.
    staged: u64,
    size: (u32, u32),
    motion_format: vk::Format,
}

// SAFETY: buffer handles of the executor's device, used on its thread.
unsafe impl Send for Stage {}

static STAGE: Mutex<Option<Stage>> = Mutex::new(None);

/// A staging's buffers freed once the GPU is past the work recorded so far.
fn retire(ex: &mut Exec, old: Stage) {
    let dev = ex.gpu.device.clone();
    ex.retire_fn(Box::new(move || {
        // (The whole staging moved in: Send as it is, its fields are not.)
        let old = old;
        ::native::gpu::free_buffer_on(&dev, old.depth);
        ::native::gpu::free_buffer_on(&dev, old.motion);
    }));
}

/// A frame's copies into the staging buffers, recorded in its hook (`record`).
pub struct StageRec {
    f: u64,
    depth: Img,
    motion: Img,
    size: (u32, u32),
    depth_buf: vk::Buffer,
    motion_buf: vk::Buffer,
}

// SAFETY: plain handles, recorded on the executor's thread.
unsafe impl Send for StageRec {}

/// The bytes a texel of the motion vectors' formats the copies take.
fn motion_bpp(f: vk::Format) -> Option<u32> {
    match f {
        vk::Format::R16G16_SFLOAT | vk::Format::R16G16_SNORM | vk::Format::R16G16_UNORM => Some(4),
        vk::Format::R32G32_SFLOAT => Some(8),
        _ => None,
    }
}

/// Frame `f`'s inputs (its view, its depth and motion vectors at their render size, in GENERAL)
/// to be staged for FSR's frame generation: its view kept, the buffers made or made larger,
/// the copies for its hook (None while it is off or the formats are not ones it takes).
pub fn stage_for(ex: &mut Exec, f: u64, view: &DlssView, depth: Img, motion: Img) -> Option<StageRec> {
    if !on() {
        return None;
    }
    if !matches!(depth.format, vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT) {
        super::framegen::inputs_note(format!("FSR frame generation takes a 32-bit depth, not {:?}", depth.format));
        return None;
    }
    let Some(bpp) = motion_bpp(motion.format) else {
        super::framegen::inputs_note(format!("FSR frame generation takes no motion vectors in {:?}", motion.format));
        return None;
    };
    let size = view.render;
    if depth.width < size.0 || depth.height < size.1 || motion.width < size.0 || motion.height < size.1 {
        // (The copies would read past the images' edges, which lost the device: the callers
        // leave such frames out, `upscale::covers`.)
        super::framegen::inputs_note(format!("FSR frame generation's inputs smaller than the {}x{} render (depth {}x{}, vectors {}x{}): not staged", size.0, size.1, depth.width, depth.height, motion.width, motion.height));
        return None;
    }
    {
        let mut v = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
        if v.len() >= 16 {
            v.pop_front();
        }
        let cam = view.camera;
        // (DLSS's sample offset is the opposite of FSR's: the FSR upscaler's own here, as its
        // `Eval` takes it; the vectors' scale is the same for both.)
        v.push_back((f, View {
            render: size,
            jitter: (-view.jitter.0, -view.jitter.1),
            mv_scale: view.mv_scale,
            near: view.near,
            far: view.far,
            fov_y: view.fov_y,
            reset: view.reset,
            pos: cam.map_or([0.0; 3], |c| c.pos),
            up: cam.map_or([0.0, 1.0, 0.0], |c| c.up),
            right: cam.map_or([1.0, 0.0, 0.0], |c| c.right),
            fwd: cam.map_or([0.0, 0.0, 1.0], |c| c.fwd),
            at: std::time::Instant::now(),
        }));
    }
    let mut g = STAGE.lock().unwrap_or_else(|e| e.into_inner());
    let fits = g.as_ref().is_some_and(|s| s.cap.0 >= size.0 && s.cap.1 >= size.1 && s.bpp >= bpp);
    if !fits {
        let cap = g.as_ref().map_or(size, |s| (s.cap.0.max(size.0), s.cap.1.max(size.1)));
        let px = u64::from(cap.0) * u64::from(cap.1);
        let made = ex.gpu.buffer(px * 4, false).and_then(|d| match ex.gpu.buffer(px * u64::from(bpp), false) {
            Ok(m) => Ok((d, m)),
            Err(e) => {
                ex.gpu.free_buffer(d);
                Err(e)
            }
        });
        match made {
            Ok((d, m)) => {
                if let Some(old) = g.take() {
                    retire(ex, old);
                }
                crate::info!("native framegen: FSR frame generation's staging for {}x{} made ({:.1} MiB)", cap.0, cap.1, (px * (4 + u64::from(bpp))) as f64 / 1048576.0);
                *g = Some(Stage { depth: d, motion: m, cap, bpp, staged: 0, size, motion_format: motion.format });
            }
            Err(e) => {
                super::framegen::inputs_note(format!("FSR frame generation's staging not made: {e}"));
                return None;
            }
        }
    }
    let s = g.as_mut()?;
    s.staged = f;
    s.size = size;
    s.motion_format = motion.format;
    Some(StageRec { f, depth, motion, size, depth_buf: s.depth.buffer, motion_buf: s.motion.buffer })
}

impl StageRec {
    /// The copies recorded in the frame's hook: its depth's depth aspect and its motion vectors
    /// into the staging buffers, after everything before them.
    pub fn record(&self, d: &ash::Device, cb: vk::CommandBuffer) {
        let layers = |aspect| vk::ImageSubresourceLayers { aspect_mask: aspect, mip_level: 0, base_array_layer: 0, layer_count: 1 };
        let extent = vk::Extent3D { width: self.size.0, height: self.size.1, depth: 1 };
        let before = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::MEMORY_WRITE).dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE)];
        let after = [vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::MEMORY_READ)];
        // SAFETY: the executor's command buffer in its hook; the images are the frame's own, in
        // GENERAL, alive through it; the buffers this module's, large enough (`stage_for`).
        unsafe {
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &before, &[], &[]);
            let r = vk::BufferImageCopy::default().buffer_row_length(self.size.0).image_subresource(layers(vk::ImageAspectFlags::DEPTH)).image_extent(extent);
            d.cmd_copy_image_to_buffer(cb, self.depth.image, vk::ImageLayout::GENERAL, self.depth_buf, &[r]);
            let r = vk::BufferImageCopy::default().buffer_row_length(self.size.0).image_subresource(layers(vk::ImageAspectFlags::COLOR)).image_extent(extent);
            d.cmd_copy_image_to_buffer(cb, self.motion.image, vk::ImageLayout::GENERAL, self.motion_buf, &[r]);
            d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::ALL_COMMANDS, vk::DependencyFlags::empty(), &after, &[], &[]);
        }
        super::framegen::diag(|| format!("FSR frame generation's inputs of frame {} staged at {}x{}", self.f, self.size.0, self.size.1));
    }
}

/// The picture of frame `f`'s inputs for its copy beside it (`Exec::share_copy`): the staging
/// buffers where they hold that frame, and the motion vectors' format (the slots' own).
pub fn copy_for(f: u64) -> Option<(FgxCopy, vk::Format)> {
    if !on() {
        return None;
    }
    let g = STAGE.lock().unwrap_or_else(|e| e.into_inner());
    let s = g.as_ref()?;
    (s.staged == f && f != 0).then_some((FgxCopy { depth: s.depth.buffer, motion: s.motion.buffer, size: s.size }, s.motion_format))
}

/// The staging buffers freed while FSR frame generation is off (each TAA, `upscale::after_taa`),
/// once the GPU is past the work recorded so far.
pub fn stage_release(ex: &mut Exec) {
    if on() {
        return;
    }
    let Some(old) = STAGE.lock().unwrap_or_else(|e| e.into_inner()).take() else { return };
    retire(ex, old);
    VIEWS.lock().unwrap_or_else(|e| e.into_inner()).clear();
    crate::info!("native framegen: FSR frame generation's staging freed");
}
