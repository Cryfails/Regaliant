//! AMD's FSR frame generation on Vulkan (NATIVE-UPSCALERS.md, FSR frame generation), from its
//! SDK's frame generation and Vulkan swapchain headers and manuals (FSR SDK 2.4, interface facts
//! only): its library loaded from the upscalers folder once its signature is AMD's, with its own
//! imports of the driver's present, swapchain making and queue wait routed through native's
//! (`dlss::below::route_lib`: the burst of what reaches the screen, native's queue lock); its
//! swapchain context in place of the presenter's swapchain (its replacement functions take the
//! presenter's acquires and presents), and its frame generation context, configured and
//! prepared for each picture on the presenter's thread right before that picture's present
//! (its frame generation dispatched inside the present, through the callback AMD recommends).

use super::Img;
use super::fsr::{AMD, CREATE_BACKEND_VK, CreateBackendVk, Ctx, DeviceContext, Dims, Header, PfnCreate, PfnDestroy, PfnDispatch, PfnQuery, QUERY_PROVIDER_VERSION, QueryProvider, Res, res, surface_format};
use super::lib::Lib;
use ash::vk;
use ash::vk::Handle;
use std::ffi::{CStr, c_void};
use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

type PfnConfigure = unsafe extern "C" fn(*mut Ctx, *const Header) -> u32;

const EFFECT_FG: u64 = 0x0002_0000;
const CREATE_FG: u64 = EFFECT_FG | 0x01;
const CONFIGURE_FG: u64 = EFFECT_FG | 0x02;
const QUERY_FG_MEMORY: u64 = EFFECT_FG | 0x07;
const PREPARE_V2: u64 = EFFECT_FG | 0x0c;
const CREATE_FG_VERSION: u64 = EFFECT_FG | 0x0e;
/// FFX_FRAMEGENERATION_VERSION of the headers native follows (4.0.2).
const FG_VERSION: u32 = (4 << 22) | 2;

const EFFECT_SC_VK: u64 = 0x0004_0000;
const CREATE_SC_VK: u64 = EFFECT_SC_VK | 0x01;
const REGISTER_UI_VK: u64 = EFFECT_SC_VK | 0x02;
const QUERY_SC_FUNCTIONS_VK: u64 = EFFECT_SC_VK | 0x05;
const WAIT_FOR_PRESENTS_VK: u64 = EFFECT_SC_VK | 0x07;
const QUERY_SC_MEMORY_VK: u64 = EFFECT_SC_VK | 0x09;
const CREATE_SC_VERSION_VK: u64 = EFFECT_SC_VK | 0x0a;
/// FFX_FRAMEGENERATION_SWAPCHAIN_VK_VERSION of the headers (4.0.0).
const SC_VK_VERSION: u32 = 4 << 22;

/// Its context's flags: the depth reversed (1 near, 0 far), as the title's is; the colours HDR
/// (the swapchain's HDR10, as AMD's guide sets it for an HDR swapchain).
const FG_DEPTH_INVERTED: u32 = 1 << 3;
const FG_HIGH_DYNAMIC_RANGE: u32 = 1 << 5;

/// Its resource state for an image in GENERAL (the backend's barriers start and end there).
const STATE_UNORDERED_ACCESS: u32 = 1 << 1;

/// The API's answers by number (ffx_api.h).
fn said(r: u32) -> String {
    let what = match r {
        0 => "ok",
        1 => "an error",
        2 => "an unknown description",
        3 => "a runtime error",
        4 => "no provider",
        5 => "out of memory",
        6 => "a bad parameter",
        7 => "a description too new for its provider",
        _ => "an unknown answer",
    };
    format!("FSR API {r}, {what}")
}

#[repr(C)]
struct CreateFg {
    header: Header,
    flags: u32,
    display: Dims,
    max_render: Dims,
    format: u32,
}

#[repr(C)]
struct Version {
    header: Header,
    version: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Rect {
    left: i32,
    top: i32,
    width: i32,
    height: i32,
}

/// The frame generation dispatch AMD's swapchain hands its callback (only passed on).
#[repr(C)]
struct DispatchFg {
    header: Header,
}

type FgCallback = unsafe extern "C" fn(*mut DispatchFg, *mut c_void) -> u32;
type PresentCallback = unsafe extern "C" fn(*mut c_void, *mut c_void) -> u32;

#[repr(C)]
struct ConfigureFg {
    header: Header,
    swapchain: *mut c_void,
    present_cb: Option<PresentCallback>,
    present_ctx: *mut c_void,
    fg_cb: Option<FgCallback>,
    fg_ctx: *mut c_void,
    enabled: bool,
    allow_async: bool,
    hudless: Res,
    flags: u32,
    only_generated: bool,
    rect: Rect,
    frame_id: u64,
}

#[repr(C)]
struct PrepareV2 {
    header: Header,
    frame_id: u64,
    flags: u32,
    cmd: vk::CommandBuffer,
    render: Dims,
    jitter: [f32; 2],
    mv_scale: [f32; 2],
    dt_ms: f32,
    reset: bool,
    near: f32,
    far: f32,
    fov_y: f32,
    meters: f32,
    depth: Res,
    motion: Res,
    pos: [f32; 3],
    up: [f32; 3],
    right: [f32; 3],
    fwd: [f32; 3],
}

type PfnSubmit = unsafe extern "C" fn(u32, *const vk::SubmitInfo<'static>, vk::Fence) -> vk::Result;

#[repr(C)]
#[derive(Clone, Copy)]
struct QueueInfo {
    queue: vk::Queue,
    family: u32,
    submit: Option<PfnSubmit>,
}

#[repr(C)]
struct CreateSwapchainVk {
    header: Header,
    pdev: vk::PhysicalDevice,
    device: vk::Device,
    swapchain: *mut vk::SwapchainKHR,
    alloc: *const c_void,
    ci: vk::SwapchainCreateInfoKHR<'static>,
    game: QueueInfo,
    compute: QueueInfo,
    present: QueueInfo,
    acquire: QueueInfo,
}

type PfnCreateSwapchainFfx = unsafe extern "C" fn(vk::Device, *const vk::SwapchainCreateInfoKHR<'static>, *const c_void, *mut vk::SwapchainKHR, *mut c_void) -> vk::Result;
type PfnDestroySwapchainFfx = unsafe extern "C" fn(vk::Device, vk::SwapchainKHR, *const c_void, *mut c_void);
type PfnLastPresentCount = unsafe extern "C" fn(vk::SwapchainKHR) -> u64;

#[repr(C)]
struct QuerySwapchainFns {
    header: Header,
    create: Option<PfnCreateSwapchainFfx>,
    destroy: Option<PfnDestroySwapchainFfx>,
    get_images: Option<vk::PFN_vkGetSwapchainImagesKHR>,
    acquire: Option<vk::PFN_vkAcquireNextImageKHR>,
    present: Option<vk::PFN_vkQueuePresentKHR>,
    set_hdr: Option<vk::PFN_vkSetHdrMetadataEXT>,
    last_present_count: Option<PfnLastPresentCount>,
}

#[repr(C)]
struct RegisterUi {
    header: Header,
    ui: Res,
    flags: u32,
}

#[repr(C)]
struct WaitForPresents {
    header: Header,
}

#[repr(C)]
#[derive(Default)]
struct MemoryUsage {
    total: u64,
    aliasable: u64,
}

#[repr(C)]
struct QueryMemory {
    header: Header,
    usage: *mut MemoryUsage,
}

/// The library's file in the upscalers folder.
pub const LIBRARY: &str = "amd_fidelityfx_framegeneration_vk.dll";

/// The loader's ffxDispatch, for the frame generation callback (`dispatch_fg`).
static DISPATCH: AtomicUsize = AtomicUsize::new(0);

/// AMD's swapchain's frame generation callback: its dispatch made on the frame generation
/// context (`ctx`, the handle itself) inside its present, where AMD's guide wants it.
unsafe extern "C" fn dispatch_fg(params: *mut DispatchFg, ctx: *mut c_void) -> u32 {
    let f = DISPATCH.load(Relaxed);
    if f == 0 || params.is_null() {
        return 1;
    }
    // SAFETY: the loader's ffxDispatch, stored at the library's loading; the swapchain's own
    // description, valid through its call.
    let dispatch: PfnDispatch = unsafe { std::mem::transmute::<usize, PfnDispatch>(f) };
    let mut c: Ctx = ctx;
    unsafe { dispatch(&mut c, &(*params).header) }
}

/// The game queue's submissions where the presenter shares the executor's queue: under native's
/// queue lock (the queue and the device's functions in `GAME`).
static GAME: Mutex<Option<(ash::Device, vk::Queue)>> = Mutex::new(None);

unsafe extern "C" fn game_submit(n: u32, s: *const vk::SubmitInfo<'static>, f: vk::Fence) -> vk::Result {
    let Some((d, q)) = GAME.lock().unwrap_or_else(|e| e.into_inner()).clone() else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let _g = crate::gpu::queue_lock();
    // SAFETY: the device's vkQueueSubmit on its queue with the swapchain's own submissions.
    unsafe { (d.fp_v1_0().queue_submit)(q, n, s, f) }
}

/// The FSR API's messages since the last call (its own and this module's, for the log).
pub fn take_messages() -> Vec<String> {
    super::fsr::take_messages()
}

/// The queues AMD's swapchain takes: the presenter's (the game queue, used only inside its
/// present) and its own three, each (queue, family).
#[derive(Clone, Copy, Debug)]
pub struct Queues {
    pub game: (vk::Queue, u32),
    /// The game queue is the executor's, shared under native's queue lock.
    pub game_shared: bool,
    pub present: (vk::Queue, u32),
    pub acquire: (vk::Queue, u32),
    pub compute: (vk::Queue, u32),
}

/// AMD's swapchain in place of the presenter's: its context, its handle and its replacement
/// functions.
pub struct Swapchain {
    ctx: Ctx,
    pub handle: vk::SwapchainKHR,
    pub get_images: vk::PFN_vkGetSwapchainImagesKHR,
    pub acquire: vk::PFN_vkAcquireNextImageKHR,
    pub present: vk::PFN_vkQueuePresentKHR,
    last_present_count: Option<PfnLastPresentCount>,
    /// AMD's replacement of vkDestroySwapchainKHR: on Vulkan the swapchain outlives its context
    /// and goes only through this, after the context (its docs' "Shutdown").
    destroy_sc: Option<PfnDestroySwapchainFfx>,
    /// Its video memory as the API gives it (bytes; 0: not given).
    pub memory: u64,
    /// Made in HDR10's colour space; AMD's replacement of vkSetHdrMetadataEXT.
    pub hdr: bool,
    set_hdr: Option<vk::PFN_vkSetHdrMetadataEXT>,
}

// SAFETY: plain handles and functions, used from the presenter's thread under its lock.
unsafe impl Send for Swapchain {}

impl Swapchain {
    /// Its HDR10 mastering metadata through AMD's replacement function: whether it took it.
    pub fn set_hdr_metadata(&self, device: vk::Device, md: &vk::HdrMetadataEXT<'_>) -> bool {
        let Some(f) = self.set_hdr else { return false };
        // SAFETY: AMD's own function with its swapchain and a description alive through the call.
        unsafe { f(device, 1, &self.handle, md) };
        true
    }

    /// The presents its threads made since it was made.
    pub fn presents(&self) -> Option<u64> {
        // SAFETY: the swapchain's own function with its handle.
        self.last_present_count.map(|f| unsafe { f(self.handle) })
    }
}

/// The frame generation context: the window's size it generates at, the largest render size
/// it takes, its provider's name, its video memory.
pub struct Generation {
    ctx: Ctx,
    pub display: (u32, u32),
    pub max_render: (u32, u32),
    pub format: vk::Format,
    pub provider: String,
    pub memory: u64,
}

// SAFETY: as `Swapchain`.
unsafe impl Send for Generation {}

/// One picture's inputs for frame generation's prepare: its depth and motion vectors (at
/// `render`, in GENERAL), the view as FSR's upscaler takes it, the camera's place and axes.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub depth: Img,
    pub motion: Img,
    pub render: (u32, u32),
    pub jitter: (f32, f32),
    pub mv_scale: (f32, f32),
    pub dt_ms: f32,
    pub reset: bool,
    pub near: f32,
    pub far: f32,
    pub fov_y: f32,
    pub pos: [f32; 3],
    pub up: [f32; 3],
    pub right: [f32; 3],
    pub fwd: [f32; 3],
}

pub struct FsrFg {
    _fg: Lib,
    _loader: Lib,
    create: PfnCreate,
    destroy: PfnDestroy,
    configure: PfnConfigure,
    query: PfnQuery,
    dispatch: PfnDispatch,
    device: vk::Device,
    pdev: vk::PhysicalDevice,
    gdpa: vk::PFN_vkGetDeviceProcAddr,
    pub signer: String,
    /// What happened to its library's imports (`dlss::below::route_lib`).
    pub routed: Vec<String>,
}

// SAFETY: its contexts are used from the presenter's thread only (AMD's rule: not thread-safe).
unsafe impl Send for FsrFg {}

impl FsrFg {
    /// The library from `dir` (its imports routed before anything of it runs) and the loader
    /// beside it, for this device.
    pub fn load(dir: &Path, instance: &ash::Instance, device: vk::Device, pdev: vk::PhysicalDevice) -> Result<FsrFg, String> {
        // (The library first, by its full path: the loader finds it loaded when it looks for
        // it beside itself, and its imports are routed before any of its code runs.)
        let fg = Lib::load(&dir.join(LIBRARY), &[AMD])?;
        let routed = super::dlss::below::route_lib(&fg);
        let loader = Lib::load(&dir.join("amd_fidelityfx_loader_vk.dll"), &[AMD])?;
        let create = loader.sym::<PfnCreate>("ffxCreateContext")?;
        let destroy = loader.sym::<PfnDestroy>("ffxDestroyContext")?;
        let configure = loader.sym::<PfnConfigure>("ffxConfigure")?;
        let query = loader.sym::<PfnQuery>("ffxQuery")?;
        let dispatch = loader.sym::<PfnDispatch>("ffxDispatch")?;
        DISPATCH.store(dispatch as usize, Relaxed);
        let gdpa = instance.fp_v1_0().get_device_proc_addr;
        let signer = fg.signer.clone();
        Ok(FsrFg { _fg: fg, _loader: loader, create, destroy, configure, query, dispatch, device, pdev, gdpa, signer, routed })
    }

    /// AMD's swapchain made for `ci` (the presenter's description; its own swapchain destroyed
    /// before, none to replace) on the queues `q`.
    pub fn make_swapchain(&self, ci: &vk::SwapchainCreateInfoKHR<'_>, q: &Queues, device: &ash::Device) -> Result<Swapchain, String> {
        let mut c = *ci;
        c.p_next = std::ptr::null();
        c.old_swapchain = vk::SwapchainKHR::null();
        // SAFETY: the description's pointers are cleared above or the caller's (none: one
        // family, exclusive), alive through the call.
        let c: vk::SwapchainCreateInfoKHR<'static> = unsafe { std::mem::transmute(c) };
        if q.game_shared {
            *GAME.lock().unwrap_or_else(|e| e.into_inner()) = Some((device.clone(), q.game.0));
        }
        let info = |(queue, family): (vk::Queue, u32), submit: Option<PfnSubmit>| QueueInfo { queue, family, submit };
        let mut sc = vk::SwapchainKHR::null();
        let mut version = Version { header: Header::new(CREATE_SC_VERSION_VK), version: SC_VK_VERSION };
        let mut desc = CreateSwapchainVk {
            header: Header::new(CREATE_SC_VK),
            pdev: self.pdev,
            device: self.device,
            swapchain: &mut sc,
            alloc: std::ptr::null(),
            ci: c,
            game: info(q.game, if q.game_shared { Some(game_submit) } else { None }),
            compute: info(q.compute, None),
            present: info(q.present, None),
            acquire: info(q.acquire, None),
        };
        desc.header.next = &mut version.header;
        let mut ctx: Ctx = std::ptr::null_mut();
        // SAFETY: the descriptions are alive through the call; the queues are the device's and
        // none of them is used by another thread during it (the game queue's own submissions
        // go through `game_submit` where it is shared).
        let r = unsafe { (self.create)(&mut ctx, &mut desc.header, std::ptr::null()) };
        if r != 0 || ctx.is_null() || sc == vk::SwapchainKHR::null() {
            return Err(format!("AMD's frame generation swapchain could not be made ({})", said(r)));
        }
        let mut fns = QuerySwapchainFns { header: Header::new(QUERY_SC_FUNCTIONS_VK), create: None, destroy: None, get_images: None, acquire: None, present: None, set_hdr: None, last_present_count: None };
        // SAFETY: a query on the context just made, its description alive through the call.
        let r = unsafe { (self.query)(&mut ctx, &mut fns.header) };
        let (Some(get_images), Some(acquire), Some(present)) = (fns.get_images, fns.acquire, fns.present) else {
            // SAFETY: the context just made, unused.
            unsafe { (self.destroy)(&mut ctx, std::ptr::null()) };
            return Err(format!("AMD's frame generation swapchain gave no replacement functions ({})", said(r)));
        };
        let mut usage = MemoryUsage::default();
        let mut qm = QueryMemory { header: Header::new(QUERY_SC_MEMORY_VK), usage: &mut usage };
        // SAFETY: as above.
        let memory = if unsafe { (self.query)(&mut ctx, &mut qm.header) } == 0 { usage.total } else { 0 };
        let hdr = ci.image_color_space == vk::ColorSpaceKHR::HDR10_ST2084_EXT;
        Ok(Swapchain { ctx, handle: sc, get_images, acquire, present, last_present_count: fns.last_present_count, destroy_sc: fns.destroy, memory, hdr, set_hdr: fns.set_hdr })
    }

    /// The frame generation context for the window's size `display` (the swapchain's `format`,
    /// `hdr` its colours HDR10), taking render sizes up to `max_render`.
    pub fn make_generation(&self, display: (u32, u32), max_render: (u32, u32), format: vk::Format, hdr: bool) -> Result<Generation, String> {
        let f = surface_format(format);
        if f == 0 {
            return Err(format!("FSR has no format for {format:?}"));
        }
        let mut be = CreateBackendVk { header: Header::new(CREATE_BACKEND_VK), ctx: DeviceContext { device: self.device, pdev: self.pdev, gdpa: self.gdpa } };
        let mut version = Version { header: Header::new(CREATE_FG_VERSION), version: FG_VERSION };
        version.header.next = &mut be.header;
        let flags = FG_DEPTH_INVERTED | if hdr { FG_HIGH_DYNAMIC_RANGE } else { 0 };
        let mut cd = CreateFg { header: Header::new(CREATE_FG), flags, display: Dims { width: display.0, height: display.1 }, max_render: Dims { width: max_render.0, height: max_render.1 }, format: f };
        cd.header.next = &mut version.header;
        let mut ctx: Ctx = std::ptr::null_mut();
        // SAFETY: the descriptions are alive through the call; the device is this one.
        let r = unsafe { (self.create)(&mut ctx, &mut cd.header, std::ptr::null()) };
        if r != 0 || ctx.is_null() {
            return Err(format!("FSR's frame generation context could not be made for {}x{} ({})", display.0, display.1, said(r)));
        }
        let mut pv = QueryProvider { header: Header::new(QUERY_PROVIDER_VERSION), id: 0, name: std::ptr::null() };
        // SAFETY: a query on the context just made.
        let provider = if unsafe { (self.query)(&mut ctx, &mut pv.header) } == 0 && !pv.name.is_null() {
            // SAFETY: the API's NUL-terminated name, kept by it for the context's life.
            unsafe { CStr::from_ptr(pv.name) }.to_string_lossy().into_owned()
        } else {
            "FSR frame generation (its version not given)".into()
        };
        let mut usage = MemoryUsage::default();
        let mut qm = QueryMemory { header: Header::new(QUERY_FG_MEMORY), usage: &mut usage };
        // SAFETY: as above.
        let memory = if unsafe { (self.query)(&mut ctx, &mut qm.header) } == 0 { usage.total } else { 0 };
        Ok(Generation { ctx, display, max_render, format, provider, memory })
    }

    /// One picture's frame generation, before its present on `sc`: the context configured for
    /// frame `id` (generating where `frame` gives the picture's inputs, the HUD-less picture
    /// `hudless` at the window's size in GENERAL, `rect` the window's part the picture fills),
    /// then the prepare recorded into `cmd` (the presenter's command buffer of that picture,
    /// submitted before the present).
    pub fn frame(&self, g: &Generation, sc: &Swapchain, cmd: vk::CommandBuffer, id: u64, frame: Option<&Frame>, hudless: Option<&Img>, rect: (u32, u32, u32, u32)) -> Result<(), String> {
        let mut ctx = g.ctx;
        let hl = match hudless {
            Some(h) => res(h, false)?,
            None => Res::default(),
        };
        let c = ConfigureFg {
            header: Header::new(CONFIGURE_FG),
            swapchain: sc.handle.as_raw() as *mut c_void,
            present_cb: None,
            present_ctx: std::ptr::null_mut(),
            fg_cb: Some(dispatch_fg),
            fg_ctx: g.ctx,
            enabled: frame.is_some(),
            allow_async: false,
            hudless: hl,
            flags: 0,
            only_generated: false,
            rect: Rect { left: rect.0 as i32, top: rect.1 as i32, width: rect.2 as i32, height: rect.3 as i32 },
            frame_id: id,
        };
        // SAFETY: the description is alive through the call; the context is used by this thread
        // only.
        let r = unsafe { (self.configure)(&mut ctx, &c.header) };
        if r != 0 {
            return Err(format!("FSR's frame generation not configured for frame {id} ({})", said(r)));
        }
        let Some(f) = frame else { return Ok(()) };
        let mut depth = res(&f.depth, false)?;
        depth.state = STATE_UNORDERED_ACCESS;
        let mut motion = res(&f.motion, false)?;
        motion.state = STATE_UNORDERED_ACCESS;
        let p = PrepareV2 {
            header: Header::new(PREPARE_V2),
            frame_id: id,
            flags: 0,
            cmd,
            render: Dims { width: f.render.0, height: f.render.1 },
            jitter: [f.jitter.0, f.jitter.1],
            mv_scale: [f.mv_scale.0, f.mv_scale.1],
            dt_ms: f.dt_ms.clamp(1.0, 100.0),
            reset: f.reset,
            near: f.near,
            far: f.far,
            fov_y: f.fov_y,
            meters: 1.0,
            depth,
            motion,
            pos: f.pos,
            up: f.up,
            right: f.right,
            fwd: f.fwd,
        };
        // SAFETY: as above; the images are the presenter's slots, alive until the command buffer
        // is done.
        let r = unsafe { (self.dispatch)(&mut ctx, &p.header) };
        if r != 0 {
            return Err(format!("FSR's frame generation prepare failed for frame {id} ({})", said(r)));
        }
        Ok(())
    }

    /// The swapchain's presents waited for (its threads idle).
    pub fn wait_presents(&self, sc: &Swapchain) -> Result<(), String> {
        let mut ctx = sc.ctx;
        let w = WaitForPresents { header: Header::new(WAIT_FOR_PRESENTS_VK) };
        // SAFETY: the description is alive through the call; the context is this thread's.
        let r = unsafe { (self.dispatch)(&mut ctx, &w.header) };
        if r != 0 {
            return Err(format!("its presents not waited for ({})", said(r)));
        }
        Ok(())
    }

    /// The frame generation context ended, AMD's order: the swapchain's presents waited for,
    /// generation off and its callbacks and HUD-less picture taken back, the swapchain's UI
    /// emptied, the context destroyed (the swapchain then presents the pictures alone).
    /// Problems met, for the log.
    pub fn end_generation(&self, g: Generation, sc: &Swapchain) -> Vec<String> {
        let mut out = Vec::new();
        if let Err(e) = self.wait_presents(sc) {
            out.push(e);
        }
        let mut ctx = g.ctx;
        let c = ConfigureFg {
            header: Header::new(CONFIGURE_FG),
            swapchain: sc.handle.as_raw() as *mut c_void,
            present_cb: None,
            present_ctx: std::ptr::null_mut(),
            fg_cb: None,
            fg_ctx: std::ptr::null_mut(),
            enabled: false,
            allow_async: false,
            hudless: Res::default(),
            flags: 0,
            only_generated: false,
            rect: Rect::default(),
            frame_id: 0,
        };
        // SAFETY: the descriptions are alive through the calls; the contexts are this thread's.
        let r = unsafe { (self.configure)(&mut ctx, &c.header) };
        if r != 0 {
            out.push(format!("frame generation not turned off ({})", said(r)));
        }
        let ui = RegisterUi { header: Header::new(REGISTER_UI_VK), ui: Res::default(), flags: 0 };
        let mut sctx = sc.ctx;
        let r = unsafe { (self.configure)(&mut sctx, &ui.header) };
        if r != 0 {
            out.push(format!("the swapchain's UI not emptied ({})", said(r)));
        }
        let r = unsafe { (self.destroy)(&mut ctx, std::ptr::null()) };
        if r != 0 {
            out.push(format!("the frame generation context not destroyed ({})", said(r)));
        }
        out
    }

    /// AMD's swapchain ended: its presents waited for, its context destroyed (its swapchain with
    /// it). Problems met, for the log.
    pub fn end_swapchain(&self, sc: Swapchain) -> Vec<String> {
        let mut out = Vec::new();
        if let Err(e) = self.wait_presents(&sc) {
            out.push(e);
        }
        let mut ctx = sc.ctx;
        // SAFETY: the context is this thread's, its presents done.
        let r = unsafe { (self.destroy)(&mut ctx, std::ptr::null()) };
        if r != 0 {
            out.push(format!("its context not destroyed ({})", said(r)));
        }
        // (The swapchain itself, and the window's real swapchain under it, only now: without this
        // the window keeps AMD's swapchain and the next one made for it fails, 2026-12-11. Its last
        // argument is unused, AMD's docs say.)
        match sc.destroy_sc {
            // SAFETY: the swapchain this context made, its context destroyed, nothing presenting.
            Some(d) => unsafe { d(self.device, sc.handle, std::ptr::null(), std::ptr::null_mut()) },
            None => out.push("no replacement of vkDestroySwapchainKHR given: its swapchain left to the device's end".into()),
        }
        *GAME.lock().unwrap_or_else(|e| e.into_inner()) = None;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The structures' sizes and fields' offsets as the headers' C layout gives them (x64).
    #[test]
    fn layouts() {
        use std::mem::{offset_of, size_of};
        assert_eq!(size_of::<CreateFg>(), 40);
        assert_eq!(size_of::<Version>(), 24);
        assert_eq!(offset_of!(ConfigureFg, enabled), 56);
        assert_eq!(offset_of!(ConfigureFg, allow_async), 57);
        assert_eq!(offset_of!(ConfigureFg, hudless), 64);
        assert_eq!(offset_of!(ConfigureFg, flags), 112);
        assert_eq!(offset_of!(ConfigureFg, only_generated), 116);
        assert_eq!(offset_of!(ConfigureFg, rect), 120);
        assert_eq!(offset_of!(ConfigureFg, frame_id), 136);
        assert_eq!(size_of::<ConfigureFg>(), 144);
        assert_eq!(offset_of!(PrepareV2, cmd), 32);
        assert_eq!(offset_of!(PrepareV2, render), 40);
        assert_eq!(offset_of!(PrepareV2, dt_ms), 64);
        assert_eq!(offset_of!(PrepareV2, reset), 68);
        assert_eq!(offset_of!(PrepareV2, near), 72);
        assert_eq!(offset_of!(PrepareV2, depth), 88);
        assert_eq!(offset_of!(PrepareV2, motion), 136);
        assert_eq!(offset_of!(PrepareV2, pos), 184);
        assert_eq!(size_of::<PrepareV2>(), 232);
        assert_eq!(size_of::<QueueInfo>(), 24);
        assert_eq!(size_of::<vk::SwapchainCreateInfoKHR<'static>>(), 104);
        assert_eq!(offset_of!(CreateSwapchainVk, ci), 48);
        assert_eq!(offset_of!(CreateSwapchainVk, game), 152);
        assert_eq!(offset_of!(CreateSwapchainVk, acquire), 224);
        assert_eq!(size_of::<CreateSwapchainVk>(), 248);
        assert_eq!(size_of::<QuerySwapchainFns>(), 16 + 7 * 8);
        assert_eq!(size_of::<RegisterUi>(), 16 + 48 + 8);
    }
}
