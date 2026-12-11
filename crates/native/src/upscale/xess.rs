//! XeSS: Intel's XeSS-SR (`libxess.dll` from the upscalers folder, signed by Intel) through its
//! Vulkan interface. Native's own declarations of the C interface (the SDK's xess.h and
//! xess_vk.h read for interface facts only). The device's needs are asked once the physical
//! device is picked (`device_needs`, `Gpu::new_with`'s asks); a context is made for each output
//! size and quality (`ensure`), and each evaluation is recorded into the executor's command
//! buffer with the layouts XeSS wants around it (`record`). docs/NATIVE-UPSCALERS.md "XeSS".

use super::lib::Lib;
use super::{Eval, Img, Mode};
use crate::gpu::{self, Needs};
use ash::vk;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;
use std::sync::Mutex;

/// A context of the library's.
type Ctx = *mut c_void;
/// The library's result: 0 success, above warnings, below errors.
type XResult = i32;

const OK: XResult = 0;
const WARNING_OLD_DRIVER: XResult = 2;

/// The quality settings (`xess_quality_settings_t`).
const Q_ULTRA_PERFORMANCE: i32 = 100;
const Q_PERFORMANCE: i32 = 101;
const Q_BALANCED: i32 = 102;
const Q_QUALITY: i32 = 103;
const Q_AA: i32 = 106;

/// The initialization flags (`xess_init_flags_t`).
const FLAG_INVERTED_DEPTH: u32 = 1 << 1;
const FLAG_EXPOSURE_SCALE_TEXTURE: u32 = 1 << 2;
const FLAG_RESPONSIVE_PIXEL_MASK: u32 = 1 << 3;
const FLAG_ENABLE_AUTOEXPOSURE: u32 = 1 << 8;

/// The logging levels (`xess_logging_level_t`).
const LOG_WARNING: i32 = 2;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct X2d {
    x: u32,
    y: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Version {
    major: u16,
    minor: u16,
    patch: u16,
    reserved: u16,
}

/// `xess_vk_image_view_info` (packed to 8: 48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ViewInfo {
    view: vk::ImageView,
    image: vk::Image,
    range: vk::ImageSubresourceRange,
    format: vk::Format,
    width: u32,
    height: u32,
}

/// `xess_vk_execute_params_t` (360 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ExecuteParams {
    color: ViewInfo,
    velocity: ViewInfo,
    depth: ViewInfo,
    exposure: ViewInfo,
    mask: ViewInfo,
    output: ViewInfo,
    jitter_x: f32,
    jitter_y: f32,
    exposure_scale: f32,
    reset_history: u32,
    input_width: u32,
    input_height: u32,
    input_color_base: X2d,
    input_motion_base: X2d,
    input_depth_base: X2d,
    input_mask_base: X2d,
    reserved0: X2d,
    output_color_base: X2d,
}

/// `xess_vk_init_params_t` (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct InitParams {
    output: X2d,
    quality: i32,
    flags: u32,
    creation_node_mask: u32,
    visible_node_mask: u32,
    temp_buffer_heap: vk::DeviceMemory,
    buffer_heap_offset: u64,
    temp_texture_heap: vk::DeviceMemory,
    texture_heap_offset: u64,
    pipeline_cache: vk::PipelineCache,
}

type PfnGetVersion = unsafe extern "C" fn(*mut Version) -> XResult;
type PfnInstanceExts = unsafe extern "C" fn(*mut u32, *mut *const *const c_char, *mut u32) -> XResult;
type PfnDeviceExts = unsafe extern "C" fn(vk::Instance, vk::PhysicalDevice, *mut u32, *mut *const *const c_char) -> XResult;
type PfnDeviceFeatures = unsafe extern "C" fn(vk::Instance, vk::PhysicalDevice, *mut *mut c_void) -> XResult;
type PfnCreate = unsafe extern "C" fn(vk::Instance, vk::PhysicalDevice, vk::Device, *mut Ctx) -> XResult;
type PfnBuild = unsafe extern "C" fn(Ctx, vk::PipelineCache, bool, u32) -> XResult;
type PfnInit = unsafe extern "C" fn(Ctx, *const InitParams) -> XResult;
type PfnExecute = unsafe extern "C" fn(Ctx, vk::CommandBuffer, *const ExecuteParams) -> XResult;
type PfnOptimal = unsafe extern "C" fn(Ctx, *const X2d, i32, *mut X2d, *mut X2d, *mut X2d) -> XResult;
type PfnDestroy = unsafe extern "C" fn(Ctx) -> XResult;
type PfnSetScale = unsafe extern "C" fn(Ctx, f32, f32) -> XResult;
type PfnSetFloat = unsafe extern "C" fn(Ctx, f32) -> XResult;
type PfnLogCb = unsafe extern "C" fn(*const c_char, i32);
type PfnSetLogging = unsafe extern "C" fn(Ctx, i32, PfnLogCb) -> XResult;
type PfnIsOptimal = unsafe extern "C" fn(Ctx) -> XResult;

/// The signer Intel's library carries.
const INTEL: &str = "Intel Corporation";

/// The library's messages (its logging callback, the warnings and errors), taken by the
/// runtime's log (`take_messages`).
static MESSAGES: Mutex<Vec<String>> = Mutex::new(Vec::new());

unsafe extern "C" fn on_log(message: *const c_char, level: i32) {
    if message.is_null() {
        return;
    }
    // SAFETY: the library's NUL-terminated message, read during the call.
    let m = unsafe { CStr::from_ptr(message) }.to_string_lossy().into_owned();
    if let Ok(mut v) = MESSAGES.lock()
        && v.len() < 256
    {
        v.push(format!("[{}] {m}", if level >= 3 { "error" } else { "warning" }));
    }
}

/// The library's messages since the last call.
pub fn take_messages() -> Vec<String> {
    MESSAGES.lock().map(|mut m| std::mem::take(&mut *m)).unwrap_or_default()
}

fn quality(mode: Mode) -> i32 {
    match mode {
        Mode::NativeAa => Q_AA,
        Mode::Quality => Q_QUALITY,
        Mode::Balanced => Q_BALANCED,
        Mode::Performance => Q_PERFORMANCE,
        Mode::UltraPerformance => Q_ULTRA_PERFORMANCE,
    }
}

// ---- XeSS's Vulkan functions through native's ----
//
// libxess loads vulkan-1.dll itself and takes its functions by name, the queue functions among
// them: it submits work of its own (its guide: the upload of its data while a context is made)
// to a queue of the device it is given. Vulkan has the host keep a queue's calls apart (external
// synchronization), which native does with its queue lock (`gpu::queue_lock`). libxess's import
// of GetProcAddress is pointed at `x_gpa`, which hands it native's wrappers of the queue
// functions: its submissions under native's queue lock, its waits for a queue to empty made with
// a fence (no lock held while the GPU works), the queues it takes and its first calls logged.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

static REAL_GPA: AtomicUsize = AtomicUsize::new(0);
static REAL_GIPA: AtomicUsize = AtomicUsize::new(0);
static REAL_GDPA: AtomicUsize = AtomicUsize::new(0);
/// The device XeSS took a queue of (its waits' fences are made on it).
static X_DEVICE: AtomicU64 = AtomicU64::new(0);
/// The functions wrapped, the real ones XeSS was given them for, the calls through each.
const WRAPPED: [&[u8]; 8] = [b"vkGetDeviceQueue", b"vkGetDeviceQueue2", b"vkQueueSubmit", b"vkQueueSubmit2", b"vkQueueSubmit2KHR", b"vkQueueWaitIdle", b"vkQueueBindSparse", b"vkDeviceWaitIdle"];
static REAL: [AtomicUsize; 8] = [const { AtomicUsize::new(0) }; 8];
static CALLS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
/// The calls logged of each wrapper.
const CALLS_LOGGED: u64 = 6;

fn wrapper(i: usize) -> usize {
    match i {
        0 => x_get_queue as *const () as usize,
        1 => x_get_queue2 as *const () as usize,
        2 => x_submit as *const () as usize,
        3 => x_submit2 as *const () as usize,
        4 => x_submit2_khr as *const () as usize,
        5 => x_wait_idle as *const () as usize,
        6 => x_bind_sparse as *const () as usize,
        _ => x_device_wait_idle as *const () as usize,
    }
}

/// A call through wrapper `i` counted: true for the first `CALLS_LOGGED`.
fn first(i: usize) -> bool {
    CALLS[i].fetch_add(1, Relaxed) < CALLS_LOGGED
}

fn note(m: String) {
    if let Ok(mut v) = MESSAGES.lock()
        && v.len() < 256
    {
        v.push(m);
    }
}

fn thread_said() -> String {
    // SAFETY: no arguments.
    let id = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
    match std::thread::current().name() {
        Some(n) => format!("on {n}, thread {id}"),
        None => format!("on a thread of XeSS's own, {id}"),
    }
}

fn queue_said(q: vk::Queue) -> String {
    use ash::vk::Handle;
    gpu::queue_name(q).map_or_else(|| format!("a queue native does not use ({:#x})", q.as_raw()), |n| n.to_string())
}

/// The function XeSS gets for `n` (`f` the real one): native's wrapper where it is one of
/// `WRAPPED` (the real one kept for it; the device's own where XeSS asks the device).
fn route(n: &[u8], f: usize, device: bool) -> usize {
    match n {
        b"vkGetInstanceProcAddr" => {
            REAL_GIPA.store(f, Relaxed);
            x_gipa as *const () as usize
        }
        b"vkGetDeviceProcAddr" => {
            REAL_GDPA.store(f, Relaxed);
            x_gdpa as *const () as usize
        }
        _ => match WRAPPED.iter().position(|w| *w == n) {
            Some(i) => {
                if device || REAL[i].load(Relaxed) == 0 {
                    REAL[i].store(f, Relaxed);
                }
                wrapper(i)
            }
            None => f,
        },
    }
}

type Gpa = unsafe extern "system" fn(windows_sys::Win32::Foundation::HMODULE, *const u8) -> windows_sys::Win32::Foundation::FARPROC;

unsafe extern "system" fn x_gpa(m: windows_sys::Win32::Foundation::HMODULE, name: *const u8) -> windows_sys::Win32::Foundation::FARPROC {
    // SAFETY: KERNEL32's GetProcAddress, kept before the import was pointed here.
    let real: Gpa = unsafe { std::mem::transmute::<usize, Gpa>(REAL_GPA.load(Relaxed)) };
    let f = unsafe { real(m, name) };
    // (A name, not an ordinal: an address above 0xffff.)
    match f {
        Some(fp) if (name as usize) >> 16 != 0 => {
            // SAFETY: the caller's NUL-terminated name; the address routed is a function of the
            // name's type.
            let n = unsafe { CStr::from_ptr(name as *const c_char) }.to_bytes();
            Some(unsafe { std::mem::transmute::<usize, unsafe extern "system" fn() -> isize>(route(n, fp as usize, false)) })
        }
        _ => f,
    }
}

unsafe extern "system" fn x_gipa(i: vk::Instance, name: *const c_char) -> vk::PFN_vkVoidFunction {
    // SAFETY: the loader's vkGetInstanceProcAddr as XeSS took it.
    let real: vk::PFN_vkGetInstanceProcAddr = unsafe { std::mem::transmute::<usize, vk::PFN_vkGetInstanceProcAddr>(REAL_GIPA.load(Relaxed)) };
    let f = unsafe { real(i, name) };
    match f {
        // SAFETY: as `x_gpa`.
        Some(fp) if !name.is_null() => Some(unsafe { std::mem::transmute::<usize, unsafe extern "system" fn()>(route(CStr::from_ptr(name).to_bytes(), fp as usize, false)) }),
        _ => f,
    }
}

unsafe extern "system" fn x_gdpa(d: vk::Device, name: *const c_char) -> vk::PFN_vkVoidFunction {
    // SAFETY: the loader's vkGetDeviceProcAddr as XeSS took it.
    let real: vk::PFN_vkGetDeviceProcAddr = unsafe { std::mem::transmute::<usize, vk::PFN_vkGetDeviceProcAddr>(REAL_GDPA.load(Relaxed)) };
    let f = unsafe { real(d, name) };
    match f {
        // SAFETY: as `x_gpa`.
        Some(fp) if !name.is_null() => Some(unsafe { std::mem::transmute::<usize, unsafe extern "system" fn()>(route(CStr::from_ptr(name).to_bytes(), fp as usize, true)) }),
        _ => f,
    }
}

unsafe extern "system" fn x_get_queue(d: vk::Device, family: u32, index: u32, q: *mut vk::Queue) {
    use ash::vk::Handle;
    // SAFETY: the real function XeSS was given this wrapper for, of its type.
    let real: vk::PFN_vkGetDeviceQueue = unsafe { std::mem::transmute::<usize, vk::PFN_vkGetDeviceQueue>(REAL[0].load(Relaxed)) };
    unsafe { real(d, family, index, q) };
    X_DEVICE.store(d.as_raw(), Relaxed);
    if first(0) {
        let got = if q.is_null() { vk::Queue::null() } else { unsafe { *q } };
        note(format!("[native] XeSS takes the queue of family {family}, index {index}: {} ({})", queue_said(got), thread_said()));
    }
}

unsafe extern "system" fn x_get_queue2(d: vk::Device, info: *const vk::DeviceQueueInfo2<'static>, q: *mut vk::Queue) {
    use ash::vk::Handle;
    // SAFETY: as `x_get_queue`.
    let real: vk::PFN_vkGetDeviceQueue2 = unsafe { std::mem::transmute::<usize, vk::PFN_vkGetDeviceQueue2>(REAL[1].load(Relaxed)) };
    unsafe { real(d, info, q) };
    X_DEVICE.store(d.as_raw(), Relaxed);
    if first(1) && !info.is_null() {
        let got = if q.is_null() { vk::Queue::null() } else { unsafe { *q } };
        let i = unsafe { &*info };
        note(format!("[native] XeSS takes the queue of family {}, index {} (vkGetDeviceQueue2): {} ({})", i.queue_family_index, i.queue_index, queue_said(got), thread_said()));
    }
}

/// `real` called under native's queue lock, the call logged where it is among the first.
fn locked<T: std::fmt::Debug>(i: usize, q: vk::Queue, what: &str, real: impl FnOnce() -> T) -> T {
    let t = std::time::Instant::now();
    let r = {
        let _g = gpu::queue_lock();
        let waited = t.elapsed();
        let r = real();
        (r, waited)
    };
    if first(i) {
        note(format!("[native] XeSS's {what} to {} ({}): {:?}, after {:.2} ms for native's queue lock", queue_said(q), thread_said(), r.0, r.1.as_secs_f64() * 1e3));
    }
    r.0
}

unsafe extern "system" fn x_submit(q: vk::Queue, n: u32, s: *const vk::SubmitInfo<'static>, f: vk::Fence) -> vk::Result {
    // SAFETY: as `x_get_queue`; XeSS's arguments as given.
    let real: vk::PFN_vkQueueSubmit = unsafe { std::mem::transmute::<usize, vk::PFN_vkQueueSubmit>(REAL[2].load(Relaxed)) };
    locked(2, q, &format!("vkQueueSubmit of {n}"), || unsafe { real(q, n, s, f) })
}

unsafe extern "system" fn x_submit2(q: vk::Queue, n: u32, s: *const vk::SubmitInfo2<'static>, f: vk::Fence) -> vk::Result {
    // SAFETY: as `x_submit`.
    let real: vk::PFN_vkQueueSubmit2 = unsafe { std::mem::transmute::<usize, vk::PFN_vkQueueSubmit2>(REAL[3].load(Relaxed)) };
    locked(3, q, &format!("vkQueueSubmit2 of {n}"), || unsafe { real(q, n, s, f) })
}

unsafe extern "system" fn x_submit2_khr(q: vk::Queue, n: u32, s: *const vk::SubmitInfo2<'static>, f: vk::Fence) -> vk::Result {
    // SAFETY: as `x_submit`.
    let real: vk::PFN_vkQueueSubmit2 = unsafe { std::mem::transmute::<usize, vk::PFN_vkQueueSubmit2>(REAL[4].load(Relaxed)) };
    locked(4, q, &format!("vkQueueSubmit2KHR of {n}"), || unsafe { real(q, n, s, f) })
}

unsafe extern "system" fn x_bind_sparse(q: vk::Queue, n: u32, b: *const vk::BindSparseInfo<'static>, f: vk::Fence) -> vk::Result {
    // SAFETY: as `x_submit`.
    let real: vk::PFN_vkQueueBindSparse = unsafe { std::mem::transmute::<usize, vk::PFN_vkQueueBindSparse>(REAL[6].load(Relaxed)) };
    locked(6, q, &format!("vkQueueBindSparse of {n}"), || unsafe { real(q, n, b, f) })
}

/// XeSS's wait for a queue to empty: an empty submission with a fence under native's queue lock,
/// then the fence waited for without it (native's submissions go on meanwhile; a wait under the
/// lock could wait for work that only a later submission of native's lets finish).
unsafe extern "system" fn x_wait_idle(q: vk::Queue) -> vk::Result {
    use ash::vk::Handle;
    let d = vk::Device::from_raw(X_DEVICE.load(Relaxed));
    let gdpa = REAL_GDPA.load(Relaxed);
    let get = |n: &CStr| -> usize {
        if gdpa == 0 || d == vk::Device::null() {
            return 0;
        }
        // SAFETY: the loader's vkGetDeviceProcAddr with XeSS's device.
        let g: vk::PFN_vkGetDeviceProcAddr = unsafe { std::mem::transmute::<usize, vk::PFN_vkGetDeviceProcAddr>(gdpa) };
        unsafe { g(d, n.as_ptr()) }.map_or(0, |f| f as usize)
    };
    let (create, wait, destroy, submit) = (get(c"vkCreateFence"), get(c"vkWaitForFences"), get(c"vkDestroyFence"), get(c"vkQueueSubmit"));
    let t = std::time::Instant::now();
    if create == 0 || wait == 0 || destroy == 0 || submit == 0 {
        // SAFETY: as `x_get_queue`.
        let real: vk::PFN_vkQueueWaitIdle = unsafe { std::mem::transmute::<usize, vk::PFN_vkQueueWaitIdle>(REAL[5].load(Relaxed)) };
        return locked(5, q, "vkQueueWaitIdle (under the lock: no device known)", || unsafe { real(q) });
    }
    // SAFETY: the device's own functions of these types; the fence is made, waited for and
    // destroyed here.
    let r = unsafe {
        let create: vk::PFN_vkCreateFence = std::mem::transmute::<usize, vk::PFN_vkCreateFence>(create);
        let wait: vk::PFN_vkWaitForFences = std::mem::transmute::<usize, vk::PFN_vkWaitForFences>(wait);
        let destroy: vk::PFN_vkDestroyFence = std::mem::transmute::<usize, vk::PFN_vkDestroyFence>(destroy);
        let submit: vk::PFN_vkQueueSubmit = std::mem::transmute::<usize, vk::PFN_vkQueueSubmit>(submit);
        let mut fence = vk::Fence::null();
        let ci = vk::FenceCreateInfo::default();
        match create(d, &ci, std::ptr::null(), &mut fence) {
            vk::Result::SUCCESS => {
                let r = {
                    let _g = gpu::queue_lock();
                    submit(q, 0, std::ptr::null(), fence)
                };
                let r = if r == vk::Result::SUCCESS { wait(d, 1, &fence, vk::TRUE, u64::MAX) } else { r };
                destroy(d, fence, std::ptr::null());
                r
            }
            e => e,
        }
    };
    if first(5) {
        note(format!("[native] XeSS's vkQueueWaitIdle on {} ({}): {r:?} in {:.2} ms (a fence of native's)", queue_said(q), thread_said(), t.elapsed().as_secs_f64() * 1e3));
    }
    r
}

/// XeSS's wait for the whole device, logged (as it is: native's submissions are not held off).
unsafe extern "system" fn x_device_wait_idle(d: vk::Device) -> vk::Result {
    // SAFETY: as `x_get_queue`.
    let real: vk::PFN_vkDeviceWaitIdle = unsafe { std::mem::transmute::<usize, vk::PFN_vkDeviceWaitIdle>(REAL[7].load(Relaxed)) };
    let t = std::time::Instant::now();
    let r = unsafe { real(d) };
    if first(7) {
        note(format!("[native] XeSS's vkDeviceWaitIdle ({}): {r:?} in {:.2} ms", thread_said(), t.elapsed().as_secs_f64() * 1e3));
    }
    r
}

/// The library, loaded before the instance is made (its instance's needs, `instance_needs`, and
/// its device's, `device_needs`, are asked of it then).
pub struct XessLib {
    _lib: Lib,
    get_version: PfnGetVersion,
    instance_exts: PfnInstanceExts,
    device_exts: PfnDeviceExts,
    device_features: PfnDeviceFeatures,
    create: PfnCreate,
    build: PfnBuild,
    init: PfnInit,
    execute: PfnExecute,
    optimal: PfnOptimal,
    destroy: PfnDestroy,
    set_velocity_scale: PfnSetScale,
    set_max_mask: PfnSetFloat,
    set_logging: PfnSetLogging,
    is_optimal: PfnIsOptimal,
    pub signer: String,
}

// SAFETY: the library's functions are called under its own rules: its contexts from one thread
// at a time (the executor's), the needs' queries before the device is made.
unsafe impl Send for XessLib {}
unsafe impl Sync for XessLib {}

impl XessLib {
    /// `libxess.dll` from `dir`, signed by Intel.
    pub fn load(dir: &Path) -> Result<XessLib, String> {
        let lib = Lib::load(&dir.join("libxess.dll"), &[INTEL])?;
        // (Its Vulkan functions through native's, before it takes any: "XeSS's Vulkan functions
        // through native's" above.)
        REAL_GPA.store(windows_sys::Win32::System::LibraryLoader::GetProcAddress as *const () as usize, Relaxed);
        // SAFETY: `x_gpa` has GetProcAddress's signature; no thread of the library runs yet.
        match unsafe { lib.patch_import("KERNEL32.dll", "GetProcAddress", x_gpa as *const () as usize) } {
            Ok(old) => REAL_GPA.store(old, Relaxed),
            Err(e) => note(format!("[native] XeSS's Vulkan functions are its own (not routed through native's): {e}")),
        }
        Ok(XessLib {
            get_version: lib.sym("xessGetVersion")?,
            instance_exts: lib.sym("xessVKGetRequiredInstanceExtensions")?,
            device_exts: lib.sym("xessVKGetRequiredDeviceExtensions")?,
            device_features: lib.sym("xessVKGetRequiredDeviceFeatures")?,
            create: lib.sym("xessVKCreateContext")?,
            build: lib.sym("xessVKBuildPipelines")?,
            init: lib.sym("xessVKInit")?,
            execute: lib.sym("xessVKExecute")?,
            optimal: lib.sym("xessGetOptimalInputResolution")?,
            destroy: lib.sym("xessDestroyContext")?,
            set_velocity_scale: lib.sym("xessSetVelocityScale")?,
            set_max_mask: lib.sym("xessSetMaxResponsiveMaskValue")?,
            set_logging: lib.sym("xessSetLoggingCallback")?,
            is_optimal: lib.sym("xessIsOptimalDriver")?,
            signer: lib.signer.clone(),
            _lib: lib,
        })
    }

    /// The library's version (as "2.1.0").
    pub fn version(&self) -> String {
        let mut v = Version::default();
        // SAFETY: the library fills the structure it is given.
        match unsafe { (self.get_version)(&mut v) } {
            OK => format!("{}.{}.{}", v.major, v.minor, v.patch),
            r => format!("unknown (result {r})"),
        }
    }

    /// The instance extensions XeSS needs and the Vulkan version it asks for at least.
    pub fn instance_needs(&self) -> Result<(Vec<CString>, u32), String> {
        let (mut n, mut names, mut api) = (0u32, std::ptr::null(), 0u32);
        // SAFETY: the library hands back its own array of `n` NUL-terminated names.
        let r = unsafe { (self.instance_exts)(&mut n, &mut names, &mut api) };
        if r != OK {
            return Err(format!("XeSS's instance extensions not given (result {r})"));
        }
        Ok((unsafe { names_of(n, names) }, api))
    }

    /// The device extensions and features XeSS needs on `pdev` (its feature chain read
    /// structure by structure: one native does not know refuses XeSS on this device).
    pub fn device_needs(&self, instance: vk::Instance, pdev: vk::PhysicalDevice) -> Result<Needs, String> {
        let (mut n, mut names) = (0u32, std::ptr::null());
        // SAFETY: as `instance_needs`, for the instance and physical device given.
        let r = unsafe { (self.device_exts)(instance, pdev, &mut n, &mut names) };
        if r != OK {
            return Err(format!("XeSS's device extensions not given (result {r})"));
        }
        let mut need = Needs { exts: unsafe { names_of(n, names) }, ..Needs::default() };
        let mut chain: *mut c_void = std::ptr::null_mut();
        // SAFETY: with no chain given, the library builds one of its own (its memory) and hands
        // it back; it is only read here.
        let r = unsafe { (self.device_features)(instance, pdev, &mut chain) };
        if r != OK {
            return Err(format!("XeSS's device features not given (result {r})"));
        }
        let mut p = chain as *const vk::BaseInStructure<'static>;
        let mut seen = 0;
        while !p.is_null() {
            seen += 1;
            if seen > 64 {
                return Err("XeSS's feature chain does not end".into());
            }
            // SAFETY: each structure of the library's chain begins with its type and next.
            let s = unsafe { &*p };
            match s.s_type {
                vk::StructureType::PHYSICAL_DEVICE_FEATURES_2 => {
                    // SAFETY: its type says what it is.
                    let mut f = unsafe { *(p as *const vk::PhysicalDeviceFeatures2<'static>) }.features;
                    need.features10.extend(on_names(gpu::bools10(&mut f), &gpu::FEATURES10));
                }
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_FEATURES => {
                    let f = unsafe { &*(p as *const vk::PhysicalDeviceVulkan11Features<'static>) };
                    if f.storage_buffer16_bit_access | f.uniform_and_storage_buffer16_bit_access | f.storage_push_constant16 | f.storage_input_output16 | f.multiview | f.multiview_geometry_shader | f.multiview_tessellation_shader | f.variable_pointers_storage_buffer | f.variable_pointers | f.protected_memory | f.sampler_ycbcr_conversion != 0 {
                        return Err("XeSS asks for Vulkan 1.1 features native does not turn on".into());
                    }
                    if f.shader_draw_parameters != 0 {
                        return Err("XeSS asks for shaderDrawParameters, which native turns on only where offered".into());
                    }
                }
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => {
                    let mut f = unsafe { *(p as *const vk::PhysicalDeviceVulkan12Features<'static>) };
                    need.features12.extend(on_names(gpu::bools12(&mut f), &gpu::FEATURES12));
                }
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES => {
                    let mut f = unsafe { *(p as *const vk::PhysicalDeviceVulkan13Features<'static>) };
                    need.features13.extend(on_names(gpu::bools13(&mut f), &gpu::FEATURES13));
                }
                vk::StructureType::PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES => {
                    let f = unsafe { &*(p as *const vk::PhysicalDeviceShaderFloat16Int8Features<'static>) };
                    if f.shader_float16 != 0 {
                        need.features12.push("shaderFloat16".into());
                    }
                    if f.shader_int8 != 0 {
                        need.features12.push("shaderInt8".into());
                    }
                }
                vk::StructureType::PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES => {
                    let f = unsafe { &*(p as *const vk::PhysicalDeviceShaderIntegerDotProductFeatures<'static>) };
                    if f.shader_integer_dot_product != 0 {
                        need.features13.push("shaderIntegerDotProduct".into());
                    }
                }
                vk::StructureType::PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT => {
                    let f = unsafe { &*(p as *const vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT<'static>) };
                    need.mutable_descriptor_type |= f.mutable_descriptor_type != 0;
                }
                t => return Err(format!("XeSS asks for features in a structure native does not know (type {})", t.as_raw())),
            }
            p = s.p_next;
        }
        need.features10.sort();
        need.features10.dedup();
        need.features12.sort();
        need.features12.dedup();
        need.features13.sort();
        need.features13.dedup();
        Ok(need)
    }
}

/// `n` NUL-terminated names of the library's.
///
/// # Safety
/// `names` holds `n` valid names (or `n` is 0).
unsafe fn names_of(n: u32, names: *const *const c_char) -> Vec<CString> {
    if names.is_null() {
        return Vec::new();
    }
    (0..n as usize)
        .filter_map(|i| {
            // SAFETY: the caller's: `names` holds `n` pointers, each null or a NUL-terminated name.
            let p = unsafe { names.add(i).read() };
            (!p.is_null()).then(|| unsafe { CStr::from_ptr(p) }.to_owned())
        })
        .collect()
}

fn on_names(b: &[vk::Bool32], names: &[&str]) -> Vec<String> {
    b.iter().zip(names).filter(|(v, _)| **v != 0).map(|(_, n)| n.to_string()).collect()
}

/// A context `ensure` handed back (destroyed by `destroy` once the GPU is past it).
pub struct Context(Ctx);

// SAFETY: a handle, destroyed on the executor's retire list.
unsafe impl Send for Context {}

/// XeSS on the executor's device.
pub struct Xess {
    lib: std::sync::Arc<XessLib>,
    instance: vk::Instance,
    pdev: vk::PhysicalDevice,
    device: vk::Device,
    /// The context and what it was made for: the output size, the quality, the flags.
    ctx: Option<(Ctx, (u32, u32), i32, u32)>,
    /// Whether the driver is the one XeSS wants (said once, at the first context).
    pub driver_said: Option<String>,
}

// SAFETY: as `XessLib`'s: used from the executor's thread, under its lock.
unsafe impl Send for Xess {}

/// The layouts XeSS wants around its execution: the inputs SHADER_READ_ONLY_OPTIMAL (native
/// keeps every image in GENERAL), each image's aspects.
fn aspects(f: vk::Format) -> vk::ImageAspectFlags {
    match f {
        vk::Format::D16_UNORM | vk::Format::D32_SFLOAT | vk::Format::X8_D24_UNORM_PACK32 => vk::ImageAspectFlags::DEPTH,
        vk::Format::D16_UNORM_S8_UINT | vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
        vk::Format::S8_UINT => vk::ImageAspectFlags::STENCIL,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

impl Xess {
    pub fn new(lib: std::sync::Arc<XessLib>, instance: vk::Instance, pdev: vk::PhysicalDevice, device: vk::Device) -> Xess {
        Xess { lib, instance, pdev, device, ctx: None, driver_said: None }
    }

    /// The render size XeSS gives `mode` at output `out`, and the range it takes (the optimal,
    /// the least, the most), asked of the current context or a new one (the arithmetic is the
    /// library's: its ratios changed between versions).
    pub fn render_sizes(&mut self, out: (u32, u32), mode: Mode) -> Result<((u32, u32), (u32, u32), (u32, u32)), String> {
        let ctx = match self.ctx {
            Some((c, ..)) => c,
            None => {
                let mut c: Ctx = std::ptr::null_mut();
                // SAFETY: the device's handles, alive; the context is kept (made again by
                // `ensure` when its kind differs).
                let r = unsafe { (self.lib.create)(self.instance, self.pdev, self.device, &mut c) };
                if r != OK || c.is_null() {
                    return Err(format!("XeSS's context was not made (result {r})"));
                }
                self.ctx = Some((c, (0, 0), 0, 0));
                c
            }
        };
        let o = X2d { x: out.0, y: out.1 };
        let (mut best, mut lo, mut hi) = (X2d::default(), X2d::default(), X2d::default());
        // SAFETY: a query of the library's arithmetic, its structures alive through the call.
        let r = unsafe { (self.lib.optimal)(ctx, &o, quality(mode), &mut best, &mut lo, &mut hi) };
        if r != OK || best.x == 0 || best.y == 0 {
            return Err(format!("XeSS gave no render size for {mode:?} at {}x{} (result {r})", out.0, out.1));
        }
        Ok(((best.x, best.y), (lo.x, lo.y), (hi.x, hi.y)))
    }

    /// The initialization flags for the exposure's kind (`auto`: XeSS's own) and the responsive
    /// mask.
    fn flags(auto: bool, mask: bool) -> u32 {
        FLAG_INVERTED_DEPTH | if auto { FLAG_ENABLE_AUTOEXPOSURE } else { FLAG_EXPOSURE_SCALE_TEXTURE } | if mask { FLAG_RESPONSIVE_PIXEL_MASK } else { 0 }
    }

    /// A context made now and its pipelines built on XeSS's own threads for these flags, so that
    /// the first `ensure` with them only initializes it (the first build took 0.9 s on the
    /// executor's thread, NATIVE-FINDINGS.md 2026-12-11).
    pub fn prebuild(&mut self, auto: bool, mask: bool, pcache: vk::PipelineCache) -> Result<(), String> {
        if self.ctx.is_some() {
            return Ok(());
        }
        let flags = Self::flags(auto, mask);
        let mut c: Ctx = std::ptr::null_mut();
        // SAFETY: as in `render_sizes`.
        let r = unsafe { (self.lib.create)(self.instance, self.pdev, self.device, &mut c) };
        if r != OK || c.is_null() {
            return Err(format!("XeSS's context was not made (result {r})"));
        }
        // SAFETY: the context is new; not blocking: XeSS's threads build the pipelines while the
        // game starts (its `init` waits for them).
        unsafe {
            (self.lib.set_logging)(c, LOG_WARNING, on_log);
        }
        let r = unsafe { (self.lib.build)(c, pcache, false, flags) };
        if r != OK {
            // SAFETY: the context was never used on the GPU.
            unsafe { (self.lib.destroy)(c) };
            return Err(format!("XeSS's pipelines were not started (result {r})"));
        }
        self.ctx = Some((c, (0, 0), 0, flags));
        Ok(())
    }

    /// The context for output `out`, `mode` and the exposure's kind (`auto`: XeSS's own), made
    /// and initialized when the current one is of another kind (blocking: XeSS builds its
    /// pipelines then, unless `prebuild` did). The context it replaces is handed back: the
    /// caller destroys it once the GPU is past it.
    pub fn ensure(&mut self, out: (u32, u32), mode: Mode, auto: bool, mask: bool, pcache: vk::PipelineCache) -> Result<Option<Context>, String> {
        let q = quality(mode);
        let flags = Self::flags(auto, mask);
        if let Some((_, size, qq, ff)) = self.ctx
            && size == out
            && qq == q
            && ff == flags
        {
            return Ok(None);
        }
        // (A context made only for `render_sizes`, or built ahead for these flags by
        // `prebuild`, is initialized here, not replaced.)
        let mut built = false;
        let (ctx, stale) = match self.ctx.take() {
            Some((c, (0, 0), 0, 0)) => (c, None),
            Some((c, (0, 0), 0, f)) if f == flags => {
                built = true;
                (c, None)
            }
            old => {
                let mut c: Ctx = std::ptr::null_mut();
                // SAFETY: as in `render_sizes`.
                let r = unsafe { (self.lib.create)(self.instance, self.pdev, self.device, &mut c) };
                if r != OK || c.is_null() {
                    self.ctx = old;
                    return Err(format!("XeSS's context was not made (result {r})"));
                }
                (c, old.map(|(c, ..)| Context(c)))
            }
        };
        // SAFETY: the context is new or never initialized; its callback is a plain function.
        unsafe {
            (self.lib.set_logging)(ctx, LOG_WARNING, on_log);
        }
        if self.driver_said.is_none() {
            // SAFETY: a query of the context.
            let r = unsafe { (self.lib.is_optimal)(ctx) };
            self.driver_said = Some(match r {
                OK => "the driver is one XeSS takes as it is".into(),
                WARNING_OLD_DRIVER => "XeSS says the driver may give it less speed or quality (or the validation layer is on)".into(),
                r => format!("XeSS's driver check gave {r}"),
            });
        }
        let init = InitParams { output: X2d { x: out.0, y: out.1 }, quality: q, flags, pipeline_cache: pcache, ..InitParams::default() };
        // SAFETY: the parameters alive through the calls; blocking: the pipelines are built
        // before `init` returns (built ahead: `init` waits for XeSS's threads).
        let r = if built { OK } else { unsafe { (self.lib.build)(ctx, pcache, true, flags) } };
        let r = if r == OK { unsafe { (self.lib.init)(ctx, &init) } } else { r };
        if r != OK {
            // SAFETY: the context was never used on the GPU.
            unsafe { (self.lib.destroy)(ctx) };
            return Err(format!("XeSS's context was not initialized for {mode:?} at {}x{} (result {r})", out.0, out.1));
        }
        self.ctx = Some((ctx, out, q, flags));
        Ok(stale)
    }

    /// Destroys a context `ensure` handed back.
    pub fn destroy(&mut self, c: Context) {
        // SAFETY: the caller's retirement: the GPU is past every execution recorded with it.
        unsafe { (self.lib.destroy)(c.0) };
    }

    /// Records one evaluation into `cmd` (between the hook's barriers): the inputs moved to
    /// SHADER_READ_ONLY_OPTIMAL and back to GENERAL around XeSS's commands (its accesses the
    /// compute stage's), the output in GENERAL. XeSS is told `e.jitter`, the image's shift as
    /// drawn, as FSR is (XeSS's guide: the projection's offset `+2Jx/w, -2Jy/h`; told the
    /// opposite, its picture was 2.0 dB further from native 4K, NATIVE-TRIED.md 2026-12-11),
    /// `e.mv_scale` as its velocity scale.
    pub fn record(&mut self, device: &ash::Device, cmd: vk::CommandBuffer, e: &Eval) -> Result<(), String> {
        let Some((ctx, ..)) = self.ctx else {
            return Err("XeSS has no context".into());
        };
        let info = |i: &Img| ViewInfo {
            view: i.view,
            image: i.image,
            range: vk::ImageSubresourceRange { aspect_mask: match aspects(i.format) { a if a.contains(vk::ImageAspectFlags::DEPTH) => vk::ImageAspectFlags::DEPTH, a => a }, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 },
            format: i.format,
            width: i.width,
            height: i.height,
        };
        let mut inputs: Vec<&Img> = vec![&e.color, &e.motion, &e.depth];
        inputs.extend(e.exposure.as_ref());
        inputs.extend(e.reactive.as_ref());
        let barrier = |i: &Img, from: vk::ImageLayout, to: vk::ImageLayout, src: vk::AccessFlags, dst: vk::AccessFlags| {
            vk::ImageMemoryBarrier::default()
                .old_layout(from)
                .new_layout(to)
                .src_access_mask(src)
                .dst_access_mask(dst)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(i.image)
                .subresource_range(vk::ImageSubresourceRange { aspect_mask: aspects(i.format), base_mip_level: 0, level_count: vk::REMAINING_MIP_LEVELS, base_array_layer: 0, layer_count: vk::REMAINING_ARRAY_LAYERS })
        };
        let to_read: Vec<vk::ImageMemoryBarrier> = inputs.iter().map(|i| barrier(i, vk::ImageLayout::GENERAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::SHADER_READ)).collect();
        let back: Vec<vk::ImageMemoryBarrier> = inputs.iter().map(|i| barrier(i, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::ImageLayout::GENERAL, vk::AccessFlags::SHADER_READ, vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)).collect();
        // SAFETY: the velocity scale is the context's state, set before its execution is
        // recorded (the executor's thread).
        unsafe {
            (self.lib.set_velocity_scale)(ctx, e.mv_scale.0, e.mv_scale.1);
        }
        let none = ViewInfo::default();
        let p = ExecuteParams {
            color: info(&e.color),
            velocity: info(&e.motion),
            depth: info(&e.depth),
            exposure: e.exposure.as_ref().map_or(none, info),
            mask: e.reactive.as_ref().map_or(none, info),
            output: info(&e.output),
            jitter_x: e.jitter.0,
            jitter_y: e.jitter.1,
            exposure_scale: 1.0,
            reset_history: u32::from(e.reset),
            input_width: e.render.0,
            input_height: e.render.1,
            ..ExecuteParams::default()
        };
        // SAFETY: the images and views alive through the GPU's execution (the executor's
        // retirement); the barriers' images are the evaluation's.
        unsafe {
            device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[], &[], &to_read);
            let r = (self.lib.execute)(ctx, cmd, &p);
            device.cmd_pipeline_barrier(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[], &[], &back);
            if r != OK {
                return Err(format!("XeSS's execution was not recorded (result {r})"));
            }
        }
        Ok(())
    }

    /// The responsive mask's cap (XeSS's default 0.8).
    pub fn set_mask_cap(&mut self, v: f32) {
        if let Some((ctx, ..)) = self.ctx {
            // SAFETY: the context's state, set on the executor's thread.
            unsafe { (self.lib.set_max_mask)(ctx, v) };
        }
    }

    /// The context, destroyed (the caller's: the device idle or past it).
    pub fn drop_context(&mut self) {
        if let Some((c, ..)) = self.ctx.take() {
            // SAFETY: as `destroy`.
            unsafe { (self.lib.destroy)(c) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_structures_have_the_sdks_sizes() {
        assert_eq!(std::mem::size_of::<ViewInfo>(), 48);
        assert_eq!(std::mem::size_of::<ExecuteParams>(), 360);
        assert_eq!(std::mem::offset_of!(ExecuteParams, jitter_x), 288);
        assert_eq!(std::mem::offset_of!(ExecuteParams, input_color_base), 312);
        assert_eq!(std::mem::offset_of!(ExecuteParams, output_color_base), 352);
        assert_eq!(std::mem::size_of::<InitParams>(), 64);
        assert_eq!(std::mem::offset_of!(InitParams, temp_buffer_heap), 24);
        assert_eq!(std::mem::offset_of!(InitParams, pipeline_cache), 56);
    }
}
