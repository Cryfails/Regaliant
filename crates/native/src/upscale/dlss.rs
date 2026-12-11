//! DLSS super resolution through NVIDIA's Streamline 2.14 (docs/NATIVE-UPSCALERS.md), the way
//! its manual-hooking guide sets it out for Vulkan: sl.interposer.dll loaded from the upscalers
//! folder once its signature is NVIDIA's (`Sl::load`, which calls `slInit` before the instance is
//! made: DLSS alone, no downloads, the log to the runtime's); the instance and the device made by
//! native with the extensions, features and queues `slGetFeatureRequirements` names
//! (`Sl::requirements`, `gpu::Extras`) and given to Streamline (`Sl::set_vulkan_info`); the
//! window's surface and the swapchain's functions taken from the interposer
//! (`Sl::get_instance_proc_addr`: its present hook runs at every present). Each evaluation
//! (`Dlss::record`): a frame token, the camera's constants, the tagged images (the colour in and
//! out, depth, motion vectors, the exposure, the reactive mask as the current colour's bias) and
//! `slEvaluateFeature` into the executor's command buffer. The player's own nvngx_dlss.dll beside
//! the Streamline files (never shipped, the brief).
//!
//! The declarations are native's own, from the layouts in Streamline's headers (MIT; interface
//! facts, local-data/downloads/streamline-2.14.16/include).

use super::lib::Lib;
use super::{Eval, Img, Mode};
use ash::vk;
use ash::vk::Handle;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;

// ---- Streamline's structures (sl_struct.h, sl_core_types.h, sl_consts.h, sl_dlss.h,
// sl_helpers_vk.h) ----

#[repr(C)]
#[derive(Clone, Copy)]
struct Guid(u32, u16, u16, [u8; 8]);

/// Every structure's head: the chain's next, its type and its version.
#[repr(C)]
struct Base {
    next: *mut Base,
    ty: Guid,
    version: usize,
}

impl Base {
    const fn new(ty: Guid, version: usize) -> Base {
        Base { next: std::ptr::null_mut(), ty, version }
    }
}

const T_PREFERENCES: Guid = Guid(0x1ca10965, 0xbf8e, 0x432b, [0x8d, 0xa1, 0x67, 0x16, 0xd8, 0x79, 0xfb, 0x14]);
const T_REQUIREMENTS: Guid = Guid(0x66714097, 0xac6d, 0x4bc6, [0x89, 0x15, 0x1e, 0x0f, 0x55, 0xa6, 0xb6, 0x1f]);
const T_VULKAN_INFO: Guid = Guid(0x0eed6fd5, 0x82cd, 0x43a9, [0xbd, 0xb5, 0x47, 0xa5, 0xba, 0x2f, 0x45, 0xd6]);
const T_RESOURCE: Guid = Guid(0x3a9d70cf, 0x2418, 0x4b72, [0x83, 0x91, 0x13, 0xf8, 0x72, 0x1c, 0x72, 0x61]);
const T_TAG: Guid = Guid(0x4c6a5aad, 0xb445, 0x496c, [0x87, 0xff, 0x1a, 0xf3, 0x84, 0x5b, 0xe6, 0x53]);
const T_VIEWPORT: Guid = Guid(0x171b6435, 0x9b3c, 0x4fc8, [0x99, 0x94, 0xfb, 0xe5, 0x25, 0x69, 0xaa, 0xa4]);
const T_CONSTANTS: Guid = Guid(0xdcd35ad7, 0x4e4a, 0x4bad, [0xa9, 0x0c, 0xe0, 0xc4, 0x9e, 0xb2, 0x3a, 0xfe]);
const T_DLSS_OPTIONS: Guid = Guid(0x6ac826e4, 0x4c61, 0x4101, [0xa9, 0x2d, 0x63, 0x8d, 0x42, 0x10, 0x57, 0xb8]);
const T_DLSS_OPTIMAL: Guid = Guid(0xef1d0957, 0xfd58, 0x4df7, [0xb5, 0x04, 0x8b, 0x69, 0xd8, 0xaa, 0x6b, 0x76]);
const T_ADAPTER: Guid = Guid(0x0677315f, 0xa746, 0x4492, [0x9f, 0x42, 0xcb, 0x61, 0x42, 0xc9, 0xc3, 0xd4]);

/// sl_version.h's kSDKVersion for 2.14.16.
const SDK_VERSION: u64 = (2 << 48) | (14 << 32) | (16 << 16) | 0xfedc;

const FEATURE_DLSS: u32 = 0;

// PreferenceFlags.
const PF_DISABLE_CL_STATE_TRACKING: u64 = 1 << 0;
const PF_USE_MANUAL_HOOKING: u64 = 1 << 2;
const PF_FRAME_BASED_TAGGING: u64 = 1 << 7;

const RENDER_API_VULKAN: u32 = 2;
const LOG_DEFAULT: u32 = 1;

// Buffer types.
const BT_DEPTH: u32 = 0;
const BT_MVEC: u32 = 1;
const BT_SCALING_IN: u32 = 3;
const BT_SCALING_OUT: u32 = 4;
const BT_EXPOSURE: u32 = 13;
const BT_BIAS_CURRENT_COLOR: u32 = 29;

// ResourceLifecycle.
const LIFE_VALID_UNTIL_EVALUATE: u32 = 2;

// Boolean (a char).
const B_FALSE: u8 = 0;
const B_TRUE: u8 = 1;

/// sl::Preferences (version 1).
#[repr(C)]
struct Preferences {
    base: Base,
    show_console: bool,
    log_level: u32,
    paths_to_plugins: *const *const u16,
    num_paths_to_plugins: u32,
    path_to_logs_and_data: *const u16,
    allocate_callback: *const c_void,
    release_callback: *const c_void,
    log_message_callback: Option<unsafe extern "C" fn(u32, *const c_char)>,
    flags: u64,
    features_to_load: *const u32,
    num_features_to_load: u32,
    application_id: u32,
    engine: u32,
    engine_version: *const c_char,
    project_id: *const c_char,
    render_api: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
struct Version {
    major: u32,
    minor: u32,
    build: u32,
}

/// sl::FeatureRequirements (version 2).
#[repr(C)]
struct FeatureRequirements {
    base: Base,
    flags: u32,
    max_num_cpu_threads: u32,
    max_num_viewports: u32,
    num_required_tags: u32,
    required_tags: *const u32,
    os_detected: Version,
    os_required: Version,
    driver_detected: Version,
    driver_required: Version,
    vk_num_compute_queues: u32,
    vk_num_graphics_queues: u32,
    vk_num_device_extensions: u32,
    vk_device_extensions: *const *const c_char,
    vk_num_instance_extensions: u32,
    vk_instance_extensions: *const *const c_char,
    vk_num_features12: u32,
    vk_features12: *const *const c_char,
    vk_num_features13: u32,
    vk_features13: *const *const c_char,
    vk_num_optical_flow_queues: u32,
}

/// sl::VulkanInfo (version 3).
#[repr(C)]
struct VulkanInfo {
    base: Base,
    device: *mut c_void,
    instance: *mut c_void,
    physical_device: *mut c_void,
    compute_queue_index: u32,
    compute_queue_family: u32,
    graphics_queue_index: u32,
    graphics_queue_family: u32,
    optical_flow_queue_index: u32,
    optical_flow_queue_family: u32,
    use_native_optical_flow: bool,
    compute_queue_create_flags: u32,
    graphics_queue_create_flags: u32,
    optical_flow_queue_create_flags: u32,
}

/// sl::AdapterInfo (version 1).
#[repr(C)]
struct AdapterInfo {
    base: Base,
    luid: *mut u8,
    luid_size: u32,
    vk_physical_device: *mut c_void,
}

/// sl::Resource (version 1): a Vulkan image as the host describes it (Streamline cannot ask).
#[repr(C)]
struct Resource {
    base: Base,
    ty: u8,
    native: *mut c_void,
    memory: *mut c_void,
    view: *mut c_void,
    state: u32,
    width: u32,
    height: u32,
    native_format: u32,
    mip_levels: u32,
    array_layers: u32,
    gpu_virtual_address: u64,
    flags: u32,
    usage: u32,
    internal_flags: u16,
    reserved: u16,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Extent {
    top: u32,
    left: u32,
    width: u32,
    height: u32,
}

/// sl::ResourceTag (version 1).
#[repr(C)]
struct ResourceTag {
    base: Base,
    resource: *mut Resource,
    ty: u32,
    lifecycle: u32,
    extent: Extent,
}

/// sl::ViewportHandle (version 1).
#[repr(C)]
struct Viewport {
    base: Base,
    value: u32,
}

type M4 = [[f32; 4]; 4];

/// sl::Constants (version 2). Matrices row major, without the jitter.
#[repr(C)]
struct Constants {
    base: Base,
    camera_view_to_clip: M4,
    clip_to_camera_view: M4,
    clip_to_lens_clip: M4,
    clip_to_prev_clip: M4,
    prev_clip_to_clip: M4,
    jitter_offset: [f32; 2],
    mvec_scale: [f32; 2],
    camera_pinhole_offset: [f32; 2],
    camera_pos: [f32; 3],
    camera_up: [f32; 3],
    camera_right: [f32; 3],
    camera_fwd: [f32; 3],
    camera_near: f32,
    camera_far: f32,
    camera_fov: f32,
    camera_aspect_ratio: f32,
    motion_vectors_invalid_value: f32,
    depth_inverted: u8,
    camera_motion_included: u8,
    motion_vectors_3d: u8,
    reset: u8,
    orthographic_projection: u8,
    motion_vectors_dilated: u8,
    motion_vectors_jittered: u8,
    min_relative_linear_depth_object_separation: f32,
}

/// sl::DLSSOptions (version 3).
#[repr(C)]
struct DlssOptions {
    base: Base,
    mode: u32,
    output_width: u32,
    output_height: u32,
    sharpness: f32,
    pre_exposure: f32,
    exposure_scale: f32,
    color_buffers_hdr: u8,
    indicator_invert_x: u8,
    indicator_invert_y: u8,
    dlaa_preset: u32,
    quality_preset: u32,
    balanced_preset: u32,
    performance_preset: u32,
    ultra_performance_preset: u32,
    ultra_quality_preset: u32,
    use_auto_exposure: u8,
    alpha_upscaling_enabled: u8,
}

/// sl::DLSSOptimalSettings (version 1).
#[repr(C)]
struct DlssOptimal {
    base: Base,
    optimal_render_width: u32,
    optimal_render_height: u32,
    optimal_sharpness: f32,
    render_width_min: u32,
    render_height_min: u32,
    render_width_max: u32,
    render_height_max: u32,
}

// DLSSMode.
const DLSS_MAX_PERFORMANCE: u32 = 1;
const DLSS_BALANCED: u32 = 2;
const DLSS_MAX_QUALITY: u32 = 3;
const DLSS_ULTRA_PERFORMANCE: u32 = 4;
const DLSS_DLAA: u32 = 6;

fn dlss_mode(m: Mode) -> u32 {
    match m {
        Mode::NativeAa => DLSS_DLAA,
        Mode::Quality => DLSS_MAX_QUALITY,
        Mode::Balanced => DLSS_BALANCED,
        Mode::Performance => DLSS_MAX_PERFORMANCE,
        Mode::UltraPerformance => DLSS_ULTRA_PERFORMANCE,
    }
}

const IDENTITY: M4 = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];

type FnInit = unsafe extern "C" fn(*const Preferences, u64) -> i32;
type FnShutdown = unsafe extern "C" fn() -> i32;
type FnSupported = unsafe extern "C" fn(u32, *const AdapterInfo) -> i32;
type FnRequirements = unsafe extern "C" fn(u32, *mut FeatureRequirements) -> i32;
type FnSetVulkanInfo = unsafe extern "C" fn(*const VulkanInfo) -> i32;
type FnFrameToken = unsafe extern "C" fn(*mut *mut c_void, *const u32) -> i32;
type FnSetConstants = unsafe extern "C" fn(*const Constants, *const c_void, *const Viewport) -> i32;
type FnSetTagForFrame = unsafe extern "C" fn(*const c_void, *const Viewport, *const ResourceTag, u32, *mut c_void) -> i32;
type FnEvaluate = unsafe extern "C" fn(u32, *const c_void, *const *const Base, u32, *mut c_void) -> i32;
type FnFreeResources = unsafe extern "C" fn(u32, *const Viewport) -> i32;
type FnFeatureFunction = unsafe extern "C" fn(u32, *const c_char, *mut *mut c_void) -> i32;
type FnOptimal = unsafe extern "C" fn(*const DlssOptions, *mut DlssOptimal) -> i32;
type FnSetOptions = unsafe extern "C" fn(*const Viewport, *const DlssOptions) -> i32;

/// sl_result.h's names (sl::Result).
fn result_name(r: i32) -> &'static str {
    const NAMES: [&str; 40] = [
        "eOk",
        "eErrorIO",
        "eErrorDriverOutOfDate",
        "eErrorOSOutOfDate",
        "eErrorOSDisabledHWS",
        "eErrorDeviceNotCreated",
        "eErrorNoSupportedAdapterFound",
        "eErrorAdapterNotSupported",
        "eErrorNoPlugins",
        "eErrorVulkanAPI",
        "eErrorDXGIAPI",
        "eErrorD3DAPI",
        "eErrorNRDAPI",
        "eErrorNVAPI",
        "eErrorReflexAPI",
        "eErrorNGXFailed",
        "eErrorJSONParsing",
        "eErrorMissingProxy",
        "eErrorMissingResourceState",
        "eErrorInvalidIntegration",
        "eErrorMissingInputParameter",
        "eErrorNotInitialized",
        "eErrorComputeFailed",
        "eErrorInitNotCalled",
        "eErrorExceptionHandler",
        "eErrorInvalidParameter",
        "eErrorMissingConstants",
        "eErrorDuplicatedConstants",
        "eErrorMissingOrInvalidAPI",
        "eErrorCommonConstantsMissing",
        "eErrorUnsupportedInterface",
        "eErrorFeatureMissing",
        "eErrorFeatureNotSupported",
        "eErrorFeatureMissingHooks",
        "eErrorFeatureFailedToLoad",
        "eErrorFeatureWrongPriority",
        "eErrorFeatureMissingDependency",
        "eErrorFeatureManagerInvalidState",
        "eErrorInvalidState",
        "eWarnOutOfVRAM",
    ];
    usize::try_from(r).ok().and_then(|i| NAMES.get(i)).copied().unwrap_or("an unknown result")
}

fn check(what: &str, r: i32) -> Result<(), String> {
    if r == 0 { Ok(()) } else { Err(format!("{what} failed ({}, {r})", result_name(r))) }
}

/// Streamline's log lines since the last call (its callback's, for the runtime's log).
static MESSAGES: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());

unsafe extern "C" fn on_log(ty: u32, msg: *const c_char) {
    if msg.is_null() {
        return;
    }
    // SAFETY: a NUL-terminated string, read before the call returns.
    let text = unsafe { CStr::from_ptr(msg) }.to_string_lossy().trim_end().to_string();
    // (Its information lines only while few: the warnings and errors always.)
    let mut m = MESSAGES.lock().unwrap_or_else(|e| e.into_inner());
    if ty >= 1 || m.len() < 400 {
        let kind = match ty {
            0 => "",
            1 => "warning: ",
            _ => "error: ",
        };
        m.push(format!("{kind}{text}"));
    }
}

/// Streamline's log lines since the last call.
pub fn take_messages() -> Vec<String> {
    std::mem::take(&mut *MESSAGES.lock().unwrap_or_else(|e| e.into_inner()))
}

/// What DLSS needs of the instance and the device (`slGetFeatureRequirements`), to be made with
/// them (`gpu::Extras`).
#[derive(Clone, Debug, Default)]
pub struct Requirements {
    pub instance_exts: Vec<CString>,
    pub device_exts: Vec<CString>,
    /// Names of VkPhysicalDeviceVulkan12Features' and 13Features' members to turn on.
    pub features12: Vec<String>,
    pub features13: Vec<String>,
    pub graphics_queues: u32,
    pub compute_queues: u32,
    /// The driver it found and the one it needs (major, minor, build).
    pub driver: ((u32, u32, u32), (u32, u32, u32)),
}

/// Streamline, started (`slInit`) and kept for the run.
pub struct Sl {
    _lib: Lib,
    pub signer: String,
    pub path: std::path::PathBuf,
    get_instance_proc_addr: vk::PFN_vkGetInstanceProcAddr,
    get_device_proc_addr: vk::PFN_vkGetDeviceProcAddr,
    supported: FnSupported,
    requirements: FnRequirements,
    set_vulkan_info: FnSetVulkanInfo,
    frame_token: FnFrameToken,
    set_constants: FnSetConstants,
    set_tag: FnSetTagForFrame,
    evaluate: FnEvaluate,
    free_resources: FnFreeResources,
    feature_function: FnFeatureFunction,
    _shutdown: FnShutdown,
}

// SAFETY: Streamline's functions are thread-safe by its guide; the module handle is process-wide.
unsafe impl Send for Sl {}
unsafe impl Sync for Sl {}

/// The NGX project id the evaluations go under (an id of native's own: an engine of its own
/// without an NVIDIA application id).
const PROJECT_ID: &CStr = c"6f0c2b1e-5d4a-4c7e-9a3b-2e8d71f4c905";

impl Sl {
    /// sl.interposer.dll in `dir`, loaded once NVIDIA's signature verifies, and `slInit` with
    /// DLSS: manual hooking, frame-based tags, Vulkan, no downloads (`eAllowOTA` and
    /// `eLoadDownloadedPlugins` off), its plugins and NVIDIA's DLSS file from `dir`; its own log
    /// file in `logs` where given.
    pub fn load(dir: &Path, logs: Option<&Path>) -> Result<Sl, String> {
        let path = dir.join("sl.interposer.dll");
        for need in ["sl.common.dll", "sl.dlss.dll", "nvngx_dlss.dll"] {
            if !dir.join(need).is_file() {
                return Err(format!("{need} is not in {}", dir.display()));
            }
        }
        let lib = Lib::load(&path, &["NVIDIA"])?;
        let init: FnInit = lib.sym("slInit")?;
        let s = Sl {
            get_instance_proc_addr: lib.sym("vkGetInstanceProcAddr")?,
            get_device_proc_addr: lib.sym("vkGetDeviceProcAddr")?,
            supported: lib.sym("slIsFeatureSupported")?,
            requirements: lib.sym("slGetFeatureRequirements")?,
            set_vulkan_info: lib.sym("slSetVulkanInfo")?,
            frame_token: lib.sym("slGetNewFrameToken")?,
            set_constants: lib.sym("slSetConstants")?,
            set_tag: lib.sym("slSetTagForFrame")?,
            evaluate: lib.sym("slEvaluateFeature")?,
            free_resources: lib.sym("slFreeResources")?,
            feature_function: lib.sym("slGetFeatureFunction")?,
            _shutdown: lib.sym("slShutdown")?,
            signer: lib.signer.clone(),
            path: path.clone(),
            _lib: lib,
        };
        let wdir: Vec<u16> = dir.as_os_str().to_string_lossy().encode_utf16().chain(std::iter::once(0)).collect();
        let paths = [wdir.as_ptr()];
        let wlogs: Option<Vec<u16>> = logs.map(|l| l.as_os_str().to_string_lossy().encode_utf16().chain(std::iter::once(0)).collect());
        let features = [FEATURE_DLSS];
        let prefs = Preferences {
            base: Base::new(T_PREFERENCES, 1),
            show_console: false,
            log_level: LOG_DEFAULT,
            paths_to_plugins: paths.as_ptr(),
            num_paths_to_plugins: 1,
            path_to_logs_and_data: wlogs.as_ref().map_or(std::ptr::null(), |w| w.as_ptr()),
            allocate_callback: std::ptr::null(),
            release_callback: std::ptr::null(),
            log_message_callback: Some(on_log),
            flags: PF_DISABLE_CL_STATE_TRACKING | PF_USE_MANUAL_HOOKING | PF_FRAME_BASED_TAGGING,
            features_to_load: features.as_ptr(),
            num_features_to_load: features.len() as u32,
            application_id: 0,
            engine: 0,
            engine_version: c"1.0".as_ptr(),
            project_id: PROJECT_ID.as_ptr(),
            render_api: RENDER_API_VULKAN,
        };
        // SAFETY: the preferences and the strings they point to live through the call.
        check("slInit", unsafe { init(&prefs, SDK_VERSION) })?;
        Ok(s)
    }

    /// What DLSS needs of the instance and the device.
    pub fn requirements(&self) -> Result<Requirements, String> {
        // SAFETY: a zeroed structure of plain fields and pointers, its head set.
        let mut r: FeatureRequirements = unsafe { std::mem::zeroed() };
        r.base = Base::new(T_REQUIREMENTS, 2);
        check("slGetFeatureRequirements(DLSS)", unsafe { (self.requirements)(FEATURE_DLSS, &mut r) })?;
        // SAFETY: arrays of NUL-terminated names Streamline keeps, read here.
        let names = |n: u32, p: *const *const c_char| -> Vec<CString> {
            if p.is_null() {
                return Vec::new();
            }
            (0..n as usize).map(|i| unsafe { p.add(i).read() }).filter(|c| !c.is_null()).map(|c| unsafe { CStr::from_ptr(c) }.to_owned()).collect()
        };
        let v = |x: Version| (x.major, x.minor, x.build);
        Ok(Requirements {
            instance_exts: names(r.vk_num_instance_extensions, r.vk_instance_extensions),
            device_exts: names(r.vk_num_device_extensions, r.vk_device_extensions),
            features12: names(r.vk_num_features12, r.vk_features12).into_iter().map(|c| c.to_string_lossy().into_owned()).collect(),
            features13: names(r.vk_num_features13, r.vk_features13).into_iter().map(|c| c.to_string_lossy().into_owned()).collect(),
            graphics_queues: r.vk_num_graphics_queues,
            compute_queues: r.vk_num_compute_queues,
            driver: (v(r.driver_detected), v(r.driver_required)),
        })
    }

    /// Whether DLSS runs on `pdev` (its card and driver).
    pub fn supported(&self, pdev: vk::PhysicalDevice) -> Result<(), String> {
        let a = AdapterInfo { base: Base::new(T_ADAPTER, 1), luid: std::ptr::null_mut(), luid_size: 0, vk_physical_device: pdev.as_raw() as *mut c_void };
        check("slIsFeatureSupported(DLSS)", unsafe { (self.supported)(FEATURE_DLSS, &a) })
    }

    /// The device made with the requirements, told to Streamline: its queues for its own work the
    /// first ones after native's (`graphics` and `compute`: family, index).
    pub fn set_vulkan_info(&self, instance: vk::Instance, device: vk::Device, pdev: vk::PhysicalDevice, graphics: (u32, u32), compute: (u32, u32)) -> Result<(), String> {
        let info = VulkanInfo {
            base: Base::new(T_VULKAN_INFO, 3),
            device: device.as_raw() as *mut c_void,
            instance: instance.as_raw() as *mut c_void,
            physical_device: pdev.as_raw() as *mut c_void,
            compute_queue_index: compute.1,
            compute_queue_family: compute.0,
            graphics_queue_index: graphics.1,
            graphics_queue_family: graphics.0,
            optical_flow_queue_index: 0,
            optical_flow_queue_family: 0,
            use_native_optical_flow: false,
            compute_queue_create_flags: 0,
            graphics_queue_create_flags: 0,
            optical_flow_queue_create_flags: 0,
        };
        check("slSetVulkanInfo", unsafe { (self.set_vulkan_info)(&info) })
    }

    /// The interposer's vkGetInstanceProcAddr: its proxies of the surface's and swapchain's
    /// functions (the hooks the manual-hooking guide lists), the loader's for the rest.
    pub fn get_instance_proc_addr(&self) -> vk::PFN_vkGetInstanceProcAddr {
        self.get_instance_proc_addr
    }

    /// The interposer's vkGetDeviceProcAddr (its proxies of the swapchain's functions and of
    /// vkDeviceWaitIdle).
    pub fn get_device_proc_addr(&self) -> vk::PFN_vkGetDeviceProcAddr {
        self.get_device_proc_addr
    }

    /// DLSS's resources of `viewport` freed (once the GPU is past its evaluations: the guide's
    /// rule for `slFreeResources`).
    pub fn free_viewport(&self, viewport: u32) -> Result<(), String> {
        let v = Viewport { base: Base::new(T_VIEWPORT, 1), value: viewport };
        check("slFreeResources(DLSS)", unsafe { (self.free_resources)(FEATURE_DLSS, &v) })
    }
}

/// DLSS's state for the scene's view: its functions, the viewport it evaluates into and the
/// options last given it.
pub struct Dlss {
    set_options: FnSetOptions,
    optimal: FnOptimal,
    /// The viewport evaluated into: a new one at each change of mode, output size or exposure
    /// (`prepare`; the old one's resources freed once the GPU is past it, `Sl::free_viewport`).
    viewport: u32,
    /// The mode, output size and own exposure last given (`slDLSSSetOptions`).
    given: Option<(u32, (u32, u32), bool)>,
    /// Evaluations into the current viewport (its first makes DLSS's feature).
    pub evals: u64,
    /// The last frame's view-projection (clip to previous clip).
    prev_vp: Option<M4>,
}

/// The camera DLSS is told about (the view's constants, NATIVE-UPSCALERS.md): its unjittered
/// projection (row major, a row vector times it), its place and basis.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub proj: M4,
    pub pos: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub fwd: [f32; 3],
}

fn mul(a: &M4, b: &M4) -> M4 {
    let mut r = [[0.0f32; 4]; 4];
    for (i, row) in r.iter_mut().enumerate() {
        for (j, x) in row.iter_mut().enumerate() {
            *x = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

/// The inverse of `m` (Gauss-Jordan with pivoting); None if it has none.
fn inverse(m: &M4) -> Option<M4> {
    let mut a = [[0.0f64; 8]; 4];
    for i in 0..4 {
        for j in 0..4 {
            a[i][j] = m[i][j] as f64;
        }
        a[i][4 + i] = 1.0;
    }
    for c in 0..4 {
        let p = (c..4).max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs()))?;
        if a[p][c].abs() < 1e-12 {
            return None;
        }
        a.swap(c, p);
        let d = a[c][c];
        for x in a[c].iter_mut() {
            *x /= d;
        }
        for r in 0..4 {
            if r != c {
                let f = a[r][c];
                if f != 0.0 {
                    for k in 0..8 {
                        a[r][k] -= f * a[c][k];
                    }
                }
            }
        }
    }
    let mut out = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            out[i][j] = a[i][4 + j] as f32;
        }
    }
    Some(out)
}

/// The view matrix (world to view, row vectors) of the title's camera: x right, y up, z the
/// direction it looks (its projection puts the view's z in w).
fn view_of(c: &Camera) -> M4 {
    let (r, u, f) = (c.right, c.up, c.fwd);
    let dot = |a: [f32; 3], p: [f32; 3]| a[0] * p[0] + a[1] * p[1] + a[2] * p[2];
    [[r[0], u[0], f[0], 0.0], [r[1], u[1], f[1], 0.0], [r[2], u[2], f[2], 0.0], [-dot(r, c.pos), -dot(u, c.pos), -dot(f, c.pos), 1.0]]
}

/// An image as Streamline's Vulkan tags describe it (GENERAL layout: the executor keeps every
/// image so; Streamline does no transitions of its own on the host's images).
/// The image formats Streamline's Vulkan side knows (its table from Vulkan's formats to its own,
/// read in its source 2.14.16: an image of any other format is described to DLSS without a
/// format, and Streamline logs "Cannot have undefined format" for it at every evaluation).
pub fn sl_knows(f: vk::Format) -> bool {
    use vk::Format as F;
    matches!(
        f,
        F::A2B10G10R10_UNORM_PACK32
            | F::R8G8B8A8_SRGB
            | F::B8G8R8A8_SRGB
            | F::B8G8R8A8_UNORM
            | F::R8G8B8A8_UNORM
            | F::R8G8B8A8_SNORM
            | F::R32G32B32A32_SFLOAT
            | F::R32G32B32_SFLOAT
            | F::R16G16B16A16_SFLOAT
            | F::R16G16B16_SFLOAT
            | F::B10G11R11_UFLOAT_PACK32
            | F::R16G16_SFLOAT
            | F::R16_SFLOAT
            | F::R8_UINT
            | F::R16_UINT
            | F::R16G16_UNORM
            | F::R32_UINT
            | F::R32_SFLOAT
            | F::R32G32_UINT
            | F::R32G32_SFLOAT
            | F::D24_UNORM_S8_UINT
            | F::D32_SFLOAT
            | F::D32_SFLOAT_S8_UINT
    )
}

fn resource(i: &Img, usage: vk::ImageUsageFlags) -> Resource {
    Resource {
        base: Base::new(T_RESOURCE, 1),
        ty: 0,
        native: i.image.as_raw() as *mut c_void,
        memory: std::ptr::null_mut(),
        view: i.view.as_raw() as *mut c_void,
        state: vk::ImageLayout::GENERAL.as_raw() as u32,
        width: i.width,
        height: i.height,
        native_format: i.format.as_raw() as u32,
        mip_levels: i.levels.max(1),
        array_layers: 1,
        gpu_virtual_address: 0,
        flags: 0,
        usage: usage.as_raw(),
        internal_flags: 0,
        reserved: 0,
    }
}

/// One evaluation's frame and camera beyond `Eval`'s.
#[derive(Clone, Copy, Debug)]
pub struct Frame {
    /// The frame's index (Streamline's frame token for it).
    pub index: u32,
    pub camera: Option<Camera>,
}

impl Dlss {
    pub fn new(sl: &Sl) -> Result<Dlss, String> {
        let get = |name: &CStr| -> Result<*mut c_void, String> {
            let mut f: *mut c_void = std::ptr::null_mut();
            check(&format!("slGetFeatureFunction({})", name.to_string_lossy()), unsafe { (sl.feature_function)(FEATURE_DLSS, name.as_ptr(), &mut f) })?;
            if f.is_null() { Err(format!("DLSS has no {}", name.to_string_lossy())) } else { Ok(f) }
        };
        // SAFETY: the functions' declarations are sl_dlss.h's.
        let set_options: FnSetOptions = unsafe { std::mem::transmute(get(c"slDLSSSetOptions")?) };
        let optimal: FnOptimal = unsafe { std::mem::transmute(get(c"slDLSSGetOptimalSettings")?) };
        Ok(Dlss { set_options, optimal, viewport: 0, given: None, evals: 0, prev_vp: None })
    }

    fn vp(&self) -> Viewport {
        Viewport { base: Base::new(T_VIEWPORT, 1), value: self.viewport }
    }

    /// DLSS set for `mode` at `out` (`auto_exposure`: its own estimate, no exposure image): at a
    /// change a new viewport, the old one returned for `Sl::free_viewport` once the GPU is past
    /// it.
    pub fn prepare(&mut self, mode: Mode, out: (u32, u32), auto_exposure: bool) -> Result<Option<u32>, String> {
        let m = dlss_mode(mode);
        if self.given == Some((m, out, auto_exposure)) {
            return Ok(None);
        }
        let old = self.given.map(|_| self.viewport);
        if old.is_some() {
            self.viewport += 1;
        }
        let o = Self::options(m, out, auto_exposure);
        check("slDLSSSetOptions", unsafe { (self.set_options)(&self.vp(), &o) })?;
        self.given = Some((m, out, auto_exposure));
        self.evals = 0;
        self.prev_vp = None;
        Ok(old)
    }

    fn options(mode: u32, out: (u32, u32), auto_exposure: bool) -> DlssOptions {
        DlssOptions {
            base: Base::new(T_DLSS_OPTIONS, 3),
            mode,
            output_width: out.0,
            output_height: out.1,
            sharpness: 0.0,
            pre_exposure: 1.0,
            exposure_scale: 1.0,
            color_buffers_hdr: B_TRUE,
            indicator_invert_x: B_FALSE,
            indicator_invert_y: B_FALSE,
            dlaa_preset: 0,
            quality_preset: 0,
            balanced_preset: 0,
            performance_preset: 0,
            ultra_performance_preset: 0,
            ultra_quality_preset: 0,
            use_auto_exposure: if auto_exposure { B_TRUE } else { B_FALSE },
            alpha_upscaling_enabled: B_FALSE,
        }
    }

    /// DLSS's render sizes for `mode` at `out`: the optimal one, the least and the most.
    pub fn render_sizes(&self, mode: Mode, out: (u32, u32)) -> Result<((u32, u32), (u32, u32), (u32, u32)), String> {
        let o = Self::options(dlss_mode(mode), out, false);
        // SAFETY: a zeroed structure of plain fields, its head set.
        let mut s: DlssOptimal = unsafe { std::mem::zeroed() };
        s.base = Base::new(T_DLSS_OPTIMAL, 1);
        check("slDLSSGetOptimalSettings", unsafe { (self.optimal)(&o, &mut s) })?;
        Ok(((s.optimal_render_width, s.optimal_render_height), (s.render_width_min, s.render_height_min), (s.render_width_max, s.render_height_max)))
    }

    /// Records one evaluation into `cmd` (after `prepare`): `e`'s images, their views made by
    /// the caller and alive until the command buffer is done, at `f`'s frame.
    pub fn record(&mut self, sl: &Sl, cmd: vk::CommandBuffer, e: &Eval, f: &Frame) -> Result<(), String> {
        if self.given.is_none() {
            return Err("DLSS evaluated before its options were given".into());
        }
        let viewport = self.vp();
        let mut token: *mut c_void = std::ptr::null_mut();
        check("slGetNewFrameToken", unsafe { (sl.frame_token)(&mut token, &f.index) })?;
        // (The camera: the projection without the jitter, its inverse, the previous frame's
        // view-projection for the clip-to-previous-clip matrix.)
        let (proj, inv_proj, c2p, p2c, cam) = match f.camera {
            Some(c) => {
                let vp = mul(&view_of(&c), &c.proj);
                let inv_vp = inverse(&vp);
                let c2p = match (inv_vp, self.prev_vp) {
                    (Some(i), Some(p)) if !e.reset => mul(&i, &p),
                    _ => IDENTITY,
                };
                self.prev_vp = Some(vp);
                (c.proj, inverse(&c.proj).unwrap_or(IDENTITY), c2p, inverse(&c2p).unwrap_or(IDENTITY), Some(c))
            }
            None => {
                self.prev_vp = None;
                (IDENTITY, IDENTITY, IDENTITY, IDENTITY, None)
            }
        };
        let consts = Constants {
            base: Base::new(T_CONSTANTS, 2),
            camera_view_to_clip: proj,
            clip_to_camera_view: inv_proj,
            clip_to_lens_clip: IDENTITY,
            clip_to_prev_clip: c2p,
            prev_clip_to_clip: p2c,
            // (DLSS's convention: the sample's offset in the motion vectors' direction, NVIDIA's
            // guide 3.7.3: the opposite of the image's shift as drawn, which FSR is told. Told
            // the image's shift, DLSS's picture was 1.1-2.9 dB further from native 4K on a still
            // camera, NATIVE-TRIED.md 2026-12-11.)
            jitter_offset: [-e.jitter.0, -e.jitter.1],
            // (Streamline's vectors: a fraction of the screen, from the current place to the
            // previous; `Eval`'s scale is to pixels of the render size.)
            mvec_scale: [e.mv_scale.0 / e.render.0.max(1) as f32, e.mv_scale.1 / e.render.1.max(1) as f32],
            camera_pinhole_offset: [0.0, 0.0],
            camera_pos: cam.map_or([0.0; 3], |c| c.pos),
            camera_up: cam.map_or([0.0, 1.0, 0.0], |c| c.up),
            camera_right: cam.map_or([1.0, 0.0, 0.0], |c| c.right),
            camera_fwd: cam.map_or([0.0, 0.0, 1.0], |c| c.fwd),
            camera_near: e.near,
            camera_far: e.far,
            camera_fov: e.fov_y,
            camera_aspect_ratio: e.render.0 as f32 / e.render.1.max(1) as f32,
            motion_vectors_invalid_value: 0.0,
            depth_inverted: B_TRUE,
            camera_motion_included: B_TRUE,
            motion_vectors_3d: B_FALSE,
            reset: if e.reset { B_TRUE } else { B_FALSE },
            orthographic_projection: B_FALSE,
            motion_vectors_dilated: B_FALSE,
            motion_vectors_jittered: B_FALSE,
            min_relative_linear_depth_object_separation: 40.0,
        };
        check("slSetConstants", unsafe { (sl.set_constants)(&consts, token, &viewport) })?;
        let sampled = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC;
        let render = Extent { top: 0, left: 0, width: e.render.0, height: e.render.1 };
        let full = |i: &Img| Extent { top: 0, left: 0, width: i.width, height: i.height };
        // (Every image in a format Streamline knows: the inputs DLSS needs, or no evaluation; the
        // optional ones left out.)
        for (what, i) in [("colour", &e.color), ("output", &e.output), ("depth", &e.depth), ("motion vectors", &e.motion)] {
            if !sl_knows(i.format) {
                return Err(format!("DLSS's {what} image is {:?}, a format Streamline does not take", i.format));
            }
        }
        let mut res: Vec<(Resource, u32, Extent)> = vec![
            (resource(&e.color, sampled), BT_SCALING_IN, render),
            (resource(&e.output, vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED), BT_SCALING_OUT, full(&e.output)),
            (resource(&e.depth, vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT), BT_DEPTH, render),
            (resource(&e.motion, sampled), BT_MVEC, render),
        ];
        if let Some(x) = e.exposure.as_ref().filter(|x| sl_knows(x.format)) {
            res.push((resource(x, sampled), BT_EXPOSURE, full(x)));
        }
        if let Some(r) = e.reactive.as_ref().filter(|r| sl_knows(r.format)) {
            res.push((resource(r, sampled), BT_BIAS_CURRENT_COLOR, render));
        }
        let tags: Vec<ResourceTag> = res.iter_mut().map(|(r, ty, ext)| ResourceTag { base: Base::new(T_TAG, 1), resource: r as *mut Resource, ty: *ty, lifecycle: LIFE_VALID_UNTIL_EVALUATE, extent: *ext }).collect();
        let cb = cmd.as_raw() as *mut c_void;
        check("slSetTagForFrame", unsafe { (sl.set_tag)(token, &viewport, tags.as_ptr(), tags.len() as u32, cb) })?;
        let inputs = [&viewport.base as *const Base];
        check("slEvaluateFeature(DLSS)", unsafe { (sl.evaluate)(FEATURE_DLSS, token, inputs.as_ptr(), 1, cb) })?;
        self.evals += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The structures' sizes as Streamline's headers lay them out (x64).
    #[test]
    fn the_structures_have_the_headers_sizes() {
        assert_eq!(std::mem::size_of::<Base>(), 32);
        assert_eq!(std::mem::size_of::<Preferences>(), 144);
        assert_eq!(std::mem::offset_of!(Preferences, flags), 88);
        assert_eq!(std::mem::offset_of!(Preferences, render_api), 136);
        assert_eq!(std::mem::size_of::<Resource>(), 112);
        assert_eq!(std::mem::offset_of!(Resource, gpu_virtual_address), 88);
        assert_eq!(std::mem::size_of::<ResourceTag>(), 64);
        assert_eq!(std::mem::size_of::<Viewport>(), 40);
        assert_eq!(std::mem::offset_of!(Constants, jitter_offset), 352);
        assert_eq!(std::mem::offset_of!(Constants, depth_inverted), 444);
        assert_eq!(std::mem::offset_of!(Constants, min_relative_linear_depth_object_separation), 452);
        assert_eq!(std::mem::size_of::<Constants>(), 456);
        assert_eq!(std::mem::offset_of!(DlssOptions, dlaa_preset), 60);
        assert_eq!(std::mem::size_of::<DlssOptions>(), 88);
        assert_eq!(std::mem::offset_of!(VulkanInfo, compute_queue_index), 56);
        assert_eq!(std::mem::offset_of!(FeatureRequirements, vk_num_compute_queues), 104);
    }

    #[test]
    fn the_inverse_inverts() {
        let m: M4 = [[2.0, 0.0, 0.0, 0.0], [0.0, 3.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 2.0, 0.1, 0.0]];
        let i = inverse(&m).unwrap();
        let p = mul(&m, &i);
        for (r, row) in p.iter().enumerate() {
            for (c, x) in row.iter().enumerate() {
                assert!((x - if r == c { 1.0 } else { 0.0 }).abs() < 1e-5);
            }
        }
    }
}
