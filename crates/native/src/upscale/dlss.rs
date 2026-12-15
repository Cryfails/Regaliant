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
const T_DLSSG_OPTIONS: Guid = Guid(0xfac5f1cb, 0x2dfd, 0x4f36, [0xa1, 0xe6, 0x3a, 0x9e, 0x86, 0x52, 0x56, 0xc5]);
const T_DLSSG_STATE: Guid = Guid(0xcc8ac8e1, 0xa179, 0x44f5, [0x97, 0xfa, 0xe7, 0x41, 0x12, 0xf9, 0xbc, 0x61]);
const T_REFLEX_OPTIONS: Guid = Guid(0xf03af81a, 0x6d0b, 0x4902, [0xa6, 0x51, 0xc4, 0x96, 0x5e, 0x21, 0x54, 0x34]);
const T_REFLEX_STATE: Guid = Guid(0xf0bb5985, 0xdaf9, 0x4728, [0xb2, 0xfd, 0xae, 0x80, 0xa2, 0xbd, 0x79, 0x89]);
const T_REFLEX_REPORT: Guid = Guid(0x0d569b37, 0xa1c8, 0x4453, [0xbe, 0x4d, 0x40, 0xf4, 0xde, 0x57, 0x95, 0x2b]);
const T_REFLEX_REPORT2: Guid = Guid(0x68bb0632, 0x5e1c, 0x402b, [0x89, 0x9d, 0xb4, 0x9f, 0x63, 0x3c, 0x56, 0xc2]);
const T_PCL_STATE: Guid = Guid(0xcfa32f9b, 0x023c, 0x420e, [0x90, 0x56, 0x68, 0x32, 0xb7, 0x4f, 0x89, 0xb5]);

/// sl_version.h's kSDKVersion for 2.14.16.
const SDK_VERSION: u64 = (2 << 48) | (14 << 32) | (16 << 16) | 0xfedc;

/// sl_core_types.h's features: DLSS super resolution, Reflex, PC latency statistics (loaded by
/// Streamline with every start), DLSS frame generation.
pub const FEATURE_DLSS: u32 = 0;
pub const FEATURE_REFLEX: u32 = 3;
pub const FEATURE_PCL: u32 = 4;
pub const FEATURE_DLSS_G: u32 = 1000;

/// The files a feature needs in the upscalers' folder beside Streamline's interposer and common
/// plugin (NVIDIA's nvngx files the player's own copies, never shipped; Reflex's Vulkan library
/// from Streamline's SDK).
pub fn files_of(feature: u32) -> &'static [&'static str] {
    match feature {
        FEATURE_DLSS => &["sl.dlss.dll", "nvngx_dlss.dll"],
        FEATURE_DLSS_G => &["sl.dlss_g.dll", "nvngx_dlssg.dll"],
        FEATURE_REFLEX => &["sl.reflex.dll", "NvLowLatencyVk.dll"],
        FEATURE_PCL => &["sl.pcl.dll"],
        _ => &[],
    }
}

// PreferenceFlags.
const PF_DISABLE_CL_STATE_TRACKING: u64 = 1 << 0;
const PF_DISABLE_DEBUG_TEXT: u64 = 1 << 1;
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
pub const BT_HUDLESS: u32 = 2;
pub const BT_UI_ALPHA: u32 = 69;
pub const BT_BACKBUFFER: u32 = 53;

// ResourceLifecycle.
const LIFE_VALID_UNTIL_EVALUATE: u32 = 2;
/// sl::ResourceLifecycle: copied by Streamline into its own image in the tag's command buffer,
/// valid until the frame's present.
pub const LIFE_ONLY_VALID_NOW: u32 = 0;
pub const LIFE_VALID_UNTIL_PRESENT: u32 = 1;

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

/// sl::DLSSGOptions (version 5, sl_dlss_g.h).
#[repr(C)]
struct DlssgOptions {
    base: Base,
    mode: u32,
    num_frames_to_generate: u32,
    flags: u32,
    dynamic_res_width: u32,
    dynamic_res_height: u32,
    num_back_buffers: u32,
    mvec_depth_width: u32,
    mvec_depth_height: u32,
    color_width: u32,
    color_height: u32,
    color_buffer_format: u32,
    mvec_buffer_format: u32,
    depth_buffer_format: u32,
    hud_less_buffer_format: u32,
    ui_buffer_format: u32,
    on_error_callback: *const c_void,
    reserved15: u8,
    queue_parallelism_mode: u32,
    enable_user_interface_recomposition: u8,
    dynamic_target_frame_rate: f32,
}

/// sl::DLSSGState (version 4).
#[repr(C)]
struct DlssgState {
    base: Base,
    estimated_vram_usage_in_bytes: u64,
    status: u32,
    min_width_or_height: u32,
    num_frames_actually_presented: u32,
    num_frames_to_generate_max: u32,
    reserved4: u8,
    is_vsync_support_available: u8,
    inputs_processing_completion_fence: *mut c_void,
    last_present_inputs_processing_completion_fence_value: u64,
    is_dynamic_mfg_supported: u8,
}

// DLSSGMode, DLSSGFlags.
const DLSSG_OFF: u32 = 0;
const DLSSG_ON: u32 = 1;
const DLSSG_RETAIN_RESOURCES_WHEN_OFF: u32 = 1 << 3;

/// sl::ReflexOptions (version 1, sl_reflex.h).
#[repr(C)]
struct ReflexOptions {
    base: Base,
    mode: u32,
    frame_limit_us: u32,
    use_markers_to_optimize: bool,
    virtual_key: u16,
    id_thread: u32,
}

/// sl::ReflexReport (version 1): one frame's times as the driver saw them.
#[repr(C)]
struct ReflexReport {
    base: Base,
    frame_id: u64,
    input_sample_time: u64,
    sim_start_time: u64,
    sim_end_time: u64,
    render_submit_start_time: u64,
    render_submit_end_time: u64,
    present_start_time: u64,
    present_end_time: u64,
    driver_start_time: u64,
    driver_end_time: u64,
    os_render_queue_start_time: u64,
    os_render_queue_end_time: u64,
    gpu_render_start_time: u64,
    gpu_render_end_time: u64,
    gpu_active_render_time_us: u32,
    gpu_frame_time_us: u32,
}

/// sl::ReflexReport2 (version 1).
#[repr(C)]
struct ReflexReport2 {
    base: Base,
    camera_constructed_time: u64,
    cross_adapter_copy_time_us: u32,
}

const REFLEX_REPORTS: usize = 64;

/// sl::ReflexState (version 2).
#[repr(C)]
struct ReflexState {
    base: Base,
    low_latency_available: bool,
    latency_report_available: bool,
    stats_window_message: u32,
    frame_report: [ReflexReport; REFLEX_REPORTS],
    flash_indicator_driver_controlled: bool,
    frame_report2: [ReflexReport2; REFLEX_REPORTS],
}

/// sl::PCLState (version 1, sl_pcl.h).
#[repr(C)]
struct PclState {
    base: Base,
    stats_window_message: u32,
}

// ReflexMode.
const REFLEX_OFF: u32 = 0;
const REFLEX_LOW_LATENCY: u32 = 1;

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
type FnSetFeatureLoaded = unsafe extern "C" fn(u32, bool) -> i32;
type FnGSetOptions = unsafe extern "C" fn(*const Viewport, *const DlssgOptions) -> i32;
type FnGGetState = unsafe extern "C" fn(*const Viewport, *mut DlssgState, *const DlssgOptions) -> i32;
type FnReflexSetOptions = unsafe extern "C" fn(*const ReflexOptions) -> i32;
type FnReflexSleep = unsafe extern "C" fn(*const c_void) -> i32;
type FnReflexGetState = unsafe extern "C" fn(*mut ReflexState) -> i32;
type FnPclSetMarker = unsafe extern "C" fn(u32, *const c_void) -> i32;
type FnPclGetState = unsafe extern "C" fn(*mut PclState) -> i32;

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

/// Below Streamline's presents: what reaches the screen with frame generation.
///
/// Streamline's present (its proxy, which the presenter calls) presents DLSS-G's frame and the
/// game's own through the driver's vkQueuePresentKHR, and makes the swapchain they reach through
/// the driver's vkCreateSwapchainKHR: the interposer takes both from vulkan-1.dll by name
/// (GetProcAddress, then vkGetInstanceProcAddr and vkGetDeviceProcAddr). The interposer's import
/// of GetProcAddress is pointed at `gpa` right after it is loaded (before `slInit`, no thread of
/// its own runs yet), which hands it native's wrappers of vulkan-1.dll's two lookups, which hand
/// it native's wrappers of the present (each present below Streamline's given to the hook the
/// runtime sets: the burst of what reaches the screen, the presents' times) and of the
/// swapchain's making (`ADD_USAGE` added to its images' usage, its format and size kept).
/// Every other name passes through untouched.
pub mod below {
    use super::super::lib::Lib;
    use ash::vk;
    use std::ffi::{CStr, c_char};
    use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::Relaxed};
    use std::sync::{Mutex, OnceLock};
    use windows_sys::Win32::Foundation::{FARPROC, HMODULE};

    static REAL_GPA: AtomicUsize = AtomicUsize::new(0);
    // (A routed library's own imports, `route_lib`: the driver's functions they held.)
    static LIB_PRESENT: AtomicUsize = AtomicUsize::new(0);
    static LIB_CREATE: AtomicUsize = AtomicUsize::new(0);
    static LIB_WAIT_IDLE: AtomicUsize = AtomicUsize::new(0);
    static LIB_DEVICE_WAIT: AtomicUsize = AtomicUsize::new(0);

    /// The queue whose waits from a routed library take native's queue lock (`route_lib`): the
    /// executor's queue where the presenter shares it (null: none).
    pub static LOCKED_QUEUE: AtomicU64 = AtomicU64::new(0);
    static GIPA: AtomicUsize = AtomicUsize::new(0);
    static GDPA: AtomicUsize = AtomicUsize::new(0);
    static PRESENT: AtomicUsize = AtomicUsize::new(0);
    static CREATE: AtomicUsize = AtomicUsize::new(0);
    static ACQUIRE: AtomicUsize = AtomicUsize::new(0);
    static ACQUIRE2: AtomicUsize = AtomicUsize::new(0);
    static MARKER: AtomicUsize = AtomicUsize::new(0);
    static SLEEP: AtomicUsize = AtomicUsize::new(0);
    static SLEEP_MODE: AtomicUsize = AtomicUsize::new(0);
    static TIMINGS: AtomicUsize = AtomicUsize::new(0);

    /// The swapchain's driver calls below Streamline one at a time (2026-12-15, the validation
    /// layer: Reflex's `vkLatencySleepNV` and `vkSetLatencyMarkerNV` on the game's job threads
    /// met the vblank thread's acquire and present of the same swapchain, whose host access
    /// Vulkan wants externally synchronized). Held only for the driver's call itself: Reflex's
    /// sleep returns at once and waits on its semaphore afterwards, outside it, and the acquire
    /// and present take well under a millisecond as a rule (the presenter's census).
    static SWAPCHAIN_USE: Mutex<()> = Mutex::new(());
    static SWAPCHAIN_WAITS: AtomicU64 = AtomicU64::new(0);

    fn swapchain_use() -> std::sync::MutexGuard<'static, ()> {
        match SWAPCHAIN_USE.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
            Err(std::sync::TryLockError::WouldBlock) => {
                SWAPCHAIN_WAITS.fetch_add(1, Relaxed);
                SWAPCHAIN_USE.lock().unwrap_or_else(|e| e.into_inner())
            }
        }
    }

    /// How many of the swapchain's driver calls below Streamline waited for another (for the
    /// run's log).
    pub fn swapchain_waits() -> u64 {
        SWAPCHAIN_WAITS.load(Relaxed)
    }

    /// Usage added to the images of every swapchain made below Streamline (TRANSFER_SRC where
    /// the presenter's surface offers it, for the burst; set by the runtime).
    pub static ADD_USAGE: AtomicU32 = AtomicU32::new(0);

    /// Each present below Streamline's: the driver's present, the queue and the present's
    /// description; the hook presents (with `real`) and returns its result.
    pub type PresentHook = unsafe fn(real: vk::PFN_vkQueuePresentKHR, queue: vk::Queue, info: *const vk::PresentInfoKHR) -> vk::Result;
    static HOOK: OnceLock<PresentHook> = OnceLock::new();

    /// The runtime's hook of the presents below Streamline's (once).
    pub fn set_hook(h: PresentHook) {
        let _ = HOOK.set(h);
    }

    /// A swapchain made below Streamline: its handle, format, size, images' usage, and its place
    /// among the swapchains made there (from 1): the driver gives a swapchain made after another
    /// was destroyed that one's handle again (2026-12-12: frame generation switched off and on, a
    /// burst's capture kept the destroyed swapchain's images and the driver faulted).
    #[derive(Clone, Copy, Debug)]
    pub struct Made {
        pub swapchain: vk::SwapchainKHR,
        pub format: vk::Format,
        pub extent: vk::Extent2D,
        pub usage: vk::ImageUsageFlags,
        pub serial: u64,
    }
    static MADE: Mutex<Vec<Made>> = Mutex::new(Vec::new());
    static SERIAL: AtomicU64 = AtomicU64::new(0);

    /// The swapchain `sc` as it was made below Streamline (None: not made there).
    pub fn made(sc: vk::SwapchainKHR) -> Option<Made> {
        MADE.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().find(|m| m.swapchain == sc).copied()
    }

    static NOTES: Mutex<Vec<String>> = Mutex::new(Vec::new());

    fn note(m: String) {
        if let Ok(mut v) = NOTES.lock()
            && v.len() < 64
        {
            v.push(m);
        }
    }

    /// What happened below Streamline since the last call (for the run's log).
    pub fn take_notes() -> Vec<String> {
        std::mem::take(&mut *NOTES.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// Whether the driver's present was wrapped (a lookup of it routed here).
    pub fn wrapped() -> bool {
        PRESENT.load(Relaxed) != 0
    }

    /// The interposer's import of GetProcAddress pointed at `gpa` (said in the notes).
    pub(super) fn install(lib: &Lib) {
        REAL_GPA.store(windows_sys::Win32::System::LibraryLoader::GetProcAddress as *const () as usize, Relaxed);
        // SAFETY: `gpa` has GetProcAddress's signature; no thread of the interposer runs yet.
        match unsafe { lib.patch_import("KERNEL32.dll", "GetProcAddress", gpa as *const () as usize) } {
            Ok(_) => note("the interposer's GetProcAddress routed through native's".into()),
            Err(e) => note(format!("the interposer's GetProcAddress not routed: {e}")),
        }
    }

    fn vulkan_module() -> HMODULE {
        // SAFETY: a NUL-terminated wide name; no reference is taken.
        unsafe { windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(windows_sys::core::w!("vulkan-1.dll")) }
    }

    /// The function handed for `n` in place of `f` (the real one, kept): a wrapper, or `f`.
    /// `device`: from the device's lookup (its function preferred over the instance's).
    fn route(n: &[u8], f: usize, device: bool) -> usize {
        let keep = |at: &AtomicUsize| {
            if device || at.load(Relaxed) == 0 {
                at.store(f, Relaxed);
            }
        };
        match n {
            b"vkGetInstanceProcAddr" => {
                GIPA.store(f, Relaxed);
                gipa as *const () as usize
            }
            b"vkGetDeviceProcAddr" => {
                GDPA.store(f, Relaxed);
                gdpa as *const () as usize
            }
            b"vkQueuePresentKHR" => {
                keep(&PRESENT);
                present as *const () as usize
            }
            b"vkCreateSwapchainKHR" => {
                keep(&CREATE);
                create_swapchain as *const () as usize
            }
            b"vkAcquireNextImageKHR" => {
                keep(&ACQUIRE);
                acquire as *const () as usize
            }
            b"vkAcquireNextImage2KHR" => {
                keep(&ACQUIRE2);
                acquire2 as *const () as usize
            }
            b"vkSetLatencyMarkerNV" => {
                keep(&MARKER);
                latency_marker as *const () as usize
            }
            b"vkLatencySleepNV" => {
                keep(&SLEEP);
                latency_sleep as *const () as usize
            }
            b"vkSetLatencySleepModeNV" => {
                keep(&SLEEP_MODE);
                latency_sleep_mode as *const () as usize
            }
            b"vkGetLatencyTimingsNV" => {
                keep(&TIMINGS);
                latency_timings as *const () as usize
            }
            _ => f,
        }
    }

    type FnAcquire = unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, u64, vk::Semaphore, vk::Fence, *mut u32) -> vk::Result;
    type FnAcquire2 = unsafe extern "system" fn(vk::Device, *const std::ffi::c_void, *mut u32) -> vk::Result;
    type FnLatency = unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, *const std::ffi::c_void) -> vk::Result;
    type FnLatencyVoid = unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, *const std::ffi::c_void);

    /// How long an acquire holds `swapchain_use` at a time.
    const ACQUIRE_SLICE: u64 = 2_000_000;

    /// An acquire waiting up to `timeout` ns in slices, each under `swapchain_use` and the lock
    /// free between them: held through an endless acquire, it would keep the present that frees
    /// the image, and the latency calls, waiting for good. (An acquire that times out leaves its
    /// semaphore and fence as they were, so it is made again.)
    pub(super) fn acquire_sliced(timeout: u64, mut real: impl FnMut(u64) -> vk::Result) -> vk::Result {
        let t0 = std::time::Instant::now();
        let mut left = timeout;
        loop {
            let r = {
                let _g = swapchain_use();
                real(left.min(ACQUIRE_SLICE))
            };
            if !matches!(r, vk::Result::TIMEOUT | vk::Result::NOT_READY) || left <= ACQUIRE_SLICE {
                return r;
            }
            std::thread::sleep(std::time::Duration::from_micros(100));
            if timeout != u64::MAX {
                // (At least one last try, with what is left.)
                left = timeout.saturating_sub(t0.elapsed().as_nanos() as u64).max(1);
            }
        }
    }

    // (Each the driver's function, kept when it was routed here, called under `swapchain_use`.)
    unsafe extern "system" fn acquire(d: vk::Device, sc: vk::SwapchainKHR, timeout: u64, sem: vk::Semaphore, fence: vk::Fence, idx: *mut u32) -> vk::Result {
        // SAFETY: the driver's vkAcquireNextImageKHR (`route`).
        let real = unsafe { std::mem::transmute::<usize, FnAcquire>(ACQUIRE.load(Relaxed)) };
        acquire_sliced(timeout, |t| unsafe { real(d, sc, t, sem, fence, idx) })
    }
    unsafe extern "system" fn acquire2(d: vk::Device, info: *const std::ffi::c_void, idx: *mut u32) -> vk::Result {
        // SAFETY: the driver's vkAcquireNextImage2KHR (`route`).
        let real = unsafe { std::mem::transmute::<usize, FnAcquire2>(ACQUIRE2.load(Relaxed)) };
        // SAFETY: the caller's VkAcquireNextImageInfoKHR, copied with a slice's timeout.
        let asked = unsafe { *info.cast::<vk::AcquireNextImageInfoKHR<'_>>() };
        acquire_sliced(asked.timeout, |t| {
            let mut one = asked;
            one.timeout = t;
            unsafe { real(d, (&raw const one).cast(), idx) }
        })
    }
    unsafe extern "system" fn latency_marker(d: vk::Device, sc: vk::SwapchainKHR, info: *const std::ffi::c_void) {
        // SAFETY: the driver's vkSetLatencyMarkerNV (`route`).
        let real = unsafe { std::mem::transmute::<usize, FnLatencyVoid>(MARKER.load(Relaxed)) };
        let _g = swapchain_use();
        unsafe { real(d, sc, info) }
    }
    unsafe extern "system" fn latency_sleep(d: vk::Device, sc: vk::SwapchainKHR, info: *const std::ffi::c_void) -> vk::Result {
        // SAFETY: the driver's vkLatencySleepNV (`route`): it returns at once, its semaphore
        // signalled later.
        let real = unsafe { std::mem::transmute::<usize, FnLatency>(SLEEP.load(Relaxed)) };
        let _g = swapchain_use();
        unsafe { real(d, sc, info) }
    }
    unsafe extern "system" fn latency_sleep_mode(d: vk::Device, sc: vk::SwapchainKHR, info: *const std::ffi::c_void) -> vk::Result {
        // SAFETY: the driver's vkSetLatencySleepModeNV (`route`).
        let real = unsafe { std::mem::transmute::<usize, FnLatency>(SLEEP_MODE.load(Relaxed)) };
        let _g = swapchain_use();
        unsafe { real(d, sc, info) }
    }
    unsafe extern "system" fn latency_timings(d: vk::Device, sc: vk::SwapchainKHR, info: *const std::ffi::c_void) {
        // SAFETY: the driver's vkGetLatencyTimingsNV (`route`).
        let real = unsafe { std::mem::transmute::<usize, FnLatencyVoid>(TIMINGS.load(Relaxed)) };
        let _g = swapchain_use();
        unsafe { real(d, sc, info) }
    }

    /// The driver's present under `swapchain_use` (what the hook is given as `real`).
    unsafe extern "system" fn present_locked(queue: vk::Queue, info: *const vk::PresentInfoKHR) -> vk::Result {
        // SAFETY: the driver's present, kept when it was routed here.
        let real: vk::PFN_vkQueuePresentKHR = unsafe { std::mem::transmute::<usize, vk::PFN_vkQueuePresentKHR>(PRESENT.load(Relaxed)) };
        let _g = swapchain_use();
        unsafe { real(queue, info) }
    }

    /// `lib`'s own imports of the driver's present, swapchain making and queue and device waits
    /// routed through native's (AMD's frame generation library, which calls vulkan-1.dll itself
    /// rather than through Streamline): its presents through the hook (`set_hook`), its
    /// swapchains made with `ADD_USAGE` and kept (`made`), its waits for `LOCKED_QUEUE` and the
    /// executor's queue under native's queue lock (`lib_device_wait_idle`).
    /// What happened to each, for the log.
    pub fn route_lib(lib: &Lib) -> Vec<String> {
        let mut said = Vec::new();
        let routes: [(&str, usize, &AtomicUsize); 4] = [
            ("vkQueuePresentKHR", lib_present as *const () as usize, &LIB_PRESENT),
            ("vkCreateSwapchainKHR", lib_create as *const () as usize, &LIB_CREATE),
            ("vkQueueWaitIdle", lib_wait_idle as *const () as usize, &LIB_WAIT_IDLE),
            ("vkDeviceWaitIdle", lib_device_wait_idle as *const () as usize, &LIB_DEVICE_WAIT),
        ];
        for (name, with, at) in routes {
            if at.load(Relaxed) != 0 {
                continue;
            }
            // SAFETY: wrappers with the imports' signatures; none of the library's threads runs
            // and nothing of it is called yet.
            match unsafe { lib.patch_import("vulkan-1.dll", name, with) } {
                Ok(old) => {
                    at.store(old, Relaxed);
                    said.push(format!("{name} routed through native's"));
                }
                Err(e) => said.push(format!("{name} not routed: {e}")),
            }
        }
        said
    }

    unsafe extern "system" fn lib_present(queue: vk::Queue, info: *const vk::PresentInfoKHR) -> vk::Result {
        // SAFETY: the library's import of the driver's present, kept by `route_lib`.
        let real: vk::PFN_vkQueuePresentKHR = unsafe { std::mem::transmute::<usize, vk::PFN_vkQueuePresentKHR>(LIB_PRESENT.load(Relaxed)) };
        match HOOK.get() {
            // SAFETY: the hook's contract: it presents with `real`.
            Some(h) => unsafe { h(real, queue, info) },
            None => unsafe { real(queue, info) },
        }
    }

    unsafe extern "system" fn lib_create(device: vk::Device, ci: *const vk::SwapchainCreateInfoKHR<'_>, alloc: *const vk::AllocationCallbacks<'_>, out: *mut vk::SwapchainKHR) -> vk::Result {
        // SAFETY: the library's import of the driver's function, kept by `route_lib`.
        let real: vk::PFN_vkCreateSwapchainKHR = unsafe { std::mem::transmute::<usize, vk::PFN_vkCreateSwapchainKHR>(LIB_CREATE.load(Relaxed)) };
        unsafe { create_with(real, device, ci, alloc, out) }
    }

    /// The library's wait for a queue to empty: for `LOCKED_QUEUE`, an empty submission with a
    /// fence under native's queue lock, then the fence waited for without it (native's
    /// submissions go on meanwhile; a wait under the lock would hold them).
    unsafe extern "system" fn lib_wait_idle(queue: vk::Queue) -> vk::Result {
        use ash::vk::Handle;
        // SAFETY: the library's import of the driver's function, kept by `route_lib`.
        let real: vk::PFN_vkQueueWaitIdle = unsafe { std::mem::transmute::<usize, vk::PFN_vkQueueWaitIdle>(LIB_WAIT_IDLE.load(Relaxed)) };
        let locked = LOCKED_QUEUE.load(Relaxed);
        if locked == 0 || queue.as_raw() != locked {
            return unsafe { real(queue) };
        }
        match QUEUE_FNS.get() {
            // SAFETY: the device's functions, the queue native's locked one.
            Some(d) => unsafe { locked_wait(d, queue) },
            None => {
                let _g = crate::gpu::queue_lock();
                unsafe { real(queue) }
            }
        }
    }

    /// The wait for native's locked queue `queue` to empty: an empty submission with a fence
    /// under native's queue lock, then the fence waited for without it.
    ///
    /// # Safety
    /// `queue` is `d`'s, and native's queue lock guards it.
    unsafe fn locked_wait(d: &ash::Device, queue: vk::Queue) -> vk::Result {
        // SAFETY: the caller's contract; the fence made, waited for and destroyed here.
        unsafe {
            let fence = match d.create_fence(&vk::FenceCreateInfo::default(), None) {
                Ok(f) => f,
                Err(e) => return e,
            };
            let r = {
                let _g = crate::gpu::queue_lock();
                d.queue_submit(queue, &[], fence)
            };
            let r = r.and_then(|()| d.wait_for_fences(&[fence], true, u64::MAX));
            d.destroy_fence(fence, None);
            match r {
                Ok(()) => vk::Result::SUCCESS,
                Err(e) => e,
            }
        }
    }

    /// The library's wait for the whole device: native's queues that can hold its work waited
    /// for one at a time (`gpu::device_wait_queues`) rather than the driver's device wait, which
    /// uses every queue of the device while the executor's thread submits to its own (the
    /// validation layer named it each time frame generation was turned on or off, runs
    /// 20261211-065940 and -073820). The executor's queue as `locked_wait`; the presenter's queue
    /// and AMD's own with the driver's queue wait, as the library's own calls do (their threads
    /// are the caller's and the library's).
    unsafe extern "system" fn lib_device_wait_idle(device: vk::Device) -> vk::Result {
        // SAFETY: the library's import of the driver's function, kept by `route_lib`.
        let real: vk::PFN_vkDeviceWaitIdle = unsafe { std::mem::transmute::<usize, vk::PFN_vkDeviceWaitIdle>(LIB_DEVICE_WAIT.load(Relaxed)) };
        let queues = crate::gpu::device_wait_queues();
        let Some(d) = QUEUE_FNS.get().filter(|d| d.handle() == device && !queues.is_empty()) else {
            return unsafe { real(device) };
        };
        let mut r = vk::Result::SUCCESS;
        for (q, locked) in queues {
            // SAFETY: the device's own queues (`device_wait_queues`); a locked one under native's
            // queue lock.
            let w = if locked {
                unsafe { locked_wait(d, q) }
            } else {
                unsafe { d.queue_wait_idle(q) }.map_or_else(|e| e, |()| vk::Result::SUCCESS)
            };
            if r == vk::Result::SUCCESS {
                r = w;
            }
        }
        r
    }

    /// The device's functions for `lib_wait_idle` and `lib_device_wait_idle` (set when AMD's
    /// swapchain is first made).
    pub static QUEUE_FNS: OnceLock<ash::Device> = OnceLock::new();

    type Gpa = unsafe extern "system" fn(HMODULE, *const u8) -> FARPROC;

    unsafe extern "system" fn gpa(m: HMODULE, name: *const u8) -> FARPROC {
        // SAFETY: KERNEL32's GetProcAddress, kept before the import was pointed here.
        let real: Gpa = unsafe { std::mem::transmute::<usize, Gpa>(REAL_GPA.load(Relaxed)) };
        let f = unsafe { real(m, name) };
        match f {
            // (A name, not an ordinal, of vulkan-1.dll's.)
            Some(fp) if (name as usize) >> 16 != 0 && !m.is_null() && m == vulkan_module() => {
                // SAFETY: the caller's NUL-terminated name; the address routed has the name's
                // function's type.
                let n = unsafe { CStr::from_ptr(name as *const c_char) }.to_bytes();
                Some(unsafe { std::mem::transmute::<usize, unsafe extern "system" fn() -> isize>(route(n, fp as usize, false)) })
            }
            _ => f,
        }
    }

    unsafe extern "system" fn gipa(instance: vk::Instance, name: *const c_char) -> vk::PFN_vkVoidFunction {
        // SAFETY: vulkan-1.dll's vkGetInstanceProcAddr, kept when it was routed here.
        let real: vk::PFN_vkGetInstanceProcAddr = unsafe { std::mem::transmute::<usize, vk::PFN_vkGetInstanceProcAddr>(GIPA.load(Relaxed)) };
        let f = unsafe { real(instance, name) };
        match f {
            Some(fp) if !name.is_null() => {
                // SAFETY: as in `gpa`.
                let n = unsafe { CStr::from_ptr(name) }.to_bytes();
                Some(unsafe { std::mem::transmute::<usize, unsafe extern "system" fn()>(route(n, fp as usize, false)) })
            }
            _ => f,
        }
    }

    unsafe extern "system" fn gdpa(device: vk::Device, name: *const c_char) -> vk::PFN_vkVoidFunction {
        // SAFETY: vulkan-1.dll's vkGetDeviceProcAddr, kept when it was routed here.
        let real: vk::PFN_vkGetDeviceProcAddr = unsafe { std::mem::transmute::<usize, vk::PFN_vkGetDeviceProcAddr>(GDPA.load(Relaxed)) };
        let f = unsafe { real(device, name) };
        match f {
            Some(fp) if !name.is_null() => {
                // SAFETY: as in `gpa`.
                let n = unsafe { CStr::from_ptr(name) }.to_bytes();
                Some(unsafe { std::mem::transmute::<usize, unsafe extern "system" fn()>(route(n, fp as usize, true)) })
            }
            _ => f,
        }
    }

    unsafe extern "system" fn present(queue: vk::Queue, info: *const vk::PresentInfoKHR) -> vk::Result {
        let real: vk::PFN_vkQueuePresentKHR = present_locked;
        match HOOK.get() {
            // SAFETY: the hook's contract: it presents with `real`.
            Some(h) => unsafe { h(real, queue, info) },
            None => unsafe { real(queue, info) },
        }
    }

    unsafe extern "system" fn create_swapchain(device: vk::Device, ci: *const vk::SwapchainCreateInfoKHR<'_>, alloc: *const vk::AllocationCallbacks<'_>, out: *mut vk::SwapchainKHR) -> vk::Result {
        // SAFETY: the driver's vkCreateSwapchainKHR, kept when it was routed here.
        let real: vk::PFN_vkCreateSwapchainKHR = unsafe { std::mem::transmute::<usize, vk::PFN_vkCreateSwapchainKHR>(CREATE.load(Relaxed)) };
        unsafe { create_with(real, device, ci, alloc, out) }
    }

    /// A swapchain made with the driver's `real`, `ADD_USAGE` added (as asked where the driver
    /// refuses it), kept for `made`.
    unsafe fn create_with(real: vk::PFN_vkCreateSwapchainKHR, device: vk::Device, ci: *const vk::SwapchainCreateInfoKHR<'_>, alloc: *const vk::AllocationCallbacks<'_>, out: *mut vk::SwapchainKHR) -> vk::Result {
        // SAFETY: the caller's description, copied with the usage added.
        let add = vk::ImageUsageFlags::from_raw(ADD_USAGE.load(Relaxed));
        let mut c = unsafe { *ci };
        let asked = c.image_usage;
        c.image_usage |= add;
        let mut r = unsafe { real(device, &c, alloc, out) };
        if r != vk::Result::SUCCESS && c.image_usage != asked {
            note(format!("a swapchain below an SDK not made with {add:?} added ({r}): made as asked"));
            c.image_usage = asked;
            r = unsafe { real(device, &c, alloc, out) };
        }
        if r == vk::Result::SUCCESS {
            // SAFETY: written by the driver's call.
            let sc = unsafe { *out };
            let mut v = MADE.lock().unwrap_or_else(|e| e.into_inner());
            if v.len() >= 32 {
                v.remove(0);
            }
            let serial = SERIAL.fetch_add(1, Relaxed) + 1;
            v.push(Made { swapchain: sc, format: c.image_format, extent: c.image_extent, usage: c.image_usage, serial });
            note(format!("a swapchain made below an SDK: {}x{} {:?}, {} images at least, {:?}, its images {:?}", c.image_extent.width, c.image_extent.height, c.image_format, c.min_image_count, c.present_mode, c.image_usage));
        } else {
            note(format!("a swapchain below an SDK not made: {r}"));
        }
        r
    }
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
    /// Queues of an optical flow family of its own (DLSS-G's native optical flow; without
    /// them it runs its optical flow another way).
    pub optical_flow_queues: u32,
    /// sl::FeatureRequirementFlags (4 Vulkan, 8 vertical sync off while it runs, 16 the
    /// system's hardware scheduling).
    pub flags: u32,
    /// The driver it found and the one it needs (major, minor, build).
    pub driver: ((u32, u32, u32), (u32, u32, u32)),
}

impl Requirements {
    /// These and `o`'s together: every extension and feature once, the queues added (each
    /// plugin's own, as Streamline's own device path adds them).
    pub fn merge(&mut self, o: &Requirements) {
        for (to, from) in [(&mut self.instance_exts, &o.instance_exts), (&mut self.device_exts, &o.device_exts)] {
            for e in from {
                if !to.contains(e) {
                    to.push(e.clone());
                }
            }
        }
        for (to, from) in [(&mut self.features12, &o.features12), (&mut self.features13, &o.features13)] {
            for f in from {
                if !to.contains(f) {
                    to.push(f.clone());
                }
            }
        }
        self.graphics_queues += o.graphics_queues;
        self.compute_queues += o.compute_queues;
        self.optical_flow_queues += o.optical_flow_queues;
        self.flags |= o.flags;
        self.driver.1 = self.driver.1.max(o.driver.1);
    }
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
    set_feature_loaded: FnSetFeatureLoaded,
    _shutdown: FnShutdown,
    /// The features `slInit` was asked to load.
    pub features: Vec<u32>,
    /// Held from a frame token's taking to its last use (`frame_lock`).
    frames: std::sync::Mutex<()>,
}

/// The window Streamline's common library is told has the focus (0: its own answer).
static FOCUS_ANSWER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// sl.common.dll's GetForegroundWindow once `Sl::answer_focus` pointed it here.
unsafe extern "system" fn sl_foreground_window() -> windows_sys::Win32::Foundation::HWND {
    FOCUS_ANSWER.load(std::sync::atomic::Ordering::Relaxed) as windows_sys::Win32::Foundation::HWND
}

// SAFETY: Streamline's functions are thread-safe by its guide; the module handle is process-wide.
unsafe impl Send for Sl {}
unsafe impl Sync for Sl {}

/// The NGX project id the evaluations go under (an id of native's own: an engine of its own
/// without an NVIDIA application id).
const PROJECT_ID: &CStr = c"6f0c2b1e-5d4a-4c7e-9a3b-2e8d71f4c905";

impl Sl {
    /// sl.interposer.dll in `dir`, loaded once NVIDIA's signature verifies, and `slInit` with
    /// `features` (DLSS; DLSS-G with Reflex): manual hooking, frame-based tags, Vulkan, no
    /// downloads (`eAllowOTA` and `eLoadDownloadedPlugins` off), no debug text, its plugins and
    /// NVIDIA's files from `dir`; its own log file in `logs` where given.
    pub fn load(dir: &Path, logs: Option<&Path>, features: &[u32]) -> Result<Sl, String> {
        let path = dir.join("sl.interposer.dll");
        for need in std::iter::once("sl.common.dll").chain(features.iter().flat_map(|&f| files_of(f).iter().copied())) {
            if !dir.join(need).is_file() {
                return Err(format!("{need} is not in {}", dir.display()));
            }
        }
        let lib = Lib::load(&path, &["NVIDIA"])?;
        below::install(&lib);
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
            set_feature_loaded: lib.sym("slSetFeatureLoaded")?,
            _shutdown: lib.sym("slShutdown")?,
            features: features.to_vec(),
            frames: std::sync::Mutex::new(()),
            signer: lib.signer.clone(),
            path: path.clone(),
            _lib: lib,
        };
        let wdir: Vec<u16> = dir.as_os_str().to_string_lossy().encode_utf16().chain(std::iter::once(0)).collect();
        let paths = [wdir.as_ptr()];
        let wlogs: Option<Vec<u16>> = logs.map(|l| l.as_os_str().to_string_lossy().encode_utf16().chain(std::iter::once(0)).collect());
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
            flags: PF_DISABLE_CL_STATE_TRACKING | PF_DISABLE_DEBUG_TEXT | PF_USE_MANUAL_HOOKING | PF_FRAME_BASED_TAGGING,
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
        self.requirements_of(FEATURE_DLSS)
    }

    /// What `feature` needs of the instance and the device.
    pub fn requirements_of(&self, feature: u32) -> Result<Requirements, String> {
        // SAFETY: a zeroed structure of plain fields and pointers, its head set.
        let mut r: FeatureRequirements = unsafe { std::mem::zeroed() };
        r.base = Base::new(T_REQUIREMENTS, 2);
        check(&format!("slGetFeatureRequirements({})", feature_name(feature)), unsafe { (self.requirements)(feature, &mut r) })?;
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
            optical_flow_queues: r.vk_num_optical_flow_queues,
            flags: r.flags,
            driver: (v(r.driver_detected), v(r.driver_required)),
        })
    }

    /// Whether DLSS runs on `pdev` (its card and driver).
    pub fn supported(&self, pdev: vk::PhysicalDevice) -> Result<(), String> {
        self.supported_of(FEATURE_DLSS, pdev)
    }

    /// Whether `feature` runs on `pdev` (its card, driver and system).
    pub fn supported_of(&self, feature: u32, pdev: vk::PhysicalDevice) -> Result<(), String> {
        let a = AdapterInfo { base: Base::new(T_ADAPTER, 1), luid: std::ptr::null_mut(), luid_size: 0, vk_physical_device: pdev.as_raw() as *mut c_void };
        check(&format!("slIsFeatureSupported({})", feature_name(feature)), unsafe { (self.supported)(feature, &a) })
    }

    /// Streamline's common library told that `hwnd` has the focus whatever window has it: its
    /// import of GetForegroundWindow pointed at native's answer. DLSS-G generates no frames for
    /// a window without the focus ("window not focused" in its log), and test runs keep the
    /// game's window behind the user's windows: for those runs only, so DLSS-G runs there as it
    /// runs for a player whose window has the focus.
    pub fn answer_focus(&self, hwnd: usize) -> Result<(), String> {
        let dir = self.path.parent().ok_or("no upscalers folder")?;
        let h = super::lib::module_in(dir, "sl.common.dll")?;
        FOCUS_ANSWER.store(hwnd, std::sync::atomic::Ordering::Relaxed);
        // SAFETY: sl.common.dll stays loaded while Streamline runs (for the process); the
        // answer has GetForegroundWindow's signature.
        unsafe { super::lib::patch_module_import(h, &dir.join("sl.common.dll"), "USER32.dll", "GetForegroundWindow", sl_foreground_window as *const () as usize) }.map(|_| ())
    }

    /// `feature` loaded or unloaded (DLSS-G: unloaded while it is off, so the swapchain made
    /// then is the window system's own; the guide's section 18).
    pub fn set_feature_loaded(&self, feature: u32, loaded: bool) -> Result<(), String> {
        check(&format!("slSetFeatureLoaded({}, {loaded})", feature_name(feature)), unsafe { (self.set_feature_loaded)(feature, loaded) })
    }

    /// Held around a frame token's taking and its uses: Streamline's tokens are a ring of six,
    /// the next one taken for another frame over the oldest, and the threads that speak of frames
    /// (the step, the executor, the presenter) take them for different frames.
    pub fn frame_lock(&self) -> std::sync::MutexGuard<'_, ()> {
        self.frames.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Streamline's frame token for `index` (the same token for the same index in a row; its
    /// ring holds `MAX_FRAMES_IN_FLIGHT` of them). Taken and used under `frame_lock`.
    pub fn token(&self, index: u32) -> Result<*mut c_void, String> {
        let mut token: *mut c_void = std::ptr::null_mut();
        check("slGetNewFrameToken", unsafe { (self.frame_token)(&mut token, &index) })?;
        Ok(token)
    }

    /// The device made with the requirements, told to Streamline: its queues for its own work the
    /// first ones after native's (`graphics` and `compute`: family, index), and its optical flow
    /// queue where the device has one for it.
    pub fn set_vulkan_info(&self, instance: vk::Instance, device: vk::Device, pdev: vk::PhysicalDevice, graphics: (u32, u32), compute: (u32, u32), optical_flow: Option<(u32, u32)>) -> Result<(), String> {
        let info = VulkanInfo {
            base: Base::new(T_VULKAN_INFO, 3),
            device: device.as_raw() as *mut c_void,
            instance: instance.as_raw() as *mut c_void,
            physical_device: pdev.as_raw() as *mut c_void,
            compute_queue_index: compute.1,
            compute_queue_family: compute.0,
            graphics_queue_index: graphics.1,
            graphics_queue_family: graphics.0,
            optical_flow_queue_index: optical_flow.map_or(0, |o| o.1),
            optical_flow_queue_family: optical_flow.map_or(0, |o| o.0),
            use_native_optical_flow: optical_flow.is_some(),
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
        self.free_feature(FEATURE_DLSS, viewport)
    }

    /// `feature`'s resources of `viewport` freed.
    pub fn free_feature(&self, feature: u32, viewport: u32) -> Result<(), String> {
        let v = Viewport { base: Base::new(T_VIEWPORT, 1), value: viewport };
        check(&format!("slFreeResources({})", feature_name(feature)), unsafe { (self.free_resources)(feature, &v) })
    }

    /// A plugin's function (`slGetFeatureFunction`).
    fn function(&self, feature: u32, name: &CStr) -> Result<*mut c_void, String> {
        let mut f: *mut c_void = std::ptr::null_mut();
        check(&format!("slGetFeatureFunction({})", name.to_string_lossy()), unsafe { (self.feature_function)(feature, name.as_ptr(), &mut f) })?;
        if f.is_null() { Err(format!("{} has no {}", feature_name(feature), name.to_string_lossy())) } else { Ok(f) }
    }
}

/// A feature's name for messages.
pub fn feature_name(f: u32) -> &'static str {
    match f {
        FEATURE_DLSS => "DLSS",
        FEATURE_REFLEX => "Reflex",
        FEATURE_PCL => "PCL",
        FEATURE_DLSS_G => "DLSS-G",
        _ => "a feature",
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
    given: Option<(u32, (u32, u32), bool, u32)>,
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
/// One frame's view as Streamline's constants take it (`constants`): the render size, the
/// jitter in render pixels as the image's shift, the motion vectors' scale to render pixels,
/// the camera's planes and field of view, a cut, the camera.
#[derive(Clone, Copy, Debug)]
pub struct View {
    pub render: (u32, u32),
    pub jitter: (f32, f32),
    pub mv_scale: (f32, f32),
    pub near: f32,
    pub far: f32,
    pub fov_y: f32,
    pub reset: bool,
    pub camera: Option<Camera>,
}

/// Streamline's constants for `v` (`prev_vp`: the last frame's view-projection, kept for the
/// next; none at a cut or without a camera).
fn constants(v: &View, prev_vp: &mut Option<M4>) -> Constants {
    // (The camera: the projection without the jitter, its inverse, the previous frame's
    // view-projection for the clip-to-previous-clip matrix.)
    let (proj, inv_proj, c2p, p2c, cam) = match v.camera {
        Some(c) => {
            let vp = mul(&view_of(&c), &c.proj);
            let inv_vp = inverse(&vp);
            let c2p = match (inv_vp, *prev_vp) {
                (Some(i), Some(p)) if !v.reset => mul(&i, &p),
                _ => IDENTITY,
            };
            *prev_vp = Some(vp);
            (c.proj, inverse(&c.proj).unwrap_or(IDENTITY), c2p, inverse(&c2p).unwrap_or(IDENTITY), Some(c))
        }
        None => {
            *prev_vp = None;
            (IDENTITY, IDENTITY, IDENTITY, IDENTITY, None)
        }
    };
    Constants {
        base: Base::new(T_CONSTANTS, 2),
        camera_view_to_clip: proj,
        clip_to_camera_view: inv_proj,
        clip_to_lens_clip: IDENTITY,
        clip_to_prev_clip: c2p,
        prev_clip_to_clip: p2c,
        jitter_offset: [v.jitter.0, v.jitter.1],
        // (Streamline's vectors: a fraction of the screen, from the current place to the
        // previous; the view's scale is to pixels of the render size.)
        mvec_scale: [v.mv_scale.0 / v.render.0.max(1) as f32, v.mv_scale.1 / v.render.1.max(1) as f32],
        camera_pinhole_offset: [0.0, 0.0],
        camera_pos: cam.map_or([0.0; 3], |c| c.pos),
        camera_up: cam.map_or([0.0, 1.0, 0.0], |c| c.up),
        camera_right: cam.map_or([1.0, 0.0, 0.0], |c| c.right),
        camera_fwd: cam.map_or([0.0, 0.0, 1.0], |c| c.fwd),
        camera_near: v.near,
        camera_far: v.far,
        camera_fov: v.fov_y,
        camera_aspect_ratio: v.render.0 as f32 / v.render.1.max(1) as f32,
        motion_vectors_invalid_value: 0.0,
        depth_inverted: B_TRUE,
        camera_motion_included: B_TRUE,
        motion_vectors_3d: B_FALSE,
        reset: if v.reset { B_TRUE } else { B_FALSE },
        orthographic_projection: B_FALSE,
        motion_vectors_dilated: B_FALSE,
        motion_vectors_jittered: B_FALSE,
        min_relative_linear_depth_object_separation: 40.0,
    }
}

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
        // SAFETY: the functions' declarations are sl_dlss.h's.
        let set_options: FnSetOptions = unsafe { std::mem::transmute(sl.function(FEATURE_DLSS, c"slDLSSSetOptions")?) };
        let optimal: FnOptimal = unsafe { std::mem::transmute(sl.function(FEATURE_DLSS, c"slDLSSGetOptimalSettings")?) };
        Ok(Dlss { set_options, optimal, viewport: 0, given: None, evals: 0, prev_vp: None })
    }

    fn vp(&self) -> Viewport {
        Viewport { base: Base::new(T_VIEWPORT, 1), value: self.viewport }
    }

    /// DLSS set for `mode` at `out` (`auto_exposure`: its own estimate, no exposure image): at a
    /// change a new viewport, the old one returned for `Sl::free_viewport` once the GPU is past
    /// it.
    pub fn prepare(&mut self, mode: Mode, out: (u32, u32), auto_exposure: bool, preset: u32) -> Result<Option<u32>, String> {
        let m = dlss_mode(mode);
        if self.given == Some((m, out, auto_exposure, preset)) {
            return Ok(None);
        }
        let old = self.given.map(|_| self.viewport);
        if old.is_some() {
            self.viewport += 1;
        }
        let o = Self::options(m, out, auto_exposure, preset);
        check("slDLSSSetOptions", unsafe { (self.set_options)(&self.vp(), &o) })?;
        self.given = Some((m, out, auto_exposure, preset));
        self.evals = 0;
        self.prev_vp = None;
        Ok(old)
    }

    /// `preset`: the model for every mode (`DLSSPreset`, Streamline's sl_dlss.h 2.14.16: 0 the
    /// default, NVIDIA's choice for each mode; 10 J, 11 K, 12 L, 13 M).
    fn options(mode: u32, out: (u32, u32), auto_exposure: bool, preset: u32) -> DlssOptions {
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
            dlaa_preset: preset,
            quality_preset: preset,
            balanced_preset: preset,
            performance_preset: preset,
            ultra_performance_preset: preset,
            ultra_quality_preset: preset,
            use_auto_exposure: if auto_exposure { B_TRUE } else { B_FALSE },
            alpha_upscaling_enabled: B_FALSE,
        }
    }

    /// DLSS's render sizes for `mode` at `out`: the optimal one, the least and the most.
    pub fn render_sizes(&self, mode: Mode, out: (u32, u32)) -> Result<((u32, u32), (u32, u32), (u32, u32)), String> {
        let o = Self::options(dlss_mode(mode), out, false, 0);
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
        let _frame = sl.frame_lock();
        let token = sl.token(f.index)?;
        let view = View {
            render: e.render,
            // (The image's shift as drawn, as FSR and XeSS are told: with each frame told its
            // own jitter, DLSS Quality's detail rose from 0.70 to 0.86 of the reference's
            // standing and from 0.57 to 0.84 turning against the opposite sign, DLAA's from 0.80
            // to 0.85 and 0.72 to 0.83; run -212509. The opposite sign kept until then came from
            // a test made while every frame was told another frame's jitter.)
            jitter: e.jitter,
            mv_scale: e.mv_scale,
            near: e.near,
            far: e.far,
            fov_y: e.fov_y,
            reset: e.reset,
            camera: f.camera,
        };
        let consts = constants(&view, &mut self.prev_vp);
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

// ---- Frame generation (DLSS-G) with Reflex and PCL (NATIVE-UPSCALERS.md "Frame generation") ----

/// The last frame's view-projection for the next frame's constants (one for each viewport).
#[derive(Clone, Copy, Debug, Default)]
pub struct Prev(Option<M4>);

impl Prev {
    pub const fn new() -> Prev {
        Prev(None)
    }
}

/// An image tagged for a viewport (`Sl::tag`): None for a null tag (the guide's rule while the
/// inputs are not valid: loads, menus, videos), its buffer type, lifecycle and area (x, y,
/// width, height; all zero: the whole image).
#[derive(Clone, Copy, Debug)]
pub struct Tag {
    pub img: Option<Img>,
    pub usage: vk::ImageUsageFlags,
    pub ty: u32,
    pub life: u32,
    pub area: (u32, u32, u32, u32),
}

/// The depth and motion vectors' buffer types for DLSS-G's tags.
pub const BT_DEPTH_G: u32 = BT_DEPTH;
pub const BT_MVEC_G: u32 = BT_MVEC;

impl Sl {
    /// Streamline's constants for `viewport` at `frame` (once a frame for each viewport: the
    /// guide's rule).
    pub fn set_view(&self, frame: u32, viewport: u32, v: &View, prev: &mut Prev) -> Result<(), String> {
        let _frame = self.frame_lock();
        let token = self.token(frame)?;
        let c = constants(v, &mut prev.0);
        let vp = Viewport { base: Base::new(T_VIEWPORT, 1), value: viewport };
        check("slSetConstants", unsafe { (self.set_constants)(&c, token, &vp) })
    }

    /// `tags` for `viewport` at `frame`, recorded into `cmd` where Streamline copies an image at
    /// once (`LIFE_ONLY_VALID_NOW`; a null command buffer where none is copied).
    pub fn tag(&self, frame: u32, viewport: u32, tags: &[Tag], cmd: vk::CommandBuffer) -> Result<(), String> {
        let _frame = self.frame_lock();
        let token = self.token(frame)?;
        let vp = Viewport { base: Base::new(T_VIEWPORT, 1), value: viewport };
        let mut res: Vec<Option<Resource>> = tags.iter().map(|t| t.img.as_ref().map(|i| resource(i, t.usage))).collect();
        let list: Vec<ResourceTag> = tags
            .iter()
            .zip(res.iter_mut())
            .map(|(t, r)| {
                let extent = match (t.area, t.img) {
                    ((0, 0, 0, 0), Some(i)) => Extent { top: 0, left: 0, width: i.width, height: i.height },
                    ((x, y, w, h), _) => Extent { top: y, left: x, width: w, height: h },
                };
                ResourceTag { base: Base::new(T_TAG, 1), resource: r.as_mut().map_or(std::ptr::null_mut(), |r| r as *mut Resource), ty: t.ty, lifecycle: t.life, extent }
            })
            .collect();
        let cb = if cmd == vk::CommandBuffer::null() { std::ptr::null_mut() } else { cmd.as_raw() as *mut c_void };
        check("slSetTagForFrame", unsafe { (self.set_tag)(token, &vp, list.as_ptr(), list.len() as u32, cb) })
    }
}

/// PCL's markers (sl::PCLMarker): the frame's simulation, its submission to the GPU and its
/// present, at the points they happen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Marker {
    SimulationStart = 0,
    SimulationEnd = 1,
    RenderSubmitStart = 2,
    RenderSubmitEnd = 3,
    PresentStart = 4,
    PresentEnd = 5,
    Ping = 8,
}

/// DLSS-G's options as native gives them (`FrameGen::set_options`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GOptions {
    pub on: bool,
    /// Frames generated between two of the title's (1: twice the frames).
    pub frames: u32,
    /// Off for a short while: its resources kept (the guide's 6.4).
    pub retain: bool,
    pub back_buffers: u32,
    pub mvec_depth: (u32, u32),
    pub color: (u32, u32),
    pub color_format: vk::Format,
    pub mvec_format: vk::Format,
    pub depth_format: vk::Format,
    pub hudless_format: vk::Format,
    pub ui_format: vk::Format,
    /// The scene and the HUD made apart and put together again (needs the HUD-less picture and
    /// the HUD's alpha).
    pub ui_recomposition: bool,
}

/// DLSS-G's state (`slDLSSGGetState`).
#[derive(Clone, Copy, Debug, Default)]
pub struct GState {
    pub vram: u64,
    /// sl::DLSSGStatus: 0 running as it should; 1 the back buffer too small, 2 Reflex not seen,
    /// 4 an HDR format it does not take, 8 the constants not valid.
    pub status: u32,
    pub min_size: u32,
    /// Frames presented since the call before.
    pub presented: u32,
    /// The most frames it generates between two of the title's.
    pub max_generated: u32,
    pub vsync: bool,
}

/// Reflex's state (`slReflexGetState`): its low-latency mode offered, its reports, PCL's window
/// message, and the newest reports (the frame, simulation start to present end in
/// microseconds, the GPU's render time, its frame time).
#[derive(Clone, Debug, Default)]
pub struct ReflexSummary {
    pub low_latency: bool,
    pub reports: bool,
    pub stats_message: u32,
    pub newest: Vec<(u64, u64, u32, u32)>,
}

/// DLSS-G's, Reflex's and PCL's functions (after `Sl::set_vulkan_info`).
pub struct FrameGen {
    set_options: FnGSetOptions,
    get_state: FnGGetState,
    reflex_set_options: FnReflexSetOptions,
    reflex_sleep: FnReflexSleep,
    reflex_get_state: FnReflexGetState,
    pcl_marker: FnPclSetMarker,
    pcl_get_state: FnPclGetState,
}

// SAFETY: function pointers of Streamline's plugins, alive for the process; each function's
// own thread rule kept by its callers (the options and states on the presenting thread).
unsafe impl Send for FrameGen {}
unsafe impl Sync for FrameGen {}

impl FrameGen {
    pub fn new(sl: &Sl) -> Result<FrameGen, String> {
        // SAFETY: the functions' declarations are sl_dlss_g.h's, sl_reflex.h's and sl_pcl.h's.
        unsafe {
            Ok(FrameGen {
                set_options: std::mem::transmute(sl.function(FEATURE_DLSS_G, c"slDLSSGSetOptions")?),
                get_state: std::mem::transmute(sl.function(FEATURE_DLSS_G, c"slDLSSGGetState")?),
                reflex_set_options: std::mem::transmute(sl.function(FEATURE_REFLEX, c"slReflexSetOptions")?),
                reflex_sleep: std::mem::transmute(sl.function(FEATURE_REFLEX, c"slReflexSleep")?),
                reflex_get_state: std::mem::transmute(sl.function(FEATURE_REFLEX, c"slReflexGetState")?),
                pcl_marker: std::mem::transmute(sl.function(FEATURE_PCL, c"slPCLSetMarker")?),
                pcl_get_state: std::mem::transmute(sl.function(FEATURE_PCL, c"slPCLGetState")?),
            })
        }
    }

    /// Reflex's options: its low-latency mode on or off, its frame limit (0: none).
    pub fn reflex(&self, low_latency: bool, frame_limit_us: u32) -> Result<(), String> {
        let o = ReflexOptions { base: Base::new(T_REFLEX_OPTIONS, 1), mode: if low_latency { REFLEX_LOW_LATENCY } else { REFLEX_OFF }, frame_limit_us, use_markers_to_optimize: false, virtual_key: 0, id_thread: 0 };
        check("slReflexSetOptions", unsafe { (self.reflex_set_options)(&o) })
    }

    /// Reflex's sleep at the start of `frame` (every frame, whatever its mode: the guide's rule).
    /// (The token taken under the lock, the sleep outside it: Reflex's sleep reads no frame
    /// from it, and the other threads' markers go on meanwhile.)
    pub fn sleep(&self, sl: &Sl, frame: u32) -> Result<(), String> {
        let token = {
            let _frame = sl.frame_lock();
            sl.token(frame)?
        };
        check("slReflexSleep", unsafe { (self.reflex_sleep)(token) })
    }

    /// PCL's marker `m` of `frame`.
    pub fn marker(&self, sl: &Sl, m: Marker, frame: u32) -> Result<(), String> {
        let _frame = sl.frame_lock();
        let token = sl.token(frame)?;
        check("slPCLSetMarker", unsafe { (self.pcl_marker)(m as u32, token) })
    }

    /// DLSS-G's options for `viewport` (on the presenting thread: they take effect at its next
    /// present).
    pub fn set_options(&self, viewport: u32, o: &GOptions) -> Result<(), String> {
        let f = |x: vk::Format| x.as_raw() as u32;
        let g = DlssgOptions {
            base: Base::new(T_DLSSG_OPTIONS, 5),
            mode: if o.on { DLSSG_ON } else { DLSSG_OFF },
            num_frames_to_generate: o.frames.max(1),
            flags: if o.retain { DLSSG_RETAIN_RESOURCES_WHEN_OFF } else { 0 },
            dynamic_res_width: 0,
            dynamic_res_height: 0,
            num_back_buffers: o.back_buffers,
            mvec_depth_width: o.mvec_depth.0,
            mvec_depth_height: o.mvec_depth.1,
            color_width: o.color.0,
            color_height: o.color.1,
            color_buffer_format: f(o.color_format),
            mvec_buffer_format: f(o.mvec_format),
            depth_buffer_format: f(o.depth_format),
            hud_less_buffer_format: f(o.hudless_format),
            ui_buffer_format: f(o.ui_format),
            on_error_callback: std::ptr::null(),
            reserved15: 2,
            queue_parallelism_mode: 0,
            enable_user_interface_recomposition: if o.ui_recomposition { B_TRUE } else { B_FALSE },
            dynamic_target_frame_rate: 0.0,
        };
        let vp = Viewport { base: Base::new(T_VIEWPORT, 1), value: viewport };
        check("slDLSSGSetOptions", unsafe { (self.set_options)(&vp, &g) })
    }

    /// DLSS-G's state for `viewport` (on the presenting thread).
    pub fn state(&self, viewport: u32) -> Result<GState, String> {
        // SAFETY: a zeroed structure of plain fields and pointers, its head set.
        let mut st: DlssgState = unsafe { std::mem::zeroed() };
        st.base = Base::new(T_DLSSG_STATE, 4);
        let vp = Viewport { base: Base::new(T_VIEWPORT, 1), value: viewport };
        check("slDLSSGGetState", unsafe { (self.get_state)(&vp, &mut st, std::ptr::null()) })?;
        Ok(GState { vram: st.estimated_vram_usage_in_bytes, status: st.status, min_size: st.min_width_or_height, presented: st.num_frames_actually_presented, max_generated: st.num_frames_to_generate_max, vsync: st.is_vsync_support_available == B_TRUE })
    }

    /// Reflex's state and its newest `n` reports.
    pub fn reflex_state(&self, n: usize) -> Result<ReflexSummary, String> {
        // SAFETY: zeroed structures of plain fields, each head set as its constructor sets it.
        let mut st: Box<ReflexState> = Box::new(unsafe { std::mem::zeroed() });
        st.base = Base::new(T_REFLEX_STATE, 2);
        for r in st.frame_report.iter_mut() {
            r.base = Base::new(T_REFLEX_REPORT, 1);
        }
        for r in st.frame_report2.iter_mut() {
            r.base = Base::new(T_REFLEX_REPORT2, 1);
        }
        check("slReflexGetState", unsafe { (self.reflex_get_state)(&mut *st) })?;
        let mut newest: Vec<(u64, u64, u32, u32)> = st.frame_report.iter().filter(|r| r.frame_id != 0).map(|r| (r.frame_id, r.present_end_time.saturating_sub(r.sim_start_time), r.gpu_active_render_time_us, r.gpu_frame_time_us)).collect();
        newest.sort_by_key(|r| std::cmp::Reverse(r.0));
        newest.truncate(n);
        Ok(ReflexSummary { low_latency: st.low_latency_available, reports: st.latency_report_available, stats_message: st.stats_window_message, newest })
    }

    /// PCL's window message (the latency ping the window answers with `Marker::Ping`).
    pub fn pcl_message(&self) -> Result<u32, String> {
        let mut st = PclState { base: Base::new(T_PCL_STATE, 1), stats_window_message: 0 };
        check("slPCLGetState", unsafe { (self.pcl_get_state)(&mut st) })?;
        Ok(st.stats_window_message)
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
        assert_eq!(std::mem::offset_of!(DlssgOptions, on_error_callback), 96);
        assert_eq!(std::mem::offset_of!(DlssgOptions, queue_parallelism_mode), 108);
        assert_eq!(std::mem::offset_of!(DlssgOptions, dynamic_target_frame_rate), 116);
        assert_eq!(std::mem::size_of::<DlssgOptions>(), 120);
        assert_eq!(std::mem::offset_of!(DlssgState, inputs_processing_completion_fence), 64);
        assert_eq!(std::mem::size_of::<DlssgState>(), 88);
        assert_eq!(std::mem::offset_of!(ReflexOptions, virtual_key), 42);
        assert_eq!(std::mem::size_of::<ReflexOptions>(), 48);
        assert_eq!(std::mem::size_of::<ReflexReport>(), 152);
        assert_eq!(std::mem::size_of::<ReflexReport2>(), 48);
        assert_eq!(std::mem::offset_of!(ReflexState, frame_report), 40);
        assert_eq!(std::mem::offset_of!(ReflexState, flash_indicator_driver_controlled), 9768);
        assert_eq!(std::mem::offset_of!(ReflexState, frame_report2), 9776);
        assert_eq!(std::mem::size_of::<ReflexState>(), 12848);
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

    /// An endless acquire lets the swapchain's other calls in between its slices, a finite one
    /// ends with the driver's answer.
    #[test]
    fn acquire_in_slices() {
        use super::below::acquire_sliced;
        let mut asked = Vec::new();
        let r = acquire_sliced(u64::MAX, |t| {
            asked.push(t);
            if asked.len() < 4 { vk::Result::TIMEOUT } else { vk::Result::SUBOPTIMAL_KHR }
        });
        assert_eq!((r, asked.len()), (vk::Result::SUBOPTIMAL_KHR, 4));
        assert!(asked.iter().all(|&t| t <= 2_000_000));
        assert_eq!(acquire_sliced(0, |t| if t == 0 { vk::Result::NOT_READY } else { vk::Result::SUCCESS }), vk::Result::NOT_READY);
        let t0 = std::time::Instant::now();
        let r = acquire_sliced(6_000_000, |t| {
            std::thread::sleep(std::time::Duration::from_nanos(t));
            vk::Result::TIMEOUT
        });
        assert!(r == vk::Result::TIMEOUT && t0.elapsed().as_nanos() >= 6_000_000);
    }
}
