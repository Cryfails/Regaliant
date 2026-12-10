//! The source audit of the lost-device funnel (lane fuhostlife2): every call that returns a Vulkan result in the native and shared
//! Vulkan paths reports a lost device (Vulkan spec, Return Codes: "VK_ERROR_DEVICE_LOST The logical or physical device has been
//! lost. See Lost Device."), or is named here with the reason it does not. A call that is neither fails the test with its file and line.
//!
//! Scope (lane fuhostaudit): every source file of the runtime crate (`src/**` and `build.rs`), found by walking the tree, so a Vulkan
//! result call added in any file or directory, new or old, is caught. Only the files named in `OLD_CORE_ONLY`, each with its reason,
//! are skipped. Test code is skipped (`tests/`, `fixtures/`, `tests.rs`, `*_tests.rs`, `#[cfg(test)]` items) and so is this
//! `hostlife` directory, whose text holds the call names. The audit runs in tests only: no cost per frame, draw or dispatch.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Every `ash` 0.38 function that returns a `VkResult` (`Result<_, vk::Result>`), as the method name a call site writes.
const RESULT_CALLS: &[&str] = &[
    "acquire_drm_display", "acquire_full_screen_exclusive_mode", "acquire_next_image", "acquire_next_image2",
    "acquire_profiling_lock", "allocate_command_buffers", "allocate_descriptor_sets", "allocate_memory", "begin_command_buffer",
    "bind_acceleration_structure_memory", "bind_buffer_memory", "bind_buffer_memory2", "bind_image_memory",
    "bind_image_memory2", "build_acceleration_structures", "copy_acceleration_structure",
    "copy_acceleration_structure_to_memory", "copy_image_to_image", "copy_image_to_memory",
    "copy_memory_to_acceleration_structure", "copy_memory_to_image", "create_acceleration_structure", "create_android_surface",
    "create_buffer", "create_buffer_view", "create_command_pool", "create_cuda_function", "create_cuda_module",
    "create_debug_report_callback", "create_debug_utils_messenger", "create_deferred_operation", "create_descriptor_pool",
    "create_descriptor_set_layout", "create_descriptor_update_template", "create_device", "create_display_mode",
    "create_display_plane_surface", "create_event", "create_fence", "create_framebuffer", "create_headless_surface",
    "create_image", "create_image_view", "create_instance", "create_ios_surface", "create_mac_os_surface",
    "create_metal_surface", "create_pipeline_cache", "create_pipeline_layout", "create_private_data_slot", "create_query_pool",
    "create_render_pass", "create_render_pass2", "create_sampler", "create_sampler_ycbcr_conversion", "create_semaphore",
    "create_shader_module", "create_shared_swapchains", "create_swapchain", "create_vi_surface", "create_wayland_surface",
    "create_win32_surface", "create_xcb_surface", "create_xlib_surface", "debug_marker_set_object_name",
    "deferred_operation_join", "device_wait_idle", "end_command_buffer", "enumerate_device_extension_properties",
    "enumerate_device_layer_properties", "enumerate_instance_extension_properties", "enumerate_instance_layer_properties",
    "enumerate_instance_version", "enumerate_physical_device_groups", "enumerate_physical_device_groups_len",
    "enumerate_physical_device_queue_family_performance_query_counters",
    "enumerate_physical_device_queue_family_performance_query_counters_len", "enumerate_physical_devices",
    "flush_mapped_memory_ranges", "free_descriptor_sets", "get_acceleration_structure_handle",
    "get_acceleration_structure_opaque_capture_descriptor_data", "get_android_hardware_buffer_properties",
    "get_buffer_opaque_capture_descriptor_data", "get_calibrated_timestamps", "get_cuda_module_cache",
    "get_deferred_operation_result", "get_device_group_present_capabilities", "get_device_group_surface_present_modes",
    "get_device_group_surface_present_modes2", "get_display_mode_properties", "get_display_plane_capabilities",
    "get_display_plane_supported_displays", "get_drm_display", "get_event_status", "get_execution_graph_pipeline_node_index",
    "get_execution_graph_pipeline_scratch_size", "get_fence_fd", "get_fence_status", "get_fence_win32_handle",
    "get_image_drm_format_modifier_properties", "get_image_opaque_capture_descriptor_data",
    "get_image_view_opaque_capture_descriptor_data", "get_memory_android_hardware_buffer", "get_memory_fd",
    "get_memory_fd_properties", "get_memory_win32_handle", "get_memory_win32_handle_properties", "get_past_presentation_timing",
    "get_physical_device_calibrateable_time_domains", "get_physical_device_cooperative_matrix_properties",
    "get_physical_device_display_plane_properties", "get_physical_device_display_properties",
    "get_physical_device_image_format_properties", "get_physical_device_image_format_properties2",
    "get_physical_device_present_rectangles", "get_physical_device_supported_framebuffer_mixed_samples_combinations",
    "get_physical_device_supported_framebuffer_mixed_samples_combinations_len", "get_physical_device_surface_capabilities",
    "get_physical_device_surface_capabilities2", "get_physical_device_surface_formats", "get_physical_device_surface_formats2",
    "get_physical_device_surface_formats2_len", "get_physical_device_surface_present_modes",
    "get_physical_device_surface_present_modes2", "get_physical_device_surface_support", "get_physical_device_tool_properties",
    "get_physical_device_tool_properties_len", "get_pipeline_cache_data", "get_pipeline_executable_internal_representations",
    "get_pipeline_executable_properties", "get_pipeline_executable_statistics", "get_pipeline_properties",
    "get_query_pool_results", "get_ray_tracing_capture_replay_shader_group_handles", "get_ray_tracing_shader_group_handles",
    "get_refresh_cycle_duration", "get_sampler_opaque_capture_descriptor_data", "get_semaphore_counter_value",
    "get_semaphore_fd", "get_semaphore_win32_handle", "get_shader_binary_data", "get_shader_info_binary",
    "get_shader_info_disassembly", "get_shader_info_statistics", "get_swapchain_images", "import_fence_fd",
    "import_fence_win32_handle", "import_semaphore_fd", "import_semaphore_win32_handle", "invalidate_mapped_memory_ranges",
    "latency_sleep", "map_memory", "merge_pipeline_caches", "queue_bind_sparse", "queue_present", "queue_submit",
    "queue_submit2", "queue_wait_idle", "release_full_screen_exclusive_mode", "release_swapchain_images",
    "reset_command_buffer", "reset_command_pool", "reset_descriptor_pool", "reset_event", "reset_fences",
    "set_debug_utils_object_name", "set_debug_utils_object_tag", "set_event", "set_latency_sleep_mode", "set_private_data",
    "signal_semaphore", "try_enumerate_instance_version", "wait_for_fences", "wait_for_present", "wait_semaphores",
    "write_acceleration_structures_properties",
];

/// The creators whose error is the pair `(objects made, vk::Result)`.
const PAIR_CALLS: &[&str] = &["create_compute_pipelines", "create_execution_graph_pipelines", "create_graphics_pipelines", "create_ray_tracing_pipelines", "create_shaders"];

/// A name that is also a builder method of a `*Info` struct: it counts as a call only on the device (`.device.wait_semaphores(`).
const BUILDER_NAMES: &[&str] = &["wait_semaphores"];

/// Raw function-pointer calls, `(x.fp().name)(...)`: the result is a bare `vk::Result`.
const RAW_CALLS: &[&str] = &["begin_command_buffer", "end_command_buffer", "get_device_fault_info_ext", "get_memory_host_pointer_properties_ext", "queue_submit2", "queue_present", "queue_submit"];

/// The pipeline-binary function pointers of `vk/pbin.rs`, `(self.create)(...)`.
const PBIN_CALLS: &[&str] = &["create", "data", "release"];

/// A call that is not routed to `hostlife`, and why: (file under the crate `src/`, the calls, the reason).
const EXEMPT: &[(&str, &[&str], &str)] = &[
    (
        "gpu/vk/mod.rs",
        &["create_instance", "enumerate_instance_layer_properties", "enumerate_instance_extension_properties", "enumerate_physical_devices", "enumerate_device_extension_properties", "get_physical_device_calibrateable_time_domains", "create_device", "create_debug_utils_messenger"],
        "start-up of `vk::init`, before a device exists or is used: its error is the init error and ends the game through `hostlife::vk_init_failed` (EXIT_NO_GPU)",
    ),
    ("gpu/vk/pbin.rs", &["enumerate_device_extension_properties"], "start-up probe of the pipeline-binary extension inside `vk::init`: same rule"),
    ("gpu/vk/mod.rs", &["set_debug_utils_object_name"], "a debug object name: the result is discarded by design and no frame work depends on it"),
    (
        "gpu/vk/mod.rs",
        &["get_physical_device_image_format_properties2"],
        "a query of the physical device (`sparse_format_entries`), not of the logical device: the Vulkan spec, vkGetPhysicalDeviceImageFormatProperties2 Return Codes, lists only VK_ERROR_FORMAT_NOT_SUPPORTED, VK_ERROR_IMAGE_USAGE_NOT_SUPPORTED_KHR, VK_ERROR_OUT_OF_DEVICE_MEMORY, VK_ERROR_OUT_OF_HOST_MEMORY, VK_ERROR_UNKNOWN, VK_ERROR_VALIDATION_FAILED and the video-profile errors; VK_ERROR_DEVICE_LOST is not a defined result, so any error means the combination is refused and the dense route is taken",
    ),
    ("gpu/vk/mod.rs", &["get_device_fault_info_ext"], "the fault report read after a loss was already reported (VK_EXT_device_fault diagnosis)"),
    (
        "gpu/native_frame/submit/device.rs",
        &["reset_command_pool", "allocate_command_buffers", "begin_command_buffer", "end_command_buffer", "queue_submit2", "queue_bind_sparse", "get_semaphore_counter_value", "wait_semaphores"],
        "the spine backend: every result ends in `map`, which gives `BackendError::DeviceLost`, which `Spine::fail` reports to `hostlife::device_lost` (lane fuex1hostlife; test `device_every_vulkan_result_of_the_backend_goes_through_map`)",
    ),
];

/// The old core has its own device-lost rule (`exec::lose_device`) and does not change; research probes and benches never ship in the
/// native path. A path ending in `/` names a directory and everything under it; any other path names one file. Paths are under the
/// crate `src/`.
const OLD_CORE_REASON: &str = "old core, its own rule `exec::lose_device`, behaviour must not change";
const OLD_CORE_ONLY: &[(&str, &str)] = &[
    ("gpu/exec.rs", OLD_CORE_REASON),
    ("gpu/exec/", OLD_CORE_REASON),
    ("gpu/images.rs", OLD_CORE_REASON),
    ("gpu/resident.rs", OLD_CORE_REASON),
    ("gpu/pagetable.rs", OLD_CORE_REASON),
    ("gpu/fe2.rs", OLD_CORE_REASON),
    ("gpu/reconv.rs", OLD_CORE_REASON),
    ("gpu/pcache.rs", OLD_CORE_REASON),
    ("gpu/slab.rs", OLD_CORE_REASON),
    ("gpu/upscale.rs", OLD_CORE_REASON),
    ("gpu/upmerge.rs", OLD_CORE_REASON),
    ("gpu/upcomp.rs", OLD_CORE_REASON),
    ("gpu/uiscale.rs", OLD_CORE_REASON),
    ("gpu/pstats.rs", OLD_CORE_REASON),
    ("gpu/zk.rs", OLD_CORE_REASON),
    ("gpu/core2/", OLD_CORE_REASON),
    ("gpu/dispbench.rs", "research benchmark of the old core, never in the native path"),
    ("gpu/compbench.rs", "research benchmark of the old core, never in the native path"),
    ("gpu/depth_ro_probe.rs", "research probe, test-only instrument, never in the native path"),
    ("gpu/lane_probe.rs", "research probe, test-only instrument, never in the native path"),
    ("gpu/lodcnt_probe.rs", "research probe, test-only instrument, never in the native path"),
    ("gpu/sampler_probe.rs", "research probe, test-only instrument, never in the native path"),
    ("gpu/rl_probe.rs", "research probe, test-only instrument, never in the native path"),
    ("gpu/rl_probe/", "research probe, test-only instrument, never in the native path"),
];

/// Whether `rel` (a `/` path under the scanned root) is skipped by `skip`.
fn is_skipped(rel: &str, skip: &[(&str, &str)]) -> bool {
    skip.iter().any(|(p, _)| if p.ends_with('/') { rel.starts_with(p) } else { rel == *p })
}

/// Every non-test `.rs` file under `dir`, as paths relative to `root` with `/`, minus the skipped ones (which are not read).
fn rust_files(root: &Path, dir: &Path, skip: &[(&str, &str)], out: &mut Vec<String>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let mut rel = p.strip_prefix(root).unwrap().to_string_lossy().replace(std::path::MAIN_SEPARATOR, "/");
        if p.is_dir() {
            rel.push('/');
            if name != "tests" && name != "fixtures" && name != "hostlife" && !is_skipped(&rel, skip) {
                rust_files(root, &p, skip, out);
            }
        } else if name.ends_with(".rs") && name != "tests.rs" && !name.ends_with("_tests.rs") && name != "source_wall.rs" && !is_skipped(&rel, skip) {
            out.push(rel);
        }
    }
}

/// The file's code with the line numbers kept: comments and every `#[cfg(test)]` item are blank.
fn code_of(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < lines.len() {
        let l = lines[i];
        if l.trim() == "#[cfg(test)]" {
            let from = i;
            i += 1;
            while i < lines.len() && lines[i].trim_start().starts_with("#[") {
                i += 1;
            }
            let mut depth = 0i32;
            while i < lines.len() {
                let item = lines[i];
                depth += item.matches('{').count() as i32 - item.matches('}').count() as i32;
                i += 1;
                if depth <= 0 && (item.trim_end().ends_with(';') || item.trim_end().ends_with('}')) {
                    break;
                }
            }
            for _ in from..i {
                out.push('\n');
            }
            continue;
        }
        i += 1;
        if l.trim_start().starts_with("//") {
            out.push('\n');
            continue;
        }
        match l.find("//") {
            Some(at) if !l[..at].contains('"') => out.push_str(&l[..at]),
            _ => out.push_str(l),
        }
        out.push('\n');
    }
    out
}

fn is_ident(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// The index after the `)` that matches the `(` at `open`.
fn close_of(b: &[u8], open: usize) -> usize {
    let mut depth = 0i32;
    let mut i = open;
    while i < b.len() {
        match b[i] {
            b'"' => {
                i += 1;
                while i < b.len() && b[i] != b'"' {
                    if b[i] == b'\\' {
                        i += 1;
                    }
                    i += 1;
                }
            }
            b'(' => depth += 1,
            b')' => {
                depth -= 1;
                if depth == 0 {
                    return i + 1;
                }
            }
            _ => {}
        }
        i += 1;
    }
    b.len()
}

fn skip_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

#[derive(Debug, Clone, PartialEq)]
pub(super) enum Form {
    /// `x.name(...)` returning `Result<_, vk::Result>`.
    Method,
    /// `x.name(...)` returning `Result<_, (objects, vk::Result)>`.
    Pair,
    /// `(x.fp().name)(...)` or `(self.name)(...)` of the pipeline binaries: a bare `vk::Result`.
    Raw,
}

#[derive(Debug, Clone)]
pub(super) struct Site {
    pub file: String,
    pub line: usize,
    pub call: String,
    pub form: Form,
    pub reported: bool,
}

/// Every Vulkan result call of one file's code, and whether it is followed (or, for a raw pointer, preceded) by its funnel.
pub(super) fn sites_of(file: &str, code: &str) -> Vec<Site> {
    let b = code.as_bytes();
    let results: HashSet<&str> = RESULT_CALLS.iter().copied().collect();
    let mut out = Vec::new();
    let line_of = |at: usize| code[..at].matches('\n').count() + 1;
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'.' {
            let start = i + 1;
            let mut j = start;
            while j < b.len() && is_ident(b[j]) {
                j += 1;
            }
            let name = &code[start..j];
            let after = skip_ws(b, j);
            if !name.is_empty() && after < b.len() && b[after] == b'(' {
                let pair = PAIR_CALLS.contains(&name);
                let method = results.contains(name) && (!BUILDER_NAMES.contains(&name) || code[..i].ends_with(".device"));
                if pair || method {
                    let end = close_of(b, after);
                    let next = skip_ws(b, end);
                    let tail = &code[next..];
                    let reported = if pair { tail.starts_with(".map_err(vk_lost_pair(") } else { tail.starts_with(".map_err(vk_lost(") };
                    out.push(Site { file: file.to_string(), line: line_of(i), call: name.to_string(), form: if pair { Form::Pair } else { Form::Method }, reported });
                    i = after;
                    continue;
                }
            }
            // A raw function pointer: `(x.fp().name)(` (the `)` closes the parenthesis that holds the field).
            if !name.is_empty() && j < b.len() && b[j] == b')' {
                let open = skip_ws(b, j + 1);
                let raw = RAW_CALLS.contains(&name) || (file == "gpu/vk/pbin.rs" && PBIN_CALLS.contains(&name));
                if open < b.len() && b[open] == b'(' && raw {
                    let from = code[..i].rfind([';', '}']).map_or(0, |k| k + 1);
                    let reported = code[from..i].contains("lost_code(");
                    out.push(Site { file: file.to_string(), line: line_of(i), call: name.to_string(), form: Form::Raw, reported });
                }
            }
        }
        i += 1;
    }
    out
}

fn exempt(site: &Site) -> Option<&'static str> {
    EXEMPT.iter().find(|(f, calls, _)| *f == site.file && calls.contains(&site.call.as_str())).map(|(_, _, why)| *why)
}

/// Every Vulkan result call of every non-test source file under `root`, except the files `skip` names.
pub(super) fn scan_tree(root: &Path, skip: &[(&str, &str)]) -> Vec<Site> {
    let mut files = Vec::new();
    rust_files(root, root, skip, &mut files);
    let mut sites = Vec::new();
    for rel in files {
        sites.extend(sites_of(&rel, &code_of(&std::fs::read_to_string(root.join(&rel)).unwrap())));
    }
    sites
}

/// The runtime crate: all of `src/` and `build.rs`, minus `OLD_CORE_ONLY`.
pub(super) fn all_sites() -> Vec<Site> {
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src = crate_dir.join("src");
    let mut sites = scan_tree(&src, OLD_CORE_ONLY);
    assert!(!sites.is_empty(), "no source under src");
    if let Ok(text) = std::fs::read_to_string(crate_dir.join("build.rs")) {
        sites.extend(sites_of("../build.rs", &code_of(&text)));
    }
    sites
}

#[test]
fn hostlife_every_vulkan_result_call_reports_a_lost_device() {
    let sites = all_sites();
    assert!(sites.len() > 150, "the audit found {} sites: it is not looking at the source", sites.len());
    let bad: Vec<String> = sites.iter().filter(|s| !s.reported && exempt(s).is_none()).map(|s| format!("{}:{} {} ({:?})", s.file, s.line, s.call, s.form)).collect();
    assert!(bad.is_empty(), "Vulkan calls that do not report VK_ERROR_DEVICE_LOST to hostlife (route with `.map_err(vk_lost(\"vkName\"))`, `vk_lost_pair`, `lost_code`, or name them in EXEMPT with the reason):\n{}", bad.join("\n"));
}

#[test]
fn hostlife_audit_exempt_list_has_no_stale_entry() {
    let sites = all_sites();
    for (file, calls, why) in EXEMPT {
        assert!(!why.is_empty());
        for call in *calls {
            assert!(sites.iter().any(|s| s.file == *file && s.call == *call && !s.reported), "EXEMPT names {file} {call}, which is not an unreported call of that file (take it off)");
        }
    }
}

#[test]
fn hostlife_audit_covers_the_frame_path_calls_by_name() {
    // The calls the owner named, each found in the audited source and each reporting: submit, present, acquire, fence and semaphore
    // waits, queue and device wait idle, map, allocate, create.
    let sites = all_sites();
    for call in [
        "queue_submit2",
        "queue_submit",
        "queue_present",
        "acquire_next_image",
        "wait_for_fences",
        "wait_semaphores",
        "get_semaphore_counter_value",
        "get_fence_status",
        "queue_wait_idle",
        "device_wait_idle",
        "map_memory",
        "allocate_memory",
        "create_buffer",
        "create_image",
        "create_swapchain",
        "get_query_pool_results",
        "wait_for_present",
        "create_shaders",
        "create_graphics_pipelines",
    ] {
        let of: Vec<&Site> = sites.iter().filter(|s| s.call == call).collect();
        assert!(!of.is_empty(), "the audit never saw {call}");
        assert!(of.iter().all(|s| s.reported || exempt(s).is_some()), "{call} has a site that does not report: {of:?}");
    }
}

#[test]
fn hostlife_audit_output_pass_start_up_and_image_calls_report() {
    // The live present's output pass (`gpu/vk/output.rs`) makes its layouts, pool, set, image and view with Vulkan result calls whose
    // error can be VK_ERROR_DEVICE_LOST (Vulkan spec, Return Codes: "VK_ERROR_DEVICE_LOST The logical or physical device has been
    // lost."): each is a site of the audit and reports, and the present's wait for the frames in flight before a size change does too.
    let sites = all_sites();
    for call in ["create_descriptor_set_layout", "create_pipeline_layout", "create_descriptor_pool", "allocate_descriptor_sets", "create_image", "create_image_view"] {
        let of: Vec<&Site> = sites.iter().filter(|s| s.call == call && s.file == "gpu/vk/output.rs").collect();
        assert!(!of.is_empty(), "the audit never saw {call} in the output pass");
        assert!(of.iter().all(|s| s.reported && s.form == Form::Method), "{call} in the output pass does not report: {of:?}");
    }
    let waits: Vec<&Site> = sites.iter().filter(|s| s.call == "wait_for_fences" && s.file == "gpu/vk/present.rs").collect();
    assert!(!waits.is_empty() && waits.iter().all(|s| s.reported), "a fence wait of the present does not report: {waits:?}");
    // The same calls bare are flagged and routed are accepted (the must-change-nothing case: the error value is the call's own).
    let bare = sites_of("x.rs", &code_of("fn f() {
    d.create_image_view(&i, None).map_err(|e| e.to_string())?;
}
"));
    let routed = sites_of("x.rs", &code_of("fn f() {
    d.create_image_view(&i, None).map_err(vk_lost(\"vkCreateImageView\")).map_err(|e| e.to_string())?;
}
"));
    assert_eq!((bare.len(), bare[0].reported), (1, false), "{bare:?}");
    assert_eq!((routed.len(), routed[0].reported), (1, true), "{routed:?}");
}

#[test]
fn hostlife_audit_raw_host_pointer_query_of_the_live_window_host_reports() {
    // The raw `vkGetMemoryHostPointerPropertiesEXT` call of the live-window host seam (`winhost.rs`, `import_heaps`) is a site of the
    // audit and reports; a copy of it without `lost_code(` in front is flagged (the same text, once routed, once not).
    let sites = all_sites();
    let of: Vec<&Site> = sites.iter().filter(|s| s.call == "get_memory_host_pointer_properties_ext" && s.file == "gpu/native_frame/winhost.rs").collect();
    assert_eq!(of.len(), 1, "{of:?}");
    assert!(of[0].reported && of[0].form == Form::Raw, "{of:?}");
    let call = "(ext.fp().get_memory_host_pointer_properties_ext)(h, t, p, &mut props)";
    let routed = sites_of("x.rs", &code_of(&format!("fn f() {{
    let r = lost_code(unsafe {{ {call} }}, \"vkGetMemoryHostPointerPropertiesEXT\");
}}
")));
    let bare = sites_of("x.rs", &code_of(&format!("fn f() {{
    let r = unsafe {{ {call} }};
}}
")));
    assert_eq!((routed.len(), routed[0].reported), (1, true), "{routed:?}");
    assert_eq!((bare.len(), bare[0].reported), (1, false), "{bare:?}");
}

#[test]
fn hostlife_audit_sees_an_unrouted_call_and_a_routed_one() {
    // The scanner itself, on made-up source: it must flag a bare call, accept a routed one, skip a builder, comments and test code.
    let src = "fn f(c: &Ctx) {\n    c.device.wait_for_fences(&[f], true, 1).ok();\n    c.device.queue_wait_idle(q).map_err(vk_lost(\"vkQueueWaitIdle\")).ok();\n    let p = vk::PresentInfoKHR::default().wait_semaphores(&s);\n    c.swapchain_d.queue_present(q, &p)?;\n    let r = lost_code((f.fp().get_device_fault_info_ext)(d), \"x\");\n    let b = (f.fp().get_memory_host_pointer_properties_ext)(d);\n    // c.device.device_wait_idle();\n}\n#[cfg(test)]\nmod t {\n    fn g() { c.device.device_wait_idle(); }\n}\n";
    let s = sites_of("x.rs", &code_of(src));
    let flat: Vec<(String, usize, bool)> = s.iter().map(|s| (s.call.clone(), s.line, s.reported)).collect();
    assert_eq!(
        flat,
        vec![
            ("wait_for_fences".to_string(), 2, false),
            ("queue_wait_idle".to_string(), 3, true),
            ("queue_present".to_string(), 5, false),
            ("get_device_fault_info_ext".to_string(), 6, true),
            ("get_memory_host_pointer_properties_ext".to_string(), 7, false),
        ],
        "{s:?}"
    );
    let dev = sites_of("x.rs", &code_of("fn f() { c.device.wait_semaphores(&i, 5).map_err(vk_lost(\"a\")); }"));
    assert_eq!(dev.len(), 1);
    assert!(dev[0].reported);
}

/// A scratch source tree under the OS temp folder, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(tag: &str) -> Scratch {
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("hostlife_audit_{tag}_{}_{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
    fn put(&self, rel: &str, text: &str) {
        let p = self.0.join(rel);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn unreported(sites: &[Site]) -> Vec<String> {
    sites.iter().filter(|s| !s.reported).map(|s| format!("{}:{} {}", s.file, s.line, s.call)).collect()
}

#[test]
fn hostlife_audit_scope_is_the_whole_tree_not_a_list_of_directories() {
    // Without the old-core list the walk reaches the old-core files too: the scope is "every file", and exclusion is the only way out.
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let all = scan_tree(&src, &[]);
    let kept = scan_tree(&src, OLD_CORE_ONLY);
    assert!(all.iter().any(|s| s.file == "gpu/exec.rs"), "the walk did not reach gpu/exec.rs");
    assert!(all.iter().any(|s| s.file.starts_with("gpu/native_frame/")) && all.iter().any(|s| s.file.starts_with("gpu/vk/")));
    assert!(kept.len() < all.len());
    // Every file the exclusion removed is named by it; nothing else differs.
    for s in &all {
        let in_kept = kept.iter().any(|k| k.file == s.file);
        assert_eq!(in_kept, !is_skipped(&s.file, OLD_CORE_ONLY), "{} {}", s.file, s.call);
    }
}

#[test]
fn hostlife_audit_old_core_list_is_exact() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for (path, why) in OLD_CORE_ONLY {
        assert!(!why.is_empty(), "{path} has no reason");
        let p = src.join(path.trim_end_matches('/'));
        assert!(if path.ends_with('/') { p.is_dir() } else { p.is_file() }, "OLD_CORE_ONLY names {path}, which does not exist (take it off)");
        // The native engine, the shared Vulkan context and the shader store are never old-core only.
        for native in ["gpu/native_frame/", "gpu/native_pass/", "gpu/native_observe/", "gpu/vk/", "gpu/direct/"] {
            assert!(!path.starts_with(native) && !native.starts_with(path), "{path} would hide the native path {native}");
        }
    }
}

#[test]
fn hostlife_audit_a_made_up_unrouted_call_in_a_new_directory_fails() {
    let t = Scratch::new("new_dir");
    t.put("gpu/brand_new/deep/thing.rs", "fn f(c: &Ctx) {\n    c.device.queue_submit(q, &[s], f)?;\n}\n");
    t.put("elsewhere/other.rs", "fn g(c: &Ctx) {\n    let m = c.device.map_memory(m, 0, 8, F::empty());\n}\n");
    t.put("top.rs", "fn h(c: &Ctx) {\n    c.device.device_wait_idle().ok();\n}\n");
    let sites = scan_tree(&t.0, OLD_CORE_ONLY);
    let bad = unreported(&sites);
    assert_eq!(bad, vec!["elsewhere/other.rs:2 map_memory", "gpu/brand_new/deep/thing.rs:2 queue_submit", "top.rs:2 device_wait_idle"], "{sites:?}");
}

#[test]
fn hostlife_audit_changes_nothing_for_routed_excluded_and_test_code() {
    let t = Scratch::new("nochange");
    // Routed in a new directory: seen, reported.
    t.put("gpu/brand_new/ok.rs", "fn f(c: &Ctx) {\n    c.device.queue_wait_idle(q).map_err(vk_lost(\"vkQueueWaitIdle\"))?;\n}\n");
    // An old-core file (named) and an old-core directory (named) are not read.
    t.put("gpu/exec.rs", "fn f(c: &Ctx) { c.device.device_wait_idle().ok(); }\n");
    t.put("gpu/exec/draw.rs", "fn f(c: &Ctx) { c.device.device_wait_idle().ok(); }\n");
    t.put("gpu/core2/x.rs", "fn f(c: &Ctx) { c.device.device_wait_idle().ok(); }\n");
    // Test files, a tests directory, fixtures and a cfg(test) item are not audited.
    t.put("gpu/brand_new/tests.rs", "fn f(c: &Ctx) { c.device.device_wait_idle().ok(); }\n");
    t.put("gpu/brand_new/x_tests.rs", "fn f(c: &Ctx) { c.device.device_wait_idle().ok(); }\n");
    t.put("gpu/brand_new/tests/y.rs", "fn f(c: &Ctx) { c.device.device_wait_idle().ok(); }\n");
    t.put("gpu/brand_new/fixtures/z.rs", "fn f(c: &Ctx) { c.device.device_wait_idle().ok(); }\n");
    t.put("gpu/brand_new/gated.rs", "#[cfg(test)]\nmod t {\n    fn g(c: &Ctx) { c.device.device_wait_idle().ok(); }\n}\n");
    // Not a Rust file, and a method that is not a Vulkan result call.
    t.put("gpu/brand_new/notes.txt", "c.device.device_wait_idle()\n");
    t.put("gpu/brand_new/plain.rs", "fn f(v: &Vec<u8>) { v.len(); v.push_back(1); }\n");
    let sites = scan_tree(&t.0, OLD_CORE_ONLY);
    assert_eq!(sites.len(), 1, "{sites:?}");
    assert!(sites[0].reported && sites[0].file == "gpu/brand_new/ok.rs" && sites[0].call == "queue_wait_idle", "{sites:?}");
    // A same-named file outside the named paths is audited: the exclusion is by path, not by file name.
    t.put("gpu/brand_new/exec.rs", "fn f(c: &Ctx) { c.device.device_wait_idle().ok(); }\n");
    t.put("gpu/execx/y.rs", "fn f(c: &Ctx) { c.device.device_wait_idle().ok(); }\n");
    let bad = unreported(&scan_tree(&t.0, OLD_CORE_ONLY));
    assert_eq!(bad, vec!["gpu/brand_new/exec.rs:1 device_wait_idle", "gpu/execx/y.rs:1 device_wait_idle"]);
}

#[test]
fn hostlife_audit_every_call_form_is_found_in_a_new_directory() {
    // The three forms (method, pair creator, raw function pointer) and the pipeline-binary pointers, each routed and unrouted.
    let t = Scratch::new("forms");
    t.put(
        "gpu/vk/pbin.rs",
        "fn f(&self) {\n    let a = (self.create)(d, i, 0);\n    let b = lost_code((self.data)(d, i), \"vkGetPipelineBinaryDataKHR\");\n}\n",
    );
    t.put(
        "new_area/forms.rs",
        "fn f(c: &Ctx) {\n    let p = c.device.create_graphics_pipelines(cache, &[i], None);\n    let q = c.device.create_compute_pipelines(cache, &[i], None).map_err(vk_lost_pair(\"vkCreateComputePipelines\"));\n    let r = (c.device.fp_v1_3().queue_submit2)(q, 1, &s, f);\n    let w = c.device.wait_semaphores(&i, 5);\n    let x = Info::default().wait_semaphores(&s);\n}\n",
    );
    let sites = scan_tree(&t.0, OLD_CORE_ONLY);
    let flat: Vec<(String, usize, bool, Form)> = sites.iter().map(|s| (s.file.clone(), s.line, s.reported, s.form.clone())).collect();
    assert_eq!(
        flat,
        vec![
            ("gpu/vk/pbin.rs".to_string(), 2, false, Form::Raw),
            ("gpu/vk/pbin.rs".to_string(), 3, true, Form::Raw),
            ("new_area/forms.rs".to_string(), 2, false, Form::Pair),
            ("new_area/forms.rs".to_string(), 3, true, Form::Pair),
            ("new_area/forms.rs".to_string(), 4, false, Form::Raw),
            ("new_area/forms.rs".to_string(), 5, false, Form::Method),
        ],
        "{sites:?}"
    );
}
