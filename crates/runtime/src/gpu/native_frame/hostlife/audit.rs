//! The source audit of the lost-device funnel (lane fuhostlife2): every call that returns a Vulkan result in the native and shared
//! Vulkan paths reports a lost device (Vulkan spec, Return Codes: "VK_ERROR_DEVICE_LOST The logical or physical device has been
//! lost. See Lost Device."), or is named here with the reason it does not. A call that is neither fails the test with its file and line.
//!
//! Scope: the non-test code of `native_frame`, `native_pass`, `native_observe`, `vk` and `direct` (the native engine, the shared
//! Vulkan context and present path, and the shader store it builds). Not in scope, old-core only (it has its own rule,
//! `exec::lose_device`, and does not change): `exec`, `exec/**`, `images.rs`, `resident.rs`, `pagetable.rs`, `fe2.rs`, `reconv.rs`,
//! `pcache.rs`, `slab.rs`, `upscale.rs`, `upmerge.rs`, `upcomp.rs`, `uiscale.rs`, `pstats.rs`, `zk.rs`, `dispbench.rs`, `compbench.rs`,
//! the `*_probe.rs` research files and `core2`.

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

/// A call that is not routed to `hostlife`, and why: (file under `gpu/`, the calls, the reason).
const EXEMPT: &[(&str, &[&str], &str)] = &[
    (
        "vk/mod.rs",
        &["create_instance", "enumerate_instance_layer_properties", "enumerate_instance_extension_properties", "enumerate_physical_devices", "enumerate_device_extension_properties", "get_physical_device_calibrateable_time_domains", "create_device", "create_debug_utils_messenger"],
        "start-up of `vk::init`, before a device exists or is used: its error is the init error and ends the game through `hostlife::vk_init_failed` (EXIT_NO_GPU)",
    ),
    ("vk/pbin.rs", &["enumerate_device_extension_properties"], "start-up probe of the pipeline-binary extension inside `vk::init`: same rule"),
    ("vk/mod.rs", &["set_debug_utils_object_name"], "a debug object name: the result is discarded by design and no frame work depends on it"),
    ("vk/mod.rs", &["get_device_fault_info_ext"], "the fault report read after a loss was already reported (VK_EXT_device_fault diagnosis)"),
    (
        "native_frame/submit/device.rs",
        &["reset_command_pool", "allocate_command_buffers", "begin_command_buffer", "end_command_buffer", "queue_submit2", "get_semaphore_counter_value", "wait_semaphores"],
        "the spine backend: every result ends in `map`, which gives `BackendError::DeviceLost`, which `Spine::fail` reports to `hostlife::device_lost` (lane fuex1hostlife; test `device_every_vulkan_result_of_the_backend_goes_through_map`)",
    ),
];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if p.is_dir() {
            if name != "tests" && name != "fixtures" && name != "hostlife" {
                rust_files(&p, out);
            }
        } else if name.ends_with(".rs") && name != "tests.rs" && !name.ends_with("_tests.rs") && name != "source_wall.rs" {
            out.push(p);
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
                let raw = RAW_CALLS.contains(&name) || (file == "vk/pbin.rs" && PBIN_CALLS.contains(&name));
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

pub(super) fn all_sites() -> Vec<Site> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join("gpu");
    let mut sites = Vec::new();
    for dir in ["native_frame", "native_pass", "native_observe", "vk", "direct"] {
        let mut files = Vec::new();
        rust_files(&root.join(dir), &mut files);
        assert!(!files.is_empty(), "no source under {dir}");
        for p in files {
            let rel = p.strip_prefix(&root).unwrap().to_string_lossy().replace(std::path::MAIN_SEPARATOR, "/");
            sites.extend(sites_of(&rel, &code_of(&std::fs::read_to_string(&p).unwrap())));
        }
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
