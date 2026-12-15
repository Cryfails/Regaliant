//! Counts application-visible shader work at the translation and Vulkan boundaries.

use crate::gpu::native_frame::hostlife::{vk_lost, vk_lost_pair};
use ash::{ext::shader_object, vk};
use std::fmt::{Arguments, Write};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release}, fence};

#[derive(Clone, Copy, Debug)]
pub(in crate::gpu) enum Site {
    Exec, Draw, Fe2, Images, Pcache, Reconv, Upmerge, Sharpen, Zk, Dispbench, Direct, Translate, PrtPictures,
    #[cfg(test)]
    Test,
    /// Used only by the wrapper-count unit test, so no other test that drives the wrappers (the GPU probes use `Test`) changes its counters.
    #[cfg(test)]
    Unit,
}

impl Site {
    const ALL: &'static [Self] = &[
        Self::Exec, Self::Draw, Self::Fe2, Self::Images, Self::Pcache, Self::Reconv,
        Self::Upmerge, Self::Sharpen, Self::Zk, Self::Dispbench, Self::Direct, Self::Translate, Self::PrtPictures,
        #[cfg(test)]
        Self::Test,
        #[cfg(test)]
        Self::Unit,
    ];

    fn counters(self) -> &'static Counters {
        &SITES[self as usize]
    }
}

#[repr(usize)]
#[derive(Clone, Copy)]
enum Kind { Translate, Modules, Spirv, Binary, Graphics, Compute, Failed }

const FIELDS: usize = Kind::Failed as usize + 1;
const SITE_COUNT: usize = Site::ALL.len();
type Counts = [u64; FIELDS];

// Keep the number of starts and the number still in flight in the same atomic.
// The start count lets a snapshot detect changes even when in_flight is back to zero.
#[derive(Default)]
struct Activity(AtomicU64);

impl Activity {
    const fn new() -> Self { Self(AtomicU64::new(0)) }

    fn begin(&self) { self.0.fetch_add((1 << 32) | 1, Relaxed); }
    fn end(&self) { self.0.fetch_sub(1, Relaxed); }
    fn read(&self) -> u64 { self.0.load(Relaxed) }
    fn started(value: u64) -> u32 { (value >> 32) as u32 }
    fn in_flight(value: u64) -> u64 { u64::from(value as u32) }
}

struct Counters {
    activity: Activity,
    published: AtomicU32,
    counts: [AtomicU64; FIELDS],
}

impl Counters {
    const fn new() -> Self {
        Self { activity: Activity::new(), published: AtomicU32::new(0), counts: [const { AtomicU64::new(0) }; FIELDS] }
    }

    fn add(&self, kind: Kind, count: usize) {
        if count != 0 {
            self.counts[kind as usize].fetch_add(count as u64, Relaxed);
        }
    }

    fn create<T, E>(
        &self,
        kind: Kind,
        count: usize,
        call: impl FnOnce() -> Result<T, E>,
    ) -> Result<T, E> {
        self.observe(count, call, |counters| counters.add(kind, count))
    }

    fn observe<T, E>(
        &self,
        requested: usize,
        call: impl FnOnce() -> Result<T, E>,
        count: impl FnOnce(&Self),
    ) -> Result<T, E> {
        self.activity.begin();
        let result = call();
        self.activity.end();
        count(self);
        if result.is_err() {
            self.add(Kind::Failed, requested);
        }
        fence(Release);
        self.published.fetch_add(1, Relaxed);
        result
    }
}

static SITES: [Counters; SITE_COUNT] = [const { Counters::new() }; SITE_COUNT];
static UPSCALER: Activity = Activity::new();

// Only successful creations in the startup store loader enter this ledger.
#[derive(Default)]
struct StoreShaderCounts {
    graphics_spirv: AtomicU64,
    graphics_binary: AtomicU64,
    compute_spirv: AtomicU64,
    compute_binary: AtomicU64,
}

impl StoreShaderCounts {
    fn record(&self, stage: vk::ShaderStageFlags, code: vk::ShaderCodeTypeEXT, count: usize) {
        let counter = match (stage == vk::ShaderStageFlags::COMPUTE, code) {
            (false, vk::ShaderCodeTypeEXT::SPIRV) => &self.graphics_spirv,
            (false, vk::ShaderCodeTypeEXT::BINARY) => &self.graphics_binary,
            (true, vk::ShaderCodeTypeEXT::SPIRV) => &self.compute_spirv,
            (true, vk::ShaderCodeTypeEXT::BINARY) => &self.compute_binary,
            _ => return,
        };
        counter.fetch_add(count as u64, Relaxed);
    }

    fn read(&self) -> [u64; 4] {
        [&self.graphics_spirv, &self.graphics_binary, &self.compute_spirv, &self.compute_binary]
            .map(|counter| counter.load(Relaxed))
    }
}

static STORE_SHADERS: StoreShaderCounts = StoreShaderCounts {
    graphics_spirv: AtomicU64::new(0),
    graphics_binary: AtomicU64::new(0),
    compute_spirv: AtomicU64::new(0),
    compute_binary: AtomicU64::new(0),
};

pub(super) fn store_shaders_created(stage: vk::ShaderStageFlags, code: vk::ShaderCodeTypeEXT, count: usize) {
    STORE_SHADERS.record(stage, code, count);
}

/// The game's store loader runs once. Read after both sets of startup workers have joined.
pub(super) fn log_store_shaders(spirv: bool) {
    let [graphics_spirv, graphics_binary, compute_spirv, compute_binary] = STORE_SHADERS.read();
    crate::info!(
        "NFRAME LIVE store shader objects DS_NATIVE_STORE_SPIRV={} graphics_spirv={graphics_spirv} graphics_binary={graphics_binary} compute_spirv={compute_spirv} compute_binary={compute_binary}",
        u8::from(spirv),
    );
}

pub(in crate::gpu) trait DeviceWork {
    unsafe fn work_shader_module(&self, info: &vk::ShaderModuleCreateInfo<'_>,
        alloc: Option<&vk::AllocationCallbacks<'_>>, site: Site) -> Result<vk::ShaderModule, vk::Result>;
    unsafe fn work_graphics_pipelines(&self, cache: vk::PipelineCache, infos: &[vk::GraphicsPipelineCreateInfo<'_>],
        alloc: Option<&vk::AllocationCallbacks<'_>>, site: Site) -> Result<Vec<vk::Pipeline>, (Vec<vk::Pipeline>, vk::Result)>;
    unsafe fn work_compute_pipelines(&self, cache: vk::PipelineCache, infos: &[vk::ComputePipelineCreateInfo<'_>],
        alloc: Option<&vk::AllocationCallbacks<'_>>, site: Site) -> Result<Vec<vk::Pipeline>, (Vec<vk::Pipeline>, vk::Result)>;
}

impl DeviceWork for ash::Device {
    unsafe fn work_shader_module(&self, info: &vk::ShaderModuleCreateInfo<'_>,
        alloc: Option<&vk::AllocationCallbacks<'_>>, site: Site) -> Result<vk::ShaderModule, vk::Result> {
        site.counters().create(Kind::Modules, 1, || unsafe { create_module(self, info, alloc) })
    }

    unsafe fn work_graphics_pipelines(&self, cache: vk::PipelineCache, infos: &[vk::GraphicsPipelineCreateInfo<'_>],
        alloc: Option<&vk::AllocationCallbacks<'_>>, site: Site) -> Result<Vec<vk::Pipeline>, (Vec<vk::Pipeline>, vk::Result)> {
        site.counters().create(Kind::Graphics, infos.len(), || unsafe { self.create_graphics_pipelines(cache, infos, alloc).map_err(vk_lost_pair("vkCreateGraphicsPipelines")) })
    }

    unsafe fn work_compute_pipelines(&self, cache: vk::PipelineCache, infos: &[vk::ComputePipelineCreateInfo<'_>],
        alloc: Option<&vk::AllocationCallbacks<'_>>, site: Site) -> Result<Vec<vk::Pipeline>, (Vec<vk::Pipeline>, vk::Result)> {
        site.counters().create(Kind::Compute, infos.len(), || unsafe { create_compute(self, cache, infos, alloc) })
    }
}

/// The driver-call boundary for a module whose caller owns its accounting.
pub(in crate::gpu) unsafe fn create_module(
    device: &ash::Device, info: &vk::ShaderModuleCreateInfo<'_>, alloc: Option<&vk::AllocationCallbacks<'_>>,
) -> Result<vk::ShaderModule, vk::Result> {
    unsafe { device.create_shader_module(info, alloc).map_err(vk_lost("vkCreateShaderModule")) }
}

/// Private replay probes use this boundary without adding to frame counters.
pub(in crate::gpu) unsafe fn create_compute(
    device: &ash::Device, cache: vk::PipelineCache, infos: &[vk::ComputePipelineCreateInfo<'_>],
    alloc: Option<&vk::AllocationCallbacks<'_>>,
) -> Result<Vec<vk::Pipeline>, (Vec<vk::Pipeline>, vk::Result)> {
    unsafe { device.create_compute_pipelines(cache, infos, alloc).map_err(vk_lost_pair("vkCreateComputePipelines")) }
}

/// Private replay probes own their pipeline and accounting.
pub(in crate::gpu) unsafe fn create_graphics(
    device: &ash::Device, cache: vk::PipelineCache, infos: &[vk::GraphicsPipelineCreateInfo<'_>],
    alloc: Option<&vk::AllocationCallbacks<'_>>,
) -> Result<Vec<vk::Pipeline>, (Vec<vk::Pipeline>, vk::Result)> {
    unsafe { device.create_graphics_pipelines(cache, infos, alloc).map_err(vk_lost_pair("vkCreateGraphicsPipelines")) }
}

pub(in crate::gpu) unsafe fn shader_objects(
    loader: &shader_object::Device,
    infos: &[vk::ShaderCreateInfoEXT<'_>],
    alloc: Option<&vk::AllocationCallbacks<'_>>,
    site: Site,
) -> Result<Vec<vk::ShaderEXT>, (Vec<vk::ShaderEXT>, vk::Result)> {
    site.counters().observe(infos.len(), || unsafe { loader.create_shaders(infos, alloc).map_err(vk_lost_pair("vkCreateShadersEXT")) }, |counters| {
        let binary = infos.iter().filter(|info| info.code_type == vk::ShaderCodeTypeEXT::BINARY).count();
        counters.add(Kind::Binary, binary);
        counters.add(Kind::Spirv, infos.len() - binary);
    })
}

pub(in crate::gpu) fn translate_entry() {
    Site::Translate.counters().add(Kind::Translate, 1);
}

/// Pair a vendor SDK start with its teardown. Retired contexts can coexist with new ones.
pub(in crate::gpu) fn upscaler_unobserved(on: bool) {
    if on { UPSCALER.begin(); } else { UPSCALER.end(); }
}

#[derive(Default)]
pub(in crate::gpu) struct Snapshot {
    counts: [Counts; SITE_COUNT],
    activity: [u64; SITE_COUNT],
    settled: bool,
    upscaler: u64,
}

impl Snapshot {
    pub(in crate::gpu) fn take() -> Self {
        Self::read(&SITES, &UPSCALER)
    }

    fn read(sites: &[Counters; SITE_COUNT], upscaler: &Activity) -> Self {
        let activity = std::array::from_fn(|i| sites[i].activity.read());
        let upscaler = upscaler.read();
        let published: [u32; SITE_COUNT] = std::array::from_fn(|i| sites[i].published.load(Acquire));
        let counts = std::array::from_fn(|i| sites[i].counts.each_ref().map(|count| count.load(Relaxed)));
        fence(Acquire);
        // A call may have returned from ash without publishing its counters yet.
        // A cut through an active update cannot certify a zero window.
        let settled = sites.iter().zip(activity).zip(published).all(|((site, before), published)| {
            before == site.activity.read()
                && Activity::in_flight(before) == 0
                && Activity::started(before) == published
        });
        Self { counts, activity, settled, upscaler }
    }

    fn totals(&self) -> Counts {
        std::array::from_fn(|field| self.counts.iter().map(|site| site[field]).sum())
    }

    pub(in crate::gpu) fn render_totals(&self, out: &mut String, phase: &str) {
        let row = Row { phase, window: format_args!("-"), first: 0, last: 0, complete: self.settled,
            unobserved: Activity::in_flight(self.upscaler) != 0 };
        let overlaps: u64 = self.activity.iter().map(|&activity| Activity::in_flight(activity)).sum();
        row.write(out, format_args!("ALL"), self.totals(), overlaps);
    }

    pub(in crate::gpu) fn render_play(
        &self, end: &Self, out: &mut String, window: Arguments<'_>,
        first: u64, last: u64, complete: bool,
    ) {
        self.render_span(end, out, "play", window, first, last, complete);
    }

    /// The change between two snapshots under any phase name (`play`, or `store` for the startup store work).
    pub(in crate::gpu) fn render_span(
        &self, end: &Self, out: &mut String, phase: &str, window: Arguments<'_>,
        first: u64, last: u64, complete: bool,
    ) {
        let deltas: [Counts; SITE_COUNT] = std::array::from_fn(|i| {
            std::array::from_fn(|field| end.counts[i][field].wrapping_sub(self.counts[i][field]))
        });
        let row = Row {
            phase, window, first, last,
            complete: complete && self.settled && end.settled,
            unobserved: self.upscaler != end.upscaler || Activity::in_flight(self.upscaler) != 0,
        };
        let totals = std::array::from_fn(|field| deltas.iter().map(|site| site[field]).sum());
        let overlaps = self.activity.map(Activity::in_flight);
        row.write(out, format_args!("ALL"), totals, overlaps.iter().sum());
        for ((site, counts), overlaps) in Site::ALL.iter().zip(deltas).zip(overlaps) {
            if counts != [0; FIELDS] || overlaps != 0 {
                row.write(out, format_args!("{site:?}"), counts, overlaps);
            }
        }
    }
}

struct Row<'a> {
    phase: &'a str,
    window: Arguments<'a>,
    first: u64,
    last: u64,
    complete: bool,
    unobserved: bool,
}

impl Row<'_> {
    fn write(&self, out: &mut String, site: Arguments<'_>, counts: Counts, overlaps: u64) {
        let [translate, modules, objects_spirv, objects_binary, gfx_pipelines, compute_pipelines, failed] = counts;
        let _ = writeln!(out,
            "A7 SHADER_WORK phase={} window={} first={} last={} complete={} site={site} translate={translate} modules={modules} objects_spirv={objects_spirv} objects_binary={objects_binary} gfx_pipelines={gfx_pipelines} compute_pipelines={compute_pipelines} failed={failed} overlaps={overlaps} unobserved={}",
            self.phase, self.window, self.first, self.last, u8::from(self.complete), u8::from(self.unobserved));
    }
}

#[cfg(test)]
mod test_scope;

#[cfg(test)]
mod tests {
    use super::test_scope;
    use super::*;
    use ash::vk::Handle;
    use std::ffi::{CStr, c_char, c_void};
    use std::path::{Path, PathBuf};

    #[test]
    fn native_store_shader_counts_separate_graphics_and_compute_code_types() {
        let counts = StoreShaderCounts::default();
        counts.record(vk::ShaderStageFlags::VERTEX, vk::ShaderCodeTypeEXT::SPIRV, 1);
        counts.record(vk::ShaderStageFlags::FRAGMENT, vk::ShaderCodeTypeEXT::SPIRV, 1);
        counts.record(vk::ShaderStageFlags::MESH_EXT, vk::ShaderCodeTypeEXT::BINARY, 1);
        counts.record(vk::ShaderStageFlags::COMPUTE, vk::ShaderCodeTypeEXT::SPIRV, 4);
        counts.record(vk::ShaderStageFlags::COMPUTE, vk::ShaderCodeTypeEXT::BINARY, 8);
        assert_eq!(counts.read(), [2, 1, 4, 8]);
    }

    #[test]
    fn vulkan_wrappers_count_requests_and_preserve_handles_and_errors() {
        unsafe extern "system" fn module(
            _: vk::Device, _: *const vk::ShaderModuleCreateInfo<'_>,
            _: *const vk::AllocationCallbacks<'_>, out: *mut vk::ShaderModule,
        ) -> vk::Result {
            unsafe { out.write(vk::ShaderModule::from_raw(11)) };
            vk::Result::SUCCESS
        }

        unsafe extern "system" fn graphics(
            _: vk::Device, _: vk::PipelineCache, count: u32, _: *const vk::GraphicsPipelineCreateInfo<'_>,
            _: *const vk::AllocationCallbacks<'_>, out: *mut vk::Pipeline,
        ) -> vk::Result {
            for i in 0..count as usize {
                unsafe { out.add(i).write(vk::Pipeline::from_raw(21 + i as u64)) };
            }
            vk::Result::SUCCESS
        }

        unsafe extern "system" fn compute(
            _: vk::Device, _: vk::PipelineCache, count: u32, _: *const vk::ComputePipelineCreateInfo<'_>,
            _: *const vk::AllocationCallbacks<'_>, out: *mut vk::Pipeline,
        ) -> vk::Result {
            for i in 0..count as usize {
                let handle = if i == 0 { vk::Pipeline::from_raw(31) } else { vk::Pipeline::null() };
                unsafe { out.add(i).write(handle) };
            }
            vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
        }

        unsafe extern "system" fn shaders(
            _: vk::Device, count: u32, _: *const vk::ShaderCreateInfoEXT<'_>,
            _: *const vk::AllocationCallbacks<'_>, out: *mut vk::ShaderEXT,
        ) -> vk::Result {
            for i in 0..count as usize {
                unsafe { out.add(i).write(vk::ShaderEXT::from_raw(41 + i as u64)) };
            }
            vk::Result::SUCCESS
        }

        unsafe extern "system" fn get_device_proc(_: vk::Device, name: *const c_char) -> vk::PFN_vkVoidFunction {
            if unsafe { CStr::from_ptr(name) } == c"vkCreateShadersEXT" {
                Some(unsafe { std::mem::transmute::<vk::PFN_vkCreateShadersEXT, unsafe extern "system" fn()>(shaders) })
            } else {
                None
            }
        }

        let instance = unsafe { ash::Instance::load_with(|name| {
            if name == c"vkGetDeviceProcAddr" { get_device_proc as *const c_void } else { std::ptr::null() }
        }, vk::Instance::null()) };
        let device = unsafe { ash::Device::load_with(|name| match name.to_bytes() {
            b"vkCreateShaderModule" => module as *const c_void,
            b"vkCreateGraphicsPipelines" => graphics as *const c_void,
            b"vkCreateComputePipelines" => compute as *const c_void,
            _ => std::ptr::null(),
        }, vk::Device::null()) };
        let loader = shader_object::Device::new(&instance, &device);
        let cache = vk::PipelineCache::null();
        let site = Site::Unit;
        let before = Snapshot::take();

        unsafe {
            assert_eq!(device.work_shader_module(&Default::default(), None, site), Ok(vk::ShaderModule::from_raw(11)));
            assert_eq!(device.work_graphics_pipelines(cache, &[Default::default(); 3], None, site),
                Ok([21, 22, 23].map(vk::Pipeline::from_raw).to_vec()));
            assert_eq!(device.work_compute_pipelines(cache, &[Default::default(); 2], None, site),
                Err((vec![vk::Pipeline::from_raw(31), vk::Pipeline::null()], vk::Result::ERROR_OUT_OF_DEVICE_MEMORY)));
            let infos = [vk::ShaderCodeTypeEXT::BINARY, vk::ShaderCodeTypeEXT::SPIRV, vk::ShaderCodeTypeEXT::BINARY]
                .map(|kind| vk::ShaderCreateInfoEXT::default().code_type(kind));
            assert_eq!(shader_objects(&loader, &infos, None, site), Ok([41, 42, 43].map(vk::ShaderEXT::from_raw).to_vec()));
        }
        let after = Snapshot::take();
        let delta: Counts = std::array::from_fn(|f| after.counts[site as usize][f] - before.counts[site as usize][f]);
        assert_eq!(delta, [0, 1, 1, 2, 3, 2, 2]);
        assert_eq!(Activity::in_flight(after.activity[site as usize]), 0);
    }

    #[test]
    fn zero_window_has_exact_all_row_and_no_site_rows() {
        let sites = [const { Counters::new() }; SITE_COUNT];
        let snapshot = Snapshot::read(&sites, &Activity::new());
        let mut out = String::new();
        snapshot.render_play(&snapshot, &mut out, format_args!("N:7"), 12, 44, true);
        assert_eq!(out, "A7 SHADER_WORK phase=play window=N:7 first=12 last=44 complete=1 site=ALL translate=0 modules=0 objects_spirv=0 objects_binary=0 gfx_pipelines=0 compute_pipelines=0 failed=0 overlaps=0 unobserved=0\n");
    }

    #[test]
    fn calls_open_at_window_start_count_as_overlaps() {
        let sites = [const { Counters::new() }; SITE_COUNT];
        let upscaler = Activity::new();
        let draw = &sites[Site::Draw as usize];
        let exec = &sites[Site::Exec as usize];
        draw.activity.begin();
        exec.activity.begin();
        let start = Snapshot::read(&sites, &upscaler);
        draw.activity.end();
        draw.add(Kind::Modules, 1);
        draw.published.fetch_add(1, Relaxed);
        exec.activity.end();
        exec.add(Kind::Compute, 3);
        exec.published.fetch_add(1, Relaxed);
        let end = Snapshot::read(&sites, &upscaler);

        let mut out = String::new();
        start.render_play(&end, &mut out, format_args!("N:8"), 44, 76, true);
        assert_eq!(out, concat!(
            "A7 SHADER_WORK phase=play window=N:8 first=44 last=76 complete=0 site=ALL translate=0 modules=1 objects_spirv=0 objects_binary=0 gfx_pipelines=0 compute_pipelines=3 failed=0 overlaps=2 unobserved=0\n",
            "A7 SHADER_WORK phase=play window=N:8 first=44 last=76 complete=0 site=Exec translate=0 modules=0 objects_spirv=0 objects_binary=0 gfx_pipelines=0 compute_pipelines=3 failed=0 overlaps=1 unobserved=0\n",
            "A7 SHADER_WORK phase=play window=N:8 first=44 last=76 complete=0 site=Draw translate=0 modules=1 objects_spirv=0 objects_binary=0 gfx_pipelines=0 compute_pipelines=0 failed=0 overlaps=1 unobserved=0\n",
        ));
    }

    #[test]
    fn totals_row_uses_the_snapshots_own_settled_flag_and_open_calls() {
        let sites = [const { Counters::new() }; SITE_COUNT];
        let upscaler = Activity::new();
        let draw = &sites[Site::Draw as usize];
        draw.activity.begin();
        let open = Snapshot::read(&sites, &upscaler);
        let mut out = String::new();
        open.render_totals(&mut out, "boot");
        assert_eq!(out, "A7 SHADER_WORK phase=boot window=- first=0 last=0 complete=0 site=ALL translate=0 modules=0 objects_spirv=0 objects_binary=0 gfx_pipelines=0 compute_pipelines=0 failed=0 overlaps=1 unobserved=0
");
        draw.activity.end();
        draw.add(Kind::Modules, 1);
        draw.published.fetch_add(1, Relaxed);
        let settled = Snapshot::read(&sites, &upscaler);
        let mut out = String::new();
        settled.render_totals(&mut out, "boot");
        assert_eq!(out, "A7 SHADER_WORK phase=boot window=- first=0 last=0 complete=1 site=ALL translate=0 modules=1 objects_spirv=0 objects_binary=0 gfx_pipelines=0 compute_pipelines=0 failed=0 overlaps=0 unobserved=0
");
    }

    #[test]
    fn a_return_pending_publication_and_a_short_lived_vendor_context_are_visible() {
        let sites = [const { Counters::new() }; SITE_COUNT];
        let upscaler = Activity::new();
        let start = Snapshot::read(&sites, &upscaler);
        sites[Site::Exec as usize].activity.begin();
        sites[Site::Exec as usize].activity.end();
        upscaler.begin();
        upscaler.end();
        let end = Snapshot::read(&sites, &upscaler);
        let mut out = String::new();
        start.render_play(&end, &mut out, format_args!("N:9"), 76, 108, true);
        assert_eq!(out, "A7 SHADER_WORK phase=play window=N:9 first=76 last=108 complete=0 site=ALL translate=0 modules=0 objects_spirv=0 objects_binary=0 gfx_pipelines=0 compute_pipelines=0 failed=0 overlaps=0 unobserved=1\n");
    }

    fn scan(path: &Path, source: &str, violations: &mut Vec<String>) {
        const CALLS: &[&str] = &["create_shader_module", "create_graphics_pipelines", "create_compute_pipelines", "create_shaders"];
        let mut rest = source;
        while let Some(start) = rest.find(|c: char| c.is_alphanumeric() || c == '_') {
            rest = &rest[start..];
            let end = rest.find(|c: char| !(c.is_alphanumeric() || c == '_')).unwrap_or(rest.len());
            let (word, tail) = rest.split_at(end);
            if word.starts_with("create_ray_tracing_pipelines") || CALLS.contains(&word) && tail.trim_start().starts_with('(') {
                let line = source[..source.len() - rest.len()].bytes().filter(|&b| b == b'\n').count() + 1;
                violations.push(format!("{}:{line}: {word}", path.display()));
            }
            rest = tail;
        }
    }

    fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                rust_files(&path, out);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                out.push(path);
            }
        }
    }

    /// The raw creation calls in the runtime code under `root`: every `.rs` file except the wrapper and the files the
    /// `mod` declarations make `cfg(test)`-only (the wrapper rule is for the shipping engine; test code is not shipping).
    fn audit_tree(root: &Path, wrapper: &Path) -> Vec<String> {
        let test_only = test_scope::test_only_files(root);
        let mut files = Vec::new();
        rust_files(root, &mut files);
        let mut violations = Vec::new();
        for path in files {
            if path != wrapper && !test_only.contains(&path) {
                scan(&path, &std::fs::read_to_string(&path).unwrap(), &mut violations);
            }
        }
        violations.sort();
        violations
    }

    #[test]
    fn all_runtime_creation_sites_use_work_wrappers() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let violations = audit_tree(&root, &root.join("gpu/direct/work.rs"));
        assert!(violations.is_empty(), "raw Vulkan creation calls:
{}", violations.join("
"));
    }

    #[test]
    fn the_declarations_make_the_native_frame_test_files_test_only() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let test_only = test_scope::test_only_files(&root);
        let frame = root.join("gpu/native_frame");
        for file in ["fixedbuf_tests.rs", "live_window_tests.rs", "fmtbuf_device_tests.rs", "compute_tests.rs"] {
            assert!(test_only.contains(&frame.join(file)), "{file} is declared under cfg(test)");
        }
        for file in ["draw.rs", "fmtbuf.rs", "live.rs"] {
            assert!(!test_only.contains(&frame.join(file)), "{file} is shipping code");
        }
        assert!(!test_only.contains(&root.join("gpu/direct/work.rs")));
        assert!(test_only.contains(&root.join("gpu/direct/work/test_scope.rs")));
    }

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("dsport-work-audit-{}-{tag}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Scratch(dir)
        }

        fn put(&self, rel: &str, text: &str) {
            let path = self.0.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }

        fn audit(&self) -> Vec<String> {
            let cut = self.0.display().to_string().len() + 1;
            audit_tree(&self.0, &self.0.join("wrapper.rs")).into_iter().map(|v| v[cut..].replace('\\', "/")).collect()
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const RAW: &str = "fn f(d: &D) {
    d.create_compute_pipelines(c, &[i], None);
    d.create_shader_module(&m, None);
}
";

    #[test]
    fn a_made_up_raw_call_in_a_runtime_file_fails_the_audit() {
        let t = Scratch::new("runtime");
        t.put("lib.rs", "mod a;
mod b;
#[cfg(not(test))]
mod c;
#[cfg(any(test, unix))]
mod d;
");
        t.put("a.rs", RAW);
        t.put("b/mod.rs", "mod deeper;
");
        t.put("b/deeper.rs", RAW);
        t.put("c.rs", RAW);
        t.put("d.rs", RAW);
        t.put("loose.rs", RAW);
        t.put("x_tests.rs", RAW);
        t.put("tests.rs", RAW);
        let found = t.audit();
        let files: Vec<&str> = found.iter().map(|v| v.split(':').next().unwrap()).collect();
        assert_eq!(files, ["a.rs", "a.rs", "b/deeper.rs", "b/deeper.rs", "c.rs", "c.rs", "d.rs", "d.rs", "loose.rs", "loose.rs", "tests.rs", "tests.rs", "x_tests.rs", "x_tests.rs"]);
    }

    #[test]
    fn a_made_up_raw_call_in_a_cfg_test_module_does_not_fail_the_audit() {
        let t = Scratch::new("cfgtest");
        t.put("lib.rs", concat!(
            "mod ok;
",
            "#[cfg(test)]
mod t1;
",
            "#[cfg(all(test, unix))]
mod t2;
",
            "#[cfg(test)]
#[path = \"far/t3.rs\"]
mod t3;
",
            "#[cfg(test)]
mod t4 { mod inner; }
",
            "#[cfg(test)]
mod t5;
",
            "mod inner_attr;
",
            "mod all_test_items;
",
        ));
        t.put("ok.rs", "fn f(d: &D) { d.work_shader_module(&m, None, s); }
");
        for file in ["t1.rs", "t2.rs", "far/t3.rs", "t4/inner.rs", "t5/mod.rs", "t5/child.rs", "inner_attr.rs", "all_test_items.rs"] {
            t.put(file, RAW);
        }
        t.put("t5/mod.rs", &format!("mod child;
{RAW}"));
        t.put("inner_attr.rs", &format!("#![cfg(test)]
{RAW}"));
        t.put("all_test_items.rs", &format!("#[cfg(test)]
{}", RAW.replace("fn f", "fn g")));
        assert_eq!(t.audit(), Vec::<String>::new());
    }

    #[test]
    fn a_file_reached_by_a_runtime_declaration_too_is_still_audited() {
        let t = Scratch::new("both");
        t.put("lib.rs", "mod shared;
#[cfg(test)]
mod t { #[path = \"../shared.rs\"] mod again; }
#[cfg(test)]
mod only;
mod mixed;
");
        t.put("shared.rs", RAW);
        t.put("only.rs", RAW);
        t.put("mixed.rs", &format!("#[cfg(test)]
fn a() {{}}
{RAW}"));
        let found = t.audit();
        let files: Vec<&str> = found.iter().map(|v| v.split(':').next().unwrap()).collect();
        assert_eq!(files, ["mixed.rs", "mixed.rs", "shared.rs", "shared.rs"]);
    }

    #[test]
    fn scan_rejects_a_planted_raw_call() {
        let path = Path::new("planted.rs");
        let mut copy = String::from("fn example() {\n    device.work_shader_module(info, None, site);\n");
        let mut violations = Vec::new();
        scan(path, &copy, &mut violations);
        assert!(violations.is_empty());
        copy.push_str("    device.create_shader_module\n        (info, None);\n}\n");
        scan(path, &copy, &mut violations);
        assert_eq!(violations, ["planted.rs:3: create_shader_module"]);
    }
}
