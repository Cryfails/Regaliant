//! native-bench <dir> [--reps 200] [--forms noguards,lean,groups,perlane,votes]
//! Use trusted captures only. The first default run creates a small .ref file
//! per capture. Subsequent runs compare every output with that file as well
//! as with this translator's default. A difference returns a failing status.
//! Forms are independent overlays on the captured spec. Combine with '+'.
//! Timing covers one isolated dispatch, not a frame or a whole batched run.
use ash::vk;
use native::{
    exec::{self, Exec, Groups, ImageDesc, NImage, Pipe},
    gpu::{self, Gpu},
    record::Writer,
};
use rdna::translate::{
    Spec, Stage,
    native::{HEAP_SAMPLED, HEAP_SAMPLERS, HEAP_STORAGE, layout},
};
use std::{
    error::Error,
    fs,
    io::{BufReader, Write},
    path::{Path, PathBuf},
    sync::atomic::Ordering,
};

macro_rules! runtime_only {
    ($($items:tt)*) => {};
}
#[allow(dead_code)]
#[path = "../../../runtime/src/native_rt/bench_capture.rs"]
mod capture;
use capture::Capture;

type R<T> = Result<T, Box<dyn Error>>;
const USAGE: &str =
    "native-bench <dir> [--reps N] [--forms default,noguards,lean,groups,nogroups,perlane,votes,nolock,wavesg,nest,smemwide]";

fn form(spec: &mut Spec, name: &str) -> R<()> {
    for s in name.split('+') {
        match s {
            "default" | "plain" => (),
            "nolock" => spec.lockstep_off = true,
            "noguards" => spec.lane_guards = false,
            "wavesg" => spec.wave_sg = true,
            "nest" => spec.dom_nest = true,
            "smemwide" => spec.smem_wide = true,
            "lean" => spec.lean_loads = true,
            "groups" => spec.smem_groups = true,
            "nogroups" => spec.smem_groups = false,
            "perlane" | "votes" => {
                spec.per_lane = true;
                spec.lane_votes = s == "votes";
            }
            _ => return Err(format!("unknown form {s:?}. {USAGE}").into()),
        }
    }
    Ok(())
}

fn options() -> R<(Vec<PathBuf>, usize, Vec<String>)> {
    let mut args = std::env::args_os().skip(1);
    let dir = PathBuf::from(args.next().ok_or(USAGE)?);
    let mut reps: usize = 200;
    let mut forms = vec![String::from("default")];
    while let Some(arg) = args.next() {
        let value = args.next().ok_or(USAGE)?.into_string().map_err(|_| USAGE)?;
        match arg.to_str() {
            Some("--reps") => reps = value.parse()?,
            Some("--forms") => {
                for name in value.split(',').map(str::trim) {
                    form(&mut native::compile::native_spec_plain(Stage::Compute), name)?;
                    if !forms.iter().any(|s| s == name) {
                        forms.push(name.to_owned());
                    }
                }
            }
            _ => return Err(USAGE.into()),
        }
    }
    if reps == 0 {
        return Err(USAGE.into());
    }
    let mut files = vec![];
    for file in fs::read_dir(dir)? {
        let path = file?.path();
        if path.extension().is_some_and(|s| s == "nb") && path.is_file() {
            files.push(path);
        }
    }
    if files.is_empty() {
        return Err("no .nb captures found".into());
    }
    files.sort();
    Ok((files, reps, forms))
}

// FNV-1a over the unmodified bytes, including NaN payloads and signed zero.
const OFFSET: u64 = 0xcbf29ce484222325;
fn checksum(hash: u64, bytes: &[u8]) -> u64 {
    bytes.iter().fold(hash, |v, &b| (v ^ b as u64).wrapping_mul(0x100000001b3))
}

fn percentiles(ns: &mut [u64]) -> [f64; 3] {
    ns.sort_unstable();
    [0.5, 0.1, 0.9].map(|p| {
        let x = (ns.len() - 1) as f64 * p;
        let i = x.floor() as usize;
        let j = x.ceil() as usize;
        (ns[i] as f64 + (ns[j] - ns[i]) as f64 * x.fract()) / 1000.0
    })
}

// Like native-gpu pipe-stats and native-occ. Exec::pipe leaves the exact device
// module (including any unmarked fallback) in PIPE_MODULES. Query a second
// pipeline with its layout so the statistics flag never affects the timed one.
fn registers(ex: &Exec, pipe: &Pipe) -> Option<String> {
    let ep = ex.gpu.exec_props.as_ref()?;
    let d = ex.device();
    let modules = exec::PIPE_MODULES.lock().ok()?;
    let code = modules.first()?;
    unsafe {
        let module = d
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)
            .ok()?;
        let shader = vk::PipelineShaderStageCreateInfo::default()
            .module(module)
            .name(c"main")
            .stage(vk::ShaderStageFlags::COMPUTE);
        let info = vk::ComputePipelineCreateInfo::default()
            .layout(pipe.layout)
            .stage(shader)
            .flags(vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR);
        let result = d.create_compute_pipelines(vk::PipelineCache::null(), &[info], None);
        d.destroy_shader_module(module, None);
        let pipeline = match result {
            Ok(p) => p[0],
            Err((partial, _)) => {
                for p in partial {
                    d.destroy_pipeline(p, None);
                }
                return None;
            }
        };
        let mut values = vec![];
        let executables = ep
            .get_pipeline_executable_properties(&vk::PipelineInfoKHR::default().pipeline(pipeline))
            .unwrap_or_default();
        for i in 0..executables.len() {
            let q = vk::PipelineExecutableInfoKHR::default()
                .pipeline(pipeline)
                .executable_index(i as u32);
            for s in ep.get_pipeline_executable_statistics(&q).unwrap_or_default() {
                let Ok(name) = s.name_as_c_str() else { continue };
                if !name.to_bytes().eq_ignore_ascii_case(b"Register Count") {
                    continue;
                }
                use vk::PipelineExecutableStatisticFormatKHR as F;
                values.push(match s.format {
                    F::UINT64 => s.value.u64.to_string(),
                    F::INT64 => s.value.i64.to_string(),
                    F::FLOAT64 => s.value.f64.to_string(),
                    _ => continue,
                });
            }
        }
        d.destroy_pipeline(pipeline, None);
        (!values.is_empty()).then(|| values.join("/"))
    }
}

#[derive(Default)]
struct Resources {
    images: Vec<NImage>,
    views: Vec<vk::ImageView>,
    samplers: Vec<vk::Sampler>,
}

impl Resources {
    fn upload(&mut self, ex: &mut Exec, c: &Capture) -> R<()> {
        let mut items = vec![];
        for b in &c.memory {
            if b.addr % 4 != 0 || b.bytes.0.len() % 4 != 0 || !ex.mirror.contains(b.addr, b.bytes.0.len() as u64) {
                return Err("invalid mirror span".into());
            }
            items.push((b.addr, b.bytes.0.as_slice()));
        }
        ex.upload_many(&items)?;
        if !c.gds.0.is_empty() {
            ex.wait_idle()?;
            let buffer = capture::gds(ex)?;
            if c.gds.0.len() as u64 != buffer.size {
                return Err("invalid GDS size".into());
            }
            // Mapped coherent storage, before any replay work uses it.
            unsafe { std::ptr::copy_nonoverlapping(c.gds.0.as_ptr(), buffer.ptr, c.gds.0.len()) };
        }
        for im in &c.images {
            let d = ImageDesc {
                format: vk::Format::from_raw(im.format),
                width: im.width,
                height: im.height,
                layers: im.layers,
                levels: im.levels,
                ty3d: im.ty3d,
                cube: im.cube,
            };
            if d.width == 0 || d.height == 0 || d.layers == 0 || !(1..=32).contains(&d.levels) {
                return Err("invalid image dimensions".into());
            }
            self.images.push(ex.make_image(&d)?);
            let img = self.images.last().unwrap();
            for p in &im.parts {
                if p.level >= d.levels
                    || p.layer >= if d.ty3d { 1 } else { d.layers }
                    || p.bytes.0.is_empty()
                    || p.bytes.0.len() as u64 != Exec::level_bytes(img, p.level, 1, if p.stencil { 1 } else { im.texel })
                {
                    return Err("invalid image subresource".into());
                }
                if p.stencil {
                    // upload_level targets depth. Copy the packed stencil aspect separately.
                    let staging = ex.gpu.buffer(p.bytes.0.len() as u64, true)?;
                    let driver = ex.device().clone();
                    let (src, dst) = (staging.buffer, img.image);
                    let layers = vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::STENCIL,
                        mip_level: p.level,
                        base_array_layer: p.layer,
                        layer_count: 1,
                    };
                    let extent = vk::Extent3D {
                        width: (d.width >> p.level).max(1),
                        height: (d.height >> p.level).max(1),
                        depth: 1,
                    };
                    let region = vk::BufferImageCopy::default().image_subresource(layers).image_extent(extent);
                    unsafe { std::ptr::copy_nonoverlapping(p.bytes.0.as_ptr(), staging.ptr, p.bytes.0.len()) };
                    ex.hook(Box::new(move |cb| unsafe {
                        driver.cmd_copy_buffer_to_image(cb, src, dst, vk::ImageLayout::GENERAL, &[region]);
                    }))?;
                    ex.wait_idle()?;
                    ex.gpu.free_buffer(staging);
                } else {
                    ex.upload_level(img, p.level, p.layer, 1, &p.bytes.0)?;
                }
            }
        }
        for v in &c.views {
            let img = self.images.get(v.image as usize).ok_or("invalid image index")?;
            let (binding, max) = if v.storage {
                (HEAP_STORAGE, gpu::HEAP_STORAGE_MAX)
            } else {
                (HEAP_SAMPLED, gpu::HEAP_SAMPLED_MAX)
            };
            if v.index >= max || v.storage && !img.storage {
                return Err("incompatible heap view".into());
            }
            let [r, g, b, a] = v.components.map(|x| vk::ComponentSwizzle::from_raw(x as i32));
            let comps = vk::ComponentMapping { r, g, b, a };
            let ty = vk::ImageViewType::from_raw(v.ty);
            let format = vk::Format::from_raw(v.format);
            let view = if v.stencil {
                ex.stencil_view(img, ty, comps, v.layer, v.layers)?
            } else if v.min_lod {
                if !ex.gpu.min_lod {
                    return Err("captured view requires imageViewMinLod".into());
                }
                let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
                let mut min = vk::ImageViewMinLodCreateInfoEXT::default().min_lod(1.0);
                let range = vk::ImageSubresourceRange {
                    aspect_mask: img.aspect,
                    base_mip_level: v.level,
                    level_count: v.levels,
                    base_array_layer: v.layer,
                    layer_count: v.layers,
                };
                let ci = vk::ImageViewCreateInfo::default()
                    .image(img.image)
                    .view_type(ty)
                    .format(format)
                    .components(comps)
                    .subresource_range(range)
                    .push_next(&mut usage)
                    .push_next(&mut min);
                unsafe { ex.device().create_image_view(&ci, None) }.map_err(|e| format!("min LOD view: {e:?}"))?
            } else {
                ex.image_view(img, ty, format, comps, v.level, v.levels, v.layer, v.layers, v.storage)?
            };
            self.views.push(view);
            // Executor images stay in GENERAL, even when sampled and stored
            // through distinct views of the same allocation.
            let info = [vk::DescriptorImageInfo::default()
                .image_view(view)
                .image_layout(vk::ImageLayout::GENERAL)];
            let ty = if v.storage {
                vk::DescriptorType::STORAGE_IMAGE
            } else {
                vk::DescriptorType::SAMPLED_IMAGE
            };
            let write = vk::WriteDescriptorSet::default()
                .dst_set(ex.gpu.heap_set)
                .dst_binding(binding)
                .dst_array_element(v.index)
                .descriptor_type(ty)
                .image_info(&info);
            unsafe { ex.device().update_descriptor_sets(&[write], &[]) };
        }
        for s in &c.samplers {
            if s.index >= gpu::HEAP_SAMPLERS_MAX {
                return Err("invalid sampler index".into());
            }
            let sampler = ex.gpu.sampler_from(&s.words, s.compare, s.aniso, s.bias16)?;
            self.samplers.push(sampler);
            ex.heap_put(HEAP_SAMPLERS, s.index, vk::ImageView::null(), sampler);
        }
        ex.wait_idle()?;
        Ok(())
    }

    fn release(self, ex: &mut Exec) {
        unsafe {
            for v in self.views {
                ex.device().destroy_image_view(v, None);
            }
            for s in self.samplers {
                ex.device().destroy_sampler(s, None);
            }
        }
        for im in self.images {
            ex.destroy_image_now(&im);
        }
    }

    fn outputs(&self, ex: &mut Exec, c: &Capture) -> R<String> {
        let mut sums = Vec::new();
        if !c.gds.0.is_empty() {
            let b = capture::gds(ex)?;
            let bytes = unsafe { std::slice::from_raw_parts(b.ptr, b.size as usize) };
            sums.push(format!("gds={:016x}", checksum(OFFSET, bytes)));
        }
        for r in c.ranges.iter().filter(|r| r.written) {
            let mut data = vec![0; r.len.next_multiple_of(4) as usize];
            ex.read(r.addr, &mut data)?;
            sums.push(format!(
                "buffer{}={:016x}",
                r.resource,
                checksum(OFFSET, &data[..r.len as usize])
            ));
        }
        for (id, img) in self.images.iter().enumerate() {
            let mut hash = OFFSET;
            let mut written = false;
            for p in &c.images[id].parts {
                if writable(c, id, p) {
                    let data = ex.read_level(img, p.level, p.layer, 1, p.bytes.0.len() as u64)?;
                    hash = checksum(hash, &data);
                    written = true;
                }
            }
            if written {
                sums.push(format!("image{id}={hash:016x}"));
            }
        }
        Ok(sums.join(" "))
    }
}

fn writable(c: &Capture, id: usize, p: &capture::Part) -> bool {
    if p.stencil {
        return false;
    }
    c.views.iter().any(|v| {
        v.storage
            && v.image as usize == id
            && (v.level..v.level + v.levels).contains(&p.level)
            && (v.layer..v.layer + v.layers).contains(&p.layer)
    })
}

// Save writable data once on the GPU. Restore it before *every* dispatch,
// including the warmup and the first repetition of a different form. Copy
// merged mirror regions only once even when several descriptors overlap.
#[derive(Default)]
struct Copies {
    gds: Option<(vk::Buffer, u64)>,
    buffers: Vec<vk::BufferCopy>,
    images: Vec<(vk::Image, vk::BufferImageCopy)>,
    len: u64,
}

impl Copies {
    fn new(c: &Capture, res: &Resources, ex: &Exec) -> R<Self> {
        let mut out = Self::default();
        if !c.gds.0.is_empty() {
            let b = capture::gds(ex)?;
            out.gds = Some((b.buffer, b.size));
            out.len = b.size;
        }
        for b in &c.memory {
            let len = b.bytes.0.len() as u64;
            if c.ranges
                .iter()
                .any(|r| r.written && r.addr < b.addr + len && b.addr < r.addr + r.len)
            {
                out.buffers.push(vk::BufferCopy {
                    src_offset: b.addr - c.base,
                    dst_offset: out.len,
                    size: len,
                });
                out.len += len;
            }
        }
        for (id, img) in res.images.iter().enumerate() {
            let d = &img.desc;
            for p in &c.images[id].parts {
                if !writable(c, id, p) {
                    continue;
                }
                out.len = out.len.next_multiple_of(16);
                let level = p.level;
                let extent = vk::Extent3D {
                    width: (d.width >> level).max(1),
                    height: (d.height >> level).max(1),
                    depth: if d.ty3d { (d.layers >> level).max(1) } else { 1 },
                };
                let layers = vk::ImageSubresourceLayers {
                    aspect_mask: img.aspect,
                    mip_level: level,
                    base_array_layer: p.layer,
                    layer_count: 1,
                };
                let copy = vk::BufferImageCopy::default()
                    .buffer_offset(out.len)
                    .image_subresource(layers)
                    .image_extent(extent);
                out.images.push((img.image, copy));
                out.len += p.bytes.0.len() as u64;
            }
        }
        Ok(out)
    }

    fn record(self: &std::sync::Arc<Self>, ex: &mut Exec, saved: vk::Buffer, restore: bool) -> R<()> {
        if self.len == 0 {
            return Ok(());
        }
        let d = ex.device().clone();
        let mirror = ex.mirror.buffer;
        let copies = self.clone();
        ex.hook(Box::new(move |cb| unsafe {
            if let Some((gds, size)) = copies.gds {
                let (src, dst) = if restore { (saved, gds) } else { (gds, saved) };
                d.cmd_copy_buffer(
                    cb,
                    src,
                    dst,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size,
                    }],
                );
            }
            for &b in &copies.buffers {
                if restore {
                    let reverse = vk::BufferCopy {
                        src_offset: b.dst_offset,
                        dst_offset: b.src_offset,
                        size: b.size,
                    };
                    d.cmd_copy_buffer(cb, saved, mirror, &[reverse]);
                } else {
                    d.cmd_copy_buffer(cb, mirror, saved, &[b]);
                }
            }
            for &(image, copy) in &copies.images {
                if restore {
                    d.cmd_copy_buffer_to_image(cb, saved, image, vk::ImageLayout::GENERAL, &[copy]);
                } else {
                    d.cmd_copy_image_to_buffer(cb, image, vk::ImageLayout::GENERAL, saved, &[copy]);
                }
            }
        }))?;
        Ok(())
    }
}

fn device_check(wave_sg: bool, partitioned: bool, spec: &Spec) -> R<()> {
    if spec.wave_sg && !wave_sg {
        return Err("form requires 32-lane compute subgroups".into());
    }
    if spec.marks_part && !partitioned {
        return Err("form requires partitioned subgroup operations".into());
    }
    Ok(())
}

struct Job<'a> {
    cap: &'a Capture,
    resources: &'a Resources,
    copies: std::sync::Arc<Copies>,
    saved: vk::Buffer,
    insts: Vec<rdna::Inst>,
    plan: rdna::analysis::Plan,
    record: Vec<u32>,
    reps: usize,
}

impl Job<'_> {
    fn dispatch(&self, ex: &mut Exec, pipe: &Pipe) -> R<()> {
        self.copies.record(ex, self.saved, true)?;
        // The barrier mark follows the restore, immediately before dispatch.
        ex.order();
        ex.dispatch(pipe, &self.record, Groups::Direct(self.cap.groups))?;
        ex.checkpoint(self.cap.hash, false);
        Ok(())
    }

    fn time(&self, ex: &mut Exec, pipe: &Pipe) -> R<([f64; 3], String)> {
        ex.clear_watchdog();
        self.dispatch(ex, pipe)?;
        ex.wait_idle()?;
        if ex.watchdog_fired() {
            return Err("warmup hit the loop watchdog".into());
        }
        let mut ns = Vec::new();
        while ns.len() < self.reps {
            let n = (self.reps - ns.len()).min(256);
            ex.gprof_begin()?;
            let submitted = (0..n).try_for_each(|_| self.dispatch(ex, pipe));
            let profile = ex.gprof_take();
            submitted?;
            let before = ns.len();
            for (kind, hash, _, elapsed, _) in profile? {
                if kind == exec::GK_DISPATCH && hash == self.cap.hash {
                    ns.push(elapsed);
                }
            }
            if ns.len() - before != n || ex.watchdog_fired() {
                return Err("missing timestamps or shader watchdog fired".into());
            }
        }
        if ns.iter().all(|&v| v == 0) {
            return Err("no measurable GPU timestamps".into());
        }
        Ok((percentiles(&mut ns), self.resources.outputs(ex, self.cap)?))
    }

    fn run(&self, ex: &mut Exec, spec: &Spec) -> R<([f64; 3], String, String)> {
        device_check(gpu::WAVE_SG.load(Ordering::Relaxed), ex.gpu.partitioned, spec)?;
        let pipe = ex.pipe(self.cap.hash, &self.insts, &self.plan, spec)?;
        let stats = registers(ex, &pipe).unwrap_or_else(|| "unavailable".into());
        let timed = self.time(ex, &pipe);
        ex.wait_idle()?;
        ex.free_pipe(pipe);
        let (times, outputs) = timed?;
        Ok((times, outputs, stats))
    }
}

fn reference(path: &Path, sums: &str) -> R<(String, bool)> {
    let path = path.with_extension("nb.ref");
    match fs::read_to_string(&path) {
        Ok(text) => Ok((text.trim_end().to_owned(), false)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let mut file = fs::File::create_new(path)?;
            writeln!(file, "{sums}")?;
            Ok((sums.to_owned(), true))
        }
        Err(e) => Err(e.into()),
    }
}

fn replay(ex: &mut Exec, c: &Capture, path: &Path, forms: &[String], reps: usize, resources: &mut Resources) -> R<bool> {
    let orig = Spec::from_words(std::str::from_utf8(&c.spec.0)?).ok_or("incompatible translator spec")?;
    if orig.stage != Stage::Compute
        || orig.wave64 != c.wave64
        || orig.cs_local_size != c.local
        || orig.cs_rsrc2 != c.rsrc2
        || native::shaderlib::hash_words(&c.words) != c.hash
        || c.base != ex.mirror.base
        || c.size != ex.mirror.size
    {
        return Err("inconsistent capture metadata".into());
    }
    let limits = unsafe { ex.gpu.instance.get_physical_device_properties(ex.gpu.pdev) }.limits;
    if c.groups.contains(&0)
        || c.groups
            .iter()
            .zip(limits.max_compute_work_group_count)
            .any(|(&n, max)| n > max)
    {
        return Err("dispatch outside device limits".into());
    }
    let insts = rdna::decode_program(&c.words).map_err(|e| format!("decode: {}", e.0))?;
    let plan = rdna::analysis::analyze(&insts, orig.user_sgprs, orig.user_base);
    let handles = layout(&insts, &plan, &orig).map_err(|e| format!("layout: {e:?}"))?;
    let writer = Writer::new(&plan, &orig, &handles);
    if writer.dwords() != c.record.len() {
        return Err("record layout changed, recapture".into());
    }
    let mut record = c.record.clone();
    if orig.write_marks && plan.resources.iter().any(|r| r.written) {
        ex.enable_marks(1024, c.marks_base)?;
    }
    ex.place(&writer, &plan, &mut record)?;
    for r in &c.ranges {
        if !ex.mirror.contains(r.addr, r.len)
            || !c
                .memory
                .iter()
                .any(|b| b.addr <= r.addr && b.addr + b.bytes.0.len() as u64 >= r.addr + r.len)
        {
            return Err("missing buffer range".into());
        }
    }
    resources.upload(ex, c)?;
    let copies = std::sync::Arc::new(Copies::new(c, resources, ex)?);
    let saved = ex.gpu.buffer(copies.len.max(4), false)?;
    let result = (|| -> R<bool> {
        copies.record(ex, saved.buffer, false)?;
        ex.wait_idle()?;
        let job = Job {
            cap: c,
            resources,
            copies,
            saved: saved.buffer,
            insts,
            plan,
            record,
            reps,
        };
        let mut valid = true;
        let mut default = None;
        let mut baseline = None;
        for name in forms {
            let mut spec = orig.clone();
            form(&mut spec, name)?;
            let ([median, p10, p90], sums, stats) = match job.run(ex, &spec) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("{:016x} {name} failed: {e}", c.hash);
                    valid = false;
                    continue;
                }
            };
            let mut created = false;
            if name == "default" {
                default = Some(sums.clone());
                let (saved, new) = reference(path, &sums)?;
                baseline = Some(saved);
                created = new;
            }
            let compare = |other: &Option<String>| match other {
                Some(v) if v == &sums => "ok",
                Some(_) => "MISMATCH",
                None => "unavailable",
            };
            let vs_default = compare(&default);
            let vs_ref = if created { "created" } else { compare(&baseline) };
            valid &= vs_default == "ok" && matches!(vs_ref, "ok" | "created");
            println!(
                "{:016x} {name} n={reps} median_us={median:.3} p10_us={p10:.3} p90_us={p90:.3} Register Count={stats} default={vs_default} reference={vs_ref} {sums}",
                c.hash
            );
        }
        Ok(valid)
    })();
    ex.wait_idle()?;
    ex.gpu.free_buffer(saved);
    result
}

fn main() -> R<()> {
    let (files, reps, forms) = options()?;
    // Before creating the Vulkan device or starting any worker threads.
    unsafe {
        std::env::set_var("DS_NATIVE_PIPE_STATS", "1");
        std::env::set_var("DS_NATIVE_GPROF_SEGMENTS", "0");
    }
    let gpu = Gpu::new()?;
    let families = unsafe { gpu.instance.get_physical_device_queue_family_properties(gpu.pdev) };
    if families[gpu.family as usize].timestamp_valid_bits == 0 {
        return Err("no timestamps on the executor queue".into());
    }
    let mut executor = None;
    let mut gpu = Some(gpu);
    let mut failed = false;
    for path in files {
        let run = (|| -> R<bool> {
            let file = fs::File::open(&path)?;
            if file.metadata()?.len() > capture::MAX_BYTES + (64 << 20) {
                return Err("capture exceeds size limit".into());
            }
            let c = Capture::read(BufReader::new(file))?;
            if executor.is_none() {
                let mut ex = Exec::new(gpu.take().ok_or("device initialization failed")?, c.base, c.size)?;
                ex.serial_dispatches = true; // one command and one timestamp per sample, even for batched specs
                executor = Some(ex);
            }
            let ex = executor.as_mut().unwrap();
            let mut resources = Resources::default();
            let result = replay(ex, &c, &path, &forms, reps, &mut resources);
            ex.wait_idle()?;
            resources.release(ex);
            result
        })();
        match run {
            Ok(valid) => failed |= !valid,
            Err(e) => {
                eprintln!("{}: {e}", path.display());
                failed = true;
            }
        }
    }
    if failed {
        return Err("one or more forms failed or differed".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checksum_covers_every_byte_and_is_incremental() {
        assert_eq!(checksum(OFFSET, b"hello"), 0xa430d84680aabd0b);
        assert_eq!(checksum(checksum(OFFSET, b"he"), b"llo"), checksum(OFFSET, b"hello"));
        assert_ne!(checksum(OFFSET, b"hello"), checksum(OFFSET, b"hellO"));
    }
    #[test]
    fn times_are_in_microseconds() {
        assert_eq!(percentiles(&mut [9000, 1000, 5000]), [5.0, 1.8, 8.2]);
        assert_eq!(percentiles(&mut [500]), [0.5; 3]);
    }
    #[test]
    fn reset_only_the_written_part_of_an_aliased_image() {
        let mut cap = Capture::default();
        cap.views.push(capture::View {
            image: 3,
            levels: 4,
            layers: 4,
            ..Default::default()
        });
        let mut part = capture::Part {
            level: 1,
            layer: 2,
            ..Default::default()
        };
        assert!(!writable(&cap, 3, &part));
        cap.views.push(capture::View {
            image: 3,
            storage: true,
            level: 1,
            levels: 1,
            layer: 2,
            layers: 1,
            ..Default::default()
        });
        assert!(writable(&cap, 3, &part));
        assert!(!writable(&cap, 4, &part));
        part.layer = 3;
        assert!(!writable(&cap, 3, &part));
    }
    #[test]
    fn independent_forms_and_device_limits() {
        let mut s = native::compile::native_spec_plain(Stage::Compute);
        let before = s.to_words();
        form(&mut s, "default").unwrap();
        assert_eq!(s.to_words(), before);
        form(&mut s, "votes+noguards+wavesg").unwrap();
        assert!(s.per_lane && s.lane_votes && !s.lane_guards);
        assert!(device_check(false, true, &s).is_err());
        assert!(device_check(true, true, &s).is_ok());
        assert!(form(&mut s, "unknown").is_err());
    }
}
