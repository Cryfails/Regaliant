//! `native-gpu <command>`: the native GPU layer's checks (N1).
//!
//! - `compile-time [--every N] [--kind cs] [<game folder>]`: makes the
//!   compute pipelines of every Nth distinct compute program of the game's
//!   shader library (native modules, `native::compile`) on one thread, with
//!   the NVIDIA driver's disk cache off, and reports the driver's times:
//!   the preparation's cost per program. Written to local-data/native/.
//! - `exec-check [--every N] [--max N] [<game folder>]`: runs every Nth
//!   distinct compute program that binds buffers only, one workgroup on
//!   synthetic memory (`native::check`), on the GPU through its native module
//!   and the record writer, and in the reference interpreter; compares the
//!   memory after both. Written to local-data/native/exec-check.txt.
//! - `exec-test [--every N] [--max N] [--hash <h,...>] [<game folder>]`: the
//!   executor's GPU side (`native::exec`) on the same synthetic memory: each
//!   program dispatched through the executor's mirror and record ring,
//!   directly and indirectly, against the interpreter.
//! - `mirror-test`: N1's sparse mirror, written and read back at scattered
//!   pages.
//! - `image-test`: the executor's images: several formats, levels, layers
//!   and a 3D image written level by level and read back.

use native::shaderlib;
use std::collections::HashSet;

fn main() {
    // (Before the driver loads: its pipeline cache on disk would hide compiles.)
    unsafe { std::env::set_var("__GL_SHADER_DISK_CACHE", "0") };
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_default();
    let cwd = std::env::current_dir().expect("current directory");
    match cmd.as_str() {
        "compile-time" => compile_time(args.collect(), &cwd),
        "exec-check" => native::check::exec_check(args.collect(), &cwd),
        "exec-test" => native::check::exec_test(args.collect(), &cwd),
        "image-test" => native::check::image_test(),
        "emu-check" => native::check::emu_check(args.collect(), &cwd),
        "gfx-compile-time" => gfx_compile_time(args.collect(), &cwd),
        "mirror-test" => mirror_test(),
        _ => {
            eprintln!("native-gpu compile-time [--every N] [<game folder>]");
            std::process::exit(2);
        }
    }
}

/// `gfx-compile-time [--every N]`: the graphics pipelines of every Nth
/// (vertex, pixel) pair of the materials' bundles (their passes), made from
/// native modules on one thread, the driver's disk cache off; colour formats
/// from the pixel program's exports, a 32-bit depth target.
fn gfx_compile_time(args: Vec<String>, cwd: &std::path::Path) {
    let mut every = 100usize;
    let mut root = None;
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--every" => every = it.next().and_then(|v| v.parse().ok()).unwrap_or(100).max(1),
            _ => root = Some(std::path::PathBuf::from(a)),
        }
    }
    let Some(root) = root.or_else(|| native::game_dir_from(cwd)) else {
        eprintln!("no game folder");
        std::process::exit(2);
    };
    let gpu = match native::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("native-gpu: {e}");
            std::process::exit(1);
        }
    };
    println!("device: {}", gpu.name);
    let (bundles, _) = shaderlib::read_game(&root);
    let mut pairs = Vec::new();
    for b in bundles.iter().filter(|b| b.origin == shaderlib::Origin::Material) {
        for w in b.programs.windows(2) {
            let (Some(a), Some(c)) = (shaderlib::Object::parse(&w[0].object), shaderlib::Object::parse(&w[1].object)) else { continue };
            if a.kind() == shaderlib::Kind::Ngg && c.kind() == shaderlib::Kind::Pixel {
                pairs.push((&w[0], &w[1]));
            }
        }
    }
    let mut rows = Vec::new();
    let mut fails = std::collections::BTreeMap::<String, u32>::new();
    for (n, &(v, p)) in pairs.iter().enumerate() {
        if n % every != 0 {
            continue;
        }
        let (Ok(vp), Ok(pp)) = (native::compile::prepare(v), native::compile::prepare(p)) else {
            *fails.entry("prepare".into()).or_insert(0) += 1;
            continue;
        };
        let (Ok((vo, _)), Ok((po, _))) = (native::compile::compile(&vp), native::compile::compile(&pp)) else {
            *fails.entry("compile".into()).or_insert(0) += 1;
            continue;
        };
        let mut bindings = vo.bindings.clone();
        bindings.extend(po.bindings.iter().cloned());
        let (set0, layout) = match gpu.module_layout(&bindings) {
            Ok(x) => x,
            Err(e) => {
                *fails.entry(e).or_insert(0) += 1;
                continue;
            }
        };
        let colors: Vec<ash::vk::Format> = pp.spec.mrt.iter().enumerate().filter(|(m, _)| po.mrt_mask & (1 << m) != 0).map(|(_, s)| native::gpu::Gpu::export_format(s.export_format, s.class).unwrap_or(ash::vk::Format::R16G16B16A16_SFLOAT)).collect();
        match gpu.graphics_pipeline(&vo.spirv, &po.spirv, layout, &colors, Some(ash::vk::Format::D32_SFLOAT)) {
            Ok((pipe, dt)) => {
                rows.push((vp.insts.len() + pp.insts.len(), vo.spirv.len() + po.spirv.len(), dt.as_secs_f64(), colors.len()));
                unsafe { gpu.device.destroy_pipeline(pipe, None) };
            }
            Err(e) => *fails.entry(e).or_insert(0) += 1,
        }
        unsafe {
            gpu.device.destroy_pipeline_layout(layout, None);
            gpu.device.destroy_descriptor_set_layout(set0, None);
        }
    }
    let mut t: Vec<f64> = rows.iter().map(|r| r.2).collect();
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |f: f64| t.get(((t.len() as f64 - 1.0) * f).round() as usize).copied().unwrap_or(0.0);
    let total: f64 = t.iter().sum();
    let words: f64 = rows.iter().map(|r| r.1 as f64).sum();
    let mean = total / rows.len().max(1) as f64;
    let summary = format!(
        "native graphics pipelines on {}: {} of {} material (vertex, pixel) pairs (every {every}th), compile p50 {:.3} s, p90 {:.3} s, max {:.3} s, mean {:.3} s ({:.3} s per 10k words); all {} at the mean: {:.0} s on one thread; not made: {}",
        gpu.name,
        rows.len(),
        pairs.len(),
        q(0.5),
        q(0.9),
        q(1.0),
        mean,
        total / (words / 10_000.0).max(1e-9),
        pairs.len(),
        mean * pairs.len() as f64,
        if fails.is_empty() { "none".to_string() } else { fails.iter().map(|(k, v)| format!("{k} {v}")).collect::<Vec<_>>().join(", ") }
    );
    println!("{summary}");
    let out = cwd.join("local-data").join("native");
    if std::fs::create_dir_all(&out).is_ok() {
        let lines: Vec<String> = rows.iter().map(|r| format!("{} {} {:.4} {}", r.0, r.1, r.2, r.3)).collect();
        let _ = std::fs::write(out.join("gfx-compile-time.txt"), format!("{summary}\n{}\n", lines.join("\n")));
    }
}

/// `mirror-test`: a mirror over the GPU span (32 GiB of guest addresses
/// from 0x10_0000_0000), three scattered 64 KiB patterns uploaded, read back
/// and compared; the pages and memory it took.
fn mirror_test() {
    let gpu = match native::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("native-gpu: {e}");
            std::process::exit(1);
        }
    };
    let mut m = match gpu.mirror(0x10_0000_0000, 32 << 30) {
        Ok(m) => m,
        Err(e) => {
            println!("mirror: {e}");
            std::process::exit(1);
        }
    };
    println!("mirror on {}: {} GiB, sparse pages of {} KiB, at device address {:#x}", gpu.name, m.size >> 30, m.page >> 10, m.address);
    let mut ok = true;
    for (k, &at) in [0x10_0000_1000u64, 0x14_2600_0000, 0x17_FFFF_0000].iter().enumerate() {
        let bytes: Vec<u8> = (0..65536u32).map(|i| (i.wrapping_mul(2654435761).wrapping_add(k as u32 * 77) >> 13) as u8).collect();
        if let Err(e) = m.upload(&gpu, at, &bytes) {
            println!("upload at {at:#x}: {e}");
            ok = false;
            continue;
        }
        let mut back = vec![0u8; bytes.len()];
        match m.read(&gpu, at, &mut back) {
            Ok(()) if back == bytes => println!("{at:#x}: 64 KiB written and read back equal"),
            Ok(()) => {
                println!("{at:#x}: read back differs");
                ok = false;
            }
            Err(e) => {
                println!("read at {at:#x}: {e}");
                ok = false;
            }
        }
    }
    println!("pages bound: {} ({} KiB of device memory blocks)", m.pages, (m.pages * m.page) >> 10);
    m.free(&gpu);
    println!("mirror test: {}", if ok { "passed" } else { "FAILED" });
}

fn compile_time(args: Vec<String>, cwd: &std::path::Path) {
    let mut every = 150usize;
    let mut root = None;
    let mut it = args.into_iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--every" => every = it.next().and_then(|v| v.parse().ok()).unwrap_or(150).max(1),
            _ => root = Some(std::path::PathBuf::from(a)),
        }
    }
    let Some(root) = root.or_else(|| native::game_dir_from(cwd)) else {
        eprintln!("no game folder");
        std::process::exit(2);
    };
    let gpu = match native::gpu::Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("native-gpu: {e}");
            std::process::exit(1);
        }
    };
    println!("device: {} (subgroups of {})", gpu.name, gpu.subgroup_size);
    let (bundles, _) = shaderlib::read_game(&root);
    let mut seen = HashSet::new();
    let mut progs = Vec::new();
    for b in &bundles {
        for p in &b.programs {
            let Some(o) = shaderlib::Object::parse(&p.object) else { continue };
            if o.kind() != shaderlib::Kind::Compute {
                continue;
            }
            let start = o.program_offset().unwrap_or(0) as usize / 4;
            let code = p.code.get(start..).unwrap_or(&[]);
            let end = rdna::decode_program(code).ok().and_then(|v| v.last().map(|l| (l.pc / 4 + l.len as u32) as usize)).unwrap_or(code.len()).min(code.len());
            if seen.insert(shaderlib::hash_words(&code[..end])) {
                progs.push((b.origin.name(), p));
            }
        }
    }
    let mut rows = Vec::new();
    for (n, &(origin, p)) in progs.iter().enumerate() {
        if n % every != 0 {
            continue;
        }
        let pp = match native::compile::prepare(p) {
            Ok(x) => x,
            Err(e) => {
                println!("prepare: {e}");
                continue;
            }
        };
        let (out, _) = match native::compile::compile(&pp) {
            Ok(x) => x,
            Err(e) => {
                println!("compile: {e}");
                continue;
            }
        };
        let (set0, layout) = match gpu.module_layout(&out.bindings) {
            Ok(x) => x,
            Err(e) => {
                println!("layout: {e}");
                continue;
            }
        };
        match gpu.compute_pipeline(&out.spirv, layout) {
            Ok((pipe, dt)) => {
                rows.push((origin, pp.insts.len(), out.spirv.len(), dt.as_secs_f64()));
                println!("{origin} cs: {} instructions, {} words: {:.3} s", pp.insts.len(), out.spirv.len(), dt.as_secs_f64());
                unsafe { gpu.device.destroy_pipeline(pipe, None) };
            }
            Err(e) => println!("{origin} cs: {} words: {e}", out.spirv.len()),
        }
        unsafe {
            gpu.device.destroy_pipeline_layout(layout, None);
            gpu.device.destroy_descriptor_set_layout(set0, None);
        }
    }
    let mut t: Vec<f64> = rows.iter().map(|r| r.3).collect();
    t.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q = |f: f64| t.get(((t.len() as f64 - 1.0) * f).round() as usize).copied().unwrap_or(0.0);
    let total: f64 = t.iter().sum();
    let words: f64 = rows.iter().map(|r| r.2 as f64).sum();
    let summary = format!(
        "native compute pipelines on {}: {} of {} distinct programs (every {every}th), compile p50 {:.3} s, p90 {:.3} s, max {:.3} s, mean {:.3} s ({:.3} s per 10k words); all {} at the mean: {:.0} s on one thread",
        gpu.name,
        rows.len(),
        progs.len(),
        q(0.5),
        q(0.9),
        q(1.0),
        total / rows.len().max(1) as f64,
        total / (words / 10_000.0).max(1e-9),
        progs.len(),
        total / rows.len().max(1) as f64 * progs.len() as f64
    );
    println!("{summary}");
    let out = cwd.join("local-data").join("native");
    if std::fs::create_dir_all(&out).is_ok() {
        let lines: Vec<String> = rows.iter().map(|r| format!("{} {} {} {:.4}", r.0, r.1, r.2, r.3)).collect();
        let _ = std::fs::write(out.join("compile-time.txt"), format!("{summary}\n{}\n", lines.join("\n")));
    }
}
