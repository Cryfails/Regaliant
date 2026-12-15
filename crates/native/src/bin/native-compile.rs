//! `native-compile [--threads N] [--write <dir>] [--only <kind>] [<game folder>]`:
//! translates every distinct program of the game's shader library for the
//! native binding model (N3 v0) and validates each module with the Khronos
//! validator (Vulkan 1.2). The summary is printed and written with the
//! failures to local-data/native/ (the game's facts stay in local-data);
//! `--write` also keeps the modules there. `--dyn`: the dynamic forms (`Spec::dyn_classes`) of
//! the programs with images they never sample, the others counted as not compiled.
//! `--device`: the modules written as this process's device takes them (`gpu::device_code`: maximal
//! reconvergence and the NaN rules where decided; `DS_NATIVE_PORTABLE=1` decides as on AMD's and
//! Intel's cards), each compute module's store key beside it in `keys.txt` (`c<key> <file>`, as
//! `exec::build_compute` keys it), `--nest` and `--depth` as `--inspect`'s (the runtime's forms).
//! `--wavesg`: every program with the wave as one subgroup asked for (`Spec::wave_sg`, the
//! runtime's default where every compute subgroup of the device is 32 wide); `--lean`: the lean
//! loads (`Spec::lean_loads`, the runtime's default); `--groups`: scalar loads in groups
//! (`Spec::smem_groups`, the runtime's default).
//! `--inspect <hash> [--dis] [--lines]`: one program's translation (with `--dis` its instructions
//! too, with `--lines` its module's operations after `OpLine`s naming their instruction, with
//! `--nest` its blocks nested by dominators as the runtime translates them, `Spec::dom_nest`,
//! with `--depth` its compared images bound to depth views as the runtime's variant there;
//! `--noguards`, `--smemwide`, `--lean`, `--groups`, `--nogroups`, `--perlane`, `--votes` and
//! `--counts` as `native-gpu pipe-stats`' forms of those names; the runtime's form on a device
//! with 32-wide subgroups: `--wavesg --nest --depth --lean --groups`, with `--perlane` or
//! `--votes` for a program the run's log names "translated per lane", as main's list has the
//! tiled lighting passes; `--spec <file>` the spec a counting run wrote,
//! `count-spec-<hash>-r<region>.txt`, in place of those (`--nogroups` on top of it); the module
//! validated).

use native::shaderlib;
use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

#[derive(Default)]
struct Tally {
    ok: BTreeMap<(String, String), u32>,
    words: BTreeMap<(String, String), u64>,
    translate_err: BTreeMap<String, u32>,
    invalid: BTreeMap<String, u32>,
    unsupported: BTreeMap<String, u32>,
    failures: Vec<String>,
    handles: u64,
    max_words: (usize, u64),
    /// `--device`: the compute modules' store keys (`c<key> <file>`).
    keys: Vec<String>,
}

/// A compute module's store key as `exec::build_compute` makes it: `c1`, the code the driver is
/// given, set 0's bindings (number, descriptor type), the push constants' size; None for a module
/// with a binding that path refuses.
fn compute_key(code: &[u32], bindings: &[rdna::translate::Binding]) -> Option<u64> {
    use rdna::translate::BindingKind as K;
    let mut k = native::store::Key::new(b"c1");
    k.words(code);
    for b in bindings {
        let ty = match b.kind {
            K::SgprUniform => 6u64,
            K::SgprData | K::Buffer(_) | K::Gds | K::Debug | K::Watchdog | K::LodStats | K::Marks => 7,
            K::Address(_) => continue,
            _ => return None,
        };
        k.u64(b.binding as u64);
        k.u64(ty);
    }
    k.u64(native::gpu::PUSH_BYTES as u64);
    Some(k.get())
}

/// A program's hash over its decoded words (from its start to its last
/// instruction: the survey's names).
fn program_hash(o: &shaderlib::Object, p: &shaderlib::Program) -> u64 {
    let start = o.program_offset().unwrap_or(0) as usize / 4;
    let code = p.code.get(start..).unwrap_or(&[]);
    let end = rdna::decode_program(code).ok().and_then(|v| v.last().map(|l| (l.pc / 4 + l.len as u32) as usize)).unwrap_or(code.len()).min(code.len());
    shaderlib::hash_words(&code[..end])
}

fn main() {
    use spirv_tools::val::Validator;
    let cwd = std::env::current_dir().expect("current directory");
    let mut args = std::env::args().skip(1);
    let (mut threads, mut write, mut only, mut root) = (6usize, None::<std::path::PathBuf>, None::<String>, None::<std::path::PathBuf>);
    let mut dynamic = false;
    // (`--wavesg`: every program translated with the wave as one subgroup, `Spec::wave_sg`.)
    let mut wavesg = false;
    // (`--lean`: the lean loads, `Spec::lean_loads`, as the runtime has them by default.)
    let mut lean = false;
    // (`--device`: the modules as the device takes them, their compute keys in `keys.txt`.)
    let mut device = false;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--threads" => threads = args.next().and_then(|v| v.parse().ok()).unwrap_or(6).max(1),
            "--write" => write = args.next().map(std::path::PathBuf::from),
            "--only" => only = args.next(),
            "--dyn" => dynamic = true,
            "--wavesg" => wavesg = true,
            // (`--inspect` with `--dis`: the program's instructions too; with `--nest`, read below.)
            "--lean" => lean = true,
            "--device" => device = true,
            "--dis" | "--nest" | "--depth" | "--noguards" | "--smemwide" | "--perlane" | "--votes" | "--counts" | "--groups" | "--nogroups" | "--exe" => {}
            // (`--spec <file>`: read below.)
            "--spec" => {
                args.next();
            }
            // (`--inspect` with `--lines`: the module's operations after `OpLine`s naming their
            // instruction, `rdna::translate::DEBUG_LINES`.)
            "--lines" => rdna::translate::DEBUG_LINES.store(true, std::sync::atomic::Ordering::Relaxed),
            // (Read below, with its hash.)
            "--inspect" | "--probe" | "--find" => {
                args.next();
            }
            _ => root = Some(std::path::PathBuf::from(a)),
        }
    }
    let Some(root) = root.or_else(|| native::game_dir_from(&cwd)) else {
        eprintln!("native-compile: no game folder given and no local-data/game.txt found");
        std::process::exit(2);
    };
    let t0 = std::time::Instant::now();
    let (mut bundles, bad) = shaderlib::read_game(&root);
    // `--exe`: the executable's own shaders too (decrypted/eboot.bin), as the executable's own
    // (`Spec::dyn_sampled`: their dynamic forms type sampled images by their views too).
    if std::env::args().any(|a| a == "--exe") {
        match shaderlib::read_executable(&root) {
            Ok(b) => bundles.push(b),
            Err(e) => eprintln!("native-compile: the executable's shaders not read: {e}"),
        }
    }
    // `--inspect <hash>`: one program's translation: the lane model, the
    // translator's warnings, the plan's resources and loads.
    // `--find <text>`: the hash and kind of every program whose bundle's path holds the text.
    if let Some(t) = std::env::args().skip_while(|a| a != "--find").nth(1) {
        for b in &bundles {
            if !b.path.contains(t.as_str()) {
                continue;
            }
            for p in &b.programs {
                if let Some(o) = shaderlib::Object::parse(&p.object) {
                    println!("{:016x} {} {}", program_hash(&o, p), o.kind().name(), b.path);
                }
            }
        }
        return;
    }
    if let Some(h) = std::env::args().skip_while(|a| a != "--inspect").nth(1).and_then(|h| u64::from_str_radix(&h, 16).ok()) {
        for b in &bundles {
            for p in &b.programs {
                let Some(o) = shaderlib::Object::parse(&p.object) else { continue };
                if program_hash(&o, p) != h {
                    continue;
                }
                let mut pp = match native::compile::prepare(p) {
                    Ok(x) => x,
                    Err(e) => {
                        println!("prepare: {e}");
                        return;
                    }
                };
                pp.spec.wave_sg |= wavesg;
                // (`--nest`: each block nested in its dominator's guarded region, as the runtime's
                // programs have it by default, `Spec::dom_nest`.)
                pp.spec.dom_nest |= std::env::args().any(|a| a == "--nest");
                // (`--depth`: its compared images bound to depth views, the runtime's variant
                // where they are, `native::compile::compare_on_depth`.)
                if std::env::args().any(|a| a == "--depth") {
                    native::compile::compare_on_depth(&mut pp);
                }
                // (`--noguards`: writes selected on the lane's EXEC bit, `Spec::lane_guards` off;
                // `--smemwide`: scalar buffer loads read whole, `Spec::smem_wide`.)
                if std::env::args().any(|a| a == "--noguards") {
                    pp.spec.lane_guards = false;
                }
                if std::env::args().any(|a| a == "--smemwide") {
                    pp.spec.smem_wide = true;
                }
                // (`--lean`: the lean loads, `Spec::lean_loads`, as the runtime sets them.)
                pp.spec.lean_loads = lean;
                // (`--perlane` / `--votes`: translated per lane, `Spec::per_lane` (with
                // `Spec::lane_votes`), as main's list has the runtime translate some programs.)
                let votes = std::env::args().any(|a| a == "--votes");
                if votes || std::env::args().any(|a| a == "--perlane") {
                    pp.spec.per_lane = true;
                    pp.spec.lane_votes = votes;
                }
                // (`--spec <file>`: the spec a counting run wrote, `count-spec-<hash>-<n>.txt`, in
                // place of the forms above: the runtime's module, its blocks in its order.)
                if let Some(f) = std::env::args().skip_while(|a| a != "--spec").nth(1) {
                    match std::fs::read_to_string(&f).ok().and_then(|t| rdna::translate::Spec::from_words(t.trim())) {
                        Some(s) => pp.spec = s,
                        None => {
                            println!("no spec read from {f}");
                            return;
                        }
                    }
                }
                // (`--counts`: the blocks' executions counted, `Spec::exec_counts`, as the runtime's
                // `DS_NATIVE_COUNT_PROGS` has them.)
                pp.spec.exec_counts = std::env::args().any(|a| a == "--counts");
                // (`--groups` / `--nogroups`: scalar loads in groups, `Spec::smem_groups`, on / off.)
                if std::env::args().any(|a| a == "--groups") {
                    pp.spec.smem_groups = true;
                }
                if std::env::args().any(|a| a == "--nogroups") {
                    pp.spec.smem_groups = false;
                }
                // (`--probe <pc>:<register>[:s]`: the translator's probe, as the executor's
                // `DS_NATIVE_EXEC_PROBE` gives it.)
                if let Some(pr) = std::env::args().skip_while(|a| a != "--probe").nth(1) {
                    let f: Vec<&str> = pr.split(':').collect();
                    if let (Some(pc), Some(reg)) = (f.first().and_then(|x| u32::from_str_radix(x.trim_start_matches("0x"), 16).ok()), f.get(1).and_then(|x| x.parse::<u32>().ok())) {
                        let reg = if f.get(2) == Some(&"s") { reg | rdna::translate::PROBE_SGPR } else { reg };
                        pp.spec.probe = Some((pc, reg));
                        println!("probe: {pc:#x} register {reg:#x}");
                    }
                }
                println!("{} ({}): {} instructions, wave64 {}, user {}, local {:?}, rsrc2 {:#x}", b.path, o.kind().name(), pp.insts.len(), pp.spec.wave64, pp.spec.user_sgprs, pp.spec.cs_local_size, pp.spec.cs_rsrc2);
                println!("resources: {:?}", pp.plan.resources.iter().map(|r| (r.kind, r.written, r.atomic)).collect::<Vec<_>>());
                println!("loads: {:?}", pp.plan.loads);
                println!("data-only loads: {:?}", pp.plan.load_data.iter().enumerate().filter(|e| *e.1).map(|e| e.0).collect::<Vec<_>>());
                println!("resources' descriptor provenance: {:?}", pp.plan.resources.iter().map(|r| r.dwords.first().cloned()).collect::<Vec<_>>());
                println!("table loads: {:?}", pp.plan.table_loads.keys().collect::<Vec<_>>());
                if std::env::args().any(|a| a == "--dis") {
                    for i in &pp.insts {
                        println!("{:#07x}: {}", i.pc, rdna::disasm(i));
                    }
                }
                match native::compile::compile(&pp) {
                    Ok((out, lay)) => {
                        println!("translated: {} words, lockstep {}, wave masks {}, subgroup waves {}, the wave as one subgroup {}, subgroup appends {}, masked skips {}, handles {}", out.spirv.len(), out.lockstep, out.wave_masks, out.sg_waves, out.wave_sg, out.sg_appends, out.masked_skips, lay.handles.len());
                        match spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_2)).validate(&out.spirv, None) {
                            Ok(()) => println!("validated"),
                            Err(e) => println!("validation: {e}"),
                        }
                        for w in &out.warnings {
                            println!("warning: {w}");
                        }
                        println!("handles: {}", lay.handles.iter().map(|h| format!("{}:{:?}", h.resource, h.kind)).collect::<Vec<_>>().join(", "));
                        println!("dynamic images: {:#x}", rdna::translate::native::dynamic_images(&pp.insts, &pp.plan, &lay, pp.spec.dyn_sampled));
                        // (The module's words to local-data/native/<hash>.spv, for `rdnadis --spvdis`;
                        // the game's data stays in local-data.)
                        let path = cwd.join("local-data").join("native").join(format!("{h:016x}.spv"));
                        let bytes: Vec<u8> = out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                        if std::fs::write(&path, bytes).is_ok() {
                            println!("module: {}", path.display());
                        }
                    }
                    Err(e) => println!("translate: {e}"),
                }
                return;
            }
        }
        println!("no program {h:016x}");
        return;
    }
    if !bad.is_empty() {
        eprintln!("{} files did not read", bad.len());
    }
    // Distinct programs by code and kind, in library order.
    let mut seen = HashSet::new();
    let mut progs: Vec<(&'static str, &shaderlib::Program)> = Vec::new();
    for b in &bundles {
        for p in &b.programs {
            let Some(o) = shaderlib::Object::parse(&p.object) else { continue };
            let k = o.kind();
            if only.as_deref().is_some_and(|w| w != k.name()) {
                continue;
            }
            let h = program_hash(&o, p);
            if seen.insert((h, k)) {
                progs.push((b.origin.name(), p));
            }
        }
    }
    if let Some(w) = &write {
        let _ = std::fs::create_dir_all(w);
    }
    let next = AtomicUsize::new(0);
    let tally = Mutex::new(Tally::default());
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                let val = spirv_tools::val::create(Some(spirv_tools::TargetEnv::Vulkan_1_2));
                loop {
                    let n = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(origin, p)) = progs.get(n) else { break };
                    let o = shaderlib::Object::parse(&p.object).unwrap();
                    let h = program_hash(&o, p);
                    let kind = o.kind().name();
                    let key = (origin.to_string(), kind.clone());
                    let exe_own = origin == shaderlib::Origin::Executable.name();
                    let res = native::compile::prepare(p).and_then(|mut pp| {
                        pp.spec.dyn_sampled = exe_own;
                        pp.spec.wave_sg |= wavesg;
                        pp.spec.lean_loads = lean;
                        pp.spec.smem_groups = std::env::args().any(|a| a == "--groups");
                        // (`--perlane` in a survey: every compute program translated per lane, to
                        // validate that form's code on all of them, not only main's list.)
                        if std::env::args().any(|a| a == "--perlane") && pp.kind == shaderlib::Kind::Compute {
                            pp.spec.per_lane = true;
                        }
                        pp.spec.dom_nest |= std::env::args().any(|a| a == "--nest");
                        if std::env::args().any(|a| a == "--depth") {
                            native::compile::compare_on_depth(&mut pp);
                        }
                        if dynamic {
                            let lay = rdna::translate::native::layout(&pp.insts, &pp.plan, &pp.spec)?;
                            if rdna::translate::native::dynamic_images(&pp.insts, &pp.plan, &lay, pp.spec.dyn_sampled) == 0 {
                                return Err("not part of the native dynamic forms (no image it never samples)".into());
                            }
                            pp.spec.dyn_classes = true;
                        }
                        native::compile::compile(&pp)
                    });
                    match res {
                        Err(e) => {
                            let short: String = e.chars().take(70).collect();
                            let mut t = tally.lock().unwrap();
                            if e.contains("not compiled natively") || e.contains("not part of the native") {
                                *t.unsupported.entry(short).or_insert(0) += 1;
                            } else {
                                *t.translate_err.entry(short).or_insert(0) += 1;
                            }
                            t.failures.push(format!("{h:016x} {origin} {kind} translate: {e}"));
                        }
                        Ok((out, lay)) => {
                            let v = val.validate(&out.spirv, None);
                            let mut t = tally.lock().unwrap();
                            match v {
                                Ok(()) => {
                                    *t.ok.entry(key.clone()).or_insert(0) += 1;
                                    *t.words.entry(key).or_insert(0) += out.spirv.len() as u64;
                                    t.handles += lay.handles.len() as u64;
                                    if out.spirv.len() > t.max_words.0 {
                                        t.max_words = (out.spirv.len(), h);
                                    }
                                    if let Some(w) = &write {
                                        let code = if device { native::gpu::device_code(&out.spirv) } else { std::borrow::Cow::Borrowed(&out.spirv[..]) };
                                        let bytes: Vec<u8> = code.iter().flat_map(|x| x.to_le_bytes()).collect();
                                        let file = format!("{h:016x}-{kind}.spv");
                                        let _ = std::fs::write(w.join(&file), bytes);
                                        if device {
                                            if let Some(k) = compute_key(&code, &out.bindings) {
                                                t.keys.push(format!("c{k:016x} {file}"));
                                            }
                                        }
                                    }
                                }
                                Err(e) => {
                                    let msg = e.to_string();
                                    let first: String = msg.lines().next().unwrap_or("").chars().take(90).collect();
                                    *t.invalid.entry(first).or_insert(0) += 1;
                                    t.failures.push(format!("{h:016x} {origin} {kind} invalid: {}", msg.lines().take(3).collect::<Vec<_>>().join(" | ")));
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    let t = tally.into_inner().unwrap();
    use std::fmt::Write;
    let mut r = String::new();
    let total_ok: u32 = t.ok.values().sum();
    let _ = writeln!(
        r,
        "native compile (N3 v0): {} distinct programs, {total_ok} valid modules, {} translation errors, {} invalid, {} not compiled natively yet ({:.1} s on {threads} threads)",
        progs.len(),
        t.translate_err.values().sum::<u32>(),
        t.invalid.values().sum::<u32>(),
        t.unsupported.values().sum::<u32>(),
        t0.elapsed().as_secs_f64()
    );
    for (k, n) in &t.ok {
        let _ = writeln!(r, "  valid {} {}: {n} modules, {:.0} words on average", k.0, k.1, *t.words.get(k).unwrap_or(&0) as f64 / *n as f64);
    }
    let _ = writeln!(r, "  handles laid out: {}; largest module {} words ({:016x})", t.handles, t.max_words.0, t.max_words.1);
    let mut list = |title: &str, m: &BTreeMap<String, u32>| {
        let mut v: Vec<(&String, &u32)> = m.iter().collect();
        v.sort_by(|a, b| b.1.cmp(a.1));
        if !v.is_empty() {
            let _ = writeln!(r, "  {title}:");
            for (k, n) in v.iter().take(12) {
                let _ = writeln!(r, "    {n}x {k}");
            }
        }
    };
    list("translation errors", &t.translate_err);
    list("validation errors", &t.invalid);
    list("not compiled natively yet", &t.unsupported);
    print!("{r}");
    let out = cwd.join("local-data").join("native");
    if std::fs::create_dir_all(&out).is_ok() {
        let _ = std::fs::write(out.join("compile.txt"), &r);
        let _ = std::fs::write(out.join("compile-failures.txt"), t.failures.join("\n"));
        if let (true, Some(w)) = (device, &write) {
            let _ = std::fs::write(w.join("keys.txt"), t.keys.join("\n"));
        }
    }
}
