//! `native-survey [<game folder>]`: reads the game's shader library whole
//! and surveys every program's binding interface (docs/NATIVE.md, order
//! step 1). The summary is printed and written with one line per program
//! to local-data/native/ (the programs' facts are the game's: they stay in
//! local-data). The game folder defaults to local-data/game.txt's.

fn main() {
    let cwd = std::env::current_dir().expect("current directory");
    let root = match std::env::args().nth(1) {
        Some(p) => std::path::PathBuf::from(p),
        None => match native::game_dir_from(&cwd) {
            Some(p) => p,
            None => {
                eprintln!("native-survey: no game folder given and no local-data/game.txt found");
                std::process::exit(2);
            }
        },
    };
    let t0 = std::time::Instant::now();
    let (bundles, bad) = native::shaderlib::read_game(&root);
    // `native-survey <game> --list <text>`: the hash, kind and size of every program whose
    // bundle's path holds the text (the game's data stays in the terminal and local-data).
    if let Some(pat) = std::env::args().skip_while(|a| a != "--list").nth(1) {
        let pat = pat.to_lowercase();
        for b in &bundles {
            if !b.path.to_lowercase().contains(&pat) {
                continue;
            }
            for p in &b.programs {
                let Some(o) = native::shaderlib::Object::parse(&p.object) else { continue };
                let start = o.program_offset().unwrap_or(0) as usize / 4;
                let code = p.code.get(start..).unwrap_or(&[]);
                let end = rdna::decode_program(code).ok().and_then(|v| v.last().map(|l| (l.pc / 4 + l.len as u32) as usize)).unwrap_or(code.len()).min(code.len());
                println!("{:016x} {} {} words {}", native::shaderlib::hash_words(&code[..end]), o.kind().name(), end, b.path);
            }
        }
        return;
    }
    // `native-survey <game> --dump <hash>`: one program's words to
    // local-data/native/<hash>.bin (for rdnadis; the game's data stays in local-data).
    if let Some(h) = std::env::args().skip_while(|a| a != "--dump").nth(1).and_then(|h| u64::from_str_radix(&h, 16).ok()) {
        for b in &bundles {
            for p in &b.programs {
                let Some(o) = native::shaderlib::Object::parse(&p.object) else { continue };
                let start = o.program_offset().unwrap_or(0) as usize / 4;
                let code = p.code.get(start..).unwrap_or(&[]);
                let end = rdna::decode_program(code).ok().and_then(|v| v.last().map(|l| (l.pc / 4 + l.len as u32) as usize)).unwrap_or(code.len()).min(code.len());
                if native::shaderlib::hash_words(&code[..end]) == h {
                    let out = cwd.join("local-data").join("native").join(format!("{h:016x}.bin"));
                    let bytes: Vec<u8> = code[..end].iter().flat_map(|w| w.to_le_bytes()).collect();
                    let _ = std::fs::create_dir_all(out.parent().unwrap());
                    std::fs::write(&out, bytes).expect("write");
                    println!("{} ({}, {} words, rsrc1 {:#x?}): {}", b.path, o.kind().name(), end, o.sh(0x212), out.display());
                    return;
                }
            }
        }
        println!("no program {h:016x}");
        return;
    }
    // `native-survey <game> --r128`: the image instructions with the R128 bit (bit 15 of their
    // first word: a four-word T#) by dimension, and the first programs with them (the rainbow
    // fault's odd T#s, NATIVE-FINDINGS.md 2026-12-06).
    // `native-survey <game> --guards`: the programs with images read only under a flag of their
    // data (`native::guards`), and of those guards the ones the record keeps (the word behind the
    // T#'s own pointer); the first 24 programs listed (with `--all` every one).
    if std::env::args().any(|a| a == "--guards") {
        use rdna::analysis::{Prov, ResKind};
        let all = std::env::args().any(|a| a == "--all");
        let mut seen = std::collections::HashSet::new();
        let (mut progs, mut with_images, mut res_all, mut with, mut res, mut kept) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        let mut shown = 0;
        for b in &bundles {
            for p in &b.programs {
                let Some(o) = native::shaderlib::Object::parse(&p.object) else { continue };
                let start = o.program_offset().unwrap_or(0) as usize / 4;
                let code = p.code.get(start..).unwrap_or(&[]);
                let Ok(insts) = rdna::decode_program(code) else { continue };
                let end = insts.last().map(|l| (l.pc / 4 + l.len as u32) as usize).unwrap_or(0).min(code.len());
                let h = native::shaderlib::hash_words(&code[..end]);
                if !seen.insert((h, o.kind().name())) {
                    continue;
                }
                progs += 1;
                let plan = rdna::analysis::analyze(&insts, o.user_sgprs(), o.kind().user_base());
                let imgs = plan.resources.iter().filter(|r| r.kind == ResKind::Image).count() as u64;
                if imgs == 0 {
                    continue;
                }
                with_images += 1;
                res_all += imgs;
                let gs = native::guards::image_guards(&insts, &plan);
                let mut lines = Vec::new();
                for (ri, g) in gs.iter().enumerate().filter(|(_, g)| !g.is_empty()) {
                    res += 1;
                    let r = &plan.resources[ri];
                    let keep = |g: &native::guards::Guard| plan.blocks.get(ri).copied().unwrap_or(false) && matches!(r.dwords.first(), Some(Prov::Mem(q, _)) if *q == plan.loads[g.load as usize].ptr);
                    if g.iter().any(keep) {
                        kept += 1;
                    }
                    let t = match r.dwords.first() {
                        Some(Prov::Mem(_, off)) => format!("+{off:#x}"),
                        d => format!("{d:?}"),
                    };
                    lines.push(format!("resource {ri} (T# at {t}) under {}", g.iter().map(|g| format!("(word at +{:#x} & {:#x}) {} {:#x}{}", plan.loads[g.load as usize].offset + 4 * g.dword, g.mask, if g.eq { "==" } else { "!=" }, g.value, if keep(g) { "" } else { " (not kept: another pointer)" })).collect::<Vec<_>>().join(" and ")));
                }
                if !lines.is_empty() {
                    with += 1;
                    if all || shown < 24 {
                        shown += 1;
                        println!("{h:016x} {}: {}", o.kind().name(), lines.join("; "));
                    }
                }
            }
        }
        println!("{progs} programs, {with_images} with images ({res_all} image resources); {with} with images read only under a flag ({res} resources, {kept} of them with a guard the record keeps)");
        return;
    }
    if std::env::args().any(|a| a == "--r128") {
        let mut seen = std::collections::HashSet::new();
        let (mut progs, mut with, mut all, mut r128) = (0u64, 0u64, 0u64, 0u64);
        let (mut by_dim, mut by_dim_all) = ([0u64; 8], [0u64; 8]);
        let mut shown = 0;
        for b in &bundles {
            for p in &b.programs {
                let Some(o) = native::shaderlib::Object::parse(&p.object) else { continue };
                let start = o.program_offset().unwrap_or(0) as usize / 4;
                let code = p.code.get(start..).unwrap_or(&[]);
                let Ok(insts) = rdna::decode_program(code) else { continue };
                let end = insts.last().map(|l| (l.pc / 4 + l.len as u32) as usize).unwrap_or(0).min(code.len());
                let h = native::shaderlib::hash_words(&code[..end]);
                if !seen.insert((h, o.kind().name())) {
                    continue;
                }
                progs += 1;
                let mut n = 0;
                for i in insts.iter().filter(|i| i.enc == rdna::Enc::Mimg) {
                    all += 1;
                    by_dim_all[i.mimg_dim() as usize & 7] += 1;
                    if (i.w0 >> 15) & 1 != 0 {
                        r128 += 1;
                        n += 1;
                        by_dim[i.mimg_dim() as usize & 7] += 1;
                    }
                }
                if n > 0 {
                    with += 1;
                    if shown < 12 {
                        shown += 1;
                        println!("{h:016x} {}: {n} image instructions with R128", o.kind().name());
                    }
                }
            }
        }
        println!("{progs} programs, {with} with R128 image instructions; image instructions {all}, {r128} with R128; by dim (1D 2D 3D cube 1D-array 2D-array MSAA MSAA-array) all {by_dim_all:?}, R128 {by_dim:?}");
        return;
    }
    // `native-survey <game> --maskconsts`: by kind, the programs with a bitwise op of lane masks
    // with a constant (`rdna::translate::native::mask_constants`, `s_and_b64 vcc, 1, vcc`: lane 0
    // alone after a wave's reduction), and the first 40 (hash, kind, such ops).
    if std::env::args().any(|a| a == "--maskconsts") {
        let mut seen = std::collections::HashSet::new();
        let mut n: std::collections::BTreeMap<String, [u64; 2]> = Default::default();
        let mut first = Vec::new();
        for b in &bundles {
            for p in &b.programs {
                let Some(o) = native::shaderlib::Object::parse(&p.object) else { continue };
                let start = o.program_offset().unwrap_or(0) as usize / 4;
                let code = p.code.get(start..).unwrap_or(&[]);
                let end = rdna::decode_program(code).ok().and_then(|v| v.last().map(|l| (l.pc / 4 + l.len as u32) as usize)).unwrap_or(code.len()).min(code.len());
                let h = native::shaderlib::hash_words(&code[..end]);
                let Ok(pp) = native::compile::prepare(p) else { continue };
                if !seen.insert((h, o.kind().name())) {
                    continue;
                }
                let k = rdna::translate::native::mask_constants(&pp.insts, pp.spec.wave64).len();
                let e = n.entry(o.kind().name()).or_default();
                e[0] += 1;
                e[1] += (k > 0) as u64;
                if k > 0 && first.len() < 40 {
                    first.push(format!("{h:016x} {} {k}", o.kind().name()));
                }
            }
        }
        for (k, v) in n {
            println!("{k}: {} programs, {} with a lane mask's constant", v[0], v[1]);
        }
        for l in first {
            println!("{l}");
        }
        return;
    }
    // `native-survey <game> --unsampled`: by kind, the programs with images no instruction samples
    // (no image_sample, image_gather4 or image_get_lod), which a view's class could reach at run
    // time (NATIVE-DESIGN.md 9).
    // `native-survey <game> --lodmix`: the samplers a program's explicit-level samples use
    // (`image_sample_l`, `_lz` and their kin) against those its other samples use, by program
    // kind: how many samplers serve both (the upscalers' texture bias is left out for every
    // sampler of an explicit-level sample, `rdna::translate::native::Handle::unbiased`).
    if std::env::args().any(|a| a == "--lodmix") {
        let mut seen = std::collections::HashSet::new();
        let mut n: std::collections::BTreeMap<String, [u64; 6]> = Default::default();
        let mut mixed = Vec::new();
        for b in &bundles {
            for p in &b.programs {
                let Some(o) = native::shaderlib::Object::parse(&p.object) else { continue };
                let start = o.program_offset().unwrap_or(0) as usize / 4;
                let code = p.code.get(start..).unwrap_or(&[]);
                let Ok(insts) = rdna::decode_program(code) else { continue };
                let end = insts.last().map(|l| (l.pc / 4 + l.len as u32) as usize).unwrap_or(0).min(code.len());
                let h = native::shaderlib::hash_words(&code[..end]);
                if !seen.insert((h, o.kind().name())) {
                    continue;
                }
                let plan = rdna::analysis::analyze(&insts, o.user_sgprs(), o.kind().user_base());
                let (mut ex, mut im) = (std::collections::BTreeMap::<usize, u32>::new(), std::collections::BTreeMap::<usize, u32>::new());
                for i in &insts {
                    let nm = i.name().unwrap_or("");
                    if !(nm.starts_with("image_sample") || nm.starts_with("image_gather")) {
                        continue;
                    }
                    let Some(&(_, Some(si))) = plan.inst_res.get(&i.pc) else { continue };
                    let explicit = nm.split('_').any(|p| p == "l" || p == "lz");
                    *if explicit { ex.entry(si).or_default() } else { im.entry(si).or_default() } += 1;
                }
                let both: Vec<usize> = ex.keys().copied().filter(|s| im.contains_key(s)).collect();
                let e = n.entry(o.kind().name()).or_default();
                e[0] += 1;
                e[1] += !ex.is_empty() as u64;
                e[2] += !im.is_empty() as u64;
                e[3] += !both.is_empty() as u64;
                e[4] += both.iter().map(|s| im[s] as u64).sum::<u64>();
                e[5] += im.values().map(|&v| v as u64).sum::<u64>();
                if !both.is_empty() {
                    mixed.push(format!("{h:016x} {} implicit {} explicit {} ({})", o.kind().name(), both.iter().map(|s| im[s]).sum::<u32>(), both.iter().map(|s| ex[s]).sum::<u32>(), b.path));
                }
            }
        }
        for (k, v) in n {
            println!("{k}: {} programs, {} with explicit-level samples, {} with others, {} with a sampler serving both ({} of their {} other samples through it)", v[0], v[1], v[2], v[3], v[4], v[5]);
        }
        let out = cwd.join("local-data").join("native");
        if std::fs::create_dir_all(&out).is_ok() {
            let _ = std::fs::write(out.join("lodmix.txt"), mixed.join("\n"));
            println!("{} programs listed in {}", mixed.len(), out.join("lodmix.txt").display());
        }
        return;
    }
    if std::env::args().any(|a| a == "--unsampled") {
        let mut seen = std::collections::HashSet::new();
        let mut n: std::collections::BTreeMap<String, [u64; 6]> = Default::default();
        for b in &bundles {
            for p in &b.programs {
                let Some(o) = native::shaderlib::Object::parse(&p.object) else { continue };
                let start = o.program_offset().unwrap_or(0) as usize / 4;
                let code = p.code.get(start..).unwrap_or(&[]);
                let Ok(insts) = rdna::decode_program(code) else { continue };
                let end = insts.last().map(|l| (l.pc / 4 + l.len as u32) as usize).unwrap_or(0).min(code.len());
                if !seen.insert((native::shaderlib::hash_words(&code[..end]), o.kind().name())) {
                    continue;
                }
                let plan = rdna::analysis::analyze(&insts, o.user_sgprs(), o.kind().user_base());
                let mut sampled = std::collections::HashSet::new();
                for i in &insts {
                    let nm = i.name().unwrap_or("");
                    if nm.starts_with("image_sample") || nm.starts_with("image_gather") || nm == "image_get_lod" {
                        if let Some(&(ri, _)) = plan.inst_res.get(&i.pc) {
                            sampled.insert(ri);
                        }
                    }
                }
                let imgs: Vec<usize> = plan.resources.iter().enumerate().filter(|(_, r)| r.kind == rdna::analysis::ResKind::Image).map(|(i, _)| i).collect();
                let un: Vec<usize> = imgs.iter().copied().filter(|i| !sampled.contains(i)).collect();
                let e = n.entry(o.kind().name()).or_default();
                e[0] += 1;
                e[1] += !imgs.is_empty() as u64;
                e[2] += !un.is_empty() as u64;
                e[3] += un.len() as u64;
                e[4] += un.iter().filter(|&&i| plan.resources[i].written).count() as u64;
                e[5] += (imgs.len() - un.len()) as u64;
            }
        }
        for (k, v) in n {
            println!("{k}: {} programs, {} with images, {} with unsampled images ({} such images, {} of them written; {} sampled images)", v[0], v[1], v[2], v[3], v[4], v[5]);
        }
        return;
    }
    let read_s = t0.elapsed().as_secs_f64();
    let s = native::survey::survey_library(&bundles, bad);
    let text = native::survey::report(&s);
    print!("{text}");
    println!("\n(read in {read_s:.1} s, surveyed in {:.1} s)", t0.elapsed().as_secs_f64() - read_s);
    let out = cwd.join("local-data").join("native");
    if std::fs::create_dir_all(&out).is_ok() {
        let _ = std::fs::write(out.join("survey.txt"), &text);
        let _ = std::fs::write(out.join("survey-programs.txt"), native::survey::program_lines(&s));
        println!("written: {}", out.display());
    }
}
