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
