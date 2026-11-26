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
