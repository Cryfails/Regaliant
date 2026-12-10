//! Piece rplay: the command line of the live replay.
//!
//! ```text
//! dsport --live-replay <save dir> --frame <n> --store <root> [--out <dir>] [--cold]
//! ```
//!
//! `main.rs` hands the arguments after `--live-replay` to [`main`]. The run plays frames `0..=n` of the save in one session on the live
//! engine (`player`); `--cold` plays frame `n` alone (research: its time is marked cold). `--store <root>` is the live shader store's root
//! (`DS_NATIVE_STORE` for this process); `--out <dir>` (default `live-replay-out`) is where the picture `native-<n>.png` goes. The report
//! goes to stdout. Exit: 0 done, 2 usage or an error of the run, 3 a player stop (its name is printed).
//!
//! The process takes `DS_NATIVE_FRAME=1` and `DS_NATIVE_STORE=<root>` before any thread of ours starts (the selector and the store root are
//! read once, `native_frame::selected`, `live::env_store`): a value from the caller's environment never decides the engine of a replay.
//!
//! Cost: none beyond the arguments.

use std::path::{Path, PathBuf};

pub(crate) const USAGE: &str = "usage: dsport --live-replay <save dir> --frame <n> --store <root> [--out <dir>] [--cold]";

/// The default folder of the picture.
const DEFAULT_OUT: &str = "live-replay-out";

/// What the command line asks for.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Args {
    pub save: PathBuf,
    /// The judged frame (the session plays `0..=frame`, or `frame` alone with `cold`).
    pub frame: usize,
    pub store: PathBuf,
    pub out: PathBuf,
    pub cold: bool,
}

/// Parses the arguments after `--live-replay` (a leading `--live-replay` is tolerated). The save comes first; `--frame` and `--store` are
/// required (no frame and no store are guessed); a flag given twice, a flag without its value and any other argument are refused.
pub(crate) fn parse(args: &[String]) -> Result<Args, String> {
    let mut it = args.iter().peekable();
    if it.peek().is_some_and(|a| a.as_str() == "--live-replay") {
        it.next();
    }
    let save = PathBuf::from(it.next().filter(|a| !a.starts_with("--")).ok_or_else(|| USAGE.to_string())?);
    let (mut frame, mut store, mut out, mut cold) = (None, None, None, false);
    while let Some(a) = it.next() {
        let mut value = |what: &str| -> Result<String, String> {
            match it.peek() {
                Some(v) if !v.starts_with("--") => Ok(it.next().cloned().unwrap_or_default()),
                _ => Err(format!("{a} needs {what}. {USAGE}")),
            }
        };
        match a.as_str() {
            "--frame" => {
                let n: usize = value("a frame number")?.parse().map_err(|_| format!("--frame needs a number. {USAGE}"))?;
                if frame.replace(n).is_some() {
                    return Err(format!("--frame is given twice. {USAGE}"));
                }
            }
            "--store" => {
                if store.replace(PathBuf::from(value("a folder")?)).is_some() {
                    return Err(format!("--store is given twice. {USAGE}"));
                }
            }
            "--out" => {
                if out.replace(PathBuf::from(value("a folder")?)).is_some() {
                    return Err(format!("--out is given twice. {USAGE}"));
                }
            }
            "--cold" => {
                if std::mem::replace(&mut cold, true) {
                    return Err(format!("--cold is given twice. {USAGE}"));
                }
            }
            other => return Err(format!("unknown argument {other}. {USAGE}")),
        }
    }
    Ok(Args {
        save,
        frame: frame.ok_or_else(|| format!("--frame is required. {USAGE}"))?,
        store: store.ok_or_else(|| format!("--store is required. {USAGE}"))?,
        out: out.unwrap_or_else(|| PathBuf::from(DEFAULT_OUT)),
        cold,
    })
}

/// The environment a live replay runs under: the native reader selected and the store root named.
pub(crate) fn env_pairs(store: &Path) -> [(&'static str, String); 2] {
    [("DS_NATIVE_FRAME", "1".to_string()), ("DS_NATIVE_STORE", store.to_string_lossy().into_owned())]
}

/// `dsport --live-replay`: the arguments after the flag. Returns the exit code.
pub(crate) fn main(args: &[String]) -> i32 {
    let a = match parse(args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    if !a.store.is_dir() {
        eprintln!("live-replay: the store root is not a folder: {}", a.store.display());
        return 2;
    }
    for (k, v) in env_pairs(&a.store) {
        // SAFETY: before any thread of ours starts (this is the first thing the process does after its offline-entry checks).
        unsafe { std::env::set_var(k, v) };
    }
    super::player::run(&a)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[&str]) -> Vec<String> {
        v.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn the_arguments_of_a_live_replay_parse_with_the_defaults_named_and_the_required_ones_required() {
        let a = parse(&s(&["saves/title", "--frame", "3", "--store", "m1-store/x", "--out", "out/title"])).unwrap();
        assert_eq!(a, Args { save: "saves/title".into(), frame: 3, store: "m1-store/x".into(), out: "out/title".into(), cold: false });
        // The flag main strips may come first (tolerated); the order of the flags does not matter; `--cold` is a switch.
        let b = parse(&s(&["--live-replay", "saves/title", "--cold", "--store", "m1-store/x", "--frame", "0"])).unwrap();
        assert_eq!(b, Args { save: "saves/title".into(), frame: 0, store: "m1-store/x".into(), out: DEFAULT_OUT.into(), cold: true });
        // Required: the save, the frame and the store.
        for bad in [s(&[]), s(&["--frame", "3", "--store", "r"]), s(&["save", "--store", "r"]), s(&["save", "--frame", "3"]), s(&["--live-replay"])] {
            let e = parse(&bad).unwrap_err();
            assert!(e.contains(USAGE), "{bad:?}: {e}");
        }
        assert!(parse(&s(&["save", "--store", "r"])).unwrap_err().contains("--frame is required"));
        assert!(parse(&s(&["save", "--frame", "3"])).unwrap_err().contains("--store is required"));
    }

    #[test]
    fn an_unknown_flag_a_missing_value_a_bad_number_and_a_repeated_flag_are_refused() {
        let e = parse(&s(&["save", "--frame", "3", "--store", "r", "--loop", "2"])).unwrap_err();
        assert!(e.contains("unknown argument --loop"), "{e}");
        let e = parse(&s(&["save", "--frame", "3", "--store", "r", "extra"])).unwrap_err();
        assert!(e.contains("unknown argument extra"), "{e}");
        for (args, needle) in [
            (s(&["save", "--frame", "--store", "r"]), "--frame needs a frame number"),
            (s(&["save", "--frame", "3", "--store"]), "--store needs a folder"),
            (s(&["save", "--frame", "3", "--store", "r", "--out"]), "--out needs a folder"),
            (s(&["save", "--frame", "x", "--store", "r"]), "--frame needs a number"),
            (s(&["save", "--frame", "-1", "--store", "r"]), "--frame needs a number"),
            (s(&["save", "--frame", "1", "--frame", "2", "--store", "r"]), "--frame is given twice"),
            (s(&["save", "--frame", "1", "--store", "r", "--store", "q"]), "--store is given twice"),
            (s(&["save", "--frame", "1", "--store", "r", "--out", "a", "--out", "b"]), "--out is given twice"),
            (s(&["save", "--frame", "1", "--store", "r", "--cold", "--cold"]), "--cold is given twice"),
        ] {
            let e = parse(&args).unwrap_err();
            assert!(e.contains(needle), "{args:?}: {e}");
        }
        // The replay's own flags are not this tool's: refused, not skipped.
        assert!(parse(&s(&["save", "--frame", "3", "--store", "r", "--run-all"])).unwrap_err().contains("unknown argument --run-all"));
    }

    #[test]
    fn a_live_replay_runs_under_the_native_reader_and_the_named_store() {
        let pairs = env_pairs(Path::new("m1-store/x"));
        assert_eq!(pairs[0], ("DS_NATIVE_FRAME", "1".to_string()));
        assert_eq!(pairs[1], ("DS_NATIVE_STORE", "m1-store/x".to_string()));
        // The values are what the engine's own readers accept.
        assert!(crate::gpu::native_frame::enabled_by(Some(pairs[0].1.as_str())));
        assert!(crate::gpu::native_frame::live_device_wanted_by(Some(pairs[0].1.as_str()), Some(pairs[1].1.as_str())));
    }

    #[test]
    fn a_store_root_that_is_not_a_folder_is_refused_before_anything_starts() {
        assert_eq!(main(&s(&["save", "--frame", "0", "--store", "no/such/folder-for-the-live-replay"])), 2);
        assert_eq!(main(&s(&["save", "--frame", "0"])), 2, "a usage error is exit 2");
    }
}
