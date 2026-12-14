//! Recorded inputs for the joined native reader, with no replacement GPU work.
//! Run the ignored fixtures with the captures and prepared store on the test
//! machine. Each replay runs in a child because the live engine owns globals.

mod backing;
mod capture;
pub(in crate::gpu::native_frame) mod commands;
pub(in crate::gpu::native_frame) mod proof;
mod session;

use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use capture::{Case, Inputs};

fn run(case: Case) {
    let worker = format!(
        "{}::recorded_worker",
        module_path!().split_once("::").unwrap().1
    );
    let store = std::env::var_os("RPERF_JOINED_STORE").expect("prepared live shader store");
    let mut command = Command::new(std::env::current_exe().unwrap());
    if case.pictures() {
        command.env("DS_PRESENT_STATS", "1");
    }
    let mut child = command
        .args(["--ignored", "--exact", &worker, "--nocapture"])
        .env("RPERF_JOINED_WORKER", case.name())
        .env("DS_NATIVE_FRAME", "1")
        .env("DS_NATIVE_STORE", store)
        .env("DS_LR_COMMAND_PROBE", capture::FRAME.to_string())
        .env("DS_LIVE_PRESENT_PROBE", "1")
        .stdout(Stdio::piped())
        .spawn()
        .expect("start isolated joined replay");
    let stdout = child.stdout.take().unwrap();
    let checked = format!("joined recorded evidence checked for {}", case.name());
    let output = thread::spawn(move || {
        let mut found = false;
        for line in BufReader::new(stdout).lines() {
            let line = line.expect("read joined fixture child output");
            found |= line == checked;
            println!("{line}");
        }
        found
    });
    let deadline = Instant::now() + Duration::from_secs(300);
    loop {
        if let Some(status) = child.try_wait().expect("check joined replay process") {
            assert!(
                status.success(),
                "{} failed in the native replay",
                case.name()
            );
            assert!(
                output.join().expect("read isolated fixture result"),
                "{} never checked the native evidence",
                case.name()
            );
            break;
        }
        if Instant::now() >= deadline {
            child.kill().expect("stop timed out fixture process");
            child.wait().expect("reap timed out fixture process");
            panic!("{} timed out in the native replay", case.name());
        }
        thread::sleep(Duration::from_millis(100));
    }
}

#[test]
#[ignore = "joined replay: requires Vulkan, the saved commands and the prepared store"]
fn joined_recorded_shadow_comparison() {
    run(Case::Shadow);
    run(Case::ShadowOneOne);
    run(Case::ShadowFourTwo);
}

#[test]
#[ignore = "joined replay: requires Vulkan, the saved commands and the prepared store"]
fn joined_recorded_lighting_composite() {
    run(Case::Lighting);
}

#[test]
#[ignore = "joined replay: requires Vulkan, the saved commands and the prepared store"]
fn joined_recorded_draw_3511() {
    run(Case::Lifetime);
}

#[test]
#[ignore = "joined replay: requires Vulkan, the saved commands and the prepared store"]
fn joined_recorded_postprocessing() {
    run(Case::Post);
}

#[test]
#[ignore = "joined replay: requires a window, RPERF_PRESENT_VALIDATION=1 and the prepared store"]
fn joined_recorded_three_pictures() {
    run(Case::Pictures);
    if std::env::var_os("RPERF_JOINED_OPENING").is_some() {
        run(Case::Opening);
    } else {
        let saves =
            PathBuf::from(std::env::var_os("RPERF_JOINED_SAVES").expect("capture directory"));
        proof::opening_refusal(saves.parent().expect("per-run directory above captures"));
        println!(
            "opening proof unavailable: original opening packets, backing and reference pictures were not supplied"
        );
    }
}

#[test]
#[ignore = "joined replay: requires Vulkan, the saved commands and the prepared store"]
fn joined_recorded_cpu_visibility() {
    run(Case::Cpu);
}

#[test]
#[ignore = "child entry for the joined recorded-command fixtures"]
fn recorded_worker() {
    let Ok(name) = std::env::var("RPERF_JOINED_WORKER") else {
        return;
    };
    let case = Case::parse(&name);
    let saves = PathBuf::from(std::env::var_os("RPERF_JOINED_SAVES").expect("capture directory"));
    let store =
        PathBuf::from(std::env::var_os("RPERF_JOINED_STORE").expect("prepared live shader store"));
    assert!(store.is_dir(), "missing prepared shader store");
    let inputs = Inputs::open(case, &saves);
    let evidence = session::replay(&inputs);
    proof::check(&inputs, &evidence);
    println!("joined recorded evidence checked for {}", case.name());
}
