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
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use capture::{Case, Inputs};

const STARTUP_PHASE: &str = "joined startup phase ";
const REPLAY_PHASE: &str = "joined replay phase ";
const QUEUES: &str = "joined queue state ";
const ADVANCED: &str = "joined queue progress ";
const STARTUP_LIMIT: Duration = Duration::from_secs(300);
const STALL_LIMIT: Duration = Duration::from_secs(120);
const OVERALL_LIMIT: Duration = Duration::from_secs(900);

#[derive(Debug, PartialEq, Eq)]
enum Timeout {
    Startup,
    StalledReplay,
    Overall,
}

struct Watchdog {
    start: Instant,
    last_progress: Instant,
    replaying: bool,
    phase: Option<String>,
    queues: Option<String>,
}

impl Watchdog {
    fn new(start: Instant) -> Self {
        Self {
            start,
            last_progress: start,
            replaying: false,
            phase: None,
            queues: None,
        }
    }

    fn observe(&mut self, now: Instant, line: &str) {
        if line.starts_with(REPLAY_PHASE) {
            self.replaying = true;
            self.phase = Some(line.to_owned());
            self.last_progress = now;
        } else if line.starts_with(STARTUP_PHASE) && !self.replaying {
            self.phase = Some(line.to_owned());
        } else if line.starts_with(ADVANCED) || line.starts_with(QUEUES) {
            self.queues = Some(line.to_owned());
            if self.replaying && line.starts_with(ADVANCED) {
                self.last_progress = now;
            }
        }
    }

    fn expired(&self, now: Instant) -> Option<Timeout> {
        if now.duration_since(self.start) >= OVERALL_LIMIT {
            Some(Timeout::Overall)
        } else if self.replaying {
            (now.duration_since(self.last_progress) >= STALL_LIMIT)
                .then_some(Timeout::StalledReplay)
        } else {
            (now.duration_since(self.start) >= STARTUP_LIMIT).then_some(Timeout::Startup)
        }
    }
}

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
    let watchdog = Arc::new(Mutex::new(Watchdog::new(Instant::now())));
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
    let watch_output = watchdog.clone();
    let output = thread::spawn(move || {
        let mut found = false;
        for line in BufReader::new(stdout).lines() {
            let line = line.expect("read joined fixture child output");
            found |= line == checked;
            watch_output.lock().unwrap().observe(Instant::now(), &line);
            println!("{line}");
        }
        found
    });
    loop {
        if let Some(status) = child.try_wait().expect("check joined replay process") {
            let checked = output.join().expect("read isolated fixture result");
            assert!(
                status.success(),
                "{} failed in the native replay",
                case.name()
            );
            assert!(checked, "{} never checked the native evidence", case.name());
            break;
        }
        let timeout = {
            let watch = watchdog.lock().unwrap();
            let now = Instant::now();
            watch.expired(now).map(|reason| {
                (
                    reason,
                    now.duration_since(watch.start),
                    now.duration_since(watch.last_progress),
                    watch.phase.clone(),
                    watch.queues.clone(),
                )
            })
        };
        if let Some((reason, elapsed, idle, phase, queues)) = timeout {
            println!(
                "joined {} timeout {reason:?} after {:.1}s, {:.1}s since progress\n{}\n{}",
                case.name(),
                elapsed.as_secs_f64(),
                idle.as_secs_f64(),
                phase
                    .as_deref()
                    .unwrap_or("joined startup phase worker launch"),
                queues
                    .as_deref()
                    .unwrap_or("joined queue state unavailable before replay")
            );
            if let Err(err) = child.kill()
                && child
                    .try_wait()
                    .expect("check timed out replay process")
                    .is_none()
            {
                panic!("stop timed out fixture process: {err}");
            }
            child.wait().expect("reap timed out fixture process");
            output.join().expect("read timed out fixture output");
            panic!(
                "{} timed out in the native replay ({reason:?})",
                case.name()
            );
        }
        thread::sleep(Duration::from_millis(100));
    }
}

#[cfg(test)]
mod unit_l {
    use super::*;

    #[test]
    fn startup_times_out_even_with_startup_phase_messages() {
        let start = Instant::now();
        let mut watch = Watchdog::new(start);
        watch.observe(
            start + STARTUP_LIMIT - Duration::from_secs(1),
            "joined startup phase backing",
        );
        assert_eq!(watch.expired(start + STARTUP_LIMIT), Some(Timeout::Startup));
    }

    #[test]
    fn actual_frame_progress_renews_the_stall_deadline_only() {
        let start = Instant::now();
        let mut watch = Watchdog::new(start);
        watch.observe(
            start + Duration::from_secs(290),
            "joined replay phase frame 0",
        );
        watch.observe(
            start + Duration::from_secs(400),
            "joined queue progress frame 0",
        );
        assert_eq!(watch.expired(start + Duration::from_secs(519)), None);
        watch.observe(
            start + Duration::from_secs(519),
            "joined queue state still blocked",
        );
        assert_eq!(
            watch.expired(start + Duration::from_secs(520)),
            Some(Timeout::StalledReplay)
        );
        watch.observe(
            start + OVERALL_LIMIT - Duration::from_secs(1),
            "joined queue progress frame 3",
        );
        assert_eq!(watch.expired(start + OVERALL_LIMIT), Some(Timeout::Overall));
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
    let mut phases = session::Phases::new();
    let saves = PathBuf::from(std::env::var_os("RPERF_JOINED_SAVES").expect("capture directory"));
    let store =
        PathBuf::from(std::env::var_os("RPERF_JOINED_STORE").expect("prepared live shader store"));
    assert!(store.is_dir(), "missing prepared shader store");
    let mut inputs = Inputs::open(case, &saves);
    let evidence = session::replay(&mut inputs, &mut phases);
    phases.replay(None, "check recorded evidence");
    proof::check(&inputs, &evidence);
    phases.replay(None, "proof complete");
    println!("joined recorded evidence checked for {}", case.name());
}
