//! DLSS's crash safety (NATIVE-UPSCALERS.md "DLSS"). Players' starts with main's renderer ended
//! inside Streamline's load with their own DLSS file, and inside the device's making once DLSS's
//! extensions were on (main's FINDINGS.md, 2026-11-24 night and 2026-12-01). Native loads
//! Streamline in the game's process only after a separate check (`dsport --probe-dlss <dir>`)
//! passed with the same files and driver, never without NVIDIA's driver, and keeps a trial
//! marker while Streamline's own calls run (its load, the device's making with its additions,
//! its start of NGX, the first presents through it, DLSS's first evaluations): a start that
//! ends inside one leaves DLSS out at the next, until the files or the driver change.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// The separate check's exit codes: Streamline loaded and DLSS's support query answered, or
/// Streamline refused to load (its files, their signature), or the check ran out of time.
const LOADED: u32 = 0;
const REFUSED: u32 = 3;
const TIMED_OUT: u32 = 4;
/// The check's own limit, and the start's wait for it (NGX's first start of a new DLSS file
/// takes 2-3 s on the RTX 4090).
const CHECK_SECS: u64 = 25;
const WAIT_SECS: u64 = 35;

fn system_dir() -> Option<PathBuf> {
    let mut b = [0u16; 260];
    let n = unsafe { windows_sys::Win32::System::SystemInformation::GetSystemDirectoryW(b.as_mut_ptr(), b.len() as u32) } as usize;
    (n > 0 && n < b.len()).then(|| PathBuf::from(String::from_utf16_lossy(&b[..n])))
}

/// NVIDIA's driver library (in the system folder with every NVIDIA driver): without it
/// Streamline has nothing to run on, and is not loaded at all.
fn nvapi() -> Option<PathBuf> {
    system_dir().map(|s| s.join("nvapi64.dll")).filter(|p| p.is_file())
}

/// The files DLSS runs with, as a line: this binary, Streamline's files and NVIDIA's DLSS files
/// in `dir`, NVIDIA's driver library, each with its size and time. The check is made again once
/// the line differs (a new driver, DLSS file or version of the port).
fn files_line(dir: &Path) -> String {
    let mut files: Vec<PathBuf> = std::env::current_exe().into_iter().collect();
    for f in ["sl.interposer.dll", "sl.common.dll", "sl.dlss.dll", "sl.pcl.dll", "sl.reflex.dll", "sl.dlss_g.dll", "nvngx_dlss.dll", "nvngx_dlssg.dll", "NvLowLatencyVk.dll"] {
        files.push(dir.join(f));
    }
    files.extend(nvapi());
    let mut v = Vec::new();
    for p in files {
        let m = std::fs::metadata(&p).ok();
        let t = m.as_ref().and_then(|m| m.modified().ok()).and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
        let name = p.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
        v.push(format!("{name} {} {t}", m.map_or(0, |m| m.len())));
    }
    v.join("; ")
}

fn state_dir() -> PathBuf {
    crate::paths().shaders()
}

fn passed_file() -> PathBuf {
    state_dir().join("dlss-check.txt")
}

fn left_out_file() -> PathBuf {
    state_dir().join("dlss-left-out.txt")
}

/// When process `pid` was made (FILETIME ticks), None if it is not running: Windows gives an
/// ended process's number to new ones, so a marker's process is the one that left it only
/// while this matches.
fn process_made(pid: u32) -> Option<u64> {
    use windows_sys::Win32::Foundation::{CloseHandle, FILETIME, STILL_ACTIVE};
    use windows_sys::Win32::System::Threading::{GetExitCodeProcess, GetProcessTimes, OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            return None;
        }
        let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
        let (mut c, mut e, mut k, mut u) = (z, z, z, z);
        let mut code = 0u32;
        let alive = GetExitCodeProcess(h, &mut code) != 0 && code == STILL_ACTIVE as u32;
        let ok = GetProcessTimes(h, &mut c, &mut e, &mut k, &mut u) != 0;
        CloseHandle(h);
        (alive && ok).then(|| (c.dwHighDateTime as u64) << 32 | c.dwLowDateTime as u64)
    }
}

/// A trial marker (`dlss-trial-<pid>.txt` in the shaders' folder): there while one of
/// Streamline's steps runs, gone when it is past. One a start left behind is that start's end
/// inside the step it names.
pub struct Trial(Option<PathBuf>);

impl Drop for Trial {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            let _ = std::fs::remove_file(p);
        }
    }
}

pub fn trial(step: &str) -> Trial {
    let pid = std::process::id();
    let Some(made) = process_made(pid) else { return Trial(None) };
    let p = state_dir().join(format!("dlss-trial-{pid}.txt"));
    match std::fs::write(&p, format!("{pid} {made} {step}\n")) {
        Ok(()) => Trial(Some(p)),
        Err(e) => {
            crate::warn!("native upscaler: DLSS's trial marker {} could not be written: {e}", p.display());
            Trial(None)
        }
    }
}

/// The trials held across frames: the first presents through Streamline, DLSS's first
/// evaluations (until the GPU has passed the third).
pub static PRESENTS: Mutex<Option<Trial>> = Mutex::new(None);
pub static EVALS: Mutex<Option<Trial>> = Mutex::new(None);

/// Test (`DS_NATIVE_DLSS_CRASH_TEST`): the check (1) or the start inside Streamline's load (2),
/// the device's making (3) or DLSS's first evaluation (4) ends at once, as a fault there would.
pub fn crash_test(at: u32) {
    if std::env::var("DS_NATIVE_DLSS_CRASH_TEST").ok().and_then(|v| v.parse::<u32>().ok()) == Some(at) {
        crate::warn!("native upscaler: DS_NATIVE_DLSS_CRASH_TEST={at}: the start ends here");
        std::process::abort();
    }
}

/// The steps of earlier starts that ended inside one of Streamline's (their markers, removed).
fn ended_inside() -> Vec<String> {
    let mut steps = Vec::new();
    let Ok(rd) = std::fs::read_dir(state_dir()) else { return steps };
    for e in rd.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if !name.starts_with("dlss-trial-") || !name.ends_with(".txt") {
            continue;
        }
        let t = std::fs::read_to_string(e.path()).unwrap_or_default();
        let mut w = t.trim().splitn(3, ' ');
        let pid = w.next().and_then(|x| x.parse::<u32>().ok());
        let made = w.next().and_then(|x| x.parse::<u64>().ok());
        let step = w.next().unwrap_or("one of Streamline's steps").to_string();
        if let (Some(pid), Some(made)) = (pid, made)
            && process_made(pid) == Some(made)
        {
            continue; // (a start still running: another session's)
        }
        let _ = std::fs::remove_file(e.path());
        steps.push(step);
    }
    steps
}

/// Whether Streamline may be loaded in this start (Err: why not). Made before the device:
/// an earlier start's end inside one of its steps, an earlier check's failure with the same
/// files, and the separate check itself when the files have not passed it yet.
pub fn may_load(dir: &Path) -> Result<(), String> {
    if nvapi().is_none() {
        return Err("no NVIDIA graphics driver here (nvapi64.dll is not in the system folder)".into());
    }
    let line = files_line(dir);
    for step in ended_inside() {
        crate::warn!("native upscaler: an earlier start ended in DLSS's step \"{step}\": DLSS is left out until the driver, DLSS's files or the port change");
        let _ = std::fs::write(left_out_file(), format!("{line}\nan earlier start ended in DLSS's step \"{step}\"\n"));
    }
    if let Ok(t) = std::fs::read_to_string(left_out_file()) {
        let mut l = t.lines();
        if l.next() == Some(line.as_str()) {
            return Err(format!("{} with these files (a new driver, DLSS file or version of the port checks again)", l.next().unwrap_or("it failed before")));
        }
        let _ = std::fs::remove_file(left_out_file());
    }
    if std::fs::read_to_string(passed_file()).ok().as_deref().map(str::trim_end) == Some(line.as_str()) {
        return Ok(());
    }
    let t0 = std::time::Instant::now();
    let code = run_check(dir)?;
    let ms = t0.elapsed().as_millis();
    match code {
        LOADED => {
            crate::info!("native upscaler: DLSS's separate check passed in {ms} ms (these files: {line})");
            let _ = std::fs::write(passed_file(), format!("{line}\n"));
            Ok(())
        }
        REFUSED => Err(format!("Streamline refused to load in its separate check ({ms} ms)")),
        TIMED_OUT => Err(format!("its separate check ran out of its {CHECK_SECS} s: left out for this start")),
        c => {
            let why = format!("DLSS's separate check ended with 0x{c:08x}");
            let _ = std::fs::write(left_out_file(), format!("{line}\n{why}\n"));
            Err(format!("{why} after {ms} ms"))
        }
    }
}

/// The separate check run and waited for: its exit code (`TIMED_OUT` when it does not end in
/// time; Err when it cannot start).
fn run_check(dir: &Path) -> Result<u32, String> {
    use std::os::windows::process::CommandExt;
    let exe = std::env::current_exe().map_err(|e| format!("its separate check could not start: {e}"))?;
    let mut child = std::process::Command::new(exe)
        .arg("--probe-dlss")
        .arg(dir)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .creation_flags(0x0800_0000) // CREATE_NO_WINDOW
        .spawn()
        .map_err(|e| format!("its separate check could not start: {e}"))?;
    let until = std::time::Instant::now() + std::time::Duration::from_secs(WAIT_SECS);
    loop {
        match child.try_wait() {
            Ok(Some(s)) => return Ok(s.code().map_or(TIMED_OUT, |c| c as u32)),
            Ok(None) if std::time::Instant::now() < until => std::thread::sleep(std::time::Duration::from_millis(20)),
            Ok(None) => {
                let _ = child.kill();
                let _ = child.wait();
                return Ok(TIMED_OUT);
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(format!("its separate check could not be waited for: {e}"));
            }
        }
    }
}

/// `dsport --probe-dlss <dir>`: the separate check, in a process of its own before the start
/// loads Streamline. It loads Streamline from `dir` as a start does (other programs' Vulkan
/// layers kept out) and asks DLSS's support of each NVIDIA card of an instance made with DLSS's
/// instance extensions (where NGX loads the player's DLSS file); its answer does not matter,
/// only that the process lives through it. No log, no window; ended by its own clock.
pub fn probe(dir: &Path) -> ! {
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, TerminateProcess};
    std::thread::spawn(|| {
        std::thread::sleep(std::time::Duration::from_secs(CHECK_SECS));
        unsafe { TerminateProcess(GetCurrentProcess(), TIMED_OUT) };
    });
    crash_test(1);
    let code = {
        let _g = super::upscale::no_foreign_layers();
        match ::native::upscale::dlss::Sl::load(dir, None, &super::upscale::sl_features(dir)).and_then(|sl| sl.requirements().map(|r| (sl, r))) {
            Ok((sl, req)) => {
                ask_support(&sl, &req);
                LOADED
            }
            Err(_) => REFUSED,
        }
    };
    // (Ended at once: Streamline's own shutdown and the libraries' unloading are not part of
    // what a start does here.)
    unsafe { TerminateProcess(GetCurrentProcess(), code) };
    std::process::exit(code as i32)
}

fn ask_support(sl: &::native::upscale::dlss::Sl, req: &::native::upscale::dlss::Requirements) {
    use ash::vk;
    let Ok(entry) = (unsafe { ash::Entry::load() }) else { return };
    let have = unsafe { entry.enumerate_instance_extension_properties(None) }.unwrap_or_default();
    let exts: Vec<*const std::ffi::c_char> = req.instance_exts.iter().filter(|e| have.iter().any(|h| h.extension_name_as_c_str().ok() == Some(e.as_c_str()))).map(|e| e.as_ptr()).collect();
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    let ici = vk::InstanceCreateInfo::default().application_info(&app).enabled_extension_names(&exts);
    let Ok(instance) = (unsafe { entry.create_instance(&ici, None) }) else { return };
    for p in unsafe { instance.enumerate_physical_devices() }.unwrap_or_default() {
        if unsafe { instance.get_physical_device_properties(p) }.vendor_id == 0x10de {
            let _ = sl.supported(p);
        }
    }
}
