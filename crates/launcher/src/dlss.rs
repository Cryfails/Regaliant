//! NVIDIA's DLSS files on the Display page. nvngx_dlss.dll (DLSS), nvngx_dlssg.dll (its frame
//! generation) and NvLowLatencyVk.dll (Reflex's Vulkan library, which DLSS frame generation needs)
//! are NVIDIA's software under NVIDIA's licenses and never part of the port's package: the
//! player's own copies (README). While one is missing the page offers to fetch the missing ones
//! from NVIDIA's own repositories on GitHub (the DLSS SDK's v310.9.16 release, the same as
//! Streamline SDK 2.14.16's copies, and Streamline 2.14.16's copy of Reflex's library) once the
//! player accepts NVIDIA's licenses. Each download must be exactly that file (its size and
//! SHA-256), and the game checks NVIDIA's signature before it loads it, as for any copy. (Players'
//! suggestion of 2026-11-26 evening: copying the file by hand kept many from DLSS. Frame
//! generation's file since 2026-12-01, Reflex's since 0.2.0: a player who downloaded DLSS's
//! earlier is offered the ones missing.)

use crate::ui::{self, Builder};
use crate::App;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use windows_sys::Win32::Foundation::HWND;
use windows_sys::Win32::UI::WindowsAndMessaging::{IDOK, KillTimer, MB_ICONERROR, MB_ICONINFORMATION, MB_ICONQUESTION, MB_ICONWARNING, MB_OK, MB_OKCANCEL, SetTimer};

/// DLSS's file's name in the upscalers folder.
pub const FILE: &str = "nvngx_dlss.dll";
/// Whether frame generation's files are offered: since 0.2.0, whose native renderer has DLSS's
/// frame generation (0.1.10 left it out: the user's word of 2026-12-02).
const FG_OFFERED: bool = true;
/// Frame generation's.
pub const FG_FILE: &str = "nvngx_dlssg.dll";
/// Reflex's Vulkan library, which frame generation needs (Streamline's sl.reflex loads it).
pub const REFLEX_FILE: &str = "NvLowLatencyVk.dll";

/// One of NVIDIA's files: its name, its place in NVIDIA's repository on GitHub, its size, SHA-256
/// and license.
struct NvFile {
    name: &'static str,
    url: &'static str,
    size: u64,
    sha256: &'static str,
    license: &'static str,
}

const FILES: [NvFile; 3] = [
    NvFile {
        name: FILE,
        url: "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/nvngx_dlss.dll",
        size: 58_956_912,
        sha256: "d00b5b0ab29c3ca101b70c3a5ecb3a01b7ef33766a3383a28a18623083e6123e",
        license: LICENSE,
    },
    NvFile {
        name: FG_FILE,
        url: "https://raw.githubusercontent.com/NVIDIA/DLSS/v310.9.16/lib/Windows_x86_64/rel/nvngx_dlssg.dll",
        size: 7_506_544,
        sha256: "8d59d49b36410dd6b62fef2503a5871d347415bd85d943fa0848563a95dd50c7",
        license: LICENSE,
    },
    NvFile {
        // (Streamline's repository keeps it in Git LFS: GitHub's media host serves the file
        // itself, its pointer at the tag names this SHA-256 and size.)
        name: REFLEX_FILE,
        url: "https://media.githubusercontent.com/media/NVIDIA-RTX/Streamline/v2.14.16/external/reflex-sdk-vk/lib/NvLowLatencyVk.dll",
        size: 57_840,
        sha256: "2a77dc3e1c724b7eea5755be0ae7423752e79a2459fae72181a9f00e3507e5d6",
        license: REFLEX_LICENSE,
    },
];

/// NVIDIA's license for DLSS's files (shown before the download and on the page's button).
pub const LICENSE: &str = "https://github.com/NVIDIA/DLSS/blob/v310.9.16/LICENSE.txt";
/// NVIDIA's license for Reflex's library (shown before its download).
pub const REFLEX_LICENSE: &str = "https://github.com/NVIDIA-RTX/Streamline/blob/v2.14.16/external/reflex-sdk-vk/reflex.license.txt";

pub const TIMER: usize = 21;
pub const ID_GET: i32 = 450;
pub const ID_LICENSE: i32 = 451;

pub struct Job {
    done: Arc<AtomicU64>,
    total: u64,
    /// "file" or "files": how many it fetches, for its texts.
    noun: &'static str,
    result: Arc<Mutex<Option<Result<(), String>>>>,
}

#[derive(Default)]
pub struct Row {
    status: usize,
    get: usize,
    job: Option<Job>,
}

fn h(v: usize) -> HWND {
    v as HWND
}

/// The row under the Display page's settings.
pub fn build(app: &mut App, page: usize) {
    let b: Builder = app.builder();
    unsafe {
        let r = (16, 428, 400, 22);
        app.dlss.status = app.put(page, b.label("", r, -1), r) as usize;
        let r = (424, 424, 180, 26);
        app.dlss.get = app.put(page, b.button("Download DLSS...", r, ID_GET), r) as usize;
        let r = (612, 424, 152, 26);
        app.put(page, b.button("NVIDIA's license", r, ID_LICENSE), r);
    }
    refresh(app);
}

/// NVIDIA's files not in the upscalers folder (of those offered).
fn missing(dir: &Path) -> Vec<&'static NvFile> {
    FILES.iter().filter(|f| (FG_OFFERED || f.name == FILE) && !dir.join(f.name).is_file()).collect()
}

/// "a", "a and b", "a, b and c".
fn joined(names: &[&str]) -> String {
    match names {
        [] => String::new(),
        [one] => one.to_string(),
        [rest @ .., last] => format!("{} and {last}", rest.join(", ")),
    }
}

/// The row's text and button as things stand.
pub fn refresh(app: &App) {
    if app.dlss.status == 0 {
        return;
    }
    let miss = missing(&app.paths.upscalers());
    let names = joined(&miss.iter().map(|f| f.name).collect::<Vec<_>>());
    let text = if app.dlss.job.is_some() {
        if FG_OFFERED { "Downloading NVIDIA's DLSS files.".to_string() } else { "Downloading NVIDIA's DLSS file.".to_string() }
    } else if miss.is_empty() {
        if FG_OFFERED { "DLSS and frame generation: NVIDIA's files are in place.".to_string() } else { "DLSS: NVIDIA's file is in the upscalers folder.".to_string() }
    } else if miss.iter().all(|f| f.name != FILE) {
        format!("Frame generation needs NVIDIA's {names}.")
    } else if miss.len() == 1 {
        "DLSS needs NVIDIA's file, nvngx_dlss.dll.".to_string()
    } else {
        format!("DLSS needs NVIDIA's files, {names}.")
    };
    unsafe {
        ui::set_text(h(app.dlss.status), &text);
        ui::enable(h(app.dlss.get), !miss.is_empty() && app.dlss.job.is_none());
    }
}

pub fn command(app: &mut App, id: i32) {
    match id {
        ID_LICENSE => ui::open_url(LICENSE),
        ID_GET => start(app),
        _ => {}
    }
}

fn start(app: &mut App) {
    let dir = app.paths.upscalers();
    let miss = missing(&dir);
    if app.dlss.job.is_some() || miss.is_empty() {
        return;
    }
    let total: u64 = miss.iter().map(|f| f.size).sum();
    let names = joined(&miss.iter().map(|f| f.name).collect::<Vec<_>>());
    let mut licenses: Vec<&str> = Vec::new();
    for f in &miss {
        if !licenses.contains(&f.license) {
            licenses.push(f.license);
        }
    }
    let licenses = licenses.join("\n");
    let one = miss.len() == 1;
    let noun = if one { "file" } else { "files" };
    let mb = ((total + 500_000) / 1_000_000).max(1);
    let (it, accept) = if one { ("It is", "it") } else { ("They are", "them") };
    let lic = if licenses.contains('\n') { "NVIDIA's licenses" } else { "NVIDIA's license" };
    // (The folder first: Windows may refuse changes to it, as it refused a player's update
    // folder, 2026-12-02. Made when missing, as the download would make it.)
    if let Err(e) = std::fs::create_dir_all(&dir).and_then(|_| crate::update::writable(&dir)) {
        crate::shaders::log(app, &format!("DLSS {noun}: Windows refuses changes to {}: {e}", dir.display()));
        let own = if one { "a copy of NVIDIA's file" } else { "copies of NVIDIA's files" };
        let t = format!("Windows does not let the launcher change this folder:\n{}\n\nCopy {own} into it yourself, or move Regaliant to a folder outside Program Files.", dir.display());
        unsafe { ui::message(app.hwnd, &t, crate::TITLE, MB_ICONWARNING | MB_OK) };
        return;
    }
    let text = format!(
        "Download NVIDIA's DLSS {noun} ({names}, {mb} MB) from NVIDIA's repositories on GitHub?\n\n{it} NVIDIA's software. By downloading {accept} you accept {lic}:\n{licenses}\n\nThe launcher checks the {noun} and puts {accept} in the upscalers folder."
    );
    if unsafe { ui::message(app.hwnd, &text, crate::TITLE, MB_ICONQUESTION | MB_OKCANCEL) } != IDOK {
        return;
    }
    let done = Arc::new(AtomicU64::new(0));
    let result = Arc::new(Mutex::new(None));
    let (d, r) = (done.clone(), result.clone());
    std::thread::spawn(move || {
        let out = fetch(&dir, &d);
        *r.lock().unwrap() = Some(out);
    });
    app.dlss.job = Some(Job { done, total, noun, result });
    crate::shaders::log(app, &format!("DLSS {noun}: the player accepted NVIDIA's license, the download of {names} started"));
    unsafe { SetTimer(app.hwnd, TIMER, 250, None) };
    refresh(app);
}

/// The missing files' downloads into `dir` (each resumed where an earlier try stopped), checked,
/// then named; `done` counts the bytes of all of them.
pub fn fetch(dir: &Path, done: &AtomicU64) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("the upscalers folder: {e}"))?;
    let mut before = 0u64;
    for f in missing(dir) {
        let part: PathBuf = dir.join(format!("{}.part", f.name));
        let this = AtomicU64::new(0);
        let r = std::thread::scope(|s| {
            let watch = s.spawn(|| {
                // (The whole download's count for the page: the files before this one and this one's.)
                while done.load(Relaxed) != u64::MAX {
                    done.store(before + this.load(Relaxed), Relaxed);
                    if this.load(Relaxed) >= f.size {
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
            });
            let r = crate::update::download(f.url, &part, f.size, &this);
            this.store(f.size, Relaxed);
            let _ = watch.join();
            r
        });
        r?;
        let got = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        let sha = dsconfig::sha::file_sha256(&part).map_err(|e| format!("reading the download: {e}"))?;
        if got != f.size || !sha.eq_ignore_ascii_case(f.sha256) {
            let _ = std::fs::remove_file(&part);
            return Err(format!("the download of {} is not NVIDIA's file as released", f.name));
        }
        let to = dir.join(f.name);
        if to.exists() {
            // (One appeared meanwhile, the player's own: it stays.)
            let _ = std::fs::remove_file(&part);
        } else {
            std::fs::rename(&part, &to).map_err(|e| format!("naming {}: {e}", f.name))?;
        }
        before += f.size;
        done.store(before, Relaxed);
    }
    Ok(())
}

pub fn tick(app: &mut App) {
    let Some(job) = &app.dlss.job else {
        unsafe { KillTimer(app.hwnd, TIMER) };
        return;
    };
    let r = job.result.lock().unwrap().take();
    let Some(r) = r else {
        app.set_status(&format!("Downloading NVIDIA's DLSS {}: {} of {} MB.", job.noun, job.done.load(Relaxed) / 1_000_000, (job.total + 500_000) / 1_000_000));
        return;
    };
    unsafe { KillTimer(app.hwnd, TIMER) };
    let noun = job.noun;
    app.dlss.job = None;
    let (is, were) = if noun == "file" { ("is", "was") } else { ("are", "were") };
    match r {
        Ok(()) => {
            crate::shaders::log(app, &format!("DLSS {noun}: downloaded and checked"));
            app.set_status(&format!("NVIDIA's DLSS {noun} {is} ready."));
            let text = match (app.running.is_some(), FG_OFFERED) {
                (true, true) => "DLSS is ready from the game's next start. Choose it in SETTINGS > PC, Anti-Aliasing, and Frame Generation under Graphics & Display.",
                (false, true) => "DLSS is ready. Choose it in the game's SETTINGS > PC tab, Anti-Aliasing, and Frame Generation under Graphics & Display.",
                (true, false) => "DLSS is ready from the game's next start. Then choose it in SETTINGS > PC, Anti-Aliasing.",
                (false, false) => "DLSS is ready. Choose it in the game's SETTINGS > PC tab, Anti-Aliasing.",
            };
            unsafe { ui::message(app.hwnd, text, crate::TITLE, MB_ICONINFORMATION | MB_OK) };
        }
        Err(e) => {
            crate::shaders::log(app, &format!("DLSS {noun}: not downloaded: {e}"));
            app.set_status(&format!("NVIDIA's DLSS {noun} {were} not downloaded."));
            let own = if FG_OFFERED { "nvngx_dlss.dll, nvngx_dlssg.dll and NvLowLatencyVk.dll" } else { "nvngx_dlss.dll" };
            let text = format!("NVIDIA's DLSS {noun} could not be downloaded: {e}.\n\nYou can copy your own {own} into the upscalers folder instead.");
            unsafe { ui::message(app.hwnd, &text, crate::TITLE, MB_ICONERROR | MB_OK) };
        }
    }
    refresh(app);
}
