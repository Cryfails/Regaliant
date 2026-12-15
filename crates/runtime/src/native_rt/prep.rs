//! Pipelines built ahead of time (NATIVE-DESIGN.md 8.1, the first core system's last part): the
//! programs the walk meets and the pipeline variants the executor makes are kept in the checkout's
//! local-data (`native-prep/`: each program's code, the game's own and so local-data only, and
//! `variants.txt`, a line a variant), and at the executor's start every variant kept is built on
//! the prebuild workers below the look-ahead's work (`exec::Prebuild`), so play takes its
//! pipelines built instead of waiting for them. `DS_NATIVE_PREP=0`: neither kept nor built.

use super::draws::PsState;
use super::shadow::{make_prog, Prog};
use ash::vk;
use rdna::translate::NumClass;
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::PathBuf;
use std::sync::OnceLock;

const MAGIC: u32 = u32::from_le_bytes(*b"NPR1");

struct Store {
    dir: PathBuf,
    /// Programs kept, by their identity (`shadow::prog_id`).
    progs: parking_lot::Mutex<HashSet<u64>>,
    /// Variants kept (their lines) and the file they are added to.
    lines: parking_lot::Mutex<(HashSet<String>, Option<std::fs::File>)>,
    /// Programs read back for the preparation (None: not readable).
    loaded: parking_lot::Mutex<HashMap<u64, Option<&'static Prog>>>,
}

static STORE: OnceLock<Store> = OnceLock::new();

/// Opens the store under `root` (the runtime's cache folder). Before it, nothing is kept.
pub fn open(root: PathBuf) {
    if std::env::var("DS_NATIVE_PREP").ok().as_deref() == Some("0") {
        return;
    }
    let dir = root.join("native-prep");
    if std::fs::create_dir_all(dir.join("programs")).is_err() {
        return;
    }
    let mut progs = HashSet::new();
    if let Ok(rd) = std::fs::read_dir(dir.join("programs")) {
        for e in rd.flatten() {
            let name = e.file_name();
            let name = name.to_string_lossy();
            if let Some(id) = name.strip_suffix(".prog").and_then(|h| u64::from_str_radix(h, 16).ok()) {
                progs.insert(id);
            }
        }
    }
    let path = dir.join("variants.txt");
    let lines: HashSet<String> = std::fs::read_to_string(&path).unwrap_or_default().lines().filter(|l| !l.is_empty()).map(|l| l.to_string()).collect();
    let file = std::fs::OpenOptions::new().create(true).append(true).open(&path).ok();
    crate::info!("native prep: {} programs and {} pipeline variants kept ({})", progs.len(), lines.len(), dir.display());
    let _ = STORE.set(Store { dir, progs: parking_lot::Mutex::new(progs), lines: parking_lot::Mutex::new((lines, file)), loaded: parking_lot::Mutex::new(HashMap::new()) });
}

pub fn on() -> bool {
    STORE.get().is_some()
}

/// A program met by the walk, kept unless it already is (`shadow::program`): its code as read.
/// (`exe`: kept as bit 8 of the kind's word, for the record: a kept program read back is told
/// the executable's by its hash, `shadow::exe_hashes`, as play tells it.)
pub(super) fn note_program(id: u64, kind: u8, exe: bool, user_sgprs: u16, words: &[u32]) {
    let Some(s) = STORE.get() else { return };
    if !s.progs.lock().insert(id) {
        return;
    }
    let mut w: Vec<u32> = Vec::with_capacity(words.len() + 4);
    w.extend_from_slice(&[MAGIC, kind as u32 | (exe as u32) << 8, user_sgprs as u32, words.len() as u32]);
    w.extend_from_slice(words);
    let b: Vec<u8> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
    // (Written on a thread of its own, below normal priority: a file a program at the walk's first
    // sight of it, every program for a new player, kept the walk's thread waiting for the disk.)
    static TX: OnceLock<Option<std::sync::Mutex<std::sync::mpsc::Sender<(u64, Vec<u8>)>>>> = OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::channel::<(u64, Vec<u8>)>();
        std::thread::Builder::new()
            .name("native-prep-notes".into())
            .spawn(move || {
                unsafe { windows_sys::Win32::System::Threading::SetThreadPriority(windows_sys::Win32::System::Threading::GetCurrentThread(), windows_sys::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL) };
                for (id, b) in rx {
                    write_program(id, &b);
                }
            })
            .ok()
            .map(|_| std::sync::Mutex::new(tx))
    });
    match tx {
        Some(tx) => {
            let _ = tx.lock().unwrap_or_else(|e| e.into_inner()).send((id, b));
        }
        None => write_program(id, &b),
    }
}

/// A kept program's file written (whole under another name, then renamed); forgotten when it
/// cannot be, so a later sight tries again.
fn write_program(id: u64, b: &[u8]) {
    let Some(s) = STORE.get() else { return };
    let path = s.dir.join("programs").join(format!("{id:016x}.prog"));
    let tmp = s.dir.join("programs").join(format!("{id:016x}.{:?}.tmp", std::thread::current().id()).replace(['(', ')'], ""));
    if std::fs::write(&tmp, b).is_err() || std::fs::rename(&tmp, &path).is_err() {
        let _ = std::fs::remove_file(&tmp);
        s.progs.lock().remove(&id);
    }
}

/// A kept program made again (decoded, analysed, its spec and layout as the walk makes them), once
/// a run; None when it is not kept or does not read.
pub(super) fn program(id: u64) -> Option<&'static Prog> {
    let s = STORE.get()?;
    if let Some(p) = s.loaded.lock().get(&id) {
        return *p;
    }
    let made = (|| -> Option<&'static Prog> {
        let b = std::fs::read(s.dir.join("programs").join(format!("{id:016x}.prog"))).ok()?;
        if b.len() % 4 != 0 || b.len() < 16 {
            return None;
        }
        let w: Vec<u32> = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if w[0] != MAGIC || w.len() != 4 + w[3] as usize {
            return None;
        }
        let (p, _) = make_prog(w[1] as u8, w[2] as u16, &w[4..], None).ok()?;
        // (A program whose code no longer gives its identity is not used: kept by another build.)
        if p.id != id {
            return None;
        }
        Some(&*Box::leak(Box::new(p)))
    })();
    s.loaded.lock().insert(id, made);
    made
}

/// A pipeline variant: what its key and its specs are made of (`exec::cs_spec`, `exec::gfx_specs_of`).
#[derive(Clone)]
pub(super) enum Variant {
    Cs { prog: u64, wave64: bool, local: [u32; 3], rsrc2: u32, classes: Vec<(usize, NumClass)>, batched: bool },
    /// `batched`: a draw joined with user words of its own (`Spec::batched`, `exec::Front::join_items`;
    /// written as a tenth word `b` only then, so the lines kept before it read as they were).
    Gfx { vs: u64, ps: Option<u64>, vclasses: Vec<(usize, NumClass)>, pclasses: Vec<(usize, NumClass)>, desc: ::native::exec::GfxDesc, ps_state: PsState, vs_wave64: bool, base_instance: Option<u16>, batched: bool },
}

/// The compute programs the title made in the last run (`made-cs.txt` beside the variants, an
/// identity in hex a line), read once at the first call, before this run's are saved over them:
/// the next form of the preparation in play starts the kept compute variants of these at the
/// executor's start and the others at their making (NATIVE-DESIGN.md 11).
pub(super) fn last_made_cs() -> &'static HashSet<u64> {
    static LAST: OnceLock<HashSet<u64>> = OnceLock::new();
    LAST.get_or_init(|| {
        let Some(s) = STORE.get() else { return HashSet::new() };
        std::fs::read_to_string(s.dir.join("made-cs.txt")).unwrap_or_default().lines().filter_map(|l| u64::from_str_radix(l.trim(), 16).ok()).collect()
    })
}

/// This run's made compute programs saved for the next run (`last_made_cs`): whole under another
/// name, then renamed.
pub(super) fn save_made_cs(ids: &[u64]) {
    let Some(s) = STORE.get() else { return };
    let _ = last_made_cs();
    let mut v = ids.to_vec();
    v.sort_unstable();
    let text: String = v.iter().map(|id| format!("{id:016x}\n")).collect();
    let tmp = s.dir.join("made-cs.txt.tmp");
    if std::fs::write(&tmp, text).is_ok() {
        let _ = std::fs::rename(&tmp, s.dir.join("made-cs.txt"));
    }
}

/// The draws' programs (vertex and pixel stages) the title made in the last run
/// (`made-gfx.txt`, as `last_made_cs`): the kept graphics variants whose stages' programs are all
/// among them start at the executor's start, the others once the title makes them.
pub(super) fn last_made_gfx() -> &'static HashSet<u64> {
    static LAST: OnceLock<HashSet<u64>> = OnceLock::new();
    LAST.get_or_init(|| {
        let Some(s) = STORE.get() else { return HashSet::new() };
        std::fs::read_to_string(s.dir.join("made-gfx.txt")).unwrap_or_default().lines().filter_map(|l| u64::from_str_radix(l.trim(), 16).ok()).collect()
    })
}

/// This run's made draws' programs saved for the next run (`last_made_gfx`).
pub(super) fn save_made_gfx(ids: &[u64]) {
    let Some(s) = STORE.get() else { return };
    let _ = last_made_gfx();
    let mut v = ids.to_vec();
    v.sort_unstable();
    let text: String = v.iter().map(|id| format!("{id:016x}\n")).collect();
    let tmp = s.dir.join("made-gfx.txt.tmp");
    if std::fs::write(&tmp, text).is_ok() {
        let _ = std::fs::rename(&tmp, s.dir.join("made-gfx.txt"));
    }
}

/// This run's made programs (`shadow::made_cs_ids`, `made_gfx_ids`) saved for the next run when
/// they grew since the last save, on a thread of their own: at the walk's census and every 1,800
/// of the executor's flips (`exec::Run`), so a player's runs, which have no census, keep them too.
/// (Before 2026-12-07 evening only the census saved them: a player's next run had no record.)
pub(super) fn save_made_later() {
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static SAVED: [AtomicUsize; 2] = [AtomicUsize::new(0), AtomicUsize::new(0)];
    if STORE.get().is_none() {
        return;
    }
    let (cs, g) = (super::shadow::made_cs_ids(), super::shadow::made_gfx_ids());
    let grew = (cs.len() != SAVED[0].swap(cs.len(), Relaxed), g.len() != SAVED[1].swap(g.len(), Relaxed));
    if grew == (false, false) {
        return;
    }
    // (One save at a time: they share their files' temporary names.)
    static WRITING: parking_lot::Mutex<()> = parking_lot::const_mutex(());
    let _ = std::thread::Builder::new().name("native-prep-made".into()).spawn(move || {
        let _g = WRITING.lock();
        if grew.0 {
            save_made_cs(&cs);
        }
        if grew.1 {
            save_made_gfx(&g);
        }
    });
}

/// A variant the executor made, kept unless it already is.
pub(super) fn note(v: &Variant) {
    let Some(s) = STORE.get() else { return };
    let line = encode(v);
    let mut g = s.lines.lock();
    if g.0.contains(&line) {
        return;
    }
    if let Some(f) = g.1.as_mut() {
        let _ = writeln!(f, "{line}");
    }
    g.0.insert(line);
}

/// The variants kept (the ones that read).
pub(super) fn variants() -> Vec<Variant> {
    let Some(s) = STORE.get() else { return Vec::new() };
    let g = s.lines.lock();
    let mut v: Vec<Variant> = g.0.iter().filter_map(|l| decode(l)).collect();
    // (Compute first, then by program: a stable order, programs read back once each.)
    v.sort_by_key(|x| match x {
        Variant::Cs { prog, .. } => (0, *prog),
        Variant::Gfx { vs, .. } => (1, *vs),
    });
    v
}

fn class_char(c: NumClass) -> char {
    match c {
        NumClass::Float => 'f',
        NumClass::Uint => 'u',
        NumClass::Sint => 's',
    }
}

fn enc_classes(c: &[(usize, NumClass)]) -> String {
    if c.is_empty() {
        return "-".into();
    }
    c.iter().map(|&(r, k)| format!("{r}.{}", class_char(k))).collect::<Vec<_>>().join(",")
}

fn dec_classes(s: &str) -> Option<Vec<(usize, NumClass)>> {
    if s == "-" {
        return Some(Vec::new());
    }
    s.split(',')
        .map(|x| {
            let (r, k) = x.split_once('.')?;
            let k = match k {
                "f" => NumClass::Float,
                "u" => NumClass::Uint,
                "s" => NumClass::Sint,
                _ => return None,
            };
            Some((r.parse().ok()?, k))
        })
        .collect()
}

fn join<T: std::fmt::Display>(x: &[T]) -> String {
    x.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")
}

fn enc_desc(d: &::native::exec::GfxDesc) -> String {
    let colors: Vec<i32> = d.colors.iter().map(|f| f.as_raw()).collect();
    format!("{};{};{};{};{};{};{}", join(&colors), d.depth.as_raw(), join(&d.blend), join(&d.masks), d.topology_class, d.depth_clamp as u8, d.rect as u8)
}

fn nums<T: std::str::FromStr, const N: usize>(s: &str) -> Option<[T; N]> {
    let v: Vec<T> = s.split(',').map(|x| x.parse().ok()).collect::<Option<Vec<T>>>()?;
    v.try_into().ok()
}

fn dec_desc(s: &str) -> Option<::native::exec::GfxDesc> {
    let p: Vec<&str> = s.split(';').collect();
    if p.len() != 7 {
        return None;
    }
    let colors: [i32; 8] = nums(p[0])?;
    Some(::native::exec::GfxDesc {
        colors: colors.map(vk::Format::from_raw),
        depth: vk::Format::from_raw(p[1].parse().ok()?),
        blend: nums(p[2])?,
        masks: nums(p[3])?,
        topology_class: p[4].parse().ok()?,
        depth_clamp: p[5] == "1",
        rect: p[6] == "1",
    })
}

fn enc_ps(p: &PsState) -> String {
    let inputs = if p.inputs.is_empty() { "-".to_string() } else { p.inputs.iter().map(|&(a, f, d)| format!("{a}:{}:{}", f as u8, d.map_or("-".to_string(), |x| x.to_string()))).collect::<Vec<_>>().join("|") };
    let mrt = p.mrt.iter().map(|&(e, c)| format!("{e}:{c}")).collect::<Vec<_>>().join(",");
    format!("{inputs};{};{mrt};{};{};{}", p.input_addr, p.early as u8, p.early_ok as u8, p.wave64 as u8)
}

fn dec_ps(s: &str) -> Option<PsState> {
    let p: Vec<&str> = s.split(';').collect();
    if p.len() != 6 {
        return None;
    }
    let inputs = if p[0] == "-" {
        Vec::new()
    } else {
        p[0].split('|')
            .map(|x| {
                let v: Vec<&str> = x.split(':').collect();
                if v.len() != 3 {
                    return None;
                }
                Some((v[0].parse().ok()?, v[1] == "1", if v[2] == "-" { None } else { Some(v[2].parse().ok()?) }))
            })
            .collect::<Option<Vec<_>>>()?
    };
    let mrt: Vec<(u8, u8)> = p[2]
        .split(',')
        .map(|x| {
            let (e, c) = x.split_once(':')?;
            Some((e.parse().ok()?, c.parse().ok()?))
        })
        .collect::<Option<Vec<_>>>()?;
    Some(PsState { inputs, input_addr: p[1].parse().ok()?, mrt: mrt.try_into().ok()?, early: p[3] == "1", early_ok: p[4] == "1", wave64: p[5] == "1" })
}

fn encode(v: &Variant) -> String {
    match v {
        Variant::Cs { prog, wave64, local, rsrc2, classes, batched } => {
            format!("c {prog:016x} {} {} {} {} {rsrc2:x} {} {}", *wave64 as u8, local[0], local[1], local[2], *batched as u8, enc_classes(classes))
        }
        Variant::Gfx { vs, ps, vclasses, pclasses, desc, ps_state, vs_wave64, base_instance, batched } => format!(
            "g {vs:016x} {} {} {} {} {} {} {}{}",
            ps.map_or("-".to_string(), |p| format!("{p:016x}")),
            enc_classes(vclasses),
            enc_classes(pclasses),
            enc_desc(desc),
            enc_ps(ps_state),
            *vs_wave64 as u8,
            base_instance.map_or("-".to_string(), |b| b.to_string()),
            if *batched { " b" } else { "" }
        ),
    }
}

fn decode(l: &str) -> Option<Variant> {
    let t: Vec<&str> = l.split(' ').collect();
    let hex = |s: &str| u64::from_str_radix(s, 16).ok();
    match t.first()? {
        &"c" if t.len() == 9 => Some(Variant::Cs {
            prog: hex(t[1])?,
            wave64: t[2] == "1",
            local: [t[3].parse().ok()?, t[4].parse().ok()?, t[5].parse().ok()?],
            rsrc2: u32::from_str_radix(t[6], 16).ok()?,
            batched: t[7] == "1",
            classes: dec_classes(t[8])?,
        }),
        &"g" if t.len() == 9 || (t.len() == 10 && t[9] == "b") => Some(Variant::Gfx {
            vs: hex(t[1])?,
            ps: if t[2] == "-" { None } else { Some(hex(t[2])?) },
            vclasses: dec_classes(t[3])?,
            pclasses: dec_classes(t[4])?,
            desc: dec_desc(t[5])?,
            ps_state: dec_ps(t[6])?,
            vs_wave64: t[7] == "1",
            base_instance: if t[8] == "-" { None } else { Some(t[8].parse().ok()?) },
            batched: t.len() == 10,
        }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variants_read_back_as_written() {
        let desc = ::native::exec::GfxDesc { colors: [vk::Format::R8G8B8A8_UNORM, vk::Format::UNDEFINED, vk::Format::R16G16B16A16_SFLOAT, vk::Format::UNDEFINED, vk::Format::UNDEFINED, vk::Format::UNDEFINED, vk::Format::UNDEFINED, vk::Format::UNDEFINED], depth: vk::Format::D32_SFLOAT_S8_UINT, blend: [0x4000_0000, 1, 2, 3, 4, 5, 6, 0xFFFF_FFFF], masks: [15, 0, 7, 0, 0, 0, 0, 1], topology_class: 2, depth_clamp: true, rect: false };
        let ps_state = PsState { inputs: vec![(0, false, None), (3, true, Some(2))], input_addr: 0x22, mrt: [(4, 0), (0, 0), (9, 1), (0, 0), (0, 0), (0, 0), (0, 0), (0, 2)], early: true, early_ok: false, wave64: true };
        let vs = vec![
            Variant::Cs { prog: 0x0123_4567_89ab_cdef, wave64: true, local: [64, 1, 1], rsrc2: 0x8c, classes: vec![(0, NumClass::Float), (3, NumClass::Uint)], batched: false },
            Variant::Cs { prog: 1, wave64: false, local: [8, 8, 1], rsrc2: 0, classes: Vec::new(), batched: true },
            Variant::Gfx { vs: 5, ps: Some(0xffff_0000_ffff_0000), vclasses: Vec::new(), pclasses: vec![(1, NumClass::Sint)], desc, ps_state: ps_state.clone(), vs_wave64: false, base_instance: Some(3), batched: false },
            Variant::Gfx { vs: 7, ps: Some(9), vclasses: Vec::new(), pclasses: vec![(1, NumClass::Uint)], desc, ps_state: ps_state.clone(), vs_wave64: false, base_instance: Some(2), batched: true },
            Variant::Gfx { vs: 6, ps: None, vclasses: vec![(2, NumClass::Float)], pclasses: Vec::new(), desc, ps_state: PsState { inputs: Vec::new(), ..ps_state }, vs_wave64: true, base_instance: None, batched: false },
        ];
        for v in &vs {
            let l = encode(v);
            let back = decode(&l).expect("decodes");
            assert_eq!(encode(&back), l);
        }
    }
}
