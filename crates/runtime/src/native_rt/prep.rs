//! Installation-local shader object forms and learned pipeline recipes. Recipes retain both
//! the initial request and the form that served it. Only the code references and inputs are
//! durable. Vulkan handles belong to the live device. `DS_NATIVE_PREP=0` disables this catalog.

use super::draws::PsState;
use super::shadow::{make_prog, Prog};
use ash::vk;
use rdna::translate::NumClass;
use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

const MAGIC: u32 = u32::from_le_bytes(*b"NPR1");
const MAX_INDEX: usize = 16 << 20;
const MAX_PROGRAM: usize = 2 << 20;
pub(super) const MAX_RECIPES: usize = 32_768;
const MAX_ROW: usize = 8_192;

struct Store {
    dir: PathBuf,
    /// Programs kept, by their identity (`shadow::prog_id`).
    progs: parking_lot::Mutex<HashSet<u64>>,
    catalog: parking_lot::Mutex<Catalog>,
    seed: SeedIndex,
    code_bytes: parking_lot::RwLock<HashMap<u64, usize>>,
    wake_writer: std::sync::mpsc::SyncSender<()>,
    /// Programs read back for the preparation (None: not readable).
    loaded: parking_lot::Mutex<HashMap<u64, Option<&'static Prog>>>,
}

static STORE: OnceLock<Store> = OnceLock::new();

/// Opens the store under `root` (the runtime's cache folder). Before it, nothing is kept.
pub fn open(root: PathBuf) {
    if STORE.get().is_some() || std::env::var("DS_NATIVE_PREP").ok().as_deref() == Some("0") {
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
    let legacy: HashSet<Variant> = read_text(&dir.join("variants.txt"), MAX_INDEX)
        .unwrap_or_default()
        .lines()
        .filter_map(decode)
        .take(MAX_RECIPES)
        .collect();
    let recipes = read_recipes(&dir);
    let seed = SeedIndex::open(&dir);
    let mut code_bytes = seed.code_bytes.clone();
    for v in legacy.iter().chain(recipes.keys().flat_map(|(r, s)| std::iter::once(r).chain(s.iter()))) {
        for id in v.programs().into_iter().flatten() {
            if let std::collections::hash_map::Entry::Vacant(entry) = code_bytes.entry(id) {
                if let Ok(meta) = std::fs::metadata(dir.join("programs").join(format!("{id:016x}.prog"))) {
                    let bytes = meta.len().min(MAX_PROGRAM as u64) as usize;
                    entry.insert(bytes.saturating_sub(16));
                }
            }
        }
    }
    let (wake_writer, rx) = std::sync::mpsc::sync_channel(1);
    crate::info!("native prep: {} programs, {} pipeline recipes and {} object forms kept ({})", progs.len(), recipes.len(), seed.len(), dir.display());
    let catalog = Catalog { legacy, next: recipes, ..Catalog::default() };
    if STORE.set(Store { dir, progs: parking_lot::Mutex::new(progs), catalog: parking_lot::Mutex::new(catalog), seed, code_bytes: parking_lot::RwLock::new(code_bytes), wake_writer, loaded: parking_lot::Mutex::new(HashMap::new()) }).is_ok() {
        let _ = std::thread::Builder::new().name("native-prep-recipes".into()).spawn(move || recipe_writer(&rx));
    }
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
    let Some(b) = program_blob(kind, exe, user_sgprs, words) else {
        s.progs.lock().remove(&id);
        return;
    };
    // (Written on a thread of its own, below normal priority: a file a program at the walk's first
    // sight of it, every program for a new player, kept the walk's thread waiting for the disk.)
    static TX: OnceLock<Option<std::sync::mpsc::SyncSender<(u64, Vec<u8>)>>> = OnceLock::new();
    let tx = TX.get_or_init(|| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<(u64, Vec<u8>)>(128);
        std::thread::Builder::new()
            .name("native-prep-notes".into())
            .spawn(move || {
                unsafe { windows_sys::Win32::System::Threading::SetThreadPriority(windows_sys::Win32::System::Threading::GetCurrentThread(), windows_sys::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL) };
                for (id, b) in rx {
                    write_program(id, &b);
                }
            })
            .ok()
            .map(|_| tx)
    });
    if tx.as_ref().is_none_or(|tx| tx.try_send((id, b)).is_err()) {
        s.progs.lock().remove(&id);
    }
}

fn program_blob(kind: u8, exe: bool, user_sgprs: u16, words: &[u32]) -> Option<Vec<u8>> {
    if kind > 2 || words.is_empty() || words.len() > MAX_PROGRAM / 4 - 4 {
        return None;
    }
    let mut bytes = Vec::with_capacity((words.len() + 4) * 4);
    for word in [MAGIC, kind as u32 | (exe as u32) << 8, user_sgprs as u32, words.len() as u32].iter().chain(words) {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    Some(bytes)
}

/// A kept program's file written (whole under another name, then renamed); forgotten when it
/// cannot be, so a later sight tries again.
fn write_program(id: u64, b: &[u8]) {
    let Some(s) = STORE.get() else { return };
    let path = s.dir.join("programs").join(format!("{id:016x}.prog"));
    if atomic_write(&path, b).is_err() {
        s.progs.lock().remove(&id);
    } else {
        s.code_bytes.write().insert(id, b.len().saturating_sub(16));
    }
}

/// Called by offline preparation, including marker hits. The index is emitted only after the
/// referenced code has been saved. The game-side writer uses the same code file format.
pub(super) fn seed_dir(root: &Path) -> Option<PathBuf> {
    if std::env::var("DS_NATIVE_PREP").ok().as_deref() == Some("0") {
        return None;
    }
    let dir = root.join("native-prep");
    std::fs::create_dir_all(dir.join("programs")).ok()?;
    Some(dir)
}

pub(super) fn seed_program(dir: &Path, id: u64, kind: u8, exe: bool, user_sgprs: u16, words: &[u32]) -> bool {
    let path = dir.join("programs").join(format!("{id:016x}.prog"));
    if read_code(&path, Some(kind)).is_some_and(|(_, sgprs, old)| sgprs == user_sgprs && old == words) {
        return true;
    }
    let Some(bytes) = program_blob(kind, exe, user_sgprs, words) else { return false };
    if atomic_write(&path, &bytes).is_err() {
        return false;
    }
    true
}

fn read_code(path: &Path, expected_stage: Option<u8>) -> Option<(u8, u16, Vec<u32>)> {
    let mut b = Vec::new();
    std::fs::File::open(path).ok()?.take((MAX_PROGRAM + 1) as u64).read_to_end(&mut b).ok()?;
    let chunks = b.chunks_exact(4);
    if !chunks.remainder().is_empty() || !(20..=MAX_PROGRAM).contains(&b.len()) {
        return None;
    }
    let mut words = chunks.map(|c| u32::from_le_bytes(c.try_into().unwrap()));
    if words.next()? != MAGIC {
        return None;
    }
    // Bit 8 records executable origin. As in play, make_prog recovers it by hash.
    let kind = u8::try_from(words.next()? & !(1 << 8)).ok()?;
    let user_sgprs = u16::try_from(words.next()?).ok()?;
    if kind > 2 || expected_stage.is_some_and(|stage| stage != kind) || words.next()? as usize != words.len() {
        return None;
    }
    Some((kind, user_sgprs, words.collect()))
}

/// Read and verify a code reference on a worker. Speculative decodes can be dropped with their
/// jobs and do not add to the live program arena.
pub(super) fn read_program(id: u64, expected_stage: Option<u8>) -> Option<Prog> {
    let s = STORE.get()?;
    let (kind, user_sgprs, words) = read_code(&s.dir.join("programs").join(format!("{id:016x}.prog")), expected_stage)?;
    let (p, _) = make_prog(kind, user_sgprs, &words, None).ok()?;
    (p.id == id).then_some(p)
}

pub(super) fn code_bytes(id: u64) -> Option<usize> {
    let s = STORE.get()?;
    s.code_bytes.read().get(&id).copied()
}

/// A kept program made again (decoded, analysed, its spec and layout as the walk makes them), once
/// a run; None when it is not kept or does not read.
pub(super) fn program(id: u64) -> Option<&'static Prog> {
    let s = STORE.get()?;
    if let Some(p) = s.loaded.lock().get(&id) {
        return *p;
    }
    let p = read_program(id, None)?;
    let mut loaded = s.loaded.lock();
    *loaded.entry(id).or_insert_with(|| Some(&*Box::leak(Box::new(p))))
}

/// A pipeline variant: what its key and its specs are made of (`exec::cs_spec`, `exec::gfx_specs_of`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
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

impl Variant {
    pub(super) fn programs(&self) -> [Option<u64>; 2] {
        match self {
            Self::Cs { prog, .. } => [Some(*prog), None],
            Self::Gfx { vs, ps, .. } => [Some(*vs), *ps],
        }
    }
}

/// One object form. Stage forms are independent and can only warm a library. They do not
/// assert a vertex/pixel pairing or attachment state.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(super) enum Seed {
    Compute { prog: u64, wave64: bool, local: [u32; 3], rsrc2: u32 },
    Vertex { prog: u64, base_instance: Option<u16>, rect: bool, clamp: bool },
    Pixel { prog: u64, state: PsState },
}

impl Seed {
    pub(super) fn program(&self) -> u64 {
        match self {
            Self::Compute { prog, .. } | Self::Vertex { prog, .. } | Self::Pixel { prog, .. } => *prog,
        }
    }

    pub(super) fn compute(&self) -> Option<Variant> {
        let Self::Compute { prog, wave64, local, rsrc2 } = *self else { return None };
        Some(Variant::Cs { prog, wave64, local, rsrc2, classes: Vec::new(), batched: false })
    }
}

#[derive(Default)]
struct SeedIndex {
    by_program: HashMap<u64, Vec<Seed>>,
    code_bytes: HashMap<u64, usize>,
}

impl SeedIndex {
    fn open(dir: &Path) -> Self {
        let mut index = Self::default();
        for name in ["compute-objects.txt", "graphics-objects.txt"] {
            for (form, bytes) in object_rows(dir, name) {
                let id = form.program();
                index.code_bytes.entry(id).and_modify(|old| *old = (*old).max(bytes)).or_insert(bytes);
                index.by_program.entry(id).or_default().push(form);
            }
        }
        index
    }

    fn len(&self) -> usize {
        self.by_program.values().map(Vec::len).sum()
    }
}

pub(super) fn seeds(id: u64) -> &'static [Seed] {
    STORE.get().and_then(|s| s.seed.by_program.get(&id)).map_or(&[], Vec::as_slice)
}

fn object_rows(dir: &Path, name: &str) -> HashMap<Seed, usize> {
    read_index(dir, name, "objects")
        .unwrap_or_default()
        .lines()
        .filter_map(|line| {
            let (bytes, form) = line.split_once('\t')?;
            let bytes = bytes.parse().ok()?;
            (1..=MAX_PROGRAM).contains(&bytes).then_some(())?;
            Some((dec_seed(form)?, bytes))
        })
        .collect()
}

/// Only offline preparation calls this, after the workers finish. Keep the other preparation
/// part intact and merge earlier rows when a run stops after producing only some of its forms.
pub(super) fn save_seeds(dir: &Path, compute: bool, rows: impl IntoIterator<Item = (Seed, usize)>, partial: bool) {
    let name = if compute { "compute-objects.txt" } else { "graphics-objects.txt" };
    let mut forms = if partial { object_rows(dir, name) } else { HashMap::new() };
    forms.extend(rows);
    let mut lines: Vec<_> = forms.into_iter().map(|(form, bytes)| format!("{bytes}\t{}", enc_seed(&form))).collect();
    lines.sort_unstable();
    if let Err(e) = write_index(dir, name, "objects", &lines) {
        crate::warn!("native prep: cannot save the shader object index: {e}");
    }
}

/// Timing in this install's prior runs. A pair becomes eligible when its later stage arrives.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Need {
    pub(super) from_start: Option<Duration>,
    pub(super) after_assets: Option<Duration>,
}

impl Need {
    /// An asset-relative prediction only applies when every required shader is active.
    pub(super) fn deadline(self, boot: Instant, latest: Option<Instant>, optional: bool) -> Option<Instant> {
        if optional {
            return None;
        }
        latest.and_then(|at| at.checked_add(self.after_assets?))
            .or_else(|| boot.checked_add(self.from_start?))
    }

    fn earliest(self, other: Self) -> Self {
        let min = |a, b| match (a, b) {
            (Some(a), Some(b)) => Some(std::cmp::min(a, b)),
            (a, b) => a.or(b),
        };
        Self { from_start: min(self.from_start, other.from_start), after_assets: min(self.after_assets, other.after_assets) }
    }
}

type Observation = (Variant, Option<Variant>);
type Observations = HashMap<Observation, Need>;

#[derive(Default)]
struct Catalog {
    legacy: HashSet<Variant>,
    /// This boot's prediction baseline plus any new observations. Only the writer touches disk.
    next: Observations,
    dirty: Observations,
    first: HashSet<Observation>,
    start: Option<Instant>,
    active: HashMap<u64, Instant>,
}

impl Catalog {
    fn record(&mut self, requested: &Variant, served: Option<&Variant>, now: Instant) -> bool {
        let key = (requested.clone(), served.cloned());
        if self.first.len() >= MAX_RECIPES || !self.first.insert(key.clone()) {
            return false;
        }
        let latest_asset = requested.programs().into_iter().flatten().try_fold(None, |latest, id| {
            let at = self.active.get(&id).copied()?;
            Some(Some(latest.map_or(at, |other: Instant| other.max(at))))
        }).flatten();
        let need = Need {
            from_start: self.start.map(|t| now.saturating_duration_since(t)),
            after_assets: latest_asset.map(|t| now.saturating_duration_since(t)),
        };
        let merged = self.next.get(&key).map_or(need, |old| old.earliest(need));
        if self.next.get(&key) == Some(&merged) {
            return false;
        }
        self.dirty.insert(key.clone(), merged);
        merge_recipe(&mut self.next, key, merged);
        true
    }
}

pub(super) fn start_clock(now: Instant) -> Instant {
    if let Some(s) = STORE.get() {
        return *s.catalog.lock().start.get_or_insert(now);
    }
    now
}

pub(super) fn activate(id: u64, now: Instant) {
    if let Some(s) = STORE.get() {
        let mut catalog = s.catalog.lock();
        if let Some(at) = catalog.active.get_mut(&id) {
            *at = (*at).min(now);
        } else if catalog.active.len() < MAX_RECIPES * 2 {
            catalog.active.insert(id, now);
        }
    }
}

pub(super) fn activation(id: u64) -> Option<Instant> {
    STORE.get()?.catalog.lock().active.get(&id).copied()
}

/// Call on the first encounter of the requested/served pair. Saving and serialization are
/// off the caller's thread. Multiple notes share one wakeup and one replacement of the file.
pub(super) fn note_use(requested: &Variant, served: Option<&Variant>, now: Instant) -> bool {
    let Some(s) = STORE.get() else { return false };
    let mut catalog = s.catalog.lock();
    let before = catalog.first.len();
    let dirty = catalog.record(requested, served, now);
    let first_pair = catalog.first.len() != before;
    drop(catalog);
    if dirty {
        let _ = s.wake_writer.try_send(());
    }
    first_pair
}

/// Fold observations before ordering. The same pipeline can be both a request and
/// another request's served form. Neither wall time nor map order enters its key.
fn catalog_forms(catalog: &Catalog) -> HashMap<Variant, (Need, bool)> {
    let mut forms: HashMap<_, _> = catalog.legacy.iter().map(|v| (v.clone(), (Need::default(), true))).collect();
    for ((requested, served), &need) in &catalog.next {
        let forms_to_add = std::iter::once((requested, false)).chain(served.iter().map(|served| (served, requested != served)));
        for (form, optional) in forms_to_add {
            let entry = forms.entry(form.clone()).or_insert((need, optional));
            entry.0 = entry.0.earliest(need);
            entry.1 &= optional;
        }
    }
    forms
}

/// Snapshot before this run learns anything. Give served forms their real first
/// use too. Never combine stages or infer formats from a different recipe.
fn graphics_order(forms: HashMap<Variant, (Need, bool)>) -> Vec<Variant> {
    let mut rows: Vec<_> = forms.into_iter().filter(|(v, _)| matches!(v, Variant::Gfx { .. })).collect();
    rows.sort_by_cached_key(|(v, (need, alternative))| (need.from_start.unwrap_or(Duration::MAX), *alternative, encode(v)));
    rows.into_iter().map(|(v, _)| v).collect()
}

pub(super) fn recorded_graphics() -> Vec<Variant> {
    let Some(s) = STORE.get() else { return Vec::new() };
    let forms = catalog_forms(&s.catalog.lock());
    graphics_order(forms)
}

/// Compute and graphics both need the served form at the original request's
/// first use. Keep the offline order independent of the in-play policy.
pub(super) fn predictions() -> Vec<(Variant, Need, bool)> {
    ordered_forms(true)
}

fn ordered_forms(in_play: bool) -> Vec<(Variant, Need, bool)> {
    let Some(s) = STORE.get() else { return Vec::new() };
    let forms = catalog_forms(&s.catalog.lock());
    order_predictions(forms, in_play)
}

fn order_predictions(forms: HashMap<Variant, (Need, bool)>, in_play: bool) -> Vec<(Variant, Need, bool)> {
    let mut ordered: Vec<_> = forms.into_iter().map(|(form, (mut need, optional))| {
        if in_play {
            need.after_assets = Some(Duration::ZERO);
            (form, need, false)
        } else {
            (form, need, optional)
        }
    }).collect();
    ordered.sort_by_cached_key(|(form, need, optional)| (*optional, need.from_start.unwrap_or(Duration::MAX), need.after_assets.unwrap_or(Duration::MAX), encode(form)));
    ordered
}

/// Used by the offline coverage reports and the original preparation entry point.
pub(super) fn variants() -> Vec<Variant> {
    ordered_forms(false).into_iter().map(|(form, _, _)| form).collect()
}

fn recipe_writer(rx: &std::sync::mpsc::Receiver<()>) {
    let Some(s) = STORE.get() else { return };
    unsafe { windows_sys::Win32::System::Threading::SetThreadPriority(windows_sys::Win32::System::Threading::GetCurrentThread(), windows_sys::Win32::System::Threading::THREAD_PRIORITY_BELOW_NORMAL) };
    while rx.recv().is_ok() {
        // Coalesce startup bursts and sustained play without delaying a busy stream forever.
        std::thread::sleep(Duration::from_millis(500));
        let dirty = std::mem::take(&mut s.catalog.lock().dirty);
        if dirty.is_empty() {
            continue;
        }
        if let Err(e) = save_recipes(&s.dir, &dirty) {
            let mut catalog = s.catalog.lock();
            for (key, need) in dirty {
                merge_recipe(&mut catalog.dirty, key, need);
            }
            crate::warn!("native prep: cannot save the pipeline recipe index: {e}");
        }
    }
}

fn merge_recipe(recipes: &mut Observations, key: Observation, need: Need) {
    recipes.entry(key).and_modify(|old| *old = old.earliest(need)).or_insert(need);
}

const RECIPE_FILE: &str = "recipes.txt";

fn read_recipes(dir: &Path) -> Observations {
    let mut recipes = Observations::new();
    for (key, need) in read_index(dir, RECIPE_FILE, "recipes").unwrap_or_default().lines().filter_map(dec_recipe).take(MAX_RECIPES) {
        merge_recipe(&mut recipes, key, need);
    }
    recipes
}

fn save_recipes(dir: &Path, dirty: &Observations) -> std::io::Result<()> {
    // Two games can train the same install. Merge with the on-disk catalog under a writer lock;
    // readers see a complete old or new snapshot. The lister never takes this lock.
    let guard = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(dir.join("recipe-writer.lock"))?;
    guard.lock()?;
    let mut all = read_recipes(dir);
    for (key, &need) in dirty {
        merge_recipe(&mut all, key.clone(), need);
    }
    let mut rows: Vec<_> = all.iter().map(|((requested, served), need)| (need.from_start.unwrap_or(Duration::MAX), enc_recipe(requested, served.as_ref(), *need))).collect();
    rows.sort_unstable();
    write_index(dir, RECIPE_FILE, "recipes", &rows.into_iter().take(MAX_RECIPES).map(|(_, row)| row).collect::<Vec<_>>())
}

fn read_text(path: &Path, limit: usize) -> Option<String> {
    let mut text = String::new();
    std::fs::File::open(path).ok()?.take((limit + 1) as u64).read_to_string(&mut text).ok()?;
    (text.len() <= limit).then_some(text)
}

fn index_header(kind: &str) -> String {
    format!("native-prep {kind} 1 {}", rdna::SOURCE_HASH)
}

fn checksum(body: &str) -> u64 {
    let mut key = ::native::store::Key::new(b"native-prep index");
    key.bytes(body.as_bytes());
    key.get()
}

fn index_body<'a>(text: &'a str, kind: &str) -> Option<&'a str> {
    let (header, body) = text.split_once('\n')?;
    let (version, digest) = header.rsplit_once(' ')?;
    (version == index_header(kind) && u64::from_str_radix(digest, 16).ok()? == checksum(body)).then_some(body)
}

fn read_index(dir: &Path, name: &str, kind: &str) -> Option<String> {
    let data = read_text(&dir.join(name), MAX_INDEX)?;
    Some(index_body(&data, kind)?.to_owned())
}

fn write_index(dir: &Path, name: &str, kind: &str, lines: &[String]) -> std::io::Result<()> {
    let mut body = String::new();
    for line in lines.iter().filter(|line| line.len() <= MAX_ROW) {
        if body.len() + line.len() + 1 > MAX_INDEX - 256 {
            break;
        }
        body.push_str(line);
        body.push('\n');
    }
    let header = format!("{} {:016x}\n", index_header(kind), checksum(&body));
    atomic_write_parts(&dir.join(name), &[header.as_bytes(), body.as_bytes()])
}

fn atomic_write(path: &Path, data: &[u8]) -> std::io::Result<()> {
    atomic_write_parts(path, &[data])
}

fn atomic_write_parts(path: &Path, parts: &[&[u8]]) -> std::io::Result<()> {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let tmp = path.with_extension(format!("{}-{}.tmp", std::process::id(), COUNTER.fetch_add(1, Relaxed)));
    let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
    let result = (|| {
        for part in parts {
            file.write_all(part)?;
        }
        drop(file);
        std::fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

fn enc_seed(seed: &Seed) -> String {
    match seed {
        Seed::Compute { .. } => encode(&seed.compute().unwrap()),
        Seed::Vertex { prog, base_instance, rect, clamp } => format!("v {prog:016x} {} {} {}", base_instance.map_or("-".into(), |v| v.to_string()), *rect as u8, *clamp as u8),
        Seed::Pixel { prog, state } => format!("p {prog:016x} {}", enc_ps(state)),
    }
}

fn dec_seed(line: &str) -> Option<Seed> {
    let head = line.split(' ').next()?;
    if head == "c" {
        let Variant::Cs { prog, wave64, local, rsrc2, classes, batched } = decode(line)? else { return None };
        return (!batched && classes.is_empty()).then_some(Seed::Compute { prog, wave64, local, rsrc2 });
    }
    let parts: Vec<_> = line.split(' ').collect();
    match parts.as_slice() {
        ["v", id, base, rect, clamp] => Some(Seed::Vertex { prog: u64::from_str_radix(id, 16).ok()?, base_instance: dec_slot(base)?, rect: bit(rect)?, clamp: bit(clamp)? }),
        ["p", id, state] => Some(Seed::Pixel { prog: u64::from_str_radix(id, 16).ok()?, state: dec_ps(state)? }),
        _ => None,
    }
}

fn enc_recipe(requested: &Variant, served: Option<&Variant>, need: Need) -> String {
    let time = |d: Option<Duration>| d.map_or("-".into(), |d| (d.as_micros().min(u64::MAX as u128) as u64).to_string());
    format!("{}\t{}\t{}\t{}", time(need.from_start), time(need.after_assets), encode(requested), served.map_or_else(|| "-".to_owned(), encode))
}

fn dec_recipe(row: &str) -> Option<(Observation, Need)> {
    if row.len() > MAX_ROW {
        return None;
    }
    let mut parts = row.split('\t');
    let time = |s: &str| if s == "-" { Some(None) } else { Some(Some(Duration::from_micros(s.parse().ok()?))) };
    let need = Need { from_start: time(parts.next()?)?, after_assets: time(parts.next()?)? };
    let requested = decode(parts.next()?)?;
    let served = match parts.next()? {
        "-" => None,
        variant => Some(decode(variant)?),
    };
    (parts.next().is_none() && served.as_ref().is_none_or(|v| requested.programs() == v.programs())).then_some(((requested, served), need))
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

fn bit(s: &str) -> Option<bool> {
    match s {
        "0" => Some(false),
        "1" => Some(true),
        _ => None,
    }
}

fn dec_slot(s: &str) -> Option<Option<u16>> {
    if s == "-" {
        return Some(None);
    }
    let slot: u16 = s.parse().ok()?;
    slot.checked_add(8)?;
    Some(Some(slot))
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
        depth_clamp: bit(p[5])?,
        rect: bit(p[6])?,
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
                Some((v[0].parse().ok()?, bit(v[1])?, if v[2] == "-" { None } else { Some(v[2].parse().ok()?) }))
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
    Some(PsState { inputs, input_addr: p[1].parse().ok()?, mrt: mrt.try_into().ok()?, early: bit(p[3])?, early_ok: bit(p[4])?, wave64: bit(p[5])? })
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
    if l.len() > MAX_ROW {
        return None;
    }
    let t: Vec<&str> = l.split(' ').collect();
    let hex = |s: &str| u64::from_str_radix(s, 16).ok();
    match t.first()? {
        &"c" if t.len() == 9 => Some(Variant::Cs {
            prog: hex(t[1])?,
            wave64: bit(t[2])?,
            local: [t[3].parse().ok()?, t[4].parse().ok()?, t[5].parse().ok()?],
            rsrc2: u32::from_str_radix(t[6], 16).ok()?,
            batched: bit(t[7])?,
            classes: dec_classes(t[8])?,
        }),
        &"g" if t.len() == 9 || (t.len() == 10 && t[9] == "b") => Some(Variant::Gfx {
            vs: hex(t[1])?,
            ps: if t[2] == "-" { None } else { Some(hex(t[2])?) },
            vclasses: dec_classes(t[3])?,
            pclasses: dec_classes(t[4])?,
            desc: dec_desc(t[5])?,
            ps_state: dec_ps(t[6])?,
            vs_wave64: bit(t[7])?,
            base_instance: dec_slot(t[8])?,
            batched: t.len() == 10,
        }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cs(prog: u64, local: [u32; 3], batched: bool) -> Variant {
        Variant::Cs { prog, wave64: true, local, rsrc2: 0x8c, classes: vec![], batched }
    }

    #[test]
    fn compute_reload_orders_requested_served_and_legacy_forms_by_first_use() {
        let base = cs(3, [8, 8, 1], false);
        let mut specialized = base.clone();
        let Variant::Cs { classes, .. } = &mut specialized else { unreachable!() };
        *classes = vec![(1, NumClass::Sint), (4, NumClass::Float), (0xfffe, NumClass::Uint)];
        let batch = cs(3, [8, 8, 1], true);
        let mut wave = base.clone();
        let Variant::Cs { wave64, .. } = &mut wave else { unreachable!() };
        *wave64 = false;
        let mut state = base.clone();
        let Variant::Cs { rsrc2, .. } = &mut state else { unreachable!() };
        *rsrc2 = 0x984;
        let legacy = cs(3, [1, 8, 8], false);
        let early = Need { from_start: Some(Duration::from_secs(2)), after_assets: None };
        let later = Need { from_start: Some(Duration::from_secs(20)), after_assets: None };
        let mut rows = [
            enc_recipe(&specialized, Some(&base), early),
            enc_recipe(&specialized, Some(&specialized), later),
            enc_recipe(&wave, None, later),
            enc_recipe(&state, Some(&state), later),
            enc_recipe(&batch, Some(&base), later),
        ];
        let reload = |rows: &[String], in_play| {
            let mut catalog = Catalog::default();
            catalog.legacy.insert(legacy.clone());
            for row in rows {
                let (key, need) = dec_recipe(row).unwrap();
                merge_recipe(&mut catalog.next, key, need);
            }
            order_predictions(catalog_forms(&catalog), in_play)
        };
        let forms = reload(&rows, true);
        rows.reverse();
        assert_eq!(forms, reload(&rows, true));
        assert_eq!(forms.len(), 6);
        for v in [&specialized, &base, &wave, &state, &batch, &legacy] {
            assert!(forms.iter().any(|(f, _, _)| f == v));
        }
        assert!(forms[..2].iter().all(|(_, n, optional)| n.from_start == early.from_start && !*optional));
        assert_eq!(forms.last().unwrap().0, legacy);
        assert!(reload(&rows, false).iter().any(|(f, n, optional)| f == &base && *n == early && *optional));
    }

    #[test]
    fn graphics_boot_order_is_stable_across_reload_and_includes_every_served_form() {
        let requested = Variant::Gfx {
            vs: 1, ps: Some(2), vclasses: vec![(0, NumClass::Uint)],
            pclasses: vec![(1, NumClass::Float)], vs_wave64: true,
            base_instance: Some(3), batched: false,
            desc: ::native::exec::GfxDesc {
                colors: [vk::Format::R8G8B8A8_UNORM; 8], depth: vk::Format::D32_SFLOAT,
                blend: [0; 8], masks: [15; 8], topology_class: 2, depth_clamp: false, rect: false,
            },
            ps_state: PsState {
                inputs: vec![(1, true, None)], input_addr: 2, mrt: [(4, 0); 8],
                early: true, early_ok: true, wave64: false,
            },
        };
        let mut served = requested.clone();
        let Variant::Gfx { vclasses, .. } = &mut served else { unreachable!() };
        vclasses.clear();
        let mut other = requested.clone();
        let Variant::Gfx { desc, .. } = &mut other else { unreachable!() };
        desc.colors[0] = vk::Format::R16G16B16A16_SFLOAT;
        let mut legacy = requested.clone();
        let Variant::Gfx { ps, batched, .. } = &mut legacy else { unreachable!() };
        *ps = None;
        *batched = true;
        let need = Need { from_start: Some(Duration::from_secs(3)), after_assets: None };
        let rows = [
            enc_recipe(&requested, Some(&served), need),
            enc_recipe(&other, Some(&other), need),
            enc_recipe(&requested, Some(&requested), need),
            enc_recipe(&cs(7, [8, 1, 1], false), None, need),
        ];
        let reload = |rows: &[String]| {
            let mut catalog = Catalog::default();
            catalog.legacy.insert(legacy.clone());
            for row in rows {
                let (key, need) = dec_recipe(row).unwrap();
                merge_recipe(&mut catalog.next, key, need);
            }
            graphics_order(catalog_forms(&catalog))
        };
        let ordered = reload(&rows);
        let mut reversed = rows.clone();
        reversed.reverse();
        assert_eq!(ordered, reload(&reversed));
        assert_eq!(ordered.len(), 4);
        assert_eq!(ordered.last(), Some(&legacy));
        for key in [&requested, &served, &other, &legacy] {
            assert!(ordered.contains(key));
            assert_eq!(&decode(&encode(key)).unwrap(), key);
        }
    }

    #[test]
    fn prediction_uses_boot_until_the_last_stage_arrives() {
        let boot = Instant::now();
        let need = Need { from_start: Some(Duration::from_secs(10)), after_assets: Some(Duration::from_secs(2)) };
        let last = boot + Duration::from_secs(3);
        assert_eq!(need.deadline(boot, None, false), Some(boot + Duration::from_secs(10)));
        assert_eq!(need.deadline(boot, Some(last), false), Some(boot + Duration::from_secs(5)));
        assert_eq!(need.deadline(boot, Some(last), true), None);
    }

    #[test]
    fn cold_and_repeat_recipe_retains_request_served_and_first_use() {
        let startup = Instant::now();
        let asset = startup + Duration::from_millis(15);
        let first_use = startup + Duration::from_millis(24);
        let requested = cs(10, [64, 1, 1], true);
        let served = cs(10, [64, 1, 1], false);
        let changed = cs(10, [32, 2, 1], true);
        let mut catalog = Catalog { start: Some(startup), ..Catalog::default() };
        catalog.active.insert(10, asset);
        assert!(catalog.record(&requested, Some(&served), first_use));
        assert!(!catalog.record(&requested, Some(&served), first_use + Duration::from_secs(1)));
        assert!(catalog.record(&changed, None, first_use));
        // A failed request and its later successful fallback are distinct observations.
        let mut retries = Catalog::default();
        assert!(retries.record(&requested, None, first_use));
        assert!(retries.record(&requested, Some(&served), first_use));
        assert!(!retries.record(&requested, Some(&served), first_use));
        assert_eq!(retries.first.len(), 2);
        let (key, need) = catalog.next.iter().find(|((r, s), _)| r == &requested && s.as_ref() == Some(&served)).unwrap();
        assert_eq!(need.after_assets, Some(Duration::from_millis(9)));
        assert_eq!(need.from_start, Some(Duration::from_millis(24)));
        assert_eq!(dec_recipe(&enc_recipe(&key.0, key.1.as_ref(), *need)), Some((key.clone(), *need)));
        let mut reload = Catalog { start: Some(startup), next: catalog.next, ..Catalog::default() };
        reload.active.insert(10, asset);
        assert!(!reload.record(&requested, Some(&served), first_use + Duration::from_millis(1)));
        assert!(reload.record(&requested, Some(&requested), first_use));
    }

    #[test]
    fn object_forms_and_index_version_round_trip() {
        let forms = [
            Seed::Compute { prog: 1, local: [8, 8, 1], wave64: false, rsrc2: 0x80 },
            Seed::Vertex { prog: 2, base_instance: Some(2), rect: false, clamp: true },
            Seed::Pixel { prog: 3, state: PsState { inputs: vec![(7, true, Some(2))], input_addr: 1, mrt: [(4, 0); 8], early: false, early_ok: true, wave64: false } },
        ];
        for seed in forms {
            assert_eq!(dec_seed(&enc_seed(&seed)), Some(seed));
        }
        let body = "16\tc 0000000000000001 0 8 8 1 0 0 -\n";
        let index = format!("{} {:016x}\n{body}", index_header("objects"), checksum(body));
        assert_eq!(index_body(&index, "objects"), Some(body));
        assert!(index_body(&index, "recipes").is_none());
        assert!(index_body(&index[..index.len() - 1], "objects").is_none());
        assert!(index_body(&index.replace("objects 1", "objects 2"), "objects").is_none());
        assert!(dec_seed("v 0000000000000002 65535 0 1").is_none());
        assert!(decode("c 1 2 8 8 1 0 0 -").is_none());
        assert!(dec_recipe(&enc_recipe(&cs(1, [64, 1, 1], false), Some(&cs(2, [64, 1, 1], false)), Need::default())).is_none());
    }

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
