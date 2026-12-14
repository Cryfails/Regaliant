//! `--native-objects whole-cover <game-folder> <list-file>`: what the whole-game set covers of every program the game was ever
//! seen to ask for (lane wstore, S1). Read only: nothing is written, no store is touched, no program is compiled.
//!
//! The game's own programs are classed first, as the dry run counts them: each compute program of the bundles and of the
//! executable's built-in objects (`ebootset`) is lowered in its one form and is built or refused by name; each graphics pair of the
//! set (`GameSet::all_pairs`) is translated in its one form and is built or refused by name.
//!
//! Then every program id a source names is classed against them. The list file has one source a line, `<group> <kind> <path>`:
//! * `store`: a store root; its `saves/*.keys` lists are read (`g` graphics keys, `c` compute keys, `r` the build's named
//!   refusals), each key through the entry's own record (`record.a7p`, `<key>.a7cp`) found under the root's driver folders;
//! * `input`: a capture input folder (`programs/*.a7p`, `compute/*.a7cd`, and the `pair` rows of `manifest.txt` for the draws);
//! * `log`: a session log (`dsport.log`): its `store_miss compute id=<hash> wave64=<bool>` lines.
//! A compute id is (registered content hash, wave size); a graphics id is a stage's code hash and a pair of two of them.
//! A record that cannot be read at all (a sealed file of an earlier translator that does not parse) is counted as unreadable by name; it
//! is never counted as covered and never as found.

use super::compute::{ComputeProgram, ComputeRegs, Refusal};
use super::wholeset::{self, Entry, GameSet};
use super::wholetool::{self, ComputeRecord, PairPlan};
use rdna::translate::{ImageDim, ResSpec};
use super::Program;
use crate::gpu::native_frame::stagedecode::DeviceFacts;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// What the game's files and executable say of one compute id.
#[derive(Clone, Debug, Eq, PartialEq)]
enum GameCompute {
    Built { eboot: bool },
    Refused { name: String, eboot: bool },
}

impl GameCompute {
    fn class(&self) -> String {
        match self {
            Self::Built { eboot } => format!("{}_built", if *eboot { "eboot" } else { "file" }),
            Self::Refused { name, eboot } => format!("{}_refused:{name}", if *eboot { "eboot" } else { "file" }),
        }
    }

    fn built(&self) -> bool {
        matches!(self, Self::Built { .. })
    }
}

/// What the game's files say of one graphics pair of two stage code hashes.
#[derive(Clone, Debug, Eq, PartialEq)]
enum GamePair {
    Built,
    Refused(String),
}

/// One source group's observations.
#[derive(Default)]
struct Group {
    compute: BTreeMap<(u64, bool), BTreeSet<String>>,
    /// Compute ids a build named as refused (`r` rows): the build's own name for the id.
    named: BTreeMap<(u64, bool), String>,
    stages: BTreeMap<u64, BTreeSet<String>>,
    pairs: BTreeMap<(u64, u64), BTreeSet<String>>,
    /// Draws of each pair, from the capture inputs' manifests.
    draws: BTreeMap<(u64, u64), u64>,
    /// Compute programs whose header registers (RSRC2, thread counts) a program of the files has none equal to.
    headers: BTreeMap<(u64, bool), (u32, [u32; 3])>,
    /// Graphics keys that name a refusal and no record, by the name.
    key_refused: BTreeMap<String, u32>,
    /// The resource specs of every distinct compute dispatch shape of the capture inputs, by compute id (the T# specs the dispatches had).
    shapes: BTreeMap<(u64, bool), Vec<Vec<ResSpec>>>,
    /// The refusal names a session log gave each compute id (`store_miss`, `store_resource_spec_ambiguous`, ...).
    log_names: BTreeMap<(u64, bool), BTreeSet<String>>,
    unreadable: BTreeMap<&'static str, u32>,
}

impl Group {
    fn note_unreadable(&mut self, what: &'static str) {
        *self.unreadable.entry(what).or_default() += 1;
    }

    fn add_pair(&mut self, vs: u64, ps: Option<u64>, source: &str) {
        self.stages.entry(vs).or_default().insert(source.to_owned());
        if let Some(ps) = ps {
            self.stages.entry(ps).or_default().insert(source.to_owned());
        }
        self.pairs.entry((vs, ps.unwrap_or(0))).or_default().insert(source.to_owned());
    }
}

fn counts(map: &BTreeMap<String, u32>) -> String {
    map.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(",")
}

/// The driver folders of a store root (`<root>/<anything>/DSA7B005-*`): each holds `entries/` and `refused/`.
fn driver_dirs(root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir(root) else { return out };
    for e in rd.flatten() {
        let p = e.path();
        if !p.is_dir() || p.file_name().is_some_and(|n| n == "saves") {
            continue;
        }
        if let Ok(inner) = std::fs::read_dir(&p) {
            out.extend(inner.flatten().map(|x| x.path()).filter(|x| x.is_dir() && x.file_name().is_some_and(|n| n.to_string_lossy().starts_with("DSA7B"))));
        }
    }
    out.sort();
    out
}

fn hex_name(k: u64) -> String {
    format!("{k:016x}")
}

/// Each key's entry record read once for the whole report (the same key is the same record in every root).
#[derive(Default)]
struct KeyCache {
    graphics: BTreeMap<u64, Option<(u64, Option<u64>)>>,
    compute: BTreeMap<u64, Option<super::compute::Peek>>,
}

fn read_store(group: &mut Group, cache: &mut KeyCache, root: &Path) {
    let drivers = driver_dirs(root);
    let Ok(rd) = std::fs::read_dir(root.join("saves")) else {
        group.note_unreadable("store_without_saves");
        return;
    };
    let mut lists: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "keys")).collect();
    lists.sort();
    for list in lists {
        let Ok(text) = std::fs::read_to_string(&list) else { group.note_unreadable("key_list"); continue };
        let Ok(keys) = super::shared::KeyList::parse(&text) else { group.note_unreadable("key_list"); continue };
        let source = format!("{}/{}", root.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned()), list.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned()));
        for &k in &keys.graphics {
            let found = cache.graphics.entry(k).or_insert_with(|| {
                drivers.iter().find_map(|d| std::fs::read(d.join("entries").join(hex_name(k)).join("record.a7p")).ok())
                    .and_then(|bytes| Program::peek_code_hashes(&bytes).ok())
            });
            match *found {
                Some((vs, ps)) => group.add_pair(vs, ps, &source),
                None => {
                    // No record: the root may hold the key's stored refusal instead.
                    let name = drivers.iter().find_map(|d| std::fs::read_to_string(d.join("refused").join(format!("{}.txt", hex_name(k)))).ok())
                        .map(|t| t.lines().next().unwrap_or("").to_owned());
                    match name {
                        Some(name) => *group.key_refused.entry(name).or_default() += 1,
                        None => group.note_unreadable("graphics_key_without_record"),
                    }
                }
            }
        }
        for &k in &keys.compute {
            let found = cache.compute.entry(k).or_insert_with(|| {
                drivers.iter().find_map(|d| std::fs::read(d.join("entries").join(hex_name(k)).join(format!("{}.a7cp", hex_name(k)))).ok())
                    .and_then(|bytes| ComputeProgram::peek(&bytes).ok())
            });
            match *found {
                Some(peek) => match peek.wave64 {
                    Some(w) => {
                        group.compute.entry((peek.code_hash, w)).or_default().insert(source.clone());
                        group.headers.entry((peek.code_hash, w)).or_insert((peek.rsrc2, peek.local));
                    }
                    None => group.note_unreadable("compute_record_wave_size"),
                },
                None => group.note_unreadable("compute_key_without_record"),
            }
        }
        for (&(hash, wave64), name) in &keys.refused {
            group.compute.entry((hash, wave64)).or_default().insert(source.clone());
            group.named.insert((hash, wave64), name.clone());
        }
    }
}

fn read_input(group: &mut Group, dir: &Path) {
    let source = dir.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned());
    let mut seen_programs = 0u32;
    if let Ok(rd) = std::fs::read_dir(dir.join("programs")) {
        let mut files: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "a7p")).collect();
        files.sort();
        for f in files {
            match std::fs::read(&f).map_err(|e| e.to_string()).and_then(|b| Program::peek_code_hashes(&b)) {
                Ok((vs, ps)) => {
                    seen_programs += 1;
                    group.add_pair(vs, ps, &source);
                }
                Err(_) => group.note_unreadable("graphics_record"),
            }
        }
    }
    if let Ok(rd) = std::fs::read_dir(dir.join("compute")) {
        let mut files: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "a7cd")).collect();
        files.sort();
        for f in files {
            match super::compute::ComputeShape::read(&f) {
                Ok(shape) => {
                    let id = (shape.capture.code_hash, shape.wave64);
                    group.compute.entry(id).or_default().insert(source.clone());
                    let variants = group.shapes.entry(id).or_default();
                    if !variants.contains(&shape.resources) {
                        variants.push(shape.resources.clone());
                    }
                    if let Ok(regs) = ComputeRegs::read(&shape.capture.header) {
                        group.headers.entry(id).or_insert((regs.rsrc2, regs.num_thread));
                    }
                }
                Err(e) => group.note_unreadable(if super::is_old_token(&e) { rdna::translate::OLD_TOKEN_NAME } else { "compute_shape" }),
            }
        }
    }
    // The manifest's pair rows name the draws of each pair (`pair <addr>:<n> <key> vs=<hash> ps=<hash> draws=<n> ...`).
    if let Ok(text) = std::fs::read_to_string(dir.join("manifest.txt")) {
        for line in text.lines().filter(|l| l.starts_with("pair ")) {
            let field = |name: &str| line.split_whitespace().find_map(|w| w.strip_prefix(name));
            let (Some(vs), Some(draws)) = (field("vs=").and_then(|v| u64::from_str_radix(v, 16).ok()), field("draws=").and_then(|v| v.parse::<u64>().ok())) else { continue };
            let ps = field("ps=").and_then(|v| u64::from_str_radix(v, 16).ok()).unwrap_or(0);
            *group.draws.entry((vs, ps)).or_default() += draws;
        }
    }
    let _ = seen_programs;
}

/// A session log's compute ids the store refused: a line `<name> compute id=<hash> wave64=<bool>` where the name is a store refusal
/// (`store_miss`, `store_resource_spec_ambiguous`, ...).
fn read_log(group: &mut Group, path: &Path) {
    let source = path.parent().and_then(Path::file_name).map_or(String::new(), |n| format!("log:{}", n.to_string_lossy()));
    let Ok(text) = std::fs::read_to_string(path) else { group.note_unreadable("log"); return };
    for line in text.lines() {
        let Some((before, rest)) = line.split_once(" compute id=") else { continue };
        let Some(name) = before.rsplit(' ').next().filter(|n| n.starts_with("store_")) else { continue };
        let mut f = rest.split_whitespace();
        let (Some(id), Some(w)) = (f.next().and_then(|v| u64::from_str_radix(v, 16).ok()), f.next().and_then(|w| w.strip_prefix("wave64="))) else { continue };
        let wave64 = match w { "true" => true, "false" => false, _ => continue };
        group.compute.entry((id, wave64)).or_default().insert(source.clone());
        group.log_names.entry((id, wave64)).or_default().insert(name.to_owned());
    }
}

/// What a captured dispatch shape's image specs (the T#s' own, `image_spec`) are to the whole record of its id under the dispatch's
/// compare (`compute::plain_image_fit`).
#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum ShapeFit {
    Fits,
    /// The T# is another dimension than the record's form and the code's facts name that form: the T#'s image viewed as it
    /// (`compute::plain_image_view`: Vulkan makes the view, the device offers what it asks and the engine builds it).
    View,
    ArrayOf2D,
    Unguarded,
    /// A view Vulkan makes and the engine builds, that the device's offer (`images::view_offer`) does not allow: the refusal's name
    /// (`ViewRefusal::name`). The same code on a device that offers more takes it (`ANY DEVICE`).
    ViewUnoffered(&'static str),
    /// The record and the shape have another count of resources, or the program's plan does not read.
    Resources,
    /// The first image whose spec the record does not take: (record spec, T# spec).
    Differs(String),
}

/// What the whole record's code says of its resources: their kinds and the image instructions' facts.
struct RecordCode {
    kinds: Vec<rdna::analysis::ResKind>,
    mimg: BTreeMap<usize, rdna::translate::MimgFacts>,
}

fn record_code(rec: &ComputeRecord) -> Option<RecordCode> {
    let regs = ComputeRegs::read(&rec.capture.header).ok()?;
    let insts = rdna::decode_program(&rec.capture.code).ok()?;
    let plan = rdna::analysis::analyze_opts(&insts, regs.user_sgprs() as u16, 0, false);
    plan.errors.is_empty().then(|| RecordCode { kinds: plan.resources.iter().map(|r| r.kind).collect(), mimg: rdna::translate::mimg_facts(&insts, &plan) })
}

/// The views of a device that offers everything a view needs (`imageCubeArray`, `sampler2DViewOf3D`, `image2DViewOf3D`): what the store's enumeration
/// lists, since a store is never built for one device's offer.
const FULL_OFFER: rdna::translate::ViewOffer = rdna::translate::ViewOffer { cube_array: true, sampled_2d_of_3d: true, storage_2d_of_3d: true };

/// The view a plain image of T# spec `have` is of the record's spec `slot` (`compute::plain_image_view`) under the device's `offer`: `Ok(true)` a view the device
/// offers, `Ok(false)` none, and the refusal name where a device that offers everything would make it (`ViewRefusal::name`; the T#'s own dimension is
/// the stored one's no more, and a view the engine does not build is no view at all).
fn view_of(slot: ResSpec, have: ResSpec, facts: Option<&rdna::translate::MimgFacts>, offer: &rdna::translate::ViewOffer) -> Result<bool, &'static str> {
    use crate::gpu::native_frame::compute::plain_image_view;
    if plain_image_view(slot, have, facts, offer).is_some() {
        return Ok(true);
    }
    if plain_image_view(slot, have, facts, &FULL_OFFER).is_none() {
        return Ok(false);
    }
    // The view exists for a full device; the device's own offer names what it lacks.
    match (have, facts) {
        (ResSpec::Image { dim, .. }, Some(f)) => match rdna::translate::declared_view_offered(dim, f, offer) {
            Err(why) => Err(why.name()),
            Ok(_) => Ok(true),
        },
        _ => Ok(false),
    }
}

/// The dispatch's compare of every image resource of a captured shape against the whole record's spec (A plain image takes `plain_image_fit`, then
/// `plain_image_view` where that is no fit; a table's entry `spec_fits`; the buffers and samplers are not compared by T# here), under the device's `offer`.
fn shape_fit(record: &[ResSpec], shape: &[ResSpec], code: &RecordCode, offer: &rdna::translate::ViewOffer) -> ShapeFit {
    use crate::gpu::native_frame::compute::{plain_image_fit, spec_fits, PlainFit};
    if record.len() != shape.len() || code.kinds.len() != record.len() {
        return ShapeFit::Resources;
    }
    let mut out = ShapeFit::Fits;
    for (i, (slot, have)) in record.iter().zip(shape).enumerate() {
        if !matches!((slot, have), (ResSpec::Image { .. }, ResSpec::Image { .. })) {
            continue;
        }
        let table = code.kinds[i] == rdna::analysis::ResKind::ImageTable;
        let fit = if table { if spec_fits(*slot, *have) { PlainFit::Fits } else { PlainFit::No } } else { plain_image_fit(*slot, *have, code.mimg.get(&i)) };
        match fit {
            PlainFit::Fits => {}
            PlainFit::ArrayOf2D => out = out.max(ShapeFit::ArrayOf2D),
            PlainFit::Unguarded => out = out.max(ShapeFit::Unguarded),
            PlainFit::No if !table => match view_of(*slot, *have, code.mimg.get(&i), offer) {
                Ok(true) => out = out.max(ShapeFit::View),
                Err(name) => out = out.max(ShapeFit::ViewUnoffered(name)),
                Ok(false) => return ShapeFit::Differs(format!("{slot:?} vs {have:?}")),
            },
            PlainFit::No => return ShapeFit::Differs(format!("{slot:?} vs {have:?}")),
        }
    }
    out
}

/// The T# dimensions each image resource of a whole record takes besides the form's own: for every dimension a T# can have (the nine `ImageDim` a T# TYPE names), the
/// ones the dispatch's compare accepts, as (T# dimension, the record's declared dimension, the device's offer allows it). Both `plain_image_fit`'s
/// one-layer array of a 2D T# and the views of `plain_image_view` (every pair `translate::view_need` has a view for, whose code facts name the record's
/// dimension). A store holds one program per dimension the code declares (`wholeset::image_choices`), so each program of the store is the program of every T#
/// dimension listed here for it: the list is what the store rebuild must contain, counted per pair. Image tables take no view (their entries are `spec_fits`).
fn view_forms(record: &[ResSpec], code: &RecordCode, offer: &rdna::translate::ViewOffer) -> Vec<(ImageDim, ImageDim, bool)> {
    use crate::gpu::native_frame::compute::{plain_image_fit, PlainFit};
    use rdna::translate::NumClass;
    const T_SHARP_DIMS: [ImageDim; 9] = [ImageDim::D1, ImageDim::D2, ImageDim::D3, ImageDim::Cube, ImageDim::CubeArray, ImageDim::D1Array, ImageDim::D2Array,
        ImageDim::D2Msaa, ImageDim::D2MsaaArray];
    let mut out = Vec::new();
    if code.kinds.len() != record.len() {
        return out;
    }
    for (i, slot) in record.iter().enumerate() {
        let ResSpec::Image { dim: declared, class, depth } = *slot else { continue };
        if code.kinds[i] == rdna::analysis::ResKind::ImageTable {
            continue;
        }
        let facts = code.mimg.get(&i);
        for own in T_SHARP_DIMS {
            let have = ResSpec::Image { dim: own, class: if class == NumClass::Any { NumClass::Float } else { class }, depth };
            let take = match plain_image_fit(*slot, have, facts) {
                PlainFit::Fits => false,
                PlainFit::ArrayOf2D => true,
                PlainFit::Unguarded => false,
                PlainFit::No => view_of(*slot, have, facts, &FULL_OFFER) == Ok(true),
            };
            if take {
                out.push((own, declared, matches!(view_of(*slot, have, facts, offer), Ok(true)) || plain_image_fit(*slot, have, facts) == PlainFit::ArrayOf2D));
            }
        }
    }
    out
}

/// The game's own classes of compute ids: the lowering of every record of the files and of the executable.
fn game_compute(compute: &wholetool::ComputeSet) -> (BTreeMap<(u64, bool), GameCompute>, BTreeMap<(u64, bool), Vec<(u32, [u32; 3])>>) {
    let records: Vec<(&ComputeRecord, bool)> = compute.records.iter().map(|r| (r, false)).chain(compute.eboot.iter().map(|r| (r, true))).collect();
    let lowered = wholetool::parallel(&records, wholetool::threads(), |(r, _)| super::compute::lower(&r.capture, r.wave64, Some(&r.specs)));
    let mut by_id: BTreeMap<(u64, bool), GameCompute> = BTreeMap::new();
    let mut headers: BTreeMap<(u64, bool), Vec<(u32, [u32; 3])>> = BTreeMap::new();
    let mut put = |id: (u64, bool), now: GameCompute| {
        match by_id.get(&id) {
            // A file program stays the file's class; a built record stays over a refused one of the same id.
            Some(GameCompute::Built { eboot: false }) => {}
            Some(have) if have.built() && !now.built() => {}
            Some(GameCompute::Refused { eboot: false, .. }) if matches!(now, GameCompute::Refused { eboot: true, .. }) => {}
            _ => {
                by_id.insert(id, now);
            }
        }
    };
    for ((r, eboot), l) in records.iter().zip(&lowered) {
        let id = (r.capture.code_hash, r.wave64);
        if let Ok(regs) = ComputeRegs::read(&r.capture.header) {
            let h = headers.entry(id).or_default();
            if !h.contains(&(regs.rsrc2, regs.num_thread)) {
                h.push((regs.rsrc2, regs.num_thread));
            }
        }
        put(id, match l {
            Ok(_) => GameCompute::Built { eboot: *eboot },
            Err(Refusal { name, .. }) => GameCompute::Refused { name: name.clone(), eboot: *eboot },
        });
    }
    for &(hash, wave64, name) in &compute.refused_codes {
        put((hash, wave64), GameCompute::Refused { name: name.to_owned(), eboot: false });
    }
    for &(hash, wave64, name) in &compute.eboot_refused_codes {
        put((hash, wave64), GameCompute::Refused { name: name.to_owned(), eboot: true });
    }
    (by_id, headers)
}

/// The game's classes of graphics pairs, by the two stages' code hashes (0 for no pixel stage): every pair the set lists, translated
/// in its one form as the build does, or the name that refuses it before.
fn game_pairs(set: &GameSet, all: &[Entry], device: DeviceFacts) -> BTreeMap<(u64, u64), GamePair> {
    let limit = crate::gpu::vk::ctx().limits.max_fragment_output_attachments;
    let mut out: BTreeMap<(u64, u64), GamePair> = BTreeMap::new();
    let mut put = |key: (u64, u64), now: GamePair| {
        if !matches!(out.get(&key), Some(GamePair::Built)) {
            out.insert(key, now);
        }
    };
    let mut plans: Vec<PairPlan<'_>> = Vec::new();
    for (v, p) in set.all_pairs() {
        let (ve, pe) = (&all[v], &all[p]);
        let key = (ve.stage.code_hash, pe.stage.code_hash);
        if let Some(name) = ve.refusal().or_else(|| pe.refusal()) {
            put(key, GamePair::Refused(name.to_owned()));
            continue;
        }
        let Some(px) = pe.stage.view.pixel() else { continue };
        if wholeset::output_locations(px.export_formats, &pe.facts) > limit {
            put(key, GamePair::Refused("mrt_untyped_over_locations".into()));
            continue;
        }
        let plan = PairPlan { vs: ve, ps: Some(pe), mrt: wholeset::mrt_variants(px.export_formats, &pe.facts) };
        if plan.count() > wholetool::pair_cap() {
            put(key, GamePair::Refused(plan.over_cap_name().to_owned()));
            continue;
        }
        plans.push(plan);
    }
    for &v in &set.vertex_only {
        let ve = &all[v];
        let key = (ve.stage.code_hash, 0);
        if let Some(name) = ve.refusal() {
            put(key, GamePair::Refused(name.to_owned()));
            continue;
        }
        let plan = PairPlan { vs: ve, ps: None, mrt: Vec::new() };
        if plan.count() > wholetool::pair_cap() {
            put(key, GamePair::Refused(plan.over_cap_name().to_owned()));
            continue;
        }
        plans.push(plan);
    }
    let made = wholetool::parallel(&plans, wholetool::threads(), |plan| wholetool::make_programs(plan, device));
    for (plan, m) in plans.iter().zip(made) {
        let key = (plan.vs.stage.code_hash, plan.ps.map_or(0, |p| p.stage.code_hash));
        if !m.programs.is_empty() {
            put(key, GamePair::Built);
        } else if let Some((_, name)) = m.named.first() {
            put(key, GamePair::Refused((*name).to_owned()));
        } else if let Some((name, _)) = m.refused.iter().next() {
            put(key, GamePair::Refused((*name).to_owned()));
        }
    }
    out
}

/// Whether a stage of this code hash is one of the files' (the executable's own stages are in the set too).
fn file_stage(all: &[Entry], set: &GameSet, hash: u64) -> bool {
    all.iter().enumerate().any(|(i, e)| e.stage.code_hash == hash && !set.eboot.contains(&i))
}

/// What the linked pair of a vertex and a pixel stage needs of the interface (`rdna::translate::semantic`): the pair the translator's
/// Location matching accepts.
fn interface_ok(v: &Entry, p: &Entry) -> bool {
    super::wholeset::interface_accepts(&v.stage, &p.stage)
}

pub(super) fn run(game: &Path, list: &Path, device: DeviceFacts) -> Result<(), String> {
    let begun = Instant::now();
    super::tool::set_bindless_records(true);
    let text = std::fs::read_to_string(list).map_err(|e| format!("{}: {e}", list.display()))?;
    let mut groups: BTreeMap<String, Group> = BTreeMap::new();
    let mut cache = KeyCache::default();
    let (mut stores, mut inputs, mut logs) = (0u32, 0u32, 0u32);
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let mut f = line.splitn(3, ' ');
        let (Some(name), Some(kind), Some(path)) = (f.next(), f.next(), f.next()) else { return Err(format!("bad source line: {line}")) };
        let group = groups.entry(name.to_owned()).or_default();
        let path = Path::new(path.trim());
        match kind {
            "store" => { stores += 1; read_store(group, &mut cache, path) }
            "input" => { inputs += 1; read_input(group, path) }
            "log" => { logs += 1; read_log(group, path) }
            _ => return Err(format!("bad source kind: {line}")),
        }
    }
    println!("A7 COVER_SOURCES groups={} stores={stores} input_folders={inputs} logs={logs} distinct_graphics_keys_read={} distinct_compute_keys_read={}",
        groups.len(), cache.graphics.len(), cache.compute.len());

    // The game's own programs.
    let set = wholetool::load_set(game)?;
    let all = wholetool::entries(&set);
    let compute = wholetool::compute_set(game)?;
    println!("A7 COVER_EBOOT programs={} unresolved={} layout_only={} graphics_objects={} also_in_files={} unread={} refused=[{}]",
        compute.eboot_programs, compute.eboot_unresolved, compute.eboot_layout_only, compute.eboot_graphics_objects, compute.eboot_also_in_files,
        compute.eboot_unread.unwrap_or("-"), compute.eboot_refused.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","));
    let start = Instant::now();
    let (game_c, game_headers) = game_compute(&compute);
    let mut by_class: BTreeMap<String, u32> = BTreeMap::new();
    for c in game_c.values() {
        *by_class.entry(c.class()).or_default() += 1;
    }
    let mut record_of: BTreeMap<(u64, bool), &ComputeRecord> = BTreeMap::new();
    for r in compute.records.iter().chain(compute.eboot.iter()) {
        record_of.entry((r.capture.code_hash, r.wave64)).or_insert(r);
    }
    let mut code_of: BTreeMap<(u64, bool), Option<RecordCode>> = BTreeMap::new();
    // The device's offer for the views of an image as another dimension (`images::view_offer`): the report names what a device without it lacks.
    let offer = crate::gpu::native_frame::images::view_offer();
    let ambiguous = game_headers.values().filter(|h| h.len() > 1).count();
    println!("A7 COVER_GAME_COMPUTE ids={} classes=[{}] ids_with_more_than_one_header={ambiguous} seconds={:.1}", game_c.len(), counts(&by_class), start.elapsed().as_secs_f64());
    let start = Instant::now();
    let game_p = game_pairs(&set, &all, device);
    let mut by_class: BTreeMap<String, u32> = BTreeMap::new();
    for p in game_p.values() {
        *by_class.entry(match p { GamePair::Built => "built".to_owned(), GamePair::Refused(n) => format!("refused:{n}") }).or_default() += 1;
    }
    println!("A7 COVER_GAME_PAIRS code_pairs={} classes=[{}] seconds={:.1}", game_p.len(), counts(&by_class), start.elapsed().as_secs_f64());
    let mut stage_hashes: BTreeMap<u64, u32> = BTreeMap::new();
    let mut eboot_stages: BTreeSet<u64> = BTreeSet::new();
    for (i, e) in all.iter().enumerate() {
        *stage_hashes.entry(e.stage.code_hash).or_default() += 1;
        if set.eboot.contains(&i) {
            eboot_stages.insert(e.stage.code_hash);
        }
    }
    // The vertex and pixel objects of the executable, placed by the game's own data (`ebootset`): stages of the set like a file's, in
    // the pairs `GameSet::add_eboot` lists. A stage of them in no listed pair is named `eboot_graphics_unpaired`.
    {
        let eboot = super::ebootset::read(game);
        let in_pair: BTreeSet<usize> = set.all_pairs().iter().flat_map(|&(v, p)| [v, p]).collect();
        let unpaired = set.eboot.iter().filter(|i| !in_pair.contains(i)).count();
        println!("A7 COVER_EBOOT_GRAPHICS objects={} stages_new={} also_in_files={} adjacent_pairs={} join_refused_by_interface={} stages_in_no_listed_pair={unpaired} (`eboot_graphics_unpaired`) placed_by_slot={} by_code={} by_both={} layout_agrees={} layout_differs={}",
            eboot.graphics.len(), set.eboot.len(), set.eboot_in_files, set.eboot_adjacent, set.eboot_join_refused(),
            eboot.by_slot, eboot.by_code, eboot.by_both, eboot.layout_agrees, eboot.layout_differs);
    }

    // The open items of the gate, with numbers.
    {
        let join: Vec<(usize, usize)> = set.all_pairs().into_iter().filter(|p| !set.pairs.contains(p)).collect();
        let join_ok = join.iter().filter(|&&(v, p)| interface_ok(&all[v], &all[p])).count();
        let bundle_ok = set.pairs.iter().filter(|&&(v, p)| interface_ok(&all[v], &all[p])).count();
        let limit = crate::gpu::vk::ctx().limits.max_fragment_output_attachments;
        let over: BTreeSet<u64> = all.iter().filter(|e| e.stage.kind == wholeset::BUNDLE_PIXEL && e.refusal().is_none()
            && wholeset::output_locations(e.stage.view.pixel().map_or(0, |px| px.export_formats), &e.facts) > limit).map(|e| e.stage.code_hash).collect();
        println!("A7 COVER_PAIR_COUNT bundle_pairs={} vertex_only={} pixel_unpaired={} join_pairs={} all_pairs={} refused_mrt_untyped_over_locations={} listed_in_dry={} (the dry's listed count is all_pairs minus the refused over-locations pairs)",
            set.pairs.len(), set.vertex_only.len(), set.pixel_unpaired.len(), join.len(), set.all_pairs().len(),
            set.all_pairs().iter().filter(|&&(_, p)| over.contains(&all[p].stage.code_hash)).count(),
            set.all_pairs().iter().filter(|&&(_, p)| !over.contains(&all[p].stage.code_hash)).count());
        println!("A7 COVER_JOIN interface_accepted: bundle_pairs={bundle_ok}/{} join_pairs={join_ok}/{} (the translator's Location matching, `semantic::check` and `ps_inputs`, refuses {} join pairs: it cannot narrow the join; stage objects needed={} against {} pair records)",
            set.pairs.len(), join.len(), join.len() - join_ok, stage_hashes.len(), game_p.len());
        println!("A7 COVER_OVER_LOCATIONS pixel_stages={} codes=[{}]", over.len(), over.iter().map(|h| hex_name(*h)).collect::<Vec<_>>().join(","));
        for (name, g) in &groups {
            let draws: u64 = g.draws.iter().filter(|(k, _)| over.contains(&k.1)).map(|(_, n)| n).sum();
            let pairs = g.pairs.keys().filter(|k| over.contains(&k.1)).count();
            let join_used = g.pairs.keys().filter(|k| {
                // A pair the files do not name together (the join): both stages exist, no bundle has them side by side.
                let (vi, pi) = (all.iter().position(|e| e.stage.code_hash == k.0 && e.stage.kind == wholeset::BUNDLE_VERTEX), all.iter().position(|e| e.stage.code_hash == k.1 && e.stage.kind == wholeset::BUNDLE_PIXEL));
                matches!((vi, pi), (Some(v), Some(p)) if !set.pairs.contains(&(v, p)))
            }).count();
            println!("A7 COVER_DRAWS group={name} pairs={} pairs_over_8_locations={pairs} draws_of_them_in_manifests={draws} pairs_from_the_join_by_first_stage_match={join_used}", g.pairs.len());
        }
    }

    // Every view form the store's programs take: the T# dimensions each record's image resources accept besides their own (`view_forms`), once for the whole game.
    {
        let (mut records, mut images, mut pairs, mut missing) = (0u32, 0u32, BTreeMap::<String, u32>::new(), BTreeMap::<String, u32>::new());
        for (id, rec) in &record_of {
            let Some(code) = code_of.entry(*id).or_insert_with(|| record_code(rec)).as_ref() else { continue };
            records += 1;
            images += rec.specs.iter().filter(|s| matches!(s, ResSpec::Image { .. })).count() as u32;
            for (own, declared, offered) in view_forms(&rec.specs, code, &offer) {
                *pairs.entry(format!("{own:?}->{declared:?}")).or_default() += 1;
                if !offered {
                    *missing.entry(format!("{own:?}->{declared:?}")).or_default() += 1;
                }
            }
        }
        println!("A7 COVER_VIEW_FORMS records={records} image_resources={images} (T# dimension -> the record's declared dimension, per resource) forms=[{}] not_offered_by_this_device=[{}] (a store holds one program per declared dimension, `wholeset::image_choices`; each is the program of every T# dimension listed for it)",
            counts(&pairs), counts(&missing));
    }

    // The classes of what the sources name.
    let mut not_found = 0u64;
    let mut all_group = Group::default();
    for (name, g) in &groups {
        let mut c_tally: BTreeMap<String, u32> = BTreeMap::new();
        let mut c_named: BTreeMap<String, u32> = BTreeMap::new();
        let mut header_differs = 0u32;
        for (&id, sources) in &g.compute {
            let class = match game_c.get(&id) {
                Some(c) => c.class(),
                None => {
                    not_found += 1;
                    println!("A7 COVER_NOT_FOUND group={name} kind=compute code={:016x} wave64={} sources=[{}]", id.0, u8::from(id.1), sources.iter().take(4).cloned().collect::<Vec<_>>().join(","));
                    "not_found".to_owned()
                }
            };
            if let (Some(have), Some(heads)) = (g.headers.get(&id), game_headers.get(&id)) {
                header_differs += u32::from(!heads.contains(have));
            }
            *c_tally.entry(class).or_default() += 1;
            if let Some(n) = g.named.get(&id) {
                *c_named.entry(n.clone()).or_default() += 1;
            }
            all_group.compute.entry(id).or_default().extend(sources.iter().cloned());
        }
        // The captured dispatch shapes against the whole records, under the dispatch's compare (`shape_fit`).
        if !g.shapes.is_empty() {
            let (mut tally, mut firsts): (BTreeMap<&str, u32>, Vec<String>) = (BTreeMap::new(), Vec::new());
            let (mut shapes, mut without_record, mut old_equal) = (0u32, 0u32, 0u32);
            for (id, variants) in &g.shapes {
                let Some(rec) = record_of.get(id) else { without_record += 1; continue };
                let code = code_of.entry(*id).or_insert_with(|| record_code(rec));
                for shape in variants {
                    shapes += 1;
                    old_equal += u32::from(rec.specs == *shape);
                    let fit = match code { Some(code) => shape_fit(&rec.specs, shape, code, &offer), None => ShapeFit::Resources };
                    *tally.entry(match &fit { ShapeFit::Fits => "fits", ShapeFit::View => "image_view", ShapeFit::ArrayOf2D => "array_view_of_2d", ShapeFit::Unguarded => "image_type_not_dim", ShapeFit::ViewUnoffered(name) => *name, ShapeFit::Resources => "resources_differ", ShapeFit::Differs(_) => "spec_differs" }).or_default() += 1;
                    if let ShapeFit::Differs(d) = fit {
                        if firsts.len() < 6 && !firsts.contains(&d) {
                            firsts.push(d);
                        }
                    }
                }
            }
            println!("A7 COVER_SHAPES group={name} shapes={shapes} ids_without_a_record={without_record} equal_to_the_record_exactly(the old compare)={old_equal} {} first_differences=[{}]",
                tally.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(" "), firsts.join("; "));
        }
        // The ids a session log's refusals name: the refusal in the log, and the whole record's class and image specs.
        for (id, names) in &g.log_names {
            let class = game_c.get(id).map_or("not_found".to_owned(), GameCompute::class);
            let specs = record_of.get(id).map(|r| r.specs.iter().filter(|s| matches!(s, ResSpec::Image { .. })).map(|s| format!("{s:?}")).collect::<Vec<_>>().join(","));
            println!("A7 COVER_LOG_ID group={name} id={:016x} wave64={} in_log=[{}] class={class} record_images=[{}]", id.0, u8::from(id.1), names.iter().cloned().collect::<Vec<_>>().join(","), specs.unwrap_or_default());
        }
        println!("A7 COVER_CLASS group={name} kind=compute ids={} classes=[{}] build_named_refusals=[{}] header_registers_differ_from_every_record_of_the_files={header_differs}",
            g.compute.len(), counts(&c_tally), counts(&c_named));
        let mut s_tally: BTreeMap<String, u32> = BTreeMap::new();
        for (&hash, sources) in &g.stages {
            let class = if eboot_stages.contains(&hash) && !file_stage(&all, &set, hash) { "eboot" } else if stage_hashes.contains_key(&hash) { "file" } else {
                not_found += 1;
                println!("A7 COVER_NOT_FOUND group={name} kind=graphics_stage code={hash:016x} sources=[{}]", sources.iter().take(4).cloned().collect::<Vec<_>>().join(","));
                "not_found"
            };
            *s_tally.entry(class.to_owned()).or_default() += 1;
        }
        let mut p_tally: BTreeMap<String, u32> = BTreeMap::new();
        for (&key, sources) in &g.pairs {
            let class = match game_p.get(&key) {
                Some(GamePair::Built) => "built".to_owned(),
                Some(GamePair::Refused(n)) => format!("refused:{n}"),
                None if stage_hashes.contains_key(&key.0) && (key.1 == 0 || stage_hashes.contains_key(&key.1)) => {
                    // Both stages are the files' but the set lists no pair of them: named, not a miss of a stage.
                    not_found += 1;
                    println!("A7 COVER_NOT_FOUND group={name} kind=graphics_pair vs={:016x} ps={:016x} sources=[{}] (both stages are in the files; no listed pair holds them)", key.0, key.1, sources.iter().take(4).cloned().collect::<Vec<_>>().join(","));
                    "pair_not_listed".to_owned()
                }
                None => "stage_not_found".to_owned(),
            };
            *p_tally.entry(class).or_default() += 1;
        }
        println!("A7 COVER_CLASS group={name} kind=graphics_stage ids={} classes=[{}]", g.stages.len(), counts(&s_tally));
        println!("A7 COVER_CLASS group={name} kind=graphics_pair ids={} classes=[{}] keys_with_a_stored_refusal_and_no_record=[{}]", g.pairs.len(), counts(&p_tally), counts(&g.key_refused));
        if !g.unreadable.is_empty() {
            println!("A7 COVER_UNREADABLE group={name} [{}]", g.unreadable.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","));
        }
    }
    println!("A7 COVER_TOTAL distinct_compute_ids={} not_found={not_found} seconds={:.1}", all_group.compute.len(), begun.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_key_list_row_and_a_log_row_name_compute_ids_and_a_missing_file_is_unreadable_not_found() {
        let dir = std::env::temp_dir().join(format!("ds-cover-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("run")).unwrap();
        std::fs::write(dir.join("run").join("dsport.log"),
            "[ 1.0][gpu-gfx] I: NFRAME LIVE store_refused store_miss compute id=00000000000000ab wave64=true spec_marks=false\nnoise\n[ 2.0] store_miss compute id=00000000000000cd wave64=false\n[ 3.0] NFRAME LIVE store_refused store_resource_spec_ambiguous compute id=00000000000000ef wave64=true spec_marks=false\n[ 4.0] not a refusal compute id=00000000000000ff wave64=true\n").unwrap();
        let mut g = Group::default();
        read_log(&mut g, &dir.join("run").join("dsport.log"));
        assert_eq!(g.compute.keys().copied().collect::<Vec<_>>(), vec![(0xab, true), (0xcd, false), (0xef, true)]);
        assert_eq!(g.log_names[&(0xef, true)].iter().cloned().collect::<Vec<_>>(), vec!["store_resource_spec_ambiguous".to_owned()]);
        read_log(&mut g, &dir.join("nothing.log"));
        assert_eq!(g.unreadable.get("log"), Some(&1));
        // A store root with no saves folder is counted by name.
        let mut cache = KeyCache::default();
        read_store(&mut g, &mut cache, &dir.join("no-store"));
        assert_eq!(g.unreadable.get("store_without_saves"), Some(&1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_game_program_is_the_files_class_when_the_executable_holds_it_too_and_built_wins_over_refused() {
        assert_eq!(GameCompute::Built { eboot: true }.class(), "eboot_built");
        assert_eq!(GameCompute::Refused { name: "cross_lane_unproven".into(), eboot: false }.class(), "file_refused:cross_lane_unproven");
        assert!(GameCompute::Built { eboot: false }.built() && !GameCompute::Refused { name: "x".into(), eboot: true }.built());
    }

    #[test]
    fn a_shape_is_judged_by_the_dispatchs_compare_for_each_image_and_nothing_else() {
        use rdna::translate::{ImageDim, MimgFacts, NumClass};
        let img = |dim, class| ResSpec::Image { dim, class, depth: false };
        let kinds = vec![rdna::analysis::ResKind::Buffer, rdna::analysis::ResKind::Image, rdna::analysis::ResKind::ImageTable];
        let mut mimg = BTreeMap::new();
        mimg.insert(1, MimgFacts { dims: [5u8].into_iter().collect(), ..Default::default() });
        let code = RecordCode { kinds, mimg };
        let buf = ResSpec::Buffer { format: 0, dst_sel: 0 };
        let record = [buf, img(ImageDim::D2Array, NumClass::Any), img(ImageDim::CubeArray, NumClass::Any)];
        // The T#'s own specs: a 2D image read as the one-layer array, a cube table entry.
        let shape = [buf, img(ImageDim::D2, NumClass::Float), img(ImageDim::Cube, NumClass::Float)];
        assert_eq!(shape_fit(&record, &shape, &code, &rdna::translate::ViewOffer::default()), ShapeFit::ArrayOf2D);
        // The same spec fits as it did.
        let shape = [buf, img(ImageDim::D2Array, NumClass::Uint), img(ImageDim::CubeArray, NumClass::Float)];
        assert_eq!(shape_fit(&record, &shape, &code, &rdna::translate::ViewOffer::default()), ShapeFit::Fits);
        // A table's entry has no array view of a 2D T#: the entry rule (`spec_fits`) alone.
        let shape = [buf, img(ImageDim::D2Array, NumClass::Float), img(ImageDim::D2, NumClass::Float)];
        assert!(matches!(shape_fit(&record, &shape, &code, &rdna::translate::ViewOffer::default()), ShapeFit::Differs(_)));
        // Another count of resources is named apart.
        assert_eq!(shape_fit(&record, &shape[..2], &code, &rdna::translate::ViewOffer::default()), ShapeFit::Resources);
    }

    #[test]
    fn a_shape_whose_t_sharp_is_another_dimension_is_covered_by_its_view_and_the_device_offer_is_named() {
        use rdna::translate::{ImageDim::*, MimgFacts, NumClass, ViewOffer};
        let img = |dim, class| ResSpec::Image { dim, class, depth: false };
        let facts = |dim: u8| MimgFacts { dims: [dim].into_iter().collect(), ..Default::default() };
        let one = |slot: ResSpec, dim: u8, table: bool| {
            let kind = if table { rdna::analysis::ResKind::ImageTable } else { rdna::analysis::ResKind::Image };
            let mut mimg = BTreeMap::new();
            mimg.insert(0, facts(dim));
            (vec![slot], RecordCode { kinds: vec![kind], mimg })
        };
        let none = ViewOffer::default();
        let all = ViewOffer { cube_array: true, sampled_2d_of_3d: true, storage_2d_of_3d: true };
        // (T# dimension, the record's form, the code's DIM): each is a view Vulkan makes and the engine builds, with a device that offers nothing optional.
        for (own, form, dim) in [(D1, D1Array, 4u8), (D2Msaa, D2MsaaArray, 7), (D1Array, D1, 0), (D2Array, D2, 1), (D2MsaaArray, D2Msaa, 6), (Cube, D2, 1), (CubeArray, D2Array, 5)] {
            let (record, code) = one(img(form, NumClass::Any), dim, false);
            assert_eq!(shape_fit(&record, &[img(own, NumClass::Float)], &code, &none), ShapeFit::View, "{own:?} as {form:?}");
            // Where the facts do not name the form, or the class differs, the view is not made.
            let (record, code) = one(img(form, NumClass::Any), (dim + 2) % 8, false);
            assert!(!matches!(shape_fit(&record, &[img(own, NumClass::Float)], &code, &all), ShapeFit::View), "{own:?} as {form:?}: other DIM");
            let (record, code) = one(img(form, NumClass::Float), dim, false);
            assert!(matches!(shape_fit(&record, &[img(own, NumClass::Uint)], &code, &all), ShapeFit::Differs(_)), "{own:?} as {form:?}: class");
        }
        // A cube array view of a 2D-array T# needs `imageCubeArray`: named where the device lacks it, a view where it has it.
        let (record, code) = one(img(CubeArray, NumClass::Any), 3, false);
        assert_eq!(shape_fit(&record, &[img(D2Array, NumClass::Float)], &code, &none), ShapeFit::ViewUnoffered("image_view_cube_array_unoffered"));
        assert_eq!(shape_fit(&record, &[img(D2Array, NumClass::Float)], &code, &all), ShapeFit::View);
        // A volume as 2D is a view the engine builds where the device offers it (the image is made `2D_VIEW_COMPATIBLE`), named where it does not; a volume as a 2D
        // array and a 2D T# as a cube have none: a different spec, as before.
        let (record, code) = one(img(D2, NumClass::Any), 1, false);
        assert_eq!(shape_fit(&record, &[img(D3, NumClass::Float)], &code, &all), ShapeFit::View);
        assert!(matches!(shape_fit(&record, &[img(D3, NumClass::Float)], &code, &none), ShapeFit::ViewUnoffered(_)));
        let (record, code) = one(img(D2Array, NumClass::Any), 5, false);
        assert!(matches!(shape_fit(&record, &[img(D3, NumClass::Float)], &code, &all), ShapeFit::Differs(_)));
        let (record, code) = one(img(D2, NumClass::Any), 1, false);
        let (record, code) = one(img(Cube, NumClass::Any), 3, false);
        assert!(matches!(shape_fit(&record, &[img(D2, NumClass::Float)], &code, &all), ShapeFit::Differs(_)));
        // Must change nothing: an image table's entry takes no view, the same spec fits, and a 2D T# on a 2D-array form is the one-layer array.
        let (record, code) = one(img(D2Array, NumClass::Any), 5, true);
        assert!(matches!(shape_fit(&record, &[img(Cube, NumClass::Float)], &code, &all), ShapeFit::Differs(_)));
        let (record, code) = one(img(D2Array, NumClass::Any), 5, false);
        assert_eq!(shape_fit(&record, &[img(D2Array, NumClass::Uint)], &code, &none), ShapeFit::Fits);
        assert_eq!(shape_fit(&record, &[img(D2, NumClass::Float)], &code, &none), ShapeFit::ArrayOf2D);
    }

    #[test]
    fn the_view_forms_of_a_record_list_every_t_sharp_dimension_its_declared_dimension_takes() {
        use rdna::translate::{ImageDim::*, MimgFacts, NumClass, ViewOffer};
        let img = |dim| ResSpec::Image { dim, class: NumClass::Any, depth: false };
        let code = |kind, dim: u8| {
            let mut mimg = BTreeMap::new();
            mimg.insert(0, MimgFacts { dims: [dim].into_iter().collect(), ..Default::default() });
            RecordCode { kinds: vec![kind], mimg }
        };
        let image = rdna::analysis::ResKind::Image;
        let (none, all) = (ViewOffer::default(), ViewOffer { cube_array: true, sampled_2d_of_3d: true, storage_2d_of_3d: true });
        // A DIM 5 program (2D array): the 2D T# (one layer), a cube and a cube array (their 2D-array views); not the volume (no descriptor takes it).
        let mut got: Vec<_> = view_forms(&[img(D2Array)], &code(image, 5), &all).into_iter().map(|(own, ..)| format!("{own:?}")).collect();
        got.sort();
        assert_eq!(got, ["Cube", "CubeArray", "D2"]);
        // DIM 1 (2D): the 2D-array T# (its first layer), a cube and a cube array, and the volume (a 2D view of a 3D image).
        let mut got: Vec<_> = view_forms(&[img(D2)], &code(image, 1), &all).into_iter().map(|(own, ..)| format!("{own:?}")).collect();
        got.sort();
        assert_eq!(got, ["Cube", "CubeArray", "D2Array", "D3"]);
        // DIM 3 (cube array): the 2D-array T# only where the device offers the cube array, and the list says so.
        assert_eq!(view_forms(&[img(CubeArray)], &code(image, 3), &all), vec![(D2Array, CubeArray, true)]);
        assert_eq!(view_forms(&[img(CubeArray)], &code(image, 3), &none), vec![(D2Array, CubeArray, false)]);
        // The one-dimension families: 1D, multisampled and their arrays.
        assert_eq!(view_forms(&[img(D1Array)], &code(image, 4), &none), vec![(D1, D1Array, true)]);
        assert_eq!(view_forms(&[img(D2MsaaArray)], &code(image, 7), &none), vec![(D2Msaa, D2MsaaArray, true)]);
        assert_eq!(view_forms(&[img(D1)], &code(image, 0), &none), vec![(D1Array, D1, true)]);
        // Must change nothing: an image table lists none, a resource that is no image none, a record whose resource count differs none.
        assert!(view_forms(&[img(D2Array)], &code(rdna::analysis::ResKind::ImageTable, 5), &all).is_empty());
        assert!(view_forms(&[ResSpec::Sampler], &code(rdna::analysis::ResKind::Sampler, 5), &all).is_empty());
        assert!(view_forms(&[img(D2), img(D2)], &code(image, 1), &all).is_empty());
    }
}
