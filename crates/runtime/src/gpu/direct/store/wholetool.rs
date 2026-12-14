//! `--native-objects whole-dry <game-folder> [<existing-shared-root>]` and `whole <game-folder> <new-root>`: the whole-game
//! store's counts, its coverage of an existing store's records, and its build (lane ss).
//!
//! The dry run reads the game's bundles (`wholeset::scan`), finds each distinct stage's facts (its images, typed buffers
//! and exports) and prints, per axis, how many variants the enumerator lists and which stages it refuses by name. Nothing is
//! translated, compiled or written (but the compute programs and every listed pair, which are translated in their one form for the refusals by name). With an existing shared root it also checks, for every graphics record in it, that the
//! record is one of the variants the enumerator lists for the pair of the game's files that has the same code (the
//! coverage of the rule against what real draws asked for), and names the field where it is not.

use super::fromsave::PushFits;
use super::wholeset::{self, Entry, GameSet, MrtClasses};
use super::{Program, StageRecord};
use crate::gpu::native_frame::stagedecode::{DeviceFacts, push_fits};
use rdna::translate::ResSpec;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

mod buffered;
#[cfg(test)]
mod two_compute_ab;
#[cfg(test)]
mod shape_check;

/// What one pair lists: the variants of both stages and how many records they make.
pub(super) struct PairPlan<'a> {
    pub vs: &'a Entry,
    pub ps: Option<&'a Entry>,
    pub mrt: Vec<MrtClasses>,
}

impl PairPlan<'_> {
    pub(super) fn count(&self) -> u64 {
        let vs = self.vs.forms.len() as u64 * self.vs.resources.as_ref().map_or(0, |r| r.len() as u64);
        let ps = self.ps.map_or(1, |p| self.mrt.len() as u64 * p.resources.as_ref().map_or(0, |r| r.len() as u64));
        vs * ps
    }

    /// The factors of the product: the pixel stage's resource variants (image classes and dimensions), its MRT forms, and the
    /// vertex stage's forms times resource variants.
    fn factors(&self) -> (u64, u64, u64) {
        let pres = self.ps.map_or(1, |p| p.resources.as_ref().map_or(0, |r| r.len() as u64));
        let vs = self.vs.forms.len() as u64 * self.vs.resources.as_ref().map_or(0, |r| r.len() as u64);
        (pres, self.mrt.len().max(1) as u64, vs)
    }

    /// The refusal name of a pair over the cap: `image_product_unbuilt` when the pixel stage's image product is its largest factor.
    pub(super) fn over_cap_name(&self) -> &'static str {
        let (images, mrt, vs) = self.factors();
        if images >= mrt && images >= vs { "image_product_unbuilt" } else { "variant_product_over_cap" }
    }

    /// The line that lists one unbuilt pair with its product (the owner's list of what the image lane must cut).
    fn unbuilt_line(&self, name: &str) -> String {
        let (images, mrt, vs) = self.factors();
        format!("A7 WHOLE_UNBUILT {name} vs={:016x} ps={:016x} records={} pixel_image_variants={images} mrt_forms={mrt} vertex_forms_x_resources={vs} pixel_images={}",
            self.vs.stage.code_hash, self.ps.map_or(0, |p| p.stage.code_hash), self.count(), self.ps.map_or(0, |p| p.facts.images.len()))
    }
}

/// The records one pair may make in a build. The earlier cap of 16 (the owner's decision of 12-06: build the 11,046 pairs of
/// 16 records or fewer, 17.6 GB) left 101 pairs out because their unfiltered images each took three classes. Those images are
/// one class-agnostic form now (`wholeset::image_choices`, `NumClass::Any`), and the largest pair of the game's files is 64
/// records, so this cap lists every pair; it stays as the stop for a set of files that has a larger one. A pair over it whose
/// largest factor is the pixel stage's image product is `image_product_unbuilt`, any other is `variant_product_over_cap`; each
/// is listed with its product. `DS_WHOLE_PAIR_CAP` can set another; the set id holds it.
pub(super) const PAIR_CAP: u64 = 64;

/// What a record took in the earlier whole-game build (190 GB over 603,617 records), and the size past which a build is not
/// started (the owner's limit for the store).
const BYTES_PER_RECORD: u64 = 315_000;
const STOP_BYTES: u64 = 60_000_000_000;

/// The enumerator's version: part of the set id, so a change of the rule makes every record stale.
const ENUMERATOR_VERSION: u32 = 6;

/// The cap a build uses: `DS_WHOLE_PAIR_CAP` (records one pair may make), else `PAIR_CAP`.
pub(super) fn pair_cap() -> u64 {
    std::env::var("DS_WHOLE_PAIR_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(PAIR_CAP)
}

/// The one worker budget the two overlapped halves of a whole-game load share. A fixed split leaves a half's workers idle at its own
/// barriers (the graphics batches' tails, the compute path scan and index fill) and after the shorter half ends, while the other half
/// still has keys. Under a governor every `parallel` called from a thread inside `enter` starts up to `budget` workers, but an item
/// runs only while it holds one of `budget` permits, so the load never has more items running than the budget and a free permit goes
/// to whichever half has an item left. The items, their order and every check are the same; only which thread runs one changes.
/// A `parallel` called from a worker (an item that fans out again) is not governed: it holds a permit already, so waiting for more
/// could deadlock, and it keeps its own `threads`. A caller that asks for one thread stays sequential.
pub(super) struct Governor {
    budget: usize,
    state: std::sync::Mutex<GovernorState>,
    freed: std::sync::Condvar,
}

#[derive(Default)]
struct GovernorState {
    in_flight: usize,
    peak: usize,
    waits: u64,
    waited_us: u128,
}

thread_local! {
    static GOVERNOR: std::cell::RefCell<Option<Arc<Governor>>> = const { std::cell::RefCell::new(None) };
}

/// While alive, `parallel` calls on this thread are governed; dropping it restores what the thread had before.
pub(super) struct GovernorScope {
    previous: Option<Arc<Governor>>,
}

impl Drop for GovernorScope {
    fn drop(&mut self) {
        GOVERNOR.with(|g| *g.borrow_mut() = self.previous.take());
    }
}

struct Permit<'a>(&'a Governor);

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        state.in_flight -= 1;
        drop(state);
        self.0.freed.notify_one();
    }
}

impl Governor {
    pub(super) fn new(budget: usize) -> Arc<Self> {
        Arc::new(Self { budget: budget.max(1), state: Default::default(), freed: Default::default() })
    }

    /// Governs the `parallel` calls this thread makes until the scope drops.
    pub(super) fn enter(self: &Arc<Self>) -> GovernorScope {
        GovernorScope { previous: GOVERNOR.with(|g| g.borrow_mut().replace(self.clone())) }
    }

    fn acquire(&self) -> Permit<'_> {
        let mut state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.in_flight >= self.budget {
            let waiting = Instant::now();
            while state.in_flight >= self.budget {
                state = self.freed.wait(state).unwrap_or_else(std::sync::PoisonError::into_inner);
            }
            state.waits += 1;
            state.waited_us += waiting.elapsed().as_micros();
        }
        state.in_flight += 1;
        state.peak = state.peak.max(state.in_flight);
        Permit(self)
    }

    /// `(budget, most items ever running at once, times a worker waited for a permit, ms the workers waited in total)`.
    pub(super) fn report(&self) -> (usize, usize, u64, u64) {
        let state = self.state.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        (self.budget, state.peak, state.waits, (state.waited_us / 1000) as u64)
    }
}

pub(super) fn parallel<T: Sync, R: Send>(items: &[T], threads: usize, work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let governor = if threads >= 2 { GOVERNOR.with(|g| g.borrow().clone()) } else { None };
    let workers = governor.as_ref().map_or(threads.max(1), |g| g.budget.min(items.len()).max(1));
    let next = AtomicUsize::new(0);
    let results: std::sync::Mutex<Vec<(usize, R)>> = std::sync::Mutex::new(Vec::with_capacity(items.len()));
    std::thread::scope(|s| {
        for _ in 0..workers {
            s.spawn(|| {
                let mut mine = Vec::new();
                loop {
                    // The permit comes first, so an item is claimed only by a worker that can start it.
                    let _permit = governor.as_deref().map(Governor::acquire);
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(item) = items.get(i) else { break };
                    mine.push((i, work(item)));
                }
                results.lock().unwrap().extend(mine);
            });
        }
    });
    let mut all = results.into_inner().unwrap();
    all.sort_by_key(|(i, _)| *i);
    all.into_iter().map(|(_, r)| r).collect()
}

const DEFAULT_THREADS: usize = 12;

fn threads_override() -> Option<usize> {
    std::env::var("DS_WHOLE_THREADS").ok().and_then(|v| v.parse().ok())
}

pub(super) fn threads() -> usize {
    threads_override().unwrap_or(DEFAULT_THREADS)
}

/// Reads the game's bundles. The progress is one row.
pub(super) fn load_set(game: &Path) -> Result<GameSet, String> {
    let start = Instant::now();
    let mut set = GameSet::default();
    let files = wholeset::scan(game, |folder, bytes| set.add_bundle(folder, bytes))?;
    println!("A7 WHOLE_FILES files={files} bundles={} distinct_vertex={} distinct_pixel={} pairs={} vertex_only={} pixel_unpaired={} compute_programs={} seconds={:.1}",
        set.bundles, set.file_stages(wholeset::BUNDLE_VERTEX), set.file_stages(wholeset::BUNDLE_PIXEL),
        set.pairs.len(), set.vertex_only.len(), set.pixel_unpaired.len(),
        set.programs_by_kind.get(&wholeset::BUNDLE_COMPUTE).copied().unwrap_or(0), start.elapsed().as_secs_f64());
    // The executable's built-in vertex and pixel objects, as stages and pairs (the two lines above counted the files' alone).
    let eboot = super::ebootset::read(game);
    let (files_vertex_only, files_pixel_unpaired) = (set.vertex_only.len(), set.pixel_unpaired.len());
    set.add_eboot(&eboot);
    println!("A7 WHOLE_EBOOT_GRAPHICS objects={} stages_new={} also_in_files={} vertex={} pixel={} adjacent_pairs={} join_listed={} join_refused_by_interface={} unresolved={} layout_only={} (vertex_only {}->{}, pixel_unpaired {}->{})",
        eboot.graphics.len(), set.eboot.len(), set.eboot_in_files,
        set.eboot.iter().filter(|&&i| set.stages[i].kind == wholeset::BUNDLE_VERTEX).count(),
        set.eboot.iter().filter(|&&i| set.stages[i].kind == wholeset::BUNDLE_PIXEL).count(),
        set.eboot_adjacent, set.all_pairs().len() - set.pairs.len() - join_of_files(&set), set.eboot_join_refused(),
        eboot.graphics_unresolved, eboot.graphics_layout_only, files_vertex_only, set.vertex_only.len(), files_pixel_unpaired, set.pixel_unpaired.len());
    let kinds: Vec<String> = set.programs_by_kind.iter().map(|(k, n)| format!("{k}={n}")).collect();
    println!("A7 WHOLE_PROGRAMS_BY_STAGE {}", kinds.join(","));
    let refused: Vec<String> = set.refused.iter().map(|(k, n)| format!("{k}={n}")).collect();
    println!("A7 WHOLE_FILE_REFUSALS [{}]", refused.join(","));
    for example in &set.file_exclusions {
        println!("A7 WHOLE_FILE_EXCLUDED name={} bundle={:016x} stage_index_and_kind={:?}", example.name, example.bundle, example.stage);
    }
    for (folder, (files, _)) in set.by_folder.iter().filter(|(_, (n, _))| *n > 0).take(0) {
        println!("A7 WHOLE_FOLDER {folder} files={files}");
    }
    Ok(set)
}

/// The join pairs of the files' stages alone (a vertex stage that stands alone in its bundle with a pixel stage that does): a vertex-only
/// stage is in no pair, so none of these is also a pair a bundle names.
fn join_of_files(set: &GameSet) -> usize {
    set.vertex_only.iter().filter(|i| !set.eboot.contains(i)).count() * set.pixel_unpaired.iter().filter(|i| !set.eboot.contains(i)).count()
}

/// Every distinct stage's entry (facts, forms, resource variants), made on `threads` threads.
pub(super) fn entries(set: &GameSet) -> Vec<Entry> {
    let start = Instant::now();
    let stages: Vec<Arc<wholeset::Stage>> = set.stages.clone();
    let out = parallel(&stages, threads(), |stage| Entry::of(stage.clone()));
    println!("A7 WHOLE_STAGES stages={} seconds={:.1}", out.len(), start.elapsed().as_secs_f64());
    out
}

fn histogram(values: impl Iterator<Item = u64>, cuts: &[u64]) -> String {
    let mut buckets = vec![0u64; cuts.len() + 1];
    for v in values {
        let at = cuts.iter().position(|&c| v <= c).unwrap_or(cuts.len());
        buckets[at] += 1;
    }
    let mut out = Vec::new();
    for (i, n) in buckets.iter().enumerate() {
        let label = match i {
            0 => format!("<={}", cuts[0]),
            i if i == cuts.len() => format!(">{}", cuts[cuts.len() - 1]),
            i => format!("<={}", cuts[i]),
        };
        out.push(format!("{label}:{n}"));
    }
    out.join(" ")
}

pub(super) fn run_dry(game: &Path, existing: Option<&Path>, device: DeviceFacts) -> Result<(), String> {
    // The one form is the bindless one (`Spec::bindless`): the translations below are made as a native store's are.
    super::tool::set_bindless_records(true);
    let set = load_set(game)?;
    let all = entries(&set);
    let mut refused: BTreeMap<&'static str, u32> = BTreeMap::new();
    let mut by_kind: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
    for e in &all {
        let slot = by_kind.entry(e.stage.kind).or_default();
        slot.0 += 1;
        if let Some(name) = e.refusal() {
            *refused.entry(name).or_default() += 1;
            slot.1 += 1;
        }
    }
    println!("A7 WHOLE_STAGE_REFUSALS vertex={}/{} pixel={}/{} names=[{}]",
        by_kind.get(&wholeset::BUNDLE_VERTEX).map_or(0, |x| x.1), by_kind.get(&wholeset::BUNDLE_VERTEX).map_or(0, |x| x.0),
        by_kind.get(&wholeset::BUNDLE_PIXEL).map_or(0, |x| x.1), by_kind.get(&wholeset::BUNDLE_PIXEL).map_or(0, |x| x.0),
        refused.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","));
    // The axes.
    let vs: Vec<&Entry> = all.iter().filter(|e| e.stage.kind == wholeset::BUNDLE_VERTEX && e.refusal().is_none()).collect();
    let ps: Vec<&Entry> = all.iter().filter(|e| e.stage.kind == wholeset::BUNDLE_PIXEL && e.refusal().is_none()).collect();
    println!("A7 WHOLE_AXIS vertex_forms: one_form_each={}/{} base_instance_slot={} (the draw passes the first instance), plain={}",
        vs.iter().filter(|e| e.forms.len() == 1).count(), vs.len(), vs.iter().filter(|e| e.forms[0].is_some()).count(), vs.iter().filter(|e| e.forms[0].is_none()).count());
    println!("A7 WHOLE_AXIS vertex_resource_variants {}", histogram(vs.iter().map(|e| e.resources.as_ref().map_or(0, |r| r.len() as u64)), &[1, 2, 4, 16, 64]));
    println!("A7 WHOLE_AXIS pixel_resource_variants {}", histogram(ps.iter().map(|e| e.resources.as_ref().map_or(0, |r| r.len() as u64)), &[1, 2, 4, 16, 64]));
    let mrt = |e: &Entry| {
        let px = e.stage.view.pixel().unwrap();
        wholeset::mrt_variants(px.export_formats, &e.facts).len() as u64
    };
    println!("A7 WHOLE_AXIS pixel_mrt_variants {}", histogram(ps.iter().map(|e| mrt(e)), &[1, 3, 9, 27]));
    let untyped_unexported = ps.iter().filter(|e| {
        let px = e.stage.view.pixel().unwrap();
        !wholeset::mrt_unexported(px.export_formats, e.facts.exports).is_empty()
    }).count();
    let untyped_exported = ps.iter().filter(|e| {
        let px = e.stage.view.pixel().unwrap();
        !wholeset::mrt_slots(px.export_formats, e.facts.exports).is_empty()
    }).count();
    println!("A7 WHOLE_AXIS pixel_untyped_export_slots: stages_with_exported_slot={untyped_exported} stages_with_unexported_32bit_format_slot={untyped_unexported}");
    // The vertex attribute fetches of the refused stages, by what leaves their class unknown (the stages are not in `vs`).
    let mut unknown: BTreeMap<&'static str, u32> = BTreeMap::new();
    let mut unknown_stages = 0u32;
    let typed_vs_all = all.iter().filter(|e| e.stage.kind == wholeset::BUNDLE_VERTEX && !e.facts.formatted.is_empty()).count();
    for e in all.iter().filter(|e| e.stage.kind == wholeset::BUNDLE_VERTEX && !e.facts.fmt_unknown.is_empty()) {
        unknown_stages += 1;
        for why in &e.facts.fmt_unknown {
            *unknown.entry(why).or_default() += 1;
        }
    }
    println!("A7 WHOLE_AXIS vertex_attr_class_unknown (an input of each class on three Locations, no refusal): stages={unknown_stages} of {typed_vs_all} fetches_without_a_class_by_cause=[{}]", unknown.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","));
    {
        let most = vs.iter().map(|e| e.facts.fmt_locations).max().unwrap_or(0);
        println!("A7 WHOLE_AXIS vertex_input_locations: max={most} over16={} over32={} (the device's maxVertexInputAttributes; an input of each class on three Locations for a fetch the code gives no class)", vs.iter().filter(|e| e.facts.fmt_locations > 16).count(), vs.iter().filter(|e| e.facts.fmt_locations > 32).count());
    }
    let typed_vs = vs.iter().filter(|e| !e.facts.formatted.is_empty()).count();
    let typed_ps = ps.iter().filter(|e| !e.facts.formatted.is_empty()).count();
    println!("A7 WHOLE_AXIS typed_buffers (read at run time): vertex_stages={typed_vs} pixel_stages={typed_ps}");
    println!("A7 WHOLE_AXIS vertex_fetch_index_not_attribute: vertex_stages_with_a_formatted_access_that_is_not_an_attribute={} of {typed_vs} (no refusal: the program computes the index, vertex pulling, so the access is a texel buffer element; an id or instance id plus a user word is an attribute with a start; the draw names a stride or offset no texel buffer takes)", vs.iter().filter(|e| e.facts.fmt_index_other).count());
    // The compute programs: one record each (the wave size from the object's own dispatch modifier, the resources by the same one
    // form as the graphics stages).
    {
        let start = Instant::now();
        let compute = compute_set(game)?;
        println!("A7 WHOLE_COMPUTE_SET programs={} distinct_records={} one_form_each=true wave64={} wave32={} programs_with_typed_buffers={} programs_with_images={} refused=[{}] seconds={:.1}",
            compute.programs, compute.records.len(), compute.wave64, compute.records.len() as u32 - compute.wave64, compute.buffers_rt, compute.image_programs,
            compute.refused.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","), start.elapsed().as_secs_f64());
        // Each distinct program lowered in its one form, as the build does (translation, warnings, layout, recipe): the refusals by name.
        let start = Instant::now();
        let records: Vec<&ComputeRecord> = compute.records.iter().collect();
        let lowered = parallel(&records, threads(), |r| super::compute::lower(&r.capture, r.wave64, Some(&r.specs)));
        let mut census = super::compute::Census::default();
        for l in &lowered {
            census.note(l);
        }
        // `DS_FORM_DUMP=<n>`: the code of that many programs of each refusal.
        let dump = std::env::var("DS_FORM_DUMP").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
        let mut shown: BTreeMap<String, u32> = BTreeMap::new();
        for (r, l) in records.iter().zip(&lowered) {
            let Err(refusal) = l else { continue };
            let key = format!("{}:{}", refusal.name, refusal.detail);
            let n = shown.entry(key.clone()).or_default();
            if *n < dump {
                *n += 1;
                println!("A7 FORM_DUMP compute {key} code={:016x}", r.capture.code_hash);
                if let Ok(insts) = rdna::decode_program(&r.capture.code) {
                    for i in &insts {
                        println!("  {:4x}: {}", i.pc, rdna::disasm(i));
                    }
                }
            }
        }
        for row in census.rows("whole_dry") {
            println!("A7 {row} seconds={:.1}", start.elapsed().as_secs_f64());
        }
        // The executable's built-in programs, each lowered in its one form as the file's are (a separate census: the lines above
        // count the files' programs only).
        println!("A7 WHOLE_EBOOT_SET programs={} unresolved={} layout_only={} graphics_objects={} also_in_files={} unread={} refused=[{}]",
            compute.eboot_programs, compute.eboot_unresolved, compute.eboot_layout_only, compute.eboot_graphics_objects, compute.eboot_also_in_files,
            compute.eboot_unread.unwrap_or("-"), compute.eboot_refused.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","));
        {
            let e = super::ebootset::read(game);
            println!("A7 WHOLE_EBOOT_PLACED objects_by_slot={} by_code={} by_both={} layout_agrees={} layout_differs={} (every object the game's own slots or code place; the layout only checks)", e.by_slot, e.by_code, e.by_both, e.layout_agrees, e.layout_differs);
        }
        if compute.eboot_unresolved != 0 {
            println!("A7 WHOLE_EBOOT_REFUSED name={} count={}", super::ebootset::UNRESOLVED, compute.eboot_unresolved);
        }
        if compute.eboot_layout_only != 0 {
            println!("A7 WHOLE_EBOOT_REFUSED name={} count={}", super::ebootset::LAYOUT_ONLY, compute.eboot_layout_only);
        }
        let start = Instant::now();
        let records: Vec<&ComputeRecord> = compute.eboot.iter().collect();
        let lowered = parallel(&records, threads(), |r| super::compute::lower(&r.capture, r.wave64, Some(&r.specs)));
        let mut census = super::compute::Census::default();
        for l in &lowered {
            census.note(l);
        }
        for row in census.rows("whole_dry_eboot") {
            println!("A7 {row} seconds={:.1}", start.elapsed().as_secs_f64());
        }
    }
    // The one-form axes: how many programs each rule covers, and the limits the draw side names a hole for.
    {
        let lim = crate::gpu::vk::ctx().limits.max_fragment_output_attachments;
        // The Locations before the code is typed (every untyped exported slot writes three) and after (`mrt_export_classes`), per
        // pixel stage; the class of every untyped exported slot; the opcodes that left a slot unknown.
        let (mut before_over, mut after_over, mut max_before, mut max_after) = (0u32, 0u32, 0u32, 0u32);
        // The same after the stage's form is fitted to the device's Locations (`rdna::translate::mrt_fit`), and the stages it cut.
        let (mut fit_over, mut max_fit, mut cut_stages) = (0u32, 0u32, 0u32);
        let mut cut_slots = [0u32; 3];
        {
            let c = crate::gpu::vk::ctx();
            let l = &c.limits;
            // (The device is created with dualSrcBlend whenever it supports it: `vk/mod.rs`, the device features.)
            let dual = unsafe { c.instance.get_physical_device_features(c.pdev) }.dual_src_blend != 0;
            println!("A7 OUTPUT_LIMITS maxColorAttachments={} maxFragmentOutputAttachments={} maxFragmentDualSrcAttachments={} dualSrcBlend_supported_and_enabled={dual}",
                l.max_color_attachments, l.max_fragment_output_attachments, l.max_fragment_dual_src_attachments);
        }
        // The second forms a session can need at most (`native_frame::forms`): per stage, the keys that type the slots the fit dropped a
        // class from (each such slot: none, or one of the dropped classes; the all-none key is the stored form), and the dual-source
        // form (a program that exports slots 0 and 1 with slot 1 able to be a float: one per class slot 0 can be typed as).
        let (mut class_forms, mut class_stages, mut dual_candidates, mut dual_forms) = (0u64, 0u32, 0u32, 0u64);
        let mut slots = [0u32; 6];
        let mut dumped = 0u32;
        let mut causes: BTreeMap<&'static str, u32> = BTreeMap::new();
        let mut after_hist: BTreeMap<u32, u32> = BTreeMap::new();
        for e in &ps {
            let px = e.stage.view.pixel().unwrap();
            let fmt = |n: usize| ((px.export_formats >> (4 * n)) & 0xf) as u8;
            let unfit = wholeset::mrt_unfit(px.export_formats, &e.facts);
            let typed: [rdna::translate::MrtSpec; 8] = std::array::from_fn(|n| rdna::translate::MrtSpec { export_format: fmt(n), class: unfit[n], swz: 0 });
            let fitted_classes = wholeset::mrt_variants(px.export_formats, &e.facts)[0];
            let fitted: [rdna::translate::MrtSpec; 8] = std::array::from_fn(|n| rdna::translate::MrtSpec { export_format: fmt(n), class: fitted_classes[n], swz: 0 });
            let untyped_all: [rdna::translate::MrtSpec; 8] = std::array::from_fn(|n| rdna::translate::MrtSpec { export_format: fmt(n), class: rdna::translate::MRT_SPLIT, swz: 0 });
            let (before, after) = (rdna::translate::mrt_location_count(&untyped_all, u32::from(e.facts.exports)), rdna::translate::mrt_location_count(&typed, u32::from(e.facts.exports)));
            let fit = rdna::translate::mrt_location_count(&fitted, u32::from(e.facts.exports));
            {
                let keys: u64 = (0..8)
                    .filter(|&n| e.facts.exports >> n & 1 != 0)
                    .map(|n| 1 + rdna::translate::mrt_slot_classes(&typed[n]).iter().filter(|c| !rdna::translate::mrt_slot_classes(&fitted[n]).contains(c)).count() as u64)
                    .product::<u64>()
                    - 1;
                class_forms += keys;
                class_stages += u32::from(keys > 0);
                if e.facts.exports & 3 == 3 && rdna::translate::mrt_slot_classes(&typed[1]).contains(&0) {
                    dual_candidates += 1;
                    dual_forms += if rdna::translate::mrt_untyped(fmt(0)) { rdna::translate::mrt_slot_classes(&typed[0]).len() as u64 } else { 1 };
                }
            }
            before_over += u32::from(before > lim);
            after_over += u32::from(after > lim);
            fit_over += u32::from(fit > lim);
            max_fit = max_fit.max(fit);
            if fit < after {
                cut_stages += 1;
                for n in (0..8).filter(|&n| e.facts.exports >> n & 1 != 0) {
                    for &c in rdna::translate::mrt_slot_classes(&typed[n]).iter().filter(|c| !rdna::translate::mrt_slot_classes(&fitted[n]).contains(c)) {
                        cut_slots[c as usize] += 1;
                    }
                }
            }
            // The stages the draw cannot map (`mrt_untyped_over_locations`): the code hash, each exported slot's export format,
            // class and the opcode that left it unknown, so the reason is on the line; `DS_OVER_DUMP=1` adds the code.
            if after > lim {
                let slots: Vec<String> = (0..8).filter(|&n| e.facts.exports >> n & 1 != 0).map(|n| {
                    let cause = e.facts.causes.iter().find(|&&(c, _)| c == n).map_or("-", |&(_, name)| name);
                    format!("{n}:fmt{}:class{}:{cause}", fmt(n), typed[n].class)
                }).collect();
                println!("A7 WHOLE_OVER_STAGE ps={:016x} locations={after} fitted_locations={fit} slots=[{}]", e.stage.code_hash, slots.join(","));
                // The per-stage output map: each exported slot's export format, the classes the code leaves it (before the fit) and the
                // classes the one form keeps, with the Locations of the unfitted and the fitted layouts (every output a vec4 at
                // Component 0, Index 0; no output is declared at Index 1: the translator makes no dual-source output).
                let (at_before, at_after) = (rdna::translate::mrt_locations(&typed, u32::from(e.facts.exports)), rdna::translate::mrt_locations(&fitted, u32::from(e.facts.exports)));
                let names = |m: &rdna::translate::MrtSpec| -> String {
                    rdna::translate::mrt_slot_classes(m).iter().map(|&c| ["float", "sint", "uint"][c as usize]).collect::<Vec<_>>().join("+")
                };
                let spans = |at: u32, m: &rdna::translate::MrtSpec| -> String {
                    rdna::translate::mrt_slot_classes(m).iter().enumerate().map(|(k, &c)| format!("{}@L{}", ["float", "sint", "uint"][c as usize], at + k as u32)).collect::<Vec<_>>().join(",")
                };
                for n in (0..8).filter(|&n| e.facts.exports >> n & 1 != 0) {
                    let cause = e.facts.causes.iter().find(|&&(c, _)| c == n).map_or("-", |&(_, name)| name);
                    println!("A7 OUTPUT_MAP ps={:016x} slot={n} export_format={} classes_by_code={} cause={cause} locations_unfitted=[{}] classes_kept={} locations_fitted=[{}] component=0..3 index=0",
                        e.stage.code_hash, fmt(n), names(&typed[n]), spans(at_before[n], &typed[n]), names(&fitted[n]), spans(at_after[n], &fitted[n]));
                }
                if std::env::var("DS_OVER_DUMP").is_ok() {
                    if let Ok(insts) = rdna::decode_program(&e.stage.code) {
                        for i in &insts {
                            println!("  {:4x}: {}", i.pc, rdna::disasm(i));
                        }
                    }
                }
            }
            (max_before, max_after) = (max_before.max(before), max_after.max(after));
            *after_hist.entry(after).or_default() += 1;
            for n in (0..8).filter(|&n| e.facts.exports >> n & 1 != 0 && rdna::translate::mrt_untyped(fmt(n))) {
                let k = match typed[n].class { 0 => 0, 1 => 1, 2 => 2, rdna::translate::MRT_INTS => 3, rdna::translate::MRT_FLOAT_SINT | rdna::translate::MRT_FLOAT_UINT => 4, _ => 5 };
                slots[k] += 1;
            }
            for &(n, name) in &e.facts.causes {
                if rdna::translate::mrt_untyped(fmt(n)) {
                    *causes.entry(name).or_default() += 1;
                }
            }
            // Diagnosis only: `DS_CLASS_DUMP=<cause>:<count>` prints the code of that many stages whose slot says nothing for that cause.
            if let Some((want, n)) = std::env::var("DS_CLASS_DUMP").ok().as_deref().and_then(|v| v.split_once(':')) {
                if dumped < n.parse::<u32>().unwrap_or(0) && e.facts.causes.iter().any(|&(_, name)| name == want) {
                    dumped += 1;
                    println!("A7 CLASS_DUMP cause={want} slots={:?}", e.facts.causes);
                    if let Ok(insts) = rdna::decode_program(&e.stage.code) {
                        for i in &insts {
                            println!("  {:4x}: {}", i.pc, rdna::disasm(i));
                        }
                    }
                }
            }
        }
        println!("A7 WHOLE_AXIS mrt_locations: pixel_stages={} locations_before_typing: max={max_before} over_device_limit({lim})={before_over}; after_typing: max={max_after} over_device_limit({lim})={after_over} histogram=[{}]",
            ps.len(), after_hist.iter().map(|(k, n)| format!("{k}:{n}")).collect::<Vec<_>>().join(","));
        println!("A7 WHOLE_AXIS mrt_slot_classes: untyped_exported_slots float={} sint={} uint={} sint_and_uint={} float_and_one_integer={} all_three_classes={}",
            slots[0], slots[1], slots[2], slots[3], slots[4], slots[5]);
        let mut by: Vec<(&&str, &u32)> = causes.iter().collect();
        by.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
        println!("A7 WHOLE_AXIS mrt_unknown_causes (the opcode behind the first component of an untyped exported slot that says nothing): {}",
            by.iter().take(40).map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","));
        println!("A7 WHOLE_AXIS mrt_fit: stages_cut={cut_stages} classes_dropped float={} sint={} uint={} locations_after_fit: max={max_fit} over_device_limit({lim})={fit_over}", cut_slots[0], cut_slots[1], cut_slots[2]);
        println!("A7 WHOLE_AXIS second_forms: class_forms_ceiling={class_forms} (stages={class_stages}) pixel_dual_source_candidates={dual_candidates} dual_forms_ceiling={dual_forms} total_ceiling={} budget={} (a ceiling: a form exists only for a (program, key) a draw uses; no census frame blends with a second source)", class_forms + dual_forms, crate::gpu::native_frame::forms::BUDGET);
        println!("A7 WHOLE_AXIS mrt_untyped_over_locations: pixel_stages_over_the_device_limit_after_typing={after_over} after_fit={fit_over} (named hole where it stays: the pair is not built and the draw names the same)");
        let (mut cube, mut compared, mut agnostic, mut tables, mut images) = (0u32, 0u32, 0u32, 0u32, 0u32);
        for e in vs.iter().chain(ps.iter()) {
            for (&i, u) in &e.facts.images {
                images += 1;
                tables += u32::from(e.facts.kinds[i] == rdna::analysis::ResKind::ImageTable);
                cube += u32::from(wholeset::image_dims(u).iter().any(|d| matches!(d, rdna::translate::ImageDim::Cube | rdna::translate::ImageDim::CubeArray)));
                compared += u32::from(u.compared);
                agnostic += u32::from(u.class_agnostic());
            }
        }
        println!("A7 WHOLE_AXIS image_forms: images={images} one_form_each=true cube_dim_images(always cube array)={cube} compared_images(always Dref)={compared} class_agnostic_images={agnostic} image_tables(one form each)={tables}");
    }
    let image_ps = ps.iter().filter(|e| !e.facts.images.is_empty()).count();
    let image_vs = vs.iter().filter(|e| !e.facts.images.is_empty()).count();
    println!("A7 WHOLE_AXIS image_stages vertex={image_vs} pixel={image_ps} max_images_vertex={} max_images_pixel={}",
        vs.iter().map(|e| e.facts.images.len()).max().unwrap_or(0), ps.iter().map(|e| e.facts.images.len()).max().unwrap_or(0));
    // The pairs.
    let index: BTreeMap<u64, usize> = set.stages.iter().enumerate().map(|(i, s)| (s.content.get(), i)).collect();
    let _ = index;
    let mut total = 0u64;
    let mut over = 0u32;
    let mut pair_refused: BTreeMap<&'static str, u32> = BTreeMap::new();
    let mut sizes = Vec::new();
    for (v, p) in set.all_pairs() {
        let (ve, pe) = (&all[v], &all[p]);
        if let Some(name) = ve.refusal().or_else(|| pe.refusal()) {
            *pair_refused.entry(name).or_default() += 1;
            continue;
        }
        let px = pe.stage.view.pixel().unwrap();
        if wholeset::output_locations(px.export_formats, &pe.facts) > crate::gpu::vk::ctx().limits.max_fragment_output_attachments {
            *pair_refused.entry("mrt_untyped_over_locations").or_default() += 1;
            continue;
        }
        let plan = PairPlan { vs: ve, ps: Some(pe), mrt: wholeset::mrt_variants(px.export_formats, &pe.facts) };
        let n = plan.count();
        if n > pair_cap() {
            over += 1;
            let name = plan.over_cap_name();
            *pair_refused.entry(name).or_default() += 1;
            println!("{}", plan.unbuilt_line(name));
            continue;
        }
        sizes.push(n);
        total += n;
    }
    println!("A7 WHOLE_PAIRS pairs={} listed={} records={total} over_pair_cap={over} refused=[{}] per_pair {}",
        set.all_pairs().len(), sizes.len(), pair_refused.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","),
        histogram(sizes.iter().copied(), &[1, 2, 4, 16, 64, 256, 1024]));
    // The interface by semantic (`rdna::translate::semantic`) over every pair: the pixel stage's variants before (the pair's own
    // SPI_PS_INPUT_CNTL words, `semantic_ps_input_controls`) and after (its own semantic words), the vertex stage's variants, and
    // the pairs the rule refuses.
    {
        use rdna::translate::semantic as sem;
        use super::super::store_id::{recorded_semantics, semantic_ps_input_controls};
        let (mut absent, mut unpadded, mut over, mut no_arrays, mut max_sem, mut max_out) = (0u32, 0u32, 0u32, 0u32, 0u32, 0u32);
        let mut before: BTreeMap<usize, std::collections::HashSet<Vec<rdna::translate::PsInput>>> = BTreeMap::new();
        let mut after: BTreeMap<usize, std::collections::HashSet<Vec<rdna::translate::PsInput>>> = BTreeMap::new();
        let mut vs_after: BTreeMap<usize, BTreeSet<Vec<(u8, u8)>>> = BTreeMap::new();
        let mut exported: BTreeMap<usize, usize> = BTreeMap::new();
        let mut absent_by: BTreeMap<(u32, u32), u32> = BTreeMap::new();
        let mut absent_stage: BTreeMap<(usize, u32), BTreeSet<usize>> = BTreeMap::new();
        for (v, p) in set.all_pairs() {
            let (vh, ph) = (&all[v].stage.view.header, &all[p].stage.view.header);
            let (Some(outputs), Some(inputs)) = (recorded_semantics(vh), recorded_semantics(ph)) else {
                no_arrays += 1;
                continue;
            };
            max_sem = outputs.iter().chain(&inputs).map(|w| w & 0xFF).fold(max_sem, u32::max);
            max_out = outputs.iter().map(|w| w & 0xFF).fold(max_out, u32::max);
            if let Some(Some((old, _))) = semantic_ps_input_controls(vh, ph) {
                before.entry(p).or_default().insert(old);
            }
            vs_after.entry(v).or_default().insert(sem::out_semantics(&outputs));
            exported.insert(v, sem::out_semantics(&outputs).iter().filter(|&&(p, _)| p != sem::ZERO_PARAM).count());
            if sem::presence(&outputs, &inputs).count_ones() as usize != inputs.len().min(32) {
                absent += 1;
                let have: BTreeSet<u32> = outputs.iter().map(|w| w & 0xFF).collect();
                for &w in inputs.iter().filter(|&&w| !have.contains(&(w & 0xFF))) {
                    *absent_by.entry((w & 0xFF, (w >> 28) & 3)).or_default() += 1;
                    absent_stage.entry((v, w & 0xFF)).or_default().insert(p);
                }
            }
            match sem::check(&outputs, &inputs).and_then(|()| sem::ps_inputs(&inputs)) {
                Ok(now) => {
                    after.entry(p).or_default().insert(now);
                }
                Err(sem::ABSENT) => unpadded += 1,
                Err(sem::OVER_LOCATIONS) => over += 1,
                Err(_) => {}
            }
        }
        println!("A7 WHOLE_AXIS semantic_absent_inputs (semantic:DEFAULT_VAL=pairs): {}; vertex_stages_with_an_absent_semantic={} distinct_absent_semantics={}",
            absent_by.iter().map(|((s, d), n)| format!("{s}:{d}={n}")).collect::<Vec<_>>().join(","),
            absent_stage.keys().map(|k| k.0).collect::<BTreeSet<_>>().len(), absent_by.keys().map(|k| k.0).collect::<BTreeSet<_>>().len());
        println!("A7 WHOLE_AXIS semantic_vertex_exports: vertex_stages={} exported_semantics: avg={:.1} max={} written_zero_by_the_interface_each=limit-exported (limit={})",
            exported.len(), exported.values().sum::<usize>() as f64 / exported.len().max(1) as f64, exported.values().max().copied().unwrap_or(0), sem::SEMANTIC_LOCATIONS);
        let worst = |m: &BTreeMap<usize, std::collections::HashSet<Vec<rdna::translate::PsInput>>>| m.values().map(|s| s.len()).max().unwrap_or(0);
        let more = |m: &BTreeMap<usize, std::collections::HashSet<Vec<rdna::translate::PsInput>>>| m.values().filter(|s| s.len() > 1).count();
        println!("A7 WHOLE_AXIS semantic_interface: pairs={} pixel_stages_variants_before: stages_with_more_than_one={} max={}; after: stages_with_more_than_one={} max={}; vertex_stages_variants_after: max={};             max_semantic={max_sem} max_output_semantic={max_out} limit={}; pairs_with_inputs_the_vertex_stage_lacks(DEFAULT_VAL by the presence word)={absent} pairs_ps_input_semantic_absent={unpadded} pairs_semantic_over_locations={over} pairs_without_semantic_arrays={no_arrays}",
            set.all_pairs().len(), more(&before), worst(&before), more(&after), worst(&after), vs_after.values().map(|s| s.len()).max().unwrap_or(0), sem::SEMANTIC_LOCATIONS);
    }
    let by_cap: Vec<String> = [1u64, 2, 4, 16, 64, 256, 1024, 4096].iter().map(|&cap| {
        let (n, r) = sizes.iter().filter(|&&s| s <= cap).fold((0u64, 0u64), |(n, r), &s| (n + 1, r + s));
        format!("cap{cap}:pairs={n},records={r}")
    }).collect();
    println!("A7 WHOLE_BY_CAP {}", by_cap.join(" "));
    // Where the records of the pairs over a 16-record cap come from: the product's factors, and the per-stage totals a
    // store of stage objects would hold (each stage variant once).
    let (mut big_pairs, mut big_records, mut mrt_dom, mut res_dom, mut form_dom) = (0u64, 0u64, 0u64, 0u64, 0u64);
    let mut ps_variants = 0u64;
    let mut seen_ps: BTreeSet<usize> = BTreeSet::new();
    let mut seen_vs: BTreeSet<usize> = BTreeSet::new();
    let mut vs_variants = 0u64;
    for (v, p) in set.all_pairs() {
        let (ve, pe) = (&all[v], &all[p]);
        if ve.refusal().is_some() || pe.refusal().is_some() { continue; }
        let px = pe.stage.view.pixel().unwrap();
        let mrt = wholeset::mrt_variants(px.export_formats, &pe.facts).len() as u64;
        let pres = pe.resources.as_ref().map_or(0, |r| r.len() as u64);
        let vres = ve.resources.as_ref().map_or(0, |r| r.len() as u64);
        let forms = ve.forms.len() as u64;
        if seen_ps.insert(p) { ps_variants += mrt * pres; }
        if seen_vs.insert(v) { vs_variants += forms * vres; }
        let n = forms * vres * mrt * pres;
        if n > 16 {
            big_pairs += 1;
            big_records += n;
            let top = [(mrt, 0u8), (pres, 1), (forms * vres, 2)].into_iter().max_by_key(|x| x.0).unwrap().1;
            match top { 0 => mrt_dom += 1, 1 => res_dom += 1, _ => form_dom += 1 }
        }
    }
    println!("A7 WHOLE_OVER16 pairs={big_pairs} records={big_records} largest_factor: mrt_classes={mrt_dom} pixel_images={res_dom} vertex_forms_images={form_dom}");
    println!("A7 WHOLE_STAGE_VARIANTS vertex_stage_variants={vs_variants} pixel_stage_variants={ps_variants} pair_records_total={total}");
    // The store's size before anything is built: records times the bytes a record took in the earlier build (190 GB for
    // 603,617 records). A build over STOP_BYTES is not started.
    println!("A7 WHOLE_ESTIMATE records={total} bytes_est={} stop_bytes={STOP_BYTES} within_stop={}", total.saturating_mul(BYTES_PER_RECORD), total.saturating_mul(BYTES_PER_RECORD) <= STOP_BYTES);
    let vo: u64 = set.vertex_only.iter().filter(|&&v| all[v].refusal().is_none())
        .map(|&v| all[v].forms.len() as u64 * all[v].resources.as_ref().map_or(0, |r| r.len() as u64)).sum();
    println!("A7 WHOLE_VERTEX_ONLY vertex_only_in_files={} records={vo}", set.vertex_only.len());
    let every_vs: u64 = vs.iter().map(|e| e.forms.len() as u64 * e.resources.as_ref().map_or(0, |r| r.len() as u64)).sum();
    println!("A7 WHOLE_VERTEX_ONLY_ALL_VS vertex_stages={} records_if_every_vertex_stage_also_has_no_pixel_stage={every_vs}", vs.len());
    // Every listed pair translated in its one form, as the build does (`make_programs`): the pairs whose translation refuses them by
    // name (a warning of the translator, an error) and the pairs made.
    {
        let start = Instant::now();
        let mut plans: Vec<PairPlan<'_>> = Vec::new();
        for (v, p) in set.all_pairs() {
            let (ve, pe) = (&all[v], &all[p]);
            let Some(px) = pe.stage.view.pixel() else { continue };
            if ve.refusal().is_some() || pe.refusal().is_some() || wholeset::output_locations(px.export_formats, &pe.facts) > crate::gpu::vk::ctx().limits.max_fragment_output_attachments {
                continue;
            }
            let plan = PairPlan { vs: ve, ps: Some(pe), mrt: wholeset::mrt_variants(px.export_formats, &pe.facts) };
            if plan.count() <= pair_cap() {
                plans.push(plan);
            }
        }
        for &v in &set.vertex_only {
            let plan = PairPlan { vs: &all[v], ps: None, mrt: Vec::new() };
            if all[v].refusal().is_none() && plan.count() <= pair_cap() {
                plans.push(plan);
            }
        }
        let made = parallel(&plans, threads(), |plan| make_programs(plan, device));
        let (mut ok, mut named_n) = (0u64, 0u64);
        let mut by_name: BTreeMap<&'static str, u32> = BTreeMap::new();
        for m in made {
            ok += m.programs.len() as u64;
            named_n += m.named.len() as u64;
            for (name, n) in m.refused {
                *by_name.entry(name).or_default() += n;
            }
            for (_, name) in m.named {
                *by_name.entry(name).or_default() += 1;
            }
        }
        println!("A7 WHOLE_TRANSLATE_GRAPHICS pairs_translated={} programs_made={ok} refused_by_translation={named_n} refused=[{}] seconds={:.1}",
            plans.len(), by_name.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","), start.elapsed().as_secs_f64());
    }
    // The forms of the graphics stages that the translation holds back (a warning of the translator): how many distinct stages hold
    // each, by what the code does. `DS_FORM_DUMP=<n>` prints the code of that many stages of each kind.
    {
        let dump = std::env::var("DS_FORM_DUMP").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0);
        let mut by_form: BTreeMap<String, (u32, u32)> = BTreeMap::new();
        for e in all.iter().filter(|e| e.refusal().is_none()) {
            let Ok(insts) = rdna::decode_program(&e.stage.code) else { continue };
            let kind = if e.stage.kind == wholeset::BUNDLE_VERTEX { "vs" } else { "ps" };
            let mut forms: BTreeSet<String> = BTreeSet::new();
            for i in &insts {
                if i.enc == rdna::Enc::Exp && i.exp_target() == 8 && i.exp_en() & 0xE != 0 {
                    forms.insert(format!("{kind} mrtz en={:#x} compr={}", i.exp_en(), i.exp_compr()));
                }
                if matches!(i.base_name(), Some("v_readlane_b32" | "v_readfirstlane_b32" | "v_writelane_b32")) {
                    forms.insert(format!("{kind} {}", i.base_name().unwrap_or("")));
                }
            }
            for form in forms {
                let slot = by_form.entry(form.clone()).or_default();
                slot.0 += 1;
                if slot.1 < dump {
                    slot.1 += 1;
                    println!("A7 FORM_DUMP {form} code={:016x}", e.stage.code_hash);
                    // `DS_FORM_HEX=1`: the code's words too (a test of the translation takes a program as words).
                    if std::env::var("DS_FORM_HEX").is_ok() {
                        println!("A7 FORM_HEX code={:016x} {}", e.stage.code_hash, e.stage.code.iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(" "));
                    }
                    for i in &insts {
                        println!("  {:4x}: {}", i.pc, rdna::disasm(i));
                    }
                }
            }
        }
        println!("A7 WHOLE_AXIS held_forms (distinct stages): {}", by_form.iter().map(|(k, v)| format!("{k}={}", v.0)).collect::<Vec<_>>().join(", "));
    }
    if let Some(root) = existing {
        check_existing(root, &set, &all, device, push_fits)?;
    }
    Ok(())
}

/// For each graphics record of an existing shared root: is it a variant the enumerator lists for the game's pair of the same code?
fn check_existing(root: &Path, set: &GameSet, all: &[Entry], device: DeviceFacts, fits: PushFits) -> Result<(), String> {
    let mut by_hash: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    for (i, e) in all.iter().enumerate() {
        by_hash.entry(e.stage.code_hash).or_default().push(i);
    }
    let mut dirs = Vec::new();
    collect_entries(root, &mut dirs);
    let mut records = Vec::new();
    for dir in &dirs {
        if let Ok(bytes) = std::fs::read(dir.join("record.a7p")) {
            if let Ok(program) = Program::decode(&bytes) {
                records.push(program);
            }
        }
    }
    let start = Instant::now();
    let results = parallel(&records, threads(), |rec| cover(rec, set, all, &by_hash, device, fits));
    let mut tally: BTreeMap<String, u32> = BTreeMap::new();
    for r in &results {
        *tally.entry(r.clone()).or_default() += 1;
    }
    let covered = results.iter().filter(|r| r.starts_with("covered")).count();
    println!("A7 WHOLE_COVER records={} covered={covered} seconds={:.1} by_result=[{}]", records.len(), start.elapsed().as_secs_f64(),
        tally.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","));
    Ok(())
}

fn collect_entries(root: &Path, out: &mut Vec<std::path::PathBuf>) {
    let Ok(rd) = std::fs::read_dir(root) else { return };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            if p.file_name().is_some_and(|n| n == "entries") {
                if let Ok(inner) = std::fs::read_dir(&p) {
                    out.extend(inner.flatten().map(|x| x.path()).filter(|x| x.join("record.a7p").is_file()));
                }
            } else if !p.file_name().is_some_and(|n| n == "tmp" || n == "refused" || n == "conflicts") {
                collect_entries(&p, out);
            }
        }
    }
}

fn spec_field_differences(a: &rdna::translate::Spec, b: &rdna::translate::Spec) -> Vec<&'static str> {
    let mut out = Vec::new();
    macro_rules! field { ($($f:ident),*) => { $( if a.$f != b.$f { out.push(stringify!($f)); } )* } }
    field!(stage, user_sgprs, user_base, wave64, ps_input_addr, ps_inputs, ps_words, barycentric, bary_gs, mrt, binding_base, early_tests, early_ok, tests_declare, pops_interlock, stencil_dropped, lane_pad, vs_out,
        hw_bounds, base_instance_sgpr, resources, lod_stats, lod_lean, write_marks, sgpr_ubo, known_active, dom_nest, reg_vars, lane_guards, mip_views,
        pkrtz_rtz, marks_untouched, touch_test, marks_part, marks_held, sgpr_pc, addresses, batched);
    out
}

/// The record as a draw's keys name it in the whole-game set: each formatted buffer converted by the card's own units
/// (`FORMAT_NATIVE`), as `stagedecode::rt_stage` makes it. The count of buffers changed.
fn rt_form(rec: &Program) -> Result<(Program, usize), &'static str> {
    let mut out = rec.clone();
    let mut changed = 0;
    for stage in std::iter::once(&mut out.vs).chain(out.ps.as_mut()) {
        let mut spec = stage.key_spec().map_err(|_| "spec_not_canonical")?;
        for r in spec.resources.iter_mut() {
            if let ResSpec::Buffer { format, .. } = *r {
                if format != 0 && format != rdna::translate::FORMAT_NATIVE {
                    *r = ResSpec::Buffer { format: rdna::translate::FORMAT_NATIVE, dst_sel: 0 };
                    changed += 1;
                }
            }
        }
        stage.spec = spec.to_words();
    }
    Ok((out, changed))
}

fn cover(rec: &Program, set: &GameSet, all: &[Entry], by_hash: &BTreeMap<u64, Vec<usize>>, device: DeviceFacts, fits: PushFits) -> String {
    let _ = set;
    let (rec_rt, rt_changed) = match rt_form(rec) { Ok(x) => x, Err(name) => return name.into() };
    let rec = &rec_rt;
    let Some(vs_candidates) = by_hash.get(&rec.vs.code_hash) else { return "vertex_code_not_in_files".into() };
    let ps_candidates: Vec<Option<usize>> = match &rec.ps {
        None => vec![None],
        Some(ps) => match by_hash.get(&ps.code_hash) {
            Some(c) => c.iter().map(|&i| Some(i)).collect(),
            None => return "pixel_code_not_in_files".into(),
        },
    };
    let mut best: Option<String> = None;
    let mut note = |s: String| { if best.as_ref().is_none_or(|b| s.len() < b.len()) { best = Some(s) } };
    let mut paired = false;
    for &vi in vs_candidates {
        for &pi in &ps_candidates {
            let (ve, pe) = (&all[vi], pi.map(|i| &all[i]));
            if let Some(name) = ve.refusal().or_else(|| pe.and_then(|p| p.refusal())) {
                note(format!("stage_refused:{name}"));
                continue;
            }
            paired = true;
            let Some(vres) = ve.resources.as_ref() else { continue };
            let pres_default: Vec<Vec<ResSpec>> = vec![Vec::new()];
            let (mrt, pres) = match pe {
                Some(p) => (wholeset::mrt_variants(p.stage.view.pixel().unwrap().export_formats, &p.facts), p.resources.as_ref().unwrap_or(&pres_default)),
                None => (vec![[0u8; 8]], &pres_default),
            };
            let mut closest_fields: Option<Vec<&'static str>> = None;
            for &form in &ve.forms {
                for vr in vres {
                    for classes in &mrt {
                        for pr in pres {
                            let made = wholeset::build_program(&device, fits, ve, form, vr, pe.map(|p| (p, classes, &pr[..])), None);
                            let Ok((made, _)) = made else { note(format!("build_refused:{}", made.err().unwrap())); continue };
                            let same_stage = |a: &StageRecord, b: &StageRecord| a.spec == b.spec;
                            let layout_same = (made.push, made.sgpr_pc, made.flags, &made.bindings) == (rec.push, rec.sgpr_pc, rec.flags, &rec.bindings);
                            if same_stage(&made.vs, &rec.vs) && made.ps.as_ref().zip(rec.ps.as_ref()).is_none_or(|(a, b)| same_stage(a, b)) && made.ps.is_some() == rec.ps.is_some() {
                                // A record with a typed buffer made its layout from the fixed-format translation: its layout is the draw's own to name.
                                if layout_same || rt_changed != 0 {
                                    // The pair's whole record count: a draw in a pair over 16 records is what a 16-record cap leaves out.
                                    let n = ve.forms.len() * vres.len() * mrt.len() * pres.len();
                                    return if n > 16 { "covered_pair_over_16".into() } else { "covered".into() };
                                }
                                note("layout_differs".into());
                                continue;
                            }
                            let mut fields: Vec<&'static str> = Vec::new();
                            if let (Ok(a), Ok(b)) = (made.vs.key_spec(), rec.vs.key_spec()) {
                                fields.extend(spec_field_differences(&a, &b).into_iter().map(|f| match f { "resources" => "vs.resources", x => x }));
                            }
                            if let (Some(a), Some(b)) = (&made.ps, &rec.ps) {
                                if let (Ok(a), Ok(b)) = (a.key_spec(), b.key_spec()) {
                                    fields.extend(spec_field_differences(&a, &b).into_iter().map(|f| match f { "resources" => "ps.resources", x => x }));
                                }
                            }
                            if closest_fields.as_ref().is_none_or(|c| fields.len() < c.len()) { closest_fields = Some(fields); }
                        }
                    }
                }
            }
            if let Some(f) = closest_fields { note(format!("spec_differs:{}", f.join("+"))); }
        }
    }
    if !paired && best.is_none() { return "no_candidate".into(); }
    best.unwrap_or_else(|| "no_variant".into())
}

pub(super) fn all_distinct(set: &GameSet) -> BTreeSet<u64> {
    set.stages.iter().map(|s| s.code_hash).collect()
}

/// The verbs of `--native-objects`: `whole-dry` counts and checks, `whole` builds into a new root.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Verb {
    Dry,
    Build,
    /// `whole-compute <game-folder> <capture-input-folder>`: the proof that a compute program made from the game's file is
    /// the program a capture of the game's own registration holds (read only, nothing built).
    Compute,
    /// `whole-cover <game-folder> <list-file>`: every program the sources in the list name, classed against the game's own programs
    /// (`wholecover`; read only).
    Cover,
}

impl Verb {
    pub(crate) fn parse(word: &str) -> Option<Self> {
        match word {
            "whole-dry" => Some(Self::Dry),
            "whole" => Some(Self::Build),
            "whole-compute" => Some(Self::Compute),
            "whole-cover" => Some(Self::Cover),
            _ => None,
        }
    }
}

/// One compute program of the game's files in its one form: the capture its object makes, the wave size and the resource specs
/// its own code gives (`wholeset::resource_variants`: one spec per resource).
pub(super) struct ComputeRecord {
    pub capture: super::compute::ComputeCapture,
    pub wave64: bool,
    pub specs: Vec<ResSpec>,
}

/// A program of the game's files the facts or the capture refused: its (registered content hash, wave size) and the name. A
/// refusal before a capture exists (the object does not read) has no hash and is only counted.
pub(super) type CodeRefusal = (u64, bool, &'static str);

/// The compute programs of the game's files, each distinct one once.
#[derive(Default)]
pub(super) struct ComputeSet {
    /// Programs in the files (stage 0), and the distinct records among them.
    pub programs: u32,
    pub records: Vec<ComputeRecord>,
    /// Programs with no record, by name.
    pub refused: BTreeMap<&'static str, u32>,
    pub buffers_rt: u32,
    pub image_programs: u32,
    pub wave64: u32,
    /// The programs a refusal named, with their hashes (the cover verb's classes; the counts above are unchanged).
    pub refused_codes: Vec<CodeRefusal>,
    /// The built-in programs of the executable (`ebootset`), kept apart from `records`, which the dry run's lines count as before.
    pub eboot: Vec<ComputeRecord>,
    /// Compute programs of the executable that made a record, the compute objects no slot pairs with code, the objects that are
    /// not compute, the programs that are a file program too (the same capture), and why the executable was not read.
    pub eboot_programs: u32,
    pub eboot_unresolved: u32,
    pub eboot_layout_only: u32,
    pub eboot_graphics_objects: u32,
    pub eboot_also_in_files: u32,
    pub eboot_unread: Option<&'static str>,
    /// The executable's programs a refusal named (the object does not read, the facts refuse), with their hashes when they have one.
    pub eboot_refused: BTreeMap<&'static str, u32>,
    pub eboot_refused_codes: Vec<CodeRefusal>,
}

/// The wave size of a compute program: the game dispatches it with the DISPATCH_MODIFIER of its own object (the specials
/// block, `agc::specials`), whose bit 15 is COMPUTE_DISPATCH_INITIATOR.CS_W32_EN (`native_frame::compute::INITIATOR_W32`);
/// wave64 when it is clear. The whole-game proof (`whole-compute`) counts the captured dispatches that agree.
pub(super) fn compute_wave64(capture: &super::compute::ComputeCapture) -> bool {
    capture.modifier & crate::gpu::native_frame::compute::INITIATOR_W32 == 0
}

// Diagnostic enumeration only. Read once per build so the cached set id and
// both sources of compute records always describe the same policy.
fn dual_enabled() -> bool {
    std::env::var_os("DS_WHOLE_COMPUTE_DUAL").is_some_and(|v| v == "1")
}

pub(super) fn compute_set(game: &Path) -> Result<ComputeSet, String> {
    compute_set_with(game, dual_enabled())
}

fn compute_set_with(game: &Path, dual: bool) -> Result<ComputeSet, String> {
    let make = if dual { paired_facts } else { compute_facts };
    let mut set = ComputeSet::default();
    let mut seen: BTreeSet<u64> = BTreeSet::new();
    let mut captures = Vec::new();
    wholeset::scan_raw(game, |raw| {
        if raw.kind != wholeset::BUNDLE_COMPUTE {
            return;
        }
        set.programs += 1;
        match wholeset::compute_capture(raw) {
            Ok(cap) => {
                if seen.insert(cap.id()) {
                    captures.push(cap);
                }
            }
            Err(name) => *set.refused.entry(name).or_default() += 1,
        }
    })?;
    // The facts of each distinct program (decode, plan, images): on the threads.
    let made = parallel(&captures, threads(), make);
    for (cap, made) in captures.into_iter().zip(made) {
        match made {
            Ok((specs, formatted, images)) => {
                set.buffers_rt += u32::from(formatted != 0);
                set.image_programs += u32::from(images);
                let wave64 = compute_wave64(&cap);
                set.wave64 += u32::from(wave64);
                set.records.push(ComputeRecord { capture: cap, wave64, specs });
            }
            Err(name) => {
                *set.refused.entry(name).or_default() += 1;
                set.refused_codes.push((cap.code_hash, compute_wave64(&cap), name));
            }
        }
    }
    // The built-in programs of the executable, in the same one form (a program the files hold with the same capture is that program).
    let eboot = super::ebootset::read(game);
    set.eboot_unread = eboot.unread;
    set.eboot_unresolved = eboot.unresolved;
    set.eboot_layout_only = eboot.layout_only;
    set.eboot_graphics_objects = eboot.graphics_objects;
    let mut caps = Vec::new();
    for p in &eboot.programs {
        match wholeset::compute_capture(&p.raw) {
            Ok(cap) => {
                if seen.insert(cap.id()) {
                    caps.push(cap);
                } else {
                    set.eboot_also_in_files += 1;
                }
            }
            Err(name) => *set.eboot_refused.entry(name).or_default() += 1,
        }
    }
    let made = parallel(&caps, threads(), make);
    for (cap, made) in caps.into_iter().zip(made) {
        match made {
            Ok((specs, _, _)) => {
                let wave64 = compute_wave64(&cap);
                set.eboot.push(ComputeRecord { capture: cap, wave64, specs });
            }
            Err(name) => {
                *set.eboot_refused.entry(name).or_default() += 1;
                set.eboot_refused_codes.push((cap.code_hash, compute_wave64(&cap), name));
            }
        }
    }
    set.eboot_programs = set.eboot.len() as u32;
    Ok(set)
}

/// The resource specs of one compute program in its one form, how many of its buffers are typed, and whether it has images; or the
/// name that refuses it (`wholeset::facts_of` over its own code, the same rule for a file's program and the executable's).
fn compute_facts(cap: &super::compute::ComputeCapture) -> Result<(Vec<ResSpec>, u32, bool), &'static str> {
    use super::compute::ComputeRegs;
    let regs = ComputeRegs::read(&cap.header).map_err(|_| "compute_header_unreadable")?;
    let facts = wholeset::facts_of(&cap.code, regs.user_sgprs() as u16, 0);
    if facts.plan_error.is_some() {
        return Err("stage_plan_errors");
    }
    if facts.images.values().any(|u| u.dims.is_empty()) {
        return Err("image_dim_not_named");
    }
    let mut variants = wholeset::resource_variants(&facts).ok_or("variant_product_not_listed")?;
    if variants.len() != 1 {
        // (An image table is one form too: `wholeset::image_choices`. More than one is more than one dimension the code names.)
        return Err("image_forms_differ");
    }
    Ok((variants.remove(0), facts.formatted.len() as u32, !facts.images.is_empty()))
}

// Retain all refusals and the single resource vector from the normal enumerator.
// Only programs with a possible pair pay to recover the per-instruction plan
// that wholeset::facts_of discards. A filtered use alone cannot exclude a
// second, unsupported read of the same resource.
fn paired_facts(cap: &super::compute::ComputeCapture) -> Result<(Vec<ResSpec>, u32, bool), &'static str> {
    use rdna::translate::{ImageDim, NumClass};
    let (mut specs, formatted, images) = compute_facts(cap)?;
    let plain = ResSpec::Image { dim: ImageDim::D3, class: NumClass::Float, depth: false };
    if specs.contains(&plain) {
        let regs = super::compute::ComputeRegs::read(&cap.header).map_err(|_| "compute_header_unreadable")?;
        let insts = rdna::decode_native_program(&cap.code).map_err(|_| "stage_plan_errors")?;
        let plan = rdna::analysis::analyze_native(&insts, regs.user_sgprs() as u16, 0, &Default::default());
        if !plan.errors.is_empty() || plan.resources.len() != specs.len() {
            return Err("stage_plan_errors");
        }
        for index in crate::gpu::native_frame::compute::runtime_sampled_images(&insts, &plan) {
            if specs[index] == plain {
                specs[index] = ResSpec::Image { dim: ImageDim::D3OrD2, class: NumClass::Float, depth: false };
            }
        }
    }
    Ok((specs, formatted, images))
}

#[cfg(test)]
pub(super) fn dual_compute_facts(cap: &super::compute::ComputeCapture) -> Result<Vec<ResSpec>, &'static str> {
    paired_facts(cap).map(|(specs, _, _)| specs)
}

/// The compute programs of the game's files against the shapes of capture inputs (`input` is one input folder or a folder of
/// them): for each captured program, whether the file has it and whether the capture made from the file's object is the
/// same record (`ComputeCapture::id`: header, code, modifier), or which field differs. Nothing is built or written.
fn run_compute_proof(game: &Path, input: &Path) -> Result<(), String> {
    use super::compute::ComputeCapture;
    let start = Instant::now();
    let mut by_code: BTreeMap<u64, Vec<ComputeCapture>> = BTreeMap::new();
    let (mut programs, mut refused) = (0u32, BTreeMap::<&'static str, u32>::new());
    let files = wholeset::scan_raw(game, |raw| {
        if raw.kind != wholeset::BUNDLE_COMPUTE { return; }
        programs += 1;
        match wholeset::compute_capture(raw) {
            Ok(cap) => {
                let list = by_code.entry(cap.code_hash).or_default();
                if !list.iter().any(|c| c.id() == cap.id()) { list.push(cap); }
            }
            Err(name) => *refused.entry(name).or_default() += 1,
        }
    })?;
    println!("A7 WHOLE_COMPUTE files={files} programs={programs} distinct_codes={} distinct_captures={} refused=[{}] seconds={:.1}",
        by_code.len(), by_code.values().map(Vec::len).sum::<usize>(),
        refused.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","), start.elapsed().as_secs_f64());
    let mut dirs: Vec<std::path::PathBuf> = Vec::new();
    if input.join("compute").is_dir() { dirs.push(input.to_owned()); } else if let Ok(rd) = std::fs::read_dir(input) {
        dirs.extend(rd.flatten().map(|e| e.path()).filter(|p| p.join("compute").is_dir()));
    }
    dirs.sort();
    let mut seen: BTreeSet<u64> = BTreeSet::new();
    let mut tally: BTreeMap<String, u32> = BTreeMap::new();
    for dir in &dirs {
        // A shape that does not read (made by another build's native spec) is counted, never guessed at.
        let mut paths: Vec<_> = std::fs::read_dir(dir.join("compute")).map_err(|e| e.to_string())?.flatten().map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|x| x == "a7cd")).collect();
        paths.sort();
        for path in paths {
            let shape = match super::compute::ComputeShape::read(&path) {
                Ok(shape) => shape,
                // (The words of an earlier token are named: `spec_words_old_token`, made again under the current one.)
                Err(e) => { *tally.entry(if super::is_old_token(&e) { rdna::translate::OLD_TOKEN_NAME } else { "shape_unreadable" }.into()).or_default() += 1; continue }
            };
            let cap = &shape.capture;
            if !seen.insert(cap.id()) { continue; }
            *tally.entry(if cap.from_registers { "wave64_no_modifier_in_shape" } else if shape.wave64 == compute_wave64(cap) { "wave64_agrees_with_modifier" } else { "wave64_differs_from_modifier" }.to_string()).or_default() += 1;
            let result = match by_code.get(&cap.code_hash) {
                None => "code_not_in_files".to_string(),
                Some(list) if list.iter().any(|c| c.id() == cap.id()) => "same_record".to_string(),
                Some(list) => {
                    let near = &list[0];
                    let mut fields = Vec::new();
                    if near.header != cap.header { fields.push("header"); }
                    if near.modifier != cap.modifier { fields.push("modifier"); }
                    if near.from_registers != cap.from_registers { fields.push("from_registers"); }
                    if near.code != cap.code { fields.push("code"); }
                    format!("differs:{}", fields.join("+"))
                }
            };
            if result.starts_with("differs") && tally.get(&result).is_none() {
                let near = &by_code[&cap.code_hash][0];
                println!("A7 WHOLE_COMPUTE_EXAMPLE {result} header_file={} header_capture={} modifier_file={:#x} modifier_capture={:#x}",
                    near.header.iter().map(|b| format!("{b:02x}")).collect::<String>(), cap.header.iter().map(|b| format!("{b:02x}")).collect::<String>(), near.modifier, cap.modifier);
            }
            *tally.entry(result).or_default() += 1;
        }
    }
    println!("A7 WHOLE_COMPUTE_PROOF input_dirs={} captured_programs={} by_result=[{}]", dirs.len(), seen.len(),
        tally.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","));
    Ok(())
}

/// The device the keys are made for: the process's own (a native translation has no write-back marks, as the replay has it).
fn device_for_keys() -> Result<DeviceFacts, String> {
    crate::gpu::vk::init().map_err(|e| format!("Vulkan: {e}"))?;
    Ok(DeviceFacts::of_device())
}

pub(crate) fn run_verb(verb: Verb, game: &Path, root: &Path) -> Result<(), String> {
    crate::gpu::native_pass::direct::device::enable_tool();
    let device = device_for_keys()?;
    match verb {
        Verb::Dry => run_dry(game, (!root.as_os_str().is_empty()).then_some(root), device),
        Verb::Build => run_build(game, root, device),
        Verb::Compute => run_compute_proof(game, root),
        Verb::Cover => super::wholecover::run(game, root, device),
    }
}


// ---------------------------------------------------------------------------------------------------------------
// The build
// ---------------------------------------------------------------------------------------------------------------

/// The key list the whole-game set is listed under (`saves/whole.keys`), and its completion record.
pub(crate) const SET_NAME: &str = "whole";
pub(super) const SET_RECORD: &str = "complete-set.txt";
const SET_MAGIC: &str = "DSA7S002";
const SAMPLE_PREFIX: &str = "bindless-sample-";

/// One pair's programs: (key, record), the keys whose translation refuses them by name (`wholeset::relayout`), and the variants it
/// refused by name.
pub(super) struct Made {
    pub programs: Vec<(u64, Program)>,
    pub named: Vec<(u64, &'static str)>,
    receipts: BTreeMap<u64, super::receipts::GraphicsBatch>,
    pub refused: BTreeMap<&'static str, u32>,
    exclusions: Vec<UnbuiltVariant>,
}

struct UnbuiltVariant {
    name: &'static str,
    form: Option<u8>,
    vertex_resources: usize,
    pixel_resources: usize,
    targets: MrtClasses,
}

pub(super) fn make_programs(plan: &PairPlan<'_>, device: DeviceFacts) -> Made {
    make_programs_with::<false>(plan, device)
}

fn make_programs_with<const RETAIN: bool>(plan: &PairPlan<'_>, device: DeviceFacts) -> Made {
    use super::shared::SharedKey;
    let mut made = Made { programs: Vec::new(), named: Vec::new(), receipts: BTreeMap::new(), refused: BTreeMap::new(), exclusions: Vec::new() };
    let none: Vec<Vec<ResSpec>> = vec![Vec::new()];
    let zero: Vec<MrtClasses> = vec![[0u8; 8]];
    let (mrt, pres) = match plan.ps {
        Some(p) => (&plan.mrt, p.resources.as_ref().unwrap_or(&none)),
        None => (&zero, &none),
    };
    let vres = plan.vs.resources.as_ref().unwrap_or(&none);
    for &form in &plan.vs.forms {
        for (vertex_resources, vr) in vres.iter().enumerate() {
            for classes in mrt {
                for (pixel_resources, pr) in pres.iter().enumerate() {
                    let ps = plan.ps.map(|p| (p, classes, &pr[..]));
                    let mut receipts = [None, None];
                    let refusal = match wholeset::build_program(&device, push_fits, plan.vs, form, vr, ps, RETAIN.then_some(&mut receipts)) {
                        Ok((program, named)) => match SharedKey::of_origin(&program, super::shared::Origin::GameFile) {
                            Ok(key) => match named {
                                Some(name) => {
                                    made.named.push((key.0, name));
                                    if RETAIN { made.receipts.insert(key.0, receipts); }
                                    None
                                },
                                None => { made.programs.push((key.0, program)); None },
                            },
                            Err(_) => Some("shader_control_differs"),
                        },
                        Err(name) => Some(name),
                    };
                    if let Some(name) = refusal {
                        *made.refused.entry(name).or_default() += 1;
                        if RETAIN {
                            made.exclusions.push(UnbuiltVariant { name, form, vertex_resources, pixel_resources, targets: *classes });
                        }
                    }
                }
            }
        }
    }
    made
}

fn dir_bytes(root: &Path) -> (u64, u64) {
    let (mut bytes, mut files) = (0u64, 0u64);
    let mut stack = vec![root.to_owned()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        for e in rd.flatten() {
            let Ok(meta) = e.metadata() else { continue };
            if meta.is_dir() { stack.push(e.path()); } else { bytes += meta.len(); files += 1; }
        }
    }
    (bytes, files)
}

/// The set id: the bundles' bytes in file order and the enumerator's version and cap.
fn set_id(set: &GameSet, eboot: &super::ebootset::EbootSet, cap: u64, dual: bool) -> u64 {
    let mut hash = super::Fnv::new();
    hash.u64(set.files_hash);
    hash.u32(eboot.unresolved);
    hash.u32(eboot.layout_only);
    hash.u32(eboot.graphics_unresolved);
    hash.u32(eboot.graphics_layout_only);
    hash.u32(ENUMERATOR_VERSION);
    hash.u64(cap);
    // The normal id stays byte-for-byte compatible. Never reuse its fast
    // return for the trial, even when all programs happen to be unchanged.
    if dual {
        hash.u32(u32::from_le_bytes(*b"3D21"));
    }
    hash.finish()
}

/// A complete, reloaded inventory can still contain named refusals and excluded variants.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(in crate::gpu) struct SetRecord {
    pub set: u64,
    pair_cap: u64,
    list_hash: u64,
    pub coverage: super::startup::WholeCoverage,
    pub compute_refused: usize,
    pub excluded: u64,
}

impl SetRecord {
    fn matches_keys(&self, keys: &super::shared::KeyList) -> bool {
        self.coverage.graphics_loaded.checked_add(self.coverage.graphics_refused) == Some(keys.graphics.len())
            && self.coverage.compute_loaded == keys.compute.len()
            && self.compute_refused == keys.refused.len()
    }

    pub(in crate::gpu) fn check_reload(&self, coverage: super::startup::WholeCoverage) -> Result<(), String> {
        if coverage != self.coverage {
            return Err(format!("whole-game coverage changed: expected {:?}, reloaded {coverage:?}", self.coverage));
        }
        Ok(())
    }
}

// Only inventory fields belong in the sealed record. Build telemetry stays in A7 STORE_TIMER.
fn record_text(record: SetRecord, identity: &str) -> String {
    use std::fmt::Write;
    let c = record.coverage;
    let mut text = String::new();
    let _ = writeln!(text, "{SET_MAGIC}");
    let _ = writeln!(text, "set={:016x}", record.set);
    let _ = writeln!(text, "identity={:016x}", super::checksum(identity.as_bytes()));
    let _ = writeln!(text, "enumerator={ENUMERATOR_VERSION} pair_cap={}", record.pair_cap);
    let _ = writeln!(text, "manifest={:016x}", record.list_hash);
    let _ = writeln!(text, "graphics_loaded={} graphics_refused={} graphics_refusal_hash={:016x}",
        c.graphics_loaded, c.graphics_refused, c.graphics_refusal_hash);
    let _ = writeln!(text, "compute_loaded={} compute_refused={} excluded={} state=verified",
        c.compute_loaded, record.compute_refused, record.excluded);
    let seal = super::checksum(text.as_bytes());
    let _ = writeln!(text, "seal={seal:016x}");
    text
}

fn parse_record_text(bytes: &[u8], identity: &str) -> Option<SetRecord> {
    let text = std::str::from_utf8(bytes).ok()?;
    let cut = text.strip_suffix('\n')?.rfind('\n')? + 1;
    let (body, seal) = text.split_at(cut);
    // Legacy records also sealed their timer line. Check all original bytes before reading the inventory.
    if seal.strip_suffix('\n')?.strip_prefix("seal=")? != format!("{:016x}", super::checksum(body.as_bytes())) {
        return None;
    }
    let mut lines = body.lines();
    if lines.next()? != SET_MAGIC {
        return None;
    }
    let set = u64::from_str_radix(lines.next()?.strip_prefix("set=")?, 16).ok()?;
    if lines.next()? != format!("identity={:016x}", super::checksum(identity.as_bytes())) {
        return None;
    }
    let pair_cap = lines.next()?.strip_prefix(&format!("enumerator={ENUMERATOR_VERSION} pair_cap="))?.parse().ok()?;
    let list_hash = u64::from_str_radix(lines.next()?.strip_prefix("manifest=")?, 16).ok()?;
    let mut graphics = lines.next()?.split(' ');
    let graphics_loaded = graphics.next()?.strip_prefix("graphics_loaded=")?.parse().ok()?;
    let graphics_refused = graphics.next()?.strip_prefix("graphics_refused=")?.parse().ok()?;
    let graphics_refusal_hash = u64::from_str_radix(graphics.next()?.strip_prefix("graphics_refusal_hash=")?, 16).ok()?;
    if graphics.next().is_some() {
        return None;
    }
    let mut compute = lines.next()?.strip_suffix(" state=verified")?.split(' ');
    let compute_loaded = compute.next()?.strip_prefix("compute_loaded=")?.parse().ok()?;
    let compute_refused = compute.next()?.strip_prefix("compute_refused=")?.parse().ok()?;
    let excluded = compute.next()?.strip_prefix("excluded=")?.parse().ok()?;
    if compute.next().is_some() {
        return None;
    }
    let coverage = super::startup::WholeCoverage { graphics_loaded, graphics_refused, graphics_refusal_hash, compute_loaded };
    Some(SetRecord { set, pair_cap, list_hash, coverage, compute_refused, excluded })
}

fn checked_manifest(bytes: &[u8], record: SetRecord) -> Option<super::shared::KeyList> {
    if super::checksum(bytes) != record.list_hash {
        return None;
    }
    let keys = super::shared::KeyList::parse(std::str::from_utf8(bytes).ok()?).ok()?;
    record.matches_keys(&keys).then_some(keys)
}

fn read_manifest(root: &Path, record: SetRecord) -> Result<super::shared::KeyList, &'static str> {
    let path = super::shared::keys_path(root, SET_NAME).map_err(|_| "complete_set_invalid")?;
    let bytes = super::read_limited(&path, 64 * 1024 * 1024).map_err(|_| "complete_set_invalid")?;
    checked_manifest(&bytes, record).ok_or("complete_set_invalid")
}

/// The record and the exact manifest it seals, read together before loading either kind of object.
pub(in crate::gpu::native_pass::direct) fn trusted_record(
    root: &Path, identity: &super::vulkan::Identity,
) -> Result<(SetRecord, super::shared::KeyList), &'static str> {
    let path = super::child(root, Path::new(&identity.folder_name()).join(SET_RECORD)).map_err(|_| "complete_set_invalid")?;
    let bytes = super::read_limited(&path, 64 * 1024).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound { "complete_set_missing" } else { "complete_set_invalid" }
    })?;
    let rec = parse_record_text(&bytes, &identity.text()).ok_or("complete_set_invalid")?;
    check_whole_root(root).map_err(|_| "complete_set_invalid")?;
    let list = read_manifest(root, rec)?;
    Ok((rec, list))
}

/// The four parts of a device folder name (`Identity::folder_name`): `<shaderBinaryUUID>-<binaryVersion>-<modes>-<pipelineCacheUUID>`.
const FOLDER_PARTS: [&str; 4] = ["shaderBinaryUUID", "shaderBinaryVersion", "modes", "pipelineCacheUUID"];

fn folder_parts(name: &str) -> Option<[&str; 4]> {
    let mut parts = name.split('-');
    let found = [parts.next()?, parts.next()?, parts.next()?, parts.next()?];
    let shaped = parts.next().is_none() && found[0].len() == 32 && found[2].len() == 16 && found[3].len() == 32
        && !found[1].is_empty() && found[1].bytes().all(|b| b.is_ascii_digit());
    shaped.then_some(found)
}

/// Which parts of the identity a device folder of the store differs in; None when `found` is not a device folder name.
fn differing_parts(wanted: &str, found: &str) -> Option<Vec<&'static str>> {
    let (wanted, found) = (folder_parts(wanted)?, folder_parts(found)?);
    Some((0..4).filter(|&i| wanted[i] != found[i]).map(|i| FOLDER_PARTS[i]).collect())
}

/// Why a device folder is not the one this process asked for: what the store root has, the closest folders first, each with the identity
/// parts it differs in. `modes` is the device-feature, translation-mode and SPIR-V-offer digest: when only it differs the card and driver
/// are the build's and a feature, mode or capability the process enabled is not what the build had.
fn describe_missing_folder(wanted: &str, mut found: Vec<(String, bool)>) -> String {
    const SHOWN: usize = 3;
    let mut rows: Vec<(usize, String, bool, Vec<&'static str>)> = found.drain(..)
        .filter_map(|(name, has_record)| {
            let parts = differing_parts(wanted, &name)?;
            Some((parts.len(), name, has_record, parts))
        })
        .collect();
    if rows.is_empty() {
        return format!("device_folder={wanted}; the store root has no device folder at all (wrong root, or never built)");
    }
    rows.sort();
    let total = rows.len();
    let shown: Vec<String> = rows.into_iter().take(SHOWN).map(|(_, name, has_record, parts)| {
        let record = if has_record { "has a set record" } else { "has no set record" };
        if parts.is_empty() { format!("{name} (the same identity, {record}: the build did not complete for it)") }
        else { format!("{name} ({record}; differs in {})", parts.join("+")) }
    }).collect();
    format!("device_folder={wanted}; the store root has {total} device folders, closest: {}{}", shown.join("; "),
        if total > SHOWN { format!("; +{} more", total - SHOWN) } else { String::new() })
}

/// A refused whole-set record with the detail that names the missing identity: for a missing record, the device folders of the root and
/// how each differs from this process's (`describe_missing_folder`); for any other refusal the folder asked for. The reason comes first.
pub(in crate::gpu::native_pass::direct) fn refusal_detail(root: &Path, identity: &super::vulkan::Identity, reason: &str) -> String {
    let wanted = identity.folder_name();
    if !reason.ends_with("_missing") {
        return format!("{reason} (device_folder={wanted})");
    }
    // Bounded: a store root holds a handful of device folders; a stray directory of names is not read past the cap.
    let found: Vec<(String, bool)> = std::fs::read_dir(root).into_iter().flatten().flatten().take(256).filter_map(|entry| {
        let name = entry.file_name().into_string().ok()?;
        folder_parts(&name)?;
        Some((name, entry.path().join(SET_RECORD).is_file()))
    }).collect();
    format!("{reason}: {}", describe_missing_folder(&wanted, found))
}

pub(super) fn is_sample_root(root: &Path) -> bool {
    root.file_name().and_then(|name| name.to_str()).is_some_and(|name| name.to_ascii_lowercase().starts_with(SAMPLE_PREFIX))
}

/// Live startup requires the whole-game list to be the only list in its root.
fn check_whole_root(root: &Path) -> Result<(), String> {
    if is_sample_root(root) {
        return Err("a whole-game store cannot use a sample root".into());
    }
    let saves = super::child(root, "saves")?;
    let entries = match std::fs::read_dir(saves) {
        Ok(entries) => entries,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e.to_string()),
    };
    for entry in entries {
        let file = entry.map_err(|e| e.to_string())?.file_name();
        if file.to_string_lossy().strip_suffix(".keys").is_some_and(|name| name != SET_NAME) {
            return Err("a whole-game store cannot share its root with per-save key lists".into());
        }
    }
    Ok(())
}

fn new_sample_root(root: &Path, stride: usize) -> Result<std::path::PathBuf, String> {
    use std::time::{SystemTime, UNIX_EPOCH};
    let parent = root.parent().ok_or("whole-game store has no parent")?;
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).map_err(|e| e.to_string())?.as_nanos();
    let name = format!("{SAMPLE_PREFIX}{}-{stamp}", std::process::id());
    let path = super::child(parent, name)?;
    std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    std::fs::create_dir(&path).map_err(|e| format!("sample root {}: {e}", path.display()))?;
    println!("A7 WHOLE_SAMPLE stride={stride} root={}", path.display());
    Ok(path)
}

// A named shader refusal is an accounted outcome. A failed publication
// prevents a complete catalog, so stop before spending time on another phase.
fn check_publications(errors: u32) -> Result<(), String> {
    if errors == 0 { Ok(()) } else { Err(format!("A7 WHOLE errors={errors}")) }
}

#[cfg(test)]
pub(crate) fn audit_historical_interfaces(game: &Path) {
    use super::super::store_id::{recorded_ps_input_controls, recorded_semantics, semantic_ps_input_controls};
    use rdna::translate::semantic;
    let mut set = GameSet::default();
    assert_eq!(wholeset::scan(game, |folder, bytes| set.add_bundle(folder, bytes)).unwrap(), 6430);
    let executable = super::ebootset::read(game);
    assert_eq!(executable.unread, None);
    set.add_eboot(&executable);
    let mut historical = 0;
    let mut linked_now = 0;
    for &v in &set.vertex_only {
        for &p in &set.pixel_unpaired {
            if set.pairs.contains(&(v, p)) || set.eboot.contains(&v) || set.eboot.contains(&p) {
                continue;
            }
            let (vs, ps) = (&set.stages[v], &set.stages[p]);
            let (vh, ph) = (&vs.view.header, &ps.view.header);
            let excluded = match semantic_ps_input_controls(vh, ph) {
                Some(result) => result.is_none(),
                None => recorded_ps_input_controls(ph).is_none(),
            };
            if excluded {
                historical += 1;
                assert!(vs.view.mesh.is_some());
                let vcode = rdna::decode_native_program(&vs.code).unwrap();
                let pcode = rdna::decode_native_program(&ps.code).unwrap();
                let linked = super::tool::linked_pixel_controls(vh, ph, &vcode, &pcode, semantic::SEMANTIC_LOCATIONS);
                linked_now += usize::from(linked.is_ok());
                println!("package K historical generated exclusion vs={:016x}/{:016x} ps={:016x}/{:016x} current={:?}",
                    vs.code_hash, vs.content, ps.code_hash, ps.content, linked.as_ref().err());
            }
        }
    }
    assert_eq!(historical, 172);
    assert!(linked_now > 0);
    println!("package K linked {linked_now} of {historical} historical generated mesh exclusions");
    assert_eq!(set.refused.get("stage_not_graphics"), Some(&1));
    assert_eq!(set.file_exclusions.len(), 1);
    assert_eq!(set.file_exclusions[0].stage.map(|(_, kind)| kind), Some(3));
    let mut hulls = Vec::new();
    wholeset::scan_raw(game, |stage| {
        if stage.kind == 3 {
            hulls.push(stage.object[0x5a]);
            assert_eq!(wholeset::Stage::from_raw(stage).err(), Some("stage_not_graphics"));
        }
    }).unwrap();
    assert_eq!(hulls.len(), 1);

    let choose = |hash, kind| set.stages.iter().find(|stage| stage.kind == kind && stage.code_hash == hash).expect("historical stage in the game files");
    let vertex = choose(0xba65_51e3_2f0d_7b49, wholeset::BUNDLE_VERTEX);
    let skybox = choose(0x5cdd_2f70_1440_8db9, wholeset::BUNDLE_PIXEL);
    let no_inputs = set.stages.iter().find(|stage| stage.kind == wholeset::BUNDLE_PIXEL && stage.code_hash == 0x4529_5a6a_c80f_2c33
        && recorded_semantics(&stage.view.header).is_some_and(|semantics| semantics.is_empty())).expect("historical pixel stage with no inputs");
    use crate::gpu::native_frame::stagedecode::{exports_no_parameter, pixel_attributes_read};
    let vertex_code = rdna::decode_native_program(&vertex.code).unwrap();
    assert!(exports_no_parameter(&vertex_code));
    // The skybox pixel stage reads attribute 0 and the vertex program exports no parameter: the input takes the game's DEFAULT_VAL.
    for (pixel, expected) in [(skybox, Ok(())), (no_inputs, Ok(()))] {
        let code = rdna::decode_native_program(&pixel.code).unwrap();
        let read = pixel_attributes_read(&code).unwrap();
        // The two hardware controls are documented at pm10wa 22062–22075,
        // and the skybox controls also occur at pm12ci 12403–12404.
        let checked = super::tool::check_draw_interface(&vertex.view.header, &pixel.view.header, Some(&read), 2, |i| i);
        let checked = checked.and_then(|()| super::tool::linked_pixel_controls(&vertex.view.header, &pixel.view.header,
            &vertex_code, &code, semantic::SEMANTIC_LOCATIONS).map(|_| ()).map_err(super::tool::canonical_refusal));
        assert_eq!(checked, expected, "historical pixel {:016x}, attributes {read:?}", pixel.code_hash);
    }
}

#[cfg(test)]
pub(crate) fn skybox_fixture_stages(game: &Path) -> [(Vec<u32>, Vec<u8>); 4] {
    use super::super::store_id::recorded_semantics;
    let mut set = GameSet::default();
    wholeset::scan(game, |folder, bytes| set.add_bundle(folder, bytes)).unwrap();
    let (vertex, pixel) = set.pairs.iter().map(|&(v, p)| (&set.stages[v], &set.stages[p])).find(|(v, p)| {
        v.code_hash == 0xfead_de51_6e0d_3696 && p.code_hash == 0x5cdd_2f70_1440_8db9
    }).map(|(v, p)| (Arc::clone(v), Arc::clone(p))).expect("skybox pair in the same packaged bundle");
    let executable = super::ebootset::read(game);
    assert_eq!(executable.unread, None);
    set.add_eboot(&executable);
    let rejected = set.stages.iter().find(|v| v.kind == wholeset::BUNDLE_VERTEX && v.code_hash == 0xba65_51e3_2f0d_7b49)
        .expect("historical rejected vertex");
    let control = set.stages.iter().find(|p| p.kind == wholeset::BUNDLE_PIXEL && p.code_hash == 0x4529_5a6a_c80f_2c33
        && recorded_semantics(&p.view.header).is_some_and(|semantics| semantics.is_empty())).expect("historical pixel stage with no inputs");
    [rejected, &vertex, &pixel, control].map(|stage| (stage.code.clone(), stage.view.header.clone()))
}

fn run_build(game: &Path, root: &Path, device: DeviceFacts) -> Result<(), String> {
    use super::shared::{self, Added, KeyList, Kind, SharedRoot};
    use super::tool::{self, Folder};
    use super::vulkan::Identity;
    use crate::gpu::vk as runtime_vk;
    let begun = Instant::now();
    let root = shared::check_location(root)?;
    // The one form is the bindless one (`Spec::bindless`), as the dry run and the cover run make it, and the store of that form lives
    // in a root named `m1-store/bindless-*` (`shared::is_bindless_root`): any other root is refused here, before a stage is read.
    if !shared::is_bindless_root(&root) {
        return Err(format!("the whole-game store is built in the bindless form: its root must be a new folder m1-store/bindless-<name>, not {}", root.display()));
    }
    let sample = match std::env::var("DS_WHOLE_SAMPLE") {
        Ok(value) => Some(value.parse::<std::num::NonZeroUsize>()
            .map_err(|_| "DS_WHOLE_SAMPLE must be a positive integer")?.get()),
        Err(std::env::VarError::NotPresent) => None,
        Err(std::env::VarError::NotUnicode(_)) => return Err("DS_WHOLE_SAMPLE must be a positive integer".into()),
    };
    let root = if let Some(stride) = sample {
        new_sample_root(&root, stride)?
    } else {
        check_whole_root(&root)?;
        root
    };
    tool::set_bindless_records(true);
    let c = runtime_vk::ctx();
    let d = c.direct.as_ref().ok_or("VK_EXT_shader_object is unavailable")?;
    let identity = Identity::query(c)?;
    let cap = pair_cap();
    let heaps_before = c.heap_report();
    let set = load_set(game)?;
    let eboot = super::ebootset::read(game);
    if let Some(why) = eboot.unread {
        return Err(why.into());
    }
    let dual = dual_enabled();
    let id = set_id(&set, &eboot, cap, dual);
    let shared = SharedRoot::open(&root, &identity, true)?;
    let record_path = super::child(&root, Path::new(&identity.folder_name()).join(SET_RECORD))?;
    if sample.is_none() {
        let start = Instant::now();
        if let Ok((record, keys)) = trusted_record(&root, &identity)
            && record.set == id && record.pair_cap == cap
        {
            let reload = super::startup::load_whole(c, &root, &keys, |_, _, _| {});
            let result = reload.and_then(|loaded| record.check_reload(loaded.coverage));
            if result.is_ok() {
                let coverage = record.coverage;
                println!("A7 WHOLE_RECORD valid set={id:016x} keys={} entries={} refused={} check_seconds={:.3}: nothing to build",
                    keys.graphics.len(), coverage.graphics_loaded + coverage.compute_loaded,
                    coverage.graphics_refused + record.compute_refused, start.elapsed().as_secs_f64());
                print_coverage(record);
                return Ok(());
            }
            if let Err(error) = std::fs::remove_file(&record_path)
                && error.kind() != std::io::ErrorKind::NotFound
            {
                return Err(format!("invalidate whole-game record: {error}"));
            }
            let why = result.unwrap_err();
            println!("A7 WHOLE_LOAD failed {why}");
            return Err(why);
        }
        // Invalidate old or mismatched inventory before touching any of its files.
        if let Err(error) = std::fs::remove_file(&record_path)
            && error.kind() != std::io::ErrorKind::NotFound
        {
            return Err(format!("invalidate whole-game record: {error}"));
        }
    }
    let all = entries(&set);
    // The pairs and their variants.
    let mut refused_pairs: BTreeMap<&'static str, u32> = BTreeMap::new();
    let mut plans: Vec<PairPlan<'_>> = Vec::new();
    for (v, p) in set.all_pairs() {
        let (ve, pe) = (&all[v], &all[p]);
        if let Some(name) = ve.refusal().or_else(|| pe.refusal()) {
            *refused_pairs.entry(name).or_default() += 1;
            continue;
        }
        let px = pe.stage.view.pixel().ok_or("object_stage_kind")?;
        if wholeset::output_locations(px.export_formats, &pe.facts) > c.limits.max_fragment_output_attachments {
            *refused_pairs.entry("mrt_untyped_over_locations").or_default() += 1;
            continue;
        }
        let plan = PairPlan { vs: ve, ps: Some(pe), mrt: wholeset::mrt_variants(px.export_formats, &pe.facts) };
        if plan.count() > cap {
            let name = plan.over_cap_name();
            *refused_pairs.entry(name).or_default() += 1;
            println!("{}", plan.unbuilt_line(name));
            continue;
        }
        plans.push(plan);
    }
    for &v in &set.vertex_only {
        let ve = &all[v];
        if let Some(name) = ve.refusal() {
            *refused_pairs.entry(name).or_default() += 1;
            continue;
        }
        let plan = PairPlan { vs: ve, ps: None, mrt: Vec::new() };
        if plan.count() > cap {
            let name = plan.over_cap_name();
            *refused_pairs.entry(name).or_default() += 1;
            println!("{}", plan.unbuilt_line(name));
            continue;
        }
        plans.push(plan);
    }
    // A probe of the build, never a store: every n-th listed pair (`DS_WHOLE_SAMPLE`), for a compile check before the whole build.
    if let Some(n) = sample {
        plans = plans.into_iter().enumerate().filter(|(i, _)| i % n == 0).map(|(_, plan)| plan).collect();
    }
    let mut excluded = set.refused.values().chain(refused_pairs.values()).copied().map(u64::from).sum::<u64>()
        + u64::from(eboot.unresolved) + u64::from(eboot.layout_only)
        + u64::from(eboot.graphics_unresolved) + u64::from(eboot.graphics_layout_only);
    println!("A7 WHOLE_PLAN cap={cap} pairs_listed={} refused_pairs=[{}]", plans.len(),
        refused_pairs.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","));
    let start = Instant::now();
    let made = parallel(&plans, threads(), |plan| make_programs_with::<true>(plan, device));
    for (entry, plan) in made.iter().zip(&plans) {
        for variant in &entry.exclusions {
            println!("A7 WHOLE_EXCLUDED name={} vs={:016x}/{:016x} ps={:016x}/{:016x} declared_pair={} form={:?} vs_resources={} ps_resources={} targets={:?}",
                variant.name, plan.vs.stage.code_hash, plan.vs.stage.content,
                plan.ps.map_or(0, |p| p.stage.code_hash), plan.ps.map_or(0, |p| p.stage.content.get()),
                set.by_content.get(&plan.vs.stage.content.get()).zip(plan.ps.and_then(|p| set.by_content.get(&p.stage.content.get())))
                    .is_some_and(|(&v, &p)| set.pairs.contains(&(v, p))),
                variant.form, variant.vertex_resources, variant.pixel_resources, variant.targets);
        }
    }
    // All variants own their inputs now. Release planning data before driver compilation.
    drop(plans);
    drop(all);
    drop(set);
    drop(eboot);
    let mut keyed: BTreeMap<u64, Program> = BTreeMap::new();
    let mut variant_refused: BTreeMap<&'static str, u32> = BTreeMap::new();
    let mut named_keys = BTreeMap::new();
    let mut variants = 0u64;
    for mut m in made {
        for (name, n) in m.refused {
            excluded += u64::from(n);
            *variant_refused.entry(name).or_default() += n;
        }
        for (key, name) in m.named {
            *variant_refused.entry(name).or_default() += 1;
            named_keys.insert(key, (name, m.receipts.remove(&key)));
        }
        for (key, program) in m.programs {
            variants += 1;
            keyed.entry(key).or_insert(program);
        }
    }
    println!("A7 WHOLE_VARIANTS variants={variants} keys={} refused=[{}] seconds={:.1}", keyed.len(),
        variant_refused.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","), start.elapsed().as_secs_f64());
    super::reuse::install_planned(c, &identity, &root, true, sample.is_none().then_some(&keyed))?;
    // Compile and publish each key not already there. Threads: shader objects are created on the one device.
    let todo: Vec<(&u64, &Program)> = keyed.iter().collect();
    struct Outcome { added: bool, have: bool, refused: Option<&'static str>, error: Option<String>, us: u128 }
    let compile_start = Instant::now();
    let host_threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let workers = graphics_compile_workers(host_threads, threads_override(), compile_threads_override());
    let results = parallel(&todo, workers, |&(&k, canon)| {
        let begun = Instant::now();
        let mut out = Outcome { added: false, have: false, refused: None, error: None, us: 0 };
        if shared.has_entry(k) || shared.has_refusal(k) {
            out.have = true;
            return out;
        }
        let stage = match shared.new_stage(k) { Ok(s) => s, Err(e) => { out.error = Some(e); return out } };
        let folder = Folder { dir: stage.clone(), identity: shared.identity().to_owned() };
        let mut refusals = Vec::new();
        let built = (|| -> Result<(), String> {
            super::atomic_write(&stage.join("record.a7p"), &canon.encode()?).map_err(|e| e.to_string())?;
            let row = super::PairRow { id: k, vs: canon.vs.code_hash, ps: canon.ps.as_ref().map(|p| p.code_hash), draws: 0, store_ids: canon.store_ids.clone() };
            tool::compile_staged_pair(c, d, &folder, &(row, canon.clone()), &mut |line| refusals.push(line.to_owned()))
        })();
        match built {
            Ok(()) => match shared::publish_entry(&shared, k, &stage, Kind::Graphics) {
                Ok(Added::New) => out.added = true,
                Ok(Added::Already) => out.have = true,
                Err(e) => out.error = Some(e),
            },
            Err(why) => {
                let _ = std::fs::remove_dir_all(&stage);
                if refusals.iter().any(|l| l.starts_with("A7 SOURCE_REFUSED ") || l.starts_with("A7 STORE_RECIPE_REFUSED ")) {
                    let reason = super::startup::missing_recipe_name(canon);
                    match shared::publish_refusal(&shared, k, reason) {
                        Ok(_) => out.refused = Some(reason),
                        Err(e) => out.error = Some(e),
                    }
                } else {
                    out.error = Some(why);
                }
            }
        }
        out.us = begun.elapsed().as_micros();
        out
    });
    let (mut added, mut have, mut errors) = (0u32, 0u32, 0u32);
    let mut refused_by: BTreeMap<&'static str, u32> = BTreeMap::new();
    let mut first_errors: Vec<String> = Vec::new();
    let mut listed = KeyList::default();
    // The keys whose translation refuses them: the refusal is stored under the key, which a draw names.
    for (&k, (reason, receipts)) in &named_keys {
        let reason = *reason;
        if shared.has_entry(k) || shared.has_refusal(k) {
            listed.graphics.insert(k);
            continue;
        }
        match shared::publish_refusal(&shared, k, reason).and_then(|added| {
            if added == Added::New && let Some(receipts) = receipts {
                super::receipts::publish_graphics_stop(&shared, k, reason, receipts)?;
            }
            Ok(added)
        }) {
            Ok(_) => { *refused_by.entry(reason).or_default() += 1; listed.graphics.insert(k); }
            Err(e) => { errors += 1; if first_errors.len() < 5 { first_errors.push(format!("{k:016x} {e}")); } }
        }
    }
    for (&(&k, _), r) in todo.iter().zip(&results) {
        added += u32::from(r.added);
        have += u32::from(r.have);
        if let Some(name) = r.refused { *refused_by.entry(name).or_default() += 1; }
        if let Some(e) = &r.error {
            errors += 1;
            if first_errors.len() < 5 { first_errors.push(format!("{k:016x} {e}")); }
        } else {
            listed.graphics.insert(k);
        }
    }
    let compile_s = compile_start.elapsed().as_secs_f64();
    let built_us: u128 = results.iter().filter(|r| r.added).map(|r| r.us).sum();
    println!("A7 WHOLE_BUILD keys={} added={added} have={have} refused=[{}] errors={errors} seconds={compile_s:.1} per_entry_ms_thread_mean={:.1} per_entry_ms_wall={:.1}",
        keyed.len(), refused_by.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","),
        if added == 0 { 0.0 } else { built_us as f64 / 1000.0 / f64::from(added) }, if added == 0 { 0.0 } else { compile_s * 1000.0 / f64::from(added) });
    for e in &first_errors {
        println!("A7 WHOLE_ERROR {e}");
    }
    check_publications(errors)?;
    drop(results);
    drop(todo);
    drop(keyed);
    drop(named_keys);
    // The compute programs of the files, each lowered once in its one form and published like a graphics entry. `DS_WHOLE_SAMPLE`
    // takes every n-th, as it does for the pairs.
    let gfx_added = u64::from(added);
    let cmp_added;
    {
        let start = Instant::now();
        let compute = compute_set_with(game, dual)?;
        excluded += compute.refused.values().chain(compute.eboot_refused.values()).copied().map(u64::from).sum::<u64>()
            - (compute.refused_codes.len() + compute.eboot_refused_codes.len()) as u64;
        for &(hash, wave, name) in compute.refused_codes.iter().chain(&compute.eboot_refused_codes) {
            listed.refuse(hash, wave, name);
        }
        // The files' programs, then the executable's built-in ones (`ebootset`): one form each, one record each.
        let mut records: Vec<&ComputeRecord> = compute.records.iter().chain(compute.eboot.iter()).collect();
        if let Some(n) = sample {
            records = records.into_iter().enumerate().filter(|(i, _)| i % n == 0).map(|(_, r)| r).collect();
        }
        let buffered = buffered::enabled(std::env::var("DS_WHOLE_COMPUTE_PIPELINE").as_deref());
        let lower = |r: &&ComputeRecord| super::timer::time(super::timer::Phase::CmpTranslate, ||
            super::compute::lower_for_store(&r.capture, r.wave64, Some(&r.specs), false));
        let mut refused: BTreeMap<String, u32> = BTreeMap::new();
        let mut todo = Vec::new();
        let mut seen: BTreeSet<u64> = BTreeSet::new();
        let mut stops = super::receipts::ComputeStops::new(sample.is_none().then_some(SET_NAME));
        let mut select = |r: &&ComputeRecord, (l, receipt): buffered::Translation| -> Result<_, String> {
            match l {
                Ok(l) => {
                    let k = l.program.id();
                    Ok(seen.insert(k).then_some((k, (l, receipt))))
                }
                Err(refusal) => {
                    *refused.entry(refusal.name.clone()).or_default() += 1;
                    stops.note(&r.capture, r.wave64, &r.specs, false, &refusal.name, receipt.as_ref())?;
                    listed.refuse(r.capture.code_hash, r.wave64, &refusal.name);
                    Ok(None)
                }
            }
        };
        let staged = if buffered {
            let (workers, drivers, budget) = buffered::limits(threads_override(), compile_threads_override())?;
            let reuse_stages = drivers > 1
                && std::env::var_os("DS_PREP_REUSE_STAGES").is_some_and(|value| value == "1")
                && identity.key_text().is_some();
            buffered::pipeline(&records, workers, drivers, budget, lower, select,
                |(l, _)| (std::mem::size_of_val(l.spirv.as_slice()), reuse_stages.then_some(l.program.cs.spirv_hash)),
                |k, (l, receipt)| buffered::stage(c, d, &shared, k, &l, receipt.as_ref()))?
        } else {
            let lowered = parallel(&records, threads(), lower);
            for (r, output) in records.iter().zip(lowered) {
                if let Some((k, (l, receipt))) = select(r, output)? {
                    todo.push((k, l, receipt));
                }
            }
            Vec::new()
        };
        // Only private stages can exist until ALL stop candidates and their writes succeed.
        stops.publish_shared(&shared)?;
        let (mut added, mut have, mut cerrors) = (0u32, 0u32, 0u32);
        let mut count = |k: u64, r: Result<Added, String>| {
            match r {
                Ok(Added::New) => { added += 1; listed.compute.insert(k); }
                Ok(Added::Already) => { have += 1; listed.compute.insert(k); }
                Err(e) => {
                    cerrors += 1;
                    if first_errors.len() < 10 { first_errors.push(format!("compute {k:016x} {e}")); }
                }
            }
        };
        if buffered {
            for (k, stage) in staged {
                count(k, stage.and_then(|stage| stage.publish(&shared, k)));
            }
        } else {
            let results = parallel(&todo, threads().min(compile_threads()), |(k, l, receipt)| super::sharedtool::publish_compute(c, d, &shared, *k, l, receipt.as_ref()));
            for ((k, _, _), r) in todo.iter().zip(results) {
                count(*k, r);
            }
        }
        errors += cerrors;
        cmp_added = u64::from(added);
        println!("A7 WHOLE_COMPUTE_BUILD programs={} distinct_records={} eboot_records={} lowered_distinct={} added={added} have={have} lowering_refused=[{}] errors={cerrors} seconds={:.1}",
            compute.programs, compute.records.len(), compute.eboot.len(), seen.len(),
            refused.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","), start.elapsed().as_secs_f64());
        for e in first_errors.iter().filter(|e| e.starts_with("compute")) {
            println!("A7 WHOLE_ERROR {e}");
        }
    }
    check_publications(errors)?;
    excluded += listed.ambiguous.len() as u64;
    let (entries_n, refusals_n) = shared.counts();
    let (bytes, files) = dir_bytes(&root);
    println!("A7 WHOLE_STORE entries={entries_n} refusals={refusals_n} keys_listed={} bytes={bytes} files={files} conflict_keys={} tmp_left={}",
        listed.graphics.len(), shared.conflict_keys()?.len(), shared.stage_leftovers());
    let timer = super::timer::fields(gfx_added, cmp_added);
    println!("A7 STORE_TIMER tool=whole {timer}");
    let load_start = Instant::now();
    let heaps_mid = c.heap_report();
    let loaded = super::startup::load_whole(c, &root, &listed, |_, _, _| {}).map_err(|why| {
        println!("A7 WHOLE_LOAD failed {why}");
        why
    })?;
    let load_s = load_start.elapsed().as_secs_f64();
    let heaps_after = c.heap_report();
    println!("A7 WHOLE_LOAD keys={} seconds={load_s:.2} compute={}", listed.graphics.len(), loaded.coverage.compute_loaded);
    println!("A7 WHOLE_MEMORY before_build=[{heaps_before}] before_load=[{heaps_mid}] after_load=[{heaps_after}]");
    if sample.is_some() {
        println!("A7 WHOLE_SAMPLE reloaded graphics={} compute={}", loaded.coverage.graphics_loaded, loaded.coverage.compute_loaded);
        return Ok(());
    }
    let record = SetRecord {
        set: id, pair_cap: cap, list_hash: super::checksum(listed.render().as_bytes()), coverage: loaded.coverage,
        compute_refused: listed.refused.len(), excluded,
    };
    if !record.matches_keys(&listed) {
        return Err("whole-game manifest does not match the reloaded inventory".into());
    }
    listed.write(&root, SET_NAME)?;
    // Verify the on-disk bytes with the same parser and size limit that startup uses before sealing.
    read_manifest(&root, record)?;
    let text = record_text(record, &identity.text());
    super::atomic_write(&record_path, text.as_bytes()).map_err(|e| e.to_string())?;
    println!("A7 WHOLE_RECORD written set={id:016x} bytes={}", text.len());
    print_coverage(record);
    println!("A7 WHOLE_DONE seconds={:.1}", begun.elapsed().as_secs_f64());
    Ok(())
}

fn print_coverage(record: SetRecord) {
    let c = record.coverage;
    println!("A7 WHOLE_COVERAGE graphics_loaded={} graphics_refused={} compute_loaded={} compute_refused={} excluded={}",
        c.graphics_loaded, c.graphics_refused, c.compute_loaded, record.compute_refused, record.excluded);
}

fn compile_threads_override() -> Option<usize> {
    std::env::var("DS_WHOLE_COMPILE_THREADS").ok().and_then(|v| v.parse().ok())
}

const DEFAULT_COMPILE_THREADS: usize = 4;

fn compile_threads() -> usize {
    compile_threads_override().unwrap_or(DEFAULT_COMPILE_THREADS)
}

fn graphics_compile_workers(
    host_threads: usize,
    threads: Option<usize>,
    compile_threads: Option<usize>,
) -> usize {
    // Keep the existing caps when either override is set.
    if host_threads >= 24 && threads.is_none() && compile_threads.is_none() {
        return 16;
    }
    threads
        .unwrap_or(DEFAULT_THREADS)
        .min(compile_threads.unwrap_or(DEFAULT_COMPILE_THREADS))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_capture(forms: &[(&str, u32)]) -> super::super::compute::ComputeCapture {
        // One plain s[0:7] image and one s[8:11] sampler shared by every read.
        let mut code = Vec::new();
        for &(name, dim) in forms {
            let op = rdna::tables::MIMG.iter().find(|(_, n)| n.split('/').next() == Some(name)).unwrap().0;
            code.extend([(0x3c << 26) | (u32::from(op) << 18) | (15 << 8) | (dim << 3), (4 << 8) | (2 << 21)]);
        }
        code.push(0xbf81_0000);
        super::super::compute::ComputeCapture::from_dispatch_registers(
            &code, 0x402c_0000, (12 << 1) | (1 << 7), [64, 1, 1],
        ).unwrap()
    }

    #[test]
    fn whole_dual_one_pair_for_repeated_filtered_reads() {
        use rdna::translate::{ImageDim, NumClass};
        let cap = sample_capture(&[("image_sample_lz", 2); 2]);
        let image = |dim| ResSpec::Image { dim, class: NumClass::Float, depth: false };
        assert_eq!(compute_facts(&cap).unwrap().0, [image(ImageDim::D3), ResSpec::Sampler]);
        let specs = dual_compute_facts(&cap).unwrap();
        assert_eq!(specs, [image(ImageDim::D3OrD2), ResSpec::Sampler]);
        assert_eq!(specs, dual_compute_facts(&cap).unwrap());
    }

    #[test]
    fn whole_dual_keeps_other_dimensions_mixed_reads_and_refusals() {
        for cap in [
            sample_capture(&[("image_sample_lz", 1)]),
            sample_capture(&[("image_sample_lz", 2), ("image_load", 2)]),
        ] {
            assert_eq!(dual_compute_facts(&cap).unwrap(), compute_facts(&cap).unwrap().0);
        }
        let cap = sample_capture(&[("image_sample_lz", 2), ("image_sample_lz", 1)]);
        assert_eq!(dual_compute_facts(&cap), Err("image_forms_differ"));
        assert_eq!(compute_facts(&cap).unwrap_err(), "image_forms_differ");
    }

    #[test]
    fn whole_dual_cannot_fast_return_an_unpaired_set() {
        let set = GameSet::default();
        let eboot = Default::default();
        let id = |cap, dual| set_id(&set, &eboot, cap, dual);
        assert_ne!(id(PAIR_CAP, false), id(PAIR_CAP, true));
        assert_ne!(id(PAIR_CAP, true), id(PAIR_CAP + 1, true));
    }

    #[test]
    fn whole_graphics_compile_workers_follow_host_default() {
        assert_eq!(graphics_compile_workers(1, None, None), 4);
        assert_eq!(graphics_compile_workers(23, None, None), 4);
        assert_eq!(graphics_compile_workers(24, None, None), 16);
        assert_eq!(graphics_compile_workers(64, None, None), 16);
    }

    #[test]
    fn whole_graphics_compile_workers_preserve_overrides() {
        assert_eq!(graphics_compile_workers(24, Some(2), None), 2);
        assert_eq!(graphics_compile_workers(24, Some(20), None), 4);
        assert_eq!(graphics_compile_workers(24, None, Some(6)), 6);
        assert_eq!(graphics_compile_workers(24, None, Some(16)), 12);
        assert_eq!(graphics_compile_workers(24, Some(6), Some(20)), 6);
        assert_eq!(graphics_compile_workers(24, Some(20), Some(5)), 5);
        assert_eq!(graphics_compile_workers(24, Some(20), Some(19)), 19);
    }

    /// Exercise every actual pair and the hypothetical joins separately. Checking
    /// the headers needs neither code translation nor a driver object.
    #[test]
    #[ignore = "reads packaged programs from DS_R4_GAME"]
    fn whole_pixel_interface_census() {
        use super::super::{tool, wholeset};
        let game = std::path::PathBuf::from(std::env::var_os("DS_R4_GAME").unwrap());
        let set = load_set(&game).unwrap();
        let mut bad = BTreeMap::new();
        let mut totals = [0usize; 3];
        let mut mesh_ok = 0;
        for (i, (v, p)) in set.all_pairs().into_iter().enumerate() {
            let (vs, ps) = (&set.stages[v], &set.stages[p]);
            let source = if set.pairs.contains(&(v, p)) { 0 } else if set.eboot.contains(&v) || set.eboot.contains(&p) { 2 } else { 1 };
            totals[source] += 1;
            match tool::pixel_input_controls(&vs.view.header, &ps.view.header) {
                Ok(_) => mesh_ok += usize::from(vs.view.mesh.is_some()),
                Err(name) => {
                    let count = bad.entry((source, name, wholeset::interface_accepts(vs, ps))).or_insert(0);
                    *count += 1;
                    if *count == 1 || i % 100 == 0 {
                        println!("COVINPUT pair={i} source={source} v={:016x} p={:016x} mesh={:?} domain={}",
                            vs.code_hash, ps.code_hash, vs.view.mesh, vs.view.domain);
                    }
                }
            }
        }
        println!("COVINPUT adjacent/file_join/builtin_join totals={totals:?} mesh_ok={mesh_ok} errors={bad:?}");
        assert!(totals[0] > 0 && mesh_ok > 0);
        assert!(bad.keys().all(|(kind, _, accepts)| *kind == 1 && !accepts));
    }

    fn fixture_record(manifest: &[u8]) -> SetRecord {
        SetRecord {
            set: 0xabc,
            pair_cap: 16,
            list_hash: super::super::checksum(manifest),
            coverage: super::super::startup::WholeCoverage {
                graphics_loaded: 1, graphics_refused: 1, graphics_refusal_hash: 13, compute_loaded: 2,
            },
            compute_refused: 1,
            excluded: 0,
        }
    }

    #[test]
    fn whole_publication_error_stops_before_next_phase() {
        let next = |errors| -> Result<(), String> {
            check_publications(errors)?;
            Err("entered next phase".into())
        };
        assert_eq!(next(2).unwrap_err(), "A7 WHOLE errors=2");
        assert_eq!(next(0).unwrap_err(), "entered next phase");
    }

    #[test]
    fn whole_completion_record_seals_driver_and_exact_manifest() {
        let manifest = b"g 01\ng 02\nc 03\nc 04\nr 05 1 named\n";
        let record = fixture_record(manifest);
        let text = record_text(record, "driver");
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 8);
        assert_eq!(lines[0], SET_MAGIC);
        assert_eq!(lines[6], "compute_loaded=2 compute_refused=1 excluded=0 state=verified");
        assert!(lines[7].starts_with("seal="));
        assert_eq!(parse_record_text(text.as_bytes(), "driver"), Some(record));
        assert_eq!(parse_record_text(text.as_bytes(), "other"), None);
        assert_eq!(parse_record_text(text.replace("pair_cap=16", "pair_cap=32").as_bytes(), "driver"), None);
        assert_eq!(parse_record_text(text.replace(SET_MAGIC, "DSA7S001").as_bytes(), "driver"), None);
        assert_eq!(parse_record_text(&text.as_bytes()[..text.len() - 3], "driver"), None);
        let listed = checked_manifest(manifest, record).unwrap();
        assert_eq!(listed.graphics, BTreeSet::from([1, 2]));
        assert_eq!(listed.compute, BTreeSet::from([3, 4]));
        assert_eq!(listed.refused.get(&(5, true)).map(String::as_str), Some("named"));
        assert!(checked_manifest(b"g 01\ng 02\nr 05 1 named\n", record).is_none());
        assert!(checked_manifest(b"g 01\ng 02\nc 03\nc 06\nr 05 1 named\n", record).is_none());
        assert!(checked_manifest(b"g 01\ng 06\nc 03\nc 04\nr 05 1 named\n", record).is_none());
        assert!(checked_manifest(&manifest[..manifest.len() - 1], record).is_none());
        assert!(checked_manifest(manifest, SetRecord { compute_refused: 0, ..record }).is_none());
        assert!(record.check_reload(record.coverage).is_ok());
        assert!(record.check_reload(super::super::startup::WholeCoverage {
            graphics_loaded: 2, graphics_refused: 0, ..record.coverage
        }).is_err());
    }

    #[test]
    fn whole_completion_record_loads_legacy_timer_and_rejects_corruption() {
        let temp = super::super::tests::Temp::new();
        let identity = super::super::vulkan::Identity {
            uuid: [0xab; 16], binary_version: 27, pipeline_cache_uuid: [0; 16], modes: 0,
        };
        let manifest = b"g 01\ng 02\nc 03\nc 04\nr 05 1 named\n";
        let record = fixture_record(manifest);
        let dir = temp.0.join(identity.folder_name());
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join(SET_RECORD);
        let saves = temp.0.join("saves");
        std::fs::create_dir(&saves).unwrap();
        let manifest_path = saves.join("whole.keys");
        std::fs::write(&manifest_path, manifest).unwrap();

        let canonical = record_text(record, &identity.text());
        std::fs::write(&path, &canonical).unwrap();
        let expected = trusted_record(&temp.0, &identity).unwrap();
        assert_eq!(expected.0, record);

        let (body, _) = canonical.rsplit_once("seal=").unwrap();
        let legacy_body = format!("{body}timer cmp_driver=[runs=2 wall_s=0.100 cpu_s=0.080] driver_hits=[gfx=0 cmp=0]\n");
        let seal = super::super::checksum(legacy_body.as_bytes());
        let legacy = format!("{legacy_body}seal={seal:016x}\n");
        std::fs::write(&path, &legacy).unwrap();
        assert_eq!(trusted_record(&temp.0, &identity).unwrap(), expected);
        assert_eq!(std::fs::read(&path).unwrap(), legacy.as_bytes());

        std::fs::write(&path, legacy.replace("wall_s=0.100", "wall_s=0.101")).unwrap();
        assert_eq!(trusted_record(&temp.0, &identity), Err("complete_set_invalid"));
        std::fs::write(&path, legacy).unwrap();
        std::fs::write(&manifest_path, b"g 01\ng 02\nc 03\nc 06\nr 05 1 named\n").unwrap();
        assert_eq!(trusted_record(&temp.0, &identity), Err("complete_set_invalid"));
    }

    #[test]
    fn whole_preparation_rejects_sample_and_per_save_roots() {
        let temp = super::super::tests::Temp::new();
        assert!(check_whole_root(&temp.0.join("bindless-SAMPLE-test")).is_err());
        assert!(check_whole_root(&temp.0).is_ok());
        let saves = temp.0.join("saves");
        std::fs::create_dir(&saves).unwrap();
        std::fs::write(saves.join("whole.keys"), "").unwrap();
        assert!(check_whole_root(&temp.0).is_ok());
        std::fs::write(saves.join("save.keys"), "").unwrap();
        assert!(check_whole_root(&temp.0).is_err());
    }

    #[test]
    fn whole_completion_record_missing_is_named() {
        let identity = super::super::vulkan::Identity {
            uuid: [0xab; 16], binary_version: 27, pipeline_cache_uuid: [0; 16], modes: 0,
        };
        assert_eq!(trusted_record(Path::new("no-such-store-root-for-the-test"), &identity), Err("complete_set_missing"));
    }

    #[test]
    fn a_missing_set_record_names_the_identity_parts_that_differ() {
        let temp = super::super::tests::Temp::new();
        let identity = super::super::vulkan::Identity { uuid: [0xab; 16], binary_version: 27, pipeline_cache_uuid: [1; 16], modes: 7 };
        let other = |modes: u64, version: u32| super::super::vulkan::Identity { modes, binary_version: version, ..identity_copy(&identity) };
        // Positive: a build for the same card and driver with other enabled features is the closest folder, and only `modes` differs.
        let built = other(9, 27).folder_name();
        std::fs::create_dir(temp.0.join(&built)).unwrap();
        std::fs::write(temp.0.join(&built).join(SET_RECORD), b"x").unwrap();
        std::fs::create_dir(temp.0.join(other(9, 26).folder_name())).unwrap();
        // Not device folders: never listed.
        std::fs::create_dir(temp.0.join("saves")).unwrap();
        let detail = refusal_detail(&temp.0, &identity, "complete_set_missing");
        assert!(detail.starts_with("complete_set_missing: device_folder="), "{detail}");
        assert!(detail.contains(&format!("{built} (has a set record; differs in modes)")), "{detail}");
        assert!(detail.contains("has no set record; differs in shaderBinaryVersion+modes"), "{detail}");
        assert!(detail.find(&built).unwrap() < detail.find(&other(9, 26).folder_name()).unwrap(), "{detail}");
        assert!(!detail.contains("saves"), "{detail}");
        // The same identity with no record: the build did not complete.
        std::fs::create_dir(temp.0.join(identity.folder_name())).unwrap();
        assert!(refusal_detail(&temp.0, &identity, "complete_set_missing").contains("the same identity, has no set record"));
        // Negative: another refusal reads no directory and says no device folder differs; an empty root has no device folder at all.
        assert_eq!(refusal_detail(&temp.0, &identity, "complete_set_invalid"), format!("complete_set_invalid (device_folder={})", identity.folder_name()));
        let empty = super::super::tests::Temp::new();
        assert!(refusal_detail(&empty.0, &identity, "complete_set_missing").contains("no device folder at all"));
        assert!(differing_parts("not-a-folder", &identity.folder_name()).is_none());
    }

    fn identity_copy(identity: &super::super::vulkan::Identity) -> super::super::vulkan::Identity {
        super::super::vulkan::Identity {
            uuid: identity.uuid, binary_version: identity.binary_version, pipeline_cache_uuid: identity.pipeline_cache_uuid, modes: identity.modes,
        }
    }

    #[test]
    fn the_verbs_parse_and_the_pair_plan_counts_the_product_of_its_axes() {
        assert_eq!(Verb::parse("whole-cover"), Some(Verb::Cover));
        assert_eq!(Verb::parse("whole"), Some(Verb::Build));
        assert_eq!(Verb::parse("whole-dry"), Some(Verb::Dry));
        assert_eq!(Verb::parse("shared"), None);
        let h = histogram([1u64, 2, 3, 100].into_iter(), &[1, 2, 4]);
        assert_eq!(h, "<=1:1 <=2:1 <=4:1 >4:1");
    }

    #[test]
    fn the_parallel_map_keeps_the_order_of_its_items() {
        let items: Vec<u32> = (0..500).collect();
        let out = parallel(&items, 7, |x| x * 2);
        assert_eq!(out, items.iter().map(|x| x * 2).collect::<Vec<_>>());
    }

    /// Runs `items` through `parallel(.., threads)` and returns the results with the most items that ran at once.
    fn peak_running(items: &[u32], threads: usize) -> (Vec<u32>, usize) {
        use std::sync::atomic::AtomicUsize;
        let (running, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let out = parallel(items, threads, |x| {
            let now = running.fetch_add(1, Ordering::SeqCst) + 1;
            peak.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(2));
            running.fetch_sub(1, Ordering::SeqCst);
            x * 2
        });
        (out, peak.load(Ordering::SeqCst))
    }

    /// Positive: under a governor one caller asking for 2 threads runs up to the budget of 4 items at once (a half whose partner has
    /// nothing left takes the free permits), in order, and the scope's end gives the thread its own count back. Negative: without a
    /// governor the same call never runs more than its 2, and a caller asking for one thread stays sequential even under one.
    #[test]
    fn a_governed_parallel_uses_the_whole_budget_and_an_ungoverned_one_keeps_its_threads() {
        let items: Vec<u32> = (0..64).collect();
        let want: Vec<u32> = items.iter().map(|x| x * 2).collect();
        let (out, peak) = peak_running(&items, 2);
        assert_eq!((out, peak <= 2), (want.clone(), true));

        let governor = Governor::new(4);
        {
            let _scope = governor.enter();
            // Four items that each wait until all four are inside prove four really run together (two threads could not).
            let inside = std::sync::atomic::AtomicUsize::new(0);
            let met = parallel(&[0u32; 4], 2, |_| {
                inside.fetch_add(1, Ordering::SeqCst);
                let until = Instant::now() + std::time::Duration::from_secs(10);
                while inside.load(Ordering::SeqCst) < 4 && Instant::now() < until {
                    std::thread::yield_now();
                }
                inside.load(Ordering::SeqCst) == 4
            });
            assert_eq!(met, [true; 4]);
            let (out, peak) = peak_running(&items, 2);
            assert_eq!(out, want);
            assert!(peak <= 4, "{peak}");
            let (out, peak) = peak_running(&items, 1);
            assert_eq!((out, peak), (want.clone(), 1));
        }
        assert!(governor.report().1 <= 4);
        let (out, peak) = peak_running(&items, 2);
        assert_eq!((out, peak <= 2), (want, true));
    }

    /// Positive: two callers sharing one governor (the two halves of a load) never run more than the budget between them, whichever
    /// half asks, and each gets its own results in order. Negative: an item that fans out again does not wait for a second permit
    /// (a budget of 2 held by two items would never finish), and the nested call keeps its own thread count.
    #[test]
    fn halves_under_one_governor_stay_inside_the_budget_and_a_nested_fan_out_does_not_deadlock() {
        use std::sync::atomic::AtomicUsize;
        let governor = Governor::new(3);
        let (running, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let half = |n: u32, threads: usize| {
            let _scope = governor.enter();
            let items: Vec<u32> = (0..n).collect();
            let out = parallel(&items, threads, |x| {
                let now = running.fetch_add(1, Ordering::SeqCst) + 1;
                peak.fetch_max(now, Ordering::SeqCst);
                std::thread::sleep(std::time::Duration::from_millis(1));
                running.fetch_sub(1, Ordering::SeqCst);
                x + 1
            });
            assert_eq!(out, items.iter().map(|x| x + 1).collect::<Vec<_>>());
        };
        std::thread::scope(|s| {
            s.spawn(|| half(40, 2));
            half(25, 2);
        });
        assert!(peak.load(Ordering::SeqCst) <= 3, "{}", peak.load(Ordering::SeqCst));
        assert!(governor.report().1 <= 3);

        let small = Governor::new(2);
        let _scope = small.enter();
        let nested = parallel(&[1u32, 2, 3, 4], 2, |x| parallel(&[1u32, 2, 3], 2, |y| x * y).into_iter().sum::<u32>());
        assert_eq!(nested, [6, 12, 18, 24]);
        assert!(small.report().1 <= 2);
    }
}
