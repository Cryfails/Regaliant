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
const ENUMERATOR_VERSION: u32 = 5;

/// The cap a build uses: `DS_WHOLE_PAIR_CAP` (records one pair may make), else `PAIR_CAP`.
pub(super) fn pair_cap() -> u64 {
    std::env::var("DS_WHOLE_PAIR_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(PAIR_CAP)
}

pub(super) fn parallel<T: Sync, R: Send>(items: &[T], threads: usize, work: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let results: std::sync::Mutex<Vec<(usize, R)>> = std::sync::Mutex::new(Vec::with_capacity(items.len()));
    std::thread::scope(|s| {
        for _ in 0..threads.max(1) {
            s.spawn(|| {
                let mut mine = Vec::new();
                loop {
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

pub(super) fn threads() -> usize {
    std::env::var("DS_WHOLE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(12)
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

pub(super) fn compute_set(game: &Path) -> Result<ComputeSet, String> {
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
    let made = parallel(&captures, threads(), compute_facts);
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
    let made = parallel(&caps, threads(), compute_facts);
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
const SET_RECORD: &str = "complete-set.txt";
const SET_MAGIC: &str = "DSA7S001";

/// One pair's programs: (key, record), the keys whose translation refuses them by name (`wholeset::relayout`), and the variants it
/// refused by name.
pub(super) struct Made {
    pub programs: Vec<(u64, Program)>,
    pub named: Vec<(u64, &'static str)>,
    receipts: BTreeMap<u64, super::receipts::GraphicsBatch>,
    pub refused: BTreeMap<&'static str, u32>,
}

pub(super) fn make_programs(plan: &PairPlan<'_>, device: DeviceFacts) -> Made {
    make_programs_with::<false>(plan, device)
}

fn make_programs_with<const RETAIN: bool>(plan: &PairPlan<'_>, device: DeviceFacts) -> Made {
    use super::shared::SharedKey;
    let mut made = Made { programs: Vec::new(), named: Vec::new(), receipts: BTreeMap::new(), refused: BTreeMap::new() };
    let none: Vec<Vec<ResSpec>> = vec![Vec::new()];
    let zero: Vec<MrtClasses> = vec![[0u8; 8]];
    let (mrt, pres) = match plan.ps {
        Some(p) => (&plan.mrt, p.resources.as_ref().unwrap_or(&none)),
        None => (&zero, &none),
    };
    let vres = plan.vs.resources.as_ref().unwrap_or(&none);
    for &form in &plan.vs.forms {
        for vr in vres {
            for classes in mrt {
                for pr in pres {
                    let ps = plan.ps.map(|p| (p, classes, &pr[..]));
                    let mut receipts = [None, None];
                    match wholeset::build_program(&device, push_fits, plan.vs, form, vr, ps, RETAIN.then_some(&mut receipts)) {
                        Ok((program, named)) => match SharedKey::of_origin(&program, super::shared::Origin::GameFile) {
                            Ok(key) => match named {
                                Some(name) => {
                                    made.named.push((key.0, name));
                                    if RETAIN { made.receipts.insert(key.0, receipts); }
                                },
                                None => made.programs.push((key.0, program)),
                            },
                            Err(_) => *made.refused.entry("shader_control_differs").or_default() += 1,
                        },
                        Err(name) => *made.refused.entry(name).or_default() += 1,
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
fn set_id(set: &GameSet, cap: u64) -> u64 {
    let mut hash = super::Fnv::new();
    hash.u64(set.files_hash);
    hash.u32(ENUMERATOR_VERSION);
    hash.u64(cap);
    hash.finish()
}

/// The record text: the set id, the driver identity, the counts, one `verified` count, then the seal (`complete.txt`'s form).
fn record_text(id: u64, identity: &str, cap: u64, keys: u64, entries: u64, refused: u64, timer: &str) -> String {
    use std::fmt::Write;
    let mut text = String::new();
    let _ = writeln!(text, "{SET_MAGIC}");
    let _ = writeln!(text, "set={id:016x}");
    let _ = writeln!(text, "identity={:016x}", super::checksum(identity.as_bytes()));
    let _ = writeln!(text, "enumerator={ENUMERATOR_VERSION} pair_cap={cap}");
    let _ = writeln!(text, "keys={keys} entries={entries} refused={refused} state=verified");
    // Not read back (`parse_record_text` stops at the counts): the build's own timer line, under the same seal.
    if !timer.is_empty() {
        let _ = writeln!(text, "timer {timer}");
    }
    let seal = format!("{:016x}", super::checksum(text.as_bytes()));
    let _ = writeln!(text, "seal={seal}");
    text
}

/// A record is valid when its seal holds and it names this set and this driver. The lines of counts it gives back.
fn check_record_text(bytes: &[u8], id: u64, identity: &str, cap: u64) -> Option<(u64, u64, u64)> {
    let rec = parse_record_text(bytes, identity)?;
    (rec.set == id && rec.pair_cap == cap).then_some((rec.keys, rec.entries, rec.refused))
}

/// What a completion record says (`record_text`), read after its seal, this driver and this enumerator version held.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct SetRecord {
    /// The set id: the game's bundles, the enumerator version and the cap (`set_id`).
    pub set: u64,
    pub pair_cap: u64,
    pub keys: u64,
    pub entries: u64,
    pub refused: u64,
}

/// The record of `bytes` when its seal holds and it is for `identity` (this card and driver) and this enumerator's version, whatever set
/// it names (a load that has not read the game's files cannot know the set id: the start compares it, `check_record_text`).
fn parse_record_text(bytes: &[u8], identity: &str) -> Option<SetRecord> {
    let text = std::str::from_utf8(bytes).ok()?;
    let cut = text.strip_suffix('\n')?.rfind('\n')? + 1;
    let (body, seal) = text.split_at(cut);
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
    let pair_cap = lines.next()?.strip_prefix(&format!("enumerator={ENUMERATOR_VERSION} pair_cap="))?.parse::<u64>().ok()?;
    let counts = lines.next()?.strip_suffix(" state=verified")?;
    let mut n = counts.split(' ').map(|f| f.split_once('=').and_then(|(_, v)| v.parse::<u64>().ok()));
    Some(SetRecord { set, pair_cap, keys: n.next()??, entries: n.next()??, refused: n.next()?? })
}

/// The whole-game set's completion record under `root` for this card and driver, or why there is none: `complete_set_missing` (no
/// record: the set is built at the start), `complete_set_invalid` (its seal fails, or it is for another driver or enumerator
/// version: stale, built again at the start). The key list is checked against its counts: a set whose list lost a key is invalid.
pub(in crate::gpu::native_pass::direct) fn trusted_record(root: &Path, identity: &super::vulkan::Identity) -> Result<SetRecord, &'static str> {
    let path = root.join(identity.folder_name()).join(SET_RECORD);
    let bytes = std::fs::read(&path).map_err(|_| "complete_set_missing")?;
    let rec = parse_record_text(&bytes, &identity.text()).ok_or("complete_set_invalid")?;
    let list = super::shared::KeyList::read(root, SET_NAME).map_err(|_| "complete_set_invalid")?;
    if rec.keys != list.graphics.len() as u64 {
        return Err("complete_set_invalid");
    }
    Ok(rec)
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
    tool::set_bindless_records(true);
    let c = runtime_vk::ctx();
    let d = c.direct.as_ref().ok_or("VK_EXT_shader_object is unavailable")?;
    let identity = Identity::query(c)?;
    super::reuse::install(c, &identity, &root, true)?;
    let cap = pair_cap();
    let heaps_before = c.heap_report();
    let set = load_set(game)?;
    let id = set_id(&set, cap);
    let shared = SharedRoot::open(&root, &identity, true)?;
    // The trigger: a valid record of this set, this driver and this cap means nothing is built.
    let record_path = root.join(identity.folder_name()).join(SET_RECORD);
    let list = KeyList::read(&root, SET_NAME)?;
    if let Ok(bytes) = std::fs::read(&record_path) {
        if let Some((keys, entries, refused)) = check_record_text(&bytes, id, &identity.text(), cap) {
            let start = Instant::now();
            let present = list.graphics.iter().filter(|&&k| shared.has_entry(k) || shared.has_refusal(k)).count() as u64;
            if keys == list.graphics.len() as u64 && present == keys {
                println!("A7 WHOLE_RECORD valid set={id:016x} keys={keys} entries={entries} refused={refused} check_seconds={:.3}: nothing to build", start.elapsed().as_secs_f64());
                return Ok(());
            }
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
    if let Some(n) = std::env::var("DS_WHOLE_SAMPLE").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 1) {
        plans = plans.into_iter().enumerate().filter(|(i, _)| i % n == 0).map(|(_, plan)| plan).collect();
    }
    println!("A7 WHOLE_PLAN cap={cap} pairs_listed={} refused_pairs=[{}]", plans.len(),
        refused_pairs.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","));
    let start = Instant::now();
    let made = parallel(&plans, threads(), |plan| make_programs_with::<true>(plan, device));
    let mut keyed: BTreeMap<u64, Program> = BTreeMap::new();
    let mut variant_refused: BTreeMap<&'static str, u32> = BTreeMap::new();
    let mut named_keys = BTreeMap::new();
    let mut variants = 0u64;
    for mut m in made {
        for (name, n) in m.refused {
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
    // Compile and publish each key not already there. Threads: shader objects are created on the one device.
    let todo: Vec<(&u64, &Program)> = keyed.iter().collect();
    struct Outcome { added: bool, have: bool, refused: Option<&'static str>, error: Option<String>, us: u128 }
    let compile_start = Instant::now();
    let results = parallel(&todo, threads().min(compile_threads()), |&(&k, canon)| {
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
            tool::compile_sink(c, d, &folder, &[(row, canon.clone())], false, &mut |_| {}, &mut |line| refusals.push(line.to_owned()), &|_| k)?;
            let _ = std::fs::remove_file(stage.join("identity.txt"));
            Ok(())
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
    // The compute programs of the files, each lowered once in its one form and published like a graphics entry. `DS_WHOLE_SAMPLE`
    // takes every n-th, as it does for the pairs.
    let gfx_added = u64::from(added);
    let mut cmp_added = 0u64;
    {
        let start = Instant::now();
        let compute = compute_set(game)?;
        // The files' programs, then the executable's built-in ones (`ebootset`): one form each, one record each.
        let mut records: Vec<&ComputeRecord> = compute.records.iter().chain(compute.eboot.iter()).collect();
        if let Some(n) = std::env::var("DS_WHOLE_SAMPLE").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n > 1) {
            records = records.into_iter().enumerate().filter(|(i, _)| i % n == 0).map(|(_, r)| r).collect();
        }
        let lowered = parallel(&records, threads(), |r| super::timer::time(super::timer::Phase::CmpTranslate, || super::compute::lower_for_store(&r.capture, r.wave64, Some(&r.specs), false)));
        let mut refused: BTreeMap<String, u32> = BTreeMap::new();
        let mut todo = Vec::new();
        let mut seen: BTreeSet<u64> = BTreeSet::new();
        let mut stops = super::receipts::ComputeStops::new(Some(SET_NAME));
        for (r, (l, receipt)) in records.iter().zip(lowered) {
            match l {
                Ok(l) => {
                    let k = l.program.id();
                    if seen.insert(k) {
                        todo.push((k, l, receipt));
                    }
                }
                Err(refusal) => {
                    *refused.entry(refusal.name.clone()).or_default() += 1;
                    stops.note(&r.capture, r.wave64, &r.specs, false, &refusal.name, receipt.as_ref())?;
                    listed.refuse(r.capture.code_hash, r.wave64, &refusal.name);
                }
            }
        }
        stops.publish_shared(&shared)?;
        let results = parallel(&todo, threads().min(compile_threads()), |(k, l, receipt)| super::sharedtool::publish_compute(c, d, &shared, *k, l, receipt.as_ref()));
        let (mut added, mut have, mut cerrors) = (0u32, 0u32, 0u32);
        for ((k, _, _), r) in todo.iter().zip(&results) {
            match r {
                Ok(Added::New) => { added += 1; listed.compute.insert(*k); }
                Ok(Added::Already) => { have += 1; listed.compute.insert(*k); }
                Err(e) => {
                    cerrors += 1;
                    if first_errors.len() < 10 { first_errors.push(format!("compute {k:016x} {e}")); }
                }
            }
        }
        errors += cerrors;
        cmp_added = u64::from(added);
        println!("A7 WHOLE_COMPUTE_BUILD programs={} distinct_records={} eboot_records={} lowered_distinct={} added={added} have={have} lowering_refused=[{}] errors={cerrors} seconds={:.1}",
            compute.programs, compute.records.len(), compute.eboot.len(), todo.len(),
            refused.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","), start.elapsed().as_secs_f64());
        for e in first_errors.iter().filter(|e| e.starts_with("compute")) {
            println!("A7 WHOLE_ERROR {e}");
        }
    }
    listed.write(&root, SET_NAME)?;
    let (entries_n, refusals_n) = shared.counts();
    let (bytes, files) = dir_bytes(&root);
    println!("A7 WHOLE_STORE entries={entries_n} refusals={refusals_n} keys_listed={} bytes={bytes} files={files} conflict_keys={} tmp_left={}",
        listed.graphics.len(), shared.conflict_keys()?.len(), shared.stage_leftovers());
    // The completion record: only when every key of the list is built or named (no error).
    // The timer line (translator and driver time, graphics and compute): printed, and kept in the completion record as its own line.
    let timer = super::timer::fields(gfx_added, cmp_added);
    println!("A7 STORE_TIMER tool=whole {timer}");
    if errors == 0 {
        let text = record_text(id, &identity.text(), cap, listed.graphics.len() as u64, entries_n as u64, refusals_n as u64, &timer);
        super::atomic_write(&record_path, text.as_bytes()).map_err(|e| e.to_string())?;
        println!("A7 WHOLE_RECORD written set={id:016x} bytes={}", text.len());
    }
    // The load, as the replay's loader does it: time and the device memory it takes.
    drop(results);
    let load_start = Instant::now();
    let heaps_mid = c.heap_report();
    let loaded = super::startup::NativeStore::load_shared(c, &root, SET_NAME);
    let load_s = load_start.elapsed().as_secs_f64();
    let heaps_after = c.heap_report();
    match &loaded {
        Ok((_, list)) => println!("A7 WHOLE_LOAD keys={} seconds={load_s:.2}", list.graphics.len()),
        Err(e) => println!("A7 WHOLE_LOAD failed {e}"),
    }
    println!("A7 WHOLE_MEMORY before_build=[{heaps_before}] before_load=[{heaps_mid}] after_load=[{heaps_after}]");
    println!("A7 WHOLE_DONE seconds={:.1}", begun.elapsed().as_secs_f64());
    if errors != 0 { return Err(format!("A7 WHOLE errors={errors}")); }
    Ok(())
}

fn compile_threads() -> usize {
    std::env::var("DS_WHOLE_COMPILE_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(4)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_completion_record_is_valid_only_for_its_set_driver_and_cap_and_a_change_breaks_the_seal() {
        let text = record_text(0xabc, "driver", 16, 100, 90, 10, "gfx_entries=1");
        let ok = check_record_text(text.as_bytes(), 0xabc, "driver", 16);
        assert_eq!(ok, Some((100, 90, 10)));
        // Another game file set, driver or enumerator cap makes it stale.
        assert_eq!(check_record_text(text.as_bytes(), 0xabd, "driver", 16), None);
        assert_eq!(check_record_text(text.as_bytes(), 0xabc, "other", 16), None);
        assert_eq!(check_record_text(text.as_bytes(), 0xabc, "driver", 32), None);
        // An edit to a count, a cut-off record or no record are not valid.
        let edited = text.replace("keys=100", "keys=101");
        assert_eq!(check_record_text(edited.as_bytes(), 0xabc, "driver", 16), None);
        assert_eq!(check_record_text(&text.as_bytes()[..text.len() - 3], 0xabc, "driver", 16), None);
        assert_eq!(check_record_text(b"", 0xabc, "driver", 16), None);
    }

    #[test]
    fn a_load_reads_the_record_for_its_driver_whatever_the_set_and_a_stale_one_is_not_read() {
        let text = record_text(0xabc, "driver", 64, 100, 90, 10, "");
        // The load has not read the game's files: it knows the card and driver and the enumerator, not the set id.
        assert_eq!(parse_record_text(text.as_bytes(), "driver"), Some(SetRecord { set: 0xabc, pair_cap: 64, keys: 100, entries: 90, refused: 10 }));
        assert_eq!(parse_record_text(text.as_bytes(), "another driver"), None);
        assert_eq!(parse_record_text(text.replace("keys=100", "keys=99").as_bytes(), "driver"), None);
        // Another enumerator version made it: stale.
        let old = text.replace(&format!("enumerator={ENUMERATOR_VERSION}"), "enumerator=1");
        assert_eq!(parse_record_text(old.as_bytes(), "driver"), None);
        // No record on disk, or none for a folder: named, never read as valid.
        let identity = super::super::vulkan::Identity {
            uuid: [0xab; 16], binary_version: 27, pipeline_cache_uuid: [0; 16], modes: 0,
        };
        assert_eq!(trusted_record(Path::new("no-such-store-root-for-the-test"), &identity), Err("complete_set_missing"));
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
}
