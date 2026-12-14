//! `--native-objects shared <input> <shared-root> <save-name>`: builds a capture input's programs into the shared
//! store (`shared`), once per key.
//!
//! Each program of the input is made canonical (`tool::canonical_program`) and keyed (`SharedKey::of`). A key whose
//! entry or refusal is already in the store is `have`: nothing is compiled for it (its record facts are compared, a
//! difference is a named conflict). Any other key is compiled into `tmp/` and committed by one create-only rename
//! (`shared::publish_entry`), so any number of builds may run at once and the first to commit a key wins; a build
//! that disagrees with the winner is a conflict, never an overwrite. The build's deterministic refusals are stored
//! as refusals (`refused/<K>.txt`); a Vulkan, I/O or driver error is reported and never stored.
//!
//! The save's key list (`saves/<name>.keys`) is written last: the keys this save uses, whatever became of them. The
//! whole-store `complete.txt` and `driver-key.txt` of `ready` are not used: completeness is per entry.

use super::compute::ComputeShape;
use super::shared::{self, Added, KeyList, Kind, SharedKey, SharedRoot};
use super::tool::{self, Folder};
use super::vulkan::Identity;
use super::{Manifest, PairRow, Program, atomic_write};
use crate::gpu::native_pass::direct::device::Device;
use crate::gpu::vk as runtime_vk;
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

/// What a build did, by the plan's row.
#[derive(Default)]
struct Tally {
    added: u32,
    have: u32,
    refused: u32,
    conflicts: u32,
    /// Keys that failed for a reason that is never stored (Vulkan, I/O, the driver).
    errors: u32,
    by_name: BTreeMap<String, u32>,
}

impl Tally {
    fn refuse(&mut self, name: &str) {
        self.refused += 1;
        *self.by_name.entry(name.to_owned()).or_default() += 1;
    }

    fn row(&self, label: &str) -> String {
        let names: Vec<String> = self.by_name.iter().map(|(name, n)| format!("{name}={n}")).collect();
        format!("A7 {label} added={} have={} refused={} conflicts={} errors={} refusals=[{}]",
            self.added, self.have, self.refused, self.conflicts, self.errors, names.join(","))
    }
}

/// The deterministic refusals the build stores: a row of the build's own refusal lines.
fn deterministic(lines: &[String]) -> bool {
    lines.iter().any(|line| line.starts_with("A7 SOURCE_REFUSED ") || line.starts_with("A7 STORE_RECIPE_REFUSED "))
}

pub(super) fn run(c: &runtime_vk::Ctx, d: &Device, identity: &Identity, input: &Path, root: &Path, name: &str) -> Result<(), String> {
    let root = shared::check_location(root)?;
    tool::set_bindless_records(shared::is_bindless_root(&root));
    super::reuse::install(c, identity, &root, false)?;
    let start = Instant::now();
    let shared = SharedRoot::open(&root, identity, true)?;
    let mut list = KeyList::read(&root, name)?;
    let (graphics, keyed, translation_refused) = graphics_keys(&shared, input)?;
    let mut tally = graphics;
    list.graphics.extend(keyed.keys().copied());
    let mut compiled = 0u32;
    let mut compile_us = 0u128;
    for (&k, (row, canon)) in &keyed {
        if shared.has_entry(k) {
            tally.have += 1;
            if let Some(field) = shared::record_difference(&shared, k, canon)? {
                shared::note_record_conflict(&shared, k, field)?;
                tally.conflicts += 1;
            }
            continue;
        }
        if shared.has_refusal(k) {
            tally.have += 1;
            continue;
        }
        if let Some((reason, receipts)) = translation_refused.get(&k) {
            let reason = *reason;
            match shared::publish_refusal(&shared, k, reason).and_then(|added| {
                if added == Added::New {
                    super::receipts::publish_graphics_stop(&shared, k, reason, receipts)?;
                }
                Ok(added)
            }) {
                Ok(Added::New) => tally.refuse(reason),
                Ok(Added::Already) => tally.have += 1,
                Err(e) if e == shared::STORE_KEY_CONFLICT => tally.conflicts += 1,
                Err(e) => {
                    eprintln!("A7 SHARED_ERROR key={k:016x} {e}");
                    tally.errors += 1;
                }
            }
            continue;
        }
        // A pixel stage whose one form needs more fragment output Locations than the device has (`rdna::translate::mrt_location_count`)
        // is not built: the named refusal `mrt_untyped_over_locations`, as the draw and the whole-game build name it.
        if output_locations(canon) > c.limits.max_fragment_output_attachments {
            let reason = crate::gpu::native_frame::draw::refusal::MRT_UNTYPED_OVER_LOCATIONS;
            match shared::publish_refusal(&shared, k, reason) {
                Ok(Added::New) => tally.refuse(reason),
                Ok(Added::Already) => tally.have += 1,
                Err(e) if e == shared::STORE_KEY_CONFLICT => tally.conflicts += 1,
                Err(e) => {
                    eprintln!("A7 SHARED_ERROR key={k:016x} {e}");
                    tally.errors += 1;
                }
            }
            continue;
        }
        let begun = Instant::now();
        let stage = shared.new_stage(k)?;
        let folder = Folder { dir: stage.clone(), identity: shared.identity().to_owned() };
        let mut refusals = Vec::new();
        let built = (|| -> Result<(), String> {
            // A bindless program's layout is the one its translation has (the key, made before, is of the canonical record).
            let mut canon = canon.clone();
            tool::bindless_layout(&mut canon)?;
            atomic_write(&stage.join("record.a7p"), &canon.encode()?).map_err(|e| e.to_string())?;
            let row = PairRow { id: k, ..row.clone() };
            tool::compile_sink(c, d, &folder, &[(row, canon)], false, &mut |_| {}, &mut |line| refusals.push(line.to_owned()), &|_| k)?;
            // The entry is the key's files only; the per-save tool's marker of the driver is not part of it.
            let _ = fs::remove_file(stage.join("identity.txt"));
            Ok(())
        })();
        compiled += 1;
        compile_us += begun.elapsed().as_micros();
        match built {
            Ok(()) => match shared::publish_entry(&shared, k, &stage, Kind::Graphics) {
                Ok(Added::New) => tally.added += 1,
                Ok(Added::Already) => tally.have += 1,
                Err(e) if e == shared::STORE_KEY_CONFLICT => tally.conflicts += 1,
                Err(e) => {
                    eprintln!("A7 SHARED_ERROR key={k:016x} {e}");
                    tally.errors += 1;
                }
            },
            Err(why) => {
                let _ = fs::remove_dir_all(&stage);
                if deterministic(&refusals) {
                    for line in &refusals {
                        eprintln!("{line}");
                    }
                    let reason = tool_refusal_name(canon);
                    match shared::publish_refusal(&shared, k, reason) {
                        Ok(Added::New) => tally.refuse(reason),
                        Ok(Added::Already) => tally.have += 1,
                        Err(e) if e == shared::STORE_KEY_CONFLICT => tally.conflicts += 1,
                        Err(e) => {
                            eprintln!("A7 SHARED_ERROR key={k:016x} {e}");
                            tally.errors += 1;
                        }
                    }
                } else {
                    eprintln!("A7 SHARED_ERROR key={k:016x} {why}");
                    tally.errors += 1;
                    list.graphics.remove(&k);
                }
            }
        }
    }
    println!("{}", tally.row("SHARED"));
    println!("A7 SHARED_PAIRS keys={} compiled={compiled} compile_us={compile_us}", keyed.len());

    let mut cs = Tally::default();
    compute_entries(c, d, &shared, input, name, &mut list, &mut cs)?;
    list.dispatch = crate::gpu::native_frame::savedstore::read_refusal_names(input);
    println!("{}", cs.row("SHARED_COMPUTE"));
    for line in super::floatcensus::lines().into_iter().chain(super::lanescensus::lines()) {
        println!("{line}");
    }
    println!("A7 STORE_TIMER tool=shared {}", super::timer::fields(u64::from(tally.added), u64::from(cs.added)));

    list.write(&root, name)?;
    let (entries, refusals) = shared.counts();
    println!("A7 SHARED_STORE entries={entries} refused={refusals} conflict_keys={} tmp_left={} keys_graphics={} keys_compute={} seconds={:.3}",
        shared.conflict_keys()?.len(), shared.stage_leftovers(), list.graphics.len(), list.compute.len(), start.elapsed().as_secs_f64());
    // A build that could not finish a key for a reason that is not the key's own (a conflict is the store's to report) fails.
    if tally.errors + cs.errors != 0 {
        return Err(format!("A7 SHARED errors={}", tally.errors + cs.errors));
    }
    Ok(())
}

/// The refusal the per-save loader gives a program whose build left no files.
fn tool_refusal_name(canon: &Program) -> &'static str {
    super::startup::missing_recipe_name(canon)
}

/// The input's programs, canonical and keyed: one (row, record) per key. Programs refused before a key exists are
/// counted by the name the per-save loader gives them (they have no key; a lookup computes the same name).
type GraphicsStops = BTreeMap<u64, (&'static str, super::receipts::GraphicsBatch)>;

fn graphics_keys(shared: &SharedRoot, input: &Path) -> Result<(Tally, BTreeMap<u64, (PairRow, Program)>, GraphicsStops), String> {
    let manifest = Manifest::read(input)?;
    let extra = Manifest::read_misses(input)?;
    let mut by_capture = BTreeMap::<u64, Vec<&PairRow>>::new();
    for rows in manifest.pairs.values().chain(extra.pairs.values()) {
        for row in rows {
            by_capture.entry(row.id).or_default().push(row);
        }
    }
    let mut tally = Tally::default();
    let mut keyed = BTreeMap::<u64, (PairRow, Program)>::new();
    let mut named = GraphicsStops::new();
    let mut unread = 0u32;
    for (captured, rows) in by_capture {
        let raw = match Program::read(input, captured) {
            Ok(raw) => raw,
            Err(why) => {
                // A record made under another translator (`translator source hash differs`) is walked again with the from-save tool.
                eprintln!("A7 PROGRAM_UNREAD prog={captured:016x} reason={why}");
                unread += 1;
                continue;
            }
        };
        if rows.iter().any(|row| tool::validate_row(&raw, row).is_err()) {
            eprintln!("A7 PROGRAM_REFUSED prog={captured:016x} reason=annotation_differs");
            tally.refuse("annotation_differs");
            continue;
        }
        let row = rows[0].clone();
        super::floatcensus::note_graphics(&raw);
        let canon = match tool::canonical_program(raw) {
            Ok(canon) => canon,
            Err(reason) => {
                eprintln!("A7 PROGRAM_REFUSED prog={captured:016x} reason={reason}");
                let name = if reason == "image_type_not_dim" { "image_type_not_dim" } else { tool::canonical_refusal(reason) };
                tally.refuse(name);
                continue;
            }
        };
        // The one form: the layout and the modules are those of the one-form specs, not of the spec the capture was made under.
        let mut canon = canon;
        let mut receipts = [None, None];
        let translation_refusal = match super::wholeset::relayout_with(
            &mut canon, crate::gpu::native_frame::stagedecode::push_fits, Some(&mut receipts),
        ) {
            Ok(named) => named,
            Err(reason) => {
                eprintln!("A7 PROGRAM_REFUSED prog={captured:016x} reason={reason}");
                tally.refuse(reason);
                continue;
            }
        };
        let key = match SharedKey::of(&canon) {
            Ok(key) => key.0,
            Err(reason) => {
                eprintln!("A7 PROGRAM_REFUSED prog={captured:016x} reason={reason}");
                tally.refuse(shared::intern(&reason));
                continue;
            }
        };
        // A translation that does not carry the program out as the guest does (a warning, an error) is refused under the key by its
        // own name, as the compute lowering names it: the draw gives that name, not `store_miss`.
        if let Some(reason) = translation_refusal {
            eprintln!("A7 PROGRAM_REFUSED prog={captured:016x} key={key:016x} reason={reason}");
            named.insert(key, (reason, receipts));
        }
        match keyed.get(&key) {
            // The same key from another record of this input: it must agree in the facts the key leaves out.
            Some((_, first)) => {
                let bits = |p: &Program| {
                    let mut out = Vec::new();
                    p.vs.encode_write_bits(&mut out);
                    if let Some(ps) = &p.ps { ps.encode_write_bits(&mut out); }
                    out
                };
                if bits(first) != bits(&canon) {
                    shared::note_record_conflict(shared, key, "write_bits")?;
                    tally.conflicts += 1;
                }
            }
            None => {
                keyed.insert(key, (row, canon));
            }
        }
    }
    println!("A7 SHARED_INPUT programs={} keys={} unread={unread} unkeyed_refused={}", keyed_programs(&manifest, &extra), keyed.len(), tally.refused);
    if unread != 0 {
        return Err(format!("A7 SHARED_INPUT unread={unread} (a record made under another translator is walked again first)"));
    }
    Ok((tally, keyed, named))
}

fn keyed_programs(manifest: &Manifest, extra: &Manifest) -> usize {
    let mut ids = std::collections::BTreeSet::new();
    for rows in manifest.pairs.values().chain(extra.pairs.values()) {
        ids.extend(rows.iter().map(|row| row.id));
    }
    ids.len()
}

/// Threads the per-save build compiles its compute programs on: `DS_SHARED_COMPUTE_THREADS`, else 1 (one at a time, as before).
fn compute_threads() -> usize {
    std::env::var("DS_SHARED_COMPUTE_THREADS").ok().and_then(|v| v.parse().ok()).filter(|&n| n >= 1).unwrap_or(1)
}

/// Only translation overlaps. Consume in file order, with at most eight shapes per worker
/// ahead of the caller. A single worker stays on the calling thread and allocates no batch.
fn ordered_shapes<R: Send>(
    shapes: Vec<ComputeShape>, workers: usize, mut note: impl FnMut(&ComputeShape),
    lower: impl Fn(&ComputeShape) -> R + Sync,
) -> impl Iterator<Item = (ComputeShape, R)> {
    let workers = workers.clamp(1, 8);
    let mut shapes = shapes.into_iter();
    let mut ready = Vec::new().into_iter();
    // The device modes are process-wide except for the unit tests' no-device scope.
    #[cfg(test)]
    let no_device = !crate::gpu::offer_modes::known();
    std::iter::from_fn(move || {
        if workers > 1 && ready.len() == 0 && !shapes.as_slice().is_empty() {
            let group = &shapes.as_slice()[..shapes.len().min(8 * workers)];
            ready = super::wholetool::parallel(group, workers.min(group.len()), |shape| {
                #[cfg(test)]
                let _scope = no_device.then(crate::gpu::offer_modes::test_scope::without_device);
                lower(shape)
            }).into_iter();
        }
        let shape = shapes.next()?;
        note(&shape);
        let row = if workers == 1 { lower(&shape) } else { ready.next().expect("one result per compute shape") };
        Some((shape, row))
    })
}

/// The input's compute shapes: each lowered program is keyed by its own id (a content id), built into a stage
/// and committed like a graphics entry. A shape the lowering refuses has no program and no key: counted by name.
fn compute_entries(
    c: &runtime_vk::Ctx, d: &Device, shared: &SharedRoot, input: &Path, name: &str, list: &mut KeyList, tally: &mut Tally,
) -> Result<(), String> {
    let mut seen = std::collections::BTreeSet::new();
    let mut shown = std::collections::BTreeSet::new();
    let mut todo = Vec::new();
    let mut stops = super::receipts::ComputeStops::new(Some(name));
    let (shapes, old_token) = super::compute::read_shapes_counted(input)?;
    // (Shapes written under another words token are named, never read and never an error: the input made again has them under this one.)
    for _ in 0..old_token {
        tally.refuse(rdna::translate::OLD_TOKEN_NAME);
    }
    let workers = std::env::var("DS_SHARED_LOWER_THREADS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).clamp(1, 8);
    let start = (workers > 1).then(Instant::now);
    let note = |shape: &ComputeShape| {
        super::floatcensus::note_compute(&shape.capture.header);
        super::lanescensus::note_compute(&shape.capture.code);
    };
    let lower = |shape: &ComputeShape| super::timer::time(super::timer::Phase::CmpTranslate, || shape.lower_for_store());
    for (shape, (lowered, receipt)) in ordered_shapes(shapes, workers, note, lower) {
        let lowered = match lowered {
            Ok(lowered) => lowered,
            Err(refusal) => {
                tally.refuse(&refusal.name);
                // (The reason a name carries, once for each: the count's own name stays the tally's.)
                if !refusal.detail.is_empty() && shown.insert((refusal.name.clone(), refusal.detail.clone())) {
                    eprintln!("A7 COMPUTE_REFUSED name={} prog={:016x} detail=[{}]", refusal.name, shape.capture.code_hash, refusal.detail);
                }
                // The lookup finds no program for this id: it gives back this name (`SavedStore::compute`). A dyn_buffers variant
                // that cannot be made names nothing here: the plain program's own name stands, and a dispatch that needs the
                // variant is `store_miss_dyn`.
                stops.note(&shape.capture, shape.wave64, &shape.resources, shape.addresses, &refusal.name, receipt.as_ref())?;
                if !shape.addresses {
                    list.refuse(shape.capture.code_hash, shape.wave64, &refusal.name);
                }
                continue;
            }
        };
        let k = lowered.program.id();
        if !seen.insert(k) {
            continue;
        }
        list.compute.insert(k);
        if shared.has_entry(k) {
            tally.have += 1;
            continue;
        }
        todo.push((k, lowered, receipt));
    }
    if let Some(start) = start {
        // STORE_TIMER's cmp_translate still sums individual spans, including overlapped work.
        println!("A7 SHARED_LOWER workers={workers} wall_s={:.3}", start.elapsed().as_secs_f64());
    }
    // One path for the per-save tool and the whole tool (`publish_compute`), on `compute_threads` threads (the driver creates the
    // objects side by side, as the whole tool's build does). A driver or layout failure is not stored: the key is not listed, and the
    // next build tries again.
    let results = super::wholetool::parallel(&todo, compute_threads(), |(k, lowered, receipt)| publish_compute(c, d, shared, *k, lowered, receipt.as_ref()));
    for ((k, _, _), result) in todo.iter().zip(results) {
        match result {
            Ok(Added::New) => tally.added += 1,
            Ok(Added::Already) => tally.have += 1,
            Err(e) if e == shared::STORE_KEY_CONFLICT => tally.conflicts += 1,
            Err(e) => {
                eprintln!("A7 SHARED_ERROR compute key={k:016x} {e}");
                tally.errors += 1;
                list.compute.remove(k);
            }
        }
    }
    stops.publish_shared(shared)
}

/// One lowered compute program published into the shared root under its own id (a content id): written into a stage folder,
/// its driver binary made and proved, then committed like a graphics entry. `Already` when the root has it.
pub(super) fn publish_compute(
    c: &runtime_vk::Ctx, d: &Device, shared: &SharedRoot, k: u64, lowered: &super::compute::Lowered,
    receipt: Option<&crate::gpu::native_frame::issue::allwhy::what_if::translation_seal::Adopted>,
) -> Result<Added, String> {
    use super::computevk;
    if shared.has_entry(k) {
        return Ok(Added::Already);
    }
    let stage = shared.new_stage(k)?;
    let folder = Folder { dir: stage.clone(), identity: shared.identity().to_owned() };
    let built = lowered.program.encode()
        .and_then(|record| atomic_write(&stage.join(format!("{k:016x}.a7cp")), &record).map_err(|e| e.to_string()))
        .and_then(|()| computevk::make_binary(c, d, &folder, lowered, receipt).map(|_| ()).map_err(|r| format!("{} {}", r.name, r.detail)));
    match built {
        Ok(()) => shared::publish_entry(shared, k, &stage, Kind::Compute),
        Err(why) => {
            let _ = fs::remove_dir_all(&stage);
            Err(why)
        }
    }
}

/// `--native-objects lax <lax-input> <new-lax-root> <save-name>` (test side only; `lax.rs`): the lax capture's compute shapes
/// built into a NEW lax store root, each entry recording the forms its program was translated with (`lax.txt`, written into the
/// entry before it is published), and the keys listed under the save name. Nothing of any other store is read or written.
pub(super) fn run_lax(c: &runtime_vk::Ctx, d: &Device, identity: &Identity, input: &Path, root: &Path, name: &str) -> Result<(), String> {
    use super::computevk;
    let root = shared::check_location(root)?;
    if root.file_name().is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case("shared")) {
        return Err("a lax store is never the shared store".into());
    }
    let start = Instant::now();
    let forms = super::lax::read_input(input)?;
    let shared = SharedRoot::open(&root, identity, true)?;
    let mut list = KeyList::read(&root, name)?;
    let mut tally = Tally::default();
    let mut seen = std::collections::BTreeSet::new();
    // One program can come from several shapes (frames): its forms are the union of theirs.
    let mut entry_forms: BTreeMap<u64, Vec<&'static str>> = BTreeMap::new();
    let mut lowered_of: BTreeMap<u64, super::compute::Lowered> = BTreeMap::new();
    let (shapes, old_token) = super::compute::read_shapes_counted(input)?;
    for _ in 0..old_token {
        tally.refuse(rdna::translate::OLD_TOKEN_NAME);
    }
    for shape in shapes {
        let Some(shape_forms) = forms.get(&shape.id()) else {
            tally.refuse("shape_not_in_lax_forms");
            continue;
        };
        let lowered = match shape.lower() {
            Ok(lowered) => lowered,
            Err(refusal) => {
                tally.refuse(&refusal.name);
                list.refuse(shape.capture.code_hash, shape.wave64, &refusal.name);
                continue;
            }
        };
        let k = lowered.program.id();
        let e = entry_forms.entry(k).or_default();
        for f in shape_forms {
            if !e.contains(f) {
                e.push(f);
            }
        }
        lowered_of.entry(k).or_insert(lowered);
    }
    for (k, lowered) in &lowered_of {
        let k = *k;
        if !seen.insert(k) {
            continue;
        }
        list.compute.insert(k);
        if shared.has_entry(k) {
            tally.have += 1;
            continue;
        }
        let stage = shared.new_stage(k)?;
        let folder = Folder { dir: stage.clone(), identity: shared.identity().to_owned() };
        let built = lowered.program.encode()
            .and_then(|record| atomic_write(&stage.join(format!("{k:016x}.a7cp")), &record).map_err(|e| e.to_string()))
            .and_then(|()| atomic_write(&stage.join(super::lax::ENTRY_FILE), super::lax::render_entry(&entry_forms[&k]).as_bytes()).map_err(|e| e.to_string()));
        let built = match built {
            Ok(()) => computevk::make_binary(c, d, &folder, lowered, None).map(|_| ()).map_err(|r| format!("{} {}", r.name, r.detail)),
            Err(e) => Err(e),
        };
        match built {
            Ok(()) => match shared::publish_entry(&shared, k, &stage, Kind::Compute) {
                Ok(Added::New) => tally.added += 1,
                Ok(Added::Already) => tally.have += 1,
                Err(e) if e == shared::STORE_KEY_CONFLICT => tally.conflicts += 1,
                Err(e) => {
                    eprintln!("A7 LAX_ERROR compute key={k:016x} {e}");
                    tally.errors += 1;
                    list.compute.remove(&k);
                }
            },
            Err(why) => {
                let _ = fs::remove_dir_all(&stage);
                eprintln!("A7 LAX_ERROR compute key={k:016x} {why}");
                tally.errors += 1;
                list.compute.remove(&k);
            }
        }
    }
    println!("{}", tally.row("LAX_COMPUTE"));
    let mut by_form: BTreeMap<&str, u32> = BTreeMap::new();
    for list in entry_forms.values() {
        for f in list {
            *by_form.entry(f).or_default() += 1;
        }
    }
    println!("A7 LAX_FORMS programs={} {}", entry_forms.len(), by_form.iter().map(|(f, n)| format!("{f}={n}")).collect::<Vec<_>>().join(" "));
    list.write(&root, name)?;
    println!("A7 LAX_STORE keys_compute={} seconds={:.3}", list.compute.len(), start.elapsed().as_secs_f64());
    if tally.errors != 0 {
        return Err(format!("A7 LAX errors={}", tally.errors));
    }
    Ok(())
}

/// How many fragment output Locations a program's pixel stage takes in its recorded form: the colour slots its code exports, one
/// each, three for a split one (`rdna::translate::mrt_location_count`). 0 for a program with no pixel stage.
fn output_locations(program: &super::Program) -> u32 {
    let Some(ps) = &program.ps else { return 0 };
    let (Ok(spec), Ok(code)) = (ps.key_spec(), rdna::decode_program(&ps.code)) else { return 0 };
    rdna::translate::mrt_location_count(&spec.mrt, rdna::translate::mrt_exports_written(&code))
}

#[test]
fn shared_lower_preserves_order_programs_receipts_and_refusals() {
    use super::compute::{ComputeCapture, refusal};
    use crate::gpu::native_frame::issue::allwhy::what_if::translation_seal::stored;
    let _scope = crate::gpu::offer_modes::test_scope::without_device();
    let shape = |words: &[u32], x| ComputeShape {
        capture: ComputeCapture::from_dispatch_registers(words, 0x402c_0000, 0x84, [x, 1, 1]).unwrap(),
        wave64: true, resources: Vec::new(), addresses: false,
    };
    let end = [0xbf81_0000];
    let mut warning = crate::gpu::lane_probe::asm::sopk("s_getreg_b32", 0, 2);
    warning.extend(end);
    // Same code, changed group size, an early refusal, a translator stop and duplicates across a batch boundary.
    let cases = [shape(&end, 64), shape(&end, 32), shape(&end, 0), shape(&warning, 64)];
    let inputs: Vec<_> = cases.iter().cycle().take(19).cloned().collect();
    let run = |workers| {
        let mut noted = Vec::new();
        let rows = ordered_shapes(inputs.clone(), workers, |s| noted.push(s.id()), ComputeShape::lower_for_store)
            .map(|(shape, (result, receipt))| match result {
                Ok(lowered) => {
                    let p = lowered.program;
                    let id = stored::Identity::new(p.id(), p.cs.code_hash, rdna::translate::Stage::Compute, &p.cs.spec, p.cs.spirv_hash);
                    Ok((p.encode().unwrap(), lowered.spirv, stored::encode(id, &receipt.unwrap()).unwrap()))
                }
                Err(reason) => {
                    let stop = receipt.map(|r| stored::encode_stop(shape.id(), &reason.name, &r).unwrap());
                    Err((reason, stop))
                }
            }).collect::<Vec<_>>();
        assert_eq!(noted, inputs.iter().map(ComputeShape::id).collect::<Vec<_>>());
        rows
    };
    let serial = run(1);
    assert!(serial[0].is_ok() && serial[1].is_ok());
    assert_ne!(serial[0], serial[1]);
    let (early, receipt) = serial[2].as_ref().unwrap_err();
    assert_eq!(early.name, refusal::WORKGROUP_OVER_LIMIT);
    assert!(receipt.is_none());
    let (warning, receipt) = serial[3].as_ref().unwrap_err();
    assert_eq!(warning.name, refusal::TRANSLATOR_WARNING);
    assert!(receipt.is_some());
    assert_eq!(serial, run(2));
}
