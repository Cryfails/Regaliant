//! Which dispatches of a saved frame bind a T# that counts LOD statistics (word 5 bit 25, `lodfeed::lod_counter`), on which queue, and by what
//! sampling forms the program reads it (`lodfeed::lod_form` for a compute stage). A research tool in the test build: it reads one saved frame as the
//! command scan does (`cmdscan.rs`: the same reader, memory and stage decode, no GPU), tallies and writes a text table. Not part of any frame path.
//!
//! `DS_LODSCAN_SAVE` names the save, `DS_LODSCAN_FRAME` (default 0) the frame, `DS_LODSCAN_OUT` the text file (written as `<file>.new`, then renamed).
//! Ignored by default (it maps the frame's blocks into this process and takes minutes).

use super::super::census::{MirrorHost, UNSET, VersionedBlocks, clean_copy, map_frame, refusal_text};
use super::super::effects::{Host, LabelBook};
use super::super::file_host::{FileHost, Save};
use super::super::images::lod_counter;
use super::super::reader::{CommandCtx, CommandHook, Reader};
use super::super::stagedecode::{self, DeviceFacts, NativeStages};
use super::super::trace;
use crate::gpu::desc::Resolved;
use crate::hle::libs::agc_cmd::op;
use parking_lot::Mutex;
use rdna::translate::lodfeed as lf;
use rdna::translate::Stage;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

/// The tally of one frame: metric (text) to count.
#[derive(Default, Debug, PartialEq, Eq)]
pub struct Tally(pub BTreeMap<String, u64>);

impl Tally {
    fn add(&mut self, key: impl Into<String>, n: u64) {
        *self.0.entry(key.into()).or_insert(0) += n;
    }
}

/// The name a sampling or image instruction of a compute stage has in the table: the form's variant, or (a form with an estimate label) the labels'
/// census names.
pub fn form_key(name: &str, msaa: bool) -> Option<String> {
    let (u, labels) = lf::labelled_lod_use(name, Stage::Compute, msaa);
    if labels != 0 {
        return Some(format!("estimate:{}", lf::estimate::names(labels).collect::<Vec<_>>().join("+")));
    }
    Some(match u.form {
        lf::LodForm::NotImage => return None,
        lf::LodForm::Implicit => "implicit".to_string(),
        lf::LodForm::ImplicitBias => "implicit_bias".to_string(),
        lf::LodForm::Explicit => "explicit_lod".to_string(),
        lf::LodForm::ExplicitZero => "explicit_lod_zero".to_string(),
        lf::LodForm::Gradient => "gradient".to_string(),
        lf::LodForm::BaseLevel => "base_level".to_string(),
        lf::LodForm::Operand => "level_operand".to_string(),
        lf::LodForm::Nothing => "nothing".to_string(),
    })
}

/// One dispatch: `counted[r]` (per plan resource) says how many counted T# the resource binds (an image: 0 or 1, a table: its counted entries).
/// `gfx`: the dispatch is on the graphics queue. Counts the dispatch, the dispatches with a counted T#, and for each form that reads a counted resource
/// the dispatches (once each) and the instructions.
pub fn tally_dispatch(t: &mut Tally, insts: &[rdna::Inst], plan: &rdna::analysis::Plan, counted: &[u64], gfx: bool) {
    t.add("dispatches", 1);
    let queue = if gfx { "gfx" } else { "acb" };
    t.add(format!("dispatches_on_{queue}"), 1);
    if counted.iter().all(|&n| n == 0) {
        // (What the feedback would do to a program that reads no counted T#: nothing is counted, the program carries it.)
        if insts.iter().any(|i| i.name().is_some_and(|n| lf::lod_form(n, Stage::Compute, false).handled())) {
            t.add("dispatches_uncounted_with_a_handled_form", 1);
        }
        return;
    }
    t.add("dispatches_with_a_counted_t_sharp", 1);
    t.add(format!("dispatches_with_a_counted_t_sharp_on_{queue}"), 1);
    t.add("counted_t_sharp_bound", counted.iter().sum());
    let mut forms: BTreeSet<String> = BTreeSet::new();
    let mut any_handled = false;
    let mut any_estimate = false;
    for i in insts {
        let Some(name) = i.name() else { continue };
        let Some(&(r, _)) = plan.inst_res.get(&i.pc) else { continue };
        if counted.get(r).copied().unwrap_or(0) == 0 {
            continue;
        }
        let Some(key) = form_key(name, i.mimg_dim() >= 6) else { continue };
        any_handled |= !key.starts_with("estimate:");
        any_estimate |= key.starts_with("estimate:");
        t.add(format!("form_instructions:{key}"), 1);
        forms.insert(key);
    }
    for key in &forms {
        t.add(format!("form_dispatches:{key}"), 1);
        t.add(format!("form_dispatches_on_{queue}:{key}"), 1);
    }
    if forms.is_empty() {
        t.add("form_dispatches:no_sampling_form_reads_it", 1);
    }
    // What the stored program with the feedback does with the dispatch: counts it exactly (every counted T# read by an exact form only), or counts it
    // with an estimate the census names.
    t.add(if any_handled && !any_estimate { "dispatches_fully_counted" } else if any_estimate { "dispatches_with_an_estimate_form" } else { "dispatches_counted_t_sharp_unread_by_a_form" }, 1);
}

struct Scan {
    stages: NativeStages,
    mem: Arc<VersionedBlocks>,
    tally: Tally,
    not_read: BTreeMap<String, u64>,
}

impl Scan {
    fn on_command(&mut self, c: &CommandCtx) {
        if !matches!(c.opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT) {
            self.tally.add("draws", 1);
            return;
        }
        let clean = clean_copy(c.regs);
        let versioned = self.mem.clone();
        let mem = versioned.mem(c.queue, c.submit);
        if stagedecode::compute_addr(&clean.0) == 0 {
            *self.not_read.entry("no_compute_program".into()).or_insert(0) += 1;
            return;
        }
        match self.stages.dispatch_stage(&clean.0, &mem) {
            Ok(d) => {
                let counted: Vec<u64> = d
                    .resources
                    .iter()
                    .map(|r| match r {
                        Resolved::Image(t) => u64::from(lod_counter(&t.raw).is_some()),
                        Resolved::ImageTable(entries) => entries.iter().flatten().filter(|t| lod_counter(&t.raw).is_some()).count() as u64,
                        _ => 0,
                    })
                    .collect();
                tally_dispatch(&mut self.tally, &d.code.insts, &d.plan, &counted, c.queue == crate::gpu::GFX);
            }
            Err(r) => {
                *self.not_read.entry(format!("prepare_failed:{}", refusal_text(r)).chars().take(120).collect()).or_insert(0) += 1;
            }
        }
    }
}

struct Hook(Arc<Mutex<Scan>>);

impl CommandHook for Hook {
    fn command(&mut self, c: &CommandCtx) {
        self.0.lock().on_command(c);
    }
}

fn scan_frame(dir: &Path, frame: usize) -> Result<String, String> {
    let save = Arc::new(Save::open(dir)?);
    if frame >= save.meta.frames {
        return Err(format!("frame {frame} is not in this save ({} frames)", save.meta.frames));
    }
    let host = Arc::new(FileHost::new(save.clone(), frame)?);
    let (blocks, bytes_mapped, problems) = map_frame(&save, frame)?;
    host.reset(frame)?;
    let records = save.records(frame).map_err(|e| format!("trace: {e}"))?;
    let mem = Arc::new(VersionedBlocks::of_frame(&save, frame, &records)?);
    let shared = Arc::new(Mutex::new(Scan { stages: NativeStages::with_device(false, DeviceFacts::default()), mem, tally: Tally::default(), not_read: BTreeMap::new() }));
    let mirror: Arc<dyn Host> = Arc::new(MirrorHost { inner: host.clone() });
    let h2 = host.clone();
    let seeds = save.regs(frame)?;
    // The census's walk (`census.rs` `walk`) with this hook on every reader.
    let book = Arc::new(LabelBook::default());
    let mut readers: Vec<Reader> = Vec::new();
    let put = move |a: u64, w: &[u32]| h2.put(a, w);
    for r in &records {
        let i = match readers.iter().position(|x| x.queue == r.queue) {
            Some(i) => i,
            None => {
                let name = if r.queue == crate::gpu::GFX { "gfx".to_string() } else { format!("acb{:#x}", r.queue) };
                let mut rd = Reader::new(&name, r.queue, r.queue != crate::gpu::GFX, mirror.clone(), book.clone());
                rd.regs.ctx.fill(UNSET);
                rd.regs.sh.fill(UNSET);
                rd.regs.uc.fill(UNSET);
                if let Some((_, seed)) = seeds.as_deref().unwrap_or(&[]).iter().find(|(q, _)| *q == r.queue) {
                    rd.seed(seed);
                }
                rd.hook = Some(Box::new(Hook(shared.clone())));
                readers.push(rd);
                readers.len() - 1
            }
        };
        match r.kind {
            trace::KIND_SUBMISSION_START => readers[i].counts.submits += 1,
            trace::KIND_INDIRECT_BUFFER | trace::KIND_SUBMISSION_BUFFER => {
                put(r.base, &r.words);
                if r.kind == trace::KIND_SUBMISSION_BUFFER {
                    readers[i].run(r.base, r.words.len() as u32);
                }
            }
            _ => {}
        }
    }
    drop(readers);
    let scan = Arc::try_unwrap(shared).map_err(|_| "scan still shared".to_string())?.into_inner();
    let mut out = String::new();
    let _ = writeln!(out, "meta\tblocks_mapped\t{blocks}");
    let _ = writeln!(out, "meta\tbytes_mapped\t{bytes_mapped}");
    let _ = writeln!(out, "meta\tmap_problems\t{}", problems.len());
    for (k, v) in &scan.tally.0 {
        let _ = writeln!(out, "tally\t{k}\t{v}");
    }
    for (k, v) in &scan.not_read {
        let _ = writeln!(out, "not_read\t{k}\t{v}");
    }
    Ok(out)
}

/// One real frame, only when `DS_LODSCAN_SAVE` names a save.
#[test]
#[ignore]
fn lodscan_run() {
    let save = std::env::var("DS_LODSCAN_SAVE").expect("DS_LODSCAN_SAVE");
    let frame: usize = std::env::var("DS_LODSCAN_FRAME").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let out = std::env::var("DS_LODSCAN_OUT").expect("DS_LODSCAN_OUT");
    let t = std::time::Instant::now();
    let text = scan_frame(Path::new(&save), frame).expect("scan");
    let tmp = format!("{out}.new");
    std::fs::write(&tmp, format!("{text}meta\tscan_seconds\t{:.1}\n", t.elapsed().as_secs_f64())).expect("write");
    std::fs::rename(&tmp, &out).expect("rename");
}

#[cfg(test)]
mod tests {
    use super::*;

    fn program(forms: &[&str]) -> Vec<rdna::Inst> {
        let mut words = Vec::new();
        for form in forms {
            let op = rdna::tables::MIMG.iter().find(|(_, x)| x.split('/').next() == Some(*form)).unwrap_or_else(|| panic!("{form} is no MIMG op")).0 as u32;
            words.extend([(0x3C << 26) | (op << 18) | (0xF << 8) | (1 << 3), 4 << 8 | 2 << 21]);
        }
        words.push(0xBF81_0000);
        rdna::decode_program(&words).unwrap()
    }

    #[test]
    fn the_tally_counts_each_form_that_reads_a_counted_image_once_for_each_dispatch() {
        let code = program(&["image_sample_l", "image_sample_l", "image_sample_lz", "image_sample", "image_load_mip"]);
        let plan = rdna::analysis::analyze(&code, 24, 0);
        assert!(plan.errors.is_empty(), "{:?}", plan.errors);
        let mut t = Tally::default();
        // Every instruction reads the same image resource (s[0:7]): counted on the graphics queue.
        tally_dispatch(&mut t, &code, &plan, &vec![1; plan.resources.len()], true);
        // The same program, not counted, on another queue.
        tally_dispatch(&mut t, &code, &plan, &vec![0; plan.resources.len()], false);
        let get = |k: &str| t.0.get(k).copied().unwrap_or(0);
        assert_eq!((get("dispatches"), get("dispatches_on_gfx"), get("dispatches_on_acb")), (2, 1, 1));
        assert_eq!((get("dispatches_with_a_counted_t_sharp"), get("dispatches_with_a_counted_t_sharp_on_gfx"), get("dispatches_with_a_counted_t_sharp_on_acb")), (1, 1, 0));
        assert_eq!((get("form_instructions:explicit_lod"), get("form_dispatches:explicit_lod")), (2, 1));
        assert_eq!((get("form_instructions:explicit_lod_zero"), get("form_dispatches:explicit_lod_zero")), (1, 1));
        assert_eq!(get("form_dispatches:estimate:lod_stats_estimate:implicit_outside_pixel"), 1);
        assert_eq!(get("form_dispatches:estimate:lod_stats_estimate:load"), 1);
        assert_eq!(get("dispatches_with_an_estimate_form"), 1);
        assert_eq!(get("dispatches_uncounted_with_a_handled_form"), 1);
    }
}
