//! `dsport --native-replay <save> --frame i --store-input <folder>`: the native store's capture input, made from a
//! saved frame (lane F1, test tool).
//!
//! The frame's blocks are mapped into this process as the census does, and the native reader walks every queue
//! seeded from `regs-<i>.bin` (the exact registers at the frame's start). At each draw the stages the registers
//! bind are decoded by the native stage decode (`stagedecode::NativeStages`, the one the replay and the store's key specs
//! use, over the frame's mapped blocks), each stage's shader object is found next to its code
//! (as the game lays it out), and `store::fromsave` writes the pair's record. The folder is a capture input for
//! `dsport --native-objects prepare <folder> <store>`. A draw whose pair cannot be recorded is named, with the
//! reason, in `store-input-<i>.txt` (one row per draw, then one per pair); nothing else is written.
//!
//! An indirect draw (DRAW_INDIRECT, DRAW_INDEX_INDIRECT and their multi forms) has the command processor write its
//! start instance into the user SGPR its vertex shader object's header names (`census::header_instance_slot`). Its
//! vertex stage is prepared in the base-instance form (`NativeStages::vertex_stage` with the slot: that SGPR is `gl_BaseInstance`),
//! and the pair is a record of its own with that slot (`slot N` on its draw and pair rows). A direct draw is always
//! the plain form. An indirect draw whose header cannot be read, or whose two readings of the slot differ, is refused
//! by name (`instance_slot_*`); one whose vertex stage resolves anything on the CPU from the start-instance word is
//! refused `instance_word_on_cpu` (the old core reads such a draw's arguments on the CPU).

use super::issue::arena::{cpu_page_of, save_hole_besides_of, save_hole_of};
use super::savefmt::{CPUV_PAGE, CpuVer};
use super::compute::GuestRange;

/// The save hole kind whose pages the save holds versions of (`guest.rs`).
const REWROTE_KIND: &str = "cpu_rewrote_between_reads";
use super::census::{CleanRegs, MirrorHost, STAGE_MEM, clean_copy, header_instance_slot, locate_header, map_frame};
use super::draw::{StageIo, inert};
use super::stagedecode::{self, NativeStage, NativeStages, Refuse};
use super::effects::{Host, LabelBook};
use super::file_host::{FileHost, Save};
use super::reader::{CommandCtx, CommandHook, Reader};
use super::trace;
use crate::gpu::native_pass::direct::capture as a7_capture;
use crate::gpu::native_pass::direct::store::compute::{ComputeCapture, ComputeRegs, ComputeShape, resource_specs};
use crate::gpu::native_pass::direct::store::lax::{self, forms as lax_forms};
use crate::gpu::native_pass::direct::store::fromsave::{HeaderlessProof, Made, SavedCompute, SavedInput, Stage};
use crate::hle::libs::agc_cmd::op;
use parking_lot::Mutex;
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

/// Where a stage's shader object is, by the address of its code (None: no header next to the code).
type Headers = HashMap<u64, Option<(u64, u8)>>;

struct Row {
    queue: String,
    index: u64,
    at: u64,
    es: u64,
    ps: u64,
    es_header: Option<u64>,
    ps_header: Option<u64>,
    prim: u32,
    /// The form the vertex stage was prepared in (an indirect draw's start-instance slot), when it was decided.
    slot: Option<u8>,
    outcome: Result<Made, String>,
}

/// One dispatch: its program, and the shape it gave (or why it gave none).
struct DispatchRow {
    queue: String,
    index: u64,
    at: u64,
    addr: u64,
    code_hash: Option<u64>,
    header: Option<u64>,
    wave64: bool,
    /// The registers the dispatch ran with, against the shader object's header (None: no header).
    regs: &'static str,
    /// No header next to the code: (rsrc2, thread counts) the dispatch ran with.
    from_regs: Option<(u32, [u32; 3])>,
    /// `--lax-input`: the forms of this dispatch's program the strict capture refuses and the lax one takes one stated way
    /// (`lax_forms`); none for a program the strict capture takes.
    lax: Vec<&'static str>,
    outcome: Result<u64, String>,
    /// The dyn_buffers form of the shape (the program reads its buffers by device address), made for every program that has a
    /// buffer: a dispatch whose V# a shader of the frame wrote can only use it (`resolve.rs`).
    variant: Option<u64>,
}

#[derive(Default)]
struct State {
    /// The frame's save holes (kind, address): what a descriptor chain the old preparation could not read is named by.
    holes: Vec<(String, u64)>,
    /// `--lax-input` (test side only): record, besides what the strict capture does, the dispatches it refuses for a form
    /// a lax store takes one stated way (`lax_forms`), and only those; no draw is recorded.
    lax: bool,
    /// The lax forms of each recorded shape, by shape id (`lax-forms.txt`).
    lax_shapes: BTreeMap<u64, Vec<&'static str>>,
    input: SavedInput,
    rows: Vec<Row>,
    headers: Headers,
    compute: SavedCompute,
    dispatches: Vec<DispatchRow>,
    /// A draw's pair in the other vertex form that the capture could not make: (queue, index, packet address, why).
    variants: Vec<(String, u64, u64, String)>,
    /// The native stage decode (no device), over the frame's mapped blocks (`STAGE_MEM`).
    stages: NativeStages,
}

impl State {
    /// A refusal of the stage decode, named: the draw's refusal name and the branch, and, where it is about a descriptor word
    /// (`Refuse::addr`), what the save says of it: the kind of save hole there (the memory holds no bytes the save proves: a
    /// GPU-written table, a surface), or `unmapped` (no hole is named and no block maps it: a pointer the frame-start memory holds
    /// as null or stale, a table a command of the frame fills).
    fn named(&self, r: Refuse) -> String {
        let text = format!("{}:{}", r.name, r.detail);
        match r.addr {
            Some(addr) => {
                let cause = save_hole_of(&self.holes, GuestRange { base: addr, len: 4 }).map_or("unmapped".to_string(), |kind| format!("save_hole_{kind}"));
                format!("{text} @{cause}")
            }
            None => text,
        }
    }

    /// The shader object next to `code`, registered as the game's own registration did (its size is known).
    fn header(&mut self, code: u64) -> Option<(u64, u8)> {
        *self.headers.entry(code).or_insert_with(|| locate_header(code).map(|(h, kind, _)| (h, kind)))
    }

    /// One dispatch: the program's registration read next to its code, its code and the resource facts of the
    /// dispatch's descriptors (the native stage decode), as a shape for `store::compute` to lower.
    fn on_dispatch(&mut self, queue: &str, index: u64, c: &CommandCtx) {
        let p = |i: usize| c.payload.get(i).copied().unwrap_or(0);
        let initiator = if c.opcode == op::DISPATCH_DIRECT { p(3) } else if c.payload.len() >= 3 { p(2) } else { p(1) };
        let wave64 = initiator & (1 << 15) == 0;
        let clean: CleanRegs = clean_copy(c.regs);
        let addr = (((clean.sh(0x20C) as u64) | ((clean.sh(0x20D) as u64 & 0xFF) << 32)) << 8) as u64;
        let (rsrc1, rsrc2, threads) = (clean.sh(0x212), clean.sh(0x213), [clean.sh(0x207), clean.sh(0x208), clean.sh(0x209)]);
        let mut row = DispatchRow { queue: queue.to_string(), index, at: c.at, addr, code_hash: None, header: None, wave64, regs: "-", from_regs: None, lax: Vec::new(), outcome: Err(String::new()), variant: None };
        let lax_run = self.lax;
        row.outcome = (|| -> Result<u64, String> {
            if addr == 0 {
                return Err("cs_pgm_unset".into());
            }
            let found = self.header(addr);
            row.header = found.map(|(h, _)| h);
            if found.is_some_and(|(_, kind)| kind != 0) {
                return Err("cs_header_kind".into());
            }
            // The program and the descriptors of the dispatch's plan, decoded natively (`NativeStages::dispatch_stage`): the program
            // through the registration and the mapped blocks, the descriptors through `Guest`. The spec of the shape is the store's own.
            let stage = self.stages.dispatch_stage(&clean.0, &STAGE_MEM).map_err(|e| format!("stage_cs: {}", self.named(e)))?;
            row.code_hash = Some(stage.code.hash);
            let words = stage.code.words.clone();
            let capture = match found {
                Some((h, _)) => {
                    let size = crate::hle::libs::agc::shader_code_size(addr).ok_or("registered_size_unknown")?;
                    let capture = a7_capture::saved_compute(addr, h, size).map_err(|e| e.to_string())?;
                    // The registered words and the words the dispatch's program reads are one program.
                    if capture.code != words || capture.code_hash != stage.code.hash {
                        return Err("compute_code_differs".into());
                    }
                    let header = ComputeRegs::read(&capture.header).map_err(|e| e.to_string())?;
                    row.regs = match (header.rsrc2 == rsrc2, header.num_thread == threads) {
                        (true, true) => "header",
                        (false, true) => "rsrc2_differs",
                        (true, false) => "threads_differ",
                        (false, false) => "rsrc2_and_threads_differ",
                    };
                    capture
                }
                None => {
                    row.from_regs = Some((rsrc2, threads));
                    row.regs = "no_header";
                    ComputeCapture::from_dispatch_registers(&words, rsrc1, rsrc2, threads).map_err(|e| e.to_string())?
                }
            };
            if capture.code_hash != stage.code.hash {
                return Err("compute_hash_differs".into());
            }
            // The resource facts are the store's own rule over the descriptors the dispatch resolved (the same
            // functions the dispatch consumer checks them by), not the old core's prepared spec.
            let resources = resource_specs(&capture, &stage.resources).map_err(|e| e.to_string())?;
            if lax_run {
                // A cross-lane form the store's check refuses (`lanes::scan`) is taken as the translator emits it, and named.
                let threads = u64::from(threads[0] & 0xFFFF) * u64::from(threads[1] & 0xFFFF) * u64::from(threads[2] & 0xFFFF);
                let lds = u64::from(ComputeRegs::read(&capture.header).map_err(|e| e.to_string())?.lds_dwords()) * 4;
                if lax::unproven_cross_lane(&stage.code.insts, wave64, threads, lds).is_some() {
                    row.lax.push(lax_forms::CROSS_LANE);
                }
                if row.lax.is_empty() {
                    return Err("not_lax".into());
                }
            }
            let shape = ComputeShape { capture, wave64, resources, addresses: false };
            // The program with every buffer read by address: the store builder lowers it only in a bindless store, and names the
            // refusal when it cannot. (Not in a lax run: its programs are the test-only stand-ins.)
            if !lax_run && shape.resources.iter().any(|r| matches!(r, rdna::translate::ResSpec::Buffer { .. })) {
                row.variant = Some(self.compute.add(ComputeShape { addresses: true, ..shape.clone() }));
            }
            let id = self.compute.add(shape);
            if lax_run {
                self.lax_shapes.insert(id, row.lax.clone());
            }
            Ok(id)
        })();
        self.dispatches.push(row);
    }

    /// A program with no header is built from the registers its dispatches ran with, only if they all ran with
    /// the same ones. Where they differ, every dispatch of the program is refused by name and its shapes are
    /// not written.
    fn settle_headerless(&mut self) {
        let mut seen: BTreeMap<u64, Vec<(u32, [u32; 3])>> = BTreeMap::new();
        for r in &self.dispatches {
            if let Some(regs) = r.from_regs {
                let v = seen.entry(r.addr).or_default();
                if !v.contains(&regs) {
                    v.push(regs);
                }
            }
        }
        for r in &mut self.dispatches {
            if r.from_regs.is_some() && seen[&r.addr].len() > 1 {
                if let Ok(id) = r.outcome {
                    self.compute.remove(id);
                    self.lax_shapes.remove(&id);
                }
                if let Some(id) = r.variant.take() {
                    self.compute.remove(id);
                }
                r.outcome = Err("eboot_regs_vary".into());
            }
        }
    }

    /// The pair (`vs`, `ps`) in the vertex form `slot`. The stages are the native decode's one form (`NativeStages`): buffers and
    /// globals are read by device address (`Spec::addresses`) in every stage that has one, so the dyn_buffers form of a pair a
    /// shader of the frame wrote a V# of is the pair itself.
    #[allow(clippy::too_many_arguments)]
    fn add_pair(&mut self, c: &CommandCtx, prim: u32, vs: &NativeStage, ps: Option<&NativeStage>, eh: Option<u64>, ph: Option<u64>, slot: Option<u8>) -> Result<Made, String> {
        let vs_stage = Stage { prepared: vs, header: eh };
        let ps_stage = ps.map(|prepared| Stage { prepared, header: ph });
        let ctx = |index: u32| c.regs.ctx.get(index as usize).copied().unwrap_or(0);
        // A stage with no shader object is recorded with what this draw's registers prove of its exports, as the live key records it.
        let proof = HeaderlessProof::of(c.regs, &vs_stage, ps_stage.is_some());
        // A placed object's header is its record from the executable's file (`Book::place`), the record the live key and the whole-game
        // set read; an object beside the code is read from the frame's memory.
        let stages = &self.stages;
        let records = |h: u64, program_lo: u32| stages.placed_record(h, program_lo).or_else(|| a7_capture::saved_header(h, program_lo));
        self.input.add_proven_with(c.at, prim, vs_stage, ps_stage, &ctx, slot, proof, &records).map_err(str::to_string)
    }

    fn on_draw(&mut self, queue: &str, index: u64, c: &CommandCtx) {
        if self.lax {
            return;
        }
        let clean: CleanRegs = clean_copy(c.regs);
        let prim = c.regs.uc.get(0x242).copied().unwrap_or(0);
        let (es, ps) = (stagedecode::vertex_addr(&clean.0), stagedecode::pixel_addr(&clean.0));
        let (mut es_header, mut ps_header) = (None, None);
        let mut slot = None;
        let indirect = matches!(c.opcode, op::DRAW_INDIRECT | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI);
        let outcome = (|| -> Result<Made, String> {
            if es == 0 {
                return Err("no_vertex_stage".into());
            }
            let eh = self.header(es);
            // A shader object of another stage kind next to the code would be a different program.
            if eh.is_some_and(|(_, kind)| kind != 2) {
                es_header = eh.map(|(h, _)| h);
                return Err("es_header_kind".into());
            }
            // No object beside the code (the executable's built-in programs): the object the game's own data places for that code, in the one
            // form the whole-game set builds it in, as the live key takes it (`NativeStages::placed_vertex_object`). A placement that does
            // not hold for this code is the draw's refusal by name, never the headerless record.
            let placed_es = match eh {
                None => self.stages.placed_vertex_object(&STAGE_MEM, es).map_err(|why| format!("placed_es: {why}"))?,
                Some(_) => None,
            };
            let eh = eh.or(placed_es.map(|(h, _)| h));
            es_header = eh.map(|(h, _)| h);
            if let Some((_, form)) = placed_es {
                slot = form;
            } else if indirect {
                slot = indirect_slot(es, eh.map(|(h, _)| h))?;
            } else {
                // The one form: a direct draw's vertex stage is the base-instance form too, with the slot its header names (the
                // draw asks for the same: `draw::instance_slot_for`).
                slot = eh.and_then(|(h, _)| header_instance_slot(h).ok()).flatten();
            }
            let vs: NativeStage = self.stages.vertex_stage(&clean.0, &STAGE_MEM, slot).map_err(|e| format!("stage_es: {}", self.named(e)))?;
            if let Some(slot) = slot {
                if vs.uses_user_word(u16::from(slot)) {
                    return Err("instance_word_on_cpu".into());
                }
            }
            let (ps_prepared, ph) = if ps == 0 {
                (None, None)
            } else {
                let ph = self.header(ps);
                ps_header = ph.map(|(h, _)| h);
                if ph.is_some_and(|(_, kind)| kind != 1) {
                    return Err("ps_header_kind".into());
                }
                let ph = match ph {
                    None => self.stages.placed_pixel_object(&STAGE_MEM, ps).map_err(|why| format!("placed_ps: {why}"))?,
                    found => found,
                };
                ps_header = ph.map(|(h, _)| h);
                (self.stages.pixel_stage(&clean.0, &STAGE_MEM).map_err(|e| format!("stage_ps: {}", self.named(e)))?, ph)
            };
            // A draw that writes nothing the native frame holds (HTILE decompress, resummarize) gets no record, as the
            // replay draws nothing for it.
            let stages: Vec<StageIo> = [&vs].into_iter().chain(ps_prepared.as_ref()).map(NativeStage::io).collect();
            if inert(c.regs, &stages.iter().collect::<Vec<_>>()) {
                return Err("inert_draw".into());
            }
            let made = self.add_pair(c, prim, &vs, ps_prepared.as_ref(), eh.map(|(h, _)| h), ph.map(|(h, _)| h), slot)?;
            // The pair in the other vertex form too: a draw whose descriptors a shader of the frame wrote is looked up in its own
            // form (an indirect draw in the base-instance form of the slot its vertex stage's header names, a direct one in the
            // plain form), and the frames of a save may draw this pair only the other way. A direct draw has the base-instance
            // form when the header names a slot; an indirect draw always has the plain one. A form the capture cannot make is
            // named in the variant rows, never guessed.
            let other = (|| -> Result<(), String> {
                // A placed object that names no slot has the plain form only (its header is not beside the code to be read again).
                if placed_es.is_some() && slot.is_none() {
                    return Ok(());
                }
                let other_slot = if slot.is_some() { None } else { indirect_slot(es, eh.map(|(h, _)| h))? };
                if slot.is_none() && other_slot.is_none() {
                    return Ok(());
                }
                let vs2: NativeStage = self.stages.vertex_stage(&clean.0, &STAGE_MEM, other_slot).map_err(|e| format!("stage_es: {}", self.named(e)))?;
                if let Some(s) = other_slot {
                    if vs2.uses_user_word(u16::from(s)) {
                        return Err("instance_word_on_cpu".into());
                    }
                }
                self.add_pair(c, prim, &vs2, ps_prepared.as_ref(), eh.map(|(h, _)| h), ph.map(|(h, _)| h), other_slot).map(|_| ())
            })();
            if let Err(why) = other {
                self.variants.push((queue.to_string(), index, c.at, format!("other_form:{why}")));
            }
            Ok(made)
        })();
        self.rows.push(Row { queue: queue.to_string(), index, at: c.at, es, ps, es_header, ps_header, prim, slot, outcome });
    }
}

/// The start-instance slot of an indirect draw's vertex stage at `es` (shader object header `header`): the header's
/// own words, and the old core's registration of the same shader object must agree. No header, an unreadable one, or
/// two readings that differ is a refusal by name; "none" is only an answer both give.
fn indirect_slot(es: u64, header: Option<u64>) -> Result<Option<u8>, String> {
    let header = header.ok_or("instance_slot_unread")?;
    let slot = header_instance_slot(header).map_err(|why| format!("instance_slot_{why}"))?;
    let registered = crate::hle::libs::agc::instance_offset_slot(es).map(|slot| slot as u8);
    if registered != slot {
        return Err("instance_slot_decode_differs".into());
    }
    Ok(slot)
}

struct Hook {
    shared: Arc<Mutex<State>>,
    queue: String,
    index: u64,
}

impl CommandHook for Hook {
    fn command(&mut self, c: &CommandCtx) {
        if matches!(c.opcode, op::DRAW_INDEX_2 | op::DRAW_INDEX_OFFSET_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_MULTI_AUTO
            | op::DRAW_INDIRECT | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI)
        {
            let shared = self.shared.clone();
            shared.lock().on_draw(&self.queue, self.index, c);
        } else if matches!(c.opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT) {
            let shared = self.shared.clone();
            shared.lock().on_dispatch(&self.queue, self.index, c);
        }
        self.index += 1;
    }
}

fn slot_text(slot: Option<u8>) -> String {
    slot.map_or("none".to_string(), |slot| slot.to_string())
}

fn queue_name(id: u32) -> String {
    if id == crate::gpu::GFX { "gfx".to_string() } else { format!("acb{id:#x}") }
}

/// The pages the CPU rewrote during the frame, as the version each submission sees (`cpuv-<i>.bin`). The frame-start
/// bytes the capture maps are one version of such a page; a descriptor table the game rewrites between submissions is read
/// by each dispatch as the version its submission saw, as the replay's `guest.rs` reads it. Only a page whose one save
/// hole is `cpu_rewrote_between_reads` is swapped (the replay's own gate); a submission no version covers sees the frame-start
/// bytes again, and the replay names such a page as a hole as before.
struct PageSwap<'a> {
    vers: &'a [CpuVer],
    /// The swappable pages: (page, the version in place (its index in `vers`; None: the frame-start bytes), the frame-start bytes once read).
    pages: Vec<(u64, Option<u32>, Option<Vec<u8>>)>,
}

impl<'a> PageSwap<'a> {
    fn new(vers: &'a [CpuVer], holes: &[(String, u64)]) -> PageSwap<'a> {
        let mut pages: Vec<u64> = vers.iter().map(|v| v.page).collect();
        pages.dedup();
        let pages = pages.into_iter().filter(|&page| {
            let r = GuestRange { base: page, len: CPUV_PAGE as u64 };
            save_hole_of(holes, r).is_some() && save_hole_besides_of(holes, r, REWROTE_KIND).is_none()
        }).map(|page| (page, None, None)).collect();
        PageSwap { vers, pages }
    }

    /// Submission `k` starts: every swappable page takes the version it sees. `read` gives the page's bytes now,
    /// `write` replaces them.
    fn start(&mut self, k: u32, read: &dyn Fn(u64, &mut [u8]), write: &mut dyn FnMut(u64, &[u8])) {
        for (page, in_place, original) in &mut self.pages {
            let want = cpu_page_of(self.vers, k, *page);
            if want.map(|(i, _)| i) == *in_place {
                continue;
            }
            match want {
                Some((_, bytes)) => {
                    if original.is_none() {
                        let mut b = vec![0u8; CPUV_PAGE];
                        read(*page, &mut b);
                        *original = Some(b);
                    }
                    write(*page, bytes);
                }
                None => write(*page, original.as_deref().unwrap_or(&[])),
            }
            *in_place = want.map(|(i, _)| i);
        }
    }
}

/// The census's walk, started from the frame's saved registers.
fn walk(records: &[trace::Record], host: Arc<dyn Host>, put: &dyn Fn(u64, &[u32]), seeds: &[(u32, super::savefmt::RegSeed)], shared: &Arc<Mutex<State>>, on_start: &mut dyn FnMut(u32)) {
    let book = Arc::new(LabelBook::default());
    let mut readers: Vec<Reader> = Vec::new();
    let mut starts = 0u32;
    for r in records {
        let i = match readers.iter().position(|x| x.queue == r.queue) {
            Some(i) => i,
            None => {
                let name = queue_name(r.queue);
                let mut rd = Reader::new(&name, r.queue, r.queue != crate::gpu::GFX, host.clone(), book.clone());
                if let Some((_, seed)) = seeds.iter().find(|(q, _)| *q == r.queue) {
                    rd.seed(seed);
                }
                rd.hook = Some(Box::new(Hook { shared: shared.clone(), queue: name, index: 0 }));
                readers.push(rd);
                readers.len() - 1
            }
        };
        match r.kind {
            trace::KIND_SUBMISSION_START => {
                readers[i].counts.submits += 1;
                // The numbering of `issue::arena::submission_map`: every START record of the trace, in file order.
                on_start(starts);
                starts += 1;
            }
            trace::KIND_INDIRECT_BUFFER | trace::KIND_SUBMISSION_BUFFER => {
                put(r.base, &r.words);
                if r.kind == trace::KIND_SUBMISSION_BUFFER {
                    readers[i].run(r.base, r.words.len() as u32);
                }
            }
            _ => {}
        }
    }
}

/// One row per dispatch, then one per program: what each dispatch gave (a shape id) or why it gave none.
fn dispatch_text(state: &State, text: &mut String) {
    let hdr = |h: Option<u64>| h.map_or("none".to_string(), |h| format!("{h:#x}"));
    for r in &state.dispatches {
        let code = r.code_hash.map_or("-".to_string(), |h| format!("{h:016x}"));
        match &r.outcome {
            Ok(id) => { let _ = writeln!(text, "dispatch {}#{} at {:#x} cs {:#x} code {code} header {} wave64 {} regs {} shape {id:016x}", r.queue, r.index, r.at, r.addr, hdr(r.header), u8::from(r.wave64), r.regs); }
            Err(why) => { let _ = writeln!(text, "dispatch {}#{} at {:#x} cs {:#x} code {code} header {} wave64 {} regs {} refused {why}", r.queue, r.index, r.at, r.addr, hdr(r.header), u8::from(r.wave64), r.regs); }
        }
    }
    let refused = state.dispatches.iter().filter(|r| r.outcome.is_err()).count();
    let mut programs: BTreeMap<u64, (usize, usize)> = BTreeMap::new();
    for r in &state.dispatches {
        let e = programs.entry(r.addr).or_default();
        e.0 += 1;
        e.1 += usize::from(r.header.is_none());
    }
    let _ = writeln!(text, "dispatches {} captured {} refused {refused} programs {} shapes {}", state.dispatches.len(), state.dispatches.len() - refused, programs.len(), state.compute.len());
}

/// The rows of `dispatch-refusals.txt` (`savedstore::DISPATCH_REFUSALS`): `<packet address> <refusal name>` for each
/// dispatch the input made no shape for, so the replay names a store miss by what it needs instead of `store_miss`.
/// A name is one word (white space becomes `_`). The replay asks for it only when the store has no program for a
/// dispatch it walked.
fn refusal_rows(state: &State) -> String {
    let mut text = String::new();
    for r in &state.dispatches {
        if let Err(why) = &r.outcome {
            let name: String = why.split_whitespace().collect::<Vec<_>>().join("_");
            if !name.is_empty() {
                let _ = writeln!(text, "{:#x} {name}", r.at);
            }
        }
    }
    text
}

/// Makes the capture input of frame `frame` in `dir`. Returns the text of `store-input-<frame>.txt`.
pub fn run(save: &Arc<Save>, host: &Arc<FileHost>, frame: usize, dir: &Path, lax: bool) -> Result<String, String> {
    // The input is for the store the replay reads: every record of it is of the fixed layout (a bindless store), so a stage is decoded
    // in the form that layout gives it (`stagedecode::store_ring`).
    crate::gpu::native_pass::direct::store::tool::set_bindless_records(true);
    let seeds = save.regs(frame)?.ok_or("the save holds no registers for this frame (NFSAVE1): a store input needs regs-<i>.bin")?;
    let (blocks, bytes, problems) = map_frame(save, frame)?;
    let mut state = State { holes: save.meta.holes[frame].clone(), lax, ..State::default() };
    state.stages.capture_empty_image_tables();
    let shared = Arc::new(Mutex::new(state));
    let records = save.records(frame).map_err(|e| format!("trace: {e}"))?;
    host.reset(frame)?;
    let mirror = Arc::new(MirrorHost { inner: host.clone() });
    let h2 = host.clone();
    let vers = save.cpu_versions(frame)?;
    let mut swap = PageSwap::new(vers.as_deref().unwrap_or(&[]), &save.meta.holes[frame]);
    let (hr, hw, mw) = (host.clone(), host.clone(), mirror.clone());
    let mut on_start = |k: u32| {
        swap.start(k, &|a, out| hr.read_bytes(a, out), &mut |a, bytes| {
            let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            hw.put(a, &words);
            mw.mirror(a, bytes);
        });
    };
    let mirror: Arc<dyn Host> = mirror;
    walk(&records, mirror, &move |a, w| h2.put(a, w), &seeds, &shared, &mut on_start);
    let state = Arc::try_unwrap(shared).map_err(|_| "store input still shared".to_string())?.into_inner();
    let mut text = format!("# store input frame {frame}: {blocks} blocks, {:.1} MiB mapped from the save; registers seeded from regs-{frame}.bin\n", bytes as f64 / 1048576.0);
    for p in &problems {
        let _ = writeln!(text, "map_problem {p}");
    }
    // The executable's placed objects the headerless stages were recorded with: none, by name, when this process has no game image.
    let (placed, unread) = state.stages.placed_objects_state();
    let _ = writeln!(text, "placed_objects {placed} unread {}", unread.unwrap_or("-"));
    let mut pairs: BTreeMap<u64, (Made, Vec<u64>, u64, u64)> = BTreeMap::new();
    for r in &state.rows {
        let hdr = |h: Option<u64>| h.map_or("none".to_string(), |h| format!("{h:#x}"));
        match &r.outcome {
            Ok(m) => {
                let _ = writeln!(text, "draw {}#{} at {:#x} prim {:#x} es {:#x} header {} ps {:#x} header {} slot {} pair {:016x}",
                    r.queue, r.index, r.at, r.prim & 0x3F, r.es, hdr(r.es_header), r.ps, hdr(r.ps_header), slot_text(m.instance_slot), m.id);
                let e = pairs.entry(m.id).or_insert_with(|| (m.clone(), Vec::new(), r.es, r.ps));
                e.1.push(r.index);
            }
            Err(why) => {
                let _ = writeln!(text, "draw {}#{} at {:#x} prim {:#x} es {:#x} header {} ps {:#x} header {} slot {} refused {why}",
                    r.queue, r.index, r.at, r.prim & 0x3F, r.es, hdr(r.es_header), r.ps, hdr(r.ps_header), slot_text(r.slot));
            }
        }
    }
    let refused = state.rows.iter().filter(|r| r.outcome.is_err()).count();
    let _ = writeln!(text, "draws {} recorded {} refused {refused} pairs {}", state.rows.len(), state.rows.len() - refused, pairs.len());
    for (queue, index, at, why) in &state.variants {
        let _ = writeln!(text, "other_form {queue}#{index} at {at:#x} refused {why}");
    }
    for (id, (m, draws, es, ps)) in &pairs {
        let _ = writeln!(text, "pair {id:016x} draws {} es {es:#x} (code {:016x}, header {}) ps {} (code {}, header {}) push {} slot {} mode vs={} ps={} canonical {} controls_from_registers {} spec_differs {} built_id {}",
            draws.len(), m.vs_code_hash, if m.vs_header { "read" } else { "absent" },
            if *ps == 0 { "none".to_string() } else { format!("{ps:#x}") },
            m.ps_code_hash.map_or("-".to_string(), |h| format!("{h:016x}")), if m.ps_header { "read" } else { "absent" }, m.push, slot_text(m.instance_slot),
            m.vs_mode.unwrap_or("ok"), m.ps_mode.unwrap_or("ok"), m.canonical.as_deref().unwrap_or("ok"), m.controls_from_registers,
            if m.spec_differs.is_empty() { "none".to_string() } else { m.spec_differs.join(",") },
            m.built_id.map_or("-".to_string(), |id| format!("{id:016x}")));
    }
    let mut state = state;
    state.settle_headerless();
    dispatch_text(&state, &mut text);
    if state.input.pair_count() > 0 {
        state.input.write(dir)?;
        let _ = writeln!(text, "wrote {} pairs to {}", state.input.pair_count(), dir.display());
    } else {
        let _ = writeln!(text, "no pair recorded; nothing written to {}", dir.display());
    }
    // A lax capture holds only the shapes of the forms the lax store takes: the strict input's refusal names are not its own.
    let refusals = if state.lax { String::new() } else { refusal_rows(&state) };
    if !refusals.is_empty() {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        std::fs::write(dir.join(super::savedstore::DISPATCH_REFUSALS), &refusals).map_err(|e| format!("{}: {e}", dir.display()))?;
        let _ = writeln!(text, "wrote the refusals of {} dispatches to {}", refusals.lines().count(), dir.join(super::savedstore::DISPATCH_REFUSALS).display());
    }
    if state.compute.len() > 0 {
        state.compute.write(dir)?;
        let _ = writeln!(text, "wrote {} compute shapes to {}", state.compute.len(), dir.join("compute").display());
    }
    if state.lax {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        std::fs::write(dir.join(lax::INPUT_FILE), lax::render_input(&state.lax_shapes)).map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut by_form: BTreeMap<&str, usize> = BTreeMap::new();
        for forms in state.lax_shapes.values() {
            for f in forms {
                *by_form.entry(f).or_default() += 1;
            }
        }
        let _ = writeln!(text, "lax capture: {} shapes in {} ({})", state.lax_shapes.len(), dir.display(), by_form.iter().map(|(f, n)| format!("{f} {n}")).collect::<Vec<_>>().join(", "));
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    const END: u32 = 0xbf81_0000;

    fn headerless(state: &mut State, addr: u64, rsrc2: u32, code: &[u32]) {
        let capture = ComputeCapture::from_dispatch_registers(code, 0x402c_0000, rsrc2, [64, 1, 1]).unwrap();
        let id = state.compute.add(ComputeShape { capture, wave64: true, resources: Vec::new(), addresses: false });
        state.dispatches.push(DispatchRow {
            queue: "gfx".into(), index: state.dispatches.len() as u64, at: 0, addr, code_hash: None, header: None, wave64: true,
            regs: "no_header", from_regs: Some((rsrc2, [64, 1, 1])), lax: Vec::new(), outcome: Ok(id), variant: None,
        });
    }

    #[test]
    fn the_refused_dispatches_are_written_by_packet_address_and_read_back_by_the_replay() {
        let mut state = State::default();
        headerless(&mut state, 0x8000, 0x90, &[END]);
        for (at, why) in [(0x11e0_0007_9cu64, "cross_lane_unproven:readfirstlane@exec_not_full"), (0x11e0_0010_78, "compute_image_table"), (0x11e0_0010_78, "stage_cs: a b")] {
            state.dispatches.push(DispatchRow {
                queue: "gfx".into(), index: 1, at, addr: 0x9000, code_hash: None, header: None, wave64: true, regs: "-",
                from_regs: None, lax: Vec::new(), outcome: Err(why.to_string()), variant: None,
            });
        }
        let text = refusal_rows(&state);
        assert_eq!(text, "0x11e000079c cross_lane_unproven:readfirstlane@exec_not_full
0x11e0001078 compute_image_table
0x11e0001078 stage_cs:_a_b
");
        let dir = std::env::temp_dir().join(format!("ds-refusals-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(super::super::savedstore::DISPATCH_REFUSALS), &text).unwrap();
        let read = super::super::savedstore::read_refusals_for_test(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        // The packet two refusals name differently is left out; the other keeps its name.
        assert_eq!(read.into_iter().collect::<Vec<_>>(), vec![(0x11e0_0007_9c, "cross_lane_unproven:readfirstlane@exec_not_full")]);
    }

    #[test]
    fn a_program_without_a_header_is_built_only_if_all_its_dispatches_ran_with_the_same_registers() {
        let mut state = State::default();
        // One program, two dispatches, the same registers: one shape.
        headerless(&mut state, 0x8000, 0x90, &[END]);
        headerless(&mut state, 0x8000, 0x90, &[END]);
        // Another program whose dispatches disagree on RSRC2: refused by name, its shapes not written.
        headerless(&mut state, 0x9000, 0x90, &[0xbf80_0000, END]);
        headerless(&mut state, 0x9000, 0x92, &[0xbf80_0000, END]);
        assert_eq!(state.compute.len(), 3);
        state.settle_headerless();
        let outcomes: Vec<_> = state.dispatches.iter().map(|r| r.outcome.is_ok()).collect();
        assert_eq!(outcomes, [true, true, false, false]);
        assert_eq!(state.dispatches[2].outcome, Err("eboot_regs_vary".to_string()));
        assert_eq!(state.compute.len(), 1);
    }

    fn ver(page: u64, first: u32, last: u32, fill: u8) -> CpuVer {
        CpuVer { page, first_sub: first, last_sub: last, bytes: vec![fill; CPUV_PAGE] }
    }

    #[test]
    fn a_rewritten_table_page_is_the_version_each_submission_sees_and_only_for_the_rewrite_hole() {
        const P: u64 = 0x14f0_0080_00;
        const Q: u64 = 0x14f0_0090_00;
        const R: u64 = 0x14f0_00a0_00;
        let vers = vec![ver(P, 0, 0, 0x11), ver(P, 1, 2, 0x22), ver(Q, 0, 3, 0x33), ver(R, 1, 1, 0x44)];
        let holes = vec![
            (REWROTE_KIND.to_string(), P),
            (REWROTE_KIND.to_string(), Q),
            ("gpu_image_contents".to_string(), Q),
            (REWROTE_KIND.to_string(), R),
        ];
        let mut swap = PageSwap::new(&vers, &holes);
        // Q has another hole: not swapped. P and R are.
        assert_eq!(swap.pages.iter().map(|p| p.0).collect::<Vec<_>>(), vec![P, R]);
        let mem = std::cell::RefCell::new(HashMap::from([(P, vec![0xaau8; CPUV_PAGE]), (R, vec![0xbbu8; CPUV_PAGE])]));
        let mut step = |k: u32| {
            swap.start(k, &|a, out| out.copy_from_slice(&mem.borrow()[&a]), &mut |a, b| {
                mem.borrow_mut().insert(a, b.to_vec());
            });
            (mem.borrow()[&P][0], mem.borrow()[&R][0])
        };
        // Submission 0: P's first version, R has none (frame-start bytes). Submission 1: the second version of P and R's.
        assert_eq!(step(0), (0x11, 0xbb));
        assert_eq!(step(1), (0x22, 0x44));
        assert_eq!(step(2), (0x22, 0xbb));
        // No version covers submission 3: the frame-start bytes of P come back.
        assert_eq!(step(3), (0xaa, 0xbb));
    }

    /// A dispatch shape's spec is the store's own (`compute::native_spec`) over the registers' header words: built from recorded
    /// words and registers with no device, it has no write-back marks field (it has none to set).
    #[test]
    fn a_compute_shape_spec_made_from_recorded_words_has_no_marks() {
        use crate::gpu::native_pass::direct::store::compute::native_spec;
        let capture = ComputeCapture::from_dispatch_registers(&[END], 0x402c_0000, 0x90, [64, 1, 1]).unwrap();
        let regs = ComputeRegs::read(&capture.header).unwrap();
        for wave64 in [false, true] {
            let spec = native_spec(&regs, wave64, Vec::new());
            assert!(!spec.has_marks());
        }
    }
}
