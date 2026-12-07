//! `dsport --native-replay <save> --frame i --store-input <folder>`: the native store's capture input, made from a
//! saved frame (lane F1, test tool).
//!
//! The frame's blocks are mapped into this process as the census does, and the native reader walks every queue
//! seeded from `regs-<i>.bin` (the exact registers at the frame's start). At each draw the stages the registers
//! bind are prepared by the old core's stage preparation, each stage's shader object is found next to its code
//! (as the game lays it out), and `store::fromsave` writes the pair's record. The folder is a capture input for
//! `dsport --native-objects prepare <folder> <store>`. A draw whose pair cannot be recorded is named, with the
//! reason, in `store-input-<i>.txt` (one row per draw, then one per pair); nothing else is written.
//!
//! An indirect draw (DRAW_INDIRECT, DRAW_INDEX_INDIRECT and their multi forms) has the command processor write its
//! start instance into the user SGPR its vertex shader object's header names (`census::header_instance_slot`). Its
//! vertex stage is prepared in the base-instance form (`shaders::with_base_instance`: that SGPR is `gl_BaseInstance`),
//! and the pair is a record of its own with that slot (`slot N` on its draw and pair rows). A direct draw is always
//! the plain form. An indirect draw whose header cannot be read, or whose two readings of the slot differ, is refused
//! by name (`instance_slot_*`); one whose vertex stage resolves anything on the CPU from the start-instance word is
//! refused `instance_word_on_cpu` (the old core reads such a draw's arguments on the CPU).

use super::issue::arena::{cpu_page_of, save_hole_besides_of, save_hole_of};
use super::savefmt::{CPUV_PAGE, CpuVer};
use super::compute::GuestRange;

/// The save hole kind whose pages the save holds versions of (`guest.rs`).
const REWROTE_KIND: &str = "cpu_rewrote_between_reads";
use super::census::{CleanRegs, MirrorHost, clean_copy, header_instance_slot, locate_header, map_frame};
use super::draw::{StageIo, inert};
use super::effects::{Host, LabelBook};
use super::file_host::{FileHost, Save};
use super::reader::{CommandCtx, CommandHook, Reader};
use super::trace;
use crate::gpu::native_pass::direct::capture as a7_capture;
use crate::gpu::native_pass::direct::store::compute::{ComputeCapture, ComputeRegs, ComputeShape, resource_specs};
use crate::gpu::native_pass::direct::store::lax::{self, forms as lax_forms};
use crate::gpu::native_pass::direct::store::fromsave::{Made, SavedCompute, SavedInput, Stage, StageView};
use rdna::analysis::ResKind;
use crate::gpu::shaders::{self, Prepared, RegRead};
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
    /// The lane modes the old core's preparation used for the program (its per-program lists), by name.
    /// The native spec has none of them (`compute::native_spec`).
    modes: Vec<&'static str>,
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
    /// The dyn_buffers form of each draw's pair (its stages' buffers read by device address): the draw (queue, index, packet
    /// address) and the record id the form made, or why it made none. A draw whose stages have no buffer has no row.
    variants: Vec<(String, u64, u64, Result<u64, String>)>,
}

/// A stage translated again with its buffers and global bases read by device address (`Spec::addresses`): the form a draw takes
/// when a descriptor a shader of the frame wrote is a buffer's V# (the CPU cannot read it, so the program cannot be given a
/// descriptor of it; `resolve.rs`). Only the spec's `addresses` differs from the stage's own, so the record is the stage's
/// with the translation of that form.
struct AddressForm<'a> {
    base: &'a Prepared,
    tr: crate::gpu::shaders::Translated,
}

impl StageView for AddressForm<'_> {
    fn insts(&self) -> &[rdna::Inst] {
        &self.base.insts
    }
    fn code_hash(&self) -> u64 {
        self.base.code_hash
    }
    fn spec(&self) -> &rdna::translate::Spec {
        &self.tr.spec
    }
    fn output(&self) -> &rdna::translate::Output {
        &self.tr.out
    }
    fn plan(&self) -> &rdna::analysis::Plan {
        &self.tr.plan
    }
    fn translation_key(&self) -> u64 {
        self.tr.key
    }
}

/// The stage in the address form, or None when it has no buffer or global base (its translation does not depend on the form).
fn address_form(p: &Prepared) -> Result<Option<AddressForm<'_>>, String> {
    if !p.tr.plan.resources.iter().any(|r| matches!(r.kind, ResKind::Buffer | ResKind::Global)) {
        return Ok(None);
    }
    let words = a7_capture::code_words(&p.insts, p.code_hash).ok_or("code_words_unread")?;
    let mut spec = p.tr.spec.clone();
    spec.addresses = true;
    let tr = shaders::translate_code_unkept(&words, p.code_hash, spec)?;
    Ok(Some(AddressForm { base: p, tr }))
}

impl State {
    /// A preparation's error with the range its descriptor chain could not read (`[unread <addr>]`, from
    /// `shaders::prepare`) replaced by what the save says of it: the kind of save hole there (the memory holds no bytes the
    /// save proves: a GPU-written table, a surface), or `unmapped` (no hole is named and no block maps it: a pointer the
    /// frame-start memory holds as null or stale, a table a command of the frame fills). A descriptor word the chain does
    /// read but that a hole covers is not this: the replay names it by its own rules.
    fn unread_named(&self, e: String) -> String {
        let Some(at) = e.find(" [unread ") else { return e };
        let Some(addr) = e[at + 9..].split(']').next().and_then(|a| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok()) else { return e };
        let cause = save_hole_of(&self.holes, GuestRange { base: addr, len: 4 }).map_or("unmapped".to_string(), |kind| format!("save_hole_{kind}"));
        format!("{} @{cause}", &e[..at])
    }

    /// The shader object next to `code`, registered as the game's own registration did (its size is known).
    fn header(&mut self, code: u64) -> Option<(u64, u8)> {
        *self.headers.entry(code).or_insert_with(|| locate_header(code).map(|(h, kind, _)| (h, kind)))
    }

    /// One dispatch: the program's registration read next to its code, its code and the resource facts of the
    /// dispatch's descriptors (the old core's stage preparation), as a shape for `store::compute` to lower.
    fn on_dispatch(&mut self, queue: &str, index: u64, c: &CommandCtx) {
        let p = |i: usize| c.payload.get(i).copied().unwrap_or(0);
        let initiator = if c.opcode == op::DISPATCH_DIRECT { p(3) } else if c.payload.len() >= 3 { p(2) } else { p(1) };
        let wave64 = initiator & (1 << 15) == 0;
        let clean: CleanRegs = clean_copy(c.regs);
        let addr = (((clean.sh(0x20C) as u64) | ((clean.sh(0x20D) as u64 & 0xFF) << 32)) << 8) as u64;
        let (rsrc2, threads) = (clean.sh(0x213), [clean.sh(0x207), clean.sh(0x208), clean.sh(0x209)]);
        let mut row = DispatchRow { queue: queue.to_string(), index, at: c.at, addr, code_hash: None, header: None, wave64, regs: "-", from_regs: None, modes: Vec::new(), lax: Vec::new(), outcome: Err(String::new()), variant: None };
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
            let prepared: Prepared = shaders::prepare_compute(&clean, wave64).map_err(|e| format!("prepare_cs: {}", self.unread_named(e)))?;
            row.code_hash = Some(prepared.code_hash);
            let old = &prepared.tr.spec;
            for (on, name) in [(old.per_lane, "per_lane"), (old.lane_votes, "lane_votes"), (old.lockstep_off, "lockstep_off"),
                (old.sg_waves, "sg_waves"), (old.sg_appends, "sg_appends"), (old.batched, "batched"), (old.addresses, "addresses"),
                (old.gpu_loads != 0, "gpu_loads"), (old.gpu_res != 0, "gpu_res")] {
                if on {
                    row.modes.push(name);
                }
            }
            // The old core runs a program per lane (or with lane votes) where its default lane model gives wrong
            // results for it; the native spec has no such mode, so nothing proves the portable model right for it.
            let lane: Vec<&str> = row.modes.iter().copied().filter(|m| matches!(*m, "per_lane" | "lane_votes")).collect();
            if !lane.is_empty() {
                // The lax capture takes the portable lane model (`compute::native_spec`) for the program, the one form the
                // native translation has: the old core's per-program lane lists are not applied (`lax_forms::WAVE_MODE`).
                if !lax_run {
                    return Err(format!("wave_mode_unproven:{}", lane.join(",")));
                }
                row.lax.push(lax_forms::WAVE_MODE);
            }
            let words = a7_capture::code_words(&prepared.insts, prepared.code_hash).ok_or("code_words_unread")?;
            let capture = match found {
                Some((h, _)) => {
                    let size = crate::hle::libs::agc::shader_code_size(addr).ok_or("registered_size_unknown")?;
                    let capture = a7_capture::saved_compute(addr, h, size).map_err(|e| e.to_string())?;
                    // The registered words and the words the old core prepared are one program.
                    if capture.code != words || capture.code_hash != prepared.code_hash {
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
                    ComputeCapture::from_dispatch_registers(&words, rsrc2, threads).map_err(|e| e.to_string())?
                }
            };
            if capture.code_hash != prepared.code_hash {
                return Err("compute_hash_differs".into());
            }
            // The resource facts are the store's own rule over the descriptors the dispatch resolved (the same
            // functions the dispatch consumer checks them by), not the old core's prepared spec.
            let resources = resource_specs(&capture, &prepared.found.resources).map_err(|e| e.to_string())?;
            if lax_run {
                if row.lax.is_empty() {
                    return Err("not_lax".into());
                }
                // A cross-lane form no measurement proves (`lanes.rs`) is taken as the translator emits it, and named.
                let threads = u64::from(threads[0] & 0xFFFF) * u64::from(threads[1] & 0xFFFF) * u64::from(threads[2] & 0xFFFF);
                if lax::unproven_cross_lane(&prepared.insts, wave64, threads).is_some() {
                    row.lax.push(lax_forms::CROSS_LANE);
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

    /// The pair (`vs`, `ps`) in the vertex form `slot`, and the same pair with every stage's buffers read by device address: the
    /// form a draw whose V# a shader of the frame wrote can use (`stagedecode::stages`). The second is made for every pair with a
    /// buffer, as the compute shapes' dyn_buffers form is; a stage with none keeps its own translation.
    #[allow(clippy::too_many_arguments)]
    fn add_pair(&mut self, queue: &str, index: u64, c: &CommandCtx, prim: u32, vs: &Prepared, ps_prepared: Option<&Prepared>, eh: Option<u64>, ph: Option<u64>, slot: Option<u8>) -> Result<Made, String> {
        let vs_stage = Stage { prepared: vs, header: eh };
        let ps_stage = ps_prepared.map(|prepared| Stage { prepared, header: ph });
        let ctx = |index: u32| c.regs.ctx.get(index as usize).copied().unwrap_or(0);
        let made = self.input.add(c.at, prim, vs_stage, ps_stage, &ctx, slot).map_err(str::to_string)?;
        let variant = (|| -> Result<Option<u64>, String> {
            let vf = address_form(vs)?;
            let pf = ps_prepared.map(address_form).transpose()?.flatten();
            if vf.is_none() && pf.is_none() {
                return Ok(None);
            }
            let vv: &dyn StageView = match &vf { Some(f) => f, None => vs };
            let pv: Option<&dyn StageView> = match (&pf, ps_prepared) { (Some(f), _) => Some(f), (None, Some(p)) => Some(p), (None, None) => None };
            let vst = Stage { prepared: vv, header: eh };
            let pst = pv.map(|prepared| Stage { prepared, header: ph });
            self.input.add_address_form(c.at, prim, vst, pst, &ctx, slot).map(|m| Some(m.id)).map_err(str::to_string)
        })();
        match variant {
            Ok(Some(id)) => self.variants.push((queue.to_string(), index, c.at, Ok(id))),
            Ok(None) => {}
            Err(why) => self.variants.push((queue.to_string(), index, c.at, Err(why))),
        }
        Ok(made)
    }

    fn on_draw(&mut self, queue: &str, index: u64, c: &CommandCtx) {
        if self.lax {
            return;
        }
        let clean: CleanRegs = clean_copy(c.regs);
        let prim = c.regs.uc.get(0x242).copied().unwrap_or(0);
        let (es, ps) = (shaders::ngg_addr_of(&clean), shaders::ps_addr_of(&clean));
        let (mut es_header, mut ps_header) = (None, None);
        let mut slot = None;
        let indirect = matches!(c.opcode, op::DRAW_INDIRECT | op::DRAW_INDIRECT_MULTI | op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI);
        let outcome = (|| -> Result<Made, String> {
            if es == 0 {
                return Err("no_vertex_stage".into());
            }
            let eh = self.header(es);
            es_header = eh.map(|(h, _)| h);
            // A shader object of another stage kind next to the code would be a different program.
            if eh.is_some_and(|(_, kind)| kind != 2) {
                return Err("es_header_kind".into());
            }
            if indirect {
                slot = indirect_slot(es, eh.map(|(h, _)| h))?;
            } else if super::stagedecode::one_form() {
                // The one form: a direct draw's vertex stage is the base-instance form too, with the slot its header names (the
                // draw asks for the same: `draw::instance_slot_for`).
                slot = eh.and_then(|(h, _)| header_instance_slot(h).ok()).flatten();
            }
            let vs: Prepared = match slot {
                Some(slot) => shaders::with_base_instance(u16::from(slot), || shaders::prepare_ngg(&clean)),
                None => shaders::prepare_ngg(&clean),
            }.map_err(|e| format!("prepare_es: {}", self.unread_named(e)))?;
            if let Some(slot) = slot {
                if shaders::uses_user_word(&vs, u16::from(slot)) {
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
                (Some(shaders::prepare_ps(&clean).map_err(|e| format!("prepare_ps: {}", self.unread_named(e)))?), ph)
            };
            // A draw that writes nothing the native frame holds (HTILE decompress, resummarize) gets no record, as the
            // replay draws nothing for it.
            let stages: Vec<StageIo> = [&vs].into_iter().chain(ps_prepared.as_ref()).map(StageIo::of).collect();
            if inert(c.regs, &stages.iter().collect::<Vec<_>>()) {
                return Err("inert_draw".into());
            }
            let made = self.add_pair(queue, index, c, prim, &vs, ps_prepared.as_ref(), eh.map(|(h, _)| h), ph.map(|(h, _)| h), slot)?;
            // The pair in the other vertex form too: a draw whose descriptors a shader of the frame wrote is looked up in its own
            // form (an indirect draw in the base-instance form of the slot its vertex stage's header names, a direct one in the
            // plain form), and the frames of a save may draw this pair only the other way. A direct draw has the base-instance
            // form when the header names a slot; an indirect draw always has the plain one. A form the capture cannot make is
            // named in the variant rows, never guessed.
            let other = (|| -> Result<(), String> {
                let other_slot = if slot.is_some() { None } else { indirect_slot(es, eh.map(|(h, _)| h))? };
                if slot.is_none() && other_slot.is_none() {
                    return Ok(());
                }
                let vs2: Prepared = match other_slot {
                    Some(s) => shaders::with_base_instance(u16::from(s), || shaders::prepare_ngg(&clean)),
                    None => shaders::prepare_ngg(&clean),
                }.map_err(|e| format!("prepare_es: {e}"))?;
                if let Some(s) = other_slot {
                    if shaders::uses_user_word(&vs2, u16::from(s)) {
                        return Err("instance_word_on_cpu".into());
                    }
                }
                self.add_pair(queue, index, c, prim, &vs2, ps_prepared.as_ref(), eh.map(|(h, _)| h), ph.map(|(h, _)| h), other_slot).map(|_| ())
            })();
            if let Err(why) = other {
                self.variants.push((queue.to_string(), index, c.at, Err(format!("other_form:{why}"))));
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

impl StageIo {
    /// The old core's preparation of a stage, as the draw lane takes it (the store tool's capture).
    pub fn of(p: &Prepared) -> StageIo {
        StageIo::build(&p.insts, &p.tr, p.code_hash, p.resources.clone(), p.reads.clone(), p.sgpr_data.clone())
    }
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
        let code = format!("{code} old_modes {}", if r.modes.is_empty() { "-".to_string() } else { r.modes.join(",") });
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
    let seeds = save.regs(frame)?.ok_or("the save holds no registers for this frame (NFSAVE1): a store input needs regs-<i>.bin")?;
    let (blocks, bytes, problems) = map_frame(save, frame)?;
    let shared = Arc::new(Mutex::new(State { holes: save.meta.holes[frame].clone(), lax, ..State::default() }));
    let records = trace::parse(&std::fs::read(save.trace_path(frame)).map_err(|e| format!("trace: {e}"))?)?;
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
    for (queue, index, at, outcome) in &state.variants {
        match outcome {
            Ok(id) => { let _ = writeln!(text, "address_form {queue}#{index} at {at:#x} pair {id:016x}"); }
            Err(why) => { let _ = writeln!(text, "address_form {queue}#{index} at {at:#x} refused {why}"); }
        }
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
        let capture = ComputeCapture::from_dispatch_registers(code, rsrc2, [64, 1, 1]).unwrap();
        let id = state.compute.add(ComputeShape { capture, wave64: true, resources: Vec::new(), addresses: false });
        state.dispatches.push(DispatchRow {
            queue: "gfx".into(), index: state.dispatches.len() as u64, at: 0, addr, code_hash: None, header: None, wave64: true,
            regs: "no_header", from_regs: Some((rsrc2, [64, 1, 1])), modes: Vec::new(), lax: Vec::new(), outcome: Ok(id), variant: None,
        });
    }

    #[test]
    fn the_refused_dispatches_are_written_by_packet_address_and_read_back_by_the_replay() {
        let mut state = State::default();
        headerless(&mut state, 0x8000, 0x90, &[END]);
        for (at, why) in [(0x11e0_0007_9cu64, "wave_mode_unproven:per_lane,lane_votes"), (0x11e0_0010_78, "compute_image_table"), (0x11e0_0010_78, "prepare_cs: a b")] {
            state.dispatches.push(DispatchRow {
                queue: "gfx".into(), index: 1, at, addr: 0x9000, code_hash: None, header: None, wave64: true, regs: "-",
                from_regs: None, modes: Vec::new(), lax: Vec::new(), outcome: Err(why.to_string()), variant: None,
            });
        }
        let text = refusal_rows(&state);
        assert_eq!(text, "0x11e000079c wave_mode_unproven:per_lane,lane_votes
0x11e0001078 compute_image_table
0x11e0001078 prepare_cs:_a_b
");
        let dir = std::env::temp_dir().join(format!("ds-refusals-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(super::super::savedstore::DISPATCH_REFUSALS), &text).unwrap();
        let read = super::super::savedstore::read_refusals_for_test(&dir);
        std::fs::remove_dir_all(&dir).unwrap();
        // The packet two refusals name differently is left out; the other keeps its name.
        assert_eq!(read.into_iter().collect::<Vec<_>>(), vec![(0x11e0_0007_9c, "wave_mode_unproven:per_lane,lane_votes")]);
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
}
