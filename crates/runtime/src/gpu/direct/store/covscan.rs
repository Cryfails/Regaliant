//! `covscan`: a test-side scan of every program of the game's files (the whole-game store's enumeration), listing what the code
//! alone says. Nothing here is in the shipping path: the module is `#[cfg(test)]`, runs no game, no replay and no Vulkan, and
//! writes only into a new output folder.
//!
//! Per distinct program it makes the code-only outcomes the engine's proofs read:
//! decode, the scalar provenance plan and its errors, the unbounded stores, the reach proof of each buffer, the image facts
//! (`mimg_facts`), the fetched-bits proof, the storage-mip proof, the formatted-buffer plan and the unknown export and vertex
//! attribute classes (`wholeset::facts_of`), the enumerator's own refusal (`Entry::refusal`), and for a compute program the
//! cross-lane scan and the whole lowering's refusal. It lists each resource slot with its kind and where its descriptor
//! dwords come from, and counts the uses of every opcode.
//!
//! Run (ignored by default, it reads the game's files): `DS_COVSCAN_GAME=<game folder> DS_COVSCAN_OUT=<new folder>
//! cargo test -p dsport covscan -- --ignored --nocapture`. The output folder must not exist. `DS_WHOLE_THREADS` sets the
//! threads (as the whole-game store tool), `DS_COVSCAN_LOWER=0` skips the compute lowering (the one costly call).
//!
//! Cost: one decode, two analysis runs (the scan's, and `facts_of`'s), one more per image resource (`fetched_bits`) and one
//! lowering per compute program; no per-frame work; the programs are taken on `wholetool::threads()` threads.

use super::compute::{ComputeCapture, ComputeRegs};
use super::wholeset::{self, BUNDLE_COMPUTE, BUNDLE_PIXEL, BUNDLE_VERTEX, Entry, RawStage, Stage};
use super::wholetool;
use super::Fnv;
use rdna::analysis::{self, Plan, Prov, Ptr, ResKind};
use rdna::{Enc, Ext, Inst};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

/// CPU time by call over all threads (nanoseconds), for the run's summary: the entry, the code shapes (which include the next
/// two), the fetched-bits proof, the storage-mip proof, `facts_of`, the cross-lane scan and the compute lowering.
const PHASES: [&str; 7] = ["entry", "code_shapes(incl fetched_bits, storage_mips)", "fetched_bits", "storage_mips", "facts_of", "lanes_scan", "lower"];
static PHASE_NS: [AtomicU64; 7] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];
static DONE: AtomicUsize = AtomicUsize::new(0);

fn timed<T>(phase: usize, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let r = f();
    PHASE_NS[phase].fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
    r
}

/// The whole-game store tool's counts for the game's files at the time the lane was made (`WHOLE_FILES`,
/// `WHOLE_PROGRAMS_BY_STAGE`): the scan reports them beside its own and says whether they match.
const EXPECTED_FILES: u32 = 6430;
const EXPECTED_BY_STAGE: [(u32, u32); 4] = [(0, 12360), (1, 17734), (2, 17679), (3, 1)];

/// Every encoding, in `Enc`'s declaration order (the index of `enc as u8`).
const ENCS: [Enc; 20] = [
    Enc::Sop2, Enc::Sopk, Enc::Sop1, Enc::Sopc, Enc::Sopp, Enc::Smem, Enc::Vop2, Enc::Vop1, Enc::Vopc, Enc::Vop3,
    Enc::Vop3p, Enc::Vintrp, Enc::Ds, Enc::Mubuf, Enc::Mtbuf, Enc::Mimg, Enc::Exp, Enc::Flat, Enc::Global, Enc::Scratch,
];

#[derive(Clone, Copy, Eq, PartialEq)]
pub(super) enum Stg {
    Cs,
    Ps,
    Vs,
    Other(u32),
}

impl Stg {
    pub(super) fn of(kind: u32) -> Self {
        match kind {
            BUNDLE_COMPUTE => Self::Cs,
            BUNDLE_PIXEL => Self::Ps,
            BUNDLE_VERTEX => Self::Vs,
            k => Self::Other(k),
        }
    }

    pub(super) fn tag(self) -> String {
        match self {
            Self::Cs => "cs".into(),
            Self::Ps => "ps".into(),
            Self::Vs => "vs".into(),
            Self::Other(k) => format!("k{k}"),
        }
    }
}

/// What a program is to the scan.
pub(super) enum Unit {
    /// A graphics stage the whole-game store tool accepts (`Stage::from_raw`).
    Gfx(Arc<Stage>),
    /// A compute program the store tool accepts (`wholeset::compute_capture`).
    Compute(ComputeCapture),
    /// A graphics or compute program the store tool refuses by name at the file: its code is still decoded and counted.
    Refused { why: &'static str, code: Vec<u32> },
    /// A program of a stage number the store tool does not build (`BUNDLE_*` other than 0, 1, 2).
    Other { code: Vec<u32> },
}

pub(super) struct Prog {
    pub(super) id: String,
    pub(super) stage: Stg,
    pub(super) unit: Unit,
}

/// What the files hold: counts as the whole-game store tool takes them, and the distinct programs.
pub(super) struct Enumerated {
    files: u32,
    by_stage: BTreeMap<u32, u32>,
    pub(super) progs: Vec<Prog>,
    distinct_gfx: u32,
    distinct_compute: u32,
    refused: BTreeMap<String, u32>,
}

fn words_of(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect()
}

fn raw_key(raw: &RawStage) -> u64 {
    let mut h = Fnv::new();
    h.u32(raw.kind);
    h.u64(raw.object.len() as u64);
    h.bytes(&raw.object);
    h.u64(raw.code.len() as u64);
    h.bytes(&raw.code);
    h.finish()
}

/// The files' programs exactly as the whole-game store tool reads them (`wholeset::scan_raw`, the same bundles, the same
/// parsers), each distinct one once: a graphics stage by its registered content hash, a compute program by its record id, a
/// program the tool refuses by the hash of its bytes.
pub(super) fn enumerate(game: &Path) -> Result<Enumerated, String> {
    let mut e = Enumerated { files: 0, by_stage: BTreeMap::new(), progs: Vec::new(), distinct_gfx: 0, distinct_compute: 0, refused: BTreeMap::new() };
    let mut seen_bytes: BTreeSet<u64> = BTreeSet::new();
    let mut seen_id: BTreeSet<(u32, u64)> = BTreeSet::new();
    let files = wholeset::scan_raw(game, |raw| {
        *e.by_stage.entry(raw.kind).or_default() += 1;
        let key = raw_key(raw);
        if !seen_bytes.insert(key) {
            return;
        }
        let stage = Stg::of(raw.kind);
        let tag = stage.tag();
        match raw.kind {
            BUNDLE_COMPUTE => match wholeset::compute_capture(raw) {
                Ok(cap) => {
                    if seen_id.insert((raw.kind, cap.id())) {
                        e.distinct_compute += 1;
                        e.progs.push(Prog { id: format!("{tag}:{:016x}", cap.id()), stage, unit: Unit::Compute(cap) });
                    }
                }
                Err(why) => {
                    *e.refused.entry(format!("{tag}:{why}")).or_default() += 1;
                    e.progs.push(Prog { id: format!("{tag}!:{key:016x}"), stage, unit: Unit::Refused { why, code: words_of(&raw.code) } });
                }
            },
            BUNDLE_PIXEL | BUNDLE_VERTEX => match Stage::from_raw(raw) {
                Ok(s) => {
                    if seen_id.insert((raw.kind, s.content.get())) {
                        e.distinct_gfx += 1;
                        e.progs.push(Prog { id: format!("{tag}:{:016x}", s.content.get()), stage, unit: Unit::Gfx(Arc::new(s)) });
                    }
                }
                Err(why) => {
                    *e.refused.entry(format!("{tag}:{why}")).or_default() += 1;
                    e.progs.push(Prog { id: format!("{tag}!:{key:016x}"), stage, unit: Unit::Refused { why, code: words_of(&raw.code) } });
                }
            },
            _ => e.progs.push(Prog { id: format!("{tag}:{key:016x}"), stage, unit: Unit::Other { code: words_of(&raw.code) } }),
        }
    })?;
    e.files = files;
    Ok(e)
}

// ---------------------------------------------------------------------------------------------------------------
// One program
// ---------------------------------------------------------------------------------------------------------------

/// One resource slot of a program.
struct SlotRow {
    slot: usize,
    kind: String,
    /// The class of the descriptor's source, then each distinct root the dwords come from.
    source: String,
    ambiguous: bool,
    flags: String,
    families: String,
    dims: String,
}

#[derive(Default)]
struct Out {
    shapes: BTreeSet<String>,
    ops: BTreeMap<(u8, u16), u32>,
    slots: Vec<SlotRow>,
}

impl Out {
    fn shape(&mut self, tag: &str, what: impl AsRef<str>) {
        self.shapes.insert(format!("{tag}/{}", what.as_ref()));
    }
}

fn count_ops(insts: &[Inst], out: &mut Out) {
    for i in insts {
        *out.ops.entry((i.enc as u8, i.op)).or_default() += 1;
    }
}

/// The text of a pointer chain: the user register it starts in and the offsets it is loaded through.
fn ptr_text(p: &Ptr) -> String {
    match p {
        Ptr::User(k) => format!("user{k}"),
        Ptr::Mem(inner, off) => format!("mem({}+{off:#x})", ptr_text(inner)),
        Ptr::Pc(off) => format!("pc+{off:#x}"),
        Ptr::Buffer(_, off) => format!("V#+{off:#x}"),
    }
}

/// Where one descriptor dword comes from: its root (None for a constant), by the form the runtime resolves it in
/// (`native_frame/guest.rs`: user data, a dword behind a pointer, pointer arithmetic, a table entry).
fn dword_root(d: &Prov) -> Option<String> {
    match d {
        Prov::Const(_) => None,
        Prov::Unknown => Some("unknown".into()),
        Prov::User(_) => Some("user".into()),
        Prov::Mem(p, _) | Prov::PtrLo(p, _) | Prov::PtrHi(p, _) => Some(ptr_text(p)),
        Prov::Table(pc, _) => Some(format!("table@{pc:#x}")),
    }
}

/// The descriptor source of a resource: (class, roots, ambiguous). A descriptor is ambiguous when its dwords come from more than
/// one root, or from a root the analysis does not resolve to one place (an unknown dword, a table entry picked at run time).
fn source_of(r: &analysis::Resource, block: bool) -> (&'static str, String, bool) {
    let roots: BTreeSet<String> = r.dwords.iter().filter_map(dword_root).collect();
    let text = roots.iter().cloned().collect::<Vec<_>>().join("|");
    let has = |f: fn(&Prov) -> bool| r.dwords.iter().any(f);
    if has(|d| matches!(d, Prov::Unknown)) {
        return ("unknown", text, true);
    }
    if has(|d| matches!(d, Prov::Table(..))) {
        return ("table_entry", text, true);
    }
    if roots.len() > 1 {
        return ("mixed", text, true);
    }
    let class = if roots.is_empty() {
        "const"
    } else if r.dwords.iter().all(|d| matches!(d, Prov::User(_) | Prov::Const(_))) {
        "user_regs"
    } else if block {
        "mem_block"
    } else if has(|d| matches!(d, Prov::PtrLo(..) | Prov::PtrHi(..))) {
        "ptr_arith"
    } else if has(|d| matches!(d, Prov::Mem(..))) {
        "mem_scattered"
    } else {
        "other"
    };
    (class, text, false)
}

/// The instruction family: the first two words of its name (`image_sample_c_l` is `image_sample`).
fn family(ins: &Inst) -> String {
    let name = ins.base_name().unwrap_or("?");
    name.split('_').take(2).collect::<Vec<_>>().join("_")
}

fn plan_error_name(e: &str) -> String {
    if let Some(at) = e.find("unresolvable descriptor dwords") {
        let kind = e[..at].split(['(', ')']).nth(1).unwrap_or("?");
        return format!("plan_error:unresolvable_descriptor_dwords:{kind}");
    }
    if e.contains("s_load with unresolvable address") {
        return "plan_error:s_load_unresolvable_address".into();
    }
    format!("plan_error:other:{}", e.chars().take(60).collect::<String>())
}

/// The code-only outcomes of one decoded program. Returns the decoded instructions.
fn code_shapes(code: &[u32], user_sgprs: u16, user_base: u16, seeds: Option<&analysis::Seeds>, tag: &str, out: &mut Out) -> Option<Vec<Inst>> {
    let insts = match rdna::decode_program(code) {
        Ok(i) => i,
        Err(_) => {
            out.shape(tag, "decode:code_undecodable");
            return None;
        }
    };
    count_ops(&insts, out);
    if analysis::has_store(&insts) {
        out.shape(tag, "store:writes_memory");
    }
    if let Some(why) = analysis::unbounded_store(&insts) {
        out.shape(tag, format!("unbounded_store:{why}"));
    }
    let plan = match seeds {
        Some(s) => analysis::analyze_seeded(&insts, user_sgprs, user_base, false, s),
        None => analysis::analyze_opts(&insts, user_sgprs, user_base, false),
    };
    for e in &plan.errors {
        out.shape(tag, plan_error_name(e));
    }
    slot_rows(&insts, &plan, user_sgprs, user_base, tag, out);
    Some(insts)
}

fn slot_rows(insts: &[Inst], plan: &Plan, user_sgprs: u16, user_base: u16, tag: &str, out: &mut Out) {
    let mimg = rdna::translate::mimg_facts(insts, plan);
    let mut families: BTreeMap<usize, BTreeSet<String>> = BTreeMap::new();
    for ins in insts {
        if let Some(&(r, s)) = plan.inst_res.get(&ins.pc) {
            let f = family(ins);
            families.entry(r).or_default().insert(f.clone());
            if let Some(s) = s {
                families.entry(s).or_default().insert(format!("sampler_of:{f}"));
            }
        }
    }
    for (i, r) in plan.resources.iter().enumerate() {
        let kind = format!("{:?}", r.kind);
        let (class, roots, ambiguous) = source_of(r, plan.blocks.get(i).copied().unwrap_or(false));
        out.shape(tag, format!("res:{kind}:source:{class}"));
        if ambiguous {
            out.shape(tag, format!("res:{kind}:ambiguous"));
        }
        let mut flags: Vec<&str> = Vec::new();
        for (on, name) in [(r.written, "written"), (r.read, "read"), (r.formatted, "formatted"), (r.atomic, "atomic"), (r.scalar, "scalar")] {
            if on {
                flags.push(name);
                out.shape(tag, format!("res:{kind}:{name}"));
            }
        }
        if matches!(r.kind, ResKind::Buffer | ResKind::Global | ResKind::ImageTable) && r.proven_extent.is_none() {
            out.shape(tag, format!("res:{kind}:reach_unproven"));
        }
        let mut dims = String::new();
        if matches!(r.kind, ResKind::Image | ResKind::ImageTable) {
            if let Some(m) = mimg.get(&i) {
                dims = m.dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
                for d in &m.dims {
                    out.shape(tag, format!("image:dim{d}"));
                }
                // `slice_clamped`: some 2D-array instruction's slice is not proven 0, so it takes Vulkan's layer clamp (`mem::slice_clamp`).
                for (on, name) in [(m.filtered, "filtered"), (m.compared, "compared"), (m.slice_clamped > 0, "slice_clamped")] {
                    if on {
                        out.shape(tag, format!("image:{name}"));
                    }
                }
                if let Some(c) = m.atomic {
                    out.shape(tag, format!("image:atomic:{c:?}"));
                }
                if m.dims.is_empty() {
                    out.shape(tag, "image:dim_not_named");
                }
            }
            match timed(2, || analysis::fetched_bits(insts, user_sgprs, user_base, &plan.inst_res, i)) {
                Err(name) => out.shape(tag, format!("image:fetch_bits:{name}")),
                Ok(b) => {
                    out.shape(tag, "image:fetch_bits:ok");
                    if b.sampled {
                        out.shape(tag, "image:fetch_bits:sampled");
                    }
                    if b.gathered {
                        out.shape(tag, "image:fetch_bits:gathered");
                    }
                }
            }
            if r.written && r.kind == ResKind::Image {
                match timed(3, || crate::gpu::native_frame::mipproof::written_levels(insts, plan, i)) {
                    Err(name) => out.shape(tag, format!("image:storage_mips:{name}")),
                    Ok(_) => out.shape(tag, "image:storage_mips:ok"),
                }
            }
        }
        out.slots.push(SlotRow {
            slot: i,
            kind,
            source: format!("{class}:{roots}"),
            ambiguous,
            flags: flags.join(","),
            families: families.get(&i).map(|f| f.iter().cloned().collect::<Vec<_>>().join(",")).unwrap_or_default(),
            dims,
        });
    }
}

/// The outcomes `wholeset::facts_of` names: the formatted-buffer plan refusal, the vertex attribute fetches left without a
/// class, the export slots left without a class.
fn facts_shapes(f: &wholeset::Facts, tag: &str, out: &mut Out) {
    if !f.formatted.is_empty() {
        out.shape(tag, "typed_buffers");
    }
    if let Some(why) = f.fmt_refusal {
        out.shape(tag, format!("format_plan:{why}"));
    }
    if f.fmt_index_other {
        out.shape(tag, "format_plan:texel_buffer_access");
    }
    for why in &f.fmt_unknown {
        out.shape(tag, format!("vertex_attr_class_unknown:{why}"));
    }
    if f.exports != 0 {
        out.shape(tag, "exports_colour");
    }
    for (_, name) in &f.causes {
        out.shape(tag, format!("mrt_class_unknown:{name}"));
    }
}

fn analyze_inner(p: &Prog, tag: &str, out: &mut Out) {
    match &p.unit {
        Unit::Gfx(stage) => {
            let user_base = if p.stage == Stg::Vs { 8 } else { 0 };
            let entry = timed(0, || Entry::of(stage.clone()));
            match entry.refusal() {
                Some(name) => out.shape(tag, format!("entry:{name}")),
                None => out.shape(tag, "entry:ok"),
            }
            timed(1, || code_shapes(&stage.code, stage.view.user_sgprs, user_base, None, tag, out));
            facts_shapes(&entry.facts, tag, out);
        }
        Unit::Compute(cap) => {
            let Ok(regs) = ComputeRegs::read(&cap.header) else {
                out.shape(tag, "header:unreadable");
                return;
            };
            let wave64 = wholetool::compute_wave64(cap);
            let user = regs.user_sgprs() as u16;
            let seeds = regs.seeds();
            let insts = timed(1, || code_shapes(&cap.code, user, 0, Some(&seeds), tag, out));
            let facts = timed(4, || wholeset::facts_of(&cap.code, user, 0));
            facts_shapes(&facts, tag, out);
            if let Some(insts) = insts {
                let threads: u64 = regs.num_thread.iter().map(|&n| u64::from(n)).product();
                if threads == 0 || regs.num_thread.iter().any(|&n| n >> 16 != 0) {
                    out.shape(tag, "lanes:not_scanned:group_size_not_whole");
                } else {
                    let found = timed(5, || super::lanes::scan(&insts, wave64, threads, u64::from(regs.lds_dwords()) * 4));
                    if !found.all.is_empty() {
                        out.shape(tag, "lanes:cross_lane_forms");
                    }
                    if !found.first_lane.is_empty() {
                        out.shape(tag, "lanes:first_lane_sites");
                    }
                    if let Some(why) = &found.refused {
                        out.shape(tag, format!("lanes:refused:{why}"));
                    }
                }
            }
            let specs = if facts.plan_error.is_some() {
                Err("stage_plan_errors")
            } else if facts.images.values().any(|u| u.dims.is_empty()) {
                Err("image_dim_not_named")
            } else {
                match wholeset::resource_variants(&facts) {
                    None => Err("variant_product_not_listed"),
                    Some(v) if v.len() != 1 => Err("image_forms_differ"),
                    Some(mut v) => Ok(v.remove(0)),
                }
            };
            match specs {
                Err(name) => out.shape(tag, format!("lower:not_run:{name}")),
                Ok(_) if std::env::var("DS_COVSCAN_LOWER").is_ok_and(|v| v == "0") => {}
                Ok(specs) => match timed(6, || super::compute::lower(cap, wave64, Some(&specs))) {
                    Ok(_) => out.shape(tag, "lower:ok"),
                    Err(r) => {
                        out.shape(tag, format!("lower:refused:{}", r.name));
                        if !r.detail.is_empty() {
                            out.shape(tag, format!("lower_detail:{}:{}", r.name, r.detail.chars().take(80).collect::<String>()));
                        }
                    }
                },
            }
        }
        Unit::Refused { why, code } => {
            out.shape(tag, format!("file_refused:{why}"));
            if let Ok(insts) = rdna::decode_program(code) {
                count_ops(&insts, out);
            } else {
                out.shape(tag, "decode:code_undecodable");
            }
        }
        Unit::Other { code } => {
            out.shape(tag, "kind_not_scanned");
            if let Ok(insts) = rdna::decode_program(code) {
                count_ops(&insts, out);
            } else {
                out.shape(tag, "decode:code_undecodable");
            }
        }
    }
}

fn analyze(p: &Prog) -> Out {
    let mut out = Out::default();
    let tag = p.stage.tag();
    let done = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| analyze_inner(p, &tag, &mut out)));
    if done.is_err() {
        out.shape(&tag, "panic:analysis");
    }
    let n = DONE.fetch_add(1, Ordering::Relaxed) + 1;
    if n % 2000 == 0 {
        eprintln!("covscan: {n} programs done");
    }
    out
}

// ---------------------------------------------------------------------------------------------------------------
// The report
// ---------------------------------------------------------------------------------------------------------------

/// Every opcode the decoder's tables name, as (encoding index, opcode, name). The exports have one (their opcode field is 0).
fn defined_ops() -> Vec<(u8, u16, &'static str)> {
    let mut v = Vec::new();
    for (ei, &enc) in ENCS.iter().enumerate() {
        for op in 0..if enc == Enc::Exp { 1u16 } else { 1024 } {
            let i = Inst { enc, op, pc: 0, len: 1, w0: 0, w1: 0, lit: None, ext: Ext::None, nsa: [0; 12] };
            if let Some(name) = i.base_name() {
                v.push((ei as u8, op, name));
            }
        }
    }
    v
}

fn enc_name(ei: u8) -> String {
    format!("{:?}", ENCS[ei as usize])
}

/// The opcodes and uses of the whole scan as the report's rows: (encoding, opcode, name, programs, uses), the unused ones last
/// of their encoding with zeros.
fn opcode_rows(used: &BTreeMap<(u8, u16), (u64, u64)>) -> (Vec<(u8, u16, String, u64, u64)>, usize, usize) {
    let defined = defined_ops();
    let names: BTreeMap<(u8, u16), &'static str> = defined.iter().map(|&(e, o, n)| ((e, o), n)).collect();
    let mut rows: Vec<(u8, u16, String, u64, u64)> = Vec::new();
    let mut unnamed = 0;
    for (&(e, o), &(programs, uses)) in used {
        let name = match names.get(&(e, o)) {
            Some(n) => (*n).to_string(),
            None => {
                unnamed += 1;
                format!("?op{o}")
            }
        };
        rows.push((e, o, name, programs, uses));
    }
    let mut unused = 0;
    for &(e, o, n) in &defined {
        if !used.contains_key(&(e, o)) {
            unused += 1;
            rows.push((e, o, n.to_string(), 0, 0));
        }
    }
    rows.sort_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)));
    (rows, unused, unnamed)
}

fn run(game: &Path, out_dir: &Path) -> Result<String, String> {
    if out_dir.exists() {
        return Err(format!("{} exists: covscan writes into a new folder only", out_dir.display()));
    }
    let t0 = Instant::now();
    super::tool::set_bindless_records(true);
    // The store tool's own counts first: the same files and parsers (the progress line the dry run prints).
    let set = wholetool::load_set(game)?;
    let t_set = t0.elapsed().as_secs_f64();
    let mut e = enumerate(game)?;
    // `DS_COVSCAN_STRIDE=n` takes every nth distinct program: a timing sample, never the counted run.
    let stride: usize = std::env::var("DS_COVSCAN_STRIDE").ok().and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    if stride > 1 {
        e.progs = e.progs.into_iter().enumerate().filter(|(i, _)| i % stride == 0).map(|(_, p)| p).collect();
    }
    let t_enum = t0.elapsed().as_secs_f64();
    let outs = wholetool::parallel(&e.progs, wholetool::threads(), analyze);
    let t_scan = t0.elapsed().as_secs_f64();

    std::fs::create_dir_all(out_dir).map_err(|x| x.to_string())?;
    let mut shapes: BTreeMap<String, (u64, Vec<String>)> = BTreeMap::new();
    let mut used: BTreeMap<(u8, u16), (u64, u64)> = BTreeMap::new();
    let mut slots_file = std::io::BufWriter::new(std::fs::File::create(out_dir.join("slots.tsv")).map_err(|x| x.to_string())?);
    writeln!(slots_file, "program\tslot\tkind\tdescriptor_source\tambiguous\tflags\tinstruction_families\timage_dims").map_err(|x| x.to_string())?;
    let (mut slot_total, mut slot_ambiguous) = (0u64, 0u64);
    let mut slot_by: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    let mut per_tag: BTreeMap<String, u64> = BTreeMap::new();
    for (p, o) in e.progs.iter().zip(&outs) {
        *per_tag.entry(p.stage.tag()).or_default() += 1;
        for s in &o.shapes {
            let slot = shapes.entry(s.clone()).or_default();
            slot.0 += 1;
            if slot.1.len() < 3 {
                slot.1.push(p.id.clone());
            }
        }
        for (&k, &n) in &o.ops {
            let u = used.entry(k).or_default();
            u.0 += 1;
            u.1 += u64::from(n);
        }
        for s in &o.slots {
            slot_total += 1;
            slot_ambiguous += u64::from(s.ambiguous);
            let by = slot_by.entry(format!("{}/{}", p.stage.tag(), s.kind)).or_default();
            by.0 += 1;
            by.1 += u64::from(s.ambiguous);
            writeln!(slots_file, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", p.id, s.slot, s.kind, s.source, if s.ambiguous { "yes" } else { "no" }, s.flags, s.families, s.dims)
                .map_err(|x| x.to_string())?;
        }
    }
    slots_file.flush().map_err(|x| x.to_string())?;

    let mut shape_rows: Vec<(&String, &(u64, Vec<String>))> = shapes.iter().collect();
    shape_rows.sort_by(|a, b| b.1.0.cmp(&a.1.0).then(a.0.cmp(b.0)));
    let mut text = String::from("shape\tprograms\texample_program_ids\n");
    for (name, (n, ex)) in &shape_rows {
        let _ = writeln!(text, "{name}\t{n}\t{}", ex.join(","));
    }
    std::fs::write(out_dir.join("shapes.tsv"), text).map_err(|x| x.to_string())?;

    let (rows, unused, unnamed) = opcode_rows(&used);
    let mut text = String::from("encoding\topcode\tname\tprograms\tuses\n");
    for (e, o, n, programs, uses) in &rows {
        let _ = writeln!(text, "{}\t{o}\t{n}\t{programs}\t{uses}", enc_name(*e));
    }
    std::fs::write(out_dir.join("opcodes.tsv"), text).map_err(|x| x.to_string())?;

    // The enumeration against the store tool's own counts.
    let mut s = String::new();
    let _ = writeln!(s, "# covscan summary\n");
    let _ = writeln!(s, "## Enumeration (this scan against the whole-game store tool's load, same files and parsers)\n");
    let files_ok = e.files == set.bundles && e.files == EXPECTED_FILES;
    let _ = writeln!(s, "- files: scan {} / store tool {} / expected {EXPECTED_FILES}: {}", e.files, set.bundles, if files_ok { "MATCH" } else { "DIFFERS" });
    for (kind, want) in EXPECTED_BY_STAGE {
        let mine = e.by_stage.get(&kind).copied().unwrap_or(0);
        let theirs = set.programs_by_kind.get(&kind).copied().unwrap_or(0);
        let _ = writeln!(s, "- programs of stage {kind}: scan {mine} / store tool {theirs} / expected {want}: {}", if mine == theirs && mine == want { "MATCH" } else { "DIFFERS" });
    }
    let extra: Vec<String> = e.by_stage.iter().filter(|(k, _)| !EXPECTED_BY_STAGE.iter().any(|x| x.0 == **k)).map(|(k, n)| format!("{k}={n}")).collect();
    let _ = writeln!(s, "- stage numbers outside 0..3 in the files: [{}]", extra.join(","));
    let store_distinct = set.stages.len() as u32;
    let _ = writeln!(s, "- distinct graphics stages: scan {} / store tool {store_distinct}: {}", e.distinct_gfx, if e.distinct_gfx == store_distinct { "MATCH" } else { "DIFFERS" });
    let _ = writeln!(s, "- distinct compute programs (by record id): {}", e.distinct_compute);
    let _ = writeln!(s, "- programs the store tool refuses at the file, by name: [{}]", e.refused.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","));
    let _ = writeln!(s, "- store tool's own file refusals: [{}]", set.refused.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","));
    let _ = writeln!(s, "- eboot-resident programs: NOT enumerated (the files hold none; the eboot's objects are not read by the store tool or by this scan)");
    let _ = writeln!(s, "\n## Scan\n");
    let _ = writeln!(s, "- programs scanned (distinct, with the refused ones): {} [{}]", e.progs.len(), per_tag.iter().map(|(k, n)| format!("{k}={n}")).collect::<Vec<_>>().join(","));
    let _ = writeln!(s, "- time: store tool's load {t_set:.1} s, enumeration {:.1} s, analysis {:.1} s, total {:.1} s ({} threads)", t_enum - t_set, t_scan - t_enum, t0.elapsed().as_secs_f64(), wholetool::threads());
    let _ = writeln!(s, "- shapes: {} (shapes.tsv)", shapes.len());
    let _ = writeln!(s, "- resource slots: {slot_total}, ambiguous: {slot_ambiguous} (a descriptor whose dwords come from more than one root, an unknown dword, or a table entry picked at run time); by stage and kind (slots, ambiguous): [{}]",
        slot_by.iter().map(|(k, (n, a))| format!("{k}={n}/{a}")).collect::<Vec<_>>().join(", "));
    let _ = writeln!(s, "- opcodes the decoder's tables name: {}; used by at least one program: {}; unused: {unused}; used but unnamed by the tables: {unnamed}", defined_ops().len(), defined_ops().len() - unused);
    let _ = writeln!(s, "- sample: {}", if stride > 1 { format!("EVERY {stride}th program (a timing sample, not the full scan)") } else { "none, every distinct program".to_string() });
    let _ = writeln!(s, "- CPU seconds by call, all threads: [{}]", PHASES.iter().zip(&PHASE_NS).map(|(n, t)| format!("{n}={:.1}", t.load(Ordering::Relaxed) as f64 / 1e9)).collect::<Vec<_>>().join(", "));
    let _ = writeln!(s, "- compute lowering ran: {}", if std::env::var("DS_COVSCAN_LOWER").is_ok_and(|v| v == "0") { "no (DS_COVSCAN_LOWER=0)" } else { "yes" });
    let _ = writeln!(s, "\n## Top shapes by programs\n");
    for (name, (n, _)) in shape_rows.iter().take(30) {
        let _ = writeln!(s, "- {name}: {n}");
    }
    std::fs::write(out_dir.join("summary.md"), &s).map_err(|x| x.to_string())?;
    Ok(s)
}

/// The scan over the game's files. Ignored: it reads the game folder (`DS_COVSCAN_GAME`) and writes a new folder
/// (`DS_COVSCAN_OUT`).
#[test]
#[ignore = "reads the game's files named by DS_COVSCAN_GAME and writes the new folder DS_COVSCAN_OUT"]
fn covscan() {
    let game = std::env::var("DS_COVSCAN_GAME").expect("DS_COVSCAN_GAME names the game folder");
    let out = std::env::var("DS_COVSCAN_OUT").expect("DS_COVSCAN_OUT names a new output folder");
    let summary = run(Path::new(&game), Path::new(&out)).unwrap();
    println!("{summary}");
}

#[cfg(test)]
mod tests {
    use super::*;
    use rdna::analysis::Resource;

    fn resource(dwords: Vec<Prov>) -> Resource {
        Resource {
            kind: ResKind::Buffer, dwords, written: false, read: true, formatted: false, atomic: false, table: None, extent: None,
            proven_extent: None, proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false,
        }
    }

    #[test]
    fn a_descriptor_from_two_roots_or_an_unresolved_one_is_ambiguous_and_one_pointer_block_is_not() {
        let user = Ptr::User(4);
        let block = resource((0..4).map(|k| Prov::Mem(user.clone(), 16 + 4 * k)).collect());
        assert_eq!(source_of(&block, true), ("mem_block", "user4".to_string(), false));
        let regs = resource((4..8).map(Prov::User).collect());
        assert_eq!(source_of(&regs, false), ("user_regs", "user".to_string(), false));
        let mixed = resource(vec![Prov::Mem(Ptr::User(4), 0), Prov::Mem(Ptr::User(6), 4), Prov::Const(0), Prov::Const(0)]);
        assert_eq!(source_of(&mixed, false).0, "mixed");
        assert!(source_of(&mixed, false).2);
        let table = resource(vec![Prov::Table(0x40, 0), Prov::Table(0x40, 1)]);
        assert_eq!(source_of(&table, false).0, "table_entry");
        assert!(source_of(&table, false).2);
        let unknown = resource(vec![Prov::Unknown, Prov::Const(1)]);
        assert!(source_of(&unknown, false).2);
        // A pointer plus constants (a V# made from a base address) is one root: not ambiguous.
        let built = resource(vec![Prov::PtrLo(Ptr::User(2), 0), Prov::PtrHi(Ptr::User(2), 0), Prov::Const(0xffff), Prov::Const(0x1000)]);
        assert_eq!(source_of(&built, false), ("ptr_arith", "user2".to_string(), false));
    }

    #[test]
    fn the_plan_errors_are_named_without_their_numbers() {
        assert_eq!(plan_error_name("resource 3 (Image) has unresolvable descriptor dwords [Unknown]"), "plan_error:unresolvable_descriptor_dwords:Image");
        assert_eq!(plan_error_name("0x40: s_load with unresolvable address"), "plan_error:s_load_unresolvable_address");
    }

    #[test]
    fn a_one_instruction_program_counts_its_opcode_and_has_no_slots() {
        let mut out = Out::default();
        // s_endpgm (RDNA 2 ISA, SOPP opcode 1).
        let insts = code_shapes(&[0xBF81_0000], 0, 0, None, "cs", &mut out).unwrap();
        assert_eq!(insts.len(), 1);
        assert_eq!(out.ops.get(&(Enc::Sopp as u8, 1)), Some(&1));
        assert!(out.slots.is_empty() && out.shapes.is_empty());
        let mut bad = Out::default();
        assert!(code_shapes(&[0xF000_0000], 0, 0, None, "cs", &mut bad).is_none());
        assert!(bad.shapes.contains("cs/decode:code_undecodable"));
    }

    #[test]
    fn the_defined_opcodes_include_the_end_of_program_and_the_rows_list_the_unused_ones_with_zero() {
        let defined = defined_ops();
        assert!(defined.iter().any(|&(e, o, n)| e == Enc::Sopp as u8 && o == 1 && n == "s_endpgm"));
        let mut used = BTreeMap::new();
        used.insert((Enc::Sopp as u8, 1u16), (2u64, 5u64));
        let (rows, unused, unnamed) = opcode_rows(&used);
        assert_eq!(unnamed, 0);
        assert_eq!(unused, defined.len() - 1);
        assert!(rows.iter().any(|r| r.2 == "s_endpgm" && r.3 == 2 && r.4 == 5));
        assert!(rows.iter().filter(|r| r.3 == 0).count() == unused);
    }
}
