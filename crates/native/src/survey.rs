//! The program survey: every program of the game's shader library, its
//! binding interface as crates/rdna's provenance analysis reads it, counted
//! by what the native program compiler (N3) must serve (NATIVE-DESIGN.md
//! section 3 and order step 1).
//!
//! Classes of a program's descriptors and scalar loads, by where their
//! dwords come from:
//! - `inline`: user data or constants (the command carries them);
//! - `chain`: memory at constant offsets behind pointers rooted in user data
//!   (resolvable when the command is recorded, so a resolved handle can
//!   reach the program as the CPU path's resolved words do now);
//! - `table`: an entry picked at a run-time offset (descriptor tables the
//!   program indexes itself: no record-time resolution);
//! - `unknown`: provenance the analysis could not follow.

use crate::shaderlib::{self, Bundle, Kind, Object, Origin};
use rdna::analysis::{Prov, Ptr, ResKind};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Where a descriptor's or load's dwords come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Source {
    Inline,
    Chain,
    Table,
    Unknown,
}

impl Source {
    pub fn name(self) -> &'static str {
        match self {
            Source::Inline => "inline",
            Source::Chain => "chain",
            Source::Table => "table",
            Source::Unknown => "unknown",
        }
    }
}

/// Depth of a pointer chain (loads through pointers loaded from memory).
fn ptr_depth(p: &Ptr) -> u32 {
    match p {
        Ptr::User(_) | Ptr::Pc(_) => 1,
        Ptr::Mem(q, _) => 1 + ptr_depth(q),
    }
}

/// The class of one dword's provenance, and its chain depth.
fn prov_source(p: &Prov) -> (Source, u32) {
    match p {
        Prov::User(_) | Prov::Const(_) => (Source::Inline, 0),
        Prov::Mem(ptr, _) | Prov::PtrLo(ptr, _) | Prov::PtrHi(ptr, _) => (Source::Chain, ptr_depth(ptr)),
        Prov::Table(..) => (Source::Table, 0),
        Prov::Unknown => (Source::Unknown, 0),
    }
}

/// The class of a whole descriptor: its worst dword (unknown > table >
/// chain > inline), and the deepest chain.
fn res_source(dwords: &[Prov]) -> (Source, u32) {
    let mut s = Source::Inline;
    let mut d = 0;
    for p in dwords {
        let (ps, pd) = prov_source(p);
        s = s.max(ps);
        d = d.max(pd);
    }
    (s, d)
}

/// One program's survey record.
#[derive(Clone, Debug, Default)]
pub struct Record {
    pub origin: Option<Origin>,
    pub kind: String,
    pub hash: u64,
    pub words: usize,
    pub insts: usize,
    pub wave64: bool,
    pub user_sgprs: u16,
    pub decode_error: Option<String>,
    /// Descriptors by (kind, class): count.
    pub resources: BTreeMap<(String, Source), u32>,
    /// Deepest pointer chain any descriptor or load is reached through.
    pub depth: u32,
    /// Scalar loads by class (data-only loads apart: `data_loads`).
    pub loads: BTreeMap<Source, u32>,
    pub data_loads: u32,
    pub plan_errors: Vec<String>,
    pub written_buffers: u32,
    pub formatted_buffers: u32,
    pub atomic_buffers: u32,
    pub storage_images: u32,
    /// Feature flags: name -> instruction count.
    pub features: BTreeMap<&'static str, u32>,
    pub lds_bytes: u32,
    pub scratch: u16,
    pub threads: [u32; 3],
}

impl Record {
    /// Whether every descriptor and scalar load resolves when the command
    /// is recorded (inline or chains): the resolved-handle model with
    /// nothing resolved inside the program.
    pub fn record_time(&self) -> bool {
        self.decode_error.is_none()
            && self.plan_errors.is_empty()
            && self.resources.keys().all(|(_, s)| matches!(s, Source::Inline | Source::Chain))
            && self.loads.keys().all(|s| matches!(s, Source::Inline | Source::Chain))
    }
    /// Whether every descriptor (V#, T#, S#, global base) resolves when the
    /// command is recorded: the program's own data loads, at constant or
    /// run-time offsets, read memory as they do on the hardware and need no
    /// resolution (only descriptors become native handles).
    pub fn handles_at_record(&self) -> bool {
        self.decode_error.is_none() && self.resources.keys().all(|(_, s)| matches!(s, Source::Inline | Source::Chain))
    }
    /// Scalar loads whose address the analysis could not follow.
    pub fn unknown_loads(&self) -> u32 {
        self.loads.get(&Source::Unknown).copied().unwrap_or(0)
    }
    /// Descriptors by kind (any class).
    pub fn count(&self, kind: &str) -> u32 {
        self.resources.iter().filter(|((k, _), _)| k == kind).map(|(_, n)| n).sum()
    }
    pub fn has(&self, f: &str) -> bool {
        self.features.get(f).is_some_and(|&n| n > 0)
    }
}

/// Instruction features the binding model and the code generation care about.
fn features(insts: &[rdna::Inst]) -> BTreeMap<&'static str, u32> {
    let mut f: BTreeMap<&'static str, u32> = BTreeMap::new();
    let mut add = |k: &'static str| *f.entry(k).or_insert(0) += 1;
    for i in insts {
        let n = i.name().unwrap_or("");
        if rdna::cross_lane(i) {
            add("cross_lane");
        }
        match i.enc {
            rdna::Enc::Ds => {
                if !matches!(n, "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32") {
                    add("lds");
                }
                if n.contains("add") || n.contains("min") || n.contains("max") || n.contains("cmpst") || n.contains("wrxchg") || n.contains("inc") || n.contains("dec") || n.contains("and") || n.contains("or") || n.contains("xor") {
                    if !n.starts_with("ds_read") && !n.starts_with("ds_write") {
                        add("lds_atomic");
                    }
                }
            }
            rdna::Enc::Mimg => {
                if n.contains("sample") || n.contains("gather") {
                    add("image_sample");
                } else if n.contains("store") || n.contains("atomic") {
                    add("image_store");
                } else {
                    add("image_load");
                }
            }
            rdna::Enc::Mubuf | rdna::Enc::Mtbuf => {
                if n.contains("atomic") {
                    add("buffer_atomic");
                } else if n.contains("store") {
                    add("buffer_store");
                } else {
                    add("buffer_load");
                }
                if n.contains("format") || i.enc == rdna::Enc::Mtbuf {
                    add("buffer_formatted");
                }
            }
            rdna::Enc::Global => add("global"),
            rdna::Enc::Flat => add("flat"),
            rdna::Enc::Scratch => add("scratch"),
            rdna::Enc::Exp => add("export"),
            rdna::Enc::Vintrp => add("interp"),
            rdna::Enc::Smem => add("scalar_load"),
            _ => {}
        }
        match n {
            "s_barrier" => add("barrier"),
            "s_sendmsg" | "s_sendmsghalt" => add("sendmsg"),
            "v_readlane_b32" | "v_readfirstlane_b32" => add("readlane"),
            "v_writelane_b32" => add("writelane"),
            "s_getpc_b64" => add("getpc"),
            "s_setpc_b64" | "s_swappc_b64" => add("indirect_jump"),
            _ => {}
        }
        if n.starts_with("s_cbranch") || n.starts_with("s_branch") {
            add("branch");
        }
        if n.contains("saveexec") || n.contains("wrexec") {
            add("exec_mask");
        }
        // A constant other than 0 or all lanes written to EXEC (lane 0
        // alone after a wave's reduction, say): a hardware-layout mask.
        if i.enc == rdna::Enc::Sop1 && matches!(n, "s_mov_b64" | "s_mov_b32") && matches!(i.sdst(), 126 | 127) {
            let s = i.ssrc0();
            let constant = matches!(s, 129..=192 | 194..=208) || (s == rdna::OP_LITERAL && i.lit.is_some_and(|l| l != 0 && l != u32::MAX));
            if constant {
                add("exec_const");
            }
        }
    }
    f
}

/// Surveys one program.
pub fn survey_program(origin: Option<Origin>, p: &shaderlib::Program) -> Record {
    let mut r = Record { origin, ..Default::default() };
    let Some(o) = Object::parse(&p.object) else {
        r.kind = "no-object".into();
        r.decode_error = Some("no shader object".into());
        return r;
    };
    let kind = o.kind();
    r.kind = kind.name();
    let start = o.program_offset().unwrap_or(0) as usize / 4;
    let code = p.code.get(start..).unwrap_or(&[]);
    r.user_sgprs = o.user_sgprs();
    r.lds_bytes = o.lds_bytes();
    r.scratch = o.scratch_dwords();
    if kind == Kind::Compute {
        r.threads = o.threads();
    }
    let insts = match rdna::decode_program(code) {
        Ok(v) => v,
        Err(e) => {
            r.decode_error = Some(e.0);
            r.words = code.len();
            r.hash = shaderlib::hash_words(code);
            return r;
        }
    };
    let end = insts.last().map(|l| (l.pc / 4 + l.len as u32) as usize).unwrap_or(0).min(code.len());
    let code = &code[..end];
    r.words = code.len();
    r.hash = shaderlib::hash_words(code);
    r.insts = insts.len();
    r.wave64 = !insts.iter().any(|i| i.name().is_some_and(|n| n.ends_with("_saveexec_b32") || n.ends_with("_wrexec_b32")));
    r.features = features(&insts);
    let plan = rdna::analysis::analyze(&insts, r.user_sgprs, kind.user_base());
    r.plan_errors = plan.errors.clone();
    for res in &plan.resources {
        let k = match res.kind {
            ResKind::Buffer => "buffer",
            ResKind::Image => "image",
            ResKind::Sampler => "sampler",
            ResKind::Global => "global",
            ResKind::ImageTable => "image_table",
        };
        let (s, d) = if res.kind == ResKind::ImageTable { (Source::Table, res_source(&res.dwords).1) } else { res_source(&res.dwords) };
        r.depth = r.depth.max(d);
        *r.resources.entry((k.to_string(), s)).or_insert(0) += 1;
        if res.kind == ResKind::Buffer {
            r.written_buffers += res.written as u32;
            r.formatted_buffers += res.formatted as u32;
            r.atomic_buffers += res.atomic as u32;
        }
        if res.kind == ResKind::Image && res.written {
            r.storage_images += 1;
        }
    }
    for (i, l) in plan.loads.iter().enumerate() {
        let d = ptr_depth(&l.ptr);
        r.depth = r.depth.max(d);
        if plan.load_data.get(i).copied().unwrap_or(false) {
            r.data_loads += 1;
        }
        *r.loads.entry(Source::Chain).or_insert(0) += 1;
    }
    // Scalar loads the plan could not place (s_load / s_buffer_load
    // instructions with no plan entry and no table entry).
    let placed: HashSet<u32> = plan.inst_load.keys().copied().chain(plan.table_loads.keys().copied()).collect();
    for i in &insts {
        if i.enc == rdna::Enc::Smem && !placed.contains(&i.pc) && i.name().is_some_and(|n| n.starts_with("s_load") || n.starts_with("s_buffer_load")) {
            *r.loads.entry(Source::Unknown).or_insert(0) += 1;
        }
    }
    if !plan.table_loads.is_empty() {
        *r.loads.entry(Source::Table).or_insert(0) += plan.table_loads.len() as u32;
    }
    r
}

/// The survey of the whole library: one record per distinct program (by
/// code hash and kind; the first bundle that holds it names its origin),
/// how many bundle entries repeat it, and the files that did not read.
pub struct Survey {
    pub records: Vec<Record>,
    pub entries: usize,
    pub bundles: usize,
    pub repeats: HashMap<u64, u32>,
    pub bad_files: Vec<(String, String)>,
    /// Bundle entry stage words seen, by object kind.
    pub stage_words: BTreeMap<(String, u32), u32>,
}

pub fn survey_library(bundles: &[Bundle], bad_files: Vec<(String, String)>) -> Survey {
    let mut seen: HashMap<(u64, String), usize> = HashMap::new();
    let mut records = Vec::new();
    let mut repeats: HashMap<u64, u32> = HashMap::new();
    let mut entries = 0;
    let mut stage_words = BTreeMap::new();
    for b in bundles {
        for p in &b.programs {
            entries += 1;
            let r = survey_program(Some(b.origin), p);
            *stage_words.entry((r.kind.clone(), p.stage)).or_insert(0) += 1;
            let key = (r.hash, r.kind.clone());
            *repeats.entry(r.hash).or_insert(0) += 1;
            if seen.contains_key(&key) {
                continue;
            }
            seen.insert(key, records.len());
            records.push(r);
        }
    }
    Survey { records, entries, bundles: bundles.len(), repeats, bad_files, stage_words }
}

/// Percent with one decimal.
fn pct(a: usize, b: usize) -> String {
    if b == 0 { "-".into() } else { format!("{:.1}%", 100.0 * a as f64 / b as f64) }
}

/// The survey's summary as text: by origin and kind, the programs, their
/// sizes, the binding classes and features.
pub fn report(s: &Survey) -> String {
    use std::fmt::Write;
    let mut t = String::new();
    let _ = writeln!(t, "native program survey: {} bundles, {} program entries, {} distinct programs (by code and kind), {} files unread", s.bundles, s.entries, s.records.len(), s.bad_files.len());
    for (f, e) in s.bad_files.iter().take(8) {
        let _ = writeln!(t, "  unread: {f}: {e}");
    }
    let _ = writeln!(t, "bundle stage words by object kind: {}", s.stage_words.iter().map(|((k, w), n)| format!("{k}/{w} {n}")).collect::<Vec<_>>().join(", "));
    let mut groups: BTreeMap<(String, String), Vec<&Record>> = BTreeMap::new();
    for r in &s.records {
        groups.entry((r.origin.map(|o| o.name()).unwrap_or("?").to_string(), r.kind.clone())).or_default().push(r);
        groups.entry(("all".into(), r.kind.clone())).or_default().push(r);
    }
    for ((origin, kind), v) in &groups {
        let n = v.len();
        let decoded: Vec<&&Record> = v.iter().filter(|r| r.decode_error.is_none()).collect();
        let mut sizes: Vec<usize> = decoded.iter().map(|r| r.insts).collect();
        sizes.sort_unstable();
        let q = |f: f64| sizes.get(((sizes.len() as f64 - 1.0) * f).round() as usize).copied().unwrap_or(0);
        let rt = v.iter().filter(|r| r.record_time()).count();
        let _ = writeln!(t, "\n{origin} {kind}: {n} programs, {} decode errors, {} with plan errors; instructions p50 {} p90 {} p99 {} max {}; wave64 {}", n - decoded.len(), v.iter().filter(|r| !r.plan_errors.is_empty()).count(), q(0.5), q(0.9), q(0.99), sizes.last().copied().unwrap_or(0), pct(decoded.iter().filter(|r| r.wave64).count(), decoded.len()));
        let _ = writeln!(t, "  resolvable when recorded (inline and chains only): {rt} ({})", pct(rt, n));
        let hr = v.iter().filter(|r| r.handles_at_record()).count();
        let hr_clean = v.iter().filter(|r| r.handles_at_record() && r.unknown_loads() == 0).count();
        let tables = v.iter().filter(|r| r.resources.keys().any(|(k, _)| k == "image_table")).count();
        let unk = v.iter().filter(|r| r.unknown_loads() > 0 || r.resources.keys().any(|(_, s)| *s == Source::Unknown)).count();
        let _ = writeln!(t, "  every descriptor a handle at record time: {hr} ({}), and no load the analysis lost: {hr_clean} ({}); with T# tables at run-time offsets {tables}, with lost loads or descriptors {unk}", pct(hr, n), pct(hr_clean, n));
        let q2 = |mut x: Vec<u32>, f: f64| -> u32 {
            x.sort_unstable();
            x.get(((x.len() as f64 - 1.0) * f).round() as usize).copied().unwrap_or(0)
        };
        let per = |k: &str| v.iter().map(|r| r.count(k)).collect::<Vec<u32>>();
        let _ = writeln!(t, "  handles a program needs (p50/p90/max): images {}/{}/{}, samplers {}/{}/{}, buffers {}/{}/{}, global bases {}/{}/{}", q2(per("image"), 0.5), q2(per("image"), 0.9), q2(per("image"), 1.0), q2(per("sampler"), 0.5), q2(per("sampler"), 0.9), q2(per("sampler"), 1.0), q2(per("buffer"), 0.5), q2(per("buffer"), 0.9), q2(per("buffer"), 1.0), q2(per("global"), 0.5), q2(per("global"), 0.9), q2(per("global"), 1.0));
        let mut res: BTreeMap<(String, Source), (u32, u32)> = BTreeMap::new();
        for r in v.iter() {
            for (k, c) in &r.resources {
                let e = res.entry(k.clone()).or_insert((0, 0));
                e.0 += c;
                e.1 += 1;
            }
        }
        let _ = writeln!(t, "  descriptors (kind/class: count in programs): {}", res.iter().map(|((k, s), (c, p))| format!("{k}/{} {c} in {p}", s.name())).collect::<Vec<_>>().join(", "));
        let mut loads: BTreeMap<Source, (u32, u32)> = BTreeMap::new();
        for r in v.iter() {
            for (k, c) in &r.loads {
                let e = loads.entry(*k).or_insert((0, 0));
                e.0 += c;
                e.1 += 1;
            }
        }
        let data: u32 = v.iter().map(|r| r.data_loads).sum();
        let _ = writeln!(t, "  scalar loads (class: count in programs): {}; data-only {data}", loads.iter().map(|(s, (c, p))| format!("{} {c} in {p}", s.name())).collect::<Vec<_>>().join(", "));
        let mut depth: BTreeMap<u32, u32> = BTreeMap::new();
        for r in v.iter() {
            *depth.entry(r.depth).or_insert(0) += 1;
        }
        let _ = writeln!(t, "  deepest pointer chain (depth: programs): {}", depth.iter().map(|(d, c)| format!("{d}: {c}")).collect::<Vec<_>>().join(", "));
        let mut feats: BTreeMap<&str, u32> = BTreeMap::new();
        for r in v.iter() {
            for (k, c) in &r.features {
                if *c > 0 {
                    *feats.entry(k).or_insert(0) += 1;
                }
            }
        }
        let _ = writeln!(t, "  programs using: {}", feats.iter().map(|(k, c)| format!("{k} {c}")).collect::<Vec<_>>().join(", "));
        let wb: u32 = v.iter().map(|r| (r.written_buffers > 0) as u32).sum();
        let fb: u32 = v.iter().map(|r| (r.formatted_buffers > 0) as u32).sum();
        let ab: u32 = v.iter().map(|r| (r.atomic_buffers > 0) as u32).sum();
        let si: u32 = v.iter().map(|r| (r.storage_images > 0) as u32).sum();
        let _ = writeln!(t, "  programs with written buffers {wb}, formatted buffers {fb}, buffer atomics {ab}, storage images {si}; with LDS allocated {}, scratch {}", v.iter().filter(|r| r.lds_bytes > 0).count(), v.iter().filter(|r| r.scratch > 0).count());
        let mut errs: BTreeMap<String, u32> = BTreeMap::new();
        for r in v.iter() {
            for e in &r.plan_errors {
                let k: String = e.chars().take(60).collect();
                *errs.entry(k).or_insert(0) += 1;
            }
            if let Some(e) = &r.decode_error {
                let k: String = format!("decode: {}", e.chars().take(52).collect::<String>());
                *errs.entry(k).or_insert(0) += 1;
            }
        }
        let mut ev: Vec<(String, u32)> = errs.into_iter().collect();
        ev.sort_by(|a, b| b.1.cmp(&a.1));
        if !ev.is_empty() {
            let _ = writeln!(t, "  problems: {}", ev.iter().take(6).map(|(k, c)| format!("{c}x {k}")).collect::<Vec<_>>().join(" | "));
        }
    }
    t
}

/// One line per program (for local-data: the programs' facts are the
/// game's).
pub fn program_lines(s: &Survey) -> String {
    use std::fmt::Write;
    let mut t = String::new();
    for r in &s.records {
        let res: Vec<String> = r.resources.iter().map(|((k, c), n)| format!("{k}/{}x{n}", c.name())).collect();
        let loads: Vec<String> = r.loads.iter().map(|(c, n)| format!("{}x{n}", c.name())).collect();
        let feats: Vec<String> = r.features.iter().map(|(k, n)| format!("{k}={n}")).collect();
        let _ = writeln!(
            t,
            "{:016x} {} {} words={} insts={} wave64={} user={} rt={} depth={} res=[{}] loads=[{}] data={} lds={} scratch={} feats=[{}]{}{}",
            r.hash,
            r.origin.map(|o| o.name()).unwrap_or("?"),
            r.kind,
            r.words,
            r.insts,
            r.wave64,
            r.user_sgprs,
            r.record_time(),
            r.depth,
            res.join(" "),
            loads.join(" "),
            r.data_loads,
            r.lds_bytes,
            r.scratch,
            feats.join(" "),
            r.decode_error.as_ref().map(|e| format!(" decode_error={e}")).unwrap_or_default(),
            if r.plan_errors.is_empty() { String::new() } else { format!(" plan_errors={}", r.plan_errors.join(" / ")) },
        );
    }
    t
}
