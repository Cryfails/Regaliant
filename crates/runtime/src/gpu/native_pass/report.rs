use std::fmt::Write;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use parking_lot::Mutex;

use crate::gpu::{cp, exec, flightrec, tune};
use crate::patch::hook_stack;

use super::cost::{self, Group, TickPair, reader as reader_cost};
use super::direct::work;
use super::draw_sites;
use super::members::{self, Sample};
use super::{oldcore, price, readers};
use super::span::{Reject, WRITER_SITES, WRITER_SOURCES, WriterSite};

#[path = "wholepass.rs"]
pub(in crate::gpu) mod wholepass;

const SHORT_INTERVALS: usize = 8;
pub(super) const LONG_INTERVALS: usize = 128;
const MAX_BOUNDARIES: usize = LONG_INTERVALS + 3;
const CUT_SLOTS: usize = MAX_BOUNDARIES.next_power_of_two();
const UPLOADS: usize = 8;
const PIPELINES: usize = 9;
const FAMILY_DRAW: usize = 10;
const FAMILY_DISPATCH: usize = 11;
const FIXED_CUT: usize = 12;
static FAMILY_DECODED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(super) fn note_family_decode(draw: bool) {
    FAMILY_DECODED[usize::from(!draw)].fetch_add(1, Ordering::Relaxed);
}
static UPLOAD_COUNT: AtomicU64 = AtomicU64::new(0);
static PIPELINE_COUNT: AtomicU64 = AtomicU64::new(0);

/// Texture uploads and recorded guest-to-device buffer copy regions.
#[inline]
pub(in crate::gpu) fn note_uploads(count: u64) {
    if timing_armed() {
        UPLOAD_COUNT.fetch_add(count, Ordering::Relaxed);
    }
}

/// Guest graphics and compute pipelines, including store-only precompiles.
#[inline]
pub(in crate::gpu) fn note_pipeline() {
    if timing_armed() {
        PIPELINE_COUNT.fetch_add(1, Ordering::Relaxed);
    }
}
const COST_CUT: usize = FIXED_CUT + super::span::COUNTERS;
const CUT_FIELDS: usize = COST_CUT + cost::FIELDS;

static NEXT_EPOCH: AtomicU64 = AtomicU64::new(1);
const HANDOVER_WINDOW: u64 = 1 << 63;
const NO_LEGACY_TIMING: u64 = 1 << 62;
const EPOCH_NUMBER: u64 = u32::MAX as u64;
static EPOCH: AtomicU64 = AtomicU64::new(0);
static FIRST: AtomicU64 = AtomicU64::new(0);
static LAST: AtomicU64 = AtomicU64::new(0);
// The epoch and rate travel with the ordinal so a hook from a retired
// window cannot consume an ordinal or change the counts in its replacement.
const ORDINAL_BITS: u32 = 25;
const ORDINAL_MASK: u64 = (1 << ORDINAL_BITS) - 1;
const RATE_MASK: u64 = 0x7f;
static WALK_ORDER: AtomicU64 = AtomicU64::new(0);
// Count matched exits against their entry epoch, including exits after b8.
const WALK_COUNT_BITS: u32 = 16;
const WALK_COUNT_MASK: u64 = (1 << WALK_COUNT_BITS) - 1;
static WALK_BALANCE: AtomicU64 = AtomicU64::new(0);
static WALK_CLOSE_EPOCH_MISMATCH: AtomicU64 = AtomicU64::new(0);
// Keep late settlement on its entry epoch. Each cell counts affected
// walk/site pairs, including a distinct source at that site only once.
const LATE_STRIDE: usize = WRITER_SOURCES.len() + 3;
const LATE_FIELDS: usize = WRITER_SITES.len() * LATE_STRIDE;
static LATE: [AtomicU64; LATE_FIELDS] = [const { AtomicU64::new(0) }; LATE_FIELDS];

fn record_late(
    counts: &[AtomicU64; LATE_FIELDS], epoch: u64, site: WriterSite, sources: u8, error: Option<Reject>,
) {
    let base = (site as usize) * LATE_STRIDE;
    let bump = |i: usize| {
        let _ = counts[base + i].fetch_update(Ordering::Relaxed, Ordering::Relaxed, |word| {
            (word >> 32 == epoch && word as u32 != u32::MAX).then(|| word + 1)
        });
    };
    if sources != 0 {
        bump(0);
        let mut bits = sources;
        while bits != 0 {
            bump(1 + bits.trailing_zeros() as usize);
            bits &= bits - 1;
        }
    }
    match error {
        Some(Reject::LateFill) => bump(LATE_STRIDE - 2),
        Some(Reject::WriterGap) => bump(LATE_STRIDE - 1),
        _ => {}
    }
}

pub(super) fn note_late(epoch: u64, site: WriterSite, sources: u8, error: Option<Reject>) {
    if epoch != 0 && (sources != 0 || error.is_some()) {
        record_late(&LATE, epoch, site, sources, error);
    }
}

fn render_late(out: &mut String, label: &str, epoch: u64) {
    let counts: [u64; LATE_FIELDS] = std::array::from_fn(|i| {
        let word = LATE[i].load(Ordering::Relaxed);
        if word >> 32 == epoch { u64::from(word as u32) } else { 0 }
    });
    let sum = |i| counts.iter().skip(i).step_by(LATE_STRIDE).sum::<u64>();
    let _ = write!(out, "NPASS LATE label={label} unit=walk_scan");
    for (site, name) in WRITER_SITES.iter().enumerate() {
        let base = site * LATE_STRIDE;
        let _ = write!(out, " site_{name}={} unknown_{name}={} gap_{name}={}",
            counts[base], counts[base + LATE_STRIDE - 2], counts[base + LATE_STRIDE - 1]);
    }
    let _ = write!(out, " payload={}", sum(3) + sum(4));
    for (i, name) in WRITER_SOURCES.iter().enumerate() {
        let _ = write!(out, " {name}={}", sum(i + 1));
        for (site, site_name) in WRITER_SITES.iter().enumerate() {
            let _ = write!(out, " {site_name}_{name}={}", counts[site * LATE_STRIDE + i + 1]);
        }
    }
    out.push('\n');
}

static CUTS: OnceLock<Box<[flightrec::MeasurementSlot<CUT_FIELDS>]>> = OnceLock::new();

struct Window {
    shader_work: work::Snapshot,
    oldcore: Option<std::sync::Arc<oldcore::Counters>>,
    w2: Option<std::sync::Arc<super::rres_w2::Score>>,
    c3: Option<std::sync::Arc<super::packet::c3::Score>>,
    meter_edges: bool,
    label: &'static str,
    epoch: u64,
    level: u64,
    rcs: u64,
    sample: u64,
    reader_capture: bool,
    seal_order: bool,
    lower_draw: bool,
    reader_proof: bool,
    draw_sites: bool,
    options: ArmOptions,
    reader_disables: &'static [u64],
    tsc_pair_ticks: f64,
    intervals: usize,
    pair_ticks: f64,
    price: Option<&'static price::Bank>,
    handover: Option<std::sync::Arc<super::handover::Score>>,
    origin: Option<(u64, u64)>,
    wholepass: Option<Arc<wholepass::Recorder>>,
}

#[derive(Default)]
struct Control {
    active: Option<Window>,
    result: Option<String>,
    oldcore_price: oldcore::Price,
    clip_stamp_replay: u64,
    wholepass: Option<Box<wholepass_report::Proof>>,
}

static CONTROL: Mutex<Control> = Mutex::new(Control {
    active: None,
    result: None,
    oldcore_price: oldcore::Price { base: None, matched: None },
    clip_stamp_replay: 0,
    wholepass: None,
});

/// Replay publishes its active flag before taking this lock. An arm that already passed
/// the replay check finishes here before replay stops its stamp and enqueues any work.
pub(in crate::gpu) fn stop_stamp_for_replay() {
    let _control = CONTROL.lock();
    super::clip::stamp::stop();
}

/// The armed window's epoch (0: none), for `gpu::native_frame`, which counts its own flips.
#[inline]
pub(crate) fn armed_epoch() -> u64 {
    if super::diagnostic_host::VALIDATION_BUILD { EPOCH.load(Ordering::Acquire) & EPOCH_NUMBER } else { 0 }
}

/// The armed window: its epoch, label and length in flips (`gpu::native_frame` reports its NFRAME rows for it).
pub(crate) fn armed_window() -> Option<(u64, &'static str, usize)> {
    if !super::diagnostic_host::VALIDATION_BUILD { return None; }
    CONTROL.lock().active.as_ref().map(|window| (window.epoch, window.label, window.intervals))
}

// The runner's control commands run outside the CP and display threads.
pub(crate) fn reset() -> Result<(), &'static str> {
    if super::shadow_requested() { return Err(SHADOW_ONLY); }
    require_measurement()?;
    let mut control = CONTROL.lock();
    hook_stack::stop();
    price::stop();
    oldcore::stop();
    cost::stop_diversions();
    super::statefn::stop();
    draw_sites::stop();
    super::spotcap::stop();
    super::span::fam2::rows::stop();
    readers::stop();
    super::order::stop();
    super::setters::stop();
    super::setters::streamout_stop();
    reader_cost::stop();
    super::packet::stop();
    super::direct::counts::arm_keys(false);
    super::direct::counts::words_cmp::arm(false);
    super::clip::stamp::stop();
    super::handover::set_clip_init(false);
    super::rres_w2::stop();
    super::witness::lower_draw::arm(0);
    EPOCH.store(0, Ordering::Release);
    WALK_ORDER.store(0, Ordering::Relaxed);
    WALK_BALANCE.store(0, Ordering::Relaxed);
    if control.active.as_ref().is_some_and(|window| rres_label(window.label)) {
        super::rres_w::discard_ranges();
    }
    wholepass::OLD_DRAW_ARMED.store(false, Ordering::Relaxed);
    super::packet::whole::set_armed(false, 0, 0);
    if let Some(window) = control.active.take() {
        control.wholepass = None;
        if let Some(recorder) = window.wholepass { recorder.seal(); }
    }
    super::span::reset();
    Ok(())
}

fn arm_settings(label: &str) -> Option<(&'static str, u64, u64, u64, bool, &'static [u64])> {
    Some(match label {
        "X" => ("X", 0, 0, 8, false, readers::DEFAULT_OFF),
        "S" => ("S", 3, 0, 0, false, readers::DEFAULT_OFF),
        "A" => ("A", 0, 0, 8, false, readers::DEFAULT_OFF),
        "H" => ("H", 1, 0, 0, false, readers::DEFAULT_OFF),
        "E1" => ("E1", 1, 0, 0, false, readers::DEFAULT_OFF),
        "A2" => ("A2", 0, 0, 8, false, readers::DEFAULT_OFF),
        "K" => ("K", 1, 0, 1, false, readers::DEFAULT_OFF),
        "K2" => ("K2", 1, 0, 1, false, readers::DEFAULT_OFF),
        "K2T" => ("K2T", 1, 0, 1, false, readers::DEFAULT_OFF),
        "IA" => ("IA", 1, 0, 1, false, readers::DEFAULT_OFF),
        "IA2" => ("IA2", 1, 0, 1, false, readers::DEFAULT_OFF),
        "N" => ("N", 1, 0, 1, false, readers::DEFAULT_OFF),
        "U" => ("U", 1, 0, 1, false, readers::DEFAULT_OFF),
        "F" => ("F", 1, 0, 1, false, readers::DEFAULT_OFF),
        "R" => ("R", 1, 0, 1, false, readers::DEFAULT_OFF),
        "W" => ("W", 1, 0, 1, false, readers::DEFAULT_OFF),
        "W0" => ("W0", 1, 0, 1, false, readers::DEFAULT_OFF),
        "W2" => ("W2", 1, 0, 1, false, readers::DEFAULT_OFF),
        "TM" => ("TM", 1, 0, 1, false, readers::DEFAULT_OFF),
        "T" => ("T", 1, 0, 1, false, readers::DEFAULT_OFF),
        "L" => ("L", 1, 0, 8, true, readers::DEFAULT_OFF),
        "A3" => ("A3", 0, 0, 8, false, readers::DEFAULT_OFF),
        "P" => ("P", 1, 2, 8, false, readers::DEFAULT_OFF),
        "A4" => ("A4", 0, 0, 8, false, readers::DEFAULT_OFF),
        "O1" => ("O1", 0, 0, 8, false, readers::DEFAULT_OFF),
        "O2" => ("O2", 0, 0, 8, false, readers::DEFAULT_OFF),
        "O3" => ("O3", 0, 0, 8, false, readers::DEFAULT_OFF),
        _ => return None,
    })
}

fn rres_label(label: &str) -> bool { matches!(label, "W" | "W0") }

fn identity_control(label: &str) -> bool { matches!(label, "IA" | "IA2") }

fn c3_label(label: &str) -> bool { matches!(label, "N" | "U" | "F") }

pub(super) fn packet_only_label(label: &str) -> bool {
    matches!(label, "K" | "K2" | "K2T" | "R" | "W2") || rres_label(label) || c3_label(label) || identity_control(label)
}

fn packet_label(label: &str) -> bool { packet_only_label(label) || label == "L" }

fn arm_intervals(intervals: &str) -> Result<usize, &'static str> {
    match intervals {
        "8" => Ok(SHORT_INTERVALS),
        "32" => Ok(32),
        "128" => Ok(LONG_INTERVALS),
        _ => Err(USAGE),
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ArmOptions {
    seal_order: bool,
    cull_join: Option<bool>,
    lower_draw: bool,
    fam2_rows: bool,
    draw_sites: bool,
    reader_proof: bool,
    setters: bool,
    preset_hook: bool,
    armed_ro_reads: bool,
    refuse_armed: bool,
    site_timers: bool,
    legacy_reads: bool,
    witness_b: bool,
    w0_sync_cause: bool,
    c2w: bool,
    c2_fault: bool,
    c3_stop_trace: bool,
    member_ids: bool,
    whole_pass: bool,
    /// C2_WORDS_CMP, old side: the draw hook records each member's SGPR words (native_emit=2 only).
    words_cmp: bool,
    clip_check: bool,
    clip_hooks: bool,
    clip_stamp: bool,
    clip_stamp_audit: bool,
    clip_stamp_diag: bool,
    viewport_hooks: bool,
    view: Option<u32>,
    oldcore_time: oldcore::Mode,
    oldcore_fail: bool,
}

impl ArmOptions {
    fn cull_enabled(self) -> bool {
        self.cull_join.unwrap_or(self.seal_order)
    }

    fn parse<'a>(words: impl IntoIterator<Item = &'a str>) -> Result<Self, &'static str> {
        let mut options = Self::default();
        for word in words {
            match word {
                "seal_order=0" | "seal_order=1" => options.seal_order = word.ends_with('1'),
                "cull_join=0" | "cull_join=1" => options.cull_join = Some(word.ends_with('1')),
                "lower_draw" => options.lower_draw = true,
                "fam2_rows" => options.fam2_rows = true,
                "draw_sites=0" | "draw_sites=1" => options.draw_sites = word.ends_with('1'),
                "reader_proof=0" | "reader_proof=1" => options.reader_proof = word.ends_with('1'),
                "setters" => options.setters = true,
                "preset_hook" => options.preset_hook = true,
                "armed_ro_reads" => options.armed_ro_reads = true,
                "refuse_armed" => options.refuse_armed = true,
                "site_timers" => options.site_timers = true,
                "legacy_reads" => options.legacy_reads = true,
                "witness_b" => options.witness_b = true,
                "w0_sync_cause=1" => options.w0_sync_cause = true,
                "c3_stop_trace" => options.c3_stop_trace = true,
                "member_ids" => options.member_ids = true,
                "whole_pass" => options.whole_pass = true,
                "words_cmp" => options.words_cmp = true,
                "native_emit=2" | "native_emit=4" => {
                    if options.c2w { return Err(USAGE); }
                    options.c2w = true;
                    options.c2_fault = word.ends_with('4');
                }
                "clip_check" => options.clip_check = true,
                "clip_hooks" => options.clip_hooks = true,
                "clip_stamp" => options.clip_stamp = true,
                "clip_stamp_audit" => options.clip_stamp_audit = true,
                "clip_stamp_diag" => options.clip_stamp_diag = true,
                "viewport_hooks" => options.viewport_hooks = true,
                "oldcore_time=match" => options.oldcore_time = oldcore::Mode::Match,
                "oldcore_time=timed" => options.oldcore_time = oldcore::Mode::Timed,
                "oldcore_fail=1" => options.oldcore_fail = true,
                word if word.starts_with("view=") => {
                    options.view = Some(word[5..].parse().map_err(|_| USAGE)?);
                }
                _ => return Err(USAGE),
            }
        }
        Ok(options)
    }

    fn packet_options(mut self, label: &str) -> Result<Self, &'static str> {
        if self.w0_sync_cause && label != "W0" { return Err(USAGE); }
        if (self.preset_hook || self.armed_ro_reads || self.site_timers || self.legacy_reads
            || self.witness_b || self.clip_check || self.clip_hooks || self.clip_stamp || self.clip_stamp_audit || self.clip_stamp_diag || self.viewport_hooks)
            && !packet_label(label) { return Err(USAGE); }
        if self.clip_stamp && !self.clip_hooks { return Err("clip_stamp requires clip_hooks"); }
        if self.clip_stamp_audit && !self.clip_stamp { return Err("clip_stamp_audit requires clip_stamp"); }
        if self.clip_stamp_diag && !self.clip_stamp { return Err("clip_stamp_diag requires clip_stamp"); }
        if self.refuse_armed && (label != "K" || self.armed_ro_reads) { return Err(USAGE); }
        if self.c2w && (!c3_label(label) || self.legacy_reads) { return Err(USAGE); }
        if self.c2_fault != (label == "F") { return Err(USAGE); }
        if self.words_cmp && !(self.c2w && !self.c2_fault) { return Err(USAGE); }
        if c3_label(label) && !(self.c2w && self.preset_hook) { return Err(USAGE); }
        if self.c3_stop_trace && (!c3_label(label) || self.site_timers) { return Err(USAGE); }
        if identity_control(label) && !(self.member_ids && self.preset_hook) { return Err(USAGE); }
        if self.member_ids && !(identity_control(label) || matches!(label, "N" | "U")) { return Err(USAGE); }
        if self.whole_pass && !matches!(label, "A" | "A2" | "F") && !self.member_ids { return Err(USAGE); }
        self.whole_pass |= self.member_ids;
        if self.whole_pass && self.view.is_none() { return Err(USAGE); }
        self.armed_ro_reads = packet_label(label) && !self.refuse_armed;
        let expected_mode = match label {
            "TM" => oldcore::Mode::Match, "T" => oldcore::Mode::Timed, _ => oldcore::Mode::Off,
        };
        if self.oldcore_time != expected_mode { return Err(USAGE); }
        if self.oldcore_fail && expected_mode == oldcore::Mode::Off { return Err(USAGE); }
        Ok(self)
    }

    fn validate(self, level: u64, reader_capture: bool, intervals: usize) -> Result<(), &'static str> {
        if (self.seal_order || self.cull_join == Some(true)) && (!reader_capture || level != 1) {
            return Err("seal_order requires the level 1 reader arm");
        }
        if self.reader_proof && (level != 1 || reader_capture) {
            return Err("reader_proof requires a level-1 diagnostic arm with regular reader capture off");
        }
        if self.fam2_rows && level != 1 {
            return Err("npass arm fam2_rows needs a level 1 label and the row marker hooks");
        }
        if self.setters && level != 1 {
            return Err("npass arm setters needs a level 1 label");
        }
        if (level == 3 && intervals != SHORT_INTERVALS)
            || (self.lower_draw && !reader_capture) || (self.draw_sites && level != 1)
            || ((self.whole_pass || self.member_ids) && intervals != LONG_INTERVALS)
            || (self.c3_stop_trace && intervals != 32 && intervals != LONG_INTERVALS)
        {
            return Err(USAGE);
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn s2_c2_census_arm_defaults_off_and_rejects_fault_arm_outside_f() {
    assert!(!ArmOptions::parse([]).unwrap().c2w);
    for label in ["K", "K2"] {
        assert!(ArmOptions::parse(["native_emit=2", "preset_hook"]).unwrap().packet_options(label).is_err());
    }
    assert!(ArmOptions::parse(["native_emit=2", "preset_hook"]).unwrap().packet_options("N").is_ok());
    assert!(ArmOptions::parse(["native_emit=4", "preset_hook"]).unwrap().packet_options("N").is_err());
    assert!(ArmOptions::parse(["native_emit=4", "preset_hook"]).unwrap().packet_options("F").unwrap().c2_fault);
    assert!(ArmOptions::parse(["native_emit=2", "preset_hook"]).unwrap().packet_options("U").is_ok());
}

#[cfg(test)]
#[test]
fn c2w_28_words_cmp_defaults_off_and_arms_only_with_native_emit_2() {
    assert!(!ArmOptions::parse([]).unwrap().words_cmp);
    for words in [["native_emit=2", "preset_hook", "words_cmp"], ["words_cmp", "preset_hook", "native_emit=2"]] {
        let options = ArmOptions::parse(words).unwrap();
        for label in ["N", "U"] {
            assert!(options.packet_options(label).unwrap().words_cmp, "{label}");
        }
        // Not the fault arm, not a label outside N, U and F.
        assert!(options.packet_options("F").is_err());
        assert!(options.packet_options("K2").is_err());
    }
    assert!(ArmOptions::parse(["native_emit=4", "preset_hook", "words_cmp"]).unwrap().packet_options("F").is_err());
    assert!(ArmOptions::parse(["preset_hook", "words_cmp"]).unwrap().packet_options("K2").is_err());
    // The switch changes nothing else about the arm.
    let with = ArmOptions::parse(["native_emit=2", "preset_hook", "words_cmp"]).unwrap();
    let without = ArmOptions::parse(["native_emit=2", "preset_hook"]).unwrap();
    assert_eq!(ArmOptions { words_cmp: false, ..with }, without);
}

#[cfg(test)]
#[test]
fn c3_stop_trace_arms_for_n_u_f_at_32_or_128_without_site_timers() {
    let options = ArmOptions::parse(["native_emit=2", "preset_hook", "c3_stop_trace"]).unwrap();
    let fault = ArmOptions::parse(["native_emit=4", "preset_hook", "c3_stop_trace"]).unwrap();
    assert!(!ArmOptions::default().c3_stop_trace);
    for (label, options) in [("N", options), ("U", options), ("F", fault)] {
        let armed = options.packet_options(label).unwrap();
        assert!(armed.c3_stop_trace);
        for intervals in [32, LONG_INTERVALS] {
            assert!(armed.validate(1, false, intervals).is_ok(), "{label} {intervals}");
        }
        assert!(armed.validate(1, false, SHORT_INTERVALS).is_err(), "{label} 8");
        assert!(ArmOptions { site_timers: true, ..options }.packet_options(label).is_err(), "{label} site_timers");
    }
    for label in ["K", "K2", "A", "T", "TM", "L"] {
        assert!(options.packet_options(label).is_err(), "{label}");
    }
}

fn plan_requests_oldcore(plan: &str) -> bool {
    plan.lines().any(|line| {
        let Some(command) = line.trim().strip_prefix("print \"dsport-control: npass arm ")
            .and_then(|line| line.strip_suffix('"')) else { return false; };
        let mut words = command.split_ascii_whitespace();
        let (Some(label @ ("TM" | "T")), Some("128")) = (words.next(), words.next()) else { return false; };
        ArmOptions::parse(words).and_then(|options| options.packet_options(label)).is_ok()
    })
}

fn boot_requests_oldcore() -> bool {
    // The area runner selects its automation file at boot. A precedes the
    // TM/T commands, so read their explicit opt-in before arming the baseline.
    static REQUESTED: OnceLock<bool> = OnceLock::new();
    super::requested_at_boot() && *REQUESTED.get_or_init(|| {
        let devlog = crate::paths().runtime().join("devlog");
        let Ok(args) = std::fs::read_to_string(devlog.join("commandlineargs.txt")) else { return false; };
        let Some(file) = args.split_ascii_whitespace().find_map(|word| word.strip_prefix("+automate_loadfile=#/")) else { return false; };
        let path = std::path::Path::new(file);
        let mut components = path.components();
        if !matches!((components.next(), components.next()), (Some(std::path::Component::Normal(_)), None)) {
            return false;
        }
        std::fs::read_to_string(devlog.join(path)).is_ok_and(|plan| plan_requests_oldcore(&plan))
    })
}

pub(crate) fn arm<'a>(
    label: &str, intervals: &str, words: impl IntoIterator<Item = &'a str>,
) -> Result<(), &'static str> {
    if super::shadow_requested() { return Err(SHADOW_ONLY); }
    arm_window(label, intervals, words, || [
        tune::native_pass(), tune::core2_rcs(), tune::core2(), tune::native_pass_sample(),
    ], |options| {
        if packet_label(label) && !super::packet::available() {
            return Err("packet capture requires DS_NATIVE_PASS_HOOKS=1 at startup");
        }
        if options.oldcore_time != oldcore::Mode::Off && !super::span::available() {
            return Err("old-core timing requires DS_NATIVE_PASS_HOOKS=1 at startup");
        }
        if (label == "L" || options.reader_proof) && readers::registry().is_none() {
            return Err("reader capture requires DS_NATIVE_PASS_HOOKS=1 at startup");
        }
        if options.draw_sites { draw_sites::require_hooks()?; }
        if options.clip_hooks && readers::registry().and_then(|registry| registry.clip_hook_image()).is_none() {
            return Err("clip_hooks requires DS_NPASS_CLIP_HOOKS=1 at startup");
        }
        if (options.clip_check && !options.clip_hooks || options.viewport_hooks)
            && readers::registry().and_then(|registry| registry.clip_image).is_none()
        {
            return Err("clip_check and viewport_hooks require DS_NPASS_7B=1 at startup");
        }
        if options.fam2_rows && !super::span::fam2::rows::ready() {
            return Err("npass arm fam2_rows needs a level 1 label and the row marker hooks");
        }
        Ok(())
    })
}

fn arm_window<'a>(
    label: &str, intervals: &str, words: impl IntoIterator<Item = &'a str>,
    current_tunes: impl FnOnce() -> [u64; 4],
    require_hooks: impl FnOnce(ArmOptions) -> Result<(), &'static str>,
) -> Result<(), &'static str> {
    let intervals = arm_intervals(intervals)?;
    let (label, level, rcs, sample, reader_capture, reader_disables) = arm_settings(label).ok_or(USAGE)?;
    if intervals == 32 && !c3_label(label) { return Err(USAGE); }
    let options = ArmOptions::parse(words)?.packet_options(label)?;
    options.validate(level, reader_capture, intervals)?;
    if options.whole_pass && !super::boot_request().prepare {
        return Err("whole_pass requires startup native-pass hooks");
    }
    require_measurement()?;
    let ArmOptions { lower_draw, fam2_rows, draw_sites, reader_proof, .. } = options;
    let seal_order = options.seal_order || options.cull_join == Some(true);
    let cull_join = options.cull_enabled();
    let reader_disables = match (seal_order, cull_join) {
        (true, true) => readers::ORDER_ON_DISABLES,
        (true, false) => readers::ORDER_ON_CULL_OFF,
        (false, true) => readers::CULL_ON_DISABLES,
        (false, false) => reader_disables,
    };
    let mut control = CONTROL.lock();
    let mut tunes = current_tunes();
    let packet = packet_label(label);
    let packet_only = packet_only_label(label);
    if packet_only && tunes[0..3] == [level, rcs, 0] { tunes[3] = 1; }
    let sample = if reader_capture && tunes[3] == 1 { 1 } else { sample };
    if tunes != [level, rcs, 0, sample] {
        return Err(
            "npass arm requires the label's native_pass, core2_rcs and native_pass_sample settings and core2=0",
        );
    }
    if control.active.is_some() {
        return Err("npass arm requires the previous window to be reported or reset");
    }
    if options.clip_stamp && crate::gpu::replay::active() {
        control.clip_stamp_replay += 1;
        crate::info!("NPASS CLIP_STAMP_ARM label={label} clip_stamp_replay={}", control.clip_stamp_replay);
        return Err("clip_stamp_replay");
    }
    require_hooks(options)?;
    super::spotcap::require_hooks()?;
    if label == "W2" && tune::draw_repeat() { return Err("npass arm W2 requires draw_repeat=0"); }
    let oldcore_only = options.oldcore_time != oldcore::Mode::Off;
    if oldcore_only && (!tune::draw_repeat() || intervals != LONG_INTERVALS
        || options.lower_draw || options.reader_proof || options.draw_sites || options.setters
        || options.fam2_rows || options.seal_order || options.cull_join == Some(true))
    {
        return Err("npass arm T/TM requires 128 flips, production repeat and no other readers");
    }
    if packet_only && !tune::set("native_pass_sample", 1) { return Err(USAGE); }
    CUTS.get_or_init(|| (0..CUT_SLOTS).map(|_| flightrec::MeasurementSlot::new()).collect());
    if level == 1 && sample != 0 && !packet_only && !oldcore_only {
        members::prepare();
        super::compare::prepare();
    }
    let epoch = NEXT_EPOCH.fetch_add(1, Ordering::Relaxed);
    super::fault::reset();
    if epoch > readers::MAX_EPOCH.min(EPOCH_NUMBER).min(super::packet::EPOCH_LIMIT) || (draw_sites && epoch > draw_sites::MAX_EPOCH) {
        return Err("npass window epoch exhausted");
    }
    let handover = (level == 3).then(|| super::handover::Score::arm(epoch)).transpose()?;
    if packet { super::packet::prepare()?; }
    if rres_label(label) { super::rres_w::prepare_spill()?; }
    let w2 = (label == "W2").then(|| super::rres_w2::arm(epoch)).transpose()?;
    cost::arm(epoch, level == 1 && !oldcore_only);
    if !oldcore_only { readers::prepare_projection(); }
    for cell in &LATE {
        cell.store(epoch << 32, Ordering::Relaxed);
    }
    WALK_ORDER.store((epoch << 32) | (sample << ORDINAL_BITS), Ordering::Relaxed);
    WALK_BALANCE.store(epoch << 32, Ordering::Relaxed);
    let tsc_pair_ticks = if options.oldcore_time == oldcore::Mode::Timed {
        reader_cost::tsc_pair_ticks()
    } else if (reader_capture || reader_proof || packet) && level == 1 {
        let pair = reader_cost::tsc_pair_ticks();
        reader_cost::prepare(epoch, CUT_SLOTS, reader_capture || reader_proof, (packet && super::packet::available()).then_some(pair));
        pair
    } else {
        0.0
    };
    let meter_edges = oldcore_only || label == "W2" || boot_requests_oldcore();
    let counters = oldcore_only.then(Default::default);
    use super::packet::c3::{Mode, Score};
    let c3 = options.c2w.then(|| std::sync::Arc::new(Score::new(epoch, match label {
        "U" => Mode::ForcedOld, "F" => Mode::DepthWritesOff, _ => Mode::Native,
    }).with_stop_trace(options.c3_stop_trace).with_comparison_only(options.words_cmp)));
    let shader_work = work::Snapshot::take();
    static SHADER_BOOT_REPORTED: OnceLock<()> = OnceLock::new();
    SHADER_BOOT_REPORTED.get_or_init(|| {
        let mut rows = String::new();
        shader_work.render_totals(&mut rows, "boot");
        crate::info!("{rows}");
    });
    super::super::native_frame::present::arm_window(epoch);
    // Walks closed before the window are not its own.
    let _ = super::direct::members::take();
    control.active = Some(Window {
        shader_work,
        oldcore: counters.clone(),
        w2,
        c3: c3.clone(),
        meter_edges,
        label,
        epoch,
        level,
        rcs,
        sample,
        reader_capture,
        seal_order,
        lower_draw,
        reader_proof,
        draw_sites,
        options,
        reader_disables,
        tsc_pair_ticks,
        intervals,
        pair_ticks: if level == 3 { 0.0 } else { cost::pair_ticks_per_hit() },
        price: if rcs == 2 { price::arm(epoch) } else { None },
        handover,
        origin: None,
        wholepass: if options.whole_pass && (options.member_ids || label == "F") {
            let side = if identity_control(label) || label == "U" { wholepass::Side::Old } else { wholepass::Side::Native };
            Some(wholepass::Recorder::new(epoch, side, options.view, intervals, options.member_ids))
        } else {
            None
        },
    });
    wholepass::OLD_DRAW_ARMED.store(options.member_ids && identity_control(label), Ordering::Relaxed);
    // The whole Spot pass runs natively only in a native whole-pass window (off adds nothing).
    let native_whole = options.whole_pass && (options.member_ids || label == "F") && !(identity_control(label) || label == "U");
    super::packet::whole::set_armed(native_whole, epoch, options.view.unwrap_or(0));
    // The Spot capture's identity is the engine's receipt of the cb's life (the library's own cb init, at its existing hook):
    // the book takes those receipts for this window, with no reader and no walk (`seal_order` below arms the whole book).
    if native_whole && !(seal_order || reader_proof) { super::order::arm_constructions(epoch); }
    // D1_KEYS: the old core's lookup entries count only in this window (N, U, F).
    super::direct::counts::arm_keys(c3.is_some());
    // C2_WORDS_CMP (old side): the recorder tables are made here, before the epoch store, and never on the draw path.
    super::direct::counts::words_cmp::arm(options.words_cmp);
    FIRST.store(0, Ordering::Relaxed);
    LAST.store(0, Ordering::Relaxed);
    if meter_edges {
        if label == "A" { control.oldcore_price = oldcore::Price::default(); }
        if oldcore_only || label == "A" {
            oldcore::arm_fail(options.oldcore_fail);
            oldcore::arm(epoch, options.oldcore_time, true, counters.as_ref());
        }
        tune_edge(label, "arm");
    }
    let mode = if level == 3 { HANDOVER_WINDOW | NO_LEGACY_TIMING }
        else if oldcore_only { NO_LEGACY_TIMING } else { 0 };
    EPOCH.store(epoch | mode, Ordering::Release);
    if level != 0 && !oldcore_only {
        hook_stack::arm(epoch as u32);
    }
    super::statefn::arm(epoch, if packet_only || oldcore_only { 0 } else { level });
    super::setters::arm(epoch, options.setters);
    if seal_order || reader_proof {
        super::order::arm(epoch);
        if !super::CB_INIT_INSTALLED.load(Ordering::Acquire)
            || readers::registry().is_none_or(|registry| registry.refused.iter().any(|site|
                site.group == "seal_order" || site.group == "bindings"))
        {
            super::order::lose(epoch);
        }
    }
    if reader_proof { readers::proof::arm(epoch); }
    super::span::fam2::rows::arm(epoch, fam2_rows || cull_join);
    readers::cull::arm(epoch, cull_join);
    if packet {
        let rres_w = rres_label(label);
        if rres_w || label == "W2" {
            let config = crate::gpu::exec::rres::PlaceConfig::read();
            let (fe2, r2_check, late_place, img_once) = (config.fe2 as u8, config.r2_check as u8, config.late_place, config.img_once);
            crate::info!("NPASS RRES_HEADER label={label} fe2={fe2} r2_check={r2_check} late_place={late_place} img_once={img_once}");
        }
        let clip_image = if options.clip_hooks {
            Some(readers::registry().and_then(|registry| registry.clip_hook_image()) == Some(true))
        } else {
            options.clip_check.then(|| readers::registry().and_then(|registry| registry.clip_image) == Some(true))
        };
        let viewport_image = options.viewport_hooks.then(|| readers::registry().is_some_and(|registry| registry.viewport_image()));
        if options.clip_stamp {
            // The fold runs from here on, one flip or more before the comparison window counts.
            let ready = super::CB_INIT_INSTALLED.load(Ordering::Acquire)
                && readers::registry().is_some_and(|registry| registry.clip_stamp_image());
            super::clip::stamp::arm(epoch, ready);
            super::clip::stamp::arm_audit(options.clip_stamp_audit);
            super::clip::stamp::arm_diag(options.clip_stamp_diag);
            super::handover::set_clip_init(ready);
        }
        if options.w0_sync_cause { super::rres_w::arm_sync_cause(epoch); }
        super::packet::arm(epoch, packet_only, options.preset_hook, options.armed_ro_reads,
            options.site_timers, options.legacy_reads, label, options.witness_b, rres_w, label == "W2", c3,
            clip_image, viewport_image, options.clip_hooks);
    }
    readers::arm(epoch, reader_capture && level == 1, level == 1 && !packet_only && !oldcore_only, reader_disables);
    super::spotcap::arm(epoch);
    if draw_sites {
        draw_sites::arm(epoch);
    }
    super::witness::lower_draw::arm(if lower_draw { epoch } else { 0 });
    Ok(())
}

/// An arm control of a reader switch (`npass switch <name> <0|1>`). It changes
/// only between windows and every switch defaults to 0.
pub(crate) fn switch(name: &str, value: &str) -> Result<(), &'static str> {
    if super::shadow_requested() { return Err(SHADOW_ONLY); }
    let on = match value {
        "0" => false,
        "1" => true,
        _ => return Err("usage: npass switch stream_receipts <0|1>"),
    };
    require_measurement()?;
    let control = CONTROL.lock();
    if control.active.is_some() {
        return Err("npass switch requires the previous window to be reported or reset");
    }
    match name {
        "stream_receipts" => readers::set_stream_switch(on),
        _ => return Err("usage: npass switch stream_receipts <0|1>"),
    }
    drop(control);
    Ok(())
}

// Serialize a level-zero transition with window arming.
pub(super) fn readers_off(finish: impl FnOnce()) {
    let _control = CONTROL.lock();
    super::rres_w2::stop();
    oldcore::stop();
    hook_stack::stop();
    readers::stop();
    super::order::stop();
    super::setters::stop();
    super::witness::lower_draw::arm(0);
    draw_sites::stop();
    super::span::fam2::rows::stop();
    finish();
}

pub(crate) const USAGE: &str =
    "usage: npass reset | npass arm <X|A|H|E1|A2|K|K2|K2T|IA|N|IA2|U|F|R|TM|T|W|W0|W2|L|A3|P|A4|O1|O2|O3|S> <8|32|128> [seal_order=<0|1>] [cull_join=<0|1>] [lower_draw] [fam2_rows] [draw_sites=<0|1>] [reader_proof=<0|1>] [setters] [preset_hook] [armed_ro_reads|refuse_armed] [site_timers] [legacy_reads] [witness_b] [w0_sync_cause=1] [clip_check] [clip_hooks] [clip_stamp] [clip_stamp_audit] [clip_stamp_diag] [viewport_hooks] [native_emit=2|4] [words_cmp] [member_ids] [whole_pass] [c3_stop_trace] [oldcore_time=<match|timed>] [oldcore_fail=1] [view=<n>] | npass report | npass switch stream_receipts <0|1> | npass fault_shadow <0|1>";

fn require_measurement() -> Result<(), &'static str> {
    if flightrec::measurement_owned_by(flightrec::MeasurementOwner::NativePass) {
        Ok(())
    } else {
        Err("npass measurement requires a prepared startup with passing preflight")
    }
}

pub(crate) fn profile_reset() -> bool {
    if require_measurement().is_err() {
        return false;
    }
    if let Some(window) = CONTROL
        .lock()
        .active
        .as_mut()
        .filter(|window| window.origin.is_none())
    {
        window.origin = flightrec::measurement_origin();
        if let Some((after, _)) = window.origin {
            FIRST.store(after + 2, Ordering::Relaxed);
            LAST.store(after + 2 + window.intervals as u64, Ordering::Release);
        }
    }
    true
}

/// Call once at a graphics submission entry, inside the existing startup-selected
/// packet gate. Carry the lease source and flip with the submission through settlement.
#[allow(dead_code)] // Wired by the whole-pass integration.
pub(in crate::gpu) fn wholepass_window(sequence: u64) -> Option<(Arc<wholepass::Recorder>, u32)> {
    let control = CONTROL.lock();
    let window = control.active.as_ref()?;
    let recorder = window.wholepass.as_ref()?;
    let first = window.origin?.0.checked_add(2)?;
    let relative = sequence.checked_sub(first)?;
    if relative >= window.intervals as u64 { return None; }
    Some((Arc::clone(recorder), relative.try_into().ok()?))
}

/// The admitting epoch from the first boundary up to the last. A caller keeps this
/// value on the attempt when it settles after the admission window closes.
pub(super) fn scored_epoch() -> Option<u64> {
    scored_epoch_for(false)
}

#[cfg(test)]
pub(super) fn score_fixture_entry(epoch: u64) {
    // Used in an isolated child with no live flight recorder.
    FIRST.store(0, Ordering::Relaxed);
    LAST.store(1, Ordering::Relaxed);
    EPOCH.store(epoch, Ordering::Release);
}

#[cfg(test)]
pub(super) fn viewport_fixture_window(epoch: u64, first: u64) {
    CUTS.get_or_init(|| (0..CUT_SLOTS).map(|_| flightrec::MeasurementSlot::new()).collect());
    FIRST.store(first, Ordering::Relaxed);
    LAST.store(first + LONG_INTERVALS as u64, Ordering::Relaxed);
    EPOCH.store(epoch, Ordering::Release);
}

pub(super) fn oldcore_sample(epoch: u64) -> Option<(usize, std::sync::Arc<oldcore::Counters>)> {
    if !oldcore::armed(epoch) { return None; }
    let flip = flightrec::accepted_sequence().checked_sub(FIRST.load(Ordering::Relaxed))?;
    if flip >= LONG_INTERVALS as u64 { return None; }
    Some((flip as usize / (LONG_INTERVALS / oldcore::SEGMENTS), oldcore::window_counters(epoch)?))
}

fn tune_edge(label: &str, edge: &str) {
    let (native_pass, native_pass_sample) = (tune::native_pass(), tune::native_pass_sample());
    let (draw_repeat, buffer_delta, gpu_chains) = (u8::from(tune::draw_repeat()), tune::buffer_delta(), tune::gpu_chains());
    crate::info!("NPASS TUNE_EDGE label={label} edge={edge} native_pass={native_pass} native_pass_sample={native_pass_sample} draw_repeat={draw_repeat} buffer_delta={buffer_delta} gpu_chains={gpu_chains}");
}

pub(super) fn handover_epoch() -> Option<u64> {
    scored_epoch_for(true)
}

fn scored_epoch_for(handover: bool) -> Option<u64> {
    let epoch = EPOCH.load(Ordering::Acquire);
    if epoch & EPOCH_NUMBER == 0 {
        return None;
    }
    let last = LAST.load(Ordering::Acquire);
    scored_at(epoch, handover, FIRST.load(Ordering::Relaxed), last, window_clock())
        .filter(|_| EPOCH.load(Ordering::Acquire) == epoch)
}

/// The scored rule on one reading: a numbered window of the asked kind whose clock is in `first..last`.
fn scored_at(epoch: u64, handover: bool, first: u64, last: u64, completed: u64) -> Option<u64> {
    (epoch & EPOCH_NUMBER != 0
        && (epoch & HANDOVER_WINDOW != 0) == handover
        && last != 0
        && completed >= first
        && completed < last)
        .then_some(epoch & EPOCH_NUMBER)
}

pub(super) fn header_observation_flip(epoch: u64) -> Option<usize> {
    let last = LAST.load(Ordering::Acquire);
    let first = FIRST.load(Ordering::Relaxed);
    let sequence = window_clock();
    let flip = sequence.checked_sub(first)? as usize;
    (last != 0 && sequence < last && flip < LONG_INTERVALS
        && EPOCH.load(Ordering::Acquire) == epoch).then_some(flip)
}

fn sampled(ordinal: u64, rate: u64) -> bool {
    rate != 0 && ordinal % rate == 0
}

fn sampled_count(walks: u64, rate: u64) -> u64 {
    if rate == 0 { 0 } else { walks.div_ceil(rate) }
}

fn next_walk(order: &AtomicU64, epoch: u64, eligible: bool) -> Option<u64> {
    if !eligible {
        return None;
    }
    let word = order.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |word| {
        (word >> 32 == epoch && word & ORDINAL_MASK != ORDINAL_MASK).then(|| word + 1)
    }).ok()?;
    let ordinal = word & ORDINAL_MASK;
    let rate = (word >> ORDINAL_BITS) & RATE_MASK;
    sampled(ordinal, rate).then(|| ordinal / rate)
}

fn add_walk_balance(tally: &AtomicU64, mismatches: &AtomicU64, epoch: u64, closed: bool) {
    let shift = if closed { WALK_COUNT_BITS } else { 0 };
    let result = tally.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |word| {
        let count = (word >> shift) & WALK_COUNT_MASK;
        (word >> 32 == epoch && count < WALK_COUNT_MASK).then(|| word + (1 << shift))
    });
    if closed && result.is_err_and(|word| word >> 32 != epoch) {
        mismatches.fetch_add(1, Ordering::Relaxed);
    }
}

pub(super) fn note_walk(epoch: u64, closed: bool) {
    add_walk_balance(&WALK_BALANCE, &WALK_CLOSE_EPOCH_MISMATCH, epoch, closed);
}

#[derive(Debug, PartialEq, Eq)]
struct WalkEdges {
    entered: u64,
    closed: u64,
    open_first: u64,
    open_last: u64,
    eligible: u64,
    sampled: u64,
    refused: u64,
}

impl WalkEdges {
    fn read(epoch: u64, rate: u64, first: [u64; 3], last: [u64; 3]) -> Option<Self> {
        let read_tally = |word: u64| {
            let entered = word & WALK_COUNT_MASK;
            let closed = (word >> WALK_COUNT_BITS) & WALK_COUNT_MASK;
            (word >> 32 == epoch && entered < WALK_COUNT_MASK && closed < WALK_COUNT_MASK)
                .then(|| Some((entered, closed, entered.checked_sub(closed)?))).flatten()
        };
        let (start_entered, start_closed, open_first) = read_tally(first[0])?;
        let (end_entered, end_closed, open_last) = read_tally(last[0])?;
        if [first[1], last[1]].into_iter().any(|word| {
            word >> 32 != epoch || (word >> ORDINAL_BITS) & RATE_MASK != rate
        }) {
            return None;
        }
        let start_eligible = first[1] & ORDINAL_MASK;
        let end_eligible = last[1] & ORDINAL_MASK;
        let entered = end_entered.checked_sub(start_entered)?;
        let closed = end_closed.checked_sub(start_closed)?;
        // Include both populations of in-flight walks when checking the cut.
        // A close after the right edge is outside the measured window.
        if open_first + entered != closed + open_last {
            return None;
        }
        Some(Self {
            entered, closed, open_first, open_last, eligible: end_eligible.checked_sub(start_eligible)?,
            sampled: sampled_count(end_eligible, rate).checked_sub(sampled_count(start_eligible, rate))?,
            refused: last[2].checked_sub(first[2])?,
        })
    }
}

pub(super) fn select_walk(epoch: u64, eligible: bool) -> (bool, Option<Sample>) {
    let Some(index) = next_walk(&WALK_ORDER, epoch, eligible) else { return (false, None) };
    if !super::span::witnesses_active() {
        return (false, None);
    }
    (true, Sample::start(epoch, index))
}

/// The CP publishes four diagnostic counters and the current settings at the
/// acceptance cut. These relaxed samples carry no async settlement guarantee.
pub(super) fn timing_armed() -> bool {
    let epoch = EPOCH.load(Ordering::Relaxed);
    epoch & EPOCH_NUMBER != 0 && epoch & NO_LEGACY_TIMING == 0
}

pub(super) fn stop_legacy_timing() {
    EPOCH.fetch_or(NO_LEGACY_TIMING, Ordering::Relaxed);
}

pub(in crate::gpu) fn capture_cut(sequence: u64) {
    let epoch = EPOCH.load(Ordering::Acquire);
    if epoch & EPOCH_NUMBER == 0 {
        return;
    }
    let last = LAST.load(Ordering::Acquire);
    if last != 0 && sequence > last + 1 {
        return;
    }
    let first = FIRST.load(Ordering::Relaxed);
    draw_sites::cut(epoch & EPOCH_NUMBER, sequence, first, last);
    super::spotcap::cut(epoch & EPOCH_NUMBER, sequence, first, last);
    super::setters::cut(epoch & EPOCH_NUMBER, sequence, first, last);
    let _cost = TickPair::start(Group::FlipCut);
    oldcore::cut_cpu(sequence, first, last);
    if readers::proof::active() == epoch & EPOCH_NUMBER {
        readers::proof::cut(epoch & EPOCH_NUMBER, sequence);
    }
    if last != 0 && (sequence == first || sequence == last) {
        super::packet::capture_viewport_cut(epoch & EPOCH_NUMBER, sequence == last);
        readers::capture_registration(epoch & EPOCH_NUMBER, sequence == last);
    }
    if sequence == last {
        super::statefn::end(epoch & EPOCH_NUMBER);
        super::span::fam2::rows::end(epoch & EPOCH_NUMBER);
        readers::end(epoch & EPOCH_NUMBER);
        super::order::end(epoch & EPOCH_NUMBER);
        cost::stop_diversions();
    }
    let cuts = CUTS.get().unwrap();
    let legacy = [
        cp::DRAWS.load(Ordering::Relaxed),
        cp::DISPATCHES.load(Ordering::Relaxed),
        exec::draw::DRAWN.load(Ordering::Relaxed),
        exec::EXECUTED.load(Ordering::Relaxed),
        tune::native_pass(),
        tune::core2_rcs(),
        tune::core2(),
        tune::native_pass_sample(),
        UPLOAD_COUNT.load(Ordering::Relaxed),
        PIPELINE_COUNT.load(Ordering::Relaxed),
        FAMILY_DECODED[0].load(Ordering::Relaxed),
        FAMILY_DECODED[1].load(Ordering::Relaxed),
    ];
    let fam2_enabled = legacy[4] == 1;
    let upper = super::span::capture_counts(fam2_enabled);
    let mut fields = [0; CUT_FIELDS];
    fields[..FIXED_CUT].copy_from_slice(&legacy);
    fields[FIXED_CUT..COST_CUT].copy_from_slice(&upper);
    let lower_draw = super::witness::lower_draw::epoch() == epoch & EPOCH_NUMBER;
    fields[COST_CUT..].copy_from_slice(&cost::capture(fam2_enabled, lower_draw));
    cuts[sequence as usize % CUT_SLOTS].write(sequence, fields);
    if fam2_enabled {
        reader_cost::capture_cut(epoch & EPOCH_NUMBER, sequence, || [
            WALK_BALANCE.load(Ordering::Relaxed),
            WALK_ORDER.load(Ordering::Relaxed),
            WALK_CLOSE_EPOCH_MISMATCH.load(Ordering::Relaxed),
        ], || super::packet::warm_slots(epoch & EPOCH_NUMBER),
            || super::packet::e1_probe_cut(epoch & EPOCH_NUMBER));
    }
    if last != 0 && sequence == first && legacy[4] == 1 && epoch & NO_LEGACY_TIMING == 0 {
        cost::start_diversions(epoch & EPOCH_NUMBER);
    }
}

fn cut(sequence: u64) -> Option<[u64; CUT_FIELDS]> {
    CUTS.get()?[sequence as usize % CUT_SLOTS].read(sequence)
}

pub(super) fn close_w2_window(
    epoch: u64, score: &super::rres_w2::Score, timeout: std::time::Duration, wait: impl FnMut(),
) -> super::rres_w2::Drain {
    super::packet::close_rres_submissions(epoch);
    super::rres_w2::drain(score, timeout, wait, || {
        super::packet::stop();
        super::rres_w2::stop();
    })
}

pub(crate) fn report(explicit: bool) -> Result<(), &'static str> {
    require_measurement()?;
    let mut control = CONTROL.lock();
    if let Some(window) = control.active.take() {
        let shader_work_end = work::Snapshot::take();
        if window.meter_edges { tune_edge(window.label, "end"); }
        hook_stack::stop();
        price::stop();
        cost::stop_diversions();
        super::statefn::stop();
        draw_sites::stop();
        super::spotcap::stop();
        super::span::fam2::rows::stop();
        readers::stop();
        super::order::stop();
        super::setters::stop();
        super::setters::streamout_stop();
        super::witness::lower_draw::arm(0);
        EPOCH.store(0, Ordering::Release);
        let eligible = WALK_ORDER.swap(0, Ordering::Relaxed) & ORDINAL_MASK;
        let tally = WALK_BALANCE.swap(0, Ordering::Relaxed);
        let entered = tally & WALK_COUNT_MASK;
        let closed = (tally >> WALK_COUNT_BITS) & WALK_COUNT_MASK;
        crate::hle::libs::fiber::report_reinit_address();
        let mem = super::memory::report(window.label, window.epoch);
        let w2_drain = window.w2.as_ref().map(|score| {
            use std::time::Duration;
            close_w2_window(window.epoch, score, Duration::from_millis(250),
                || std::thread::sleep(Duration::from_millis(1)))
        });
        if w2_drain.is_none() {
            super::packet::stop();
            super::rres_w2::stop();
        }
        super::direct::counts::arm_keys(false);
        super::direct::counts::words_cmp::arm(false);
        super::clip::stamp::stop();
        super::handover::set_clip_init(false);
        let submissions = if rres_label(window.label) || window.w2.is_some() {
            super::packet::rres_submission_status(window.epoch)
        } else {
            Default::default()
        };
        let packet_tallies_complete = !packet_label(window.label) || super::packet::tallies_complete(window.epoch);
        let mut shader_rows = String::new();
        let mut frame = wholepass::Frame::default();
        let wholepass = window.options.whole_pass;
        let mut result = window.render(eligible, entered, closed, packet_tallies_complete, submissions,
            &shader_work_end, &mut shader_rows, wholepass.then_some(&mut frame));
        if wholepass {
            let tsc_hz = window.wholepass.as_ref().map_or(0.0, |_| crate::hle::kernel::time::tsc_hz() as f64);
            let capture = if identity_control(window.label) {
                let edges = window.origin.and_then(|(sequence, ..)| {
                    let first = sequence.checked_add(2)?;
                    Some((first, first.checked_add(window.intervals as u64)?))
                });
                reader_cost::wholepass_capture(edges.filter(|_| packet_tallies_complete), window.options.site_timers, window.tsc_pair_ticks)
            } else { Vec::new() };
            control.wholepass.get_or_insert_with(Default::default).report(&mut result, window.label, window.options.view,
                window.wholepass.clone(), frame, flightrec::frequency_hz(), window.pair_ticks, window.tsc_pair_ticks, tsc_hz, &capture);
            wholepass::OLD_DRAW_ARMED.store(false, Ordering::Relaxed);
        } else {
            control.wholepass = None;
        }
        super::setters::render_streamout_cost(&mut result, window.label, window.epoch);
        let scored = (LAST.load(Ordering::Relaxed) != 0 && flightrec::accepted_sequence() >= LAST.load(Ordering::Relaxed))
            .then_some(window.intervals).unwrap_or(0);
        if let Some((score, drain)) = window.w2.as_ref().zip(w2_drain) {
            super::rres_w2::render(&mut result, window.options.view, scored, score, submissions, drain);
        }
        // (RRES.29: rows only when the settled query was asked or its check mode is on.)
        crate::gpu::exec::settled::render_rows(&mut result);
        crate::gpu::exec::submission_prefix::render_rows(&mut result);
        // (The L3 SGPR witness: its rows only when `DS_A7_SGPR_WITNESS=1`.)
        crate::gpu::native_pass::direct::sgpr_witness::render_rows(&mut result);
        if window.meter_edges && window.label == "A" { control.oldcore_price.base = oldcore::cpu_per_flip(scored); }
        if window.options.oldcore_time == oldcore::Mode::Match { control.oldcore_price.matched = oldcore::cpu_per_flip(scored); }
        oldcore::stop();
        if let Some(counters) = &window.oldcore {
            oldcore::render(&mut result, window.label, window.options.view, window.options.oldcore_time, scored,
                window.tsc_pair_ticks as u64, &control.oldcore_price, counters, window.options.oldcore_fail);
        }
        reader_cost::stop();
        let mut hook_rows = String::new();
        if window.level != 0 {
            hook_stack::render(&mut hook_rows, window.label, window.epoch as u32);
        }
        let mut registration = String::new();
        readers::render_registration_load(&mut registration);
        readers::render_registration(&mut registration, window.label, window.epoch, window.intervals);
        let (header, detail) = result.split_once('\n').expect("NPASS WINDOW header");
        crate::info!("{header}\n{shader_rows}{detail}{hook_rows}{registration}{mem}");
        if super::spotcap::requested() {
            let mut rows = String::new();
            super::spotcap::render(window.epoch, window.label, u64::from(window.options.view.unwrap_or(0)), &mut rows);
            if !rows.is_empty() { crate::info!("{}", rows.trim_end()); }
        }
        if let Some(row) = super::super::native_frame::present::close_window(window.epoch) { crate::info!("{row}"); }
        if window.draw_sites {
            let mut rows = String::new();
            draw_sites::render(window.label, window.epoch, window.intervals, &mut rows);
            crate::info!("{}", rows.trim_end());
        }
        control.result = Some(if window.level == 3 { String::new() } else { result });
    } else if explicit {
        if let Some(result) = &control.result {
            if !result.is_empty() { crate::info!("{result}"); }
        } else {
            crate::info!("NPASS WINDOW_GAP reason=no_window");
        }
    }
    Ok(())
}

fn scale_sample(eligible: u64, sampled: u64) -> Option<f64> {
    (sampled != 0 && sampled <= eligible).then(|| eligible as f64 / sampled as f64)
}

fn share_value(value: Option<f64>) -> String {
    value.map_or_else(|| "unavailable".to_owned(), |n| format!("{n:.6}"))
}

impl Window {
    fn render(&self, eligible: u64, entered: u64, closed: u64, packet_tallies_complete: bool,
        submissions: super::packet::SubmissionStatus, shader_work_end: &work::Snapshot, shader_rows: &mut String,
        wholepass: Option<&mut wholepass::Frame>,
    ) -> String {
        self.render_with_edges(eligible, entered, closed, packet_tallies_complete, submissions,
            flightrec::accepted, flightrec::presentation, cut, Some((shader_work_end, shader_rows)), wholepass)
    }

    fn render_with_edges(
        &self,
        eligible: u64,
        entered: u64,
        closed: u64,
        packet_tallies_complete: bool,
        submissions: super::packet::SubmissionStatus,
        accepted_flip: impl Fn(u64) -> Option<flightrec::AcceptedFlip>,
        presentation: impl Fn(u64) -> Option<flightrec::PresentedFlip>,
        cut: impl Fn(u64) -> Option<[u64; CUT_FIELDS]>,
        shader_work: Option<(&work::Snapshot, &mut String)>,
        mut wholepass: Option<&mut wholepass::Frame>,
    ) -> String {
        let mut rows = String::new();
        let (after, origin_tick) = self.origin.unwrap_or((0, 0));
        let first = after + 2;
        let last = first + self.intervals as u64;
        let boundaries = self.intervals + 3;
        let accepted: [_; MAX_BOUNDARIES] = std::array::from_fn(|i| {
            self.origin.filter(|_| i < boundaries)?;
            accepted_flip(after + 1 + i as u64).filter(|edge| edge.tick >= origin_tick)
        });
        let shown = accepted.map(|edge| {
            let edge = edge?;
            presentation(edge.receipt.display_ordinal).filter(|presentation| {
                edge.receipt.generation != 0
                    && presentation.generation == edge.receipt.generation
                    && presentation.tick >= edge.tick
                    && presentation.shown >= presentation.tick
            })
        });
        let left_guard = shown[0]
            .zip(shown[1])
            .is_some_and(|(a, b)| consecutive_display(a, b));
        let right_guard = shown[boundaries - 2]
            .zip(shown[boundaries - 1])
            .is_some_and(|(a, b)| consecutive_display(a, b));
        let mut intervals = 0;
        let mut frame_ticks = 0;
        // Completeness is for the flip interval trace. Settlement evidence
        // still has its own availability and coherence fields below.
        // Keep the level-0 short-window report's original completeness value.
        let mut complete = (self.level != 0 || self.intervals != SHORT_INTERVALS)
            && left_guard && right_guard && packet_tallies_complete && submissions.in_flight == 0;
        for j in 1..=self.intervals {
            let accept = accepted[j + 1].map_or(0, |edge| edge.sequence);
            let display = shown[j + 1].map_or(0, |edge| edge.ordinal);
            let cp_ticks = accepted[j]
                .zip(accepted[j + 1])
                .and_then(|(a, b)| b.tick.checked_sub(a.tick));
            let ticks = shown[j]
                .zip(shown[j + 1])
                .and_then(|(a, b)| consecutive_display(a, b).then(|| b.shown - a.shown));
            if let Some(dt) = ticks {
                intervals += 1;
                frame_ticks += dt;
            }
            let cuts = accepted[j]
                .zip(accepted[j + 1])
                .and_then(|(a, b)| cut(a.sequence).zip(cut(b.sequence)));
            let deltas: [Option<u64>; 4] =
                std::array::from_fn(|i| cuts.and_then(|(a, b)| b[i].checked_sub(a[i])));
            let settings_match = cuts.is_some_and(|(a, b)| {
                let expected = [self.level, self.rcs, 0, self.sample];
                a[4..UPLOADS] == expected && b[4..UPLOADS] == expected
            });
            complete &= settings_match && cp_ticks.is_some() && ticks.is_some();
            let [
                decoded_draw,
                decoded_dispatch,
                published_draw,
                published_dispatch,
            ] = deltas.map(|v| v.map_or_else(|| "unavailable".into(), |value| value.to_string()));
            let _ = writeln!(
                rows,
                "NPASS FLIP label={} j={j} accept={accept} display={display} dt_ticks={} decoded_draw={decoded_draw} decoded_dispatch={decoded_dispatch} published_draw={published_draw} published_dispatch={published_dispatch} settled_draw=unavailable settled_dispatch=unavailable coherent=0",
                self.label,
                ticks.unwrap_or(0)
            );
            let _ = writeln!(
                rows,
                "NPASS ACCEPT label={} j={j} cp_dt_ticks={} settings_match={}",
                self.label,
                cp_ticks.unwrap_or(0),
                u8::from(settings_match)
            );
        }
        if let Some(frame) = wholepass.take() {
            *frame = wholepass::Frame { flips: intervals, ticks: frame_ticks,
                complete: complete && intervals == self.intervals };
        }
        let shown_count = shown[1..=self.intervals + 1].iter().flatten().count();
        let cuts = self.origin.and_then(|_| cut(first).zip(cut(last)));
        let walk_edges = self.reader_capture.then(|| {
            cuts.as_ref()?;
            let (start, end) = reader_cost::walk_cuts(first, last)?;
            WalkEdges::read(self.epoch, self.sample, start, end)
        }).flatten();
        let (entered, closed) = walk_edges.as_ref().map_or((entered, closed), |edge| (edge.entered, edge.closed));
        let walk_complete = if self.reader_capture { walk_edges.is_some() } else { entered == closed };
        let (scored_eligible, scored_sampled) = walk_edges.as_ref()
            .map_or((eligible, sampled_count(eligible, self.sample)), |edge| (edge.eligible, edge.sampled));
        let per_flip = |i: usize| {
            cuts.and_then(|(a, b)| b[i].checked_sub(a[i]))
                .map_or_else(|| "unavailable".to_owned(), |n| format!("{:.3}", n as f64 / self.intervals as f64))
        };
        let decoded_draws = per_flip(0);
        let decoded_dispatches = per_flip(1);
        let (family_draws, family_dispatches) = if self.level == 1 {
            (per_flip(FAMILY_DRAW), per_flip(FAMILY_DISPATCH))
        } else {
            ("unavailable".to_owned(), "unavailable".to_owned())
        };
        let (uploads, pipelines) = if self.level == 3 {
            ("unavailable".to_owned(), "unavailable".to_owned())
        } else {
            (per_flip(UPLOADS), per_flip(PIPELINES))
        };
        let mut out = format!(
            "NPASS WINDOW label={} epoch={} level={} rcs={} sample={} sampled_walks={scored_sampled} walks={entered} sample_eligible={scored_eligible} first={} last={} shown={shown_count} intervals={intervals} frame_ticks={frame_ticks} hz={} complete={} uploads={uploads} pipelines={pipelines} decoded_draws={decoded_draws} decoded_dispatches={decoded_dispatches} family_draws={family_draws} family_dispatches={family_dispatches}\n",
            self.label,
            self.epoch,
            self.level,
            self.rcs,
            self.sample,
            if self.origin.is_some() { first } else { 0 },
            if self.origin.is_some() { last } else { 0 },
            flightrec::frequency_hz(),
            u8::from(complete)
        );
        if let Some((end, rows)) = shader_work {
            self.shader_work.render_play(end, rows, format_args!("{}:{}", self.label, self.epoch),
                if self.origin.is_some() { first } else { 0 },
                if self.origin.is_some() { last } else { 0 }, complete);
        }
        let _ = writeln!(
            out,
            "NPASS WINDOW_GAP label={} origin={} guard_before={} guard_after={} accepted={} shown={} pending=unavailable settled_counts=unavailable prepared_measurement=1",
            self.label,
            u8::from(self.origin.is_some()),
            u8::from(left_guard),
            u8::from(right_guard),
            accepted.iter().flatten().count(),
            shown.iter().flatten().count()
        );
        out.push_str(&rows);
        if let Some(handover) = &self.handover {
            handover.render(&mut out, intervals, flightrec::frequency_hz());
            return out;
        }
        if self.reader_proof {
            let edges = accepted[1].zip(accepted[self.intervals + 1]).filter(|_| complete)
                .map(|(a, b)| (a.sequence, b.sequence, a.tick, b.tick));
            readers::proof::render(&mut out, self.label, self.epoch, self.intervals, edges,
                edges.and_then(|(a, b, _, _)| reader_cost::seal_cost(a, b)));
        }
        self.render_upper(first, last, entered, closed, walk_edges.as_ref(), &mut out);
        render_late(&mut out, self.label, self.epoch);
        super::direct::members::render(&mut out, self.label);
        if self.seal_order { super::order::render(self.epoch, self.label, &mut out); }
        super::statefn::render(self.label, self.epoch, self.intervals, self.level, &mut out);
        let setter_census = super::setters::summary(self.options.setters, self.epoch, complete);
        setter_census.render(&mut out, self.label);
        let cull_join = self.options.cull_enabled();
        if cull_join { readers::cull::render(&mut out, self.label, self.epoch); }
        let sampled = sampled_count(eligible, self.sample);
        let mut comparison = String::new();
        let comparison_cost = super::compare::render(
            self.epoch, self.label, self.level != 0, self.reader_capture, self.lower_draw, self.intervals,
            complete && walk_complete, setter_census, &mut comparison,
        );
        let reader_full_ms = cost::render(&mut out, self.label, cost::WindowCost {
            epoch: self.epoch,
            flips: self.intervals,
            fam2_enabled: self.level != 0,
            lower_draw: self.lower_draw,
            sampled,
            pair_ticks: self.pair_ticks,
            report_ticks: if sampled == 0 { 0 } else { comparison_cost.ticks },
            reader: (self.reader_capture || packet_only_label(self.label)).then_some(reader_cost::Window {
                packet: packet_label(self.label),
                packet_full_rate: true,
                site_timers: self.options.site_timers,
                legacy: self.reader_capture,
                seal_order: self.seal_order,
                epoch: self.epoch,
                cull_join,
                edges: cuts.as_ref().map(|_| (first, last)),
                complete: complete && walk_complete,
                eligible: walk_edges.as_ref().map_or(0, |edge| edge.eligible),
                sampled: walk_edges.as_ref().map_or(0, |edge| edge.sampled),
                full_rate: self.sample == 1,
                disables: self.reader_disables,
                tsc_pair_ticks: self.tsc_pair_ticks,
                native_gaps: comparison_cost.reader_gaps,
            }),
        }, |i| cuts.and_then(|(a, b)| b[COST_CUT + i].checked_sub(a[COST_CUT + i])));
        let delta = |index: usize| cuts.and_then(|(a, b)| b[index].checked_sub(a[index]));
        let (predict_ticks, sample_members) = cost::prediction_totals(|field| delta(COST_CUT + field));
        let scale = cuts.and_then(|_| scale_sample(scored_eligible, scored_sampled));
        let scored = self.intervals as f64;
        let visible = delta(FIXED_CUT + super::span::VISIBLE)
            .filter(|_| self.level != 0).map(|n| n as f64 / scored);
        let full_members = scale.map(|scale| sample_members as f64 * scale / scored);
        let predict_full_ms = if self.reader_capture {
            reader_full_ms
        } else {
            scale.map(|scale| {
                predict_ticks as f64 * scale * 1000.0 / flightrec::frequency_hz() as f64 / scored
            })
        };
        let share = full_members.zip(delta(0)).filter(|(_, decoded)| *decoded != 0)
            .map(|(members, decoded)| members * scored / decoded as f64);
        let price_scale = scale.filter(|_| intervals == self.intervals && left_guard && right_guard);
        let price = price::render(self.price, &mut out, self.label, price_scale, self.intervals);
        let price_status = if self.rcs == 2 && self.price.is_none() { "bank_full" } else { price.status };
        let class = |i: u8| share_value((price_status == "ok").then_some(price.classes[i as usize]));
        use super::super::core2::rcsc::*;
        let _ = writeln!(out, "NPASS SHARE label={} visible_walks_per_flip={} sampled_walks={scored_sampled} eligible_walks={scored_eligible} sampled_members={sample_members} members_per_flip={} decoded_draws_per_flip={decoded_draws} family_draws_per_flip={family_draws} draw_share={} predict_full_ms={} shader_ms={} desc_ms={} sync_ms={} indirect_ms={} loop_ms={} state_ms={} front_ms={} price_status={price_status}",
            self.label, share_value(visible), share_value(full_members), share_value(share),
            share_value(predict_full_ms), class(C_SHADER), class(C_DESC), class(C_MEM), class(C_IND),
            class(C_LOOP), class(C_STATE), class(C_FRONT));
        members::render(&mut out, self.label, self.epoch, sampled);
        out.push_str(&comparison);
        if packet_label(self.label) {
            let clean = self.reader_capture && complete && walk_complete
                && !out.lines().any(|line| line.starts_with("NPASS READER_LOSS "));
            super::packet::render(&mut out, self.label, self.options.view, &comparison, clean, self.epoch);
            super::packet::render_c2w(&mut out, self.label, self.options.view, intervals, self.pair_ticks, self.c3.as_deref());
            if let Some(c3) = &self.c3 {
                super::packet::render_c3(&mut out, self.label, self.options.view, intervals, self.pair_ticks, c3);
            }
            if self.options.c2w || super::direct::store::startup::stamp_enabled() {
                super::direct::store_client::render(&mut out, self.label);
            }
            if self.options.clip_stamp {
                super::clip::stamp::render(&mut out, self.label, self.options.view, self.epoch, intervals);
            }
            if self.label == "K2T" {
                super::packet::render_header_window(&mut out, self.epoch,
                    self.origin.map(|_| first + 1..last + 1), complete);
            }
            if rres_label(self.label) {
                super::rres_w::render(&mut out, self.label, self.options.view, intervals, submissions);
            }
        }
        super::packet::render_memory(&mut out, self.label, self.level);
        super::fault::render(&mut out, self.label, self.intervals as u64);
        if self.level != 0 {
            super::span::fam2::render(
                &mut out, self.label, self.epoch, self.intervals as u64,
                |field| delta(FIXED_CUT + super::span::FAM2_BASE + field), delta(0),
            );
            for table in super::tables::table_sizes() {
                let _ = writeln!(&mut out, "{}", table.line());
            }
        }
        out
    }

    fn render_upper(
        &self, first: u64, last: u64, entered: u64, closed: u64, walk_edges: Option<&WalkEdges>, out: &mut String,
    ) {
        use super::span as s;
        let cut = self.origin.and_then(|_| cut(first).zip(cut(last)));
        let delta = |i: usize| {
            cut.and_then(|(a, b)| b[FIXED_CUT + i].checked_sub(a[FIXED_CUT + i]))
                .unwrap_or(0)
        };
        let edge_counts = if self.reader_capture {
            let close_epoch_mismatch_total = WALK_CLOSE_EPOCH_MISMATCH.load(Ordering::Relaxed);
            let (open_first, open_last, refused) = if let Some(edge) = walk_edges {
                (edge.open_first.to_string(), edge.open_last.to_string(), edge.refused.to_string())
            } else {
                ("unavailable".to_owned(), "unavailable".to_owned(), "unavailable".to_owned())
            };
            format!(" open_first={open_first} open_last={open_last} close_epoch_mismatch={refused} close_epoch_mismatch_total={close_epoch_mismatch_total}")
        } else {
            String::new()
        };
        let _ = writeln!(
            out,
            "NPASS UPPER hits={} exits={} rejected_kind={} entered={} closed={} empty={} candidates={} sealed={} edited_spans={} lifecycle={} eligibility_unreadable={} cut={}{edge_counts}",
            delta(s::HITS),
            delta(s::EXITS),
            delta(s::WRONG_KIND),
            entered,
            closed,
            delta(s::EMPTY),
            delta(s::CANDIDATES),
            delta(s::SEALED),
            delta(s::FIELD_SCOPES),
            delta(s::LIFECYCLE),
            delta(s::ELIGIBILITY_UNREADABLE),
            u8::from(cut.is_some())
        );
        for (reason, index) in s::read_failure_rows() {
            let _ = writeln!(out, "NPASS READ label={} reason={reason} count={}", self.label, delta(index));
        }
        for (reason, index) in s::rejected_rows() {
            let _ = writeln!(
                out,
                "NPASS SEAL reason={reason} walks={} members={} bytes={}",
                delta(index),
                delta(index + 1),
                delta(index + 2)
            );
        }
    }
}

fn consecutive_display(a: flightrec::PresentedFlip, b: flightrec::PresentedFlip) -> bool {
    a.generation == b.generation && a.ordinal.checked_add(1) == Some(b.ordinal) && a.shown < b.shown
}

// ---------------------------------------------------------------------------------------------
// The native shadow window: `DS_NATIVE_SHADOW=1` in a native frame boot
// ---------------------------------------------------------------------------------------------

/// The native shadow's label in its rows.
const SHADOW_LABEL: &str = "NS";
/// Flips per native shadow window: the member sample slots hold one long window.
const SHADOW_FLIPS: u64 = LONG_INTERVALS as u64;
const SHADOW_ONLY: &str =
    "npass arm, reset and switch are off in a native shadow boot (DS_NATIVE_SHADOW=1): its windows arm themselves";

/// Set when a native shadow boot is ready. The window clock is then the native reader's finished graphics flips:
/// the acceptance clock belongs to the old command processor and never advances without it.
static SHADOW_CLOCK: AtomicBool = AtomicBool::new(false);

#[inline]
pub(in crate::gpu) fn shadow_active() -> bool {
    super::diagnostic_host::VALIDATION_BUILD && SHADOW_CLOCK.load(Ordering::Acquire)
}

fn window_clock() -> u64 {
    clock_from(shadow_active(), super::super::native_frame::flipstats::flip_no, flightrec::accepted_sequence)
}

fn clock_from(native: bool, native_flips: impl FnOnce() -> u64, accepted: impl FnOnce() -> u64) -> u64 {
    if native { native_flips() } else { accepted() }
}

struct ShadowWindow {
    epoch: u64,
    first: u64,
    last: u64,
    sample: u64,
    /// The walk book's counters when the window armed.
    base: [u64; super::span::COUNTERS],
}

struct Shadow {
    open: Option<ShadowWindow>,
    /// A named gap ended the shadow for this boot.
    stopped: bool,
    /// The title's raw calls into the collector when the open window armed (`span::route_counts`).
    route: Option<ShadowRoute>,
}

static SHADOW: Mutex<Shadow> = Mutex::new(Shadow { open: None, stopped: false, route: None });

/// Taken before the window arms, so a call racing the arm counts in it: zero calls is a whole window without one.
struct ShadowRoute {
    base: [u64; super::span::ROUTES],
    /// The window's first title call has been named (`SHADOW_ACTIVE`).
    announced: bool,
}

/// Where the window's title calls went. Handling counts only: none is recorded, completed or presented GPU work.
fn route_verdict(delta: &[u64; super::span::ROUTES]) -> &'static str {
    use super::span as s;
    match (delta[s::ROUTE_ENTRY], delta[s::ROUTE_ISSUE], delta[s::ROUTE_ENTRY_BOOK]) {
        // The title never reached the installed walk or its issue return: no coverage, not a loss.
        (0, 0, _) => "no_title_calls",
        // The walk's own issue return ran without its entry: the entry was lost before the collector.
        (0, _, _) => "issues_without_entry",
        (_, _, 0) => "entries_stopped_before_book",
        _ => "entries_reached_book",
    }
}

fn route_moved(base: &[u64; super::span::ROUTES], now: &[u64; super::span::ROUTES]) -> bool {
    use super::span as s;
    [s::ROUTE_ENTRY, s::ROUTE_EXIT, s::ROUTE_ISSUE].into_iter().any(|i| now[i] > base[i])
}

/// `kind` SHADOW_ACTIVE is the window's first title call, named while the window is open; SHADOW_ROUTE is its close.
fn shadow_route_row(
    kind: &str, window: &ShadowWindow, flip: u64, base: &[u64; super::span::ROUTES], now: &[u64; super::span::ROUTES],
) -> String {
    let delta: [u64; super::span::ROUTES] = std::array::from_fn(|i| now[i].saturating_sub(base[i]));
    let mut out = format!(
        "NPASS {kind} label={SHADOW_LABEL} epoch={} clock=native_gfx_flips first={} last={} at={flip} verdict={}",
        window.epoch, window.first, window.last, route_verdict(&delta),
    );
    for (name, n) in super::span::ROUTE_NAMES.iter().zip(delta) {
        let _ = write!(out, " {name}={n}");
    }
    out.push_str(" scope=handling_only owner=none\n");
    out
}

/// The open window's walks so far, for a row taken before its close: the direct input and typed walk counts are
/// taken only at the close (`members::render`), and the bridge's close counts are the boot's, not the window's. So
/// an open window never reports those as zero; it names them pending and gives its own walk tallies instead.
fn shadow_open_counts(epoch: u64, tally: u64, order: u64) -> String {
    let (entered, closed) = if tally >> 32 == epoch {
        ((tally & WALK_COUNT_MASK).to_string(), ((tally >> WALK_COUNT_BITS) & WALK_COUNT_MASK).to_string())
    } else {
        ("unavailable".to_owned(), "unavailable".to_owned())
    };
    let (eligible, sampled) = if order >> 32 == epoch {
        let eligible = order & ORDINAL_MASK;
        (eligible.to_string(), sampled_count(eligible, (order >> ORDINAL_BITS) & RATE_MASK).to_string())
    } else {
        ("unavailable".to_owned(), "unavailable".to_owned())
    };
    format!(
        "walks_entered={entered} walks_closed={closed} sample_eligible={eligible} sampled_walks={sampled} \
         direct_input=pending_window_close typed_walks=pending_window_close direct_close=boot_cumulative"
    )
}

/// A route row of a window still open (SHADOW_ACTIVE), with its own counts (`shadow_open_counts`) before its scope.
fn shadow_open_row(
    kind: &str, window: &ShadowWindow, flip: u64, base: &[u64; super::span::ROUTES], now: &[u64; super::span::ROUTES],
    open: &str,
) -> String {
    const SCOPE: &str = " scope=handling_only owner=none";
    let row = shadow_route_row(kind, window, flip, base, now);
    let row = row.trim_end();
    format!("{} {open}{SCOPE}", row.strip_suffix(SCOPE).unwrap_or(row))
}

/// One edge row (`span::EDGE_NAMES`) of window `epoch`, on the walk's own thread: no lock, so the title never waits
/// on the host tick. `armed` is the epoch armed now; a walk of a window already closed is named so, never as the
/// next one's.
#[allow(clippy::too_many_arguments)]
fn edge_row(
    epoch: u64, edge: &str, detail: &str, flip: u64, armed: u64, first: u64, last: u64, tally: u64, order: u64,
) -> String {
    let state = if armed == epoch { "window_open" } else { "window_closed" };
    let mut out = format!("NPASS SHADOW_EDGE label={SHADOW_LABEL} epoch={epoch} clock=native_gfx_flips ");
    if armed == epoch {
        let _ = write!(out, "first={first} last={last} ");
    }
    let _ = write!(out, "at={flip} state={state} edge={edge} ");
    if !detail.is_empty() {
        let _ = write!(out, "{detail} ");
    }
    let _ = write!(out, "{} scope=handling_only owner=none", shadow_open_counts(epoch, tally, order));
    out
}

/// The first walk of window `epoch` at a typed input edge, as a row; `None` outside a native shadow boot.
pub(super) fn shadow_edge_row(epoch: u64, edge: &str, detail: &str) -> Option<String> {
    if !SHADOW_CLOCK.load(Ordering::Acquire) {
        return None;
    }
    let armed = EPOCH.load(Ordering::Acquire) & EPOCH_NUMBER;
    Some(edge_row(
        epoch, edge, detail, window_clock(), armed, FIRST.load(Ordering::Relaxed), LAST.load(Ordering::Acquire),
        WALK_BALANCE.load(Ordering::Relaxed), WALK_ORDER.load(Ordering::Relaxed),
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ShadowStep {
    /// Open a window over the clock's flips `first..last`.
    Arm { first: u64, last: u64 },
    Wait,
    /// The clock passed the last flip, with one flip of slack for walks open at the edge.
    Report,
    /// The armed epoch is no longer the window's.
    Lost,
}

fn shadow_step(open: Option<(u64, u64)>, armed: u64, flip: u64) -> ShadowStep {
    match open {
        None => ShadowStep::Arm { first: flip + 1, last: flip + 1 + SHADOW_FLIPS },
        Some((epoch, _)) if armed != epoch => ShadowStep::Lost,
        Some((_, last)) if flip > last => ShadowStep::Report,
        Some(_) => ShadowStep::Wait,
    }
}

/// Install's half (`install_ready`): the walk admission at level 1 with its witnesses, on the native clock. It sets
/// no native_pass level and arms no packet, handover or old-core timing.
pub(super) fn shadow_ready() {
    if !super::super::native_frame::selected() {
        crate::warn!("NPASS SHADOW_GAP label={SHADOW_LABEL} reason=native_frame_not_selected");
        return;
    }
    let sample = tune::native_pass_sample();
    if sample == 0 {
        crate::warn!("NPASS SHADOW_GAP label={SHADOW_LABEL} reason=native_pass_sample_zero");
        return;
    }
    members::prepare();
    SHADOW_CLOCK.store(true, Ordering::Release);
    super::span::admission(1);
    crate::info!(
        "NPASS SHADOW_READY label={SHADOW_LABEL} clock=native_gfx_flips flips={SHADOW_FLIPS} sample={sample} witnesses={} readers={} scope=checked_only owner=none",
        u8::from(super::span::witnesses_active()), u8::from(readers::registry().is_some()),
    );
}

/// The host loop's tick (`main.rs`, every 250 ms): reports a window whose flips passed, then arms the next one.
/// No control command takes part.
#[inline]
pub(crate) fn shadow_tick() {
    if !shadow_active() {
        return;
    }
    let flip = window_clock();
    let mut shadow = SHADOW.lock();
    if shadow.stopped {
        return;
    }
    let open = shadow.open.as_ref().map(|window| (window.epoch, window.last));
    match shadow_step(open, EPOCH.load(Ordering::Acquire) & EPOCH_NUMBER, flip) {
        // A window the process does not outlive still names its first title call.
        ShadowStep::Wait => {
            let Shadow { open, route, .. } = &mut *shadow;
            if let (Some(window), Some(route)) = (open.as_ref(), route.as_mut())
                && !route.announced
            {
                let now = super::span::route_counts();
                if route_moved(&route.base, &now) {
                    route.announced = true;
                    // The window is still open: its first walk may not have closed, and the bridge's close counts are the
                    // boot's. Its own walk tallies stand in; the direct counts stay pending until the close.
                    let counts = shadow_open_counts(
                        window.epoch, WALK_BALANCE.load(Ordering::Relaxed), WALK_ORDER.load(Ordering::Relaxed),
                    );
                    crate::info!("{}", shadow_open_row("SHADOW_ACTIVE", window, flip, &route.base, &now, &counts));
                }
            }
        }
        ShadowStep::Arm { first, last } => {
            let base = super::span::route_counts();
            match shadow_arm(first, last) {
                Ok(window) => {
                    shadow.route = Some(ShadowRoute { base, announced: false });
                    shadow.open = Some(window);
                }
                Err(reason) => {
                    shadow.stopped = true;
                    crate::warn!("NPASS SHADOW_GAP label={SHADOW_LABEL} reason={reason}");
                }
            }
        }
        ShadowStep::Report => if let Some(window) = shadow.open.take() {
            let mut out = shadow_close(&window, flip);
            if let Some(route) = shadow.route.take() {
                out.push_str(&shadow_route_row("SHADOW_ROUTE", &window, flip, &route.base, &super::span::route_counts()));
                out.push_str(&super::direct::bridge::close_line());
                out.push('\n');
            }
            crate::info!("{}", out.trim_end());
        },
        ShadowStep::Lost => if let Some(window) = shadow.open.take() {
            shadow.route = None;
            crate::warn!("NPASS SHADOW_GAP label={SHADOW_LABEL} epoch={} reason=window_reset", window.epoch);
        },
    }
}

fn shadow_arm(first: u64, last: u64) -> Result<ShadowWindow, &'static str> {
    if !super::span::available() {
        return Err("walk_hooks_not_installed");
    }
    if readers::registry().is_none() {
        return Err("reader_sites_not_installed");
    }
    if !super::span::witnesses_active() {
        return Err("walk_witnesses_off");
    }
    let control = CONTROL.lock();
    if control.active.is_some() {
        return Err("npass_window_active");
    }
    let epoch = NEXT_EPOCH.fetch_add(1, Ordering::Relaxed);
    if epoch > readers::MAX_EPOCH.min(EPOCH_NUMBER).min(super::packet::EPOCH_LIMIT) {
        return Err("epoch_exhausted");
    }
    let sample = tune::native_pass_sample().clamp(1, super::MAX_SAMPLE_RATE);
    // No old submission seals a closed walk here: the reset lets this window's walks replace the last one's.
    super::span::reset();
    readers::prepare_projection();
    for cell in &LATE {
        cell.store(epoch << 32, Ordering::Relaxed);
    }
    WALK_ORDER.store((epoch << 32) | (sample << ORDINAL_BITS), Ordering::Relaxed);
    WALK_BALANCE.store(epoch << 32, Ordering::Relaxed);
    // Walks closed before the window are not its own.
    let _ = super::direct::members::take();
    let base = super::span::capture_counts(false);
    FIRST.store(first, Ordering::Relaxed);
    LAST.store(last, Ordering::Release);
    // Collect checked stream and index reads while this native window owns
    // the reader sites. This selects the two optional sites before arm
    // publishes their gates. It never certifies a stream or enables a draw.
    readers::set_stream_switch(true);
    // The proof lane observes the title's own hooks for this window, with no old-core input. It arms before the
    // readers publish its gates, and its first cut is taken before any of its rows. Only its report, joined
    // under `readers::proof`'s rules, can later credit a stream receipt; this window credits nothing itself.
    readers::proof::arm(epoch);
    readers::proof::shadow_cut(epoch, false, window_clock());
    EPOCH.store(epoch | NO_LEGACY_TIMING, Ordering::Release);
    readers::arm(epoch, true, true, readers::DEFAULT_OFF);
    drop(control);
    Ok(ShadowWindow { epoch, first, last, sample, base })
}

fn shadow_close(window: &ShadowWindow, flip: u64) -> String {
    let control = CONTROL.lock();
    // The proof lane's close cut, while it is still armed for this window.
    readers::proof::shadow_cut(window.epoch, true, window_clock());
    readers::stop();
    let _ = EPOCH.compare_exchange(window.epoch | NO_LEGACY_TIMING, 0, Ordering::AcqRel, Ordering::Relaxed);
    readers::set_stream_switch(false);
    let order = WALK_ORDER.swap(0, Ordering::Relaxed);
    let tally = WALK_BALANCE.swap(0, Ordering::Relaxed);
    let now = super::span::capture_counts(false);
    drop(control);
    let mut out = shadow_window_row(window, flip, order, tally, &now, u8::from(super::span::witnesses_active()));
    render_late(&mut out, SHADOW_LABEL, window.epoch);
    super::direct::members::render(&mut out, SHADOW_LABEL);
    // render_streams checks the captured epoch, not the current switch.
    // A missing row must remain distinct from zero failures.
    let before = out.len();
    readers::render_streams(&mut out, SHADOW_LABEL, window.epoch);
    if out.len() == before {
        let _ = writeln!(out, "NPASS SHADOW_GAP label={SHADOW_LABEL} epoch={} reason=stream_epoch_missing", window.epoch);
    }
    // The window's G6 and G7 report, bounded by its own cuts; a missing cut leaves every check undecided.
    readers::proof::render_shadow(&mut out, SHADOW_LABEL, window.epoch);
    out
}

/// The window's walk counts. Every count is a handling result: the shadow records, submits and presents nothing.
fn shadow_window_row(
    window: &ShadowWindow, flip: u64, order: u64, tally: u64, now: &[u64; super::span::COUNTERS], witnesses: u8,
) -> String {
    shadow_window_fields("SHADOW_WINDOW", "closed_at", window, flip, order, tally, now, witnesses)
}

/// `shadow_window_row`'s fields under another row kind and flip name, for a window that did not close
/// (`shadow_flush_open`): such a row never says `closed_at`.
#[allow(clippy::too_many_arguments)]
fn shadow_window_fields(
    kind: &str, at: &str, window: &ShadowWindow, flip: u64, order: u64, tally: u64,
    now: &[u64; super::span::COUNTERS], witnesses: u8,
) -> String {
    use super::span as s;
    let unavailable = || "unavailable".to_owned();
    let delta = |i: usize| now[i].saturating_sub(window.base[i]);
    let own_tally = tally >> 32 == window.epoch;
    let (entered, closed) = (tally & WALK_COUNT_MASK, (tally >> WALK_COUNT_BITS) & WALK_COUNT_MASK);
    let saturated = own_tally && (entered == WALK_COUNT_MASK || closed == WALK_COUNT_MASK);
    let (entered, closed) = if own_tally { (entered.to_string(), closed.to_string()) } else { (unavailable(), unavailable()) };
    let (eligible, sampled) = if order >> 32 == window.epoch {
        let eligible = order & ORDINAL_MASK;
        (eligible.to_string(), sampled_count(eligible, window.sample).to_string())
    } else {
        (unavailable(), unavailable())
    };
    let mut out = format!(
        "NPASS {kind} label={SHADOW_LABEL} epoch={} clock=native_gfx_flips first={} last={} {at}={flip} sample={} witnesses={witnesses} walks_entered={entered} walks_closed={closed} tally_saturated={} sample_eligible={eligible} sampled_walks={sampled} hits={} exits={} empty={} candidates={} visible={} wrong_kind={} eligibility_unreadable={} scope=checked_only owner=none",
        window.epoch, window.first, window.last, window.sample, u8::from(saturated),
        delta(s::HITS), delta(s::EXITS), delta(s::EMPTY), delta(s::CANDIDATES), delta(s::VISIBLE),
        delta(s::WRONG_KIND), delta(s::ELIGIBILITY_UNREADABLE),
    );
    for (name, index) in s::rejected_rows() {
        let n = delta(index);
        if n != 0 { let _ = write!(out, " reject.{name}={n}"); }
    }
    for (name, index) in s::read_failure_rows() {
        let n = delta(index);
        if n != 0 { let _ = write!(out, " read_failure.{name}={n}"); }
    }
    out.push('\n');
    out
}

/// The open window and its route base, taken out of the shadow for a flush. `None` when no window is open. The
/// shadow stops either way: a flush is the boot's last word on the window, and the host tick must not close it again.
fn shadow_take_open(shadow: &mut Shadow) -> Option<(ShadowWindow, Option<ShadowRoute>)> {
    shadow.stopped = true;
    let window = shadow.open.take()?;
    Some((window, shadow.route.take()))
}

/// The rows of a window the process ends inside (`shadow_flush_open`). The window counts are its own so far, under
/// `SHADOW_FLUSH` and `flushed_at`, never `SHADOW_WINDOW` and `closed_at`: the window did not close, its late
/// writers are unsettled and its stream and proof rows are not drawn. Handling counts only.
#[allow(clippy::too_many_arguments)]
fn shadow_flush_rows(
    window: &ShadowWindow, flip: u64, order: u64, tally: u64, now: &[u64; super::span::COUNTERS], witnesses: u8,
    route: Option<(&[u64; super::span::ROUTES], &[u64; super::span::ROUTES])>,
) -> String {
    let row = shadow_window_fields("SHADOW_FLUSH", "flushed_at", window, flip, order, tally, now, witnesses);
    let mut out = format!("{} window=incomplete reason=process_shutdown\n", row.trim_end());
    if let Some((base, routes)) = route {
        out.push_str(&shadow_route_row("SHADOW_FLUSH_ROUTE", window, flip, base, routes));
    }
    out
}

/// The process is ending. A window still open names its own tallies and flushes its direct counts, which the host
/// tick otherwise draws only at the window's close: pm11wi window 4 (flips 403 to 531) ended at flip 529 and left
/// `direct_input=pending_window_close` as its last word. Bounded: one pass, no wait on the host tick's lock (a tick
/// holding it is arming or closing the window and names it itself), no control lock, and no row that needs the
/// window's readers (the stream and proof rows stay undrawn). The direct counts are the walks closed since the
/// window armed, checked reads only: nothing here is recorded, completed or presented GPU work. The caller is the
/// process shutdown path, before it flushes the log.
pub(crate) fn shadow_flush_open() {
    if !SHADOW_CLOCK.load(Ordering::Acquire) {
        return;
    }
    let Some(mut shadow) = SHADOW.try_lock() else { return };
    let taken = shadow_take_open(&mut shadow);
    drop(shadow);
    let Some((window, route)) = taken else { return };
    let now = super::span::capture_counts(false);
    let routes = super::span::route_counts();
    let mut out = shadow_flush_rows(
        &window, window_clock(), WALK_ORDER.load(Ordering::Relaxed), WALK_BALANCE.load(Ordering::Relaxed), &now,
        u8::from(super::span::witnesses_active()), route.as_ref().map(|route| (&route.base, &routes)),
    );
    super::direct::members::render(&mut out, SHADOW_LABEL);
    out.push_str(&super::direct::bridge::close_line());
    crate::info!("{}", out.trim_end());
}

#[cfg(test)]
mod shadow_tests {
    use super::*;

    #[test]
    fn shadow_window_scores_on_the_native_clock_only() {
        let epoch = 5 | NO_LEGACY_TIMING;
        let last = 11 + SHADOW_FLIPS;
        // Positive: the native reader's flips inside first..last score the window.
        assert_eq!(scored_at(epoch, false, 11, last, 11), Some(5));
        assert_eq!(scored_at(epoch, false, 11, last, last - 1), Some(5));
        // Negative: the old acceptance clock stays at 0 in a native boot and never reaches the window.
        assert_eq!(scored_at(epoch, false, 11, last, 0), None);
        assert_eq!(scored_at(epoch, false, 11, last, last), None);
        // A shadow window is never a handover (packet ownership) window, and an unnumbered word scores nothing.
        assert_eq!(scored_at(epoch, true, 11, last, 11), None);
        assert_eq!(scored_at(NO_LEGACY_TIMING, false, 11, last, 11), None);
        assert_eq!(clock_from(true, || 42, || 0), 42);
        assert_eq!(clock_from(false, || 42, || 7), 7);
    }

    #[test]
    fn shadow_step_arms_waits_reports_and_names_a_lost_window() {
        let last = 11 + SHADOW_FLIPS;
        assert_eq!(shadow_step(None, 0, 10), ShadowStep::Arm { first: 11, last });
        assert_eq!(shadow_step(Some((5, last)), 5, 12), ShadowStep::Wait);
        // One flip of slack past the last for walks open at the edge.
        assert_eq!(shadow_step(Some((5, last)), 5, last), ShadowStep::Wait);
        assert_eq!(shadow_step(Some((5, last)), 5, last + 1), ShadowStep::Report);
        // Negative: an epoch that is no longer armed is a named gap, not a report.
        assert_eq!(shadow_step(Some((5, last)), 0, last + 1), ShadowStep::Lost);
        assert_eq!(shadow_step(Some((5, last)), 6, 12), ShadowStep::Lost);
        // Negative: a boot that never readied the shadow opens no window, whatever the clocks say.
        shadow_tick();
        assert!(SHADOW.lock().open.is_none());
    }

    #[test]
    fn shadow_row_counts_its_own_epoch_and_names_missing_tallies() {
        use super::super::span as s;
        let mut base = [0; s::COUNTERS];
        base[s::HITS] = 100;
        let window = ShadowWindow { epoch: 5, first: 11, last: 139, sample: 8, base };
        let mut now = base;
        now[s::HITS] = 130;
        now[s::EXITS] = 28;
        now[s::VISIBLE] = 9;
        let tally = (5 << 32) | (27 << WALK_COUNT_BITS) | 30;
        let order = (5 << 32) | (8 << ORDINAL_BITS) | 17;
        let row = shadow_window_row(&window, 140, order, tally, &now, 1);
        for field in [
            "label=NS", "epoch=5", "clock=native_gfx_flips", "first=11", "last=139", "closed_at=140", "walks_entered=30",
            "walks_closed=27", "tally_saturated=0", "sample_eligible=17", "sampled_walks=3", "hits=30", "exits=28",
            "visible=9", "scope=checked_only", "owner=none",
        ] {
            assert!(row.split_ascii_whitespace().any(|word| word == field), "{field}: {row}");
        }
        assert!(!row.contains(" reject.") && !row.contains(" read_failure."), "{row}");
        // Negative: tallies another epoch wrote are unavailable, never counted as this window's.
        let row = shadow_window_row(&window, 140, (6 << 32) | 17, (6 << 32) | 30, &now, 1);
        assert!(row.contains("walks_entered=unavailable walks_closed=unavailable"), "{row}");
        assert!(row.contains("sample_eligible=unavailable sampled_walks=unavailable"), "{row}");
    }

    #[test]
    fn shadow_streams_open_before_site_selection_and_close_after_capture() {
        let source = include_str!("report.rs");
        let arm = source.split_once("fn shadow_arm(").unwrap().1.split_once("fn shadow_close(").unwrap().0;
        assert!(arm.find("readers::set_stream_switch(true)").unwrap() < arm.find("readers::arm(").unwrap());
        assert!(arm.find("return Err(").unwrap() < arm.find("readers::set_stream_switch(true)").unwrap());
        let end = source.split_once("fn shadow_close(").unwrap().1.split_once("fn shadow_window_row(").unwrap().0;
        assert!(end.find("readers::stop()").unwrap() < end.find("readers::set_stream_switch(false)").unwrap());
        assert!(end.contains("readers::render_streams(&mut out, SHADOW_LABEL, window.epoch)"));
        assert!(end.contains("reason=stream_epoch_missing"));
        let before = &source[..source.find("fn shadow_arm(").unwrap()];
        assert!(!before.contains("readers::set_stream_switch(true)"));
    }

    #[test]
    fn shadow_window_reaches_no_old_core_or_packet_route() {
        let source = include_str!("report.rs");
        let start = source.find("// The native shadow window: `DS_NATIVE_SHADOW=1`").unwrap();
        let end = start + source[start..].find("mod shadow_tests").unwrap();
        let section = &source[start..end];
        for needle in [
            "packet::arm(", "packet::prepare(", "oldcore::", "handover::", "store_native_pass", "set_level(", "cp::",
            "exec::", "statefn::arm", "cost::arm", "price::arm", "spotcap::arm", "order::arm", "control.active =",
        ] {
            assert!(!section.contains(needle), "the shadow reaches {needle}");
        }
        // Positive: it arms the walk admission and the readers' capture itself.
        assert!(section.contains("super::span::admission(1)"));
        assert!(section.contains("readers::arm(epoch, true, true, readers::DEFAULT_OFF)"));
    }

    #[test]
    fn shadow_proof_lane_cuts_its_own_window_on_the_native_clock() {
        let source = include_str!("report.rs");
        let arm = source.split_once("fn shadow_arm(").unwrap().1.split_once("fn shadow_close(").unwrap().0;
        let at = |text: &str, needle: &str| text.find(needle).unwrap_or_else(|| panic!("missing {needle}"));
        // Positive: the lane arms, then cuts, before the readers publish any gate, and after every refusal.
        assert!(at(arm, "return Err(") < at(arm, "readers::proof::arm(epoch)"));
        assert!(at(arm, "readers::proof::arm(epoch)") < at(arm, "readers::proof::shadow_cut(epoch, false, window_clock())"));
        assert!(at(arm, "readers::proof::shadow_cut(epoch, false") < at(arm, "readers::arm(epoch, true, true"));
        let end = source.split_once("fn shadow_close(").unwrap().1.split_once("fn shadow_window_row(").unwrap().0;
        assert!(at(end, "readers::proof::shadow_cut(window.epoch, true, window_clock())") < at(end, "readers::stop()"));
        assert!(at(end, "readers::render_streams(") < at(end, "readers::proof::render_shadow(&mut out, SHADOW_LABEL, window.epoch)"));
        // Negative: the shadow never takes the acceptance clock's cut, report edges or seal (its flips come from
        // `window_clock`, native once the shadow is ready: `shadow_window_scores_on_the_native_clock_only`).
        let start = source.find("// The native shadow window: `DS_NATIVE_SHADOW=1`").unwrap();
        let section = &source[start..start + source[start..].find("mod shadow_tests").unwrap()];
        for needle in ["readers::proof::render(", "readers::proof::cut(", "capture_cut(", "seal_cost("] {
            let code = section.lines().filter(|line| !line.trim_start().starts_with("//")).any(|line| line.contains(needle));
            assert!(!code, "the shadow reaches {needle}");
        }
    }

    #[test]
    fn shadow_route_tells_a_lost_entry_from_a_title_that_made_no_call() {
        use super::super::span as s;
        let window = ShadowWindow { epoch: 4, first: 400, last: 528, sample: 8, base: [0; s::COUNTERS] };
        let base = [7; s::ROUTES];
        let with = |pairs: &[(usize, u64)]| {
            let mut now = base;
            for &(i, n) in pairs { now[i] += n; }
            now
        };
        // Negative control (pm11si windows 1 to 3): no title call, so no coverage and no loss.
        let idle = with(&[]);
        assert!(!route_moved(&base, &idle));
        let row = shadow_route_row("SHADOW_ROUTE", &window, 529, &base, &idle);
        for field in ["label=NS", "epoch=4", "first=400", "last=528", "at=529", "verdict=no_title_calls", "entry_calls=0",
            "issue_calls=0", "issue_unopened=0", "scope=handling_only", "owner=none"] {
            assert!(row.split_ascii_whitespace().any(|word| word == field), "{field}: {row}");
        }
        // Positive: the walk's issue return ran without its entry, so the entry was lost before the collector.
        let lost = with(&[(s::ROUTE_ISSUE, 5)]);
        assert!(route_moved(&base, &lost));
        let row = shadow_route_row("SHADOW_ACTIVE", &window, 447, &base, &lost);
        assert!(row.starts_with("NPASS SHADOW_ACTIVE label=NS epoch=4 ") && row.contains(" at=447 "), "{row}");
        assert!(row.contains("verdict=issues_without_entry") && row.contains(" issue_calls=5 "), "{row}");
        // Entries that never reached the book and entries that did are told apart; the deltas are the window's own.
        let stopped = with(&[(s::ROUTE_ENTRY, 3)]);
        assert_eq!(route_verdict(&std::array::from_fn(|i| stopped[i] - base[i])), "entries_stopped_before_book");
        let reached = with(&[(s::ROUTE_ENTRY, 3), (s::ROUTE_ENTRY_BOOK, 3), (s::ROUTE_ISSUE, 9)]);
        let row = shadow_route_row("SHADOW_ROUTE", &window, 529, &base, &reached);
        assert!(row.contains("verdict=entries_reached_book") && row.contains(" entry_calls=3 ") && row.contains(" entry_reached_book=3 "), "{row}");
        // A count that ran backwards (another boot's base) never shows as calls.
        let row = shadow_route_row("SHADOW_ROUTE", &window, 529, &reached, &base);
        assert!(row.contains("verdict=no_title_calls") && row.contains(" entry_calls=0 "), "{row}");
    }

    #[test]
    fn shadow_route_base_is_taken_before_the_window_arms_and_dropped_with_a_lost_window() {
        let source = include_str!("report.rs");
        let tick = source.split_once("pub(crate) fn shadow_tick() {").unwrap().1.split_once("fn shadow_arm(").unwrap().0;
        let at = |needle: &str| tick.find(needle).unwrap_or_else(|| panic!("missing {needle}"));
        assert!(at("let base = super::span::route_counts();") < at("match shadow_arm(first, last)"));
        assert!(at("ShadowStep::Wait =>") < at("\"SHADOW_ACTIVE\""));
        assert!(at("let mut out = shadow_close(&window, flip);") < at("\"SHADOW_ROUTE\""));
        assert!(at("ShadowStep::Lost =>") < at("shadow.route = None;"));
    }

    #[test]
    fn an_open_window_names_its_edges_with_its_own_tallies_and_never_a_zero_direct_count() {
        // pm11si window 4 (first 398, last 526): two walks entered at flip 447, none closed, the first sampled.
        let tally = (4 << 32) | 2;
        let order = (4 << 32) | (8 << ORDINAL_BITS) | 2;
        let row = edge_row(4, "entry_inputs_read", "members=3 stamp_complete=1 readers=1", 447, 4, 398, 526, tally, order);
        assert!(row.starts_with("NPASS SHADOW_EDGE label=NS epoch=4 clock=native_gfx_flips "), "{row}");
        for field in [
            "first=398", "last=526", "at=447", "state=window_open", "edge=entry_inputs_read", "members=3", "walks_entered=2",
            "walks_closed=0", "sample_eligible=2", "sampled_walks=1", "direct_input=pending_window_close",
            "typed_walks=pending_window_close", "direct_close=boot_cumulative",
        ] {
            assert!(row.split_ascii_whitespace().any(|word| word == field), "{field}: {row}");
        }
        assert!(row.ends_with(" scope=handling_only owner=none"), "{row}");
        // Negative: a late walk of a window already closed is named closed, and the next window's tallies are never
        // counted as its own.
        let row = edge_row(4, "exit_refused", "reason=cancelled", 530, 5, 531, 659, (5 << 32) | 9, (5 << 32) | 9);
        assert!(row.contains(" state=window_closed ") && !row.contains(" first=") && !row.contains(" last="), "{row}");
        assert!(row.contains("walks_entered=unavailable walks_closed=unavailable"), "{row}");
        assert!(row.contains("sample_eligible=unavailable sampled_walks=unavailable"), "{row}");
        // A boot without the native shadow names no edge.
        assert!(!SHADOW_CLOCK.load(Ordering::Acquire));
        assert_eq!(shadow_edge_row(4, "entry_in_window", ""), None);
    }

    #[test]
    fn shadow_active_carries_the_open_windows_counts_not_the_boots_direct_close() {
        use super::super::span as s;
        let window = ShadowWindow { epoch: 4, first: 398, last: 526, sample: 8, base: [0; s::COUNTERS] };
        let base = [0; s::ROUTES];
        let mut now = base;
        now[s::ROUTE_ENTRY] = 1;
        now[s::ROUTE_ENTRY_BOOK] = 1;
        let open = shadow_open_counts(4, (4 << 32) | 1, (4 << 32) | (8 << ORDINAL_BITS) | 1);
        let row = shadow_open_row("SHADOW_ACTIVE", &window, 447, &base, &now, &open);
        assert!(row.starts_with("NPASS SHADOW_ACTIVE label=NS epoch=4 ") && row.contains(" verdict=entries_reached_book "), "{row}");
        assert!(row.contains(" walks_entered=1 walks_closed=0 sample_eligible=1 sampled_walks=1 direct_input=pending_window_close "), "{row}");
        assert!(row.ends_with(" scope=handling_only owner=none") && row.matches("scope=").count() == 1, "{row}");
        // Negative: no direct count of the open window is printed as a number.
        assert!(!row.contains("DIRECT_CLOSE") && !row.contains(" closed=") && !row.contains(" walks="), "{row}");
        // The tick prints the bridge's boot counts only at the window's close, never while it is open.
        let source = include_str!("report.rs").replace('\r', "");
        let tick = source.split_once("pub(crate) fn shadow_tick() {").unwrap().1.split_once("fn shadow_arm(").unwrap().0;
        let wait = tick.split_once("ShadowStep::Wait =>").unwrap().1.split_once("ShadowStep::Arm {").unwrap().0;
        assert!(!wait.contains("close_line()") && wait.contains("shadow_open_row(\"SHADOW_ACTIVE\""));
        let close = tick.split_once("ShadowStep::Report =>").unwrap().1;
        assert!(close.contains("super::direct::bridge::close_line()"));
    }

    #[test]
    fn an_incomplete_window_flushes_its_own_tallies_and_never_claims_a_close() {
        use super::super::span as s;
        // pm11wi window 4 (flips 403 to 531): 12 walks entered and closed, three of the wrong kind, at flip 529.
        let window = ShadowWindow { epoch: 4, first: 403, last: 531, sample: 8, base: [0; s::COUNTERS] };
        let mut now = [0; s::COUNTERS];
        now[s::HITS] = 12;
        now[s::EXITS] = 12;
        now[s::WRONG_KIND] = 3;
        let tally = (4 << 32) | (12 << WALK_COUNT_BITS) | 12;
        let order = (4 << 32) | (8 << ORDINAL_BITS) | 11;
        let base = [0; s::ROUTES];
        let mut routes = base;
        routes[s::ROUTE_ENTRY] = 15;
        routes[s::ROUTE_ENTRY_BOOK] = 15;
        let rows = shadow_flush_rows(&window, 529, order, tally, &now, 1, Some((&base, &routes)));
        assert!(rows.starts_with("NPASS SHADOW_FLUSH label=NS epoch=4 "), "{rows}");
        let first = rows.lines().next().unwrap();
        for field in [
            "first=403", "last=531", "flushed_at=529", "walks_entered=12", "walks_closed=12", "sample_eligible=11",
            "wrong_kind=3", "window=incomplete", "reason=process_shutdown",
        ] {
            assert!(first.split_ascii_whitespace().any(|word| word == field), "{field}: {first}");
        }
        // Negative: the flushed window never says it closed.
        assert!(!rows.contains("closed_at") && !rows.contains("SHADOW_WINDOW"), "{rows}");
        let route = rows.lines().nth(1).unwrap();
        assert!(route.starts_with("NPASS SHADOW_FLUSH_ROUTE ") && route.contains("verdict=entries_reached_book"), "{route}");
        // Negative: another epoch's tallies stay unavailable, and a window without a route base names no route row.
        let other = shadow_flush_rows(&window, 529, (5 << 32) | 1, (5 << 32) | 1, &now, 1, None);
        assert!(other.contains("walks_entered=unavailable walks_closed=unavailable"), "{other}");
        assert_eq!(other.lines().count(), 1, "{other}");
        // The closed row keeps its own name and flip key.
        let closed = shadow_window_row(&window, 532, order, tally, &now, 1);
        assert!(closed.starts_with("NPASS SHADOW_WINDOW ") && closed.contains(" closed_at=532 "), "{closed}");
    }

    #[test]
    fn a_flush_takes_only_an_open_window_and_stops_the_tick_either_way() {
        use super::super::span as s;
        let mut empty = Shadow { open: None, stopped: false, route: None };
        assert!(shadow_take_open(&mut empty).is_none());
        assert!(empty.stopped);
        let window = ShadowWindow { epoch: 4, first: 403, last: 531, sample: 8, base: [0; s::COUNTERS] };
        let mut shadow = Shadow {
            open: Some(window), stopped: false, route: Some(ShadowRoute { base: [0; s::ROUTES], announced: true }),
        };
        let (taken, route) = shadow_take_open(&mut shadow).unwrap();
        assert_eq!(taken.epoch, 4);
        assert!(route.is_some());
        // Positive: the host tick finds nothing left to close or report a second time.
        assert!(shadow.open.is_none() && shadow.route.is_none() && shadow.stopped);
        assert!(shadow_take_open(&mut shadow).is_none());
        // Negative: a boot without the native shadow flushes nothing.
        assert!(!SHADOW_CLOCK.load(Ordering::Acquire));
        shadow_flush_open();
        // The flush never waits on the host tick's lock or the window control.
        let source = include_str!("report.rs");
        let flush = source.split_once("pub(crate) fn shadow_flush_open() {").unwrap().1.split_once("#[cfg(test)]").unwrap().0;
        assert!(flush.contains("SHADOW.try_lock()") && !flush.contains("SHADOW.lock()") && !flush.contains("CONTROL.lock()"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // (The one lock every test that writes `D1_KEYS_ARMED` holds: `arm_window` and `reset` write it too.)
    use super::super::direct::counts::ARM_TEST;

    #[test]
    fn c2_report_windows_fixture() {
        use crate::hle::libs::videoout::FlipReceipt;
        use super::super::packet::c3::{Mode, Score};
        use std::sync::Arc;

        const CHILD: &str = "NPASS_C2_REPORT_FIXTURE";
        const LABELS: &[&str] = &[
            "X", "S", "A", "H", "E1", "A2", "K", "K2", "K2T", "N", "U", "F", "R",
            "W", "W0", "W2", "TM", "T", "L", "A3", "P", "A4", "O1", "O2", "O3",
        ];
        if std::env::var_os(CHILD).is_some() {
            // Use fresh packet totals and deterministic flip edges for every report.
            crate::hle::kernel::time::init_fixture(4_000_000_000);
            super::super::packet::install();
            for (index, &label) in LABELS.iter().enumerate() {
                let (_, level, rcs, sample, reader_capture, reader_disables) = arm_settings(label).unwrap();
                let words: &[&str] = match label {
                    "N" | "U" => &["view=6", "preset_hook", "native_emit=2"],
                    "F" => &["view=6", "preset_hook", "native_emit=4"],
                    "K2" => &["view=6", "preset_hook"],
                    "TM" => &["view=6", "oldcore_time=match"],
                    "T" => &["view=6", "oldcore_time=timed"],
                    _ => &["view=6"],
                };
                let options = ArmOptions::parse(words.iter().copied()).unwrap().packet_options(label).unwrap();
                let epoch = index as u64 + 1;
                let c3 = options.c2w.then(|| Arc::new(Score::new(epoch, match label {
                    "U" => Mode::ForcedOld, "F" => Mode::DepthWritesOff, _ => Mode::Native,
                })));
                let intervals = if c3.is_some() { 32 } else if level == 3 { SHORT_INTERVALS } else { LONG_INTERVALS };
                let window = Window {
                    shader_work: Default::default(),
                    oldcore: None, w2: None, c3, meter_edges: false, label, epoch, level, rcs, sample,
                    reader_capture, seal_order: false, lower_draw: false, reader_proof: false,
                    draw_sites: false, options, reader_disables, tsc_pair_ticks: 2.0,
                    intervals, pair_ticks: 3.0, price: None,
                    handover: (level == 3).then(|| super::super::handover::Score::arm(epoch).unwrap()),
                    wholepass: None,
                    origin: Some((100, 1_000)),
                };
                let edges = |sequence| Some(flightrec::AcceptedFlip {
                    sequence, submission: sequence, tick: sequence * 10,
                    receipt: FlipReceipt { display_ordinal: sequence, generation: 1, ticket: None },
                });
                let shown = |ordinal| Some(flightrec::PresentedFlip {
                    ordinal, generation: 1, tick: ordinal * 10, shown: ordinal * 10 + 1,
                });
                let cut = |sequence| {
                    let mut fields = [0; CUT_FIELDS];
                    fields[0] = sequence * 128;
                    fields[4..UPLOADS].copy_from_slice(&[level, rcs, 0, sample]);
                    Some(fields)
                };
                let report = window.render_with_edges(0, 0, 0, true, Default::default(), edges, shown, cut, None, None);
                println!("BEGIN C2 WINDOW {label}\n{report}END C2 WINDOW {label}");
            }
            return;
        }

        let module = module_path!().split_once("::").unwrap().1;
        let fixture = format!("{module}::c2_report_windows_fixture");
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &fixture, "--nocapture"]).env(CHILD, "1").output().unwrap();
        assert!(child.status.success(), "{}", String::from_utf8_lossy(&child.stderr));
        let dump = String::from_utf8(child.stdout).unwrap();
        for &label in LABELS {
            let begin = format!("BEGIN C2 WINDOW {label}");
            let end = format!("END C2 WINDOW {label}");
            let lines: Vec<_> = dump.lines().skip_while(|line| !line.ends_with(&begin)).skip(1)
                .take_while(|line| *line != end).collect();
            assert!(lines.first().is_some_and(|line| line.starts_with("NPASS WINDOW ")), "missing {label} report");
            let rows: Vec<_> = lines.iter().enumerate()
                .filter(|(_, line)| line.starts_with("NPASS C2 label=") || line.starts_with("NPASS C2_PRICE ")
                    || line.starts_with("NPASS C2_SMOKE ")).collect();
            if c3_label(label) {
                assert_eq!(rows.len(), 3, "{label}");
                for ((index, line), (offset, kind)) in rows.iter().zip(["C2", "C2_PRICE", "C2_SMOKE"].into_iter().enumerate()) {
                    assert_eq!(*index, rows[0].0 + offset, "{label}");
                    assert!(line.starts_with(&format!("NPASS {kind} label={label} ")), "{line}");
                }
            } else {
                assert!(rows.is_empty(), "{label} printed C2 census rows");
                assert!(!lines.iter().any(|line| line.starts_with("NPASS C3")), "{label} printed C3 rows");
            }
        }
    }

    #[test]
    fn wholepass_old_controls_are_opt_in_and_cannot_emit_native() {
        let ia = ArmOptions::parse(["preset_hook", "member_ids", "view=6"]).unwrap();
        for label in ["IA", "IA2"] {
            assert!(packet_only_label(label));
            assert!(ia.packet_options(label).unwrap().validate(1, false, 128).is_ok());
            assert!(ia.validate(1, false, 8).is_err());
            assert!(!ia.c2w);
        }
        assert!(ArmOptions::default().packet_options("IA").is_err());
        assert!(ia.packet_options("A").is_err());
        assert!(ArmOptions::parse(["preset_hook", "member_ids", "view=6", "native_emit=2"])
            .unwrap().packet_options("IA").is_err());
        assert!(!ArmOptions::default().member_ids);
    }

    #[test]
    fn share_expands_by_actual_eligible_walks_and_sample_size() {
        assert_eq!(scale_sample(184, 23).map(|weight| 450.0 * weight / 8.0), Some(450.0));
        assert_eq!(scale_sample(246, 31).map(|weight| 989.0 * weight / 8.0), Some(989.0 * (246.0 / 31.0) / 8.0));
        assert_eq!(scale_sample(246, 0), None);
        assert_eq!(scale_sample(1, 2), None);
    }

    #[test]
    fn late_split_keeps_site_source_and_epoch_separate() {
        let epoch = 2;
        let counts = std::array::from_fn(|_| AtomicU64::new(epoch << 32));
        record_late(&counts, epoch, WriterSite::Exit, 1, None);
        record_late(&counts, epoch, WriterSite::Seal, (1 << 1) | (1 << 2), None);
        record_late(&counts, epoch, WriterSite::Settlement, 1 << 5, Some(Reject::LateFill));
        record_late(&counts, epoch, WriterSite::Settlement, 0, Some(Reject::WriterGap));
        record_late(&counts, epoch - 1, WriterSite::Exit, 1, None);
        let get = |site: usize, field: usize| counts[site * LATE_STRIDE + field].load(Ordering::Relaxed) as u32;
        assert_eq!((get(0, 0), get(0, 1), get(0, 2)), (1, 1, 0));
        assert_eq!((get(1, 0), get(1, 2), get(1, 3)), (1, 1, 1));
        assert_eq!((get(2, 0), get(2, 6), get(2, 7), get(2, 8)), (1, 1, 1, 1));
    }

    #[test]
    fn arm_labels_choose_hooks_only_and_bracketing_off() {
        assert_eq!(arm_settings("S"), Some(("S", 3, 0, 0, false, readers::DEFAULT_OFF)));
        assert_eq!(arm_settings("X"), Some(("X", 0, 0, 8, false, readers::DEFAULT_OFF)));
        assert_eq!(arm_settings("H"), Some(("H", 1, 0, 0, false, readers::DEFAULT_OFF)));
        assert_eq!(arm_settings("E1"), Some(("E1", 1, 0, 0, false, readers::DEFAULT_OFF)));
        assert_eq!(arm_settings("A4"), Some(("A4", 0, 0, 8, false, readers::DEFAULT_OFF)));
        assert_eq!(arm_settings("L"), Some(("L", 1, 0, 8, true, readers::DEFAULT_OFF)));
        assert_eq!(arm_settings("P"), Some(("P", 1, 2, 8, false, readers::DEFAULT_OFF)));
        for label in ["X", "O1", "A", "A2", "A3", "A4", "O2", "O3"] {
            assert_eq!(arm_settings(label), Some((label, 0, 0, 8, false, readers::DEFAULT_OFF)));
            assert!(USAGE.contains(label));
        }
        assert!(arm_settings("A5").is_none());
    }

    #[test]
    fn long_arm_keeps_128_flip_cuts_and_both_guards() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::long_arm_keeps_128_flip_cuts_and_both_guards")) {
            return;
        }
        use crate::hle::libs::videoout::FlipReceipt;

        let _serial = ARM_TEST.lock();
        let owner = flightrec::MeasurementOwner::NativePass;
        flightrec::measurement_enable(owner, true);
        arm("A", "128", []).unwrap();
        let mut window = CONTROL.lock().active.take().unwrap();
        reset().unwrap();
        flightrec::measurement_enable(owner, false);
        assert_eq!(window.intervals, 128);
        assert!(!window.draw_sites);

        // Start near the ring end so the scored interval crosses a wrap.
        let after = CUT_SLOTS as u64 - 3;
        window.origin = Some((after, after * 10));
        let edges = |sequence| Some(flightrec::AcceptedFlip {
            sequence, submission: sequence,
            receipt: FlipReceipt { display_ordinal: sequence, generation: 1, ticket: None },
            tick: sequence * 10,
        });
        let shown = |ordinal| Some(flightrec::PresentedFlip {
            ordinal, generation: 1, tick: ordinal * 10, shown: ordinal * 10 + 1,
        });
        let cuts: Vec<_> = (0..CUT_SLOTS).map(|_| flightrec::MeasurementSlot::new()).collect();
        for sequence in after + 1..=after + 131 {
            let mut fields = [0; CUT_FIELDS];
            fields[0] = sequence;
            fields[7] = 8;
            cuts[sequence as usize % CUT_SLOTS].write(sequence, fields);
        }
        let read = |sequence| cuts[sequence as usize % CUT_SLOTS].read(sequence);
        let report = window.render_with_edges(0, 0, 0, true, Default::default(), edges, shown, read, None, None);
        let header = report.lines().next().unwrap();
        assert!(header.contains("shown=129 intervals=128 frame_ticks=1280"));
        assert!(header.contains("complete=1"));
        assert_eq!(report.lines().filter(|line| line.starts_with("NPASS FLIP ")).count(), 128);
        let unfinished = window.render_with_edges(0, 0, 0, false, Default::default(), edges, shown, read, None, None);
        assert!(unfinished.lines().next().unwrap().contains("complete=0"));
        let submissions = super::super::packet::SubmissionStatus { losses: 0, in_flight: 1 };
        let unfinished = window.render_with_edges(0, 0, 0, true, submissions, edges, shown, read, None, None);
        assert!(unfinished.lines().next().unwrap().contains("complete=0"));

        let missing_guard = |ordinal| (ordinal != after + 131).then(|| shown(ordinal)).flatten();
        let report = window.render_with_edges(0, 0, 0, true, Default::default(), edges, missing_guard, read, None, None);
        assert!(report.lines().next().unwrap().contains("complete=0"));
    }

    #[test]
    fn packet_cost_options_are_valid_on_packet_labels_only() {
        let options = ArmOptions::parse(["site_timers", "legacy_reads"]).unwrap();
        for label in ["K", "K2", "K2T", "R", "L"] {
            let armed = options.packet_options(label).unwrap();
            assert!(armed.site_timers && armed.legacy_reads && armed.armed_ro_reads);
        }
        assert!(options.packet_options("A").is_err());
    }

    #[test]
    fn clip_stamp_replay_refuses_an_arm_during_replay() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::clip_stamp_replay_refuses_an_arm_during_replay")) {
            return;
        }
        let _serial = ARM_TEST.lock();
        let owner = flightrec::MeasurementOwner::NativePass;
        flightrec::measurement_enable(owner, true);
        let attempt = |words: &[&str]| arm_window("K2", "8", words.iter().copied(),
            || [1, 0, 0, 1], |_| Err("reached hook checks"));
        let before = CONTROL.lock().clip_stamp_replay;
        crate::gpu::replay::set_active_for_test(true);
        let refused = arm_window("K2", "8", ["clip_hooks", "clip_stamp"], || [1, 0, 0, 1], |_| Ok(()));
        if refused.is_ok() { reset().unwrap(); }
        let hooks_only = attempt(&["clip_hooks"]);
        crate::gpu::replay::set_active_for_test(false);
        let after = attempt(&["clip_hooks", "clip_stamp"]);
        flightrec::measurement_enable(owner, false);
        assert_eq!(refused, Err("clip_stamp_replay"));
        assert_eq!(hooks_only, Err("reached hook checks"));
        assert_eq!(after, Err("reached hook checks"));
        assert_eq!(CONTROL.lock().clip_stamp_replay, before + 1);
    }

    #[test]
    fn clip_stamp_diag_needs_clip_stamp_and_is_off_by_default() {
        assert!(!ArmOptions::parse(["clip_hooks", "clip_stamp"]).unwrap().clip_stamp_diag);
        assert!(ArmOptions::parse(["clip_hooks", "clip_stamp", "clip_stamp_diag"]).unwrap().packet_options("K2").unwrap().clip_stamp_diag);
        assert!(ArmOptions::parse(["clip_hooks", "clip_stamp_diag"]).unwrap().packet_options("K2").is_err());
    }

    #[test]
    fn clip_stamp_has_one_mode_and_the_walk_mode_is_gone() {
        assert!(ArmOptions::parse(["clip_hooks", "clip_stamp"]).unwrap().packet_options("K2").is_ok());
        assert!(ArmOptions::parse(["clip_hooks", "clip_stamp", "clip_stamp_mode=walk"]).is_err());
        assert!(ArmOptions::parse(["clip_hooks", "clip_stamp", "clip_stamp_mode=hash"]).is_err());
    }

    #[test]
    fn packet_defaults_to_armed_reads_with_a_k_only_refusal_override() {
        let (_, level, rcs, sample, reader_capture, disables) = arm_settings("K").unwrap();
        for label in ["K2", "K2T", "R"] {
            assert_eq!(arm_settings(label), Some((label, level, rcs, sample, reader_capture, disables)));
        }
        for label in ["K", "K2", "K2T", "R"] {
            assert!(packet_only_label(label));
            assert!(packet_label(label));
        }
        for label in ["K", "K2", "K2T", "R", "L"] {
            assert!(ArmOptions::default().packet_options(label).unwrap().armed_ro_reads);
        }
        assert!(!ArmOptions::default().packet_options("A").unwrap().armed_ro_reads);
        let refuse = ArmOptions::parse(["refuse_armed"]).unwrap();
        assert!(!refuse.packet_options("K").unwrap().armed_ro_reads);
        for label in ["K2", "K2T", "R", "L", "A"] { assert!(refuse.packet_options(label).is_err()); }
        assert!(ArmOptions::parse(["armed_ro_reads", "refuse_armed"]).unwrap().packet_options("K").is_err());
        let explicit = ArmOptions::parse(["armed_ro_reads"]).unwrap();
        assert!(explicit.packet_options("K").unwrap().armed_ro_reads);
        assert!(explicit.packet_options("A").is_err());
        let witness = ArmOptions::parse(["witness_b"]).unwrap();
        assert!(witness.packet_options("K").unwrap().witness_b);
        assert!(witness.packet_options("K").unwrap().armed_ro_reads);
        let witness_control = ArmOptions::parse(["witness_b", "refuse_armed"]).unwrap().packet_options("K").unwrap();
        assert!(witness_control.witness_b);
        assert!(!witness_control.armed_ro_reads);
        assert!(witness.packet_options("A").is_err());
        for label in ["K", "K2", "L"] {
            assert!(!ArmOptions::default().packet_options(label).unwrap().witness_b);
        }
    }

    #[test]
    fn oldcore_boot_opt_in_requires_a_meter_arm_in_the_plan() {
        let baseline = "print \"dsport-control: npass arm A 128\"\n";
        assert!(!plan_requests_oldcore(baseline));
        assert!(!plan_requests_oldcore("// print \"dsport-control: npass arm T 128 oldcore_time=timed\""));
        assert!(!plan_requests_oldcore("print \"dsport-control: npass arm K2 128 oldcore_time=timed\""));
        assert!(!plan_requests_oldcore("print \"dsport-control: npass arm TM 128 oldcore_time=timed\""));
        assert!(plan_requests_oldcore("print \"dsport-control: npass arm TM 128 oldcore_time=match view=6\""));
        assert!(plan_requests_oldcore("print \"dsport-control: npass arm T 128 oldcore_time=timed view=6\""));
    }

    #[test]
    fn oldcore_timing_labels_keep_packet_capture_off() {
        for (label, word, mode) in [
            ("TM", "oldcore_time=match", oldcore::Mode::Match),
            ("T", "oldcore_time=timed", oldcore::Mode::Timed),
        ] {
            let (_, level, rcs, sample, capture, _) = arm_settings(label).unwrap();
            assert_eq!((level, rcs, sample, capture), (1, 0, 1, false));
            assert!(!packet_label(label));
            let options = ArmOptions::parse([word]).unwrap();
            assert_eq!(options.packet_options(label).unwrap().oldcore_time, mode);
            for other in ["A", "K2", "W"] {
                assert!(options.packet_options(other).is_err());
            }
            assert!(ArmOptions::default().packet_options(label).is_err());
        }
    }

    #[test]
    fn oldcore_fail_is_an_opt_in_on_the_meter_labels_only() {
        assert!(!ArmOptions::parse(["oldcore_time=timed"]).unwrap().oldcore_fail);
        for (label, word) in [("TM", "oldcore_time=match"), ("T", "oldcore_time=timed")] {
            let on = ArmOptions::parse([word, "oldcore_fail=1"]).unwrap();
            assert!(on.packet_options(label).unwrap().oldcore_fail);
        }
        assert!(ArmOptions::parse(["oldcore_fail=1"]).unwrap().packet_options("A").is_err());
        assert!(ArmOptions::parse(["oldcore_fail=0"]).is_err());
        assert!(USAGE.contains("[oldcore_fail=1]"));
    }

    #[test]
    fn rres_w_has_k2_packet_settings() {
        let (_, level, rcs, sample, capture, disables) = arm_settings("K2").unwrap();
        for label in ["W", "W0"] {
            assert_eq!(arm_settings(label), Some((label, level, rcs, sample, capture, disables)));
            assert!(packet_only_label(label));
            assert!(rres_label(label));
            assert_eq!(ArmOptions::default().packet_options(label), ArmOptions::default().packet_options("K2"));
        }
    }

    #[test]
    fn rres_w0_sync_cause_is_explicit_and_w0_only() {
        let options = ArmOptions::parse(["w0_sync_cause=1"]).unwrap();
        assert!(options.packet_options("W0").unwrap().w0_sync_cause);
        for label in ["A", "K2", "W", "W2"] {
            assert!(options.packet_options(label).is_err());
        }
        assert!(!ArmOptions::default().packet_options("W0").unwrap().w0_sync_cause);
    }

    #[test]
    fn round_10_runner_words_arm_the_combined_window() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::round_10_runner_words_arm_the_combined_window")) {
            return;
        }
        let _serial = ARM_TEST.lock();
        let owner = flightrec::MeasurementOwner::NativePass;
        flightrec::measurement_enable(owner, true);
        for (line, expected) in [
            ("L 128 seal_order=1 lower_draw fam2_rows setters", ArmOptions {
                seal_order: true, lower_draw: true, fam2_rows: true, setters: true, ..ArmOptions::default()
            }),
            ("H 128 reader_proof=1", ArmOptions { reader_proof: true, ..ArmOptions::default() }),
            ("L 128", ArmOptions::default()),
            ("E1 128 draw_sites=1", ArmOptions { draw_sites: true, ..ArmOptions::default() }),
        ] {
            let mut parts = line.split_whitespace();
            let label = parts.next().unwrap();
            let intervals = parts.next().unwrap();
            let (_, level, rcs, sample, _, _) = arm_settings(label).unwrap();
            let expected = ArmOptions { armed_ro_reads: packet_label(label), ..expected };
            arm_window(label, intervals, parts, || [level, rcs, 0, sample], |options| {
                // Title fingerprints are covered by installation checks.
                assert_eq!(options, expected);
                Ok(())
            }).unwrap();
            {
                let control = CONTROL.lock();
                let window = control.active.as_ref().unwrap();
                assert_eq!(window.options, expected);
                assert_eq!(window.intervals, 128);
                assert_eq!(super::super::witness::lower_draw::epoch() == window.epoch, expected.lower_draw);
                assert_eq!(readers::proof::active() == window.epoch, expected.reader_proof);
            }
            reset().unwrap();
        }
        flightrec::measurement_enable(owner, false);
        let all = ArmOptions::parse("setters draw_sites=1 reader_proof=1 fam2_rows lower_draw seal_order=1".split_whitespace()).unwrap();
        assert!(all.seal_order && all.lower_draw && all.fam2_rows && all.draw_sites && all.reader_proof && all.setters);
        assert!(all.validate(1, true, 128).is_err());
        assert!(all.validate(1, false, 128).is_err());
    }

    #[test]
    fn arm_refuses_every_other_interval_length() {
        if !crate::mem::test_state::isolated(concat!(module_path!(), "::arm_refuses_every_other_interval_length")) {
            return;
        }
        assert_eq!(arm_intervals("8"), Ok(8));
        assert_eq!(arm_intervals("128"), Ok(128));
        for invalid in ["", "0", "7", "9", "16", "127", "129", "0128", "eight"] {
            assert_eq!(arm("A", invalid, []), Err(USAGE));
        }
    }

    #[test]
    fn walk_balance_follows_entry_epoch() {
        let tally = AtomicU64::new(9 << 32);
        let refused = AtomicU64::new(0);
        add_walk_balance(&tally, &refused, 9, false);
        add_walk_balance(&tally, &refused, 8, true);
        assert_eq!(tally.load(Ordering::Relaxed), (9 << 32) | 1);
        add_walk_balance(&tally, &refused, 9, true);
        assert_eq!(tally.load(Ordering::Relaxed), (9 << 32) | (1 << WALK_COUNT_BITS) | 1);
        assert_eq!(refused.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn cut_balances_an_open_walk_before_a_late_close_hits_the_next_epoch() {
        let tally = AtomicU64::new(9 << 32);
        let refused = AtomicU64::new(0);
        let order = (9 << 32) | (1 << ORDINAL_BITS);
        let first = [tally.load(Ordering::Relaxed), order, 0];
        add_walk_balance(&tally, &refused, 9, false);
        let last = [tally.swap(10 << 32, Ordering::Relaxed), order + 1, 0];
        add_walk_balance(&tally, &refused, 9, true);
        let edge = WalkEdges::read(9, 1, first, last).unwrap();
        assert_eq!(edge, WalkEdges { entered: 1, closed: 0, open_first: 0, open_last: 1, eligible: 1, sampled: 1, refused: 0 });
        assert_eq!(refused.load(Ordering::Relaxed), 1);
        assert_eq!(tally.load(Ordering::Relaxed), 10 << 32);
    }

    #[test]
    fn sample_rate_uses_zero_based_window_order() {
        let epoch = 3;
        for (rate, expected) in [(0, vec![]), (1, (0..17).collect()), (8, vec![0, 8, 16])] {
            let order = AtomicU64::new((epoch << 32) | (rate << ORDINAL_BITS));
            assert!(next_walk(&order, epoch - 1, true).is_none());
            let selected: Vec<_> = (0..17).filter_map(|ordinal| {
                assert!(next_walk(&order, epoch, false).is_none());
                let index = next_walk(&order, epoch, true)?;
                assert_eq!(index, ordinal as u64 / rate);
                Some(ordinal)
            }).collect();
            assert_eq!(selected, expected);
            let walks = order.load(Ordering::Relaxed) & ORDINAL_MASK;
            assert_eq!(walks, 17);
            assert_eq!(sampled_count(walks, rate), selected.len() as u64);
        }
    }
}

mod wholepass_report {
    use std::collections::{BTreeMap, BTreeSet};
    use std::fmt::Write;
    use std::sync::{Arc, atomic::Ordering};

    use super::super::direct::counts::C2_PHASES;
    use super::wholepass::{Event, Frame, MemberId, PassId, Recorder, Settled, Setup, Side, WindowData, field, per, view_field};

    #[derive(Default)]
    struct NativePass {
        parts: u64,
        members: u64,
        phases: [f64; C2_PHASES.len()],
        setup: [f64; 4],
        setup_available: bool,
        waited: u64,
        wait: f64,
        overhead: f64,
        bad: bool,
    }

    impl NativePass {
        fn phases_us(&self) -> f64 { self.phases.iter().sum() }
        fn total_us(&self) -> f64 { self.phases_us() + self.setup.iter().sum::<f64>() }
    }

    fn keyed_row(out: &mut String, label: &str, data: &WindowData, pass: PassId, side: &str,
        members: u64, setup: Option<f64>, draw: Option<f64>, wait: Option<f64>, total: Option<f64>,
    ) {
        let _ = writeln!(out, "NPASS D1_PASS_COST label={label} view={} pass_id={pass} side={side} members={members} setup_available={} draw_us={} setup_us={} sync_wait_us={} total_us={}",
            view_field(data.recorder.view), u8::from(setup.is_some()), field(draw), field(setup), field(wait), field(total));
    }

    fn native_cost(out: &mut String, label: &str, data: &WindowData, hz: u64, retained: usize) -> Option<(f64, f64, f64)> {
        let mut passes = BTreeMap::<_, NativePass>::new();
        let mut threads = BTreeMap::<_, f64>::new();
        let mut refused = (None::<u64>, None::<u64>);
        let mut refused_bad = [false; 2];
        let scale = 1e6 / hz as f64;
        let qpc_valid = hz > 0 && data.pair.is_finite() && data.pair > 0.0;
        let tsc = data.tsc_scale();
        let owned = data.owned();
        let submitted = data.submitted();
        let mut setups = data.setups();
        for event in data.events() {
            match event {
                Event::Owned { pass, members, price, .. } => {
                    let row = passes.entry(pass).or_default();
                    row.parts += 1;
                    row.members += u64::from(members);
                    row.bad |= !price.complete();
                    row.waited += price.waited_parts;
                    row.wait += (price.wait_ticks as f64 - price.wait_pairs as f64 * data.pair).max(0.0) * scale;
                    for (i, sum) in row.phases.iter_mut().enumerate() {
                        let overhead = price.pairs[i] as f64 * data.pair;
                        let net = (price.ticks[i] as f64 - overhead).max(0.0) * scale;
                        row.overhead += overhead * scale;
                        *sum += net;
                        *threads.entry(price.thread).or_default() += net;
                    }
                }
                Event::Refused { capture, preflight } => {
                    refused_bad[0] |= capture.is_none();
                    refused_bad[1] |= preflight.is_none();
                    if let Some(ticks) = capture { *refused.0.get_or_insert(0) += ticks; }
                    if let Some(ticks) = preflight { *refused.1.get_or_insert(0) += ticks; }
                }
                _ => {}
            }
        }
        for event in data.events() {
            if let Event::Setup { pass, ticks: Some(ticks), thread, .. } = event
                && owned.contains_key(&pass) && let Some(tsc) = tsc
            {
                *threads.entry(thread).or_default() += (ticks as f64 - data.tsc_pair).max(0.0) * tsc;
            }
        }

        let mut all = NativePass::default();
        let mut setup_passes = 0;
        let identities_valid = !data.recorder.records_members() || data.identities_complete();
        let mut bad = !data.complete() || !qpc_valid || tsc.is_none()
            || !identities_valid
            || submitted.iter().any(|(pass, &(_, native))| native > 0 && !owned.contains_key(pass));
        for (&pass, row) in &mut passes {
            let (_, expected, consistent) = owned[&pass];
            let setup = setups.remove(&pass);
            if let (Some(setup), Some(tsc)) = (setup, tsc) {
                row.setup_available = setup.matches(expected) && consistent && data.complete();
                row.setup = setup.net(data.tsc_pair).map(|ticks| ticks * tsc);
                row.overhead += setup.pairs.iter().sum::<u64>() as f64 * data.tsc_pair * tsc;
            }
            row.bad |= submitted.get(&pass) != Some(&(0, row.members));
            let phases_proved = !row.bad && data.complete() && qpc_valid
                && identities_valid;
            let setup = row.setup_available.then(|| row.setup.iter().sum());
            keyed_row(out, label, data, pass, "native", row.members, setup,
                phases_proved.then(|| row.phases_us()), phases_proved.then_some(row.wait),
                (phases_proved && setup.is_some()).then(|| row.total_us()));

            bad |= !row.setup_available || row.bad;
            setup_passes += usize::from(row.setup_available);
            all.parts += row.parts;
            all.members += row.members;
            all.waited += row.waited;
            all.wait += row.wait;
            all.overhead += row.overhead;
            for (sum, net) in all.phases.iter_mut().zip(row.phases) { *sum += net; }
            for (sum, net) in all.setup.iter_mut().zip(row.setup) { *sum += net; }
        }
        bad |= !setups.is_empty();
        let status = if all.members == 0 { "HOLD" } else if bad { "NOT_RUN" } else { "OK" };
        let ok = status == "OK";
        let flips = data.frame.flips as u64;
        let price = |n| field(ok.then_some(n));
        let total = all.total_us();
        let mut line = String::new();
        let _ = write!(line, "NPASS NATIVE_COST label={label} view={} flips={flips} owned_parts={} owned_members={} status={status} c2_us_per_member={} c2_us_per_flip={}",
            view_field(data.recorder.view), all.parts, all.members, price(per(total, all.members)), price(per(total, flips)));
        for (name, us) in C2_PHASES.into_iter().zip(all.phases) {
            let _ = write!(line, " {name}_us={}", price(us));
        }
        let [begin, clear, fused, close] = all.setup;
        let high = data.recorder.memory_high.load(Ordering::Relaxed).checked_sub(1);
        let storage = data.recorder.storage_bytes() + retained;
        let memory = |bytes: Option<usize>| bytes.filter(|_| ok).map_or_else(|| "unavailable".into(), |n| n.to_string());
        let refusal = |ticks: Option<u64>, bad: bool| field(ticks.filter(|_| ok && !bad).map(|ticks| ticks as f64 * scale));
        let waited = memory(Some(all.waited as usize));
        let largest = threads.values().copied().reduce(f64::max);
        let _ = writeln!(line, " setup_passes={setup_passes} setup_available={} setup_us={} setup_begin_us={} setup_clear_us={} setup_fused_us={} setup_close_us={} sync_waited_parts={waited} sync_wait_us={} sync_wait_us_per_member={} largest_thread_us={} timer_pair_overhead_us={} refused_capture_us={} refused_preflight_us={} working_high_water_bytes={} memory_high_water_bytes={} recorder_bytes={storage} dropped={}",
            u8::from(ok), price(begin + clear + fused + close), price(begin), price(clear), price(fused), price(close),
            price(all.wait), price(per(all.wait, all.members)), field(largest.filter(|_| ok).map(|us| per(us, flips))),
            price(all.overhead), refusal(refused.0, refused_bad[0]), refusal(refused.1, refused_bad[1]),
            memory(high), memory(high.and_then(|bytes| bytes.checked_add(storage))), data.dropped());
        if let Some(start) = out.find("NPASS NATIVE_COST ") {
            let len = out[start..].find('\n').map_or(out.len() - start, |end| end + 1);
            out.replace_range(start..start + len, &line);
        } else {
            out.push_str(&line);
        }
        ok.then(|| (per(all.phases_us(), all.members), per(total, all.members), per(all.wait, all.members)))
    }

    #[derive(Default)]
    struct Parity {
        matched: u64,
        unmatched: u64,
        ambiguous: u64,
        duplicate: u64,
        value_different: u64,
        dropped: usize,
    }

    impl Parity {
        fn proved(&self) -> bool {
            self.matched > 0 && self.unmatched == 0 && self.ambiguous == 0 && self.duplicate == 0
                && self.value_different == 0 && self.dropped == 0
        }
    }

    fn index(data: &WindowData) -> BTreeMap<MemberId, Option<Settled>> {
        let mut members = BTreeMap::new();
        for row in data.members() {
            members.entry(row.member.id).and_modify(|slot| *slot = None).or_insert(Some(row));
        }
        members
    }

    fn old_setup_us(data: &WindowData, setup: Option<&Setup>, expected: Option<super::wholepass::SetupExpected>) -> Option<f64> {
        let (setup, expected, scale) = (setup?, expected?, data.tsc_scale()?);
        (data.complete() && setup.matches(expected)).then(|| setup.ticks.iter().sum::<u64>() as f64 * scale)
    }

    pub(super) fn old_supplement(out: &mut String, label: &str, data: &WindowData, _hz: u64) {
        let by_pass = data.old_draw_by_pass(|_| true);
        let (members, draw, wait, missing) = by_pass.values().fold((0, 0, 0, 0), |a, b| {
            (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3)
        });
        let verified = data.identities_complete() && members != 0;
        let scale = data.tsc_scale().filter(|_| verified && missing == 0);
        let setups = data.setups();
        let expected = data.expected_setups();
        let submitted = data.submitted();
        let mut total_setup = verified.then_some(0.0)
            .filter(|_| setups.len() == submitted.len() && expected.len() == submitted.len());
        for (pass, (old, native)) in submitted {
            let (count, draw, wait, missing) = by_pass.get(&pass).copied().unwrap_or_default();
            let draw_scale = data.tsc_scale().filter(|_| verified && native == 0 && count == old && missing == 0);
            let setup = old_setup_us(data, setups.get(&pass), expected.get(&pass).copied().flatten());
            total_setup = total_setup.zip(setup).map(|(sum, setup)| sum + setup);
            let draw = draw_scale.map(|us| draw as f64 * us);
            let wait = draw_scale.map(|us| wait as f64 * us);
            keyed_row(out, label, data, pass, "old", count, setup, draw, wait,
                draw.zip(setup).map(|(draw, setup)| draw + setup));
        }
        let integer = |ticks: u64| scale.map_or_else(|| "unavailable".into(), |_| ticks.to_string());
        let _ = writeln!(out, "NPASS D1_OLD_TIME_SUPPLEMENT label={label} view={} members={members} draw_ticks={} wait_ticks={} setup_available={} setup_ticks={} setup_us={} old_member_us={} old_sync_wait_us={} unpriceable={missing} dropped={}",
            view_field(data.recorder.view), integer(draw), integer(wait), u8::from(total_setup.is_some()),
            total_setup.map_or_else(|| "unavailable".into(), |us| format!("{:.0}", us / data.tsc_scale().unwrap())),
            field(total_setup), field(scale.map(|us| per(draw as f64 * us, members))),
            field(scale.map(|us| per(wait as f64 * us, members))), data.dropped());
    }

    #[derive(Default)]
    pub(super) struct ControlCost {
        pub(super) members: u64,
        pub(super) raw: Option<(f64, f64)>,
        pub(super) parity: bool,
        pub(super) setup_us: f64,
        pub(super) ia_mean: Option<f64>,
        pub(super) ia_members_per_flip: f64,
        pub(super) thread_bound: Option<f64>,
    }

    pub(super) fn join_control(out: &mut String, label: &str, n: &WindowData, old: &WindowData, hz: u64) -> ControlCost {
        join(out, "N", label, n, old, hz)
    }

    fn join(out: &mut String, label: &str, control: &str, n: &WindowData, old: &WindowData, hz: u64) -> ControlCost {
        let native = index(n);
        let old_rows = index(old);
        let owned = n.owned();
        let mut parity = Parity {
            duplicate: n.members().count() as u64 - native.len() as u64,
            ambiguous: old.members().count() as u64 - old_rows.len() as u64,
            dropped: n.dropped() + old.dropped(),
            ..Default::default()
        };
        let mut selected = BTreeSet::new();
        for (id, a) in &native {
            match (a, old_rows.get(id)) {
                (Some(a), Some(Some(b))) if a.member.value == b.member.value => {
                    parity.matched += 1;
                    if a.side == Side::Native && owned.contains_key(&id.pass) { selected.insert(*id); }
                }
                (Some(_), Some(Some(_))) => { parity.unmatched += 1; parity.value_different += 1; }
                (_, None) => parity.unmatched += 1,
                _ => {}
            }
        }
        parity.unmatched += old_rows.keys().filter(|id| !native.contains_key(id)).count() as u64;
        let proved = parity.proved() && n.identities_complete() && old.identities_complete()
            && n.recorder.view.is_some() && n.recorder.view == old.recorder.view
            && old.submitted().values().all(|&(_, native)| native == 0)
            && (label != "U" || n.submitted().values().all(|&(_, native)| native == 0));
        let (members, draw, wait, missing) = old.old_draw_totals(|id| selected.contains(&id));
        let setups = old.setups();
        let expected = old.expected_setups();
        let setup_us = owned.iter().try_fold(0.0, |sum, (pass, &(_, required, consistent))| {
            if !consistent || !expected.get(pass).copied().flatten().is_some_and(|seen| seen.bits() == required.bits()) {
                return None;
            }
            Some(sum + old_setup_us(old, setups.get(pass), Some(required))?)
        });
        let raw = old.tsc_scale().filter(|_| label == "N" && proved && members != 0 && missing == 0
            && setup_us.is_some() && members == owned.values().map(|&(members, _, _)| members).sum::<u64>())
            .map(|us| (per(draw as f64 * us, members), per(wait as f64 * us, members)));
        let _ = writeln!(out, "NPASS PARITY label={label} vs={control} view={} matched={} unmatched={} ambiguous={} duplicate={} value_different={} dropped={} owned={members} complete={} old_member_us={} old_sync_wait_us={}",
            view_field(n.recorder.view), parity.matched, parity.unmatched, parity.ambiguous, parity.duplicate,
            parity.value_different, parity.dropped, u8::from(proved), field(raw.map(|v| v.0)), field(raw.map(|v| v.1)));
        ControlCost {
            members, raw, parity: proved, setup_us: per(setup_us.unwrap_or(0.0), members), ia_mean: old.frame.mean_us(hz),
            ia_members_per_flip: per(old.members().count() as f64, old.frame.flips as u64),
            thread_bound: old.thread_bound,
        }
    }

    pub(super) fn frame_bound(a: Option<f64>, ia: Option<f64>, a2: Option<f64>, members_per_flip: f64) -> Option<f64> {
        let (a, ia, a2) = (a?, ia?, a2?);
        (members_per_flip > 0.0).then(|| ((ia - a.min(a2)).max(0.0) + (a - a2).abs()) / members_per_flip)
    }

    impl ControlCost {
        pub(super) fn render(&self, out: &mut String, label: &str, view: u32, a: Option<f64>, a2: Option<f64>, native: Option<(f64, f64, f64)>) -> &'static str {
            let frame = frame_bound(a, self.ia_mean, a2, self.ia_members_per_flip);
            let bound = frame.zip(self.thread_bound).map(|(f, t)| f.max(t).max(0.0));
            let corrected = self.raw.zip(bound).filter(|_| self.parity)
                .map(|((raw, wait), bound)| ((raw - bound).max(0.0), (wait - bound).max(0.0),
                    (raw + self.setup_us - bound).max(0.0)));
            let status = if bound.is_none() { "NOT_RUN" }
                else if !self.parity || self.members == 0 { "HOLD" }
                else if let Some(((draw, wait, cost), (n_draw, n_cost, n_wait))) = corrected.zip(native) {
                    if n_draw < draw && n_cost < cost && n_wait <= wait { "PASS" } else { "FAIL" }
                } else { "NOT_RUN" };
            let price = |value: Option<f64>| field(value.filter(|_| matches!(status, "PASS" | "FAIL")));
            let _ = writeln!(out, "NPASS D1_OLD_COST label={label} view={view} members={} status={status} old_member_us={} old_sync_wait_us={} bound_frame_us={} bound_thread_us={} bound_us={} old_member_us_corr={} old_sync_wait_us_corr={} old_setup_us_per_member={} old_total_us_corr={}",
                self.members, price(self.raw.map(|v| v.0)), price(self.raw.map(|v| v.1)), price(frame), price(self.thread_bound),
                price(bound), price(corrected.map(|v| v.0)), price(corrected.map(|v| v.1)),
                price(self.raw.map(|_| self.setup_us)), price(corrected.map(|v| v.2)));
            status
        }
    }

    #[derive(Default)]
    pub(super) struct Proof {
        baseline: Option<(u32, Option<f64>)>,
        ia: Option<WindowData>,
        n: Option<WindowData>,
        native: Option<(f64, f64, f64)>,
        bounds: Option<[ControlCost; 2]>,
        ia2: Option<WindowData>,
        expected: Option<&'static str>,
        entered: bool,
    }

    impl Proof {
        pub(super) fn report(&mut self, out: &mut String, label: &str, view: Option<u32>,
            recorder: Option<Arc<Recorder>>, frame: Frame, hz: u64, pair: f64, tsc_pair: f64, tsc_hz: f64,
            capture: &[super::reader_cost::CaptureGroup],
        ) {
            if label == "A" {
                *self = Self { baseline: view.map(|view| (view, frame.mean_us(hz))), expected: Some("IA"), ..Default::default() };
                return;
            }
            let same_view = self.baseline.is_some_and(|(v, _)| Some(v) == view);
            let ordered = same_view && self.expected == Some(label);
            self.expected = if ordered {
                match label { "IA" => Some("N"), "N" => Some("IA2"), "IA2" => Some("A2"), "A2" => Some("U"), _ => None }
            } else { None };

            let Some(recorder) = recorder else {
                if label == "A2" && (self.entered || ordered) {
                    let scored_view = view.unwrap_or(0);
                    let a = self.baseline.and_then(|(_, mean)| mean).filter(|_| ordered);
                    let a2 = frame.mean_us(hz).filter(|_| ordered);
                    let [ia, ia2] = self.bounds.take().unwrap_or_default();
                    let left = ia.render(out, "IA", scored_view, a, a2, self.native);
                    let right = ia2.render(out, "IA2", scored_view, a, a2, self.native);
                    let status = if left == "FAIL" || right == "FAIL" { "FAIL" }
                        else if left == "NOT_RUN" || right == "NOT_RUN" { "NOT_RUN" }
                        else if left == "HOLD" || right == "HOLD" { "HOLD" } else { "PASS" };
                    let _ = writeln!(out, "NPASS D1_COST label=N view={scored_view} status={status} ia={left} ia2={right}");
                    self.entered = false;
                }
                return;
            };

            let drained = recorder.seal();
            let mut data = WindowData { recorder, frame, pair, tsc_pair, tsc_hz, drained, thread_bound: None };
            self.entered |= matches!(label, "IA" | "N" | "IA2");
            data.member_row(out, label);
            data.thread_bound = data.group_cost_rows(out, label, capture);
            if data.recorder.side == Side::Native {
                let retained = self.ia.as_ref().map_or(0, |ia| ia.recorder.storage_bytes());
                let price = native_cost(out, label, &data, hz, retained);
                if label == "N" && ordered {
                    self.native = price;
                    self.n = Some(data);
                }
            } else if matches!(label, "IA" | "IA2") {
                old_supplement(out, label, &data, hz);
                if label == "IA" && ordered {
                    self.ia = Some(data);
                } else if label == "IA2" && ordered {
                    if let (Some(ia), Some(n)) = (self.ia.take(), self.n.take()) {
                        self.bounds = Some([join_control(out, "IA", &n, &ia, hz), join_control(out, "IA2", &n, &data, hz)]);
                    }
                    self.ia2 = Some(data);
                }
            } else if label == "U" && ordered && let Some(ia2) = self.ia2.take() {
                join(out, "U", "IA2", &data, &ia2, hz);
            }
        }
    }
}
