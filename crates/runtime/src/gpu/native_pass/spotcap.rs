//! Capture the title's Spot occurrence before the attachment cache check.
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write;
use std::sync::{Arc, OnceLock};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed}};

use crate::gpu::desc::Tsharp;
use crate::gpu::images::{self, SpotTexture};
use crate::gpu::shaders::{Found, Resolved};
use crate::patch::{GatedHandler, GatedHook, Patcher};
use rdna::analysis::Prov;
use rdna::translate::BindingKind;
use super::direct::capture::{DrawPair, StoreState};

const OPEN: u32 = 0xa12ed6;
const CLEAR: u32 = 0xa12ef9;
const CLOSE: u64 = 0xa130c1;
const MAX_ROWS: usize = 512;
const MAX_OPEN: usize = 128;
const MAX_PENDING: usize = 32_768;
const MAX_BATCH_SAMPLES: usize = MAX_PENDING;
// Distinct textures and samplers one window keeps, and ready images one pass keeps.
const MAX_SEEN: usize = 65_536;
const MAX_PASS_TEX: usize = 256;
// The only Spot shader pair that binds no image or sampler (KB rperf-r365).
const PAIR_22D: (u64, u64) = (0x22d250101b38605c, 0x45295a6ac80f2c33);
const CALLERS: [u32; 6] = [0xa13025, 0xa1303c, 0xa1305e, 0xa1307f, 0xa1309c, 0xa130bc];

static BOOT: OnceLock<bool> = OnceLock::new();
static TITLE: OnceLock<Result<u64, (u64, String)>> = OnceLock::new();
static CAPTURE: OnceLock<parking_lot::Mutex<Window>> = OnceLock::new();
static GATE: AtomicU32 = AtomicU32::new(0);
static OPEN_COUNT: AtomicU32 = AtomicU32::new(0);
static CALLER_READS: CallerReads = CallerReads::new();

/// Counts of the caller walk's reads in one window. A refused read is retried with the
/// bound the shader capture uses (direct/capture.rs read_with_retry): a generation refusal
/// gets one fresh attempt, then a last attempt holding MEM. Any other refusal is not
/// retried. `refused` equals `retry_ok + retry_fail`.
struct CallerReads {
    reads: AtomicU64,
    refused: AtomicU64,
    retry_ok: AtomicU64,
    retry_fail: AtomicU64,
}

impl CallerReads {
    const fn new() -> Self {
        Self { reads: AtomicU64::new(0), refused: AtomicU64::new(0), retry_ok: AtomicU64::new(0), retry_fail: AtomicU64::new(0) }
    }

    fn reset(&self) {
        for counter in [&self.reads, &self.refused, &self.retry_ok, &self.retry_fail] { counter.store(0, Relaxed); }
    }

    fn row(&self, view: u64) -> String {
        format!("A7 SPOTCAP_CALLER_READS view={view} reads={} refused={} retry_ok={} retry_fail={}",
            self.reads.load(Relaxed), self.refused.load(Relaxed), self.retry_ok.load(Relaxed), self.retry_fail.load(Relaxed))
    }

    /// `attempt(held)` makes one read. `held` asks it to hold MEM for the attempt. It
    /// returns `Err(true)` for a generation refusal and `Err(false)` for any other.
    fn read<T>(&self, mut attempt: impl FnMut(bool) -> Result<T, bool>) -> Option<T> {
        self.reads.fetch_add(1, Relaxed);
        let generation = match attempt(false) {
            Ok(value) => return Some(value),
            Err(generation) => generation,
        };
        self.refused.fetch_add(1, Relaxed);
        let mut result = if generation { attempt(false) } else { Err(false) };
        if matches!(result, Err(true)) { result = attempt(true); }
        match result {
            Ok(value) => {
                self.retry_ok.fetch_add(1, Relaxed);
                Some(value)
            }
            Err(_) => {
                self.retry_fail.fetch_add(1, Relaxed);
                None
            }
        }
    }
}

pub(super) fn gate() -> &'static AtomicU32 { &GATE }

pub(crate) fn requested() -> bool {
    *BOOT.get_or_init(|| std::env::var("DS_SPOTCAP").as_deref() == Ok("1"))
}

pub(crate) fn check_image(image: &[u8], reserved: &[(u64, usize)]) -> Result<(), (u64, String)> {
    // The close replays both MOVs, entirely before the decompress call.
    const FADE_AND_CLOSE: [u8; 12] = [
        0xe8, 0xbf, 0x2f, 0x0a, 0x00, 0x48, 0x8b, 0x3b, 0x48, 0x8b, 0x75, 0x90,
    ];
    if crate::titlefix::overlaps_reserved((CLOSE, 7), reserved)
        || image.get(CLOSE as usize - 5..CLOSE as usize + 7) != Some(&FADE_AND_CLOSE)
    {
        return Err((CLOSE, "Spot fade return mismatch".into()));
    }
    // The guard's caller metadata uses these frame layouts, including the
    // saved mask pointers and descriptor in the two walk children.
    for &(rva, len, hash) in FRAME_CHECKS {
        if image.get(rva..rva + len).map(crate::titlefix::fnv1a) != Some(hash) {
            return Err((rva as u64, "Spot draw frame mismatch".into()));
        }
    }
    Ok(())
}

// Filled from the title image spans used by the frame reader below.
const FRAME_CHECKS: &[(usize, usize, u64)] = &[
    (0x912080, 0x40a, 0x8bf3edb9f74ec462),
    (0xa12de0, 0x2f0, 0x4beb51bb0fba676a),
    (0xab57d0, 0xb0, 0xd088b40e891c33e7),
    (0xab6080, 0x28f, 0x571b2ef99456f249),
    (0xa1f290, 0x159, 0x13960d7edfe529ac),
    (0xa2a150, 0xc5, 0xa85570ba7b0055bb),
    (0xa9c7e0, 0x206, 0x8d9292aa1269166e),
    (0xa9c9e0, 0x301, 0x35e4d3842108fda8),
    (0xad8bc0, 0x356, 0xa103a4af78aff72f),
    (0xad92f0, 0x29c, 0x40827a0bac7486f9),
];

pub(crate) fn install(p: &mut Patcher<'_>, ranges: &[(u64, u64)], plan: Result<(), (u64, String)>) {
    let _ = TITLE.set(plan.and_then(|()| {
        p.hook_group(ranges, &[GatedHook {
            rva: CLOSE, len: 7, handler: GatedHandler::Arguments {
                call: close_hook, xmm: 0, xmm_gate: 0, timing_mask: 0,
            }, arg: 0, gate: Some((GATE.as_ptr() as u64, u32::MAX)), timing: None,
        }])?;
        Ok(p.base)
    }));
}

pub(super) fn require_hooks() -> Result<(), &'static str> {
    if !requested() { return Ok(()); }
    super::draw_sites::require_hooks()?;
    if let Some(Err((rva, reason))) = TITLE.get() {
        crate::warn!("NPASS SPOT_GAP rva={rva:#x} reason={reason:?}");
    }
    if !matches!(TITLE.get(), Some(Ok(_))) || !super::readers::spot_setup_ready() {
        return Err("npass Spot boundary hooks unavailable");
    }
    Ok(())
}

pub(super) fn arm(epoch: u64) {
    if requested() {
        *CAPTURE.get_or_init(Default::default).lock() = Window { epoch, ..Window::default() };
        CALLER_READS.reset();
        // The close hook runs from arm so a lead pass that closes before the
        // first cut is settled. OPEN_COUNT stays 0, so the draw guard returns at once.
        GATE.store(1, Relaxed);
    }
}

pub(super) fn cut(epoch: u64, sequence: u64, first: u64, last: u64) {
    let Some(window) = CAPTURE.get() else { return };
    if last == 0 || !(first..=last).contains(&sequence) { return; }
    let mut window = window.lock();
    if window.epoch != epoch || !window.armed() { return; }
    let flip = (sequence - first + 1) as u32;
    if flip <= window.last_cut { return; }
    window.last_cut = flip;
    // The producer can still be inside its pass when the CP crosses a flip.
    // Keep the occurrence on its opening flip and let that producer close it.
    window.flip = if sequence == last { 0 } else { flip };
    GATE.store(u32::from(window.flip != 0 || !window.open.is_empty()), Relaxed);
}

pub(super) fn stop() {
    GATE.store(0, Relaxed);
    OPEN_COUNT.store(0, Relaxed);
    if let Some(window) = CAPTURE.get() {
        let mut window = window.lock();
        window.flip = 0;
        window.stopped = true;
    }
}

type EncoderKey = (u64, u64); // Producer lifetime and encoder.
type Address = u64;
type Programs = [Option<(u64, u64)>; 2];
// The recording executor's race_id and batch_count, read at emission.
pub(in crate::gpu) type Batch = (u64, u64);

#[derive(Clone, Copy)]
struct BatchSpan {
    first: Batch,
    last: Batch,
    changes: u64,
}

impl BatchSpan {
    fn one(batch: Batch) -> Self {
        Self { first: batch, last: batch, changes: 0 }
    }

    fn extend(&mut self, next: Self) {
        self.changes += u64::from(self.last != next.first) + next.changes;
        self.last = next.last;
    }
}

#[derive(Default)]
struct PassBatches {
    closed: bool,
    issued: usize,
    samples: Vec<(u64, BatchSpan)>,
    // Draws whose pair was proven by a receipt: the 22d pair, or any other pair.
    // A draw with no proven pair counts as unresolved.
    pair22d: usize,
    other: usize,
    unresolved: usize,
    // The flip the pass opened in.
    flip: u32,
    // Draws whose textures and samplers were read at their binds (proven), draws among them
    // with a texture, the worst refusal of any texture, and the images (base, bytes) of textures
    // with no refusal.
    tex_resolved: usize,
    tex_draws: usize,
    tex_refusal: Option<Refusal>,
    tex_ready: Vec<(u64, u64)>,
    tex_overflow: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PassMix { All22d, Mixed, None, Unresolved }

/// Why a sampled texture cannot be a native view over an image the old core already holds
/// (the draft's first texture step). Ordered: a pass reports its first refusal in this order.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
enum Refusal { GpuWritten, XorSw, FmtUnmapped, MetaWords, Other }

/// The bucket of one pass. Every pass is in exactly one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum TexMix { NoTex, Ready, GpuWritten, XorSw, FmtUnmapped, MetaWords, Other, Unresolved }

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum SamplerSource { Const, Load, User, Other }

/// One texture or sampler a bind read, kept for the window's distinct counts.
#[derive(Clone, Debug)]
enum Seen {
    Texture { words: [u32; 8], base: u64, span: u64, ready: bool },
    Sampler { words: [u32; 4], source: SamplerSource, unmapped: bool },
}

/// What the binds of one draw read: the stages bound, the textures among their bindings, the
/// worst refusal, and whether any read is unproven.
#[derive(Clone, Debug, Default)]
pub(in crate::gpu) struct TexReceipt {
    stages: u8,
    textures: u16,
    refusal: Option<Refusal>,
    unresolved: bool,
    seen: Vec<Seen>,
}

thread_local! {
    static TEX: RefCell<TexReceipt> = RefCell::new(TexReceipt::default());
}

/// S# bits the old core's `Images::sampler` reads: s0[0:15), s1[0:24), s2[0:14), s2[20:24),
/// s2[26:28), s3[30:32).
const SAMPLER_MAPPED: [u32; 4] = [0x7fff, 0x00ff_ffff, 0x3fff | 0xf << 20 | 0x3 << 26, 0xc000_0000];

fn sampler_unmapped(words: &[u32; 4]) -> bool {
    words.iter().zip(SAMPLER_MAPPED).any(|(&word, mapped)| word & !mapped != 0)
}

fn sampler_source(dwords: Option<&[Prov]>) -> SamplerSource {
    let Some(dwords) = dwords.filter(|dwords| !dwords.is_empty()) else { return SamplerSource::Other };
    if dwords.iter().any(|prov| matches!(prov, Prov::Mem(..) | Prov::Table(..))) {
        SamplerSource::Load
    } else if dwords.iter().any(|prov| matches!(prov, Prov::Unknown | Prov::PtrLo(..) | Prov::PtrHi(..))) {
        SamplerSource::Other
    } else if dwords.iter().all(|prov| matches!(prov, Prov::Const(_))) {
        SamplerSource::Const
    } else {
        SamplerSource::User
    }
}

/// Whether the old core's image cache can hold an image of the T# format at all: its own table has a Vulkan format for it
/// (`images::vk_format`, the table `Images::key_of` keys by; a T# without one is `SpotTexture::Unkeyed`, no image is ever made).
///
/// This census asks whether a native view could be made over an image THE OLD CORE ALREADY HOLDS, so the native format map
/// (`vkformat::resolve`, which the native path's own images are made by) is not the question here and cannot take the old table's
/// place: for every format that map adds (2_10_10_10 SNORM and SINT 51 and 55, 1_5_5_5 134, 5_5_5_1 135, 4_4_4_4 136, 10_10_10_2
/// UNORM, SNORM, UINT and SINT 44, 45, 48 and 49) the old core has no image, so there is nothing to view, with or without the channel
/// permutation the native image would carry (`vkformat::NativeFormat::chan`). The formats that stay unmapped in both (the scaled
/// kinds 46, 47, 52, 53 and the rest) are the same refusal. The census only classifies; it builds no view and no image.
fn old_core_holds_format(format: u16) -> bool {
    images::vk_format(format).is_some()
}

/// The first refusal of a sampled texture, or None when a native view over the old core's
/// image could be made: types 9 to 13, no min_lod, a known guest size, resident and settled.
fn texture_refusal(t: &Tsharp, state: SpotTexture, span: Option<u64>) -> Option<Refusal> {
    if state == SpotTexture::GpuWritten {
        Some(Refusal::GpuWritten)
    } else if crate::gpu::tiling::is_xor(t.sw_mode) {
        Some(Refusal::XorSw)
    } else if !old_core_holds_format(t.format) {
        Some(Refusal::FmtUnmapped)
    } else if t.raw[6] != 0 || t.raw[7] != 0 {
        Some(Refusal::MetaWords)
    } else if !(9..=13).contains(&t.ty) || t.min_lod != 0 || span.is_none_or(|span| span == 0) || state != SpotTexture::Ready {
        Some(Refusal::Other)
    } else {
        None
    }
}

impl TexReceipt {
    fn refuse(&mut self, why: Refusal) {
        self.refusal = Some(self.refusal.map_or(why, |old| old.min(why)));
    }

    fn add_texture(&mut self, t: &Tsharp, state: SpotTexture, span: Option<u64>) {
        let why = texture_refusal(t, state, span);
        if let Some(why) = why { self.refuse(why); }
        self.textures = self.textures.saturating_add(1);
        self.seen.push(Seen::Texture { words: t.raw, base: t.base, span: span.unwrap_or(0), ready: why.is_none() });
    }

    // A storage binding: the shader writes the image.
    fn add_storage(&mut self, t: &Tsharp) {
        self.refuse(Refusal::GpuWritten);
        self.textures = self.textures.saturating_add(1);
        self.seen.push(Seen::Texture { words: t.raw, base: t.base, span: 0, ready: false });
    }

    // An image table: entries picked at run time, no single texture.
    fn add_table(&mut self) {
        self.refuse(Refusal::Other);
        self.textures = self.textures.saturating_add(1);
    }

    fn add_sampler(&mut self, words: [u32; 4], dwords: Option<&[Prov]>) {
        self.seen.push(Seen::Sampler { words, source: sampler_source(dwords), unmapped: sampler_unmapped(&words) });
    }

    // One bound stage. A binding whose resource is missing or of another kind is unproven.
    fn stage(&mut self, found: &Found, real: impl Fn(BindingKind, usize, &Tsharp) -> bool) {
        self.stages = self.stages.saturating_add(1);
        if !found.unread.is_empty() { self.unresolved = true; }
        for b in &found.tr.out.bindings {
            let Some(i) = b.kind_resource() else { continue };
            match (b.kind, found.resources.get(i)) {
                (BindingKind::Image(_) | BindingKind::ImageAlt(_), Some(Resolved::Image(t))) => {
                    // A binding the translation does not read binds a dummy image.
                    if real(b.kind, i, t) {
                        self.add_texture(t, images::spot_texture_state(t), images::guest_size(t));
                    }
                }
                (BindingKind::StorageImage(_) | BindingKind::StorageImageMips(_), Some(Resolved::Image(t))) => self.add_storage(t),
                (BindingKind::ImageArray(_), Some(Resolved::ImageTable(_))) => self.add_table(),
                (BindingKind::Sampler(_) | BindingKind::CompareSampler(_), Some(Resolved::Sampler(words))) => {
                    self.add_sampler(*words, found.tr.plan.resources.get(i).map(|resource| resource.dwords.as_slice()));
                }
                (BindingKind::Image(_) | BindingKind::ImageAlt(_) | BindingKind::StorageImage(_) | BindingKind::StorageImageMips(_)
                    | BindingKind::ImageArray(_) | BindingKind::Sampler(_) | BindingKind::CompareSampler(_), _) => self.unresolved = true,
                _ => {}
            }
        }
    }
}

/// A stage of the draw in this thread's Spot scope was bound (`bind_stage`).
pub(in crate::gpu) fn stage(found: &Found, real: impl Fn(BindingKind, usize, &Tsharp) -> bool) {
    if scoped() { TEX.with_borrow_mut(|tex| tex.stage(found, real)); }
}

/// What the draw's binds read so far, for a run that later draws append to.
pub(in crate::gpu) fn snapshot() -> Option<Arc<TexReceipt>> {
    scoped().then(|| Arc::new(TEX.with_borrow(Clone::clone)))
}

/// A draw appended to a run binds nothing: it reads what the run's first draw read, which the
/// append checks (the same roots and guest memory) keep valid. A run with no snapshot proves nothing.
pub(in crate::gpu) fn reused(tex: Option<&TexReceipt>) {
    if scoped() {
        TEX.set(tex.cloned().unwrap_or(TexReceipt { unresolved: true, ..TexReceipt::default() }));
    }
}

impl PassBatches {
    fn tally(&mut self, class: PairClass) {
        match class {
            PairClass::Pair22d => self.pair22d += 1,
            PairClass::Other => self.other += 1,
            PairClass::Unresolved => self.unresolved += 1,
        }
    }

    // Unresolved unless the pass closed and every issued draw has a proven pair.
    // A closed pass with no 22d draw (including one with no draws) is `None`.
    fn mix(&self) -> PassMix {
        if !self.closed || self.unresolved != 0 || self.issued != self.pair22d + self.other { return PassMix::Unresolved; }
        match (self.pair22d, self.other) {
            (0, _) => PassMix::None,
            (_, 0) => PassMix::All22d,
            _ => PassMix::Mixed,
        }
    }

    // Unresolved unless the pass closed and the binds of every issued draw were proven.
    fn tex_mix(&self) -> TexMix {
        if !self.closed || self.tex_resolved != self.issued || self.tex_overflow { return TexMix::Unresolved; }
        match self.tex_refusal {
            Some(Refusal::GpuWritten) => TexMix::GpuWritten,
            Some(Refusal::XorSw) => TexMix::XorSw,
            Some(Refusal::FmtUnmapped) => TexMix::FmtUnmapped,
            Some(Refusal::MetaWords) => TexMix::MetaWords,
            Some(Refusal::Other) => TexMix::Other,
            None if self.tex_draws == 0 => TexMix::NoTex,
            None => TexMix::Ready,
        }
    }

    fn crossings(&mut self) -> Option<u64> {
        if !self.closed || self.issued != self.samples.len() { return None; }
        // Parallel recorders can settle the encoder's packets out of issue order.
        self.samples.sort_unstable_by_key(|(serial, _)| *serial);
        let mut spans = self.samples.iter().map(|&(_, span)| span);
        let mut pass = spans.next()?;
        for span in spans {
            pass.extend(span);
        }
        Some(pass.changes)
    }
}

#[derive(Clone, Copy)]
struct Active {
    key: EncoderKey,
    flip: u32,
    batch_pass: Option<usize>,
    clear_no_op: bool,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Draw {
    caller: u32,
    attributed: bool,
    site: u32,
    import: &'static str,
    kind: Option<u32>,
    masks: [Option<u64>; 2],
    records: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PairClass { Pair22d, Other, Unresolved }

#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
struct Pair {
    id: Option<u64>,
    vs: Option<u64>,
    ps: Option<u64>,
    store: StoreState,
    reason: &'static str,
}

impl Pair {
    // The class of a pair that `identify` read from a receipt.
    fn proven_class(&self) -> PairClass {
        if (self.vs, self.ps) == (Some(PAIR_22D.0), Some(PAIR_22D.1)) { PairClass::Pair22d } else { PairClass::Other }
    }
}

#[derive(Clone, Copy)]
struct Pending {
    serial: u64,
    batch_pass: Option<usize>,
    draw: Draw,
    programs: Programs,
    claimed: bool,
}

#[derive(Default)]
struct Window {
    epoch: u64,
    flip: u32,
    last_cut: u32,
    stopped: bool,
    flips_with_pass: u64,
    last_pass_flip: u32,
    open: Vec<Active>,
    // Passes opened between arm and the first cut. They are never counted as
    // opens: setup drops them, and only their closes are matched here.
    lead: Vec<EncoderKey>,
    lead_open: u64,
    lead_close: u64,
    lead_overflow: u64,
    // Lead closes that arrive after the first cut (a subset of lead_close).
    lead_close_after_cut: u64,
    opened: u64,
    batch_passes: Vec<PassBatches>,
    batch_samples: usize,
    closed: u64,
    unclosed: u64,
    orphan_close: u64,
    clear_no_op: u64,
    clear_unobserved: u64,
    draws_in_pass: u64,
    attributed: u64,
    other: u64,
    overflow: u64,
    serial: u64,
    pending: HashMap<Address, Pending>,
    pairs: HashMap<usize, Pair>,
    hashes: HashMap<(u64, u64), Option<u64>>,
    rows: BTreeMap<(Draw, Pair), u64>,
    // Every distinct T# and S# a bind read, the source classes of each S# (a bit per
    // SamplerSource) and whether it has an unmapped bit set, and the reads dropped once a set
    // was full.
    tex_seen: HashSet<[u32; 8]>,
    smp_seen: HashMap<[u32; 4], (u8, bool)>,
    seen_dropped: u64,
}

impl Window {
    fn armed(&self) -> bool { !self.stopped }

    // Between arm and the first flip cut.
    fn leading(&self) -> bool { self.armed() && self.last_cut == 0 }

    // A Spot open seen before the first cut. A missing producer cannot be keyed,
    // so it counts as an overflow too.
    fn note_lead(&mut self, epoch: u64, key: Option<EncoderKey>) {
        if self.epoch != epoch || !self.leading() { return; }
        self.lead_open += 1;
        let Some(key) = key else {
            self.lead_overflow += 1;
            return;
        };
        if self.lead.contains(&key) {
            // The same encoder opened again before closing: one entry stays.
        } else if self.lead.len() < MAX_OPEN {
            self.lead.push(key);
        } else {
            self.lead_overflow += 1;
        }
    }

    // True when the close belongs to a pass that opened before the first cut.
    fn lead_closed(&mut self, key: EncoderKey) -> bool {
        let Some(index) = self.lead.iter().position(|entry| *entry == key) else { return false };
        self.lead.swap_remove(index);
        self.lead_close += 1;
        if !self.leading() { self.lead_close_after_cut += 1; }
        true
    }

    fn scored_flips(&self) -> u64 { u64::from(self.last_cut.saturating_sub(1)) }

    fn open(&mut self, key: EncoderKey) {
        // An open after the cut that reuses a lead key replaces that lead entry.
        if let Some(index) = self.lead.iter().position(|entry| *entry == key) {
            self.lead.swap_remove(index);
        }
        self.opened += 1;
        self.clear_unobserved += 1;
        if self.last_pass_flip != self.flip {
            self.last_pass_flip = self.flip;
            self.flips_with_pass += 1;
        }
        let batch_pass = (self.batch_passes.len() < MAX_BATCH_SAMPLES).then(|| {
            let index = self.batch_passes.len();
            self.batch_passes.push(PassBatches { flip: self.flip, ..PassBatches::default() });
            index
        });
        let occurrence = Active { key, flip: self.flip, batch_pass, clear_no_op: false };
        if let Some(active) = self.open.iter_mut().find(|active| active.key == key) {
            self.unclosed += 1;
            *active = occurrence;
        } else if self.open.len() < MAX_OPEN {
            self.open.push(occurrence);
        } else {
            self.unclosed += 1;
            self.overflow += 1;
        }
    }

    fn close(&mut self, key: EncoderKey) {
        if let Some(index) = self.open.iter().position(|active| active.key == key) {
            let active = self.open.swap_remove(index);
            if let Some(index) = active.batch_pass {
                self.batch_passes[index].closed = true;
            }
            self.closed += 1;
        } else {
            self.orphan_close += 1;
        }
    }

    // A Spot close reached the hook. True when it was settled here.
    // The window is replaced whole at arm and every open or lead key is put in
    // it under this window's epoch, so a key that matches cannot come from an
    // older window. A close that matches neither list is an orphan.
    fn closing(&mut self, key: Option<EncoderKey>) -> bool {
        let can_close = key.is_some_and(|key| self.open.iter().any(|active| active.key == key));
        // Before the first cut only a lead match settles; it leaves the lead list.
        if self.leading() && !can_close { return key.is_some_and(|key| self.lead_closed(key)); }
        if self.flip == 0 && !can_close { return false; }
        match key {
            Some(key) if !can_close && self.lead_closed(key) => {}
            Some(key) => self.close(key),
            None => { self.orphan_close += 1; self.overflow += 1; }
        }
        true
    }

    fn issue(&mut self, address: u64, draw: Draw, programs: Programs, batch_pass: Option<usize>) {
        self.draws_in_pass += 1;
        if let Some(index) = batch_pass {
            self.batch_passes[index].issued += 1;
        }
        if draw.attributed { self.attributed += 1; } else { self.other += 1; }
        if let Some(old) = self.pending.remove(&address) {
            self.row(old.draw, Pair { reason: "packet_address_reused", ..Pair::default() });
            self.overflow += 1;
        }
        if self.pending.len() == MAX_PENDING {
            self.overflow += 1;
            return;
        }
        self.serial += 1;
        self.pending.insert(address, Pending { serial: self.serial, batch_pass, draw, programs, claimed: false });
    }

    fn record_batches(&mut self, pending: Pending, span: Option<BatchSpan>) {
        if let (Some(index), Some(span)) = (pending.batch_pass, span)
            && self.batch_samples < MAX_BATCH_SAMPLES
        {
            self.batch_passes[index].samples.push((pending.serial, span));
            self.batch_samples += 1;
        }
    }

    fn row(&mut self, draw: Draw, pair: Pair) {
        if let Some(count) = self.rows.get_mut(&(draw, pair)) {
            *count += 1;
        } else if self.rows.len() < MAX_ROWS {
            self.rows.insert((draw, pair), 1);
        } else {
            self.overflow += 1;
        }
    }

    fn identify(&mut self, pair: DrawPair) -> Pair {
        let key = pair.spot_key();
        if let Some(existing) = self.pairs.get(&key) { return *existing; }
        let (vs, ps, id, store) = pair.spot_identity();
        let row = if ps.is_none() {
            Pair { vs: Some(vs), reason: "no_fragment", ..Pair::default() }
        } else {
            Pair {
                id, vs: Some(vs), ps, store,
                reason: if id.is_some() { "-" } else { "p3a_program_refused" },
            }
        };
        if self.pairs.len() < MAX_ROWS { self.pairs.insert(key, row); }
        row
    }

    fn pairless(&mut self, programs: Programs, reason: &'static str) -> Pair {
        let mut hash = |program: Option<(u64, u64)>| {
            let (address, registration) = program?;
            if let Some(hash) = self.hashes.get(&(address, registration)) { return *hash; }
            let hash = crate::gpu::shaders::spot_code_hash(address, registration);
            if self.hashes.len() < MAX_ROWS * 2 { self.hashes.insert((address, registration), hash); }
            hash
        };
        Pair { vs: hash(programs[0]), ps: hash(programs[1]), reason, ..Pair::default() }
    }

    // Count a draw into its pass. Only a pair read through `identify` is proven.
    fn tally(&mut self, batch_pass: Option<usize>, class: PairClass) {
        if let Some(index) = batch_pass { self.batch_passes[index].tally(class); }
    }

    // Count what a draw's binds read. `stages` is how many stages the draw has, known only when
    // its pair was proven. Anything else leaves the draw, and so its pass, unresolved.
    fn tally_tex(&mut self, batch_pass: Option<usize>, tex: &TexReceipt, stages: Option<u8>) {
        for seen in &tex.seen {
            match seen {
                Seen::Texture { words, .. } => {
                    if self.tex_seen.len() < MAX_SEEN { self.tex_seen.insert(*words); }
                    else if !self.tex_seen.contains(words) { self.seen_dropped += 1; }
                }
                Seen::Sampler { words, source, unmapped } => {
                    if self.smp_seen.len() >= MAX_SEEN && !self.smp_seen.contains_key(words) {
                        self.seen_dropped += 1;
                    } else {
                        let entry = self.smp_seen.entry(*words).or_default();
                        entry.0 |= 1 << *source as u8;
                        entry.1 |= *unmapped;
                    }
                }
            }
        }
        let Some(index) = batch_pass else { return };
        if stages != Some(tex.stages) || tex.unresolved { return; }
        let pass = &mut self.batch_passes[index];
        pass.tex_resolved += 1;
        pass.tex_draws += usize::from(tex.textures > 0);
        if let Some(why) = tex.refusal {
            pass.tex_refusal = Some(pass.tex_refusal.map_or(why, |old| old.min(why)));
        }
        for seen in &tex.seen {
            if let &Seen::Texture { base, span, ready: true, .. } = seen
                && !pass.tex_ready.contains(&(base, span))
            {
                if pass.tex_ready.len() < MAX_PASS_TEX { pass.tex_ready.push((base, span)); } else { pass.tex_overflow = true; }
            }
        }
    }

    fn render(&mut self, label: &str, view: u64, out: &mut String) {
        for (_, pending) in std::mem::take(&mut self.pending) {
            // The vs and ps here are code hashes, not receipt reads.
            self.tally(pending.batch_pass, PairClass::Unresolved);
            let reason = if pending.claimed { "recorder_unsettled" }
                else if pending.draw.import == "DrawIndexMultiInstanced" { "unsupported_draw_form" }
                else { "packet_not_recorded" };
            let pair = self.pairless(pending.programs, reason);
            self.row(pending.draw, pair);
        }
        let (opened, closed, orphan_close, pass_flips) = (self.opened, self.closed, self.orphan_close, self.flips_with_pass);
        let (lead_open, lead_close, lead_overflow) = (self.lead_open, self.lead_close, self.lead_overflow);
        let lead_close_after_cut = self.lead_close_after_cut;
        let flips = self.scored_flips();
        let unclosed = self.unclosed + self.open.len() as u64;
        let mut batches_crossed_max = 0;
        let mut batches_crossed = [0; 3];
        for changes in self.batch_passes.iter_mut().filter_map(PassBatches::crossings) {
            batches_crossed_max = batches_crossed_max.max(changes);
            batches_crossed[changes.min(2) as usize] += 1;
        }
        let batches_unread = opened - batches_crossed.iter().sum::<u64>();
        let [zero, one, many] = batches_crossed;
        let _ = writeln!(out, "NPASS SPOT_PASS label={label} view={view} opened={opened} closed={closed} unclosed={unclosed} orphan_close={orphan_close} flips={flips} pass_flips={pass_flips} batches_crossed_max={batches_crossed_max} batches_crossed=0:{zero},1:{one},2+:{many} batches_unread={batches_unread} lead_open={lead_open} lead_close={lead_close} lead_overflow={lead_overflow} lead_close_after_cut={lead_close_after_cut}");
        let mut mix = [0_u64; 4];
        for pass in &self.batch_passes { mix[pass.mix() as usize] += 1; }
        // A pass opened past the MAX_BATCH_SAMPLES cap has no counters at all.
        mix[PassMix::Unresolved as usize] += opened - self.batch_passes.len() as u64;
        let [all_22d, mixed, none, unresolved] = mix;
        let passes = all_22d + mixed + none + unresolved;
        let _ = writeln!(out, "NPASS SPOT_PASSMIX label={label} view={view} passes={passes} all_22d={all_22d} mixed={mixed} none={none} unresolved={unresolved}");
        let mut tex = [0_u64; 8];
        for pass in &self.batch_passes { tex[pass.tex_mix() as usize] += 1; }
        tex[TexMix::Unresolved as usize] += opened - self.batch_passes.len() as u64;
        let [no_tex, tex_ready_all, gpu_written, xor_sw, fmt_unmapped, meta_words, other_refused, tex_unresolved] = tex;
        let passes = tex.iter().sum::<u64>();
        // The guest bytes a hash of each distinct image costs once per flip, over the passes
        // with every texture ready.
        let mut hashed = HashSet::new();
        let mut bytes = 0_u64;
        for pass in self.batch_passes.iter().filter(|pass| pass.tex_mix() == TexMix::Ready) {
            for &(base, span) in &pass.tex_ready {
                if hashed.insert((pass.flip, base, span)) { bytes += span; }
            }
        }
        let bytes_per_flip = if flips == 0 { 0 } else { bytes / flips };
        let (distinct_t, distinct_s, seen_dropped) = (self.tex_seen.len(), self.smp_seen.len(), self.seen_dropped);
        let from = |source: SamplerSource| self.smp_seen.values().filter(|(bits, _)| bits & (1 << source as u8) != 0).count();
        let (s_const, s_load, s_user, s_other) = (from(SamplerSource::Const), from(SamplerSource::Load), from(SamplerSource::User), from(SamplerSource::Other));
        let s_nonzero_unmapped = self.smp_seen.values().filter(|(_, unmapped)| *unmapped).count();
        let _ = writeln!(out, "NPASS SPOT_TEXMIX label={label} view={view} passes={passes} no_tex={no_tex} tex_ready_all={tex_ready_all} gpu_written={gpu_written} xor_sw={xor_sw} fmt_unmapped={fmt_unmapped} meta_words={meta_words} other_refused={other_refused} unresolved={tex_unresolved} distinct_t={distinct_t} bytes_per_flip={bytes_per_flip} distinct_s={distinct_s} s_const={s_const} s_load={s_load} s_user={s_user} s_other={s_other} s_nonzero_unmapped={s_nonzero_unmapped} seen_dropped={seen_dropped}");
        for (&(draw, pair), &draws) in &self.rows {
            let Draw { caller, attributed, site, import, kind, masks, records } = draw;
            let form = match site {
                0x91440c => "DrawIndexOffset",
                0xa2a20a => "DrawIndexIndirectMulti",
                0xad8f11 => "walk_single_mask",
                0xad9587 => "walk_dual_mask",
                0xa9ccd1 => "model_indirect",
                _ => "other",
            };
            let format_mask = |mask: Option<u64>| mask.map_or_else(|| "-".into(), |value| format!("{value:016x}"));
            let mut mask = format_mask(masks[0]);
            if site == 0xad9587 { let _ = write!(mask, ",{}", format_mask(masks[1])); }
            let kind = kind.map_or_else(|| "-".into(), |value| value.to_string());
            let pair_id = format_mask(pair.id);
            let (vs, ps) = (format_mask(pair.vs), format_mask(pair.ps));
            let store = pair.store.name();
            let attribution = if attributed { "known" } else { "other" };
            let reason = pair.reason;
            let records = draws * u64::from(records);
            let _ = writeln!(out, "NPASS SPOT_DRAW label={label} view={view} caller={caller:#x} form={form} kind={kind} mask={mask} pair={pair_id} vs={vs} ps={ps} store={store} draws={draws} records={records} attribution={attribution} site={site:#x} import={import} pairless={reason}");
        }
        let (draws_in_pass, attributed, other, overflow) = (self.draws_in_pass, self.attributed, self.other, self.overflow);
        let _ = writeln!(out, "NPASS SPOT_TOTAL label={label} view={view} draws_in_pass={draws_in_pass} attributed={attributed} other={other} overflow={overflow}");
        let _ = writeln!(out, "{}", CALLER_READS.row(view));
        let _ = writeln!(out, "NPASS SPOT_CLEAR label={label} view={view} caller=0xa12ef4 no_op={} fills_emitted=unobserved partial=unobserved unobserved={}", self.clear_no_op, self.clear_unobserved);
    }
}

pub(super) fn render(epoch: u64, label: &str, view: u64, out: &mut String) {
    if let Some(window) = CAPTURE.get() {
        let mut window = window.lock();
        if window.epoch == epoch { window.render(label, view, out); }
    }
}

fn read<const N: usize>(address: u64) -> Option<[u8; N]> {
    let mut bytes = [0; N];
    crate::mem::copy_checked_diagnostic(address, &mut bytes, crate::mem::MAP_GEN.load(Relaxed))?;
    Some(bytes)
}

fn ptr(at: u64) -> Option<u64> { read(at).map(u64::from_le_bytes) }

/// A caller-walk read: `ptr` with the capture's bounded retry, counted in CALLER_READS.
fn caller_ptr(at: u64) -> Option<u64> {
    CALLER_READS.read(|held| {
        // MEM is held by the last attempt only. No hook site runs with MEM held.
        let _held = held.then(|| crate::mem::MEM.lock());
        let mut bytes = [0; 8];
        crate::mem::copy_checked_reason(at, &mut bytes, crate::mem::MAP_GEN.load(Acquire)).map_err(|refusal| {
            matches!(refusal.cause, crate::mem::CopyRefusalCause::GenEntry | crate::mem::CopyRefusalCause::GenMid
                | crate::mem::CopyRefusalCause::GenPost)
        })?;
        Ok(u64::from_le_bytes(bytes))
    })
}

fn rva(base: u64, pc: u64) -> Option<u32> {
    let offset = pc.checked_sub(base)?;
    (offset < 0x1e7848c).then_some(offset as u32)
}

pub(super) fn setup(site: u64, encoder: u64, caller: u32, epoch: u64, depth_bound: Option<bool>) {
    if (site, caller) != (0x912080, OPEN) && (site, caller) != (0x9133f0, CLEAR) { return; }
    let Some(capture) = CAPTURE.get() else { return };
    let mut window = capture.lock();
    if window.epoch != epoch { return; }
    if window.flip == 0 {
        // A pass that opens before the first cut is not scored. Remember its
        // key so its close after the cut is not an orphan. OPEN_COUNT stays
        // untouched, so the draw guard never attributes into it.
        if site == 0x912080 {
            window.note_lead(epoch, super::span::producer().map(|producer| (producer, encoder)));
        }
        return;
    }
    let Some(producer) = super::span::producer() else {
        window.overflow += 1;
        return;
    };
    let key = (producer, encoder);
    if site == 0x912080 {
        window.open(key);
        OPEN_COUNT.store(window.open.len() as u32, Relaxed);
    } else if depth_bound == Some(false)
        && let Some(active) = window.open.iter_mut().find(|active| active.key == key && !active.clear_no_op)
    {
        active.clear_no_op = true;
        window.clear_unobserved -= 1;
        window.clear_no_op += 1;
    }
}

extern "sysv64" fn close_hook(regs: *const u64, _: u32, _: u32, _: *const [u8; 16]) -> *const u64 {
    if let Some(capture) = CAPTURE.get() {
        let mut window = capture.lock();
        if window.armed() {
            let context = unsafe { *regs.add(3) }; // RBX is C at the fade return.
            let key = super::span::producer().zip(ptr(context));
            if window.closing(key) {
                OPEN_COUNT.store(window.open.len() as u32, Relaxed);
                if window.flip == 0 && window.open.is_empty() && !window.leading() { GATE.store(0, Relaxed); }
            }
        }
    }
    std::ptr::null()
}

fn caller(base: u64, site: u32, frame: u64, return_rva: u32, ptr: impl Fn(u64) -> Option<u64>) -> (u32, bool) {
    let frame_caller = |frame: u64| ptr(frame.checked_add(8)?).and_then(|pc| rva(base, pc));
    let immediate = frame_caller(frame);
    let expected = match (site, immediate) {
        (0x91440c | 0xa2a20a, Some(0xab587e)) => &[0xa13025, 0xa1303c, 0xa1307f][..],
        (0xa9ccd1, Some(0xa9c903 | 0xa9c985)) => &[0xa1305e],
        (0xad8f11 | 0xad9587, Some(0xab630f)) => &[0xa1309c, 0xa130bc],
        _ => &[],
    };
    if !expected.is_empty()
        && let Some(call) = ptr(frame).and_then(frame_caller).and_then(|ret| ret.checked_sub(5))
        && expected.contains(&call)
    {
        return (call, true);
    }
    (immediate.unwrap_or(return_rva), false)
}

fn walk(site: u32, frame: u64) -> (Option<u32>, [Option<u64>; 2]) {
    // Record selectors in the game's mask table. Bases vary per section.
    let saved = match site {
        0xad8f11 => 0x10, // The single child saved the dispatcher's R14.
        0xad9587 => 0x68, // The dual child saved the incoming descriptor.
        _ => return (None, [None, None]),
    };
    let Some(d) = ptr(frame.wrapping_sub(saved)) else { return (None, [None, None]); };
    let descriptor = |at| read::<8>(at).map(|bytes| {
        let kind = u32::from_le_bytes(bytes[..4].try_into().unwrap());
        let index = u64::from(u32::from_le_bytes(bytes[4..].try_into().unwrap()));
        let mask = match kind {
            0 => Some(index + 4),
            1 => Some(1),
            2 | 5 => Some(0),
            3 => Some(2),
            4 => Some(3),
            6 => Some(index + 0x18),
            _ => None,
        };
        (kind, mask)
    });
    let (kind, mask) = descriptor(d + 0x20).unzip();
    let masks = if site == 0xad9587 {
        let first = ptr(d + 8).and_then(|sub| descriptor(sub + 0x44)).and_then(|(_, mask)| mask);
        // The dual child can override the second selector for kinds 1–5.
        // Spot's kind 0/6 descriptors take the unmodified route.
        let second = matches!(kind, Some(0 | 6)).then_some(mask.flatten()).flatten();
        [first, second]
    } else {
        [mask.flatten(), None]
    };
    (kind, masks)
}

#[derive(Clone, Copy)]
struct Guarded {
    epoch: u64,
    flip: u32,
    cb: u64,
    batch_pass: Option<usize>,
    draw: Draw,
    programs: Programs,
}

thread_local! {
    static GUARD: Cell<Option<Guarded>> = const { Cell::new(None) };
    static RECEIPT: Cell<Option<Receipt>> = const { Cell::new(None) };
}

pub(super) fn guard(cb: u64, frame: u64, return_pc: u64, import: &'static str, records: u32) {
    if OPEN_COUNT.load(Relaxed) == 0 { return; }
    GUARD.set(None);
    let Some(capture) = CAPTURE.get() else { return };
    let Some(&Ok(base)) = TITLE.get() else { return };
    let (epoch, flip, batch_pass) = {
        let window = capture.lock();
        if !window.armed() || window.open.is_empty() { return; }
        let Some(producer) = super::span::producer() else { return };
        let Some(active) = window.open.iter().find(|active| active.key.0 == producer
            && ptr(active.key.1) == Some(cb)) else { return; };
        (window.epoch, active.flip, active.batch_pass)
    };
    let return_rva = rva(base, return_pc).unwrap_or(0);
    let site = return_rva.saturating_sub(5);
    let (caller, attributed) = caller(base, site, frame, return_rva, caller_ptr);
    debug_assert!(!attributed || CALLERS.contains(&caller));
    let (kind, masks) = walk(site, frame);
    let programs = super::readers::spot_programs(cb, &ptr, |at| read::<1>(at).map(|b| b[0]))
        .map(|address| address.and_then(|addr| crate::hle::libs::agc::shader_registration(addr).map(|reg| (addr, reg))));
    GUARD.set(Some(Guarded { epoch, flip, cb, batch_pass, draw: Draw { caller, attributed, site, import, kind, masks, records }, programs }));
}

pub(crate) fn take_guard(cb: u64) -> impl FnOnce(u64) {
    let guard = GUARD.take().filter(|guard| guard.cb == cb);
    move |address| {
        let Some(guard) = guard.filter(|_| address != 0) else { return };
        let mut window = CAPTURE.get().unwrap().lock();
        if window.epoch == guard.epoch && window.armed() {
            debug_assert!(guard.flip <= window.last_cut);
            window.issue(address, guard.draw, guard.programs, guard.batch_pass);
        }
    }
}

#[derive(Clone, Copy)]
struct Receipt {
    batches: Option<BatchSpan>,
    pair: Option<DrawPair>,
    mixed: bool,
    incomplete: bool,
}

pub(in crate::gpu) struct Scope {
    epoch: u64,
    address: u64,
    serial: u64,
    previous: Option<Receipt>,
    previous_tex: TexReceipt,
}

impl Scope {
    pub(in crate::gpu) fn begin(address: u64) -> Option<Self> {
        let mut window = CAPTURE.get()?.lock();
        let epoch = window.epoch;
        let pending = window.pending.get_mut(&address)?;
        if pending.claimed { return None; }
        pending.claimed = true;
        let previous = RECEIPT.replace(Some(Receipt { batches: None, pair: None, mixed: false, incomplete: false }));
        Some(Self { epoch, address, serial: pending.serial, previous, previous_tex: TEX.take() })
    }
}

pub(in crate::gpu) fn scoped() -> bool { RECEIPT.get().is_some() }

pub(in crate::gpu) fn recorded(batch: impl FnOnce() -> Batch, pair: Option<DrawPair>) {
    if let Some(mut receipt) = RECEIPT.get() {
        let span = BatchSpan::one(batch());
        if let Some(batches) = &mut receipt.batches {
            batches.extend(span);
        } else {
            receipt.batches = Some(span);
        }
        if let Some(pair) = pair {
            if receipt.pair.is_some_and(|first| first.spot_key() != pair.spot_key()) { receipt.mixed = true; }
            receipt.pair = Some(pair);
        } else {
            receipt.incomplete = true;
        }
        RECEIPT.set(Some(receipt));
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        let receipt = RECEIPT.replace(self.previous).unwrap();
        let tex = TEX.replace(std::mem::take(&mut self.previous_tex));
        let mut window = CAPTURE.get().unwrap().lock();
        if window.epoch != self.epoch || window.pending.get(&self.address).is_none_or(|p| p.serial != self.serial) { return; }
        let pending = window.pending.remove(&self.address).unwrap();
        window.record_batches(pending, receipt.batches);
        let (pair, class) = match receipt {
            Receipt { mixed: true, .. } => (window.pairless(pending.programs, "multiple_record_pairs"), PairClass::Unresolved),
            Receipt { pair: Some(pair), incomplete: false, .. } => {
                let pair = window.identify(pair);
                (pair, pair.proven_class())
            }
            _ => (window.pairless(pending.programs, "no_p3a_receipt"), PairClass::Unresolved),
        };
        window.tally(pending.batch_pass, class);
        // A draw's stages are its vertex stage and its pixel stage when its pair has one.
        let stages = (class != PairClass::Unresolved).then(|| 1 + u8::from(pair.ps.is_some()));
        window.tally_tex(pending.batch_pass, &tex, stages);
        window.row(pending.draw, pair);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw(caller: u32, attributed: bool, site: u32) -> Draw {
        Draw { caller, attributed, site, import: "DrawIndexIndirect", kind: None, masks: [None; 2], records: 1 }
    }

    // The caller walk of one 0x91440c draw: frame -> parent, immediate 0xab587e, grandparent
    // call 0xa1303c. `refusals` is how many leading attempts of the first read (frame+8) fail.
    fn walk_with_refusals(counts: &CallerReads, refusals: u32, generation: bool) -> (u32, bool) {
        let (base, frame, parent) = (0x1000_0000_u64, 0x2000_u64, 0x3000_u64);
        let left = Cell::new(refusals);
        let load = |at: u64| counts.read(|_held| {
            if at == frame + 8 && left.get() > 0 {
                left.set(left.get() - 1);
                return Err(generation);
            }
            if at == frame { Ok(parent) }
            else if at == frame + 8 { Ok(base + 0xab587e) }
            else if at == parent + 8 { Ok(base + 0xa1303c + 5) }
            else { Err(false) }
        });
        caller(base, 0x91440c, frame, 0x914411, load)
    }

    #[test]
    fn a_refused_caller_read_is_retried_and_counted() {
        let counts = CallerReads::new();
        // Refused once, then read: the real caller, one retry_ok. Three reads are made.
        assert_eq!(walk_with_refusals(&counts, 1, true), (0xa1303c, true));
        assert_eq!(counts.row(6), "A7 SPOTCAP_CALLER_READS view=6 reads=3 refused=1 retry_ok=1 retry_fail=0");
        // Refused twice: the second attempt fails and the held attempt reads it.
        let counts = CallerReads::new();
        assert_eq!(walk_with_refusals(&counts, 2, true), (0xa1303c, true));
        assert_eq!(counts.row(6), "A7 SPOTCAP_CALLER_READS view=6 reads=3 refused=1 retry_ok=1 retry_fail=0");
        // Never refused: nothing changes and nothing is retried.
        let counts = CallerReads::new();
        assert_eq!(walk_with_refusals(&counts, 0, true), (0xa1303c, true));
        assert_eq!(counts.row(6), "A7 SPOTCAP_CALLER_READS view=6 reads=3 refused=0 retry_ok=0 retry_fail=0");
    }

    #[test]
    fn a_caller_read_refused_past_the_bound_falls_back_and_counts_retry_fail() {
        // Three generation refusals use the first, second and held attempts: still refused.
        let counts = CallerReads::new();
        assert_eq!(walk_with_refusals(&counts, 3, true), (0x914411, false));
        assert_eq!(counts.row(6), "A7 SPOTCAP_CALLER_READS view=6 reads=1 refused=1 retry_ok=0 retry_fail=1");
        // Other refusals are not retried, as in the shader capture, and also fall back.
        let counts = CallerReads::new();
        let mut attempts = 0;
        assert_eq!(counts.read(|_| { attempts += 1; Err::<u8, _>(false) }), None);
        assert_eq!(attempts, 1);
        assert_eq!(counts.row(6), "A7 SPOTCAP_CALLER_READS view=6 reads=1 refused=1 retry_ok=0 retry_fail=1");
        // The held attempt is the third and only the third.
        let mut held = vec![];
        let counts = CallerReads::new();
        let _ = counts.read(|h| { held.push(h); Err::<u8, _>(true) });
        assert_eq!(held, [false, false, true]);
    }

    #[test]
    fn spot_pass_captures_all_six_caller_frames_and_conserves_draws() {
        let mut window = Window { flip: 1, last_cut: 1, ..Default::default() };
        let key = (3, 7);
        window.open(key);
        let base = 0x1000_0000;
        let frame = 0x2000;
        let parent = 0x3000;
        let sites = [0x91440c, 0xa2a20a, 0xa9ccd1, 0x91440c, 0xad8f11, 0xad9587];
        let immediate = [0xab587e, 0xab587e, 0xa9c903, 0xab587e, 0xab630f, 0xab630f];
        for (i, &call) in CALLERS.iter().enumerate() {
            let load = |at| {
                if at == frame { Some(parent) }
                else if at == frame + 8 { Some(base + immediate[i]) }
                else if at == parent + 8 { Some(base + u64::from(call) + 5) }
                else { None }
            };
            assert_eq!(caller(base, sites[i], frame, sites[i] + 5, load), (call, true));
            let mut issued = draw(call, true, sites[i]);
            if sites[i] == 0xa2a20a { issued.records = 3; }
            window.issue(i as u64, issued, [None; 2], Some(0));
        }
        let unrelated = caller(base, 0x91440c, frame, 0x914411, |at|
            (at == frame + 8).then_some(base + 0xa25e9d));
        assert_eq!(unrelated, (0xa25e9d, false));
        window.issue(10, draw(unrelated.0, false, 0x91440c), [None; 2], Some(0));
        // A CP cut during the same producer's pass keeps the opening flip.
        window.flip = 2;
        window.last_cut = 2;
        assert_eq!(window.open[0].flip, 1);
        window.close(key);
        let mut out = String::new();
        window.render("A", 6, &mut out);
        assert_eq!(out.lines().filter(|line| line.starts_with("NPASS SPOT_DRAW ")).count(), 7);
        assert!(out.contains("opened=1 closed=1 unclosed=0 orphan_close=0 flips=1 pass_flips=1"));
        assert!(out.contains("draws_in_pass=7 attributed=6 other=1 overflow=0"));
        assert!(out.contains("
A7 SPOTCAP_CALLER_READS view=6 reads="));
        assert!(out.lines().any(|line| line.contains("caller=0xa1303c ") && line.contains("records=3 ")));
        assert!(out.contains("pairless=packet_not_recorded"));
    }

    #[test]
    fn spot_rows_count_overflow_and_missing_boundaries() {
        let mut window = Window { flip: 1, ..Default::default() };
        window.open((2, 3));
        window.close((2, 4));
        for i in 0..=MAX_ROWS {
            window.issue(i as u64, draw(i as u32, false, 0), [None; 2], Some(0));
        }
        let mut out = String::new();
        window.render("A", 1, &mut out);
        assert_eq!(window.rows.len(), MAX_ROWS);
        assert_eq!(window.draws_in_pass, window.attributed + window.other);
        assert_eq!(window.draws_in_pass, window.rows.values().sum::<u64>() + window.overflow);
        assert_eq!(window.overflow, 1);
        assert!(out.contains("opened=1 closed=0 unclosed=1 orphan_close=1"));
    }

    #[test]
    fn spot_counts_ordered_batch_changes_and_leaves_unread_passes_out_of_the_histogram() {
        let mut window = Window { flip: 1, ..Default::default() };
        let key = (2, 3);
        let draws = [
            vec![Some(BatchSpan::one((1, 1)))],
            vec![Some(BatchSpan::one((1, 1))), Some(BatchSpan::one((1, 2))), Some(BatchSpan::one((1, 2)))],
            vec![Some(BatchSpan { first: (1, 1), last: (2, 1), changes: 1 }), Some(BatchSpan::one((1, 1)))],
            vec![Some(BatchSpan::one((1, 1))), None],
            vec![],
        ];
        for (index, draws) in draws.into_iter().enumerate() {
            window.open(key);
            let draw = draw(0, false, 0);
            for i in 0..draws.len() {
                window.issue(i as u64, draw, [None; 2], Some(index));
            }
            window.close(key);
            let mut completion: Vec<_> = draws.into_iter().enumerate().collect();
            if completion.len() > 1 {
                completion.swap(0, 1);
            }
            for (i, span) in completion {
                let pending = window.pending.remove(&(i as u64)).unwrap();
                window.record_batches(pending, span);
            }
        }
        let mut out = String::new();
        window.render("A", 1, &mut out);
        assert!(out.contains("batches_crossed_max=2 batches_crossed=0:1,1:1,2+:1 batches_unread=2"), "{out}");
    }

    fn first_cut(window: &mut Window) {
        window.last_cut = 1;
        window.flip = 1;
    }

    #[test]
    fn spot_lead_pass_closes_after_the_first_cut_without_counting_as_open_or_orphan() {
        let mut window = Window { epoch: 4, ..Default::default() };
        window.note_lead(4, Some((3, 7)));
        window.note_lead(4, Some((3, 8)));
        // A repeat open of one encoder keeps a single entry but counts as an open.
        window.note_lead(4, Some((3, 8)));
        assert_eq!((window.lead.len(), window.lead_open), (2, 3));
        // Lead entries never join the open list, so nothing is attributed to them.
        assert!(window.open.is_empty());
        assert_eq!((window.opened, window.clear_unobserved), (0, 0));
        first_cut(&mut window);
        assert!(window.closing(Some((3, 7))));
        assert_eq!((window.lead_close, window.lead.len()), (1, 1));
        // A second close of the same pass is not a lead close.
        assert!(window.closing(Some((3, 7))));
        assert_eq!((window.lead_close, window.orphan_close, window.closed), (1, 1, 0));
        let mut out = String::new();
        window.render("A", 6, &mut out);
        assert!(out.contains("opened=0 closed=0 unclosed=0 orphan_close=1 "), "{out}");
        assert!(out.contains("lead_open=3 lead_close=1 lead_overflow=0 lead_close_after_cut=1
"), "{out}");
    }

    #[test]
    fn spot_lead_close_after_cut_counts_only_lead_closes_that_arrive_after_the_first_cut() {
        let mut window = Window { epoch: 1, ..Default::default() };
        window.note_lead(1, Some((3, 7)));
        window.note_lead(1, Some((3, 8)));
        window.note_lead(1, Some((3, 9)));
        // Before the cut: a lead close counts as a lead close only.
        assert!(window.closing(Some((3, 7))));
        assert_eq!((window.lead_close, window.lead_close_after_cut), (1, 0));
        first_cut(&mut window);
        // After the cut: counted in both. A repeat close is an orphan and counts in neither.
        assert!(window.closing(Some((3, 8))));
        assert!(window.closing(Some((3, 8))));
        assert_eq!((window.lead_close, window.lead_close_after_cut, window.orphan_close), (2, 1, 1));
        // A close matching an open entry first is not a lead close at all.
        window.open((3, 9));
        assert!(window.closing(Some((3, 9))));
        assert_eq!((window.lead_close, window.lead_close_after_cut, window.closed), (2, 1, 1));
        let mut out = String::new();
        window.render("A", 6, &mut out);
        assert!(out.contains("lead_open=3 lead_close=2 lead_overflow=0 lead_close_after_cut=1
"), "{out}");
    }

    #[test]
    fn spot_lead_close_matches_an_open_entry_first() {
        let mut window = Window { epoch: 1, ..Default::default() };
        window.note_lead(1, Some((3, 7)));
        first_cut(&mut window);
        window.open((3, 7));
        assert!(window.closing(Some((3, 7))));
        assert_eq!((window.closed, window.lead_close, window.orphan_close), (1, 0, 0));
        assert!(window.closing(Some((3, 7))));
        // The open after the cut replaced the lead entry, so a second close is an orphan.
        assert_eq!((window.closed, window.lead_close, window.orphan_close), (1, 0, 1));
    }

    #[test]
    fn spot_lead_pass_closing_before_the_cut_leaves_the_list_so_a_later_close_is_an_orphan() {
        let mut window = Window { epoch: 1, ..Default::default() };
        window.note_lead(1, Some((3, 7)));
        // Leading: the close settles the lead entry.
        assert!(window.closing(Some((3, 7))));
        assert_eq!((window.lead_close, window.orphan_close, window.lead.len()), (1, 0, 0));
        // Leading with no lead match is not handled.
        assert!(!window.closing(Some((3, 7))));
        first_cut(&mut window);
        // The key is reused every frame; a later unmatched close is a real orphan.
        assert!(window.closing(Some((3, 7))));
        assert_eq!((window.lead_close, window.orphan_close), (1, 1));
    }

    #[test]
    fn spot_open_after_the_cut_reusing_a_lead_key_drops_the_lead_entry() {
        let mut window = Window { epoch: 1, ..Default::default() };
        window.note_lead(1, Some((3, 7)));
        window.note_lead(1, Some((3, 8)));
        first_cut(&mut window);
        window.open((3, 7));
        assert_eq!(window.lead, vec![(3, 8)]);
        assert_eq!((window.opened, window.lead_open), (1, 2));
    }

    #[test]
    fn spot_lead_list_is_bounded_and_counts_its_overflow() {
        let mut window = Window { epoch: 1, ..Default::default() };
        for encoder in 0..=MAX_OPEN as u64 {
            window.note_lead(1, Some((9, encoder)));
        }
        window.note_lead(1, None);
        assert_eq!(window.lead.len(), MAX_OPEN);
        assert_eq!((window.lead_open, window.lead_overflow), (MAX_OPEN as u64 + 2, 2));
        first_cut(&mut window);
        // The key that did not fit is not remembered, so its close is an orphan.
        assert!(window.closing(Some((9, MAX_OPEN as u64))));
        assert_eq!((window.lead_close, window.orphan_close), (0, 1));
        let mut out = String::new();
        window.render("A", 6, &mut out);
        assert!(out.contains(&format!("lead_open={} lead_close=0 lead_overflow=2", MAX_OPEN + 2)), "{out}");
    }

    #[test]
    fn spot_close_matching_nothing_after_the_cut_is_still_an_orphan() {
        let mut window = Window { epoch: 1, ..Default::default() };
        window.note_lead(1, Some((3, 7)));
        first_cut(&mut window);
        // Opens after the first cut are not lead entries, and a pass that
        // opened before arm has none either.
        window.note_lead(1, Some((3, 9)));
        assert_eq!((window.lead.len(), window.lead_open), (1, 1));
        assert!(window.closing(Some((3, 9))));
        assert!(window.closing(Some((5, 7))));
        assert_eq!((window.orphan_close, window.lead_close, window.closed), (2, 0, 0));
        // After the last cut a close with no open entry is not handled at all.
        window.flip = 0;
        window.last_cut = 128;
        assert!(!window.closing(Some((3, 7))));
        assert_eq!((window.orphan_close, window.lead_close), (2, 0));
        assert!(window.lead.len() == 1);
    }

    #[test]
    fn spot_lead_entries_belong_to_their_window_epoch() {
        let mut window = Window { epoch: 1, ..Default::default() };
        // A hook from another epoch cannot add a lead entry.
        window.note_lead(2, Some((3, 7)));
        assert_eq!((window.lead.len(), window.lead_open), (0, 0));
        window.note_lead(1, Some((3, 7)));
        // Arming the next window replaces this one whole, lead list included.
        let mut next = Window { epoch: 2, ..Default::default() };
        first_cut(&mut next);
        assert!(next.closing(Some((3, 7))));
        assert_eq!((next.lead_close, next.orphan_close), (0, 1));
        // A stopped window takes no lead entries.
        let mut stopped = Window { epoch: 2, stopped: true, ..Default::default() };
        stopped.note_lead(2, Some((3, 7)));
        assert_eq!(stopped.lead_open, 0);
    }

    #[test]
    fn spot_store_state_prints_unloaded_unlooked_or_a_lookup_result() {
        let mut window = Window { flip: 1, ..Default::default() };
        let base = Pair { id: Some(1), vs: Some(2), ps: Some(3), reason: "-", ..Pair::default() };
        for (store, name) in [
            (StoreState::Unloaded, "unloaded"), (StoreState::Yes, "yes"),
            (StoreState::No, "no"), (StoreState::Unlooked, "unlooked"),
        ] {
            window.row(draw(1, true, 0x91440c), Pair { store, ..base });
            let mut out = String::new();
            window.render("A", 1, &mut out);
            assert!(out.contains(&format!(" store={name} ")), "{out}");
            window.rows.clear();
        }
        assert_eq!(Pair::default().store, StoreState::Unlooked);
    }

    fn passmix_row(window: &mut Window) -> String {
        let mut out = String::new();
        window.render("A", 6, &mut out);
        let rows: Vec<_> = out.lines().filter(|line| line.starts_with("NPASS SPOT_PASSMIX ")).collect();
        assert_eq!(rows.len(), 1, "{out}");
        assert_eq!(out.lines().position(|line| line.starts_with("NPASS SPOT_PASSMIX ")),
            out.lines().position(|line| line.starts_with("NPASS SPOT_PASS ")).map(|at| at + 1), "{out}");
        rows[0].to_string()
    }

    // Open one pass and issue then settle one draw per class, as Scope::drop does. `close` ends it.
    fn pass_of(window: &mut Window, key: EncoderKey, classes: &[PairClass], close: bool) {
        window.open(key);
        let index = window.batch_passes.len() - 1;
        for (i, &class) in classes.iter().enumerate() {
            let address = (index * 100 + i) as u64;
            window.issue(address, draw(0, false, 0), [None; 2], Some(index));
            let pending = window.pending.remove(&address).unwrap();
            window.tally(pending.batch_pass, class);
        }
        if close { window.close(key); }
    }

    const P: PairClass = PairClass::Pair22d;
    const O: PairClass = PairClass::Other;
    const U: PairClass = PairClass::Unresolved;

    #[test]
    fn spot_passmix_counts_all_pair_mixed_and_none_passes() {
        let mut window = Window { flip: 1, ..Default::default() };
        pass_of(&mut window, (1, 1), &[P, P, P], true);
        pass_of(&mut window, (1, 2), &[P, O, P], true);
        pass_of(&mut window, (1, 3), &[O, O], true);
        pass_of(&mut window, (1, 4), &[P], true);
        assert_eq!(passmix_row(&mut window),
            "NPASS SPOT_PASSMIX label=A view=6 passes=4 all_22d=2 mixed=1 none=1 unresolved=0");
    }

    #[test]
    fn spot_passmix_a_pass_with_one_unresolved_draw_is_unresolved() {
        let mut window = Window { flip: 1, ..Default::default() };
        pass_of(&mut window, (1, 1), &[P, U, P], true);
        pass_of(&mut window, (1, 2), &[O, U], true);
        pass_of(&mut window, (1, 3), &[P, P], true);
        assert_eq!(passmix_row(&mut window),
            "NPASS SPOT_PASSMIX label=A view=6 passes=3 all_22d=1 mixed=0 none=0 unresolved=2");
    }

    #[test]
    fn spot_passmix_a_draw_never_settled_leaves_its_pass_unresolved() {
        let mut window = Window { flip: 1, ..Default::default() };
        window.open((1, 1));
        // Settled draw, then a draw left pending that render counts as pairless, then a reused address.
        window.issue(1, draw(0, false, 0), [None; 2], Some(0));
        let pending = window.pending.remove(&1).unwrap();
        window.tally(pending.batch_pass, P);
        window.issue(2, draw(0, false, 0), [None; 2], Some(0));
        window.close((1, 1));
        pass_of(&mut window, (1, 2), &[P], true);
        window.issue(900, draw(0, false, 0), [None; 2], Some(1));
        window.issue(900, draw(0, false, 0), [None; 2], Some(1));
        assert_eq!(passmix_row(&mut window),
            "NPASS SPOT_PASSMIX label=A view=6 passes=2 all_22d=0 mixed=0 none=0 unresolved=2");
    }

    #[test]
    fn spot_passmix_a_capped_pass_with_no_batch_pass_is_unresolved() {
        let mut window = Window { flip: 1, ..Default::default() };
        // Fill the batch table with closed, drawless passes (each counts as none).
        for _ in 0..MAX_BATCH_SAMPLES {
            window.open((9, 9));
            window.close((9, 9));
        }
        assert_eq!(window.batch_passes.len(), MAX_BATCH_SAMPLES);
        window.open((9, 9));
        assert_eq!(window.open.last().unwrap().batch_pass, None);
        window.close((9, 9));
        // The pass past the cap has no counters, so no draw of it was proven.
        let row = passmix_row(&mut window);
        assert_eq!(row, format!("NPASS SPOT_PASSMIX label=A view=6 passes={} all_22d=0 mixed=0 none={MAX_BATCH_SAMPLES} unresolved=1",
            MAX_BATCH_SAMPLES + 1));
    }

    #[test]
    fn spot_passmix_an_unclosed_pass_is_unresolved_and_a_drawless_closed_pass_is_none() {
        let mut window = Window { flip: 1, ..Default::default() };
        pass_of(&mut window, (1, 1), &[P, P], false);
        pass_of(&mut window, (1, 2), &[], true);
        // Opened again with the same key before closing: the first pass never closes.
        pass_of(&mut window, (1, 3), &[P], false);
        pass_of(&mut window, (1, 3), &[P], true);
        assert_eq!(passmix_row(&mut window),
            "NPASS SPOT_PASSMIX label=A view=6 passes=4 all_22d=1 mixed=0 none=1 unresolved=2");
    }

    #[test]
    fn spot_passmix_classifies_a_proven_pair_only_by_both_hashes() {
        let pair = |vs, ps| Pair { vs, ps, reason: "-", ..Pair::default() };
        assert_eq!(pair(Some(PAIR_22D.0), Some(PAIR_22D.1)).proven_class(), P);
        assert_eq!(pair(Some(PAIR_22D.0), Some(1)).proven_class(), O);
        assert_eq!(pair(Some(1), Some(PAIR_22D.1)).proven_class(), O);
        assert_eq!(pair(Some(PAIR_22D.0), None).proven_class(), O);
        assert_eq!(pair(None, None).proven_class(), O);
    }

    #[test]
    fn spot_off_has_no_window_allocation_or_log_rows() {
        assert!(!requested());
        arm(1);
        assert!(CAPTURE.get().is_none());
        assert!(Scope::begin(42).is_none());
        recorded(|| panic!("no recording batch read without a Spot scope"), None);
        let mut rows = String::from("NPASS fixture bytes\n");
        render(1, "A", 1, &mut rows);
        assert_eq!(rows.as_bytes(), b"NPASS fixture bytes\n");
    }

    #[test]
    fn spot_texmix_off_reads_and_keeps_nothing() {
        assert!(!requested());
        // No Spot scope: no snapshot, and a run's receipt is not put into this thread's state.
        assert!(!scoped());
        assert!(snapshot().is_none());
        let seen = TexReceipt { stages: 2, textures: 1, ..TexReceipt::default() };
        reused(Some(&seen));
        reused(None);
        TEX.with_borrow(|tex| assert!(tex.stages == 0 && !tex.unresolved && tex.seen.is_empty()));
        // A window that saw no bind prints no distinct texture or sampler.
        let mut window = Window { flip: 1, ..Default::default() };
        assert_eq!(texmix_row(&mut window),
            "NPASS SPOT_TEXMIX label=A view=6 passes=0 no_tex=0 tex_ready_all=0 gpu_written=0 xor_sw=0 fmt_unmapped=0 meta_words=0 other_refused=0 unresolved=0 distinct_t=0 bytes_per_flip=0 distinct_s=0 s_const=0 s_load=0 s_user=0 s_other=0 s_nonzero_unmapped=0 seen_dropped=0");
    }

    fn texmix_row(window: &mut Window) -> String {
        let mut out = String::new();
        window.render("A", 6, &mut out);
        let rows: Vec<_> = out.lines().filter(|line| line.starts_with("NPASS SPOT_TEXMIX ")).collect();
        assert_eq!(rows.len(), 1, "{out}");
        assert_eq!(out.lines().position(|line| line.starts_with("NPASS SPOT_TEXMIX ")),
            out.lines().position(|line| line.starts_with("NPASS SPOT_PASSMIX ")).map(|at| at + 1), "{out}");
        rows[0].to_string()
    }

    // A T# of R8G8B8A8 (format 56), 2D (type 9) and linear (swizzle 0) unless a field is set.
    fn tsharp(base: u64, format: u16, sw_mode: u32, ty: u32) -> Tsharp {
        let w = [(base >> 8) as u32, u32::from(format) << 20, 63, sw_mode << 20 | ty << 28, 0, 0, 0, 0];
        Tsharp::decode(&w)
    }

    const KB: u64 = 1024;

    // What one draw's binds read: `stages` stages bound and these textures (state, bytes).
    fn bound(stages: u8, textures: &[(Tsharp, SpotTexture, Option<u64>)]) -> TexReceipt {
        let mut tex = TexReceipt { stages, ..TexReceipt::default() };
        for (t, state, span) in textures { tex.add_texture(t, *state, *span); }
        tex
    }

    fn ready(base: u64, bytes: u64) -> (Tsharp, SpotTexture, Option<u64>) {
        (tsharp(base, 56, 0, 9), SpotTexture::Ready, Some(bytes))
    }

    // Open one pass, issue and settle one draw per receipt as `Scope::drop` does (a proven pair
    // of the other class with `stages` stages), and close it if asked.
    fn tex_pass(window: &mut Window, key: EncoderKey, draws: &[TexReceipt], close: bool) {
        window.open(key);
        let index = window.batch_passes.len() - 1;
        for (i, tex) in draws.iter().enumerate() {
            let address = (index * 100 + i) as u64;
            window.issue(address, draw(0, false, 0), [None; 2], Some(index));
            let pending = window.pending.remove(&address).unwrap();
            window.tally(pending.batch_pass, O);
            window.tally_tex(pending.batch_pass, tex, Some(2));
        }
        if close { window.close(key); }
    }

    /// The census asks about an image the OLD core holds, so the native format map is not its question: every format the native map adds
    /// (`vkformat`: 2_10_10_10 SNORM and SINT, 1_5_5_5, 5_5_5_1, 4_4_4_4, 10_10_10_2 UNORM, SNORM, UINT and SINT) is `FmtUnmapped` here whatever
    /// the device offers (the old core makes no image of it; its state is `Unkeyed`), the scaled kinds and every format no table has are the
    /// same refusal, and every format the old table maps is judged by the other refusals as before.
    #[test]
    fn spot_texture_census_names_every_format_the_old_core_holds_no_image_of() {
        use crate::gpu::native_frame::images::vkformat::made_up_device;
        made_up_device(None);
        let refusal = |format: u16, state: SpotTexture| texture_refusal(&tsharp(0x1000, format, 0, 9), state, Some(KB));
        for format in [44u16, 45, 46, 47, 48, 49, 51, 52, 53, 55, 134, 135, 136, 137, 0, 3, 30, 37] {
            assert_eq!(refusal(format, SpotTexture::Unkeyed), Some(Refusal::FmtUnmapped), "format {format}");
            assert!(!old_core_holds_format(format), "format {format}");
        }
        // Must change nothing: the old table's formats (2_10_10_10 UNORM and UINT among them) are ready, and a GPU-written one is named first.
        for format in [1u16, 20, 36, 50, 54, 56, 71, 130, 133, 169] {
            assert_eq!(refusal(format, SpotTexture::Ready), None, "format {format}");
            assert_eq!(refusal(format, SpotTexture::Cold), Some(Refusal::Other), "format {format}");
            assert_eq!(refusal(format, SpotTexture::GpuWritten), Some(Refusal::GpuWritten), "format {format}");
        }
        assert_eq!(refusal(44, SpotTexture::GpuWritten), Some(Refusal::GpuWritten));
    }

    #[test]
    fn spot_texmix_counts_one_pass_per_bucket() {
        let mut window = Window { flip: 1, last_cut: 2, ..Default::default() };
        tex_pass(&mut window, (1, 1), &[bound(2, &[ready(0x1000, 4 * KB)])], true);
        tex_pass(&mut window, (1, 2), &[bound(2, &[])], true);
        tex_pass(&mut window, (1, 3), &[bound(2, &[(tsharp(0x2000, 56, 0, 9), SpotTexture::GpuWritten, Some(KB))])], true);
        tex_pass(&mut window, (1, 4), &[bound(2, &[(tsharp(0x3000, 56, 20, 9), SpotTexture::Ready, Some(KB))])], true);
        tex_pass(&mut window, (1, 5), &[bound(2, &[(tsharp(0x4000, 0, 0, 9), SpotTexture::Unkeyed, None)])], true);
        let mut metadata = tsharp(0x5000, 56, 0, 9);
        metadata.raw[7] = 1;
        tex_pass(&mut window, (1, 6), &[bound(2, &[(metadata, SpotTexture::Ready, Some(KB))])], true);
        tex_pass(&mut window, (1, 7), &[bound(2, &[(tsharp(0x6000, 56, 0, 9), SpotTexture::Cold, Some(KB))])], true);
        let row = texmix_row(&mut window);
        assert!(row.starts_with("NPASS SPOT_TEXMIX label=A view=6 passes=7 no_tex=1 tex_ready_all=1 gpu_written=1 xor_sw=1 fmt_unmapped=1 meta_words=1 other_refused=1 unresolved=0 "), "{row}");
    }

    #[test]
    fn spot_texmix_a_pass_takes_its_first_refusal_over_its_draws() {
        let mut window = Window { flip: 1, last_cut: 2, ..Default::default() };
        let xor = (tsharp(0x3000, 56, 20, 9), SpotTexture::Ready, Some(KB));
        let written = (tsharp(0x2000, 56, 0, 9), SpotTexture::GpuWritten, Some(KB));
        // One ready draw and one refused draw: refused. Two refusals: the earlier in order.
        tex_pass(&mut window, (1, 1), &[bound(2, &[ready(0x1000, KB)]), bound(2, &[xor.clone()])], true);
        tex_pass(&mut window, (1, 2), &[bound(2, &[xor.clone(), written.clone()])], true);
        tex_pass(&mut window, (1, 3), &[bound(2, &[ready(0x1000, KB)]), bound(2, &[written])], true);
        let row = texmix_row(&mut window);
        assert!(row.contains(" passes=3 no_tex=0 tex_ready_all=0 gpu_written=2 xor_sw=1 "), "{row}");
        // The other refusals: min_lod, types outside 9 to 13, an unknown size, a texture
        // still uploading, and a cache that was busy.
        let mut lod = tsharp(0x1000, 56, 0, 9);
        lod.min_lod = 1;
        let mut window = Window { flip: 1, last_cut: 2, ..Default::default() };
        for (n, t) in [
            (lod, SpotTexture::Ready, Some(KB)),
            (tsharp(0x1000, 56, 0, 14), SpotTexture::Ready, Some(KB)),
            (tsharp(0x1000, 56, 0, 9), SpotTexture::Ready, None),
            (tsharp(0x1000, 56, 0, 9), SpotTexture::Uploading, Some(KB)),
            (tsharp(0x1000, 56, 0, 9), SpotTexture::Busy, Some(KB)),
        ].into_iter().enumerate() {
            tex_pass(&mut window, (1, n as u64), &[bound(2, &[t])], true);
        }
        let row = texmix_row(&mut window);
        assert!(row.contains(" passes=5 no_tex=0 tex_ready_all=0 gpu_written=0 xor_sw=0 fmt_unmapped=0 meta_words=0 other_refused=5 unresolved=0 "), "{row}");
    }

    #[test]
    fn spot_texmix_a_bind_not_proven_leaves_its_pass_unresolved() {
        let mut window = Window { flip: 1, last_cut: 2, ..Default::default() };
        // A draw that bound one stage of two, one with a read that is not proven, one whose
        // run had no receipt, and a pass with an unclosed pass among its draws.
        tex_pass(&mut window, (1, 1), &[bound(2, &[ready(0x1000, KB)]), bound(1, &[ready(0x1000, KB)])], true);
        let mut unread = bound(2, &[ready(0x1000, KB)]);
        unread.unresolved = true;
        tex_pass(&mut window, (1, 2), &[unread], true);
        tex_pass(&mut window, (1, 3), &[TexReceipt { unresolved: true, ..TexReceipt::default() }], true);
        tex_pass(&mut window, (1, 4), &[bound(2, &[ready(0x1000, KB)])], false);
        // A draw whose pair is not proven (no stage count), and one never settled.
        window.open((1, 5));
        window.issue(500, draw(0, false, 0), [None; 2], Some(4));
        let pending = window.pending.remove(&500).unwrap();
        window.tally(pending.batch_pass, U);
        window.tally_tex(pending.batch_pass, &bound(2, &[ready(0x1000, KB)]), None);
        window.close((1, 5));
        window.open((1, 6));
        window.issue(600, draw(0, false, 0), [None; 2], Some(5));
        window.close((1, 6));
        // Control: a proven pass.
        tex_pass(&mut window, (1, 7), &[bound(2, &[ready(0x1000, KB)])], true);
        let row = texmix_row(&mut window);
        assert!(row.contains(" passes=7 no_tex=0 tex_ready_all=1 gpu_written=0 xor_sw=0 fmt_unmapped=0 meta_words=0 other_refused=0 unresolved=6 "), "{row}");
    }

    #[test]
    fn spot_texmix_a_pass_past_the_cap_is_unresolved() {
        let mut window = Window { flip: 1, ..Default::default() };
        for _ in 0..MAX_BATCH_SAMPLES {
            window.open((9, 9));
            window.close((9, 9));
        }
        window.open((9, 9));
        window.close((9, 9));
        let row = texmix_row(&mut window);
        assert!(row.contains(&format!(" passes={} no_tex={MAX_BATCH_SAMPLES} tex_ready_all=0 ", MAX_BATCH_SAMPLES + 1)), "{row}");
        assert!(row.contains(" other_refused=0 unresolved=1 "), "{row}");
    }

    #[test]
    fn spot_texmix_hash_bytes_are_once_per_image_and_flip_over_ready_passes() {
        let mut window = Window { flip: 1, last_cut: 3, ..Default::default() };
        // Flip 1: image A twice (two passes) and a refused pass's image C, which is not hashed.
        tex_pass(&mut window, (1, 1), &[bound(2, &[ready(0x1000, 1000), ready(0x1000, 1000)])], true);
        tex_pass(&mut window, (1, 2), &[bound(2, &[ready(0x1000, 1000)])], true);
        tex_pass(&mut window, (1, 3), &[bound(2, &[ready(0x9000, 7000), (tsharp(0x2000, 56, 20, 9), SpotTexture::Ready, Some(1))])], true);
        // Flip 2: A again and B.
        window.flip = 2;
        tex_pass(&mut window, (1, 4), &[bound(2, &[ready(0x1000, 1000)]), bound(2, &[ready(0x8000, 500)])], true);
        let row = texmix_row(&mut window);
        // 2 scored flips: (1000 + 1000 + 500) / 2.
        assert!(row.contains(" tex_ready_all=3 ") && row.contains(" bytes_per_flip=1250 "), "{row}");
        // Distinct T#s: A (the same words every time), the image at 0x9000, the refused one at 0x2000, and B.
        assert!(row.contains(" distinct_t=4 "), "{row}");
    }

    #[test]
    fn spot_texmix_counts_distinct_samplers_by_source_and_unmapped_bits() {
        let mut window = Window { flip: 1, last_cut: 2, ..Default::default() };
        let (a, b, c, d) = ([1, 2, 3, 0], [9, 0, 0, 0], [0, 0, 0, 0x4000_0000], [0, 0, 0, 0x100]);
        let mut tex = bound(2, &[]);
        tex.add_sampler(a, Some(&[Prov::Const(1), Prov::Const(2), Prov::Const(3), Prov::Const(0)]));
        tex.add_sampler(b, Some(&[Prov::User(4), Prov::Const(0), Prov::Const(0), Prov::Const(0)]));
        tex.add_sampler(c, Some(&[Prov::Const(0), Prov::Const(0), Prov::Const(0), Prov::Table(3, 0)]));
        tex.add_sampler(d, None);
        // The same S# again, and once more from memory: one entry with two source classes.
        tex.add_sampler(a, Some(&[Prov::Table(1, 0), Prov::Const(2), Prov::Const(3), Prov::Const(0)]));
        tex_pass(&mut window, (1, 1), &[tex], true);
        let row = texmix_row(&mut window);
        assert!(row.contains(" distinct_s=4 s_const=1 s_load=2 s_user=1 s_other=1 s_nonzero_unmapped=1 "), "{row}");
    }

    #[test]
    fn spot_texmix_names_the_bits_the_old_core_reads_as_mapped() {
        assert!(!sampler_unmapped(&[0x7fff, 0x00ff_ffff, 0x3fff | 0xf << 20 | 0x3 << 26, 0xc000_0000]));
        assert!(sampler_unmapped(&[0x8000, 0, 0, 0]));
        assert!(sampler_unmapped(&[0, 0x0100_0000, 0, 0]));
        assert!(sampler_unmapped(&[0, 0, 0x4000, 0]));
        assert!(sampler_unmapped(&[0, 0, 1 << 24, 0]));
        assert!(sampler_unmapped(&[0, 0, 1 << 28, 0]));
        assert!(sampler_unmapped(&[0, 0, 0, 1]));
    }
}
