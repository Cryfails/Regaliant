use std::fmt::Write as _;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::gpu::flightrec::MeasurementSlot;
use crate::patch::{GatedHandler, GatedHook, HookReplay, Patcher};
use crate::titlefix::fnv1a;

use super::super::{clip, cost::reader, statefn};

pub(super) const CAPTURE: u32 = 1;
pub(in crate::gpu::native_pass) const CULL_ON_DISABLES: &[u64] = &[
    0xab629c, 0xa23f00, 0x1d0cc32, 0x1d10b90,
    0x911ca9, 0x911daa, 0x915540, 0xa04ed0, 0x913136, 0x91509e, 0xada5fa, 0xadaaa4, 0x1d18f4a, 0x1d18be8,
    0xac33e0, 0xad8e6f,
];
pub(in crate::gpu::native_pass) const DEFAULT_OFF: &[u64] = &[
    0xab629c, 0xa23f00, 0x1d0cc32, 0x1d10b90,
    0x911ca9, 0x911daa, 0x915540, 0xa04ed0, 0x913136, 0x91509e, 0xada5fa, 0xadaaa4, 0x1d18f4a, 0x1d18be8,
    0xac33e0, 0xad8e6f, super::cull::ROOTS[0], super::cull::ROOTS[1],
];
pub(in crate::gpu::native_pass) const ORDER_ON_CULL_OFF: &[u64] = &[
    0xab629c, 0xa23f00, 0x1d0cc32, 0x1d10b90, 0xac33e0, 0xad8e6f, super::cull::ROOTS[0], super::cull::ROOTS[1],
];
pub(in crate::gpu::native_pass) const ORDER_ON_DISABLES: &[u64] = &[0xab629c, 0xa23f00, 0x1d0cc32, 0x1d10b90, 0xac33e0, 0xad8e6f];

pub(super) fn optional(rva: u64) -> bool {
    DEFAULT_OFF.contains(&rva)
}
const COUNTER: u32 = 2;
const PROOF: u32 = 4;
const ORDER: u32 = 8;
const PACKET: u32 = 16;
/// The job-group hooks of the game-order receipt: set by the arm only while the clip stamp is armed (`submit_flag`).
const SUBMIT: u32 = 32;
const ENABLES: u32 = CAPTURE | COUNTER | PROOF | ORDER | PACKET | SUBMIT;
const FLAGS: u32 = 6;
// The top gate tag belongs to the one installation in this process.
pub(super) const REGISTRATION_GENERATION: u64 = (u32::MAX >> FLAGS) as u64;
pub(in crate::gpu::native_pass) const MAX_EPOCH: u64 = REGISTRATION_GENERATION - 1;
pub(in crate::gpu::native_pass) const MAX_SITES: usize = 96;
const DISABLED_WORDS: usize = MAX_SITES.div_ceil(u64::BITS as usize);

const REGISTER_SITES: [u64; 19] = [
    0xb8edfe, 0xb8ee0d, 0xb8ef00,                    // shader bundle load and free
    0xa23ece, 0xa23ed9, 0xa237ee, 0xade6cf, 0xade6d6, // A10 allocation, publication and retire
    0x900568, 0x900788, 0x90245b,                    // target and depth preset setup
    0x902000, 0x901f87, 0x902090, 0x904ac8,         // renderer blend presets
    0xa83953, 0xa83971, 0xa86023, 0xa86044,         // material load and queued republication
];

const REGISTER_CUT_FIELDS: usize = REGISTER_SITES.len() + 5;
// Keep the two copy totals on one atomic cut. Wrapping subtraction cancels
// cumulative wrap, with room for over 16 million copies in one stretch.
const REGISTER_COPY_SHIFT: u32 = 24;
const REGISTER_COPY_MASK: u64 = (1 << REGISTER_COPY_SHIFT) - 1;
type RegisterCut = [u64; REGISTER_CUT_FIELDS];
type LoadCensus = [(u64, u64); REGISTER_SITES.len()];

#[derive(Default)]
struct RegisterSite {
    hits: AtomicU64,
    entries: AtomicU64,
}

static REGISTER_COUNTS: [RegisterSite; REGISTER_SITES.len()] = [const {
    RegisterSite { hits: AtomicU64::new(0), entries: AtomicU64::new(0) }
}; REGISTER_SITES.len()];
static REGISTER_LOAD: OnceLock<LoadCensus> = OnceLock::new();
static REGISTER_CUTS: OnceLock<[MeasurementSlot<REGISTER_CUT_FIELDS>; 2]> = OnceLock::new();
static REGISTER_ENTRIES: AtomicU64 = AtomicU64::new(0);
static REGISTER_FULL: AtomicU64 = AtomicU64::new(0);
static REGISTER_STALE: AtomicU64 = AtomicU64::new(0);
static REGISTER_REMAP: AtomicU64 = AtomicU64::new(0);
static REGISTER_COPIES: AtomicU64 = AtomicU64::new(0);

pub(super) fn registration_full() {
    REGISTER_FULL.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn registration_stale() {
    REGISTER_STALE.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn registration_remap() {
    REGISTER_REMAP.fetch_add(1, Ordering::Relaxed);
}

pub(super) fn remove_registration_entry() {
    REGISTER_ENTRIES.fetch_sub(1, Ordering::Relaxed);
}

pub(super) fn registration_reaches(epoch: u64) -> bool {
    epoch == REGISTRATION_GENERATION || (1..=MAX_EPOCH).contains(&epoch)
}

fn load_census() -> LoadCensus {
    REGISTER_COUNTS.each_ref().map(|site| (
        site.hits.load(Ordering::Relaxed),
        site.entries.load(Ordering::Relaxed),
    ))
}

pub(super) fn registration_entries() -> usize {
    REGISTER_ENTRIES.load(Ordering::Relaxed) as usize
}

pub(in crate::gpu::native_pass) fn capture_registration(epoch: u64, last: bool) {
    if let Some(cuts) = REGISTER_CUTS.get() {
        cuts[usize::from(last)].write(epoch, registration_counts());
    }
}

fn registration_counts() -> RegisterCut {
    let mut cut = [0; REGISTER_CUT_FIELDS];
    for (field, site) in cut.iter_mut().zip(&REGISTER_COUNTS) {
        *field = site.hits.load(Ordering::Relaxed);
    }
    cut[REGISTER_SITES.len()..].copy_from_slice(&[
        REGISTER_ENTRIES.load(Ordering::Relaxed),
        REGISTER_FULL.load(Ordering::Relaxed),
        REGISTER_STALE.load(Ordering::Relaxed),
        REGISTER_REMAP.load(Ordering::Relaxed),
        REGISTER_COPIES.load(Ordering::Relaxed),
    ]);
    cut
}

pub(in crate::gpu::native_pass) fn render_registration_load(out: &mut String) {
    static PRINTED: AtomicU32 = AtomicU32::new(0);
    let Some(load) = REGISTER_LOAD.get() else { return };
    if PRINTED.swap(1, Ordering::Relaxed) == 0 {
        for (site, (hits, entries)) in REGISTER_SITES.into_iter().zip(load) {
            let _ = writeln!(out, "NPASS REGISTER_LOAD site={site:#x} hits={hits} entries={entries}");
        }
    }
}

fn copy_delta(first: u64, last: u64) -> (u64, u64) {
    let diff = last.wrapping_sub(first);
    (diff & REGISTER_COPY_MASK, diff >> REGISTER_COPY_SHIFT)
}

pub(in crate::gpu::native_pass) fn render_registration(
    out: &mut String, label: &str, epoch: u64, flips: usize,
) {
    let Some(slots) = REGISTER_CUTS.get() else { return };
    let cuts = slots[0].read(epoch).zip(slots[1].read(epoch));
    let delta = |i: usize| cuts.as_ref().and_then(|(first, last)| last[i].checked_sub(first[i]));
    let count = |n: Option<u64>| n.map_or_else(|| "unavailable".into(), |n| n.to_string());
    for (i, site) in REGISTER_SITES.into_iter().enumerate() {
        let hits = delta(i);
        let hits_per_flip = hits.map_or_else(|| "unavailable".into(), |hits| format!("{:.3}", hits as f64 / flips as f64));
        let hits = count(hits);
        let _ = writeln!(out, "NPASS REGISTER label={label} site={site:#x} hits={hits} hits_per_flip={hits_per_flip}");
    }
    let sites = REGISTER_SITES.len();
    let entries = count(cuts.map(|(_, last)| last[sites]));
    let capacity = super::shader::REGISTRATION_CAPACITY + super::indirect::REGISTRATION_CAPACITY
        + super::pass::REGISTRATION_CAPACITY + super::raster_depth::REGISTRATION_CAPACITY
        + super::blend::REGISTRATION_CAPACITY;
    let full = count(delta(sites + 1));
    let stale_refused = count(delta(sites + 2));
    let remap_refused = count(delta(sites + 3));
    let copied = cuts.map(|(first, last)| copy_delta(first[sites + 4], last[sites + 4]));
    let copies = count(copied.map(|(copies, _)| copies));
    let copied_bytes = count(copied.map(|(_, bytes)| bytes));
    let _ = writeln!(out, "NPASS REGISTER_TOTAL label={label} sites={sites} entries={entries} capacity={capacity} full={full} stale_refused={stale_refused} remap_refused={remap_refused} copies={copies} copied_bytes={copied_bytes}");
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Abi {
    pub(super) xmm: u8,
    pub(super) prologue_stack_bytes: u16,
}

pub(super) struct HookArgs<'a> {
    regs: &'a [u64; 16],
    vectors: *const [u8; 16],
    abi: Abi,
    pub(super) epoch: u64,
    pub(super) site: u64,
    registration: Option<usize>,
}

impl HookArgs<'_> {
    pub(super) fn registration_copy(&self, bytes: usize) {
        if self.registration.is_some() {
            REGISTER_COPIES.fetch_add(((bytes as u64) << REGISTER_COPY_SHIFT) | 1, Ordering::Relaxed);
        }
    }

    pub(super) fn registered(&self, entries: u64, added: bool) {
        let Some(index) = self.registration else { return };
        REGISTER_COUNTS[index].entries.fetch_add(entries, Ordering::Relaxed);
        if added {
            REGISTER_ENTRIES.fetch_add(entries, Ordering::Relaxed);
        }
    }
}

impl HookArgs<'_> {
    pub(super) fn gpr(&self, index: usize) -> u64 {
        self.regs[index]
    }

    pub(super) fn entry_rsp(&self) -> Option<u64> {
        // The saved stack register follows the red zone, gate word and
        // eleven pushes. The declaration supplies any title prologue pushes.
        self.regs[4].checked_add(0x88 + 11 * 8 + u64::from(self.abi.prologue_stack_bytes))
    }

    pub(super) fn xmm(&self, index: usize) -> Option<[u8; 16]> {
        if index >= 8 || self.abi.xmm & (1 << index) == 0 || self.vectors.is_null() {
            return None;
        }
        // The trampoline copied this lane into its frame for this callback.
        Some(unsafe { self.vectors.add(index).read_unaligned() })
    }
}

#[derive(Clone, Copy)]
pub(super) enum Handler {
    Packet,
    Spot,
    Order(fn(&HookArgs<'_>) -> Result<bool, super::state::Loss>),
    /// The job-group hooks of the game-order receipt (`submit_sites`): reached only with the stamp armed.
    Submit(fn(&HookArgs<'_>)),
    Proof(usize),
    Lifetime(fn(&HookArgs<'_>) -> Result<(), super::state::Failure>),
    Group { index: usize, call: fn(usize, &HookArgs<'_>) -> Result<(), super::types::CaptureFailure> },
}


#[derive(Clone, Copy)]
pub(super) struct Fingerprint {
    pub(super) rva: u64,
    pub(super) len: usize,
    pub(super) hash: u64,
}

#[derive(Clone, Copy)]
pub(super) struct Site {
    pub(super) code: Fingerprint,
    pub(super) abi: Abi,
    pub(super) handler: Handler,
    pub(super) optional: bool,
}

impl Handler {
    fn regular(self) -> bool { !matches!(self, Self::Proof(_) | Self::Packet | Self::Spot | Self::Submit(_)) }
}

pub(super) struct Sites {
    pub(super) name: &'static str,
    pub(super) hooks: Vec<Site>,
    pub(super) callers: &'static [Fingerprint],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct Refusal {
    pub(in crate::gpu::native_pass) group: &'static str,
    pub(in crate::gpu::native_pass) rva: u64,
    pub(in crate::gpu::native_pass) reason: String,
    pub(in crate::gpu::native_pass) optional: bool,
}

struct Physical {
    code: Fingerprint,
    abi: Abi,
    gate: AtomicU32,
    counter: Option<u32>,
    optional: bool,
    subscribers: Vec<(&'static str, Handler)>,
    registration: Option<usize>,
}

impl Physical {
    fn regular(&self) -> bool { self.subscribers.iter().any(|(_, handler)| handler.regular()) }
}

pub(in crate::gpu::native_pass) struct Registry {
    physical: Vec<Box<Physical>>,
    pub(in crate::gpu::native_pass) refused: Vec<Refusal>,
    pub(in crate::gpu::native_pass) instance: Result<(), (u64, String)>,
    pub(in crate::gpu::native_pass) clip_image: Option<bool>,
    clip_hooks_requested: bool,
    clip_stamp_image: bool,
}

static REGISTRY: OnceLock<Registry> = OnceLock::new();
static EPOCH: AtomicU64 = AtomicU64::new(0);
static DISABLED: [AtomicU64; DISABLED_WORDS] = [const { AtomicU64::new(0) }; DISABLED_WORDS];

pub(in crate::gpu::native_pass) fn registry() -> Option<&'static Registry> {
    REGISTRY.get()
}

impl Registry {
    pub(in crate::gpu::native_pass) fn clip_hook_image(&self) -> Option<bool> {
        self.clip_hooks_requested.then(|| self.group_installed(clip::GROUP))
    }

    pub(in crate::gpu::native_pass) fn clip_stamp_image(&self) -> bool {
        self.clip_stamp_image && self.clip_hook_image() == Some(true)
    }

    pub(in crate::gpu::native_pass) fn viewport_image(&self) -> bool {
        self.clip_image.is_some() && self.group_installed(super::viewport_bind::GROUP)
    }

    pub(in crate::gpu::native_pass) fn sites(&self) -> impl Iterator<Item = (usize, u64, bool, bool)> + '_ {
        self.physical.iter().enumerate().filter(|(_, site)| site.registration.is_none() && (site.regular() || site.counter.is_some()))
            .map(|(i, site)| (i, site.code.rva, site.regular(), site.optional))
    }

    /// Install census only. Packet subscribers do not enter the reader timing set.
    pub(in crate::gpu::native_pass) fn packet_installs(&self) -> impl Iterator<Item = (&'static str, u64)> + '_ {
        self.physical.iter().flat_map(|site| {
            site.subscribers.iter().filter_map(move |&(group, handler)| {
                matches!(handler, Handler::Packet).then_some((group, site.code.rva))
            })
        })
    }

    pub(super) fn group_installed(&self, group: &str) -> bool {
        !self.refused.iter().any(|failed| failed.group == group && !failed.optional)
    }

    pub(in crate::gpu::native_pass) fn subscribers(&self, index: usize) -> impl Iterator<Item = &'static str> + '_ {
        self.physical[index].subscribers.iter().filter(|(_, handler)| handler.regular()).map(|(group, _)| *group)
    }

    pub(in crate::gpu::native_pass) fn optional_owner(&self, rva: u64) -> Option<&'static str> {
        self.physical.iter().find(|site| site.optional && site.code.rva == rva)?
            .subscribers.iter().find(|(_, handler)| handler.regular()).map(|(group, _)| *group)
    }

    pub(super) fn optional_enabled(&self, rva: u64) -> bool {
        self.physical.iter().enumerate().any(|(index, site)| {
            site.optional && site.regular() && site.code.rva == rva
                && DISABLED[index / 64].load(Ordering::Relaxed) & (1 << (index % 64)) == 0
        })
    }

    pub(super) fn group_enabled(&self, group: &str) -> bool {
        for (i, word) in DISABLED.iter().enumerate() {
            let mut disabled = word.load(Ordering::Relaxed);
            while disabled != 0 {
                let site = &self.physical[i * 64 + disabled.trailing_zeros() as usize];
                if !site.optional && site.subscribers.iter().any(|(name, _)| *name == group) {
                    return false;
                }
                disabled &= disabled - 1;
            }
        }
        true
    }
}

pub(crate) struct Plan {
    admitted: Vec<Sites>,
    refused: Vec<Refusal>,
    clip_image: Option<bool>,
    clip_hooks_requested: bool,
    clip_stamp_image: bool,
}

fn clip_sites() -> Sites {
    const NO_VECTORS: Abi = Abi { xmm: 0, prologue_stack_bytes: 0 };
    const fn site(rva: u64, len: usize, hash: u64, abi: Abi, handler: Handler) -> Site {
        Site { code: Fingerprint { rva, len, hash }, abi, handler, optional: false }
    }
    Sites {
        name: clip::GROUP,
        hooks: vec![
            site(clip::RESET, 5, 0x34b1f724ae0dc352, NO_VECTORS, Handler::Packet),
            site(clip::OPEN, 5, 0x34b1f724ae0dc352, NO_VECTORS, Handler::Packet),
            site(clip::CLOSE, 5, 0x34b1f724ae0dc352, NO_VECTORS, Handler::Packet),
        ],
        callers: &[],
    }
}

fn plan_clip(plan: &mut Plan, image: &[u8], reserved: &[(u64, usize)]) {
    if !plan.clip_hooks_requested { return; }
    plan.clip_stamp_image = clip::stamp::image_matches(image);
    let group = clip_sites();
    let result = if clip::original_matches(image) && clip::image_matches(image) {
        validate(image, reserved, &group)
    } else {
        Err(Refusal { group: group.name, rva: clip::RESET,
            reason: clip::IMAGE_MISMATCH.into(), optional: false })
    };
    match result {
        Ok(()) => plan.admitted.push(group),
        Err(failed) => plan.refused.push(failed),
    }
}

fn matches(image: &[u8], code: Fingerprint) -> bool {
    let Ok(rva) = usize::try_from(code.rva) else { return false };
    rva.checked_add(code.len).and_then(|end| image.get(rva..end)).map(fnv1a) == Some(code.hash)
}

fn overlaps(a: Fingerprint, b: (u64, usize)) -> bool {
    a.rva < b.0.saturating_add(b.1 as u64) && b.0 < a.rva.saturating_add(a.len as u64)
}

fn validate(
    image: &[u8], reserved: &[(u64, usize)], group: &Sites,
) -> Result<(), Refusal> {
    let fail = |rva, reason: &str| Refusal {
        group: group.name, rva, reason: reason.into(), optional: group.hooks.iter().any(|s| s.optional),
    };
    for &caller in group.callers {
        if !matches(image, caller) {
            return Err(fail(caller.rva, "caller fingerprint mismatch"));
        }
    }
    for (i, site) in group.hooks.iter().enumerate() {
        let code = site.code;
        if !matches(image, code) {
            return Err(fail(code.rva, "site fingerprint mismatch"));
        }
        if reserved.iter().any(|&span| overlaps(code, span)) {
            return Err(fail(code.rva, "overlap with existing title hook"));
        }
        for prior in &group.hooks[..i] {
            if !overlaps(code, (prior.code.rva, prior.code.len)) {
                continue;
            }
            if let Some(reason) = conflict(site, prior.code, prior.abi) {
                return Err(fail(code.rva, reason));
            }
            return Err(fail(code.rva, "duplicate site in group"));
        }
    }
    Ok(())
}

fn conflict(site: &Site, code: Fingerprint, abi: Abi) -> Option<&'static str> {
    if site.code.rva != code.rva || site.code.len != code.len {
        Some("partially overlapping hook spans")
    } else if site.code.hash != code.hash || site.abi != abi {
        Some("incompatible shared hook ABI or fingerprint")
    } else {
        None
    }
}

const SPOT_GROUP: &str = "packet_spot_capture";

const fn spot_fingerprint(rva: u64, len: usize, hash: u64) -> Fingerprint {
    Fingerprint { rva, len, hash }
}

const SPOT_HOOKS: &[Fingerprint] = &[
    spot_fingerprint(0x9133f0, 6, 0x82d75a35aabe38aa),
    spot_fingerprint(0x912668, 7, 0x9358cd287c802e63),
    spot_fingerprint(0x912604, 5, 0xbb287a66cce6b561),
    spot_fingerprint(0x912558, 5, 0x4fc4a695ea2aa8fc),
    spot_fingerprint(0x91281a, 5, 0xefbf529e4060658d),
    spot_fingerprint(0x912839, 8, 0x66c3fd7c6b94ea61),
    spot_fingerprint(0x911f72, 8, 0xe3f9847c35d49b03),
    spot_fingerprint(0x911f07, 7, 0x2376d60821841b42),
    spot_fingerprint(0x1d18444, 7, 0xe655672d0f24567f),
    spot_fingerprint(0x91342e, 6, 0x5633e2cd0c7fc8c8),
    spot_fingerprint(0x91350f, 5, 0x899c547791adb7ba),
    spot_fingerprint(0x1d25449, 7, 0x7517ce820a45e73e),
    spot_fingerprint(0x91351c, 5, 0xb4ec08126b39052a),
    spot_fingerprint(0x913a8a, 11, 0xe9effb4da1908df8),
    spot_fingerprint(0xa12ef9, 5, 0x9d73012dc443ceb4),
    spot_fingerprint(0x1d20cd8, 7, 0xd82dd55227e2f02e),
    spot_fingerprint(0x1d2132e, 7, 0x2ecca05bdc5456c8),
    spot_fingerprint(0x1d21381, 7, 0x2ecca05bdc5456c8),
    spot_fingerprint(0x1d27ddf, 9, 0x2585165595c98e84),
    spot_fingerprint(0x1d2378e, 10, 0x90790ac2a94328ee),
    spot_fingerprint(0xa12fd4, 12, 0xb5e4586b72d4a6ac),
    spot_fingerprint(0xa130c1, 7, 0x07dbc91d6f41c331),
    spot_fingerprint(0x1d20f2e, 5, 0x0f9f9de7a9c3430a),
    spot_fingerprint(0x1d2103e, 5, 0xf1dc3781fa21f6a1),
    spot_fingerprint(0x1d212e4, 5, 0x444673f99c7e4311),
    spot_fingerprint(0x1d21329, 5, 0xee7ac138061a196d),
    spot_fingerprint(0x1d2137c, 5, 0x26661a30e51a3b1c),
    spot_fingerprint(0x1d27dda, 5, 0xeaeed2be930cba30),
    spot_fingerprint(0x1d23789, 5, 0x4ef68219996a09d9),
    spot_fingerprint(0xa12efe, 5, 0xac5cab06a3fed4a8),
    spot_fingerprint(0xa12f27, 5, 0x773fe5a5cc814dbc),
    spot_fingerprint(0xa12f55, 5, 0xbe83dc235492754f),
    spot_fingerprint(0xa12f83, 5, 0x353bb417068b6359),
    spot_fingerprint(0xa12ffc, 5, 0xb26f6dfa1627c6dc),
    spot_fingerprint(0xa13025, 5, 0x921157bfdf73aa96),
    spot_fingerprint(0xa1303c, 5, 0x268f6cef91a4386f),
    spot_fingerprint(0xa1305e, 5, 0xfd3f48368e5fe515),
    spot_fingerprint(0xa1307f, 5, 0xcef57cc6a84aff38),
    spot_fingerprint(0xa1309c, 5, 0xe324325479c78857),
    spot_fingerprint(0xa130bc, 5, 0xb6c5f57393ee93f7),
    spot_fingerprint(0xa13008, 10, 0x314ebb4c15d448cc),
    spot_fingerprint(0xa13063, 10, 0xb18eaae80b4f7200),
    spot_fingerprint(0xa13084, 10, 0x314ebb4c15d448cc),
    spot_fingerprint(0xa130a1, 10, 0xb18eaae80b4f7200),
];

const SPOT_CHECKS: &[Fingerprint] = &[
    spot_fingerprint(0x912080, 6, 0x82d75a35aabe38aa),
    spot_fingerprint(0xa12ed1, 5, 0xe241791f4736eeb8),
    spot_fingerprint(0xa12ef4, 5, 0xf946551c0ac87f51),
    spot_fingerprint(0x1d182f0, 358, 0xa68698ac58338a27),
    spot_fingerprint(0x91251f, 39, 0x59f60ec156db9a09),
    spot_fingerprint(0x9126ff, 26, 0x42085d15902b9f09),
    spot_fingerprint(0x911ea1, 85, 0x2b746936bae3e8f4),
    spot_fingerprint(0x913427, 30, 0x072df8773bfeaf34),
    spot_fingerprint(0x1d253cd, 124, 0x59b09c181c665ed9),
    spot_fingerprint(0x1d0a900, 13, 0xd09848802fc44da9),
    spot_fingerprint(0x1d1f480, 284, 0xa7dbb55ff0df8752),
    spot_fingerprint(0x912481, 5, 0x2860bf113e1a67c0),
    spot_fingerprint(0x91259e, 5, 0x6d9b0bc0284aa3de),
    spot_fingerprint(0x912650, 5, 0x2bd4e08c633fb01b),
    spot_fingerprint(0x912822, 5, 0x89985d098fe8b5d3),
    spot_fingerprint(0x1d21a5b, 5, 0x8d543461db1121e5),
    spot_fingerprint(0x1d226d1, 5, 0x677ca0669017a14f),
    spot_fingerprint(0x911f37, 5, 0xd196d44b27dbe511),
    spot_fingerprint(0xa12e48, 14, 0xa6fcb32053e12223),
    spot_fingerprint(0x912541, 9, 0xe62c808b9817c4a7),
    spot_fingerprint(0xa12f91, 0x68, 0xeddf40330053726d),
    spot_fingerprint(0xa13041, 0x22, 0x4e4e30f46d2e2a01),
    spot_fingerprint(0x9133f0, 0x6b9, 0xdb245616ddadb99b),
    spot_fingerprint(0x1d25310, 0xd00, 0x457f7493076c90b6),
    spot_fingerprint(0x1d26010, 0x470, 0xff48dd25a187422c),
    spot_fingerprint(0x1d26480, 0x81, 0x0c13385a50727c4a),
    spot_fingerprint(0x1d20be0, 0x7cb, 0x5d5a19bdf27ab6af),
    spot_fingerprint(0x1d27800, 0x6a4, 0x618ba5c823ca89f1),
];

fn spot_sites() -> Sites {
    let hooks = SPOT_HOOKS.iter().map(|&code| {
        let xmm = match code.rva {
            0x9133f0 => 0b111,
            0xa12f27 | 0xa12f55 | 0xa12f83 => 0b11,
            _ => 0,
        };
        Site { code, abi: Abi { xmm, prologue_stack_bytes: 0 }, handler: Handler::Spot, optional: false }
    }).collect();
    Sites { name: SPOT_GROUP, hooks, callers: SPOT_CHECKS }
}

pub(crate) fn plan_sites(image: &[u8], reserved: &[(u64, usize)]) -> Plan {
    let lane_7b = std::env::var("DS_NPASS_7B").as_deref() == Ok("1");
    let mut plan = Plan { admitted: Vec::new(), refused: Vec::new(),
        clip_image: lane_7b.then(|| clip::image_matches(image)),
        clip_hooks_requested: std::env::var("DS_NPASS_CLIP_HOOKS").as_deref() == Ok("1"), clip_stamp_image: false };
    let mut optional = Vec::new();
    for mut group in super::site_groups() {
        let name = group.name;
        if name == super::proof::GROUP {
            optional.push(group);
            continue;
        }
        let (optionals, required): (Vec<_>, Vec<_>) = group.hooks.into_iter().partition(|site| site.optional);
        group.hooks = required;
        optional.extend(optionals.into_iter().map(|site| Sites {
            name, callers: super::optional_callers(site.code.rva), hooks: vec![site],
        }));
        match validate(image, reserved, &group) {
            Ok(()) => plan.admitted.push(group),
            Err(failed) => plan.refused.push(failed),
        }
    }
    // Optional diversions cannot block any required installation.
    for group in optional {
        let rva = group.hooks[0].code.rva;
        match validate(image, reserved, &group) {
            Ok(()) => plan.admitted.push(group),
            Err(mut failed) => {
                if failed.rva != rva {
                    failed.reason = format!("{} at {:#x}", failed.reason, failed.rva);
                    failed.rva = rva;
                }
                plan.refused.push(failed);
            }
        }
    }
    if lane_7b {
        use super::viewport_bind;
        let group = viewport_bind::sites();
        if !viewport_bind::image_matches(image) {
            plan.refused.push(Refusal { group: group.name, rva: viewport_bind::BOUND,
                reason: viewport_bind::IMAGE_MISMATCH.into(), optional: false });
        } else {
            match validate(image, reserved, &group) {
                Ok(()) => plan.admitted.push(group),
                Err(failed) => plan.refused.push(failed),
            }
        }
    }
    plan_clip(&mut plan, image, reserved);
    if plan.clip_hooks_requested {
        // The stamp needs the clip hooks; the job-group hooks are its own group, so a mismatch refuses only them.
        let group = super::submit_sites::sites();
        match validate(image, reserved, &group) {
            Ok(()) => plan.admitted.push(group),
            Err(failed) => plan.refused.push(failed),
        }
    }
    if super::super::requested_at_boot() {
        let group = spot_sites();
        match validate(image, reserved, &group) {
            Ok(()) => plan.admitted.push(group),
            Err(failed) => plan.refused.push(failed),
        }
    }
    plan
}

fn replay(rva: u64) -> HookReplay {
    match rva {
        0xad8e6f | 0xade6d6 | 0x1d18f4a => HookReplay::TailCall { prefix: 0 },
        0x913136 | 0x91509e | 0xada5fa | 0xadaaa4 => HookReplay::TailCall { prefix: 3 },
        0xa0e45a | 0xa2b6cd | 0xa12fd4 => HookReplay::WholeSpan,
        0xa08ef0 => HookReplay::TailCall { prefix: 0 },
        0xa188b8 => HookReplay::TailCall { prefix: 4 },
        0x1d20f2e | 0x1d2103e | 0x1d212e4 | 0x1d21329 | 0x1d2137c | 0x1d27dda | 0x1d23789
        | 0xa12efe | 0xa12f27 | 0xa12f55 | 0xa12f83 | 0xa12ffc | 0xa13025
        | 0xa1303c | 0xa1305e | 0xa1307f | 0xa1309c | 0xa130bc | 0x91350f => HookReplay::TailCall { prefix: 0 },
        _ => HookReplay::Plain,
    }
}

fn hook(physical: &Physical, index: usize, timed: bool) -> GatedHook {
    let whole = super::super::requested_at_boot() && (physical.code.rva == 0x912080
        || SPOT_HOOKS.iter().any(|code| code.rva == physical.code.rva));
    let call = if super::super::spotcap::requested() && spot_setup_site(physical.code.rva) {
        if whole { dispatch_spot::<true> } else { dispatch_spot::<false> }
    } else if whole {
        dispatch::<true>
    } else {
        dispatch::<false>
    };
    GatedHook {
        rva: physical.code.rva,
        len: physical.code.len,
        handler: GatedHandler::Arguments { call, xmm: physical.abi.xmm, xmm_gate: CAPTURE | ORDER | PACKET, timing_mask: CAPTURE | ORDER },
        arg: index as u32,
        gate: Some((physical.gate.as_ptr() as u64, ENABLES)),
        timing: (timed && physical.registration.is_none()).then(|| reader::diversion_addresses(index)),
    }
}

fn add_group(
    p: &mut Patcher<'_>, ranges: &[(u64, u64)], registry: &mut Registry, group: Sites,
) -> Result<(), Refusal> {
    let mut additions = Vec::new();
    let mut subscriptions = Vec::new();
    let start = registry.physical.len();
    let fail = |rva, reason| Refusal {
        group: group.name, rva, reason, optional: group.hooks.iter().any(|s| s.optional),
    };
    for site in &group.hooks {
        let code = site.code;
        let existing = registry.physical.iter().position(|prior|
            overlaps(code, (prior.code.rva, prior.code.len)));
        let index = if let Some(index) = existing {
            let prior = &registry.physical[index];
            if site.handler.regular() && prior.optional != site.optional {
                return Err(fail(code.rva, "incompatible shared hook enable".into()));
            }
            if let Some(reason) = conflict(site, prior.code, prior.abi) {
                return Err(fail(code.rva, reason.into()));
            }
            index
        } else {
            let index = start + additions.len();
            if site.handler.regular() && index >= MAX_SITES {
                return Err(fail(code.rva, "physical site capacity exhausted".into()));
            }
            additions.push(Box::new(Physical {
                code, abi: site.abi, gate: AtomicU32::new(0), counter: None, optional: site.optional, subscribers: Vec::new(),
                registration: REGISTER_SITES.iter().position(|&rva| rva == code.rva),
            }));
            index
        };
        subscriptions.push((index, site.handler));
    }
    let timed = !matches!(group.name, super::proof::GROUP | super::viewport_bind::GROUP | clip::GROUP | SPOT_GROUP | super::submit_sites::GROUP);
    let hooks: Vec<_> = additions.iter().enumerate().map(|(i, site)| hook(site, start + i, timed)).collect();
    let result = if group.name == clip::GROUP {
        install_clip(p, ranges, &hooks)
    } else {
        p.hook_group_with_replay(ranges, &hooks, replay)
    };
    result.map_err(|(rva, reason)| fail(rva, reason))?;
    registry.physical.extend(additions);
    for (index, handler) in subscriptions {
        registry.physical[index].subscribers.push((group.name, handler));
    }
    Ok(())
}

fn install_clip(p: &mut Patcher<'_>, ranges: &[(u64, u64)], hooks: &[GatedHook]) -> Result<(), (u64, String)> {
    let targets = install_clip_targets(p, ranges, hooks)?;
    clip::verify_readback(p.image, p.base, targets).map_err(|rva| (rva, clip::IMAGE_MISMATCH.into()))
}

fn install_clip_targets(
    p: &mut Patcher<'_>, ranges: &[(u64, u64)], hooks: &[GatedHook],
) -> Result<[u64; clip::SITES.len()], (u64, String)> {
    // These ranges may have changed between planning and hook installation.
    let expected = clip::SITES.into_iter().map(|site| (site, clip::ORIGINAL.len()));
    if !hooks.iter().map(|hook| (hook.rva, hook.len)).eq(expected)
        || !clip::original_matches(p.image_view()) || !clip::image_matches(p.image_view())
    {
        return Err((clip::RESET, clip::IMAGE_MISMATCH.into()));
    }
    let mut targets = [0; clip::SITES.len()];
    if let Err(failed) = p.hook_group_with_targets(ranges, hooks, &mut targets) {
        clip::restore_originals(p.image);
        return Err(failed);
    }
    Ok(targets)
}

pub(crate) fn install_sites(
    p: &mut Patcher<'_>, ranges: &[(u64, u64)], plan: Plan, counters: bool,
    instance: Result<(), (u64, String)>,
) {
    let mut registry = Registry { physical: Vec::new(), refused: plan.refused, instance,
        clip_image: plan.clip_image, clip_hooks_requested: plan.clip_hooks_requested, clip_stamp_image: plan.clip_stamp_image };
    if counters {
        let physical: Vec<_> = statefn::OFFSETS.iter().enumerate().map(|(index, &rva)| {
            let code = Fingerprint { rva, len: 6, hash: 0x82d75a35aabe38aa };
            let abi = plan.admitted.iter().flat_map(|group| &group.hooks)
                .find(|site| site.code.rva == rva && site.code.len == 6 && site.code.hash == code.hash)
                .map_or(Abi::default(), |site| site.abi);
            Box::new(Physical { code, abi, gate: AtomicU32::new(0), counter: Some(index as u32), optional: false, subscribers: Vec::new(), registration: None })
        }).collect();
        let hooks: Vec<_> = physical.iter().enumerate().map(|(i, site)| hook(site, i, true)).collect();
        if p.hook_group(ranges, &hooks).is_ok() {
            registry.physical = physical;
            statefn::installed();
        }
    }
    for group in plan.admitted {
        let spot = group.name == SPOT_GROUP;
        match add_group(p, ranges, &mut registry, group) {
            Ok(()) if spot => super::super::packet::spot::install(),
            Ok(()) => {}
            Err(failed) => registry.refused.push(failed),
        }
    }
    super::install_reservation();
    super::super::order::install();
    super::proof::prepare();
    super::install_groups();
    super::super::witness::install_shader_origins();
    REGISTER_CUTS.get_or_init(|| std::array::from_fn(|_| MeasurementSlot::new()));
    if REGISTRY.set(registry).is_ok() {
        for site in &REGISTRY.get().unwrap().physical {
            if site.registration.is_some() {
                site.gate.store((REGISTRATION_GENERATION as u32) << FLAGS | CAPTURE, Ordering::Release);
            }
        }
    }
}

pub(super) fn epoch_relaxed() -> u64 {
    EPOCH.load(Ordering::Relaxed)
}

pub(super) fn epoch() -> u64 {
    EPOCH.load(Ordering::Acquire)
}

pub(in crate::gpu::native_pass) fn arm(epoch: u64, capture: bool, counters: bool, disabled: &[u64]) {
    let Some(registry) = registry() else { return };
    REGISTER_LOAD.get_or_init(load_census);
    let proof = super::proof::active() == epoch;
    let order = super::super::order::epoch() == epoch;
    let submit = submit_flag(clip::stamp::armed_epoch(), epoch);
    let spotcap = super::super::spotcap::requested();
    if capture { super::indirect::arm_counts(epoch); }
    super::streams::arm(if capture { epoch } else { 0 });
    let spot = super::super::requested_at_boot() && super::super::packet::spot::enabled(epoch);
    // The Spot capture reads the title's draw call through the E1 guard hook, on its own gate bit.
    super::super::draw_sites::spot_gate(epoch, spot);
    let mut disabled_mask = [0; DISABLED_WORDS];
    for (index, site) in registry.physical.iter().enumerate() {
        let read = site.registration.is_some() || capture && site.regular()
            && (!disabled.contains(&site.code.rva) || super::streams::wants(site.code.rva));
        let prove = proof && site.subscribers.iter().any(|(_, handler)| matches!(handler, Handler::Proof(_)));
        let count = counters && site.counter.is_some();
        let record = order && site.subscribers.iter().any(|(_, h)| matches!(h, Handler::Order(_)));
        let packet = super::super::packet::setup_wanted(site.code.rva, epoch)
            || spot && site.subscribers.iter().any(|(_, h)| matches!(h, Handler::Spot))
            || spotcap && spot_setup_site(site.code.rva);
        let job = submit && site.subscribers.iter().any(|(_, h)| matches!(h, Handler::Submit(_)));
        let flags = u32::from(packet) * PACKET | u32::from(read) * CAPTURE | u32::from(count) * COUNTER
            | u32::from(prove) * PROOF | u32::from(record) * ORDER | u32::from(job) * SUBMIT;
        if !read && capture && site.regular() {
            disabled_mask[index / 64] |= 1u64 << (index % 64);
        }
        let gate = if site.registration.is_some() && flags == CAPTURE {
            registration_gate()
        } else if flags != 0 {
            (epoch as u32) << FLAGS | flags
        } else {
            0
        };
        site.gate.store(gate, Ordering::Release);
    }
    for (word, mask) in DISABLED.iter().zip(disabled_mask) {
        word.store(mask, Ordering::Relaxed);
    }
    // A target stamped with this epoch must have its retire gate active.
    EPOCH.store(if capture { epoch } else { 0 }, Ordering::Release);
}

/// The job-group hooks run only while the clip stamp is armed for this arm's epoch.
fn submit_flag(stamp_epoch: u64, epoch: u64) -> bool {
    epoch != 0 && stamp_epoch == epoch
}

/// `dispatch`'s check before a job-group handler: the flag, the gate's tag and the stamp's epoch, read again.
fn submit_enabled(gate: u32, stamp_epoch: u64) -> bool {
    gate & SUBMIT != 0 && stamp_epoch != 0 && stamp_epoch == u64::from(gate >> FLAGS)
}

fn registration_gate() -> u32 {
    (REGISTRATION_GENERATION as u32) << FLAGS | CAPTURE
}

pub(in crate::gpu::native_pass) fn end(epoch: u64) {
    super::proof::end(epoch);
    super::super::draw_sites::spot_off(epoch);
    let _ = EPOCH.compare_exchange(epoch, 0, Ordering::AcqRel, Ordering::Relaxed);
    if let Some(registry) = registry() {
        let tag = (epoch as u32) << FLAGS;
        for site in &registry.physical {
            let idle = if site.registration.is_some() { registration_gate() } else { 0 };
            let _ = site.gate.fetch_update(Ordering::Release, Ordering::Relaxed, |word|
                (word & !ENABLES == tag && word != 0).then_some(idle));
        }
    }
}

pub(in crate::gpu::native_pass) fn stop() {
    super::cull::stop();
    super::proof::stop();
    super::super::draw_sites::spot_stop();
    EPOCH.store(0, Ordering::Release);
    if let Some(registry) = registry() {
        for site in &registry.physical {
            let idle = if site.registration.is_some() { registration_gate() } else { 0 };
            site.gate.store(idle, Ordering::Release);
        }
    }
}

fn spot_setup_site(rva: u64) -> bool { matches!(rva, 0x912080 | 0x9133f0) }

pub(in crate::gpu::native_pass) fn spot_setup_ready() -> bool {
    registry().is_some_and(|r| [0x912080, 0x9133f0].into_iter().all(|rva|
        r.physical.iter().any(|site| site.code.rva == rva)))
}

extern "sysv64" fn dispatch_spot<const SPOT: bool>(regs: *const u64, index: u32, gate: u32, vectors: *const [u8; 16]) -> *const u64 {
    if gate & PACKET != 0 && let Some(site) = registry().and_then(|r| r.physical.get(index as usize)) {
        let epoch = u64::from(gate >> FLAGS);
        let regs = unsafe { &*regs.cast::<[u64; 16]>() };
        let args = HookArgs { regs, vectors, abi: site.abi, epoch, site: site.code.rva, registration: None };
        let encoder = args.gpr(7);
        let depth = (site.code.rva == 0x9133f0).then(|| super::view_clear::spot_depth_bound(encoder)).flatten();
        super::super::packet::spot_setup(site.code.rva, encoder, args.entry_rsp(), epoch, depth);
    }
    dispatch::<SPOT>(regs, index, gate, vectors)
}

extern "sysv64" fn dispatch<const SPOT: bool>(regs: *const u64, index: u32, gate: u32, vectors: *const [u8; 16]) -> *const u64 {
    let Some(site) = registry().and_then(|r| r.physical.get(index as usize)) else { return std::ptr::null() };
    let tag = u64::from(gate >> FLAGS);
    let mut abi = site.abi;
    if matches!(replay(site.code.rva), HookReplay::TailCall { .. }) {
        abi.prologue_stack_bytes += 8;
    }
    if gate & PROOF != 0 && super::proof::active() == tag {
        // The proof subscriber may run with all regular readers disabled.
        let regs = unsafe { &*regs.cast::<[u64; 16]>() };
        let args = HookArgs { regs, vectors, abi, epoch: tag, site: site.code.rva, registration: None };
        for (_, handler) in &site.subscribers {
            if let Handler::Proof(index) = *handler { super::proof::capture(index, &args); }
        }
    }
    if gate & SUBMIT != 0 && submit_enabled(gate, clip::stamp::armed_epoch()) {
        let regs = unsafe { &*regs.cast::<[u64; 16]>() };
        let args = HookArgs { regs, vectors, abi, epoch: tag, site: site.code.rva, registration: None };
        clip::stamp::submit_scope(|| {
            for (_, handler) in &site.subscribers {
                if let Handler::Submit(call) = *handler { call(&args); }
            }
        });
    }
    if gate & PACKET != 0 {
        use super::viewport_bind;
        use super::super::packet;
        let regs = unsafe { &*regs.cast::<[u64; 16]>() };
        let args = HookArgs { regs, vectors, abi, epoch: tag, site: site.code.rva, registration: None };
        match site.code.rva {
            rva if SPOT && rva != 0x912080 => {
                let clear = (rva == 0x9133f0).then(|| super::view_clear::spot_request(&args)).flatten();
                let bias = if matches!(rva, 0xa12f27 | 0xa12f55 | 0xa12f83) {
                    args.xmm(0).zip(args.xmm(1)).map(|(a, b)| {
                        [u32::from_le_bytes(a[..4].try_into().unwrap()), u32::from_le_bytes(b[..4].try_into().unwrap())]
                    })
                } else { None };
                packet::spot::hook(tag, rva, regs, args.entry_rsp(), clear, bias);
            }
            clip::RESET | clip::OPEN | clip::CLOSE => {
                packet::capture_clip(site.code.rva, args.gpr(14), tag);
                clip::stamp::hook(tag, site.code.rva, args.gpr(14));
            }
            viewport_bind::EMIT => packet::capture_viewport_emit(args.gpr(3), args.gpr(5), tag),
            viewport_bind::BOUND => packet::capture_viewport_bound(args.gpr(14), tag),
            _ => {
                let bias = args.xmm(0).zip(args.xmm(1)).map(|(a, b)| {
                    [u32::from_le_bytes(a[..4].try_into().unwrap()), u32::from_le_bytes(b[..4].try_into().unwrap())]
                });
                let setup = if SPOT { packet::capture_spot_setup } else { packet::capture_setup };
                setup(site.code.rva, args.gpr(7), args.gpr(6), args.gpr(2), args.entry_rsp(), bias, tag);
            }
        }
    }
    let reader_tag = if site.registration.is_some() { REGISTRATION_GENERATION } else { tag };
    let read = gate & CAPTURE != 0 && capture_tag_matches(site.registration.is_some(), reader_tag, epoch);
    let record = gate & ORDER != 0 && super::super::order::epoch() == tag;
    let timed = site.registration.is_none() && gate & (CAPTURE | ORDER) != 0 && reader::timed_site(tag);
    let counter_ticks = std::cell::Cell::new(0);
    let mut totals = std::ptr::null();
    if gate & COUNTER != 0 && let Some(counter) = site.counter {
        let start = timed.then(crate::gpu::flightrec::now);
        statefn::hit(regs, counter);
        if let Some(start) = start {
            counter_ticks.set(crate::gpu::flightrec::now().saturating_sub(start));
        }
    }
    if read || record {
        if let Some(index) = site.registration {
            REGISTER_COUNTS[index].hits.fetch_add(1, Ordering::Relaxed);
        }
        let _timer = timed.then(|| {
            totals = reader::thread_diversion(tag, counter_ticks.get());
            reader::HandlerTimer::start(tag, index as usize, counter_ticks.get())
        });
        // The trampoline keeps the bank and vector copies live until return.
        let regs = unsafe { &*regs.cast::<[u64; 16]>() };
        let args = HookArgs {
            regs, vectors, abi, epoch: if read { reader_tag } else { tag }, site: site.code.rva, registration: site.registration,
        };
        for (_, handler) in &site.subscribers {
            let result = match *handler {
                Handler::Order(call) => {
                    if !record { continue; }
                    let result = call(&args);
                    if timed { reader::note_order_site(index as usize, result); }
                    if result.is_err() { super::super::order::lose(tag); }
                    result.map(|_| ()).map_err(|why| (why, true))
                }
                Handler::Proof(_) | Handler::Packet | Handler::Spot | Handler::Submit(_) => continue,
                _ if !read => continue,
                Handler::Lifetime(call) => call(&args).map_err(|failure| (failure.why, failure.first)),
                Handler::Group { index, call } => call(index, &args).map_err(|failure| {
                    if site.registration.is_none() && !failure.state_invalidated {
                        super::state::invalidate_on_missed_observation(tag, failure.encoder);
                    }
                    (failure.reason, failure.first)
                }),
            };
            if let Err((why, first)) = result {
                if site.registration.is_some() {
                    if why == super::state::Loss::Full {
                        registration_full();
                    }
                } else if first {
                    reader::note_loss(tag, why, site.code.rva);
                }
            }
        }
    }
    totals
}

fn capture_tag_matches(registration: bool, tag: u64, live_epoch: impl FnOnce() -> u64) -> bool {
    if registration {
        tag == REGISTRATION_GENERATION
    } else {
        tag != 0 && tag != REGISTRATION_GENERATION && tag == live_epoch()
    }
}

#[cfg(test)]
fn dispatch_enabled(gate: u32, counter: Option<u32>, count: impl FnOnce(u32), capture: impl FnOnce(u64)) {
    if gate & COUNTER != 0 && let Some(counter) = counter {
        count(counter);
    }
    if gate & CAPTURE != 0 {
        capture(u64::from(gate >> FLAGS));
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    const CLIP_RANGES: [(u64, u64); 2] = [(0x903690, 0x9038cd), (0x9949d0, 0x994fcf)];

    fn clip_test_image() -> Option<Vec<u8>> {
        use std::io::{Read, Seek, SeekFrom};

        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../temp/perf-runs/native/elf/eboot.bin");
        let mut eboot = match std::fs::File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
            Err(error) => panic!("{error}"),
        };
        let helper = (0x1d182f0, 0x1d18301);
        let mut image = vec![0; helper.1 as usize];
        for (start, end) in CLIP_RANGES.into_iter().chain([helper]) {
            eboot.seek(SeekFrom::Start(0xfe50 + start)).unwrap();
            eboot.read_exact(&mut image[start as usize..end as usize]).unwrap();
        }
        Some(image)
    }

    fn clip_test_registry(p: &mut Patcher<'_>, enabled: bool) -> Registry {
        let mut plan = Plan {
            admitted: Vec::new(), refused: Vec::new(), clip_image: None, clip_hooks_requested: enabled, clip_stamp_image: false,
        };
        plan_clip(&mut plan, p.image_view(), &[]);
        let mut registry = Registry {
            physical: Vec::new(), refused: plan.refused, instance: Ok(()),
            clip_image: None, clip_hooks_requested: plan.clip_hooks_requested, clip_stamp_image: plan.clip_stamp_image,
        };
        for group in plan.admitted {
            if let Err(failed) = add_group(p, &CLIP_RANGES, &mut registry, group) {
                registry.refused.push(failed);
            }
        }
        registry
    }

    #[test]
    fn packet_install_report_lists_all_five_sites_without_reader_timing() {
        crate::hle::kernel::time::init();
        let mut registry = Registry {
            physical: Vec::new(), refused: Vec::new(), instance: Ok(()),
            clip_image: Some(true), clip_hooks_requested: true, clip_stamp_image: true,
        };
        let physical = |group, site: Site| Box::new(Physical {
            code: site.code, abi: site.abi, gate: AtomicU32::new(0), counter: None,
            optional: site.optional, subscribers: vec![(group, site.handler)], registration: None,
        });
        let lifetime = super::super::lifetime_sites();
        registry.physical.extend(lifetime.hooks.into_iter().map(|site| physical(lifetime.name, site)));
        let window = reader::Window {
            packet: false, packet_full_rate: false, site_timers: false, legacy: true,
            seal_order: false, epoch: u64::MAX, cull_join: false, edges: None, complete: false,
            eligible: 0, sampled: 0, full_rate: false, disables: &[], tsc_pair_ticks: 0.0, native_gaps: false,
        };
        let report = |registry: &Registry| {
            let mut out = String::new();
            reader::render(&mut out, "L", &window, 8, 0.0, Some(registry));
            out
        };
        let before = report(&registry);
        let timed_sites = registry.sites().collect::<Vec<_>>();
        for group in [clip_sites(), super::super::viewport_bind::sites()] {
            registry.physical.extend(group.hooks.into_iter().map(|site| physical(group.name, site)));
        }

        let after = report(&registry);
        let is_packet_install = |row: &str| row.starts_with("NPASS READER_INSTALL ")
            && (row.contains(" group=packet_depth_clip ") || row.contains(" group=packet_viewport_bind "));
        assert_eq!(after.lines().filter(|row| is_packet_install(row)).collect::<Vec<_>>(), [
            "NPASS READER_INSTALL label=L group=packet_depth_clip rva=0x903871 status=installed reason=none",
            "NPASS READER_INSTALL label=L group=packet_depth_clip rva=0x994b22 status=installed reason=none",
            "NPASS READER_INSTALL label=L group=packet_depth_clip rva=0x994f35 status=installed reason=none",
            "NPASS READER_INSTALL label=L group=packet_viewport_bind rva=0x911f44 status=installed reason=none",
            "NPASS READER_INSTALL label=L group=packet_viewport_bind rva=0x912486 status=installed reason=none",
        ]);
        assert_eq!(registry.sites().collect::<Vec<_>>(), timed_sites);
        let reports_install_or_cost = |row: &str| row.starts_with("NPASS READER_INSTALL ") || row.starts_with("NPASS COST ");
        assert!(before.lines().filter(|row| reports_install_or_cost(row))
            .eq(after.lines().filter(|row| reports_install_or_cost(row) && !is_packet_install(row))));
        assert!(registry.physical.iter().all(|site| site.gate.load(Ordering::Relaxed) == 0));

        registry.physical.retain(|site| !clip::SITES.contains(&site.code.rva));
        registry.refused.push(Refusal { group: clip::GROUP, rva: clip::OPEN,
            reason: clip::IMAGE_MISMATCH.into(), optional: false });
        let failed = report(&registry);
        assert!(failed.contains("NPASS READER_INSTALL label=L group=packet_depth_clip rva=0x994b22 status=refused reason=\"depth_clip_image_mismatch\""));
        assert_eq!(failed.lines().filter(|row| is_packet_install(row) && row.contains(" status=installed ")).count(), 2);
    }

    #[test]
    fn lane_7b_clip_real_image_plans_installs_and_refuses_original_byte_flips() {
        use crate::gpu::native_pass::packet::{
            assert_clip_hooks_off_keeps_packet_disposition, assert_clip_image_refuses_two_walks,
        };
        let Some(mut image) = clip_test_image() else { return; };
        let following = clip::SITES.map(|site| image[site as usize + clip::ORIGINAL.len()]);
        let mut tramp = [0; 16 * 1024];
        let mut p = Patcher {
            image: &mut image, base: 0x2000_0000, tls_slot_disp: 0, tramp_base: 0x2400_0000,
            tramp: &mut tramp, tramp_used: 0, hook_allocator: None, native_arena: None,
        };
        let off = clip_test_registry(&mut p, false);
        assert_eq!(off.clip_hook_image(), None);
        assert!(off.physical.is_empty());
        assert_eq!(p.tramp_used, 0);
        assert!(clip::original_matches(p.image_view()));
        assert_clip_hooks_off_keeps_packet_disposition();

        for site in clip::SITES {
            for offset in 0..clip::ORIGINAL.len() {
                let at = site as usize + offset;
                p.image[at] ^= 1;
                let registry = clip_test_registry(&mut p, true);
                assert!(registry.physical.is_empty());
                assert_eq!(registry.refused[0].reason, clip::IMAGE_MISMATCH);
                assert_clip_image_refuses_two_walks(registry.clip_hook_image());
                assert_eq!(p.image[at], clip::ORIGINAL[offset] ^ 1);
                p.image[at] ^= 1;
            }
        }
        assert_eq!(p.tramp_used, 0);
        let registry = clip_test_registry(&mut p, true);
        assert_eq!(registry.clip_hook_image(), Some(true), "{:?}", registry.refused);
        assert_eq!(registry.physical.len(), 3);
        assert!(registry.physical.iter().all(|site| site.gate.load(Ordering::Relaxed) == 0));
        for (site, after) in clip::SITES.into_iter().zip(following) {
            assert_eq!(p.image[site as usize], 0xe9);
            assert_eq!(p.image[site as usize + clip::ORIGINAL.len()], after);
        }
    }

    #[test]
    fn lane_7b_clip_real_jump_readback_refuses_installed_byte_flips_and_rolls_back() {
        use crate::gpu::native_pass::packet::assert_clip_image_refuses_two_walks;
        let Some(mut image) = clip_test_image() else { return; };
        let gate = AtomicU32::new(0);
        let specs = clip::SITES.map(|rva| GatedHook {
            rva, len: clip::ORIGINAL.len(), arg: 0,
            handler: GatedHandler::Arguments { call: dispatch::<false>, xmm: 0, xmm_gate: PACKET, timing_mask: 0 },
            gate: Some((gate.as_ptr() as u64, PACKET)), timing: None,
        });
        let mut tramp = [0; 16 * 1024];
        let mut p = Patcher {
            image: &mut image, base: 0x2000_0000, tls_slot_disp: 0, tramp_base: 0x2400_0000,
            tramp: &mut tramp, tramp_used: 0, hook_allocator: None, native_arena: None,
        };
        assert!(install_clip(&mut p, &CLIP_RANGES[..1], &specs).is_err());
        assert!(clip::original_matches(p.image_view()));
        assert_clip_image_refuses_two_walks(Some(false));

        for site in clip::SITES {
            for offset in 0..clip::ORIGINAL.len() {
                let targets = install_clip_targets(&mut p, &CLIP_RANGES, &specs).unwrap();
                assert!(clip::verify_readback(p.image, p.base, targets).is_ok());
                p.image[site as usize + offset] ^= 1;
                let result = clip::verify_readback(p.image, p.base, targets);
                assert_eq!(result, Err(site));
                assert_clip_image_refuses_two_walks(Some(result.is_ok()));
                assert!(clip::original_matches(p.image_view()));
                p.tramp_used = 0;
                p.hook_allocator = None;
            }
        }
    }

    #[test]
    fn lane_7b_clip_trampoline_replays_the_dirty_clear_and_resumes() {
        static CALLBACKS: AtomicU32 = AtomicU32::new(0);
        static ENCODER_BYTES: AtomicU64 = AtomicU64::new(0);

        extern "sysv64" fn capture(regs: *const u64, _: u32, _: u32, _: *const [u8; 16]) -> *const u64 {
            let encoder = unsafe { *regs.add(14) as *const u8 };
            let dirty = unsafe { *encoder.add(0x0e) };
            let word = unsafe { encoder.add(0xfc).cast::<u32>().read_unaligned() };
            ENCODER_BYTES.store(u64::from(word) << 8 | u64::from(dirty), Ordering::Relaxed);
            CALLBACKS.fetch_add(1, Ordering::Relaxed);
            std::ptr::null()
        }

        let executable = ReaderHook(unsafe { VirtualAlloc(std::ptr::null(), 4096,
            MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) });
        assert!(!executable.0.is_null());
        let base = executable.0 as u64;
        let bytes = unsafe { std::slice::from_raw_parts_mut(executable.0.cast::<u8>(), 4096) };
        let (image, tramp) = bytes.split_at_mut(128);
        // Save R14, install E, remember RSP in R8 and set carry. After the
        // hook, return CF, ZF and a bit showing that RSP was preserved.
        let prefix = [0x41, 0x56, 0x49, 0x89, 0xfe, 0x49, 0x89, 0xe0, 0xf9];
        let suffix = [0x9c, 0x58, 0x83, 0xe0, 0x41, 0x4c, 0x39, 0xc4, 0x0f, 0x94, 0xc2,
            0x0f, 0xb6, 0xd2, 0xc1, 0xe2, 0x07, 0x09, 0xd0, 0x41, 0x5e, 0xc3];
        let rva = prefix.len();
        let resume = rva + clip::ORIGINAL.len();
        let len = resume + suffix.len();
        image[..rva].copy_from_slice(&prefix);
        image[rva..resume].copy_from_slice(&clip::ORIGINAL);
        image[resume..len].copy_from_slice(&suffix);
        image.copy_within(..len, 64);
        let gate = AtomicU32::new(0);
        let mut p = Patcher {
            base, image, tramp, tramp_base: base + 128, tramp_used: 0,
            tls_slot_disp: 0, hook_allocator: None, native_arena: None,
        };
        let mut targets = [0];
        p.hook_group_with_targets(&[(0, len as u64)], &[GatedHook {
            rva: rva as u64, len: clip::ORIGINAL.len(), arg: 0,
            handler: GatedHandler::Arguments { call: capture, xmm: 0, xmm_gate: PACKET, timing_mask: 0 },
            gate: Some((gate.as_ptr() as u64, PACKET)), timing: None,
        }], &mut targets).unwrap();
        assert_eq!(p.image[rva..resume], crate::patch::enc_jmp(base + rva as u64, targets[0]).unwrap());
        assert_eq!(p.image[resume..len], suffix);

        let mut protection = 0;
        assert_ne!(unsafe { VirtualProtect(executable.0, 4096, PAGE_EXECUTE_READ, &mut protection) }, 0);
        assert_ne!(unsafe { FlushInstructionCache(GetCurrentProcess(), executable.0, 4096) }, 0);
        let baseline: extern "sysv64" fn(*mut u8) -> u32 = unsafe { std::mem::transmute(base + 64) };
        let hooked: extern "sysv64" fn(*mut u8) -> u32 = unsafe { std::mem::transmute(base) };
        let mut encoder = [0; 0x100];
        let word = clip::CLOSED_WORD | 0x8000b;
        encoder[0xfc..].copy_from_slice(&word.to_le_bytes());
        for (dirty, expected_flags) in [(0xf1, 0x80), (1, 0xc0)] {
            encoder[0x0e] = dirty;
            assert_eq!(baseline(encoder.as_mut_ptr()), expected_flags);
            let cleared = encoder[0x0e];
            encoder[0x0e] = dirty;
            assert_eq!(hooked(encoder.as_mut_ptr()), expected_flags);
            assert_eq!(encoder[0x0e], cleared);
        }
        assert_eq!(CALLBACKS.load(Ordering::Relaxed), 0);
        gate.store((17 << FLAGS) | PACKET, Ordering::Release);
        encoder[0x0e] = 0xf1;
        assert_eq!(hooked(encoder.as_mut_ptr()), 0x80);
        assert_eq!(encoder[0x0e], 0xf0);
        assert_eq!(CALLBACKS.load(Ordering::Relaxed), 1);
        assert_eq!(ENCODER_BYTES.load(Ordering::Relaxed), u64::from(word) << 8 | 0xf1);
    }

    #[test]
    fn copy_totals_exclude_load_and_preserve_a_pair_across_wrap() {
        let first = u64::MAX - 32;
        let last = first.wrapping_add((4100 << REGISTER_COPY_SHIFT) | 2);
        assert_eq!(copy_delta(first, last), (2, 4100));
        assert_eq!(copy_delta(last, last), (0, 0));
    }
    use crate::hle::libs::fiber;
    use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc,
        VirtualFree, VirtualProtect,
    };
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetCurrentThreadStackLimits};

    const INPUT: u32 = 0xa112feed;
    const EXPECTED: u64 = INPUT as u64 | 1 << 32;

    struct ReaderHook(*mut core::ffi::c_void);

    impl ReaderHook {
        fn install(
            check: extern "sysv64" fn(*const u64, u32, u32, *const [u8; 16]) -> *const u64,
            gate: &'static AtomicU32,
            timing: Option<(u64, u64)>,
        ) -> Self {
            Self::install_spec(GatedHook {
                rva: 8, len: 5, arg: 0,
                handler: GatedHandler::Arguments { call: check, xmm: 1, xmm_gate: CAPTURE, timing_mask: CAPTURE },
                gate: Some((gate.as_ptr() as u64, ENABLES)),
                timing,
            })
        }

        fn install_spec(mut spec: GatedHook) -> Self {
            let code = Self(unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) });
            assert!(!code.0.is_null());
            // Save entry RSP in R8, copy EDI to XMM0 and set carry before the
            // hook. Return the XMM0 value and carry to check their restoration.
            let guest = [
                0x49, 0x89, 0xe0, 0x66, 0x0f, 0x6e, 0xc7, 0xf9,
                0x90, 0x90, 0x90, 0x90, 0x90,
                0x66, 0x0f, 0x7e, 0xc0, 0x0f, 0x92, 0xc2, 0x0f, 0xb6, 0xd2,
                0x48, 0xc1, 0xe2, 0x20, 0x48, 0x09, 0xd0, 0xc3,
            ];
            let memory = unsafe { std::slice::from_raw_parts_mut(code.0.cast::<u8>(), 4096) };
            let (image, tramp) = memory.split_at_mut(64);
            image[..guest.len()].copy_from_slice(&guest);
            // Preserve the lane's displaced length. Replace its title bytes
            // with NOPs between the setup and the return probe.
            image.copy_within(13..guest.len(), 8 + spec.len);
            image[8..7 + spec.len].fill(0x66);
            image[7 + spec.len] = 0x90;
            let len = (guest.len() - 5 + spec.len) as u64;
            spec.rva = 8;
            let mut patcher = Patcher {
                image, base: code.0 as u64, tls_slot_disp: 0, tramp_base: code.0 as u64 + 64,
                tramp, tramp_used: 0, hook_allocator: None, native_arena: None,
            };
            patcher.hook_group(&[(0, len)], &[spec]).unwrap();
            let mut protection = 0;
            assert_ne!(unsafe { VirtualProtect(code.0, 4096, PAGE_EXECUTE_READ, &mut protection) }, 0);
            assert_ne!(unsafe { FlushInstructionCache(GetCurrentProcess(), code.0, 4096) }, 0);
            code
        }

        fn call(&self) -> u64 {
            let call: extern "sysv64" fn(u32) -> u64 = unsafe { std::mem::transmute(self.0) };
            call(INPUT)
        }
    }

    impl Drop for ReaderHook {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe { VirtualFree(self.0, 0, MEM_RELEASE); }
            }
        }
    }

    #[test]
    fn pass_capture_requires_its_live_window() {
        assert!(!capture_tag_matches(false, 7, || 0));
        assert!(!capture_tag_matches(false, 7, || 8));
        assert!(capture_tag_matches(false, 7, || 7));
        assert!(capture_tag_matches(true, REGISTRATION_GENERATION, || panic!("registration does not read the window")));
        assert!(!capture_tag_matches(false, REGISTRATION_GENERATION, || REGISTRATION_GENERATION));
    }

    #[test]
    fn capture_off_beside_a_live_counter() {
        let hits = std::cell::Cell::new(0);
        let tag = 7 << FLAGS;
        dispatch_enabled(tag | COUNTER, Some(3), |index| {
            assert_eq!(index, 3);
            hits.set(hits.get() + 1);
        }, |_| panic!("disabled reader callback"));
        dispatch_enabled(tag | CAPTURE, Some(3), |_| panic!("disabled counter"), |epoch| {
            assert_eq!(epoch, 7);
            hits.set(hits.get() + 1);
        });
        dispatch_enabled(tag | PROOF, Some(3), |_| panic!("proof-only counter"), |_| panic!("proof-only reader"));
        dispatch_enabled(0, Some(3), |_| panic!("counter off"), |_| panic!("reader off"));
        assert_eq!(hits.get(), 2);
    }

    #[test]
    fn installed_gate_preserves_stack_vector_and_flags_with_either_subscriber() {
        const FAILURES: [&str; 7] = [
            "counter received vectors", "handler on guest stack", "rsp outside host allocation",
            "vectors outside host allocation", "register bank on wrong stack", "reader args differ",
            "TEB bounds differ from host allocation",
        ];
        static READS: AtomicU32 = AtomicU32::new(0);
        static COUNTS: AtomicU32 = AtomicU32::new(0);
        static WRONG_VIEW: [AtomicU32; 3] = [const { AtomicU32::new(0) }; 3];
        static GATE: AtomicU32 = AtomicU32::new(0);
        static TIMING: AtomicU64 = AtomicU64::new(7);
        static TOTAL: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

        type StackSample = (usize, usize, usize, (usize, usize), (usize, usize));
        thread_local! {
            static TEST_STACK: Cell<usize> = const { Cell::new(0) };
            static STACK_SAMPLES: Cell<[Option<StackSample>; 3]> = const { Cell::new([None; 3]) };
        }

        fn assert_views() {
            let samples = STACK_SAMPLES.with(Cell::get);
            let failures: Vec<_> = ["OS", "guest entry", "nested HLE entry"].into_iter().enumerate()
                .filter_map(|(stack, name)| {
                    let bits = WRONG_VIEW[stack].load(Ordering::Relaxed);
                    if bits == 0 { return None; }
                    let names: Vec<_> = FAILURES.into_iter().enumerate()
                        .filter_map(|(bit, reason)| (bits & (1 << bit) != 0).then_some(reason))
                        .collect();
                    Some((name, names, samples[stack]))
                }).collect();
            assert!(failures.is_empty(), "bad hook views (rsp, regs, vectors, host allocation, TEB bounds) {failures:x?}");
        }

        #[inline(never)]
        fn touch_reader_frame() {
            let mut scratch = [0x5a_u8; 9 * 1024];
            std::hint::black_box(&mut scratch);
        }

        extern "sysv64" fn check(regs: *const u64, _: u32, gate: u32, vectors: *const [u8; 16]) -> *const u64 {
            let stack = TEST_STACK.with(Cell::get);
            dispatch_enabled(gate, Some(0), |_| {
                COUNTS.fetch_add(1, Ordering::Relaxed);
                if !vectors.is_null() {
                    WRONG_VIEW[stack].fetch_or(1, Ordering::Relaxed);
                }
            }, |epoch| {
                let mut wrong = 0;
                if stack != 0 {
                    let (low, high) = fiber::test_hook_host_bounds();
                    // GetCurrentThreadStackLimits uses the OS stack's reserve
                    // floor. The fixture owns a separate host allocation.
                    let (rsp, teb_low, teb_high): (usize, usize, usize);
                    unsafe {
                        std::arch::asm!("mov {rsp}, rsp", "mov {lo}, gs:[0x10]", "mov {hi}, gs:[8]",
                            rsp = out(reg) rsp, lo = out(reg) teb_low, hi = out(reg) teb_high,
                            options(nostack, readonly, preserves_flags));
                    }
                    wrong |= u32::from(fiber::on_fiber_stack().is_some()) << 1;
                    wrong |= u32::from(!(low..high).contains(&rsp)) << 2;
                    wrong |= u32::from(!(low..high).contains(&(vectors as usize))) << 3;
                    wrong |= u32::from(fiber::in_fiber_stack(regs as u64) != (stack == 1)) << 4;
                    wrong |= u32::from((teb_low, teb_high) != (low, high)) << 6;
                    STACK_SAMPLES.with(|samples| {
                        let mut values = samples.get();
                        values[stack] = Some((rsp, regs as usize, vectors as usize, (low, high), (teb_low, teb_high)));
                        samples.set(values);
                    });
                    touch_reader_frame();
                }
                let args = HookArgs {
                    regs: unsafe { &*regs.cast::<[u64; 16]>() }, vectors,
                    abi: Abi { xmm: 1, prologue_stack_bytes: 0 }, epoch, site: 8, registration: None,
                };
                if args.entry_rsp() != Some(args.gpr(8)) || args.gpr(7) != u64::from(INPUT)
                    || args.xmm(0).map(|v| u32::from_le_bytes(v[..4].try_into().unwrap())) != Some(INPUT)
                {
                    wrong |= 1 << 5;
                }
                if wrong != 0 {
                    WRONG_VIEW[stack].fetch_or(wrong, Ordering::Relaxed);
                }
                READS.fetch_add(1, Ordering::Relaxed);
                unsafe { std::arch::asm!("pxor xmm0, xmm0", out("xmm0") _); }
            });
            std::ptr::null()
        }

        let hook = ReaderHook::install(check, &GATE, Some((TIMING.as_ptr() as u64, TOTAL[0].as_ptr() as u64)));
        assert_eq!(hook.call(), EXPECTED);
        GATE.store((7 << FLAGS) | COUNTER, Ordering::Relaxed);
        assert_eq!(hook.call(), EXPECTED);
        assert_eq!(COUNTS.load(Ordering::Relaxed), 1);
        assert_eq!(READS.load(Ordering::Relaxed), 0);
        assert_eq!(TOTAL[3].load(Ordering::Relaxed), 0);
        GATE.store((7 << FLAGS) | CAPTURE, Ordering::Relaxed);
        assert_eq!(hook.call(), EXPECTED);
        assert_eq!(COUNTS.load(Ordering::Relaxed), 1);
        assert_eq!(READS.load(Ordering::Relaxed), 1);
        assert_views();
        assert_eq!(TOTAL[0].load(Ordering::Relaxed), 1);
        assert_eq!(TOTAL[3].load(Ordering::Relaxed), 1);

        let (guest, nested) = fiber::test_hook_stacks(|on_host| {
            TEST_STACK.with(|stack| stack.set(if on_host { 2 } else { 1 }));
            GATE.store(0, Ordering::Relaxed);
            assert_eq!(hook.call(), EXPECTED);
            if !on_host {
                assert_eq!(fiber::test_hook_host_bounds(), (0, 0));
            }
            GATE.store((7 << FLAGS) | CAPTURE, Ordering::Relaxed);
            hook.call()
        });
        TEST_STACK.with(|stack| stack.set(0));
        assert_eq!((guest, nested), (EXPECTED, EXPECTED));
        assert_eq!(READS.load(Ordering::Relaxed), 3);
        assert_views();
        assert_eq!(TOTAL[0].load(Ordering::Relaxed), 3);
        assert_eq!(TOTAL[3].load(Ordering::Relaxed), 3);
    }

    #[test]
    fn round_10_lane_hooks_leave_the_fiber_guard_unchanged() {
        use crate::gpu::native_pass as np;

        static GATE: AtomicU32 = AtomicU32::new(0);
        static SEEN: AtomicU32 = AtomicU32::new(0);
        extern "sysv64" fn registers(_: *const u64, lane: u32) {
            let rsp: usize;
            unsafe { std::arch::asm!("mov {}, rsp", out(reg) rsp, options(nostack, nomem, preserves_flags)) };
            if fiber::on_fiber_stack().is_none() {
                let (low, high) = fiber::test_hook_host_bounds();
                if (low..high).contains(&rsp) {
                    SEEN.fetch_or(1 << lane, Ordering::Relaxed);
                }
            }
            let mut scratch = [0x5a; 9 * 1024];
            std::hint::black_box(&mut scratch);
        }
        extern "sysv64" fn arguments(regs: *const u64, lane: u32, _: u32, _: *const [u8; 16]) -> *const u64 {
            registers(regs, lane);
            std::ptr::null()
        }
        let order = super::super::order_sites::sites().hooks[0];
        let stream = super::super::site_groups().flat_map(|group| group.hooks)
            .find(|site| site.code.rva == super::super::streams::BIND_SITE).unwrap();
        let proof = super::super::proof::site_groups().next().unwrap().hooks[0];
        let reader_hook = |site: Site, index| {
            let physical = Physical {
                code: site.code, abi: site.abi, gate: AtomicU32::new(0),
                counter: None, optional: site.optional, subscribers: vec![("test", site.handler)], registration: None,
            };
            let mut spec = hook(&physical, index, false);
            spec.gate = Some((GATE.as_ptr() as u64, ENABLES));
            if let GatedHandler::Arguments { xmm, xmm_gate, timing_mask, .. } = spec.handler {
                spec.handler = GatedHandler::Arguments { call: arguments, xmm, xmm_gate, timing_mask };
            }
            spec
        };
        let (guard_at, guard_len) = np::draw_sites::guard_spans().next().unwrap();
        let guard = np::draw_sites::guard_hook(guard_at, guard_len, 3, &GATE, arguments);
        let mut row = np::fam2_row_spec(0);
        row.arg = 4;
        row.gate = Some((GATE.as_ptr() as u64, u32::MAX));
        row.handler = GatedHandler::Registers(registers);
        let hooks = [reader_hook(order, 0), reader_hook(stream, 1), reader_hook(proof, 2), guard, row]
            .map(ReaderHook::install_spec);

        fiber::test_hook_stacks(|_| {
            SEEN.store(0, Ordering::Relaxed);
            GATE.store(0, Ordering::Relaxed);
            for hook in &hooks { assert_eq!(hook.call(), EXPECTED); }
            assert_eq!(SEEN.load(Ordering::Relaxed), 0);
            GATE.store(u32::MAX, Ordering::Relaxed);
            for hook in &hooks { assert_eq!(hook.call(), EXPECTED); }
            assert_eq!(SEEN.load(Ordering::Relaxed), 0x1f);
        });
    }

    #[test]
    fn host_stack_bounds_with_forced_os_stack_placement() {
        const RUNS: u32 = 20;
        static GATE: AtomicU32 = AtomicU32::new((7 << FLAGS) | CAPTURE);

        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        struct Counts {
            api_matches: [u32; 2],
            old_passes: [u32; 2],
            new_passes: [u32; 2],
        }
        thread_local! {
            static COUNTS: Cell<Counts> = Cell::new(Counts::default());
        }

        fn with_os_stack_floor(floor: usize) -> ((usize, usize), (usize, usize)) {
            let (mut api_low, mut api_high) = (0, 0);
            let (teb_low, teb_high): (usize, usize);
            // Only the bounds query runs with the substituted floor. The
            // live allocation and both TEB stack bounds are left intact.
            unsafe {
                std::arch::asm!(
                    "sub rsp, 32",
                    "mov r12, gs:[0x1478]",
                    "mov gs:[0x1478], {floor}",
                    "call {query}",
                    "mov r8, gs:[0x10]",
                    "mov r9, gs:[8]",
                    "mov gs:[0x1478], r12",
                    "add rsp, 32",
                    floor = in(reg) floor,
                    query = in(reg) GetCurrentThreadStackLimits as *const () as usize,
                    in("rcx") &mut api_low,
                    in("rdx") &mut api_high,
                    out("r12") _,
                    lateout("r8") teb_low,
                    lateout("r9") teb_high,
                    clobber_abi("win64"),
                );
            }
            ((api_low, api_high), (teb_low, teb_high))
        }

        extern "sysv64" fn check(_: *const u64, _: u32, _: u32, vectors: *const [u8; 16]) -> *const u64 {
            let (low, high) = fiber::test_hook_host_bounds();
            let rsp: usize;
            unsafe { std::arch::asm!("mov {}, rsp", out(reg) rsp, options(nostack, nomem, preserves_flags)) };
            let mut counts = COUNTS.get();
            for (placement, floor) in [high, low.saturating_sub(0x10000)].into_iter().enumerate() {
                let (api, teb) = with_os_stack_floor(floor);
                let contains = |(low, high)| (low..high).contains(&rsp) && (low..high).contains(&(vectors as usize));
                counts.api_matches[placement] += u32::from(api == (floor, high));
                counts.old_passes[placement] += u32::from(contains(api));
                counts.new_passes[placement] += u32::from(teb == (low, high) && contains((low, high)));
            }
            COUNTS.set(counts);
            std::ptr::null()
        }

        let hook = ReaderHook::install(check, &GATE, None);
        let (guest, nested) = fiber::test_hook_stacks(|_| {
            COUNTS.set(Counts::default());
            for _ in 0..RUNS {
                assert_eq!(hook.call(), EXPECTED);
            }
            COUNTS.get()
        });
        for (entry, counts) in [("guest", guest), ("nested HLE", nested)] {
            assert_eq!(counts, Counts { api_matches: [RUNS; 2], old_passes: [0, RUNS], new_passes: [RUNS; 2] }, "{entry}");
            println!("{entry} host below OS floor old_pass={}/{} new_pass={}/{}", counts.old_passes[0], RUNS, counts.new_passes[0], RUNS);
            println!("{entry} host above OS floor old_pass={}/{} new_pass={}/{}", counts.old_passes[1], RUNS, counts.new_passes[1], RUNS);
        }
    }

    #[test]
    fn merged_round_10_site_table_patches_each_span_once() {
        use crate::gpu::native_pass as np;
        use std::collections::BTreeMap;

        let walk = crate::titlefix::native_walk_hook_specs();
        let mut extra: Vec<_> = (0..np::FAM2_ROW_SITES.len()).map(np::fam2_row_spec).collect();
        static GATE: AtomicU32 = AtomicU32::new(0);
        for (index, (rva, len)) in np::draw_sites::guard_spans().enumerate() {
            extra.push(np::draw_sites::guard_hook(rva, len, index as u32, &GATE, dispatch::<false>));
        }
        extra.extend(walk);
        let mut spans = BTreeMap::new();
        for spec in &extra {
            assert_eq!(spans.insert(spec.rva, spec.len), None);
        }

        let mut required = Vec::new();
        let mut optional = Vec::new();
        let mut expected = BTreeMap::<u64, (Fingerprint, Abi)>::new();
        for mut group in super::super::site_groups() {
            for site in &group.hooks {
                let code = site.code;
                match expected.insert(code.rva, (code, site.abi)) {
                    Some((prior, abi)) => assert_eq!(conflict(site, prior, abi), None, "{:#x}", code.rva),
                    None => assert_eq!(spans.insert(code.rva, code.len), None, "{:#x}", code.rva),
                }
            }
            let (later, first): (Vec<_>, Vec<_>) = group.hooks.into_iter().partition(|site| site.optional);
            group.hooks = first;
            optional.extend(later.into_iter().map(|site| Sites { name: group.name, hooks: vec![site], callers: &[] }));
            required.push(group);
        }
        for (&rva, &len) in &spans {
            if let Some((&next, _)) = spans.range((std::ops::Bound::Excluded(rva), std::ops::Bound::Unbounded)).next() {
                assert!(rva + len as u64 <= next, "overlap at {rva:#x} and {next:#x}");
            }
        }
        let image_size = spans.iter().map(|(&at, &len)| at as usize + len).max().unwrap();
        let mut image = vec![0; image_size];
        let special: BTreeMap<u64, &[u8]> = [
            (0xad8e6f, &[0xe8, 0x7c, 0x23, 0x23, 0x01][..]),
            (0x913136, &[0x4c, 0x89, 0xf7, 0xe8, 0x32, 0xd7, 0x3f, 0x01][..]),
            (0x91509e, &[0x48, 0x89, 0xdf, 0xe8, 0x2a, 0xe4, 0x3f, 0x01][..]),
            (0xada5fa, &[0x4c, 0x89, 0xef, 0xe8, 0x6e, 0x62, 0x23, 0x01][..]),
            (0xadaaa4, &[0x4c, 0x89, 0xe7, 0xe8, 0x24, 0x8a, 0x23, 0x01][..]),
            (0x1d18f4a, &[0xe8, 0x71, 0x1c, 0xff, 0xff][..]),
            (0xade6d6, &[0xe8, 0x85, 0x4d, 0xe2, 0xff][..]),
            (0xa0e45a, &[0x68, 0x90, 0x01, 0x00, 0x00, 0x41, 0x56, 0x6a, 0x01][..]),
            (0xa2b6cd, &[0x68, 0x90, 0x01, 0x00, 0x00, 0x41, 0x57, 0x6a, 0x01][..]),
        ].into_iter().collect();
        let ranges: Vec<_> = spans.iter().map(|(&at, &len)| {
            let start = at as usize;
            if let Some(bytes) = special.get(&at) {
                assert_eq!(fnv1a(bytes), expected[&at].0.hash);
                image[start..start + len].copy_from_slice(bytes);
            } else {
                image[start..start + len - 1].fill(0x66);
                image[start + len - 1] = 0x90;
            }
            (at, at + len as u64)
        }).collect();
        let mut tramp = vec![0; 512 * 1024];
        let mut patcher = Patcher {
            image: &mut image, base: 0x2000_0000, tls_slot_disp: 0,
            tramp_base: 0x2400_0000, tramp: &mut tramp, tramp_used: 0, hook_allocator: None, native_arena: None,
        };
        patcher.hook_group(&ranges, &extra).unwrap();
        let mut registry = Registry { physical: Vec::new(), refused: Vec::new(), instance: Ok(()),
            clip_image: None, clip_hooks_requested: false, clip_stamp_image: false };
        for group in required.into_iter().chain(optional) {
            add_group(&mut patcher, &ranges, &mut registry, group).unwrap();
        }
        assert_eq!(registry.physical.len(), expected.len());
        let site = |rva| registry.physical.iter().find(|site| site.code.rva == rva).unwrap();
        let subscribers = |rva| site(rva).subscribers.iter().map(|(name, _)| *name).collect::<Vec<_>>();
        assert_eq!(subscribers(0x9819d0), ["bindings", super::super::proof::GROUP]);
        assert_eq!(subscribers(0xa04ed0), ["seal_order", super::super::proof::GROUP]);
        assert_eq!(subscribers(0x912e60), ["bindings", "seal_order", super::super::proof::GROUP]);
        assert!(!expected.contains_key(&0xad8bc0));
        assert_eq!(site(0xad8e68).code.len, 7);
        assert_eq!(site(0xad8e6f).code.len, 5);
        for &rva in spans.keys() {
            let offset = rva as usize;
            match replay(rva) {
                HookReplay::TailCall { prefix } => {
                    assert_eq!(&patcher.image[offset..offset + prefix], &special[&rva][..prefix]);
                    assert_eq!(patcher.image[offset + prefix], 0xe8);
                    assert_ne!(&patcher.image[offset + prefix + 1..offset + prefix + 5], &special[&rva][prefix + 1..]);
                }
                _ => assert_eq!(patcher.image[offset], 0xe9),
            }
        }
    }

    #[test]
    fn bad_fingerprint_refuses_the_entire_group_with_the_site() {
        fn handler(_: &HookArgs<'_>) -> Result<(), super::super::state::Failure> { Ok(()) }
        static HOOKS: [Site; 2] = [
            Site { code: Fingerprint { rva: 0, len: 5, hash: 0xe4bc4fd9252be94f },
                abi: Abi { xmm: 0, prologue_stack_bytes: 0 }, handler: Handler::Lifetime(handler), optional: false },
            Site { code: Fingerprint { rva: 5, len: 5, hash: 1 },
                abi: Abi { xmm: 0, prologue_stack_bytes: 0 }, handler: Handler::Lifetime(handler), optional: false },
        ];
        let mut hooks = HOOKS;
        hooks[0].code.hash = fnv1a(&[0; 5]);
        let group = Sites { name: "test", hooks: hooks.to_vec(), callers: &[] };
        assert_eq!(validate(&[0; 10], &[], &group), Err(Refusal {
            group: "test", rva: 5, reason: "site fingerprint mismatch".into(), optional: false,
        }));
    }

    const SUBMIT_RANGES: [(u64, u64); 4] = [(0x83c459, 0x83c480), (0xa08e5f, 0xa08f00), (0xa18840, 0xa18980), (0xa19200, 0xa19210)];

    fn submit_test_image() -> Option<Vec<u8>> {
        use std::io::{Read, Seek, SeekFrom};

        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../../temp/perf-runs/native/elf/eboot.bin");
        let mut eboot = match std::fs::File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
            Err(error) => panic!("{error}"),
        };
        let mut image = vec![0; 0xa19210];
        for (start, end) in SUBMIT_RANGES {
            eboot.seek(SeekFrom::Start(0xfe50 + start)).unwrap();
            eboot.read_exact(&mut image[start as usize..end as usize]).unwrap();
        }
        Some(image)
    }

    #[test]
    fn the_job_group_hooks_are_gated_by_the_stamps_epoch_alone() {
        // The arm sets the flag only while the stamp is armed for the arm's epoch.
        assert!(!submit_flag(0, 5), "the stamp is off");
        assert!(!submit_flag(4, 5), "the stamp is armed for another epoch");
        assert!(!submit_flag(5, 0));
        assert!(submit_flag(5, 5));
        // The handler check reads the stamp's epoch again: flag, tag and stamp must agree.
        let gate = (5 << FLAGS) | SUBMIT;
        assert!(submit_enabled(gate, 5));
        assert!(!submit_enabled(gate, 0), "the stamp went off after the arm");
        assert!(!submit_enabled(gate, 6), "the stamp re-armed");
        assert!(!submit_enabled((5 << FLAGS) | CAPTURE | ORDER, 5), "no flag, no work");
        // Nothing else in the gate word enables the hooks, and the hooks enable nothing else.
        assert_eq!(SUBMIT & (CAPTURE | COUNTER | PROOF | ORDER | PACKET), 0);
        assert!(ENABLES & SUBMIT != 0);
        assert_eq!(REGISTRATION_GENERATION, (u32::MAX >> FLAGS) as u64);
        assert!(!Handler::Submit(|_| {}).regular(), "a job-group hook is no timed reader");
    }

    #[test]
    fn the_job_group_hooks_install_on_the_real_image_and_refuse_every_byte_flip() {
        let Some(mut image) = submit_test_image() else { return; };
        let group = super::super::submit_sites::sites();
        for hook in &group.hooks { assert!(!hook.optional); }
        assert_eq!(validate(&image, &[], &group), Ok(()));
        // A byte flipped in a hook or in what the handlers' words mean refuses the group.
        let spans: Vec<Fingerprint> = group.hooks.iter().map(|site| site.code).chain(group.callers.iter().copied()).collect();
        for span in spans {
            for offset in 0..span.len {
                let at = span.rva as usize + offset;
                image[at] ^= 1;
                let refused = validate(&image, &[], &group);
                image[at] ^= 1;
                assert!(refused.is_err(), "{:#x}+{offset:#x} flipped and still matched", span.rva);
            }
        }
        // It installs: three jumps, no gate set, and nothing a timing report lists.
        let mut tramp = [0; 16 * 1024];
        let mut p = Patcher {
            image: &mut image, base: 0x2000_0000, tls_slot_disp: 0, tramp_base: 0x2400_0000,
            tramp: &mut tramp, tramp_used: 0, hook_allocator: None, native_arena: None,
        };
        let mut registry = Registry {
            physical: Vec::new(), refused: Vec::new(), instance: Ok(()),
            clip_image: None, clip_hooks_requested: true, clip_stamp_image: false,
        };
        let names = group.name;
        add_group(&mut p, &SUBMIT_RANGES, &mut registry, group).unwrap();
        assert_eq!(registry.physical.len(), 3);
        assert!(registry.physical.iter().all(|site| site.gate.load(Ordering::Relaxed) == 0));
        assert!(registry.physical.iter().all(|site| !site.regular() && site.subscribers[0].0 == names));
        assert_eq!(registry.sites().count(), 0);
        // The two sites on a call replace the call by one to the trampoline (0xe8); the plain one is a jump (0xe9).
        for (rva, opcode) in [(0xa08ef0usize, 0xe8), (0xa188bc, 0xe8), (0xa1896c, 0xe9)] { assert_eq!(p.image[rva], opcode, "{rva:#x}"); }
    }
}
