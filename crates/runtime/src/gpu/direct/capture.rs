//! Bounded capture of the input to ahead-of-time shader objects.

use super::bindings::ResourceWriteBits;
use super::store_id::{Fnv, StoreId, RegisteredStage, Unformed, content_hash, recorded_shader_control};
use super::store::{
    Counts, Family, Manifest, NativeTag, NativeTags, PairRow, Program, StageRecord, MAX_CODE_WORDS, MAX_HEADER_BYTES,
    atomic_write, checksum, child, independent_path, normalize_header, words_hash,
};
use super::store::compute::{self as compute_store, ComputeCapture, Refusal as ComputeRefusal};
use crate::gpu::shaders::{Instructions, Prepared, Translated, hash_words};
use crate::mem::{CopyRefusal, CopyRefusalCause, copy_checked_reason};
use std::cell::{Cell, UnsafeCell};
use rdna::analysis::{ResKind, Resource};
use std::collections::BTreeMap;
use std::mem::MaybeUninit;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::{Arc, OnceLock};

// Boot 3 admitted or refused 15,927 header events and 14,381 association events.
// Boot 4 saw 16,246 events and 15,752 distinct headers. The larger index
// keeps that workload near quarter load under the 16-probe limit.
const HEADER_CAP: usize = 32_768;
const HEADER_INDEX_CAP: usize = 2 * HEADER_CAP;
const ASSOCIATION_CAP: usize = 32_768;
// One captured handle per program and receipt outcome, with room for refused programs.
const DECODE_CAP: usize = 4 * ASSOCIATION_CAP;
const NATIVE_CODE_CAP: usize = 32 * 1024 * 1024;
const SHARDS: usize = 32;
const FAMILIES: usize = 2048;
const PAIRS: usize = 512;
const RETAINED_PAIRS: usize = SHARDS * PAIRS;
const PROBE: usize = 16;
const CLOSED: u64 = 1 << 63;

const NO_REQUEST: u8 = 0;
const INACTIVE: u8 = 1;
const ARMED: u8 = 2;
const SPOT_ARMED: u8 = 3;
static CAPTURE_MODE: AtomicU8 = AtomicU8::new(NO_REQUEST);
static STATE: OnceLock<Capture> = OnceLock::new();
static REQUEST: OnceLock<Request> = OnceLock::new();

#[derive(Clone, Copy)]
#[repr(usize)]
enum CopySite {
    NativeCopy,
    Registration,
    RegistrationFallback,
    HeaderSnapshot,
}

impl CopySite {
    const ALL: [Self; 4] = [Self::NativeCopy, Self::Registration, Self::RegistrationFallback, Self::HeaderSnapshot];
    const NAMES: [&str; 4] = ["native_copy", "registration", "registration_fallback", "header_snapshot"];

    fn read_with_retry<T, E>(self, mut read: impl FnMut(&mut CaptureReader) -> Result<T, E>) -> Result<T, CaptureReadError<E>> {
        let first = self.attempt(&mut read);
        if let Err(CaptureReadError::Refused { diagnostic, .. }) = &first {
            if diagnostic.is_generation() {
                diagnostic.report(self);
                return self.retry(read);
            }
            if !matches!(self, Self::NativeCopy) {
                diagnostic.report(self);
            }
        }
        first
    }

    fn attempt<T, E>(self, read: impl FnOnce(&mut CaptureReader) -> Result<T, E>) -> Result<T, CaptureReadError<E>> {
        let mut reader = CaptureReader {
            #[cfg(test)]
            site: self,
            map: crate::mem::MAP_GEN.load(Acquire),
            diagnostic: None,
        };
        read(&mut reader).map_err(|error| match reader.diagnostic {
            Some(diagnostic) => CaptureReadError::Refused { diagnostic, error, retried: false },
            None => CaptureReadError::Invalid(error),
        })
    }

    #[cold]
    fn retry<T, E>(self, mut read: impl FnMut(&mut CaptureReader) -> Result<T, E>) -> Result<T, CaptureReadError<E>> {
        let second = self.attempt(&mut read);
        let shadow_ok = second.is_ok();
        let mut result = match &second {
            Err(CaptureReadError::Refused { diagnostic, .. }) if diagnostic.is_generation() => {
                diagnostic.report(self);
                self.final_attempt(read)
            }
            _ => second,
        };
        if let Err(CaptureReadError::Refused { diagnostic, retried, .. }) = &mut result {
            *retried = true;
            if matches!(self, Self::NativeCopy) {
                return result;
            }
            diagnostic.report(self);
        }
        // The first retry also supplies the old native shadow digest verdict.
        if matches!(self, Self::NativeCopy) {
            record_shadow(shadow_ok);
        }
        self.record_retry(result.is_ok());
        result
    }

    /// The last attempt holds MEM, which every mapping change takes before it bumps MAP_GEN
    /// (mem.rs), so no mapping change can land between this attempt's generation sample and its
    /// checks. Mapping changes come in bursts, and two fresh attempts can both go stale inside
    /// one (C2S.p3a.24). MEM is not reentrant: no capture site runs with MEM held (every site
    /// starts in the game's sceAgcCreateShader, hle/libs/agc.rs), and the read takes no other
    /// lock. The guard drops before the result is reported.
    #[cold]
    fn final_attempt<T, E>(self, read: impl FnOnce(&mut CaptureReader) -> Result<T, E>) -> Result<T, CaptureReadError<E>> {
        let held = crate::mem::MEM.lock();
        let start = std::time::Instant::now();
        let result = self.attempt(read);
        let hold = start.elapsed();
        drop(held);
        with_diagnostics(|d| d.record_final_hold(hold));
        result
    }

    fn record_retry(self, ok: bool) {
        with_diagnostics(|d| {
            let counters = if ok { &d.retry_ok } else { &d.retry_fail };
            counters[self as usize].fetch_add(1, Relaxed);
        });
    }

    #[cold]
    fn refused(self, addr: u64, len: usize, map: u64, refusal: &CopyRefusal) {
        #[cfg(test)]
        BEFORE_COPY_REFUSAL.with(|hook| {
            if let Some(before_refusal) = hook.borrow_mut().as_mut() {
                before_refusal();
            }
        });
        if with_diagnostics(|d| d.record_refusal(self, refusal.cause)) {
            crate::info!("{}", self.refusal_line(addr, len, map, refusal));
        }
    }

    fn refusal_line(self, addr: u64, len: usize, gen_expected: u64, refusal: &CopyRefusal) -> String {
        let site = Self::NAMES[self as usize];
        let cause = CopyRefusalCause::NAMES[refusal.cause as usize];
        let (state, protect, armed, held) = refusal.log_details(addr, len);
        let (armed, held) = (u8::from(armed), u8::from(held));
        let CopyRefusal { gen_now, err, .. } = *refusal;
        format!("A7 COPY_REFUSAL site={site} cause={cause} addr={addr:#x} len={len} gen_expected={gen_expected} gen_now={gen_now} state={state:#x} protect={protect:#x} armed={armed} held={held} err={err}")
    }
}

struct CaptureRefusal {
    addr: u64,
    len: usize,
    map: u64,
    refusal: CopyRefusal,
}

impl CaptureRefusal {
    fn is_generation(&self) -> bool {
        matches!(self.refusal.cause, CopyRefusalCause::GenEntry | CopyRefusalCause::GenMid | CopyRefusalCause::GenPost)
    }

    fn report(&self, site: CopySite) {
        site.refused(self.addr, self.len, self.map, &self.refusal);
    }
}

enum CaptureReadError<E> {
    Refused { diagnostic: CaptureRefusal, error: E, retried: bool },
    Invalid(E),
}

/// What the header record is read through: the live capture's checked copy of guest memory (`CaptureReader`), or a saved
/// frame's own memory (`saved_header_with`).
pub(crate) trait MemRead {
    /// Fills `out` from `addr`, or None when any byte of it cannot be read.
    fn read(&mut self, addr: u64, out: &mut [u8]) -> Option<()>;
}

impl MemRead for CaptureReader {
    fn read(&mut self, addr: u64, bytes: &mut [u8]) -> Option<()> {
        CaptureReader::read(self, addr, bytes)
    }
}

struct CaptureReader {
    #[cfg(test)]
    site: CopySite,
    map: u64,
    diagnostic: Option<CaptureRefusal>,
}

impl CaptureReader {
    fn read(&mut self, addr: u64, bytes: &mut [u8]) -> Option<()> {
        #[cfg(test)]
        let (addr, map) = BEFORE_CAPTURE_READ.with(|hook| {
            hook.borrow_mut().as_mut().map_or((addr, self.map), |read| read(self.site, addr, self.map))
        });
        #[cfg(not(test))]
        let map = self.map;
        match copy_checked_reason(addr, bytes, map) {
            Ok(()) => Some(()),
            Err(refusal) => {
                self.diagnostic = Some(CaptureRefusal { addr, len: bytes.len(), map, refusal });
                None
            }
        }
    }
}

const NOT_ACCEPTED: u8 = 0;
const RETAIN: u8 = 1;
const REUSE_NONE: u8 = 2;
const DRAIN_CODE: u8 = 3;
const DRAIN_BASE: u8 = 4;

struct Diagnostics {
    copy_refusals: [[AtomicU64; 11]; 4],
    refusal_lines: [AtomicU64; 4],
    retry_ok: [AtomicU64; 4],
    retry_fail: [AtomicU64; 4],
    shadow_ok: AtomicU64,
    shadow_fail: AtomicU64,
    stamp_registration: AtomicU64,
    stamp_snapshot: AtomicU64,
    unreadable: [AtomicU64; 5],
    /// Final attempts that held MEM, and how long they held it (information for C2S.p3a.24).
    final_locked: AtomicU64,
    final_hold_total_ns: AtomicU64,
    final_hold_max_ns: AtomicU64,
}

impl Diagnostics {
    const fn new() -> Self {
        Self {
            copy_refusals: [const { [const { AtomicU64::new(0) }; 11] }; 4],
            refusal_lines: [const { AtomicU64::new(0) }; 4],
            retry_ok: [const { AtomicU64::new(0) }; 4],
            retry_fail: [const { AtomicU64::new(0) }; 4],
            shadow_ok: AtomicU64::new(0),
            shadow_fail: AtomicU64::new(0),
            stamp_registration: AtomicU64::new(0),
            stamp_snapshot: AtomicU64::new(0),
            unreadable: [const { AtomicU64::new(0) }; 5],
            final_locked: AtomicU64::new(0),
            final_hold_total_ns: AtomicU64::new(0),
            final_hold_max_ns: AtomicU64::new(0),
        }
    }

    fn record_refusal(&self, site: CopySite, cause: CopyRefusalCause) -> bool {
        self.copy_refusals[site as usize][cause as usize].fetch_add(1, Relaxed);
        self.refusal_lines[site as usize].fetch_add(1, Relaxed) < 8
    }

    fn copy_row(&self, site: CopySite) -> String {
        use std::fmt::Write as _;
        let mut row = format!("A7 COPY_REFUSALS site={}", CopySite::NAMES[site as usize]);
        for (name, count) in CopyRefusalCause::NAMES.iter().zip(&self.copy_refusals[site as usize]) {
            write!(&mut row, " {name}={}", count.load(Relaxed)).unwrap();
        }
        if matches!(site, CopySite::NativeCopy) {
            write!(&mut row, " shadow_ok={} shadow_fail={}", self.shadow_ok.load(Relaxed), self.shadow_fail.load(Relaxed)).unwrap();
        }
        write!(&mut row, " retry_ok={} retry_fail={}",
            self.retry_ok[site as usize].load(Relaxed), self.retry_fail[site as usize].load(Relaxed)).unwrap();
        row
    }

    fn rows(&self) -> [String; 6] {
        let [native, registration, fallback, snapshot] = CopySite::ALL.map(|site| self.copy_row(site));
        let stamps = format!("A7 STAMP_UNREADABLE registration={} snapshot={}",
            self.stamp_registration.load(Relaxed), self.stamp_snapshot.load(Relaxed));
        let [not_accepted, retain, reuse_none, drain_code, drain_base] = self.unreadable.each_ref().map(|n| n.load(Relaxed));
        let total = not_accepted + retain + reuse_none + drain_code + drain_base;
        let draws = format!("A7 UNREADABLE_DRAWS not_accepted={not_accepted} retain={retain} reuse_none={reuse_none} drain_code={drain_code} drain_base={drain_base} total={total}");
        [native, registration, fallback, snapshot, stamps, draws]
    }

    fn record_final_hold(&self, held: std::time::Duration) {
        let ns = u64::try_from(held.as_nanos()).unwrap_or(u64::MAX);
        self.final_locked.fetch_add(1, Relaxed);
        self.final_hold_total_ns.fetch_add(ns, Relaxed);
        self.final_hold_max_ns.fetch_max(ns, Relaxed);
    }

    /// Information: how often a mapping change could have waited on a capture read, and for how
    /// long at most.
    fn final_lock_row(&self) -> String {
        format!("A7 FINAL_LOCK count={} hold_total_us={} hold_max_us={}", self.final_locked.load(Relaxed),
            self.final_hold_total_ns.load(Relaxed) / 1000, self.final_hold_max_ns.load(Relaxed) / 1000)
    }
}

#[cfg(not(test))]
static A7_DIAGNOSTICS: Diagnostics = Diagnostics::new();

#[cfg(test)]
thread_local! {
    // Keep counter assertions independent of other capture fixtures.
    static A7_DIAGNOSTICS: Diagnostics = const { Diagnostics::new() };
}

fn with_diagnostics<T>(f: impl FnOnce(&Diagnostics) -> T) -> T {
    #[cfg(not(test))]
    return f(&A7_DIAGNOSTICS);
    #[cfg(test)]
    A7_DIAGNOSTICS.with(f)
}

#[cold]
fn unreadable(origin: u8, draws: u64) {
    with_diagnostics(|d| d.unreadable[usize::from(origin)].fetch_add(draws, Relaxed));
}

struct Request {
    path: PathBuf,
    existing: PathBuf,
    default_store: PathBuf,
    misses_only: bool,
    activated: OnceLock<()>,
}

#[cfg(test)]
thread_local! {
    static TEST_CAPTURE: Cell<Option<&'static Capture>> = const { Cell::new(None) };
    static TEST_CAPTURE_PAUSED: Cell<bool> = const { Cell::new(false) };
    static BEFORE_NATIVE_COPY: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
    static BEFORE_SHADOW_COPY: std::cell::RefCell<Option<Box<dyn FnOnce()>>> = const { std::cell::RefCell::new(None) };
    static BEFORE_COPY_REFUSAL: std::cell::RefCell<Option<Box<dyn FnMut()>>> = const { std::cell::RefCell::new(None) };
    static BEFORE_CAPTURE_READ: std::cell::RefCell<Option<Box<dyn FnMut(CopySite, u64, u64) -> (u64, u64)>>> =
        const { std::cell::RefCell::new(None) };
}

/// Select the capture-capable loops even when capture will activate later.
pub(in crate::gpu) fn requested_at_startup() -> bool {
    REQUEST.get().is_some() || super::super::spotcap::requested()
}

/// None for a boot without capture. A configured session can pause and resume.
#[inline]
pub(crate) fn registration_capture() -> Option<bool> {
    #[cfg(test)]
    if TEST_CAPTURE.with(Cell::get).is_some() {
        return Some(!TEST_CAPTURE_PAUSED.with(Cell::get));
    }
    match CAPTURE_MODE.load(Relaxed) {
        NO_REQUEST => None,
        ARMED => Some(crate::gpu::tune::native_pass() != 0),
        SPOT_ARMED => Some(true),
        _ => Some(false),
    }
}

#[inline(always)]
pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    if TEST_CAPTURE.with(Cell::get).is_some() {
        return !TEST_CAPTURE_PAUSED.with(Cell::get);
    }
    match CAPTURE_MODE.load(Relaxed) {
        ARMED => crate::gpu::tune::native_pass() != 0,
        SPOT_ARMED => true,
        _ => false,
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DropReason {
    Busy = 0,
    Cap = 1,
    Unreadable = 2,
    Missing = 3,
}

impl DropReason {
    fn count(self, counts: &mut Counts, draws: u64) {
        counts.dropped += draws;
        match self {
            Self::Busy => counts.busy += draws,
            Self::Cap => counts.cap += draws,
            Self::Unreadable => counts.unreadable += draws,
            Self::Missing => counts.missing += draws,
        }
    }
}

struct Flight(&'static Capture);

impl Drop for Flight {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, Release);
    }
}

impl Capture {
    fn enter() -> Option<Flight> {
        #[cfg(test)]
        if let Some(state) = TEST_CAPTURE.with(Cell::get) {
            return Self::enter_state(state);
        }
        Self::enter_state(STATE.get()?)
    }

    fn enter_state(state: &'static Self) -> Option<Flight> {
        let flight = Flight(state);
        if state.active.fetch_add(1, Acquire) & CLOSED != 0 {
            return None;
        }
        Some(flight)
    }
}

#[derive(Clone, Copy)]
struct CodeSpan {
    offset: usize,
    len: usize,
}

/// Bounded space for the original program bytes. A header reserves its own
/// slice on the first copy attempt and reuses it until verified.
struct CodeArena {
    bytes: Box<[UnsafeCell<MaybeUninit<u8>>]>,
    next: AtomicUsize,
    used: AtomicUsize,
}

enum NativeCopyError {
    Capacity,
    Changed,
    Read,
}

impl CodeArena {
    fn new(size: usize) -> Self {
        Self {
            bytes: (0..size).map(|_| UnsafeCell::new(MaybeUninit::uninit())).collect(),
            next: AtomicUsize::new(0),
            used: AtomicUsize::new(0),
        }
    }

    fn reserve(&self, len: usize) -> Option<CodeSpan> {
        let offset = self.next.fetch_add(len, Relaxed);
        if offset.checked_add(len)? > self.bytes.len() {
            return None;
        }
        self.used.fetch_add(len, Relaxed);
        Some(CodeSpan { offset, len })
    }

    fn copy(&self, span: CodeSpan, offset: usize, bytes: &[u8]) -> Option<()> {
        if offset.checked_add(bytes.len())? > span.len {
            return None;
        }
        // Only the registering thread can write its reservation.
        unsafe {
            let dst = self.bytes.as_ptr().cast::<u8>().cast_mut().add(span.offset + offset);
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        }
        Some(())
    }

    fn capture(&self, addr: u64, source: NativeSource, span: CodeSpan) -> Result<NativeRegistration, CaptureReadError<NativeCopyError>> {
        #[cfg(test)]
        if let Some(before_copy) = BEFORE_NATIVE_COPY.with(|hook| hook.borrow_mut().take()) {
            before_copy();
        }
        CopySite::NativeCopy.read_with_retry(|reader| self.copy_source(addr, source, span, reader))
    }

    fn copy_source(&self, addr: u64, source: NativeSource, span: CodeSpan, reader: &mut CaptureReader) -> Result<NativeRegistration, NativeCopyError> {
        let mut block = [0u8; 4096];
        let mut digest = Fnv::new();
        let mut offset = 0;
        while offset < source.len {
            let bytes = &mut block[..(source.len - offset).min(4096)];
            reader.read(addr + offset as u64, bytes).ok_or(NativeCopyError::Read)?;
            self.copy(span, offset, bytes).ok_or(NativeCopyError::Capacity)?;
            digest.bytes(bytes);
            offset += bytes.len();
        }
        if digest.finish() != source.code_hash {
            return Err(NativeCopyError::Changed);
        }
        // A retry can reuse a larger reservation. Publish only the bytes copied.
        Ok(NativeRegistration { stage: source.stage, code: CodeSpan { len: offset, ..span } })
    }

    fn matches(&self, span: CodeSpan, words: &[u32]) -> bool {
        let len = std::mem::size_of_val(words);
        if len > span.len {
            return false;
        }
        // The completed reservation is immutable and published with Header.
        let bytes = unsafe { std::slice::from_raw_parts(self.bytes.as_ptr().cast::<u8>().add(span.offset), len) };
        bytes.chunks_exact(4).zip(words).all(|(bytes, word)| bytes == word.to_le_bytes())
    }
}

#[cold]
fn count_shadow_copy(addr: u64, source: NativeSource) {
    #[cfg(test)]
    if let Some(before_copy) = BEFORE_SHADOW_COPY.with(|hook| hook.borrow_mut().take()) {
        before_copy();
    }
    // Restart the digest at the beginning of the source using only scratch space.
    let mut block = [0u8; 4096];
    let matches = 'shadow: {
        let map = crate::mem::MAP_GEN.load(Acquire);
        let mut digest = Fnv::new();
        let block_len = block.len();
        for offset in (0..source.len).step_by(block_len) {
            let bytes = &mut block[..(source.len - offset).min(block_len)];
            if copy_checked_reason(addr + offset as u64, bytes, map).is_err() {
                break 'shadow false;
            }
            digest.bytes(bytes);
        }
        digest.finish() == source.code_hash
    };
    record_shadow(matches);
}

fn record_shadow(matches: bool) {
    with_diagnostics(|d| {
        let count = if matches { &d.shadow_ok } else { &d.shadow_fail };
        count.fetch_add(1, Relaxed);
    });
}

#[derive(Clone, Copy)]
struct NativeRegistration {
    stage: RegisteredStage,
    code: CodeSpan,
}

#[derive(Clone, Copy)]
struct NativeSource {
    stage: RegisteredStage,
    len: usize,
    code_hash: u64,
}

#[derive(Clone, Copy)]
struct RegisteredSource {
    code: u64,
    content: u64,
    native: Result<NativeSource, Unformed>,
}

/// The pre-relocation fingerprint and the optional native witness source.
#[derive(Clone, Copy)]
pub(crate) struct Registration(Result<RegisteredSource, DropReason>);

impl Registration {
    pub(crate) fn stage(&self) -> Option<Result<RegisteredStage, Unformed>> {
        self.0.as_ref().ok().map(|source| source.native.map(|native| native.stage))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct HeaderStamp {
    content: u64,
    refused: Option<DropReason>,
}

/// A program's registered content identity and publication outcome.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) struct ProgramStamp(Result<HeaderStamp, DropReason>);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct HeaderReceipt {
    key: HeaderKey,
    refused: Option<DropReason>,
}

impl HeaderReceipt {
    fn seed(self) -> u64 {
        combine_hash(header_seed(self.key), self.refused.map_or(0, |reason| reason as u64 + 1))
    }
}

struct NativeWitness {
    state: AtomicU8,
    span: UnsafeCell<Option<CodeSpan>>,
    verified: UnsafeCell<MaybeUninit<NativeRegistration>>,
    original: Unformed,
}

// The copying state gives one writer access to the reservation. A verified
// result is published with a release store and stays immutable.
unsafe impl Sync for NativeWitness {}

impl NativeWitness {
    const IDLE: u8 = 0;
    const COPYING: u8 = 1;
    const VERIFIED: u8 = 2;
    const READ_FAILED: u8 = 3;
    const CODE_CHANGED: u8 = 4;
    const FULL: u8 = 5;

    fn new(original: Unformed) -> Self {
        Self {
            state: AtomicU8::new(Self::IDLE), span: UnsafeCell::new(None),
            verified: UnsafeCell::new(MaybeUninit::uninit()), original,
        }
    }

    fn offer(&self, arena: &CodeArena, addr: u64, source: NativeSource) {
        let state = self.state.load(Relaxed);
        if matches!(state, Self::COPYING | Self::VERIFIED | Self::FULL)
            || self.state.compare_exchange(state, Self::COPYING, Acquire, Relaxed).is_err()
        {
            return;
        }
        // Only the claimed writer can access the reservation or fill its bytes.
        let span = unsafe { &mut *self.span.get() };
        if span.is_none() {
            *span = arena.reserve(source.len);
        }
        let result = span.ok_or(CaptureReadError::Invalid(NativeCopyError::Capacity))
            .and_then(|span| arena.capture(addr, source, span));
        let state = match &result {
            Ok(verified) => {
                unsafe { (*self.verified.get()).write(*verified) };
                Self::VERIFIED
            }
            Err(CaptureReadError::Invalid(NativeCopyError::Capacity)) => Self::FULL,
            Err(CaptureReadError::Invalid(NativeCopyError::Changed)) => Self::CODE_CHANGED,
            Err(CaptureReadError::Invalid(NativeCopyError::Read) | CaptureReadError::Refused { .. }) => Self::READ_FAILED,
        };
        self.state.store(state, Release);
        // A registration can retry as soon as READ_FAILED is published.
        if let Err(CaptureReadError::Refused { diagnostic, retried, .. }) = result {
            diagnostic.report(CopySite::NativeCopy);
            if retried {
                record_shadow(false);
                CopySite::NativeCopy.record_retry(false);
            } else {
                count_shadow_copy(addr, source);
            }
        }
    }

    fn get(&self) -> Result<NativeRegistration, Unformed> {
        match self.state.load(Acquire) {
            Self::VERIFIED => Ok(unsafe { *(*self.verified.get()).assume_init_ref() }),
            Self::CODE_CHANGED => Err(Unformed::CodeChanged),
            Self::READ_FAILED => Err(Unformed::RegisteredBytes),
            Self::FULL => Err(Unformed::CodeCapacity),
            _ => Err(self.original),
        }
    }
}

/// A saved frame (no game, lane F1): the header record of the shader object at `h`, read from the guest
/// range the replay mapped, as `shader_created` reads it from the game after relocation. `program_lo` is the
/// stage's program register (0xC8 for an NGG stage, 0x8 for a pixel stage).
pub(crate) fn saved_header(h: u64, program_lo: u32) -> Option<Vec<u8>> {
    Header::snapshot(h, program_lo).map(|header| header.bytes[..header.len].to_vec())
}

/// `saved_header` over the memory `reader` reads (a saved frame's host, no mapped copy of it): the same record from the same
/// layout code (`Header::read`). None when any byte the record is made of cannot be read.
pub(crate) fn saved_header_with(h: u64, program_lo: u32, reader: &mut impl MemRead) -> Option<Vec<u8>> {
    Header::read(h, program_lo, reader).ok().map(|header| header.bytes[..header.len].to_vec())
}

/// Immutable header for a stage selected by the ordered command reader.
/// The reader carries the registration number with the selected program.
#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct CapturedStageRegistration {
    pub(crate) number: u64,
    pub(crate) stage: StageRegistrationCapture,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct StageRegistrationCapture {
    pub(crate) program: u64,
    pub(crate) kind: u8,
    pub(crate) object: u64,
    pub(crate) header: Arc<[u8]>,
}

impl StageRegistrationCapture {
    pub(crate) fn read(
        program: u64, kind: u8, header: u64, reader: &mut impl MemRead,
    ) -> Result<Self, &'static str> {
        if program == 0 || header == 0 || !matches!(kind, 1 | 2 | 6) {
            return Err("stage_registration_unproven");
        }
        let program_lo = crate::hle::libs::agc::shader::program_register(kind)
            .ok_or("stage_registration_unproven")?;
        let record = Header::read_checked(header, program_lo, Some((kind, program)), reader)?;
        Ok(Self { program, kind, object: header, header: Arc::from(&record.bytes[..record.len]) })
    }

    /// Capture the event's object after relocation, before taking the lock
    /// that orders registration publication. Issue uses the published receipt.
    pub(crate) fn at_registration(program: u64, kind: u8, header: u64) -> Result<Self, &'static str> {
        CopySite::HeaderSnapshot.read_with_retry(|reader| {
            Self::read(program, kind, header, reader)
        }).map_err(|error| match error {
            CaptureReadError::Invalid(name) | CaptureReadError::Refused { error: name, .. } => name,
        })
    }

    /// Attach the publication order without reading guest memory under the registry lock.
    pub(crate) fn publish(self, number: u64) -> Result<CapturedStageRegistration, &'static str> {
        if number == 0 {
            return Err("stage_registration_unproven");
        }
        Ok(CapturedStageRegistration { number, stage: self })
    }
}

/// A saved frame (no game, lane F2): the registration of the compute shader object at `h` (program `addr`,
/// `size` code bytes as the registry has them), read from the guest range the replay mapped through the same
/// reader the live registration uses (`compute_registered`).
pub(crate) fn saved_compute(addr: u64, h: u64, size: usize) -> Result<ComputeCapture, ComputeRefusal> {
    read_compute_registration(addr, h, compute_store::REG_PGM_LO, size)
}

struct Header {
    len: usize,
    hash: u64,
    bytes: [u8; MAX_HEADER_BYTES],
    native: NativeWitness,
}

impl Header {
    fn snapshot(h: u64, program_lo: u32) -> Option<Self> {
        CopySite::HeaderSnapshot.read_with_retry(|reader| Self::read(h, program_lo, reader)).ok()
    }

    fn read(h: u64, program_lo: u32, reader: &mut impl MemRead) -> Result<Self, ()> {
        Self::read_checked(h, program_lo, None, reader).map_err(|_| ())
    }

    fn read_checked(
        h: u64, program_lo: u32, expected: Option<(u8, u64)>, reader: &mut impl MemRead,
    ) -> Result<Self, &'static str> {
        use crate::hle::libs::agc::shader::{CX_REGS, NUM_CX, NUM_SH, SH_REGS, TYPE};
        const UNREADABLE: &str = "stage_registration_header_unreadable";
        let field_at = |offset| h.checked_add(offset).ok_or(UNREADABLE);
        let mut data = Self {
            len: 0x1e, hash: 0, bytes: [0; MAX_HEADER_BYTES], native: NativeWitness::new(Unformed::RegisteredBytes),
        };
        reader.read(field_at(0x40)?, &mut data.bytes[..data.len]).ok_or(UNREADABLE)?;
        let cx = usize::from(data.bytes[(NUM_CX - 0x40) as usize]);
        let sh = usize::from(data.bytes[(NUM_SH - 0x40) as usize]);
        for (field, count) in [(CX_REGS, cx), (SH_REGS, sh)] {
            if count != 0 {
                let mut ptr = [0; 8];
                reader.read(field_at(field)?, &mut ptr).ok_or(UNREADABLE)?;
                let end = data.len + count * 8;
                reader.read(u64::from_le_bytes(ptr), &mut data.bytes[data.len..end]).ok_or(UNREADABLE)?;
                data.len = end;
            }
        }
        if let Some((kind, program)) = expected {
            if data.bytes[(TYPE - 0x40) as usize] != kind {
                return Err("stage_registration_kind_differs");
            }
            let pairs = data.bytes[0x1e + 8 * cx..data.len].chunks_exact(8);
            let word = |bytes: &[u8]| u32::from_le_bytes(bytes.try_into().unwrap());
            let mut addresses = pairs.clone().zip(pairs.skip(1)).filter_map(|(lo, hi)| {
                (word(&lo[..4]) == program_lo && word(&hi[..4]) == program_lo + 1)
                    .then(|| (u64::from(word(&lo[4..])) << 8) | (u64::from(word(&hi[4..]) & 0xff) << 40))
            });
            if addresses.next() != Some(program) || addresses.next().is_some() {
                return Err("shader_header_program_differs");
            }
        }
        normalize_header(&mut data.bytes[..data.len], cx, program_lo).ok_or(UNREADABLE)?;
        data.len = read_semantics(h, &mut data.bytes, data.len, reader).map_err(|_| UNREADABLE)?;
        data.hash = checksum(&data.bytes[..data.len]);
        Ok(data)
    }
}

/// Record P004: append the stage's semantic words after its register pairs, the PS
/// input array (count u32 at H+0x50, pointer H+0x30) or the VS/GS output array (count
/// u16 at H+0x56, pointer H+0x38), as the game's interpolant-mapping call reads them.
/// The array must lie inside the header's declared extent (u32 at H+0x40). Runs after
/// relocation, so the pointer is absolute. Other stages and empty arrays add nothing.
fn read_semantics(h: u64, bytes: &mut [u8], len: usize, reader: &mut impl MemRead) -> Result<usize, ()> {
    use crate::hle::libs::agc::shader::{INPUT_SEMANTICS, OUTPUT_SEMANTICS, TYPE};
    let at = |offset: u64| (offset - 0x40) as usize;
    let (count, field) = match bytes[at(TYPE)] {
        1 => (u32::from_le_bytes(bytes[at(0x50)..at(0x54)].try_into().unwrap()) as usize, INPUT_SEMANTICS),
        2 | 6 => (usize::from(u16::from_le_bytes(bytes[at(0x56)..at(0x58)].try_into().unwrap())), OUTPUT_SEMANTICS),
        _ => return Ok(len),
    };
    if count == 0 {
        return Ok(len);
    }
    if count > super::store::MAX_SEMANTICS {
        return Err(());
    }
    let mut ptr = [0; 8];
    reader.read(h.checked_add(field).ok_or(())?, &mut ptr).ok_or(())?;
    let ptr = u64::from_le_bytes(ptr);
    let extent = u64::from(u32::from_le_bytes(bytes[..4].try_into().unwrap()));
    let end = ptr.checked_add(4 * count as u64).ok_or(())?;
    if ptr < h || end > h.checked_add(extent).ok_or(())? {
        return Err(());
    }
    let out = len + 4 * count;
    reader.read(ptr, bytes.get_mut(len..out).ok_or(())?).ok_or(())?;
    Ok(out)
}

/// The stage (1 pixel, 2 vertex) of a saved header whose record carries semantic
/// words after its register pairs, else None. Gates the A7 SEMANTICS row.
fn semantic_stage(bytes: &[u8]) -> Option<u8> {
    let stage = *bytes.get(0x1a)?;
    if !matches!(stage, 1 | 2 | 6) {
        return None;
    }
    let pairs = usize::from(*bytes.get(0x1b)?) + usize::from(*bytes.get(0x1c)?);
    (bytes.len() > 0x1e + 8 * pairs).then_some(stage)
}

/// A second, independent checked read of the stage's semantic array straight from
/// game memory (count, array pointer, then the words), not from the saved record.
/// Returns the count if it could be read, and the words if the whole read succeeded.
fn reread_semantics(h: u64, stage: u8) -> (Option<usize>, Option<Vec<u32>>) {
    use crate::hle::libs::agc::shader::{INPUT_SEMANTICS, OUTPUT_SEMANTICS};
    let mut count = None;
    let words = CopySite::HeaderSnapshot.read_with_retry(|reader| -> Result<Vec<u32>, ()> {
        count = None;
        let (n, field) = if stage == 1 {
            let mut raw = [0; 4];
            reader.read(h + 0x50, &mut raw).ok_or(())?;
            (u32::from_le_bytes(raw) as usize, INPUT_SEMANTICS)
        } else {
            let mut raw = [0; 2];
            reader.read(h + 0x56, &mut raw).ok_or(())?;
            (usize::from(u16::from_le_bytes(raw)), OUTPUT_SEMANTICS)
        };
        count = Some(n);
        if n > super::store::MAX_SEMANTICS {
            return Err(());
        }
        let mut ptr = [0; 8];
        reader.read(h + field, &mut ptr).ok_or(())?;
        let ptr = u64::from_le_bytes(ptr);
        // The same bound read_semantics applies: the array lies inside the extent (u32 at H+0x40).
        let mut extent = [0; 4];
        reader.read(h + 0x40, &mut extent).ok_or(())?;
        let end = ptr.checked_add(4 * n as u64).ok_or(())?;
        if ptr < h || end > h.checked_add(u64::from(u32::from_le_bytes(extent))).ok_or(())? {
            return Err(());
        }
        let mut raw = vec![0; 4 * n];
        reader.read(ptr, &mut raw).ok_or(())?;
        Ok(raw.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect())
    });
    (count, words.ok())
}

/// Row A7 SEMANTICS (one per newly inserted header with a nonempty array). `count`
/// and `words` come from the second read; `None` prints `unreadable`.
fn semantics_row(addr: u64, h: u64, stage: u8, count: Option<usize>, hash: u64, words: Option<&[u32]>) -> String {
    let count = count.map_or_else(|| "unreadable".to_string(), |n| n.to_string());
    let words = words.map_or_else(
        || "unreadable".to_string(),
        |words| words.iter().map(|w| format!("{w:08x}")).collect::<Vec<_>>().join(","),
    );
    format!("A7 SEMANTICS addr={addr:#x} header={h:#x} stage={stage} count={count} header_hash={hash:016x} words={words}")
}

/// A writer either publishes an immutable cell or releases it unused.
/// Readers never wait for a writer.
struct Publish<K, V> {
    status: AtomicU8,
    row: UnsafeCell<MaybeUninit<(K, V)>>,
}

// Publication uses a release store, and all reads of row follow an acquire.
unsafe impl<K: Send + Sync, V: Send + Sync> Sync for Publish<K, V> {}

#[derive(Default)]
struct ProbeStats {
    max: AtomicUsize,
    full: AtomicU64,
}

impl ProbeStats {
    fn observe(&self, probes: usize) {
        if probes > self.max.load(Relaxed) {
            self.max.fetch_max(probes, Relaxed);
        }
    }

    fn finish<T>(&self, probes: usize, result: Result<T, DropReason>) -> Result<T, DropReason> {
        self.observe(probes);
        if matches!(result, Err(DropReason::Cap)) {
            self.full.fetch_add(1, Relaxed);
        }
        result
    }
}

pub(super) struct Table<K, V> {
    cells: Box<[Publish<K, V>]>,
    inserts: ProbeStats,
    finds: ProbeStats,
}

impl<K: Copy + Eq, V> Table<K, V> {
    pub(super) fn new(size: usize) -> Self {
        Self {
            cells: (0..size).map(|_| Publish {
                status: AtomicU8::new(0),
                row: UnsafeCell::new(MaybeUninit::uninit()),
            }).collect(),
            inserts: ProbeStats::default(),
            finds: ProbeStats::default(),
        }
    }

    pub(super) fn used(&self) -> usize {
        self.cells.iter().filter(|cell| cell.status.load(Relaxed) == 2).count()
    }

    pub(super) fn full(&self) -> u64 {
        self.inserts.full.load(Relaxed) + self.finds.full.load(Relaxed)
    }

    pub(super) fn max_probe(&self) -> usize {
        self.inserts.max.load(Relaxed).max(self.finds.max.load(Relaxed))
    }

    fn find(&self, key: K, hash: usize) -> Result<&V, DropReason> {
        self.find_with(key, hash, |probes, result| self.finds.finish(probes, result.map(|(_, value)| value)))
    }

    pub(super) fn find_unmetered(&self, key: K, hash: usize) -> Result<&V, DropReason> {
        self.find_index_unmetered(key, hash).map(|(_, value)| value)
    }

    pub(super) fn find_index_unmetered(&self, key: K, hash: usize) -> Result<(usize, &V), DropReason> {
        self.find_with(key, hash, |_, result| result)
    }

    pub(super) fn at_unmetered(&self, index: usize) -> Option<&V> {
        let cell = self.cells.get(index)?;
        if cell.status.load(Acquire) != 2 { return None; }
        // A published address slot is immutable, including the location of its head.
        Some(&unsafe { (*cell.row.get()).assume_init_ref() }.1)
    }

    fn find_with<'a, T>(
        &'a self, key: K, hash: usize, finish: impl FnOnce(usize, Result<(usize, &'a V), DropReason>) -> T,
    ) -> T {
        let limit = PROBE.min(self.cells.len());
        for step in 0..limit {
            let index = hash.wrapping_add(step) & (self.cells.len() - 1);
            let cell = &self.cells[index];
            let result = match cell.status.load(Acquire) {
                0 => Err(DropReason::Missing),
                1 => Err(DropReason::Busy),
                _ => {
                    let (stored, data) = unsafe { (*cell.row.get()).assume_init_ref() };
                    if *stored != key {
                        continue;
                    }
                    Ok((index, data))
                }
            };
            return finish(step + 1, result);
        }
        finish(limit, Err(DropReason::Cap))
    }

    fn insert(&self, key: K, hash: usize, value: V) -> Result<(), DropReason> {
        self.retain(key, hash, || value).map(|_| ())
    }

    pub(super) fn retain(&self, key: K, hash: usize, value: impl FnOnce() -> V) -> Result<&V, DropReason> {
        self.try_retain(key, hash, || Ok(value()))
    }

    fn try_retain(&self, key: K, hash: usize, value: impl FnOnce() -> Result<V, DropReason>) -> Result<&V, DropReason> {
        let limit = PROBE.min(self.cells.len());
        for step in 0..limit {
            let cell = &self.cells[hash.wrapping_add(step) & (self.cells.len() - 1)];
            let mut status = cell.status.load(Acquire);
            if status == 0 {
                match cell.status.compare_exchange(0, 1, Acquire, Acquire) {
                    Ok(_) => {
                        let value = match value() {
                            Ok(value) => value,
                            Err(reason) => {
                                // Other probes stop at writing cells. Releasing an
                                // unpublished cell cannot hide another published row.
                                cell.status.store(0, Release);
                                return self.inserts.finish(step + 1, Err(reason));
                            }
                        };
                        let (_, retained) = unsafe { (*cell.row.get()).write((key, value)) };
                        let retained = &*retained;
                        cell.status.store(2, Release);
                        return self.inserts.finish(step + 1, Ok(retained));
                    }
                    Err(published) => status = published,
                }
            }
            let result = match status {
                1 => Err(DropReason::Busy),
                _ => {
                    let (stored, retained) = unsafe { (*cell.row.get()).assume_init_ref() };
                    if *stored != key {
                        continue;
                    }
                    Ok(retained)
                }
            };
            return self.inserts.finish(step + 1, result);
        }
        self.inserts.finish(limit, Err(DropReason::Cap))
    }
}

type Translation = Arc<Translated>;
// Program address and fingerprint of the registered header and code.
type HeaderKey = (u64, u64);
// Index cells publish row numbers only after their header is initialized.
struct HeaderIndex {
    index: Table<HeaderKey, u32>,
    rows: Box<[UnsafeCell<MaybeUninit<Header>>]>,
    claimed: AtomicUsize,
}

// Each index writer owns a unique row. Index publication makes the row
// readable, and rows are never reused during capture.
unsafe impl Sync for HeaderIndex {}

impl HeaderIndex {
    fn new(cells: usize, rows: usize) -> Self {
        Self {
            index: Table::new(cells),
            rows: (0..rows).map(|_| UnsafeCell::new(MaybeUninit::uninit())).collect(),
            claimed: AtomicUsize::new(0),
        }
    }

    fn used(&self) -> usize {
        self.claimed.load(Relaxed).min(self.rows.len())
    }

    fn row(&self, row: u32) -> &Header {
        // The caller acquired the corresponding published index cell.
        unsafe { (*self.rows[row as usize].get()).assume_init_ref() }
    }

    fn find(&self, key: HeaderKey, hash: usize) -> Result<&Header, DropReason> {
        self.index.find(key, hash).map(|&row| self.row(row))
    }

    fn retain(
        &self, key: HeaderKey, hash: usize, header: impl FnOnce() -> Header,
        report_full: impl FnOnce(std::fmt::Arguments<'_>),
    ) -> Result<&Header, DropReason> {
        let mut row_full = false;
        let found = self.index.try_retain(key, hash, || {
            let row = self.claimed.fetch_add(1, Relaxed);
            let Some(cell) = self.rows.get(row) else {
                row_full = true;
                return Err(DropReason::Cap);
            };
            // This row belongs to this writer until the index publishes it.
            unsafe { (*cell.get()).write(header()) };
            Ok(row as u32)
        });
        if matches!(found, Err(DropReason::Cap)) && !row_full {
            let (addr, content) = key;
            let probes = PROBE.min(self.index.cells.len());
            report_full(format_args!(
                "A7 HEADER_FULL addr={addr:#x} content={content:#x} probes={probes} fill={}/{}",
                self.used(), self.rows.len(),
            ));
        }
        found.map(|&row| self.row(row))
    }
}

// The decode's code hash also distinguishes edited code at the same address.
type AssociationKey = (HeaderKey, u64);

// The stable key keeps repeated cold decodes and workers from filling an
// append-only pointer map. A separate outcome can retain its own refusal.
#[derive(Clone, Copy, Eq, PartialEq)]
struct DecodeKey {
    addr: u64,
    code: u64,
    stamp: ProgramStamp,
}

impl DecodeKey {
    fn hash(self) -> usize {
        let stamp = match self.stamp.0 {
            Ok(stamp) => HeaderReceipt { key: (self.addr, stamp.content), refused: stamp.refused }.seed(),
            Err(reason) => combine_hash(self.addr, reason as u64),
        };
        mix(combine_hash(stamp, self.code))
    }
}

fn draw_stage<T>(kind: u8, capture: impl FnOnce() -> T) -> Option<T> {
    matches!(kind, 1 | 2 | 6).then(capture)
}

struct Capture {
    path: PathBuf,
    boot_cache: PathBuf,
    shutdown_owner: AtomicBool,
    retain_code: AtomicU64,
    retained: Table<RetainedKey, RetainedPair>,
    header_events: AtomicU64,
    headers: HeaderIndex,
    native_code: CodeArena,
    association_events: AtomicU64,
    associations: Table<AssociationKey, ()>,
    decoded: Table<DecodeKey, Instructions>,
    decode_stamps: Table<usize, ProgramStamp>,
    shards: Box<[UnsafeCell<Shard>]>,
    next_shard: AtomicUsize,
    active: AtomicU64,
    overflow: AtomicBool,
    misses_only: bool,
}

// Each recording thread claims a different shard. The drain exclusively reads
// the shards after closing admission and observing that all flights ended.
unsafe impl Sync for Capture {}

struct Shard {
    counts: Box<[Option<(Family, Counts)>]>,
    pairs: Box<[Option<(PairKey, Sample)>]>,
    counts_probe: ProbeStats,
    pairs_probe: ProbeStats,
}

impl Shard {
    fn new() -> Self {
        Self {
            counts: (0..FAMILIES).map(|_| None).collect(),
            pairs: (0..PAIRS).map(|_| None).collect(),
            counts_probe: ProbeStats::default(),
            pairs_probe: ProbeStats::default(),
        }
    }

    fn record_counts(&mut self, family: Family, outcome: Result<(), DropReason>, origin: u8) -> bool {
        let Ok(at) = slot(&self.counts, family, family_hash(family), &self.counts_probe) else {
            return false;
        };
        let (_, counts) = self.counts[at].get_or_insert((family, Counts {
            draws: 0, recorded: 0, dropped: 0, busy: 0, cap: 0, unreadable: 0, missing: 0,
        }));
        counts.draws += 1;
        match outcome {
            Ok(()) => counts.recorded += 1,
            Err(reason) => {
                reason.count(counts, 1);
                if reason == DropReason::Unreadable {
                    unreadable(origin, 1);
                }
            }
        }
        true
    }
}

fn slot<K: Eq, V>(
    table: &[Option<(K, V)>], key: K, hash: usize, stats: &ProbeStats,
) -> Result<usize, DropReason> {
    let limit = PROBE.min(table.len());
    for step in 0..limit {
        let at = hash.wrapping_add(step) & (table.len() - 1);
        if table[at].as_ref().is_none_or(|(found, _)| *found == key) {
            return stats.finish(step + 1, Ok(at));
        }
    }
    stats.finish(limit, Err(DropReason::Cap))
}

pub(super) fn mix(n: u64) -> usize {
    let n = (n ^ (n >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    let n = (n ^ (n >> 27)).wrapping_mul(0x94d049bb133111eb);
    (n ^ (n >> 31)) as usize
}

fn family_hash(Family(address, index): Family) -> usize {
    mix(address ^ (index as u64).rotate_left(32))
}

fn combine_hash(seed: u64, field: u64) -> u64 {
    (seed.rotate_left(17) ^ field).wrapping_mul(0x9e3779b97f4a7c15).rotate_left(27)
}

fn header_seed((addr, content): HeaderKey) -> u64 {
    combine_hash(addr, content)
}

fn association_hash((header, decode): AssociationKey) -> usize {
    mix(combine_hash(header_seed(header), decode))
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct StageKey {
    header: HeaderReceipt,
    code: u64,
    translation: usize,
}

fn stage_seed(key: StageKey) -> u64 {
    combine_hash(combine_hash(key.header.seed(), key.code), key.translation as u64)
}

#[derive(Clone, Copy, Eq, PartialEq)]
struct PairKey {
    family: Family,
    vs: StageKey,
    ps: Option<StageKey>,
    push: bool,
}

impl PairKey {
    fn hash(self) -> usize {
        let vs = combine_hash(family_hash(self.family) as u64, stage_seed(self.vs));
        let stages = combine_hash(vs, self.ps.map_or(0, stage_seed));
        combine_hash(stages, u64::from(self.push)) as usize
    }
}

struct StageSample {
    header: HeaderReceipt,
    instructions: Instructions,
    tr: Translation,
    hash: u64,
}

impl StageSample {
    fn key(&self) -> StageKey {
        StageKey { header: self.header, code: self.hash, translation: Arc::as_ptr(&self.tr) as usize }
    }
}

type RetainedKey = (StageKey, Option<StageKey>, bool);

struct RetainedPair {
    vs: StageSample,
    ps: Option<StageSample>,
    push: bool,
}

/// Whether a Spot pair's program is in the store. `Yes` and `No` are only
/// printed after a lookup. A store that never loaded is `Unloaded`, and a
/// pair whose program was never captured was not looked up at all.
#[derive(Clone, Copy, Debug, Default, Eq, Ord, PartialEq, PartialOrd)]
pub(in crate::gpu::native_pass) enum StoreState {
    #[default]
    Unlooked,
    Unloaded,
    Yes,
    No,
}

impl StoreState {
    pub(in crate::gpu::native_pass) fn name(self) -> &'static str {
        match self {
            Self::Unlooked => "unlooked",
            Self::Unloaded => "unloaded",
            Self::Yes => "yes",
            Self::No => "no",
        }
    }
}

/// A published immutable pair can move with an executor between workers.
#[derive(Clone, Copy)]
pub(in crate::gpu) struct DrawPair(&'static RetainedPair);

impl DrawPair {
    pub(in crate::gpu::native_pass) fn spot_key(self) -> usize { self.0 as *const RetainedPair as usize }

    pub(in crate::gpu::native_pass) fn spot_identity(self) -> (u64, Option<u64>, Option<u64>, StoreState) {
        let p = self.0;
        let key = PairKey { family: Family(0, 0), vs: p.vs.key(), ps: p.ps.as_ref().map(StageSample::key), push: p.push };
        let captured = STATE.get().and_then(|state| program(state, &key, &Sample { pair: self, draws: 1 }).ok());
        let id = captured.as_ref().map(Program::id);
        let store = match captured.zip(id) {
            None => StoreState::Unlooked,
            Some((program, id)) => match crate::gpu::vk::try_ctx().and_then(|ctx| ctx.direct.as_ref())
                .and_then(|device| device.spot_pair_present(id, program))
            {
                None => StoreState::Unloaded,
                Some(true) => StoreState::Yes,
                Some(false) => StoreState::No,
            },
        };
        (p.vs.hash, p.ps.as_ref().map(|ps| ps.hash), id, store)
    }
}

struct Sample {
    pair: DrawPair,
    draws: u64,
}

impl Capture {
    fn bind_decode(&self, addr: u64, code: u64, stamp: ProgramStamp, insts: &Instructions) -> Result<Instructions, DropReason> {
        let key = DecodeKey { addr, code, stamp };
        let retained = self.decoded.try_retain(key, key.hash(), || {
            let ptr = Arc::as_ptr(insts) as usize;
            self.decode_stamps.insert(ptr, mix(ptr as u64), stamp)?;
            // Keep the address and its stamp valid until capture shuts down.
            Ok(insts.clone())
        })?;
        Ok(retained.clone())
    }

    fn find_association(&self, stage: &Prepared) -> Result<HeaderReceipt, DropReason> {
        let ptr = Arc::as_ptr(&stage.insts) as usize;
        let stamp = self.decode_stamps.find(ptr, mix(ptr as u64))?.0?;
        let header = (stage.addr, stamp.content);
        let key = (header, stage.code_hash);
        match self.associations.find(key, association_hash(key)) {
            Ok(_) => {}
            // A refusal while another writer was publishing must not poison a cached decode.
            Err(DropReason::Missing) => self.insert_association(key)?,
            Err(reason) => return Err(reason),
        }
        Ok(HeaderReceipt { key: header, refused: stamp.refused })
    }

    fn insert_association(&self, key: AssociationKey) -> Result<(), DropReason> {
        self.association_events.fetch_add(1, Relaxed);
        self.associations.insert(key, association_hash(key), ())
    }

    fn find_header(&self, header: HeaderKey) -> Result<&Header, DropReason> {
        self.headers.find(header, mix(header_seed(header)))
    }

    fn resolve_header(&self, receipt: HeaderReceipt) -> Result<&Header, DropReason> {
        self.find_header(receipt.key).map_err(|reason| receipt.refused.unwrap_or(reason))
    }

    fn insert_header(&self, key: HeaderKey, header: impl FnOnce() -> Header) -> Result<&Header, DropReason> {
        self.headers.retain(key, mix(header_seed(key)), header, |line| crate::warn!("{line}"))
    }

    fn retain(&'static self, vs: &Prepared, ps: Option<&Prepared>, push: bool) -> Result<DrawPair, DropReason> {
        let fits = |p: &Prepared| p.insts.last().is_some_and(|i| {
            i.pc as usize / 4 + usize::from(i.len) <= MAX_CODE_WORDS
        });
        if !fits(vs) || ps.is_some_and(|p| !fits(p)) {
            self.retain_code.fetch_add(1, Relaxed);
            return Err(DropReason::Cap);
        }
        let identity = |p: &Prepared| -> Result<StageKey, DropReason> {
            Ok(StageKey {
                header: self.find_association(p)?,
                code: p.code_hash,
                translation: Arc::as_ptr(&p.tr.0) as usize,
            })
        };
        let key = (identity(vs)?, ps.map(identity).transpose()?, push);
        let stages = combine_hash(stage_seed(key.0), key.1.map_or(0, stage_seed));
        let hash = mix(combine_hash(stages, u64::from(push)));
        let sample = |p: &Prepared, id: StageKey| StageSample {
            header: id.header, instructions: p.insts.clone(), tr: p.tr.0.clone(), hash: p.code_hash,
        };
        self.retained.retain(key, hash, || RetainedPair {
            vs: sample(vs, key.0),
            ps: ps.zip(key.1).map(|(p, id)| sample(p, id)),
            push,
        }).map(DrawPair)
    }

    fn claim_shutdown(&self) -> bool {
        !self.shutdown_owner.swap(true, AcqRel)
    }
}

thread_local! {
    static SHARD: Cell<Option<usize>> = const { Cell::new(None) };
    static CAPTURE_SCOPE: Cell<Option<CaptureState>> = const { Cell::new(None) };
}

#[derive(Clone, Copy)]
struct CaptureState {
    state: &'static Capture,
    family: Family,
    shard: usize,
    outcome: Result<(), DropReason>,
    origin: u8,
}

pub(crate) fn configure(existing: impl FnOnce() -> PathBuf, default_store: impl FnOnce() -> PathBuf, miss_input: Option<&Path>) -> Result<(), String> {
    if super::super::spotcap::requested() {
        return install_capture(PathBuf::new(), PathBuf::new(), true, SPOT_ARMED);
    }
    let Some(setting) = std::env::var_os("DS_A7_CAPTURE") else { return Ok(()) };
    if setting == "0" {
        return Ok(());
    }
    // An explicitly empty setting can use the configured store's miss input.
    let env = Some(setting).filter(|p| !p.is_empty());
    let misses_only = env.is_none();
    let Some(path) = env.as_deref().map(Path::new).or(miss_input) else { return Ok(()) };
    REQUEST.set(Request {
        path: path.into(), existing: existing(), default_store: default_store(), misses_only, activated: OnceLock::new(),
    }).map_err(|_| "capture already configured")?;
    let _ = CAPTURE_MODE.compare_exchange(NO_REQUEST, INACTIVE, Relaxed, Relaxed);
    Ok(())
}

pub(in crate::gpu) fn activate() {
    let Some(request) = REQUEST.get() else { return };
    request.activated.get_or_init(|| {
        if let Err(error) = arm(request) {
            crate::warn!("A7 capture: {error}");
        }
    });
}

fn arm(request: &Request) -> Result<(), String> {
    let boot_cache = std::path::absolute(&request.existing).map_err(|e| e.to_string())?;
    let path = independent_path(&independent_path(&request.path, &boot_cache)?, &request.default_store)?;
    if !request.misses_only && child(&path, "manifest.txt")?.exists() {
        return Err("capture needs a fresh session directory".into());
    }
    install_capture(path, boot_cache, request.misses_only, ARMED)
}

fn install_capture(path: PathBuf, boot_cache: PathBuf, misses_only: bool, mode: u8) -> Result<(), String> {
    let state = Capture {
        path,
        boot_cache,
        shutdown_owner: AtomicBool::new(false),
        retain_code: AtomicU64::new(0),
        retained: Table::new(RETAINED_PAIRS),
        header_events: AtomicU64::new(0),
        headers: HeaderIndex::new(HEADER_INDEX_CAP, HEADER_CAP),
        native_code: CodeArena::new(NATIVE_CODE_CAP),
        association_events: AtomicU64::new(0),
        associations: Table::new(ASSOCIATION_CAP),
        decoded: Table::new(DECODE_CAP),
        decode_stamps: Table::new(DECODE_CAP),
        shards: (0..if mode == SPOT_ARMED { 0 } else { SHARDS }).map(|_| UnsafeCell::new(Shard::new())).collect(),
        next_shard: AtomicUsize::new(0),
        active: AtomicU64::new(0),
        overflow: AtomicBool::new(false),
        misses_only,
    };
    STATE.set(state).map_err(|_| "capture already armed")?;
    CAPTURE_MODE.store(mode, Relaxed);
    Ok(())
}

pub(crate) fn registered_stage(kind: u8, header: u64, code: u64, stamp_store: bool) -> Option<Registration> {
    draw_stage(kind, || Registration(read_registration(header, code, stamp_store)))
}

fn read_registration(header: u64, code: u64, stamp_store: bool) -> Result<RegisteredSource, DropReason> {
    let _flight = Capture::enter().ok_or(DropReason::Busy)?;
    let native = super::store::startup::measure_registration(stamp_store, |mut hashed| {
        CopySite::Registration.read_with_retry(|reader| {
            let mut digest = Fnv::new();
            let mut len = 0;
            let stage = RegisteredStage::read_with_code(header, code,
                |addr, dst| reader.read(addr, dst), hashed.as_deref_mut(), |size, _, bytes| {
                    len = size;
                    digest.bytes(bytes);
                    Some(())
                })?;
            Ok(NativeSource { stage, len, code_hash: digest.finish() })
        })
    });

    let (native, content) = match native {
        Ok(source) => (Ok(source), source.stage.content),
        // A failed native registration can still have its own program identity.
        Err(CaptureReadError::Invalid(reason) | CaptureReadError::Refused { error: reason, .. }) => {
            let content = CopySite::RegistrationFallback.read_with_retry(|reader| {
                let mut sizes = [0; 8];
                reader.read(header + 0x40, &mut sizes).ok_or(())?;
                let header_len = u64::from(u32::from_le_bytes(sizes[..4].try_into().unwrap()));
                let code_len = u64::from(u32::from_le_bytes(sizes[4..].try_into().unwrap()));
                let header_len = if (0x60..=0x10000).contains(&header_len) { header_len } else { 0x60 };
                if !(4..=0x100000).contains(&code_len) {
                    return Err(());
                }
                let h_end = header.checked_add(header_len).ok_or(())?;
                let c_end = code.checked_add(code_len).ok_or(())?;
                content_hash(header..h_end, code..c_end, |addr, dst| reader.read(addr, dst)).ok_or(())
            }).map_err(|_| DropReason::Unreadable)?;
            (Err(reason), content)
        }
    };
    Ok(RegisteredSource { code, content: content.get(), native })
}

pub(crate) fn shader_created(addr: u64, header: u64, program_lo: u32, source: Registration) -> ProgramStamp {
    let publish = || {
        let flight = Capture::enter().ok_or(DropReason::Busy)?;
        let state = flight.0;
        state.header_events.fetch_add(1, Relaxed);
        let source = source.0.inspect_err(|reason| {
            if *reason == DropReason::Unreadable {
                with_diagnostics(|d| d.stamp_registration.fetch_add(1, Relaxed));
            }
        })?;
        let h = header;
        let mut header = Header::snapshot(header, program_lo).ok_or_else(|| {
            with_diagnostics(|d| d.stamp_snapshot.fetch_add(1, Relaxed));
            DropReason::Unreadable
        })?;
        let content = combine_hash(source.content, header.hash);
        let key = (addr, content);
        let native = if source.code == addr { source.native } else { Err(Unformed::RegisteredLayout) };
        header.native = NativeWitness::new(native.err().unwrap_or(Unformed::RegisteredBytes));
        let mut inserted = false;
        let refused = match state.insert_header(key, || {
            inserted = true;
            header
        }) {
            Ok(saved) => {
                if let Ok(native) = native {
                    saved.native.offer(&state.native_code, addr, native);
                }
                // Only a new insert prints, after publication: the cell is busy to other
                // probes while the insert closure runs, so the guest re-read stays outside it.
                if inserted {
                    if let Some(stage) = semantic_stage(&saved.bytes[..saved.len]) {
                        let (count, words) = reread_semantics(h, stage);
                        crate::info!("{}", semantics_row(addr, h, stage, count, saved.hash, words.as_deref()));
                    }
                }
                None
            }
            Err(reason) => Some(reason),
        };
        // An identical publisher can still supply the header before drain.
        Ok(HeaderStamp { content, refused })
    };
    ProgramStamp(publish())
}

pub(in crate::gpu) enum DecodeAssociation {
    Bound(Instructions),
    Retry,
    Refused,
}

pub(in crate::gpu) fn associate(addr: u64, code_hash: u64, stamp: ProgramStamp, insts: &Instructions) -> DecodeAssociation {
    let Some(flight) = Capture::enter() else { return DecodeAssociation::Retry };
    let state = flight.0;
    let retained = match state.bind_decode(addr, code_hash, stamp, insts) {
        Ok(retained) => retained,
        Err(DropReason::Busy) => return DecodeAssociation::Retry,
        Err(_) => return DecodeAssociation::Refused,
    };
    if let Ok(stamp) = stamp.0 {
        // The draw can retry a busy insert using the published decode stamp.
        let _ = state.insert_association(((addr, stamp.content), code_hash));
    }
    DecodeAssociation::Bound(retained)
}

pub(in crate::gpu) struct CaptureScope {
    previous: Option<CaptureState>,
    flight: Flight,
}

fn thread_shard(state: &Capture) -> Option<usize> {
    let id = SHARD.with(|slot| {
        let id = slot.get().unwrap_or_else(|| state.next_shard.fetch_add(1, Relaxed));
        slot.set(Some(id));
        id
    });
    if id >= SHARDS {
        state.overflow.store(true, Relaxed);
        return None;
    }
    Some(id)
}

impl CaptureScope {
    pub(in crate::gpu) fn for_draw(at: u64, draw: &crate::gpu::native_pass::packet::DrawScope) -> Option<Self> {
        let ((section, draw_index), _, _) = crate::gpu::native_pass::packet::current_capture_origin(at, Some(draw))?;
        let flight = Capture::enter()?;
        if flight.0.misses_only { return None; }
        let shard = thread_shard(flight.0)?;
        Some(Self::open(flight, shard, Family(section, draw_index)))
    }

    fn open(flight: Flight, shard: usize, family: Family) -> Self {
        let packet = CaptureState {
            state: flight.0, family, shard, outcome: Err(DropReason::Unreadable), origin: NOT_ACCEPTED,
        };
        Self { previous: CAPTURE_SCOPE.with(|slot| slot.replace(Some(packet))), flight }
    }
}

impl Drop for CaptureScope {
    fn drop(&mut self) {
        if let Some(packet) = CAPTURE_SCOPE.with(|slot| slot.replace(self.previous)) {
            let state = self.flight.0;
            // Only this thread accesses its shard while the flight is live.
            let shard = unsafe { &mut *state.shards[packet.shard].get() };
            if !shard.record_counts(packet.family, packet.outcome, packet.origin) {
                state.overflow.store(true, Relaxed);
            }
        }
    }
}

fn record(shard: &mut Shard, family: Family, pair: DrawPair) -> Result<(), DropReason> {
    let stages = pair.0;
    let key = PairKey {
        family, vs: stages.vs.key(), ps: stages.ps.as_ref().map(StageSample::key), push: stages.push,
    };
    let at = slot(&shard.pairs, key, key.hash(), &shard.pairs_probe)?;
    let (_, sample) = shard.pairs[at].get_or_insert((key, Sample { pair, draws: 0 }));
    sample.draws += 1;
    Ok(())
}

/// The common receipt for a full indexed draw. Keep its pair even if this
/// packet has no origin so that an ensuing family repeat can reuse it.
pub(in crate::gpu) fn accepted_full(
    vs: &Prepared, ps: Option<&Prepared>, push: bool, batch: impl FnOnce() -> super::super::spotcap::Batch,
) -> Option<DrawPair> {
    if let Some(packet) = CAPTURE_SCOPE.with(Cell::get) {
        let pair = packet.state.retain(vs, ps, push);
        accepted(pair, RETAIN);
        pair.ok()
    } else {
        let flight = Capture::enter();
        let pair = flight.as_ref().and_then(|flight| flight.0.retain(vs, ps, push).ok());
        if spot_armed() { super::super::spotcap::recorded(batch, pair); }
        pair
    }
}

pub(in crate::gpu) fn spot_armed() -> bool { CAPTURE_MODE.load(Relaxed) == SPOT_ARMED }

pub(in crate::gpu) fn accepted_reuse(
    a7: bool, pair: Option<DrawPair>, batch: impl FnOnce() -> super::super::spotcap::Batch,
) {
    if a7 {
        if spot_armed() {
            super::super::spotcap::recorded(batch, pair);
        } else {
            accepted(pair.ok_or(DropReason::Unreadable), REUSE_NONE);
        }
    }
}

fn accepted(pair: Result<DrawPair, DropReason>, origin: u8) {
    CAPTURE_SCOPE.with(|slot| {
        let Some(mut packet) = slot.get() else { return };
        if packet.outcome.is_ok() {
            return;
        }
        let state = packet.state;
        let shard = unsafe { &mut *state.shards[packet.shard].get() };
        packet.outcome = match pair {
            Ok(pair) => record(shard, packet.family, pair),
            Err(reason) => {
                packet.origin = origin;
                Err(reason)
            }
        };
        slot.set(Some(packet));
    });
}

pub(super) fn header_hash(p: &Prepared) -> Option<u64> {
    let state = STATE.get()?;
    Some(state.resolve_header(state.find_association(p).ok()?).ok()?.hash)
}

pub(super) fn miss(family: Family, vs: &Prepared, ps: Option<&Prepared>, push: bool) {
    if !enabled() || spot_armed() {
        return;
    }
    let Some(flight) = Capture::enter() else { return };
    // A capture boot already counts packets through the normal draw hooks.
    if !flight.0.misses_only {
        return;
    }
    let Some(id) = thread_shard(flight.0) else { return };
    let shard = unsafe { &mut *flight.0.shards[id].get() };
    let outcome = flight.0.retain(vs, ps, push)
        .and_then(|pair| record(shard, family, pair));
    if !shard.record_counts(family, outcome, RETAIN) {
        flight.0.overflow.store(true, Relaxed);
    }
}

/// The selected decoded instructions preserve all source words, including
/// literal, DPP/SDWA and NSA words. Their extent is the same as program_code.
pub(crate) fn code_words(insts: &[rdna::Inst], code_hash: u64) -> Option<Vec<u32>> {
    use rdna::{Enc, Ext};
    let last = insts.last()?;
    let len = last.pc as usize / 4 + usize::from(last.len);
    if len > MAX_CODE_WORDS {
        return None;
    }
    let mut words = Vec::with_capacity(len);
    for i in insts {
        if i.pc as usize != words.len() * 4 {
            return None;
        }
        let start = words.len();
        words.push(i.w0);
        match i.ext {
            Ext::Dpp16(word) | Ext::Dpp8(word, _) | Ext::Sdwa(word) => words.push(word),
            Ext::None => {
                if matches!(i.enc, Enc::Smem | Enc::Vop3 | Enc::Vop3p | Enc::Ds | Enc::Mubuf | Enc::Mtbuf | Enc::Mimg | Enc::Exp | Enc::Flat | Enc::Global | Enc::Scratch) {
                    words.push(i.w1);
                }
                if let Some(literal) = i.lit {
                    words.push(literal);
                }
                if i.enc == Enc::Mimg {
                    for group in i.nsa[..(usize::from(i.len).checked_sub(2)? * 4).min(i.nsa.len())].chunks_exact(4) {
                        words.push(u32::from_le_bytes(group.try_into().unwrap()));
                    }
                }
            }
        }
        if words.len() - start != usize::from(i.len) {
            return None;
        }
    }
    (hash_words(&words) == code_hash).then_some(words)
}

fn program(
    state: &Capture, key: &PairKey, sample: &Sample,
) -> Result<Program, DropReason> {
    let stage = |p: &StageSample| {
        let h = state.resolve_header(p.header)?;
        let code = code_words(&p.instructions, p.hash).ok_or_else(|| {
            unreadable(DRAIN_CODE, sample.draws);
            DropReason::Unreadable
        })?;
        let native = h.native.get().and_then(|registration| {
            state.native_code.matches(registration.code, &code)
                .then_some(registration.stage).ok_or(Unformed::CodeChanged)
        });
        let spec = &p.tr.spec;
        if spec.code_base != 0 {
            unreadable(DRAIN_BASE, sample.draws);
            return Err(DropReason::Unreadable);
        }
        Ok((StageRecord {
            header: h.bytes[..h.len].into(),
            code,
            code_hash: p.hash,
            spec: spec.to_words(),
            spirv_hash: words_hash(&crate::gpu::spirv_code::module_code_for_objects(&p.tr.out.spirv)),
            original_modules: Vec::new(),
            write_bits: Some(p.tr.plan.resources.iter().map(|resource| ResourceWriteBits {
                written: resource.written,
                global: match resource.kind {
                    ResKind::Buffer => Some(false),
                    ResKind::Global => Some(true),
                    _ => None,
                },
            }).collect()),
        }, native))
    };
    let stages = sample.pair.0;
    let (vs, native_vs) = stage(&stages.vs)?;
    let ps = match stages.ps.as_ref() {
        Some(sample) => Some(stage(sample)?),
        None => None,
    };
    let (flags, sgpr_pc, bindings) = super::store::layout::layout(&stages.vs.tr, stages.ps.as_ref().map(|s| s.tr.as_ref()), key.push);
    let store_id = native_vs.and_then(|vs| {
        let pixel = ps.as_ref().map(|(_, native)| *native).transpose()?;
        if let Some((registered, (saved, _))) = pixel.zip(ps.as_ref()) {
            let dsc = registered.ps_shader_control.ok_or(Unformed::PixelHeader)?;
            if recorded_shader_control(&saved.header) != Some(dsc) {
                return Err(Unformed::PixelHeader);
            }
        }
        StoreId::new(vs, pixel)
    });
    let store_ids = NativeTags::from([NativeTag::from(store_id)]);
    Ok(Program { vs, ps: ps.map(|(record, _)| record), push: key.push, sgpr_pc, flags, bindings, store_ids })
}

#[derive(Default)]
struct ResourceWriteCheck {
    programs: usize,
    resources: usize,
    checked: usize,
    equal: usize,
    different: usize,
    absent: usize,
}

impl ResourceWriteCheck {
    fn observe(&mut self, recorded: &Program, witness: &RetainedPair) {
        self.programs += 1;
        self.stage(recorded.vs.write_bits.as_deref(), &witness.vs.tr.plan.resources);
        if let Some((record, shader)) = recorded.ps.as_ref().zip(witness.ps.as_ref()) {
            self.stage(record.write_bits.as_deref(), &shader.tr.plan.resources);
        }
    }

    fn stage(&mut self, recorded: Option<&[ResourceWriteBits]>, witness: &[Resource]) {
        let recorded = recorded.unwrap_or_default();
        self.resources += recorded.len().max(witness.len());
        self.absent += witness.len().saturating_sub(recorded.len());
        self.checked += recorded.len();
        self.different += recorded.len().saturating_sub(witness.len());
        for (bits, resource) in recorded.iter().zip(witness) {
            let same_kind = match bits.global {
                Some(false) => resource.kind == ResKind::Buffer,
                Some(true) => resource.kind == ResKind::Global,
                None => !matches!(resource.kind, ResKind::Buffer | ResKind::Global),
            };
            let equal = bits.written == resource.written && same_kind;
            self.equal += usize::from(equal);
            self.different += usize::from(!equal);
        }
    }

    fn line(&self) -> String {
        format!(
            "A7 RESOURCE_WRITE_BITS label=resource_write_bits,class_P programs={} resources={} checked={} equal={} different={} absent={}",
            self.programs, self.resources, self.checked, self.equal, self.different, self.absent,
        )
    }
}

fn drain(state: &Capture) -> Result<(), String> {
    let result = drain_manifest(state);
    with_diagnostics(|d| {
        for row in d.rows() {
            crate::info!("{row}");
        }
        crate::info!("{}", d.final_lock_row());
    });
    result
}

fn drain_manifest(state: &Capture) -> Result<(), String> {
    let mut manifest = if state.misses_only {
        Manifest::read_misses(&state.path)?
    } else {
        Manifest::default()
    };
    let mut output: BTreeMap<(Family, u64), (Program, u64, DrawPair)> = BTreeMap::new();
    let mut write_check = ResourceWriteCheck::default();
    let mut shard_pairs_max = 0;
    let mut shard_full = 0;
    let mut shard_pairs_probe = 0;
    let mut shard_counts_probe = 0;
    let mut shard_counts_max = 0;
    if state.overflow.load(Relaxed) {
        return Err("family counters overflowed".into());
    }
    for shard in &state.shards {
        // The main thread has closed admission and all flights have ended.
        let shard = unsafe { &*shard.get() };
        for &(family, counts) in shard.counts.iter().flatten() {
            let entry = manifest.counts.entry(family).or_insert(Counts {
                draws: 0, recorded: 0, dropped: 0, busy: 0, cap: 0, unreadable: 0, missing: 0,
            });
            entry.draws += counts.draws;
            entry.recorded += counts.recorded;
            entry.dropped += counts.dropped;
            entry.busy += counts.busy;
            entry.cap += counts.cap;
            entry.unreadable += counts.unreadable;
            entry.missing += counts.missing;
        }
        shard_counts_max = shard_counts_max.max(shard.counts.iter().flatten().count());
        shard_pairs_max = shard_pairs_max.max(shard.pairs.iter().flatten().count());
        shard_full += shard.pairs_probe.full.load(Relaxed);
        shard_pairs_probe = shard_pairs_probe.max(shard.pairs_probe.max.load(Relaxed));
        shard_counts_probe = shard_counts_probe.max(shard.counts_probe.max.load(Relaxed));
        for (key, sample) in shard.pairs.iter().flatten() {
            let program = match program(state, key, sample) {
                Ok(program) => program,
                Err(reason) => {
                    let counts = manifest.counts.get_mut(&key.family).unwrap();
                    counts.recorded -= sample.draws;
                    reason.count(counts, sample.draws);
                    continue;
                }
            };
            match output.entry((key.family, program.id())) {
                std::collections::btree_map::Entry::Vacant(entry) => {
                    entry.insert((program, sample.draws, sample.pair));
                }
                std::collections::btree_map::Entry::Occupied(mut entry) => {
                    let (stored, draws, _) = entry.get_mut();
                    if stored.vs.write_bits != program.vs.write_bits
                        || stored.ps.as_ref().map(|s| &s.write_bits) != program.ps.as_ref().map(|s| &s.write_bits)
                    {
                        write_check.observe(stored, sample.pair.0);
                    }
                    stored.store_ids.extend(program.store_ids);
                    *draws += sample.draws;
                }
            }
        }
    }
    std::fs::create_dir_all(&state.path).map_err(|e| e.to_string())?;
    for ((family, id), (program, draws, witness)) in output {
        if program.ps.is_some() {
            for tag in &program.store_ids {
                crate::info!("A7 P6 prog={id:016x} store_id={tag}");
            }
        }
        let pair = PairRow {
            id, vs: program.vs.id(), ps: program.ps.as_ref().map(StageRecord::id), draws,
            store_ids: program.store_ids.clone(),
        };
        program.write(&state.path)?;
        // Check the persisted facts against the original old-core translation.
        // The witness does not participate in selecting or accepting a native resource.
        write_check.observe(&Program::read(&state.path, id)?, witness.0);
        let pairs = manifest.pairs.entry(family).or_default();
        if let Some(row) = pairs.iter_mut().find(|row| row.id == id) {
            row.draws += draws;
            row.store_ids.extend(pair.store_ids);
        } else {
            pairs.push(pair);
        }
    }
    if !state.misses_only {
        let cache = state.boot_cache.to_str().ok_or("boot cache path is not UTF-8")?;
        atomic_write(&child(&state.path, "boot-cache.txt")?, format!("{cache}\n").as_bytes())
            .map_err(|e| e.to_string())?;
    }
    let header_distinct = state.headers.used();
    let association_distinct = state.associations.used();
    manifest.caps = Some(format!(
        "caps retain_code={} retained_full={} shard_full={} association_full={} header_full={} | fill retained={}/{} associations={}/{} headers={}/{} header_index={}/{} arena={}/{} shard_pairs_max={} header_events={} header_distinct={} association_events={} association_distinct={}",
        state.retain_code.load(Relaxed), state.retained.full(), shard_full,
        state.associations.full() + state.decoded.full() + state.decode_stamps.finds.full.load(Relaxed),
        state.headers.index.full(), state.retained.used(), state.retained.cells.len(), association_distinct,
        state.associations.cells.len(), header_distinct, state.headers.rows.len(), header_distinct, state.headers.index.cells.len(),
        state.native_code.used.load(Relaxed), state.native_code.bytes.len(), shard_pairs_max,
        state.header_events.load(Relaxed), header_distinct, state.association_events.load(Relaxed), association_distinct,
    ));
    // Lookups can hit the probe bound even when an earlier insertion did not.
    manifest.probes = Some(format!(
        "probes retained={} associations={} headers={}/{PROBE} shard_pairs={} shard_counts={} | fill shard_counts_max={}/{} | lookup_caps associations={} headers={}",
        state.retained.max_probe(), state.associations.max_probe(), state.headers.index.max_probe(),
        shard_pairs_probe, shard_counts_probe, shard_counts_max, FAMILIES, state.associations.finds.full.load(Relaxed),
        state.headers.index.finds.full.load(Relaxed),
    ));
    crate::info!("{}", write_check.line());
    manifest.write(&state.path, state.misses_only)
}

/// The claim stays held until process exit, including after capture is disabled.
pub(crate) fn claim_shutdown() -> bool {
    STATE.get().is_none_or(Capture::claim_shutdown)
}

pub(crate) fn finish() {
    let Some(state) = STATE.get() else { return };
    if CAPTURE_MODE.swap(INACTIVE, Relaxed) != ARMED {
        return;
    }
    state.active.fetch_or(CLOSED, AcqRel);
    let start = std::time::Instant::now();
    while state.active.load(Acquire) != CLOSED {
        if start.elapsed() >= std::time::Duration::from_secs(2) {
            crate::warn!("A7 capture could not drain the recording threads");
            return;
        }
        std::thread::yield_now();
    }
    if let Err(e) = drain(state) {
        crate::warn!("A7 capture: {e}");
    }
    if let Err(e) = compute_drain(&state.path) {
        crate::warn!("A7 compute capture: {e}");
    }
}

// ---------------------------------------------------------------------------------------------
// Compute registrations (stage 0). The graphics capture above admits kinds 1 and 2 only
// (`draw_stage`): a compute shader object has no draw to hang a pair on, so its header and code are
// taken at registration itself, into a table of their own, and written beside the pairs under
// `compute/` (`ComputeCapture::write`). The store's lowering reads them (`store::compute`).
// ---------------------------------------------------------------------------------------------

/// What one boot's registrations of compute shader objects left: the distinct records, how many
/// registrations were offered, and the refusals by name.
struct ComputeTable {
    records: BTreeMap<u64, ComputeCapture>,
    events: u64,
    refused: BTreeMap<String, u64>,
}

impl ComputeTable {
    const fn new() -> Self {
        Self { records: BTreeMap::new(), events: 0, refused: BTreeMap::new() }
    }

    fn offer(&mut self, outcome: Result<ComputeCapture, ComputeRefusal>) {
        self.events += 1;
        match outcome {
            Err(refusal) => *self.refused.entry(refusal.name).or_default() += 1,
            Ok(record) => {
                let id = record.id();
                if !self.records.contains_key(&id) && self.records.len() >= compute_store::MAX_COMPUTE_PROGRAMS {
                    *self.refused.entry("compute_capture_full".into()).or_default() += 1;
                } else {
                    self.records.entry(id).or_insert(record);
                }
            }
        }
    }

    fn row(&self) -> String {
        let refused: Vec<String> = self.refused.iter().map(|(name, count)| format!("{name}={count}")).collect();
        format!("A7 COMPUTE_CAPTURE registrations={} distinct={} refused={}", self.events, self.records.len(),
            if refused.is_empty() { "-".into() } else { refused.join(",") })
    }
}

static COMPUTE_TABLE: parking_lot::Mutex<ComputeTable> = parking_lot::Mutex::new(ComputeTable::new());

/// A compute shader object was registered (stage 0, after relocation: `addr` is its program, `h` its
/// header, `size` the code bytes from `addr`). Called from `agc::sceAgcCreateShader` while a capture
/// is armed; reads the header (`Header::read`), the specials block's DISPATCH_MODIFIER and the code,
/// all through the capture's checked reader.
pub(crate) fn compute_registered(addr: u64, h: u64, program_lo: u32, size: usize) {
    if CAPTURE_MODE.load(Relaxed) != ARMED {
        return;
    }
    let outcome = read_compute_registration(addr, h, program_lo, size);
    COMPUTE_TABLE.lock().offer(outcome);
}

fn read_compute_registration(addr: u64, h: u64, program_lo: u32, size: usize) -> Result<ComputeCapture, ComputeRefusal> {
    use crate::hle::libs::agc::{shader::SPECIALS, specials::DISPATCH_MODIFIER};
    let unreadable = || ComputeRefusal { name: compute_store::refusal::HEADER_UNREADABLE.into(), detail: "guest read".into() };
    // The program's words: the registered bytes, at most the longest program the store keeps.
    let len = size.min(4 * MAX_CODE_WORDS) & !3;
    if len == 0 {
        return Err(ComputeRefusal { name: compute_store::refusal::CODE_UNDECODABLE.into(), detail: "no code".into() });
    }
    let read = CopySite::HeaderSnapshot.read_with_retry(|reader| {
        let header = Header::read(h, program_lo, reader).map_err(|_| unreadable())?;
        let mut pointer = [0; 8];
        reader.read(h + SPECIALS, &mut pointer).ok_or_else(unreadable)?;
        let specials = u64::from_le_bytes(pointer);
        let mut modifier = [0; 4];
        if specials != 0 {
            reader.read(specials + DISPATCH_MODIFIER, &mut modifier).ok_or_else(unreadable)?;
        }
        let mut bytes = vec![0u8; len];
        reader.read(addr, &mut bytes).ok_or_else(unreadable)?;
        Ok((header.bytes[..header.len].to_vec(), u32::from_le_bytes(modifier), bytes))
    });
    let (header, modifier, bytes) = match read {
        Ok(read) => read,
        Err(CaptureReadError::Invalid(refusal)) => return Err(refusal),
        Err(CaptureReadError::Refused { error, .. }) => return Err(error),
    };
    let words: Vec<u32> = bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
    ComputeCapture::new(header, &words, modifier)
}

/// Writes the compute records beside the capture's manifest (`compute/<id>.a7cc`) and a row naming
/// the counts (`compute.txt`, also printed).
fn compute_drain(dir: &Path) -> Result<(), String> {
    let table = std::mem::replace(&mut *COMPUTE_TABLE.lock(), ComputeTable::new());
    if table.events == 0 {
        return Ok(());
    }
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    for record in table.records.values() {
        record.write(dir)?;
    }
    let row = table.row();
    crate::info!("{row}");
    atomic_write(&child(dir, "compute.txt")?, format!("{row}\n").as_bytes()).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::exec::draw::{CardArgs, DrawArgs, DrawRun, Repeat};
    use crate::gpu::native_observe::signature::Selection;
    use crate::gpu::shaders::{Found, Local, UserData};
    use ash::vk;

    const FAMILY: Family = Family(0xad8bc0, 0);

    fn semantics_header(stage: u8, words: &[u32]) -> Vec<u8> {
        let mut bytes = vec![0; 0x1e + 16];
        bytes[0x1a] = stage;
        bytes[0x1b] = 1;
        bytes[0x1c] = 1;
        for w in words {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn semantics_row_text_and_gate() {
        let hash = 0x0123_4567_89ab_cdef;
        assert_eq!(
            semantics_row(0x8_0000, 0x9_0000, 1, Some(1), hash, Some(&[0x0102_0304])),
            "A7 SEMANTICS addr=0x80000 header=0x90000 stage=1 count=1 header_hash=0123456789abcdef words=01020304",
        );
        assert_eq!(
            semantics_row(0x10, 0x20, 2, Some(2), hash, Some(&[0xa, 0xb0])),
            "A7 SEMANTICS addr=0x10 header=0x20 stage=2 count=2 header_hash=0123456789abcdef words=0000000a,000000b0",
        );
        assert_eq!(
            semantics_row(0x10, 0x20, 1, Some(3), hash, None),
            "A7 SEMANTICS addr=0x10 header=0x20 stage=1 count=3 header_hash=0123456789abcdef words=unreadable",
        );
        assert_eq!(
            semantics_row(0x10, 0x20, 2, None, hash, None),
            "A7 SEMANTICS addr=0x10 header=0x20 stage=2 count=unreadable header_hash=0123456789abcdef words=unreadable",
        );
        assert_eq!(semantic_stage(&semantics_header(1, &[1])), Some(1));
        assert_eq!(semantic_stage(&semantics_header(2, &[1, 2])), Some(2));
        assert_eq!(semantic_stage(&semantics_header(1, &[])), None);
        assert_eq!(semantic_stage(&semantics_header(0, &[7])), None);
    }

    #[test]
    fn copy_refusal_causes_use_their_own_slots_and_site_limits() {
        use CopyRefusalCause::*;
        let causes = [
            Bounds, GenEntry, Query, Protect, GenMid, ArmedPlain, ArmedHeld,
            RpmFail, RpmShort, GenPost, ArmedPost,
        ];
        let counts = Diagnostics::new();
        for (site_slot, site) in CopySite::ALL.into_iter().enumerate() {
            let mut lines = 0;
            for (slot, cause) in causes.into_iter().enumerate() {
                for _ in 0..=slot {
                    assert_eq!(counts.record_refusal(site, cause), lines < 8);
                    lines += 1;
                }
            }
            assert_eq!(counts.copy_refusals[site_slot].each_ref().map(|n| n.load(Relaxed)),
                [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        }
    }

    #[test]
    fn refusal_and_drain_rows_match_the_capture_format() {
        let counts = Diagnostics::new();
        for (index, slot) in counts.copy_refusals[0].iter().enumerate() {
            slot.store(index as u64 + 1, Relaxed);
        }
        counts.shadow_ok.store(12, Relaxed);
        counts.shadow_fail.store(13, Relaxed);
        counts.stamp_registration.store(14, Relaxed);
        counts.stamp_snapshot.store(15, Relaxed);
        for (slot, draws) in counts.unreadable.iter().zip([2, 3, 5, 7, 11]) {
            slot.store(draws, Relaxed);
        }
        assert_eq!(counts.rows(), [
            "A7 COPY_REFUSALS site=native_copy bounds=1 gen_entry=2 query=3 protect=4 gen_mid=5 armed_plain=6 armed_held=7 rpm_fail=8 rpm_short=9 gen_post=10 armed_post=11 shadow_ok=12 shadow_fail=13 retry_ok=0 retry_fail=0",
            "A7 COPY_REFUSALS site=registration bounds=0 gen_entry=0 query=0 protect=0 gen_mid=0 armed_plain=0 armed_held=0 rpm_fail=0 rpm_short=0 gen_post=0 armed_post=0 retry_ok=0 retry_fail=0",
            "A7 COPY_REFUSALS site=registration_fallback bounds=0 gen_entry=0 query=0 protect=0 gen_mid=0 armed_plain=0 armed_held=0 rpm_fail=0 rpm_short=0 gen_post=0 armed_post=0 retry_ok=0 retry_fail=0",
            "A7 COPY_REFUSALS site=header_snapshot bounds=0 gen_entry=0 query=0 protect=0 gen_mid=0 armed_plain=0 armed_held=0 rpm_fail=0 rpm_short=0 gen_post=0 armed_post=0 retry_ok=0 retry_fail=0",
            "A7 STAMP_UNREADABLE registration=14 snapshot=15",
            "A7 UNREADABLE_DRAWS not_accepted=2 retain=3 reuse_none=5 drain_code=7 drain_base=11 total=28",
        ]);
        let refusal = copy_checked_reason(1, &mut [0; 8], 32).unwrap_err();
        assert_eq!(CopySite::RegistrationFallback.refusal_line(1, 8, 32, &refusal),
            format!("A7 COPY_REFUSAL site=registration_fallback cause=bounds addr=0x1 len=8 gen_expected=32 gen_now={} state=0x0 protect=0x0 armed=0 held=0 err=0", refusal.gen_now));
    }

    #[test]
    fn capture_off_store_client_refusal_moves_no_capture_counter() {
        assert!(!enabled());
        let before = with_diagnostics(Diagnostics::rows);
        assert!(matches!(super::super::store_client::read_registered_stage(0, 0),
            Err(Unformed::RegisteredBytes)));
        accepted_reuse(false, None, || unreachable!());
        assert_eq!(with_diagnostics(Diagnostics::rows), before);
    }

    fn prepared(addr: u64, code_hash: u64, insts: Instructions, tr: Arc<Local<Translated>>) -> Prepared {
        let found = Arc::new(Found {
            insts, tr,
            resources: Vec::new(), res_addrs: Vec::new(), reads: Vec::new(),
            words: Vec::new(), unread: Vec::new(), data_loads: Vec::new(),
        });
        Prepared {
            stage: rdna::translate::Stage::Vertex, addr, found: found.into(),
            sgpr_data: Vec::new(), user: UserData::new(&[]),
            map_gen: 0, images_gen: 0, cmp_images: 0, cmp_depth: 0, code_hash, ahead: 0,
        }
    }

    fn fixture(path: &Path) -> (&'static Capture, Prepared) {
        fixture_with_limits(path, 16, PAIRS)
    }

    fn test_state(path: &Path, cells: usize, shard_pairs: usize) -> &'static Capture {
        let mut shard = Shard::new();
        shard.pairs = (0..shard_pairs).map(|_| None).collect();
        Box::leak(Box::new(Capture {
            path: path.into(), boot_cache: path.join("portable cache"),
            shutdown_owner: AtomicBool::new(false), retain_code: AtomicU64::new(0), retained: Table::new(cells),
            header_events: AtomicU64::new(0), headers: HeaderIndex::new(cells, cells),
            native_code: CodeArena::new(16), association_events: AtomicU64::new(0),
            associations: Table::new(cells), decoded: Table::new((cells * 4).max(32)),
            decode_stamps: Table::new((cells * 4).max(32)),
            shards: vec![UnsafeCell::new(shard)].into_boxed_slice(),
            next_shard: AtomicUsize::new(0), active: AtomicU64::new(0), overflow: AtomicBool::new(false),
            misses_only: false,
        }))
    }

    fn fixture_with_limits(path: &Path, cells: usize, shard_pairs: usize) -> (&'static Capture, Prepared) {
        use super::super::store::tests::sample;
        let source = sample().vs;
        let spec = source.key_spec().unwrap();
        let tr = crate::gpu::shaders::translate_code_unkept(&source.code, source.code_hash, spec).unwrap();
        let addr = 0x1000;
        let state = test_state(path, cells, shard_pairs);
        let insts = Arc::new(Local(Arc::new(rdna::decode_program(&source.code).unwrap())));
        let insts = state.bind_decode(addr, source.code_hash, stamp(1), &insts).unwrap();
        let stage = prepared(addr, source.code_hash, insts, Arc::new(Local(Arc::new(tr))));
        let mut bytes = [0; MAX_HEADER_BYTES];
        bytes[..source.header.len()].copy_from_slice(&source.header);
        let header = Header { len: source.header.len(), hash: checksum(&source.header), bytes, native: NativeWitness::new(Unformed::RegisteredBytes) };
        assert!(state.insert_header((addr, 1), || header).is_ok());
        assert!(state.insert_association(((addr, 1), source.code_hash)).is_ok());
        (state, stage)
    }

    fn stamp(content: u64) -> ProgramStamp {
        ProgramStamp(Ok(HeaderStamp { content, refused: None }))
    }

    fn with_capture<T>(state: &'static Capture, body: impl FnOnce() -> T) -> T {
        struct Restore(Option<&'static Capture>);
        impl Drop for Restore {
            fn drop(&mut self) {
                TEST_CAPTURE.set(self.0);
            }
        }
        let _restore = Restore(TEST_CAPTURE.replace(Some(state)));
        body()
    }

    struct GuestShaders {
        base: u64,
        precompile: u64,
        _serial: parking_lot::MutexGuard<'static, ()>,
    }

    impl GuestShaders {
        const SIZE: u64 = 0x10000;

        fn new() -> Self {
            crate::hle::kernel::time::init();
            use crate::mem::{MEM, VmaKind};
            static NEXT: AtomicU64 = AtomicU64::new(0x730_0700_0000);
            static SERIAL: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
            // Full-suite instrumentation can time shader registration.
            crate::hle::kernel::time::init();
            let serial = SERIAL.lock();
            let addr = NEXT.fetch_add(Self::SIZE, Relaxed);
            MEM.lock().map(addr, Self::SIZE, VmaKind::Flexible, 3, 0, 0, "A7 test shaders").unwrap();
            let precompile = crate::gpu::tune::precompile();
            assert!(crate::gpu::tune::set("precompile", 0));
            Self { base: addr, precompile, _serial: serial }
        }

        fn code(&self, offset: u64, words: &[u32]) -> u64 {
            let addr = self.base + offset;
            assert!(offset + 0x200 <= Self::SIZE && words.len() <= 0x100 / 4);
            unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), addr as *mut u32, words.len()) };
            addr
        }

        fn register(&self, addr: u64, words: usize, header_marker: u32) {
            let h = addr + 0x100;
            self.write_header(h, words * 4, header_marker);
            let mut out = 0;
            assert_eq!(unsafe { crate::hle::libs::agc::sceAgcCreateShader(&mut out, h, addr) }, 0);
            assert_eq!(out, h);
        }

        fn write_header(&self, h: u64, code_len: usize, header_marker: u32) {
            use crate::hle::libs::agc::shader::*;
            let header = unsafe { std::slice::from_raw_parts_mut(h as *mut u8, 0xa0) };
            header.fill(0);
            for (offset, word) in [(0, MAGIC), (4, VERSION), (0x40, 0xa0), (0x44, code_len as u32),
                (0x9c, header_marker), (0x58, 0x00020030), (0x60, 0x0c8), (0x68, 0x0c9), (0x78, 0x2d5)]
            {
                header[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
            }
            header[NUM_SH as usize] = 2;
            header[SH_REGS as usize] = 0x40;
            header[SPECIALS as usize] = 0x48;
        }
    }

    impl Drop for GuestShaders {
        fn drop(&mut self) {
            crate::mem::MEM.lock().unmap_range(self.base, self.base + Self::SIZE);
            crate::gpu::tune::set("precompile", self.precompile);
        }
    }

    fn prepare_registered(addr: u64) -> Prepared {
        let (insts, hash) = crate::gpu::shaders::program_local(addr).unwrap();
        let source = super::super::store::tests::sample().vs;
        let code = code_words(&insts, hash).unwrap();
        let tr = crate::gpu::shaders::translate_code_unkept(&code, hash, source.key_spec().unwrap()).unwrap();
        prepared(addr, hash, insts, Arc::new(Local(Arc::new(tr))))
    }

    #[test]
    fn real_program_decode_and_association_paths() {
        let temp = super::super::store::tests::Temp::new();
        let memory = GuestShaders::new();
        let state = test_state(&temp.0, 64, PAIRS);
        with_capture(state, || {
            let addr = memory.code(0, &[0xbf810000]);
            memory.register(addr, 1, 0);
            let first = prepare_registered(addr);
            let first_key = state.find_association(&first).unwrap();
            std::thread::scope(|threads| {
                threads.spawn(|| with_capture(state, || {
                    // (The worker is another thread: it reads no device modes either.)
                    let _modes = crate::gpu::offer_modes::test_scope::without_device();
                    assert!(state.retain(&first, None, false).is_ok(), "a moved preparation keeps its association");
                    let other = prepare_registered(addr);
                    assert!(Arc::ptr_eq(&first.insts, &other.insts));
                    assert!(state.retain(&other, None, false).is_ok(), "a new worker associates its decode");
                })).join().unwrap();
            });

            memory.register(addr, 1, 0);
            let same = prepare_registered(addr);
            assert!(Arc::ptr_eq(&first.insts, &same.insts));
            assert_eq!(state.find_association(&same).unwrap(), first_key);
            assert_eq!((state.headers.used(), state.associations.used()), (1, 1));
            assert_eq!(state.native_code.used.load(Relaxed), 4);

            memory.register(addr, 1, 1);
            let header_only = prepare_registered(addr);
            assert!(Arc::ptr_eq(&first.insts.0, &header_only.insts.0));
            let changed_header = state.find_association(&header_only).unwrap();
            assert_ne!(changed_header, first_key);
            assert_eq!(state.find_association(&first).unwrap(), first_key);

            memory.code(0, &[0xbf800000, 0xbf810000]);
            memory.register(addr, 2, 1);
            let decoded = prepare_registered(addr);
            assert_ne!(first.code_hash, decoded.code_hash);
            assert!(!Arc::ptr_eq(&first.insts.0, &decoded.insts.0));
            assert_ne!(state.find_association(&decoded).unwrap(), changed_header);
            assert!(state.retain(&decoded, None, false).is_ok(), "a re-decode associates its new program");
            assert_eq!((state.headers.used(), state.associations.used()), (3, 3));
            assert_eq!(state.header_events.load(Relaxed), 4);
            assert_eq!(state.association_events.load(Relaxed), 5);
            assert_eq!(state.native_code.used.load(Relaxed), 16);

            let unregistered = memory.code(0x200, &[0xbf810000]);
            assert!(crate::hle::libs::agc::shader_registration_for_program(unregistered).is_none());
            let missing = prepare_registered(unregistered);
            assert_eq!(state.retain(&missing, None, false).err(), Some(DropReason::Missing));
            assert!(state.associations.used() < state.associations.cells.len());
            let _packet = CaptureScope::open(Capture::enter_state(state).unwrap(), 0, FAMILY);
            assert!(accepted_full(&missing, None, false, || unreachable!()).is_none());
        });
        drain(state).unwrap();
        let manifest = Manifest::read(&temp.0).unwrap();
        let counts = manifest.counts[&FAMILY];
        assert_eq!((counts.draws, counts.dropped, counts.unreadable, counts.missing), (1, 1, 0, 1));

        let partial = test_state(&temp.0, 2, PAIRS);
        with_capture(partial, || {
            // Three real registrations give a collision in one of the two probe windows.
            let words = [0xbf810000];
            let code_hash = hash_words(&words);
            let keys = [0x800, 0xa00, 0xc00].map(|offset| {
                let addr = memory.code(offset, &words);
                memory.register(addr, 1, 0);
                let (_, stamp, _) = crate::hle::libs::agc::shader_registration_for_program(addr).unwrap();
                ((addr, stamp.unwrap().program.0.unwrap().content), code_hash)
            });
            let home = |key| association_hash(key) & 1;
            let (writer, contender) = keys[1..].iter().find(|&&key| home(key) == home(keys[0]))
                .map_or((keys[1], keys[2]), |&key| (keys[0], key));
            let contender_addr = (contender.0).0;
            let mut refused = None;
            partial.associations.retain(writer, association_hash(writer), || {
                let stage = prepare_registered(contender_addr);
                assert_eq!(partial.associations.used(), 0);
                assert_eq!(partial.associations.find(contender, association_hash(contender)), Err(DropReason::Busy));
                refused = Some(stage);
            }).unwrap();

            // The refused insert left a free cell, and program_local still returns its cached handle.
            assert_eq!(partial.associations.find(contender, association_hash(contender)), Err(DropReason::Missing));
            let cached = prepare_registered(contender_addr);
            assert!(Arc::ptr_eq(&refused.unwrap().insts, &cached.insts));
            assert_eq!(partial.association_events.load(Relaxed), 1);
            assert!(partial.retain(&cached, None, false).is_ok());
            assert_eq!(partial.associations.used(), 2);
            assert_eq!(partial.association_events.load(Relaxed), 2);
        });

        let full = test_state(&temp.0, 1, PAIRS);
        with_capture(full, || {
            let a = memory.code(0x400, &[0xbf810000]);
            memory.register(a, 1, 0);
            assert!(full.retain(&prepare_registered(a), None, false).is_ok());
            let b = memory.code(0x600, &[0xbf810000]);
            memory.register(b, 1, 0);
            let refused = prepare_registered(b);
            assert_eq!(full.associations.inserts.full.load(Relaxed), 1);
            let cache_hit = prepare_registered(b);
            assert!(Arc::ptr_eq(&refused.insts, &cache_hit.insts));
            assert_eq!(full.associations.inserts.full.load(Relaxed), 1, "the cache hit never retries");
            assert_eq!(full.retain(&cache_hit, None, false).err(), Some(DropReason::Cap));
            assert_eq!(full.associations.finds.full.load(Relaxed), 1);
            assert_eq!(full.retained.full(), 0);
        });
    }

    #[test]
    fn cached_decode_from_a_pause_associates_on_first_active_use() {
        let temp = super::super::store::tests::Temp::new();
        let memory = GuestShaders::new();
        let state = test_state(&temp.0, 64, PAIRS);
        with_capture(state, || {
            let words = [0xbf810000];
            let addr = memory.code(0, &words);
            memory.register(addr, words.len(), 0);

            TEST_CAPTURE_PAUSED.with(|paused| paused.set(true));
            let (insts, hash) = crate::gpu::shaders::program_local(addr).unwrap();
            TEST_CAPTURE_PAUSED.with(|paused| paused.set(false));
            assert_eq!(state.associations.used(), 0);
            let ready = prepare_registered(addr);
            assert_eq!(ready.code_hash, hash);
            assert!(Arc::ptr_eq(&ready.insts, &insts));
            assert!(state.find_association(&ready).is_ok());
        });
    }

    #[test]
    fn decode_crossing_a_paused_registration_cannot_bind_the_old_stamp() {
        let temp = super::super::store::tests::Temp::new();
        let memory = std::rc::Rc::new(GuestShaders::new());
        let state = test_state(&temp.0, 64, PAIRS);
        with_capture(state, || {
            let addr = memory.code(0, &[0xbf810000]);
            memory.register(addr, 1, 0);
            let (original, stamp, _) = crate::hle::libs::agc::shader_registration_for_program(addr).unwrap();
            let fixture = memory.clone();
            let code = [0xbf800000, 0xbf810000];
            crate::gpu::shaders::BEFORE_COLD_DECODE.with(|hook| {
                *hook.borrow_mut() = Some(Box::new(move || {
                    TEST_CAPTURE_PAUSED.set(true);
                    fixture.code(0, &code);
                    fixture.register(addr, code.len(), 1);
                    TEST_CAPTURE_PAUSED.set(false);
                }));
            });
            let raced = prepare_registered(addr);
            assert_eq!(raced.code_hash, hash_words(&code));
            assert!(!stamp.unwrap().is_current(original));
            assert_eq!(state.find_association(&raced), Err(DropReason::Missing));
            assert_eq!(state.associations.used(), 0);
        });
    }

    #[test]
    fn decode_cache_retries_busy_and_keeps_permanently_refused_decodes() {
        let temp = super::super::store::tests::Temp::new();
        let memory = GuestShaders::new();
        let words = [0xbf810000];
        for busy in [true, false] {
            let state = test_state(&temp.0, 64, PAIRS);
            with_capture(state, || {
                let addr = memory.code(if busy { 0 } else { 0x200 }, &words);
                memory.register(addr, words.len(), 0);
                let stamp = crate::hle::libs::agc::shader_registration_for_program(addr).unwrap().1.unwrap().program;
                let target = DecodeKey { addr, code: hash_words(&words), stamp };
                let filler = Arc::new(Local(Arc::new(rdna::decode_program(&words).unwrap())));
                let blocker = |i| DecodeKey { addr: target.addr ^ 8, code: i as u64, stamp };

                let first = if busy {
                    let mut cached = None;
                    state.decoded.retain(blocker(0), target.hash(), || {
                        cached = Some(crate::gpu::shaders::program_local(addr).unwrap().0);
                        filler.clone()
                    }).unwrap();
                    assert_eq!(state.associations.used(), 0);
                    cached.unwrap()
                } else {
                    for i in 0..PROBE {
                        state.decoded.retain(blocker(i), target.hash().wrapping_add(i), || filler.clone()).unwrap();
                    }
                    crate::gpu::shaders::program_local(addr).unwrap().0
                };
                let second = prepare_registered(addr);
                assert!(Arc::ptr_eq(&first, &second.insts));
                if busy {
                    assert!(state.find_association(&second).is_ok());
                } else {
                    assert_eq!(state.decoded.inserts.full.load(Relaxed), 1);
                    assert_eq!(state.find_association(&second), Err(DropReason::Missing));
                }
            });
        }
    }

    #[test]
    fn armed_cold_decode_rechecks_its_registration() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let temp = super::super::store::tests::Temp::new();
        let memory = std::rc::Rc::new(GuestShaders::new());
        let state = test_state(&temp.0, 64, PAIRS);
        with_capture(state, || {
            let addr = memory.code(0, &[0xbf810000]);
            memory.register(addr, 1, 0);
            let original = crate::hle::libs::agc::shader_registration(addr).unwrap();
            let code = [0xbf800000, 0xbf810000];
            let fixture = memory.clone();
            crate::gpu::shaders::BEFORE_COLD_DECODE.with(|hook| {
                *hook.borrow_mut() = Some(Box::new(move || {
                    fixture.code(0, &code);
                    fixture.register(addr, code.len(), 1);
                }));
            });

            let raced = prepare_registered(addr);
            assert_eq!(raced.code_hash, hash_words(&code));
            assert_ne!(crate::hle::libs::agc::shader_registration(addr), Some(original));
            assert_eq!(state.find_association(&raced), Err(DropReason::Missing));
            assert_eq!(state.associations.used(), 0);

            let current = prepare_registered(addr);
            assert_eq!(current.code_hash, raced.code_hash);
            let receipt = state.find_association(&current).unwrap();
            let header = state.resolve_header(receipt).unwrap();
            assert!(state.native_code.matches(header.native.get().unwrap().code, &code));
            full_indexed_draw(state, &current);
        });
        drain(state).unwrap();
        check_manifest(&temp.0, 1);
    }

    #[test]
    fn a_refused_header_keeps_busy_until_the_exact_header_arrives() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let memory = GuestShaders::new();
        let words = [0xbf810000];
        for recover in [false, true] {
            let temp = super::super::store::tests::Temp::new();
            let addr = memory.code(if recover { 0x200 } else { 0 }, &words);
            let reference = test_state(&temp.0, 2, PAIRS);
            let key = with_capture(reference, || {
                memory.register(addr, words.len(), 0);
                reference.find_association(&prepare_registered(addr)).unwrap().key
            });
            let state = test_state(&temp.0, 2, PAIRS);
            with_capture(state, || {
                let blocker = (addr + 0x100, key.1);
                state.headers.retain(blocker, mix(header_seed(key)), || {
                    memory.register(addr, words.len(), 0);
                    let stage = prepare_registered(addr);
                    let receipt = state.find_association(&stage).unwrap();
                    assert_eq!(receipt.key, key);
                    assert_eq!(receipt.refused, Some(DropReason::Busy));
                    full_indexed_draw(state, &stage);
                    Header { len: 0, hash: 0, bytes: [0; MAX_HEADER_BYTES], native: NativeWitness::new(Unformed::RegisteredBytes) }
                }, |line| panic!("{line}")).unwrap();
                assert_eq!(state.find_header(key).err(), Some(DropReason::Missing));
                if recover {
                    memory.register(addr, words.len(), 0);
                }
            });
            drain(state).unwrap();
            let manifest = Manifest::read(&temp.0).unwrap();
            let counts = manifest.counts[&FAMILY];
            assert_eq!((counts.draws, counts.recorded, counts.busy, counts.missing),
                (1, u64::from(recover), u64::from(!recover), 0));
            if recover {
                check_manifest(&temp.0, 1);
            }
        }
    }

    #[test]
    fn native_read_failure_is_published_before_the_shadow_copy() {
        use super::super::store_id::{HeaderInputs, VertexInputs};

        let witness = Arc::new(NativeWitness::new(Unformed::RegisteredLayout));
        let arena = CodeArena::new(4);
        let source = NativeSource {
            stage: RegisteredStage {
                content: std::num::NonZeroU64::new(1).unwrap(),
                inputs: HeaderInputs::Vertex(VertexInputs { wave64: false, instance_location: None }),
                ps_shader_control: None,
            },
            len: 4,
            code_hash: 0,
        };
        let observed = witness.clone();
        BEFORE_SHADOW_COPY.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move || {
                assert_eq!(observed.state.load(Acquire), NativeWitness::READ_FAILED);
            }));
        });
        witness.offer(&arena, 1, source);
        assert!(BEFORE_SHADOW_COPY.with(|hook| hook.borrow().is_none()));
        assert_eq!(witness.get().err(), Some(Unformed::RegisteredBytes));
    }

    fn with_read_hook<T>(hook: impl FnMut(CopySite, u64, u64) -> (u64, u64) + 'static, body: impl FnOnce() -> T) -> T {
        BEFORE_CAPTURE_READ.with(|slot| *slot.borrow_mut() = Some(Box::new(hook)));
        let result = body();
        BEFORE_CAPTURE_READ.with(|slot| *slot.borrow_mut() = None);
        result
    }

    fn retry_counts(site: CopySite) -> (u64, u64) {
        with_diagnostics(|d| (d.retry_ok[site as usize].load(Relaxed), d.retry_fail[site as usize].load(Relaxed)))
    }

    // Exercise the real entry check with a stale snapshot without racing other tests.
    fn stale(map: u64) -> u64 { map ^ (1 << 63) }

    #[test]
    fn final_native_refusal_is_reported_after_read_failed() {
        use super::super::store_id::{HeaderInputs, VertexInputs};

        let memory = GuestShaders::new();
        let addr = memory.code(0, &[0xbf810000]);
        let arena = CodeArena::new(4);
        let witness = Arc::new(NativeWitness::new(Unformed::RegisteredLayout));
        let source = NativeSource {
            stage: RegisteredStage {
                content: std::num::NonZeroU64::new(1).unwrap(),
                inputs: HeaderInputs::Vertex(VertexInputs { wave64: false, instance_location: None }),
                ps_shader_control: None,
            },
            len: 4,
            code_hash: 0,
        };
        let observed = witness.clone();
        let site = CopySite::NativeCopy as usize;
        BEFORE_COPY_REFUSAL.with(|hook| {
            *hook.borrow_mut() = Some(Box::new(move || {
                with_diagnostics(|d| {
                    let reported = d.copy_refusals[site][CopyRefusalCause::GenEntry as usize].load(Relaxed);
                    if reported == 2 {
                        assert_eq!(observed.state.load(Acquire), NativeWitness::READ_FAILED);
                        assert_eq!(d.refusal_lines[site].load(Relaxed), 2);
                        assert_eq!(d.retry_fail[site].load(Relaxed), 0);
                        assert_eq!(d.shadow_fail.load(Relaxed), 0);
                    } else {
                        assert_eq!(observed.state.load(Acquire), NativeWitness::COPYING);
                    }
                });
            }));
        });
        with_read_hook(|_, at, map| (at, stale(map)), || witness.offer(&arena, addr, source));
        BEFORE_COPY_REFUSAL.with(|hook| *hook.borrow_mut() = None);
        with_diagnostics(|d| {
            assert_eq!(d.copy_refusals[site][CopyRefusalCause::GenEntry as usize].load(Relaxed), 3);
            assert_eq!(d.refusal_lines[site].load(Relaxed), 3);
            assert_eq!(d.retry_fail[site].load(Relaxed), 1);
            assert_eq!(d.shadow_fail.load(Relaxed), 1);
        });
    }

    #[test]
    fn only_the_final_attempt_holds_mem_and_releases_it() {
        use super::super::store_id::{HeaderInputs, VertexInputs};
        use std::cell::RefCell;
        use std::rc::Rc;

        let memory = GuestShaders::new();
        let addr = memory.code(0, &[0xbf810000]);
        let arena = CodeArena::new(4);
        let witness = Arc::new(NativeWitness::new(Unformed::RegisteredLayout));
        let source = NativeSource {
            stage: RegisteredStage {
                content: std::num::NonZeroU64::new(1).unwrap(),
                inputs: HeaderInputs::Vertex(VertexInputs { wave64: false, instance_location: None }),
                ps_shader_control: None,
            },
            len: 4,
            code_hash: 0,
        };
        // Every attempt is refused at entry, so the read runs three attempts; record whether MEM is
        // held at each read. Only the third may hold it (other tests may hold MEM briefly, so the
        // first two are not asserted unlocked).
        let seen = Rc::new(RefCell::new(Vec::new()));
        let log = seen.clone();
        with_read_hook(move |_, at, map| {
            log.borrow_mut().push(crate::mem::MEM.is_locked());
            (at, stale(map))
        }, || witness.offer(&arena, addr, source));
        let seen = seen.borrow();
        assert_eq!(seen.len(), 3, "{seen:?}");
        assert!(seen[2], "the final attempt must hold MEM");
        // Released afterwards: a mapper can take it.
        drop(crate::mem::MEM.lock());
        with_diagnostics(|d| {
            assert_eq!(d.final_locked.load(Relaxed), 1);
            assert!(d.final_lock_row().starts_with("A7 FINAL_LOCK count=1 hold_total_us="));
        });
    }

    #[test]
    fn native_generation_retry_restarts_at_zero_and_is_bounded() {
        use super::super::store_id::{HeaderInputs, VertexInputs};
        use std::rc::Rc;

        let memory = GuestShaders::new();
        let addr = memory.code(0, &[0xbf810000]);
        let len = 4100;
        let bytes = unsafe { std::slice::from_raw_parts(addr as *const u8, len) };
        let mut digest = Fnv::new();
        digest.bytes(bytes);
        let source = NativeSource {
            stage: RegisteredStage {
                content: std::num::NonZeroU64::new(1).unwrap(),
                inputs: HeaderInputs::Vertex(VertexInputs { wave64: false, instance_location: None }),
                ps_shader_control: None,
            },
            len, code_hash: digest.finish(),
        };
        let cases = [
            (1, false, 2, (1, 0), None),
            (3, false, 3, (1, 1), Some(Unformed::RegisteredBytes)),
            (0, true, 1, (1, 1), Some(Unformed::RegisteredBytes)),
        ];
        for (generations, bounds, expected, retries, error) in cases {
            let attempts = Rc::new(Cell::new(0));
            let count = attempts.clone();
            let arena = CodeArena::new(len);
            let witness = NativeWitness::new(Unformed::RegisteredLayout);
            with_read_hook(move |_, at, map| {
                if at == addr {
                    count.set(count.get() + 1);
                } else if bounds {
                    return (1, map);
                } else if count.get() <= generations {
                    return (at, stale(map));
                }
                (at, map)
            }, || witness.offer(&arena, addr, source));
            assert_eq!(attempts.get(), expected);
            assert_eq!(arena.used.load(Relaxed), len);
            assert_eq!(retry_counts(CopySite::NativeCopy), retries);
            let result = witness.get();
            assert_eq!(result.as_ref().err().copied(), error);
            if let Ok(registered) = result {
                assert!(arena.matches(registered.code, &[0xbf810000]));
            }
        }
        with_diagnostics(|d| {
            let row = &d.copy_refusals[CopySite::NativeCopy as usize];
            assert_eq!(row[CopyRefusalCause::GenEntry as usize].load(Relaxed), 4);
            assert_eq!(row[CopyRefusalCause::Bounds as usize].load(Relaxed), 1);
        });
    }

    #[test]
    fn changed_bytes_after_generation_refusal_form_no_native_id() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let temp = super::super::store::tests::Temp::new();
        let memory = GuestShaders::new();
        let state = test_state(&temp.0, 64, PAIRS);
        let original = [0xbf810000];
        let addr = memory.code(0, &original);
        let mut first = true;
        with_capture(state, || {
            with_read_hook(move |site, at, map| {
                if matches!(site, CopySite::NativeCopy) && std::mem::take(&mut first) {
                    unsafe { (addr as *mut u32).write(0xbf800000) };
                    return (at, stale(map));
                }
                (at, map)
            }, || memory.register(addr, original.len(), 0));
            memory.code(0, &original);
            let stage = prepare_registered(addr);
            let header = state.resolve_header(state.find_association(&stage).unwrap()).unwrap();
            assert_eq!(header.native.get().err(), Some(Unformed::CodeChanged));
            assert_eq!(retry_counts(CopySite::NativeCopy), (0, 1));
            full_indexed_draw(state, &stage);
        });
        drain(state).unwrap();
        let manifest = Manifest::read(&temp.0).unwrap();
        let row = &manifest.complete(FAMILY).unwrap()[0];
        assert_eq!(row.store_ids, [NativeTag::Unformed(Unformed::CodeChanged)].into());
    }

    #[test]
    fn registration_restarts_the_digest_and_fallback_restarts_its_read() {
        let temp = super::super::store::tests::Temp::new();
        let memory = GuestShaders::new();
        let state = test_state(&temp.0, 64, PAIRS);
        let code = memory.code(0, &[0xbf810000]);
        let header = code + 0x1100;
        memory.write_header(header, 4100, 0);
        with_capture(state, || {
            for site in [CopySite::Registration, CopySite::RegistrationFallback] {
                let clean = read_registration(header, code, false).unwrap();
                let mut first = true;
                let recovered = with_read_hook(move |current, addr, map| {
                    if current as usize == site as usize && addr == code + 4096 && std::mem::take(&mut first) {
                        return (addr, stale(map));
                    }
                    (addr, map)
                }, || read_registration(header, code, false).unwrap());
                assert_eq!(recovered.content, clean.content);
                assert_eq!(recovered.native.map(|source| (source.len, source.code_hash)),
                    clean.native.map(|source| (source.len, source.code_hash)));
                assert_eq!(retry_counts(site), (1, 0));
                // Use a non-native header for the fallback iteration.
                unsafe { (header as *mut u32).write(0) };
            }
        });
    }

    #[test]
    fn registration_refusal_falls_back_and_preserves_the_native_reason() {
        let temp = super::super::store::tests::Temp::new();
        let memory = GuestShaders::new();
        let state = test_state(&temp.0, 64, PAIRS);
        let code = memory.code(0, &[0xbf810000]);
        let header = code + 0x100;
        memory.write_header(header, 4, 0);
        with_capture(state, || {
            let clean = read_registration(header, code, false).unwrap();
            assert!(clean.native.is_ok());
            let mut fallback_failures = 0;
            let recovered = with_read_hook(move |site, addr, map| match site {
                CopySite::Registration if addr == header + 0x70 => (addr, stale(map)),
                CopySite::RegistrationFallback if addr == header + 0x40 && fallback_failures < 2 => {
                    fallback_failures += 1;
                    (addr, stale(map))
                }
                _ => (addr, map),
            }, || read_registration(header, code, false)).unwrap();
            assert_eq!(recovered.content, clean.content);
            assert_eq!(recovered.native.err(), Some(Unformed::VertexHeader));
            assert_eq!(retry_counts(CopySite::Registration), (0, 1));
            assert_eq!(retry_counts(CopySite::RegistrationFallback), (1, 0));
            with_diagnostics(|d| {
                let cause = CopyRefusalCause::GenEntry as usize;
                assert_eq!(d.copy_refusals[CopySite::Registration as usize][cause].load(Relaxed), 3);
                assert_eq!(d.copy_refusals[CopySite::RegistrationFallback as usize][cause].load(Relaxed), 2);
            });
        });
    }

    #[test]
    fn header_snapshot_restarts_after_a_late_generation_refusal() {
        const PROGRAM_LO: u32 = 0xc8;
        let memory = GuestShaders::new();
        let code = memory.code(0, &[0xbf810000]);
        memory.register(code, 1, 0);
        let h = code + 0x100;
        let clean = Header::snapshot(h, PROGRAM_LO).unwrap();
        let mut first = true;
        let recovered = with_read_hook(move |_, addr, map| {
            if addr != h + 0x40 && std::mem::take(&mut first) {
                return (addr, stale(map));
            }
            (addr, map)
        }, || Header::snapshot(h, PROGRAM_LO).unwrap());
        assert_eq!(recovered.hash, clean.hash);
        assert_eq!(recovered.bytes[..recovered.len], clean.bytes[..clean.len]);
        assert_eq!(retry_counts(CopySite::HeaderSnapshot), (1, 0));
    }

    #[test]
    fn identical_registration_repairs_an_unverified_native_copy() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let temp = super::super::store::tests::Temp::new();
        let memory = GuestShaders::new();
        let state = test_state(&temp.0, 64, PAIRS);
        let code = [0xbf810000];
        with_capture(state, || {
            let addr = memory.code(0, &code);
            BEFORE_NATIVE_COPY.with(|hook| {
                *hook.borrow_mut() = Some(Box::new(move || unsafe { (addr as *mut u32).write(0xbf800000) }));
            });
            memory.register(addr, code.len(), 0);
            memory.code(0, &code);
            let stage = prepare_registered(addr);
            let key = state.find_association(&stage).unwrap().key;
            let header = state.find_header(key).unwrap();
            assert_eq!(header.native.get().err(), Some(Unformed::CodeChanged));
            assert_eq!(state.native_code.used.load(Relaxed), 4);
            full_indexed_draw(state, &stage);

            memory.register(addr, code.len(), 0);
            let again = prepare_registered(addr);
            assert_eq!(state.find_association(&again).unwrap().key, key);
            assert!(state.native_code.matches(header.native.get().unwrap().code, &code));
            assert_eq!(state.headers.used(), 1);
            assert_eq!(state.native_code.used.load(Relaxed), 4);
            assert!(Arc::ptr_eq(&stage.insts, &again.insts));
        });
        drain(state).unwrap();
        check_manifest(&temp.0, 1);
        let manifest = Manifest::read(&temp.0).unwrap();
        assert!(matches!(manifest.complete(FAMILY).unwrap()[0].store_ids.iter().next(), Some(NativeTag::Id(_))));
    }

    fn full_indexed_draw(state: &'static Capture, stage: &Prepared) -> DrawPair {
        let _packet = CaptureScope::open(Capture::enter_state(state).unwrap(), 0, FAMILY);
        accepted_full(stage, None, false, || unreachable!()).expect("full indexed draw retained")
    }

    fn check_manifest(path: &Path, expected: u64) {
        let manifest = Manifest::read(path).unwrap();
        let counts = manifest.counts[&FAMILY];
        assert_eq!((counts.recorded, counts.draws, counts.dropped), (expected, expected, 0));
        let rows = manifest.complete(FAMILY).unwrap();
        assert_eq!(rows.iter().map(|row| row.draws).sum::<u64>(), expected);
        assert!(Program::read(path, rows[0].id).is_ok());
    }

    #[test]
    fn cpu_repeat_records_the_pair_after_emission() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let temp = super::super::store::tests::Temp::new();
        let (state, stage) = fixture(&temp.0);
        let pair = full_indexed_draw(state, &stage);
        let repeat = Repeat::new(Selection::UNKNOWN, 0, 2, vk::Buffer::null(), 0, Some(pair));
        {
            let _packet = CaptureScope::open(Capture::enter_state(state).unwrap(), 0, FAMILY);
            repeat.capture_emitted(true, || unreachable!());
        }
        drain(state).unwrap();
        check_manifest(&temp.0, 2);
    }

    #[test]
    fn card_repeat_carries_the_capture_flag_and_pair() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let temp = super::super::store::tests::Temp::new();
        let (state, stage) = fixture(&temp.0);
        let pair = full_indexed_draw(state, &stage);
        let repeat = Repeat::new(Selection::UNKNOWN, 0, 2, vk::Buffer::null(), 0, Some(pair));
        let card = CardArgs { record: 0x2000, indexed: true, count: 1, stride: 20, count_addr: 0, index_count: 9 };
        let args = DrawArgs::card_single(true, card, Some((0x3000, 2)), Some(2));
        {
            let _packet = CaptureScope::open(Capture::enter_state(state).unwrap(), 0, FAMILY);
            repeat.capture_emitted(args.a7, || unreachable!());
        }
        drain(state).unwrap();
        check_manifest(&temp.0, 2);
    }

    #[test]
    fn batched_draw_records_an_open_and_accepted_append() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let temp = super::super::store::tests::Temp::new();
        let (state, stage) = fixture(&temp.0);
        let pair = full_indexed_draw(state, &stage);
        {
            let _packet = CaptureScope::open(Capture::enter_state(state).unwrap(), 0, FAMILY);
            DrawRun::append_fixture(pair);
        }
        drain(state).unwrap();
        check_manifest(&temp.0, 2);
    }

    #[test]
    fn simultaneous_shutdowns_allow_one_complete_manifest() {
        let temp = super::super::store::tests::Temp::new();
        let (state, stage) = fixture(&temp.0);
        full_indexed_draw(state, &stage);
        let (started, writing) = std::sync::mpsc::channel();
        let (checked, can_publish) = std::sync::mpsc::channel();
        let publications = AtomicUsize::new(0);
        std::thread::scope(|threads| {
            let count = &publications;
            let owner = threads.spawn(move || {
                assert!(state.claim_shutdown());
                started.send(()).unwrap();
                can_publish.recv().unwrap();
                drain(state).unwrap();
                count.fetch_add(1, Relaxed);
            });
            writing.recv().unwrap();
            let other = threads.spawn(move || {
                let owns = state.claim_shutdown();
                let premature = state.path.join("manifest.txt").exists();
                checked.send(()).unwrap();
                assert!(!owns);
                assert!(!premature);
            });
            other.join().unwrap();
            owner.join().unwrap();
        });
        assert_eq!(publications.load(Relaxed), 1);
        assert!(!state.claim_shutdown());
        check_manifest(&temp.0, 1);
        assert_eq!(std::fs::read_to_string(temp.0.join("boot-cache.txt")).unwrap().trim_end(), state.boot_cache.to_str().unwrap());
    }

    #[test]
    fn cap_sites_and_high_water_are_published_in_the_manifest() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let temp = super::super::store::tests::Temp::new();
        let (state, stage) = fixture_with_limits(&temp.0, 1, 1);
        let pair = full_indexed_draw(state, &stage);
        let mut too_long = rdna::decode_program(&[0xbf810000]).unwrap();
        too_long.last_mut().unwrap().pc = (MAX_CODE_WORDS * 4) as u32;
        let oversized = prepared(
            stage.addr, stage.code_hash, Arc::new(Local(Arc::new(too_long))), stage.tr.clone(),
        );
        assert_eq!(state.retain(&oversized, None, false).err(), Some(DropReason::Cap));
        assert_eq!(state.retain(&stage, None, true).err(), Some(DropReason::Cap));
        {
            let shard = unsafe { &mut *state.shards[0].get() };
            assert_eq!(record(shard, Family(FAMILY.0, FAMILY.1 + 1), pair), Err(DropReason::Cap));
        }
        let missing = (stage.addr + 0x100, 2);
        let insts = Arc::new(Local(stage.insts.0.clone()));
        let insts = state.bind_decode(missing.0, stage.code_hash, stamp(missing.1), &insts).unwrap();
        let missing_stage = prepared(missing.0, stage.code_hash, insts, stage.tr.clone());
        assert_eq!(state.insert_association((missing, stage.code_hash)), Err(DropReason::Cap));
        assert_eq!(state.retain(&missing_stage, None, false).err(), Some(DropReason::Cap));
        let header = Header { len: 0, hash: 0, bytes: [0; MAX_HEADER_BYTES], native: NativeWitness::new(Unformed::RegisteredBytes) };
        assert_eq!(state.insert_header(missing, || header).err(), Some(DropReason::Cap));
        assert_eq!(state.find_header(missing).err(), Some(DropReason::Cap));
        assert!(state.native_code.reserve(8).is_some());
        assert!(state.native_code.reserve(9).is_none());

        drain(state).unwrap();
        check_manifest(&temp.0, 1);
        let manifest = Manifest::read(&temp.0).unwrap();
        assert_eq!(manifest.caps.as_deref(), Some(
            "caps retain_code=1 retained_full=1 shard_full=1 association_full=2 header_full=2 | fill retained=1/1 associations=1/1 headers=1/1 header_index=1/1 arena=8/16 shard_pairs_max=1 header_events=0 header_distinct=1 association_events=2 association_distinct=1"
        ));
        assert_eq!(manifest.probes.as_deref(), Some(
            "probes retained=1 associations=1 headers=1/16 shard_pairs=1 shard_counts=1 | fill shard_counts_max=1/2048 | lookup_caps associations=1 headers=1"
        ));
    }

    #[test]
    fn capture_tables_skip_the_boots_compute_registrations() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let temp = super::super::store::tests::Temp::new();
        let (state, stage) = fixture_with_limits(&temp.0, 1, 1);
        let compute_addr = stage.addr + 0x100;
        for generation in 2..=7458 {
            // Match the failed boot's 7,457 compute registration notifications.
            assert!(registered_stage(0, 0, compute_addr, false).is_none());
            assert!(draw_stage(0, || state.insert_association(((compute_addr, generation), stage.code_hash))).is_none());
        }
        assert!(draw_stage(1, || ()).is_some());
        assert!(draw_stage(2, || ()).is_some());
        assert_eq!((state.headers.used(), state.associations.used()), (1, 1));
        assert_eq!((state.headers.index.full(), state.associations.full()), (0, 0));
        full_indexed_draw(state, &stage);
        drain(state).unwrap();
        check_manifest(&temp.0, 1);
    }

    #[test]
    fn worker_wrappers_for_the_same_registration_reuse_the_retained_pair() {
        let _modes = crate::gpu::offer_modes::test_scope::without_device();
        let temp = super::super::store::tests::Temp::new();
        let (state, stage) = fixture(&temp.0);
        let pair = full_indexed_draw(state, &stage);
        let insts = Arc::new(Local(stage.insts.0.clone()));
        let insts = state.bind_decode(stage.addr, stage.code_hash, stamp(1), &insts).unwrap();
        let other_worker = prepared(stage.addr, stage.code_hash, insts, Arc::new(Local(stage.tr.0.clone())));
        state.insert_association(((stage.addr, 1), other_worker.code_hash)).unwrap();
        let again = full_indexed_draw(state, &other_worker);
        assert!(std::ptr::eq(pair.0, again.0));
        assert_eq!(state.retained.used(), 1);
        drain(state).unwrap();
        check_manifest(&temp.0, 2);
    }

    #[test]
    fn new_pixel_registrations_do_not_share_one_probe_window() {
        let temp = super::super::store::tests::Temp::new();
        let (state, vs) = fixture_with_limits(&temp.0, 256, PAIRS);
        // Hold the VS and the PS translation fixed. The previous retained and
        // shard hashes sent all these registrations to the same starting slot.
        let ps_addr = vs.addr + 0x100;
        for registration in 2..=(PROBE as u64 + 2) {
            let insts = Arc::new(Local(vs.insts.0.clone()));
            let insts = state.bind_decode(ps_addr, vs.code_hash, stamp(registration), &insts).unwrap();
            let mut ps = prepared(ps_addr, vs.code_hash, insts, vs.tr.clone());
            ps.stage = rdna::translate::Stage::Fragment;
            state.insert_association(((ps_addr, registration), ps.code_hash)).unwrap();
            let _packet = CaptureScope::open(Capture::enter_state(state).unwrap(), 0, FAMILY);
            assert!(accepted_full(&vs, Some(&ps), false, || unreachable!()).is_some());
        }
        let shard = unsafe { &*state.shards[0].get() };
        let draws = (PROBE + 1) as u64;
        let counts = shard.counts.iter().flatten().find(|(family, _)| *family == FAMILY).unwrap().1;
        assert_eq!((counts.draws, counts.recorded, counts.dropped), (draws, draws, 0));
        assert_eq!(state.retained.used(), PROBE + 1);
        assert_eq!(shard.pairs.iter().flatten().count(), PROBE + 1);
        assert_eq!(state.retained.full(), 0);
        assert_eq!(shard.pairs_probe.full.load(Relaxed), 0);
    }

    #[test]
    fn without_a_capture_scope_no_pair_key_is_built() {
        let temp = super::super::store::tests::Temp::new();
        let (state, stage) = fixture(&temp.0);
        // The capture exists but this thread entered none (DS_A7_CAPTURE is unset in a game
        // that does not capture): the draw hooks find no scope and record nothing.
        assert!(accepted_full(&stage, None, false, || unreachable!()).is_none());
        accepted_reuse(true, None, || unreachable!());
        let shard = unsafe { &*state.shards[0].get() };
        assert_eq!((shard.pairs.iter().flatten().count(), shard.counts.iter().flatten().count()), (0, 0));
    }

    #[test]
    fn selected_prefix_must_match_the_registered_generation() {
        let arena = CodeArena::new(8);
        let span = arena.reserve(8).unwrap();
        arena.copy(span, 0, &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        assert!(arena.matches(span, &[0x04030201]));
        assert!(!arena.matches(span, &[0x04030200]));
        assert!(!arena.matches(span, &[0x04030201, 0x08070605, 0]));
        assert!(arena.reserve(1).is_none());
    }

    #[test]
    fn header_index_replays_the_boot4_shape() {
        let headers = HeaderIndex::new(HEADER_INDEX_CAP, HEADER_CAP);
        assert_eq!((headers.used(), headers.index.max_probe()), (0, 0));
        for event in 0..16_246 {
            let i = event % 15_752;
            let key = (0x1000_0000 + 256 * i, i * 0x1234);
            let hash = mix(header_seed(key));
            let header = headers.retain(key, hash, || test_header(i), |line| panic!("{line}")).unwrap();
            assert_eq!(header.hash, i);
            assert!(std::ptr::eq(headers.find(key, hash).unwrap(), header));
        }
        assert_eq!(headers.used(), 15_752);
        assert_eq!(headers.index.full(), 0);
        assert_eq!(headers.index.max_probe(), 7);
    }

    #[test]
    fn header_index_reports_the_seventeenth_collision() {
        let headers = HeaderIndex::new(HEADER_INDEX_CAP, HEADER_CAP);
        for i in 0..PROBE as u64 {
            headers.retain((i, 0x42), 0, || test_header(i), |line| panic!("{line}")).unwrap();
        }
        let mut message = None;
        let failure = headers.retain((0x10, 0x42), 0, || panic!("claimed a row after the probe bound"), |line| {
            message = Some(line.to_string());
        });
        assert_eq!(message.as_deref(), Some("A7 HEADER_FULL addr=0x10 content=0x42 probes=16 fill=16/32768"));
        assert_eq!(failure.err(), Some(DropReason::Cap));
        assert_eq!(headers.used(), 16);
        assert_eq!(headers.index.inserts.full.load(Relaxed), 1);
        assert_eq!(headers.index.finds.full.load(Relaxed), 0);
        assert_eq!(headers.index.max_probe(), PROBE);
    }

    fn test_header(hash: u64) -> Header {
        Header { len: 0, hash, bytes: [0; MAX_HEADER_BYTES], native: NativeWitness::new(Unformed::RegisteredBytes) }
    }

    #[test]
    fn resource_write_bits_check_counts_differences_and_absence() {
        let witness = [Resource {
            kind: ResKind::Buffer, written: true, formatted: false, read: false, atomic: false,
            extent: None, proven_extent: None, proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false, table: None, dwords: Vec::new(),
        }, Resource {
            kind: ResKind::Global, written: false, formatted: false, read: true, atomic: false,
            extent: None, proven_extent: None, proven_index: 0, proven_voffset: 0, proven_soffset: 0, scalar: false, table: None, dwords: Vec::new(),
        }];
        let mut check = ResourceWriteCheck::default();
        assert_eq!(check.line(),
            "A7 RESOURCE_WRITE_BITS label=resource_write_bits,class_P programs=0 resources=0 checked=0 equal=0 different=0 absent=0");
        let saved = [
            ResourceWriteBits { written: true, global: Some(false) },
            ResourceWriteBits { written: false, global: Some(false) },
        ];
        check.stage(Some(&saved), &witness);
        check.stage(None, &witness);
        assert_eq!((check.resources, check.checked, check.equal, check.different, check.absent), (4, 2, 1, 1, 2));
    }

    #[test]
    fn empty_capture_reports_the_header_probe_bound() {
        let temp = super::super::store::tests::Temp::new();
        let state = test_state(&temp.0, 16, PAIRS);
        drain(state).unwrap();
        let manifest = Manifest::read(&temp.0).unwrap();
        assert!(manifest.probes.unwrap().contains("headers=0/16"));
        assert!(manifest.caps.unwrap().contains("headers=0/16 header_index=0/16"));
    }

    #[test]
    fn recording_retains_original_words() {
        let code = [0xbf800000, 0xbf810000, 0xbf800000];
        let insts = rdna::decode_program(&code).unwrap();
        let selected = &code[..2];
        assert_eq!(code_words(&insts, hash_words(selected)).as_deref(), Some(selected));
        assert!(code_words(&insts, hash_words(&code)).is_none());
    }

    // ---- Compute registration: the specials block's DISPATCH_MODIFIER is read for every value (`read_compute_registration`) ----

    const COMPUTE_END: u32 = 0xbf81_0000;
    const COMPUTE_NUM_THREAD_X: u32 = 0x207;
    const COMPUTE_RSRC1: u32 = 0x212;
    const COMPUTE_RSRC2: u32 = 0x213;
    const COMPUTE_PAIRS: [(u32, u32); 7] = [
        // The program address pair (the registration zeroes it), the thread counts, RSRC1 and RSRC2.
        (compute_store::REG_PGM_LO, 0x1234_5600), (compute_store::REG_PGM_LO + 1, 0x12),
        (COMPUTE_NUM_THREAD_X, 64), (COMPUTE_NUM_THREAD_X + 1, 1), (COMPUTE_NUM_THREAD_X + 2, 1),
        (COMPUTE_RSRC1, 0x402c_0000), (COMPUTE_RSRC2, 0x84),
    ];

    /// A compute shader object in guest memory as `sceAgcCreateShader` leaves it (pointers absolute): the stage-0 header
    /// record at H+0x40 with 7 SH pairs, the SH pairs at SH_REGS, and a specials block at SPECIALS holding `modifier` at
    /// DISPATCH_MODIFIER (`specials` false: the pointer is null). Returns (code address, header address).
    fn write_compute_object(memory: &GuestShaders, modifier: u32, specials: bool) -> (u64, u64) {
        use crate::hle::libs::agc::{shader::*, specials::DISPATCH_MODIFIER};
        let addr = memory.code(0, &[COMPUTE_END]);
        let h = memory.base + 0x1000;
        let block = memory.base + 0x2000;
        let pairs = memory.base + 0x2100;
        unsafe {
            std::ptr::write_bytes(h as *mut u8, 0, 0xa0);
            std::ptr::write_bytes(block as *mut u8, 0, 0x30);
            for (i, (reg, value)) in COMPUTE_PAIRS.iter().enumerate() {
                *((pairs + 8 * i as u64) as *mut u32) = *reg;
                *((pairs + 8 * i as u64 + 4) as *mut u32) = *value;
            }
            *((block + DISPATCH_MODIFIER) as *mut u32) = modifier;
            *(h as *mut u32) = MAGIC;
            *((h + 4) as *mut u32) = VERSION;
            *((h + 0x40) as *mut u32) = 0xa0;
            *((h + TYPE) as *mut u8) = 0;
            *((h + NUM_CX) as *mut u8) = 0;
            *((h + NUM_SH) as *mut u8) = COMPUTE_PAIRS.len() as u8;
            *((h + SH_REGS) as *mut u64) = pairs;
            *((h + SPECIALS) as *mut u64) = if specials { block } else { 0 };
        }
        (addr, h)
    }

    /// The stage-0 header record the registration must capture: 0x1e fixed bytes (the extent word, stage 0, no CX pairs, 7 SH pairs), then
    /// the SH pairs with the program address pair zeroed (`normalize_header`).
    fn expected_compute_header() -> Vec<u8> {
        let mut bytes = vec![0u8; 0x1e];
        bytes[0] = 0xa0; // the header extent word at H+0x40, copied as the game wrote it
        bytes[0x1c] = COMPUTE_PAIRS.len() as u8;
        for (i, (reg, value)) in COMPUTE_PAIRS.iter().enumerate() {
            let value = if i < 2 { 0 } else { *value };
            bytes.extend_from_slice(&reg.to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn compute_registration_captures_the_dispatch_modifier_for_every_value() {
        let memory = GuestShaders::new();
        let mut modifiers = vec![0u32, 1, u32::MAX, 0x8000_0001, 0xdead_beef, 0x7fff_ffff, 0xffff_fffe];
        modifiers.extend((0..32).map(|bit| 1u32 << bit));
        modifiers.sort_unstable();
        modifiers.dedup();
        let mut table = ComputeTable::new();
        let mut ids = std::collections::BTreeSet::new();
        for &modifier in &modifiers {
            let (addr, h) = write_compute_object(&memory, modifier, true);
            let capture = read_compute_registration(addr, h, compute_store::REG_PGM_LO, 4).unwrap();
            // The word is captured as the game wrote it, and nothing else about the record depends on it.
            assert_eq!(capture.modifier, modifier, "modifier {modifier:#x}");
            assert_eq!(capture.header, expected_compute_header());
            assert_eq!(capture.code, [COMPUTE_END]);
            assert_eq!(capture.code_hash, hash_words(&[COMPUTE_END]));
            assert!(!capture.from_registers);
            // The saved-frame reader is the same reader.
            assert_eq!(saved_compute(addr, h, 4).unwrap(), capture);
            assert!(ids.insert(capture.id()), "the modifier is part of the record's name");
            table.offer(Ok(capture));
        }
        // One record per distinct modifier, each holding its own word; a repeat registration adds an event, not a record.
        assert_eq!((table.events, table.records.len()), (modifiers.len() as u64, modifiers.len()));
        let mut held: Vec<u32> = table.records.values().map(|r| r.modifier).collect();
        held.sort_unstable();
        assert_eq!(held, modifiers);
        let (addr, h) = write_compute_object(&memory, 1, true);
        table.offer(read_compute_registration(addr, h, compute_store::REG_PGM_LO, 4));
        assert_eq!((table.events, table.records.len()), (modifiers.len() as u64 + 1, modifiers.len()));
        assert!(table.refused.is_empty());
    }

    #[test]
    fn compute_registration_without_a_specials_block_captures_modifier_zero_and_nothing_else_changes() {
        let memory = GuestShaders::new();
        let (addr, h) = write_compute_object(&memory, 0, true);
        let with_zero = read_compute_registration(addr, h, compute_store::REG_PGM_LO, 4).unwrap();
        // A null specials pointer reads no word: modifier 0, the same record as a block holding 0.
        let (addr, h) = write_compute_object(&memory, 0xffff_ffff, false);
        let without = read_compute_registration(addr, h, compute_store::REG_PGM_LO, 4).unwrap();
        assert_eq!(without.modifier, 0);
        assert_eq!(without, with_zero);
        assert_eq!(without.id(), with_zero.id());
        // An empty registration is refused by name, whatever the modifier.
        let refusal = read_compute_registration(addr, h, compute_store::REG_PGM_LO, 0).unwrap_err();
        assert_eq!(refusal.name, compute_store::refusal::CODE_UNDECODABLE);
    }
}
