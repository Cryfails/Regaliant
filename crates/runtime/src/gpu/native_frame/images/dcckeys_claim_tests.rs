//! G445: a CPU-writable carried DCC fill crosses a flip only on a write-watch claim (`Carried::watch`, `carried_watch`). A made-up watch stands for
//! `mem::cell_watch` under its contract: a numbered ledger, CPU stores numbered when they land, the allocation's lifetime and exposure, an identity
//! guest view (a view that is not its backing's is refused as an alias). Nothing here reads memory.

use super::*;
use crate::gpu::native_frame::copyfresh::{Event, Freshness};
use crate::gpu::native_frame::issue::seam::ImageStore;
use crate::mem::cell_watch::Refusal;
use crate::mem::DirectBacking;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex};

const LO: u64 = 0x10_bf93_0000;
const HI: u64 = LO + 0x8000;
const OTHER: u64 = LO + 0x10_0000;

#[derive(Default)]
struct Watch {
    generation: AtomicU64,
    on: AtomicBool,
    protected: AtomicBool,
    import_alias: AtomicBool,
    lifetime: AtomicU64,
    exposure: AtomicU64,
    seq: AtomicU64,
    writes: Mutex<Vec<(u64, u64, u64)>>,
    asks: Mutex<Vec<((u64, u64), DirectBacking, u64)>>,
    /// Pages the CPU wrote before any take: a native boot never resets them, so they stay marked and have no date.
    premarked: Mutex<Vec<(u64, u64)>>,
    /// Whether the shared take can be made (`WriterProof::date_marks`), and the ranges asked of it.
    dating: AtomicBool,
    takes: Mutex<Vec<(u64, u64)>>,
}

impl Watch {
    fn up() -> Arc<Self> {
        let w = Self::default();
        w.on.store(true, SeqCst);
        w.lifetime.store(3, SeqCst);
        w.seq.store(10, SeqCst);
        Arc::new(w)
    }

    /// A CPU store the OS marks: numbered above every stamp taken before it.
    fn cpu_write(&self, lo: u64, hi: u64) {
        let n = self.seq.fetch_add(1, SeqCst) + 1;
        self.writes.lock().unwrap().push((lo, hi, n));
    }

    fn asks(&self) -> Vec<((u64, u64), DirectBacking, u64)> {
        self.asks.lock().unwrap().clone()
    }
}

struct Writers(Arc<Watch>);

impl WriterProof for Writers {
    fn generation(&self) -> u64 { self.0.generation.load(SeqCst) }
    fn backing(&self, lo: u64, hi: u64) -> Option<DirectBacking> {
        Some(DirectBacking { physical: lo, len: hi - lo, lifetime: self.0.lifetime.load(SeqCst), exposure: self.0.exposure.load(SeqCst) })
    }
    fn current(&self, backings: &[DirectBacking]) -> Vec<bool> { vec![self.0.protected.load(SeqCst); backings.len()] }
    fn writable_import_alias(&self, _: u64, _: u64) -> bool { self.0.import_alias.load(SeqCst) }
    fn watch_stamp(&self) -> Option<u64> { self.0.on.load(SeqCst).then(|| self.0.seq.load(SeqCst)) }
    /// The take: the marks over the range reset, the ledger numbered once for it, the stamp just after.
    fn date_marks(&self, lo: u64, hi: u64) -> Option<u64> {
        let w = &self.0;
        if !w.on.load(SeqCst) || !w.dating.load(SeqCst) { return None }
        w.takes.lock().unwrap().push((lo, hi));
        w.premarked.lock().unwrap().retain(|&(a, b)| !(a < hi && lo < b));
        Some(w.seq.fetch_add(1, SeqCst) + 1)
    }
    fn unwritten_since(&self, view: (u64, u64), b: DirectBacking, stamp: u64, map: u64) -> Result<(), Refusal> {
        let w = &self.0;
        w.asks.lock().unwrap().push((view, b, stamp));
        if !w.on.load(SeqCst) { return Err(Refusal::Unwatched) }
        if map != w.generation.load(SeqCst) { return Err(Refusal::MapMoved) }
        if b.lifetime != w.lifetime.load(SeqCst) || b.exposure != w.exposure.load(SeqCst) { return Err(Refusal::Lifetime) }
        if b.physical != view.0 || view.1.checked_sub(view.0) != Some(b.len) { return Err(Refusal::Aliased) }
        let marked = w.writes.lock().unwrap().iter().any(|&(lo, hi, n)| n > stamp && lo < view.1 && view.0 < hi)
            || w.premarked.lock().unwrap().iter().any(|&(lo, hi)| lo < view.1 && view.0 < hi);
        if marked { Err(Refusal::Marked) } else { Ok(()) }
    }
}

/// A page the CPU wrote before the fill (the title clearing the allocation first) has no date in a native boot: the fill's claim takes the marks once,
/// so the claim holds for what the CPU does after it. Without the take (not possible here) the same fill is refused, never assumed clean; a store after
/// the take still refuses it; a take of other bytes dates nothing over this range.
#[test]
fn a_write_from_before_the_fill_is_dated_by_the_claims_take_and_a_later_one_still_refuses() {
    let (dated, undated, after) = (Watch::up(), Watch::up(), Watch::up());
    dated.dating.store(true, SeqCst);
    after.dating.store(true, SeqCst);
    for w in [&dated, &undated, &after] { w.premarked.lock().unwrap().push((LO + 0x1000, LO + 0x2000)); }
    let (mut a, _) = store(&dated);
    fill(&mut a, LO, HI);
    let (_, stamp) = a.refills.meta_writes.carried[0].watch.expect("a claim");
    assert_eq!(*dated.takes.lock().unwrap(), vec![(LO, HI)], "one take of the fill's own range");
    assert_eq!(stamp, 11, "the stamp just after the take, not the one before it");
    a.fresh_flip();
    assert!(held(&a, LO, HI), "the old mark was dated before the fill");
    assert_eq!(counts(&a), (1, 0, [0, 0]));
    let (mut b, _) = store(&undated);
    fill(&mut b, LO, HI);
    assert_eq!(b.refills.meta_writes.carried[0].watch.map(|(_, s)| s), Some(10), "no take: the undated stamp");
    b.fresh_flip();
    assert!(b.refills.meta_writes.carried.is_empty());
    assert_eq!(b.stale_carried_meta(LO, HI), Err(why::FILL_STALE));
    assert_eq!(counts(&b), (0, 1, [1, 0]));
    let (mut c, _) = store(&after);
    fill(&mut c, LO, HI);
    after.cpu_write(LO + 0x3000, LO + 0x3004);
    c.fresh_flip();
    assert!(c.refills.meta_writes.carried.is_empty(), "a store after the take is not dated away");
    assert_eq!(c.stale_carried_meta(LO, HI), Err(why::FILL_STALE));
    assert_eq!(counts(&c), (0, 1, [1, 0]));
}

/// The take is for a CPU-writable claim only: a protected fill and a fill with no write watching take nothing; marks over bytes outside the fill stay.
#[test]
fn only_a_writable_watched_fill_takes_marks_and_only_over_its_own_range() {
    let w = Watch::up();
    w.dating.store(true, SeqCst);
    w.premarked.lock().unwrap().push((OTHER, OTHER + 0x1000));
    w.protected.store(true, SeqCst);
    let (mut im, _) = store(&w);
    fill(&mut im, LO, HI);
    assert!(w.takes.lock().unwrap().is_empty(), "a protected fill needs no claim");
    w.protected.store(false, SeqCst);
    w.on.store(false, SeqCst);
    fill(&mut im, LO + 0x10_0000, HI + 0x10_0000);
    assert!(w.takes.lock().unwrap().is_empty(), "no write watching, no take");
    w.on.store(true, SeqCst);
    fill(&mut im, LO + 0x20_0000, HI + 0x20_0000);
    assert_eq!(*w.takes.lock().unwrap(), vec![(LO + 0x20_0000, HI + 0x20_0000)]);
    assert_eq!(*w.premarked.lock().unwrap(), vec![(OTHER, OTHER + 0x1000)], "other bytes keep their marks");
}

/// The cause of each refused claim is counted by name (the stream row only counts refusals): a CPU store is `cpu_marked`, a reused allocation `lifetime`, a
/// fill with no claim `flip_unproven`. Negative controls: a fill the watch keeps, and a span an event cuts (no CPU-writer reason), name no cause.
#[test]
fn a_dropped_writable_fill_names_the_cause_that_ended_its_claim() {
    let w = Watch::up();
    let (mut im, t) = store(&w);
    fill(&mut im, LO, HI);
    im.fresh_flip();
    assert!(held(&im, LO, HI));
    assert!(im.refills.meta_writes.drop_causes.is_empty(), "a kept fill names nothing");
    t.invalidate(LO + 0x2000, 0x1000, Event::PortWrite);
    im.fresh_flip();
    assert!(im.refills.meta_writes.drop_causes.is_empty(), "an event cut has no CPU-writer reason");
    fill(&mut im, OTHER, OTHER + 0x8000);
    w.cpu_write(OTHER + 0x100, OTHER + 0x104);
    fill(&mut im, OTHER + 0x10_0000, OTHER + 0x10_8000);
    im.fresh_flip();
    w.lifetime.store(4, SeqCst);
    im.fresh_flip();
    w.on.store(false, SeqCst);
    fill(&mut im, OTHER + 0x20_0000, OTHER + 0x20_8000);
    im.fresh_flip();
    let causes = &im.refills.meta_writes.drop_causes;
    assert!(causes.contains(&("cpu_marked", 1)), "{causes:?}");
    assert!(causes.iter().any(|&(c, n)| c == "lifetime" && n >= 1), "{causes:?}");
    assert!(causes.contains(&("flip_unproven", 1)), "{causes:?}");
    let total: u64 = causes.iter().map(|c| c.1).sum();
    assert_eq!(total, im.refills.meta_writes.unproven_dropped[0], "every CPU-writable drop has one cause");
}

fn store(w: &Arc<Watch>) -> (NativeImages<ImageCensusOnly>, &'static Freshness) {
    let t: &'static Freshness = Box::leak(Box::new(Freshness::new()));
    let mut im = NativeImages::<ImageCensusOnly>::with_diagnostics();
    im.retirement.live_retire = true;
    im.freshness.fresh = crate::gpu::native_frame::streamnote::Cursor::over(t);
    im.refills.meta_writes.writers = Some(Box::new(Writers(w.clone())));
    (im, t)
}

fn fill(im: &mut NativeImages<ImageCensusOnly>, lo: u64, hi: u64) {
    ImageStore::meta_filled(im, GuestRange { base: lo, len: hi - lo }, 0xFFFF_FFFF);
}

fn held(im: &NativeImages<ImageCensusOnly>, lo: u64, hi: u64) -> bool {
    matches!(im.refills.meta.find(lo, hi), metaclear::Found::Whole(_)) && im.stale_carried_meta(lo, hi).is_ok()
}

fn counts(im: &NativeImages<ImageCensusOnly>) -> (u64, u64, [u64; 2]) {
    let w = &im.refills.meta_writes;
    (w.watch_kept, w.watch_refused, w.unproven_dropped)
}

/// Non-stale: the claim is taken at the note (no question then), each flip asks once, a store elsewhere and a map change that left the backing's
/// lifetime, exposure and single view alone keep it, and each check renews the stamp with the one taken before it.
#[test]
fn a_writable_fill_the_cpu_left_alone_is_carried_on_its_watch_claim() {
    let w = Watch::up();
    let (mut im, _) = store(&w);
    fill(&mut im, LO, HI);
    let c = im.refills.meta_writes.carried[0];
    assert!(matches!(c.proof, Proof::Unproven(why::FILL_CPU_WRITABLE)), "the writer flag still says unproven");
    let (b, s) = c.watch.expect("a claim on a watched writable backing");
    assert_eq!((b.physical, b.len, b.lifetime, s), (LO, HI - LO, 3, 10));
    assert!(w.asks().is_empty(), "nothing is asked when the fill is noted");
    w.cpu_write(HI, HI + 0x1000);
    w.generation.fetch_add(1, SeqCst);
    for _ in 0..3 {
        im.fresh_flip();
    }
    assert!(held(&im, LO, HI), "carried");
    let stamps: Vec<_> = w.asks().iter().map(|a| a.2).collect();
    assert_eq!(stamps, vec![10, 11, 11], "one question a flip, the claim renewed by the stamp before each check");
    assert_eq!(w.asks()[0], ((LO, HI), b, 10));
    assert_eq!(counts(&im), (3, 0, [0, 0]));
    assert_eq!(im.refills.meta_writes.carried_dropped, (0, 0));
}

/// Stale: a CPU store over a watched fill, before its first flip or after a renewal, drops it as before; a later flip asks nothing and revives nothing.
#[test]
fn a_cpu_write_over_a_watched_fill_makes_it_stale_and_nothing_revives_it() {
    let w = Watch::up();
    let (mut im, _) = store(&w);
    fill(&mut im, LO, HI);
    fill(&mut im, OTHER, OTHER + 0x8000);
    w.cpu_write(OTHER + 0x100, OTHER + 0x104);
    im.fresh_flip();
    assert!(held(&im, LO, HI));
    assert_eq!(im.stale_carried_meta(OTHER, OTHER + 0x8000), Err(why::FILL_STALE));
    assert_eq!(counts(&im), (1, 1, [1, 0]));
    w.cpu_write(LO + 0x4000, LO + 0x4004);
    im.fresh_flip();
    assert!(im.refills.meta_writes.carried.is_empty());
    assert_eq!(im.stale_carried_meta(LO, HI), Err(why::FILL_STALE));
    assert!(matches!(im.refills.meta.find(LO, HI), metaclear::Found::None));
    assert_eq!(counts(&im), (1, 2, [2, 0]));
    im.fresh_flip();
    assert_eq!(w.asks().len(), 3);
    assert_eq!(im.stale_carried_meta(LO, HI), Err(why::FILL_STALE));
}

/// Unknown: no write watching when noted keeps no claim (the old drop, nothing asked); watching lost by the flip refuses, never assumed.
#[test]
fn no_write_watch_keeps_no_claim_and_a_lost_watch_fails_closed() {
    let w = Watch::up();
    w.on.store(false, SeqCst);
    let (mut im, _) = store(&w);
    fill(&mut im, LO, HI);
    assert!(im.refills.meta_writes.carried[0].watch.is_none());
    im.fresh_flip();
    assert!(im.refills.meta_writes.carried.is_empty());
    assert_eq!(im.stale_carried_meta(LO, HI), Err(why::FILL_STALE));
    assert_eq!(counts(&im), (0, 0, [1, 0]));
    w.on.store(true, SeqCst);
    fill(&mut im, OTHER, OTHER + 0x8000);
    assert!(im.refills.meta_writes.carried[0].watch.is_some());
    w.on.store(false, SeqCst);
    im.fresh_flip();
    assert!(im.refills.meta_writes.carried.is_empty());
    assert_eq!(im.stale_carried_meta(OTHER, OTHER + 0x8000), Err(why::FILL_STALE));
    assert_eq!(counts(&im), (0, 1, [2, 0]));
    assert!(w.asks().is_empty(), "no stamp, no question");
}

/// Lifetimes: a released and reused allocation, and an exposure moved by a map of the bytes (an alias opened and closed between flips), end the
/// claim with no CPU mark at all.
#[test]
fn a_reused_or_reexposed_allocation_ends_the_claim() {
    let w = Watch::up();
    let (mut im, _) = store(&w);
    fill(&mut im, LO, HI);
    im.fresh_flip();
    assert!(held(&im, LO, HI));
    w.lifetime.store(4, SeqCst);
    im.fresh_flip();
    assert!(im.refills.meta_writes.carried.is_empty());
    assert_eq!(im.stale_carried_meta(LO, HI), Err(why::FILL_STALE));
    fill(&mut im, OTHER, OTHER + 0x8000);
    w.exposure.fetch_add(1, SeqCst);
    im.fresh_flip();
    assert!(im.refills.meta_writes.carried.is_empty());
    assert_eq!(im.stale_carried_meta(OTHER, OTHER + 0x8000), Err(why::FILL_STALE));
    assert_eq!(counts(&im), (1, 2, [2, 0]));
}

/// An import view's writers set no mark the watch sees: no claim when one is there at the note, a refusal (before any question) when one is at the flip.
#[test]
fn an_import_alias_keeps_no_claim_and_one_at_the_flip_refuses() {
    let w = Watch::up();
    w.import_alias.store(true, SeqCst);
    let (mut im, _) = store(&w);
    fill(&mut im, LO, HI);
    assert!(im.refills.meta_writes.carried[0].watch.is_none());
    im.fresh_flip();
    assert!(im.refills.meta_writes.carried.is_empty());
    w.import_alias.store(false, SeqCst);
    fill(&mut im, OTHER, OTHER + 0x8000);
    assert!(im.refills.meta_writes.carried[0].watch.is_some());
    w.import_alias.store(true, SeqCst);
    im.fresh_flip();
    assert!(im.refills.meta_writes.carried.is_empty());
    assert_eq!(im.stale_carried_meta(OTHER, OTHER + 0x8000), Err(why::FILL_STALE));
    assert_eq!(counts(&im), (0, 1, [2, 0]));
    assert!(w.asks().is_empty());
}

/// Event retirement is intact: an event after the fill's stamp cuts its span although the watch saw no store, and the pieces keep their own bytes'
/// backing (the next check of each passes on its own view).
#[test]
fn an_event_still_cuts_a_watched_fill_and_the_rest_keeps_its_own_bytes() {
    let w = Watch::up();
    let (mut im, t) = store(&w);
    fill(&mut im, LO, HI);
    t.invalidate(LO + 0x2000, 0x1000, Event::PortWrite);
    im.fresh_flip();
    let pieces: Vec<_> = im.refills.meta_writes.carried.iter().map(|c| (c.lo, c.hi, c.watch.map(|(b, _)| (b.physical, b.len)))).collect();
    assert_eq!(pieces, vec![(LO, LO + 0x2000, Some((LO, 0x2000))), (LO + 0x3000, HI, Some((LO + 0x3000, HI - LO - 0x3000)))]);
    assert_eq!(im.stale_carried_meta(LO + 0x2000, LO + 0x3000), Err(why::FILL_STALE));
    im.fresh_flip();
    assert_eq!(im.refills.meta_writes.carried.len(), 2);
    assert_eq!(counts(&im), (3, 0, [0, 0]));
}

/// A protected fill keeps its own proof: no claim, no watch question.
#[test]
fn a_protected_fill_takes_no_claim_and_asks_the_watch_nothing() {
    let w = Watch::up();
    w.protected.store(true, SeqCst);
    let (mut im, _) = store(&w);
    fill(&mut im, LO, HI);
    assert!(matches!(im.refills.meta_writes.carried[0].proof, Proof::Protected(_)));
    assert!(im.refills.meta_writes.carried[0].watch.is_none());
    im.fresh_flip();
    im.fresh_flip();
    assert!(held(&im, LO, HI));
    assert!(w.asks().is_empty());
    assert_eq!(counts(&im), (0, 0, [0, 0]));
}
