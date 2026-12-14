//! path86: whole GPU covers of a held colour target's DCC keys retire a stale span only when every cover is newer than what made it stale. A CPU-writable
//! fill whose write watch is refused at a flip lost its proof at an unknown time: covers recorded before that flip never count. A CPU event between
//! covers outdates the older ones. Nothing here reads guest memory; the covers stand for recorded passes (`record_color_stores`), not GPU completion.

use super::*;
use crate::gpu::native_frame::copyfresh::{Event, Freshness};
use crate::gpu::native_frame::images::tests::refill::entry;
use crate::gpu::native_frame::issue::seam::ImageStore;
use crate::mem::cell_watch::Refusal;
use crate::mem::DirectBacking;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::Arc;

const BASE: u64 = 0x10_c125_0000;
const META: GuestRange = GuestRange { base: 0x10_ea7f_8000, len: 0x48000 };

/// CPU-writable direct memory under a watch whose answer the test sets: `true` stands for a CPU write mark since the claim.
struct Watched(Arc<AtomicBool>);

impl WriterProof for Watched {
    fn generation(&self) -> u64 { 1 }
    fn backing(&self, lo: u64, hi: u64) -> Option<DirectBacking> {
        Some(DirectBacking { physical: lo, len: hi - lo, lifetime: 1, exposure: 0 })
    }
    fn current(&self, backings: &[DirectBacking]) -> Vec<bool> { vec![false; backings.len()] }
    fn watch_stamp(&self) -> Option<u64> { Some(10) }
    fn unwritten_since(&self, _: (u64, u64), _: DirectBacking, _: u64, _: u64) -> Result<(), Refusal> {
        if self.0.load(SeqCst) { Err(Refusal::Marked) } else { Ok(()) }
    }
}

/// A held two-layer RGBA16F colour target with its DCC keys at `META`, its own event table, and the bind's fill taken (the clear is the image's).
fn target() -> (NativeImages, Arc<AtomicBool>, &'static Freshness) {
    let (w, h) = (3839, 2159);
    let words = [
        (BASE >> 8) as u32, (71 << 20) | ((w & 3) << 30), (w >> 2) | (h << 14),
        4 | (5 << 3) | (6 << 6) | (7 << 9) | (27 << 20) | (9 << 28), 0, 0,
        DCC_ENABLE | DCC_PIPE_ALIGNED | DCC_ALPHA_ON_MSB | (((META.base >> 8) as u32) << 24),
        (META.base >> 16) as u32,
    ];
    let s = texture_spec(&words).unwrap();
    let mut im = NativeImages::new();
    im.retirement.live_retire = true;
    im.surf_insert(BASE, entry(BASE, s.layout.as_ref().unwrap().clone(), s.format, Made::Color, 1, 2));
    im.note_compression(BASE, true);
    im.meta_note_dcc(BASE, META.base, META.len);
    let table: &'static Freshness = Box::leak(Box::new(Freshness::new()));
    im.freshness.fresh = crate::gpu::native_frame::streamnote::Cursor::over(table);
    let marked = Arc::new(AtomicBool::new(false));
    im.refills.meta_writes.writers = Some(Box::new(Watched(marked.clone())));
    ImageStore::meta_filled(&mut im, META, 0);
    im.refills.meta.take(META.base, META.base + META.len);
    assert!(im.refills.meta_writes.carried.iter().all(|c| c.watch.is_some()), "a watched CPU-writable fill");
    (im, marked, table)
}

fn flip(im: &mut NativeImages) {
    im.meta_carried_flip(im.freshness.fresh.stamp());
}

/// Positive: after a real loss (watch refused), two new layer covers retire the stale span and the bind's held check passes. Negative inside it: the
/// layer covered before the loss does not count, so one new layer leaves the span stale.
#[test]
fn covers_after_a_refused_watch_retire_the_stale_keys_and_older_covers_do_not() {
    let (mut im, marked, _) = target();
    im.target_proved_dcc_overwrite(BASE, 0, 0);
    assert_eq!(im.refills.meta_writes.superseded, 0, "one layer of two");
    marked.store(true, SeqCst);
    flip(&mut im);
    assert_eq!(im.refills.meta_writes.watch_refused, 1, "the CPU-writable fill really lost its proof");
    assert_eq!(im.stale_held_meta(BASE), Err(why::FILL_STALE));
    im.target_proved_dcc_overwrite(BASE, 0, 1);
    assert_eq!(im.refills.meta_writes.stale_retired, 0, "the layer 0 cover is older than the loss");
    assert_eq!(im.stale_held_meta(BASE), Err(why::FILL_STALE));
    im.target_proved_dcc_overwrite(BASE, 0, 0);
    assert_eq!(im.refills.meta_writes.stale_retired, 1, "both layers were covered after the loss");
    assert_eq!(im.stale_held_meta(BASE), Ok(()));
    assert!(im.stale_carried_meta(META.base, META.base + META.len).is_ok());
    im.active.surfaces.clear();
}

/// Control: a kept watch is no loss. The cover before the flip still counts, and the second layer retires the carried fill with no stale mark.
#[test]
fn a_kept_watch_keeps_the_covers_taken_before_the_flip() {
    let (mut im, _, _) = target();
    im.target_proved_dcc_overwrite(BASE, 0, 0);
    flip(&mut im);
    assert_eq!(im.refills.meta_writes.watch_kept, 1);
    im.target_proved_dcc_overwrite(BASE, 0, 1);
    assert_eq!(im.refills.meta_writes.superseded, 1);
    flip(&mut im);
    assert_eq!(im.stale_held_meta(BASE), Ok(()));
    assert_eq!(im.refills.meta_writes.stale_retired, 0, "nothing went stale");
    im.active.surfaces.clear();
}

/// Negative with versions: a CPU event over the keys between the two covers outdates the first; the whole record refuses and starts over. Positive:
/// two covers after the event retire the span.
#[test]
fn a_cpu_event_between_covers_refuses_until_a_newer_whole_cover() {
    let (mut im, marked, table) = target();
    marked.store(true, SeqCst);
    flip(&mut im);
    assert_eq!(im.stale_held_meta(BASE), Err(why::FILL_STALE));
    im.target_proved_dcc_overwrite(BASE, 0, 0);
    table.invalidate(META.base + 0x100, 0x100, Event::PortWrite);
    im.target_proved_dcc_overwrite(BASE, 0, 1);
    assert_eq!(im.refills.meta_writes.stale_retired, 0, "layer 0's cover is older than the CPU event");
    assert_eq!(im.stale_held_meta(BASE), Err(why::FILL_STALE));
    im.target_proved_dcc_overwrite(BASE, 0, 1);
    assert_eq!(im.stale_held_meta(BASE), Err(why::FILL_STALE), "the refused record started over: one layer of two");
    im.target_proved_dcc_overwrite(BASE, 0, 0);
    assert_eq!(im.refills.meta_writes.stale_retired, 1);
    assert_eq!(im.stale_held_meta(BASE), Ok(()));
    im.active.surfaces.clear();
}
