//! The title's published chunks claimed by the live store's uses (`streamnote::publish`, `images/fresh.rs`), and a flip that keeps
//! GPU-made contents newer than every event over them. Made-up backings: lifetime 3 is alive, any other was released or reused.

use super::*;
use crate::gpu::native_frame::streamnote::publish::Publications;
use crate::mem::DirectBacking;

fn alive(bs: &[DirectBacking]) -> Vec<bool> {
    bs.iter().map(|b| b.lifetime == 3).collect()
}

fn ledger() -> &'static Publications {
    Box::leak(Box::default())
}

fn run(lifetime: u64) -> Option<Vec<DirectBacking>> {
    Some(vec![DirectBacking { physical: 0x8000_0000, len: 0x100, lifetime, exposure: 0 }])
}

/// A live store over `t` claiming from `p`.
fn store_with(t: &'static Freshness, p: &'static Publications, made: &[(u64, u64)]) -> NativeImages {
    let mut s = store(t, &[]);
    s.freshness.fresh = Cursor::over(t).with_source(|| true).with_publications(p, alive);
    for &(base, raw) in made {
        s.fresh_use(base);
        s.surf_insert(base, entry(base, raw));
    }
    s
}

#[test]
fn the_first_use_of_a_texture_after_its_chunk_was_published_claims_it_once_with_its_lifetime_current() {
    let (t, p) = (table(), ledger());
    let before = t.latest();
    chunk_done_into(t, A + 0x40, 0x100);
    p.publish(A, A + 0x40, 0x100, before, run(3));
    let mut s = store_with(t, p, &[(A, 0x11)]);
    assert_eq!(p.counts().use_current, 1, "the creating use read the chunk's own bytes");
    assert_eq!(p.pending(), 0);
    // Later uses of the held copy: no event since its stamp, nothing to claim, nothing counted again.
    s.fresh_use(A);
    s.fresh_use(A);
    assert_eq!(image_of(&s, A), Some(0x11));
    assert_eq!(p.counts().use_current, 1);
    finish(s);
}

#[test]
fn a_chunk_whose_memory_was_reused_before_the_first_use_is_counted_stale_not_current() {
    let (t, p) = (table(), ledger());
    p.publish(A, A, 0x100, t.latest(), run(9));
    chunk_done_into(t, A, 0x100);
    let s = store_with(t, p, &[(A, 0x11)]);
    let n = p.counts();
    assert_eq!((n.use_current, n.use_lifetime_stale), (0, 1));
    finish(s);
}

#[test]
fn a_held_copy_retired_by_a_later_chunk_claims_that_chunk_and_not_the_one_already_in_it() {
    let (t, p) = (table(), ledger());
    let mut s = store_with(t, p, &[(A, 0x11), (B, 0x22)]);
    let before = t.latest();
    chunk_done_into(t, A + 0x40, 0x100);
    p.publish(A, A + 0x40, 0x100, before, run(3));
    // B's chunk is published over B's memory: B's use is not A's.
    let before = t.latest();
    chunk_done_into(t, B, 0x100);
    p.publish(B, B, 0x100, before, run(3));
    s.fresh_use(A);
    assert!(!held(&s, A), "retired: the use makes it again from the completed bytes");
    assert_eq!((p.counts().use_current, p.pending()), (1, 1));
    s.fresh_use(B);
    assert_eq!((p.counts().use_current, p.pending()), (2, 0));
    finish(s);
}

#[test]
fn gpu_made_contents_newer_than_a_chunk_event_are_kept_at_the_flip_and_an_event_after_them_still_retires() {
    let (t, p) = (table(), ledger());
    // An unrelated event first, so the stamps below are not 0 (0 means "no stamp": the old retire).
    t.invalidate(0x9000_0000, 8, Event::PortWrite);
    let mut s = store_with(t, p, &[]);
    // The chunk over A completes, then the use makes A from its bytes and a command writes A.
    chunk_done_into(t, A, size());
    s.fresh_use(A);
    s.surf_insert(A, entry(A, 0x11));
    s.active.surfaces.get_mut(&A).unwrap().native_made = true;
    // B is made, written, and then a chunk over B completes after it.
    s.fresh_use(B);
    s.surf_insert(B, entry(B, 0x22));
    s.active.surfaces.get_mut(&B).unwrap().native_made = true;
    chunk_done_into(t, B, size());
    let (retired, _) = s.fresh_flip();
    assert_eq!(retired, 1);
    assert!(held(&s, A), "the event over A predates A's stamp: its GPU writes are newer and stay");
    assert!(!held(&s, B), "the event over B came after B's stamp: retired as before");
    assert_eq!(p.counts().gpu_newer_kept, 1);
    finish(s);
}
