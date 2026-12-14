//! The title's stream-chunk hook against what it could not decode (rows L1-trw-0008, L1-trw-0009; `streamnote::hook`).
//! Made-up registers and made-up guest fields: no guest memory is read. The registers: r14 the texture, rbx (index 3) the chunk.

use super::*;
use crate::gpu::native_frame::copyfresh::Freshness;
use crate::gpu::native_frame::streamnote::{hook, COUNTER_LOCK};
use std::sync::atomic::Ordering::Relaxed;

const OBJECT: u64 = 0x5000_0000;
const CHUNKS: u64 = 0x6000_0000;
const BASE: u64 = 0x7000_0000;

fn regs(object: u64, chunk: u32) -> [u64; 16] {
    let mut r = [0u64; 16];
    r[14] = object;
    r[3] = u64::from(chunk);
    r
}

/// The texture's fields: [+0x70] the chunk table, [+0x98] the base; the entry `chunk * 0x48` has +4 the size, +8 the offset.
struct Guest {
    table: Option<u64>,
    base: Option<u64>,
    entry: Option<(u32, u64)>,
}

fn decode(g: &Guest, chunk: u32) -> Result<TextureChunk, u64> {
    let r = regs(OBJECT, chunk);
    decode_tex_chunk(
        r.as_ptr(),
        |object, field| {
            assert_eq!(object, OBJECT);
            match field {
                0x70 => g.table,
                0x98 => g.base,
                f => panic!("field {f:#x}"),
            }
        },
        |chunks, offset| {
            assert_eq!((chunks, offset), (CHUNKS, u64::from(chunk) * 0x48));
            g.entry
        },
    )
}

fn good() -> Guest {
    Guest { table: Some(CHUNKS), base: Some(BASE), entry: Some((0x2000, 0x4000)) }
}

fn leak() -> &'static Freshness {
    Box::leak(Box::new(Freshness::new()))
}

#[test]
fn every_decode_failure_drops_every_held_copy_and_counts() {
    let _g = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cases: [(&str, Result<TextureChunk, u64>); 7] = [
        ("chunk below 0", decode(&good(), 0xffff_ffff)),
        ("chunk index of i32::MIN", decode(&good(), 0x8000_0000)),
        ("chunk table unreadable", decode(&Guest { table: None, ..good() }, 3)),
        ("entry unreadable", decode(&Guest { entry: None, ..good() }, 3)),
        ("base unreadable", decode(&Guest { base: None, ..good() }, 3)),
        ("size 0", decode(&Guest { entry: Some((0, 0x4000)), ..good() }, 3)),
        ("base 0", decode(&Guest { base: Some(0), ..good() }, 3)),
    ];
    for (what, result) in cases {
        assert!(result.is_err(), "{what}: the decode must fail");
        let t = leak();
        let stamp = t.latest();
        let before = hook::DECODE_UNPROVEN.load(Relaxed);
        note_tex_chunk(t, &result);
        assert_eq!(hook::DECODE_UNPROVEN.load(Relaxed), before + 1, "{what}: counted");
        assert!(t.row().contains("copy_fresh_drops=1"), "{what}: invalidate_all ran: {}", t.row());
        assert!(t.changed_since(&[(0xdead_0000, 1)], stamp), "{what}: a copy anywhere, older than the drop, is stale");
    }
}

#[test]
fn the_failures_keep_their_own_reason_codes() {
    // The observer's two reasons are untouched by the engine's handling.
    assert_eq!(decode(&good(), 0xffff_ffff).err(), Some(publication::TEX_CHUNK_RANGE_INVALID));
    assert_eq!(decode(&Guest { table: None, ..good() }, 3).err(), Some(publication::TEX_CHUNK_FIELDS_MISSING));
    assert_eq!(decode(&Guest { base: Some(0), ..good() }, 3).err(), Some(publication::TEX_CHUNK_RANGE_INVALID));
}

#[test]
fn a_chunk_goes_to_the_native_ledger_or_to_the_old_core_never_both() {
    use std::cell::Cell;
    let c = decode(&good(), 3).ok().expect("decodes");
    for native in [true, false] {
        let (published, marked) = (Cell::new(None), Cell::new(None));
        let r = route_tex_chunk(native, &c, |s| published.set(Some(s)), |s, n| marked.set(Some((s, n))));
        assert_eq!(r, Some(native));
        if native {
            assert_eq!((published.get(), marked.get()), (Some(BASE + 0x4000), None), "native: published once, the old core untouched");
        } else {
            assert_eq!((published.get(), marked.get()), (None, Some((BASE + 0x4000, 0x2000))), "old core: marked as before, nothing published");
        }
    }
}

#[test]
fn a_start_that_overflows_reaches_neither_consumer() {
    let c = TextureChunk { object: OBJECT, chunk: 0, base: u64::MAX, offset: 1, size: 0x10 };
    for native in [true, false] {
        let r = route_tex_chunk(native, &c, |_| panic!("published an unnamed range"), |_, _| panic!("marked an unnamed range"));
        assert_eq!(r, None);
    }
}

#[test]
fn a_native_publication_is_ordered_after_the_stamp_taken_before_its_event() {
    use crate::gpu::native_frame::streamnote::publish::Publications;
    let _g = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (t, p) = (leak(), Publications::default());
    let c = decode(&good(), 1).ok().expect("decodes");
    // A copy over the chunk's memory was stamped now; then the hook runs: `before`, the event, the publication.
    let stamp = t.latest();
    let before = t.latest();
    note_tex_chunk(t, &Ok(c));
    route_tex_chunk(true, &c, |s| p.publish(c.base, s, c.size, before, None), |_, _| panic!("old core"));
    assert!(t.changed_since(&[(BASE + 0x4000, 1)], stamp), "the event names the copy");
    let claim = p.claim_since(&[(BASE, 0x8000)], stamp, &|_: &[crate::mem::DirectBacking]| -> Vec<bool> { Vec::new() });
    assert_eq!((claim.current, claim.unproven), (0, 1), "claimed by the copy's next use; no snapshot here, so never current");
}

#[test]
fn a_publication_entered_before_its_event_is_claimed_by_the_use_that_sees_the_event_and_is_ordered_exactly() {
    use crate::gpu::native_frame::streamnote::publish::{event_number, Publications};
    let _g = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (t, p) = (leak(), Publications::default());
    let c = decode(&good(), 1).ok().expect("decodes");
    // A copy over the chunk's memory was stamped, then another writer's event raced in ahead of the chunk's own.
    let stamp = t.latest();
    let before = t.latest();
    let none = |_: &[crate::mem::DirectBacking]| -> Vec<bool> { Vec::new() };
    route_tex_chunk(true, &c, |s| p.publish_unsettled(c.base, s, c.size, before, None), |_, _| panic!("old core"));
    // The hook's order: the publication exists before the event does, so no use can see the event and miss it.
    assert!(!t.changed_since(&[(BASE + 0x4000, 1)], stamp), "no event yet");
    t.invalidate(0x10, 0x10, crate::gpu::native_frame::copyfresh::Event::PortWrite);
    note_tex_chunk(t, &Ok(c));
    let start = BASE + 0x4000;
    p.settle(start, c.size, before, event_number(t, before, start, c.size));
    assert_eq!(p.counts().order_settled, 1);
    assert!(t.changed_since(&[(start, 1)], stamp));
    // A copy stamped between the other writer's event and the chunk's (stale: the chunk's event is above it) still claims it.
    assert_eq!(p.claim_since(&[(start, 1)], stamp + 1, &none).unproven, 1);
    // A copy stamped after the chunk's event holds its bytes: nothing to claim, a second use finds nothing.
    p.publish_unsettled(c.base, start + 0x8000, c.size, before, None);
    p.settle(start + 0x8000, c.size, before, Some(t.latest()));
    assert_eq!(p.claim_since(&[(start + 0x8000, 1)], t.latest(), &none), Default::default());
}

#[test]
fn a_decode_that_succeeds_raises_its_interval_and_drops_nothing() {
    let _g = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for chunk in [0u32, 1, 3, 0x7fff_ffff] {
        let result = decode(&good(), chunk);
        let c = result.ok().expect("decodes");
        let result = decode(&good(), chunk);
        assert_eq!((c.object, c.chunk, c.base, c.offset, c.size), (OBJECT, u64::from(chunk), BASE, 0x4000, 0x2000));
        let t = leak();
        let stamp = t.latest();
        let before = hook::DECODE_UNPROVEN.load(Relaxed);
        note_tex_chunk(t, &result);
        assert_eq!(hook::DECODE_UNPROVEN.load(Relaxed), before, "not counted");
        assert!(t.row().contains("copy_fresh_drops=0"), "{}", t.row());
        assert!(t.row().contains("copy_fresh_stream_chunks=1"), "{}", t.row());
        assert!(t.changed_since(&[(BASE + 0x4000, 1)], stamp), "the interval is named");
        assert!(!t.changed_since(&[(BASE + 0x6000, 1)], stamp), "its end is not");
        assert!(!t.changed_since(&[(0xdead_0000, 1)], stamp), "a copy elsewhere is not stale");
    }
}
