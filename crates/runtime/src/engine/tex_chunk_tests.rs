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
