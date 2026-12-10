//! The stream-chunk source says when it cannot be trusted (rows L1-trw-0008, L1-trw-0009).
//!
//! The title's streaming code reaches the engine through one hook (`engine::tex_chunk_hook`, site `CTexture::SetCurrentStreamingChunk`,
//! see `streamnote`). Two states of that source are not "nothing was written", and neither is ever taken as fresh:
//!
//! * The hook ran and could not name its range (a chunk index below 0, the texture's chunk table, the chunk's entry or the texture's
//!   base unreadable, a size of 0, a base of 0, or a start that overflows). The title's own meaning of a negative chunk index or a
//!   zero base is not known (no primary source), so the strict reading: a write happened somewhere and nothing says where. Every
//!   held copy is stale ([`chunk_unproven`]: `Freshness::invalidate_all`, counted as [`DECODE_UNPROVEN`]).
//! * The hook is not installed (the tune `tex_chunk_mark` is 0, another eboot, or the fix's bytes did not match:
//!   `titlefix::applied("engine map (texture streaming)")` is false). No event can ever come from the title's streaming code, so no
//!   pure copy is held across a flip: it is retired there and made again at its next use. The row says so (`stream_hook_absent=1`)
//!   and the copies are counted under the named refusal `live_copy_freshness_unproven`.
//!
//! Cost: nothing on the normal path of a hook that decoded; one lock and one table clear per failed decode; per flip one call of the
//! source check (a scan of the title-fix table by name, a few dozen string compares, no allocation) and, only when the source is
//! absent, one retire plus one creation per held pure copy per flip.

use super::copyfresh::{self, Freshness};
#[cfg(test)]
use super::Cursor;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// The title fix that installs the hook (`titlefix::FIXES`), the fact [`source_present`] reads.
pub const SOURCE_FIX: &str = "engine map (texture streaming)";

/// Hook calls that ran and could not name their range (every held copy was dropped each time).
pub static DECODE_UNPROVEN: AtomicU64 = AtomicU64::new(0);
/// 1 when the last flip found the stream-chunk source absent, else 0.
pub static HOOK_ABSENT: AtomicU64 = AtomicU64::new(0);
/// Pure copies retired at a flip only because the source is absent (they would otherwise have been kept).
pub static HOOK_ABSENT_RETIRED: AtomicU64 = AtomicU64::new(0);

/// Whether the title's stream-chunk hook is installed (the install fact of `titlefix`).
pub fn source_present() -> bool {
    crate::titlefix::applied(SOURCE_FIX)
}

/// The hook ran and could not name the range it completed: nothing says what was written, so every held copy is stale.
pub fn chunk_unproven() {
    chunk_unproven_into(copyfresh::global());
}

/// [`chunk_unproven`] into a given table (the unit tests' own).
pub fn chunk_unproven_into(table: &Freshness) {
    DECODE_UNPROVEN.fetch_add(1, Relaxed);
    table.invalidate_all();
}

/// The hook decoded a chunk: guest `[base + offset, base + offset + len)` holds its final data. A start that overflows names no
/// range: [`chunk_unproven`]. Returns the interval raised as an event.
pub fn chunk_span(base: u64, offset: u64, len: u64) -> Option<(u64, u64)> {
    chunk_span_into(copyfresh::global(), base, offset, len)
}

/// [`chunk_span`] into a given table (the unit tests' own).
pub fn chunk_span_into(table: &Freshness, base: u64, offset: u64, len: u64) -> Option<(u64, u64)> {
    match base.checked_add(offset) {
        Some(start) => {
            super::chunk_done_into(table, start, len);
            Some((start, len))
        }
        None => {
            chunk_unproven_into(table);
            None
        }
    }
}

/// The `NFRAME LIVE` fields of this module.
pub fn row() -> String {
    let g = |a: &AtomicU64| a.load(Relaxed);
    row_of(g(&HOOK_ABSENT) != 0, g(&HOOK_ABSENT_RETIRED), g(&DECODE_UNPROVEN))
}

/// The fields for given values (`stream_hook_absent` is 1 or 0; never left out).
pub fn row_of(absent: bool, absent_retired: u64, decode_unproven: u64) -> String {
    format!(
        "stream_hook_absent={} stream_hook_absent_retired={absent_retired} tex_chunk_decode_unproven={decode_unproven}",
        u8::from(absent)
    )
}

/// The unit tests that count under [`DECODE_UNPROVEN`] hold this lock: the counter is the process's.
#[cfg(test)]
pub static COUNTER_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    fn table() -> &'static Freshness {
        Box::leak(Box::new(Freshness::new()))
    }

    #[test]
    fn a_decode_that_failed_drops_every_held_copy_and_is_counted() {
        let _g = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let t = table();
        let stamp = t.latest();
        let before = DECODE_UNPROVEN.load(Relaxed);
        chunk_unproven_into(t);
        assert_eq!(DECODE_UNPROVEN.load(Relaxed), before + 1);
        assert!(t.changed_since(&[(0xdead_0000, 1)], stamp), "a copy older than the drop is stale wherever it lies");
        assert!(t.row().contains("copy_fresh_drops=1"), "{}", t.row());
    }

    #[test]
    fn a_decode_that_succeeded_changes_nothing_but_one_interval() {
        let _g = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let t = table();
        let stamp = t.latest();
        let before = DECODE_UNPROVEN.load(Relaxed);
        assert_eq!(chunk_span_into(t, 0x1000_0000, 0x40, 0x100), Some((0x1000_0040, 0x100)));
        assert_eq!(DECODE_UNPROVEN.load(Relaxed), before, "not counted");
        assert!(t.row().contains("copy_fresh_drops=0"), "no drop");
        assert!(t.changed_since(&[(0x1000_0040, 1)], stamp));
        assert!(!t.changed_since(&[(0x2000_0000, 1)], stamp), "a copy elsewhere is not named");
    }

    #[test]
    fn a_start_that_overflows_names_no_range_and_drops_like_a_failed_decode() {
        let _g = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let t = table();
        let stamp = t.latest();
        let before = DECODE_UNPROVEN.load(Relaxed);
        assert_eq!(chunk_span_into(t, u64::MAX, 1, 0x100), None);
        assert_eq!(DECODE_UNPROVEN.load(Relaxed), before + 1);
        assert!(t.changed_since(&[(0xdead_0000, 1)], stamp));
        // The largest start that does not overflow is a range.
        assert_eq!(chunk_span_into(t, u64::MAX - 1, 1, 0x10), Some((u64::MAX, 0x10)));
    }

    #[test]
    fn the_row_names_both_states_with_a_value_each() {
        assert_eq!(row_of(true, 7, 3), "stream_hook_absent=1 stream_hook_absent_retired=7 tex_chunk_decode_unproven=3");
        assert_eq!(row_of(false, 0, 0), "stream_hook_absent=0 stream_hook_absent_retired=0 tex_chunk_decode_unproven=0");
        assert!(row().contains("stream_hook_absent=") && super::super::row().contains("tex_chunk_decode_unproven="));
    }

    #[test]
    fn the_source_is_absent_in_a_process_that_installed_no_title_fix() {
        // No title was patched in a unit test: `titlefix::applied` says false, and an engine cursor over the real source reads that as
        // absent (a missing hook is never defaulted to fresh).
        assert!(!source_present());
        assert!(Cursor::over(table()).source_absent());
        assert!(!Cursor::over(table()).with_source(|| true).source_absent());
        assert!(Cursor::over(table()).with_source(|| false).source_absent());
    }
}
