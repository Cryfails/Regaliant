//! The stream-source fields of the `NFRAME LIVE` status row (join of piece `trwstream`; `streamnote::row`).
//!
//! The title's stream-chunk source has named states that are not "nothing was written": the hook absent (`stream_hook_absent`,
//! `stream_hook_absent_retired`), a chunk the engine could not decode (`tex_chunk_decode_unproven`) and a held copy no event covers
//! (`live_copy_freshness_unproven`). Each is a refusal or fallback of the engine, so each is counted where the run report shows it:
//! one value per field, on every row, never left out.
//!
//! Cost: the row is built once per status print, not per draw or dispatch. This adds eight relaxed atomic loads and one `format!`
//! of about 150 bytes to that print; no lock, no GPU work.

use super::super::streamnote;

/// `row` with the stream fields after it, one space between. Nothing in `row` is changed.
pub(super) fn join(row: String) -> String {
    join_with(row, &streamnote::row())
}

/// [`join`] for given stream fields (the unit tests give their own).
pub(super) fn join_with(mut row: String, stream: &str) -> String {
    row.reserve(stream.len() + 1);
    row.push(' ');
    row.push_str(stream);
    row
}

#[cfg(test)]
mod tests {
    use super::super::super::streamnote::{hook, COUNTER_LOCK};
    use super::*;
    use std::sync::atomic::Ordering::Relaxed;

    /// The value of the field `name` in `text` (the field must be there exactly once, as a whole word).
    fn field<'a>(text: &'a str, name: &str) -> &'a str {
        let hits: Vec<&str> = text.split(' ').filter_map(|w| w.strip_prefix(name).and_then(|r| r.strip_prefix('='))).collect();
        assert_eq!(hits.len(), 1, "{name} must be in the row exactly once: {text}");
        hits[0]
    }

    const NAMES: [&str; 8] = [
        "stream_chunks",
        "fresh_retired_flip",
        "fresh_retired_use",
        "fresh_events_lost",
        streamnote::UNPROVEN,
        "stream_hook_absent",
        "stream_hook_absent_retired",
        "tex_chunk_decode_unproven",
    ];

    #[test]
    fn the_live_row_text_contains_every_stream_field_once_with_a_number() {
        let row = join("NFRAME LIVE imports=3".to_string());
        for n in NAMES {
            let v = field(&row, n);
            assert!(v.parse::<u64>().is_ok(), "{n}={v} is not a count: {row}");
        }
        assert!(matches!(field(&row, "stream_hook_absent"), "0" | "1"), "{row}");
    }

    #[test]
    fn the_hook_absent_field_is_there_in_both_states_and_so_are_its_counts() {
        for (absent, flag) in [(false, "0"), (true, "1")] {
            let row = join_with("NFRAME LIVE x=1".into(), &hook::row_of(absent, 7, 3));
            assert_eq!(field(&row, "stream_hook_absent"), flag, "{row}");
            assert_eq!(field(&row, "stream_hook_absent_retired"), "7", "{row}");
            assert_eq!(field(&row, "tex_chunk_decode_unproven"), "3", "{row}");
        }
        let zero = join_with("NFRAME LIVE x=1".into(), &hook::row_of(false, 0, 0));
        assert_eq!(field(&zero, "stream_hook_absent_retired"), "0", "a zero count is printed, never left out: {zero}");
        assert_eq!(field(&zero, "tex_chunk_decode_unproven"), "0", "{zero}");
    }

    #[test]
    fn a_decode_that_failed_shows_in_the_row_by_the_count_the_engine_keeps() {
        let _g = COUNTER_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let before: u64 = field(&join(String::new()), "tex_chunk_decode_unproven").parse().unwrap();
        hook::DECODE_UNPROVEN.fetch_add(5, Relaxed);
        let after: u64 = field(&join(String::new()), "tex_chunk_decode_unproven").parse().unwrap();
        assert_eq!(after, before + 5);
        // Put the shared count back for the tests that compare it to their own.
        hook::DECODE_UNPROVEN.fetch_sub(5, Relaxed);
    }

    #[test]
    fn the_other_row_fields_are_unchanged() {
        let base = "NFRAME LIVE imports=3 draws_done=9 costs=always gpu_ms=1.5 word_book_overflow=0".to_string();
        let row = join(base.clone());
        assert!(row.starts_with(&base), "the old fields keep their text and their place: {row}");
        assert_eq!(row.as_bytes()[base.len()], b' ', "one space between: {row}");
        assert!(field(&row, "stream_chunks").parse::<u64>().is_ok(), "{row}");
        // No old field is named like a stream field (the same name twice would hide one value).
        for n in NAMES {
            assert!(!base.contains(n));
        }
        assert_eq!(join_with(String::new(), "a=1"), " a=1");
    }
}
