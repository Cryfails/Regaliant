//! First sight of each kind of failure on a worker, including after the last
//! status sample. No command recording, queue waits or guest memory access.
//! Use the richer RefusedRing census for dependencies. These rows are keys,
//! never extra occurrences to add to the reader or consumer counts.
use std::cell::RefCell;
use std::collections::HashSet;
use std::sync::OnceLock;

type Key = (&'static str, &'static str, u32);

std::thread_local! {
    static SEEN: RefCell<HashSet<Key>> = RefCell::new(HashSet::new());
}

#[inline]
fn enabled() -> bool {
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    *ACTIVE.get_or_init(|| std::env::var("DS_LIVE_REFUSAL_CENSUS").as_deref() == Ok("1"))
}

// Keep the exact reader selector. In dispatch verdicts a detail can be a
// different refused writer sequence on every command. Keep its first example
// and let the writer census group those links by the original failure.
#[inline]
fn key(source: &'static str, name: &'static str, detail: u32) -> Key {
    (source, name, if source == "reader" { detail } else { super::NO_DETAIL })
}

#[inline]
pub(super) fn observe(source: &'static str, name: &'static str, detail: u32) {
    if !enabled() {
        return;
    }
    let fresh = SEEN.with(|seen| seen.borrow_mut().insert(key(source, name, detail)));
    if fresh {
        let reason = if source == "reader" { super::render_name(name, detail) } else { name.to_owned() };
        // Drop the thread-local borrow before formatting or logging.
        crate::info!("NFRAME LIVE REJECTION_KEY source={source} reason={reason} example_detail={detail:#x}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_keys_keep_selectors_and_do_not_duplicate_writer_sequences() {
        let mut seen = HashSet::new();
        assert!(seen.insert(key("reader", "unknown_op_", 0x39)));
        assert!(seen.insert(key("reader", "unknown_op_", 0x40)));
        assert!(!seen.insert(key("reader", "unknown_op_", 0x40)));
        for d in 0..10_000 {
            assert_eq!(seen.insert(key("dispatch", "unrun_writer_read", d)), d == 0);
        }
        assert!(seen.insert(key("ring", "unrun_writer_read", 0)));
        assert!(seen.insert(key("dispatch", "late_refusal", 1)));
        assert_eq!(seen.len(), 5);
    }
}
