//! Tests of what the port's fills tell the held-copy table (`copyfresh`): the bytes written, per form of result, and nothing
//! when nothing was written. Host memory stands in for the guest (the code takes addresses, it checks no map).

use super::*;
use crate::gpu::native_frame::copyfresh;
use std::io::{Error, ErrorKind};

/// A host buffer of 0x4000 bytes standing in for guest memory (a new one per test, so tests do not share addresses).
struct Guest(Vec<u64>);
impl Guest {
    fn new() -> Guest {
        Guest(vec![0u64; 0x800])
    }
    fn base(&self) -> u64 {
        self.0.as_ptr() as u64
    }
}

/// One held copy of `len` bytes at `at` (stamp taken first, as a reader does).
type Held = (&'static str, u64, u64, u64);

fn held_over(spans: &[(&'static str, u64, u64)]) -> Vec<Held> {
    let f = copyfresh::global();
    spans.iter().map(|&(n, a, l)| (n, a, l, f.stamp())).collect()
}

fn retired(h: &[Held]) -> Vec<&'static str> {
    let f = copyfresh::global();
    h.iter().filter(|&&(_, a, l, s)| f.changed_since(&[(a, l)], s)).map(|h| h.0).collect()
}

/// Copies held around a fill of `[base + 0x100, base + 0x100 + n)`: 1 byte before it, its first byte, its last byte, 1 byte
/// after it, and a copy far away.
fn around(g: &Guest, n: u64) -> Vec<Held> {
    let a = g.base() + 0x100;
    held_over(&[("before", a - 1, 1), ("first", a, 1), ("last", a + n - 1, 1), ("after", a + n, 1), ("far", a + 0x2000, 1)])
}

/// The count each form of result writes of the range asked for (every value of the result: a short read, a full read, a read of
/// nothing, one that claims more than it was asked for, a copy that cannot be short, a failure), and none when the operation is
/// a write from the guest.
#[test]
fn kernel_fill_written_counts_per_form_of_result() {
    const LEN: u64 = 0x1000;
    let ok = |n: usize| -> io::Result<usize> { Ok(n) };
    let cases: [(&str, io::Result<usize>, u64); 5] = [
        ("short read", ok(0x234), 0x234),
        ("full read", ok(0x1000), 0x1000),
        ("read of nothing", ok(0), 0),
        ("more than asked", ok(0x2000), 0x1000),
        ("failed read", Err(Error::from(ErrorKind::Other)), LEN),
    ];
    for (name, r, want) in &cases {
        assert_eq!(written(true, LEN, r), *want, "{name}");
        assert_eq!(written(false, LEN, r), 0, "{name}: a write from the guest changes no guest byte");
    }
    let copy: io::Result<()> = Ok(());
    assert_eq!(written(true, LEN, &copy), LEN, "a copy of the whole range");
    assert_eq!(written(false, LEN, &copy), 0);
    let failed_copy: io::Result<()> = Err(Error::from_raw_os_error(998));
    assert_eq!(written(true, LEN, &failed_copy), LEN, "a failed copy: the whole range is the bound");
    assert_eq!(written(true, 0, &copy), 0, "a range of nothing");
}

/// Where the change matters: a partial read retires the copies over the bytes it wrote and no copy beyond them; the copy over
/// the first unwritten byte stays.
#[test]
fn kernel_fill_partial_read_notes_only_the_bytes_written() {
    let g = Guest::new();
    let a = g.base() + 0x100;
    let h = around(&g, 0x200);
    // 0x200 bytes written of the 0x1000 asked for.
    note(a, 0x1000, true, &io::Result::<usize>::Ok(0x200));
    assert_eq!(retired(&h), vec!["first", "last"]);
}

/// A full read, and a copy that cannot be short, retire the copies over the whole range, still leaving the ones outside.
#[test]
fn kernel_fill_full_read_notes_the_whole_range() {
    let g = Guest::new();
    let a = g.base() + 0x100;
    let h = around(&g, 0x1000);
    note(a, 0x1000, true, &io::Result::<usize>::Ok(0x1000));
    assert_eq!(retired(&h), vec!["first", "last"]);
    let g2 = Guest::new();
    let a2 = g2.base() + 0x100;
    let h2 = around(&g2, 0x300);
    note(a2, 0x300, true, &io::Result::<()>::Ok(()));
    assert_eq!(retired(&h2), vec!["first", "last"]);
}

/// A failed fill retires the copies over the whole range asked for (how far it got is not reported), none beyond it.
#[test]
fn kernel_fill_failed_read_notes_the_whole_range_asked_for() {
    let g = Guest::new();
    let a = g.base() + 0x100;
    let h = around(&g, 0x400);
    note(a, 0x400, true, &io::Result::<usize>::Err(Error::from(ErrorKind::UnexpectedEof)));
    assert_eq!(retired(&h), vec!["first", "last"]);
}

/// The must-change-nothing cases: a read that wrote nothing, a write from the guest to a file, a range of nothing.
#[test]
fn kernel_fill_a_fill_that_wrote_nothing_notes_nothing() {
    let g = Guest::new();
    let a = g.base() + 0x100;
    let h = around(&g, 0x400);
    note(a, 0x400, true, &io::Result::<usize>::Ok(0));
    note(a, 0x400, false, &io::Result::<usize>::Ok(0x400));
    note(a, 0x400, false, &io::Result::<usize>::Err(Error::from(ErrorKind::Other)));
    note(a, 0, true, &io::Result::<()>::Ok(()));
    assert_eq!(retired(&h), Vec::<&str>::new());
}

/// Through `kernel_io` itself (the path every kernel read takes): the result of the operation decides the range noted.
#[test]
fn kernel_fill_kernel_io_notes_what_the_operation_returned() {
    let what = || "test".to_string();
    // A short read of 0x80 of 0x1000 asked.
    let g = Guest::new();
    let a = g.base() + 0x100;
    let h = around(&g, 0x80);
    let r = crate::mem::kernel_io(&what, a, 0x1000, true, || Ok(0x80usize));
    assert_eq!(r.unwrap(), 0x80);
    assert_eq!(retired(&h), vec!["first", "last"]);
    // A read of nothing, and a write from the guest: nothing.
    let g = Guest::new();
    let a = g.base() + 0x100;
    let h = around(&g, 0x80);
    assert_eq!(crate::mem::kernel_io(&what, a, 0x1000, true, || Ok(0usize)).unwrap(), 0);
    assert_eq!(crate::mem::kernel_io(&what, a, 0x1000, false, || Ok(0x1000usize)).unwrap(), 0x1000);
    assert_eq!(retired(&h), Vec::<&str>::new());
    // A failure that is not retried: the whole range asked for.
    let g = Guest::new();
    let a = g.base() + 0x100;
    let h = around(&g, 0x80);
    let r = crate::mem::kernel_io(&what, a, 0x80, true, || -> io::Result<usize> { Err(Error::from(ErrorKind::Other)) });
    assert!(r.is_err());
    assert_eq!(retired(&h), vec!["first", "last"]);
}

/// The pages a new mapping was given: each run of adjacent pages is one event over exactly that run; the page between two runs
/// and the ones outside stay.
#[test]
fn kernel_fill_note_pages_notes_each_run_of_adjacent_pages() {
    const P: u64 = 0x1000;
    let g = Guest::new();
    let b = g.base() & !(P - 1);
    // Pages 1, 2 (a run), 4 (alone); page 3 and page 0 not copied.
    let pages = [b + P, b + 2 * P, b + 4 * P];
    let h = held_over(&[("page0", b, 1), ("page1", b + P, 1), ("page2 end", b + 3 * P - 1, 1), ("page3", b + 3 * P, 1), ("page4", b + 4 * P, 1), ("page5", b + 5 * P, 1)]);
    note_pages(&pages, P);
    assert_eq!(retired(&h), vec!["page1", "page2 end", "page4"]);
    // No page: nothing.
    let h = held_over(&[("any", b, 8 * P)]);
    note_pages(&[], P);
    assert_eq!(retired(&h), Vec::<&str>::new());
}
