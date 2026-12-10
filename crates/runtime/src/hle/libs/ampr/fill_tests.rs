//! Tests of the archive/file/memory reads of the APR (`read_into`) against the held-copy table (`copyfresh`): each read notes
//! exactly the guest bytes it wrote, a partial read that then fails (EIO) included, and a read that wrote nothing notes
//! nothing. Host memory stands in for the guest; files are registered directly in the table of file ids.

use super::*;
use crate::gpu::native_frame::copyfresh;
use std::io::Write;

struct Guest(Vec<u64>);
impl Guest {
    fn new() -> Guest {
        Guest(vec![0u64; 0x1000])
    }
    fn dest(&self) -> u64 {
        self.0.as_ptr() as u64 + 0x100
    }
}

/// Registers a file (never resolved through a path) and returns its id.
fn register(at: crate::hle::kernel::fs::Found, size: u64, mem: Option<Vec<u8>>) -> u32 {
    let mut g = FILES.lock();
    let t = g.get_or_insert_with(Default::default);
    t.files.push(Arc::new(AprFile { path: "fill-test".into(), at, size, handle: Mutex::new(None), mem: mem.map(Arc::new) }));
    t.files.len() as u32
}

/// A host file with `n` bytes of 0xab, in the temp folder under a name of its own.
fn host_file(tag: &str, n: usize) -> std::path::PathBuf {
    let p = std::env::temp_dir().join(format!("dsport-ampr-fill-{}-{tag}.bin", std::process::id()));
    std::fs::File::create(&p).unwrap().write_all(&vec![0xabu8; n]).unwrap();
    p
}

type Held = (&'static str, u64, u64);

/// Copies held (stamp first) at the first byte, the last byte of the first `n` bytes of `dest`, the byte after them, and the one
/// before `dest`.
fn held(dest: u64, n: u64) -> Vec<(Held, u64)> {
    let f = copyfresh::global();
    [("before", dest - 1, 1), ("first", dest, 1), ("last", dest + n - 1, 1), ("after", dest + n, 1)].iter().map(|&h| (h, f.stamp())).collect()
}

fn retired(h: &[(Held, u64)]) -> Vec<&'static str> {
    let f = copyfresh::global();
    h.iter().filter(|&&((_, a, l), s)| f.changed_since(&[(a, l)], s)).map(|h| h.0 .0).collect()
}

/// The port's memory-served file (a title file it extends): the whole read is one copy, noted whole.
#[test]
fn ampr_fill_a_memory_read_notes_its_range() {
    let g = Guest::new();
    let id = register(crate::hle::kernel::fs::Found::Host(std::path::PathBuf::new()), 0x800, Some(vec![7u8; 0x800]));
    let h = held(g.dest(), 0x400);
    assert_eq!(read_into(id, g.dest(), 0x400, 0x100), Ok(()));
    assert_eq!(retired(&h), vec!["first", "last"]);
    assert_eq!(unsafe { *(g.dest() as *const u8) }, 7);
}

/// A host file read in full notes the whole range, none beyond it.
#[test]
fn ampr_fill_a_full_file_read_notes_the_whole_range() {
    let g = Guest::new();
    let p = host_file("full", 0x3000);
    let id = register(crate::hle::kernel::fs::Found::Host(p.clone()), 0x3000, None);
    let h = held(g.dest(), 0x3000);
    assert_eq!(read_into(id, g.dest(), 0x3000, 0), Ok(()));
    assert_eq!(retired(&h), vec!["first", "last"]);
    let _ = std::fs::remove_file(p);
}

/// Where the change matters: the file is shorter than the id says (0x1800 bytes of the 0x4000 read). The read writes 0x1800
/// bytes, then reaches the end of the file and fails with EIO. The copies over the written bytes are retired; the copy over
/// the first byte it never wrote is not.
#[test]
fn ampr_fill_a_partial_read_that_then_fails_notes_only_the_bytes_written() {
    let g = Guest::new();
    let p = host_file("partial", 0x1800);
    let id = register(crate::hle::kernel::fs::Found::Host(p.clone()), 0x4000, None);
    let d = g.dest();
    let f = copyfresh::global();
    let spans = [("first", d, 1u64), ("last written", d + 0x17ff, 1), ("first unwritten", d + 0x1800, 1), ("far", d + 0x3fff, 1)];
    let h: Vec<(Held, u64)> = spans.iter().map(|&s| (s, f.stamp())).collect();
    assert_eq!(read_into(id, d, 0x4000, 0), Err(EIO));
    assert_eq!(retired(&h), vec!["first", "last written"]);
    assert_eq!(unsafe { *((d + 0x17ff) as *const u8) }, 0xab, "the bytes the read wrote are in the guest");
    let _ = std::fs::remove_file(p);
}

/// The must-change-nothing cases: a read that wrote nothing (the file is empty: EIO at once), a read past the end of the file
/// (EINVAL before any write), a file id that does not exist (EBADF), and a read of the memory-served file past its end.
#[test]
fn ampr_fill_a_read_that_wrote_nothing_notes_nothing() {
    let g = Guest::new();
    let d = g.dest();
    let p = host_file("empty", 0);
    let id = register(crate::hle::kernel::fs::Found::Host(p.clone()), 0x1000, None);
    let h = held(d, 0x1000);
    assert_eq!(read_into(id, d, 0x1000, 0), Err(EIO));
    assert_eq!(read_into(id, d, 0x1000, 0x10), Err(EINVAL), "past the end of the file");
    assert_eq!(read_into(0xfff_fff0, d, 0x1000, 0), Err(EBADF));
    assert_eq!(read_into(0, d, 0x1000, 0), Err(EBADF));
    assert_eq!(retired(&h), Vec::<&str>::new());
    let _ = std::fs::remove_file(p);
}
