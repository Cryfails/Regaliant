//! What the port's own fills of guest memory tell the held-copy table (`gpu::native_frame::copyfresh`): the bytes a fill wrote,
//! no more, no fewer, as an event at the fill's completion point.
//!
//! Which writes are events. A held copy is proven fresh only over pages the game's own code cannot write (`copyfresh::Basis`
//! `ReadOnlyPages`); there the only writers left are the port's own code that writes past the page protection: the kernel-mode
//! file reads into a guest buffer (`kernel_io`, with `track::host_write` first), the archive read, the memory the port gives a
//! new mapping (zeroed after a decommit, parked pages copied in), and the APR record that writes an address
//! (`hle/libs/ampr.rs`). Writes an HLE call makes through a pointer the title handed it (out-parameters, command buffer records,
//! decoded audio) go to pages the title may write itself; `copyfresh` leaves those pages `WritablePages`, the named refusal
//! `live_copy_freshness_unproven`, whether or not they are noted.
//!
//! What a fill wrote, per result of the operation (`GuestFill`):
//! * `Ok(n)` of a read: `n` bytes (the count the operation itself returns; a short read writes a short range; `Ok(0)` writes
//!   nothing and notes nothing). `Ok(())` of a copy that cannot be short: the whole range asked for.
//! * `Err(_)`: how far the operation got is not reported (a file read can fail after earlier blocks reached the buffer, the
//!   archive reader keeps its progress to itself), so the whole range asked for is noted. That is the bound that never
//!   misses a written byte; it can only retire a copy early (the next use rebuilds it from the current bytes).
//! * A write from the guest to a file (`into_guest` false) changes no guest byte: nothing is noted.
//!
//! Cost: one comparison and, when bytes were written, one range insert in the held-copy table (one mutex), once per
//! operation attempt; no work per page, per draw or per flip.

use std::io;

/// A result value of a kernel-mode operation that says how many guest bytes it wrote.
pub trait GuestFill {
    /// The bytes written of the `requested` ones (never more than `requested`).
    fn filled(&self, requested: u64) -> u64;
}

/// A read: the byte count it returned.
impl GuestFill for usize {
    fn filled(&self, requested: u64) -> u64 {
        (*self as u64).min(requested)
    }
}

/// A copy of exactly the range asked for.
impl GuestFill for () {
    fn filled(&self, requested: u64) -> u64 {
        requested
    }
}

/// The bytes of guest memory the operation that returned `r` wrote, out of `[base, base + len)` (the rule of the module text).
pub fn written<T: GuestFill>(into_guest: bool, len: u64, r: &io::Result<T>) -> u64 {
    if !into_guest {
        return 0;
    }
    match r {
        Ok(v) => v.filled(len),
        Err(_) => len,
    }
}

/// Exercise held-copy invalidation without a live mapping snapshot.
#[cfg(test)]
pub(crate) fn note<T: GuestFill>(base: u64, len: u64, into_guest: bool, r: &io::Result<T>) {
    note_at(base, len, into_guest, r, None);
}

pub(super) fn note_at<T: GuestFill>(
    base: u64, len: u64, into_guest: bool, r: &io::Result<T>, generation: Option<u64>,
) {
    let n = written(into_guest, len, r);
    if n != 0 {
        use crate::gpu::native_frame::{copyfresh, wwprobe};
        copyfresh::note_port_write(base, n);
        if generation.is_some() {
            super::record_cpu_port_write(base, n, generation.filter(|_| r.is_ok()));
        }
        wwprobe::note_port_observation(base, n);
    }
}

/// Notes the pages a new mapping was given: `pages` are ascending addresses of `page`-byte pieces; each run of adjacent ones
/// is one event (not one per page).
pub fn note_pages(pages: &[u64], page: u64) {
    let mut i = 0;
    while i < pages.len() {
        let start = pages[i];
        let mut end = start + page;
        i += 1;
        while i < pages.len() && pages[i] == end {
            end += page;
            i += 1;
        }
        crate::gpu::native_frame::wwprobe::note_port_write(start, end - start);
    }
}

#[cfg(test)]
mod tests;
