//! CPU-write evidence and physical allocation lifetime for the native renderer.
//! The kernel map still owns address resolution. Consumers own their cursors.
mod history;
pub(crate) use crate::mem::cell_watch as windows;
pub(crate) use history::{Allocations, CpuWrites};

/// Take marks without entering the reference renderer's copy cache. The same
/// reset ledger records these marks before any other CPU reader can advance.
pub(crate) fn take_written(base: u64, len: u64, pages: &mut Vec<u64>, who: usize) -> Option<()> {
    crate::mem::native_take_written(base, len, pages, who)
}

#[cfg(test)]
#[path = "resource/fixtures/o.rs"]
mod fixtures;
