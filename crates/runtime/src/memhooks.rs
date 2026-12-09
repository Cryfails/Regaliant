//! The memory system's announcements to the renderers: the host writing guest memory (file reads,
//! decompression, saves) and mapping or protection changes. Main's renderer hears them through its
//! write tracking (`gpu::track`, and from there its caches); the native renderer running on its
//! own (`native_rt::own`, NATIVE-DESIGN.md 7o) through its own parts, main's hearing nothing.

pub use crate::gpu::track::{REMAP_COMMIT, REMAP_DECOMMIT, REMAP_PROTECT};

/// Held while the host writes (`host_write`): the write's end told when it drops.
pub enum HostWrite {
    Main(#[allow(dead_code)] crate::gpu::track::HostWrite),
    Native(u64, u64),
}

impl Drop for HostWrite {
    fn drop(&mut self) {
        if let HostWrite::Native(base, len) = *self {
            // (After the write too: a look or a check between the two would take the first bytes.)
            crate::native_rt::ww::host_written(base, len);
            crate::native_rt::ww::zero_clear(base, len, crate::native_rt::ww::ZC_HOST);
            crate::native_rt::watch::host_write_end(base, len);
        }
    }
}

/// The host is about to write guest [base, base+len) in a way that cannot fault (a file read into
/// guest memory, decompression, a save): pages armed through the host are made writable first (a
/// kernel write into a read-only page fails instead of faulting), and the renderers are told
/// before and after the write (the guard's drop).
pub fn host_write(base: u64, len: u64) -> HostWrite {
    if crate::native_rt::own() {
        // (Held pages released first, their newest words put back: a kernel write fails on a
        // no-access page, and the write may cover a page in part.)
        crate::native_rt::hold::release_sync(base, len);
        crate::native_rt::ww::host_written(base, len);
        crate::native_rt::ww::zero_clear(base, len, crate::native_rt::ww::ZC_HOST);
        crate::native_rt::watch::host_write(base, len);
        crate::hosted::disarm_if_armed(base, len);
        return HostWrite::Native(base, len);
    }
    HostWrite::Main(crate::gpu::track::host_write(base, len))
}

/// The memory manager changed the mapping or protection of guest [base, base+len) (`op`:
/// `REMAP_*`).
pub fn remapped(base: u64, len: u64, op: u8) {
    if crate::native_rt::own() {
        // (Held pages released first, through their imports while those still live: a commit or
        // a protection change resets their protection, a decommit drops them.)
        crate::native_rt::hold::release_sync(base, len);
        crate::native_rt::ww::host_written(base, len);
        // (A commit's fresh pages are marked zero once committed, `mem::host_commit`.)
        if op != REMAP_PROTECT {
            crate::native_rt::ww::zero_clear(base, len, crate::native_rt::ww::ZC_REMAP);
        }
        crate::native_rt::imports::remapped(base, len);
        crate::native_rt::watch::remapped(base, len);
        return;
    }
    crate::gpu::track::remapped(base, len, op);
}
