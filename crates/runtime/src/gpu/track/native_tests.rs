//! G448: a native boot reaches none of the old tracker, copy cache, homes or import list from the memory paths, and the held-copy table
//! (`copyfresh`) still learns of every write AFTER it was made. The old engine's paths are unchanged (the negative controls).

use super::*;
use crate::gpu::native_frame::copyfresh;

/// A host buffer standing in for guest memory (a new one per test: the held-copy table is global).
fn guest() -> Vec<u64> {
    vec![0u64; 0x800]
}

#[test]
fn native_host_write_has_no_old_end_work_and_the_old_engine_keeps_it() {
    let g = guest();
    let base = g.as_ptr() as u64;
    // Native: the guard owns nothing of the old core (no homes, resident mirror or front end 2 end call; no busy range).
    let native = host_write_in(true, base, 0x1000);
    assert!(!native.has_old_end_work());
    assert!(native.0.is_none());
    drop(native);
    // Old engine (negative control): the guard still carries the written range to the old end calls.
    let old = host_write_in(false, base, 0x1000);
    assert!(old.has_old_end_work());
    assert_eq!((old.1, old.2), (base, 0x1000));
}

#[test]
fn native_host_write_raises_no_event_before_the_write_and_the_fill_note_raises_it_after() {
    let g = guest();
    let base = g.as_ptr() as u64 + 0x100;
    let f = copyfresh::global();
    // A copy stamped before the write begins.
    let stamp = f.stamp();
    let w = host_write_in(true, base, 0x400);
    // Before the write: no event (an event here would let a copy stamped after it pass as fresh over half-written bytes).
    assert!(!f.changed_since(&[(base, 0x400)], stamp));
    drop(w);
    assert!(!f.changed_since(&[(base, 0x400)], stamp), "the guard's end is not the write's completion point");
    // The write's completion point is the fill note (`kernel_io`): it retires the copy, and only over the bytes written.
    crate::mem::kernel_fill::note(base, 0x400, true, &Ok::<usize, std::io::Error>(0x200));
    assert!(f.changed_since(&[(base + 0x1ff, 1)], stamp));
    assert!(!f.changed_since(&[(base + 0x200, 1)], stamp), "a short read wrote no more");
}

/// The text of fn `name` in `src`, from its header to the first line that is just `}`.
fn body<'a>(src: &'a str, header: &str) -> &'a str {
    let at = src.find(header).unwrap_or_else(|| panic!("{header} not found"));
    let rest = &src[at..];
    let end = rest.find("\n}\n").map_or(rest.len(), |n| n + 3);
    &rest[..end]
}

fn before(text: &str, first: &str, then: &str) {
    let a = text.find(first).unwrap_or_else(|| panic!("`{first}` missing"));
    let b = text.find(then).unwrap_or_else(|| panic!("`{then}` missing"));
    assert!(a < b, "`{first}` must come before `{then}`");
}

#[test]
fn old_tracker_entries_leave_a_native_boot_before_any_old_state() {
    let src = include_str!("../track.rs");
    let hw = body(src, "fn host_write_in(");
    before(hw, "if native {", "super::precache::invalidate(");
    before(hw, "if native {", "super::resident::host_write_begin(");
    before(hw, "if native {", "super::fe2::host_write_begin(");
    before(hw, "if native {", "crate::hosted::disarm_if_armed(");
    before(hw, "if native {", "TRACK.lock()");
    let rm = body(src, "fn remapped_in(");
    for old in ["note_remap_over_imports(", "precache::invalidate(", "homes::remapped(", "RESET_GEN.fetch_add(", "TRACK.lock()"] {
        before(rm, "if native {", old);
    }
    // The one native effect of a decommit stays on the native branch.
    let native_branch = &rm[..rm.find("note_event(").expect("old branch")];
    assert!(native_branch.contains("live::note_decommit(base, len)"), "{native_branch}");
    let wf = body(src, "pub fn on_write_fault(");
    before(wf, "native_frame::selected()", "TRACK.lock()");
    let tr = body(src, "pub fn trace_host_write(");
    before(tr, "native_frame::selected()", "exec::trace_writes(");
}

#[test]
fn memory_and_file_paths_reach_the_old_exec_log_only_through_the_engine_gates() {
    let mem = include_str!("../../mem.rs");
    assert_eq!(mem.matches("gpu::exec::pending_writes(").count(), 1, "mem.rs reads the old write log in one place");
    let gate = body(mem, "fn pending_gpu_writes(");
    before(gate, "native_frame::selected()", "gpu::exec::pending_writes(");
    for (name, src) in [("fs.rs", include_str!("../../hle/kernel/fs.rs")), ("ampr.rs", include_str!("../../hle/libs/ampr.rs"))] {
        assert!(!src.contains("gpu::exec::trace_writes("), "{name}: the old write trace is reached only through track::trace_host_write");
        assert!(src.contains("gpu::track::trace_host_write("), "{name}");
    }
}
