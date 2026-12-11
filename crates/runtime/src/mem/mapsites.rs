//! Every change of the guest memory map reaches `bump_gen`, and `bump_gen` gives the held-copy table one event
//! (rows L1-trw-0005 and L1-trw-0006; `copyfresh::Source::ProtectionChanges` is wired because of this list).
//!
//! The list is computed, not typed: the source of `mem.rs` (outside its test modules) is split into functions, and every function
//! that holds a raw change (a host commit, decommit or protect, a view mapped or unmapped, a mapping table entry inserted, removed
//! or edited) must be one of three things:
//! * a function that reaches `bump_gen` by calls (`map`, `unmap_range_for`, `protect`, ...);
//! * a helper that is called only by such functions (the raw change sits under the call that reaches `bump_gen`), or by the
//!   listed exempt functions; or
//! * one of the exempt functions below, each with the reason it is not a change of what the guest reads at an address.
//! A new function that changes the map without one of the three fails here until it is classified. The public functions of the
//! memory manager that change the map are named, and each must reach `bump_gen`. No other file may call the helpers.

use super::*;
use crate::gpu::native_frame::copyfresh::{self, Source};
use std::collections::{BTreeMap, BTreeSet};

const SOURCE: &str = include_str!("../mem.rs");

/// Raw changes of the map or of what a guest address holds.
const RAW: &[&str] = &[
    "host_commit(", "host_decommit(", "host_protect(", "section_commit(", "section_release(", "section_split(", "vmas.insert(", "vmas.remove(",
    "vmas.get_mut(", ".prot = ", "VirtualProtect(", "VirtualFree(", "VirtualAlloc(", "VirtualAlloc2(", "MapViewOfFile3(", "UnmapViewOfFile2(",
    "map_view(", "unmap_view(", "map_new_view(", "map_alias(", "alias_unref(",
];

/// Functions that hold a raw change and are not a change of what the guest reads at an address, with the reason. Each is checked to
/// exist and to hold a raw change.
const EXEMPT: &[(&str, &str)] = &[
    ("split_at", "splits one mapping into two with its contents kept (the view is unmapped and mapped again over the same pages)"),
    ("section_split", "the same split of one view: its pages are the same pages, mapped again as two views"),
    ("mixed_view_privatize", "makes a view window private memory with the same contents (copied out and in), called only by the split"),
    ("bridge_aliases", "adds a second view (alias) of pages the guest view already maps: the guest view and its bytes are unchanged"),
    ("retry_deferred", "decommits host pages of a range that was unmapped earlier (the table listed it at that unmap): no guest address reaches them"),
    ("reserve_guest_range_once", "reserves the guest range at start, before any guest code runs and before any copy exists"),
    ("reserve_around_holes", "reserves the guest range around other memory of the process at start, before any guest code runs"),
    ("note_host_holes", "notes at start the windows other memory of the process holds (Reserved: no contents)"),
];

/// The public functions of the memory manager that change the map. Each must reach `bump_gen`.
const ENTRY_POINTS: &[&str] = &["map", "unmap_range", "protect", "dmem_release", "alloc_internal"];

struct Func {
    name: String,
    public: bool,
    body: String,
}

fn header(line: &str) -> Option<(String, bool)> {
    let t = line.trim_start();
    let public = t.starts_with("pub ") || t.starts_with("pub(");
    let mut t = t;
    for p in ["pub(crate) ", "pub(super) ", "pub ", "unsafe ", "extern \"sysv64\" ", "extern \"C\" "] {
        while let Some(r) = t.strip_prefix(p) {
            t = r;
        }
    }
    let t = t.strip_prefix("fn ")?;
    let name: String = t.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
    (!name.is_empty()).then_some((name, public))
}

/// The functions of `mem.rs` outside its test modules and `#[cfg(test)]` items. A body runs to the next function header.
fn funcs() -> Vec<Func> {
    funcs_of(SOURCE)
}

fn funcs_of(source: &str) -> Vec<Func> {
    let mut out: Vec<Func> = Vec::new();
    let (mut skip_mod, mut skip_fn, mut prev_test) = (false, false, false);
    for line in source.lines() {
        if matches!(line, "mod native_pass_walk_copy_tests {" | "mod tests {") {
            skip_mod = true;
        }
        if skip_mod {
            if line == "}" {
                skip_mod = false;
            }
            continue;
        }
        // (A function nested in another function's body, as a test fixture's `drop`, is part of that body.)
        let nested = line.len() - line.trim_start().len() >= 8;
        if let Some((name, public)) = header(line).filter(|_| !nested) {
            skip_fn = prev_test;
            if !skip_fn {
                out.push(Func { name, public, body: String::new() });
            }
        } else if !skip_fn {
            if let Some(f) = out.last_mut() {
                if !line.trim_start().starts_with("//") {
                    f.body.push_str(line);
                    f.body.push('\n');
                }
            }
        }
        if !line.trim().is_empty() {
            prev_test = line.trim() == "#[cfg(test)]";
        }
    }
    out
}

/// Whether `body` calls the function `name` (a call, a method call, or `Self::`; not a longer name that ends in it).
fn calls(body: &str, name: &str) -> bool {
    // (`map` is also an iterator's: only the memory manager's own receivers count.)
    if name == "map" {
        return body.contains("self.map(") || body.contains(".lock().map(") || body.contains("st.map(");
    }
    let pat = format!("{name}(");
    body.match_indices(&pat).any(|(i, _)| !body[..i].chars().next_back().is_some_and(|c| c.is_alphanumeric() || c == '_'))
}

/// The functions that reach `bump_gen` by calls (itself included).
fn reaching(fs: &[Func]) -> BTreeSet<String> {
    let mut reach: BTreeSet<String> = BTreeSet::from(["bump_gen".to_string()]);
    loop {
        let more: Vec<String> = fs.iter().filter(|f| !reach.contains(&f.name) && reach.iter().any(|r| calls(&f.body, r))).map(|f| f.name.clone()).collect();
        if more.is_empty() {
            return reach;
        }
        reach.extend(more);
    }
}

fn holds_raw(f: &Func) -> bool {
    RAW.iter().any(|t| f.body.contains(t))
}

#[test]
fn every_function_that_changes_the_guest_map_reaches_bump_gen_or_is_called_only_by_ones_that_do_or_is_listed_with_its_reason() {
    let fs = funcs();
    let reach = reaching(&fs);
    let exempt: BTreeMap<&str, &str> = EXEMPT.iter().copied().collect();
    // The list is real: the public entry points exist and reach, the exempt names exist and hold a raw change.
    for &name in ENTRY_POINTS {
        assert!(fs.iter().any(|f| f.name == name && f.public), "entry point {name} not found");
        assert!(reach.contains(name), "the public map change {name} does not reach bump_gen");
    }
    for (&name, _) in &exempt {
        let f = fs.iter().find(|f| f.name == name).unwrap_or_else(|| panic!("exempt {name} not found"));
        assert!(holds_raw(f), "exempt {name} holds no raw change any more: take it off the list");
        assert!(!reach.contains(name), "exempt {name} reaches bump_gen: it is not exempt");
    }
    // Every function with a raw change.
    let (under, loose) = classify(&fs, &reach, &exempt);
    assert!(loose.is_empty(), "functions that change the guest map and neither reach bump_gen nor are called only by ones that do: {loose:?}");
    // The raw changers the three paths rely on were found (the scan is not empty).
    for name in ["host_commit", "host_decommit", "host_protect", "section_commit", "section_release"] {
        assert!(under.contains(name), "{name} is expected under a function that reaches bump_gen");
    }
    for name in ["unmap_range_for", "protect", "map"] {
        assert!(reach.contains(name) && fs.iter().any(|f| f.name == name && holds_raw(f)));
    }
}

/// The helpers (raw change, called only by functions that reach `bump_gen` or are exempt) and the loose ones (neither).
fn classify(fs: &[Func], reach: &BTreeSet<String>, exempt: &BTreeMap<&str, &str>) -> (BTreeSet<String>, Vec<String>) {
    let mut under: BTreeSet<String> = BTreeSet::new();
    loop {
        let before = under.len();
        for f in fs.iter().filter(|f| holds_raw(f) && !reach.contains(&f.name) && !exempt.contains_key(f.name.as_str())) {
            let callers: Vec<&Func> = fs.iter().filter(|c| c.name != f.name && calls(&c.body, &f.name)).collect();
            if !callers.is_empty() && callers.iter().all(|c| reach.contains(&c.name) || exempt.contains_key(c.name.as_str()) || under.contains(&c.name)) {
                under.insert(f.name.clone());
            }
        }
        if under.len() == before {
            break;
        }
    }
    let loose = fs.iter().filter(|f| holds_raw(f) && !reach.contains(&f.name) && !exempt.contains_key(f.name.as_str()) && !under.contains(&f.name)).map(|f| f.name.clone()).collect();
    (under, loose)
}

#[test]
fn the_scan_names_a_function_that_changes_the_map_without_reaching_bump_gen_and_a_helper_under_one_that_does() {
    let src = "pub fn map_new(a: u64) {
    host_commit(a, 8, 3);
    bump_gen(a, a + 8);
}
fn host_commit(a: u64, n: u64, p: u32) {
    unsafe { VirtualAlloc(a as _, n as usize, 0, p) };
}
fn sneaky_decommit(a: u64) {
    unsafe { VirtualFree(a as _, 8, 0x4000) };
}
#[cfg(test)]
fn test_only(a: u64) {
    unsafe { VirtualFree(a as _, 8, 0x4000) };
}
fn quiet() {
    // VirtualFree( in a comment is nothing
    let x = v.iter().map(|y| y + 1);
}
";
    let fs = funcs_of(src);
    assert_eq!(fs.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["map_new", "host_commit", "sneaky_decommit", "quiet"], "the test-only function is not scanned");
    let reach = reaching(&fs);
    assert!(reach.contains("map_new") && !reach.contains("quiet") && !reach.contains("host_commit"));
    let (under, loose) = classify(&fs, &reach, &BTreeMap::new());
    assert_eq!(under.into_iter().collect::<Vec<_>>(), ["host_commit"]);
    assert_eq!(loose, ["sneaky_decommit"], "a change that never reaches bump_gen is named");
    // Listed with its reason, it is not loose; a list entry for nothing is for the other test to refuse.
    let exempt = BTreeMap::from([("sneaky_decommit", "made-up reason")]);
    assert!(classify(&fs, &reach, &exempt).1.is_empty());
}

#[test]
fn no_other_file_calls_the_raw_change_helpers_of_the_memory_manager() {
    let fs = funcs();
    let reach = reaching(&fs);
    let exempt: BTreeSet<&str> = EXEMPT.iter().map(|e| e.0).collect();
    // Raw changers that are neither a path to bump_gen nor exempt: only mem.rs may call them (a call from outside would be a change the
    // table never hears of). The exempt ones other files call are `retry_deferred` (its pages were unmapped earlier, at a call that
    // did reach bump_gen), `bridge_aliases` (a second view of the same pages) and `note_host_holes` (at start).
    let helpers: Vec<&str> = fs.iter().filter(|f| holds_raw(f) && !reach.contains(&f.name) && !exempt.contains(f.name.as_str())).map(|f| f.name.as_str()).collect();
    assert!(helpers.contains(&"host_protect") && helpers.contains(&"host_decommit") && helpers.len() >= 8, "{helpers:?}");
    let mut files = Vec::new();
    fn walk(dir: &std::path::Path, out: &mut Vec<std::path::PathBuf>) {
        for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p);
            }
        }
    }
    walk(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut files);
    assert!(files.len() > 50);
    let mut bad = Vec::new();
    for p in files {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if name == "mem.rs" || name == "mapsites.rs" || p.components().any(|c| c.as_os_str() == "mem") {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&p) else { continue };
        for line in text.lines().filter(|l| !l.trim_start().starts_with("//")) {
            for &h in &helpers {
                // Only the memory manager's own names: reached through its module path.
                if line.contains(&format!("mem::{h}(")) || line.contains(&format!("mem::{h},")) || line.contains(&format!("mem::{{{h}")) {
                    bad.push(format!("{name}: {h}"));
                }
            }
        }
    }
    assert!(bad.is_empty(), "calls of the memory manager's raw change helpers from other files: {bad:?}");
}

#[test]
fn bump_gen_gives_the_global_table_one_event_over_its_range_and_the_source_is_wired() {
    let t = copyfresh::global();
    assert!(t.is_wired(Source::ProtectionChanges) && t.is_wired(Source::PortWrites));
    // A range of its own (no other test maps there): the event is numbered after the stamp and names exactly the range.
    let (a, b) = (0x7e57_0000_0000u64, 0x7e57_0001_0000u64);
    let stamp = t.stamp();
    let before = t.latest();
    bump_gen(a, b, MapOperation::HostWrite);
    assert!(t.latest() > before, "one event numbered");
    assert!(t.changed_since(&[(a, b - a)], stamp));
    assert!(t.changed_since(&[(b - 1, 1)], stamp), "the last byte");
    // Must change nothing: the byte after the range and the byte before it.
    assert!(!t.changed_since(&[(b, 0x1000)], stamp));
    assert!(!t.changed_since(&[(a - 0x1000, 0x1000)], stamp));
    // An empty change names nothing: it is a generation of the map but no event of the table.
    let stamp = t.stamp();
    bump_gen(a, a, MapOperation::HostWrite);
    assert!(!t.changed_since(&[(a, 0x1000)], stamp));
}
