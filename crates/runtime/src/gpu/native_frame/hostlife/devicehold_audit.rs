//! (Tests only.) Every test that touches the process device holds `test_state::DEVICE`.
//!
//! Vulkan, "Threading Behavior": host access to a VkQueue by vkQueueSubmit2, vkQueueWaitIdle or vkQueuePresentKHR "must be externally
//! synchronized". The engine's queue locks make each call safe; they do not make a test's sequence of submits and waits safe against another
//! test's, and two tests on one queue at once lost the device in a parallel run. The rule that stops it: a test that makes or uses the process
//! device (`vk::init`) takes the one `DEVICE` group first (`test_state::device`, or `DEVICE.lock()`, or a fixture that does), or runs alone in a
//! child process (`test_state::isolated`). This reads the source of every test fn and names the ones that do neither.
//!
//! What it reads: a `#[test]` fn whose body calls `vk::init()` / `init_with_cp_queue(`, or calls a fn of the same file whose body does so and
//! holds nothing (one step, by name). A fixture other files call (the seal audit's catalogues) is reached by the tests that call it from
//! another file: those are named in `CROSS_FILE` below, each with the reason it is safe.

use std::path::Path;

/// A hold: the group lock, the helper, or a child process of its own.
const HOLDS: &[&str] = &["DEVICE", "test_state::device(", "isolated(", "isolated_with("];
/// A call that makes or reaches the process device.
const INITS: &[&str] = &["vk::init()", "init_with_cp_queue("];

/// Fixtures of one file called by tests of other files, which the scan of one file does not follow (named here, not scanned): (fixture file, why
/// every caller is safe).
const CROSS_FILE: &[(&str, &str)] = &[
    ("gpu/native_frame/issue/allwhy/what_if/wifdraw/fixdrawsc.rs", "its catalogue is called by the seal audit's tests, which run in a child process of their own (`isolated`)"),
    ("gpu/native_frame/issue/allwhy/what_if/wifdraw/fixm3b1b.rs", "the same catalogue, read by `all_five_catalogues_use_one_audit` in a child process of its own"),
    ("gpu/native_frame/issue/allwhy/what_if/wifdraw/indirect.rs", "the same catalogue"),
    ("gpu/native_frame/issue/allwhy/what_if/wifdraw/witness_draw.rs", "the same catalogue"),
    ("gpu/native_frame/issue/allwhy/what_if/wifcomp_dispatch_witnesses.rs", "the same catalogue"),
    ("gpu/native_frame/issue/allwhy/what_if/wifrange/witness_descriptors.rs", "the same catalogue"),
    ("gpu/native_frame/issue/fixcompc_fixtures.rs", "the same catalogue"),
    ("gpu/native_frame/compute/fixcompb.rs", "the same catalogue (its own test calls it through `isolated` too)"),
];

fn strip_strings(line: &str) -> String {
    let b = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'"' {
            i += 1;
            while i < b.len() && b[i] != b'"' {
                if b[i] == b'\\' {
                    i += 1;
                }
                i += 1;
            }
            i += 1;
            out.push_str("\"\"");
            continue;
        }
        out.push(b[i] as char);
        i += 1;
    }
    out
}

/// One fn of a file: its name, whether a `#[test]` attribute is just above it, its line, and its body text.
#[derive(Debug)]
struct Fn {
    name: String,
    test: bool,
    line: usize,
    body: String,
}

fn fn_name(line: &str) -> Option<String> {
    let t = line.trim_start();
    let at = t.find("fn ")?;
    if !t[..at].split_whitespace().all(|w| matches!(w, "pub" | "unsafe" | "const" | "async") || w.starts_with("pub(")) {
        return None;
    }
    let name: String = t[at + 3..].chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '_').collect();
    (!name.is_empty()).then_some(name)
}

/// Every fn with a body in `text` (comments and strings do not count braces).
fn fns_of(text: &str) -> Vec<Fn> {
    let lines: Vec<String> = text
        .lines()
        .map(|l| {
            let l = strip_strings(l);
            match l.find("//") {
                Some(at) => l[..at].to_string(),
                None => l,
            }
        })
        .collect();
    let mut out = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        let Some(name) = fn_name(l) else { continue };
        // A `#[test]` among the attribute lines just above the fn (blank lines are doc comments here).
        let mut test = false;
        let mut k = i;
        while k > 0 {
            k -= 1;
            let a = lines[k].trim();
            if a == "#[test]" {
                test = true;
                break;
            }
            if !(a.is_empty() || a.starts_with("#[")) {
                break;
            }
        }
        // The body: from the first `{` at or after the header, unless a `;` comes first (a declaration).
        let (mut depth, mut started, mut body, mut j) = (0i32, false, String::new(), i);
        'walk: while j < lines.len() {
            for c in lines[j].chars() {
                if !started {
                    if c == ';' {
                        body.clear();
                        break 'walk;
                    }
                    if c == '{' {
                        started = true;
                        depth = 1;
                    }
                    continue;
                }
                match c {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            break 'walk;
                        }
                    }
                    _ => {}
                }
                body.push(c);
            }
            if started {
                body.push('\n');
            }
            j += 1;
        }
        if started {
            out.push(Fn { name, test, line: i + 1, body });
        }
    }
    out
}

fn holds(body: &str) -> bool {
    HOLDS.iter().any(|h| body.contains(h))
}

fn inits(body: &str) -> bool {
    INITS.iter().any(|h| body.contains(h))
}

fn calls(body: &str, name: &str) -> bool {
    let mut from = 0;
    while let Some(at) = body[from..].find(name) {
        let s = from + at;
        let before = body[..s].chars().next_back();
        let after = body[s + name.len()..].chars().next();
        if !before.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') && after == Some('(') {
            return true;
        }
        from = s + name.len();
    }
    false
}

/// The tests of one file's source that reach the process device and hold nothing: "<file>:<line> <name>".
pub(super) fn unheld_tests(file: &str, text: &str) -> Vec<String> {
    if !INITS.iter().any(|i| text.contains(i)) {
        return Vec::new();
    }
    let fns = fns_of(text);
    // One step: the same file's fns that make the device and hold nothing.
    let loose: Vec<&str> = fns.iter().filter(|f| inits(&f.body) && !holds(&f.body)).map(|f| f.name.as_str()).collect();
    fns.iter()
        .filter(|f| f.test && !holds(&f.body) && (inits(&f.body) || loose.iter().any(|n| *n != f.name && calls(&f.body, n))))
        .map(|f| format!("{file}:{} {}", f.line, f.name))
        .collect()
}

fn walk(root: &Path, dir: &Path, out: &mut Vec<String>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        if p.is_dir() {
            walk(root, &p, out);
        } else if p.extension().is_some_and(|e| e == "rs") {
            out.push(p.strip_prefix(root).unwrap().to_string_lossy().replace(std::path::MAIN_SEPARATOR, "/"));
        }
    }
}

#[test]
fn every_test_device_use_holds_device() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    walk(&src, &src, &mut files);
    assert!(files.len() > 100, "the source tree was found");
    let mut bad = Vec::new();
    for rel in &files {
        if rel.ends_with("hostlife/devicehold_audit.rs") {
            continue;
        }
        let text = std::fs::read_to_string(src.join(rel)).unwrap();
        bad.extend(unheld_tests(rel, &text));
    }
    assert!(bad.is_empty(), "tests that make or use the process device without `test_state::DEVICE` (or `test_state::device`, or a child process):\n{}", bad.join("\n"));
}

#[test]
fn the_cross_file_fixtures_named_here_exist_and_make_the_device() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    for (file, why) in CROSS_FILE {
        let text = std::fs::read_to_string(src.join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
        assert!(inits(&text), "{file} no longer makes the device: remove it from CROSS_FILE ({why})");
    }
}

#[test]
fn the_audit_sees_an_unheld_test_a_held_one_and_a_fixture_each_way() {
    // A test that makes the device and holds nothing.
    let bare = "#[test]\nfn t() {\n    crate::gpu::vk::init().unwrap();\n}\n";
    assert_eq!(unheld_tests("a.rs", bare), vec!["a.rs:2 t"]);
    // The group lock, the helper, a child process: held.
    for hold in ["let _d = crate::mem::test_state::DEVICE.lock();", "let _d = crate::mem::test_state::device(\"t\");", "if !crate::mem::test_state::isolated(\"x::t\") { return; }"] {
        let held = format!("#[test]\nfn t() {{\n    {hold}\n    crate::gpu::vk::init().unwrap();\n}}\n");
        assert!(unheld_tests("a.rs", &held).is_empty(), "{hold}");
    }
    // A fixture that makes the device and holds nothing, called by a test that holds nothing: the test is named, not the fixture.
    let loose = "fn rig() {\n    gpu::vk::init().unwrap();\n}\n#[test]\nfn t() {\n    rig();\n}\n";
    assert_eq!(unheld_tests("a.rs", loose), vec!["a.rs:5 t"]);
    // The same fixture holding the group: the test is fine. A test that calls it and holds the group itself is fine too.
    let tight = "fn rig() {\n    let _d = test_state::DEVICE.lock();\n    gpu::vk::init().unwrap();\n}\n#[test]\nfn t() {\n    rig();\n}\n";
    assert!(unheld_tests("a.rs", tight).is_empty());
    let own = "fn rig() {\n    gpu::vk::init().unwrap();\n}\n#[test]\nfn t() {\n    let _d = test_state::DEVICE.lock();\n    rig();\n}\n";
    assert!(unheld_tests("a.rs", own).is_empty());
    // Must change nothing: a test that never reaches the device, a string or comment that names it, a name that only contains the fixture's.
    let calm = "fn rig() {\n    gpu::vk::init().unwrap();\n}\n#[test]\nfn t() {\n    // vk::init()\n    let s = \"vk::init()\";\n    big_rig();\n}\n";
    assert!(unheld_tests("a.rs", calm).is_empty());
    // A non-test fn that makes the device (a tool) is not a test.
    assert!(unheld_tests("a.rs", "fn run() {\n    vk::init().unwrap();\n}\n").is_empty());
}
