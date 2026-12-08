//! The wall between the native engine and the old core, as a test (owner G197: a script is the wall, not a model reading a
//! report). Non-test source under `native_frame` may not name the old front end's, the old resident mirror's or the old
//! pipeline cache's machinery; a native engine has no such thing in its path. The names are one list: a later lane that finds
//! another old name adds it to `FORBIDDEN` and nowhere else.

use std::path::{Path, PathBuf};

/// The names native code may not use: (the text, why it is old machinery). A name matches where the character before it is not
/// part of an identifier (`crate::gpu::fe2::wanted` and `fe2::wanted` match, `safe2::x` does not).
const FORBIDDEN: &[(&str, &str)] = &[
    ("fe2::", "front end 2 (the old core's write-back and view machinery)"),
    ("resident::", "the old resident mirror"),
    ("pcache::", "the old pipeline cache files"),
    ("tune::write_marks", "the old front end's written-bit map switch (a native translation has no marks by construction)"),
];

/// Files under `direct` that still name a forbidden name, so the wall holds for `native_frame` and for the rest of `direct`
/// today. The list may only shrink: the test fails when a listed file is clean (take it off) or another file joins.
const DIRECT_FINDINGS: &[&str] = &[
    // `card_check` reads the old mirror's address range (`resident::MIRROR_BASE`, `MIRROR_END`) for core2's indirect card path.
    "part.rs",
];

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = rd.flatten().map(|e| e.path()).collect();
    entries.sort();
    for p in entries {
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if p.is_dir() {
            if name != "tests" && name != "fixtures" {
                rust_files(&p, out);
            }
        } else if name.ends_with(".rs") && name != "tests.rs" && !name.ends_with("_tests.rs") && name != "source_wall.rs" {
            out.push(p);
        }
    }
}

/// The file's code: comment lines and trailing comments gone, and every `#[cfg(test)]` item (a line ending in `;`, or a block
/// by its braces) gone.
fn code_of(text: &str) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < lines.len() {
        let l = lines[i];
        if l.trim() == "#[cfg(test)]" {
            // The item after it (other attributes may sit between).
            i += 1;
            while i < lines.len() && lines[i].trim_start().starts_with("#[") {
                i += 1;
            }
            let mut depth = 0i32;
            while i < lines.len() {
                let item = lines[i];
                depth += item.matches('{').count() as i32 - item.matches('}').count() as i32;
                i += 1;
                if depth <= 0 && (item.trim_end().ends_with(';') || item.trim_end().ends_with('}')) {
                    break;
                }
            }
            continue;
        }
        i += 1;
        let t = l.trim_start();
        if t.starts_with("//") {
            continue;
        }
        let code = match l.find("//") {
            Some(at) if !l[..at].contains('"') => &l[..at],
            _ => l,
        };
        out.push_str(code);
        out.push('\n');
    }
    out
}

/// The forbidden names a file's code uses: (name, line number in the stripped code).
fn hits(code: &str) -> Vec<(&'static str, usize)> {
    let mut found = Vec::new();
    for (n, line) in code.lines().enumerate() {
        for (name, _) in FORBIDDEN {
            let mut from = 0;
            while let Some(at) = line[from..].find(name) {
                let at = from + at;
                let before = line[..at].chars().next_back();
                if !before.is_some_and(|c| c.is_alphanumeric() || c == '_') {
                    found.push((*name, n + 1));
                }
                from = at + name.len();
            }
        }
    }
    found
}

fn scan(dir: &str) -> Vec<(String, Vec<(&'static str, usize)>)> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join("gpu").join(dir);
    let mut files = Vec::new();
    rust_files(&root, &mut files);
    assert!(!files.is_empty(), "no source under {}", root.display());
    files
        .into_iter()
        .filter_map(|p| {
            let h = hits(&code_of(&std::fs::read_to_string(&p).unwrap()));
            let rel = p.strip_prefix(&root).unwrap().to_string_lossy().replace(std::path::MAIN_SEPARATOR, "/");
            (!h.is_empty()).then_some((rel, h))
        })
        .collect()
}

#[test]
fn native_frame_source_names_no_old_machinery() {
    let bad = scan("native_frame");
    assert!(bad.is_empty(), "native_frame names old machinery (see FORBIDDEN): {bad:?}");
}

#[test]
fn direct_source_names_only_its_listed_findings() {
    let now: Vec<String> = scan("direct").into_iter().map(|(f, _)| f.rsplit('/').next().unwrap().to_string()).collect();
    let listed: Vec<String> = DIRECT_FINDINGS.iter().map(|s| s.to_string()).collect();
    assert_eq!(now, listed, "direct names old machinery in these files; DIRECT_FINDINGS may only shrink");
}

#[test]
fn the_wall_sees_what_it_should() {
    // The stripping and the matching, on a small text: comments, test items and a longer identifier are not hits.
    let text = "use a::b;\n// crate::gpu::fe2::wanted()\nlet x = crate::gpu::fe2::wanted();\nlet y = safe2::go();\n#[cfg(test)]\nmod t {\n    fn f() { pcache::x(); }\n}\nlet z = tune::write_marks(); // resident::x\n#[cfg(test)]\nuse crate::gpu::resident::M;\nlet w = 1;\n";
    let found = hits(&code_of(text));
    assert_eq!(found, vec![("fe2::", 2), ("tune::write_marks", 4)]);
}
