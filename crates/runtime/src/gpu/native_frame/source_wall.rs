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
    ("tune::mark_touch", "the old front end's page-touch timing switch (a native translation has no marks by construction)"),
    ("DS_WRITE_MARKS", "the environment form of the old written-bit map switch"),
    ("marks_wanted", "the old stage preparation's marks decision (a native translation has none: its spec builders have no marks field to set)"),
    ("scrub_batch", "the old texture scrub sweep (a background thread hashing sampled pages of uploaded textures to find silent rewrites): native never hashes or reads guest memory on a timer or per frame to find rewrites; staleness comes from events"),
    ("scrub_keys", "the old texture scrub sweep (a background thread hashing sampled pages of uploaded textures to find silent rewrites): native never hashes or reads guest memory on a timer or per frame to find rewrites; staleness comes from events"),
    ("scrub_at", "the old texture scrub sweep (a background thread hashing sampled pages of uploaded textures to find silent rewrites): native never hashes or reads guest memory on a timer or per frame to find rewrites; staleness comes from events"),
    ("scrub_gen", "the old texture scrub sweep (a background thread hashing sampled pages of uploaded textures to find silent rewrites): native never hashes or reads guest memory on a timer or per frame to find rewrites; staleness comes from events"),
    ("upscale_tex", "the old core's upscaler view of a T# (present-side machinery: an image, view and usage built for the frame an upscaler enhances); a native frame has no upscaler path and no game command or descriptor maps to it (L1-im3-0104)"),
    ("upscale::Tex", "the old core's upscaler view of a T# (present-side machinery: an image, view and usage built for the frame an upscaler enhances); a native frame has no upscaler path and no game command or descriptor maps to it (L1-im3-0104)"),
    ("upscale::Inputs", "the old core's upscaler view of a T# (present-side machinery: an image, view and usage built for the frame an upscaler enhances); a native frame has no upscaler path and no game command or descriptor maps to it (L1-im3-0104)"),
    ("upscale::record", "the old core's upscaler view of a T# (present-side machinery: an image, view and usage built for the frame an upscaler enhances); a native frame has no upscaler path and no game command or descriptor maps to it (L1-im3-0104)"),
    ("taa_upscale", "the old core's upscaler view of a T# (present-side machinery: an image, view and usage built for the frame an upscaler enhances); a native frame has no upscaler path and no game command or descriptor maps to it (L1-im3-0104)"),
];

/// The old core's stage preparation (`shaders::prepare_ngg`, `prepare_ps`, `prepare_compute`, which read the process's memory and
/// decide the written-bit map by the old switches) and its spec builders. A native path builds a stage's spec and decodes the stage
/// through `stagedecode` (`NativeStages`, `common_spec_of`, the `file_*_spec` family, `one_form_recorded_spec`): from the game's
/// registers and shader words, no process memory, no marks field.
const OLD_PREPARE: &[&str] = &["prepare_ngg", "prepare_ps", "prepare_compute"];

/// The old core's spec builders (`shaders.rs`), named as a call or as a path under `shaders::`.
const OLD_SPEC_BUILDERS: &[&str] = &["cs_spec", "ps_spec", "ngg_spec", "vertex_spec", "pixel_spec", "compute_spec", "guess_compute_spec"];

/// Files that name the old stage preparation because they run in the old core's boot, never in a native process: the save
/// collector (`save.rs`) walks the old core's own frame and prepares stages as the old core does. The list may only shrink.
const OLD_CORE_SIDE: &[&str] = &["save.rs"];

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

/// The old stage preparation and spec builders a file's code names: (name, line). A name is a hit where it is a whole identifier
/// that is not a method (`.name`) and not a function being defined (`fn name`): a native type's own `vertex_spec(&self, ..)` is its
/// own. The preparation names also match their `_native` forms, and a builder is a hit as a call or after `shaders::`.
fn old_stage_hits(code: &str) -> Vec<(String, usize)> {
    let ident = |c: char| c.is_alphanumeric() || c == '_';
    let mut found = Vec::new();
    for (n, line) in code.lines().enumerate() {
        let names = OLD_PREPARE.iter().map(|x| (*x, true)).chain(OLD_SPEC_BUILDERS.iter().map(|x| (*x, false)));
        for (name, prefix) in names {
            let mut from = 0;
            while let Some(at) = line[from..].find(name) {
                let at = from + at;
                let end = at + name.len();
                from = end;
                let before = &line[..at];
                let after = &line[end..];
                if before.chars().next_back().is_some_and(|c| ident(c) || c == '.') || before.trim_end().ends_with("fn") && before.ends_with(' ') {
                    continue;
                }
                let whole = !after.chars().next().is_some_and(ident);
                let native_form = prefix && after.starts_with("_native") && !after["_native".len()..].chars().next().is_some_and(ident);
                let via_shaders = before.ends_with("shaders::");
                let call = after.starts_with('(');
                if (whole || native_form) && (prefix || call || via_shaders) {
                    found.push((name.to_string(), n + 1));
                }
            }
        }
    }
    found
}

/// The files under `dir` that name the old stage preparation or a spec builder, by relative path.
fn old_stage_files(dir: &str) -> Vec<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join("gpu").join(dir);
    let mut files = Vec::new();
    rust_files(&root, &mut files);
    let mut bad = Vec::new();
    for p in files {
        let code = code_of(&std::fs::read_to_string(&p).unwrap());
        let rel = p.strip_prefix(&root).unwrap().to_string_lossy().replace(std::path::MAIN_SEPARATOR, "/");
        if !old_stage_hits(&code).is_empty() {
            bad.push(rel);
        }
    }
    bad
}

#[test]
fn native_code_prepares_no_stage_the_old_way() {
    // The capture, census, sheet, store and key-spec code of the native engine decodes a stage through `stagedecode`; the one file
    // allowed the old preparation runs in the old core's boot and must still need it (the list only shrinks).
    assert_eq!(old_stage_files("native_frame"), OLD_CORE_SIDE, "native_frame names the old stage preparation or a spec builder in these files");
    assert!(old_stage_files("direct").is_empty(), "direct names the old stage preparation or a spec builder: {:?}", old_stage_files("direct"));
}

#[test]
fn the_wall_names_the_old_stage_preparation_and_spec_builders() {
    let text = "let a = shaders::prepare_ps(&r);
let b = shaders::prepare_compute_native(&r, true);
let c = prepare_ngg(&r);
let d = cs_spec(1, 2, [1, 1, 1], true, 3);
let e = shaders::vertex_spec(0, 0, true, None, v);
let f = self.vertex_spec(regs, None);
fn pixel_spec(&self, regs: &Regs) -> Spec {
let g = file_pixel_spec(&d, 0, 0, true, 0, false, 0, [0; 8], v);
let (vs_spec, ps_spec) = (a, b);
let h = prepare_stages(&regs);
let i = with_ps_spec(p, e);
let j = compute_spec(0, 1, 0, [8, 8, 1], true, v, false);
";
    let found: Vec<(String, usize)> = old_stage_hits(&code_of(text));
    let want: Vec<(&str, usize)> = vec![("prepare_ps", 1), ("prepare_compute", 2), ("prepare_ngg", 3), ("cs_spec", 4), ("vertex_spec", 5), ("compute_spec", 12)];
    let mut got: Vec<(&str, usize)> = found.iter().map(|(n, l)| (n.as_str(), *l)).collect();
    got.sort_by_key(|(_, l)| *l);
    assert_eq!(got, want);
}

#[test]
fn the_wall_names_the_marks_switches() {
    let text = "let a = marks_wanted();
let b = std::env::var(\"DS_WRITE_MARKS\");
let c = tune::mark_touch();
let d = not_marks_wanted;
let e = shaders::prepare_ps_native(&r);
";
    let code = code_of(text);
    assert_eq!(hits(&code), vec![("marks_wanted", 1), ("DS_WRITE_MARKS", 2), ("tune::mark_touch", 3)]);
}

#[test]
fn the_wall_names_the_old_upscaler_view() {
    // L1-im3-0104: the upscaler's view of a T# is the old core's present-side machinery; every identifier of it is a hit, a longer
    // identifier and a comment are not, and the native replay's `upscale::HELPER` flag (no upscaler library) is not.
    let text = "let a = im.upscale_tex(&t, false, frame);
let b: crate::gpu::upscale::Tex = a;
let c = upscale::Inputs { x: 1 };
let d = super::upscale::record(cmd, &inp);
let e = self.taa_upscale(&p, &bound);
let f = my_upscale_tex(1);
// im.upscale_tex(&t, true, frame)
let g = crate::gpu::upscale::HELPER.store(true, o);
let h = not_taa_upscale;
";
    let found = hits(&code_of(text));
    assert_eq!(found, vec![("upscale_tex", 1), ("upscale::Tex", 2), ("upscale::Inputs", 3), ("upscale::record", 4), ("taa_upscale", 5)]);
}
