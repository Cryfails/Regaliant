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

/// The old core's whole upscaler module (`gpu/upscale.rs`: the choice, the present hook, the device needs, `Tex`, `Inputs`, `record`,
/// the size notes and the rest of its public items) is present-side machinery, so native code may use none of it. The one name
/// allowed is `upscale::HELPER`, the flag a replay process sets so no upscaler library is loaded (`replay_cli.rs`).
const UPSCALE_MODULE: &str = "upscale (the whole old core upscaler module; only upscale::HELPER, the no-upscaler-library flag, is allowed)";

/// The module's allow-list: the names that may follow `upscale::`.
const UPSCALE_ALLOWED: &[&str] = &["HELPER"];

/// Uses of the module `upscale` in a file's code: (name, line). A use is the identifier `upscale` as a whole word that is
/// followed by `::` (a path through the module) or that ends a path (`crate::gpu::upscale`, `use super::upscale as u`), or that is
/// an item of a `use` tree (`use crate::gpu::{upscale, x}`), unless the path goes on with an allowed name as a whole identifier.
/// A method or field (`.upscale`), a longer identifier (`taa_upscale_x`, `upscaler`) and a name alone outside a `use` (a local
/// called `upscale`) are not uses.
fn upscale_module_hits(code: &str) -> Vec<(&'static str, usize)> {
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let b = code.as_bytes();
    let word = b"upscale";
    let mut found = Vec::new();
    let mut in_use = false;
    let mut line = 1usize;
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c == b'\n' {
            line += 1;
        }
        if c == b';' {
            in_use = false;
        }
        if !ident(c) || (i > 0 && ident(b[i - 1])) {
            i += 1;
            continue;
        }
        // The start of an identifier: its end.
        let mut end = i;
        while end < b.len() && ident(b[end]) {
            end += 1;
        }
        let id = &b[i..end];
        if id == b"use" {
            in_use = true;
        } else if id == word {
            let before = code[..i].trim_end();
            let after = code[end..].trim_start();
            let method = before.ends_with('.');
            let path_end = before.ends_with("::");
            let item_of_use = in_use && (before.ends_with('{') || before.ends_with(','));
            let through = after.starts_with("::");
            let rest = if through { after[2..].trim_start() } else { "" };
            let allowed = through
                && UPSCALE_ALLOWED.iter().any(|a| rest.starts_with(a) && !rest.as_bytes().get(a.len()).is_some_and(|&n| ident(n)));
            if !method && !allowed && (through || path_end || item_of_use) {
                found.push((UPSCALE_MODULE, line));
            }
        }
        i = end;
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
            let code = code_of(&std::fs::read_to_string(&p).unwrap());
            let mut h = hits(&code);
            h.extend(upscale_module_hits(&code));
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
fn the_selector_names_no_old_path_in_its_log_lines() {
    // `boot::Old` is the selector that keeps the old start-up pieces off. It is not exempt from the wall: the log text it prints
    // for each piece names what stays down in words, never as an old path (a string is code to the wall). One line per piece.
    for what in super::boot::Old::ALL {
        let line = what.line();
        assert!(hits(line).is_empty(), "the log line for {what:?} names an old path: {line}");
    }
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

#[test]
fn the_wall_names_every_public_item_of_the_old_upscaler_module() {
    // Every public item of `gpu/upscale.rs` (functions, statics, types and the `Kind` enum) used through the module path is a hit,
    // as a call, a path, a type or a `use`; only `upscale::HELPER` is allowed. Each form is one line.
    let items = [
        "choice()", "pin_taa(\"x\")", "set_choice(\"x\")", "free_retired()", "note_sl_present()", "active()", "main_view(1, 2, 3)",
        "last_eval_ok()", "offered(\"x\")", "choices()", "note_sizes((1, 2), (3, 4))", "mip_bias16()", "instance_extensions(&a)",
        "device_needs(&i, p)", "apply_features(a)", "device_created(&i, p, &d, 0, 1)", "present_hook()", "set_jitter_scale(0.0, 0.0)",
        "streamline_loaded()", "streamline_settled(\"x\")", "probe_streamline(d)", "record(c, &i)",
    ];
    for it in items {
        let text = format!("let a = crate::gpu::upscale::{it};\n");
        assert_eq!(upscale_module_hits(&code_of(&text)).len(), 1, "{it}");
    }
    let types = ["Kind", "Tex", "Inputs", "DeviceNeeds", "SMALL_VIEWS"];
    for t in types {
        let text = format!("let a: upscale::{t} = x;\nuse super::upscale::{t};\n");
        assert_eq!(upscale_module_hits(&code_of(&text)).len(), 2, "{t}");
    }
    // The module itself, as a `use` (alone, aliased, in a tree, across lines), as a path end, and a path through it.
    let text = "use crate::gpu::upscale;
use super::upscale as up;
use crate::gpu::{upscale, x};
use crate::gpu::{
    y,
    upscale,
};
use crate::gpu::upscale::{HELPER, record};
let m = crate::gpu::upscale;
let k = upscale :: Kind::Taa;
";
    let lines: Vec<usize> = upscale_module_hits(&code_of(text)).into_iter().map(|(_, l)| l).collect();
    assert_eq!(lines, vec![1, 2, 3, 6, 8, 9, 10]);
    // The one allowed name and the old single names: `HELPER` is clean, the three path names (`Tex`, `Inputs`, `record`) of the
    // earlier rule are inside the module rule too, and the two method names stay in `FORBIDDEN`.
    assert!(upscale_module_hits(&code_of("crate::gpu::upscale::HELPER.store(true, o);\nuse crate::gpu::upscale::HELPER;\n")).is_empty());
    for old in ["upscale::Tex", "upscale::Inputs", "upscale::record"] {
        assert_eq!(upscale_module_hits(&code_of(&format!("let a = {old};\n"))).len(), 1, "{old}");
    }
}

#[test]
fn the_wall_still_names_a_real_start_site_of_the_old_machinery() {
    // Must change nothing: a call into the old start-up (what the selector gates), or its path in a string, is still a hit, and a
    // comment naming it is still not.
    let text = "// resident::start() is gated by boot::down
super::resident::start();
super::fe2::start();
let s = \"resident::start\";
let t = \"fe2::start\";
";
    let found = hits(&code_of(text));
    assert_eq!(found, vec![("resident::", 1), ("fe2::", 2), ("resident::", 3), ("fe2::", 4)]);
}

#[test]
fn the_wall_leaves_alone_what_is_not_the_upscaler_module() {
    // Must change nothing: a comment, a test item, a longer identifier on either side, a method or field, a local with the name,
    // an allowed name followed by more identifier, and a text with no such name.
    let text = "// crate::gpu::upscale::record(cmd, &inp)
let a = x.upscale;
let b = self.upscale::<f32>(1);
let upscale = 3;
let c = upscale + 1;
let d = taa_upscale_x::go();
let e = my_upscale::go();
let f = upscaler::go();
let g = upscale_tex_x;
let h = crate::gpu::upscale::HELPER.store(true, o);
let i = crate::gpu::upscale :: HELPER.load(o);
let j = crate::gpu::upmerge::go();
#[cfg(test)]
use crate::gpu::upscale::record;
#[cfg(test)]
mod t {
    fn f() { upscale::choice(); }
}
let k = 1;
";
    assert!(upscale_module_hits(&code_of(text)).is_empty(), "{:?}", upscale_module_hits(&code_of(text)));
    // `HELPER` with more identifier after it is another name and a hit.
    assert_eq!(upscale_module_hits(&code_of("let a = upscale::HELPER_X;\nlet b = upscale::HELPERS;\n")).len(), 2);
    // `scan` runs both rules: the module rule adds hits where the single-name rule has none (`upscale::active`), and a file
    // naming a single old name is still found once by the single-name rule.
    assert!(hits(&code_of("let a = upscale::active();\n")).is_empty());
    assert_eq!(upscale_module_hits(&code_of("let a = upscale::active();\n")).len(), 1);
    assert_eq!(hits(&code_of("let a = x.taa_upscale(1);\n")).len(), 1);
}

const OLD_IMAGE_SIDE: &[(&str, &str, &str)] = &[
    ("native_frame/save.rs", "texture", "guest_view_extent"),
    ("native_frame/save.rs", "texture", "guest_size"),
    ("native_frame/save.rs", "live_gpu_image", "with"),
];

/// Tokenize paths and use trees across lines. The source wall already strips
/// test items and comments, so an offline oracle never grants an exception.
fn path_tokens(code: &str) -> Vec<(&str, usize)> {
    let ident = |c: char| c.is_alphanumeric() || c == '_';
    let mut tokens = Vec::new();
    for (line, text) in code.lines().enumerate() {
        let mut rest = text;
        while let Some(ch) = rest.chars().next() {
            let len = if ident(ch) {
                rest.find(|c: char| !ident(c)).unwrap_or(rest.len())
            } else if rest.starts_with("::") {
                2
            } else {
                ch.len_utf8()
            };
            if !ch.is_whitespace() {
                tokens.push((&rest[..len], line + 1));
            }
            rest = &rest[len..];
        }
    }
    tokens
}

fn path_word(word: &str) -> bool {
    word.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
}

fn walk_use<'a>(
    tokens: &[(&'a str, usize)],
    at: &mut usize,
    prefix: &mut Vec<&'a str>,
    visit: &mut impl FnMut(&[&'a str], usize, Option<&'a str>),
) {
    let len = prefix.len();
    let line = tokens.get(*at).map_or(0, |t| t.1);
    if tokens.get(*at).is_some_and(|t| t.0 == "::") {
        *at += 1;
    }
    while let Some(&(word, _)) = tokens.get(*at) {
        if word == "{" {
            *at += 1;
            while tokens.get(*at).is_some_and(|t| t.0 != "}") {
                let start = *at;
                walk_use(tokens, at, prefix, visit);
                if tokens.get(*at).is_some_and(|t| t.0 == ",") {
                    *at += 1;
                } else if *at == start {
                    break;
                }
            }
            if tokens.get(*at).is_some_and(|t| t.0 == "}") {
                *at += 1;
            }
            break;
        }
        if !path_word(word) && word != "*" {
            break;
        }
        *at += 1;
        if word != "self" || prefix.is_empty() {
            prefix.push(word);
        }
        if tokens.get(*at).is_some_and(|t| t.0 == "::") {
            *at += 1;
            continue;
        }
        let alias = if tokens.get(*at).is_some_and(|t| t.0 == "as") {
            let alias = tokens.get(*at + 1).map(|t| t.0);
            *at += 2;
            alias
        } else {
            None
        };
        visit(prefix, line, alias);
        break;
    }
    prefix.truncate(len);
}

fn old_image_hits(code: &str, module_depth: usize) -> Vec<(usize, &str)> {
    let tokens = path_tokens(code);
    let mut uses = Vec::new();
    let mut in_use = vec![false; tokens.len()];
    for (at, &(word, _)) in tokens.iter().enumerate() {
        if word != "use" || in_use[at] {
            continue;
        }
        let mut end = at + 1;
        walk_use(&tokens, &mut end, &mut Vec::new(), &mut |path, line, alias| {
            uses.push((path.to_vec(), line, alias));
        });
        in_use[at..end].fill(true);
    }

    let split_root = |path: &[&str]| {
        if path.starts_with(&["crate", "gpu"]) {
            return Some(2);
        }
        let parents = path.iter().take_while(|&&word| word == "super").count();
        (parents == module_depth).then_some(parents)
    };
    let mut roots = vec!["gpu"];
    let mut found = Vec::new();
    for (path, _, alias) in &uses {
        if let Some(&root) = alias.as_ref() {
            if split_root(path) == Some(path.len()) {
                roots.push(root);
            }
        }
    }
    let old_member = |path: &[&str]| {
        let at = split_root(path).or_else(|| roots.contains(path.first()?).then_some(1))?;
        matches!(path.get(at).copied(), Some("images" | "*")).then_some(at + 1)
    };
    for (path, line, _) in &uses {
        if let Some(member) = old_member(path) {
            found.push((*line, path.get(member).copied().unwrap_or("images")));
        }
    }

    for (start, &(word, line)) in tokens.iter().enumerate() {
        if in_use[start] || !path_word(word) || start > 0 && matches!(tokens[start - 1].0, "." | "::" ) {
            continue;
        }
        let mut path = vec![word];
        let mut end = start + 1;
        while tokens.get(end).is_some_and(|t| t.0 == "::")
            && tokens.get(end + 1).is_some_and(|t| path_word(t.0))
        {
            path.push(tokens[end + 1].0);
            end += 2;
        }
        if let Some(member) = old_member(&path) {
            found.push((line, path.get(member).copied().unwrap_or("images")));
        }
    }
    found
}

fn format_wall_source(path: &str, module_depth: usize, source: &str) -> Vec<(usize, String)> {
    let code = code_of(source);
    let mut found = Vec::new();
    for (line, member) in old_image_hits(&code, module_depth) {
        let function = code.lines().take(line).filter_map(|s| s.split_once("fn ").map(|(_, name)| name))
            .last().and_then(|name| name.split_once('(').map(|(name, _)| name));
        let allowed = OLD_IMAGE_SIDE.iter().any(|&(file, name, item)| file == path && function == Some(name) && member == item);
        if !allowed {
            found.push((line, member.to_string()));
        }
    }
    found
}

#[test]
fn native_format_paths_use_no_old_image_module() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu");
    let mut files = Vec::new();
    for dir in ["native_frame", "direct"] {
        rust_files(&root.join(dir), &mut files);
    }
    // Native recording also calls the shared descriptor, admission,
    // sampler, register decode and Vulkan device/present helpers.
    files.extend([
        "desc.rs", "offer.rs", "native_pass/rres_sampler.rs", "native_pass/tables.rs",
        "vk/mod.rs", "vk/gate.rs", "vk/present.rs",
    ].map(|name| root.join(name)));
    let mut bad = Vec::new();
    for file in files {
        let rel = file.strip_prefix(&root).unwrap();
        let path = rel.to_string_lossy().replace(std::path::MAIN_SEPARATOR, "/");
        let depth = rel.components().count() - usize::from(rel.file_name().is_some_and(|name| name == "mod.rs"));
        let code = std::fs::read_to_string(&file).unwrap();
        let hits = format_wall_source(&path, depth, &code);
        if !hits.is_empty() {
            bad.push((path, hits));
        }
    }
    assert!(bad.is_empty(), "old image dependency reachable from native recording: {bad:?}");
}

#[test]
fn the_format_wall_follows_old_imports_and_finds_shared_wrappers() {
    let bad = "
pub use crate::gpu::{desc, images::{vk_format as decode}};
use super::super::images as old;
use crate::gpu as aliased;
fn helper() { old::texel_bytes(f); }
fn wrapped() { aliased :: images :: guest_size(t); }
fn direct() { crate :: gpu :: images :: aspects(f); }
";
    let hits = format_wall_source("native_frame/example.rs", 2, bad);
    assert_eq!(hits.into_iter().map(|(_, word)| word).collect::<Vec<_>>(), ["vk_format", "images", "guest_size", "aspects"]);
    let good = "
use crate::gpu::{native_frame::{images as native}, desc};
fn layout() { super::images::layout_format(4); native::vkformat::image_aspects(f); }
#[cfg(test)]
use crate::gpu::images as oracle;
";
    assert!(format_wall_source("native_frame/example.rs", 2, good).is_empty());
    let shared = "fn bridge() { super::images::texel_bytes(f); }";
    assert_eq!(format_wall_source("desc.rs", 1, shared), [(1, "texel_bytes".to_string())]);
    let capture = "fn texture() { crate::gpu::images::guest_view_extent(t); }\nfn replay() { crate::gpu::images::guest_view_extent(t); }";
    assert_eq!(format_wall_source("native_frame/save.rs", 2, capture), [(2, "guest_view_extent".to_string())]);
}

/// The old command processor (`gpu::cp`) and executor (`gpu::exec`): the native engine reads the game's command words and runs
/// them itself (`reader`, `regs`, `effects`, `draw`, `compute`), so no native draw or dispatch path calls into either. Non-test
/// native source only names the save collector's gate (`exec::enabled`, the old core's own
/// capture, `replay.rs`; `OLD_CORE_SIDE`). The pure helpers other shared modules take from `cp` (`Space`, `valid`) are reached
/// through `native_pass` and `direct`, never named here. The list may only shrink: the test fails when a listed path is gone
/// (take it off) or another file or path joins.
const OLD_CP_EXEC_SIDE: &[(&str, &str)] = &[("save.rs", "gpu::exec::enabled")];

/// The old command processor's and executor's module names, as a path segment or an item of a `use` tree.
fn is_old_cp_exec(id: &str) -> bool {
    id == "cp" || id == "exec"
}

/// Paths into `gpu::cp` or `gpu::exec` in a file's code (as `code_of` gives it): (path from `gpu::` or `super::`, line). A path
/// is `gpu::` or `super::` (not the tail of a longer identifier) followed by the whole word `cp` or `exec`, or by a `use` group
/// whose item starts with one (`use crate::gpu::{desc, cp}`). A longer name (`cp_x`, `exec_x`), a local alias
/// (`name as cp`), a method and a bare `cp::` after a glob import are not seen.
fn old_cp_exec_paths(code: &str) -> Vec<(String, usize)> {
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let b = code.as_bytes();
    let ident_end = |mut i: usize| {
        while i < b.len() && ident(b[i]) {
            i += 1;
        }
        i
    };
    let mut found = Vec::new();
    for head in ["gpu::", "super::"] {
        let mut from = 0;
        while let Some(at) = code[from..].find(head) {
            let at = from + at;
            let start = at + head.len();
            from = start;
            if at > 0 && ident(b[at - 1]) {
                continue;
            }
            let line = code[..at].matches('\n').count() + 1;
            if b.get(start) == Some(&b'{') {
                let mut depth = 0i32;
                let mut item = start + 1;
                for i in start..b.len() {
                    match b[i] {
                        b'{' => depth += 1,
                        b'}' | b',' if depth == 1 => {
                            let s = item + code[item..].bytes().take_while(|c| c.is_ascii_whitespace()).count();
                            let id = &code[s..ident_end(s)];
                            if is_old_cp_exec(id) {
                                found.push((format!("{head}{{{id}}}"), line));
                            }
                            item = i + 1;
                            if b[i] == b'}' {
                                break;
                            }
                        }
                        b'}' => depth -= 1,
                        _ => {}
                    }
                }
                continue;
            }
            let end = ident_end(start);
            if is_old_cp_exec(&code[start..end]) {
                let mut j = end;
                while j < b.len() && (ident(b[j]) || b[j] == b':') {
                    j += 1;
                }
                found.push((code[at..j].trim_end_matches(':').to_string(), line));
            }
        }
    }
    found.sort_by_key(|f| f.1);
    found
}

#[test]
fn native_frame_names_the_old_command_processor_and_executor_only_where_listed() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join("gpu").join("native_frame");
    let mut files = Vec::new();
    rust_files(&root, &mut files);
    assert!(!files.is_empty(), "no source under {}", root.display());
    let mut now: Vec<(String, String)> = Vec::new();
    for p in files {
        let rel = p.strip_prefix(&root).unwrap().to_string_lossy().replace(std::path::MAIN_SEPARATOR, "/");
        for (path, _) in old_cp_exec_paths(&code_of(&std::fs::read_to_string(&p).unwrap())) {
            now.push((rel.clone(), path));
        }
    }
    now.sort();
    now.dedup();
    let mut listed: Vec<(String, String)> = OLD_CP_EXEC_SIDE.iter().map(|&(f, p)| (f.to_string(), p.to_string())).collect();
    listed.sort();
    assert_eq!(now, listed, "native_frame names gpu::cp / gpu::exec in these places; OLD_CP_EXEC_SIDE may only shrink");
}

#[test]
fn the_cp_exec_wall_sees_what_it_should() {
    // Positive: a path call, a `super::super` path and a `use` group item are seen. Negative: a comment, a test item, a longer
    // name, the tail of a longer identifier, a local alias and another module of `gpu` are not.
    let text = "use a::b;\n// crate::gpu::cp::valid(a, 1)\nlet x = crate::gpu::cp::guest_readable(a, 4);\nlet y = super::super::exec::enabled();\nuse crate::gpu::{desc,\n    cp, vk};\nuse super::super::{NO_DETAIL, name as cp};\nlet z = safe::gpu::cp_x::f() + gpu::exec_x::g() + thegpu::cp::h();\nlet w = 1;\n#[cfg(test)]\nuse crate::gpu::exec::M;\nlet v = crate::gpu::desc::Tsharp::decode(w);\nlet u = crate::gpu::exec::player_install();\n";
    let found = old_cp_exec_paths(&code_of(text));
    assert_eq!(found, vec![
        ("gpu::cp::guest_readable".to_string(), 2),
        ("super::exec::enabled".to_string(), 3),
        ("gpu::{cp}".to_string(), 4),
        ("gpu::exec::player_install".to_string(), 10),
    ]);
    assert!(old_cp_exec_paths("use crate::gpu::{desc, vk::{self, Handle}, images};\nlet t = crate::gpu::native_frame::selected();").is_empty());
}


// The original walls check direct native references. These shared modules are
// also on the import boundary, including legacy callbacks and offline tools
// that still share files with the runtime.
const RUNTIME_BOUNDARY: &[&str] = &[
    "gpu/native_frame", "gpu/direct", "gpu/vk", "hle", "mem", "pcsettings",
    "gpu/native_pass/rres_sampler.rs", "gpu/native_pass/tables.rs", "gpu/native_pass/mod.rs",
    "gpu/precache.rs", "gpu/track.rs", "gpu/desc.rs", "gpu/offer.rs",
    "main.rs", "gpu/mod.rs", "mem.rs", "engine.rs", "dispmode.rs", "cullread.rs",
    "loader.rs", "patch.rs", "titlefix.rs", "sections.rs", "exception.rs", "thread.rs", "window_ram.rs",
];

// Existing imports recorded for the package split from native13. Each limit is
// tied to one file and one boundary. No file or directory is exempt. Owners can
// remove the entries as their shared services split or move to the reference build.
const REFERENCE_DEPENDENCIES: &[(&str, &str)] = &[
    ("cullread.rs", "cp:7 exec:16"),
    ("dispmode.rs", "images:1 upscale:2"),
    ("engine.rs", "cp:2 fe2:4 images:1 precache:1"),
    ("exception.rs", "resident:3 track:1 pcache:5"),
    ("gpu/direct/capture.rs", "exec:1"),
    ("gpu/direct/depth_slots.rs", "cp:1"),
    ("gpu/direct/part.rs", "core2:6 cp:2 exec:1 resident:2"),
    ("gpu/direct/span.rs", "cp:24"),
    ("gpu/direct/store/computevk/dual_trial.rs", "trcache:1"),
    ("gpu/direct/store/fromsave.rs", "exec:2"),
    ("gpu/direct/store/ready.rs", "trcache:2"),
    ("gpu/direct/store/tool.rs", "trcache:2"),
    ("gpu/direct/store/wholeset_sampler_census.rs", "native_pass/rres_sampler:4"),
    ("gpu/direct/store/wholetool/shape_check.rs", "trcache:2"),
    ("gpu/direct/store/wholetool/two_compute_ab.rs", "trcache:2"),
    ("gpu/direct/store_client.rs", "cp:2"),
    ("gpu/mod.rs", "core2:11 cp:39 exec:43 fe2:3 images:4 resident:2 vk/framewatch:1"),
    ("gpu/native_frame/bindless.rs", "native_pass/rres_sampler:5"),
    ("gpu/native_frame/bordertable.rs", "native_pass/rres_sampler:8"),
    ("gpu/native_frame/census.rs", "native_pass/direct:4"),
    ("gpu/native_frame/compute/compare.rs", "native_pass/rres_sampler:17"),
    ("gpu/native_frame/compute/fixcompb.rs", "native_pass/direct:6"),
    ("gpu/native_frame/compute/shape_probe.rs", "native_pass/direct:5"),
    ("gpu/native_frame/compute/survey.rs", "native_pass/rres_sampler:1"),
    ("gpu/native_frame/compute_tests/seam_consumer/compare_dispatch.rs", "native_pass/rres_sampler:11"),
    ("gpu/native_frame/coverproof.rs", "native_pass/direct:1"),
    ("gpu/native_frame/draw/color_cover.rs", "native_pass/direct:1"),
    ("gpu/native_frame/draw/reads.rs", "native_pass/direct:2"),
    ("gpu/native_frame/draw/survey.rs", "native_pass/direct:1"),
    ("gpu/native_frame/draw/tess_form.rs", "native_pass/direct:1"),
    ("gpu/native_frame/draw/witness_fixdrawsa.rs", "native_pass/direct:7 native_pass/rres_sampler:3"),
    ("gpu/native_frame/draw.rs", "native_pass/direct:18 native_pass/rres_sampler:54"),
    ("gpu/native_frame/drawstate.rs", "native_pass/direct:15"),
    ("gpu/native_frame/forms.rs", "native_pass/direct:7"),
    ("gpu/native_frame/forms_copy.rs", "native_pass/direct:4"),
    ("gpu/native_frame/gpudetile.rs", "native_pass/direct:4"),
    ("gpu/native_frame/gpuword.rs", "native_pass/direct:4"),
    ("gpu/native_frame/imagelife.rs", "native_pass/direct:1"),
    ("gpu/native_frame/images/dcckeys.rs", "precache:1"),
    ("gpu/native_frame/images/depth_restore.rs", "native_pass/direct:5"),
    ("gpu/native_frame/images/envelope.rs", "native_pass/rres_sampler:9"),
    ("gpu/native_frame/images/minmax.rs", "native_pass/rres_sampler:27"),
    ("gpu/native_frame/images/msaaattach.rs", "native_pass/direct:5"),
    ("gpu/native_frame/images/msaaimg.rs", "native_pass/direct:8"),
    ("gpu/native_frame/images/plane_msaa.rs", "native_pass/direct:6"),
    ("gpu/native_frame/images/vrsrate.rs", "native_pass/direct:1"),
    ("gpu/native_frame/images.rs", "native_pass/direct:1 native_pass/rres_sampler:11"),
    ("gpu/native_frame/issue/allwhy/what_if/shader_probe/descriptor_snapshot.rs", "native_pass/direct:4"),
    ("gpu/native_frame/issue/allwhy/what_if/shader_probe/readback.rs", "native_pass/rres_sampler:15"),
    ("gpu/native_frame/issue/allwhy/what_if/shader_probe.rs", "native_pass/direct:18"),
    ("gpu/native_frame/issue/allwhy/what_if/table_readback/graphics_fixture.rs", "native_pass/direct:12"),
    ("gpu/native_frame/issue/allwhy/what_if/translation_seal.rs", "native_pass/direct:1"),
    ("gpu/native_frame/issue/allwhy/what_if/wifcomp_dispatch_witnesses.rs", "native_pass/direct:8 native_pass/rres_sampler:1"),
    ("gpu/native_frame/issue/allwhy/what_if/wifdraw/fixdrawsc.rs", "native_pass/direct:5"),
    ("gpu/native_frame/issue/allwhy/what_if/wifdraw/fixm3b1b.rs", "native_pass/direct:1"),
    ("gpu/native_frame/issue/allwhy/what_if/wifdraw/witness_draw.rs", "native_pass/direct:1"),
    ("gpu/native_frame/issue/allwhy/what_if/wifdraw/witness_survey.rs", "native_pass/direct:3 native_pass/rres_sampler:1"),
    ("gpu/native_frame/issue/allwhy/what_if/wifrange/fixrangeb.rs", "native_pass/rres_sampler:9"),
    ("gpu/native_frame/issue/allwhy/what_if/wifrange/table_probe.rs", "native_pass/direct:6"),
    ("gpu/native_frame/issue/allwhy/what_if/wifrange/witness_descriptors.rs", "native_pass/rres_sampler:17"),
    ("gpu/native_frame/issue/allwhy/what_if/wifrange/witnesses.rs", "native_pass/rres_sampler:5"),
    ("gpu/native_frame/issue/barrier/depth.rs", "native_pass/direct:1"),
    ("gpu/native_frame/issue/barrier.rs", "native_pass/direct:1"),
    ("gpu/native_frame/issue/sched.rs", "native_pass/direct:3"),
    ("gpu/native_frame/issue/seam.rs", "native_pass/direct:4 native_pass/rres_sampler:6"),
    ("gpu/native_frame/live.rs", "native_pass/direct:4 native_pass/rres_sampler:7 precache:1"),
    ("gpu/native_frame/live_draw.rs", "native_pass/direct:2"),
    ("gpu/native_frame/lodfeed.rs", "native_pass/direct:4 native_pass/rres_sampler:5"),
    // The native output service uses the shared SDK extension inventory,
    // adapter probe, and temporal input gate. Reference settings and size
    // hooks run only through Backend::Legacy.
    ("gpu/native_frame/output_settings.rs", "upscale:27"),
    ("gpu/native_frame/msaa.rs", "native_pass/direct:4"),
    ("gpu/native_frame/pastate.rs", "native_pass/direct:21"),
    ("gpu/native_frame/prtpics/gpu.rs", "native_pass/direct:4"),
    ("gpu/native_frame/replay_cli.rs", "native_pass/direct:1 native_pass/rres_sampler:1 upscale:1"),
    ("gpu/native_frame/resolve.rs", "native_pass/direct:4"),
    ("gpu/native_frame/save.rs", "exec:1 images:3"),
    ("gpu/native_frame/savedstore.rs", "native_pass/direct:63"),
    ("gpu/native_frame/setpool.rs", "native_pass/direct:1"),
    ("gpu/native_frame/shading_rate.rs", "native_pass/direct:1"),
    ("gpu/native_frame/stagedecode/wiftrans.rs", "native_pass/direct:5"),
    ("gpu/native_frame/stagedecode.rs", "native_pass/direct:15 native_pass/rres_sampler:1"),
    ("gpu/native_frame/storecap.rs", "native_pass/direct:23"),
    ("gpu/native_frame/targets/depth_block.rs", "native_pass/direct:1"),
    ("gpu/native_frame/targets.rs", "native_pass/direct:3"),
    ("gpu/native_pass/mod.rs", "native_pass/direct:5"),
    ("gpu/native_pass/rres_sampler.rs", "native_pass/direct:8"),
    ("gpu/precache.rs", "cp:1 exec:1 fe2:2 homes:2 track:2"),
    ("gpu/track.rs", "exec:2 fe2:3 homes:2 precache:2 resident:4"),
    ("gpu/vk/defer/object.rs", "native_pass/direct:9"),
    ("gpu/vk/framewatch.rs", "cp:1 exec:4"),
    ("gpu/vk/mod.rs", "exec:3 fe2:1 native_pass/direct:16 pcache:2 resident:2 upscale:4"),
    ("gpu/vk/output.rs", "native_pass/direct:4"),
    ("gpu/vk/pbin.rs", "pcache:1"),
    ("gpu/vk/present.rs", "upscale:5 vk/framewatch:6"),
    ("gpu/vk/sharpen.rs", "native_pass/direct:4"),
    ("hle/kernel/fs.rs", "preload:1 track:5"),
    ("hle/libs/acm.rs", "cp:1"),
    ("hle/libs/acm_conv.rs", "cp:1"),
    // The shared registration record includes the relocated stage header
    // captured during native startup. The receipt does not start capture.
    ("hle/libs/agc.rs", "cp:2 native_pass/direct:19 precompile:2"),
    ("hle/libs/ampr.rs", "track:3"),
    ("hle/libs/savedata.rs", "cp:1 track:1"),
    ("hle/libs/videoout.rs", "cp:1 exec:3 images:5 upscale:1 vk/framewatch:1"),
    ("main.rs", "cp:6 exec:22 fe2:8 images:9 native_pass/direct:8 pcache:11 precompile:2 preload:2 trcache:2 upscale:5 vk/framewatch:3"),
    ("mem.rs", "exec:6 fe2:11 precache:1 resident:29 track:12"),
    ("pcsettings/mod.rs", "images:2 upscale:4"),
];

fn reference_boundary(path: &[&str]) -> Option<&'static str> {
    match path {
        ["gpu", "exec", ..] => Some("exec"),
        ["gpu", "cp", ..] => Some("cp"),
        ["gpu", "core2", ..] => Some("core2"),
        ["gpu", "fe2", ..] => Some("fe2"),
        ["gpu", "resident", ..] => Some("resident"),
        ["gpu", "homes", ..] => Some("homes"),
        ["gpu", "precache", ..] => Some("precache"),
        ["gpu", "precompile", ..] => Some("precompile"),
        ["gpu", "track", ..] => Some("track"),
        ["gpu", "images", ..] => Some("images"),
        ["gpu", "upscale", ..] => Some("upscale"),
        ["gpu", "pcache", ..] => Some("pcache"),
        ["gpu", "preload", ..] => Some("preload"),
        ["gpu", "trcache", ..] => Some("trcache"),
        ["gpu", "native_pass", "direct", ..] => Some("native_pass/direct"),
        ["gpu", "native_pass", "rres_sampler", ..] => Some("native_pass/rres_sampler"),
        ["gpu", "vk", "framewatch", ..] => Some("vk/framewatch"),
        ["gpu", "*"] | ["gpu", "native_pass" | "vk", "*"] => Some("glob"),
        _ => None,
    }
}

/// Blank literals and comments before looking at references. Leave their
/// newlines in place, and leave lifetimes (which start with an apostrophe).
fn dependency_code(source: &str) -> String {
    let mut code = String::with_capacity(source.len());
    let bytes = source.as_bytes();
    let mut at = 0;
    while at < bytes.len() {
        let start = at;
        let rest = &source[at..];
        if rest.starts_with("//") {
            at += rest.find('\n').unwrap_or(rest.len());
        } else if rest.starts_with("/*") {
            let mut depth = 1;
            at += 2;
            while at < bytes.len() && depth != 0 {
                match bytes.get(at..at + 2) {
                    Some(b"/*") => { depth += 1; at += 2; }
                    Some(b"*/") => { depth -= 1; at += 2; }
                    _ => at += 1,
                }
            }
        } else if rest.starts_with('"') {
            let hashes = bytes[..at].iter().rev().take_while(|&&b| b == b'#').count();
            let raw = at > hashes && bytes[at - hashes - 1] == b'r';
            at += 1;
            if raw {
                let end = format!("\"{}", "#".repeat(hashes));
                at += source[at..].find(&end).map_or(bytes.len() - at, |n| n + end.len());
            } else {
                while let Some(&b) = bytes.get(at) {
                    at += 1;
                    if b == b'"' {
                        break;
                    }
                    if b == b'\\' && at < bytes.len() {
                        at += 1;
                    }
                }
            }
        } else if let Some(body) = rest.strip_prefix('\'') {
            // A simple character or an escaped character, as opposed to 'a or 'static.
            let len = match body.as_bytes() {
                [b'\\', b'u', b'{', ..] => body.find('}').map(|n| n + 1),
                [b'\\', b'x', _, _, ..] => Some(4),
                [b'\\', _, ..] => Some(2),
                _ => body.chars().next().map(char::len_utf8),
            };
            if let Some(len) = len.filter(|&len| body.as_bytes().get(len) == Some(&b'\'')) {
                at += len + 2;
            } else {
                code.push('\'');
                at += 1;
                continue;
            }
        } else {
            let ch = rest.chars().next().unwrap();
            code.push(ch);
            at += ch.len_utf8();
            continue;
        }
        code.extend(bytes[start..at].iter().map(|&b| if b == b'\n' { '\n' } else { ' ' }));
    }
    code_of(&code)
}

fn source_module(file: &str) -> Vec<&str> {
    let file = file.trim_end_matches(".rs");
    let mut module: Vec<_> = file.split('/').collect();
    if module.last() == Some(&"mod") || file == "main" {
        module.pop();
    }
    // The direct implementation is mounted inside native_pass with #[path].
    if module.starts_with(&["gpu", "direct"]) {
        module.insert(1, "native_pass");
    }
    module
}

fn resolve_dependency<'a>(
    path: &[&'a str], module: &[&'a str], aliases: &std::collections::BTreeMap<&'a str, Vec<&'a str>>,
) -> Option<Vec<&'a str>> {
    match path {
        ["crate", rest @ ..] => Some(rest.to_vec()),
        ["gpu", ..] => Some(path.to_vec()),
        ["self", rest @ ..] => Some([module, rest].concat()),
        ["super", ..] => {
            let parents = path.iter().take_while(|&&name| name == "super").count();
            let depth = module.len().checked_sub(parents)?;
            Some([&module[..depth], &path[parents..]].concat())
        }
        [alias, rest @ ..] => aliases.get(alias)
            .map(|prefix| [prefix.as_slice(), rest].concat())
            .or_else(|| {
                let relative = [module, path].concat();
                reference_boundary(&relative).is_some().then_some(relative)
            }),
        [] => None,
    }
}

fn boundary_references(file: &str, source: &str) -> std::collections::BTreeMap<&'static str, usize> {
    let code = dependency_code(source);
    let tokens = path_tokens(&code);
    let module = source_module(file);
    let mut uses = Vec::new();
    let mut in_use = vec![false; tokens.len()];
    for (at, &(word, _)) in tokens.iter().enumerate() {
        if word == "use" && !in_use[at] {
            let mut end = at + 1;
            walk_use(&tokens, &mut end, &mut Vec::new(), &mut |path, _, alias| {
                uses.push((path.to_vec(), alias));
            });
            in_use[at..end].fill(true);
        }
    }

    let mut aliases = std::collections::BTreeMap::new();
    loop {
        let before = aliases.len();
        for (path, alias) in &uses {
            if let Some(&name) = alias.as_ref().or_else(|| path.last()).filter(|&&name| name != "*") {
                if !aliases.contains_key(name) {
                    if let Some(full) = resolve_dependency(path, &module, &aliases).filter(|p| p.starts_with(&["gpu"])) {
                        aliases.insert(name, full);
                    }
                }
            }
        }
        if before == aliases.len() {
            break;
        }
    }

    let mut found = std::collections::BTreeMap::new();
    let mut record = |path: &[&str]| {
        if let Some(kind) = resolve_dependency(path, &module, &aliases).as_deref().and_then(reference_boundary) {
            if reference_boundary(&module) != Some(kind) {
                *found.entry(kind).or_insert(0) += 1;
            }
        }
    };
    for (path, _) in &uses {
        record(path);
    }
    for (start, &(word, _)) in tokens.iter().enumerate() {
        if in_use[start] || !path_word(word) || start > 0 && matches!(tokens[start - 1].0, "." | "::") {
            continue;
        }
        let mut end = start + 1;
        while tokens.get(end).is_some_and(|t| t.0 == "::")
            && tokens.get(end + 1).is_some_and(|t| path_word(t.0))
        {
            end += 2;
        }
        if end > start + 1 {
            let path: Vec<_> = tokens[start..end].iter().step_by(2).map(|t| t.0).collect();
            record(&path);
        }
    }
    found
}

fn new_boundary_references(
    file: &str, source: &str, admitted: &[(&str, &str)],
) -> Vec<(&'static str, usize, usize)> {
    let known = admitted.iter().find(|(owner, _)| *owner == file).map_or("", |(_, entries)| *entries);
    boundary_references(file, source).into_iter().filter_map(|(kind, actual)| {
        let limit = known.split_whitespace().find_map(|entry| {
            let (name, count) = entry.split_once(':').expect("reference boundary entry");
            (name == kind).then(|| count.parse::<usize>().expect("reference boundary count"))
        }).unwrap_or(0);
        (actual > limit).then_some((kind, actual, limit))
    }).collect()
}

#[test]
fn runtime_source_wall_rejects_new_reference_dependencies() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut files = Vec::new();
    for entry in RUNTIME_BOUNDARY {
        let path = root.join(entry);
        if entry.ends_with(".rs") {
            files.push(path);
        } else {
            assert!(path.is_dir(), "missing source wall root {path:?}");
            rust_files(&path, &mut files);
        }
    }
    files.sort();
    files.dedup();
    let mut violations = Vec::new();
    for file in files {
        let rel = file.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/");
        let source = std::fs::read_to_string(&file).unwrap();
        for (kind, actual, registered) in new_boundary_references(&rel, &source, REFERENCE_DEPENDENCIES) {
            violations.push(format!("{rel} -> {kind}: {actual} reference(s), {registered} registered"));
        }
    }
    assert!(violations.is_empty(), "new dependency across the native/runtime boundary:\n{}", violations.join("\n"));
}

#[test]
fn runtime_source_wall_covers_indirect_reference_routes() {
    let cases = [
        ("gpu/native_frame/live/new.rs", "use crate::gpu::precache as cache; fn f() { cache::take(); }", "precache"),
        ("gpu/precache.rs", "use super::{fe2, homes, track};", "fe2"),
        ("gpu/native_frame/run.rs", "use crate::gpu::native_pass as pass; use pass::{direct as old};", "native_pass/direct"),
        ("gpu/direct/new.rs", "use super::super::super::core2 as old;", "core2"),
        ("gpu/native_frame/draw.rs", "use crate::gpu::native_pass::rres_sampler as sampling;", "native_pass/rres_sampler"),
        ("gpu/vk/mod.rs", "fn start() { super::upscale::device_needs(); }", "upscale"),
        ("gpu/vk/present.rs", "use super::{self as vulkan}; fn show() { vulkan::framewatch::init(); }", "vk/framewatch"),
        ("gpu/vk/framewatch.rs", "use crate::gpu as shared; fn f() { shared::exec::stats(); }", "exec"),
        ("hle/libs/agc.rs", "fn new_bridge() { crate::gpu::precompile::created(); }", "precompile"),
        ("pcsettings/mod.rs", "use crate::{gpu::{images as old}}; fn set() { old::ANISO.store(2, relaxed); }", "images"),
        ("mem.rs", "use crate::gpu::{resident as mirror}; fn f() { mirror::page(); }", "resident"),
        ("loader.rs", "use crate::gpu::images as legacy; fn f() { legacy::init(); }", "images"),
        ("thread.rs", "use crate::{gpu as renderer}; fn launch() { renderer::core2::boot(); }", "core2"),
        ("gpu/native_frame/new.rs", "use crate::gpu::*;", "glob"),
    ];
    for (file, source, forbidden) in cases {
        assert!(new_boundary_references(file, source, &[]).iter().any(|&(name, _, _)| name == forbidden), "{file}: {source}");
    }

    let control = r##"
        use super::{images, submit};
        fn draw() {
            let notes = r#"crate::gpu::exec::enabled()"#;
            /* crate::gpu::resident::page(); */
            images::sample();
        }
        #[cfg(test)]
        fn oracle() { crate::gpu::core2::compare(); }
    "##;
    assert!(boundary_references("gpu/native_frame/draw.rs", control).is_empty());

    let known = [("gpu/vk/mod.rs", "upscale:1")];
    let one = "fn start() { super::upscale::device_needs(); }";
    assert!(new_boundary_references(known[0].0, one, &known).is_empty());
    assert_eq!(new_boundary_references(known[0].0, &format!("{one}\n{one}"), &known), [("upscale", 2, 1)]);
}
