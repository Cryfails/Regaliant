//! Which source files are compiled only under `#[cfg(test)]`, found by reading the `mod` declarations from the crate roots.
//!
//! The Rust reference defines how a `mod name;` declaration finds its file (`name.rs` or `name/mod.rs` beside the declaring
//! module, and a `#[path]` attribute relative to the declaring file's directory), and `#[cfg(test)]` on the declaration
//! (or on an enclosing item, or `#![cfg(test)]` at the head of a file) leaves the module out of every non-test build. A
//! file is test-only when every declaration that reaches it is under such a condition. There is no list of names and no
//! file-name pattern. Nothing here runs outside `cargo test`.

use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};

/// Blank comments and the inside of string and character literals, keeping every byte offset and newline.
fn mask(src: &[u8]) -> Vec<u8> {
    let mut out = src.to_vec();
    let n = src.len();
    let blank = |out: &mut Vec<u8>, from: usize, to: usize| {
        for b in &mut out[from..to] {
            if *b != b'\n' {
                *b = b' ';
            }
        }
    };
    let ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut i = 0;
    while i < n {
        let c = src[i];
        if c == b'/' && i + 1 < n && src[i + 1] == b'/' {
            let end = src[i..].iter().position(|&b| b == b'\n').map_or(n, |p| i + p);
            blank(&mut out, i, end);
            i = end;
        } else if c == b'/' && i + 1 < n && src[i + 1] == b'*' {
            let mut depth = 1;
            let mut j = i + 2;
            while j < n && depth > 0 {
                if src[j] == b'/' && j + 1 < n && src[j + 1] == b'*' {
                    depth += 1;
                    j += 2;
                } else if src[j] == b'*' && j + 1 < n && src[j + 1] == b'/' {
                    depth -= 1;
                    j += 2;
                } else {
                    j += 1;
                }
            }
            blank(&mut out, i, j);
            i = j;
        } else if c == b'r' && (i == 0 || !ident(src[i - 1])) && {
            let mut j = i + 1;
            while j < n && src[j] == b'#' {
                j += 1;
            }
            j < n && src[j] == b'"'
        } {
            let hashes = src[i + 1..].iter().take_while(|&&b| b == b'#').count();
            let open = i + 1 + hashes;
            let mut close = vec![b'"'];
            close.extend(std::iter::repeat_n(b'#', hashes));
            let end = src[open + 1..].windows(close.len()).position(|w| w == &close[..]).map_or(n, |p| open + 1 + p + close.len());
            blank(&mut out, open + 1, end.saturating_sub(close.len()).max(open + 1));
            i = end;
        } else if c == b'"' {
            let mut j = i + 1;
            while j < n && src[j] != b'"' {
                j += if src[j] == b'\\' { 2 } else { 1 };
            }
            let j = j.min(n);
            blank(&mut out, i + 1, j);
            i = j + 1;
        } else if c == b'\'' {
            if i + 1 < n && src[i + 1] == b'\\' {
                let mut j = i + 2;
                while j < n && src[j] != b'\'' {
                    j += 1;
                }
                blank(&mut out, i + 1, j.min(n));
                i = j + 1;
            } else if i + 2 < n && src[i + 2] == b'\'' {
                blank(&mut out, i + 1, i + 2);
                i += 3;
            } else {
                i += 1;
            }
        } else {
            i += 1;
        }
    }
    out
}

/// Does this cfg predicate hold only when `test` is set? `all` needs one operand that does; `any` needs every operand to;
/// `not` and every other predicate do not (the file is then audited, which is the conservative side).
fn requires_test(pred: &str) -> bool {
    fn operands(args: &str) -> Vec<&str> {
        let (mut out, mut depth, mut from) = (Vec::new(), 0, 0);
        for (i, c) in args.char_indices() {
            match c {
                '(' => depth += 1,
                ')' => depth -= 1,
                ',' if depth == 0 => {
                    out.push(&args[from..i]);
                    from = i + 1;
                }
                _ => {}
            }
        }
        if from < args.len() {
            out.push(&args[from..]);
        }
        out
    }
    if pred == "test" {
        return true;
    }
    if let Some(args) = pred.strip_prefix("all(").and_then(|r| r.strip_suffix(')')) {
        return operands(args).into_iter().any(requires_test);
    }
    if let Some(args) = pred.strip_prefix("any(").and_then(|r| r.strip_suffix(')')) {
        let ops = operands(args);
        return !ops.is_empty() && ops.into_iter().all(requires_test);
    }
    false
}

fn attr_is_test_only(attr: &str) -> bool {
    let squeezed: String = attr.chars().filter(|c| !c.is_whitespace()).collect();
    squeezed.strip_prefix("cfg(").and_then(|r| r.strip_suffix(')')).is_some_and(requires_test)
}

fn attr_path(attr: &str) -> Option<String> {
    let rest = attr.trim().strip_prefix("path")?.trim_start().strip_prefix('=')?.trim();
    Some(rest.strip_prefix('"')?.strip_suffix('"')?.to_string())
}

struct Item {
    test_only: bool,
    path: Option<String>,
    /// `Some(name)` when the item is `mod name;` or `mod name { .. }` (any visibility).
    module: Option<String>,
    /// The byte range of the inside of `{ .. }`.
    body: Option<(usize, usize)>,
}

struct Items {
    inner_test_only: bool,
    items: Vec<Item>,
}

fn matching(m: &[u8], open: usize) -> usize {
    let mut depth = 0;
    for (i, &c) in m.iter().enumerate().skip(open) {
        match c {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                depth -= 1;
                if depth == 0 {
                    return i;
                }
            }
            _ => {}
        }
    }
    m.len().saturating_sub(1)
}

fn items_in(m: &[u8], o: &[u8], range: (usize, usize)) -> Items {
    let (mut i, end) = range;
    let mut out = Items { inner_test_only: false, items: Vec::new() };
    loop {
        let mut test_only = false;
        let mut path = None;
        loop {
            while i < end && m[i].is_ascii_whitespace() {
                i += 1;
            }
            if i < end && m[i] == b'#' {
                let inner = i + 1 < end && m[i + 1] == b'!';
                let mut open = i + 1 + usize::from(inner);
                while open < end && m[open].is_ascii_whitespace() {
                    open += 1;
                }
                if open >= end || m[open] != b'[' {
                    break;
                }
                let close = matching(m, open).min(end - 1);
                let text = std::str::from_utf8(&o[open + 1..close]).unwrap_or("");
                if inner {
                    out.inner_test_only |= attr_is_test_only(text);
                } else {
                    test_only |= attr_is_test_only(text);
                    path = path.or_else(|| attr_path(text));
                }
                i = close + 1;
            } else {
                break;
            }
        }
        if i >= end {
            return out;
        }
        let head_from = i;
        let mut depth = 0;
        let mut stop = end;
        while i < end {
            match m[i] {
                b'(' | b'[' => depth += 1,
                b')' | b']' => depth -= 1,
                b'{' | b';' if depth == 0 => {
                    stop = i;
                    break;
                }
                _ => {}
            }
            i += 1;
        }
        let head = String::from_utf8_lossy(&m[head_from..stop]).into_owned();
        let words: Vec<&str> = head.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).filter(|w| !w.is_empty()).collect();
        let module = (words.len() >= 2 && words[words.len() - 2] == "mod" && (words.len() == 2 || words[0] == "pub"))
            .then(|| words[words.len() - 1].to_string());
        let mut body = None;
        if stop < end && m[stop] == b'{' {
            let close = matching(m, stop).min(end);
            body = Some((stop + 1, close));
            i = close + 1;
            let mut j = i;
            while j < end && m[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < end && m[j] == b';' {
                i = j + 1;
            }
        } else {
            i = stop + 1;
        }
        out.items.push(Item { test_only, path, module, body });
    }
}

fn normalized(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

#[derive(Default)]
struct Reached {
    test: BTreeSet<PathBuf>,
    plain: BTreeSet<PathBuf>,
    done: BTreeSet<(PathBuf, bool, bool)>,
}

/// `mod_rs`: the file owns its directory (a crate root, `mod.rs`, or a file loaded through `#[path]`); any other file
/// `dir/x.rs` owns `dir/x/`.
fn walk(file: &Path, mod_rs: bool, inherited_test: bool, reached: &mut Reached) {
    let file = normalized(file);
    let Ok(source) = std::fs::read(&file) else { return };
    if !reached.done.insert((file.clone(), mod_rs, inherited_test)) {
        return;
    }
    let masked = mask(&source);
    let top = items_in(&masked, &source, (0, source.len()));
    let own_test = inherited_test || top.inner_test_only || (!top.items.is_empty() && top.items.iter().all(|item| item.test_only));
    if own_test {
        reached.test.insert(file.clone());
    } else {
        reached.plain.insert(file.clone());
    }
    let dir = file.parent().unwrap_or(Path::new("")).to_path_buf();
    let owned = if mod_rs { dir.clone() } else { dir.join(file.file_stem().unwrap_or_default()) };
    visit(&top.items, &masked, &source, (&dir, &owned, false), own_test, reached);
}

/// `place`: the declaring file's directory, the directory its modules at this depth live in, and whether this depth is
/// inside an inline module.
fn visit(items: &[Item], m: &[u8], o: &[u8], place: (&Path, &Path, bool), test: bool, reached: &mut Reached) {
    let (file_dir, owned, inline) = place;
    for item in items {
        let Some(name) = &item.module else { continue };
        let test = test || item.test_only;
        match item.body {
            Some(range) => {
                let inner = items_in(m, o, range);
                let nested = owned.join(item.path.as_deref().unwrap_or(name));
                visit(&inner.items, m, o, (file_dir, &nested, true), test || inner.inner_test_only, reached);
            }
            None => {
                if let Some(path) = &item.path {
                    // A path on a declaration outside an inline module is relative to the declaring file's directory;
                    // inside one it is relative to the directory the inline modules name.
                    let base = if inline { owned } else { file_dir };
                    walk(&base.join(path), true, test, reached);
                } else if owned.join(format!("{name}.rs")).is_file() {
                    walk(&owned.join(format!("{name}.rs")), false, test, reached);
                } else {
                    walk(&owned.join(name).join("mod.rs"), true, test, reached);
                }
            }
        }
    }
}

/// Every `.rs` file under `src` that is compiled only under `cfg(test)`, reached from `lib.rs`, `main.rs` and `bin/`.
/// A file no declaration reaches is not in the set, so it stays audited.
pub(super) fn test_only_files(src: &Path) -> BTreeSet<PathBuf> {
    let mut reached = Reached::default();
    for root in ["lib.rs", "main.rs"] {
        if src.join(root).is_file() {
            walk(&src.join(root), true, false, &mut reached);
        }
    }
    if let Ok(entries) = std::fs::read_dir(src.join("bin")) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "rs") {
                walk(&path, true, false, &mut reached);
            } else if path.join("main.rs").is_file() {
                walk(&path.join("main.rs"), true, false, &mut reached);
            }
        }
    }
    reached.test.difference(&reached.plain).cloned().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scratch(PathBuf);

    impl Scratch {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("dsport-test-scope-{}-{tag}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Scratch(dir)
        }

        fn put(&self, rel: &str, text: &str) {
            let path = self.0.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }

        fn only(&self) -> BTreeSet<String> {
            test_only_files(&self.0).iter().map(|p| p.strip_prefix(&self.0).unwrap().to_string_lossy().replace('\\', "/")).collect()
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn predicate_forms_that_hold_only_under_test() {
        for (pred, expect) in [
            ("test", true), ("all(test,unix)", true), ("all(unix,test)", true), ("all(unix,windows)", false),
            ("any(test,unix)", false), ("any(test,all(test,unix))", true), ("not(test)", false), ("unix", false),
            ("feature=\"test\"", false), ("any()", false), ("all(any(test,test),x)", true),
        ] {
            assert_eq!(requires_test(pred), expect, "{pred}");
        }
    }

    #[test]
    fn mask_blanks_comments_and_literals_and_keeps_offsets() {
        let src = "mod a; // mod b;\n/* mod c; /* nested */ mod d; */ let s = \"mod e; {\"; let r = r#\"mod f; \"x\"#; let c = '{'; fn g<'a>() {}\n";
        let m = mask(src.as_bytes());
        assert_eq!(m.len(), src.len());
        let text = String::from_utf8(m).unwrap();
        assert!(text.contains("mod a;") && text.contains("fn g<'a>() {}"));
        for gone in ["mod b", "mod c", "mod d", "mod e", "mod f", "'{'"] {
            assert!(!text.contains(gone), "{gone} in {text}");
        }
        assert_eq!(text.matches('\n').count(), src.matches('\n').count());
    }

    #[test]
    fn declarations_decide_by_reading_mods_every_form() {
        let t = Scratch::new("forms");
        t.put("lib.rs", concat!(
            "#[cfg(test)]\nmod plain_t;\n",
            "#[cfg(all(test, unix))]\npub(crate) mod all_t;\n",
            "#[cfg(any(test, unix))]\nmod any_t;\n",
            "#[cfg(not(test))]\nmod not_t;\n",
            "#[cfg(test)]\n#[path = \"elsewhere/z.rs\"]\nmod path_t;\n",
            "#[cfg(test)]\nmod dir_t;\n",
            "#[cfg(test)]\nmod inline_t { mod deep; }\n",
            "mod both;\n#[cfg(test)]\nmod both_again { #[path = \"../both.rs\"] mod b; }\n",
            "mod runtime;\n",
            "mod all_items_test;\n",
            "mod inner_attr;\n",
            "mod mixed;\n",
            "mod named_tests;\n",
            "// #[cfg(test)]\n// mod commented;\nmod commented;\n",
            "const S: &str = \"#[cfg(test)] mod in_string;\";\n",
        ));
        for f in ["plain_t.rs", "all_t.rs", "any_t.rs", "not_t.rs", "elsewhere/z.rs", "both.rs", "runtime.rs", "named_tests.rs", "commented.rs", "in_string.rs"] {
            t.put(f, "fn f() {}\n");
        }
        t.put("plain_t.rs", "mod child;\n");
        t.put("plain_t/child.rs", "mod grand;\n");
        t.put("plain_t/child/grand.rs", "fn g() {}\n");
        t.put("dir_t/mod.rs", "mod below;\n");
        t.put("dir_t/below.rs", "fn f() {}\n");
        t.put("inline_t/deep.rs", "fn f() {}\n");
        t.put("all_items_test.rs", "#[cfg(test)]\nfn a() {}\n#[cfg(test)]\nmod m { fn b() {} }\n#[cfg(test)]\nmod below;\n");
        t.put("all_items_test/below.rs", "fn f() {}\n");
        t.put("inner_attr.rs", "#![cfg(test)]\nfn a() {}\nmod sub;\n");
        t.put("inner_attr/sub.rs", "fn f() {}\n");
        t.put("mixed.rs", "#[cfg(test)]\nfn a() {}\nfn b() {}\n#[cfg(test)]\nmod below;\n");
        t.put("mixed/below.rs", "fn f() {}\n");
        t.put("orphan.rs", "fn f() {}\n");
        assert_eq!(t.only(), BTreeSet::from([
            "all_items_test.rs", "all_items_test/below.rs", "all_t.rs", "dir_t/mod.rs", "dir_t/below.rs", "elsewhere/z.rs",
            "inline_t/deep.rs", "inner_attr.rs", "inner_attr/sub.rs", "mixed/below.rs", "plain_t.rs", "plain_t/child.rs", "plain_t/child/grand.rs",
        ].map(String::from)));
    }
}
