//! Source audit of the original reader and taint producers, independent of the report visitor.

use super::*;
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Copy)]
struct Token<'a> {
    text: &'a str,
    line: usize,
}

// The audit needs string values, unlike the host-life audit, which can erase literals.
fn tokens(mut source: &str) -> Vec<Token<'_>> {
    let mut out = Vec::new();
    let mut line = 1;
    while let Some(c) = source.chars().next() {
        let (len, keep) = if source.starts_with("//") {
            (source.find('\n').unwrap_or(source.len()), false)
        } else if source.starts_with("/*") {
            let mut nesting = 1;
            let mut i = 2;
            let bytes = source.as_bytes();
            while i + 1 < bytes.len() && nesting != 0 {
                match &bytes[i..i + 2] {
                    b"/*" => { nesting += 1; i += 2; }
                    b"*/" => { nesting -= 1; i += 2; }
                    _ => i += 1,
                }
            }
            (if nesting == 0 { i } else { bytes.len() }, false)
        } else if c == 'r' && matches!(source.as_bytes().get(1), Some(b'"' | b'#')) {
            let hashes = source.as_bytes()[1..].iter().take_while(|&&b| b == b'#').count();
            if source.as_bytes().get(1 + hashes) == Some(&b'"') {
                let end = format!("\"{}", "#".repeat(hashes));
                let inner = &source[2 + hashes..];
                (inner.find(&end).map_or(source.len(), |i| i + 2 + hashes + end.len()), true)
            } else {
                (1, true)
            }
        } else if c == '"' {
            let mut escaped = false;
            let mut len = source.len();
            for (i, next) in source.char_indices().skip(1) {
                if next == '"' && !escaped {
                    len = i + 1;
                    break;
                }
                escaped = next == '\\' && !escaped;
            }
            (len, true)
        } else if c == '\'' {
            // A character literal can contain a delimiter. A lifetime is tokenized as punctuation and an identifier.
            let mut tail = source[1..].char_indices();
            let ends = match tail.next() {
                Some((_, '\\')) => tail.next().and_then(|_| tail.next()),
                Some(_) => tail.next(),
                None => None,
            };
            (ends.filter(|&(_, c)| c == '\'').map_or(1, |(i, _)| i + 2), true)
        } else if c == '_' || c.is_ascii_alphanumeric() {
            (source.bytes().take_while(|&b| b == b'_' || b.is_ascii_alphanumeric()).count(), true)
        } else if source.starts_with("::") {
            (2, true)
        } else {
            (c.len_utf8(), !c.is_whitespace())
        };
        let (text, rest) = source.split_at(len);
        if keep {
            out.push(Token { text, line });
        }
        line += text.bytes().filter(|&b| b == b'\n').count();
        source = rest;
    }
    out
}

fn until(tokens: &[Token<'_>], start: usize, end: &[&str]) -> usize {
    let mut nested = Vec::new();
    for (i, token) in tokens.iter().enumerate().skip(start) {
        if nested.is_empty() && end.contains(&token.text) {
            return i;
        }
        match token.text {
            "(" => nested.push(")"),
            "[" => nested.push("]"),
            "{" => nested.push("}"),
            close if nested.last() == Some(&close) => { nested.pop(); }
            _ => {}
        }
    }
    tokens.len()
}

fn production(source: &str) -> Vec<Token<'_>> {
    let tokens = tokens(source);
    let mut out = Vec::new();
    let mut i = 0;
    while i < tokens.len() {
        let starts = |prefix: &[&str]| tokens[i..].iter().map(|t| t.text).take(prefix.len()).eq(prefix.iter().copied());
        let attr = if starts(&["#", "[", "test", "]"]) { 4 }
            else if starts(&["#", "[", "cfg", "(", "test", ")", "]"]) { 7 }
            else { 0 };
        if attr == 0 {
            out.push(tokens[i]);
            i += 1;
        } else {
            let body = until(&tokens, i + attr, &["{", ";"]);
            i = if tokens.get(body).is_some_and(|t| t.text == "{") {
                until(&tokens, body + 1, &["}"]) + 1
            } else {
                body + 1
            };
        }
    }
    out
}

fn rust_sources(root: &Path, at: &Path, out: &mut BTreeMap<String, String>) {
    for entry in std::fs::read_dir(at).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy();
        if matches!(name.as_ref(), "tests" | "fixtures" | "tests.rs" | "audit.rs") || name.ends_with("_tests.rs") {
            continue;
        }
        if path.is_dir() {
            rust_sources(root, &path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            let key = path.strip_prefix(root).unwrap().to_string_lossy().replace('\\', "/");
            out.insert(key, std::fs::read_to_string(&path).unwrap());
        }
    }
}

#[derive(Debug, Eq, Ord, PartialEq, PartialOrd)]
struct Producer {
    file: String,
    line: usize,
    kind: String,
    name_or_family: String,
}

fn label<'a>(arg: &[Token<'a>], constants: &BTreeMap<&str, &[Token<'a>]>, depth: usize) -> Option<&'a str> {
    if depth == 0 {
        return None;
    }
    let first = arg.first()?.text;
    if arg.len() == 1 && first.starts_with('"') {
        return Some(first);
    }
    if arg.len() == 1 {
        return label(constants.get(first)?, constants, depth - 1);
    }
    let tail: Vec<_> = arg[1..].iter().map(|token| token.text).collect();
    if let ["[", index, "]"] = tail.as_slice() {
        let mut body = *constants.get(first)?;
        for _ in 0..depth {
            let key = body.first()?.text;
            if key == "[" {
                let mut i = 1;
                for _ in 0..index.parse::<usize>().ok()? {
                    i = until(body, i, &[",", "]"]);
                    if body.get(i)?.text == "]" { return None; }
                    i += 1;
                }
                return label(&body[i..until(body, i, &[",", "]"])], constants, depth - 1);
            }
            if body.len() != 1 { return None; }
            body = constants.get(key)?;
        }
    }
    None
}

fn scan(root: &Path) -> Vec<Producer> {
    let mut sources = BTreeMap::new();
    rust_sources(root, root, &mut sources);
    let mut sites = Vec::new();
    for (file, source) in sources {
        let stream = production(&source);
        let mut constants = BTreeMap::new();
        for (i, _) in stream.iter().enumerate().filter(|(_, t)| t.text == "const") {
            if stream.get(i + 2).is_some_and(|t| t.text == ":") {
                let init = until(&stream, i + 3, &["=", ";", "{"]);
                if stream.get(init).is_some_and(|t| t.text == "=") {
                    let end = until(&stream, init + 1, &[";"]);
                    constants.insert(stream[i + 1].text, &stream[init + 1..end]);
                }
            }
        }
        for (i, token) in stream.iter().enumerate() {
            let Some(receiver) = i.checked_sub(1).map(|i| stream[i].text) else { continue };
            if !matches!(token.text, "note_skip" | "note_skip_detail" | "taint_note" | "taint_stand_in" | "stand_note" | "push_stand_note")
                || receiver != "." || !stream.get(i + 1).is_some_and(|t| t.text == "(")
            {
                continue;
            }
            let stop = until(&stream, i + 2, &[",", ")"]);
            let arg = &stream[i + 2..stop];
            let name_or_family = label(arg, &constants, 8).map_or_else(|| arg.iter().map(|t| t.text).collect(), str::to_owned);
            sites.push(Producer { file: file.clone(), line: token.line, kind: token.text.to_owned(), name_or_family });
        }
    }
    sites
}

#[test]
fn reader_and_taint_producers_use_the_audited_event_routes() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let sites = scan(&src);
    let native = "gpu/native_frame/";
    // The method receiving each family carries the original name or complete formatted label. Dynamic families
    // include the saved-data labels, taint roots, and the image fallback name set; the call site supplies these.
    let audit = |site: &Producer| match (site.file.strip_prefix(native).unwrap_or(&site.file), site.kind.as_str()) {
        ("reader.rs" | "effects.rs" | "effects_dma.rs" | "gamestamp.rs", "note_skip" | "note_skip_detail") => true,
        ("draw.rs" | "compute.rs" | "issue/seam.rs", "taint_note" | "taint_stand_in") => true,
        ("images/tsharp.rs" | "images/standin.rs", "stand_note" | "push_stand_note") => true,
        _ => false,
    };
    assert!(sites.len() > 90, "source scan found only {} producers", sites.len());
    let unrouted: Vec<_> = sites.iter().filter(|p| !audit(p)).collect();
    assert!(unrouted.is_empty(), "new reader or taint route: {unrouted:#?}");

    // These accepted labels are legacy reader counts and must not become strict failures in AllWhy.
    use crate::gpu::native_frame::{effects, name as cp, NO_DETAIL};
    let counted = [cp::BRANCH_MODE_CHAIN, cp::DMA_DATA_INDIRECT_FROM_BASE5, cp::WAIT_OP_COND_AS_WAIT,
        cp::WAIT_OP_WRITE_REG_AS_WRITE_WAIT, effects::DMA_DATA_SAS_IGNORED_WITH_SRC_SEL_L2];
    let at = At { queue: 1, submit: 1, packet: 0x1000, seq: 1 };
    let mut frame = Frame::new(0);
    for name in counted {
        frame.reader_finding(Some((at, 0, true)), name, NO_DETAIL);
    }
    assert!(frame.rows.is_empty(), "a supported field turned into a strict failure");
    frame.reader_finding(Some((at, 0, true)), cp::REG_INDEX_UNMODELLED, 0x10001);
    frame.reader_finding(Some((at, 0, true)), cp::REG_INDEX_UNMODELLED, 0x200ff);
    assert_eq!(frame.rows[0].evidence.strict[cp::REG_INDEX_UNMODELLED].details,
        BTreeSet::from(["0x10001".into(), "0x200ff".into()]));
}

#[test]
fn each_fixed_ring_code_reaches_the_original_command_or_the_frame_event() {
    use crate::gpu::native_frame::{lodfeed, ring};
    use rdna::translate::ring::{ENTRY_BYTES, HEADER_BYTES};
    let at = At { queue: 0x50, submit: 3, packet: 0x2000, seq: 9 };
    let mut frame = Frame::new(0);
    frame.finish(at, crate::hle::libs::agc_cmd::op::DISPATCH_DIRECT, Verdict::Done, None, false, false);
    let mut found = BTreeSet::new();
    for (code, name) in (1..=255).filter_map(|code| ring::code_name(code).map(|name| (code, name))) {
        let mut bytes = vec![0; (HEADER_BYTES + ENTRY_BYTES) as usize];
        for (offset, value) in [(0, 1), (4, 1), (HEADER_BYTES as usize, at.seq as u32),
            (HEADER_BYTES as usize + 4, code), (HEADER_BYTES as usize + 16, at.queue)]
        {
            bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
        }
        let holes = ring::holes_from_bytes(&bytes);
        assert_eq!(holes.len(), 1, "ring code {code}");
        let h = &holes[0];
        frame.fenced(h, None);
        if name == lodfeed::name::DEVICE_TAINT {
            assert!(frame.events.contains(name));
        } else {
            let full = if code == ring::CODE_IMAGE_TABLE_ENTRY { "image_table_entry:unnoted" } else { name };
            assert_eq!(h.name, full);
            assert!(frame.rows[0].evidence.contains(full));
        }
        found.insert(name);
    }
    assert!(found.len() >= 20, "fixed ring families missing: {found:?}");
    assert_eq!(frame.rows[0].at.packet, at.packet);
    assert!(frame.rows[0].first.is_none());
}

#[test]
fn finds_a_new_directory_and_ignores_test_and_comment_decoys() {
    let nonce = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!("allwhy-audit-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let dir = root.join("new_area/deeper");
    std::fs::create_dir_all(&dir).unwrap();
    let source = dir.join("rules.rs");
    std::fs::write(&source, r###"
        const NAMES: [&str; 1] = ["one_reason"];
        const TABLE: [&str; 1] = NAMES;
        fn real() {
            reader.note_skip(TABLE[0]);
            cx.unrun.taint_note(&format!("stand_in:{form}"), 0, &[]);
            // reader.note_skip("decoy");
            let _ = r##"reader.note_skip("decoy");"##;
        }
        #[cfg(test)] mod tests { fn decoy() { reader.note_skip("decoy"); } }
    "###).unwrap();
    let sites = scan(&root);
    std::fs::remove_file(source).unwrap();
    std::fs::remove_dir(dir).unwrap();
    std::fs::remove_dir(root.join("new_area")).unwrap();
    std::fs::remove_dir(root).unwrap();
    assert_eq!(sites.len(), 2, "{sites:?}");
    assert_eq!(sites[0].file, "new_area/deeper/rules.rs");
    assert_eq!(sites[0].name_or_family, "\"one_reason\"");
    assert_eq!(sites[1].name_or_family, "&format!(\"stand_in:{form}\")");
}
