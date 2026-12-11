//! Test-only inventory of native refusal channels, discovered from the producers.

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
    function: String,
    line: usize,
    route: &'static str,
    expression: String,
}

impl Producer {
    fn key(&self) -> String {
        format!("{}\t{}\t{}\t{}", self.file, self.function, self.route, self.expression)
    }
}

// The names of the receiving operations are independent of any AllWhy visitor.
fn channel(tokens: &[Token<'_>], i: usize) -> Option<&'static str> {
    let prev = |n| i.checked_sub(n).map(|p| tokens[p].text);
    let method = prev(1) == Some(".");
    let namespace = |name| prev(1) == Some("::") && prev(2) == Some(name);
    match tokens[i].text {
        "note_skip" | "note_skip_detail" if method => Some("reader"),
        "taint_note" | "taint_stand_in" | "stand_note" | "push_stand_note" if method => Some("taint"),
        "hole" if method => Some("hole"),
        "new" if namespace("Hole") => Some("hole"),
        "raise" | "device_ranged" if method => Some("write"),
        "own" | "with" | "unknown" if namespace("Reason") => Some("survey"),
        "Err" | "failed" | "refused" | "ok_or" | "ok_or_else" => Some("return"),
        "of" if namespace("Skip") => Some("return"),
        "new" | "at" | "named" if namespace("Why") => Some("return"),
        _ => None,
    }
}

fn discover(file: &str, source: &str) -> Vec<Producer> {
    let stream = production(source);
    let mut sites = Vec::new();
    let mut functions = Vec::new();
    let mut beginnings = BTreeMap::new();
    for (i, token) in stream.iter().enumerate() {
        while functions.last().is_some_and(|&(end, _)| i >= end) {
            functions.pop();
        }
        if let Some(name) = beginnings.remove(&i) {
            functions.push((until(&stream, i + 1, &["}"]), name));
        }
        if token.text == "fn" && stream.get(i + 2).is_some_and(|t| matches!(t.text, "<" | "(")) {
            let body = until(&stream, i + 2, &["{", ";"]);
            if stream.get(body).is_some_and(|t| t.text == "{") {
                beginnings.insert(body, stream[i + 1].text);
            }
        }
        let scope = functions.last().map_or("<module>", |&(_, name)| name);
        let argument = |start, delim: &[&str]| {
            stream[start..until(&stream, start, delim)].iter().map(|t| t.text).collect::<String>()
        };
        let route_and_expression = if token.text == "const" && stream.get(i + 2).is_some_and(|t| t.text == ":") {
            let eq = until(&stream, i + 3, &["=", ";", "{"]);
            if stream.get(eq).is_some_and(|t| t.text == "=") {
                let signature = argument(i + 3, &["="]);
                let symbol = stream[i + 1].text;
                if signature.contains("&str") || (file.starts_with("rdna/") && symbol.starts_with("CODE_")) {
                    Some(("name", format!("{symbol}={}", argument(eq + 1, &[";"]))))
                } else {
                    None
                }
            } else {
                None
            }
        } else if stream.get(i + 1).is_some_and(|t| t.text == "(") {
            let end = until(&stream, i + 2, &[")"]);
            let pattern = token.text == "Err" && stream.get(end + 1)
                .is_some_and(|t| matches!(t.text, "if" | "="));
            let optional_name = token.text == "Some" && stream.get(i + 2)
                .is_some_and(|t| t.text.starts_with('"') || matches!(t.text, "refusal" | "name" | "hole"));
            let route = if pattern { None } else if optional_name { Some("optional") } else { channel(&stream, i) };
            route.map(|route| (route, format!("{}({})", token.text, argument(i + 2, &[")"]))))
        } else if token.text == "?" {
            let prefix = stream[i.saturating_sub(10)..i].iter().map(|t| t.text).collect::<String>();
            Some(("propagation", format!("{prefix}?")))
        } else if token.text == "Hole" && stream.get(i + 1).is_some_and(|t| t.text == "{")
            && stream.get(i + 2).is_some_and(|t| t.text == "name")
        {
            Some(("hole", format!("Hole{{{}}}", argument(i + 2, &["}"]))))
        } else {
            None
        };
        if let Some((route, expression)) = route_and_expression {
            let expression = expression.replace('\t', "\t").replace('\r', "\r").replace('\n', "\n");
            sites.push(Producer { file: file.into(), function: scope.into(), line: token.line, route, expression });
        }
    }
    sites
}

fn scan() -> Vec<Producer> {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut sources = BTreeMap::new();
    let gpu = src.join("gpu");
    rust_sources(&gpu, &gpu.join("native_frame"), &mut sources);
    rust_sources(&gpu, &gpu.join("direct/store"), &mut sources);
    let rdna = src.join("../../rdna/src");
    for file in ["kernels.rs", "translate/mod.rs", "translate/mem.rs", "translate/lodfeed.rs"] {
        sources.insert(format!("rdna/{file}"), std::fs::read_to_string(rdna.join(file)).unwrap());
    }
    sources.into_iter().flat_map(|(file, source)| discover(&file, &source)).collect()
}

fn inventory(sites: &[Producer], expected: &str) -> Vec<String> {
    let mut actual: BTreeMap<String, Vec<&Producer>> = BTreeMap::new();
    for site in sites {
        actual.entry(site.key()).or_default().push(site);
    }
    let mut errors = Vec::new();
    let mut keys = BTreeSet::new();
    for row in expected.lines().filter(|line| !line.starts_with('#') && !line.is_empty()) {
        let Some((expected_count, key)) = row.split_once('\t') else {
            errors.push(format!("invalid inventory row {row}"));
            continue;
        };
        if !keys.insert(key) {
            errors.push(format!("multiply classified {key}"));
        }
        match actual.remove(key) {
            None => errors.push(format!("stale classification {key}")),
            Some(sites) if expected_count.parse() != Ok(sites.len()) => {
                errors.push(format!("changed sites {key}: {sites:?}"));
            }
            _ => {}
        }
    }
    for sites in actual.into_values() {
        for site in sites {
            errors.push(format!("unclassified {}:{} {} {}", site.file, site.line, site.function, site.expression));
        }
    }
    errors
}

#[test]
fn native_refusal_producer_changes_require_review() {
    let errors = inventory(&scan(), include_str!("producers.tsv"));
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

#[test]
fn reader_counts_and_named_details_are_distinct() {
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
fn audit_finds_new_and_stale_sites_while_ignoring_comments_and_tests() {
    let file = "native_frame/reader.rs";
    let baseline = discover(file, r#"
        const TABLE: &[&str] = &["one_reason"];
        fn real() { reader.note_skip(TABLE[0]); }
    "#);
    let expected = baseline.iter().map(|site| format!("1\t{}\n", site.key())).collect::<String>();
    let amended = discover(file, r###"
        const NAMES: &[&str] = &["one_reason", "second_reason"];
        const TABLE: &[&str] = NAMES;
        fn real() {
            reader.note_skip(TABLE[0]);
            // reader.note_skip("decoy");
            let _ = r##"reader.note_skip("decoy");"##;
        }
        fn second() {
            cx.unrun.taint_note(&format!("stand_in:{form}"), 0, &[]);
            return Err("unseen");
        }
        #[cfg(test)] mod tests { fn decoy() { reader.note_skip("decoy"); } }
    "###);
    let errors = inventory(&amended, &expected);
    assert_eq!(errors.len(), 5, "{errors:?}");
    assert!(errors.iter().any(|e| e.contains("stale classification")));
    assert!(errors.iter().any(|e| e.contains("unseen")));
    assert!(errors.iter().any(|e| e.contains("stand_in:{form}")));
    assert!(errors.iter().any(|e| e.contains("TABLE=NAMES")));
    assert!(errors.iter().all(|e| !e.contains("decoy")));
    let duplicate = inventory(&baseline, &expected.repeat(2));
    assert!(duplicate.iter().any(|e| e.contains("multiply classified")));
}
