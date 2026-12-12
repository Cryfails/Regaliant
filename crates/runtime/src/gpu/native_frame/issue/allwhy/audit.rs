//! Test-only checks on the boundaries that deliver native command outcomes to replay.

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

/// A finalized outcome's route through the recorder. Forwarded Err and ?
/// carry the owning decision's route.
#[derive(Clone, Copy)]
enum Route {
    Continue(&'static str),
    Blocked(&'static str),
    Outside(&'static str),
}

impl Route {
    fn reason(self) -> &'static str {
        match self {
            Self::Continue(next) | Self::Blocked(next) | Self::Outside(next) => next,
        }
    }
}

struct Boundary {
    file: &'static str,
    owner: &'static str,
    predicate: &'static str,
    route: Route,
    witness: fn(),
}

const BOUNDARIES: &[Boundary] = &[
    Boundary {
        file: "issue/sched.rs", owner: "hole", predicate: "self.0.push(h)",
        route: Route::Continue("the consumer owns its suffix and decides whether independent work can continue"),
        witness: finalized_holes_belong_to_the_consumer,
    },
    Boundary {
        file: "issue/sched.rs", owner: "holes_after_fence", predicate: "self.holes.0.extend(found)",
        route: Route::Continue("each successfully fenced entry has its own queue and sequence"),
        witness: each_fixed_ring_code_reaches_the_original_command_or_the_frame_event,
    },
    Boundary {
        file: "issue/sched.rs", owner: "holes_after_fence", predicate: "self.holes.0.extend(checked)",
        route: Route::Continue("strict USE validation goes on to the next entry"),
        witness: each_fixed_ring_code_reaches_the_original_command_or_the_frame_event,
    },
    Boundary {
        file: "issue/sched.rs", owner: "copy", predicate: "w.arena.check_cp_target(target)",
        route: Route::Continue("the destination placement proof does not need the source"),
        witness: cpu_failures_keep_packet_identity_and_blocked_children,
    },
    Boundary {
        // 07a61ce12 (sealed CP placement) moved the placement call out of `cp_op` into `cp_op_evaluated`, which `cp_op` calls on both
        // its sealed and its plain trace; the destination placement is still the first step and still returns before the recording.
        file: "issue/sched.rs", owner: "cp_op_evaluated", predicate: "arena.cp_target_evaluated(range,destination,trace)",
        route: Route::Blocked("the recording needs a placed destination"),
        witness: cpu_failures_keep_packet_identity_and_blocked_children,
    },
    Boundary {
        file: "issue/taint.rs", owner: "note", predicate: "self.cur.push(TaintReason{",
        route: Route::Continue("each reached taint and its roots contribute to the command"),
        witness: tc_taint_retains_roots,
    },
    Boundary {
        file: "issue/taint.rs", owner: "finish", predicate: "self.cmds.insert(cmd,reasons)",
        route: Route::Continue("the completed verdict can still have post-fence evidence"),
        witness: tc_taint_retains_roots,
    },
    Boundary {
        file: "issue/allwhy.rs", owner: "reader_finding", predicate: "cp::BRANCH_MODE_CHAIN|cp::DMA_DATA_INDIRECT_FROM_BASE5",
        route: Route::Outside("accepted encodings belong to legacy reader counters"),
        witness: reader_counts_and_named_details_are_distinct,
    },
    Boundary {
        file: "issue/sched.rs", owner: "holes_after_fence", predicate: "self.images.finish_image_findings(D::collecting(&mutself.allwhy))",
        route: Route::Continue("each image finding belongs to its explicit command or to the frame event list"),
        witness: late_image_findings_keep_command_scope,
    },
];

struct Function<'a> {
    name: &'a str,
    body: &'a [Token<'a>],
}

fn functions<'a>(stream: &'a [Token<'a>]) -> Vec<Function<'a>> {
    let mut found = Vec::new();
    for (i, token) in stream.iter().enumerate() {
        if token.text != "fn" || !stream.get(i + 2).is_some_and(|t| matches!(t.text, "<" | "(")) {
            continue;
        }
        let body = until(stream, i + 2, &["{", ";"]);
        if stream.get(body).is_some_and(|t| t.text == "{") {
            let end = until(stream, body + 1, &["}"]);
            found.push(Function { name: stream[i + 1].text, body: &stream[body + 1..end] });
        }
    }
    found
}

fn check_boundaries(sources: &BTreeMap<String, String>, boundaries: &[Boundary]) -> Vec<String> {
    let mut found = BTreeSet::new();
    let mut unique = BTreeSet::new();
    let mut errors = Vec::new();
    for (i, route) in boundaries.iter().enumerate() {
        if !unique.insert((route.file, route.owner, route.predicate)) {
            errors.push(format!("duplicate route: {}::{}", route.file, route.owner));
        }
        if route.route.reason().trim().is_empty() {
            errors.push(format!("missing dependency or destination: {}::{}", route.file, route.owner));
        }
        if route.predicate.trim().is_empty() {
            errors.push(format!("missing predicate for route {i}"));
        }
    }
    for (file, source) in sources {
        let stream = production(source);
        for f in functions(&stream) {
            let body = f.body.iter().map(|token| token.text).collect::<String>();
            let routes = boundaries.iter().enumerate().filter(|(_, r)| r.file == file && r.owner == f.name);
            for (index, route) in routes {
                if body.contains(route.predicate) && !found.insert(index) {
                    errors.push(format!("ambiguous owner: {file}::{}", f.name));
                }
            }
            // HoleBook's legacy representation and Taint's write sites are reachable
            // independently of which diagnostic policies the setup selected.
            for (i, token) in f.body.iter().enumerate() {
                if !matches!(token.text, "push" | "extend" | "insert" | "append" | "clear" | "get_mut" | "entry") {
                    continue;
                }
                let prior = &f.body[i.saturating_sub(7)..i];
                let prefix = prior.iter().map(|t| t.text).collect::<String>();
                let direct_hole = prefix.ends_with("holes.0.");
                let direct_taint = [".taint.cur.", ".taint.cmds.", ".taint.origin.", ".taint.images."]
                    .into_iter().any(|end| prefix.ends_with(end));
                if direct_hole || direct_taint {
                    let registered = boundaries.iter().any(|r| {
                        r.file == file && r.owner == f.name && r.predicate.contains(token.text)
                            && f.body[i..].iter().take(6).map(|t| t.text).collect::<String>()
                                .starts_with(r.predicate.rsplit('.').next().unwrap_or(""))
                    });
                    if !registered {
                        errors.push(format!("{file}:{} unclassified outcome mutation in {}", token.line, f.name));
                    }
                }
            }
        }
    }
    for (i, route) in boundaries.iter().enumerate() {
        if !found.contains(&i) {
            errors.push(format!("stale route: {}::{} {}", route.file, route.owner, route.predicate));
        }
    }
    errors
}

#[test]
fn finalized_outcome_boundaries_are_classified() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu/native_frame");
    let mut sources = BTreeMap::new();
    rust_sources(&root, &root, &mut sources);
    let errors = check_boundaries(&sources, BOUNDARIES);
    assert!(errors.is_empty(), "{}", errors.join("\\n"));
    for route in BOUNDARIES {
        (route.witness)();
    }
}

/// Image target guard arguments name the register fields, or the owning plane
/// rule for a table of pairs. Scope here is the guards shared with strict target decode.
const TARGET_GUARDS: &[(&str, &str, &str)] = &[
    ("images/target_spec.rs", "color_target_view_checked", "\"CB_COLOR_VIEW.MIP_LEVEL\""),
    ("images/target_spec.rs", "color_target_view_checked", "\"CB_COLOR_ATTRIB2.MAX_MIP\""),
    ("images/target_spec.rs", "color_target_view_checked", "\"CB_COLOR_ATTRIB3.RESOURCE_TYPE\""),
    ("images/target_spec.rs", "color_target_view_checked", "\"CB_COLOR_ATTRIB3.COLOR_SW_MODE\""),
    ("images/target_spec.rs", "color_target_view_checked", "\"CB_COLOR_VIEW.SLICE_MAX precedes SLICE_START\""),
    ("images/target_spec.rs", "depth_target_view_checked", "\"DB_DEPTH_VIEW.MIPID\""),
    ("images/target_spec.rs", "depth_target_view_checked", "\"DB_Z_INFO.MAXMIP\""),
    ("images/target_spec.rs", "depth_target_view_checked", "\"DB_DEPTH_VIEW.SLICE_MAX precedes SLICE_START\""),
    ("images/target_spec.rs", "format", "\"format selection\""),
    ("images/target_spec.rs", "shape", "\"color target form\""),
    // `require_field` forwards its `field` argument to `require` unchanged (c1c77a0b5): the one forwarding call is classified here, and
    // every caller of `require_field` is its own entry above or below, by the field it names.
    ("images/target_spec.rs", "require_field", "field"),
    ("images/target_spec.rs", "color_target_spec_checked", "\"CB_COLOR_INFO.ENDIAN\""),
    ("images/target_spec.rs", "color_target_spec_checked", "\"CB_COLOR_ATTRIB.NUM_SAMPLES differs from NUM_FRAGMENTS\""),
    ("images/colorproof.rs", "observe_bases", "\"color base and swizzle block\""),
    ("images/colorproof.rs", "observe_bases", "\"DCC base\""),
    ("images/colorproof.rs", "observe_bases", "\"CMASK base\""),
    ("images/colorproof.rs", "observe_bases", "\"FMASK base\""),
    ("images/colorproof.rs", "observe_overlaps", "\"overlapping color target planes\""),
    ("images/depthproof.rs", "observe_bases", "field"),
    ("images/depthproof.rs", "observe_overlaps", "field"),
];

fn check_target_guards(sources: &BTreeMap<String, String>, guards: &[(&str, &str, &str)]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut errors = Vec::new();
    for (file, source) in sources.iter().filter(|(file, _)| file.starts_with("images/")) {
        for f in functions(&production(source)) {
            for (i, tokens) in f.body.windows(4).enumerate() {
                // `require_field` (c1c77a0b5, sealed draw admissions) is the same guard with its operand typed: the call site names
                // the register field as its last argument, as `require` does.
                if !matches!(tokens[0].text, "checks" | "self")
                    || tokens[1].text != "."
                    || !matches!(tokens[2].text, "require" | "require_field")
                    || tokens[3].text != "("
                { continue; }
                let end = until(f.body, i + 4, &[")"]);
                let field = f.body.get(end.saturating_sub(1)).map_or("", |t| t.text);
                let key = (file.as_str(), f.name, field);
                let Some(rule) = guards.iter().position(|rule| *rule == key) else {
                    errors.push(format!("{file}:{} unclassified target guard {} {field}", tokens[0].line, f.name));
                    continue;
                };
                if !seen.insert(rule) {
                    errors.push(format!("{file}:{} duplicate target guard {} {field}", tokens[0].line, f.name));
                }
            }
        }
    }
    for (index, rule) in guards.iter().enumerate() {
        if !seen.contains(&index) { errors.push(format!("stale target guard {rule:?}")); }
    }
    errors
}

#[test]
fn target_guard_inventory_rejects_new_and_repeated_predicates() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu/native_frame");
    let mut sources = BTreeMap::new();
    rust_sources(&root, &root.join("images"), &mut sources);
    let errors = check_target_guards(&sources, TARGET_GUARDS);
    assert!(errors.is_empty(), "{}", errors.join("\n"));

    let file = "images/fixture.rs";
    let mut fixture = BTreeMap::from([(file.into(), r#"
        fn target() {
            checks.require(first, refusal, "known")?;
            checks.require(second, refusal, "known")?;
            checks.require(third, other, "another input")?;
            helper()?;
        }
        #[cfg(test)] mod decoy { fn target() { checks.require(foo, refusal, "test only"); } }
    "#.into())]);
    let guards = [(file, "target", "\"known\"")];
    let errors = check_target_guards(&fixture, &guards);
    assert_eq!(errors.len(), 2, "{errors:?}");
    assert!(errors.iter().any(|e| e.contains("duplicate target guard")));
    assert!(errors.iter().any(|e| e.contains("unclassified target guard")));
    fixture.clear();
    assert!(check_target_guards(&fixture, &guards)[0].contains("stale target guard"));

    // The typed form `require_field(operand, name, field)` is a guard too: its last argument is the field (also behind a nested call in
    // the operand), a classified one passes and a new one is unclassified.
    let typed = BTreeMap::from([(file.into(), r#"
        fn target() {
            checks.require_field(Operand::Mip(view), refusal, "typed known")?;
            checks.require_field(Operand::Order(first, last), refusal, "typed new")?;
        }
    "#.into())]);
    let guards = [(file, "target", "\"typed known\"")];
    let errors = check_target_guards(&typed, &guards);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(errors[0].contains("unclassified target guard target \"typed new\""), "{errors:?}");
}

fn late_image_findings_keep_command_scope() {
    use crate::hle::libs::agc_cmd::op::{DISPATCH_DIRECT, DRAW_INDEX_AUTO};
    let draw = At { queue: 0, submit: 1, packet: 0x2000, seq: 7 };
    let dispatch = At { queue: 1, submit: 2, packet: 0x3000, seq: 7 };
    let mut frame = Frame::new(9);
    frame.finish(draw, DRAW_INDEX_AUTO, Verdict::Done, None, false, false);
    frame.finish(dispatch, DISPATCH_DIRECT, Verdict::Done, None, false, false);
    let finding = ImageFinding { owner: Some(ImageOrigin { frame: 9, at: draw }), occurrence: 4,
        stage: ImageStage::DepthRestoreClear, region: None, result: ImageResult::Failed("late_depth_fixture") };
    frame.image_finding(finding.clone());
    frame.image_finding(ImageFinding { owner: None, result: ImageResult::Failed("no_image_owner_fixture"), ..finding });
    let holes = [Hole::new("map_without_packet", 0x4000), Hole::new("dispatch_actual", 0x5000)];
    frame.start(dispatch, DISPATCH_DIRECT).actual_image_command_holes(CommandHoles { at: dispatch, start: 7, holes: &holes }, &BTreeSet::from([7]));
    assert!(frame.start(draw, DRAW_INDEX_AUTO).contains("late_depth_fixture"));
    assert!(!frame.start(dispatch, DISPATCH_DIRECT).contains("late_depth_fixture"));
    assert!(!frame.start(dispatch, DISPATCH_DIRECT).contains("no_image_owner_fixture"));
    assert!(!frame.start(dispatch, DISPATCH_DIRECT).contains("map_without_packet"));
    assert!(frame.start(dispatch, DISPATCH_DIRECT).contains("dispatch_actual"));
    assert!(frame.report(&mut Totals::default()).contains("no_image_owner_fixture"));
}

#[test]
fn finalized_holes_belong_to_the_consumer() {
    let at = At { queue: 2, submit: 3, packet: 0x2000, seq: 5 };
    let hole = Hole::new("deferred_layout", 0x4000);
    let mut frame = Frame::new(0);
    frame.own_command_holes(0, std::slice::from_ref(&hole));
    frame.start(at, 0).actual_holes(at, std::slice::from_ref(&hole));
    frame.include_actual_holes(&[hole]);
    assert!(frame.rows[0].evidence.contains("deferred_layout"));
    assert!(frame.events.is_empty());
}

#[test]
fn cpu_failures_keep_packet_identity_and_blocked_children() {
    let at = At { queue: 2, submit: 3, packet: 0x2000, seq: 5 };
    let other = At { queue: 1, packet: 0x6000, ..at };
    let span = GuestRange { base: 0x4000, len: 4 };
    let mut frame = Frame::new(0);
    frame.cp_failure(at, 1, "arena_gap", span, "source", Some("copy:source"), Some(0));
    frame.cp_failure(at, 1, "arena_gap", GuestRange { base: 0x8000, ..span }, "destination", Some("copy:destination"), None);
    frame.cp_failure(other, 1, "unaligned", span, "fill", None, Some(1));
    frame.include_actual_holes(&[Hole::new("arena_gap", span.base), Hole::new("unaligned", span.base)]);
    assert_eq!(frame.rows[0].at, at);
    assert_eq!(frame.rows[1].at, other);
    assert_eq!(frame.rows[0].evidence.strict["arena_gap"].details.len(), 2);
    assert!(frame.rows[0].evidence.unknown.contains("copy:source"));
    assert!(frame.rows[0].evidence.unknown.contains("copy:destination"));
    assert!(frame.events.is_empty());
}

#[test]
fn tc_taint_retains_roots() {
    let mut taint = super::super::taint::Taint::default();
    taint.note("missing_source", 0x1000, &[8]);
    taint.note("missing_other", 0x2000, &[17]);
    assert!(taint.finish(20));
    assert_eq!(taint.origin[&20], BTreeSet::from([8, 17]));
    assert_eq!(taint.cmds[&20].len(), 2);
    assert!(!taint.finish(21));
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
fn audit_rejects_unclassified_writes_and_stale_routes() {
    let mut sources = BTreeMap::from([("new.rs".to_owned(), r#"
        fn real() {
            let reason = "dynamic";
            world.holes.0.push(Hole::new(reason, addr));
            world.unrun.taint.cmds.insert(cmd, reasons);
        }
        fn harmless() -> Result<(), E> {
            // world.holes.0.push(Hole::new("comment", addr));
            other()?;
            Ok(())
        }
        #[cfg(test)] mod tests { fn decoy() { world.holes.0.push(hole); } }
    "#.to_owned())]);
    let errors = check_boundaries(&sources, &[]);
    assert_eq!(errors.len(), 2, "{errors:?}");
    assert!(errors.iter().all(|e| e.contains("unclassified outcome mutation in real")));
    sources.clear();
    let errors = check_boundaries(&sources, BOUNDARIES);
    assert_eq!(errors.len(), BOUNDARIES.len());
    assert!(errors.iter().all(|e| e.contains("stale route")));
}

/// Crosswalk for the newly shared pure predicates. Discovery starts with their
/// owners and follows unambiguous local calls, including into a new file.
/// This extends the audit for these leaves. The report keeps the wider
/// inventory open until the other routes have independently checked contracts.
struct WhatIfRoute<'a> {
    file: &'a str,
    owner: &'a str,
    body: &'a str,
    disposition: WhatIfDisposition,
}

#[derive(Clone, Copy)]
enum WhatIfDisposition {
    Rule { witness: fn() -> (bool, bool) },
    Forward,
    Census,
}

fn inspect_what_if_routes(sources: &BTreeMap<String, String>, roots: &[&str], routes: &[WhatIfRoute<'_>]) -> Vec<String> {
    let streams = sources.iter().map(|(path, text)| (path.as_str(), production(text))).collect::<Vec<_>>();
    let mut owners = BTreeMap::<&str, Vec<(&str, Function<'_>)>>::new();
    for (path, stream) in &streams {
        for function in functions(stream) {
            owners.entry(function.name).or_default().push((path, function));
        }
    }
    let mut seen = BTreeSet::new();
    let mut visited = BTreeSet::new();
    let mut todo = roots.to_vec();
    let mut errors = Vec::new();
    while let Some(owner) = todo.pop() {
        if !visited.insert(owner) {
            continue;
        }
        let Some(entries) = owners.get(owner) else {
            errors.push(format!("missing owner {owner}"));
            continue;
        };
        let [entry] = entries.as_slice() else {
            errors.push(format!("ambiguous owner {owner}"));
            continue;
        };
        let (file, function) = entry;
        let matches = routes.iter().enumerate().filter(|(_, r)| r.file == *file && r.owner == owner).collect::<Vec<_>>();
        let [(index, route)] = matches.as_slice() else {
            errors.push(format!("{file}::{owner} needs exactly one contract"));
            continue;
        };
        seen.insert(*index);
        if !function.body.iter().map(|t| t.text).eq(tokens(route.body).iter().map(|t| t.text)) {
            errors.push(format!("{file}::{owner} changed decisions or delivery"));
        }
        let calls = function.body.windows(2).enumerate().filter_map(|(i, p)| {
            let unqualified = i == 0 || !matches!(function.body[i - 1].text, "." | "::");
            let call = p[1].text == "("
                || (p[1].text == "::" && function.body.get(i + 2).is_some_and(|token| token.text == "<"));
            (unqualified && call && p[0].text != owner && owners.contains_key(p[0].text))
                .then_some(p[0].text)
        }).collect::<Vec<_>>();
        match route.disposition {
            WhatIfDisposition::Rule { witness } if witness() == (true, true) => {}
            WhatIfDisposition::Census => {}
            WhatIfDisposition::Rule { .. } => errors.push(format!("{file}::{owner} lacks a pass or refusal witness")),
            WhatIfDisposition::Forward if calls.len() == 1 => {}
            WhatIfDisposition::Forward => errors.push(format!("{file}::{owner} lacks a unique forward destination")),
        }
        todo.extend(calls);
    }
    for (index, route) in routes.iter().enumerate() {
        if !seen.contains(&index) {
            errors.push(format!("unused contract {}::{}", route.file, route.owner));
        }
    }
    errors
}

#[test]
fn what_if_shared_leaf_routes_keep_their_reviewed_predicates() {
    use super::super::barrier::{cp_copy_length, cp_dword_aligned};
    use crate::gpu::native_frame::{compute::{dispatch_base_fits, dispatch_start_aligned}, pm4_min::payload_fits};
    use crate::hle::libs::agc_cmd::op;
    let packet_extent = || (payload_fits(op::SET_BASE, 3), !payload_fits(op::SET_BASE, 2));
    let leaves = [
        WhatIfRoute { file: "issue/barrier.rs", owner: "cp_copy_length", body: "src == dst && src != 0",
            disposition: WhatIfDisposition::Rule { witness: || (cp_copy_length(4, 4), !cp_copy_length(0, 0) && !cp_copy_length(4, 8)) } },
        WhatIfRoute { file: "issue/barrier.rs", owner: "cp_dword_aligned", body: "byte_offset_or_len % 4 == 0",
            disposition: WhatIfDisposition::Rule { witness: || (cp_dword_aligned(16), (17..=19).all(|offset| !cp_dword_aligned(offset))) } },
        WhatIfRoute { file: "compute.rs", owner: "dispatch_base_fits", body: "base < max && count <= max - base",
            disposition: WhatIfDisposition::Rule { witness: || (dispatch_base_fits(1, 5, 6), !dispatch_base_fits(1, 6, 6) && !dispatch_base_fits(6, 0, 6)) } },
        WhatIfRoute { file: "compute.rs", owner: "dispatch_start_aligned", body: "start % local == 0",
            disposition: WhatIfDisposition::Rule { witness: || (dispatch_start_aligned(14, 7), !dispatch_start_aligned(15, 7)) } },
        WhatIfRoute { file: "pm4_min.rs", owner: "payload_fits",
            body: "payload_fits_with::<rdna::seal::Off>(&mut rdna::seal::Evaluation::off(), opcode, words)",
            disposition: WhatIfDisposition::Forward },
        WhatIfRoute { file: "pm4_min.rs", owner: "payload_fits_with",
            body: r#"if words >= u64::from(PAYLOAD_MIN[opcode as usize & 255]) {
                rdna::decide!(P, evaluation, "translation.reader.packet.packet_size.yes", true)
            } else {
                rdna::decide!(P, evaluation, "translation.reader.packet.packet_size.no", false)
            }"#,
            disposition: WhatIfDisposition::Rule { witness: packet_extent } },
    ];
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/gpu/native_frame");
    let mut sources = BTreeMap::new();
    rust_sources(&root, &root, &mut sources);
    let errors = inspect_what_if_routes(&sources, &leaves.iter().map(|r| r.owner).collect::<Vec<_>>(), &leaves);
    assert!(errors.is_empty(), "{errors:#?}");
}

#[test]
fn what_if_audit_rejects_hidden_checks_and_unwitnessed_routes() {
    const LEAF: &str = r#"if !guard() { return Err("bad_guard"); } finish()?; census(); Ok(())"#;
    let fixture = |body: &str| BTreeMap::from([
        ("reader.rs".to_owned(), format!("fn entry() {{ leaf() }} fn leaf() {{ {body} }}")),
        ("finish.rs".to_owned(), "fn finish() { closed() } fn closed() { if !complete { return Err(\"deferred_failure\"); } Ok(()) }".to_owned()),
        ("census.rs".to_owned(), "fn census() { add(1); }".to_owned()),
    ]);
    let pass = WhatIfDisposition::Rule { witness: || (true, true) };
    let routes = [
        WhatIfRoute { file: "reader.rs", owner: "entry", body: "leaf()", disposition: WhatIfDisposition::Forward },
        WhatIfRoute { file: "reader.rs", owner: "leaf", body: LEAF, disposition: pass },
        WhatIfRoute { file: "finish.rs", owner: "finish", body: "closed()", disposition: WhatIfDisposition::Forward },
        WhatIfRoute { file: "finish.rs", owner: "closed", body: r#"if !complete { return Err("deferred_failure"); } Ok(())"#, disposition: pass },
        WhatIfRoute { file: "census.rs", owner: "census", body: "add(1);", disposition: WhatIfDisposition::Census },
    ];
    let inspect = |sources: &BTreeMap<String, String>| inspect_what_if_routes(sources, &["entry"], &routes);
    assert!(inspect(&fixture(LEAF)).is_empty());
    for body in [
        format!("if early {{ return Ok(()); }} {LEAF}"),
        format!("if !guard() {{ return Err(\"bad_guard\"); }} {LEAF}"),
        LEAF.replace("guard()", "guard() && hidden_sibling()"),
        LEAF.replace(r#"return Err("bad_guard");"#, "let dynamic = source(); let mut alias = &mut taints; alias.insert(dynamic); return Err(dynamic);"),
        LEAF.replace("finish()?;", "finish()?; if late_error { return Err(\"late\"); }"),
    ] {
        assert!(!inspect(&fixture(&body)).is_empty(), "{body}");
    }
    let mut new_module = fixture(LEAF);
    new_module.insert("extra.rs".to_owned(), "fn guard() { false }".to_owned());
    assert!(inspect(&new_module).iter().any(|message| message.contains("extra.rs::guard")), "{:?}", inspect(&new_module));
    new_module.insert("extra2.rs".to_owned(), "fn guard() { true }".to_owned());
    assert!(inspect(&new_module).iter().any(|message| message.contains("ambiguous owner guard")));
    let mut unwitnessed = routes;
    unwitnessed[1].disposition = WhatIfDisposition::Rule { witness: || (false, true) };
    assert!(inspect_what_if_routes(&fixture(LEAF), &["entry"], &unwitnessed).iter().any(|reason| reason.contains("lacks a pass")));
}
