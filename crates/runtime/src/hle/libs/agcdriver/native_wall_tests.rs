//! The old-core wall of the title's graphics driver calls (G448): the command writers, the shader registration, the submit
//! entries and the flip queue make no call into the old core's per-submit bookkeeping unless it is behind
//! `agc::old_core_active()` (the native frame not being selected), and the calls that remain are listed here (a source test:
//! the list may only shrink). Register data, the grow and event callbacks and the shared shader table stay on both paths.

/// The source as one text with `\n` line ends (a checkout may hold `\r\n`), without its in-file test modules.
fn src(text: &str) -> String {
    let text = text.replace("\r\n", "\n");
    match text.find("\n#[cfg(test)]\nmod ") {
        Some(at) => text[..at].to_string(),
        None => text,
    }
}

/// The old-core call sites in `text` that are not behind a gate: (pattern, line index).
/// A site is gated by `old_core` or `native_frame::selected()` on its own line or in the four lines before it, or sits in a
/// function whose body returned for the native frame earlier (`early_return_fns`). Test-only lines are skipped.
fn ungated(text: &str, patterns: &[&str], early_return_fns: &[&str]) -> Vec<(String, usize)> {
    let lines: Vec<&str> = text.lines().collect();
    let mut out = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        if l.trim_start().starts_with("//") {
            continue;
        }
        for pat in patterns {
            if !l.contains(pat) {
                continue;
            }
            if lines[i.saturating_sub(3)..i].iter().any(|g| g.contains("#[cfg(test)]")) {
                continue;
            }
            // For submit entry points, proximity to the selector is insufficient. The
            // complete native branch, including its return, must precede the old call.
            let entry = lines[..i].iter().rposition(|g| !g.starts_with(' ') && g.contains("fn "))
                .filter(|at| early_return_fns.iter().any(|name| lines[*at].contains(&format!("fn {name}("))));
            let submit_site = entry.is_some();
            let gated = !submit_site
                && lines[i.saturating_sub(4)..=i].iter().any(|g| g.contains("old_core") || g.contains("native_frame::selected()"));
            let returned = entry.is_some_and(|at| {
                let body = &lines[at + 1..i];
                let mut code = body.iter().map(|l| l.trim()).filter(|l| !l.is_empty() && !l.starts_with("//"));
                if code.next() != Some("if crate::gpu::native_frame::selected() {") { return false; }
                let Some(first) = code.next() else { return false };
                let exit = if first.starts_with("crate::gpu::submit(") && first.ends_with(");") {
                    code.next()
                } else { Some(first) };
                let exits = exit == Some("return;") || exit.is_some_and(|l| {
                    l.starts_with("return unsafe { submit_many_native(") && l.ends_with(") };")
                });
                exits && code.next() == Some("}")
            });
            if !gated && !returned {
                out.push((pat.to_string(), i));
            }
        }
    }
    out
}

const AGC: &str = include_str!("../agc.rs");
const AGC_CMD: &str = include_str!("../agc_cmd.rs");
const DRIVER: &str = include_str!("../agcdriver.rs");
const VIDEOOUT: &str = include_str!("../videoout.rs");

const OLD_CORE_CALLS: [&str; 9] = [
    "native_pass::order::",
    "clip::stamp::epoch(",
    "clip::stamp::submit_failed(",
    "handover::invalidate_grow(",
    "handover_active()",
    "native_pass::shader_proof_epoch(",
    "native_pass::record_shader_origin(",
    "a7_capture::registration_capture(",
    "obs::lower::empty_submit(",
];

#[test]
fn the_gate_is_the_native_frame_not_being_selected() {
    let text = src(AGC);
    let at = text.find("fn old_core_active()").expect("agc.rs lost old_core_active");
    assert!(text[at..].lines().nth(1).is_some_and(|l| l.trim() == "!crate::gpu::native_frame::selected()"));
    assert_eq!(super::super::agc::old_core_active(), !crate::gpu::native_frame::selected());
}

#[test]
fn no_old_core_call_in_the_writers_registration_or_submit_entries_outside_the_gate() {
    assert_eq!(ungated(&src(AGC), &OLD_CORE_CALLS, &[]), vec![], "agc.rs: an ungated old-core call");
    assert_eq!(ungated(&src(AGC_CMD), &OLD_CORE_CALLS, &[]), vec![], "agc_cmd.rs: an ungated old-core call");
    // (The two array entries return for the native frame before any old-core preparation; the single entry likewise.)
    assert_eq!(ungated(&src(DRIVER), &OLD_CORE_CALLS, &["submit_many"]), vec![], "agcdriver.rs: an ungated old-core call");
    assert_eq!(ungated(&src(DRIVER), &["np::sealing_active(", "np::order::take_attempt("], &["submit_one", "submit_many"]), vec![]);
}

#[test]
fn the_old_command_processor_batch_number_is_not_read_for_a_native_flip() {
    assert_eq!(ungated(&src(VIDEOOUT), &["gpu::cp::after_batch("], &[]), vec![], "videoout.rs: cp::after_batch outside old_core_hooks()");
}

#[test]
fn the_native_submit_entries_keep_their_work() {
    // Positive: the native paths still hand the title's entries to the intake, null and zero-size entries filtered as before.
    let driver = src(DRIVER);
    let one = driver.find("fn submit_one(").unwrap();
    let native = &driver[one..driver[one..].find("\n}\n").unwrap() + one];
    assert!(native.contains("native_frame::selected()") && native.contains("crate::gpu::submit(queue, vec![(addr, size)]"));
    let many = driver.find("unsafe fn submit_many_native(").unwrap();
    let body = &driver[many..driver[many..].find("\n}\n").unwrap() + many];
    assert!(body.contains("ERR_EINVAL") && body.contains(".filter(|(a, s)| *a != 0 && *s != 0)") && body.contains("crate::gpu::submit(queue, accepted"));
    // The null packet still fails with the title's error on both paths; only the old core's notes are gated.
    for api in ["sceAgcDriverSubmitDcb", "sceAgcDriverSubmitAcb"] {
        let at = driver.find(&format!("fn {api}(")).unwrap();
        let text = driver[at..].lines().take(12).collect::<Vec<_>>().join("\n");
        let null = text.find("packet.is_null()").unwrap();
        let gate = text.find("old_core_active()").unwrap();
        let err = text.find("return ERR_EINVAL;").unwrap();
        assert!(null < gate && gate < err, "{api}: the refusal must stay, its old-core notes gated");
    }
    // The end-of-pipe event still reaches the title's queues from the native effects.
    assert!(src(include_str!("../../../gpu/native_frame/effects.rs")).contains("agcdriver::raise_eop(ctx)"));
}

#[test]
fn negative_control_the_checker_finds_an_ungated_call() {
    let bad = "fn emit() {\n    let epoch = crate::gpu::native_pass::clip::stamp::epoch();\n}\n";
    assert_eq!(ungated(bad, &OLD_CORE_CALLS, &[]), vec![("clip::stamp::epoch(".to_string(), 1)]);
    let good = "fn emit() {\n    let old_core = old_core_active();\n    let epoch = if old_core { crate::gpu::native_pass::clip::stamp::epoch() } else { 0 };\n}\n";
    assert_eq!(ungated(good, &OLD_CORE_CALLS, &[]), vec![]);
    // An early return in another function does not gate this one.
    let other = "fn a() {\n    if crate::gpu::native_frame::selected() {\n        return;\n    }\n}\nfn submit_many() {\n    obs::lower::empty_submit(1);\n}\n";
    assert_eq!(ungated(other, &OLD_CORE_CALLS, &["submit_many"]), vec![("obs::lower::empty_submit(".to_string(), 6)]);
    let entries = ["submit_one", "submit_many"];
    let calls = ["np::sealing_active(", "np::order::take_attempt("];
    for bad in [
        "fn submit_one() {\n if crate::gpu::native_frame::selected() {\n np::order::take_attempt();\n return;\n }\n}",
        "fn submit_one() {\n if crate::gpu::native_frame::selected() {\n }\n np::sealing_active();\n}",
        "fn submit_many() {\n if !crate::gpu::native_frame::selected() {\n return;\n }\n np::sealing_active();\n}",
    ] {
        assert_eq!(ungated(bad, &calls, &entries).len(), 1, "{bad}");
    }
}
