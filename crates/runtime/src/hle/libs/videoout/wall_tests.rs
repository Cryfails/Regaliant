//! The old-hook wall (rule `videoout_old_hook_inert`): the vblank thread and the screenshot path
//! make no call into old-core observation or upscale code unless it is behind its own gate, and
//! the calls that remain are listed here (a source test: the list may only shrink). STAGE 2
//! rule 4: no old-core code runs beside a native frame.

use std::collections::BTreeMap;

/// The source as one text with `\n` line ends (a checkout may hold `\r\n`).
fn src() -> &'static str {
    static SRC: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    SRC.get_or_init(|| include_str!("../videoout.rs").replace("\r\n", "\n"))
}

/// The old core's code the vblank thread and the screenshot path must not reach ungated.
const OLD_CORE: [&str; 7] = [
    "crate::gpu::timeline::",
    "crate::gpu::upscale::",
    "crate::gpu::capture::",
    "crate::gpu::images::",
    "crate::gpu::exec::",
    "crate::gpu::vk::framewatch::",
    "crate::gpu::vk::present::",
];

/// A top-level function's text: from its `fn name(` line to the closing `}` at column 0.
fn body(name: &str) -> &'static str {
    let key = format!("\nfn {name}(");
    let at = src().find(&key).unwrap_or_else(|| panic!("fn {name} not found")) + 1;
    let end = src()[at..].find("\n}\n").unwrap_or_else(|| panic!("fn {name} has no end")) + at + 3;
    &src()[at..end]
}

/// The code lines of `text` (comments dropped) with their indexes.
fn code_lines(text: &str) -> Vec<(usize, &str)> {
    text.lines().enumerate().filter(|(_, l)| !l.trim_start().starts_with("//")).collect()
}

/// The old-core call sites in `text`: (pattern, line index).
fn calls(text: &str) -> Vec<(&'static str, usize)> {
    let mut out = Vec::new();
    for (i, l) in code_lines(text) {
        for pat in OLD_CORE {
            for _ in l.matches(pat) {
                out.push((pat, i));
            }
        }
    }
    out
}

#[test]
fn no_old_core_call_in_the_thread_or_the_screenshot_path_outside_its_gate() {
    // The thread itself calls none: they sit in the hook functions below.
    let thread = body("vblank_thread");
    assert_eq!(calls(thread), vec![], "an old-core call in the vblank thread");
    for name in ["old_hooks_at_flip", "old_hook_display_size", "old_hook_shown_flip"] {
        assert!(thread.contains(&format!("{name}(")), "the thread does not call {name}");
    }
    // Each hook function starts with its gate and calls exactly what is listed.
    let hooks: [(&str, &[&str]); 3] = [
        ("old_hooks_at_flip", &["crate::gpu::timeline::", "crate::gpu::upscale::"]),
        ("old_hook_display_size", &["crate::gpu::capture::"]),
        ("old_hook_shown_flip", &["crate::gpu::vk::framewatch::"]),
    ];
    for (name, listed) in hooks {
        let text = body(name);
        let first = code_lines(text).into_iter().map(|(_, l)| l.trim()).nth(1).unwrap();
        assert_eq!(first, "if !old_core_hooks() {", "{name} must start with its gate");
        let mut found: Vec<&str> = calls(text).into_iter().map(|c| c.0).collect();
        found.dedup();
        assert_eq!(found, listed, "{name}: its listed calls");
    }
    // The gate is the native frame not being selected.
    assert!(body("old_core_hooks").contains("!crate::gpu::native_frame::selected()"));

    // The screenshot path: every call is gated by `old_core_hooks()` on its own line or in the four
    // lines before it (the early return of its reader).
    let shot = body("maybe_screenshot");
    let lines: Vec<&str> = shot.lines().collect();
    let mut listed: BTreeMap<&str, usize> = BTreeMap::new();
    for (pat, i) in calls(shot) {
        let from = i.saturating_sub(4);
        // (The conversion of the picture `read()` returned is reached only through its gated Ok.)
        let after_read = lines[i].contains("crate::gpu::images::to_rgba8(");
        let gated = after_read || lines[from..=i].iter().any(|l| l.contains("old_core_hooks()"));
        assert!(gated, "maybe_screenshot: {} is not gated: {}", pat, lines[i].trim());
        *listed.entry(pat).or_default() += 1;
    }
    // (The list may only shrink.)
    let allowed: BTreeMap<&str, usize> = [("crate::gpu::exec::", 2), ("crate::gpu::images::", 3)].into_iter().collect();
    for (pat, n) in &listed {
        assert!(allowed.get(pat).is_some_and(|a| n <= a), "maybe_screenshot: a new old-core call {pat} x{n}");
    }

    // The old presenter: a stand-down that returns comes before every call.
    let present = body("present_buffer");
    let gate = present.find("present_stands_down(").expect("present_buffer has no stand-down");
    assert!(present[gate..].lines().nth(1).is_some_and(|l| l.trim() == "return false;"), "the stand-down must return false");
    let after_gate = present[gate..].find("\n    }\n").unwrap() + gate;
    let mut seen: BTreeMap<&str, usize> = BTreeMap::new();
    for (pat, _) in calls(present) {
        *seen.entry(pat).or_default() += 1;
    }
    for pat in OLD_CORE {
        for (at, _) in present.match_indices(pat) {
            assert!(at > after_gate, "present_buffer: {pat} before the stand-down");
        }
    }
    let allowed: BTreeMap<&str, usize> = [("crate::gpu::exec::", 1), ("crate::gpu::images::", 3), ("crate::gpu::vk::present::", 4)].into_iter().collect();
    for (pat, n) in &seen {
        assert!(allowed.get(pat).is_some_and(|a| n <= a), "present_buffer: a new old-core call {pat} x{n}");
    }

    // Native observation stays, each behind its own switch: the flight recorder's two marks.
    let lines: Vec<&str> = thread.lines().collect();
    for (i, l) in lines.iter().enumerate() {
        if l.contains("flightrec::flip_presented(") || l.contains("flightrec::flip_shown(") {
            assert!(lines[i.saturating_sub(2)..i].iter().any(|g| g.contains("flightrec::on()")), "flightrec call without its switch: {}", l.trim());
        }
    }
    // The shown flips' count is what the thread publishes as the frames shown.
    assert!(thread.contains("FRAMES.store(p.count"));
}
