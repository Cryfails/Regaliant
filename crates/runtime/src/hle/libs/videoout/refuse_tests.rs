//! Tests of the named refusals (owner G378, G350 a): one test per refusal name with a made-up
//! input, the value that must change nothing beside it, and the source test of the old-core hooks.

use super::*;
use names::{NAMES, OLD_HOOKS, OLD_HOOKS_MAX, refusal_counts};

/// Holds the module's test lock; the port is empty before and after.
struct Env(#[allow(dead_code)] parking_lot::MutexGuard<'static, ()>);
impl Env {
    fn new() -> Self {
        let g = names::test_lock();
        *PORT.lock() = None;
        Env(g)
    }
    fn port(self) -> Self {
        *PORT.lock() = Some(Port::new(0));
        self
    }
}
impl Drop for Env {
    fn drop(&mut self) {
        *PORT.lock() = None;
    }
}

type Counts = Vec<(&'static str, u64)>;

/// Runs `f` and returns what it gave with the (name, added) of every refusal it counted.
fn run<R>(f: impl FnOnce() -> R) -> (R, Counts) {
    let before = refusal_counts();
    let r = f();
    let after = refusal_counts();
    let d = before.iter().zip(after.iter()).filter(|(b, a)| a.1 != b.1).map(|(b, a)| (a.0, a.1 - b.1)).collect();
    (r, d)
}

fn one(name: &'static str) -> Counts {
    vec![(name, 1)]
}

fn none() -> Counts {
    Vec::new()
}

/// A BufferAttribute2 block as the title builds it (`sceVideoOutSetBufferAttribute2`).
fn attr_block(tiling: u32, width: u32, height: u32, option: u64, dcc: u32) -> [u64; 10] {
    let mut a = [0u64; 10];
    unsafe { sceVideoOutSetBufferAttribute2(a.as_mut_ptr() as *mut u8, 0x8100000022000000, tiling, width, height, option, dcc, 0) };
    a
}

fn put32(a: &mut [u64; 10], off: usize, v: u32) {
    unsafe { *((a.as_mut_ptr() as *mut u8).add(off) as *mut u32) = v };
}

fn register(h: i32, set: i32, start: i32, bufs: &[u64], num: i32, attr: &[u64; 10], category: i32, option: u64) -> i32 {
    unsafe { sceVideoOutRegisterBuffers2(h, set, start, bufs.as_ptr(), num, attr.as_ptr() as *const u8, category, option) }
}

/// Two buffers {data, metadata, reserved[2]} each.
fn two_buffers(meta: u64) -> [u64; 8] {
    [0x1000_0000, meta, 0, 0, 0x2000_0000, meta, 0, 0]
}

#[test]
fn names_are_unique_and_stable() {
    let mut seen = std::collections::HashSet::new();
    for n in NAMES {
        assert!(seen.insert(*n), "{n} twice");
        assert!(n.starts_with("videoout_") || matches!(*n, "display_gamma_not_identity" | "window_margins_not_applied"), "{n}");
    }
    assert_eq!(NAMES.len(), Refusal::BufferMetadata as usize + 1);
    assert_eq!(NAMES[Refusal::GammaNotIdentity as usize], "display_gamma_not_identity");
    assert_eq!(NAMES[Refusal::MarginsNotApplied as usize], "window_margins_not_applied");
}

#[test]
fn open_bus_and_second_open_are_counted_and_answered_as_before() {
    let _e = Env::new();
    for bus in [1, -1, 5] {
        let (r, d) = run(|| unsafe { sceVideoOutOpen(0, bus, 0, std::ptr::null()) });
        assert_eq!((r, d), (ERR_INVALID_VALUE, one("videoout_open_bus_nonzero")));
    }
    assert!(PORT.lock().is_none(), "a refused open makes no port");
    // The port exists: a second open (before any thread is started: the busy answer comes first).
    *PORT.lock() = Some(Port::new(0));
    let (r, d) = run(|| unsafe { sceVideoOutOpen(0, 0, 0, std::ptr::null()) });
    assert_eq!((r, d), (ERR_RESOURCE_BUSY, one("videoout_open_second")));
    // Both at once: the bus answer, one name.
    let (r, d) = run(|| unsafe { sceVideoOutOpen(0, 3, 0, std::ptr::null()) });
    assert_eq!((r, d), (ERR_INVALID_VALUE, one("videoout_open_bus_nonzero")));
}

#[test]
fn repeated_refusals_add_one_each() {
    let _e = Env::new();
    let (_, d) = run(|| {
        for _ in 0..3 {
            unsafe { sceVideoOutOpen(0, 9, 0, std::ptr::null()) };
        }
    });
    assert_eq!(d, vec![("videoout_open_bus_nonzero", 3)]);
}

#[test]
fn close_is_counted_by_call_and_by_handle() {
    let _e = Env::new();
    let (r, d) = run(|| unsafe { sceVideoOutClose(1) });
    assert_eq!((r, d), (ERR_INVALID_HANDLE, one("videoout_close_handle_invalid")), "no port");
    let _e = _e.port();
    let (r, d) = run(|| unsafe { sceVideoOutClose(2) });
    assert_eq!((r, d), (ERR_INVALID_HANDLE, one("videoout_close_handle_invalid")));
    let (r, d) = run(|| unsafe { sceVideoOutClose(1) });
    assert_eq!((r, d), (0, one("videoout_close_called")));
    assert!(PORT.lock().is_some(), "Close leaves the port, as before");
}

#[test]
fn set_flip_rate_counts_a_bad_handle_and_a_rate_outside_0_to_2() {
    let _e = Env::new().port();
    for rate in 0..=2 {
        let (r, d) = run(|| unsafe { sceVideoOutSetFlipRate(1, rate) });
        assert_eq!((r, d), (0, none()));
        assert_eq!(port(1, |p| p.flip_rate), Ok(rate as u32));
    }
    for (rate, clamped) in [(-1, 0u32), (3, 2), (i32::MAX, 2), (i32::MIN, 0)] {
        let (r, d) = run(|| unsafe { sceVideoOutSetFlipRate(1, rate) });
        assert_eq!((r, d), (0, one("videoout_setfliprate_rate_out_of_range")), "rate {rate}");
        assert_eq!(port(1, |p| p.flip_rate), Ok(clamped), "the clamp is unchanged");
    }
    let (r, d) = run(|| unsafe { sceVideoOutSetFlipRate(0, 0) });
    assert_eq!((r, d), (ERR_INVALID_HANDLE, one("videoout_setfliprate_handle_invalid")));
}

#[test]
fn set_gamma_counts_null_and_a_gamma_outside_the_range() {
    let _e = Env::new();
    let (r, d) = run(|| unsafe { sceVideoOutColorSettingsSetGamma_(std::ptr::null_mut(), 1.0, 4) });
    assert_eq!((r, d), (ERR_INVALID_ADDRESS, one("videoout_setgamma_settings_null")));
    let mut s = 7.0f32;
    for g in [0.0f32, 0.05, 2.01, 5.0, -1.0, f32::NAN, f32::INFINITY] {
        let (r, d) = run(|| unsafe { sceVideoOutColorSettingsSetGamma_(&mut s, g, 4) });
        assert_eq!((r, d), (ERR_INVALID_VALUE, one("videoout_setgamma_gamma_out_of_range")), "gamma {g}");
        assert_eq!(s, 7.0, "a refused gamma is not written");
    }
    for g in [0.1f32, 1.0, 1.5, 2.0] {
        let (r, d) = run(|| unsafe { sceVideoOutColorSettingsSetGamma_(&mut s, g, 4) });
        assert_eq!((r, d, s), (0, none(), g));
    }
}

#[test]
fn adjust_color_counts_null_handle_and_a_gamma_other_than_1() {
    let _e = Env::new();
    let one_g = 1.0f32;
    let (r, d) = run(|| unsafe { sceVideoOutAdjustColor_(1, std::ptr::null(), 4) });
    assert_eq!((r, d), (ERR_INVALID_ADDRESS, one("videoout_adjustcolor_settings_null")));
    let (r, d) = run(|| unsafe { sceVideoOutAdjustColor_(1, &one_g, 4) });
    assert_eq!((r, d), (ERR_INVALID_HANDLE, one("videoout_adjustcolor_handle_invalid")), "no port");
    let _e = _e.port();
    let (r, d) = run(|| unsafe { sceVideoOutAdjustColor_(2, &one_g, 4) });
    assert_eq!((r, d), (ERR_INVALID_HANDLE, one("videoout_adjustcolor_handle_invalid")));
    // Gamma 1, the one value seen: nothing counted.
    let (r, d) = run(|| unsafe { sceVideoOutAdjustColor_(1, &one_g, 4) });
    assert_eq!((r, d), (0, none()));
    assert_eq!(port(1, |p| p.gamma), Ok(1.0));
    // Any other gamma: counted by name, still recorded as before, answer 0.
    for g in [0.5f32, 1.0001, 2.0, 0.0, f32::NAN] {
        let (r, d) = run(|| unsafe { sceVideoOutAdjustColor_(1, &g, 4) });
        assert_eq!((r, d), (0, one("display_gamma_not_identity")), "gamma {g}");
        assert_eq!(port(1, |p| p.gamma.to_bits()), Ok(g.to_bits()));
    }
    // A bad handle with gamma 2 counts the handle only (nothing was recorded).
    let two = 2.0f32;
    let (r, d) = run(|| unsafe { sceVideoOutAdjustColor_(3, &two, 4) });
    assert_eq!((r, d), (ERR_INVALID_HANDLE, one("videoout_adjustcolor_handle_invalid")));
}

#[test]
fn output_status_counts_null_and_handle() {
    let _e = Env::new();
    let mut st = [0u8; 0x30];
    let (r, d) = run(|| unsafe { sceVideoOutGetOutputStatus(1, std::ptr::null_mut()) });
    assert_eq!((r, d), (ERR_INVALID_ADDRESS, one("videoout_getoutputstatus_status_null")));
    let (r, d) = run(|| unsafe { sceVideoOutGetOutputStatus(1, st.as_mut_ptr()) });
    assert_eq!((r, d), (ERR_INVALID_HANDLE, one("videoout_getoutputstatus_handle_invalid")));
    let _e = _e.port();
    let (r, d) = run(|| unsafe { sceVideoOutGetOutputStatus(2, st.as_mut_ptr()) });
    assert_eq!((r, d), (ERR_INVALID_HANDLE, one("videoout_getoutputstatus_handle_invalid")));
    let (r, d) = run(|| unsafe { sceVideoOutGetOutputStatus(1, st.as_mut_ptr()) });
    assert_eq!((r, d), (0, none()));
    assert_eq!(u32::from_le_bytes(st[0..4].try_into().unwrap()), OUTPUT_RESOLUTION);
}

#[test]
fn set_buffer_attribute_counts_a_null_block_and_changes_nothing_else() {
    let _e = Env::new();
    let (_, d) = run(|| unsafe { sceVideoOutSetBufferAttribute2(std::ptr::null_mut(), 0, 0, 1920, 1080, 0, 0, 0) });
    assert_eq!(d, one("videoout_setbufferattribute2_attr_null"));
    let (a, d) = run(|| attr_block(0, 1920, 1080, 0, 0));
    assert_eq!(d, none());
    assert_eq!(a[1] >> 32, 1920, "width at 0x0C");
}

#[test]
fn register_buffers_counts_null_range_and_handle() {
    let _e = Env::new().port();
    let attr = attr_block(0, 1920, 1080, 0, 0);
    let bufs = two_buffers(0);
    let call = |h, set, start, num| register(h, set, start, &bufs, num, &attr, 0, 0);
    // The one registration the title makes: set 0, start 0, num 2: nothing counted.
    let (r, d) = run(|| call(1, 0, 0, 2));
    assert_eq!((r, d), (0, none()));
    assert_eq!(port(1, |p| (p.sets[0].map(|a| a.width), p.buffers[1].map(|b| b.addr))), Ok((Some(1920), Some(0x2000_0000))));
    // The edges that fit are not counted.
    for (set, start, num) in [(15, 14, 2), (15, 0, 16), (0, 15, 1)] {
        let (r, d) = run(|| register(1, set, start, &[0u64; 64], num, &attr, 0, 0));
        assert_eq!((r, d), (0, none()), "set {set} start {start} num {num}");
    }
    // Null array or attribute.
    let (r, d) = run(|| unsafe { sceVideoOutRegisterBuffers2(1, 0, 0, std::ptr::null(), 2, attr.as_ptr() as *const u8, 0, 0) });
    assert_eq!((r, d), (ERR_INVALID_ADDRESS, one("videoout_registerbuffers2_buffers_or_attr_null")));
    let (r, d) = run(|| unsafe { sceVideoOutRegisterBuffers2(1, 0, 0, bufs.as_ptr(), 2, std::ptr::null(), 0, 0) });
    assert_eq!((r, d), (ERR_INVALID_ADDRESS, one("videoout_registerbuffers2_buffers_or_attr_null")));
    // A set or a slot range that does not fit; the sum is checked without overflow.
    for (set, start, num) in [(-1, 0, 2), (16, 0, 2), (0, -1, 2), (0, 0, 0), (0, 0, -3), (0, 15, 2), (0, 0, 17), (0, i32::MAX, 1), (0, 1, i32::MAX)] {
        let (r, d) = run(|| call(1, set, start, num));
        assert_eq!((r, d), (ERR_INVALID_INDEX, one("videoout_registerbuffers2_range_invalid")), "set {set} start {start} num {num}");
    }
    let (r, d) = run(|| call(2, 0, 0, 2));
    assert_eq!((r, d), (ERR_INVALID_HANDLE, one("videoout_registerbuffers2_handle_invalid")));
}

#[test]
fn register_buffers_counts_category_option_and_metadata() {
    let _e = Env::new().port();
    let attr = attr_block(0, 3840, 2160, 0, 0);
    let bufs = two_buffers(0);
    for category in [1, -1, 7] {
        let (r, d) = run(|| register(1, 0, 0, &bufs, 2, &attr, category, 0));
        assert_eq!((r, d), (0, one("videoout_registerbuffers2_category_nonzero")), "category {category}");
    }
    for option in [1u64, 0x8000_0000_0000_0000] {
        let (r, d) = run(|| register(1, 0, 0, &bufs, 2, &attr, 0, option));
        assert_eq!((r, d), (0, one("videoout_registerbuffers2_option_nonzero")), "option {option:#x}");
    }
    // A nonzero metadata address: one count per buffer that has one; the address is stored and used as before.
    let with_meta = two_buffers(0x1017_f000);
    let (r, d) = run(|| register(1, 0, 0, &with_meta, 2, &attr, 0, 0));
    assert_eq!((r, d), (0, vec![("videoout_registerbuffers2_metadata_nonzero", 2)]));
    assert_eq!(port(1, |p| p.buffers[0].map(|b| (b.addr, b.metadata))), Ok(Some((0x1000_0000, 0x1017_f000))));
    // Zero metadata: nothing counted.
    let (r, d) = run(|| register(1, 0, 0, &bufs, 2, &attr, 0, 0));
    assert_eq!((r, d), (0, none()));
}

#[test]
fn registered_attribute_fields_are_counted_each_by_name() {
    let _e = Env::new().port();
    let bufs = two_buffers(0);
    let cases: [(&str, [u64; 10]); 5] = [
        ("videoout_attr_tiling_nonzero", attr_block(1, 1920, 1080, 0, 0)),
        ("videoout_attr_option_nonzero", attr_block(0, 1920, 1080, 4, 0)),
        ("videoout_attr_dcc_control_nonzero", attr_block(0, 1920, 1080, 0, 3)),
        ("videoout_attr_aspect_nonzero", {
            let mut a = attr_block(0, 1920, 1080, 0, 0);
            put32(&mut a, 0x08, 1);
            a
        }),
        ("videoout_attr_pitch_not_width", {
            let mut a = attr_block(0, 1920, 1080, 0, 0);
            put32(&mut a, 0x14, 2048);
            a
        }),
    ];
    for (name, a) in &cases {
        let (r, d) = run(|| register(1, 0, 0, &bufs, 2, a, 0, 0));
        assert_eq!((r, d), (0, one(name)), "{name}");
        // The attribute is stored as read (nothing is changed or defaulted).
        assert_eq!(port(1, |p| p.sets[0].is_some()), Ok(true));
        // SubmitChangeBufferAttribute2 reads the same fields.
        let (r, d) = run(|| unsafe { sceVideoOutSubmitChangeBufferAttribute2(1, 0, a.as_ptr() as *const u8, 0) });
        assert_eq!((r, d), (0, one(name)), "{name} on change");
    }
    // All five at once: five names, one each.
    let mut all = attr_block(2, 1920, 1080, 8, 1);
    put32(&mut all, 0x08, 2);
    put32(&mut all, 0x14, 1);
    let (_, d) = run(|| register(1, 0, 0, &bufs, 2, &all, 0, 0));
    assert_eq!(d.len(), 5);
    // The title's own attribute (tiling 0, pitch = width, option 0, dcc 0): nothing.
    let seen = attr_block(0, 3840, 2160, 0, 0);
    let (r, d) = run(|| register(1, 0, 0, &bufs, 2, &seen, 0, 0));
    assert_eq!((r, d), (0, none()));
}

#[test]
fn change_attribute_and_unregister_count_null_and_set() {
    let _e = Env::new().port();
    let attr = attr_block(0, 1920, 1080, 0, 0);
    let p = attr.as_ptr() as *const u8;
    let (r, d) = run(|| unsafe { sceVideoOutSubmitChangeBufferAttribute2(1, 0, std::ptr::null(), 0) });
    assert_eq!((r, d), (ERR_INVALID_ADDRESS, one("videoout_submitchangebufferattribute2_attr_null")));
    for set in [-1, 16, i32::MAX] {
        let (r, d) = run(|| unsafe { sceVideoOutSubmitChangeBufferAttribute2(1, set, p, 0) });
        assert_eq!((r, d), (ERR_INVALID_INDEX, one("videoout_submitchangebufferattribute2_set_out_of_range")), "set {set}");
        let (r, d) = run(|| unsafe { sceVideoOutUnregisterBuffers(1, set) });
        assert_eq!((r, d), (ERR_INVALID_INDEX, one("videoout_unregisterbuffers_set_out_of_range")), "set {set}");
    }
    for set in [0, 15] {
        let (r, d) = run(|| unsafe { sceVideoOutSubmitChangeBufferAttribute2(1, set, p, 0) });
        assert_eq!((r, d), (0, none()));
        let (r, d) = run(|| unsafe { sceVideoOutUnregisterBuffers(1, set) });
        assert_eq!((r, d), (0, none()));
    }
}

#[test]
fn submit_flip_counts_a_mode_other_than_1() {
    let _e = Env::new().port();
    port(1, |p| p.buffers[0] = Some(DisplayBuffer { addr: 1, metadata: 0, set: 0 })).unwrap();
    let (r, d) = run(|| unsafe { sceVideoOutSubmitFlip(1, 0, 1, 5) });
    assert_eq!((r, d), (0, none()));
    for mode in [0u32, 2, u32::MAX] {
        let (r, d) = run(|| unsafe { sceVideoOutSubmitFlip(1, 0, mode, 5) });
        assert_eq!((r, d), (0, one("videoout_submitflip_mode_not_1")), "mode {mode}: the mode is ignored, the flip queued");
    }
    assert_eq!(port(1, |p| p.pending.len()), Ok(4));
}

#[test]
fn flip_pending_and_flip_status_count_handle_null_and_the_call() {
    let _e = Env::new();
    let mut st = [0u8; 0x88];
    let (r, d) = run(|| unsafe { sceVideoOutIsFlipPending(1) });
    assert_eq!((r, d), (ERR_INVALID_HANDLE, one("videoout_isflippending_handle_invalid")));
    let (r, d) = run(|| unsafe { sceVideoOutGetFlipStatus(1, std::ptr::null_mut()) });
    assert_eq!((r, d), (ERR_INVALID_ADDRESS, one("videoout_getflipstatus_status_null")));
    let (r, d) = run(|| unsafe { sceVideoOutGetFlipStatus(1, st.as_mut_ptr()) });
    assert_eq!((r, d), (ERR_INVALID_HANDLE, one("videoout_getflipstatus_handle_invalid")));
    let _e = _e.port();
    port(1, |p| {
        p.count = 9;
        p.current = 3;
    })
    .unwrap();
    let (r, d) = run(|| unsafe { sceVideoOutIsFlipPending(1) });
    assert_eq!((r, d), (0, none()));
    let (r, d) = run(|| unsafe { sceVideoOutIsFlipPending(2) });
    assert_eq!((r, d), (ERR_INVALID_HANDLE, one("videoout_isflippending_handle_invalid")));
    let (r, d) = run(|| unsafe { sceVideoOutGetFlipStatus(1, st.as_mut_ptr()) });
    assert_eq!((r, d), (0, one("videoout_getflipstatus_called")));
    assert_eq!(u64::from_le_bytes(st[0..8].try_into().unwrap()), 9, "the answer is unchanged: flip count");
    assert_eq!(i32::from_le_bytes(st[0x38..0x3C].try_into().unwrap()), 3, "current buffer");
}

#[test]
fn wait_vblank_counts_handle_and_missing_port() {
    let _e = Env::new();
    let (r, d) = run(|| unsafe { sceVideoOutWaitVblank(2) });
    assert_eq!((r, d), (ERR_INVALID_HANDLE, one("videoout_waitvblank_handle_invalid")));
    let (r, d) = run(|| unsafe { sceVideoOutWaitVblank(1) });
    assert_eq!((r, d), (ERR_INVALID_HANDLE, one("videoout_waitvblank_port_missing")));
    let _e = _e.port();
    // A vblank arrives (what the vblank thread does at a tick): nothing counted.
    let ticker = std::thread::spawn(|| {
        std::thread::sleep(Duration::from_millis(20));
        if let Some(p) = PORT.lock().as_mut() {
            p.vblanks += 1;
        }
        VBLANK_CV.notify_all();
    });
    let (r, d) = run(|| unsafe { sceVideoOutWaitVblank(1) });
    ticker.join().unwrap();
    assert_eq!((r, d), (0, none()));
}

#[test]
fn window_margins_are_counted_not_applied() {
    let _e = Env::new();
    let (r, d) = run(|| unsafe { sceVideoOutSetWindowModeMargins(1, 108, 108) });
    assert_eq!((r, d), (ERR_INVALID_HANDLE, one("videoout_setwindowmodemargins_handle_invalid")));
    let _e = _e.port();
    let (r, d) = run(|| unsafe { sceVideoOutSetWindowModeMargins(2, 108, 108) });
    assert_eq!((r, d), (ERR_INVALID_HANDLE, one("videoout_setwindowmodemargins_handle_invalid")));
    for (top, bottom) in [(108, 108), (0, 0), (-1, 5000)] {
        let (r, d) = run(|| unsafe { sceVideoOutSetWindowModeMargins(1, top, bottom) });
        assert_eq!((r, d), (0, one("window_margins_not_applied")), "top {top} bottom {bottom}");
    }
}

/// The text of `videoout.rs` before its test modules.
fn source() -> Vec<&'static str> {
    let src = include_str!("../videoout.rs");
    src[..src.find("#[cfg(test)]").unwrap()].lines().collect()
}

#[test]
fn old_hooks_source_test_lists_each_call_with_its_gate() {
    assert!(OLD_HOOKS.len() <= OLD_HOOKS_MAX && OLD_HOOKS_MAX <= 13, "the list may only shrink");
    let lines = source();
    // Pure queries and a format conversion of bytes already read are not hooks.
    const NOT_HOOKS: [&str; 4] = ["on", "measurement_on", "measurement_owned_by", "to_rgba8"];
    const MODULES: [&str; 6] = ["images", "timeline", "upscale", "capture", "pacing", "flightrec"];
    const WINDOW: usize = 30;
    let mut found = vec![false; OLD_HOOKS.len()];
    for (i, line) in lines.iter().enumerate() {
        let t = line.trim_start();
        if t.starts_with("//") {
            continue;
        }
        // Every call into one of those modules is an entry of the list.
        for m in MODULES {
            let key = format!("crate::gpu::{m}::");
            let mut rest = *line;
            while let Some(at) = rest.find(&key) {
                rest = &rest[at + key.len()..];
                let name: String = rest.chars().take_while(|c| c.is_alphanumeric() || *c == '_').collect();
                if !name.chars().next().is_some_and(|c| c.is_lowercase()) || NOT_HOOKS.contains(&name.as_str()) {
                    continue;
                }
                let k = OLD_HOOKS.iter().position(|(call, _)| line.contains(call)).unwrap_or_else(|| panic!("line {}: a call into {m}::{name} is not in OLD_HOOKS: {line}", i + 1));
                found[k] = true;
            }
        }
        // Every listed call stands after its gate.
        for (k, (call, gate)) in OLD_HOOKS.iter().enumerate() {
            if line.contains(call) {
                found[k] = true;
                if *gate != "none" {
                    let from = i.saturating_sub(WINDOW);
                    assert!(lines[from..=i].iter().any(|l| l.contains(gate)), "line {}: {call} is not after its gate {gate}", i + 1);
                }
            }
        }
    }
    for (k, (call, _)) in OLD_HOOKS.iter().enumerate() {
        assert!(found[k], "{call} is listed but not in videoout.rs: the list is stale");
    }
}

#[test]
fn old_core_hooks_gate_is_the_native_selector() {
    assert_eq!(old_core_hooks(), !crate::gpu::native_frame::selected());
}
