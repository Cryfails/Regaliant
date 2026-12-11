//! Unit tests of the libSceVideoOut host answers (one test per rule of `answers.rs`, `range.rs`, `names.rs`).
//! The port is one process-wide value: every test that touches it takes `PORT_LOCK` and starts from no port.

use super::answers;
use super::names::{self, ArgCase, Rule};
use super::range::{self, RangeCache, RANGE_HDR, RANGE_SDR};
use super::*;
use crate::gpu::native_frame::effects::{FlipInfo, Host, LiveHost};

/// The one lock of the process-wide port (the clock tests and the receipt tests in `videoout.rs` take the same one: two
/// locks over one port let a test close the port under another).
pub(super) use super::PORT_TEST as PORT_LOCK;

/// Holds `PORT_LOCK` with no port open; closes the port at the end.
struct Fresh(#[allow(dead_code)] parking_lot::MutexGuard<'static, ()>);

fn fresh() -> Fresh {
    let g = PORT_LOCK.lock();
    *PORT.lock() = None;
    Fresh(g)
}

impl Drop for Fresh {
    fn drop(&mut self) {
        *PORT.lock() = None;
    }
}

fn open() -> Fresh {
    let f = fresh();
    assert_eq!(answers::make_port(0), Ok(()));
    f
}

fn arg(c: ArgCase) -> u64 {
    names::arg_count(c)
}

/// Every count of every case and rule, to prove that a call changed none.
fn all_counts() -> Vec<u64> {
    ArgCase::ALL.iter().map(|&c| names::arg_count(c)).chain(Rule::ALL.iter().map(|&r| names::rule_count(r))).collect()
}

const SDR_WORD: u64 = 0x8100_0000_2200_0000;

/// An attribute block as the title builds it with `sceVideoOutSetBufferAttribute2`.
fn attr_block(width: u32, height: u32) -> [u64; 12] {
    let mut b = [0u64; 12];
    unsafe { answers::set_buffer_attribute(b.as_mut_ptr() as *mut u8, SDR_WORD, 0, width, height, 0, 0, 0) };
    b
}

/// Buffer entries {data, metadata, reserved[2]} of 32 bytes; the reserved words are nonzero on purpose.
fn entries(data: &[u64]) -> Vec<u64> {
    data.iter().flat_map(|&d| [d, 0, 0xBAD0_BAD0, 0xBAD1_BAD1]).collect()
}

fn reg_bufs(set: i32, start: i32, data: &[u64], attr: &[u64; 12]) -> i32 {
    let e = entries(data);
    unsafe { answers::register_buffers(1, set, start, e.as_ptr(), data.len() as i32, attr.as_ptr() as *const u8, 0, 0) }
}

fn buffers_debug() -> String {
    port(1, |p| format!("{:?} {:?}", p.buffers, p.sets)).unwrap()
}

// ---------------------------------------------------------------------------------------------
// Open, SetFlipRate, color settings
// ---------------------------------------------------------------------------------------------

#[test]
fn open_makes_one_port_and_a_second_open_is_counted() {
    let _f = fresh();
    let (bus0, twice0) = (arg(ArgCase::OpenBusNotZero), arg(ArgCase::OpenSecondPort));
    // A bus other than 0 makes no port.
    assert_eq!(answers::make_port(1), Err(ERR_INVALID_VALUE));
    assert_eq!(answers::make_port(-1), Err(ERR_INVALID_VALUE));
    assert!(PORT.lock().is_none());
    // The first Open of bus 0 makes the port as a new one: nothing flipped, nothing registered.
    assert_eq!(answers::make_port(0), Ok(()));
    port(1, |p| {
        assert_eq!((p.count, p.current, p.pending.len(), p.vblanks, p.flip_rate), (0, -1, 0, 0, 0));
        assert!(p.buffers.iter().all(|b| b.is_none()) && p.sets.iter().all(|s| s.is_none()));
        assert_eq!(p.gamma, 1.0);
        p.flip_rate = 2; // a marker: a refused Open must not replace the port
    })
    .unwrap();
    assert_eq!(answers::make_port(0), Err(ERR_RESOURCE_BUSY));
    assert_eq!(answers::make_port(7), Err(ERR_INVALID_VALUE));
    assert_eq!(port(1, |p| p.flip_rate), Ok(2));
    assert_eq!(arg(ArgCase::OpenBusNotZero) - bus0, 3);
    assert_eq!(arg(ArgCase::OpenSecondPort) - twice0, 1);
}

#[test]
fn set_flip_rate_zero_is_stored_and_other_values_are_counted_unseen() {
    let _f = open();
    let (out0, unseen0, handle0) = (arg(ArgCase::FlipRateOutOfRange), arg(ArgCase::FlipRateUnseen), arg(ArgCase::HandleSetFlipRate));
    // Rate 0 (the title's value) is stored and counts nothing.
    assert_eq!(answers::set_flip_rate(1, 0), 0);
    assert_eq!(port(1, |p| p.flip_rate), Ok(0));
    assert_eq!((arg(ArgCase::FlipRateOutOfRange) - out0, arg(ArgCase::FlipRateUnseen) - unseen0), (0, 0));
    // Rates 1 and 2 are stored as before and counted as unseen values.
    for (rate, stored) in [(1, 1), (2, 2)] {
        assert_eq!(answers::set_flip_rate(1, rate), 0);
        assert_eq!(port(1, |p| p.flip_rate), Ok(stored));
    }
    assert_eq!(arg(ArgCase::FlipRateUnseen) - unseen0, 2);
    // A value outside 0..2 is clamped as before and counted.
    for (rate, stored) in [(-5, 0), (3, 2), (i32::MAX, 2)] {
        assert_eq!(answers::set_flip_rate(1, rate), 0);
        assert_eq!(port(1, |p| p.flip_rate), Ok(stored));
    }
    assert_eq!(arg(ArgCase::FlipRateOutOfRange) - out0, 3);
    // Another handle changes nothing.
    assert_eq!(answers::set_flip_rate(2, 1), ERR_INVALID_HANDLE);
    assert_eq!(port(1, |p| p.flip_rate), Ok(2));
    assert_eq!(arg(ArgCase::HandleSetFlipRate) - handle0, 1);
}

#[test]
fn gamma_write_at_offset_zero_and_identity_only_is_applied() {
    let _f = open();
    let mut block = [0xDEAD_BEEFu32; 4];
    let p = block.as_mut_ptr() as *mut f32;
    // The f32 goes to offset 0 and nothing else in the block is touched.
    assert_eq!(unsafe { answers::set_gamma(p, 1.0) }, 0);
    assert_eq!(block, [1.0f32.to_bits(), 0xDEAD_BEEF, 0xDEAD_BEEF, 0xDEAD_BEEF]);
    // Both ends of 0.1..=2.0 are accepted.
    assert_eq!(unsafe { answers::set_gamma(p, 0.1) }, 0);
    assert_eq!(block[0], 0.1f32.to_bits());
    assert_eq!(unsafe { answers::set_gamma(p, 2.0) }, 0);
    assert_eq!(block[0], 2.0f32.to_bits());
    // Outside it, NaN and null: the error stays, the block is not touched.
    let (range0, null0) = (arg(ArgCase::GammaOutOfRange), arg(ArgCase::GammaSettingsNull));
    for g in [0.099f32, 2.001, -1.0, f32::NAN, f32::INFINITY] {
        assert_eq!(unsafe { answers::set_gamma(p, g) }, ERR_INVALID_VALUE);
    }
    assert_eq!(unsafe { answers::set_gamma(std::ptr::null_mut(), 1.0) }, ERR_INVALID_ADDRESS);
    assert_eq!(block[0], 2.0f32.to_bits());
    assert_eq!((arg(ArgCase::GammaOutOfRange) - range0, arg(ArgCase::GammaSettingsNull) - null0), (5, 1));

    // AdjustColor: the identity (what the title sets) counts nothing; the port records it.
    let ident = 1.0f32;
    let c0 = names::rule_count(Rule::GammaNotIdentity);
    assert_eq!(unsafe { answers::adjust_color(1, &ident) }, 0);
    assert_eq!(port(1, |p| p.gamma), Ok(1.0));
    assert_eq!(names::rule_count(Rule::GammaNotIdentity), c0);
    // Anything else is counted as not applied (the answer is unchanged).
    let other = 0.5f32;
    assert_eq!(unsafe { answers::adjust_color(1, &other) }, 0);
    assert_eq!(names::rule_count(Rule::GammaNotIdentity) - c0, 1);
    // Null settings and another handle keep their errors.
    let (null0, h0) = (arg(ArgCase::AdjustColorSettingsNull), arg(ArgCase::HandleAdjustColor));
    assert_eq!(unsafe { answers::adjust_color(1, std::ptr::null()) }, ERR_INVALID_ADDRESS);
    assert_eq!(unsafe { answers::adjust_color(2, &ident) }, ERR_INVALID_HANDLE);
    assert_eq!((arg(ArgCase::AdjustColorSettingsNull) - null0, arg(ArgCase::HandleAdjustColor) - h0), (1, 1));
}

#[test]
fn margins_are_a_flip_window_label_and_nonidentity_gamma_is_counted_not_applied() {
    let _f = open();
    // Margins: every call is counted as `window_margins_flip_window_only`, answered 0, recorded only (the title passes 108 and 108): they
    // bound the tear windows of flip mode 3 only (etaHEN global.h), so no picture state changes.
    assert_eq!(names::WINDOW_MARGINS_FLIP_WINDOW_ONLY, "window_margins_flip_window_only");
    let state0 = port(1, |p| (p.pending.len(), p.count, p.current, p.flip_rate, p.gamma)).unwrap();
    let m0 = names::rule_count(Rule::MarginsFlipWindowOnly);
    assert_eq!(answers::set_window_mode_margins(1, 108, 108), 0);
    assert_eq!(answers::set_window_mode_margins(1, 0, 0), 0);
    assert_eq!(answers::set_window_mode_margins(1, -1, 4000), 0);
    assert_eq!(names::rule_count(Rule::MarginsFlipWindowOnly) - m0, 3);
    assert_eq!(port(1, |p| (p.pending.len(), p.count, p.current, p.flip_rate, p.gamma)).unwrap(), state0, "margins change no other state");
    // Another handle: the error, counted as an argument, not as a margin.
    let h0 = arg(ArgCase::HandleSetWindowModeMargins);
    assert_eq!(answers::set_window_mode_margins(2, 108, 108), ERR_INVALID_HANDLE);
    assert_eq!(names::rule_count(Rule::MarginsFlipWindowOnly) - m0, 3);
    assert_eq!(arg(ArgCase::HandleSetWindowModeMargins) - h0, 1);
    // Gamma other than 1: counted each time, the answer is 0; 1 counts nothing.
    let g0 = names::rule_count(Rule::GammaNotIdentity);
    for g in [0.5f32, 2.0, 1.0001, f32::NAN, 0.0] {
        assert_eq!(unsafe { answers::adjust_color(1, &g) }, 0);
    }
    assert_eq!(names::rule_count(Rule::GammaNotIdentity) - g0, 5);
    let one = 1.0f32;
    assert_eq!(unsafe { answers::adjust_color(1, &one) }, 0);
    assert_eq!(names::rule_count(Rule::GammaNotIdentity) - g0, 5);
    // Nothing was applied to the port but the recorded value.
    assert_eq!(port(1, |p| (p.pending.len(), p.count)), Ok((0, 0)));
}

// ---------------------------------------------------------------------------------------------
// Output status and the dynamic range
// ---------------------------------------------------------------------------------------------

/// The three u32/u64 codes of a status block.
fn codes(buf: &[u8]) -> (u32, u32, u64) {
    (u32::from_le_bytes(buf[0..4].try_into().unwrap()), u32::from_le_bytes(buf[4..8].try_into().unwrap()), u64::from_le_bytes(buf[8..16].try_into().unwrap()))
}

#[test]
fn output_status_layout_0x30_and_the_default_output_is_1080p_at_59_94() {
    let _f = open();
    let mut buf = [0xAAu8; 0x40];
    for (range, word) in [(RANGE_SDR, 1u32), (RANGE_HDR, 2)] {
        buf.fill(0xAA);
        // No window in the tests: the PC tab's lower output stays the default (resolution 1, refresh 3).
        assert_eq!(unsafe { answers::output_status(1, buf.as_mut_ptr(), range) }, 0);
        assert_eq!(codes(&buf), (1, word, 3));
        assert!(buf[16..0x30].iter().all(|&b| b == 0)); // reserved: zero
        assert!(buf[0x30..].iter().all(|&b| b == 0xAA)); // past the block: untouched
    }
    assert_eq!(range::output_codes(None), (1, 3));
    // A code the SDK enums do not name builds nothing: the guard `output_code_test_value_invalid`.
    let c0 = names::rule_count(Rule::OutputCodeTestValueInvalid);
    let bad: [(u32, u32, u64); 10] = [(0, 1, 3), (3, 1, 3), (u32::MAX, 1, 3), (1, 0, 3), (1, 3, 3), (1, 1, 4), (1, 1, 36), (1, 1, 12), (1, 1, 14), (1, 1, u64::MAX)];
    for (res, rng, refresh) in bad {
        assert_eq!(answers::output_status_block(res, rng, refresh), Err("output_code_test_value_invalid"), "{res} {rng} {refresh}");
    }
    assert_eq!(names::rule_count(Rule::OutputCodeTestValueInvalid) - c0, 10);
    // The call with a range code that is not an SDK one (a test value): the error stays and the caller's block is untouched.
    buf.fill(0xAA);
    assert_eq!(unsafe { answers::output_status(1, buf.as_mut_ptr(), 7) }, ERR_INVALID_VALUE);
    assert!(buf.iter().all(|&b| b == 0xAA));
    // Null block and another handle.
    let (n0, h0) = (arg(ArgCase::OutputStatusNull), arg(ArgCase::HandleGetOutputStatus));
    assert_eq!(unsafe { answers::output_status(1, std::ptr::null_mut(), RANGE_SDR) }, ERR_INVALID_ADDRESS);
    assert_eq!(unsafe { answers::output_status(2, buf.as_mut_ptr(), RANGE_SDR) }, ERR_INVALID_HANDLE);
    assert_eq!((arg(ArgCase::OutputStatusNull) - n0, arg(ArgCase::HandleGetOutputStatus) - h0), (1, 1));
}

#[test]
fn output_status_codes_follow_the_pc_output_with_made_up_displays_and_every_sdk_code_is_accepted() {
    let _f = open();
    let mut buf = [0u8; 0x30];
    // (width, height, Hz) -> (resolution, refresh): 4K and above is 2, the rest 1; the rate is the SDK enum value.
    let displays: [((u32, u32, u32), (u32, u64)); 14] = [
        ((1920, 1080, 60), (1, 3)),
        ((3840, 2160, 120), (2, 13)),
        ((2560, 1440, 50), (1, 2)),
        ((1280, 720, 23), (1, 1)),
        ((1280, 720, 24), (1, 1)),
        ((3840, 2160, 59), (2, 3)),
        ((3840, 2160, 60), (2, 3)),
        ((7680, 4320, 90), (2, 35)),
        ((3840, 2160, 89), (2, 35)),
        ((1920, 1080, 119), (1, 13)),
        ((1920, 1080, 144), (1, 0)),
        ((1920, 1080, 30), (1, 0)),
        ((3840, 2159, 60), (1, 3)),
        ((3839, 2160, 60), (1, 3)),
    ];
    for (display, (res, refresh)) in displays {
        assert_eq!(range::output_codes(Some(display)), (res, refresh), "{display:?}");
        for range in [RANGE_SDR, RANGE_HDR] {
            buf.fill(0xAA);
            assert_eq!(unsafe { answers::output_status_for(1, buf.as_mut_ptr(), range, Some(display)) }, 0, "{display:?}");
            assert_eq!(codes(&buf), (res, range, refresh), "{display:?} range {range}");
            assert!(buf[16..].iter().all(|&b| b == 0xAA || b == 0), "reserved bytes are not set past 16");
        }
    }
    // Every SDK refresh code, every resolution code and range code builds a block (the SDK values of shadPS4 video_out.h).
    for refresh in [0u64, 1, 2, 3, 13, 35] {
        for res in [1u32, 2] {
            for range in [RANGE_SDR, RANGE_HDR] {
                assert!(answers::output_status_block(res, range, refresh).is_ok(), "{res} {range} {refresh}");
            }
        }
    }
    // The refresh enum: every integer rate maps to one SDK code from the six, and none outside them.
    for hz in 0..=1000u32 {
        assert!(range::REFRESH_CODES.contains(&range::refresh_code(hz)), "{hz}");
    }
    assert_eq!([23, 50, 59, 60, 89, 90, 119, 120].map(range::refresh_code), [1, 2, 3, 3, 35, 35, 13, 13]);
    // An unknown display keeps the default (must change nothing).
    buf.fill(0);
    assert_eq!(unsafe { answers::output_status_for(1, buf.as_mut_ptr(), RANGE_SDR, None) }, 0);
    assert_eq!(codes(&buf), (1, 1, 3));
}

#[test]
fn flip_modes_other_than_1_follow_the_pc_vsync_setting_and_only_values_outside_the_sdk_are_arg_counted() {
    let _f = open();
    let (v0, o0) = (names::rule_count(Rule::FlipModeFollowsPcVsync), arg(ArgCase::SubmitFlipModeOutsideSdk));
    // Mode 1, the title's own: counts nothing (must change nothing).
    assert_eq!(answers::submit_flip_call(1, -1, 1, 0), 0);
    assert_eq!((names::rule_count(Rule::FlipModeFollowsPcVsync) - v0, arg(ArgCase::SubmitFlipModeOutsideSdk) - o0), (0, 0));
    // Modes 2 (ASAP), 3 (WINDOW) and 4 (VSYNC_MULTI) are the SDK's: the PC VSync setting decides tearing.
    for mode in [2u32, 3, 4] {
        assert_eq!(answers::submit_flip_call(1, -1, mode, 0), 0, "mode {mode}");
    }
    assert_eq!((names::rule_count(Rule::FlipModeFollowsPcVsync) - v0, arg(ArgCase::SubmitFlipModeOutsideSdk) - o0), (3, 0));
    assert_eq!(names::FLIP_MODE_FOLLOWS_PC_VSYNC, "flip_mode_follows_pc_vsync");
    // SLAVE 8, MASTER 9 and any other value have no stated meaning: counted as an argument, the flip is still a vsync flip.
    for mode in [0u32, 5, 8, 9, 100, u32::MAX] {
        assert_eq!(answers::submit_flip_call(1, -1, mode, 0), 0, "mode {mode}");
    }
    assert_eq!((names::rule_count(Rule::FlipModeFollowsPcVsync) - v0, arg(ArgCase::SubmitFlipModeOutsideSdk) - o0), (3, 6));
    // A refused flip keeps its own count and error.
    assert_eq!(answers::submit_flip_call(1, 15, 3, 1), ERR_INVALID_INDEX);
}

#[test]
fn output_status_range_is_sdr_while_hdr_transfer_is_unproven_with_made_up_displays() {
    let sdr = |forced, pc, display, proven| range::reported_range(forced, pc, display, proven);
    // Where the present surface has not been asked (no window: the named fallback offers SDR only) the HDR word is not transferred.
    assert!(!range::hdr_transfer_proven());
    // While the transfer is unproven: every made-up display and setting gives SDR.
    for forced in [None, Some(RANGE_SDR), Some(RANGE_HDR)] {
        for pc in [false, true] {
            for display in [Some(true), Some(false), None] {
                assert_eq!(sdr(forced, pc, display, false).range, RANGE_SDR, "{forced:?} {pc} {display:?}");
            }
        }
    }
    // The name is raised only when HDR was wanted: display HDR on and the PC setting allowing it.
    assert!(sdr(None, true, Some(true), false).hdr_withheld);
    assert!(!sdr(None, false, Some(true), false).hdr_withheld);
    assert!(!sdr(None, true, Some(false), false).hdr_withheld);
    assert!(!sdr(None, true, None, false).hdr_withheld);
    // A made-up proven transfer (the same function): HDR needs the display on and the setting; unknown is SDR.
    assert_eq!(sdr(None, true, Some(true), true).range, RANGE_HDR);
    assert_eq!(sdr(None, true, Some(false), true).range, RANGE_SDR);
    assert_eq!(sdr(None, true, None, true).range, RANGE_SDR);
    assert_eq!(sdr(None, false, Some(true), true).range, RANGE_SDR);
    assert!(!sdr(None, true, Some(true), true).hdr_withheld);
    // The forced test value goes through the same rule.
    assert_eq!(sdr(Some(RANGE_HDR), true, None, true).range, RANGE_HDR);
    assert_eq!(sdr(Some(RANGE_HDR), false, None, true).range, RANGE_SDR);
    assert_eq!(sdr(Some(RANGE_SDR), true, Some(true), true).range, RANGE_SDR);
    // A forced code that is neither SDR nor HDR is the named refusal and reports SDR.
    for v in [0, 3, 7, u32::MAX] {
        let r = sdr(Some(v), true, Some(true), true);
        assert_eq!((r.range, r.forced_invalid), (RANGE_SDR, true));
    }
    assert!(!sdr(None, true, Some(true), true).forced_invalid);
    // The HDR display word is carried where the device offers the HDR10 colour space, and the SDR word everywhere.
    // The same display rule as the live present, on made-up device reports: one without the HDR colour space, one with scRGB only (not
    // an HDR10 offer), one offering HDR10, an empty one. The SDR word is shown on every report.
    use crate::gpu::native_frame::offscreen::{display_for, Field};
    use ash::vk;
    let a2b10 = vk::Format::A2B10G10R10_UNORM_PACK32;
    let sdr_only = [vk::ColorSpaceKHR::SRGB_NONLINEAR];
    let with_hdr = [vk::ColorSpaceKHR::SRGB_NONLINEAR, vk::ColorSpaceKHR::HDR10_ST2084_EXT];
    assert!(display_for(range::HDR_DISPLAY_WORD, a2b10, &sdr_only).is_err());
    let with_scrgb = [vk::ColorSpaceKHR::SRGB_NONLINEAR, vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT];
    assert!(display_for(range::HDR_DISPLAY_WORD, a2b10, &with_hdr).is_ok());
    assert_eq!(display_for(range::HDR_DISPLAY_WORD, a2b10, &sdr_only), Err(Field::HdrNotOffered));
    assert_eq!(display_for(range::HDR_DISPLAY_WORD, a2b10, &with_scrgb), Err(Field::HdrNotOffered));
    assert_eq!(display_for(range::HDR_DISPLAY_WORD, a2b10, &with_hdr).map(|l| l.format()), Ok(a2b10));
    for offered in [&sdr_only[..], &with_hdr[..], &with_scrgb[..], &[][..]] {
        assert!(display_for(SDR_WORD, a2b10, offered).is_ok());
        // The host answer is the same decision (image format taken from the word).
        assert_eq!(range::hdr_transfer_proven_on(offered), display_for(range::HDR_DISPLAY_WORD, a2b10, offered).is_ok());
    }
    assert!(!range::hdr_transfer_proven_on(&sdr_only));
    assert!(!range::hdr_transfer_proven_on(&with_scrgb));
    assert!(range::hdr_transfer_proven_on(&with_hdr));
    // With the device offering HDR10 the status follows the display and the PC setting alone: HDR only when the PC HDR setting asks
    // (Automatic, the default; Off reports SDR) and Windows' HDR is on for the monitor.
    let proven = range::hdr_transfer_proven_on(&with_hdr);
    assert_eq!(range::reported_range(None, true, Some(true), proven).range, RANGE_HDR);
    for (pc, monitor) in [(false, Some(true)), (true, Some(false)), (true, None), (false, None)] {
        let r = range::reported_range(None, pc, monitor, proven);
        assert_eq!((r.range, r.hdr_withheld), (RANGE_SDR, false), "{pc} {monitor:?}");
    }
    // The device offers no HDR10: SDR whatever the setting, named when HDR was wanted.
    let r = range::reported_range(None, true, Some(true), range::hdr_transfer_proven_on(&sdr_only));
    assert_eq!((r.range, r.hdr_withheld), (RANGE_SDR, true));
}

#[test]
fn range_check_every_2s_and_cached_between() {
    let mut c = RangeCache::new();
    let ask = |c: &mut RangeCache, now: u64, display: Option<bool>| {
        let mut asked = false;
        let (r, fresh) = c.report(now, None, true, true, || {
            asked = true;
            display
        });
        assert_eq!(asked, fresh);
        (r.range, fresh)
    };
    // The first call asks the display (a clock of 0 included), then the answer is cached for 2 s.
    assert_eq!(ask(&mut c, 5000, Some(true)), (RANGE_HDR, true));
    assert_eq!(ask(&mut c, 5001, Some(false)), (RANGE_HDR, false));
    assert_eq!(ask(&mut c, 6999, Some(false)), (RANGE_HDR, false));
    assert_eq!(ask(&mut c, 7000, Some(false)), (RANGE_SDR, true));
    assert_eq!(ask(&mut c, 8999, Some(true)), (RANGE_SDR, false));
    assert_eq!(ask(&mut c, 9000, Some(true)), (RANGE_HDR, true));
    // A clock that went back keeps the cached answer.
    assert_eq!(ask(&mut c, 100, Some(false)), (RANGE_HDR, false));
    // A clock that starts at 0 is a first call, and the next call at 0 is cached.
    let mut z = RangeCache::new();
    assert_eq!(ask(&mut z, 0, Some(true)), (RANGE_HDR, true));
    assert_eq!(ask(&mut z, 1, Some(false)), (RANGE_HDR, false));
    assert_eq!(ask(&mut z, 2001, Some(false)), (RANGE_SDR, true));
    // A forced value neither asks the display nor changes the cache.
    let mut f = RangeCache::new();
    let mut asked = false;
    let (r, fresh) = f.report(10, Some(RANGE_HDR), true, false, || {
        asked = true;
        Some(true)
    });
    assert_eq!((r.range, fresh, asked), (RANGE_SDR, false, false));
    assert_eq!(ask(&mut f, 11, Some(true)), (RANGE_HDR, true));
    // An unproven transfer is cached as SDR with the name.
    let mut u = RangeCache::new();
    let (r, _) = u.report(50, None, true, false, || Some(true));
    assert_eq!((r.range, r.hdr_withheld), (RANGE_SDR, true));
    assert_eq!(u.report(51, None, true, false, || panic!("cached")).0, r);
}

// ---------------------------------------------------------------------------------------------
// Buffer attribute, registration, change, unregistration
// ---------------------------------------------------------------------------------------------

#[test]
fn buffer_attribute_block_layout_0x50() {
    let mut raw = [0xAAAA_AAAA_AAAA_AAAAu64; 12]; // 0x60 bytes
    unsafe { answers::set_buffer_attribute(raw.as_mut_ptr() as *mut u8, 0x8100_0000_2200_0000, 3, 1920, 1080, 0x55, 7, 0x99) };
    let b: Vec<u8> = raw.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut want = [0u8; 0x50];
    let mut put = |o: usize, v: &[u8]| want[o..o + v.len()].copy_from_slice(v);
    put(0x04, &3u32.to_le_bytes()); // tiling
    put(0x08, &0u32.to_le_bytes()); // aspect
    put(0x0C, &1920u32.to_le_bytes()); // width
    put(0x10, &1080u32.to_le_bytes()); // height
    put(0x14, &1920u32.to_le_bytes()); // pitch in pixels = width
    put(0x18, &0x55u64.to_le_bytes()); // option
    put(0x20, &0x8100_0000_2200_0000u64.to_le_bytes()); // pixel format
    put(0x28, &0x99u64.to_le_bytes()); // dcc clear
    put(0x30, &7u32.to_le_bytes()); // dcc control
    assert_eq!(&b[..0x50], &want[..]);
    assert!(b[0x50..].iter().all(|&x| x == 0xAA), "bytes past the block are untouched");
    // What the registration reads back.
    let a = unsafe { read_attr(raw.as_ptr() as *const u8) };
    assert_eq!((a.tiling, a.aspect, a.width, a.height, a.pitch, a.option, a.pixel_format, a.dcc_control), (3, 0, 1920, 1080, 1920, 0x55, 0x8100_0000_2200_0000, 7));
    // The null call increments the same process-wide counter the error test measures.
    let _counter = PORT_LOCK.lock();
    unsafe { answers::set_buffer_attribute(std::ptr::null_mut(), 0, 0, 0, 0, 0, 0, 0) };
}

#[test]
fn register_buffers_reads_32_byte_stride_and_sets_slots() {
    let _f = open();
    let attr = attr_block(1920, 1080);
    let before = all_counts();
    assert_eq!(reg_bufs(2, 3, &[0x1000, 0x2000, 0x3000], &attr), 0);
    port(1, |p| {
        for (slot, addr) in [(3usize, 0x1000u64), (4, 0x2000), (5, 0x3000)] {
            let b = p.buffers[slot].unwrap();
            assert_eq!((b.addr, b.metadata, b.set), (addr, 0, 2), "slot {slot}");
        }
        assert!(p.buffers.iter().enumerate().all(|(i, b)| (3..6).contains(&i) || b.is_none()));
        let a = p.sets[2].unwrap();
        assert_eq!((a.width, a.height, a.pitch, a.pixel_format), (1920, 1080, 1920, SDR_WORD));
        assert!(p.sets.iter().enumerate().all(|(i, s)| i == 2 || s.is_none()));
    })
    .unwrap();
    // The title's own registration (nothing seen outside it) counts nothing.
    assert_eq!(all_counts(), before);
    // A second registration of one slot replaces that slot and nothing else.
    assert_eq!(reg_bufs(2, 4, &[0x9000], &attr_block(3840, 2160)), 0);
    port(1, |p| {
        assert_eq!(p.buffers[3].unwrap().addr, 0x1000);
        assert_eq!(p.buffers[4].unwrap().addr, 0x9000);
        assert_eq!(p.buffers[5].unwrap().addr, 0x3000);
        assert_eq!(p.sets[2].unwrap().width, 3840);
    })
    .unwrap();
    // The full range 0..16 in one call.
    let all: Vec<u64> = (0..16).map(|i| 0x10_0000 + i * 0x1000).collect();
    assert_eq!(reg_bufs(0, 0, &all, &attr), 0);
    assert_eq!(port(1, |p| p.buffers[15].unwrap().addr), Ok(0x10_F000));
}

#[test]
fn submit_change_replaces_set_at_once() {
    let _f = open();
    assert_eq!(reg_bufs(1, 0, &[0x1000, 0x2000], &attr_block(1920, 1080)), 0);
    let bigger = attr_block(3840, 2160);
    let before = all_counts();
    assert_eq!(unsafe { answers::submit_change_attribute(1, 1, bigger.as_ptr() as *const u8, 0) }, 0);
    // The set's attribute is replaced at once; the buffers keep their slots and set.
    let (b, a) = display_buffer(0).unwrap();
    assert_eq!((b.addr, b.set, a.width, a.height, a.pitch), (0x1000, 1, 3840, 2160, 3840));
    assert_eq!(display_buffer(1).unwrap().1.width, 3840);
    assert_eq!(all_counts(), before);
    // A set nobody registered is answered 0 as before and counted.
    let n0 = arg(ArgCase::ChangeSetNotRegistered);
    assert_eq!(unsafe { answers::submit_change_attribute(1, 5, bigger.as_ptr() as *const u8, 0) }, 0);
    assert_eq!(arg(ArgCase::ChangeSetNotRegistered) - n0, 1);
    // Refusals change nothing.
    let snapshot = buffers_debug();
    let (null0, range0, h0) = (arg(ArgCase::ChangeAttrNull), arg(ArgCase::ChangeSetRange), arg(ArgCase::HandleSubmitChange));
    assert_eq!(unsafe { answers::submit_change_attribute(1, 1, std::ptr::null(), 0) }, ERR_INVALID_ADDRESS);
    assert_eq!(unsafe { answers::submit_change_attribute(1, 16, bigger.as_ptr() as *const u8, 0) }, ERR_INVALID_INDEX);
    assert_eq!(unsafe { answers::submit_change_attribute(1, -1, bigger.as_ptr() as *const u8, 0) }, ERR_INVALID_INDEX);
    assert_eq!(unsafe { answers::submit_change_attribute(2, 1, bigger.as_ptr() as *const u8, 0) }, ERR_INVALID_HANDLE);
    assert_eq!((arg(ArgCase::ChangeAttrNull) - null0, arg(ArgCase::ChangeSetRange) - range0, arg(ArgCase::HandleSubmitChange) - h0), (1, 2, 1));
    assert_eq!(buffers_debug(), snapshot);
}

#[test]
fn unregister_clears_set_and_slots_and_pending_flip_gets_no_display_buffer() {
    let _f = open();
    assert_eq!(reg_bufs(0, 0, &[0x1000, 0x2000], &attr_block(1920, 1080)), 0);
    assert_eq!(reg_bufs(1, 2, &[0x3000], &attr_block(3840, 2160)), 0);
    assert_eq!(submit_flip(1, 0, 0), 0); // a flip naming slot 0 is pending
    assert_eq!(answers::unregister_buffers(1, 0), 0);
    port(1, |p| {
        assert!(p.sets[0].is_none() && p.buffers[0].is_none() && p.buffers[1].is_none());
        // The other set keeps its attribute and slot.
        assert!(p.sets[1].is_some() && p.buffers[2].is_some_and(|b| b.addr == 0x3000));
        // The pending flip still names slot 0: the thread's `buffers[index]` gives no buffer to show.
        let f = p.pending.front().unwrap();
        assert_eq!(f.index, 0);
        assert!(p.buffers[f.index as usize].is_none());
    })
    .unwrap();
    assert!(display_buffer(0).is_none() && display_buffer(1).is_none());
    assert!(display_buffer(2).is_some());
    // A new flip of a cleared slot is refused as before.
    assert_eq!(submit_flip(1, 0, 0), ERR_INVALID_INDEX);
    // An unregistered set again, or one that was never registered: 0 and no change.
    let snapshot = buffers_debug();
    assert_eq!(answers::unregister_buffers(1, 0), 0);
    assert_eq!(answers::unregister_buffers(1, 9), 0);
    assert_eq!(buffers_debug(), snapshot);
    // Refusals.
    let (r0, h0) = (arg(ArgCase::UnregisterSetRange), arg(ArgCase::HandleUnregister));
    assert_eq!(answers::unregister_buffers(1, 16), ERR_INVALID_INDEX);
    assert_eq!(answers::unregister_buffers(1, -1), ERR_INVALID_INDEX);
    assert_eq!(answers::unregister_buffers(3, 1), ERR_INVALID_HANDLE);
    assert_eq!((arg(ArgCase::UnregisterSetRange) - r0, arg(ArgCase::HandleUnregister) - h0), (2, 1));
    assert_eq!(buffers_debug(), snapshot);
}

// ---------------------------------------------------------------------------------------------
// Flip pending, vblank
// ---------------------------------------------------------------------------------------------

#[test]
fn is_flip_pending_returns_queue_length() {
    let _f = open();
    assert_eq!(reg_bufs(0, 0, &[0x1000], &attr_block(1920, 1080)), 0);
    assert_eq!(answers::is_flip_pending(1), 0);
    for n in 1..=3 {
        assert_eq!(submit_flip(1, 0, 0), 0);
        assert_eq!(answers::is_flip_pending(1), n);
    }
    // A flip reserved for GPU work counts at once; a shown flip leaves the count.
    let ticket = reserve_flip(1, 0, 0).unwrap();
    assert_eq!(answers::is_flip_pending(1), 4);
    port(1, |p| {
        p.pending.pop_front();
    })
    .unwrap();
    assert_eq!(answers::is_flip_pending(1), 3);
    commit_flip(ticket);
    assert_eq!(answers::is_flip_pending(1), 3); // ready or not, it is queued
    let h0 = arg(ArgCase::HandleIsFlipPending);
    assert_eq!(answers::is_flip_pending(2), ERR_INVALID_HANDLE);
    assert_eq!(arg(ArgCase::HandleIsFlipPending) - h0, 1);
}

#[test]
fn wait_vblank_wakes_on_a_made_up_tick() {
    let _f = open();
    let (tx, rx) = std::sync::mpsc::channel();
    let t = std::thread::spawn(move || tx.send(answers::wait_vblank(1)).unwrap());
    let tick = |count: bool| {
        let mut g = PORT.lock();
        if count {
            g.as_mut().unwrap().vblanks += 1;
        }
        VBLANK_CV.notify_all();
    };
    std::thread::sleep(Duration::from_millis(150));
    assert!(rx.try_recv().is_err(), "blocked until a tick");
    tick(false); // a wake without a new vblank count keeps it waiting
    std::thread::sleep(Duration::from_millis(150));
    assert!(rx.try_recv().is_err(), "a wake without a vblank does not end the wait");
    tick(true);
    assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(0));
    t.join().unwrap();
    // Without a notify the 50 ms re-check still sees the new count.
    let (tx, rx) = std::sync::mpsc::channel();
    let t = std::thread::spawn(move || tx.send(answers::wait_vblank(1)).unwrap());
    std::thread::sleep(Duration::from_millis(150));
    PORT.lock().as_mut().unwrap().vblanks += 1;
    assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(0));
    t.join().unwrap();
    // Another handle and a closed port.
    let (h0, n0) = (arg(ArgCase::HandleWaitVblank), arg(ArgCase::WaitVblankNoPort));
    assert_eq!(answers::wait_vblank(2), ERR_INVALID_HANDLE);
    *PORT.lock() = None;
    assert_eq!(answers::wait_vblank(1), ERR_INVALID_HANDLE);
    assert_eq!((arg(ArgCase::HandleWaitVblank) - h0, arg(ArgCase::WaitVblankNoPort) - n0), (1, 1));
}

// ---------------------------------------------------------------------------------------------
// The registry, LiveHost, the counted refusals
// ---------------------------------------------------------------------------------------------

/// The names the eboot imports from libSceVideoOut (FACTS.md item 1 of the flip facts: SubmitFlip, Open,
/// SetFlipRate, SetBufferAttribute2, RegisterBuffers2, SubmitChangeBufferAttribute2, UnregisterBuffers,
/// IsFlipPending, WaitVblank, GetOutputStatus, SetWindowModeMargins and the two color calls). Close and
/// GetFlipStatus are registered but not imported.
const IMPORTED: [&str; 13] = [
    "sceVideoOutOpen",
    "sceVideoOutSetFlipRate",
    "sceVideoOutColorSettingsSetGamma_",
    "sceVideoOutAdjustColor_",
    "sceVideoOutGetOutputStatus",
    "sceVideoOutSetBufferAttribute2",
    "sceVideoOutRegisterBuffers2",
    "sceVideoOutSubmitChangeBufferAttribute2",
    "sceVideoOutUnregisterBuffers",
    "sceVideoOutSubmitFlip",
    "sceVideoOutIsFlipPending",
    "sceVideoOutWaitVblank",
    "sceVideoOutSetWindowModeMargins",
];

#[test]
fn every_imported_name_resolves_in_the_registry() {
    // The NID of the one import whose NID the facts name (U46NwOiJpys for SubmitFlip).
    assert_eq!(sce_elf::nid::nid_for_name("sceVideoOutSubmitFlip"), "U46NwOiJpys");
    let mut own = Registry::default();
    register(&mut own);
    let mut libs = Registry::default();
    crate::hle::libs::register(&mut libs);
    for reg in [&own, &libs] {
        for name in IMPORTED {
            let e = reg.lookup("libSceVideoOut", &sce_elf::nid::nid_for_name(name)).unwrap_or_else(|| panic!("{name} does not resolve"));
            assert_eq!(e.name, name);
            assert!(e.addr != 0 && !e.is_data);
        }
    }
    // The 15 registered names are the 13 imported plus Close and GetFlipStatus.
    let names: Vec<_> = own.by_lib["libSceVideoOut"].values().map(|e| e.name.as_str()).collect();
    assert_eq!(names.len(), 15);
    for n in ["sceVideoOutClose", "sceVideoOutGetFlipStatus"] {
        assert!(names.contains(&n) && !IMPORTED.contains(&n));
    }
}

#[test]
fn livehost_flip_and_display_read_the_registered_buffer() {
    let _f = open();
    let host = LiveHost::new();
    assert_eq!(reg_bufs(0, 0, &[0x10_17F0_0000, 0x10_19F0_0000], &attr_block(1920, 1080)), 0);
    let want = |ord, addr, w, h| FlipInfo { display_ordinal: ord, address: addr, width: w, height: h, pitch: w, pixel_format: SDR_WORD };
    // The flip names the registered buffer, its set's size and format; the ordinal is the receipt's.
    assert_eq!(host.flip(1, 0, 0), Ok(want(1, 0x10_17F0_0000, 1920, 1080)));
    assert_eq!(host.flip(1, 1, 0), Ok(want(2, 0x10_19F0_0000, 1920, 1080)));
    assert!(host.display_busy(1, 0) && host.display_busy(1, 1) && !host.display_busy(1, 2));
    // After the set changes size, the next flip reads the new size.
    let bigger = attr_block(3840, 2160);
    assert_eq!(unsafe { answers::submit_change_attribute(1, 0, bigger.as_ptr() as *const u8, 0) }, 0);
    assert_eq!(host.flip(1, 0, 0), Ok(want(3, 0x10_17F0_0000, 3840, 2160)));
    // A blank flip (index -1) names no buffer.
    assert_eq!(host.flip(1, -1, 0), Ok(FlipInfo { display_ordinal: 4, ..Default::default() }));
    // A slot that is not registered, and another handle, are refused and queue nothing.
    assert_eq!(host.flip(1, 5, 0), Err(ERR_INVALID_INDEX));
    assert_eq!(host.flip(2, 0, 0), Err(ERR_INVALID_HANDLE));
    assert_eq!(flips_pending(), 4);
    // After the set is unregistered a flip of its slot is refused.
    assert_eq!(answers::unregister_buffers(1, 0), 0);
    assert_eq!(host.flip(1, 0, 0), Err(ERR_INVALID_INDEX));
    assert_eq!(flips_pending(), 4);
}

/// One refused row: the case, a call that raises it (with a port open and set 0 registered), the answer it keeps.
type Row = (ArgCase, Box<dyn Fn() -> i32>, i32);

fn refused_rows() -> Vec<Row> {
    use ArgCase::*;
    let attr = attr_block(1920, 1080);
    let attr_p = attr.as_ptr() as usize;
    let bufs = entries(&[0x1000]);
    let bufs_p = bufs.as_ptr() as usize;
    std::mem::forget(bufs); // addresses stay valid for the boxed rows
    let reg = move |set, start, num, category, option, h, null_bufs: bool, null_attr: bool| -> i32 {
        unsafe {
            answers::register_buffers(
                h,
                set,
                start,
                if null_bufs { std::ptr::null() } else { bufs_p as *const u64 },
                num,
                if null_attr { std::ptr::null() } else { attr_p as *const u8 },
                category,
                option,
            )
        }
    };
    let odd_attr = move |f: fn(&mut [u64; 12])| -> i32 {
        let mut a = attr_block(1920, 1080);
        f(&mut a);
        unsafe { answers::submit_change_attribute(1, 0, a.as_ptr() as *const u8, 0) }
    };
    let with_float = |v: f32, h: i32| -> i32 { unsafe { answers::adjust_color(h, &v) } };
    let status = |h: i32, null: bool| -> i32 {
        let mut b = [0u8; 0x90];
        unsafe { answers::output_status(h, if null { std::ptr::null_mut() } else { b.as_mut_ptr() }, RANGE_SDR) }
    };
    let flip_status = |h: i32, null: bool| -> i32 {
        let mut b = [0u8; 0x90];
        unsafe { answers::get_flip_status(h, if null { std::ptr::null_mut() } else { b.as_mut_ptr() }) }
    };
    let flipped = |h: i32, idx: i32, mode: u32| move || answers::submit_flip_call(h, idx, mode, 0);
    vec![
        (OpenBusNotZero, Box::new(|| answers::make_port(2).err().unwrap()), ERR_INVALID_VALUE),
        (OpenSecondPort, Box::new(|| answers::make_port(0).err().unwrap()), ERR_RESOURCE_BUSY),
        (CloseCalled, Box::new(|| answers::close(1)), 0),
        (HandleClose, Box::new(|| answers::close(2)), ERR_INVALID_HANDLE),
        (HandleSetFlipRate, Box::new(|| answers::set_flip_rate(2, 0)), ERR_INVALID_HANDLE),
        (FlipRateOutOfRange, Box::new(|| answers::set_flip_rate(1, 9)), 0),
        (FlipRateUnseen, Box::new(|| answers::set_flip_rate(1, 1)), 0),
        (GammaSettingsNull, Box::new(|| unsafe { answers::set_gamma(std::ptr::null_mut(), 1.0) }), ERR_INVALID_ADDRESS),
        (GammaOutOfRange, Box::new(|| { let mut x = 0.0f32; unsafe { answers::set_gamma(&mut x, 5.0) } }), ERR_INVALID_VALUE),
        (AdjustColorSettingsNull, Box::new(|| unsafe { answers::adjust_color(1, std::ptr::null()) }), ERR_INVALID_ADDRESS),
        (HandleAdjustColor, Box::new(move || with_float(1.0, 2)), ERR_INVALID_HANDLE),
        (OutputStatusNull, Box::new(move || status(1, true)), ERR_INVALID_ADDRESS),
        (HandleGetOutputStatus, Box::new(move || status(2, false)), ERR_INVALID_HANDLE),
        (SetAttrNull, Box::new(|| { unsafe { answers::set_buffer_attribute(std::ptr::null_mut(), SDR_WORD, 0, 1920, 1080, 0, 0, 0) }; 0 }), 0),
        (RegisterNullBuffers, Box::new(move || reg(0, 0, 1, 0, 0, 1, true, false)), ERR_INVALID_ADDRESS),
        (RegisterIndexRange, Box::new(move || reg(16, 0, 1, 0, 0, 1, false, false)), ERR_INVALID_INDEX),
        (HandleRegisterBuffers, Box::new(move || reg(0, 0, 1, 0, 0, 2, false, false)), ERR_INVALID_HANDLE),
        (RegisterCategoryNonzero, Box::new(move || reg(0, 0, 1, 1, 0, 1, false, false)), 0),
        (RegisterOptionNonzero, Box::new(move || reg(0, 0, 1, 0, 1, 1, false, false)), 0),
        (RegisterMetadataNonzero, Box::new(|| {
            let e = [0x1000u64, 0x77, 0, 0];
            let a = attr_block(1920, 1080);
            unsafe { answers::register_buffers(1, 0, 0, e.as_ptr(), 1, a.as_ptr() as *const u8, 0, 0) }
        }), 0),
        (AttrTilingNonzero, Box::new(move || odd_attr(|a| a[0] = 3 << 32)), 0),
        (AttrAspectNonzero, Box::new(move || odd_attr(|a| a[1] = 1)), 0),
        (AttrPitchNotWidth, Box::new(move || odd_attr(|a| a[2] = (a[2] & 0xFFFF_FFFF) | (2048u64 << 32))), 0),
        (AttrOptionNonzero, Box::new(move || odd_attr(|a| a[3] = 4)), 0),
        (AttrDccNonzero, Box::new(move || odd_attr(|a| a[6] = 9)), 0),
        (ChangeAttrNull, Box::new(|| unsafe { answers::submit_change_attribute(1, 0, std::ptr::null(), 0) }), ERR_INVALID_ADDRESS),
        (ChangeSetRange, Box::new(move || unsafe { answers::submit_change_attribute(1, 16, attr_p as *const u8, 0) }), ERR_INVALID_INDEX),
        (ChangeSetNotRegistered, Box::new(move || unsafe { answers::submit_change_attribute(1, 8, attr_p as *const u8, 0) }), 0),
        (HandleSubmitChange, Box::new(move || unsafe { answers::submit_change_attribute(2, 0, attr_p as *const u8, 0) }), ERR_INVALID_HANDLE),
        (UnregisterSetRange, Box::new(|| answers::unregister_buffers(1, 16)), ERR_INVALID_INDEX),
        (HandleUnregister, Box::new(|| answers::unregister_buffers(2, 0)), ERR_INVALID_HANDLE),
        (SubmitFlipModeOutsideSdk, Box::new(flipped(1, -1, 0)), 0),
        (SubmitFlipRefused, Box::new(flipped(1, 15, 1)), ERR_INVALID_INDEX),
        (HandleIsFlipPending, Box::new(|| answers::is_flip_pending(2)), ERR_INVALID_HANDLE),
        (HandleWaitVblank, Box::new(|| answers::wait_vblank(2)), ERR_INVALID_HANDLE),
        (WaitVblankNoPort, Box::new(|| {
            // (Taken out and put back: the other rows run with the port open.)
            let saved = PORT.lock().take();
            let r = answers::wait_vblank(1);
            *PORT.lock() = saved;
            r
        }), ERR_INVALID_HANDLE),
        (FlipStatusCalled, Box::new(move || flip_status(1, false)), 0),
        (FlipStatusNull, Box::new(move || flip_status(1, true)), ERR_INVALID_ADDRESS),
        (HandleGetFlipStatus, Box::new(move || flip_status(2, false)), ERR_INVALID_HANDLE),
        (HandleSetWindowModeMargins, Box::new(|| answers::set_window_mode_margins(2, 108, 108)), ERR_INVALID_HANDLE),
    ]
}

#[test]
fn every_argument_error_is_counted_by_name() {
    let _f = open();
    assert_eq!(reg_bufs(0, 0, &[0x1000], &attr_block(1920, 1080)), 0);
    let rows = refused_rows();
    // One row for every case there is.
    for c in ArgCase::ALL {
        assert_eq!(rows.iter().filter(|r| r.0 == *c).count(), 1, "{c:?} needs exactly one row");
    }
    assert_eq!(rows.len(), ArgCase::ALL.len());
    for (case, call, answer) in rows {
        let before = arg(case);
        // (The row's own call may raise more than its case, never fewer.)
        assert_eq!(call(), answer, "{case:?}: the answer is unchanged");
        assert_eq!(arg(case) - before, 1, "{case:?} is counted once, by name: {}", case.text());
    }
    // The title's own calls count nothing (must-change-nothing).
    let before = all_counts();
    let attr = attr_block(3840, 2160);
    assert_eq!(answers::set_flip_rate(1, 0), 0);
    assert_eq!(unsafe { answers::adjust_color(1, &1.0f32) }, 0);
    let mut st = [0u8; 0x30];
    assert_eq!(unsafe { answers::output_status(1, st.as_mut_ptr(), RANGE_SDR) }, 0);
    assert_eq!(reg_bufs(0, 0, &[0x2000, 0x3000], &attr), 0);
    assert_eq!(answers::submit_flip_call(1, -1, 1, 0), 0);
    assert_eq!(answers::is_flip_pending(1), port(1, |p| p.pending.len() as i32).unwrap());
    assert_eq!(answers::unregister_buffers(1, 0), 0);
    assert_eq!(all_counts(), before);
    // Every case has a text and a distinct one.
    let mut texts: Vec<_> = ArgCase::ALL.iter().map(|c| c.text()).collect();
    texts.sort();
    texts.dedup();
    assert_eq!(texts.len(), ArgCase::ALL.len());
}

#[test]
fn a_slot_range_that_overflows_is_a_range_error() {
    let _f = open();
    let attr = attr_block(1920, 1080);
    let before = arg(ArgCase::RegisterIndexRange);
    // start + num would overflow i32: a panic in a debug build, a wrap to a negative (passing the check) in release.
    assert_eq!(reg_bufs(0, i32::MAX, &[0x1000], &attr), ERR_INVALID_INDEX);
    assert_eq!(arg(ArgCase::RegisterIndexRange) - before, 1);
}

#[test]
fn hdr_setting_automatic_by_default_reports_hdr_only_with_windows_hdr_on_and_hdr10_offered_and_off_reports_sdr() {
    use ash::vk;
    let sdr_only = [vk::ColorSpaceKHR::SRGB_NONLINEAR];
    let with_scrgb = [vk::ColorSpaceKHR::SRGB_NONLINEAR, vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT];
    let with_hdr = [vk::ColorSpaceKHR::SRGB_NONLINEAR, vk::ColorSpaceKHR::HDR10_ST2084_EXT];
    // Automatic is the default (nothing stored), Off is stored 1.
    let automatic = crate::pcsettings::hdr_allowed_for(None);
    let off = crate::pcsettings::hdr_allowed_for(Some(1));
    assert!(automatic && !off);
    // Off reports SDR on every made-up display state and device report.
    for offered in [&with_hdr[..], &sdr_only[..], &with_scrgb[..], &[][..]] {
        for monitor in [Some(true), Some(false), None] {
            let r = range::reported_range(None, off, monitor, range::hdr_transfer_proven_on(offered));
            assert_eq!((r.range, r.hdr_withheld), (RANGE_SDR, false), "Off {monitor:?}");
        }
    }
    // Automatic: HDR only with Windows' HDR on and the device offering HDR10.
    for (offered, monitor, want) in [
        (&with_hdr[..], Some(true), RANGE_HDR),
        (&with_hdr[..], Some(false), RANGE_SDR),
        (&with_hdr[..], None, RANGE_SDR),
        (&sdr_only[..], Some(true), RANGE_SDR),
        (&with_scrgb[..], Some(true), RANGE_SDR),
        (&[][..], Some(true), RANGE_SDR),
    ] {
        let r = range::reported_range(None, automatic, monitor, range::hdr_transfer_proven_on(offered));
        assert_eq!(r.range, want, "Automatic {offered:?} {monitor:?}");
    }
}
