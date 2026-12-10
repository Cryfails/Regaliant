//! The host answers of libSceVideoOut, one function per call the title makes, each proven by a unit test
//! (`tests.rs`). The sysv entry points in `videoout.rs` only pass their arguments here.
//!
//! Where a field's layout comes from: the public headers give the SDK's value sets (shadPS4 `video_out.h`, etaHEN `global.h`) but not
//! the PS5 structures' offsets, so an offset the
//! title does not read back is our own write (the title passes the attribute block from our
//! `sceVideoOutSetBufferAttribute2` straight to our `sceVideoOutRegisterBuffers2`; the registration log
//! lines show the fields read from it), not a meaning. The buffer entry stride of 32 bytes is the one the
//! title fills at eboot+0x90a99b and eboot+0x90a9c6 (FACTS.md item 1 of the flip facts).
//!
//! A value the title was never seen to pass keeps the answer it had and is counted by name (`names.rs`).
//! Cost: a few calls per boot; one relaxed atomic add per refused call; no GPU work.

use super::names::{self, ArgCase, Rule};
use super::range::{output_codes, window_display_mode, RANGE_HDR, RANGE_SDR, REFRESH_CODES, RESOLUTION_1080P, RESOLUTION_2160P};
use super::*;

/// Whether every code of an output status is one the SDK enums name: resolution 1 (1080p) or 2 (2160p), range 1 (SDR) or 2 (HDR) and a
/// refresh code of `range::REFRESH_CODES` (see `range.rs` for the sources). The port computes the codes from the PC output
/// (`range::output_codes`), so this fails only for a `DS_HDR_STATUS` test value.
pub(super) fn output_codes_valid(resolution: u32, range: u32, refresh: u64) -> bool {
    matches!(resolution, RESOLUTION_1080P | RESOLUTION_2160P) && (range == RANGE_SDR || range == RANGE_HDR) && REFRESH_CODES.contains(&refresh)
}

/// The 0x30 byte output status block: {u32 resolution, u32 dynamic range, u64 refresh rate, 0x20 zero bytes}. A code the SDK does not name
/// is the guard `output_code_test_value_invalid` (no block).
pub(super) fn output_status_block(resolution: u32, range: u32, refresh: u64) -> Result<[u8; 0x30], &'static str> {
    if !output_codes_valid(resolution, range, refresh) {
        names::note(Rule::OutputCodeTestValueInvalid, format_args!("resolution code {resolution}, range code {range}, refresh code {refresh}: not SDK codes (resolution 1 or 2, range 1 or 2, refresh 0, 1, 2, 3, 13 or 35)"));
        return Err(names::OUTPUT_CODE_TEST_VALUE_INVALID);
    }
    let mut b = [0u8; 0x30];
    b[0..4].copy_from_slice(&resolution.to_le_bytes());
    b[4..8].copy_from_slice(&range.to_le_bytes());
    b[8..16].copy_from_slice(&refresh.to_le_bytes());
    Ok(b)
}

/// sceVideoOutOpen without the thread: the port, made on the first Open of bus 0.
pub(super) fn make_port(bus: i32) -> Result<(), i32> {
    if bus != 0 {
        return Err(names::refuse(ArgCase::OpenBusNotZero, ERR_INVALID_VALUE));
    }
    let mut g = PORT.lock();
    if g.is_some() {
        return Err(names::refuse(ArgCase::OpenSecondPort, ERR_RESOURCE_BUSY));
    }
    static NEXT_GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let generation = if crate::gpu::native_observe::boot_level() != 0
        || crate::gpu::flightrec::measurement_owned_by(crate::gpu::flightrec::MeasurementOwner::NativePass)
    {
        NEXT_GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    } else {
        0
    };
    *g = Some(Port::new(generation));
    Ok(())
}

pub(super) fn close(h: i32) -> i32 {
    names::count_arg(ArgCase::CloseCalled);
    port(h, |_| 0).unwrap_or_else(|e| names::refuse(ArgCase::HandleClose, e))
}

/// Rate 0 is the only value the title passes (3 calls per boot). Values 1 and 2 are stored as before and
/// counted as unseen; a value outside 0..2 is clamped as before and counted.
pub(super) fn set_flip_rate(h: i32, rate: i32) -> i32 {
    if !(0..=2).contains(&rate) {
        names::count_arg(ArgCase::FlipRateOutOfRange);
    } else if rate != 0 {
        names::count_arg(ArgCase::FlipRateUnseen);
    }
    port(h, |p| {
        p.flip_rate = rate.clamp(0, 2) as u32;
        crate::info!("sceVideoOutSetFlipRate({rate})");
        0
    })
    .unwrap_or_else(|e| names::refuse(ArgCase::HandleSetFlipRate, e))
}

/// Writes the f32 gamma at offset 0 of the settings block (the title passes 1).
pub(super) unsafe fn set_gamma(settings: *mut f32, gamma: f32) -> i32 {
    if settings.is_null() {
        return names::refuse(ArgCase::GammaSettingsNull, ERR_INVALID_ADDRESS);
    }
    if !(0.1..=2.0).contains(&gamma) {
        return names::refuse(ArgCase::GammaOutOfRange, ERR_INVALID_VALUE);
    }
    unsafe { *settings = gamma };
    0
}

/// Records the gamma. Only the identity (1.0, what the title sets in every boot) matches the unprocessed display
/// copy; any other value is counted as `display_gamma_not_identity` and is not applied (no output pass exists).
pub(super) unsafe fn adjust_color(h: i32, settings: *const f32) -> i32 {
    if settings.is_null() {
        return names::refuse(ArgCase::AdjustColorSettingsNull, ERR_INVALID_ADDRESS);
    }
    let gamma = unsafe { *settings };
    port(h, |p| {
        p.gamma = gamma;
        if gamma != 1.0 {
            names::note(Rule::GammaNotIdentity, format_args!("gamma {gamma} is recorded, not applied to the display"));
        }
        crate::info!("sceVideoOutAdjustColor: gamma {gamma} (recorded; not applied to presentation yet)");
        0
    })
    .unwrap_or_else(|e| names::refuse(ArgCase::HandleAdjustColor, e))
}

/// The output status with the dynamic range given (the entry point passes `dynamic_range()`) and the codes of the PC output now (the
/// presenting window's display mode: `range::output_codes`, 1080p at 59.94 Hz where none is known).
pub(super) unsafe fn output_status(h: i32, st: *mut u8, range: u32) -> i32 {
    unsafe { output_status_for(h, st, range, window_display_mode()) }
}

/// [`output_status`] for the PC output `display` (width, height, rate in Hz), `None` when unknown.
pub(super) unsafe fn output_status_for(h: i32, st: *mut u8, range: u32, display: Option<(u32, u32, u32)>) -> i32 {
    if st.is_null() {
        return names::refuse(ArgCase::OutputStatusNull, ERR_INVALID_ADDRESS);
    }
    let (resolution, refresh) = output_codes(display);
    port(h, |_| match output_status_block(resolution, range, refresh) {
        Ok(b) => {
            unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), st, b.len()) };
            0
        }
        Err(_) => ERR_INVALID_VALUE,
    })
    .unwrap_or_else(|e| names::refuse(ArgCase::HandleGetOutputStatus, e))
}

/// The 0x50 byte BufferAttribute2 block (our own write; see the module note): tiling at 0x04, aspect at 0x08
/// (0), width at 0x0C, height at 0x10, pitch in pixels (= width) at 0x14, option at 0x18, pixel format at 0x20,
/// dcc clear at 0x28, dcc control at 0x30; everything else zero.
pub(super) unsafe fn set_buffer_attribute(attr: *mut u8, pixel_format: u64, tiling: u32, width: u32, height: u32, option: u64, dcc_control: u32, dcc_clear: u64) {
    if attr.is_null() {
        names::count_arg(ArgCase::SetAttrNull);
        return;
    }
    unsafe {
        std::ptr::write_bytes(attr, 0, 0x50);
        *(attr.add(0x04) as *mut u32) = tiling;
        *(attr.add(0x08) as *mut u32) = 0; // aspect ratio 16:9
        *(attr.add(0x0C) as *mut u32) = width;
        *(attr.add(0x10) as *mut u32) = height;
        *(attr.add(0x14) as *mut u32) = width; // pitch in pixels
        *(attr.add(0x18) as *mut u64) = option;
        *(attr.add(0x20) as *mut u64) = pixel_format;
        *(attr.add(0x28) as *mut u64) = dcc_clear;
        *(attr.add(0x30) as *mut u32) = dcc_control;
    }
}

/// Counts every field of an attribute the title was never seen to set (each is 0 in all registrations; the
/// pitch equals the width): the answer is unchanged.
fn count_attr_anomalies(a: &BufferAttr) {
    if a.tiling != 0 {
        names::count_arg(ArgCase::AttrTilingNonzero);
    }
    if a.aspect != 0 {
        names::count_arg(ArgCase::AttrAspectNonzero);
    }
    if a.pitch != a.width {
        names::count_arg(ArgCase::AttrPitchNotWidth);
    }
    if a.option != 0 {
        names::count_arg(ArgCase::AttrOptionNonzero);
    }
    if a.dcc_control != 0 {
        names::count_arg(ArgCase::AttrDccNonzero);
    }
}

/// Registers `num` buffers from `bufs` (entries of 32 bytes: {data, metadata, reserved[2]}) at slots
/// `start..start+num` of `set`, with the set's attribute.
pub(super) unsafe fn register_buffers(h: i32, set: i32, start: i32, bufs: *const u64, num: i32, attr: *const u8, category: i32, option: u64) -> i32 {
    if bufs.is_null() || attr.is_null() {
        return names::refuse(ArgCase::RegisterNullBuffers, ERR_INVALID_ADDRESS);
    }
    if !(0..16).contains(&set) || start < 0 || num <= 0 || start.saturating_add(num) > 16 {
        return names::refuse(ArgCase::RegisterIndexRange, ERR_INVALID_INDEX);
    }
    let a = unsafe { read_attr(attr) };
    port(h, |p| {
        count_attr_anomalies(&a);
        if category != 0 {
            names::count_arg(ArgCase::RegisterCategoryNonzero);
        }
        if option != 0 {
            names::count_arg(ArgCase::RegisterOptionNonzero);
        }
        p.sets[set as usize] = Some(a);
        let mut addrs = Vec::new();
        for i in 0..num as usize {
            // SceVideoOutBuffers entries: {data, metadata, reserved[2]}
            // (32 bytes; the title fills them at eboot+0x90a99b/0x90a9c6).
            let data = unsafe { *bufs.add(i * 4) };
            let meta = unsafe { *bufs.add(i * 4 + 1) };
            if meta != 0 {
                names::count_arg(ArgCase::RegisterMetadataNonzero);
            }
            p.buffers[start as usize + i] = Some(DisplayBuffer { addr: data, metadata: meta, set });
            addrs.push((data, meta));
        }
        crate::info!(
            "sceVideoOutRegisterBuffers2 set {set} [{start}..{}) {}x{} pitch {} format {:#x} tiling {} option {:#x} dcc {:#x} category {category} buffers {:x?}",
            start + num, a.width, a.height, a.pitch, a.pixel_format, a.tiling, a.option, a.dcc_control, addrs
        );
        0
    })
    .unwrap_or_else(|e| names::refuse(ArgCase::HandleRegisterBuffers, e))
}

/// Replaces the attribute of `set` at once; the buffers of the set keep their slots.
pub(super) unsafe fn submit_change_attribute(h: i32, set: i32, attr: *const u8, option: u64) -> i32 {
    if attr.is_null() {
        return names::refuse(ArgCase::ChangeAttrNull, ERR_INVALID_ADDRESS);
    }
    if !(0..16).contains(&set) {
        return names::refuse(ArgCase::ChangeSetRange, ERR_INVALID_INDEX);
    }
    let a = unsafe { read_attr(attr) };
    port(h, |p| {
        count_attr_anomalies(&a);
        if option != 0 {
            names::count_arg(ArgCase::AttrOptionNonzero);
        }
        if p.sets[set as usize].is_none() {
            names::count_arg(ArgCase::ChangeSetNotRegistered);
        }
        p.sets[set as usize] = Some(a);
        crate::info!("sceVideoOutSubmitChangeBufferAttribute2 set {set}: {}x{} format {:#x}", a.width, a.height, a.pixel_format);
        0
    })
    .unwrap_or_else(|e| names::refuse(ArgCase::HandleSubmitChange, e))
}

/// Clears the attribute and every buffer slot of `set`. A flip still pending for a cleared slot is then shown as
/// no buffer (`display_buffer` is None; the thread's `buffers[index]` is None).
pub(super) fn unregister_buffers(h: i32, set: i32) -> i32 {
    if !(0..16).contains(&set) {
        return names::refuse(ArgCase::UnregisterSetRange, ERR_INVALID_INDEX);
    }
    port(h, |p| {
        p.sets[set as usize] = None;
        for b in p.buffers.iter_mut() {
            if b.is_some_and(|x| x.set == set) {
                *b = None;
            }
        }
        0
    })
    .unwrap_or_else(|e| names::refuse(ArgCase::HandleUnregister, e))
}

/// The CPU flip: mode 1 (vsync) at both call sites of the title (FACTS.md item 1). The SDK's other flip modes (etaHEN `global.h`
/// `SceVideoOutFlipMode`: ASAP 2, WINDOW 3, VSYNC_MULTI 4) are counted `flip_mode_follows_pc_vsync`: the PC VSync setting decides whether
/// a flip tears, so the flip is queued as every flip is. A value outside 1..4 (SLAVE 8 and MASTER 9 have no stated meaning) is counted
/// under `videoout_arg_refused` and flips as vsync.
pub(super) fn submit_flip_call(h: i32, index: i32, mode: u32, arg: i64) -> i32 {
    match mode {
        1 => {}
        2..=4 => names::note(Rule::FlipModeFollowsPcVsync, format_args!("sceVideoOutSubmitFlip mode {mode}: the PC VSync setting decides tearing")),
        _ => names::count_arg(ArgCase::SubmitFlipModeOutsideSdk),
    }
    let r = submit_flip(h, index, arg);
    if r != 0 {
        names::count_arg(ArgCase::SubmitFlipRefused);
    }
    r
}

/// The number of flips queued and not shown.
pub(super) fn is_flip_pending(h: i32) -> i32 {
    let _c = crate::hle::waitcensus::scope(crate::gpu::flightrec::GK_FLIP, || "flip pending poll".into(), 0);
    port(h, |p| p.pending.len() as i32).unwrap_or_else(|e| names::refuse(ArgCase::HandleIsFlipPending, e))
}

/// Blocks until the vblank count changes: the vblank thread's tick notifies `VBLANK_CV`; a waiter also
/// re-checks every 50 ms.
pub(super) fn wait_vblank(h: i32) -> i32 {
    if h != 1 {
        return names::refuse(ArgCase::HandleWaitVblank, ERR_INVALID_HANDLE);
    }
    let _c = crate::hle::waitcensus::scope(crate::gpu::flightrec::GK_FLIP, || "wait vblank".into(), 0);
    let mut g = PORT.lock();
    let Some(start) = g.as_ref().map(|p| p.vblanks) else { return names::refuse(ArgCase::WaitVblankNoPort, ERR_INVALID_HANDLE) };
    while g.as_ref().is_some_and(|p| p.vblanks == start) {
        VBLANK_CV.wait_for(&mut g, Duration::from_millis(50));
    }
    0
}

/// Not imported by the title; counted if ever called, the answer unchanged.
pub(super) unsafe fn get_flip_status(h: i32, st: *mut u8) -> i32 {
    names::count_arg(ArgCase::FlipStatusCalled);
    if st.is_null() {
        return names::refuse(ArgCase::FlipStatusNull, ERR_INVALID_ADDRESS);
    }
    let _c = crate::hle::waitcensus::scope(crate::gpu::flightrec::GK_FLIP, || "flip status poll".into(), 0);
    port(h, |p| {
        unsafe {
            std::ptr::write_bytes(st, 0, 0x88);
            *(st as *mut u64) = p.count;
            *(st.add(0x08) as *mut u64) = p.process_time;
            *(st.add(0x18) as *mut i64) = p.flip_arg;
            *(st.add(0x28) as *mut u64) = p.tsc;
            *(st.add(0x30) as *mut i32) = 0; // gcQueueNum
            *(st.add(0x34) as *mut i32) = p.pending.len() as i32;
            *(st.add(0x38) as *mut i32) = p.current;
            *(st.add(0x40) as *mut u64) = p.submit_tsc;
        }
        0
    })
    .unwrap_or_else(|e| names::refuse(ArgCase::HandleGetFlipStatus, e))
}

/// The title passes top 108 and bottom 108 (10% of 1080) in every boot. Source: etaHEN `Source Code/include/global.h`,
/// `SCE_VIDEO_OUT_FLIP_MODE_WINDOW = 3` is "similar to vsync but may flip on some windows at the top and the bottom of the display": the
/// margins bound those tear windows, and only for that flip mode. The title flips in mode 1 and a PC swapchain has no scanline windows, so
/// every call is recorded and counted `window_margins_flip_window_only`; no picture changes.
pub(super) fn set_window_mode_margins(h: i32, top: i32, bottom: i32) -> i32 {
    port(h, |_| {
        names::note(Rule::MarginsFlipWindowOnly, format_args!("top {top}, bottom {bottom}: recorded; the margins only bound tear windows of flip mode 3, no picture change"));
        crate::info!("sceVideoOutSetWindowModeMargins(top {top}, bottom {bottom}) (recorded)");
        0
    })
    .unwrap_or_else(|e| names::refuse(ArgCase::HandleSetWindowModeMargins, e))
}
