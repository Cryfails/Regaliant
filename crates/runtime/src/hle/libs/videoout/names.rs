//! The named refusals of the video-out HLE (owner G378): every argument error the HLE returns, and
//! every call or value the title was never seen to make, is counted here by a stable name and
//! logged once with its values. The answer the caller gets is unchanged (the old core does not
//! change). One table, one relaxed add per refused call; an accepted call that makes none of these
//! only runs the comparisons it already ran (a refused value is one more integer compare).
//!
//! Sources of "never seen": the title imports 12 VideoOut names and neither Close nor
//! GetFlipStatus is one of them (FACTS.md item 1); every other row is the saved logs of 452 boots
//! (Open -> 1 once, SetFlipRate(0), AdjustColor gamma 1, 1802 RegisterBuffers2 lines with set 0,
//! start 0, num 2, category 0, tiling 0, pitch equal to the width, option 0, dcc 0, metadata 0,
//! SetWindowModeMargins(108, 108)). No source in the tree defines what a value outside those means,
//! so none is applied or given a meaning here.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

macro_rules! refusals {
    ($( $(#[$m:meta])* $variant:ident = $name:literal ),* $(,)?) => {
        /// One variant per named refusal; `NAMES[v as usize]` is its stable name.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        #[repr(usize)]
        pub(super) enum Refusal { $( $(#[$m])* $variant ),* }
        /// The stable names, in the order of `Refusal`.
        pub(super) const NAMES: &[&str] = &[ $( $name ),* ];
    };
}

refusals! {
    /// Open on a bus other than 0 (L1-vo-0001): answered ERR_INVALID_VALUE.
    OpenBus = "videoout_open_bus_nonzero",
    /// Open while the port is open (L1-vo-0002): answered ERR_RESOURCE_BUSY.
    OpenSecond = "videoout_open_second",
    /// Close of a handle that is not open (L1-vo-0005).
    CloseHandle = "videoout_close_handle_invalid",
    /// Close of the open port (L1-vo-0006): never imported by the title, answered 0.
    CloseCalled = "videoout_close_called",
    /// SetFlipRate on a bad handle (L1-vo-0007).
    FlipRateHandle = "videoout_setfliprate_handle_invalid",
    /// SetFlipRate with a rate outside 0..=2 (L1-vo-0009): clamped as before.
    FlipRateRange = "videoout_setfliprate_rate_out_of_range",
    /// ColorSettingsSetGamma_ with a null settings block (L1-vo-0010).
    SetGammaNull = "videoout_setgamma_settings_null",
    /// ColorSettingsSetGamma_ with a gamma outside 0.1..=2.0 or not a number (L1-vo-0011).
    SetGammaRange = "videoout_setgamma_gamma_out_of_range",
    /// AdjustColor_ with a null settings block (L1-vo-0013).
    AdjustNull = "videoout_adjustcolor_settings_null",
    /// AdjustColor_ on a bad handle (L1-vo-0014).
    AdjustHandle = "videoout_adjustcolor_handle_invalid",
    /// AdjustColor_ with a gamma other than 1 (L1-vo-0015): recorded, not applied.
    GammaNotIdentity = "display_gamma_not_identity",
    /// GetOutputStatus into a null block (L1-vo-0016).
    StatusNull = "videoout_getoutputstatus_status_null",
    /// GetOutputStatus on a bad handle (L1-vo-0017).
    StatusHandle = "videoout_getoutputstatus_handle_invalid",
    /// SetBufferAttribute2 on a null attribute block (L1-vo-0019).
    SetAttrNull = "videoout_setbufferattribute2_attr_null",
    /// RegisterBuffers2 with a null buffer array or attribute (L1-vo-0021).
    RegisterNull = "videoout_registerbuffers2_buffers_or_attr_null",
    /// RegisterBuffers2 with a set outside 0..16 or a slot range outside the 16 slots (L1-vo-0022).
    RegisterRange = "videoout_registerbuffers2_range_invalid",
    /// RegisterBuffers2 on a bad handle (L1-vo-0023).
    RegisterHandle = "videoout_registerbuffers2_handle_invalid",
    /// RegisterBuffers2 with a category other than 0 (L1-vo-0026).
    RegisterCategory = "videoout_registerbuffers2_category_nonzero",
    /// RegisterBuffers2 with an option other than 0 (L1-vo-0026).
    RegisterOption = "videoout_registerbuffers2_option_nonzero",
    /// SubmitChangeBufferAttribute2 with a null attribute (L1-vo-0027).
    ChangeNull = "videoout_submitchangebufferattribute2_attr_null",
    /// SubmitChangeBufferAttribute2 with a set outside 0..16 (L1-vo-0028).
    ChangeSet = "videoout_submitchangebufferattribute2_set_out_of_range",
    /// UnregisterBuffers with a set outside 0..16 (L1-vo-0030).
    UnregisterSet = "videoout_unregisterbuffers_set_out_of_range",
    /// SubmitFlip with a mode other than 1 (L1-vo-0032): the mode is ignored as before.
    FlipMode = "videoout_submitflip_mode_not_1",
    /// IsFlipPending on a bad handle (L1-vo-0034).
    PendingHandle = "videoout_isflippending_handle_invalid",
    /// WaitVblank with a handle other than 1 (L1-vo-0036).
    VblankHandle = "videoout_waitvblank_handle_invalid",
    /// WaitVblank with no port open (L1-vo-0037).
    VblankPort = "videoout_waitvblank_port_missing",
    /// GetFlipStatus into a null block (L1-vo-0039).
    FlipStatusNull = "videoout_getflipstatus_status_null",
    /// GetFlipStatus on a bad handle (L1-vo-0040).
    FlipStatusHandle = "videoout_getflipstatus_handle_invalid",
    /// GetFlipStatus on the open port (L1-vo-0041): never imported by the title, answered as before.
    FlipStatusCalled = "videoout_getflipstatus_called",
    /// SetWindowModeMargins on a bad handle (L1-vo-0042).
    MarginsHandle = "videoout_setwindowmodemargins_handle_invalid",
    /// SetWindowModeMargins on the open port (L1-vo-0043): recorded, not applied.
    MarginsNotApplied = "window_margins_not_applied",
    /// A registered attribute with a tiling other than 0 (L1-vo-0053).
    AttrTiling = "videoout_attr_tiling_nonzero",
    /// A registered attribute with an aspect other than 0 (L1-vo-0054).
    AttrAspect = "videoout_attr_aspect_nonzero",
    /// A registered attribute whose pitch is not its width (L1-vo-0056).
    AttrPitch = "videoout_attr_pitch_not_width",
    /// A registered attribute with an option other than 0 (L1-vo-0057).
    AttrOption = "videoout_attr_option_nonzero",
    /// A registered attribute with a DCC control other than 0 (L1-vo-0059).
    AttrDcc = "videoout_attr_dcc_control_nonzero",
    /// A registered buffer with a metadata address other than 0 (L1-vo-0061).
    BufferMetadata = "videoout_registerbuffers2_metadata_nonzero",
}

#[allow(clippy::declare_interior_mutable_const)]
const ZERO: AtomicU64 = AtomicU64::new(0);
static COUNTS: [AtomicU64; NAMES.len()] = [ZERO; NAMES.len()];

/// Counts a refused call or value: one relaxed add. The first of each name is logged once with
/// `detail` (the values); the format runs only then.
pub(super) fn refuse(r: Refusal, detail: std::fmt::Arguments<'_>) {
    if COUNTS[r as usize].fetch_add(1, Relaxed) == 0 {
        crate::warn!("videoout refusal {}: {detail} (counted by name; the answer is unchanged)", NAMES[r as usize]);
    }
}

/// Every name with its count so far (for a boot-end report).
#[allow(dead_code)]
pub fn refusal_counts() -> Vec<(&'static str, u64)> {
    NAMES.iter().zip(COUNTS.iter()).map(|(n, c)| (*n, c.load(Relaxed))).collect()
}

/// The count of one name (tests).
#[cfg(test)]
pub(super) fn count(r: Refusal) -> u64 {
    COUNTS[r as usize].load(Relaxed)
}

/// One lock for every test of this module that touches the port or the counts.
#[cfg(test)]
pub(super) fn test_lock() -> parking_lot::MutexGuard<'static, ()> {
    static LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());
    LOCK.lock()
}

/// The calls the kept videoout makes into the old core's observation, upscale, capture, timeline,
/// pacing, flight recorder, image probe and image reads (L1-vo-0004, 0097, 0106, 0115), each with
/// the text of the gate that holds it. `old_hooks_source_test` checks, against the source of
/// `videoout.rs`, that each call is within a few lines after its gate and that no other call into
/// those modules exists. The list may only shrink: a call added must be added here and the
/// length below lowered, never raised.
pub(super) const OLD_HOOKS: &[(&str, &str)] = &[
    ("flightrec::flip_queued", "flightrec::on()"),
    ("flightrec::flip_ready", "flightrec::on()"),
    ("flightrec::flip_presented", "flightrec::on() || crate::gpu::flightrec::measurement_on()"),
    ("flightrec::flip_shown", "flightrec::on() || crate::gpu::flightrec::measurement_on()"),
    // The generation counter (L1-vo-0004): read only by the flight recorder and the native pass's observation, so it
    // counts only while those are on; no native decision reads it (`FlipInfo` carries the display ordinal).
    ("NEXT_GENERATION.fetch_add", "native_observe::boot_level() != 0"),
    ("timeline::flipped", "old_core_hooks()"),
    ("upscale::free_retired", "old_core_hooks()"),
    ("capture::note_display_size", "old_core_hooks()"),
    ("images::with(|im| im.probe_used", "old_core_hooks()"),
    ("images::with(|im| im.rendered_at(b.addr, size))", "old_core_hooks()"),
    ("images::with(|im| im.at_base_report", "old_core_hooks()"),
    ("images::with(|im| -> Result<(Vec<u8>", "old_core_hooks()"),
    // Not gated off in a native boot: its consumers (the performance overlay, the hitch census and
    // the frame-time report) are PC features that run there; it is the one entry of the list whose
    // gate is "none", named so the list does not hide it.
    ("pacing::note_flip", "none"),
];
/// The most entries `OLD_HOOKS` may hold (it may only shrink).
pub(super) const OLD_HOOKS_MAX: usize = 13;
