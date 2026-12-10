//! The named refusals of the libSceVideoOut host answers and their counts.
//!
//! A call whose argument or value the title was never seen to pass (and one the source defines no meaning
//! for) keeps the answer it had and is counted by name: `videoout_arg_refused` with its case, and the
//! rules `display_gamma_not_identity`, `window_margins_not_applied`, `output_code_unproven` and
//! `hdr_not_offered_to_title`. Cost: one relaxed atomic add per refused call (the title makes a few video-out
//! calls per boot; `IsFlipPending` and `WaitVblank` are polled only at mode changes); the first count of each
//! case writes one log line. No GPU work.

use std::sync::atomic::{AtomicU64, Ordering};

pub const VIDEOOUT_ARG_REFUSED: &str = "videoout_arg_refused";
pub const DISPLAY_GAMMA_NOT_IDENTITY: &str = "display_gamma_not_identity";
pub const WINDOW_MARGINS_NOT_APPLIED: &str = "window_margins_not_applied";
pub const OUTPUT_CODE_UNPROVEN: &str = "output_code_unproven";
pub const HDR_NOT_OFFERED_TO_TITLE: &str = "hdr_not_offered_to_title";

macro_rules! arg_cases {
    ($($variant:ident => $text:literal,)*) => {
        /// One argument or value of a video-out call that is counted under `videoout_arg_refused`.
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum ArgCase { $($variant,)* }
        impl ArgCase {
            pub const ALL: &'static [ArgCase] = &[$(ArgCase::$variant,)*];
            pub const fn text(self) -> &'static str {
                match self { $(ArgCase::$variant => $text,)* }
            }
        }
    };
}

arg_cases! {
    OpenBusNotZero => "sceVideoOutOpen: bus != 0 (the title passes the main bus, Open -> 1 in every boot)",
    OpenSecondPort => "sceVideoOutOpen: a second Open (one Open per boot)",
    CloseCalled => "sceVideoOutClose: not imported by the title",
    HandleClose => "sceVideoOutClose: handle is not the open port",
    HandleSetFlipRate => "sceVideoOutSetFlipRate: handle is not the open port",
    FlipRateOutOfRange => "sceVideoOutSetFlipRate: rate outside 0..2 (clamped as before)",
    FlipRateUnseen => "sceVideoOutSetFlipRate: rate 1 or 2 (only rate 0 is ever passed)",
    GammaSettingsNull => "sceVideoOutColorSettingsSetGamma_: null settings",
    GammaOutOfRange => "sceVideoOutColorSettingsSetGamma_: gamma outside 0.1..2.0",
    AdjustColorSettingsNull => "sceVideoOutAdjustColor_: null settings",
    HandleAdjustColor => "sceVideoOutAdjustColor_: handle is not the open port",
    OutputStatusNull => "sceVideoOutGetOutputStatus: null status block",
    HandleGetOutputStatus => "sceVideoOutGetOutputStatus: handle is not the open port",
    SetAttrNull => "sceVideoOutSetBufferAttribute2: null attribute block (nothing written)",
    RegisterNullBuffers => "sceVideoOutRegisterBuffers2: null buffers or attribute",
    RegisterIndexRange => "sceVideoOutRegisterBuffers2: set outside 0..16 or slot range outside 0..16",
    HandleRegisterBuffers => "sceVideoOutRegisterBuffers2: handle is not the open port",
    RegisterCategoryNonzero => "sceVideoOutRegisterBuffers2: category != 0 (0 in every registration)",
    RegisterOptionNonzero => "sceVideoOutRegisterBuffers2: option != 0 (0 in every registration)",
    RegisterMetadataNonzero => "sceVideoOutRegisterBuffers2: a buffer entry with a metadata address != 0",
    AttrTilingNonzero => "buffer attribute: tiling != 0",
    AttrAspectNonzero => "buffer attribute: aspect != 0",
    AttrPitchNotWidth => "buffer attribute: pitch != width",
    AttrOptionNonzero => "buffer attribute: option != 0",
    AttrDccNonzero => "buffer attribute: dcc control != 0",
    ChangeAttrNull => "sceVideoOutSubmitChangeBufferAttribute2: null attribute",
    ChangeSetRange => "sceVideoOutSubmitChangeBufferAttribute2: set outside 0..16",
    ChangeSetNotRegistered => "sceVideoOutSubmitChangeBufferAttribute2: a set with no registration",
    HandleSubmitChange => "sceVideoOutSubmitChangeBufferAttribute2: handle is not the open port",
    UnregisterSetRange => "sceVideoOutUnregisterBuffers: set outside 0..16",
    HandleUnregister => "sceVideoOutUnregisterBuffers: handle is not the open port",
    SubmitFlipModeNot1 => "sceVideoOutSubmitFlip: mode != 1 (mode 1 at both call sites)",
    SubmitFlipRefused => "sceVideoOutSubmitFlip: the flip was refused (invalid handle, index or full queue)",
    HandleIsFlipPending => "sceVideoOutIsFlipPending: handle is not the open port",
    HandleWaitVblank => "sceVideoOutWaitVblank: handle is not 1",
    WaitVblankNoPort => "sceVideoOutWaitVblank: no port is open",
    FlipStatusCalled => "sceVideoOutGetFlipStatus: not imported by the title",
    FlipStatusNull => "sceVideoOutGetFlipStatus: null status block",
    HandleGetFlipStatus => "sceVideoOutGetFlipStatus: handle is not the open port",
    HandleSetWindowModeMargins => "sceVideoOutSetWindowModeMargins: handle is not the open port",
}

const N_ARG: usize = ArgCase::ALL.len();
static ARG_COUNTS: [AtomicU64; N_ARG] = [const { AtomicU64::new(0) }; N_ARG];

/// Counts `case` under `videoout_arg_refused` (the first one of a case is logged) and returns `err`, so a
/// refused call keeps its answer: `return refuse(case, ERR_X)`.
pub fn refuse(case: ArgCase, err: i32) -> i32 {
    count_arg(case);
    err
}

/// Counts `case` under `videoout_arg_refused`; the answer is the caller's own.
pub fn count_arg(case: ArgCase) {
    if ARG_COUNTS[case as usize].fetch_add(1, Ordering::Relaxed) == 0 {
        crate::info!("videoout: {VIDEOOUT_ARG_REFUSED}: {} (counted, answer unchanged)", case.text());
    }
}

#[allow(dead_code)] // read by the tests and by diagnosis
pub fn arg_count(case: ArgCase) -> u64 {
    ARG_COUNTS[case as usize].load(Ordering::Relaxed)
}

/// The other named rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    GammaNotIdentity,
    MarginsNotApplied,
    OutputCodeUnproven,
    HdrNotOffered,
}

impl Rule {
    #[allow(dead_code)] // read by the tests
    pub const ALL: [Rule; 4] = [Rule::GammaNotIdentity, Rule::MarginsNotApplied, Rule::OutputCodeUnproven, Rule::HdrNotOffered];
    pub const fn name(self) -> &'static str {
        match self {
            Rule::GammaNotIdentity => DISPLAY_GAMMA_NOT_IDENTITY,
            Rule::MarginsNotApplied => WINDOW_MARGINS_NOT_APPLIED,
            Rule::OutputCodeUnproven => OUTPUT_CODE_UNPROVEN,
            Rule::HdrNotOffered => HDR_NOT_OFFERED_TO_TITLE,
        }
    }
}

static RULE_COUNTS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Counts one use of `rule` (the first is logged with `detail`).
pub fn note(rule: Rule, detail: std::fmt::Arguments<'_>) {
    if RULE_COUNTS[rule as usize].fetch_add(1, Ordering::Relaxed) == 0 {
        crate::info!("videoout: {}: {detail}", rule.name());
    }
}

#[allow(dead_code)] // read by the tests and by diagnosis
pub fn rule_count(rule: Rule) -> u64 {
    RULE_COUNTS[rule as usize].load(Ordering::Relaxed)
}
