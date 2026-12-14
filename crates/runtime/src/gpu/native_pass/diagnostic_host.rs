//! Admission and lifecycle for the stage 1 diagnostics.

use crate::gpu::native_frame::{self, resource::HleCallback};
#[cfg(any(test, debug_assertions))]
use crate::gpu::native_pass::report;
use std::sync::OnceLock;

pub(crate) const VALIDATION_BUILD: bool = cfg!(any(test, debug_assertions));

/// Preserve game callbacks regardless of witness admission. Only the reference
/// renderer and explicit validation sessions may evaluate an observer gate.
#[inline]
pub(crate) fn admits(callback: HleCallback, requested: impl FnOnce() -> bool) -> bool {
    admit_if(callback, native_frame::selected, VALIDATION_BUILD, requested)
}

#[inline]
fn admit_if(
    callback: HleCallback,
    native: impl FnOnce() -> bool,
    validation: bool,
    requested: impl FnOnce() -> bool,
) -> bool {
    match callback {
        HleCallback::Game(_) => true,
        HleCallback::Observer(_) => (validation || !native()) && requested(),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shadow {
    Off,
    On,
    Refused(&'static str),
}

fn shadow_request(raw: Option<&str>, native: bool, level: Option<u64>, validation: bool) -> Shadow {
    match raw {
        None | Some("0") => Shadow::Off,
        Some("1") if !native => Shadow::Refused("native_frame_off"),
        Some("1") if !validation => Shadow::Refused("validation_build_required"),
        Some("1") if level_becomes_nonzero(level) => Shadow::Refused("native_pass_level_set"),
        Some("1") => Shadow::On,
        Some(_) => Shadow::Refused("invalid_value"),
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct BootRequest {
    pub(crate) native: bool,
    pub(crate) level: Option<u64>,
    pub(crate) prepare: bool,
    pub(crate) strict_hooks: bool,
    pub(crate) shadow: bool,
}

impl BootRequest {
    fn new(native: bool, level: Option<u64>, hooks: bool, shadow: Shadow) -> Self {
        let shadow = shadow == Shadow::On;
        let prepare = if native {
            shadow
        } else {
            level_becomes_nonzero(level) || hooks
        };
        Self {
            native,
            level: if native { Some(0) } else { level },
            prepare,
            strict_hooks: hooks && prepare,
            shadow,
        }
    }
}

static BOOT_REQUEST: OnceLock<BootRequest> = OnceLock::new();

pub(crate) const fn level_becomes_nonzero(level: Option<u64>) -> bool {
    matches!(level, Some(1 | 3))
}

pub(crate) const fn valid_level(level: u64) -> bool {
    matches!(level, 0 | 1 | 3)
}

fn parse_level(raw: &str) -> Option<u64> {
    raw.trim()
        .parse::<u64>()
        .ok()
        .filter(|&level| valid_level(level))
}

fn boot_level(raw: Result<String, std::env::VarError>) -> Option<u64> {
    match raw {
        Err(std::env::VarError::NotPresent) => None,
        raw => Some(
            raw.ok()
                .and_then(|raw| parse_level(&raw))
                .unwrap_or_else(|| {
                    crate::warn!(
                        "native_pass: invalid DS_NATIVE_PASS (expected 0, 1 or 3). Starting off."
                    );
                    0
                }),
        ),
    }
}

pub(crate) fn boot_request() -> &'static BootRequest {
    BOOT_REQUEST.get_or_init(|| {
        let native = crate::gpu::native_frame::selected();
        let level = boot_level(std::env::var("DS_NATIVE_PASS"));
        let hooks = std::env::var("DS_NATIVE_PASS_HOOKS").as_deref() == Ok("1");
        let shadow = shadow_request(
            std::env::var("DS_NATIVE_SHADOW").ok().as_deref(),
            native,
            level,
            VALIDATION_BUILD,
        );
        if let Shadow::Refused(reason) = shadow {
            crate::warn!("NPASS SHADOW_GAP label=NS reason={reason}");
        }
        let request = BootRequest::new(native, level, hooks, shadow);
        if native && (level_becomes_nonzero(level) || (hooks && !request.prepare)) {
            crate::warn!("NPASS BOOT_REFUSED reason=native_frame_selected");
        }
        if request.prepare {
            crate::hle::libs::fiber::set_boot_diagnostics(true);
        }
        request
    })
}

/// Keep a final diagnostic row when a validation process ends inside a window. The worker gets one second.
#[inline]
pub(crate) fn flush_at_process_end() {
    #[cfg(any(test, debug_assertions))]
    if report::shadow_active()
        && !bounded(
            report::shadow_flush_open,
            std::time::Duration::from_secs(1),
        )
    {
        crate::warn!(
            "NPASS SHADOW_FLUSH label=NS window=unknown reason=flush_not_finished scope=handling_only owner=none"
        );
    }
}

#[cfg(any(test, debug_assertions))]
fn bounded(work: impl FnOnce() + Send + 'static, wait: std::time::Duration) -> bool {
    let (done, finished) = std::sync::mpsc::channel();
    let started = std::thread::Builder::new()
        .name("npass-flush".into())
        .spawn(move || {
            work();
            let _ = done.send(());
        });
    started.is_ok() && finished.recv_timeout(wait).is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::resource::{GameInput, Observation};
    use std::time::Duration;

    #[test]
    fn typed_game_callbacks_are_independent_of_witness_admission() {
        for input in [
            GameInput::AllocateOrGrowCommandBuffer,
            GameInput::CreateAndRegisterShader,
            GameInput::TextureChunkCompleted,
            GameInput::PortWrite,
            GameInput::ReadbackWait,
        ] {
            assert!(admit_if(
                HleCallback::Game(input),
                || panic!("consulted the renderer for a game callback"),
                false,
                || panic!("consulted the witness gate for a game callback"),
            ));
        }
        let observer = HleCallback::Observer(Observation::ReadbackObservation);
        assert!(!admit_if(observer, || true, false, || panic!("opened a shipping witness")));
        assert!(!admit_if(observer, || true, true, || false));
        assert!(admit_if(observer, || true, true, || true));
        assert!(admit_if(observer, || false, false, || true));
    }

    #[test]
    fn shipping_native_ignores_all_observer_boot_switches() {
        for level in [None, Some(0), Some(1), Some(3)] {
            let shadow = shadow_request(Some("1"), true, level, false);
            assert_eq!(shadow, Shadow::Refused("validation_build_required"));
            for hooks in [false, true] {
                let request = BootRequest::new(true, level, hooks, shadow);
                assert_eq!(request.level, Some(0));
                assert!(!request.prepare && !request.strict_hooks && !request.shadow);
            }
        }
    }

    #[test]
    fn validation_shadow_admits_only_an_explicit_native_shadow_request() {
        for level in [None, Some(0)] {
            let shadow = shadow_request(Some("1"), true, level, true);
            let request = BootRequest::new(true, level, false, shadow);
            assert!(request.prepare && request.shadow);
            assert_eq!(request.level, Some(0));
        }
        for (input, native, level, expected) in [
            (None, true, None, Shadow::Off),
            (Some("0"), true, None, Shadow::Off),
            (Some("1"), false, None, Shadow::Refused("native_frame_off")),
            (
                Some("1"),
                true,
                Some(1),
                Shadow::Refused("native_pass_level_set"),
            ),
            (
                Some("1"),
                true,
                Some(3),
                Shadow::Refused("native_pass_level_set"),
            ),
            (Some("on"), true, None, Shadow::Refused("invalid_value")),
        ] {
            let shadow = shadow_request(input, native, level, true);
            assert_eq!(shadow, expected);
            if native {
                assert!(!BootRequest::new(true, level, true, shadow).prepare);
            }
        }
    }

    #[test]
    fn legacy_boot_keeps_its_levels_and_hooks() {
        for (level, hooks, prepare) in [
            (None, false, false),
            (None, true, true),
            (Some(0), false, false),
            (Some(1), false, true),
            (Some(3), false, true),
        ] {
            let request = BootRequest::new(false, level, hooks, Shadow::Off);
            assert_eq!(request.level, level);
            assert_eq!(request.prepare, prepare);
            assert_eq!(request.strict_hooks, hooks);
            assert!(!request.shadow);
        }
    }

    #[test]
    fn startup_parser_accepts_zero_one_and_three() {
        for (value, level) in [("0", 0), (" 1 ", 1), ("3", 3)] {
            assert_eq!(parse_level(value), Some(level));
        }
        for invalid in ["2", "-1", "on", "", "18446744073709551615"] {
            assert_eq!(parse_level(invalid), None);
        }
        let nonzero = |raw| level_becomes_nonzero(boot_level(raw));
        assert!(!nonzero(Err(std::env::VarError::NotPresent)));
        for (value, nonzero_expected) in [("0", false), ("1", true), ("3", true), ("2", false)] {
            assert_eq!(nonzero(Ok(value.into())), nonzero_expected);
        }
    }

    #[test]
    fn process_end_flush_wait_is_bounded() {
        let ran = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let seen = ran.clone();
        use std::sync::atomic::Ordering::SeqCst;
        assert!(bounded(
            move || seen.store(true, SeqCst),
            Duration::from_secs(5)
        ));
        assert!(ran.load(SeqCst));

        let (drop_after_wait, blocked) = std::sync::mpsc::channel::<()>();
        assert!(!bounded(
            move || {
                let _ = blocked.recv();
            },
            Duration::from_millis(30)
        ));
        drop(drop_after_wait);
    }
}
