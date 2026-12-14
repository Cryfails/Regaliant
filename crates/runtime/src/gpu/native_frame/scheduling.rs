//! Native rendering uses Windows scheduling and a monotonic frame limit.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use super::output_settings::Backend;

/// Leave native submission and game threads unpinned. Windows balances them across the
/// process's available processors. An explicit guest CPU mask is still honored.
pub(crate) const fn use_legacy_queue_affinity(backend: Backend) -> bool {
    matches!(backend, Backend::Legacy)
}

/// Display ticks can still provide vblank events to the game. Only the legacy renderer
/// also uses those ticks to decide when a frame may be presented.
pub(crate) const fn present_on_grid(backend: Backend, requested: bool, variable_refresh: bool) -> bool {
    matches!(backend, Backend::Legacy) && requested && !variable_refresh
}

/// Optional diagnosis rate shared by the guest clock and the presentation worker.
pub(crate) fn diagnostic_hz() -> Option<f64> {
    static HZ: OnceLock<Option<f64>> = OnceLock::new();
    *HZ.get_or_init(|| {
        std::env::var("DS_VBLANK_HZ").ok().and_then(|v| v.parse().ok())
            .filter(|h| (30.0..=1000.0).contains(h))
    })
}

/// The same monotonic interval applies at every host refresh rate. A title-requested
/// flip interval may reduce the rate further while a limit is active.
pub(crate) fn native_frame_gap(uncapped: bool, title_period: Duration, flip_rate: u32, cap: u64) -> Duration {
    if uncapped {
        return Duration::ZERO;
    }
    let title_gap = title_period * (flip_rate + 1);
    if cap == 0 { title_gap } else { title_gap.max(Duration::from_secs_f64(1.0 / cap as f64)) }
}

/// The wait before taking the newest frame from the mailbox. Time actually spent
/// presenting the previous frame counts toward its interval.
pub(crate) fn remaining(last_start: Instant, gap: Duration, now: Instant) -> Duration {
    gap.saturating_sub(now.saturating_duration_since(last_start))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_scheduler_uses_time_limits_without_display_grid_or_cpu_split() {
        let base = Duration::from_secs_f64(1.0 / 59.94);
        assert!(!present_on_grid(Backend::Native, true, false));
        assert!(!use_legacy_queue_affinity(Backend::Native));
        assert_eq!(native_frame_gap(true, base, 2, 30), Duration::ZERO);
        assert_eq!(native_frame_gap(false, base, 0, 0), base);
        assert_eq!(native_frame_gap(false, base, 0, 30), Duration::from_secs_f64(1.0 / 30.0));
        assert_eq!(native_frame_gap(false, base, 2, 30), base * 3);
        assert!(present_on_grid(Backend::Legacy, true, false));
        assert!(!present_on_grid(Backend::Legacy, true, true));
        assert!(use_legacy_queue_affinity(Backend::Legacy));
    }

    #[test]
    fn native_scheduler_counts_present_time_and_never_waits_when_uncapped() {
        let start = Instant::now();
        let gap = Duration::from_millis(20);
        let now = start + Duration::from_millis(7);
        assert_eq!(remaining(start, gap, now), Duration::from_millis(13));
        assert_eq!(remaining(start, gap, start + gap), Duration::ZERO);
        assert_eq!(remaining(start, Duration::ZERO, now), Duration::ZERO);
    }
}
