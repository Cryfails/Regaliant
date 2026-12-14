//! P14 evidence. This observes recorder, queue and window results. It never
//! authorizes a copy, waits on the GPU, or supplies source pixels.

#![allow(dead_code)] // Queue, window and shutdown hooks land with their owners.

use std::sync::atomic::{AtomicU64, Ordering};

use super::super::issue::seam::{LiveLatest, LiveRead};
use super::super::resource::{
    AlternativeReason, Batch, Blocker, Content, Evidence, NoDraw, Phase, RefusalClass,
    RefusalInventory, Timeline, VersionId,
};
use super::super::compute::At;

/// Opt in at compile time. Cargo tracks this variable via option_env!.
pub(crate) const ENABLED: bool = match option_env!("RPERF_PRESENT_VALIDATION") {
    Some(value) => matches!(value.as_bytes(), [b'1']),
    None => false,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_frame) struct WriterAttribution {
    pub followed: Option<u64>,
    pub earlier: Option<u64>,
    pub candidate: bool,
}

pub(in crate::gpu::native_frame) fn attribute(seen: &LiveRead, latest: Option<&LiveLatest>) -> WriterAttribution {
    let earlier = if seen.known { seen.detail_stamp.or(seen.first) } else { seen.unknown };
    let proven = latest
        .filter(|l| l.complete && l.whole && l.range == seen.range
            && super::super::resource::checked_end(l.range).is_ok())
        .and_then(|l| l.stamp);
    WriterAttribution {
        followed: proven.or(earlier),
        earlier: earlier.filter(|&stamp| proven.is_some_and(|newest| newest != stamp)),
        candidate: proven.is_none() && !seen.known,
    }
}

/// Identities survive ring wrap. A consumer gets an id only from a leased
/// ticket which actually recorded a copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CopyId {
    id: u64,
    recording: u64,
    batch: Option<Batch>,
    address: u64,
    size: (u32, u32),
}

impl CopyId {
    pub(in crate::gpu::native_frame) fn record(address: u64, width: u32, height: u32, recording: u64, batch: Option<Batch>) -> Self {
        static SERIAL: AtomicU64 = AtomicU64::new(0);
        let id = SERIAL.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .expect("present copy id exhausted") + 1;
        if ENABLED {
            crate::info!("RPERF COPY stage=recorded id={id} address={address:#x} width={width} height={height} recording={recording}");
        }
        Self { id, recording, batch, address, size: (width, height) }
    }

    pub(in crate::gpu::native_frame) fn matches(self, address: u64, width: u32, height: u32) -> bool {
        self.address == address && self.size == (width, height)
    }

    pub(in crate::gpu::native_frame) fn source(self, versions: &[VersionId]) {
        if ENABLED {
            crate::info!("RPERF COPY stage=source id={} versions={versions:?}", self.id);
        }
    }

    pub(in crate::gpu::native_frame) fn rejected(self, reason: &'static str) {
        if ENABLED {
            crate::info!("RPERF COPY stage=rejected id={} reason={reason}", self.id);
        }
    }

    pub(in crate::gpu::native_frame) fn submitted_by(self, slot: usize, through: u64) -> bool {
        self.batch.is_none_or(|batch| batch.timeline == Timeline::Queue(slot) && batch.value <= through)
    }

    pub(in crate::gpu::native_frame) fn associate(self, flip: u64, address: u64, width: u32, height: u32) {
        if ENABLED {
            let id = self.id;
            crate::info!("RPERF COPY stage=associated id={id} flip={flip} address={address:#x} width={width} height={height}");
        }
    }

    /// J observes the exact batch which held the copy. Call on submit and
    /// completion or when those stages are observed. No query or wait here.
    pub(crate) fn progress(self, batch: Batch, recording: u64, phase: Phase) {
        if !ENABLED {
            return;
        }
        let id = self.id;
        let stage = match self.progress_stage(batch, recording, phase) {
            Ok(Some(stage)) => stage,
            Ok(None) => return,
            Err(reason) => {
                crate::info!("RPERF COPY stage=invalid id={id} reason={reason}");
                return;
            }
        };
        let value = batch.value;
        match batch.timeline {
            Timeline::Queue(slot) => crate::info!("RPERF COPY stage={stage} id={id} timeline=queue/{slot} batch={value} recording={recording}"),
            Timeline::GraphicsSide(slot) => crate::info!("RPERF COPY stage={stage} id={id} timeline=graphics/{slot} batch={value} recording={recording}"),
            Timeline::SparseBind => unreachable!("progress_stage rejects the sparse bind timeline"),
        }
    }

    pub(in crate::gpu::native_frame) fn progress_stage(self, batch: Batch, recording: u64, phase: Phase) -> Result<Option<&'static str>, &'static str> {
        if phase == Phase::Recorded {
            return Ok(None); // The presenter reports recording directly.
        }
        if self.recording != recording {
            return Err("display_copy_recording_mismatch");
        }
        if batch.value == 0 || batch.timeline == Timeline::SparseBind {
            return Err("display_copy_invalid_batch");
        }
        if self.batch.is_some_and(|expected| expected != batch) {
            return Err("display_copy_batch_mismatch");
        }
        Ok(Some(match phase {
            Phase::Submitted => "submitted",
            Phase::Completed => "completed",
            Phase::Recorded => unreachable!(),
        }))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WindowResult {
    Queued,
    Presented,
    Failed,
    Replaced,
    Refused,
    Unconfirmed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WindowSource {
    Fresh(CopyId),
    GameRepeat(CopyId),
    RefusedRepeat(CopyId),
    Diagnostic,
    Untracked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Scene {
    Intro,
    StatueMenu,
    Continue,
    Offline,
    Gameplay,
    Unclassified,
}

impl Scene {
    fn name(self) -> &'static str {
        match self {
            Self::Intro => "intro",
            Self::StatueMenu => "statue_menu",
            Self::Continue => "continue",
            Self::Offline => "offline",
            Self::Gameplay => "gameplay",
            Self::Unclassified => "unclassified",
        }
    }
}

/// U supplies the actual source and WSI result. A successful queue call
/// supplies Queued; Presented requires window-system presentation evidence.
/// GameRepeat requires positive intent from the flip source.
pub(crate) fn window(scene: Scene, flip: u64, source: WindowSource, result: WindowResult) {
    if !ENABLED {
        return;
    }
    let phase = scene.name();
    let (kind, id) = match source {
        WindowSource::Fresh(copy) => ("fresh", copy.id),
        WindowSource::GameRepeat(copy) => ("game_repeat", copy.id),
        WindowSource::RefusedRepeat(copy) => ("refused_repeat", copy.id),
        WindowSource::Diagnostic => ("diagnostic", 0),
        WindowSource::Untracked => ("untracked", 0),
    };
    let stage = match result {
        WindowResult::Queued => "queued",
        WindowResult::Presented => "presented",
        WindowResult::Failed => "failed",
        WindowResult::Replaced => "replaced",
        WindowResult::Refused => "refused",
        WindowResult::Unconfirmed => "unconfirmed",
    };
    crate::info!("RPERF WINDOW stage={stage} phase={phase} flip={flip} kind={kind} copy={id}");
}

/// An immutable flip and source. Vulkan carries it alongside its own present ID.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WindowEvent {
    pub(crate) scene: Scene,
    pub(crate) flip: u64,
    pub(crate) source: WindowSource,
}

impl WindowEvent {
    pub(crate) fn report(self, result: WindowResult) {
        window(self.scene, self.flip, self.source, result);
    }

    pub(crate) fn capture(self, png: &[u8]) {
        if let WindowSource::Fresh(copy) = self.source {
            capture(self.scene, copy, png);
        }
    }
}

/// Report the exact PNG bytes after writing a capture from this ticket. The
/// external checker decodes them and compares pixels, ignoring compression.
pub(crate) fn capture(scene: Scene, copy: CopyId, png: &[u8]) {
    if ENABLED {
        let phase = scene.name();
        let id = copy.id;
        let bytes = png.len();
        let crc = crate::pspad::crc32(&[png]);
        crate::info!("RPERF CAPTURE phase={phase} copy={id} bytes={bytes} crc32={crc:08x}");
    }
}

/// Integration can report the exact outcomes of its existing image-history
/// lookup. This examines one piece. The caller still proves the partition
/// and revalidates each piece through ResourceHistory before copy recording.
pub(crate) fn source_piece(evidence: Evidence<'_>) -> Result<VersionId, &'static str> {
    match evidence {
        Evidence::Version(version) => match version.content {
            Content::Pending { .. } => Err("display_source_resolve_pending"),
            Content::Unknown(why) => Err(why),
            Content::Clear(_) | Content::Plain | Content::Native => Ok(version.id),
        },
        Evidence::Blocked(Blocker::Skipped { why, .. }) => Err(why),
        Evidence::Blocked(Blocker::Possible(store)) => Err(store.why),
        Evidence::Missing(why) => Err(why),
    }
}

pub(crate) fn draw_skip(at: At, reason: NoDraw) -> Result<(), &'static str> {
    reason.validate(at)?;
    if ENABLED {
        crate::info!("RPERF DRAW queue={} seq={} outcome=no_draw reason={reason:?}", at.queue, at.seq);
    }
    Ok(())
}

pub(crate) fn refusal(inventory: &dyn RefusalInventory, name: &str) -> Result<&'static str, &'static str> {
    let class = match inventory.classify(name)? {
        RefusalClass::MissingData => "missing_data",
        RefusalClass::DiagnosticOnly => "diagnostic_only",
        RefusalClass::NeedsNativeAlternative(reason) => match reason {
            AlternativeReason::Semantics => "native_semantics_needed",
            AlternativeReason::DeviceCapability => "native_device_capability_needed",
            AlternativeReason::Conversion => "native_conversion_needed",
            AlternativeReason::Capacity => "native_capacity_needed",
        },
    };
    if ENABLED {
        crate::info!("RPERF REFUSAL name={name} class={class}");
    }
    Ok(class)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Alternative {
    Gpu { operation: super::super::resource::Operation, phase: Phase },
    Unavailable { why: &'static str },
}

/// Keep the original refusal name with the observed outcome. A recorded or
/// submitted alternative still needs completion to count as successful.
pub(crate) fn alternative(name: &'static str, result: Alternative) {
    if ENABLED {
        match result {
            Alternative::Gpu { operation, phase: Phase::Completed } if operation.batch.value != 0 => {
                crate::info!("RPERF ALTERNATIVE name={name} outcome=completed at={operation:?}");
            }
            Alternative::Unavailable { why } => {
                crate::info!("RPERF ALTERNATIVE name={name} outcome=unavailable reason={why}");
            }
            Alternative::Gpu { .. } => {}
        }
    }
}

/// N/Integration emits after all producer, GPU and output journals are drained.
pub(crate) fn finish() {
    if ENABLED {
        crate::info!("RPERF VALIDATION final=1");
    }
}

#[cfg(test)]
#[test]
fn w8_copy_completion_requires_its_batch_and_recording() {
    let first = Batch { timeline: Timeline::Queue(0), value: 11 };
    let second = Batch { value: 12, ..first };
    let rotated = Batch { value: 13, ..first };
    let copies = [
        CopyId::record(0x1000, 64, 32, 1, Some(first)),
        CopyId::record(0x2000, 64, 32, 2, Some(second)),
        CopyId::record(0x1000, 64, 32, 3, Some(rotated)),
    ];
    assert_ne!(copies[0], copies[2]);
    assert!(copies[2].matches(0x1000, 64, 32));
    assert!(!copies[2].submitted_by(0, second.value));
    assert!(!copies[2].submitted_by(1, rotated.value));
    assert_eq!(copies[2].progress_stage(first, 3, Phase::Completed), Err("display_copy_batch_mismatch"));
    assert_eq!(copies[2].progress_stage(rotated, 1, Phase::Completed), Err("display_copy_recording_mismatch"));
    for (i, (copy, batch)) in copies.into_iter().zip([first, second, rotated]).enumerate() {
        let recording = i as u64 + 1;
        assert_eq!(copy.progress_stage(batch, recording, Phase::Submitted), Ok(Some("submitted")));
        assert_eq!(copy.progress_stage(batch, recording, Phase::Completed), Ok(Some("completed")));
    }
}
