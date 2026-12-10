//! The rule `reads_in_place_no_draw_time_copy`: native reads the game's buffers in place when the GPU runs a command and keeps no
//! draw-time copy of them.
//!
//! What the front end of the old core did (a snapshot of a small read-only binding, of an immediate-mode vertex block, of a vertex range,
//! of a spike or a constant binding, a recorded upload of CPU-dirty pages, the word-generation race rule of those uploads, and a completion
//! wait on two level-load kernels) each existed to give a command the bytes the CPU left for it at the draw, because the old core's mirror
//! could serve other bytes. Native has no mirror. A command names the guest range it reads (the arena run behind the binding: `BufRef`),
//! and the GPU reads that range when it runs the command. So native has no snapshot, no spike or constant copy, no recorded upload of
//! dirty pages, no word generation and no completion wait keyed to a program, and none of them is added (owner G378: a refusal row that
//! no list needs is a named refusal, no code to add).
//!
//! Ordering of a CPU rewrite after a recorded read is the game's own: its labels, fences and flips, which native orders by the same
//! words. A rewrite with no such word cannot be seen without a per-frame watch of the pages, which the owner ruled not native (D173).
//! This is the named refusal below, and it stays open for the first full live boot (`OPEN_RISK`).
//!
//! Cost per frame: none. No code runs for this rule in the draw or dispatch path.

/// The stable name of the refusal. The coverage scorer matches it.
pub const READS_IN_PLACE_NO_DRAW_TIME_COPY: &str = "reads_in_place_no_draw_time_copy";

/// The one risk this rule leaves open, to check at the first full live boot: the old core's finding of 2026-10-14 (World 8-3 dark state
/// when the title rewrote the inputs of two level-load kernels soon after issuing them). Native orders such a rewrite only by the game's
/// own words; one with no word is not detectable without a per-frame watch (D173).
pub const OPEN_RISK: &str = "title rewrites the inputs of an issued one-group kernel with no label, fence or flip between";

/// The draw-time copies of the old core that native does not make. One value per row form of list L1 ex1 for this rule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DrawTimeCopy {
    /// A read-only binding of at most 256 bytes copied when the command is recorded (the tiny snapshot).
    TinyReadOnlyBinding,
    /// The vertex block of an immediate-mode draw copied at the draw (keyed in the old core to one program hash).
    ImmediateVertexBlock,
    /// The range of a non-indexed draw (first vertex, count) the snapshot copies.
    SnapshotVertexRange,
    /// A bounded vertex-stage binding within 256 KiB copied at the draw (the spike snapshot).
    SpikeBounded,
    /// A vertex-stage binding not bounded, or over the limit, that the spike snapshot then leaves to the mirror.
    SpikeUnbounded,
    /// The spike snapshot refused (executor held, pending writes, no space).
    SpikeRefused,
    /// A read-only raw vertex-stage binding on recently written pages, at most 64 KiB, copied at the draw (the constant snapshot).
    ConstantSnapshot,
    /// The constant snapshot refused (held, pending writes, no space).
    ConstantRefused,
    /// The CPU-dirty pages of a read-only vertex-stage binding staged at the draw (the recorded upload).
    RecordedUpload,
    /// A staged page whose word generation moved between the draw and queueing.
    RecordedUploadRace,
    /// A completion wait on a dispatch right after it is recorded (the synchronous compute list).
    DispatchCompletionWait,
}

impl DrawTimeCopy {
    /// Every form, in the order of the rows.
    pub const ALL: [DrawTimeCopy; 11] = [
        DrawTimeCopy::TinyReadOnlyBinding,
        DrawTimeCopy::ImmediateVertexBlock,
        DrawTimeCopy::SnapshotVertexRange,
        DrawTimeCopy::SpikeBounded,
        DrawTimeCopy::SpikeUnbounded,
        DrawTimeCopy::SpikeRefused,
        DrawTimeCopy::ConstantSnapshot,
        DrawTimeCopy::ConstantRefused,
        DrawTimeCopy::RecordedUpload,
        DrawTimeCopy::RecordedUploadRace,
        DrawTimeCopy::DispatchCompletionWait,
    ];

    /// The row of list L1 ex1 that names this form.
    pub const fn row(self) -> &'static str {
        match self {
            DrawTimeCopy::TinyReadOnlyBinding => "L1-ex1-0129",
            DrawTimeCopy::ImmediateVertexBlock => "L1-ex1-0130",
            DrawTimeCopy::SnapshotVertexRange => "L1-ex1-0132",
            DrawTimeCopy::SpikeBounded => "L1-ex1-0133",
            DrawTimeCopy::SpikeUnbounded => "L1-ex1-0134",
            DrawTimeCopy::SpikeRefused => "L1-ex1-0135",
            DrawTimeCopy::ConstantSnapshot => "L1-ex1-0137",
            DrawTimeCopy::ConstantRefused => "L1-ex1-0138",
            DrawTimeCopy::RecordedUpload => "L1-ex1-0139",
            DrawTimeCopy::RecordedUploadRace => "L1-ex1-0140",
            DrawTimeCopy::DispatchCompletionWait => "L1-ex1-0031",
        }
    }

    /// The name native gives a game that needs this copy: always the one rule, whatever the form (no code is keyed to a program).
    pub const fn refusal(self) -> &'static str {
        READS_IN_PLACE_NO_DRAW_TIME_COPY
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each form of the rows is named by the one stable name, once per row, and the name has no program, address or save in it.
    #[test]
    fn every_draw_time_copy_form_names_the_one_rule_and_its_own_row() {
        let rows: std::collections::BTreeSet<&str> = DrawTimeCopy::ALL.iter().map(|f| f.row()).collect();
        assert_eq!(rows.len(), 11, "one row per form");
        for f in DrawTimeCopy::ALL {
            assert_eq!(f.refusal(), "reads_in_place_no_draw_time_copy", "{f:?}");
            assert!(f.row().starts_with("L1-ex1-"), "{f:?}");
        }
        let n = READS_IN_PLACE_NO_DRAW_TIME_COPY;
        assert!(n.bytes().all(|b| b.is_ascii_lowercase() || b == b'_'), "{n}");
    }

    /// The module holds no code for the rule: native's draw and dispatch paths make no draw-time copy. The source of the paths that bind
    /// guest buffers names none of the old core's copy forms (comments excluded).
    #[test]
    fn the_binding_paths_hold_no_draw_time_copy_form() {
        let strip = |s: &str| s.lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n");
        for (file, text) in [("draw.rs", include_str!("draw.rs")), ("compute.rs", include_str!("compute.rs")), ("vtxin.rs", include_str!("vtxin.rs"))] {
            let code = strip(text);
            for needle in ["TINY_SNAP", "IMM_PROGS", "snap_prog", "SNAP_VERTS", "spike_snap", "SPIKE_SNAP", "const_snap", "CONST_SNAP", "rec_up", "REC_UPS", "word_gen", "sync_cs"] {
                assert!(!code.contains(needle), "{file} holds {needle}");
            }
        }
    }
}
