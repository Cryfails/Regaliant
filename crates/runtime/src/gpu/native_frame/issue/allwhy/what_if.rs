//! Private replay facts. Nothing in this module decides which native commands run.

use super::Frame;
use super::super::seam::{BufRef, Recorder, Unrun};
use crate::gpu::native_frame::compute::{At, GuestRange, Verdict};
use crate::gpu::native_frame::reader::Flow;
use std::{collections::{BTreeMap, BTreeSet}, fmt::Write};

#[cfg(test)]
mod tests;
#[cfg(test)]
pub(crate) mod witness_audit;
mod transfer;
pub(crate) mod wiftrans;
pub(crate) mod wiftrans_stage;
pub(crate) mod shader_probe;

pub(crate) struct Off;
pub(crate) struct On;

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::Off {}
    impl Sealed for super::On {}
}

pub(crate) trait Policy: sealed::Sealed + 'static {
    const ENABLED: bool;
    type Frame: Default;
    type Totals: Default;

    fn collecting(state: &mut Self::Frame) -> &mut Scope;
    fn finish(state: Self::Frame, frame: &Frame, totals: &mut Self::Totals, text: &mut String);
    fn text(totals: &Self::Totals, text: &mut String);
}

impl Policy for Off {
    const ENABLED: bool = false;
    type Frame = ();
    type Totals = ();

    fn collecting(_: &mut ()) -> &mut Scope { unreachable!("WhatIf is disabled") }
    #[inline(always)]
    fn finish(_: (), _: &Frame, _: &mut (), _: &mut String) {}
    #[inline(always)]
    fn text(_: &(), _: &mut String) {}
}

impl Policy for On {
    const ENABLED: bool = true;
    type Frame = Scope;
    type Totals = Summary;

    fn collecting(state: &mut Scope) -> &mut Scope { state }
    fn finish(mut state: Scope, frame: &Frame, totals: &mut Summary, text: &mut String) {
        state.canonical(frame);
        state.finish_shader_probes();
        state.report(frame.frame, text, totals);
    }
    fn text(totals: &Summary, text: &mut String) {
        totals.text(text);
    }
}

/// Stable report IDs. The rule owner supplies operands and the outcome.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Rule {
    PacketLength,
    Predication,
    DispatchEnable,
    DispatchInitiator,
    DispatchPartial,
    DispatchStart,
    DispatchZero,
    ArgumentPlacement,
    ArgumentWriter,
    IndirectGroups,
    ArgumentSnapshot,
    DirectAlignment,
    DirectBase,
    DrawPredication,
    DrawRoute,
    DrawIndexType,
    DrawRestartIndex,
    DrawInitiator,
    DrawVgtState,
    TextureSelect,
    CopySource,
    CopyTarget,
    CopyLength,
    CopySourceAlignment,
    CopyTargetAlignment,
    CopyLengthAlignment,
    CopyOverlap,
    FillTarget,
    FillZero,
    FillAlignment,
    CpRecord,
    WifTrans(wiftrans::Check),
}

impl Rule {
    fn metadata(self) -> (&'static str, &'static str, &'static str) {
        use crate::gpu::native_frame::{compute::refusal as cs, issue::barrier::CP_UNALIGNED};
        match self {
            Self::PacketLength => ("packet.payload", "packet_payload_short", "AMD PAL ME/MEC/PFP packet SIZEDW; reader.pm4_min"),
            Self::Predication => ("dispatch.predication", cs::PREDICATION_UNPROVEN, "AGC command header and SET_PREDICATION; compute.run_observation"),
            Self::DispatchEnable => ("dispatch.shader_enable", "-", "Mesa gfx103 COMPUTE_DISPATCH_INITIATOR.COMPUTE_SHADER_EN"),
            Self::DispatchInitiator => ("dispatch.initiator", cs::INITIATOR_BITS_UNKNOWN, "AMD GFX10.3 COMPUTE_DISPATCH_INITIATOR; compute.initiator_refusal"),
            Self::DispatchPartial => ("dispatch.partial", cs::PARTIAL_GROUP, "Mesa gfx103 COMPUTE_NUM_THREAD_X/Y/Z.NUM_THREAD_PARTIAL_FULL"),
            Self::DispatchStart => ("dispatch.indirect.start", cs::INDIRECT_DISPATCH_START_OFFSET, "Vulkan VkDispatchIndirectCommand and vkCmdDispatchBase parameters"),
            Self::DispatchZero => ("dispatch.zero_work", "-", "Vulkan vkCmdDispatch and VkDispatchIndirectCommand"),
            Self::ArgumentPlacement => ("dispatch.indirect.placement", cs::BUFFER_UNRESOLVED, "issue.Arena::locate"),
            Self::ArgumentWriter => ("dispatch.indirect.writer", cs::INDIRECT_ARGS_UNRUN_WRITER, "issue.Unrun at command entry"),
            Self::IndirectGroups => ("dispatch.indirect.groups", cs::INDIRECT_GROUPS_OVER_LIMIT, "VUID-VkDispatchIndirectCommand-x-00417/y-00418/z-00419; JOB_ARGS"),
            Self::ArgumentSnapshot => ("dispatch.indirect.snapshot", "snapshot_unavailable", "Vulkan vkCmdCopyBuffer and Synchronization2 at command time"),
            Self::DirectAlignment => ("dispatch.direct.alignment", cs::DISPATCH_START_NOT_GROUP_ALIGNED, "Mesa gfx103 COMPUTE_START and COMPUTE_NUM_THREAD; compute.direct_launch"),
            Self::DirectBase => ("dispatch.direct.base", cs::DISPATCH_BASE_OVER_LIMIT, "vkCmdDispatchBase valid usage; compute.direct_launch"),
            Self::DrawPredication => ("draw.predication", "draw_predicated", "AGC command header and SET_PREDICATION; DrawLane::run"),
            Self::DrawRoute => ("draw.color_route", "-", "Mesa gfx103 CB_COLOR_CONTROL.MODE; targets::cb_mode"),
            Self::DrawIndexType => ("draw.index.type", "index_type_unsupported", "Mesa gfx103 VGT_INDEX_TYPE.INDEX_TYPE"),
            Self::DrawRestartIndex => ("draw.index.restart", "restart_index_unsupported", "Vulkan Fixed-Function Vertex Processing / Primitive Restart"),
            Self::DrawInitiator => ("draw.initiator.field", "-", "Mesa gfx103 VGT_DRAW_INITIATOR and AMD PAL draw packet forms"),
            Self::DrawVgtState => ("draw.vgt.field", "-", "Mesa gfx103 VGT registers and AMD gc_10_3_0_sh_mask"),
            Self::TextureSelect => ("texture.component_select", "texture_dst_sel_unmapped", "AMD RDNA2 ISA table 45; images::tsharp::component"),
            Self::CopySource => ("cp.copy.source", "-", "issue.Arena::locate"),
            Self::CopyTarget => ("cp.copy.destination", "-", "issue.FrameSpace::place_write"),
            Self::CopyLength => ("cp.copy.length", "cp_copy_length", "VUID-VkBufferCopy-size-01988; issue.VkRecorder::cp_copy"),
            Self::CopySourceAlignment => ("cp.copy.source_alignment", CP_UNALIGNED, "issue.VkRecorder::cp_copy dword rule"),
            Self::CopyTargetAlignment => ("cp.copy.destination_alignment", CP_UNALIGNED, "issue.VkRecorder::cp_copy dword rule"),
            Self::CopyLengthAlignment => ("cp.copy.length_alignment", CP_UNALIGNED, "issue.VkRecorder::cp_copy dword rule"),
            Self::CopyOverlap => ("cp.copy.overlap", "cp_copy_overlap", "VUID-vkCmdCopyBuffer-pRegions-00117"),
            Self::FillTarget => ("cp.fill.destination", "-", "issue.FrameSpace::place_write"),
            Self::FillZero => ("cp.fill.zero", "-", "VUID-vkCmdFillBuffer-size-00026; issue.VkRecorder::cp_fill"),
            Self::FillAlignment => ("cp.fill.alignment", CP_UNALIGNED, "VUID-vkCmdFillBuffer-dstOffset-00025 and size-00028"),
            Self::CpRecord => ("cp.record", "-", "issue.World::cp_op actual recorder return"),
            Self::WifTrans(check) => check.metadata(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Outcome {
    Exact(bool),
    Selector { taken: bool, route: &'static str },
    /// The complete domain of this replay policy selects one side.
    Policy { pass: bool },
    /// A selected arm or the input encodings that select it.
    Disposition { route: &'static str, encodings: Option<u64> },
    Assumed { pass: bool, proof: &'static str },
    Tainted { pass: bool },
    /// For an unsigned field, the exact pass interval is 0 through this value.
    Interval { pass_through: u32 },
    MaskedInterval { pass_through: u32, known_mask: u32, known_value: u32 },
    /// All encoded values in a small field, with one pass bit per value.
    Finite { encodings: u8, pass_bits: u64 },
    SampleModes { feasible: u64, pass_bits: u64 },
    UserSgprCounts { feasible: u64, pass_bits: u64 },
    ProgramEnable { known_mask: u64, known_bits: u64 },
    InterfaceDomain { success_possible: bool, failure_possible: bool },
    StageSpecDomain { passes: bool, fails: bool },
    PacketExtentDomain { counted_passes: u16, single_fits: bool },
    VertexOutputDomain { reads_layout: bool },
    /// Compare only the bits the real rule reads. Other bits are unconstrained.
    MaskEqual { mask: u32, expected: u32 },
    /// Two independently missing dwords compared by the real predicate.
    WordEquality,
    /// Each missing AGC register pair independently carries a 16-bit offset.
    PairOffsets { pairs: u32, last_register: u32 },
    /// Exact partition of a missing AGC BRANCH operand after masking.
    MaskedBranch { func: u32, mask: u64, reference: u64, can_take: bool, can_skip: bool },
    /// The defined BRANCH target on every feasible side of the masked comparison.
    BranchTargets { func: u32, mask: u64, reference: u64, feasible: u8, pass: u8 },
    ProbeObserved { groups: [u32; 3], pc: u32, register: u32, missing_users: u32, slot: u32, hits: u32, identity: [u32; 3] },
    ProbeOverflow { reserved: u32, slots: u32 },
    /// A boolean guard on independently missing u32 counts. Both outcomes are possible.
    ZeroDepends,
    NotApplicable(&'static str),
    Unresolved(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Blocker {
    source: &'static str,
    writer: Option<u64>,
    base: u64,
    len: u64,
    epoch: u64,
}

#[derive(Clone, Debug)]
struct Check {
    rule: Rule,
    part: u8,
    outcome: Outcome,
    value: Option<u64>,
    reason: Option<&'static str>,
    guards: Vec<&'static str>,
    blockers: Vec<Blocker>,
    native_predicate: Option<NativePredicate>,
}

#[derive(Clone, Copy, Debug)]
enum NativePredicate {
    Reader(crate::gpu::native_frame::reader::ReaderPredicateVisit),
    Stage(crate::gpu::native_frame::stagedecode::StagePredicateVisit),
}

#[derive(Clone, Copy)]
struct Packet {
    opcode: u32,
    header: u32,
    words: u64,
    predicated: bool,
    end: Option<(Flow, Option<u32>)>,
}

#[derive(Clone, Copy)]
pub(crate) struct Indirect {
    pub values: [Option<u32>; 3],
    pub partial: [(u32, u32); 3],
    pub local: [Option<u32>; 3],
    pub max_groups: [u32; 3],
    pub start: [Option<u32>; 3],
    pub threads: bool,
    pub epoch: u64,
}

#[derive(Default)]
pub(crate) struct Scope {
    packets: BTreeMap<At, Packet>,
    checks: BTreeMap<At, Vec<Check>>,
    tails: BTreeSet<(At, Option<u128>, &'static str)>,
    canonical: BTreeMap<At, (Option<Verdict>, Option<String>)>,
    residual: BTreeMap<At, BTreeSet<String>>,
    events: BTreeSet<String>,
    fenced: bool,
    transfer: Option<transfer::Buffer>,
    transfer_unavailable: Option<&'static str>,
    transfer_budget: transfer::Budget,
    snapshots: Vec<Snapshot>,
    early_indirect: BTreeMap<At, (GuestRange, Indirect)>,
    pub(crate) shader_checks: wiftrans::ShaderChecks,
    pub(crate) shader_probes: shader_probe::Queue,
    private_shader_cost: shader_probe::Cost,
}

struct Snapshot {
    at: At,
    range: GuestRange,
    facts: Indirect,
    slot: usize,
}

impl Scope {
    #[cfg(test)]
    pub(crate) fn shader_test_rows(&self, at: At, rule: wiftrans::Check) -> impl Iterator<Item = (u8, Outcome, bool)> + '_ {
        self.checks.get(&at).into_iter().flatten().filter_map(move |row| {
            (row.rule == Rule::WifTrans(rule)).then_some((row.part, row.outcome, !row.guards.is_empty()))
        })
    }

    fn finish_shader_probes(&mut self) {
        let queue = std::mem::take(&mut self.shader_probes);
        self.private_shader_cost = queue.finish(self.fenced, self);
    }

    pub(crate) fn packet(&mut self, at: At, opcode: u32, header: u32, words: u64, predicated: bool) {
        let previous = self.packets.insert(at, Packet { opcode, header, words, predicated, end: None });
        debug_assert!(previous.is_none());
        let min = u64::from(crate::gpu::native_frame::pm4_min::PAYLOAD_MIN[opcode as usize & 255]);
        let outcome = if min == 0 { Outcome::NotApplicable("no_table_minimum") }
            else { Outcome::Exact(crate::gpu::native_frame::pm4_min::payload_fits(opcode, words)) };
        self.check(at, Rule::PacketLength, 0, outcome, Some(min));
    }

    pub(crate) fn packet_end(&mut self, at: At, flow: Flow, private_opcode: Option<u32>) {
        if let Some(packet) = self.packets.get_mut(&at) {
            packet.end = Some((flow, private_opcode));
        }
    }

    pub(crate) fn tail(&mut self, at: At, end: Option<u128>, cause: &'static str) {
        self.tails.insert((at, end, cause));
    }

    pub(crate) fn fence(&mut self) {
        self.fenced = true;
        for snap in std::mem::take(&mut self.snapshots) {
            let Some(words) = self.transfer.as_ref().and_then(|b| b.words_after_fence(snap.slot)) else {
                self.check(snap.at, Rule::ArgumentSnapshot, 0, Outcome::Unresolved("snapshot_completion_missing"), None);
                continue;
            };
            self.check(snap.at, Rule::ArgumentSnapshot, 0, Outcome::Exact(true), Some(snap.facts.epoch));
            if snap.facts.start != [Some(0); 3] {
                continue;
            }
            let checks = self.checks.entry(snap.at).or_default();
            for (axis, word) in words.into_iter().enumerate() {
                if let Outcome::Exact(pass) = indirect_group_outcome(Some(word), snap.facts.threads, snap.facts.local[axis], snap.facts.max_groups[axis]) {
                    checks.push(Check {
                        rule: Rule::IndirectGroups, part: axis as u8, outcome: Outcome::Tainted { pass },
                        value: Some(u64::from(word)), reason: None, guards: Vec::new(),
                        blockers: vec![Blocker {
                            source: "observed_versioned_buffer", writer: None, base: snap.range.base + 4 * axis as u64,
                            len: 4, epoch: snap.facts.epoch,
                        }],
                        native_predicate: None,
                    });
                }
            }
        }
    }

    pub(crate) fn snapshot(
        &mut self, at: At, range: GuestRange, facts: Indirect, source: Result<BufRef, &'static str>, recorder: &dyn Recorder,
    ) {
        let recorded = self.record_snapshot(at, range, facts, source, recorder);
        if let Err(reason) = recorded {
            self.check(at, Rule::ArgumentSnapshot, 0, Outcome::Unresolved(reason), None);
        }
    }

    fn record_snapshot(
        &mut self, at: At, range: GuestRange, facts: Indirect, source: Result<BufRef, &'static str>, recorder: &dyn Recorder,
    ) -> Result<(), &'static str> {
        let src = source?;
        let cmd = recorder.what_if_transfer_cmd().ok_or("snapshot_recorder_unavailable")?;
        let recording = recorder.recording();
        let slot = self.transfer_budget.reserve(recording)?;
        if let Some(why) = self.transfer_unavailable {
            return Err(why);
        }
        if self.transfer.is_none() {
            match transfer::Buffer::new() {
                Ok(buf) => self.transfer = Some(buf),
                Err(why) => {
                    self.transfer_unavailable = Some(why);
                    return Err(why);
                }
            }
        }
        self.transfer.as_ref().expect("allocated snapshot buffer").record(cmd, src, slot);
        self.transfer_budget.recorded();
        self.snapshots.push(Snapshot { at, range, facts, slot });
        Ok(())
    }

    pub(crate) fn check(&mut self, at: At, rule: Rule, part: u8, outcome: Outcome, value: Option<u64>) {
        self.named(at, rule, part, outcome, value, None);
    }

    pub(crate) fn named(&mut self, at: At, rule: Rule, part: u8, outcome: Outcome, value: Option<u64>, reason: Option<&'static str>) {
        self.checks.entry(at).or_default().push(Check { rule, part, outcome, value, reason, guards: Vec::new(), blockers: Vec::new(), native_predicate: None });
    }

    pub(crate) fn guarded(&mut self, at: At, guard: &'static str, visit: impl FnOnce(&mut Scope)) {
        let start = self.checks.get(&at).map_or(0, Vec::len);
        visit(self);
        if let Some(checks) = self.checks.get_mut(&at) {
            for check in &mut checks[start..] {
                check.guards.push(guard);
            }
        }
    }

    pub(crate) fn result(&mut self, at: At, rule: Rule, part: u8, result: Result<(), &'static str>) {
        self.named(at, rule, part, Outcome::Exact(result.is_ok()), None, result.err());
    }

    pub(crate) fn indirect(&mut self, at: At, range: GuestRange, unrun: &Unrun, facts: Indirect) {
        self.early_indirect.remove(&at);
        self.evaluate_indirect(at, range, Some(unrun), facts);
    }

    pub(crate) fn early_indirect(&mut self, at: At, range: GuestRange, facts: Indirect) {
        self.early_indirect.insert(at, (range, facts));
    }

    fn evaluate_indirect(&mut self, at: At, range: GuestRange, unrun: Option<&Unrun>, facts: Indirect) {
        // Capture producer occurrences before the consumer can record its own writes.
        let writer_blockers = unrun.map_or_else(Vec::new, |unrun| {
            let end = range.base + range.len;
            let mut set = BTreeSet::new();
            for &(base, limit, writer, _) in &unrun.log {
                if base < end && range.base < limit {
                    let lo = base.max(range.base);
                    set.insert(Blocker {
                        source: "unrun_writer",
                        writer: (writer != Unrun::NO_CMD).then_some(writer),
                        base: lo, len: end.min(limit) - lo, epoch: facts.epoch,
                    });
                }
            }
            if unrun.unknown != 0 {
                for &writer in &unrun.unknown_cmds {
                    set.insert(Blocker { source: "writer_extent_unknown", writer: Some(writer), base: range.base, len: range.len, epoch: facts.epoch });
                }
                if unrun.unknown > unrun.unknown_cmds.len() as u64 {
                    set.insert(Blocker { source: "writer_log_incomplete", writer: None, base: range.base, len: range.len, epoch: facts.epoch });
                }
            }
            set.into_iter().collect::<Vec<_>>()
        });
        let writer = unrun.map_or(Outcome::Unresolved("packet_refused_before_argument_read"), |book| Outcome::Exact(!book.covers(range)));
        let checks = self.checks.entry(at).or_default();
        checks.push(Check { rule: Rule::ArgumentWriter, part: 0, outcome: writer, value: None, reason: None, guards: Vec::new(), blockers: writer_blockers.clone(), native_predicate: None });
        for (axis, start) in facts.start.into_iter().enumerate() {
            checks.push(Check {
                rule: Rule::DispatchStart, part: axis as u8,
                outcome: start.map_or(Outcome::Interval { pass_through: 0 }, |n| Outcome::Exact(n == 0)),
                value: start.map(u64::from), reason: None, guards: Vec::new(), blockers: Vec::new(),
                native_predicate: None,
            });
        }
        // The argument job checks every dimension even when a different dimension is zero.
        // The zero work predicate is separate from the argument job's validity predicates.
        let zero = if facts.values.contains(&Some(0)) {
            Outcome::Selector { taken: true, route: "zero_work" }
        } else if facts.values.into_iter().zip(facts.partial).all(|(value, (_, known_value))| value.unwrap_or(known_value) != 0) {
            Outcome::Selector { taken: false, route: "zero_work" }
        } else {
            Outcome::ZeroDepends
        };
        checks.push(Check { rule: Rule::DispatchZero, part: 0, outcome: zero, value: None, reason: None, guards: Vec::new(), blockers: Vec::new(), native_predicate: None });
        for axis in 0..3 {
            let value = facts.values[axis];
            let span = GuestRange { base: range.base + axis as u64 * 4, len: 4 };
            let mut sources = Vec::new();
            if value.is_none() {
                sources.extend(writer_blockers.iter().filter_map(|blocker| {
                    let lo = blocker.base.max(span.base);
                    let hi = (blocker.base + blocker.len).min(span.base + span.len);
                    (lo < hi).then(|| Blocker { base: lo, len: hi - lo, ..*blocker })
                }));
                if sources.is_empty() {
                    sources.push(Blocker { source: "argument_version_unavailable", writer: None, base: span.base, len: 4, epoch: facts.epoch });
                }
            }
            let outcome = if facts.start.iter().any(|start| start.is_some_and(|x| x != 0)) {
                Outcome::NotApplicable("nonzero_start")
            } else if facts.start.contains(&None) {
                Outcome::Unresolved("zero_start_unproved")
            } else {
                let outcome = indirect_group_outcome(value, facts.threads, facts.local[axis], facts.max_groups[axis]);
                match (outcome, facts.partial[axis]) {
                    (Outcome::Interval { pass_through }, (known_mask, known_value)) if known_mask != 0 =>
                        Outcome::MaskedInterval { pass_through, known_mask, known_value },
                    _ => outcome,
                }
            };
            checks.push(Check { rule: Rule::IndirectGroups, part: axis as u8, outcome, value: value.map(u64::from), reason: None, guards: Vec::new(), blockers: sources, native_predicate: None });
        }
    }

    fn canonical(&mut self, frame: &Frame) {
        for (at, (range, facts)) in std::mem::take(&mut self.early_indirect) {
            self.guarded(at, "indirect_launch_reaches_arguments", |shadow| shadow.evaluate_indirect(at, range, None, facts));
        }
        self.events.extend(frame.events.iter().cloned());
        for row in &frame.rows {
            let textures = row.evidence.pending_images.keys().filter_map(|(work, _)| match work {
                super::ImageWork::Texture(words, _) => Some(*words),
                _ => None,
            }).collect::<BTreeSet<_>>();
            for words in textures {
                let selectors = std::array::from_fn(|channel| Some(((words[3] >> (3 * channel)) & 7) as u16));
                crate::gpu::native_frame::images::what_if_components(self, row.at, selectors);
            }
            self.canonical.insert(row.at, (row.verdict, row.first.clone()));
            let blocked = self.residual.entry(row.at).or_default();
            for name in &row.evidence.unknown {
                if &**name != "indirect_args_words"
                    || !self.checks.get(&row.at).is_some_and(|checks| checks.iter().any(|check| check.rule == Rule::IndirectGroups)) {
                    blocked.insert(name.to_string());
                }
            }
            blocked.extend(row.evidence.pending_images.iter().map(|((work, check), n)| format!("image_pending:{work:?}:{check:?}:{n}")));
            if row.evidence.strict.values().any(|failure| failure.missing_writer) {
                blocked.insert("writer_identity_unavailable".to_owned());
            }
        }
    }

    fn report(self, frame: usize, text: &mut String, totals: &mut Summary) {
        let _ = writeln!(text, "# WHATIF v1 frame={frame} fence={}", if self.fenced { "complete" } else { "unobserved" });
        let mut reverse = BTreeMap::<Blocker, Vec<(At, Rule, u8, usize)>>::new();
        let mut per_reason = BTreeMap::<&str, BTreeMap<At, u8>>::new();
        let mut templates = BTreeMap::<(Outcome, &str), usize>::new();
        let mut used = BTreeSet::new();
        let mut shader_visits = BTreeSet::new();
        let mut classified = 0;
        let mut unresolved = 0;
        let mut open = self.tails.len() + self.events.len();
        let commands = self.packets.keys().chain(self.checks.keys()).chain(self.canonical.keys()).copied().collect::<BTreeSet<_>>();
        for at in &commands {
            let _ = write!(text, "command={} frame={frame} submit={} packet={:#x}", Command(*at), at.submit, at.packet);
            if let Some(packet) = self.packets.get(at) {
                let _ = write!(text, " opcode={:#x} header={:#x} words={} predicated={}", packet.opcode, packet.header, packet.words, packet.predicated);
                if let Some((flow, private_opcode)) = packet.end {
                    let _ = write!(text, " reader_flow={flow:?} private_opcode={private_opcode:?}");
                }
            }
            if let Some((verdict, first)) = self.canonical.get(at) {
                let _ = write!(text, " verdict={verdict:?} first={first:?}");
            }
            text.push('\n');
            let mut occurrences = BTreeMap::new();
            for check in self.checks.get(at).into_iter().flatten() {
                used.insert(check.rule);
                let occurrence = occurrences.entry((check.rule, check.part)).or_insert(0usize);
                let (id, default_reason, _) = check.rule.metadata();
                let reason = check.reason.unwrap_or(default_reason);
                if let Rule::WifTrans(_) = check.rule {
                    shader_visits.insert((id, reason));
                }
                if reason != "-" && let Some(category) = category(check.outcome, !check.guards.is_empty()) {
                    *per_reason.entry(reason).or_default().entry(*at).or_default() |= category;
                }
                if matches!(check.outcome, Outcome::Unresolved(_) | Outcome::ProbeOverflow { .. }) { unresolved += 1; } else { classified += 1; }
                let size = templates.len();
                let template = *templates.entry((check.outcome, reason)).or_insert(size);
                let _ = write!(text, "check={id} part={} occurrence={} template={template}", check.part, *occurrence);
                if check.has_native_predicate() {
                    text.push_str(" native_predicate=true");
                    if let Some((predicate, branch, pass)) = check.decisive_branch() {
                        let _ = write!(text, " predicate={predicate} branch={branch} branch_pass={pass}");
                    }
                }
                if let Some(value) = check.value {
                    let _ = write!(text, " operand={value}");
                }
                for guard in check.guards.iter().rev() {
                    let _ = write!(text, " applicability={guard}");
                }
                if !check.blockers.is_empty() {
                    text.push_str(" blockers=[");
                    for blocker in &check.blockers {
                        let _ = write!(text, "{};", DescribeBlocker(*blocker));
                        reverse.entry(*blocker).or_default().push((*at, check.rule, check.part, *occurrence));
                    }
                    text.push(']');
                }
                text.push('\n');
                *occurrence += 1;
            }
            for check in self.residual.get(at).into_iter().flatten() {
                let _ = writeln!(text, "check={check:?} mode=unvisited outcome=UNRESOLVED coverage=operands_or_evaluator_unavailable");
                unresolved += 1;
            }
            // Uncatalogued children can exist even after a successful command. A
            // missing visitor cannot manufacture a pass or a coverage denominator.
            let family = match self.packets.get(at).map(|p| p.opcode) {
                Some(crate::hle::libs::agc_cmd::op::DISPATCH_DIRECT | crate::hle::libs::agc_cmd::op::DISPATCH_INDIRECT) =>
                    "registers,program,translator,bindings,recording,device_use",
                _ => "reader_routes,registers,pipeline_state,images,bindings,recording",
            };
            let _ = writeln!(text, "subtree=UNRESOLVED families={family} coverage=inventory_open");
            open += 1;
        }
        for rule in used {
            let (id, _, source) = rule.metadata();
            let _ = writeln!(text, "rule={id} source={source:?}");
        }
        let mut choices = templates.into_iter().collect::<Vec<_>>();
        choices.sort_unstable_by_key(|(_, id)| *id);
        for ((outcome, reason), id) in choices {
            let _ = writeln!(text, "template={id} {}", template_for(outcome, reason));
        }
        for (blocker, waiters) in reverse {
            let _ = write!(text, "blocker={} waiters=[", DescribeBlocker(blocker));
            for (at, rule, part, occurrence) in waiters {
                let _ = write!(text, "{}/{}/{part}/{occurrence};", Command(at), rule.metadata().0);
            }
            text.push_str("]\n");
        }
        for (at, end, cause) in self.tails {
            if let Some(end) = end {
                let _ = writeln!(text, "stream_tail={} bytes=[{:#x},{end:#x}) outcome=UNRESOLVED cause={cause}", Command(at), at.packet);
            } else {
                let _ = writeln!(text, "stream_tail={} bytes=[{:#x},unknown) outcome=UNRESOLVED cause={cause}", Command(at), at.packet);
            }
            unresolved += 1;
            open += 1;
        }
        self.shader_checks.report(text);
        wiftrans::coverage(&shader_visits, text);
        for cause in self.events {
            let _ = writeln!(text, "frame_event={cause:?} coverage=unattributed");
        }
        for (reason, commands) in per_reason {
            let counts = CategoryCounts::of(commands.into_values());
            counts.text(text, reason);
            totals.reasons.entry(reason.to_owned()).or_default().add(counts);
        }
        let _ = writeln!(text, "coverage catalog=imgsplit-52d2f53f/whatif-v1 expected=unknown classified={classified} unresolved={unresolved} open_subtrees={open} full_domain=no all_checks_accounted=no all_future_failures_bounded=no");
        let transfer_bytes = self.transfer_budget.recorded_count() * 12;
        let transfer_batches = self.transfer_budget.recording_count();
        let allocation = self.transfer.as_ref().map_or(0, |b| b.allocation);
        let _ = writeln!(text, "snapshot_cost copies={} payload_bytes={transfer_bytes} recordings={transfer_batches} allocation_bytes={allocation} additional_submits=0",
            self.transfer_budget.recorded_count());
        let cost = self.private_shader_cost;
        let _ = writeln!(text, "shader_probe_cost jobs={} submits={} invocations={} vertex_requests={} pixel_requests={} bytes={} elapsed_us={}",
            cost.jobs, cost.submits, cost.compute_invocations, cost.vertices, cost.covered_pixels, cost.bytes, cost.elapsed_us);
        totals.frames += 1;
        totals.classified += classified;
        totals.unresolved += unresolved;
        totals.open += open;
        totals.snapshot_bytes += transfer_bytes;
        totals.snapshot_recordings += transfer_batches;
        totals.scratch_dispatches += cost.jobs;
    }
}

impl Check {
    fn decisive_branch(&self) -> Option<(&'static str, &'static str, bool)> {
        match self.native_predicate? {
            NativePredicate::Reader(visit) => visit.decisive_branch(),
            NativePredicate::Stage(visit) => visit.decisive_branch(),
        }
    }

    fn has_native_predicate(&self) -> bool {
        let Rule::WifTrans(rule) = self.rule else { return false };
        match self.native_predicate {
            Some(NativePredicate::Reader(visit)) => {
                let (check, outcome, operand, _) = visit.evidence();
                check == rule && outcome == self.outcome && Some(operand) == self.value
            }
            Some(NativePredicate::Stage(visit)) => visit.certifies(rule, self.outcome),
            None => false,
        }
    }
}

fn indirect_group_outcome(value: Option<u32>, threads: bool, local: Option<u32>, limit: u32) -> Outcome {
    // VUID-VkDispatchIndirectCommand-x-00417 (Y/Z 00418/00419): "must be less
    // than or equal to" maxComputeWorkGroupCount for the corresponding axis.
    // JOB_ARGS uses ceil(threads / max(1, local)) with a 64-bit numerator.
    // For every u32 word and positive local, ceil(word/local) <= limit iff
    // word <= limit*local. The product fits u64 even at both u32 maxima.
    let scale = if threads {
        let Some(local) = local else { return Outcome::Unresolved("local_size_unproved"); };
        local.max(1)
    } else {
        1
    };
    let pass_through = (u64::from(limit) * u64::from(scale)).min(u64::from(u32::MAX)) as u32;
    value.map_or(Outcome::Interval { pass_through }, |word| Outcome::Exact(word <= pass_through))
}

struct Command(At);

impl std::fmt::Display for Command {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "q{}:s{}:#{}", self.0.queue, self.0.submit, self.0.seq)
    }
}

struct DescribeBlocker(Blocker);

impl std::fmt::Display for DescribeBlocker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let b = self.0;
        write!(f, "{}@", b.source)?;
        match b.writer {
            Some(writer) => write!(f, "writer={writer}")?,
            None => f.write_str("writer=?")?,
        }
        write!(f, "/{:#x}+{}/epoch={}", b.base, b.len, b.epoch)
    }
}

fn template_for(result: Outcome, reason: &str) -> String {
    let label = |pass| if pass { "PASS" } else { "FAIL" };
    match result {
        Outcome::Exact(pass) => format!("mode=EXACT outcome={} reason={reason}", label(pass)),
        Outcome::Selector { taken, route } => format!("mode=EXACT selector={route} taken={taken}"),
        Outcome::Policy { pass } => {
            let outcome = if pass { "PASSES-FOR-ALL" } else { "FAILS-FOR-ALL" };
            format!("mode=OVER-VALUES outcome={outcome} domain={reason}")
        }
        Outcome::Disposition { route, encodings: None } =>
            format!("mode=EXACT outcome=DISPOSITION route={route}"),
        Outcome::Disposition { route, encodings: Some(bits) } =>
            format!("mode=OVER-VALUES outcome=DISPOSITION route={route} field_encoding_bits={bits:#x} reason={reason}"),
        Outcome::Assumed { pass, proof } => format!("mode=ASSUMED({proof}) outcome={} reason={reason}", label(pass)),
        Outcome::Tainted { pass } => format!("mode=ASSUMED(argument_equals_versioned_buffer_word) outcome={} sample_only=true reason={reason}", label(pass)),
        Outcome::Interval { pass_through: u32::MAX } =>
            format!("mode=OVER-VALUES outcome=PASSES-FOR-ALL domain=u32 pass=0..=4294967295 coverage=encoded_domain reason={reason}"),
        Outcome::Interval { pass_through } =>
            format!("mode=OVER-VALUES outcome=DEPENDS domain=u32 pass=0..={pass_through} fail={}..=4294967295 coverage=encoded_domain reason={reason}", pass_through + 1),
        Outcome::MaskedInterval { pass_through, known_mask, known_value } => {
            let (min, max) = (known_value, known_value | !known_mask);
            let result = if min > pass_through { "FAILS-FOR-ALL" } else if max <= pass_through { "PASSES-FOR-ALL" } else { "DEPENDS" };
            format!("mode=OVER-VALUES outcome={result} domain=u32&(mask={known_mask:#x},value={known_value:#x}) pass_if=word<={pass_through} min={min} max={max} coverage=encoded_domain reason={reason}")
        }
        Outcome::Finite { encodings, pass_bits } => {
            let all = bit_set(encodings);
            let result = if pass_bits == 0 { "FAILS-FOR-ALL" } else if pass_bits == all { "PASSES-FOR-ALL" } else { "DEPENDS" };
            format!("mode=OVER-VALUES outcome={result} domain=0..{} pass_bits={pass_bits:#x} fail_bits={:#x} coverage=exhaustive reason={reason}", encodings - 1, all & !pass_bits)
        }
        Outcome::SampleModes { feasible, pass_bits } => {
            let result = if pass_bits == 0 { "FAILS-FOR-ALL" } else if pass_bits == feasible { "PASSES-FOR-ALL" } else { "DEPENDS" };
            format!("mode=OVER-VALUES outcome={result} domain=aa_log2:0..7,ps_iter_samples:0..7 bit=aa_log2*8+ps_iter_samples feasible_bits={feasible:#x} pass_bits={pass_bits:#x} fail_bits={:#x} coverage=exhaustive reason={reason}", feasible & !pass_bits)
        }
        Outcome::UserSgprCounts { feasible, pass_bits } => {
            let result = if pass_bits == 0 { "FAILS-FOR-ALL" } else if pass_bits == feasible { "PASSES-FOR-ALL" } else { "DEPENDS" };
            format!("mode=OVER-VALUES outcome={result} domain=USER_SGPR:0..63 effective=min(field,32) feasible_bits={feasible:#x} pass_bits={pass_bits:#x} fail_bits={:#x} coverage=exhaustive reason={reason}", feasible & !pass_bits)
        }
        Outcome::ProgramEnable { known_mask, known_bits } => {
            let result = if known_bits != 0 { "PASSES-FOR-ALL" } else { "DEPENDS" };
            let fail = if known_bits == 0 { "MEM_BASE==0" } else { "empty" };
            format!("mode=OVER-VALUES outcome={result} domain=MEM_BASE:u40 known_mask={known_mask:#x} known_bits={known_bits:#x} pass=MEM_BASE!=0 fail={fail} coverage=exact_partition reason={reason}")
        }
        Outcome::InterfaceDomain { success_possible, failure_possible } => {
            let result = match (success_possible, failure_possible) {
                (true, true) => "DEPENDS", (true, false) => "PASSES-FOR-ALL", _ => "FAILS-FOR-ALL",
            };
            let pass = if success_possible { "all_pin_and_choice_rows_pass" } else { "empty" };
            let fail = if failure_possible { "any_pin_or_choice_row_fails" } else { "empty" };
            format!("mode=OVER-VALUES outcome={result} domain=stage_interface_fields pass={pass} fail={fail} coverage=exact_partition reason={reason}")
        }
        Outcome::StageSpecDomain { passes, fails } => {
            let result = match (passes, fails) {
                (true, true) => "DEPENDS",
                (true, false) => "PASSES-FOR-ALL",
                _ => "FAILS-FOR-ALL",
            };
            format!("mode=OVER-VALUES outcome={result} domain=graphics_stage_register_fields pass_possible={passes} fail_possible={fails} reason={reason}")
        }
        Outcome::PacketExtentDomain { counted_passes, single_fits } => {
            let result = if single_fits || counted_passes != 0 { "DEPENDS" } else { "FAILS-FOR-ALL" };
            format!("mode=OVER-VALUES outcome={result} domain=pm4_type:u2,count:u14 type0_pass_count_below={counted_passes} type1=undefined type2_fits={single_fits} type3_pass_count_below={} type3_count_0x3fff_fits={single_fits} coverage=exact_partition reason={reason}", counted_passes.min(0x3fff))
        }
        Outcome::VertexOutputDomain { reads_layout } => {
            if reads_layout {
                format!("mode=OVER-VALUES outcome=DEPENDS domain=PA_CL_VS_OUT_CNTL:u32 mask=0xefffff pass=layout_constraints_met fail=any_layout_constraint_violated pass_example=0x0 fail_example=0x1 coverage=exact_partition reason={reason}")
            } else {
                format!("mode=OVER-VALUES outcome=PASSES-FOR-ALL domain=PA_CL_VS_OUT_CNTL:u32 pass=all fail=empty selector=no_extra_position_export coverage=exact_partition reason={reason}")
            }
        }
        Outcome::MaskEqual { mask, expected } =>
            format!("mode=OVER-VALUES outcome=DEPENDS domain=u32 pass=(word&{mask:#x})=={expected:#x} fail=(word&{mask:#x})!={expected:#x} coverage=exact_partition reason={reason}"),
        Outcome::WordEquality =>
            format!("mode=OVER-VALUES outcome=DEPENDS domain=u32xu32 pass=left==right fail=left!=right coverage=exact_partition reason={reason}"),
        Outcome::PairOffsets { pairs, last_register } =>
            format!("mode=OVER-VALUES outcome=DEPENDS domain={pairs}xu16 pass=all_offsets<={last_register} fail=any_offset>{last_register} coverage=exact_partition reason={reason}"),
        Outcome::MaskedBranch { func, mask, reference, can_take, can_skip } => {
            let result = match (can_take, can_skip) {
                (true, true) => "DEPENDS",
                (true, false) => "PASSES-FOR-ALL",
                _ => "FAILS-FOR-ALL",
            };
            format!("mode=OVER-VALUES outcome={result} domain=u64 guard=agc_compare_{func}(word&{mask:#x},{reference:#x}) coverage=exact_partition reason={reason}")
        }
        Outcome::BranchTargets { func, mask, reference, feasible, pass } => {
            let result = if pass == 0 { "FAILS-FOR-ALL" } else if pass == feasible { "PASSES-FOR-ALL" } else { "DEPENDS" };
            format!("mode=OVER-VALUES outcome={result} domain=u64 select=agc_compare_{func}(word&{mask:#x},{reference:#x}) pass_routes={pass:#x} fail_routes={:#x} false_bit=0 true_bit=1 coverage=exact_partition reason={reason}", feasible & !pass)
        }
        Outcome::ProbeObserved { groups, pc, register, missing_users, slot, hits, identity } =>
            format!("mode=PROBE outcome={} groups={groups:?} pc={pc:#x} register_word={register} slot={slot} invocation={identity:?} hits={hits} zero_filled_user_mask={missing_users:#x} coverage=sampled", if hits == 1 { "PASS" } else { "FAIL" }),
        Outcome::ProbeOverflow { reserved, slots } =>
            format!("mode=PROBE outcome=UNRESOLVED coverage={reason} reserved={reserved} slots={slots}"),
        Outcome::ZeroDepends =>
            "mode=OVER-VALUES outcome=DEPENDS guard=any_count_zero pass=any_missing_word_zero fail=all_missing_words_nonzero coverage=encoded_domain".to_owned(),
        Outcome::NotApplicable(selector) => format!("mode=EXACT outcome=N/A selector={selector}"),
        Outcome::Unresolved(cause) => format!("mode=OVER-VALUES outcome=UNRESOLVED coverage={cause} reason={reason}"),
    }
}

fn bit_set(encodings: u8) -> u64 {
    u64::MAX >> (64 - encodings)
}

fn category(outcome: Outcome, conditional: bool) -> Option<u8> {
    match outcome {
        Outcome::Exact(false) if conditional => Some(2),
        Outcome::Exact(false) => Some(1),
        Outcome::Assumed { pass: false, .. } => Some(2),
        Outcome::Interval { pass_through } if pass_through != u32::MAX => Some(4),
        Outcome::MaskedInterval { pass_through, known_mask, known_value } if known_value | !known_mask > pass_through =>
            Some(if known_value > pass_through && conditional { 2 } else if known_value > pass_through { 1 } else { 4 }),
        Outcome::Finite { encodings, pass_bits } if pass_bits == 0 || pass_bits != bit_set(encodings) =>
            Some(if pass_bits == 0 { if conditional { 2 } else { 1 } } else { 4 }),
        Outcome::SampleModes { feasible, pass_bits } if pass_bits != feasible => Some(if pass_bits == 0 { 2 } else { 4 }),
        Outcome::UserSgprCounts { feasible, pass_bits } if pass_bits != feasible => Some(if pass_bits == 0 { 2 } else { 4 }),
        Outcome::ProgramEnable { known_bits: 0, .. } => Some(4),
        Outcome::InterfaceDomain { success_possible, failure_possible: true } => Some(if success_possible { 4 } else { 2 }),
        Outcome::StageSpecDomain { passes, fails: true } => Some(if passes { 4 } else { 2 }),
        Outcome::PacketExtentDomain { counted_passes, single_fits } =>
            Some(if single_fits || counted_passes != 0 { 4 } else { 2 }),
        Outcome::VertexOutputDomain { reads_layout: true } => Some(4),
        Outcome::MaskEqual { .. } | Outcome::WordEquality | Outcome::PairOffsets { .. } => Some(4),
        Outcome::MaskedBranch { can_take: true, can_skip: true, .. } => Some(4),
        Outcome::BranchTargets { feasible, pass, .. } if pass != feasible => Some(if pass == 0 { 2 } else { 4 }),
        Outcome::Tainted { pass: false } => Some(8),
        Outcome::ProbeObserved { .. } | Outcome::ProbeOverflow { .. } => Some(8),
        Outcome::Unresolved(_) => Some(8),
        _ => None,
    }
}

#[derive(Default)]
struct CategoryCounts {
    now: usize,
    assumed: usize,
    dependent: usize,
    unresolved: usize,
    overlap: usize,
    union: usize,
}

impl CategoryCounts {
    fn of(masks: impl Iterator<Item = u8>) -> Self {
        let mut result = Self::default();
        for mask in masks {
            result.now += usize::from(mask & 1 != 0);
            result.assumed += usize::from(mask & 2 != 0);
            result.dependent += usize::from(mask & 4 != 0);
            result.unresolved += usize::from(mask & 8 != 0);
            result.overlap += usize::from(mask.count_ones() > 1);
            result.union += 1;
        }
        result
    }

    fn add(&mut self, other: Self) {
        self.now += other.now;
        self.assumed += other.assumed;
        self.dependent += other.dependent;
        self.unresolved += other.unresolved;
        self.overlap += other.overlap;
        self.union += other.union;
    }

    fn text(&self, text: &mut String, reason: &str) {
        let _ = writeln!(text, "whatif_reason={reason:?} failing_now={} failing_after_assumptions={} value_dependent={} unresolved={} overlap={} union={}",
            self.now, self.assumed, self.dependent, self.unresolved, self.overlap, self.union);
    }
}

#[derive(Default)]
pub(crate) struct Summary {
    frames: usize,
    classified: usize,
    unresolved: usize,
    open: usize,
    snapshot_bytes: usize,
    snapshot_recordings: usize,
    scratch_dispatches: usize,
    reasons: BTreeMap<String, CategoryCounts>,
}

impl Summary {
    fn text(&self, text: &mut String) {
        let _ = writeln!(text, "# WHATIF v1 scope={} frames={} classified={} unresolved={} open_subtrees={} scratch_dispatches={} snapshot_bytes={} snapshot_recordings={}",
            if self.frames == 0 { "empty" } else { "frames_visited" }, self.frames, self.classified, self.unresolved, self.open, self.scratch_dispatches, self.snapshot_bytes, self.snapshot_recordings);
        for (reason, counts) in &self.reasons {
            counts.text(text, reason);
        }
    }
}
