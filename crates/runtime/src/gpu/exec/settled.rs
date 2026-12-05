//! RRES.29: one "settled" query for the reads of a part (P3a's words, 7B's shader write reach).
//!
//! Native part: the decision rule (`settle`, a pure function in a fixed order that returns `Proven`
//! only at the end of one straight-line path) and the `SettleSource` seam. transitional: old-core
//! source, removed with the old core: `ExecSource`, which answers the seam from the old core's
//! executor state. Native replacement: our own per-range writer tracker keyed to Vulkan timeline
//! values behind the same seam.
//!
//! A caller takes `settle_epoch(&source)` before its first guest read, reads, then asks
//! `settled(&source, reads, span, &epoch)` once, after its last read. The epoch is the source's own
//! (`SettleSource::Epoch`); nothing outside the source looks inside it. `Exec::settle_epoch` and `Exec::settled`
//! are thin wrappers over the old-core source. Unknown always refuses by name.
#![allow(dead_code)]

use super::{done_seq, next_seq, region_mask, Exec, RangeLog, CP_WRITES, INFLIGHT, NOTE_REGIONS};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(test)]
mod tests;

/// (base, bytes), as `Exec::sync_for` takes them.
pub(in crate::gpu) type GuestRange = (u64, u64);

/// `full`: every range the caller read. `uncovered`: `full` minus the words the caller took through
/// the forward overlay (rule F: same evaluation pass, same thread, refusing on any Unknown).
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu) struct Reads<'a> {
    pub full: &'a [GuestRange],
    pub uncovered: &'a [GuestRange],
}

/// A packet from the command buffer: its address, raw header and first two payload dwords.
/// Each absent payload dword is zero. The settle rule classifies the packet from these values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct SpanPacket {
    pub at: u64,
    pub header: u32,
    pub first: u32,
    pub second: u32,
}

/// The span between part open and the part's last member, or a point read (no later member).
/// `Unread`: the caller could not list the span.
///
/// `Packets` lists every packet in strictly increasing address order and the addresses of its member draws.
/// An empty or unordered list is refused as `SpanUnread`. Draws outside the member list are writers.
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu) enum Span<'a> {
    Point,
    Packets { packets: &'a [SpanPacket], members: &'a [u64] },
    /// `Packets`' contiguity rule, with the caller's own packets named by exact address and role (see `own_class`).
    /// Every packet that is not listed in `own` keeps the `Packets` allowlist, an unlisted draw included.
    Own { packets: &'a [SpanPacket], own: &'a [OwnPacket<'a>] },
    Unread,
}

/// What the caller read of the registers that decide whether a member draw can write guest memory without a shader
/// store: streamout (0x2e5, 0x2e6) and the stage mode (0x290, 0x2d5), as they stand at that draw, pair loads included.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct MemberProof {
    pub so_2e5: u32,
    pub so_2e6: u32,
    pub stage_290: u32,
    pub stage_2d5: u32,
}

/// Bit 23 of 0x2d5 is the one stage-mode bit that writes nothing.
const STAGE_2D5_FREE: u32 = 1 << 23;

impl MemberProof {
    fn streamout_off(&self) -> bool {
        self.so_2e5 == 0 && self.so_2e6 == 0
    }

    fn stages_off(&self) -> bool {
        self.stage_290 == 0 && self.stage_2d5 & !STAGE_2D5_FREE == 0
    }
}

/// What an own packet is, and the proof its role needs.
/// `Member`: a DRAW_INDEX_OFFSET_2 (5 dwords). The shader writes of a member are read as none by the caller's lookup,
/// so only the registers of `proof` can make it write; a missing proof refuses.
/// `PairLoad`: a LOAD_CONTEXT_REG_INDEX (4 dwords); it writes registers, so it needs the shadow state proved off.
/// `Fill`: a compute DISPATCH_DIRECT that writes `writes` and nothing else (from the dispatch's own write facts).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum OwnRole<'a> {
    Member { proof: Option<MemberProof> },
    PairLoad,
    Fill { writes: &'a [GuestRange] },
}

/// One packet of the span the caller owns: its exact address and role. The rule trusts only the header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct OwnPacket<'a> {
    pub at: u64,
    pub role: OwnRole<'a>,
}

/// What `Unknown::InSpanWriter` reports as `opcode` for packets whose header, not their opcode, refused them.
/// Reporting labels only: `span_class` never reads them as input.
pub(in crate::gpu) const REPORT_PRIVATE_NOP: u32 = 0x100 | crate::hle::libs::agc_cmd::op::NOP;
/// Added to the opcode of a predicated packet (header bit 0).
pub(in crate::gpu) const REPORT_PREDICATED: u32 = 0x200;
/// Added to the header's type (`header >> 30`) for a packet that is not type 3.
pub(in crate::gpu) const REPORT_NOT_TYPE3: u32 = 0x400;
/// Added to the opcode when register shadowing could write guest memory.
pub(in crate::gpu) const REPORT_SHADOWING: u32 = 0x800;

// Bit 31 updates the shadow enables. All other bits are clear when shadowing is disabled.
const SHADOW_DISABLE: u32 = 0x8000_0000;

/// The facts of an epoch the pure rule copies into a proof, whatever the source's epoch holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct EpochFacts {
    pub executor: u64,
    pub batch: u64,
    pub done: u64,
    pub map_gen: u64,
}

/// transitional: old-core source, removed with the old core. What the old core's caller read on its own thread
/// before its first guest read (section 3 of the spec). Plain values: no lock, no allocation, about 2.1 KiB on
/// the stack.
#[must_use]
pub(in crate::gpu) struct ExecEpoch {
    executor: u64,
    batch: u64,
    last_seq: u64,
    own_gen: u64,
    /// The worker chunk's part (+ 1, shifted) and whether it is past its run's first event; 0: none.
    ev: u32,
    done: u64,
    next_seq: u64,
    map_gen: u64,
    home_backs: u64,
    home_drops: u64,
    c4_releases: u64,
    cp_regions: [u64; NOTE_REGIONS],
    run_writes: u32,
    _thread: PhantomData<*const ()>,
}

/// What the executor itself holds (plain fields).
#[derive(Clone, Copy)]
pub(super) struct OwnFacts {
    pub executor: u64,
    pub batch: u64,
    pub last_seq: u64,
    pub own_gen: u64,
    pub ev: u32,
    pub run_writes: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Settled {
    Proven(Proof),
    Unknown(Unknown),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Proof {
    pub executor: u64,
    pub batch: u64,
    pub epoch_done: u64,
    pub done: u64,
    pub next_seq: u64,
    pub map_gen: u64,
    pub span_packets: u32,
}

/// Why a range is not proven settled. Checked in the order of the variants (see `settle`); the first hit
/// returns. `name` is the stable token a receipt prints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Unknown {
    Range,
    EpochForeign,
    Recorder2,
    ExecState,
    Config(&'static str),
    MapMoved,
    SpanUnread,
    InSpanWriter { at: u64, opcode: u32 },
    /// Own list: an address that is not the start of a listed packet.
    OwnAbsent { at: u64 },
    /// Own list: not strictly increasing by address.
    OwnDuplicate { at: u64 },
    /// An own packet whose header is not the role's exact header.
    OwnShape { at: u64, opcode: u32 },
    /// A member without a proof, or with streamout registers set.
    OwnStreamout { at: u64 },
    /// A member with stage-mode registers set.
    OwnStages { at: u64 },
    /// A read overlaps the fill's writes.
    OwnFillOverlap { at: u64 },
    /// A fill with no proven write set.
    OwnFillUnproven { at: u64 },
    HeldPage,
    HomeStale,
    Busy(&'static str),
    OpenBatch,
    ClosedBatch,
    ParkedBatch,
    CpwOpen,
    OwnInflight { seq: u64 },
    QueueInflight { seq: u64 },
    CpDeferred { seq: u64 },
    RunWrites,
    EarlierPart,
    NativeWriter,
    AfterEpoch { source: &'static str },
}

/// The switches under which the old core skips a wait (`Config`).
pub(super) const CONFIGS: [&str; 4] = ["skip_read_waits", "rc3_rdexact", "foreign_gpu_wait", "gpu_stage_words"];
/// The locks a query will not wait for (`Busy`).
pub(super) const BUSY: [&str; 4] = ["write_log", "cp_log", "homes", "homes_snap"];
/// What moved since the epoch (`AfterEpoch`).
pub(super) const SOURCES: [&str; 6] = ["own_batch", "completed", "cp_log", "home_write_back", "held_release", "run_writes"];

impl Unknown {
    /// Every name `name` can return, in a fixed order (rows print these).
    pub(in crate::gpu) const ALL: &'static [&'static str] = &[
        "range", "epoch_foreign", "recorder2", "exec_state",
        "config_skip_read_waits", "config_rc3_rdexact", "config_foreign_gpu_wait", "config_gpu_stage_words", "config_other",
        "map_moved", "span_unread", "in_span_writer",
        "own_absent", "own_duplicate", "own_shape", "own_streamout", "own_stages", "own_fill_overlap", "own_fill_unproven",
        "held_page", "home_stale",
        "busy_write_log", "busy_cp_log", "busy_homes", "busy_homes_snap", "busy_other",
        "open_batch", "closed_batch", "parked_batch", "cpw_open", "own_inflight", "queue_inflight", "cp_deferred",
        "run_writes", "earlier_part", "native_writer",
        "after_epoch_own_batch", "after_epoch_completed", "after_epoch_cp_log", "after_epoch_home_write_back",
        "after_epoch_held_release", "after_epoch_run_writes", "after_epoch_other",
    ];

    /// The stable short name of the cause, for receipts.
    pub(in crate::gpu) fn name(&self) -> &'static str {
        fn pick(token: &str, tokens: &[&str], names: &[&'static str], other: &'static str) -> &'static str {
            tokens.iter().position(|t| *t == token).map_or(other, |i| names[i])
        }
        match *self {
            Unknown::Range => "range",
            Unknown::EpochForeign => "epoch_foreign",
            Unknown::Recorder2 => "recorder2",
            Unknown::ExecState => "exec_state",
            Unknown::Config(t) => pick(t, &CONFIGS, &["config_skip_read_waits", "config_rc3_rdexact", "config_foreign_gpu_wait", "config_gpu_stage_words"], "config_other"),
            Unknown::MapMoved => "map_moved",
            Unknown::SpanUnread => "span_unread",
            Unknown::InSpanWriter { .. } => "in_span_writer",
            Unknown::OwnAbsent { .. } => "own_absent",
            Unknown::OwnDuplicate { .. } => "own_duplicate",
            Unknown::OwnShape { .. } => "own_shape",
            Unknown::OwnStreamout { .. } => "own_streamout",
            Unknown::OwnStages { .. } => "own_stages",
            Unknown::OwnFillOverlap { .. } => "own_fill_overlap",
            Unknown::OwnFillUnproven { .. } => "own_fill_unproven",
            Unknown::HeldPage => "held_page",
            Unknown::HomeStale => "home_stale",
            Unknown::Busy(t) => pick(t, &BUSY, &["busy_write_log", "busy_cp_log", "busy_homes", "busy_homes_snap"], "busy_other"),
            Unknown::OpenBatch => "open_batch",
            Unknown::ClosedBatch => "closed_batch",
            Unknown::ParkedBatch => "parked_batch",
            Unknown::CpwOpen => "cpw_open",
            Unknown::OwnInflight { .. } => "own_inflight",
            Unknown::QueueInflight { .. } => "queue_inflight",
            Unknown::CpDeferred { .. } => "cp_deferred",
            Unknown::RunWrites => "run_writes",
            Unknown::EarlierPart => "earlier_part",
            Unknown::NativeWriter => "native_writer",
            Unknown::AfterEpoch { source } => pick(source, &SOURCES, &["after_epoch_own_batch", "after_epoch_completed", "after_epoch_cp_log", "after_epoch_home_write_back", "after_epoch_held_release", "after_epoch_run_writes"], "after_epoch_other"),
        }
    }

    /// The position of `name` in `ALL`.
    pub(in crate::gpu) fn slot(&self) -> usize {
        let n = self.name();
        Unknown::ALL.iter().position(|a| *a == n).unwrap_or(Unknown::ALL.len() - 1)
    }
}

/// What moved since the epoch, one per `AfterEpoch` source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Moved {
    OwnBatch,
    Completed,
    CpLog,
    HomeWriteBack,
    HeldRelease,
    RunWrites,
}

impl Moved {
    pub(in crate::gpu) fn token(self) -> &'static str {
        match self {
            Moved::OwnBatch => SOURCES[0],
            Moved::Completed => SOURCES[1],
            Moved::CpLog => SOURCES[2],
            Moved::HomeWriteBack => SOURCES[3],
            Moved::HeldRelease => SOURCES[4],
            Moved::RunWrites => SOURCES[5],
        }
    }
}

/// The seam: what the decision rule asks of whatever knows the GPU-ordered writes. Every method
/// answers about one source; `settle` asks them in a fixed order. `Err(token)` is a lock the query will
/// not wait for (`Unknown::Busy`). Source-neutral: the epoch is the source's own type (`Epoch`); the pure rule
/// reads only `EpochFacts` out of it. transitional: old-core source, removed with the old core (`ExecSource`).
pub(in crate::gpu) trait SettleSource {
    /// What the caller's thread reads before its first guest read. Plain values: no lock, no allocation.
    type Epoch;
    /// Takes the epoch (atomics and the source's own plain fields only: no lock, no allocation).
    fn take_epoch(&self) -> Self::Epoch;
    /// The facts a proof copies out of an epoch.
    fn facts(&self, epoch: &Self::Epoch) -> EpochFacts;
    /// The completed sequence and the next one to be handed out, read before the checks.
    fn clock(&self) -> (u64, u64);
    /// The epoch was not taken on this executor, or in this chunk.
    fn foreign(&self, epoch: &Self::Epoch) -> bool;
    fn recorder2(&self) -> bool;
    fn exec_state(&self) -> bool;
    /// A switch under which the old core skips a wait: its name.
    fn config(&self) -> Option<&'static str>;
    fn map_moved(&self, epoch: &Self::Epoch) -> bool;
    /// Front end 4 holds a page of the ranges, or may (held map not there).
    fn held_page(&self, uncovered: &[GuestRange]) -> bool;
    /// A home holds GPU-written parts not yet in guest memory over the ranges.
    fn home_stale(&self, uncovered: &[GuestRange]) -> Result<bool, &'static str>;
    fn open_batch(&self, uncovered: &[GuestRange]) -> bool;
    fn closed_batch(&self, uncovered: &[GuestRange]) -> bool;
    fn parked_batch(&self, uncovered: &[GuestRange]) -> bool;
    fn cpw_open(&self, uncovered: &[GuestRange]) -> bool;
    fn own_inflight(&self, uncovered: &[GuestRange]) -> Option<u64>;
    fn queue_inflight(&self, uncovered: &[GuestRange]) -> Result<Option<u64>, &'static str>;
    fn cp_deferred(&self, uncovered: &[GuestRange]) -> Result<Option<u64>, &'static str>;
    fn run_writes(&self, full: &[GuestRange], uncovered: &[GuestRange]) -> bool;
    fn earlier_part(&self, full: &[GuestRange]) -> bool;
    fn native_writer(&self) -> bool;
    fn moved(&self, which: Moved, epoch: &Self::Epoch, uncovered: &[GuestRange]) -> Result<bool, &'static str>;
}

/// The decision rule: pure, in a fixed order, the first hit returns. `Proven` only at the end of the one
/// straight-line path; there is no default arm and no helper whose "unknown" counts as clean.
pub(in crate::gpu) fn settle<S: SettleSource>(src: &S, reads: Reads<'_>, span: Span<'_>, epoch: &S::Epoch) -> Settled {
    use Unknown as U;
    let no = Settled::Unknown;
    if !reads.well_formed() {
        return no(U::Range);
    }
    let (full, un) = (reads.full, reads.uncovered);
    // (Before the checks: a writer issued after this is not ordered before the part, `Ring`.)
    let (done, next_seq) = src.clock();
    if src.foreign(epoch) {
        return no(U::EpochForeign);
    }
    if src.recorder2() {
        return no(U::Recorder2);
    }
    if src.exec_state() {
        return no(U::ExecState);
    }
    if let Some(name) = src.config() {
        return no(U::Config(name));
    }
    if src.map_moved(epoch) {
        return no(U::MapMoved);
    }
    let span_packets = match span {
        Span::Unread => return no(U::SpanUnread),
        Span::Point => 0,
        // (A part with a member has at least its own draw in the span: an empty list is a span not listed.)
        Span::Packets { packets: [], .. } => return no(U::SpanUnread),
        Span::Packets { packets, members } => {
            use crate::hle::libs::agc_cmd::op;

            // Contiguous: each packet starts where the one before it ends (checked lengths), so no packet of the
            // span can be left out between two listed ones; and every member is a listed packet.
            if packets.windows(2).any(|pair| packet_end(&pair[0]) != Some(pair[1].at))
                || members.iter().any(|m| !packets.iter().any(|p| p.at == *m))
            {
                return no(U::SpanUnread);
            }
            // The shadow state at span open is unknown.
            let mut shadow_off = false;
            for p in packets {
                if span_class(p, members, shadow_off) != SpanClass::Clean {
                    return no(U::InSpanWriter { at: p.at, opcode: span_report_opcode(p, shadow_off) });
                }
                if (p.header >> 8) & 0xFF == op::CONTEXT_CONTROL && p.second == SHADOW_DISABLE {
                    shadow_off = true;
                }
            }
            u32::try_from(packets.len()).unwrap_or(u32::MAX)
        }
        Span::Own { packets: [], .. } => return no(U::SpanUnread),
        Span::Own { packets, own } => {
            // The same contiguity as `Packets`, and the part has a member draw.
            if packets.windows(2).any(|pair| packet_end(&pair[0]) != Some(pair[1].at))
                || !own.iter().any(|o| matches!(o.role, OwnRole::Member { .. }))
            {
                return no(U::SpanUnread);
            }
            // The own list is strictly increasing, and every entry is a listed packet's start.
            if let Some(pair) = own.windows(2).find(|pair| pair[0].at >= pair[1].at) {
                return no(U::OwnDuplicate { at: pair[1].at });
            }
            if let Some(o) = own.iter().find(|o| packets.binary_search_by_key(&o.at, |p| p.at).is_err()) {
                return no(U::OwnAbsent { at: o.at });
            }
            let mut shadow_off = false;
            for p in packets {
                match own.binary_search_by_key(&p.at, |o| o.at) {
                    Ok(i) => {
                        if let Err(why) = own_class(p, own[i].role, shadow_off, full) {
                            return no(why);
                        }
                    }
                    Err(_) => {
                        if span_class(p, &[], shadow_off) != SpanClass::Clean {
                            return no(U::InSpanWriter { at: p.at, opcode: span_report_opcode(p, shadow_off) });
                        }
                    }
                }
                if (p.header >> 8) & 0xFF == crate::hle::libs::agc_cmd::op::CONTEXT_CONTROL && p.second == SHADOW_DISABLE {
                    shadow_off = true;
                }
            }
            u32::try_from(packets.len()).unwrap_or(u32::MAX)
        }
    };
    if src.held_page(un) {
        return no(U::HeldPage);
    }
    match src.home_stale(un) {
        Ok(false) => {}
        Ok(true) => return no(U::HomeStale),
        Err(token) => return no(U::Busy(token)),
    }
    if src.open_batch(un) {
        return no(U::OpenBatch);
    }
    if src.closed_batch(un) {
        return no(U::ClosedBatch);
    }
    if src.parked_batch(un) {
        return no(U::ParkedBatch);
    }
    if src.cpw_open(un) {
        return no(U::CpwOpen);
    }
    if let Some(seq) = src.own_inflight(un) {
        return no(U::OwnInflight { seq });
    }
    match src.queue_inflight(un) {
        Ok(None) => {}
        Ok(Some(seq)) => return no(U::QueueInflight { seq }),
        Err(token) => return no(U::Busy(token)),
    }
    match src.cp_deferred(un) {
        Ok(None) => {}
        Ok(Some(seq)) => return no(U::CpDeferred { seq }),
        Err(token) => return no(U::Busy(token)),
    }
    if src.run_writes(full, un) {
        return no(U::RunWrites);
    }
    if src.earlier_part(full) {
        return no(U::EarlierPart);
    }
    if src.native_writer() {
        return no(U::NativeWriter);
    }
    // What moved after the epoch (the writers that were pending when the caller read are gone from the logs).
    for which in [Moved::OwnBatch, Moved::Completed, Moved::CpLog, Moved::HomeWriteBack, Moved::HeldRelease, Moved::RunWrites] {
        match src.moved(which, epoch, un) {
            Ok(false) => {}
            Ok(true) => return no(U::AfterEpoch { source: which.token() }),
            Err(token) => return no(U::Busy(token)),
        }
    }
    let f = src.facts(epoch);
    Settled::Proven(Proof { executor: f.executor, batch: f.batch, epoch_done: f.done, done: done.max(f.done), next_seq, map_gen: f.map_gen, span_packets })
}

impl Reads<'_> {
    /// Every range ends below 2^64, and every uncovered range lies inside the union of the full ones.
    fn well_formed(&self) -> bool {
        let sound = |&(a, n): &GuestRange| a.checked_add(n).is_some();
        if !self.full.iter().all(sound) || !self.uncovered.iter().all(sound) {
            return false;
        }
        self.uncovered.iter().all(|&(a, n)| {
            let (mut pos, end) = (a, a + n);
            while pos < end {
                match self.full.iter().find(|&&(b, m)| b <= pos && pos < b + m) {
                    Some(&(b, m)) => pos = b + m,
                    None => return false,
                }
            }
            true
        })
    }
}

/// Where a packet ends: a header-only packet (count 0x3fff) is one dword, any other is header plus count + 1
/// payload dwords. None on overflow.
pub(super) fn packet_end(p: &SpanPacket) -> Option<u64> {
    let count = u64::from((p.header >> 16) & 0x3fff);
    let dwords = if count == 0x3fff { 1 } else { count + 2 };
    p.at.checked_add(4 * dwords)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SpanClass {
    Clean,
    Writer,
}

/// The allowlist of a span, decided from the raw packet and the shadow state proved so far.
/// Plain NOPs and member DRAW_INDEX_INDIRECT packets are clean. Register SETs are clean only
/// after CONTEXT_CONTROL disables shadowing. Other packets are refused unless allowed below.
pub(super) fn span_class(p: &SpanPacket, members: &[u64], shadow_off: bool) -> SpanClass {
    use crate::hle::libs::agc_cmd::{op, DS_MAGIC};
    let count = (p.header >> 16) & 0x3fff;
    let payload_dwords = count + 1;
    // Bit 0 is the predicate. Bit 1 selects compute shaders.
    if p.header >> 30 != 3 || p.header & 1 != 0 || count == 0x3fff {
        return SpanClass::Writer;
    }
    match (p.header >> 8) & 0xFF {
        op::CONTEXT_CONTROL if payload_dwords >= 2 && matches!(p.second, 0 | SHADOW_DISABLE) => SpanClass::Clean,
        op::SET_CONTEXT_REG | op::SET_SH_REG | op::SET_UCONFIG_REG if shadow_off => SpanClass::Clean,
        op::NOP if p.first != DS_MAGIC => SpanClass::Clean,
        op::DRAW_INDEX_INDIRECT if members.contains(&p.at) => SpanClass::Clean,
        _ => SpanClass::Writer,
    }
}

/// The rule for one own packet of a `Span::Own`: pure. The header must be the role's exact header (a predicated,
/// resized or other packet is `own_shape`). A `Member` has no CP write; it is clean only with a proof that the
/// streamout and stage registers are off. A `PairLoad` writes registers, so it is clean only after shadowing is
/// proved off (before that: the existing `in_span_writer` name). A `Fill` writes its own range: none given is
/// `own_fill_unproven`, and a read of `full` over it is `own_fill_overlap`.
pub(super) fn own_class(p: &SpanPacket, role: OwnRole<'_>, shadow_off: bool, full: &[GuestRange]) -> Result<(), Unknown> {
    use crate::hle::libs::agc::pm4_hdr;
    use crate::hle::libs::agc_cmd::op;
    let at = p.at;
    let opcode = (p.header >> 8) & 0xFF;
    let shape = |want: u32| if p.header == want { Ok(()) } else { Err(Unknown::OwnShape { at, opcode }) };
    match role {
        OwnRole::Member { proof } => {
            shape(pm4_hdr(op::DRAW_INDEX_OFFSET_2, 4, false))?;
            let Some(proof) = proof else { return Err(Unknown::OwnStreamout { at }) };
            if !proof.streamout_off() {
                return Err(Unknown::OwnStreamout { at });
            }
            if !proof.stages_off() {
                return Err(Unknown::OwnStages { at });
            }
            Ok(())
        }
        OwnRole::PairLoad => {
            shape(pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false))?;
            if shadow_off {
                Ok(())
            } else {
                Err(Unknown::InSpanWriter { at, opcode: REPORT_SHADOWING | opcode })
            }
        }
        OwnRole::Fill { writes } => {
            shape(pm4_hdr(op::DISPATCH_DIRECT, 4, true))?;
            if writes.is_empty() {
                return Err(Unknown::OwnFillUnproven { at });
            }
            let hit = |&(a, n): &GuestRange| writes.iter().any(|&(w, m)| n != 0 && m != 0 && a < w.saturating_add(m) && w < a.saturating_add(n));
            if full.iter().any(hit) {
                return Err(Unknown::OwnFillOverlap { at });
            }
            Ok(())
        }
    }
}

/// The opcode an InSpanWriter names, with a reporting label for the refusal where applicable.
pub(super) fn span_report_opcode(p: &SpanPacket, shadow_off: bool) -> u32 {
    use crate::hle::libs::agc_cmd::{op, DS_MAGIC};
    if p.header >> 30 != 3 {
        return REPORT_NOT_TYPE3 | (p.header >> 30);
    }
    let opcode = (p.header >> 8) & 0xFF;
    if p.header & 1 != 0 {
        return REPORT_PREDICATED | opcode;
    }
    let count = (p.header >> 16) & 0x3fff;
    if count == 0x3fff {
        return opcode;
    }
    match opcode {
        op::CONTEXT_CONTROL if count > 0 && !matches!(p.second, 0 | SHADOW_DISABLE) => REPORT_SHADOWING | opcode,
        op::SET_CONTEXT_REG | op::SET_SH_REG | op::SET_UCONFIG_REG if !shadow_off => REPORT_SHADOWING | opcode,
        op::NOP if p.first == DS_MAGIC => REPORT_PRIVATE_NOP,
        _ => opcode,
    }
}

/// Rule E (earlier parts). A worker's chunk (a deferred executor) is part 1 or above of its run: Proven only if the
/// chunk is past its run's first event, and every earlier part's writes are known and disjoint from `full`.
/// `ev`: (past the first event, the chunk's part). `overlaps(p)`: part `p`'s writes overlap `full`, None: not known.
pub(super) fn earlier_part_refuses(worker: bool, ev: Option<(bool, usize)>, overlaps: impl Fn(usize) -> Option<bool>) -> bool {
    if !worker {
        return false;
    }
    let Some((after, part)) = ev else { return true };
    if !after {
        return true;
    }
    (0..part).any(|p| overlaps(p) != Some(false))
}

/// Rule R (run writes): the run's earlier chunks' CP writes are checked on `full`, as `sync_for_full` does; the
/// held run's writes on the words not taken through the overlay.
pub(super) fn run_writes_refuse(run_writes: &[GuestRange], held: impl FnOnce(&[GuestRange]) -> bool, full: &[GuestRange], uncovered: &[GuestRange]) -> bool {
    let hit = |&(a, n): &GuestRange| run_writes.iter().any(|&(w, m)| a < w.saturating_add(m) && w < a.saturating_add(n));
    (!run_writes.is_empty() && full.iter().any(hit)) || held(uncovered)
}

/// `latest_try` of a write log, its busy lock named.
pub(super) fn log_latest(log: &RangeLog, token: &'static str, reads: &[GuestRange]) -> Result<Option<u64>, &'static str> {
    log.latest_try(reads).map_err(|()| token)
}

/// A page mark above `done` over `reads`: a batch with a later sequence wrote there.
pub(super) fn completed_since(log: &RangeLog, done: u64, reads: &[GuestRange]) -> bool {
    log.may_overlap(reads, done)
}

/// `CpLog`: a region counter of the deferred CP writes' log over the reads differs from the epoch's, or is odd
/// (a note in progress). Needed because a deferred CP write is noted under the previous batch's sequence, which may
/// not be above the epoch's `done`.
pub(super) fn cp_log_moved(log: &RangeLog, epoch: &ExecEpoch, reads: &[GuestRange]) -> bool {
    let mut mask = [0u64; NOTE_REGIONS / 64];
    for &(a, n) in reads {
        region_mask(a, n, &mut mask);
    }
    for (k, &word) in mask.iter().enumerate() {
        let mut v = word;
        while v != 0 {
            let r = 64 * k + v.trailing_zeros() as usize;
            v &= v - 1;
            let now = log.regions[r].0.load(Ordering::Acquire);
            if now != epoch.cp_regions[r] || now & 1 != 0 {
                return true;
            }
        }
    }
    false
}

/// `HeldRelease`: front end 4's release generation differs from the epoch's.
pub(super) fn held_release_moved(epoch: &ExecEpoch) -> bool {
    super::super::fe2::C4_RELEASE_GEN.load(Ordering::Acquire) != epoch.c4_releases
}

/// The counter C2-W bumps if it lifts its refusal of resource-writing parts without a `note_write`.
pub(in crate::gpu) static NATIVE_UNNOTED: AtomicU64 = AtomicU64::new(0);

impl ExecEpoch {
    pub(super) fn take(own: OwnFacts) -> ExecEpoch {
        ExecEpoch::take_with(own, &CP_WRITES)
    }

    /// The facts a proof copies out of this epoch.
    pub(in crate::gpu) fn facts(&self) -> EpochFacts {
        EpochFacts { executor: self.executor, batch: self.batch, done: self.done, map_gen: self.map_gen }
    }

    /// Reads atomics and the executor's own plain values only: no lock, no allocation.
    pub(super) fn take_with(own: OwnFacts, cp: &RangeLog) -> ExecEpoch {
        let mut cp_regions = [0u64; NOTE_REGIONS];
        for (slot, region) in cp_regions.iter_mut().zip(cp.regions.iter()) {
            *slot = region.0.load(Ordering::Acquire);
        }
        ExecEpoch {
            executor: own.executor,
            batch: own.batch,
            last_seq: own.last_seq,
            own_gen: own.own_gen,
            ev: own.ev,
            done: done_seq(),
            next_seq: next_seq(),
            map_gen: crate::mem::MAP_GEN.load(Ordering::Acquire),
            home_backs: super::super::homes::WRITE_BACKS.load(Ordering::Acquire),
            home_drops: super::super::homes::DROPPED.load(Ordering::Acquire),
            c4_releases: super::super::fe2::C4_RELEASE_GEN.load(Ordering::Acquire),
            cp_regions,
            run_writes: own.run_writes,
            _thread: PhantomData,
        }
    }
}

/// Taken before the caller's first guest read, from `src`.
pub(in crate::gpu) fn settle_epoch<S: SettleSource>(src: &S) -> S::Epoch {
    src.take_epoch()
}

/// After the caller's last guest read: was every GPU-ordered write that precedes this part settled before
/// the epoch, did none reach the reads after it, and does the span hold no writer? Never flushes, submits,
/// waits, stops, begins or allocates.
pub(in crate::gpu) fn settled<S: SettleSource>(src: &S, reads: Reads<'_>, span: Span<'_>, epoch: &S::Epoch) -> Settled {
    let answer = settle(src, reads, span, epoch);
    ASKS.fetch_add(1, Ordering::Relaxed);
    match answer {
        Settled::Proven(proof) => {
            PROVEN.fetch_add(1, Ordering::Relaxed);
            if super::super::tune::settle_check() != 0 {
                check_note(reads.full, proof);
            }
        }
        Settled::Unknown(why) => {
            REFUSED[why.slot()].fetch_add(1, Ordering::Relaxed);
        }
    }
    answer
}

impl Exec {
    /// transitional: old-core source, removed with the old core. The source handle of this executor.
    pub(in crate::gpu) fn settle_source(&self) -> ExecSource<'_> {
        ExecSource(self)
    }

    /// Thin wrapper: `settle_epoch` over the old-core source.
    pub(in crate::gpu) fn settle_epoch(&self) -> ExecEpoch {
        settle_epoch(&ExecSource(self))
    }

    /// Thin wrapper: `settled` over the old-core source.
    pub(in crate::gpu) fn settled(&self, reads: Reads<'_>, span: Span<'_>, epoch: &ExecEpoch) -> Settled {
        settled(&ExecSource(self), reads, span, epoch)
    }
}

fn ev_key(x: &Exec) -> u32 {
    x.ev_run.as_deref().map_or(0, |e| ((e.part as u32 + 1) << 1) | e.after as u32)
}

/// transitional: old-core source, removed with the old core. Answers the seam from the old core's executor
/// state, the shared write logs, the homes and front end 4's held pages.
pub(in crate::gpu) struct ExecSource<'a>(&'a Exec);

impl SettleSource for ExecSource<'_> {
    type Epoch = ExecEpoch;

    /// Reads atomics and the executor's own plain fields only: no lock, no allocation.
    fn take_epoch(&self) -> ExecEpoch {
        let x = self.0;
        ExecEpoch::take(OwnFacts {
            executor: x.race_id,
            batch: x.batch_count,
            last_seq: x.last_seq,
            own_gen: x.own_gen,
            ev: ev_key(x),
            run_writes: x.run_writes.len() as u32,
        })
    }
    fn facts(&self, epoch: &ExecEpoch) -> EpochFacts {
        epoch.facts()
    }
    fn clock(&self) -> (u64, u64) {
        (done_seq(), next_seq())
    }
    fn foreign(&self, epoch: &ExecEpoch) -> bool {
        epoch.executor != self.0.race_id || epoch.ev != ev_key(self.0)
    }
    fn recorder2(&self) -> bool {
        self.0.rec2
    }
    fn exec_state(&self) -> bool {
        let x = self.0;
        x.stopped || x.held || x.past || x.past_grow
    }
    fn config(&self) -> Option<&'static str> {
        use super::super::tune;
        if tune::skip_read_waits() {
            Some(CONFIGS[0])
        } else if tune::rc3_rdexact() != 0 {
            Some(CONFIGS[1])
        } else if tune::foreign_gpu_wait() != 0 {
            Some(CONFIGS[2])
        } else if tune::gpu_stage_words() != 0 {
            Some(CONFIGS[3])
        } else {
            None
        }
    }
    fn map_moved(&self, epoch: &ExecEpoch) -> bool {
        crate::mem::MAP_GEN.load(Ordering::Acquire) != epoch.map_gen
    }
    fn held_page(&self, uncovered: &[GuestRange]) -> bool {
        super::super::fe2::c4_may_hold(uncovered)
    }
    fn home_stale(&self, uncovered: &[GuestRange]) -> Result<bool, &'static str> {
        super::super::homes::any_stale_try(uncovered)
    }
    fn open_batch(&self, uncovered: &[GuestRange]) -> bool {
        self.0.pending.overlaps_any(uncovered)
    }
    fn closed_batch(&self, uncovered: &[GuestRange]) -> bool {
        let x = self.0;
        x.closed.iter().any(|b| b.writes.overlaps_any(uncovered)) || (!x.held_extra.is_empty() && x.held_extra.overlaps_any(uncovered))
    }
    fn parked_batch(&self, uncovered: &[GuestRange]) -> bool {
        self.0.parked > 0 && self.0.parked_writes.overlaps_any(uncovered)
    }
    fn cpw_open(&self, uncovered: &[GuestRange]) -> bool {
        uncovered.iter().any(|&(a, n)| self.0.cpw_overlaps(a, n))
    }
    fn own_inflight(&self, uncovered: &[GuestRange]) -> Option<u64> {
        self.0.inflight.latest_plain(uncovered, done_seq())
    }
    fn queue_inflight(&self, uncovered: &[GuestRange]) -> Result<Option<u64>, &'static str> {
        log_latest(&INFLIGHT, BUSY[0], uncovered)
    }
    fn cp_deferred(&self, uncovered: &[GuestRange]) -> Result<Option<u64>, &'static str> {
        log_latest(&CP_WRITES, BUSY[1], uncovered)
    }
    fn run_writes(&self, full: &[GuestRange], uncovered: &[GuestRange]) -> bool {
        let x = self.0;
        run_writes_refuse(&x.run_writes, |u| x.held_run_writes.as_ref().is_some_and(|w| w.overlaps_any(u)), full, uncovered)
    }
    fn earlier_part(&self, full: &[GuestRange]) -> bool {
        let x = self.0;
        let ev = x.ev_run.as_deref();
        earlier_part_refuses(x.deferred || x.par_worker, ev.map(|e| (e.after, e.part)), |p| ev.and_then(|e| e.reg.part(p)).map(|w| w.overlaps_any(full)))
    }
    fn native_writer(&self) -> bool {
        NATIVE_UNNOTED.load(Ordering::Acquire) != 0
    }
    fn moved(&self, which: Moved, epoch: &ExecEpoch, uncovered: &[GuestRange]) -> Result<bool, &'static str> {
        let x = self.0;
        match which {
            Moved::OwnBatch => Ok(x.batch_count != epoch.batch || x.last_seq != epoch.last_seq || x.own_gen != epoch.own_gen),
            Moved::Completed => Ok(completed_since(&INFLIGHT, epoch.done, uncovered) || completed_since(&CP_WRITES, epoch.done, uncovered)),
            Moved::CpLog => Ok(cp_log_moved(&CP_WRITES, epoch, uncovered)),
            Moved::HomeWriteBack => {
                use super::super::homes;
                // (A home dropped: it may be gone, so a write-back into it cannot be ruled out.)
                if homes::DROPPED.load(Ordering::Acquire) != epoch.home_drops {
                    Ok(true)
                } else if homes::WRITE_BACKS.load(Ordering::Acquire) != epoch.home_backs {
                    homes::overlaps_try(uncovered)
                } else {
                    Ok(false)
                }
            }
            Moved::HeldRelease => Ok(held_release_moved(epoch)),
            Moved::RunWrites => Ok(x.run_writes.len() as u32 != epoch.run_writes),
        }
    }
}

// --- check mode (`tune settle_check 1`) -----------------------------------------------------------------------

/// Entries of the ring of `Proven` answers waiting for their writers to complete.
pub(super) const RING: usize = 256;
/// Most ranges one entry keeps (more: the answer is dropped, counted).
pub(in crate::gpu) const MAX_RANGES: usize = 64;

#[derive(Clone, Copy)]
struct Entry {
    live: bool,
    n: u8,
    ranges: [GuestRange; MAX_RANGES],
    proof: Proof,
    hash: u64,
    gens: u64,
}

const NO_PROOF: Proof = Proof { executor: 0, batch: 0, epoch_done: 0, done: 0, next_seq: 0, map_gen: 0, span_packets: 0 };
const NO_ENTRY: Entry = Entry { live: false, n: 0, ranges: [(0, 0); MAX_RANGES], proof: NO_PROOF, hash: 0, gens: 0 };

/// A fixed ring of the `Proven` answers whose words are hashed again once everything the proof ordered before
/// the part has completed (the audit gate: `missed` must read 0 on the scored boots).
pub(super) struct Ring {
    entries: [Entry; RING],
    pub proven: u64,
    pub checked: u64,
    pub missed: u64,
    pub ambiguous: u64,
    pub dropped: u64,
    logged: u32,
}

impl Ring {
    pub(super) const fn new() -> Ring {
        Ring { entries: [NO_ENTRY; RING], proven: 0, checked: 0, missed: 0, ambiguous: 0, dropped: 0, logged: 0 }
    }

    pub(super) fn live(&self) -> usize {
        self.entries.iter().filter(|e| e.live).count()
    }

    /// Keeps a `Proven` answer: false when it was dropped (too many ranges, or the ring is full).
    pub(super) fn note(&mut self, ranges: &[GuestRange], proof: Proof, hash: u64, gens: u64) -> bool {
        self.proven += 1;
        if ranges.len() > MAX_RANGES {
            self.dropped += 1;
            return false;
        }
        let Some(slot) = self.entries.iter_mut().find(|e| !e.live) else {
            self.dropped += 1;
            return false;
        };
        slot.live = true;
        slot.n = ranges.len() as u8;
        slot.ranges[..ranges.len()].copy_from_slice(ranges);
        slot.proof = proof;
        slot.hash = hash;
        slot.gens = gens;
        true
    }

    /// `note` with the words hashed by `hash` and the generations read by `gens`, and nothing at all when off.
    pub(super) fn note_if(&mut self, on: bool, ranges: &[GuestRange], proof: Proof, hash: impl FnOnce() -> Option<u64>, gens: impl FnOnce() -> Option<u64>) {
        if !on {
            return;
        }
        match (hash(), gens()) {
            (Some(h), Some(g)) => {
                self.note(ranges, proof, h, g);
            }
            _ => {
                self.proven += 1;
                self.dropped += 1;
            }
        }
    }

    /// Rehashes every entry whose earlier batches have all completed (`done` has reached the sequence before the one
    /// the proof saw next). A changed hash with no writer noted at or above that sequence over its ranges is
    /// `missed`: a guest store the proof did not know of, word generations moved or not (no proven CPU-take signal
    /// exists, see below). Only a later noted writer makes it `ambiguous`. Words that cannot be read again are `dropped`.
    pub(super) fn complete(&mut self, done: u64, mut rehash: impl FnMut(&[GuestRange], &Proof) -> Option<(u64, u64)>, mut later: impl FnMut(&[GuestRange], u64) -> bool) {
        for i in 0..RING {
            let entry = self.entries[i];
            if !entry.live || done.saturating_add(1) < entry.proof.next_seq {
                continue;
            }
            self.entries[i].live = false;
            let ranges = &entry.ranges[..entry.n as usize];
            let Some((hash, gens)) = rehash(ranges, &entry.proof) else {
                self.dropped += 1;
                continue;
            };
            self.checked += 1;
            if hash == entry.hash {
                continue;
            }
            // Only a later writer noted over the ranges explains a change. The word generation moves for a CPU take,
            // but also for CP writes the CPU performs and mapping changes (`fe2::invalidate`), and no separate
            // signal says a take caused it, so a generation change alone is `missed`, not `ambiguous`.
            if later(ranges, entry.proof.next_seq) {
                self.ambiguous += 1;
                continue;
            }
            self.missed += 1;
            if self.logged < 16 {
                self.logged += 1;
                let gens_moved = gens != entry.gens;
                crate::info!("gpu: settle_check missed: ranges {ranges:x?} changed after a Proven answer (word gens moved: {gens_moved}) ({:?})", entry.proof);
            }
        }
    }
}

static CHECK_RING: parking_lot::Mutex<Ring> = parking_lot::Mutex::new(Ring::new());

/// The most bytes one entry hashes (more: dropped).
const HASH_LIMIT: u64 = 1 << 20;
/// The most pages one entry reads word generations of (more: dropped).
const GEN_PAGES: u64 = 1024;

/// A 64-bit hash of the words of `ranges` as they are now, None when they cannot be read safely (too large, not
/// readable, or a page front end 4 holds).
fn hash_words(ranges: &[GuestRange]) -> Option<u64> {
    if ranges.iter().fold(0u64, |t, r| t.saturating_add(r.1)) > HASH_LIMIT {
        return None;
    }
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &(a, n) in ranges {
        if n == 0 {
            continue;
        }
        if !crate::mem::os_readable(a, n) || super::super::fe2::c4_any_held(a, a + n) {
            return None;
        }
        for i in 0..n {
            // SAFETY: readable just now (`os_readable`); a mapping change meanwhile drops the entry (`MAP_GEN`).
            let byte = unsafe { std::ptr::read_volatile((a + i) as *const u8) };
            h = (h ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
        h = (h ^ n).wrapping_mul(0x0100_0000_01b3);
    }
    Some(h)
}

/// The front end 2 word generations of the pages of `ranges`, folded (None: too many pages).
fn gens_of(ranges: &[GuestRange]) -> Option<u64> {
    const PAGE: u64 = 4096;
    let mut g = 0xcbf2_9ce4_8422_2325u64;
    let mut pages = 0u64;
    for &(a, n) in ranges {
        if n == 0 {
            continue;
        }
        let mut p = a & !(PAGE - 1);
        while p < a + n {
            pages += 1;
            if pages > GEN_PAGES {
                return None;
            }
            g = (g ^ u64::from(super::super::fe2::word_gen(p))).wrapping_mul(0x0100_0000_01b3);
            p += PAGE;
        }
    }
    Some(g)
}

/// `Proven` answers not kept because the ring was busy (the completion thread rehashing): counted proven and dropped.
static CHECK_BUSY: AtomicU64 = AtomicU64::new(0);

/// Keeps a `Proven` answer for the check (`tune settle_check`). Never waits for the ring (the query takes no
/// blocking lock): busy is dropped.
fn check_note(ranges: &[GuestRange], proof: Proof) {
    let (hash, gens) = (hash_words(ranges), gens_of(ranges));
    let Some(mut ring) = CHECK_RING.try_lock() else {
        CHECK_BUSY.fetch_add(1, Ordering::Relaxed);
        return;
    };
    ring.note_if(true, ranges, proof, || hash, || gens);
}

/// A batch completed (after its actions, `done_seq` is its sequence): the entries whose earlier batches are all
/// done are checked. Never waits for the ring.
pub(super) fn completed() {
    let Some(mut ring) = CHECK_RING.try_lock() else { return };
    let done = done_seq();
    ring.complete(
        done,
        |ranges, proof| {
            if crate::mem::MAP_GEN.load(Ordering::Acquire) != proof.map_gen {
                return None;
            }
            Some((hash_words(ranges)?, gens_of(ranges)?))
        },
        |ranges, next_seq| completed_since(&INFLIGHT, next_seq.saturating_sub(1), ranges) || completed_since(&CP_WRITES, next_seq.saturating_sub(1), ranges),
    );
}

static ASKS: AtomicU64 = AtomicU64::new(0);
static PROVEN: AtomicU64 = AtomicU64::new(0);
static REFUSED: [AtomicU64; Unknown::ALL.len()] = [const { AtomicU64::new(0) }; Unknown::ALL.len()];
const _: () = assert!(REFUSED.len() == Unknown::ALL.len());

/// Counters a caller that opts into a sync-and-ask-again (spec section 7) bumps: syncs, their ns, answers `Proven`
/// the second time. Nothing in this module syncs.
pub(in crate::gpu) static SETTLE_SYNCS: AtomicU64 = AtomicU64::new(0);
pub(in crate::gpu) static SETTLE_SYNC_NS: AtomicU64 = AtomicU64::new(0);
pub(in crate::gpu) static SETTLE_REASKED_PROVEN: AtomicU64 = AtomicU64::new(0);

/// The rows of this window: `NPASS SETTLE_QUERY` when the query was asked, `NPASS SETTLE_CHECK` in check mode.
/// Nothing when it was never used, so a window that does not use it prints no new row.
pub(in crate::gpu) fn render_rows(out: &mut String) {
    use std::fmt::Write as _;
    let asks = ASKS.load(Ordering::Acquire);
    if asks > 0 {
        let _ = write!(out, "NPASS SETTLE_QUERY asks={asks} proven={}", PROVEN.load(Ordering::Acquire));
        for (name, n) in Unknown::ALL.iter().zip(REFUSED.iter()) {
            let n = n.load(Ordering::Acquire);
            if n > 0 {
                let _ = write!(out, " {name}={n}");
            }
        }
        let syncs = SETTLE_SYNCS.load(Ordering::Acquire);
        if syncs > 0 {
            let _ = write!(out, " settle_syncs={syncs} settle_sync_ns={} settle_reasked_proven={}", SETTLE_SYNC_NS.load(Ordering::Acquire), SETTLE_REASKED_PROVEN.load(Ordering::Acquire));
        }
        out.push('\n');
    }
    let ring = CHECK_RING.lock();
    let busy = CHECK_BUSY.load(Ordering::Acquire);
    if super::super::tune::settle_check() != 0 || ring.proven + busy > 0 {
        let _ = writeln!(out, "NPASS SETTLE_CHECK proven={} checked={} missed={} ambiguous={} dropped={}", ring.proven + busy, ring.checked, ring.missed, ring.ambiguous, ring.dropped + busy);
    }
}
