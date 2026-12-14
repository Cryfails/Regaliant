//! The state a native part owns between its members (D140). Inside an open native span the old
//! core does not apply the part's state packets. It skips each one that the part's record expects
//! and keeps the packet's writes in the record, in packet order, until hand-back gives them to the
//! CP. `stage` builds the record before the part claims anything: every state write of the span is
//! classified by one table, and a write the part cannot own refuses the part by name.

use crate::gpu::cp::Space;
use crate::hle::libs::agc_cmd::{DS_MAGIC, REG_VGT_INDEX_TYPE, op};
use std::{cell::Cell, sync::Arc};
use super::part::{HandBack, Refusal};

/// One member's SH action: what the old arm would have left in two SH registers.
pub(in crate::gpu) type ShAction = [Option<(u32, u32)>; 2];

/// One entry of a span's record, in packet order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Op {
    /// A state packet the part owns: expected at `at` with header word `header`; its `len` writes follow.
    Packet { at: u64, header: u32, len: u32 },
    Reg { space: Space, index: u32, value: u32 },
    IndexBase(u64),
    IndexCount(u32),
    Instances(u32),
    DrawBase(u64),
    DispatchBase(u64),
    /// A member's DRAW. Its SH action belongs to the CP once the member issues (`issued`).
    Draw { at: u64, sh: ShAction, issued: bool },
}

/// What the skip decided for a packet at an address inside the span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Own {
    /// Not a state packet: the old core runs it as it always does.
    No,
    /// The next expected state packet, at this index of the record: held, not applied.
    Yes(usize),
    /// A state packet the record does not expect here.
    Differs,
    DrawLocation(Refusal),
    Unchecked,
}

/// The same header and operand reader handed to the old dispatch.
#[derive(Clone, Copy)]
pub(in crate::gpu) struct Fetch<'a> {
    pub header: u32,
    pub len: u64,
    pub payload: &'a dyn Fn(u64) -> u32,
}

impl Fetch<'_> {
    pub(in crate::gpu) fn draw_location(self) -> Option<u32> {
        (self.len == 4 && self.header == crate::hle::libs::agc::pm4_hdr(op::DRAW_INDEX_INDIRECT, 4, false))
            .then(|| (self.payload)(1))
    }
}

/// A sequence taken from the accepted hash scan. Offsets index every packet
/// by ordinal and delimit the complete payload without duplicating it.
#[derive(Debug)]
pub(in crate::gpu) struct PacketSeal {
    pub generation: (u64, u64, u64),
    start: u64,
    words: Box<[u32]>,
    offsets: Box<[u32]>,
}

impl PacketSeal {
    pub const MAX_WORDS: usize = 16 * 1024;

    pub fn new(generation: (u64, u64, u64), start: u64, end: u64, words: Vec<u32>) -> Option<Self> {
        if start & 3 != 0 || words.is_empty() || words.len() > Self::MAX_WORDS
            || start.checked_add(4 * words.len() as u64)? != end
        { return None; }
        let mut offsets = Vec::new();
        let mut offset = 0;
        while offset < words.len() {
            offsets.push(offset as u32);
            let header = words[offset];
            let count = (header >> 16) & 0x3fff;
            let len = match header >> 30 {
                2 => 1,
                3 if count == 0x3fff => 1,
                3 => count as usize + 2,
                _ => return None,
            };
            offset += len;
        }
        if offset != words.len() { return None; }
        offsets.push(offset as u32);
        Some(Self { generation, start, words: words.into_boxed_slice(), offsets: offsets.into_boxed_slice() })
    }

    pub(in crate::gpu::native_pass) fn ordinal(&self, at: u64) -> Option<usize> {
        let distance = at.checked_sub(self.start)?;
        if distance & 3 != 0 { return None; }
        self.offsets.binary_search(&u32::try_from(distance / 4).ok()?).ok()
            .filter(|&ordinal| ordinal + 1 < self.offsets.len())
    }

    pub(in crate::gpu::native_pass) fn packet(&self, ordinal: usize) -> Option<(u64, &[u32])> {
        let start = *self.offsets.get(ordinal)? as usize;
        let end = *self.offsets.get(ordinal + 1)? as usize;
        Some((self.start + 4 * start as u64, &self.words[start..end]))
    }

    pub fn draw_payload(&self, at: u64) -> Option<&[u32]> {
        self.member_payload(self.ordinal(at)?, at)
    }

    pub(in crate::gpu::native_pass) fn member_payload(&self, ordinal: usize, at: u64) -> Option<&[u32]> {
        let (address, words) = self.packet(ordinal)?;
        (address == at && words.len() == 5 && words[0] == crate::hle::libs::agc::pm4_hdr(op::DRAW_INDEX_INDIRECT, 4, false))
            .then_some(&words[1..])
    }

    pub fn compare(&self, ordinal: usize, at: u64, fetch: Fetch<'_>) -> Result<(), Refusal> {
        let (expected_at, packet) = self.packet(ordinal).ok_or(Refusal::SpanStateUnread)?;
        if expected_at != at || packet[0] != fetch.header || (packet.len() - 1) as u64 != fetch.len
            || !packet[1..].iter().enumerate().all(|(i, &word)| word == (fetch.payload)(i as u64))
        { return Err(Refusal::SpanStateDiffers); }
        Ok(())
    }

    pub fn range(&self, first: u64, last: u64) -> Option<(usize, &[u32])> {
        let from = self.ordinal(first)?;
        let to = self.ordinal(last)?;
        if to < from { return None; }
        Some((from, &self.words[self.offsets[from] as usize..self.offsets[to + 1] as usize]))
    }
}

/// Counts a record keeps until its part ends (`SpanRecord::take_counts`). The names are the D1 row's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu) struct Counts {
    pub packets_owned: u64,
    pub writes_owned: u64,
    pub sh_slots: u64,
    /// State packets the old core applied inside the span (D1 `old_state_in_covered`).
    pub old_state_in_covered: u64,
    /// Other packets the old core ran inside the span (D1 `old_core_in_covered`).
    pub old_core_in_covered: u64,
    /// A split whose helper starts inside the span (D1 `helper_in_covered`).
    pub helper_in_covered: u64,
    pub differs_at_skip: u64,
    /// The opcode and address of the first old-core packet counted above.
    pub first_old: Option<(u32, u64)>,
}

impl Counts {
    /// Adds another record's counts (the first old-core packet stays the first).
    fn add(&mut self, other: Self) {
        self.packets_owned += other.packets_owned;
        self.writes_owned += other.writes_owned;
        self.sh_slots += other.sh_slots;
        self.old_state_in_covered += other.old_state_in_covered;
        self.old_core_in_covered += other.old_core_in_covered;
        self.helper_in_covered += other.helper_in_covered;
        self.differs_at_skip += other.differs_at_skip;
        if self.first_old.is_none() { self.first_old = other.first_old; }
    }
}

/// Hand-backs that no part's close made (C3): a chunk ended with a span open (`late`), or a chunk state was
/// adopted over one (`dropped`). `writes` is what they gave the CP, `counts` the sum of their records' counts.
/// A recorder's own tally: the fold of its window drains it (`take_stray`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::gpu) struct Stray {
    pub late: u64,
    pub dropped: u64,
    pub writes: u64,
    pub counts: Counts,
}

thread_local! {
    static STRAY: Cell<Stray> = Cell::new(Stray::default());
    /// The record of a late or dropped close, cleared, with its allocation: the part's `end_span` takes it back.
    static SPARE: Cell<Option<SpanRecord>> = const { Cell::new(None) };
}

fn note_stray(back: HandBack, count: impl FnOnce(&mut Stray)) {
    let mut stray = STRAY.take();
    count(&mut stray);
    stray.writes += back.writes;
    if let Some(mut record) = back.record {
        stray.counts.add(record.take_counts());
        record.clear();
        SPARE.set(Some(record));
    }
    STRAY.set(stray);
}

/// A chunk ended with its span open: the CP gave the held writes back.
pub(in crate::gpu) fn note_late(back: HandBack) { note_stray(back, |stray| stray.late += 1); }

/// A chunk state was adopted over an open span: the CP gave the held writes back, then the copy replaced them.
pub(in crate::gpu) fn note_dropped(back: HandBack) { note_stray(back, |stray| stray.dropped += 1); }

/// This thread's stray hand-backs, drained.
pub(in crate::gpu) fn take_stray() -> Stray { STRAY.take() }

/// The record a late or dropped close left (empty, its Vec kept), for the recorder to reuse.
pub(in crate::gpu) fn take_spare() -> Option<SpanRecord> { SPARE.take() }

/// The span of one native part: the address range it covers and the writes it holds. `hi == 0`
/// means no span. Only the CP thread that runs the part reads or writes it.
#[derive(Debug, Default)]
pub(in crate::gpu) struct SpanRecord {
    /// The first byte after the first issued DRAW, and the address of the last member's DRAW.
    pub lo: u64,
    pub hi: u64,
    ops: Vec<Op>,
    /// Entries before `cursor` are consumed (skipped packets and issued or voided members).
    cursor: usize,
    /// Entries before `applied` were given to the CP.
    applied: usize,
    /// A state packet differed from the record: the rest of the span runs old until the part closes.
    pub broken: bool,
    proof: Option<Arc<PacketSeal>>,
    packet_next: usize,
    program_words: bool,
    fault: Option<Refusal>,
    counts: Counts,
}

/// Last proved register writes at a run boundary. Each pass scans the
/// ordered operations once, including earlier DRAWs' exact SH actions.
pub(in crate::gpu::native_pass) struct BoundaryWords<'a> {
    ops: &'a [Op],
    cursor: usize,
    at: Option<u64>,
    sh: [Option<u32>; 0xca],
    ctx: [Option<u32>; 0x300],
}

impl BoundaryWords<'_> {
    pub(in crate::gpu::native_pass) fn before_draw(&mut self, at: u64, space: Space, index: u32) -> Option<u32> {
        if self.at.is_some_and(|previous| at < previous) {
            self.at = None;
            self.cursor = 0;
            self.sh.fill(None);
            self.ctx.fill(None);
        }
        if self.at != Some(at) {
            loop {
                match *self.ops.get(self.cursor)? {
                    Op::Draw { at: boundary, .. } if boundary == at => { self.at = Some(at); break; }
                    Op::Draw { sh, .. } => for (slot, value) in sh.into_iter().flatten() {
                        if let Some(word) = self.sh.get_mut(slot as usize) { *word = Some(value); }
                    },
                    Op::Reg { space, index, value } => {
                        let word = match space {
                            Space::Sh => self.sh.get_mut(index as usize),
                            Space::Ctx => self.ctx.get_mut(index as usize),
                            Space::Uc => None,
                        };
                        if let Some(word) = word { *word = Some(value); }
                    }
                    _ => {}
                }
                self.cursor += 1;
            }
        }
        match space {
            Space::Sh => self.sh.get(index as usize).copied().flatten(),
            Space::Ctx => self.ctx.get(index as usize).copied().flatten(),
            Space::Uc => None,
        }
    }
}

/// The state packets a span can own, by header: the opcodes the census admits between members.
pub(in crate::gpu) fn is_state(header: u32) -> bool {
    header >> 30 == 3 && matches!((header >> 8) & 0xFF,
        op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX | op::SET_SH_REG | op::SET_SH_REG_INDEX
        | op::SET_UCONFIG_REG | op::SET_UCONFIG_REG_INDEX | op::INDEX_BASE | op::INDEX_TYPE
        | op::INDEX_BUFFER_SIZE | op::NUM_INSTANCES | op::SET_BASE)
}

/// The space whose writes the setters census counts for this header (the register-run packets).
pub(in crate::gpu) fn census_space(header: u32) -> Option<Space> {
    if header >> 30 != 3 { return None; }
    match (header >> 8) & 0xFF {
        op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX => Some(Space::Ctx),
        op::SET_UCONFIG_REG | op::SET_UCONFIG_REG_INDEX => Some(Space::Uc),
        _ => None,
    }
}

/// What the old core applies as state inside a span: the owned set, and the state packets the census
/// keeps out of a span (pair loads, CLEAR_STATE, CONTEXT_CONTROL). D1 counts these as state, not commands.
pub(in crate::gpu) fn is_old_state(header: u32) -> bool {
    is_state(header) || header >> 30 == 3 && matches!((header >> 8) & 0xFF,
        op::LOAD_CONTEXT_REG_INDEX | op::LOAD_SH_REG_INDEX | op::LOAD_UCONFIG_REG | op::CLEAR_STATE | op::CONTEXT_CONTROL)
}

/// Packets the span lets the old core run without counting them as old-core commands: member
/// DRAWs (counted by the part's own route) and plain NOPs.
pub(in crate::gpu) fn is_member_or_nop(header: u32) -> bool {
    header >> 30 == 3 && matches!((header >> 8) & 0xFF, op::DRAW_INDEX_INDIRECT | op::NOP)
}

impl SpanRecord {
    pub(in crate::gpu) fn clear(&mut self) {
        // (The counts stay for the caller; a break is one of them.)
        if self.broken { self.counts.differs_at_skip = 1; }
        self.ops.clear();
        self.proof = None;
        self.packet_next = 0;
        self.fault = None;
        self.lo = 0;
        self.hi = 0;
        self.cursor = 0;
        self.applied = 0;
        self.broken = false;
    }

    /// A staged range exists (or the span is open).
    pub(in crate::gpu) fn staged(&self) -> bool { self.hi != 0 }

    pub(in crate::gpu::native_pass) fn witnesses(&self) -> BoundaryWords<'_> {
        BoundaryWords { ops: &self.ops, cursor: 0, at: None, sh: [None; 0xca], ctx: [None; 0x300] }
    }

    /// The part's first issued member is the DRAW at `at`: the span starts after it. Entries before
    /// that member are not the span's. False when no member has that address (the span stays closed).
    pub(in crate::gpu) fn open(&mut self, at: u64) -> bool {
        let found = self.ops.iter().position(|op| matches!(op, Op::Draw { at: draw, .. } if *draw == at));
        let Some(index) = found.filter(|_| self.hi != 0) else {
            self.clear();
            return false;
        };
        if let Some(proof) = &self.proof {
            let Some(open) = proof.ordinal(at).filter(|&open| open == self.packet_next) else {
                self.clear();
                return false;
            };
            self.packet_next = open + 1;
        }
        self.cursor = index;
        self.applied = index;
        self.lo = at + 20;
        self.broken = false;
        true
    }

    /// A packet on a CP path that cannot supply the complete dispatch fetch.
    pub(in crate::gpu) fn unchecked(&self, at: u64) -> bool {
        self.proof.is_some() && !self.broken && (self.lo..=self.hi).contains(&at)
    }

    pub(in crate::gpu) fn own_fetch(&mut self, at: u64, fetch: Fetch<'_>) -> Own {
        if at < self.lo || at > self.hi || self.broken { return Own::No; }
        if let Some(proof) = &self.proof {
            if proof.compare(self.packet_next, at, fetch).is_err() {
                if self.program_words && let Some(words) = proof.member_payload(self.packet_next, at) {
                    match fetch.draw_location() {
                        None => return Own::DrawLocation(Refusal::DrawLocationUnread),
                        Some(location) if location != words[1] => return Own::DrawLocation(Refusal::DrawLocationDiffers),
                        _ => {}
                    }
                }
                return Own::Differs;
            }
            let decision = self.own(at, fetch.header);
            if decision != Own::Differs { self.packet_next += 1; }
            return decision;
        }
        #[cfg(test)]
        { if at == self.hi { Own::No } else { self.own(at, fetch.header) } }
        #[cfg(not(test))]
        { Own::Unchecked }
    }

    /// The skip's question for the state packet at `at` with header `header`, inside `[lo, hi)`.
    pub(in crate::gpu) fn own(&mut self, at: u64, header: u32) -> Own {
        if !is_state(header) { return Own::No; }
        // A member the old core skipped or that did not issue holds no SH action.
        let mut next = self.cursor;
        while let Some(Op::Draw { at: draw, .. }) = self.ops.get(next) {
            if *draw >= at { break; }
            next += 1;
        }
        match self.ops.get(next) {
            Some(&Op::Packet { at: expected, header: seen, len }) if expected == at && seen == header => {
                let index = next;
                self.cursor = next + 1 + len as usize;
                self.counts.packets_owned += 1;
                self.counts.writes_owned += u64::from(len);
                Own::Yes(index)
            }
            _ => Own::Differs,
        }
    }

    /// The writes of the packet `own` took, for the setters census.
    pub(in crate::gpu) fn writes_of(&self, index: usize) -> &[Op] {
        match self.ops.get(index) {
            Some(&Op::Packet { len, .. }) => &self.ops[index + 1..index + 1 + len as usize],
            _ => &[],
        }
    }

    /// The member whose DRAW is at `at` issues with this SH action: its slot is now the record's.
    /// False when the next entry is not that member (the caller applies the action itself).
    pub(in crate::gpu) fn issue_sh(&mut self, at: u64, action: ShAction) -> bool {
        if self.broken { return false; }
        while let Some(Op::Draw { at: draw, .. }) = self.ops.get(self.cursor) {
            if *draw >= at { break; }
            self.cursor += 1;
        }
        match self.ops.get_mut(self.cursor) {
            Some(Op::Draw { at: draw, sh, issued }) if *draw == at => {
                *sh = action;
                *issued = true;
                self.cursor += 1;
                self.counts.sh_slots += 1;
                true
            }
            _ => false,
        }
    }

    /// Entries consumed and not yet given to the CP, in order: the skipped writes and issued SH actions.
    pub(in crate::gpu) fn unapplied(&self) -> &[Op] { &self.ops[self.applied..self.cursor] }

    pub(in crate::gpu) fn mark_applied(&mut self) { self.applied = self.cursor; }

    /// The span ends: no packet is inside it any more. The record stays for reuse.
    pub(in crate::gpu) fn disarm(&mut self) {
        self.clear();
    }

    /// A state packet the record did not expect: the rest of the span runs old until the part ends.
    pub(in crate::gpu) fn break_with(&mut self, reason: Refusal) {
        self.fault.get_or_insert(reason);
        self.break_here();
    }

    pub(in crate::gpu) fn break_here(&mut self) {
        self.broken = true;
        self.counts.differs_at_skip = 1;
    }

    /// D1: the old core is about to run the packet at `at` inside the range (the skip did not take it).
    /// A state packet it applies counts as old-core state. Any other packet counts as an old-core command,
    /// except a member's DRAW (counted by the part's own route) and a plain NOP; a private NOP counts.
    pub(in crate::gpu) fn classify(&mut self, at: u64, header: u32, private: bool) {
        if at < self.lo || at >= self.hi { return; }
        if is_old_state(header) {
            self.counts.old_state_in_covered += 1;
        } else if private || !is_member_or_nop(header) {
            self.counts.old_core_in_covered += 1;
        } else {
            return;
        }
        self.counts.first_old.get_or_insert(((header >> 8) & 0xFF, at));
    }

    /// D1: a DRAW inside the range took the old route (the member closes the part first, so this stays 0).
    pub(in crate::gpu) fn note_old_draw(&mut self, at: u64) {
        if at < self.lo || at >= self.hi { return; }
        self.counts.old_core_in_covered += 1;
        self.counts.first_old.get_or_insert((op::DRAW_INDEX_INDIRECT, at));
    }

    /// D1: a split gives the chunk from `mid` on to a helper. One that starts inside the range is counted.
    pub(in crate::gpu) fn note_split(&mut self, mid: u64) {
        if self.hi != 0 && mid < self.hi { self.counts.helper_in_covered += 1; }
    }

    /// The recording now ends before the part's last member: the range ends at the DRAW of the last
    /// member that stays. A range already shorter is kept.
    pub(in crate::gpu) fn shrink(&mut self, hi: u64) {
        if self.hi != 0 && hi < self.hi { self.hi = hi; }
    }

    pub(in crate::gpu) fn take_counts(&mut self) -> Counts {
        let mut counts = std::mem::take(&mut self.counts);
        if self.broken { counts.differs_at_skip = 1; }
        counts
    }

    #[cfg(test)]
    pub(in crate::gpu) fn fixture(lo: u64, hi: u64, ops: Vec<Op>) -> Self {
        Self { lo, hi, ops, ..Self::default() }
    }

    #[cfg(test)]
    pub(in crate::gpu) fn ops(&self) -> &[Op] { &self.ops }

    #[cfg(test)]
    pub(in crate::gpu) fn room(&self) -> usize { self.ops.capacity() }

    #[cfg(test)]
    pub(in crate::gpu) fn cursor(&self) -> usize { self.cursor }
}

// ---------------------------------------------------------------------------------------------
// The staging step: classify every state write of the span before the part claims anything.

/// What a part's member shows the staging step: its DRAW's address and the sealed values the
/// span's state must equal. `None` is a value the walk could not read.
#[derive(Clone, Copy, Debug)]
pub(in crate::gpu) struct StageMember {
    pub draw: u64,
    /// The indirect arguments base (SET_BASE).
    pub base: Option<u64>,
    /// The index buffer address, count and width in bits of the member's run.
    pub index: Option<(u64, u32, u32)>,
    pub index_word: Option<u32>,
}

/// Where the first write the part cannot own was: `ctx:0x123`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Kind { Ctx, Sh, Uc, Op }

impl Kind {
    pub(in crate::gpu) const fn name(self) -> &'static str {
        match self { Self::Ctx => "ctx", Self::Sh => "sh", Self::Uc => "uc", Self::Op => "op" }
    }

    fn of(space: Space) -> Self {
        match space { Space::Ctx => Self::Ctx, Space::Sh => Self::Sh, Space::Uc => Self::Uc }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Stop {
    pub reason: Refusal,
    pub what: Option<(Kind, u32)>,
}

const fn ctx(address: u32) -> u32 { (address - 0x28000) / 4 }

/// The context registers the rendering claim reads (`claim_native_rendering`: the colour mode
/// and target registers, the depth surface, the depth and stencil control and the scissors).
/// A write must equal the live value: the claim is made once, before the span.
const CLAIMED: &[u32] = &[
    ctx(0x28000), ctx(0x28008), ctx(0x28014), ctx(0x2801C), ctx(0x28028), ctx(0x2802C), ctx(0x28030),
    ctx(0x28034), ctx(0x28040), ctx(0x28044), ctx(0x28048), ctx(0x2804C), ctx(0x28068), ctx(0x2806C),
    ctx(0x28078), ctx(0x28204), ctx(0x28208), ctx(0x28238), ctx(0x2823C), ctx(0x28240), ctx(0x28244),
    ctx(0x28250), ctx(0x28254), ctx(0x2842C), ctx(0x28714), ctx(0x28800), ctx(0x28808), ctx(0x28A48),
];

enum Class {
    /// A value the sealed run holds for the next member: index type, base and size.
    Run,
    /// Read by the rendering claim: equal to the live value or `span_target_changed`.
    Claimed,
    /// Everything else, the witnessed registers included (clip 0x204, clamp 0x2DF, viewport
    /// 0x10F-0x114, shader control 0x203, stencil words 0x10C and 0x10D) and the raster and root
    /// registers whose mapping to the sealed run has no fixture yet: no compared source, so no owner.
    Unowned,
}

fn class(space: Space, index: u32) -> Class {
    match space {
        Space::Uc if index == REG_VGT_INDEX_TYPE => Class::Run,
        Space::Ctx if CLAIMED.contains(&index) => Class::Claimed,
        _ => Class::Unowned,
    }
}

// Only graphics program registers and their user data can be staged for
// the all-run witness. Checked selectors and packet identity still apply.
fn program_register(space: Space, index: u32) -> bool {
    match space {
        Space::Sh => matches!(index, 0x08..=0x09 | 0x0b..=0x2b | 0x8b..=0xab | 0xc8..=0xc9),
        Space::Ctx => matches!(index, 0x203 | 0x1b4 | 0x1b6 | 0x1c4 | 0x1c5 | 0x2d5),
        Space::Uc => false,
    }
}

#[derive(Clone, Copy)]
struct Pkt {
    op: u32,
    /// Payload words left, and how many have arrived.
    left: u32,
    seen: u32,
    marker: usize,
    /// A state packet: its entry at `marker` is a `Packet` that takes its length at the end.
    state: bool,
    first: u32,
    words: [u32; 3],
}

struct Parse<'a> {
    rec: &'a mut SpanRecord,
    members: usize,
    member: &'a dyn Fn(usize) -> StageMember,
    sh: &'a [ShAction],
    reg: &'a mut dyn FnMut(Space, u32, u32) -> Result<(), Refusal>,
    checked: bool,
    program_words: bool,
    /// The member whose DRAW comes next.
    next: usize,
    expect: u64,
    pkt: Option<Pkt>,
    err: Option<Stop>,
}

impl Parse<'_> {
    fn stop(&mut self, reason: Refusal, what: Option<(Kind, u32)>) {
        if self.err.is_none() { self.err = Some(Stop { reason, what }); }
    }

    fn unowned(&mut self, kind: Kind, index: u32) { self.stop(Refusal::SpanStateUnowned, Some((kind, index))); }

    fn next_member(&mut self) -> Option<StageMember> {
        if self.next < self.members { return Some((self.member)(self.next)); }
        self.stop(Refusal::SpanStateDiffers, None);
        None
    }

    /// One word of the span. False once a refusal is set: the reader stops there and reads nothing more.
    fn visit(&mut self, at: u64, word: u32) -> bool {
        if self.err.is_some() { return false; }
        match self.pkt {
            None => self.header(at, word),
            Some(_) => self.payload(word),
        }
        self.err.is_none()
    }

    fn header(&mut self, at: u64, word: u32) {
        let (kind, count, code) = (word >> 30, (word >> 16) & 0x3FFF, (word >> 8) & 0xFF);
        if at != self.expect { return self.unowned(Kind::Op, code); }
        match kind {
            // A filler word, as the CP skips it.
            2 if !self.checked => { self.expect = at + 4; return; }
            2 | 3 if self.checked && (kind == 2 || count == 0x3fff) =>
                return self.stop(Refusal::PacketConsumedUnchecked, Some((Kind::Op, code))),
            3 if count != 0x3FFF => {}
            _ => return self.unowned(Kind::Op, code),
        }
        let n = count + 1;
        let need = match code {
            op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX | op::SET_SH_REG | op::SET_SH_REG_INDEX
            | op::SET_UCONFIG_REG | op::SET_UCONFIG_REG_INDEX | op::NOP | op::DRAW_INDEX_INDIRECT => 1,
            op::INDEX_BASE => 2,
            op::INDEX_TYPE | op::INDEX_BUFFER_SIZE | op::NUM_INSTANCES => 1,
            op::SET_BASE => 3,
            op::LOAD_CONTEXT_REG_INDEX => return self.stop(Refusal::SpanPairsUnproven, Some((Kind::Op, code))),
            _ => return self.unowned(Kind::Op, code),
        };
        if n < need { return self.unowned(Kind::Op, code); }
        if self.checked {
            let form = word & 0xff;
            let supported = match code {
                op::SET_BASE => n == 3 && matches!(form, 0 | 2),
                op::INDEX_BASE => n == 2 && form == 0,
                op::INDEX_TYPE | op::INDEX_BUFFER_SIZE | op::NUM_INSTANCES => n == 1 && form == 0,
                op::SET_CONTEXT_REG | op::SET_SH_REG | op::SET_UCONFIG_REG
                | op::SET_CONTEXT_REG_INDEX | op::SET_SH_REG_INDEX | op::SET_UCONFIG_REG_INDEX => n >= 2 && form == 0,
                op::DRAW_INDEX_INDIRECT | op::NOP => form == 0,
                _ => false,
            };
            if !supported { return self.unowned(Kind::Op, code); }
        }
        let (marker, state) = (self.rec.ops.len(), code != op::NOP && code != op::DRAW_INDEX_INDIRECT);
        if code == op::DRAW_INDEX_INDIRECT {
            // A member's DRAW: the next one of the part, with its SH slot.
            if count != 3 || self.next >= self.members || (self.member)(self.next).draw != at {
                return self.unowned(Kind::Op, code);
            }
            let Some(&sh) = self.sh.get(self.next) else { return self.stop(Refusal::ShActionUnknown, None); };
            self.rec.ops.push(Op::Draw { at, sh, issued: false });
            self.next += 1;
        } else if state {
            self.rec.ops.push(Op::Packet { at, header: word, len: 0 });
        }
        self.expect = at + 4 * u64::from(n + 1);
        self.pkt = Some(Pkt { op: code, left: n, seen: 0, marker, state, first: 0, words: [0; 3] });
    }

    fn payload(&mut self, word: u32) {
        let Some(mut pkt) = self.pkt else { return };
        let idx = pkt.seen as usize;
        pkt.seen += 1;
        pkt.left -= 1;
        match pkt.op {
            op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX => self.run_word(&mut pkt, Space::Ctx, word),
            op::SET_SH_REG | op::SET_SH_REG_INDEX => self.run_word(&mut pkt, Space::Sh, word),
            op::SET_UCONFIG_REG | op::SET_UCONFIG_REG_INDEX => self.run_word(&mut pkt, Space::Uc, word),
            // A private NOP can draw, flip or branch: only a plain one is harmless.
            op::NOP if idx == 0 && word == DS_MAGIC => self.unowned(Kind::Op, op::NOP),
            _ => if idx < pkt.words.len() { pkt.words[idx] = word },
        }
        if pkt.left != 0 {
            self.pkt = Some(pkt);
            return;
        }
        self.pkt = None;
        if self.err.is_some() { return; }
        match pkt.op {
            op::INDEX_BASE => self.index_base(u64::from(pkt.words[0]) | u64::from(pkt.words[1]) << 32),
            op::INDEX_BUFFER_SIZE => self.index_count(pkt.words[0]),
            op::INDEX_TYPE => self.write(Space::Uc, REG_VGT_INDEX_TYPE, pkt.words[0]),
            op::NUM_INSTANCES if self.checked && pkt.words[0] == 0 =>
                self.stop(Refusal::NumInstancesZero, Some((Kind::Op, pkt.op))),
            op::NUM_INSTANCES => self.rec.ops.push(Op::Instances(if self.checked { pkt.words[0] } else { pkt.words[0].max(1) })),
            op::SET_BASE => self.set_base(pkt.words[0], u64::from(pkt.words[1]) | u64::from(pkt.words[2]) << 32),
            _ => {}
        }
        let written = (self.rec.ops.len() - pkt.marker).saturating_sub(1) as u32;
        if let (true, Some(Op::Packet { len, .. })) = (pkt.state, self.rec.ops.get_mut(pkt.marker)) { *len = written; }
    }

    /// One payload word of a register-run packet: the first is the register, the rest its values.
    fn run_word(&mut self, pkt: &mut Pkt, space: Space, word: u32) {
        if pkt.seen == 1 {
            if self.checked {
                // The title uses indexed mode 2 only for VGT_INDEX_TYPE.
                let first = word & 0xffff;
                let cap = match space { Space::Ctx => 0x2000, Space::Sh => 0x400, Space::Uc => 0x4000 };
                let supported = match pkt.op {
                    op::SET_UCONFIG_REG_INDEX => word == (2 << 28 | REG_VGT_INDEX_TYPE) && pkt.left == 1,
                    op::SET_CONTEXT_REG_INDEX | op::SET_SH_REG_INDEX => false,
                    _ => word == first,
                };
                if !supported || first + pkt.left > cap { return self.unowned(Kind::of(space), word); }
            }
            pkt.first = word & 0xFFFF;
            return;
        }
        let index = pkt.first + (pkt.seen - 2);
        self.write(space, index, word);
    }

    fn write(&mut self, space: Space, index: u32, value: u32) {
        if self.err.is_some() { return; }
        match class(space, index) {
            Class::Run => {
                let Some(member) = self.next_member() else { return };
                let Some((_, _, width)) = member.index else { return self.stop(Refusal::SpanStateUnread, None) };
                if self.checked {
                    // The sealed packet supplies the actual word. A run that
                    // only proves the width can consume a width-only write.
                    // Other fields still require the run's full word to agree.
                    match member.index_word {
                        Some(word) if word != value => return self.stop(Refusal::SpanStateDiffers, Some((Kind::Uc, index))),
                        None if value & !3 != 0 => return self.stop(Refusal::SpanStateUnread, Some((Kind::Uc, index))),
                        _ => {}
                    }
                    if value & !0x40c3 != 0 { return self.unowned(Kind::Uc, index); }
                }
                if crate::gpu::desc::index_element_width(value).map(|bytes| bytes * 8) != Some(width) {
                    return self.stop(Refusal::SpanStateDiffers, Some((Kind::Uc, index)));
                }
            }
            Class::Claimed => {
                if let Err(reason) = (self.reg)(space, index, value) {
                    return self.stop(reason, Some((Kind::of(space), index)));
                }
            }
            Class::Unowned if self.program_words && program_register(space, index) => {},
            Class::Unowned => return self.unowned(Kind::of(space), index),
        }
        self.rec.ops.push(Op::Reg { space, index, value });
    }

    fn index_base(&mut self, value: u64) {
        let Some(member) = self.next_member() else { return };
        let Some((base, ..)) = member.index else { return self.stop(Refusal::SpanStateUnread, None) };
        if base != value { return self.stop(Refusal::SpanStateDiffers, Some((Kind::Op, op::INDEX_BASE))); }
        self.rec.ops.push(Op::IndexBase(value));
    }

    fn index_count(&mut self, value: u32) {
        let Some(member) = self.next_member() else { return };
        let Some((_, count, _)) = member.index else { return self.stop(Refusal::SpanStateUnread, None) };
        if count != value { return self.stop(Refusal::SpanStateDiffers, Some((Kind::Op, op::INDEX_BUFFER_SIZE))); }
        self.rec.ops.push(Op::IndexCount(value));
    }

    fn set_base(&mut self, selector: u32, value: u64) {
        if self.checked {
            let Some(Op::Packet { header, .. }) = self.rec.ops.last() else {
                return self.unowned(Kind::Op, op::SET_BASE);
            };
            if !matches!((selector, header & 0xff), (1, 0) | (2, 2)) {
                return self.unowned(Kind::Op, selector);
            }
        }
        // The dispatch base is kept for ordered hand-back.
        if selector == 2 { return self.rec.ops.push(Op::DispatchBase(value)); }
        let Some(member) = self.next_member() else { return };
        let Some(base) = member.base else { return self.stop(Refusal::SpanStateUnread, None) };
        if base != value { return self.stop(Refusal::SpanStateDiffers, Some((Kind::Op, op::SET_BASE))); }
        self.rec.ops.push(Op::DrawBase(value));
    }
}

/// Builds `record` for a part of `members` members whose first DRAW starts the span. `member`
/// gives each member's address and sealed values, `sh` its SH action, `reg` reads the live
/// context, and `words` reads the span's bytes `[start, end)` word by word (false: a read failed). The
/// reader stops at the first word its `visit` answers false to (a refusal is set) and reads no more.
/// Nothing is read before `watched` (the packet walks gate): a skip the observers cannot see is
/// refused. On any refusal the record is empty again.
pub(in crate::gpu) fn stage(
    record: &mut SpanRecord, watched: bool, members: usize, member: &dyn Fn(usize) -> StageMember, sh: &[ShAction],
    reg: &mut dyn FnMut(Space, u32) -> u32, words: &mut dyn FnMut(u64, u64, &mut dyn FnMut(u64, u32) -> bool) -> bool,
) -> Result<(), Stop> {
    stage_words(record, watched, members, member, sh, false, false,
        &mut |space, index, expected| if reg(space, index) == expected { Ok(()) } else { Err(Refusal::SpanTargetChanged) },
        words)
}

pub(in crate::gpu) fn stage_sealed(
    record: &mut SpanRecord, watched: bool, members: usize, member: &dyn Fn(usize) -> StageMember, sh: &[ShAction],
    reg: &mut dyn FnMut(Space, u32, u32) -> Result<(), Refusal>, proof: Arc<PacketSeal>,
) -> Result<(), Stop> {
    stage_ordered(record, watched, members, member, sh, reg, proof, false)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::gpu::native_pass) fn stage_ordered(
    record: &mut SpanRecord, watched: bool, members: usize, member: &dyn Fn(usize) -> StageMember, sh: &[ShAction],
    reg: &mut dyn FnMut(Space, u32, u32) -> Result<(), Refusal>, proof: Arc<PacketSeal>, program_words: bool,
) -> Result<(), Stop> {
    record.clear();
    let unread = Stop { reason: Refusal::SpanStateUnread, what: None };
    if members == 0 { return Err(unread); }
    let first = member(0).draw;
    let (ordinal, words) = proof.range(first, member(members - 1).draw).ok_or(unread)?;
    if proof.packet(ordinal).is_none_or(|(_, words)| words.len() != 5
        || words[0] != crate::hle::libs::agc::pm4_hdr(op::DRAW_INDEX_INDIRECT, 4, false))
    { return Err(unread); }
    stage_words(record, watched, members, member, sh, true, program_words, reg, &mut |_, _, visit| {
        for (i, &word) in words.iter().enumerate().skip(5) {
            if !visit(first + 4 * i as u64, word) { break; }
        }
        true
    })?;
    record.packet_next = ordinal;
    record.program_words = program_words;
    record.proof = Some(proof);
    Ok(())
}

fn stage_words(
    record: &mut SpanRecord, watched: bool, members: usize, member: &dyn Fn(usize) -> StageMember, sh: &[ShAction],
    checked: bool, program_words: bool, reg: &mut dyn FnMut(Space, u32, u32) -> Result<(), Refusal>,
    words: &mut dyn FnMut(u64, u64, &mut dyn FnMut(u64, u32) -> bool) -> bool,
) -> Result<(), Stop> {
    record.clear();
    if !watched { return Err(Stop { reason: Refusal::SpanUnwatched, what: None }); }
    if members == 0 || sh.len() < members { return Err(Stop { reason: Refusal::SpanStateUnread, what: None }); }
    let (first, last) = (member(0).draw, member(members - 1).draw);
    record.ops.push(Op::Draw { at: first, sh: sh[0], issued: false });
    record.lo = first + 20;
    record.hi = last;
    if members > 1 {
        let (start, end) = (first + 20, last + 20);
        let mut parse = Parse { rec: &mut *record, members, member, sh, reg, checked, program_words, next: 1, expect: start, pkt: None, err: None };
        let read = words(start, end, &mut |at, word| parse.visit(at, word));
        let result = match parse.err.take() {
            // A refusal found while reading outranks a read that failed after it.
            Some(stop) => Err(stop),
            None if !read => Err(Stop { reason: Refusal::SpanStateUnread, what: None }),
            None if parse.pkt.is_some() || parse.next != members => Err(Stop { reason: Refusal::SpanStateDiffers, what: None }),
            None => Ok(()),
        };
        if let Err(stop) = result {
            record.clear();
            return Err(stop);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const INDEX: (u64, u32, u32) = (0x10_0000_2000, 100, 16);
    const BASE: u64 = 0x5000;

    fn hdr(code: u32, payload: u32) -> u32 { 3 << 30 | (payload - 1) << 16 | code << 8 }

    fn set(code: u32, first: u32, values: &[u32]) -> Vec<u32> {
        let mut words = vec![hdr(code, 1 + values.len() as u32), first];
        words.extend_from_slice(values);
        words
    }

    fn index_base(address: u64) -> Vec<u32> { vec![hdr(op::INDEX_BASE, 2), address as u32, (address >> 32) as u32] }
    fn index_size(count: u32) -> Vec<u32> { vec![hdr(op::INDEX_BUFFER_SIZE, 1), count] }
    fn index_type(raw: u32) -> Vec<u32> { vec![hdr(op::INDEX_TYPE, 1), raw] }
    fn instances(count: u32) -> Vec<u32> { vec![hdr(op::NUM_INSTANCES, 1), count] }
    fn set_base(selector: u32, address: u64) -> Vec<u32> {
        vec![hdr(op::SET_BASE, 3), selector, address as u32, (address >> 32) as u32]
    }
    fn draw() -> Vec<u32> { vec![hdr(op::DRAW_INDEX_INDIRECT, 4), 0, 0, 0, 0] }

    /// The span's words after the first DRAW: `first` between members 0 and 1, `second` between members 1 and 2.
    struct Layout { words: Vec<(u64, u32)>, draws: [u64; 3] }

    fn layout(first: &[Vec<u32>], second: &[Vec<u32>]) -> Layout {
        let (mut words, mut at, mut draws) = (Vec::new(), 0x1000u64, [0u64; 3]);
        draws[0] = at;
        at += 20;
        let mut put = |packets: &[Vec<u32>], words: &mut Vec<(u64, u32)>, at: &mut u64| {
            for packet in packets { for &word in packet { words.push((*at, word)); *at += 4; } }
        };
        put(first, &mut words, &mut at);
        draws[1] = at;
        put(&[draw()], &mut words, &mut at);
        put(second, &mut words, &mut at);
        draws[2] = at;
        put(&[draw()], &mut words, &mut at);
        Layout { words, draws }
    }

    fn members(draws: [u64; 3]) -> impl Fn(usize) -> StageMember {
        move |i| StageMember { draw: draws[i], base: Some(BASE), index: Some(INDEX), index_word: None }
    }

    const SH: [ShAction; 3] = [[None, None], [Some((0x91, 3)), None], [None, Some((0x92, 4))]];

    fn run(layout: &Layout, member: &dyn Fn(usize) -> StageMember, reg: u32, record: &mut SpanRecord) -> Result<(), Stop> {
        stage(record, true, 3, member, &SH, &mut |_, _| reg, &mut |start, end, visit| {
            for &(at, word) in layout.words.iter().filter(|(at, _)| (start..end).contains(at)) { visit(at, word); }
            true
        })
    }

    #[test]
    fn c2w35_head_reproduces_header_only_skip() {
        let original = instances(2);
        let changed = instances(7);
        let layout = layout(&[original], &[]);
        let mut record = SpanRecord::default();
        run(&layout, &members(layout.draws), 0, &mut record).unwrap();
        assert!(record.open(layout.draws[0]));
        assert!(matches!(record.own(layout.draws[0] + 20, changed[0]), Own::Yes(_)));
        assert_eq!(record.take_counts().packets_owned, 1);
    }

    fn seal(layout: &Layout) -> Arc<PacketSeal> {
        let first = layout.draws[0];
        let mut words = draw();
        words.extend(layout.words.iter().map(|&(_, word)| word));
        Arc::new(PacketSeal::new((1, 2, 3), first, first + 4 * words.len() as u64, words).unwrap())
    }

    fn checked(layout: &Layout, index_word: Option<u32>, reg: Option<u32>, record: &mut SpanRecord) -> Result<(), Stop> {
        let member = |i| StageMember { index_word, ..members(layout.draws)(i) };
        stage_sealed(record, true, 3, &member, &SH, &mut |_, _, expected| match reg {
            None => Err(Refusal::WitnessAbsent),
            Some(word) if word == expected => Ok(()),
            Some(_) => Err(Refusal::SpanTargetChanged),
        }, seal(layout))
    }

    fn consume(record: &mut SpanRecord, at: u64, words: &[u32]) -> Own {
        record.own_fetch(at, Fetch { header: words[0], len: (words.len() - 1) as u64, payload: &|i| words[i as usize + 1] })
    }

    #[test]
    fn c2w35_skip_compares_payload_order_and_closing_draw_before_credit() {
        let first = index_size(100);
        let second = instances(3);
        let layout = layout(&[first.clone(), second.clone()], &[]);
        let [first_draw, second_draw, last_draw] = layout.draws;
        let mut record = SpanRecord::default();
        checked(&layout, None, None, &mut record).unwrap();
        assert!(record.open(first_draw));
        assert!(record.issue_sh(first_draw, SH[0]));

        let start = first_draw + 20;
        let cursor = record.cursor();
        assert_eq!(consume(&mut record, start + 8, &second), Own::Differs);
        assert_eq!(consume(&mut record, start, &second), Own::Differs);
        assert_eq!(consume(&mut record, start, &index_size(101)), Own::Differs);
        assert_eq!(record.cursor(), cursor);
        assert_eq!(record.take_counts().packets_owned, 0);

        assert!(matches!(consume(&mut record, start, &first), Own::Yes(_)));
        assert!(matches!(consume(&mut record, start + 8, &second), Own::Yes(_)));
        assert_eq!(consume(&mut record, second_draw, &draw()), Own::No);
        assert!(record.issue_sh(second_draw, SH[1]));
        let mut changed = draw();
        changed[1] = 1;
        assert_eq!(consume(&mut record, last_draw, &changed), Own::Differs);
        assert_eq!(record.take_counts().packets_owned, 2);
        assert_eq!(record.unapplied().iter().filter(|op| matches!(op, Op::IndexCount(100) | Op::Instances(3) | Op::Draw { issued: true, .. })).count(), 4);
        record.mark_applied();
        assert!(record.unapplied().is_empty());
    }

    #[test]
    fn c2w_38_a_changed_high_half_is_refused_at_consumption() {
        let layout = layout(&[set(op::SET_SH_REG, 0x8b, &[0x6000_0002])], &[]);
        let [a, b, c] = layout.draws;
        let mut record = SpanRecord::default();
        assert!(stage_ordered(&mut record, true, 3, &members(layout.draws), &SH,
            &mut |_, _, _| panic!("program writes witness the later run"), seal(&layout), true).is_ok());
        let mut words = record.witnesses();
        assert_eq!(words.before_draw(a, Space::Sh, 0x8b), None);
        assert_eq!(words.before_draw(b, Space::Sh, 0x8b), Some(0x6000_0002));
        assert_eq!(words.before_draw(a, Space::Sh, 0x8b), None);
        assert!(record.open(a));
        let program = set(op::SET_SH_REG, 0x8b, &[0x6000_0002]);
        assert!(matches!(consume(&mut record, a + 20, &program), Own::Yes(_)));
        assert_eq!(consume(&mut record, b, &draw()), Own::No);
        let cursor = record.cursor();
        let mut changed = draw();
        changed[2] = 0x0091_0000;
        assert_eq!(consume(&mut record, c, &changed), Own::DrawLocation(Refusal::DrawLocationDiffers));
        assert_eq!(record.cursor(), cursor);
        assert_eq!(record.take_counts().packets_owned, 1);
    }

    #[test]
    fn c2w35_checks_selectors_full_index_and_zero_instances_during_staging() {
        let mut record = SpanRecord::default();
        for (stream, index_word, expected) in [
            (set_base(0, BASE), None, Refusal::SpanStateUnowned),
            (set_base(0x10001, BASE), None, Refusal::SpanStateUnowned),
            (set(op::SET_UCONFIG_REG_INDEX, 3 << 28 | REG_VGT_INDEX_TYPE, &[0]), Some(0), Refusal::SpanStateUnowned),
            (set(op::SET_CONTEXT_REG, 0x10200, &[0]), None, Refusal::SpanStateUnowned),
            (set(op::SET_CONTEXT_REG, 0x1fff, &[0, 0]), None, Refusal::SpanStateUnowned),
            (instances(0), None, Refusal::NumInstancesZero),
            (index_type(0x40), None, Refusal::SpanStateUnread),
            (index_type(1), None, Refusal::SpanStateDiffers),
            (index_type(0x40), Some(0), Refusal::SpanStateDiffers),
            (vec![2 << 30], None, Refusal::PacketConsumedUnchecked),
        ] {
            let layout = layout(&[stream], &[]);
            assert_eq!(checked(&layout, index_word, Some(0), &mut record).unwrap_err().reason, expected);
            assert!(!record.staged());
        }
        let width = layout(&[set(op::SET_UCONFIG_REG_INDEX, 2 << 28 | REG_VGT_INDEX_TYPE, &[0])], &[]);
        checked(&width, None, Some(0), &mut record).unwrap();
        assert!(record.ops().contains(&Op::Reg { space: Space::Uc, index: REG_VGT_INDEX_TYPE, value: 0 }));
        let mut dispatch = set_base(2, 0x9000);
        dispatch[0] |= 2;
        let stream = layout(&[set_base(1, BASE), dispatch, index_type(0), set(op::SET_CONTEXT_REG, 0x200, &[0])], &[]);
        assert_eq!(checked(&stream, Some(0), None, &mut record).unwrap_err().reason, Refusal::WitnessAbsent);
        checked(&stream, Some(0), Some(0), &mut record).unwrap();
        assert!(record.ops().contains(&Op::DispatchBase(0x9000)));
    }

    #[test]
    fn span_stage_owns_or_refuses_by_name() {
        let ok = layout(&[index_base(INDEX.0), index_size(100), set_base(0, BASE), instances(2)],
            &[set(op::SET_CONTEXT_REG, 0x200, &[0]), index_type(0), set_base(2, 0x7000), set(op::NOP, 0, &[0x1234])]);
        let mut record = SpanRecord::default();
        run(&ok, &members(ok.draws), 0, &mut record).unwrap();
        let [d0, d1, d2] = ok.draws;
        assert_eq!((record.lo, record.hi), (d0 + 20, d2));
        // In packet order: the first member's slot, its writes, the second member's slot, and so on.
        assert_eq!(record.ops(), [
            Op::Draw { at: d0, sh: SH[0], issued: false },
            Op::Packet { at: d0 + 20, header: hdr(op::INDEX_BASE, 2), len: 1 }, Op::IndexBase(INDEX.0),
            Op::Packet { at: d0 + 32, header: hdr(op::INDEX_BUFFER_SIZE, 1), len: 1 }, Op::IndexCount(100),
            Op::Packet { at: d0 + 40, header: hdr(op::SET_BASE, 3), len: 1 }, Op::DrawBase(BASE),
            Op::Packet { at: d0 + 56, header: hdr(op::NUM_INSTANCES, 1), len: 1 }, Op::Instances(2),
            Op::Draw { at: d1, sh: SH[1], issued: false },
            Op::Packet { at: d1 + 20, header: hdr(op::SET_CONTEXT_REG, 2), len: 1 },
            Op::Reg { space: Space::Ctx, index: 0x200, value: 0 },
            Op::Packet { at: d1 + 32, header: hdr(op::INDEX_TYPE, 1), len: 1 },
            Op::Reg { space: Space::Uc, index: REG_VGT_INDEX_TYPE, value: 0 },
            Op::Packet { at: d1 + 40, header: hdr(op::SET_BASE, 3), len: 1 }, Op::DispatchBase(0x7000),
            Op::Draw { at: d2, sh: SH[2], issued: false },
        ]);
        // A second part reuses the buffer.
        let capacity = record.ops.capacity();
        run(&ok, &members(ok.draws), 0, &mut record).unwrap();
        assert_eq!(record.ops.capacity(), capacity);

        let refuse = |first: &[Vec<u32>], second: &[Vec<u32>], member: Option<&dyn Fn(usize) -> StageMember>, reg: u32| {
            let layout = layout(first, second);
            let default = members(layout.draws);
            let mut record = SpanRecord::default();
            let stop = run(&layout, member.unwrap_or(&default), reg, &mut record).unwrap_err();
            assert!(!record.staged() && record.ops().is_empty(), "a refusal leaves no record");
            (stop.reason, stop.what)
        };
        // The index base or size, the index width, the arguments base: not the values the next member's run holds.
        assert_eq!(refuse(&[index_base(INDEX.0 + 4)], &[], None, 0), (Refusal::SpanStateDiffers, Some((Kind::Op, op::INDEX_BASE))));
        assert_eq!(refuse(&[index_size(99)], &[], None, 0), (Refusal::SpanStateDiffers, Some((Kind::Op, op::INDEX_BUFFER_SIZE))));
        assert_eq!(refuse(&[], &[index_type(1)], None, 0), (Refusal::SpanStateDiffers, Some((Kind::Uc, REG_VGT_INDEX_TYPE))));
        assert_eq!(refuse(&[set_base(0, BASE + 8)], &[], None, 0), (Refusal::SpanStateDiffers, Some((Kind::Op, op::SET_BASE))));
        // A register no table row owns: the first one is named. The witnessed ones too.
        assert_eq!(refuse(&[set(op::SET_CONTEXT_REG, 0x123, &[1])], &[], None, 0), (Refusal::SpanStateUnowned, Some((Kind::Ctx, 0x123))));
        assert_eq!(refuse(&[set(op::SET_CONTEXT_REG, 0x204, &[1])], &[], None, 0), (Refusal::SpanStateUnowned, Some((Kind::Ctx, 0x204))));
        assert_eq!(refuse(&[set(op::SET_SH_REG, 0x90, &[1])], &[], None, 0), (Refusal::SpanStateUnowned, Some((Kind::Sh, 0x90))));
        assert_eq!(refuse(&[set(op::SET_UCONFIG_REG, 0x300, &[1])], &[], None, 0), (Refusal::SpanStateUnowned, Some((Kind::Uc, 0x300))));
        // The first of several writes of one packet.
        assert_eq!(refuse(&[set(op::SET_CONTEXT_REG, 0x200, &[0, 5])], &[], None, 0), (Refusal::SpanStateUnowned, Some((Kind::Ctx, 0x201))));
        // A private NOP, a clear, a pair load with its data off the stage: by name, and the 0x9f pair load is its own name.
        assert_eq!(refuse(&[vec![hdr(op::NOP, 2), DS_MAGIC, 1]], &[], None, 0), (Refusal::SpanStateUnowned, Some((Kind::Op, op::NOP))));
        assert_eq!(refuse(&[vec![hdr(op::CLEAR_STATE, 1), 0]], &[], None, 0), (Refusal::SpanStateUnowned, Some((Kind::Op, op::CLEAR_STATE))));
        assert_eq!(refuse(&[vec![hdr(op::LOAD_CONTEXT_REG_INDEX, 3), 0, 0, 1]], &[], None, 0), (Refusal::SpanPairsUnproven, Some((Kind::Op, op::LOAD_CONTEXT_REG_INDEX))));
        // A claimed register that is not the live value: the claim was made on another one.
        assert_eq!(refuse(&[set(op::SET_CONTEXT_REG, 0x200, &[1])], &[], None, 0), (Refusal::SpanTargetChanged, Some((Kind::Ctx, 0x200))));
        // The same write equal to the live value is owned.
        let equal = layout(&[set(op::SET_CONTEXT_REG, 0x200, &[1])], &[]);
        assert!(run(&equal, &members(equal.draws), 1, &mut SpanRecord::default()).is_ok());
    }

    #[test]
    fn span_stage_refuses_unread_unwatched_and_misplaced_members() {
        let plain = layout(&[index_size(100)], &[]);
        let mut record = SpanRecord::default();
        // Unwatched: nothing is read.
        let stop = stage(&mut record, false, 3, &members(plain.draws), &SH, &mut |_, _| panic!("reg"), &mut |_, _, _| panic!("read")).unwrap_err();
        assert_eq!((stop.reason, stop.what), (Refusal::SpanUnwatched, None));
        // A read that fails, and a value of the walk that was never read.
        let stop = stage(&mut record, true, 3, &members(plain.draws), &SH, &mut |_, _| 0, &mut |_, _, _| false).unwrap_err();
        assert_eq!(stop.reason, Refusal::SpanStateUnread);
        let draws = plain.draws;
        let unread_index = move |i: usize| StageMember { draw: draws[i], base: Some(BASE), index: None, index_word: None };
        assert_eq!(run(&plain, &unread_index, 0, &mut record).unwrap_err().reason, Refusal::SpanStateUnread);
        let unread_base = move |i: usize| StageMember { draw: draws[i], base: None, index: Some(INDEX), index_word: None };
        let based = layout(&[set_base(0, BASE)], &[]);
        assert_eq!(run(&based, &unread_base, 0, &mut record).unwrap_err().reason, Refusal::SpanStateUnread);
        // A refusal found before a failed read is the one named.
        let bad = layout(&[set(op::SET_CONTEXT_REG, 0x123, &[1])], &[]);
        let stop = stage(&mut record, true, 3, &members(bad.draws), &SH, &mut |_, _| 0, &mut |start, end, visit| {
            for &(at, word) in bad.words.iter().filter(|(at, _)| (start..end).contains(at)) { visit(at, word); }
            false
        }).unwrap_err();
        assert_eq!(stop.reason, Refusal::SpanStateUnowned);
        // A DRAW that is not the part's next member, a member that never comes, a packet cut off by the span's end.
        let stray = layout(&[draw()], &[]);
        assert_eq!(run(&stray, &members(stray.draws), 0, &mut record).unwrap_err().what, Some((Kind::Op, op::DRAW_INDEX_INDIRECT)));
        let short = layout(&[index_size(100)], &[]);
        let moved = short.draws;
        let late = move |i: usize| StageMember { draw: if i == 2 { moved[2] + 4 } else { moved[i] }, base: Some(BASE), index: Some(INDEX), index_word: None };
        assert!(run(&short, &late, 0, &mut record).is_err());
        let mut cut = layout(&[index_base(INDEX.0)], &[]);
        cut.words.pop();
        assert_eq!(run(&cut, &members(cut.draws), 0, &mut record).unwrap_err().reason, Refusal::SpanStateDiffers);
        // One member: no span words, no read; the SH slot is still the record's.
        let one = stage(&mut record, true, 1, &|_| StageMember { draw: 0x2000, base: None, index: None, index_word: None }, &SH, &mut |_, _| panic!("reg"),
            &mut |_, _, _| panic!("read"));
        assert!(one.is_ok());
        assert_eq!((record.lo, record.hi, record.ops().len()), (0x2014, 0x2000, 1));
    }

    #[test]
    fn span_stage_stops_reading_at_the_first_refusal_and_names_the_same_one() {
        // A refusal on the first packet, then a long tail: the reader that honours `visit` ends there.
        let tail: Vec<Vec<u32>> = (0..64).map(|i| set(op::SET_CONTEXT_REG, 0x200 + i, &[0])).collect();
        let mut packets = vec![set(op::SET_CONTEXT_REG, 0x123, &[1])];
        packets.extend(tail);
        let bad = layout(&packets, &[]);
        let mut record = SpanRecord::default();
        let mut stopping = 0usize;
        let stop = stage(&mut record, true, 3, &members(bad.draws), &SH, &mut |_, _| 0, &mut |start, end, visit| {
            for &(at, word) in bad.words.iter().filter(|(at, _)| (start..end).contains(at)) { stopping += 1; if !visit(at, word) { break; } }
            true
        }).unwrap_err();
        let mut reading_all = 0usize;
        let all = stage(&mut record, true, 3, &members(bad.draws), &SH, &mut |_, _| 0, &mut |start, end, visit| {
            for &(at, word) in bad.words.iter().filter(|(at, _)| (start..end).contains(at)) { reading_all += 1; visit(at, word); }
            true
        }).unwrap_err();
        // The same refusal either way; the stopping reader saw only the packet that refused (its header and 2 words), not the tail.
        assert_eq!((stop.reason, stop.what), (all.reason, all.what));
        assert_eq!(stop.reason, Refusal::SpanStateUnowned);
        assert!(stopping <= 3, "read {stopping} words past the refusal");
        assert!(reading_all > 64 && stopping < reading_all);
        assert!(!record.staged());
    }

    #[test]
    fn span_record_skips_in_order_voids_unissued_members_and_hands_back_in_order() {
        let ok = layout(&[index_base(INDEX.0), index_size(100)], &[set(op::SET_CONTEXT_REG, 0x200, &[0]), instances(2)]);
        let mut record = SpanRecord::default();
        run(&ok, &members(ok.draws), 0, &mut record).unwrap();
        let [d0, d1, d2] = ok.draws;
        assert!(record.open(d0));
        assert_eq!(record.lo, d0 + 20);
        // Not a state packet: the old core runs it, the span is not asked to own it.
        assert_eq!(record.own(d1, hdr(op::DRAW_INDEX_INDIRECT, 4)), Own::No);
        // The first member's SH action; then the packets in order.
        assert!(record.issue_sh(d0, SH[0]));
        assert_eq!(record.cursor(), 1);
        // Not what the record expects here: a different header, a different address. Nothing is consumed.
        assert_eq!(record.own(d0 + 20, hdr(op::INDEX_BASE, 3)), Own::Differs);
        assert_eq!(record.own(d0 + 24, hdr(op::INDEX_BASE, 2)), Own::Differs);
        assert_eq!(record.cursor(), 1);
        assert_eq!(record.own(d0 + 20, hdr(op::INDEX_BASE, 2)), Own::Yes(1));
        assert_eq!(record.own(d0 + 32, hdr(op::INDEX_BUFFER_SIZE, 1)), Own::Yes(3));
        // The old core skipped the second member's draw: its slot is void when the next state packet comes.
        assert_eq!(record.own(d1 + 20, hdr(op::SET_CONTEXT_REG, 2)), Own::Yes(6));
        assert_eq!(record.writes_of(6), [Op::Reg { space: Space::Ctx, index: 0x200, value: 0 }]);
        assert_eq!(record.own(d1 + 32, hdr(op::NUM_INSTANCES, 1)), Own::Yes(8));
        assert!(record.issue_sh(d2, SH[2]));
        // Entries given to the CP, in order: the issued SH actions and the writes, never a void slot.
        let given: Vec<_> = record.unapplied().iter().filter(|op| !matches!(op, Op::Draw { issued: false, .. })).copied().collect();
        assert_eq!(given, [
            Op::Draw { at: d0, sh: SH[0], issued: true },
            Op::Packet { at: d0 + 20, header: hdr(op::INDEX_BASE, 2), len: 1 }, Op::IndexBase(INDEX.0),
            Op::Packet { at: d0 + 32, header: hdr(op::INDEX_BUFFER_SIZE, 1), len: 1 }, Op::IndexCount(100),
            Op::Packet { at: d1 + 20, header: hdr(op::SET_CONTEXT_REG, 2), len: 1 },
            Op::Reg { space: Space::Ctx, index: 0x200, value: 0 },
            Op::Packet { at: d1 + 32, header: hdr(op::NUM_INSTANCES, 1), len: 1 }, Op::Instances(2),
            Op::Draw { at: d2, sh: SH[2], issued: true },
        ]);
        record.mark_applied();
        assert!(record.unapplied().is_empty());
        // Counts: four owned packets and their four writes, two SH slots; the D1 counters start at zero.
        let counts = record.take_counts();
        assert_eq!((counts.packets_owned, counts.writes_owned, counts.sh_slots, counts.old_state_in_covered, counts.old_core_in_covered, counts.differs_at_skip), (4, 4, 2, 0, 0, 0));
        assert_eq!((counts.helper_in_covered, counts.first_old), (0, None));
        assert_eq!(record.take_counts(), Counts::default());
        // The SH slot of a member the record does not expect is the caller's to apply.
        assert!(!record.issue_sh(d2 + 0x100, SH[0]));
        // A broken record owns nothing more and reports it once.
        record.break_here();
        assert!(!record.issue_sh(d2, SH[0]));
        // The range is [lo, hi): a state packet the old core applies, then a command, are counted, the first one named.
        let state = hdr(op::SET_SH_REG, 2);
        record.classify(d0 + 20, state, false);
        record.classify(d0 + 24, hdr(op::PFP_SYNC_ME, 1), false);
        let counts = record.take_counts();
        assert_eq!((counts.old_state_in_covered, counts.old_core_in_covered, counts.differs_at_skip), (1, 1, 1));
        assert_eq!(counts.first_old, Some((op::SET_SH_REG, d0 + 20)));
        // A disarm keeps the break for the caller: the counts stay, the range goes.
        record.disarm();
        assert!(!record.staged() && !record.broken);
        assert_eq!(record.take_counts().differs_at_skip, 1);
        // A member that never matches closes the span at open; the part's first issued member may be a later one.
        let mut later = SpanRecord::default();
        run(&ok, &members(ok.draws), 0, &mut later).unwrap();
        assert!(later.open(d1));
        assert_eq!((later.lo, later.cursor()), (d1 + 20, 5));
        assert!(!later.open(0x9999) && !later.staged());
    }

    /// D1 classes (SPEC-D1-ITEMS item 2): what the old core runs inside `[lo, hi)` and how it is counted.
    #[test]
    fn span_classifier_counts_old_state_and_old_core_by_the_final_rule() {
        let new = || SpanRecord::fixture(0x1014, 0x1040, vec![]);
        let count = |record: &mut SpanRecord| { let counts = record.take_counts(); (counts.old_state_in_covered, counts.old_core_in_covered, counts.first_old) };
        // State the old core applies: the owned set, pair loads, CLEAR_STATE, CONTEXT_CONTROL.
        for code in [op::SET_CONTEXT_REG, op::SET_SH_REG_INDEX, op::SET_UCONFIG_REG, op::INDEX_BASE, op::INDEX_TYPE, op::INDEX_BUFFER_SIZE,
            op::NUM_INSTANCES, op::SET_BASE, op::LOAD_CONTEXT_REG_INDEX, op::LOAD_SH_REG_INDEX, op::LOAD_UCONFIG_REG, op::CLEAR_STATE, op::CONTEXT_CONTROL]
        {
            let mut record = new();
            record.classify(0x1020, hdr(code, 2), false);
            assert_eq!(count(&mut record), (1, 0, Some((code, 0x1020))), "{code:#x}");
        }
        // Any other packet is an old-core command, except a member DRAW and a plain NOP; a private NOP counts.
        for (code, private, want) in [(op::PFP_SYNC_ME, false, 1), (op::COPY_DATA, false, 1), (op::DRAW_INDEX_2, false, 1),
            (op::DRAW_INDEX_INDIRECT, false, 0), (op::NOP, false, 0), (op::NOP, true, 1)]
        {
            let mut record = new();
            record.classify(0x1020, hdr(code, 2), private);
            let (state, core, first) = count(&mut record);
            assert_eq!((state, core, first.is_some()), (0, want, want == 1), "{code:#x} private={private}");
        }
        // The range is [lo, hi): the first member's own DRAW (below lo) and the last member's DRAW (hi) are outside.
        let mut record = new();
        record.classify(0x1000, hdr(op::PFP_SYNC_ME, 1), false);
        record.classify(0x1040, hdr(op::SET_SH_REG, 2), false);
        record.classify(0x1013, hdr(op::SET_SH_REG, 2), false);
        assert_eq!(count(&mut record), (0, 0, None));
        // The first one stays the first; an old DRAW and a split count as D1 says.
        record.classify(0x1020, hdr(op::COPY_DATA, 4), false);
        record.classify(0x1024, hdr(op::SET_SH_REG, 2), false);
        record.note_old_draw(0x1030);
        record.note_old_draw(0x1040);
        record.note_split(0x1040);
        record.note_split(0x103C);
        let counts = record.take_counts();
        assert_eq!((counts.old_state_in_covered, counts.old_core_in_covered, counts.helper_in_covered, counts.first_old),
            (1, 2, 1, Some((op::COPY_DATA, 0x1020))));
        // A span that is not open (hi 0) counts nothing, and a shrink only ever lowers the range.
        let mut closed = SpanRecord::default();
        closed.classify(0x1020, hdr(op::COPY_DATA, 4), false);
        closed.note_old_draw(0x1020);
        closed.note_split(0x10);
        closed.shrink(0x2000);
        assert_eq!((closed.hi, closed.take_counts()), (0, Counts::default()));
        let mut record = new();
        record.shrink(0x2000);
        assert_eq!(record.hi, 0x1040);
        record.shrink(0x1030);
        assert_eq!(record.hi, 0x1030);
        record.classify(0x1030, hdr(op::SET_SH_REG, 2), false);
        assert_eq!(record.take_counts().old_state_in_covered, 0);
    }

    #[test]
    fn span_state_set_is_the_census_set() {
        for code in [op::SET_CONTEXT_REG, op::SET_CONTEXT_REG_INDEX, op::SET_SH_REG, op::SET_SH_REG_INDEX, op::SET_UCONFIG_REG,
            op::SET_UCONFIG_REG_INDEX, op::INDEX_BASE, op::INDEX_TYPE, op::INDEX_BUFFER_SIZE, op::NUM_INSTANCES, op::SET_BASE]
        {
            assert!(is_state(hdr(code, 2)), "{code:#x}");
        }
        for code in [op::NOP, op::DRAW_INDEX_INDIRECT, op::LOAD_CONTEXT_REG_INDEX, op::CLEAR_STATE, op::CONTEXT_CONTROL,
            op::LOAD_SH_REG_INDEX, op::LOAD_UCONFIG_REG, op::COPY_DATA, op::SET_CONFIG_REG, op::SET_PREDICATION]
        {
            assert!(!is_state(hdr(code, 2)), "{code:#x}");
        }
        assert!(!is_state(2 << 30 | op::SET_SH_REG << 8));
        assert!(is_member_or_nop(hdr(op::NOP, 1)) && is_member_or_nop(hdr(op::DRAW_INDEX_INDIRECT, 4)) && !is_member_or_nop(hdr(op::COPY_DATA, 4)));
        assert_eq!((census_space(hdr(op::SET_CONTEXT_REG, 2)), census_space(hdr(op::SET_UCONFIG_REG_INDEX, 2)),
            census_space(hdr(op::SET_SH_REG, 2)), census_space(hdr(op::INDEX_BASE, 2))), (Some(Space::Ctx), Some(Space::Uc), None, None));
    }
}

// Protected input shared by the whole-pass inventory. A byte copy, map generation,
// or equal hash is not evidence that a mutable guest range survived until use.
pub(in crate::gpu) mod consumed {
    use std::{ops::Range, sync::Arc};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(in crate::gpu) struct Storage {
        pub allocation: u64,
        pub generation: u64,
        pub mapping: u64,
        pub version: u64,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(in crate::gpu) enum PinFailure {
        Unproven,
        Changed,
    }

    /// The provider must cover CPU, DMA, shader and aliased writes, and retirement,
    /// from construction. A lost, wrapped, open or replaced version cannot be pinned.
    pub(in crate::gpu) trait AllWriters {
        /// Return immediately. The pin prevents writes, remaps and reuse of the
        /// extent until dropped. Never return a pin from a re-read or hash match.
        fn try_pin(&self, storage: Storage, range: Range<u64>) -> Result<Box<dyn ReadPin>, PinFailure>;
    }

    pub(in crate::gpu) trait ReadPin: Send + Sync {}

    pub(in crate::gpu) struct Words {
        storage: Storage,
        start: u64,
        end: u64,
        words: Arc<[u32]>,
        _pin: Option<Box<dyn ReadPin>>,
    }

    impl Words {
        /// Use for immutable command storage that the dispatcher actually consumes.
        /// Its identity must name the retained construction, not a guest-memory copy
        /// taken for comparison while execution reads elsewhere.
        pub(in crate::gpu) fn immutable(storage: Storage, start: u64, words: Arc<[u32]>) -> Option<Self> {
            let end = Self::checked_end(storage, start, words.len())?;
            Some(Self { storage, start, end, words, _pin: None })
        }

        /// Pin the expected construction version before reading any words.
        /// The returned storage retains that pin for every later use.
        pub(in crate::gpu) fn versioned(
            storage: Storage, start: u64, count: usize, writers: &dyn AllWriters,
            read: impl FnOnce() -> Option<Arc<[u32]>>,
        ) -> Result<Self, PinFailure> {
            let end = Self::checked_end(storage, start, count).ok_or(PinFailure::Unproven)?;
            let pin = writers.try_pin(storage, start..end)?;
            let words = read().filter(|words| words.len() == count).ok_or(PinFailure::Unproven)?;
            Ok(Self { storage, start, end, words, _pin: Some(pin) })
        }

        fn checked_end(storage: Storage, start: u64, count: usize) -> Option<u64> {
            if storage.allocation == 0 || storage.generation == 0 || start == 0 || start & 3 != 0
                || count == 0 || count > super::PacketSeal::MAX_WORDS
            { return None; }
            start.checked_add(4 * count as u64)
        }

        pub(in crate::gpu) fn storage(&self) -> Storage { self.storage }

        pub(in crate::gpu) fn range(&self) -> Range<u64> { self.start..self.end }

        pub(in crate::gpu) fn get(&self, at: u64, count: usize) -> Option<&[u32]> {
            let offset = at.checked_sub(self.start)?;
            if offset & 3 != 0 { return None; }
            let first = usize::try_from(offset / 4).ok()?;
            self.words.get(first..first.checked_add(count)?)
        }
    }
}
