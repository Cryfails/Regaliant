//! Armed Spot command inventory. The dispatcher fills it from the exact
//! protected inputs it would consume, before either renderer issues the bind.
//! Advancement follows the execution cursor, including its pre-setup prefix.
//! The finished inventory carries the input pins through worker and retry use.
#![allow(dead_code)] // Producers and consumers land in the integration wave.

use std::{collections::BTreeMap, ops::Range, sync::Arc};

use crate::gpu::native_pass::{
    clip::stamp::reach::{DrawKey, PATH},
    direct::span::consumed::{PinFailure, Storage, Words},
    packet::spot::{self, ClearOutcome, FillResult, SpotPassCapture, ViewportBranch, ViewportWrite},
};
use crate::hle::libs::{agc::pm4_hdr, agc_cmd::{DS_MAGIC, op, pop}};

const MAX_WORDS: usize = 16 * 1024;
const MAX_PACKETS: usize = 2048;
const MAX_RANGES: usize = 128;
const MAX_WRITES: usize = 4096;
const CLIP: u32 = 0x204;
const VIEWPORT: u32 = 0x10f;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Refusal {
    History, Identity, Grown, Resubmitted, SharedWriter, Secondary,
    Snapshot, StreamChanged, PairChanged, PairWindow, PairReceipt, CachedWord, Offset,
    Budget, WritesUnknown, ShaderWrites, MemoryWrite, UnknownOpcode, Predicate,
    Branch, StackUnderflow, StackOverflow, Unseeded, DefaultClip, Bit22, Viewport, Clear, Unclosed,
}

impl Refusal {
    pub(in crate::gpu) fn name(self) -> &'static str {
        match self {
            Self::History | Self::Identity | Self::Snapshot | Self::Budget => "clip_stamp_unmapped_entry",
            Self::Grown => "clip_stamp_grown",
            Self::Resubmitted => "clip_stamp_resubmitted",
            Self::SharedWriter => "clip_stamp_shared_writer",
            Self::Secondary => "sw_secondary_clip_write",
            Self::StreamChanged => "clip_stream_changed_at_use",
            Self::PairChanged => "clip_pair_changed_at_use",
            Self::PairWindow => "clip_stamp_block_window",
            Self::PairReceipt => "clip_pair_unreceipted",
            Self::CachedWord => "clip_cached_word_differs",
            Self::Offset => "clip_stamp_block_offset",
            Self::WritesUnknown => "clip_stamp_writes_unknown",
            Self::ShaderWrites => "shader_write_unknown",
            Self::MemoryWrite => "clip_stamp_memory_write",
            Self::UnknownOpcode => "clip_stamp_unknown_opcode",
            Self::Predicate => "clip_stamp_predicated",
            Self::Branch => "clip_stamp_branch",
            Self::StackUnderflow => "clip_stamp_pop_empty",
            Self::StackOverflow => "clip_stamp_stack_overflow",
            Self::Unseeded => "clip_stamp_unseeded",
            Self::DefaultClip => "clip_stamp_default",
            Self::Bit22 => "clip_stamp_bit22",
            Self::Viewport => "effective_attachments_unread",
            Self::Clear => "clear_intent_unread",
            Self::Unclosed => "packet_consumed_unchecked",
        }
    }

    pub(in crate::gpu) fn ue(self) -> Option<&'static str> {
        match self {
            Self::History => Some("ue_history_lost"),
            Self::Identity => Some("ue_identity_ambiguous"),
            Self::Snapshot | Self::StreamChanged | Self::PairChanged => Some("ue_snapshot_unproven"),
            Self::Budget => Some("ue_budget_exhausted"),
            _ => None,
        }
    }

    pub(in crate::gpu) fn sw(self) -> &'static str {
        if self == Self::Budget { "sw_submit_budget" } else { self.name() }
    }

    pub(in crate::gpu) fn protection(failure: PinFailure, pairs: bool) -> Self {
        match failure {
            PinFailure::Changed if pairs => Self::PairChanged,
            PinFailure::Changed => Self::StreamChanged,
            PinFailure::Unproven => Self::Snapshot,
        }
    }
}

type Check<T> = Result<T, Refusal>;

/// Stamp and route identity is joined by the accepted-entry producer, before
/// the command cursor is opened. A repeat must name the original acceptance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Accepted {
    pub epoch: u64,
    pub queue: u32,
    pub submission: u64,
    pub entry: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Construction {
    pub object: u64,
    pub id: u64,
    pub stamp_generation: u64,
    pub route_generation: u64,
    pub producer: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Lifecycle {
    Construct, Grow, Reset, Retire,
}

pub(in crate::gpu) struct Lifetime {
    pub construction: Construction,
    pub bounds: Range<u64>,
    pub cursor: u64,
    pub accepted: Range<u64>,
    pub first_use: Accepted,
    pub lifecycle: Box<[Lifecycle]>,
    /// Checked title primary authorization plus complete store attribution
    /// since construction. Bind replacement and sticky conflicts survive reset.
    pub producer_history: Check<()>,
    pub storage: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Occurrence {
    pub ordinal: usize,
    pub buffer: usize,
    pub packet: u64,
    pub callers: [u64; PATH],
    pub depth: u8,
}

/// Checked emission receipt, at its committed destination. Its bytes come
/// from the emission receipt independently of the dispatcher's fetch.
pub(in crate::gpu) struct Emit<'a> {
    pub producer: u64,
    pub invocation: u64,
    pub site: u64,
    pub construction: Construction,
    pub destination: u64,
    pub words: &'a [u32],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Context {
    Clear, Push, Restore { push: usize }, PushClear,
}

pub(in crate::gpu) struct Command {
    pub at: Occurrence,
    pub producer: u64,
    pub invocation: u64,
    pub site: u64,
    pub in_pass: bool,
    pub context: Option<Context>,
    pub issued: Option<u32>,
    words: usize,
}

pub(in crate::gpu) struct Child {
    pub call: Occurrence,
    pub target: u64,
    pub dwords: u32,
    pub chain: bool,
    pub sealed: usize,
    /// The next global command ordinal when this child returned or completed.
    pub returned_before: Option<usize>,
    pub return_order: Option<usize>,
}

pub(in crate::gpu) struct Reference {
    pub command: Occurrence,
    pub storage: usize,
    pub address: u64,
    pub dwords: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum PairScope {
    Prefix,
    Pass,
    Shared,
}

pub(in crate::gpu) struct PairWindow {
    pub data_bounds: Range<u64>,
    pub opened_before_setup: bool,
    /// Derived from committed store attribution across the entire final window.
    pub scope: PairScope,
    pub storage: usize,
    pub committed_count: u32,
}

pub(in crate::gpu) struct Block {
    pub command: Occurrence,
    pub header: [u32; 4],
    pub table: u64,
    pub generation: Storage,
    pub window: PairWindow,
    pub setters: Vec<SetterReceipt>,
}

/// The setter producer only returns this after matching the hook, pair store
/// and count store to one invocation. Duplicate or missing matches refuse.
#[derive(Debug)]
pub(in crate::gpu) struct SetterReceipt {
    pub at: Occurrence,
    pub producer: u64,
    pub construction: Construction,
    pub encoder: u64,
    pub encoder_cb: u64,
    pub invocation: u64,
    pub site: u64,
    pub table: Storage,
    pub index: u32,
    pub pair_address: u64,
    pub committed_pair: [u32; 2],
    pub count_address: u64,
    pub committed_count: u32,
    pub cached_address: u64,
    pub cached_word: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct Word {
    pub command: usize,
    pub address: u64,
    pub value: u32,
}

#[derive(Clone, Copy)]
struct ContextWords {
    clip: Check<Word>,
    viewport: [Option<Word>; 6],
}

pub(in crate::gpu) struct Write {
    pub at: Option<Occurrence>,
    pub queue: u32,
    pub submission: u64,
    pub range: Range<u64>,
    pub complete_through: u64,
}

pub(in crate::gpu) struct Draw {
    pub key: DrawKey,
    pub at: Occurrence,
    pub viewport: Option<[Word; 6]>,
    pub clip: Check<Word>,
    pub prior_writes: usize,
    pub veto: Check<()>,
}

pub(in crate::gpu) struct Input {
    pub accepted: Accepted,
    pub lifetimes: Vec<Lifetime>,
    pub protected: Vec<Words>,
    pub prior_writes: Check<Vec<Write>>,
    pub(in crate::gpu::native_pass) handover: Option<crate::gpu::native_pass::handover::Construction>,
    pub root_window: Range<u64>,
    /// Proven number of draw and dispatch packets before root_window.start.
    pub root_draw_ordinal: u32,
    /// The checked cursor before the setup bind. The root extent also includes
    /// any governing prefix and ends at the checked fade-return cursor.
    pub setup_cursor: u64,
}

struct Frame {
    buffer: usize,
    next: u64,
    end: u64,
    draw_ordinal: u32,
    edge: Option<usize>,
    in_pass: bool,
}

pub(in crate::gpu) struct Record {
    capture: Arc<SpotPassCapture>,
    input: Input,
    commands: Vec<Command>,
    children: Vec<Child>,
    blocks: Vec<Block>,
    references: Vec<Reference>,
    draws: BTreeMap<([u64; PATH], u64), Draw>,
    writes: Vec<Write>,
    first_pass: Option<usize>,
    viewport_at_bind: Option<[Word; 6]>,
    clear: Vec<Occurrence>,
    terminal_veto: Check<()>,
}

pub(in crate::gpu) struct Builder {
    record: Record,
    frames: Vec<Frame>,
    callers: [u64; PATH],
    state: ContextWords,
    stack: Vec<(usize, ContextWords)>,
    word_budget: usize,
    protected: BTreeMap<u64, u64>,
    pending: Option<Occurrence>,
    pair_index: u32,
    returns: usize,
    veto: Check<()>,
    failure: Option<RefusedSuffix>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) struct RefusedSuffix {
    pub from: usize,
    pub reason: Refusal,
    pub writes: Refusal,
}

fn encloses(outer: &Range<u64>, inner: &Range<u64>) -> bool {
    outer.start <= inner.start && inner.start <= inner.end && inner.end <= outer.end
}

fn kind(words: &[u32]) -> Check<Option<u32>> {
    let header = words[0];
    if header == 0x8000_0000 && words.len() == 1 { return Ok(None); }
    if header >> 30 != 3 || ((header >> 16) & 0x3fff) as usize + 2 != words.len() {
        return Err(Refusal::UnknownOpcode);
    }
    if header & 1 != 0 { return Err(Refusal::Predicate); }
    Ok(Some((header >> 8) & 0xff))
}

#[inline]
pub(in crate::gpu::native_pass) fn arm(
    stamp_or_keymap: bool, capture: impl FnOnce() -> Check<Arc<SpotPassCapture>>,
    input: impl FnOnce() -> Check<Input>,
) -> Result<Option<Builder>, RefusedSuffix> {
    // The caller already selected its armed dispatch. No additional settings
    // read is needed when the stamp and key map are both off.
    start(stamp_or_keymap && super::super::super::boot_request().prepare, capture, input)
}

fn start(
    armed: bool, capture: impl FnOnce() -> Check<Arc<SpotPassCapture>>, input: impl FnOnce() -> Check<Input>,
) -> Result<Option<Builder>, RefusedSuffix> {
    if !armed { return Ok(None); }
    let build = || Builder::new(capture()?, input()?);
    build().map(Some).map_err(|reason| RefusedSuffix { from: 0, reason, writes: Refusal::WritesUnknown })
}

impl Builder {
    fn new(capture: Arc<SpotPassCapture>, mut input: Input) -> Check<Self> {
        if capture.fade_return != Some(0xa130c1) { return Err(Refusal::Unclosed); }
        let id = capture.identity;
        let root = input.lifetimes.first().ok_or(Refusal::History)?;
        let c = root.construction;
        if input.accepted.queue != crate::gpu::GFX || input.accepted.submission == 0
            || input.accepted.epoch != id.epoch || c.object != id.cb || c.producer != id.producer
            || !match id.generation {
                Some(spot::Generation::Ordered(generation)) => c.route_generation == generation,
                Some(spot::Generation::Handover(construction, generation)) =>
                    input.handover == Some(construction) && c.route_generation == generation,
                None => false,
            }
            || !encloses(&root.accepted, &input.root_window) || input.root_window.is_empty()
            || !(input.root_window.start..=input.root_window.end).contains(&input.setup_cursor)
            || (input.setup_cursor | input.root_window.start | input.root_window.end) & 3 != 0
        { return Err(Refusal::Identity); }

        if input.protected.len() > MAX_RANGES || input.lifetimes.len() > MAX_RANGES {
            return Err(Refusal::Budget);
        }
        let mut protected = BTreeMap::new();
        let mut unique_words = 0;
        for words in &input.protected {
            let range = words.range();
            if words.storage().mapping != id.mapping
                || protected.range(..range.end).next_back().is_some_and(|(_, end)| *end > range.start)
            { return Err(Refusal::Snapshot); }
            unique_words += ((range.end - range.start) / 4) as usize;
            if unique_words > MAX_WORDS { return Err(Refusal::Budget); }
            protected.insert(range.start, range.end);
        }
        let mut child_ranges = BTreeMap::new();
        for child in input.lifetimes.iter().skip(1) {
            let key = (child.accepted.start, child.accepted.end);
            if child_ranges.insert(key, child.construction).is_some() { return Err(Refusal::Identity); }
        }
        let next = input.root_window.start;
        let end = input.root_window.end;
        let draw_ordinal = input.root_draw_ordinal;
        let prior = std::mem::replace(&mut input.prior_writes, Ok(Vec::new()));
        let mut builder = Self {
            record: Record { capture, input, commands: Vec::new(), children: Vec::new(), blocks: Vec::new(), references: Vec::new(),
                draws: BTreeMap::new(), writes: Vec::new(), first_pass: None, viewport_at_bind: None,
                clear: Vec::new(), terminal_veto: Ok(()) },
            frames: vec![Frame { buffer: 0, next, end, draw_ordinal, edge: None, in_pass: false }],
            callers: [0; PATH], state: ContextWords { clip: Err(Refusal::Unseeded), viewport: [None; 6] },
            stack: Vec::new(), word_budget: MAX_WORDS, protected, pending: None, pair_index: 0, returns: 0,
            veto: Ok(()), failure: None,
        };
        builder.lifetime(0)?;
        builder.writes(None, prior)?;
        Ok(builder)
    }

    fn lifetime(&self, index: usize) -> Check<&Lifetime> {
        let lifetime = self.record.input.lifetimes.get(index).ok_or(Refusal::Identity)?;
        lifetime.producer_history?;
        if lifetime.first_use != self.record.input.accepted { return Err(Refusal::Resubmitted); }
        let c = lifetime.construction;
        if c.object == 0 || c.id == 0 || c.stamp_generation == 0 || c.route_generation == 0
            || c.producer == 0 || !(lifetime.bounds.start..=lifetime.bounds.end).contains(&lifetime.cursor)
            || lifetime.accepted.is_empty() || !encloses(&lifetime.bounds, &lifetime.accepted)
            || lifetime.accepted.end > lifetime.cursor || (lifetime.accepted.start | lifetime.accepted.end) & 3 != 0
            || lifetime.lifecycle.is_empty() || lifetime.lifecycle.len() > MAX_RANGES
        { return Err(Refusal::History); }
        if lifetime.lifecycle.last() == Some(&Lifecycle::Retire) { return Err(Refusal::Grown); }
        let words = self.record.input.protected.get(lifetime.storage).ok_or(Refusal::Snapshot)?;
        let executed = if index == 0 { &self.record.input.root_window } else { &lifetime.accepted };
        if !encloses(&words.range(), executed) { return Err(Refusal::Snapshot); }
        Ok(lifetime)
    }

    fn checked<T>(&mut self, f: impl FnOnce(&mut Self) -> Check<T>) -> Check<T> {
        if let Some(failure) = self.failure { return Err(failure.reason); }
        let from = self.pending.map_or(self.record.commands.len(), |at| at.ordinal);
        let result = f(self);
        if let Err(reason) = result {
            self.failure = Some(RefusedSuffix { from, reason, writes: Refusal::WritesUnknown });
        }
        result
    }

    pub(in crate::gpu) fn refused_suffix(&self) -> Option<RefusedSuffix> { self.failure }

    pub(in crate::gpu) fn reject(&mut self, reason: Refusal) -> Check<()> {
        self.checked(|_| Err(reason))
    }

    fn charge(&mut self, words: usize) -> Check<()> {
        self.word_budget = self.word_budget.checked_sub(words).ok_or(Refusal::Budget)?;
        Ok(())
    }

    /// Match the dispatcher's exact fetch, before any effect is executed. Feed
    /// all packets (including inert ones) or stop the record at the first gap.
    pub(in crate::gpu) fn fetch(&mut self, address: u64, fetched: &[u32], emit: Option<Emit<'_>>) -> Check<Occurrence> {
        self.checked(|this| this.fetch_inner(address, fetched, emit))
    }

    fn fetch_inner(&mut self, address: u64, fetched: &[u32], emit: Option<Emit<'_>>) -> Check<Occurrence> {
        if self.pending.is_some() { return Err(Refusal::Unclosed); }
        let ordinal = self.record.commands.len();
        if ordinal == MAX_PACKETS { return Err(Refusal::Budget); }
        self.charge(fetched.len())?;
        let frame = self.frames.last().unwrap();
        let end = address.checked_add(4 * fetched.len() as u64).ok_or(Refusal::Identity)?;
        if fetched.is_empty() || address != frame.next || end > frame.end { return Err(Refusal::Identity); }
        if self.frames.len() == 1 && address < self.record.input.setup_cursor && end > self.record.input.setup_cursor {
            return Err(Refusal::Identity);
        }
        let at = Occurrence { ordinal, buffer: frame.buffer, packet: address, callers: self.callers, depth: (self.frames.len() - 1) as u8 };
        let lifetime = &self.record.input.lifetimes[at.buffer];
        let protected = &self.record.input.protected[lifetime.storage];
        if protected.get(address, fetched.len()) != Some(fetched) { return Err(Refusal::StreamChanged); }
        let emit = emit.ok_or(Refusal::SharedWriter)?;
        if emit.construction != lifetime.construction || emit.invocation == 0 || emit.site == 0
            || emit.destination != address || emit.words != fetched
        { return Err(Refusal::SharedWriter); }
        let opcode = kind(fetched)?;
        if emit.producer != lifetime.construction.producer {
            let writes_clip = match opcode {
                Some(op::SET_CONTEXT_REG | op::SET_CONTEXT_REG_INDEX) => fetched.get(1).is_some_and(|&first|
                    first <= CLIP && (CLIP - first) as usize + 2 < fetched.len()),
                Some(op::CLEAR_STATE) => fetched == [pm4_hdr(op::CLEAR_STATE, 1, false), 0],
                Some(op::NOP) => matches!(fetched, [_, DS_MAGIC, pop::CONTEXT_STATE, 0..=3]),
                _ => false,
            };
            return Err(if writes_clip { Refusal::Secondary } else { Refusal::SharedWriter });
        }
        let in_pass = frame.in_pass || at.depth == 0 && address >= self.record.input.setup_cursor;
        self.frames.last_mut().unwrap().next = end;
        self.record.commands.push(Command { at, producer: emit.producer, invocation: emit.invocation, site: emit.site,
            in_pass, context: None, issued: None, words: fetched.len() });
        self.pending = Some(at);

        use op::*;
        match opcode {
            Some(SET_CONTEXT_REG | SET_CONTEXT_REG_INDEX) => {
                if fetched.len() < 3 { return Err(Refusal::Offset); }
                let first = fetched[1];
                if first >= 0x2000 || first as usize + fetched.len() - 2 > 0x2000 { return Err(Refusal::Offset); }
                for (i, &value) in fetched[2..].iter().enumerate() {
                    self.set(first + i as u32, Word { command: ordinal, address: address + 4 * (i as u64 + 2), value });
                }
            }
            Some(CLEAR_STATE) if fetched == [pm4_hdr(CLEAR_STATE, 1, false), 0] => self.context(at, 0)?,
            Some(NOP) if fetched.get(1) == Some(&DS_MAGIC) => match fetched.get(2).copied() {
                Some(pop::CONTEXT_STATE) if fetched.len() == 4 => self.context(at, fetched[3])?,
                Some(pop::PUSH_MARKER | pop::SET_MARKER | pop::POP_MARKER) => (),
                _ => return Err(Refusal::UnknownOpcode),
            },
            Some(LOAD_CONTEXT_REG_INDEX | LOAD_SH_REG_INDEX | LOAD_UCONFIG_REG | INDIRECT_BUFFER
                | DRAW_INDEX_2 | DRAW_INDEX_AUTO | DRAW_INDEX_OFFSET_2
                | DRAW_INDIRECT | DRAW_INDEX_INDIRECT | DRAW_INDEX_INDIRECT_MULTI | DRAW_INDIRECT_MULTI
                | DISPATCH_DIRECT | DISPATCH_INDIRECT | WRITE_DATA | COPY_DATA | DMA_DATA) => return Ok(at),
            Some(COND_EXEC | SET_PREDICATION | REWIND | WAIT_REG_MEM | WAIT_REG_MEM64) => return Err(Refusal::Branch),
            Some(CONTEXT_CONTROL) if fetched.len() == 3 && fetched[1..] == [0, 0] => (),
            Some(NOP | SET_BASE | INDEX_BUFFER_SIZE | INDEX_BASE | INDEX_TYPE | NUM_INSTANCES | SET_CONFIG_REG
                | SET_SH_REG | SET_SH_REG_INDEX | SET_UCONFIG_REG | SET_UCONFIG_REG_INDEX) | None => (),
            _ => return Err(Refusal::UnknownOpcode),
        }
        self.complete(at);
        Ok(at)
    }

    fn set(&mut self, register: u32, value: Word) {
        if register == CLIP { self.state.clip = Ok(value); }
        if let Some(slot) = register.checked_sub(VIEWPORT).and_then(|i| self.state.viewport.get_mut(i as usize)) {
            *slot = Some(value);
        }
    }

    fn context(&mut self, at: Occurrence, operation: u32) -> Check<()> {
        if matches!(operation, 1 | 3) {
            if self.stack.len() == PATH { return Err(Refusal::StackOverflow); }
            self.stack.push((at.ordinal, self.state));
        }
        if matches!(operation, 0 | 3) {
            self.state = ContextWords { clip: Err(Refusal::DefaultClip), viewport: [None; 6] };
        }
        let context = match operation {
            0 => Context::Clear,
            1 => Context::Push,
            2 => {
                let (push, state) = self.stack.pop().ok_or(Refusal::StackUnderflow)?;
                self.state = state;
                Context::Restore { push }
            }
            3 => Context::PushClear,
            _ => return Err(Refusal::UnknownOpcode),
        };
        self.record.commands[at.ordinal].context = Some(context);
        Ok(())
    }

    fn complete(&mut self, at: Occurrence) {
        if self.record.commands[at.ordinal].in_pass { self.record.first_pass.get_or_insert(at.ordinal); }
        self.pending = None;
    }

    fn pending(&self, at: Occurrence) -> Check<&[u32]> {
        if self.pending != Some(at) { return Err(Refusal::Identity); }
        self.record.command_words(at.ordinal).ok_or(Refusal::Snapshot)
    }

    /// Match the executed indirect target and length against a unique sealed
    /// child construction. Calls return to the next word. Chains do not.
    pub(in crate::gpu) fn child(&mut self, at: Occurrence, sealed: usize) -> Check<()> {
        self.checked(|this| {
            let words = this.pending(at)?;
            let [header, low, high, control] = words else { return Err(Refusal::Identity); };
            if *header != pm4_hdr(op::INDIRECT_BUFFER, 3, false) || *low & 3 != 0 || *control & !0x9f_ffff != 0
                || usize::from(at.depth) == PATH || sealed == 0
            { return Err(Refusal::Identity); }
            let target = u64::from(*low) | u64::from(*high) << 32;
            let dwords = *control & 0xf_ffff;
            let chain = *control & (1 << 20) != 0;
            let end = target.checked_add(u64::from(dwords) * 4).ok_or(Refusal::Identity)?;
            if this.lifetime(sealed)?.accepted != (target..end) { return Err(Refusal::Identity); }
            let parent = this.frames.last_mut().unwrap();
            if chain { parent.next = parent.end; }
            let edge = this.record.children.len();
            this.record.children.push(Child { call: at, target, dwords, chain, sealed, returned_before: None, return_order: None });
            this.callers[usize::from(at.depth)] = at.packet;
            this.frames.push(Frame { buffer: sealed, next: target, end, draw_ordinal: 0, edge: Some(edge),
                in_pass: this.record.commands[at.ordinal].in_pass });
            this.complete(at);
            Ok(())
        })
    }

    pub(in crate::gpu) fn child_end(&mut self) -> Check<()> {
        self.checked(|this| {
            let frame = this.frames.last().unwrap();
            let edge = frame.edge.ok_or(Refusal::Identity)?;
            if this.pending.is_some() || frame.next != frame.end { return Err(Refusal::Unclosed); }
            this.record.children[edge].returned_before = Some(this.record.commands.len());
            this.record.children[edge].return_order = Some(this.returns);
            this.returns += 1;
            this.frames.pop();
            this.callers[this.frames.len() - 1] = 0;
            Ok(())
        })
    }

    pub(in crate::gpu) fn pair_window(&mut self, at: Occurrence, window: PairWindow) -> Check<()> {
        self.checked(|this| {
            let header: [u32; 4] = this.pending(at)?.try_into().map_err(|_| Refusal::PairWindow)?;
            let is_pair = [op::LOAD_CONTEXT_REG_INDEX, op::LOAD_SH_REG_INDEX, op::LOAD_UCONFIG_REG]
                .into_iter().any(|opcode| header[0] == pm4_hdr(opcode, 3, false));
            if this.record.blocks.last().is_some_and(|b| b.command == at)
                || !is_pair || header[3] != window.committed_count
                || matches!(window.scope, PairScope::Shared)
            { return Err(Refusal::PairWindow); }
            let count = header[3] as usize;
            this.charge(2 * count)?;
            let table = u64::from(header[1]) | u64::from(header[2]) << 32;
            let end = table.checked_add(8 * count as u64).ok_or(Refusal::PairWindow)?;
            let protected = this.record.input.protected.get(window.storage).ok_or(Refusal::Snapshot)?;
            if window.storage == this.record.input.lifetimes[at.buffer].storage
                || !encloses(&window.data_bounds, &(table..end)) || protected.get(table, 2 * count).is_none()
            { return Err(Refusal::PairWindow); }
            let in_pass = window.scope == PairScope::Pass;
            let command = &mut this.record.commands[at.ordinal];
            if in_pass != command.in_pass && (!in_pass || !window.opened_before_setup || at.depth != 0) {
                return Err(Refusal::PairWindow);
            }
            command.in_pass = in_pass;
            this.record.blocks.push(Block { command: at, header, table, generation: protected.storage(), window, setters: Vec::new() });
            this.pair_index = 0;
            if count == 0 { this.complete(at); }
            Ok(())
        })
    }

    /// From the two u32 reads consumed by the load, including for non-clip pairs.
    pub(in crate::gpu) fn pair(&mut self, at: Occurrence, index: u32, fetched: [u32; 2], receipt: Option<SetterReceipt>) -> Check<()> {
        self.checked(|this| {
            this.pending(at)?;
            let block = this.record.blocks.last_mut().filter(|b| b.command == at).ok_or(Refusal::PairWindow)?;
            if index != this.pair_index || index >= block.header[3] { return Err(Refusal::PairWindow); }
            let address = block.table + 8 * u64::from(index);
            let data = &this.record.input.protected[block.window.storage];
            let opcode = (block.header[0] >> 8) & 0xff;
            let context = opcode == op::LOAD_CONTEXT_REG_INDEX;
            let limit = match opcode {
                op::LOAD_SH_REG_INDEX => 0x400,
                op::LOAD_UCONFIG_REG => 0x4000,
                _ => 0x2000,
            };
            if data.get(address, 2) != Some(&fetched) { return Err(Refusal::PairChanged); }
            if fetched[0] >= limit { return Err(Refusal::Offset); }
            if context && fetched[0] == CLIP {
                let receipt = receipt.ok_or(Refusal::PairReceipt)?;
                let construction = this.record.input.lifetimes[at.buffer].construction;
                if receipt.producer != construction.producer { return Err(Refusal::Secondary); }
                if receipt.at != at || receipt.construction != construction || receipt.encoder == 0 || receipt.invocation == 0
                    || receipt.encoder_cb != construction.object || receipt.site == 0
                    || receipt.table != block.generation || receipt.index != index
                    || receipt.pair_address != address || receipt.committed_pair != fetched
                    || receipt.count_address != at.packet + 12 || receipt.committed_count != index + 1
                    || receipt.encoder.checked_add(0xfc) != Some(receipt.cached_address)
                { return Err(Refusal::PairReceipt); }
                if receipt.cached_word != fetched[1] { return Err(Refusal::CachedWord); }
                block.setters.push(receipt);
            }
            let last = index + 1 == block.header[3];
            this.pair_index += 1;
            if context { this.set(fetched[0], Word { command: at.ordinal, address: address + 4, value: fetched[1] }); }
            if last { this.complete(at); }
            Ok(())
        })
    }

    /// Record other consumed words, such as indirect draw arguments, before
    /// completing their command. The same hold owns the bytes and their identity.
    pub(in crate::gpu) fn reference(&mut self, at: Occurrence, storage: usize, address: u64, fetched: &[u32]) -> Check<()> {
        self.checked(|this| {
            this.pending(at)?;
            if fetched.is_empty() { return Err(Refusal::Snapshot); }
            this.charge(fetched.len())?;
            let data = this.record.input.protected.get(storage).ok_or(Refusal::Snapshot)?;
            if data.get(address, fetched.len()) != Some(fetched) { return Err(Refusal::StreamChanged); }
            this.record.references.push(Reference { command: at, storage, address, dwords: fetched.len() });
            Ok(())
        })
    }

    /// Call after the setup's executed operations and before the first use.
    /// Check the live six-word fold against the title append or skip candidate.
    pub(in crate::gpu) fn bind_viewport(&mut self) -> Check<[Word; 6]> {
        self.checked(|this| {
            if this.pending.is_some() || this.frames.len() != 1 || this.record.viewport_at_bind.is_some()
                || this.frames[0].next < this.record.input.setup_cursor
            { return Err(Refusal::Viewport); }
            let (write, skipped) = match &this.record.capture.viewport {
                Some(ViewportBranch::Emitted(Some(write))) => (write, false),
                Some(ViewportBranch::Skipped { predecessor_candidate: Some(write) }) => (write, true),
                _ => return Err(Refusal::Viewport),
            };
            let words = this.viewport_source(write, skipped)?;
            this.record.viewport_at_bind = Some(words);
            Ok(words)
        })
    }

    fn viewport_source(&self, write: &ViewportWrite, skipped: bool) -> Check<[Word; 6]> {
        let id = self.record.capture.identity;
        let source = write.identity;
        if source.epoch != id.epoch || source.cb != id.cb || source.generation != id.generation
            || source.mapping != id.mapping || source.producer != id.producer
        { return Err(Refusal::Identity); }
        let viewport = self.viewport().ok_or(Refusal::Viewport)?;
        for (i, word) in viewport.iter().enumerate() {
            let event = &self.record.commands[word.command];
            let index = i as u32 + VIEWPORT;
            let pair = write.slice.pairs.iter().position(|p| *p == [index, word.value]).ok_or(Refusal::Viewport)?;
            if event.at.depth != 0 || event.at.packet != write.slice.block || event.in_pass == skipped
                || word.address != write.slice.position + 8 * pair as u64 + 4 || word.value != write.words[i]
            { return Err(Refusal::Viewport); }
        }
        Ok(viewport)
    }

    fn viewport(&self) -> Option<[Word; 6]> {
        let [Some(a), Some(b), Some(c), Some(d), Some(e), Some(f)] = self.state.viewport else { return None; };
        Some([a, b, c, d, e, f])
    }

    fn writes(&mut self, at: Option<Occurrence>, evidence: Check<Vec<Write>>) -> Check<()> {
        let writes = match evidence {
            Ok(writes) => writes,
            Err(reason) => { if self.veto.is_ok() { self.veto = Err(reason); } return Ok(()); }
        };
        if writes.len() > MAX_WRITES - self.record.writes.len() { return Err(Refusal::Budget); }
        let accepted = self.record.input.accepted;
        for write in &writes {
            let wrong_submission = if at.is_some() {
                write.queue != accepted.queue || write.submission != accepted.submission
            } else {
                write.queue == accepted.queue && write.submission > accepted.submission
            };
            if write.at != at || write.range.is_empty() || write.submission == 0 || wrong_submission {
                self.veto = self.veto.and(Err(Refusal::WritesUnknown));
            } else if (at.is_some() || write.complete_through < write.submission)
                && self.protected.range(..write.range.end).next_back().is_some_and(|(_, end)| *end > write.range.start)
            {
                self.veto = self.veto.and(Err(Refusal::MemoryWrite));
            }
        }
        self.record.writes.extend(writes);
        Ok(())
    }

    /// Draws and dispatches share the existing DrawKey ordinal. The same key
    /// is checked once here and looked up unchanged by workers and retries.
    /// Write evidence is from the pinned provider for this exact occurrence.
    pub(in crate::gpu) fn use_draw(
        &mut self, at: Occurrence, key: DrawKey, issued: u32, writes: Check<Vec<Write>>,
    ) -> Check<()> {
        self.checked(|this| {
            let opcode = kind(this.pending(at)?)?;
            let draw = matches!(opcode, Some(op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2
                | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI));
            if !draw && !matches!(opcode, Some(op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT)) { return Err(Refusal::Identity); }
            let argument_words = match opcode {
                Some(op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI) => 5,
                Some(op::DRAW_INDIRECT | op::DRAW_INDIRECT_MULTI) => 4,
                Some(op::DISPATCH_INDIRECT) => 3,
                _ => 0,
            };
            if issued != 0 && argument_words != 0 && !this.record.references.iter().rev()
                .take_while(|reference| reference.command == at).any(|reference| reference.dwords >= argument_words)
            { return Err(Refusal::Snapshot); }
            let accepted = this.record.input.accepted;
            let frame = this.frames.last_mut().unwrap();
            if key != (DrawKey { packet: at.packet, sequence: accepted.submission, entry: accepted.entry,
                ordinal: frame.draw_ordinal, depth: at.depth, callers: at.callers })
            { return Err(Refusal::Identity); }
            frame.draw_ordinal = frame.draw_ordinal.checked_add(1).ok_or(Refusal::Identity)?;
            this.record.commands[at.ordinal].issued = Some(issued);
            // Existing DrawKey differentiates packets, but has no subdraw
            // identity. Sharing it between issued records would double-credit.
            if issued > 1 { return Err(Refusal::Identity); }
            if draw && issued == 1 {
                if this.record.commands[at.ordinal].in_pass && this.record.viewport_at_bind.is_none() {
                    return Err(Refusal::Viewport);
                }
                let item = Draw { key, at, viewport: this.viewport(), clip: this.state.clip,
                    prior_writes: this.record.writes.len(), veto: this.veto };
                if this.record.draws.insert((key.callers, key.packet), item).is_some() {
                    return Err(Refusal::Identity);
                }
            }
            this.writes(Some(at), writes)?;
            this.complete(at);
            Ok(())
        })
    }

    pub(in crate::gpu) fn memory_effect(&mut self, at: Occurrence, writes: Check<Vec<Write>>) -> Check<()> {
        self.checked(|this| {
            if !matches!(kind(this.pending(at)?)?, Some(op::WRITE_DATA | op::COPY_DATA | op::DMA_DATA)) {
                return Err(Refusal::Identity);
            }
            this.writes(Some(at), writes)?;
            this.complete(at);
            Ok(())
        })
    }

    pub(in crate::gpu) fn finish(mut self) -> Result<Record, RefusedSuffix> {
        let check = self.checked(|this| {
            if this.frames.len() != 1 || this.frames[0].next != this.frames[0].end || this.pending.is_some()
                || this.record.first_pass.is_none() || this.record.viewport_at_bind.is_none()
            { return Err(Refusal::Unclosed); }
            let first = this.record.first_pass.unwrap();
            if this.record.commands[first..].iter().any(|command| !command.in_pass) { return Err(Refusal::PairWindow); }
            this.record.match_clear()?;
            this.record.terminal_veto = this.veto;
            Ok(())
        });
        match check {
            Ok(()) => Ok(self.record),
            Err(_) => Err(self.failure.unwrap()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_pass::direct::span::consumed::{AllWriters, ReadPin};
    use spot::{ClearCapture, Fill, Identity, PairSlice};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    const ROOT: u64 = 0x1000;
    const TABLE: u64 = 0x3000;
    const ENCODER: u64 = 0x5000;
    const CB: Construction = Construction { object: 23, id: 1, stamp_generation: 2, route_generation: 3, producer: 7 };
    const ACCEPTED: Accepted = Accepted { epoch: 11, queue: crate::gpu::GFX, submission: 6, entry: 1 };
    const STREAM: Storage = Storage { allocation: 1, generation: 9, mapping: 4, version: 7 };
    const DATA: Storage = Storage { allocation: 2, ..STREAM };
    const CLEAR: [u32; 5] = [pm4_hdr(op::DISPATCH_DIRECT, 4, false), 1, 1, 1, 0];
    const DRAW: [u32; 3] = [pm4_hdr(op::DRAW_INDEX_AUTO, 2, false), 3, 2];
    const CLIP_WORD: u32 = 1 << 26;

    fn initial_clip() -> [u32; 3] { [pm4_hdr(op::SET_CONTEXT_REG, 2, false), CLIP, CLIP_WORD] }

    fn viewport_pairs() -> [[u32; 2]; 6] {
        std::array::from_fn(|i| [VIEWPORT + i as u32, i as u32 + 20])
    }

    fn header(count: u32) -> [u32; 4] { [pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false), TABLE as u32, 0, count] }

    fn capture(block: u64, skipped: bool, fill: Option<u64>) -> Arc<SpotPassCapture> {
        let id = Identity { epoch: ACCEPTED.epoch, producer: CB.producer, encoder: ENCODER, cb: CB.object,
            mapping: STREAM.mapping, generation: Some(spot::Generation::Ordered(CB.route_generation)), bind_serial: 10 };
        let pairs = viewport_pairs();
        let slice = Arc::new(PairSlice { caller: 0x911f3c, source: 0x7000, block, data_cb: 0x6000,
            data_bounds: [TABLE, TABLE + 48, TABLE], arena: TABLE, table_at_append: TABLE, header_at_append: header(6),
            capacity: 6, remaining: 0, front_cursor: block + 16, first_pair: 0, position: TABLE,
            pairs: Box::new(pairs) });
        let viewport = Arc::new(ViewportWrite { identity: id, words: pairs.map(|p| p[1]), slice });
        let fills = fill.into_iter().map(|position| Fill { call: 89, groups: [1; 3], modifier: 0,
            returned_position: Some(position), result: FillResult::Emitted { position, words: CLEAR } }).collect();
        Arc::new(SpotPassCapture {
            identity: id, set: Some([0; 80]), bind: Default::default(), stencil_address: None, targets: None,
            depth: None, colours: Default::default(),
            viewport: Some(if skipped { ViewportBranch::Skipped { predecessor_candidate: Some(viewport) } }
                else { ViewportBranch::Emitted(Some(viewport)) }),
            clear: ClearCapture { fills, outcome: Some(if fill.is_some() { ClearOutcome::Fills } else { ClearOutcome::NoOp }),
                ..Default::default() },
            calls: Vec::new(), optional_drawer_taken: Some(false), raster: None, fade_return: Some(0xa130c1), refusals: Vec::new(), view: 0,
        })
    }

    fn lifetime(construction: Construction, range: Range<u64>, storage: usize) -> Lifetime {
        Lifetime { construction, cursor: range.end, accepted: range.clone(), bounds: range,
            first_use: ACCEPTED, lifecycle: Box::new([Lifecycle::Construct]), producer_history: Ok(()), storage }
    }

    fn input(words: Vec<u32>, pairs: &[[u32; 2]], setup_cursor: u64) -> Input {
        let range = ROOT..ROOT + 4 * words.len() as u64;
        let mut protected = vec![Words::immutable(STREAM, ROOT, words.into()).unwrap()];
        if !pairs.is_empty() {
            protected.push(Words::immutable(DATA, TABLE, pairs.as_flattened().into()).unwrap());
        }
        Input { accepted: ACCEPTED, lifetimes: vec![lifetime(CB, range.clone(), 0)], protected,
            prior_writes: Ok(Vec::new()), handover: None, root_window: range, root_draw_ordinal: 0, setup_cursor }
    }

    fn fetch_in(b: &mut Builder, construction: Construction, address: u64, words: &[u32]) -> Occurrence {
        b.fetch(address, words, Some(Emit { producer: construction.producer, invocation: address,
            site: 0x100, construction, destination: address, words })).unwrap()
    }

    fn fetch(b: &mut Builder, address: u64, words: &[u32]) -> Occurrence { fetch_in(b, CB, address, words) }

    fn key(at: Occurrence, ordinal: u32) -> DrawKey {
        DrawKey { packet: at.packet, sequence: ACCEPTED.submission, entry: ACCEPTED.entry,
            ordinal, depth: at.depth, callers: at.callers }
    }

    fn window(count: u32, scope: PairScope, opened_before_setup: bool) -> PairWindow {
        PairWindow { data_bounds: TABLE..TABLE + u64::from(count) * 8, opened_before_setup, scope,
            storage: 1, committed_count: count }
    }

    fn read_pairs(b: &mut Builder, address: u64, pairs: &[[u32; 2]], scope: PairScope, early: bool) {
        let count = pairs.len() as u32;
        let at = fetch(b, address, &header(count));
        b.pair_window(at, window(count, scope, early)).unwrap();
        for (i, &pair) in pairs.iter().enumerate() {
            let index = i as u32;
            let receipt = (pair[0] == CLIP).then_some(SetterReceipt { at, producer: CB.producer, construction: CB,
                encoder: ENCODER, encoder_cb: CB.object, invocation: 8, site: 19, table: DATA, index, pair_address: TABLE + 8 * i as u64,
                committed_pair: pair, count_address: address + 12, committed_count: index + 1,
                cached_address: ENCODER + 0xfc, cached_word: pair[1] });
            b.pair(at, index, pair, receipt).unwrap();
        }
    }

    #[test]
    fn recorded_spot_pass_orders_clear_context_and_draw() {
        let pairs = viewport_pairs();
        let push = [pm4_hdr(op::NOP, 3, false), DS_MAGIC, pop::CONTEXT_STATE, 1];
        let restore = [pm4_hdr(op::NOP, 3, false), DS_MAGIC, pop::CONTEXT_STATE, 2];
        let reset = [pm4_hdr(op::CLEAR_STATE, 1, false), 0];
        let words = [&header(6)[..], &initial_clip(), &CLEAR, &push, &reset, &restore, &DRAW].concat();
        let mut b = Builder::new(capture(ROOT, false, Some(ROOT + 28)), input(words, &pairs, ROOT)).unwrap();
        read_pairs(&mut b, ROOT, &pairs, PairScope::Pass, false);
        b.bind_viewport().unwrap();
        fetch(&mut b, ROOT + 16, &initial_clip());
        let clear = fetch(&mut b, ROOT + 28, &CLEAR);
        b.use_draw(clear, key(clear, 0), 1, Ok(Vec::new())).unwrap();
        let push_at = fetch(&mut b, ROOT + 48, &push);
        fetch(&mut b, ROOT + 64, &reset);
        let restore_at = fetch(&mut b, ROOT + 72, &restore);
        let draw = fetch(&mut b, ROOT + 88, &DRAW);
        let k = key(draw, 1);
        b.use_draw(draw, k, 1, Ok(Vec::new())).unwrap();
        let record = b.finish().unwrap();
        assert_eq!(record.clear(), &[clear]);
        assert_eq!(record.commands()[restore_at.ordinal].context, Some(Context::Restore { push: push_at.ordinal }));
        assert_eq!(record.command_words(draw.ordinal), Some(DRAW.as_slice()));
        assert_eq!(record.clip(ACCEPTED, CB, &k), Ok(1));
        assert_eq!(record.clip(ACCEPTED, CB, &DrawKey { ordinal: 0, ..k }), Err(Refusal::Identity));
        assert_eq!(record.clip(Accepted { epoch: 12, ..ACCEPTED }, CB, &k), Err(Refusal::Identity));
    }

    #[test]
    fn cache_skip_needs_the_executed_predecessor() {
        let pairs = viewport_pairs();
        let words = [&header(6)[..], &initial_clip(), &DRAW].concat();
        let mut b = Builder::new(capture(ROOT, true, None), input(words.clone(), &pairs, ROOT + 16)).unwrap();
        read_pairs(&mut b, ROOT, &pairs, PairScope::Prefix, true);
        let viewport = b.bind_viewport().unwrap();
        assert_eq!(viewport.map(|word| (word.command, word.value)), pairs.map(|p| (0, p[1])));
        fetch(&mut b, ROOT + 16, &initial_clip());
        let draw = fetch(&mut b, ROOT + 28, &DRAW);
        b.use_draw(draw, key(draw, 0), 1, Ok(Vec::new())).unwrap();
        assert_eq!(b.finish().unwrap().first_pass(), Some(1));

        let mut b = Builder::new(capture(ROOT, true, None), input(words, &pairs, ROOT + 16)).unwrap();
        assert_eq!(b.bind_viewport(), Err(Refusal::Viewport));
    }

    #[test]
    fn early_header_uses_final_count_and_same_setter_receipt() {
        let pairs = [viewport_pairs().as_slice(), &[[CLIP, CLIP_WORD]]].concat();
        let words = [&header(7)[..], &DRAW].concat();
        let mut b = Builder::new(capture(ROOT, false, None), input(words.clone(), &pairs, ROOT + 16)).unwrap();
        read_pairs(&mut b, ROOT, &pairs, PairScope::Pass, true);
        b.bind_viewport().unwrap();
        let draw = fetch(&mut b, ROOT + 16, &DRAW);
        b.use_draw(draw, key(draw, 0), 1, Ok(Vec::new())).unwrap();
        let record = b.finish().unwrap();
        assert_eq!(record.first_pass(), Some(0));
        assert_eq!(record.pairs(0), Some(pairs.as_slice()));
        assert_eq!(record.blocks()[0].setters[0].cached_word, CLIP_WORD);
        assert_eq!(record.clip(ACCEPTED, CB, &key(draw, 0)), Ok(1));

        let mut b = Builder::new(capture(ROOT, false, None), input(words, &pairs, ROOT + 16)).unwrap();
        let at = fetch(&mut b, ROOT, &header(7));
        assert_eq!(b.pair_window(at, window(7, PairScope::Shared, true)), Err(Refusal::PairWindow));
    }

    struct Clock(AtomicU64);
    struct Pin;
    impl ReadPin for Pin {}
    impl AllWriters for Clock {
        fn try_pin(&self, storage: Storage, _: Range<u64>) -> Result<Box<dyn ReadPin>, PinFailure> {
            let version = self.0.load(Relaxed);
            if version == u64::MAX { return Err(PinFailure::Unproven); }
            if storage != (Storage { version, ..STREAM }) { return Err(PinFailure::Changed); }
            Ok(Box::new(Pin))
        }
    }

    #[test]
    fn change_and_restore_cannot_pin_old_words() {
        let clock = Clock(AtomicU64::new(STREAM.version));
        let mut words = DRAW;
        assert!(Words::versioned(STREAM, ROOT, words.len(), &clock, || Some(words.into())).is_ok());
        words[1] += 1;
        clock.0.fetch_add(1, Relaxed);
        words[1] -= 1;
        clock.0.fetch_add(1, Relaxed);
        assert_eq!(words, DRAW);
        let changed = Words::versioned(STREAM, ROOT, words.len(), &clock, || panic!("read changed words"));
        assert!(matches!(changed, Err(PinFailure::Changed)));
        clock.0.store(u64::MAX, Relaxed);
        let lost = Words::versioned(Storage { version: u64::MAX, ..STREAM }, ROOT, words.len(), &clock, || panic!("read lost words"));
        assert!(matches!(lost, Err(PinFailure::Unproven)));
    }

    #[test]
    fn exhaustion_refuses_the_suffix_and_dependent_writes() {
        let words = [&header(9000)[..], &DRAW].concat();
        let mut b = Builder::new(capture(ROOT, false, None), input(words, &viewport_pairs(), ROOT)).unwrap();
        let block = fetch(&mut b, ROOT, &header(9000));
        assert_eq!(b.pair_window(block, window(9000, PairScope::Pass, false)), Err(Refusal::Budget));
        let refused = RefusedSuffix { from: 0, reason: Refusal::Budget, writes: Refusal::WritesUnknown };
        assert_eq!(b.refused_suffix(), Some(refused));
        assert_eq!(b.fetch(ROOT + 16, &DRAW, None), Err(Refusal::Budget));
        assert!(matches!(b.finish(), Err(reason) if reason == refused));
    }

    #[test]
    fn off_does_not_read_capture_or_construct_input() {
        assert!(matches!(start(false, || panic!("read capture"), || panic!("build input")), Ok(None)));
    }

    #[test]
    fn chain_returns_to_root_only_after_both_child_edges_close() {
        let call = [pm4_hdr(op::INDIRECT_BUFFER, 3, false), 0x2000, 0, 4];
        let chain = [call[0], 0x2400, 0, 3 | 1 << 20];
        let pairs = viewport_pairs();
        let root = [&header(6)[..], &initial_clip(), &call, &DRAW].concat();
        let mut input = input(root, &pairs, ROOT);
        let children = [
            (0x2000, chain.as_slice(), Construction { object: 24, id: 2, ..CB }),
            (0x2400, DRAW.as_slice(), Construction { object: 25, id: 3, ..CB }),
        ];
        for (i, &(start, words, construction)) in children.iter().enumerate() {
            let storage = input.protected.len();
            let backing = Storage { allocation: 3 + i as u64, ..STREAM };
            let protected = Words::immutable(backing, start, words.into()).unwrap();
            input.lifetimes.push(lifetime(construction, protected.range(), storage));
            input.protected.push(protected);
        }
        let mut b = Builder::new(capture(ROOT, false, None), input).unwrap();
        read_pairs(&mut b, ROOT, &pairs, PairScope::Pass, false);
        b.bind_viewport().unwrap();
        fetch(&mut b, ROOT + 16, &initial_clip());
        let outer = fetch(&mut b, ROOT + 28, &call);
        b.child(outer, 1).unwrap();
        let inner = fetch_in(&mut b, children[0].2, 0x2000, &chain);
        b.child(inner, 2).unwrap();
        let child_draw = fetch_in(&mut b, children[1].2, 0x2400, &DRAW);
        b.use_draw(child_draw, key(child_draw, 0), 1, Ok(Vec::new())).unwrap();
        b.child_end().unwrap();
        b.child_end().unwrap();
        let draw = fetch(&mut b, ROOT + 44, &DRAW);
        b.use_draw(draw, key(draw, 0), 1, Ok(Vec::new())).unwrap();
        let record = b.finish().unwrap();
        assert_eq!(record.children()[0].return_order, Some(1));
        assert_eq!(record.children()[1].return_order, Some(0));
        assert_eq!(record.children()[1].returned_before, Some(draw.ordinal));
        assert_eq!(record.clip(ACCEPTED, children[1].2, &key(child_draw, 0)), Ok(1));
        assert_eq!(record.clip(ACCEPTED, CB, &key(child_draw, 0)), Err(Refusal::Identity));
    }
}

impl Record {
    pub(in crate::gpu) fn accepted(&self) -> Accepted { self.input.accepted }
    pub(in crate::gpu) fn lifetimes(&self) -> &[Lifetime] { &self.input.lifetimes }
    pub(in crate::gpu) fn protected(&self) -> &[Words] { &self.input.protected }
    pub(in crate::gpu) fn commands(&self) -> &[Command] { &self.commands }
    pub(in crate::gpu) fn children(&self) -> &[Child] { &self.children }
    pub(in crate::gpu) fn blocks(&self) -> &[Block] { &self.blocks }
    pub(in crate::gpu) fn references(&self) -> &[Reference] { &self.references }
    pub(in crate::gpu) fn writes(&self) -> &[Write] { &self.writes }
    pub(in crate::gpu) fn first_pass(&self) -> Option<usize> { self.first_pass }
    pub(in crate::gpu) fn viewport_at_bind(&self) -> Option<[Word; 6]> { self.viewport_at_bind }
    pub(in crate::gpu) fn clear(&self) -> &[Occurrence] { &self.clear }
    pub(in crate::gpu) fn terminal_veto(&self) -> Check<()> { self.terminal_veto }
    pub(in crate::gpu::native_pass) fn capture(&self) -> &SpotPassCapture { &self.capture }

    pub(in crate::gpu) fn command_words(&self, ordinal: usize) -> Option<&[u32]> {
        let command = self.commands.get(ordinal)?;
        let buffer = &self.input.lifetimes[command.at.buffer];
        self.input.protected[buffer.storage].get(command.at.packet, command.words)
    }

    pub(in crate::gpu) fn pairs(&self, block: usize) -> Option<&[[u32; 2]]> {
        let block = self.blocks.get(block)?;
        let words = self.input.protected.get(block.window.storage)?.get(block.table, 2 * block.header[3] as usize)?;
        let (pairs, remainder) = words.as_chunks();
        remainder.is_empty().then_some(pairs)
    }

    pub(in crate::gpu) fn draw(&self, accepted: Accepted, generation: Construction, key: &DrawKey) -> Check<&Draw> {
        let draw = self.draws.get(&(key.callers, key.packet)).ok_or(Refusal::Identity)?;
        if accepted != self.input.accepted || *key != draw.key
            || self.input.lifetimes[draw.at.buffer].construction != generation
        { return Err(Refusal::Identity); }
        Ok(draw)
    }

    pub(in crate::gpu) fn clip(&self, accepted: Accepted, generation: Construction, key: &DrawKey) -> Check<u8> {
        let draw = self.draw(accepted, generation, key)?;
        let word = draw.clip?.value;
        if word & (1 << 22) != 0 { return Err(Refusal::Bit22); }
        draw.veto?;
        Ok(((word >> 26) & 3) as u8)
    }

    fn match_clear(&mut self) -> Check<()> {
        let capture = &self.capture.clear;
        match capture.outcome {
            Some(ClearOutcome::NoOp) if capture.fills.iter().all(|f| f.result == FillResult::Suppressed) => return Ok(()),
            Some(ClearOutcome::Fills) => (),
            _ => return Err(Refusal::Clear),
        }
        let first_draw = self.draws.values().filter(|d| self.commands[d.at.ordinal].in_pass)
            .map(|d| d.at.ordinal).min();
        let mut root = self.commands.iter().filter(|c| c.in_pass && c.at.depth == 0).peekable();
        for fill in &capture.fills {
            let (position, words) = match &fill.result {
                FillResult::Emitted { position, words } => (*position, words),
                FillResult::Suppressed => continue,
                _ => return Err(Refusal::Clear),
            };
            while root.peek().is_some_and(|c| c.at.packet < position) { root.next(); }
            let next = root.next().ok_or(Refusal::Clear)?;
            if next.at.packet != position || next.issued != Some(1) || self.command_words(next.at.ordinal) != Some(words)
                || first_draw.is_some_and(|draw| draw < next.at.ordinal)
            { return Err(Refusal::Clear); }
            self.clear.push(next.at);
        }
        if self.clear.is_empty() { return Err(Refusal::Clear); }
        Ok(())
    }
}
