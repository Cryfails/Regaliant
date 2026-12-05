//! The whole Spot pass's bind inputs (DRAFT-C2W-LIVEFACTS section 2 and F1, F4, H4): the dp record over a copy of the
//! pass's command words, finished at the bind, with every pair table copied into the pass arena at the same time.
//!
//! `prewalk` feeds `depth_pass::Builder` the packets of `[start, close)` from words read once at the bind, and the
//! pair tables from copies read at the same moment (the command words once, each table once), so the record and the
//! CP's walk (registers set from the copies) read the same words; the replay reads live memory. Everything the record needs that no code produces yet comes through `Producers`:
//! the accepted-entry lifetimes (7B's title primary and store attribution), the emission and setter receipts, the pair
//! windows (from the capture's own reads), a draw's writes (its target's planes) and the prior writes. The live producers (`whole_feed::Live`) call 7B's `title_life`, `emit_receipt` and
//! `setter_receipt` and give a refusal of theirs under its own name (`Why`); `Unwired` refuses by the specific name of
//! what is missing. Neither invents a value: `clip_stamp_unmapped_entry` (no lifetime with a proven producer history),
//! `clip_stamp_shared_writer` (no emission receipt), `clip_stamp_block_window` (no pair window) and
//! `clip_stamp_writes_unknown` (no write facts; the prior-writes builder is blocked on the owner, D154).
//! native: guest words are read once into immutable copies; nothing here reads the old core's registers.
#![allow(clippy::type_complexity)]
#![allow(dead_code)] // The live producers land with 7B's title hooks; the CP calls `bind_inputs` today.

use std::{ops::Range, sync::Arc};

use crate::gpu::native_pass::{
    clip::stamp::{reach::DrawKey, sw::{OwnedEmit, SetterFacts}},
    direct::span::consumed::{Storage, Words},
    packet::{depth_pass as dp, spot::{SealWindow, SpotPassCapture}},
};
use crate::hle::libs::agc_cmd::op;

/// The most dwords one pass copy may hold (the dp record's own bound is 16K words in all).
pub(in crate::gpu) const MAX_COPY_WORDS: usize = 16 * 1024;

/// A refusal of the bind's inputs: the record's own, or a stamp refusal of 7B's title side. A stamp refusal has no
/// `dp::Refusal` of its own in most cases, and it keeps its own name (never mapped to a nearby one).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu) enum Why {
    Dp(dp::Refusal),
    Named(&'static str),
}

impl Why {
    pub(in crate::gpu) fn name(self) -> &'static str {
        match self { Self::Dp(refusal) => refusal.name(), Self::Named(name) => name }
    }
}

impl From<dp::Refusal> for Why {
    fn from(refusal: dp::Refusal) -> Self { Self::Dp(refusal) }
}

pub(in crate::gpu) type Check<T> = Result<T, Why>;
/// The record's own result type (the write facts are handed to the builder as they are).
pub(in crate::gpu) type DpCheck<T> = Result<T, dp::Refusal>;

/// What the CP needs to own a pass: the finished dp record, the copy of the command words it was built from, and the
/// accepted-entry identity (`dp::Accepted`, the root buffer's `dp::Construction`).
pub(in crate::gpu) struct BindInputs {
    pub record: Arc<dp::Record>,
    /// 7B's bind-time credit over the record, when the producers give one (`Producers::bind_credit`). It is held to the
    /// pass's close: committed after `commit_pass`, withdrawn on any refusal.
    pub credit: Option<Box<dyn super::whole_feed::Credit>>,
    /// The root window's words as read at the bind (immutable; the record's own root words equal them).
    pub copy: Arc<Words>,
    pub accepted: dp::Accepted,
    pub construction: dp::Construction,
}

/// The lifetimes the record is built over: the root buffer first, then each indirect child in the order the walk
/// meets it. `storage` of each `Lifetime` is set by `prewalk` (an index into the record's protected words).
pub(in crate::gpu) struct Lives {
    pub accepted: dp::Accepted,
    pub root_draw_ordinal: u32,
    pub handover: Option<crate::gpu::native_pass::handover::Construction>,
    /// Each lifetime with the identity of the retained construction its words belong to.
    pub items: Vec<(dp::Lifetime, Storage)>,
}

/// A pair window as the producers prove it (the live one, from the capture's own game reads: `whole_feed::window_of`). The
/// storage is the copy's, set by `prewalk`.
pub(in crate::gpu) struct WindowFacts {
    pub data_bounds: Range<u64>,
    pub opened_before_setup: bool,
    pub scope: dp::PairScope,
}

/// What a draw's write list is judged against (CHECK-C2W-DRAWWRITES): the accepted entry the writes belong to, the
/// capture's own game reads, whether the draw is a dispatch, whether the builder holds it in the pass, and the context
/// words as the builder holds them at this draw (the state `Builder::use_draw` copies into the draw).
pub(in crate::gpu) struct DrawSite<'a> {
    pub accepted: dp::Accepted,
    pub capture: &'a SpotPassCapture,
    /// A DISPATCH_DIRECT: its writes are not the target's.
    pub dispatch: bool,
    /// The builder's own pending command lies in the pass (`Builder::in_pass_at`).
    pub in_pass: bool,
    /// The value of a context register now (`Builder::card_now`, `Builder::target_now`), None when nobody set it.
    pub word: &'a dyn Fn(u16) -> Option<u32>,
}

/// What a pair window is judged against: the capture's own game reads of the pass's setup, the cursor the setup began
/// at, the load packet's four words and the table's words as copied at the bind.
pub(in crate::gpu) struct WindowSite<'a> {
    pub capture: &'a SpotPassCapture,
    /// The checked cursor before the setup bind (`SealWindow::bind`).
    pub setup_cursor: u64,
    /// The load packet's words: header, table low, table high, count.
    pub packet: &'a [u32],
    /// The table's `2 * count` dwords as copied at the bind (empty for a load with no pairs).
    pub words: &'a [u32],
}

/// The sources of everything the record needs that is not a guest word read at the bind.
pub(in crate::gpu) trait Producers {
    /// The accepted entry's lifetimes for the pass `win` (the capture is the seal's). A history that is not proven is
    /// `Lifetime::producer_history = Err(_)` and the record refuses it.
    fn lifetimes(&self, win: &SealWindow, capture: &SpotPassCapture) -> Check<Lives>;
    /// The emission receipt of the packet at `address` (its bytes are `words`) of the buffer `construction` in the epoch
    /// `epoch`, or the refusal 7B's `emit_receipt` gave, by its own name.
    fn emit(&self, epoch: u64, construction: dp::Construction, address: u64, words: &[u32]) -> Check<OwnedEmit>;
    /// The pair window of the pair-load packet `at` over `[table, table + 8 * count)`, or none (the walk refuses it as
    /// `clip_stamp_block_window`).
    fn pair_window(&self, at: dp::Occurrence, table: u64, count: u32, site: &WindowSite<'_>) -> Option<WindowFacts>;
    /// The facts of the one hook the title completed for pair `index` of the load packet `block` (buffer `construction`),
    /// or the refusal 7B's `setter_receipt` gave, by its own name. The walk adds the occurrence, and the table storage
    /// only by the H4 rule.
    fn setter(&self, epoch: u64, construction: dp::Construction, block: u64, index: u32) -> Check<SetterFacts>;
    /// Writes before the window (other submissions). The prior-writes builder is blocked: refuses by name.
    fn prior_writes(&self) -> DpCheck<Vec<dp::Write>>;
    /// The writes of the draw or dispatch packet `at` (its key is `key`). A `Why::Dp` refusal is the draw's veto, as the
    /// record's own; a named one aborts the walk at the draw, by its own name.
    fn draw_writes(&self, key: &DrawKey, at: dp::Occurrence, site: &DrawSite<'_>) -> Check<Vec<dp::Write>>;
    /// The writes of the memory packet (write data, copy data, DMA) `at`.
    fn memory_writes(&self, at: dp::Occurrence) -> DpCheck<Vec<dp::Write>>;
    /// 7B's bind-time credit over the finished record, or none when the producers give none. A refusal refuses the
    /// pass by its own name.
    fn bind_credit(&self, record: &Arc<dp::Record>) -> Check<Option<Box<dyn super::whole_feed::Credit>>> {
        let _ = record;
        Ok(None)
    }
}

/// The live producers on this branch: nothing is wired, so each refuses by the name of what is missing.
pub(in crate::gpu) struct Unwired;

impl Producers for Unwired {
    fn lifetimes(&self, _: &SealWindow, _: &SpotPassCapture) -> Check<Lives> { Err(dp::Refusal::History.into()) }
    fn emit(&self, _: u64, _: dp::Construction, _: u64, _: &[u32]) -> Check<OwnedEmit> { Err(dp::Refusal::SharedWriter.into()) }
    fn pair_window(&self, _: dp::Occurrence, _: u64, _: u32, _: &WindowSite<'_>) -> Option<WindowFacts> { None }
    fn setter(&self, _: u64, _: dp::Construction, _: u64, _: u32) -> Check<SetterFacts> { Err(dp::Refusal::PairReceipt.into()) }
    fn prior_writes(&self) -> DpCheck<Vec<dp::Write>> { Err(dp::Refusal::WritesUnknown) }
    fn draw_writes(&self, _: &DrawKey, _: dp::Occurrence, _: &DrawSite<'_>) -> Check<Vec<dp::Write>> { Err(dp::Refusal::WritesUnknown.into()) }
    fn memory_writes(&self, _: dp::Occurrence) -> DpCheck<Vec<dp::Write>> { Err(dp::Refusal::WritesUnknown) }
}

/// The root window `[start, close)` the record covers: the seal's bind, or earlier when the capture's pair blocks
/// (the viewport's predecessor, the depth and colour tables) lie before it (the governing prefix).
pub(in crate::gpu) fn root_start(win: &SealWindow, capture: &SpotPassCapture) -> u64 {
    use crate::gpu::native_pass::packet::spot::ViewportBranch;
    let mut start = win.bind;
    let mut take = |block: u64| if block != 0 && block < start && block >= win.cb { start = block };
    match &capture.viewport {
        Some(ViewportBranch::Emitted(Some(write))) => take(write.slice.block),
        Some(ViewportBranch::Skipped { predecessor_candidate: Some(write) }) => take(write.slice.block),
        _ => {}
    }
    start
}

fn read_words(read: &dyn Fn(u64) -> Option<u32>, from: u64, to: u64) -> Option<Arc<[u32]>> {
    if from >= to || (to - from) & 3 != 0 || from & 3 != 0 { return None; }
    let count = ((to - from) / 4) as usize;
    if count > MAX_COPY_WORDS { return None; }
    let mut words = Vec::with_capacity(count);
    for i in 0..count as u64 { words.push(read(from + 4 * i)?); }
    Some(words.into())
}

/// Per-walk state.
struct Walk<'a> {
    builder: dp::Builder,
    producers: &'a dyn Producers,
    /// The live reader: the pair tables only (the command words come from the copies in `bufs`).
    read: &'a dyn Fn(u64) -> Option<u32>,
    /// The copies of the buffers' words, by buffer index: (first address, words).
    bufs: Vec<(u64, Arc<[u32]>)>,
    accepted: dp::Accepted,
    capture: &'a SpotPassCapture,
    constructions: Vec<dp::Construction>,
    /// Child lifetimes by accepted range: index into `constructions`.
    children: Vec<Range<u64>>,
    setup_cursor: u64,
    viewport_bound: bool,
    map_gen: u64,
    arena: u64,
    copied: usize,
}

/// Builds the record over `win`. `read` reads one guest dword (None: unreadable); every word is read once, here.
/// `accepted` is what the CP itself holds for its place (queue, submission, entry): the producers' accepted entry must
/// equal it. `map_gen` is the mapping generation now (`mem::MAP_GEN`): a pair copy takes a hook's table identity only
/// when the capture's mapping, the hook's and this one agree (H4).
pub(in crate::gpu) fn prewalk(
    win: &SealWindow, capture: Arc<SpotPassCapture>, producers: &dyn Producers, accepted: dp::Accepted,
    read: &dyn Fn(u64) -> Option<u32>, map_gen: u64,
) -> Result<BindInputs, &'static str> {
    prewalk_with(win, capture, producers, accepted, read, map_gen).map_err(Why::name)
}

fn prewalk_with(
    win: &SealWindow, capture: Arc<SpotPassCapture>, producers: &dyn Producers, accepted: dp::Accepted,
    read: &dyn Fn(u64) -> Option<u32>, map_gen: u64,
) -> Check<BindInputs> {
    if capture.identity.bind_serial != win.bind_serial || capture.identity.producer != win.producer
        || capture.identity.epoch != win.epoch
    { return Err(dp::Refusal::Identity.into()); }
    let lives = producers.lifetimes(win, &capture)?;
    if lives.accepted != accepted { return Err(dp::Refusal::Identity.into()); }
    let start = root_start(win, &capture);
    let mut protected = Vec::with_capacity(lives.items.len());
    let mut lifetimes = Vec::with_capacity(lives.items.len());
    let mut constructions = Vec::new();
    let mut children = Vec::new();
    let mut copy = None;
    let mut bufs = Vec::with_capacity(lives.items.len());
    for (i, (mut life, storage)) in lives.items.into_iter().enumerate() {
        let (from, to) = if i == 0 { (start, win.close) } else { (life.accepted.start, life.accepted.end) };
        let words = read_words(read, from, to).ok_or(dp::Refusal::Snapshot)?;
        if i == 0 {
            copy = Some(Arc::new(Words::immutable(storage, from, Arc::clone(&words)).ok_or(dp::Refusal::Snapshot)?));
        } else {
            children.push(life.accepted.clone());
        }
        bufs.push((from, Arc::clone(&words)));
        protected.push(Words::immutable(storage, from, words).ok_or(dp::Refusal::Snapshot)?);
        life.storage = i;
        constructions.push(life.construction);
        lifetimes.push(life);
    }
    let construction = *constructions.first().ok_or(dp::Refusal::History)?;
    let input = dp::Input {
        accepted, lifetimes, protected, prior_writes: producers.prior_writes(), handover: lives.handover,
        root_window: start..win.close, root_draw_ordinal: lives.root_draw_ordinal, setup_cursor: win.bind,
    };
    let builder = dp::builder(Arc::clone(&capture), input).map_err(|suffix| suffix.reason)?;
    let mut walk = Walk { builder, producers, read, bufs, accepted, capture: &capture, constructions, children,
        setup_cursor: win.bind, viewport_bound: false, map_gen, arena: 0, copied: 0 };
    let mut ordinal = lives.root_draw_ordinal;
    walk.range(0, start, win.close, &mut ordinal, 0)?;
    walk.bind_viewport()?;
    let record = Arc::new(walk.builder.finish().map_err(|suffix| suffix.reason)?);
    // Every check that can still refuse comes before the credit exists: a credit dropped by a `?` would settle the registry's
    // entry with no withdrawal and no retire (`bind` withdraws and retires only a credit it holds).
    let copy = copy.ok_or(dp::Refusal::Snapshot)?;
    let credit = producers.bind_credit(&record)?;
    Ok(BindInputs { record, credit, copy, accepted, construction })
}

impl Walk<'_> {
    /// One viewport bind before the first use of the pass (a draw or a dispatch inside it), once.
    fn bind_viewport(&mut self) -> Check<()> {
        if !self.viewport_bound {
            self.builder.bind_viewport()?;
            self.viewport_bound = true;
        }
        Ok(())
    }

    /// One packet's words at `at`, bounded by `to`: the header gives its length (a filler is one word).
    fn packet(&self, buffer: usize, at: u64, to: u64) -> Check<Vec<u32>> {
        let (base, copy) = self.bufs.get(buffer).ok_or(dp::Refusal::Snapshot)?;
        let word = |address: u64| -> Option<u32> {
            let offset = address.checked_sub(*base)?;
            if offset & 3 != 0 { return None; }
            copy.get((offset / 4) as usize).copied()
        };
        let header = word(at).ok_or(dp::Refusal::Snapshot)?;
        let len = if header == 0x8000_0000 { 1 } else if header >> 30 == 3 { ((header >> 16) & 0x3fff) as u64 + 2 } else {
            return Err(dp::Refusal::UnknownOpcode.into());
        };
        if at + 4 * len > to { return Err(dp::Refusal::Identity.into()); }
        (0..len).map(|i| word(at + 4 * i).ok_or(Why::Dp(dp::Refusal::Snapshot))).collect()
    }

    /// Walks `[from, to)` of buffer `buffer`: root (`depth` 0) or an indirect child. `ordinal` is the frame's next
    /// draw ordinal.
    fn range(&mut self, buffer: usize, from: u64, to: u64, ordinal: &mut u32, depth: u8) -> Check<()> {
        let mut at = from;
        while at < to {
            let words = self.packet(buffer, at, to)?;
            let opcode = (words[0] >> 8) & 0xff;
            let typed = words[0] >> 30 == 3 && words[0] != 0x8000_0000;
            // The viewport is bound after the setup and before the first use (a draw, a dispatch or a call), and before
            // that packet is fetched (a fetched packet is pending until its use is recorded).
            if depth == 0 && at >= self.setup_cursor && typed
                && matches!(opcode, op::INDIRECT_BUFFER | op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2
                    | op::DISPATCH_DIRECT | op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI
                    | op::DRAW_INDIRECT_MULTI | op::DISPATCH_INDIRECT)
            { self.bind_viewport()?; }
            let construction = self.constructions[buffer];
            let receipt = self.producers.emit(self.accepted.epoch, construction, at, &words)?;
            let occurrence = self.builder.fetch(at, &words, Some(receipt.emit(construction)))?;
            at += 4 * words.len() as u64;
            if !typed { continue; }
            match opcode {
                op::LOAD_CONTEXT_REG_INDEX | op::LOAD_SH_REG_INDEX | op::LOAD_UCONFIG_REG => self.pairs(occurrence, &words)?,
                op::INDIRECT_BUFFER => {
                    let (lo, hi, control) = (words[1], words[2], words[3]);
                    let target = u64::from(lo) | u64::from(hi) << 32;
                    let end = target.checked_add(4 * u64::from(control & 0xf_ffff)).ok_or(dp::Refusal::Identity)?;
                    let sealed = self.children.iter().position(|range| *range == (target..end)).map(|i| i + 1)
                        .ok_or(dp::Refusal::Identity)?;
                    self.builder.child(occurrence, sealed)?;
                    let mut inner = 0;
                    self.range(sealed, target, end, &mut inner, depth + 1)?;
                    self.builder.child_end()?;
                    if control & (1 << 20) != 0 { return Ok(()); }
                }
                op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DISPATCH_DIRECT => {
                    let key = DrawKey { packet: occurrence.packet, sequence: self.accepted.submission, entry: self.accepted.entry,
                        ordinal: *ordinal, depth: occurrence.depth, callers: occurrence.callers };
                    let writes = {
                        let word = |register: u16| self.builder.card_now(register).or_else(|| self.builder.target_now(register)).map(|w| w.value);
                        let site = DrawSite { accepted: self.accepted, capture: self.capture, dispatch: opcode == op::DISPATCH_DIRECT,
                            in_pass: self.builder.in_pass_at(occurrence).unwrap_or(false), word: &word };
                        // A refusal of the record's own is the draw's veto (as an unwired producer gave); any other name
                        // aborts the walk at this draw.
                        match self.producers.draw_writes(&key, occurrence, &site) {
                            Ok(writes) => Ok(writes),
                            Err(Why::Dp(refusal)) => Err(refusal),
                            Err(named) => return Err(named),
                        }
                    };
                    self.builder.use_draw(occurrence, key, 1, writes)?;
                    *ordinal += 1;
                }
                // Indirect draws and dispatches read arguments the copy does not hold.
                op::DRAW_INDIRECT | op::DRAW_INDEX_INDIRECT | op::DRAW_INDEX_INDIRECT_MULTI | op::DRAW_INDIRECT_MULTI
                | op::DISPATCH_INDIRECT => return Err(dp::Refusal::Snapshot.into()),
                op::WRITE_DATA | op::COPY_DATA | op::DMA_DATA => {
                    let writes = self.producers.memory_writes(occurrence);
                    self.builder.memory_effect(occurrence, writes)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// A pair load: its table copied now (the pass arena), protected, then each pair fed from the copy. F1: the CP sets
    /// its registers from the same copy and re-reads the live table once at the packet (`Record::pair_live`).
    fn pairs(&mut self, at: dp::Occurrence, words: &[u32]) -> Check<()> {
        let [_, lo, hi, count] = words.try_into().map_err(|_| dp::Refusal::PairWindow)?;
        let table = u64::from(lo) | u64::from(hi) << 32;
        if count == 0 {
            let site = WindowSite { capture: self.capture, setup_cursor: self.setup_cursor, packet: words, words: &[] };
            let window = self.producers.pair_window(at, table, 0, &site).ok_or(dp::Refusal::PairWindow)?;
            return Ok(self.builder.pair_window(at, dp::PairWindow { data_bounds: window.data_bounds,
                opened_before_setup: window.opened_before_setup, scope: window.scope, storage: 0, committed_count: 0 })?);
        }
        let end = table.checked_add(8 * u64::from(count)).ok_or(dp::Refusal::PairWindow)?;
        let copy = read_words(self.read, table, end).ok_or(dp::Refusal::Snapshot)?;
        let context = (words[0] >> 8) & 0xff == op::LOAD_CONTEXT_REG_INDEX;
        let pair_of = |i: u32| [copy[2 * i as usize], copy[2 * i as usize + 1]];
        // The setter receipts of the clip pairs, all before the copy is taken into the record: its storage identity is the
        // hook's table identity, only when the copy's source is the receipt's pair and the mapping generation is the
        // hook's (H4); else the pair has no receipt (`clip_pair_unreceipted`).
        let mut receipts = Vec::new();
        let mut table_storage = None;
        let construction = *self.constructions.get(at.buffer).ok_or(dp::Refusal::Identity)?;
        for i in 0..count {
            let pair = pair_of(i);
            if !context || pair[0] != 0x204 { continue; }
            let hook = self.producers.setter(self.accepted.epoch, construction, at.packet, i)?;
            // H4: the hook's table identity is taken only when this copy's source is the receipt's own pair and the
            // mapping generation is the hook's (and still the walk's); else the pair has no receipt.
            let id = self.capture.identity.mapping;
            if hook.index != i || hook.pair_address != table + 8 * u64::from(i) || hook.table != table
                || hook.map_gen != self.map_gen || id != self.map_gen
            { return Err(dp::Refusal::PairReceipt.into()); }
            let storage = Storage { allocation: hook.table, generation: hook.map_gen, mapping: id, version: 1 };
            if table_storage.is_some_and(|known| known != storage) { return Err(dp::Refusal::PairReceipt.into()); }
            table_storage = Some(storage);
            receipts.push((i, dp::SetterReceipt {
                at, producer: hook.producer, construction, encoder: hook.encoder, encoder_cb: hook.encoder_cb,
                invocation: hook.invocation, site: hook.site, table: storage, index: i, pair_address: hook.pair_address,
                committed_pair: hook.committed_pair, count_address: hook.count_address, committed_count: hook.committed_count,
                cached_address: hook.cached_address, cached_word: hook.cached_word,
            }));
        }
        let storage = match table_storage {
            Some(storage) => storage,
            None => {
                self.arena += 1;
                Storage { allocation: arena_id(self.arena), generation: self.map_gen, mapping: self.capture.identity.mapping, version: 1 }
            }
        };
        let protected = Words::immutable(storage, table, Arc::clone(&copy)).ok_or(dp::Refusal::Snapshot)?;
        let index = self.builder.protect_pairs(at, table, protected)?;
        self.copied += 1;
        let site = WindowSite { capture: self.capture, setup_cursor: self.setup_cursor, packet: words, words: &copy };
        let window = self.producers.pair_window(at, table, count, &site).ok_or(dp::Refusal::PairWindow)?;
        // The one place for 7B's cross-check: `receipts` hold the hooks of the clip pairs, whose data window (data_cb,
        // data_begin, data_end) 7B's `SetterFacts` will carry. Compare it with `window.data_bounds` here, a difference
        // being `dp::Refusal::PairWindow`. Nothing is compared until `SetterFacts` has those fields.
        self.builder.pair_window(at, dp::PairWindow { data_bounds: window.data_bounds,
            opened_before_setup: window.opened_before_setup, scope: window.scope, storage: index, committed_count: count })?;
        let mut receipts = receipts.into_iter().peekable();
        for i in 0..count {
            let receipt = receipts.next_if(|(at_index, _)| *at_index == i).map(|(_, receipt)| receipt);
            self.builder.pair(at, i, pair_of(i), receipt)?;
        }
        Ok(())
    }
}

/// Allocation ids of arena copies that have no hook table: high bit set, one per copy in this process.
fn arena_id(serial: u64) -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let _ = serial;
    (1 << 63) | NEXT.fetch_add(1, Relaxed)
}

/// The register list a block of pairs re-reads at its packet: the live table's `2 * count` dwords, or None when
/// unreadable. `Record::pair_live` compares it with the copy (F1).
pub(in crate::gpu) fn live_table(read: &dyn Fn(u64) -> Option<u32>, table: u64, count: u32) -> Option<Vec<u32>> {
    (0..2 * u64::from(count)).map(|i| read(table + 4 * i)).collect()
}

#[cfg(test)]
pub(in crate::gpu) mod tests {
    use super::*;
    use crate::gpu::native_pass::clip::stamp::StampRefusal;
    use crate::gpu::native_pass::packet::spot::{self, ClearCapture, ClearOutcome, Identity, PairSlice, ViewportBranch, ViewportWrite};
    use crate::hle::libs::agc::pm4_hdr;
    use std::{cell::RefCell, collections::HashMap};

    pub(in crate::gpu) const ROOT: u64 = 0x1000;
    pub(in crate::gpu) const TABLE: u64 = 0x3000;
    pub(in crate::gpu) const ENCODER: u64 = 0x5000;
    pub(in crate::gpu) const MAP_GEN: u64 = 4;
    pub(in crate::gpu) const CB: dp::Construction = dp::Construction { object: 23, id: 1, stamp_generation: 2, route_generation: 3, producer: 7 };
    pub(in crate::gpu) const ACCEPTED: dp::Accepted = dp::Accepted { epoch: 11, queue: crate::gpu::GFX, submission: 6, entry: 1 };
    pub(in crate::gpu) const STREAM: Storage = Storage { allocation: 1, generation: MAP_GEN, mapping: MAP_GEN, version: 7 };
    pub(in crate::gpu) const DATA: Storage = Storage { allocation: 2, ..STREAM };
    pub(in crate::gpu) const CLIP: u32 = 0x204;
    pub(in crate::gpu) const VIEWPORT: u32 = 0x10f;
    pub(in crate::gpu) const DRAW: [u32; 3] = [pm4_hdr(op::DRAW_INDEX_AUTO, 2, false), 3, 2];

    pub(in crate::gpu) fn header(count: u32) -> [u32; 4] { [pm4_hdr(op::LOAD_CONTEXT_REG_INDEX, 3, false), TABLE as u32, 0, count] }

    pub(in crate::gpu) fn pairs() -> Vec<[u32; 2]> {
        let mut pairs: Vec<[u32; 2]> = (0..6).map(|i| [VIEWPORT + i, i + 20]).collect();
        pairs.push([CLIP, 1 << 26]);
        pairs
    }

    pub(in crate::gpu) fn window() -> SealWindow {
        SealWindow { epoch: ACCEPTED.epoch, producer: CB.producer, bind_serial: 10, cb: ROOT, bind: ROOT + 16, close: ROOT + 28 }
    }

    /// The window over a root whose words after the 4-word pair load are `rest` dwords (the setup bind is just after the load).
    pub(in crate::gpu) fn window_over(rest: usize) -> SealWindow { SealWindow { close: ROOT + 16 + 4 * rest as u64, ..window() } }

    pub(in crate::gpu) fn capture() -> Arc<SpotPassCapture> { capture_with(Vec::new()) }

    /// The capture with the pass's draw receipts.
    pub(in crate::gpu) fn capture_with(draws: Vec<crate::gpu::native_pass::packet::spot::DrawReceipt>) -> Arc<SpotPassCapture> {
        capture_of(slice(), false, draws)
    }

    /// The viewport's pair slice of the fixture pass: the six viewport pairs at the head of the pass's table, appended to the
    /// load at `ROOT` (whose data window is the table's 56 bytes) with the front cursor at the setup bind.
    pub(in crate::gpu) fn slice() -> PairSlice {
        let table: [[u32; 2]; 6] = std::array::from_fn(|i| [VIEWPORT + i as u32, i as u32 + 20]);
        PairSlice { caller: 0x911f3c, source: 0x7000, block: ROOT, data_cb: 0x6000,
            data_bounds: [TABLE, TABLE + 56, TABLE], arena: TABLE, table_at_append: TABLE, header_at_append: header(7),
            capacity: 7, remaining: 0, front_cursor: ROOT + 16, first_pair: 0, position: TABLE, pairs: Box::new(table) }
    }

    /// The capture whose viewport is `slice`: emitted by the pass, or (`skipped`) the candidate a skipped emit inherits.
    pub(in crate::gpu) fn capture_of(
        slice: PairSlice, skipped: bool, draws: Vec<crate::gpu::native_pass::packet::spot::DrawReceipt>,
    ) -> Arc<SpotPassCapture> {
        let id = spot::Identity { epoch: ACCEPTED.epoch, producer: CB.producer, encoder: ENCODER, cb: CB.object,
            mapping: STREAM.mapping, generation: Some(spot::Generation::Ordered(CB.route_generation)), bind_serial: 10 };
        let table: [[u32; 2]; 6] = std::array::from_fn(|i| [VIEWPORT + i as u32, i as u32 + 20]);
        let viewport = Arc::new(ViewportWrite { identity: id, words: table.map(|p| p[1]), slice: Arc::new(slice) });
        Arc::new(SpotPassCapture {
            identity: id, set: Some([0; 80]), bind: Default::default(), stencil_address: None, targets: None,
            depth: None, colours: Default::default(),
            viewport: Some(if skipped { ViewportBranch::Skipped { predecessor_candidate: Some(viewport) } }
                else { ViewportBranch::Emitted(Some(viewport)) }),
            clear: ClearCapture { outcome: Some(ClearOutcome::NoOp), draw_log: spot::DrawLog::fixture(draws, Default::default()), ..Default::default() },
            calls: Vec::new(), optional_drawer_taken: Some(false), raster: None, fade_return: Some(0xa130c1), refusals: Vec::new(), view: 0,
        })
    }

    /// Guest memory with a read counter per address.
    pub(in crate::gpu) struct Memory { words: HashMap<u64, u32>, reads: RefCell<HashMap<u64, u32>> }

    impl Memory {
        pub(in crate::gpu) fn new() -> Self {
            let mut words = HashMap::new();
            for (i, w) in [&header(7)[..], &DRAW].concat().into_iter().enumerate() { words.insert(ROOT + 4 * i as u64, w); }
            for (i, w) in pairs().iter().flatten().enumerate() { words.insert(TABLE + 4 * i as u64, *w); }
            Self { words, reads: RefCell::default() }
        }
        /// Guest memory of a pass whose pair table is `pairs` and whose root words after the load are `rest`.
        pub(in crate::gpu) fn with_root(pairs: &[[u32; 2]], rest: &[u32]) -> Self {
            let mut words = HashMap::new();
            for (i, w) in [&header(pairs.len() as u32)[..], rest].concat().into_iter().enumerate() { words.insert(ROOT + 4 * i as u64, w); }
            for (i, w) in pairs.iter().flatten().enumerate() { words.insert(TABLE + 4 * i as u64, *w); }
            Self { words, reads: RefCell::default() }
        }
        pub(in crate::gpu) fn read(&self, address: u64) -> Option<u32> {
            *self.reads.borrow_mut().entry(address).or_insert(0) += 1;
            self.words.get(&address).copied()
        }
        pub(in crate::gpu) fn count(&self, address: u64) -> u32 { self.reads.borrow().get(&address).copied().unwrap_or(0) }
    }

    /// Producers that prove everything the record needs, for the one pass; `shift` moves the receipt's pair address off
    /// the table (the copy's source is then not the receipt's pair), `table` and `map_gen` are the hook's table address
    /// and mapping generation, `setter` false is a hook the title never completed.
    /// `draws` hands the draws' write lists to the real `whole_facts::draw_writes`; false gives none (empty lists).
    pub(in crate::gpu) struct Proved { pub shift: u64, pub table: u64, pub map_gen: u64, pub setter: bool, pub draws: bool }

    impl Producers for Proved {
        fn lifetimes(&self, win: &SealWindow, _: &SpotPassCapture) -> Check<Lives> {
            let range = ROOT..win.close;
            let life = dp::Lifetime { construction: CB, cursor: range.end, accepted: range.clone(), bounds: range, first_use: ACCEPTED,
                lifecycle: Box::new([dp::Lifecycle::Construct]), producer_history: Ok(()), storage: 0 };
            Ok(Lives { accepted: ACCEPTED, root_draw_ordinal: 0, handover: None, items: vec![(life, STREAM)] })
        }
        fn emit(&self, _: u64, construction: dp::Construction, address: u64, words: &[u32]) -> Check<OwnedEmit> {
            Ok(OwnedEmit { producer: construction.producer, invocation: address, site: 0x100, destination: address, words: words.into() })
        }
        fn pair_window(&self, _: dp::Occurrence, table: u64, count: u32, _: &WindowSite<'_>) -> Option<WindowFacts> {
            Some(WindowFacts { data_bounds: table..table + 8 * u64::from(count), opened_before_setup: true, scope: dp::PairScope::Pass })
        }
        fn setter(&self, _: u64, _: dp::Construction, block: u64, index: u32) -> Check<SetterFacts> {
            if !self.setter { return Err(Why::Named(StampRefusal::PairUnreceipted.name())); }
            let pair = pairs()[index as usize];
            Ok(SetterFacts { producer: CB.producer, encoder: ENCODER, encoder_cb: CB.object, invocation: 8, site: 19, index,
                table: self.table, map_gen: self.map_gen, pair_address: TABLE + 8 * u64::from(index) + self.shift,
                committed_pair: pair, count_address: block + 12, committed_count: index + 1, cached_address: ENCODER + 0xfc,
                cached_word: pair[1], data_cb: 0, data_begin: 0, data_end: 0 })
        }
        fn prior_writes(&self) -> DpCheck<Vec<dp::Write>> { Ok(Vec::new()) }
        fn draw_writes(&self, _: &DrawKey, at: dp::Occurrence, site: &DrawSite<'_>) -> Check<Vec<dp::Write>> {
            if self.draws { super::super::whole_facts::draw_writes(at, site) } else { Ok(Vec::new()) }
        }
        fn memory_writes(&self, _: dp::Occurrence) -> DpCheck<Vec<dp::Write>> { Ok(Vec::new()) }
    }

    pub(in crate::gpu) fn proved() -> Proved { Proved { shift: 0, table: TABLE, map_gen: MAP_GEN, setter: true, draws: false } }

    pub(in crate::gpu) fn walk(producers: &dyn Producers, memory: &Memory, map_gen: u64) -> Result<BindInputs, &'static str> {
        prewalk(&window(), capture(), producers, ACCEPTED, &|a| memory.read(a), map_gen)
    }

    /// The walk over an explicit window and capture.
    pub(in crate::gpu) fn walk_over(
        producers: &dyn Producers, memory: &Memory, win: &SealWindow, capture: Arc<SpotPassCapture>,
    ) -> Result<BindInputs, &'static str> {
        prewalk(win, capture, producers, ACCEPTED, &|a| memory.read(a), MAP_GEN)
    }

    #[test]
    fn every_pair_table_is_copied_once_at_the_bind_and_the_record_holds_the_copy() {
        let memory = Memory::new();
        let inputs = walk(&proved(), &memory, MAP_GEN).expect("the proved pass walks");
        // F1: each table word was read once, here; the command words once into the copy (the walk reads the copy).
        for i in 0..14 { assert_eq!(memory.count(TABLE + 4 * i), 1, "table word {i}"); }
        for i in 0..7 { assert_eq!(memory.count(ROOT + 4 * i), 1, "command word {i}"); }
        let flat: Vec<u32> = pairs().iter().flatten().copied().collect();
        assert_eq!(inputs.record.pairs(0), Some(pairs().as_slice()));
        // At the pair packet the CP re-reads the live table once: equal passes, any difference is `PairChanged`.
        let live = live_table(&|a| memory.words.get(&a).copied(), TABLE, 7).unwrap();
        assert_eq!(live, flat);
        assert_eq!(inputs.record.pair_live(0, &live), Ok(()));
        let mut changed = live;
        changed[13] ^= 1;
        assert_eq!(inputs.record.pair_live(0, &changed), Err(dp::Refusal::PairChanged));
        assert_eq!(live_table(&|a| memory.words.get(&a).copied().filter(|_| a != TABLE + 8), TABLE, 7), None);
        assert_eq!(inputs.copy.get(ROOT, 7).map(<[u32]>::len), Some(7));
    }

    #[test]
    fn h4_a_hook_table_identity_is_taken_only_for_the_receipts_own_pair_and_the_hooks_generation() {
        let memory = Memory::new();
        // The copy's source is the receipt's pair at the same generation: the block takes the receipt's table.
        let inputs = walk(&proved(), &memory, MAP_GEN).unwrap();
        // The block's storage is the hook's table (its address and mapping generation) under the capture's mapping.
        assert_eq!(inputs.record.blocks()[0].generation,
            Storage { allocation: TABLE, generation: MAP_GEN, mapping: STREAM.mapping, version: 1 });
        // A receipt for another pair address, another table, the hook of another mapping generation, no receipt at all
        // (the title's own `clip_pair_unreceipted`), or a mapping generation that moved since the hook:
        // `clip_pair_unreceipted`.
        let refusal = dp::Refusal::PairReceipt.name();
        assert_eq!(refusal, "clip_pair_unreceipted");
        assert_eq!(StampRefusal::PairUnreceipted.name(), refusal);
        assert_eq!(walk(&Proved { shift: 8, ..proved() }, &memory, MAP_GEN).err(), Some(refusal));
        assert_eq!(walk(&Proved { table: TABLE + 0x100, ..proved() }, &memory, MAP_GEN).err(), Some(refusal));
        assert_eq!(walk(&Proved { map_gen: MAP_GEN + 1, ..proved() }, &memory, MAP_GEN).err(), Some(refusal));
        assert_eq!(walk(&Proved { setter: false, ..proved() }, &memory, MAP_GEN).err(), Some(refusal));
        assert_eq!(walk(&proved(), &memory, MAP_GEN + 1).err(), Some(refusal));
    }

    #[test]
    fn the_live_producers_are_unwired_so_a_live_bind_refuses_by_the_name_of_what_is_missing() {
        let memory = Memory::new();
        assert_eq!(walk(&Unwired, &memory, MAP_GEN).err(), Some("clip_stamp_unmapped_entry"));
        // The prior-writes builder is blocked on the owner: its refusal keeps its existing name.
        assert_eq!(Unwired.prior_writes().err().map(dp::Refusal::name), Some("clip_stamp_writes_unknown"));
        // So do the draw and memory writes and the pair window (no producer: none, which the walk refuses as the block window).
        let at = dp::Occurrence { ordinal: 1, buffer: 0, packet: ROOT + 16, callers: [0; crate::gpu::native_pass::clip::stamp::reach::PATH], depth: 0 };
        let key = DrawKey { packet: at.packet, sequence: ACCEPTED.submission, entry: ACCEPTED.entry, ordinal: 0, depth: 0, callers: at.callers };
        let shown = capture();
        let site = DrawSite { accepted: ACCEPTED, capture: &shown, dispatch: false, in_pass: true, word: &|_| None };
        assert_eq!(Unwired.draw_writes(&key, at, &site).err().map(Why::name), Some("clip_stamp_writes_unknown"));
        assert_eq!(Unwired.memory_writes(at).err().map(dp::Refusal::name), Some("clip_stamp_writes_unknown"));
        let words = [0u32; 14];
        let site = WindowSite { capture: &shown, setup_cursor: ROOT + 16, packet: &header(7), words: &words };
        assert!(Unwired.pair_window(at, TABLE, 7, &site).is_none());
        // An identity the CP does not hold is refused before anything is read.
        let other = dp::Accepted { entry: ACCEPTED.entry + 1, ..ACCEPTED };
        let untouched = Memory::new();
        assert!(prewalk(&window(), capture(), &proved(), other, &|a| untouched.read(a), MAP_GEN).is_err());
        assert_eq!(untouched.count(ROOT), 0);
    }
}
