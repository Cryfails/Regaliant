//! The live producers of the bind's record (`whole_inputs::Producers`): 7B's title side behind the three calls it gives
//! the feed (`clip::stamp::sw`), each at the point 7B's code names.
//!
//! - `lifetimes`: `title_life(epoch, cb, stamp generation)` for each buffer of the accepted entry, the producer that
//!   constructed it and whether every entry since came from that producer (`TitleLife`). A failed history is refused
//!   here, under its own name.
//! - `emit`: `emit_receipt(epoch, cb, generation, address, fetched)` for every packet the walk fetches, the author of the
//!   packet at that address (`dp::Emit`, built by the walk from the owned receipt).
//! - `setter`: `setter_receipt(epoch, cb, generation, block, index)` for each 0x204 pair of a context load, the one hook
//!   the title completed for it. The walk takes `table` and `map_gen` from it for the H4 rule.
//!
//! A refusal of 7B's is given as the stamp refusal's own name (`Why::Named`), never mapped to a nearby one. The three
//! calls take locks with `try_lock` only and never wait, so a bind never blocks on the title. Cost, armed only: per
//! fetched packet one journal lookup and one copy of its words; per clip pair one lookup. Off, nothing here runs.
//!
//! What the lifetimes need besides `title_life` (the construction's identity in the stamp and order books, its
//! bounds, the accepted range, the first use and the lifecycle) comes from `LifeSource`. Its production value is
//! `SevenLives`, over 7B's getter for a command buffer with no record (`sw::life`):
//!
//! - at the prewalk: `title_construction(epoch, cb, begin, end, accepted)` for the root (begin and end are the cb
//!   object's own header words, read once here), then `title_child(epoch, target, dwords, root)` for each indirect
//!   buffer the root's words (and its children's) call. A refusal is given by its own name.
//! - after `Builder::finish`: `bind_credit(epoch, record, root)`, then the record is handed to 7B's registry
//!   (`sw_feed::publish_record`) so that its commit has an entry to open. A refusal refuses the pass.
//! - at each draw's own CP issue (never earlier), before the close: `Credit::precheck(draw, map_gen)`. An Ok is never credit;
//!   a refusal refuses the pass by its own name (withdraw, `retire_pass`, replay).
//! - after the pass published and `commit_pass` returned: `Credit::commit`, then `Credit::at(draw, map_gen)` for every
//!   draw, which is mandatory and compared with the record's own clip bits (`audit`). `Credit::withdraw(reason)` on any
//!   refusal. These only add refusals: the commit of the pass still happens only at `commit_pass`.
//!
//! What has no producer is refused by a local name (`name`): the root's draw ordinal is counted from the words before
//! the pass only when nothing there can hide a draw, and a child needs its order book generation.
#![allow(dead_code)] // The CP calls `production` through `whole::live_inputs`.

use std::{cell::RefCell, ops::Range, sync::Arc};

use super::depth_pass as dp;
use super::whole_inputs::{Check, DpCheck, DrawSite, Lives, Producers, Unwired, WindowFacts, WindowSite, Why, root_start};
use crate::gpu::native_pass::{
    clip::stamp::{StampRefusal, reach::{DrawKey, PATH}, sw::{self, OwnedEmit, SetterFacts, TitleLife, life::{BindCredit, TitleChild, TitleConstruction}}},
    direct::span::consumed::Storage,
    packet::spot::{ColourBranch, DepthBranch, Generation, PairSlice, SealWindow, SpotPassCapture, ViewportBranch},
    sw_feed,
};
use crate::hle::libs::agc_cmd::op;

/// 7B's three calls (the production value forwards to `clip::stamp::sw`; a test's records them).
pub(in crate::gpu) trait TitleSide {
    fn title_life(&self, epoch: u64, cb: u64, generation: u64) -> Result<TitleLife, StampRefusal>;
    fn emit_receipt(&self, epoch: u64, cb: u64, generation: u64, address: u64, fetched: &[u32]) -> Result<OwnedEmit, StampRefusal>;
    fn setter_receipt(&self, epoch: u64, cb: u64, generation: u64, block: u64, index: u32) -> Result<SetterFacts, StampRefusal>;
    /// The root of the pass as the title side proves it (`life::title_construction`).
    fn title_construction(&self, epoch: u64, cb: u64, begin: u64, end: u64, accepted: dp::Accepted) -> Result<TitleConstruction, StampRefusal>;
    /// An indirect child of `root` (`life::title_child`).
    fn title_child(&self, epoch: u64, target: u64, dwords: u32, root: &TitleConstruction) -> Result<TitleChild, StampRefusal>;
    /// The bind-time credit of the finished record (`life::bind_credit`), registered with 7B so its commit can open it.
    fn bind_credit(&self, epoch: u64, record: &Arc<dp::Record>, root: &TitleConstruction) -> Result<Box<dyn Credit>, StampRefusal>;
}

/// The credit 7B gives the pass owner from its bind (`BindCredit`): the final clip bits at a draw, the owner's commit
/// and its withdrawal. Refusals come back by their own names. `commit` and `withdraw` only add refusals to 7B's own
/// gate: the registry's entry is committed by `commit_pass`, never here.
pub(in crate::gpu) trait Credit: Send + Sync {
    /// Bits 26..27 of PA_CL_CLIP_CNTL at the draw packet at `draw`, final. The gate is mandatory: a refusal is returned.
    fn at(&self, draw: u64, map_gen: u64) -> Result<u8, &'static str>;
    /// 7B's pre-commit check of the draw at `draw` (`BindCredit::precheck`), asked once at that draw's own CP issue, before
    /// the pass publishes and `commit_pass` runs. An Ok is never credit: `at` still runs in full at the Submitted settle.
    /// A refusal is returned by its own name and refuses the pass.
    fn precheck(&self, draw: u64, map_gen: u64) -> Result<(), &'static str>;
    /// The pass published and `commit_pass` returned: opens this credit's own gate. False when it was not open to open.
    fn commit(&self) -> bool;
    /// The owner's withdrawal, by the name of the refusal. The first one stays and every later `at` refuses by it.
    fn withdraw(&self, reason: &'static str);
}

impl Credit for BindCredit {
    fn at(&self, draw: u64, map_gen: u64) -> Result<u8, &'static str> { BindCredit::at(self, draw, map_gen).map_err(StampRefusal::name) }
    fn precheck(&self, draw: u64, map_gen: u64) -> Result<(), &'static str> {
        // (The provisional bits are dropped: a precheck is never credit.)
        BindCredit::precheck(self, draw, map_gen).map(drop).map_err(StampRefusal::name)
    }
    fn commit(&self) -> bool { BindCredit::commit(self) }
    fn withdraw(&self, reason: &'static str) { BindCredit::withdraw(self, StampRefusal::named(reason)) }
}

/// A credit whose record is in 7B's registry: the entry is removed when the owner is done with the pass (committed and
/// audited, or refused and dropped), so a refused pass never fills the registry.
struct Registered<C: Credit> {
    credit: C,
    accepted: dp::Accepted,
}

impl<C: Credit> Credit for Registered<C> {
    fn at(&self, draw: u64, map_gen: u64) -> Result<u8, &'static str> { self.credit.at(draw, map_gen) }
    fn precheck(&self, draw: u64, map_gen: u64) -> Result<(), &'static str> { self.credit.precheck(draw, map_gen) }
    fn commit(&self) -> bool { self.credit.commit() }
    fn withdraw(&self, reason: &'static str) { self.credit.withdraw(reason) }
}

impl<C: Credit> Drop for Registered<C> {
    fn drop(&mut self) { sw_feed::settle_record(self.accepted); }
}

/// What a draw's final clip bits must be, as the record holds them: the bits 26..27 of its clip word, or the name the
/// record refuses the word under.
pub(in crate::gpu) type WantedBits = Result<u8, &'static str>;

/// The audit of the pass's draws after the pass published and 7B committed it (`committed`: `commit_pass`'s answer).
/// Not committed by 7B: `clip_stamp_pass_uncommitted`. Then the credit's own commit, and for every draw, in order and
/// stopping at the first refusal, `Credit::at` (its refusal by its own name), compared with the record's clip bits
/// (`wanted`): a difference is `life_clip_bits_differ`.
pub(in crate::gpu) fn audit(credit: &dyn Credit, committed: bool, map_gen: u64, draws: &[(u64, WantedBits)]) -> Result<(), &'static str> {
    if !committed || !credit.commit() { return Err(StampRefusal::PassUncommitted.name()); }
    for &(packet, wanted) in draws {
        let bits = credit.at(packet, map_gen)?;
        if bits != wanted? { return Err(name::CLIP_DIFFERS); }
    }
    Ok(())
}

/// The refusals of this feed that have no stamp or record name: what no producer proves.
pub(in crate::gpu) mod name {
    /// The cb object's header (begin, end, cursor) could not be read or is not a header.
    pub const BOUNDS: &str = "life_bounds_unproven";
    /// The draws before the pass in the accepted words cannot be counted (an indirect buffer, a predicate, a branch or
    /// an unknown packet can hide one).
    pub const ORDINAL: &str = "life_root_ordinal_unproven";
    /// An indirect child that cannot be listed, bounded or given an order book generation.
    pub const CHILD: &str = "life_child_unproven";
    /// A bind credit asked for with no root: the lifetimes were not asked first.
    pub const NO_ROOT: &str = "life_root_missing";
    /// 7B's final clip bits at a draw are not the bits of the record's clip word.
    pub const CLIP_DIFFERS: &str = "life_clip_bits_differ";
}

/// 7B's title side, as it is.
pub(in crate::gpu) struct Seven;

impl TitleSide for Seven {
    fn title_life(&self, epoch: u64, cb: u64, generation: u64) -> Result<TitleLife, StampRefusal> { sw::title_life(epoch, cb, generation) }

    fn emit_receipt(&self, epoch: u64, cb: u64, generation: u64, address: u64, fetched: &[u32]) -> Result<OwnedEmit, StampRefusal> {
        sw::emit_receipt(epoch, cb, generation, address, fetched)
    }

    fn setter_receipt(&self, epoch: u64, cb: u64, generation: u64, block: u64, index: u32) -> Result<SetterFacts, StampRefusal> {
        sw::setter_receipt(epoch, cb, generation, block, index)
    }

    fn title_construction(&self, epoch: u64, cb: u64, begin: u64, end: u64, accepted: dp::Accepted) -> Result<TitleConstruction, StampRefusal> {
        sw::life::title_construction(epoch, cb, begin, end, accepted)
    }

    fn title_child(&self, epoch: u64, target: u64, dwords: u32, root: &TitleConstruction) -> Result<TitleChild, StampRefusal> {
        sw::life::title_child(epoch, target, dwords, root)
    }

    fn bind_credit(&self, epoch: u64, record: &Arc<dp::Record>, root: &TitleConstruction) -> Result<Box<dyn Credit>, StampRefusal> {
        let credit = sw::life::bind_credit(epoch, record, root)?;
        // The registry's entry the commit opens. A refusal of 7B's publish is the pass's refusal, by its own name.
        sw_feed::publish_record(record)?;
        Ok(Box::new(Registered { credit, accepted: record.accepted() }))
    }
}

/// One buffer of the accepted entry as the books know it (everything but the title's producer and history).
pub(in crate::gpu) struct BufferFacts {
    pub object: u64,
    /// The game construction's identity, and the construction's generation in the stamp and in the order book.
    pub id: u64,
    pub stamp_generation: u64,
    pub route_generation: u64,
    pub bounds: Range<u64>,
    pub cursor: u64,
    pub accepted: Range<u64>,
    pub first_use: dp::Accepted,
    pub lifecycle: Box<[dp::Lifecycle]>,
    /// The retained construction the buffer's words belong to.
    pub storage: Storage,
}

/// The accepted entry's buffers: the root first, then each indirect child in the order the walk meets it.
pub(in crate::gpu) struct SourceLives {
    pub accepted: dp::Accepted,
    pub root_draw_ordinal: u32,
    pub handover: Option<crate::gpu::native_pass::handover::Construction>,
    pub buffers: Vec<BufferFacts>,
}

/// Where the buffers' identity and extents come from.
pub(in crate::gpu) trait LifeSource {
    fn lives(&self, title: &dyn TitleSide, win: &SealWindow, capture: &SpotPassCapture) -> Check<SourceLives>;

    /// The bind-time credit of the finished record, after `lives` made the root. None: this source gives no credit.
    fn credit(&self, title: &dyn TitleSide, record: &Arc<dp::Record>) -> Check<Option<Box<dyn Credit>>> {
        let _ = (title, record);
        Ok(None)
    }
}

/// No producer of the buffers' identity: the missing history, as `Unwired` gave it.
pub(in crate::gpu) struct NoSource;

impl LifeSource for NoSource {
    fn lives(&self, _: &dyn TitleSide, _: &SealWindow, _: &SpotPassCapture) -> Check<SourceLives> { Err(dp::Refusal::History.into()) }
}

// ---------------------------------------------------------------------------------------------
// SevenLives: the lifetimes from 7B's title construction getter

/// The most indirect buffers one pass lists.
const MAX_CHILDREN: usize = 32;
/// The packet kinds that can hide a draw or a dispatch ahead of the pass, by their count or by control flow.
const HIDING: [u32; 11] = [
    op::INDIRECT_BUFFER, op::DRAW_INDIRECT, op::DRAW_INDEX_INDIRECT, op::DRAW_INDEX_INDIRECT_MULTI, op::DRAW_INDIRECT_MULTI,
    op::DISPATCH_INDIRECT, op::COND_EXEC, op::SET_PREDICATION, op::REWIND, op::WAIT_REG_MEM, op::WAIT_REG_MEM64,
];

/// The command buffer object's header words: begin, end, cursor, ceiling (`packet::Bounds`), read once.
struct Header {
    begin: u64,
    end: u64,
    cursor: u64,
}

fn header(read: &dyn Fn(u64) -> Option<u32>, cb: u64) -> Option<Header> {
    let mut words = [0u64; 4];
    for (i, word) in words.iter_mut().enumerate() {
        let at = cb.checked_add(8 * i as u64)?;
        *word = u64::from(read(at)?) | u64::from(read(at.checked_add(4)?)?) << 32;
    }
    let [begin, end, cursor, ceiling] = words;
    (begin != 0 && (begin | end | cursor | ceiling) & 3 == 0 && begin <= cursor && cursor <= ceiling && ceiling <= end)
        .then_some(Header { begin, end, cursor })
}

/// The length in dwords of the packet whose header is `header` (a filler is one), or None.
fn packet_len(header: u32) -> Option<u64> {
    if header == 0x8000_0000 { Some(1) } else if header >> 30 == 3 { Some(u64::from((header >> 16) & 0x3fff) + 2) } else { None }
}

/// The draw and dispatch packets in `[from, to)`, or None when one thing there can hide a draw (`HIDING`), a packet is
/// predicated, a word is unreadable or the range does not end on a packet.
fn draws_before(read: &dyn Fn(u64) -> Option<u32>, from: u64, to: u64) -> Option<u32> {
    let (mut at, mut draws) = (from, 0u32);
    while at < to {
        let header = read(at)?;
        let len = packet_len(header)?;
        if header != 0x8000_0000 {
            let opcode = (header >> 8) & 0xff;
            if header & 1 != 0 || HIDING.contains(&opcode) { return None; }
            if matches!(opcode, op::DRAW_INDEX_2 | op::DRAW_INDEX_AUTO | op::DRAW_INDEX_OFFSET_2 | op::DISPATCH_DIRECT) {
                draws = draws.checked_add(1)?;
            }
        }
        at = at.checked_add(4 * len)?;
    }
    (at == to).then_some(draws)
}

/// The indirect buffers called by the packets of `[from, to)` as (target, dwords), in order. A call that chains ends
/// the buffer (what follows never runs). None when the range cannot be read as packets.
fn calls(read: &dyn Fn(u64) -> Option<u32>, from: u64, to: u64) -> Option<Vec<(u64, u32)>> {
    let (mut at, mut found) = (from, Vec::new());
    while at < to {
        let header = read(at)?;
        let len = packet_len(header)?;
        if header != 0x8000_0000 && (header >> 8) & 0xff == op::INDIRECT_BUFFER {
            if len != 4 { return None; }
            let (lo, hi, control) = (read(at + 4)?, read(at + 8)?, read(at + 12)?);
            found.push((u64::from(lo) | u64::from(hi) << 32, control & 0xf_ffff));
            if control & (1 << 20) != 0 { break; }
        }
        at = at.checked_add(4 * len)?;
    }
    Some(found)
}

/// The lifetimes from 7B's getter: the root (`title_construction`) and each indirect child (`title_child`).
pub(in crate::gpu) struct SevenLives<'a> {
    accepted: dp::Accepted,
    read: &'a dyn Fn(u64) -> Option<u32>,
    /// The order book's generation of a command buffer object now (`order::generation`).
    route: fn(u64, u64) -> Option<u64>,
    /// The root `lives` proved, kept for the bind credit.
    root: RefCell<Option<TitleConstruction>>,
}

impl<'a> SevenLives<'a> {
    pub(in crate::gpu) fn new(accepted: dp::Accepted, read: &'a dyn Fn(u64) -> Option<u32>) -> Self {
        Self { accepted, read, route: |epoch, cb| crate::gpu::native_pass::order::generation(epoch, cb).map(|(generation, _, _)| generation),
            root: RefCell::new(None) }
    }

    /// Each child called from `[from, to)`, depth first, once each. `depth` counts the frames above this one.
    fn children(
        &self, title: &dyn TitleSide, root: &TitleConstruction, (from, to): (u64, u64), depth: usize, out: &mut Vec<BufferFacts>,
    ) -> Check<()> {
        let unproven = Why::Named(name::CHILD);
        for (target, dwords) in calls(self.read, from, to).ok_or(unproven)? {
            let end = target.checked_add(4 * u64::from(dwords)).ok_or(unproven)?;
            if out.iter().any(|buffer| buffer.accepted == (target..end)) { continue; }
            // The walk refuses a call this deep, and a pass lists a bounded number.
            if depth + 1 >= PATH || out.len() > MAX_CHILDREN { return Err(unproven); }
            let child = title.title_child(self.accepted.epoch, target, dwords, root).map_err(named)?;
            let head = header(self.read, child.cb).ok_or(Why::Named(name::BOUNDS))?;
            if (head.begin..head.end) != child.bounds || end > child.bounds.end { return Err(unproven); }
            let route = (self.route)(self.accepted.epoch, child.cb).ok_or(unproven)?;
            out.push(BufferFacts {
                object: child.cb, id: child.stamp_generation, stamp_generation: child.stamp_generation, route_generation: route,
                bounds: child.bounds, cursor: head.cursor, accepted: target..end, first_use: root.first_use,
                lifecycle: Box::new([dp::Lifecycle::Construct]), storage: child.storage,
            });
            self.children(title, root, (target, end), depth + 1, out)?;
        }
        Ok(())
    }
}

impl LifeSource for SevenLives<'_> {
    fn lives(&self, title: &dyn TitleSide, win: &SealWindow, capture: &SpotPassCapture) -> Check<SourceLives> {
        let (epoch, accepted, id) = (win.epoch, self.accepted, capture.identity);
        if accepted.epoch != epoch || win.cb != id.cb { return Err(dp::Refusal::Identity.into()); }
        // The route generation of the root is the capture's own, and a handed over construction names its handover.
        let (route, handover) = match id.generation {
            Some(Generation::Ordered(generation)) => (generation, None),
            Some(Generation::Handover(construction, generation)) => (generation, Some(construction)),
            None => return Err(dp::Refusal::History.into()),
        };
        let head = header(self.read, id.cb).ok_or(Why::Named(name::BOUNDS))?;
        let root = title.title_construction(epoch, id.cb, head.begin, head.end, accepted).map_err(named)?;
        let start = root_start(win, capture);
        let ordinal = draws_before(self.read, root.accepted.start, start).ok_or(Why::Named(name::ORDINAL))?;
        // Counted for the next boot (7B-ANSWER-C2W-KEYMAP item 5): the draws this region holds before the bind. Each is an
        // earlier draw the credit's reach asks the key map about, and no old-core draw has a record, so the pass refuses
        // `shader_write_unknown` unless this is 0. A viewport block can lie between `start` and the bind.
        let before_bind = if start == win.bind { ordinal } else { draws_before(self.read, root.accepted.start, win.bind).unwrap_or(ordinal) };
        super::issues::count_before_bind(before_bind);
        let mut buffers = vec![BufferFacts {
            object: id.cb, id: root.stamp_generation, stamp_generation: root.stamp_generation, route_generation: route,
            bounds: root.bounds.clone(), cursor: head.cursor, accepted: root.accepted.clone(), first_use: root.first_use,
            lifecycle: Box::new([dp::Lifecycle::Construct]), storage: root.storage,
        }];
        self.children(title, &root, (start, win.close), 0, &mut buffers)?;
        *self.root.borrow_mut() = Some(root);
        Ok(SourceLives { accepted, root_draw_ordinal: ordinal, handover, buffers })
    }

    fn credit(&self, title: &dyn TitleSide, record: &Arc<dp::Record>) -> Check<Option<Box<dyn Credit>>> {
        let root = self.root.borrow();
        let root = root.as_ref().ok_or(Why::Named(name::NO_ROOT))?;
        title.bind_credit(record.accepted().epoch, record, root).map(Some).map_err(named)
    }
}

/// A stamp refusal as the bind's refusal: its own name.
fn named(refusal: StampRefusal) -> Why { Why::Named(refusal.name()) }

// ---------------------------------------------------------------------------------------------
// The pair window, from the capture's own game reads

/// The pair slices of the capture, each with whether the pass made the append itself. The viewport the pass emitted, the
/// depth and companion tables and a colour table are recorded only between the pass's open hook and its bind
/// (`spot_capture::append`: `!bind_done`), so they were appended after the setup cursor was read; the viewport a skipped
/// emit inherits is an earlier append of the same buffer (a candidate kept from before the open).
fn slices(capture: &SpotPassCapture) -> Vec<(&PairSlice, bool)> {
    let mut all = Vec::with_capacity(12);
    match &capture.viewport {
        Some(ViewportBranch::Emitted(Some(write))) => all.push((&*write.slice, true)),
        Some(ViewportBranch::Skipped { predecessor_candidate: Some(write) }) => all.push((&*write.slice, false)),
        _ => {}
    }
    match &capture.depth {
        Some(DepthBranch::Owner { depth, companion }) => all.extend(depth.iter().chain(companion).map(|slice| (slice, true))),
        Some(DepthBranch::NullTemplate { depth }) => all.extend(depth.iter().map(|slice| (slice, true))),
        _ => {}
    }
    for colour in capture.colours.iter().flatten() {
        if let ColourBranch::Emitted { pairs: Some(slice), .. } = colour { all.push((slice, true)); }
    }
    all
}

/// The pair window of the pair load `at` (its `count` pairs from `table`) as the capture's own reads prove it, or none.
/// Every slice the capture holds for this very block (`slice.block == at.packet`) must agree with the load and with each
/// other, from reads the game's append made (`spot_capture::append_slice`) against the words the bind copied:
///
/// - the load is in the root buffer (the slice's block is an address of the root buffer), a count above zero, and the
///   header's words are the slice's (`header_at_append`: opcode, table; its count never above the load's);
/// - the data window is one: the same data buffer and the same `[begin, end)` in every slice, 4-aligned, with the table
///   inside it and the data buffer's back cursor not past the table (7B's own condition for its hook window);
/// - each slice's pairs are at their place in the table (`position == table + 8 * first_pair`, inside the count) and
///   equal the copied words, so the table was not written between the append and the bind;
/// - the front cursor of the append is not before the setup cursor for a pass append, and before it for an inherited
///   one (an equal cursor cannot tell which came first: not proven).
///
/// The scope: `Pass` when the pass itself appended to the block (its header was patched after the setup began, the
/// `opened_before_setup` case when the header lies before the setup cursor), `Prefix` when only earlier appends are
/// known and the load's count is the last of them (nothing was appended since). Anything else, in particular a window
/// the capture's reads cannot reach, and `Shared`, is none: the walk refuses `clip_stamp_block_window`.
/// 7B's data window cross-check is made in `whole_inputs::Walk::pairs`, where the hooks and this window meet.
pub(super) fn window_of(at: dp::Occurrence, table: u64, count: u32, site: &WindowSite<'_>) -> Option<WindowFacts> {
    let [header, lo, hi, loaded]: [u32; 4] = site.packet.try_into().ok()?;
    let pairs = u64::from(count);
    if at.buffer != 0 || at.depth != 0 || count == 0 || loaded != count || site.words.len() as u64 != 2 * pairs
        || u64::from(lo) | u64::from(hi) << 32 != table
    { return None; }
    let end = table.checked_add(8 * pairs)?;
    let bind = site.setup_cursor;
    let (mut data, mut own, mut last) = (None, false, 0);
    for (slice, appended) in slices(site.capture).into_iter().filter(|(slice, _)| slice.block == at.packet) {
        let [begin, finish, back] = slice.data_bounds;
        if *data.get_or_insert((slice.data_cb, begin, finish)) != (slice.data_cb, begin, finish) { return None; }
        let first = usize::try_from(slice.first_pair).ok()?;
        if slice.header_at_append[..3] != [header, lo, hi] || slice.table_at_append != table
            || slice.header_at_append[3] > count || (begin | finish | back) & 3 != 0
            || begin == 0 || begin > back || back > table || end > finish
            || first.checked_add(slice.pairs.len())? > count as usize
            || slice.position != table.checked_add(8 * first as u64)?
            || slice.pairs.iter().enumerate().any(|(i, pair)| site.words[2 * (first + i)..][..2] != pair[..])
            || if appended { slice.front_cursor < bind } else { slice.front_cursor >= bind }
        { return None; }
        own |= appended;
        last = last.max(slice.header_at_append[3]);
    }
    let (_, begin, finish) = data?;
    let scope = if own { dp::PairScope::Pass } else if last == count { dp::PairScope::Prefix } else { return None };
    Some(WindowFacts { data_bounds: begin..finish, opened_before_setup: at.packet < bind, scope })
}

pub(in crate::gpu) struct Live<T, L> {
    pub title: T,
    pub life: L,
}

/// The producers of the live bind for the accepted entry `accepted`, over the bind's reader of guest words.
pub(in crate::gpu) fn production(accepted: dp::Accepted, read: &dyn Fn(u64) -> Option<u32>) -> Live<Seven, SevenLives<'_>> {
    Live { title: Seven, life: SevenLives::new(accepted, read) }
}

impl<T: TitleSide, L: LifeSource> Producers for Live<T, L> {
    fn lifetimes(&self, win: &SealWindow, capture: &SpotPassCapture) -> Check<Lives> {
        let source = self.life.lives(&self.title, win, capture)?;
        let mut items = Vec::with_capacity(source.buffers.len());
        for buffer in source.buffers {
            let life = self.title.title_life(win.epoch, buffer.object, buffer.stamp_generation).map_err(named)?;
            // A producer that did not write every entry since the construction authorizes nothing: refused by the
            // title's own name (the record would refuse it too, by a nearby one).
            life.history.map_err(named)?;
            let construction = dp::Construction {
                object: buffer.object, id: buffer.id, stamp_generation: buffer.stamp_generation,
                route_generation: buffer.route_generation, producer: life.producer,
            };
            items.push((dp::Lifetime {
                construction, bounds: buffer.bounds, cursor: buffer.cursor, accepted: buffer.accepted, first_use: buffer.first_use,
                lifecycle: buffer.lifecycle, producer_history: Ok(()), storage: 0,
            }, buffer.storage));
        }
        Ok(Lives { accepted: source.accepted, root_draw_ordinal: source.root_draw_ordinal, handover: source.handover, items })
    }

    fn emit(&self, epoch: u64, construction: dp::Construction, address: u64, words: &[u32]) -> Check<OwnedEmit> {
        self.title.emit_receipt(epoch, construction.object, construction.stamp_generation, address, words).map_err(named)
    }

    // The pair window is C2-W's own (`window_of`, from the capture's game reads) and so are a draw's writes
    // (`whole_facts::draw_writes`). 7B has no prior-writes or memory-write facts to give: the names `Unwired` gave stay.
    fn pair_window(&self, at: dp::Occurrence, table: u64, count: u32, site: &WindowSite<'_>) -> Option<WindowFacts> {
        window_of(at, table, count, site)
    }

    fn setter(&self, epoch: u64, construction: dp::Construction, block: u64, index: u32) -> Check<SetterFacts> {
        self.title.setter_receipt(epoch, construction.object, construction.stamp_generation, block, index).map_err(named)
    }

    fn prior_writes(&self) -> DpCheck<Vec<dp::Write>> { Unwired.prior_writes() }
    fn draw_writes(&self, _: &DrawKey, at: dp::Occurrence, site: &DrawSite<'_>) -> Check<Vec<dp::Write>> { super::whole_facts::draw_writes(at, site) }
    fn memory_writes(&self, at: dp::Occurrence) -> DpCheck<Vec<dp::Write>> { Unwired.memory_writes(at) }

    fn bind_credit(&self, record: &Arc<dp::Record>) -> Check<Option<Box<dyn Credit>>> { self.life.credit(&self.title, record) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::whole_inputs::tests as fx;
    use crate::hle::libs::agc::pm4_hdr;
    use std::{cell::RefCell, collections::HashMap};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Call {
        Life(u64, u64, u64),
        Emit(u64, u64, u64, u64),
        Setter(u64, u64, u64, u64, u32),
        Construction(u64, u64, u64, u64),
        Child(u64, u64, u32),
        Credit(u64),
    }

    /// The root's accepted words start here in the fake title side.
    const ROOT_START: u64 = 0x1000;
    /// The fake root command buffer object (its header words are at this address).
    const ROOT_CB: u64 = 0x400;

    /// A title side that records its calls and answers from its fields.
    struct Fake {
        calls: RefCell<Vec<Call>>,
        life: Result<(u64, Result<(), StampRefusal>), StampRefusal>,
        emit: Result<(), StampRefusal>,
        setter: Result<(), StampRefusal>,
        construction: Result<(), StampRefusal>,
        /// The first word of the accepted entry the root reports.
        accepted_start: u64,
        /// The child refusals by target (a target not listed is proven).
        children: HashMap<u64, StampRefusal>,
        bind: Result<(), StampRefusal>,
        credit: Calls,
    }

    impl Fake {
        fn ok() -> Self {
            Self { calls: RefCell::default(), life: Ok((fx::CB.producer, Ok(()))), emit: Ok(()), setter: Ok(()), construction: Ok(()),
                accepted_start: ROOT_START, children: HashMap::new(), bind: Ok(()), credit: Calls::default() }
        }
    }

    /// The calls a fake credit was asked, shared with the test (the credit is `Send + Sync`).
    #[derive(Clone, Default)]
    struct Calls(Arc<parking_lot::Mutex<Vec<CreditCall>>>);

    impl Calls {
        fn borrow(&self) -> parking_lot::MutexGuard<'_, Vec<CreditCall>> { self.0.lock() }
        fn borrow_mut(&self) -> parking_lot::MutexGuard<'_, Vec<CreditCall>> { self.0.lock() }
    }

    /// What a fake credit was asked, in order.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum CreditCall {
        Commit,
        At(u64, u64),
        Precheck(u64, u64),
        Withdraw(&'static str),
    }

    /// A credit that records its calls and answers `at` from a table (a draw not listed gives bits 1).
    struct FakeCredit {
        calls: Calls,
        commits: bool,
        at: HashMap<u64, Result<u8, &'static str>>,
    }

    impl FakeCredit {
        fn new(commits: bool) -> (Self, Calls) {
            let calls = Calls::default();
            (Self { calls: calls.clone(), commits, at: HashMap::new() }, calls)
        }
    }

    impl Credit for FakeCredit {
        fn at(&self, draw: u64, map_gen: u64) -> Result<u8, &'static str> {
            self.calls.borrow_mut().push(CreditCall::At(draw, map_gen));
            self.at.get(&draw).copied().unwrap_or(Ok(1))
        }
        fn precheck(&self, draw: u64, map_gen: u64) -> Result<(), &'static str> {
            self.calls.borrow_mut().push(CreditCall::Precheck(draw, map_gen));
            Ok(())
        }
        fn commit(&self) -> bool { self.calls.borrow_mut().push(CreditCall::Commit); self.commits }
        fn withdraw(&self, reason: &'static str) { self.calls.borrow_mut().push(CreditCall::Withdraw(reason)); }
    }

    impl TitleSide for Fake {
        fn title_life(&self, epoch: u64, cb: u64, generation: u64) -> Result<TitleLife, StampRefusal> {
            self.calls.borrow_mut().push(Call::Life(epoch, cb, generation));
            self.life.map(|(producer, history)| TitleLife { producer, history })
        }

        fn emit_receipt(&self, epoch: u64, cb: u64, generation: u64, address: u64, fetched: &[u32]) -> Result<OwnedEmit, StampRefusal> {
            self.calls.borrow_mut().push(Call::Emit(epoch, cb, generation, address));
            self.emit.map(|()| OwnedEmit { producer: fx::CB.producer, invocation: 5, site: 1, destination: address, words: fetched.into() })
        }

        fn setter_receipt(&self, epoch: u64, cb: u64, generation: u64, block: u64, index: u32) -> Result<SetterFacts, StampRefusal> {
            self.calls.borrow_mut().push(Call::Setter(epoch, cb, generation, block, index));
            let pair = fx::pairs()[index as usize];
            self.setter.map(|()| SetterFacts {
                producer: fx::CB.producer, encoder: fx::ENCODER, encoder_cb: cb, invocation: 8, site: 19, index, table: fx::TABLE,
                map_gen: fx::MAP_GEN, pair_address: fx::TABLE + 8 * u64::from(index), committed_pair: pair,
                count_address: block + 12, committed_count: index + 1, cached_address: fx::ENCODER + 0xfc, cached_word: pair[1], data_cb: 0, data_begin: 0, data_end: 0,
            })
        }

        fn title_construction(&self, epoch: u64, cb: u64, begin: u64, end: u64, accepted: dp::Accepted) -> Result<TitleConstruction, StampRefusal> {
            self.calls.borrow_mut().push(Call::Construction(epoch, cb, begin, end));
            self.construction.map(|()| TitleConstruction {
                stamp_generation: fx::CB.stamp_generation, bounds: begin..end, accepted: self.accepted_start..ROOT_START + 0x100,
                first_use: accepted, storage: fx::STREAM,
            })
        }

        fn title_child(&self, epoch: u64, target: u64, dwords: u32, root: &TitleConstruction) -> Result<TitleChild, StampRefusal> {
            self.calls.borrow_mut().push(Call::Child(epoch, target, dwords));
            assert_eq!(root.stamp_generation, fx::CB.stamp_generation, "the child is asked under the root");
            match self.children.get(&target) {
                Some(refusal) => Err(*refusal),
                None => Ok(TitleChild { cb: target >> 4, stamp_generation: 40 + (target >> 12), bounds: target..target + 0x100, storage: root.storage }),
            }
        }

        fn bind_credit(&self, epoch: u64, record: &Arc<dp::Record>, root: &TitleConstruction) -> Result<Box<dyn Credit>, StampRefusal> {
            self.calls.borrow_mut().push(Call::Credit(epoch));
            assert_eq!(record.accepted().epoch, epoch);
            assert_eq!(root.stamp_generation, fx::CB.stamp_generation, "the credit is over the root the lifetimes proved");
            self.bind.map(|()| Box::new(FakeCredit { calls: self.credit.clone(), commits: true, at: HashMap::new() }) as Box<dyn Credit>)
        }
    }

    /// A source with one buffer, the pass's root.
    struct Source;

    impl LifeSource for Source {
        fn lives(&self, _: &dyn TitleSide, win: &SealWindow, _: &SpotPassCapture) -> Check<SourceLives> {
            let range = fx::ROOT..win.close;
            Ok(SourceLives {
                accepted: fx::ACCEPTED, root_draw_ordinal: 0, handover: None,
                buffers: vec![BufferFacts {
                    object: fx::CB.object, id: fx::CB.id, stamp_generation: fx::CB.stamp_generation, route_generation: fx::CB.route_generation,
                    bounds: range.clone(), cursor: range.end, accepted: range, first_use: fx::ACCEPTED,
                    lifecycle: Box::new([dp::Lifecycle::Construct]), storage: fx::STREAM,
                }],
            })
        }
    }

    fn live(title: Fake) -> Live<Fake, Source> { Live { title, life: Source } }

    /// Every stamp refusal the three calls can give, each with its own name.
    const REFUSALS: [(StampRefusal, &str); 8] = [
        (StampRefusal::Unapplied, "clip_stamp_unapplied"), (StampRefusal::Grown, "clip_stamp_grown"),
        (StampRefusal::SharedWriter, "clip_stamp_shared_writer"), (StampRefusal::UnmappedEntry, "clip_stamp_unmapped_entry"),
        (StampRefusal::SwSecondaryClipWrite, "sw_secondary_clip_write"), (StampRefusal::BlockCount, "clip_stamp_block_count"),
        (StampRefusal::PairUnreceipted, "clip_pair_unreceipted"), (StampRefusal::ReceiptOverflow, "clip_stamp_receipt_overflow"),
    ];

    #[test]
    fn the_lifetimes_come_from_title_life_at_the_buffers_own_cb_and_generation() {
        let producers = live(Fake::ok());
        let lives = producers.lifetimes(&fx::window(), &fx::capture()).ok().expect("a proved history gives the lifetime");
        assert_eq!(*producers.title.calls.borrow(), vec![Call::Life(fx::ACCEPTED.epoch, fx::CB.object, fx::CB.stamp_generation)]);
        assert_eq!(lives.items.len(), 1);
        let (life, storage) = &lives.items[0];
        assert_eq!(life.construction, fx::CB);
        assert_eq!((life.producer_history, *storage), (Ok(()), fx::STREAM));
        // The producer is the title's, not the capture's: a different one is the record's to refuse (`Identity`).
        let other = live(Fake { life: Ok((fx::CB.producer + 1, Ok(()))), ..Fake::ok() });
        assert_eq!(other.lifetimes(&fx::window(), &fx::capture()).ok().map(|l| l.items[0].0.construction.producer), Some(fx::CB.producer + 1));
    }

    #[test]
    fn a_refusal_of_title_life_or_its_history_is_given_by_its_own_name() {
        for (refusal, name) in REFUSALS {
            let call = live(Fake { life: Err(refusal), ..Fake::ok() }).lifetimes(&fx::window(), &fx::capture());
            assert_eq!(call.err().map(Why::name), Some(name));
            let history = live(Fake { life: Ok((fx::CB.producer, Err(refusal))), ..Fake::ok() }).lifetimes(&fx::window(), &fx::capture());
            assert_eq!(history.err().map(Why::name), Some(name));
        }
        // No source of the buffers' identity (production today): the missing history.
        let none = Live { title: Fake::ok(), life: NoSource };
        assert_eq!(none.lifetimes(&fx::window(), &fx::capture()).err().map(Why::name), Some("clip_stamp_unmapped_entry"));
        assert!(none.title.calls.borrow().is_empty(), "no buffer, no title call");
    }

    #[test]
    fn an_emit_is_asked_at_the_packets_own_address_and_refuses_by_name() {
        let producers = live(Fake::ok());
        let words = [1u32, 2, 3];
        let receipt = producers.emit(fx::ACCEPTED.epoch, fx::CB, fx::ROOT + 16, &words).ok().expect("an emit receipt");
        assert_eq!(*producers.title.calls.borrow(), vec![Call::Emit(fx::ACCEPTED.epoch, fx::CB.object, fx::CB.stamp_generation, fx::ROOT + 16)]);
        assert_eq!((receipt.destination, &*receipt.words), (fx::ROOT + 16, &words[..]));
        for (refusal, name) in REFUSALS {
            let call = live(Fake { emit: Err(refusal), ..Fake::ok() }).emit(fx::ACCEPTED.epoch, fx::CB, fx::ROOT, &words);
            assert_eq!(call.err().map(Why::name), Some(name));
        }
    }

    #[test]
    fn a_setter_is_asked_by_block_and_pair_index_and_refuses_by_name() {
        let producers = live(Fake::ok());
        let hook = producers.setter(fx::ACCEPTED.epoch, fx::CB, fx::ROOT, 6).ok().expect("a hook");
        assert_eq!(*producers.title.calls.borrow(), vec![Call::Setter(fx::ACCEPTED.epoch, fx::CB.object, fx::CB.stamp_generation, fx::ROOT, 6)]);
        assert_eq!((hook.index, hook.table, hook.map_gen, hook.count_address), (6, fx::TABLE, fx::MAP_GEN, fx::ROOT + 12));
        for (refusal, name) in REFUSALS {
            let call = live(Fake { setter: Err(refusal), ..Fake::ok() }).setter(fx::ACCEPTED.epoch, fx::CB, fx::ROOT, 6);
            assert_eq!(call.err().map(Why::name), Some(name));
        }
    }

    /// `Live`, with the one producer 7B has none of (the pair window) answered as the proved fixture answers it.
    struct Windowed<'a>(&'a Live<Fake, Source>);

    impl Producers for Windowed<'_> {
        fn lifetimes(&self, win: &SealWindow, capture: &SpotPassCapture) -> Check<Lives> { self.0.lifetimes(win, capture) }
        fn emit(&self, epoch: u64, c: dp::Construction, address: u64, words: &[u32]) -> Check<OwnedEmit> { self.0.emit(epoch, c, address, words) }
        fn pair_window(&self, at: dp::Occurrence, table: u64, count: u32, site: &WindowSite<'_>) -> Option<WindowFacts> { fx::proved().pair_window(at, table, count, site) }
        fn setter(&self, epoch: u64, c: dp::Construction, block: u64, index: u32) -> Check<SetterFacts> { self.0.setter(epoch, c, block, index) }
        fn prior_writes(&self) -> DpCheck<Vec<dp::Write>> { Ok(Vec::new()) }
        fn draw_writes(&self, _: &DrawKey, _: dp::Occurrence, _: &DrawSite<'_>) -> Check<Vec<dp::Write>> { Ok(Vec::new()) }
        fn memory_writes(&self, _: dp::Occurrence) -> DpCheck<Vec<dp::Write>> { Ok(Vec::new()) }
    }

    #[test]
    fn the_whole_walk_feeds_the_three_calls_and_takes_the_hooks_table_for_h4() {
        // Through `prewalk`: the lifetime from title_life, every fetched packet an emit receipt, the clip pair its hook.
        let memory = fx::Memory::new();
        let producers = live(Fake::ok());
        let inputs = super::super::whole_inputs::prewalk(&fx::window(), fx::capture(), &Windowed(&producers), fx::ACCEPTED, &|a| memory.read(a), fx::MAP_GEN)
            .ok().expect("the proved pass walks over the feed");
        // The calls were made in walk order.
        let epoch = fx::ACCEPTED.epoch;
        assert_eq!(*producers.title.calls.borrow(), vec![
            Call::Life(epoch, fx::CB.object, fx::CB.stamp_generation),
            Call::Emit(epoch, fx::CB.object, fx::CB.stamp_generation, fx::ROOT),
            Call::Setter(epoch, fx::CB.object, fx::CB.stamp_generation, fx::ROOT, 6),
            Call::Emit(epoch, fx::CB.object, fx::CB.stamp_generation, fx::ROOT + 16),
        ]);
        assert_eq!(inputs.record.blocks()[0].generation, Storage { allocation: fx::TABLE, generation: fx::MAP_GEN, mapping: fx::STREAM.mapping, version: 1 });
    }

    // ----- round 9: the pair window from the capture's own reads (`window_of`) -----

    fn at(buffer: usize, depth: u8) -> dp::Occurrence { dp::Occurrence { ordinal: 0, buffer, packet: fx::ROOT, callers: [0; PATH], depth } }

    fn table_words() -> Vec<u32> { fx::pairs().iter().flatten().copied().collect() }

    fn facts(window: Option<WindowFacts>) -> Option<(Range<u64>, bool, dp::PairScope)> {
        window.map(|w| (w.data_bounds, w.opened_before_setup, w.scope))
    }

    /// The window of the load at the root (seven pairs at the fixture's table), for a capture whose viewport slice is
    /// the fixture's, `edit`ed, emitted by the pass or (`skipped`) inherited; the setup began after the load's header.
    fn window_with(edit: impl FnOnce(&mut PairSlice), skipped: bool) -> Option<WindowFacts> {
        let mut slice = fx::slice();
        edit(&mut slice);
        let capture = fx::capture_of(slice, skipped, Vec::new());
        window_of(at(0, 0), fx::TABLE, 7, &WindowSite { capture: &capture, setup_cursor: fx::ROOT + 16, packet: &fx::header(7), words: &table_words() })
    }

    #[test]
    fn a_pass_append_to_the_load_proves_its_window_as_pass_scope_and_the_data_buffers_bounds() {
        let wanted = Some((fx::TABLE..fx::TABLE + 56, true, dp::PairScope::Pass));
        assert_eq!(facts(window_with(|_| (), false)), wanted);
        // The window is the data buffer's own bounds as the game read them, not the table's.
        let wide = [fx::TABLE - 0x100, fx::TABLE + 0x200, fx::TABLE - 8];
        assert_eq!(facts(window_with(|s| s.data_bounds = wide, false)), Some((fx::TABLE - 0x100..fx::TABLE + 0x200, true, dp::PairScope::Pass)));
        // A load opened inside the pass (its header at or after the setup cursor) was not opened before the setup.
        let capture = fx::capture_of(fx::slice(), false, Vec::new());
        let inside = WindowSite { capture: &capture, setup_cursor: fx::ROOT, packet: &fx::header(7), words: &table_words() };
        assert_eq!(facts(window_of(at(0, 0), fx::TABLE, 7, &inside)), Some((fx::TABLE..fx::TABLE + 56, false, dp::PairScope::Pass)));
        // The depth table's append to the same block agrees with the viewport's: still proven; one for another block is no
        // part of this window; one that disagrees (another data buffer, other bounds, another word) is none.
        let with_depth = |edit: &dyn Fn(&mut PairSlice)| {
            let mut depth = PairSlice { first_pair: 6, position: fx::TABLE + 48, pairs: Box::new([[0x204, 1 << 26]]), ..fx::slice() };
            edit(&mut depth);
            let mut capture = Arc::try_unwrap(fx::capture_of(fx::slice(), false, Vec::new())).ok().expect("one owner");
            capture.depth = Some(DepthBranch::Owner { depth: Some(depth), companion: None });
            window_of(at(0, 0), fx::TABLE, 7, &WindowSite { capture: &capture, setup_cursor: fx::ROOT + 16, packet: &fx::header(7), words: &table_words() })
        };
        assert_eq!(facts(with_depth(&|_| ())), wanted);
        assert_eq!(facts(with_depth(&|d| d.block = fx::ROOT + 0x80)), wanted);
        assert!(with_depth(&|d| d.data_cb = 0x6008).is_none());
        assert!(with_depth(&|d| d.data_bounds = [fx::TABLE, fx::TABLE + 64, fx::TABLE]).is_none());
        assert!(with_depth(&|d| d.pairs[0][1] ^= 1).is_none());
    }

    #[test]
    fn a_window_the_captures_reads_do_not_prove_is_none() {
        let none = |name: &str, edit: &dyn Fn(&mut PairSlice)| assert!(window_with(|s| edit(s), false).is_none(), "{name}");
        // No append of the pass to this block, or one that is not the load's: the header, the table, the count.
        none("block elsewhere", &|s| s.block = fx::ROOT + 0x40);
        none("table at append", &|s| s.table_at_append = fx::TABLE + 8);
        none("header opcode", &|s| s.header_at_append[0] ^= 1);
        none("header table", &|s| s.header_at_append[2] = 1);
        none("count above the load's", &|s| s.header_at_append[3] = 8);
        // The data buffer's window: the table must be inside it, aligned, past the back cursor.
        none("window starts after the table", &|s| s.data_bounds = [fx::TABLE + 8, fx::TABLE + 56, fx::TABLE + 8]);
        none("window ends before the table's end", &|s| s.data_bounds = [fx::TABLE, fx::TABLE + 48, fx::TABLE]);
        none("back cursor past the table", &|s| s.data_bounds = [fx::TABLE, fx::TABLE + 56, fx::TABLE + 8]);
        none("unaligned window", &|s| s.data_bounds = [fx::TABLE, fx::TABLE + 57, fx::TABLE]);
        none("no window start", &|s| s.data_bounds = [0, fx::TABLE + 56, 0]);
        // The slice's place in the table and its words against the copy.
        none("position", &|s| s.position = fx::TABLE + 8);
        none("first pair past the count", &|s| s.first_pair = 2);
        none("a word differs", &|s| s.pairs[0][1] ^= 1);
        // The append's front cursor against the setup cursor: a pass append before it, or one with an equal cursor that
        // is inherited, cannot be told from the other order.
        none("pass append before the setup", &|s| s.front_cursor = fx::ROOT + 8);
        assert!(window_with(|_| (), true).is_none(), "an inherited append at the setup cursor");
        assert!(window_with(|s| s.front_cursor = fx::ROOT + 32, true).is_none(), "an inherited append after it");
        // The load itself: the root buffer only, a count above zero, the header's own count and table, the copied words.
        let capture = fx::capture_of(fx::slice(), false, Vec::new());
        let words = table_words();
        let site = |packet: &[u32], words: &[u32]| window_of(at(0, 0), fx::TABLE, 7, &WindowSite { capture: &capture, setup_cursor: fx::ROOT + 16, packet, words });
        assert!(site(&fx::header(7), &words).is_some());
        assert!(site(&fx::header(6), &words).is_none(), "the packet's count is not the load's");
        assert!(site(&fx::header(7), &words[..12]).is_none(), "the copy is not the table");
        assert!(site(&fx::header(7)[..3], &words).is_none(), "not a four-word packet");
        let moved = [fx::header(7)[0], fx::TABLE as u32 + 8, 0, 7];
        assert!(site(&moved, &words).is_none(), "the table is not the packet's");
        let site_at = |at: dp::Occurrence, table: u64, count: u32| window_of(at, table, count, &WindowSite { capture: &capture, setup_cursor: fx::ROOT + 16,
            packet: &[fx::header(7)[0], table as u32, 0, count], words: &words[..2 * count as usize] });
        assert!(site_at(at(0, 0), fx::TABLE, 7).is_some());
        assert!(site_at(at(1, 0), fx::TABLE, 7).is_none(), "a child buffer");
        assert!(site_at(at(0, 1), fx::TABLE, 7).is_none(), "below the root");
        assert!(site_at(at(0, 0), fx::TABLE, 0).is_none(), "no pairs");
        assert!(site_at(at(0, 0), fx::TABLE, 6).is_none(), "a count the append's header does not fit");
    }

    #[test]
    fn an_inherited_append_proves_a_prefix_window_only_while_it_is_the_last_append() {
        // The viewport a skipped emit inherits was appended before the pass opened; the load's count is its header's.
        let prefix = |s: &mut PairSlice| s.front_cursor = fx::ROOT + 8;
        assert_eq!(facts(window_with(prefix, true)), Some((fx::TABLE..fx::TABLE + 56, true, dp::PairScope::Prefix)));
        // Something was appended after it (the load holds more pairs than that header): not known, none.
        assert!(window_with(|s| { prefix(s); s.header_at_append[3] = 6; }, true).is_none());
        // `Shared` is never produced.
        for skipped in [false, true] {
            assert_ne!(facts(window_with(prefix, skipped)).map(|(_, _, scope)| scope), Some(dp::PairScope::Shared));
        }
    }

    /// `Live` as the bind runs it, but for the facts 7B and the owner still owe (prior and memory writes are given as
    /// proven, a draw's writes are empty): its pair window is `Live`'s own, from the capture.
    struct Honest<'a>(&'a Live<Fake, Source>);

    impl Producers for Honest<'_> {
        fn lifetimes(&self, win: &SealWindow, capture: &SpotPassCapture) -> Check<Lives> { self.0.lifetimes(win, capture) }
        fn emit(&self, epoch: u64, c: dp::Construction, address: u64, words: &[u32]) -> Check<OwnedEmit> { self.0.emit(epoch, c, address, words) }
        fn pair_window(&self, at: dp::Occurrence, table: u64, count: u32, site: &WindowSite<'_>) -> Option<WindowFacts> { self.0.pair_window(at, table, count, site) }
        fn setter(&self, epoch: u64, c: dp::Construction, block: u64, index: u32) -> Check<SetterFacts> { self.0.setter(epoch, c, block, index) }
        fn prior_writes(&self) -> DpCheck<Vec<dp::Write>> { Ok(Vec::new()) }
        fn draw_writes(&self, _: &DrawKey, _: dp::Occurrence, _: &DrawSite<'_>) -> Check<Vec<dp::Write>> { Ok(Vec::new()) }
        fn memory_writes(&self, _: dp::Occurrence) -> DpCheck<Vec<dp::Write>> { Ok(Vec::new()) }
    }

    #[test]
    fn the_walk_over_live_takes_its_window_from_the_capture_and_refuses_the_block_window_when_it_is_not_proven() {
        let memory = fx::Memory::new();
        let producers = live(Fake::ok());
        let walk = |capture: Arc<SpotPassCapture>| super::super::whole_inputs::prewalk(&fx::window(), capture, &Honest(&producers), fx::ACCEPTED,
            &|a| memory.read(a), fx::MAP_GEN);
        let inputs = walk(fx::capture()).ok().expect("the proven window walks");
        let window = &inputs.record.blocks()[0].window;
        assert_eq!((window.data_bounds.clone(), window.opened_before_setup, window.scope, window.committed_count),
            (fx::TABLE..fx::TABLE + 56, true, dp::PairScope::Pass, 7));
        // A data window that does not reach the table's end: the walk refuses by the existing name.
        let short = fx::capture_of(PairSlice { data_bounds: [fx::TABLE, fx::TABLE + 48, fx::TABLE], ..fx::slice() }, false, Vec::new());
        assert_eq!(walk(short).err(), Some("clip_stamp_block_window"));
        // The same capture as an inherited append at the setup cursor: not proven.
        assert_eq!(walk(fx::capture_of(fx::slice(), true, Vec::new())).err(), Some("clip_stamp_block_window"));
        // The unwired window is still none (the producers without a capture's reads).
        assert!(Unwired.pair_window(at(0, 0), fx::TABLE, 7, &WindowSite { capture: &fx::capture(), setup_cursor: fx::ROOT + 16,
            packet: &fx::header(7), words: &table_words() }).is_none());
    }

    // ----- SevenLives: the root, the children, the credit -----

    fn put(words: &mut HashMap<u64, u32>, at: u64, data: &[u32]) {
        for (i, word) in data.iter().enumerate() { words.insert(at + 4 * i as u64, *word); }
    }

    fn head(begin: u64, end: u64, cursor: u64) -> Vec<u32> {
        [begin, end, cursor, cursor].iter().flat_map(|q| [*q as u32, (*q >> 32) as u32]).collect()
    }

    fn call(target: u64, dwords: u32, chain: bool) -> [u32; 4] {
        [pm4_hdr(op::INDIRECT_BUFFER, 3, false), target as u32, (target >> 32) as u32, dwords | if chain { 1 << 20 } else { 0 }]
    }

    const FILLER: u32 = 0x8000_0000;

    /// Guest words: the root cb's header, its window (a call to 0x8000, four fillers), the child at 0x8000 that calls the
    /// one at 0x9000, and the children's cb headers (at `target >> 4`, where the fake title puts their cb).
    fn guest() -> HashMap<u64, u32> {
        let mut words = HashMap::new();
        put(&mut words, ROOT_CB, &head(0x1000, 0x2000, 0x1100));
        put(&mut words, 0x800, &head(0x8000, 0x8100, 0x8010));
        put(&mut words, 0x900, &head(0x9000, 0x9100, 0x9008));
        put(&mut words, 0x1000, &call(0x8000, 4, false));
        put(&mut words, 0x1010, &[FILLER; 4]);
        put(&mut words, 0x8000, &call(0x9000, 2, false));
        put(&mut words, 0x9000, &[FILLER; 2]);
        words
    }

    fn window() -> SealWindow { SealWindow { cb: ROOT_CB, bind: 0x1000, close: 0x1020, ..fx::window() } }

    fn capture() -> SpotPassCapture {
        let mut capture = Arc::try_unwrap(fx::capture()).ok().expect("one owner");
        capture.identity.cb = ROOT_CB;
        capture
    }

    // Tests that call these lifetimes hold the whole-pass test group because
    // SevenLives updates the process-wide before-bind counters.
    fn lives_over<'a>(read: &'a dyn Fn(u64) -> Option<u32>) -> SevenLives<'a> {
        SevenLives { route: |_, cb| Some(cb + 1000), ..SevenLives::new(fx::ACCEPTED, read) }
    }

    #[test]
    fn the_lifetimes_ask_the_title_for_the_root_then_each_child_depth_first() {
        let _whole = crate::mem::test_state::whole();
        let memory = guest();
        let read = |at: u64| memory.get(&at).copied();
        let fake = Fake::ok();
        let lives = lives_over(&read);
        let got = lives.lives(&fake, &window(), &capture()).ok().expect("a proved root and two children");
        let epoch = fx::ACCEPTED.epoch;
        assert_eq!(*fake.calls.borrow(), vec![
            Call::Construction(epoch, ROOT_CB, 0x1000, 0x2000), Call::Child(epoch, 0x8000, 4), Call::Child(epoch, 0x9000, 2),
        ]);
        assert_eq!((got.accepted, got.root_draw_ordinal, got.handover.is_some()), (fx::ACCEPTED, 0, false));
        assert_eq!(got.buffers.iter().map(|b| (b.object, b.route_generation, b.cursor)).collect::<Vec<_>>(), vec![
            (ROOT_CB, fx::CB.route_generation, 0x1100), (0x800, 0x800 + 1000, 0x8010), (0x900, 0x900 + 1000, 0x9008),
        ]);
        assert_eq!(got.buffers.iter().map(|b| b.accepted.clone()).collect::<Vec<_>>(), vec![0x1000..0x1100, 0x8000..0x8010, 0x9000..0x9008]);
        assert!(got.buffers.iter().all(|b| b.first_use == fx::ACCEPTED && *b.lifecycle == [dp::Lifecycle::Construct]));
        assert_eq!(got.buffers[0].stamp_generation, fx::CB.stamp_generation);
        // A second call of the same child lists it once.
        let mut twice = guest();
        put(&mut twice, 0x1010, &call(0x8000, 4, false));
        let read = |at: u64| twice.get(&at).copied();
        let fake = Fake::ok();
        let got = lives_over(&read).lives(&fake, &window(), &capture()).ok().expect("one child listed once");
        assert_eq!(got.buffers.len(), 3);
        assert_eq!(fake.calls.borrow().iter().filter(|c| matches!(c, Call::Child(..))).count(), 2);
    }

    #[test]
    fn every_unproven_fact_of_the_lifetimes_refuses_by_a_name_and_asks_nothing_further() {
        let _whole = crate::mem::test_state::whole();
        let memory = guest();
        let read = |at: u64| memory.get(&at).copied();
        let name_of = |lives: &SevenLives<'_>, fake: &Fake, win: &SealWindow, capture: &SpotPassCapture| {
            lives.lives(fake, win, capture).err().map(Why::name)
        };
        // The root's refusal is the title's own, before any child is asked.
        let fake = Fake { construction: Err(StampRefusal::Grown), ..Fake::ok() };
        assert_eq!(name_of(&lives_over(&read), &fake, &window(), &capture()), Some("clip_stamp_grown"));
        assert_eq!(fake.calls.borrow().len(), 1);
        // A child's refusal is the title's own too, and the walk stops at it.
        let fake = Fake { children: HashMap::from([(0x9000, StampRefusal::SharedWriter)]), ..Fake::ok() };
        assert_eq!(name_of(&lives_over(&read), &fake, &window(), &capture()), Some("clip_stamp_shared_writer"));
        assert_eq!(fake.calls.borrow().len(), 3);
        // An unreadable header, or one that is not a header: no title call at all.
        let blind = |at: u64| if at == ROOT_CB { None } else { memory.get(&at).copied() };
        let fake = Fake::ok();
        assert_eq!(name_of(&lives_over(&blind), &fake, &window(), &capture()), Some(name::BOUNDS));
        let mut bad = guest();
        put(&mut bad, ROOT_CB, &head(0x1000, 0x2000, 0x3000));
        let read_bad = |at: u64| bad.get(&at).copied();
        assert_eq!(name_of(&lives_over(&read_bad), &fake, &window(), &capture()), Some(name::BOUNDS));
        assert!(fake.calls.borrow().is_empty());
        // A child whose header is not the bounds the title gave, one with no order book generation, one cut short.
        let mut other = guest();
        put(&mut other, 0x800, &head(0x8010, 0x8100, 0x8010));
        let read_other = |at: u64| other.get(&at).copied();
        assert_eq!(name_of(&lives_over(&read_other), &Fake::ok(), &window(), &capture()), Some(name::CHILD));
        let unrouted = SevenLives { route: |_, _| None, ..SevenLives::new(fx::ACCEPTED, &read) };
        assert_eq!(name_of(&unrouted, &Fake::ok(), &window(), &capture()), Some(name::CHILD));
        let mut cut = guest();
        cut.remove(&0x800c);
        let read_cut = |at: u64| cut.get(&at).copied();
        assert_eq!(name_of(&lives_over(&read_cut), &Fake::ok(), &window(), &capture()), Some(name::CHILD));
        // Another window's cb, an accepted entry of another epoch, and a capture with no generation.
        let elsewhere = SealWindow { cb: ROOT_CB + 8, ..window() };
        assert_eq!(name_of(&lives_over(&read), &Fake::ok(), &elsewhere, &capture()), Some("clip_stamp_unmapped_entry"));
        let late = SevenLives::new(dp::Accepted { epoch: 99, ..fx::ACCEPTED }, &read);
        assert_eq!(name_of(&late, &Fake::ok(), &window(), &capture()), Some("clip_stamp_unmapped_entry"));
        let mut ungenerated = capture();
        ungenerated.identity.generation = None;
        assert_eq!(name_of(&lives_over(&read), &Fake::ok(), &window(), &ungenerated), Some("clip_stamp_unmapped_entry"));
    }

    #[test]
    fn the_roots_draw_ordinal_is_counted_from_the_accepted_words_or_refused() {
        let _whole = crate::mem::test_state::whole();
        let at = |memory: &HashMap<u64, u32>, from: u64, to: u64| draws_before(&|a| memory.get(&a).copied(), from, to);
        let mut words = HashMap::new();
        let draw = [pm4_hdr(op::DRAW_INDEX_AUTO, 2, false), 3, 2];
        put(&mut words, 0x1000, &draw);
        put(&mut words, 0x100c, &[pm4_hdr(op::DISPATCH_DIRECT, 3, false), 1, 1, 1]);
        put(&mut words, 0x101c, &[FILLER]);
        put(&mut words, 0x1020, &[pm4_hdr(op::NOP, 1, false), 0]);
        assert_eq!(at(&words, 0x1000, 0x1028), Some(2));
        assert_eq!((at(&words, 0x1000, 0x1000), at(&words, 0x101c, 0x1028)), (Some(0), Some(0)));
        // A range that ends inside a packet, or holds an unreadable word.
        assert_eq!((at(&words, 0x1000, 0x1008), at(&words, 0x1000, 0x1030)), (None, None));
        // Anything that can hide a draw: an indirect call, an indirect draw, a predicate, a branch, an unknown header.
        for hiding in [
            call(0x8000, 4, false).to_vec(), vec![pm4_hdr(op::DRAW_INDIRECT, 3, false), 0, 0, 0],
            vec![pm4_hdr(op::DRAW_INDEX_AUTO, 2, false) | 1, 3, 2], vec![pm4_hdr(op::COND_EXEC, 3, false), 0, 0, 0],
            vec![pm4_hdr(op::WAIT_REG_MEM, 6, false), 0, 0, 0, 0, 0, 0], vec![0x1234_5678],
        ] {
            let mut memory = words.clone();
            put(&mut memory, 0x1000, &hiding);
            let end = 0x1000 + 4 * hiding.len() as u64;
            assert_eq!(at(&memory, 0x1000, end), None, "{hiding:x?}");
        }
        // Through the lifetimes: a draw ahead of the pass in the accepted words is the root's ordinal, a hidden one refuses.
        let mut memory = guest();
        put(&mut memory, 0x0ff4, &draw);
        put(&mut memory, 0x1000, &call(0x8000, 4, false));
        let (win, read) = (SealWindow { bind: 0x1000, ..window() }, |a: u64| memory.get(&a).copied());
        let fake = Fake { accepted_start: 0x0ff4, ..Fake::ok() };
        let got = lives_over(&read).lives(&fake, &win, &capture()).ok().expect("one draw ahead of the pass");
        assert_eq!(got.root_draw_ordinal, 1);
        put(&mut memory, 0x0ff4, &call(0x7000, 4, false));
        let read = |a: u64| memory.get(&a).copied();
        assert_eq!(lives_over(&read).lives(&fake, &win, &capture()).err().map(Why::name), Some(name::ORDINAL));
    }

    #[test]
    fn a_chained_call_ends_the_buffer_and_a_malformed_one_is_not_listed() {
        let mut words = HashMap::new();
        put(&mut words, 0x1000, &call(0x8000, 4, true));
        put(&mut words, 0x1010, &call(0x9000, 2, false));
        assert_eq!(calls(&|a| words.get(&a).copied(), 0x1000, 0x1020), Some(vec![(0x8000, 4)]));
        put(&mut words, 0x1000, &call(0x8000, 4, false));
        assert_eq!(calls(&|a| words.get(&a).copied(), 0x1000, 0x1020), Some(vec![(0x8000, 4), (0x9000, 2)]));
        // An indirect buffer packet of the wrong length, and an unreadable word: no list.
        put(&mut words, 0x1000, &[pm4_hdr(op::INDIRECT_BUFFER, 2, false), 0x8000, 0]);
        assert_eq!(calls(&|a| words.get(&a).copied(), 0x1000, 0x100c), None);
        assert_eq!(calls(&|a| words.get(&a).copied(), 0x1000, 0x1030), None);
    }

    #[test]
    fn the_bind_credit_is_asked_over_the_root_the_lifetimes_made_and_never_before() {
        let _whole = crate::mem::test_state::whole();
        let memory = guest();
        let read = |at: u64| memory.get(&at).copied();
        let fake = Fake::ok();
        let lives = lives_over(&read);
        let record = fx::walk(&fx::proved(), &fx::Memory::new(), fx::MAP_GEN).ok().expect("the proved pass walks").record;
        // No root yet: refused by a name, and 7B is not asked.
        assert_eq!(lives.credit(&fake, &record).err(), Some(Why::Named(name::NO_ROOT)));
        assert!(fake.calls.borrow().is_empty());
        lives.lives(&fake, &window(), &capture()).ok().expect("lives");
        let credit = lives.credit(&fake, &record).ok().expect("the bind credit").expect("a credit");
        assert_eq!(fake.calls.borrow().last(), Some(&Call::Credit(fx::ACCEPTED.epoch)));
        assert!(credit.commit());
        assert_eq!(*fake.credit.borrow(), vec![CreditCall::Commit]);
        // 7B's refusal at the bind is the pass's, by its own name.
        let fake = Fake { bind: Err(StampRefusal::BlockWindow), ..Fake::ok() };
        let again = lives_over(&read);
        again.lives(&fake, &window(), &capture()).ok().expect("lives");
        assert_eq!(again.credit(&fake, &record).err().map(Why::name), Some(StampRefusal::BlockWindow.name()));
        // A source with no credit (the default) gives none.
        assert!(Source.credit(&fake, &record).ok().expect("no refusal").is_none());
    }

    #[test]
    fn a_registered_credit_forwards_the_precheck_and_an_ok_precheck_leaves_the_audit_to_ask_at_in_full() {
        let (credit, calls) = FakeCredit::new(true);
        let registered = Registered { credit, accepted: fx::ACCEPTED };
        assert_eq!(registered.precheck(0x40, 7), Ok(()));
        assert_eq!(*calls.borrow(), vec![CreditCall::Precheck(0x40, 7)]);
        // A precheck is no credit: the audit's own commit and `at` still run, for every draw.
        assert_eq!(audit(&registered, true, 7, &[(0x40, Ok(1))]), Ok(()));
        assert_eq!(*calls.borrow(), vec![CreditCall::Precheck(0x40, 7), CreditCall::Commit, CreditCall::At(0x40, 7)]);
    }

    /// The proved pass's producers, with a bind credit that sees the record when it is asked.
    struct Credited {
        inner: fx::Proved,
        asked: RefCell<Vec<(dp::Accepted, usize)>>,
        answer: Result<Calls, Why>,
    }

    impl Producers for Credited {
        fn lifetimes(&self, win: &SealWindow, capture: &SpotPassCapture) -> Check<Lives> { self.inner.lifetimes(win, capture) }
        fn emit(&self, epoch: u64, c: dp::Construction, address: u64, words: &[u32]) -> Check<OwnedEmit> { self.inner.emit(epoch, c, address, words) }
        fn pair_window(&self, at: dp::Occurrence, table: u64, count: u32, site: &WindowSite<'_>) -> Option<WindowFacts> { self.inner.pair_window(at, table, count, site) }
        fn setter(&self, epoch: u64, c: dp::Construction, block: u64, index: u32) -> Check<SetterFacts> { self.inner.setter(epoch, c, block, index) }
        fn prior_writes(&self) -> DpCheck<Vec<dp::Write>> { Ok(Vec::new()) }
        fn draw_writes(&self, _: &DrawKey, _: dp::Occurrence, _: &DrawSite<'_>) -> Check<Vec<dp::Write>> { Ok(Vec::new()) }
        fn memory_writes(&self, _: dp::Occurrence) -> DpCheck<Vec<dp::Write>> { Ok(Vec::new()) }
        fn bind_credit(&self, record: &Arc<dp::Record>) -> Check<Option<Box<dyn Credit>>> {
            self.asked.borrow_mut().push((record.accepted(), record.pass_draws().count()));
            match &self.answer {
                Ok(calls) => Ok(Some(Box::new(FakeCredit { calls: calls.clone(), commits: true, at: HashMap::new() }))),
                Err(why) => Err(*why),
            }
        }
    }

    #[test]
    fn the_prewalk_asks_for_the_credit_only_over_the_finished_record_and_a_refusal_refuses_the_pass() {
        let memory = fx::Memory::new();
        let calls = Calls::default();
        let producers = Credited { inner: fx::proved(), asked: RefCell::default(), answer: Ok(calls.clone()) };
        let inputs = fx::walk(&producers, &memory, fx::MAP_GEN).ok().expect("the proved pass walks");
        // Asked once, with the record complete (its one draw is in it), for the accepted entry.
        assert_eq!(*producers.asked.borrow(), vec![(fx::ACCEPTED, 1)]);
        let credit = inputs.credit.expect("the inputs carry the credit to the close");
        assert!(credit.commit() && calls.borrow().as_slice() == [CreditCall::Commit]);
        // A refusal of the credit refuses the whole bind by that name.
        let refused = Credited { inner: fx::proved(), asked: RefCell::default(), answer: Err(Why::Named("clip_stamp_block_count")) };
        assert_eq!(fx::walk(&refused, &memory, fx::MAP_GEN).err(), Some("clip_stamp_block_count"));
        // Producers that give no credit (the default) leave none.
        assert!(fx::walk(&fx::proved(), &memory, fx::MAP_GEN).ok().expect("walks").credit.is_none());
    }

    /// The pass's draws as the audit sees them: (packet, the record's clip bits).
    fn draws() -> Vec<(u64, WantedBits)> { vec![(0x1010, Ok(1)), (0x1030, Ok(1)), (0x1050, Ok(2))] }

    #[test]
    fn the_audit_commits_the_credit_then_asks_every_draw_in_order_and_compares_the_bits() {
        let (credit, calls) = FakeCredit::new(true);
        assert_eq!(audit(&credit, true, 9, &[(0x1010, Ok(1)), (0x1030, Ok(1))]), Ok(()));
        assert_eq!(*calls.borrow(), vec![CreditCall::Commit, CreditCall::At(0x1010, 9), CreditCall::At(0x1030, 9)]);
        // 7B did not commit the pass (`commit_pass` gave false): no commit, no draw asked, by its own name.
        let (credit, calls) = FakeCredit::new(true);
        assert_eq!(audit(&credit, false, 9, &draws()), Err("clip_stamp_pass_uncommitted"));
        assert!(calls.borrow().is_empty());
        // The credit's own gate was not open to open (already committed or withdrawn): the same name, no draw asked.
        let (credit, calls) = FakeCredit::new(false);
        assert_eq!(audit(&credit, true, 9, &draws()), Err("clip_stamp_pass_uncommitted"));
        assert_eq!(*calls.borrow(), vec![CreditCall::Commit]);
    }

    #[test]
    fn a_gate_refusal_of_the_credit_stops_the_audit_by_its_own_name_and_a_bit_difference_is_named() {
        // The gate is mandatory at every draw: the second draw's refusal is the pass's, and the third is never asked.
        let (mut credit, calls) = FakeCredit::new(true);
        credit.at.insert(0x1030, Err("clip_stamp_shared_writer"));
        assert_eq!(audit(&credit, true, 9, &draws()), Err("clip_stamp_shared_writer"));
        assert_eq!(*calls.borrow(), vec![CreditCall::Commit, CreditCall::At(0x1010, 9), CreditCall::At(0x1030, 9)]);
        // The credit's bits are not the record's clip bits: named, not mapped to a nearby refusal.
        let (mut credit, _) = FakeCredit::new(true);
        credit.at.insert(0x1050, Ok(3));
        assert_eq!(audit(&credit, true, 9, &draws()), Err(name::CLIP_DIFFERS));
        // A record word that is itself refused: its name, after the credit's own gate was asked.
        let (credit, calls) = FakeCredit::new(true);
        assert_eq!(audit(&credit, true, 9, &[(0x1010, Err("clip_stamp_default"))]), Err("clip_stamp_default"));
        assert_eq!(calls.borrow().len(), 2);
    }

    #[test]
    fn a_registered_credit_is_removed_from_7bs_registry_when_the_owner_is_done_with_it() {
        let _ = sw_feed::log::take();
        let accepted = fx::ACCEPTED;
        // `Registered` passes every call through and settles its record's entry on drop, and only then (7B holds none here).
        let (credit, calls) = FakeCredit::new(true);
        let held = Registered { credit, accepted };
        assert_eq!((held.commit(), held.at(0x1010, 4), held.at(0x1020, 4)), (true, Ok(1), Ok(1)));
        held.withdraw("clip_stamp_grown");
        assert!(sw_feed::log::peek().is_empty(), "nothing is settled while the pass is held");
        drop(held);
        assert_eq!(sw_feed::log::take(), [sw_feed::Call::Settle(accepted)]);
        assert_eq!(*calls.borrow(), vec![CreditCall::Commit, CreditCall::At(0x1010, 4), CreditCall::At(0x1020, 4), CreditCall::Withdraw("clip_stamp_grown")]);
    }

    #[test]
    fn seven_refuses_by_its_own_name_when_the_stamp_is_not_armed() {
        // No stamp epoch is live for this one: each of 7B's three calls refuses `clip_stamp_unapplied`, none panics.
        let epoch = 0xdead_beef_0000_0001;
        assert_eq!(Seven.title_life(epoch, 1, 1).err().map(StampRefusal::name), Some("clip_stamp_unapplied"));
        assert_eq!(Seven.emit_receipt(epoch, 1, 1, 0x1000, &[0]).err().map(StampRefusal::name), Some("clip_stamp_unapplied"));
        assert_eq!(Seven.setter_receipt(epoch, 1, 1, 0x1000, 0).err().map(StampRefusal::name), Some("clip_stamp_unapplied"));
        // The three calls of the lifetimes' getter and the bind credit refuse the same way, and nothing is published.
        let accepted = dp::Accepted { epoch, ..fx::ACCEPTED };
        let root = Seven.title_construction(epoch, 1, 0x1000, 0x2000, accepted);
        assert_eq!(root.as_ref().err().map(|r| r.name()), Some("clip_stamp_unapplied"));
        let root = TitleConstruction { stamp_generation: 1, bounds: 0x1000..0x2000, accepted: 0x1000..0x1100, first_use: accepted, storage: fx::STREAM };
        assert_eq!(Seven.title_child(epoch, 0x8000, 4, &root).err().map(|r| r.name()), Some("clip_stamp_unapplied"));
        let _ = sw_feed::log::take();
        let record = fx::walk(&fx::proved(), &fx::Memory::new(), fx::MAP_GEN).ok().expect("the proved pass walks").record;
        let unarmed = Seven.bind_credit(epoch, &record, &root);
        assert_eq!(unarmed.err().map(|r| r.name()), Some("clip_stamp_unapplied"));
        assert!(sw_feed::log::take().is_empty(), "a refused bind credit publishes nothing to 7B");
    }
}
