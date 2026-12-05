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
//! bounds, the accepted range, the first use and the lifecycle) has no producer on this branch: 7B's `title_life` gives
//! only the producer and the history, and no lookup gives the stamp generation of a buffer. `LifeSource` is that seam;
//! its production value (`NoSource`) refuses `clip_stamp_unmapped_entry`, the name `Unwired` gave.
#![allow(dead_code)] // The CP calls `production` through `whole::live_inputs`.

use std::ops::Range;

use super::depth_pass as dp;
use super::whole_inputs::{Check, DpCheck, Lives, Producers, Unwired, WindowFacts, Why};
use crate::gpu::native_pass::{
    clip::stamp::{StampRefusal, reach::DrawKey, sw::{self, OwnedEmit, SetterFacts, TitleLife}},
    direct::span::consumed::Storage,
    packet::spot::{SealWindow, SpotPassCapture},
};

/// 7B's three calls (the production value forwards to `clip::stamp::sw`; a test's records them).
pub(in crate::gpu) trait TitleSide {
    fn title_life(&self, epoch: u64, cb: u64, generation: u64) -> Result<TitleLife, StampRefusal>;
    fn emit_receipt(&self, epoch: u64, cb: u64, generation: u64, address: u64, fetched: &[u32]) -> Result<OwnedEmit, StampRefusal>;
    fn setter_receipt(&self, epoch: u64, cb: u64, generation: u64, block: u64, index: u32) -> Result<SetterFacts, StampRefusal>;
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
    fn lives(&self, win: &SealWindow, capture: &SpotPassCapture) -> Check<SourceLives>;
}

/// No producer of the buffers' identity exists yet: the missing history, as `Unwired` gave it.
pub(in crate::gpu) struct NoSource;

impl LifeSource for NoSource {
    fn lives(&self, _: &SealWindow, _: &SpotPassCapture) -> Check<SourceLives> { Err(dp::Refusal::History.into()) }
}

/// A stamp refusal as the bind's refusal: its own name.
fn named(refusal: StampRefusal) -> Why { Why::Named(refusal.name()) }

pub(in crate::gpu) struct Live<T, L> {
    pub title: T,
    pub life: L,
}

/// The producers of the live bind.
pub(in crate::gpu) fn production() -> Live<Seven, NoSource> { Live { title: Seven, life: NoSource } }

impl<T: TitleSide, L: LifeSource> Producers for Live<T, L> {
    fn lifetimes(&self, win: &SealWindow, capture: &SpotPassCapture) -> Check<Lives> {
        let source = self.life.lives(win, capture)?;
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

    // 7B has no pair window or write facts to give: the names `Unwired` gave stay.
    fn pair_window(&self, at: dp::Occurrence, table: u64, count: u32) -> Option<WindowFacts> { Unwired.pair_window(at, table, count) }

    fn setter(&self, epoch: u64, construction: dp::Construction, block: u64, index: u32) -> Check<SetterFacts> {
        self.title.setter_receipt(epoch, construction.object, construction.stamp_generation, block, index).map_err(named)
    }

    fn prior_writes(&self) -> DpCheck<Vec<dp::Write>> { Unwired.prior_writes() }
    fn draw_writes(&self, key: &DrawKey, at: dp::Occurrence) -> DpCheck<Vec<dp::Write>> { Unwired.draw_writes(key, at) }
    fn memory_writes(&self, at: dp::Occurrence) -> DpCheck<Vec<dp::Write>> { Unwired.memory_writes(at) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::whole_inputs::tests as fx;
    use std::cell::RefCell;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Call {
        Life(u64, u64, u64),
        Emit(u64, u64, u64, u64),
        Setter(u64, u64, u64, u64, u32),
    }

    /// A title side that records its calls and answers from its fields.
    struct Fake {
        calls: RefCell<Vec<Call>>,
        life: Result<(u64, Result<(), StampRefusal>), StampRefusal>,
        emit: Result<(), StampRefusal>,
        setter: Result<(), StampRefusal>,
    }

    impl Fake {
        fn ok() -> Self { Self { calls: RefCell::default(), life: Ok((fx::CB.producer, Ok(()))), emit: Ok(()), setter: Ok(()) } }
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
                count_address: block + 12, committed_count: index + 1, cached_address: fx::ENCODER + 0xfc, cached_word: pair[1],
            })
        }
    }

    /// A source with one buffer, the pass's root.
    struct Source;

    impl LifeSource for Source {
        fn lives(&self, win: &SealWindow, _: &SpotPassCapture) -> Check<SourceLives> {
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
        fn pair_window(&self, at: dp::Occurrence, table: u64, count: u32) -> Option<WindowFacts> { fx::proved().pair_window(at, table, count) }
        fn setter(&self, epoch: u64, c: dp::Construction, block: u64, index: u32) -> Check<SetterFacts> { self.0.setter(epoch, c, block, index) }
        fn prior_writes(&self) -> DpCheck<Vec<dp::Write>> { Ok(Vec::new()) }
        fn draw_writes(&self, _: &DrawKey, _: dp::Occurrence) -> DpCheck<Vec<dp::Write>> { Ok(Vec::new()) }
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

    #[test]
    fn seven_refuses_by_its_own_name_when_the_stamp_is_not_armed() {
        // No stamp epoch is live for this one: each of 7B's three calls refuses `clip_stamp_unapplied`, none panics.
        let epoch = 0xdead_beef_0000_0001;
        assert_eq!(Seven.title_life(epoch, 1, 1).err().map(StampRefusal::name), Some("clip_stamp_unapplied"));
        assert_eq!(Seven.emit_receipt(epoch, 1, 1, 0x1000, &[0]).err().map(StampRefusal::name), Some("clip_stamp_unapplied"));
        assert_eq!(Seven.setter_receipt(epoch, 1, 1, 0x1000, 0).err().map(StampRefusal::name), Some("clip_stamp_unapplied"));
    }
}
