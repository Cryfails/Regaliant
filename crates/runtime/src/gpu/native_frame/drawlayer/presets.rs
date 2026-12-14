//! What the title's raster and depth constructors were given, kept until the setter that states their result runs.
//!
//! The title builds its raster and depth presets once (27 call sites of the raster constructor `+902350`, 27 of the depth
//! constructor `+902450`, mostly in the renderer's setup) and states them again and again at draw time, from other
//! threads. So the join between a constructor call and the setter that later states its result cannot be a short ring on
//! the constructing thread. It is one table for the whole process, written by the constructor hooks and read by the
//! setter hooks, and the keys cannot collide:
//!
//! * Depth: the constructor writes its preset at the address in `rdi` (the table at `[0x2f0a5f8]+0x338` and the like) and the
//!   depth setter `+911ab0` is passed that same address, so the key is the address. The newest constructor call that wrote
//!   an address is what the title's memory holds there, so a later call replaces an earlier one.
//! * Raster: the constructor returns its preset by value, so there is no address to key on. The return hook sees the whole
//!   returned word, the entry hook saw the inputs, and the two are one call (the function is a leaf: its entry and its
//!   return are never interleaved with another call on the same thread). The setter `+911900` is passed the preset's
//!   address, and the preset holds the returned word at `+0` and the negated bias floats at `+8` and `+0xc`. The key is
//!   the whole returned preset content (word and both bias bit patterns), not the bias bits alone. Two calls that return
//!   the same content leave the hardware state identical; when their inputs differ the entry is marked `ambiguous`, so
//!   a join never claims inputs that the content does not pin down.
//!
//! Nothing here reads title memory. The handlers read, and call these functions with plain values, so every rule below is
//! a unit test.

use std::collections::BTreeMap;

use parking_lot::RwLock;

use super::state::{DepthInputs, RasterInputs};

/// Most distinct raster presets and most distinct depth preset addresses kept. The title has 27 call sites of each
/// constructor, so these are far above what it builds; a full table counts what it drops and keeps what it has.
pub(crate) const RASTER_CAP: usize = 1024;
pub(crate) const DEPTH_CAP: usize = 1024;

/// Counts of what the table saw (for the tests and for a log line when someone wants one).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PresetStats {
    /// Raster constructor calls whose return was seen.
    pub raster_calls: u64,
    /// A return hook hit with no entry hook before it on the thread (the inputs are unknown).
    pub raster_unpaired: u64,
    /// Entries marked ambiguous (another input pair returned the same content).
    pub raster_ambiguous: u64,
    /// Calls not kept because the table was full.
    pub raster_dropped: u64,
    pub depth_calls: u64,
    pub depth_dropped: u64,
}

impl PresetStats {
    /// Every counter added, to tell whether anything moved since a line was last printed.
    pub(crate) fn total(&self) -> u64 {
        self.raster_calls + self.raster_unpaired + self.raster_ambiguous + self.raster_dropped + self.depth_calls
            + self.depth_dropped
    }

    /// The log line: what the constructors were seen to build and what could not be joined.
    pub(crate) fn text(&self) -> String {
        format!(
            "NFRAME LIVE drawlayer presets raster_calls={} raster_unpaired={} raster_ambiguous={} raster_dropped={} depth_calls={} depth_dropped={}",
            self.raster_calls, self.raster_unpaired, self.raster_ambiguous, self.raster_dropped, self.depth_calls,
            self.depth_dropped
        )
    }

    const ZERO: PresetStats = PresetStats {
        raster_calls: 0, raster_unpaired: 0, raster_ambiguous: 0, raster_dropped: 0, depth_calls: 0, depth_dropped: 0,
    };
}

/// The key of a raster preset: the returned word and the two bias bit patterns as the preset holds them (negated).
type RasterKey = (u64, [u32; 2]);

pub(crate) struct Presets {
    raster: BTreeMap<RasterKey, RasterInputs>,
    depth: BTreeMap<u64, DepthInputs>,
    stats: PresetStats,
}

impl Presets {
    pub(crate) const fn new() -> Presets {
        Presets { raster: BTreeMap::new(), depth: BTreeMap::new(), stats: PresetStats::ZERO }
    }

    pub(crate) fn stats(&self) -> PresetStats {
        self.stats
    }

    /// One raster constructor call: its inputs and the word it returned. The bias bits of the preset are the input floats
    /// negated (`RasterInputs::request_bias`: the constructor flips the sign bit of both).
    pub(crate) fn note_raster(&mut self, word: u64, inputs: RasterInputs) {
        self.stats.raster_calls += 1;
        let key = (word, inputs.request_bias());
        let mut entry = RasterInputs { word, ambiguous: false, ..inputs };
        if let Some(known) = self.raster.get_mut(&key) {
            let same = known.mode == entry.mode && known.cull == entry.cull && known.bias == entry.bias;
            entry.ambiguous = known.ambiguous || !same;
            if entry.ambiguous && !known.ambiguous {
                self.stats.raster_ambiguous += 1;
            }
            *known = entry;
            return;
        }
        if self.raster.len() >= RASTER_CAP {
            self.stats.raster_dropped += 1;
            return;
        }
        self.raster.insert(key, entry);
    }

    /// A return hook hit whose entry hook was not seen: the call's inputs are unknown and nothing is kept for it.
    pub(crate) fn note_raster_unpaired(&mut self) {
        self.stats.raster_unpaired += 1;
    }

    /// The constructor call whose returned preset has this word and these bias bits (as the setter reads them at preset
    /// `+0`, `+8` and `+0xc`), if one was seen.
    pub(crate) fn raster_for(&self, word: u64, bias: [u32; 2]) -> Option<RasterInputs> {
        self.raster.get(&(word, bias)).copied()
    }

    /// One depth constructor call. The newest call that wrote `inputs.output` is what the title's memory holds there.
    pub(crate) fn note_depth(&mut self, inputs: DepthInputs) {
        self.stats.depth_calls += 1;
        if !self.depth.contains_key(&inputs.output) && self.depth.len() >= DEPTH_CAP {
            self.stats.depth_dropped += 1;
            return;
        }
        self.depth.insert(inputs.output, inputs);
    }

    /// The newest depth constructor call that wrote the preset at `output`, if one was seen.
    pub(crate) fn depth_for(&self, output: u64) -> Option<DepthInputs> {
        self.depth.get(&output).copied()
    }
}

/// The process wide table.
static PRESETS: RwLock<Presets> = RwLock::new(Presets::new());

pub(crate) fn note_raster(word: u64, inputs: RasterInputs) {
    PRESETS.write().note_raster(word, inputs);
}

pub(crate) fn note_raster_unpaired() {
    PRESETS.write().note_raster_unpaired();
}

pub(crate) fn raster_for(word: u64, bias: [u32; 2]) -> Option<RasterInputs> {
    PRESETS.read().raster_for(word, bias)
}

pub(crate) fn note_depth(inputs: DepthInputs) {
    PRESETS.write().note_depth(inputs);
}

pub(crate) fn depth_for(output: u64) -> Option<DepthInputs> {
    PRESETS.read().depth_for(output)
}

pub(crate) fn stats() -> PresetStats {
    PRESETS.read().stats()
}
