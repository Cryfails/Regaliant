//! Lane PASS, part A (`tune core2_pass` 1): mixed pieces. A piece may hold committer-packet runs (a label
//! write, a wait that meets, other packets only the committer performs) between the segments a recorder
//! records. The planner cuts such pieces with `route`; the recorder records each segment and the
//! committer runs the packets between them, checking each later segment on its way in (`commit`). With
//! `core2_pass` 0 nothing in this file is entered but the counters' report and `route`, which the
//! planner's shadow count (`core2_pcount`) calls.

use super::piece::{Piece, WaitTag};
use super::recorder::{RecOut, to_ranges};
use super::sets::{Actions, ReadSet, VRead, WriteSet, X3sSnap};
use super::super::cp::{ChunkState, Cp};
use super::super::exec::{self, Packed, Rec2Kept, Rec2Mark};
use super::super::forward::{self, ChunkView, VUsed};
use super::super::images::{self, ImageKey, Surface};
use super::super::lodstats;
use super::super::ranges::Ranges;
use crate::hle::libs::agc_cmd::{DS_MAGIC, op, pop};
use std::sync::atomic::{AtomicU64, Ordering};

/// Most committer-packet runs a piece holds: the recorder then has at most `SEG_MAX + 1` batches parked
/// (a deferred recorder executor has `HELD_SLOTS` 12 slots, exec.rs).
pub(super) const SEG_MAX: u32 = 10;

/// What part A does with a packet.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Route {
    /// Recorded in the piece.
    Through,
    /// Left to the committer inside the piece: the kind of run it starts (0 a wait, 1 a memory write,
    /// 2 any other packet).
    Committer(usize),
    /// A piece of its own, cut before and after.
    Block,
}

/// The route of a packet that is not a horizon, an indirect buffer, a FLIP or a register WRITE_DATA (the
/// planner handles those first). `bar`: `Cp::core2_is_barrier`. `wait`: for WAIT_REG_MEM and
/// WAIT_REG_MEM64, the tag the planner found (None: a wait on a register or on memory it cannot class);
/// ignored for other packets. Design 1.3, column A.
pub(super) fn route(opc: u32, n: u64, p: &dyn Fn(u64) -> u32, bar: bool, wait: Option<WaitTag>) -> Route {
    let mut r = if bar { Route::Committer(2) } else { Route::Through };
    match opc {
        op::EVENT_WRITE | op::ACQUIRE_MEM => r = Route::Through,
        op::WRITE_DATA => r = Route::Committer(1),
        op::RELEASE_MEM => {
            let c = p(1);
            let (int_sel, data_sel) = ((c >> 24) & 7, (c >> 29) & 7);
            r = if matches!(int_sel, 0 | 3) {
                // (A title timestamp is skipped; other data is a memory write. No data at all is in no
                // row of the design's table: counted as other.)
                match data_sel {
                    3 | 4 => Route::Through,
                    0 => Route::Committer(2),
                    _ => Route::Committer(1),
                }
            } else {
                Route::Committer(2)
            };
        }
        op::NOP if n >= 2 && p(0) == DS_MAGIC => {
            r = match p(1) {
                pop::CONTEXT_STATE | pop::PUSH_MARKER | pop::SET_MARKER | pop::POP_MARKER => Route::Through,
                _ => Route::Block,
            };
        }
        op::WAIT_REG_MEM | op::WAIT_REG_MEM64 => {
            r = if matches!(wait, Some(WaitTag::W1 | WaitTag::W2)) { Route::Committer(0) } else { Route::Block };
        }
        _ => {}
    }
    r
}

// Counters. Planner side: the real closes and the pieces with versions and a committer packet. Committer
// side: the segment loop.
/// Pieces the committer took through the segment loop.
pub(super) const SC_PIECES: usize = 0;
/// Committer-packet runs the loop ran (segment boundaries), by kind: wait, memory write, other.
pub(super) const SC_RUN: usize = 1;
/// Slow waits a run passed: the piece's later segments were dropped.
pub(super) const SC_SLOW: usize = 4;
/// Recorders stopped inside a segment (the piece went on "in part" from there).
pub(super) const SC_STOP: usize = 5;
/// Real cuts before a committer packet: the open piece held `SEG_MAX` runs, or held versions.
pub(super) const SC_CAP: usize = 6;
pub(super) const SC_VER: usize = 7;
/// Pieces cut with versions and a committer packet (must stay 0).
pub(super) const SC_VER_CPK: usize = 8;
/// Level 2: runs that changed the command processor's state (must stay 0).
pub(super) const SC_STATE: usize = 9;
/// Segments pushed.
pub(super) const SC_PUSHED: usize = 10;
const SC_N: usize = 11;
static SC: [AtomicU64; SC_N] = [const { AtomicU64::new(0) }; SC_N];

/// The segment loop's cycles: runs, submits, submits on an empty open batch, checks, push.
pub(super) const SY_RUN: usize = 0;
pub(super) const SY_SUBMIT: usize = 1;
pub(super) const SY_SUBMIT_EMPTY: usize = 2;
pub(super) const SY_CHECK: usize = 3;
pub(super) const SY_PUSH: usize = 4;
static SY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

#[inline]
pub(super) fn sc_add(i: usize, v: u64) {
    SC[i].fetch_add(v, Ordering::Relaxed);
}

#[inline]
pub(super) fn sy_add(i: usize, t0: u64) {
    SY[i].fetch_add(super::tsc().wrapping_sub(t0), Ordering::Relaxed);
}

/// `profile reset`.
pub fn seg_reset() {
    for x in SC.iter().chain(SY.iter()) {
        x.store(0, Ordering::Relaxed);
    }
}

/// The part A text of the `core2` line: empty while `core2_pass` is 0 and nothing was counted. `hz`:
/// TSC cycles a second.
pub fn seg_report(flips: f64, hz: f64) -> String {
    let g = |i: usize| SC[i].load(Ordering::Relaxed);
    let pass = super::super::tune::core2_pass();
    if pass == 0 && SC.iter().all(|x| x.load(Ordering::Relaxed) == 0) && SY.iter().all(|x| x.load(Ordering::Relaxed) == 0) {
        return String::new();
    }
    let per = |n: u64| n as f64 / flips;
    let ms = |i: usize| SY[i].load(Ordering::Relaxed) as f64 * 1e3 / hz / flips;
    format!(
        "segments (tune core2_pass {pass}): pieces through the segment loop a flip {:.1}, segments pushed {:.1}; committer-packet runs a flip: wait {:.1}, memory write {:.1}, other {:.1}; closes before a committer packet a flip: run cap {:.1}, version {:.1}; pieces with versions and a committer packet a flip {:.2} (must be 0); slow-wait drops a flip {:.2}; recorder stops inside a segment a flip {:.2}; segment loop ms a flip: runs {:.2}, submits {:.2} (of them on an empty open batch {:.2}), checks {:.2}, push {:.2}; level 2: state changed by a committer packet a flip {:.2} (must be 0)",
        per(g(SC_PIECES)),
        per(g(SC_PUSHED)),
        per(g(SC_RUN)),
        per(g(SC_RUN + 1)),
        per(g(SC_RUN + 2)),
        per(g(SC_CAP)),
        per(g(SC_VER)),
        per(g(SC_VER_CPK)),
        per(g(SC_SLOW)),
        per(g(SC_STOP)),
        ms(SY_RUN),
        ms(SY_SUBMIT),
        ms(SY_SUBMIT_EMPTY),
        ms(SY_CHECK),
        ms(SY_PUSH),
        per(g(SC_STATE))
    )
}

// The recorder's side.

/// One segment of a mixed piece, as a recorder made it: the packets [from, to) recorded into batches (the
/// committer pushes them after the committer-packet run `pre` that comes before them), what the segment read,
/// and the notes the committer applies for the piece once its segments are pushed (cumulative to the end of
/// the segment). A segment with no `packed` has nothing to push (only state packets, or no packets: the first
/// segment of a piece that starts with a run, the last of one that ends with a run).
pub struct Seg {
    /// The committer-packet run before it: [at, next) and its kind; None for the first segment.
    pub(super) pre: Option<(u64, u64, u8)>,
    pub(super) from: u64,
    pub(super) to: u64,
    pub(super) packed: Option<Packed>,
    /// The state at the end of the segment (cumulative); None: no packet was recorded in it, so the state is
    /// the one before it.
    pub(super) state: Option<ChunkState>,
    /// Commands recorded.
    pub(super) cmds: u64,
    /// What the segment read, over its own packets only (`image_keys` is the piece's, in `RecOut::reads`).
    pub(super) reads: ReadSet,
    /// What its batches write.
    pub(super) writes: Ranges,
    /// Its view of the forward table.
    pub(super) fwd: Option<ChunkView>,
    /// The piece's image-cache and LOD notes to the end of this segment, and its metadata claims.
    pub(super) acts: Actions,
    pub(super) metas: Vec<(ImageKey, u64, [u32; 2])>,
    /// Where the recorder's lists stood at its end (taken by `finish`); None for the last segment.
    cut: Option<Cut>,
}

/// What a cut marked.
struct Cut {
    exec: Rec2Mark,
    surfaces: usize,
    stores: usize,
    lod: usize,
    vused: Vec<(u64, VUsed)>,
}

/// The batches of segments no one will push go back to their slots.
pub(super) fn release_segs(segs: Vec<Seg>) {
    for s in segs {
        if let Some(p) = s.packed {
            exec::drop_packed(p);
        }
    }
}

/// Records piece `p` of `core2_pass` 1 that holds committer-packet runs: each segment between them is
/// recorded by `Cp::run_chunk` (which goes through events, acquires, register writes and timestamps when
/// `core2_seg` is on), then its batches are closed and packed, and the recorder goes on from its own state.
/// Nothing the executor, the image cache or the LOD banks decide on is reset at a cut (`Exec::rec2_mark`
/// marks the lists; `finish` slices them at the end of the piece). A stop inside a segment ends the piece
/// there: the committer pushes what was recorded and records the rest.
pub(super) fn record(cp: &mut Cp, p: &Piece) -> RecOut {
    let m = p.runs.len();
    let mut segs: Vec<Seg> = Vec::with_capacity(m + 1);
    let mut total = 0u64;
    let mut stopped: Option<u64> = None;
    let mut why: &'static str = "";
    let mut from = p.from;
    for j in 0..=m {
        let pre = if j == 0 { None } else { Some(p.runs[j - 1]) };
        let end = if j == m { p.to } else { p.runs[j].0 };
        let (mut cmds, mut state, mut packed, mut writes) = (0u64, None, None, Ranges::new());
        // Where this segment ends the piece when it does: None, the committer goes on to the next run.
        let mut seg_stop: Option<u64> = None;
        if end > from {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cp.run_chunk(from, end)));
            cp.chunk_finish();
            let Ok(s) = r else {
                cp.worker_discard();
                release_segs(segs);
                return RecOut::nothing(p.from, "panic");
            };
            cmds = cp.chunk_cmds;
            if s.is_some() {
                why = cp.worker_stop_why();
                if why.is_empty() {
                    why = "stopped (packet left to the committer)";
                }
            }
            if s == Some(from) || (cmds == 0 && s.is_some()) {
                // (Nothing worth keeping in this segment: the piece ends before it.)
                cp.worker_discard();
                cmds = 0;
                seg_stop = Some(from);
            } else {
                state = Some(cp.chunk_state());
                if cmds > 0 {
                    match cp.worker_pack() {
                        Some(pk) => {
                            if pk.has_batches() {
                                writes = pk.writes();
                                packed = Some(pk);
                            }
                            seg_stop = s;
                        }
                        None => {
                            cp.worker_discard();
                            why = "CPU effect, or an executor that cannot be packed";
                            cmds = 0;
                            state = None;
                            seg_stop = Some(from);
                        }
                    }
                } else {
                    cp.worker_discard();
                }
            }
        }
        if cmds == 0 && seg_stop.is_some() {
            // (The piece ends before this segment, and before the run that leads to it.)
            stopped = Some(pre.map_or(from, |r| r.0));
            break;
        }
        total += cmds;
        let to = seg_stop.unwrap_or(end);
        let mut seg = Seg { pre, from, to, packed, state, cmds, reads: ReadSet::default(), writes, fwd: None, acts: Actions::default(), metas: Vec::new(), cut: None };
        if seg_stop.is_some() {
            stopped = seg_stop;
            segs.push(seg);
            break;
        }
        if j < m {
            // The cut: where the lists stand, the version view's delta, the forward view (a new one begins),
            // and the batches recorded from here carry no seamless part (a run lies before them).
            let (surfaces, stores) = images::rec_mark();
            seg.cut = Some(Cut { exec: cp.core2_rec_mark(), surfaces, stores, lod: lodstats::rec_mark(), vused: forward::view_take_used() });
            if end > from {
                seg.fwd = forward::chunk_take();
                forward::hold_begin();
            }
            cp.core2_part_off();
        }
        segs.push(seg);
        from = pre_next(&p.runs, j, end);
    }
    if !segs.iter().any(|s| s.packed.is_some()) {
        release_segs(segs);
        return RecOut::nothing(p.from, why);
    }
    if stopped.is_none() {
        why = "";
    }
    RecOut { stopped, state: None, packed: None, why, cmds: total, reads: ReadSet::default(), writes: WriteSet::default(), fwd: None, actions: Actions::default(), pre: None, segs }
}

/// Where the segment after the run `j` starts: the end of that run (`end` when there is none).
fn pre_next(runs: &[(u64, u64, u8)], j: usize, end: u64) -> u64 {
    runs.get(j).map_or(end, |r| r.1)
}

/// The end of a recorded piece with segments: what `Exec::rec2_take`, the image cache, the LOD banks, the
/// version view and the forward table give at the end go into the segments by the marks of the cuts
/// (`Cut`), and the piece's read set is their union. `gens`: the generations read at its start.
pub(super) fn finish(out: &mut RecOut, kept: Rec2Kept, vused: Vec<(u64, VUsed)>, surfaces: Vec<Surface>, lod: Vec<(u8, u64, bool)>, fwd: Option<ChunkView>, gens: (u64, u64, u64)) {
    let (tune_gen, map_gen, lookup_gen) = gens;
    let Rec2Kept { reads: k_reads, placed: k_placed, keys: k_keys, clears: k_clears, over: k_over, metas: k_metas, stores: k_stores, cpu_tags: k_tags, rec_end_seq, pend_gen0, raw_placed: k_raw, adopted: k_adopted, words: k_words, first: k_first, defer: k_defer, x3s, x3s_snaps: k_snaps, cpu_ns: k_ns } = kept;
    let n = out.segs.len();
    let total = Pos { reads: k_reads.len(), placed: k_placed.len(), adopted: k_adopted.len(), words: k_words.len(), metas: k_metas.len(), tags: k_tags.len(), surfaces: surfaces.len(), stores: k_stores.len(), lod: lod.len() };
    let mut a = Pos::default();
    let mut union_versions: Vec<VRead> = Vec::new();
    let mut final_notes = Some((k_clears, k_over));
    let mut final_view = Some(vused);
    for (i, seg) in out.segs.iter_mut().enumerate() {
        let last = i + 1 == n;
        let (b, vu, (clears, over)) = match seg.cut.take() {
            Some(c) if !last => (Pos { reads: c.exec.reads, placed: c.exec.placed, adopted: c.exec.adopted, words: c.exec.words, metas: c.exec.metas, tags: c.exec.tags, surfaces: c.surfaces, stores: c.stores, lod: c.lod }, c.vused, (c.exec.clears, c.exec.over)),
            _ => (total, final_view.take().unwrap_or_default(), final_notes.take().unwrap_or_default()),
        };
        let versions: Vec<VRead> = vu.into_iter().map(vread).collect();
        union_versions.extend(versions.iter().map(vread_clone));
        let (x3s_i, snaps_i, ns_i) = if x3s {
            let snaps: Vec<X3sSnap> = k_snaps.iter().filter(|s| s.hidx >= a.reads && s.hidx < b.reads).cloned().collect();
            let mut ns = Ranges::new();
            for (idx, &(addr, len)) in k_reads.iter().enumerate().take(b.reads).skip(a.reads) {
                if !snaps.iter().any(|s| s.hidx == idx) {
                    ns.insert(addr, len);
                }
            }
            (true, snaps, ns)
        } else {
            (false, Vec::new(), Ranges::new())
        };
        seg.reads = ReadSet {
            cpu: to_ranges(&sl(&k_reads, a.reads, b.reads)),
            placed: to_ranges(&sl(&k_placed, a.placed, b.placed)),
            image_keys: Vec::new(),
            tune_gen,
            map_gen,
            lookup_gen,
            metas: sl(&k_metas, a.metas, b.metas),
            versions,
            cpu_tags: sl(&k_tags, a.tags, b.tags),
            rec_end_seq,
            pend_gen0,
            raw_placed: sl(&k_raw, a.placed, b.placed),
            adopted: sl(&k_adopted, a.adopted, b.adopted),
            words: sl(&k_words, a.words, b.words),
            // (Lane DCL: the first-use record and the deferred clears are the piece's, on the union.)
            first: Vec::new(),
            defer: Vec::new(),
            x3s: x3s_i,
            snaps: snaps_i,
            cpu_ns: ns_i,
        };
        seg.acts = Actions { clears, over, targets: sl(&surfaces, 0, b.surfaces), lod: sl(&lod, 0, b.lod), stores: sl(&k_stores, 0, b.stores) };
        seg.metas = sl(&k_metas, 0, b.metas);
        if last {
            seg.fwd = fwd;
            break;
        }
        a = b;
    }
    out.reads = ReadSet {
        cpu: to_ranges(&k_reads),
        placed: to_ranges(&k_placed),
        image_keys: k_keys.into_iter().collect(),
        tune_gen,
        map_gen,
        lookup_gen,
        metas: k_metas,
        versions: union_versions,
        cpu_tags: k_tags,
        rec_end_seq,
        pend_gen0,
        raw_placed: k_raw,
        adopted: k_adopted,
        words: k_words,
        first: k_first,
        defer: k_defer,
        x3s,
        snaps: k_snaps,
        cpu_ns: to_ranges(&k_ns),
    };
}

/// How far each list of a recorder stood: a cut's marks, or the totals.
#[derive(Clone, Copy, Default)]
struct Pos {
    reads: usize,
    placed: usize,
    adopted: usize,
    words: usize,
    metas: usize,
    tags: usize,
    surfaces: usize,
    stores: usize,
    lod: usize,
}

/// [a, b) of a list, kept inside it.
fn sl<T: Clone>(v: &[T], a: usize, b: usize) -> Vec<T> {
    let b = b.min(v.len());
    let a = a.min(b);
    v[a..b].to_vec()
}

/// A version the piece was served, as the read set keeps it (`recorder::record` makes the same).
fn vread((vid, u): (u64, VUsed)) -> VRead {
    let id = u.foreign.as_ref().map_or(vid, |f| f.id);
    VRead { vid: id, piece: u.piece, ranges: u.ranges, pkt: u.pkt, own: u.own, foreign: u.foreign }
}

fn vread_clone(v: &VRead) -> VRead {
    VRead { vid: v.vid, piece: v.piece, ranges: v.ranges.clone(), pkt: v.pkt, own: v.own, foreign: v.foreign.clone() }
}
