//! The recorder pool (threads `gpu-rec0` and on): each owns a command processor with a deferred
//! executor (as the parallel workers have) and records pieces ahead of the committer. A recorder
//! loads the piece's planned start state, records the packets, and hands back the closed batches
//! packed (`Exec::pack_closed`) with the state at its end. It never pushes: the committer does,
//! in stream order, after its checks. Anything a recorder may not do (a wait, a stop, a shared
//! touch) stops its executor; the piece is then recorded in part (the committer takes over at the
//! stop) or not at all, and the reason is counted.

use super::piece::*;
use super::cplan;
use super::planner;
use super::rcs;
use super::sets::{Actions, ReadSet, VRead, WriteSet};
use super::{C_REC_NS, add};
use super::super::ranges::Ranges;
use super::super::forward::ChunkView;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use super::super::cp::{ChunkState, Cp};
use super::super::exec::Packed;
use parking_lot::Mutex;
use std::time::{Duration, Instant};

/// What a recorder made of a piece.
pub struct RecOut {
    /// Where its executor stopped (the packet and the rest are the committer's); None: all of it.
    /// `Some(from)`: nothing was recorded.
    pub stopped: Option<u64>,
    /// The state at its end.
    pub state: Option<ChunkState>,
    /// The closed batches, to be pushed in order.
    pub packed: Option<Packed>,
    /// Why it stopped (empty: it did not).
    pub why: &'static str,
    /// Commands recorded.
    pub cmds: u64,
    /// What it read and the generations it recorded under (draft 1c).
    pub reads: ReadSet,
    /// What its batches write.
    pub writes: WriteSet,
    /// Its view of the forward table: the entries its writes ended, published at the commit.
    pub fwd: Option<ChunkView>,
    /// What the committer applies after pushing its batches.
    pub actions: Actions,
    /// Checks 4g and 4h run by the recorder at the end of its piece (`tune core2_hist`), with where the
    /// committer's walk may start.
    pub(super) pre: Option<super::super::exec::PreCheck>,
    /// Lane PASS (`core2_pass` 1): the segments of a piece that holds committer-packet runs, in order. Then
    /// `state`, `packed` and `writes` are empty and `reads` is the union of the segments' (the piece's checks
    /// run on it); `stopped` and `why` are the piece's. Empty: the piece is whole, as at pass 0.
    pub segs: Vec<super::segment::Seg>,
}

impl RecOut {
    /// A result with nothing recorded.
    pub(super) fn nothing(from: u64, why: &'static str) -> RecOut {
        RecOut { stopped: Some(from), state: None, packed: None, why, cmds: 0, reads: ReadSet::default(), writes: WriteSet::default(), fwd: None, actions: Actions::default(), pre: None, segs: Vec::new() }
    }

    /// A result nobody will use: its batches, the segments' too, go back to their slots.
    pub(super) fn release(self: Box<RecOut>) {
        let RecOut { packed, segs, .. } = *self;
        if let Some(p) = packed {
            super::super::exec::drop_packed(p);
        }
        super::segment::release_segs(segs);
    }
}

/// Recorder threads started.
static STARTED: Mutex<usize> = Mutex::new(0);

/// Starts the recorder threads (`tune core2_rec`; more are started when it grows).
pub fn ensure() {
    let want = super::super::tune::core2_rec().min(16) as usize;
    let mut n = STARTED.lock();
    while *n < want {
        let i = *n;
        let name = format!("gpu-rec{i}");
        if let Err(e) = crate::thread::spawn_host(&name.clone(), 8 << 20, Box::new(move || thread_main(i, &name))) {
            crate::warn!("core2: no thread for recorder {i}: {e}");
            return;
        }
        *n += 1;
    }
}

/// `tune core2_nbs` 2 and 4: the room (batch slots not waiting on a push) a recorder wants before it
/// claims a piece. Below it the recorder polls with `yield_now` for up to 2 ms, then claims as before.
const GATE_ROOM: usize = 3;

fn slot_gate(cp: &mut Cp) {
    if cp.core2_slot_room() >= GATE_ROOM {
        return;
    }
    let t = Instant::now();
    let mut gave_up = false;
    loop {
        std::thread::yield_now();
        if cp.core2_slot_room() >= GATE_ROOM {
            break;
        }
        if t.elapsed() >= Duration::from_millis(2) {
            gave_up = true;
            break;
        }
    }
    super::NBSG[0].fetch_add(1, Ordering::Relaxed);
    super::NBSG[1].fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    if gave_up {
        super::NBSG[2].fetch_add(1, Ordering::Relaxed);
    }
}

fn thread_main(i: usize, name: &str) {
    crate::log::set_thread_name(name);
    crate::exception::arm_watch_current_thread(false);
    super::super::profile_this_thread("par");
    super::super::forward::enable_here();
    super::super::forward::mark_records_ahead(super::super::forward::RecordsAhead::Core2);
    let mut cp = Cp::new(name, false);
    if let Err(e) = cp.make_worker_exec() {
        crate::warn!("gpu[{name}]: no executor for a recorder ({e})");
        return;
    }
    cp.core2_set_rec(true);
    rcs::set_index(i);
    loop {
        if i as u64 >= super::super::tune::core2_rec() {
            crate::thread::std_sleep(Duration::from_millis(50));
            continue;
        }
        // (`tune core2_nbs` 2 and 4: no claim while the slots are nearly all waiting on the committer.)
        if matches!(super::super::tune::core2_nbs(), 2 | 4) {
            slot_gate(&mut cp);
        }
        // (Lane RCS, `tune core2_rcs` 1 or 2: counting only. Read once a turn.)
        let rc = super::super::tune::core2_rcs() != 0;
        let c0 = if rc {
            rcs::warm();
            super::tsc()
        } else {
            0
        };
        let Some(claim) = planner::claim(&|| false) else { continue };
        if rc {
            rcs::outside(rcs::O_CLAIM, super::tsc().wrapping_sub(c0));
            rcs::begin_piece();
        }
        let (gn, piece) = (claim.gn, claim.piece.clone());
        let t = Instant::now();
        let (t0, cy0) = if rc { (super::tsc(), super::super::threadcpu::own_cycles()) } else { (0, 0) };
        let fr = super::super::flightrec::rec_start();
        let mut out = record(&mut cp, &piece, claim.view, claim.foreign);
        precheck(&mut out, claim.s0, &piece);
        super::super::flightrec::rec_done(fr);
        if rc {
            let busy = super::tsc().wrapping_sub(t0);
            rcs::add(rcs::P_BUSY, busy);
            rcs::add(rcs::P_CPU, super::super::threadcpu::own_cycles().wrapping_sub(cy0));
            let none = out.stopped == Some(piece.from) && out.packed.is_none() && !out.segs.iter().any(|s| s.packed.is_some());
            rcs::outcome(busy, none, out.stopped.is_some());
            rcs::end_piece();
        }
        let ns = t.elapsed().as_nanos() as u64;
        add(C_REC_NS, ns);
        let d0 = if rc { super::tsc() } else { 0 };
        planner::complete(gn, piece.id, Box::new(out), ns);
        if rc {
            rcs::outside(rcs::O_DONE, super::tsc().wrapping_sub(d0));
        }
    }
}

/// `tune core2_hist` 1 and 2 (C3b): the recorder runs checks 4g and 4h over the read set it just made, as the
/// committer would, and keeps where its walk ended. Only while `tune core2_prune` is above 0 (the history then
/// loses entries from its front only, so the count is a position), and only for a piece with a result.
fn precheck(out: &mut RecOut, s0: u64, piece: &Piece) {
    let ready = out.segs.iter().any(|s| s.packed.is_some()) || (out.state.is_some() && out.packed.is_some());
    if super::super::tune::core2_hist() == 0 || super::super::tune::core2_prune() == 0 || !super::recording_ahead() || !ready {
        return;
    }
    let pm = rcs::mark();
    // (Lane RCK, `tune core2_rck` 3 and up: the inputs of the versions it made, for check 4f; only a version
    // the committer confirms, a packet before where the recorder stopped, and a planned one.)
    let mut vins = Vec::new();
    if super::super::tune::core2_rck() >= 3 && super::super::tune::core2_serve() != 0 {
        let upto = out.stopped.unwrap_or(piece.to);
        for v in piece.versions.list.iter().filter(|v| v.pos < upto && v.p0 != 0) {
            let inp = super::versions::version_inputs(v);
            if !inp.is_empty() {
                vins.push((v.id, inp, v.p0));
            }
        }
    }
    let mut pre = super::super::exec::hist_pre(&out.reads.cpu, &out.reads.placed, s0, &vins);
    // (Lane RCK, `tune core2_rck` 6 and up: the inputs stay with the pre-check for the committer's one walk of the piece.)
    if super::super::tune::core2_rck() >= 6 {
        pre.vp0 = vins.iter().map(|e| e.2).collect();
        pre.vinp = vins.into_iter().map(|(_, r, _)| r).collect();
    }
    out.pre = Some(pre);
    rcs::close(rcs::P_PRE, pm);
}

/// Records the packets of `p` into batches of this recorder's executor.
fn record(cp: &mut Cp, p: &Piece, lifted_view: u64, foreign: Arc<[Arc<cplan::CVersion>]>) -> RecOut {
    // (Read before anything is recorded: the committer compares them, draft 1c 4a, 4b, 4e.)
    let r0 = rcs::mark();
    let tune_gen = super::super::tune::generation();
    // (S5: read once per piece, beside it: a change moves the generation, check 4a re-records a piece
    // recorded under the old value.)
    let up = super::super::tune::core2_up();
    let map_gen = crate::mem::MAP_GEN.load(Ordering::Acquire);
    let lookup_gen = super::super::images::LOOKUP_GEN.load(Ordering::Acquire);
    // (Lane PASS: a piece that starts with a committer-packet run has no seamless part: a leading barrier must stay.)
    let lead = p.runs.first().is_some_and(|r| r.0 == p.from);
    cp.core2_load(&p.start.walk, if lead { 0 } else { p.part + 1 });
    cp.core2_set_up(up);
    // The view the recorder's front end 2 checks as of: the piece's planned one, raised to the view
    // the committer holds now (the waits it passed took in their writers' views, draft 1i
    // continued) and to what the holds lifted before it raise (promise views, writer views, a new
    // epoch for a label the CPU wrote, draft 1j). A later epoch is always safe, it costs takes.
    let mut want = p.want;
    if let Some(v) = super::super::fe2::view_of("gpu-gfx") {
        want = want.max(v as u64);
    }
    want = want.max(lifted_view);
    if want > p.want {
        planner::note_view_raised();
    }
    cp.fe2_set_view(want as u32);
    cp.chunk_start();
    cp.core2_rec_begin();
    // (The shared tables a recorder must not change out of order take its piece's changes for the
    // commit: the image cache's target binds, the LOD banks, the forward table's view.)
    super::super::images::rec_begin();
    super::super::lodstats::rec_begin();
    super::super::forward::hold_begin();
    // (S3b-2, `tune core2_serve` 1: the planner's versions serve the piece's stage reads, and a piece
    // that made versions keeps a position write log, draft 1g.)
    let serve = super::super::tune::core2_serve() != 0;
    // (The view is installed for every piece while serving, an empty one too: with it the global table
    // is not consulted on this thread, whose entries have no check at the commit.)
    let view = serve;
    if view {
        // (S3b-4: the compute queues' versions the claim brought are the view's fourth source, installed
        // after `hold_begin` and dropped with the view at `view_end`. With `tune core2_cplan` 0 there are none.)
        let foreign = if super::super::tune::core2_cplan() != 0 { foreign } else { Arc::from(Vec::new()) };
        if !foreign.is_empty() {
            let r = &super::cplan::REACH;
            r[0].fetch_add(1, Ordering::Relaxed);
            r[1].fetch_add(foreign.len() as u64, Ordering::Relaxed);
        }
        super::super::forward::view_begin(p.start_versions.clone(), &p.versions.list, foreign);
    }
    if serve && !p.versions.list.is_empty() {
        super::super::forward::wlog_begin();
    }
    // (The frame is fixed for the piece. The planner's `Piece::frame` is the frame at planning, which
    // runs ahead of flips committed: it holds in stream order only from S3b-3. A flip is a barrier
    // piece, so none is committed between this claim and this piece's commit.)
    super::super::set_frame_now(Some(super::super::FRAMES.load(Ordering::Relaxed)));
    cp.core2_set_seg(p.pass != 0);
    rcs::close(rcs::P_LOAD, r0);
    let mut out = record_in(cp, p);
    let r1 = rcs::mark();
    cp.core2_set_seg(false);
    super::super::set_frame_now(None);
    let vused = if view { super::super::forward::view_end() } else { Vec::new() };
    let wlog = if serve && !p.versions.list.is_empty() { super::super::forward::wlog_take() } else { Vec::new() };
    let kept = cp.core2_rec_take();
    let surfaces = super::super::images::rec_end();
    let lod = super::super::lodstats::rec_end();
    let fwd = super::super::forward::chunk_take();
    if !out.segs.is_empty() {
        // (Lane PASS: the segments take their parts of what the piece kept.)
        super::segment::finish(&mut out, kept, vused, surfaces, lod, fwd, (tune_gen, map_gen, lookup_gen));
    } else if out.packed.is_some() {
        let versions: Vec<VRead> = vused.into_iter().map(|(vid, u)| VRead { vid: u.foreign.as_ref().map_or(vid, |f| f.id), piece: u.piece, ranges: u.ranges, pkt: u.pkt, own: u.own, foreign: u.foreign }).collect();
        out.reads = ReadSet { cpu: to_ranges(&kept.reads), placed: to_ranges(&kept.placed), image_keys: kept.keys.into_iter().collect(), tune_gen, map_gen, lookup_gen, metas: kept.metas, versions, cpu_tags: kept.cpu_tags, rec_end_seq: kept.rec_end_seq, pend_gen0: kept.pend_gen0, raw_placed: kept.raw_placed, adopted: kept.adopted, words: kept.words, first: kept.first, defer: kept.defer, x3s: kept.x3s, snaps: kept.x3s_snaps, cpu_ns: to_ranges(&kept.cpu_ns) };
        out.writes.wlog = wlog;
        out.actions = Actions { clears: kept.clears, over: kept.over, targets: surfaces, lod, stores: kept.stores };
        out.fwd = fwd;
    }
    rcs::close(rcs::P_SET, r1);
    out
}

/// The ranges of a list of (address, bytes), merged.
pub(super) fn to_ranges(v: &[(u64, u64)]) -> Ranges {
    let mut r = Ranges::new();
    for &(a, n) in v {
        r.insert(a, n);
    }
    r
}

fn record_in(cp: &mut Cp, p: &Piece) -> RecOut {
    if p.pass != 0 && !p.runs.is_empty() {
        // (Lane PASS: a piece with committer-packet runs, segment by segment.)
        return super::segment::record(cp, p);
    }
    let none = |why: &'static str| RecOut::nothing(p.from, why);
    let rm = rcs::mark();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cp.run_chunk(p.from, p.to)));
    rcs::close(rcs::P_REC, rm);
    let pm = rcs::mark();
    cp.chunk_finish();
    let Ok(stopped) = r else {
        rcs::discard(cp, pm);
        return none("panic");
    };
    let why = if stopped.is_some() { cp.worker_stop_why() } else { "" };
    let why = if stopped.is_some() && why.is_empty() { "stopped (packet left to the committer)" } else { why };
    let cmds = cp.chunk_cmds;
    rcs::record_done(cmds);
    if stopped == Some(p.from) || cmds == 0 {
        // (Nothing worth keeping: the committer records the whole piece.)
        rcs::discard(cp, pm);
        return none(why);
    }
    let state = cp.chunk_state();
    match cp.worker_pack() {
        Some(packed) => {
            rcs::close(rcs::P_PACK, pm);
            let writes = WriteSet { gpu: packed.writes(), wlog: Vec::new() };
            RecOut { stopped, state: Some(state), packed: Some(packed), why, cmds, reads: ReadSet::default(), writes, fwd: None, actions: Actions::default(), pre: None, segs: Vec::new() }
        }
        None => {
            rcs::discard(cp, pm);
            none("CPU effect, or an executor that cannot be packed")
        }
    }
}
