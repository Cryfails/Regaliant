//! The recorder pool (threads `gpu-rec0` and on): each owns a command processor with a deferred
//! executor (as the parallel workers have) and records pieces ahead of the committer. A recorder
//! loads the piece's planned start state, records the packets, and hands back the closed batches
//! packed (`Exec::pack_closed`) with the state at its end. It never pushes: the committer does,
//! in stream order, after its checks. Anything a recorder may not do (a wait, a stop, a shared
//! touch) stops its executor; the piece is then recorded in part (the committer takes over at the
//! stop) or not at all, and the reason is counted.

use super::piece::*;
use super::planner;
use super::{C_REC_NS, add};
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

fn thread_main(i: usize, name: &str) {
    crate::log::set_thread_name(name);
    crate::exception::arm_watch_current_thread(false);
    super::super::profile_this_thread("par");
    super::super::forward::enable_here();
    let mut cp = Cp::new(name, false);
    if let Err(e) = cp.make_worker_exec() {
        crate::warn!("gpu[{name}]: no executor for a recorder ({e})");
        return;
    }
    cp.core2_set_rec(true);
    loop {
        if i as u64 >= super::super::tune::core2_rec() {
            crate::thread::std_sleep(Duration::from_millis(50));
            continue;
        }
        let Some((gn, piece)) = planner::claim(&|| false) else { continue };
        let t = Instant::now();
        let out = record(&mut cp, &piece);
        add(C_REC_NS, t.elapsed().as_nanos() as u64);
        planner::complete(gn, piece.id, Box::new(out));
    }
}

/// Records the packets of `p` into batches of this recorder's executor.
fn record(cp: &mut Cp, p: &Piece) -> RecOut {
    let none = |why: &'static str| RecOut { stopped: Some(p.from), state: None, packed: None, why, cmds: 0 };
    cp.core2_load(&p.start.walk, p.part + 1);
    cp.fe2_set_view(p.want as u32);
    cp.chunk_start();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| cp.run_chunk(p.from, p.to)));
    cp.chunk_finish();
    let Ok(stopped) = r else {
        cp.worker_discard();
        return none("panic");
    };
    let why = if stopped.is_some() { cp.worker_stop_why() } else { "" };
    let why = if stopped.is_some() && why.is_empty() { "stopped (packet left to the committer)" } else { why };
    let cmds = cp.chunk_cmds;
    if stopped == Some(p.from) || cmds == 0 {
        // (Nothing worth keeping: the committer records the whole piece.)
        cp.worker_discard();
        return none(why);
    }
    let state = cp.chunk_state();
    match cp.worker_pack() {
        Some(packed) => RecOut { stopped, state: Some(state), packed: Some(packed), why, cmds },
        None => {
            cp.worker_discard();
            none("CPU effect, or an executor that cannot be packed")
        }
    }
}
