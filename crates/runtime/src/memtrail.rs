//! `DS_MEM_TRAIL=1` (research only; off unless the variable is `1`): the guest's memory calls and the engine map's own changes, one
//! log line each, with a ring of the last calls for the fatal-fault report.
//!
//! It hooks nothing in the game: boot 8 showed that a hook in the game's allocator (`DS_HEAP_PROBE`) hides the heap crash by its
//! timing. Every record is made inside the port's own memory functions, on the thread that made the call.
//!
//! What is recorded (the guest's calls, in `hle/kernel/memory.rs`): the allocation and release of direct memory, each map (direct,
//! flexible, reserve, mmap), unmap and release of flexible memory, protect, the two queries with what they returned, and the batch
//! map call (one line for the call, one per entry that is not a map). The engine map's own changes (`mem::MemState`): a mapping
//! added (`add`), mappings dropped (`drop`, also the ones a fixed map replaces), a protection change, a direct-memory block
//! allocated or released.
//!
//! One line per call: `mem trail #<number> flip <flip> [<thread>] <call>(<arguments>) = <result>; range lo..hi; callers a <- b <- c;
//! overlaps: ...`. The callers are the guest return addresses, as the fault report's "unmapped earlier" lines give them. `overlaps`
//! lists every range the port still holds over the call's range at the moment of the call: each mapping (kind, start, size,
//! protection, physical start, name, the flip it was made at), each direct-memory block of a call on physical ranges, and the live
//! window (a GPU import of guest memory) that covers it, with the flip it was imported at.
//!
//! The ring keeps the last 4096 records; the fatal-fault report prints, for the fault address and for each register that points
//! into guest memory, every record whose range holds that address (newest first, at most 12 each).
//!
//! Cost. Off: one relaxed flag read per memory call (no lock, no allocation). On: per call one lock of the memory map (a map's lock
//! the call takes anyway, here taken once more before the call to read what overlaps and to check the guest frame chain), one frame
//! walk (about a microsecond for host frames from the unwind tables, plus the guest chain), one formatted line, one log write and
//! one push into the ring. The calls are not per frame: boot 9 made 16 716 mapping changes in its 83 s (about 200 a second, mostly
//! the load's texture remaps), so about 200 to 400 lines a second on average, more in a burst.

use crate::mem::{MEM, MemState, Vma};
use parking_lot::Mutex;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static ON: AtomicBool = AtomicBool::new(false);
static SEQ: AtomicU64 = AtomicU64::new(0);

/// Records kept for the fault report.
const RING_CAP: usize = 4096;
/// Records printed for one address in the fault report.
const COVERING_MAX: usize = 12;
/// Overlapping mappings listed in one line.
const OVERLAPS_MAX: usize = 6;
/// Guest return addresses kept per record.
const FRAMES: usize = 6;

struct Rec {
    lo: u64,
    hi: u64,
    line: String,
}

static RING: Mutex<VecDeque<Rec>> = Mutex::new(VecDeque::new());

/// Reads the switch once (called at the start of `main`).
pub fn init() {
    if crate::mem::env_is("DS_MEM_TRAIL", "1") {
        ON.store(true, Ordering::Relaxed);
        crate::info!("mem trail: on; every guest memory call and engine map change is logged (ring of {RING_CAP} for the fault report)");
    }
}

/// Whether the trail is on: one relaxed read.
#[inline]
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

fn mapping_text(v: &Vma) -> String {
    format!("{:?} {:#x}+{:#x} prot {:#x} phys {:#x} '{}' since flip {}", v.kind, v.start, v.size, v.prot, v.phys, v.name, v.born)
}

/// What the port holds over guest [lo, hi) now. `phys`: [lo, hi) is a direct-memory (physical) range: the blocks and the direct
/// mappings of those pages are listed. Called under the memory map's lock (`st`).
fn overlaps_text(st: &MemState, lo: u64, hi: u64, phys: bool) -> String {
    let mut parts: Vec<String> = Vec::new();
    if hi > lo {
        if phys {
            for (&s, b) in st.dmem.range(..hi).rev().take_while(|(s, b)| **s + b.size > lo).take(OVERLAPS_MAX) {
                parts.push(format!("direct block {s:#x}+{:#x} type {}", b.size, b.mtype));
            }
            for v in st.vmas.values().filter(|v| v.kind == crate::mem::VmaKind::Direct && v.phys < hi && lo < v.phys + v.size).take(OVERLAPS_MAX) {
                parts.push(format!("mapped as {}", mapping_text(v)));
            }
        } else {
            let first = st.vmas.range(..lo).next_back().filter(|(_, v)| v.end() > lo).map(|(_, v)| v);
            let mut n = 0;
            for v in first.into_iter().chain(st.vmas.range(lo..hi).map(|(_, v)| v)) {
                if n == OVERLAPS_MAX {
                    parts.push("(more)".into());
                    break;
                }
                parts.push(mapping_text(v));
                n += 1;
            }
            match crate::gpu::native_frame::live::probe_window_covering(lo, hi - lo) {
                Ok(Some((s, e, class, born))) => parts.push(format!("live window {s:#x}..{e:#x} ({class}) since flip {born}")),
                Ok(None) => {}
                Err(()) => parts.push("live window list not answered (busy or no live engine)".into()),
            }
        }
    }
    if parts.is_empty() { "nothing".into() } else { parts.join("; ") }
}

fn frames_text(frames: &[u64]) -> String {
    if frames.is_empty() {
        return "none".into();
    }
    frames.iter().map(|&a| crate::exception::describe_guest(a)).collect::<Vec<_>>().join(" <- ")
}

fn flip() -> u64 {
    crate::gpu::frame_now()
}

fn push(lo: u64, hi: u64, line: String) {
    crate::info!("{line}");
    let mut g = RING.lock();
    if g.len() >= RING_CAP {
        g.pop_front();
    }
    g.push_back(Rec { lo, hi, line });
}

/// A guest call in progress: what it saw before it ran.
pub struct Call {
    op: &'static str,
    args: String,
    lo: u64,
    hi: u64,
    flip: u64,
    thread: String,
    frames: Vec<u64>,
    overlaps: String,
}

/// Starts the record of a guest memory call (None when the trail is off). `lo..hi` is the range the call names (for a call
/// that picks its own address, the hint and length). Takes the memory map's lock: never call it with that lock held.
pub fn begin(op: &'static str, args: impl FnOnce() -> String, lo: u64, hi: u64, phys: bool) -> Option<Call> {
    if !on() {
        return None;
    }
    let st = MEM.lock();
    let frames = crate::exception::current_guest_returns(FRAMES, &|a| st.find(a).is_some_and(|v| v.kind != crate::mem::VmaKind::Reserved && v.prot != 0));
    let overlaps = overlaps_text(&st, lo, hi, phys);
    drop(st);
    Some(Call { op, args: args(), lo, hi, flip: flip(), thread: crate::log::thread_name(), frames, overlaps })
}

impl Call {
    /// Ends the record with the call's result and what it chose or returned (`note`; a mapping's address, a query's answer).
    /// `range`: the range the call ended up naming, when it is not the one it started with.
    pub fn end(self, result: i64, note: &str, range: Option<(u64, u64)>) {
        let (lo, hi) = range.unwrap_or((self.lo, self.hi));
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let mut line = String::new();
        let _ = write!(
            line,
            "mem trail #{n} flip {} [{}] {}({}) = {}{}{}; range {lo:#x}..{hi:#x}; callers {}; overlaps at the call: {}",
            self.flip,
            self.thread,
            self.op,
            self.args,
            if (i32::MIN as i64..=u32::MAX as i64).contains(&result) { format!("{:#x}", result as u32) } else { format!("{result:#x}") },
            if note.is_empty() { "" } else { " " },
            note,
            frames_text(&self.frames),
            self.overlaps
        );
        push(lo, hi, line);
    }
}

/// One change of the engine map itself (`add`, `drop`, `protect`, `dmem alloc`, `dmem release`), called with the map's lock held
/// (`st`) before the change is made, so that what the change replaces is still listed. No-op when the trail is off.
pub fn engine(st: &MemState, op: &'static str, lo: u64, hi: u64, detail: std::fmt::Arguments, phys: bool) {
    if !on() {
        return;
    }
    let frames = crate::exception::current_guest_returns(FRAMES, &|a| st.find(a).is_some_and(|v| v.kind != crate::mem::VmaKind::Reserved && v.prot != 0));
    let n = SEQ.fetch_add(1, Ordering::Relaxed);
    let line = format!(
        "mem trail #{n} flip {} [{}] engine map {op} {lo:#x}..{hi:#x} {detail}; callers {}; held before the change: {}",
        flip(),
        crate::log::thread_name(),
        frames_text(&frames),
        overlaps_text(st, lo, hi, phys)
    );
    push(lo, hi, line);
}

/// The ring's records whose range holds `addr`, newest first (at most `COVERING_MAX`); every call, not only unmaps. Empty when the
/// trail is off; never waits (the fault report must not).
pub fn covering(addr: u64) -> Vec<String> {
    let Some(g) = RING.try_lock() else { return vec!["(trail busy)".into()] };
    g.iter().rev().filter(|r| r.lo <= addr && addr < r.hi).take(COVERING_MAX).map(|r| r.line.clone()).collect()
}

/// Test helper for other modules' tests: one record over `[lo, hi)`, serialised with this module's own ring tests.
#[cfg(test)]
pub(crate) fn test_record(lo: u64, hi: u64, line: &str) {
    RING.lock().push_back(Rec { lo, hi, line: line.to_string() });
}

/// Serialises every test that fills or clears the one ring.
#[cfg(test)]
pub(crate) static TEST_LOCK: Mutex<()> = Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    fn rec(lo: u64, hi: u64, tag: &str) {
        let mut g = RING.lock();
        g.push_back(Rec { lo, hi, line: tag.to_string() });
    }

    /// The ring answers every record over an address, newest first, capped, and the off switch answers nothing.
    #[test]
    fn the_ring_answers_every_call_over_an_address_newest_first() {
        let _t = TEST_LOCK.lock();
        RING.lock().clear();
        rec(0x1000, 0x2000, "map a");
        rec(0x1800, 0x1900, "protect b");
        rec(0x3000, 0x4000, "unmap elsewhere");
        rec(0x1000, 0x1801, "unmap c");
        assert_eq!(covering(0x1800), vec!["unmap c", "protect b", "map a"]);
        assert_eq!(covering(0x1801), vec!["protect b", "map a"]);
        assert!(covering(0x2000).is_empty(), "the end is exclusive");
        for i in 0..20 {
            rec(0x5000, 0x6000, &format!("call {i}"));
        }
        let c = covering(0x5000);
        assert_eq!(c.len(), COVERING_MAX);
        assert_eq!(c[0], "call 19");
        assert!(begin("x", String::new, 0, 0, false).is_none(), "off: no record, no lock");
        RING.lock().clear();
    }

    /// The overlap text names the mappings over a range and says `nothing` over a hole; a physical query lists the blocks.
    #[test]
    fn the_overlap_text_lists_the_mappings_and_blocks_over_a_range() {
        use crate::mem::{DmemBlock, VmaKind};
        let mut st = MemState::for_test();
        let v = |start: u64, size: u64, name: &str, born: u64| Vma { start, size, kind: VmaKind::Direct, prot: 0xf3, phys: 0x8000, mtype: 0, name: name.to_string(), slots: 0, off: 0, born };
        st.vmas.insert(0x1_0000_0000, v(0x1_0000_0000, 0x10000, "batch", 7));
        st.vmas.insert(0x1_0001_0000, v(0x1_0001_0000, 0x10000, "dmem", 9));
        st.dmem.insert(0x8000, DmemBlock { size: 0x20000, mtype: 3 });
        let t = overlaps_text(&st, 0x1_0000_8000, 0x1_0001_8000, false);
        assert!(t.contains("'batch'") && t.contains("since flip 7") && t.contains("'dmem'") && t.contains("since flip 9"), "{t}");
        assert!(!overlaps_text(&st, 0x2_0000_0000, 0x2_0000_1000, false).contains("'batch'"));
        assert_eq!(overlaps_text(&st, 0x2_0000_0000, 0x2_0000_0000, false), "nothing");
        let p = overlaps_text(&st, 0x9000, 0xa000, true);
        assert!(p.contains("direct block 0x8000+0x20000 type 3") && p.contains("mapped as Direct 0x100000000"), "{p}");
    }
}
