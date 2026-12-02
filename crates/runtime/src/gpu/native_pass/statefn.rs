use std::fmt::Write;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};

pub(crate) const OFFSETS: [u64; 4] = [0x9113a0, 0x9116d0, 0x911900, 0x912080];
const THREADS: usize = 256;
static INSTALLED: AtomicBool = AtomicBool::new(false);
static GATE: AtomicU32 = AtomicU32::new(0);
static MAIN_TID: AtomicU32 = AtomicU32::new(0);
static HITS: [Hits<THREADS>; OFFSETS.len()] = [const { Hits::new() }; OFFSETS.len()];

pub(crate) fn gate_address() -> u64 {
    &GATE as *const AtomicU32 as u64
}

pub(crate) fn installed() {
    INSTALLED.store(true, Relaxed);
}

pub(crate) fn note_main_thread() {
    if INSTALLED.load(Relaxed) {
        MAIN_TID.store(thread_id(), Relaxed);
    }
}

fn thread_id() -> u32 {
    unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() }
}

pub(super) fn arm(epoch: u64, level: u64) {
    if level != 0 && INSTALLED.load(Relaxed) {
        GATE.store(epoch as u32, Relaxed);
    }
}

pub(super) fn stop() {
    GATE.store(0, Relaxed);
}

pub(super) fn end(epoch: u64) {
    if GATE.load(Relaxed) == epoch as u32 {
        let _ = GATE.compare_exchange(epoch as u32, 0, Relaxed, Relaxed);
    }
}

// The trampoline loads GATE before saving the guest register bank. The
// callback uses no guest arguments and enters only for an armed level 1.
pub(crate) extern "sysv64" fn hit(_: *const u64, index: u32) {
    let Some(epoch) = super::report::scored_epoch() else { return };
    if GATE.load(Relaxed) != epoch as u32 {
        return;
    }
    let tid = thread_id();
    let inside = super::span::sampled_walk_active(epoch);
    HITS[index as usize].record(epoch, tid, MAIN_TID.load(Relaxed), inside);
}

// Each cell carries its epoch. A delayed entry from a prior window cannot
// replace a new window's thread or counter, including during reset.
fn increment(cell: &AtomicU64, epoch: u64) {
    let tag = epoch << 32;
    let _ = cell.fetch_update(Relaxed, Relaxed, |word| {
        let previous = word >> 32;
        if previous > epoch {
            None
        } else if previous == epoch {
            Some(tag | u64::from((word as u32).saturating_add(1)))
        } else {
            Some(tag | 1)
        }
    });
}

fn tally(cell: &AtomicU64, epoch: u64) -> u64 {
    let word = cell.load(Relaxed);
    if word >> 32 == epoch { u64::from(word as u32) } else { 0 }
}

struct Hits<const N: usize> {
    inside: AtomicU64,
    outside: AtomicU64,
    main: AtomicU64,
    dropped: AtomicU64,
    threads: [AtomicU64; N],
}

impl<const N: usize> Hits<N> {
    const fn new() -> Self {
        Self {
            inside: AtomicU64::new(0), outside: AtomicU64::new(0),
            main: AtomicU64::new(0), dropped: AtomicU64::new(0),
            threads: [const { AtomicU64::new(0) }; N],
        }
    }

    fn record(&self, epoch: u64, tid: u32, main: u32, inside: bool) {
        increment(if inside { &self.inside } else { &self.outside }, epoch);
        if tid == main {
            increment(&self.main, epoch);
        }
        let key = (epoch << 32) | u64::from(tid);
        let start = (tid.wrapping_mul(0x9e37_79b9) >> 16) as usize % N;
        for i in 0..N {
            let slot = &self.threads[(start + i) % N];
            let old = slot.load(Relaxed);
            if old == key {
                return;
            }
            if old >> 32 < epoch {
                match slot.compare_exchange(old, key, Relaxed, Relaxed) {
                    Ok(_) => return,
                    Err(found) if found == key => return,
                    Err(_) => {}
                }
            }
        }
        increment(&self.dropped, epoch);
    }

    fn render(&self, label: &str, rva: u64, epoch: u64, flips: usize, out: &mut String) {
        let inside = tally(&self.inside, epoch);
        let outside = tally(&self.outside, epoch);
        let calls = inside + outside;
        let per_flip = calls as f64 / flips as f64;
        let threads = self.threads.iter().filter(|slot| slot.load(Relaxed) >> 32 == epoch).count();
        let main = tally(&self.main, epoch);
        let _ = writeln!(out, "NPASS STATEFN label={label} fn={rva:#x} calls={calls} per_flip={per_flip:.3} inside_walk={inside} outside_walk={outside} threads={threads} main_thread={main}");
        let dropped = tally(&self.dropped, epoch);
        if dropped != 0 {
            let _ = writeln!(out, "NPASS STATEFN_GAP label={label} fn={rva:#x} reason=thread_table_full dropped={dropped}");
        }
    }
}

pub(super) fn render(label: &str, epoch: u64, flips: usize, level: u64, out: &mut String) {
    if level == 0 {
        return;
    }
    for (rva, hits) in OFFSETS.into_iter().zip(&HITS) {
        hits.render(label, rva, epoch, flips, out);
        if !INSTALLED.load(Relaxed) {
            let _ = writeln!(out, "NPASS STATEFN_GAP label={label} fn={rva:#x} reason=hook_unavailable dropped=0");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_calls_scopes_and_threads_with_epoch_isolation() {
        let hits = Hits::<2>::new();
        hits.record(3, 7, 7, true);
        hits.record(3, 7, 7, false);
        hits.record(3, 8, 7, true);
        hits.record(3, 9, 7, false);
        hits.record(2, 7, 7, true);
        let mut out = String::new();
        hits.render("L", OFFSETS[0], 3, 8, &mut out);
        assert_eq!(out.lines().next().unwrap(), "NPASS STATEFN label=L fn=0x9113a0 calls=4 per_flip=0.500 inside_walk=2 outside_walk=2 threads=2 main_thread=2");
        assert!(out.ends_with("reason=thread_table_full dropped=1\n"));
        hits.record(4, 9, 7, false);
        out.clear();
        hits.render("L", OFFSETS[0], 4, 4, &mut out);
        assert!(out.ends_with("calls=1 per_flip=0.250 inside_walk=0 outside_walk=1 threads=1 main_thread=0\n"));
    }
}
