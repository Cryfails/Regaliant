//! Offline count of the dispatches that an ACB_RESET leaves without a proven compute register (test side, CPU only, no game, no GPU, no replay).
//!
//! `acb_reset_dispatch_count` walks every frame of the saves named by `DS_ACBSCAN_SAVES` (folders separated by `;`) with the native reader (the
//! census's walk, `census.rs` `walk`, over the file host: the saved command streams and the frame-start memory the pair tables are read from) and
//! at every dispatch asks `regvalid::dispatch_missing` which applied compute registers (`CS_SH`, under the dispatch's own gates) are unproven
//! because the queue's ACB_RESET left them so and nothing has written them since. The text it writes (`DS_ACBSCAN_OUT`) is tab separated:
//! `save frame queue what name count`: `what` is `dispatches`, `dispatches_after_reset` (the queue has had an ACB_RESET), `dispatches_refused`
//! (at least one applied register unset after a reset), `acb_reset_packets` (private NOP op 11 in the frame's raw buffers), `unset_after_reset`
//! (a register's count: dispatches that apply it unwritten since the reset) or `unwritten_other` (applied, unproven, not a reset's doing).
//!
//! Cost: nothing in a frame path; one table walk per dispatch in this test.

use crate::gpu::native_frame::census::MirrorHost;
use crate::gpu::native_frame::effects::{Host, LabelBook};
use crate::gpu::native_frame::file_host::{FileHost, Save};
use crate::gpu::native_frame::reader::{CommandCtx, CommandHook, Reader};
use crate::gpu::native_frame::regs::regvalid::{AFTER_ACB_RESET, dispatch_missing};
use crate::gpu::native_frame::trace;
use crate::hle::libs::agc_cmd::{DS_MAGIC, op};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

type Counts = BTreeMap<(u32, &'static str, String), u64>;

struct Hook {
    counts: Arc<Mutex<Counts>>,
    queue: u32,
}

impl CommandHook for Hook {
    fn command(&mut self, c: &CommandCtx) {
        if !matches!(c.opcode, op::DISPATCH_DIRECT | op::DISPATCH_INDIRECT) {
            return;
        }
        let mut m = self.counts.lock();
        let mut add = |what: &'static str, name: &str| *m.entry((self.queue, what, name.to_string())).or_insert(0) += 1;
        add("dispatches", "");
        let after = c.regs.proof.sh_reset.iter().any(|&w| w != 0);
        if after {
            add("dispatches_after_reset", "");
        }
        let missing = dispatch_missing(c.regs);
        let mut refused = false;
        for n in missing {
            if n.starts_with(AFTER_ACB_RESET) {
                refused = true;
                add("unset_after_reset", n.strip_prefix(AFTER_ACB_RESET).unwrap_or(n).trim_start_matches(':'));
            } else {
                add("unwritten_other", n);
            }
        }
        if refused {
            add("dispatches_refused", "");
        }
    }
}

/// Walks frame `frame` of the save in `dir`; the lines `save frame queue what name count`.
fn scan_frame(dir: &Path, frame: usize, out: &mut String) -> Result<(), String> {
    use std::fmt::Write as _;
    let label = dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let save = Arc::new(Save::open(dir)?);
    let bytes = std::fs::read(save.trace_path(frame)).map_err(|e| format!("trace: {e}"))?;
    let raw = trace::parse(&bytes).map_err(|e| format!("trace: {e}"))?;
    let host = Arc::new(FileHost::new(save.clone(), frame)?);
    host.reset(frame)?;
    // The reset packets of the raw buffers (a private NOP: DS_MAGIC, operation 11), counted per queue.
    let mut resets: BTreeMap<u32, u64> = BTreeMap::new();
    for r in &raw {
        if r.kind == trace::KIND_SUBMISSION_BUFFER || r.kind == trace::KIND_INDIRECT_BUFFER {
            let mut i = 0;
            while i < r.words.len() {
                let h = r.words[i];
                let count = ((h >> 16) & 0x3FFF) as usize;
                match h >> 30 {
                    // Type 3: the header-only NOP (count 0x3FFF) is one dword; else the header and count + 1 payload dwords.
                    3 if (h >> 8) & 0xFF == op::NOP && count == 0x3FFF => i += 1,
                    3 => {
                        if (h >> 8) & 0xFF == op::NOP && r.words.get(i + 1) == Some(&DS_MAGIC) && r.words.get(i + 2) == Some(&11) {
                            *resets.entry(r.queue).or_insert(0) += 1;
                        }
                        i += count + 2;
                    }
                    2 => i += 1,
                    0 => i += count + 2,
                    _ => break,
                }
            }
        }
    }
    let records = save.records(frame).map_err(|e| format!("trace: {e}"))?;
    let counts: Arc<Mutex<Counts>> = Arc::new(Mutex::new(Counts::new()));
    let mirror: Arc<dyn Host> = Arc::new(MirrorHost { inner: host.clone() });
    let h2 = host.clone();
    let seeds = save.regs(frame)?;
    let seeds = seeds.unwrap_or_default();
    let book = Arc::new(LabelBook::default());
    let mut readers: Vec<Reader> = Vec::new();
    for r in &records {
        let i = match readers.iter().position(|x| x.queue == r.queue) {
            Some(i) => i,
            None => {
                let name = if r.queue == crate::gpu::GFX { "gfx".to_string() } else { format!("acb{:#x}", r.queue) };
                let mut rd = Reader::new(&name, r.queue, r.queue != crate::gpu::GFX, mirror.clone(), book.clone());
                if let Some((_, seed)) = seeds.iter().find(|(q, _)| *q == r.queue) {
                    rd.seed(seed);
                }
                rd.hook = Some(Box::new(Hook { counts: counts.clone(), queue: r.queue }));
                readers.push(rd);
                readers.len() - 1
            }
        };
        match r.kind {
            trace::KIND_SUBMISSION_START => readers[i].counts.submits += 1,
            trace::KIND_INDIRECT_BUFFER | trace::KIND_SUBMISSION_BUFFER => {
                h2.put(r.base, &r.words);
                if r.kind == trace::KIND_SUBMISSION_BUFFER {
                    readers[i].run(r.base, r.words.len() as u32);
                }
            }
            _ => {}
        }
    }
    for (q, n) in resets {
        let _ = writeln!(out, "{label}\t{frame}\t{q:#x}\tacb_reset_packets\t\t{n}");
    }
    for ((q, what, name), n) in counts.lock().iter() {
        let _ = writeln!(out, "{label}\t{frame}\t{q:#x}\t{what}\t{name}\t{n}");
    }
    Ok(())
}

/// Every frame of every save in `DS_ACBSCAN_SAVES`; ignored by default (reads the saves, minutes).
#[test]
#[ignore]
fn acb_reset_dispatch_count() {
    let saves = std::env::var("DS_ACBSCAN_SAVES").expect("DS_ACBSCAN_SAVES");
    let outp = std::env::var("DS_ACBSCAN_OUT").expect("DS_ACBSCAN_OUT");
    let mut out = String::new();
    for dir in saves.split(';').filter(|s| !s.is_empty()) {
        let frames = Save::open(Path::new(dir)).expect("open").meta.frames;
        for f in 0..frames {
            scan_frame(Path::new(dir), f, &mut out).unwrap_or_else(|e| panic!("{dir} frame {f}: {e}"));
        }
    }
    let tmp = format!("{outp}.new");
    std::fs::write(&tmp, out).expect("write");
    std::fs::rename(&tmp, &outp).expect("rename");
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::regs::{Regs, Space};

    /// The scan's own view: after `clear_sh` a dispatch's applied registers the console does not name are all reported by the reset's name (the
    /// console's own, COMPUTE_START_X/Y/Z among them, are proven as their default and not reported); one the game writes is not.
    #[test]
    fn dispatch_missing_names_the_registers_a_reset_left() {
        let mut r = Regs::fresh();
        r.clear_sh();
        let all = dispatch_missing(&r);
        assert!(!all.is_empty() && all.iter().all(|n| n.starts_with(AFTER_ACB_RESET)), "{all:?}");
        assert!(!all.iter().any(|n| n.ends_with("COMPUTE_START_X") || n.ends_with("COMPUTE_START_Y") || n.ends_with("COMPUTE_START_Z")), "{all:?}");
        assert!(all.iter().any(|n| n.ends_with("COMPUTE_NUM_THREAD_X")));
        r.set(Space::Sh, 0x207, 0);
        assert!(dispatch_missing(&r).len() < all.len());
    }
}
