//! The packet trace file, and the offline replay of it.
//!
//! `DS_NATIVE_FRAME_TRACE=<path>`: while an NPASS window is armed, every command buffer the readers
//! walk is written to the file as raw dwords, one record each, in the order the walks ended. The file
//! holds commands only, not the memory they refer to (labels, textures, buffers): it lets the reader,
//! the register file and the counting rows be tested with no game; it does not replace a boot for
//! anything that reads memory.
//!
//! Layout (little endian): the 8 bytes `NFTRACE1`, then records of a 24-byte header
//! { queue: u32 (`u32::MAX` the graphics queue), kind: u32, base: u64 (guest address), dwords: u32,
//! reserved: u32 (0) } and `dwords` command dwords. Kinds: 0 a title submission's command buffer
//! (the replay runs it), 1 an indirect buffer (the replay places it in memory only), 2 a submission
//! start (no words; `base` is the reader's submission count). The indirect buffers a buffer reaches
//! come before it in the file, so a replay in file order finds them in memory.

use super::effects::{Host, LabelBook, SparseHost};
use super::reader::Reader;
use super::{Counts, QueueWindow, Skips, WindowEnd, render_rows};
use parking_lot::Mutex;
use std::io::Write;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

pub const MAGIC: &[u8; 8] = b"NFTRACE1";
pub const HEADER_BYTES: usize = 24;
pub const KIND_SUBMISSION_BUFFER: u32 = 0;
pub const KIND_INDIRECT_BUFFER: u32 = 1;
pub const KIND_SUBMISSION_START: u32 = 2;

pub struct TraceWriter {
    active: AtomicBool,
    out: Mutex<Box<dyn Write + Send>>,
}

impl TraceWriter {
    /// A writer to any sink (the magic is written first).
    pub fn with_writer(mut w: Box<dyn Write + Send>) -> std::io::Result<TraceWriter> {
        w.write_all(MAGIC)?;
        Ok(TraceWriter { active: AtomicBool::new(false), out: Mutex::new(w) })
    }

    pub fn create(path: &std::path::Path) -> std::io::Result<TraceWriter> {
        let f = std::fs::File::create(path)?;
        Self::with_writer(Box::new(std::io::BufWriter::new(f)))
    }

    /// Whether records are being taken (an armed window is open).
    #[inline]
    pub fn active(&self) -> bool {
        self.active.load(Ordering::Relaxed)
    }

    pub fn set_active(&self, on: bool) {
        self.active.store(on, Ordering::Relaxed);
        if !on {
            let _ = self.out.lock().flush();
        }
    }

    pub fn record(&self, queue: u32, kind: u32, base: u64, words: &[u32]) {
        let mut head = [0u8; HEADER_BYTES];
        head[0..4].copy_from_slice(&queue.to_le_bytes());
        head[4..8].copy_from_slice(&kind.to_le_bytes());
        head[8..16].copy_from_slice(&base.to_le_bytes());
        head[16..20].copy_from_slice(&(words.len() as u32).to_le_bytes());
        let mut body = Vec::with_capacity(4 * words.len());
        for w in words {
            body.extend_from_slice(&w.to_le_bytes());
        }
        let mut g = self.out.lock();
        let _ = g.write_all(&head);
        let _ = g.write_all(&body);
    }
}

static GLOBAL: OnceLock<Option<Arc<TraceWriter>>> = OnceLock::new();

/// The process's trace writer: `DS_NATIVE_FRAME_TRACE=<path>` (None when unset or unwritable).
pub fn global() -> Option<Arc<TraceWriter>> {
    GLOBAL
        .get_or_init(|| {
            let path = std::env::var("DS_NATIVE_FRAME_TRACE").ok().filter(|p| !p.trim().is_empty())?;
            match TraceWriter::create(std::path::Path::new(&path)) {
                Ok(w) => {
                    crate::info!("native_frame: packet trace to {path} while an NPASS window is armed");
                    Some(Arc::new(w))
                }
                Err(e) => {
                    crate::warn!("native_frame: DS_NATIVE_FRAME_TRACE {path}: {e}");
                    None
                }
            }
        })
        .clone()
}

/// The armed window opens (true) or closes (false): the trace takes records only in between.
pub fn arm(on: bool) {
    if let Some(Some(w)) = GLOBAL.get() {
        w.set_active(on);
    }
}

// ---------------------------------------------------------------------------------------------
// Reading and replaying
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    pub queue: u32,
    pub kind: u32,
    pub base: u64,
    pub words: Vec<u32>,
}

pub fn parse(bytes: &[u8]) -> Result<Vec<Record>, String> {
    if bytes.len() < MAGIC.len() || &bytes[..MAGIC.len()] != MAGIC {
        return Err("not a native frame trace (bad magic)".into());
    }
    let mut at = MAGIC.len();
    let mut out = Vec::new();
    while at < bytes.len() {
        if bytes.len() - at < HEADER_BYTES {
            return Err(format!("truncated record header at byte {at}"));
        }
        let h = &bytes[at..at + HEADER_BYTES];
        let u32_at = |o: usize| u32::from_le_bytes(h[o..o + 4].try_into().unwrap());
        let (queue, kind) = (u32_at(0), u32_at(4));
        let base = u64::from_le_bytes(h[8..16].try_into().unwrap());
        let dwords = u32_at(16) as usize;
        at += HEADER_BYTES;
        if bytes.len() - at < 4 * dwords {
            return Err(format!("truncated record body at byte {at} ({dwords} dwords)"));
        }
        let words = bytes[at..at + 4 * dwords].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        at += 4 * dwords;
        out.push(Record { queue, kind, base, words });
    }
    Ok(out)
}

/// What a replay counted.
#[derive(Clone, Debug)]
pub struct ReplayReport {
    pub queues: Vec<QueueWindow>,
    pub stops: Vec<(String, String)>,
    pub flips: u64,
}

impl ReplayReport {
    pub fn rows(&self) -> Vec<String> {
        render_rows(&WindowEnd { label: "replay".into(), epoch: 0, intervals: 0, flips: self.flips, queues: self.queues.clone(), stops: self.stops.clone() })
    }

    pub fn queue(&self, name: &str) -> Option<&QueueWindow> {
        self.queues.iter().find(|q| q.queue == name)
    }
}

fn queue_name(id: u32) -> String {
    if id == crate::gpu::GFX { "gfx".to_string() } else { format!("acb{id:#x}") }
}

/// Runs the records through one reader per queue, in file order, on a sparse memory with no game:
/// waits that the stream itself does not satisfy are refused by name at once (no waiting).
pub fn replay(records: &[Record]) -> ReplayReport {
    let host = Arc::new(SparseHost::new());
    replay_on(records, host.clone(), &|a, w| host.put(a, w), &[])
}

/// `replay` on any memory: `put` places a record's dwords there (the saved command buffers), the readers read
/// and write it through `host`. `seeds`: each queue's registers at the start (a saved frame's `regs-<i>.bin`); a
/// queue with no entry starts empty (a trace file has none).
pub fn replay_on(records: &[Record], host: Arc<dyn Host>, put: &dyn Fn(u64, &[u32]), seeds: &[(u32, super::savefmt::RegSeed)]) -> ReplayReport {
    let book = Arc::new(LabelBook::default());
    let mut readers: Vec<Reader> = Vec::new();
    for r in records {
        let i = match readers.iter().position(|x| x.queue == r.queue) {
            Some(i) => i,
            None => {
                let _t = super::rdcost::enter(super::rdcost::R_NEW);
                let mut rd = Reader::new(&queue_name(r.queue), r.queue, r.queue != crate::gpu::GFX, host.clone(), book.clone());
                if let Some((_, seed)) = seeds.iter().find(|(q, _)| *q == r.queue) {
                    rd.seed(seed);
                }
                drop(_t);
                readers.push(rd);
                readers.len() - 1
            }
        };
        match r.kind {
            KIND_SUBMISSION_START => readers[i].counts.submits += 1,
            KIND_INDIRECT_BUFFER | KIND_SUBMISSION_BUFFER => {
                put(r.base, &r.words);
                if r.kind == KIND_SUBMISSION_BUFFER {
                    readers[i].run(r.base, r.words.len() as u32);
                }
            }
            _ => {}
        }
    }
    let _rep = super::rdcost::enter(super::rdcost::REPORT);
    let mut stops = Vec::new();
    let mut queues = Vec::new();
    let mut flips = 0;
    for rd in readers.iter_mut() {
        let q = queue_name(rd.queue);
        for s in rd.stops.drain(..) {
            stops.push((q.clone(), s.to_string()));
        }
        if rd.queue == crate::gpu::GFX {
            flips = rd.counts.flips;
        }
        queues.push(QueueWindow { queue: q, counts: rd.counts, skips: rd.skips.clone(), cs: Default::default() });
    }
    ReplayReport { queues, stops, flips }
}

/// Replays a trace file.
pub fn replay_file(path: &std::path::Path) -> Result<ReplayReport, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(replay(&parse(&bytes)?))
}

/// A sink for tests: the bytes written so far.
#[derive(Clone, Default)]
pub struct SharedBuf(pub Arc<Mutex<Vec<u8>>>);

impl Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// The counts of a replay's queue (or default).
pub fn counts_of(report: &ReplayReport, queue: &str) -> Counts {
    report.queue(queue).map(|q| q.counts).unwrap_or_default()
}

/// The skips of a replay's queue (or none).
pub fn skips_of(report: &ReplayReport, queue: &str) -> Skips {
    report.queue(queue).map(|q| q.skips.clone()).unwrap_or_default()
}
