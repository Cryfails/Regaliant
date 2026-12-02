//! Count-only title probes. Each registered title thread owns its lines.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release, SeqCst}, fence};

use super::{BOUNDARY_COUNT, WRITERS};

pub(crate) const SITES: [(u64, usize, u64); 16] = [
    (0xa1f290, 6, 0x7658a7ca3bc5a22c),
    (0xa21e6c, 11, 0xd65451942f7c6b6b),
    (0xa222a8, 5, 0xf107f2dab9ac2fc1),
    (0xab4e7d, 8, 0xf726edfbb3111c5b),
    (0xab4210, 6, 0x82d75a35aabe38aa),
    (0xab4040, 6, 0x82d75a35aabe38aa),
    (0xabac10, 6, 0x82d75b35aabe3a5d),
    (0x911d60, 6, 0x82d75b35aabe3a5d),
    (0xad8bc0, 6, 0x82d75a35aabe38aa),
    (0xad8fc0, 7, 0xc6a2811b419823ca),
    (0xad92f0, 6, 0x82d75a35aabe38aa),
    (0xad9691, 5, 0xf0d1f2dab97ea051),
    (0xab57d0, 6, 0x82d75a35aabe38aa),
    (0xab5d0c, 7, 0x98fe5dc0e092a9e3),
    (0xab5d30, 6, 0x82d75a35aabe38aa),
    (0xab605e, 5, 0xf09bb2dab950a421),
];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Kind {
    Entry = 1,
    Hits = 2,
    Packets = 4,
}

impl Kind {
    pub(super) fn parse(name: &str) -> Option<Self> {
        match name {
            "hits" => Some(Self::Hits),
            "packets" => Some(Self::Packets),
            _ => None,
        }
    }

    pub(super) const fn decode(value: u64) -> Option<Self> {
        match value {
            1 => Some(Self::Entry),
            2 => Some(Self::Hits),
            4 => Some(Self::Packets),
            _ => None,
        }
    }

    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Entry => "entry",
            Self::Hits => "hits",
            Self::Packets => "packets",
        }
    }

    pub(super) fn columns(self) -> usize {
        match self {
            Self::Entry | Self::Hits => SITES.len(),
            Self::Packets => 9, // draw, dispatch and other, each with attempt, write and failure
        }
    }
}

const MAX_COUNTS: usize = SITES.len() * BOUNDARY_COUNT;

struct Writer {
    counts: [AtomicU64; MAX_COUNTS],
    boundary: AtomicU64,
    live: AtomicU32,
}

impl Writer {
    fn new() -> Self {
        Self {
            counts: [const { AtomicU64::new(0) }; MAX_COUNTS],
            boundary: AtomicU64::new(0),
            live: AtomicU32::new(0),
        }
    }

    fn increment(&self, bin: usize, column: usize) {
        let count = &self.counts[bin * SITES.len() + column];
        count.store(count.load(Relaxed) + 1, Relaxed);
    }
}

struct Run {
    writers: Box<[Writer]>,
    unassigned: AtomicU64,
    origin: AtomicU64,
    cut: AtomicU64,
}

impl Run {
    fn new() -> Self {
        Self { writers: (0..WRITERS).map(|_| Writer::new()).collect(), unassigned: AtomicU64::new(0), origin: AtomicU64::new(0), cut: AtomicU64::new(u64::MAX) }
    }

    fn writer(&self) -> Option<(u64, &Writer)> {
        let slot = writer_id();
        let writer = slot.and_then(|id| self.writers.get(id as usize).map(|writer| (id, writer)));
        if writer.is_none() {
            self.unassigned.fetch_add(1, Relaxed);
        }
        writer
    }
}

fn writer_id() -> Option<u64> {
    crate::thread::current().and_then(|thread| thread.id.checked_sub(1))
}

static ENTRY_RUNS: OnceLock<[Run; 2]> = OnceLock::new();
static PACKET_RUN: OnceLock<Run> = OnceLock::new();
static ACTIVE: AtomicU32 = AtomicU32::new(0);
static EMIT: AtomicU32 = AtomicU32::new(0);
pub(crate) const CALLERS: u32 = 1;
pub(crate) const PACKETS: u32 = 4;
pub(crate) const ENTRY_ACTIVE: u32 = Kind::Entry as u32 | Kind::Hits as u32;

pub(super) fn init() {
    ENTRY_RUNS.get_or_init(|| std::array::from_fn(|_| Run::new()));
}

pub(super) fn init_packets() {
    PACKET_RUN.get_or_init(Run::new);
}

fn run(kind: Kind) -> Option<&'static Run> {
    match kind {
        Kind::Entry => ENTRY_RUNS.get().map(|runs| &runs[0]),
        Kind::Hits => ENTRY_RUNS.get().map(|runs| &runs[1]),
        Kind::Packets => PACKET_RUN.get(),
    }
}

pub(super) fn start(kind: Kind, origin: u64) -> bool {
    let Some(run) = run(kind) else { return false };
    if ACTIVE.load(Relaxed) != 0 || origin > u64::MAX / 2 - BOUNDARY_COUNT as u64
        || run.origin.compare_exchange(0, origin + 1, Relaxed, Relaxed).is_err()
    {
        return false;
    }
    ACTIVE.store(kind as u32, SeqCst);
    if kind == Kind::Packets {
        EMIT.fetch_or(PACKETS, Release);
        if ACTIVE.load(Acquire) != kind as u32 {
            EMIT.fetch_and(!PACKETS, Relaxed);
        }
    }
    true
}

/// The control thread closes the probe at the status boundary even when the
/// title never reaches the guard. The guard itself bounds every producer.
pub(super) fn stop(kind: Kind) {
    if let Some(run) = run(kind).filter(|run| run.origin.load(Relaxed) != 0) {
        run.cut.fetch_min(crate::gpu::flightrec::accepted_clock(), SeqCst);
        if ACTIVE.compare_exchange(kind as u32, 0, SeqCst, Relaxed).is_ok() && kind == Kind::Packets {
            EMIT.fetch_and(!PACKETS, Release);
        }
    }
}

pub(in crate::gpu) fn accepted(sequence: u64) {
    let kind = match ACTIVE.load(Acquire) {
        n if n == Kind::Entry as u32 => Kind::Entry,
        n if n == Kind::Hits as u32 => Kind::Hits,
        n if n == Kind::Packets as u32 => Kind::Packets,
        _ => return,
    };
    let Some(run) = run(kind) else { return };
    let Some(origin) = run.origin.load(Relaxed).checked_sub(1) else { return };
    if sequence >= origin + BOUNDARY_COUNT as u64 {
        stop(kind);
    }
}

pub(crate) fn entry_word() -> u64 {
    ACTIVE.as_ptr() as u64
}

pub(super) fn callers_enabled(enabled: bool) {
    if enabled {
        EMIT.fetch_or(CALLERS, Relaxed);
    } else {
        EMIT.fetch_and(!CALLERS, Relaxed);
    }
}

#[inline(always)]
pub(crate) fn emit_gate() -> u32 {
    EMIT.load(Relaxed)
}

fn bin_for(origin: u64, raw: u64) -> Option<usize> {
    let delta = (raw / 2).checked_sub(origin)?;
    (delta < BOUNDARY_COUNT as u64).then_some(delta as usize)
}

#[inline(always)]
fn window(kind: Kind) -> Option<(&'static Run, usize, u64)> {
    let run = run(kind)?;
    let origin = run.origin.load(Relaxed).checked_sub(1)?;
    let raw = crate::gpu::flightrec::accepted_clock();
    Some((run, bin_for(origin, raw)?, raw))
}

#[inline(always)]
pub(crate) fn hit(site: u32) {
    let kind = match ACTIVE.load(Acquire) {
        n if n == Kind::Entry as u32 => Kind::Entry,
        n if n == Kind::Hits as u32 => Kind::Hits,
        _ => return,
    };
    let Some((run, bin, raw)) = window(kind) else { return };
    let Some((_, writer)) = run.writer() else { return };
    writer.live.store(1, SeqCst);
    if ACTIVE.load(SeqCst) == kind as u32 {
        writer.increment(bin, site as usize);
        fence(Acquire);
        if raw & 1 != 0 || raw != crate::gpu::flightrec::accepted_clock() {
            writer.boundary.store(writer.boundary.load(Relaxed) + 1, Relaxed);
        }
    }
    writer.live.store(0, Release);
}

pub(crate) extern "sysv64" fn entry(_: *const u64, site: u32) {
    hit(site);
}

pub(crate) struct Packet {
    writer: &'static Writer,
    owner: u64,
    bin: usize,
    first: usize,
    raw: u64,
}

impl Packet {
    pub(crate) fn begin(kind: usize) -> Option<Self> {
        let (run, bin, raw) = window(Kind::Packets)?;
        let (owner, writer) = run.writer()?;
        writer.live.fetch_add(1, SeqCst); // a grow can reenter the writer
        if ACTIVE.load(SeqCst) != Kind::Packets as u32 {
            writer.live.fetch_sub(1, Release);
            return None;
        }
        writer.increment(bin, kind * 3);
        Some(Self { writer, owner, bin, first: kind * 3, raw })
    }

    pub(crate) fn finish(self, written: bool) {
        if writer_id() == Some(self.owner) {
            // Begin owns this bin even if the write finishes across the guard.
            self.writer.increment(self.bin, self.first + if written { 1 } else { 2 });
            fence(Acquire);
            if self.raw & 1 != 0 || self.raw != crate::gpu::flightrec::accepted_clock()
                || ACTIVE.load(Acquire) != Kind::Packets as u32
            {
                self.writer.boundary.fetch_add(1, Relaxed);
            }
        } else {
            self.writer.boundary.fetch_add(1, Relaxed);
        }
        self.writer.live.fetch_sub(1, Release);
    }
}

pub(super) struct Counts {
    pub(super) kind: Kind,
    pub(super) origin: u64,
    pub(super) cut: u64,
    pub(super) complete: bool,
    pub(super) unassigned: u64,
    pub(super) boundary: u64,
    pub(super) writers: u64,
    pub(super) bins: [[u64; SITES.len()]; BOUNDARY_COUNT],
}

pub(super) fn allocation() -> (usize, usize) {
    let runs = ENTRY_RUNS.get().into_iter().flatten().chain(PACKET_RUN.get());
    let bytes = runs.map(|run| std::mem::size_of_val(&*run.writers)).sum();
    if bytes == 0 {
        (0, 0)
    } else {
        (bytes, std::mem::size_of_val(&ENTRY_RUNS) + std::mem::size_of_val(&PACKET_RUN)
            + std::mem::size_of_val(&ACTIVE) + std::mem::size_of_val(&EMIT))
    }
}

pub(super) fn snapshot(kind: Kind) -> Option<Counts> {
    let run = run(kind)?;
    let origin = run.origin.load(Relaxed).checked_sub(1)?;
    let cut = run.cut.load(Acquire);
    let mut counts = Counts {
        kind, origin, cut, complete: cut != u64::MAX && cut / 2 >= origin + BOUNDARY_COUNT as u64,
        unassigned: run.unassigned.load(Relaxed), boundary: 0, writers: 0,
        bins: [[0; SITES.len()]; BOUNDARY_COUNT],
    };
    for writer in &run.writers {
        counts.complete &= writer.live.load(SeqCst) == 0;
        let mut active = false;
        for (bin, totals) in counts.bins.iter_mut().enumerate() {
            for (column, total) in totals.iter_mut().enumerate().take(kind.columns()) {
                let n = writer.counts[bin * SITES.len() + column].load(Relaxed);
                active |= n != 0;
                *total += n;
            }
        }
        counts.writers += u64::from(active);
        counts.boundary += writer.boundary.load(Relaxed);
    }
    if kind == Kind::Packets {
        counts.complete &= counts.bins.iter().all(|row| {
            row[..9].chunks_exact(3).all(|c| c[0].checked_sub(c[1]) == Some(c[2]))
        });
    }
    Some(counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bins_keep_leading_scored_and_guard_work_separate() {
        assert_eq!(bin_for(20, 38), None);
        assert_eq!(bin_for(20, 40), Some(0));
        for bin in 1..=8 {
            assert_eq!(bin_for(20, 40 + bin * 2), Some(bin as usize));
        }
        assert_eq!(bin_for(20, 58), Some(9));
        assert_eq!(bin_for(20, 60), None);
    }
}
