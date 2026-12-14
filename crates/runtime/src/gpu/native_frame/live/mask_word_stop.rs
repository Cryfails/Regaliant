//! An opt-in witness for the four bytes considered by a fatal CPU book decision.

use super::{Link, MAX_QUEUES, Mem, Refused, RefusedRing, Wait};
use crate::gpu::native_frame::submit::waits::Book;
use crate::gpu::native_frame::wordbook::CpuWordWitness;
use std::cell::Cell;
use std::fmt::Write as _;
use std::sync::atomic::Ordering;

#[derive(Clone, Copy, Debug)]
pub(super) struct CpObservation {
    pub addr: u64,
    pub slot: usize,
    pub batch: u64,
    pub mem_seq: u64,
}

pub(super) type PendingCp = [Option<CpObservation>; 2];

/// A four-byte read can touch two CP words. Observe metadata in the hook's existing pruned arena lookup.
pub(super) fn pending_cp(mem: &Mem, start: u64, end: u64) -> PendingCp {
    let mut words = PendingCp::default();
    for (out, (&addr, word)) in words.iter_mut().zip(mem.cp.range((start & !3)..end)) {
        *out = Some(CpObservation {
            addr,
            slot: word.slot,
            batch: word.batch,
            mem_seq: word.seq,
        });
    }
    words
}

#[derive(Clone, Copy)]
pub(super) struct Witness {
    start: u64,
    wait: Wait,
    book: Book,
    word: CpuWordWitness,
    map_gen: [u64; 2],
    completed_gpu_waits: [u64; MAX_QUEUES],
    cp_before_wait: PendingCp,
}

// The same CPU thread returns the verdict directly to its hook, which immediately invokes the fatal path.
thread_local! {
    static STOP: Cell<Option<Witness>> = const { Cell::new(None) };
}

pub(super) fn save(
    start: u64,
    wait: Wait,
    book: Book,
    word: CpuWordWitness,
    map_gen: [u64; 2],
    writers: &[(usize, u64)],
    cp_before_wait: PendingCp,
) {
    let mut completed_gpu_waits = [0; MAX_QUEUES];
    for &(slot, value) in writers {
        if let Some(out) = completed_gpu_waits.get_mut(slot) {
            *out = value;
        }
    }
    STOP.set(Some(Witness {
        start,
        wait,
        book,
        word,
        map_gen,
        completed_gpu_waits,
        cp_before_wait,
    }));
}

pub(super) fn take(start: u64, len: u64, wait: Wait) -> Option<Witness> {
    if len != 4 {
        return None;
    }
    STOP.take().filter(|w| w.start == start && w.wait == wait)
}

impl Witness {
    /// Resolve the stamps seen in the decision, even when a slot's current stamp has changed.
    pub(super) fn unknown_records(&self, ring: &RefusedRing) -> [Option<Refused>; MAX_QUEUES] {
        if !matches!(self.wait, Wait::UnknownWriter { .. }) {
            return [None; MAX_QUEUES];
        }
        std::array::from_fn(|slot| {
            let stamp = self.book.unknown[slot];
            if stamp == 0 {
                return None;
            }
            ring.get(stamp).filter(|r| r.slot == slot).copied()
        })
    }

    pub(super) fn unknown_line(
        &self,
        site: u64,
        records: &[Option<Refused>; MAX_QUEUES],
        writer: Option<&Refused>,
    ) -> Option<String> {
        let Wait::UnknownWriter { rseq, slot } = self.wait else {
            return None;
        };
        let start = self.start;
        let end = start.saturating_add(4);
        let store_backing = writer
            .and_then(|r| r.blocked_store)
            .map_or("no_store_word", |(store, _)| {
                current_direct_relation(self.map_gen, start, store)
            });
        let mut line = format!(
            "NFRAME LIVE cpu_word_unknown site={site:#x} range={start:#x}..{end:#x} selected={rseq}:{slot} history=latest_per_slot store_word_current_backing={store_backing}"
        );
        for (candidate_slot, (&stamp, record)) in self.book.unknown.iter().zip(records).enumerate() {
            if stamp == 0 {
                continue;
            }
            let _ = write!(line, " candidate=[slot={candidate_slot} rseq={stamp}");
            if let Some(r) = record {
                let cause = r.cause.unwrap_or("unretained");
                let _ = write!(
                    line,
                    " q={} seq={} packet={:#x} program={:016x} refusal={} cause={cause} would_ranges={}",
                    r.queue, r.seq, r.packet, r.program, r.name, r.ranges,
                );
                if let Some((lo, hi)) = r.would {
                    let relation = if lo < end && start < hi { "overlap" } else { "disjoint" };
                    let _ = write!(line, " first_va={lo:#x}..{hi:#x} first_va_relation={relation}");
                }
            } else {
                line.push_str(" record=unretained");
            }
            line.push(']');
        }
        Some(line)
    }

    pub(super) fn line(&self, site: u64, refusal: Option<&Refused>) -> String {
        let (kind, rseq, slot) = match self.wait {
            Wait::UnrunWriter { rseq, slot } => ("bounded", rseq, slot),
            Wait::UnknownWriter { rseq, slot } => ("unknown", rseq, slot),
            _ => unreachable!("only a word book STOP produces this witness"),
        };
        let notes = self
            .word
            .notes
            .iter()
            .flatten()
            .map(|n| format!("{:#x}..{:#x}@{}:{}", n.start, n.end, n.slot, n.rseq))
            .collect::<Vec<_>>()
            .join(",");
        let cp = self
            .cp_before_wait
            .iter()
            .flatten()
            .map(|w| {
                format!(
                    "{:#x}@slot{}:batch={}:mem_seq={}",
                    w.addr, w.slot, w.batch, w.mem_seq
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let start = self.start;
        let end = start.saturating_add(4);
        let [map_before, map_after] = self.map_gen;
        let mut line = format!(
            "NFRAME LIVE cpu_word_stop site={site:#x} range={start:#x}..{end:#x} refusal_stamp={kind} rseq={rseq} slot={slot} book_gen={} book_overflow={} notes=[{notes}] unknown_by_slot={:?} completed_gpu_waits={:?} cp_pending_before_wait=[{cp}] map_gen_before={map_before} map_gen_after={map_after} physical_alias=unresolved byte_producer=unproven",
            self.word.generation, self.word.overflow, self.book.unknown, self.completed_gpu_waits,
        );
        let Some(r) = refusal else {
            line.push_str(" refusal_record=unretained");
            return line;
        };
        let _ = write!(
            line,
            " refusal_q={} refusal_seq={} refusal_packet={:#x}",
            r.queue, r.seq, r.packet
        );
        if let Some(Link::Read { seen, latest }) = r.writer {
            let _ = write!(
                line,
                " input_read={:#x}+{:#x} input_known={} input_first={:?} input_issue_detail={:?} input_issue_unknown={:?} input_prepublish_latest={latest:?}",
                seen.range.base,
                seen.range.len,
                seen.known,
                seen.first,
                seen.detail_stamp,
                seen.unknown,
            );
        }
        if let Some((word, blocker)) = r.blocked_store {
            let relation = if word < end && start < word.saturating_add(4) {
                "intersects"
            } else {
                "disjoint"
            };
            let _ = write!(
                line,
                " store_word={word:#x} store_word_va={relation} store_blocker={blocker:?}"
            );
        }
        line
    }
}

/// The stores' descriptor input and the CPU read are four-byte windows. This
/// only compares current direct mappings. It does not locate the shader output.
fn current_direct_relation(mapping: [u64; 2], start: u64, store: u64) -> &'static str {
    use crate::mem::{MAP_GEN, MEM};

    let Some(mem) = MEM.try_lock() else {
        return "map_busy";
    };
    let now = MAP_GEN.load(Ordering::Acquire);
    if mapping != [now; 2] {
        return "map_changed";
    }
    direct_relation(start, store, |addr| mem.find(addr))
}

fn direct_relation<'a>(
    start: u64,
    store: u64,
    lookup: impl Fn(u64) -> Option<&'a crate::mem::Vma>,
) -> &'static str {
    use crate::mem::VmaKind;

    let direct_word = |addr: u64| {
        let vma = lookup(addr)?;
        if vma.kind != VmaKind::Direct || vma.prot == 0 || addr.checked_add(4)? > vma.end() {
            return None;
        }
        let lo = vma.phys.checked_add(addr.checked_sub(vma.start)?)?;
        Some(lo..lo.checked_add(4)?)
    };
    match (direct_word(start), direct_word(store)) {
        (Some(a), Some(b)) if a.start < b.end && b.start < a.end => "direct_overlap",
        (Some(_), Some(_)) => "direct_disjoint",
        _ => "direct_unresolved",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_word_unknown_stop_keeps_every_observed_slot_and_the_adjacent_range() {
        let mut witness = Witness {
            start: 0x1000,
            wait: Wait::UnknownWriter { rseq: 13, slot: 6 },
            book: Book { refused: None, unknown: [0; MAX_QUEUES] },
            word: CpuWordWitness::default(),
            map_gen: [0; 2],
            completed_gpu_waits: [0; MAX_QUEUES],
            cp_before_wait: [None; 2],
        };
        witness.book.unknown[4] = 7;
        witness.book.unknown[5] = 11;
        witness.book.unknown[6] = 13;
        let mut ring = RefusedRing::default();
        let record = |slot, queue, seq, would| Refused {
            blocked_store: None, slot, queue, seq, packet: 0x5000,
            program: 0x1234, name: "test_writer", detail: Default::default(), id: 0,
            addr: 0, flip: 1, writer: None, would: Some(would), ranges: 1,
            cause: Some("test_unresolved"),
        };
        ring.put(7, record(6, 80, 1, (0x1000, 0x1004)));
        ring.put(11, record(5, 64, 2, (0x1004, 0x1008)));
        ring.put(13, record(6, 80, 3, (0x0ffc, 0x1001)));
        let row = witness.unknown_line(0, &witness.unknown_records(&ring), None).unwrap();
        assert!(row.contains("selected=13:6 history=latest_per_slot"), "{row}");
        assert!(row.contains("candidate=[slot=4 rseq=7 record=unretained]"), "{row}");
        assert!(row.contains("candidate=[slot=5 rseq=11 q=64 seq=2"), "{row}");
        assert!(row.contains("first_va=0x1004..0x1008 first_va_relation=disjoint]"), "{row}");
        assert!(row.contains("candidate=[slot=6 rseq=13 q=80 seq=3"), "{row}");
        assert!(row.contains("first_va=0xffc..0x1001 first_va_relation=overlap]"), "{row}");
        witness.wait = Wait::UnrunWriter { rseq: 13, slot: 6 };
        assert!(witness.unknown_line(0, &witness.unknown_records(&ring), None).is_none());
    }

    #[test]
    fn cpu_word_unknown_stop_distinguishes_aliases_from_adjacent_direct_bytes() {
        use crate::mem::{Vma, VmaKind, PROT_CPU_READ};

        let vma = |start, phys| Vma {
            start, size: 0x1000, kind: VmaKind::Direct, prot: PROT_CPU_READ,
            phys, mtype: 0, name: String::new(), slots: 0, off: 0, born: 0,
        };
        let a = vma(0x1000, 0x4000);
        let b = vma(0x2000, 0x4000);
        let lookup = |addr| [&a, &b].into_iter().find(|v| v.start <= addr && addr < v.end());
        assert_eq!(direct_relation(0x1000, 0x2000, lookup), "direct_overlap");
        assert_eq!(direct_relation(0x1000, 0x2004, lookup), "direct_disjoint");
        assert_eq!(direct_relation(0x1000, 0x2ffe, lookup), "direct_unresolved");
        assert_eq!(direct_relation(0x1000, 0x3000, lookup), "direct_unresolved");
    }
}
