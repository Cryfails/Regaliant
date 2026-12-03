use super::{Part, Scratch, Walk};
use super::super::rres_w2::Detail;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use parking_lot::RwLock;

const RANGE_ROWS: usize = 32_768;
static WINDOW: RwLock<Option<Log>> = RwLock::new(None);

struct Log {
    epoch: u64,
    range_count: AtomicU64,
    ranges: Box<[Detail<Ranges>]>,
}

#[derive(Clone, Copy)]
struct Ranges {
    walk: Walk,
    first: usize,
    shortened: bool,
    counts: [u32; 5],
}

impl Ranges {
    fn count(scratch: Option<&Scratch>) -> [u32; 5] {
        let mut counts = [0; 5];
        if let Some(scratch) = scratch {
            for probe in &scratch.ranges {
                let resolved = matches!(probe.answer, Some(Ok(_)));
                counts[0] += 1;
                counts[1] += u32::from(resolved);
                counts[2] += u32::from(probe.reached);
                counts[3] += u32::from(probe.reached && resolved);
                counts[4] += u32::from(probe.compared);
            }
        }
        counts
    }

    fn render(&self, out: &mut String, label: &str, view: &str) {
        let (epoch, producer, walk) = self.walk;
        let first = self.first;
        let shortened = u8::from(self.shortened);
        let [prepared, prepared_resolved, reached, reached_resolved, witnessed] = self.counts;
        let _ = writeln!(out, "NPASS RRES_PART_RANGES label={label} view={view} epoch={epoch} producer={producer} walk={walk} first={first} shortened={shortened} prepared={prepared} prepared_resolved={prepared_resolved} reached={reached} reached_resolved={reached_resolved} witnessed={witnessed}");
    }
}

pub(in crate::gpu::native_pass) fn arm(epoch: u64) {
    *WINDOW.write() = Some(Log {
        epoch,
        range_count: AtomicU64::new(0),
        ranges: (0..RANGE_ROWS).map(|_| Detail::default()).collect(),
    });
}

pub(super) fn ranges(part: &Part, scratch: Option<&Scratch>) {
    let Some(window) = WINDOW.try_read() else { return; };
    let Some(log) = window.as_ref().filter(|log| log.epoch == part.walk.0) else { return; };
    let next = log.range_count.fetch_add(1, Relaxed);
    if let Some(slot) = log.ranges.get(next as usize) {
        slot.save(Ranges { walk: part.walk, first: part.first, shortened: part.shortened, counts: Ranges::count(scratch) });
    }
}

pub(super) fn render(out: &mut String, label: &str, view: &str, epoch: u64, parts: u64) {
    let mut window = WINDOW.write();
    let mut published = 0_u64;
    if window.as_ref().is_some_and(|log| log.epoch == epoch) && let Some(log) = window.take() {
        drop(window);
        for row in log.ranges.iter().take(log.range_count.load(Relaxed) as usize).filter_map(Detail::read) {
            row.render(out, label, view);
            published += 1;
        }
    }
    let lost = parts.saturating_sub(published);
    let _ = writeln!(out, "NPASS RRES_PART_RANGES_TOTAL label={label} view={view} parts={parts} published={published} lost={lost} capacity={RANGE_ROWS}");
}

#[cfg(test)]
#[test]
fn rres_w_shortened_part_reports_unreached_prepared_ranges() {
    use super::{Handle, IndexRange};
    let mut scratch = Scratch::new();
    scratch.fill((0..3).map(|i| (0, Ok(Some(IndexRange { base: 0x1000 + 4 * i, bytes: 4 })))));
    for probe in &mut scratch.ranges { probe.answer = Some(Ok(Handle([1, 0, 4]))); }
    for i in 0..2 {
        scratch.reach_index(i);
        scratch.ranges[i].compared = true;
    }
    let mut out = String::new();
    Ranges { walk: (8, 2, 3), first: 0, shortened: true, counts: Ranges::count(Some(&scratch)) }.render(&mut out, "W0", "6");
    assert!(out.contains("shortened=1 prepared=3 prepared_resolved=3 reached=2 reached_resolved=2 witnessed=2"));
    scratch.reach_index(2);
    scratch.ranges[2].compared = true;
    Ranges { walk: (8, 2, 4), first: 0, shortened: false, counts: Ranges::count(Some(&scratch)) }.render(&mut out, "W0", "6");
    assert!(out.contains("shortened=0 prepared=3 prepared_resolved=3 reached=3 reached_resolved=3 witnessed=3"));
}
