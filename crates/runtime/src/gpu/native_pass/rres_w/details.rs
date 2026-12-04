use super::{Part, Scratch, Walk};
use super::super::rres_w2::Detail;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use parking_lot::RwLock;

const RANGE_ROWS: usize = 32_768;
const MOVE_ROWS: usize = 8192;
static WINDOW: RwLock<Option<Log>> = RwLock::new(None);

struct Log {
    epoch: u64,
    range_count: AtomicU64,
    ranges: Box<[Detail<Ranges>]>,
    move_count: AtomicU64,
    moves: Box<[Detail<Move>]>,
}

#[derive(Clone, Copy)]
pub(super) struct Move {
    walk: Walk,
    first: usize,
    member: usize,
    at: u64,
    opcode: u32,
    operation: Option<(&'static str, &'static str)>,
    from: u64,
    to: u64,
}

impl Move {
    pub(super) fn closed(part: &Part, at: u64, opcode: u32, from: u64, site: &'static str, reason: &'static str) -> Self {
        let site = if site == "submit_for" && reason == "full" { "reserve" } else { site };
        Self { walk: part.walk, first: part.first, member: part.last, at, opcode, operation: Some((site, reason)), from, to: from }
    }

    pub(super) fn unattributed(part: &Part, at: u64, opcode: u32, to: u64) -> Self {
        Self { walk: part.walk, first: part.first, member: part.last, at, opcode,
            operation: None, from: part.batch.unwrap_or(to), to }
    }

    fn render(self, out: &mut String, label: &str, view: &str) {
        let (epoch, producer, walk) = self.walk;
        let Self { first, member, at, opcode, from, to, .. } = self;
        let (site, reason) = self.operation.unwrap_or(("unknown", "unknown"));
        let phase = if self.operation.is_some() { "before_first" } else { "unknown" };
        let _ = writeln!(out, "NPASS RRES_MOVE label={label} view={view} part={epoch}/{producer}/{walk}/{first} member={member} at={at:#x} opcode={opcode:#x} operation={site}/{reason} from_batch={from} to_batch={to} phase={phase} claims=0");
    }
}

#[derive(Default)]
pub(super) struct Closes { pending: Option<Move>, last: Option<u64> }
impl Closes {
    pub(super) fn last(&self) -> Option<u64> { self.last }
    pub(super) fn discard_pending(&mut self) { self.pending = None; }
    pub(super) fn close(&mut self, close: Move) { self.pending = Some(close); }
    pub(super) fn reopen(&mut self, to: u64) -> Option<Move> {
        let mut close = self.pending.take().filter(|close| close.from != to)?;
        close.to = to;
        self.last = Some(to);
        Some(close)
    }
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
            for probe in scratch.ranges.iter(&scratch.ids) {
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
        move_count: AtomicU64::new(0),
        moves: (0..MOVE_ROWS).map(|_| Detail::default()).collect(),
    });
}

pub(in crate::gpu::native_pass) fn discard() {
    drop(WINDOW.write().take());
}

pub(super) fn movement(epoch: u64, movement: Move) {
    let Some(window) = WINDOW.try_read() else { return; };
    let Some(log) = window.as_ref().filter(|log| log.epoch == epoch) else { return; };
    let next = log.move_count.fetch_add(1, Relaxed);
    if let Some(slot) = log.moves.get(next as usize) { slot.save(movement); }
}

pub(super) fn ranges(part: &Part, scratch: Option<&Scratch>) {
    let Some(window) = WINDOW.try_read() else { return; };
    let Some(log) = window.as_ref().filter(|log| log.epoch == part.walk.0) else { return; };
    let next = log.range_count.fetch_add(1, Relaxed);
    if let Some(slot) = log.ranges.get(next as usize) {
        slot.save(Ranges { walk: part.walk, first: part.first, shortened: part.shortened, counts: Ranges::count(scratch) });
    }
}

pub(super) fn render(out: &mut String, label: &str, view: &str, epoch: u64, parts: u64, moved: u64) {
    let mut window = WINDOW.write();
    let mut published = 0_u64;
    let (mut events, mut detailed, mut unknown) = (0_u64, 0_u64, 0_u64);
    if window.as_ref().is_some_and(|log| log.epoch == epoch) && let Some(log) = window.take() {
        drop(window);
        for row in log.ranges.iter().take(log.range_count.load(Relaxed) as usize).filter_map(Detail::read) {
            row.render(out, label, view);
            published += 1;
        }
        events = log.move_count.load(Relaxed);
        for row in log.moves.iter().take(events as usize).filter_map(Detail::read) {
            row.render(out, label, view);
            detailed += 1;
            unknown += u64::from(row.operation.is_none());
        }
    }
    let lost = parts.saturating_sub(published);
    let _ = writeln!(out, "NPASS RRES_PART_RANGES_TOTAL label={label} view={view} parts={parts} published={published} lost={lost} capacity={RANGE_ROWS}");
    let lost = events.max(moved).saturating_sub(detailed);
    let _ = writeln!(out, "NPASS RRES_MOVE_DETAIL_TOTAL label={label} view={view} parts={moved} events={events} detailed={detailed} unknown={unknown} lost={lost} capacity={MOVE_ROWS}");
}

#[cfg(test)]
#[test]
fn rres_w_shortened_part_reports_unreached_prepared_ranges() {
    use super::{Handle, IndexRange};
    let mut scratch = Scratch::new();
    scratch.fill((0..3).map(|i| (0, Ok(Some(IndexRange { base: 0x1000 + 4 * i, bytes: 4 })))));
    for i in 0..scratch.ranges.len() {
        scratch.ranges.get_mut(i, &scratch.ids).unwrap().answer = Some(Ok(Handle([1, 0, 4])));
    }
    for i in 0..2 {
        scratch.reach_index(i);
        scratch.ranges.get_mut(i, &scratch.ids).unwrap().compared = true;
    }
    let mut out = String::new();
    Ranges { walk: (8, 2, 3), first: 0, shortened: true, counts: Ranges::count(Some(&scratch)) }.render(&mut out, "W0", "6");
    assert!(out.contains("shortened=1 prepared=3 prepared_resolved=3 reached=2 reached_resolved=2 witnessed=2"));
    scratch.reach_index(2);
    scratch.ranges.get_mut(2, &scratch.ids).unwrap().compared = true;
    Ranges { walk: (8, 2, 4), first: 0, shortened: false, counts: Ranges::count(Some(&scratch)) }.render(&mut out, "W0", "6");
    assert!(out.contains("shortened=0 prepared=3 prepared_resolved=3 reached=3 reached_resolved=3 witnessed=3"));
}

#[cfg(test)]
#[test]
fn rres_w_forced_move_reports_close_and_new_serial_against_stable_control() {
    let mut timeline = Closes::default();
    assert!(timeline.reopen(29).is_none());
    let close = Move { walk: (5, 2, 10), first: 1, member: 2, at: 0x1014, opcode: 0x38,
        operation: Some(("reserve", "full")), from: 29, to: 29 };
    timeline.close(close);
    assert!(timeline.reopen(29).is_none());
    assert_eq!(timeline.last(), None);
    timeline.close(close);
    let mut out = String::new();
    timeline.reopen(30).unwrap().render(&mut out, "W0", "1");
    assert_eq!(timeline.last(), Some(30));
    assert!(timeline.reopen(30).is_none());
    assert!(out.contains("operation=reserve/full from_batch=29 to_batch=30 phase=before_first claims=0"));
}
