use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;

use crate::gpu::native_frame::effects::Host;

#[derive(Clone)]
pub(super) struct Buffer {
    pub record: usize,
    pub addr: u64,
    pub dwords: u32,
    pub words: Vec<u32>,
    pub consumed: bool,
}

pub(super) struct Root {
    pub direct: Buffer,
    pub indirect: Vec<Buffer>,
}

pub(super) struct Submission {
    /// Frame-wide occurrence in the trace, in START order.
    pub occurrence: usize,
    pub roots: VecDeque<Root>,
}

pub(super) type Queues = BTreeMap<u32, VecDeque<Submission>>;

static FRAME: Mutex<Option<Frame>> = Mutex::new(None);
thread_local! {
    static ACTIVE: RefCell<Option<Active>> = const { RefCell::new(None) };
}

struct Frame {
    queues: Queues,
    report: Arc<Report>,
}

#[derive(Default)]
pub(super) struct Report {
    stop: OnceLock<String>,
    fault: OnceLock<String>,
    difference: OnceLock<String>,
}

impl Report {
    pub fn reader_stopped(&self) -> bool {
        self.stop.get().is_some()
    }

    pub fn check(&self, frame: usize) {
        if let Some(diff) = self.difference.get() {
            println!("joined frame {frame} first differing command word in guest backing: {diff}");
        }
        assert!(
            self.stop.get().is_none() && self.fault.get().is_none(),
            "joined frame {frame} command replay failed. Reader stop: {:?}. Command evidence: {:?}",
            self.stop.get(),
            self.fault.get()
        );
    }
}

pub(super) fn install(queues: Queues) -> Arc<Report> {
    let report = Arc::new(Report::default());
    assert!(
        FRAME
            .lock()
            .replace(Frame {
                queues,
                report: report.clone()
            })
            .is_none()
    );
    report
}

pub(super) fn finish() {
    let Frame { queues, report } = FRAME
        .lock()
        .take()
        .expect("installed frame command evidence");
    for (queue, submissions) in queues {
        if let Some(submission) = submissions.front() {
            let _ = report.fault.set(format!(
                "queue {queue:#x} did not start recorded submission {}",
                submission.occurrence
            ));
        }
    }
}

struct Active {
    queue: u32,
    batch: u64,
    submission: Option<Submission>,
    indirect: Vec<Buffer>,
    report: Arc<Report>,
}

impl Active {
    fn label(&self) -> String {
        let occurrence = self.submission.as_ref().map(|sub| sub.occurrence);
        format!(
            "queue {:#x} submission {occurrence:?} (replay batch {})",
            self.queue, self.batch
        )
    }

    fn fault(&self, reason: &str, addr: u64, dwords: u32) {
        let _ = self.report.fault.set(format!(
            "{} fetch {addr:#x}+{dwords:#x} dwords: {reason}",
            self.label()
        ));
    }

    fn check_indirect(&self) {
        if let Some(missing) = self.indirect.iter().find(|buffer| !buffer.consumed) {
            self.fault(
                "recorded indirect buffer was never fetched",
                missing.addr,
                missing.dwords,
            );
        }
    }

    fn select(
        &mut self,
        direct: bool,
        addr: u64,
        size: u32,
    ) -> Result<Option<Buffer>, &'static str> {
        if self.submission.is_none() {
            return Err("joined_command_submission_missing");
        }
        if direct {
            self.check_indirect();
            let root = self
                .submission
                .as_mut()
                .unwrap()
                .roots
                .pop_front()
                .ok_or("joined_command_root_missing")?;
            if (addr, size) != (root.direct.addr, root.direct.dwords) {
                return Err("joined_command_root_changed");
            }
            self.indirect = root.indirect;
            return Ok(Some(root.direct));
        }
        let mut candidates = self
            .indirect
            .iter()
            .enumerate()
            .filter(|(_, buffer)| buffer.addr == addr)
            .peekable();
        if candidates.peek().is_none() {
            // No recorded identity for this fetch. The reader keeps its guarded
            // live path, while the fixture refuses to certify the frame.
            self.fault("no recorded indirect buffer at this address", addr, size);
            return Ok(None);
        }
        // The trace emits descendants first and does not give their call sites.
        // Repeated equal records can be counted. Conflicting words are ambiguous.
        let mut matching = candidates.filter(|(_, buffer)| buffer.dwords == size);
        let (index, first) = matching
            .next()
            .ok_or("joined_command_indirect_length_changed")?;
        let mut next = (!first.consumed).then_some(index);
        for (index, other) in matching {
            if first.words != other.words {
                return Err("joined_command_indirect_ambiguous");
            }
            if next.is_none() && !other.consumed {
                next = Some(index);
            }
        }
        let next = &mut self.indirect[next.ok_or("joined_command_indirect_refetch")?];
        next.consumed = true;
        Ok(Some(next.clone()))
    }
}

/// Only the actual queue worker enters this scope. The registration pre-pass,
/// fixture census and all other readers keep their own command source.
pub(in crate::gpu::native_frame) fn begin(queue: u32, batch: u64) -> Option<SubmissionScope> {
    let mut slot = FRAME.lock();
    let frame = slot.as_mut()?;
    Some(SubmissionScope::enter(Active {
        queue,
        batch,
        submission: frame.queues.get_mut(&queue).and_then(VecDeque::pop_front),
        indirect: Vec::new(),
        report: frame.report.clone(),
    }))
}

pub(in crate::gpu::native_frame) struct SubmissionScope;

impl SubmissionScope {
    fn enter(active: Active) -> Self {
        ACTIVE.with_borrow_mut(|slot| assert!(slot.replace(active).is_none()));
        Self
    }
}

impl Drop for SubmissionScope {
    fn drop(&mut self) {
        ACTIVE.with_borrow_mut(|slot| {
            let active = slot.take().unwrap();
            active.check_indirect();
            if let Some(root) = active.submission.as_ref().and_then(|sub| sub.roots.front()) {
                active.fault(
                    "recorded direct buffer was never fetched",
                    root.direct.addr,
                    root.direct.dwords,
                );
            }
        });
    }
}

pub(in crate::gpu::native_frame) fn fetch(
    host: &dyn Host,
    direct: bool,
    addr: u64,
    size: u32,
) -> Result<Option<Vec<u32>>, &'static str> {
    ACTIVE.with_borrow_mut(|slot| {
        let Some(active) = slot.as_mut() else { return Ok(None) };
        let buffer = match active.select(direct, addr, size) {
            Ok(Some(buffer)) => buffer,
            Ok(None) => return Ok(None),
            Err(why) => {
                active.fault(why, addr, size);
                return Err(why);
            }
        };
        if buffer.words.len() != size as usize {
            return Err("joined_command_words_missing");
        }
        // Walk already proved the range mapped. Sample the backing for diagnosis
        // only. It remains the source for labels, descriptors and other data.
        if active.report.difference.get().is_none() {
            let view = host.view(addr, u64::from(size));
            for (i, &expected) in buffer.words.iter().enumerate() {
                let at = addr + 4 * i as u64;
                let backing = view.as_ref().map_or_else(|| host.rd32(at), |view| view.get(i));
                if backing != expected {
                    let _ = active.report.difference.set(format!(
                        "{} trace record {} address {at:#x} word {i}: backing={backing:#010x} recorded={expected:#010x}",
                        active.label(), buffer.record
                    ));
                    break;
                }
            }
        }
        Ok(Some(buffer.words))
    })
}

pub(in crate::gpu::native_frame) fn note_stop(why: &'static str, addr: u64) {
    ACTIVE.with_borrow(|slot| {
        if let Some(active) = slot.as_ref() {
            let _ = active
                .report
                .stop
                .set(format!("{} at {addr:#x}: {why}", active.label()));
        }
    });
}

pub(in crate::gpu::native_frame) fn note_live_tail(start: u64, end: u64) {
    ACTIVE.with_borrow(|slot| {
        if let Some(active) = slot.as_ref() {
            let _ = active.report.fault.set(format!(
                "{}: the trace does not attest to live commands at {start:#x}..{end:#x} after REWIND",
                active.label()
            ));
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::{
        GFX,
        native_frame::{
            effects::{LabelBook, SparseHost},
            file_host::Save,
            reader::Reader,
            trace::{KIND_INDIRECT_BUFFER, KIND_SUBMISSION_BUFFER, KIND_SUBMISSION_START, Record},
        },
    };

    use super::super::capture::command_occurrences;

    const COMMAND: u64 = 0x1000;
    const LABEL: u64 = 0x11fc;
    const INDIRECT: u64 = 0x2000;
    const OUTPUT: u64 = 0x3000;

    fn start(queue: u32) -> Record {
        Record {
            queue,
            kind: KIND_SUBMISSION_START,
            base: 0,
            words: Vec::new(),
        }
    }

    fn record(queue: u32, kind: u32, base: u64, words: &[u32]) -> Record {
        Record {
            queue,
            kind,
            base,
            words: words.to_vec(),
        }
    }

    fn select(submission: Submission) -> (SubmissionScope, Arc<Report>) {
        let report = Arc::new(Report::default());
        let active = Active {
            queue: GFX,
            batch: 1,
            submission: Some(submission),
            indirect: Vec::new(),
            report: report.clone(),
        };
        (SubmissionScope::enter(active), report)
    }

    #[test]
    fn command_words_follow_queue_submission_and_buffer_occurrences() {
        let compute = 32;
        let first = [0xc0001000, 0x12345678];
        let second = [0xc0001000, 0x87654321];
        let third = [0xc0001000, 0xfeedcafe];
        let mut queues = command_occurrences(vec![
            start(GFX),
            start(compute),
            record(GFX, KIND_SUBMISSION_BUFFER, COMMAND, &first),
            record(compute, KIND_SUBMISSION_BUFFER, COMMAND, &third),
            record(GFX, KIND_SUBMISSION_BUFFER, COMMAND, &second),
            start(GFX),
            record(GFX, KIND_SUBMISSION_BUFFER, COMMAND, &third),
        ])
        .unwrap();
        assert_eq!(queues[&compute][0].occurrence, 1);
        let gfx = queues.get_mut(&GFX).unwrap();
        let host = SparseHost::new();
        host.put(COMMAND, &first);
        let (scope, report) = select(gfx.pop_front().unwrap());
        assert_eq!(fetch(&host, true, COMMAND, 2), Ok(Some(first.to_vec())));
        assert_eq!(fetch(&host, true, COMMAND, 2), Ok(Some(second.to_vec())));
        drop(scope);
        report.check(0);
        let diff = report.difference.get().unwrap();
        assert!(
            diff.contains("address 0x1004 word 1: backing=0x12345678 recorded=0x87654321"),
            "{diff}"
        );
        let next = gfx.pop_front().unwrap();
        assert_eq!(next.occurrence, 2);
        let (scope, report) = select(next);
        assert_eq!(fetch(&host, true, COMMAND, 2), Ok(Some(third.to_vec())));
        drop(scope);
        report.check(0);
    }

    #[test]
    fn reader_uses_recorded_packets_and_keeps_an_adjacent_gpu_word() {
        const PUBLISHED: u32 = 0x5432;
        // Wait on a word published on the same page, then write an observable result.
        let mut commands = vec![0xc0053c00, 0x13, LABEL as u32, 0, PUBLISHED, u32::MAX, 4];
        commands.extend([0xc0033700, 5 << 8, OUTPUT as u32, 0, 0xfeed]);
        let host = Arc::new(SparseHost::new());
        let mut stale = commands.clone();
        stale[4] -= 2;
        host.put(COMMAND, &stale);
        host.wr32(LABEL, PUBLISHED);
        let mut queues = command_occurrences(vec![
            start(GFX),
            record(GFX, KIND_SUBMISSION_BUFFER, COMMAND, &commands),
        ])
        .unwrap();
        let (scope, report) = select(queues.get_mut(&GFX).unwrap().pop_front().unwrap());
        let mut reader = Reader::new(
            "joined command control",
            GFX,
            false,
            host.clone(),
            Arc::new(LabelBook::default()),
        );
        reader.run_submission(&[(COMMAND, commands.len() as u32)]);
        drop(scope);
        report.check(0);
        assert_eq!(host.get(OUTPUT), 0xfeed);
        assert_eq!(host.get(LABEL), PUBLISHED);
        assert_eq!(host.get(COMMAND + 16), stale[4]);
    }

    #[test]
    fn indirect_refetches_require_matching_unambiguous_evidence() {
        let host = SparseHost::new();
        let run = |indirect: &[&[u32]],
                   checks: &[(u32, Result<Option<Vec<u32>>, &'static str>)]| {
            let mut records = vec![start(GFX)];
            records.extend(
                indirect
                    .iter()
                    .map(|words| record(GFX, KIND_INDIRECT_BUFFER, INDIRECT, words)),
            );
            records.push(record(GFX, KIND_SUBMISSION_BUFFER, COMMAND, &[0x80000000]));
            let mut queues = command_occurrences(records).unwrap();
            let (scope, _) = select(queues.get_mut(&GFX).unwrap().pop_front().unwrap());
            assert!(fetch(&host, true, COMMAND, 1).unwrap().is_some());
            for (size, expected) in checks {
                assert_eq!(&fetch(&host, false, INDIRECT, *size), expected);
            }
            drop(scope);
        };
        run(
            &[&[1, 2], &[1, 3]],
            &[(2, Err("joined_command_indirect_ambiguous"))],
        );
        run(
            &[&[1, 2]],
            &[(3, Err("joined_command_indirect_length_changed"))],
        );
        run(
            &[&[1, 2]],
            &[
                (2, Ok(Some(vec![1, 2]))),
                (2, Err("joined_command_indirect_refetch")),
            ],
        );
    }

    #[test]
    fn reader_stop_is_captured_before_batch_completion() {
        let host = Arc::new(SparseHost::new());
        let queues = command_occurrences(vec![
            start(GFX),
            record(GFX, KIND_SUBMISSION_BUFFER, COMMAND, &[0x40000000]),
        ])
        .unwrap();
        let report = install(queues);
        let scope = begin(GFX, 1).unwrap();
        let mut reader = Reader::new(
            "joined stop control",
            GFX,
            false,
            host,
            Arc::new(LabelBook::default()),
        );
        reader.run_submission(&[(COMMAND, 1)]);
        assert!(report.reader_stopped());
        assert!(
            report
                .stop
                .get()
                .unwrap()
                .contains("at 0x1000: bad_packet_header")
        );
        drop(scope);
        finish();
    }

    #[test]
    fn captured_frame_transitions_use_their_own_words() {
        let Some(saves) = std::env::var_os("RPERF_JOINED_SAVES") else {
            return;
        };
        let saves = std::path::Path::new(&saves);
        let host = SparseHost::new();
        let fetch_checks = |save: &Save, frame, checks: &[(u64, &[u32])]| {
            let mut queues = command_occurrences(save.records(frame).unwrap()).unwrap();
            let mut checked = vec![false; checks.len()];
            for sub in queues.get_mut(&GFX).unwrap().drain(..) {
                let requests: Vec<_> = sub
                    .roots
                    .iter()
                    .map(|root| (root.direct.addr, root.direct.dwords))
                    .collect();
                let (scope, report) = select(sub);
                for (addr, size) in requests {
                    let words = fetch(&host, true, addr, size).unwrap().unwrap();
                    for (i, &(at, expected)) in checks.iter().enumerate() {
                        if let Some(offset) = at.checked_sub(addr).filter(|delta| delta % 4 == 0) {
                            let index = (offset / 4) as usize;
                            if let Some(words) = words.get(index..index + expected.len()) {
                                assert_eq!(words, expected, "frame {frame} packet at {at:#x}");
                                checked[i] = true;
                            }
                        }
                    }
                }
                drop(scope);
                assert!(report.fault.get().is_none());
            }
            assert!(
                checked.into_iter().all(|found| found),
                "missing command words in frame {frame}"
            );
        };
        let title = Save::open(&saves.join("title-5357289c")).unwrap();
        fetch_checks(
            &title,
            2,
            &[(0x11ddc00028, &[0x96e]), (0x11ded00010, &[0x96e])],
        );
        let lifetime = Save::open(&saves.join("4-2-v6-0e11cdec")).unwrap();
        fetch_checks(
            &lifetime,
            2,
            &[
                (0x13af200028, &[0x16a2]),
                (0x13afd00010, &[0x16a2]),
                (0x13b2600010, &[0x16a2]),
                (0x100430d278, &[0x16a3]),
            ],
        );
        fetch_checks(&lifetime, 3, &[(0x13b5f00000, &[0xc0053c00])]);
    }
}
