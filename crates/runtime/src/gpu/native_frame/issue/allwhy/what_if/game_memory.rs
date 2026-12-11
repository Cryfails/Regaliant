//! Reads of the game's own memory, counted once per command (fixm4unrec).
//! A read whose bytes no executed command wrote in the frame (`Unrecorded::NoWriter`, the answer `writer_unrecorded`) reads
//! the game's own memory, which is a valid source: it is no refusal, no taint and no per-read line. Every site that asks the
//! executed-write log about a command's read feeds its tally here, and the report writes ONE line per command:
//! `writer_unrecorded_game_memory <command> reads=<n> bytes=<b>`, with nothing for a command that has none.
//!
//! A read is one distinct byte span the command asked about (the same span asked again by another decision of the command
//! is the same read). `bytes` is the union of the bytes no executed command wrote over those reads, so two reads that
//! overlap count their shared bytes once. Only `NoWriter` is game memory: a pending, failed or unproved record is a
//! different answer and is not counted. Reads of the frame start (no command) are one line named `frame`.
//!
//! Cost: a tally of a query adds nothing while its pieces all have writers (one match per piece); a read with unrecorded
//! pieces costs one set insert and one interval merge, bounded by the distinct reads of the command. The report is one
//! line per command that has any.
use super::super::writer_log::{Attribution, Unrecorded};
use super::{At, Command};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;
use std::ops::Range;

/// The report line's name.
pub(in crate::gpu::native_frame) const LINE: &str = "writer_unrecorded_game_memory";

/// The unrecorded pieces one query found, each with the read span that asked. Empty (and allocation free) when every
/// byte had a writer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Tally {
    pieces: Vec<(Range<u64>, Range<u64>)>,
}

impl Tally {
    /// Call from the visit closure of the query over `read`: one piece of its answer.
    pub(crate) fn piece(&mut self, read: &Range<u64>, bytes: &Range<u64>, result: &Attribution<'_>) {
        if matches!(result, Attribution::Unrecorded(Unrecorded::NoWriter)) && bytes.start < bytes.end {
            self.pieces.push((read.clone(), bytes.clone()));
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// Move another query's pieces in (a site that returns the tally of several queries).
    pub(crate) fn absorb(&mut self, other: Tally) {
        self.pieces.extend(other.pieces);
    }
}

#[derive(Default)]
struct Counter {
    reads: BTreeSet<(u64, u64)>,
    /// Disjoint, non-adjacent byte intervals: start to end.
    bytes: BTreeMap<u64, u64>,
}

impl Counter {
    fn add(&mut self, read: &Range<u64>, bytes: &Range<u64>) {
        self.reads.insert((read.start, read.end));
        self.add_bytes(bytes);
    }

    fn add_bytes(&mut self, bytes: &Range<u64>) {
        let (mut start, mut end) = (bytes.start, bytes.end);
        if let Some((&before, &before_end)) = self.bytes.range(..=start).next_back()
            && before_end >= start
        {
            start = before;
            end = end.max(before_end);
            self.bytes.remove(&before);
        }
        while let Some((&next, &next_end)) = self.bytes.range(start..=end).next() {
            end = end.max(next_end);
            self.bytes.remove(&next);
        }
        self.bytes.insert(start, end);
    }

    fn total(&self) -> u64 {
        self.bytes.iter().map(|(start, end)| end - start).sum()
    }
}

/// The frame's counters: one per command, and one for reads that belong to no command.
#[derive(Default)]
pub(crate) struct GameMemory {
    commands: BTreeMap<Option<At>, Counter>,
}

impl GameMemory {
    /// The commands with a counter (fixm4mem6: a whatif_held bucket).
    pub(crate) fn commands(&self) -> usize {
        self.commands.len()
    }

    /// Feed one query's unrecorded pieces to the command's counter (`None`: no command, the frame's).
    pub(crate) fn add(&mut self, at: Option<At>, tally: &Tally) {
        if tally.is_empty() {
            return;
        }
        let counter = self.commands.entry(at).or_default();
        for (read, bytes) in &tally.pieces {
            counter.add(read, bytes);
        }
    }

    /// Take another collector's counters in (the image visits of a command, drained into the frame's scope).
    pub(crate) fn absorb(&mut self, other: &mut GameMemory) {
        for (at, counter) in std::mem::take(&mut other.commands) {
            let into = self.commands.entry(at).or_default();
            for (start, end) in counter.bytes {
                into.add_bytes(&(start..end));
            }
            into.reads.extend(counter.reads);
        }
    }

    /// `(reads, bytes)` of one command, `None` when it read no game memory.
    #[cfg(test)]
    pub(crate) fn of(&self, at: Option<At>) -> Option<(usize, u64)> {
        self.commands.get(&at).map(|counter| (counter.reads.len(), counter.total()))
    }

    /// One line per command that has any, in command order; nothing for one that has none.
    pub(crate) fn report(&self, text: &mut String) {
        for (at, counter) in &self.commands {
            let reads = counter.reads.len();
            let bytes = counter.total();
            match at {
                Some(at) => { let _ = writeln!(text, "{LINE} {} reads={reads} bytes={bytes}", Command(*at)); }
                None => { let _ = writeln!(text, "{LINE} frame reads={reads} bytes={bytes}"); }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::wifdraw::{DrawRule, Visit, attach_t, stage_t, writer_set_t};
    use super::super::{GuestRange, Scope};
    use super::*;
    use crate::gpu::native_frame::issue::allwhy::writer_log::{
        ExecutedWrite, Extent, Predication, ReadVersion, ReadWriters, Resource, Strength, WriterFence, WriterFences, WriterOwner,
    };
    use crate::gpu::native_frame::issue::allwhy::{CollectWithWhatIf as D, ReplayDiagnostics, WriterView};
    use crate::gpu::native_frame::issue::seam::Unrun;
    use rdna::seal::Run;

    const WRITTEN: Range<u64> = 0x2000..0x2010;
    const AT: At = At { queue: 0, submit: 2, seq: 9, packet: 0x1000 };

    /// A view at which one executed command has written `WRITTEN` and nothing else; the recorder is kept for the image source.
    fn view() -> (WriterFences, WriterView) {
        let mut collected = D::start(&Default::default(), 3);
        let frame = D::collecting(&mut collected);
        let mut recorder = WriterFences::default();
        recorder.attach(frame);
        let unrun = Unrun::default();
        let write = frame.reserve_writer(&unrun, Extent::exact(GuestRange { base: WRITTEN.start, len: WRITTEN.end - WRITTEN.start }).unwrap(),
            ExecutedWrite {
                owner: Some(WriterOwner { at: At { queue: 0, submit: 2, seq: 1, packet: 0x1000 }, opcode: 0 }),
                strength: Strength::Definite, resource: Resource::Buffer, predication: Predication::Unconditional, origin: None,
            }, false);
        frame.finish_writer(write, true);
        recorder.finish(true);
        let view = frame.writer_read_view(&unrun, None);
        (recorder, view)
    }

    fn line(scope: &Scope) -> String {
        let mut text = String::new();
        scope.game_memory.report(&mut text);
        text
    }

    const RULE: DrawRule = DrawRule::new("draw.test", "-", "test");

    /// A command with three unrecorded reads writes one line with reads=3 and the byte total; the same reads asked
    /// again by another decision of the command are the same reads.
    #[test]
    fn fixm4unrec_three_unrecorded_reads_are_one_line() {
        let (_recorder, view) = view();
        let mut scope = Scope::seal_fixture();
        let reads = [(0x5000, 16), (0x6000, 8), (0x7000, 4), (WRITTEN.start, 16)];
        for _ in 0..2 {
            let mut visit = Visit { at: AT, scope: &mut scope };
            // The writer set is asked for the stage's descriptor reads: strict answer unchanged (no provenance).
            assert!(stage_t::ordered_provenance_from(&mut visit, &view, RULE, &reads).is_none());
        }
        assert_eq!(scope.game_memory.of(Some(AT)), Some((3, 28)));
        assert_eq!(line(&scope), "writer_unrecorded_game_memory q0:s2:#9 reads=3 bytes=28\n");
    }

    /// A command whose reads all have a writer writes nothing, and the strict answer is still the operands.
    #[test]
    fn fixm4unrec_a_command_with_none_writes_nothing() {
        let (_recorder, view) = view();
        let mut scope = Scope::seal_fixture();
        let mut visit = Visit { at: AT, scope: &mut scope };
        assert!(stage_t::ordered_provenance_from(&mut visit, &view, RULE, &[(WRITTEN.start, 16), (WRITTEN.start + 4, 4)]).is_some());
        scope.attachment_writers = Some(view.clone());
        let mut visit = Visit { at: AT, scope: &mut scope };
        assert!(visit.refused_set_related(GuestRange { base: WRITTEN.start, len: 16 }).is_some());
        assert_eq!(scope.game_memory.of(Some(AT)), None);
        assert_eq!(line(&scope), "");
    }

    /// The writer-set decision's silent `writer_unrecorded` is one counted read; its answer is unchanged (no input, no line).
    #[test]
    fn fixm4unrec_refused_set_related_counts_and_stays_silent() {
        let (_recorder, view) = view();
        let mut scope = Scope::seal_fixture();
        scope.attachment_writers = Some(view);
        let mut visit = Visit { at: AT, scope: &mut scope };
        assert!(visit.refused_set_related(GuestRange { base: 0x5000, len: 32 }).is_none());
        // A read that is part written and part not counts only the unwritten bytes of it, and its refusal is its own.
        assert!(visit.refused_set_related(GuestRange { base: WRITTEN.start, len: 0x20 }).is_none());
        assert_eq!(scope.game_memory.of(Some(AT)), Some((2, 32 + 16)));
        assert_eq!(line(&scope), "writer_unrecorded_game_memory q0:s2:#9 reads=2 bytes=48\n");
        // The answer is the refusal's: the stage convention does not name it, and the count adds no refusal line.
        assert!(scope.sealed.events().next().is_none());
    }

    /// Overlapping reads count their shared bytes once; two commands have two lines in command order.
    #[test]
    fn fixm4unrec_overlap_is_one_byte_count_and_commands_have_lines() {
        let (_recorder, view) = view();
        let mut scope = Scope::seal_fixture();
        let other = At { queue: 0, submit: 2, seq: 3, packet: 0x900 };
        for (at, reads) in [(AT, vec![(0x5000, 16), (0x5008, 16)]), (other, vec![(0x6000, 4)])] {
            let mut visit = Visit { at, scope: &mut scope };
            assert!(stage_t::ordered_provenance_from(&mut visit, &view, RULE, &reads).is_none());
        }
        assert_eq!(scope.game_memory.of(Some(AT)), Some((2, 24)));
        assert_eq!(line(&scope), "writer_unrecorded_game_memory q0:s2:#3 reads=1 bytes=4\nwriter_unrecorded_game_memory q0:s2:#9 reads=2 bytes=24\n");
    }

    /// Every other query feeds the same tally: the table's after-fence operands, the byte-range attribution, the image
    /// and attachment producers.
    #[test]
    fn fixm4unrec_every_query_feeds_the_same_tally() {
        let (recorder, view) = view();
        let mut scope = Scope::seal_fixture();
        let missing = [(0x5000, 16), (0x5000, 16)];
        let mut tally = Tally::default();
        assert_eq!(stage_t::ordered_operands(&view, Run::Fixture, &missing, &mut tally).err(), Some("writer_unrecorded"));
        scope.game_memory.add(Some(AT), &tally);
        assert_eq!(scope.game_memory.of(Some(AT)), Some((1, 16)));

        let query = ReadWriters::query(&view, &[GuestRange { base: 0x8000, len: 8 }, GuestRange { base: WRITTEN.start, len: 16 }], Run::Fixture);
        assert!(query.refusal == Some("writer_unrecorded") && query.known.len() == 1, "the read with a writer is known: {query:?}");
        scope.game_memory.add(Some(AT), &query.game);

        let mut image = Tally::default();
        let read = ReadVersion::Ordered(Resource::Buffer);
        assert_eq!(attach_t::image_writer(&view, 0x9000..0x9010, read, &mut image).err(), Some("writer_unrecorded"));
        assert_eq!(attach_t::attachment_writer(&view, &[(0xa000..0xa008, read)], &mut image).err(), Some("writer_unrecorded"));
        scope.game_memory.add(Some(AT), &image);

        let mut source = Tally::default();
        let log = recorder.writer_log().expect("attached recorder");
        assert_eq!(log.image_source_counted(GuestRange { base: 0xb000, len: 4 }, read, &mut source).err(), Some("writer_unrecorded"));
        assert!(log.image_source_counted(GuestRange { base: WRITTEN.start, len: 16 }, read, &mut Tally::default()).is_ok());
        scope.game_memory.add(Some(AT), &source);

        // 0x5000+16, 0x8000+8, 0x9000+16, 0xa000+8, 0xb000+4: five reads, 52 bytes.
        assert_eq!(scope.game_memory.of(Some(AT)), Some((5, 52)));
    }

    /// The image decisions' collector drains into the scope's counters, with the frame's own reads on the frame line.
    #[test]
    fn fixm4unrec_collectors_merge_and_the_frame_has_a_line() {
        let mut scope = Scope::seal_fixture();
        let mut images = GameMemory::default();
        let mut tally = Tally::default();
        tally.pieces.push((0x100..0x140, 0x100..0x110));
        tally.pieces.push((0x100..0x140, 0x110..0x120));
        images.add(Some(AT), &tally);
        images.add(None, &tally);
        scope.game_memory.add(Some(AT), &tally);
        scope.game_memory.absorb(&mut images);
        assert_eq!(scope.game_memory.of(Some(AT)), Some((1, 32)));
        assert_eq!(line(&scope), "writer_unrecorded_game_memory frame reads=1 bytes=32\nwriter_unrecorded_game_memory q0:s2:#9 reads=1 bytes=32\n");
        assert_eq!(images.of(Some(AT)), None);
    }

    /// Only `NoWriter` is game memory: a pending record, a failed fence or an ambiguous producer is a different answer.
    #[test]
    fn fixm4unrec_only_no_writer_counts() {
        let mut tally = Tally::default();
        let read = 0..16;
        for reason in [Unrecorded::UnknownOwner, Unrecorded::PendingRecord, Unrecorded::PendingFence, Unrecorded::FailedFence,
            Unrecorded::OtherHome, Unrecorded::OtherVersion, Unrecorded::StaleFrame, Unrecorded::Budget]
        {
            tally.piece(&read, &read, &Attribution::Unrecorded(reason));
        }
        tally.piece(&read, &(4..4), &Attribution::Unrecorded(Unrecorded::NoWriter));
        assert!(tally.is_empty());
        tally.piece(&read, &read, &Attribution::Unrecorded(Unrecorded::NoWriter));
        assert!(!tally.is_empty());
        assert_eq!(writer_set_t::REFUSED_WRITER_CAP, 1024, "the writer-set bound is not changed by the count");
    }
}
