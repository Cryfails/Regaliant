//! Strict 1-1 count producer observations. The two writers reuse one guest
//! record, so each handoff requires its own write interval and staging slots.

use super::{
    At, BufRef, Ctx, DispatchPacket, FRAME, Hole, REG_PGM_LO, REG_USER_DATA, Readback, Recorder,
    Regs, Sample, Sources, Space, Verdict, command_index, healthy, hostlife, program_address,
    range, ready, ring, write_stamp,
};
use crate::gpu::native_frame::compute::{GuestRange, REG_NUM_THREAD_X};
use ash::vk;

pub(super) const SELECTOR: &str = "1-1-v1-f2";
pub(super) const FLIP: u64 = 4968;
pub(super) const TRACE_RECORDS: usize = 78;
pub(super) const TRACE_BYTES: usize = 1_134_196;
pub(super) const TRACE_ID: [u8; 20] = [
    0x17, 0x33, 0x65, 0x6b, 0x27, 0xfa, 0x07, 0xa3, 0x12, 0x7c, 0x59, 0x82, 0xd9, 0x31, 0xcd, 0x16,
    0x0a, 0x46, 0x18, 0x7c,
];

const fn at(seq: u64, packet: u64) -> At {
    At {
        queue: 80,
        submit: 1,
        seq,
        packet,
    }
}

const COMMANDS: [At; 4] = [
    at(2324, 0x102f_217ef0),
    at(3831, 0x102f_21cbbc),
    at(5335, 0x102f_221660),
    at(6839, 0x102f_2262d8),
];
const ROOTS: [u64; 4] = [0x137f_d47850, 0x137f_d4acc0, 0x137f_d56540, 0x137f_d592f8];
const TABLES: [u64; 4] = [0x137f_d47800, 0x137f_d4ab70, 0x137f_d564f0, 0x137f_d4ab70];
const PROGRAMS: [u64; 4] = [0x1008_a93f00, 0x13c2_687700, 0x1008_a93f00, 0x13c2_685900];
const CONSUMER_CS: [u64; 2] = [0x725f_95b5_e003_58cc, 0x330a_7078_a7ba_7196];
const CONSUMER_KEYS: [u64; 2] = [0x6d69_dc19_b938_6b03, 0x257f_11ab_6b56_0913];
const CAPTURE_SUBMIT: u32 = 11;
const COUNT_LIMIT: u32 = 36;
const PRIMARY_INDEX: u32 = 0xa2;
const PRIMARY_BASES: [u64; 2] = [0x1009_34c090, 0x1009_3622b0];
const RECORD: GuestRange = range(0x1008_17cf60, 20);
const INDIRECT: GuestRange = range(RECORD.base, 12);
const DESCRIPTOR: [u32; 4] = [0x0817_cf60, 0x0004_0010, 5, 0x0001_4004];

const PAIR_BYTES: usize = 44;
const PAYLOAD: usize = 2 * PAIR_BYTES;
const CHECKPOINTS: usize = 6;

#[derive(Clone, Copy)]
enum Phase {
    Primary = 0,
    PostProducer = 1,
    PreConsumer = 2,
}

impl Phase {
    fn sample(self, pair: usize) -> Sample {
        let base = pair * PAIR_BYTES;
        match self {
            Self::Primary => Sample {
                name: "primary",
                guest: range(PRIMARY_BASES[pair] + 4 * u64::from(PRIMARY_INDEX), 4),
                offset: base,
            },
            Self::PostProducer => Sample {
                name: "producer_record",
                guest: RECORD,
                offset: base + 4,
            },
            Self::PreConsumer => Sample {
                name: "consumer_record",
                guest: RECORD,
                offset: base + 24,
            },
        }
    }

    fn marker(self, pair: usize) -> usize {
        3 * pair + self as usize
    }
}

#[derive(Clone, Copy)]
struct Writer {
    before: u64,
    after: u64,
    src: BufRef,
}

#[derive(Default)]
pub(super) struct Probe {
    completed: usize,
    producer_start: [Option<u64>; 2],
    writers: [Option<Writer>; 2],
    gap: Option<(At, &'static str)>,
    buffer: Option<Readback>,
}

impl Probe {
    pub(super) fn dispatch_index(&self, at: At) -> Option<usize> {
        if self.gap.is_some() {
            return None;
        }
        command_index(&COMMANDS, at)
    }

    pub(super) fn before(
        &mut self,
        step: usize,
        at: At,
        dispatch: &DispatchPacket,
        program: u64,
        regs: &Regs,
        cx: &mut Ctx<'_>,
    ) {
        let Some(book) = cx.unrun.book() else {
            self.gap = Some((at, "missing_writer_book"));
            return;
        };
        let sources = Sources {
            arena: cx.io.arena,
            images: &*cx.images,
            book,
        };
        let pair = step / 2;
        let producer = step % 2 == 0;
        let result = (|| {
            if self.completed != step || at != COMMANDS[step] {
                return Err("dispatch_identity_or_order");
            }
            if !binding_matches(step, at, dispatch, program, regs, &sources) {
                return Err("dispatch_binding");
            }
            if producer {
                let primary = Phase::Primary.sample(pair).guest;
                let input = sources.locate(primary, None)?;
                let output = sources.locate(RECORD, None)?;
                if overlaps(input, output) {
                    return Err("primary_aliases_record");
                }
                self.record(pair, Phase::Primary, input, cx.io.rec)?;
                self.producer_start[pair] = Some(write_stamp());
            } else {
                let writer = self.writers[pair].ok_or("missing_producer")?;
                let input = sources.locate(RECORD, Some(writer.before))?;
                let unchanged = sources.arena.gpu_written_none_newer(RECORD, writer.after);
                if !same_handoff(writer.src, input, unchanged) {
                    return Err("record_intervening_write_or_placement");
                }
                self.record(pair, Phase::PreConsumer, input, cx.io.rec)?;
            }
            Ok(())
        })();
        if let Err(reason) = result {
            self.gap = Some((at, reason));
        }
    }

    pub(super) fn after(
        &mut self,
        step: usize,
        at: At,
        verdict: Verdict,
        tainted: bool,
        sources: Sources<'_>,
        rec: &mut dyn Recorder,
    ) {
        if self.gap.is_some() {
            return;
        }
        let result = healthy(verdict, tainted).and_then(|()| {
            if step % 2 == 0 {
                let pair = step / 2;
                let before = self.producer_start[pair].ok_or("missing_producer_start")?;
                let src = sources.locate(RECORD, Some(before))?;
                self.record(pair, Phase::PostProducer, src, rec)?;
                self.writers[pair] = Some(Writer {
                    before,
                    after: write_stamp(),
                    src,
                });
            }
            Ok(())
        });
        match result {
            Ok(()) => self.completed += 1,
            Err(reason) => self.gap = Some((at, reason)),
        }
    }

    fn record(
        &mut self,
        pair: usize,
        phase: Phase,
        src: BufRef,
        rec: &mut dyn Recorder,
    ) -> Result<(), &'static str> {
        if rec.failed().is_some() || hostlife::is_lost() {
            return Err("recorder_unhealthy");
        }
        if self.buffer.is_none() {
            self.buffer = Some(Readback::new(PAYLOAD, CHECKPOINTS)?);
        }
        let cmd = rec.cmd();
        if cmd == vk::CommandBuffer::null() || rec.failed().is_some() {
            return Err("recorder_unhealthy");
        }
        self.buffer.as_ref().unwrap().record(
            cmd,
            phase.marker(pair),
            &[phase.sample(pair)],
            &[Some(src)],
        );
        Ok(())
    }

    pub(super) fn after_fence(&self, holes: &[Hole]) {
        if hostlife::is_lost() {
            frame_gap(FRAME, "device_lost");
            return;
        }
        if let Err((at, reason)) = coverage(self.gap, self.completed, holes) {
            println!(
                "COUNT_PRODUCER frame={FRAME} gap={reason} queue={} submit={} seq={} packet={:#x}",
                at.queue, at.submit, at.seq, at.packet
            );
            return;
        }
        let Some(buffer) = &self.buffer else {
            frame_gap(FRAME, "missing_readback");
            return;
        };
        let bytes = unsafe { buffer.bytes() };
        if let Some(index) = (0..CHECKPOINTS).find(|&index| !ready(bytes, PAYLOAD, index)) {
            println!("COUNT_PRODUCER frame={FRAME} gap=checkpoint_unready checkpoint={index}");
            return;
        }
        let mut confirmed = 0;
        for (pair, key) in CONSUMER_KEYS.into_iter().enumerate() {
            let producer = COMMANDS[2 * pair];
            let consumer = COMMANDS[2 * pair + 1];
            let writer = self.writers[pair].unwrap();
            let values = values(bytes, pair);
            let expected = expected_record(values.primary);
            let formula_match = values.post == expected;
            let handoff_match = values.pre == values.post;
            confirmed += usize::from(formula_match && handoff_match);
            println!(
                "COUNT_PRODUCER frame={FRAME} fenced=1 queue={} submit={} producer_seq={} producer_packet={:#x} consumer_seq={} consumer_packet={:#x} expected_key={key:016x} primary_guest={:#x} primary={} guest={:#x} arena_offset={:#x} stride=4 guest_format=R32_UINT write_lower={} write_upper={} post={} pre={} expected={} formula_match={} handoff_match={} pre_consumer_count={}",
                producer.queue,
                producer.submit,
                producer.seq,
                producer.packet,
                consumer.seq,
                consumer.packet,
                Phase::Primary.sample(pair).guest.base,
                values.primary,
                RECORD.base,
                writer.src.offset,
                writer.before,
                writer.after,
                words(values.post),
                words(values.pre),
                words(expected),
                u8::from(formula_match),
                u8::from(handoff_match),
                values.pre[3],
            );
        }
        println!(
            "COUNT_PRODUCER frame={FRAME} fenced=1 checkpoints={CHECKPOINTS} records=6 bytes={PAYLOAD} producer_confirmed={confirmed}"
        );
    }
}

fn coverage(
    gap: Option<(At, &'static str)>,
    completed: usize,
    holes: &[Hole],
) -> Result<(), (At, &'static str)> {
    if let Some(gap) = gap {
        return Err(gap);
    }
    if let Some(at) = COMMANDS.get(completed) {
        return Err((*at, "missing_dispatch"));
    }
    for hole in holes {
        if hole.name == ring::RING_OVERFLOW {
            return Err((COMMANDS[0], "ring_overflow"));
        }
        if let Some(at) = hole.at
            && command_index(&COMMANDS, at).is_some()
        {
            return Err((at, "command_fenced_hole"));
        }
    }
    Ok(())
}

pub(super) fn frame_gap(frame: usize, reason: &str) {
    println!("COUNT_PRODUCER frame={frame} gap={reason}");
}

fn binding_matches(
    step: usize,
    at: At,
    dispatch: &DispatchPacket,
    program: u64,
    regs: &Regs,
    sources: &Sources<'_>,
) -> bool {
    let producer = step % 2 == 0;
    let threads = if producer { 1 } else { 64 };
    let sh = |reg| {
        regs.proven(Space::Sh, reg)
            .then(|| regs.get(Space::Sh, reg))
    };
    if dispatch.predicated
        || dispatch.initiator != 0x41
        || dispatch.groups != producer.then_some([1, 1, 1])
        || dispatch.indirect != (!producer).then_some(INDIRECT)
        || sh(REG_PGM_LO).is_none()
        || sh(REG_PGM_LO + 1).is_none()
        || program_address(regs) != PROGRAMS[step]
        || sh(REG_NUM_THREAD_X) != Some(threads)
        || sh(REG_NUM_THREAD_X + 1) != Some(1)
        || sh(REG_NUM_THREAD_X + 2) != Some(1)
        || (!producer && program != CONSUMER_CS[step / 2])
        || sources.arena.submission(at.queue, at.submit) != Some(CAPTURE_SUBMIT)
    {
        return false;
    }
    let root = ROOTS[step];
    if sh(REG_USER_DATA) != Some(root as u32) || sh(REG_USER_DATA + 1) != Some((root >> 32) as u32)
    {
        return false;
    }
    let table = TABLES[step];
    let table_ptr = [(table as u32), (table >> 32) as u32];
    if producer {
        let primary = PRIMARY_BASES[step / 2];
        let primary_desc = [primary as u32, 0x0004_0010, 0x480, 0x5204];
        static_words(sources, root, table_ptr)
            && static_words(sources, table, [PRIMARY_INDEX, 0, COUNT_LIMIT, 0, 0])
            && static_words(sources, table + 0x20, primary_desc)
            && static_words(sources, table + 0x40, DESCRIPTOR)
    } else {
        static_words(sources, root + 0x10, table_ptr)
            && static_words(sources, table + 0x20, DESCRIPTOR)
    }
}

fn static_words<const N: usize>(sources: &Sources<'_>, base: u64, words: [u32; N]) -> bool {
    let span = range(base, 4 * N as u64);
    let mut bytes = [0u8; 20];
    let bytes = &mut bytes[..N * 4];
    sources.arena.save_hole(span).is_none()
        && sources.locate(span, None).is_ok()
        && sources.arena.read(span, bytes).is_ok()
        && bytes
            .chunks_exact(4)
            .zip(words)
            .all(|(bytes, word)| bytes == word.to_le_bytes())
}

fn overlaps(a: BufRef, b: BufRef) -> bool {
    a.buffer == b.buffer && a.offset < b.offset + b.len && b.offset < a.offset + a.len
}

fn same_handoff(produced: BufRef, consumed: BufRef, unchanged: bool) -> bool {
    produced == consumed && unchanged
}

struct Values {
    primary: u32,
    post: [u32; 5],
    pre: [u32; 5],
}

fn values(bytes: &[u8], pair: usize) -> Values {
    let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let primary = Phase::Primary.sample(pair).offset;
    let post = Phase::PostProducer.sample(pair).offset;
    let pre = Phase::PreConsumer.sample(pair).offset;
    Values {
        primary: word(primary),
        post: std::array::from_fn(|i| word(post + i * 4)),
        pre: std::array::from_fn(|i| word(pre + i * 4)),
    }
}

fn expected_record(primary: u32) -> [u32; 5] {
    let count = primary.min(COUNT_LIMIT);
    [count.div_ceil(64).max(1), 1, 1, count, 1]
}

fn words(record: [u32; 5]) -> String {
    use std::fmt::Write as _;
    let mut result = String::with_capacity(40);
    for word in record {
        let _ = write!(result, "{word:08x}");
    }
    result
}

#[cfg(test)]
mod tests {
    use super::super::{SELECTOR as INSTANCE_SELECTOR, Selection};
    use super::*;
    use ash::vk::Handle as _;
    use std::ffi::OsStr;

    #[test]
    fn instance_counter_selectors_are_disjoint_and_off_by_default() {
        assert_eq!(Selection::parse(None), Ok(None));
        let parse = |value: &str| Selection::parse(Some(OsStr::new(value)));
        assert_eq!(parse(SELECTOR), Ok(Some(Selection::Count)));
        assert_eq!(parse(INSTANCE_SELECTOR), Ok(Some(Selection::Instance)));
        assert_eq!(parse("1-1-v1-f2,4-2-v6-f2"), Err("selector"));
        assert_eq!(
            Selection::Count.enabled(false, FRAME, Some(FLIP), &[]),
            Err("need_strict_single_frame")
        );
        assert_eq!(
            Selection::Count.enabled(true, FRAME, Some(super::super::FLIP), &[]),
            Err("capture_identity")
        );
        assert_eq!(
            Selection::Instance.enabled(true, FRAME, Some(FLIP), &[]),
            Err("capture_identity")
        );
    }

    #[test]
    fn instance_counter_producer_paths_keep_independent_words_and_markers() {
        let inputs = [30u32, 0];
        let expected = [[1, 1, 1, 30, 1], [1, 1, 1, 0, 1]];
        let phases = [Phase::Primary, Phase::PostProducer, Phase::PreConsumer];
        let mut bytes = [0; PAYLOAD + CHECKPOINTS * 4];
        let mut end = 0;
        for (pair, primary) in inputs.into_iter().enumerate() {
            assert_eq!(expected_record(primary), expected[pair]);
            for phase in phases {
                let sample = phase.sample(pair);
                assert_eq!(sample.offset, end);
                assert_eq!((sample.guest.base | sample.guest.len) & 3, 0);
                let marker = phase.marker(pair);
                assert!(!ready(&bytes, PAYLOAD, marker));
                let marker_start = PAYLOAD + 4 * marker;
                bytes[marker_start..marker_start + 4]
                    .copy_from_slice(&super::super::READY.to_le_bytes());
                assert!(ready(&bytes, PAYLOAD, marker));
                let data = match phase {
                    Phase::Primary => std::slice::from_ref(&primary),
                    _ => &expected[pair],
                };
                end += sample.guest.len as usize;
                for (chunk, word) in bytes[sample.offset..end].chunks_exact_mut(4).zip(data) {
                    chunk.copy_from_slice(&word.to_le_bytes());
                }
            }
        }
        assert_eq!(end, PAYLOAD);
        assert_eq!(expected_record(u32::MAX), [1, 1, 1, COUNT_LIMIT, 1]);
        for (pair, primary) in inputs.into_iter().enumerate() {
            let current = values(&bytes, pair);
            assert_eq!(current.primary, primary);
            assert_eq!(current.post, expected[pair]);
            assert_eq!(current.pre, current.post);
            assert_ne!(current.pre, expected[1 - pair]);
        }
    }

    #[test]
    fn instance_counter_producer_requires_same_backing_and_clean_coverage() {
        let src = BufRef {
            buffer: vk::Buffer::from_raw(1),
            offset: 16,
            len: RECORD.len,
        };
        assert!(same_handoff(src, src, true));
        assert!(!same_handoff(src, src, false));
        assert!(!same_handoff(src, BufRef { offset: 32, ..src }, true));
        assert!(overlaps(src, BufRef { offset: 32, ..src }));
        assert!(!overlaps(src, BufRef { offset: 36, ..src }));
        assert!(!overlaps(
            src,
            BufRef {
                buffer: vk::Buffer::from_raw(2),
                ..src
            }
        ));
        assert_eq!(
            coverage(None, 2, &[]),
            Err((COMMANDS[2], "missing_dispatch"))
        );
        assert_eq!(
            coverage(Some((COMMANDS[1], "command_tainted")), 4, &[]),
            Err((COMMANDS[1], "command_tainted"))
        );
        let mut hole = Hole::new("resolver_refusal", COMMANDS[1].packet);
        hole.at = Some(At {
            queue: 72,
            ..COMMANDS[1]
        });
        assert!(coverage(None, 4, std::slice::from_ref(&hole)).is_ok());
        hole.at = Some(COMMANDS[1]);
        assert_eq!(
            coverage(None, 4, &[hole]),
            Err((COMMANDS[1], "command_fenced_hole"))
        );
        assert_eq!(
            coverage(None, 4, &[Hole::new(ring::RING_OVERFLOW, 0)]),
            Err((COMMANDS[0], "ring_overflow"))
        );
    }
}
