use super::*;
use crate::gpu::native_frame::{
    FlipInfo, SparseHost,
    issue::allwhy::{CollectWithWhatIf, StrictCensus},
};
use crate::seal_audit::{Direction, DomainProof};
use packet_seal::Decision;
use rdna::seal::{Run, WitnessBatch};
use std::sync::atomic::{AtomicBool, Ordering};
use std::{sync::Mutex, time::Duration};

const COMMAND: u64 = 0x1000;
const DATA: u32 = 0x2000;

type Findings = Arc<Mutex<Vec<(At, &'static str, u32)>>>;
type CondReports = Arc<Mutex<Vec<(TranslationCheck, WhatIfOutcome)>>>;
type DmaReports = Arc<Mutex<Vec<DmaReport>>>;

#[derive(Debug, PartialEq, Eq)]
enum DmaReport {
    Source(bool),
    Refusal(u32),
}

struct Capture {
    batch: Arc<Mutex<WitnessBatch>>,
    findings: Findings,
    supplied_short_finding: bool,
    cond_reports: CondReports,
    dma_reports: DmaReports,
    collect_witnesses: bool,
}
impl CommandHook for Capture {
    fn command(&mut self, _: &CommandCtx<'_>) {}

    fn with_what_if_packet_decisions(&mut self, evaluate: &mut dyn FnMut(&mut WitnessBatch, Run)) {
        if self.collect_witnesses {
            evaluate(&mut self.batch.lock().unwrap(), Run::Fixture);
        }
    }

    fn supplies_short_packet_finding(&self) -> bool {
        self.supplied_short_finding
    }

    fn what_if_reader(
        &mut self,
        _: At,
        check: TranslationCheck,
        outcome: WhatIfOutcome,
        _: Option<u64>,
        _: &'static str,
    ) {
        if let (TranslationCheck::Site(site), WhatIfOutcome::Exact(pass)) = (check, outcome)
            && site.id == sites::DMA_SOURCE.id
        {
            self.dma_reports.lock().unwrap().push(DmaReport::Source(pass));
        }
        if matches!(outcome, WhatIfOutcome::Assumed { .. } | WhatIfOutcome::MaskEqual { .. }) {
            self.cond_reports.lock().unwrap().push((check, outcome));
        }
    }

    fn replay_reader_finding(
        &mut self,
        packet: Option<(At, u32, bool)>,
        why: &'static str,
        detail: u32,
    ) {
        if why == DMA_DATA_SRC_SEL_SAS_UNMODELLED {
            self.dma_reports.lock().unwrap().push(DmaReport::Refusal(detail));
        }
        if why == name::PACKET_PAYLOAD_SHORT
            && let Some((at, opcode, _)) = packet
            && opcode == detail
        {
            self.findings.lock().unwrap().push((at, why, detail));
        }
    }
}

struct PacketHost {
    memory: SparseHost,
    unreadable: Option<u64>,
    rewind_poll: Option<RewindPoll>,
    rewind_paused: AtomicBool,
}

#[derive(Clone, Copy)]
enum RewindPoll {
    Ready,
    Unreadable,
}

impl Host for PacketHost {
    fn valid(&self, addr: u64, len: u64) -> bool {
        self.memory.valid(addr, len)
    }
    fn mapped(&self, addr: u64, len: u64) -> bool {
        self.memory.mapped(addr, len)
    }
    fn check_read(&self, addr: u64, _: u64, _: &'static str) -> bool {
        self.unreadable != Some(addr)
            && !(addr == COMMAND + 4
                && matches!(self.rewind_poll, Some(RewindPoll::Unreadable))
                && self.rewind_paused.load(Ordering::Relaxed))
    }

    fn rd32(&self, addr: u64) -> u32 {
        assert_ne!(
            self.unreadable,
            Some(addr),
            "read after the command-time proof refused"
        );
        assert!(
            addr != COMMAND + 4
                || !matches!(self.rewind_poll, Some(RewindPoll::Unreadable))
                || !self.rewind_paused.load(Ordering::Relaxed),
            "REWIND read the word after losing its polling read proof",
        );
        self.memory.rd32(addr)
    }

    fn rd64(&self, addr: u64) -> u64 {
        self.memory.rd64(addr)
    }
    fn wr32(&self, addr: u64, word: u32) {
        self.memory.wr32(addr, word)
    }
    fn wr64(&self, addr: u64, word: u64) {
        self.memory.wr64(addr, word)
    }
    fn copy(&self, dst: u64, src: u64, bytes: u64) {
        self.memory.copy(dst, src, bytes)
    }
    fn clock(&self) -> u64 {
        self.memory.clock()
    }
    fn shutting_down(&self) -> bool {
        false
    }
    fn eop(&self, ctx: u32) {
        self.memory.eop(ctx)
    }
    fn flip(&self, handle: i32, index: i32, arg: i64) -> Result<FlipInfo, i32> {
        self.memory.flip(handle, index, arg)
    }
    fn display_busy(&self, handle: i32, index: i32) -> bool {
        self.memory.display_busy(handle, index)
    }
    fn note_flip(&self) -> u64 {
        self.memory.note_flip()
    }
    fn pause(&self, _: u32) {
        if matches!(self.rewind_poll, Some(RewindPoll::Ready)) {
            self.memory.wr32(COMMAND + 4, 1 << 31);
        }
        self.rewind_paused.store(true, Ordering::Relaxed);
    }

    fn wait_budget(&self) -> Duration {
        if self.rewind_poll.is_some() {
            Duration::from_secs(5)
        } else {
            Duration::ZERO
        }
    }
}

fn host(data: u32, command_word: u32, mapped: bool, unreadable: Option<u64>) -> Arc<PacketHost> {
    let memory = SparseHost::new();
    memory.put(COMMAND + 4, &[command_word]);
    memory.put(u64::from(DATA), &[data]);
    if !mapped {
        memory.set_limits(u64::MAX, u64::from(DATA));
    }
    Arc::new(PacketHost {
        memory, unreadable, rewind_poll: None, rewind_paused: AtomicBool::new(false),
    })
}

fn rewind_host(word: u32, unreadable: Option<u64>, poll: Option<RewindPoll>) -> Arc<PacketHost> {
    let mut host = host(0, word, true, unreadable);
    Arc::get_mut(&mut host).unwrap().rewind_poll = poll;
    host
}

fn read_packet<D: ReplayDiagnostics>(
    reader: &mut Reader<D>,
    opcode: u32,
    flags: u32,
    words: &[u32],
) -> Flow {
    let count = words.len() as u64;
    let header = (3 << 30) | ((count.saturating_sub(1) as u32) << 16) | (opcode << 8) | flags;
    reader.counts.packets += 1;
    reader.cur_packet = COMMAND;
    reader.packet(opcode, header, COMMAND, count, &|index| {
        words[index as usize]
    })
}

struct Readers {
    on: Reader<CollectWithWhatIf>,
    off: Reader<StrictCensus>,
    findings: Findings,
    cond_reports: CondReports,
    dma_reports: DmaReports,
}

impl Readers {
    fn new(batch: &Arc<Mutex<WitnessBatch>>, make_host: impl Fn() -> Arc<PacketHost>) -> Self {
        let mut on =
            Reader::with_diagnostics("packet-seal", 0, true, make_host(), Default::default());
        let findings = Findings::default();
        let cond_reports = CondReports::default();
        let dma_reports = DmaReports::default();
        on.hook = Some(Box::new(Capture {
            batch: batch.clone(),
            findings: findings.clone(),
            supplied_short_finding: true,
            cond_reports: cond_reports.clone(),
            dma_reports: dma_reports.clone(),
            collect_witnesses: true,
        }));
        let mut off =
            Reader::with_diagnostics("packet-off", 0, true, make_host(), Default::default());
        off.hook = Some(Box::new(Capture {
            batch: batch.clone(),
            findings: findings.clone(),
            supplied_short_finding: false,
            cond_reports: CondReports::default(),
            dma_reports: DmaReports::default(),
            collect_witnesses: true,
        }));
        Self { on, off, findings, cond_reports, dma_reports }
    }

    fn packet(&mut self, opcode: u32, flags: u32, words: &[u32]) -> Flow {
        let actual = read_packet(&mut self.on, opcode, flags, words);
        let previous = read_packet(&mut self.off, opcode, flags, words);
        assert_eq!(
            actual, previous,
            "opcode {opcode:#x}, flags {flags:#x}, words {words:x?}"
        );
        actual
    }

    fn assert_same_state(&self) {
        assert_eq!(self.on.state(), self.off.state());
        assert_eq!(self.on.stops, self.off.stops);
        assert_eq!(self.on.counts.packets, self.off.counts.packets);
    }
}

pub(crate) fn fixture_batch() -> WitnessBatch {
    let batch = Arc::new(Mutex::new(WitnessBatch::default()));
    {
        let mut readers = Readers::new(&batch, || host(2 << 30, 0, true, None));

        assert_eq!(readers.packet(op::NOP, 0, &[0]), Flow::Next);
        exercise_opcodes(&mut readers);
        readers.packet(op::SET_PREDICATION, 0, &[4 << 16, DATA, 0]);
        for flags in 0..=3 {
            readers.packet(op::NOP, flags, &[0]);
            readers.packet(op::NOP, flags, &[DS_MAGIC, pop::DRAW_INDEX_MULTI_INSTANCED]);
            readers.packet(op::NOP, flags, &[DS_MAGIC, 0xffff]);
        }
        readers.packet(op::SET_PREDICATION, 0, &[0, 0, 0]);
        assert_eq!(readers.packet(op::SET_BASE, 0, &[1]), Flow::Next);

        for opcode in [op::SET_CONTEXT_REG, op::SET_UCONFIG_REG] {
            readers.packet(opcode, 0, &[0, 42]);
            for bit in 16..32 {
                readers.packet(opcode, 0, &[1 << bit, 7]);
            }
        }
        for opcode in [op::SET_SH_REG, op::SET_SH_REG_INDEX] {
            readers.packet(opcode, 0, &[0, 42]);
            for bit in 23..32 {
                readers.packet(opcode, 0, &[1 << bit, 7]);
                readers.packet(opcode, 0, &[1 << bit | 0xffff, 7]);
            }
        }
        for index in 0..16 {
            for offset in [0, 0xffff] {
                readers.packet(op::SET_UCONFIG_REG_INDEX, 0, &[index << 28 | offset, 7]);
            }
            readers.packet(op::SET_UCONFIG_REG_INDEX, 0, &[index << 28]);
            for reserved in 16..28 {
                readers.packet(
                    op::SET_UCONFIG_REG_INDEX,
                    0,
                    &[index << 28 | 1 << reserved, 7],
                );
            }
        }
        readers.packet(op::CONTEXT_CONTROL, 0, &[0, 0]);
        for bit in 0..32 {
            readers.packet(op::CONTEXT_CONTROL, 0, &[1 << bit, 0]);
            readers.packet(op::CONTEXT_CONTROL, 0, &[0, 1 << bit]);
        }
        for event in 0..64 {
            for index in 0..16 {
                let word = event | index << 8;
                readers.packet(op::EVENT_WRITE, 0, &[word, 0, 0]);
            }
        }
        for (event, index) in [
            (0x15, 1),
            (0x39, 1),
            (0x1e, 2),
            (1, 3),
            (2, 3),
            (3, 3),
            (0x20, 3),
        ] {
            let word = event | index << 8;
            readers.packet(op::EVENT_WRITE, 0, &[word]);
            for align in 0..8 {
                readers.packet(op::EVENT_WRITE, 0, &[word, align, 0xffff]);
            }
            for bit in 16..32 {
                readers.packet(op::EVENT_WRITE, 0, &[word, 0, 1 << bit]);
            }
        }
        for index in 0..16 {
            for alignment in 0..8 {
                for flags in [0, 2] {
                    readers.packet(op::SET_BASE, flags, &[index, DATA + alignment, 0]);
                }
            }
        }
        assert_eq!(
            readers.packet(op::WAIT_REG_MEM, 0, &[0, 0, 0, 0, 0, 0]),
            Flow::Next
        );
        assert_eq!(
            readers.packet(op::WAIT_REG_MEM64, 0, &[0, 0, 0, 0, 1, 0, 1, 0]),
            Flow::Next
        );
        for src in 0..4 {
            for sas in 0..2 {
                readers.packet(op::DMA_DATA, 0, &[src << 29, 0, 0, 0, 0, sas << 26]);
            }
        }
        for vmid in 0..16 {
            for resume in 0..2 {
                for chain in 0..2 {
                    let control = vmid << 24 | resume << 30 | chain << 20 | 1;
                    let expected = if vmid == 0 && resume == 0 && chain != 0 {
                        Flow::Chain(u64::from(DATA), 1)
                    } else {
                        Flow::Next
                    };
                    assert_eq!(
                        readers.packet(op::INDIRECT_BUFFER, 0, &[DATA, 0, control]),
                        expected
                    );
                }
            }
        }
        readers.packet(op::INDIRECT_BUFFER, 0, &[DATA, 0, 0]);
        readers.on.depth = MAX_DEPTH + 1;
        readers.off.depth = MAX_DEPTH + 1;
        readers.packet(op::INDIRECT_BUFFER, 0, &[DATA, 0, 1]);
        readers.assert_same_state();
    }

    for (data, mapped, unreadable, expected) in [
        (1, true, None, Flow::Next),
        (0, true, None, Flow::Skip(7)),
        (0, false, None, Flow::Next),
        (0, true, Some(u64::from(DATA)), Flow::Stop),
    ] {
        let mut readers = Readers::new(&batch, || host(data, 0, mapped, unreadable));
        assert_eq!(readers.packet(op::COND_EXEC, 0, &[DATA, 0, 0, 7]), expected);
        readers.assert_same_state();
    }

    rewind_routes(&batch);
    Arc::try_unwrap(batch).ok().unwrap().into_inner().unwrap()
}

fn rewind_routes(batch: &Arc<Mutex<WitnessBatch>>) {
    use rdna::seal::Outcome;
    for (loaded, word, unreadable, poll, expected, expected_branch) in [
        (1 << 31, 1 << 31, None, None, Flow::Next, None),
        (0, 1 << 31, None, None, Flow::Next, Some(("ready", Outcome::Pass))),
        (0, 0, None, Some(RewindPoll::Ready), Flow::Next, Some(("ready_after_poll", Outcome::Pass))),
        (0, 0, None, None, Flow::Stop, Some(("budget", Outcome::Fail))),
        (0, 0, Some(COMMAND + 4), None, Flow::Stop, Some(("interrupted", Outcome::Route("interrupted")))),
        (0, 0, None, Some(RewindPoll::Unreadable), Flow::Stop, Some(("interrupted", Outcome::Route("interrupted")))),
    ] {
        let first = batch.lock().unwrap().events().count();
        let mut readers = Readers::new(batch, || rewind_host(word, unreadable, poll));
        assert_eq!(readers.packet(op::REWIND, 0, &[loaded]), expected);
        readers.assert_same_state();

        let batch = batch.lock().unwrap();
        let mut evidence = batch.events().skip(first).filter(|(_, _, input)| input.row == packet_seal::RewindWait::ROW);
        assert_eq!(
            evidence.next().map(|(witness, _, _)| (
                witness.branch().strip_prefix("translation.reader.packet.rewind_wait.").unwrap(),
                witness.outcome(),
            )),
            expected_branch,
        );
        assert!(evidence.next().is_none());
    }
}

const CLASSES: &[(&str, &str)] = &[("recorded_packet", "command_inputs")];
const POLICY: &str =
    "the run-all collector has diagnostics enabled and its queue installs the reader hook";
const SHORT: &str = "the packet failed its opcode's minimum payload";
const VMID: &str = "INDIRECT_BUFFER selected the nonzero VMID refusal";
const RESUME: &str = "VMID is zero and INDIRECT_BUFFER selected the pre_resume refusal";
const CHAIN: &str = "VMID and pre_resume are clear and the chain bit is set";
const SKIP: &str = "the mapped, proved COND_EXEC word is zero";
const TIMEOUT: &str = "REWIND reached its wait with valid clear and returned Some(false)";
const INTERRUPTED: &str = "REWIND reached its wait with valid clear and returned None";
const NESTED_EMPTY: &str = "the nested target has zero length";
const NESTED_LIMIT: &str = "the nonempty nested target exceeds MAX_DEPTH";
const PRIVATE_CALL: &str = "the NOP passed the length and DS_MAGIC check";
const CTX_WRITE: &str = "SET_CONTEXT_REG entered the clear-reserved-bits write arm";
const SH_WRITE: &str = "SET_SH_REG entered the clear-index-and-VMID-bits write arm";
const UC_WRITE: &str = "SET_UCONFIG_REG entered the clear-reserved-bits write arm";
const EVENT_OTHER: &str = "EVENT_WRITE missed the occlusion, pipeline and streamout routes";
const GRAPHICS_BASE: &str = "the admitted argument base has the graphics shader type";
const UNKNOWN_BASES: &str = "SET_BASE missed both admitted base routes";
const WAIT_WORD: &str = "the opcode arm is WAIT_REG_MEM";
const WAIT_DOUBLEWORD: &str = "the opcode arm is WAIT_REG_MEM64";
const SHORT_DRAW: &str = "the packet failed PAYLOAD_MIN under the type-3 opcode";
const SHORT_HOOK: &str = "the run-all replay supplies its installed hook for a short CP packet";

fn prove_exit_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if premises == SHORT_DRAW {
        return classes == [("short_packet_opcode", "failed_shared_minimum")]
            && (0..256)
                .filter(|&opcode| draw_or_dispatch(opcode))
                .all(|opcode| pm4_min::PAYLOAD_MIN[opcode as usize] == 0);
    }
    if premises == SHORT_HOOK {
        if classes != [("short_packet_hook_supplied", "replay_queue_hook")] {
            return false;
        }
        let batch = Arc::new(Mutex::new(WitnessBatch::default()));
        let mut readers = Readers::new(&batch, || host(0, 0, true, None));
        assert_eq!(readers.packet(op::SET_BASE, 0, &[1]), Flow::Next);
        readers.on.hook = Some(Box::new(Capture {
            batch: batch.clone(),
            findings: readers.findings.clone(),
            supplied_short_finding: false,
            cond_reports: CondReports::default(),
            dma_reports: DmaReports::default(),
            collect_witnesses: true,
        }));
        assert_eq!(readers.packet(op::SET_BASE, 0, &[1]), Flow::Next);
        // Removing the hook preserves the short packet refusal.
        readers.on.hook = None;
        assert_eq!(readers.packet(op::SET_BASE, 0, &[1]), Flow::Next);
        let findings = readers.findings.lock().unwrap();
        assert_eq!(
            findings
                .iter()
                .map(|(at, name, detail)| (at.seq, *name, *detail))
                .collect::<Vec<_>>(),
            [
                (1, name::PACKET_PAYLOAD_SHORT, op::SET_BASE),
                (2, name::PACKET_PAYLOAD_SHORT, op::SET_BASE),
            ]
        );
        let batch = batch.lock().unwrap();
        let inputs: Vec<_> = batch
            .events()
            .filter(|(_, _, input)| input.row == packet_seal::ShortPacketHook::ROW)
            .map(|(_, _, input)| (input.occurrence.command, input.provenance.kind()))
            .collect();
        return inputs
            == [
                (1, rdna::seal::InputKind::Premise),
                (2, rdna::seal::InputKind::Exact),
            ];
    }
    if classes != CLASSES {
        return false;
    }
    // Use the packet entry so early refusals and consumption use the same
    // path in these proof tests as in the recorded queue.
    let batch = Arc::new(Mutex::new(WitnessBatch::default()));
    let mut readers = Readers::new(&batch, || host(0, 0, true, None));
    match premises {
        POLICY => {
            assert!(CollectWithWhatIf::ENABLED);
            assert!(<<CollectWithWhatIf as ReplayDiagnostics>::WhatIf as WhatIfPolicy>::ENABLED);
            assert!(!<<StrictCensus as ReplayDiagnostics>::WhatIf as WhatIfPolicy>::ENABLED);
            assert!(readers.on.hook.is_some());
        }
        SHORT => {
            for opcode in 0..256 {
                let minimum = u64::from(pm4_min::PAYLOAD_MIN[opcode as usize]);
                for words in 1..minimum {
                    assert_eq!(
                        readers.packet(opcode, 0, &vec![0; words as usize]),
                        Flow::Next
                    );
                }
            }
        }
        VMID => {
            for vmid in 1..16 {
                for flags in [0, 1 << 20, 1 << 30, 1 << 20 | 1 << 30] {
                    assert_eq!(
                        readers.packet(op::INDIRECT_BUFFER, 0, &[DATA, 0, vmid << 24 | flags | 1]),
                        Flow::Next
                    );
                }
            }
        }
        RESUME => {
            for flags in [0, 1 << 20] {
                assert_eq!(
                    readers.packet(op::INDIRECT_BUFFER, 0, &[DATA, 0, 1 << 30 | flags | 1]),
                    Flow::Next
                );
            }
        }
        CHAIN => {
            for size in [0, 1, 0xf_ffff] {
                for base in [0, DATA, u32::MAX] {
                    assert_eq!(
                        readers.packet(op::INDIRECT_BUFFER, 0, &[base, 0, 1 << 20 | size]),
                        Flow::Chain(u64::from(base & !3), size)
                    );
                }
            }
        }
        SKIP => {
            for count in 0..=0x3fff {
                assert_eq!(
                    readers.packet(op::COND_EXEC, 0, &[DATA, 0, 0, count]),
                    Flow::Skip(count)
                );
            }
        }
        TIMEOUT => assert_eq!(readers.packet(op::REWIND, 0, &[0]), Flow::Stop),
        INTERRUPTED => {
            let mut interrupted = Readers::new(&batch, || host(0, 0, true, Some(COMMAND + 4)));
            assert_eq!(interrupted.packet(op::REWIND, 0, &[0]), Flow::Stop);
        }
        NESTED_EMPTY => assert_eq!(
            readers.packet(op::INDIRECT_BUFFER, 0, &[DATA, 0, 0]),
            Flow::Next
        ),
        NESTED_LIMIT => {
            readers.on.depth = MAX_DEPTH + 1;
            readers.off.depth = MAX_DEPTH + 1;
            assert_eq!(
                readers.packet(op::INDIRECT_BUFFER, 0, &[DATA, 0, 1]),
                Flow::Next
            );
            assert!(
                readers
                    .on
                    .stops
                    .iter()
                    .any(|stop| stop.contains(name::STOP_INDIRECT_DEPTH))
            );
        }
        PRIVATE_CALL => assert_eq!(readers.packet(op::NOP, 0, &[DS_MAGIC, 0xffff]), Flow::Next),
        CTX_WRITE => {
            readers.packet(op::SET_CONTEXT_REG, 0, &[2, 71]);
            assert_eq!(readers.on.reg(Space::Ctx, 2), 71);
        }
        SH_WRITE => {
            for opcode in [op::SET_SH_REG, op::SET_SH_REG_INDEX] {
                readers.packet(opcode, 0, &[2, 72]);
                assert_eq!(readers.on.reg(Space::Sh, 2), 72);
            }
        }
        UC_WRITE => {
            readers.packet(op::SET_UCONFIG_REG, 0, &[2, 73]);
            assert_eq!(readers.on.reg(Space::Uc, 2), 73);
        }
        EVENT_OTHER => {
            for event in 0..64 {
                readers.packet(op::EVENT_WRITE, 0, &[event | 15 << 8]);
            }
        }
        GRAPHICS_BASE => {
            readers.packet(op::SET_BASE, 0, &[1, DATA, 0]);
            assert_eq!(readers.on.draw_indirect_base, u64::from(DATA));
        }
        UNKNOWN_BASES => {
            readers.packet(op::SET_BASE, 2, &[7, DATA + 1, 0]);
            assert_eq!(readers.on.bases_unknown, 3);
        }
        WAIT_WORD => assert_eq!(
            readers.packet(op::WAIT_REG_MEM, 0, &[0, 0, 0, 0, 0, 0]),
            Flow::Next
        ),
        WAIT_DOUBLEWORD => assert_eq!(
            readers.packet(op::WAIT_REG_MEM64, 0, &[0, 0, 0, 0, 1, 0, 1, 0]),
            Flow::Next
        ),
        _ => return false,
    }
    readers.assert_same_state();
    true
}

pub(crate) fn domain_proofs() -> Vec<DomainProof<'static>> {
    use packet_seal::*;
    fn proof(
        row: rdna::seal::RowKey<'static>,
        predicate: &'static str,
        branch: &'static str,
        source: &'static str,
        premises: &'static str,
        exclusion: &'static str,
        direction: Direction,
    ) -> DomainProof<'static> {
        DomainProof {
            row,
            direction,
            predicate,
            branch,
            source,
            premises,
            classes: CLASSES,
            exclusion,
            test: "packet_reader_seal_fixtures",
            executable: prove_exit_domain,
            earlier_stop: None,
            stop_inputs: &[],
        }
    }
    const REPLAY: &str = "Replay diagnostics policy and identified packet";
    const IB: &str = "AMD PAL PM4_PFP_INDIRECT_BUFFER ordinal4";
    const REWIND: &str = "AMD PAL PM4_PFP_REWIND valid";
    let pass = Direction::PassesForAll;
    let fail = Direction::FailsForAll;
    vec![
        DomainProof {
            classes: &[("short_packet_hook_supplied", "replay_queue_hook")],
            ..proof(ShortPacketHook::ROW,
                "translation.reader.packet.short_packet_hook",
                "translation.reader.packet.short_packet_hook.installed",
                "Reader::packet_body and the CommandHook replay interface",
                SHORT_HOOK,
                "The actual replay hook supplies the premise before the branch. The short packet domain varies opcode and count only, and neither can remove the installed hook.",
                pass,
            )
        },
        DomainProof {
            classes: &[("short_packet_opcode", "failed_shared_minimum")],
            ..proof(ShortDraw::ROW,
                "translation.reader.packet.short_draw",
                "translation.reader.packet.short_draw.non_draw",
                "Reader::draw_or_dispatch and pm4_min::PAYLOAD_MIN exclude all draw and dispatch opcodes from this gate",
                SHORT_DRAW,
                "Every draw and dispatch has a zero minimum and cannot fail an unsigned extent comparison.",
                fail,
            )
        },
        proof(NestedEmptyReturn::ROW,
            "translation.reader.packet.nested_empty_return",
            "translation.reader.packet.nested_empty_return.taken",
            "AMD PAL PM4 packet fields and captured command extent",
            NESTED_EMPTY,
            "A 20-bit INDIRECT_BUFFER size of zero leaves no dwords. AGC BRANCH calls nested only for a present target, so its zero size cannot reach this exit. Address and depth cannot resume a zero-size walk.",
            pass,
        ),
        proof(NestedDepthReturn::ROW,
            "translation.reader.packet.nested_depth_return",
            "translation.reader.packet.nested_depth_return.taken",
            "Saved command range; allwhy6-plan.md unreadable suffix",
            NESTED_LIMIT,
            "For each nonzero target size, the depth guard alone decides admission. Depth above MAX_DEPTH leaves the nested call after the stop, regardless of address or size.",
            pass,
        ),
        proof(PrivateInvocation::ROW,
            "translation.reader.packet.private_invocation",
            "translation.reader.packet.private_invocation.taken",
            "AGC private packet layout and the native reader return value",
            PRIVATE_CALL,
            "Every admitted NOP has a marker and operation word. All operation dwords and remaining counts enter the private decoder with two dwords removed; any private refusal occurs in that decoder.",
            pass,
        ),
        proof(ContextWrite::ROW,
            "translation.reader.packet.context_write",
            "translation.reader.packet.context_write.taken",
            "AMD PAL PM4 packet fields and captured command extent",
            CTX_WRITE,
            "PAL ordinal2 is a 16-bit offset plus reserved high bits. With the high bits clear, every offset reaches set_range; its separate register-file bounds check may refuse the write.",
            pass,
        ),
        proof(ShaderWrite::ROW,
            "translation.reader.packet.shader_write",
            "translation.reader.packet.shader_write.taken",
            "AMD PAL PM4 packet fields and captured command extent",
            SH_WRITE,
            "All offsets in bits 15:0 take this arm when ordinal2 bits 31:23 are clear. The intervening bits do not select another arm. set_range independently bounds the write.",
            pass,
        ),
        proof(UconfigWrite::ROW,
            "translation.reader.packet.uconfig_write",
            "translation.reader.packet.uconfig_write.taken",
            "AMD PAL PM4 packet fields and captured command extent",
            UC_WRITE,
            "PAL ordinal2 is a 16-bit offset plus reserved high bits. With the high bits clear, all offsets enter set_range; indexed UCONFIG has a separate opcode and cannot select this arm.",
            pass,
        ),
        proof(OtherEvent::ROW,
            "translation.reader.packet.other_event",
            "translation.reader.packet.other_event.taken",
            "AMD PAL PM4_ME_EVENT_WRITE event_type",
            EVENT_OTHER,
            "The three earlier event comparisons partition the complete six-bit event_type. Every remaining type enters the unnamed-event check; the four-bit index is read by the following decision.",
            pass,
        ),
        proof(GraphicsBase::ROW,
            "translation.reader.packet.graphics_base",
            "translation.reader.packet.graphics_base.taken",
            "AMD PAL PM4_PFP_SET_BASE shader type",
            GRAPHICS_BASE,
            "The argument-base guard has admitted the aligned address and base_index, and shaderType is zero. All remaining address bits are taken verbatim by the graphics assignment.",
            pass,
        ),
        proof(UnknownBases::ROW,
            "translation.reader.packet.unknown_bases",
            "translation.reader.packet.unknown_bases.taken",
            "AMD PAL PM4_PFP_SET_BASE and AGC sceAgcDcbSetBaseIndirectArgs",
            UNKNOWN_BASES,
            "All 16 base_index encodings and both shaderType values take either the DMA-data arm, the argument-base arm, or this final arm. Every operand entering the final arm sets both bits.",
            pass,
        ),
        proof(WaitWord::ROW,
            "translation.reader.packet.wait_word",
            "translation.reader.packet.wait_word.taken",
            "AMD PAL PM4_ME_WAIT_REG_MEM",
            WAIT_WORD,
            "PM4_ME_WAIT_REG_MEM and PM4_ME_WAIT_REG_MEM64 use distinct opcodes. Every admissible WAIT_REG_MEM header selects the dword operand width, independent of wait flags and operands.",
            pass,
        ),
        proof(WaitDoubleword::ROW,
            "translation.reader.packet.wait_doubleword",
            "translation.reader.packet.wait_doubleword.taken",
            "AMD PAL PM4_ME_WAIT_REG_MEM64",
            WAIT_DOUBLEWORD,
            "The WAIT_REG_MEM64 opcode uses two dwords for each compare operand for all legal wait controls. Only the separate WAIT_REG_MEM opcode can select the dword form.",
            pass,
        ),
        proof(NoContext::ROW,
            "translation.reader.packet.no_context",
            "translation.reader.packet.no_context.no",
            REPLAY,
            POLICY,
            "The on specialization is reached through the replay collector, whose diagnostics policy is fixed at queue setup. No type-3 header or payload changes D::ENABLED.",
            fail,
        ),
        proof(SaveContext::ROW,
            "translation.reader.packet.packet_save_context",
            "translation.reader.packet.packet_save_context.yes",
            REPLAY,
            POLICY,
            "D::ENABLED is fixed for CollectWithWhatIf, so every admitted packet supplies its queue, submit, address, opcode and CP route to the context store.",
            pass,
        ),
        proof(ShortPacketPolicy::ROW,
            "translation.reader.packet.packet_short_policy",
            "translation.reader.packet.packet_short_policy.yes",
            REPLAY,
            POLICY,
            "The packet count and opcode choose the short-payload refusal. The diagnostics policy inside that refusal is a compile-time constant across all PM4 payload lengths.",
            pass,
        ),
        proof(RestoreContext::ROW,
            "translation.reader.packet.packet_restore_context",
            "translation.reader.packet.packet_restore_context.yes",
            REPLAY,
            POLICY,
            "The same compile-time policy applies after every returned Flow. None of Next, Skip, Chain or Stop changes whether the prior context is restored.",
            pass,
        ),
        proof(PacketEntryHook::ROW,
            "translation.reader.packet.packet_entry_hook",
            "translation.reader.packet.packet_entry_hook.yes",
            REPLAY,
            POLICY,
            "Starting an On packet evaluation requires the hook to lend the replay batch. No header or payload field can remove that hook before the entry callback.",
            pass,
        ),
        proof(PacketFinishHook::ROW,
            "translation.reader.packet.packet_finish_hook",
            "translation.reader.packet.packet_finish_hook.yes",
            REPLAY,
            POLICY,
            "The replay queue installs the hook before lending the batch and neither packet-body handler nor nested return can take it from this reader.",
            pass,
        ),
        proof(PacketFinishPolicy::ROW,
            "translation.reader.packet.packet_finish_policy",
            "translation.reader.packet.packet_finish_policy.yes",
            REPLAY,
            POLICY,
            "Only the compile-time WhatIf On path can reach this finish decision, including after early returns. Packet fields do not change the specialization.",
            pass,
        ),
        proof(ShortPacketReturn::ROW,
            "translation.reader.packet.short_packet_return",
            "translation.reader.packet.short_packet_return.skip",
            "AMD PAL PM4 packet fields and captured command extent",
            SHORT,
            "The type-3 count supplies an unsigned payload length, and the opcode indexes the minimum table. For every length below that minimum this exit returns Next before the opcode match.",
            pass,
        ),
        proof(IndirectVmidReturn::ROW,
            "translation.reader.packet.indirect_vmid_return",
            "translation.reader.packet.indirect_vmid_return.skip",
            concat!("AMD PAL PM4_PFP_INDIRECT_BUFFER ordinal4", " vmid"),
            VMID,
            "For all 15 nonzero VMID encodings, the return is Next before pre_resume or chain is checked. Neither later flag nor the 20-bit ib_size can produce a chain.",
            pass,
        ),
        proof(IndirectResumeReturn::ROW,
            "translation.reader.packet.indirect_resume_return",
            "translation.reader.packet.indirect_resume_return.skip",
            concat!("AMD PAL PM4_PFP_INDIRECT_BUFFER ordinal4", " pre_resume"),
            RESUME,
            "With VMID zero and pre_resume set, both values of the chain bit and all 20-bit sizes return Next before following the target.",
            pass,
        ),
        proof(IndirectChainReturn::ROW,
            "translation.reader.packet.indirect_chain_return",
            "translation.reader.packet.indirect_chain_return.chain",
            concat!("AMD PAL PM4_PFP_INDIRECT_BUFFER ordinal4", " chain"),
            CHAIN,
            "With VMID and pre_resume clear, chain is a single bit. When set, all target addresses and all 20-bit sizes, including zero, select Flow::Chain.",
            pass,
        ),
        proof(CondSkipReturn::ROW,
            "translation.reader.packet.cond_skip_return",
            "translation.reader.packet.cond_skip_return.skip",
            "AMD PAL PM4_PFP_COND_EXEC exec_count",
            SKIP,
            "A proved zero predicate returns Flow::Skip for each of the 16384 encodings of exec_count, including zero. Every nonzero word falls through before this return.",
            pass,
        ),
        proof(RewindTimeoutReturn::ROW,
            "translation.reader.packet.rewind_timeout_return",
            "translation.reader.packet.rewind_timeout_return.stop",
            REWIND,
            TIMEOUT,
            "All legal REWIND encodings entering the wait have bit 31 clear; the wait result Some(false) is the only input to this exit and always records the timeout and stops.",
            fail,
        ),
        proof(RewindInterruptedReturn::ROW,
            "translation.reader.packet.rewind_interrupted_return",
            "translation.reader.packet.rewind_interrupted_return.stop",
            REWIND,
            INTERRUPTED,
            "The initially clear valid bit selects the wait. A wait result of None always stops, while either Some value is handled by another arm.",
            fail,
        ),
    ]
}

pub(crate) fn owns(row: rdna::seal::RowKey<'_>) -> bool {
    row.family == "wiftrans"
        && matches!(
            row.owner.rsplit("::").next(),
            Some("packet_body" | "packet" | "nested")
        )
        && row
            .owner
            .starts_with("crates/runtime/src/gpu/native_frame/reader.rs::")
}

#[test]
fn packet_reader_seal_fixtures() {
    let catalogue = crate::seal_audit::catalogues::Catalogue::in_tree(
        crate::seal_audit::catalogues::runtime_path(),
        "wiftrans",
    )
    .unwrap();
    let entries: Vec<_> = catalogue
        .entries()
        .unwrap()
        .into_iter()
        .filter(|entry| owns(entry.row))
        .collect();
    let rows: Vec<_> = catalogue
        .catalogue_rows()
        .unwrap()
        .into_iter()
        .filter(|row| owns(row.key))
        .collect();
    assert_eq!(rows.len(), 71);
    let batch = fixture_batch();
    let proofs = domain_proofs();
    let audit = crate::seal_audit::verify(
        rows,
        &entries,
        [&batch],
        crate::seal_audit::AuditMode::UNIT,
        &crate::seal_audit::Proofs {
            domains: &proofs,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
}

fn exercise_opcodes(readers: &mut Readers) {
    // PAL type-3 headers have exactly eight opcode bits. Read both
    // SET_UCONFIG_REG_INDEX forms, which share the opcode.
    for opcode in 0..=255 {
        let len = usize::from(pm4_min::PAYLOAD_MIN[opcode as usize].max(1));
        let mut args = [0; 8];
        if opcode == op::REWIND {
            args[0] = 1 << 31;
        }
        readers.packet(opcode, 0, &args[..len]);
    }
    readers.packet(op::SET_UCONFIG_REG_INDEX, 0, &[1 << 16]);
}

#[test]
fn opcode_witness_uses_the_selected_header_and_handler() {
    use rdna::seal::Outcome;

    let batch = Arc::new(Mutex::new(WitnessBatch::default()));
    let mut readers = Readers::new(&batch, || host(0, 0, true, None));
    exercise_opcodes(&mut readers);
    let mut expected = ["unmodelled"; 256];
    for (route, codes) in [
        ("nop", &[op::NOP][..]),
        ("set_context_reg", &[op::SET_CONTEXT_REG]),
        ("set_context_reg_index", &[op::SET_CONTEXT_REG_INDEX]),
        ("set_sh_registers", &[op::SET_SH_REG, op::SET_SH_REG_INDEX]),
        ("set_uconfig_reg", &[op::SET_UCONFIG_REG]),
        ("set_uconfig_reg_index", &[op::SET_UCONFIG_REG_INDEX]),
        ("set_config_reg", &[op::SET_CONFIG_REG]),
        ("set_sh_reg_offset", &[op::SET_SH_REG_OFFSET]),
        ("load_context_reg_index", &[op::LOAD_CONTEXT_REG_INDEX]),
        ("load_sh_reg_index", &[op::LOAD_SH_REG_INDEX]),
        ("load_uconfig_reg", &[op::LOAD_UCONFIG_REG]),
        ("clear_state", &[op::CLEAR_STATE]),
        ("pfp_sync_me", &[op::PFP_SYNC_ME]),
        ("context_control", &[op::CONTEXT_CONTROL]),
        ("acquire_mem", &[op::ACQUIRE_MEM]),
        ("event_write", &[op::EVENT_WRITE]),
        ("index_type", &[op::INDEX_TYPE]),
        ("index_base", &[op::INDEX_BASE]),
        ("index_buffer_size", &[op::INDEX_BUFFER_SIZE]),
        ("num_instances", &[op::NUM_INSTANCES]),
        ("set_base", &[op::SET_BASE]),
        ("set_predication", &[op::SET_PREDICATION]),
        (
            "draw",
            &[
                op::DRAW_INDEX_2,
                op::DRAW_INDEX_AUTO,
                op::DRAW_INDEX_OFFSET_2,
                op::DRAW_INDIRECT,
                op::DRAW_INDEX_INDIRECT,
                op::DRAW_INDIRECT_MULTI,
                op::DRAW_INDEX_INDIRECT_MULTI,
                op::DRAW_INDEX_MULTI_AUTO,
            ],
        ),
        ("dispatch", &[op::DISPATCH_DIRECT, op::DISPATCH_INDIRECT]),
        ("write_data", &[op::WRITE_DATA]),
        ("copy_data", &[op::COPY_DATA]),
        ("dma_data", &[op::DMA_DATA]),
        ("release_mem", &[op::RELEASE_MEM]),
        ("wait_reg_mem", &[op::WAIT_REG_MEM]),
        ("wait_reg_mem64", &[op::WAIT_REG_MEM64]),
        ("cond_exec", &[op::COND_EXEC]),
        ("indirect_buffer", &[op::INDIRECT_BUFFER]),
        ("rewind", &[op::REWIND]),
    ] {
        for &code in codes {
            expected[code as usize] = route;
        }
    }

    let batch = batch.lock().unwrap();
    let actual: Vec<_> = batch
        .events()
        .filter(|(witness, _, _)| witness.predicate() == "translation.reader.packet.opcode")
        .map(|(witness, _, input)| (input.occurrence.command, witness.outcome()))
        .collect();
    let expected: Vec<_> = expected
        .into_iter()
        .chain(["set_uconfig_reg_index_reserved"])
        .enumerate()
        .map(|(index, route)| (index as u64 + 1, Outcome::Route(route)))
        .collect();
    assert_eq!(actual, expected);
}

#[test]
fn dma_source_guard_owns_the_refusal_across_all_pal_source_fields() {
    use rdna::seal::Outcome;

    for source in 0..4 {
        for sas in 0..2 {
            let batch = Arc::new(Mutex::new(WitnessBatch::default()));
            let mut readers = Readers::new(&batch, || host(0x8765_4321, 0, true, None));
            let control = source << 29 | 1 << 20; // GDS destination also refuses if reached.
            let command = sas << 26 | 4;
            assert_eq!(readers.packet(op::DMA_DATA, 0, &[control, DATA, 0, DATA, 0, command]), Flow::Next);
            readers.assert_same_state();

            let refused = source == 1 && sas == 1;
            let reports = readers.dma_reports.lock().unwrap();
            let (branch, outcome) = if refused {
                assert_eq!(*reports, [DmaReport::Source(false), DmaReport::Refusal(1)]);
                ("translation.reader.packet.dma_source.no", Outcome::Fail)
            } else {
                assert_eq!(*reports, [DmaReport::Source(true)]);
                ("translation.reader.packet.dma_source.yes", Outcome::Pass)
            };
            for (skips, count, word) in [
                (&readers.on.skips, readers.on.counts.dma_data, readers.on.host.rd32(DATA.into())),
                (&readers.off.skips, readers.off.counts.dma_data, readers.off.host.rd32(DATA.into())),
            ] {
                assert_eq!(count, 1);
                assert_eq!(word, 0x8765_4321);
                assert_eq!(skips.count(DMA_DATA_SRC_SEL_SAS_UNMODELLED), u64::from(refused));
                assert_eq!(skips.count(name::DMA_DATA_DST_REGISTER_OR_GDS), u64::from(!refused));
            }

            let batch = batch.lock().unwrap();
            let sealed: Vec<_> = batch.events()
                .filter(|(_, _, input)| input.row == packet_seal::DmaSource::ROW)
                .map(|(witness, _, input)| (witness.branch(), witness.outcome(), input.occurrence.command))
                .collect();
            assert_eq!(sealed, [(branch, outcome, 1)]);
        }
    }
}

#[test]
fn dma_reports_and_discarded_source_decisions_do_not_earn_credit() {
    let batch = Arc::new(Mutex::new(WitnessBatch::default()));
    let mut readers = Readers::new(&batch, || host(0, 0, true, None));
    readers.on.hook = Some(Box::new(Capture {
        batch: batch.clone(),
        findings: readers.findings.clone(),
        supplied_short_finding: false,
        cond_reports: CondReports::default(),
        dma_reports: readers.dma_reports.clone(),
        collect_witnesses: false,
    }));
    assert_eq!(readers.packet(op::DMA_DATA, 0, &[0; 6]), Flow::Next);
    assert_eq!(readers.packet(op::DMA_DATA, 0, &[1 << 29, 0, 0, 0, 0, 1 << 26]), Flow::Next);
    assert_eq!(*readers.dma_reports.lock().unwrap(), [
        DmaReport::Source(true), DmaReport::Source(false), DmaReport::Refusal(1),
    ]);

    let mut batch = batch.lock().unwrap();
    for (words, expected) in [((0, 0), Ok(())), ((1 << 29, 1 << 26), Err(1))] {
        let (pending, result) = evaluate::<SealOn, packet_seal::DmaSource>(
            &mut batch, Some(Run::Fixture), || readers.on.reader_at(COMMAND), words,
        );
        assert_eq!(result, expected);
        drop(pending);
    }
    assert_eq!(batch.events().count(), 0);
}

#[test]
fn rewind_result_returned_without_a_native_seal_earns_no_witness() {
    let capture = Arc::new(Mutex::new(WitnessBatch::default()));
    let mut batch = WitnessBatch::default();
    for (word, unreadable, expected) in [
        (1 << 31, None, Some(true)),
        (0, None, Some(false)),
        (0, Some(COMMAND + 4), None),
    ] {
        let mut readers = Readers::new(&capture, || rewind_host(word, unreadable, None));
        let result = readers.off.wait_rewind_valid(&mut Evaluation::off(), COMMAND);
        let mut late = packet_seal::begin::<SealOn>(
            &mut batch, Some(Run::Fixture), || readers.off.reader_at(COMMAND),
            packet_seal::RewindWait::ROW, packet_seal::RewindWait::FACTS,
        );
        // Adoption with a handle opened after the wait has returned cannot
        // publish a ready, timeout or interruption on its own.
        assert_eq!(Reader::<StrictCensus>::adopt_rewind_wait(&mut late, result), expected);
    }
    assert_eq!(batch.events().count(), 0);
}

#[test]
fn packet_exit_reports_cannot_credit_unreached_handlers() {
    let batch = Arc::new(Mutex::new(WitnessBatch::default()));
    let mut readers = Readers::new(&batch, || host(0, 0, true, None));
    assert_eq!(readers.packet(op::DMA_DATA, 0, &[1 << 29]), Flow::Next);
    assert_eq!(readers.packet(op::INDIRECT_BUFFER, 0, &[DATA, 0, 1 << 24 | 1 << 30 | 1 << 20]), Flow::Next);
    assert_eq!(readers.packet(op::INDIRECT_BUFFER, 0, &[DATA, 0, 1 << 30 | 1 << 20]), Flow::Next);
    assert_eq!(readers.packet(op::INDIRECT_BUFFER, 0, &[DATA, 0, 0]), Flow::Next);
    readers.on.depth = MAX_DEPTH + 1;
    readers.off.depth = MAX_DEPTH + 1;
    assert_eq!(readers.packet(op::INDIRECT_BUFFER, 0, &[DATA, 0, 1]), Flow::Next);
    assert_eq!(readers.packet(op::REWIND, 0, &[1 << 31]), Flow::Next);
    assert_eq!(readers.packet(op::REWIND, 0, &[0]), Flow::Stop);
    assert_eq!(readers.packet(op::SET_BASE, 0, &[1, DATA, 0]), Flow::Next);
    assert_eq!(readers.packet(op::SET_BASE, 0, &[7, DATA, 0]), Flow::Next);
    readers.assert_same_state();

    let batch = batch.lock().unwrap();
    for (row, commands) in [
        (packet_seal::DmaSource::ROW, &[][..]),
        (packet_seal::ShortPacketReturn::ROW, &[1][..]),
        (packet_seal::IndirectVmidReturn::ROW, &[2][..]),
        (packet_seal::IndirectResumeReturn::ROW, &[3][..]),
        (packet_seal::IndirectChainReturn::ROW, &[][..]),
        (packet_seal::NestedEmptyReturn::ROW, &[4][..]),
        (packet_seal::NestedDepthReturn::ROW, &[5][..]),
        (packet_seal::RewindTimeoutReturn::ROW, &[7][..]),
        (packet_seal::RewindInterruptedReturn::ROW, &[][..]),
        (packet_seal::UnknownBases::ROW, &[9][..]),
    ] {
        let actual: Vec<_> = batch.events()
            .filter(|(_, _, input)| input.row == row)
            .map(|(_, _, input)| input.occurrence.command)
            .collect();
        assert_eq!(actual, commands, "{}", row.check);
    }
    assert!(batch.events().all(|(witness, _, input)|
        input.occurrence.command != 1 || witness.predicate() != "translation.reader.packet.opcode"
    ));
}

#[test]
fn cond_exec_mapping_admits_only_mapped_intervals() {
    use rdna::seal::Outcome;
    const MAPPED: &str = "translation.reader.packet.cond_mapped_read.taken";
    const UNMAPPED: &str = "translation.reader.packet.cond_mapped_read.unmapped";
    for (mapped, read_unproved, flow, branch, outcome, proof_checked) in [
        (false, false, Flow::Next, UNMAPPED, Outcome::Fail, false),
        (true, true, Flow::Stop, MAPPED, Outcome::Pass, true),
        (true, false, Flow::Skip(1), MAPPED, Outcome::Pass, true),
    ] {
        let batch = Arc::new(Mutex::new(WitnessBatch::default()));
        let mut readers = Readers::new(&batch, || {
            host(0, 0, mapped, read_unproved.then_some(u64::from(DATA)))
        });
        assert_eq!(readers.packet(op::COND_EXEC, 0, &[DATA, 0, 0, 1]), flow);
        let cond_command = readers.on.reader_at(COMMAND).cmd();
        // A matching address on an unrelated packet cannot earn this receipt.
        assert_eq!(readers.packet(op::NOP, 0, &[DATA]), Flow::Next);
        readers.assert_same_state();

        let batch = batch.lock().unwrap();
        let mappings: Vec<_> = batch.events()
            .filter(|(_, _, input)| input.row == packet_seal::CondMappedRead::ROW)
            .map(|(witness, _, input)| (witness.branch(), witness.outcome(), input.occurrence.command))
            .collect();
        assert_eq!(mappings, [(branch, outcome, cond_command)]);
        assert_eq!(
            batch.events().filter(|(_, _, input)| input.row == packet_seal::CondVisible::ROW).count(),
            usize::from(proof_checked),
        );
    }
}

#[test]
fn unproved_cond_exec_records_shadows_and_credits_only_the_stop() {
    use rdna::seal::Outcome;
    let batch = Arc::new(Mutex::new(WitnessBatch::default()));
    let mut readers = Readers::new(&batch, || host(0, 0, true, Some(u64::from(DATA))));
    assert_eq!(readers.packet(op::COND_EXEC, 0, &[DATA, 0, 0, 7]), Flow::Stop);
    readers.assert_same_state();

    let reports = readers.cond_reports.lock().unwrap();
    assert!(matches!(
        reports.as_slice(),
        [
            (TranslationCheck::Site(visible), WhatIfOutcome::Assumed { pass: true, .. }),
            (TranslationCheck::Site(stop), WhatIfOutcome::Assumed { pass: false, .. }),
            (TranslationCheck::Site(word), WhatIfOutcome::MaskEqual { mask: u32::MAX, expected: 0 })
        ] if visible.id == sites::COND_VISIBLE.id
            && stop.id == sites::COND_PROOF_STOP.id
            && word.id == sites::COND_WORD.id
    ));
    let batch = batch.lock().unwrap();
    let cond_rows = [
        packet_seal::CondVisible::ROW,
        packet_seal::CondProofStop::ROW,
        packet_seal::CondWord::ROW,
        packet_seal::CondSkipReturn::ROW,
    ];
    let evidence: Vec<_> = batch.events()
        .filter(|(_, _, input)| cond_rows.contains(&input.row))
        .map(|(witness, _, input)| (witness.branch(), witness.outcome(), input.scenario))
        .collect();
    assert_eq!(
        evidence,
        [
            ("translation.reader.packet.cond_visible.unproved", Outcome::Fail, "recorded_packet"),
            ("translation.reader.packet.cond_proof_stop.stop", Outcome::Fail, "recorded_packet"),
        ]
    );
}

#[test]
fn proved_cond_exec_credits_the_adopted_word_route() {
    use rdna::seal::Outcome;
    for (word, flow, branch, outcome) in [
        (0, Flow::Skip(7), "translation.reader.packet.cond_word.zero", Outcome::Pass),
        (1, Flow::Next, "translation.reader.packet.cond_word.nonzero", Outcome::Fail),
        (u32::MAX, Flow::Next, "translation.reader.packet.cond_word.nonzero", Outcome::Fail),
    ] {
        let batch = Arc::new(Mutex::new(WitnessBatch::default()));
        let mut readers = Readers::new(&batch, || host(word, 0, true, None));
        assert_eq!(readers.packet(op::COND_EXEC, 0, &[DATA, 0, 0, 7]), flow);
        readers.assert_same_state();
        assert!(readers.cond_reports.lock().unwrap().is_empty());

        let batch = batch.lock().unwrap();
        let routes: Vec<_> = batch.events()
            .filter(|(_, _, input)| input.row == packet_seal::CondWord::ROW)
            .map(|(witness, _, input)| (witness.branch(), witness.outcome(), input.scenario))
            .collect();
        assert_eq!(routes, [(branch, outcome, "cond_word")]);
        assert_eq!(
            batch.events().filter(|(_, _, input)| input.row == packet_seal::CondSkipReturn::ROW).count(),
            usize::from(word == 0),
        );
    }
}

#[test]
fn nested_packet_keeps_the_parent_finish_identity() {
    let batch = Arc::new(Mutex::new(WitnessBatch::default()));
    let buffer = [3 << 30 | 2 << 16 | op::INDIRECT_BUFFER << 8, DATA, 0, 2];
    let mut readers = Readers::new(&batch, || {
        let host = host(0, 0, true, None);
        host.memory.put(COMMAND, &buffer);
        host.memory
            .put(u64::from(DATA), &[3 << 30 | op::NOP << 8, 0]);
        host
    });
    readers.on.run(COMMAND, buffer.len() as u32);
    readers.off.run(COMMAND, buffer.len() as u32);
    readers.assert_same_state();

    let batch = batch.lock().unwrap();
    let event_sequences: Vec<_> = batch.events()
        .map(|(_, sequence, _)| sequence)
        .collect();
    assert!(event_sequences.windows(2).all(|pair| pair[0] < pair[1]));
    let opcode_commands: Vec<_> = batch.events()
        .filter(|(witness, _, _)| witness.predicate() == "translation.reader.packet.opcode")
        .map(|(_, _, input)| input.occurrence.command)
        .collect();
    assert_eq!(opcode_commands, [1, 2]);
    for check in [
        packet_seal::PacketFinishPolicy::ROW,
        packet_seal::PacketFinishHook::ROW,
        packet_seal::RestoreContext::ROW,
    ] {
        let events: Vec<_> = batch
            .events()
            .filter(|(_, _, input)| input.row == check)
            .map(|(_, _, input)| (input.occurrence.generation, input.occurrence.command))
            .collect();
        assert_eq!(events, [(u64::from(DATA), 2), (COMMAND, 1)], "{check:?}");
    }
}
