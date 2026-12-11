use super::*;
use crate::gpu::native_frame::{
    FlipInfo, SparseHost,
    issue::allwhy::{CollectWithWhatIf, StrictCensus},
};
use crate::seal_audit::{Direction, DomainProof};
use packet_seal::Decision;
use rdna::seal::{Run, WitnessBatch};
use std::{sync::Mutex, time::Duration};

const COMMAND: u64 = 0x1000;
const DATA: u32 = 0x2000;

type Findings = Arc<Mutex<Vec<(At, &'static str, u32)>>>;

struct Capture {
    batch: Arc<Mutex<WitnessBatch>>,
    findings: Findings,
    supplied_short_finding: bool,
}
impl CommandHook for Capture {
    fn command(&mut self, _: &CommandCtx<'_>) {}

    fn with_what_if_packet_decisions(&mut self, evaluate: &mut dyn FnMut(&mut WitnessBatch, Run)) {
        evaluate(&mut self.batch.lock().unwrap(), Run::Fixture);
    }

    fn supplies_short_packet_finding(&self) -> bool {
        self.supplied_short_finding
    }

    fn replay_reader_finding(
        &mut self,
        packet: Option<(At, u32, bool)>,
        why: &'static str,
        detail: u32,
    ) {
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
    }

    fn rd32(&self, addr: u64) -> u32 {
        assert_ne!(
            self.unreadable,
            Some(addr),
            "read after the command-time proof refused"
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
    fn pause(&self, _: u32) {}
    fn wait_budget(&self) -> Duration {
        Duration::ZERO
    }
}

fn host(data: u32, command_word: u32, mapped: bool, unreadable: Option<u64>) -> Arc<PacketHost> {
    let memory = SparseHost::new();
    memory.put(COMMAND + 4, &[command_word]);
    memory.put(u64::from(DATA), &[data]);
    if !mapped {
        memory.set_limits(u64::MAX, u64::from(DATA));
    }
    Arc::new(PacketHost { memory, unreadable })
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
}

impl Readers {
    fn new(batch: &Arc<Mutex<WitnessBatch>>, make_host: impl Fn() -> Arc<PacketHost>) -> Self {
        let mut on =
            Reader::with_diagnostics("packet-seal", 0, true, make_host(), Default::default());
        let findings = Findings::default();
        on.hook = Some(Box::new(Capture {
            batch: batch.clone(),
            findings: findings.clone(),
            supplied_short_finding: true,
        }));
        let mut off =
            Reader::with_diagnostics("packet-off", 0, true, make_host(), Default::default());
        off.hook = Some(Box::new(Capture {
            batch: batch.clone(),
            findings: findings.clone(),
            supplied_short_finding: false,
        }));
        Self { on, off, findings }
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

    for (loaded, live_word, unreadable, expected) in [
        (1 << 31, 1 << 31, None, Flow::Next),
        (0, 1 << 31, None, Flow::Next),
        (0, 0, None, Flow::Stop),
        (0, 0, Some(COMMAND + 4), Flow::Stop),
    ] {
        let mut readers = Readers::new(&batch, || host(0, live_word, true, unreadable));
        assert_eq!(readers.packet(op::REWIND, 0, &[loaded]), expected);
        readers.assert_same_state();
    }
    Arc::try_unwrap(batch).ok().unwrap().into_inner().unwrap()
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
const COND_MAPPED_READ: &str = "the COND_EXEC address has a mapped host interval of four bytes";
const SHORT_DRAW: &str = "the packet failed PAYLOAD_MIN under the type-3 opcode";
const COND_PROOF: &str = "only the mapped COND_EXEC word's CPU read proof is supplied as a premise";
const SHORT_HOOK: &str = "the run-all replay supplies its installed hook for a short CP packet";

fn prove_exit_domain(classes: &[(&str, &str)], premises: &str) -> bool {
    if premises == SHORT_DRAW {
        return classes == [("short_packet_opcode", "failed_shared_minimum")]
            && (0..256)
                .filter(|&opcode| draw_or_dispatch(opcode))
                .all(|opcode| pm4_min::PAYLOAD_MIN[opcode as usize] == 0);
    }
    if premises == COND_PROOF {
        if classes != [("cond_read_proof_supplied", "mapped_address")] {
            return false;
        }
        let batch = Arc::new(Mutex::new(WitnessBatch::default()));
        let mut readers = Readers::new(&batch, || host(0, 0, true, Some(u64::from(DATA))));
        assert_eq!(
            readers.packet(op::COND_EXEC, 0, &[DATA, 0, 0, 1]),
            Flow::Stop
        );
        let batch = batch.lock().unwrap();
        let witnesses: Vec<_> = batch
            .events()
            .filter(|(_, _, input)| input.scenario == "cond_read_proof_supplied")
            .map(|(witness, _, input)| (input.row, witness.outcome()))
            .collect();
        return witnesses
            == [
                (packet_seal::CondVisible::ROW, rdna::seal::Outcome::Pass),
                (packet_seal::CondProofStop::ROW, rdna::seal::Outcome::Fail),
            ];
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
        COND_MAPPED_READ => assert_eq!(
            readers.packet(op::COND_EXEC, 0, &[DATA, 0, 0, 1]),
            Flow::Skip(1)
        ),
        _ => return false,
    }
    readers.assert_same_state();
    true
}

pub(crate) fn domain_proofs() -> Vec<DomainProof<'static>> {
    use packet_seal::*;
    fn proof<G: Decision>(
        predicate: &'static str,
        branch: &'static str,
        source: &'static str,
        premises: &'static str,
        exclusion: &'static str,
        direction: Direction,
    ) -> DomainProof<'static> {
        DomainProof {
            row: G::ROW,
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
            classes: &[("cond_read_proof_supplied", "mapped_address")],
            ..proof::<CondVisible>(
                "translation.reader.packet.cond_visible",
                "translation.reader.packet.cond_visible.readable",
                "AMD PAL PM4_PFP_COND_EXEC: addr_lo, addr_hi and exec_count",
                COND_PROOF,
                "With the CPU-read premise supplied, the visibility admission succeeds without proving a word value.",
                pass,
            )
        },
        DomainProof {
            classes: &[("cond_read_proof_supplied", "mapped_address")],
            ..proof::<CondProofStop>(
                "translation.reader.packet.cond_proof_stop",
                "translation.reader.packet.cond_proof_stop.continue",
                "AMD PAL PM4_PFP_COND_EXEC",
                COND_PROOF,
                "The CPU-read premise excludes the visibility refusal's early stop.",
                fail,
            )
        },
        DomainProof {
            classes: &[("short_packet_hook_supplied", "replay_queue_hook")],
            ..proof::<ShortPacketHook>(
                "translation.reader.packet.short_packet_hook",
                "translation.reader.packet.short_packet_hook.installed",
                "Reader::packet_body and the CommandHook replay interface",
                SHORT_HOOK,
                "The installed hook admits the short CP finding while preserving the ordinary short-packet refusal.",
                pass,
            )
        },
        DomainProof {
            classes: &[("short_packet_opcode", "failed_shared_minimum")],
            ..proof::<ShortDraw>(
                "translation.reader.packet.short_draw",
                "translation.reader.packet.short_draw.non_draw",
                "Reader::draw_or_dispatch and pm4_min::PAYLOAD_MIN exclude all draw and dispatch opcodes from this gate",
                SHORT_DRAW,
                "Every draw and dispatch has a zero minimum and cannot fail an unsigned extent comparison.",
                fail,
            )
        },
        proof::<NestedEmptyReturn>(
            "translation.reader.packet.nested_empty_return",
            "translation.reader.packet.nested_empty_return.taken",
            "AMD PAL PM4 packet fields and captured command extent",
            NESTED_EMPTY,
            "The walk returns before checking depth or reading the target.",
            pass,
        ),
        proof::<NestedDepthReturn>(
            "translation.reader.packet.nested_depth_return",
            "translation.reader.packet.nested_depth_return.taken",
            "Saved command range; allwhy6-plan.md unreadable suffix",
            NESTED_LIMIT,
            "The depth refusal ends the nested call before the buffer walk.",
            pass,
        ),
        proof::<PrivateInvocation>(
            "translation.reader.packet.private_invocation",
            "translation.reader.packet.private_invocation.taken",
            "AGC private packet layout and the native reader return value",
            PRIVATE_CALL,
            "The work is delegated through the private decoder with the two wrapper words removed.",
            pass,
        ),
        proof::<ContextWrite>(
            "translation.reader.packet.context_write",
            "translation.reader.packet.context_write.taken",
            "AMD PAL PM4 packet fields and captured command extent",
            CTX_WRITE,
            "The regular context register run receives the decoded register offset.",
            pass,
        ),
        proof::<ShaderWrite>(
            "translation.reader.packet.shader_write",
            "translation.reader.packet.shader_write.taken",
            "AMD PAL PM4 packet fields and captured command extent",
            SH_WRITE,
            "The regular shader register run receives the low 16-bit offset.",
            pass,
        ),
        proof::<UconfigWrite>(
            "translation.reader.packet.uconfig_write",
            "translation.reader.packet.uconfig_write.taken",
            "AMD PAL PM4 packet fields and captured command extent",
            UC_WRITE,
            "The regular UCONFIG register run receives the decoded offset.",
            pass,
        ),
        proof::<OtherEvent>(
            "translation.reader.packet.other_event",
            "translation.reader.packet.other_event.taken",
            "AMD PAL PM4_ME_EVENT_WRITE event_type",
            EVENT_OTHER,
            "The remaining events enter the unnamed-event index check.",
            pass,
        ),
        proof::<GraphicsBase>(
            "translation.reader.packet.graphics_base",
            "translation.reader.packet.graphics_base.taken",
            "AMD PAL PM4_PFP_SET_BASE shader type",
            GRAPHICS_BASE,
            "The base is assigned to the graphics indirect arguments.",
            pass,
        ),
        proof::<UnknownBases>(
            "translation.reader.packet.unknown_bases",
            "translation.reader.packet.unknown_bases.taken",
            "AMD PAL PM4_PFP_SET_BASE and AGC sceAgcDcbSetBaseIndirectArgs",
            UNKNOWN_BASES,
            "Both indirect argument bases become unknown.",
            pass,
        ),
        proof::<WaitWord>(
            "translation.reader.packet.wait_word",
            "translation.reader.packet.wait_word.taken",
            "AMD PAL PM4_ME_WAIT_REG_MEM",
            WAIT_WORD,
            "The native wait handler uses dword payload values.",
            pass,
        ),
        proof::<WaitDoubleword>(
            "translation.reader.packet.wait_doubleword",
            "translation.reader.packet.wait_doubleword.taken",
            "AMD PAL PM4_ME_WAIT_REG_MEM64",
            WAIT_DOUBLEWORD,
            "The native wait handler uses doubleword payload values.",
            pass,
        ),
        proof::<CondMappedRead>(
            "translation.reader.packet.cond_mapped_read",
            "translation.reader.packet.cond_mapped_read.taken",
            "AMD PAL PM4_PFP_COND_EXEC",
            COND_MAPPED_READ,
            "The reader asks for a command-time CPU read proof of that interval.",
            pass,
        ),
        proof::<NoContext>(
            "translation.reader.packet.no_context",
            "translation.reader.packet.no_context.no",
            REPLAY,
            POLICY,
            "Run-all replay selects the diagnostics specialization before entering the reader.",
            fail,
        ),
        proof::<SaveContext>(
            "translation.reader.packet.packet_save_context",
            "translation.reader.packet.packet_save_context.yes",
            REPLAY,
            POLICY,
            "The CollectWithWhatIf specialization always saves packet context.",
            pass,
        ),
        proof::<ShortPacketPolicy>(
            "translation.reader.packet.packet_short_policy",
            "translation.reader.packet.packet_short_policy.yes",
            REPLAY,
            POLICY,
            "The CollectWithWhatIf specialization enables replay diagnostics.",
            pass,
        ),
        proof::<RestoreContext>(
            "translation.reader.packet.packet_restore_context",
            "translation.reader.packet.packet_restore_context.yes",
            REPLAY,
            POLICY,
            "The CollectWithWhatIf specialization always restores packet context.",
            pass,
        ),
        proof::<PacketEntryHook>(
            "translation.reader.packet.packet_entry_hook",
            "translation.reader.packet.packet_entry_hook.yes",
            REPLAY,
            POLICY,
            "The replay queue installs the hook that owns the scoped batch.",
            pass,
        ),
        proof::<PacketFinishHook>(
            "translation.reader.packet.packet_finish_hook",
            "translation.reader.packet.packet_finish_hook.yes",
            REPLAY,
            POLICY,
            "The installed replay queue hook remains present through packet consumption.",
            pass,
        ),
        proof::<PacketFinishPolicy>(
            "translation.reader.packet.packet_finish_policy",
            "translation.reader.packet.packet_finish_policy.yes",
            REPLAY,
            POLICY,
            "The replay scope exists only for the WhatIf On specialization.",
            pass,
        ),
        proof::<ShortPacketReturn>(
            "translation.reader.packet.short_packet_return",
            "translation.reader.packet.short_packet_return.skip",
            "AMD PAL PM4 packet fields and captured command extent",
            SHORT,
            "Every short admission returns Next and bypasses opcode execution.",
            pass,
        ),
        proof::<IndirectVmidReturn>(
            "translation.reader.packet.indirect_vmid_return",
            "translation.reader.packet.indirect_vmid_return.skip",
            concat!("AMD PAL PM4_PFP_INDIRECT_BUFFER ordinal4", " vmid"),
            VMID,
            "The VMID refusal comes before pre_resume and chain, and leaves the walk on the outer buffer.",
            pass,
        ),
        proof::<IndirectResumeReturn>(
            "translation.reader.packet.indirect_resume_return",
            "translation.reader.packet.indirect_resume_return.skip",
            concat!("AMD PAL PM4_PFP_INDIRECT_BUFFER ordinal4", " pre_resume"),
            RESUME,
            "The pre_resume refusal comes before the chain check and cannot follow the target.",
            pass,
        ),
        proof::<IndirectChainReturn>(
            "translation.reader.packet.indirect_chain_return",
            "translation.reader.packet.indirect_chain_return.chain",
            concat!("AMD PAL PM4_PFP_INDIRECT_BUFFER ordinal4", " chain"),
            CHAIN,
            "The admitted chain branch returns its original aligned target address and low 20-bit size.",
            pass,
        ),
        proof::<CondSkipReturn>(
            "translation.reader.packet.cond_skip_return",
            "translation.reader.packet.cond_skip_return.skip",
            "AMD PAL PM4_PFP_COND_EXEC exec_count",
            SKIP,
            "The zero predicate reaches the skip return for every 14-bit execution count.",
            pass,
        ),
        proof::<RewindTimeoutReturn>(
            "translation.reader.packet.rewind_timeout_return",
            "translation.reader.packet.rewind_timeout_return.stop",
            REWIND,
            TIMEOUT,
            "The wait result Some(false) stops the walk with the named timeout.",
            fail,
        ),
        proof::<RewindInterruptedReturn>(
            "translation.reader.packet.rewind_interrupted_return",
            "translation.reader.packet.rewind_interrupted_return.stop",
            REWIND,
            INTERRUPTED,
            "The interrupted wait stops the walk before any follow-on command.",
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
