use super::*;
use crate::gpu::native_frame::{
    SparseHost,
    effects::{FlipInfo, Words},
    issue::allwhy::{CollectWithWhatIf, StrictCensus},
};
use crate::seal_audit::{self, AuditMode, Direction, DomainProof, LiveOnlyProof, Proofs};
use rdna::seal::{RowKey, Run, WitnessBatch, registry::SiteOwner};
use std::{cell::Cell, ops::Range, sync::Mutex, time::Duration};

const COMMAND: u64 = 0x1000;
const DATA: u64 = 0x6000;
const LIMIT: u64 = 0x10000;
const FILLER: u32 = 2 << 30;

thread_local! {
    static FAIL_RESERVATION: Cell<bool> = const { Cell::new(false) };
}

pub(super) fn take_reservation_failure() -> bool {
    FAIL_RESERVATION.replace(false)
}

struct FixtureHost {
    mem: SparseHost,
    command: Vec<u32>,
    data: Vec<u32>,
    map_end: u64,
    blocked_read: Range<u64>,
    expose_views: bool,
}

impl FixtureHost {
    fn new(command: &[u32], data: &[u32]) -> Self {
        let mem = SparseHost::new();
        mem.put(COMMAND, command);
        mem.put(DATA, data);
        Self { mem, command: command.to_vec(), data: data.to_vec(), map_end: LIMIT,
            blocked_read: 0..0, expose_views: false }
    }
}

impl Host for FixtureHost {
    fn valid(&self, address: u64, bytes: u64) -> bool {
        address.checked_add(bytes).is_some_and(|end| end <= LIMIT)
    }

    fn mapped(&self, address: u64, bytes: u64) -> bool {
        self.valid(address, bytes) && address + bytes <= self.map_end
    }

    fn view(&self, address: u64, dwords: u64) -> Option<Words> {
        if !self.expose_views {
            return None;
        }
        let (base, words) = if address >= DATA { (DATA, &self.data) } else { (COMMAND, &self.command) };
        let offset = usize::try_from(address.checked_sub(base)? / 4).ok()?;
        let end = offset.checked_add(usize::try_from(dwords).ok()?)?;
        let view = words.get(offset..end)?;
        Some(Words::new(view.as_ptr().cast(), view.len()))
    }

    fn check_read(&self, address: u64, bytes: u64, _: &'static str) -> bool {
        !(address < self.blocked_read.end && self.blocked_read.start < address.saturating_add(bytes))
    }

    fn rd32(&self, address: u64) -> u32 { self.mem.rd32(address) }
    fn rd64(&self, address: u64) -> u64 { self.mem.rd64(address) }
    fn wr32(&self, address: u64, value: u32) { self.mem.wr32(address, value) }
    fn wr64(&self, address: u64, value: u64) { self.mem.wr64(address, value) }
    fn copy(&self, dst: u64, src: u64, bytes: u64) { self.mem.copy(dst, src, bytes) }
    fn clock(&self) -> u64 { self.mem.clock() }
    fn shutting_down(&self) -> bool { false }
    fn eop(&self, _: u32) {}
    fn flip(&self, handle: i32, index: i32, arg: i64) -> Result<FlipInfo, i32> { self.mem.flip(handle, index, arg) }
    fn display_busy(&self, _: i32, _: i32) -> bool { false }
    fn note_flip(&self) -> u64 { self.mem.note_flip() }
    fn pause(&self, _: u32) {}
    fn wait_budget(&self) -> Duration { Duration::ZERO }
}

struct Capture(Arc<Mutex<WitnessBatch>>);
impl CommandHook for Capture {
    fn command(&mut self, _: &CommandCtx<'_>) {}

    fn with_what_if_reader_seal(&mut self, evaluate: &mut dyn FnMut(&mut WitnessBatch, Run)) {
        evaluate(&mut self.0.lock().unwrap(), Run::Fixture);
    }
}

fn reader(batch: &Arc<Mutex<WitnessBatch>>, host: FixtureHost) -> Reader<CollectWithWhatIf> {
    let mut reader = Reader::with_diagnostics("reader-seal", 0, true, Arc::new(host), Default::default());
    reader.hook = Some(Box::new(Capture(Arc::clone(batch))));
    reader
}

fn packet(opcode: u32, words: &[u32]) -> Vec<u32> {
    let header = 3 << 30 | (words.len() as u32 - 1) << 16 | opcode << 8;
    std::iter::once(header).chain(words.iter().copied()).collect()
}

fn private(opcode: u32, words: &[u32]) -> Vec<u32> {
    let payload: Vec<_> = [DS_MAGIC, opcode].into_iter().chain(words.iter().copied()).collect();
    packet(op::NOP, &payload)
}

fn branch_fixture(ctl: u32, compare_at: u64, target: u64, size: u32) -> Vec<u32> {
    private(pop::BRANCH, &[
        ctl, compare_at as u32, (compare_at >> 32) as u32, u32::MAX, 0,
        3, 0, target as u32, (target >> 32) as u32, size, 0, 0, 0,
    ])
}

fn run(batch: &Arc<Mutex<WitnessBatch>>, commands: &[u32], data: &[u32]) {
    reader(batch, FixtureHost::new(commands, data)).run(COMMAND, commands.len() as u32);
}

fn walk_fixtures(batch: &Arc<Mutex<WitnessBatch>>) {
    let counted_nop = packet(op::NOP, &[0]);
    let single_nop = 3 << 30 | 0x3fff << 16 | op::NOP << 8;
    for commands in [&[][..], &[FILLER], &[0, 0], &[1 << 30], &[single_nop], &counted_nop] {
        run(batch, commands, &[]);
    }
    let mut unmapped = FixtureHost::new(&counted_nop, &[]);
    unmapped.map_end = COMMAND;
    let mut unmapped = reader(batch, unmapped);
    unmapped.run(COMMAND, counted_nop.len() as u32);
    unmapped.walk(COMMAND, counted_nop.len() as u32, 1);
    run(batch, &counted_nop[..1], &[]);
    // The recorded root fits, but the truncation's declared payload may cross the address space.
    let host = FixtureHost::new(&[], &[]);
    host.mem.put(LIMIT - 4, &counted_nop[..1]);
    reader(batch, host).run(LIMIT - 4, 1);

    let mut blocked = FixtureHost::new(&counted_nop, &[]);
    blocked.blocked_read = COMMAND..COMMAND + 4;
    reader(batch, blocked).run(COMMAND, counted_nop.len() as u32);

    let mut streamed = vec![FILLER; FETCH_DWORDS as usize + 1];
    let write = packet(op::SET_SH_REG, &[1, 777]);
    streamed[..write.len()].copy_from_slice(&write);
    streamed[write.len()] = 1 << 30;
    for (expose_views, blocked_read) in [
        (true, 0..0),
        (false, 0..0),
        (false, COMMAND..COMMAND + 4),
        (false, COMMAND + 4..COMMAND + 8),
    ] {
        let mut host = FixtureHost::new(&streamed, &[]);
        host.expose_views = expose_views;
        host.blocked_read = blocked_read;
        reader(batch, host).run(COMMAND, streamed.len() as u32);
    }
    run(batch, &write, &[]);
    run(batch, &packet(op::REWIND, &[1 << 31]), &[]);
    run(batch, &packet(op::COND_EXEC, &[DATA as u32, 0, 0, 1]), &[0]);

    let chain = packet(op::INDIRECT_BUFFER, &[DATA as u32, 0, (1 << 20) | 1]);
    run(batch, &chain, &[FILLER]);
    let mut blocked = FixtureHost::new(&chain, &[FILLER]);
    blocked.blocked_read = DATA..DATA + 4;
    reader(batch, blocked).run(COMMAND, chain.len() as u32);
    run(batch, &packet(op::INDIRECT_BUFFER, &[LIMIT as u32, 0, (1 << 20) | 1]), &[]);
}

fn load_fixtures(batch: &Arc<Mutex<WitnessBatch>>) {
    for layout in [&[DATA as u32, 0][..], &[DATA as u32, 0, 0], &[DATA as u32, 0, 0, 0]] {
        run(batch, &packet(op::LOAD_SH_REG_INDEX, layout), &[]);
    }
    for flags in 0..4 {
        run(batch, &packet(op::LOAD_SH_REG_INDEX, &[DATA as u32 | flags, 0, 0]), &[]);
    }

    let load = packet(op::LOAD_SH_REG_INDEX, &[DATA as u32, 0, 1]);
    let mut host = FixtureHost::new(&load, &[1, 55]);
    host.expose_views = true;
    let mut native = reader(batch, host);
    native.run(COMMAND, load.len() as u32);
    assert_eq!(native.reg(Space::Sh, 1), 55);
    assert!(native.regs.proven(Space::Sh, 1));

    let mut bytes = vec![0; CPU_PAGE as usize];
    bytes[..4].copy_from_slice(&1u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&88u32.to_le_bytes());
    native.cpu_pages = Some(Arc::new(CpuPages {
        vers: Arc::new(vec![CpuVer { page: DATA, first_sub: 0, last_sub: 1, bytes }]),
        pages: HashSet::from([DATA]),
        subs: HashMap::from([((0, 0), 0)]),
    }));
    native.run(COMMAND, load.len() as u32);
    assert_eq!(native.reg(Space::Sh, 1), 88);

    let mut blocked = FixtureHost::new(&load, &[1, 55]);
    blocked.blocked_read = DATA..DATA + 8;
    reader(batch, blocked).run(COMMAND, load.len() as u32);
    let mut unmapped = FixtureHost::new(&load, &[1, 55]);
    unmapped.map_end = DATA;
    reader(batch, unmapped).run(COMMAND, load.len() as u32);
    FAIL_RESERVATION.set(true);
    run(batch, &load, &[1, 55]);
    run(batch, &load, &[u32::MAX, 55]);
}

fn private_fixtures(batch: &Arc<Mutex<WitnessBatch>>) {
    for operation in [
        pop::FLIP, pop::WAIT_SAFE_FOR_RENDERING, pop::WORKLOADS_ACTIVE, pop::WORKLOAD_COMPLETE,
        pop::LOD_STATS, pop::CONTEXT_STATE, pop::ACB_RESET, pop::PUSH_MARKER, pop::SET_MARKER,
        pop::POP_MARKER, pop::BRANCH, pop::DRAW_INDEX_MULTI_INSTANCED, u32::MAX,
    ] {
        let count = pm4_min::private_args_min(operation).unwrap_or(4) as usize;
        run(batch, &private(operation, &[0; 13][..count]), &[]);
    }
    run(batch, &private(pop::WAIT_SAFE_FOR_RENDERING, &[0]), &[]);
    run(batch, &private(pop::LOD_STATS, &[0; 3]), &[]);
    run(batch, &private(pop::LOD_STATS, &[DATA as u32, 0, 4, 0]), &[]);
    run(batch, &private(pop::LOD_STATS, &[0; 5]), &[]);
    for function in 0..=7 {
        for word in [2, 3, 4] {
            let commands = branch_fixture(function << 8, DATA, DATA + 8, 1);
            run(batch, &commands, &[word, 0, FILLER]);
        }
    }
    for mode in 0..=3 {
        for target in [0, DATA + 8] {
            for size in [0, 1] {
                let commands = branch_fixture(mode, DATA, target, size);
                run(batch, &commands, &[3, 0, FILLER]);
            }
        }
    }
    run(batch, &branch_fixture(1 << 31, DATA, 0, 0), &[3, 0]);
    run(batch, &branch_fixture(0, LIMIT, 0, 0), &[]);
    let branch = branch_fixture(0, DATA, 0, 0);
    let mut blocked = FixtureHost::new(&branch, &[3, 0]);
    blocked.blocked_read = DATA..DATA + 8;
    reader(batch, blocked).run(COMMAND, branch.len() as u32);

    run(batch, &private(pop::DRAW_INDEX_MULTI_INSTANCED, &[0; 6]), &[]);
    run(batch, &private(pop::DRAW_INDEX_MULTI_INSTANCED, &[0; 7]), &[]);
}

fn payload_boundary_fixtures(batch: &Arc<Mutex<WitnessBatch>>) {
    let mut reader = reader(batch, FixtureHost::new(&[], &[]));
    let at = reader.reader_at(COMMAND);
    let seals = fixtrreadb::PayloadSeals::new(reader.hook.as_deref_mut(), at);
    let words = [11u32, 23];
    let view = Words::new(words.as_ptr().cast(), words.len());
    for (index, value) in [(0, 11), (1, 23), (2, 37), (u64::MAX, 37)] {
        assert_eq!(
            Reader::<CollectWithWhatIf>::sealed_view_word(index, &view, || 37, |_| {}, Some(&seals)),
            value,
        );
    }
    seals.finish(reader.hook.as_deref_mut());
}

fn strict_control(batch: &Arc<Mutex<WitnessBatch>>) {
    let load = packet(op::LOAD_SH_REG_INDEX, &[DATA as u32, 0, 1]);
    let mut on = reader(batch, FixtureHost::new(&load, &[1, 55]));
    on.run(COMMAND, load.len() as u32);
    let before = batch.lock().unwrap().events().count();
    let mut off = Reader::<StrictCensus>::with_diagnostics("reader-seal-off", 0, true, on.host.clone(), Default::default());
    off.hook = Some(Box::new(Capture(batch.clone())));
    off.run(COMMAND, load.len() as u32);
    assert_eq!(off.state(), on.state());
    assert_eq!(off.stops, on.stops);
    assert_eq!(off.counts.packets, on.counts.packets);
    assert_eq!(batch.lock().unwrap().events().count(), before);
}

pub(crate) fn sealed_reader_fixtures() -> WitnessBatch {
    let batch = Arc::new(Mutex::new(WitnessBatch::default()));
    walk_fixtures(&batch);
    load_fixtures(&batch);
    private_fixtures(&batch);
    payload_boundary_fixtures(&batch);
    strict_control(&batch);
    Arc::try_unwrap(batch).ok().unwrap().into_inner().unwrap()
}

const CLASSES: &[(&str, &str)] = &[("reader_command", "native")];
const TRACE: &str = "saved queue reader starts without a trace writer";
const HEADER: &str = "mapped buffer, aligned cursor before the exclusive end";
const PACKET: &str = "mapped buffer, counted packet extent fits";
const HOOK: &str = "saved reader-only dispositions go through the installed replay hook";
const CENSUS: &str = "all-reasons replay policy is selected at replay setup";
const WHAT_IF: &str = "WhatIf is selected at replay setup";

fn reader_starts_without_trace(classes: &[(&str, &str)], premises: &str) -> bool {
    let host = Arc::new(FixtureHost::new(&[], &[]));
    let reader = Reader::<CollectWithWhatIf>::with_diagnostics("reader-trace-domain", 0, true, host, Default::default());
    classes == CLASSES && premises == TRACE && reader.trace.is_none()
}

fn recorded_subrange(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != CLASSES || !matches!(premises, HEADER | PACKET) {
        return false;
    }
    // The mapped interval lies within the address space. Both the header
    // and a fitting counted packet remain subintervals of it. Check both
    // endpoints, including a buffer ending at the exclusive address limit.
    let host = FixtureHost::new(&[], &[]);
    for end in [COMMAND + 8, LIMIT] {
        let base = COMMAND;
        assert!(host.mapped(base, end - base));
        for cursor in [base, end - 8, end - 4] {
            let dwords = (end - cursor) / 4;
            assert!(host.valid(cursor, 4));
            assert_eq!(packet_extent(Some(dwords), end - cursor), PacketExtent::Fits);
            assert!(host.valid(cursor, 4 * dwords));
        }
    }
    true
}

fn hook_owns_batch(classes: &[(&str, &str)], premises: &str) -> bool {
    if classes != CLASSES || premises != HOOK {
        return false;
    }
    let mut bare = Reader::<CollectWithWhatIf>::with_diagnostics(
        "without-replay-hook", 0, true, Arc::new(FixtureHost::new(&[], &[])), Default::default(),
    );
    bare.replay_reader_skip(COMMAND, op::DRAW_INDEX_AUTO, None);
    let batch = Arc::new(Mutex::new(WitnessBatch::default()));
    let mut hooked = reader(&batch, FixtureHost::new(&[], &[]));
    hooked.replay_reader_skip(COMMAND, op::DRAW_INDEX_AUTO, None);
    let batch = batch.lock().unwrap();
    batch.events().any(|(event, _, _)| event.branch() == "translation.reader.skip_hook.pass")
}

fn replay_policy(classes: &[(&str, &str)], premises: &str) -> bool {
    classes == CLASSES && match premises {
        CENSUS => CollectWithWhatIf::ENABLED && !StrictCensus::ENABLED,
        WHAT_IF => <CollectWithWhatIf as ReplayDiagnostics>::WhatIf::ENABLED
            && !<StrictCensus as ReplayDiagnostics>::WhatIf::ENABLED,
        _ => false,
    }
}

pub(crate) fn domain_proofs() -> Vec<DomainProof<'static>> {
    vec![
        DomainProof {
            row: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.802309428f19.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
            direction: Direction::FailsForAll,
            predicate: "translation.reader.walk_tracing",
            branch: "translation.reader.walk_tracing.fail",
            source: "Saved command prefetch extent and reader Host CPU view",
            premises: TRACE,
            classes: CLASSES,
            exclusion: "queue_thread never installs a trace writer. The walk only creates and carries trace records when tracing starts active",
            test: "fixtrreadb_sealed_reader",
            executable: reader_starts_without_trace,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.cd9272d958b6.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
            direction: Direction::FailsForAll,
            predicate: "translation.reader.walk_trace_copy",
            branch: "translation.reader.walk_trace_copy.fail",
            source: "Saved command prefetch extent and reader Host CPU view",
            premises: TRACE,
            classes: CLASSES,
            exclusion: "queue_thread never installs a trace writer. The walk only creates and carries trace records when tracing starts active",
            test: "fixtrreadb_sealed_reader",
            executable: reader_starts_without_trace,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.b66a07b5fa21.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" },
            direction: Direction::PassesForAll,
            predicate: "translation.reader.walk_header_valid",
            branch: "translation.reader.walk_header_valid.pass",
            source: "AMD PAL PM4_PFP_TYPE_3_HEADER and saved address space",
            premises: HEADER,
            classes: CLASSES,
            exclusion: "every buffer entered through a checked mapping; the cursor and end are dword-aligned and cur < end implies cur + 4 <= end",
            test: "fixtrreadb_sealed_reader",
            executable: recorded_subrange,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.8281ea86ed55.3", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
            direction: Direction::PassesForAll,
            predicate: "translation.reader.walk_header_valid",
            branch: "translation.reader.walk_header_valid.pass",
            source: "Saved command range; allwhy6-plan.md unreadable suffix",
            premises: HEADER,
            classes: CLASSES,
            exclusion: "every buffer entered through a checked mapping; the cursor and end are dword-aligned and cur < end implies cur + 4 <= end",
            test: "fixtrreadb_sealed_reader",
            executable: recorded_subrange,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.9ca433cf86bc.1", part: "0", prerequisite: "reader or stage operands available, or the named proof/value domain" },
            direction: Direction::PassesForAll,
            predicate: "translation.reader.walk_packet_valid",
            branch: "translation.reader.walk_packet_valid.pass",
            source: "AMD PAL PM4_PFP_TYPE_3_HEADER count; saved address space",
            premises: PACKET,
            classes: CLASSES,
            exclusion: "the enclosing buffer is mapped, cursor is inside it, and the earlier native extent check established cur + 4*dwords <= end",
            test: "fixtrreadb_sealed_reader",
            executable: recorded_subrange,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.8281ea86ed55.7", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
            direction: Direction::PassesForAll,
            predicate: "translation.reader.walk_packet_valid",
            branch: "translation.reader.walk_packet_valid.pass",
            source: "Saved command range; allwhy6-plan.md unreadable suffix",
            premises: PACKET,
            classes: CLASSES,
            exclusion: "the enclosing buffer is mapped, cursor is inside it, and the earlier native extent check established cur + 4*dwords <= end",
            test: "fixtrreadb_sealed_reader",
            executable: recorded_subrange,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.bbdea3be1e30.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
            direction: Direction::FailsForAll,
            predicate: "translation.reader.walk_chain_trace_out",
            branch: "translation.reader.walk_chain_trace_out.fail",
            source: "Saved command prefetch extent and reader Host CPU view",
            premises: TRACE,
            classes: CLASSES,
            exclusion: "queue_thread never installs a trace writer. The walk only creates and carries trace records when tracing starts active",
            test: "fixtrreadb_sealed_reader",
            executable: reader_starts_without_trace,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.4add3531b08a.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
            direction: Direction::FailsForAll,
            predicate: "translation.reader.walk_chain_trace_in",
            branch: "translation.reader.walk_chain_trace_in.fail",
            source: "Saved command prefetch extent and reader Host CPU view",
            premises: TRACE,
            classes: CLASSES,
            exclusion: "queue_thread never installs a trace writer. The walk only creates and carries trace records when tracing starts active",
            test: "fixtrreadb_sealed_reader",
            executable: reader_starts_without_trace,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.bbdea3be1e30.2", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
            direction: Direction::FailsForAll,
            predicate: "translation.reader.walk_trace_out",
            branch: "translation.reader.walk_trace_out.fail",
            source: "Saved command prefetch extent and reader Host CPU view",
            premises: TRACE,
            classes: CLASSES,
            exclusion: "queue_thread never installs a trace writer. The walk only creates and carries trace records when tracing starts active",
            test: "fixtrreadb_sealed_reader",
            executable: reader_starts_without_trace,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::replay_reader_skip", check: "site.1c894d250d5a.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
            direction: Direction::PassesForAll,
            predicate: "translation.reader.skip_hook",
            branch: "translation.reader.skip_hook.pass",
            source: "Replay diagnostics policy and identified packet",
            premises: HOOK,
            classes: CLASSES,
            exclusion: "the replay scheduler installs the reporting hook before running any command, and only that hook supplies this seal batch",
            test: "fixtrreadb_sealed_reader",
            executable: hook_owns_batch,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.0f4aaf934536.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
            direction: Direction::PassesForAll,
            predicate: "translation.reader.walk_type0_policy",
            branch: "translation.reader.walk_type0_policy.pass",
            source: "Replay diagnostics policy and identified packet",
            premises: CENSUS,
            classes: CLASSES,
            exclusion: "CollectWithWhatIf fixes ReplayDiagnostics::ENABLED to true before any packet is walked",
            test: "fixtrreadb_sealed_reader",
            executable: replay_policy,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.0f4aaf934536.2", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
            direction: Direction::PassesForAll,
            predicate: "translation.reader.walk_overrun_policy",
            branch: "translation.reader.walk_overrun_policy.pass",
            source: "Replay diagnostics policy and identified packet",
            premises: CENSUS,
            classes: CLASSES,
            exclusion: "CollectWithWhatIf fixes ReplayDiagnostics::ENABLED to true before any packet is walked",
            test: "fixtrreadb_sealed_reader",
            executable: replay_policy,
            earlier_stop: None,
            stop_inputs: &[],
        },
        DomainProof {
            row: RowKey { family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::walk", check: "site.3254e6d4602d.1", part: "0", prerequisite: "reached reader or stage decision under the named prerequisites" },
            direction: Direction::PassesForAll,
            predicate: "translation.reader.walk_tail_policy",
            branch: "translation.reader.walk_tail_policy.pass",
            source: "Replay diagnostics policy and identified packet",
            premises: WHAT_IF,
            classes: CLASSES,
            exclusion: "CollectWithWhatIf fixes WhatIfPolicy::ENABLED to true before any packet is walked",
            test: "fixtrreadb_sealed_reader",
            executable: replay_policy,
            earlier_stop: None,
            stop_inputs: &[],
        },
    ]
}

pub(crate) fn live_only_proofs() -> [LiveOnlyProof<'static>; 1] {
    [LiveOnlyProof {
        row: RowKey {
            family: "wiftrans", owner: "crates/runtime/src/gpu/native_frame/reader.rs::load_pairs",
            check: "site.b0dc05cb93d6.1", part: "0",
            prerequisite: "reached reader or stage decision under the named prerequisites",
        },
        boundary: SiteOwner { file: "crates/runtime/src/gpu/native_frame/reader.rs", function: "Reader<D>::load_pairs" },
        reason: "the probe samples game heap allocations after the title loader installs in-process hooks",
        reference: "loader::load, heapprobe::install_hooks and the no-game replay entry in main",
    }]
}

#[test]
fn fixtrreadb_sealed_reader() {
    let catalogue = seal_audit::catalogues::Catalogue::in_tree(seal_audit::catalogues::runtime_path(), "wiftrans").unwrap();
    let owns = |row: RowKey<'_>| ["walk", "private", "load_pairs", "load_packet", "replay_reader_skip"]
        .into_iter().any(|function| row.owner.strip_prefix("crates/runtime/src/gpu/native_frame/reader.rs::") == Some(function));
    let entries: Vec<_> = catalogue.entries().unwrap().into_iter().filter(|entry| owns(entry.row)).collect();
    let mut live_only: Vec<_> = super::wiftrans4b1::live_only_reader_proofs().into_iter().collect();
    live_only.extend(live_only_proofs());
    let audit = seal_audit::verify(
        catalogue.catalogue_rows().unwrap().into_iter().filter(|row| owns(row.key)),
        &entries,
        [&sealed_reader_fixtures()],
        AuditMode::UNIT,
        &Proofs { domains: &domain_proofs(), live_only: &live_only, ..Proofs::default() },
    ).unwrap();
    println!("{}", audit.report());
    assert_eq!(audit.gap_rows(), 0, "{}", audit.report());
}
