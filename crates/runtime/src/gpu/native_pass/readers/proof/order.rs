//! G1-G3. Title receipts are separate from accepted queue positions.

use std::{cell::Cell, collections::BTreeMap, fmt::Write};

use super::{
    Count, HookArgs, Probe, Read, Report, Row, TapResult, existing, fingerprint, measure, probe,
    site_index,
};

const FORK_AT: u64 = 0xa04ed0;
const BEGIN_AT: u64 = 0xa14730;
const END_AT: u64 = 0xa151a0;
pub(super) const WALK_AT: u64 = 0xad8bc0;
const WALK_END: u64 = 0xad8fb7;
pub(super) const DRAW_AT: u64 = 0xad8f08;

pub(super) const FORK: Probe = probe(
    FORK_AT,
    6,
    0x82d75a35aabe38aa,
    &[fingerprint(FORK_AT, 0x2b, 0x24b1c565d5ee1694)],
    fork,
);
pub(super) const RENDER_BEGIN: Probe = probe(
    BEGIN_AT,
    6,
    0x82d75a35aabe38aa,
    &[fingerprint(BEGIN_AT, 0x14, 0x6d60faac55801156)],
    render_edge,
);
pub(super) const RENDER_END: Probe = probe(
    END_AT,
    7,
    0xb0fb51e143715c44,
    &[fingerprint(0xa1517a, 0x37, 0x261f85cc0f201914)],
    render_edge,
);

const CONSTANT_RETURN: u64 = 0xa047e3;
const RESOURCE_RETURN: u64 = 0xa00d70;
const ACB_SNAPSHOT: u64 = 0xaac8e2;
const DCB_SNAPSHOT: u64 = 0xaad2c2;

pub(super) const COPY_DCB: Probe = probe(
    0x9131c0,
    5,
    0x0c3a1f7669bc43c3,
    &[
        fingerprint(0xa00eb0, 31, 0x7bfc910e8a655fb7),
        fingerprint(0xa00a70, 0x2b, 0xfee4a2f1587c3f03),
        fingerprint(0xa047de, 5, 0xee5b4d65081b2720),
        fingerprint(0xa00d6b, 5, 0xfe23821fbd2779fb),
        fingerprint(0xa12ef9, 10, 0xf50fcf2164719e8b),
        fingerprint(0xa13e9e, 10, 0xb17adae1e72923d3),
        fingerprint(0xa0eede, 11, 0xbcc9105d378a1906),
        fingerprint(0xa14cc5, 5, 0x1f99dcbdebea9809),
        fingerprint(0xa14ecf, 5, 0x0cdb657f3cdf610d),
    ],
    copy_dcb,
);
pub(super) const COPY_ACB: Probe = probe(
    0x914e10,
    6,
    0x82d75a35aabe38aa,
    &[fingerprint(0xaac8b8, 0x2a, 0x18c6a95970d3b08c)],
    copy_snapshot,
);
pub(super) const COPY_BODY: Probe = probe(
    0x912e60,
    6,
    0x82d75a35aabe38aa,
    &[fingerprint(0xaad298, 0x2a, 0xdca23f8c7d6b8b0a)],
    copy_snapshot,
);
pub(super) const SIGNAL_ACB: Probe = probe(
    0x9151d0,
    6,
    0x82d75b35aabe3a5d,
    &[fingerprint(0xaac918, 16, 0x2c8e6e93798a7bb7)],
    signal,
);
pub(super) const SIGNAL_DCB: Probe = probe(
    0x912890,
    6,
    0x82d75a35aabe38aa,
    &[fingerprint(0xaad2f8, 16, 0xf84e949d90c98024)],
    signal,
);
pub(super) const WAIT_ONE: Probe = probe(
    0xa0e45a,
    9,
    0x7276e755227c210e,
    &[fingerprint(0xa0e440, 0x28, 0x3616075fec4f8cc4)],
    wait,
);
pub(super) const WAIT_TWO: Probe = probe(
    0xa2b6cd,
    9,
    0x6ab486551e587cad,
    &[fingerprint(0xa2b6ac, 0x2f, 0x59788a626d318354)],
    wait,
);

pub(super) const WALK_ENTRY: Probe = existing(WALK_AT, 6, 0x82d75a35aabe38aa);
// The legacy exit diversion only runs for admitted legacy walks. Use the
// final stack check, which every return path hits, to close every proof walk.
pub(super) const WALK_EXIT: Probe = probe(
    WALK_END,
    7,
    0xaf067157f8831f3f,
    &[fingerprint(0xad8fb0, 23, 0x19c00a1b938fa6bf)],
    walk_exit,
);
pub(super) const WALK_DRAW: Probe = probe(
    DRAW_AT,
    6,
    0x2a45e2a4ea5f9a3e,
    &[fingerprint(0xad8ef4, 34, 0x157140ed946df613)],
    walk_issue,
);

fn fork(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let ctx = args.gpr(6);
    let slot = args.gpr(2);
    let flags = args.gpr(1) as u32;
    let encoder = read.q(ctx, 0).ok_or(())?;
    let owner = read.q(ctx, 0x10).ok_or(())?;
    let manager = read.q(ctx, 0x68).ok_or(())?;
    let slot_base = read.q(owner, 0xa8).ok_or(())?;
    let index = slot
        .checked_sub(slot_base)
        .filter(|offset| offset % 8 == 0)
        .ok_or(())?
        / 8;
    let settings = read.bytes::<3>(manager, 0xc9e).ok_or(())?;
    let [tail] = read.bytes::<1>(manager, 0xce6).ok_or(())?;
    let settings = u64::from(u32::from_le_bytes([
        settings[0],
        settings[1],
        settings[2],
        tail,
    ]));
    Ok(Some((
        0,
        [
            ctx,
            encoder,
            slot,
            index,
            u64::from(flags),
            settings,
            read.generation().ok_or(())?,
            read.q(encoder, 0).ok_or(())?,
        ],
    )))
}

fn render_edge(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let begin = args.site == BEGIN_AT;
    let frame = if begin {
        args.entry_rsp()
            .and_then(|sp| sp.checked_sub(8))
            .ok_or(())?
    } else {
        args.gpr(5)
    };
    let ctx = if begin { args.gpr(7) } else { args.gpr(3) };
    Ok(Some((
        0,
        [frame, ctx, read.generation().ok_or(())?, 0, 0, 0, 0, 0],
    )))
}

fn copy_words(args: &HookArgs<'_>, read: &Read, route: u64, acb: bool) -> TapResult {
    let encoder = args.gpr(7);
    // The DCB wrapper calls the copy body with the encoder, whose first
    // word names the command object. The ACB identity is left to lane 1.
    let (cb, position) = if acb {
        (encoder, read.cursor(encoder).ok_or(())?)
    } else {
        let cb = read.q(encoder, 0).ok_or(())?;
        (cb, read.cursor(cb).ok_or(())?)
    };
    Ok(Some((
        route,
        [
            encoder,
            args.gpr(1),
            args.gpr(6),
            u64::from(args.gpr(8) as u32) * 4,
            cb,
            position,
            read.generation().ok_or(())?,
            super::super::super::order::generation(args.epoch, cb).map_or(0, |v| v.0),
        ],
    )))
}

fn copy_dcb(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let caller = read.return_rva(args.entry_rsp().ok_or(())?, 0).ok_or(())?;
    if caller != CONSTANT_RETURN && caller != RESOURCE_RETURN {
        return Ok(None);
    }
    // +a00eb0 and +a00a70 both establish RBP before the call.
    let outer = read.return_rva(args.gpr(5), 8).ok_or(())?;
    copy_words(args, read, (caller << 32) | outer, false)
}

fn copy_snapshot(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let caller = read.return_rva(args.entry_rsp().ok_or(())?, 0).ok_or(())?;
    if caller != ACB_SNAPSHOT && caller != DCB_SNAPSHOT {
        return Ok(None);
    }
    copy_words(args, read, caller, caller == ACB_SNAPSHOT)
}

fn signal(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let return_to = read.return_rva(args.entry_rsp().ok_or(())?, 0).ok_or(())?;
    if !matches!(return_to, 0xaac928 | 0xaad308) {
        return Ok(None);
    }
    Ok(Some((
        return_to,
        [
            args.gpr(7),
            args.gpr(2),
            args.gpr(6),
            read.generation().ok_or(())?,
            args.gpr(5),
            0,
            0,
            0,
        ],
    )))
}

fn wait(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let cb = args.gpr(7);
    Ok(Some((
        0,
        [
            cb,
            args.gpr(9),
            read.cursor(cb).ok_or(())?,
            read.generation().ok_or(())?,
            args.gpr(5),
            super::super::super::order::generation(args.epoch, cb).map_or(0, |v| v.0),
            0,
            0,
        ],
    )))
}

#[derive(Clone, Copy)]
pub(super) struct Walk {
    pub(super) epoch: u64,
    pub(super) producer: u64,
    pub(super) stack: u64,
    pub(super) section: u64,
    pub(super) ctx: u64,
    pub(super) cb: u64,
    pub(super) encoder: u64,
    pub(super) constants: u64,
    pub(super) generation: u64,
}

thread_local! {
    static WALKS: Cell<[Option<Walk>; 8]> = const { Cell::new([None; 8]) };
}

fn producer() -> Option<u64> {
    let (fiber, generation) = crate::hle::libs::fiber::native_pass_lifetime();
    if fiber {
        (generation != 0).then_some((generation << 1) | 1)
    } else {
        Some(super::CURSOR.get().thread << 1)
    }
}

pub(super) fn scope(epoch: u64) -> Option<Walk> {
    let producer = producer()?;
    WALKS
        .get()
        .into_iter()
        .flatten()
        .filter(|walk| walk.epoch == epoch && walk.producer == producer)
        .min_by_key(|walk| walk.stack)
        .filter(|walk| walk.cb != 0)
}

pub(in crate::gpu::native_pass) fn walk_entry(
    epoch: u64,
    stack: u64,
    section: u64,
    draw: u64,
    ctx: u64,
) {
    measure(const { site_index(WALK_AT) }, epoch, |read| {
        let producer = producer().ok_or(())?;
        let mut walks = WALKS.get();
        // Remove expired or unwound records from this producer before push.
        for prior in &mut walks {
            if prior
                .is_some_and(|p| p.epoch != epoch || (p.producer == producer && p.stack <= stack))
            {
                *prior = None;
            }
        }
        let slot = walks.iter_mut().find(|slot| slot.is_none()).ok_or(())?;
        let mut walk = Walk {
            epoch,
            producer,
            stack,
            section,
            ctx,
            cb: 0,
            encoder: 0,
            constants: 0,
            generation: 0,
        };
        // Install the nested boundary before checking eligibility. An
        // unobserved child must never borrow the enclosing walk's proof.
        *slot = Some(walk);
        WALKS.set(walks);
        let Some(kind) = read.d(draw, 0x20) else {
            return Err(());
        };
        if kind != 0 {
            return Ok(None);
        }
        walk.encoder = read.q(ctx, 0).ok_or(())?;
        walk.cb = read.q(walk.encoder, 0).ok_or(())?;
        walk.constants = read.q(ctx, 0x100).ok_or(())?;
        walk.generation = read.generation().ok_or(())?;
        let position = read.cursor(walk.cb).ok_or(())?;
        WALKS.set(walks.map(|item| {
            if item.is_some_and(|p| p.producer == producer && p.stack == stack) {
                Some(walk)
            } else {
                item
            }
        }));
        Ok(Some((
            0,
            [
                ctx,
                walk.encoder,
                walk.constants,
                walk.cb,
                position,
                walk.generation,
                section,
                super::super::super::order::generation(epoch, walk.cb).map_or(0, |v| v.0),
            ],
        )))
    });
}

fn walk_exit(args: &HookArgs<'_>, _: &Read) -> TapResult {
    let epoch = args.epoch;
    let stack = args.gpr(5).checked_add(8).ok_or(())?;
    let producer = producer().ok_or(())?;
    let mut walks = WALKS.get();
    let slot = walks
        .iter_mut()
        .find(|slot| {
            slot.is_some_and(|w| w.epoch == epoch && w.producer == producer && w.stack == stack)
        })
        .ok_or(())?;
    let walk = slot.take().unwrap();
    WALKS.set(walks);
    if walk.cb == 0 {
        return Ok(None);
    }
    Ok(Some((
        0,
        [walk.ctx, walk.cb, walk.section, producer, stack, 0, 0, 0],
    )))
}

fn walk_issue(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let cb = args.gpr(13);
    let bit = args.gpr(12);
    let Some(walk) = scope(args.epoch)
        .filter(|walk| walk.cb == cb && walk.stack.checked_sub(8) == Some(args.gpr(5)))
    else {
        return Ok(None);
    };
    // This is the game object's pre-issue cursor. The accepted sequence
    // and position still have to be proved by lane 1.
    let offset = read.cursor(cb).ok_or(())?;
    Ok(Some((
        0,
        [
            cb,
            offset,
            walk.ctx,
            walk.constants,
            walk.generation,
            walk.section,
            bit,
            super::super::super::order::generation(args.epoch, cb).map_or(0, |v| v.0),
        ],
    )))
}

/// Lane 1 supplies this only for accepted entries with a proved object
/// lifetime, producer and position. An address or an attempted submit cannot
/// build this evidence. Ordinary and final DCB routes share a queue domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(in crate::gpu::native_pass) enum Queue {
    Dcb,
    Acb,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) struct Accepted {
    pub(in crate::gpu::native_pass) queue: Queue,
    pub(in crate::gpu::native_pass) port_queue: u64,
    pub(in crate::gpu::native_pass) n: u64,
    pub(in crate::gpu::native_pass) s: u64,
    pub(in crate::gpu::native_pass) object: u64,
    pub(in crate::gpu::native_pass) generation: u64,
    pub(in crate::gpu::native_pass) producer: u64,
    pub(in crate::gpu::native_pass) invocation: u64,
    pub(in crate::gpu::native_pass) view: u64,
    pub(in crate::gpu::native_pass) port_submission: u64,
    pub(in crate::gpu::native_pass) port_entry: u64,
    pub(in crate::gpu::native_pass) port_position: u64,
}

impl Accepted {
    pub(super) fn same_object(self, other: Self) -> bool {
        (
            self.queue,
            self.port_queue,
            self.n,
            self.object,
            self.generation,
        ) == (
            other.queue,
            other.port_queue,
            other.n,
            other.object,
            other.generation,
        )
    }

    pub(super) fn earlier(self, other: Self) -> Option<bool> {
        if self.queue != other.queue
            || self.port_queue != other.port_queue
            || (self.n == other.n && !self.same_object(other))
        {
            return None;
        }
        let game = (self.n, self.s).cmp(&(other.n, other.s));
        let port = (self.port_submission, self.port_entry, self.port_position).cmp(&(
            other.port_submission,
            other.port_entry,
            other.port_position,
        ));
        (game == port).then_some(game.is_lt())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::gpu::native_pass) enum CopyRoute {
    Constants(u64),
    ResourceFirst,
    ResourceSecond,
    Material,
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct AcceptedCopy {
    pub(in crate::gpu::native_pass) key: Accepted,
    pub(in crate::gpu::native_pass) route: CopyRoute,
    pub(in crate::gpu::native_pass) source: u64,
    pub(in crate::gpu::native_pass) bytes: u64,
    pub(in crate::gpu::native_pass) frame: u32,
    pub(in crate::gpu::native_pass) job: u64,
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct AcceptedDraw {
    pub(in crate::gpu::native_pass) key: Accepted,
    pub(in crate::gpu::native_pass) constants_route: u64,
    pub(in crate::gpu::native_pass) job: u64,
    pub(in crate::gpu::native_pass) material_acb: Option<bool>,
    pub(in crate::gpu::native_pass) row: Row,
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct AcceptedWalk {
    pub(in crate::gpu::native_pass) key: Accepted,
    pub(in crate::gpu::native_pass) constants_source: u64,
    pub(in crate::gpu::native_pass) constants_route: u64,
    pub(in crate::gpu::native_pass) job: u64,
    pub(in crate::gpu::native_pass) row: Row,
}

pub(in crate::gpu::native_pass) struct Handoff {
    pub(in crate::gpu::native_pass) key: Accepted,
    pub(in crate::gpu::native_pass) row: Row,
}

#[derive(Clone, Copy)]
pub(in crate::gpu::native_pass) struct SignalWait {
    pub(in crate::gpu::native_pass) signal: Accepted,
    pub(in crate::gpu::native_pass) wait: Accepted,
    pub(in crate::gpu::native_pass) signal_address: u64,
    pub(in crate::gpu::native_pass) wait_address: u64,
    // Lane 1 proves the signal/wait edge and that it orders this copy.
    pub(in crate::gpu::native_pass) ordered_copy: Accepted,
}

pub(in crate::gpu::native_pass) struct Receipts<'a> {
    // Only complete applicable censuses may be provided for a result.
    pub(in crate::gpu::native_pass) copies: &'a [AcceptedCopy],
    pub(in crate::gpu::native_pass) draws: &'a [AcceptedDraw],
    pub(in crate::gpu::native_pass) walks: &'a [AcceptedWalk],
    pub(in crate::gpu::native_pass) handoffs: &'a [Handoff],
    pub(in crate::gpu::native_pass) writes: &'a [Accepted],
    pub(in crate::gpu::native_pass) material_edges: &'a [SignalWait],
}

#[derive(Default)]
struct DrawChecks {
    intervening: Option<u64>,
    resources: Option<bool>,
    material: Option<bool>,
}

fn same_view(a: Accepted, b: Accepted) -> bool {
    view_key(a) == view_key(b)
}

fn view_key(key: Accepted) -> (u64, u64) {
    (key.invocation, key.view)
}

fn producer_key(key: Accepted) -> (Queue, u64, u64, u64, u64, u64) {
    (
        key.queue,
        key.port_queue,
        key.n,
        key.object,
        key.generation,
        key.producer,
    )
}

fn last_constants(walk: AcceptedWalk, copies: &[AcceptedCopy]) -> Option<&AcceptedCopy> {
    let mut last = None::<&AcceptedCopy>;
    for copy in copies
        .iter()
        .filter(|c| matches!(c.route, CopyRoute::Constants(_)) && same_view(c.key, walk.key))
    {
        if copy.key.earlier(walk.key)?
            && last.is_none_or(|last| (last.key.n, last.key.s) < (copy.key.n, copy.key.s))
        {
            last = Some(copy);
        }
    }
    last
}

fn own_constants_count(walk: AcceptedWalk, copies: &[AcceptedCopy]) -> Option<bool> {
    if !matches!(walk.constants_route, 0xa12f03 | 0xa13ea8) {
        return None;
    }
    let mut ahead = 0;
    for copy in copies.iter().filter(|copy| {
        copy.route == CopyRoute::Constants(walk.constants_route)
            && same_view(copy.key, walk.key)
            && copy.job == walk.job
    }) {
        ahead += usize::from(copy.key.earlier(walk.key)?);
    }
    Some(ahead != 1)
}

fn unique<T>(mut values: impl Iterator<Item = T>) -> Option<T> {
    values.next().filter(|_| values.next().is_none())
}

fn draw_checks(draw: AcceptedDraw, copies: &[AcceptedCopy], edges: &[SignalWait]) -> DrawChecks {
    let relevant = || copies.iter().filter(|copy| same_view(copy.key, draw.key));
    let mut result = DrawChecks::default();
    let mut ahead =
        relevant().filter_map(|copy| (copy.key.earlier(draw.key) == Some(true)).then_some(copy));
    let owns = |copy: &&AcceptedCopy| {
        copy.route == CopyRoute::Constants(draw.constants_route)
            && (draw.constants_route == 0xa0eee9 || copy.job == draw.job)
    };
    let dcb_order_known = relevant()
        .filter(|c| c.key.queue == Queue::Dcb)
        .all(|c| c.key.earlier(draw.key).is_some());
    if dcb_order_known {
        let first_own = ahead
            .clone()
            .filter(owns)
            .min_by_key(|c| (c.key.n, c.key.s));
        result.intervening = first_own.map(|first| {
            ahead
                .clone()
                .filter(|other| {
                    other.route != CopyRoute::Material && first.key.earlier(other.key) == Some(true)
                })
                .count() as u64
        });
    }
    let first = unique(relevant().filter(|c| c.route == CopyRoute::ResourceFirst));
    let second = unique(relevant().filter(|c| c.route == CopyRoute::ResourceSecond));
    result.resources = first.zip(second).and_then(|(first, second)| {
        let first_earlier = first.key.earlier(draw.key)?;
        let second_later = draw.key.earlier(second.key)?;
        Some(!(first_earlier && second_later && draw.key.n < second.key.n))
    });
    result.material = if draw.material_acb == Some(true) {
        Some(!edges.iter().any(|e| {
            e.signal_address != 0
                && e.signal_address == e.wait_address
                && e.signal.queue == Queue::Acb
                && e.wait.queue == Queue::Dcb
                && e.signal.invocation == draw.key.invocation
                && e.wait.invocation == draw.key.invocation
                && e.signal.view == draw.key.view
                && e.wait.view == draw.key.view
                && e.wait.earlier(draw.key) == Some(true)
                && relevant().any(|c| {
                    c.route == CopyRoute::Material
                        && c.key == e.ordered_copy
                        && c.key.earlier(e.signal) == Some(true)
                })
        }))
    } else if draw.material_acb == Some(false) && dcb_order_known {
        Some(!ahead.any(|c| c.route == CopyRoute::Material && c.key.same_object(draw.key)))
    } else {
        None
    };
    result
}

fn write_after_fork(fork: Accepted, write: Accepted) -> Option<bool> {
    if fork.producer != write.producer || !fork.same_object(write) {
        return None;
    }
    fork.earlier(write)
}

fn invocation_counts(report: &mut Report<'_>, rows: &[Row]) {
    let mut open = BTreeMap::<(u64, u64), (Row, bool)>::new();
    let mut per_thread = BTreeMap::<u64, u64>::new();
    let (mut overlap, mut unpaired) = (Count::default(), Count::default());
    let mut entries = 0;
    for &row in rows {
        let key = (row.thread, row.words[0]);
        match row.site {
            BEGIN_AT => {
                let intersects = !open.is_empty();
                if report.scored(row) {
                    entries += 1;
                    *per_thread.entry(row.thread).or_default() += 1;
                }
                if open.insert(key, (row, intersects)).is_some() && report.scored(row) {
                    unpaired.observe(true, row);
                }
            }
            END_AT => match open.remove(&key) {
                Some((start, intersects)) if report.scored(start) => {
                    unpaired.observe(false, start);
                    overlap.observe(intersects, start);
                }
                None if report.scored(row) => unpaired.observe(true, row),
                _ => {}
            },
            _ => {}
        }
    }
    for (start, _) in open.into_values() {
        if report.scored(start) {
            unpaired.observe(true, start);
        }
    }
    report.require(&[BEGIN_AT]);
    report.count(
        "G1",
        "render_entries",
        entries,
        report.flips as u64,
        "accepted_flip_window",
    );
    for (thread, count) in per_thread {
        let (label, flips) = (report.label, report.flips);
        let _ = writeln!(
            report.out,
            "NPASS PROOF_THREAD label={label} rule=G1 thread={thread} numerator={count} population={flips}"
        );
    }
    report.require(&[BEGIN_AT, END_AT]);
    overlap.print(
        report,
        "G1",
        "overlapping_render_invocations",
        "paired_entry_exit",
    );
    unpaired.print(report, "G1", "unpaired_render_edges", "paired_entry_exit");
}

pub(super) fn summarize(report: &mut Report<'_>, rows: &[Row], receipts: Option<Receipts<'_>>) {
    invocation_counts(report, rows);
    let scored = |site| {
        rows.iter()
            .filter(|r| r.site == site && report.scored(**r))
            .count() as u64
    };
    let (forks, walks, draws) = (scored(FORK_AT), scored(WALK_AT), scored(DRAW_AT));
    for (check, site, count) in [
        ("forks", FORK_AT, forks),
        ("walks", WALK_AT, walks),
        ("draws", DRAW_AT, draws),
    ] {
        report.require(&[site]);
        report.count("G1", check, count, report.flips as u64, "title_recording");
    }
    for (name, site, caller, route) in [
        ("spot_constants", 0x9131c0, CONSTANT_RETURN, 0xa12f03),
        ("cascade_constants", 0x9131c0, CONSTANT_RETURN, 0xa13ea8),
        ("main_constants", 0x9131c0, CONSTANT_RETURN, 0xa0eee9),
        ("resource_first", 0x9131c0, RESOURCE_RETURN, 0xa14cca),
        ("resource_second", 0x9131c0, RESOURCE_RETURN, 0xa14ed4),
        ("material_acb", 0x914e10, 0, ACB_SNAPSHOT),
        ("material_dcb", 0x912e60, 0, DCB_SNAPSHOT),
    ] {
        let count = rows
            .iter()
            .filter(|r| r.kind == ((caller << 32) | route) && r.site == site && report.scored(**r))
            .count() as u64;
        report.require(&[site]);
        report.count("G1-G3", name, count, report.flips as u64, "title_recording");
    }
    const CHECKS: &[(&str, &str)] = &[
        ("G1", "intervening_copies"),
        ("G1", "draws_with_intervening_copy"),
        ("G2", "resource_order_differs"),
        ("G3", "missing_material_order"),
    ];
    let Some(receipts) = receipts else {
        report.gap(
            "G1",
            "main_writes_after_fork",
            forks,
            "accepted_order_incomplete",
        );
        report.gap(
            "G1",
            "own_constants_copy_count_differs",
            walks,
            "accepted_order_incomplete",
        );
        report.gap(
            "G1",
            "constants_source_differs",
            walks,
            "accepted_order_incomplete",
        );
        for &(rule, check) in CHECKS {
            report.gap(rule, check, draws, "accepted_order_incomplete");
        }
        return;
    };
    let mut writes = Count::default();
    let mut writes_by_object = BTreeMap::<_, Vec<_>>::new();
    let mut copies_by_view = BTreeMap::<_, Vec<_>>::new();
    let mut edges_by_view = BTreeMap::<_, Vec<_>>::new();
    for &write in receipts.writes {
        writes_by_object
            .entry(producer_key(write))
            .or_default()
            .push(write);
    }
    for &copy in receipts.copies {
        copies_by_view
            .entry(view_key(copy.key))
            .or_default()
            .push(copy);
    }
    for &edge in receipts.material_edges {
        edges_by_view
            .entry(view_key(edge.wait))
            .or_default()
            .push(edge);
    }
    for fork in receipts.handoffs {
        for &write in writes_by_object
            .get(&producer_key(fork.key))
            .map_or(&[][..], Vec::as_slice)
        {
            if let Some(late) = write_after_fork(fork.key, write) {
                writes.observe(late, fork.row);
            }
        }
    }
    report.require(&[FORK_AT]);
    writes.print(report, "G1", "main_writes_after_fork", "accepted_order");
    let mut own = Count::default();
    let mut source = Count::default();
    let mut source_missing = Count::default();
    for &walk in receipts.walks {
        let copies = copies_by_view
            .get(&view_key(walk.key))
            .map_or(&[][..], Vec::as_slice);
        if let Some(bad) = own_constants_count(walk, copies) {
            own.observe(bad, walk.row);
        }
        let copy = last_constants(walk, copies);
        source_missing.observe(copy.is_none(), walk.row);
        if let Some(copy) = copy {
            source.observe(copy.source != walk.constants_source, walk.row);
        }
    }
    report.require(&[WALK_AT, 0x9131c0]);
    own.print(
        report,
        "G1",
        "own_constants_copy_count_differs",
        "accepted_order",
    );
    source.print(
        report,
        "G1",
        "constants_source_differs",
        "accepted_order_at_walk_entry",
    );
    source_missing.print(
        report,
        "G1",
        "constants_source_unjoined",
        "accepted_order_at_walk_entry",
    );
    let mut counts: [Count; 4] = std::array::from_fn(|_| Count::default());
    for &draw in receipts.draws {
        let view = view_key(draw.key);
        let copies = copies_by_view.get(&view).map_or(&[][..], Vec::as_slice);
        let edges = edges_by_view.get(&view).map_or(&[][..], Vec::as_slice);
        let result = draw_checks(draw, copies, edges);
        if let Some(n) = result.intervening {
            counts[0].observe_amount(n, draw.row);
            counts[1].observe(n != 0, draw.row);
        }
        if let Some(value) = result.resources {
            counts[2].observe(value, draw.row);
        }
        if let Some(value) = result.material {
            counts[3].observe(value, draw.row);
        }
    }
    for (i, (&(rule, check), count)) in CHECKS.iter().zip(counts).enumerate() {
        if i == 3 {
            report.require(&[
                DRAW_AT, 0x914e10, 0x912e60, 0x9151d0, 0x912890, 0xa0e45a, 0xa2b6cd,
            ]);
        } else {
            report.require(&[DRAW_AT, 0x9131c0]);
        }
        count.print(report, rule, check, "accepted_order");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn key(n: u64, s: u64) -> Accepted {
        Accepted {
            queue: Queue::Dcb,
            port_queue: 1,
            n,
            s,
            object: n + 100,
            generation: 1,
            producer: 7,
            invocation: 12,
            view: 1,
            port_submission: n,
            port_entry: 0,
            port_position: s,
        }
    }

    fn copy(n: u64, s: u64, route: CopyRoute) -> AcceptedCopy {
        AcceptedCopy {
            key: key(n, s),
            route,
            source: 5,
            bytes: 50,
            frame: 1,
            job: 8,
        }
    }

    #[test]
    fn identity_and_port_order_are_both_required() {
        assert_eq!(key(2, 1).earlier(key(2, 2)), Some(true));
        assert_eq!(
            key(2, 1).earlier(Accepted {
                generation: 2,
                ..key(2, 2)
            }),
            None
        );
        assert_eq!(
            key(2, 1).earlier(Accepted {
                port_submission: 1,
                ..key(2, 2)
            }),
            None
        );
        assert_eq!(
            key(2, 1).earlier(Accepted {
                queue: Queue::Acb,
                ..key(2, 2)
            }),
            None
        );
        assert_eq!(write_after_fork(key(2, 1), key(2, 2)), Some(true));
        assert_eq!(
            write_after_fork(
                key(2, 1),
                Accepted {
                    producer: 9,
                    ..key(2, 2)
                }
            ),
            None
        );
    }

    #[test]
    fn detects_extra_constants_wrong_source_and_resource_order() {
        let draw = AcceptedDraw {
            key: key(2, 4),
            constants_route: 0xa12f03,
            job: 8,
            material_acb: Some(false),
            row: Row {
                site: DRAW_AT,
                start: 0,
                end: 0,
                thread: 0,
                kind: 0,
                words: [0; 8],
            },
        };
        let copies = [
            copy(2, 0, CopyRoute::ResourceFirst),
            copy(2, 1, CopyRoute::Constants(0xa12f03)),
            copy(2, 2, CopyRoute::Constants(0xa12f03)),
            copy(2, 3, CopyRoute::Material),
            copy(2, 5, CopyRoute::ResourceSecond),
        ];
        let checks = draw_checks(draw, &copies, &[]);
        assert_eq!(checks.intervening, Some(1));
        let walk = AcceptedWalk {
            key: draw.key,
            constants_source: 9,
            constants_route: draw.constants_route,
            job: draw.job,
            row: draw.row,
        };
        assert_ne!(
            last_constants(walk, &copies).unwrap().source,
            walk.constants_source
        );
        assert_eq!(own_constants_count(walk, &copies), Some(true));
        assert_eq!(checks.resources, Some(true));
        assert_eq!(checks.material, Some(false));
        assert_eq!(
            draw_checks(
                AcceptedDraw {
                    material_acb: Some(true),
                    ..draw
                },
                &copies,
                &[]
            )
            .material,
            Some(true)
        );
    }

    #[test]
    fn material_acb_requires_a_linked_signal_and_matching_earlier_wait() {
        let draw = AcceptedDraw {
            key: key(2, 4),
            constants_route: 0xa12f03,
            job: 8,
            material_acb: Some(true),
            row: Row {
                site: DRAW_AT,
                start: 0,
                end: 0,
                thread: 0,
                kind: 0,
                words: [0; 8],
            },
        };
        let acb = |s| Accepted {
            queue: Queue::Acb,
            port_queue: 2,
            ..key(1, s)
        };
        let mut copy = copy(1, 0, CopyRoute::Material);
        copy.key = acb(0);
        let edge = SignalWait {
            signal: acb(1),
            wait: key(2, 3),
            signal_address: 0x5000,
            wait_address: 0x5000,
            ordered_copy: copy.key,
        };
        assert_eq!(draw_checks(draw, &[copy], &[edge]).material, Some(false));
        let wrong = SignalWait {
            wait_address: 0x6000,
            ..edge
        };
        assert_eq!(draw_checks(draw, &[copy], &[wrong]).material, Some(true));
        let late = SignalWait {
            wait: key(2, 5),
            ..edge
        };
        assert_eq!(draw_checks(draw, &[copy], &[late]).material, Some(true));
    }
}
