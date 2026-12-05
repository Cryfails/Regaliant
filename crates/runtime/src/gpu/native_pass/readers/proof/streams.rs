//! G6 and G7. Check the live root and original index against the Init path.

use std::cell::Cell;
use std::sync::atomic::{
    AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};

use super::{
    Count, HookArgs, Probe, Read, Report, Row, TapResult, fingerprint, order, probe, stamp_only,
};

const INIT_AT: u64 = 0x9f812d;
const PUBLISH_AT: u64 = 0xa233b8;
const RETIRE_AT: u64 = 0xac33e0;
const REPLACE_AT: u64 = 0xac3405;
const ROOT_AT: u64 = 0x9819d0;
const INDEX_AT: u64 = 0xad8e68;
const COMPACTED_BYTES: u64 = 0x7000000;
const GEO_SET: u64 = 0x238;
const GEO_TABLE: u64 = 0x290;
const INDEX_SLOTS: usize = 1 << 16;

pub(super) const INIT: Probe = probe(
    INIT_AT,
    7,
    0x08f9a59e05bdf524,
    &[
        fingerprint(0x9f80a0, 0x93, 0xea1cd9a7e19782ec),
        fingerprint(0xabc100, 14, 0xceebf84328a14ad5),
        fingerprint(0xabc14f, 29, 0x478260b1cd039098),
        fingerprint(0xabc4b0, 26, 0x6fd728edb909aba4),
        fingerprint(0xa23303, 9, 0xbd7f1cb0526916dd),
    ],
    init,
);
pub(super) const ROOT_PUBLISHED: Probe = probe(
    PUBLISH_AT,
    7,
    0x23c8a8429422cf45,
    &[
        fingerprint(0xa23338, 19, 0x319d9c90541d1d1c),
        fingerprint(0xa233ae, 17, 0xebde0c92c881cf35),
    ],
    published,
);
const RETIRE_PATH: &[super::Fingerprint] = &[fingerprint(0xac33e0, 0x2e, 0x00b36e3fac005f25)];
pub(super) const RETIRE: Probe = probe(RETIRE_AT, 6, 0x82d75b35aabe3a5d, RETIRE_PATH, retire);
pub(super) const REPLACE: Probe = probe(REPLACE_AT, 5, 0xbdc657c2c957e056, RETIRE_PATH, replace);
pub(super) const ROOT_SETTER: Probe = probe(
    ROOT_AT,
    6,
    0x82d75a35aabe38aa,
    &[
        fingerprint(0xad8bc0, 0x278, 0x849424f828990224),
        fingerprint(0xad8e33, 5, 0xa195dda1326491e5),
        fingerprint(0x9819d0, 0x72, 0x6d6a48d3417f84c3),
    ],
    bind_root,
);
pub(super) const INDEX_BIND: Probe = probe(
    INDEX_AT,
    7,
    0x28466b3657b87616,
    &[fingerprint(0xad8e61, 19, 0xe7d6e733898b482b)],
    bind_index,
);

struct Entry {
    key: AtomicU64,
    ticket: AtomicU64,
}

impl Entry {
    const NEW: Self = Self {
        key: AtomicU64::new(0),
        ticket: AtomicU64::new(0),
    };
}

// Writers publish immutable rows from their own shards. A lookup reads one
// atomic ticket into the journal. It never locks the producer or the row.
struct Index([Entry; INDEX_SLOTS]);

impl Index {
    const NEW: Self = Self([const { Entry::NEW }; INDEX_SLOTS]);

    fn get(&self, key: u64, create: bool) -> Option<&Entry> {
        if key == 0 {
            return None;
        }
        let mut at = (key.wrapping_mul(0x9e3779b97f4a7c15) >> 48) as usize;
        for _ in 0..8 {
            let entry = &self.0[at];
            let prior = entry.key.load(Relaxed);
            if prior == key {
                return Some(entry);
            }
            if prior == 0 {
                if !create {
                    break;
                }
                match entry.key.compare_exchange(0, key, Relaxed, Relaxed) {
                    Ok(_) => return Some(entry),
                    Err(found) if found == key => return Some(entry),
                    Err(_) => {}
                }
            }
            at = (at + 1) & (INDEX_SLOTS - 1);
        }
        None
    }

    fn ticket(&self, key: u64, epoch: u64) -> u64 {
        self.get(key, false).map_or(0, |entry| {
            let ticket = entry.ticket.load(Acquire);
            if ticket >> 32 == epoch { ticket } else { 0 }
        })
    }

    fn publish(&self, read: &Read, key: u64, kind: u64, words: [u64; 8]) -> TapResult {
        let Some(entry) = self.get(key, true) else {
            read.writer.dropped.set(read.writer.dropped.get() + 1);
            return Err(());
        };
        let ticket = read.writer.emit(kind, words).ok_or(())?;
        // Both rows survive if two producers publish an address. Live reads
        // also check the game pointer and reject a changing ticket.
        entry.ticket.store(ticket, Release);
        stamp_only()
    }
}

static ROOTS: Index = Index::NEW;
static GEOMETRY: Index = Index::NEW;

pub(super) fn index_bytes() -> usize { size_of_val(&ROOTS) + size_of_val(&GEOMETRY) }

#[derive(Clone, Copy)]
struct Init {
    epoch: u64,
    frame: u64,
    state: u64,
    mesh: u64,
    geometry: u64,
    table: u64,
    geometric_table: u64,
    buffered: u64,
    lifetime: u64,
}

#[derive(Clone, Copy)]
struct Run {
    epoch: u64,
    producer: u64,
    stack: u64,
    state: u64,
    original: u64,
    ordinary: bool,
}

thread_local! {
    static PENDING: Cell<Option<Init>> = const { Cell::new(None) };
    static INDEX_RUN: Cell<Option<Run>> = const { Cell::new(None) };
}

/// G6r-1 for rows (`streams::note_row_init`): the return chain `[rsp]`, `[rbp+8]`, `[[rbp]+8]` read from the
/// game's stack with checked reads, then the row counters. An unreadable word is a chain that matches nothing.
/// Gated like the row path: with the switch off or the readers unarmed it reads nothing.
fn note_row_init(
    epoch: u64, producer: impl FnOnce() -> Option<u64>, image: u64, read: &mut dyn FnMut(u64, &mut [u8]) -> Option<()>,
    rsp: u64, rbp: u64, item: u64, rax: u64,
) {
    use super::super::streams;
    if !streams::row_armed(epoch) {
        return;
    }
    let word = |read: &mut dyn FnMut(u64, &mut [u8]) -> Option<()>, at: Option<u64>| {
        let mut raw = [0; 8];
        read(at?, &mut raw)?;
        Some(u64::from_le_bytes(raw))
    };
    let rva = |value: Option<u64>| value.and_then(|value| value.checked_sub(image)).unwrap_or(u64::MAX);
    let leaf = rva(word(read, Some(rsp)));
    let frame = rva(word(read, rbp.checked_add(8)));
    let wrapper = word(read, Some(rbp));
    let outer = rva(word(read, wrapper.and_then(|wrapper| wrapper.checked_add(8))));
    streams::note_row_init(epoch, producer().unwrap_or(0), streams::InitChain { leaf, frame, outer }, read, item, rax);
}

fn init(args: &HookArgs<'_>, read: &Read) -> TapResult {
    // The row chain (G6r-1), counted apart from the walk's own use of this site below.
    if let Some(rsp) = args.entry_rsp() {
        note_row_init(
            args.epoch,
            super::super::super::span::producer,
            crate::jobidle::image_base(),
            &mut |address: u64, bytes: &mut [u8]| read.copy(address, bytes, false),
            rsp,
            args.gpr(5),
            args.gpr(7),
            args.gpr(0),
        );
    }
    if read.return_rva(args.entry_rsp().ok_or(())?, 0).ok_or(())? != 0xabc16c {
        return Ok(None);
    }
    let inner = args.gpr(5);
    if read.return_rva(inner, 8).ok_or(())? != 0xabc4c4 {
        return Ok(None);
    }
    let wrapper = read.q(inner, 0).ok_or(())?;
    if read.return_rva(wrapper, 8).ok_or(())? != 0xa2330c {
        return Ok(None);
    }
    let part = args.gpr(7);
    let mesh = read.q(part, 0x20).ok_or(())?;
    let geometry = read.q(mesh, 0x70).ok_or(())?;
    let set = geometry.checked_add(GEO_SET).ok_or(())?;
    let lifetime = GEOMETRY.ticket(set, args.epoch);
    let buffered = read.q(part, 0x38).ok_or(())?;
    let geometric_table = read.q(geometry, GEO_TABLE).ok_or(())?;
    if !geometry_ready(read, set, lifetime, geometric_table) {
        return Err(());
    }
    let record = Init {
        epoch: args.epoch,
        frame: read.q(wrapper, 0).ok_or(())?,
        state: args.gpr(6),
        mesh,
        geometry,
        table: args.gpr(0),
        geometric_table,
        buffered,
        lifetime,
    };
    PENDING.set(Some(record));
    Ok(Some((
        0,
        [
            part,
            record.table,
            buffered,
            geometric_table,
            mesh,
            geometry,
            record.state,
            record.frame,
        ],
    )))
}

fn geometry_ready(read: &Read, set: u64, ticket: u64, table: u64) -> bool {
    if ticket != GEOMETRY.ticket(set, read.writer.epoch) {
        return false;
    }
    if ticket == 0 {
        return true;
    }
    read.writer
        .storage
        .observed(ticket, read.writer.epoch)
        .is_some_and(|row| {
            row.site == REPLACE_AT
                && row.words[0] == set
                && row.words[2] == table
                && row.words[1] != table
        })
}

const ORDINARY: u64 = 0;
const ALTERNATE: u64 = 1;
const BUFFERED: u64 = 2;

fn published(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let root = args.gpr(0);
    let Some(init) = PENDING.take().filter(|init| {
        init.epoch == args.epoch
            && init.frame == args.gpr(5)
            && args.gpr(6).checked_add(0xd90) == Some(init.state)
    }) else {
        return Err(());
    };
    let table = args.gpr(2);
    if table != init.table || read.q(root, 0).ok_or(())? != table {
        return Err(());
    }
    let alternate = read.bytes::<1>(args.gpr(12), 0x5c).ok_or(())?[0] & 2 != 0;
    let kind = u64::from(alternate) * ALTERNATE | u64::from(init.buffered != 0) * BUFFERED;
    ROOTS.publish(
        read,
        root,
        kind,
        [
            root,
            init.mesh,
            init.geometry,
            init.table,
            init.geometric_table,
            init.lifetime,
            read.mapping,
            init.state,
        ],
    )
}

fn retire(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let set = args.gpr(7);
    let old = read.q(set, 0x58).ok_or(())?;
    GEOMETRY.publish(
        read,
        set,
        0,
        [
            set,
            old,
            args.gpr(6),
            read.return_rva(args.entry_rsp().ok_or(())?, 0).ok_or(())?,
            0,
            0,
            0,
            0,
        ],
    )
}

fn replace(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let set = args.gpr(14);
    let old = read.q(set, 0x58).ok_or(())?;
    GEOMETRY.publish(
        read,
        set,
        0,
        [
            set,
            old,
            args.gpr(3),
            read.return_rva(args.gpr(5), 8).ok_or(())?,
            0,
            0,
            0,
            0,
        ],
    )
}

const NULL: u64 = 1;
const NO_INIT: u64 = 2;
const STALE: u64 = 3;
const INELIGIBLE: u64 = 4;
const VALID: u64 = 0;

fn descriptor_base(words: &[u8]) -> u64 {
    let lo = u32::from_le_bytes(words[..4].try_into().unwrap());
    let hi = u16::from_le_bytes(words[4..6].try_into().unwrap());
    u64::from(lo) | (u64::from(hi) << 32)
}

fn descriptor_checks(table: &[u8; 176], index: [u8; 16], ordinary: bool) -> (bool, bool) {
    (
        table[16..32] != table[144..160],
        ordinary && table[..16] != index,
    )
}

fn bind_root(args: &HookArgs<'_>, read: &Read) -> TapResult {
    if read.return_rva(args.entry_rsp().ok_or(())?, 0).ok_or(())? != 0xad8e38 {
        return Ok(None);
    }
    let Some(walk) = order::scope(args.epoch).filter(|walk| {
        walk.section == args.gpr(13) && walk.stack.checked_sub(8) == Some(args.gpr(5))
    }) else {
        return Ok(None);
    };
    INDEX_RUN.set(None);
    let root = args.gpr(6);
    let state = args.gpr(15).checked_add(args.gpr(3)).ok_or(())?;
    let table = read.q(root, 0).ok_or(())?;
    let ticket = ROOTS.ticket(root, args.epoch);
    let mut words = [
        root,
        table,
        state,
        ticket,
        walk.generation,
        walk.section,
        0,
        0,
    ];
    if table == 0 {
        return Ok(Some((NULL, words)));
    }
    let Some(init) = read
        .writer
        .storage
        .observed(ticket, args.epoch)
        .filter(|r| r.site == PUBLISH_AT && r.words[0] == root)
    else {
        return Ok(Some((NO_INIT, words)));
    };
    let [
        _,
        mesh,
        geometry,
        init_table,
        geometric_table,
        lifetime,
        mapping,
        ..,
    ] = init.words;
    let set = geometry.checked_add(GEO_SET).ok_or(())?;
    if table != init_table
        || mapping != read.mapping
        || read.q(mesh, 0x70).ok_or(())? != geometry
        || read.q(geometry, GEO_TABLE).ok_or(())? != geometric_table
        || !geometry_ready(read, set, lifetime, geometric_table)
    {
        return Ok(Some((STALE, words)));
    }
    // Buffered parts are a distinct population. The plain part proof does
    // not admit their table even if the pointer happens to match today.
    if init.kind & BUFFERED != 0 || table != geometric_table {
        return Ok(Some((INELIGIBLE, words)));
    }
    let descriptors = read.bytes::<176>(table, 0).ok_or(())?;
    let index = read.bytes::<16>(state, 8).ok_or(())?;
    if ROOTS.ticket(root, args.epoch) != ticket
        || !geometry_ready(read, set, lifetime, geometric_table)
        || read.q(root, 0).ok_or(())? != table
        || read.q(mesh, 0x70).ok_or(())? != geometry
        || read.q(geometry, GEO_TABLE).ok_or(())? != geometric_table
    {
        return Ok(Some((STALE, words)));
    }
    let ordinary = init.kind == ORDINARY;
    let (alias, index_differs) = descriptor_checks(&descriptors, index, ordinary);
    let base = descriptor_base(&descriptors);
    words[6] = u64::from(alias) | (u64::from(index_differs) << 1) | (u64::from(ordinary) << 2);
    words[7] = base;
    INDEX_RUN.set(Some(Run {
        epoch: args.epoch,
        producer: walk.producer,
        stack: walk.stack,
        state,
        original: base,
        ordinary,
    }));
    Ok(Some((VALID, words)))
}

fn compacted(base: u64, begin: u64) -> Option<bool> {
    let end = begin.checked_add(COMPACTED_BYTES)?;
    (begin != 0).then_some((begin..end).contains(&base))
}

fn bind_index(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let Some(walk) =
        order::scope(args.epoch).filter(|walk| walk.stack.checked_sub(8) == Some(args.gpr(5)))
    else {
        return Ok(None);
    };
    let state = args.gpr(3);
    let base = args.gpr(13);
    let count = read.d(state, 0x10).ok_or(())?;
    let begin = read.q(read.renderer().ok_or(())?, 0xde8).ok_or(())?;
    let intersects = compacted(base, begin).ok_or(())?;
    let run = INDEX_RUN.get().filter(|run| {
        run.epoch == args.epoch
            && run.producer == walk.producer
            && run.stack == walk.stack
            && run.state == state
    });
    let ordinary = run.is_some_and(|run| run.ordinary);
    let flags =
        u64::from(intersects) | (u64::from(ordinary) << 1) | (u64::from(run.is_none()) << 2);
    Ok(Some((
        flags,
        [
            base,
            u64::from(count),
            begin,
            state,
            run.map_or(0, |run| run.original),
            walk.section,
            walk.generation,
            walk.producer,
        ],
    )))
}

pub(super) fn summarize(report: &mut Report<'_>, rows: &[Row]) {
    let mut counts: [Count; 13] = std::array::from_fn(|_| Count::default());
    let mut retired = 0;
    for &row in rows {
        if !report.scored(row) {
            continue;
        }
        match row.site {
            INIT_AT => {
                counts[0].observe(row.words[2] != 0, row);
                counts[1].observe(row.words[1] != row.words[3], row);
            }
            PUBLISH_AT => {
                if row.kind & ALTERNATE == 0 {
                    counts[2].observe(
                        row.kind & BUFFERED != 0 || row.words[3] != row.words[4],
                        row,
                    );
                }
            }
            RETIRE_AT => {
                retired += u64::from(row.words[1] != 0);
            }
            ROOT_AT => {
                counts[3].observe(row.kind == NULL, row);
                counts[4].observe(row.kind == NO_INIT, row);
                if matches!(row.kind, STALE | VALID | INELIGIBLE) {
                    counts[5].observe(row.kind == STALE, row);
                }
                counts[6].observe(row.kind == INELIGIBLE, row);
                if row.kind == VALID {
                    counts[7].observe(row.words[6] & 1 != 0, row);
                    if row.words[6] & 4 != 0 {
                        counts[8].observe(row.words[6] & 2 != 0, row);
                    }
                }
            }
            INDEX_AT => {
                counts[9].observe(row.kind & 1 != 0, row);
                counts[10].observe(row.kind & 4 != 0, row);
                if row.kind & 2 != 0 {
                    counts[11].observe(row.words[0] != row.words[4], row);
                }
                counts[12].observe(row.kind & 2 != 0, row);
            }
            _ => {}
        }
    }
    let checks = [
        ("G6", "init_buffered_part", "static_init_items"),
        ("G6", "init_table_differs", "static_init_items"),
        (
            "G6",
            "ordinary_init_plain_rule_differs",
            "ordinary_published_items",
        ),
        ("G6", "root_table_null", "static_root_changes"),
        ("G6", "root_init_unseen", "static_root_changes"),
        ("G6", "stale_geometry_table", "joined_root_changes"),
        ("G6", "root_plain_rule_unproved", "static_root_changes"),
        ("G6", "position_alias_differs", "live_table_changes"),
        (
            "G6",
            "ordinary_index_descriptor_differs",
            "ordinary_live_table_changes",
        ),
        ("G7", "bind_in_compacted_range", "static_index_binds"),
        ("G7", "bind_root_unseen", "static_index_binds"),
        ("G7", "ordinary_bound_base_differs", "ordinary_index_binds"),
        ("G7", "ordinary_binds", "static_index_binds"),
    ];
    for (i, ((rule, check, population), count)) in checks.into_iter().zip(counts).enumerate() {
        report.require(match i {
            0 | 1 => &[INIT_AT],
            2 => &[INIT_AT, PUBLISH_AT],
            3 => &[order::WALK_AT, ROOT_AT],
            9 => &[order::WALK_AT, INDEX_AT],
            10.. => &[
                order::WALK_AT,
                INIT_AT,
                PUBLISH_AT,
                RETIRE_AT,
                REPLACE_AT,
                ROOT_AT,
                INDEX_AT,
            ],
            _ => &[
                order::WALK_AT,
                INIT_AT,
                PUBLISH_AT,
                RETIRE_AT,
                REPLACE_AT,
                ROOT_AT,
            ],
        });
        if i == 12 {
            report.count(rule, check, count.numerator, count.population, population);
        } else {
            count.print(report, rule, check, population);
        }
    }
    report.require(&[RETIRE_AT]);
    report.count(
        "G6",
        "table_retirements",
        retired,
        report.flips as u64,
        "accepted_flip_window",
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compares_full_alias_and_ordinary_index_and_checks_half_open_cull_range() {
        let mut table = [0; 176];
        table[159] = 1;
        table[5] = 0x80;
        assert_eq!(descriptor_checks(&table, [0; 16], true), (true, true));
        assert_eq!(descriptor_checks(&table, [0; 16], false), (true, false));
        table[159] = 0;
        assert_eq!(
            descriptor_checks(&table, table[..16].try_into().unwrap(), true),
            (false, false)
        );
        assert_eq!(descriptor_base(&table), 0x8000_0000_0000);
        assert_eq!(compacted(0x1001, 0x1000), Some(true));
        assert_eq!(compacted(0x1000 + COMPACTED_BYTES, 0x1000), Some(false));
        assert_eq!(compacted(1, 0), None);
    }

    #[test]
    fn the_row_init_hook_admits_only_the_row_chain_and_does_nothing_off() {
        use std::collections::HashMap;
        const IMAGE: u64 = 0x1_4000_0000;
        const RSP: u64 = 0x7000_0000;
        const RBP: u64 = 0x7000_1000;
        const WRAPPER: u64 = 0x7000_2000;
        const ITEM: u64 = 0x80_0000;
        const GEO: u64 = 0x81_0000;
        const SET: u64 = 0x82_0000;
        const RAX: u64 = 0x30_0000;
        const EPOCH: u64 = 9;
        let stack = |leaf: u64, frame: u64, outer: u64| {
            let mut words: HashMap<u64, u64> = HashMap::new();
            words.insert(RSP, IMAGE + leaf);
            words.insert(RBP + 8, IMAGE + frame);
            words.insert(RBP, WRAPPER);
            words.insert(WRAPPER + 8, IMAGE + outer);
            words.insert(ITEM + 0x38, 0);
            words.insert(ITEM + 0x20, GEO);
            words.insert(GEO + 0x70, SET);
            words.insert(SET + 0x290, RAX);
            words
        };
        let reads = Cell::new(0u32);
        let run = |words: &HashMap<u64, u64>| {
            super::note_row_init(
                EPOCH, || Some(0x55), IMAGE,
                &mut |address: u64, bytes: &mut [u8]| {
                    reads.set(reads.get() + 1);
                    let word = words.get(&address)?.to_le_bytes();
                    (bytes.len() <= 8).then(|| bytes.copy_from_slice(&word[..bytes.len()]))
                },
                RSP, RBP, ITEM, RAX,
            );
        };
        let line = || {
            let mut out = String::new();
            super::super::super::streams::render(&mut out, "T", EPOCH);
            out.lines().find(|line| line.starts_with("NPASS STREAM_ROWS ")).unwrap().to_string()
        };
        let _serial = super::super::super::streams::serial();
        // Off: nothing is read and nothing counts.
        super::super::super::streams::set_switch(false);
        super::super::super::streams::arm(EPOCH);
        run(&stack(0xabc16c, 0xabc4c4, 0xab5952));
        assert_eq!(reads.get(), 0);
        // Armed, the row chain: admitted rises.
        super::super::super::streams::set_switch(true);
        super::super::super::streams::arm(EPOCH);
        assert!(line().ends_with("g6r1_state=undecided"), "{}", line());
        run(&stack(0xabc16c, 0xabc4c4, 0xab5952));
        assert!(line().contains(" g6r1_admitted=1 g6r1_unadmitted=0 "), "{}", line());
        assert!(reads.get() > 0);
        // Admitted, but no root word compared yet: undecided, never clean.
        assert!(line().contains(" g6r1_root0_compared=0 "), "{}", line());
        assert!(line().ends_with("g6r1_state=undecided"), "{}", line());
        // The walk's chain (outer return 0xa2330c) and a stray caller are not the row chain.
        run(&stack(0xabc16c, 0xabc4c4, 0xa2330c));
        run(&stack(0xa23303, 0xabc4c4, 0xab5952));
        run(&stack(0xabc16c, 0xabc4c4, 0xab5952).into_iter().filter(|(at, _)| *at != WRAPPER + 8).collect());
        assert!(line().contains(" g6r1_admitted=1 g6r1_unadmitted=3 "), "{}", line());
        // Unarmed (another epoch): nothing more is read or counted.
        super::super::super::streams::arm(EPOCH + 1);
        let before = reads.get();
        run(&stack(0xabc16c, 0xabc4c4, 0xab5952));
        assert_eq!(reads.get(), before);
        super::super::super::streams::set_switch(false);
        super::super::super::streams::arm(11);
    }
}
