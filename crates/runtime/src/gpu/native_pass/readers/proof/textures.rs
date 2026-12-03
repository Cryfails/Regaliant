//! G5. Compare finished staging bytes with live texture objects as a diagnostic.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
};

use super::order;
use super::{Count, HookArgs, Probe, Read, Report, Row, TapResult, fingerprint, probe};

const MATERIAL_AT: u64 = 0xa84de0;
const ACB_AT: u64 = 0xaac8c4;
const DCB_AT: u64 = 0xaad2a4;
const FIRST_STREAM: u64 = 0x901580;
const SECOND_STREAM: u64 = 0x9015cc;
const MATERIAL_REGISTRY: u64 = 0x2f64238;
const CPU_POOL: u64 = 0x2f64668;
const UNREGISTERED: u16 = 0xffff;
const MAX_MATERIALS: usize = 1024;
const MAX_DESCRIPTORS: usize = 4096;
const NULL_OR_BAD: u64 = 2;
const SNAPSHOT_DONE: u64 = 3;
const SNAPSHOT_LOST: u64 = 4;

// Prior family binds contribute an index, never a pointer. At snapshot time
// the live title bitset and array supply the actual member or reject reuse.
static SEEN_INDEX: [AtomicU64; 1024] = [const { AtomicU64::new(0) }; 1024];

pub(super) fn index_bytes() -> usize { size_of_val(&SEEN_INDEX) }

pub(super) fn arm() {
    for word in &SEEN_INDEX {
        word.store(0, Relaxed);
    }
}

pub(super) const MATERIAL: Probe = probe(
    MATERIAL_AT,
    6,
    0x82d75a35aabe38aa,
    &[
        fingerprint(0xad8dc6, 0x22, 0xe2caa82e38e480db),
        fingerprint(MATERIAL_AT, 79, 0xc0ba30eccd8c0ff6),
    ],
    selected_material,
);
pub(super) const SNAPSHOT_ACB: Probe = probe(
    ACB_AT,
    10,
    0xff9ced427bb34dbc,
    &[
        fingerprint(0xaac8b8, 0x2a, 0x18c6a95970d3b08c),
        fingerprint(0xa87867, 19, 0x4a5d24f08cdd1bd5),
        fingerprint(0xa877c0, 0x26, 0x70c83234657ba612),
    ],
    finished_snapshot,
);
pub(super) const SNAPSHOT_DCB: Probe = probe(
    DCB_AT,
    10,
    0xff9ced427bb34dbc,
    &[
        fingerprint(0xaad298, 0x2a, 0xdca23f8c7d6b8b0a),
        fingerprint(0xa87867, 19, 0x4a5d24f08cdd1bd5),
        fingerprint(0xa877c0, 0x26, 0x70c83234657ba612),
    ],
    finished_snapshot,
);

const STREAM_PATH: &[super::Fingerprint] = &[
    fingerprint(0xac9080, 0x1e, 0x0e901e88abb23bde),
    fingerprint(0xac9280, 0xe, 0xceebf84328a14ad5),
    fingerprint(0xac5da0, 0xe, 0xceebf84328a14ad5),
    fingerprint(0xac6050, 0xe, 0xceebf84328a14ad5),
    fingerprint(0xac9508, 5, 0xaec217890aef0e33),
    fingerprint(0xac9658, 5, 0xd2c8bb891fba18df),
    fingerprint(0xac5dd3, 5, 0x157eccf69f8a4a58),
    fingerprint(0xac5f4d, 5, 0x6f31a2ef336ba75c),
    fingerprint(0xac60ac, 5, 0xec7356f245e1951e),
    fingerprint(0xac61ca, 5, 0xace21bc5cffd2f0d),
    fingerprint(0xac6207, 5, 0x754a2a20f98eb428),
    fingerprint(0xaabfc0, 5, 0x5e1eda998b1248c5),
    fingerprint(0xaac9a0, 5, 0xc5fb3171829da9df),
];

pub(super) const STREAM_A: Probe = probe(
    FIRST_STREAM,
    7,
    0x518deb72393d1f8f,
    STREAM_PATH,
    streaming_writer,
);
pub(super) const STREAM_B: Probe = probe(
    SECOND_STREAM,
    7,
    0xb2064c96f6193a97,
    STREAM_PATH,
    streaming_writer,
);
pub(super) const CREATION_0: Probe = probe(0x8fed56, 6, 0x9212d5c85ec54291, &[], creation_writer);
pub(super) const CREATION_1: Probe = probe(0x8febf7, 7, 0x1729aac4313e8673, &[], creation_writer);
pub(super) const CREATION_2: Probe = probe(0x9008b5, 7, 0xe217dd6c06352ca3, &[], creation_writer);
// The two vector stores use their immediate fallthrough. No upper YMM value
// is passed to Rust. The object remains RBX and the guest store ran normally.
pub(super) const CREATION_3: Probe = probe(
    0x8ff39e,
    7,
    0xd33005889fdfe1ad,
    &[fingerprint(0x8ff396, 15, 0x228739f915b2d13e)],
    creation_writer,
);
pub(super) const CREATION_4: Probe = probe(
    0x8ff5fe,
    7,
    0x16281462283cfd11,
    &[fingerprint(0x8ff5f6, 15, 0xfd4f87f2cfe65ed6)],
    creation_writer,
);
pub(super) const CREATION_5: Probe = probe(0x8ff670, 7, 0x1cc0a814474e6bcf, &[], creation_writer);
pub(super) const CREATION_6: Probe = probe(0x8ff818, 7, 0xafb00be8c04d8a53, &[], creation_writer);
pub(super) const CREATION_7: Probe = probe(0x8ff98b, 7, 0xe217dd6c06352ca3, &[], creation_writer);

fn selected_material(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let Some(walk) = order::scope(args.epoch) else {
        return Ok(None);
    };
    if args.gpr(6) != walk.ctx
        || read.return_rva(args.entry_rsp().ok_or(())?, 0).ok_or(())? != 0xad8de7
    {
        return Ok(None);
    }
    let m = args.gpr(7);
    let index = u16::from_le_bytes(read.bytes(m, 0x550).ok_or(())?);
    let count = u64::from(read.d(m, 0x514).ok_or(())?);
    let base = read.q(m, 0x4e0).ok_or(())?;
    if index != UNREGISTERED && count != 0 {
        let word = &SEEN_INDEX[usize::from(index / 64)];
        let mask = 1 << (index % 64);
        if word.load(Relaxed) & mask == 0 {
            word.fetch_or(mask, Relaxed);
        }
    }
    Ok(Some((
        0,
        [
            walk.generation,
            m,
            u64::from(index),
            base,
            count,
            walk.section,
            walk.ctx,
            walk.producer,
        ],
    )))
}

fn streaming_writer(args: &HookArgs<'_>, read: &Read) -> TapResult {
    // The setter is leaf code. The three frame links point through the
    // streaming helper, its parent and +ac9080 in the two snapshot routes.
    let direct = read.return_rva(args.entry_rsp().ok_or(())?, 0).ok_or(())?;
    let (mut frame, mut callers) = (args.gpr(5), [0; 3]);
    for caller in &mut callers {
        let data = read.bytes::<16>(frame, 0).ok_or(())?;
        frame = u64::from_le_bytes(data[..8].try_into().unwrap());
        *caller = u64::from_le_bytes(data[8..].try_into().unwrap())
            .checked_sub(crate::jobidle::image_base())
            .ok_or(())?;
    }
    let traced = matches!(direct, 0xac5dd8 | 0xac5f52 | 0xac60b1 | 0xac61cf | 0xac620c)
        && matches!(callers[0], 0xac950d | 0xac965d)
        && callers[1] == 0xac9096
        && matches!(callers[2], 0xaabfc5 | 0xaac9a5);
    let new = args.gpr(if args.site == FIRST_STREAM { 2 } else { 1 });
    Ok(Some((
        u64::from(!traced),
        [
            args.gpr(7),
            new,
            read.generation().ok_or(())?,
            direct,
            callers[0],
            callers[1],
            callers[2],
            0,
        ],
    )))
}

fn creation_writer(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let value = match args.site {
        0x8fed56 => args.gpr(1),
        0x8febf7 => args.gpr(2),
        0x8ff670 => args.gpr(9),
        0x8ff818 => args.gpr(6),
        0x8ff39e | 0x8ff5fe => 0,
        _ => args.gpr(0),
    };
    Ok(Some((
        0,
        [
            args.gpr(3),
            value,
            read.generation().ok_or(())?,
            args.site,
            0,
            0,
            0,
            0,
        ],
    )))
}

struct Snapshot {
    base: u64,
    pool: u64,
    bytes: u64,
    generation: u64,
}

#[derive(Clone, Copy)]
struct Material {
    base: u64,
    length: u64,
    size: u64,
    count: u64,
    objects: u64,
    index: u16,
}

impl Material {
    fn read(read: &Read, m: u64) -> Option<Self> {
        let prefix = read.bytes::<16>(m, 0x3f8)?;
        let length = u64::from_le_bytes(prefix[8..].try_into().unwrap())
            .checked_sub(u64::from_le_bytes(prefix[..8].try_into().unwrap()))?;
        let size_count = read.bytes::<8>(m, 0x510)?;
        let size = u64::from(u32::from_le_bytes(size_count[..4].try_into().unwrap()));
        let count = u64::from(u32::from_le_bytes(size_count[4..].try_into().unwrap()));
        let index = u16::from_le_bytes(read.bytes(m, 0x550)?);
        Some(Self {
            length,
            size,
            count,
            index,
            base: read.q(m, 0x4e0)?,
            objects: read.q(m, 0x4d8)?,
        })
    }

    fn span(self, snapshot: &Snapshot) -> Option<u64> {
        let offset = self.base.checked_sub(snapshot.pool)?;
        if offset.checked_add(self.size)? > snapshot.bytes
            || self.length.checked_add(self.count.checked_mul(32)?)? > self.size
        {
            return None;
        }
        snapshot.base.checked_add(offset)?.checked_add(self.length)
    }
}

fn compare_descriptor(
    read: &Read,
    snapshot: &Snapshot,
    material: Material,
    m: u64,
    slot: u64,
    start: u64,
) -> Option<()> {
    let texture = read.q(material.objects, slot.checked_mul(8)?)?;
    if texture == 0 {
        return None;
    }
    let mut staged = [0; 32];
    read.copy(start.checked_add(slot.checked_mul(32)?)?, &mut staged, true)?;
    let object = read.bytes::<32>(texture, 0xbc)?;
    read.writer.emit(
        u64::from(staged != object),
        [
            snapshot.generation,
            m,
            texture,
            slot,
            u64::from(material.index),
            material.base,
            material.count,
            snapshot.base,
        ],
    );
    Some(())
}

fn finished_snapshot(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let snapshot = Snapshot {
        base: args.gpr(3),
        pool: read.global(CPU_POOL).ok_or(())?,
        bytes: u64::from(read.d(args.gpr(14), 0).ok_or(())?),
        generation: read.generation().ok_or(())?,
    };
    if snapshot.base == 0 || snapshot.pool == 0 || !(1..=0x400000).contains(&snapshot.bytes) {
        return Err(());
    }
    let registry = read.global(MATERIAL_REGISTRY).ok_or(())?;
    let table = read.q(registry, 0x2008).ok_or(())?;
    let (mut materials, mut descriptors, mut errors) = (0, 0, 0);
    let mut capped = false;
    'registry: for (word, known) in SEEN_INDEX.iter().enumerate() {
        let mut bits = known.load(Relaxed);
        if bits == 0 {
            continue;
        }
        let live = read.q(registry, 8 + 8 * word as u64).ok_or(())?;
        bits &= live;
        while bits != 0 {
            let index = (word * 64 + bits.trailing_zeros() as usize) as u16;
            bits &= bits - 1;
            if index == UNREGISTERED {
                continue;
            }
            if materials == MAX_MATERIALS || descriptors >= MAX_DESCRIPTORS {
                capped = true;
                break 'registry;
            }
            materials += 1;
            let m = read.q(table, 8 * u64::from(index)).ok_or(())?;
            let Some(material) = Material::read(read, m).filter(|m| m.index == index) else {
                errors += 1;
                continue;
            };
            let Some(start) = material.span(&snapshot) else {
                errors += 1;
                continue;
            };
            let left = MAX_DESCRIPTORS - descriptors;
            if material.count > left as u64 {
                capped = true;
                break 'registry;
            }
            for slot in 0..material.count {
                descriptors += 1;
                if compare_descriptor(read, &snapshot, material, m, slot, start).is_none() {
                    errors += 1;
                    read.writer.emit(
                        NULL_OR_BAD,
                        [
                            snapshot.generation,
                            m,
                            0,
                            slot,
                            u64::from(index),
                            material.base,
                            material.count,
                            snapshot.base,
                        ],
                    );
                }
            }
        }
    }
    let stable = read.generation().ok_or(())? == snapshot.generation
        && read.q(registry, 0x2008).ok_or(())? == table;
    let kind = if capped || errors != 0 || !stable {
        SNAPSHOT_LOST
    } else {
        SNAPSHOT_DONE
    };
    Ok(Some((
        kind,
        [
            snapshot.generation,
            snapshot.base,
            snapshot.pool,
            snapshot.bytes,
            materials as u64,
            descriptors as u64,
            errors,
            u64::from(capped),
        ],
    )))
}

fn writer_after_snapshot(writer: Row, snapshot: Row, last: Row) -> Option<bool> {
    if writer.words[2] != snapshot.words[0] || writer.words[2] != last.words[4] {
        return None;
    }
    if writer.start >= snapshot.start && writer.end <= last.start {
        return Some(true);
    }
    if writer.end <= snapshot.start || writer.start > last.end {
        return Some(false);
    }
    None
}

fn is_creation(site: u64) -> bool {
    matches!(
        site,
        0x8fed56 | 0x8febf7 | 0x9008b5 | 0x8ff39e | 0x8ff5fe | 0x8ff670 | 0x8ff818 | 0x8ff98b
    )
}

pub(super) fn summarize(report: &mut Report<'_>, rows: &[Row]) {
    let mut snapshots = BTreeMap::<u64, Vec<Row>>::new();
    let mut materials = BTreeMap::<(u64, u64, u64), Row>::new();
    let mut last = BTreeMap::<u64, Row>::new();
    let mut used = BTreeMap::<(u64, u64, u64, u64), Row>::new();
    let mut first_writer = BTreeMap::<(u64, u64), Row>::new();
    let mut seen_tex = BTreeSet::<u64>::new();
    let (mut chain, mut late, mut timing_gap, mut compares, mut snap_loss, mut creation) = (
        Count::default(),
        Count::default(),
        Count::default(),
        Count::default(),
        Count::default(),
        Count::default(),
    );
    for &row in rows {
        match row.site {
            order::WALK_AT => {
                materials.remove(&(row.words[7], row.words[6], row.words[0]));
            }
            MATERIAL_AT => {
                materials.insert((row.words[7], row.words[5], row.words[6]), row);
            }
            order::DRAW_AT => {
                last.insert(row.words[4], row);
                if report.scored(row)
                    && let Some(m) = materials
                        .get(&(row.words[7], row.words[5], row.words[2]))
                        .filter(|m| m.words[0] == row.words[4])
                {
                    used.insert((m.words[0], m.words[1], m.words[2], m.words[3]), *m);
                }
            }
            ACB_AT | DCB_AT if row.kind >= SNAPSHOT_DONE => {
                snapshots.entry(row.words[0]).or_default().push(row);
                if report.scored(row) {
                    snap_loss.observe(row.kind == SNAPSHOT_LOST, row);
                }
            }
            FIRST_STREAM | SECOND_STREAM => {
                first_writer
                    .entry((row.words[2], row.words[0]))
                    .or_insert(row);
            }
            site if is_creation(site) => {
                first_writer
                    .entry((row.words[2], row.words[0]))
                    .or_insert(row);
            }
            _ => {}
        }
    }
    let mut matched = BTreeSet::<(u64, u64, u64, u64, u64)>::new();
    for &row in rows {
        if !report.scored(row) {
            continue;
        }
        match row.site {
            FIRST_STREAM | SECOND_STREAM => {
                chain.observe(row.kind != 0, row);
                let result = snapshots
                    .get(&row.words[2])
                    .filter(|v| v.len() == 1)
                    .zip(last.get(&row.words[2]))
                    .and_then(|(v, &last)| writer_after_snapshot(row, v[0], last));
                timing_gap.observe(result.is_none(), row);
                if let Some(is_late) = result {
                    late.observe(is_late, row);
                }
            }
            ACB_AT | DCB_AT if row.kind < SNAPSHOT_DONE => {
                let [
                    generation,
                    material,
                    texture,
                    slot,
                    index,
                    base,
                    count,
                    snapshot,
                ] = row.words;
                if texture != 0 {
                    seen_tex.insert(texture);
                }
                let valid = snapshots.get(&generation).is_some_and(|v| {
                    v.len() == 1 && v[0].kind == SNAPSHOT_DONE && v[0].words[1] == snapshot
                });
                if valid
                    && row.kind != NULL_OR_BAD
                    && used
                        .get(&(generation, material, index, base))
                        .is_some_and(|m| m.words[4] == count)
                    && matched.insert((generation, material, index, base, slot))
                {
                    compares.observe(row.kind != 0, row);
                }
            }
            _ => {}
        }
    }
    for &row in rows
        .iter()
        .filter(|r| is_creation(r.site) && report.scored(**r))
    {
        creation.observe(seen_tex.contains(&row.words[0]), row);
    }
    let registered = used
        .values()
        .filter(|row| row.words[2] != u64::from(UNREGISTERED))
        .map(|row| row.words[4])
        .sum::<u64>();
    let unregistered = used
        .values()
        .filter(|row| row.words[2] == u64::from(UNREGISTERED))
        .map(|row| row.words[4])
        .sum::<u64>();
    report.require(&[FIRST_STREAM, SECOND_STREAM]);
    chain.print(
        report,
        "G5",
        "stream_writer_outside_chain",
        "stream_setters",
    );
    report.require(&[
        FIRST_STREAM,
        SECOND_STREAM,
        ACB_AT,
        DCB_AT,
        order::WALK_AT,
        order::DRAW_AT,
    ]);
    late.print(
        report,
        "G5",
        "stream_writes_after_snapshot_before_last_draw",
        "same_frame_title_edges",
    );
    timing_gap.print(
        report,
        "G5",
        "stream_write_window_unreadable",
        "snapshot_draw_pair",
    );
    report.require(&[ACB_AT, DCB_AT]);
    snap_loss.print(
        report,
        "G5",
        "snapshot_scan_incomplete",
        "finished_snapshot",
    );
    report.require(&[ACB_AT, DCB_AT, MATERIAL_AT, order::WALK_AT, order::DRAW_AT]);
    compares.print(
        report,
        "G5",
        "registered_texture_mismatch",
        "finished_snapshot_writer_model",
    );
    report.count(
        "G5",
        "registered_snapshot_missing",
        registered.saturating_sub(compares.population),
        registered,
        "family_materials",
    );
    report.gap(
        "G5",
        "unregistered_texture_mismatch",
        unregistered,
        "no_unregistered_material_lifetime_at_snapshot",
    );
    report.require(&[
        ACB_AT, DCB_AT, 0x8fed56, 0x8febf7, 0x9008b5, 0x8ff39e, 0x8ff5fe, 0x8ff670, 0x8ff818,
        0x8ff98b,
    ]);
    creation.print(
        report,
        "G5",
        "creation_address_in_observed_registered_list",
        "address_candidate_only",
    );
    report.gap(
        "G5",
        "creation_post_load_write",
        creation.numerator,
        "texture_registration_lifetime_unproved",
    );
    if let Some(failure) = compares.first {
        let label = report.label;
        let (generation, object) = (failure.words[0], failure.words[2]);
        let (site, thread, reason) = first_writer
            .get(&(generation, object))
            .filter(|writer| writer.start <= failure.end)
            .map_or((0, 0, "writer_unseen"), |writer| {
                (
                    writer.site,
                    writer.thread,
                    "first_observed_same_frame_address",
                )
            });
        let _ = writeln!(
            report.out,
            "NPASS PROOF_WRITER label={label} rule=G5 object={object:#x} rva={site:#x} thread={thread} generation={generation} reason={reason}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_uses_the_snapshot_offset_and_bounds() {
        let snapshot = Snapshot {
            base: 0x1000,
            pool: 0x2000,
            bytes: 0x400,
            generation: 9,
        };
        let m = Material {
            base: 0x2100,
            length: 36,
            size: 100,
            count: 2,
            objects: 0,
            index: 1,
        };
        assert_eq!(m.span(&snapshot), Some(0x1124));
        assert_eq!(Material { size: 99, ..m }.span(&snapshot), None);
        assert_eq!(Material { base: 0x23f0, ..m }.span(&snapshot), None);
    }

    #[test]
    fn writer_window_does_not_borrow_another_frame() {
        let snap = Row {
            site: ACB_AT,
            start: 10,
            end: 14,
            thread: 1,
            kind: 0,
            words: [3, 0, 0, 0, 0, 0, 0, 0],
        };
        let draw = Row {
            site: order::DRAW_AT,
            start: 30,
            end: 31,
            words: [0, 0, 0, 0, 3, 0, 0, 0],
            ..snap
        };
        let write = Row {
            site: FIRST_STREAM,
            start: 20,
            end: 21,
            words: [0, 0, 3, 0, 0, 0, 0, 0],
            ..snap
        };
        assert_eq!(writer_after_snapshot(write, snap, draw), Some(true));
        assert_eq!(
            writer_after_snapshot(
                Row {
                    words: [0; 8],
                    ..write
                },
                snap,
                draw
            ),
            None
        );
        assert_eq!(
            writer_after_snapshot(
                Row {
                    start: 8,
                    end: 9,
                    ..write
                },
                snap,
                draw
            ),
            Some(false)
        );
        assert_eq!(
            writer_after_snapshot(
                Row {
                    start: 9,
                    end: 11,
                    ..write
                },
                snap,
                draw
            ),
            None
        );
    }
}
