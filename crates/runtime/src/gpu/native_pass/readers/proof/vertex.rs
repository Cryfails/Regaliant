//! G6. Analyze code copied from a successful live title create, after capture.

use std::{
    cell::Cell,
    collections::{BTreeMap, BTreeSet},
};

use super::{
    Count, HookArgs, Probe, Read, Report, Row, TapResult, fingerprint, order, probe, shader,
};

const BIND_AT: u64 = 0x914200;
const SELECTED_AT: u64 = 0xa84e2f;
const RETIRE_AT: u64 = 0xb8ef00;
const CODE_CAP: usize = 2048;
const CODE_CHUNK: usize = 40;
const CODE_INFO: u64 = 10;
const CODE_WORDS: u64 = 11;
const PRIMARY_HEADER: u64 = 0x38 + 2 * 0x70;
const SELECTOR: u64 = 0x38 + 0x1a8;

const BIND_PATH: &[super::Fingerprint] = &[
    fingerprint(0xad8dc6, 0x22, 0xe2caa82e38e480db),
    fingerprint(0xa84de0, 79, 0xc0ba30eccd8c0ff6),
    fingerprint(BIND_AT, 125, 0x5ff942dd5bdbbf91),
    fingerprint(0x1d0ed60, 75, 0x84a08392e67e0ae3),
    fingerprint(0x1d10b70, 49, 0xa1c6aee6195f7c5b),
];
pub(super) const BIND_ARGS: Probe = probe(BIND_AT, 6, 0x82d75a35aabe38aa, BIND_PATH, bind_args);
pub(super) const BIND_DONE: Probe = probe(SELECTED_AT, 7, 0xa6ee7925be0d5f69, BIND_PATH, bound);
pub(super) const RETIRE: Probe = probe(
    RETIRE_AT,
    5,
    0x0c3a1f7669bc43c3,
    &[fingerprint(RETIRE_AT, 57, 0x9a3a10c7131be44a)],
    retire,
);

// The consuming shader slot is the merged NGG primitive stage. The hardware
// puts its title user-data range after eight fixed SGPRs. Analyze the title's
// own range and code using that calling convention; no register state is read.
const NGG_USER_BASE: u16 = 8;

pub(super) fn capture_program(
    read: &Read,
    h: u64,
    a: u64,
    wrapper: u64,
    serial: u64,
    size: u32,
    extent: u32,
) {
    let inspect = || -> Option<()> {
        let special_size = u16::from_le_bytes(read.bytes(h, 0x58)?);
        let specials = read.q(h, 0x28)?;
        if special_size != 0x30
            || specials < h.checked_add(0x60)?
            || specials.checked_add(0x30)? > h.checked_add(u64::from(extent))?
            || size as usize > CODE_CAP
            || size % 4 != 0
        {
            return None;
        }
        let range = read.bytes::<4>(specials, 0x14)?;
        let start = u64::from(u16::from_le_bytes(range[..2].try_into().unwrap()));
        let end = u64::from(u16::from_le_bytes(range[2..].try_into().unwrap()));
        if start + 2 > end || end > 32 {
            return None;
        }
        let mut data = [0; CODE_CAP];
        let code = &mut data[..size as usize];
        read.copy(a, code, false)?;
        read.writer.emit(
            CODE_INFO,
            [h, serial, wrapper, start, end, u64::from(size), 0, a],
        )?;
        for (index, fragment) in code.chunks(CODE_CHUNK).enumerate() {
            let mut bytes = [0; CODE_CHUNK];
            bytes[..fragment.len()].copy_from_slice(fragment);
            let mut words = [h, serial, (index * CODE_CHUNK) as u64, 0, 0, 0, 0, 0];
            for (word, bytes) in words[3..].iter_mut().zip(bytes.chunks_exact(8)) {
                *word = u64::from_le_bytes(bytes.try_into().unwrap());
            }
            read.writer.emit(CODE_WORDS, words)?;
        }
        Some(())
    };
    if inspect().is_none() {
        read.writer
            .emit(CODE_INFO, [h, serial, wrapper, 0, 0, u64::from(size), 1, a]);
    }
}

#[derive(Clone, Copy)]
struct Bind {
    epoch: u64,
    frame: u64,
    header: u64,
    wrapper: u64,
    encoder: u64,
    cb: u64,
    prior: u64,
}

thread_local! {
    static BIND: Cell<Option<Bind>> = const { Cell::new(None) };
}

fn bind_args(args: &HookArgs<'_>, read: &Read) -> TapResult {
    if read.return_rva(args.entry_rsp().ok_or(())?, 0).ok_or(())? != SELECTED_AT {
        return Ok(None);
    }
    let frame = args.gpr(5);
    if read.return_rva(frame, 8).ok_or(())? != 0xad8de7 {
        return Ok(None);
    }
    let Some(walk) = order::scope(args.epoch) else {
        return Ok(None);
    };
    BIND.set(None);
    if read.q(frame, 0).ok_or(())?.checked_add(8) != Some(walk.stack) || args.gpr(7) != walk.encoder
    {
        return Err(());
    }
    let wrapper = args.gpr(6);
    let header = read.q(wrapper, 0).ok_or(())?;
    let prior = read.q(walk.cb, PRIMARY_HEADER).ok_or(())?;
    BIND.set(Some(Bind {
        epoch: args.epoch,
        frame,
        header,
        wrapper,
        encoder: walk.encoder,
        cb: walk.cb,
        prior,
    }));
    super::stamp_only()
}

fn bound(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let Some(walk) = order::scope(args.epoch).filter(|walk| args.gpr(15) == walk.ctx) else {
        return Ok(None);
    };
    let frame = args.gpr(5);
    if read.return_rva(frame, 8).ok_or(())? != 0xad8de7 {
        return Ok(None);
    }
    let bind = BIND.take().filter(|b| {
        b.epoch == args.epoch && b.frame == frame && b.cb == walk.cb && b.encoder == args.gpr(3)
    });
    let Some(bind) = bind else {
        return Ok(Some((
            1,
            [
                0,
                0,
                walk.cb,
                walk.encoder,
                0,
                walk.generation,
                walk.producer,
                walk.section,
            ],
        )));
    };
    let selected = read.q(bind.cb, PRIMARY_HEADER).ok_or(())?;
    let [selector] = read.bytes(bind.cb, SELECTOR).ok_or(())?;
    let valid = selector | 2 == 2
        && selected != 0
        && selected == bind.header
        && read.q(bind.wrapper, 0).ok_or(())? == bind.header;
    Ok(Some((
        u64::from(!valid),
        [
            selected,
            bind.wrapper,
            bind.cb,
            bind.encoder,
            bind.prior,
            walk.generation,
            walk.producer,
            walk.section,
        ],
    )))
}

fn retire(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let bundle = args.gpr(7);
    let list = read.bytes::<16>(bundle, 0x60).ok_or(())?;
    let begin = u64::from_le_bytes(list[..8].try_into().unwrap());
    let end = u64::from_le_bytes(list[8..].try_into().unwrap());
    let extent = end
        .checked_sub(begin)
        .filter(|length| length % 16 == 0 && *length <= 4096 * 16)
        .ok_or(())?;
    for i in 0..extent / 16 {
        let wrapper = begin.checked_add(i * 16).ok_or(())?;
        let header = read.q(wrapper, 0).ok_or(())?;
        if header != 0 {
            read.writer
                .emit(0, [header, wrapper, bundle, 0, 0, 0, 0, 0]);
        }
    }
    super::stamp_only()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Loads {
    #[default]
    Unsupported,
    Decoded {
        root: bool,
        position: bool,
        bad_descriptor: bool,
    },
}

fn inspect(code: &[u32], start: u16, end: u16) -> Loads {
    use rdna::analysis::Ptr;
    let Ok(instructions) = rdna::decode_program(code) else {
        return Loads::Unsupported;
    };
    if instructions.last().and_then(|i| i.name()) != Some("s_endpgm") {
        return Loads::Unsupported;
    }
    let plan = rdna::analysis::analyze(&instructions, end, NGG_USER_BASE);
    if !plan.errors.is_empty() {
        return Loads::Unsupported;
    }
    let user = Ptr::User(start);
    let root = plan
        .loads
        .iter()
        .any(|load| load.ptr == user && load.offset == 0 && load.dwords >= 2);
    let mut position = false;
    let mut bad_descriptor = false;
    for load in plan
        .loads
        .iter()
        .filter(|l| matches!(&l.ptr, Ptr::Mem(ptr, 0) if **ptr == user))
    {
        let end = load.offset.checked_add(4 * load.dwords);
        if load.offset % 16 != 0
            || load.dwords % 4 != 0
            || load.dwords == 0
            || end.is_none_or(|end| end > 176)
        {
            bad_descriptor = true;
            continue;
        }
        position |= (load.offset..end.unwrap()).contains(&16);
    }
    Loads::Decoded {
        root,
        position,
        bad_descriptor,
    }
}

type Identity = (u64, u64, u64); // Thread, header, create serial.

#[derive(Default)]
struct Program {
    info: Option<Row>,
    chunks: BTreeMap<u64, Row>,
    analyzed: Option<Loads>,
}

impl Program {
    fn loads(&mut self) -> Loads {
        *self.analyzed.get_or_insert_with(|| {
            let Some(info) = self.info.filter(|info| info.words[6] == 0) else {
                return Loads::Unsupported;
            };
            let size = info.words[5] as usize;
            if !(4..=CODE_CAP).contains(&size) || self.chunks.len() != size.div_ceil(CODE_CHUNK) {
                return Loads::Unsupported;
            }
            let mut code = Vec::with_capacity(size / 4);
            for (index, (&offset, row)) in self.chunks.iter().enumerate() {
                if offset as usize != index * CODE_CHUNK {
                    return Loads::Unsupported;
                }
                for word in &row.words[3..] {
                    code.push(*word as u32);
                    code.push((*word >> 32) as u32);
                }
            }
            code.truncate(size / 4);
            inspect(&code, info.words[3] as u16, info.words[4] as u16)
        })
    }
}

#[derive(Clone, Copy)]
struct Lifetime {
    identity: Identity,
    wrapper: u64,
    published: bool,
    ambiguous: bool,
}

pub(super) fn summarize(report: &mut Report<'_>, rows: &[Row]) {
    report.require(&[
        BIND_AT,
        SELECTED_AT,
        shader::STAMP,
        shader::DONE,
        RETIRE_AT,
        order::WALK_AT,
    ]);
    let mut programs = BTreeMap::<Identity, Program>::new();
    let mut live = BTreeMap::<u64, Lifetime>::new();
    let mut bindings = BTreeMap::<(u64, u64, u64, u64), Identity>::new();
    let mut generations = BTreeSet::new();
    let mut checks: [Count; 6] = std::array::from_fn(|_| Count::default());
    for &row in rows {
        match row.site {
            shader::STAMP => {
                let [wrapper, header, _, _, _, serial, ..] = row.words;
                let ambiguous = live.get(&header).is_some_and(|prior| !prior.published);
                live.insert(
                    header,
                    Lifetime {
                        identity: (row.thread, header, serial),
                        wrapper,
                        published: false,
                        ambiguous,
                    },
                );
            }
            shader::DONE if row.kind == CODE_INFO || row.kind == CODE_WORDS => {
                let [header, serial, offset, ..] = row.words;
                let program = programs.entry((row.thread, header, serial)).or_default();
                if row.kind == CODE_INFO {
                    program.info = Some(row);
                } else {
                    program.chunks.insert(offset, row);
                }
            }
            shader::DONE => {
                let [wrapper, header, _, _, _, serial, ..] = row.words;
                let Some(entry) = live.get_mut(&header) else {
                    continue;
                };
                if entry.identity == (row.thread, header, serial) && entry.wrapper == wrapper {
                    entry.published = matches!(row.kind, shader::JOINED | shader::MISSING);
                } else {
                    entry.ambiguous = true;
                }
            }
            RETIRE_AT => {
                if live
                    .get(&row.words[0])
                    .is_some_and(|entry| entry.wrapper == row.words[1])
                {
                    live.remove(&row.words[0]);
                }
            }
            SELECTED_AT => {
                let [header, wrapper, cb, encoder, prior, generation, producer, _] = row.words;
                let key = (cb, encoder, generation, producer);
                let scored = report.scored(row);
                if scored {
                    checks[0].observe(row.kind != 0, row);
                }
                if row.kind != 0 {
                    bindings.remove(&key);
                    continue;
                }
                let matched = live
                    .get(&header)
                    .filter(|entry| entry.wrapper == wrapper && entry.published && !entry.ambiguous)
                    .filter(|entry| prior != header || bindings.get(&key) == Some(&entry.identity));
                if scored {
                    checks[1].observe(matched.is_none(), row);
                }
                let Some(entry) = matched else {
                    bindings.remove(&key);
                    continue;
                };
                bindings.insert(key, entry.identity);
                if !scored {
                    continue;
                }
                let loads = programs
                    .get_mut(&entry.identity)
                    .map_or(Loads::Unsupported, Program::loads);
                checks[2].observe(loads == Loads::Unsupported, row);
                if generations.insert(entry.identity)
                    && let Loads::Decoded {
                        root,
                        position,
                        bad_descriptor,
                    } = loads
                {
                    checks[3].observe(!root, row);
                    if root {
                        checks[4].observe(!position, row);
                        checks[5].observe(bad_descriptor, row);
                    }
                }
            }
            _ => {}
        }
    }
    let names = [
        "vs_selection_unproved",
        "vs_lifetime_unseen",
        "vs_program_unsupported",
        "vs_root_zero_load_missing",
        "vs_position_descriptor_missing",
        "vs_descriptor_load_shape_differs",
    ];
    let candidates = checks[1].population.saturating_sub(checks[1].numerator);
    report.count(
        "G6",
        "vs_generations_joined",
        generations.len() as u64,
        candidates,
        "live_primary_vs_binds",
    );
    for (index, (name, check)) in names.into_iter().zip(checks).enumerate() {
        let scope = if index >= 3 {
            "live_primary_vs_generations"
        } else {
            "live_primary_vs_binds"
        };
        check.print(report, "G6", name, scope);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn smem(op: u32, base: u32, dst: u32, offset: u32) -> [u32; 2] {
        [
            0xf400_0000 | (op << 18) | (dst << 6) | (base / 2),
            (u32::from(rdna::OP_NULL) << 25) | offset,
        ]
    }

    #[test]
    fn positions_follow_the_loaded_root_and_bad_offsets_are_detected() {
        let root = smem(1, 8, 24, 0);
        let descriptor = smem(2, 24, 40, 16);
        let end = [0xbf81_0000];
        assert_eq!(
            inspect(&[root.as_slice(), &descriptor, &end].concat(), 0, 2),
            Loads::Decoded {
                root: true,
                position: true,
                bad_descriptor: false
            }
        );
        let shifted = smem(2, 24, 40, 20);
        assert_eq!(
            inspect(&[root.as_slice(), &shifted, &end].concat(), 0, 2),
            Loads::Decoded {
                root: true,
                position: false,
                bad_descriptor: true
            }
        );
        assert_eq!(
            inspect(&end, 0, 2),
            Loads::Decoded {
                root: false,
                position: false,
                bad_descriptor: false
            }
        );
        assert_eq!(inspect(&root, 0, 2), Loads::Unsupported);
    }
}
