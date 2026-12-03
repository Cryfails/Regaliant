//! Program entry is a same-create comparison with the AGC relocation path.

use std::{cell::Cell, collections::BTreeMap, fmt::Write};

use super::{Count, HookArgs, Probe, Read, Report, Row, TapResult, fingerprint, probe};

pub(super) const STAMP: u64 = 0xb8edfe;
pub(super) const DONE: u64 = 0xb8ee0d;
const CREATE_PATH: &[super::Fingerprint] = &[fingerprint(0xb8edcf, 95, 0xebcd7690d59facac)];
pub(super) const CREATE_ARGS: Probe = probe(STAMP, 6, 0x24bbb25c7dee1f67, CREATE_PATH, stamp);
pub(super) const CREATE_DONE: Probe = probe(DONE, 7, 0x25f7c451254f429f, CREATE_PATH, done);

#[derive(Clone, Copy)]
struct Creation {
    epoch: u64,
    serial: u64,
    frame: u64,
    wrapper: u64,
    header: u64,
    entry: u64,
    size: u32,
    stage: u8,
    programmed: Option<(u64, u64)>,
}

thread_local! {
    static NEXT: Cell<u64> = const { Cell::new(0) };
    static PENDING: Cell<Option<Creation>> = const { Cell::new(None) };
}

fn stamp(args: &HookArgs<'_>, read: &Read) -> TapResult {
    PENDING.set(None);
    let header = args.gpr(12);
    let [size0, size1, size2, size3] = read.bytes(header, 0x44).ok_or(())?;
    let [stage] = read.bytes(header, 0x5a).ok_or(())?;
    let serial = NEXT.get().checked_add(1).ok_or(())?;
    NEXT.set(serial);
    let record = Creation {
        epoch: args.epoch,
        serial,
        frame: args.gpr(5),
        wrapper: args.gpr(7),
        header,
        // R13 is the title's argument A. The invoked relocation writes A to
        // H+0x10; reading the as-yet unrelocated word here would read a different value.
        entry: args.gpr(13),
        size: u32::from_le_bytes([size0, size1, size2, size3]),
        stage,
        programmed: None,
    };
    PENDING.set(Some(record));
    Ok(Some((
        0,
        [
            record.wrapper,
            header,
            record.entry,
            u64::from(record.size),
            u64::from(stage),
            serial,
            0,
            0,
        ],
    )))
}

// Called directly by the same sceAgcCreateShader invocation, after the old
// core has independently relocated and registered the actual program pair.
pub(crate) fn programmed(
    epoch: u64,
    wrapper: u64,
    header: u64,
    code: u64,
    stage: u8,
    address: u64,
    registration: u64,
) {
    if epoch == 0 {
        return;
    }
    if let Some(mut pending) = PENDING.get().filter(|p| {
        p.epoch == epoch
            && p.wrapper == wrapper
            && p.header == header
            && p.entry == code
            && p.stage == stage
    }) {
        // One exact witness is required. Never use an earlier address hit.
        pending.programmed = Some(if pending.programmed.is_none() {
            (address, registration)
        } else {
            (0, 0)
        });
        PENDING.set(Some(pending));
    }
}

fn valid_layout(header: u64, entry: u64, size: u32) -> bool {
    let rounded = (u64::from(size) + 0xff) & !0xff;
    size != 0 && entry != 0 && header & 0xff == 0 && header.checked_sub(rounded) == Some(entry)
}

pub(super) const JOINED: u64 = 0;
pub(super) const BAD_LAYOUT: u64 = 1;
pub(super) const PRE_ARM: u64 = 2;
pub(super) const MISSING: u64 = 3;

fn done(args: &HookArgs<'_>, read: &Read) -> TapResult {
    let header = args.gpr(12);
    let Some(pending) = PENDING
        .take()
        .filter(|p| p.epoch == args.epoch && p.frame == args.gpr(5) && p.header == header)
    else {
        let [stage] = read.bytes(header, 0x5a).ok_or(())?;
        return Ok(Some((
            PRE_ARM,
            [0, header, 0, 0, u64::from(stage), 0, 0, 0],
        )));
    };
    let valid = valid_layout(header, pending.entry, pending.size)
        && read.q(pending.wrapper, 0).ok_or(())? == header;
    if valid && pending.stage == 2 {
        super::vertex::capture_program(
            read,
            header,
            pending.entry,
            pending.wrapper,
            pending.serial,
            pending.size,
            args.gpr(15) as u32,
        );
    }
    let (address, registration) = pending.programmed.unwrap_or_default();
    let kind = if !valid {
        BAD_LAYOUT
    } else if address == 0 || registration == 0 {
        MISSING
    } else {
        JOINED
    };
    Ok(Some((
        kind,
        [
            pending.wrapper,
            header,
            pending.entry,
            u64::from(pending.size),
            u64::from(pending.stage),
            pending.serial,
            address,
            registration,
        ],
    )))
}

pub(super) fn summarize(report: &mut Report<'_>, rows: &[Row]) {
    report.require(&[STAMP, DONE]);
    for (stage, name) in [(2, "program_vs"), (1, "program_ps")] {
        let mut checks: [Count; 7] = std::array::from_fn(|_| Count::default());
        let mut deltas = BTreeMap::<i128, u64>::new();
        for &row in rows {
            if row.site != DONE
                || !matches!(row.kind, JOINED | BAD_LAYOUT | PRE_ARM | MISSING)
                || row.words[4] != stage
                || !report.scored(row)
            {
                continue;
            }
            let joined = row.kind == JOINED;
            let delta = i128::from(row.words[6]) - i128::from(row.words[2]);
            checks[0].observe(true, row);
            checks[1].observe(joined, row);
            checks[4].observe(row.kind == BAD_LAYOUT, row);
            checks[5].observe(row.kind == PRE_ARM, row);
            checks[6].observe(row.kind == MISSING, row);
            if joined {
                checks[2].observe(delta == 0, row);
                checks[3].observe(delta != 0, row);
                *deltas.entry(delta).or_default() += 1;
            }
        }
        for (i, check) in [
            "eligible",
            "joined",
            "zero",
            "nonzero",
            "bad_layout",
            "pre_arm",
            "missing_witness",
        ]
        .into_iter()
        .enumerate()
        {
            report.count(
                name,
                check,
                checks[i].numerator,
                checks[i].population,
                "same_create_witness",
            );
        }
        checks[3].print_first(report, name, "nonzero");
        let label = report.label;
        for (delta, count) in deltas {
            let _ = writeln!(
                report.out,
                "NPASS PROOF_DELTA label={label} stage={name} delta={delta} numerator={count} population={}",
                checks[1].numerator
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_rounds_extent_and_rejects_a_shifted_entry() {
        assert!(valid_layout(0x6000, 0x5e00, 257));
        assert!(!valid_layout(0x6000, 0x5f00, 257));
        assert!(!valid_layout(0x6000, 0x6000, 0));
    }

    #[test]
    fn witness_is_bound_to_the_exact_pending_create() {
        let pending = Creation {
            epoch: 5,
            serial: 1,
            frame: 2,
            wrapper: 3,
            header: 0x6000,
            entry: 0x5e00,
            size: 257,
            stage: 2,
            programmed: None,
        };
        PENDING.set(Some(pending));
        programmed(6, 3, 0x6000, 0x5e00, 2, 0x5e00, 9);
        programmed(5, 4, 0x6000, 0x5e00, 2, 0x5e00, 9);
        assert_eq!(PENDING.get().unwrap().programmed, None);
        programmed(5, 3, 0x6000, 0x5e00, 2, 0x5f00, 10);
        assert_eq!(PENDING.get().unwrap().programmed, Some((0x5f00, 10)));
        programmed(5, 3, 0x6000, 0x5e00, 2, 0x5e00, 11);
        assert_eq!(PENDING.take().unwrap().programmed, Some((0, 0)));
    }
}
