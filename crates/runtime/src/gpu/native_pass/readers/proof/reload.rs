//! G9. Class 1 layout inputs and the bytes immediately after the title store.

use std::cell::Cell;

use super::{Count, HookArgs, Probe, Read, Report, Row, fingerprint, probe};

const ARGS: u64 = 0xa838d3;
const DONE: u64 = 0xa838df;
const STORED: u64 = 0xa857f1;
pub(super) const LAYOUT_ARGS: Probe = probe(
    ARGS,
    7,
    0x0485eccc2628efe0,
    &[fingerprint(0xa838b5, 0x37, 0xa9f9d982420968c5)],
    layout_args,
);
pub(super) const LAYOUT_DONE: Probe = probe(
    DONE,
    7,
    0x189dcbb6a5565f9a,
    &[
        fingerprint(0xa838b5, 0x37, 0xa9f9d982420968c5),
        fingerprint(0xa824ca, 11, 0xdbee99203e9c914e),
    ],
    layout_done,
);
pub(super) const DESCRIPTOR_STORED: Probe = probe(
    STORED,
    7,
    0x7f2afd65a2480adf,
    &[fingerprint(0xa857a2, 0x58, 0x097160608ab2f6a7)],
    descriptor_stored,
);

#[derive(Clone, Copy)]
struct LayoutArgs {
    epoch: u64,
    frame: u64,
    material: u64,
    length: u32,
}

thread_local! {
    static LAYOUT: Cell<Option<LayoutArgs>> = const { Cell::new(None) };
}

fn layout_args(args: &HookArgs<'_>, _: &Read) -> super::TapResult {
    let stamp = LayoutArgs {
        epoch: args.epoch,
        frame: args.gpr(5),
        material: args.gpr(3),
        length: args.gpr(6) as u32,
    };
    if stamp.material.checked_add(0x4d8) != Some(args.gpr(15)) {
        LAYOUT.set(None);
        return Err(());
    }
    LAYOUT.set(Some(stamp));
    Ok(Some((
        0,
        [
            stamp.material,
            u64::from(stamp.length),
            stamp.frame,
            0,
            0,
            0,
            0,
            0,
        ],
    )))
}

fn layout_done(args: &HookArgs<'_>, read: &Read) -> super::TapResult {
    let material = args.gpr(3);
    let stamp = LAYOUT.take().filter(|stamp| {
        stamp.epoch == args.epoch && stamp.frame == args.gpr(5) && stamp.material == material
    });
    let Some(stamp) = stamp else {
        return Ok(Some((1, [material, 0, 0, 0, 0, 0, 0, 0])));
    };
    let size_count = read.bytes::<8>(material, 0x510).ok_or(())?;
    let size = u32::from_le_bytes(size_count[..4].try_into().unwrap());
    let count = u32::from_le_bytes(size_count[4..].try_into().unwrap());
    Ok(Some((
        0,
        [
            material,
            u64::from(stamp.length),
            u64::from(count),
            u64::from(size),
            0,
            0,
            0,
            0,
        ],
    )))
}

fn descriptor_stored(args: &HookArgs<'_>, read: &Read) -> super::TapResult {
    // +a857ec stores at RDX + 4*RSI. RSI is 8*i until +a857f1 executes.
    let material = args.gpr(14);
    let cursor = args.gpr(6);
    let slot = cursor / 8;
    let range = read.bytes::<16>(material, 0x3f8).ok_or(())?;
    let start = u64::from_le_bytes(range[..8].try_into().unwrap());
    let end = u64::from_le_bytes(range[8..].try_into().unwrap());
    let length = end.checked_sub(start).ok_or(())?;
    let base = read.q(material, 0x4e0).ok_or(())?;
    let target = args
        .gpr(2)
        .checked_add(cursor.checked_mul(4).ok_or(())?)
        .ok_or(())?;
    let offset = i64::try_from(i128::from(target) - i128::from(base)).map_err(|_| ())?;
    if cursor % 8 != 0 {
        return Err(());
    }
    let bytes = read.bytes::<32>(target, 0).ok_or(())?;
    let mut values = [material, length, slot, offset as u64, 0, 0, 0, 0];
    for (word, bytes) in values[4..].iter_mut().zip(bytes.chunks_exact(8)) {
        *word = u64::from_le_bytes(bytes.try_into().unwrap());
    }
    Ok(Some((0, values)))
}

fn offset_differs(length: u64, slot: u64, actual: i64) -> bool {
    i128::from(actual) != i128::from(length) + 32 * i128::from(slot)
}

pub(super) fn summarize(report: &mut Report<'_>, rows: &[Row]) {
    let (mut alignment, mut stride, mut first, mut later, mut stamp) = (
        Count::default(),
        Count::default(),
        Count::default(),
        Count::default(),
        Count::default(),
    );
    for &row in rows {
        if !report.scored(row) {
            continue;
        }
        match row.site {
            DONE => {
                stamp.observe(row.kind != 0, row);
                if row.kind != 0 {
                    continue;
                }
                if row.words[2] != 0 {
                    alignment.observe(row.words[1] & 15 != 0, row);
                }
                stride.observe(row.words[3] + 15 >= 0x4000, row);
            }
            STORED => {
                let [_, length, slot, offset, ..] = row.words;
                let count = if slot == 0 { &mut first } else { &mut later };
                count.observe(offset_differs(length, slot, offset as i64), row);
            }
            _ => {}
        }
    }
    report.require(&[ARGS, DONE]);
    stamp.print(report, "G9", "layout_stamp_missing", "reload_layout_call");
    alignment.print(
        report,
        "G9",
        "textured_prefix_unaligned",
        "reload_layout_call",
    );
    stride.print(report, "G9", "size_plus_15_ge_0x4000", "reload_layout_call");
    report.require(&[STORED]);
    first.print(
        report,
        "G9",
        "first_descriptor_offset_differs",
        "reload_descriptor_store",
    );
    later.print(
        report,
        "G9",
        "later_descriptor_offset_differs",
        "reload_descriptor_store",
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_shift_and_stride_wrap_at_the_actual_destination() {
        assert!(!offset_differs(32, 0, 32));
        assert!(!offset_differs(32, 2, 96));
        assert!(offset_differs(36, 0, 48));
        assert!(offset_differs(36, 1, 80));
        assert!(offset_differs(0x3fc0, 1, -31));
    }
}
