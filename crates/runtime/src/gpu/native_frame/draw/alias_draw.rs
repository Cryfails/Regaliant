#![allow(clippy::type_complexity)]
//! Observe the actual live draw that books one refused range. No replay or ledger changes.
use super::*;
use crate::gpu::native_frame::{detile, drawstate, images, pastate};
use std::{
    cell::Cell,
    sync::{
        OnceLock,
        atomic::{AtomicUsize, Ordering::Relaxed},
    },
};

type Filter = (u64, u64, u64);
type Input = (&'static str, u64, Option<[u32; 8]>);
thread_local! {
    static INPUT: Cell<Option<(u64, Input, Option<ImageUses>)>> = const { Cell::new(None) };
}

// Exact booked length, relative CPU byte offset and CPU length, all hexadecimal.
// The guest base, submit, packet and sequence can all vary across startups.
fn filter() -> Option<Filter> {
    static FILTER: OnceLock<Option<Filter>> = OnceLock::new();
    *FILTER.get_or_init(|| {
        let value = std::env::var("DS_LIVE_ALIAS_DRAW").ok()?;
        let mut words = value.split(':');
        let mut next = || u64::from_str_radix(words.next()?.trim_start_matches("0x"), 16).ok();
        let (size, lo, len) = (next()?, next()?, next()?);
        let hi = lo.checked_add(len)?;
        (words.next().is_none() && len != 0 && hi <= size).then_some((size, lo, hi))
    })
}

#[inline]
pub(super) fn failed(book: &UnrunBook<'_>, reason: &str, site: &'static str, color: u64, words: Option<[u32; 8]>, uses: Option<ImageUses>) {
    if reason != images::name::SURFACE_ALIAS || !book.is_live() || (filter().is_none() && !stop_enabled()) {
        return;
    }
    let Some(BookRef::Live(_, delta)) = book.book() else { return };
    let base = words.as_ref().map_or(color, |w| Tsharp::decode(w).base);
    INPUT.set(Some((delta.cmd, (site, base, words), uses)));
}

pub(super) fn report(c: &CommandCtx<'_>, book: &UnrunBook<'_>, pair: Option<&StagePair>, area: Option<Area>) {
    let Some(BookRef::Live(_, delta)) = book.book() else { return };
    if stop_enabled() {
        return remember(c, delta, pair, area);
    }
    let Some(query) = filter() else { return };
    let [(base, end, seq, image)] = delta.log.as_slice() else { return };
    if *seq != c.seq || end.checked_sub(*base) != Some(query.0) {
        return;
    }
    static ROWS: AtomicUsize = AtomicUsize::new(0);
    if ROWS.load(Relaxed) >= 128 || ROWS.fetch_add(1, Relaxed) >= 128 {
        return;
    }
    let input = INPUT.take().filter(|(cmd, ..)| *cmd == c.seq).map(|(_, input, _)| input);
    let stages = pair.map(|p| {
        (
            p.vertex.code_hash,
            p.pixel.as_ref().map(|px| px.code_hash),
            p.pixel_off,
            p.copy,
            p.writes_any(),
            p.deferred,
        )
    });
    let select = ColorSelect::of(c.regs, 0xff);
    let exported = pair.map(|p| ColorSelect::of(c.regs, p.mrt_mask()));
    let mode = targets::cb_mode(c.regs);
    let resolve = targets::is_cb_resolve_mode(mode);
    let targets = if *image && (mode == 1 || resolve) {
        (0..8)
            .filter_map(|slot| {
                let mask = select.mask(slot);
                if (resolve && slot != 1) || (!resolve && mask == 0) {
                    return None;
                }
                let t = images::color_target_spec(c.regs, slot as u32).ok()?;
                if t.base != *base || images::target_bytes(&t, false).ok()?.len != query.0 {
                    return None;
                }
                let sc = scissors(c.regs, t);
                let hits = if resolve { None } else { project(t, &sc, query) };
                Some((slot, mask, exported.map(|s| s.mask(slot)), t, sc, hits))
            })
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    crate::info!(
        "NFRAME LIVE alias_draw q{}#{} submit={} packet={:#x} opcode={:#x} payload={:x?} range={base:#x}+{:#x} image={image} mode={mode} unknown={} query={query:x?} failed_input={input:x?} vs_ps_off_copy_stores_deferred={stages:x?} area={area:?} slot_register_export_spec_scissors_pixels_in_scissors_first={targets:?}",
        c.queue,
        c.seq,
        c.submit,
        c.at,
        c.opcode,
        c.payload,
        query.0,
        delta.unknown
    );
}

type Scissor = (u32, u32, u32, u32);
fn scissors(regs: &Regs, t: images::TargetSpec) -> Vec<Scissor> {
    let n = if drawstate::vs_out_viewports(targets::ctx(regs, 0x2881c)) {
        drawstate::VIEWPORTS
    } else {
        1
    };
    (0..n)
        .filter_map(|i| {
            let (rects, vport) = targets::scissor_words_at(regs, i as u32);
            let (x, y, r, b) = pastate::window_scissor(rects, vport, t.level_extent(), pastate::window_offset(regs));
            (x < r && y < b).then_some((x.max(0) as u32, y.max(0) as u32, r.max(0) as u32, b.max(0) as u32))
        })
        .collect()
}

// Count only addressable texels in the selected byte interval, then those in any scissor.
// No geometry, tests, channel mask, shader stores, DCC or memory lifetime inferred.
fn project(t: images::TargetSpec, sc: &[Scissor], (size, lo, hi): Filter) -> Option<(u64, u64, Option<(u32, u32)>)> {
    if t.form != images::ColorForm::Plain
        || t.samples != 1
        || t.sw_mode == 0
        || t.mip != 0
        || t.levels != 1
        || t.layers != 1
        || t.slice != 0
        || t.slice_count != 1
        || t.width > 8192
        || t.height > 8192
    {
        return None;
    }
    let color = images::format_table::color(t.format).filter(|c| !c.compressed())?;
    // Same element-size representatives as images::target_spec::layout_format.
    let format = match color.block.bytes {
        1 => 1,
        2 => 14,
        4 => 56,
        8 => 64,
        16 => 77,
        _ => return None,
    };
    let l = detile::NativeLayout::for_game(&detile::SurfaceDesc {
        sw_mode: t.sw_mode,
        format,
        width: t.width,
        height: t.height,
        levels: 1,
        slices: 1,
        linear_pitch: None,
    })
    .ok()?;
    if l.slice_size != size
        || l.block_log2 != 16
        || t.base % 65536 != 0
        || l.mips[0].offset != 0
        || l.mips[0].tail.is_some()
        || (hi - 1) / 65536 != lo / 65536
    {
        return None;
    }
    let row = u64::from(l.mips[0].pitch / l.block_w);
    if row == 0 {
        return None;
    }
    let block = lo / 65536;
    let x0 = (block % row) as u32 * l.block_w;
    let y0 = (block / row) as u32 * l.block_h;
    let (mut shared, mut possible, mut first) = (0, 0, None);
    for y in y0..t.height.min(y0 + l.block_h) {
        for x in x0..t.width.min(x0 + l.block_w) {
            let off = l.offset(0, 0, x, y);
            if off >= hi || off + u64::from(color.block.bytes) <= lo {
                continue;
            }
            shared += 1;
            if sc.iter().any(|&(a, b, r, d)| a <= x && x < r && b <= y && y < d) {
                possible += 1;
                first.get_or_insert((x, y));
            }
        }
    }
    Some((shared, possible, first))
}

// "stop" retains bounded data only. The CPU may ask about an old draw, using a
// different allocation base and byte offset on each boot. Do not sample the first N.
pub(in crate::gpu::native_frame) fn stop_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS_LIVE_ALIAS_DRAW").as_deref() == Ok("stop"))
}

use crate::gpu::native_frame::live::Refused;
use parking_lot::Mutex;
use std::collections::VecDeque;

const CAP: usize = 1024;

thread_local! {
    static CONFLICT: Cell<Option<(u64, u64, images::AliasConflict)>> = const { Cell::new(None) };
}

// From inside the image lock. Never touch the draw history or ring here.
pub(in crate::gpu::native_frame) fn conflict(cmd: u64, base: u64, proof: images::AliasConflict) {
    CONFLICT.set(Some((cmd, base, proof)));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Key {
    queue: u32,
    seq: u64,
    packet: u64,
    base: u64,
    end: u64,
}

struct Row {
    key: Key,
    submit: u64,
    opcode: u32,
    payload: Vec<u32>,
    words: usize,
    image: bool,
    unknown: u64,
    mode: u32,
    input: Option<(Input, Option<ImageUses>)>,
    proof: Option<images::AliasConflict>,
    stages: Option<(u64, Option<u64>, Option<u64>, bool, bool, Option<&'static str>)>,
    area: Option<Area>,
    target: Option<(usize, u8, Option<u8>, images::TargetSpec, Vec<Scissor>)>,
}

static HISTORY: Mutex<VecDeque<Row>> = Mutex::new(VecDeque::new());

fn save(rows: &mut VecDeque<Row>, row: Row) {
    if rows.len() == CAP {
        rows.pop_front();
    }
    rows.push_back(row);
}

fn remember(c: &CommandCtx<'_>, delta: &Unrun, pair: Option<&StagePair>, area: Option<Area>) {
    let input = INPUT.take().filter(|(seq, ..)| *seq == c.seq).map(|(_, i, uses)| (i, uses));
    let conflict = CONFLICT.take();
    let &[(base, end, seq, image)] = delta.log.as_slice() else { return };
    if seq != c.seq || end <= base {
        return;
    }
    let at = At {
        queue: c.queue,
        seq,
        packet: c.at,
        submit: c.submit,
    };
    let proof = conflict.and_then(|(cmd, addr, p)| (cmd == at.cmd() && input.is_some_and(|((_, b, _), _)| b == addr)).then_some(p));
    let mode = targets::cb_mode(c.regs);
    let resolve = targets::is_cb_resolve_mode(mode);
    // Exactly one logged range. Only retain the first matching CB candidate.
    // Decode the layout and project the actual read only for the stop.
    let target = if image && (mode == 1 || resolve) {
        let select = ColorSelect::of(c.regs, 0xff);
        (0..8).find_map(|slot| {
            let mask = select.mask(slot);
            if (resolve && slot != 1) || (!resolve && mask == 0) {
                return None;
            }
            let t = images::color_target_spec(c.regs, slot as u32).ok()?;
            if t.base != base {
                return None;
            }
            let export = pair.map(|p| ColorSelect::of(c.regs, p.mrt_mask()).mask(slot));
            Some((slot, mask, export, t, scissors(c.regs, t)))
        })
    } else {
        None
    };
    let row = Row {
        key: Key {
            queue: c.queue,
            seq,
            packet: c.at,
            base,
            end,
        },
        submit: c.submit,
        opcode: c.opcode,
        words: c.payload.len(),
        payload: c.payload[..c.payload.len().min(16)].to_vec(),
        image,
        unknown: delta.unknown,
        mode,
        input,
        proof,
        area,
        target,
        stages: pair.map(|p| {
            (
                p.vertex.code_hash,
                p.pixel.as_ref().map(|px| px.code_hash),
                p.pixel_off,
                p.copy,
                p.writes_any(),
                p.deferred,
            )
        }),
    };
    save(&mut HISTORY.lock(), row);
}

fn intersection(base: u64, end: u64, start: u64, len: u64) -> Option<Filter> {
    let lo = start.max(base);
    let hi = start.checked_add(len)?.min(end);
    if lo >= hi {
        return None;
    }
    Some((end - base, lo - base, hi - base))
}

fn take(rows: &mut VecDeque<Row>, key: Key) -> Option<Row> {
    let i = rows.iter().rposition(|r| r.key == key)?;
    rows.swap_remove_back(i)
}

// Called only after releasing the refusal ring. No logging, layout decoding, or projection
// under either lock. This returns extra text for the fatal report, never a verdict.
pub(in crate::gpu::native_frame) fn stop(r: &Refused, start: u64, len: u64) -> Option<String> {
    if r.name != images::name::SURFACE_ALIAS || r.program != 0 || !stop_enabled() {
        return None;
    }
    let (base, end) = r.would?;
    let key = Key {
        queue: r.queue,
        seq: r.seq,
        packet: r.packet,
        base,
        end,
    };
    let Some(query) = intersection(base, end, start, len).filter(|_| r.ranges == 1) else {
        return Some(format!("NFRAME LIVE alias_stop unsupported_range key={key:x?} ranges={}", r.ranges));
    };
    let Some(row) = take(&mut HISTORY.lock(), key) else {
        return Some(format!("NFRAME LIVE alias_stop missing key={key:x?} capacity={CAP}"));
    };
    let reach = row.input.and_then(|((site, _, words), uses)| {
        let w = words?;
        let t = Tsharp::decode(&w);
        Some((
            images::read_levels(&t, uses?, site == "storage_bind"),
            images::texture_layers(&w),
            images::texture_bytes(&w),
        ))
    });
    let hits = row.target.as_ref().and_then(|(_, _, _, t, sc)| {
        if targets::is_cb_resolve_mode(row.mode) || images::target_bytes(t, false).ok()?.len != query.0 {
            return None;
        }
        project(*t, sc, query)
    });
    Some(format!(
        "NFRAME LIVE alias_stop q{}#{} submit={} packet={:#x} opcode={:#x} payload={:x?} words={} range={base:#x}+{:#x} image={} mode={} unknown={} query={query:x?} failed_input_uses={:x?} levels_layers_declared_bytes={reach:x?} conflict={:?} recorded_cmd={:?} vs_ps_off_copy_stores_deferred={:x?} area={:?} slot_register_export_spec_scissors={:?} pixels_in_scissors_first={hits:?}",
        r.queue,
        r.seq,
        row.submit,
        r.packet,
        row.opcode,
        row.payload,
        row.words,
        query.0,
        row.image,
        row.mode,
        row.unknown,
        row.input,
        row.proof,
        row.proof.and_then(|p| p.recorded_cmd()),
        row.stages,
        row.area,
        row.target
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alias_stop_late_writer_matches_only_its_queue_packet_and_range() {
        let mut rows = VecDeque::new();
        let key = Key {
            queue: 4,
            seq: CAP as u64,
            packet: 17,
            base: 100,
            end: 200,
        };
        for seq in 0..=key.seq {
            save(
                &mut rows,
                Row {
                    key: Key { seq, ..key },
                    submit: 0,
                    opcode: 0,
                    payload: vec![],
                    words: 0,
                    image: true,
                    unknown: 0,
                    mode: 0,
                    input: None,
                    proof: None,
                    stages: None,
                    area: None,
                    target: None,
                },
            );
        }
        assert_eq!(rows.len(), CAP);
        for other in [
            Key { seq: 0, ..key },
            Key { queue: 3, ..key },
            Key { packet: 22, ..key },
            Key { base: 80, ..key },
            Key { end: 220, ..key },
        ] {
            assert!(take(&mut rows, other).is_none());
        }
        assert_eq!(take(&mut rows, key).unwrap().key, key);
        assert_eq!(intersection(100, 200, 157, 8), Some((100, 57, 65)));
        assert_eq!(intersection(100, 200, 99, 8), Some((100, 0, 7)));
        assert_eq!(intersection(100, 200, 200, 8), None);
        assert_eq!(intersection(100, 200, 190, u64::MAX), None);
    }
}
