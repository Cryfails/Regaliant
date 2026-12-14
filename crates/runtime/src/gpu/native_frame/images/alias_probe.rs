//! Observe a direct alias cut at its source and pair it with the verdict on the same queue thread.
//! A ledger home is a conservative subresource claim, even for a command that did not run.
use super::*;
use crate::gpu::native_frame::{draw, drawstate, live::First, pastate};
use std::cell::Cell;
use std::sync::{OnceLock, atomic::{AtomicBool, Ordering::Relaxed}};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cut {
    victim: (u64, u32, u32),
    span: (u64, u64),
    recorded: bool,
    full: bool,
    writer: u64,
    extent: Extent,
    ran: bool,
    whole: bool,
    path: &'static str,
    held: Family,
    held_range: Option<(u64, u64)>,
    compressed: bool,
    storage: Option<Tsharp>,
}

type Read = (&'static str, Span, Option<GuestRange>);
type Target = (u32, u8, TargetSpec, CoverRect);

#[derive(Clone, Copy, PartialEq, Eq)]
struct Sample(Cut, Option<Target>, Option<compute::DispatchPacket>, u64, &'static str, Option<Read>, Option<(&'static str, Option<Span>)>);

thread_local! {
    static PENDING: Cell<Option<(u64, Cut)>> = const { Cell::new(None) };
    static STORAGE: Cell<Option<StorageSample>> = const { Cell::new(None) };
    static SECOND_PENDING: Cell<Option<(u64, Cut)>> = const { Cell::new(None) };
    static PREVIOUS: Cell<Option<Sample>> = const { Cell::new(None) };
}

// Whole-span refusals do not go through the direct alias origin probe. Latch
// the first full cell removed by a selected command and pair it at command end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RefusedSpanOrigin {
    cmd: u64,
    span: Span,
    cell: (u32, u32),
    prior: Option<At>,
}

impl RefusedSpanOrigin {
    fn capture(self, pending: &Cell<Option<Self>>) {
        if !pending.get().is_some_and(|origin| origin.cmd == self.cmd) {
            pending.set(Some(self));
        }
    }

    fn take(pending: &Cell<Option<Self>>, cmd: u64) -> Option<Self> {
        pending.take().filter(|origin| origin.cmd == cmd)
    }
}

thread_local! {
    static REFUSED_SPAN_ORIGIN: Cell<Option<RefusedSpanOrigin>> = const { Cell::new(None) };
}

static REFUSED_SPAN_REPORTED: AtomicBool = AtomicBool::new(false);

fn refused_span_origin_base(value: &str) -> Option<u64> {
    u64::from_str_radix(value.strip_prefix("0x").unwrap_or(value), 16).ok().filter(|&base| base != 0)
}

#[inline]
fn refused_span_origin_target() -> Option<u64> {
    static TARGET: OnceLock<Option<u64>> = OnceLock::new();
    *TARGET.get_or_init(|| {
        if std::env::var("DS_LIVE_PRESENT_TRACE").as_deref() != Ok("1") { return None; }
        std::env::var("DS_LIVE_ATTACHMENT_LOSS_ORIGIN").ok().as_deref().and_then(refused_span_origin_base)
    })
}

#[inline]
pub(super) fn refused_span_origin_selected(base: u64) -> bool {
    refused_span_origin_target() == Some(base) && !REFUSED_SPAN_REPORTED.load(Relaxed)
}

pub(super) fn capture_refused_span_origin(cmd: u64, span: Span, cell: (u32, u32), prior: Option<At>) {
    let origin = RefusedSpanOrigin { cmd, span, cell, prior };
    REFUSED_SPAN_ORIGIN.with(|pending| origin.capture(pending));
}

pub(in crate::gpu::native_frame) struct FirstLoad {
    at: At,
    pub span: Span,
    facts: String,
    cell: Option<FirstLoadCell>,
}

#[derive(Clone, Copy, Debug)]
struct FirstLoadCell {
    cmd: u64,
    key: (u64, u32, u32),
    rect: CoverRect,
    reason: &'static str,
    prior_color_store: Option<At>,
    cover_full: Option<bool>,
    recorded: bool,
    dropped: bool,
    refused: bool,
}

thread_local! {
    static FIRST_LOAD: Cell<Option<FirstLoad>> = const { Cell::new(None) };
    static FIRST_LOAD_CELL: Cell<Option<FirstLoadCell>> = const { Cell::new(None) };
}

static FIRST_LOAD_REPORTED: AtomicBool = AtomicBool::new(false);

#[inline]
pub(in crate::gpu::native_frame) fn first_load_target() -> Option<u64> {
    static TARGET: OnceLock<Option<u64>> = OnceLock::new();
    let target = *TARGET.get_or_init(|| {
        if std::env::var("DS_LIVE_PRESENT_TRACE").as_deref() != Ok("1") { return None; }
        std::env::var("DS_LIVE_ATTACHMENT_FIRST_LOAD").ok().as_deref().and_then(refused_span_origin_base)
    });
    target.filter(|_| !FIRST_LOAD_REPORTED.load(Relaxed))
}

// Attachment queries can be speculative. Keep a single full-area failed cell per command.
// The final rejected plan must name that exact subresource and rectangle to join the snapshot.
pub(super) fn capture_first_load_cell<D: ImageDiagnostics>(ledger: &Ledger<D>, key: (u64, u32, u32), rect: CoverRect, reason: &'static str) {
    FIRST_LOAD_CELL.with(|pending| {
        if pending.get().is_some_and(|cell| cell.cmd == ledger.cmd) { return; }
        pending.set(Some(FirstLoadCell {
            cmd: ledger.cmd, key, rect, reason,
            prior_color_store: ledger.last_color_store(key).and_then(ColorStore::at),
            cover_full: ledger.cover.get(&key).map(|cover| cover.is_full()),
            recorded: ledger.recorded.contains(&key), dropped: ledger.dropped.contains(&key), refused: ledger.refused.contains(&key),
        }));
    });
}

pub(in crate::gpu::native_frame) fn capture_first_load(at: At, span: Span, area: CoverRect, facts: String) {
    let cell = FIRST_LOAD_CELL.take().filter(|c| c.cmd == at.cmd() && span.lo == span.hi && span.count == 1
        && c.key == (span.base, span.lo, span.first) && c.rect == area);
    FIRST_LOAD.set(Some(FirstLoad { at, span, facts, cell }));
}

pub(in crate::gpu::native_frame) fn take_first_load(at: At, skipped: bool, why: &'static str) -> Option<FirstLoad> {
    first_load_target()?;
    let Some(load) = FIRST_LOAD.take() else { return None };
    if load.at != at || !skipped || why != draw::refusal::COLOR_LOAD_UNPROVEN || FIRST_LOAD_REPORTED.swap(true, Relaxed) {
        return None;
    }
    Some(load)
}

impl FirstLoad {
    pub(in crate::gpu::native_frame) fn report(self, result: &'static str, previous: Option<impl std::fmt::Debug>, last_recorded: Option<impl std::fmt::Debug>, drops: u64) {
        let Self { at, span, facts, cell } = self;
        let ledger = cell.map(|c| (c.reason, c.prior_color_store, c.cover_full, c.recorded, c.dropped, c.refused));
        crate::info!("NFRAME LIVE attachment_probe first_load_refusal cmd={} at={at:x?} result={result} affected={span:x?} {facts} cell_reason_store_full_recorded_dropped_refused={ledger:x?} previous_affected={previous:x?} last_recorded_affected={last_recorded:x?} history_drops={drops}",
            compute::cmd_name(at.cmd()));
    }
}

static SECOND_SOURCE: draw::AttachmentLossBudget = draw::AttachmentLossBudget::new();
static LOSS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static OTHER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[inline]
pub(super) fn watch<D: ImageDiagnostics>(images: &NativeImages<D>, b: u64, marks: &alias::Marks,
    writer: u64, extent: Extent, ran: bool, whole: bool, path: &'static str) {
    if !images.retirement.live_retire { return; }
    let ledger = &images.contents.ledger;
    let second = draw::attachment_loss_window(b, ledger.cmd);
    if let Some(window) = second {
        if !SECOND_SOURCE.available(window, false) && !SECOND_SOURCE.available(window, true) { return; }
    } else if !draw::attachment_selected(b) {
        return;
    }
    let alias::Marks::Cells(cells) = marks else { return };
    let (Some(v), Some(e)) = (images.active.surfaces.get(&b), images.active.surfaces.get(&writer)) else { return };
    let mut candidate = None;
    for &(level, layer) in cells {
        if in_device_runs(&v.device_value, layer) { continue; }
        let key = (b, level, layer);
        let recorded = ledger.recorded.contains(&key);
        // The primary keeps its existing selection. The second only samples a loss,
        // with the first full cell preferred over the first recorded touch.
        if let Some(window) = second {
            let full = ledger.cover_full(&key);
            if !(recorded || full) || !SECOND_SOURCE.available(window, full) { continue; }
            if candidate.is_none() || full {
                candidate = Some((key, recorded, full));
            }
            if full { break; }
        } else {
            candidate = Some((key, recorded, false));
            if recorded { break; }
        }
    }
    let Some((victim, recorded, full)) = candidate else { return };
    let Some(span) = v.cell_span(victim.1, victim.2) else { return };
    let full = if second.is_some() { full } else { ledger.cover_full(&victim) };
    let cut = Cut { victim, span, recorded, full, writer, extent, ran, whole, path,
        held: family_of(e), held_range: e.range, compressed: e.compressed(), storage: None };
    if second.is_some() {
        SECOND_PENDING.with(|pending| keep_cut(pending, ledger.cmd, cut, true));
    } else if PENDING.with(|pending| keep_cut(pending, ledger.cmd, cut, false)) {
        let budget = if recorded { &LOSS } else { &OTHER };
        STORAGE.set((!ran && victim == (b, 0, 0) && budget.load(std::sync::atomic::Ordering::Relaxed) < 16).then(|| StorageSample {
            generation: generation(), pending: images.sparse.pending.as_ref().map(|maps| maps.waiting()),
            refused: ledger.refused.contains(&victim),
            owner: Backing::of(images, writer, e), partner: Backing::of(images, b, v),
        }));
    }
}

fn keep_cut(pending: &Cell<Option<(u64, Cut)>>, cmd: u64, cut: Cut, second: bool) -> bool {
    if pending.get().is_some_and(|(key, old)| key == cmd && if second {
        old.full || !cut.full
    } else {
        old.recorded || !cut.recorded
    }) {
        return false;
    }
    pending.set(Some((cmd, cut)));
    true
}

// The descriptor arrives after the cut. Capture only the entries paired with the
// primary cut, then sample kernel maps after the existing source log budget.
// No map lookup or ledger decision on behalf of a writer is made here.
#[derive(Clone, Copy, Debug)]
struct Backing {
    simple_color: bool,
    exact_slice: bool,
    dense_fallback: bool,
    device_value: bool,
    sparse: Option<sparse::SparseId>,
    // (matching image and dimensions, resident units, total units, cell has memory)
    record: Option<(bool, usize, usize, bool)>,
    compressed: bool,
    meta: Option<(u64, u64)>,
    alias_meta: Option<(u64, u64)>,
}

impl Backing {
    fn of<D: ImageDiagnostics>(s: &NativeImages<D>, b: u64, e: &Entry) -> Self {
        let record = e.sparse.and_then(|id| s.sparse.record(id)).map(|r| (
            (r.image, r.layers, r.levels) == (e.image, e.layers, e.levels),
            r.resident_count(), r.units.len(), r.mask.resident(0, 0),
        ));
        let exact_slice = e.layout.as_ref().is_ok_and(|l| {
            let n = l.slice_size;
            n != 0 && e.slice == Some(n) && e.range == Some((b, n))
                && b.checked_add(n).is_some_and(|hi| e.cell_span(0, 0) == Some((b, hi)))
        });
        Self {
            simple_color: e.aspect == vk::ImageAspectFlags::COLOR && !e.volume && e.stencil.is_none()
                && e.depth_layout.is_none() && (e.levels, e.layers, e.samples) == (1, 1, 1),
            exact_slice, dense_fallback: e.dense.is_some(), device_value: !e.device_value.is_empty(),
            sparse: e.sparse, record, compressed: e.compressed(), meta: s.meta_span(b, e),
            alias_meta: s.aliases.color_meta.get(&b).copied(),
        }
    }
}

#[derive(Clone, Copy)]
struct StorageSample {
    generation: u64,
    pending: Option<bool>,
    refused: bool,
    owner: Backing,
    partner: Backing,
}

fn generation() -> u64 {
    crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire)
}

type Interval = (u64, u64);

fn physical_runs((lo, hi): Interval, runs: &[crate::mem::BackingRun]) -> Option<Vec<Interval>> {
    let mut next = lo;
    let mut out = Vec::with_capacity(runs.len());
    for r in runs {
        if next != r.guest || r.backing.len == 0 { return None; }
        next = next.checked_add(r.backing.len)?;
        let a = r.backing.physical;
        out.push((a, a.checked_add(r.backing.len)?));
    }
    (lo < hi && next == hi).then_some(out)
}

fn compare_maps(a: Option<&[Interval]>, b: Option<&[Interval]>) -> &'static str {
    let (Some(a), Some(b)) = (a, b) else { return "unknown" };
    if a.iter().any(|&(lo, hi)| b.iter().any(|&(x, y)| lo < y && x < hi)) { "overlap" } else { "disjoint" }
}

fn mapping(gen_at_cut: u64, span: Option<Interval>) -> (&'static str, Option<Vec<Interval>>) {
    let Some(r @ (lo, hi)) = span else { return ("absent", None) };
    if lo == 0 || lo >= hi || hi == u64::MAX { return ("invalid", None); }
    let Some(runs) = crate::mem::direct_backing_runs(gen_at_cut, &[r]) else { return ("unknown", None) };
    if let Some(p) = physical_runs(r, &runs) {
        let state = if runs.iter().all(|r| r.writer_protected) { "mapped_direct" } else { "mapped_direct_writer_unproven" };
        (state, Some(p))
    } else if crate::mem::unmapped_runs(lo, hi).is_empty() {
        ("mapped_physical_unknown", None)
    } else {
        ("unmapped_bytes", None)
    }
}

fn storage_report(cmd: u64, cut: Cut, t: Tsharp, s: StorageSample) {
    let spec = texture_spec_view(&t.raw, false, ImageUses::default(), true);
    let end = |(lo, len): Interval| lo.checked_add(len).map(|hi| (lo, hi)).ok_or("overflow");
    let data = spec.as_ref().map_err(|e| *e).and_then(|sp| {
        if t.ty != 9 || t.base_level | t.last_level | t.max_mip | t.base_array != 0 || t.depth != 1
            || sp.t != t || (sp.levels, sp.layers, sp.samples) != (1, 1, 1) { return Err("complex_view"); }
        let l = sp.layout.as_ref().map_err(|e| e.name())?;
        let block = 1u64.checked_shl(l.block_log2).ok_or("block_size")?;
        if t.base % block != 0 || l.slice_size == 0 { return Err("unaligned_or_empty"); }
        end((t.base, l.slice_size))
    });
    let meta = spec.as_ref().map_err(|e| *e).and_then(|sp| sp.dcc.then(|| texture_dcc_meta(sp).and_then(end)).transpose());
    let spans = [data.ok(), meta.ok().flatten(), Some(cut.span), s.partner.meta, s.partner.alias_meta];
    let maps = spans.map(|r| mapping(s.generation, r));
    let now = generation();
    let changed = now != s.generation;
    let states = maps.each_ref().map(|m| if changed { "generation_changed" } else { m.0 });
    let physical = [0, 1].map(|i| [2, 3, 4].map(|j| if changed { "unknown" } else {
        compare_maps(maps[i].1.as_deref(), maps[j].1.as_deref())
    }));
    crate::info!("NFRAME LIVE attachment_probe storage_cut cmd={} path={} writer={:#x} partner={:#x} descriptor=observed_after_cut data={data:x?} dcc={meta:x?} generation={}->{} pending={:?} refused={} owner={:x?} partner_state={:x?} maps_writer_data_dcc_partner_data_dcc_alias={states:?} physical_writer_by_partner={physical:?}",
        compute::cmd_name(cmd), cut.path, cut.writer, cut.victim.0, s.generation, now, s.pending, s.refused, s.owner, s.partner);
}

// The register-selected color slot is a candidate. It may not be the source of a shader store.
// Keep a bounding box over all eligible viewport scissors, including the window offset.
fn color(regs: &Regs, writer: u64) -> Option<Target> {
    if (targets::ctx(regs, 0x28808) >> 4) & 7 != 1 { return None; }
    let select = targets::ColorSelect::of(regs, 0xff);
    let mut found = None;
    for slot in 0..8 {
        let mask = select.mask(slot);
        if mask == 0 { continue; }
        let Ok(t) = color_target_spec(regs, slot as u32) else { continue };
        if t.base != writer { continue; }
        if found.is_some() { return None; }
        let n = if drawstate::vs_out_viewports(targets::ctx(regs, 0x2881c)) { drawstate::VIEWPORTS } else { 1 };
        let mut bounds: Option<CoverRect> = None;
        for i in 0..n {
            let (rects, vport) = targets::scissor_words_at(regs, i as u32);
            let (x, y, r, d) = pastate::window_scissor(rects, vport, t.level_extent(), pastate::window_offset(regs));
            if x >= r || y >= d { continue; }
            let p = (x as u32, y as u32, r as u32, d as u32);
            bounds = Some(bounds.map_or(p, |q| (p.0.min(q.0), p.1.min(q.1), p.2.max(q.2), p.3.max(q.3))));
        }
        found = Some((slot as u32, mask, t, bounds.unwrap_or_default()));
    }
    found
}

// Reuse the engine's address inversion for whole blocks of a single-sample color plane.
// This is an upper bound on data-plane writes. It says nothing about metadata, shader stores,
// geometry coverage, or whether any fragments survived. Never use this to grant a load.
fn projection(t: TargetSpec, rect: CoverRect, span: (u64, u64)) -> Result<(u64, u64, Option<CoverRect>), &'static str> {
    if t.samples != 1 || t.form != ColorForm::Plain || t.slice_count != 1 || t.levels != 1 ||
        t.mip != 0 || t.sw_mode == 0 || t.width > 8192 || t.height > 8192 { return Err("unsupported_view"); }
    let layout = target_spec::target_layout(&t, &target_spec::target_desc(&t, false)?).map_err(|r| r.name())?;
    let block = 1u64 << layout.block_log2;
    if t.base % block != 0 || span.0 % block != 0 || span.1 % block != 0 { return Err("partial_block"); }
    let pixels = prtfault::nonresident_rects_at(&layout, t.base, 0, t.slice, &[span])?;
    Ok(intersections(&pixels, rect))
}

fn intersections(pixels: &[PrtFaultPx], (x,y,r,d): CoverRect) -> (u64, u64, Option<CoverRect>) {
    let (mut shared, mut possible, mut first) = (0u64, 0u64, None);
    for p in pixels {
        shared += u64::from(p.x1 - p.x0) * u64::from(p.y1 - p.y0);
        let q = (x.max(p.x0), y.max(p.y0), r.min(p.x1), d.min(p.y1));
        if q.0 < q.2 && q.1 < q.3 {
            possible += u64::from(q.2 - q.0) * u64::from(q.3 - q.1);
            first.get_or_insert(q);
        }
    }
    (shared, possible, first)
}

// The skipped-store path names the descriptor just after booking the would-write.
pub(in crate::gpu::native_frame) fn storage(cmd: u64, words: &[u32; 8]) {
    PENDING.with(|pending| attach_storage(pending, cmd, words));
    if draw::attachment_loss_enabled() {
        SECOND_PENDING.with(|pending| attach_storage(pending, cmd, words));
    }
}

fn attach_storage(pending: &Cell<Option<(u64, Cut)>>, cmd: u64, words: &[u32; 8]) {
    let Some((key, mut cut)) = pending.get() else { return };
    if cmd != key || cut.ran || cut.storage.is_some() { return; }
    let t = Tsharp::decode(words);
    if t.base == cut.writer && cut.extent == Some((view_range(&t).0, view_range(&t).1, texture_layers(words))) {
        cut.storage = Some(t);
        pending.set(Some((key, cut)));
    }
}

fn take_cut(pending: &Cell<Option<(u64, Cut)>>, cmd: u64) -> Option<Cut> {
    pending.take().filter(|(key, _)| *key == cmd).map(|(_, cut)| cut)
}

fn take(cmd: u64) -> Option<Cut> {
    PENDING.with(|pending| take_cut(pending, cmd))
}

fn changed(sample: Sample) -> bool {
    PREVIOUS.replace(Some(sample)) != Some(sample)
}

pub(in crate::gpu::native_frame) fn finish(at: At, regs: Option<&Regs>, dispatch: Option<compute::DispatchPacket>, program: u64, skipped: bool,
    why: &'static str, first: Option<First>, read: Option<Read>, argument_source: impl Fn() -> String) {
    if refused_span_origin_target().is_some() && !REFUSED_SPAN_REPORTED.load(Relaxed)
        && let Some(origin) = REFUSED_SPAN_ORIGIN.with(|pending| RefusedSpanOrigin::take(pending, at.cmd()))
        && !REFUSED_SPAN_REPORTED.swap(true, Relaxed)
    {
        let RefusedSpanOrigin { span, cell, prior, .. } = origin;
        let kind = if regs.is_some() { "draw" } else { "dispatch" };
        let result = if skipped { why } else { "recorded" };
        let register_color_candidate = regs.and_then(|r| color(r, span.base));
        crate::info!("NFRAME LIVE attachment_probe refused_span_origin cmd={} {kind} queue={:#x} submit={} packet={:#x} program={program:#x} dispatch={dispatch:?} result={result} first={first:x?} read={read:x?} span={span:x?} cell={cell:?} prior={prior:x?} register_color_candidate={register_color_candidate:?}",
            compute::cmd_name(at.cmd()), at.queue, at.submit, at.packet);
    }
    if let Some(cut) = take(at.cmd()) {
        report(cut, at, regs, dispatch, program, skipped, why, first, read, None, &argument_source);
    }
    if draw::attachment_loss_enabled()
        && let Some(cut) = SECOND_PENDING.with(|pending| take_cut(pending, at.cmd()))
        && let Some(window) = draw::attachment_loss_window(cut.victim.0, at.cmd())
        && SECOND_SOURCE.take(window, cut.full)
    {
        report(cut, at, regs, dispatch, program, skipped, why, first, read, Some(window), &argument_source);
    }
}

fn report(cut: Cut, at: At, regs: Option<&Regs>, dispatch: Option<compute::DispatchPacket>, program: u64, skipped: bool,
    why: &'static str, first: Option<First>, read: Option<Read>, second: Option<usize>, argument_source: &dyn Fn() -> String) {
    let result = if skipped { why } else { "recorded" };
    let cb = regs.and_then(|r| color(r, cut.writer));
    if second.is_none() {
        if !changed(Sample(cut, cb, dispatch, program, result, read, first.map(|f| (f.name, f.span)))) { return; }
        // The primary keeps its separate recorded-loss and other-transition limits.
        if !draw::attachment_probe(cut.victim.0, if cut.recorded { &LOSS } else { &OTHER }) { return; }
        if let (Some(t), Some(sample)) = (cut.storage, STORAGE.take()) {
            storage_report(at.cmd(), cut, t, sample);
        }
    }
    let label = if second.is_some() { "attachment_probe secondary source" } else { "attachment_probe source" };
    let storage_bytes = cut.storage.filter(|t| t.ty != 10).map(|t| texture_write_bytes(&t.raw));
    let range = cb.map(|(_, _, t, _)| target_bytes(&t, false));
    let overlap = cb.map(|(_, _, t, rect)| projection(t, rect, cut.span));
    let kind = if regs.is_some() { "draw" } else { "dispatch" };
    let args_source = argument_source();
    crate::info!("NFRAME LIVE {label} cmd={} {kind} submit={} packet={:#x} program={program:#x} dispatch={dispatch:?} result={result} first={first:x?} read={read:x?} victim={:x?} writer={:#x} span={:x?} cut={cut:?} storage_bytes={storage_bytes:x?} color_slot_mask_spec_scissor={cb:?} target_bytes={range:x?} shared_pixels_scissored_first={overlap:?}{args_source}",
        compute::cmd_name(at.cmd()), at.submit, at.packet, cut.victim, cut.writer, cut.span);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn alias_probe_storage_requires_complete_mappings_and_compares_physical_bytes() {
        let run = |guest, physical| crate::mem::BackingRun {
            guest, writer_protected: true,
            backing: crate::mem::DirectBacking { physical, len: 16, lifetime: 1, exposure: 0 },
        };
        let span = (32, 64);
        let data = physical_runs(span, &[run(32, 256), run(48, 512)]);
        let partner = physical_runs((96, 112), &[run(96, 527)]);
        let dcc = physical_runs((112, 128), &[run(112, 528)]);
        assert_eq!(compare_maps(data.as_deref(), partner.as_deref()), "overlap");
        assert_eq!(compare_maps(data.as_deref(), dcc.as_deref()), "disjoint");
        for runs in [vec![], vec![run(32, 0)], vec![run(32, 0), run(49, 0)],
            vec![run(32, 0), run(47, 0)], vec![run(32, u64::MAX), run(48, 0)]] {
            assert_eq!(compare_maps(data.as_deref(), physical_runs(span, &runs).as_deref()), "unknown");
        }
    }

    fn target() -> TargetSpec {
        TargetSpec { base: 0x8000000, format: vk::Format::R16G16B16A16_SFLOAT,
            width: 2560, height: 1440, layers: 1, slice: 0, slice_count: 1, sw_mode: 27,
            compressed: true, stencil: false, stencil_base: 0, stencil_tiled: false,
            stencil_sw_mode: 0, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain, conv: DepthConv::Exact }
    }

    #[test]
    fn alias_probe_projects_guest_blocks_through_the_asked_shape_and_scissor() {
        let t = target();
        let span = (t.base + 270 * 65536, t.base + 405 * 65536);
        let all = (0, 0, t.width, t.height);
        let (shared, possible, first) = projection(t, all, span).unwrap();
        assert_eq!((shared, possible), (135 * 65536 / 8, 135 * 65536 / 8));
        let (x, y, _, _) = first.unwrap();
        assert_eq!(projection(t, (x,y,x+1,y+1), span).unwrap().1, 1);
        // These 128x64 tiles are 20 across. Tile 270 starts half-way along
        // row 13. The first rectangle is sorted by x, so it can start lower.
        let top = 13 * 64;
        assert_eq!(projection(t, (0, 0, t.width, top), span).unwrap(), (shared, 0, None));
        assert_eq!(projection(t, (0, 0, t.width, top + 64), span).unwrap(),
            (shared, 1280 * 64, Some((1280, top, 2560, top + 64))));
        let small = TargetSpec { width: 64, height: 64, ..t };
        assert_eq!(projection(small, all, span).unwrap(), (0, 0, None));
        assert_eq!(projection(t, all, (span.0+1, span.1)), Err("partial_block"));
        assert_eq!(projection(TargetSpec { samples: 4, ..t }, all, span), Err("unsupported_view"));
    }

    #[test]
    fn refused_span_origin_matches_exact_queue_command_and_keeps_first_full_cell() {
        let pending = Cell::new(None);
        let a = At { queue: 1, seq: 97, packet: 0x110, submit: 9 };
        let b = At { queue: 2, ..a };
        let next = At { seq: 98, ..a };
        let span = Span { base: 0x1000, lo: 1, hi: 2, first: 3, count: 2 };
        let first = RefusedSpanOrigin { cmd: a.cmd(), span, cell: (1, 3), prior: Some(a) };
        let other_cell = RefusedSpanOrigin { cell: (1, 4), ..first };

        first.capture(&pending);
        other_cell.capture(&pending);
        assert_eq!(RefusedSpanOrigin::take(&pending, a.cmd()), Some(first));
        assert_eq!(RefusedSpanOrigin::take(&pending, a.cmd()), None);

        first.capture(&pending);
        assert_eq!(RefusedSpanOrigin::take(&pending, b.cmd()), None);
        assert_eq!(RefusedSpanOrigin::take(&pending, a.cmd()), None);
        first.capture(&pending);
        let newer = RefusedSpanOrigin { cmd: next.cmd(), ..other_cell };
        newer.capture(&pending);
        assert_eq!(RefusedSpanOrigin::take(&pending, next.cmd()), Some(newer));

        assert_eq!(refused_span_origin_base("0x1000"), Some(0x1000));
        assert_eq!(refused_span_origin_base("1000"), Some(0x1000));
        assert_eq!(refused_span_origin_base("0"), None);
        assert_eq!(refused_span_origin_base("17..91"), None);
    }

    #[test]
    fn alias_probe_pairs_one_queue_command_and_keeps_a_changed_writer() {
        let t = target();
        let a = At { queue: 1, seq: 17, packet: 0, submit: 1 };
        let b = At { queue: 2, ..a };
        let cut = Cut { victim: (t.base+65536, 0, 0), span: (t.base+65536, t.base+131072),
            recorded: true, full: true, writer: t.base, extent: Some((0,0,(0,1))),
            ran: false, whole: false, path: "direct", held_range: None, compressed: true, storage: None,
            held: Family { width: t.width, height: t.height, format: t.format, levels: t.levels,
                sw_mode: t.sw_mode, samples: 1, repack: false, volume_depth: None } };
        PENDING.set(Some((a.cmd(), cut)));
        let touch = Cut { victim: (cut.victim.0, 0, 1), full: false, ..cut };
        SECOND_PENDING.with(|pending| {
            keep_cut(pending, a.cmd(), touch, true);
            keep_cut(pending, a.cmd(), cut, true);
            keep_cut(pending, a.cmd(), touch, true);
            assert_eq!(take_cut(pending, a.cmd()), Some(cut));
            assert_eq!(take_cut(pending, a.cmd()), None);
        });
        assert_eq!(take(a.cmd()), Some(cut));
        PENDING.set(Some((a.cmd(), cut)));
        assert_eq!(take(b.cmd()), None);
        assert_eq!(take(a.cmd()), None);
        PENDING.set(Some((a.cmd(), cut)));
        assert_eq!(take(a.cmd()), Some(cut));
        assert_eq!(take(a.cmd()), None);
        PREVIOUS.set(None);
        let mut sample = Sample(cut, None, None, 0, "refused", None, None);
        assert!(changed(sample));
        assert!(!changed(sample));
        sample.0.ran = true;
        assert!(changed(sample));
        sample.1 = Some((0, 15, t, (0,0,4,4)));
        assert!(changed(sample));
        assert!(!changed(sample));
    }
}
