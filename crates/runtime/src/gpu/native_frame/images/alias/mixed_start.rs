//! Reconstruct a new colour attachment from saved texels and newer proven writes.
//! Saved texels are tiled into private scratch, never into guest memory. The
//! recorded arena ranges seed the current windows, including image padding.
//! Newer held images scatter their texels over those windows before the combined
//! bytes are detiled and copied into the new attachment.

use super::super::ledger::{ColorStore, homes::{Home, WriteHomes}};
use super::super::upload::{Region, saved_kind_ok, saved_texels_fit, upload_saved_layers};
use crate::gpu::native_frame::images::*;
use crate::gpu::native_frame::{gpudetile, memstat};

#[path = "mixed_start/ordered.rs"]
mod ordered;
#[path = "mixed_start/volume.rs"]
mod volume;
pub(in crate::gpu::native_frame::images) use ordered::OrderedAliasTransfer;

#[derive(Debug, PartialEq, Eq)]
pub(super) struct MixedStart {
    // Guest address intervals, half open. A saved texel must be placed using the
    // target layout, never by indexing packed texels with these byte offsets.
    pub(super) saved: Vec<(u64, u64)>,
    pub(super) current: Vec<(u64, u64)>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stop {
    Check(&'static str),
    Range(&'static str, u64, u64),
    Writer { check: &'static str, span: (u64, u64), home: Home, stamp: u64 },
    Coverage { buffer: Option<(u64, u64)>, homes: Option<(u64, u64)> },
    Unplaced(u64),
}

fn append(spans: &mut Vec<(u64, u64)>, a: u64, b: u64) {
    if let Some(last) = spans.last_mut() {
        if last.1 == a {
            last.1 = b;
            return;
        }
    }
    spans.push((a, b));
}

/// The caller supplies the same full-format and layout check as the normal
/// saved upload. Ineligible sessions and live workloads have no saved record.
/// Per new image only, never a per-frame search.
fn from_snapshot<'a>(
    arena: &'a dyn Arena, range: GuestRange, homes: &WriteHomes,
    fits: impl Fn(&SavedTexels) -> bool,
    readable: impl FnMut(u64, u64, Home, u64) -> Result<(), &'static str>,
) -> Result<(&'a SavedTexels, MixedStart), Stop> {
    let saved = arena.gpu_image_where(range.base, &fits).ok_or(Stop::Check("matching saved texels absent"))?;
    if saved.base != range.base {
        return Err(Stop::Check("saved base differs"));
    }
    if arena.gpu_image_dirty(range) {
        return Err(Stop::Check("carried data supersedes the snapshot"));
    }
    if arena.non_resident(range) {
        return Err(Stop::Check("non-resident bytes"));
    }
    if arena.unordered_sparse_map(range, false) {
        return Err(Stop::Check("unordered sparse mapping"));
    }
    let mut conflict = false;
    arena.gpu_plane_records(range.base, &mut |t, _| {
        if !std::ptr::eq(t, saved) && fits(t)
            && (t.base != saved.base || t.levels != saved.levels || t.layers != saved.layers
                || t.depth != saved.depth || t.data != saved.data) {
            conflict = true;
        }
    });
    let written = arena.gpu_written_newer_pieces(range, 0).ok_or(Stop::Check("unordered buffer write"))?;
    let mixed = plan_checked(range.base, range.len, homes, &written, !conflict, readable)?;
    for &(start, stop) in &mixed.saved {
        let r = GuestRange { base: start, len: stop - start };
        if arena.save_hole_matching(r, &|kind, at| at != saved.base || !saved_kind_ok(Some(kind), &["target_contents"])).is_some() {
            return Err(Stop::Range("other save hole in saved interval", start, stop));
        }
    }
    for &(start, stop) in &mixed.current {
        let r = GuestRange { base: start, len: stop - start };
        if arena.save_hole_matching(r, &|kind, _| !saved_kind_ok(Some(kind), &["target_contents"])).is_some() {
            return Err(Stop::Range("other save hole in current interval", start, stop));
        }
    }
    Ok((saved, mixed))
}

/// Only for a matching, valid frame-start capture. `written` is the set of
/// ordered GPU writes within this cell from Arena::gpu_written_newer_pieces(range, 0).
/// Missing order evidence must stop the plan before invoking this function.
/// `readable` verifies each latest writer against the held image and its
/// write-back checks (or a current, resident arena range for Home::Arena).
/// In particular an image write alone cannot supply padding its layout skips.
/// Requiring the full current span to *also* have recorded buffer writes
/// preserves that backing. Whole-record and whole-current use their usual paths.
#[cfg(test)]
fn plan(
    base: u64, len: u64, homes: &WriteHomes, written: &[(u64, u64)],
    valid_start: bool, mut readable: impl FnMut(u64, u64, Home, u64) -> bool,
) -> Option<MixedStart> {
    plan_checked(base, len, homes, written, valid_start, |a, b, h, s| {
        readable(a, b, h, s).then_some(()).ok_or("source was not proved")
    }).ok()
}

fn plan_checked(
    base: u64, len: u64, homes: &WriteHomes, written: &[(u64, u64)],
    valid_start: bool, mut readable: impl FnMut(u64, u64, Home, u64) -> Result<(), &'static str>,
) -> Result<MixedStart, Stop> {
    if !valid_start {
        return Err(Stop::Check("conflicting saved texels"));
    }
    if len == 0 || written.is_empty() {
        return Err(Stop::Check("no recorded buffer backing"));
    }
    if homes.unplaced != 0 {
        return Err(Stop::Unplaced(homes.unplaced));
    }
    let end = base.checked_add(len).ok_or(Stop::Check("guest range overflow"))?;
    let mut backing = Vec::new();
    let mut last = base;
    for &(a, b) in written {
        if a < last || a >= b || b > end {
            return Err(Stop::Range("invalid buffer interval", a, b));
        }
        append(&mut backing, a, b);
        last = b;
    }
    let mut result = MixedStart { saved: Vec::new(), current: Vec::new() };
    let mut cursor = base;
    for (a, b, home, stamp) in homes.pieces(base, end) {
        let checked = match home {
            Home::Unknown(why) => Err(why),
            _ if stamp == 0 => Err("unstamped home"),
            _ => readable(a, b, home, stamp),
        };
        if let Err(check) = checked {
            return Err(Stop::Writer { check, span: (a, b), home, stamp });
        }
        if a > cursor {
            result.saved.push((cursor, a));
        }
        append(&mut result.current, a, b);
        cursor = b;
    }
    if cursor < end {
        result.saved.push((cursor, end));
    }
    if result.current != backing {
        let i = (0..backing.len().max(result.current.len()))
            .find(|&i| backing.get(i) != result.current.get(i)).unwrap();
        return Err(Stop::Coverage { buffer: backing.get(i).copied(), homes: result.current.get(i).copied() });
    }
    if result.saved.is_empty() {
        return Err(Stop::Check("no saved interval needed"));
    }
    Ok(result)
}

fn first_gap(lo: u64, hi: u64, parts: impl Iterator<Item = (u64, u64)>) -> Option<(u64, u64)> {
    let mut at = lo;
    for (a, b) in parts {
        if at < a { return Some((at, a)); }
        at = b;
    }
    (at < hi).then_some((at, hi))
}

/// Dump evidence only. A recorded buffer span can predate a depth write.
/// Report the first missing range in each independent record, even if a
/// different part of the colour image stops the upload first.
fn trace_backing(arena: &dyn Arena, homes: &WriteHomes, lo: u64, hi: u64) -> String {
    let r = GuestRange { base: lo, len: hi - lo };
    let buffer = match arena.gpu_written_newer_pieces(r, 0) {
        None => "unordered".to_string(),
        Some(parts) => match first_gap(lo, hi, parts.into_iter()) {
            Some((a, b)) => format!("gap {a:#x}..{b:#x}"),
            None => "full".to_string(),
        },
    };
    let parts = homes.pieces(lo, hi);
    let gap = first_gap(lo, hi, parts.iter().map(|&(a, b, _, _)| (a, b)));
    let owner = match parts.into_iter().find(|&(_, _, h, stamp)| h != Home::Arena || stamp == 0) {
        Some((a, b, home, stamp)) => {
            let span = GuestRange { base: a, len: b - a };
            let newer = match arena.gpu_written_newer_pieces(span, stamp) {
                None => "unordered".to_string(),
                Some(v) => format!("{:x?}", v.first()),
            };
            format!("{home:x?} {a:#x}..{b:#x} stamp {stamp} first newer buffer {newer}")
        }
        None => "none".to_string(),
    };
    format!("{lo:#x}..{hi:#x} buffer {buffer} first home gap {gap:x?} first non-arena or unstamped {owner}")
}

/// A proved colour source cell, with only the bytes it still owns.
struct WriterCell {
    image: vk::Image,
    layout: NativeLayout,
    layer_base: u64,
    windows: Vec<(u64, u64)>,
}

#[derive(Debug)]
struct Tile {
    packed: u64,
    guest: u64,
    words: [u32; 28],
}

fn copy_region(r: Region) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(r.buffer_offset)
        .image_subresource(vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR).mip_level(r.mip).base_array_layer(r.layer).layer_count(1))
        .image_extent(vk::Extent3D { width: r.width, height: r.height, depth: r.depth })
}

#[derive(Debug, Default)]
struct Transfer {
    image: vk::Image,
    saved: Vec<u8>,
    saved_tiles: Vec<Tile>,
    arena_copies: BTreeMap<vk::Buffer, Vec<vk::BufferCopy>>,
    arena_reads: Vec<BufRef>,
    arena_fills: Vec<(u64, u64, u32)>,
    sources: BTreeMap<vk::Image, Vec<vk::BufferImageCopy>>,
    source_tiles: Vec<Tile>,
    finish_tiles: Vec<Tile>,
    finish_copies: Vec<vk::BufferImageCopy>,
    guest_len: u64,
    packed_len: u64,
}

/// The exact, single-sample colour shape of `e` the same kernels can write and read, or the first clause it misses.
/// Compression is not a clause of the shape: `transfer_layout` refuses it, the ordered target decides it by its metadata.
fn plain_layout(e: &Entry) -> Result<&NativeLayout, &'static str> {
    let layout = e.layout.as_ref().map_err(|_| "target_layout_absent")?;
    let bytes = format_table::aspect_bytes(e.format, vk::ImageAspectFlags::COLOR).ok_or("target_format")?;
    if e.aspect != vk::ImageAspectFlags::COLOR || e.samples != 1 {
        return Err("target_aspect_samples");
    }
    if e.volume != layout.thick.is_some() || (e.volume && (e.layers != 1 || e.levels != 1
        || volume::shape(layout) != Some((e.width, e.height, e.depth)))) {
        return Err("target_volume_layout");
    }
    if e.sparse.is_some() && e.dense.is_some() {
        return Err("target_ambiguous_backing");
    }
    if !e.device_value.is_empty() && e.sparse.is_none() && e.dense.is_none() {
        return Err("target_device_runs");
    }
    if layout.msaa.is_some() || layout.repack {
        return Err("target_layout_kind");
    }
    if u64::from(bytes) != 1u64 << layout.elem_log2 || layout.mips.len() != e.levels as usize {
        return Err("target_texel_or_levels");
    }
    if layout.slice_size == 0 || e.slice != Some(layout.slice_size) {
        return Err("target_slice");
    }
    Ok(layout)
}

/// An exact, single-sample colour layout the same kernels can write and read, over bytes that are texels.
fn transfer_layout(e: &Entry) -> Option<&NativeLayout> {
    plain_layout(e).ok().filter(|_| !e.volume && !e.compressed() && e.sparse.is_none() && e.dense.is_none())
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// An exact, recorded alias write has already cut the homes table. Before
    /// revoking the entire partner cell, preserve proof only if its surviving
    /// texels are still in this physical image. Never infer bytes from a dropped
    /// row alone. Padding still comes from the separately proved arena backing.
    pub(super) fn split_owner_before_cut(&self, key: (u64, u32, u32), writer: u64) -> Option<(vk::Image, u64)> {
        if !D::SAVED_REPLAY { return None; }
        let (base, level, layer) = key;
        let ledger = &self.contents.ledger;
        if !ledger.recorded.contains(&key) || ledger.pending_color_store(key) {
            return None;
        }
        let e = self.active.surfaces.get(&base)?;
        if e.stale || e.incomplete || e.prior_shape_wrote || transfer_layout(e).is_none() {
            return None;
        }
        let (lo, hi) = e.cell_span(level, layer)?;
        let mine = Home::Cell { base, level, layer };
        let mut stamp = None;
        let mut cut = false;
        for (a, b, home, s) in ledger.homes.pieces(lo, hi) {
            if home == mine {
                if s == 0 || stamp.is_some_and(|old| old != s)
                    || !self.writer_cell_holds_piece(base, e, level, layer, (a, b)) {
                    return None;
                }
                stamp = Some(s);
            } else if matches!(home, Home::Cell { base: other, .. } if other == writer) {
                cut = true;
            }
        }
        cut.then_some((e.image, stamp?))
    }

    /// The existing image dump opts into tracing only targets that named missing initial bytes.
    pub(in crate::gpu::native_frame::images) fn trace_mixed_start_of(&self, base: u64) -> bool {
        self.contents.ledger.log_on && self.active.surfaces.get(&base).is_some_and(|e| {
            e.made == Made::Color && e.pending.iter().any(|why| matches!(why.as_str(), hole::READ_BEFORE_WRITE | name::TARGET_HTILE))
        })
    }

    /// The save names HTILE by address only. A matching active or parked depth
    /// layout gives a candidate extent, never authority to read those bytes.
    /// Run before the ordinary admission gates so even a whole alias mark is visible.
    pub(in crate::gpu::native_frame::images) fn trace_mixed_htile(&mut self, base: u64, arena: &dyn Arena) {
        let Some(dst) = self.active.surfaces.get(&base) else { return };
        if dst.made != Made::Color || !dst.pending.iter().any(|why| why == name::TARGET_HTILE) {
            return;
        }
        let Some((lo, len)) = dst.range else { return };
        let hi = lo.saturating_add(len);
        let range = GuestRange { base: lo, len };
        let marker = std::cell::Cell::new(None);
        let _ = arena.save_hole_matching(range, &|kind, at| {
            if kind != name::TARGET_HTILE { return false; }
            marker.set(Some(at));
            true
        });
        let homes = &self.contents.ledger.homes;
        let void = self.refills.voided.pieces(lo, hi).first().copied();
        let mut report = format!("mixed start HTILE: first marker {:x?} first skipped {void:x?} unplaced {} destination {}",
            marker.get(), homes.unplaced, trace_backing(arena, homes, lo, hi));
        let active = self.active.surfaces.iter().map(|(&b, e)| (b, e, None));
        let parked = self.contents.parked.iter().flat_map(|(&b, list)| list.iter().map(move |p| (b, &p.e, Some(p))));
        let mut matches = Vec::new();
        for (writer, e, parked) in active.chain(parked) {
            let Some(d) = e.depth_layout else { continue };
            let Some(m) = d.htile_range() else { continue };
            let (a, b) = (lo.max(m.base), hi.min(m.base.saturating_add(m.len)));
            if a >= b { continue; }
            let mut info = format!("depth {writer:#x} parked {} shadowed {} HTILE {}",
                parked.is_some(), parked.is_some_and(|p| p.shadowed), trace_backing(arena, homes, a, b));
            if let Some(plane) = d.depth && let Some((first, end)) = plane.layers_meeting(range)
                && let Some(data) = plane.layers_range(first, end - first) {
                let key = (writer, 0, first);
                let (recorded, refused) = match parked {
                    Some(p) => (p.rows.recorded.contains(&key), p.rows.refused.contains(&key)),
                    None => (self.contents.ledger.recorded.contains(&key), self.contents.ledger.refused.contains(&key)),
                };
                info.push_str(&format!(" depth layers {first}..{end} first recorded {recorded} refused {refused} data {}",
                    trace_backing(arena, homes, lo.max(data.base), hi.min(data.base.saturating_add(data.len)))));
            }
            matches.push(info);
        }
        matches.sort_unstable();
        report.push_str(&format!(" overlapping layouts {} {}", matches.len(), matches.join(" | ")));
        self.contents.ledger.log_removal(base, report);
    }

    fn log_mixed_stop(&mut self, base: u64, stop: Stop, arena: &dyn Arena) {
        let mut context = String::new();
        if let Stop::Writer { home, span: (lo, hi), stamp, .. } = &stop {
            let r = GuestRange { base: *lo, len: *hi - *lo };
            let newer = arena.gpu_written_newer_pieces(r, *stamp);
            let newer_count = newer.as_ref().map(Vec::len);
            let first_newer = newer.as_deref().and_then(|pieces| pieces.first());
            context = format!(" newer buffer piece count {newer_count:?} first {first_newer:x?}");
            let source = match *home {
                Home::Cell { base, level, layer } => Some((base, Some((level, layer)))),
                Home::Surface { base } => Some((base, None)),
                _ => None,
            };
            if let Some((writer, cell)) = source {
                if let Some(e) = self.active.surfaces.get(&writer) {
                    let linked = self.aliases.overlap.get(&base).is_some_and(|partners| partners.contains(&writer));
                    context.push_str(&format!(" writer {writer:#x} linked {linked} layout {}", transfer_layout(e).is_some()));
                    let cells = cell.map_or_else(|| e.cells_meeting(&[(*lo, *hi)]).unwrap_or_default(), |c| BTreeSet::from([c]));
                    let pertinent = cells.iter().copied().find(|&(l, y)| {
                        !self.contents.ledger.recorded.contains(&(writer, l, y))
                            || !self.writer_cell_holds_piece(writer, e, l, y, (*lo, *hi))
                            || self.contents.ledger.pending_color_store((writer, l, y))
                    }).or_else(|| cells.iter().next().copied());
                    if let Some((l, y)) = pertinent {
                        let key = (writer, l, y);
                        let ledger = &self.contents.ledger;
                        let contents = ledger.unproven(writer, l, l, (y, 1), e.holes(), e.incomplete);
                        context.push_str(&format!(" level {l} layer {y} recorded {} refused {} covers {} pending_store {} contents {contents:?} owed {}",
                            ledger.recorded.contains(&key), ledger.refused.contains(&key), ledger.cover_full(&key),
                            ledger.pending_color_store(key), self.refill_view_owed(writer, (l, l), (y, 1))));
                    }
                } else {
                    context.push_str(" writer surface absent");
                }
            }
        }
        self.contents.ledger.log_removal(base, format!("mixed start stopped: {stop:x?}{context}"));
    }

    /// Called only on a new, unreshaped allocation. Ineligibility keeps the
    /// original hole. After recording begins, failures propagate to the consumer.
    pub(in crate::gpu::native_frame::images) fn try_mixed_start(&mut self, io: &mut Io<'_>, base: u64) -> Result<bool, &'static str> {
        let trace = self.trace_mixed_start_of(base);
        let work = match self.plan_mixed_start_checked(io.arena, base) {
            Ok(work) => work,
            Err(stop) => {
                if trace {
                    self.log_mixed_stop(base, stop, io.arena);
                }
                return Ok(false);
            }
        };
        if !gpudetile::tile_available() || !gpudetile::available() {
            if trace {
                self.log_mixed_stop(base, Stop::Check("tile or detile kernel unavailable"), io.arena);
            }
            return Ok(false);
        }
        match self.record_mixed_start(io, &work, |_| true) {
            Ok(true) => {}
            Ok(false) => {
                if trace {
                    self.log_mixed_stop(base, Stop::Check("transfer scratch unavailable"), io.arena);
                }
                return Ok(false);
            }
            Err(why) => {
                if trace {
                    self.log_mixed_stop(base, Stop::Check(why), io.arena);
                }
                return Err(why);
            }
        }
        let Some(e) = self.active.surfaces.get_mut(&base) else { return Err(name::IMAGE_MEMORY_WRITE_NOT_APPLIED) };
        e.pending.clear();
        e.created_holes = false;
        e.filled = (0, e.levels - 1);
        let recording = io.rec.recording();
        for r in &work.finish_copies {
            let level = r.image_subresource.mip_level;
            let layer = r.image_subresource.base_array_layer;
            self.contents.ledger.initialize_cell((base, level, layer));
            self.contents.ledger.color_producer(base, (level, level), (layer, 1), ColorStore::Transfer { recording });
        }
        self.stand.epoch += 1;
        if trace {
            self.contents.ledger.log_removal(base, format!("mixed start recorded: {} uploaded cells, {} arena spans, {} writer windows",
                work.finish_copies.len(), work.arena_reads.len(), work.source_tiles.len()));
        }
        Ok(true)
    }

    #[cfg(test)]
    fn plan_mixed_start(&self, arena: &dyn Arena, base: u64) -> Option<Transfer> {
        self.plan_mixed_start_checked(arena, base).ok()
    }

    fn plan_mixed_start_checked(&self, arena: &dyn Arena, base: u64) -> Result<Transfer, Stop> {
        let dst = self.active.surfaces.get(&base).ok_or(Stop::Check("destination absent"))?;
        if dst.made != Made::Color || !dst.created_holes || !matches!(dst.pending.as_slice(), [why] if why == hole::READ_BEFORE_WRITE)
            || dst.stale || dst.incomplete || dst.prior_shape_wrote || !dst.alias_holes.is_empty()
            || !dst.carried.is_empty() || !dst.deferred.is_empty() || dst.levels == 0 || dst.layers == 0
        {
            return Err(Stop::Check("destination state cannot use a frame-start record"));
        }
        if !saved_kind_ok(arena.save_hole_at(base), &["target_contents"]) {
            return Err(Stop::Check("destination save-hole kind requires other proof"));
        }
        let layout = transfer_layout(dst).ok_or(Stop::Check("destination colour layout unavailable"))?;
        let (start, len) = dst.range.ok_or(Stop::Check("destination range absent"))?;
        if start != base || layout.slice_size.checked_mul(u64::from(dst.layers)) != Some(len) {
            return Err(Stop::Range("destination range differs from layout", start, start.saturating_add(len)));
        }
        let packing = Stop::Check("saved image or writer does not fit transfer packing");
        let range = GuestRange { base, len };
        let end = base.checked_add(len).ok_or(Stop::Check("destination range overflow"))?;
        if self.refills.voided.overlaps(base, end) {
            let (a, b) = self.refills.voided.pieces(base, end).into_iter().next().unwrap_or((base, end));
            return Err(Stop::Range("skipped writer over destination", a, b));
        }
        let mut sources: BTreeMap<(u64, u32, u32), WriterCell> = BTreeMap::new();
        let fits = |t: &SavedTexels| {
            t.layers == dst.layers && t.levels == dst.levels
                && saved_texels_fit(t, dst.format, dst.width, dst.height, dst.layers, 1, dst.levels - 1)
        };
        let homes = &self.contents.ledger.homes;
        let (snapshot, mixed) = from_snapshot(arena, range, homes, fits, |lo, hi, home, stamp| {
            match home {
                Home::Arena => Ok(()),
                Home::Cell { base: writer, .. } | Home::Surface { base: writer } => {
                    let r = GuestRange { base: lo, len: hi - lo };
                    if !arena.gpu_written_none_newer(r, stamp) {
                        return Err("buffer writes supersede writer or have unknown order");
                    }
                    self.mixed_source_cells(base, dst, writer, (home, stamp), (lo, hi), &mut sources)
                }
                _ => Err("unsupported writer home"),
            }
        })?;
        let scratch_base = sources.values().map(|s| s.layer_base).min().map_or(base, |a| a.min(base));
        let mut work = Transfer {
            image: dst.image,
            saved: Vec::new(),
            saved_tiles: Vec::new(),
            arena_copies: BTreeMap::new(),
            arena_reads: Vec::new(),
            arena_fills: Vec::new(),
            sources: BTreeMap::new(),
            source_tiles: Vec::new(),
            finish_tiles: Vec::new(),
            finish_copies: Vec::new(),
            guest_len: end.checked_sub(scratch_base).ok_or(Stop::Check("scratch range overflow"))?,
            packed_len: 0,
        };
        let mut regions = Vec::new();
        upload_saved_layers(snapshot, 0..=dst.levels - 1, 0..dst.layers, &mut work.saved, &mut regions);
        if regions.len() as u64 != u64::from(dst.levels) * u64::from(dst.layers) {
            return Err(Stop::Check("saved texel regions do not cover the attachment"));
        }
        let mut finish_len = 0u64;
        for mut r in regions {
            let words = layout.device_words(r.mip as usize, r.layer, 0, layout.slice_size).ok_or(Stop::Check("destination tile words unavailable"))?;
            let guest = base - scratch_base + u64::from(r.layer) * layout.slice_size;
            work.saved_tiles.push(Tile { packed: r.buffer_offset, guest, words });
            work.finish_tiles.push(Tile { packed: finish_len, guest, words });
            r.buffer_offset = finish_len;
            work.finish_copies.push(copy_region(r));
            finish_len = finish_len.checked_add(gpudetile::slot_bytes(words[7])).ok_or(packing)?;
        }
        work.saved.resize(work.saved.len().next_multiple_of(16), 0);
        for (lo, hi) in mixed.current {
            let buf = arena.locate(GuestRange { base: lo, len: hi - lo }).map_err(|why| Stop::Range(why, lo, hi))?;
            work.arena_copies.entry(buf.buffer).or_default().push(vk::BufferCopy { src_offset: buf.offset, dst_offset: lo - scratch_base, size: hi - lo });
            work.arena_reads.push(buf);
        }
        let mut source_len = 0u64;
        for ((_, mip, layer), s) in sources {
            let m = s.layout.mips.get(mip as usize).ok_or(packing)?;
            work.sources.entry(s.image).or_default().push(copy_region(Region {
                mip, layer, buffer_offset: source_len, width: m.texel_w, height: m.texel_h, depth: 1,
            }));
            let mut bytes = 0;
            for (lo, hi) in s.windows {
                let words = s.layout.device_words(mip as usize, layer, lo - s.layer_base, hi - s.layer_base)
                    .ok_or(Stop::Range("writer tile words unavailable", lo, hi))?;
                bytes = gpudetile::slot_bytes(words[7]);
                work.source_tiles.push(Tile { packed: source_len, guest: s.layer_base - scratch_base, words });
            }
            source_len = source_len.checked_add(bytes).ok_or(packing)?;
        }
        work.packed_len = finish_len.max(source_len);
        Ok(work)
    }

    fn mixed_source_cells(
        &self, base: u64, dst: &Entry, writer: u64, (home, stamp): (Home, u64), span: (u64, u64),
        sources: &mut BTreeMap<(u64, u32, u32), WriterCell>,
    ) -> Result<(), &'static str> {
        let e = self.active.surfaces.get(&writer).ok_or("writer surface absent")?;
        let layout = transfer_layout(e).ok_or("writer colour layout unavailable")?;
        let (writer_base, _) = e.range.ok_or("writer range absent")?;
        if writer == base || writer_base != writer || e.stale || e.incomplete || e.prior_shape_wrote {
            return Err("writer is not a complete current shape");
        }
        let dst_cells = dst.cells_meeting(&[span]).ok_or("destination cells cannot be placed")?;
        if !self.creation_piece_for(base, dst, self.transfer_caps(), writer, home, span, &dst_cells, false, Some(stamp)) {
            return Err("alias source ownership not proved");
        }
        let cells = match home {
            Home::Cell { level, layer, .. } => BTreeSet::from([(level, layer)]),
            Home::Surface { .. } => e.cells_meeting(&[span]).ok_or("writer cells cannot be placed")?,
            _ => return Err("unsupported writer home"),
        };
        let mut covered = Vec::new();
        for (mip, layer) in cells {
            let (lo, hi) = e.cell_span(mip, layer).ok_or("writer cell range absent")?;
            let window = (span.0.max(lo), span.1.min(hi));
            if window.0 >= window.1 {
                continue;
            }
            if self.contents.ledger.pending_color_store((writer, mip, layer)) {
                return Err("writer attachment store is still pending");
            }
            let layer_base = u64::from(layer).checked_mul(layout.slice_size).and_then(|off| writer_base.checked_add(off))
                .ok_or("writer layer address overflow")?;
            let source = sources.entry((writer, mip, layer)).or_insert_with(|| WriterCell {
                image: e.image, layout: layout.clone(), layer_base, windows: Vec::new(),
            });
            source.windows.push(window);
            covered.push(window);
        }
        covered.sort_unstable();
        let mut at = span.0;
        for (lo, hi) in covered {
            if lo > at {
                return Err("writer cells leave a gap");
            }
            at = at.max(hi);
        }
        (at == span.1).then_some(()).ok_or("writer cells end before the interval")
    }

    fn record_mixed_start(
        &mut self, io: &mut Io<'_>, work: &Transfer, current: impl FnOnce(&dyn Arena) -> bool,
    ) -> Result<bool, &'static str> {
        let c = self.device();
        let Ok(guest) = stagingpool::take(c, work.guest_len) else { return Ok(false) };
        self.hold_pooled(memstat::Kind::Upload, guest);
        let Ok(packed) = stagingpool::take(c, work.packed_len) else { return Ok(false) };
        self.hold_pooled(memstat::Kind::Upload, packed);
        if guest.addr == 0 || packed.addr == 0 {
            return Ok(false);
        }
        let upload_addr = if work.saved.is_empty() {
            0
        } else {
            let upload_len = work.saved.len() as u64;
            let Ok((upload, memory, mapped)) = c.upload_buffer(upload_len, vk::BufferUsageFlags::STORAGE_BUFFER) else { return Ok(false) };
            self.hold(memstat::Kind::Upload, upload, memory, upload_len);
            let addr = c.buffer_address(upload);
            if addr == 0 {
                return Ok(false);
            }
            unsafe { std::ptr::copy_nonoverlapping(work.saved.as_ptr(), mapped, work.saved.len()) };
            addr
        };
        let scatter = |tiles: &[Tile], from: u64| tiles.iter().map(|t| gpudetile::Job {
            src: from + t.packed, dst: guest.addr + t.guest, words: t.words,
        }).collect::<Vec<_>>();
        let saved = scatter(&work.saved_tiles, upload_addr);
        let sources = scatter(&work.source_tiles, packed.addr);
        let finish: Vec<_> = work.finish_tiles.iter().map(|t| gpudetile::Job {
            src: guest.addr + t.guest, dst: packed.addr + t.packed, words: t.words,
        }).collect();
        for &buf in &work.arena_reads {
            io.rec.buffer_use(buf, Use::TransferSrc);
        }
        for &image in work.sources.keys() {
            io.rec.image_use(image, vk::ImageAspectFlags::COLOR, Use::TransferSrc);
        }
        io.rec.image_use(work.image, vk::ImageAspectFlags::COLOR, Use::TransferDst);
        let cmd = io.rec.cmd();
        if let Some(why) = io.rec.failed().or_else(|| (cmd == vk::CommandBuffer::null()).then_some(name::IMAGE_MEMORY_WRITE_NOT_APPLIED)) {
            return Err(why);
        }
        if !current(io.arena) {
            return Err(name::IMAGE_TWO_HOMES);
        }
        gpudetile::record_tile(cmd, &saved)?;
        unsafe {
            for &(offset, bytes, word) in &work.arena_fills {
                c.device.cmd_fill_buffer(cmd, guest.buffer, offset, bytes, word);
            }
            for (&buffer, copies) in &work.arena_copies {
                c.device.cmd_copy_buffer(cmd, buffer, guest.buffer, copies);
            }
            for (&image, copies) in &work.sources {
                c.device.cmd_copy_image_to_buffer(cmd, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, packed.buffer, copies);
            }
        }
        gpudetile::record_tile(cmd, &sources)?;
        gpudetile::record(cmd, &finish)?;
        unsafe {
            c.device.cmd_copy_buffer_to_image(cmd, packed.buffer, work.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &work.finish_copies);
        }
        if let Some(why) = io.rec.failed() {
            return Err(why);
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu::native_frame::images::tests::refill::{entry, layout_of};
    use crate::gpu::native_frame::issue::arena::{Written, write_stamp};

    const SAVED: [u8; 4] = [0x15, 0x26, 0x37, 0x48];
    const DRAWN: [u8; 4] = [0x21, 0x32, 0x43, 0x54];
    const NEWER: [u8; 4] = [0x5a, 0x6b, 0x7c, 0x8d];

    struct Snapshot {
        prior: SavedTexels,
        w: Arc<Written>,
        backed: GuestRange,
        buffer: vk::Buffer,
    }

    impl Arena for Snapshot {
        fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
            if r.base >= self.backed.base && r.base + r.len <= self.backed.base + self.backed.len {
                Ok(BufRef { buffer: self.buffer, offset: r.base - self.backed.base, len: r.len })
            } else {
                Err(hole::ARENA_GAP)
            }
        }
        fn read(&self, _: GuestRange, _: &mut [u8]) -> Result<(), &'static str> {
            panic!("the mixed upload cannot read source buffer bytes on the CPU")
        }
        fn save_hole(&self, _: GuestRange) -> Option<&str> { None }
        fn gpu_image(&self, base: u64) -> Option<&SavedTexels> {
            (base == self.prior.base).then_some(&self.prior)
        }
        fn gpu_written_none_newer(&self, r: GuestRange, stamp: u64) -> bool {
            self.w.none_newer_than(r.base, r.base + r.len, stamp)
        }
        fn gpu_written_newer_pieces(&self, r: GuestRange, stamp: u64) -> Option<Vec<(u64, u64)>> {
            self.w.newer_pieces(r.base, r.base + r.len, stamp)
        }
    }

    fn fixture() -> (NativeImages, Snapshot, NativeLayout, NativeLayout) {
        let base = 0x1000_0000;
        let dst = layout_of(27, 56, 256, 256, 1, 1);
        let src = layout_of(27, 56, 128, 128, 1, 1);
        assert!(dst.slice_size >= src.slice_size * 3);
        let writer = base + src.slice_size;
        let format = vk::Format::R8G8B8A8_UNORM;
        let mut s = NativeImages::new();
        let arena = Snapshot {
            prior: SavedTexels { base, vkformat: format.as_raw(), width: 256, height: 256, depth: 1, layers: 1, levels: 1,
                data: SAVED.repeat(256 * 256) },
            w: Arc::new(Written::default()),
            backed: GuestRange { base: writer, len: src.slice_size },
            buffer: vk::Buffer::null(),
        };
        s.surf_insert(writer, entry(writer, src.clone(), format, Made::Texture, 1, 1));
        // A raw fill backs the writer's padding. The image's store takes the texels, then a newer raw word takes four bytes back.
        arena.w.add(writer, writer + src.slice_size);
        s.homes_memory_written(arena.backed);
        s.contents.ledger.record_levels(writer, 0, 0, (0, 1));
        s.alias_wrote(writer, Some((0, 0, (0, 1))));
        arena.w.add(writer + 8, writer + 12);
        s.homes_memory_written(GuestRange { base: writer + 8, len: 4 });
        let mut target = entry(base, dst.clone(), format, Made::Color, 1, 1);
        target.created_holes = true;
        target.pending = vec![hole::READ_BEFORE_WRITE.to_string()];
        s.surf_insert(base, target);
        s.link_overlaps(base);
        (s, arena, dst, src)
    }

    fn expected_mixed(arena: &Snapshot, dst: &NativeLayout, src: &NativeLayout) -> Vec<u8> {
        let mut guest = vec![0; dst.slice_size as usize];
        dst.tile_mip(&arena.prior.data, 0, 0, &mut guest).unwrap();
        let at = (arena.backed.base - arena.prior.base) as usize;
        let slice = &mut guest[at..at + src.slice_size as usize];
        src.tile_mip(&DRAWN.repeat(128 * 128), 0, 0, slice).unwrap();
        slice[8..12].copy_from_slice(&NEWER);
        dst.detile_mip(&guest, 0, 0)
    }

    #[test]
    fn mixed_start_keeps_only_the_proved_prefix_of_a_split_layer() {
        let base = 0x1000_0000;
        let layout = layout_of(27, 56, 256, 256, 1, 1);
        let len = layout.slice_size;
        let writer = base + len / 2;
        let cut = base + len;
        let fmt = vk::Format::R8G8B8A8_UNORM;
        type Saved = WithPictures<NoDiag, crate::gpu::native_frame::prtpics::policy::Off>;
        let mut s = NativeImages::<Saved>::with_diagnostics();
        let arena = Snapshot {
            prior: SavedTexels { base, vkformat: fmt.as_raw(), width: 256, height: 256, depth: 1, layers: 1, levels: 1,
                data: SAVED.repeat(256 * 256) },
            w: Arc::new(Written::default()),
            backed: GuestRange { base: writer, len },
            buffer: vk::Buffer::null(),
        };
        arena.w.add(writer, writer + len);
        s.homes_memory_written(arena.backed);
        s.surf_insert(writer, entry(writer, layout.clone(), fmt, Made::Texture, 1, 1));
        s.mark_written_cover_with(writer, 0, 0, (0, 1), Must::Whole, true);
        // The next image touches the suffix only. Its first partial store cannot
        // hand off the whole cell. A subsequent store owes that same suffix.
        let mut next = entry(cut, layout.clone(), fmt, Made::Texture, 1, 1);
        next.created_holes = true;
        s.surf_insert(cut, next);
        s.link_overlaps(cut);
        s.mark_written_cover_with(cut, 0, 0, (0, 1), Must::Nothing, true);
        let key = (writer, 0, 0);
        assert!(!s.contents.ledger.recorded.contains(&key));
        assert!(s.contents.ledger.dropped.contains(&key));
        assert!(!s.contents.ledger.cover_full(&key));
        s.alias_owe(cut, writer, &[(cut, writer + len)], BTreeSet::from([(0, 0)]));
        assert!(s.refill_view_owed(writer, (0, 0), (0, 1)));
        let mut dst = entry(base, layout, fmt, Made::Color, 1, 1);
        dst.created_holes = true;
        dst.pending = vec![hole::READ_BEFORE_WRITE.to_string()];
        s.surf_insert(base, dst);
        s.link_overlaps(base);
        let plan = s.plan_mixed_start(&arena, base).expect("the still-owned prefix can be scattered");
        assert_eq!(plan.source_tiles.len(), 1);
        assert_eq!(&plan.source_tiles[0].words[9..11], &[0, (cut - writer) as u32]);
        assert_eq!(plan.arena_reads[0].len, cut - writer);
        assert!(s.unproven_contents(writer, 0, 0, (0, 1)).is_some(), "an ordinary whole-cell read still fails");
        let owner = s.contents.ledger.split_owners[&key];
        s.contents.ledger.split_owners.insert(key, (owner.0, owner.1 + 1));
        assert!(s.plan_mixed_start(&arena, base).is_none(), "another write stamp cannot inherit this proof");
        s.contents.ledger.split_owners.insert(key, owner);
        s.alias_owe(cut, writer, &[(cut - 4, cut)], BTreeSet::from([(0, 0)]));
        assert!(s.plan_mixed_start(&arena, base).is_none(), "even one owed word in the requested prefix stops it");
        s.contents.ledger.refuse_levels(writer, 0, 0, (0, 1));
        assert!(!s.contents.ledger.split_owners.contains_key(&key));
        s.active.surfaces.clear();
    }

    #[test]
    fn mixed_start_proves_old_texels_new_writes_and_rejects_an_unproven_source() {
        let (mut s, arena, dst, src) = fixture();
        let base = arena.prior.base;
        let work = s.plan_mixed_start(&arena, base).expect("ordered sources");
        assert_eq!(work.arena_reads.len(), 1, "never locate the absent saved prefix");
        assert_eq!(work.arena_reads[0].len, arena.backed.len);
        assert_eq!(work.source_tiles.iter().map(|t| (t.words[9], t.words[10])).collect::<Vec<_>>(),
            [(0, 8), (12, src.slice_size as u32)], "the image cannot replace the newer raw word");
        assert!(expected_mixed(&arena, &dst, &src).chunks_exact(4).any(|p| p == &NEWER));
        s.contents.ledger.unprove_cell(&(arena.backed.base, 0, 0));
        assert!(s.plan_mixed_start(&arena, base).is_none(), "the older fill cannot replace a cell with lost proof");
        s.contents.ledger.homes.put(arena.backed.base, arena.backed.base + 4, Home::Unknown(hole::READ_BEFORE_WRITE), write_stamp());
        assert!(s.plan_mixed_start(&arena, base).is_none());
        s.active.surfaces.clear();
    }

    #[test]
    #[ignore = "requires Vulkan buffer addresses and the device tile and detile kernels"]
    fn mixed_start_device_preserves_alpha_and_the_newer_buffer_word() {
        use crate::gpu::native_frame::issue::barrier::VkRecorder;

        struct Sink;
        impl crate::gpu::native_frame::issue::seam::HoleSink for Sink {
            fn hole(&mut self, h: Hole) { panic!("unexpected mixed upload hole {}", h.name); }
        }

        crate::gpu::vk::init().unwrap();
        assert!(gpudetile::available() && gpudetile::tile_available());
        let c = ctx();
        let (mut s, mut arena, dst, src) = fixture();
        let base = arena.prior.base;
        let writer = arena.backed.base;
        let usage = vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let (abuf, amem, mapped) = c.host_buffer(arena.backed.len, usage).unwrap();
        arena.buffer = abuf;
        unsafe {
            std::ptr::write_bytes(mapped, 0, arena.backed.len as usize);
            std::ptr::copy_nonoverlapping(NEWER.as_ptr(), mapped.add(8), NEWER.len());
        }
        let make = |width, height| {
            let info = vk::ImageCreateInfo::default().image_type(vk::ImageType::TYPE_2D)
                .format(vk::Format::R8G8B8A8_UNORM).extent(vk::Extent3D { width, height, depth: 1 })
                .mip_levels(1).array_layers(1).samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL).usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let im = unsafe { c.device.create_image(&info, None) }.unwrap();
            let mem = c.alloc(unsafe { c.device.get_image_memory_requirements(im) }, vk::MemoryPropertyFlags::DEVICE_LOCAL).unwrap();
            unsafe { c.device.bind_image_memory(im, mem, 0) }.unwrap();
            (im, mem)
        };
        let (source, source_mem) = make(128, 128);
        let (target, target_mem) = make(256, 256);
        s.active.surfaces.get_mut(&writer).unwrap().image = source;
        s.active.surfaces.get_mut(&base).unwrap().image = target;
        let source_data = DRAWN.repeat(128 * 128);
        let (staging, staging_mem, input) = c.host_buffer(source_data.len() as u64, usage).unwrap();
        unsafe { std::ptr::copy_nonoverlapping(source_data.as_ptr(), input, source_data.len()) };
        let target_len = arena.prior.data.len();
        let (result, result_mem, output) = c.host_buffer(target_len as u64, usage).unwrap();
        let mut rec = VkRecorder::new(vec![(abuf, writer, arena.backed.len)], arena.w.clone()).unwrap();
        let region = |width, height| [copy_region(Region { mip: 0, layer: 0, buffer_offset: 0, width, height, depth: 1 })];
        rec.image_use(source, vk::ImageAspectFlags::COLOR, Use::TransferDst);
        unsafe { c.device.cmd_copy_buffer_to_image(rec.cmd(), staging, source, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &region(128, 128)) };

        assert!(s.try_mixed_start(&mut Io { arena: &arena, rec: &mut rec, holes: &mut Sink }, base).unwrap());
        assert!(s.contents.ledger.cover_full(&(base, 0, 0)));
        assert!(!s.contents.ledger.is_recorded(base), "initialization is not a game write");
        rec.image_use(target, vk::ImageAspectFlags::COLOR, Use::TransferSrc);
        unsafe { c.device.cmd_copy_image_to_buffer(rec.cmd(), target, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, result, &region(256, 256)) };
        rec.submit_wait().unwrap();
        let expected = expected_mixed(&arena, &dst, &src);
        assert_eq!(unsafe { std::slice::from_raw_parts(output, target_len) }, expected);
        assert_eq!(unsafe { std::slice::from_raw_parts(mapped.add(8), 4) }, NEWER);

        s.active.surfaces.clear();
        s.release_staging();
        unsafe {
            for (image, memory) in [(source, source_mem), (target, target_mem)] {
                c.device.destroy_image(image, None);
                c.device.free_memory(memory, None);
            }
            for (buffer, memory) in [(abuf, amem), (staging, staging_mem), (result, result_mem)] {
                c.device.destroy_buffer(buffer, None);
                c.device.free_memory(memory, None);
            }
        }
    }

    #[test]
    fn mixed_start_last_writer_and_partial_coverage_use_distinct_sources() {
        let mut h = WriteHomes::default();
        let cell = Home::Cell { base: 32, level: 0, layer: 0 };
        h.put(32, 112, Home::Arena, 1);
        h.put(32, 112, cell, 2);
        h.put(48, 56, Home::Arena, 3);
        let mut seen = Vec::new();
        let p = plan(16, 64, &h, &[(32, 80)], true, |a, b, who, stamp| {
            seen.push((a, b, who, stamp));
            true
        }).unwrap();
        assert_eq!(p.saved, [(16, 32)]);
        assert_eq!(p.current, [(32, 80)]);
        assert_eq!(seen, [(32, 48, cell, 2), (48, 56, Home::Arena, 3), (56, 80, cell, 2)]);
    }

    #[test]
    fn mixed_start_htile_trace_distinguishes_full_partial_and_superseded_backing() {
        let (mut s, arena, _, _) = fixture();
        let mut homes = WriteHomes::default();
        arena.w.add(16, 32);
        arena.w.add(36, 64);
        homes.put(16, 32, Home::Arena, write_stamp());
        homes.put(36, 64, Home::Arena, write_stamp());
        let partial = trace_backing(&arena, &homes, 16, 64);
        assert!(partial.contains("buffer gap 0x20..0x24 first home gap Some((20, 24))"), "{partial}");
        arena.w.add(32, 36);
        homes.put(32, 36, Home::Arena, write_stamp());
        let full = trace_backing(&arena, &homes, 16, 64);
        assert!(full.contains("buffer full first home gap None first non-arena or unstamped none"), "{full}");
        homes.put(24, 28, Home::Unknown(name::IMAGE_GUEST_DEPTH_UNSERVED), write_stamp());
        let lost = trace_backing(&arena, &homes, 16, 64);
        assert!(lost.contains("buffer full") && lost.contains(name::IMAGE_GUEST_DEPTH_UNSERVED)
            && lost.contains("0x18..0x1c") && lost.contains("first newer buffer None"), "{lost}");
        arena.w.add_unbounded(20, 24);
        assert!(trace_backing(&arena, &homes, 16, 64).contains("buffer unordered"));
        s.active.surfaces.clear();
    }

    #[test]
    fn mixed_start_htile_trace_does_not_certify_a_missing_layout() {
        let (mut s, arena, _, _) = fixture();
        let base = arena.prior.base;
        s.active.surfaces.get_mut(&base).unwrap().pending = vec![name::TARGET_HTILE.into()];
        assert!(!s.trace_mixed_start_of(base));
        s.contents.ledger.log_on = true;
        assert!(s.trace_mixed_start_of(base));
        s.trace_mixed_htile(base, &arena);
        assert!(s.contents.ledger.removals[&base].iter().any(|l| l.contains("overlapping layouts 0")));
        assert!(s.plan_mixed_start(&arena, base).is_none());
        assert!(s.active.surfaces[&base].created_holes);
        assert_eq!(s.active.surfaces[&base].pending, [name::TARGET_HTILE]);
        s.active.surfaces.clear();
    }

    #[test]
    fn mixed_start_trace_names_the_first_blocked_owner_and_interval() {
        let mut homes = WriteHomes::default();
        let writer = Home::Cell { base: 32, level: 0, layer: 1 };
        homes.put(32, 48, writer, 2);
        homes.put(48, 64, Home::Arena, 3);
        let missing = "alias source ownership not proved";
        let blocked = plan_checked(16, 48, &homes, &[(32, 64)], true, |_, _, home, _| {
            if home == writer { Err(missing) } else { Ok(()) }
        });
        assert_eq!(blocked, Err(Stop::Writer { check: missing, span: (32, 48), home: writer, stamp: 2 }));

        let proved = plan_checked(16, 48, &homes, &[(32, 64)], true, |_, _, _, _| Ok(())).unwrap();
        assert_eq!(proved.saved, [(16, 32)]);
        assert_eq!(proved.current, [(32, 64)]);
    }

    #[test]
    fn mixed_start_disjoint_writes_preserve_all_untouched_intervals() {
        let mut h = WriteHomes::default();
        h.put(24, 32, Home::Arena, 1);
        h.put(48, 56, Home::Arena, 2);
        let p = plan(16, 64, &h, &[(24, 32), (48, 56)], true, |_, _, _, _| true).unwrap();
        assert_eq!(p.saved, [(16, 24), (32, 48), (56, 80)]);
        assert_eq!(p.current, [(24, 32), (48, 56)]);
    }

    #[test]
    fn mixed_start_missing_or_ambiguous_bytes_must_not_fall_back_to_a_saved_value() {
        let mut h = WriteHomes::default();
        h.put(32, 80, Home::Arena, 1);
        let yes = |_: u64, _: u64, _: Home, _: u64| true;
        assert_eq!(plan(16, 64, &h, &[(32, 80)], false, yes), None);
        assert_eq!(plan(16, 64, &h, &[(32, 80)], true, |_, _, _, _| false), None);
        assert_eq!(plan(16, 64, &h, &[(24, 80)], true, yes), None);
        assert_eq!(plan(16, 64, &h, &[(40, 80)], true, yes), None);
        assert_eq!(plan(16, 64, &h, &[], true, yes), None);
        assert_eq!(plan(32, 48, &h, &[(32, 80)], true, yes), None);
        h.put(48, 49, Home::Unknown("skipped"), 2);
        assert_eq!(plan(16, 64, &h, &[(32, 80)], true, yes), None);
        h.put(48, 49, Home::Arena, 0);
        assert_eq!(plan(16, 64, &h, &[(32, 80)], true, yes), None);
    }
}
