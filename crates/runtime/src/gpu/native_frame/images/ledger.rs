use ash::vk::Handle as _;
use rdna::seal::{Evaluation, EvaluationPolicy, Off as SealOff, RowKey};
use super::*;
use super::super::draw;

#[cfg(test)]
mod retained_tests {
    use super::{Arc, Arena, At, GuestRange, ImageStore, Io, NativeImages, NoDiag, Regs, Span, Use, vk};
    use crate::gpu::native_frame::{
        cpu_writes::{capture_cpu_clip, revalidate_cpu_clip},
        issue::{arena::Written, barrier::VkRecorder, seam::{RangeMark, fakes::{HoleList, OneRun}}},
        resource::*,
    };
    use crate::mem::{BackingRun, DirectBacking};
    use std::sync::Mutex;

    struct SavedCpu {
        run: Backing,
        writes: Mutex<Vec<Backing>>,
    }

    impl CpuWriteHistory for SavedCpu {
        fn generation(&self) -> MappingGeneration {
            self.run.mapping()
        }

        fn capture(&self, bytes: GuestRange) -> Result<WriteCursor, &'static str> {
            let run = self.run.clip(bytes)?;
            let watch = self.writes.lock().unwrap().len() as u64;
            Ok(WriteCursor { run: Backing { watch, ..run } })
        }

        fn record(&mut self, _: CpuChange) -> Result<(), &'static str> {
            unreachable!("the fixture feeds its captured writes directly")
        }

        fn since(
            &self, cursor: WriteCursor,
            visit: &mut dyn FnMut(CpuChange) -> Result<(), &'static str>,
        ) -> Result<WriteCursor, &'static str> {
            let writes = self.writes.lock().unwrap();
            for &write in &writes[cursor.run.watch as usize..] {
                if write.overlaps(cursor.run)? {
                    visit(CpuChange::PossiblyWritten(write))?;
                }
            }
            let run = Backing { watch: writes.len() as u64, ..cursor.run };
            Ok(WriteCursor { run })
        }
    }

    fn depth(store: &mut NativeImages, io: &mut Io<'_>, base: u64, layers: u32) -> Region {
        let mut regs = Regs::new();
        for (address, value) in [
            (0x28008, (layers - 1) << 13), (0x2801c, 63 | (63 << 16)),
            (0x28040, 3 | (24 << 4)), (0x28abc, 1 << 18),
            (0x28048, (base >> 8) as u32), (0x28050, (base >> 8) as u32),
        ] {
            regs.ctx[((address - 0x28000) / 4) as usize] = value;
        }
        let surface = store.depth_target(io, &regs).unwrap();
        let entry = &store.active.surfaces[&base];
        let layout = Arc::new(entry.layout.as_ref().unwrap().clone());
        let plane = GuestRange { base, len: layout.slice_size * u64::from(layers) };
        let id = store.resource_history().register(surface.image, None, Arc::new(ImageLayout {
            format: surface.format, aspect: surface.aspect, extent: surface.extent,
            layers, samples: 1, stride: layout.slice_size, layout, plane, metadata: Arc::from([]),
        })).unwrap();
        store.bind_resource_view(id, surface).unwrap();
        Region {
            resource: Resource::Image {
                id, surface, span: Span { base, lo: 0, hi: 0, first: 0, count: layers },
            },
            bytes: plane, rect: None, z: None, samples: None,
        }
    }

    fn record_clear(io: &mut Io<'_>, cell: Region) -> Content {
        let Resource::Image { surface, span, .. } = cell.resource else { unreachable!() };
        let range = vk::ImageSubresourceRange::default().aspect_mask(surface.aspect)
            .base_mip_level(span.lo).level_count(1).base_array_layer(span.first).layer_count(1);
        let value = (span.first + 1) as f32 / 8.0;
        io.rec.image_use(surface.image, surface.image_aspect, Use::TransferDst);
        let cmd = io.rec.cmd();
        io.rec.clear_depth_stencil_image(cmd, surface.image, range, vk::ClearDepthStencilValue {
            depth: value, stencil: 0,
        });
        Content::Clear(ClearValue::Depth(value.to_bits()))
    }

    fn operation(seq: u64) -> Operation {
        Operation {
            at: At { queue: 0, submit: seq, seq, packet: seq },
            batch: Batch { timeline: Timeline::Queue(0), value: seq },
            recording: seq, ordinal: 0,
        }
    }

    fn publish_clear(
        store: &mut NativeImages, io: &mut Io<'_>, cpu: &SavedCpu, cell: Region,
        pieces: &[GuestRange], op: Operation, cuts: &[Invalidation],
    ) -> Vec<VersionId> {
        let cursors = pieces.iter().map(|&bytes| {
            capture_cpu_clip(cpu, cpu.run.clip(bytes).unwrap()).unwrap()
        }).collect::<Vec<_>>();
        let content = record_clear(io, cell);
        io.rec.settle().unwrap();
        let mut writes = pieces.iter().zip(cursors).map(|(&bytes, cursor)| {
            let region = Region { bytes, ..cell };
            RecordedWrite::fixture(
                WriteDeclaration { op, output: 0, usage: Use::TransferDst, reach: cell,
                    load: Coverage::None, overwrite: Coverage::Whole },
                revalidate_cpu_clip(cpu, cursor, bytes).unwrap().run,
                Store { region, overwrite: Coverage::Whole, content, origin: None },
            )
        }).collect();
        let mut ids = Vec::new();
        let history = store.resource_history();
        history.publish(VerifiedWrites::check(&mut writes, |_| unreachable!()).unwrap(), cuts, &mut ids).unwrap();
        history.progress(op.batch, Phase::Completed).unwrap();
        ids
    }

    #[test]
    fn history_retained_depth_array_keeps_exact_backing_and_owner() {
        let _device = crate::mem::test_state::DEVICE.lock();
        crate::gpu::vk::init().expect("Vulkan for the retained depth array fixture");
        let base = 0x1000_0000;
        let arena = OneRun { base, bytes: vec![0; 0x10_0000], save_holes: Vec::new() };
        let mut recorder = VkRecorder::new(Vec::new(), Arc::new(Written::default())).unwrap();
        let mut holes = HoleList::default();
        let mut io = Io { arena: &arena, rec: &mut recorder, holes: &mut holes };
        let mut store = NativeImages::new();
        let array = depth(&mut store, &mut io, base, 4);
        let Resource::Image { id, surface, .. } = array.resource else { unreachable!() };
        let mut cells = Vec::new();
        super::version::visit_image_cells(store.image_content_history().layout(id, surface.aspect).unwrap(),
            array, |cell| { cells.push(cell); Ok(()) }).unwrap();
        let cpu = Arc::new(SavedCpu {
            run: Backing {
                allocation: 1,
                storage: Storage::Direct(BackingRun {
                    guest: base,
                    backing: DirectBacking { physical: base, len: array.bytes.len, lifetime: 1, exposure: 1 },
                    writer_protected: false,
                }),
                mark: RangeMark { touched: 0, image: 0, cp: 0, map: 1, copies: 0 },
                watch: 0,
            },
            writes: Mutex::new(Vec::new()),
        });
        store.bind_resource_cpu_history(cpu.clone());
        let first_half = GuestRange { len: cells[2].bytes.len / 2, ..cells[2].bytes };
        let second_half = GuestRange { base: first_half.base + first_half.len, ..first_half };
        let mut initial = Vec::new();
        for (i, &cell) in cells.iter().enumerate() {
            let halves = [first_half, second_half];
            let pieces = if i == 2 { &halves[..] } else { std::slice::from_ref(&cell.bytes) };
            initial.extend(publish_clear(&mut store, &mut io, &cpu, cell, pieces, operation(i as u64 + 1), &[]));
        }
        store.park_current(base);
        // The old binding's write-attempt rows expire at a flip. The
        // recorded producer receipts still belong to the displaced image.
        store.history_fixture_flip();
        let replacement = depth(&mut store, &mut io, base, 1);
        assert_eq!(store.resource_history().identity(surface), Err("resource_image_inactive"));
        assert_eq!(store.image_content_history().retained_identity(surface), Ok(id));

        let snapshot = |_: &dyn Arena, region: Region| Ok(vec![cpu.capture(region.bytes)?.run]);
        let access = Access::Gpu { op: operation(7), usage: Use::Read };
        let sources = store.retained_image_sources_with(&arena, array, access, Some(&initial), &snapshot).unwrap();
        assert_eq!(sources.iter().map(|s| s.version().unwrap()).collect::<Vec<_>>(), initial);
        assert_eq!(sources[2].region.bytes, first_half);
        assert_eq!(sources[3].region.bytes, second_half);
        assert_eq!(sources[3].writer, Some(operation(3)));
        let too_early = Access::Gpu { op: operation(1), usage: Use::Read };
        assert_eq!(store.retained_image_sources_with(&arena, array, too_early, None, &snapshot),
            Err("resource_writer_after_reader"));
        let side_batch = Batch { timeline: Timeline::GraphicsSide(0), value: 1 };
        let side_read = Access::Gpu { op: Operation { batch: side_batch, ..operation(5) }, usage: Use::Read };
        store.retain_image_sources(&sources[..1], side_read).unwrap();

        let mut cuts = Vec::new();
        {
            let versions = |run, visit: &mut dyn FnMut(&ResourceVersion) -> Result<(), &'static str>| {
                store.contents.ledger.history.visit_backed(run, visit)
            };
            let aliases = NativeImages::<NoDiag>::alias_plan(&snapshot, &versions);
            aliases.lifetime_cuts(&arena, &[replacement], &mut cuts).unwrap();
            assert_eq!(cuts.iter().map(|c| c.previous).collect::<Vec<_>>(), initial[..1]);
        }
        let new = publish_clear(&mut store, &mut io, &cpu, replacement, &[replacement.bytes], operation(6), &cuts);
        let backing = cpu.run.clip(cells[0].bytes).unwrap();
        let retirement = Retirement { run: backing, last_uses: Box::new([]) };
        assert_eq!(store.retire_resource_backing(&retirement), Err("allocation_gpu_use_pending"));
        assert_eq!(store.retained_image_sources_with(&arena, replacement, access, Some(&new), &snapshot).unwrap()[0].version(), Some(new[0]));
        // The current writer exists, but belongs to the replacement image.
        assert_eq!(store.retained_image_sources_with(&arena, cells[0], access, None, &snapshot),
            Err("resource_alias_unproven"));
        store.resource_history().progress(side_batch, Phase::Completed).unwrap();

        cpu.writes.lock().unwrap().push(cpu.run.clip(second_half).unwrap());
        assert_eq!(store.retained_image_sources_with(&arena, cells[2], access, None, &snapshot),
            Err("cpu_write_clip_changed"));
        let history = store.image_content_history();
        let first = sources[2];
        assert!(history.revalidate(first.version().unwrap(), first.region, cpu.capture(first_half).unwrap().run, access).is_ok());
        assert_eq!(store.retained_image_sources_with(&arena, cells[1], access, None, &snapshot).unwrap()[0].version(), Some(initial[1]));
        assert_eq!(store.retained_image_sources_with(&arena, cells[3], access, None, &snapshot).unwrap()[0].version(), Some(initial[4]));

        store.remap_resource_backing(cells[3].bytes, &[cpu.run], &[]).unwrap();
        assert_eq!(store.retained_image_sources_with(&arena, cells[3], access, None, &snapshot), Err("read_before_write"));
        store.retire_resource_image(surface.image);
        assert_eq!(store.image_content_history().retained_identity(surface), Err("resource_image_unknown"));
    }
}

#[path = "alias.rs"]
pub(super) mod alias;
#[path = "cover.rs"]
pub(super) mod cover;
#[path = "attachment.rs"]
pub(super) mod attachment;
mod alias_binding;
pub(super) mod homes;
pub(super) use homes::{Home, WriteHomes, CELL_LIMIT};

#[derive(Default)]
pub(super) struct Contents<D: ImageDiagnostics> {
    /// Images of a base whose memory a later shape took (see [`reshape_of`]): a native engine gives each use of a memory
    /// block its own image.
    pub(super) parked: HashMap<u64, Vec<Parked<D>>>,
    /// Images made larger in layers (`grow`) so far: a fetch that spans one may hold the image it replaced.
    pub(super) grown: u64,
    pub(super) ledger: Ledger<D>,
    /// The frame of a session the store is in (0 for the first).
    pub(super) frame_no: u64,
    /// The surfaces (guest base) a command of an earlier frame wrote, tried to write, or a refused or skipped one would have
    /// written: the save's GPU texels (`Arena::gpu_image`) are not their contents any more.
    pub(super) session_written: BTreeSet<u64>,
    /// The guest memory of those surfaces: another surface that shares it holds what they wrote.
    pub(super) session_written_ranges: RangeSet,
    /// The levels (bit per level; 32 or more is all) of each surface base that a command attempted, recorded or had refused in an earlier frame
    /// of the surface's life: what `refill::heldlevels` calls written. Only added to while a surface holds the base.
    pub(super) written_levels: HashMap<u64, u32>,
    /// The same book kept for the stencil aspect only (fixlive6d, `heldstencil.rs`): the levels of each surface base whose attempted, recorded,
    /// refused or dropped rows may have reached the STENCIL aspect. A subset of `written_levels`; a depth-only write is in the one and not the other.
    pub(super) stencil_levels: HashMap<u64, u32>,
    /// ALIAS-14 f: by (base, image handle) of a parked image, the guest spans of every write seen to shadow it since it was parked (`shadow_parked`:
    /// buffer, CP, DMA, fill, CPU-page, skipped and metadata writes; `park_current`: a later shape's writer), any frame. A restore takes its own bytes only
    /// outside these spans (`parked_tail`). An empty entry means no observed write. A missing entry cannot establish ownership.
    pub(super) parked_shadow: HashMap<(u64, u64), Vec<(u64, u64)>>,
    /// ALIAS-14 f: (base, image handle, cells) of the split cells whose own bytes outside the held range this read wrote back to the arena
    /// (`sync_parked_tail`), taken by the restore (`owe_held_tail`).
    pub(super) tail_synced: Option<(u64, u64, BTreeSet<(u32, u32)>)>,
    /// Tail write-backs recorded and refused, and the latest refusal's name.
    pub(super) tail_sync: [u64; 2],
    pub(super) tail_why: Option<&'static str>,
}

/// Adds `spans` (`[lo, hi)`) to the shadow book of one parked image (`Contents::parked_shadow`): past 64 spans the book keeps their hull (more
/// bytes, never fewer). Cost: one lookup and the push.
pub(super) fn note_shadow(book: &mut HashMap<(u64, u64), Vec<(u64, u64)>>, key: (u64, u64), spans: &[(u64, u64)]) {
    let v = book.entry(key).or_default();
    v.extend(spans.iter().copied().filter(|&(a, b)| a < b));
    if v.len() > 64 {
        let hull = (v.iter().map(|s| s.0).min().unwrap_or(0), v.iter().map(|s| s.1).max().unwrap_or(u64::MAX));
        *v = vec![hull];
    }
}

thread_local! {
    // Buffer readers do not set the shared image ledger's command. A different queue may own its last value.
    static SYNC_READER: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

pub(in crate::gpu::native_frame) fn with_sync_reader<T>(cmd: u64, work: impl FnOnce() -> T) -> T {
    struct Restore(Option<u64>);
    impl Drop for Restore {
        fn drop(&mut self) { SYNC_READER.set(self.0); }
    }
    let _restore = Restore(SYNC_READER.replace(Some(cmd)));
    work()
}

static HOME_REPORTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn trace_homes() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DS_LIVE_PRESENT_TRACE").as_deref() == Ok("1"))
        && HOME_REPORTS.load(std::sync::atomic::Ordering::Relaxed) < 96
}

impl<D: ImageDiagnostics> Ledger<D> {
    pub(super) fn home_trace_active(&self) -> bool { self.track && trace_homes() }
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// One plain line when a buffer reader's bytes are refused as `image_guest_bytes_compressed`, naming the address, the reader and which of the
    /// two cases fired: `auxiliary_meeting` (the read covers metadata words no ordered game write supplied) or `uncovered_name` (the save holds a
    /// DCC or HTILE hole at an address no surface of the store covers). Once per case and address, 48 lines in all. No behaviour change.
    pub(super) fn note_guest_compressed(&self, case: &'static str, at: u64, read: Option<GuestRange>) {
        static SEEN: parking_lot::Mutex<Vec<(&'static str, u64)>> = parking_lot::Mutex::new(Vec::new());
        {
            let mut seen = SEEN.lock();
            if seen.len() >= 48 || seen.contains(&(case, at)) { return; }
            seen.push((case, at));
        }
        let cmd = super::compute::cmd_name(SYNC_READER.get().unwrap_or(self.contents.ledger.cmd));
        match read {
            Some(r) => crate::info!("NFRAME LIVE guest_bytes_compressed case={case} at={at:#x} read={:#x}+{:#x} reader={cmd}", r.base, r.len),
            None => crate::info!("NFRAME LIVE guest_bytes_compressed case={case} at={at:#x} reader={cmd}"),
        }
    }

    /// Observe the existing refusal under the image lock. No arena queries here: live reads can prune pending writes.
    #[cold]
    pub(super) fn trace_home_conflict(&self, site: &'static str, target: Option<u64>, request: (u64, u64),
        owner: u64, held: (u64, u64), layer: Option<u32>, stamp: Option<u64>) {
        let l = &self.contents.ledger;
        if !l.track || !trace_homes() || HOME_REPORTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 96 { return; }
        let (a, b) = (request.0.max(held.0), request.1.min(held.1));
        if a >= b { return; }
        let cmd = super::compute::cmd_name(SYNC_READER.get().unwrap_or(l.cmd));
        let e = self.active.surfaces.get(&owner);
        let shape = e.map(|e| (e.width, e.height, e.format, e.levels, e.layers, e.samples, e.sw_mode, e.native_made, e.saved_gpu));
        let bound = e.and_then(|e| e.bound_writer).map(|(frame, seq)| (frame, super::compute::cmd_name(seq)));
        let writer = stamp.and_then(|s| l.home_writes.as_ref()?.iter().rev()
            .find(|(st, _, span)| *st == s && span.base == owner)
            .map(|(_, cmd, span)| (super::compute::cmd_name(*cmd), *span)));
        let mut rows = l.recorded.range((owner, 0, 0)..=(owner, u32::MAX, u32::MAX));
        let cells: Vec<_> = rows.by_ref().take(4).map(|&k| {
            let span = e.and_then(|e| e.cell_span(k.1, k.2));
            let color = l.last_color_store(k).and_then(ColorStore::at).map(|at| super::compute::cmd_name(at.cmd()));
            (k.1, k.2, span, l.cover_full(&k), l.refused.contains(&k), l.dropped.contains(&k), color)
        }).collect();
        let more_cells = rows.next().is_some();
        let (pieces, more_pieces) = l.homes.trace_sample(a, b);
        crate::info!("NFRAME LIVE home_probe {cmd} site={site} target={target:x?} request={request:x?} owner={owner:#x} held={held:x?} layer={layer:?} overlap={a:#x}..{b:#x} stamp={stamp:x?} recorded_cmd_span={writer:x?} bound_only={bound:?} shape={shape:?} cells={cells:x?} more_cells={more_cells} homes={pieces:x?} more_homes={more_pieces}");
    }


    /// The ordinary home trace identifies an image owner. Inspect the live
    /// arena separately while the image lock still pins the alias pieces.
    #[cold]
    pub(super) fn trace_owned_alias_arena(&self, arena: &dyn Arena, target: u64, owner: u64,
        layer: u32, start: u64, size: u64, request: GuestRange) {
        use self::homes::Home;
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

        static REPORTS: AtomicUsize = AtomicUsize::new(0);
        if target == owner || REPORTS.load(Relaxed) >= 12 { return; }
        let (Some(end), Some(stop)) = (start.checked_add(size), request.base.checked_add(request.len)) else { return };
        let (lo, hi) = (start.max(request.base), end.min(stop));
        let key = (owner, 0, layer);
        let l = &self.contents.ledger;
        if lo >= hi || !l.recorded.contains(&key) || l.refused.contains(&key) || l.dropped.contains(&key)
            || !l.cover_full(&key)
            || !l.homes.all_of(lo, hi, |h| *h == Home::Cell { base: owner, level: 0, layer })
            || REPORTS.fetch_add(1, Relaxed) >= 12
        {
            return;
        }
        let cmd = super::compute::cmd_name(SYNC_READER.get().unwrap_or(l.cmd));
        arena.trace_owned_alias_arena(&cmd, GuestRange { base: start, len: size }, GuestRange { base: lo, len: hi - lo });
    }
}

/// Which surfaces the frame's recorded work wrote, apart from which ones a writer only tried to write. A target is
/// made by the draw that renders into it, and that draw can still be refused afterwards (or refused before it got
/// that far), so making a target proves nothing: only work that was recorded counts as a write.
///
/// The last ordered operation that reached a colour cell. Its initialization
/// extent is independent and stays in cover.
#[derive(Clone)]
pub(super) enum ColorStore {
    Raster { end: Arc<super::super::draw::color_pass::End>, last: compute::At },
    Dcc { end: Option<Arc<super::super::draw::color_pass::End>>, index: u32 },
    Resolve(compute::At),
    Transfer { recording: u64 },
}

impl ColorStore {
    fn pending(&self) -> bool {
        match self {
            Self::Raster { end, .. } | Self::Dcc { end: Some(end), .. } => !end.finished(),
            _ => false,
        }
    }

    pub(super) fn at(&self) -> Option<compute::At> {
        match self {
            Self::Raster { last, .. } | Self::Resolve(last) => Some(*last),
            Self::Dcc { end: Some(end), .. } => Some(end.first),
            _ => None,
        }
    }
}

/// What was recorded or refused is by (surface base, mip level, array layer): a write names the levels and the layers
/// it wrote, so a layer of an array surface that nothing wrote is not proven by a write of another. `read_needs_name`,
/// `is_recorded` and the `read_before_write` naming are surface-wide: any level, any layer.
/// [`ImageStore::unproven_contents`] and the view check ask per level and layer: the one contents proof.
#[derive(Default)]
pub(super) struct Ledger<D: ImageDiagnostics> {
    pub(super) history: super::version::History,
    /// A level a draw or dispatch fetched for writing, or one a refused or skipped draw would have written.
    pub(super) attempted: BTreeSet<(u64, u32)>,
    /// The levels of `attempted`, `recorded`, `refused` and `dropped` whose write may have reached the STENCIL aspect of a depth image (fixlive6d, the
    /// per-aspect ledger of `heldstencil.rs`): every row is a stencil row unless the one caller that knows the aspects says it is depth only
    /// (`depth_only_of`, `Self::note_stencil`).
    pub(super) stencil: BTreeSet<(u64, u32)>,
    /// The surface whose rows are being made by a write that cannot reach its stencil aspect (a depth-only draw, bind or refused writer); set by the
    /// caller for the span of its one call, None otherwise.
    pub(super) depth_only_of: Option<u64>,
    /// Set for the span of a depth target's bind whose draw writes no stencil (`DsRegs::facts`: no stencil write, no stencil clear): the bind's attempt
    /// of the target (`NativeImages::remember`) is then a depth-only row. False outside such a bind.
    pub(super) depth_bind_no_stencil: bool,
    /// A (level, layer) work was recorded to: an upper bound of what was written (the rules that need to know where a writer
    /// may have reached use it). It proves nothing about contents: `cover` does.
    pub(super) recorded: BTreeSet<(u64, u32, u32)>,
    /// A (level, layer) whose `recorded` row an alias write took (`unprove_cell`): the writer of it did reach it, and the row that said so
    /// is gone. `alias::reached_by_rows` reads it with the rows. Taken and put back with the rows of its base; one entry per row dropped.
    pub(super) dropped: BTreeSet<(u64, u32, u32)>,
    /// At an alias cut, a previously proven cell still held texels of the surviving
    /// Home::Cell pieces of this stamp. Only mixed_start copies those clipped pieces.
    /// Never restores a row, whole-cell cover, or proof of padding.
    pub(super) split_owners: BTreeMap<(u64, u32, u32), (vk::Image, u64)>,
    /// The texels of a (level, layer) recorded writes are proven to have overwritten (`images/cover.rs`): a read reaches the
    /// whole level, so a (level, layer) is proven by a write only when this is the whole level. Colour covers can
    /// outlive a frame for the same image. They do not count as writes of the new frame.
    pub(super) cover: BTreeMap<(u64, u32, u32), Cover>,
    color_stores: BTreeMap<(u64, u32, u32), ColorStore>,
    /// The stamp (`arena::write_stamp`, one clock for buffer and image writes in the order recorded) of the latest recorded write of
    /// each surface, any level or layer. 16 bytes per surface written, one map insert per recorded write.
    pub(super) latest: BTreeMap<u64, u64>,
    // Resident-to-resident remaps need no bind. Track the map since a live
    // complete creation upload or level-zero overwrite, independently of residency.
    pub(super) snapshot_maps: HashMap<u64, u64>,
    // Present or CPU stop trace. Exact stamp matches only. A retired stamp stays unattributed.
    home_writes: Option<Box<std::collections::VecDeque<(u64, u64, Span)>>>,
    alias_writers: Option<Box<alias_binding::AliasWriters>>,
    /// The same stamp by (surface, array layer): the latest recorded write that reached the layer. A layer no write of this frame
    /// reached has none (0: older than every write of the frame). 16 bytes per layer written, one more map insert per layer written.
    pub(super) latest_layer: BTreeMap<(u64, u32), u64>,
    /// Which home holds the newest bytes of each guest span, by the same stamps (`images/ledger/homes.rs`). Bookkeeping of the
    /// engine's own writes only; nothing reads GPU memory to fill it.
    pub(super) homes: WriteHomes,
    /// A (level, layer) a refused or skipped writer would have written since the last recorded write of it (a recorded
    /// write clears it: that command ran, and the contents are what the commands that ran left).
    pub(super) refused: BTreeSet<(u64, u32, u32)>,
    /// A surface whose `read_before_write` is already named (by its creation or by a read).
    pub(super) named: BTreeSet<u64>,
    /// Replay test tool (`--dump-image`), off otherwise: the commands whose recorded work wrote each (base, level, layer)
    /// this frame, by the command the walk was at (`cmd`). Nothing reads it but the dump.
    pub(super) log_on: bool,
    pub(super) cmd: u64,
    pub(super) writers: BTreeMap<(u64, u32, u32), BTreeSet<u64>>,
    /// With `log_on`: the command (`cmd`) of the first refused or skipped writer of each (base, level, layer) since its last
    /// recorded write (a recorded write clears it).
    pub(super) first_refused: BTreeMap<(u64, u32, u32), u64>,
    /// Run-all replay's IDs for still-unproved cells. Legacy dump logs keep their original first-writer view.
    pub(super) diagnostics: D,
    /// With `log_on`: what took the ledger rows of a base away (alias write, park, same-base reshape), in order, by base.
    pub(super) removals: BTreeMap<u64, Vec<String>>,
    /// With `log_on`: the reads (`unproven_contents`) of a base that named its contents unproven, by base, with the rows they met.
    pub(super) checks: std::cell::RefCell<BTreeMap<u64, Vec<String>>>,
    /// The reads this frame of a layer the image holds as the device's value for a non-resident region (`Layer::DeviceValue`,
    /// `prt_nonresident_device_value`), by (the image's format as a `vk::Format` raw value, the suffix bits `DV_*`): (reads, non-resident layers
    /// those reads met). One map update a read of such an image (none for any other); a handful of keys.
    pub(super) prt_device: BTreeMap<(i32, u8), (u32, u64)>,
    /// With `log_on`: the T# and S# fields of the reads of each image (by base), the levels they asked (`LevelReach`); first 64 per base.
    pub(super) read_fields: std::cell::RefCell<BTreeMap<u64, Vec<String>>>,
    /// With `log_on`: every image (by base) whose contents a read named unproven this frame: (name) -> (reads, first command, the commands, first 40).
    pub(super) named_by_image: std::cell::RefCell<BTreeMap<u64, (&'static str, u32, Vec<u64>)>>,
    /// With `log_on` (`--compare-gimg`): the images (guest bases) each command read through a texture, by command key.
    pub(super) reads: BTreeMap<u64, BTreeSet<u64>>,
    /// Live host only (`ImageStore::track_writers`): the bases fetched for writing or refused since the host last took them
    /// (`take_attempted`). Bounded by `ATTEMPTS_MAX`; never filled in a replay.
    pub(super) track: bool,
    /// Per queue slot (the slot whose call is running: `slot`, set by `live_caller`): queues record at the same time, each its own lists:
    /// the spans fetched for writing or refused (`fresh`), and the spans recorded work went into (`wrote`).
    pub(super) fresh: Vec<Vec<Span>>,
    pub(super) wrote: Vec<Vec<Span>>,
    pub(super) slot: usize,
}

#[cfg(test)]
pub(super) type WriteLedger = Ledger<NoDiag>;

type Cell = (u64, u32, u32);
type WriterRef = super::issue::allwhy::WriterRef;
type ImageWork = super::issue::allwhy::ImageWork;
use super::issue::allwhy::{ImageCheck, ImageFinding, ImageOrigin, ImageRegion, ImageResult, ImageSource, ImageStage};
type CarriedWriters = BTreeMap<(u64, u64, u32, u32), CarriedCell>;

#[derive(Default)]
pub(crate) struct Observed {
    pub(super) frame: usize,
    pub(super) cells: BTreeMap<Cell, ObservedCell>,
    pub(super) carry: CarriedWriters,
    pending: Vec<(Span, Must)>,
    pub(super) completed: Vec<(ImageWork, ImageCheck)>,
    pub(super) taints: Vec<String>,
    pub(super) image_owner: Option<ImageOrigin>,
    pub(super) image_occurrence: usize,
    pub(super) image_findings: Vec<ImageFinding>,
    pub(super) image_boundary_findings: Vec<ImageFinding>,
    pub(super) unowned_image_holes: BTreeSet<usize>,
    pub(super) deferred_contents: BTreeMap<vk::Image, BTreeMap<String, BTreeSet<ImageSource>>>,
    pub(super) format_features: BTreeMap<i32, vk::FormatFeatureFlags>,
}

#[cfg(test)]
impl<D: ImageDiagnostics> Ledger<D> {
    pub(super) fn assert_cold(&self) {
        let Self {
            attempted, stencil, depth_only_of, depth_bind_no_stencil, recorded, dropped, split_owners, cover, color_stores, latest, latest_layer, homes,
            refused, named, log_on, cmd, writers, first_refused, diagnostics, removals, home_writes, alias_writers, snapshot_maps,
            checks, prt_device, read_fields, named_by_image, reads, track, fresh, wrote, slot, history: _,
        } = self;
        assert!(attempted.is_empty() && recorded.is_empty() && dropped.is_empty() && cover.is_empty());
        assert!(stencil.is_empty() && depth_only_of.is_none() && !depth_bind_no_stencil);
        assert!(color_stores.is_empty() && latest.is_empty() && latest_layer.is_empty());
        assert!(split_owners.is_empty());
        homes.assert_cold();
        assert!(home_writes.is_none() && alias_writers.is_none() && snapshot_maps.is_empty());
        assert!(refused.is_empty() && named.is_empty() && writers.is_empty() && first_refused.is_empty());
        assert!(!log_on && !track && removals.is_empty() && prt_device.is_empty() && reads.is_empty());
        assert!(checks.borrow().is_empty() && read_fields.borrow().is_empty() && named_by_image.borrow().is_empty());
        assert_eq!((*cmd, fresh.capacity(), wrote.capacity(), *slot), (0, 0, 0, 0));
        assert_eq!(diagnostics.state().is_some(), D::ENABLED);
        if let Some(observed) = diagnostics.state() {
            observed.assert_cold();
        }
    }
}

impl Observed {
    #[cfg(test)]
    fn assert_cold(&self) {
        let Self {
            frame, cells, carry, pending, completed, taints, image_owner, image_occurrence,
            image_findings, image_boundary_findings, unowned_image_holes, deferred_contents, format_features,
        } = self;
        assert_eq!((*frame, *image_occurrence), (0, 0));
        assert!(cells.is_empty() && carry.is_empty() && image_owner.is_none() && unowned_image_holes.is_empty());
        assert!(deferred_contents.is_empty() && format_features.is_empty());
        assert_eq!(
            (pending.capacity(), completed.capacity(), taints.capacity(), image_findings.capacity(), image_boundary_findings.capacity()),
            (0, 0, 0, 0, 0),
        );
    }

    pub(super) fn image_finding(&mut self, stage: ImageStage, region: Option<ImageRegion>, result: ImageResult) {
        self.image_finding_at(self.image_owner, stage, region, result);
    }

    pub(super) fn image_finding_at(&mut self, owner: Option<ImageOrigin>, stage: ImageStage, region: Option<ImageRegion>, result: ImageResult) {
        let occurrence = self.image_occurrence;
        self.image_occurrence += 1;
        let finding = ImageFinding { owner, occurrence, stage, region, result };
        if owner.is_some() {
            self.image_findings.push(finding);
        } else {
            self.image_boundary_findings.push(finding);
        }
    }

    pub(super) fn note_initial_contents(&mut self, image: vk::Image, names: &[String]) {
        let Some(origin) = self.image_owner.filter(|_| !names.is_empty()) else { return; };
        let occurrence = self.image_occurrence;
        self.image_occurrence += 1;
        let debts = self.deferred_contents.entry(image).or_default();
        for name in names {
            debts.entry(name.clone()).or_default().insert(ImageSource { origin, occurrence });
        }
    }

    pub(super) fn copy_initial_contents(&mut self, old: vk::Image, new: vk::Image, names: &[String]) {
        let Some(mut prior) = self.deferred_contents.remove(&old) else { return; };
        for name in names {
            if let Some(sources) = prior.remove(name) {
                self.deferred_contents.entry(new).or_default().entry(name.clone()).or_default().extend(sources);
            }
        }
    }

    pub(super) fn use_initial_contents(&mut self, region: ImageRegion, names: &[String]) {
        let mut debts = self.deferred_contents.remove(&region.image).unwrap_or_default();
        for name in names {
            let sources = debts.remove(name).unwrap_or_default();
            self.image_finding(ImageStage::InitialContents, Some(region), ImageResult::DeferredContents { name: name.clone(), sources });
        }
    }
}

#[derive(Default)]
pub(crate) struct ObservedCell {
    pub(super) writers: BTreeSet<u64>,
    pub(super) clean: Option<Cover>,
    image: Option<vk::Image>,
    pub(super) clean_by_writer: BTreeMap<u64, Option<Cover>>,
}

#[derive(Default)]
pub(super) struct CarriedCell {
    pub(super) writers: BTreeSet<WriterRef>,
    pub(super) clean: Option<Cover>,
    pub(super) clean_by_writer: BTreeMap<WriterRef, Option<Cover>>,
}

#[test]
fn allwhy_parked_color_carry_keeps_the_uncovered_writer_regions() {
    use ash::vk::Handle as _;
    let base = 0x1000;
    let image = vk::Image::from_raw(7);
    let key = (base, image.as_raw(), 0, 1);
    let mut observed = Observed { frame: 3, ..Default::default() };
    observed.refuse_color(base, (1, 1), (0, 0, 4, 8), (8, 8), 10, image);
    observed.refuse_color(base, (1, 1), (4, 0, 8, 8), (8, 8), 11, image);
    let mut parked = observed.take_rows(base);
    assert!(observed.cells.is_empty());
    parked.advance(observed.frame, base, image);
    observed.restore_rows(parked);
    let carried = &observed.carry[&key];
    for (cmd, disjoint) in [(10, (4, 0, 8, 8)), (11, (0, 0, 4, 8))] {
        let root = WriterRef { frame: 3, cmd };
        assert!(carried.clean_by_writer[&root].as_ref().unwrap().covers(disjoint, (8, 8)));
    }
    assert_eq!(observed.carry.len(), 1, "untouched layer gets no diagnostic root");
    let mut replaced = observed.take_rows(base);
    replaced.advance(4, base, vk::Image::from_raw(8));
    observed.restore_rows(replaced);
    assert!(observed.carry.is_empty(), "a replacement inherits no roots");
}

#[test]
fn allwhy_image_writes_keep_the_producer_until_clean_coverage_overwrites_the_cell() {
    let mut ledger = WriteLedger::default();
    let base = 0x1000;
    let surface_layer = (1, 1);
    ledger.record_levels(base, 0, 0, surface_layer);
    assert!(ledger.diagnostics.state().is_none());
    let mut observed = Observed::default();
    let surfaces = HashMap::new();
    observed.written(base, 0, 0, surface_layer, Must::Whole);
    observed.finish(&surfaces, 10, true);
    for (cmd, rect, is_clean) in [(12, (0, 0, 4, 8), false), (13, (4, 0, 8, 8), true)] {
        observed.written(base, 0, 0, surface_layer, Must::Rect { rect, extent: (8, 8) });
        observed.finish(&surfaces, cmd, false);
        assert_eq!(observed.cells.get(&(base, 0, 1)).map(|cell| cell.writers.clone()), (!is_clean).then(|| BTreeSet::from([10])));
    }
    assert!(ledger.cover_full(&(base, 0, 1)));
}

#[derive(Default)]
pub(crate) struct ObservedRows {
    cells: BTreeMap<Cell, ObservedCell>,
    carry: CarriedWriters,
}

const PARKED_CARRY_ROW: RowKey<'static> = RowKey {
    family: "wifimg", owner: "images/ledger.rs::ObservedRows::advance", check: "image.ledger.move",
    part: "2", prerequisite: "parked non-shadowed image and matching generation",
};
const ACTIVE_CARRY_ROW: RowKey<'static> = RowKey {
    owner: "images/ledger.rs::Observed::next_frame", part: "3",
    prerequisite: "matching retained surface and writer row", ..PARKED_CARRY_ROW
};
const PARK_OBSERVED_ROW: RowKey<'static> = RowKey {
    owner: "images/ledger.rs::Observed::take_rows", check: "forward:park_rows", part: "-",
    prerequisite: "diagnostics enabled", ..PARKED_CARRY_ROW
};
const RESTORE_OBSERVED_ROW: RowKey<'static> = RowKey {
    owner: "images/ledger.rs::Observed::restore_rows", check: "forward:restore_rows", ..PARK_OBSERVED_ROW
};

const PARK_ROW: RowKey<'static> = RowKey {
    owner: "images/ledger.rs::Ledger::take_rows", part: "0",
    prerequisite: "parked base's rows", ..PARKED_CARRY_ROW
};
const RESTORE_ROW: RowKey<'static> = RowKey {
    owner: "images/ledger.rs::Ledger::put_rows", part: "1",
    prerequisite: "restored parked rows and base", ..PARK_ROW
};

#[cfg(test)]
#[path = "ledger/fiximgc_witnesses.rs"]
pub(crate) mod fiximgc_witnesses;

#[inline(always)]
fn decide_incarnation<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, written: Option<vk::Image>, current: Option<vk::Image>,
) -> Option<vk::Image> {
    match current {
        Some(image) if written == Some(image) => {
            rdna::decide!(P, evaluation, "image.ledger.incarnation.retained", Some(image))
        }
        _ => rdna::decide!(P, evaluation, "image.ledger.incarnation.retired", None),
    }
}

#[inline(always)]
fn take_incarnation<P: EvaluationPolicy>(
    evaluation: &mut Evaluation<'_, P>, written: Option<vk::Image>, current: Option<vk::Image>,
) -> Option<vk::Image> {
    let image = decide_incarnation(evaluation, written, current);
    rdna::consume_decision!(P, evaluation, "image.ledger.incarnation.consume", image)
}

impl ObservedRows {
    pub(super) fn advance(&mut self, frame: usize, base: u64, image: vk::Image) {
        self.advance_with::<false>(frame, base, image, None)
    }

    pub(super) fn advance_with<const OBSERVE: bool>(
        &mut self, frame: usize, base: u64, image: vk::Image,
        mut visits: Option<&mut issue::allwhy::what_if::wifimg::Visits>,
    ) {
        use ash::vk::Handle as _;
        self.carry.retain(|&(owner, raw, _, _), _| owner == base && raw == image.as_raw());
        for (ordinal, ((_, level, layer), cell)) in std::mem::take(&mut self.cells).into_iter().enumerate() {
            let current = if OBSERVE {
                match visits.as_deref_mut() {
                    Some(visits) => take_incarnation(&mut visits.frame_image_evaluation(PARKED_CARRY_ROW, frame, ordinal), cell.image, Some(image)),
                    None => take_incarnation(&mut Evaluation::<SealOff>::off(), cell.image, Some(image)),
                }
            } else {
                take_incarnation(&mut Evaluation::<SealOff>::off(), cell.image, Some(image))
            };
            if let Some(current) = current {
                Observed::carry_cell(&mut self.carry, (base, current.as_raw(), level, layer), cell, frame);
            }
        }
    }
}

impl Observed {
    pub(super) fn take_rows(&mut self, base: u64) -> ObservedRows {
        self.take_observed_rows(&mut Evaluation::<SealOff>::off(), base)
    }

    pub(super) fn take_rows_with(&mut self, base: u64, visits: &mut issue::allwhy::what_if::wifimg::Visits) -> ObservedRows {
        match visits.image_evaluation(PARK_OBSERVED_ROW, PARK_OBSERVED_ROW.prerequisite) {
            Some(mut evaluation) => self.take_observed_rows(&mut evaluation, base),
            None => self.take_rows(base),
        }
    }

    #[inline]
    fn decide_observed_rows<P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>, base: u64) -> ObservedRows {
        rdna::decide!(P, evaluation, "image.ledger.park_observed.moved", ObservedRows {
            cells: self.cells.extract_if((base, 0, 0)..=(base, u32::MAX, u32::MAX), |_, _| true).collect(),
            carry: self.carry.extract_if((base, 0, 0, 0)..=(base, u64::MAX, u32::MAX, u32::MAX), |_, _| true).collect(),
        })
    }

    #[inline]
    fn take_observed_rows<P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>, base: u64) -> ObservedRows {
        let rows = self.decide_observed_rows(evaluation, base);
        rdna::consume_decision!(P, evaluation, "image.ledger.park_observed.consume", rows)
    }

    pub(super) fn restore_rows(&mut self, rows: ObservedRows) {
        self.put_observed_rows(&mut Evaluation::<SealOff>::off(), rows)
    }

    pub(super) fn restore_rows_with(&mut self, rows: ObservedRows, visits: &mut issue::allwhy::what_if::wifimg::Visits) {
        match visits.image_evaluation(RESTORE_OBSERVED_ROW, RESTORE_OBSERVED_ROW.prerequisite) {
            Some(mut evaluation) => self.put_observed_rows(&mut evaluation, rows),
            None => self.restore_rows(rows),
        }
    }

    #[inline]
    fn decide_restore_observed_rows<P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>, rows: ObservedRows) {
        rdna::decide!(P, evaluation, "image.ledger.restore_observed.applied", {
            self.cells.extend(rows.cells);
            self.carry.extend(rows.carry);
        })
    }

    #[inline]
    fn put_observed_rows<P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>, rows: ObservedRows) {
        self.decide_restore_observed_rows(evaluation, rows);
        rdna::consume_decision!(P, evaluation, "image.ledger.restore_observed.consume", ())
    }

    fn carry_cell(carry: &mut CarriedWriters, key: (u64, u64, u32, u32), cell: ObservedCell, frame: usize) {
        let carried = carry.entry(key).or_default();
        let clean_by_writer = cell.clean_by_writer;
        let current_clean = cell.clean.clone();
        if let Some(clean) = carried.clean.take() {
            // Both frames' proof must cover a read before neither frame's writer is relevant.
            carried.clean = cell.clean.and_then(|new| clean.intersection(new));
        } else if carried.writers.is_empty() {
            carried.clean = cell.clean;
        }
        for cmd in cell.writers {
            let writer = WriterRef { frame, cmd };
            let clean = clean_by_writer.get(&cmd).cloned().unwrap_or_else(|| current_clean.clone());
            carried.clean_by_writer.insert(writer, clean);
            carried.writers.insert(writer);
        }
    }

    pub(super) fn written(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32), must: Must) {
        self.pending.push((Span { base, lo, hi: hi.max(lo), first: layers.0, count: layers.1.max(1) }, must));
    }

    pub(super) fn refuse(&mut self, span: Span, cmd: u64, image: Option<vk::Image>) {
        for level in span.lo..=span.hi {
            for layer in layer_span((span.first, span.count)) {
                let cell = self.cells.entry((span.base, level, layer)).or_default();
                if cell.image != image {
                    cell.writers.clear();
                    cell.clean_by_writer.clear();
                    cell.image = image;
                }
                cell.writers.insert(cmd);
                cell.clean_by_writer.insert(cmd, None);
                cell.clean = None;
            }
        }
    }

    pub(super) fn refuse_color(&mut self, base: u64, layers: (u32, u32), rect: CoverRect, extent: (u32, u32), cmd: u64, image: vk::Image) {
        for layer in layer_span(layers) {
            let cell = self.cells.entry((base, 0, layer)).or_insert_with(|| ObservedCell {
                clean: Some(Cover::Full), image: Some(image), ..Default::default()
            });
            if cell.image != Some(image) {
                cell.writers.clear();
                cell.clean_by_writer.clear();
                cell.clean = Some(Cover::Full);
                cell.image = Some(image);
            }
            cell.writers.insert(cmd);
            let clean = cell.clean_by_writer.entry(cmd).or_insert(Some(Cover::Full));
            *clean = clean.take().and_then(|cover| cover.subtract(rect, extent));
            cell.clean = cell.clean.take().and_then(|cover| cover.subtract(rect, extent));
        }
    }

    pub(super) fn finish(&mut self, surfaces: &HashMap<u64, Entry>, cmd: u64, strict_failure: bool) {
        use ash::vk::Handle as _;
        let mut pending = std::mem::take(&mut self.pending);
        for (span, must) in pending.drain(..) {
            if strict_failure {
                self.refuse(span, cmd, surfaces.get(&span.base).map(|entry| entry.image));
                continue;
            }
            if must == Must::Nothing {
                continue;
            }
            let image = (!self.carry.is_empty()).then(|| surfaces.get(&span.base)).flatten().map(|e| e.image.as_raw());
            for level in span.lo..=span.hi {
                for layer in layer_span((span.first, span.count)) {
                    let key = (span.base, level, layer);
                    if let std::collections::btree_map::Entry::Occupied(mut held) = self.cells.entry(key) {
                        let cell = held.get_mut();
                        cell.clean = Cover::with(cell.clean.take(), &must);
                        let writers = &mut cell.writers;
                        cell.clean_by_writer.retain(|writer, clean| {
                            *clean = Cover::with(clean.take(), &must);
                            let still_refused = !clean.as_ref().is_some_and(Cover::is_full);
                            if !still_refused { writers.remove(writer); }
                            still_refused
                        });
                        if cell.writers.is_empty() || cell.clean.as_ref().is_some_and(Cover::is_full) {
                            held.remove();
                        }
                    }
                    if let Some(image) = image
                        && let std::collections::btree_map::Entry::Occupied(mut held) = self.carry.entry((span.base, image, level, layer))
                    {
                        let cell = held.get_mut();
                        cell.clean = Cover::with(cell.clean.take(), &must);
                        let writers = &mut cell.writers;
                        cell.clean_by_writer.retain(|writer, clean| {
                            *clean = Cover::with(clean.take(), &must);
                            let still_refused = !clean.as_ref().is_some_and(Cover::is_full);
                            if !still_refused { writers.remove(writer); }
                            still_refused
                        });
                        if cell.writers.is_empty() || cell.clean.as_ref().is_some_and(Cover::is_full) {
                            held.remove();
                        }
                    }
                }
            }
        }
        self.pending = pending;
    }

    pub(super) fn next_frame(&mut self, surfaces: &HashMap<u64, Entry>) {
        self.next_frame_with::<false>(surfaces, None)
    }

    pub(super) fn next_frame_with<const OBSERVE: bool>(
        &mut self, surfaces: &HashMap<u64, Entry>, mut visits: Option<&mut issue::allwhy::what_if::wifimg::Visits>,
    ) {
        use ash::vk::Handle as _;
        self.carry.retain(|&(base, image, _, _), _| surfaces.get(&base).is_some_and(|e| e.image.as_raw() == image));
        for (ordinal, ((base, level, layer), cell)) in std::mem::take(&mut self.cells).into_iter().enumerate() {
            let held = surfaces.get(&base).map(|entry| entry.image);
            let current = if OBSERVE {
                match visits.as_deref_mut() {
                    Some(visits) => take_incarnation(&mut visits.frame_image_evaluation(ACTIVE_CARRY_ROW, self.frame, ordinal), cell.image, held),
                    None => take_incarnation(&mut Evaluation::<SealOff>::off(), cell.image, held),
                }
            } else {
                take_incarnation(&mut Evaluation::<SealOff>::off(), cell.image, held)
            };
            if let Some(image) = current {
                Self::carry_cell(&mut self.carry, (base, image.as_raw(), level, layer), cell, self.frame);
            }
        }
        self.pending.clear();
        self.unowned_image_holes.clear();
        self.completed.clear();
        self.taints.clear();
    }
}

/// Suffix bits of a `prt_nonresident_device_value` count (`name::PRT_DEVICE_VALUE_BLEND_ZERO_PRT`, `_TFE`, `_WRITE`).
pub(super) const DV_BLEND_ZERO_PRT: u8 = 1;
pub(super) const DV_TFE: u8 = 2;
pub(super) const DV_WRITE: u8 = 4;

/// The number of layers of `first..first + count` that the sorted disjoint runs `[a, b)` hold (`Entry::device_value`). Cost: one pass over the runs
/// (a pool has a few), never over the layers.
pub(super) fn device_layers_in(runs: &[(u32, u32)], first: u32, count: u32) -> u64 {
    let end = first.saturating_add(count.max(1));
    runs.iter().map(|&(a, b)| u64::from(b.min(end).saturating_sub(a.max(first)))).sum()
}

/// The runs `[a, b)` of the sorted layers `layers` (adjacent layers merge).
pub(super) fn runs_of(layers: impl IntoIterator<Item = u32>) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for l in layers {
        match out.last_mut() {
            Some(r) if r.1 == l => r.1 = l + 1,
            _ => out.push((l, l + 1)),
        }
    }
    out
}

/// Most bases the live host's per-command list holds (one command names a few targets; past it the rest are not listed).
pub(super) const ATTEMPTS_MAX: usize = 1024;

/// The ledger rows of one base: kept with an image that another shape of the base took the place of.
#[derive(Default)]
pub(super) struct Rows<D: ImageDiagnostics> {
    pub(super) attempted: Vec<(u64, u32)>,
    pub(super) stencil: Vec<(u64, u32)>,
    pub(super) recorded: Vec<(u64, u32, u32)>,
    pub(super) refused: Vec<(u64, u32, u32)>,
    pub(super) named: bool,
    pub(super) writers: Vec<((u64, u32, u32), BTreeSet<u64>)>,
    pub(super) cover: Vec<((u64, u32, u32), Cover)>,
    color_stores: Vec<((u64, u32, u32), ColorStore)>,
    pub(super) dropped: Vec<(u64, u32, u32)>,
    alias_writers: Option<Box<alias_binding::AliasWriters>>,
    diagnostics: D::Parked,
}

/// Whether `set` holds any level of the surface `base`.
pub(super) fn any_level(set: &BTreeSet<(u64, u32)>, base: u64) -> bool {
    set.range((base, 0)..=(base, u32::MAX)).next().is_some()
}

/// Whether `set` holds any level and layer of the surface `base`.
pub(super) fn any_layer(set: &BTreeSet<(u64, u32, u32)>, base: u64) -> bool {
    set.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).next().is_some()
}

/// The layers `first..first + count` of a (first, count) pair; a count of 0 is one layer.
pub(super) fn layer_span(layers: (u32, u32)) -> std::ops::Range<u32> {
    layers.0..layers.0.saturating_add(layers.1.max(1))
}

impl<D: ImageDiagnostics> Ledger<D> {
    /// A read (or, with `DV_WRITE`, a store) through a view that met `layers` non-resident layers of an image of `format`: counted once under
    /// `prt_nonresident_device_value`, with the layers it met.
    pub(super) fn note_device_value(&mut self, format: vk::Format, suffix: u8, layers: u64) {
        let c = self.prt_device.entry((format.as_raw(), suffix)).or_default();
        c.0 += 1;
        c.1 += layers;
    }

    /// The census of `note_device_value` as the dump's line takes it: the image format (block-compressed ones marked) with its suffixes, the reads, the layers.
    pub(super) fn prt_device_value_lines(&self) -> Vec<(String, u32, u64)> {
        self.prt_device
            .iter()
            .map(|((f, bits), (reads, layers))| {
                let format = vk::Format::from_raw(*f);
                let mut key = format!("{:?}{}", format, if is_compressed(format) { " (block-compressed)" } else { "" });
                for (bit, suffix) in [(DV_BLEND_ZERO_PRT, name::PRT_DEVICE_VALUE_BLEND_ZERO_PRT), (DV_TFE, name::PRT_DEVICE_VALUE_TFE), (DV_WRITE, name::PRT_DEVICE_VALUE_WRITE)] {
                    if bits & bit != 0 {
                        key.push_str(suffix);
                    }
                }
                (key, *reads, *layers)
            })
            .collect()
    }

    /// A surface fetched for writing, levels not known: level 0 stands for it.
    pub(super) fn attempt(&mut self, base: u64) {
        self.attempted.insert((base, 0));
        self.note_stencil(base, 0);
        // (No level or layer is named: any of them may be written.)
        self.note_span(Span::whole(base), false);
    }

    /// The row of level `level` of `base` that was just made may be a write of the stencil aspect, unless the caller said the write is depth only
    /// for this base (`depth_only_of`). One comparison and one set insert.
    #[inline]
    pub(super) fn note_stencil(&mut self, base: u64, level: u32) {
        if self.depth_only_of != Some(base) {
            self.stencil.insert((base, level));
        }
    }

    /// Live host only (`track`): `base` was fetched for writing, or a refused or skipped writer would have written it, by the command the
    /// host is running. One flag read when off; when on, a push of a base unless it repeats the last one (at most `ATTEMPTS_MAX` kept per call).
    fn note_span(&mut self, span: Span, recorded: bool) {
        if !self.track {
            return;
        }
        let lists = if recorded { &mut self.wrote } else { &mut self.fresh };
        if lists.len() <= self.slot {
            lists.resize_with(self.slot + 1, Vec::new);
        }
        let list = &mut lists[self.slot];
        if list.len() < ATTEMPTS_MAX && list.last() != Some(&span) {
            list.push(span);
        }
    }

    // Diagnostic only. Observe one base under the existing image lock. Keep
    // separate room for the compare even if earlier writes exhaust the cap.
    #[inline]
    #[track_caller]
    pub(super) fn trace_snapshot_map(&self, base: u64, event: &str, write: Option<(Span, Must, bool)>, owner: Option<&Entry>) {
        if self.traces_snapshot(base) { self.emit_snapshot_map(base, event, write, owner); }
    }

    #[inline]
    pub(super) fn traces_snapshot(&self, base: u64) -> bool {
        static BASE: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
        self.track && *BASE.get_or_init(|| {
            if std::env::var("DS_LIVE_PRESENT_TRACE").as_deref() != Ok("1") { return None; }
            let hex = std::env::var("DS_LIVE_SNAPSHOT_BASE").ok()?;
            u64::from_str_radix(hex.strip_prefix("0x").unwrap_or(&hex), 16).ok().filter(|&b| b != 0)
        }) == Some(base)
    }

    #[cold]
    #[track_caller]
    fn emit_snapshot_map(&self, base: u64, event: &str, write: Option<(Span, Must, bool)>, owner: Option<&Entry>) {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        static EVENTS: AtomicUsize = AtomicUsize::new(0);
        static READS: AtomicUsize = AtomicUsize::new(0);
        let (budget, limit) = if owner.is_some() { (&READS, 8) } else { (&EVENTS, 48) };
        if budget.load(Relaxed) >= limit || budget.fetch_add(1, Relaxed) >= limit { return; }
        let loc = std::panic::Location::caller();
        let file = loc.file().rsplit(['/', '\\']).next().unwrap_or("?");
        let key = (base, 0, 0);
        let state = owner.map(|e| (e.made, e.saved_gpu, e.created_holes, e.incomplete, e.filled));
        let current = crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire);
        crate::info!("NFRAME LIVE snapshot_map base={base:#x} cmd={} event={event} site={file}:{} write={write:?} recorded={} full={} refused={} stamp={:?} since={:?} observed={current} made_saved_holes_incomplete_filled={state:?}",
            super::compute::cmd_name(self.cmd), loc.line(), self.recorded.contains(&key), self.cover_full(&key),
            self.refused.contains(&key), self.latest.get(&base), self.snapshot_maps.get(&base));
    }

    /// Work was recorded to levels `lo..=hi` and the layers `layers` (first, count) and overwrote all of them.
    #[track_caller]
    pub(super) fn record_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        self.record_levels_must(base, lo, hi, layers, &Must::Whole);
    }

    /// Work was recorded to levels `lo..=hi` and the layers `layers` (first, count) and is proven to have overwritten `must`
    /// of each. The write is always recorded as having touched them; the cover grows by `must` only. A refused or skipped
    /// writer's mark clears only when the cover of its (level, layer) is the whole level: the texels it would have written are
    /// not known to be the texels this write overwrote.
    #[track_caller]
    pub(super) fn record_levels_must(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32), must: &Must) {
        self.record_plane_cover(base, (lo, hi), layers, must, true);
    }

    /// A draw or dispatch write whose strict result is decided at command finish.
    /// Creation and immediate CP fills can record cover outside that command boundary.
    #[inline(always)]
    #[track_caller]
    pub(super) fn record_command_write(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32), must: Must) {
        if D::ENABLED {
            self.diagnostics.record(|out| out.written(base, lo, hi, layers, must));
        }
        self.record_levels_must(base, lo, hi, layers, &must);
    }

    #[track_caller]
    pub(super) fn record_plane_cover(&mut self, base: u64, (lo, hi): (u32, u32), layers: (u32, u32), must: &Must, data_written: bool) {
        let span = Span { base, lo, hi: hi.max(lo), first: layers.0, count: layers.1.max(1) };
        self.note_span(span, true);
        let trace_writer = data_written && alias_binding::writer_event(base, self.track);
        static REPORTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        if crate::gpu::native_frame::draw::attachment_probe(base, &REPORTS) {
            crate::info!("NFRAME LIVE attachment_probe write cmd={} span={span:x?} must={must:?} data_written={data_written}",
                super::compute::cmd_name(self.cmd));
        }
        if data_written {
            let stamp = super::issue::arena::write_stamp();
            self.latest.insert(base, stamp);
            if self.track && lo == 0 && layers == (0, 1) && hi == 0 {
                let whole = match *must {
                    Must::Whole => true,
                    // A dispatch can extend past the last texel. Use the same nonempty
                    // intersection as Cover::add, solely for this write, never a union.
                    Must::Rect { rect, extent: (w, h) } => cover::clip(rect, (w, h)) == Some((0, 0, w, h)),
                    Must::Nothing => false,
                };
                if whole {
                    self.snapshot_maps.insert(base, crate::mem::MAP_GEN.load(std::sync::atomic::Ordering::Acquire));
                }
            }
            if self.track && (trace_homes() || draw::alias_draw::stop_enabled()) {
                let writes = self.home_writes.get_or_insert_with(|| Box::new(std::collections::VecDeque::with_capacity(256)));
                if writes.len() == 256 { writes.pop_front(); }
                writes.push_back((stamp, self.cmd, span));
            }
            for y in layer_span(layers) {
                self.latest_layer.insert((base, y), stamp);
            }
        }
        for l in lo..=hi.max(lo) {
            self.attempted.insert((base, l));
            self.note_stencil(base, l);
            for y in layer_span(layers) {
                let k = (base, l, y);
                if D::SAVED_REPLAY && !self.split_owners.is_empty() { self.split_owners.remove(&k); }
                self.recorded.insert(k);
                if !matches!(must, Must::Nothing) {
                    if let Some(c) = Cover::with(self.cover.remove(&k), must) {
                        let full = c.is_full();
                        self.cover.insert(k, c);
                        if full {
                            let cleared = self.refused.remove(&k);
                            if cleared && self.log_on {
                                self.log_removal(base, format!("recorded write (proved full cover) cleared the refused row of level {l} layer {y}"));
                            }
                        }
                    }
                }
                if self.log_on {
                    self.writers.entry((base, l, y)).or_default().insert(self.cmd);
                    self.first_refused.remove(&(base, l, y));
                }
                if trace_writer {
                    let still_refused = self.refused.contains(&k);
                    self.alias_writers.get_or_insert_with(|| Box::new(alias_binding::AliasWriters::new(base)))
                        .record(k, self.cmd, span, *must, still_refused);
                }
            }
        }
        if lo == 0 && layers.0 == 0 {
            self.trace_snapshot_map(base, "recorded", Some((span, *must, data_written)), None);
        }
    }

    /// A writer of levels `lo..=hi` and the layers `layers` (first, count) was refused or skipped.
    #[cfg(test)]
    pub(super) fn refuse_levels(&mut self, base: u64, lo: u32, hi: u32, layers: (u32, u32)) {
        self.refuse_span(Span { base, lo, hi: hi.max(lo), first: layers.0, count: layers.1.max(1) });
    }

    pub(super) fn refuse_span(&mut self, span: Span) {
        self.note_span(span, false);
        let base = span.base;
        if self.track && span.lo == 0 && span.first == 0 { self.snapshot_maps.remove(&base); }
        let loss = draw::attachment_loss_window(base, self.cmd);
        let origin = !D::SAVED_REPLAY && alias_probe::refused_span_origin_selected(base);
        let trace_writer = alias_binding::writer_event(base, self.track);
        for l in span.lo..=span.hi {
            self.attempted.insert((base, l));
            self.note_stencil(base, l);
            for y in layer_span((span.first, span.count)) {
                if self.log_on && !self.refused.contains(&(base, l, y)) {
                    self.log_removal(base, format!("refused or skipped writer made the refused row of level {l} layer {y}"));
                }
                // What was proven before the refused writer is no longer known to be what the level holds: the writer may have
                // changed any texel of it. Later writes prove their own texels again, and the mark clears when they are all.
                let key = (base, l, y);
                if let Some(window) = loss {
                    self.trace_cover_loss(key, window, "refused_span", None, false);
                }
                let lost_full_cover = self.cover.remove(&key).is_some_and(|cover| origin && cover.is_full());
                if lost_full_cover {
                    let prior = self.last_color_store(key).and_then(ColorStore::at);
                    alias_probe::capture_refused_span_origin(self.cmd, span, (l, y), prior);
                }
                self.color_stores.remove(&key);
                if D::SAVED_REPLAY { self.split_owners.remove(&(base, l, y)); }
                self.refused.insert((base, l, y));
                if trace_writer {
                    self.alias_writers.get_or_insert_with(|| Box::new(alias_binding::AliasWriters::new(base)))
                        .refuse(key, self.cmd, span);
                }
                if self.log_on {
                    self.first_refused.entry((base, l, y)).or_insert(self.cmd);
                }
            }
        }
    }

    pub(super) fn is_recorded(&self, base: u64) -> bool {
        any_layer(&self.recorded, base)
    }

    /// Replay test tool (`--dump-image`), off otherwise: a read of `base` (levels `lo..=hi`, `layers`) that was named unproven by
    /// `res` (the name, the level, and whether a refused writer is the reason), with the rows, the holes and the image's own facts.
    pub(super) fn log_check(&self, image: u64, base: u64, lo: u32, hi: u32, layers: (u32, u32), created_holes: bool, alias_cells: usize, incomplete: bool, res: Option<(&'static str, u32, bool)>) {
        let Some((name, level, refused)) = res else { return };
        if !self.log_on {
            return;
        }
        {
            let mut n = self.named_by_image.borrow_mut();
            let e = n.entry(image).or_insert((name, 0, Vec::new()));
            e.1 += 1;
            if e.2.len() < 40 && e.2.last() != Some(&self.cmd) {
                e.2.push(self.cmd);
            }
        }
        let rows = |it: Vec<(u64, u32, u32)>| it.iter().take(8).map(|k| format!("L{}A{}", k.1, k.2)).collect::<Vec<_>>().join(",");
        let rec: Vec<(u64, u32, u32)> = self.recorded.range((image, 0, 0)..=(image, u32::MAX, u32::MAX)).copied().collect();
        let refu: Vec<(u64, u32, u32)> = self.refused.range((image, 0, 0)..=(image, u32::MAX, u32::MAX)).copied().collect();
        let c = if self.cmd == Unrun::NO_CMD { "no command".to_string() } else { super::compute::cmd_name(self.cmd) };
        let mut m = self.checks.borrow_mut();
        let v = m.entry(image).or_default();
        // Only a read whose answer or rows differ from the one before it (the same state named again adds nothing).
        let what = format!("read of {base:#x} levels {lo}..{hi} layers ({},{}) named {name} at level {level} (refused writer {refused}); recorded rows [{}] refused rows [{}] created_holes {created_holes} overlapped cells {alias_cells} incomplete {incomplete} named {} attempted {}", layers.0, layers.1, rows(rec), rows(refu), self.named.contains(&base), any_level(&self.attempted, image));
        if v.len() < 64 && !v.last().is_some_and(|l| l.ends_with(&what)) {
            v.push(format!("{c}: {what}"));
        }
    }

    /// Replay test tool (`--dump-image`), off otherwise: notes that `what` took the rows of `base` away (or left them), with the
    /// command the walk is at and the rows held now.
    pub(super) fn log_removal(&mut self, base: u64, what: String) {
        if !self.log_on {
            return;
        }
        let rec = self.recorded.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).count();
        let refu = self.refused.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).count();
        let v = self.removals.entry(base).or_default();
        if v.len() < 96 {
            let c = if self.cmd == Unrun::NO_CMD { "no command".to_string() } else { super::compute::cmd_name(self.cmd) };
            v.push(format!("{c}: {what}; rows before: {rec} recorded, {refu} refused"));
        }
    }

    /// Takes every row of `base` out (the image at `base` is being parked).
    #[track_caller]
    pub(super) fn take_rows(&mut self, base: u64) -> Rows<D> {
        self.trace_snapshot_map(base, "before_take", None, None);
        self.snapshot_maps.remove(&base);
        if D::SAVED_REPLAY { self.split_owners.retain(|k, _| k.0 != base); }
        let attempted: Vec<(u64, u32)> = self.attempted.range((base, 0)..=(base, u32::MAX)).copied().collect();
        let stencil: Vec<(u64, u32)> = self.stencil.range((base, 0)..=(base, u32::MAX)).copied().collect();
        let recorded: Vec<(u64, u32, u32)> = self.recorded.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).copied().collect();
        let refused: Vec<(u64, u32, u32)> = self.refused.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).copied().collect();
        let writers: Vec<((u64, u32, u32), BTreeSet<u64>)> = self.writers.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).map(|(k, v)| (*k, v.clone())).collect();
        let cover: Vec<((u64, u32, u32), Cover)> = self.cover.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).map(|(k, v)| (*k, v.clone())).collect();
        // A parked or reshaped image can never regain a partial channel proof.
        if matches!(self.color_stores.get(&(base, 0, 0)), Some(ColorStore::Raster { end, .. }) if end.rgb_image.is_some()) {
            self.color_stores.remove(&(base, 0, 0));
        }
        let color_stores: Vec<_> = self.color_stores.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).map(|(k, v)| (*k, v.clone())).collect();
        for (k, _) in &color_stores {
            self.color_stores.remove(k);
        }
        let dropped: Vec<(u64, u32, u32)> = self.dropped.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).copied().collect();
        for k in &dropped {
            self.dropped.remove(k);
        }
        for (k, _) in &cover {
            self.cover.remove(k);
        }
        for k in &attempted {
            self.attempted.remove(k);
        }
        for k in &stencil {
            self.stencil.remove(k);
        }
        for k in &recorded {
            self.recorded.remove(k);
        }
        for k in &refused {
            self.refused.remove(k);
        }
        for (k, _) in &writers {
            self.writers.remove(k);
        }
        let diagnostics = self.diagnostics.park(base);
        let alias_writers = if self.alias_writers.as_ref().is_some_and(|w| w.base == base) {
            self.alias_writers.take()
        } else { None };
        Rows { attempted, stencil, recorded, refused, named: self.named.remove(&base), writers, cover, color_stores, dropped, alias_writers, diagnostics }
    }

    #[inline]
    fn decide_park_rows<P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>, base: u64) -> Rows<D> {
        rdna::decide!(P, evaluation, "image.ledger.park.moved", self.take_rows(base))
    }

    #[inline]
    fn take_parked_rows<P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>, base: u64) -> Rows<D> {
        let rows = self.decide_park_rows(evaluation, base);
        rdna::consume_decision!(P, evaluation, "image.ledger.park.consume", rows)
    }

    fn park_rows(&mut self, base: u64) -> Rows<D> {
        let mut input = None;
        if D::WHAT_IF {
            self.diagnostics.what_if(|v| input = v.image_input(PARK_ROW, PARK_ROW.prerequisite));
        }
        let Some(input) = input else { return self.take_rows(base) };
        let mut batch = rdna::seal::WitnessBatch::default();
        let mut evaluation = Evaluation::<rdna::seal::On>::begin(&mut batch, || input);
        let rows = self.take_parked_rows(&mut evaluation, base);
        drop(evaluation);
        self.diagnostics.what_if(|v| v.push_image_batch(batch));
        rows
    }

    /// Puts the rows of a parked image back (it is the image at its base again).
    #[track_caller]
    pub(super) fn put_rows(&mut self, base: u64, rows: Rows<D>) {
        let mut input = None;
        if D::WHAT_IF {
            self.diagnostics.what_if(|v| input = v.image_input(RESTORE_ROW, RESTORE_ROW.prerequisite));
        }
        let Some(input) = input else { return self.restore_native_rows(base, rows) };
        let mut batch = rdna::seal::WitnessBatch::default();
        let mut evaluation = Evaluation::<rdna::seal::On>::begin(&mut batch, || input);
        self.put_restored_rows(&mut evaluation, base, rows);
        drop(evaluation);
        self.diagnostics.what_if(|v| v.push_image_batch(batch));
    }

    #[inline]
    fn decide_restore_rows<P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>, base: u64, rows: Rows<D>) {
        rdna::decide!(P, evaluation, "image.ledger.restore.applied", self.restore_native_rows(base, rows))
    }

    #[inline]
    fn put_restored_rows<P: EvaluationPolicy>(&mut self, evaluation: &mut Evaluation<'_, P>, base: u64, rows: Rows<D>) {
        let applied = self.decide_restore_rows(evaluation, base, rows);
        rdna::consume_decision!(P, evaluation, "image.ledger.restore.consume", applied)
    }

    #[track_caller]
    fn restore_native_rows(&mut self, base: u64, r: Rows<D>) {
        self.attempted.extend(r.attempted);
        self.stencil.extend(r.stencil);
        self.recorded.extend(r.recorded);
        self.refused.extend(r.refused);
        if r.named {
            self.named.insert(base);
        }
        self.writers.extend(r.writers);
        self.cover.extend(r.cover);
        self.color_stores.extend(r.color_stores);
        self.dropped.extend(r.dropped);
        if let Some(writers) = r.alias_writers {
            self.alias_writers = Some(writers);
        }
        self.diagnostics.restore(r.diagnostics);
        self.trace_snapshot_map(base, "restored", None, None);
    }

    /// Whether recorded writes are proven to have overwritten every texel of `level` of `base` in every layer of `layers`
    /// (first, count).
    pub(super) fn level_recorded(&self, base: u64, level: u32, layers: (u32, u32)) -> bool {
        layer_span(layers).all(|y| self.cover_full(&(base, level, y)))
    }

    /// The covers of `base` below layer `layers` (kept across the creation of an image over them).
    pub(super) fn cover_below(&self, base: u64, layers: u32) -> Vec<((u64, u32, u32), Cover)> {
        self.cover.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).filter(|(k, _)| k.2 < layers).map(|(k, v)| (*k, v.clone())).collect()
    }

    /// Replaces the covers of `base` below layer `layers` by `kept` (what [`WriteLedger::cover_below`] kept).
    pub(super) fn put_cover_below(&mut self, base: u64, layers: u32, kept: Vec<((u64, u32, u32), Cover)>) {
        let old: Vec<(u64, u32, u32)> = self.cover.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).filter(|(k, _)| k.2 < layers).map(|(k, _)| *k).collect();
        for k in old {
            self.cover.remove(&k);
        }
        self.cover.extend(kept);
        if layers > 0 { self.trace_snapshot_map(base, "restored_cover", None, None); }
    }

    pub(super) fn refuse_color_area(&mut self, base: u64, level: u32, layers: (u32, u32), rect: CoverRect, extent: (u32, u32)) {
        let span = Span { base, lo: level, hi: level, first: layers.0, count: layers.1 };
        self.note_span(span, false);
        let trace_writer = alias_binding::writer_event(base, self.track);
        if self.track && level == 0 && layers.0 == 0 { self.snapshot_maps.remove(&base); }
        self.attempted.insert((base, level));
        self.note_stencil(base, level);
        let loss = draw::attachment_loss_window(base, self.cmd);
        for y in layer_span(layers) {
            let key = (base, level, y);
            if let Some(window) = loss
                && cover::clip(rect, extent).is_some()
                && self.cover_full(&key)
            {
                self.trace_cover_loss(key, window, "refused_area", Some(rect), false);
            }
            if let Some(cover) = self.cover.remove(&key).and_then(|cover| cover.subtract(rect, extent)) {
                self.cover.insert(key, cover);
            }
            self.refused.insert(key);
            self.color_stores.remove(&key);
            if trace_writer {
                self.alias_writers.get_or_insert_with(|| Box::new(alias_binding::AliasWriters::new(base)))
                    .refuse(key, self.cmd, span);
            }
            if self.log_on {
                self.first_refused.entry(key).or_insert(self.cmd);
            }
        }
    }

    pub(super) fn color_store(&mut self, base: u64, level: u32, layers: (u32, u32), end: &Arc<super::super::draw::color_pass::End>, last: compute::At) {
        for layer in layer_span(layers) {
            let writer = self.color_stores.entry((base, level, layer)).or_insert_with(|| ColorStore::Raster { end: end.clone(), last });
            if let ColorStore::Raster { end: held, last: recent } = writer
                && Arc::ptr_eq(held, end)
            {
                *recent = last;
            } else {
                *writer = ColorStore::Raster { end: end.clone(), last };
            }
        }
    }

    pub(super) fn color_producer(&mut self, base: u64, levels: (u32, u32), layers: (u32, u32), producer: ColorStore) {
        for level in levels.0..=levels.1 {
            for layer in layer_span(layers) {
                self.color_stores.insert((base, level, layer), producer.clone());
            }
        }
    }

    pub(super) fn pending_color_store(&self, key: (u64, u32, u32)) -> bool {
        self.color_stores.get(&key).is_some_and(ColorStore::pending)
    }

    pub(super) fn last_color_store(&self, key: (u64, u32, u32)) -> Option<&ColorStore> {
        self.color_stores.get(&key)
    }

    /// DONT_CARE discarded every old channel, including any proof acquired
    /// between planning and recording. Keep the actual write and its stamp.
    pub(super) fn unprove_rgb_start(&mut self, key: (u64, u32, u32)) {
        if self.track && key.1 == 0 && key.2 == 0 { self.snapshot_maps.remove(&key.0); }
        if let Some(window) = draw::attachment_loss_window(key.0, self.cmd) {
            self.trace_cover_loss(key, window, "discard_rgb_start", None, false);
        }
        self.cover.remove(&key);
        self.color_stores.remove(&key);
    }

    /// An upload or ordered refill initializes a cell without being a game write this frame.
    #[track_caller]
    pub(super) fn initialize_cell(&mut self, key: (u64, u32, u32)) {
        self.initialize_created_cell(key, None);
    }

    #[track_caller]
    pub(super) fn initialize_created_cell(&mut self, key: (u64, u32, u32), since: Option<u64>) {
        // Never infer a generation from full coverage or inherit one from an old owner.
        if self.track && key.1 == 0 && key.2 == 0 {
            if let Some(g) = since {
                self.snapshot_maps.insert(key.0, g);
            } else {
                self.snapshot_maps.remove(&key.0);
            }
        }
        if D::SAVED_REPLAY && !self.split_owners.is_empty() { self.split_owners.remove(&key); }
        self.cover.insert(key, Cover::Full);
        self.color_stores.remove(&key);
        self.refused.remove(&key);
        if key.1 == 0 && key.2 == 0 {
            self.trace_snapshot_map(key.0, "initialized", None, None);
        }
    }

    /// Whether recorded writes are proven to have overwritten every texel of the (level, layer) `k`.
    pub(super) fn cover_full(&self, k: &(u64, u32, u32)) -> bool {
        self.cover.get(k).is_some_and(Cover::is_full)
    }

    /// Discard the proof when an image leaves the store without its contents being copied or parked.
    #[track_caller]
    pub(super) fn discard_cover(&mut self, base: u64) {
        self.trace_snapshot_map(base, "before_discard", None, None);
        self.snapshot_maps.remove(&base);
        if D::SAVED_REPLAY { self.split_owners.retain(|k, _| k.0 != base); }
        let keys: Vec<_> = self.cover.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).map(|(&key, _)| key).collect();
        let loss = draw::attachment_loss_window(base, self.cmd);
        for key in keys {
            if let Some(window) = loss {
                self.trace_cover_loss(key, window, "discard_cover", None, false);
            }
            self.cover.remove(&key);
        }
        let stores: Vec<_> = self.color_stores.range((base, 0, 0)..=(base, u32::MAX, u32::MAX)).map(|(&key, _)| key).collect();
        for key in stores {
            self.color_stores.remove(&key);
        }
    }

    /// The attachment read is bounded by a pixel rectangle in the actual rendered cell.
    /// Refused and alias writes remove the old cover before later writes can add proof again.
    pub(super) fn unproven_attachment(&self, k: (u64, u32, u32), rect: CoverRect, extent: (u32, u32), created: bool, incomplete: bool) -> Option<&'static str> {
        if self.pending_color_store(k) {
            return Some("color_attachment_store_pending");
        }
        self.settled_attachment_contents(&mut rdna::seal::Evaluation::off(), k, rect, extent, created, incomplete)
    }

    pub(super) fn settled_attachment_contents<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, k: (u64, u32, u32), rect: CoverRect,
        extent: (u32, u32), created: bool, incomplete: bool,
    ) -> Option<&'static str> {
        let result = self.attachment_contents_predicate(evaluation, k, rect, extent, created, incomplete);
        rdna::consume_decision!(P, evaluation, "draw.attachment.cell.contents", result)
    }

    fn attachment_contents_predicate<P: rdna::seal::EvaluationPolicy>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, k: (u64, u32, u32), rect: CoverRect,
        extent: (u32, u32), created: bool, incomplete: bool,
    ) -> Option<&'static str> {
        if self.cover.get(&k).is_some_and(|c| c.covers(rect, extent)) {
            rdna::decide!(P, evaluation, "draw.attachment.cell.covered", None)
        } else {
            let reason = unproven_name(false, self.refused.contains(&k), self.named.contains(&k.0), created, incomplete)
                .unwrap_or(hole::IMAGE_CONTENTS_UNPROVEN);
            rdna::decide!(P, evaluation, "draw.attachment.cell.uncovered", Some(reason))
        }
    }

    fn trace_cover_loss(&self, key: (u64, u32, u32), window: usize, path: &str, rect: Option<CoverRect>, drops_row: bool) {
        static REPORTS: draw::AttachmentLossBudget = draw::AttachmentLossBudget::new();
        let recorded = self.recorded.contains(&key);
        let full = self.cover_full(&key);
        if !full && !(recorded && (drops_row || self.cover.contains_key(&key) || self.color_stores.contains_key(&key))) {
            return;
        }
        if !REPORTS.take(window, full) { return; }
        let prior = self.last_color_store(key).and_then(ColorStore::at);
        crate::info!("NFRAME LIVE attachment_probe secondary loss window={window} cmd={} cell={key:x?} path={path} rect={rect:?} prior={prior:x?} recorded={recorded} full={full} dropped={} refused={}",
            super::compute::cmd_name(self.cmd), self.dropped.contains(&key), self.refused.contains(&key));
    }

    /// A write through another alias, or a creation over written bytes, took the proof of the (level, layer) `k`: what recorded
    /// writes covered of it no longer holds.
    #[track_caller]
    pub(super) fn unprove_cell(&mut self, k: &(u64, u32, u32)) {
        if let Some(writers) = self.alias_writers.as_mut() {
            writers.unprove(k);
        }
        if k.1 == 0 && k.2 == 0 {
            self.trace_snapshot_map(k.0, "before_unprove", None, None);
            self.snapshot_maps.remove(&k.0);
        }
        if let Some(window) = draw::attachment_loss_window(k.0, self.cmd) {
            self.trace_cover_loss(*k, window, "unprove_cell", None, true);
        }
        if D::SAVED_REPLAY { self.split_owners.remove(k); }
        if self.recorded.remove(k) {
            self.dropped.insert(*k);
            self.note_stencil(k.0, k.1);
        }
        self.cover.remove(k);
        self.color_stores.remove(k);
    }

    /// The first (level, layer) of `lo..=hi` and `layers` (first, count) of `base` whose contents nothing proved, with
    /// the name a reader of it is refused by ([`unproven_name`]). A level and layer is proven by a command that ran and
    /// wrote it this frame (and no writer of it was refused or skipped since), else by the save: the surface was made
    /// with no named holes and was not carried incomplete from an earlier frame. `created_holes` and `incomplete` are
    /// the surface's own.
    pub(super) fn unproven<'a>(&self, base: u64, lo: u32, hi: u32, layers: (u32, u32), created_holes: impl Into<CreatedHoles<'a>>, incomplete: bool) -> Option<(&'static str, u32)> {
        self.unproven_of(base, base, lo, hi, layers, created_holes, incomplete)
    }

    /// [`WriteLedger::unproven`] for a read through `key` of the surface at `base` (a depth image's stencil plane is named
    /// once of its own, by [`WriteLedger::read_needs_name_of`]).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn unproven_of<'a>(&self, base: u64, key: u64, lo: u32, hi: u32, layers: (u32, u32), created_holes: impl Into<CreatedHoles<'a>>, incomplete: bool) -> Option<(&'static str, u32)> {
        self.unproven_of_why(base, key, lo, hi, layers, created_holes, incomplete).map(|(n, l, _)| (n, l))
    }

    /// [`WriteLedger::unproven_of`] with whether the first unproven (level, layer) is so because a writer of it was refused
    /// or skipped.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn unproven_of_why<'a>(&self, base: u64, key: u64, lo: u32, hi: u32, layers: (u32, u32), created_holes: impl Into<CreatedHoles<'a>>, incomplete: bool) -> Option<(&'static str, u32, bool)> {
        let named = self.named.contains(&key);
        let holes: CreatedHoles<'a> = created_holes.into();
        (lo..=hi.max(lo)).find_map(|l| {
            layer_span(layers).find_map(|y| {
                let k = (base, l, y);
                let refused = self.refused.contains(&k);
                unproven_name(self.cover_full(&k) && !refused, refused, named, holes.at(l, y), incomplete).map(|n| (n, l, refused))
            })
        })
    }

    pub(super) fn observe_image_reads<'a>(&self, base: u64, key: u64, image: u64, lo: u32, hi: u32, layers: (u32, u32), created_holes: impl Into<CreatedHoles<'a>>, incomplete: bool, evidence: &mut super::issue::allwhy::Evidence) {
        let holes = created_holes.into();
        let named = self.named.contains(&key);
        for l in lo..=hi.max(lo) {
            for y in layer_span(layers) {
                let cell = (base, l, y);
                let observed = self.diagnostics.state();
                let writers = observed.and_then(|o| o.cells.get(&cell));
                let carried = observed.and_then(|o| o.carry.get(&(base, image, l, y)));
                let refused = self.refused.contains(&cell) || writers.is_some();
                let Some(name) = unproven_name(self.cover_full(&cell) && !refused && carried.is_none(), refused, named, holes.at(l, y), incomplete || carried.is_some()) else { continue };
                if refused {
                    evidence.dependency(name, writers.into_iter().flat_map(|cell| cell.writers.iter().copied()));
                } else if name == name::CARRY_INCOMPLETE {
                    if let Some(cell) = carried {
                        evidence.carried(name, cell.writers.iter().copied());
                    } else {
                        evidence.failure(name);
                    }
                } else {
                    evidence.failure(name);
                }
                evidence.detail(name, format!("mip:{l}:layer:{y}"));
            }
        }
    }

    /// A read of `base`: true once when a writer tried to write it and none of that was recorded, so the read sees
    /// contents the frame did not produce.
    pub(super) fn read_needs_name(&mut self, base: u64) -> bool {
        self.read_needs_name_of(base, base)
    }

    /// [`WriteLedger::read_needs_name`] for a read through `key` of the surface at `base` (a depth image's stencil
    /// plane is read by its own base and named once of its own).
    pub(super) fn read_needs_name_of(&mut self, base: u64, key: u64) -> bool {
        any_level(&self.attempted, base) && !any_layer(&self.recorded, base) && self.named.insert(key)
    }
}

/// The byte one proven fill still holds over all of `lo..hi`.
fn fill_in(fills: &[(u64, u64, u8)], lo: u64, hi: u64) -> Option<u8> {
    fills.iter().find(|&&(a, b, _)| a <= lo && hi <= b).map(|f| f.2)
}

/// The stencil value a proven whole-plane one-byte fill gives a depth image's stencil plane (guest base, bytes). A fill of
/// every byte of the plane with `b` makes the stencil of every sample `b` (the plane is one byte a texel). None when no
/// proven fill covers the whole plane, or when the bind's HTILE carries stencil: then the plane's memory is not the
/// stencil's contents.
pub(super) fn stencil_plane_fill(fills: &[(u64, u64, u8)], plane: (u64, u64), tiled: bool) -> Option<u8> {
    if tiled || plane.1 == 0 {
        return None;
    }
    fill_in(fills, plane.0, plane.0.saturating_add(plane.1))
}

/// Whether the image's stencil aspect holds what the plane's memory holds as far as buffer writes go: the image was cleared
/// to the byte a proven whole-plane fill still holds (a later write over the plane drops that proof). Without it, a
/// recorded buffer write over the plane is not in the image.
pub(super) fn stencil_plane_in_image(fills: &[(u64, u64, u8)], plane: (u64, u64), tiled: bool, image_fill: Option<u8>) -> bool {
    image_fill.is_some() && image_fill == stencil_plane_fill(fills, plane, tiled)
}

/// The refusal of a stencil-plane T# read: a recorded buffer write over the plane that the image does not hold.
pub(super) fn stencil_plane_refusal(gpu_written: bool, in_image: bool) -> Option<&'static str> {
    (gpu_written && !in_image).then_some(name::IMAGE_PLANE_BUFFER_WRITE)
}

/// The clear of the stencil aspect a whole-plane fill with `byte` is. The depth member is not read (the range's aspect is
/// STENCIL alone; Vulkan vkCmdClearDepthStencilImage: "pRanges is a pointer to an array of VkImageSubresourceRange structures that describe the range of mip levels, array layers, and aspects to be cleared").
pub(super) fn stencil_plane_clear(byte: u8) -> (vk::ClearDepthStencilValue, vk::ImageAspectFlags) {
    (vk::ClearDepthStencilValue { depth: 0.0, stencil: u32::from(byte) }, vk::ImageAspectFlags::STENCIL)
}

/// Guest address interpretation of an image's plane. AMD AddrLib's macro-tiled layout uses the swizzle
/// mode, element size, extent and mip count. Array layers repeat that layout at its slice stride.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Family {
    pub(super) format: vk::Format,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) volume_depth: Option<u32>,
    pub(super) levels: u32,
    pub(super) sw_mode: u32,
    /// The image holds 10_10_10_2 texels rotated into its Vulkan format (`NativeLayout::repack`): the same Vulkan format holds the
    /// guest's own bits for a 2_10_10_10 image, so the two are not one shape.
    pub(super) repack: bool,
    /// Samples per pixel: 1, or 2, 4 or 8 for a multisampled surface (`msaaimg`). Memory of another count is another layout.
    pub(super) samples: u32,
}

/// The bytes of a texel of the depth aspect of a depth format, when a colour image of the same-size float format can take the
/// plane by a buffer copy: D32_SFLOAT and D32_SFLOAT_S8_UINT are packed 32-bit float, D16_UNORM and D16_UNORM_S8_UINT 16-bit
/// unorm (Vulkan spec, "Depth/Stencil Aspect Copies"). Any other depth format (a 24-bit packing) is not taken.
pub(super) fn depth_aspect_texel(format: vk::Format) -> Option<u32> {
    format_table::guest_depth_bytes(format)
}

/// What the store knows of the image at a base, for [`reshape_of`].
#[derive(Clone, Copy, Debug)]
pub(super) struct HeldShape {
    pub(super) family: Family,
    pub(super) stencil: bool,
    /// A command fetched it for writing, or a writer of it was refused or skipped, in this frame, or recorded work of an
    /// earlier frame wrote it: the memory is no longer what the save holds.
    pub(super) wrote: bool,
    /// A recorded command (this frame's or an earlier frame's) wrote it: its bytes are what that work left, held by the image.
    /// Not set when every writer of it was refused or skipped: then the memory holds what those writers left, which nothing holds.
    pub(super) recorded: bool,
}

/// Small copy of the facts available at an actual reshape refusal. A bind is
/// not a recorded writer. Only the command of an exact write stamp is credited.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(in crate::gpu::native_frame) struct AliasConflict {
    site: &'static str,
    ask: AskedShape,
    owner: Family,
    layers: u32,
    range: Option<(u64, u64)>,
    native_made: bool,
    prior_shape_wrote: bool,
    metadata: bool,
    created_holes: bool,
    incomplete: bool,
    stale: bool,
    bound_only: Option<(u64, u64)>,
    held: Option<HeldShape>,
    transfer: Option<Transfer>,
    parked_shadow: Option<bool>,
    parked_count: usize,
    attempted: bool,
    first_recorded: Option<Cell>,
    first_refused: Option<Cell>,
    first_recorded_full: Option<bool>,
    first_recorded_color: Option<compute::At>,
    stamp: Option<u64>,
    recorded_cmd_span: Option<(u64, Span)>,
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Integration's ImageStore provider forwards to this persistent book.
    pub(in crate::gpu::native_frame) fn resource_history(&mut self) -> &mut dyn super::version::ResourceHistory {
        if self.retirement.live_retire {
            self.freshness.fresh.hold();
            self.contents.ledger.history.use_live_cpu();
        }
        &mut self.contents.ledger.history
    }

    /// Saved-command replay can install the same cursor interface with the
    /// captured map and host writes instead of consulting the live kernel.
    pub(in crate::gpu::native_frame) fn bind_resource_cpu_history(
        &mut self, cpu: Arc<dyn super::super::resource::CpuWriteHistory + Send + Sync>,
    ) {
        self.contents.ledger.history.set_cpu(cpu);
    }

    /// D/F can inspect the exact registered depth incarnation, including
    /// a parked candidate, under the existing image store lock.
    pub(in crate::gpu::native_frame) fn image_content_history(&self) -> &dyn super::version::ResourceHistory {
        &self.contents.ledger.history
    }

    /// Creation binds the exact surface it installed, after registering
    /// its immutable aspect layout and before exposing it to a consumer.
    pub(in crate::gpu::native_frame) fn bind_resource_view(
        &mut self, id: super::version::ImageId, surface: Surface,
    ) -> Result<(), &'static str> {
        if self.retirement.live_retire {
            self.freshness.fresh.hold();
            self.contents.ledger.history.use_live_cpu();
        }
        self.contents.ledger.history.bind_view(id, surface)
    }

    /// O has delivered every change and verified the unchanged portion
    /// of this cursor under the current mapping snapshot.
    pub(in crate::gpu::native_frame) fn refresh_resource_backing(
        &mut self, id: super::version::VersionId, region: super::version::Region,
        old: super::version::Backing, next: super::version::Backing,
    ) -> Result<(), &'static str> {
        self.contents.ledger.history.refresh_backing(id, region, old, next)
    }

    pub(in crate::gpu::native_frame) fn retire_resource_backing(
        &mut self, retirement: &super::super::resource::Retirement,
    ) -> Result<(), &'static str> {
        self.contents.ledger.history.retire_backing(retirement)
    }

    pub(in crate::gpu::native_frame) fn retire_resource_image(&mut self, image: vk::Image) {
        self.contents.ledger.history.retire_image(image);
    }

    /// Apply a replayed or observed mapping change against current receipts.
    /// Lost or changed backing removes just the affected physical pieces.
    pub(in crate::gpu::native_frame) fn remap_resource_backing(
        &mut self, changed: GuestRange, before: &[super::version::Backing], after: &[super::version::Backing],
    ) -> Result<(), &'static str> {
        use super::super::resource::ResourceHistory;
        let mut cuts = Vec::new();
        use super::super::resource::AliasInvalidation;
        self.with_resource_alias_plan(|aliases| aliases.remap(changed, before, after, &mut cuts))?;
        self.contents.ledger.history.invalidate(&cuts)
    }

    /// The caller has proved the source edges outside the lock. Revalidate
    /// every selected clip before retaining any of them for this reader.
    pub(in crate::gpu::native_frame) fn retain_image_sources(
        &mut self, sources: &[super::version::ImageSource], access: super::super::resource::Access,
    ) -> Result<(), &'static str> {
        use super::super::resource::Access;
        use super::version::SourceFrom;
        let Access::Gpu { op, .. } = access else {
            return Err("resource_gpu_access_required");
        };
        // A device value has no version to revalidate: it holds while the image's own record still says the block has no memory.
        for source in sources.iter().filter(|source| source.is_device_value()) {
            self.check_device_value_source(source.region)?;
        }
        let history = self.resource_history();
        for source in sources {
            if let SourceFrom::Version { backing, version } = source.from {
                history.revalidate(version, source.region, backing, access)?;
            }
        }
        for source in sources {
            if let SourceFrom::Version { version, .. } = source.from {
                history.retain(version, op.batch)?;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(in crate::gpu::native_frame) fn history_fixture_flip(&mut self) {
        self.begin_write_frame(&FrameStart {
            frame: usize::try_from(self.contents.frame_no).unwrap() + 1,
            changed: Arc::default(),
            prev: PrevWrites::default(),
            memory: Arc::default(),
        });
        self.contents.frame_no += 1;
    }

    #[cfg(test)]
    pub(in crate::gpu::native_frame) fn history_fixture_upload(
        &mut self, region: super::version::Region, backing: super::version::Backing,
    ) -> super::version::VersionId {
        self.contents.ledger.history.fixture_upload(region, backing)
    }

    #[cfg(test)]
    pub(in crate::gpu::native_frame) fn history_fixture_park(&mut self, image: vk::Image) {
        self.contents.ledger.history.set_active(image, false);
    }

    #[cfg(test)]
    pub(in crate::gpu::native_frame) fn history_fixture_lookup_release(
        &mut self, declaration: super::super::resource::WriteDeclaration,
        ticket: &super::super::resource::LookupTicket,
        result: &super::super::resource::LookupResult,
        region: super::version::Region, backing: super::version::Backing,
    ) -> Result<(), &'static str> {
        self.contents.ledger.history.fixture_lookup_release(declaration, ticket, result, region, backing)
    }

    #[cold]
    fn capture_reshape(&self, base: u64, ask: &AskedShape, owner: &Entry, site: &'static str,
        decision: Option<(HeldShape, Transfer)>, shadow: Option<bool>, parked: Option<&Rows<D>>) {
        let l = &self.contents.ledger;
        let keys = (base, 0, 0)..=(base, u32::MAX, u32::MAX);
        let (attempted, first_recorded, first_refused) = match parked {
            Some(rows) => (!rows.attempted.is_empty(), rows.recorded.first().copied(), rows.refused.first().copied()),
            None => (any_level(&l.attempted, base), l.recorded.range(keys.clone()).next().copied(), l.refused.range(keys).next().copied()),
        };
        // The active ledger cannot attribute a parked owner's bytes.
        let active = first_recorded.filter(|_| parked.is_none());
        let stamp = l.latest.get(&base).copied().filter(|_| parked.is_none());
        let recorded_cmd_span = stamp.and_then(|s| l.home_writes.as_ref()?.iter().rev()
            .find(|(st, _, span)| *st == s && span.base == base)
            .map(|(_, cmd, span)| (*cmd, *span)));
        draw::alias_draw::conflict(l.cmd, base, AliasConflict {
            site, ask: *ask, owner: family_of(owner), layers: owner.layers, range: owner.range,
            native_made: owner.native_made, prior_shape_wrote: owner.prior_shape_wrote, metadata: owner.metadata,
            created_holes: owner.any_created_holes(), incomplete: owner.incomplete, stale: owner.stale,
            parked_count: self.contents.parked.get(&base).map_or(0, Vec::len),
            bound_only: owner.bound_writer, held: decision.map(|d| d.0), transfer: decision.map(|d| d.1),
            parked_shadow: shadow, attempted, first_recorded, first_refused,
            first_recorded_full: active.map(|key| l.cover_full(&key)),
            first_recorded_color: active.and_then(|key| l.last_color_store(key).and_then(ColorStore::at)),
            stamp, recorded_cmd_span,
        });
    }
}


impl AliasConflict {
    pub(in crate::gpu::native_frame) fn recorded_cmd(&self) -> Option<String> {
        self.recorded_cmd_span.map(|(cmd, _)| super::compute::cmd_name(cmd))
    }
}

/// What a bind or a T# asks of a base.
#[derive(Clone, Copy, Debug)]
pub(super) struct AskedShape {
    pub(super) family: Family,
    pub(super) stencil: bool,
    /// A T# reading the depth plane of the depth image held at the base (a float texture of the image's own size over
    /// its depth format family): the held image holds it, the depth rules decide.
    pub(super) plane_of_held: bool,
    /// A colour bind or a store through the T#: it writes. Else it reads.
    pub(super) write: bool,
}

/// What the store does with a request of another shape at a base that already holds an image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Reshape {
    /// The image fits, or the request reads the held depth image's own plane (the depth, level and layer checks decide):
    /// nothing here.
    Keep,
    /// The parked image `i` of that shape becomes the image of the base (its contents are the memory's: nothing wrote
    /// the memory since).
    Restore(usize),
    /// A new image of this shape is made and the held one is parked. `unproven`: a command wrote the held one, so the
    /// memory is not the save's and the new image's contents are named unproven until a recorded write.
    New { unproven: bool },
    /// As [`Reshape::New`], and the parked image `i` of the shape is dropped first: a writer overwrote its memory.
    Replace(usize),
    /// `surface_alias_mismatch`: a read of memory a command wrote through another shape.
    Refuse,
}

/// One memory block used as two images in one frame (the title's 0x10d54d0000 is a 1024x1024 R32 array for one command
/// and the 1920x1080 RGBA16F scene target for others). A PC engine gives each use its own `VkImage` and never reads the
/// bytes one image's writer left through another image's format: Vulkan leaves the contents of an image undefined after
/// its memory is written through a different image (Vulkan spec, "Memory Aliasing"). So:
/// * a shape the base had before comes back as its own image, when no other shape's writer ran since;
/// * a shape the base never had is a new image, made as a first touch is (from the save: nothing wrote the held one),
///   or with its contents named unproven (a command wrote the held one, the save does not say what is there now);
/// * a read of a shape that a recorded writer of another shape overwrote is `surface_alias_mismatch`; a write of such a
///   shape makes it a new image whose contents are unproven, and so does a read after writers of another shape that were all
///   refused or skipped (their refusal names the bytes).
///
/// Single-plane depth images, colour images, textures and volumes can each have their own `VkImage`. A matching depth
/// read uses the held image's depth aspect. Changes involving a separate stencil plane stay with the plane checks.
/// Vulkan, Memory Aliasing: "they interpret the contents of the memory in consistent ways, and data written to one
/// alias can be read by the other alias" under the identical-image conditions. Changing shape here creates a separate
/// allocation, so the previous image or the original bytes must prove the new image's contents.
pub(super) fn reshape_of(held: &HeldShape, ask: &AskedShape, parked: &[(Family, bool)]) -> Reshape {
    if held.family == ask.family || (ask.plane_of_held && !ask.write) {
        return Reshape::Keep;
    }
    if held.stencil || ask.stencil || ask.plane_of_held {
        return Reshape::Keep;
    }
    match parked.iter().position(|(f, _)| *f == ask.family) {
        Some(i) => {
            if !(parked[i].1 || held.wrote) {
                Reshape::Restore(i)
            } else if ask.write {
                Reshape::Replace(i)
            } else {
                Reshape::Refuse
            }
        }
        None if ask.write => Reshape::New { unproven: held.wrote },
        // Only refused or skipped writers wrote the held shape: the memory holds what they would have written, which is the
        // writer's refusal to name; a read through the other shape is a new image with unproven contents.
        None if held.wrote && held.recorded => Reshape::Refuse,
        None if held.wrote => Reshape::New { unproven: true },
        None => Reshape::New { unproven: false },
    }
}

/// The name a read of memory a command wrote through another shape (`Reshape::Refuse`) is refused by. A native engine moves the bytes
/// between the two images by the transfer `upload::transfer_between` decides (a direct copy, or a write back and a refill through the
/// arena); a transfer Vulkan leaves undefined here is refused by its own name (`image_refill_depth_range`, `image_refill_depth_packing`),
/// and where a transfer is decided but not yet made the read stays `surface_alias_mismatch` (R18 steps 2 to 4 make it). Cost: a few
/// comparisons, once per refused read.
pub(super) fn reshape_refusal(held: &Family, ask: &Family, caps: TransferCaps) -> &'static str {
    match transfer_between(held, ask, caps) {
        Transfer::Refuse(n) => n,
        Transfer::Direct | Transfer::ViaArena => name::SURFACE_ALIAS,
    }
}

/// Whether the held shape's latest writers ran (`HeldShape::recorded`): a recorded write or a native image, with no refused
/// or skipped writer since (a recorded write clears the ledger's refused rows).
pub(super) fn held_recorded(recorded_rows: bool, native_made: bool, refused_rows: bool) -> bool {
    (recorded_rows || native_made) && !refused_rows
}

/// The shape of the memory an image holds.
pub(super) fn family_of(e: &Entry) -> Family {
    Family { format: e.format, width: e.width, height: e.height, volume_depth: e.volume.then_some(e.depth), levels: e.levels, sw_mode: e.sw_mode, repack: e.layout.as_ref().is_ok_and(|l| l.repack), samples: e.samples }
}

/// The shape a T# asks for.
pub(super) fn family_of_spec(s: &TextureSpec) -> Family {
    Family { format: s.format, width: s.t.width, height: s.t.height, volume_depth: (s.dim == Dim::D3).then_some(s.depth), levels: s.levels, sw_mode: s.t.sw_mode, repack: s.layout.as_ref().is_ok_and(|l| l.repack), samples: s.samples }
}

/// Whether a surface native made is only partly right at the end of a frame: a writer of it was refused or skipped (`refused`:
/// the image store's own record), or the frame left a skipped command that may have written anywhere, or one of the
/// frame's refused or skipped commands wrote or should have written its guest memory (`range`, and a depth image's stencil
/// plane `plane`) or it by base (the replay's taint book). A writer that ran with every input proven leaves nothing to
/// name: its contents are what the commands that ran wrote.
pub(super) fn carried_incomplete(prev: &PrevWrites, base: u64, range: Option<(u64, u64)>, plane: Option<(u64, u64)>, refused: bool) -> bool {
    let meets = |(start, len): (u64, u64)| prev.ranges.overlaps(start, start.saturating_add(len));
    refused || prev.unknown_writer || prev.surfaces.contains(&base) || range.map_or(prev.ranges.len() > 0, meets) || plane.is_some_and(meets)
}

/// The refusal name for a command that runs and reads a surface, or None when the contents are proven. A surface a
/// recorded command wrote this frame is proven. Otherwise it is unproven when a writer of it was refused or skipped
/// (`skipped`), when it was made with named holes (`created_holes`: the hole pattern is what it holds), or when
/// it was carried from a frame that wrote it incompletely (`incomplete`). `named`: its `read_before_write` is named.
pub(super) fn unproven_name(recorded: bool, skipped: bool, named: bool, created_holes: bool, incomplete: bool) -> Option<&'static str> {
    if recorded || !(skipped || created_holes || incomplete) {
        return None;
    }
    Some(if skipped || named { hole::READ_BEFORE_WRITE } else if incomplete && !created_holes { name::CARRY_INCOMPLETE } else { hole::IMAGE_CONTENTS_UNPROVEN })
}

/// Whether any 64 KiB block of `changed` overlaps the guest range `start..start + len`.
pub fn meets_block(changed: &Arc<BTreeSet<u64>>, start: u64, len: u64) -> bool {
    const BLOCK: u64 = super::file_host::BLOCK_BYTES;
    changed.range((start & !(BLOCK - 1))..start.saturating_add(len)).next().is_some()
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// Removes `lo..hi` from the proven fills (a write was recorded there).
    pub(super) fn fills_subtract(&mut self, lo: u64, hi: u64) {
        if self.refills.fills.is_empty() {
            return;
        }
        let mut out = Vec::with_capacity(self.refills.fills.len() + 1);
        for &(a, b, v) in &self.refills.fills {
            if b <= lo || a >= hi {
                out.push((a, b, v));
                continue;
            }
            if a < lo {
                out.push((a, lo, v));
            }
            if b > hi {
                out.push((hi, b, v));
            }
        }
        self.refills.fills = out;
    }

    /// A recorded write through the surface at `base` of `extent` (levels and layers; None: not named) leaves a proven fill of
    /// the bytes it reached standing only around them: the surface's whole memory for an extent not named or one the layout does
    /// not give (`Entry::reach`), else the spans of the levels and layers written (a superset of the bytes they cover, so
    /// never less than the write reached). A surface with no range or none held: nothing. Cost: nothing while no fill is held,
    /// else one span per layer written and one pass over the held fills for each.
    pub(super) fn fills_subtract_written(&mut self, base: u64, extent: Extent) {
        if self.refills.fills.is_empty() {
            return;
        }
        let Some(e) = self.active.surfaces.get(&base) else { return };
        let Some((b, l)) = e.range else { return };
        match e.reach(extent) {
            Reach::Unknown => self.fills_subtract(b, b + l),
            Reach::Spans(spans) => {
                for (lo, hi) in spans {
                    self.fills_subtract(lo, hi);
                }
            }
        }
    }

    /// Notes `lo..hi` filled with `byte` (over whatever was proven there before).
    pub(super) fn fills_add(&mut self, lo: u64, hi: u64, byte: u8) {
        self.fills_subtract(lo, hi);
        self.refills.fills.push((lo, hi, byte));
        self.refills.fills.sort();
        let mut merged: Vec<(u64, u64, u8)> = Vec::with_capacity(self.refills.fills.len());
        for &f in &self.refills.fills {
            match merged.last_mut() {
                Some(l) if l.2 == f.2 && f.0 <= l.1 => l.1 = l.1.max(f.1),
                _ => merged.push(f),
            }
        }
        self.refills.fills = merged;
    }

    /// The byte a proven fill still holds over all of `lo..hi`.
    pub(super) fn fill_over(&self, lo: u64, hi: u64) -> Option<u8> {
        fill_in(&self.refills.fills, lo, hi)
    }

    pub(super) fn fill_line(&mut self, line: String) {
        if self.frame_census.fill_lines.len() < 96 && !self.frame_census.fill_lines.contains(&line) {
            self.frame_census.fill_lines.push(line);
        }
    }

    /// Every layer of the surface at `base` (first, count): one when the store holds none.
    pub(super) fn whole_layers(&self, base: u64) -> (u32, u32) {
        (0, self.active.surfaces.get(&base).map_or(1, |e| e.layers))
    }

    pub(super) fn facts(&self, base: u64) -> Option<SurfaceFacts> {
        let e = self.active.surfaces.get(&base)?;
        Some(SurfaceFacts { made: e.made, format: e.format, width: e.width, height: e.height, levels: e.levels, layers: e.layers, sw_mode: e.sw_mode, samples: e.samples, volume: e.volume, written: self.wrote(base, e) })
    }

    /// The base of the image whose memory `base` is: the depth image's own base for its stencil plane, else `base`.
    pub(super) fn canon(&self, base: u64) -> u64 {
        match self.depth_bindings.stencil_of.get(&base) {
            Some(d) if self.active.surfaces.contains_key(d) => *d,
            _ => base,
        }
    }

    /// Whether the image `e` at `base` was fetched for writing, or a writer of it refused or skipped, in this frame, or
    /// recorded work of an earlier frame wrote it (the save of a later frame is the authority on the rest: a parked image
    /// that comes back goes through `touch`, which keeps it only when the save still proves its bytes).
    pub(super) fn wrote(&self, base: u64, e: &Entry) -> bool {
        any_level(&self.contents.ledger.attempted, base) || e.native_made || e.prior_shape_wrote
    }

    /// What the device offers the transfers between images: the device's own report (Vulkan features and extensions it enabled), or the
    /// report a test gave (no device opened: the extension is not offered, the named fallback). `VK_EXT_depth_range_unrestricted` as the device enabled it; `VK_KHR_maintenance8` is not enabled, so a depth
    /// cell is never copied to a colour cell directly (the buffer route is used). Cost: one field read.
    pub(super) fn transfer_caps(&self) -> TransferCaps {
        self.refills.transfer_caps.unwrap_or_else(|| {
            let ctx = crate::gpu::vk::try_ctx();
            TransferCaps {
                // The multisample kernels exist on this device (`msaaimg::available` asks the context: never called without one).
                msaa_kernels: ctx.is_some() && super::msaaimg::available(),
                // What the device lists for the multisample routes (asked once; nothing without a device).
                msaa_route: if ctx.is_some() { super::msaaroute::device_caps() } else { Default::default() },
                ..TransferCaps::of_device(ctx.and_then(|c| c.direct.as_ref()).is_some_and(|d| d.capabilities.depth_range_unrestricted))
            }
        })
    }

    /// What the device offers the multisample plane move between a depth image and its colour image (`plane_msaa.rs`): the device's report, or the
    /// report a test gave. Cost: one field read, the device's offer read once.
    pub(super) fn plane_msaa_offer(&self) -> plane_msaa::PlaneMsaaOffer {
        self.refills.plane_msaa.unwrap_or_else(plane_msaa::PlaneMsaaOffer::of_device)
    }

    /// The family and parked facts [`reshape_of`] decides on for `base`; None when no image is held there.
    pub(super) fn reshape_facts(&self, base: u64) -> Option<(HeldShape, Vec<(Family, bool)>)> {
        let e = self.active.surfaces.get(&base)?;
        // `recorded`: the latest writers of the held shape ran. A refused or skipped writer since the last recorded write (the
        // ledger's `refused` rows, which a recorded write clears) left bytes nobody proves, whatever shape it wrote: a read of
        // another shape then is of unproven contents, which that writer's refusal names (`reshape_of`), not a cross-format read
        // of recorded bytes.
        let held = HeldShape { family: family_of(e), stencil: e.aspect.contains(vk::ImageAspectFlags::STENCIL), wrote: self.wrote(base, e), recorded: held_recorded(any_layer(&self.contents.ledger.recorded, base), e.native_made, any_layer(&self.contents.ledger.refused, base)) };
        let parked = self.contents.parked.get(&base).map(|v| v.iter().map(|p| (family_of(&p.e), p.shadowed)).collect()).unwrap_or_default();
        Some((held, parked))
    }

    /// Parks the image at `base` with its ledger rows. A writer of it overwrote the memory of every image parked before.
    fn park_current(&mut self, base: u64) {
        let wrote = self.active.surfaces.get(&base).is_some_and(|e| self.wrote(base, e));
        // The memory that writer reached, for the shadow book (`parked_shadow`); a writer with no range reached bytes of unknown place.
        let reach: Vec<(u64, u64)> = match self.active.surfaces.get(&base) {
            Some(e) if wrote => e.backing_ranges().map(|(b, l)| (b, b.saturating_add(l))).collect(),
            _ => Vec::new(),
        };
        let reach = if wrote && reach.is_empty() { vec![(0, u64::MAX)] } else { reach };
        let Some(cur) = self.surf_remove(&base) else { return };
        self.contents.ledger.history.set_active(cur.image, false);
        let rows = self.contents.ledger.park_rows(base);
        let image = cur.image.as_raw();
        let Contents { parked, parked_shadow, .. } = &mut self.contents;
        let list = parked.entry(base).or_default();
        if wrote {
            for p in list.iter_mut() {
                p.shadowed = true;
                note_shadow(parked_shadow, (base, p.e.image.as_raw()), &reach);
            }
        }
        list.push(Parked { e: cur, rows, shadowed: false });
        // A new book for the image parked now (a null handle names no one image: its book only grows).
        if image != 0 {
            parked_shadow.insert((base, image), Vec::new());
        }
        parked_shadow.retain(|&(b, i), _| parked.get(&b).is_some_and(|l| l.iter().any(|p| p.e.image.as_raw() == i)));
    }

    /// Makes the base hold the image the request needs (see [`reshape_of`]): `Ok(Some(unproven))` when a new image is to be
    /// made now (the base holds none; the caller makes it and calls [`NativeImages::unprove`] when `unproven`).
    pub(super) fn reshape(&mut self, base: u64, ask: &AskedShape) -> Result<Option<bool>, &'static str> {
        self.admit_reshape(&mut rdna::seal::Evaluation::off(), base, ask)
    }

    #[inline(always)]
    pub(super) fn admit_reshape<P: rdna::seal::EvaluationPolicy>(&mut self, evaluation: &mut rdna::seal::Evaluation<'_, P>,
        base: u64, ask: &AskedShape,
    ) -> Result<Option<bool>, &'static str> {
        let reshape = self.reshape_predicate(evaluation, base, ask);
        rdna::consume_decision!(P, evaluation, "draw.target.reshape_alias.consume", reshape)
    }

    #[inline]
    fn reshape_predicate<P: rdna::seal::EvaluationPolicy>(&mut self, evaluation: &mut rdna::seal::Evaluation<'_, P>,
        base: u64, ask: &AskedShape,
    ) -> Result<Option<bool>, &'static str> {
        let Some(e) = self.active.surfaces.get(&base) else {
            if let Some(p) = self.contents.parked.get(&base).and_then(|parked| parked.iter().find(|p| p.shadowed || p.e.native_made || p.e.prior_shape_wrote || !p.rows.attempted.is_empty())) {
                if self.contents.ledger.track && draw::alias_draw::stop_enabled() {
                    self.capture_reshape(base, ask, &p.e, "parked_writer", None, Some(p.shadowed), Some(&p.rows));
                }
                return rdna::decide!(P, evaluation, "draw.target.reshape_alias.parked_writer", Err(name::SURFACE_ALIAS));
            }
            return rdna::decide!(P, evaluation, "draw.target.reshape_alias.new_base", Ok(None));
        };
        if family_of(e) == ask.family || (ask.plane_of_held && !ask.write) {
            return rdna::decide!(P, evaluation, "draw.target.reshape_alias.same_family", Ok(None));
        }
        // Two shapes bound for writing by one command would both report their writes to the same ledger row.
        if ask.write && e.bound_writer == Some((self.contents.frame_no, self.contents.ledger.cmd)) {
            if self.contents.ledger.track && draw::alias_draw::stop_enabled() {
                self.capture_reshape(base, ask, e, "bound_writer", None, None, None);
            }
            return rdna::decide!(P, evaluation, "draw.target.reshape_alias.bound_writer", Err(name::SURFACE_ALIAS));
        }
        let Some((held, parked)) = self.reshape_facts(base) else { return Ok(None) };
        // A read of another shape can create a fresh interpretation only
        // after its original image has actually been written back. It has no
        // parked slot to replace. Use the ordinary New path and its ledger.
        let mut tail = None;
        let verdict = match reshape_of(&held, ask, &parked) {
            Reshape::Refuse if !ask.write && self.refills.refill.reshape_synced == Some(base)
                && self.read_reshape_served_synced(base, ask) => match self.parked_tail(base, ask) {
                    // ALIAS-14 f: a parked image of the shape holds the bytes past the held range; it comes back instead of a new image.
                    Some(Ok(t)) => {
                        let i = t.index;
                        tail = Some(t);
                        Reshape::Restore(i)
                    }
                    // G487 carry (unit N2c): a tail the gate cannot place or prove is not a reason to refuse the read. The new image is made from the arena
                    // (the parked image's own bytes outside the held range were written back where the store can, `sync_held_tail`), counted
                    // `stand_in:parked_tail_owed` beside `surface_alias_mismatch`. Under carry the gate names no refusal, this is the same answer for any it
                    // might. Strict, run-all stand-ins and replays keep `Refuse`.
                    Some(Err(_)) if self.carrying() => {
                        self.owe_read("parked_tail_owed", base);
                        Reshape::New { unproven: true }
                    }
                    Some(Err(_)) => Reshape::Refuse,
                    None => Reshape::New { unproven: true },
                },
            other => other,
        };
        match verdict {
            Reshape::Keep => rdna::decide!(P, evaluation, "draw.target.reshape_alias.keep", Ok(None)),
            // reshape_of only returns Refuse for read-only shapes. Target
            // binding passes write = true on every reshape request.
            Reshape::Refuse => {
                let caps = self.transfer_caps();
                let why = reshape_refusal(&held.family, &ask.family, caps);
                if why == name::SURFACE_ALIAS && self.contents.ledger.track && draw::alias_draw::stop_enabled() {
                    // A missing match beyond the first 32 parked shapes is inconclusive.
                    let shadow = parked.iter().take(32).find(|(f, _)| *f == ask.family).map(|(_, shadow)| *shadow);
                    let route = transfer_between(&held.family, &ask.family, caps);
                    self.capture_reshape(base, ask, e, "read_after_other_shape", Some((held, route)), shadow, None);
                }
                Err(why)
            }
            Reshape::Restore(i) => {
                let p = self.contents.parked.get_mut(&base).map(|v| v.remove(i)).ok_or(name::SURFACE_ALIAS)?;
                self.contents.ledger.log_removal(base, "reshape Restore: park_current took the held image's rows, the parked image's rows put back".to_string());
                self.park_current(base);
                self.contents.ledger.put_rows(base, p.rows);
                self.contents.ledger.history.set_active(p.e.image, true);
                self.surf_insert(base, p.e);
                if let Some(t) = tail {
                    self.owe_held_tail(base, t);
                }
                rdna::decide!(P, evaluation, "draw.target.reshape_alias.restored", Ok(None))
            }
            Reshape::Replace(i) => {
                if let Some(p) = self.contents.parked.get_mut(&base).map(|v| v.remove(i)) {
                    self.retire_resource_image(p.e.image);
                    self.bury(p.e);
                }
                self.contents.ledger.log_removal(base, "reshape Replace: park_current took the held image's rows (the new image is unproven)".to_string());
                self.park_current(base);
                rdna::decide!(P, evaluation, "draw.target.reshape_alias.replaced", Ok(Some(true)))
            }
            Reshape::New { unproven } => {
                self.contents.ledger.log_removal(base, format!("reshape New (unproven {unproven}): park_current took the held image's rows"));
                self.park_current(base);
                rdna::decide!(P, evaluation, "draw.target.reshape_alias.parked", Ok(Some(unproven)))
            }
        }
    }

    /// Create a new interpretation. If Vulkan creation fails, put back the image and write rows the reshape parked.
    pub(super) fn create_reshaped(&mut self, io: &mut Io<'_>, plan: Plan, reshaped: Option<bool>) -> Result<(), &'static str> {
        self.admit_create_reshaped::<false, _>(&mut rdna::seal::Evaluation::off(), io, plan, reshaped, false, None)
    }

    #[inline(always)]
    pub(super) fn admit_create_reshaped<const MARK: bool, P: rdna::seal::EvaluationPolicy>(&mut self, evaluation: &mut rdna::seal::Evaluation<'_, P>,
        io: &mut Io<'_>, plan: Plan, reshaped: Option<bool>, plain_attachment: bool,
        target: Option<(u8, &mut super::super::issue::allwhy::what_if::wifdraw::Visit<'_>)>,
    ) -> Result<(), &'static str> {
        let result = self.create_reshaped_predicate::<MARK, P>(evaluation, io, plan, reshaped, plain_attachment, target);
        rdna::consume_decision!(P, evaluation, "draw.target.create_reshape.admission", result)
    }

    fn create_reshaped_predicate<const MARK: bool, P: rdna::seal::EvaluationPolicy>(&mut self, evaluation: &mut rdna::seal::Evaluation<'_, P>,
        io: &mut Io<'_>, plan: Plan, reshaped: Option<bool>, plain_attachment: bool,
        target: Option<(u8, &mut super::super::issue::allwhy::what_if::wifdraw::Visit<'_>)>,
    ) -> Result<(), &'static str> {
        let base = plan.base;
        let why = 'creation: {
            let mixed_eligible = plain_attachment && plan.made == Made::Color && plan.skip_layers == 0
                && plan.start_hole.is_none() && plan.dcc_clear.is_none();
            if let Err(why) = self.create_with_target::<MARK>(io, plan, target) {
                if reshaped.is_some() {
                    if let Some(p) = self.contents.parked.get_mut(&base).and_then(Vec::pop) {
                        self.contents.ledger.put_rows(base, p.rows);
                        self.contents.ledger.history.set_active(p.e.image, true);
                        self.surf_insert(base, p.e);
                    }
                }
                break 'creation why;
            }
            if self.contents.ledger.log_on {
                self.trace_mixed_htile(base, io.arena);
            }
            let synced = self.refills.refill.reshape_synced.take() == Some(base);
            if reshaped == Some(true) && !synced {
                if self.trace_mixed_start_of(base) {
                    self.contents.ledger.log_removal(base, "mixed start not tried: replacement unsynced".to_string());
                }
                // A fill during creation cannot certify bytes after the preceding shape's writer (unless `reshape_sync` wrote the old shape back
                // to the arena first: the fill then read the writer's own bytes, ALIAS-14 e).
                self.contents.ledger.log_removal(base, "create_reshaped(Replace): take_rows after the creation, the new image unproven".to_string());
                self.contents.ledger.take_rows(base);
                self.unprove(base);
            } else if !self.contents.ledger.is_recorded(base) {
                // Made from the save over bytes another surface's writer wrote: the save does not hold them (the subresources those
                // writers reached; every one where a writer's extent is not known).
                let marks = self.marks_at_creation(base);
                let whole = matches!(marks.as_ref(), Some(alias::Marks::Whole));
                let reconstructed = if mixed_eligible && reshaped.is_none() && !whole {
                    match self.try_mixed_start(io, base) {
                        Ok(done) => done,
                        Err(why) => break 'creation why,
                    }
                } else {
                    if self.trace_mixed_start_of(base) {
                        self.contents.ledger.log_removal(base, format!("mixed start not tried: plain attachment {plain_attachment} eligible {mixed_eligible} reshaped {reshaped:?} whole alias mark {whole}"));
                    }
                    false
                };
                if let Some(marks) = marks.filter(|_| !reconstructed) {
                    // ALIAS-14: bytes a held writer's image holds are owed to the new image, not marked (`alias/creation.rs`).
                    let marks = self.creation_handoff(base, marks);
                    self.apply_marks(base, marks);
                }
            } else if self.trace_mixed_start_of(base) {
                self.contents.ledger.log_removal(base, "mixed start not tried: attachment already recorded".to_string());
            }
            self.early_readers_named(io, base);
            return rdna::decide!(P, evaluation, "draw.target.create_reshape.completed", Ok(()));
        };
        rdna::decide!(P, evaluation, "draw.target.create_reshape.refused", Err(why))
    }

    /// The image just made at `base` holds memory another shape's writer wrote: until a recorded write, its contents are
    /// unproven (a read of it is `image_contents_unproven`, a draw's destination read names it).
    fn unprove(&mut self, base: u64) {
        let mut pushed = false;
        if let Some(e) = self.active.surfaces.get_mut(&base) {
            e.created_holes = true;
            e.prior_shape_wrote = true;
            if super::alias::alias_needs_pending(e) {
                e.pending.push(hole::IMAGE_CONTENTS_UNPROVEN.to_string());
                pushed = true;
            }
        }
        if self.contents.ledger.log_on {
            let m = self.active.surfaces.get(&base).map(|e| e.made);
            self.contents.ledger.log_removal(base, format!("unprove (new shape over written memory): made {m:?} pending image_contents_unproven added {pushed}; created_holes now true"));
        }
    }

    /// A recorded write or fill of `lo..hi` happened: the memory of every parked image over it is no longer theirs.
    pub(super) fn shadow_parked(&mut self, lo: u64, hi: u64) {
        let Contents { parked, parked_shadow, .. } = &mut self.contents;
        for (&base, list) in parked.iter_mut() {
            for p in list.iter_mut() {
                if p.e.backing_ranges().any(|(b, l)| b < hi && lo < b.saturating_add(l)) {
                    p.shadowed = true;
                    note_shadow(parked_shadow, (base, p.e.image.as_raw()), &[(lo, hi)]);
                }
            }
        }
    }

    /// Takes the surface at `base` out of the store (its handles stay known to the recorder until the store goes).
    pub(super) fn retire(&mut self, base: u64) {
        if let Some(old) = self.surf_remove(&base) {
            self.retire_resource_image(old.image);
            if old.aspect == vk::ImageAspectFlags::COLOR {
                self.contents.ledger.discard_cover(base);
                // The colour image of a lent depth plane is gone: the lent depth image can never be taken back.
                self.drop_lend_of_colour(base, old.image);
            }
            // The surface's views take their table slots (and keys) out: a slot is handed out again only after the
            // fence of the last frame that used it (`bindless::Slots`).
            if let Some(mut table) = super::bindless::existing() {
                for v in old.views.values() {
                    table.release_view(*v);
                }
            }
            self.bury(old);
        }
        self.depth_bindings.stencil_of.retain(|_, d| *d != base);
    }

    pub(super) fn invalidate_unknown_color_writes(&mut self) {
        let color = |base| self.active.surfaces.get(&base).is_some_and(|e| e.aspect == vk::ImageAspectFlags::COLOR);
        self.contents.ledger.cover.retain(|(base, _, _), _| !color(*base));
        self.contents.ledger.color_stores.clear();
        let Contents { parked, parked_shadow, .. } = &mut self.contents;
        for (&base, list) in parked.iter_mut() {
            for p in list.iter_mut().filter(|p| p.e.aspect == vk::ImageAspectFlags::COLOR) {
                p.shadowed = true;
                // Writes of unknown place: the whole of the image's memory is shadowed.
                let whole: Vec<(u64, u64)> = p.e.backing_ranges().map(|(b, l)| (b, b.saturating_add(l))).collect();
                note_shadow(parked_shadow, (base, p.e.image.as_raw()), &whole);
            }
        }
    }

    /// Rolls the ending frame's write ledger forward while its image ownership is still available.
    /// `prev` is the frame that ended's executed-write view: each cell's producer is asked of it before the
    /// native carry decision, which still decides on the frame-start books.
    pub(super) fn visit_carried_cover(&self, f: &FrameStart, prev: Option<&super::super::issue::allwhy::WriterView>,
        scope: &mut super::super::issue::allwhy::what_if::Scope,
    ) {
        use super::super::issue::allwhy::what_if::wifdraw::CarryCheck;
        for &key in self.contents.ledger.cover.keys() {
            let (verdict, writer) = carried_cover_witnessed(self.active.surfaces.get(&key.0), false, key, f, prev, scope,
                || self.contents.ledger.color_stores.get(&key).is_some_and(ColorStore::pending));
            scope.draw_carry.push(CarryCheck { key, incarnation: 0, verdict, writer });
        }
        for (&base, list) in &self.contents.parked {
            for (i, p) in list.iter().enumerate() {
                for (key, _) in &p.rows.cover {
                    let key = *key;
                    let shadow = self.contents.parked_shadow.get(&(base, p.e.image.as_raw())).map(Vec::as_slice);
                    let shadowed = parked_cell_shadowed(p, shadow, key);
                    let (verdict, writer) = carried_cover_witnessed(Some(&p.e), shadowed, key, f, prev, scope,
                        || p.rows.color_stores.iter().any(|(k, store)| *k == key && store.pending()));
                    scope.draw_carry.push(CarryCheck { key, incarnation: i + 1, verdict, writer });
                }
            }
        }
    }

    pub(super) fn begin_write_frame(&mut self, f: &FrameStart) {
        // The frame's rows are about to expire: the levels they name are written for the life of the surface (`heldlevels.rs`).
        self.fold_written_levels();
        for (base, e) in self.active.surfaces.iter_mut() {
            // The frame's fills end with it: the stencil aspect no longer holds a fill's byte as a proof.
            e.stencil_fill = None;
            e.stencil_absorbed = false;
            if e.stencil_served.is_some() && e.stencil.is_some_and(|(b, l)| meets_block(&f.changed, b, l)) {
                e.invalidate_stencil_copy();
            }
            if self.contents.ledger.is_recorded(*base) {
                e.native_made = true;
            }
            // What native holds of a surface is complete only where every command that may have written it ran.
            if e.native_made && carried_incomplete(&f.prev, *base, e.range, e.stencil, any_layer(&self.contents.ledger.refused, *base) || e.metadata_range().is_some_and(|(b, l)| f.prev.ranges.overlaps(b, b.saturating_add(l)))) {
                e.incomplete = true;
            }
            // A surface made from the save's GPU texels that no command recorded a write to: the device holds those texels, unless
            // a command of the frame that did not run (or one that was fetched for writing and not recorded) may have written it.
            if e.saved_gpu && !e.native_made && carried_incomplete(&f.prev, *base, e.range, e.stencil, any_layer(&self.contents.ledger.refused, *base) || e.metadata_range().is_some_and(|(b, l)| f.prev.ranges.overlaps(b, b.saturating_add(l))) || any_level(&self.contents.ledger.attempted, *base)) {
                e.incomplete = true;
            }
            // Memory something other than a recorded image write changed since the session started (a shader, copy or DMA write to a
            // buffer over it, a CPU write, a block whose bytes changed, another surface's write over the same memory): the save's
            // texels are not what it holds.
            if e.saved_gpu && !e.native_made && !e.incomplete {
                let meets = |(start, len): (u64, u64)| f.memory.overlaps(start, start.saturating_add(len)) || self.contents.session_written_ranges.overlaps(start, start.saturating_add(len));
                if e.range.is_none() && f.memory.len() > 0 || e.backing_ranges().any(meets) {
                    e.incomplete = true;
                }
            }
            e.stale |= e.range.is_none() || e.backing_ranges().any(|(b, l)| meets_block(&f.changed, b, l));
        }
        // The surfaces this frame wrote or tried to write no longer hold the save's texels.
        let l = &self.contents.ledger;
        let mut now: BTreeSet<u64> = l.attempted.iter().map(|k| k.0).chain(l.recorded.iter().map(|k| k.0)).chain(l.refused.iter().map(|k| k.0)).collect();
        // The frame's write rows expire, but a parked image can keep the contents it proved.
        for (base, list) in self.contents.parked.iter_mut() {
            for p in list.iter_mut() {
                if !p.rows.attempted.is_empty() || !p.rows.recorded.is_empty() || !p.rows.refused.is_empty() {
                    now.insert(*base);
                }
                if !p.rows.recorded.is_empty() {
                    p.e.native_made = true;
                    if carried_incomplete(&f.prev, *base, p.e.range, p.e.stencil, !p.rows.refused.is_empty() || p.e.metadata_range().is_some_and(|(b, l)| f.prev.ranges.overlaps(b, b.saturating_add(l)))) {
                        p.e.incomplete = true;
                    }
                }
                let mut cover = std::mem::take(&mut p.rows.cover);
                let mut color_stores = std::mem::take(&mut p.rows.color_stores);
                let shadow = self.contents.parked_shadow.get(&(*base, p.e.image.as_raw())).map(Vec::as_slice);
                cover.retain(|(key, _)| carried_cover_cell(&mut rdna::seal::Evaluation::off(), Some(&p.e), parked_cell_shadowed(p, shadow, *key), *key, f,
                    || color_stores.iter().any(|(k, store)| k == key && store.pending())).is_ok());
                color_stores.retain(|(key, store)| !store.pending() && !parked_cell_shadowed(p, shadow, *key) && attachment::keeps_cover(&p.e, *key, f));
                let mut rows = Rows { cover, color_stores, ..Rows::default() };
                if D::ENABLED && !p.shadowed {
                    rows.diagnostics = std::mem::take(&mut p.rows.diagnostics);
                    self.contents.ledger.diagnostics.advance_parked(&mut rows.diagnostics, *base, p.e.image);
                }
                p.rows = rows;
                // The next frame's save says what the memory holds at its start; the image's own first touch checks it against that.
                p.shadowed = false;
                p.e.stale |= p.e.range.is_none() || p.e.backing_ranges().any(|(b, l)| meets_block(&f.changed, b, l));
            }
        }
        for b in &now {
            let shapes = self.active.surfaces.get(b).into_iter().chain(self.contents.parked.get(b).into_iter().flatten().map(|p| &p.e));
            for (start, len) in shapes.flat_map(Entry::backing_ranges) {
                self.contents.session_written_ranges.add(start, start.saturating_add(len));
            }
        }
        self.contents.session_written.extend(now);
        // `written()` and the final copy mean this frame's own writes. Content proof for the same
        // retained colour image survives independently of its write stamps and attempted writes.
        let mut cover = std::mem::take(&mut self.contents.ledger.cover);
        let mut color_stores = std::mem::take(&mut self.contents.ledger.color_stores);
        cover.retain(|key, _| carried_cover_cell(&mut rdna::seal::Evaluation::off(), self.active.surfaces.get(&key.0), false, *key, f,
            || color_stores.get(key).is_some_and(ColorStore::pending)).is_ok());
        color_stores.retain(|key, store| !store.pending() && cover.contains_key(key));
        let history = std::mem::take(&mut self.contents.ledger.history);
        let mut next = Ledger { history, cover, color_stores, log_on: self.contents.ledger.log_on, cmd: Unrun::NO_CMD, ..Ledger::default() };
        if D::ENABLED {
            next.diagnostics = std::mem::take(&mut self.contents.ledger.diagnostics);
            next.diagnostics.carry_frame_rows(&self.active.surfaces);
        }
        self.stencil_marks_new_frame(f, &mut next.homes);
        self.contents.ledger = next;
    }

    /// A surface made in an earlier frame of a session, asked for the first time in this one: kept, kept named, or
    /// replaced by a new one made from the save (see [`first_touch`]). `use_compressed`: this frame's registers say its contents
    /// are DCC or HTILE compressed, which native does not use (the save cannot give them either); a surface that is compressed by its
    /// own entry ([`Entry::compressed`]) is treated the same, whatever this use says (`dccflag.rs`).
    pub(super) fn touch(&mut self, io: &mut Io<'_>, base: u64, same_spec: bool, use_compressed: bool) {
        let Some(e) = self.active.surfaces.get(&base) else { return };
        if e.touched == self.contents.frame_no {
            return;
        }
        // A surface of an earlier frame whose whole memory a recorded dispatch filled since: made again (cleared).
        let refilled = self.touch_refilled(e, use_compressed);
        let layers = self.touch_layers(io.arena, base, e, use_compressed);
        let facts = TouchFacts { same_spec, native_made: e.native_made, saved_gpu: e.saved_gpu, layers: &layers, created_holes: e.any_created_holes(), stale: e.stale, incomplete: e.incomplete };
        let verdict = if refilled { Touch::Replace } else { first_touch(&facts) };
        let slot = match verdict {
            Touch::Keep => 0,
            Touch::KeepNamed => 1,
            Touch::Replace => 2,
        };
        self.frame_census.touches[slot] += 1;
        if facts.native_made {
            self.frame_census.touches_native[slot] += 1;
        }
        match verdict {
            Touch::Replace => self.retire(base),
            t => {
                let frame_no = self.contents.frame_no;
                let Some(e) = self.active.surfaces.get_mut(&base) else { return };
                e.touched = frame_no;
                // What the names `pending` held (and what an earlier carry held) is what `carry_incomplete` stands for (`heldlevels.rs`, `hole_owner`).
                let carried = refill::heldlevels::carried_names(&e.pending, &e.carried);
                e.pending.clear();
                e.deferred.clear();
                e.carried.clear();
                if t == Touch::KeepNamed {
                    e.pending.push(name::CARRY_INCOMPLETE.to_string());
                    e.carried = carried;
                }
            }
        }
    }

    /// Notes which other surfaces share guest bytes with the surface at `base` (its range against theirs): the base of a
    /// surface that another shape's bytes lie in is not the base of those bytes' image. Cost: once per image made, one
    /// pass over the surfaces.
    pub(super) fn link_overlaps(&mut self, base: u64) {
        // A new image at a base puts no home of its own (its initial clear or upload is the ledger's stamp only): the last write's key
        // names the surface, not the image, so the next write of the same extent is no repeat (`alias_write_by`).
        self.contents.ledger.homes.forget_last();
        if let Some(old) = self.aliases.overlap.remove(&base) {
            for b in old {
                if let Some(v) = self.aliases.overlap.get_mut(&b) {
                    v.retain(|x| *x != base);
                }
            }
        }
        let Some(current) = self.active.surfaces.get(&base) else { return };
        let partners: Vec<u64> = self.active.surfaces.iter().filter(|(b, e)| {
            **b != base && current.backing_ranges().any(|(lo, len)| {
                e.backing_ranges().any(|(rb, rl)| rb < lo.saturating_add(len) && lo < rb.saturating_add(rl))
            })
        }).map(|(b, _)| *b).collect();
        for b in &partners {
            self.aliases.overlap.entry(*b).or_default().push(base);
        }
        if !partners.is_empty() {
            self.aliases.overlap.insert(base, partners);
        }
    }

    /// The image at `base` shares bytes another surface's write changed: its contents are unproven (a read of it is
    /// `image_contents_unproven`) until a write of its own is recorded. It is not a same-base shape change, so its own
    /// base's reshape rule still sees the image as it was.
    pub(super) fn unprove_shared(&mut self, base: u64) {
        let mut pushed = false;
        if let Some(e) = self.active.surfaces.get_mut(&base) {
            e.created_holes = true;
            pushed = super::alias::mark_alias_pending(&self.contents.ledger.diagnostics, e);
        }
        if self.contents.ledger.log_on {
            let m = self.active.surfaces.get(&base).map(|e| e.made);
            let partners: Vec<String> = self.aliases.overlap.get(&base).map(|ps| ps.iter().map(|b| format!("{b:#x}(wrote {})", self.active.surfaces.get(b).is_some_and(|e| self.wrote(*b, e)))).collect()).unwrap_or_default();
            self.contents.ledger.log_removal(base, format!("unprove_shared: made {m:?} pending image_contents_unproven added {pushed}; created_holes now true (whole image); overlap partners {partners:?}"));
        }
    }

    /// Whether the guest range holds bytes a recorded command wrote and every one of those bytes was written again by a skipped
    /// command (`voided`).
    pub(super) fn voided_over(&self, arena: &dyn Arena, base: u64, len: u64) -> bool {
        let pieces = arena.gpu_written_pieces(GuestRange { base, len });
        !pieces.is_empty() && pieces.iter().all(|&(a, b)| self.refills.voided.covers(a, b))
    }
}


/// An unplaceable shadow remains protective. A placed shadow costs only
/// the parked cells whose own backing intersects it.
fn parked_cell_shadowed<D: ImageDiagnostics>(
    parked: &Parked<D>, shadow: Option<&[(u64, u64)]>, key: Cell,
) -> bool {
    if !parked.shadowed {
        return false;
    }
    let e = &parked.e;
    if e.stale || e.depth_layout.is_some() || e.aspect != vk::ImageAspectFlags::COLOR {
        return true;
    }
    let Some(shadow) = shadow.filter(|spans| !spans.is_empty()) else { return true };
    let Some((lo, hi)) = e.cell_span(key.1, key.2).filter(|&(lo, hi)| lo < hi) else { return true };
    shadow.iter().any(|&(start, end)| start < hi && lo < end)
}

#[test]
fn history_parked_carry_only_drops_touched_layers() {
    use super::alias::tests::entry;
    use crate::gpu::native_frame::detile::{NativeLayout, SurfaceDesc};

    let base = 0x10000;
    let layout = NativeLayout::for_game(&SurfaceDesc {
        sw_mode: 27, format: 56, width: 512, height: 512,
        levels: 1, slices: 2, linear_pitch: None,
    }).unwrap();
    let stride = layout.slice_size;
    let mut e = entry(base, layout, 1, 2, Made::Color);
    e.image = vk::Image::from_raw(9);
    let mut store = NativeImages::new();
    store.contents.parked_shadow.insert((base, 9), vec![(base, base + stride)]);
    store.contents.parked.insert(base, vec![Parked {
        e, shadowed: true,
        rows: Rows { cover: vec![((base, 0, 0), Cover::Full), ((base, 0, 1), Cover::Full)], ..Rows::default() },
    }]);
    store.history_fixture_flip();
    let parked = store.contents.parked.get_mut(&base).unwrap();
    assert_eq!(parked[0].rows.cover.len(), 1);
    assert_eq!(parked[0].rows.cover[0].0, (base, 0, 1));
    parked[0].shadowed = true;
    store.contents.parked_shadow.remove(&(base, 9));
    store.history_fixture_flip();
    assert!(store.contents.parked[&base][0].rows.cover.is_empty());
    store.contents.parked.clear();
}

#[inline(always)]
fn carried_cover_cell<P: rdna::seal::EvaluationPolicy>(evaluation: &mut rdna::seal::Evaluation<'_, P>,
    entry: Option<&Entry>, shadowed: bool, key: (u64, u32, u32), frame: &FrameStart,
    pending: impl FnOnce() -> bool,
) -> Result<(), &'static str> {
    if shadowed {
        return Err("carried_cover_parked_incarnation_shadowed");
    }
    let entry = entry.ok_or("carried_cover_active_image_missing")?;
    attachment::admit_carried_cover(evaluation, entry, key, frame)?;
    if pending() { Err("carried_cover_store_pending") } else { Ok(()) }
}

/// The cell's producer in the previous frame's executed-write log supplies the T input of the carry decision.
/// Bytes with no single producer take the named refusal and are decided unsealed. A cell with no guest span has no
/// writer to attribute: the decision is sealed on the absent span, which only the predicate's `missing_span` stop
/// can close (lead decision 12-11, fixm3b1b).
pub(in crate::gpu::native_frame::images) fn carried_cover_witnessed(entry: Option<&Entry>, shadowed: bool,
    key: (u64, u32, u32), frame: &FrameStart, prev: Option<&super::super::issue::allwhy::WriterView>,
    scope: &mut super::super::issue::allwhy::what_if::Scope, pending: impl FnOnce() -> bool,
) -> (Result<(), &'static str>, Option<&'static str>) {
    use super::super::issue::allwhy::what_if::wifdraw::attach_t;
    let held = entry.filter(|_| !shadowed);
    let writer = match prev.zip(held) {
        Some((view, e)) => match attachment::carried_cover_read(e, key) {
            Some((bytes, read)) => attach_t::carried_cover_evaluation(scope, view, bytes, read),
            None => Ok(attach_t::carried_cover_absent_evaluation(scope, key)),
        },
        None => Ok(None),
    };
    match writer {
        Ok(Some(mut evaluation)) => (carried_cover_cell(&mut evaluation, entry, shadowed, key, frame, pending), None),
        Ok(None) => (carried_cover_cell(&mut rdna::seal::Evaluation::off(), entry, shadowed, key, frame, pending), None),
        Err(why) => (carried_cover_cell(&mut rdna::seal::Evaluation::off(), entry, shadowed, key, frame, pending), Some(why)),
    }
}
