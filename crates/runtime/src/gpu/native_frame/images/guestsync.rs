//! Guest-layout bytes of images, for buffer readers.
//!
//! A `VkImage` in optimal tiling owns its memory layout (Vulkan, "Memory Aliasing": reading an optimal-tiling image's memory through
//! a buffer is undefined), so a shader or draw that reads guest memory through a buffer (an indirect argument, a V#, a texel buffer,
//! a pointer, an index or a vertex fetch) never sees an image's texels through the arena's device copy. A native PC engine copies
//! explicitly: image to tight rows (`vkCmdCopyImageToBuffer`), then the rows into the console's address order (`tile_native`, the exact
//! inverse of `detile_native`), in the arena's buffer, before the reader.
//!
//! Which bytes are newer is decided by stamps, one clock for buffer and image writes (`arena::write_stamp`): the image's latest recorded
//! write (`WriteLedger::latest`; 0 for the contents the save holds of it, or a frame earlier) against the buffer writes over the layer
//! (`Arena::gpu_written_newer`, `gpu_written_none_newer`). The image newer: sync. The arena newer: nothing (round 8's detile fill serves a
//! later image read of those bytes). Neither orderable: `image_two_homes`. The engine's own registry of images (`surfaces`) gives the
//! bounds, so an image made during the frame is found as one the save names is; the save's hole list is one more input (a hole base
//! no image covers is `image_guest_layout_unknown`, or `image_guest_bytes_compressed` for DCC and HTILE: no image, so no plain contents).
//!
//! A depth surface gives the depth plane's guest bytes (`guest_plane`: Z_16 and Z_32_FLOAT texels, the depth aspect copied unconverted, in the
//! depth plane's own swizzle layout; `image_guest_depth_plane_served`); the stencil plane is separate memory and stays refused by name. A
//! compressed surface with newer buffer writes over only part of a layer is merged piecewise like an uncompressed one
//! (`image_guest_bytes_compressed_merged`). Cost: a sync of a depth or merged layer is the colour sync's, plus one `guest_plane` match per layer
//! judged; counts are added only when the census tool asked.
//!
//! A DCC or HTILE surface (`Entry::compressed`) whose newest bytes are the engine's image is given like an uncompressed one: the engine
//! keeps no compression, its image holds the plain contents, and a reader gets them in the guest layout (`image_guest_bytes_compressed_as_plain`
//! counts the layers; best evidence, G391: PAL and Mesa decompress before raw access, the DCC encoding is not public). Cost: the same as
//! an uncompressed sync, plus one flag test and one add per synced surface when the census tool asked.
//!
//! Cost. The queries are one sorted lookup per buffer reader (the registry's index is built again only when a surface came or went)
//! and, for each surface that meets the range, per layer one walk of the arena's stamped writes inside the layer. A sync costs, per
//! layer, one copy and one dispatch per mip, two global barriers per sync call, and a device staging buffer of the layers' bytes held to
//! the frame's fence: about 3 times the layers' bytes moved (image read, rows written and read, guest bytes written).

use super::*;

#[path = "fresh.rs"]
pub(super) mod fresh;

#[derive(Default)]
pub(super) struct GuestReads {
    /// A number that changes whenever a surface is inserted or taken out (`surf_insert`, `surf_remove`) or made larger: the sorted index of
    /// the surfaces' guest ranges (`guestsync::Homes`) is built again when it differs.
    pub(super) surf_epoch: u64,
    /// The sorted index of the surfaces' guest ranges, for the buffer readers' queries (`guestsync`).
    pub(super) homes: parking_lot::Mutex<Homes>,
    /// The frame's buffer readers over memory no surface of the store held when they ran and no recorded write covered: (first byte, end).
    /// Pushed by a reader that is kept, read by `early_readers_named` when an image is made over a save-named GPU base. No lock: one queue
    /// thread uses the store at a time.
    pub(super) readers: std::cell::RefCell<Vec<(u64, u64)>>,
    /// This frame's syncs of image bytes into the arena (`guestsync`): images, layers, guest bytes written.
    pub(super) syncs: [u64; 3],
}

/// The sorted index of the surfaces' guest ranges.
#[derive(Default)]
pub(super) struct Homes {
    epoch: u64,
    built: bool,
    /// (first byte, end, base of the surface), sorted.
    spans: Vec<(u64, u64, u64)>,
    /// The greatest end among `spans[..=i]`: a backward scan from a position stops when it reaches no further than the query.
    reach: Vec<u64>,
    aux: Vec<(u64, u64, bool)>,
    aux_reach: Vec<u64>,
}

#[cfg(test)]
impl Homes {
    pub(super) fn assert_cold(&self) {
        let Self { epoch, built, spans, reach, aux, aux_reach } = self;
        assert_eq!(*epoch, 0);
        assert!(!built);
        assert_eq!((spans.capacity(), reach.capacity(), aux.capacity(), aux_reach.capacity()), (0, 0, 0, 0));
    }
}

/// Guest synchronization counters owned by an issue replay image store.
#[derive(Default)]
pub(super) struct Counts {
    /// The tool asked for this frame's counts.
    on: bool,
    /// The frame's reader queries (`guest_sync_owed`): all, those over memory a registered surface has, those that owed a sync.
    queries: [std::cell::Cell<u64>; 3],
    /// The layers asked about, by verdict: the arena's, the image's, refused.
    verdicts: [std::cell::Cell<u64>; 3],
    /// The layers of compressed surfaces (`Entry::compressed`) a sync gave as plain guest-layout bytes (`image_guest_bytes_compressed_as_plain`).
    plain: std::cell::Cell<u64>,
    /// The layers of compressed surfaces a sync gave in part only, the rest being newer buffer writes' (`image_guest_bytes_compressed_merged`).
    merged: std::cell::Cell<u64>,
    /// The layers of depth surfaces a sync gave as the depth plane's plain guest bytes (`image_guest_depth_plane_served`).
    depth: std::cell::Cell<u64>,
    /// The shader objects (by handle) the frame's draws and dispatches ran that store a scaled texel buffer format through the raw route
    /// (`texel_scaled_store_cvt_rule`): each module once. Kept only when the tool asked.
    scaled_modules: std::cell::RefCell<std::collections::BTreeSet<u64>>,
}

impl Counts {
    #[cfg(test)]
    pub(super) fn assert_cold(&self, census: bool) {
        let Self { on, queries, verdicts, plain, merged, depth, scaled_modules } = self;
        assert_eq!(*on, census);
        assert_eq!(Self::get(queries), [0; 3]);
        assert_eq!(Self::get(verdicts), [0; 3]);
        assert_eq!((plain.get(), merged.get(), depth.get()), (0, 0, 0));
        assert!(scaled_modules.borrow().is_empty());
    }

    pub(super) fn new(on: bool) -> Self { Self { on, ..Self::default() } }

    fn bump(c: &[std::cell::Cell<u64>; 3], i: usize) {
        c[i].set(c[i].get() + 1);
    }

    fn get(c: &[std::cell::Cell<u64>; 3]) -> [u64; 3] {
        [0, 1, 2].map(|i| c[i].get())
    }

    /// The selected recorder starts counting a new frame.
    pub(super) fn new_frame(&mut self) {
        for c in self.queries.iter().chain(self.verdicts.iter()) {
            c.set(0);
        }
        self.plain.set(0);
        self.merged.set(0);
        self.depth.set(0);
        self.scaled_modules.get_mut().clear();
    }

    /// The layers a sync gave as plain bytes of compressed surfaces this frame (the census row `image_guest_bytes_compressed_as_plain`).
    pub(super) fn plain(&self) -> u64 {
        self.plain.get()
    }

    /// The layers of compressed surfaces a sync gave merged with newer buffer writes this frame (the census row `image_guest_bytes_compressed_merged`).
    pub(super) fn merged(&self) -> u64 {
        self.merged.get()
    }

    /// The layers of depth surfaces a sync gave as the depth plane's guest bytes this frame (the census row `image_guest_depth_plane_served`).
    pub(super) fn depth(&self) -> u64 {
        self.depth.get()
    }

    /// A module that stores a scaled texel format by the ISA's float to integer rule (`images::name::TEXEL_SCALED_STORE_CVT_RULE`), once.
    pub(super) fn note_scaled_module(&self, handle: u64) {
        if self.on {
            self.scaled_modules.borrow_mut().insert(handle);
        }
    }

    /// The modules `note_scaled_module` counted this frame.
    pub(super) fn scaled_modules(&self) -> u64 {
        self.scaled_modules.borrow().len() as u64
    }

    /// Whether the counts are kept this frame.
    pub(super) fn on(&self) -> bool {
        self.on
    }

    /// Tests of other modules of the store: whether this store keeps its counts, whatever the census flag says.
    #[cfg(test)]
    pub(super) fn set_on(&mut self, on: bool) {
        self.on = on;
    }
}

/// Where the newest bytes of one layer of a surface are.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Verdict {
    /// The arena's device copy holds them (the layer was never written by the device, or a buffer write is newer than the image's).
    Arena,
    /// The image holds them, and its guest-layout bytes can be given exactly.
    Image,
    /// The image holds them, or the order is not provable, and the bytes cannot be given: the reader is refused by this name.
    Refuse(&'static str),
}

/// The parts of the layer `range` (offsets in it) that buffer writes newer than the image's own did not touch: `theirs` are those writes'
/// parts, sorted, merged and cut to the layer. The whole layer when there are none.
fn owned_parts(range: GuestRange, theirs: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let mut mine = Vec::new();
    let mut at = range.base;
    for &(a, b) in theirs {
        if a > at {
            mine.push((at - range.base, a - range.base));
        }
        at = at.max(b);
    }
    if at < range.base + range.len {
        mine.push((at - range.base, range.len));
    }
    mine
}

/// The aspect of a surface's image whose texels its guest layout describes, with the guest bytes of one texel of it; None when the engine gives
/// no guest bytes of the surface's image. A colour image: its colour aspect and the format's texel. A depth image (`Made::Depth`, or an image of
/// a depth format): the depth aspect, whose texel Vulkan fixes (spec, "Buffer and Image Addressing", depth/stencil aspect copies: the depth aspect of
/// `D16_UNORM` and `D16_UNORM_S8_UINT` is a 16-bit unorm, that of `D32_SFLOAT` and `D32_SFLOAT_S8_UINT` a 32-bit float, tightly packed), so the
/// copy to a buffer gives the console's Z_16 and Z_32_FLOAT texels unconverted. The stencil plane is memory of its own (`Entry::stencil`: its base,
/// its swizzle mode) and is not served: no write of the stencil aspect is recorded apart from the depth image's (`WriteLedger` has no planes), so
/// which bytes of it are newest is not proven (`image_guest_depth_unserved`). Any other depth format (a packed 24-bit depth, a stencil-only
/// image) has no guest layout of the console's depth formats: None.
pub(super) fn guest_plane(e: &Entry) -> Option<(vk::ImageAspectFlags, u32)> {
    if e.made != Made::Depth && !e.aspect.intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL) {
        return format_table::aspect_bytes(e.format, vk::ImageAspectFlags::COLOR).map(|bytes| (vk::ImageAspectFlags::COLOR, bytes));
    }
    if !e.aspect.contains(vk::ImageAspectFlags::DEPTH) {
        return None;
    }
    // An image held in another format than the guest's (`DepthLayout::conv`: a 24 bit or 16 bit unorm in a float or a 24 bit unorm, a stencil-only
    // surface in a combined format) is not the guest's bytes. A unorm held as another, of one sample, is given as the guest's words (the held texels
    // copied to the staging and converted there by the word-map kernel, `sync_to_arena_of`; Vulkan Fundamentals, fixed-point conversion): its guest
    // texel is the conversion's (2 or 4 bytes); every other is no guest plane (`image_guest_depth_unserved`, the name a 24 bit guest has always had).
    if e.depth_layout.is_some_and(|d| !d.guest_bytes_are_texels() && !(d.conv.word_mapped() && d.depth.is_some() && e.samples == 1)) {
        return None;
    }
    if let Some(bytes) = e.depth_layout.and_then(|d| d.conv.guest_texel_bytes()) {
        return Some((vk::ImageAspectFlags::DEPTH, bytes));
    }
    match e.format {
        vk::Format::D16_UNORM | vk::Format::D16_UNORM_S8_UINT => Some((vk::ImageAspectFlags::DEPTH, 2)),
        vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT => Some((vk::ImageAspectFlags::DEPTH, 4)),
        _ => None,
    }
}

/// The geometry of a surface's layers: (first byte, bytes of a layer, layers).
pub(super) fn geometry(e: &Entry) -> Option<(u64, u64, u32)> {
    let (lo, len) = e.range?;
    Some(match &e.layout {
        Ok(l) if l.slice_size > 0 => (lo, l.slice_size, if e.volume { 1 } else { e.layers.max(1) }),
        _ => (lo, len, 1),
    })
}

impl<D: ImageDiagnostics> NativeImages<D> {
    /// `HashMap::insert` of a surface, noted for the registry's index.
    pub(super) fn surf_insert(&mut self, base: u64, e: Entry) -> Option<Entry> {
        self.guest_reads.surf_epoch += 1;
        // The census row `detile_pipes_chip_wide`: one flag test a surface when the census tool did not ask.
        if self.census_on() && e.layout.as_ref().is_ok_and(|l| crate::gpu::native_frame::detile::pipes_chip_wide(l.sw, l.elem_log2)) {
            self.frame_census.pipes_wide.insert(base);
        }
        if self.contents.ledger.log_on {
            self.contents.ledger.log_removal(base, format!("surf_insert: image {:?} {}x{} pending {:?} created_holes {} incomplete {} native_made {} prior_shape_wrote {}", e.format, e.width, e.height, e.pending, e.created_holes, e.incomplete, e.native_made, e.prior_shape_wrote));
        }
        let image = e.image;
        let old = self.active.surfaces.insert(base, e);
        // Another image holds the bytes the surfaces over this one were left by its writes now: they keep today's mark.
        if old.as_ref().is_some_and(|o| o.image != image) {
            self.alias_source_left(base);
        }
        old
    }

    /// `HashMap::remove` of a surface, noted for the registry's index.
    pub(super) fn surf_remove(&mut self, base: &u64) -> Option<Entry> {
        self.guest_reads.surf_epoch += 1;
        if self.contents.ledger.log_on && self.active.surfaces.contains_key(base) {
            self.contents.ledger.log_removal(*base, "surf_remove: the image leaves the store (park, retire or take)".to_string());
        }
        let old = self.active.surfaces.remove(base);
        if old.is_some() {
            self.alias_source_left(*base);
        }
        old
    }

    /// The index of the surfaces' guest ranges, built again when a surface came, went or grew.
    fn index(&self) -> parking_lot::MutexGuard<'_, Homes> {
        let mut h = self.guest_reads.homes.lock();
        let epoch = self.guest_reads.surf_epoch.wrapping_add(self.contents.grown.wrapping_mul(1 << 32));
        if !h.built || h.epoch != epoch {
            let mut spans: Vec<(u64, u64, u64)> = self.active.surfaces.iter().filter_map(|(base, e)| e.range.map(|(lo, len)| (lo, lo.saturating_add(len), *base))).collect();
            spans.sort_unstable();
            let mut m = 0u64;
            h.reach = spans.iter().map(|s| {
                m = m.max(s.1);
                m
            }).collect();
            h.spans = spans;
            let mut aux: Vec<_> = self.active.surfaces.values().flat_map(|e| {
                e.stencil.map(|(b, l)| (b, b.saturating_add(l), false))
                    .into_iter().chain(e.metadata_range().map(|(b, l)| (b, b.saturating_add(l), true)))
            }).collect();
            aux.sort_unstable();
            let mut end = 0;
            h.aux_reach = aux.iter().map(|&(_, hi, _)| {
                end = end.max(hi);
                end
            }).collect();
            h.aux = aux;
            h.epoch = epoch;
            h.built = true;
        }
        h
    }

    /// The surfaces (by base) whose guest range meets `[a, b)`.
    fn over(&self, a: u64, b: u64) -> Vec<u64> {
        let h = self.index();
        let mut out = Vec::new();
        let mut i = h.spans.partition_point(|s| s.0 < b);
        while i > 0 && h.reach[i - 1] > a {
            i -= 1;
            if h.spans[i].1 > a {
                out.push(h.spans[i].2);
            }
        }
        out
    }

    fn auxiliary_meeting(&self, r: GuestRange) -> Option<(u64, &'static str)> {
        let h = self.index();
        let first = h.aux_reach.partition_point(|&end| end <= r.base);
        let stop = r.base.saturating_add(r.len);
        h.aux[first..].iter().take_while(|&&(a, _, _)| a < stop).find_map(|&(a, b, meta)| {
            (b > r.base).then_some((a.max(r.base), if meta { name::IMAGE_GUEST_BYTES_COMPRESSED } else { name::IMAGE_GUEST_DEPTH_UNSERVED }))
        })
    }

    /// The stamp of the latest recorded write of layer `layer` of the surface at `base` (0: none this frame; a volume is one layer).
    fn layer_stamp(&self, base: u64, e: &Entry, layer: u32) -> u64 {
        if e.volume {
            self.contents.ledger.latest.get(&base).copied().unwrap_or(0)
        } else {
            self.contents.ledger.latest_layer.get(&(base, layer)).copied().unwrap_or(0)
        }
    }

    /// Where the newest bytes of layer `layer` of the surface at `base` are, and whether the image's can be given. See the module doc.
    fn layer_verdict(&self, arena: &dyn Arena, base: u64, e: &Entry, layer: u32) -> Verdict {
        let v = self.layer_verdict_of(arena, base, e, layer);
        if self.census_on() {
            Counts::bump(&self.recorders.counts.verdicts, match v {
                Verdict::Arena => 0,
                Verdict::Image => 1,
                Verdict::Refuse(_) => 2,
            });
        }
        v
    }

    fn layer_verdict_of(&self, arena: &dyn Arena, base: u64, e: &Entry, layer: u32) -> Verdict {
        self.layer_verdict_with(arena, base, e, layer, msaaimg::available)
    }

    fn layer_verdict_with(&self, arena: &dyn Arena, base: u64, e: &Entry, layer: u32, msaa_available: impl FnOnce() -> bool) -> Verdict {
        let Some((lo, ss, layers)) = geometry(e) else { return Verdict::Arena };
        if layer >= layers {
            return Verdict::Arena;
        }
        // The image holds anything the arena's device copy lacks only if a command of this frame wrote it, or it holds the texels the save
        // took from the old core's GPU image, or what a command of an earlier frame wrote. An image made from the arena's own bytes and
        // never written is the arena's bytes.
        if !(self.contents.ledger.is_recorded(base) || e.saved_gpu || e.native_made) {
            return Verdict::Arena;
        }
        let lr = GuestRange { base: lo + u64::from(layer) * ss, len: ss };
        let stamp = self.layer_stamp(base, e, layer);
        if arena.gpu_written_newer(lr, stamp) {
            return Verdict::Arena;
        }
        // Buffer writes newer than the layer's image write over only part of it: the image's bytes are the memory's outside those parts
        // and the buffer's are inside them (`sync_to_arena_of` writes only the first). Writes of unknown extent give no parts: the order
        // of the two homes cannot be proven.
        if !arena.gpu_written_none_newer(lr, stamp) && arena.gpu_written_newer_pieces(lr, stamp).is_none() {
            return Verdict::Refuse(name::IMAGE_TWO_HOMES);
        }
        // A compressed surface (`Entry::compressed`: DCC or HTILE, by the frame-start hole or by a use) is the engine's own plain image: the engine
        // keeps no DCC or HTILE (a proven fast clear is a Vulkan clear of the image, `metaclear.rs`; draws and dispatches write texels), so the
        // image holds the surface's contents in plain form, and its guest-layout bytes are given as for an uncompressed image, counted
        // `image_guest_bytes_compressed_as_plain` (`sync_to_arena_of`). Sources: PAL and Mesa decompress (DCC decompress, HTILE expand, fast-clear
        // eliminate) before any raw access to the memory of a compressed surface, so what a raw reader of that memory means to see is the plain
        // contents; the DCC block encoding is not public, so the console's compressed bytes are not made. A recorded decompress or any buffer
        // write that covers the layer leaves the arena's bytes the memory's (the checks above). Contents nothing proved stay refused below
        // (`ledger.unproven`: the frame-start hole is a named hole until a command wrote every texel).
        // Buffer writes newer than the image's over only part of the layer: the same piecewise merge an uncompressed surface gets (the image's plain
        // bytes outside the written parts, the buffer's bytes inside them: `sync_to_arena_of` writes only the first), counted
        // `image_guest_bytes_compressed_merged`. Best evidence, G391: the buffer's bytes are the game's own writes over the memory, the newest by
        // the stamps, and the engine never writes them; the image's plain bytes are what a raw reader of the rest means to see (as above).
        // A depth surface (HTILE or not) gives the depth plane's plain texels by the same rule (`guest_plane`); a stencil plane is not one of them.
        let Some((aspect, plane_bytes)) = guest_plane(e) else { return Verdict::Refuse(name::IMAGE_GUEST_DEPTH_UNSERVED) };
        if aspect == vk::ImageAspectFlags::DEPTH {
            if let Err(why) = e.checked_plane(DsPlane::Depth, e.image, (0, e.levels), (layer, 1)) {
                return Verdict::Refuse(why);
            }
        }
        let Ok(layout) = &e.layout else { return Verdict::Refuse(name::IMAGE_GUEST_LAYOUT_UNKNOWN) };
        if u64::from(plane_bytes) != 1u64 << layout.elem_log2 {
            return Verdict::Refuse(name::IMAGE_GUEST_FORMAT);
        }
        if layout.thick.is_some() && layout.mips.iter().any(|m| m.tail.is_some()) {
            return Verdict::Refuse(name::IMAGE_GUEST_VOLUME_TAIL);
        }
        // A multisampled image is read back by the engine's own kernels (`msaaroute`: Vulkan's `vkCmdCopyImageToBuffer` takes only a one-sample image): by the
        // storage use the image was made with, or the attachment route's fetch, or (a depth plane) a scratch and a copy where the device reports them.
        // The kernels are asked only where the image's own route needs them (an observer's stand-in creates no pipeline). Cost: one comparison for a
        // one-sample image; a few for a multisampled one.
        if e.samples > 1 {
            let colour = !vkformat::is_depth_stencil(e.format);
            let caps = TransferCaps {
                msaa_kernels: e.msaa_storage && msaa_available(),
                msaa_route: if colour && e.msaa_storage { Default::default() } else { msaaroute::device_caps() },
                ..TransferCaps::default()
            };
            if let Some(why) = msaaroute::refusal(e, caps, msaaroute::Move::ToGuest) {
                return Verdict::Refuse(why);
            }
        }
        // Contents the image holds must be proven (a command that ran wrote them, or the save does), as for any read of them.
        if let Some((n, level, _)) = self.unproven_view(base, base, 0, e.levels.saturating_sub(1), (layer, 1)) {
            let unfilled = !(e.filled.0..=e.filled.1).contains(&level)
                && !e.holes_for_plane(DsPlane::Depth, (layer, 1)).at(level, layer);
            return Verdict::Refuse(if n == hole::IMAGE_CONTENTS_UNPROVEN && unfilled { name::TEXTURE_VIEW_UNFILLED } else { n });
        }
        // A level no upload and no command filled holds nothing of the memory's: it is not synced, and so the memory is not the image's.
        let mips = layout.mips.len();
        if mips > e.levels as usize || (0..mips as u32).any(|l| !(l >= e.filled.0 && l <= e.filled.1 || self.contents.ledger.level_recorded(base, l, (layer, 1)))) {
            return Verdict::Refuse(name::TEXTURE_VIEW_UNFILLED);
        }
        Verdict::Image
    }

    /// The first layer of the surface at `base` that overlaps `r` and is not the arena's, with its verdict.
    fn first_owed(&self, arena: &dyn Arena, base: u64, r: GuestRange) -> Option<(u32, Verdict)> {
        let e = self.active.surfaces.get(&base)?;
        let (lo, ss, layers) = geometry(e)?;
        let end = r.base.saturating_add(r.len);
        let first = (r.base.max(lo) - lo) / ss;
        let last = ((end.min(lo + ss * u64::from(layers)).saturating_sub(1)).saturating_sub(lo) / ss).min(u64::from(layers) - 1);
        (first..=last).map(|l| l as u32).find_map(|l| match self.layer_verdict(arena, base, e, l) {
            Verdict::Arena => None,
            v => Some((l, v)),
        })
    }

    /// The first GPU-image base of the save inside `r` that no surface of the store covers, with the refusal that names it: the arena's
    /// bytes there are not the memory's, and there is no layout to give an image's bytes by.
    fn uncovered_hole(&self, arena: &dyn Arena, r: GuestRange) -> Option<&'static str> {
        let end = r.base.saturating_add(r.len);
        let mut from = r.base;
        while let Some(b) = arena.gpu_image_from(from) {
            if b >= end {
                return None;
            }
            if self.over(b, b + 1).is_empty() {
                return Some(self.uncovered_name(arena, b));
            }
            from = b.checked_add(1)?;
        }
        None
    }

    /// The refusal for the GPU-image memory at `b` that no surface of the store covers. The base of a depth image's stencil plane (`stencil_of`)
    /// is not covered by the depth plane's range: the plane has its layout (R8 in `stencil_sw_mode`) but its newest bytes are not proven (see
    /// `guest_plane`), so it is named `image_guest_depth_unserved`, not a layout nobody knows.
    fn uncovered_name(&self, arena: &dyn Arena, b: u64) -> &'static str {
        match arena.save_hole_at(b) {
            Some("target_dcc" | "target_htile") => name::IMAGE_GUEST_BYTES_COMPRESSED,
            _ if self.depth_bindings.stencil_of.contains_key(&b) => name::IMAGE_GUEST_DEPTH_UNSERVED,
            _ => name::IMAGE_GUEST_LAYOUT_UNKNOWN,
        }
    }

    /// See [`ImageStore::guest_cut`].
    pub(super) fn guest_cut_of(&self, arena: &dyn Arena, base: u64) -> Option<u64> {
        let end = base.saturating_add(super::super::compute::UNBOUNDED_MAX);
        // The surfaces that reach above `base` inside the window a pointer can be bound to: the first of their layers above `base` whose
        // newest bytes are an image's is where the arena's bytes stop being the memory's.
        let mut best = self.auxiliary_meeting(GuestRange { base, len: end - base }).map(|(at, _)| at);
        for b in self.over(base.saturating_add(1), end) {
            let Some(e) = self.active.surfaces.get(&b) else { continue };
            let Some((elo, ss, layers)) = geometry(e) else { continue };
            for l in 0..layers {
                let at = elo + u64::from(l) * ss;
                if best.is_some_and(|c| at >= c) {
                    break;
                }
                if at > base && self.layer_verdict(arena, b, e, l) != Verdict::Arena {
                    best = Some(at);
                    break;
                }
                // A pointer inside a layer whose bytes cannot be given reads nothing of it: it is bound to no byte, every lane names itself.
                if at <= base && base < at + ss && matches!(self.layer_verdict(arena, b, e, l), Verdict::Refuse(_)) {
                    return Some(base);
                }
            }
        }
        // The save's own hole list is one more input: a GPU-image base at or above `base` is where the arena's bytes stop being the
        // memory's. A pointer that starts at such a base inside a surface the store holds is served by a sync of that surface (the cut
        // is above it); any other base cuts.
        let mut from = base;
        while let Some(b) = arena.gpu_image_from(from) {
            if best.is_some_and(|c| b >= c) {
                break;
            }
            let served = b == base && self.over(b, b + 1).into_iter().any(|s| self.first_owed(arena, s, GuestRange { base: b, len: 1 }).is_some_and(|(_, v)| v == Verdict::Image));
            if !served {
                best = Some(b);
                break;
            }
            from = b.checked_add(1).unwrap_or(u64::MAX);
            if from == u64::MAX {
                break;
            }
        }
        best
    }

    #[inline]
    pub(super) fn guest_sync_state(&self, arena: &dyn Arena, r: GuestRange) -> (bool, bool) {
        if r.len == 0 {
            return (false, false);
        }
        let end = r.base.saturating_add(r.len);
        let over = self.over(r.base, end);
        let met = !over.is_empty();
        let owed = over.into_iter().any(|b| self.first_owed(arena, b, r).is_some()) || self.auxiliary_meeting(r).is_some() || self.uncovered_hole(arena, r).is_some();
        (met, owed)
    }

    /// See [`ImageStore::guest_sync_owed`].
    pub(super) fn guest_sync_owed_of(&self, arena: &dyn Arena, r: GuestRange) -> bool {
        if r.len == 0 { return false; }
        let (met, owed) = self.guest_sync_state(arena, r);
        let end = r.base.saturating_add(r.len);
        // A reader that met no surface and read memory no recorded write covered read the arena's bytes of memory some image the store does not
        // hold yet may own: kept for when one is made (`early_readers_named`).
        let keep = !met && !owed && !arena.gpu_written_newer(r, 0);
        if self.census_on() {
            Counts::bump(&self.recorders.counts.queries, 0);
            if met {
                Counts::bump(&self.recorders.counts.queries, 1);
            }
            if owed {
                Counts::bump(&self.recorders.counts.queries, 2);
            }
        }
        // Kept without a cap: one (u64, u64) per buffer reader of the frame that met no surface and no write, so the list is as long as the
        // frame's own reader count (about 20 thousand: 320 KiB) and is emptied with the frame's end. One owner at a time (the store is used by
        // one queue thread at a time, the walk's baton): a plain push, no lock.
        if keep {
            self.guest_reads.readers.borrow_mut().push((r.base, end));
        }
        owed
    }

    /// The image just made at `base`: when the save names its memory GPU-image memory (a hole at the base), the buffer readers of this
    /// frame that ran earlier over memory above the base inside the range the image has are named once, `image_guest_read_before_registered`
    /// (a reader that contains the base was refused by `uncovered_hole`). Cost: one pass over the frame's kept readers per image made over a
    /// save-named GPU base.
    pub(super) fn early_readers_named(&mut self, io: &mut Io<'_>, base: u64) {
        let Some(e) = self.active.surfaces.get(&base) else { return };
        let Some((lo, len)) = e.range else { return };
        if !io.arena.save_hole_at(base).is_some_and(is_gpu_kind) {
            return;
        }
        let hi = lo.saturating_add(len);
        let n = self.guest_reads.readers.borrow().iter().filter(|&&(a, b)| a > lo && a < hi && b > lo).count();
        if n > 0 {
            io.holes.hole(Hole { name: name::IMAGE_GUEST_READ_BEFORE_REGISTERED.to_string(), addr: base, at: None, area: Some(Area { surface: base, x: 0, y: 0, w: e.width, h: e.height }), detail: Some(n.min(u32::MAX as usize) as u32), span: None });
        }
    }

    fn guest_sync_layers<const COLLECT: bool>(
        &self, arena: &dyn Arena, r: GuestRange,
    ) -> Result<Vec<(u64, Vec<u32>)>, &'static str> {
        let end = r.base.saturating_add(r.len);
        // The layers owed, by surface: every layer of a surface that meets `r` and whose newest bytes are the image's (a layer the arena
        // holds newest is left alone). A layer that cannot be given refuses the reader by its reason.
        let mut plan: Vec<(u64, Vec<u32>)> = Vec::new();
        for base in self.over(r.base, end) {
            let Some(e) = self.active.surfaces.get(&base) else { continue };
            let Some((lo, ss, layers)) = geometry(e) else { continue };
            let first = (r.base.max(lo) - lo) / ss;
            let last = ((end.min(lo + ss * u64::from(layers)).saturating_sub(1)).saturating_sub(lo) / ss).min(u64::from(layers) - 1);
            let mut owed = Vec::new();
            for l in (first..=last).map(|l| l as u32) {
                match self.layer_verdict(arena, base, e, l) {
                    Verdict::Arena => {}
                    Verdict::Image if COLLECT => owed.push(l),
                    Verdict::Image => {}
                    Verdict::Refuse(n) => return Err(n),
                }
            }
            if !owed.is_empty() {
                plan.push((base, owed));
            }
        }
        Ok(plan)
    }

    /// The buffer reader's preflight decision: nothing to give for an empty range, a refusal by name when an auxiliary buffer or a
    /// save hole no surface covers meets the range or a layer cannot be given exactly, else the layers owed (maybe none).
    #[inline]
    fn guest_sync_predicate<P: rdna::seal::EvaluationPolicy, const COLLECT: bool>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, arena: &dyn Arena, r: GuestRange,
    ) -> Result<Vec<(u64, Vec<u32>)>, &'static str> {
        if r.len == 0 {
            rdna::decide!(P, evaluation, "draw.stage.buffer_image_sync.empty", Ok(Vec::new()))
        } else if let Some(reason) = self.auxiliary_meeting(r).map(|(_, why)| why).or_else(|| self.uncovered_hole(arena, r)) {
            rdna::decide!(P, evaluation, "draw.stage.buffer_image_sync.range_refused", Err(reason))
        } else {
            let layers = self.guest_sync_layers::<COLLECT>(arena, r);
            if layers.is_ok() {
                rdna::decide!(P, evaluation, "draw.stage.buffer_image_sync.layers_given", layers)
            } else {
                rdna::decide!(P, evaluation, "draw.stage.buffer_image_sync.layer_refused", layers)
            }
        }
    }

    /// The decision as the draw (or the sync before a reader) adopts it.
    #[inline]
    pub(super) fn adopt_guest_sync<P: rdna::seal::EvaluationPolicy, const COLLECT: bool>(
        &self, evaluation: &mut rdna::seal::Evaluation<'_, P>, arena: &dyn Arena, r: GuestRange,
    ) -> Result<Vec<(u64, Vec<u32>)>, &'static str> {
        let result = self.guest_sync_predicate::<P, COLLECT>(evaluation, arena, r);
        rdna::consume_decision!(P, evaluation, "draw.stage.buffer_image_sync.consume", result)
    }

    #[inline]
    fn guest_sync_check<const COLLECT: bool, const OBSERVE: bool>(
        &self, arena: &dyn Arena, r: GuestRange,
    ) -> super::super::draw::ProductionCheck<Result<Vec<(u64, Vec<u32>)>, &'static str>> {
        let result = self.adopt_guest_sync::<rdna::seal::Off, COLLECT>(&mut rdna::seal::Evaluation::off(), arena, r);
        super::super::draw::ProductionCheck::new::<OBSERVE>("images/guestsync.rs::guest_sync_check", result,
            |result| result.as_ref().map(|_| ()).map_err(|&name| name))
    }

    pub(super) fn guest_sync_branch(&self, arena: &dyn Arena, r: GuestRange) -> super::super::draw::DrawBranch {
        self.guest_sync_check::<false, true>(arena, r).branch.expect("guest sync preflight was observed")
    }

    /// See [`ImageStore::guest_sync_refusal`].
    pub(super) fn guest_sync_refusal_of(&self, arena: &dyn Arena, r: GuestRange) -> Option<&'static str> {
        if r.len == 0 {
            return None;
        }
        // Other observers retain their historical layer-first reporting order.
        self.guest_sync_layers::<false>(arena, r).err()
            .or_else(|| self.auxiliary_meeting(r).map(|(_, why)| why))
            .or_else(|| self.uncovered_hole(arena, r))
    }

    pub(super) fn observe_guest_sync(&self, arena: &dyn Arena, r: GuestRange, evidence: &mut super::super::issue::allwhy::Evidence) {
        self.observe_guest_sync_with::<false>(arena, r, evidence);
    }

    /// The guest sync decision of `r` as the native path makes it, and the reasons after it as research lines. The native stop is the
    /// first refusal in the order of the decision this observer stands for: the refill's layer sync (`REFILL`, `decide_sync_requirement`
    /// over `guest_sync_refusal_of`) asks the layers first, then the auxiliary buffers, then the save holes; a reader's sync before it
    /// reads (`sync_to_arena_of` over `guest_sync_predicate`) asks the auxiliary buffers and the save holes first, then the layers. Only
    /// that stop is a failing rule (`Evidence::failure`); every other refusal the walk finds is a research line (`Evidence::research`,
    /// "after native stop at <stop>"), never a failing rule, a root or a sealed outcome. Returns the stop. Cost: run-all only, the walk
    /// it already made plus one small vector of the refused layers.
    pub(super) fn observe_guest_sync_with<const REFILL: bool>(&self, arena: &dyn Arena, r: GuestRange, evidence: &mut super::super::issue::allwhy::Evidence) -> Option<&'static str> {
        use super::super::issue::allwhy::what_if::wifimg::fence::{self as wf, Predicate};
        if r.len == 0 {
            return None;
        }
        let mut refused_layers: Vec<(&'static str, String)> = Vec::new();
        let end = r.base.saturating_add(r.len);
        for base in self.over(r.base, end) {
            let Some(e) = self.active.surfaces.get(&base) else { continue };
            let Some((lo, ss, layers)) = geometry(e) else { continue };
            let first = (r.base.max(lo) - lo) / ss;
            let last = ((end.min(lo + ss * u64::from(layers)).saturating_sub(1)).saturating_sub(lo) / ss).min(u64::from(layers) - 1);
            for layer in (first..=last).map(|l| l as u32) {
                let mut needs_pipeline = false;
                let answer = self.layer_verdict_with(arena, base, e, layer, || {
                    needs_pipeline = true;
                    true
                });
                if needs_pipeline {
                    evidence.unevaluated("image_guest_sync:msaa_copy_pipeline");
                }
                if let Verdict::Refuse(name) = answer {
                    refused_layers.push((name, format!("guest_sync:{base:#x}:layer:{layer}")));
                }
            }
        }
        let auxiliary = self.auxiliary_meeting(r).map(|(_, why)| why);
        let uncovered = self.uncovered_hole(arena, r);
        let range = [auxiliary, uncovered].into_iter().flatten().map(|why| (why, None));
        let layers = refused_layers.into_iter().map(|(why, at)| (why, Some(at)));
        let ordered: Vec<(&'static str, Option<String>)> = if REFILL { layers.chain(range).collect() } else { range.chain(layers).collect() };
        let mut stop = None;
        for (why, at) in ordered {
            match stop {
                None => {
                    stop = Some(why);
                    evidence.failure(why);
                    if let Some(at) = at {
                        evidence.detail(why, at);
                    }
                }
                Some(native) => evidence.research(format!("{why}: {}: after native stop at {native}", at.as_deref().unwrap_or("guest_sync range"))),
            }
        }
        stop
    }

    /// See [`ImageStore::sync_to_arena`].
    pub(super) fn sync_to_arena_of(&mut self, io: &mut Io<'_>, r: GuestRange) -> Result<u32, &'static str> {
        let plan = self.guest_sync_check::<true, false>(io.arena, r).value?;
        if plan.is_empty() {
            return Ok(0);
        }
        if !super::super::gpudetile::tile_available() {
            return Err(name::IMAGE_GPU_DETILE_UNAVAILABLE);
        }
        // Everything the recording needs is checked before the first command is recorded: where each layer lies on the device and the
        // kernel's words for each (mip, layer).
        struct ToSync {
            image: vk::Image,
            aspect: vk::ImageAspectFlags,
            base: u64,
            first_layer: bool,
            /// The aspect whose texels the guest layout describes (`guest_plane`): the copy's aspect.
            plane: vk::ImageAspectFlags,
            /// How the image holds the guest's depth words: a held 24 bit unorm is converted to the guest's words in the staging after the copy.
            conv: DepthConv,
            /// The layers given in part only (newer buffer writes hold the rest) of a compressed surface.
            merged: u64,
            /// The fragment count of a multisampled image (its layers are read by the fused kernels of `msaaimg` by its route, `msaamove`: one dispatch per
            /// part and sample, one region a layer, the words in part-major, sample-minor order).
            msaa: Option<u32>,
            /// Per layer: the arena range, its buffer, and per mip the region and the kernel's words.
            /// (A layer whose bytes a newer buffer write holds in places is given in the parts the image owns: one set of words per part.)
            layers: Vec<(GuestRange, BufRef, Vec<(Region, Vec<[u32; 28]>)>)>,
        }
        let mut copies: Vec<ToSync> = Vec::new();
        let mut staged = 0u64;
        for (base, owed) in &plan {
            let e = &self.active.surfaces[base];
            let (lo, ss, _) = geometry(e).expect("a surface with a layer owed has a geometry");
            let Ok(layout) = &e.layout else { continue };
            // A repacked 10_10_10_2 image holds its texels rotated right by two bits (`vkformat::repack_texel`): `vkCmdCopyImageToBuffer`
            // gives them as the image holds them and the tile kernel puts them back in the guest's order (the words of `device_words` carry
            // `DETILE_NATIVE_ROTATE`, the rotate left of `unpack_texel`, which `tile_mip` applies on the CPU), so the guest bytes are the
            // guest's own, never the rotated ones. (A repacked layout has no multisampled form: `NativeLayout::for_game_msaa`.)
            let plane = guest_plane(e).map_or(vk::ImageAspectFlags::COLOR, |p| p.0);
            let conv = e.depth_layout.map_or(DepthConv::Exact, |d| d.conv);
            if depth_formats::transfer_refusal(conv, true).is_some() {
                return Err(name::IMAGE_GUEST_DEPTH_UNSERVED);
            }
            let mut merged = 0u64;
            let mut layers = Vec::new();
            for &l in owed {
                let range = GuestRange { base: lo + u64::from(l) * ss, len: ss };
                if io.arena.non_resident(range) {
                    return Err(name::IMAGE_GPU_WRITTEN_NONRESIDENT);
                }
                let buf = io.arena.locate(range).map_err(|_| name::IMAGE_GPU_WRITTEN_RANGE)?;
                let mips = layout.mips.len();
                // The parts of the layer the image owns: the layer less what buffer writes newer than the image's own wrote (a layer none
                // wrote over is one part). Ordered writes only: `layer_verdict` refused the layer otherwise.
                let stamp = self.layer_stamp(*base, e, l);
                let theirs = if io.arena.gpu_written_none_newer(range, stamp) { Vec::new() } else { io.arena.gpu_written_newer_pieces(range, stamp).ok_or(name::IMAGE_TWO_HOMES)? };
                // The bytes another surface's write left over this image's (`images/alias/handoff.rs`) are that surface's image's: it writes
                // them back, this image's own older copy never does, so no byte has two images writing it in an unproven order.
                let theirs = self.alias_spans_into(*base, range, theirs);
                let mine = owned_parts(range, &theirs);
                if mine.is_empty() {
                    continue;
                }
                merged += u64::from(!theirs.is_empty() && e.compressed());
                let mut each = Vec::new();
                if let Some(ms) = layout.msaa.as_deref() {
                    // One region a layer, no staging (the fused kernel writes the guest bytes from the image in place); the words of every part
                    // and sample, part-major.
                    let mut words: Vec<[u32; 28]> = Vec::new();
                    for &(lo, hi) in &mine {
                        words.push(ms.plane_words_all(l, lo, hi).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)?);
                    }
                    each.push((Region { mip: 0, layer: l, buffer_offset: 0, width: ms.width, height: ms.height, depth: ms.frags }, words));
                    layers.push((range, buf, each));
                    continue;
                }
                for mip in 0..mips {
                    let m = &layout.mips[mip];
                    let words: Vec<[u32; 28]> = mine.iter().map(|&(lo, hi)| layout.device_words(mip, l, lo, hi).ok_or(name::IMAGE_GPU_WRITTEN_RANGE)).collect::<Result<_, _>>()?;
                    let depth = layout.thick.as_ref().map_or(1, |t| t.mip_depth[mip]);
                    let region = Region { mip: mip as u32, layer: l, buffer_offset: staged, width: m.texel_w, height: m.texel_h, depth };
                    // (A held 16-bit depth has the held texels first, the guest's texels after them: `depth_formats::guest_offset`.)
                    staged += depth_formats::extra_bytes(conv, &region) + super::super::gpudetile::slot_bytes(words[0][7]);
                    each.push((region, words));
                }
                layers.push((range, buf, each));
            }
            let msaa = layout.msaa.as_deref().map(|ms| ms.frags);
            copies.push(ToSync { image: e.image, aspect: e.aspect, base: *base, first_layer: owed.first() == Some(&0), plane, conv, merged, msaa, layers });
        }
        let c = self.device();
        // The multisampled layers are written in place by the fused kernel and stage nothing: a plan of them alone allocates no staging. Any other layer's
        // staging is a buffer of the staging list (`images/stagingpool.rs`): the write-back's copy target and tile kernel source, given back when the batch is done.
        let (staging, addr) = if staged == 0 {
            (vk::Buffer::null(), 0)
        } else {
            let pooled = super::stagingpool::take(c, staged).map_err(|e| {
                crate::warn!("native images: guest sync staging {staged} bytes: {e}");
                name::IMAGE_UPLOAD
            })?;
            let at = (pooled.buffer, pooled.addr);
            self.hold_pooled(super::super::memstat::Kind::Upload, pooled);
            at
        };
        // The image's earlier writes are made visible to the copy and the image is moved to the layout the copy reads in
        // (`image_use`); the arena ranges are declared written before the kernel writes them, so earlier readers and writers of the guest
        // memory are ordered before it and later readers after it (`buffer_use`), as every writing command declares its ranges.
        let mut jobs = Vec::new();
        for cp in &copies {
            // (A multisampled image is moved to the layout its route needs where it is read, `msaamove`.)
            if cp.msaa.is_none() {
                io.rec.image_use(cp.image, cp.aspect, Use::TransferSrc);
            }
            for (_, buf, _) in &cp.layers {
                io.rec.buffer_use(*buf, Use::Write);
            }
        }
        let mut msaa_loads = false;
        for cp in &copies {
            if cp.msaa.is_some() {
                // One fused dispatch per (part, sample) of each layer: the sample read from the image and scattered into the guest layout in place
                // (`rdna::kernels::msaa_guest_load`, the words of `MsaaLayout::plane_words`; bytes outside the part are never written), by the image's
                // route (`msaamove::msaa_load_layers`: a storage view, a fetch of the attachment route, or a depth plane through a scratch and a copy).
                let mut items = Vec::new();
                for (_, buf, each) in &cp.layers {
                    let dst = c.buffer_address(buf.buffer).wrapping_add(buf.offset);
                    for (r, ws) in each {
                        items.push(msaamove::LoadItem { layer: r.layer, dst, words: ws.clone() });
                    }
                }
                self.msaa_load_layers(io, cp.base, &items)?;
                msaa_loads = true;
                continue;
            }
            // Vulkan, vkCmdCopyImageToBuffer: the rows of each mip and layer are written tightly packed (`bufferRowLength` and
            // `bufferImageHeight` 0 mean the image extent's own), the same rows `detile_native` writes.
            let regions: Vec<vk::BufferImageCopy> = cp
                .layers
                .iter()
                .flat_map(|(_, _, each)| each.iter())
                .map(|(r, _)| {
                    vk::BufferImageCopy::default()
                        .buffer_offset(r.buffer_offset)
                        .image_subresource(vk::ImageSubresourceLayers { aspect_mask: cp.plane, mip_level: r.mip, base_array_layer: r.layer, layer_count: 1 })
                        .image_extent(vk::Extent3D { width: r.width, height: r.height, depth: r.depth })
                })
                .collect();
            unsafe { c.device.cmd_copy_image_to_buffer(io.rec.cmd(), cp.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, staging, &regions) };
            // The held texels of a depth held as another become the guest's words (24 bit: in place; 16 bit: into the guest part of the region) before
            // the tile kernel scatters them (one barrier pair around the dispatches).
            let held: Vec<Region> = cp.layers.iter().flat_map(|(_, _, each)| each.iter().map(|(r, _)| *r)).collect();
            super::super::gpuword::record(io.rec.cmd(), &depth_formats::word_jobs(cp.conv, depth_formats::Way::ToGuest, addr, &held))?;
            for (_, buf, each) in &cp.layers {
                let dst = c.buffer_address(buf.buffer).wrapping_add(buf.offset);
                for (r, ws) in each {
                    for w in ws {
                        jobs.push(super::super::gpudetile::Job { src: addr + depth_formats::guest_offset(cp.conv, r), dst, words: *w });
                    }
                }
            }
        }
        super::super::gpudetile::record_tile(io.rec.cmd(), &jobs)?;
        if D::WHAT_IF && (!jobs.is_empty() || msaa_loads) && io.rec.failed().is_none()
            && let Some(mut log) = io.rec.writer_log().and_then(|w| w.recorded(None))
        {
            let source = log.prefix();
            for cp in &copies {
                let Ok(layout) = &self.active.surfaces[&cp.base].layout else { continue };
                for &(range, _, ref regions) in &cp.layers {
                    for (region, words) in regions {
                        for clip in words.iter() {
                            if !log.active() { break; }
                            // These are tile_native's exact destination clips,
                            // including partial-byte lanes at the edges.
                            super::writer_spans::scatter(&mut log, cp.image, cp.plane, layout, region.mip, region.layer,
                                range, u64::from(clip[9])..u64::from(clip[10]), source);
                        }
                    }
                }
            }
        }
        let mut n_layers = 0u64;
        let mut bytes = 0u64;
        for cp in &copies {
            n_layers += cp.layers.len() as u64;
            self.note_synced_rows(cp.base, cp.layers.len() as u64, cp.merged);
            bytes += cp.layers.iter().map(|l| l.0.len).sum::<u64>();
            // The save's hole at the surface's base describes the bytes the device no longer holds there, once its first layer is the image's.
            if cp.first_layer {
                io.arena.note_synced(cp.base);
            }
        }
        self.guest_reads.syncs[0] += copies.len() as u64;
        self.guest_reads.syncs[1] += n_layers;
        self.guest_reads.syncs[2] += bytes;
        Ok(copies.len() as u32)
    }

    /// `layers` layers of the surface at `base` went out as guest bytes, `merged` of them in part only (newer buffer writes hold the rest): a
    /// compressed surface's are counted `image_guest_bytes_compressed_as_plain` and its merged ones `image_guest_bytes_compressed_merged`, a depth
    /// surface's `image_guest_depth_plane_served`; only when the census tool asked (one flag test, and one lookup and up to three adds then).
    fn note_synced_rows(&self, base: u64, layers: u64, merged: u64) {
        if !self.census_on() {
            return;
        }
        let Some(e) = self.active.surfaces.get(&base) else { return };
        let add = |c: &std::cell::Cell<u64>, n: u64| c.set(c.get() + n);
        if e.compressed() {
            add(&self.recorders.counts.plain, layers);
            add(&self.recorders.counts.merged, merged);
        }
        if guest_plane(e).is_some_and(|p| p.0 == vk::ImageAspectFlags::DEPTH) {
            add(&self.recorders.counts.depth, layers);
        }
    }

    /// The frame's sync line for the census (`ImageStore::fill_notes`).
    pub(super) fn sync_line(&self) -> String {
        let (q, v) = (Counts::get(&self.recorders.counts.queries), Counts::get(&self.recorders.counts.verdicts));
        format!(
            "guest_syncs: {} images, {} layers, {} guest bytes; buffer readers asked {}, over a registered surface {}, owing {}; layers judged: arena's {}, image's {}, refused {}",
            self.guest_reads.syncs[0], self.guest_reads.syncs[1], self.guest_reads.syncs[2], q[0], q[1], q[2], v[0], v[1], v[2]
        )
    }
}

#[cfg(test)]
mod tests {
    type CensusImages = super::super::NativeImages<super::super::ImageCensusOnly>;
    use super::*;
    use crate::gpu::native_frame::detile::{GAME_PIPES, SurfaceDesc};
    use crate::gpu::native_frame::issue::arena::Written;
    use crate::gpu::native_frame::issue::seam::fakes::{NoteRecorder, OneRun};
    use crate::gpu::native_frame::issue::seam::{Hole, HoleSink, Recorder};
    use std::sync::Arc;

    struct Sink;
    impl HoleSink for Sink {
        fn hole(&mut self, _h: Hole) {}
    }

    /// An arena of one run of guest memory whose device writes carry stamps (as the real arena's), with the bases an image sync made.
    struct Stamped {
        w: Arc<Written>,
        run: OneRun,
        synced: parking_lot::Mutex<Vec<u64>>,
    }

    impl Stamped {
        fn new(base: u64, len: usize, holes: Vec<(GuestRange, String)>) -> Stamped {
            Stamped { w: Arc::new(Written::default()), run: OneRun { base, bytes: vec![0; len], save_holes: holes }, synced: Default::default() }
        }
    }

    impl Arena for Stamped {
        fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
            self.run.locate(r)
        }
        fn read(&self, r: GuestRange, out: &mut [u8]) -> Result<(), &'static str> {
            self.run.read(r, out)
        }
        fn save_hole(&self, r: GuestRange) -> Option<&str> {
            self.run.save_hole(r)
        }
        fn save_hole_at(&self, base: u64) -> Option<&str> {
            self.run.save_holes.iter().find(|(h, _)| h.base == base).map(|(_, n)| n.as_str())
        }
        fn gpu_image_from(&self, base: u64) -> Option<u64> {
            let synced = self.synced.lock();
            self.run.save_holes.iter().filter(|(h, n)| h.base >= base && is_gpu_kind(n) && !synced.contains(&h.base)).map(|(h, _)| h.base).min()
        }
        fn note_synced(&self, base: u64) {
            self.synced.lock().push(base);
        }
        fn gpu_written_newer(&self, r: GuestRange, stamp: u64) -> bool {
            self.w.newer_than(r.base, r.base + r.len, stamp)
        }
        fn gpu_written_none_newer(&self, r: GuestRange, stamp: u64) -> bool {
            self.w.none_newer_than(r.base, r.base + r.len, stamp)
        }
        fn gpu_written_newer_pieces(&self, r: GuestRange, stamp: u64) -> Option<Vec<(u64, u64)>> {
            self.w.newer_pieces(r.base, r.base + r.len, stamp)
        }
    }

    fn layout_of(sw_mode: u32, format: u16, width: u32, height: u32, levels: u32, slices: u32) -> NativeLayout {
        NativeLayout::new_evidence(&SurfaceDesc { sw_mode, format, width, height, levels, slices, linear_pitch: (sw_mode == 0).then(|| width.next_multiple_of(64)) }, GAME_PIPES).expect("layout")
    }

    /// A surface the store holds at `base`, with no device image (the handles are null).
    fn entry(base: u64, layout: NativeLayout, levels: u32, layers: u32) -> Entry {
        let ss = layout.slice_size;
        Entry {
            cube_ok: false,
            device_value: Vec::new(),
            sparse: None,
            srgb_pair: None,
            dense: None,
            image: vk::Image::null(),
            memory: vk::DeviceMemory::null(),
            format: vk::Format::R8G8B8A8_UNORM,
            width: 64,
            height: 64,
            levels,
            layers,
            sw_mode: layout.sw,
            depth: 1,
            volume: false,
            aspect: vk::ImageAspectFlags::COLOR,
            made: Made::Texture,
            views: HashMap::new(),
            last: None,
            bound_writer: None,
            pending: Vec::new(),
            deferred: Vec::new(),
            filled: (0, levels - 1),
            metadata: false,
            dcc: false,
            touched: 0,
            native_made: false,
            created_holes: false,
            alias_holes: Default::default(),
            prior_shape_wrote: false,
            stale: false,
            incomplete: false,
            saved_gpu: false,
            range: Some((base, ss * u64::from(layers))),
            slice: Some(ss),
            slice_extent: None,
            stencil: None,
            layout: Ok(layout),
            stencil_hole: false,
            stencil_fill: None,
            stencil_absorbed: false,
            stencil_tiled: false,
            stencil_sw_mode: 0,
            depth_layout: None,
            depth_contents: None,
            samples: 1,
            msaa_storage: false,
            msaa_attach: false,
            locations: false,
        }
    }

    const BASE: u64 = 0x10_0000;

    /// A store holding a 2-layer RGBA8 surface at `BASE` (the entry with `edit` applied) and an arena over it.
    fn store(edit: impl FnOnce(&mut Entry)) -> (CensusImages, Stamped, u64) {
        let layout = layout_of(27, 56, 64, 64, 3, 2);
        let ss = layout.slice_size;
        let mut e = entry(BASE, layout, 3, 2);
        edit(&mut e);
        let mut s = CensusImages::with_diagnostics();
        s.surf_insert(BASE, e);
        (s, Stamped::new(BASE, 4 * ss as usize, Vec::new()), ss)
    }

    fn verdicts(s: &CensusImages, a: &Stamped, _ss: u64) -> Vec<Verdict> {
        let e = &s.active.surfaces[&BASE];
        (0..2).map(|l| s.layer_verdict(a, BASE, e, l)).collect()
    }

    /// Without any device (the surfaces are made of null handles), a store drops without freeing.
    fn done(mut s: CensusImages) {
        s.active.surfaces.clear();
    }

    #[test]
    fn writer_log_resolve_mask_and_scatter_keep_both_homes_and_newer_buffer_bytes() {
        use super::super::writer_spans::{self, ImageWrite};
        use crate::gpu::native_frame::issue::allwhy::{CollectWithWhatIf, ReplayDiagnostics};
        use crate::gpu::native_frame::issue::allwhy::writer_log::{
            Attribution, Home, Predication, ReadVersion, Resource, Strength, Unrecorded, WriterFence, WriterFences, WriterOwner,
        };
        use ash::vk::Handle;

        let layout = layout_of(0, 56, 4, 2, 1, 2);
        let len = layout.slice_size;
        let mut e = entry(BASE, layout.clone(), 1, 2);
        e.image = vk::Image::from_raw(31);
        let aspect = vk::ImageAspectFlags::COLOR;
        let address = BASE + len;
        let layer = GuestRange { base: address, len };
        let mut frame = CollectWithWhatIf::start(&Default::default(), 10);
        let frame = CollectWithWhatIf::collecting(&mut frame);
        let mut rec = WriterFences::default();
        let unrun = Unrun::default();
        rec.attach(frame);
        let owner = |seq| WriterOwner { at: At { queue: 0, submit: 1, packet: 4 * seq, seq }, opcode: 0x2d };
        rec.command(Some(owner(1)), Predication::Unconditional, &unrun);
        rec.recorded(None).unwrap().buffer(layer, Strength::Definite, None);

        rec.command(Some(owner(2)), Predication::Unconditional, &unrun);
        let resolve = ImageWrite::new(aspect, 0, (1, 1), Strength::Definite);
        writer_spans::resident(&mut rec.recorded(None).unwrap(), &e, resolve, None);

        rec.command(Some(owner(3)), Predication::Unconditional, &unrun);
        let draw = ImageWrite { area: Some((1, 0, 3, 1)), channels: Some((vk::Format::R8G8B8A8_UNORM, 2)),
            strength: Strength::May, ..resolve };
        writer_spans::resident(&mut rec.recorded(None).unwrap(), &e, draw, None);
        let resident = writer_spans::resource(e.image, aspect, 0, 1, Home::Resident);
        let unbound_layer = writer_spans::resource(e.image, aspect, 0, 0, Home::Resident);
        frame.writer_read_view(&unrun, None).visit_attribution(BASE..BASE + 4, ReadVersion::Ordered(unbound_layer), |part| {
            assert_eq!(part.result, Attribution::Unrecorded(Unrecorded::NoWriter));
        }).unwrap();

        rec.command(Some(owner(4)), Predication::Unconditional, &unrun);
        let keep = (address + 6, address + 9);
        rec.recorded(None).unwrap().buffer(GuestRange { base: keep.0, len: keep.1 - keep.0 }, Strength::Definite, None);
        let before = frame.writer_read_view(&unrun, None);
        rec.command(Some(owner(5)), Predication::Unconditional, &unrun);
        let prefix = {
            let mut log = rec.recorded(None).unwrap();
            let prefix = log.prefix();
            let pieces = owned_parts(layer, &[keep]);
            assert_eq!(pieces, [(0, 6), (9, len)]);
            for (lo, hi) in pieces {
                writer_spans::scatter(&mut log, e.image, aspect, &layout, 0, 1, layer, lo..hi, prefix);
            }
            prefix
        };
        rec.finish(true);
        let after = frame.writer_read_view(&unrun, None);
        let mut physical = Vec::new();
        after.visit_attribution(address + 4..address + 18, ReadVersion::Ordered(Resource::Buffer), |part| {
            let writer = part.base.unwrap();
            if writer.owner == Some(owner(5)) {
                let source = writer.origin.expect("writeback source");
                assert_eq!(source.prefix, prefix);
                assert_eq!(source.read, ReadVersion::Ordered(resident));
                assert!(source.source.base <= part.bytes.start);
                assert!(source.source.base + source.source.len >= part.bytes.end);
            } else {
                assert!(writer.origin.is_none());
            }
            physical.push((part.bytes.start - address..part.bytes.end - address, writer.owner.unwrap().at.seq));
        }).unwrap();
        assert_eq!(physical, [(4..6, 5), (6..9, 4), (9..16, 5), (16..18, 1)]);

        let mut value_sources = Vec::new();
        before.visit_attribution(address + 4..address + 11, ReadVersion::Ordered(resident), |part| {
            match part.result {
                Attribution::Known(w, _) => assert_eq!(w, owner(2)),
                Attribution::Candidates { base: Some(base), later } => {
                    assert_eq!(base.owner, Some(owner(2)));
                    assert_eq!(later.len(), 1);
                    if part.bytes.start == keep.0 {
                        assert_eq!(part.bytes.end, keep.1);
                        assert_eq!(later[0].owner, Some(owner(4)));
                        assert_eq!(later[0].uncertainty, Some(Unrecorded::OtherHome));
                    } else {
                        assert_eq!(later[0].owner, Some(owner(3)));
                        value_sources.push(part.bytes.start - address..part.bytes.end - address);
                    }
                }
                _ => panic!("{part:?}"),
            }
        }).unwrap();
        assert_eq!(value_sources, [5..6, 9..10]);
    }

    // These fixtures own guest bookkeeping only. They must dispose of their
    // null image entries even when an assertion unwinds.
    struct GuestDepthFixture(CensusImages);

    impl std::ops::Deref for GuestDepthFixture {
        type Target = CensusImages;

        fn deref(&self) -> &CensusImages { &self.0 }
    }

    impl std::ops::DerefMut for GuestDepthFixture {
        fn deref_mut(&mut self) -> &mut CensusImages { &mut self.0 }
    }

    impl Drop for GuestDepthFixture {
        fn drop(&mut self) {
            self.0.active.surfaces.clear();
        }
    }

    impl GuestDepthFixture {
        fn target(format: vk::Format, stencil: bool, htile: bool) -> (Self, Stamped, u64) {
            let t = TargetSpec {
                base: BASE, format, width: 64, height: 64, layers: 2, slice: 0, slice_count: 2,
                sw_mode: 24, compressed: htile, stencil, stencil_base: if stencil { BASE + 0x40000 } else { 0 },
                stencil_sw_mode: if stencil { 24 } else { 0 }, stencil_tiled: htile && stencil, samples: 1, mip: 0, levels: 1, form: ColorForm::Plain, conv: crate::gpu::native_frame::images::depth_formats::DepthConv::Exact,
            };
            let stencil_range = stencil.then(|| stencil_bytes(&t, t.stencil_sw_mode << 4, t.stencil_base).unwrap());
            let meta = htile.then(|| MetaBind {
                base: BASE + 0x80000, pipe_aligned: true,
                size: depth_layout::htile_stride(&t, true).map(|stride| stride * u64::from(t.layers)),
                kind: MetaKind::Htile { depth_bits: 0, stencil_clear: 0, tile_stencil_disabled: !stencil },
            });
            let proof = DepthLayout::for_target(&t, meta.as_ref(), stencil_range).unwrap();
            let layout = NativeLayout::for_game(&target_desc(&t, true).unwrap()).unwrap();
            let ss = layout.slice_size;
            let mut e = entry(BASE, layout, 1, t.layers);
            e.made = Made::Depth;
            e.format = format;
            e.aspect = vk::ImageAspectFlags::DEPTH;
            if let Some(r) = stencil_range {
                e.aspect |= vk::ImageAspectFlags::STENCIL;
                e.stencil = Some((r.base, r.len));
            }
            e.metadata = htile;
            e.depth_layout = Some(proof);
            let mut s = Self(CensusImages::with_diagnostics());
            s.surf_insert(BASE, e);
            (s, Stamped::new(BASE, 2 * ss as usize, Vec::new()), ss)
        }
    }

    /// The case that must change nothing: a store with no surface, or surfaces nothing wrote and the save does not hold, owes no sync, cuts
    /// no pointer, and `sync_to_arena` records nothing.
    #[test]
    fn a_read_of_memory_no_image_wrote_records_nothing() {
        let arena = Stamped::new(BASE, 0x10000, Vec::new());
        let r = GuestRange { base: BASE, len: 0x1000 };
        let mut empty = CensusImages::with_diagnostics();
        assert!(!empty.guest_sync_owed_of(&arena, r) && empty.guest_cut_of(&arena, BASE).is_none() && empty.guest_sync_refusal_of(&arena, r).is_none());
        let (mut rec, mut sink) = (NoteRecorder::default(), Sink);
        assert_eq!(empty.sync_to_arena_of(&mut Io { arena: &arena, rec: &mut rec, holes: &mut sink }, r), Ok(0));
        assert!(rec.0.is_empty(), "{:?}", rec.0);
        // A surface made from the arena's bytes and never written is the arena's bytes.
        let (mut s, a, ss) = store(|_| {});
        let all = GuestRange { base: BASE, len: 2 * ss };
        assert!(!s.guest_sync_owed_of(&a, all) && s.guest_cut_of(&a, BASE - 0x1000).is_none());
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Arena; 2]);
        assert_eq!(s.sync_to_arena_of(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, all), Ok(0));
        assert!(rec.0.is_empty(), "{:?}", rec.0);
        done(s);
    }

    /// The census counts are the census tool's: with no ask the queries and layer verdicts write no count (the sync line is not even made),
    /// with it they count as before (queries asked, over a surface, owing; layers judged by verdict); the kept readers are kept either way.
    #[test]
    fn the_census_counts_only_when_asked() {
        let (mut s, a, ss) = store(|_| {});
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        let over = GuestRange { base: BASE, len: 2 * ss };
        let off = GuestRange { base: 0x4000_0000, len: 64 };
        s.recorders.counts.on = false; // (a test of the replay tool in this process may have asked)
        assert!(!s.recorders.counts.on() && s.fill_notes().iter().all(|l| !l.starts_with("guest_syncs")), "off by default: no sync line");
        assert!(s.guest_sync_owed_of(&a, over) && !s.guest_sync_owed_of(&a, off));
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Image; 2]);
        assert_eq!((Counts::get(&s.recorders.counts.queries), Counts::get(&s.recorders.counts.verdicts)), ([0; 3], [0; 3]), "nothing counted when not asked");
        assert_eq!(s.guest_reads.readers.borrow().as_slice(), &[(off.base, off.base + 64)], "the unmet reader is kept all the same");
        s.recorders.counts.on = true;
        assert!(s.guest_sync_owed_of(&a, over) && !s.guest_sync_owed_of(&a, off));
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Image; 2]);
        assert_eq!(Counts::get(&s.recorders.counts.queries), [2, 1, 1]);
        // Two layers judged by `verdicts`, and the owed query judged its layers too.
        assert!(Counts::get(&s.recorders.counts.verdicts)[1] >= 2 && Counts::get(&s.recorders.counts.verdicts)[0] == 0);
        // (The sync line is found by its name: `fill_notes` ends with the t_resource_level_0 commands line when the counts are on.)
        let line = s.fill_notes().into_iter().find(|l| l.starts_with("guest_syncs")).unwrap();
        assert!(line.contains("buffer readers asked 2, over a registered surface 1, owing 1;"), "{line}");
        s.recorders.counts.new_frame();
        assert_eq!(Counts::get(&s.recorders.counts.queries), [0; 3]);
        done(s);
    }

    /// The census row `float_denorm32_device_choice` (G374): the modules a frame's draws and dispatches ran whose f32 denormals the device decides, once
    /// each by handle, only when the census tool asked, from zero each frame.
    #[test]
    fn the_float_denorm32_row_counts_each_module_once_a_frame_and_only_when_asked() {
        let row = |s: &CensusImages| s.census_names().into_iter().find(|(n, _)| *n == name::FLOAT_DENORM32_DEVICE_CHOICE).map(|(_, c)| c);
        let (mut s, _a, _ss) = store(|_| {});
        s.recorders.counts.on = false;
        s.note_float_module(7);
        assert_eq!(row(&s), None, "nothing is kept or printed unless the census tool asked");
        s.recorders.counts.on = true;
        assert_eq!(row(&s), Some(0), "the row is always printed when asked, with its count");
        for h in [7, 7, 9, 7, 9] {
            s.note_float_module(h);
        }
        assert_eq!(row(&s), Some(2), "two modules, however many commands ran them");
        s.frame_census.float_left.clear(); // (`begin_frame` does this with the other counts)
        assert_eq!(row(&s), Some(0));
        assert_eq!(name::FLOAT_DENORM32_DEVICE_CHOICE, "float_denorm32_device_choice");
        done(s);
    }

    /// The census row `detile_pipes_chip_wide` (G391): the surfaces the frame put in the store whose layout takes the chip-wide pipe input without a
    /// game record of its own, once each by base, only when the census tool asked, from zero each frame. Not counted: the cases the game's records
    /// cover (modes 24 at 1 to 8 bytes and 27), a mode that is not XOR, and a linear surface.
    #[test]
    fn the_pipes_chip_wide_row_counts_surfaces_without_a_game_record_only_when_asked() {
        let row = |s: &CensusImages| s.census_names().into_iter().find(|(n, _)| *n == name::DETILE_PIPES_CHIP_WIDE).map(|(_, c)| c);
        let mut s = CensusImages::with_diagnostics();
        s.recorders.counts.on = false;
        let put = |s: &mut CensusImages, i: u64, sw: u32, fmt: u16| {
            let base = 0x10_0000 * (i + 1);
            s.surf_insert(base, entry(base, layout_of(sw, fmt, 64, 64, 1, 1), 1, 1));
        };
        put(&mut s, 0, 25, 56);
        assert_eq!(row(&s), None, "nothing is kept or printed unless the census tool asked");
        s.recorders.counts.on = true;
        assert_eq!(row(&s), Some(0), "the row is always printed when asked, with its count; the surface made while off was not kept");
        // (mode, FORMAT, counted): XOR modes with a table and no record of their own, then the covered and the unaffected cases.
        let cases = [(25u32, 56u16, true), (26, 64, true), (17, 1, true), (18, 77, true), (21, 14, true), (22, 56, true), (24, 77, true), (27, 56, false), (27, 77, false), (24, 56, false), (24, 64, false), (9, 56, false), (10, 64, false), (1, 56, false), (0, 56, false)];
        let mut want = 0;
        for (i, &(sw, fmt, counted)) in cases.iter().enumerate() {
            put(&mut s, i as u64 + 1, sw, fmt);
            want += u64::from(counted);
            assert_eq!(row(&s), Some(want), "mode {sw} format {fmt}");
        }
        // A surface put in again (a park and a take, a re-insert after a refused remake) is the same base: counted once.
        put(&mut s, 1, 25, 56);
        put(&mut s, 1, 25, 56);
        assert_eq!(row(&s), Some(want));
        s.frame_census.pipes_wide.clear(); // (`begin_frame` does this with the other counts)
        assert_eq!(row(&s), Some(0));
        assert_eq!(name::DETILE_PIPES_CHIP_WIDE, "detile_pipes_chip_wide");
        done(s);
    }

    /// The census row `buffer_unbounded_arena_run`: the buffers a frame's draws and dispatches bound by the arena run behind their base, summed over the
    /// frame, only when the census tool asked, from zero each frame; 0 in a frame that binds none.
    #[test]
    fn the_arena_run_row_sums_the_buffers_of_a_frame_and_only_when_asked() {
        let row = |s: &CensusImages| s.census_names().into_iter().find(|(n, _)| *n == name::BUFFER_UNBOUNDED_ARENA_RUN).map(|(_, c)| c);
        let (mut s, _a, _ss) = store(|_| {});
        s.recorders.counts.on = false;
        s.note_arena_runs(3);
        assert_eq!(row(&s), None, "nothing is kept or printed unless the census tool asked");
        s.recorders.counts.on = true;
        assert_eq!(row(&s), Some(0), "the row is printed when asked, 0 in a frame with no such buffer");
        for n in [1, 2, 1] {
            s.note_arena_runs(n);
        }
        assert_eq!(row(&s), Some(4));
        s.frame_census.arena_runs = 0; // (`begin_frame` does this with the other counts)
        assert_eq!(row(&s), Some(0));
        assert_eq!(name::BUFFER_UNBOUNDED_ARENA_RUN, "buffer_unbounded_arena_run");
        done(s);
    }

    /// The census row `texture_linear_bc_pitch_texels`: the surfaces (by T# base) of a frame read through a linear BC T# with a custom pitch,
    /// once each, only when the census tool asked, from zero each frame; a natural-pitch BC T# and a plain linear one are not counted.
    #[test]
    fn the_bc_pitch_row_counts_each_surface_once_and_only_when_asked() {
        let row = |s: &CensusImages| s.census_names().into_iter().find(|(n, _)| *n == name::TEXTURE_LINEAR_BC_PITCH_TEXELS).map(|(_, c)| c);
        // BC7_UNORM (181), 200x40, linear 2D; w4 = DEPTH 255 (a pitch of 256 texels), or 0 (the natural pitch).
        let words = |base: u32, fmt: u32, w4: u32| [base, (fmt << 20) | (200 - 1 & 3) << 30, ((200 - 1) >> 2) | (39 << 14) | (1 << 31), (4 | (5 << 3) | (6 << 6) | (7 << 9)) | (9 << 28), w4, 0, 0, 0];
        let (custom, natural, plain, other) = (words(0x0010_0000, 181, 255), words(0x0010_0000, 181, 0), words(0x0010_0000, 22, 255), words(0x0020_0000, 181, 255));
        let (mut s, _a, _ss) = store(|_| {});
        s.recorders.counts.on = false;
        s.survey_texture(&custom, false, ImageUses::default());
        assert_eq!(row(&s), None, "nothing is kept or printed unless the census tool asked");
        s.recorders.counts.on = true;
        assert_eq!(row(&s), Some(0), "the row is always printed when asked, with its count");
        for w in [custom, custom, natural, plain, other] {
            s.survey_texture(&w, false, ImageUses::default());
        }
        assert_eq!(row(&s), Some(2), "two surfaces, however many uses");
        s.frame_census.bc_pitch_texels.get_mut().clear(); // (`begin_frame` does this with the other counts)
        assert_eq!(row(&s), Some(0));
        assert_eq!(name::TEXTURE_LINEAR_BC_PITCH_TEXELS, "texture_linear_bc_pitch_texels");
        done(s);
    }

    /// The census row `texel_scaled_store_cvt_rule`: the modules a frame ran that store a scaled texel format through the raw route, once each by
    /// handle, only when the census tool asked, from zero each frame.
    #[test]
    fn the_scaled_store_row_counts_each_module_once_a_frame_and_only_when_asked() {
        let row = |s: &CensusImages| s.census_names().into_iter().find(|(n, _)| *n == name::TEXEL_SCALED_STORE_CVT_RULE).map(|(_, c)| c);
        let (mut s, _a, _ss) = store(|_| {});
        s.recorders.counts.on = false;
        s.note_scaled_store_module(7);
        assert_eq!(row(&s), None, "nothing is kept or printed unless the census tool asked");
        s.recorders.counts.on = true;
        assert_eq!(row(&s), Some(0), "the row is always printed when asked, with its count");
        for h in [7, 7, 9, 7, 9] {
            s.note_scaled_store_module(h);
        }
        assert_eq!(row(&s), Some(2), "two modules, however many commands ran them");
        s.recorders.counts.new_frame(); // (`begin_frame` does this)
        s.recorders.counts.on = true;
        assert_eq!(row(&s), Some(0));
        assert_eq!(name::TEXEL_SCALED_STORE_CVT_RULE, "texel_scaled_store_cvt_rule");
        done(s);
    }

    /// The census rows of the compute launch (`dispatch_order_any_valid`, `compute_shader_en_clear_noop`, `dispatch_start_past_end`): one count per
    /// dispatch, only when the census tool asked, always printed with their count then, from zero each frame.
    #[test]
    fn the_compute_launch_rows_count_each_dispatch_and_only_when_asked() {
        let row = |s: &CensusImages, n: &str| s.census_names().into_iter().find(|(r, _)| *r == n).map(|(_, c)| c);
        let (mut s, _a, _ss) = store(|_| {});
        s.recorders.counts.on = false;
        s.note_compute_launch(name::DISPATCH_ORDER_ANY_VALID);
        assert_eq!(row(&s, name::DISPATCH_ORDER_ANY_VALID), None, "nothing is kept or printed unless the census tool asked");
        s.recorders.counts.on = true;
        for n in name::LAUNCH_ROWS {
            assert_eq!(row(&s, n), Some(0), "{n}: printed with a zero when nothing took the rule");
        }
        for r in [name::DISPATCH_ORDER_ANY_VALID, name::DISPATCH_ORDER_ANY_VALID, name::COMPUTE_SHADER_EN_CLEAR_NOOP, name::DISPATCH_START_PAST_END, name::DISPATCH_ORDER_ANY_VALID, name::DISPATCH_ORDERED_APPEND_NOOP, name::DISPATCH_TUNNEL_NOOP, name::DISPATCH_TUNNEL_NOOP] {
            s.note_compute_launch(r);
        }
        s.note_compute_launch("some_other_row");
        assert_eq!(name::LAUNCH_ROWS.map(|n| row(&s, n)), [Some(3), Some(1), Some(1), Some(1), Some(2), Some(0), Some(0), Some(0), Some(0), Some(0)]);
        assert_eq!((name::DISPATCH_ORDERED_APPEND_NOOP, name::DISPATCH_TUNNEL_NOOP), ("dispatch_ordered_append_noop", "dispatch_tunnel_noop"));
        assert_eq!((name::DISPATCH_ORDER_ANY_VALID, name::COMPUTE_SHADER_EN_CLEAR_NOOP, name::DISPATCH_START_PAST_END), ("dispatch_order_any_valid", "compute_shader_en_clear_noop", "dispatch_start_past_end"));
        s.frame_census.launch_counts = [0; 10]; // (`begin_frame` does this with the other counts)
        assert_eq!(row(&s, name::DISPATCH_ORDER_ANY_VALID), Some(0));
        done(s);
    }

    /// Needs nothing but the CPU: `cargo test ... the_query_path_costs -- --ignored --nocapture`. The reader query path at 20 thousand queries
    /// a frame (a debug build: read the ratios, not the nanoseconds): counts off against on, and the kept list's push without a lock against
    /// the lock round 12 took per kept reader.
    #[test]
    #[ignore]
    fn the_query_path_costs() {
        use std::time::Instant;
        const N: u64 = 20_000;
        const ROUNDS: u32 = 50;
        let (mut s, a, ss) = store(|_| {});
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        // Half the queries over the surface (owing), half over nothing (kept).
        let qs: Vec<GuestRange> = (0..N).map(|i| if i % 2 == 0 { GuestRange { base: BASE + (i % 64) * 16, len: 16 } } else { GuestRange { base: 0x4000_0000 + i * 64, len: 64 } }).collect();
        let run = |s: &mut CensusImages, on: bool| {
            let mut best = f64::MAX;
            for _ in 0..ROUNDS {
                s.recorders.counts.on = on;
                s.guest_reads.readers.get_mut().clear();
                let t = Instant::now();
                let mut owed = 0u64;
                for q in &qs {
                    owed += u64::from(s.guest_sync_owed_of(&a, *q));
                }
                best = best.min(t.elapsed().as_secs_f64() * 1e9 / N as f64);
                assert_eq!(owed, N / 2);
            }
            best
        };
        let (off, on) = (run(&mut s, false), run(&mut s, true));
        // The kept list alone: a lock and a push (round 12) against a push.
        let m = parking_lot::Mutex::new(Vec::<(u64, u64)>::with_capacity(N as usize));
        let r = std::cell::RefCell::new(Vec::<(u64, u64)>::with_capacity(N as usize));
        let atomics = [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];
        let (mut locked, mut plain, mut atomic) = (f64::MAX, f64::MAX, f64::MAX);
        for _ in 0..ROUNDS {
            m.lock().clear();
            let t = Instant::now();
            for i in 0..N {
                m.lock().push((i, i + 1));
            }
            locked = locked.min(t.elapsed().as_secs_f64() * 1e9 / N as f64);
            r.borrow_mut().clear();
            let t = Instant::now();
            for i in 0..N {
                r.borrow_mut().push((i, i + 1));
            }
            plain = plain.min(t.elapsed().as_secs_f64() * 1e9 / N as f64);
            let t = Instant::now();
            for i in 0..N {
                for c in &atomics {
                    c.fetch_add(i & 1, std::sync::atomic::Ordering::Relaxed);
                }
            }
            atomic = atomic.min(t.elapsed().as_secs_f64() * 1e9 / N as f64);
        }
        println!("QUERY PATH (debug build, best of {ROUNDS} rounds of {N}): counts off {off:.1} ns/query, counts on {on:.1} ns/query");
        println!("KEPT LIST per reader: lock+push {locked:.1} ns, push {plain:.1} ns; three relaxed atomic adds {atomic:.1} ns");
        done(s);
    }

    /// The order decides: an image newer than the buffer writes over it is synced, a buffer write newer than the image's is the arena's
    /// bytes (no sync), a write over part of it, in either order, has no order (`image_two_homes`), and the contents the save holds count
    /// as older than any buffer write.
    #[test]
    fn the_stamps_decide_which_copy_is_newest() {
        let (mut s, a, ss) = store(|_| {});
        let all = GuestRange { base: BASE, len: 2 * ss };
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Image; 2]);
        assert!(s.guest_sync_owed_of(&a, all));
        // A read of the second layer alone owes the second layer.
        assert_eq!(s.first_owed(&a, BASE, GuestRange { base: BASE + ss + 8, len: 8 }), Some((1, Verdict::Image)));
        // The arena newer: a buffer write over layer 0 only: layer 0 is the arena's, layer 1 still the image's.
        a.w.add(BASE, BASE + ss);
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Arena, Verdict::Image]);
        // The image newer again.
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Image; 2]);
        // A buffer write over half of layer 1 that is older than the image's write: the image's.
        let b = Stamped::new(BASE, 4 * ss as usize, Vec::new());
        b.w.add(BASE + ss, BASE + ss + ss / 2);
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        assert_eq!(verdicts(&s, &b, ss), vec![Verdict::Image; 2]);
        // A buffer write over half of layer 1, newer than the image's: ordered, and served in the parts the image owns (`owned_parts`).
        b.w.add(BASE + ss, BASE + ss + ss / 2);
        assert_eq!(verdicts(&s, &b, ss), vec![Verdict::Image; 2]);
        assert_eq!(b.w.newer_pieces(BASE + ss, BASE + 2 * ss, s.layer_stamp(BASE, &s.active.surfaces[&BASE], 1)), Some(vec![(BASE + ss, BASE + ss + ss / 2)]));
        // A write of unknown extent has no stamp: no order either, and it never makes the arena newest.
        let c = Stamped::new(BASE, 4 * ss as usize, Vec::new());
        c.w.add_unbounded(BASE, BASE + 4 * ss);
        assert_eq!(verdicts(&s, &c, ss), vec![Verdict::Refuse(name::IMAGE_TWO_HOMES); 2]);
        done(s);
        // The contents the save holds of the image (stamp 0): the arena's bytes at the base are the save's older ones, so the image's are
        // newest until a buffer write covers the layer.
        let (mut s, a, ss) = store(|e| e.saved_gpu = true);
        for level in 0..s.active.surfaces[&BASE].levels {
            for layer in 0..2 {
                s.contents.ledger.initialize_cell((BASE, level, layer));
            }
        }
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Image; 2]);
        a.w.add(BASE, BASE + 2 * ss);
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Arena; 2]);
        done(s);
    }

    /// What the engine cannot give exactly is refused by name: depth, a format it converted, and contents nothing proved (a compressed surface is
    /// given as plain bytes, see `a_compressed_surface_is_given_as_plain_guest_bytes`).
    #[test]
    fn what_cannot_be_given_exactly_is_refused_by_name() {
        let (mut s, a, ss) = store(|e| e.aspect = vk::ImageAspectFlags::DEPTH);
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Refuse(name::IMAGE_GUEST_DEPTH_UNSERVED); 2]);
        done(s);
        // A format the engine converted (the texel is not the layout's element).
        let (mut s, a, ss) = store(|e| e.format = vk::Format::R8_UNORM);
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Refuse(name::IMAGE_GUEST_FORMAT); 2]);
        done(s);
        // Only some levels written, the rest never filled: the memory is partly the image's and partly nobody's.
        let (mut s, a, ss) = store(|e| e.filled = (0, 0));
        s.contents.ledger.record_levels(BASE, 0, 0, (0, 2));
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Refuse(name::TEXTURE_VIEW_UNFILLED); 2]);
        done(s);
        // Made with holes and written in part: the unwritten part is the hole pattern, not bytes.
        let (mut s, a, ss) = store(|e| e.created_holes = true);
        s.contents.ledger.record_levels(BASE, 0, 1, (0, 2));
        assert!(matches!(verdicts(&s, &a, ss)[0], Verdict::Refuse(_)));
        done(s);
    }

    /// The `image_guest_bytes_compressed_as_plain` rule (cgimgguestcomp, BEST.md decision 7): a surface the engine holds compressed
    /// (`Entry::compressed`: the frame-start hole `metadata`, the use's flag `dcc`, or both, whatever the start was) whose newest bytes are the
    /// image's gives the image's plain guest-layout bytes, like an uncompressed one: every layer is the image's, no refusal, the sync
    /// of the range is owed and is not refused by compression. The arena's newer writes are still the memory's (as for any surface).
    #[test]
    fn a_compressed_surface_is_given_as_plain_guest_bytes() {
        // Each form of the flag: the frame-start hole alone, the use's flag alone (a proven start), the saved start with the flag, both.
        let forms: [(&str, fn(&mut Entry)); 4] = [
            ("metadata", |e| e.metadata = true),
            ("dcc", |e| e.dcc = true),
            ("dcc over a saved start", |e| {
                e.dcc = true;
                e.saved_gpu = true;
            }),
            ("both", |e| {
                e.dcc = true;
                e.metadata = true;
            }),
        ];
        for (what, edit) in forms {
            let (mut s, a, ss) = store(edit);
            assert!(s.active.surfaces[&BASE].compressed(), "{what}");
            s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
            assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Image; 2], "{what}");
            let all = GuestRange { base: BASE, len: 2 * ss };
            assert_eq!(s.guest_sync_refusal_of(&a, all), None, "{what}");
            assert!(s.guest_sync_owed_of(&a, all), "{what}: the image is newest, a sync is owed");
            // A pointer inside a layer is served by the sync, not cut (it was cut by the refusal).
            assert_eq!(s.guest_cut_of(&a, BASE - 0x1000), Some(BASE), "{what}");
            assert_eq!(s.guest_cut_of(&a, BASE + ss + 0x100), None, "{what}");
            // (`sync_to_arena_of` itself is run on a device by `a_synced_image_equals_tile_mip_on_the_device`, for each form of the flag.)
            done(s);
        }
        // The arena's newer writes over the whole layer are the memory's whatever the flag says (a recorded decompress is such a write).
        let (s, a, ss) = store(|e| {
            e.dcc = true;
            e.saved_gpu = true;
        });
        a.w.add(BASE, BASE + 2 * ss);
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Arena; 2]);
        done(s);
        // The fast-clear value: a proven fill of the metadata is a clear of the engine's own image (`metaclear.rs`, `after_meta_clear`), which is
        // the image's newest write: the surface that held a frame-start hole (`created_holes`, pending) is given only once the clear wrote it.
        let (mut s, a, ss) = store(|e| {
            e.metadata = true;
            e.created_holes = true;
            e.pending = vec![hole::IMAGE_CONTENTS_UNPROVEN.to_string()];
            e.native_made = true;
        });
        assert!(matches!(verdicts(&s, &a, ss)[0], Verdict::Refuse(n) if n != name::IMAGE_GUEST_BYTES_COMPRESSED), "before the clear: the hole, by its own name");
        s.after_meta_clear(BASE, Some((0, 0)));
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Image; 2], "after the proven clear: the image's clear value, as plain bytes");
        done(s);
        // A clear of only the first layer: that layer is given, the other keeps its hole.
        let (mut s, a, ss) = store(|e| {
            e.metadata = true;
            e.created_holes = true;
            e.pending = vec![hole::IMAGE_CONTENTS_UNPROVEN.to_string()];
            e.native_made = true;
        });
        s.after_meta_clear(BASE, Some((0, 1)));
        let v = verdicts(&s, &a, ss);
        assert_eq!(v[0], Verdict::Image);
        assert!(matches!(v[1], Verdict::Refuse(n) if n != name::IMAGE_GUEST_BYTES_COMPRESSED), "{:?}", v[1]);
        done(s);
    }

    /// What stays refused for a compressed surface, each by name: contents nothing proved (the frame-start hole until a command wrote every
    /// texel, by the hole's own name), writes of unknown extent over the layer (no order between the two homes), and the save's DCC or HTILE
    /// memory no image covers. A layer in part newer buffer writes is merged, as a plain surface's is (the same verdicts, either way). A plain
    /// surface is given as before (must change nothing).
    #[test]
    fn a_compressed_surface_keeps_its_other_refusals_and_a_plain_one_is_unchanged() {
        // Written in part only (the surface is made with its frame-start hole): the unwritten part is not bytes.
        let (mut s, a, ss) = store(|e| {
            e.metadata = true;
            e.created_holes = true;
        });
        s.contents.ledger.record_levels(BASE, 0, 1, (0, 2));
        assert!(matches!(verdicts(&s, &a, ss)[0], Verdict::Refuse(n) if n != name::IMAGE_GUEST_BYTES_COMPRESSED));
        // Levels never filled.
        let (mut s2, a2, ss2) = store(|e| {
            e.dcc = true;
            e.filled = (0, 0);
        });
        s2.contents.ledger.record_levels(BASE, 0, 0, (0, 2));
        assert_eq!(verdicts(&s2, &a2, ss2), vec![Verdict::Refuse(name::TEXTURE_VIEW_UNFILLED); 2]);
        done(s);
        done(s2);
        // A buffer write newer than the image's over part of layer 0 (the write's extent known): the compressed surface is given in the parts the
        // image owns, exactly as the plain one is (the verdicts are the same whatever the flag says; must change nothing for the plain one).
        for flag in [0, 1, 2] {
            let (mut s, a, ss) = store(|e| {
                e.dcc = flag == 1;
                e.metadata = flag == 2;
            });
            s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
            a.w.add(BASE + ss / 4, BASE + ss / 2);
            let v = verdicts(&s, &a, ss);
            assert_eq!(v[0], Verdict::Image, "flag {flag}");
            assert_eq!(v[1], Verdict::Image, "flag {flag}: the other layer has no newer write");
            let all = GuestRange { base: BASE, len: 2 * ss };
            assert_eq!(s.guest_sync_refusal_of(&a, all), None, "flag {flag}");
            // The parts the sync writes (`sync_to_arena_of`): the layer less the written part, the same parts for every flag.
            let stamp = s.layer_stamp(BASE, &s.active.surfaces[&BASE], 0);
            let theirs = a.gpu_written_newer_pieces(GuestRange { base: BASE, len: ss }, stamp).unwrap();
            assert_eq!(owned_parts(GuestRange { base: BASE, len: ss }, &theirs), vec![(0, ss / 4), (ss / 2, ss)], "flag {flag}");
            // A write over the whole layer is the arena's; a write of unknown extent leaves no order (two homes), for a compressed surface too.
            a.w.add(BASE + ss / 2, BASE + ss);
            a.w.add(BASE, BASE + ss / 4);
            assert_eq!(verdicts(&s, &a, ss)[0], Verdict::Arena, "flag {flag}");
            done(s);
            let (mut s, _, ss) = store(|e| e.dcc = flag != 0);
            s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
            let c = Stamped::new(BASE, 4 * ss as usize, Vec::new());
            c.w.add_unbounded(BASE, BASE + 4 * ss);
            assert_eq!(verdicts(&s, &c, ss), vec![Verdict::Refuse(name::IMAGE_TWO_HOMES); 2], "flag {flag}");
            done(s);
        }
        // No image covers the save's DCC or HTILE memory: there are no plain contents to give.
        let holes = vec![(GuestRange { base: BASE, len: 1 }, "target_dcc".to_string()), (GuestRange { base: BASE + 0x40000, len: 1 }, "target_htile".to_string())];
        let s = CensusImages::with_diagnostics();
        let a = Stamped::new(BASE, 0x80000, holes);
        assert_eq!(s.guest_sync_refusal_of(&a, GuestRange { base: BASE, len: 0x1000 }), Some(name::IMAGE_GUEST_BYTES_COMPRESSED));
        assert_eq!(s.guest_sync_refusal_of(&a, GuestRange { base: BASE + 0x40000, len: 0x1000 }), Some(name::IMAGE_GUEST_BYTES_COMPRESSED));
        // Neither flag (must change nothing): the layers are the image's, the sync is owed and not refused.
        let (mut s, a, ss) = store(|_| {});
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Image; 2]);
        assert_eq!(s.guest_sync_refusal_of(&a, GuestRange { base: BASE, len: 2 * ss }), None);
        done(s);
    }

    /// The census row `image_guest_bytes_compressed_as_plain`: the layers of compressed surfaces a sync gave, counted only when the census
    /// tool asked, from zero each frame, and never for a plain surface.
    #[test]
    fn the_plain_count_is_kept_only_when_asked_and_only_for_compressed_surfaces() {
        let row = |s: &CensusImages| s.census_names().into_iter().find(|(n, _)| *n == name::IMAGE_GUEST_BYTES_COMPRESSED_AS_PLAIN).map(|(_, c)| c);
        assert_eq!(name::IMAGE_GUEST_BYTES_COMPRESSED_AS_PLAIN, "image_guest_bytes_compressed_as_plain");
        let (mut s, _a, _ss) = store(|e| e.dcc = true);
        s.recorders.counts.on = false;
        assert_eq!(row(&s), None, "not asked: no row");
        s.note_synced_rows(BASE, 2, 0);
        assert_eq!(s.recorders.counts.plain(), 0, "not asked: nothing is added");
        s.recorders.counts.on = true;
        assert_eq!(row(&s), Some(0), "asked: the row is printed with its count");
        s.note_synced_rows(BASE, 2, 0);
        s.note_synced_rows(BASE, 1, 0);
        assert_eq!(row(&s), Some(3));
        s.recorders.counts.new_frame();
        s.recorders.counts.on = true;
        assert_eq!(row(&s), Some(0), "from zero each frame");
        done(s);
        // A plain surface adds nothing.
        let (mut s, _a, _ss) = store(|_| {});
        s.recorders.counts.on = true;
        s.note_synced_rows(BASE, 2, 0);
        assert_eq!(row(&s), Some(0));
        done(s);
    }

    /// The census rows `image_guest_bytes_compressed_merged` and `image_guest_depth_plane_served`: counted only when the census tool asked, from zero
    /// each frame; merged layers only for compressed surfaces, depth layers only for depth surfaces; a plain colour surface adds nothing.
    #[test]
    fn the_merged_and_depth_counts_are_kept_only_when_asked_and_for_their_own_surfaces() {
        let row = |s: &CensusImages, n: &str| s.census_names().into_iter().find(|(m, _)| *m == n).map(|(_, c)| c);
        assert_eq!(name::IMAGE_GUEST_BYTES_COMPRESSED_MERGED, "image_guest_bytes_compressed_merged");
        assert_eq!(name::IMAGE_GUEST_DEPTH_PLANE_SERVED, "image_guest_depth_plane_served");
        let (mut s, _a, _ss) = store(|e| e.dcc = true);
        s.recorders.counts.on = false;
        s.note_synced_rows(BASE, 2, 1);
        assert_eq!((s.recorders.counts.merged(), s.recorders.counts.depth()), (0, 0), "not asked: nothing is added");
        assert_eq!(row(&s, name::IMAGE_GUEST_BYTES_COMPRESSED_MERGED), None);
        s.recorders.counts.on = true;
        s.note_synced_rows(BASE, 2, 1);
        s.note_synced_rows(BASE, 1, 1);
        assert_eq!((row(&s, name::IMAGE_GUEST_BYTES_COMPRESSED_MERGED), row(&s, name::IMAGE_GUEST_BYTES_COMPRESSED_AS_PLAIN), row(&s, name::IMAGE_GUEST_DEPTH_PLANE_SERVED)), (Some(2), Some(3), Some(0)));
        s.recorders.counts.new_frame();
        s.recorders.counts.on = true;
        assert_eq!((s.recorders.counts.merged(), s.recorders.counts.plain()), (0, 0), "from zero each frame");
        done(s);
        // A depth surface, compressed or not: its layers are counted as depth; merged only when it is compressed.
        for compressed in [false, true] {
            let (mut s, _a, _ss) = store(|e| {
                e.made = Made::Depth;
                e.aspect = vk::ImageAspectFlags::DEPTH;
                e.format = vk::Format::D32_SFLOAT;
                e.metadata = compressed;
            });
            s.recorders.counts.on = true;
            s.note_synced_rows(BASE, 2, 1);
            assert_eq!((s.recorders.counts.depth(), s.recorders.counts.merged(), s.recorders.counts.plain()), (2, u64::from(compressed), if compressed { 2 } else { 0 }), "compressed {compressed}");
            done(s);
        }
        // A plain colour surface adds nothing.
        let (mut s, _a, _ss) = store(|_| {});
        s.recorders.counts.on = true;
        s.note_synced_rows(BASE, 2, 0);
        assert_eq!((s.recorders.counts.depth(), s.recorders.counts.merged(), s.recorders.counts.plain()), (0, 0, 0));
        done(s);
    }

    /// `guest_plane`, for each form of the surface: a colour image (the colour aspect, the format's texel), each depth format the console has
    /// (Z_16: D16 and D16 with stencil, a 16-bit texel; Z_32_FLOAT: D32 and D32 with stencil, a 32-bit texel, both the depth aspect), and what has no
    /// console depth layout (a packed 24-bit depth, a stencil-only image, a depth made image whose aspect has no depth) which is None.
    #[test]
    fn the_guest_plane_of_each_form_of_surface() {
        let (s, _, _) = store(|_| {});
        assert_eq!(guest_plane(&s.active.surfaces[&BASE]), Some((vk::ImageAspectFlags::COLOR, 4)));
        done(s);
        let all = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
        let forms = [
            (vk::Format::D16_UNORM, vk::ImageAspectFlags::DEPTH, Made::Depth, Some(2)),
            (vk::Format::D16_UNORM_S8_UINT, all, Made::Depth, Some(2)),
            (vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH, Made::Depth, Some(4)),
            (vk::Format::D32_SFLOAT_S8_UINT, all, Made::Depth, Some(4)),
            // The depth twin of a colour read (an image made as a texture of a depth format) is a depth image too.
            (vk::Format::D32_SFLOAT, vk::ImageAspectFlags::DEPTH, Made::Texture, Some(4)),
            (vk::Format::D16_UNORM, vk::ImageAspectFlags::DEPTH, Made::Texture, Some(2)),
            (vk::Format::D24_UNORM_S8_UINT, all, Made::Depth, None),
            (vk::Format::S8_UINT, vk::ImageAspectFlags::STENCIL, Made::Depth, None),
            (vk::Format::S8_UINT, vk::ImageAspectFlags::STENCIL, Made::Texture, None),
            (vk::Format::D32_SFLOAT, vk::ImageAspectFlags::STENCIL, Made::Depth, None),
            (vk::Format::D32_SFLOAT, vk::ImageAspectFlags::COLOR, Made::Depth, None),
        ];
        for (format, aspect, made, want) in forms {
            let (s, _, _) = store(|e| {
                e.format = format;
                e.aspect = aspect;
                e.made = made;
            });
            assert_eq!(guest_plane(&s.active.surfaces[&BASE]).map(|p| (p.0, p.1)), want.map(|b| (vk::ImageAspectFlags::DEPTH, b)), "{format:?} {aspect:?} {made:?}");
            done(s);
        }
    }

    /// Rows COVDBZ-0002 (covdbz4, covdbz5): a 24 bit unorm guest held as a float of one sample gives the guest's words (the held floats are converted to
    /// them in the sync's staging), and so does a 16 bit guest held as a float or a 24 bit unorm (2 bytes a texel in the guest, converted in the guest
    /// part of the staging); a multisampled image held so stays `image_guest_depth_unserved`; an image held as the guest's own format is as before
    /// (must change nothing).
    #[test]
    fn covdbz4_a_held_24_bit_depth_gives_the_guest_words() {
        use crate::gpu::native_frame::images::depth_formats::DepthConv;
        let (d32, d16) = (vk::Format::D32_SFLOAT, vk::Format::D16_UNORM);
        for (conv, samples, format, want) in [
            (DepthConv::Exact, 1, d32, Some(4)),
            (DepthConv::Unorm24InF32, 1, d32, Some(4)),
            (DepthConv::Unorm24InF32, 2, d32, None),
            (DepthConv::Unorm16InF32, 1, d16, Some(2)),
            (DepthConv::Unorm16InUnorm24, 1, d16, Some(2)),
            (DepthConv::Unorm16InF32, 2, d16, None),
            (DepthConv::Unorm16InUnorm24, 2, d16, None),
        ] {
            let (mut s, a, ss) = GuestDepthFixture::target(format, false, false);
            let e = s.active.surfaces.get_mut(&BASE).unwrap();
            e.depth_layout.as_mut().unwrap().conv = conv;
            e.samples = samples;
            assert_eq!(guest_plane(&s.active.surfaces[&BASE]).map(|p| (p.0, p.1)), want.map(|b| (vk::ImageAspectFlags::DEPTH, b)), "{conv:?} x{samples}");
            if samples == 1 {
                s.contents.ledger.record_levels(BASE, 0, 0, (0, 2));
                let want = if want.is_some() { vec![Verdict::Image; 2] } else { vec![Verdict::Refuse(name::IMAGE_GUEST_DEPTH_UNSERVED); 2] };
                assert_eq!(verdicts(&s, &a, ss), want, "{conv:?}");
                let all = GuestRange { base: BASE, len: 2 * ss };
                assert_eq!(s.guest_sync_refusal_of(&a, all), None, "{conv:?}");
            }
        }
    }

    /// A depth surface whose newest bytes are the engine's image gives the depth plane's guest bytes like a colour one: the sync of the range is
    /// owed, not refused, for each depth format with a layout of its texel (Z_32_FLOAT as D32 and D32 with stencil: 4 bytes; Z_16 as D16: 2 bytes),
    /// with HTILE or without, with newer buffer writes over part of a layer (merged) or all of it (the arena's). What it keeps refused, by name:
    /// a format with no console depth layout, a stencil-only image, a layout whose element is not the depth texel's, contents nothing proved. A
    /// colour surface is judged as before (must change nothing).
    #[test]
    fn a_depth_surface_gives_the_depth_plane_s_guest_bytes() {
        use vk::Format as F;
        for (what, format, stencil, htile) in [
            ("d32 with stencil", F::D32_SFLOAT_S8_UINT, true, false),
            ("d32", F::D32_SFLOAT, false, false),
            ("d32 with htile", F::D32_SFLOAT_S8_UINT, true, true),
            ("d32 with the use's flag", F::D32_SFLOAT_S8_UINT, true, false),
            ("d32 texture twin", F::D32_SFLOAT, false, false),
        ] {
            let (mut s, a, ss) = GuestDepthFixture::target(format, stencil, htile);
            let e = s.active.surfaces.get_mut(&BASE).unwrap();
            if what == "d32 with the use's flag" {
                e.dcc = true;
                e.saved_gpu = true;
            }
            if what == "d32 texture twin" {
                e.made = Made::Texture;
            }
            s.contents.ledger.record_levels(BASE, 0, 0, (0, 2));
            assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Image; 2], "{what}");
            let all = GuestRange { base: BASE, len: 2 * ss };
            assert_eq!(s.guest_sync_refusal_of(&a, all), None, "{what}");
            assert!(s.guest_sync_owed_of(&a, all), "{what}: the image is newest, a sync is owed");
            // A buffer write over part of layer 0: the layer is the image's outside it (merged); over all of it: the arena's.
            a.w.add(BASE + ss / 4, BASE + ss / 2);
            assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Image; 2], "{what}: merged");
            a.w.add(BASE, BASE + ss);
            assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Arena, Verdict::Image], "{what}: the arena's");
        }
        // Z_16: a 16-bit layout (`layout_format(2)`) under D16, and the same layout under D32 is a format the engine does not give (the texel is not the element).
        for (format, want) in [(F::D16_UNORM, Verdict::Image), (F::D16_UNORM_S8_UINT, Verdict::Image), (F::D32_SFLOAT, Verdict::Refuse(name::IMAGE_GUEST_FORMAT))] {
            let (mut s, a, ss16) = GuestDepthFixture::target(F::D16_UNORM, false, false);
            s.active.surfaces.get_mut(&BASE).unwrap().format = format;
            s.contents.ledger.record_levels(BASE, 0, 0, (0, 2));
            assert_eq!(verdicts(&s, &a, ss16), vec![want; 2], "{format:?}");
        }
        // What stays refused, each by name: a format with no console depth layout, a stencil-only image, a depth made image with no depth aspect.
        for (what, edit) in [
            ("d24 with stencil", (|e: &mut Entry| {
                e.made = Made::Depth;
                e.aspect = vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL;
                e.format = vk::Format::D24_UNORM_S8_UINT;
            }) as fn(&mut Entry)),
            ("stencil only", |e: &mut Entry| {
                e.made = Made::Depth;
                e.aspect = vk::ImageAspectFlags::STENCIL;
                e.format = vk::Format::S8_UINT;
            }),
            ("htile d24", |e: &mut Entry| {
                e.metadata = true;
                e.aspect = vk::ImageAspectFlags::DEPTH;
                e.format = vk::Format::D24_UNORM_S8_UINT;
            }),
        ] {
            let (s, a, ss) = store(edit);
            let mut s = GuestDepthFixture(s);
            s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
            assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Refuse(name::IMAGE_GUEST_DEPTH_UNSERVED); 2], "{what}");
            assert_eq!(s.guest_sync_refusal_of(&a, GuestRange { base: BASE, len: 2 * ss }), Some(name::IMAGE_GUEST_DEPTH_UNSERVED), "{what}");
        }
        // Contents nothing proved (the surface was made with a hole and no command wrote it): the hole's own name, as for a colour surface.
        let (mut s, a, ss) = GuestDepthFixture::target(F::D32_SFLOAT_S8_UINT, true, true);
        let e = s.active.surfaces.get_mut(&BASE).unwrap();
        e.created_holes = true;
        e.pending.push(name::TARGET_HTILE.into());
        e.saved_gpu = true;
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Refuse(hole::IMAGE_CONTENTS_UNPROVEN); 2]);
    }

    /// The base of a depth image's stencil plane (`stencil_of`) that the save names GPU-image memory is refused `image_guest_depth_unserved`
    /// (the plane's newest bytes are not proven), not as a layout nobody knows; any other uncovered GPU base keeps its name, and one that a depth
    /// image's range covers is the depth plane's to say (must change nothing).
    #[test]
    fn a_stencil_plane_base_is_named_as_unserved_not_as_unknown() {
        let stencil = BASE + 0x40000;
        let holes = vec![(GuestRange { base: stencil, len: 1 }, "target_stencil".to_string()), (GuestRange { base: BASE + 0x80000, len: 1 }, "gpu_image_contents".to_string())];
        let a = Stamped::new(BASE, 0x100000, holes);
        let r = |at: u64| GuestRange { base: at, len: 0x1000 };
        let mut s = CensusImages::with_diagnostics();
        assert_eq!(s.guest_sync_refusal_of(&a, r(stencil)), Some(name::IMAGE_GUEST_LAYOUT_UNKNOWN), "no depth image holds a plane there: as before");
        s.depth_bindings.stencil_of.insert(stencil, BASE);
        assert_eq!(s.guest_sync_refusal_of(&a, r(stencil)), Some(name::IMAGE_GUEST_DEPTH_UNSERVED));
        assert_eq!(s.guest_sync_refusal_of(&a, r(BASE + 0x80000)), Some(name::IMAGE_GUEST_LAYOUT_UNKNOWN), "another GPU base keeps its name");
        done(s);
    }

    /// A T# that says `Compression Enable` marks the surface at its base before the use's first check; one without the bit, one of another
    /// base, and a later use without the bit change nothing (the flag lasts the surface's life).
    #[test]
    fn a_texture_use_that_says_compression_is_on_marks_the_surface_it_names_first() {
        let tsharp = |base: u64, dcc: bool| {
            let mut w = [0u32; 8];
            w[0] = (base >> 8) as u32;
            w[6] = if dcc { DCC_ENABLE } else { 0 };
            w
        };
        let (mut s, _, _) = store(|_| {});
        s.note_texture_compression(&tsharp(BASE, false)).unwrap();
        s.note_texture_compression(&tsharp(BASE + 0x1000_0000, true)).unwrap();
        assert!(!s.active.surfaces[&BASE].dcc && !s.active.surfaces[&BASE].compressed(), "no bit, or another surface: nothing is marked");
        s.note_texture_compression(&tsharp(BASE, true)).unwrap();
        assert!(s.active.surfaces[&BASE].dcc && !s.active.surfaces[&BASE].metadata && s.active.surfaces[&BASE].compressed());
        s.note_texture_compression(&tsharp(BASE, false)).unwrap();
        assert!(s.active.surfaces[&BASE].dcc);
        done(s);
    }

    /// The save's hole list is one input: a GPU-image base no surface of the store covers has no layout (`image_guest_layout_unknown`), or
    /// is metadata (`image_guest_bytes_compressed`); one a surface covers is the surface's to say.
    #[test]
    fn a_hole_no_surface_covers_has_no_layout() {
        let holes = vec![(GuestRange { base: BASE + 0x8000, len: 1 }, "gpu_image_contents".to_string()), (GuestRange { base: BASE + 0x20000, len: 1 }, "target_dcc".to_string())];
        let s = CensusImages::with_diagnostics();
        let a = Stamped::new(BASE, 0x40000, holes.clone());
        let r = |at: u64, len: u64| GuestRange { base: at, len };
        assert!(s.guest_sync_owed_of(&a, r(BASE, 0x10000)));
        assert_eq!(s.guest_sync_refusal_of(&a, r(BASE, 0x10000)), Some(name::IMAGE_GUEST_LAYOUT_UNKNOWN));
        assert_eq!(s.guest_sync_refusal_of(&a, r(BASE + 0x18000, 0x10000)), Some(name::IMAGE_GUEST_BYTES_COMPRESSED));
        // A range that holds no hole base is not owed anything, and a pointer is cut at the base.
        assert!(!s.guest_sync_owed_of(&a, r(BASE, 0x8000)));
        assert_eq!(s.guest_cut_of(&a, BASE), Some(BASE + 0x8000));
        // A surface of the store that covers the base, never written, leaves the save's hole standing (not synced, refused by its kind).
        let layout = layout_of(27, 56, 64, 64, 3, 2);
        let mut s = CensusImages::with_diagnostics();
        s.surf_insert(BASE + 0x8000, entry(BASE + 0x8000, layout, 3, 2));
        assert!(!s.guest_sync_owed_of(&a, r(BASE, 0x10000)), "the surface is the arena's bytes");
        done(s);
    }

    /// A pointer is cut where the engine's own registry says the arena's bytes stop being the memory's: the first layer above it whose
    /// newest bytes are an image's. No save is involved (no hole list).
    #[test]
    fn a_pointer_is_cut_at_the_first_image_layer_above_it_from_the_registry() {
        let (mut s, a, ss) = store(|_| {});
        assert_eq!(s.guest_cut_of(&a, BASE - 0x1000), None);
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 2));
        assert_eq!(s.guest_cut_of(&a, BASE - 0x1000), Some(BASE));
        // A pointer inside layer 0 is served by the sync of layer 0; layer 1 above it cuts.
        assert_eq!(s.guest_cut_of(&a, BASE + 0x100), Some(BASE + ss));
        assert_eq!(s.guest_cut_of(&a, BASE + ss + 0x100), None);
        // A layer the buffer writes are newer than is the arena's: no cut at it.
        a.w.add(BASE, BASE + ss);
        assert_eq!(s.guest_cut_of(&a, BASE - 0x1000), Some(BASE + ss));
        done(s);
    }

    /// The parts of a layer the image owns are the layer less the newer buffer writes' parts.
    #[test]
    fn the_image_owns_what_newer_buffer_writes_left() {
        let layer = GuestRange { base: 0x1000, len: 0x400 };
        assert_eq!(owned_parts(layer, &[]), vec![(0, 0x400)]);
        assert_eq!(owned_parts(layer, &[(0x1000, 0x1100)]), vec![(0x100, 0x400)]);
        assert_eq!(owned_parts(layer, &[(0x1300, 0x1400)]), vec![(0, 0x300)]);
        assert_eq!(owned_parts(layer, &[(0x1100, 0x1200), (0x1300, 0x1340)]), vec![(0, 0x100), (0x200, 0x300), (0x340, 0x400)]);
        assert!(owned_parts(layer, &[(0x1000, 0x1400)]).is_empty());
    }

    /// `Written::newer_pieces`: the newer parts, merged and cut to the range; None when a write of unknown extent touched it.
    #[test]
    fn the_newer_pieces_of_a_range_are_the_parts_buffer_writes_newer_than_a_stamp_cover() {
        let w = Written::default();
        w.add(0x100, 0x200);
        let t = crate::gpu::native_frame::issue::arena::write_stamp();
        w.add(0x200, 0x240);
        w.add(0x240, 0x280);
        w.add(0x400, 0x500);
        assert_eq!(w.newer_pieces(0x100, 0x600, t), Some(vec![(0x200, 0x280), (0x400, 0x500)]));
        assert_eq!(w.newer_pieces(0x220, 0x420, t), Some(vec![(0x220, 0x280), (0x400, 0x420)]));
        assert_eq!(w.newer_pieces(0x100, 0x200, t), Some(vec![]));
        assert_eq!(w.newer_pieces(0x600, 0x700, t), Some(vec![]));
        w.add_unbounded(0x800, 0x900);
        assert_eq!(w.newer_pieces(0x100, 0x600, t), Some(vec![(0x200, 0x280), (0x400, 0x500)]), "the write of unknown extent is outside the range");
        assert_eq!(w.newer_pieces(0x100, 0x880, t), None);
    }

    /// The image stamps are by layer: a buffer write over a layer the image's later write did not reach is newer than the image's bytes of
    /// it (the layer has none this frame), and a write of another layer does not make it the image's.
    #[test]
    fn the_image_stamp_is_the_layer_s_own() {
        let (mut s, a, ss) = store(|e| e.saved_gpu = true);
        // The buffer writes layer 0, then the image writes layer 1 only: layer 0's newest bytes are the buffer's.
        a.w.add(BASE, BASE + ss);
        s.contents.ledger.record_levels(BASE, 0, 2, (1, 1));
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Arena, Verdict::Image]);
        // The image then writes layer 0: its bytes are the newest.
        s.contents.ledger.record_levels(BASE, 0, 2, (0, 1));
        assert_eq!(verdicts(&s, &a, ss), vec![Verdict::Image; 2]);
        done(s);
    }

    /// A buffer reader that ran above the base of a save-named GPU image before the store held the image is named when the image is made: once,
    /// with the count; a reader that a recorded write covered, one below the base, or one past the image is not.
    #[test]
    fn a_reader_that_ran_before_the_image_was_made_is_named_when_it_is() {
        struct Collect(Vec<Hole>);
        impl HoleSink for Collect {
            fn hole(&mut self, h: Hole) {
                self.0.push(h);
            }
        }
        let layout = layout_of(27, 56, 64, 64, 3, 2);
        let ss = layout.slice_size;
        let holes = vec![(GuestRange { base: BASE, len: 1 }, "gpu_image_contents".to_string())];
        let a = Stamped::new(BASE - 0x1000, 0x40000 + 4 * ss as usize, holes);
        let mut s = CensusImages::with_diagnostics();
        let r = |at: u64, len: u64| GuestRange { base: at, len };
        // Before the image: above the base (kept), covered by a recorded write (not kept), below the base and past the image (kept, outside).
        assert!(!s.guest_sync_owed_of(&a, r(BASE + 0x100, 0x40)));
        assert!(!s.guest_sync_owed_of(&a, r(BASE + ss + 0x100, 0x40)));
        a.w.add(BASE + 0x400, BASE + 0x500);
        assert!(!s.guest_sync_owed_of(&a, r(BASE + 0x400, 0x100)));
        assert!(!s.guest_sync_owed_of(&a, r(BASE - 0x800, 0x40)));
        assert!(!s.guest_sync_owed_of(&a, r(BASE + 3 * ss, 0x40)));
        s.surf_insert(BASE, entry(BASE, layout, 3, 2));
        let (mut rec, mut sink) = (NoteRecorder::default(), Collect(Vec::new()));
        s.early_readers_named(&mut Io { arena: &a, rec: &mut rec, holes: &mut sink }, BASE);
        assert_eq!(sink.0.len(), 1, "{:?}", sink.0);
        assert_eq!((sink.0[0].name.as_str(), sink.0[0].addr, sink.0[0].detail), (name::IMAGE_GUEST_READ_BEFORE_REGISTERED, BASE, Some(2)));
        // An image whose base the save names no GPU image at, or one the device holds as the image's, names nothing.
        let none = Stamped::new(BASE - 0x1000, 0x40000, Vec::new());
        let mut sink = Collect(Vec::new());
        s.early_readers_named(&mut Io { arena: &none, rec: &mut rec, holes: &mut sink }, BASE);
        assert!(sink.0.is_empty());
        done(s);
    }

    /// Needs a device: `cargo test ... a_synced_image_equals_tile_mip_on_the_device -- --ignored`. For each source of an image's bytes (an image
    /// a recorded command wrote, and an image made from the save's GPU texels, `upload_saved`), each layout the kernel takes (thin patterned modes with mip
    /// tails, a linear surface, 1, 2, 4, 8 and 16 byte elements, BC1; and the depth plane of D16, D32 and D32 with stencil images, copied through the
    /// depth aspect) and every (mip, layer): `sync_to_arena` puts the image's bytes in the arena's
    /// device buffer byte for byte as `tile_mip` makes them from the same rows, the padding and the bytes no element owns untouched; the arena
    /// then holds the newer bytes (the recorder's stamp for the write), so a second read owes nothing; the save's hole at the base is
    /// cleared.
    #[test]
    #[ignore]
    fn a_synced_image_equals_tile_mip_on_the_device() {
        let _device = crate::mem::test_state::DEVICE.lock();
        use crate::gpu::native_frame::issue::barrier::VkRecorder;
        use crate::gpu::native_frame::savefmt::SavedTexels;
        crate::gpu::vk::init().unwrap();
        let c = ctx();
        assert!(super::super::super::gpudetile::tile_available());
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::TRANSFER_SRC;
        let noise = |n: usize, seed: u64| -> Vec<u8> {
            let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            (0..n).map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 24) as u8
            }).collect()
        };
        let mut compared = 0u64;
        // (name, swizzle mode, guest format, Vulkan format, width, height, levels, layers, saved texels fit)
        let cases = [
            ("d32 mode 27", 27u32, 56u16, vk::Format::D32_SFLOAT, 100u32, 70u32, 3u32, 2u32, false),
            ("d32 with stencil mode 9", 9, 56, vk::Format::D32_SFLOAT_S8_UINT, 130, 77, 1, 3, false),
            ("d16 mode 5", 5, 14, vk::Format::D16_UNORM, 130, 77, 2, 1, false),
            ("rgba8 mode 27", 27u32, 56u16, vk::Format::R8G8B8A8_UNORM, 100u32, 70u32, 4u32, 2u32, true),
            ("r8 mode 1", 1, 1, vk::Format::R8_UNORM, 70, 40, 1, 3, true),
            ("r16 mode 5", 5, 14, vk::Format::R16_UINT, 130, 77, 5, 1, true),
            ("rg32 mode 9", 9, 64, vk::Format::R32G32_UINT, 130, 77, 6, 1, true),
            ("rgba32 mode 24", 24, 77, vk::Format::R32G32B32A32_UINT, 90, 50, 4, 2, true),
            ("rgba8 linear", 0, 56, vk::Format::R8G8B8A8_UNORM, 100, 70, 1, 2, true),
            ("bc1 mode 9", 9, 170, vk::Format::BC1_RGBA_UNORM_BLOCK, 130, 77, 5, 1, false),
        ];
        for (name, sw, fmt, vkf, w, h, levels, layers, saved_ok) in cases {
            let Ok(layout) = NativeLayout::new_evidence(&SurfaceDesc { sw_mode: sw, format: fmt, width: w, height: h, levels, slices: layers, linear_pitch: (sw == 0).then(|| w.next_multiple_of(64)) }, GAME_PIPES) else { continue };
            let ss = layout.slice_size;
            let mips = layout.mips.len() as u32;
            let depth = vkformat::is_depth_stencil(vkf);
            let aspects = format_table::aspects(vkf).unwrap();
            let plane = if depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
            let texel = u64::from(format_table::aspect_bytes(vkf, plane).unwrap());
            assert_eq!(texel, 1u64 << layout.elem_log2, "{name}: the test's format is the layout's element");
            // (source of the image's bytes, compression the surface says: 0 none, 1 the use's flag, 2 the frame-start hole): the bytes given are the
            // same plain bytes whatever the surface says (`image_guest_bytes_compressed_as_plain`), and a buffer write over part of layer 0 is kept
            // whatever the surface says (`image_guest_bytes_compressed_merged`).
            for (source, flag) in [(0, 0), (1, 0), (0, 1), (0, 2), (1, 1)] {
                if source == 1 && !saved_ok {
                    continue;
                }
                // The image's rows, tightly packed per (mip, layer).
                let mut tight: BTreeMap<(u32, u32), Vec<u8>> = BTreeMap::new();
                for mip in 0..mips {
                    for layer in 0..layers {
                        let m = &layout.mips[mip as usize];
                        tight.insert((mip, layer), noise((m.width as usize * m.height as usize) << layout.elem_log2, 1 + u64::from(mip) * 131 + u64::from(layer) * 17 + u64::from(sw)));
                    }
                }
                // The upload: the store's own (`upload_saved` of the save's texels, the level-major order they come in) or one region per (mip, layer).
                let (staging_bytes, regions): (Vec<u8>, Vec<Region>) = if source == 1 {
                    let mut data = Vec::new();
                    for mip in 0..mips {
                        for layer in 0..layers {
                            data.extend_from_slice(&tight[&(mip, layer)]);
                        }
                    }
                    let t = SavedTexels { base: BASE, vkformat: vkf.as_raw(), width: w, height: h, layers, depth: 1, levels: mips, data };
                    let (mut staging, mut regions) = (Vec::new(), Vec::new());
                    upload_saved(&t, 0..=mips - 1, &mut staging, &mut regions);
                    (staging, regions)
                } else {
                    let mut staging = Vec::new();
                    let mut regions = Vec::new();
                    for mip in 0..mips {
                        for layer in 0..layers {
                            let at = staging.len().next_multiple_of(16);
                            staging.resize(at, 0);
                            staging.extend_from_slice(&tight[&(mip, layer)]);
                            let m = &layout.mips[mip as usize];
                            regions.push(Region { mip, layer, buffer_offset: at as u64, width: m.texel_w, height: m.texel_h, depth: 1 });
                        }
                    }
                    (staging, regions)
                };
                let (sbuf, _, sp) = c.host_buffer(staging_bytes.len() as u64 + 16, usage).unwrap();
                unsafe { std::ptr::copy_nonoverlapping(staging_bytes.as_ptr(), sp, staging_bytes.len()) };
                // The image, in optimal tiling, filled by the copy a store makes.
                let ci = vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vkf)
                    .extent(vk::Extent3D { width: w, height: h, depth: 1 })
                    .mip_levels(mips)
                    .array_layers(layers)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST)
                    .initial_layout(vk::ImageLayout::UNDEFINED);
                let image = unsafe { c.device.create_image(&ci, None) }.unwrap();
                // Memory from the shared placer, as every image the engine makes (`memplace`).
                let placer = super::memplace::SharedPlacer::default();
                let memory = placer.bind_on(c, image).unwrap();
                // The arena: one device buffer of the surface's bytes holding a pattern, as the save's bytes would be, and the recorder that notes
                // its writes in the stamped set.
                let total = ss * u64::from(layers);
                let (abuf, _, ap) = c.host_buffer(total + 64, usage).unwrap();
                let pattern = noise(total as usize, 77 + u64::from(sw));
                unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), ap, pattern.len()) };
                let written = Arc::new(Written::default());
                let mut rec = VkRecorder::new(vec![(abuf, BASE, total + 64)], written.clone()).unwrap();
                struct Dev {
                    buf: vk::Buffer,
                    w: Arc<Written>,
                    synced: parking_lot::Mutex<Vec<u64>>,
                    hole: (u64, &'static str),
                    total: u64,
                }
                impl Arena for Dev {
                    fn locate(&self, r: GuestRange) -> Result<BufRef, &'static str> {
                        (r.base >= BASE && r.base + r.len <= BASE + self.total).then(|| BufRef { buffer: self.buf, offset: r.base - BASE, len: r.len }).ok_or("arena_gap")
                    }
                    fn read(&self, _r: GuestRange, _out: &mut [u8]) -> Result<(), &'static str> {
                        Err("desc_gpu_written_load")
                    }
                    fn save_hole(&self, r: GuestRange) -> Option<&str> {
                        (!self.synced.lock().contains(&self.hole.0) && r.base <= self.hole.0 && self.hole.0 < r.base + r.len).then_some(self.hole.1)
                    }
                    fn gpu_image_from(&self, base: u64) -> Option<u64> {
                        (self.hole.0 >= base && !self.synced.lock().contains(&self.hole.0)).then_some(self.hole.0)
                    }
                    fn note_synced(&self, base: u64) {
                        self.synced.lock().push(base);
                    }
                    fn gpu_written_newer(&self, r: GuestRange, stamp: u64) -> bool {
                        self.w.newer_than(r.base, r.base + r.len, stamp)
                    }
                    fn gpu_written_none_newer(&self, r: GuestRange, stamp: u64) -> bool {
                        self.w.none_newer_than(r.base, r.base + r.len, stamp)
                    }
                    fn gpu_written_newer_pieces(&self, r: GuestRange, stamp: u64) -> Option<Vec<(u64, u64)>> {
                        self.w.newer_pieces(r.base, r.base + r.len, stamp)
                    }
                }
                let dev = Dev { buf: abuf, w: written, synced: Default::default(), hole: (BASE, "gpu_image_contents"), total };
                // Upload through the recorder (the image in TRANSFER_DST).
                rec.image_use(image, aspects, Use::TransferDst);
                let copies: Vec<vk::BufferImageCopy> = regions
                    .iter()
                    .map(|r| {
                        vk::BufferImageCopy::default()
                            .buffer_offset(r.buffer_offset)
                            .image_subresource(vk::ImageSubresourceLayers { aspect_mask: plane, mip_level: r.mip, base_array_layer: r.layer, layer_count: 1 })
                            .image_extent(vk::Extent3D { width: r.width, height: r.height, depth: r.depth })
                    })
                    .collect();
                unsafe { c.device.cmd_copy_buffer_to_image(rec.cmd(), sbuf, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &copies) };
                let mut s = CensusImages::with_diagnostics();
                let mut e = entry(BASE, layout.clone(), mips, layers);
                e.image = image;
                e.memory = memory;
                e.format = vkf;
                e.aspect = aspects;
                e.made = if depth { Made::Depth } else { Made::Texture };
                e.width = w;
                e.height = h;
                e.saved_gpu = source == 1;
                e.dcc = flag == 1;
                e.metadata = flag == 2;
                s.recorders.counts.on = flag != 0 || depth;
                s.surf_insert(BASE, e);
                if source == 0 {
                    s.contents.ledger.record_levels(BASE, 0, mips - 1, (0, layers));
                }
                let all = GuestRange { base: BASE, len: total };
                // A buffer write newer than the image's over the middle of layer 0 (a recorded image write only): the sync leaves those bytes alone.
                let kept = (source == 0).then(|| (ss / 4, ss / 2));
                if let Some((lo, hi)) = kept {
                    dev.w.add(BASE + lo, BASE + hi);
                }
                assert!(s.guest_sync_owed_of(&dev, all), "{name} source {source}: the image is newest");
                let mut sink = Sink;
                let n = s.sync_to_arena_of(&mut Io { arena: &dev, rec: &mut rec, holes: &mut sink }, all).unwrap_or_else(|e| panic!("{name} source {source}: {e}"));
                assert_eq!(n, 1);
                rec.submit_wait().unwrap();
                let mut want = pattern.clone();
                for ((mip, layer), t) in &tight {
                    layout.tile_mip(t, *mip as usize, *layer, &mut want[..(*layer as usize + 1) * ss as usize]).expect("tile_mip");
                    compared += t.len() as u64;
                }
                if let Some((lo, hi)) = kept {
                    want[lo as usize..hi as usize].copy_from_slice(&pattern[lo as usize..hi as usize]);
                }
                let got = unsafe { std::slice::from_raw_parts(ap, want.len()) };
                assert!(got == &want[..], "{name} source {source}: the synced bytes differ from tile_mip at byte {:?}", got.iter().zip(&want).position(|(a, b)| a != b));
                assert_eq!(dev.synced.lock().as_slice(), &[BASE], "{name}: the hole at the base is cleared once the first layer is the image's");
                assert!(dev.save_hole(all).is_none());
                assert!(!s.guest_sync_owed_of(&dev, all), "{name} source {source}: the arena holds the newer bytes now: no second sync");
                assert_eq!(s.guest_reads.syncs, [1, u64::from(layers), total]);
                assert_eq!(s.recorders.counts.plain(), if flag != 0 { u64::from(layers) } else { 0 }, "{name} source {source} flag {flag}: the plain count");
                assert_eq!(s.recorders.counts.merged(), u64::from(flag != 0 && kept.is_some()), "{name} source {source} flag {flag}: the merged count (layer 0 only)");
                assert_eq!(s.recorders.counts.depth(), if depth { u64::from(layers) } else { 0 }, "{name} source {source} flag {flag}: the depth count");
                s.active.surfaces.clear();
                unsafe {
                    c.wait_idle();
                    bindless::destroy_owned_image(&c.device, image);
                    placer.release_on(c, image);
                    placer.free_idle_on(c);
                }
            }
        }
        assert!(compared > 100_000, "compared {compared}");
    }
}
